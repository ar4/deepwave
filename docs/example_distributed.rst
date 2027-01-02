Distributed (multi-GPU) execution
=================================

Deepwave scales across all GPUs of a single node by splitting shots across
devices and summing model gradients during backpropagation (see
:doc:`comparison` for multi-node MPI codes). Three approaches are available,
from a one-line single-process API to multi-process DDP.

Single-process multi-GPU with ``deepwave.survey``
-------------------------------------------------

For most single-node multi-GPU workstations, :func:`deepwave.survey` is the
simplest option: no process spawning, no ``DataParallel`` wrapper, and automatic
shot-batching when a survey exceeds one GPU's memory::

    out = deepwave.survey(
        deepwave.scalar,
        v,
        dx,
        dt,
        sources={"u": (source_amplitudes, source_locations)},
        receivers={"u": receiver_locations},
        devices="auto",          # use all visible CUDA GPUs concurrently
        max_shots_per_batch=8,   # optional per-GPU microbatch cap
        checkpoint_segments=4,   # optional per-microbatch time checkpointing
        storage=deepwave.Storage(dtype=torch.bfloat16),  # optional bf16 snapshots
        pml_freq=freq,
        max_vel=max_vel,
    )
    loss = loss_fn(out.receiver_amplitudes, observed_data)
    loss.backward()

Each GPU runs its assigned shot chunks concurrently on its own CUDA stream,
and ``survey`` reassembles the full :class:`~deepwave.PropagatorOutput`
(including ``auxiliary_state`` so runs can be chained with
``initial_state=out``) on the primary device with exact reverse-mode gradient
parity against a monolithic call (both ``loss.backward()`` and
``torch.autograd.grad()`` are supported, including with
``checkpoint_segments=``). All propagator keyword arguments — including
``checkpoint_segments=`` and ``storage=`` / ``storage_mode=`` — are forwarded
directly to each micro-batch. ``survey`` does not take ``schedule="revolve"``
or ``max_checkpoints=`` (those belong to :func:`deepwave.checkpointing.revolve`
and :func:`deepwave.checkpointing.run_segments`); if you need binomial Revolve
checkpointing alongside multi-shot batching, loop over shot batches and call
``revolve`` on each batch, accumulating gradients before ``optimiser.step()``.

Using ``DataParallel``
----------------------

A direct way to divide shots over multiple GPUs is with `DataParallel <https://pytorch.org/docs/stable/generated/torch.nn.DataParallel.html>`_, which can be applied to the model as follows::

    class ReceiverModel(torch.nn.Module):
        def __init__(self, v_init, dx, dt):
            super().__init__()
            self.propagator = deepwave.Scalar(v_init, dx, requires_grad=True)
            self.dt = dt

        def forward(self, amplitudes, sources, receivers):
            return self.propagator(
                self.dt, source_amplitudes=amplitudes,
                source_locations=sources, receiver_locations=receivers,
            ).receiver_amplitudes

    propagator = torch.nn.DataParallel(ReceiverModel(v_init, dx, dt).cuda())
    receiver_amplitudes = propagator(
        source_amplitudes, source_locations, receiver_locations,
    )

Set ``requires_grad=True`` on the Deepwave module when optimising its model.
The module defaults to a fixed model, even if ``v_init`` requires a gradient;
that default avoids retaining model-gradient history during forward modelling.

No change is needed to the input, and the shot (batch) dimension is split
over the available GPUs to do the computation, but there is one wrinkle in
the output: with more than one GPU, ``DataParallel`` combines the per-GPU
results itself (``DataParallel.gather``) rather than letting Deepwave do it,
and it only knows how to do this for a plain ``torch.Tensor`` or a real
`namedtuple <https://docs.python.org/3/library/collections.html#collections.namedtuple>`_
whose fields are fixed by its class. Deepwave's return value,
:class:`deepwave.PropagatorOutput`, looks like a namedtuple (it supports
``out.receiver_amplitudes``, etc.) but is not one internally -- its field
names vary per call (they depend on the number of dimensions and, for
viscoacoustic, the number of relaxation mechanisms) rather than
being fixed by the class, which ``DataParallel``'s generic reconstruction
cannot handle. If your ``forward()`` returns the full ``PropagatorOutput``
directly (instead of pulling out just the tensor you need, as above) on more
than one GPU, ``DataParallel`` raises::

    deepwave.DeepwaveTypeError: PropagatorOutput cannot be reconstructed from
    a single iterable of values, which is what torch.nn.DataParallel.gather
    does when a module's forward() returns one. PropagatorOutput's field
    names vary per instance (they depend on ndim and, for
    viscoacoustic, on q_n_mechanisms), so they cannot be
    recovered from the class alone. Return plain tensors from forward()
    instead, e.g. `return out.receiver_amplitudes`. See
    docs/example_distributed.rst.

The fix is always the same: have ``forward()`` return the
individual tensor(s) you need (``out.receiver_amplitudes``, or a small tuple
of plain tensors if you need more than one field for e.g. a custom loss) --
see the fuller DataParallel example linked below.
(``DistributedDataParallel``, covered next, does not gather this way and has
no such restriction.)

This approach is convenient for simple cases. The PyTorch documentation
recommends `DistributedDataParallel
<https://pytorch.org/docs/stable/generated/torch.nn.parallel.DistributedDataParallel.html#torch.nn.parallel.DistributedDataParallel>`_.
It requires larger code changes, since more of the setup must be done
manually, but it can give better performance::

    import os

    def run_rank(rank, world_size, v_init, dx, dt,
                 source_amplitudes, source_locations, receiver_locations):
        torch.distributed.init_process_group("nccl", rank=rank, world_size=world_size)
        torch.cuda.set_device(rank)
        source_amplitudes = \
            torch.tensor_split(source_amplitudes, world_size)[rank].to(rank)
        source_locations = \
            torch.tensor_split(source_locations, world_size)[rank].to(rank)
        receiver_locations = \
            torch.tensor_split(receiver_locations, world_size)[rank].to(rank)
        propagator = torch.nn.parallel.DistributedDataParallel(
            deepwave.Scalar(v_init, dx, requires_grad=True).to(rank),
            device_ids=[rank]
        )
        out = propagator(dt, source_amplitudes=source_amplitudes,
                         source_locations=source_locations,
                         receiver_locations=receiver_locations)
        torch.distributed.destroy_process_group()


    if __name__ == "__main__":
        os.environ.setdefault("MASTER_ADDR", "localhost")
        os.environ.setdefault("MASTER_PORT", "12355")
        n_gpus = min(torch.cuda.device_count(), source_amplitudes.shape[0])
        if n_gpus == 0:
            raise RuntimeError("This example requires CUDA and at least one shot.")
        torch.multiprocessing.spawn(run_rank,
                                    args=(n_gpus, v_init, dx, dt,
                                          source_amplitudes, source_locations,
                                          receiver_locations),
                                    nprocs=n_gpus)

Fuller examples of both of these approaches (with thanks to Vladimir Kazei for testing them):

- `DataParallel example <https://github.com/ar4/deepwave/blob/master/docs/example_distributed_dp.py>`_
- `DistributedDataParallel example <https://github.com/ar4/deepwave/blob/master/docs/example_distributed_ddp.py>`_

Splitting 16 shots evenly across two GPUs (8 shots per rank) with
``DistributedDataParallel`` recovers the same model as a single-GPU full-survey
inversion while halving per-GPU shot memory and wall time:

.. image:: example_distributed.jpg

DDP averages gradients across ranks; it does not combine the loss values
returned by an optimiser closure. The full DDP example weights each rank's
mean loss by ``world_size * local_shots / total_shots`` before backpropagation
and averages those weighted losses across ranks before returning from the
LBFGS closure. This makes both the gradient and the returned loss correspond
to the full-survey mean, even for unequal shot partitions. A shared loss is
essential for LBFGS: rank-local stopping decisions can lead to different
numbers of closure calls and hang the next collective operation.

Both of the fuller examples above load the Marmousi model, like the
examples under :doc:`examples`'s "Using the Marmousi model" section --
run ``python docs/get_marmousi.py`` first; see :doc:`example_forward_model`
for what that does and why.

Shot-splitting is also the first of four memory levers (alongside shot
batching, ``storage_mode``/``storage_compression``, and
``checkpoint_segments``, the argument every propagator takes to run its time
axis as that many checkpointed segments) that compose to fit a 3-D problem
too large for one GPU across several -- see :doc:`example_flagship_3d` for a
complete, working composition and :doc:`scaling` for the measured numbers
behind it.
