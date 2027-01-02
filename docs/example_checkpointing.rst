Further reducing memory consumption with checkpointing
======================================================

The best ways to reduce memory requirements are to :doc:`use batches of shots <example_rtm>`, or to :doc:`compress and/or store intermediate data on disk <example_storage>`. An alternative means of reducing memory requirements, at the cost of increased computation (and code complexity), is to use checkpointing.

Calculating gradients with respect to the velocity model requires access to the forward wavefield, sampled at at least the Nyquist frequency, during backpropagation. Deepwave achieves this by storing snapshots of the forward wavefield in memory. Storing these snapshots is usually responsible for most of Deepwave's memory requirements.

PyTorch's `checkpoint <https://pytorch.org/docs/stable/checkpoint.html>`_
utility calls the specified function with the provided input arguments, and
saves only those input arguments rather than the function's internal
snapshots, reducing memory consumption. During backpropagation, each
checkpointed function runs again when needed, and it is this second run
that saves the snapshots for that segment. Dividing the forward propagation
into five time segments and checkpointing each one therefore gives the same
result as not using checkpoints within floating-point round-off, since
segmentation can change the order of floating-point operations, while only
ever needing to store
snapshots for one fifth of the time steps at a time. The saving in memory
costs more computation, however, because the forward propagation is now
done twice: once for all segments up front, as usual, and again for each
segment during backpropagation.

You do not have to arrange any of that yourself. Every Deepwave propagator
takes a ``checkpoint_segments`` argument: passing ``checkpoint_segments=5``
splits the propagation into five contiguous time segments, threads each
segment's final wavefields (including the absorbing boundary's memory
variables, carried opaquely in ``auxiliary_state``) into the next as its
initial state, and wraps every segment except the last in PyTorch's
``checkpoint``. The last segment is deliberately not checkpointed: its
history is needed immediately, so recomputing it would cost time and save no
memory. What comes back is the ordinary
:class:`~deepwave.PropagatorOutput` of the whole run -- the same receiver
amplitudes, the same ``info``, the same final state that the unsegmented
call returns -- so the only line of an inversion that changes is the
propagator call itself. As in :doc:`the increasing frequency FWI example
<example_fwi>`, a function constrains the velocity model to a desired range
and lowpass filters the amplitudes, but, to keep this example simple, only
one cutoff frequency is used::

    for epoch in range(n_epochs):
        def closure():
            optimiser.zero_grad()
            v = model()
            out = scalar(
                v,
                dx,
                dt,
                source_amplitudes=source_amplitudes,
                source_locations=source_locations,
                receiver_locations=receiver_locations,
                pml_freq=freq,
                max_vel=max_vel,
                checkpoint_segments=n_segments,
            )
            receiver_amplitudes = filt(taper(out.receiver_amplitudes))
            loss = 1e6 * loss_fn(receiver_amplitudes, observed_data)
            loss.backward()
            return loss

        optimiser.step(closure)

A complication that ``checkpoint_segments`` handles for you is that Deepwave
may need a smaller time step than the one you specify, to satisfy the `CFL
condition
<https://en.wikipedia.org/wiki/Courant%E2%80%93Friedrichs%E2%80%93Lewy_condition>`_.
When this happens, Deepwave upsamples the source amplitudes internally (and
then downsamples the receiver amplitudes) with a global FFT. Upsampling a
segment of the source amplitudes on its own does not give the same result as
upsampling all of the time samples together, so a hand-rolled segmentation
has to upsample the source before dividing it into segments. A segmented run
does this for you: it works out the time step interval needed to satisfy the
CFL condition (resolving an omitted ``max_vel`` once through the propagator's
preparation), upsamples the whole source once, drives each segment at
the internal time step, and downsamples the assembled receiver amplitudes
once at the end. The segmented result therefore matches an unsegmented call,
and the observed data needs no resampling.
``model_gradient_sampling_interval`` is scaled internally at the same time, so
that snapshots of the forward wavefield are still only stored at the rate the
user's ``dt`` needs, rather than at the finer internal rate.

If you set ``model_gradient_sampling_interval`` yourself, every segment must
be a whole number of sampling periods long. Each segment restarts the
sampling phase at 0, so a boundary that splits a sampling period would sample
the model gradient at the wrong steps. Rather than leave that trap set, a
misaligned split raises ``DeepwaveValueError`` in the forward pass, naming the
offending segment, listing the segment lengths, and suggesting a segment count
that divides evenly (``nt=300`` with
``model_gradient_sampling_interval=4`` works at ``checkpoint_segments=5``,
whose segments are 60 steps each, and fails at ``checkpoint_segments=7``,
whose first segment is 43). The check is skipped when no model gradient will
be computed, since there is then nothing for the interval to sample.

The recovered model differs from :doc:`example_fwi` only because this script uses data up to 10 Hz, not because of checkpointing (which preserves forward outputs and gradients to floating-point rounding).

.. image:: example_checkpointing.jpg

Checkpointing is probably only worth considering if you do not have enough
memory to run backpropagation on even one shot at a time. Otherwise it is
likely more efficient to divide the input into batches, run them one at a
time, and accumulate the gradient over them, as in :doc:`the RTM example
<example_rtm>`; even then, :doc:`compression or disk storage
<example_storage>` might be preferable.

The general driver and Revolve binomial checkpointing
-----------------------------------------------------

``checkpoint_segments=`` is a shorthand for
:func:`deepwave.checkpointing.run_segments`. Reach for ``run_segments``
directly when you need unequal segment lengths (``seg_lengths=``), a
``segment_callback`` at segment joins, streaming without retaining traces
(``combine=False``), host-offloaded boundary states
(``checkpoint_device="cpu"``), or optimal Griewank–Walther binomial
checkpointing.

With uniform checkpointing (``checkpoint_segments=k``), storing ``k`` segment
boundaries costs memory linear in ``k`` and roughly doubles forward compute.
For very long propagations (e.g. 3-D FWI with thousands of time steps), call
:func:`deepwave.checkpointing.revolve` (or
``run_segments(..., schedule="revolve", max_checkpoints=c)``) — ``schedule=``
and ``max_checkpoints=`` belong to ``run_segments`` / ``revolve``, not to
individual propagators — to cap the number of live checkpoints to ``c``
(typically 4–8) while keeping recomputation logarithmic in the number of
segments::

    from deepwave.checkpointing import revolve

    out = revolve(
        scalar,
        v,
        dx,
        dt,
        n_segments=16,
        max_checkpoints=4,
        source_amplitudes=source_amplitudes,
        source_locations=source_locations,
        receiver_locations=receiver_locations,
        pml_freq=freq,
        max_vel=max_vel,
    )

``revolve`` takes the exact positional and keyword arguments of the propagator
itself (models, ``grid_spacing``, ``dt``, and survey keywords — omit ``nt=``
when supplying ``source_amplitudes``), matches an unsegmented run to
floating-point rounding (both forward outputs and reverse-mode gradients,
via either ``loss.backward()`` or ``torch.autograd.grad()``), handles
whole-record CFL resampling automatically, and works with all ten
propagators. It does not support second-order differentiation
(``create_graph=True``) or repeated backward passes via
``backward(retain_graph=True)`` (the second backward raises); use
``checkpoint_segments=`` (or ``run_segments(..., schedule="uniform")``) for
Hessian-vector products. By contrast, the
lower-level :func:`~deepwave.checkpointing.run_segments` takes
``(propagator, [model, ...], dx, dt, {"source_amplitudes": ...}, n_segments=...)``
plus ``checkpoint=True`` (or ``schedule="revolve"``).

If you need custom per-segment logic beyond that, drive the segments in your
own loop with ``torch.utils.checkpoint.checkpoint(..., use_reentrant=False)``;
upsample the whole source record before chunking and downsample the assembled
receiver trace afterwards (see :ref:`gradient-checkpointing`).

`Full example code <https://github.com/ar4/deepwave/blob/master/docs/example_checkpointing.py>`_
