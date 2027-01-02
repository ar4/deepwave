Using ``torch.func`` and ``torch.compile``
==========================================

Deepwave composes directly with PyTorch's functional transforms
(:mod:`torch.func`) and compiler (:func:`torch.compile`) on the fast C/CUDA
backend:

* **Compiled ``vmap``, ``grad``, ``vjp``, ``jacrev``, and ``vmap(grad)``:**
  All ten compiled propagators natively lower ``torch.func.vmap`` (and composed
  ``vmap(grad(...))``) into their multi-shot C/CUDA kernel with no Python loop.
  You can ``vmap`` over property models, source amplitudes, and initial
  wavefields in any combination. Vmapping integer source or receiver locations
  is not supported and raises :exc:`deepwave.DeepwaveNotImplementedError`
  (vary geometries along the native shot dimension instead).
* **Compiled ``torch.compile(fullgraph=True)``:** All ten compiled propagators
  and all eight differentiable :mod:`deepwave.ops` primitives register
  ``torch.library.custom_op`` bindings so neural networks, parameterisations,
  and misfit functions fuse around native C/CUDA propagation with zero graph
  breaks (pass an explicit ``max_vel=``).
* **Forward-mode AD (``torch.func.jvp`` / ``torch.autograd.forward_ad``):**
  Runs natively on the compiled C/CUDA backend for ``scalar``, ``acoustic``,
  and ``elastic`` (accepting tangents on models, source amplitudes, and initial
  wavefields, routing through the Born machinery). The other seven propagators
  and composed ``vmap(jvp)`` run with ``backend="eager"``.
* **``max_vel`` under ``vmap`` and ``torch.compile``:** Pass ``max_vel=``
  whenever a model that sets the maximum wave speed is batched by ``vmap``
  (listed per propagator in :doc:`capabilities`) or whenever wrapping a call in
  ``torch.compile(fullgraph=True)``. Under standalone ``grad``, ``jacrev``, or
  ``jvp``, ``max_vel`` remains optional (though pinning it is still good
  practice in inversions).

.. _born-is-jvp:

Forward-mode AD on the fast backend: ``scalar_born`` *is* the JVP
-----------------------------------------------------------------

``scalar_born`` *is* the exact discrete forward-mode derivative (JVP) of
``scalar`` with respect to the velocity model, and both run on the compiled
C/CUDA backend. Define a fast-backend wrapper::

    def forward_fast(v):
        return deepwave.scalar(
            v, dx, dt,
            source_amplitudes=source_amplitudes,
            source_locations=source_locations,
            receiver_locations=receiver_locations,
            pml_freq=freq, max_vel=2000,
        ).receiver_amplitudes

For a background model ``v`` and perturbation ``dv``::

    primal, tangent = torch.func.jvp(forward_fast, (v,), (dv,))

agrees, to floating-point rounding, with the explicit Born call::

    out = deepwave.scalar_born(
        v, dx, dt,
        dv=dv,
        source_amplitudes=source_amplitudes,
        source_locations=source_locations,
        sc_receiver_locations=receiver_locations,
        bg_receiver_locations=receiver_locations,
        pml_freq=freq,
        max_vel=2000,
    )
    bg_receivers = out.bg_receiver_amplitudes   # == primal
    sc_receivers = out.sc_receiver_amplitudes   # == tangent

This equivalence holds even when ``dv`` overlaps the source cell or sits on the
outermost model border (extended into the PML identically to ``v``). Pin
``max_vel`` and ``pml_freq`` so the CFL time step and PML profile stay fixed
under the perturbation.

Because ``scalar``, ``acoustic``, and ``elastic`` all support compiled
``jvp`` and ``vjp`` (excluding ``elastic(surface_method="pm")`` and nested
forward-mode transforms, which require ``backend="eager"``), a Gauss-Newton
Hessian-vector product :math:`J^\top J\,\delta v` (for an
:math:`\tfrac{1}{2}\|F(v) - d_{\text{obs}}\|_2^2` least-squares misfit) takes
three lines on the compiled backend (with ``max_vel`` pinned)::

    _, jvp_out = torch.func.jvp(forward_fast, (v,), (dv,))
    _, vjp_fn = torch.func.vjp(forward_fast, v)
    (gn_hvp,) = vjp_fn(jvp_out)

.. image:: example_torch_func_jvp.jpg

Compiled ``vmap`` and ``vmap(grad)``
------------------------------------

``torch.func.vmap`` lowers any leading batch dimension directly into Deepwave's
multi-shot C/CUDA kernel::

    def loss_fn(v):
        out = deepwave.scalar(
            v, dx, dt,
            source_amplitudes=source_amplitudes,
            source_locations=source_locations,
            receiver_locations=receiver_locations,
            pml_freq=freq, max_vel=2000,
        )
        return (out.receiver_amplitudes ** 2).sum()

    # Per-model gradients for a batch of velocity models on the compiled backend:
    grads = torch.func.vmap(torch.func.grad(loss_fn))(v_batch)

Because :class:`deepwave.PropagatorOutput` and :class:`deepwave.AuxiliaryState`
are registered PyTorch pytrees, transformed functions can return either a
tensor (such as ``forward_fast`` above) or the whole output (retaining named
fields, ``info``, and continuation state)::

    batched_rec = torch.func.vmap(forward_fast)(v_batch)
    # batched_rec.shape == (len(v_batch), n_shots, n_receivers, nt)

    batched_out = torch.func.vmap(
        lambda v: deepwave.scalar(
            v, dx, dt,
            source_amplitudes=source_amplitudes,
            source_locations=source_locations,
            receiver_locations=receiver_locations,
            pml_freq=freq, max_vel=2000,
        )
    )(v_batch)
    # batched_out.receiver_amplitudes.shape == (len(v_batch), n_shots, n_receivers, nt)

For batched sensitivity analysis (``vmap(jvp)`` over a batch of perturbations),
use ``backend="eager"`` on the inner wrapper (or call ``scalar_born`` directly
with a batched ``dv`` on the compiled backend)::

    def forward_sim(v):
        return deepwave.scalar(
            v, dx, dt,
            source_amplitudes=source_amplitudes,
            source_locations=source_locations,
            receiver_locations=receiver_locations,
            pml_freq=freq, max_vel=2000, backend="eager",
        ).receiver_amplitudes

    def get_jvp(tangent):
        return torch.func.jvp(forward_sim, (v_bg,), (tangent,))[1]

    out_vmap = torch.func.vmap(get_jvp)(scatter_batch)

.. image:: example_torch_func_vmap_jvp.jpg

.. _reverse-mode-torch-func:

Reverse-mode transforms and ``torch.compile``
---------------------------------------------

:func:`torch.func.grad`, :func:`torch.func.vjp`, and :func:`torch.func.jacrev`
run natively on the compiled C/CUDA backend for all ten propagators. For
:func:`torch.func.hessian` (double-backward through ``jacrev``), ``scalar``,
``acoustic``, and ``elastic`` support compiled second-order gradients via
``torch.autograd.grad(..., create_graph=True)`` (see :doc:`example_hessian`),
while the other seven propagators require ``backend="eager"``.

To fuse a neural-network parameterisation or custom loss with native C/CUDA
propagation, decorate the combined step with ``torch.compile(fullgraph=True)``
and pin ``max_vel``::

    @torch.compile(fullgraph=True)
    def step(latent):
        v = 1500.0 + 500.0 * torch.sigmoid(net(latent))
        out = deepwave.scalar(
            v, dx, dt,
            source_amplitudes=source_amplitudes,
            source_locations=source_locations,
            receiver_locations=receiver_locations,
            pml_freq=freq, max_vel=2000.0,
        )
        return torch.nn.functional.mse_loss(out.receiver_amplitudes, observed)

See :doc:`capabilities` for the exact per-propagator transform matrix.

`Full example code <https://github.com/ar4/deepwave/blob/master/docs/example_torch_func.py>`_
