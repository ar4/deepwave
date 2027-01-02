Composable operators (``deepwave.ops``)
=======================================

:mod:`deepwave.ops` exposes the differentiable building blocks behind
Deepwave's built-in propagators so researchers can prototype new wave
equations, rheologies, coupling terms, or imaging conditions directly in
Python while keeping native C/CUDA performance and exact discrete adjoints.

Available primitives
--------------------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Primitive
     - Role
   * - :func:`deepwave.ops.cpml_profiles`
     - Precompute CFS-C-PML or M-PML damping profiles for any spatial operator
   * - :func:`deepwave.ops.laplacian_cpml`
     - 1-D/2-D/3-D regular-grid FD Laplacian with C-PML memory updates
   * - :func:`deepwave.ops.staggered_grad_cpml`
     - Staggered-grid pressure gradient with C-PML / M-PML
   * - :func:`deepwave.ops.staggered_div_cpml`
     - Staggered-grid velocity divergence with C-PML / M-PML
   * - :func:`deepwave.ops.stress_divergence_cpml`
     - Elastic stress divergence with C-PML / M-PML
   * - :func:`deepwave.ops.symmetric_strain_rate_cpml`
     - Elastic symmetric strain rate with C-PML / M-PML
   * - :func:`deepwave.ops.apply_boundary`
     - Guard-ring boundary fills (``free``, ``rigid``, ``periodic``) with exact adjoint fold
   * - :func:`deepwave.ops.scatter_add`
     - Sparse differentiable source injection at integer grid indices (supports duplicate and masked indices)
   * - :func:`deepwave.ops.gather`
     - Sparse differentiable receiver sampling at integer grid indices
   * - :func:`deepwave.ops.revolve_time_loop`
     - Optimal Griewank–Walther binomial checkpointing over any custom step function

All eight differentiable spatial, boundary, and survey primitives (every entry
above except the setup helper :func:`~deepwave.ops.cpml_profiles` and the
checkpointing driver :func:`~deepwave.ops.revolve_time_loop`) run on the
compiled C/CUDA engine by default
(``backend="auto"``), support exact higher-order differentiation
(``create_graph=True`` / Hessian-vector products) on both compiled and eager
backends, and register pure-Python ``torch.library.custom_op`` bindings so
``torch.compile(fullgraph=True)`` fuses surrounding PyTorch arithmetic with the
native C/CUDA stencils without graph breaks. Under ``torch.func.vmap``,
``torch.func.jvp``, ``torch.autograd.forward_ad``, or ``backend="eager"``, they
automatically run on the matching pure-PyTorch path.

PML profile layouts, grid sizing, and memory variables
------------------------------------------------------

Build ``pml_profiles`` once before the time loop with
:func:`deepwave.ops.cpml_profiles`, matching ``grid=`` to the operator:

.. list-table::
   :header-rows: 1
   :widths: 34 22 44

   * - Operator
     - ``cpml_profiles(..., grid=)``
     - Profile list layout
   * - :func:`~deepwave.ops.laplacian_cpml`
     - ``"scalar"``
     - ``3 * ndim`` tensors ``[a, b, db, ...]`` per axis
   * - :func:`~deepwave.ops.staggered_grad_cpml`
     - ``"staggered_half"``
     - ``2 * ndim`` half-node tensors ``[a_h, b_h, ...]`` (supports ``mpml_fraction > 0``)
   * - :func:`~deepwave.ops.staggered_div_cpml`
     - ``"staggered_int"``
     - ``2 * ndim`` integer-node tensors ``[a, b, ...]`` (supports ``mpml_fraction > 0``)
   * - :func:`~deepwave.ops.stress_divergence_cpml`,
       :func:`~deepwave.ops.symmetric_strain_rate_cpml`
     - ``"elastic"``
     - ``4 * ndim`` tensors ``[a, b, a_h, b_h, ...]`` (supports ``mpml_fraction > 0``)

Unlike the built-in propagators, which pad ``pml_width`` outside the model
tensor you pass in, :mod:`deepwave.ops` works on the full padded grid that
you allocate yourself. The ``shape`` given to ``cpml_profiles`` therefore
includes the PML and the finite-difference guard cells on each face
(``accuracy // 2`` cells at each end for ``grid="scalar"``; ``accuracy // 2``
at the start and ``accuracy // 2 - 1`` at the end for staggered grids). Each
axis must leave at least one interior cell after subtracting the guard cells
and both ``pml_width`` entries, or ``cpml_profiles`` raises
:exc:`deepwave.DeepwaveValueError`.

Unlike the built-in propagators (which infer ``pml_freq`` from the source
spectrum when omitted), :func:`~deepwave.ops.cpml_profiles` defaults
``pml_freq`` to ``25.0`` when omitted; pass it explicitly for non-seismic
frequencies.

To enable multiaxial PML (M-PML) on staggered operators, pass
``mpml_fraction`` (a positive float, e.g. ``mpml_fraction=0.15`` — not
``mpml=True``) to :func:`~deepwave.ops.cpml_profiles`, and pass ``mpml=True``
(a boolean — not ``mpml_fraction``) to the staggered spatial operators
(:func:`~deepwave.ops.staggered_grad_cpml`,
:func:`~deepwave.ops.staggered_div_cpml`,
:func:`~deepwave.ops.stress_divergence_cpml`,
:func:`~deepwave.ops.symmetric_strain_rate_cpml`).

.. important::

   Every ``*_cpml`` operator returns the **already C-PML-corrected** spatial
   derivative (including the updated PML memory term), alongside the updated
   memory tensors (``psi_next`` / ``phi_next`` / ``zeta_next``). **Do not** add
   ``psi_next`` or ``phi_next`` a second time in your update equation — only
   pass them back into the next time step's state tuple.

Dimension-dependent tuple shapes and boundary grids
---------------------------------------------------

All spatial tensors use Deepwave's slowest-to-fastest axis convention
(``(y, x)`` in 2-D, ``(z, y, x)`` in 3-D) with a leading shot dimension
``[n_shots, *grid_shape]``:

- :func:`~deepwave.ops.stress_divergence_cpml` takes ``normal_stresses`` of
  length ``ndim`` (``(szz, syy, sxx)`` in 3-D, ``(syy, sxx)`` in 2-D,
  ``(sxx,)`` in 1-D), ``shear_stresses`` of length ``ndim * (ndim - 1) // 2``
  (``(szy, szx, syx)`` in 3-D, ``(syx,)`` in 2-D, ``()`` in 1-D), and optional
  ``mem`` of length ``ndim * ndim`` (9 in 3-D, 4 in 2-D, 1 in 1-D). It returns
  ``(divergences, mem_next)`` where ``divergences`` has length ``ndim``
  (``(div_y, div_x)`` in 2-D, ``(div_z, div_y, div_x)`` in 3-D) and
  ``mem_next`` has length ``ndim * ndim`` when PML is active or ``()`` when
  ``pml_profiles=None`` and ``mem=None``.
- :func:`~deepwave.ops.symmetric_strain_rate_cpml` takes ``velocities`` of
  length ``ndim`` (``(vy, vx)`` in 2-D, ``(vz, vy, vx)`` in 3-D) and optional
  ``mem`` of length ``ndim * ndim``, returning ``(normal_rates, shear_rates,
  mem_next)`` with lengths ``ndim``, ``ndim * (ndim - 1) // 2``, and
  ``ndim * ndim`` when PML is active (or ``()`` when ``pml_profiles=None`` and
  ``mem=None``). Inside :func:`~deepwave.ops.revolve_time_loop`, pre-allocate
  the PML memory tensors as zeros in the initial ``state`` tuple (``ndim``
  tensors per acoustic operator, ``ndim * ndim`` per elastic operator) so the
  state tuple keeps a fixed length across all steps.
- :func:`~deepwave.ops.apply_boundary` accepts ``grid="scalar"`` (regular
  nodal fields), ``grid="staggered_p"`` (integer-node pressure / normal
  stress fields), ``grid="staggered_v"`` (half-node acoustic velocity tuple),
  ``grid="elastic_s"`` (elastic normal + shear stress tuple, e.g.
  ``(syy, sxx, syx)`` in 2-D), or ``grid="elastic_v"`` (elastic particle
  velocity tuple), with exact discrete adjoints and
  ``torch.compile(fullgraph=True)`` support on all five grid types. Faces set
  to ``"pml"`` are left untouched. In a staggered time step with reflecting or
  periodic faces, call ``apply_boundary`` on each field right before the
  spatial operator that differentiates it: ``grid="staggered_p"`` before
  ``staggered_grad_cpml`` and ``grid="staggered_v"`` before
  ``staggered_div_cpml`` (or ``grid="elastic_s"`` before
  ``stress_divergence_cpml`` and ``grid="elastic_v"`` before
  ``symmetric_strain_rate_cpml``). For irregular elastic free-surface
  topography, set vacuum cells (``lamb = mu = buoyancy = 0``) directly in the
  material tensors as in :doc:`elastic`.

Off-grid sources and receivers with ``deepwave.Hicks``
------------------------------------------------------

:func:`~deepwave.ops.scatter_add` and :func:`~deepwave.ops.gather` operate on
**integer** locations (either flat 1-D indices ``[n_shots, n_pts]`` or integer
cell coordinates ``[n_shots, n_pts, ndim]``); passing a floating-point tensor
raises :exc:`deepwave.DeepwaveTypeError`. In addition,
:func:`~deepwave.ops.scatter_add` injects a single time step at a time, so
``amplitudes`` must have 2-D shape ``[n_shots, n_src]`` (pass the per-step
slice ``src[:, :, t]``, not the full 3-D ``[n_shots, n_src, nt]`` trace). To
place sources or receivers at fractional cell coordinates, construct
:class:`deepwave.Hicks` once outside the time loop (in padded-grid cell
coordinates) to precompute integer stencil locations and weights:

.. code-block:: python

    src_hicks = deepwave.Hicks(src_float_locs, halfwidth=4)
    rec_hicks = deepwave.Hicks(rec_float_locs, halfwidth=4)
    src_int_locs = src_hicks.get_locations()      # [n_shots, n_src_nodes, ndim], long
    rec_int_locs = rec_hicks.get_locations()      # [n_shots, n_rec_nodes, ndim], long
    src_weighted = src_hicks.source(src_amps)     # [n_shots, n_src_nodes, nt]

    # Inside the step (and inside torch.compile(fullgraph=True)):
    #   p = ops.scatter_add(p, src_weighted[:, :, t], src_int_locs)
    #   rec_t = ops.gather(p, rec_int_locs)
    # After the loop, map raw stencil samples back to the receiver points:
    #   receivers = rec_hicks.receiver(torch.stack(rec_list, dim=-1))

Passing ``src_int_locs`` and ``rec_int_locs`` into ``scatter_add`` / ``gather``
compiles cleanly with ``torch.compile(fullgraph=True)`` and composes with
:func:`~deepwave.ops.revolve_time_loop` (including differentiable float
positions via ``Hicks(..., differentiable=True)``). Do not call
``Hicks.source`` / ``Hicks.receiver`` inside a compiled step function.

Multi-component staggered step pattern
--------------------------------------

Package all evolving fields and PML memory variables into a flat state tuple
for :func:`deepwave.ops.revolve_time_loop`:

.. code-block:: python

    pml_half = ops.cpml_profiles((ny, nx), (dx, dx), dt, max_vel,
                                 pml_width=pml, grid="staggered_half", device=device)
    pml_int  = ops.cpml_profiles((ny, nx), (dx, dx), dt, max_vel,
                                 pml_width=pml, grid="staggered_int", device=device)

    def step_fn(t, state, inputs):
        # K, by, bx have shape [ny, nx] (or [n_shots, ny, nx]);
        # src has shape [n_shots, n_src, nt] (matching built-in propagators).
        K, by, bx, src = inputs
        p, vy, vx, psi_y, psi_x, phi_y, phi_x = state
        (dp_dy, dp_dx), (psi_y, psi_x) = ops.staggered_grad_cpml(
            p, (dx, dx), pml_profiles=pml_half, pml_width=pml, psi=(psi_y, psi_x)
        )
        vy = vy - dt * by * dp_dy
        vx = vx - dt * bx * dp_dx
        div, (phi_y, phi_x) = ops.staggered_div_cpml(
            (vy, vx), (dx, dx), pml_profiles=pml_int, pml_width=pml, phi=(phi_y, phi_x)
        )
        p = p - dt * K * div
        p = ops.scatter_add(p, src[:, :, t], src_loc, scale=1.0)
        return (p, vy, vx, psi_y, psi_x, phi_y, phi_x), ops.gather(p, rec_loc)

Neural constitutive coupling and ``torch.compile``
--------------------------------------------------

Every primitive in :mod:`deepwave.ops` is a standard differentiable PyTorch
custom operator, so a :class:`torch.nn.Module` can sit directly inside the
step update. Two details matter when combining that with
:func:`~deepwave.ops.revolve_time_loop` and ``torch.compile(fullgraph=True)``:

1. **Pass trainable module parameters through ``inputs``.**
   ``revolve_time_loop`` only differentiates tensors that appear in ``state``
   or in ``inputs`` as a standard PyTorch pytree (``Tensor``, ``tuple``,
   ``list``, ``dict``, or ``NamedTuple``). Passing an ``nn.Module`` inside
   ``inputs`` or closing over its parameters inside ``step_fn`` raises
   :exc:`deepwave.DeepwaveValueError` rather than silently dropping their
   gradients. Extract ``dict(net.named_parameters())`` (plus any
   ``dict(net.named_buffers())`` for modules such as ``BatchNorm``) into
   ``inputs`` and pass the module object ``net`` to
   ``torch.func.functional_call`` inside the step (closing over ``net`` solely
   for ``functional_call`` is permitted, and ``dict(net.named_parameters())``
   aliases the module's leaf parameters so ``backward()`` populates
   ``net.*.grad`` directly).
2. **Compile the time-independent step core, not ``step_fn(t, ...)`` or the
   outer loop.** Slice ``src[:, :, t]`` in a plain Python wrapper and pass the
   per-step slice to the compiled core. Decorating ``step_fn`` directly
   causes TorchDynamo to specialise on the Python ``int`` ``t`` and hit its
   recompile limit after 8 steps; conversely, wrapping ``revolve_time_loop``
   inside ``torch.compile`` falls back to direct unrolling without binomial
   checkpointing.

.. code-block:: python

    from torch.func import functional_call

    net = torch.nn.Sequential(
        torch.nn.Conv2d(1, 8, kernel_size=1),
        torch.nn.GELU(),
        torch.nn.Conv2d(8, 1, kernel_size=1),
    )

    @torch.compile(fullgraph=True)
    def compiled_step(u_curr, u_prev, psi_y, psi_x, zeta_y, zeta_x, v, src_t, net_params):
        lap, (psi_y, psi_x), (zeta_y, zeta_x) = ops.laplacian_cpml(
            u_curr, (dx, dx), pml_profiles=pml_prof, pml_width=pml,
            psi=(psi_y, psi_x), zeta=(zeta_y, zeta_x),
        )
        correction = functional_call(net, net_params, (u_curr.unsqueeze(1),)).squeeze(1)
        u_next = 2 * u_curr - u_prev + (v * dt) ** 2 * (lap + correction)
        u_next = ops.scatter_add(u_next, src_t, src_loc, scale=1.0)
        return (u_next, u_curr, psi_y, psi_x, zeta_y, zeta_x), ops.gather(u_next, rec_loc)

    def step_fn(t, state, inputs):
        v, src, net_params = inputs
        return compiled_step(*state, v, src[:, :, t], net_params)

    net_params = dict(net.named_parameters())
    final_state, rec_list = ops.revolve_time_loop(
        step_fn, init_state, (v, src, net_params), nt, n_checkpoints=16
    )

See :doc:`example_custom_pde` (damped scalar PDE) and :doc:`example_tti_ops`
(2-D acoustic TTI inversion fused with ``torch.compile(fullgraph=True)``) for
runnable custom-PDE inversions with figures.

API reference
-------------

.. automodule:: deepwave.ops
   :members:
   :undoc-members:
