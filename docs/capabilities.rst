Capability matrix
==================

Deepwave's ten propagators share a common calling convention but do not all
support the same options: which dimensionalities, which ``backend``
values, which boundary faces, ``mpml_fraction``, ``surface_method``, batching
(``torch.func.vmap``), second-order differentiation (``create_graph``),
forward-mode AD (``torch.func.jvp``), and the callback hooks. The tables
below answer "does propagator X support Y?" in one place. Use this page once
you already know which propagator you want, to check whether a specific
option is available on it before relying on the combination.

**Physics options belong to the propagators that implement them.** Shared
discretisation, boundary, storage, and callback keywords appear on all ten
propagators with the same defaults. Physics-specific options
(``mpml_fraction``, ``surface_method``, ``q_freq``, ``q_n_mechanisms``,
``q_band``) are accepted only on the propagators whose physics use them, and
``deepwave.spec(name).supported_options`` reports the exact set for any
propagator programmatically. On :mod:`deepwave.viscoacoustic` and
:mod:`deepwave.viscoelastic`, ``q_freq`` is required when
``q_n_mechanisms == 1`` and ``q_band`` is required when
``q_n_mechanisms > 1``. The "yes"/"no" cells in the table below reflect this
per-propagator support directly.

The cells are per-option answers, **not an unrestricted product of rows and
columns**. The backend selected for one option can rule out another — for
example, requesting ``backend="eager"`` for a ``torch.func`` transform rules
out native disk storage and lossy compression because eager does not implement
those facilities. The runtime guards decide the full call and raise rather than
silently dropping an option.

**How this page stays accurate.** The generated table reads declared support
from ``PropagatorSpec`` and the finite set of family contracts in
``deepwave._capabilities``. Building documentation does not run a propagation
or infer support from a caught exception. ``tests/test_capabilities.py``
compares runtime probes with those declarations and independently checks
selected option intersections. A promised feature that raises unexpectedly
therefore fails validation instead of disappearing from this table. Each
individual cell describes a supported contract; the runtime guards still
decide combinations of options.

A few columns need more explanation than a table cell can hold:

Status
    The propagator's stability tier, as defined by the :doc:`stability`
    policy. It is a documentation label: ``experimental`` propagators are
    exported, documented and tested exactly like the others, and the
    interface promise Deepwave makes is identical on all
    ten -- no call emits a warning about its own maturity. The six newer
    propagators -- ``acoustic_born``, ``acoustic_vti``, ``viscoacoustic``,
    ``elastic_born``, ``elastic_vti`` and ``viscoelastic`` -- are
    ``experimental``; the four released in
    ``v0.0.27`` (``scalar``, ``scalar_born``, ``acoustic``, ``elastic``) are
    ``stable``. The :mod:`deepwave.transducers` and :mod:`deepwave.ops`
    modules and the ``elastic``/``Elastic`` ``surface_method="pm"`` option are
    ``provisional`` -- see :doc:`stability` for the full per-name list.

mpml_fraction
    Implemented only by the propagators whose physics can actually provoke
    the CFS-C-PML corner instability M-PML cures: the elastic family
    (``elastic``, ``elastic_born``, ``elastic_vti``, ``viscoelastic``) and
    ``acoustic_vti`` (the pseudo-acoustic reduction of ``elastic_vti``). The
    isotropic scalar/acoustic propagators -- including ``acoustic_born`` and
    ``viscoacoustic`` -- have no shear waves and no free-surface waveguide
    mode (see :doc:`boundaries`), so they do not take an ``mpml_fraction``
    keyword argument. Starting in Deepwave
    ``0.2.0``, every ``mpml_fraction``-supporting propagator — including
    ``elastic_born`` and ``viscoelastic`` — supports M-PML natively on both
    compiled (CPU/CUDA) and eager backends.

Storage modes
    ``storage_mode`` controls where wavefield snapshots needed for the
    backward pass are kept (``"device"``, ``"cpu"``, ``"disk"``, or
    ``"none"`` to keep no history, which rules out model gradients). The compiled backend's
    ``StorageManager`` supports all four for every propagator that has a
    compiled backend at all; the pure-Python ``eager``/``torch_compile``
    backends run their own native-autograd time loop with
    no ``StorageManager`` and so accept ``"device"`` only, for every
    propagator. Use ``backend="compiled"`` to require offload or compression;
    ``"auto"`` also selects it where all requested options have compiled
    implementations. The two Born families additionally reject every
    differentiable input under ``storage_mode="none"`` when gradients are
    enabled; inside ``torch.no_grad()``, ``storage_mode="none"`` succeeds on
    all ten propagators even if leaf model tensors have ``requires_grad=True``.

Backends
    ``backend="auto"`` (the default) selects native C/CUDA execution for all
    ten propagators (including ``viscoelastic``, ``elastic_born`` with
    ``mpml_fraction > 0``, and 2-D/3-D ``elastic(surface_method="pm")``). It
    does not search backends for arbitrary autodiff transforms. Request
    ``backend="eager"`` explicitly for eager-only transforms.

    ``out.info.backend`` reports the concrete backend that actually ran (never
    ``"auto"``), and ``backend="compiled"`` asserts native execution.

    ``backend="compiled"`` raises
    ``deepwave.DeepwaveNotImplementedError``, naming the propagator, dtype,
    ndim, device and the option at fault, wherever the compiled kernel is
    unavailable, rather than resolving around it the way ``"auto"`` does.
    ``"torch_compile"`` (``torch.compile`` over the eager reference
    implementation) is deprecated in ``0.2.0`` and scheduled for removal in
    ``0.4.0``; use outer ``torch.compile(..., fullgraph=True)`` with
    ``backend="auto"`` (or ``backend="eager"`` for eager-only transforms)
    instead.
    Batching (``vmap``) and
    forward-mode AD (``jvp``) behave differently again on the compiled
    backend -- see those columns below.

Boundary faces accepted
    Which ``boundary`` face configurations the propagator **accepts and
    runs**. Each face type is called on its own (``boundary=["free"] * 4`` and
    so on, with ``pml_width=0`` on every face for the non-absorbing types),
    and then one mixed per-face combination is called as well, since accepting
    each type individually is not by itself evidence that they can be
    combined. ``free`` and ``rigid`` are each probed twice, on every face and
    on the low faces alone (the beginning of each axis, with the high faces
    left as zero-width ``pml``), because that is the distinction Deepwave
    makes: a guard-ring fill that conserves a discrete energy on the low side
    of an axis need not conserve on the high side. Every one of those calls is
    made on both the default and the ``eager`` backend, and the cell names the
    backends that ran it. See :doc:`boundaries` for what each face type means
    and for its measured reflection coefficient.

    **This column is probed at the default** ``accuracy`` **of 4.** The
    low-face restriction on ``free`` (acoustic family) and on ``rigid``
    (elastic family) applies from ``accuracy=4`` upwards only; at
    ``accuracy=2`` those propagators accept the face on either side of an
    axis. :ref:`boundary-faces-accepted` states the whole rule, and is the
    page to read before relying on a face.

    **"Accepted" is not an accuracy guarantee.** The probe behind this column
    runs a handful of time steps on a 10-cell grid: enough to establish that a
    configuration is implemented and does not raise, and nothing more. It is,
    however, now a statement about long-run stability as well, because a face
    Deepwave accepts is one whose fill was measured to conserve a discrete
    energy: a face that does not conserve raises
    :class:`deepwave.DeepwaveNotImplementedError` during argument validation
    instead of running and growing. The measurement is
    ``benchmarks/boundary_energy.py``.

Batching (vmap)
    ``torch.func.vmap`` (and composed ``vmap(grad(...))``) works natively on
    both the compiled C/CUDA backend and the eager backend for all ten
    propagators. Models, source amplitudes, and initial wavefields can be
    vmapped in any combination; the compiled backend lowers the batch axis
    directly into its multi-shot ``B * S`` kernel without a Python loop.
    Vmapping integer source or receiver locations is rejected with
    :class:`deepwave.DeepwaveNotImplementedError` (batch varying geometries
    over the shot dimension instead).

    ``max_vel`` must be supplied whenever a model that the maximum wave speed
    is computed from is batched by ``torch.func.vmap``: a batched tensor has
    no single scalar maximum, whereas ``max_vel`` pins one upper bound for the
    whole call. Under ``grad``, ``jacrev``, and ``jvp`` the values stay
    readable, so ``max_vel`` remains optional.

    .. list-table:: Models the maximum wave speed is read from
       :header-rows: 1
       :widths: 30 70

       * - Propagator
         - Models
       * - ``scalar``
         - ``v``
       * - ``scalar_born``
         - ``v``
       * - ``acoustic``
         - ``v``
       * - ``acoustic_born``
         - ``v``
       * - ``viscoacoustic``
         - ``v``, ``q``
       * - ``acoustic_vti``
         - ``c11``, ``c13``, ``c33``, ``buoyancy``
       * - ``elastic``
         - ``lamb``, ``mu``, ``buoyancy``
       * - ``elastic_born``
         - ``lamb``, ``mu``, ``buoyancy``
       * - ``elastic_vti``
         - ``c11``, ``c13``, ``c33``, ``c55``, ``buoyancy``, and ``c66`` in 3-D
       * - ``viscoelastic``
         - ``lamb``, ``mu``, ``buoyancy``, ``q_k``, ``q_s``

Second-order (create_graph)
    Double-backward: differentiating a gradient again, which is what
    ``torch.autograd.grad(..., create_graph=True)`` asks for. Hessian-vector
    products, Gauss-Newton and truncated-Newton inversion, and second-order
    optimisers all need it. It works on the ``eager`` backend for every
    propagator, because PyTorch's own autograd builds the second-order graph
    from the eager reference implementation's operations generically, with
    nothing for Deepwave to derive.

    The compiled backend has to be told how. Its backward pass is a
    hand-derived adjoint that enters C/CUDA through ``ctypes``, not a graph
    autograd can differentiate again, so double-backward works there only
    where a second-order rule has been derived by hand: ``scalar``,
    ``acoustic`` and ``elastic``. Every other propagator raises on the
    compiled backend rather than returning the zeros that differentiating
    through an opaque call would otherwise produce -- for ``scalar_born``,
    for example (wrapped here; the real message is one line)::

        RuntimeError: Second-order differentiation (double-backward /
        Hessian-vector products) is not implemented for the scalar_born
        propagator. Its hand-derived adjoint has no analytic second-order
        path, so attempting to differentiate through its backward pass (for
        example, calling torch.autograd.grad(..., create_graph=True) and then
        differentiating the resulting gradient) would silently return
        incorrect (typically zero) results rather than the true second-order
        derivative. Deepwave therefore raises this error instead of returning
        a wrong answer. The scalar, acoustic, and elastic propagators do
        support correct second-order differentiation (create_graph=True) on
        the compiled backend. For scalar_born, compute Hessian-vector
        products via finite differences of first-order gradients (perturb the
        model, recompute the gradient, and take the difference). Native
        second-order support may be added in a future release.

    ``backend="eager"`` is the other way out, at the eager backend's usual
    cost in speed. On ``elastic``, ``mpml_fraction > 0`` supports compiled
    double-backward natively, while ``surface_method="pm"`` raises
    :class:`deepwave.DeepwaveNotImplementedError` for double-backward on the
    compiled backend and points at ``backend="eager"``.

jvp (forward-mode AD)
    Works generically on every propagator's eager backend (plain
    differentiable PyTorch operations support forward-mode AD without any
    special-casing). On the compiled backend (what ``"auto"``, the default,
    resolves to), only ``scalar``, ``acoustic``, and ``elastic`` (with
    ``surface_method="ivm"``) have a hand-derived Born-based ``jvp`` rule;
    ``elastic(surface_method="pm")``, nested forward-mode / ``vmap(jvp)``
    transforms, and the other seven compiled propagators raise an actionable
    :exc:`deepwave.DeepwaveNotImplementedError` or
    :exc:`deepwave.DeepwaveRuntimeError` pointing at ``backend="eager"``
    instead of PyTorch's generic "implement the jvp function" error.

Callbacks
    ``forward_callback`` is supported by every propagator (it has no
    dependency on the shared step-based engine that ``backward_callback``
    needs). ``backward_callback`` works on every propagator that has a
    compiled backend -- but, on the *eager* backend specifically, only
    ``scalar`` supports it; every other propagator's eager backend rejects a
    ``backward_callback`` outright. ``get_wavefield(role="forward")`` (the
    reconstructed-forward-wavefield lookup inside a ``backward_callback``,
    for building custom imaging conditions) is narrower still: it is a
    ``scalar``-only capability, on both of ``scalar``'s backends. Every
    other propagator's ``backward_callback`` can only see the adjoint
    wavefield, not the forward one; use a ``forward_callback`` to record the
    forward field instead. ``backward_callback_needs_forward_wavefield`` is
    accepted on :func:`deepwave.scalar`; check
    ``deepwave.spec(propagator).has_forward_wavefield`` to query support
    without making a call. A ``backward_callback``
    fires on its usual schedule on every backend even when the output
    being differentiated turns out to be unused and autograd has only an
    undefined (identically zero) gradient to propagate: the adjoint
    wavefield it is given is then a tensor of zeros, never ``None``. See
    :class:`deepwave.CallbackState`.

Outer ``torch.compile``, ``torch.export`` and CUDA graphs
---------------------------------------------------------

**Outer** ``torch.compile`` **(including** ``fullgraph=True`` **) is supported
natively across all ten compiled propagators and all eight differentiable**
:mod:`deepwave.ops` **primitives.** Deepwave registers pure-Python
``torch.library.custom_op`` wrappers (with exact ``register_fake`` and
``register_autograd`` rules, keeping ``libdeepwave_C.so`` free of ``libtorch``
linkage) so TorchDynamo and TorchInductor can fuse surrounding neural networks,
parameterisations, and misfit functions with native C/CUDA propagation without
graph breaks:

* Pass an explicit ``max_vel=`` so velocity-bound checks do not perform
  data-dependent host reads during tracing.
* Use ``storage_mode="device"`` (default, including
  ``Storage(dtype=torch.bfloat16)`` and ``lossy_compression=True``) or
  ``storage_mode="none"``, without Python callbacks or
  ``surface_method="pm"``; those options fall back cleanly through a graph
  break when ``fullgraph=False``.
* Out-of-bounds and duplicate source/receiver locations are still enforced at
  runtime inside a non-eliminable ``deepwave::validate_locations`` custom op
  (unless ``check_inputs=False`` is passed for zero-synchronisation execution).
* The deprecated ``backend="torch_compile"`` **option** (removal in ``0.4.0``)
  is distinct: it compiles Deepwave's eager PyTorch reference kernels instead
  of calling the compiled C/CUDA engine.

**CUDA Graph capture** (``torch.cuda.CUDAGraph``) is supported across all ten
compiled propagators (forward and forward+backward) and all differentiable
:mod:`deepwave.ops` primitives when host-synchronising checks are disabled:
pass explicit ``max_vel=`` and ``pml_freq=``, ``check_inputs=False``,
``check_output_finite=False``, **integer (``torch.long``) or pre-built
:class:`~deepwave.Hicks` locations** (floating-point location tensors on CUDA
sync to check node alignment even with ``location_interpolation="none"``), and
``storage_mode="device"`` (uncompressed, ``dtype=torch.bfloat16``, or
``lossy_compression=True``) or ``storage_mode="none"``. Offload modes
(``"cpu"`` / ``"disk"``) and host-synchronising checks cannot be captured.
See :doc:`usage` for a minimal capture snippet.

``torch.export`` is not supported for compiled propagators (it cannot serialise
the C/CUDA ``ctypes`` dispatch).

.. include:: _generated/capabilities_table.rst
