.. _backends:

Backends
========

Every one of the ten propagators takes a ``backend`` argument selecting how the
time loop executes:

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Value
     - Behaviour

   * - ``"auto"``
     - Default. Uses the compiled C/CUDA native engine for all ten propagators.

   * - ``"compiled"``
     - Strictly requires the compiled C/CUDA native engine; raises if an
       option combination is unsupported natively.

   * - ``"eager"``
     - Pure-PyTorch reference time loop under PyTorch autograd. Required for
       ``torch.func.jvp`` and double-backward (``create_graph=True``) on
       propagators without an analytic compiled rule.

   * - ``"torch_compile"``
     - **Deprecated** (removal in ``0.4.0``). Wraps the pure-PyTorch reference
       step functions in ``torch.compile`` with PyTorch defaults. Prefer outer
       ``torch.compile(..., fullgraph=True)`` with ``backend="auto"`` (or
       ``backend="eager"`` for eager-only transforms).

Invalid values raise :exc:`deepwave.DeepwaveValueError`. ``out.info.backend``
(see :class:`deepwave.RunInfo`) always reports the concrete backend that ran
(never ``"auto"``).

Compiled native engine
----------------------

All ten propagators — including ``viscoelastic``, ``elastic_born`` with
``mpml_fraction > 0``, and 2-D/3-D ``elastic(surface_method="pm")`` — dispatch
through Deepwave's single factored C/CUDA engine (``libdeepwave_C`` +
``deepwave_cuda.dwfb``):

* **CPU:** Prebuilt x86-64 wheels detect AVX2 and AVX-512 at runtime and fall
  back cleanly to a portable x86-64 baseline on older CPUs.
* **CUDA:** Kernel parameters are passed by value (no ``__constant__`` device
  globals), so non-default CUDA streams (``torch.cuda.stream(...)``) and
  multi-GPU execution work natively. CUDA kernels support ``float32`` and
  ``float64``.
* **Native PyTorch transforms & compiler integration:** All ten compiled
  propagators support outer ``torch.compile(fullgraph=True)`` (via pure-Python
  ``torch.library.custom_op`` wrappers — zero ``libtorch`` linkage;
  ``elastic(surface_method="pm")`` falls back via a graph break under
  ``fullgraph=False``) and native
  compiled ``torch.func.vmap``, ``grad``, ``vjp``, ``jacrev``, and
  ``vmap(grad)`` lowered directly into the multi-shot C/CUDA kernel.
* **Zero-synchronisation GPU execution:** Passing explicit ``max_vel=`` and
  ``pml_freq=`` together with ``check_inputs=False`` and
  ``check_output_finite=False`` eliminates every host–device synchronisation
  on CUDA forward and backward passes.
* **Storage offload, compact live C-PML slabs, & compression:** C-PML memory
  variables are stored strictly on active boundary slabs in 2-D and 3-D (with
  lazy differentiable expansion on :class:`deepwave.AuxiliaryState`), and
  ``storage_mode="cpu"`` / ``"disk"`` / ``"none"``,
  ``Storage(dtype=torch.bfloat16)``, and ``storage_compression=True`` are
  implemented natively in the compiled engine. The ``"eager"`` and
  ``"torch_compile"`` backends rely on PyTorch's autograd graph and support
  lossless ``storage_mode="device"`` only.
* **CUDA Graph capture:** All ten compiled propagators (forward and
  forward+backward) and all differentiable :mod:`deepwave.ops` primitives
  capture and replay cleanly inside ``torch.cuda.CUDAGraph`` when
  host-synchronising checks are disabled: pass explicit ``max_vel=`` and
  ``pml_freq=``, ``check_inputs=False``, ``check_output_finite=False``,
  integer/on-node (or pre-built :class:`~deepwave.Hicks`) locations, and
  ``storage_mode="device"`` (uncompressed, ``dtype=torch.bfloat16``, or
  ``lossy_compression=True``) or ``storage_mode="none"``. Offload modes
  (``"cpu"`` / ``"disk"``) and host-synchronising checks cannot be captured.

Pure-PyTorch backends (``"eager"`` and deprecated ``"torch_compile"``)
----------------------------------------------------------------------

``"eager"`` executes the exact same discrete stencils and PML recurrences in
pure PyTorch, so it works on any PyTorch device and composes directly with
``torch.func.vmap``, ``torch.func.jvp``, ``torch.func.jacrev``, and arbitrary
higher-order differentiation (``create_graph=True``).

``"torch_compile"`` is deprecated in ``0.2.0`` (scheduled for removal in
``0.4.0``): it compiles the eager step functions using PyTorch's default
compiler settings (paying compilation latency on the first call for each
shape/dtype/accuracy) and emits :class:`deepwave.DeepwaveFutureWarning`. Use
outer ``torch.compile(..., fullgraph=True)`` around the compiled C/CUDA
propagators (``backend="auto"``) — or around ``backend="eager"`` for
eager-only transforms — instead.

Numerical agreement between backends
------------------------------------

Under lossless storage, effective model-gradient sampling stride 1, fixed
inferred parameters (e.g. explicit ``pml_freq`` and ``max_vel``), and no
callback mutation, compiled and eager forward outputs and reverse-mode
gradients agree to the :ref:`numerical-standard` (~``1e-12`` in ``float64``).
When the effective model-gradient sampling stride exceeds 1, compiled kernels
subsample the model-gradient correlation whereas ``"eager"``/``"torch_compile"``
differentiate every internal step. Bitwise equality across backends or devices
is never promised; see :doc:`what_deepwave_calculates`.

Transforms and second-order differentiation
-------------------------------------------

Check the :doc:`capability matrix <capabilities>` for exact per-propagator
support:

* ``torch.func.vmap``, ``grad``, ``vjp``, ``jacrev``, and ``vmap(grad)`` run
  natively on ``backend="compiled"`` / ``"auto"`` for all ten propagators.
* Analytic compiled ``torch.func.jvp`` and double-backward
  (``create_graph=True``, Hessian-vector products) are implemented for
  ``scalar``, ``acoustic``, and ``elastic`` (at effective model-gradient
  sampling stride 1 for double-backward). Other propagators raise
  :exc:`deepwave.DeepwaveRuntimeError` on ``"compiled"`` and run with
  ``backend="eager"`` (``elastic(surface_method="pm")`` raises
  :exc:`deepwave.DeepwaveNotImplementedError`).
* Outer ``torch.compile(fullgraph=True)`` works natively with all ten compiled
  propagators and all differentiable :mod:`deepwave.ops` primitives (pass an
  explicit ``max_vel=``; ``elastic(surface_method="pm")`` compiles with
  ``fullgraph=False``).
