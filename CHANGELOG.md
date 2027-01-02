# Changelog

All notable changes to Deepwave are documented in this file.

The format loosely follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## Versioning policy

Deepwave 0.1.0 labels its public interfaces stable, experimental, provisional
or deprecated. Patch releases preserve stable calls apart from documented
correctness or security fixes. Stable deprecations require a replacement,
warning, migration example and at least two subsequent minor releases of
overlap; after 1.0, removal also requires a major release. Provisional
interfaces may evolve in a minor release with explicit notes and a deprecation
path where feasible. Scientific meaning must not change silently. The
[stability policy](docs/stability.rst) names each tier and its detailed rules.

Aliases deprecated in 0.1.0 remain available through 0.2 and 0.3, with
removal no earlier than 0.4. For a fixed propagator and dimensionality, the
current tuple layout follows the stable compatibility policy; read receivers
by name and continue with `initial_state=out`. If you pin Deepwave in a
downstream project, consult this changelog before upgrading, especially for
changes to gradients or boundary conditions.

## [0.2.0]

### Added

- **Compiled 2-D plane-strain and 3-D constant-Q viscoelastic propagator**
  (`deepwave.viscoelastic` / `deepwave.Viscoelastic`) implementing the Carcione
  `K_3D-mu` bulk/deviatoric GSLS rheology with single- and multi-mechanism
  constant-Q fitting, `deepwave.attenuation.qpqs_to_qkqs` passivity conversion,
  and exact CPU/CUDA reverse-mode gradients with respect to `lamb`, `mu`,
  `buoyancy`, `q_k`, `q_s`, sources, and initial wavefields.
- **Unified declarative `nn.Module` propagators** across all ten typed
  subclasses (`Scalar`, `ScalarBorn`, `Acoustic`, `AcousticBorn`,
  `Viscoacoustic`, `AcousticVti`, `Elastic`, `ElasticBorn`, `ElasticVti`,
  `Viscoelastic`), all generated from one declarative `@_engine.propagator` +
  `PropagatorSpec` definition with single-sourced signatures, annotations, and
  Google-style docstrings.
- **Source-zone tapering for `acoustic_vti`**: added
  `deepwave.anisotropy.isotropic_source_taper` (recommended for standard
  isotropic `pressure_rate` sources, following Duveneck et al. 2008) and
  `deepwave.anisotropy.elliptical_source_taper` (explicit name for elliptical
  eigenvector injection, replacing deprecated `source_taper`).
- **Zero-synchronisation GPU execution mode (`check_inputs=False`)**: passing
  explicit `max_vel=`, `pml_freq=`, `check_inputs=False`, and
  `check_output_finite=False` eliminates every host–device synchronisation on
  CUDA forward and backward passes (verified under
  `torch.cuda.set_sync_debug_mode("error")` across all ten propagators, cutting
  `nt=1` CUDA host latency by **3.4x**).
- **Composable differentiable operators (`deepwave.ops`)** exposing Deepwave's
  native C/CUDA spatial operators (`laplacian_cpml`, `staggered_grad_cpml`,
  `staggered_div_cpml`, `stress_divergence_cpml`, `symmetric_strain_rate_cpml`),
  PML profile builder (`cpml_profiles`), guard-ring boundary fills
  (`apply_boundary`, supporting all five grid modes: `"scalar"`,
  `"staggered_p"`, `"staggered_v"`, `"elastic_s"`, `"elastic_v"`), integer-index
  sparse survey scatter/gather (`scatter_add`, `gather`), and optimal
  Griewank–Walther binomial checkpointing (`revolve_time_loop`) for building
  custom differentiable PDEs.
- **Compiled native support for 3-D `elastic(surface_method="pm")`** (including
  together with `boundary=` and `mpml_fraction > 0` in 2-D and 3-D) and
  **compiled `elastic_born(mpml_fraction > 0)`** on both CPU and CUDA.
- **Fused native `bfloat16` checkpoint storage (`Storage(dtype=torch.bfloat16)`)**:
  halves backward checkpoint snapshot memory in `"device"`, `"cpu"`, and `"disk"`
  modes with fused on-the-fly conversion inside the native storage engine (zero
  FP32 decompression spike), automatic full-resolution derivative storage to
  prevent finite-difference quantisation noise, and full compatibility with
  `torch.compile(fullgraph=True)`.
- **Compact live per-axis C-PML slabs (`DwPmlSlab`)**: C-PML memory variables
  are allocated and stepped strictly on their active boundary slabs across all
  ten compiled propagators in 2-D and 3-D, with lazy differentiable expansion
  on `AuxiliaryState` access and full cross-backend continuation compatibility.
- **Non-default CUDA stream safety, CUDA Graphs, and multi-GPU context isolation**:
  all CUDA kernel parameters are passed by value (no `__constant__` device
  globals), the caller's active CUDA context is saved and restored across native
  calls, and all ten compiled propagators (forward and backward) plus
  `deepwave.ops` capture and replay cleanly under `torch.cuda.CUDAGraph` (with
  explicit `max_vel=`, `pml_freq=`, `check_inputs=False`,
  `check_output_finite=False`, and `"device"`/`"none"` storage).
- **Runtime x86-64 ISA dispatch** (portable baseline, `arch=x86-64-v3`
  AVX2+FMA, and AVX-512) so prebuilt x86-64 wheels run on any x86-64 CPU
  without requiring AVX2 while automatically dispatching AVX2+FMA / AVX-512
  kernels where available.

### Performance

- **Compact live C-PML slabs, minimal exact storage carriers & fused `bfloat16`
  storage**: live 3-D wavefield VRAM drops by **40–56%** (`scalar` -55.7%,
  `acoustic` -40.1%, `elastic` -49.2%); lossless `float32` 3-D forward+backward
  peak VRAM drops by **27–39%** (`scalar` -33.7%, `acoustic` -39.2%, `elastic`
  -27.0%), with `Storage(dtype=torch.bfloat16)` halving snapshot storage
  footprint directly on CPU, GPU, and disk.
- **CPU throughput (+1.13x–1.94x vs prior wheel across 2-D scalar, acoustic,
  and elastic)**: 220 `arch=x86-64-v3` (AVX2+FMA) and AVX-512 `target_clones`
  multiversioned kernels across all wave and constitutive engines, L1d
  row-tiled O(D) CPU PML loops, and scoped per-thread `float32` FTZ/DAZ
  (cached MXCSR mask; `float64` untouched).
- **CUDA throughput, binary size, and zero-sync host overhead**: 1.09x–2.06x
  faster across 2-D and 3-D scalar, acoustic, and elastic forward/adjoint
  benchmarks (including fused 3-D viscoelastic backward prep and hoisted
  `CUfunction` handles); uncompressed CUDA fatbin bundle (`deepwave_cuda.dwfb`)
  cut **-64.0%** (from 46.4 MB to 15.92 MiB / 16.69 MB, with zero NVCC
  compression and portable `compute_50` + `compute_80` PTX fallback);
  `check_inputs=False` cuts `nt=1` CUDA host overhead **3.41x**
  (`8.94 ms -> 2.62 ms`).

### Changed

- **Minimum Python version raised to Python 3.10+** (dropping Python 3.9;
  minimum PyTorch remains 2.4).
- **Non-reentrant checkpointing default on `deepwave.checkpointing.run_segments`
  (provisional)**: `run_segments` now defaults to `use_reentrant=False`
  (matching `checkpoint_segments=` and PyTorch's recommendation) so
  `loss.backward()`, `torch.autograd.grad()`, and `create_graph=True` work
  out of the box; explicit `use_reentrant=True` remains supported.
- **Factored 4-layer native engine (`src/deepwave/native/`)**: physics-named
  engines (`dw_nodal`, `dw_acoustic`, `dw_elastic`), shared `dw_boundary`,
  SymPy-verified constitutive physics (`dw_constitutive` +
  `scripts/generate_physics.py`), and `dw_storage`, behind one 6-symbol flat
  C-struct ABI (`dw_abi.h`) with `DT_NEEDED = [libgomp.so.1, libc.so.6]` (zero
  `libtorch`/`libpython`/`libcudart`/`libstdc++` linkage).
- **Declarative, physics-first Python engine (`src/deepwave/_engine/` and
  `src/deepwave/_physics/`)**: all ten propagators declare only their unique
  physics via `@_engine.propagator` and `PropagatorSpec` (cutting `src/` by
  **~47%** vs v0.1.0, from 138.1k to ~72.8k lines including generated SymPy
  constitutive headers), while honouring v0.1.0 interface stability guarantees
  cleanly in `_compat.py` and five thin lazy compatibility shims (deprecated
  with `DeepwaveFutureWarning`, scheduled for removal in 0.4.0).
- **Principled verification & analytical physics**: replaced external Fortran
  ASCII Lamb reference files (`Ux_file_ascii`, `Uz_file_ascii`) with a
  self-contained analytical Cagniard–de Hoop 2-D Lamb's problem suite (verifying
  exact absolute amplitudes across IVM/PM, accuracies 2–8, all four
  orientations, and Rayleigh wave speed/ellipticity), added closed-box
  heterogeneous discrete energy conservation (`< 1e-12` over 1,000 steps),
  10-propagator heterogeneous reciprocity, convergence-order, and 7-regime
  extreme long-time stability suites, and distilled ~41.7k lines of redundant
  test boilerplate.
- **Documentation & examples**: restored an example-first homepage listing all
  examples directly on `docs/index.rst`, clarified physical units, Nyquist
  snapshot subsampling (`step_ratio`), and API conventions (audited across 18
  independent docs-only reader tasks), added figures for every example that
  previously lacked one (`example_flagship_3d`, `example_storage`,
  `example_distributed`, plus new `example_viscoelastic` and
  `example_custom_pde`), and removed outdated v0.1 restrictions.
- **CI & release automation**: consolidated into standard, Dependabot-friendly
  `ci.yml`, `publish.yml`, and `scheduled.yml` workflows with one-command
  tag-triggered PyPI publishing and automatic GitHub Release / Zenodo creation.

### Deprecated

- **`backend="torch_compile"`** (provisional execution mode, scheduled for
  removal in `0.4.0` alongside `python_backend=`): emits
  `DeepwaveFutureWarning`. Use outer `torch.compile(..., fullgraph=True)`
  around the compiled C/CUDA propagators (`backend="auto"`), or around
  `backend="eager"` for eager-only transforms.
- **`deepwave.anisotropy.source_taper`** (provisional helper, scheduled for
  removal in `0.4.0`): emits `DeepwaveFutureWarning`. Use
  `deepwave.anisotropy.isotropic_source_taper` for standard isotropic
  `pressure_rate` sources, or `deepwave.anisotropy.elliptical_source_taper`
  when injecting along the elliptical qP eigenvector.

### Fixed

- Fixed all 38 missing `encoding="utf-8"` file reads/writes so the entire test
  suite and scripts pass cleanly under `LC_ALL=C PYTHONUTF8=0`.
- Fixed a `ZeroDivisionError` and zero-shot receiver shape mismatch when
  `n_shots == 0` in both eager and compiled engines.
- Fixed a multi-GPU CUDA context leak where executing on a secondary GPU left
  the caller's current CUDA device changed.
- Fixed `RunInfo` parity in `deepwave.survey()` under microbatching and mixed
  on-node/off-node floating-point locations, and preserved offending parameter
  names on invalid location types.
- Rejected forward-mode `torch.func.jvp` on compiled `elastic(surface_method="pm")`
  with `DeepwaveNotImplementedError` directing callers to `backend="eager"`,
  instead of silently differentiating the IVM stress update.
- Fixed Clang Release builds with `target_clones` multiversioning, guarded
  `float32` and `float64` block decompression against subnormal underflow and
  direct `float64 → bfloat16` rounding against double rounding, switched all
  native stencil bounds checks to unsigned arithmetic, closed C ABI compact-slab
  and carrier validation gaps (bumping `DW_ABI_VERSION` to 2), and hardened
  CUDA storage error cleanup against partial DMA failures.
- Updated `estimate_memory` to reflect the single staging buffer used by the
  new storage engine and eliminated spurious warnings across the test suite.
- Disabled raw pressure/velocity carriers when `Storage(dtype=torch.bfloat16)`
  is active so finite-difference stencils do not amplify `bfloat16`
  quantisation noise in 2-D/3-D acoustic and elastic gradients.
- Fixed elastic-core M-PML shear `auxiliary_state` masking and reverse-mode
  gradients in `elastic`, `elastic_born`, `elastic_vti`, and `viscoelastic`
  (2-D and 3-D, CPU and CUDA).
- Fixed local elastic CFL speed estimation (`elastic_stability_speed`) so
  high-contrast separated media (such as steel and air in NDT) no longer
  collapse to the global `max(stiffness) * max(buoyancy)` bound.
- Fixed `CallbackState` during `forward_callback`: `available_roles` now
  returns `("forward",)`, `has_forward_wavefield` is `True`,
  `get_wavefield(..., role="forward")` returns the forward wavefield, and
  `role="adjoint"` raises `DeepwaveValueError` (if a `forward_callback`
  previously passed `role="adjoint"` as a workaround, switch to `role="forward"`
  or omit `role`).
- Fixed eager `scalar(..., backward_callback=...)` skipping `step=0` under
  `torch.autograd.grad()` and `loss.backward(inputs=...)`.
- Fixed `checkpoint_segments=` (both directly and via `deepwave.survey()`),
  `run_segments(..., use_reentrant=False)`, direct
  `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)`, and
  `torch.autograd.graph.save_on_cpu()` by saving compiled `StorageManager`
  buffers through `ctx.save_for_backward(...)` so non-reentrant checkpointing
  evicts per-segment wavefield history immediately instead of retaining all
  segments' native buffers across the forward pass; also fixed
  `torch.compile(fullgraph=True)` multi-segment continuation and
  list-constructed `AuxiliaryState` metadata.
- Fixed elastic CFL wraparound in `elastic_stability_speed` (removing
  unsupported `"periodic"` wraparound on air-over-rock models that previously
  caused unnecessary sub-stepping), hardened `merge_point_sources` integer
  dtype/promotion validation, rejected mixing padded-domain and unpadded-model
  bare initial wavefields, tightened `ops.cpml_profiles` interior-cell / 1-D
  M-PML / shape checks, hardened C ABI array/direction/rheology validation,
  kept `TypeVar` private in `deepwave.types`, and fixed extreme-scale
  `float32` anisotropy/converter/viscoelastic `L=3` compile/PML-cache edge
  cases.
- Hardened `deepwave.ops.revolve_time_loop` (rejecting non-pytree containers
  and closures holding `requires_grad=True` tensors, supporting inference-mode
  initial states, and guarding `retain_graph=True`), `deepwave.misfits.envelope`
  (scale-free conditioning for subnormal/large finite `float32` traces and
  stride-0 oneMKL CPU tensors), `deepwave.to_cells(..., snap=True)`
  (straight-through gradients on grid nodes and non-finite rejection),
  zero-synchronisation CUDA Graph capture for multi-mechanism GSLS (`L >= 2`),
  `acoustic_born`, and pre-constructed `Hicks` interpolators, small-aperture
  symmetry in `disc_element`/`bowl_element`, and input/output finiteness
  validation across propagators and utility submodules.
- Fixed negative time-step (`dt < 0`) time-reversal handling across all ten
  propagators (including GSLS pole stability checks, `AuxiliaryState`
  continuation with `abs(internal_dt)`, and `ops.cpml_profiles`), masked
  ignored sources prior to FFT/gather to prevent `NaN` gradient poisoning, and
  hardened `float32` small-scale reciprocal/harmonic density averages against
  underflow.
- Fixed `Hicks` interpolation under `torch.func.jvp` and
  `differentiable=True`, `RunningDFT(on="<wavefield>")` phase alignment and
  `t=0` initial state, `normalised_cross_correlation` second-order `NaN` on
  zero traces, `acoustic_vti` coincident sources, elastic PM overhang/bottom
  vacuum classification, `nt=0` eager boundary fills, `vmap` empty-batch
  handling, Born `sc_only` backward callback keys, and differentiable
  locations through `checkpoint_segments`.
- Fixed compiled `acoustic_vti` M-PML + `rigid` boundary guard-ring adjoint
  folds (2-D and 3-D, CPU and CUDA), `scalar` / `scalar_born` thin-domain
  (`dim < 2*fd_pad - 1`) mixed BC+PML guard-ring adjoints, `elastic_born`
  trace-only CPU backward guards, and `viscoacoustic` homogeneous-Q `ar_is_1d`
  dispatch, while deduplicating native CUDA/C++ GSLS, PML, collar, and
  boundary-axis helpers.
- Fixed CPU oneMKL FFT stride-0 `grad_output` backward failures in
  `time_dispersion`, `discretisation`, and `transducers`; `Hicks` second-order
  on-node monopole/dipole derivatives, large-coordinate shift-invariance,
  reflecting-surface folding, and `vmap` rejection; `ops.revolve_time_loop`
  in-place state mutation gradients and `torch.func` transforms;
  `misfits.normalised_cross_correlation` `NaN`/`Inf` propagation against zero
  targets; `reciprocal_vacuum_safe` `NaN`/`Inf` handling; eager/compiled
  zero-axis (`n_shots=0`, `nt=0`) autograd parity; `survey()` device
  validation and truncated-`nt` `pml_freq` parity; live `PropagatorModule`
  storage properties; and strict non-physical/type/overflow validation across
  all ten propagators and public utility submodules.
- Fixed compiled `elastic(surface_method="pm")` gradients under `torch.func.grad`,
  `vjp`, and `jacrev` (previously `pm_c` lost `requires_grad` inside
  `setup_context` / backward dispatch, silently zeroing `lamb` gradients);
  fixed `viscoacoustic(q_n_mechanisms > 1)` mixed batched `v`/`rho` with
  unbatched `q` broadcast failures and `RunInfo.model_batched`; fixed
  `n_shots == 0` compact-PML slab continuation and `checkpoint_segments`
  backward; enabled `ops.revolve_time_loop` under `torch.compile(fullgraph=True)`;
  fixed `storage_mode="none"` error attribution to report only user models with
  `requires_grad=True`; and enforced `step_ratio > 100_000` rejection prior to
  source upsampling to prevent runaway memory allocation on huge `dt`.
- Hardened numerical scale-invariance across extreme parameter regimes
  (`pressure_stability_speed` and `elastic_stability_speed` at `1e-25..1e30`,
  `pm_normal_stiffness`, `transducers`, `float16`
  `normalised_cross_correlation`, subnormal `float32` `Q=1e-40`
  `qpqs_to_qkqs`/`qkqs_to_qpqs`, and `anisotropy.thomsen_to_cij`/`cij_to_thomsen`),
  closed native C ABI/storage/CUDA-context hardening gaps (overflow checks,
  multi-channel bounds, disk-storage `start_t`, and thread-safe CUDA module
  loading), enabled strict `clang-tidy` across all C, C++, and CUDA sources,
  and strengthened test coverage with per-zone local parity checks, thin-domain
  `accuracy=8` tests, 3-D PM corner parity, viscoelastic parity across all
  cross-propagator suites, and extended real-world and long-time adjoint
  stability regimes.

## [0.1.1]

### Deprecated

- **`backend="torch_compile"`** (provisional execution mode, scheduled for
  removal in `0.4.0` alongside `python_backend=`): emits
  `DeepwaveFutureWarning`. Use outer `torch.compile(..., fullgraph=True)`
  around the compiled C/CUDA propagators (`backend="auto"`), or around
  `backend="eager"` for eager-only transforms.
- **`deepwave.anisotropy.source_taper`** (provisional helper, scheduled for
  removal in `0.4.0`): emits `DeepwaveFutureWarning`. Use
  `deepwave.anisotropy.isotropic_source_taper` for standard isotropic
  `pressure_rate` sources, or `deepwave.anisotropy.elliptical_source_taper`
  when injecting along the elliptical qP eigenvector.

### Fixed

- Correct compiled gradients for initial wavefields at supported non-PML
  boundaries. The native backward now folds final guard-cell adjoints and
  applies free-surface zeroing to the initial physical wavefields, including
  elastic stresses and attenuation memory fields.
- Fix scattered-only `elastic_born` compiled backward dispatch so callers
  differentiating only initial fields, sources, or a subset of scattering-model
  families no longer fail when unused background snapshot groups were not
  recorded.
- Change multidimensional OpenMP CPU loops to distribute outer rows and leave
  the contiguous innermost loop to compiler vectorisation.

## [0.1.0]

The first release since `v0.0.27`, which shipped four propagators (`scalar`,
`scalar_born`, `acoustic`, `elastic`). This one ships nine, on one shared
calling convention and an explicit compatibility policy.

**Read `docs/upgrading.rst` before upgrading.** It lists documented behaviour
differences from `v0.0.27`, whether each raises, warns or changes silently,
and migration examples for common calls. Some old positive output indices can
name a different field without a warning.

### Highlights

- **Heterogeneous CFL safety.** The velocity/stress families include density
  and constitutive weighting in timestep bounds. Higher-order stencils at
  sharp density interfaces can require more substeps than pointwise
  wavespeeds suggest; an explicit `max_vel` must cover the conservative bound.
- **Automatic segmented CFL resolution.** Checkpointed and ordinary segments
  resolve an omitted speed from the whole propagator setup before resampling,
  preserving receivers and gradients at sharp heterogeneous interfaces.
- **Five new propagators**, each validated against an analytic solution and
  against the propagator it reduces to or linearises.
- **Explicit compatibility policy.** Stable interfaces follow documented
  deprecation rules; provisional interfaces can evolve in minor releases with
  migration notes. See [stability](docs/stability.rst) for the tiers and
  numerical validation criteria.
- **Scoped numerical compatibility checks.** The v0.0.27 harness compares
  selected calls and each version's separate float64 reference, accounting for
  documented intentional changes. These comparisons do not promise bitwise
  equality or validate every physical configuration.
- **One convention everywhere:** every shared option is accepted on every
  propagator at its documented default, every receiver output has the same
  rank, and Deepwave validation failures use the `deepwave.DeepwaveError`
  hierarchy. The documentation covers stability, upgrading, capabilities,
  accuracy, boundaries, units and discretisation.

### Release scope

The unreleased `elastic_tti` and `viscoelastic` prototypes are deferred and are
not part of the installed package. Their implementations and experiments are
preserved under `exploration/deferred_propagators/`. Tilted elasticity needs an
established, independently validated heterogeneous discretisation; attenuating
elasticity needs conventional plane-strain/3-D and quality-factor contracts.

### Scope and architecture review

- Keep the sampled model-gradient default, including CFL substepping; its
  wavefield-history savings and band-limited correlation rationale remain
  intentional. Sampling and compression still have documented accuracy limits.
- Remove the unreleased `Storage.budget` field and its recursive segmented
  preflight. Use `plan` or `estimate_memory` to inspect memory estimates.
  Omitted `storage` now uses ordinary `None`; explicit modes still work.
- Keep auxiliary-state continuation stable while treating internal PML keys
  and prepared-model callback names as provisional diagnostics, so they do not
  freeze a numerical implementation.
- Apply illumination preconditioning to the completed PyTorch gradient in the
  example. Internal backward callbacks expose partial accumulators; forward
  callback `writable` now reflects the prohibition on differentiable mutations.
- Correct PML damping to use each face's physical width. An unrelated wider
  face no longer weakens a narrower face. Equal physical widths retain their
  profiles; asymmetric widths and anisotropic grid spacing can change results.
  The continuous reflection target is not a discrete reflection guarantee.

### Behaviour changes

- Resampling always removes an even-length Nyquist bin, including when a
  positive frequency taper is too small to cover any bins. `downsample` now
  rejects time lengths not divisible by `step_ratio`; pad or trim explicitly.
- Viscoacoustic's scalar source is `pressure_rate` and
  `source_amplitudes_pressure_rate`, injected directly as pressure per time.
  It no longer uses the misleading volume-rate name and has no volume-rate
  alias.

`docs/upgrading.rst` has every entry below with its exact message and one-line
fix. Each raises unless marked otherwise.

- Every argument after `dt` is keyword-only, and after `grid_spacing` on the
  `Module` constructors; `Hicks` after `halfwidth`.
- The returned tuple is shorter: the absorbing boundary's auxiliary fields are
  one `auxiliary_state` element, not one each. Their 42 *input* keyword
  arguments are gone with no alias; pass `initial_state=out`. They are the one
  thing `v0.0.27` shipped that `0.1.0` removes outright.
- `scalar_born`'s second positional argument is `grid_spacing`, and its
  scattering model the keyword `dv`.
- `ricker`'s `nt` and `dt` are required again; `cfl_condition_n`'s
  `max_abs_vel`/`c_max` are `max_vel`/`courant_number`; `CallbackState`
  requires `direction` and `n_steps`.
- A non-finite, empty, non-`Tensor` or unsupported-dtype model is rejected, and
  `model_gradient_sampling_interval` must divide `nt`.
- `storage_mode="none"` with a model requiring a gradient raises, as does a
  shared option at a non-default value the propagator cannot act on, and a
  diverged run (`check_output_finite=False` opts out).
- A compiled CUDA call must run on the default stream, and `max_vel` is
  required when `vmap` batches a model the maximum wave speed is read from.
- Some failures raise a `ValueError` subclass where `v0.0.27` raised
  `RuntimeError`; catch `deepwave.DeepwaveError`, or the builtin base.
- **Warns:** `pml_freq` is inferred from the source spectrum when omitted
  instead of defaulting to `25.0`; `pml_freq=25.0` restores it and
  `out.info.pml_freq` reports what ran. A Ricker wavelet infers its own centre
  frequency, so a 25 Hz Ricker restores the old frequency setting; other
  numerical changes can still affect its result;
  away from that scale the old default was wrong, an ultrasound call at 3 MHz
  getting a PML five orders of magnitude off.
- **Warns:** `scalar_born` extends `dv` into the absorbing layer and halo, as
  every other model is extended, aligning its edge perturbations with the
  linearisation of `scalar`. Only a `dv` non-zero in the outermost cells of the
  simulated region changes, by up to 85% relative on the scattered receivers.
- **Warns:** an off-node coordinate is interpolated, not truncated to the node
  below it; `locations.floor().long()` reproduces the old placement.
- **Warns:** a `Hicks` window's cells are computed exactly, fixing a `float32`
  truncation that put one stencil point a whole cell from where it belonged for
  **6.2% of off-node coordinates** in `[1, 50]`. The weights are unchanged bit
  for bit, and now follow the default dtype rather than a hard-coded `float32`.
  See tee2s’s report and proposed fix in [PR #122](https://github.com/ar4/deepwave/pull/122).
- **Warns:** `storage_path` defaults to the system temporary directory, saying
  once how much is about to be written there; the `step_ratio` resolution
  warning fires earlier.
- **Silent:** `PropagatorOutput` is a `tuple` subclass, not a plain `tuple`; an
  unrequested receiver channel is `[n_shots, 0, nt]`, not a one-dimensional
  `(0,)` Tensor, every receiver output being three-dimensional; and the
  compiled CUDA kernels ship a curated architecture list, older GPUs using PTX.

### Deprecated

Every name deprecated in `0.1.0` stays available through `0.3.0`, warns with
`deepwave.DeepwaveFutureWarning` naming its replacement, and is scheduled for
removal no earlier than `0.4.0`. Later stable deprecations require a
replacement, warning, migration example and two subsequent minor releases
of overlap. These are the current families:

- `python_backend=` → `backend=`, taking `"auto"`, `"compiled"`, `"eager"` or
  `"torch_compile"`. Deepwave no longer calls `torch.jit`, so
  `python_backend="jit"` runs the eager backend, moving results only by
  rounding.
- `scalar_born`'s `scatter=`, `.scatter`, `scatter_requires_grad=` and its
  `scatter` state-dict and callback names → `dv`; the bare
  `receiver_locations=` → `sc_receiver_locations=`, with the scattered data at
  `out.sc_receiver_amplitudes` (`out.receiver_amplitudes` is a permanent
  alias). `wavelets.ricker(length=)` → `nt=`.
- `"p"` as a *source* channel name, on the nine propagators with a scalar
  source channel: it named two quantities differing by roughly the bulk
  modulus, a volume-injection rate on the acoustic family and a pressure rate
  elsewhere. Use `"volume_rate"` or `"pressure_rate"`; `"p"` is unchanged as a
  *receiver* name.
- The five module spellings `v0.0.27` exposed — `deepwave.common`,
  `location_interpolation`, `backend_utils`, `regular_grid`, `staggered_grid` —
  are private, each kept as a shim that warns per attribute access. The grid
  and resampling helpers live in `deepwave.discretisation`; `deepwave.Hicks` is
  the canonical interpolator. The released `storage_compression` option is
  retained and is lossy when enabled.

### Added

**Propagators**, each with an `nn.Module` form under the CamelCase spelling of
its name: `viscoacoustic` (variable-density acoustic, standard-linear-solid `Q`
at `q_freq`, reducing to `acoustic` as `Q → ∞`); `elastic_vti` (`c11`, `c13`, `c33`,
`c55`, and `c66` in 3-D, reducing exactly to `elastic` when isotropic);
`acoustic_vti`, the Duveneck et
al. (2008) pseudo-acoustic VTI equation; and `acoustic_born` and
`elastic_born`, through which `acoustic` and `elastic` gain **forward-mode and
second-order AD** on both backends. Compiled double backward, including mixed source/model derivatives, yields a
true Hessian-vector product when the effective gradient sampling stride is one;
larger strides are rejected because the sampled first-gradient map can have a
nonsymmetric Jacobian.

**Surveys and returns.** `sources=`, `receivers=` and `bg_receivers=` take
mappings keyed by the quantity injected or recorded (`"u"`, `"p"`, `"z"`,
`"y"`, `"x"`, `"volume_rate"`, `"pressure_rate"`, `"sigma_v"`, `"sigma_h"`),
read back through `out.receivers`, plus boolean `source_mask`/`receiver_mask`;
the flat keywords remain supported. `PropagatorOutput` is attribute-accessible,
with `names`, `as_dict()`, `final_state` and `detach()`, and the
absorbing-boundary and attenuation memory variables are carried in one opaque
`auxiliary_state` that records the run producing it and refuses an incompatible
reuse. `initial_state=out` carries the physical and PML state into the next
compatible segment, inheriting the `pml_freq` and `max_vel` the first call
resolved. Both are pytree nodes. `nt`
and source amplitudes may be given together.

**Boundaries.** `boundary=` takes `"pml"`, `"free"`, `"rigid"` or `"periodic"`
per face, refilling the guard ring with the appropriate odd/even image every
step. Supported configurations have analytic and conservation checks; their
limits and known growth cases are documented in `docs/boundaries.rst`. An
unsupported combination raises
`DeepwaveNotImplementedError` during argument validation. `scalar` and
`scalar_born` take all four codes on every face and `"periodic"` is theirs
alone; `docs/boundaries.rst` tabulates what the other seven accept, and
accepting more later is additive. An elastic free surface is the vacuum layer,
which also handles topography; `elastic` adds the Cao and Chen (2018)
`surface_method="pm"` and `mpml_fraction` multiaxial PML damping.

**Storage and segmentation.** `checkpoint_segments=k` runs the time axis as `k`
checkpointed segments. `deepwave.Storage` carries the storage policy as `storage=`;
`plan` and `estimate_memory` provide estimates rather than enforce a memory budget.
`deepwave.checkpointing` adds `run_segments` and `snapshots`. Peak memory
depends on state size, storage policy and the number of segments.

**Helper modules (provisional).** `deepwave.wavefields` (volumetric sources,
running-DFT reductions, boundary record/reinject), `misfits`, `das`,
`transducers`, `time_dispersion` (the Koene-Robertsson correction),
`anisotropy`, `discretisation` and `diagnostics`. `tone_burst`,
`gaussian_pulse` and `ormsby` join `wavelets.ricker`; `deepwave.Hicks` covers
1-D/2-D/3-D, is staggered-grid aware, and can differentiate positions.

**Introspection.** `deepwave.plan(...)` validates and resolves a propagator
configuration before time-proportional allocation, and returns its `RunInfo`
and memory estimate. `RunInfo` (also
`out.info`) reports the whole numerical configuration that ran, from the
resolved backend and `pml_freq` to the storage policy and field names.
`deepwave.spec`, `introspection`, `estimate_memory`, `boundaries()` and the
generated `docs/capabilities.rst` matrix cover the rest.

**Errors and warnings.** `DeepwaveError` and its
`Value`/`Type`/`Runtime`/`NotImplemented`/`FloatingPoint`/`OS` subclasses each
mix in the builtin type the failure already raised, so existing `except`
clauses keep working for the corresponding errors; `DeepwaveWarning`,
`DeepwaveFutureWarning`,
`MigrationWarning`, `PmlFreqInferenceWarning` and `ZeroWidthFaceWarning` have
distinct filter categories. Every public module defines `__all__`. Repeated
run reproducibility depends on a fixed build, device, configuration and
thread count; see `docs/what_deepwave_calculates.rst`.

### Deprecated

- **`backend="torch_compile"`** (provisional execution mode, scheduled for
  removal in `0.4.0` alongside `python_backend=`): emits
  `DeepwaveFutureWarning`. Use outer `torch.compile(..., fullgraph=True)`
  around the compiled C/CUDA propagators (`backend="auto"`), or around
  `backend="eager"` for eager-only transforms.
- **`deepwave.anisotropy.source_taper`** (provisional helper, scheduled for
  removal in `0.4.0`): emits `DeepwaveFutureWarning`. Use
  `deepwave.anisotropy.isotropic_source_taper` for standard isotropic
  `pressure_rate` sources, or `deepwave.anisotropy.elliptical_source_taper`
  when injecting along the elliptical qP eigenvector.

### Fixed

Thanks to barkure and tee2s for reporting problems and providing clear
reproducers and proposed fixes. Their reports are acknowledged here; the PR
implementations were not merged.

These were defects in `v0.0.27`. barkure’s report in
[PR #121](https://github.com/ar4/deepwave/pull/121) covers callback mapping and
input validation (it excludes #119). Fixes were implemented against the new
engine: `backward_callback`'s wavefield dict silently dropped the last
wavefield name; eager `elastic`'s `forward_callback` dict misnamed several
shear fields, so a callback could receive a different field's data;
`cfl_condition_n` let `dt=0` reach a division; an all-sentinel location tensor
crashed validation.

- **Silent wrong gradient (CUDA).** With a `backward_callback` and
  `callback_frequency < nt`, a model shared across shots and `n_shots > 1`, the
  per-shot gradient scratch was zeroed only once at allocation, so every later
  chunk re-added each earlier chunk's partial sum and model gradients came back
  inflated by 21x to 580x. Fixed on every compiled propagator.
- **Crash at accuracy 6/8.** A typo in the eager staggered-grid `diffz1`
  literals crashed 3-D elastic runs at those orders.
- **`NaN` output.** `pml_freq=0` made the PML `b` profile `0/0` across the
  interior, so every output came back `NaN`. It now raises. A full disk could
  likewise truncate a `storage_mode="disk"` snapshot, segfault or leak file
  handles; it now raises, and the temporary directory's lifetime is documented.
- **Backend disagreement.** An empty receiver channel and `backward_callback`'s
  schedule behaved differently on the two backends; all backends now agree.
- **Uninformative diagnostics.** The resolution warnings blamed a line inside
  Deepwave rather than your own call, which also made
  `warnings.filterwarnings(..., module=...)` useless; and a CUDA out-of-memory
  error names the levers that reduce the requirement.

Corrections in the new helpers and checkpoint paths include:

- Segmented helpers apply an explicit `nt` to the whole source record before
  splitting it, rather than padding or truncating every segment separately.
- CPU history decompression preserves finite values near the floating-point
  maximum instead of overflowing through a rounded quantization scale.
- Elastic VTI CPU backward calls safely handle absent shear-modulus gradients,
  including batched models and multiaxial PML.
- Born model-preparation gradients survive PyTorch checkpoint recomputation,
  including on the PyTorch 2.4 dependency floor.
- Extreme finite frequency and time units no longer cause spurious overflow or
  underflow in resolved wavelet samples. Empty time-dispersion inputs retain
  their autograd connection, and finite time-unit changes preserve the sampled
  time-dispersion map.

### Performance

- **Denormal arithmetic.** The compiled CPU kernels set flush-to-zero and
  denormals-are-zero per worker thread inside a propagator call and restore the
  previous mode afterwards, so other code on the same threads is unaffected.
  Decaying PML tails reach that range, and avoiding the slow arithmetic is
  worth 20-70% on many mid-sized cases (`docs/accuracy.rst`).
- **Intra-shot parallelism.** `scalar`, `scalar_born`, `acoustic` and `elastic`
  now spread a *single* shot's interior stencil across all CPU threads;
  previously only the shot loop was threaded, so a one-shot job used one core.
- **CUDA occupancy.** Several 3-D stencil launchers use a 32x4x4 thread block
  at accuracy 4 and above instead of 32x4x1, lifting kernels pinned at the
  255-register cap: `scalar` 1.15-1.32x faster forward and 1.04-1.71x backward,
  `scalar_born` 4-27%, `elastic`/`elastic_vti` forward 8-20%. Launchers it
  measured slower keep the narrow block.
- **Memory and compilation.** The PML memory variables threaded between
  checkpointed segments are stored as per-axis boundary slabs, bitwise exactly;
  an unbuilt compiled combination fails before the wavefield history is
  allocated; and `backend="torch_compile"` uses PyTorch's default compilation cache
  and limits without changing process-wide compiler settings. In local comparisons with v0.0.27, a 64-shot
  scalar forward run on 100-by-100 CPU grids was 16% slower at 24 threads;
  forward plus backward was 18% faster in the same setting. Float64 elastic
  GPU forward runs were 6-9% slower, and a small float32 elastic GPU backward
  case was 11% slower. A 3-D acoustic GPU forward case used 17 MB more memory.
  These are measured trade-offs for particular workloads, not universal speed
  or memory guarantees.

### Packaging

- Clang sanitizer builds use `-O0` for 3-D CPU objects to bound compilation
  memory, retaining ASan, UBSan and debug information; other objects use `-O1`.
- Sanitizer CI exercises bounded native paths and ABI regressions; normal and
  physics CI retain scientific checks. Tests reset Dynamo between cases to
  prevent earlier shape variants from forcing compiled references into eager
  fallback, while preserving PyTorch's configured compiler limits.
- Requires `torch>=2.4`, the oldest locally verified version for compiled
  `torch.func.jvp`, and Python 3.9 or later. PyTorch 2.0/2.1 lack the
  functorch stack-clear helper needed by that path; the declared floor was
  raised from 2.0 after installed-wheel checks on Python 3.10.
  Wheel workflows target Linux, Windows and macOS. A `deepwave[examples]` extra
  names the third-party packages the runnable documentation examples import
  (`matplotlib`, `numpy`, `scipy`, `torchaudio`, `torchvision`, `geomloss`);
  Deepwave itself still depends only on PyTorch.
- `deepwave.__version__` is `0.1.0`, single-sourced from
  `src/deepwave/_version.py`, which `pyproject.toml` and the documentation both
  read. `v0.0.27` had no such top-level attribute, so code supporting both
  should use `getattr(deepwave, "__version__", None)` with
  `importlib.metadata.version("deepwave")` as the fallback.
- Curating the embedded CUDA architecture list and removing an unused kernel
  axis reduced the historical wheel size. `DW_FAST_MATH` (default `ON`, as `v0.0.27` effectively
  was) can be set `OFF` for a precise `-O3` build, at a measured median cost of
  25.6% on a CPU sweep and 7.7% on the GPU benchmark.
- The source distribution is built from an explicit allowlist: the package
  sources, the build files and the project metadata, and nothing else.

## Earlier releases

Versions v0.0.26 and earlier predate this changelog. See the
[GitHub releases](https://github.com/ar4/deepwave/releases) and commit
history for their history.
