# Contributing to Deepwave

Thank you for contributing to Deepwave. This guide covers development setup,
testing philosophy, native architecture rules, documentation, and releasing.
See also `AGENTS.md` for the concise checklist of non-negotiable invariants.

## Development setup

Deepwave ships a factored C/C++/CUDA backend (`libdeepwave_C.so` plus the
uncompressed CUDA fatbin bundle `deepwave_cuda.dwfb`) built with CMake via
[scikit-build-core](https://scikit-build-core.readthedocs.io/).

1. Install PyTorch (CPU or CUDA build).
2. Clone and install in editable mode with a persistent build directory:

   ```bash
   git clone https://github.com/ar4/deepwave.git
   cd deepwave
   pip install -e . -Cbuild-dir=build
   ```

   Re-run the same command to rebuild after editing files in
   `src/deepwave/native/` or `CMakeLists.txt`. Pass
   `-Ccmake.define.DW_SKIP_CUDA=ON` for a CPU-only build.
3. Install development and test dependencies:

   ```bash
   pip install -e '.[docs]' pytest pytest-xdist hypothesis scipy sympy matplotlib ruff mypy codespell jupytext
   ```

Linux x86-64 builds compile runtime-dispatched `default`/`avx2`/`avx512f`
kernel clones via GCC/Clang `target_clones` by default, so wheels remain
portable across older CPUs while running at full SIMD speed on newer ones.

## Testing philosophy and running tests

Run the fast suite in parallel:

```bash
python -m pytest tests/ -n auto -m "not slow"
```

Verify ASCII-locale safety (explicit `encoding="utf-8"` on all text file I/O):

```bash
LC_ALL=C PYTHONUTF8=0 PYTHONCOERCECLOCALE=0 python -m pytest tests/ -n auto -m "not slow"
```

### Why finite-difference gradchecks are NOT used for propagators

Every compiled propagator (`backend="compiled"`) has an independent pure-PyTorch
eager implementation (`backend="eager"`). **PyTorch automatic differentiation on
the eager backend is the exact discrete gradient oracle.**

- To test every gradient of a propagator efficiently and completely, fill all
  tensor inputs (models, sources, initial wavefields) with random `float64`
  values, propagate for a small odd and even number of time steps (`nt=3, 4`),
  form a random-weighted scalar combination of **all** outputs (receivers and
  final wavefields), and compare every compiled gradient against the eager
  PyTorch autograd gradient to `~1e-12` (see `tests/test_combinatorial_oracle.py`).
- Complement parity tests with exact rational SymPy discrete-adjoint proofs
  (`tests/test_adjoint_symbolic.py`), physics/convergence oracles, and edge-case
  checks (boundaries, M-PML, `step_ratio > 1`, storage modes, callbacks,
  non-physical inputs).
- **Do not add manual finite-difference gradient tests**
  (`torch.autograd.gradcheck` or input-perturbation loops) on propagators.
  They are orders of magnitude slower, limited by floating-point cancellation,
  and strictly weaker than compiled-vs-eager autograd parity.
- Keep tests warning-free: use canonical parameter names (`backend=`,
  `source_amplitudes_volume_rate`, `source_amplitudes_pressure_rate`,
  `sc_receiver_locations`) everywhere outside dedicated deprecation tests, and
  capture expected deprecation warnings with `pytest.warns(...)`. Never enable
  `torch.autograd.set_detect_anomaly(True)` globally or per-module across
  unrelated tests.

## Native architecture rules

- **4-layer factored engine (`src/deepwave/native/`):** All 10 propagators and
  `deepwave.ops` execute through one versioned flat C-struct ABI (`dw_abi.h`,
  6 exported symbols: `dw_abi_version`, `dw_cpu_features`, `dw_cuda_available`,
  `dw_cuda_init_fatbin`, `dw_execute`, `dw_op_apply`), backed by three physics
  wave engines (`dw_nodal`, `dw_acoustic`, `dw_elastic`), shared boundary fills
  (`dw_boundary`), SymPy-verified constitutive updates (`dw_constitutive` +
  `scripts/generate_physics.py`), and checkpoint storage (`dw_storage`). Do not add duplicated
  per-propagator `.c`/`.cu` files.
- **No NVCC fatbin compression:** Never pass `-Xfatbin=-compress-all` or
  `--compress-mode=size` to `nvcc`; compressed fatbins break compatibility with
  older CUDA drivers. Keep wheels compact through kernel factoring and include
  the `compute_50` PTX fallback.
- **Minimal binary dependencies:** `libdeepwave_C.so` must never link against
  `libtorch`, `libpython`, `libcudart`, or `libstdc++`. GPU kernels are loaded
  via the pure-C CUDA Driver API shim (`dw_cuda_driver.c`).
- **Stream and multi-GPU safety:** Pass all CUDA kernel parameters by value
  (zero `__constant__` device globals), avoid device-wide synchronisation on
  compute paths, and save/restore the caller's CUDA context on every entry
  point (`DwCudaCtxGuard`).
- **Researcher extensibility:** New PDEs or custom wave physics can be
  prototyped directly in Python using `deepwave.ops` without touching C/CUDA.

## Linting, typing, and dialect

```bash
ruff check src/deepwave/ tests/ docs/ scripts/ benchmarks/
ruff format --check src/deepwave/ tests/ docs/ scripts/ benchmarks/
mypy src/
codespell
python scripts/check_dialect.py
python scripts/generate_physics.py --check
```

User-facing prose and documentation use British English.

## Building documentation and notebooks

From the repository root, install this checkout and its documentation
dependencies in the environment used for Sphinx:

```bash
python -m pip install -e '.[docs]' -Cbuild-dir=build
python -m sphinx -M html docs docs/_build -W --keep-going
```

Alternatively, run `make -C docs html SPHINXOPTS="-W --keep-going"`. The build
imports Deepwave for API documentation and generated capability tables, so it
requires a working installation of **this checkout**, including its compiled
backend.

Example scripts (`docs/example_*.py`) are paired with Jupyter notebooks
(`docs/example_*.ipynb`) via `jupytext`. After editing an example script, sync
its notebook with:

```bash
jupytext --sync docs/example_<name>.py
```

Keep documentation concise, concrete, and example-first, with figures showing
results for examples.

## Sanitizers

CPU AddressSanitizer + UBSan build (use a separate `-Cbuild-dir` so normal
builds are not invalidated):

```bash
# GCC
pip install -e . -Cbuild-dir=build-asan -Ccmake.define.DW_SANITIZE=ON

# Clang
pip install -e . -Cbuild-dir=build-asan-clang \
  -Ccmake.define.DW_SANITIZE=ON \
  -Ccmake.define.CMAKE_C_COMPILER=clang -Ccmake.define.CMAKE_CXX_COMPILER=clang++
```

Running tests against an instrumented `libdeepwave_C.so` requires `LD_PRELOAD`
because `python3` itself is not linked against the sanitizer runtime. Always
preload `libstdc++.so.6` alongside the sanitizer runtime: without it, the first
C++ exception thrown anywhere in the process (including routine PyTorch control
flow) crashes in `__cxa_throw`:

```bash
# GCC build
LD_PRELOAD="/usr/lib/x86_64-linux-gnu/libasan.so.8 /lib/x86_64-linux-gnu/libstdc++.so.6" \
  CUDA_VISIBLE_DEVICES="" OMP_DYNAMIC=true \
  ASAN_OPTIONS=detect_leaks=0 UBSAN_OPTIONS=print_stacktrace=1 \
  python scripts/native_sanitizer_check.py --out /tmp/deepwave-sanitizer.json

# Clang build (path depends on your clang version)
LD_PRELOAD="$(clang -print-resource-dir)/lib/linux/libclang_rt.asan-x86_64.so /lib/x86_64-linux-gnu/libstdc++.so.6" \
  CUDA_VISIBLE_DEVICES="" OMP_DYNAMIC=true \
  ASAN_OPTIONS=detect_leaks=0 UBSAN_OPTIONS=print_stacktrace=1 \
  python scripts/native_sanitizer_check.py --out /tmp/deepwave-sanitizer.json
```

`scripts/native_sanitizer_check.py` exercises 388 small forward/backward cases
across all ten propagator families, 2-D/3-D, both precisions, all four
accuracies, storage modes, compression, M-PML, and `deepwave.ops`.

GPU sanitizer checks (`compute-sanitizer`) run against the normal CUDA build
(no `DW_SANITIZE` rebuild required):

```bash
compute-sanitizer --tool memcheck --error-exitcode 1 python -m pytest tests/test_native_abi.py -k cuda
compute-sanitizer --tool synccheck --error-exitcode 1 python -m pytest tests/test_native_abi.py -k cuda
compute-sanitizer --tool racecheck --error-exitcode 1 python -m pytest tests/test_native_abi.py -k cuda
compute-sanitizer --tool initcheck --error-exitcode 1 python -m pytest tests/test_native_abi.py -k cuda
```

Run `racecheck`, `synccheck`, and `initcheck` alongside `memcheck` to catch
shared-memory data hazards, barrier divergence, and uninitialised device reads
that `memcheck` alone does not diagnose.

## Releasing (maintainers)

1. Update `src/deepwave/_version.py`, `CITATION.cff`, and `CHANGELOG.md`.
2. Tag and push: `git tag vX.Y.Z && git push origin vX.Y.Z`.
3. GitHub Actions builds the sdist and cross-platform wheels, runs smoke and
   wheel-size gates, pauses at the `pypi` environment approval gate, publishes
   to PyPI via OIDC Trusted Publishing, and creates the GitHub Release (which
   triggers Zenodo archiving automatically).
