# Deepwave Engineering Guide

This file records the non-negotiable architectural and testing rules for contributors and automated agents working in this repository.

## Testing philosophy — do NOT add propagator finite-difference gradchecks

- **PyTorch eager autograd is the exact discrete gradient oracle.** Every compiled propagator (`backend="compiled"`) has an independent pure-PyTorch eager implementation (`backend="eager"`). Comparing compiled forward outputs and reverse-mode gradients against eager autograd in `float64` on short random-input runs (odd and even `nt`, random models, random sources, random initial wavefields, and random output weights across every output tensor) verifies every stencil coefficient, PML recurrence, boundary condition, rheology term, and adjoint accumulation to ~`1e-12` in milliseconds.
- **Do NOT add manual finite-difference gradient checks** (`torch.autograd.gradcheck` or hand-coded `f(x + eps) - f(x - eps)` loops) on propagators. They are orders of magnitude slower, noisier (floating-point cancellation), and strictly weaker than compiled-vs-eager autograd parity plus exact rational SymPy adjoint checks (`tests/test_adjoint_symbolic.py`).
- **Keep tests fast and warning-free.** Use canonical parameter names (`backend=`, `source_amplitudes_volume_rate`, `source_amplitudes_pressure_rate`, `sc_receiver_locations`) everywhere. Never enable `torch.autograd.set_detect_anomaly(True)` globally or per-module across unrelated tests.
- **Always pass `encoding="utf-8"`** on every text `open()`, `Path.read_text()`, and `Path.write_text()` call so the suite passes under `LC_ALL=C PYTHONUTF8=0`.

## Native engine & wheel portability

- **4-layer factored engine (`src/deepwave/native/`):** All 10 propagators and `deepwave.ops` dispatch through one versioned flat C-struct ABI (`dw_abi.h`: 6 exported symbols — `dw_abi_version`, `dw_cpu_features`, `dw_cuda_available`, `dw_cuda_init_fatbin`, `dw_execute`, `dw_op_apply`) backed by 3 physics wave engines (`dw_nodal`, `dw_acoustic`, `dw_elastic`), a shared boundary module (`dw_boundary`), a SymPy-verified constitutive module (`dw_constitutive` + `scripts/generate_physics.py`), and a storage layer (`dw_storage`). Do not copy-paste per-propagator `.c`/`.cu` kernels.
- **NO NVCC fatbin compression:** Never pass `-Xfatbin=-compress-all` or `--compress-mode=size` to `nvcc`; compressed fatbins fail on older CUDA drivers and break portability. Keep the uncompressed CUDA fatbin bundle (`deepwave_cuda.dwfb`) small via factored kernels and include a portable `compute_50` PTX fallback.
- **Zero framework/runtime linkage in `libdeepwave_C.so`:** Never link against `libtorch`, `libpython`, `libcudart`, or `libstdc++`. GPU execution uses pure C11 `dlopen("libcuda.so.1")` / `LoadLibraryA("nvcuda.dll")`.
- **Stream & multi-GPU safety:** Pass all CUDA kernel parameters by value (no `__constant__` device globals), never call `cudaDeviceSynchronize()` / `torch.cuda.synchronize()` on compute paths, and always save/restore the caller's CUDA context (`DwCudaCtxGuard`).

## Conventions & defaults

- Prefer standard Python/CMake/GitHub Actions defaults over bespoke scripts so Dependabot and standard tooling keep working cleanly.
- Documentation and user-facing prose use British English (`python scripts/check_dialect.py`). Keep docs concise, concrete, and example-first.

## Engineering discipline & anti-regression guardrails

- **No unapproved architectural rewrites:** Keep the macro-architecture (4-layer factored native engine, 6-symbol C ABI, uncompressed CUDA fatbin bundle, pure-PyTorch eager oracle, composable `deepwave.ops`, and unified `survey()`/`revolve()`). Make surgical, incremental improvements in small, focused, verifiable commits — never mega-commits or blank-slate rewrites without explicit maintainer approval.
- **Never strip docstrings or explanatory comments to reduce LOC:** Public Sphinx `autodoc` modules (`Args:`, `Returns:`, `Raises:`, caveats) and non-obvious numerical/ABI invariants in `_engine/` and `src/deepwave/native/` are part of the product. Measure code simplification by eliminating genuine duplication and dead code, never by deleting documentation or comments.
- **Never delete or weaken tests without proving coverage transfer:** Before removing any test file or test function, verify every unique assertion lives in a remaining test suite, and honour all published stability contracts (`docs/stability.rst`, `0.4.0` deprecation floor).
- **Verify with the exact CI commands before claiming completion:** Run `ruff format --check` and `ruff check` across all CI directories (`src/deepwave/ tests/ docs/ scripts/ benchmarks/`), `mypy src/`, `scripts/check_dialect.py`, `scripts/generate_physics.py --check`, `clang-format` / `clang-tidy` on `src/deepwave/native/`, and `pytest -W error` under `LC_ALL=C PYTHONUTF8=0 PYTHONCOERCECLOCALE=0`. Never report success from a partial subset.
