## What

<!-- What does this PR change? -->

## Why

<!-- What problem does this solve, or what does it enable? Link an issue if there is one. -->

## Tests run

- [ ] `LC_ALL=C PYTHONUTF8=0 pytest tests/ -m "not slow"` passes locally
- [ ] `ruff format --check` / `ruff check` / `mypy src/` / `scripts/check_dialect.py` are clean

## Gradient & native engine changes

<!-- Deepwave verifies compiled gradients against PyTorch eager autograd in
     float64 (`tests/test_combinatorial_oracle.py`, `tests/test_ops.py`,
     `tests/test_viscoelastic.py`) and exact rational SymPy adjoints
     (`tests/test_adjoint_symbolic.py`). Do NOT add manual finite-difference
     gradchecks on propagators (see AGENTS.md). -->

- [ ] Not applicable — no native engine or gradient-path code touched
- [ ] Applicable — verified compiled-vs-eager parity, symbolic adjoints, and
      native ABI / CUDA portability (zero NVCC fatbin compression)
