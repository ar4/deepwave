"""Pytest configuration for the Deepwave test suite.

The suite can be run in parallel with ``pytest-xdist``::

    pytest -n auto

Each test is small (typically a couple of shots) and the propagators already
parallelise over shots with a multi-threaded backend. If every xdist worker
*also* lets its numerical libraries spin up a full thread pool, the CPU is
massively oversubscribed and the parallel run is actually slower than a serial
one. The libraries involved (OpenMP/libgomp in the compiled backend, OpenBLAS
behind NumPy/SciPy, MKL, NumExpr, and TorchInductor's compile pool) each read
their own environment variable, so we pin them all to a single thread *per
worker* below. With this, ``N`` workers use ``N`` cores. Serial runs (no xdist)
are left untouched so the backend can still use multiple threads per shot.

The thread limits are applied before NumPy/torch are imported in the worker so
that the libraries pick them up.
"""

import os
import re
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

_COMPILE_NODEID_RE = re.compile(
    r"(?:test_compile|torch_compile|fullgraph|python_backend)"
)

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


@pytest.fixture(scope="session")
def shared_mypy_cache(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Shared per-worker incremental mypy cache for typing tests."""
    return tmp_path_factory.mktemp("mypy_cache")


@pytest.fixture(params=["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def numerics_device(request: pytest.FixtureRequest) -> str:
    """Run numerical regressions on each backend, including the GPU release stage."""
    import torch

    device = str(request.param)
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    return device


@pytest.fixture(autouse=True)
def _isolate_torch_compile_cache(request: pytest.FixtureRequest) -> None:
    """Reset Dynamo only on tests that actually invoke ``torch.compile``.

    Calling ``torch._dynamo.reset()`` unconditionally—or matching the bare
    substring ``"compile"``, which accidentally hits every native
    ``"compiled"`` backend test—adds avoidable overhead and discards
    TorchInductor caches between unrelated tests.
    """
    nodeid = request.node.nodeid.lower()
    if _COMPILE_NODEID_RE.search(nodeid):
        import torch._dynamo

        torch._dynamo.reset()


@pytest.fixture(autouse=True)
def _restore_torch_globals() -> Iterator[None]:
    """Keep one test's dtype, thread count and anomaly mode from leaking."""
    import torch

    dtype = torch.get_default_dtype()
    threads = torch.get_num_threads()
    anomaly = torch.is_anomaly_enabled()
    try:
        torch.set_flush_denormal(False)
        yield
    finally:
        if torch.get_default_dtype() != dtype:
            torch.set_default_dtype(dtype)
        if torch.get_num_threads() != threads:
            torch.set_num_threads(threads)
        if torch.is_anomaly_enabled() != anomaly:
            torch.autograd.set_detect_anomaly(anomaly)


@pytest.fixture(autouse=True)
def _chdir_to_tmp_path(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Run every test with its cwd anchored under pytest's own tmp tree.

    Disk-mode storage (``storage_mode="disk"``) creates a
    ``deepwave_tmp_<pid>_<uuid>`` directory under ``storage_path`` (see
    ``_storage.py``'s ``TemporaryStorage``). That default is now the system
    temporary directory rather than the working directory, so this fixture no
    longer governs where the scratch directory lands -- but a test that passes
    ``storage_path="."`` explicitly, or any test that writes a relative path,
    still would. Without the fixture such a directory lands wherever the test
    process happened to be invoked from (leaking into the repo root).
    Chdir-ing into pytest's per-test ``tmp_path`` means it lands under
    pytest's own (auto-cleaned) tmp tree instead. Tests that need to read a
    repo file must use an absolute path anchored on ``__file__``, not a path
    relative to the invocation directory.
    """
    monkeypatch.chdir(tmp_path)


def pytest_collection_modifyitems(
    config: pytest.Config,
    items: "list[pytest.Item]",
) -> None:
    """Filter narrow upstream warnings emitted inside supported PyTorch APIs."""
    del config
    known_torch_warnings = (
        # Torch 2.4's own torch.utils.checkpoint recompute path calls the
        # deprecated torch.cpu.amp.autocast even when CPU autocast is disabled.
        pytest.mark.filterwarnings(
            "ignore:`torch\\.cpu\\.amp\\.autocast\\(args\\.\\.\\.\\)` is "
            "deprecated.*:FutureWarning:torch\\."
        ),
        # Newer PyTorch releases call deprecated torch.jit.script internally
        # inside torch._decomp.decompositions_for_jvp during torch.func.jvp.
        pytest.mark.filterwarnings(
            "ignore:`torch\\.jit\\.script` is deprecated\\..*:FutureWarning:torch\\."
        ),
        # Torch 2.4 warns on pickle.loads (via torch.storage._load_from_bytes)
        # and on explicit torch.load(..., weights_only=False) in serialisation
        # round-trip tests; deepwave itself never calls torch.load.
        pytest.mark.filterwarnings(
            "ignore:You are using `torch\\.load` with `weights_only=False`.*:"
            "FutureWarning:torch\\."
        ),
        pytest.mark.filterwarnings(
            "ignore:You are using `torch\\.load` with `weights_only=False`.*:"
            "FutureWarning:(tests\\.)?test_"
        ),
        # Newer Dynamo's VariableBuilder and meta_utils.safe_grad probe ``.grad``
        # on non-leaf tensors while wrapping graph inputs; scoped strictly to
        # torch._dynamo / torch._subclasses so any real non-leaf .grad access
        # in Deepwave or tests still fails -W error.
        pytest.mark.filterwarnings(
            "ignore:The \\.grad attribute of a Tensor that is not a leaf Tensor "
            "is being accessed.*:UserWarning:torch\\.(_dynamo|_subclasses)\\."
        ),
        # Torch 2.6 Inductor serialisation warning.
        pytest.mark.filterwarnings(
            "ignore:.*skipfiles_inline_module_allowlist.*:UserWarning"
        ),
    )
    for item in items:
        for warning_filter in known_torch_warnings:
            item.add_marker(warning_filter)


_xdist_worker = bool(os.environ.get("PYTEST_XDIST_WORKER"))
if _xdist_worker:
    for _var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "TORCHINDUCTOR_COMPILE_THREADS",
    ):
        os.environ.setdefault(_var, "1")
    # Avoid OpenMP active spin-wait contention across parallel xdist workers.
    os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    os.environ.setdefault("GOMP_SPINCOUNT", "0")


def pytest_configure(config: pytest.Config) -> None:
    """Set worker runtime options before pytest imports test modules."""
    import torch

    if _xdist_worker:
        torch.set_num_threads(1)
    # Some PyTorch CPU builds enable flush-to-zero/denormals-are-zero. The
    # numerical tests include subnormal inputs, so leave IEEE handling enabled.
    torch.set_flush_denormal(False)
