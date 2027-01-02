"""Static typing (``mypy --strict``) and PEP 562 shim tab-completion tests."""

from __future__ import annotations

import importlib
import os
import pathlib
import subprocess
import sys

import pytest

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"

_VALID_SNIPPET = """\
from collections.abc import Mapping
from typing import Union
import torch
import deepwave
from deepwave.common import cfl_condition
from deepwave.backend_utils import dll, get_backend_function
from deepwave.location_interpolation import DEFAULT_EPS, Hicks
from deepwave.regular_grid import diff1 as reg_diff1, set_pml_profiles as reg_pml
from deepwave.staggered_grid import diff1 as stag_diff1, set_pml_profiles as stag_pml

v = torch.ones(12, 12)
dv = torch.ones(12, 12)
rho = torch.ones(12, 12)
drho = torch.ones(12, 12)
q = torch.ones(12, 12)
lamb = torch.ones(12, 12)
mu = torch.ones(12, 12)
b = torch.ones(12, 12)
c11 = torch.ones(12, 12)
c13 = torch.ones(12, 12)
c33 = torch.ones(12, 12)
c55 = torch.ones(12, 12)
c66 = torch.ones(12, 12)

o1: deepwave.PropagatorOutput = deepwave.Scalar(v, 4.0, v_requires_grad=True)(
    0.001, nt=4, pml_width=2, storage=deepwave.Storage(dtype=torch.bfloat16)
)
o2: deepwave.PropagatorOutput = deepwave.ScalarBorn(
    v, 4.0, dv=dv, dv_requires_grad=True
)(0.001, nt=4, pml_width=2)
o3: deepwave.PropagatorOutput = deepwave.Acoustic(v, rho, 4.0)(
    0.001, nt=4, pml_width=2
)
o4: deepwave.PropagatorOutput = deepwave.AcousticBorn(v, rho, 4.0, dv=dv, drho=drho)(
    0.001, nt=4, pml_width=2
)
o5: deepwave.PropagatorOutput = deepwave.AcousticVti(c11, c13, c33, b, 4.0)(
    0.001, nt=4, pml_width=2, mpml_fraction=0.1
)
o6: deepwave.PropagatorOutput = deepwave.Viscoacoustic(v, rho, q, 4.0)(
    0.001, nt=4, pml_width=2, q_freq=25.0, q_n_mechanisms=2
)
o7: deepwave.PropagatorOutput = deepwave.Elastic(lamb, mu, b, 4.0)(
    0.001, nt=4, pml_width=2, surface_method="ivm"
)
o8: deepwave.PropagatorOutput = deepwave.ElasticBorn(
    lamb, mu, b, 4.0, dlamb=lamb, dmu=mu, dbuoyancy=b
)(0.001, nt=4, pml_width=2)
o9: deepwave.PropagatorOutput = deepwave.ElasticVti(
    c11, c13, c33, c55, b, 4.0, c66=c66
)(0.001, nt=4, pml_width=2)
o10: deepwave.PropagatorOutput = deepwave.Viscoelastic(lamb, mu, b, q, q, 4.0)(
    0.001, nt=4, pml_width=2, q_freq=25.0
)

# Deprecated v0.1.0 kwargs still type-check cleanly while supported until 0.4.0.
_ = deepwave.scalar(v, 4.0, 0.001, nt=4, python_backend="eager")
_ = deepwave.ScalarBorn(v, 4.0, scatter=dv, scatter_requires_grad=True)(
    0.001, nt=4, receiver_locations=torch.zeros(1, 1, 2, dtype=torch.long)
)
_ = deepwave.acoustic(
    v, rho, 4.0, 0.001, nt=4, source_amplitudes_p=torch.zeros(1, 1, 4)
)
_ = deepwave.elastic(
    lamb, mu, b, 4.0, 0.001, nt=4, source_amplitudes_p=torch.zeros(1, 1, 4)
)

# Callback protocol positional-only parameter (lambda and differently-named arg).
def _cb(anything: deepwave.CallbackState) -> None: ...
_cb_f: deepwave.Callback = _cb
_cb_g: deepwave.Callback = lambda s: None
def _cb_h(x: deepwave.CallbackState) -> None: ...
_cb_i: deepwave.Callback = _cb_h

# InitialState typed mapping with AuxiliaryState continuation bundle.
def _restart(
    v_in: torch.Tensor,
    field: torch.Tensor,
    auxiliary: deepwave.AuxiliaryState,
    output: deepwave.PropagatorOutput,
) -> None:
    state: Mapping[str, Union[torch.Tensor, deepwave.AuxiliaryState]] = {
        "wavefield_0": field,
        "auxiliary_state": auxiliary,
    }
    initial: deepwave.InitialState = state
    final: Mapping[str, Union[torch.Tensor, deepwave.AuxiliaryState]] = (
        output.final_state
    )
    deepwave.scalar(v_in, 4.0, 0.001, initial_state=initial, nt=5)
    deepwave.scalar(v_in, 4.0, 0.001, initial_state=final, nt=5)

_shim_refs = (
    cfl_condition,
    dll,
    get_backend_function,
    DEFAULT_EPS,
    Hicks,
    reg_diff1,
    reg_pml,
    stag_diff1,
    stag_pml,
    o1,
    o2,
    o3,
    o4,
    o5,
    o6,
    o7,
    o8,
    o9,
    o10,
    _cb_f,
    _cb_g,
    _cb_i,
    _restart,
)
"""

_INVALID_CASES: list[tuple[str, str]] = [
    ("Scalar.__init__", "deepwave.Scalar(v, 4.0, totally_fake_kwarg=123)"),
    ("Scalar.__call__", "deepwave.Scalar(v, 4.0)(0.001, totally_fake_kwarg=456)"),
    (
        "Scalar.forward",
        "deepwave.Scalar(v, 4.0).forward(0.001, totally_fake_kwarg=456)",
    ),
    ("ScalarBorn.__init__", "deepwave.ScalarBorn(v, 4.0, dv=v, fake_kw=1)"),
    ("ScalarBorn.__call__", "deepwave.ScalarBorn(v, 4.0, dv=v)(0.001, fake_kw=1)"),
    (
        "ScalarBorn.forward_rejects_dv",
        "deepwave.ScalarBorn(v, 4.0, dv=v)(0.001, dv=v)",
    ),
    ("Acoustic.__init__", "deepwave.Acoustic(v, v, 4.0, fake_kw=1)"),
    ("Acoustic.__call__", "deepwave.Acoustic(v, v, 4.0)(0.001, fake_kw=1)"),
    ("AcousticBorn.__init__", "deepwave.AcousticBorn(v, v, 4.0, fake_kw=1)"),
    ("AcousticBorn.__call__", "deepwave.AcousticBorn(v, v, 4.0)(0.001, dv=v)"),
    ("AcousticVti.__init__", "deepwave.AcousticVti(v, v, v, v, 4.0, fake_kw=1)"),
    ("AcousticVti.__call__", "deepwave.AcousticVti(v, v, v, v, 4.0)(0.001, fake_kw=1)"),
    ("Viscoacoustic.__init__", "deepwave.Viscoacoustic(v, v, v, 4.0, fake_kw=1)"),
    (
        "Viscoacoustic.__call__",
        "deepwave.Viscoacoustic(v, v, v, 4.0)(0.001, fake_kw=1)",
    ),
    ("Elastic.__init__", "deepwave.Elastic(v, v, v, 4.0, fake_kw=1)"),
    ("Elastic.__call__", "deepwave.Elastic(v, v, v, 4.0)(0.001, fake_kw=1)"),
    ("ElasticBorn.__init__", "deepwave.ElasticBorn(v, v, v, 4.0, fake_kw=1)"),
    ("ElasticBorn.__call__", "deepwave.ElasticBorn(v, v, v, 4.0)(0.001, dlamb=v)"),
    ("ElasticVti.__init__", "deepwave.ElasticVti(v, v, v, v, v, 4.0, fake_kw=1)"),
    ("ElasticVti.__call__", "deepwave.ElasticVti(v, v, v, v, v, 4.0)(0.001, c66=v)"),
    ("Viscoelastic.__init__", "deepwave.Viscoelastic(v, v, v, v, v, 4.0, fake_kw=1)"),
    (
        "Viscoelastic.__call__",
        "deepwave.Viscoelastic(v, v, v, v, v, 4.0)(0.001, fake_kw=1)",
    ),
]


@pytest.fixture(scope="module")
def mypy_cache_dir(shared_mypy_cache: pathlib.Path) -> pathlib.Path:
    """Shared session incremental mypy cache directory."""
    return shared_mypy_cache


def _run_mypy(
    snippet_paths: list[pathlib.Path], cache_dir: pathlib.Path
) -> subprocess.CompletedProcess[str]:
    pytest.importorskip("mypy")
    import deepwave

    env = dict(os.environ)
    dw_file = getattr(deepwave, "__file__", None)
    if dw_file is not None and pathlib.Path(dw_file).resolve().is_relative_to(_SRC_DIR):
        env["MYPYPATH"] = str(_SRC_DIR)
    return subprocess.run(  # noqa: S603
        [
            sys.executable,
            "-m",
            "mypy",
            "--strict",
            "--no-error-summary",
            "--cache-dir",
            str(cache_dir),
            "--python-executable",
            sys.executable,
            *(str(p) for p in snippet_paths),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        check=False,
    )


@pytest.mark.xdist_group("mypy")
def test_mypy_strict_valid_modules_shims_protocols_and_invalid_kwargs(
    tmp_path: pathlib.Path, mypy_cache_dir: pathlib.Path
) -> None:
    """Single batched mypy --strict run checks all valid APIs & rejects 22 bad calls."""
    valid_path = tmp_path / "valid_calls.py"
    valid_path.write_text(_VALID_SNIPPET, encoding="utf-8")

    lines = ["import torch", "import deepwave", "v = torch.ones(12, 12)"]
    case_lines: dict[int, str] = {}
    for label, expr in _INVALID_CASES:
        lines.append(expr)
        case_lines[len(lines)] = label
    invalid_path = tmp_path / "invalid_calls.py"
    invalid_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    proc = _run_mypy([valid_path, invalid_path], mypy_cache_dir)
    output = proc.stdout + proc.stderr
    assert proc.returncode == 1, (
        f"Expected mypy exit code 1 (invalid_calls.py errors only), "
        f"got {proc.returncode}:\n{output}"
    )

    valid_errors = [
        line
        for line in output.splitlines()
        if pathlib.Path(line.split(":", 1)[0]).name == "valid_calls.py"
    ]
    assert not valid_errors, (
        "mypy --strict reported errors in valid_calls.py:\n" + "\n".join(valid_errors)
    )

    missing = [
        f"line {ln} ({label})"
        for ln, label in case_lines.items()
        if f"invalid_calls.py:{ln}: error:" not in output
    ]
    assert not missing, (
        f"mypy --strict failed to report errors on: {missing}\nFull output:\n{output}"
    )


@pytest.mark.parametrize(
    "shim_name",
    [
        "common",
        "backend_utils",
        "location_interpolation",
        "regular_grid",
        "staggered_grid",
    ],
)
def test_deprecated_shims_expose_dir_matching_all(shim_name: str) -> None:
    """Each PEP 562 deprecated shim exposes ``__dir__()`` matching ``__all__``."""
    mod = importlib.import_module(f"deepwave.{shim_name}")
    assert sorted(dir(mod)) == sorted(mod.__all__)
