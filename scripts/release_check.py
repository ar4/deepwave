#!/usr/bin/env python3
"""Run accountable local release checks; write small JSON and per-stage logs.

From the checkout: ``python scripts/release_check.py --stage fast
--wheel /path/to/wheel``. An absolute path to this script also works from
another directory.
The selected interpreter must import the candidate from a clean installation
with its native library beside the Python package; editable/source-tree
imports are rejected. Supply the exact installed wheel with ``--wheel``;
the runner checks its Python and native bytes. Test, lint, and docs
dependencies must also be installed.
Use ``--stage all`` for the complete local release gate: static analysis
(``ruff``, ``mypy``, ``codespell``, British dialect, SymPy physics headers,
``clang-format``, version consistency, zero fatbin compression), strict
``clang-tidy``, wheel hygiene and smoke checks, strict Sphinx docs and
jupytext notebook sync, CPU smoke examples, full pytest stages under
``-W error`` and ASCII locale (``LC_ALL=C PYTHONUTF8=0``) with the 92%
statement coverage gate, GCC ASan+UBSan native checks, and CUDA GPU tests.
A CPU-only run reports the CUDA stage as failed; it never calls a skip a pass.

To include comparisons with the released 0.0.27 package, install it in a
separate environment and set ``DEEPWAVE_V0027_PYTHON`` to that environment's
Python. Unset, those comparisons skip; when set, the runner verifies the
interpreter imports 0.0.27 before collecting or running tests.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PLUGIN = "scripts._release_pytest_plugin"
ASCII_LOCALE_ENV: dict[str, str] = {
    "LC_ALL": "C",
    "PYTHONUTF8": "0",
    "PYTHONCOERCECLOCALE": "0",
}
WHEEL_SIZE_BUDGET_BYTES = 25 * 1024 * 1024  # 25 MiB (matches publish.yml)
RUFF_DIRS: tuple[str, ...] = (
    "src/deepwave/",
    "tests/",
    "docs/",
    "scripts/",
    "benchmarks/",
)
CODESPELL_PATHS: tuple[str, ...] = (
    "src/",
    "docs/",
    "tests/",
    "scripts/",
    "benchmarks/",
    "README.md",
    "AGENTS.md",
    "CONTRIBUTING.md",
    "CHANGELOG.md",
)
PAIRED_NOTEBOOK_SCRIPTS: tuple[str, ...] = (
    "docs/example_generated_model.py",
    "docs/example_elastic.py",
    "docs/example_photoacoustic.py",
    "docs/example_fwi_recipes.py",
)
SOURCE_PATHS = (
    "src",
    "tests",
    "scripts",
    "docs",
    "benchmarks",
    ".github",
    "CMakeLists.txt",
    "pyproject.toml",
    "README.md",
    "AGENTS.md",
    "CHANGELOG.md",
    "CONTRIBUTING.md",
    "LICENSE",
    "CITATION.cff",
    "ruff.toml",
    ".clang-format",
    ".clang-tidy",
)
PHYSICS_FILES = (
    "tests/test_physics_analytical.py",
    "tests/test_physics_conservation_and_convergence.py",
    "tests/test_extreme_stability.py",
    "tests/test_convergence.py",
    "tests/test_adjoint_dot_product.py",
    "tests/test_gradient_exactness.py",
    "tests/test_reciprocity.py",
    "tests/test_boundary.py",
    "tests/test_determinism.py",
    "tests/test_adjoint_symbolic.py",
    "tests/test_equivalence_matrix.py",
    "tests/test_elastic_lamb.py",
    "tests/test_vti_physics.py",
    "tests/test_vti_oblique_interface.py",
    "tests/test_vti_visco_pml_reference.py",
    "tests/test_gradient_sampling_math.py",
    "tests/test_gradient_sampling_characterisation.py",
    "tests/test_heterogeneous_cfl.py",
)
STAGES: dict[str, tuple[str, ...]] = {
    "fast": (
        "tests",
        "-m",
        "not slow and not gpu",
        "-k",
        "not torch_compile and not test_compile and not python_backend",
    ),
    "physics": (*PHYSICS_FILES, "-m", "not slow and not gpu"),
    "heavy": ("tests", "-m", "slow and not gpu"),
    "compile": (
        "tests",
        "-k",
        "torch_compile or test_compile or python_backend",
        "-m",
        "not gpu",
    ),
    "anchors": (
        "tests/test_adjoint_symbolic.py",
        "tests/test_combinatorial_oracle.py",
        "tests/test_stress_edge_cases.py",
        "-m",
        "not gpu and not slow",
    ),
    "gpu": ("tests", "-m", "gpu"),
}
NON_PYTEST_STAGES: tuple[str, ...] = (
    "static",
    "tidy",
    "wheel",
    "docs",
    "examples",
    "sanitize",
)
ALL_STAGE_ORDER: tuple[str, ...] = (
    "static",
    "tidy",
    "wheel",
    "docs",
    "examples",
    "fast",
    "physics",
    "heavy",
    "compile",
    "anchors",
    "sanitize",
    "gpu",
)


def _run(
    command: list[str],
    *,
    env: dict[str, str] | None = None,
    cwd: Path = ROOT,
    timeout: float | None = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603 - explicit argv, never a shell
        command,
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
        timeout=timeout,
    )


def _find_executable(*names: str, python: str | None = None) -> str | None:
    """Locate the first available executable in ``python``'s bin dir or PATH."""
    search_dirs: list[Path] = []
    if python is not None:
        search_dirs.append(Path(python).absolute().parent)
    for name in names:
        for directory in search_dirs:
            candidate = directory / name
            if candidate.is_file() and os.access(candidate, os.X_OK):
                return str(candidate)
        found = shutil.which(name)
        if found is not None:
            return found
    return None


def _run_logged(
    command: list[str],
    out: Path,
    label: str,
    *,
    env: dict[str, str] | None = None,
    cwd: Path = ROOT,
    timeout: float | None = None,
) -> dict[str, Any]:
    """Run ``command`` and record combined stdout/stderr into ``out/<label>.log``."""
    out = out.resolve()
    log_path = out / f"{label}.log"
    start = time.monotonic()
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.run(  # noqa: S603 - explicit argv, never a shell
            command,
            cwd=cwd,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            check=False,
            timeout=timeout,
        )
    duration = time.monotonic() - start
    return {
        "command": command,
        "exit_code": proc.returncode,
        "duration_seconds": round(duration, 3),
        "valid": proc.returncode == 0,
        "log": str(log_path),
    }


def _check_no_fatbin_compression(root: Path = ROOT) -> tuple[bool, str]:
    """Reject forbidden NVCC fatbin compression flags in CMakeLists.txt and src/."""
    targets = [root / "CMakeLists.txt", *(root / "src").rglob("*")]
    for path in targets:
        if not path.is_file() or path.suffix in {".so", ".dwfb", ".pyc", ".o"}:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        if path.name == "CMakeLists.txt":
            text = "\n".join(line.split("#", 1)[0] for line in text.splitlines())
        else:
            text = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
            text = re.sub(r"//.*", "", text)
        if "compress-all" in text or "compress-mode" in text:
            return (
                False,
                f"NVCC fatbin compression flag found in {path} "
                "(forbidden: breaks older CUDA drivers).",
            )
    return True, "no NVCC fatbin compression flags found"


def _check_version_consistency(
    installed_version: str, root: Path = ROOT
) -> tuple[bool, str]:
    """Verify ``src/deepwave/_version.py``, ``CITATION.cff``, and installed version."""
    ver_text = (root / "src" / "deepwave" / "_version.py").read_text(encoding="utf-8")
    m = re.search(r'__version__\s*=\s*["\']([^"\']+)["\']', ver_text)
    if not m:
        return False, "could not parse __version__ from src/deepwave/_version.py"
    src_version = m.group(1)
    cff_text = (root / "CITATION.cff").read_text(encoding="utf-8")
    cm = re.search(r"^version:\s*(\S+)", cff_text, re.MULTILINE)
    cff_version = cm.group(1) if cm else None
    if cff_version != src_version:
        return False, f"CITATION.cff version {cff_version!r} != {src_version!r}"
    if installed_version != src_version:
        return (
            False,
            f"installed deepwave version {installed_version!r} != {src_version!r}",
        )
    return (
        True,
        f"version consistent across _version.py, CITATION.cff, wheel ({src_version})",
    )


def _check_wheel_size(
    wheel: Path, budget_bytes: int = WHEEL_SIZE_BUDGET_BYTES
) -> tuple[bool, str]:
    """Verify wheel fits under the 25 MiB release size budget."""
    size = wheel.stat().st_size
    if size <= 0 or size > budget_bytes:
        return (
            False,
            f"wheel {wheel.name} ({size} bytes) outside (0, {budget_bytes}] budget",
        )
    return True, f"{wheel.name}: {size} bytes (budget {budget_bytes})"


def _source_identity() -> dict[str, str]:
    git = shutil.which("git")
    if git is None:
        raise RuntimeError("git is required to identify the candidate")
    commit = _run([git, "rev-parse", "HEAD"]).stdout.strip()
    proc = subprocess.run(  # noqa: S603 - explicit git argv
        [
            git,
            "ls-files",
            "-z",
            "--cached",
            "--others",
            "--exclude-standard",
            "--",
            *SOURCE_PATHS,
        ],
        cwd=ROOT,
        capture_output=True,
        check=True,
    )
    digest = hashlib.sha256()
    for relative in sorted(set(proc.stdout.split(b"\0")) - {b""}):
        path = ROOT / os.fsdecode(relative)
        if not path.is_file():
            continue
        digest.update(relative + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return {"commit": commit, "public_content_sha256": digest.hexdigest()}


def _interpreter_info(python: str) -> dict[str, Any]:
    code = """import hashlib, importlib.util, json, pathlib, platform, sys
import torch, deepwave
from deepwave._engine import native as _dw_native
path = str(pathlib.Path(_dw_native.dll._name).resolve())
fatbin = pathlib.Path(path).parent / 'deepwave_cuda.dwfb'
pkg_root = pathlib.Path(deepwave.__file__).parent
modules = {
    p.relative_to(pkg_root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
    for p in pkg_root.rglob('*.py')
    if 'native' not in p.relative_to(pkg_root).parts
}
print(json.dumps(dict(python=sys.executable, python_version=sys.version,
 torch=torch.__version__, deepwave=deepwave.__version__, python_modules=modules,
 package=deepwave.__file__, library=path,
 library_sha256=(hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()
                 if path else None),
 fatbin=(str(fatbin.resolve()) if fatbin.is_file() else None),
 fatbin_sha256=(hashlib.sha256(fatbin.read_bytes()).hexdigest()
                if fatbin.is_file() else None),
 platform=platform.platform(), cuda_available=torch.cuda.is_available(),
 cuda_devices=[dict(index=i, name=torch.cuda.get_device_name(i),
 memory=torch.cuda.get_device_properties(i).total_memory)
 for i in range(torch.cuda.device_count())])))"""
    proc = _run([python, "-c", code])
    if proc.returncode:
        raise RuntimeError(
            f"interpreter import failed ({proc.returncode}): {proc.stderr[-1000:]}"
        )
    info = json.loads(proc.stdout.strip().splitlines()[-1])
    if not info.get("library_sha256"):
        raise RuntimeError("selected interpreter did not resolve a native library")
    _validate_installed_paths(info)
    pkg_src = ROOT / "src" / "deepwave"
    expected_modules = {
        path.relative_to(pkg_src).as_posix(): hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
        for path in pkg_src.rglob("*.py")
        if "native" not in path.relative_to(pkg_src).parts
    }
    if info.get("python_modules") != expected_modules:
        raise RuntimeError(
            "selected interpreter's Deepwave Python files differ from this "
            "candidate; build and install this candidate before qualification"
        )
    for compiler in ("cc", "c++", "nvcc"):
        executable = shutil.which(compiler)
        if executable is None:
            continue
        result = _run([executable, "--version"])
        if result.returncode == 0:
            info[compiler] = result.stdout.splitlines()[0]
    return info


def _validate_installed_paths(info: dict[str, Any]) -> None:
    """Reject editable Python and mismatched native libraries before test collection."""
    package_file = Path(info["package"]).resolve()
    library = Path(info["library"]).resolve()
    source_package = (ROOT / "src" / "deepwave").resolve()
    if package_file.parent == source_package:
        raise RuntimeError(
            "selected interpreter imports editable/source-tree Deepwave; "
            "install the candidate wheel in a clean target first"
        )
    if package_file.name != "__init__.py" or library.parent != package_file.parent:
        raise RuntimeError(
            "selected interpreter loads Python and native Deepwave from "
            "different package directories"
        )


def _wheel_identity(wheel: Path, info: dict[str, Any]) -> dict[str, str]:
    """Verify that the selected interpreter loaded this exact wheel payload."""
    if not wheel.is_file() or wheel.suffix != ".whl":
        raise RuntimeError(f"candidate wheel is missing or invalid: {wheel}")
    try:
        with zipfile.ZipFile(wheel) as archive:
            members = {
                name
                for name in archive.namelist()
                if name.startswith("deepwave/") and not name.endswith("/")
            }
            expected = {
                f"deepwave/{name}": digest
                for name, digest in info["python_modules"].items()
            }
            expected[f"deepwave/{Path(info['library']).name}"] = info["library_sha256"]
            if info.get("fatbin_sha256"):
                expected["deepwave/deepwave_cuda.dwfb"] = info["fatbin_sha256"]
            packaged_python = {name for name in members if name.endswith(".py")}
            if packaged_python != {name for name in expected if name.endswith(".py")}:
                raise RuntimeError(
                    "candidate wheel Python module list differs from the "
                    "installed package"
                )
            for name, digest in expected.items():
                if name not in members:
                    raise RuntimeError(f"candidate wheel is missing {name}")
                actual = hashlib.sha256()
                with archive.open(name) as payload:
                    for chunk in iter(lambda: payload.read(1024 * 1024), b""):
                        actual.update(chunk)
                if actual.hexdigest() != digest:
                    raise RuntimeError(
                        f"selected interpreter's {name} differs from the "
                        "candidate wheel"
                    )
    except (OSError, zipfile.BadZipFile) as error:
        raise RuntimeError(f"cannot read candidate wheel {wheel}: {error}") from error
    wheel_digest = hashlib.sha256()
    with wheel.open("rb") as payload:
        for chunk in iter(lambda: payload.read(1024 * 1024), b""):
            wheel_digest.update(chunk)
    return {"path": str(wheel.resolve()), "sha256": wheel_digest.hexdigest()}


def _reference_interpreter_info() -> dict[str, Any] | None:
    """Validate an explicitly requested legacy comparison before expensive work."""
    variable = "DEEPWAVE_V0027_PYTHON"
    python = os.environ.get(variable)
    if not python:
        return None
    code = """import hashlib, importlib.metadata, importlib.util, json, pathlib, sys
import torch, deepwave
spec = importlib.util.find_spec('deepwave.libdeepwave_C')
path = spec.origin if spec is not None else None
print(json.dumps(dict(python=sys.executable, python_version=sys.version,
 deepwave=importlib.metadata.version('deepwave'), torch=torch.__version__,
 package=deepwave.__file__, library=path,
 library_sha256=(hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()
                 if path else None))))"""
    try:
        proc = _run([python, "-c", code], timeout=30)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise RuntimeError(f"{variable}: cannot run {python!r}: {error}") from error
    if proc.returncode:
        raise RuntimeError(
            f"{variable}: {python!r} could not import the reference package "
            f"({proc.returncode}): {proc.stderr[-1000:]}"
        )
    try:
        info = json.loads(proc.stdout.strip())
    except ValueError as error:
        raise RuntimeError(f"{variable}: invalid interpreter probe result") from error
    if not isinstance(info, dict) or info.get("deepwave") != "0.0.27":
        raise RuntimeError(
            f"{variable}: {python!r} must import deepwave==0.0.27; got {info!r}"
        )
    if not info.get("library_sha256"):
        raise RuntimeError(f"{variable}: reference native library was not resolved")
    return info


def _base_child_env(
    out: Path,
    *,
    ascii_locale: bool = True,
    extra_env: dict[str, str] | None = None,
) -> dict[str, str]:
    out = out.resolve()
    env = os.environ.copy()
    if ascii_locale:
        env.update(ASCII_LOCALE_ENV)
    env.update(extra_env or {})
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.setdefault("TMPDIR", str(out))
    (out / "cache" / "torch" / "kernels").mkdir(parents=True, exist_ok=True)
    env.setdefault("XDG_CACHE_HOME", str(out / "cache"))
    env.setdefault("TORCHINDUCTOR_CACHE_DIR", str(out / "inductor"))
    env.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "2")
    env.setdefault("PIP_CACHE_DIR", str(out / "pip"))
    env.setdefault("CCACHE_DIR", str(out / "ccache"))
    env.setdefault("MYPY_CACHE_DIR", str(out / "mypy"))
    env.setdefault("RUFF_CACHE_DIR", str(out / "ruff"))
    env.setdefault("COVERAGE_FILE", str(out / ".coverage"))
    return env


def _pytest(
    python: str,
    args: tuple[str, ...],
    out: Path,
    label: str,
    *,
    collect_only: bool = False,
    extra_env: dict[str, str] | None = None,
    workers: int = 0,
    strict_warnings: bool = True,
    ascii_locale: bool = True,
    cov_append: bool = False,
) -> dict[str, Any]:
    # Children always run from ROOT, even when the caller supplied --out
    # relative to another working directory. Both processes must use the
    # same report and cache paths.
    out = out.resolve()
    result_path = out / f"{label}.json"
    log_path = out / f"{label}.log"
    # A reused output directory must not turn an exit-zero child that never
    # starts a pytest session (for example --help in PYTEST_ADDOPTS) into a
    # pass by reading the previous invocation's report.
    result_path.unlink(missing_ok=True)
    env = _base_child_env(out, ascii_locale=ascii_locale, extra_env=extra_env)
    env["DEEPWAVE_RELEASE_RESULT"] = str(result_path)
    if workers > 1:
        env["TORCHINDUCTOR_COMPILE_THREADS"] = "1"
    command = [python, "-m", "pytest", "-q", "-rs", "-p", PLUGIN]
    if strict_warnings and not collect_only:
        command.extend(("-W", "error"))
    if cov_append and not collect_only:
        command.extend(("--cov=deepwave", "--cov-branch", "--cov-append"))
    command.extend(args)
    if workers > 1 and not collect_only:
        command.extend(("-n", str(workers), "--dist=loadgroup"))
    if collect_only:
        command.append("--collect-only")
    start = time.monotonic()
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.run(  # noqa: S603 - explicit argv, never a shell
            command,
            cwd=ROOT,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            check=False,
        )
    duration = time.monotonic() - start
    data: dict[str, Any] = {}
    if result_path.is_file():
        try:
            data = json.loads(result_path.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            data = {}
    selected = data.get("selected_ids")
    deselected = data.get("deselected_ids")
    outcomes = data.get("outcomes")
    valid = (
        proc.returncode == 0
        and isinstance(selected, list)
        and bool(selected)
        and len(set(selected)) == len(selected)
        and isinstance(deselected, list)
        and isinstance(outcomes, dict)
        and not data.get("collection_errors")
        and data.get("pytest_exit_code") == 0
        and (collect_only or set(outcomes) == set(selected))
        and (collect_only or set(outcomes.values()) <= {"passed", "failed", "skipped"})
        and (collect_only or "failed" not in outcomes.values())
        and (collect_only or "passed" in outcomes.values())
    )
    counts = (
        {
            status: list(outcomes.values()).count(status)
            for status in ("passed", "failed", "skipped")
        }
        if isinstance(outcomes, dict)
        else {}
    )
    return {
        "command": command,
        "exit_code": proc.returncode,
        "duration_seconds": round(duration, 3),
        "selected": len(selected) if isinstance(selected, list) else None,
        "passed": counts.get("passed"),
        "failed": counts.get("failed"),
        "skipped": counts.get("skipped"),
        "executed": (counts["passed"] + counts["failed"] if counts else None),
        "deselected": len(deselected) if isinstance(deselected, list) else None,
        "collection_errors": data.get("collection_errors"),
        "valid": bool(valid),
        "log": str(log_path),
        "environment_overrides": {
            **(ASCII_LOCALE_ENV if ascii_locale else {}),
            **(extra_env or {}),
        },
        "selected_ids": selected if isinstance(selected, list) else [],
    }


def _stage_static(
    python: str, interpreter: dict[str, Any], out: Path
) -> dict[str, Any]:
    """Run all CI lint, type, spelling, dialect, SymPy, format, and metadata gates."""
    env = _base_child_env(out, ascii_locale=True)
    checks: dict[str, dict[str, Any]] = {}

    ruff = _find_executable("ruff", python=python)
    if ruff is None:
        checks["ruff_format"] = {"valid": False, "reason": "ruff executable not found"}
        checks["ruff_check"] = {"valid": False, "reason": "ruff executable not found"}
    else:
        checks["ruff_format"] = _run_logged(
            [ruff, "format", "--check", *RUFF_DIRS],
            out,
            "static_ruff_format",
            env=env,
        )
        checks["ruff_check"] = _run_logged(
            [ruff, "check", *RUFF_DIRS],
            out,
            "static_ruff_check",
            env=env,
        )

    checks["mypy"] = _run_logged(
        [python, "-m", "mypy", "src/"],
        out,
        "static_mypy",
        env=env,
    )

    codespell = _find_executable("codespell", python=python)
    if codespell is None:
        checks["codespell"] = {
            "valid": False,
            "reason": "codespell executable not found",
        }
    else:
        checks["codespell"] = _run_logged(
            [codespell, *CODESPELL_PATHS],
            out,
            "static_codespell",
            env=env,
        )

    checks["dialect"] = _run_logged(
        [python, str(ROOT / "scripts" / "check_dialect.py")],
        out,
        "static_dialect",
        env=env,
    )
    checks["physics_headers"] = _run_logged(
        [python, str(ROOT / "scripts" / "generate_physics.py"), "--check"],
        out,
        "static_physics_headers",
        env=env,
    )

    clang_fmt = _find_executable(
        "clang-format", "clang-format-22", "clang-format-21", python=python
    )
    native_files = sorted(
        str(p)
        for p in (ROOT / "src" / "deepwave" / "native").rglob("*")
        if p.is_file() and p.suffix in {".c", ".cu", ".cpp", ".h"}
    )
    if clang_fmt is None:
        checks["clang_format"] = {
            "valid": False,
            "reason": "clang-format executable not found",
        }
    else:
        checks["clang_format"] = _run_logged(
            [clang_fmt, "--dry-run", "--Werror", *native_files],
            out,
            "static_clang_format",
            env=env,
        )

    no_comp_ok, no_comp_msg = _check_no_fatbin_compression(ROOT)
    checks["no_fatbin_compression"] = {"valid": no_comp_ok, "detail": no_comp_msg}

    ver_ok, ver_msg = _check_version_consistency(interpreter["deepwave"], ROOT)
    checks["version_consistency"] = {"valid": ver_ok, "detail": ver_msg}

    return {
        "valid": all(item["valid"] for item in checks.values()),
        "checks": checks,
    }


def _stage_tidy(python: str, out: Path) -> dict[str, Any]:
    """Configure a temp CPU build tree and run strict clang-tidy on all C/C++/CUDA."""
    env = _base_child_env(out, ascii_locale=True)
    cmake = _find_executable("cmake", python=python)
    ninja = _find_executable("ninja", python=python)
    clang_tidy = _find_executable(
        "clang-tidy", "clang-tidy-22", "clang-tidy-21", "clang-tidy-20", python=python
    )
    missing = [
        name
        for name, found in (
            ("cmake", cmake),
            ("ninja", ninja),
            ("clang-tidy", clang_tidy),
        )
        if found is None
    ]
    if missing:
        return {
            "valid": False,
            "reason": f"missing required tool(s) for tidy stage: {', '.join(missing)}",
        }
    if cmake is None or clang_tidy is None:
        return {"valid": False, "reason": "missing cmake or clang-tidy"}
    build_dir = out / "build-tidy"
    configure = _run_logged(
        [
            cmake,
            "-S",
            str(ROOT),
            "-B",
            str(build_dir),
            "-G",
            "Ninja",
            "-DDW_SKIP_CUDA=ON",
            "-DCMAKE_BUILD_TYPE=Release",
        ],
        out,
        "tidy_configure",
        env=env,
    )
    if not configure["valid"]:
        return {"valid": False, "configure": configure}
    jobs = str(min(4, os.cpu_count() or 2))
    tidy = _run_logged(
        [
            python,
            str(ROOT / "scripts" / "run_clang_tidy.py"),
            "--build-dir",
            str(build_dir),
            "--clang-tidy",
            clang_tidy,
            "-j",
            jobs,
        ],
        out,
        "tidy_run",
        env=env,
    )
    return {
        "valid": bool(configure["valid"] and tidy["valid"]),
        "configure": configure,
        "tidy": tidy,
    }


def _stage_wheel(
    python: str, wheel: Path, interpreter: dict[str, Any], out: Path
) -> dict[str, Any]:
    """Validate wheel size, twine metadata, and installed-wheel ABI/propagator smoke."""
    env = _base_child_env(out, ascii_locale=True)
    checks: dict[str, dict[str, Any]] = {}

    size_ok, size_msg = _check_wheel_size(wheel)
    checks["wheel_size"] = {"valid": size_ok, "detail": size_msg}

    twine = _find_executable("twine", python=python)
    if twine is None:
        checks["twine_check"] = {
            "valid": False,
            "reason": "twine executable not found",
        }
    else:
        checks["twine_check"] = _run_logged(
            [twine, "check", str(wheel.resolve())],
            out,
            "wheel_twine_check",
            env=env,
        )

    smoke_cwd = out / "wheel_smoke_cwd"
    smoke_cwd.mkdir(parents=True, exist_ok=True)
    smoke_cmd = [python, str(ROOT / "scripts" / "platform_wheel_smoke.py")]
    if interpreter.get("fatbin_sha256") or interpreter.get("cuda_available"):
        smoke_cmd.append("--require-cuda")
    checks["platform_wheel_smoke"] = _run_logged(
        smoke_cmd,
        out,
        "wheel_smoke",
        env=env,
        cwd=smoke_cwd,
    )

    return {
        "valid": all(item["valid"] for item in checks.values()),
        "checks": checks,
    }


def _stage_docs(python: str, out: Path) -> dict[str, Any]:
    """Run docs tests, strict Sphinx (-W) HTML build, and jupytext sync checks."""
    env = _base_child_env(out, ascii_locale=True)
    checks: dict[str, dict[str, Any]] = {}

    docs_tests = _pytest(
        python,
        ("tests/test_docs_build_setup.py", "tests/test_geoazur.py"),
        out,
        "docs_tests",
    )
    checks["docs_tests"] = {
        key: value for key, value in docs_tests.items() if key != "selected_ids"
    }

    html_dir = out / "docs_html"
    checks["sphinx_build"] = _run_logged(
        [
            python,
            "-m",
            "sphinx",
            "-b",
            "html",
            "-W",
            "--keep-going",
            str(ROOT / "docs"),
            str(html_dir),
        ],
        out,
        "docs_sphinx",
        env=env,
    )

    jupytext = _find_executable("jupytext", python=python)
    if jupytext is None:
        checks["jupytext_sync"] = {
            "valid": False,
            "reason": "jupytext executable not found",
        }
    else:
        drifts: list[str] = []
        jupytext_log = out / "docs_jupytext.log"
        log_chunks: list[str] = []
        start = time.monotonic()
        for py_rel in PAIRED_NOTEBOOK_SCRIPTS:
            py_path = ROOT / py_rel
            ipynb_path = py_path.with_suffix(".ipynb")
            proc = _run([jupytext, "--diff", str(py_path), str(ipynb_path)], env=env)
            output = (proc.stdout + proc.stderr).strip()
            if proc.returncode != 0 or output:
                drifts.append(py_rel)
                log_chunks.append(f"=== {py_rel} (rc={proc.returncode}) ===\n{output}")
        jupytext_log.write_text("\n\n".join(log_chunks) + "\n", encoding="utf-8")
        checks["jupytext_sync"] = {
            "valid": not drifts,
            "drifted": drifts,
            "duration_seconds": round(time.monotonic() - start, 3),
            "log": str(jupytext_log),
        }

    return {
        "valid": all(item["valid"] for item in checks.values()),
        "checks": checks,
    }


def _stage_examples(python: str, out: Path) -> dict[str, Any]:
    """Run all CPU smoke examples via ``scripts/run_examples_smoke.py``."""
    env = _base_child_env(out, ascii_locale=True, extra_env={"MPLBACKEND": "Agg"})
    return _run_logged(
        [python, str(ROOT / "scripts" / "run_examples_smoke.py"), "--timeout", "600"],
        out,
        "examples_smoke",
        env=env,
    )


def _stage_sanitize(python: str, out: Path) -> dict[str, Any]:
    """Build an isolated ASan+UBSan native library and run sanitizer & ABI checks."""
    if not sys.platform.startswith("linux"):
        return {
            "valid": False,
            "reason": "GCC ASan+UBSan native sanitizer stage requires Linux",
        }
    cmake = _find_executable("cmake", python=python)
    ninja = _find_executable("ninja", python=python)
    gcc = _find_executable("gcc")
    missing = [
        name
        for name, found in (("cmake", cmake), ("ninja", ninja), ("gcc", gcc))
        if found is None
    ]
    if missing:
        return {
            "valid": False,
            "reason": (
                f"missing required tool(s) for sanitize stage: {', '.join(missing)}"
            ),
        }
    if cmake is None or gcc is None:
        return {"valid": False, "reason": "missing cmake or gcc"}
    asan_lib = _run([gcc, "-print-file-name=libasan.so"]).stdout.strip()
    stdcxx_lib = _run([gcc, "-print-file-name=libstdc++.so.6"]).stdout.strip()
    if not asan_lib or not Path(asan_lib).is_file():
        return {"valid": False, "reason": f"could not locate libasan.so ({asan_lib!r})"}

    build_dir = out / "build-asan"
    base_env = _base_child_env(out, ascii_locale=True)
    configure = _run_logged(
        [
            cmake,
            "-S",
            str(ROOT),
            "-B",
            str(build_dir),
            "-G",
            "Ninja",
            "-DDW_SANITIZE=ON",
            "-DDW_SKIP_CUDA=ON",
        ],
        out,
        "sanitize_configure",
        env=base_env,
    )
    if not configure["valid"]:
        return {"valid": False, "configure": configure}

    jobs = str(min(4, os.cpu_count() or 2))
    build = _run_logged(
        [cmake, "--build", str(build_dir), "-j", jobs],
        out,
        "sanitize_build",
        env=base_env,
    )
    if not build["valid"]:
        return {"valid": False, "configure": configure, "build": build}

    so_path = build_dir / "libdeepwave_C.so"
    if not so_path.is_file():
        return {
            "valid": False,
            "reason": f"sanitized library not found at {so_path}",
            "configure": configure,
            "build": build,
        }

    preload = (
        f"{asan_lib} {stdcxx_lib}"
        if stdcxx_lib and Path(stdcxx_lib).is_file()
        else asan_lib
    )
    san_extra = {
        "LD_PRELOAD": preload,
        "ASAN_OPTIONS": "detect_leaks=0:halt_on_error=1",
        "UBSAN_OPTIONS": "print_stacktrace=1:halt_on_error=1",
        "CUDA_VISIBLE_DEVICES": "",
        "OMP_DYNAMIC": "true",
        "DEEPWAVE_NATIVE_LIBRARY": str(so_path),
    }
    san_env = _base_child_env(out, ascii_locale=True, extra_env=san_extra)
    matrix = _run_logged(
        [
            python,
            str(ROOT / "scripts" / "native_sanitizer_check.py"),
            "--out",
            str(out / "native-sanitizer.json"),
        ],
        out,
        "sanitize_matrix",
        env=san_env,
    )
    abi_tests = _pytest(
        python,
        (
            "tests/test_native_abi.py",
            "tests/test_storage_bf16.py",
            "tests/test_pml_slabs.py",
            "-m",
            "not slow",
        ),
        out,
        "sanitize_abi_tests",
        extra_env=san_extra,
    )
    abi_summary = {
        key: value for key, value in abi_tests.items() if key != "selected_ids"
    }
    return {
        "valid": bool(
            configure["valid"]
            and build["valid"]
            and matrix["valid"]
            and abi_summary["valid"]
        ),
        "configure": configure,
        "build": build,
        "matrix": matrix,
        "abi_tests": abi_summary,
    }


def _check_line_coverage_gate(python: str, out: Path) -> dict[str, Any]:
    """Export accumulated coverage data to JSON and enforce the 92% line gate."""
    env = _base_child_env(out, ascii_locale=True)
    cov_json = out / "coverage.json"
    export = _run_logged(
        [python, "-m", "coverage", "json", "-o", str(cov_json)],
        out,
        "coverage_export",
        env=env,
    )
    if not export["valid"] or not cov_json.is_file():
        return {"valid": False, "export": export}
    gate = _run_logged(
        [python, str(ROOT / "scripts" / "check_line_coverage.py"), str(cov_json)],
        out,
        "coverage_gate",
        env=env,
    )
    return {
        "valid": bool(export["valid"] and gate["valid"]),
        "export": export,
        "gate": gate,
        "report": str(cov_json),
    }


def _self_test(out: Path) -> bool:
    """Verify release-check controls fail closed on errors, warnings, and bad wheels."""
    fake = out / "test_fake_release_child.py"
    fake.write_text(
        "import os\n"
        "import warnings\n\n"
        "def test_bad():\n    assert False\n\n"
        "def test_good():\n    assert True\n\n"
        "def test_warns():\n"
        "    warnings.warn('unexpected', UserWarning, stacklevel=1)\n\n"
        "def test_ascii_locale():\n"
        "    assert os.environ.get('LC_ALL') == 'C'\n"
        "    assert os.environ.get('PYTHONUTF8') == '0'\n",
        encoding="utf-8",
    )
    bad = _pytest(sys.executable, (str(fake), "-k", "test_bad"), out, "fake_bad")
    good = _pytest(sys.executable, (str(fake), "-k", "test_good"), out, "fake_good")
    warns = _pytest(sys.executable, (str(fake), "-k", "test_warns"), out, "fake_warns")
    locale = _pytest(
        sys.executable, (str(fake), "-k", "test_ascii_locale"), out, "fake_locale"
    )
    aggregate = bad["valid"] and good["valid"]
    identity_controls = {}
    for label, package, library in (
        (
            "editable",
            ROOT / "src" / "deepwave" / "__init__.py",
            out / "installed" / "deepwave" / "libdeepwave_C.so",
        ),
        (
            "mixed_package",
            out / "installed" / "deepwave" / "__init__.py",
            out / "other" / "deepwave" / "libdeepwave_C.so",
        ),
    ):
        try:
            _validate_installed_paths(
                {"package": str(package), "library": str(library)}
            )
        except RuntimeError:  # noqa: PERF203 - two self-test probes
            identity_controls[label] = True
        else:
            identity_controls[label] = False
    installed_package = out / "installed" / "deepwave"
    try:
        _validate_installed_paths(
            {
                "package": str(installed_package / "__init__.py"),
                "library": str(installed_package / "libdeepwave_C.so"),
            }
        )
    except RuntimeError:
        identity_controls["same_package"] = False
    else:
        identity_controls["same_package"] = True
    wheel_controls = {}
    wheel = out / "fake.whl"
    fake_info = {
        "python_modules": {
            "__init__.py": hashlib.sha256(b"new").hexdigest(),
            "_engine/runner.py": hashlib.sha256(b"runner").hexdigest(),
        },
        "library": str(installed_package / "libdeepwave_C.so"),
        "library_sha256": hashlib.sha256(b"native").hexdigest(),
    }
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("deepwave/__init__.py", b"old")
        archive.writestr("deepwave/_engine/runner.py", b"runner")
        archive.writestr("deepwave/libdeepwave_C.so", b"native")
    try:
        _wheel_identity(wheel, fake_info)
    except RuntimeError:
        wheel_controls["stale_python"] = True
    else:
        wheel_controls["stale_python"] = False
    fake_info["python_modules"]["__init__.py"] = hashlib.sha256(b"old").hexdigest()
    fake_info["library_sha256"] = hashlib.sha256(b"stale native").hexdigest()
    try:
        _wheel_identity(wheel, fake_info)
    except RuntimeError:
        wheel_controls["stale_native"] = True
    else:
        wheel_controls["stale_native"] = False
    fake_info["library_sha256"] = hashlib.sha256(b"native").hexdigest()
    wheel_controls["matching_payload"] = bool(
        _wheel_identity(wheel, fake_info)["sha256"]
    )
    size_ok, _ = _check_wheel_size(wheel, budget_bytes=1024 * 1024)
    size_over, _ = _check_wheel_size(wheel, budget_bytes=1)
    wheel_controls["size_budget"] = size_ok and not size_over
    result = (
        bad["exit_code"] != 0
        and bad["failed"] == 1
        and not bad["valid"]
        and good["valid"]
        and not warns["valid"]
        and warns["failed"] == 1
        and locale["valid"]
        and not aggregate
        and all(identity_controls.values())
        and all(wheel_controls.values())
    )
    reference_controls = {}
    for label, reference in (
        ("missing", str(out / "missing_reference_python")),
        ("wrong_version", sys.executable),
    ):
        env = {**os.environ, "DEEPWAVE_V0027_PYTHON": reference}
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--stage",
            "plan",
            "--out",
            str(out / f"reference_{label}"),
        ]
        started = time.monotonic()
        probe = _run(command, env=env)
        expected = (
            "cannot run" if label == "missing" else "must import deepwave==0.0.27"
        )
        rejected = (
            probe.returncode == 2
            and "DEEPWAVE_V0027_PYTHON" in probe.stderr
            and expected in probe.stderr
        )
        reference_controls[label] = {
            "command": command,
            "environment_overrides": {"DEEPWAVE_V0027_PYTHON": reference},
            "duration_seconds": round(time.monotonic() - started, 3),
            "exit_code": probe.returncode,
            "stderr": probe.stderr,
            "valid": rejected,
        }
        result = result and rejected
    (out / "self_test.json").write_text(
        json.dumps(
            {
                "bad": bad,
                "good": good,
                "warns": warns,
                "locale": locale,
                "aggregate": aggregate,
                "identity_controls": identity_controls,
                "wheel_controls": wheel_controls,
                "reference_controls": reference_controls,
                "valid": result,
            }
        ),
        encoding="utf-8",
    )
    return result


def main() -> int:
    """Collect a complete plan, then run the selected release stages."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=[*NON_PYTEST_STAGES, *STAGES, "all", "plan", "self-test"],
        default="all",
    )
    parser.add_argument(
        "--python", default=sys.executable, help="interpreter with installed Deepwave"
    )
    parser.add_argument(
        "--wheel", type=Path, help="exact wheel installed into the selected interpreter"
    )
    parser.add_argument(
        "--out", type=Path, help="result directory (default: unique /tmp directory)"
    )
    parser.add_argument(
        "--cuda-device",
        action="append",
        type=int,
        help="GPU index; repeat for each architecture (default: all visible)",
    )
    parser.add_argument(
        "--fast-workers",
        type=int,
        default=3,
        help="bounded pytest workers for the fast stage (default: 3)",
    )
    args = parser.parse_args()
    if args.fast_workers < 1:
        parser.error("--fast-workers must be positive")
    out = args.out or Path(tempfile.mkdtemp(prefix="deepwave-release-check-"))
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if args.stage == "self-test":
        ok = _self_test(out)
        print(f"self-test: {'passed' if ok else 'FAILED'}; {out}")
        return 0 if ok else 1
    # Resolving a venv's python symlink selects the base interpreter and loses
    # that environment's installed package and dependencies.
    python = str(Path(args.python).absolute())
    try:
        reference = _reference_interpreter_info()
        identity = _source_identity()
        interpreter = _interpreter_info(python)
        if args.wheel is None:
            raise RuntimeError("--wheel is required for release qualification")
        wheel_identity = _wheel_identity(args.wheel, interpreter)
    except (OSError, ValueError, RuntimeError) as error:
        print(f"release check setup failed: {error}", file=sys.stderr)
        return 2
    print(
        f"interpreter: {interpreter['python']} "
        f"(Python {interpreter['python_version'].split()[0]}, "
        f"torch {interpreter['torch']})",
        flush=True,
    )
    pytest_names = list(STAGES)
    names = list(ALL_STAGE_ORDER) if args.stage == "all" else [args.stage]
    summary: dict[str, Any] = {
        "source": identity,
        "interpreter": interpreter,
        "wheel": wheel_identity,
        "reference_interpreter": reference,
        "stages": {},
        "coverage": None,
        "line_coverage": None,
        "external_ci_required": [
            "GitHub Actions matrix: Python 3.10 + torch==2.4.0",
            "GitHub Actions matrix: Python 3.13 + torch latest",
            "GitHub Actions cross-platform wheel smoke: "
            "ubuntu-22.04, macos-15, windows-2022",
            "GitHub Actions publish.yml: manylinux/Windows/macOS CUDA wheels",
        ],
    }
    if args.stage in ("all", "plan"):
        universe = _pytest(
            python,
            ("tests",),
            out,
            "collection_all",
            collect_only=True,
        )
        plans = {
            name: _pytest(python, STAGES[name], out, f"plan_{name}", collect_only=True)
            for name in pytest_names
        }
        planned = set().union(*(set(plan["selected_ids"]) for plan in plans.values()))
        missing = sorted(set(universe["selected_ids"]) - planned)
        summary["coverage"] = {
            "collected": universe["selected"],
            "planned": len(planned),
            "missing": missing,
            "valid": universe["valid"]
            and all(plan["valid"] for plan in plans.values())
            and not missing,
        }
    if args.stage == "plan":
        summary["valid"] = bool(summary["coverage"]["valid"])
        (out / "summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
        )
        print(f"plan: {'passed' if summary['valid'] else 'FAILED'}; {out}")
        return 0 if summary["valid"] else 1

    collect_line_cov = args.stage == "all"
    if collect_line_cov:
        (out / ".coverage").unlink(missing_ok=True)

    for name in names:
        if name == "static":
            res = _stage_static(python, interpreter, out)
            summary["stages"][name] = res
            failed_checks = [k for k, v in res["checks"].items() if not v["valid"]]
            print(
                f"static: {'passed' if res['valid'] else 'FAILED'}"
                + (f"; failed={failed_checks}" if failed_checks else ""),
                flush=True,
            )
            continue
        if name == "tidy":
            res = _stage_tidy(python, out)
            summary["stages"][name] = res
            print(f"tidy: {'passed' if res['valid'] else 'FAILED'}", flush=True)
            continue
        if name == "wheel":
            res = _stage_wheel(python, args.wheel, interpreter, out)
            summary["stages"][name] = res
            failed_checks = [k for k, v in res["checks"].items() if not v["valid"]]
            print(
                f"wheel: {'passed' if res['valid'] else 'FAILED'}"
                + (f"; failed={failed_checks}" if failed_checks else ""),
                flush=True,
            )
            continue
        if name == "docs":
            res = _stage_docs(python, out)
            summary["stages"][name] = res
            failed_checks = [k for k, v in res["checks"].items() if not v["valid"]]
            print(
                f"docs: {'passed' if res['valid'] else 'FAILED'}"
                + (f"; failed={failed_checks}" if failed_checks else ""),
                flush=True,
            )
            continue
        if name == "examples":
            res = _stage_examples(python, out)
            summary["stages"][name] = res
            print(
                f"examples: {'passed' if res['valid'] else 'FAILED'} "
                f"({res['duration_seconds']}s)",
                flush=True,
            )
            continue
        if name == "sanitize":
            res = _stage_sanitize(python, out)
            summary["stages"][name] = res
            print(f"sanitize: {'passed' if res['valid'] else 'FAILED'}", flush=True)
            continue
        if name == "gpu" and not interpreter["cuda_available"]:
            summary["stages"][name] = {
                "valid": False,
                "reason": (
                    "CUDA unavailable in selected interpreter; GPU stage not verified"
                ),
            }
            continue
        if name == "gpu":
            indices = args.cuda_device or [
                device["index"] for device in interpreter["cuda_devices"]
            ]
            for index in indices:
                label = f"gpu_{index}"
                gpu_env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(index)}
                identified = _run(
                    [
                        python,
                        "-c",
                        "import torch; print(torch.cuda.get_device_name(0))",
                    ],
                    env=gpu_env,
                )
                if identified.returncode:
                    summary["stages"][label] = {
                        "valid": False,
                        "reason": "CUDA device could not be identified",
                        "stderr": identified.stderr[-500:],
                    }
                    continue
                result = _pytest(
                    python,
                    STAGES["gpu"],
                    out,
                    label,
                    extra_env={"CUDA_VISIBLE_DEVICES": str(index)},
                )
                result["valid"] = result["valid"] and result["passed"] > 0
                result["device_name"] = identified.stdout.strip()
                summary["stages"][label] = {
                    key: value for key, value in result.items() if key != "selected_ids"
                }
                status = "passed" if result["valid"] else "FAILED"
                print(
                    f"{label}: {status}; selected={result['selected']} "
                    f"passed={result['passed']} failed={result['failed']} "
                    f"skipped={result['skipped']}",
                    flush=True,
                )
            distinct_indices = list(dict.fromkeys(indices))
            if len(distinct_indices) >= 2:
                multi_result = _pytest(
                    python,
                    (
                        "tests/test_multi_gpu.py",
                        "-k",
                        "test_native_forward_backward_restore_current_device",
                        "-m",
                        "gpu",
                    ),
                    out,
                    "gpu_multi",
                    extra_env={
                        "CUDA_VISIBLE_DEVICES": (
                            f"{distinct_indices[0]},{distinct_indices[1]}"
                        )
                    },
                )
                multi_result["valid"] = (
                    multi_result["valid"]
                    and multi_result["selected"] == 4
                    and multi_result["passed"] == 4
                    and multi_result["skipped"] == 0
                )
                summary["stages"]["gpu_multi"] = {
                    key: value
                    for key, value in multi_result.items()
                    if key != "selected_ids"
                }
                multi_status = "passed" if multi_result["valid"] else "FAILED"
                print(
                    f"gpu_multi: {multi_status}; "
                    f"selected={multi_result['selected']} "
                    f"passed={multi_result['passed']} "
                    f"failed={multi_result['failed']} "
                    f"skipped={multi_result['skipped']}",
                    flush=True,
                )
            else:
                summary["stages"]["gpu_multi"] = {
                    "valid": False,
                    "reason": (
                        "two visible CUDA devices required for device-scope tests"
                    ),
                    "selected": 4,
                    "passed": 0,
                    "failed": 0,
                    "skipped": 4,
                    "executed": 0,
                }
            continue
        result = _pytest(
            python,
            STAGES[name],
            out,
            name,
            workers=args.fast_workers if name == "fast" else 0,
            cov_append=collect_line_cov and name in ("fast", "compile"),
        )
        summary["stages"][name] = {
            key: value for key, value in result.items() if key != "selected_ids"
        }
        status = "passed" if result["valid"] else "FAILED"
        print(
            f"{name}: {status}; selected={result['selected']} "
            f"passed={result['passed']} failed={result['failed']} "
            f"skipped={result['skipped']}",
            flush=True,
        )

    if collect_line_cov:
        cov_res = _check_line_coverage_gate(python, out)
        summary["line_coverage"] = cov_res
        print(
            f"line_coverage: {'passed' if cov_res['valid'] else 'FAILED'}",
            flush=True,
        )

    valid = (
        all(stage["valid"] for stage in summary["stages"].values())
        and (summary["coverage"] is None or summary["coverage"]["valid"])
        and (summary["line_coverage"] is None or summary["line_coverage"]["valid"])
    )
    summary["valid"] = bool(valid)
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(f"summary: {out / 'summary.json'}")
    if valid:
        print(
            "note: local release_check passed for this host/interpreter only; "
            "cross-platform wheels (Windows/macOS) and PyTorch version matrix "
            "(3.10/2.4.0, 3.13/latest) still require green GitHub Actions CI."
        )
    else:
        print("release_check FAILED; inspect summary and stage logs above.")
    return 0 if valid else 1


if __name__ == "__main__":
    raise SystemExit(main())
