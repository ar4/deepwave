#!/usr/bin/env python3
"""Run strict clang-tidy across ALL C, C++, and CUDA translation units.

Unlike ``clang-tidy -p build <file>`` (which only checks the first matching
``compile_commands.json`` entry and skips ``DW_ACC={4,6,8}`` plus every
``.cu`` file), this runner checks:

1. Every single entry in ``compile_commands.json`` (all 21 C/C++ TUs,
   covering ``dw_nodal.cpp``/``dw_acoustic.cpp``/``dw_elastic.cpp`` across
   all four accuracies ``DW_ACC={2,4,6,8}``).
2. All 28 CUDA ``sm_80`` device TUs (``dw_boundary.cu`` & ``dw_constitutive.cu``
   for ``DW_DTYPE={0,1}``, plus ``dw_nodal.cu``, ``dw_acoustic.cu``, and
   ``dw_elastic.cu`` for ``DW_DTYPE={0,1}`` x ``DW_ACC={2,4,6,8}``).
3. All 5 CUDA ``sm_50`` device TUs (``DW_DTYPE=1``, ``DW_ACC=4``) so the
   ``compute_50`` ``atomicCAS`` fallback path in ``dw_cuda_common.h`` is
   strictly verified too.
4. A ``--cuda-host-only`` pass with ``-Wundef`` so host-side CUDA guards
   (such as ``#if defined(__CUDA_ARCH__)``) are checked as well.

By default, CUDA TUs use portable ``-nocudainc -nocudalib`` with
``scripts/cuda_tidy_stub.h`` so CI runners without a multi-GB CUDA Toolkit
still run full strict ``clang-tidy`` on every ``.cu`` file. Pass
``--cuda-path /usr/lib/cuda`` locally to run against the real CUDA SDK headers.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NATIVE_DIR = ROOT / "src" / "deepwave" / "native"
CUDA_STUB = ROOT / "scripts" / "cuda_tidy_stub.h"

# Bound Clang Static Analyzer path exploration on deeply nested GPU stencil
# loops so clang-analyzer-* completes across all 34 CUDA TUs in ~1 minute
# instead of hanging >12 minutes per TU on shift-register loop unrolling.
_CUDA_CSA_BOUNDS = (
    "-Xclang",
    "-analyzer-max-loop",
    "-Xclang",
    "2",
    "-Xclang",
    "-analyzer-config",
    "-Xclang",
    "max-nodes=20000",
    "-Xclang",
    "-analyzer-config",
    "-Xclang",
    "ipa=none",
)

_CUDA_WARN_FLAGS = (
    "-Wall",
    "-Wextra",
    "-Wshadow",
    "-Wundef",
    "-Wimplicit-fallthrough",
    "-Wnull-dereference",
    "-Wdouble-promotion",
    "-Wfloat-conversion",
    "-Wsign-conversion",
    "-Wcast-qual",
    "-Wredundant-decls",
)


@dataclass(frozen=True)
class TidyTask:
    """One clang-tidy invocation against a single translation-unit configuration."""

    label: str
    source: Path
    args: tuple[str, ...]


def _find_clang_tidy(explicit: str | None) -> str:
    if explicit:
        return explicit
    for candidate in ("clang-tidy", "clang-tidy-22", "clang-tidy-21", "clang-tidy-20"):
        found = shutil.which(candidate)
        if found:
            return found
    raise FileNotFoundError(
        "clang-tidy executable not found in PATH; pass --clang-tidy <path>."
    )


def _gcc_include_dir() -> str | None:
    gcc = shutil.which("gcc")
    if gcc is None:
        return None
    proc = subprocess.run(  # noqa: S603 - explicit argv
        [gcc, "-print-file-name=include"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    inc = proc.stdout.strip()
    return inc if proc.returncode == 0 and inc and Path(inc).is_dir() else None


def _filter_compile_args(raw_args: list[str], source: Path) -> list[str]:
    """Extract compiler flags suitable for clang-tidy from a compile_commands entry."""
    if not raw_args:
        return []
    # Strip compiler executable (and optional ccache launcher prefix).
    idx = 1
    if Path(raw_args[0]).name == "ccache" and len(raw_args) > 1:
        idx = 2
    out: list[str] = []
    skip_next = False
    src_resolved = source.resolve()
    for tok in raw_args[idx:]:
        if skip_next:
            skip_next = False
            continue
        if tok in ("-o", "-MF", "-MT", "-MQ"):
            skip_next = True
            continue
        if tok in ("-c", "-MD", "-MMD"):
            continue
        if tok.startswith(("-o", "-MF", "-MT", "-MQ")):
            continue
        # Drop GCC-only flags that Clang does not recognise.
        if tok in ("-fno-trapping-math",):
            continue
        try:
            if Path(tok).resolve() == src_resolved:
                continue
        except OSError:
            pass
        out.append(tok)
    return out


def _build_cpp_tasks(build_dir: Path, gcc_inc: str | None) -> list[TidyTask]:
    compdb = build_dir / "compile_commands.json"
    if not compdb.is_file():
        raise FileNotFoundError(
            f"{compdb} not found; configure CMake with -DDW_SKIP_CUDA=ON first."
        )
    entries = json.loads(compdb.read_text(encoding="utf-8"))
    tasks: list[TidyTask] = []
    for entry in entries:
        src = Path(entry["file"])
        if not src.is_absolute():
            src = (Path(entry["directory"]) / src).resolve()
        if NATIVE_DIR.resolve() not in src.parents:
            continue
        if "arguments" in entry:
            raw_args = list(entry["arguments"])
        else:
            raw_args = shlex.split(entry["command"])
        flags = _filter_compile_args(raw_args, src)
        if gcc_inc:
            flags.extend(["-idirafter", gcc_inc])
        acc_tag = next((f[2:] for f in flags if f.startswith("-DDW_ACC=")), "")
        label = f"{src.name}" + (f" [{acc_tag}]" if acc_tag else "")
        tasks.append(TidyTask(label=label, source=src, args=tuple(flags)))
    return tasks


def _build_cuda_tasks(
    *,
    cuda_path: str | None,
    gcc_inc: str | None,
    ast_only: bool,
) -> list[TidyTask]:
    base_cuda: list[str] = ["-x", "cuda", "-std=c++17", f"-I{NATIVE_DIR}", "-O3"]
    base_cuda.extend(_CUDA_WARN_FLAGS)
    if cuda_path:
        base_cuda.append(f"--cuda-path={cuda_path}")
    else:
        if not CUDA_STUB.is_file():
            raise FileNotFoundError(f"Missing CUDA tidy stub header: {CUDA_STUB}")
        base_cuda.extend(["-nocudainc", "-nocudalib", "-include", str(CUDA_STUB)])
    if gcc_inc:
        base_cuda.extend(["-idirafter", gcc_inc])
    if not ast_only:
        base_cuda.extend(_CUDA_CSA_BOUNDS)

    tasks: list[TidyTask] = []
    # 1. All 28 sm_80 device TUs (all dtypes x all accuracies).
    for name in ("dw_boundary.cu", "dw_constitutive.cu"):
        src = NATIVE_DIR / name
        for dtype in (0, 1):
            flags = [
                *base_cuda,
                "--cuda-device-only",
                "--cuda-gpu-arch=sm_80",
                f"-DDW_DTYPE={dtype}",
            ]
            tasks.append(
                TidyTask(
                    label=f"{name} [sm_80,DW_DTYPE={dtype}]",
                    source=src,
                    args=tuple(flags),
                )
            )
    for name in ("dw_nodal.cu", "dw_acoustic.cu", "dw_elastic.cu"):
        src = NATIVE_DIR / name
        for dtype in (0, 1):
            for acc in (2, 4, 6, 8):
                flags = [
                    *base_cuda,
                    "--cuda-device-only",
                    "--cuda-gpu-arch=sm_80",
                    f"-DDW_DTYPE={dtype}",
                    f"-DDW_ACC={acc}",
                ]
                tasks.append(
                    TidyTask(
                        label=f"{name} [sm_80,DW_DTYPE={dtype},DW_ACC={acc}]",
                        source=src,
                        args=tuple(flags),
                    )
                )

    # 2. All 5 sm_50 device TUs (verifies compute_50 double atomicCAS fallback).
    for name, extra in (
        ("dw_boundary.cu", ()),
        ("dw_constitutive.cu", ()),
        ("dw_nodal.cu", ("-DDW_ACC=4",)),
        ("dw_acoustic.cu", ("-DDW_ACC=4",)),
        ("dw_elastic.cu", ("-DDW_ACC=4",)),
    ):
        src = NATIVE_DIR / name
        flags = [
            *base_cuda,
            "--cuda-device-only",
            "--cuda-gpu-arch=sm_50",
            "-DDW_DTYPE=1",
            *extra,
        ]
        tasks.append(
            TidyTask(
                label=f"{name} [sm_50,DW_DTYPE=1]",
                source=src,
                args=tuple(flags),
            )
        )

    # 3. Host-only CUDA pass (verifies host-side __CUDA_ARCH__ preprocessor guards).
    flags_host = [
        *base_cuda,
        "--cuda-host-only",
        "--cuda-gpu-arch=sm_80",
        "-DDW_DTYPE=1",
    ]
    tasks.append(
        TidyTask(
            label="dw_boundary.cu [cuda-host-only,DW_DTYPE=1]",
            source=NATIVE_DIR / "dw_boundary.cu",
            args=tuple(flags_host),
        )
    )
    return tasks


def _run_one(
    clang_tidy: str, task: TidyTask, *, ast_only: bool
) -> tuple[TidyTask, int, float, str]:
    cmd = [clang_tidy, "--config-file", str(ROOT / ".clang-tidy")]
    if ast_only:
        cmd.append("--checks=-clang-analyzer-*")
    cmd.extend([str(task.source), "--", *task.args])
    t0 = time.monotonic()
    proc = subprocess.run(  # noqa: S603 - explicit argv
        cmd,
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    elapsed = time.monotonic() - t0
    output = (proc.stdout + "\n" + proc.stderr).strip()
    return task, proc.returncode, elapsed, output


def main() -> int:
    """Run strict clang-tidy across selected C, C++, and CUDA TUs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--build-dir",
        type=Path,
        default=ROOT / "build",
        help="CMake build directory containing compile_commands.json (default: build)",
    )
    parser.add_argument(
        "--clang-tidy",
        default=None,
        help="Path to clang-tidy executable (auto-detected if omitted)",
    )
    parser.add_argument(
        "--cuda-path",
        default=None,
        help=(
            "Optional CUDA Toolkit path (e.g. /usr/lib/cuda). When omitted, "
            "portable scripts/cuda_tidy_stub.h is used."
        ),
    )
    parser.add_argument(
        "--jobs",
        "-j",
        type=int,
        default=max(1, min(os.cpu_count() or 2, 8)),
        help="Parallel worker count (default: min(nproc, 8))",
    )
    parser.add_argument(
        "--skip-cpp",
        action="store_true",
        help="Skip C/C++ compile_commands.json TUs (run CUDA TUs only)",
    )
    parser.add_argument(
        "--skip-cuda",
        action="store_true",
        help="Skip CUDA .cu TUs (run C/C++ TUs only)",
    )
    parser.add_argument(
        "--ast-only",
        action="store_true",
        help="Disable clang-analyzer-* for rapid local iteration",
    )
    args = parser.parse_args()

    clang_tidy = _find_clang_tidy(args.clang_tidy)
    gcc_inc = _gcc_include_dir()

    tasks: list[TidyTask] = []
    if not args.skip_cpp:
        tasks.extend(_build_cpp_tasks(args.build_dir, gcc_inc))
    if not args.skip_cuda:
        tasks.extend(
            _build_cuda_tasks(
                cuda_path=args.cuda_path, gcc_inc=gcc_inc, ast_only=args.ast_only
            )
        )
    if not tasks:
        print("No translation units selected.", file=sys.stderr)
        return 2

    mode = f"cuda-path={args.cuda_path}" if args.cuda_path else "portable-cuda-stub"
    print(
        f"Running {Path(clang_tidy).name} on {len(tasks)} TUs "
        f"(jobs={args.jobs}, {mode}, ast_only={args.ast_only})...",
        flush=True,
    )
    t_start = time.monotonic()
    failures: list[tuple[TidyTask, int, str]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futs = [
            pool.submit(_run_one, clang_tidy, task, ast_only=args.ast_only)
            for task in tasks
        ]
        for fut in concurrent.futures.as_completed(futs):
            task, rc, elapsed, out = fut.result()
            status = "OK" if rc == 0 else f"FAIL({rc})"
            print(f"  [{status}] {task.label} ({elapsed:.1f}s)", flush=True)
            if rc != 0:
                failures.append((task, rc, out))

    total = time.monotonic() - t_start
    if failures:
        print(
            f"\nclang-tidy FAILED on {len(failures)}/{len(tasks)} TUs in {total:.1f}s:",
            file=sys.stderr,
        )
        for task, rc, out in sorted(failures, key=lambda x: x[0].label):
            print(f"\n=== {task.label} (exit {rc}) ===", file=sys.stderr)
            print(out, file=sys.stderr)
        return 1
    print(f"All {len(tasks)} C/C++/CUDA TUs passed strict clang-tidy in {total:.1f}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
