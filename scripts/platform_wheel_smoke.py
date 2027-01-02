"""Installed-wheel identity and native ABI smoke for every propagator family.

Run with the candidate wheel installed in a clean interpreter, from a working
directory that is not a source-tree ``src``. This deliberately fails when an
editable/source Python package loads a different installed native library.
"""

from __future__ import annotations

import argparse
import struct
from pathlib import Path
from typing import Any

EXPECTED_ABI_SYMBOLS: tuple[str, ...] = (
    "dw_abi_version",
    "dw_cpu_features",
    "dw_cuda_available",
    "dw_cuda_init_fatbin",
    "dw_execute",
    "dw_op_apply",
)

EXPECTED_CUDA_MODULES: frozenset[str] = frozenset(
    {
        "boundary_f32",
        "boundary_f64",
        "constitutive_f32",
        "constitutive_f64",
        *(
            f"{family}_{dt}_a{a}"
            for family in ("nodal", "acoustic", "elastic")
            for dt in ("f32", "f64")
            for a in (2, 4, 6, 8)
        ),
    }
)


def inspect_cuda_bundle(bundle_path: Path) -> set[str]:
    """Read and validate the ``DWFB0001`` fatbin bundle TOC without a GPU."""
    data = bundle_path.read_bytes()
    if len(data) < 16 or data[:8] != b"DWFB0001":
        raise AssertionError(f"invalid CUDA fatbin bundle header in {bundle_path}")
    (n_mods, _reserved) = struct.unpack_from("<II", data, 8)
    if len(data) < 16 + n_mods * 48:
        raise AssertionError(f"truncated CUDA fatbin bundle TOC in {bundle_path}")
    modules: set[str] = set()
    for i in range(n_mods):
        raw_name, offset, size = struct.unpack_from("<32sQQ", data, 16 + i * 48)
        name = raw_name.split(b"\x00", 1)[0].decode("ascii")
        if size == 0 or offset + size > len(data):
            raise AssertionError(
                f"invalid module {name!r} entry (offset={offset}, size={size})"
            )
        chunk = data[offset : offset + size]
        if len(chunk) >= 16 and struct.unpack_from("<I", chunk, 0)[0] == 0xBA55ED50:
            _magic, _ver, hdr_sz, dsz = struct.unpack_from("<IHHQ", chunk, 0)
            pos = hdr_sz
            while pos + 48 <= min(len(chunk), hdr_sz + dsz):
                kind, _v2, ehdr, esz = struct.unpack_from("<HHIQ", chunk, pos)
                (flags,) = struct.unpack_from("<Q", chunk, pos + 40)
                if kind == 2 and (flags & 0x2000):
                    raise AssertionError(
                        f"module {name!r} has compressed cubin ELF (forbidden)"
                    )
                if flags & 0x80000000:
                    raise AssertionError(
                        f"module {name!r} uses zstd fatbin compression (forbidden)"
                    )
                pos += ehdr + esz
        modules.add(name)
    return modules


def check_native_abi(
    library: Any,
    bundle_path: Path | None,
    *,
    expected_abi_version: int,
    require_cuda: bool = False,
) -> bool:
    """Require the complete unified C ABI and (when present/required) CUDA bundle."""
    missing_syms = [s for s in EXPECTED_ABI_SYMBOLS if not hasattr(library, s)]
    if missing_syms:
        raise AssertionError(
            "native library is missing required ABI symbols: " + ", ".join(missing_syms)
        )
    got_abi = int(library.dw_abi_version())
    if got_abi != expected_abi_version:
        raise AssertionError(
            f"ABI version mismatch: library reports {got_abi}, "
            f"Python expects {expected_abi_version}"
        )

    has_bundle = bundle_path is not None and bundle_path.is_file()
    if require_cuda and not has_bundle:
        raise AssertionError(f"CUDA bundle required but not found at {bundle_path}")
    if has_bundle and bundle_path is not None:
        modules = inspect_cuda_bundle(bundle_path)
        missing_mods = sorted(EXPECTED_CUDA_MODULES - modules)
        if missing_mods:
            raise AssertionError(
                f"CUDA bundle {bundle_path} is missing modules: "
                + ", ".join(missing_mods)
            )
    return has_bundle


def main() -> None:
    """Check installed identity, then exercise native forward and adjoint ABIs."""
    import torch

    import deepwave
    from deepwave._capabilities import PROPAGATOR_NAMES, _models, _receiver
    from deepwave._engine import native as _native

    dll = _native.dll

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--require-cuda",
        action="store_true",
        help="Require the CUDA fatbin bundle (no GPU needed).",
    )
    args = parser.parse_args()
    package_dir = Path(deepwave.__file__).resolve().parent
    library_path = Path(dll._name).resolve()  # noqa: SLF001 - ctypes library identity
    if not library_path.is_file() or library_path.parent != package_dir:
        raise AssertionError(
            f"Python package {package_dir} loaded native library {library_path}"
        )
    required_notices = []
    if (package_dir / "libiomp5md.dll").is_file():
        required_notices.append("INTEL_OPENMP_LICENSE.txt")
    if any((package_dir.parent / "deepwave.libs").glob("libgomp*")):
        required_notices.extend(("GNU_GPL_3.txt", "GCC_RUNTIME_EXCEPTION.txt"))

    bundle_path = package_dir / "deepwave_cuda.dwfb"
    has_cuda = check_native_abi(
        dll,
        bundle_path,
        expected_abi_version=_native.DW_ABI_VERSION,
        require_cuda=args.require_cuda,
    )
    for filename in required_notices:
        notice = package_dir / "licenses" / filename
        if not notice.is_file() or notice.stat().st_size < 100:
            raise AssertionError(
                f"bundled runtime is missing its redistribution notice: {filename}"
            )
    for name in PROPAGATOR_NAMES:
        for ndim in deepwave.spec(name).ndims:
            primary = _models(name, ndim)[0].clone().requires_grad_(True)
            trace = _receiver(name, ndim, "compiled", primary)
            if not trace.numel() or not bool(torch.isfinite(trace).all()):
                raise AssertionError(f"{name}/{ndim}D returned empty/nonfinite data")
            if not bool(torch.count_nonzero(trace)):
                raise AssertionError(f"{name}/{ndim}D produced zero receiver data")
            (gradient,) = torch.autograd.grad(trace.square().sum(), primary)
            if not bool(torch.isfinite(gradient).all()) or not bool(
                torch.count_nonzero(gradient)
            ):
                raise AssertionError(f"{name}/{ndim}D produced invalid model gradient")
            print(f"{name}/{ndim}D native forward+adjoint OK")
    print(
        f"installed package={package_dir}; native library={library_path}; "
        f"cuda_bundle={has_cuda}"
    )


if __name__ == "__main__":
    main()
