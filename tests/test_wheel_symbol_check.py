"""Wheel qualification rejects incomplete native libraries or CUDA bundles."""

from __future__ import annotations

import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from scripts.platform_wheel_smoke import (  # noqa: E402
    EXPECTED_ABI_SYMBOLS,
    EXPECTED_CUDA_MODULES,
    check_native_abi,
)


def _mock_lib(abi: int = 2, *, omit: str | None = None) -> SimpleNamespace:
    attrs = {
        sym: (lambda: abi) if sym == "dw_abi_version" else object()
        for sym in EXPECTED_ABI_SYMBOLS
    }
    if omit is not None:
        attrs.pop(omit, None)
    return SimpleNamespace(**attrs)


def _write_bundle(path: Path, modules: set[str]) -> Path:
    entries = sorted(modules)
    header_size = 16 + len(entries) * 48
    offset = (header_size + 7) & ~7
    toc = bytearray()
    payload = bytearray()
    for name in entries:
        data = b"FATBIN" + name.encode("ascii")
        pad = (8 - (len(payload) % 8)) % 8
        payload.extend(b"\x00" * pad)
        toc.extend(name.encode("ascii").ljust(32, b"\x00"))
        toc.extend(struct.pack("<QQ", offset + len(payload), len(data)))
        payload.extend(data)
    buf = bytearray(b"DWFB0001")
    buf.extend(struct.pack("<II", len(entries), 0))
    buf.extend(toc)
    buf.extend(b"\x00" * (offset - len(buf)))
    buf.extend(payload)
    path.write_bytes(bytes(buf))
    return path


def test_cpu_only_library_is_valid_when_cuda_is_optional(tmp_path: Path) -> None:
    """A CPU-only build without a CUDA bundle passes when CUDA is optional."""
    assert not check_native_abi(
        _mock_lib(abi=2),
        tmp_path / "missing.dwfb",
        expected_abi_version=2,
        require_cuda=False,
    )


def test_cuda_release_cannot_silently_be_cpu_only(tmp_path: Path) -> None:
    """Requiring CUDA fails when the fatbin bundle is absent."""
    with pytest.raises(AssertionError, match="CUDA bundle required"):
        check_native_abi(
            _mock_lib(abi=2),
            tmp_path / "missing.dwfb",
            expected_abi_version=2,
            require_cuda=True,
        )


def test_complete_cuda_bundle_passes_without_gpu(tmp_path: Path) -> None:
    """A complete DWFB0001 bundle passes validation without any GPU."""
    bundle = _write_bundle(tmp_path / "deepwave_cuda.dwfb", set(EXPECTED_CUDA_MODULES))
    assert check_native_abi(
        _mock_lib(abi=2),
        bundle,
        expected_abi_version=2,
        require_cuda=True,
    )


@pytest.mark.parametrize("missing_sym", EXPECTED_ABI_SYMBOLS)
def test_missing_abi_symbol_fails(tmp_path: Path, missing_sym: str) -> None:
    """Any missing unified ABI entry point fails qualification."""
    with pytest.raises(AssertionError, match=missing_sym):
        check_native_abi(
            _mock_lib(abi=2, omit=missing_sym),
            None,
            expected_abi_version=2,
        )


def test_abi_version_mismatch_fails() -> None:
    """A stale library reporting a different ABI version fails qualification."""
    with pytest.raises(AssertionError, match="ABI version mismatch"):
        check_native_abi(_mock_lib(abi=99), None, expected_abi_version=2)


def test_incomplete_cuda_bundle_fails(tmp_path: Path) -> None:
    """A CUDA bundle missing any expected module fails even when CUDA is optional."""
    incomplete = set(EXPECTED_CUDA_MODULES) - {"elastic_f32_a8"}
    bundle = _write_bundle(tmp_path / "deepwave_cuda.dwfb", incomplete)
    with pytest.raises(AssertionError, match="elastic_f32_a8"):
        check_native_abi(
            _mock_lib(abi=2),
            bundle,
            expected_abi_version=2,
            require_cuda=False,
        )
