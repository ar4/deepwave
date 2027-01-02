"""Tests for native CPU feature probing."""

from __future__ import annotations

import platform
import sys

import pytest

from deepwave._engine import native


def test_cpu_features_returns_expected_keys() -> None:
    """cpu_features() reports the known feature names plus metadata keys."""
    feats = native.cpu_features()
    for name in native._CPU_FEATURE_NAMES:
        assert name in feats
        assert feats[name] in (True, False, None)
    assert "required_baseline" in feats
    assert feats["required_baseline"] is None or isinstance(
        feats["required_baseline"], str
    )
    assert "machine" in feats


@pytest.mark.skipif(sys.platform != "win32", reason="MSVC CPU probe is Windows-only")
def test_windows_x86_cpu_probe_reports_avx2_support() -> None:
    """The wheel can decide whether AVX2 kernels are safe before calling them."""
    if platform.machine().lower() not in ("amd64", "x86_64", "x86"):
        pytest.skip("x86 CPU probe is not applicable on this machine")
    assert native._cpu_supports("avx2") in (0, 1)


def test_cpu_supports_and_openmp_flag() -> None:
    """_cpu_supports queries dw_cpu_features() cleanly and USE_OPENMP is a bool."""
    val = native._cpu_supports("avx2")
    assert val in (0, 1, None)
    assert native._required_baseline() is None or isinstance(
        native._required_baseline(), str
    )
    assert isinstance(native.USE_OPENMP, bool)
