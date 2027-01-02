"""Unit tests for :mod:`deepwave.diagnostics`."""

from __future__ import annotations

import dataclasses
import platform

import pytest
import torch

import deepwave
from deepwave import diagnostics


def test_report_fields_and_metadata() -> None:
    """``diagnostics.report()`` populates every field with live runtime facts."""
    rep = diagnostics.report()
    assert isinstance(rep, diagnostics.Report)
    assert diagnostics.Report.__module__ == "deepwave.diagnostics"
    assert rep.deepwave_version == deepwave.__version__
    assert rep.torch_version == torch.__version__
    assert rep.python_version == platform.python_version()
    assert rep.machine == platform.machine()
    assert rep.cuda_available is torch.cuda.is_available()
    assert isinstance(rep.simd_features, dict)
    assert set(rep.simd_features) >= {"sse2", "avx", "avx2", "avx512f"}
    assert isinstance(rep.cuda_devices, tuple)
    assert isinstance(rep.native_cuda_available, bool)
    with pytest.raises(dataclasses.FrozenInstanceError):
        rep.machine = "other"  # type: ignore[misc]


def test_report_str_covers_all_formatting_branches() -> None:
    """``str(Report(...))`` formats portable/fixed/missing ISA, SIMD, and CUDA."""
    rep_portable_no_cuda = diagnostics.Report(
        deepwave_version="0.2.0",
        torch_version="2.6.0",
        python_version="3.12.0",
        machine="x86_64",
        required_baseline="",
        simd_features={"sse2": True, "avx": True, "avx2": False, "avx512f": None},
        cuda_available=False,
        cuda_devices=(),
        native_cuda_available=False,
    )
    text = str(rep_portable_no_cuda)
    assert "Deepwave 0.2.0" in text
    assert "PyTorch  2.6.0" in text
    assert "Python   3.12.0" in text
    assert "Machine  x86_64" in text
    assert "portable (no fixed ISA requirement)" in text
    assert "sse2=yes, avx=yes, avx2=no, avx512f=n/a" in text
    assert "CUDA: not available" in text

    rep_fixed_native_missing = dataclasses.replace(
        rep_portable_no_cuda,
        required_baseline="avx2",
        cuda_available=True,
        cuda_devices=("RTX A4000",),
        native_cuda_available=False,
    )
    text_fixed = str(rep_fixed_native_missing)
    assert "Backend instruction-set baseline: avx2" in text_fixed
    assert "CUDA: RTX A4000 (Deepwave native CUDA unavailable)" in text_fixed

    rep_unreported_empty_devices = dataclasses.replace(
        rep_portable_no_cuda,
        required_baseline=None,
        cuda_available=True,
        cuda_devices=(),
        native_cuda_available=True,
    )
    text_unrep = str(rep_unreported_empty_devices)
    assert "Backend instruction-set baseline: not reported" in text_unrep
    assert "CUDA: none visible" in text_unrep
    assert "unavailable" not in text_unrep

    rep_cuda_ok = dataclasses.replace(
        rep_fixed_native_missing,
        cuda_devices=("GPU 0", "GPU 1"),
        native_cuda_available=True,
    )
    text_ok = str(rep_cuda_ok)
    assert "CUDA: GPU 0, GPU 1" in text_ok
    assert "unavailable" not in text_ok


def test_report_monkeypatched_cuda_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``report()`` handles CPU-only environments without querying device names."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(diagnostics, "_native_cuda_available", lambda: False)
    rep = diagnostics.report()
    assert rep.cuda_available is False
    assert rep.cuda_devices == ()
    assert rep.native_cuda_available is False
    assert "CUDA: not available" in str(rep)
