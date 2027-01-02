"""Tests for the shared test-only helper functions in tests/helpers.py."""

import pytest
import torch
from helpers import (
    _second_deriv,
    assert_strict_parity,
    direct_2d_approx,
    scattered,
)


def test_assert_strict_parity_rejects_vacuous_and_mismatched_tensors() -> None:
    """assert_strict_parity catches tiny-scale mismatches and zero references."""
    a = torch.tensor([1e-25, 2e-25], dtype=torch.float64)
    b = torch.tensor([0.0, 0.0], dtype=torch.float64)
    with pytest.raises(AssertionError):
        assert_strict_parity(b, a, rtol=1e-10, require_nonzero=True)
    with pytest.raises(AssertionError):
        assert_strict_parity(b, b, rtol=1e-10, require_nonzero=True)
    assert_strict_parity(a, a * (1.0 + 1e-12), rtol=1e-10, require_nonzero=True)


def test_direct_2d_approx_output_shape() -> None:
    """Test the output shape of direct_2d_approx."""
    x = torch.tensor([0, 0])
    x_s = torch.tensor([1, 1])
    dx = torch.tensor([1.0, 1.0])
    dt = 0.001
    c = 1500
    f = torch.randn(100)
    result = direct_2d_approx(x, x_s, dx, dt, c, f)
    assert result.shape == (100,)


def test_scattered_output_shape() -> None:
    """Test the output shape of scattered."""
    x = torch.tensor([0, 0])
    x_s = torch.tensor([1, 1])
    x_p = torch.tensor([0, 0])
    dx = torch.tensor([1.0, 1.0])
    dt = 0.001
    c = 1500
    dc = 100
    f = torch.randn(100)
    result = scattered(x, x_s, x_p, dx, dt, c, dc, f, 2)
    assert result.shape == (100,)


def test_second_deriv_output_shape() -> None:
    """Test the output shape of _second_deriv."""
    arr = torch.randn(100)
    dt = 0.001
    result = _second_deriv(arr, dt)
    assert result.shape == (100,)


def test_second_deriv_values() -> None:
    """Test the values computed by _second_deriv."""
    arr = torch.tensor([0.0, 1.0, 4.0, 9.0, 16.0])  # y = x^2
    dt = 1.0
    result = _second_deriv(arr, dt)
    assert torch.allclose(result[1:-1], torch.tensor([2.0, 2.0, 2.0]))
    assert torch.allclose(result[0], result[1])
    assert torch.allclose(result[-1], result[-2])
