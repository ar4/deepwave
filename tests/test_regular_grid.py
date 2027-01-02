"""Physical checks of regular-grid PML profiles."""

import math

import pytest
import torch

from deepwave._engine import discretise as _common
from deepwave._physics import pml as _pml
from deepwave._physics import stencils as _stencils


def _profiles(width: list[int], spacing: list[float]) -> list[torch.Tensor]:
    return _pml.set_regular_pml_profiles(
        width,
        4,
        [0, 0, 0, 0],
        0.001,
        spacing,
        1800.0,
        torch.float64,
        torch.device("cpu"),
        20.0,
        (61, 67),
    )


def test_faces_use_their_own_physical_width() -> None:
    """Each face's outer damping has the independent polynomial integral."""
    width = [8, 4, 6, 3]
    spacing = [5.0, 12.0]
    ay, by, dby, ax, bx, dbx = _profiles(width, spacing)
    assert [t.shape for t in (ay, by, dby, ax, bx, dbx)] == [
        (1, 61, 1),
        (1, 61, 1),
        (1, 61, 1),
        (1, 1, 67),
        (1, 1, 67),
        (1, 1, 67),
    ]
    for profile, face_width, dx, i in (
        (ay, 8, 5.0, 0),
        (ay, 4, 5.0, -1),
        (ax, 6, 12.0, 0),
        (ax, 3, 12.0, -1),
    ):
        value = profile.flatten()[i].item()
        sigma0 = -3 * 1800.0 * math.log(0.001) / (2 * face_width * dx)
        assert value == pytest.approx(math.exp(-sigma0 * 0.001), rel=1e-12)
        # A round trip through the continuous polynomial damping layer has
        # attenuation exp(-2/v * integral(sigma dx)) = target R.
        integral = sigma0 * face_width * dx / 3
        assert math.exp(-2 * integral / 1800.0) == pytest.approx(0.001)
    assert abs(by.flatten()[0].item()) > 0
    assert abs(bx.flatten()[0].item()) > 0
    assert bool((dby != 0).any())
    assert bool((dbx != 0).any())


def test_opposite_and_orthogonal_faces_are_independent() -> None:
    """Changing one face cannot renormalise the other three."""
    base = _profiles([8, 4, 6, 3], [5.0, 12.0])
    changed = _profiles([8, 13, 6, 3], [5.0, 12.0])
    for i in (0, 1, 2):
        assert torch.equal(base[i].flatten()[:9], changed[i].flatten()[:9])
    for i in (3, 4, 5):
        assert torch.equal(base[i], changed[i])
    assert not torch.equal(base[0], changed[0])


def test_zero_widths_and_raw_profiles_agree_with_ab() -> None:
    """Absent faces produce zero memory; raw sigma/alpha give the same a/b."""
    assert all(bool((p == 0).all()) for p in _profiles([0, 0, 0, 0], [5.0, 12.0]))
    a, b = _common.setup_pml(
        [8, 0],
        [8.0, 60.0],
        5.0,
        0.001,
        61,
        1800.0,
        torch.float64,
        torch.device("cpu"),
        20.0,
    )
    sigma, alpha = _common.setup_pml_sigma_alpha(
        [8, 0],
        [8.0, 60.0],
        5.0,
        61,
        1800.0,
        torch.float64,
        torch.device("cpu"),
        20.0,
    )
    active = sigma > 0
    expected_a = torch.where(active, torch.exp(-(sigma + alpha) * 0.001), 0)
    expected_b = torch.where(
        active, sigma / (sigma + alpha) * torch.expm1(-(sigma + alpha) * 0.001), 0
    )
    torch.testing.assert_close(a, expected_a, rtol=8 * torch.finfo(a.dtype).eps, atol=0)
    torch.testing.assert_close(b, expected_b, rtol=8 * torch.finfo(b.dtype).eps, atol=0)
    assert bool(active.any())
    assert bool((~active).any())


@pytest.mark.parametrize("accuracy", [2, 4, 6, 8])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("dim", [0, 1, 2])
def test_second_derivative_preserves_constants(accuracy, dtype, dim) -> None:
    """A constant has zero curvature, including near the floating-point limits."""
    for value in (0.0, 1.0, -1.0, 0.1, torch.finfo(dtype).tiny, torch.finfo(dtype).max):
        field = torch.full((9, 9, 9), value, dtype=dtype)
        derivative = _stencils.reg_diff2(field, dim, accuracy, 0.04, 3)
        assert derivative[4, 4, 4].item() == 0.0


@pytest.mark.parametrize("accuracy", [2, 4, 6, 8])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("dim", [0, 1, 2])
def test_second_derivative_of_quadratic(accuracy, dtype, dim) -> None:
    """Every supported stencil differentiates a quadratic to its exact curvature."""
    coords = torch.arange(-4, 5, dtype=dtype)
    zz, yy, xx = torch.meshgrid(coords, coords, coords, indexing="ij")
    field = zz.square() + yy.square() + xx.square()
    derivative = _stencils.reg_diff2(field, dim, accuracy, 0.04, 3)
    torch.testing.assert_close(
        derivative[4, 4, 4],
        torch.tensor(0.08, dtype=dtype),
        rtol=8 * torch.finfo(dtype).eps,
        atol=0,
    )


@pytest.mark.parametrize("accuracy", [2, 4, 6, 8])
@pytest.mark.parametrize(
    ("axis_name", "axis_idx"),
    [("x", -1), ("y", -2), ("z", -3)],
)
def test_directional_regular_grid_shims_polynomial_exactness_and_autograd(
    accuracy: int, axis_name: str, axis_idx: int
) -> None:
    """``regular_grid.diff{x,y,z}{1,2}`` differentiate polynomials & support grad."""
    import deepwave
    import deepwave.regular_grid as rg

    with pytest.warns(deepwave.DeepwaveFutureWarning):
        d1_fn = getattr(rg, f"diff{axis_name}1")
    with pytest.warns(deepwave.DeepwaveFutureWarning):
        d2_fn = getattr(rg, f"diff{axis_name}2")

    # Need size >= 2*(accuracy//2) + 3 so interior nodes away from zero-padded
    # boundary collars are exact for polynomials up to degree ``accuracy``.
    n = 2 * (accuracy // 2) + 5
    h = 0.5
    coords = (torch.arange(n, dtype=torch.float64) - n // 2) * h
    zz, yy, xx = torch.meshgrid(coords, coords, coords, indexing="ij")
    c = (zz, yy, xx)[axis_idx + 3]

    # Degree-``accuracy`` polynomial: exact 1st and 2nd derivatives at interior.
    p = accuracy
    field = (c**p + 0.3 * c**2 - 0.7 * c + 1.2).unsqueeze(0).requires_grad_(True)
    expected_d1 = (p * c ** (p - 1) + 0.6 * c - 0.7).unsqueeze(0)
    expected_d2 = (p * (p - 1) * c ** (p - 2) + 0.6).unsqueeze(0)

    out1 = d1_fn(field, accuracy, 1.0 / h)
    out2 = d2_fn(field, accuracy, 1.0 / (h * h))
    r = accuracy // 2
    sl = [slice(None)] * 4
    sl[axis_idx] = slice(r, n - r)
    idx = tuple(sl)
    torch.testing.assert_close(out1[idx], expected_d1[idx], rtol=1e-11, atol=1e-11)
    torch.testing.assert_close(out2[idx], expected_d2[idx], rtol=1e-10, atol=1e-10)

    # Autograd backward: verify linear operator adjoint matches finite-vector dot test.
    torch.manual_seed(10 + accuracy)
    w1 = torch.randn_like(out1)
    w2 = torch.randn_like(out2)
    (g_field,) = torch.autograd.grad((out1 * w1 + out2 * w2).sum(), (field,))
    assert torch.isfinite(g_field).all()
    assert g_field.abs().max().item() > 0.0
    probe = torch.randn_like(field)
    lhs = (d1_fn(probe, accuracy, 1.0 / h) * w1).sum() + (
        d2_fn(probe, accuracy, 1.0 / (h * h)) * w2
    ).sum()
    rhs = (probe * g_field).sum()
    torch.testing.assert_close(lhs, rhs, rtol=1e-11, atol=1e-11)
