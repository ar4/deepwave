"""Tests for ``deepwave.anisotropy`` converters and VTI parameter validation."""

from __future__ import annotations

import math

import pytest
import torch

import deepwave
from deepwave import anisotropy

_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def test_thomsen_to_cij_isotropic_limit_2d_and_3d() -> None:
    """Zero Thomsen parameters recover isotropic Lame stiffnesses exactly."""
    vp = torch.tensor([[3000.0, 3500.0]], dtype=torch.float64)
    vs = torch.tensor([[1600.0, 1900.0]], dtype=torch.float64)
    rho = torch.tensor([[2200.0, 2500.0]], dtype=torch.float64)
    zero = torch.zeros_like(vp)

    c11, c13, c33, c55, c66, buoy = anisotropy.thomsen_to_cij(
        vp, vs, rho, zero, zero, zero
    )
    lamb, mu, buoy_iso = deepwave.vpvsrho_to_lambmubuoyancy(vp, vs, rho)
    assert torch.allclose(c11, lamb + 2.0 * mu, rtol=1e-13)
    assert torch.allclose(c33, lamb + 2.0 * mu, rtol=1e-13)
    assert torch.allclose(c13, lamb, rtol=1e-13)
    assert torch.allclose(c55, mu, rtol=1e-13)
    assert c66 is not None
    assert torch.allclose(c66, mu, rtol=1e-13)
    assert torch.allclose(buoy, buoy_iso, rtol=1e-13)

    # Without gamma, c66 is None (2-D P-SV mode)
    _c11, _c13, _c33, _c55, c66_none, _buoy = anisotropy.thomsen_to_cij(
        vp, vs, rho, zero, zero
    )
    assert c66_none is None


def test_thomsen_alkhalifah_roundtrip_and_differentiability() -> None:
    """thomsen_to_alkhalifah <-> alkhalifah_to_thomsen round-trip with exact grads."""
    vp = torch.tensor([2800.0, 3200.0], dtype=torch.float64, requires_grad=True)
    eps = torch.tensor([0.20, 0.30], dtype=torch.float64, requires_grad=True)
    delta = torch.tensor([0.05, -0.05], dtype=torch.float64, requires_grad=True)

    vnmo, eta = anisotropy.thomsen_to_alkhalifah(vp, eps, delta)
    eps_r, delta_r = anisotropy.alkhalifah_to_thomsen(vp, vnmo, eta)
    assert torch.allclose(eps_r, eps, rtol=1e-12)
    assert torch.allclose(delta_r, delta, rtol=1e-12)

    loss = (eps_r.square() + delta_r.square()).sum()
    loss.backward()
    assert eps.grad is not None
    assert torch.allclose(eps.grad, 2.0 * eps, rtol=1e-10)
    assert delta.grad is not None
    assert torch.allclose(delta.grad, 2.0 * delta, rtol=1e-10)


def test_thomsen_to_cij_exact_relations_and_acoustic_limit() -> None:
    """Check c11, c33, c55, c66, c13 formulas for both elastic and acoustic VTI."""
    vp = torch.tensor([3000.0], dtype=torch.float64)
    vs = torch.tensor([1500.0], dtype=torch.float64)
    rho = torch.tensor([2200.0], dtype=torch.float64)
    eps = torch.tensor([0.25], dtype=torch.float64)
    delta = torch.tensor([0.10], dtype=torch.float64)
    gamma = torch.tensor([0.15], dtype=torch.float64)

    c11, c13, c33, c55, c66, buoy = anisotropy.thomsen_to_cij(
        vp, vs, rho, eps, delta, gamma
    )
    assert c66 is not None
    assert float(c33) == pytest.approx(2200.0 * 3000.0**2)
    assert float(c11) == pytest.approx(float(c33) * (1.0 + 2.0 * 0.25))
    assert float(c55) == pytest.approx(2200.0 * 1500.0**2)
    assert float(c66) == pytest.approx(float(c55) * (1.0 + 2.0 * 0.15))
    assert float(buoy) == pytest.approx(1.0 / 2200.0)
    # Elastic c13 = sqrt((c33 - c55)^2 + 2*delta*c33*(c33 - c55)) - c55
    expected_c13 = math.sqrt(
        (float(c33) - float(c55)) ** 2
        + 2.0 * 0.10 * float(c33) * (float(c33) - float(c55))
    ) - float(c55)
    assert float(c13) == pytest.approx(expected_c13, rel=1e-12)

    # Pseudo-acoustic limit (vs = 0) -> c13 = c33 * sqrt(1 + 2*delta)
    _, c13_ac, c33_ac, c55_ac, _, _ = anisotropy.thomsen_to_cij(
        vp, torch.zeros_like(vs), rho, eps, delta
    )
    assert float(c55_ac) == 0.0
    assert float(c13_ac) == pytest.approx(
        float(c33_ac) * math.sqrt(1.0 + 2.0 * 0.10), rel=1e-12
    )


def test_vti_propagator_ndim_and_c66_validation() -> None:
    """VTI propagators reject 1-D models and enforce 2-D/3-D c66 contract."""
    m1 = torch.full((12,), 1e9, device=_DEVICE)
    b1 = torch.full((12,), 1.0 / 2000.0, device=_DEVICE)
    src = torch.ones((1, 1, 4), device=_DEVICE)
    loc1 = torch.tensor([[[6]]], device=_DEVICE)

    with pytest.raises(deepwave.DeepwaveValueError, match="at least 2"):
        deepwave.acoustic_vti(
            m1,
            m1,
            m1,
            b1,
            10.0,
            0.001,
            source_amplitudes_pressure_rate=src,
            source_locations_pressure_rate=loc1,
            pml_width=2,
        )
    with pytest.raises(deepwave.DeepwaveValueError, match="at least 2"):
        deepwave.elastic_vti(
            m1,
            m1,
            m1,
            m1 * 0.25,
            b1,
            10.0,
            0.001,
            source_amplitudes_y=src,
            source_locations_y=loc1,
            pml_width=2,
        )

    # 2-D elastic_vti rejects c66; 3-D elastic_vti requires c66
    m2 = torch.full((12, 12), 1e10, device=_DEVICE)
    b2 = torch.full((12, 12), 1.0 / 2200.0, device=_DEVICE)
    loc2 = torch.tensor([[[6, 6]]], device=_DEVICE)
    with pytest.raises(deepwave.DeepwaveValueError, match="c66"):
        deepwave.elastic_vti(
            m2,
            m2 * 0.4,
            m2,
            m2 * 0.25,
            b2,
            10.0,
            0.001,
            c66=m2 * 0.25,
            source_amplitudes_y=src,
            source_locations_y=loc2,
            pml_width=2,
        )

    m3 = torch.full((10, 10, 10), 1e10, device=_DEVICE)
    b3 = torch.full((10, 10, 10), 1.0 / 2200.0, device=_DEVICE)
    loc3 = torch.tensor([[[5, 5, 5]]], device=_DEVICE)
    with pytest.raises(deepwave.DeepwaveValueError, match="c66"):
        deepwave.elastic_vti(
            m3,
            m3 * 0.4,
            m3,
            m3 * 0.25,
            b3,
            10.0,
            0.001,
            source_amplitudes_z=src,
            source_locations_z=loc3,
            pml_width=2,
        )


def test_thomsen_to_cij_vacuum_nan_grad_guard_and_validation() -> None:
    """Vacuum cells (rho=0) produce zero buoyancy and finite gradients."""
    vp = torch.tensor([3000.0, 0.0], dtype=torch.float64, requires_grad=True)
    vs = torch.tensor([1500.0, 0.0], dtype=torch.float64, requires_grad=True)
    rho = torch.tensor([2000.0, 0.0], dtype=torch.float64, requires_grad=True)
    eps = torch.tensor([0.2, 0.0], dtype=torch.float64, requires_grad=True)
    delta = torch.tensor([0.1, 0.0], dtype=torch.float64, requires_grad=True)
    c11, c13, c33, c55, _, buoyancy = anisotropy.thomsen_to_cij(vp, vs, rho, eps, delta)
    for c in (c11, c13, c33, c55):
        assert c[1].item() == 0.0
    assert buoyancy[1].item() == 0.0
    assert torch.isfinite(buoyancy).all()
    (c11.sum() + c13.sum() + c33.sum() + c55.sum() + buoyancy.sum()).backward()
    for t in (vp, vs, rho, eps, delta):
        assert t.grad is not None
        assert torch.isfinite(t.grad).all()

    one = torch.ones(1, dtype=torch.float64)
    with pytest.raises(ValueError, match="c33 >= c55"):
        anisotropy.thomsen_to_cij(one, 2 * one, one, one * 0, one * 0)
    with pytest.raises(ValueError, match="non-negative"):
        anisotropy.thomsen_to_cij(one, one, -one, one * 0, one * 0)
    with pytest.raises(ValueError, match="square root"):
        anisotropy.thomsen_to_cij(2 * one, one, one, one * 0, -0.5 * one)


def test_cij_to_thomsen_roundtrip_vacuum_and_validation() -> None:
    """cij_to_thomsen inverts thomsen_to_cij, handles vacuum, and validates buoyancy."""
    vp = torch.tensor([3000.0, 0.0], dtype=torch.float64, requires_grad=True)
    vs = torch.tensor([1500.0, 0.0], dtype=torch.float64, requires_grad=True)
    rho = torch.tensor([2000.0, 0.0], dtype=torch.float64, requires_grad=True)
    eps = torch.tensor([0.24, 0.0], dtype=torch.float64, requires_grad=True)
    delta = torch.tensor([0.1, 0.0], dtype=torch.float64, requires_grad=True)
    gamma = torch.tensor([0.15, 0.0], dtype=torch.float64, requires_grad=True)

    cij = anisotropy.thomsen_to_cij(vp, vs, rho, eps, delta, gamma)
    back = anisotropy.cij_to_thomsen(*cij)
    for produced, expected in zip(back, (vp, vs, rho, eps, delta, gamma), strict=True):
        assert produced is not None
        assert torch.isfinite(produced).all()
        assert produced[1].item() == 0.0
        assert torch.allclose(produced[0], expected[0])

    re_fed = anisotropy.thomsen_to_cij(*back)
    for produced, expected in zip(re_fed, cij, strict=True):
        assert produced is not None
        assert expected is not None
        assert produced[1].item() == 0.0
        assert torch.allclose(produced, expected)

    sum(t.sum() for t in back if t is not None).backward()
    for t in (vp, vs, rho, eps, delta, gamma):
        assert t.grad is not None
        assert torch.isfinite(t.grad).all()

    c11, c13, c33, c55, c66, buoyancy = cij
    *_rest, gamma_none = anisotropy.cij_to_thomsen(c11, c13, c33, c55, None, buoyancy)
    assert gamma_none is None
    with pytest.raises(ValueError, match="non-negative"):
        anisotropy.cij_to_thomsen(c11, c13, c33, c55, c66, -buoyancy)


def test_thomsen_to_alkhalifah_rejects_delta_at_or_below_minus_half() -> None:
    """``delta <= -0.5`` would make vnmo imaginary and is rejected."""
    vp = torch.tensor([2500.0], dtype=torch.float64)
    epsilon = torch.tensor([0.2], dtype=torch.float64)
    with pytest.raises(ValueError, match=r"delta > -0\.5"):
        anisotropy.thomsen_to_alkhalifah(
            vp, epsilon, torch.tensor([-0.5], dtype=torch.float64)
        )
    with pytest.raises(ValueError, match=r"delta > -0\.5"):
        anisotropy.thomsen_to_alkhalifah(
            vp, epsilon, torch.tensor([-0.6], dtype=torch.float64)
        )


def test_source_taper_closed_form_and_propagation_effect() -> None:
    """Raised-cosine elliptical/isotropic tapers hit closed form & suppress SV."""
    n = 21
    c11 = torch.full((n, n), 3.0, dtype=torch.float64)
    c33 = torch.full((n, n), 12.0, dtype=torch.float64)
    c13 = torch.full((n, n), 4.0, dtype=torch.float64)
    src = torch.tensor([[[10, 10]]])
    radius = 5.0
    out = anisotropy.elliptical_source_taper(c11, c13, c33, src, radius)
    ell = math.sqrt(3.0 * 12.0)
    assert abs(out[10, 10].item() - ell) < 1e-12
    assert abs(out[10, 15].item() - 4.0) < 1e-12
    assert abs(out[0, 0].item() - 4.0) < 1e-12
    w = 0.5 * (1.0 + math.cos(math.pi * 3.0 / radius))
    assert abs(out[10, 13].item() - (w * ell + (1.0 - w) * 4.0)) < 1e-12

    # Deprecated alias source_taper warns and matches elliptical_source_taper bitwise.
    with pytest.warns(
        deepwave.DeepwaveFutureWarning,
        match=(
            r"deepwave\.anisotropy\.source_taper is deprecated and will be removed "
            r"in Deepwave 0\.4\.0; use deepwave\.anisotropy\.elliptical_source_taper"
            r".*isotropic_source_taper"
        ),
    ):
        out_dep = anisotropy.source_taper(c11, c13, c33, src, radius)
    assert torch.equal(out_dep, out)

    # Verify >= 20x late-time pseudo-SV diamond suppression (measured via
    # |sigma_v - sigma_h| in the 8-cell source box after the fast qP wave has
    # exited at step 220) with BOTH:
    # (a) isotropic_source_taper + standard isotropic pressure_rate injection, and
    # (b) elliptical source_taper + matching eigenvector [1, sqrt(c11/c33)] injection.
    # Do not shrink nt or radius below 220 / 10.0 (qP must exit the source box).
    ny, nx, dx, dt, nt, freq = 100, 100, 5.0, 0.0005, 220, 25.0
    one = torch.ones(ny, nx, dtype=torch.float64)
    c33_m = 2000.0**2 * 2000.0 * one
    c11_m = c33_m * (1.0 + 2.0 * 0.30)
    c13_m = c33_m * math.sqrt(1.0 + 2.0 * 0.02)
    buoy_m = one / 2000.0
    amp = (
        deepwave.wavelets.ricker(freq, nt, dt, 0.04).to(torch.float64).reshape(1, 1, -1)
    )
    src_m = torch.tensor([[[50, 50]]])
    pw = 12
    common = {"pml_width": pw, "accuracy": 4, "pml_freq": freq}
    c = 50 + pw

    def _source_box_sv(out_state: deepwave.PropagatorOutput) -> float:
        diff = (
            out_state.sigma_v_0[0, c - 8 : c + 9, c - 8 : c + 9]
            - out_state.sigma_h_0[0, c - 8 : c + 9, c - 8 : c + 9]
        )
        return float(diff.abs().max().item())

    base = deepwave.acoustic_vti(
        c11_m,
        c13_m,
        c33_m,
        buoy_m,
        dx,
        dt,
        source_amplitudes_pressure_rate=amp,
        source_locations_pressure_rate=src_m,
        **common,
    )
    sv_base = _source_box_sv(base)
    assert sv_base > 0.0

    # (a) isotropic_source_taper with standard pressure_rate injection
    c11_iso, c13_iso, c33_iso = anisotropy.isotropic_source_taper(
        c11_m, c13_m, c33_m, src_m, 10.0
    )
    assert torch.allclose(c11_iso[50, 50], c33_iso[50, 50])
    assert torch.allclose(c13_iso[50, 50], c33_iso[50, 50])
    tapered_iso = deepwave.acoustic_vti(
        c11_iso,
        c13_iso,
        c33_iso,
        buoy_m,
        dx,
        dt,
        source_amplitudes_pressure_rate=amp,
        source_locations_pressure_rate=src_m,
        **common,
    )
    assert torch.isfinite(tapered_iso.sigma_v_0).all()
    sv_iso = _source_box_sv(tapered_iso)
    assert sv_iso < sv_base / 20.0, (
        f"isotropic_source_taper <20x suppression: {sv_base:.3e} -> {sv_iso:.3e}"
    )

    # (b) elliptical_source_taper with eigenvector [1, sqrt(c11/c33)] injection
    c13_ell = anisotropy.elliptical_source_taper(c11_m, c13_m, c33_m, src_m, 10.0)
    eig_ratio = math.sqrt(float((c11_m[50, 50] / c33_m[50, 50]).item()))
    tapered_ell = deepwave.acoustic_vti(
        c11_m,
        c13_ell,
        c33_m,
        buoy_m,
        dx,
        dt,
        source_amplitudes_sigma_v=-amp,
        source_amplitudes_sigma_h=-amp * eig_ratio,
        source_locations_sigma_v=src_m,
        source_locations_sigma_h=src_m,
        **common,
    )
    assert torch.isfinite(tapered_ell.sigma_v_0).all()
    sv_ell = _source_box_sv(tapered_ell)
    assert sv_ell < sv_base / 20.0, (
        f"elliptical source_taper+eigenvector <20x suppression: "
        f"{sv_base:.3e} -> {sv_ell:.3e}"
    )


def test_cij_to_thomsen_fluid_isotropic_extreme_and_alkhalifah_guards() -> None:
    """Water+solid & vp==vs roundtrip finitely; invalid VTI & extreme f32 checked."""
    # 1. Mixed water (vs=0) + solid roundtrip with finite gradients
    vp = torch.tensor([1500.0, 3000.0], dtype=torch.float64, requires_grad=True)
    vs = torch.tensor([0.0, 1500.0], dtype=torch.float64, requires_grad=True)
    rho = torch.tensor([1000.0, 2200.0], dtype=torch.float64, requires_grad=True)
    eps = torch.tensor([0.0, 0.2], dtype=torch.float64, requires_grad=True)
    delta = torch.tensor([0.0, 0.1], dtype=torch.float64, requires_grad=True)
    gamma = torch.tensor([0.0, 0.15], dtype=torch.float64, requires_grad=True)
    cij = anisotropy.thomsen_to_cij(vp, vs, rho, eps, delta, gamma)
    rt = anisotropy.cij_to_thomsen(*cij)
    assert rt[5] is not None
    assert rt[5][0].item() == 0.0
    assert abs(rt[5][1].item() - 0.15) < 1e-12
    grads = torch.autograd.grad(
        sum(t.sum() for t in rt if t is not None), (vp, vs, rho, eps, delta, gamma)
    )
    assert all(torch.isfinite(g).all() for g in grads)

    # 2. vp == vs (c33 == c55, c13 == -c55) roundtrips with delta == 0
    vp_eq = torch.tensor([2000.0], dtype=torch.float64, requires_grad=True)
    vs_eq = torch.tensor([2000.0], dtype=torch.float64, requires_grad=True)
    rho_eq = torch.tensor([2000.0], dtype=torch.float64, requires_grad=True)
    c_eq = anisotropy.thomsen_to_cij(
        vp_eq,
        vs_eq,
        rho_eq,
        torch.tensor([0.1], dtype=torch.float64),
        torch.tensor([0.05], dtype=torch.float64),
    )
    rt_eq = anisotropy.cij_to_thomsen(*c_eq)
    assert rt_eq[4].item() == 0.0
    assert all(
        torch.isfinite(g).all()
        for g in torch.autograd.grad(
            sum(t.sum() for t in rt_eq if t is not None), (vp_eq, vs_eq, rho_eq)
        )
    )

    # 3. Reject c33 < c55, c33 == c55 with c13 != -c55, and c55 == 0 with c66 > 0
    with pytest.raises(deepwave.DeepwaveValueError, match="c33 >= c55"):
        anisotropy.cij_to_thomsen(
            torch.tensor([1e10]),
            torch.tensor([2e9]),
            torch.tensor([5e9]),
            torch.tensor([1e10]),
            None,
            torch.tensor([5e-4]),
        )
    with pytest.raises(deepwave.DeepwaveValueError, match="delta is undefined"):
        anisotropy.cij_to_thomsen(
            torch.tensor([1e10]),
            torch.tensor([0.0]),
            torch.tensor([5e9]),
            torch.tensor([5e9]),
            None,
            torch.tensor([5e-4]),
        )
    with pytest.raises(deepwave.DeepwaveValueError, match="gamma is infinite"):
        anisotropy.cij_to_thomsen(
            torch.tensor([1e10]),
            torch.tensor([2e9]),
            torch.tensor([1e10]),
            torch.tensor([0.0]),
            torch.tensor([1e9]),
            torch.tensor([5e-4]),
        )

    # 4. Extreme float32 scales (1e20 / 1e-25) avoid premature overflow/underflow
    c_hi = anisotropy.thomsen_to_cij(
        torch.tensor([1e20], dtype=torch.float32),
        torch.tensor([5e19], dtype=torch.float32),
        torch.tensor([1e-20], dtype=torch.float32),
        torch.tensor([0.1], dtype=torch.float32),
        torch.tensor([0.05], dtype=torch.float32),
    )
    assert all(torch.isfinite(t).all() for t in c_hi if t is not None)
    rt_hi = anisotropy.cij_to_thomsen(
        torch.tensor([1.2e20], dtype=torch.float32),
        torch.tensor([4e19], dtype=torch.float32),
        torch.tensor([1e20], dtype=torch.float32),
        torch.tensor([2.5e19], dtype=torch.float32),
        None,
        torch.tensor([1e20], dtype=torch.float32),
    )
    assert torch.isfinite(rt_hi[0]).all()
    assert abs(rt_hi[0].item() - 1e20) < 1e14
    rt_lo = anisotropy.cij_to_thomsen(
        torch.tensor([1.2e-25], dtype=torch.float32),
        torch.tensor([4e-26], dtype=torch.float32),
        torch.tensor([1e-25], dtype=torch.float32),
        torch.tensor([2.5e-26], dtype=torch.float32),
        None,
        torch.tensor([1e-25], dtype=torch.float32),
    )
    assert rt_lo[0].item() > 0.0
    assert abs(rt_lo[0].item() - 1e-25) < 1e-31

    # 5. alkhalifah_to_thomsen rejects eta < -0.5 and vnmo == 0 with vp > 0
    with pytest.raises(deepwave.DeepwaveValueError, match=r"eta >= -0\.5"):
        anisotropy.alkhalifah_to_thomsen(
            torch.tensor([2000.0]), torch.tensor([2100.0]), torch.tensor([-0.6])
        )
    with pytest.raises(deepwave.DeepwaveValueError, match="vnmo > 0"):
        anisotropy.alkhalifah_to_thomsen(
            torch.tensor([2000.0]), torch.tensor([0.0]), torch.tensor([0.1])
        )
