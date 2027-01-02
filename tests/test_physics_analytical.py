"""Closed-form analytical physics and absolute-unit verification tests.

Verifies Deepwave's compiled propagators directly against self-contained
analytical continuum solutions with exact physical units and absolute
amplitudes (no hidden trace normalisation):

1. 2-D Lamb's problem via exact Cagniard-de Hoop / Garvin Green's functions
   (P, SP head wave, S, and Rayleigh surface wave; IVM & PM; all orientations
   and spatial accuracy orders), replacing opaque external ASCII reference data.
2. 1-D, 2-D, and 3-D homogeneous Green's functions for scalar and isotropic
   elastic (exact 3-D Stokes dyadic ``G_ij``).
3. Quantitative GSLS dispersion ``v(w)`` and attenuation ``Q(w)`` for
   viscoacoustic and viscoelastic (P and S waves, ``L=1`` and ``L=3``) against
   :func:`deepwave.attenuation.response`.
4. Exact acoustic Fresnel normal reflection and transmission.
5. Exact 3-D Christoffel wavefront speeds for ``acoustic_vti`` and
   ``elastic_vti``.
6. Linearised Born scattering radiation patterns (monopole ``dv`` and pure
   dipole ``cos(theta)`` from impedance-matched ``drho``).
7. 3-D elastic free-surface Rayleigh wave speed.
"""

from __future__ import annotations

import math
import warnings
from typing import Any

import numpy as np
import pytest
import torch

import deepwave

_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# 1. Exact Cagniard-de Hoop 2-D Lamb's problem (self-contained)
# ---------------------------------------------------------------------------


def _rayleigh_speed(vp: float, vs: float) -> float:
    """Exact Rayleigh wave phase velocity from the cubic Rayleigh equation."""
    k2 = (vs / vp) ** 2
    # xi^3 - 8*xi^2 + 8*(3 - 2*k^2)*xi - 16*(1 - k^2) = 0, xi = (c_R/vs)^2 in (0, 1)
    coeffs = [1.0, -8.0, 8.0 * (3.0 - 2.0 * k2), -16.0 * (1.0 - k2)]
    roots = np.roots(coeffs)
    real_roots = [
        float(r.real) for r in roots if abs(r.imag) < 1e-10 and 0.0 < r.real < 1.0
    ]
    assert len(real_roots) == 1
    return vs * math.sqrt(real_roots[0])


def _cagniard_lamb_2d_impulse(
    x: float,
    h: float,
    t: np.ndarray,
    vp: float,
    vs: float,
    rho: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact Cagniard-de Hoop 2-D Lamb impulse response ``(u_z, u_x)``.

    Returns surface displacements at ``(x > 0, z = 0)`` for a downward vertical
    line force ``F_z(t) = delta(t)`` applied at ``(0, h)`` (``h > 0``) beneath
    the traction-free surface ``z = 0`` (positive ``z`` downward, positive
    ``x`` right).
    """
    a = 1.0 / vp
    b = 1.0 / vs
    mu = rho * vs * vs
    r = math.hypot(x, h)
    r2 = r * r
    uz = np.zeros_like(t, dtype=np.float64)
    ux = np.zeros_like(t, dtype=np.float64)

    # Direct + reflected P contour (t > r / vp)
    m_p = t > a * r
    if np.any(m_p):
        tp = t[m_p]
        rad = np.sqrt(tp * tp - (a * r) ** 2)
        q_p = (tp * x - 1j * h * rad) / r2
        dq_p = (x - 1j * h * tp / rad) / r2
        ea_p = (tp * h + 1j * x * rad) / r2
        eb_p = np.sqrt(b * b - q_p * q_p + 0j)
        ray_p = (b * b - 2.0 * q_p * q_p) ** 2 + 4.0 * q_p * q_p * ea_p * eb_p
        uz[m_p] += (1.0 / (math.pi * mu)) * np.real(
            1j * ea_p * (b * b - 2.0 * q_p * q_p) / ray_p * dq_p
        )
        ux[m_p] += (1.0 / (math.pi * mu)) * np.real(
            1j * (-2.0 * q_p * ea_p * eb_p) / ray_p * dq_p
        )

    # SP head-wave branch along the real slowness axis (when x/r > vs/vp)
    t_s = b * r
    has_head = (x / r) > (a / b)
    t_sp = a * x + h * math.sqrt(b * b - a * a) if has_head else t_s
    m_head = (t > t_sp) & (t < t_s) if has_head else np.zeros_like(t, dtype=bool)
    if np.any(m_head):
        th = t[m_head]
        rad_h = np.sqrt((b * r) ** 2 - th * th)
        q_h = (th * x - h * rad_h) / r2
        dq_h = (x + h * th / rad_h) / r2
        eb_h = (th * h + x * rad_h) / r2
        ea_h = 1j * np.sqrt(np.maximum(0.0, q_h * q_h - a * a))
        ray_h = (b * b - 2.0 * q_h * q_h) ** 2 + 4.0 * q_h * q_h * ea_h * eb_h
        uz[m_head] += (1.0 / (math.pi * mu)) * np.real(
            1j * (2.0 * q_h * q_h * ea_h) / ray_h * dq_h
        )
        ux[m_head] += (1.0 / (math.pi * mu)) * np.real(
            1j * (q_h * (b * b - 2.0 * q_h * q_h)) / ray_h * dq_h
        )

    # Direct + reflected S and Rayleigh pole contour (t > r / vs)
    m_s = t > t_s
    if np.any(m_s):
        ts = t[m_s]
        rad_s = np.sqrt(ts * ts - (b * r) ** 2)
        q_s = (ts * x - 1j * h * rad_s) / r2
        dq_s = (x - 1j * h * ts / rad_s) / r2
        eb_s = (ts * h + 1j * x * rad_s) / r2
        ea_s = np.sqrt(a * a - q_s * q_s + 0j)
        ray_s = (b * b - 2.0 * q_s * q_s) ** 2 + 4.0 * q_s * q_s * ea_s * eb_s
        uz[m_s] += (1.0 / (math.pi * mu)) * np.real(
            1j * (2.0 * q_s * q_s * ea_s) / ray_s * dq_s
        )
        ux[m_s] += (1.0 / (math.pi * mu)) * np.real(
            1j * (q_s * (b * b - 2.0 * q_s * q_s)) / ray_s * dq_s
        )

    return uz, ux


def _lamb_2d_velocity_analytical(
    x_z: float,
    x_x: float,
    h: float,
    src_w: np.ndarray,
    dt: float,
    dy: float,
    dx: float,
    vp: float,
    vs: float,
    rho: float,
    oversample: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """Convolve exact Cagniard-de Hoop Green's functions with ``d(F_z)/dt``."""
    nt = len(src_w)
    dt_f = dt / oversample
    t_f = (np.arange(nt * oversample) + 0.5) * dt_f
    uz_f, _ = _cagniard_lamb_2d_impulse(x_z, h, t_f, vp, vs, rho)
    _, ux_f = _cagniard_lamb_2d_impulse(x_x, h, t_f, vp, vs, rho)
    d_force = np.gradient(dy * dx * src_w, dt)
    vy_ana = np.convolve(uz_f.reshape(nt, oversample).mean(axis=1), d_force)[:nt] * dt
    vx_ana = np.convolve(ux_f.reshape(nt, oversample).mean(axis=1), d_force)[:nt] * dt
    return vy_ana, vx_ana


@pytest.mark.parametrize(
    ("surface_method", "tol_v", "tol_h"),
    [("pm", 0.06, 0.07), ("ivm", 0.09, 0.16)],
)
@pytest.mark.parametrize("accuracy", [2, 4, 6, 8])
def test_lamb_2d_cagniard_de_hoop_exact_amplitude(
    surface_method: str, tol_v: float, tol_h: float, accuracy: int
) -> None:
    """2-D elastic Lamb's problem matches Cagniard-de Hoop in absolute units."""
    vp, vs, rho = 3200.0, 1847.5, 2200.0
    lamb_v, mu_v, buoy_v = deepwave.vpvsrho_to_lambmubuoyancy(
        torch.tensor(vp, dtype=torch.float64),
        torch.tensor(vs, dtype=torch.float64),
        torch.tensor(rho, dtype=torch.float64),
    )
    dy = dx = 2.5
    dt = 0.00025
    nt = 2000
    y_surf = 12
    ny, nx = 220, 380
    lamb = torch.zeros((ny, nx), device=_DEVICE, dtype=torch.float64)
    mu = torch.zeros((ny, nx), device=_DEVICE, dtype=torch.float64)
    buoy = torch.zeros((ny, nx), device=_DEVICE, dtype=torch.float64)
    lamb[y_surf:] = float(lamb_v)
    mu[y_surf:] = float(mu_v)
    buoy[y_surf:] = float(buoy_v)

    freq = 12.0
    peak_t = 0.14
    src_w = deepwave.wavelets.ricker(freq, nt, dt, peak_t, dtype=torch.float64)
    depth_cells = 8
    y_s, x_s = y_surf + depth_cells, 80
    y_r, x_r = y_surf, 240  # 400 m horizontal offset

    with torch.no_grad():
        out = deepwave.elastic(
            lamb,
            mu,
            buoy,
            [dy, dx],
            dt,
            source_amplitudes_y=src_w.to(_DEVICE).view(1, 1, nt),
            source_locations_y=torch.tensor([[[y_s, x_s]]], device=_DEVICE),
            receiver_locations_y=torch.tensor([[[y_r, x_r]]], device=_DEVICE),
            receiver_locations_x=torch.tensor([[[y_r, x_r]]], device=_DEVICE),
            pml_width=[0, 20, 20, 20],
            pml_freq=freq,
            accuracy=accuracy,
            surface_method=surface_method,
            backend="compiled",
        )
    vy_num = out.receiver_amplitudes_y.cpu().numpy().ravel()
    vx_num = out.receiver_amplitudes_x.cpu().numpy().ravel()

    h_m = (depth_cells + 1.0) * dy
    vy_ana, vx_ana = _lamb_2d_velocity_analytical(
        (x_r - x_s) * dx,
        (x_r - x_s + 0.5) * dx,
        h_m,
        src_w.numpy(),
        dt,
        dy,
        dx,
        vp,
        vs,
        rho,
    )
    rel_vy = float(np.linalg.norm(vy_num - vy_ana) / np.linalg.norm(vy_ana))
    rel_vx = float(np.linalg.norm(vx_num - vx_ana) / np.linalg.norm(vx_ana))
    acc_mul = 1.6 if accuracy == 2 else 1.0
    assert rel_vy < tol_v * acc_mul, f"{surface_method} acc={accuracy}: rel_vy={rel_vy}"
    assert rel_vx < tol_h * acc_mul, f"{surface_method} acc={accuracy}: rel_vx={rel_vx}"
    if surface_method == "pm" and accuracy == 4:
        assert rel_vy < 0.04, f"pm acc=4 tight vy check: {rel_vy}"
        assert rel_vx < 0.06, f"pm acc=4 tight vx check: {rel_vx}"


@pytest.mark.parametrize("orientation", [0, 1, 2, 3])
def test_lamb_2d_all_four_orientations_match_cagniard(orientation: int) -> None:
    """Free surface on top, bottom, left, and right all match Cagniard-de Hoop."""
    vp, vs, rho = 3200.0, 1847.5, 2200.0
    lamb_v, mu_v, buoy_v = deepwave.vpvsrho_to_lambmubuoyancy(
        torch.tensor(vp, dtype=torch.float64),
        torch.tensor(vs, dtype=torch.float64),
        torch.tensor(rho, dtype=torch.float64),
    )
    h_grid = 2.5
    dt = 0.00025
    nt = 1800
    vac = 12
    n_depth, n_lat = 190, 320
    depth_cells = 8
    lat_s, lat_r = 70, 210  # 350 m offset
    freq, peak_t = 12.0, 0.14
    src_w = deepwave.wavelets.ricker(freq, nt, dt, peak_t, dtype=torch.float64)

    # Cao & Chen (2018) PM applies to upward & lateral topography (top, left, right);
    # an inverted ceiling (bottom vacuum) uses IVM.
    method = "ivm" if orientation == 1 else "pm"
    x_last = n_depth - vac - 1

    if orientation == 0:  # top free surface (PM)
        shape = (n_depth, n_lat)
        solid = (slice(vac, None), slice(None))
        pml = [0, 20, 20, 20]
        sloc = [[vac + depth_cells, lat_s]]
        rloc_y, rloc_x = [[vac, lat_r]], [[vac, lat_r]]
        s_kw: dict[str, Any] = {
            "source_amplitudes_y": src_w.to(_DEVICE).view(1, 1, nt),
            "source_locations_y": torch.tensor([sloc], device=_DEVICE),
        }
        sign_n, sign_t = 1.0, 1.0
        h_eff = (depth_cells + 0.5) * h_grid
    elif orientation == 1:  # bottom free surface (IVM)
        shape = (n_depth, n_lat)
        solid = (slice(None, x_last + 1), slice(None))
        pml = [20, 0, 20, 20]
        sloc = [[x_last - depth_cells, lat_s]]
        rloc_y, rloc_x = [[x_last, lat_r]], [[x_last, lat_r]]
        s_kw = {
            "source_amplitudes_y": -src_w.to(_DEVICE).view(1, 1, nt),
            "source_locations_y": torch.tensor([sloc], device=_DEVICE),
        }
        sign_n, sign_t = -1.0, 1.0
        h_eff = (depth_cells + 0.5) * h_grid
    elif orientation == 2:  # left free surface (PM)
        shape = (n_lat, n_depth)
        solid = (slice(None), slice(vac, None))
        pml = [20, 20, 0, 20]
        sloc = [[lat_s, vac + depth_cells]]
        rloc_y, rloc_x = [[lat_r, vac]], [[lat_r, vac]]
        s_kw = {
            "source_amplitudes_x": src_w.to(_DEVICE).view(1, 1, nt),
            "source_locations_x": torch.tensor([sloc], device=_DEVICE),
        }
        sign_n, sign_t = 1.0, 1.0
        h_eff = (depth_cells + 0.5) * h_grid
    else:  # right free surface (PM): free surface at x_last, vx inside at x_last - 1
        shape = (n_lat, n_depth)
        solid = (slice(None), slice(None, x_last + 1))
        pml = [20, 20, 20, 0]
        sloc = [[lat_s, x_last - 1 - depth_cells]]
        rloc_y, rloc_x = [[lat_r, x_last]], [[lat_r, x_last - 1]]
        s_kw = {
            "source_amplitudes_x": -src_w.to(_DEVICE).view(1, 1, nt),
            "source_locations_x": torch.tensor([sloc], device=_DEVICE),
        }
        sign_n, sign_t = -1.0, 1.0
        h_eff = (depth_cells + 0.5) * h_grid

    lamb = torch.zeros(shape, device=_DEVICE, dtype=torch.float64)
    mu = torch.zeros(shape, device=_DEVICE, dtype=torch.float64)
    buoy = torch.zeros(shape, device=_DEVICE, dtype=torch.float64)
    lamb[solid] = float(lamb_v)
    mu[solid] = float(mu_v)
    buoy[solid] = float(buoy_v)

    with torch.no_grad():
        out = deepwave.elastic(
            lamb,
            mu,
            buoy,
            h_grid,
            dt,
            **s_kw,
            receiver_locations_y=torch.tensor([rloc_y], device=_DEVICE),
            receiver_locations_x=torch.tensor([rloc_x], device=_DEVICE),
            pml_width=pml,
            pml_freq=freq,
            accuracy=4,
            surface_method=method,
            backend="compiled",
        )
    if orientation < 2:
        vn = sign_n * out.receiver_amplitudes_y.cpu().numpy().ravel()
        vt = sign_t * out.receiver_amplitudes_x.cpu().numpy().ravel()
    else:
        vn = sign_n * out.receiver_amplitudes_x.cpu().numpy().ravel()
        vt = sign_t * out.receiver_amplitudes_y.cpu().numpy().ravel()

    vn_ana, vt_ana = _lamb_2d_velocity_analytical(
        (lat_r - lat_s) * h_grid,
        (lat_r - lat_s + 0.5) * h_grid,
        h_eff,
        src_w.numpy(),
        dt,
        h_grid,
        h_grid,
        vp,
        vs,
        rho,
    )
    rel_n = float(np.linalg.norm(vn - vn_ana) / np.linalg.norm(vn_ana))
    rel_t = float(np.linalg.norm(vt - vt_ana) / np.linalg.norm(vt_ana))
    tol_n = 0.08 if method == "ivm" else 0.05
    tol_t = 0.15 if method == "ivm" else 0.07
    assert rel_n < tol_n, f"orientation={orientation} ({method}): rel_n={rel_n}"
    assert rel_t < tol_t, f"orientation={orientation} ({method}): rel_t={rel_t}"


def test_lamb_2d_rayleigh_velocity_and_retrograde_ellipticity() -> None:
    """Surface wave travels at exact c_R and exhibits retrograde elliptical motion."""
    vp, vs, rho = 3000.0, 1732.05, 2000.0  # Poisson solid (nu = 0.25)
    c_r_exact = _rayleigh_speed(vp, vs)
    lamb_v, mu_v, buoy_v = deepwave.vpvsrho_to_lambmubuoyancy(
        torch.tensor(vp, dtype=torch.float64),
        torch.tensor(vs, dtype=torch.float64),
        torch.tensor(rho, dtype=torch.float64),
    )
    h = 2.5
    dt = 0.00025
    nt = 2800
    y_surf = 10
    ny, nx = 180, 420
    lamb = torch.zeros((ny, nx), device=_DEVICE, dtype=torch.float64)
    mu = torch.zeros((ny, nx), device=_DEVICE, dtype=torch.float64)
    buoy = torch.zeros((ny, nx), device=_DEVICE, dtype=torch.float64)
    lamb[y_surf:] = float(lamb_v)
    mu[y_surf:] = float(mu_v)
    buoy[y_surf:] = float(buoy_v)

    freq, peak_t = 12.0, 0.14
    src_w = deepwave.wavelets.ricker(freq, nt, dt, peak_t, dtype=torch.float64)
    x_s, x_r1, x_r2 = 60, 220, 320  # 400 m and 650 m
    rlocs = torch.tensor([[[y_surf, x_r1], [y_surf, x_r2]]], device=_DEVICE)
    with torch.no_grad():
        out = deepwave.elastic(
            lamb,
            mu,
            buoy,
            h,
            dt,
            source_amplitudes_y=src_w.to(_DEVICE).view(1, 1, nt),
            source_locations_y=torch.tensor([[[y_surf, x_s]]], device=_DEVICE),
            receiver_locations_y=rlocs,
            receiver_locations_x=rlocs,
            pml_width=[0, 20, 20, 20],
            pml_freq=freq,
            accuracy=4,
            surface_method="pm",
            backend="compiled",
        )
    vy = out.receiver_amplitudes_y[0].cpu().numpy()  # (2, nt)
    vx = out.receiver_amplitudes_x[0].cpu().numpy()

    # Cross-correlate windowed Rayleigh arrivals (excluding early P/S body waves)
    t_r1 = peak_t + (x_r1 - x_s) * h / c_r_exact
    t_r2 = peak_t + (x_r2 - x_s) * h / c_r_exact
    vy1_r = vy[0].copy()
    vy2_r = vy[1].copy()
    vy1_r[: max(0, int((t_r1 - 0.08) / dt))] = 0.0
    vy2_r[: max(0, int((t_r2 - 0.08) / dt))] = 0.0
    cc = np.correlate(vy2_r, vy1_r, mode="full")
    lag = int(np.argmax(cc) - (nt - 1))
    c_r_meas = ((x_r2 - x_r1) * h) / (lag * dt)
    assert abs(c_r_meas - c_r_exact) / c_r_exact < 0.015

    # Retrograde ellipticity at r2: |vy|/|vx| ~= 1.4679 and ~90 deg quadrature
    t_arr_r = peak_t + (x_r2 - x_s) * h / c_r_exact
    i0 = max(0, int((t_arr_r - 0.10) / dt))
    i1 = min(nt, int((t_arr_r + 0.10) / dt))
    vy_w, vx_w = vy[1, i0:i1], vx[1, i0:i1]
    ellip = float(np.linalg.norm(vy_w) / np.linalg.norm(vx_w))
    assert 1.25 < ellip < 1.70, f"Unexpected Rayleigh ellipticity {ellip:.3f}"
    freqs = np.fft.rfftfreq(len(vy_w), dt)
    fy, fx = np.fft.rfft(vy_w), np.fft.rfft(vx_w)
    pk = int(np.argmax(np.abs(fy)))
    phase_deg = float(np.degrees(np.angle(fy[pk] * np.conj(fx[pk]))))
    assert abs(abs(phase_deg) - 90.0) < 15.0, (
        f"Expected quadrature (~90 deg) at f={freqs[pk]:.1f} Hz, got {phase_deg:.1f}"
    )


# ---------------------------------------------------------------------------
# 2. Homogeneous 1-D / 2-D / 3-D Green's functions (exact absolute units)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_scalar_homogeneous_greens_function_exact_amplitude(ndim: int) -> None:
    """1-D, 2-D, and 3-D scalar responses match exact continuum Green's functions."""
    v_val = 1500.0
    h = 5.0 if ndim < 3 else 10.0
    dt = 0.0005 if ndim < 3 else 0.001
    nt = 500 if ndim < 3 else 300
    freq = 15.0 if ndim < 3 else 10.0
    peak_t = 0.10 if ndim < 3 else 0.12
    n_grid = 200 if ndim == 1 else (120 if ndim == 2 else 64)
    shape = (n_grid,) * ndim
    v = torch.full(shape, v_val, device=_DEVICE, dtype=torch.float64)
    src_w = deepwave.wavelets.ricker(freq, nt, dt, peak_t, dtype=torch.float64)

    c = n_grid // 2
    offset_cells = 30 if ndim < 3 else 14
    sloc = [c] * ndim
    rloc = [c] * ndim
    rloc[-1] = c + offset_cells
    r_dist = offset_cells * h

    with torch.no_grad():
        out = deepwave.scalar(
            v,
            h,
            dt,
            source_amplitudes=src_w.to(_DEVICE).view(1, 1, nt),
            source_locations=torch.tensor([[sloc]], device=_DEVICE),
            receiver_locations=torch.tensor([[rloc]], device=_DEVICE),
            pml_width=16 if ndim == 3 else 20,
            pml_freq=freq,
            accuracy=4,
            backend="compiled",
        )
    u_num = out.receiver_amplitudes.cpu().numpy().ravel()
    # Deepwave scalar solves d^2u/dt^2 - v^2 lap u = -v^2 * h^ndim * src(t) delta(x),
    # i.e. u(r, t) = -h^ndim * (G_d * src)(t) where (v^-2 d_t^2 - lap) G_d = delta.
    src_np = src_w.numpy()
    t = (np.arange(nt) + 0.5) * dt
    if ndim == 1:
        g = np.where(t > r_dist / v_val, 0.5 * v_val, 0.0)
        u_ana = -(h**1) * np.convolve(g, src_np)[:nt] * dt
    elif ndim == 2:
        os_fac = 4
        tf = (np.arange(nt * os_fac) + 0.5) * (dt / os_fac)
        denom = np.sqrt(np.maximum(1e-30, tf * tf - (r_dist / v_val) ** 2))
        gf = np.where(tf > r_dist / v_val, 1.0 / (2.0 * math.pi * denom), 0.0)
        u_ana = (
            -(h**2) * np.convolve(gf.reshape(nt, os_fac).mean(axis=1), src_np)[:nt] * dt
        )
    else:
        t_eval = np.arange(nt) * dt - r_dist / v_val
        u_ana = -(h**3 / (4.0 * math.pi * r_dist)) * np.interp(
            t_eval, np.arange(nt) * dt, src_np, left=0.0, right=0.0
        )

    rel_err = float(np.linalg.norm(u_num - u_ana) / np.linalg.norm(u_ana))
    assert rel_err < 0.03, f"scalar {ndim}D Green's function rel_err={rel_err:.4f}"


def test_elastic_3d_stokes_dyadic_exact_amplitude() -> None:
    """3-D elastic point force matches exact Stokes dyadic G_ij (P + S + near field)."""
    vp, vs, rho = 3000.0, 1732.05, 2000.0
    lamb_v, mu_v, buoy_v = deepwave.vpvsrho_to_lambmubuoyancy(
        torch.tensor(vp, dtype=torch.float64),
        torch.tensor(vs, dtype=torch.float64),
        torch.tensor(rho, dtype=torch.float64),
    )
    h = 10.0
    dt = 0.001
    nt = 280
    n = 62
    lamb = torch.full((n, n, n), float(lamb_v), device=_DEVICE, dtype=torch.float64)
    mu = torch.full((n, n, n), float(mu_v), device=_DEVICE, dtype=torch.float64)
    buoy = torch.full((n, n, n), float(buoy_v), device=_DEVICE, dtype=torch.float64)

    freq, peak_t = 10.0, 0.11
    src_w = deepwave.wavelets.ricker(freq, nt, dt, peak_t, dtype=torch.float64)
    c = n // 2
    dz_c, dy_c, dx_c = 10, 0, 8
    sloc = [[[c, c, c]]]
    rloc = [[[c + dz_c, c + dy_c, c + dx_c]]]

    with torch.no_grad():
        out = deepwave.elastic(
            lamb,
            mu,
            buoy,
            h,
            dt,
            source_amplitudes_z=src_w.to(_DEVICE).view(1, 1, nt),
            source_locations_z=torch.tensor(sloc, device=_DEVICE),
            receiver_locations_z=torch.tensor(rloc, device=_DEVICE),
            receiver_locations_x=torch.tensor(rloc, device=_DEVICE),
            pml_width=14,
            pml_freq=freq,
            accuracy=4,
            backend="compiled",
        )
    vz_num = out.receiver_amplitudes_z.cpu().numpy().ravel()
    vx_num = out.receiver_amplitudes_x.cpu().numpy().ravel()

    t_arr = np.arange(nt) * dt
    d_force = np.gradient((h**3) * src_w.numpy(), dt)

    def stokes_v(
        rx: float, ry: float, rz: float, i_comp: int, j_comp: int
    ) -> np.ndarray:
        r = math.sqrt(rx * rx + ry * ry + rz * rz)
        g = (rz / r, ry / r, rx / r)
        gi, gj = g[i_comp], g[j_comp]
        dij = 1.0 if i_comp == j_comp else 0.0
        t_p, t_s = r / vp, r / vs
        n_q = 64
        taus = np.linspace(t_p, t_s, n_q)
        dtau = (t_s - t_p) / (n_q - 1)
        weights = np.ones(n_q) * dtau
        weights[0] *= 0.5
        weights[-1] *= 0.5
        nf = np.zeros(nt, dtype=np.float64)
        for tau, w_q in zip(taus, weights, strict=True):
            nf += (
                w_q * tau * np.interp(t_arr - tau, t_arr, d_force, left=0.0, right=0.0)
            )
        far_p = np.interp(t_arr - t_p, t_arr, d_force, left=0.0, right=0.0)
        far_s = np.interp(t_arr - t_s, t_arr, d_force, left=0.0, right=0.0)
        return (1.0 / (4.0 * math.pi * rho)) * (
            (3.0 * gi * gj - dij) / (r**3) * nf
            + (gi * gj) / (vp * vp * r) * far_p
            + (dij - gi * gj) / (vs * vs * r) * far_s
        )

    vz_ana = stokes_v(dx_c * h, dy_c * h, dz_c * h, 0, 0)
    vx_ana = stokes_v((dx_c + 0.5) * h, dy_c * h, (dz_c - 0.5) * h, 2, 0)

    rel_vz = float(np.linalg.norm(vz_num - vz_ana) / np.linalg.norm(vz_ana))
    rel_vx = float(np.linalg.norm(vx_num - vx_ana) / np.linalg.norm(vx_ana))
    assert rel_vz < 0.04, f"3-D Stokes vz rel_err={rel_vz:.4f}"
    assert rel_vx < 0.05, f"3-D Stokes vx rel_err={rel_vx:.4f}"


# ---------------------------------------------------------------------------
# 3. Quantitative GSLS dispersion & attenuation (viscoacoustic & viscoelastic)
# ---------------------------------------------------------------------------


def _complex_modulus_to_v_and_q(
    m_over_k: np.ndarray, v0: float, freqs: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Convert complex modulus ratio ``M(w)/K`` to phase speed and ``Q(f)``."""
    inv_c = 1.0 / (v0 * np.sqrt(m_over_k))
    v_th = 1.0 / np.real(inv_c)
    alpha_th = 2.0 * math.pi * freqs * (-np.imag(inv_c))
    q_th = math.pi * freqs / (v_th * alpha_th)
    return v_th, q_th


@pytest.mark.parametrize("n_mech", [1, 3])
def test_viscoacoustic_dispersion_and_attenuation_match_theory(n_mech: int) -> None:
    """1-D viscoacoustic phase velocity v(f) and Q(f) match attenuation.response."""
    v0, rho0, q0 = 2000.0, 2000.0, 25.0
    dx, dt, nt = 2.0, 0.00025, 2400
    nx = 600
    v = torch.full((nx,), v0, device=_DEVICE, dtype=torch.float64)
    rho = torch.full((nx,), rho0, device=_DEVICE, dtype=torch.float64)
    q = torch.full((nx,), q0, device=_DEVICE, dtype=torch.float64)

    freq, peak_t = 20.0, 0.08
    src_w = deepwave.wavelets.ricker(freq, nt, dt, peak_t, dtype=torch.float64)
    x_s, x_r1, x_r2 = 120, 220, 370  # dist = 300 m
    q_kw: dict[str, Any] = (
        {"q_freq": 20.0, "q_n_mechanisms": 1}
        if n_mech == 1
        else {"q_n_mechanisms": 3, "q_band": (5.0, 60.0)}
    )
    with torch.no_grad():
        out = deepwave.viscoacoustic(
            v,
            rho,
            q,
            dx,
            dt,
            source_amplitudes_pressure_rate=src_w.to(_DEVICE).view(1, 1, nt),
            source_locations_pressure_rate=torch.tensor([[[x_s]]], device=_DEVICE),
            receiver_locations_p=torch.tensor([[[x_r1], [x_r2]]], device=_DEVICE),
            pml_width=40,
            pml_freq=freq,
            accuracy=4,
            backend="compiled",
            **q_kw,
        )
    p = out.receiver_amplitudes_p[0].cpu().numpy()
    dist = (x_r2 - x_r1) * dx
    freqs = np.fft.rfftfreq(nt, dt)
    mask = (freqs >= 12.0) & (freqs <= 35.0)
    f_band = freqs[mask]
    ratio = np.fft.rfft(p[1])[mask] / np.fft.rfft(p[0])[mask]
    alpha_meas = -np.log(np.abs(ratio)) / dist
    k_meas = -np.unwrap(np.angle(ratio)) / dist
    k_nom = 2.0 * math.pi * f_band / v0
    k_meas += round(float(np.mean((k_nom - k_meas) * dist / (2.0 * math.pi)))) * (
        2.0 * math.pi / dist
    )
    v_meas = 2.0 * math.pi * f_band / k_meas
    q_meas = math.pi * f_band / (v_meas * alpha_meas)

    m_over_k = deepwave.attenuation.response(
        torch.tensor(q0, dtype=torch.float64),
        torch.tensor(f_band, dtype=torch.float64),
        **q_kw,
    ).numpy()
    v_theory, q_theory = _complex_modulus_to_v_and_q(m_over_k, v0, f_band)

    assert float(np.max(np.abs(v_meas - v_theory) / v_theory)) < 0.002
    assert float(np.max(np.abs(q_meas - q_theory) / q_theory)) < 0.01


@pytest.mark.parametrize("n_mech", [1, 3])
def test_viscoelastic_p_and_s_attenuation_match_theory(n_mech: int) -> None:
    """2-D viscoelastic P and S phase velocity and Q(f) match attenuation.response."""
    vp0, vs0, rho0 = 2600.0, 1500.0, 2100.0
    qp0, qs0 = 35.0, 20.0
    lamb_v, mu_v, buoy_v = deepwave.vpvsrho_to_lambmubuoyancy(
        torch.tensor(vp0, dtype=torch.float64),
        torch.tensor(vs0, dtype=torch.float64),
        torch.tensor(rho0, dtype=torch.float64),
    )
    qk_t, qs_t = deepwave.attenuation.qpqs_to_qkqs(
        torch.tensor(vp0, dtype=torch.float64),
        torch.tensor(vs0, dtype=torch.float64),
        torch.tensor(qp0, dtype=torch.float64),
        torch.tensor(qs0, dtype=torch.float64),
    )
    h, dt = 2.5, 0.00025
    freq = 20.0
    q_kw: dict[str, Any] = (
        {"q_freq": freq, "q_n_mechanisms": 1}
        if n_mech == 1
        else {"q_n_mechanisms": 3, "q_band": (5.0, 50.0)}
    )

    # 1. Pure 1-D P plane wave via frictionless x-walls (pml_width=[25, 25, 0, 0])
    nt_p, ny_p, nx_p = 1800, 420, 12
    sw_p = deepwave.wavelets.ricker(freq, nt_p, dt, 0.08, dtype=torch.float64).to(
        _DEVICE
    )
    sl_p = torch.tensor([[[80, ix] for ix in range(nx_p)]], device=_DEVICE)
    sa_p = sw_p.view(1, 1, nt_p).expand(1, nx_p, nt_p).contiguous()
    rl_p = torch.tensor([[[160, nx_p // 2], [280, nx_p // 2]]], device=_DEVICE)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with torch.no_grad():
            out_p = deepwave.viscoelastic(
                torch.full(
                    (ny_p, nx_p), float(lamb_v), device=_DEVICE, dtype=torch.float64
                ),
                torch.full(
                    (ny_p, nx_p), float(mu_v), device=_DEVICE, dtype=torch.float64
                ),
                torch.full(
                    (ny_p, nx_p), float(buoy_v), device=_DEVICE, dtype=torch.float64
                ),
                torch.full(
                    (ny_p, nx_p), float(qk_t), device=_DEVICE, dtype=torch.float64
                ),
                torch.full(
                    (ny_p, nx_p), float(qs_t), device=_DEVICE, dtype=torch.float64
                ),
                h,
                dt,
                source_amplitudes_y=sa_p,
                source_locations_y=sl_p,
                receiver_locations_y=rl_p,
                pml_width=[25, 25, 0, 0],
                pml_freq=freq,
                accuracy=4,
                backend="compiled",
                **q_kw,
            )
    tr_p = out_p.receiver_amplitudes_y[0].cpu().numpy()
    dist_p = 120 * h
    freqs_p = np.fft.rfftfreq(nt_p, dt)
    mask_p = (freqs_p >= 12.0) & (freqs_p <= 32.0)
    fb_p = freqs_p[mask_p]
    ratio_p = np.fft.rfft(tr_p[1])[mask_p] / np.fft.rfft(tr_p[0])[mask_p]
    alpha_p = -np.log(np.abs(ratio_p)) / dist_p
    kp_m = -np.unwrap(np.angle(ratio_p)) / dist_p
    kp_n = 2.0 * math.pi * fb_p / vp0
    kp_m += round(float(np.mean((kp_n - kp_m) * dist_p / (2.0 * math.pi)))) * (
        2.0 * math.pi / dist_p
    )
    vp_m = 2.0 * math.pi * fb_p / kp_m
    qp_m = math.pi * fb_p / (vp_m * alpha_p)
    mk_p = deepwave.attenuation.response(
        qk_t, torch.tensor(fb_p, dtype=torch.float64), **q_kw
    ).numpy()
    ms_p = deepwave.attenuation.response(
        qs_t, torch.tensor(fb_p, dtype=torch.float64), **q_kw
    ).numpy()
    k3d = float(lamb_v) + (2.0 / 3.0) * float(mu_v)
    m_p_ratio = (k3d * mk_p + (4.0 / 3.0) * float(mu_v) * ms_p) / (
        float(lamb_v) + 2.0 * float(mu_v)
    )
    vp_th, qp_th = _complex_modulus_to_v_and_q(m_p_ratio, vp0, fb_p)
    assert float(np.max(np.abs(vp_m - vp_th) / vp_th)) < 0.002
    assert float(np.max(np.abs(qp_m - qp_th) / qp_th)) < 0.01

    # 2. Pure-curl 2-D S-wave normalised against lossless (q = +inf) reference
    nt_s, ny_s, nx_s = 2200, 340, 140
    sw_s = deepwave.wavelets.ricker(freq, nt_s, dt, 0.08, dtype=torch.float64).to(
        _DEVICE
    )
    y0, cx = 50, nx_s // 2
    sl_x = torch.tensor([[[y0 + 1, cx], [y0 - 1, cx]]], device=_DEVICE)
    sa_x = torch.stack([sw_s, -sw_s], dim=0).unsqueeze(0)
    sl_y = torch.tensor([[[y0, cx + 1], [y0, cx - 1]]], device=_DEVICE)
    sa_y = torch.stack([-sw_s, sw_s], dim=0).unsqueeze(0)
    rl_s = torch.tensor([[[130, cx], [250, cx]]], device=_DEVICE)
    la_s = torch.full((ny_s, nx_s), float(lamb_v), device=_DEVICE, dtype=torch.float64)
    mu_s = torch.full((ny_s, nx_s), float(mu_v), device=_DEVICE, dtype=torch.float64)
    bu_s = torch.full((ny_s, nx_s), float(buoy_v), device=_DEVICE, dtype=torch.float64)
    q_inf = torch.full((ny_s, nx_s), float("inf"), device=_DEVICE, dtype=torch.float64)
    qk_s = torch.full((ny_s, nx_s), float(qk_t), device=_DEVICE, dtype=torch.float64)
    qs_s = torch.full((ny_s, nx_s), float(qs_t), device=_DEVICE, dtype=torch.float64)
    with torch.no_grad():
        o_ref = deepwave.viscoelastic(
            la_s,
            mu_s,
            bu_s,
            q_inf,
            q_inf,
            h,
            dt,
            q_freq=freq,
            source_amplitudes_x=sa_x,
            source_locations_x=sl_x,
            source_amplitudes_y=sa_y,
            source_locations_y=sl_y,
            receiver_locations_x=rl_s,
            pml_width=25,
            pml_freq=freq,
            accuracy=4,
            backend="compiled",
        )
        o_s = deepwave.viscoelastic(
            la_s,
            mu_s,
            bu_s,
            qk_s,
            qs_s,
            h,
            dt,
            source_amplitudes_x=sa_x,
            source_locations_x=sl_x,
            source_amplitudes_y=sa_y,
            source_locations_y=sl_y,
            receiver_locations_x=rl_s,
            pml_width=25,
            pml_freq=freq,
            accuracy=4,
            backend="compiled",
            **q_kw,
        )
    tr_ref = o_ref.receiver_amplitudes_x[0].cpu().numpy()
    tr_s = o_s.receiver_amplitudes_x[0].cpu().numpy()
    dist_s = 120 * h
    freqs_s = np.fft.rfftfreq(nt_s, dt)
    mask_s = (freqs_s >= 12.0) & (freqs_s <= 32.0)
    fb_s = freqs_s[mask_s]
    ratio_s = (np.fft.rfft(tr_s[1])[mask_s] / np.fft.rfft(tr_s[0])[mask_s]) / (
        np.fft.rfft(tr_ref[1])[mask_s] / np.fft.rfft(tr_ref[0])[mask_s]
    )
    alpha_s = -np.log(np.abs(ratio_s)) / dist_s
    ks_m = 2.0 * math.pi * fb_s / vs0 - np.unwrap(np.angle(ratio_s)) / dist_s
    vs_m = 2.0 * math.pi * fb_s / ks_m
    qs_m = math.pi * fb_s / (vs_m * alpha_s)
    ms_s = deepwave.attenuation.response(
        qs_t, torch.tensor(fb_s, dtype=torch.float64), **q_kw
    ).numpy()
    vs_th, qs_th = _complex_modulus_to_v_and_q(ms_s, vs0, fb_s)
    assert float(np.max(np.abs(vs_m - vs_th) / vs_th)) < 0.002
    assert float(np.max(np.abs(qs_m - qs_th) / qs_th)) < 0.01


# ---------------------------------------------------------------------------
# 4. Exact acoustic Fresnel normal reflection & transmission
# ---------------------------------------------------------------------------


def test_acoustic_normal_and_oblique_fresnel_reflection() -> None:
    """Acoustic normal (signed + and -) and 2-D oblique reflection match exact Fresnel.

    Uses ``nt=1800`` (1-D) and ``nt=800`` (2-D) so incident, reflected, and
    transmitted arrivals separate cleanly from the interface without wrap-around.
    Do not shrink ``nt`` or move the interface closer to the receiver.
    """
    # 1. Normal incidence with both positive (Z2 > Z1) and negative (Z2 < Z1)
    #    impedance contrasts — checks BOTH magnitude AND sign of R and T.
    dx, dt, nt = 2.0, 0.00025, 1800
    nx, iface = 500, 260
    freq, peak_t = 15.0, 0.08
    src_w = deepwave.wavelets.ricker(freq, nt, dt, peak_t, dtype=torch.float64)
    x_s, x_r_ref, x_r_tr = 140, 180, 320

    for v1, rho1, v2, rho2 in (
        (1500.0, 1000.0, 2400.0, 2200.0),  # Z2 > Z1 -> R > 0
        (2400.0, 2200.0, 1500.0, 1000.0),  # Z2 < Z1 -> R < 0
    ):
        r_exact = (rho2 * v2 - rho1 * v1) / (rho2 * v2 + rho1 * v1)
        t_exact = 2.0 * rho2 * v2 / (rho2 * v2 + rho1 * v1)
        v = torch.full((nx,), v1, device=_DEVICE, dtype=torch.float64)
        rho = torch.full((nx,), rho1, device=_DEVICE, dtype=torch.float64)
        v[iface:] = v2
        rho[iface:] = rho2

        with torch.no_grad():
            out_het = deepwave.acoustic(
                v,
                rho,
                dx,
                dt,
                source_amplitudes_volume_rate=src_w.to(_DEVICE).view(1, 1, nt),
                source_locations_volume_rate=torch.tensor([[[x_s]]], device=_DEVICE),
                receiver_locations_p=torch.tensor(
                    [[[x_r_ref], [x_r_tr]]], device=_DEVICE
                ),
                pml_width=40,
                pml_freq=freq,
                accuracy=4,
                backend="compiled",
            )
            out_hom = deepwave.acoustic(
                torch.full((nx,), v1, device=_DEVICE, dtype=torch.float64),
                torch.full((nx,), rho1, device=_DEVICE, dtype=torch.float64),
                dx,
                dt,
                source_amplitudes_volume_rate=src_w.to(_DEVICE).view(1, 1, nt),
                source_locations_volume_rate=torch.tensor([[[x_s]]], device=_DEVICE),
                receiver_locations_p=torch.tensor([[[x_r_ref]]], device=_DEVICE),
                pml_width=40,
                pml_freq=freq,
                accuracy=4,
                backend="compiled",
            )
        p_inc = out_hom.receiver_amplitudes_p[0, 0].cpu().numpy()
        p_refl = out_het.receiver_amplitudes_p[0, 0].cpu().numpy() - p_inc
        p_trans = out_het.receiver_amplitudes_p[0, 1].cpu().numpy()

        # Signed peak ratios (using the dominant-extremum sign of each pulse).
        a_inc = float(p_inc[int(np.argmax(np.abs(p_inc)))])
        a_ref = float(p_refl[int(np.argmax(np.abs(p_refl)))])
        a_tr = float(p_trans[int(np.argmax(np.abs(p_trans)))])
        r_meas = a_ref / a_inc
        t_meas = a_tr / a_inc
        assert abs(r_meas - r_exact) < 0.015, (
            f"Normal Fresnel R mismatch: measured={r_meas:+.4f}, exact={r_exact:+.4f}"
        )
        assert abs(t_meas - t_exact) < 0.015, (
            f"Normal Fresnel T mismatch: measured={t_meas:+.4f}, exact={t_exact:+.4f}"
        )

    # 2. 2-D oblique incidence (pre-critical angle theta1 = 25 deg):
    #    Compare reflected peak at an oblique receiver against the exact image
    #    distance in a homogeneous medium (which cancels 2-D 1/sqrt(r) spreading)
    #    to verify R(theta1) matches the oblique acoustic Fresnel formula.
    v1, rho1 = 1500.0, 1000.0
    v2, rho2 = 2200.0, 2000.0
    h2, dt2, nt2 = 4.0, 0.0005, 800
    ny2, nx2, iface_y = 180, 220, 110
    sy, sx = 60, 60
    # Specular reflection at theta1 = 25 deg hits (ry=60, rx=60 + 2*50*tan(25 deg))
    dx_cells = round(2 * (iface_y - sy) * math.tan(math.radians(25.0)))
    ry, rx = sy, sx + dx_cells
    theta1 = math.atan2(dx_cells, 2.0 * (iface_y - sy))
    sin_t2 = (v2 / v1) * math.sin(theta1)
    cos_t1 = math.cos(theta1)
    cos_t2 = math.sqrt(1.0 - sin_t2 * sin_t2)
    z1_eff = rho1 * v1 / cos_t1
    z2_eff = rho2 * v2 / cos_t2
    r_oblique_exact = (z2_eff - z1_eff) / (z2_eff + z1_eff)

    # Image receiver in the homogeneous medium sits at the exact specular path
    # length R_img = sqrt((2*(iface_y - sy))^2 + dx_cells^2) from the source.
    img_y = sy + 2 * (iface_y - sy)
    w2 = deepwave.wavelets.ricker(15.0, nt2, dt2, 0.08, dtype=torch.float64)
    v_2d = torch.full((ny2, nx2), v1, device=_DEVICE, dtype=torch.float64)
    rho_2d = torch.full((ny2, nx2), rho1, device=_DEVICE, dtype=torch.float64)
    v_2d[iface_y:, :] = v2
    rho_2d[iface_y:, :] = rho2
    with torch.no_grad():
        out_2d_het = deepwave.acoustic(
            v_2d,
            rho_2d,
            h2,
            dt2,
            source_amplitudes_volume_rate=w2.to(_DEVICE).view(1, 1, nt2),
            source_locations_volume_rate=torch.tensor([[[sy, sx]]], device=_DEVICE),
            receiver_locations_p=torch.tensor([[[ry, rx]]], device=_DEVICE),
            pml_width=24,
            pml_freq=15.0,
            accuracy=4,
            backend="compiled",
        )
        out_2d_hom = deepwave.acoustic(
            torch.full((ny2, nx2), v1, device=_DEVICE, dtype=torch.float64),
            torch.full((ny2, nx2), rho1, device=_DEVICE, dtype=torch.float64),
            h2,
            dt2,
            source_amplitudes_volume_rate=w2.to(_DEVICE).view(1, 1, nt2),
            source_locations_volume_rate=torch.tensor([[[sy, sx]]], device=_DEVICE),
            receiver_locations_p=torch.tensor(
                [[[ry, rx], [img_y, rx]]], device=_DEVICE
            ),
            pml_width=24,
            pml_freq=15.0,
            accuracy=4,
            backend="compiled",
        )
    p_refl_2d = (
        (
            out_2d_het.receiver_amplitudes_p[0, 0]
            - out_2d_hom.receiver_amplitudes_p[0, 0]
        )
        .cpu()
        .numpy()
    )
    p_img_2d = out_2d_hom.receiver_amplitudes_p[0, 1].cpu().numpy()
    a_ref2 = float(p_refl_2d[int(np.argmax(np.abs(p_refl_2d)))])
    a_img2 = float(p_img_2d[int(np.argmax(np.abs(p_img_2d)))])
    r_oblique_meas = a_ref2 / a_img2
    assert abs(r_oblique_meas - r_oblique_exact) < 0.05, (
        f"Oblique Fresnel R(theta={math.degrees(theta1):.1f} deg): "
        f"measured={r_oblique_meas:+.4f}, exact={r_oblique_exact:+.4f}"
    )


# ---------------------------------------------------------------------------
# 5. 3-D VTI Christoffel wavefront speeds (acoustic_vti & elastic_vti)
# ---------------------------------------------------------------------------


def test_vti_3d_christoffel_group_velocities() -> None:
    """3-D acoustic_vti and elastic_vti match exact Christoffel P, SV, SH speeds."""
    vp0, vs0, rho = 2400.0, 1200.0, 2200.0
    eps, delta, gamma = 0.25, 0.08, 0.20
    c11, c13, c33, c55, c66, buoy = deepwave.anisotropy.thomsen_to_cij(
        torch.tensor(vp0, dtype=torch.float64),
        torch.tensor(vs0, dtype=torch.float64),
        torch.tensor(rho, dtype=torch.float64),
        torch.tensor(eps, dtype=torch.float64),
        torch.tensor(delta, dtype=torch.float64),
        torch.tensor(gamma, dtype=torch.float64),
    )
    # Pseudo-acoustic VTI uses vs0 = 0 in thomsen_to_cij
    c11_a, c13_a, c33_a, _c55_a, _c66_a, buoy_a = deepwave.anisotropy.thomsen_to_cij(
        torch.tensor(vp0, dtype=torch.float64),
        torch.tensor(0.0, dtype=torch.float64),
        torch.tensor(rho, dtype=torch.float64),
        torch.tensor(eps, dtype=torch.float64),
        torch.tensor(delta, dtype=torch.float64),
    )
    h, dt, nt = 8.0, 0.0008, 460
    n, s0, o1, o2 = 82, 22, 16, 36  # dist = 160 m between r1 and r2
    freq, peak_t = 20.0, 0.06
    src_w = deepwave.wavelets.ricker(freq, nt, dt, peak_t, dtype=torch.float64).to(
        _DEVICE
    )

    def _fill(val: torch.Tensor) -> torch.Tensor:
        return torch.full((n, n, n), float(val), device=_DEVICE, dtype=torch.float64)

    # Standard Alkhalifah (2000) isotropic source region suppresses pseudo-S diamond
    zz, yy, xx = torch.meshgrid(
        torch.arange(n, device=_DEVICE),
        torch.arange(n, device=_DEVICE),
        torch.arange(n, device=_DEVICE),
        indexing="ij",
    )
    iso = ((zz - s0) ** 2 + (yy - s0) ** 2 + (xx - s0) ** 2) <= 9
    c33_av = _fill(c33_a)
    c11_av = torch.where(iso, c33_av, _fill(c11_a))
    c13_av = torch.where(iso, c33_av, _fill(c13_a))

    sl = torch.tensor([[[s0, s0, s0]]], device=_DEVICE)
    rl_zx = torch.tensor(
        [[[s0 + o1, s0, s0], [s0 + o2, s0, s0], [s0, s0, s0 + o1], [s0, s0, s0 + o2]]],
        device=_DEVICE,
    )
    rl_yx = torch.tensor(
        [[[s0, s0 + o1, s0], [s0, s0 + o2, s0], [s0, s0, s0 + o1], [s0, s0, s0 + o2]]],
        device=_DEVICE,
    )
    with torch.no_grad():
        out_ez = deepwave.elastic_vti(
            _fill(c11),
            _fill(c13),
            _fill(c33),
            _fill(c55),
            _fill(buoy),
            h,
            dt,
            c66=_fill(c66),
            source_amplitudes_z=src_w.view(1, 1, nt),
            source_locations_z=sl,
            receiver_locations_z=rl_zx,
            pml_width=12,
            pml_freq=freq,
            accuracy=4,
            backend="compiled",
        )
        out_ey = deepwave.elastic_vti(
            _fill(c11),
            _fill(c13),
            _fill(c33),
            _fill(c55),
            _fill(buoy),
            h,
            dt,
            c66=_fill(c66),
            source_amplitudes_y=src_w.view(1, 1, nt),
            source_locations_y=sl,
            receiver_locations_y=rl_yx,
            pml_width=12,
            pml_freq=freq,
            accuracy=4,
            backend="compiled",
        )
        out_av = deepwave.acoustic_vti(
            c11_av,
            c13_av,
            c33_av,
            _fill(buoy_a),
            h,
            dt,
            source_amplitudes_pressure_rate=src_w.view(1, 1, nt),
            source_locations_pressure_rate=sl,
            receiver_locations_p=rl_zx,
            pml_width=12,
            pml_freq=freq,
            accuracy=4,
            backend="compiled",
        )

    def _cc_speed(t1: torch.Tensor, t2: torch.Tensor, dist: float) -> float:
        a1, a2 = t1.cpu().numpy().ravel(), t2.cpu().numpy().ravel()
        cc = np.correlate(a2, a1, mode="full")
        k = int(np.argmax(cc))
        dk = (
            0.5 * (cc[k - 1] - cc[k + 1]) / (cc[k - 1] - 2.0 * cc[k] + cc[k + 1])
            if 0 < k < len(cc) - 1
            else 0.0
        )
        lag = (k + dk) - (len(a1) - 1)
        return dist / (lag * dt)

    dist = (o2 - o1) * h
    vp_horiz = vp0 * math.sqrt(1.0 + 2.0 * eps)
    vsh_horiz = vs0 * math.sqrt(1.0 + 2.0 * gamma)

    assert (
        abs(
            _cc_speed(
                out_ez.receiver_amplitudes_z[0, 0],
                out_ez.receiver_amplitudes_z[0, 1],
                dist,
            )
            - vp0
        )
        / vp0
        < 0.045
    )
    assert (
        abs(
            _cc_speed(
                out_ez.receiver_amplitudes_z[0, 2],
                out_ez.receiver_amplitudes_z[0, 3],
                dist,
            )
            - vs0
        )
        / vs0
        < 0.03
    )
    assert (
        abs(
            _cc_speed(
                out_ey.receiver_amplitudes_y[0, 0],
                out_ey.receiver_amplitudes_y[0, 1],
                dist,
            )
            - vp_horiz
        )
        / vp_horiz
        < 0.03
    )
    assert (
        abs(
            _cc_speed(
                out_ey.receiver_amplitudes_y[0, 2],
                out_ey.receiver_amplitudes_y[0, 3],
                dist,
            )
            - vsh_horiz
        )
        / vsh_horiz
        < 0.02
    )
    assert (
        abs(
            _cc_speed(
                out_av.receiver_amplitudes_p[0, 0],
                out_av.receiver_amplitudes_p[0, 1],
                dist,
            )
            - vp0
        )
        / vp0
        < 0.01
    )
    assert (
        abs(
            _cc_speed(
                out_av.receiver_amplitudes_p[0, 2],
                out_av.receiver_amplitudes_p[0, 3],
                dist,
            )
            - vp_horiz
        )
        / vp_horiz
        < 0.01
    )


# ---------------------------------------------------------------------------
# 6. Born linearised scattering radiation patterns
# ---------------------------------------------------------------------------


def test_born_scattering_radiation_patterns() -> None:
    """Acoustic Born dv is monopole; impedance-matched drho is exact cos(theta)."""
    v0, rho0 = 2000.0, 2000.0
    h, dt, nt = 5.0, 0.0005, 1100
    ny, nx = 180, 180
    cy, cx = ny // 2, nx // 2
    v = torch.full((ny, nx), v0, device=_DEVICE, dtype=torch.float64)
    rho = torch.full((ny, nx), rho0, device=_DEVICE, dtype=torch.float64)
    dv = torch.zeros_like(v)
    drho = torch.zeros_like(rho)
    dv[cy, cx] = 10.0

    freq, peak_t = 10.0, 0.14
    src_w = deepwave.wavelets.ricker(freq, nt, dt, peak_t, dtype=torch.float64)
    rad = 40
    sloc = torch.tensor([[[cy, cx - rad]]], device=_DEVICE)
    rloc = torch.tensor(
        [[[cy, cx + rad], [cy - rad, cx], [cy, cx - rad]]], device=_DEVICE
    )

    with torch.no_grad():
        out_dv = deepwave.acoustic_born(
            v,
            rho,
            h,
            dt,
            dv=dv,
            drho=drho,
            source_amplitudes_volume_rate=src_w.to(_DEVICE).view(1, 1, nt),
            source_locations_volume_rate=sloc,
            sc_receiver_locations_p=rloc,
            pml_width=20,
            pml_freq=freq,
            accuracy=4,
            backend="compiled",
        )
        drho_dip = torch.zeros_like(rho)
        dv_dip = torch.zeros_like(v)
        drho_dip[cy, cx] = 10.0
        dv_dip[cy, cx] = -0.5 * (v0 / rho0) * 10.0
        out_dip = deepwave.acoustic_born(
            v,
            rho,
            h,
            dt,
            dv=dv_dip,
            drho=drho_dip,
            source_amplitudes_volume_rate=src_w.to(_DEVICE).view(1, 1, nt),
            source_locations_volume_rate=sloc,
            sc_receiver_locations_p=rloc,
            pml_width=20,
            pml_freq=freq,
            accuracy=4,
            backend="compiled",
        )

    sc_dv = out_dv.sc_receiver_amplitudes_p[0].cpu().numpy()
    assert np.linalg.norm(sc_dv[0] - sc_dv[1]) / np.linalg.norm(sc_dv[0]) < 0.03
    assert np.linalg.norm(sc_dv[0] - sc_dv[2]) / np.linalg.norm(sc_dv[0]) < 0.03

    sc_dip = out_dip.sc_receiver_amplitudes_p[0].cpu().numpy()
    assert np.linalg.norm(sc_dip[1]) / np.linalg.norm(sc_dip[0]) < 0.02
    assert np.linalg.norm(sc_dip[0] + sc_dip[2]) / np.linalg.norm(sc_dip[0]) < 0.04


# ---------------------------------------------------------------------------
# 7. 3-D elastic free-surface Rayleigh wave speed
# ---------------------------------------------------------------------------


def test_elastic_3d_free_surface_rayleigh_wave() -> None:
    """3-D elastic vacuum free surface generates a Rayleigh wave at exact speed c_R."""
    vp, vs, rho = 3000.0, 1732.05, 2000.0
    c_r_exact = _rayleigh_speed(vp, vs)
    lamb_v, mu_v, buoy_v = deepwave.vpvsrho_to_lambmubuoyancy(
        torch.tensor(vp, dtype=torch.float64),
        torch.tensor(vs, dtype=torch.float64),
        torch.tensor(rho, dtype=torch.float64),
    )
    h, dt, nt = 6.0, 0.0006, 520
    z_surf = 6
    nz, ny, nx = 44, 52, 92
    lamb = torch.zeros((nz, ny, nx), device=_DEVICE, dtype=torch.float64)
    mu = torch.zeros((nz, ny, nx), device=_DEVICE, dtype=torch.float64)
    buoy = torch.zeros((nz, ny, nx), device=_DEVICE, dtype=torch.float64)
    lamb[z_surf:] = float(lamb_v)
    mu[z_surf:] = float(mu_v)
    buoy[z_surf:] = float(buoy_v)

    freq, peak_t = 12.0, 0.09
    src_w = deepwave.wavelets.ricker(freq, nt, dt, peak_t, dtype=torch.float64)
    y_c = ny // 2
    x_s, x_r1, x_r2 = 22, 48, 70
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with torch.no_grad():
            out = deepwave.elastic(
                lamb,
                mu,
                buoy,
                h,
                dt,
                source_amplitudes_z=src_w.to(_DEVICE).view(1, 1, nt),
                source_locations_z=torch.tensor([[[z_surf, y_c, x_s]]], device=_DEVICE),
                receiver_locations_z=torch.tensor(
                    [[[z_surf, y_c, x_r1], [z_surf, y_c, x_r2]]], device=_DEVICE
                ),
                pml_width=[0, 10, 10, 10, 10, 10],
                pml_freq=freq,
                accuracy=4,
                surface_method="pm",
                backend="compiled",
            )
    vz = out.receiver_amplitudes_z[0].cpu().numpy()
    cc = np.correlate(vz[1], vz[0], mode="full")
    lag = int(np.argmax(cc) - (nt - 1))
    c_r_meas = ((x_r2 - x_r1) * h) / (lag * dt)
    assert abs(c_r_meas - c_r_exact) / c_r_exact < 0.04
