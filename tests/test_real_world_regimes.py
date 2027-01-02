"""Real-world application regime tests: seismic, global, ultrasound, and DAS.

Verifies end-to-end physics, gradient non-vanishing, compiled-vs-eager parity,
and optimisation convergence across Deepwave's four primary user domains:

1. **Ultrasound & photoacoustics:** ``mm / us / MHz`` unit scaling in float32
   vs float64 (non-vanishing gradients), high-contrast skull+tissue
   ``viscoacoustic``/``elastic``, photoacoustic initial-pressure time-reversal
   imaging with ``dt < 0``, and 3-D ``bowl_element`` focusing.
2. **Exploration seismic:** marine OBN fluid-solid interface with free surface
   and Hicks interpolation (FWI gradient step reduces misfit); land elastic
   PM topography with M-PML and Born LSRTM gradient step reduces misfit.
3. **Global / crustal seismic:** double-couple / moment-tensor 4-lobe
   radiation pattern and gradient parity; core-mantle boundary (CMB)
   solid-over-fluid contrast in ``km / s / GPa`` units (float32 & float64).
4. **DAS (Distributed Acoustic Sensing):** 3-D curved/helical fibre geometry
   with heterogeneous ``elastic``, ``elastic_vti``, and ``viscoelastic``
   compiled-vs-eager gradient parity and 1-step DAS FWI misfit reduction on
   CPU & CUDA.
"""

from __future__ import annotations

import math
import warnings

import pytest
import torch

import deepwave

_DEVICES = ["cpu"] + (
    [pytest.param("cuda", marks=pytest.mark.gpu)] if torch.cuda.is_available() else []
)


# ---------------------------------------------------------------------------
# 1. Ultrasound & photoacoustic regimes
# ---------------------------------------------------------------------------


def test_ultrasound_mm_us_mhz_float32_gradients_and_skull_contrast() -> None:
    """Scaled ultrasound units (mm, us, MHz) keep float32 gradients non-vanishing."""
    # Soft tissue (1.5 mm/us, 1.0 g/cm^3, Q=100) + skull layer (3.2 mm/us, 1.9, Q=12).
    ny, nx = 28, 32
    dx = 0.2  # mm (200 um)
    dt = 0.015  # us (15 ns, CFL step_ratio == 1 even with unrelaxed skull speed)
    f0 = 1.0  # MHz (>= 7.5 grid cells per wavelength in soft tissue)
    nt = 210  # holds full 3-cycle tone burst (3 us = 200 samples) without truncation

    c = torch.full((ny, nx), 1.5, dtype=torch.float32)
    rho = torch.full((ny, nx), 1.0, dtype=torch.float32)
    q = torch.full((ny, nx), 100.0, dtype=torch.float32)
    c[10:15, :] = 3.2
    rho[10:15, :] = 1.9
    q[10:15, :] = 12.0

    src = deepwave.wavelets.tone_burst(
        f0, 3, nt=nt, dt=dt, peak_time=1.5 / f0, dtype=torch.float32
    ).reshape(1, 1, nt)
    sl = torch.tensor([[[6, 16]]])
    rl = torch.tensor([[[20, 12], [20, 16], [20, 20]]])

    c32 = c.clone().requires_grad_(True)
    rho32 = rho.clone().requires_grad_(True)
    q32 = q.clone().requires_grad_(True)
    out32 = deepwave.viscoacoustic(
        c32,
        rho32,
        q32,
        dx,
        dt,
        source_amplitudes_pressure_rate=src,
        source_locations_pressure_rate=sl,
        receiver_locations_p=rl,
        pml_width=6,
        pml_freq=f0,
        q_freq=f0,
        accuracy=4,
    )
    loss32 = out32.receiver_amplitudes_p.pow(2).sum()
    gc32, gr32, gq32 = torch.autograd.grad(loss32, (c32, rho32, q32))
    for name, g in (("c", gc32), ("rho", gr32), ("q", gq32)):
        assert torch.isfinite(g).all(), f"ultrasound {name} grad non-finite"
        assert g.abs().max().item() > 1e-12, f"ultrasound {name} grad underflowed"

    # Float64 compiled vs eager parity on the same transcranial skull model.
    grads: dict[str, tuple[torch.Tensor, ...]] = {}
    for bk in ("compiled", "eager"):
        c64 = c.double().requires_grad_(True)
        r64 = rho.double().requires_grad_(True)
        q64 = q.double().requires_grad_(True)
        out = deepwave.viscoacoustic(
            c64,
            r64,
            q64,
            dx,
            dt,
            source_amplitudes_pressure_rate=src.double(),
            source_locations_pressure_rate=sl,
            receiver_locations_p=rl,
            pml_width=6,
            pml_freq=f0,
            q_freq=f0,
            accuracy=4,
            backend=bk,
        )
        assert out.info.step_ratio == 1
        grads[bk] = torch.autograd.grad(
            out.receiver_amplitudes_p.pow(2).sum(), (c64, r64, q64)
        )
    from helpers import assert_strict_parity

    for idx, (gc, ge) in enumerate(zip(grads["compiled"], grads["eager"], strict=True)):
        assert_strict_parity(
            gc,
            ge,
            rtol=1e-11,
            require_nonzero=True,
            label=f"ultrasound_skull/grad[{idx}]",
        )


def test_photoacoustic_initial_pressure_and_negative_dt_time_reversal() -> None:
    """Photoacoustic pressure_0 forward + dt < 0 time-reversal refocuses on target."""
    ny, nx = 32, 32
    dx = 0.2  # mm
    dt = 0.04  # us
    nt = 55
    c = torch.full((ny, nx), 1.5, dtype=torch.float64)
    rho = torch.full((ny, nx), 1.0, dtype=torch.float64)

    # Smooth Gaussian optical absorber at (ty, tx) = (18, 16)
    yy, xx = torch.meshgrid(
        torch.arange(ny, dtype=torch.float64),
        torch.arange(nx, dtype=torch.float64),
        indexing="ij",
    )
    ty, tx = 18, 16
    p0_true = torch.exp(-0.5 * ((yy - ty) ** 2 + (xx - tx) ** 2) / 1.8**2)
    pw = 8
    p0_padded = torch.zeros((1, ny + 2 * pw, nx + 2 * pw), dtype=torch.float64)
    p0_padded[0, pw : pw + ny, pw : pw + nx] = p0_true

    # Ring of transducer sensors around the interior boundary
    sensor_coords = (
        [[4, j] for j in range(4, nx - 4, 2)]
        + [[ny - 5, j] for j in range(4, nx - 4, 2)]
        + [[i, 4] for i in range(6, ny - 6, 2)]
        + [[i, nx - 5] for i in range(6, ny - 6, 2)]
    )
    rl = torch.tensor([sensor_coords], dtype=torch.long)

    # Forward photoacoustic recording (verify compiled == eager + gradient wrt p0)
    p0_c = p0_padded.clone().requires_grad_(True)
    p0_e = p0_padded.clone().requires_grad_(True)
    out_c = deepwave.acoustic(
        c,
        rho,
        dx,
        dt,
        nt=nt,
        pressure_0=p0_c,
        receiver_locations_p=rl,
        pml_width=pw,
        pml_freq=1.0,
        origin=[0, 0],
        backend="compiled",
    )
    out_e = deepwave.acoustic(
        c,
        rho,
        dx,
        dt,
        nt=nt,
        pressure_0=p0_e,
        receiver_locations_p=rl,
        pml_width=pw,
        pml_freq=1.0,
        origin=[0, 0],
        backend="eager",
    )
    from helpers import assert_strict_parity

    assert_strict_parity(
        out_c.receiver_amplitudes_p,
        out_e.receiver_amplitudes_p,
        rtol=1e-11,
        require_nonzero=True,
        label="photoacoustic/rec",
    )
    (gp_c,) = torch.autograd.grad(out_c.receiver_amplitudes_p.pow(2).sum(), p0_c)
    (gp_e,) = torch.autograd.grad(out_e.receiver_amplitudes_p.pow(2).sum(), p0_e)
    assert_strict_parity(
        gp_c, gp_e, rtol=1e-11, require_nonzero=True, label="photoacoustic/gp0"
    )

    # Time-reversal imaging with negative dt: inject recorded traces backward in time
    rev_src = out_c.receiver_amplitudes_p.detach().flip(-1)
    tr_out = deepwave.acoustic(
        c,
        rho,
        dx,
        -dt,
        source_amplitudes_volume_rate=rev_src,
        source_locations_volume_rate=rl,
        pml_width=pw,
        pml_freq=1.0,
    )
    img = tr_out.pressure_0[0, pw : pw + ny, pw : pw + nx].abs()
    peak_flat = int(img.argmax().item())
    peak_y, peak_x = divmod(peak_flat, nx)
    assert abs(peak_y - ty) <= 2, (
        f"photoacoustic -dt TR peak_y={peak_y}, expected near {ty}"
    )
    assert abs(peak_x - tx) <= 2, (
        f"photoacoustic -dt TR peak_x={peak_x}, expected near {tx}"
    )


def test_ultrasound_3d_bowl_element_focusing() -> None:
    """3-D focused bowl transducer concentrates pressure energy at its focus."""
    nz, ny, nx = 22, 22, 22
    dx = 0.5  # mm
    dt = 0.1  # us
    f0 = 0.45  # MHz (>= 6.6 grid cells per wavelength at c=1.5 mm/us)
    nt = 80  # holds full 3-cycle burst (~67 samples) without truncation
    c = torch.full((nz, ny, nx), 1.5, dtype=torch.float32)

    # Concave bowl at z=4 focusing at (14, 11, 11)
    focus = (14.0, 11.0, 11.0)
    locs_pts, weights = deepwave.transducers.bowl_element(
        apex=(4.0, 11.0, 11.0),
        radius=10.0,
        diameter=8.0,
        focus=focus,
        spacing=1.0,
    )
    wavelet = deepwave.wavelets.tone_burst(
        f0, 3, nt=nt, dt=dt, peak_time=1.5 / f0, dtype=torch.float32
    )
    src_amps, src_locs = deepwave.transducers.element_source(
        wavelet, locs_pts, weights, n_shots=1
    )
    rl = torch.tensor([[[14, 11, 11], [14, 5, 11], [14, 17, 11]]], dtype=torch.long)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=deepwave.MigrationWarning)
        out = deepwave.scalar(
            c,
            dx,
            dt,
            source_amplitudes=src_amps,
            source_locations=src_locs,
            receiver_locations=rl,
            pml_width=5,
            pml_freq=f0,
            accuracy=4,
            location_interpolation="auto",
        )
    energy = out.receiver_amplitudes[0].pow(2).sum(dim=-1)
    assert energy[0] > 2.0 * energy[1], (
        f"3D bowl failed to focus: focus={energy[0]:.3e}, off={energy[1:].tolist()}"
    )
    assert energy[0] > 2.0 * energy[2], (
        f"3D bowl failed to focus: focus={energy[0]:.3e}, off={energy[1:].tolist()}"
    )


# ---------------------------------------------------------------------------
# 2. Exploration seismic regimes (marine OBN FWI & land PM + Born LSRTM)
# ---------------------------------------------------------------------------


def test_exploration_marine_obn_fluid_solid_fwi_step_reduces_misfit() -> None:
    """Marine OBN elastic (vacuum+IVM + water vs=0 + solid) FWI reduces misfit.

    Uses ``nt=160`` (``dt=0.001``, ``f0=15 Hz``, ``peak_time=0.06s``) so the
    incident pressure wave from the water layer traverses the seafloor into the
    buried anomaly, reflects off the vacuum free surface (ghost) and anomaly,
    and arrives cleanly at the seafloor OBN receivers. Do not shrink ``nt``.
    """
    ny, nx = 30, 30
    dx = 10.0
    dt = 0.001
    f0 = 15.0
    nt = 160
    vp_true = torch.full((ny, nx), 2400.0, dtype=torch.float64)
    vs_true = torch.full((ny, nx), 1300.0, dtype=torch.float64)
    rho_true = torch.full((ny, nx), 2100.0, dtype=torch.float64)
    # Top 4 rows vacuum (true IVM free surface), rows 4..12 water (vs == 0),
    # rows 12..30 solid with buried velocity anomaly.
    vp_true[:4, :] = 0.0
    vs_true[:4, :] = 0.0
    rho_true[:4, :] = 0.0
    vp_true[4:12, :] = 1500.0
    vs_true[4:12, :] = 0.0
    rho_true[4:12, :] = 1000.0
    vp_true[16:21, 12:18] = 2700.0

    vp_init = vp_true.clone()
    vp_init[16:21, 12:18] = 2400.0

    src = deepwave.wavelets.ricker(f0, nt, dt, 0.06, dtype=torch.float64).reshape(
        1, 1, nt
    )
    sl = torch.tensor([[[8.3, 15.2]]], dtype=torch.float64)
    # OBN receivers sitting on the seafloor (y = 12)
    rl = torch.tensor(
        [[[12.0, float(j)] for j in range(8, 23, 3)]], dtype=torch.float64
    )

    def _sim(vp_t: torch.Tensor) -> torch.Tensor:
        lamb, mu, buoy = deepwave.vpvsrho_to_lambmubuoyancy(vp_t, vs_true, rho_true)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=deepwave.MigrationWarning)
            out = deepwave.elastic(
                lamb,
                mu,
                buoy,
                dx,
                dt,
                source_amplitudes_pressure_rate=src * 1e6,
                source_locations_pressure_rate=sl,
                receiver_locations_p=rl,
                pml_width=[0, 6, 6, 6],
                pml_freq=f0,
                max_vel=4000.0,
                surface_method="ivm",
            )
        return out.receiver_amplitudes_p

    with torch.no_grad():
        obs = _sim(vp_true)

    vp_var = vp_init.clone().requires_grad_(True)
    pred0 = _sim(vp_var)
    loss0 = 0.5 * (pred0 - obs).pow(2).sum()
    assert loss0.item() > 1e-6
    (g_vp,) = torch.autograd.grad(loss0, vp_var)
    assert torch.isfinite(g_vp).all()
    assert g_vp.abs().max().item() > 0.0

    # Steepest-descent step (masked to solid subsurface) strictly reduces misfit.
    g_solid = g_vp.clone()
    g_solid[:12, :] = 0.0
    step = 10.0 / float(g_solid.abs().max().item())
    with torch.no_grad():
        loss1 = 0.5 * (_sim(vp_init - step * g_solid) - obs).pow(2).sum()
    assert loss1.item() < loss0.item(), (
        f"Marine OBN FWI step failed to reduce misfit: {loss1.item()} >= {loss0.item()}"
    )


def test_exploration_land_pm_topography_and_born_lsrtm() -> None:
    """Land elastic PM + M-PML gradient parity and acoustic_born LSRTM step."""
    # 1. Land elastic PM topography + M-PML compiled-vs-eager gradient parity.
    #    nt=24 with f0=35 Hz and peak_time=0.008 s puts the full wavelet peak
    #    cleanly inside [0, 0.024 s] so PM surface reflections are O(1).
    ny, nx = 20, 24
    dx, dt, f0, nt = 10.0, 0.001, 35.0, 24
    vp = torch.full((ny, nx), 2400.0, dtype=torch.float64)
    vs = torch.full((ny, nx), 1200.0, dtype=torch.float64)
    rho = torch.full((ny, nx), 2000.0, dtype=torch.float64)
    for j in range(nx):
        top = 4 + (j // 8)
        vp[:top, j] = vs[:top, j] = rho[:top, j] = 0.0
    l0, m0, b0 = deepwave.vpvsrho_to_lambmubuoyancy(vp, vs, rho)
    src = deepwave.wavelets.ricker(f0, nt, dt, 0.008, dtype=torch.float64).reshape(
        1, 1, nt
    )
    sl = torch.tensor([[[8, 12]]])
    rl = torch.tensor([[[6, 8], [7, 16]]])
    pm_grads: dict[str, tuple[torch.Tensor, ...]] = {}
    for bk in ("compiled", "eager"):
        lt, mt, bt = (t.clone().requires_grad_(True) for t in (l0, m0, b0))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            out = deepwave.elastic(
                lt,
                mt,
                bt,
                dx,
                dt,
                source_amplitudes_y=src,
                source_locations_y=sl,
                receiver_locations_y=rl,
                pml_width=[0, 4, 4, 4],
                pml_freq=f0,
                mpml_fraction=0.1,
                surface_method="pm",
                backend=bk,
            )
        pm_grads[bk] = torch.autograd.grad(
            out.receiver_amplitudes_y.pow(2).sum(), (lt, mt, bt)
        )
    from helpers import assert_strict_parity

    for idx, (gc, ge) in enumerate(
        zip(pm_grads["compiled"], pm_grads["eager"], strict=True)
    ):
        assert_strict_parity(
            gc, ge, rtol=1e-11, require_nonzero=True, label=f"pm_topo/grad[{idx}]"
        )

    # 2. Acoustic Born LSRTM: 1 gradient step on dv strictly reduces scattered misfit
    v_bg = torch.full((24, 24), 2000.0, dtype=torch.float64)
    rho_bg = torch.full((24, 24), 2000.0, dtype=torch.float64)
    dv_true = torch.zeros((24, 24), dtype=torch.float64)
    dv_true[14:17, 10:15] = 150.0
    src_b = deepwave.wavelets.ricker(
        20.0, 40, 0.001, 0.015, dtype=torch.float64
    ).reshape(1, 1, 40)
    sl_b = torch.tensor([[[6, 12]]])
    rl_b = torch.tensor([[[6, j] for j in range(6, 19, 3)]])
    with torch.no_grad():
        obs_sc = deepwave.acoustic_born(
            v_bg,
            rho_bg,
            10.0,
            0.001,
            dv=dv_true,
            source_amplitudes_volume_rate=src_b,
            source_locations_volume_rate=sl_b,
            sc_receiver_locations_p=rl_b,
            pml_width=5,
            pml_freq=20.0,
        ).sc_receiver_amplitudes_p
    dv_est = torch.zeros_like(dv_true, requires_grad=True)
    pred_sc = deepwave.acoustic_born(
        v_bg,
        rho_bg,
        10.0,
        0.001,
        dv=dv_est,
        source_amplitudes_volume_rate=src_b,
        source_locations_volume_rate=sl_b,
        sc_receiver_locations_p=rl_b,
        pml_width=5,
        pml_freq=20.0,
    ).sc_receiver_amplitudes_p
    loss0 = 0.5 * (pred_sc - obs_sc).pow(2).sum()
    (g_dv,) = torch.autograd.grad(loss0, dv_est)
    assert g_dv.abs().max().item() > 0.0
    # Exact optimal line step for linear Born operator: alpha = <g, g> / <F g, F g>
    with torch.no_grad():
        fg = deepwave.acoustic_born(
            v_bg,
            rho_bg,
            10.0,
            0.001,
            dv=g_dv,
            source_amplitudes_volume_rate=src_b,
            source_locations_volume_rate=sl_b,
            sc_receiver_locations_p=rl_b,
            pml_width=5,
            pml_freq=20.0,
        ).sc_receiver_amplitudes_p
        alpha = float((g_dv.pow(2).sum() / fg.pow(2).sum()).item())
        pred1 = deepwave.acoustic_born(
            v_bg,
            rho_bg,
            10.0,
            0.001,
            dv=-alpha * g_dv,
            source_amplitudes_volume_rate=src_b,
            source_locations_volume_rate=sl_b,
            sc_receiver_locations_p=rl_b,
            pml_width=5,
            pml_freq=20.0,
        ).sc_receiver_amplitudes_p
        loss1 = 0.5 * (pred1 - obs_sc).pow(2).sum()
    assert loss1.item() < 0.95 * loss0.item()


# ---------------------------------------------------------------------------
# 3. Global / crustal seismic regimes
# ---------------------------------------------------------------------------


def test_global_seismic_double_couple_radiation_and_cmb_contrast() -> None:
    """Double-couple 4-lobe radiation symmetry & CMB solid-over-fluid in km/s."""
    # 1. Pure double-couple moment tensor (M_yx = M_xy) via force-couple dipole
    #    pair in elastic media produces 4-lobe P-wave radiation: opposite-sign
    #    at +/-45 deg and nodal (~0) along the 0/90 deg axes.
    #    nt=120 (T=6.0 s) guarantees the f0=0.4 Hz Ricker peak (t_peak=3.75 s)
    #    reaches r=8 km at t ~ 5.08 s cleanly inside the record (do not shrink nt).
    ny, nx = 44, 44
    dx = 1.0  # km
    dt = 0.05  # s
    f0 = 0.4  # Hz
    nt = 120
    vp = torch.full((ny, nx), 6.0, dtype=torch.float64)  # km/s
    vs = torch.full((ny, nx), 3.5, dtype=torch.float64)
    rho = torch.full((ny, nx), 2.7, dtype=torch.float64)  # g/cm^3 -> GPa moduli
    lamb, mu, buoy = deepwave.vpvsrho_to_lambmubuoyancy(vp, vs, rho)

    cy, cx = ny // 2, nx // 2
    w = deepwave.wavelets.ricker(f0, nt, dt, 1.5 / f0, dtype=torch.float64)
    # Pure shear double-couple centred on (cy, cx). Deepwave's Hicks
    # interpolator automatically removes the component half-cell offset (0.5),
    # so placing fx at (cy +/- 1, cx) and fy at (cy, cx +/- 1) aligns the
    # couple centroid to exact (cy, cx) with symmetric nodal axes.
    sa_x = torch.stack([w, -w], dim=0).unsqueeze(0)
    sl_x = torch.tensor(
        [[[float(cy - 1), float(cx)], [float(cy + 1), float(cx)]]],
        dtype=torch.float64,
    )
    sa_y = torch.stack([w, -w], dim=0).unsqueeze(0)
    sl_y = torch.tensor(
        [[[float(cy), float(cx - 1)], [float(cy), float(cx + 1)]]],
        dtype=torch.float64,
    )
    r = 8
    d = round(r / math.sqrt(2.0))
    # 4 lobes at +45, +135, -135, -45 deg and 2 nodal points at 0, 90 deg
    rl = torch.tensor(
        [
            [
                [cy + d, cx + d],  # (+, +)
                [cy + d, cx - d],  # (+, -)
                [cy - d, cx - d],  # (-, -)
                [cy - d, cx + d],  # (-, +)
                [cy, cx + r],  # nodal x-axis
                [cy + r, cx],  # nodal y-axis
            ]
        ],
        dtype=torch.long,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=deepwave.MigrationWarning)
        out = deepwave.elastic(
            lamb,
            mu,
            buoy,
            dx,
            dt,
            source_amplitudes_x=sa_x,
            source_locations_x=sl_x,
            source_amplitudes_y=sa_y,
            source_locations_y=sl_y,
            receiver_locations_p=rl,
            pml_width=8,
            pml_freq=f0,
        )
    p = out.receiver_amplitudes_p[0]  # [6, nt]
    lobe_peak = float(p[0].abs().max().item())
    assert lobe_peak > 0.0
    # Opposite quadrants (+,+) and (-,-) have identical sign; adjacent (+,-) opposite.
    corr_same = float((p[0] * p[2]).sum() / (p[0].norm() * p[2].norm()))
    corr_opp = float((p[0] * p[1]).sum() / (p[0].norm() * p[1].norm()))
    assert corr_same > 0.99, f"Expected identical opposite lobes, corr={corr_same}"
    assert corr_opp < -0.99, f"Expected opposite adjacent lobes, corr={corr_opp}"
    # Nodal axes are much smaller than the 45-deg lobes.
    assert float(p[4].abs().max().item()) < 0.05 * lobe_peak
    assert float(p[5].abs().max().item()) < 0.05 * lobe_peak

    # 2. Core-mantle boundary (CMB) solid mantle over fluid outer core (vs=0)
    #    in km/s units: float32 & float64 compiled-vs-eager gradient parity.
    #    nt=30 (T=1.2 s) with f0=1.2 Hz, peak_time=0.4 s fits the full wavelet
    #    inside [0, 1.2 s] as it crosses the solid-fluid CMB at row 12.
    cmb_ny, cmb_nx = 24, 24
    vp_cmb = torch.full((cmb_ny, cmb_nx), 13.7, dtype=torch.float64)
    vs_cmb = torch.full((cmb_ny, cmb_nx), 7.2, dtype=torch.float64)
    rho_cmb = torch.full((cmb_ny, cmb_nx), 5.5, dtype=torch.float64)
    vp_cmb[12:, :] = 8.1
    vs_cmb[12:, :] = 0.0  # liquid outer core
    rho_cmb[12:, :] = 9.9
    l_c, m_c, b_c = deepwave.vpvsrho_to_lambmubuoyancy(vp_cmb, vs_cmb, rho_cmb)
    src_cmb = deepwave.wavelets.ricker(1.2, 30, 0.04, 0.4, dtype=torch.float64).reshape(
        1, 1, 30
    )
    sl_cmb = torch.tensor([[[8, 12]]])
    rl_cmb = torch.tensor([[[15, 12], [9, 15]]])

    grads = {}
    for bk in ("compiled", "eager"):
        lt, mt, bt = (t.clone().requires_grad_(True) for t in (l_c, m_c, b_c))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            o = deepwave.elastic(
                lt,
                mt,
                bt,
                2.0,
                0.04,
                source_amplitudes_y=src_cmb,
                source_locations_y=sl_cmb,
                receiver_locations_p=rl_cmb,
                pml_width=4,
                pml_freq=1.2,
                backend=bk,
            )
        grads[bk] = torch.autograd.grad(
            o.receiver_amplitudes_p.pow(2).sum(), (lt, mt, bt)
        )
    from helpers import assert_strict_parity

    for idx, (gc, ge) in enumerate(zip(grads["compiled"], grads["eager"], strict=True)):
        assert_strict_parity(
            gc, ge, rtol=1e-11, require_nonzero=True, label=f"cmb/grad[{idx}]"
        )

    # Also verify float32 CMB stays finite with non-vanishing gradients.
    lt32, mt32, bt32 = (t.float().requires_grad_(True) for t in (l_c, m_c, b_c))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        o32 = deepwave.elastic(
            lt32,
            mt32,
            bt32,
            2.0,
            0.04,
            source_amplitudes_y=src_cmb.float(),
            source_locations_y=sl_cmb,
            receiver_locations_p=rl_cmb,
            pml_width=4,
            pml_freq=1.2,
        )
    g32 = torch.autograd.grad(
        o32.receiver_amplitudes_p.pow(2).sum(), (lt32, mt32, bt32)
    )
    for g in g32:
        assert torch.isfinite(g).all()
        assert g.abs().max().item() > 1e-12


# ---------------------------------------------------------------------------
# 4. DAS (Distributed Acoustic Sensing): 3-D curved/helical, VTI/visco, FWI
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("prop", ["elastic", "elastic_vti", "viscoelastic"])
def test_das_3d_helical_fibre_compiled_vs_eager_gradient_parity(
    device: str, prop: str
) -> None:
    """3-D curved/helical DAS fibre gradients match eager across elastic/VTI/visco."""
    shape = (14, 14, 14)
    dx, dt, nt = 10.0, 0.0008, 8
    g = torch.Generator(device="cpu").manual_seed(900 + len(prop))

    # 3-D curved / helical fibre path inside the interior (float Hicks endpoints)
    theta = torch.linspace(0.0, 1.5, 4, dtype=torch.float64)
    centres = torch.stack(
        [
            5.0 + 1.2 * theta,
            7.0 + 1.5 * torch.cos(theta),
            7.0 + 1.5 * torch.sin(theta),
        ],
        dim=-1,
    ).to(device)
    gauge = 2.0
    p_locs, m_locs, tangents = deepwave.das.fiber_gauge_locations(
        centres, gauge_length=gauge * dx, grid_spacing=dx
    )
    n_ch = p_locs.shape[0]
    all_rl = torch.cat([p_locs, m_locs], dim=0).unsqueeze(0)

    src = torch.randn((1, 1, nt), generator=g, dtype=torch.float64).to(device) * 1e5
    sl = torch.tensor([[[7, 7, 7]]], dtype=torch.long, device=device)

    def _m(base: float, spread: float) -> torch.Tensor:
        return (base + spread * torch.rand(shape, generator=g, dtype=torch.float64)).to(
            device
        )

    if prop == "elastic":
        pos0 = [_m(2.0e9, 3e8), _m(1.0e9, 2e8), _m(4.5e-4, 5e-5)]
        extra: dict[str, object] = {}
    elif prop == "elastic_vti":
        pos0 = [
            _m(4.5e9, 4e8),
            _m(1.5e9, 2e8),
            _m(3.8e9, 3e8),
            _m(1.1e9, 1.5e8),
            _m(4.5e-4, 5e-5),
        ]
        extra = {"c66": _m(1.3e9, 1.5e8)}
    else:
        pos0 = [
            _m(2.0e9, 3e8),
            _m(1.0e9, 2e8),
            _m(4.5e-4, 5e-5),
            _m(30.0, 15.0),
            _m(22.0, 12.0),
        ]
        extra = {"q_freq": 10.0}

    fn = getattr(deepwave, prop)
    das_out: dict[str, torch.Tensor] = {}
    das_grads: dict[str, tuple[torch.Tensor, ...]] = {}
    for bk in ("compiled", "eager"):
        ms = [m.clone().requires_grad_(True) for m in pos0]
        ex = {
            k: (v.clone().requires_grad_(True) if isinstance(v, torch.Tensor) else v)
            for k, v in extra.items()
        }
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=deepwave.MigrationWarning)
            out = fn(
                *ms,
                dx,
                dt,
                source_amplitudes_z=src,
                source_locations_z=sl,
                receiver_locations_z=all_rl,
                receiver_locations_y=all_rl,
                receiver_locations_x=all_rl,
                pml_width=2,
                pml_freq=10.0,
                max_vel=4000.0,
                location_interpolation_halfwidth=2,
                backend=bk,
                **ex,
            )
        vp_dict = {
            "z": out.receiver_amplitudes_z[:, :n_ch, :],
            "y": out.receiver_amplitudes_y[:, :n_ch, :],
            "x": out.receiver_amplitudes_x[:, :n_ch, :],
        }
        vm_dict = {
            "z": out.receiver_amplitudes_z[:, n_ch:, :],
            "y": out.receiver_amplitudes_y[:, n_ch:, :],
            "x": out.receiver_amplitudes_x[:, n_ch:, :],
        }
        sr = deepwave.das.strain_rate_from_velocities(
            vp_dict, vm_dict, tangents, gauge_length=gauge * dx
        )
        das_out[bk] = sr.detach()
        targets = [*ms, *(v for v in ex.values() if isinstance(v, torch.Tensor))]
        das_grads[bk] = torch.autograd.grad(sr.pow(2).sum(), targets)

    from helpers import assert_strict_parity

    assert_strict_parity(
        das_out["compiled"],
        das_out["eager"],
        rtol=1e-11,
        require_nonzero=True,
        label=f"das_3d/{prop}/out",
    )
    for idx, (gc, ge) in enumerate(
        zip(das_grads["compiled"], das_grads["eager"], strict=True)
    ):
        assert_strict_parity(
            gc,
            ge,
            rtol=1e-11,
            require_nonzero=True,
            label=f"das_3d/{prop}/grad[{idx}]",
        )


@pytest.mark.parametrize("device", _DEVICES)
def test_das_2d_fwi_step_reduces_strain_rate_misfit(device: str) -> None:
    """End-to-end 2-D DAS FWI gradient step strictly reduces strain-rate misfit.

    Uses ``nt=140`` (``dt=0.001``, ``f0=20 Hz``, ``peak_time=0.05 s``) so the
    shear wave scatters off the ``vs`` anomaly and reaches the borehole DAS
    array cleanly inside ``[0, 0.14 s]`` (do not shrink ``nt``), and also checks
    time-integrated ``strain_from_velocities``.
    """
    dev = torch.device(device)
    ny, nx = 26, 26
    dx, dt, f0, nt = 10.0, 0.001, 20.0, 140
    vp_true = torch.full((ny, nx), 2400.0, dtype=torch.float64, device=dev)
    vs_true = torch.full((ny, nx), 1300.0, dtype=torch.float64, device=dev)
    rho = torch.full((ny, nx), 2100.0, dtype=torch.float64, device=dev)
    vs_true[14:18, 11:16] = 1550.0
    vs_init = torch.full((ny, nx), 1300.0, dtype=torch.float64, device=dev)

    # Vertical borehole DAS array along x = 18 (using Hicks sub-grid endpoints)
    centres = torch.tensor(
        [[float(y), 18.0] for y in range(7, 20, 3)], dtype=torch.float64, device=dev
    )
    p_locs, m_locs, tangents = deepwave.das.fiber_gauge_locations(
        centres, gauge_length=20.0, grid_spacing=dx
    )
    n_ch = p_locs.shape[0]
    all_rl = torch.cat([p_locs, m_locs], dim=0).unsqueeze(0)
    src = (
        deepwave.wavelets.ricker(f0, nt, dt, 0.05, dtype=torch.float64)
        .to(dev)
        .reshape(1, 1, nt)
        * 1e6
    )
    sl = torch.tensor([[[8, 8]]], device=dev)

    def _das_sim(vs_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        lamb, mu, buoy = deepwave.vpvsrho_to_lambmubuoyancy(vp_true, vs_t, rho)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=deepwave.MigrationWarning)
            out = deepwave.elastic(
                lamb,
                mu,
                buoy,
                dx,
                dt,
                source_amplitudes_y=src,
                source_locations_y=sl,
                receiver_locations_y=all_rl,
                receiver_locations_x=all_rl,
                pml_width=5,
                pml_freq=f0,
                max_vel=3000.0,
                location_interpolation_halfwidth=2,
            )
        vp_d = {
            "y": out.receiver_amplitudes_y[:, :n_ch, :],
            "x": out.receiver_amplitudes_x[:, :n_ch, :],
        }
        vm_d = {
            "y": out.receiver_amplitudes_y[:, n_ch:, :],
            "x": out.receiver_amplitudes_x[:, n_ch:, :],
        }
        sr = deepwave.das.strain_rate_from_velocities(
            vp_d, vm_d, tangents, gauge_length=20.0
        )
        # Time-integrated strain (differentiable through strain_rate_from_velocities)
        strain = torch.cumsum(sr, dim=-1) * dt
        return sr, strain

    with torch.no_grad():
        obs, obs_strain = _das_sim(vs_true)
    vs_var = vs_init.clone().requires_grad_(True)
    pred0, pred_strain0 = _das_sim(vs_var)
    loss0 = (
        0.5 * (pred0 - obs).pow(2).sum()
        + 0.5 * (pred_strain0 - obs_strain).pow(2).sum()
    )
    assert loss0.item() > 0.0
    (g_vs,) = torch.autograd.grad(loss0, vs_var)
    assert g_vs.abs().max().item() > 0.0
    g_max = float(g_vs.abs().max().item())
    improved = False
    with torch.no_grad():
        for step_m in (15.0, 3.0, 0.5):
            p1, ps1 = _das_sim(vs_init - (step_m / g_max) * g_vs)
            loss1 = (
                0.5 * (p1 - obs).pow(2).sum() + 0.5 * (ps1 - obs_strain).pow(2).sum()
            )
            if loss1.item() < loss0.item():
                improved = True
                break
    assert improved


# ---------------------------------------------------------------------------
# 5. Extended real-world regimes: salt/subsalt + 3D survey + bf16 + misfits,
#    global teleseismic (4-layer Earth over 1,000 steps), solid-plate NDT +
#    3-D transcranial TR, and surface Rayleigh / helical DAS inversion
# ---------------------------------------------------------------------------


def test_exploration_salt_subsalt_visco_misfits_and_3d_survey_bf16() -> None:
    """Subsalt viscoelastic FWI reduces envelope & NCC misfits; 3D survey+bf16 works.

    Uses ``nt=100`` (``dt=0.001``) on a ``28x32`` salt/subsalt grid so the
    15 Hz Ricker wavelet traverses the 4,500 m/s salt body, reflects off the
    subsalt target, and returns to the surface array (do not shrink ``nt``).
    """
    # 1. 2-D salt body (vp=4500, Q=200) over subsalt target in attenuating
    #    sediment (vp=2200, Q=30): verify gradient steps reduce BOTH envelope
    #    and normalised cross-correlation misfits.
    #    nt=150 (T=0.15 s) with f0=22 Hz, peak_time=0.045 s puts the wavelet
    #    peak well before T so the full subsalt reflection returns to y=5.
    ny, nx, nt = 28, 32, 150
    dx, dt, f0 = 10.0, 0.001, 22.0
    vp_true = torch.full((ny, nx), 2200.0, dtype=torch.float64)
    vs_true = torch.full((ny, nx), 1100.0, dtype=torch.float64)
    rho = torch.full((ny, nx), 2100.0, dtype=torch.float64)
    qk = torch.full((ny, nx), 35.0, dtype=torch.float64)
    qs = torch.full((ny, nx), 25.0, dtype=torch.float64)
    # High-velocity salt dome
    vp_true[9:15, 8:24] = 4500.0
    vs_true[9:15, 8:24] = 2500.0
    rho[9:15, 8:24] = 2200.0
    qk[9:15, 8:24] = 200.0
    qs[9:15, 8:24] = 200.0
    # Subsalt reservoir anomaly
    vp_true[18:22, 12:20] = 2550.0
    vp_init = vp_true.clone()
    vp_init[18:22, 12:20] = 2200.0

    src = (
        deepwave.wavelets.ricker(f0, nt, dt, 0.045, dtype=torch.float64).reshape(
            1, 1, nt
        )
        * 1e6
    )
    sl = torch.tensor([[[5, 16]]])
    rl = torch.tensor([[[5, j] for j in range(6, 27, 4)]])

    def _sim_ve(vp_t: torch.Tensor) -> torch.Tensor:
        la, mu, bu = deepwave.vpvsrho_to_lambmubuoyancy(vp_t, vs_true, rho)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            return deepwave.viscoelastic(
                la,
                mu,
                bu,
                qk,
                qs,
                dx,
                dt,
                q_freq=f0,
                source_amplitudes_pressure_rate=src,
                source_locations_pressure_rate=sl,
                receiver_locations_p=rl,
                pml_width=6,
                pml_freq=f0,
                max_vel=5200.0,
            ).receiver_amplitudes_p

    with torch.no_grad():
        obs = _sim_ve(vp_true)

    for misfit_name, misfit_fn in (
        ("envelope", deepwave.misfits.envelope),
        ("ncc", deepwave.misfits.normalised_cross_correlation),
    ):
        vp_var = vp_init.clone().requires_grad_(True)
        loss0 = misfit_fn(_sim_ve(vp_var), obs)
        assert torch.isfinite(loss0)
        assert loss0.item() > 0.0
        (g_vp,) = torch.autograd.grad(loss0, vp_var)
        assert torch.isfinite(g_vp).all()
        assert g_vp.abs().max().item() > 0.0
        g_max = float(g_vp.abs().max().item())
        improved = False
        loss1 = loss0
        with torch.no_grad():
            # Backtracking line search avoids overshooting narrow NCC valleys.
            for step_m in (15.0, 3.0, 0.5, 0.1):
                loss1 = misfit_fn(_sim_ve(vp_init - (step_m / g_max) * g_vp), obs)
                if loss1.item() < loss0.item():
                    improved = True
                    break
        assert improved, (
            f"Subsalt {misfit_name} FWI step failed: {loss1.item()} >= {loss0.item()}"
        )

    # 2. Compact 3-D multi-shot deepwave.survey() + Storage(dtype=bfloat16) FWI step
    n3 = 16
    nt3 = 40  # enough for 3-D reflected arrival from buried anomaly
    v3_true = torch.full((n3, n3, n3), 2000.0, dtype=torch.float32)
    v3_true[9:12, 6:10, 6:10] = 2400.0
    v3_init = torch.full((n3, n3, n3), 2000.0, dtype=torch.float32)
    src3 = (
        deepwave.wavelets.ricker(15.0, nt3, 0.002, 0.03, dtype=torch.float32)
        .reshape(1, 1, nt3)
        .repeat(2, 1, 1)
    )
    sl3 = torch.tensor([[[4, 6, 8]], [[4, 10, 8]]])
    rl3 = torch.tensor([[[4, 8, 6], [4, 8, 10]], [[4, 8, 6], [4, 8, 10]]])
    st_bf = deepwave.Storage(mode="device", dtype=torch.bfloat16)

    def _sim_3d(vt: torch.Tensor) -> torch.Tensor:
        return deepwave.survey(
            deepwave.scalar,
            vt,
            10.0,
            0.002,
            source_amplitudes=src3,
            source_locations=sl3,
            receiver_locations=rl3,
            pml_width=4,
            pml_freq=15.0,
            max_vel=2600.0,
            max_shots_per_batch=1,
            storage=st_bf,
        ).receiver_amplitudes

    with torch.no_grad():
        obs3 = _sim_3d(v3_true)
    v3_var = v3_init.clone().requires_grad_(True)
    loss3_0 = 0.5 * (_sim_3d(v3_var) - obs3).pow(2).sum()
    (g3,) = torch.autograd.grad(loss3_0, v3_var)
    assert torch.isfinite(g3).all()
    assert g3.abs().max().item() > 0.0
    g3_max = float(g3.abs().max().item())
    improved3 = False
    loss3_1 = loss3_0
    with torch.no_grad():
        for step_m in (30.0, 5.0, 1.0, 0.2):
            loss3_1 = (
                0.5 * (_sim_3d(v3_init - (step_m / g3_max) * g3) - obs3).pow(2).sum()
            )
            if loss3_1.item() < loss3_0.item():
                improved3 = True
                break
    assert improved3, (
        f"3D survey+bf16 FWI step failed: {loss3_1.item()} >= {loss3_0.item()}"
    )


@pytest.mark.parametrize(
    "device",
    ["cpu"]
    + (
        [pytest.param("cuda", marks=pytest.mark.gpu)]
        if torch.cuda.is_available()
        else []
    ),
)
def test_global_teleseismic_four_layer_earth_long_time_and_grad(device: str) -> None:
    """Global teleseismic 4-layer Earth (crust-mantle-liquid outer-solid inner core).

    Uses realistic teleseismic units (``dx=15 km``, ``f0=0.04 Hz``,
    ``dt=0.4 s``) over ``nt=1000`` steps (400 s of propagation across all 4
    Earth layers including the fluid outer core ``vs=0`` and attenuating mantle
    via ``qpqs_to_qkqs``). Do not shrink ``nt`` below 800.
    """
    dev = torch.device(device)
    ny, nx = 48, 48
    dx = 15.0  # km
    dt = 0.4  # s
    f0 = 0.04  # Hz (25 s teleseismic period; >= 8 cells/wavelength in crust)
    nt = 1000  # 400 s teleseismic record

    vp = torch.full((ny, nx), 6.2, dtype=torch.float32, device=dev)
    vs = torch.full((ny, nx), 3.5, dtype=torch.float32, device=dev)
    rho = torch.full((ny, nx), 2.8, dtype=torch.float32, device=dev)
    qp = torch.full((ny, nx), 500.0, dtype=torch.float32, device=dev)
    qs = torch.full((ny, nx), 300.0, dtype=torch.float32, device=dev)
    # Attenuating mantle (rows 10..26)
    vp[10:26, :] = 11.0
    vs[10:26, :] = 6.0
    rho[10:26, :] = 4.5
    qp[10:26, :] = 200.0
    qs[10:26, :] = 120.0
    # Liquid outer core (rows 26..36, vs == 0 -> pure bulk attenuation Q_s = inf)
    vp[26:36, :] = 8.5
    vs[26:36, :] = 0.0
    rho[26:36, :] = 10.5
    # Solid inner core (rows 36..48)
    vp[36:, :] = 11.1
    vs[36:, :] = 3.6
    rho[36:, :] = 12.8
    qp[36:, :] = 400.0
    qs[36:, :] = 100.0

    # Compute passive (Q_K, Q_S) on solid layers; set Q_K=1000, Q_S=+inf in fluid core.
    solid = vs > 0.0
    qk = torch.full((ny, nx), 1000.0, dtype=torch.float32, device=dev)
    qs_out = torch.full((ny, nx), float("inf"), dtype=torch.float32, device=dev)
    qk_s, qs_s = deepwave.attenuation.qpqs_to_qkqs(
        vp[solid], vs[solid], qp[solid], qs[solid]
    )
    qk[solid] = qk_s
    qs_out[solid] = qs_s
    la, mu, bu = deepwave.vpvsrho_to_lambmubuoyancy(vp, vs, rho)

    src = deepwave.wavelets.ricker(f0, nt, dt, 1.5 / f0, dtype=torch.float32).to(dev)
    sl = torch.tensor([[[8, 24]]], device=dev)
    rl = torch.tensor([[[8, 12], [8, 36], [30, 24]]], device=dev)
    with warnings.catch_warnings(), torch.no_grad():
        warnings.simplefilter("ignore", UserWarning)
        out = deepwave.viscoelastic(
            la,
            mu,
            bu,
            qk,
            qs_out,
            dx,
            dt,
            q_freq=f0,
            source_amplitudes_y=src.view(1, 1, nt),
            source_locations_y=sl,
            receiver_locations_y=rl,
            pml_width=[0, 8, 8, 8],
            boundary=["rigid", "pml", "pml", "pml"],
            pml_freq=f0,
            mpml_fraction=0.1,
            backend="compiled",
        )
    rec = out.receiver_amplitudes_y
    assert torch.isfinite(rec).all()
    e_early = float(rec[..., 40:400].double().square().mean().item())
    e_late = float(rec[..., 750:1000].double().square().mean().item())
    assert e_early > 0.0
    assert e_late / e_early < 0.5, (
        f"Teleseismic late/early ratio {e_late / e_early:.3e}"
    )

    # Verify finite non-zero gradients across the solid+fluid CMB+ICB interface,
    # including Q_K and Q_S gradients (where Q_S == +inf in the liquid outer core
    # must have exact zero gradient while solid mantle Q_S has non-zero gradient)
    # and a stress-free top surface (boundary="free" via vacuum top layer / PM).
    la_g, mu_g, bu_g, qk_g, qs_g = (
        t.detach().clone().requires_grad_(True) for t in (la, mu, bu, qk, qs_out)
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        out_g = deepwave.viscoelastic(
            la_g,
            mu_g,
            bu_g,
            qk_g,
            qs_g,
            dx,
            dt,
            q_freq=f0,
            source_amplitudes_y=src[:180].view(1, 1, 180),
            source_locations_y=sl,
            receiver_locations_y=rl,
            pml_width=[0, 8, 8, 8],
            boundary=["rigid", "pml", "pml", "pml"],
            pml_freq=f0,
            mpml_fraction=0.1,
        )
    grads = torch.autograd.grad(
        out_g.receiver_amplitudes_y.pow(2).sum(), (la_g, mu_g, bu_g, qk_g, qs_g)
    )
    for g in grads:
        assert torch.isfinite(g).all()
        assert g.abs().max().item() > 0.0
    # Liquid outer core has Q_S = +inf (lossless shear); its dLoss/dQ_S must be
    # identically zero (not NaN) while solid mantle Q_S gradient is non-zero.
    assert torch.all(grads[4][26:36, :] == 0.0)
    assert grads[4][10:26, :].abs().max().item() > 0.0

    # Also verify stress-free top surface (vacuum top + IVM on fluid+solid Earth)
    vp_fs = vp.clone()
    vs_fs = vs.clone()
    rho_fs = rho.clone()
    vp_fs[:3, :] = vs_fs[:3, :] = rho_fs[:3, :] = 0.0
    la_fs, mu_fs, bu_fs = deepwave.vpvsrho_to_lambmubuoyancy(vp_fs, vs_fs, rho_fs)
    with warnings.catch_warnings(), torch.no_grad():
        warnings.simplefilter("ignore", UserWarning)
        out_fs = deepwave.elastic(
            la_fs,
            mu_fs,
            bu_fs,
            dx,
            dt,
            source_amplitudes_y=src[:180].view(1, 1, 180),
            source_locations_y=sl,
            receiver_locations_y=rl,
            pml_width=[0, 8, 8, 8],
            pml_freq=f0,
            mpml_fraction=0.1,
            surface_method="ivm",
        )
    assert torch.isfinite(out_fs.receiver_amplitudes_y).all()
    assert out_fs.receiver_amplitudes_y.abs().max().item() > 0.0


def test_ndt_solid_plate_phased_array_and_3d_transcranial_tr() -> None:
    """NDT phased-array steel-plate steering and 3-D transcranial bowl + -dt TR."""
    # 1. NDT steel plate (vp=5.9, vs=3.2 mm/us, rho=7.8 g/cm^3) with vacuum top
    #    (surface_method="pm") and phased-array focusing via linear_element +
    #    delays_to_focus + apply_delays.
    ny, nx, nt = 36, 44, 140
    dx, dt, f0 = 0.25, 0.015, 2.0  # mm, us, MHz (lambda_s = 1.6 mm = 6.4 cells)
    vp = torch.full((ny, nx), 5.9, dtype=torch.float32)
    vs = torch.full((ny, nx), 3.2, dtype=torch.float32)
    rho = torch.full((ny, nx), 7.8, dtype=torch.float32)
    # Air above plate (vacuum)
    vp[:5, :] = vs[:5, :] = rho[:5, :] = 0.0
    la, mu, bu = deepwave.vpvsrho_to_lambmubuoyancy(vp, vs, rho)

    pts, weights = deepwave.transducers.line_element(
        centre=(6.0, 22.0), direction=(0.0, 1.0), length=16.0, spacing=1.0
    )
    focus = (20.0, 22.0)
    delays = deepwave.transducers.delays_to_focus(pts, focus, c=5.9 / dx)
    w = deepwave.wavelets.tone_burst(
        f0, 3, nt=nt, dt=dt, peak_time=1.5 / f0, dtype=torch.float32
    )
    delayed = deepwave.transducers.apply_delays(w, delays, dt=dt)
    src_amps = (delayed * weights[:, None]).unsqueeze(0)
    src_locs = pts.unsqueeze(0)
    rl = torch.tensor([[[20, 22], [20, 10], [20, 34]]], dtype=torch.long)

    la_g = la.clone().requires_grad_(True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=deepwave.MigrationWarning)
        out_ndt = deepwave.elastic(
            la_g,
            mu,
            bu,
            dx,
            dt,
            source_amplitudes_y=src_amps,
            source_locations_y=src_locs,
            receiver_locations_y=rl,
            pml_width=[0, 6, 6, 6],
            pml_freq=f0,
            surface_method="pm",
            location_interpolation="auto",
        )
    energy_ndt = out_ndt.receiver_amplitudes_y[0].pow(2).sum(dim=-1)
    assert energy_ndt[0] > 1.5 * energy_ndt[1], (
        f"NDT phased array failed to focus: {energy_ndt.tolist()}"
    )
    assert energy_ndt[0] > 1.5 * energy_ndt[2]
    (g_la,) = torch.autograd.grad(energy_ndt.sum(), la_g)
    assert torch.isfinite(g_la).all()
    assert g_la.abs().max().item() > 0.0

    # 2. 3-D transcranial ultrasound: bowl_element transmitting through a skull
    #    layer (c=3.2 mm/us) + dt < 0 time-reversal refocusing on the target.
    n3 = 20
    dx3, dt3, f03, nt3 = 0.5, 0.05, 0.5, 90
    c3 = torch.full((n3, n3, n3), 1.5, dtype=torch.float32)
    rho3 = torch.full((n3, n3, n3), 1.0, dtype=torch.float32)
    c3[6:9, :, :] = 3.2  # skull bone layer
    rho3[6:9, :, :] = 1.9
    target = (14, 10, 10)
    # Forward from point target inside brain -> record on 3-D skull-exterior bowl
    bowl_pts, _ = deepwave.transducers.bowl_element(
        apex=(3.0, 10.0, 10.0), radius=10.0, diameter=8.0, focus=target, spacing=1.5
    )
    w3 = deepwave.wavelets.tone_burst(
        f03, 2, nt=nt3, dt=dt3, peak_time=1.0 / f03, dtype=torch.float32
    ).reshape(1, 1, nt3)
    with warnings.catch_warnings(), torch.no_grad():
        warnings.simplefilter("ignore", category=deepwave.MigrationWarning)
        fwd3 = deepwave.acoustic(
            c3,
            rho3,
            dx3,
            dt3,
            source_amplitudes_volume_rate=w3,
            source_locations_volume_rate=torch.tensor([[list(target)]]),
            receiver_locations_p=bowl_pts.unsqueeze(0),
            pml_width=4,
            pml_freq=f03,
            location_interpolation="auto",
        )
        # Time-reversal with dt < 0 back through the same aberrating skull layer
        tr3 = deepwave.acoustic(
            c3,
            rho3,
            dx3,
            -dt3,
            source_amplitudes_volume_rate=fwd3.receiver_amplitudes_p.flip(-1),
            source_locations_volume_rate=bowl_pts.unsqueeze(0),
            receiver_locations_p=torch.tensor(
                [[list(target), [14, 5, 10], [14, 15, 10]]]
            ),
            pml_width=4,
            pml_freq=f03,
            location_interpolation="auto",
        )
    e_tr = tr3.receiver_amplitudes_p[0].pow(2).sum(dim=-1)
    assert torch.isfinite(e_tr).all()
    assert e_tr[0] > 1.5 * e_tr[1], (
        f"3D transcranial -dt TR failed to refocus (side 1): {e_tr.tolist()}"
    )
    assert e_tr[0] > 1.5 * e_tr[2], (
        f"3D transcranial -dt TR failed to refocus (side 2): {e_tr.tolist()}"
    )


def test_das_surface_rayleigh_and_differentiable_helical_gauge_inversion() -> None:
    """Horizontal surface Rayleigh DAS parity + helical/gauge_average FWI step."""
    from helpers import assert_strict_parity

    # 1. Surface horizontal DAS cable near an elastic PM free surface recording
    #    Rayleigh waves: verify compiled vs eager float64 gradient parity.
    #    nt=24 with f0=35 Hz, peak_time=0.008 s puts the full wavelet peak
    #    inside [0, 0.024 s] so surface Rayleigh waves span the horizontal array.
    ny, nx, nt = 20, 28, 24
    dx, dt, f0 = 10.0, 0.001, 35.0
    vp = torch.full((ny, nx), 2200.0, dtype=torch.float64)
    vs = torch.full((ny, nx), 1100.0, dtype=torch.float64)
    rho = torch.full((ny, nx), 2000.0, dtype=torch.float64)
    vp[:3, :] = vs[:3, :] = rho[:3, :] = 0.0  # vacuum above free surface (row 3)
    la0, mu0, bu0 = deepwave.vpvsrho_to_lambmubuoyancy(vp, vs, rho)

    # Horizontal surface fibre at y = 4.0 (just below free surface at y = 3)
    centres = torch.tensor(
        [[4.0, float(x)] for x in range(10, 21, 2)], dtype=torch.float64
    )
    p_l, m_l, tang = deepwave.das.fiber_gauge_locations(
        centres, gauge_length=20.0, grid_spacing=dx
    )
    n_ch = p_l.shape[0]
    all_rl = torch.cat([p_l, m_l], dim=0).unsqueeze(0)
    src = (
        deepwave.wavelets.ricker(f0, nt, dt, 0.008, dtype=torch.float64).reshape(
            1, 1, nt
        )
        * 1e6
    )
    sl = torch.tensor([[[4, 7]]])

    das_grads: dict[str, tuple[torch.Tensor, ...]] = {}
    for bk in ("compiled", "eager"):
        lt, mt, bt = (t.clone().requires_grad_(True) for t in (la0, mu0, bu0))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            out = deepwave.elastic(
                lt,
                mt,
                bt,
                dx,
                dt,
                source_amplitudes_y=src,
                source_locations_y=sl,
                receiver_locations_y=all_rl,
                receiver_locations_x=all_rl,
                pml_width=[0, 4, 4, 4],
                pml_freq=f0,
                surface_method="pm",
                location_interpolation_halfwidth=2,
                backend=bk,
            )
        sr = deepwave.das.strain_rate_from_velocities(
            {
                "y": out.receiver_amplitudes_y[:, :n_ch, :],
                "x": out.receiver_amplitudes_x[:, :n_ch, :],
            },
            {
                "y": out.receiver_amplitudes_y[:, n_ch:, :],
                "x": out.receiver_amplitudes_x[:, n_ch:, :],
            },
            tang,
            gauge_length=20.0,
        )
        das_grads[bk] = torch.autograd.grad(sr.pow(2).sum(), (lt, mt, bt))
    for idx, (gc, ge) in enumerate(
        zip(das_grads["compiled"], das_grads["eager"], strict=True)
    ):
        assert_strict_parity(
            gc, ge, rtol=1e-11, require_nonzero=True, label=f"surface_das/g[{idx}]"
        )

    # 2. End-to-end differentiable helical_fiber_response + gauge_average FWI step
    ny2, nx2, nt2 = 24, 24, 40
    vp2 = torch.full((ny2, nx2), 2400.0, dtype=torch.float64)
    vs2_true = torch.full((ny2, nx2), 1300.0, dtype=torch.float64)
    vs2_true[12:16, 10:15] = 1550.0
    vs2_init = torch.full((ny2, nx2), 1300.0, dtype=torch.float64)
    rho2 = torch.full((ny2, nx2), 2100.0, dtype=torch.float64)
    src2 = (
        deepwave.wavelets.ricker(15.0, nt2, 0.001, 0.015, dtype=torch.float64).reshape(
            1, 1, nt2
        )
        * 1e6
    )
    sl2 = torch.tensor([[[7, 7]]])
    # Fine axial & transverse receiver points along vertical borehole x = 16
    ch_locs = torch.tensor([[[y, 16] for y in range(6, 18)]], dtype=torch.long)
    ch_locs_dx = torch.tensor([[[y, 17] for y in range(6, 18)]], dtype=torch.long)
    all_r2 = torch.cat([ch_locs, ch_locs_dx], dim=1)
    n_c2 = ch_locs.shape[1]

    def _helical_sim(vs_t: torch.Tensor) -> torch.Tensor:
        la, mu, bu = deepwave.vpvsrho_to_lambmubuoyancy(vp2, vs_t, rho2)
        out = deepwave.elastic(
            la,
            mu,
            bu,
            dx,
            0.001,
            source_amplitudes_y=src2,
            source_locations_y=sl2,
            receiver_locations_y=all_r2,
            receiver_locations_x=all_r2,
            pml_width=5,
            pml_freq=15.0,
            max_vel=3000.0,
        )
        vy_a = out.receiver_amplitudes_y[:, :n_c2, :]
        vx_a = out.receiver_amplitudes_x[:, :n_c2, :]
        vx_b = out.receiver_amplitudes_x[:, n_c2:, :]
        # Axial strain rate d(vy)/dy and broadside strain rate d(vx)/dx
        e_axial = (vy_a[:, 1:, :] - vy_a[:, :-1, :]) / dx
        e_broad = (vx_b[:, :-1, :] - vx_a[:, :-1, :]) / dx
        helical = deepwave.das.helical_fiber_response(
            e_axial, [e_broad], wrap_angle=math.radians(30.0)
        )
        return deepwave.das.gauge_average(
            helical, gauge_length=20.0, channel_spacing=dx, dim=1
        )

    with torch.no_grad():
        obs_h = _helical_sim(vs2_true)
    vs_var = vs2_init.clone().requires_grad_(True)
    loss_h0 = 0.5 * (_helical_sim(vs_var) - obs_h).pow(2).sum()
    assert loss_h0.item() > 0.0
    (g_h,) = torch.autograd.grad(loss_h0, vs_var)
    assert torch.isfinite(g_h).all()
    assert g_h.abs().max().item() > 0.0
    g_h_max = float(g_h.abs().max().item())
    improved_h = False
    loss_h1 = loss_h0
    with torch.no_grad():
        for step_m in (15.0, 3.0, 0.5, 0.1):
            loss_h1 = (
                0.5
                * (_helical_sim(vs2_init - (step_m / g_h_max) * g_h) - obs_h)
                .pow(2)
                .sum()
            )
            if loss_h1.item() < loss_h0.item():
                improved_h = True
                break
    assert improved_h, (
        f"Helical DAS FWI step failed: {loss_h1.item()} >= {loss_h0.item()}"
    )


@pytest.mark.parametrize("device", _DEVICES)
def test_global_3d_crustal_elastic_vti_and_ultrasound_arc_disc_gradients(
    device: str,
) -> None:
    """3-D km-scale crustal elastic_vti parity & ultrasound arc/disc focusing grads."""
    from helpers import assert_strict_parity

    dev = torch.device(device)
    # 1. 3-D km/s/GPa crustal VTI layer over mantle: compiled == eager float64
    #    forward + gradient parity on CPU & CUDA.
    shape = (12, 12, 12)
    dx, dt, f0, nt = 2.0, 0.04, 0.5, 16
    vp = torch.full(shape, 6.2, dtype=torch.float64, device=dev)
    vs = torch.full(shape, 3.5, dtype=torch.float64, device=dev)
    rho = torch.full(shape, 2.8, dtype=torch.float64, device=dev)
    vp[6:, :, :] = 8.0
    vs[6:, :, :] = 4.5
    rho[6:, :, :] = 3.3
    eps = torch.full(shape, 0.12, dtype=torch.float64, device=dev)
    delta = torch.full(shape, 0.04, dtype=torch.float64, device=dev)
    gamma = torch.full(shape, 0.10, dtype=torch.float64, device=dev)
    c11_0, c13_0, c33_0, c55_0, c66_0, bu_0 = deepwave.anisotropy.thomsen_to_cij(
        vp, vs, rho, eps, delta, gamma=gamma
    )
    src = (
        deepwave.wavelets.ricker(f0, nt, dt, 0.25, dtype=torch.float64)
        .to(dev)
        .reshape(1, 1, nt)
    )
    sl = torch.tensor([[[4, 6, 6]]], device=dev)
    rl = torch.tensor([[[8, 6, 6], [4, 8, 6]]], device=dev)
    res_vti: dict[str, list[torch.Tensor]] = {}
    for bk in ("compiled", "eager"):
        ms = [
            t.detach().clone().requires_grad_(True)
            for t in (c11_0, c13_0, c33_0, c55_0, c66_0, bu_0)
        ]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            out = deepwave.elastic_vti(
                ms[0],
                ms[1],
                ms[2],
                ms[3],
                ms[5],
                dx,
                dt,
                c66=ms[4],
                source_amplitudes_z=src,
                source_locations_z=sl,
                receiver_locations_z=rl,
                pml_width=3,
                pml_freq=f0,
                mpml_fraction=0.1,
                backend=bk,
            )
        gs = torch.autograd.grad(out.receiver_amplitudes_z.pow(2).sum(), ms)
        res_vti[bk] = [out.receiver_amplitudes_z.detach(), *(g.detach() for g in gs)]
    for i, (gc, ge) in enumerate(
        zip(res_vti["compiled"], res_vti["eager"], strict=True)
    ):
        assert_strict_parity(
            gc, ge, rtol=1e-11, require_nonzero=True, label=f"3d_vti/{device}[{i}]"
        )

    # 2. Ultrasound arc_element (2-D viscoacoustic focusing + gradient) &
    #    disc_element (3-D acoustic focusing + gradient) on CPU & CUDA.
    ny_u, nx_u, nt_u = 28, 28, 70
    dx_u, dt_u, f0_u = 0.2, 0.03, 1.0  # mm, us, MHz
    c_u = torch.full(
        (ny_u, nx_u), 1.5, dtype=torch.float32, device=dev, requires_grad=True
    )
    rho_u = torch.full((ny_u, nx_u), 1.0, dtype=torch.float32, device=dev)
    q_u = torch.full(
        (ny_u, nx_u), 40.0, dtype=torch.float32, device=dev, requires_grad=True
    )
    arc_pts, arc_w = deepwave.transducers.arc_element(
        centre_of_curvature=(17.0, 14.0),
        radius=12.0,
        angles=(math.pi - 0.45, math.pi + 0.45),
        spacing=1.0,
    )
    w_u = deepwave.wavelets.tone_burst(
        f0_u, 2, nt=nt_u, dt=dt_u, peak_time=1.0 / f0_u, dtype=torch.float32
    )
    sa_u, sl_u = deepwave.transducers.element_source(w_u, arc_pts, arc_w, n_shots=1)
    rl_u = torch.tensor([[[17, 14], [17, 7], [17, 21]]], device=dev)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        out_arc = deepwave.viscoacoustic(
            c_u,
            rho_u,
            q_u,
            dx_u,
            dt_u,
            q_freq=f0_u,
            source_amplitudes_pressure_rate=sa_u.to(dev),
            source_locations_pressure_rate=sl_u.to(dev),
            receiver_locations_p=rl_u,
            pml_width=5,
            pml_freq=f0_u,
            location_interpolation="auto",
        )
    e_arc = out_arc.receiver_amplitudes_p[0].pow(2).sum(dim=-1)
    assert e_arc[0] > 1.5 * e_arc[1]
    assert e_arc[0] > 1.5 * e_arc[2]
    gc_u, gq_u = torch.autograd.grad(e_arc.sum(), (c_u, q_u))
    assert torch.isfinite(gc_u).all()
    assert gc_u.abs().max().item() > 0.0
    assert torch.isfinite(gq_u).all()
    assert gq_u.abs().max().item() > 0.0

    # 3-D disc_element on acoustic
    n_d = 18
    disc_pts, disc_w = deepwave.transducers.disc_element(
        centre=(4.0, 9.0, 9.0), radius=3.0, normal=(1.0, 0.0, 0.0), spacing=1.5
    )
    c_d = torch.full(
        (n_d, n_d, n_d), 1.5, dtype=torch.float32, device=dev, requires_grad=True
    )
    rho_d = torch.full((n_d, n_d, n_d), 1.0, dtype=torch.float32, device=dev)
    w_d = deepwave.wavelets.tone_burst(
        0.5, 2, nt=50, dt=0.06, peak_time=1.0, dtype=torch.float32
    )
    sa_d, sl_d = deepwave.transducers.element_source(w_d, disc_pts, disc_w, n_shots=1)
    rl_d = torch.tensor([[[12, 9, 9]]], device=dev)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        out_disc = deepwave.acoustic(
            c_d,
            rho_d,
            0.5,
            0.06,
            source_amplitudes_volume_rate=sa_d.to(dev),
            source_locations_volume_rate=sl_d.to(dev),
            receiver_locations_p=rl_d,
            pml_width=4,
            pml_freq=0.5,
            location_interpolation="auto",
        )
    (gc_d,) = torch.autograd.grad(out_disc.receiver_amplitudes_p.pow(2).sum(), c_d)
    assert torch.isfinite(gc_d).all()
    assert gc_d.abs().max().item() > 0.0


def test_raw_si_ultrasound_float64_parity_and_local_elastic_cfl_steel_air() -> None:
    """Raw SI ultrasound float64 parity + tight local CFL on steel+air NDT."""
    from helpers import assert_strict_parity

    # 1. Raw SI ultrasound: c=1540 m/s, dx=100 um (1e-4 m), f0=2 MHz (2e6 Hz),
    #    dt=25 ns (2.5e-8 s). In float64, compiled vs eager matches to 1e-11
    #    without manual unit rescaling, and float32 forward stays finite.
    ny, nx, nt = 16, 16, 14
    dx_si, dt_si, f0_si = 1.0e-4, 2.5e-8, 2.0e6
    c_si = torch.full((ny, nx), 1540.0, dtype=torch.float64)
    rho_si = torch.full((ny, nx), 1000.0, dtype=torch.float64)
    src_si = deepwave.wavelets.ricker(
        f0_si, nt, dt_si, 1.0 / f0_si, dtype=torch.float64
    ).reshape(1, 1, nt)
    sl_si = torch.tensor([[[8, 8]]])
    rl_si = torch.tensor([[[8, 10]]])
    si_res: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    for bk in ("compiled", "eager"):
        c_t = c_si.clone().requires_grad_(True)
        r_t = rho_si.clone().requires_grad_(True)
        out_si = deepwave.acoustic(
            c_t,
            r_t,
            dx_si,
            dt_si,
            source_amplitudes_volume_rate=src_si,
            source_locations_volume_rate=sl_si,
            receiver_locations_p=rl_si,
            pml_width=3,
            pml_freq=f0_si,
            backend=bk,
        )
        gc, gr = torch.autograd.grad(
            out_si.receiver_amplitudes_p.pow(2).sum(), (c_t, r_t)
        )
        si_res[bk] = (out_si.receiver_amplitudes_p.detach(), gc.detach(), gr.detach())
    for i in range(3):
        assert_strict_parity(
            si_res["compiled"][i],
            si_res["eager"][i],
            rtol=1e-11,
            require_nonzero=True,
            label=f"raw-si-ultrasound[{i}]",
        )
    # float32 raw SI forward stays finite and non-zero (while mm/us/MHz is
    # recommended for float32 FWI to avoid grad**2 underflow).
    out_si_f32 = deepwave.acoustic(
        c_si.float(),
        rho_si.float(),
        dx_si,
        dt_si,
        source_amplitudes_volume_rate=src_si.float(),
        source_locations_volume_rate=sl_si,
        receiver_locations_p=rl_si,
        pml_width=3,
        pml_freq=f0_si,
    )
    assert torch.isfinite(out_si_f32.receiver_amplitudes_p).all()
    assert out_si_f32.receiver_amplitudes_p.abs().max().item() > 0.0

    # 2. Local elastic CFL regression on steel (vp=5900, rho=7850) + air
    #    (vp=340, rho=1.225): global max(M)*max(B) would collapse to
    #    ~470,000 m/s (step_ratio ~80), whereas local stencil CFL stays near
    #    the physical steel wave speed when steel and air are separated, and
    #    remains long-time stable when adjacent.
    ny_n, nx_n = 36, 36
    dx_n, dt_n = 0.001, 5.0e-8  # 1 mm, 50 ns
    vp_sep = torch.full((ny_n, nx_n), 2000.0, dtype=torch.float32)
    vs_sep = torch.full((ny_n, nx_n), 1000.0, dtype=torch.float32)
    rho_sep = torch.full((ny_n, nx_n), 2000.0, dtype=torch.float32)
    # Steel block at top, air block far away at bottom (separated by > stencil width)
    vp_sep[4:10, :] = 5900.0
    vs_sep[4:10, :] = 3200.0
    rho_sep[4:10, :] = 7850.0
    vp_sep[26:32, :] = 340.0
    vs_sep[26:32, :] = 0.0
    rho_sep[26:32, :] = 1.225
    la_s, mu_s, bu_s = deepwave.vpvsrho_to_lambmubuoyancy(vp_sep, vs_sep, rho_sep)
    src_n = deepwave.wavelets.ricker(2.0e5, 80, dt_n, 1.5 / 2.0e5).reshape(1, 1, 80)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        plan_sep = deepwave.plan(
            deepwave.elastic,
            la_s,
            mu_s,
            bu_s,
            dx_n,
            dt_n,
            source_amplitudes_y=src_n,
            source_locations_y=torch.tensor([[[7, 18]]]),
            pml_width=4,
            pml_freq=2.0e5,
        )
    info_sep = plan_sep.info
    # Local CFL must NOT explode to ~470,000 m/s (old global-max bug)!
    assert info_sep.max_vel < 35_000.0, (
        f"Separated steel+air CFL exploded to max_vel={info_sep.max_vel:.1f} m/s"
    )
    assert info_sep.step_ratio <= 4, (
        f"Separated steel+air step_ratio collapsed to {info_sep.step_ratio}"
    )

    # Adjacent steel+air interface: stays strictly stable over 400 steps!
    vp_adj = torch.full((ny_n, nx_n), 5900.0, dtype=torch.float32)
    vs_adj = torch.full((ny_n, nx_n), 3200.0, dtype=torch.float32)
    rho_adj = torch.full((ny_n, nx_n), 7850.0, dtype=torch.float32)
    vp_adj[:14, :] = 340.0
    vs_adj[:14, :] = 0.0
    rho_adj[:14, :] = 1.225
    la_a, mu_a, bu_a = deepwave.vpvsrho_to_lambmubuoyancy(vp_adj, vs_adj, rho_adj)
    src_adj = deepwave.wavelets.ricker(2.0e5, 400, dt_n, 1.5 / 2.0e5).reshape(1, 1, 400)
    with warnings.catch_warnings(), torch.no_grad():
        warnings.simplefilter("ignore", UserWarning)
        out_adj = deepwave.elastic(
            la_a,
            mu_a,
            bu_a,
            dx_n,
            dt_n,
            source_amplitudes_y=src_adj,
            source_locations_y=torch.tensor([[[20, 18]]]),
            receiver_locations_y=torch.tensor([[[20, 24]]]),
            pml_width=6,
            pml_freq=2.0e5,
            mpml_fraction=0.1,
        )
    assert torch.isfinite(out_adj.receiver_amplitudes_y).all()
    assert out_adj.receiver_amplitudes_y.abs().max().item() > 0.0


def test_real_world_regimes_compiled_vs_eager_gradient_parity() -> None:
    """Float64 compiled-vs-eager forward + gradient parity across all 4 regimes.

    Exercises realistic representative configurations from each primary Deepwave
    domain with non-trivial ``nt`` (waves traverse key physical interfaces and
    reach receivers so every model gradient is strictly non-zero):
      1. Exploration marine OBN fluid-solid (vacuum + water ``vs=0`` + solid)
         and acoustic Born LSRTM;
      2. Global seismic double-couple + 4-layer Earth (``viscoelastic`` with
         liquid outer core ``vs=0, Q_S=+inf``);
      3. DAS 2-D surface strain-rate (``fiber_gauge_locations`` + ``strain_rate``);
      4. Ultrasound / NDT phased-array steel plate (``surface_method="pm"`` +
         ``apply_delays``).
    Do not shrink ``nt``.
    """
    from helpers import assert_strict_parity

    # 1a. Exploration marine OBN fluid-solid (vacuum IVM + water vs=0 + solid)
    ny, nx, nt_obn = 18, 20, 28
    vp = torch.full((ny, nx), 2400.0, dtype=torch.float64)
    vs = torch.full((ny, nx), 1300.0, dtype=torch.float64)
    rho = torch.full((ny, nx), 2100.0, dtype=torch.float64)
    vp[:3, :] = vs[:3, :] = rho[:3, :] = 0.0
    vp[3:8, :] = 1500.0
    vs[3:8, :] = 0.0
    rho[3:8, :] = 1000.0
    l0, m0, b0 = deepwave.vpvsrho_to_lambmubuoyancy(vp, vs, rho)
    src_obn = deepwave.wavelets.ricker(
        20.0, nt_obn, 0.001, 0.012, dtype=torch.float64
    ).reshape(1, 1, nt_obn)
    sl_obn = torch.tensor([[[6.3, 10.2]]], dtype=torch.float64)
    rl_obn = torch.tensor([[[8.0, 8.0], [8.0, 12.0]]], dtype=torch.float64)
    obn_res: dict[str, tuple[torch.Tensor, tuple[torch.Tensor, ...]]] = {}
    for bk in ("compiled", "eager"):
        lt, mt, bt = (t.clone().requires_grad_(True) for t in (l0, m0, b0))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            out = deepwave.elastic(
                lt,
                mt,
                bt,
                10.0,
                0.001,
                source_amplitudes_pressure_rate=src_obn,
                source_locations_pressure_rate=sl_obn,
                receiver_locations_p=rl_obn,
                pml_width=[0, 4, 4, 4],
                pml_freq=20.0,
                surface_method="ivm",
                backend=bk,
            )
        rec = out.receiver_amplitudes_p
        obn_res[bk] = (
            rec.detach(),
            tuple(
                g.detach() for g in torch.autograd.grad(rec.pow(2).sum(), (lt, mt, bt))
            ),
        )
    assert_strict_parity(
        obn_res["compiled"][0],
        obn_res["eager"][0],
        rtol=1e-11,
        require_nonzero=True,
        label="regime_parity/obn/rec",
    )
    for idx, (gc, ge) in enumerate(
        zip(obn_res["compiled"][1], obn_res["eager"][1], strict=True)
    ):
        assert_strict_parity(
            gc,
            ge,
            rtol=1e-10,
            require_nonzero=True,
            label=f"regime_parity/obn/g[{idx}]",
        )

    # 1b. Exploration acoustic_born LSRTM parity (dv zeroed on outer rim)
    v_b = torch.full((18, 18), 2000.0, dtype=torch.float64)
    r_b = torch.full((18, 18), 2000.0, dtype=torch.float64)
    dv_b = torch.zeros((18, 18), dtype=torch.float64)
    dv_b[10:13, 7:11] = 150.0
    sl_b = torch.tensor([[[6, 9]]])
    rl_b = torch.tensor([[[6, 7], [6, 11]]])
    born_res: dict[str, tuple[torch.Tensor, tuple[torch.Tensor, ...]]] = {}
    for bk in ("compiled", "eager"):
        vt, rt, dvt = (t.clone().requires_grad_(True) for t in (v_b, r_b, dv_b))
        out = deepwave.acoustic_born(
            vt,
            rt,
            10.0,
            0.001,
            dv=dvt,
            source_amplitudes_volume_rate=src_obn,
            source_locations_volume_rate=sl_b,
            sc_receiver_locations_p=rl_b,
            pml_width=4,
            pml_freq=20.0,
            backend=bk,
        )
        rec = out.sc_receiver_amplitudes_p
        born_res[bk] = (
            rec.detach(),
            tuple(
                g.detach() for g in torch.autograd.grad(rec.pow(2).sum(), (vt, rt, dvt))
            ),
        )
    assert_strict_parity(
        born_res["compiled"][0],
        born_res["eager"][0],
        rtol=1e-11,
        require_nonzero=True,
        label="regime_parity/born_lsrtm/rec",
    )
    for idx, (gc, ge) in enumerate(
        zip(born_res["compiled"][1], born_res["eager"][1], strict=True)
    ):
        assert_strict_parity(
            gc,
            ge,
            rtol=1e-10,
            require_nonzero=True,
            label=f"regime_parity/born_lsrtm/g[{idx}]",
        )

    # 2. Global seismic 4-layer Earth viscoelastic (fluid outer core vs=0, Q_S=inf)
    ny_g, nx_g, nt_g = 20, 20, 24
    vp_g = torch.full((ny_g, nx_g), 6.2, dtype=torch.float64)
    vs_g = torch.full((ny_g, nx_g), 3.5, dtype=torch.float64)
    rho_g = torch.full((ny_g, nx_g), 2.8, dtype=torch.float64)
    vp_g[10:15, :], vs_g[10:15, :], rho_g[10:15, :] = 8.5, 0.0, 10.5
    qk_g = torch.full((ny_g, nx_g), 150.0, dtype=torch.float64)
    qs_g = torch.full((ny_g, nx_g), 100.0, dtype=torch.float64)
    qs_g[10:15, :] = float("inf")
    lg0, mg0, bg0 = deepwave.vpvsrho_to_lambmubuoyancy(vp_g, vs_g, rho_g)
    src_g = deepwave.wavelets.ricker(0.08, nt_g, 0.4, 4.0, dtype=torch.float64).reshape(
        1, 1, nt_g
    )
    sl_g = torch.tensor([[[7, 10]]])
    rl_g = torch.tensor([[[7, 13], [12, 10]]])
    glob_res: dict[str, tuple[torch.Tensor, tuple[torch.Tensor, ...]]] = {}
    for bk in ("compiled", "eager"):
        lt, mt, bt, qkt, qst = (
            t.clone().requires_grad_(True) for t in (lg0, mg0, bg0, qk_g, qs_g)
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            out = deepwave.viscoelastic(
                lt,
                mt,
                bt,
                qkt,
                qst,
                15.0,
                0.4,
                q_freq=0.08,
                source_amplitudes_y=src_g,
                source_locations_y=sl_g,
                receiver_locations_y=rl_g,
                pml_width=[0, 4, 4, 4],
                boundary=["rigid", "pml", "pml", "pml"],
                pml_freq=0.08,
                mpml_fraction=0.1,
                backend=bk,
            )
        rec = out.receiver_amplitudes_y
        glob_res[bk] = (
            rec.detach(),
            tuple(
                g.detach()
                for g in torch.autograd.grad(rec.pow(2).sum(), (lt, mt, bt, qkt, qst))
            ),
        )
    assert_strict_parity(
        glob_res["compiled"][0],
        glob_res["eager"][0],
        rtol=1e-11,
        require_nonzero=True,
        label="regime_parity/global_4layer/rec",
    )
    for idx, (gc, ge) in enumerate(
        zip(glob_res["compiled"][1], glob_res["eager"][1], strict=True)
    ):
        assert_strict_parity(
            gc,
            ge,
            rtol=1e-10,
            require_nonzero=True,
            label=f"regime_parity/global_4layer/g[{idx}]",
        )

    # 3. DAS 2-D surface strain-rate parity
    vp_d = torch.full((18, 22), 2000.0, dtype=torch.float64)
    vs_d = torch.full((18, 22), 1100.0, dtype=torch.float64)
    rho_d = torch.full((18, 22), 2000.0, dtype=torch.float64)
    ld0, md0, bd0 = deepwave.vpvsrho_to_lambmubuoyancy(vp_d, vs_d, rho_d)
    cable = torch.tensor([[6.0, 5.0], [6.0, 15.0]], dtype=torch.float64)
    plus_locs, minus_locs, tangents = deepwave.das.fiber_gauge_locations(
        cable, gauge_length=20.0, grid_spacing=10.0
    )
    all_locs = torch.cat([plus_locs, minus_locs], dim=0).unsqueeze(0)
    n_ch = plus_locs.shape[0]
    src_d = deepwave.wavelets.ricker(
        20.0, 26, 0.001, 0.012, dtype=torch.float64
    ).reshape(1, 1, 26)
    sl_d = torch.tensor([[[8, 10]]])
    das_res: dict[str, tuple[torch.Tensor, tuple[torch.Tensor, ...]]] = {}
    for bk in ("compiled", "eager"):
        lt, mt, bt = (t.clone().requires_grad_(True) for t in (ld0, md0, bd0))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            out = deepwave.elastic(
                lt,
                mt,
                bt,
                10.0,
                0.001,
                source_amplitudes_y=src_d,
                source_locations_y=sl_d,
                receiver_locations_y=all_locs,
                receiver_locations_x=all_locs,
                pml_width=4,
                pml_freq=20.0,
                backend=bk,
            )
        vy_p, vy_m = (
            out.receiver_amplitudes_y[:, :n_ch],
            out.receiver_amplitudes_y[:, n_ch:],
        )
        vx_p, vx_m = (
            out.receiver_amplitudes_x[:, :n_ch],
            out.receiver_amplitudes_x[:, n_ch:],
        )
        sr = deepwave.das.strain_rate_from_velocities(
            {"y": vy_p, "x": vx_p},
            {"y": vy_m, "x": vx_m},
            tangents,
            gauge_length=20.0,
        )
        das_res[bk] = (
            sr.detach(),
            tuple(
                g.detach() for g in torch.autograd.grad(sr.pow(2).sum(), (lt, mt, bt))
            ),
        )
    assert_strict_parity(
        das_res["compiled"][0],
        das_res["eager"][0],
        rtol=1e-11,
        require_nonzero=True,
        label="regime_parity/das/sr",
    )
    for idx, (gc, ge) in enumerate(
        zip(das_res["compiled"][1], das_res["eager"][1], strict=True)
    ):
        assert_strict_parity(
            gc,
            ge,
            rtol=1e-10,
            require_nonzero=True,
            label=f"regime_parity/das/g[{idx}]",
        )

    # 4. Ultrasound / NDT phased-array steel plate (PM + apply_delays) parity
    #    nt_u=72 holds the full 2-cycle 2 MHz burst (1.0 us) without truncation.
    ny_u, nx_u, nt_u = 20, 24, 72
    vp_u = torch.full((ny_u, nx_u), 5.9, dtype=torch.float64)
    vs_u = torch.full((ny_u, nx_u), 3.2, dtype=torch.float64)
    rho_u = torch.full((ny_u, nx_u), 7.8, dtype=torch.float64)
    vp_u[:3, :] = vs_u[:3, :] = rho_u[:3, :] = 0.0
    lu0, mu0, bu0 = deepwave.vpvsrho_to_lambmubuoyancy(vp_u, vs_u, rho_u)
    pts, wts_el = deepwave.transducers.line_element(
        centre=(4.0, 12.0), direction=(0.0, 1.0), length=8.0, spacing=1.0
    )
    pts = pts.double()
    wts_el = wts_el.double()
    delays = deepwave.transducers.delays_to_focus(pts, (12.0, 12.0), c=5.9 / 0.25)
    w_u = deepwave.wavelets.tone_burst(
        2.0, 2, nt=nt_u, dt=0.015, peak_time=0.5, dtype=torch.float64
    )
    src_u = (
        deepwave.transducers.apply_delays(w_u, delays, dt=0.015) * wts_el[:, None]
    ).unsqueeze(0)
    rl_u = torch.tensor([[[12, 10], [12, 14]]], dtype=torch.long)
    ndt_res: dict[str, tuple[torch.Tensor, tuple[torch.Tensor, ...]]] = {}
    for bk in ("compiled", "eager"):
        lt, mt, bt = (t.clone().requires_grad_(True) for t in (lu0, mu0, bu0))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            out = deepwave.elastic(
                lt,
                mt,
                bt,
                0.25,
                0.015,
                source_amplitudes_y=src_u,
                source_locations_y=pts.unsqueeze(0),
                receiver_locations_y=rl_u,
                pml_width=[0, 4, 4, 4],
                pml_freq=2.0,
                surface_method="pm",
                backend=bk,
            )
        rec = out.receiver_amplitudes_y
        ndt_res[bk] = (
            rec.detach(),
            tuple(
                g.detach() for g in torch.autograd.grad(rec.pow(2).sum(), (lt, mt, bt))
            ),
        )
    assert_strict_parity(
        ndt_res["compiled"][0],
        ndt_res["eager"][0],
        rtol=1e-11,
        require_nonzero=True,
        label="regime_parity/ndt_pm/rec",
    )
    for idx, (gc, ge) in enumerate(
        zip(ndt_res["compiled"][1], ndt_res["eager"][1], strict=True)
    ):
        assert_strict_parity(
            gc,
            ge,
            rtol=1e-10,
            require_nonzero=True,
            label=f"regime_parity/ndt_pm/g[{idx}]",
        )
