"""Seven-regime extreme long-time high-contrast stability & adversarial suite.

Stress-tests Deepwave's compiled engine far beyond textbook benchmarks to catch
subtle numerical instabilities, boundary/corner blow-ups, NaN leaks, and
adversarial input failures:

1. Closely spaced 1-3 cell air-granite-water-steel waveguides (6,500x density
   contrast, >10^6x modulus contrast) across accuracies 2, 4, 6, 8 for 2,500+
   steps.
2. Extreme ``vp/vs = 15`` (``nu -> 0.498``) + 90-degree L-shaped water pocket
   (``vs = 0``) + top vacuum (IVM and PM) + M-PML for 2,500 steps.
3. Extreme VTI anisotropy (shale + anelliptic SV-triplication
   ``epsilon=0.35, delta=-0.25`` + M-PML + ``c13^2 = 0.99 * c11 * c33``) for
   2,500 steps.
4. Extreme attenuation (``Q = 3 <-> 10^4 <-> inf`` 1-2 cell jumps,
   ``L = 1, 3, 8``) for 2,000 steps + finite ``dLoss/dQ`` gradients.
5. Compound boundary & corner stress (free top + rigid base + asymmetric PML
   + 5x/10x vertical fault cutting through every boundary face) for 2,500 steps.
6. Near-critical CFL (``0.97 * C_crit``) on 5:1 aspect-ratio anisotropic grids
   for 2,500 steps.
7. Universal non-physical & adversarial input matrix (NaN, +-Inf, negative,
   zero, subnormal, ``nt=0``, ``n_shots=0``, OOB/duplicate/partial
   ``IGNORE_LOCATION`` across eager and compiled).
"""

from __future__ import annotations

import warnings
from typing import Any

import pytest
import torch

import deepwave

_DEVICE = torch.device("cpu")
_DEVICES = ["cpu"] + (
    [pytest.param("cuda", marks=pytest.mark.gpu)] if torch.cuda.is_available() else []
)


def _assert_bounded_finite(
    tensors: list[torch.Tensor], bound: float, label: str
) -> None:
    for i, t in enumerate(tensors):
        if t.numel() == 0:
            continue
        assert torch.isfinite(t).all(), f"{label}: tensor[{i}] became non-finite"
        peak = float(t.abs().max().item())
        assert peak < bound, (
            f"{label}: tensor[{i}] exploded ({peak:.3e} >= {bound:.3e})"
        )


def _assert_energy_bounded_and_nontrivial(
    trace: torch.Tensor,
    final_wfs: list[torch.Tensor],
    *,
    early_slice: slice,
    late_slice: slice,
    max_late_to_early_ratio: float,
    peak_bound: float,
    label: str,
) -> None:
    """Verify non-trivial early arrival AND bounded/decaying late-time energy.

    A pure ``peak < 1e12`` bound can pass both a silently zeroed field and a
    slowly growing exponential instability that reaches 1e8 by step 2,500.
    Checking ``E_early > 0`` proves real waves arrived, while checking
    ``E_late / E_early < max_late_to_early_ratio`` catches late-time PML or
    interface blow-up regardless of absolute source scaling.
    """
    _assert_bounded_finite([trace, *final_wfs], peak_bound, label)
    e_early = float(trace[..., early_slice].double().square().mean().item())
    e_late = float(trace[..., late_slice].double().square().mean().item())
    assert e_early > 0.0, f"{label}: vacuous zero early trace energy"
    ratio = e_late / e_early
    assert ratio < max_late_to_early_ratio, (
        f"{label}: late-to-early energy ratio {ratio:.3e} >= "
        f"{max_late_to_early_ratio:.3e} (E_early={e_early:.3e}, E_late={e_late:.3e})"
    )


# ---------------------------------------------------------------------------
# Regime 1: 1-3 cell air-granite-water-steel waveguides (6,500x rho contrast)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("accuracy", [2, 4, 6, 8])
def test_regime1_high_contrast_air_granite_water_steel_waveguide(
    accuracy: int,
) -> None:
    """Acoustic & elastic survive 2,500 steps across 6,500x density jumps."""
    ny, nx = 64, 64
    h = 5.0
    nt = 2500

    vp = torch.full((ny, nx), 5500.0, device=_DEVICE, dtype=torch.float32)
    vs = torch.full((ny, nx), 3200.0, device=_DEVICE, dtype=torch.float32)
    rho = torch.full((ny, nx), 2700.0, device=_DEVICE, dtype=torch.float32)

    # 2-cell air strip, 1-cell steel sheet, 3-cell water channel, 2-cell steel rib
    vp[18:20, :] = 340.0
    vs[18:20, :] = 0.0
    rho[18:20, :] = 1.2
    vp[20:21, :] = 5900.0
    vs[20:21, :] = 3200.0
    rho[20:21, :] = 7800.0
    vp[21:24, :] = 1500.0
    vs[21:24, :] = 0.0
    rho[21:24, :] = 1000.0
    vp[24:26, :] = 5900.0
    vs[24:26, :] = 3200.0
    rho[24:26, :] = 7800.0
    vp[:, 34:36] = 5900.0
    vs[:, 34:36] = 3200.0
    rho[:, 34:36] = 7800.0

    dt = 0.0004
    src = deepwave.wavelets.ricker(20.0, nt, dt, 0.06, dtype=torch.float32).to(_DEVICE)
    sloc = torch.tensor([[[28, 28]]], device=_DEVICE)
    rloc = torch.tensor([[[16, 40], [32, 44]]], device=_DEVICE)

    lamb, mu, buoy = deepwave.vpvsrho_to_lambmubuoyancy(vp, vs, rho)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with torch.no_grad():
            out_a = deepwave.acoustic(
                vp,
                rho,
                h,
                dt,
                source_amplitudes_volume_rate=src.view(1, 1, nt),
                source_locations_volume_rate=sloc,
                receiver_locations_p=rloc,
                pml_width=12,
                pml_freq=20.0,
                accuracy=accuracy,
                backend="compiled",
            )
            # A 6,500x air-steel horizontal sheet cuts directly into the lateral
            # elastic PMLs; classical unsplit C-PML (mpml_fraction=0) is weakly
            # ill-posed for such sharp elastic interfaces entering a PML, so
            # enable M-PML (mpml_fraction=0.15) across acc=2,4,6,8.
            out_e = deepwave.elastic(
                lamb,
                mu,
                buoy,
                h,
                dt,
                source_amplitudes_y=src.view(1, 1, nt),
                source_locations_y=sloc,
                receiver_locations_y=rloc,
                receiver_locations_x=rloc,
                pml_width=12,
                pml_freq=20.0,
                mpml_fraction=0.15,
                accuracy=accuracy,
                backend="compiled",
            )
    # nt=2500 (1.0 s) lets waves bounce dozens of times through the 6,500x
    # density contrast air-steel-water-granite waveguide; early window [100:600]
    # captures direct + first waveguide multiples, late window [2000:2500] catches
    # any slow interface/PML growth. Do not shrink nt below 2000.
    _assert_energy_bounded_and_nontrivial(
        out_a.receiver_amplitudes_p,
        [out_a.pressure_0],
        early_slice=slice(100, 600),
        late_slice=slice(2000, 2500),
        max_late_to_early_ratio=0.5,
        peak_bound=1e12,
        label=f"R1 acoustic acc={accuracy}",
    )
    _assert_energy_bounded_and_nontrivial(
        out_e.receiver_amplitudes_y,
        [out_e.vy_0, out_e.vx_0, out_e.receiver_amplitudes_x],
        early_slice=slice(100, 600),
        late_slice=slice(2000, 2500),
        max_late_to_early_ratio=0.5,
        peak_bound=1e6,
        label=f"R1 elastic acc={accuracy}",
    )


# ---------------------------------------------------------------------------
# Regime 2: Extreme vp/vs = 15 + 90-deg water pocket + vacuum (IVM/PM) + M-PML
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("surface_method", ["ivm", "pm"])
def test_regime2_extreme_poisson_water_pocket_vacuum_mpml(
    surface_method: str,
) -> None:
    """vp/vs=15 (nu=0.4978) + vacuum + M-PML (and L-shaped fluid for IVM) is stable."""
    ny, nx = 64, 64
    h, dt, nt = 5.0, 0.0005, 2500
    vp = torch.full((ny, nx), 3000.0, device=_DEVICE, dtype=torch.float32)
    vs = torch.full((ny, nx), 200.0, device=_DEVICE, dtype=torch.float32)
    rho = torch.full((ny, nx), 2100.0, device=_DEVICE, dtype=torch.float32)

    src = deepwave.wavelets.ricker(15.0, nt, dt, 0.08, dtype=torch.float32).to(_DEVICE)
    sloc = torch.tensor([[[12, 36]]], device=_DEVICE)
    rloc = torch.tensor([[[8, 22], [20, 24], [38, 40]]], device=_DEVICE)

    if surface_method == "pm":
        # Verify PM rejects fluid cells (mu == 0, lamb != 0) cleanly
        vp_fl, vs_fl, rho_fl = vp.clone(), vs.clone(), rho.clone()
        vs_fl[16:24, 18:30] = 0.0
        l_fl, m_fl, b_fl = deepwave.vpvsrho_to_lambmubuoyancy(vp_fl, vs_fl, rho_fl)
        l_fl[:8, :], m_fl[:8, :], b_fl[:8, :] = 0.0, 0.0, 0.0
        with pytest.raises(deepwave.DeepwaveValueError, match="fluid"):
            deepwave.elastic(
                l_fl,
                m_fl,
                b_fl,
                h,
                dt,
                source_amplitudes_y=src[:10].view(1, 1, 10),
                source_locations_y=sloc,
                pml_width=[0, 12, 12, 12],
                pml_freq=15.0,
                surface_method="pm",
                backend="compiled",
            )
        # Embed a soft solid L-shaped pocket (vs=150 m/s, vp/vs=20) under PM + vacuum
        vp[16:34, 18:30] = 1500.0
        vs[16:34, 18:30] = 150.0
        rho[16:34, 18:30] = 1000.0
    else:
        # 90-degree L-shaped water pocket (vs = 0) under IVM + vacuum
        vp[16:34, 18:30] = 1500.0
        vs[16:34, 18:30] = 0.0
        rho[16:34, 18:30] = 1000.0
        vp[26:34, 30:46] = 1500.0
        vs[26:34, 30:46] = 0.0
        rho[26:34, 30:46] = 1000.0

    lamb, mu, buoy = deepwave.vpvsrho_to_lambmubuoyancy(vp, vs, rho)
    lamb[:8, :] = 0.0
    mu[:8, :] = 0.0
    buoy[:8, :] = 0.0

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with torch.no_grad():
            out = deepwave.elastic(
                lamb,
                mu,
                buoy,
                h,
                dt,
                source_amplitudes_y=src.view(1, 1, nt),
                source_locations_y=sloc,
                receiver_locations_y=rloc,
                pml_width=[0, 12, 12, 12],
                pml_freq=15.0,
                mpml_fraction=0.1,
                accuracy=4,
                surface_method=surface_method,
                backend="compiled",
            )
    # nt=2500 (1.25 s) exposes slow vp/vs=15 Poisson/vacuum-corner instabilities.
    # Because vs=200 m/s, the dominant S/Rayleigh arrival at r~131 m takes
    # ~0.66 s + 0.08 s wavelet delay (~step 1,480); compare the main arrival
    # window [1000:2000] against the decaying tail [2000:2500]. Do not shrink nt.
    _assert_energy_bounded_and_nontrivial(
        out.receiver_amplitudes_y,
        [out.vy_0, out.vx_0, out.sigmayy_0],
        early_slice=slice(1000, 2000),
        late_slice=slice(2000, 2500),
        max_late_to_early_ratio=0.95,
        peak_bound=1e8,
        label=f"R2 {surface_method}",
    )


# ---------------------------------------------------------------------------
# Regime 3: Extreme VTI anisotropy (triplication & near-singular c13)
# ---------------------------------------------------------------------------


def test_regime3_extreme_vti_triplication_and_near_singular_c13() -> None:
    """Anelliptic SV-triplication & c13^2 = 0.99*c11*c33 stay stable for 2,500 steps."""
    ny, nx = 64, 64
    h, dt, nt = 5.0, 0.0004, 2500
    vp = torch.full((ny, nx), 3200.0, device=_DEVICE, dtype=torch.float32)
    vs = torch.full((ny, nx), 1500.0, device=_DEVICE, dtype=torch.float32)
    rho = torch.full((ny, nx), 2400.0, device=_DEVICE, dtype=torch.float32)
    eps = torch.full((ny, nx), 0.35, device=_DEVICE, dtype=torch.float32)
    delta = torch.full((ny, nx), -0.25, device=_DEVICE, dtype=torch.float32)

    c11, c13, c33, c55, _c66, buoy = deepwave.anisotropy.thomsen_to_cij(
        vp, vs, rho, eps, delta
    )
    c11_a = c11.clone()
    c33_a = c33.clone()
    c13_a = c13.clone()
    c13_a[28:36, :] = torch.sqrt(0.99 * c11_a[28:36, :] * c33_a[28:36, :])

    src = deepwave.wavelets.ricker(15.0, nt, dt, 0.08, dtype=torch.float32).to(_DEVICE)
    sloc = torch.tensor([[[24, 32]]], device=_DEVICE)
    rloc = torch.tensor([[[40, 32], [24, 48]]], device=_DEVICE)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with torch.no_grad():
            out_ev = deepwave.elastic_vti(
                c11,
                c13,
                c33,
                c55,
                buoy,
                h,
                dt,
                source_amplitudes_y=src.view(1, 1, nt),
                source_locations_y=sloc,
                receiver_locations_y=rloc,
                pml_width=14,
                pml_freq=15.0,
                mpml_fraction=0.15,
                accuracy=4,
                backend="compiled",
            )
            out_av = deepwave.acoustic_vti(
                c11_a,
                c13_a,
                c33_a,
                buoy,
                h,
                dt,
                source_amplitudes_pressure_rate=src.view(1, 1, nt),
                source_locations_pressure_rate=sloc,
                receiver_locations_p=rloc,
                pml_width=14,
                pml_freq=15.0,
                mpml_fraction=0.15,
                accuracy=4,
                backend="compiled",
            )
    # nt=2500 (1.0 s) is required because anelliptic VTI PML instabilities often
    # grow slowly and only appear past ~1,000 steps. Do not shrink nt.
    _assert_energy_bounded_and_nontrivial(
        out_ev.receiver_amplitudes_y,
        [out_ev.vy_0],
        early_slice=slice(100, 700),
        late_slice=slice(2000, 2500),
        max_late_to_early_ratio=0.5,
        peak_bound=1e6,
        label="R3 elastic_vti",
    )
    _assert_energy_bounded_and_nontrivial(
        out_av.receiver_amplitudes_p,
        [out_av.sigma_v_0],
        early_slice=slice(100, 700),
        late_slice=slice(2000, 2500),
        max_late_to_early_ratio=0.5,
        peak_bound=1e12,
        label="R3 acoustic_vti",
    )


# ---------------------------------------------------------------------------
# Regime 4: Extreme attenuation (Q = 3 <-> 10^4 <-> inf jumps, L=1,3,8 + dLoss/dQ)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_mech", [1, 3, 8])
def test_regime4_extreme_attenuation_jumps_and_finite_q_grad(n_mech: int) -> None:
    """Q = 3 <-> 10^4 <-> +inf jumps stay stable over 2,000 steps with finite grad."""
    ny, nx = 52, 52
    h, dt, nt = 5.0, 0.0005, 2000
    vp = torch.full((ny, nx), 2400.0, device=_DEVICE, dtype=torch.float32)
    vs = torch.full((ny, nx), 1300.0, device=_DEVICE, dtype=torch.float32)
    rho = torch.full((ny, nx), 2100.0, device=_DEVICE, dtype=torch.float32)
    lamb, mu, buoy = deepwave.vpvsrho_to_lambmubuoyancy(vp, vs, rho)

    q = torch.full((ny, nx), float("inf"), device=_DEVICE, dtype=torch.float32)
    q[20:22, :] = 3.0
    q[22:24, :] = 1e4
    q[24:26, :] = 3.0
    q[:, 26:28] = 5.0

    src = deepwave.wavelets.ricker(15.0, nt, dt, 0.08, dtype=torch.float32).to(_DEVICE)
    sloc = torch.tensor([[[16, 20]]], device=_DEVICE)
    rloc = torch.tensor([[[32, 34]]], device=_DEVICE)
    q_kw: dict[str, Any] = (
        {"q_freq": 15.0, "q_n_mechanisms": 1}
        if n_mech == 1
        else {"q_n_mechanisms": n_mech, "q_band": (3.0, 60.0)}
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with torch.no_grad():
            out_va = deepwave.viscoacoustic(
                vp,
                rho,
                q,
                h,
                dt,
                source_amplitudes_pressure_rate=src.view(1, 1, nt),
                source_locations_pressure_rate=sloc,
                receiver_locations_p=rloc,
                pml_width=10,
                pml_freq=15.0,
                accuracy=4,
                backend="compiled",
                **q_kw,
            )
            out_ve = deepwave.viscoelastic(
                lamb,
                mu,
                buoy,
                q,
                q,
                h,
                dt,
                source_amplitudes_y=src.view(1, 1, nt),
                source_locations_y=sloc,
                receiver_locations_y=rloc,
                pml_width=10,
                pml_freq=15.0,
                accuracy=4,
                backend="compiled",
                **q_kw,
            )
    # nt=2000 tests long-time GSLS relaxation pole stability across sharp Q=3..inf
    # contrasts; late energy must decay strongly relative to the early arrival.
    _assert_energy_bounded_and_nontrivial(
        out_va.receiver_amplitudes_p,
        [out_va.pressure_0],
        early_slice=slice(100, 600),
        late_slice=slice(1500, 2000),
        max_late_to_early_ratio=0.25,
        peak_bound=1e12,
        label=f"R4 va L={n_mech}",
    )
    _assert_energy_bounded_and_nontrivial(
        out_ve.receiver_amplitudes_y,
        [out_ve.vy_0],
        early_slice=slice(100, 600),
        late_slice=slice(1500, 2000),
        max_late_to_early_ratio=0.25,
        peak_bound=1e6,
        label=f"R4 ve L={n_mech}",
    )

    if n_mech in (1, 3):
        q_grad = q.clone().requires_grad_(True)
        qk_grad = q.clone().requires_grad_(True)
        qs_grad = q.clone().requires_grad_(True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            out_g = deepwave.viscoacoustic(
                vp,
                rho,
                q_grad,
                h,
                dt,
                source_amplitudes_pressure_rate=src[:200].view(1, 1, 200),
                source_locations_pressure_rate=sloc,
                receiver_locations_p=rloc,
                pml_width=10,
                pml_freq=15.0,
                accuracy=4,
                backend="compiled",
                **q_kw,
            )
            out_g.receiver_amplitudes_p.square().sum().backward()
            out_ve_g = deepwave.viscoelastic(
                lamb,
                mu,
                buoy,
                qk_grad,
                qs_grad,
                h,
                dt,
                source_amplitudes_y=src[:200].view(1, 1, 200),
                source_locations_y=sloc,
                receiver_locations_y=rloc,
                pml_width=10,
                pml_freq=15.0,
                accuracy=4,
                backend="compiled",
                **q_kw,
            )
            out_ve_g.receiver_amplitudes_y.square().sum().backward()
        assert q_grad.grad is not None
        assert torch.isfinite(q_grad.grad).all(), f"R4 non-finite dLoss/dQ L={n_mech}"
        assert q_grad.grad[torch.isfinite(q)].abs().max().item() > 0.0
        for gname, g_t in (("q_k", qk_grad.grad), ("q_s", qs_grad.grad)):
            assert g_t is not None
            assert torch.isfinite(g_t).all(), f"R4 non-finite dLoss/d{gname} L={n_mech}"
            assert g_t[torch.isfinite(q)].abs().max().item() > 0.0


# ---------------------------------------------------------------------------
# Regime 5: Compound boundary & corner stress + 10x vertical fault
# ---------------------------------------------------------------------------


def test_regime5_compound_boundaries_corners_and_vertical_fault() -> None:
    """Free top + rigid base + asymmetric PML + 10x fault stays stable."""
    ny, nx = 60, 60
    h, dt, nt = 5.0, 0.0004, 2500

    v = torch.full((ny, nx), 1200.0, device=_DEVICE, dtype=torch.float32)
    rho = torch.full((ny, nx), 1000.0, device=_DEVICE, dtype=torch.float32)
    v[:, 30:] = 4800.0
    rho[:, 30:] = 5000.0

    src = deepwave.wavelets.ricker(18.0, nt, dt, 0.07, dtype=torch.float32).to(_DEVICE)
    sloc = torch.tensor([[[4, 28]]], device=_DEVICE)
    rloc = torch.tensor([[[4, 34], [54, 30]]], device=_DEVICE)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with torch.no_grad():
            out_sc = deepwave.scalar(
                v,
                h,
                dt,
                source_amplitudes=src.view(1, 1, nt),
                source_locations=sloc,
                receiver_locations=rloc,
                boundary=["free", "rigid", "pml", "pml"],
                pml_width=[0, 0, 8, 16],
                pml_freq=18.0,
                accuracy=4,
                backend="compiled",
            )
            out_ac = deepwave.acoustic(
                v,
                rho,
                h,
                dt,
                source_amplitudes_volume_rate=src.view(1, 1, nt),
                source_locations_volume_rate=sloc,
                receiver_locations_p=rloc,
                boundary=["free", "rigid", "pml", "pml"],
                pml_width=[0, 0, 8, 16],
                pml_freq=18.0,
                accuracy=4,
                backend="compiled",
            )
    # Free top + rigid bottom forms a waveguide open to left/right asymmetric PML;
    # over nt=2500 horizontally guided waves exit through the PML so late energy
    # decays well below the early arrival.
    _assert_energy_bounded_and_nontrivial(
        out_sc.receiver_amplitudes,
        [out_sc.wavefield_0],
        early_slice=slice(100, 600),
        late_slice=slice(2000, 2500),
        max_late_to_early_ratio=0.5,
        peak_bound=1e10,
        label="R5 scalar",
    )
    _assert_energy_bounded_and_nontrivial(
        out_ac.receiver_amplitudes_p,
        [out_ac.pressure_0],
        early_slice=slice(100, 600),
        late_slice=slice(2000, 2500),
        max_late_to_early_ratio=0.5,
        peak_bound=1e12,
        label="R5 acoustic",
    )

    # Elastic & viscoelastic rigid-top + rigid-bottom + asymmetric M-PML + 5x fault.
    vs = v * 0.5
    la, mu, bu = deepwave.vpvsrho_to_lambmubuoyancy(v, vs, rho)
    q_f = torch.full((ny, nx), 35.0, device=_DEVICE, dtype=torch.float32)
    q_f[:, 30:] = 150.0
    with warnings.catch_warnings(), torch.no_grad():
        warnings.simplefilter("ignore", UserWarning)
        out_el = deepwave.elastic(
            la,
            mu,
            bu,
            h,
            dt,
            source_amplitudes_y=src.view(1, 1, nt),
            source_locations_y=sloc,
            receiver_locations_y=rloc,
            boundary=["rigid", "pml", "pml", "pml"],
            pml_width=[0, 12, 8, 16],
            pml_freq=18.0,
            mpml_fraction=0.15,
            accuracy=4,
            backend="compiled",
        )
        out_ve = deepwave.viscoelastic(
            la,
            mu,
            bu,
            q_f,
            q_f,
            h,
            dt,
            q_freq=18.0,
            source_amplitudes_y=src.view(1, 1, nt),
            source_locations_y=sloc,
            receiver_locations_y=rloc,
            boundary=["rigid", "pml", "pml", "pml"],
            pml_width=[0, 12, 8, 16],
            pml_freq=18.0,
            mpml_fraction=0.15,
            accuracy=4,
            backend="compiled",
        )
    _assert_energy_bounded_and_nontrivial(
        out_el.receiver_amplitudes_y,
        [out_el.vy_0, out_el.vx_0],
        early_slice=slice(100, 600),
        late_slice=slice(2000, 2500),
        max_late_to_early_ratio=0.5,
        peak_bound=1e8,
        label="R5 elastic fault+rigid+mpml",
    )
    _assert_energy_bounded_and_nontrivial(
        out_ve.receiver_amplitudes_y,
        [out_ve.vy_0, out_ve.vx_0],
        early_slice=slice(100, 600),
        late_slice=slice(2000, 2500),
        max_late_to_early_ratio=0.5,
        peak_bound=1e8,
        label="R5 viscoelastic fault+rigid+mpml",
    )


# ---------------------------------------------------------------------------
# Regime 6: Near-critical CFL (0.97 * C_crit) on 5:1 anisotropic grids
# ---------------------------------------------------------------------------


def test_regime6_near_critical_cfl_anisotropic_grid() -> None:
    """0.97 * C_crit on a 5:1 aspect-ratio grid stays stable over 2,500 steps."""
    ny, nx = 60, 60
    dy, dx = 2.0, 10.0  # 5:1 aspect ratio
    v_val = 2000.0
    nt = 2500
    c_crit_reg = deepwave.discretisation.critical_courant_number(4, propagator="scalar")
    c_crit_stag = deepwave.discretisation.critical_courant_number(
        4, propagator="acoustic"
    )

    inv_h = (1.0 / (dy * dy) + 1.0 / (dx * dx)) ** 0.5
    dt_reg = 0.97 * c_crit_reg / (v_val * inv_h)
    dt_stag = 0.97 * c_crit_stag / (v_val * inv_h)

    v = torch.full((ny, nx), v_val, device=_DEVICE, dtype=torch.float32)
    rho = torch.full((ny, nx), 2000.0, device=_DEVICE, dtype=torch.float32)
    sloc = torch.tensor([[[30, 30]]], device=_DEVICE)
    rloc = torch.tensor([[[30, 42]]], device=_DEVICE)

    src_reg = deepwave.wavelets.ricker(15.0, nt, dt_reg, 0.08, dtype=torch.float32).to(
        _DEVICE
    )
    src_stag = deepwave.wavelets.ricker(
        15.0, nt, dt_stag, 0.08, dtype=torch.float32
    ).to(_DEVICE)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with torch.no_grad():
            out_sc = deepwave.scalar(
                v,
                [dy, dx],
                dt_reg,
                source_amplitudes=src_reg.view(1, 1, nt),
                source_locations=sloc,
                receiver_locations=rloc,
                courant_number=0.98 * c_crit_reg,
                pml_width=12,
                pml_freq=15.0,
                accuracy=4,
                backend="compiled",
            )
            out_ac = deepwave.acoustic(
                v,
                rho,
                [dy, dx],
                dt_stag,
                source_amplitudes_volume_rate=src_stag.view(1, 1, nt),
                source_locations_volume_rate=sloc,
                receiver_locations_p=rloc,
                courant_number=0.98 * c_crit_stag,
                pml_width=12,
                pml_freq=15.0,
                accuracy=4,
                backend="compiled",
            )
    # At 0.97 * C_crit on a 5:1 anisotropic grid, any CFL under-estimation blows
    # up exponentially well before step 2,500; early-vs-late energy ratio catches
    # even mild growth.
    _assert_energy_bounded_and_nontrivial(
        out_sc.receiver_amplitudes,
        [out_sc.wavefield_0],
        early_slice=slice(100, 600),
        late_slice=slice(2000, 2500),
        max_late_to_early_ratio=0.25,
        peak_bound=1e8,
        label="R6 scalar",
    )
    _assert_energy_bounded_and_nontrivial(
        out_ac.receiver_amplitudes_p,
        [out_ac.pressure_0],
        early_slice=slice(100, 600),
        late_slice=slice(2000, 2500),
        max_late_to_early_ratio=0.25,
        peak_bound=1e12,
        label="R6 acoustic",
    )

    # Elastic & elastic_vti at 0.97 * C_crit on the same 5:1 anisotropic grid.
    vs_val = 1000.0
    la_6, mu_6, bu_6 = deepwave.vpvsrho_to_lambmubuoyancy(
        v, torch.full((ny, nx), vs_val, device=_DEVICE, dtype=torch.float32), rho
    )
    c11_6, c13_6, c33_6, c55_6, _, bu_v6 = deepwave.anisotropy.thomsen_to_cij(
        v,
        torch.full((ny, nx), vs_val, device=_DEVICE, dtype=torch.float32),
        rho,
        torch.full((ny, nx), 0.15, device=_DEVICE, dtype=torch.float32),
        torch.full((ny, nx), 0.05, device=_DEVICE, dtype=torch.float32),
    )
    # VTI horizontal P speed is vp * sqrt(1 + 2*eps)
    v_vti_max = v_val * (1.0 + 2.0 * 0.15) ** 0.5
    dt_vti = 0.97 * c_crit_stag / (v_vti_max * inv_h)
    src_vti = deepwave.wavelets.ricker(15.0, nt, dt_vti, 0.08, dtype=torch.float32).to(
        _DEVICE
    )
    with warnings.catch_warnings(), torch.no_grad():
        warnings.simplefilter("ignore", UserWarning)
        out_el6 = deepwave.elastic(
            la_6,
            mu_6,
            bu_6,
            [dy, dx],
            dt_stag,
            source_amplitudes_y=src_stag.view(1, 1, nt),
            source_locations_y=sloc,
            receiver_locations_y=rloc,
            courant_number=0.98 * c_crit_stag,
            pml_width=12,
            pml_freq=15.0,
            mpml_fraction=0.1,
            accuracy=4,
            backend="compiled",
        )
        out_ev6 = deepwave.elastic_vti(
            c11_6,
            c13_6,
            c33_6,
            c55_6,
            bu_v6,
            [dy, dx],
            dt_vti,
            source_amplitudes_y=src_vti.view(1, 1, nt),
            source_locations_y=sloc,
            receiver_locations_y=rloc,
            courant_number=0.98 * c_crit_stag,
            pml_width=12,
            pml_freq=15.0,
            mpml_fraction=0.15,
            accuracy=4,
            backend="compiled",
        )
    _assert_energy_bounded_and_nontrivial(
        out_el6.receiver_amplitudes_y,
        [out_el6.vy_0, out_el6.vx_0],
        early_slice=slice(100, 600),
        late_slice=slice(2000, 2500),
        max_late_to_early_ratio=0.35,
        peak_bound=1e8,
        label="R6 elastic",
    )
    _assert_energy_bounded_and_nontrivial(
        out_ev6.receiver_amplitudes_y,
        [out_ev6.vy_0, out_ev6.vx_0],
        early_slice=slice(100, 600),
        late_slice=slice(2000, 2500),
        max_late_to_early_ratio=0.35,
        peak_bound=1e8,
        label="R6 elastic_vti",
    )


# ---------------------------------------------------------------------------
# Regime 7: Universal non-physical & adversarial input matrix
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", ["eager", "compiled"])
def test_regime7_adversarial_and_nonphysical_inputs(backend: str) -> None:
    """Rejects invalid inputs; handles zero/subnormal/nt=0/n_shots=0 cleanly."""
    sh = (12, 14)
    v = torch.full(sh, 1500.0, device=_DEVICE, dtype=torch.float32)
    rho = torch.full(sh, 2000.0, device=_DEVICE, dtype=torch.float32)
    src = torch.randn((2, 1, 5), device=_DEVICE, dtype=torch.float32)
    sloc = torch.tensor([[[5, 6]], [[6, 7]]], device=_DEVICE)
    rloc = torch.tensor([[[7, 8]], [[5, 8]]], device=_DEVICE)

    for bad_val in (float("nan"), float("inf"), float("-inf")):
        v_bad = v.clone()
        v_bad[3, 3] = bad_val
        with pytest.raises(deepwave.DeepwaveValueError, match="non-finite"):
            deepwave.scalar(
                v_bad,
                10.0,
                0.001,
                source_amplitudes=src,
                source_locations=sloc,
                pml_width=2,
                pml_freq=10.0,
                backend=backend,
            )

    rho_neg = rho.clone()
    rho_neg[4, 4] = -10.0
    with pytest.raises(deepwave.DeepwaveValueError, match="rho >= 0"):
        deepwave.acoustic(
            v,
            rho_neg,
            10.0,
            0.001,
            source_amplitudes_volume_rate=src,
            source_locations_volume_rate=sloc,
            pml_width=2,
            pml_freq=10.0,
            backend=backend,
        )

    dup_sloc = torch.tensor([[[5, 6], [5, 6]], [[6, 7], [6, 8]]], device=_DEVICE)
    with pytest.raises(deepwave.DeepwaveRuntimeError, match="unique"):
        deepwave.scalar(
            v,
            10.0,
            0.001,
            source_amplitudes=torch.randn((2, 2, 5), device=_DEVICE),
            source_locations=dup_sloc,
            pml_width=2,
            pml_freq=10.0,
            backend=backend,
        )

    part_loc = torch.tensor([[[5, deepwave.IGNORE_LOCATION]], [[6, 7]]], device=_DEVICE)
    with pytest.raises(deepwave.DeepwaveRuntimeError, match="IGNORE_LOCATION"):
        deepwave.scalar(
            v,
            10.0,
            0.001,
            source_amplitudes=src,
            source_locations=part_loc,
            pml_width=2,
            pml_freq=10.0,
            backend=backend,
        )

    oob_loc = torch.tensor([[[99, 6]], [[6, 7]]], device=_DEVICE)
    with pytest.raises(deepwave.DeepwaveRuntimeError, match="out of bounds"):
        deepwave.scalar(
            v,
            10.0,
            0.001,
            source_amplitudes=src,
            source_locations=oob_loc,
            pml_width=2,
            pml_freq=10.0,
            backend=backend,
        )

    v_zero = torch.zeros(sh, device=_DEVICE, dtype=torch.float32)
    v_sub = torch.full(sh, 1e-35, device=_DEVICE, dtype=torch.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        out_z = deepwave.scalar(
            v_zero,
            10.0,
            0.001,
            source_amplitudes=src,
            source_locations=sloc,
            receiver_locations=rloc,
            pml_width=2,
            pml_freq=10.0,
            max_vel=1500.0,
            backend=backend,
        )
        out_sub = deepwave.scalar(
            v_sub,
            10.0,
            0.001,
            source_amplitudes=src,
            source_locations=sloc,
            receiver_locations=rloc,
            pml_width=2,
            pml_freq=10.0,
            max_vel=1500.0,
            backend=backend,
        )
    assert torch.isfinite(out_z.receiver_amplitudes).all()
    assert torch.isfinite(out_sub.receiver_amplitudes).all()

    out_nt0 = deepwave.scalar(
        v,
        10.0,
        0.001,
        source_amplitudes=torch.empty((2, 1, 0), device=_DEVICE),
        source_locations=sloc,
        receiver_locations=rloc,
        pml_width=2,
        pml_freq=10.0,
        backend=backend,
    )
    assert out_nt0.receiver_amplitudes.shape == (2, 1, 0)
    out_s0 = deepwave.scalar(
        v,
        10.0,
        0.001,
        source_amplitudes=torch.empty((0, 1, 5), device=_DEVICE),
        source_locations=torch.empty((0, 1, 2), dtype=torch.long, device=_DEVICE),
        receiver_locations=torch.empty((0, 1, 2), dtype=torch.long, device=_DEVICE),
        pml_width=2,
        pml_freq=10.0,
        backend=backend,
    )
    assert out_s0.receiver_amplitudes.shape == (0, 1, 5)


# ---------------------------------------------------------------------------
# Regime 8: Long-time BACKWARD (adjoint) stability over 1,200 steps
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case",
    [
        "elastic_fluid_solid_free",
        "vti_mpml",
        "viscoelastic_low_q_l3",
        "pm_rough_topo",
        "acoustic_born",
        "elastic_f64_long_adj",
    ],
)
@pytest.mark.parametrize("device", _DEVICES)
def test_regime8_long_time_backward_adjoint_stability(case: str, device: str) -> None:
    """Adjoint time stepping remains stable, finite, and decaying over 1,000+ steps.

    A forward-stable kernel can still harbour a subtle adjoint instability (e.g.
    sign error in PML memory adjoint or unrelaxed GSLS relaxation pole) that only
    blows up past ~500 reverse time steps. ``nt=1200`` (1000 for Born/f64) on a
    compact ``44x44`` grid catches slow adjoint instabilities; a dedicated pure
    late-adjoint probe (adjoint pulse near ``t = nt - 120`` differentiated w.r.t.
    ``src`` alone, free of early forward-receiver contamination) verifies that
    late reverse-time energy ``[0:200]`` decays cleanly below 25% of early
    reverse-time energy ``[nt-450:nt-50]`` on both CPU and CUDA. Do not shrink
    ``nt`` below 1000.
    """
    dev = torch.device(device)
    ny, nx = 44, 44
    h = 5.0
    dt = 0.0004
    nt = 1000 if case in ("acoustic_born", "elastic_f64_long_adj") else 1200
    dtype = torch.float64 if case == "elastic_f64_long_adj" else torch.float32
    src = (
        deepwave.wavelets.ricker(18.0, nt, dt, 0.06, dtype=dtype)
        .to(dev)
        .view(1, 1, nt)
        .requires_grad_(True)
    )
    sl = torch.tensor([[[14, 22]]], device=dev)
    rl = torch.tensor([[[28, 18], [28, 26]]], device=dev)
    st = (
        deepwave.Storage(mode="device")
        if dtype == torch.float64
        else deepwave.Storage(mode="device", dtype=torch.bfloat16)
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        if case in ("elastic_fluid_solid_free", "elastic_f64_long_adj"):
            vp = torch.full((ny, nx), 3200.0, device=dev, dtype=dtype)
            vs = torch.full((ny, nx), 1600.0, device=dev, dtype=dtype)
            rho = torch.full((ny, nx), 2200.0, device=dev, dtype=dtype)
            vp[:6, :] = vs[:6, :] = rho[:6, :] = 0.0  # vacuum free surface
            vp[6:14, :] = 1500.0
            vs[6:14, :] = 0.0  # water layer
            rho[6:14, :] = 1000.0
            la, mu, bu = (
                t.detach().clone().requires_grad_(True)
                for t in deepwave.vpvsrho_to_lambmubuoyancy(vp, vs, rho)
            )
            out = deepwave.elastic(
                la,
                mu,
                bu,
                h,
                dt,
                source_amplitudes_y=src,
                source_locations_y=sl,
                receiver_locations_y=rl,
                pml_width=[0, 10, 10, 10],
                pml_freq=18.0,
                mpml_fraction=0.1,
                storage=st,
            )
            rec = out.receiver_amplitudes_y
            targets: tuple[torch.Tensor, ...] = (la, mu, bu, src)
        elif case == "vti_mpml":
            vp = torch.full((ny, nx), 3000.0, device=dev, dtype=torch.float32)
            vs = torch.full((ny, nx), 1400.0, device=dev, dtype=torch.float32)
            rho = torch.full((ny, nx), 2300.0, device=dev, dtype=torch.float32)
            eps = torch.full((ny, nx), 0.30, device=dev, dtype=torch.float32)
            delta = torch.full((ny, nx), -0.15, device=dev, dtype=torch.float32)
            c11_0, c13_0, c33_0, c55_0, _c66_0, bu_0 = (
                deepwave.anisotropy.thomsen_to_cij(vp, vs, rho, eps, delta)
            )
            c11, c13, c33, c55, bu = (
                t.detach().clone().requires_grad_(True)
                for t in (c11_0, c13_0, c33_0, c55_0, bu_0)
            )
            out = deepwave.elastic_vti(
                c11,
                c13,
                c33,
                c55,
                bu,
                h,
                dt,
                source_amplitudes_y=src,
                source_locations_y=sl,
                receiver_locations_y=rl,
                pml_width=10,
                pml_freq=18.0,
                mpml_fraction=0.15,
                storage=st,
            )
            rec = out.receiver_amplitudes_y
            targets = (c11, c13, c33, c55, bu, src)
        elif case == "viscoelastic_low_q_l3":
            vp = torch.full((ny, nx), 2600.0, device=dev, dtype=torch.float32)
            vs = torch.full((ny, nx), 1300.0, device=dev, dtype=torch.float32)
            rho = torch.full((ny, nx), 2100.0, device=dev, dtype=torch.float32)
            la, mu, bu = (
                t.detach().clone().requires_grad_(True)
                for t in deepwave.vpvsrho_to_lambmubuoyancy(vp, vs, rho)
            )
            qk = torch.full(
                (ny, nx), 8.0, device=dev, dtype=torch.float32, requires_grad=True
            )
            qs = torch.full(
                (ny, nx), 5.0, device=dev, dtype=torch.float32, requires_grad=True
            )
            out = deepwave.viscoelastic(
                la,
                mu,
                bu,
                qk,
                qs,
                h,
                dt,
                q_n_mechanisms=3,
                q_band=(4.0, 50.0),
                source_amplitudes_y=src,
                source_locations_y=sl,
                receiver_locations_y=rl,
                pml_width=10,
                pml_freq=18.0,
                storage=st,
            )
            rec = out.receiver_amplitudes_y
            targets = (la, mu, bu, qk, qs, src)
        elif case == "pm_rough_topo":
            vp = torch.full((ny, nx), 2600.0, device=dev, dtype=torch.float32)
            vs = torch.full((ny, nx), 1100.0, device=dev, dtype=torch.float32)
            rho = torch.full((ny, nx), 2100.0, device=dev, dtype=torch.float32)
            for j in range(nx):
                top = 5 + (j % 5)
                vp[:top, j] = vs[:top, j] = rho[:top, j] = 0.0
            la, mu, bu = (
                t.detach().clone().requires_grad_(True)
                for t in deepwave.vpvsrho_to_lambmubuoyancy(vp, vs, rho)
            )
            out = deepwave.elastic(
                la,
                mu,
                bu,
                h,
                dt,
                source_amplitudes_y=src,
                source_locations_y=sl,
                receiver_locations_y=rl,
                pml_width=[0, 10, 10, 10],
                pml_freq=18.0,
                mpml_fraction=0.1,
                surface_method="pm",
                storage=st,
            )
            rec = out.receiver_amplitudes_y
            targets = (la, mu, bu, src)
        else:
            v = torch.full(
                (ny, nx),
                2200.0,
                device=dev,
                dtype=torch.float32,
                requires_grad=True,
            )
            rho = torch.full(
                (ny, nx),
                2000.0,
                device=dev,
                dtype=torch.float32,
                requires_grad=True,
            )
            dv = torch.zeros((ny, nx), device=dev, dtype=torch.float32)
            dv[18:24, 16:28] = 200.0
            dv.requires_grad_(True)
            drho = torch.zeros(
                (ny, nx), device=dev, dtype=torch.float32, requires_grad=True
            )
            out = deepwave.acoustic_born(
                v,
                rho,
                h,
                dt,
                dv=dv,
                drho=drho,
                source_amplitudes_volume_rate=src,
                source_locations_volume_rate=sl,
                sc_receiver_locations_p=rl,
                pml_width=10,
                pml_freq=18.0,
                storage=st,
            )
            rec = out.sc_receiver_amplitudes_p
            targets = (v, rho, dv, drho, src)

        _assert_energy_bounded_and_nontrivial(
            rec,
            [],
            early_slice=slice(80, 450),
            late_slice=slice(nt - 300, nt),
            max_late_to_early_ratio=0.5,
            peak_bound=1e12,
            label=f"R8 fwd {case}/{device}",
        )
        # 1) Pure late-adjoint decay probe: inject a single reversed Ricker near
        #    t = nt - 120 (zero everywhere earlier) and differentiate w.r.t. src
        #    alone with retain_graph=True so src.grad measures pure reverse-time
        #    adjoint propagation without early-forward rec contamination.
        adj_pulse = deepwave.wavelets.ricker(18.0, nt, dt, 0.06, dtype=dtype).to(dev)
        adj_w = adj_pulse.flip(0).view(1, 1, nt)
        (g_src_pure,) = torch.autograd.grad(
            (rec * adj_w).sum(), (src,), retain_graph=True
        )
        # 2) Full model + source gradients from rec^2.
        grads = torch.autograd.grad(rec.pow(2).sum(), targets)
    for idx, g in enumerate(grads):
        assert torch.isfinite(g).all(), f"R8 bwd {case}/{device} grad[{idx}] non-finite"
        assert g.abs().max().item() > 0.0, (
            f"R8 bwd {case}/{device} grad[{idx}] vanished"
        )
    assert torch.isfinite(g_src_pure).all(), (
        f"R8 pure adjoint {case}/{device} non-finite"
    )
    e_adj_early = float(
        g_src_pure[..., nt - 450 : nt - 50].double().square().mean().item()
    )
    e_adj_late = float(g_src_pure[..., 0:200].double().square().mean().item())
    assert e_adj_early > 0.0, f"R8 pure adjoint {case}/{device}: vacuous zero early"
    adj_ratio = e_adj_late / e_adj_early
    assert adj_ratio < 0.25, (
        f"R8 pure adjoint {case}/{device}: late/early ratio {adj_ratio:.3e} >= 0.25 "
        f"(e_early={e_adj_early:.3e}, e_late={e_adj_late:.3e})"
    )


# ---------------------------------------------------------------------------
# Regime 9: 3-D long-time stability (PM topography, M-PML corners, VTI, visco)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case", ["pm_3d_topo", "vti_3d_mpml", "visco_3d_mpml"])
@pytest.mark.parametrize("device", _DEVICES)
def test_regime9_3d_long_time_stability(case: str, device: str) -> None:
    """3-D PM topography, 3-D VTI M-PML corners, and 3-D viscoelastic stay stable.

    Runs ``nt=700`` on a ``24^3`` grid (enough for >15 full domain transits
    across all 8 3-D PML/M-PML corners) and checks both non-trivial early
    arrivals and strongly decaying late-time energy on both CPU and CUDA.
    Do not shrink ``nt``.
    """
    dev = torch.device(device)
    n = 24
    h, dt, nt = 6.0, 0.0005, 700
    src = deepwave.wavelets.ricker(18.0, nt, dt, 0.07, dtype=torch.float32).to(dev)
    sl = torch.tensor([[[12, 12, 12]]], device=dev)
    rl = torch.tensor([[[12, 16, 16], [16, 12, 16]]], device=dev)

    with warnings.catch_warnings(), torch.no_grad():
        warnings.simplefilter("ignore", UserWarning)
        if case == "pm_3d_topo":
            vp = torch.full((n, n, n), 2400.0, device=dev, dtype=torch.float32)
            vs = torch.full((n, n, n), 1200.0, device=dev, dtype=torch.float32)
            rho = torch.full((n, n, n), 2000.0, device=dev, dtype=torch.float32)
            vp[:4, :, :] = vs[:4, :, :] = rho[:4, :, :] = 0.0
            vp[4:6, 8:16, 8:16] = vs[4:6, 8:16, 8:16] = rho[4:6, 8:16, 8:16] = 0.0
            la, mu, bu = deepwave.vpvsrho_to_lambmubuoyancy(vp, vs, rho)
            out = deepwave.elastic(
                la,
                mu,
                bu,
                h,
                dt,
                source_amplitudes_z=src.view(1, 1, nt),
                source_locations_z=sl,
                receiver_locations_z=rl,
                pml_width=[0, 6, 6, 6, 6, 6],
                pml_freq=18.0,
                mpml_fraction=0.1,
                surface_method="pm",
                backend="compiled",
            )
            rec, wfs = out.receiver_amplitudes_z, [out.vz_0, out.vy_0, out.vx_0]
        elif case == "vti_3d_mpml":
            vp = torch.full((n, n, n), 3000.0, device=dev, dtype=torch.float32)
            vs = torch.full((n, n, n), 1400.0, device=dev, dtype=torch.float32)
            rho = torch.full((n, n, n), 2300.0, device=dev, dtype=torch.float32)
            eps = torch.full((n, n, n), 0.30, device=dev, dtype=torch.float32)
            delta = torch.full((n, n, n), -0.15, device=dev, dtype=torch.float32)
            gamma = torch.full((n, n, n), 0.20, device=dev, dtype=torch.float32)
            c11, c13, c33, c55, c66, bu = deepwave.anisotropy.thomsen_to_cij(
                vp, vs, rho, eps, delta, gamma=gamma
            )
            out = deepwave.elastic_vti(
                c11,
                c13,
                c33,
                c55,
                bu,
                h,
                dt,
                c66=c66,
                source_amplitudes_z=src.view(1, 1, nt),
                source_locations_z=sl,
                receiver_locations_z=rl,
                pml_width=6,
                pml_freq=18.0,
                mpml_fraction=0.15,
                backend="compiled",
            )
            rec, wfs = out.receiver_amplitudes_z, [out.vz_0, out.vy_0, out.vx_0]
        else:
            vp = torch.full((n, n, n), 2600.0, device=dev, dtype=torch.float32)
            vs = torch.full((n, n, n), 1300.0, device=dev, dtype=torch.float32)
            rho = torch.full((n, n, n), 2100.0, device=dev, dtype=torch.float32)
            la, mu, bu = deepwave.vpvsrho_to_lambmubuoyancy(vp, vs, rho)
            qk = torch.full((n, n, n), 15.0, device=dev, dtype=torch.float32)
            qs = torch.full((n, n, n), 10.0, device=dev, dtype=torch.float32)
            out = deepwave.viscoelastic(
                la,
                mu,
                bu,
                qk,
                qs,
                h,
                dt,
                q_n_mechanisms=3,
                q_band=(5.0, 50.0),
                source_amplitudes_z=src.view(1, 1, nt),
                source_locations_z=sl,
                receiver_locations_z=rl,
                pml_width=6,
                pml_freq=18.0,
                mpml_fraction=0.15,
                backend="compiled",
            )
            rec, wfs = out.receiver_amplitudes_z, [out.vz_0, out.vy_0, out.vx_0]

    _assert_energy_bounded_and_nontrivial(
        rec,
        wfs,
        early_slice=slice(60, 320),
        late_slice=slice(500, 700),
        max_late_to_early_ratio=0.25,
        peak_bound=1e8,
        label=f"R9 3D {case}",
    )


# ---------------------------------------------------------------------------
# Regime 10: Grazing-incidence thin corridor along PML faces (2,000 steps)
# ---------------------------------------------------------------------------


def test_regime10_grazing_incidence_pml_strip_stability() -> None:
    """Long-time grazing-incidence wave propagation along PML faces stays stable.

    A thin ``36x160`` strip forces waves to skim nearly parallel to the top and
    bottom PML faces for >100 grid cells -- the classic configuration that
    triggers late-time grazing-incidence PML instabilities. ``nt=2000`` ensures
    the full grazing wave train traverses the corridor and exits cleanly.
    """
    ny, nx = 36, 160
    h, dt, nt = 5.0, 0.0005, 2000
    vp = torch.full((ny, nx), 2800.0, device=_DEVICE, dtype=torch.float32)
    vs = torch.full((ny, nx), 1400.0, device=_DEVICE, dtype=torch.float32)
    rho = torch.full((ny, nx), 2200.0, device=_DEVICE, dtype=torch.float32)
    la, mu, bu = deepwave.vpvsrho_to_lambmubuoyancy(vp, vs, rho)
    src = deepwave.wavelets.ricker(18.0, nt, dt, 0.07, dtype=torch.float32).to(_DEVICE)
    # Source near the left end, 3 cells from the top PML edge -> grazing incidence
    sl = torch.tensor([[[12, 16]]], device=_DEVICE)
    rl = torch.tensor([[[12, 90], [18, 130]]], device=_DEVICE)

    with warnings.catch_warnings(), torch.no_grad():
        warnings.simplefilter("ignore", UserWarning)
        out_ac = deepwave.acoustic(
            vp,
            rho,
            h,
            dt,
            source_amplitudes_volume_rate=src.view(1, 1, nt),
            source_locations_volume_rate=sl,
            receiver_locations_p=rl,
            pml_width=10,
            pml_freq=18.0,
            backend="compiled",
        )
        out_el = deepwave.elastic(
            la,
            mu,
            bu,
            h,
            dt,
            source_amplitudes_y=src.view(1, 1, nt),
            source_locations_y=sl,
            receiver_locations_y=rl,
            pml_width=10,
            pml_freq=18.0,
            mpml_fraction=0.15,
            backend="compiled",
        )
    _assert_energy_bounded_and_nontrivial(
        out_ac.receiver_amplitudes_p,
        [out_ac.pressure_0],
        early_slice=slice(150, 900),
        late_slice=slice(1500, 2000),
        max_late_to_early_ratio=0.1,
        peak_bound=1e12,
        label="R10 grazing acoustic",
    )
    _assert_energy_bounded_and_nontrivial(
        out_el.receiver_amplitudes_y,
        [out_el.vy_0, out_el.vx_0],
        early_slice=slice(150, 900),
        late_slice=slice(1500, 2000),
        max_late_to_early_ratio=0.1,
        peak_bound=1e8,
        label="R10 grazing elastic+mpml",
    )


# ---------------------------------------------------------------------------
# Regime 11: GPU long-time extreme stability & 3-D long-time backward stability
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "case",
    ["waveguide_6500x", "vti_triplication", "visco_q3_jumps", "grazing_strip"],
)
def test_regime11_gpu_long_time_extreme_stability(case: str) -> None:
    """CUDA engine stays stable across 2,000-2,500 steps in extreme 2-D regimes.

    Regimes 1/3/4/10 above run on CPU; this verifies the CUDA kernels under the
    same extreme contrasts (6,500x density jump, VTI triplication, Q=3..inf
    jumps, grazing incidence) with ``nt=2000..2500`` so late-time GPU-only
    instabilities or float32 FMA drift cannot hide. Do not shrink ``nt``.
    """
    dev = torch.device("cuda")
    with warnings.catch_warnings(), torch.no_grad():
        warnings.simplefilter("ignore", UserWarning)
        if case == "waveguide_6500x":
            ny, nx, h, dt, nt = 64, 64, 5.0, 0.0004, 2500
            vp = torch.full((ny, nx), 5500.0, device=dev, dtype=torch.float32)
            vs = torch.full((ny, nx), 3200.0, device=dev, dtype=torch.float32)
            rho = torch.full((ny, nx), 2700.0, device=dev, dtype=torch.float32)
            vp[18:20, :], vs[18:20, :], rho[18:20, :] = 340.0, 0.0, 1.2
            vp[20:21, :], vs[20:21, :], rho[20:21, :] = 5900.0, 3200.0, 7800.0
            vp[21:24, :], vs[21:24, :], rho[21:24, :] = 1500.0, 0.0, 1000.0
            la, mu, bu = deepwave.vpvsrho_to_lambmubuoyancy(vp, vs, rho)
            src = deepwave.wavelets.ricker(20.0, nt, dt, 0.06, dtype=torch.float32).to(
                dev
            )
            out = deepwave.elastic(
                la,
                mu,
                bu,
                h,
                dt,
                source_amplitudes_y=src.view(1, 1, nt),
                source_locations_y=torch.tensor([[[28, 28]]], device=dev),
                receiver_locations_y=torch.tensor([[[16, 40], [32, 44]]], device=dev),
                pml_width=12,
                pml_freq=20.0,
                mpml_fraction=0.15,
                accuracy=4,
            )
            _assert_energy_bounded_and_nontrivial(
                out.receiver_amplitudes_y,
                [out.vy_0, out.vx_0],
                early_slice=slice(100, 600),
                late_slice=slice(2000, 2500),
                max_late_to_early_ratio=0.5,
                peak_bound=1e6,
                label="R11 GPU waveguide",
            )
        elif case == "vti_triplication":
            ny, nx, h, dt, nt = 64, 64, 5.0, 0.0004, 2500
            c11, c13, c33, c55, _, bu = deepwave.anisotropy.thomsen_to_cij(
                torch.full((ny, nx), 3200.0, device=dev, dtype=torch.float32),
                torch.full((ny, nx), 1500.0, device=dev, dtype=torch.float32),
                torch.full((ny, nx), 2400.0, device=dev, dtype=torch.float32),
                torch.full((ny, nx), 0.35, device=dev, dtype=torch.float32),
                torch.full((ny, nx), -0.25, device=dev, dtype=torch.float32),
            )
            src = deepwave.wavelets.ricker(15.0, nt, dt, 0.08, dtype=torch.float32).to(
                dev
            )
            out = deepwave.elastic_vti(
                c11,
                c13,
                c33,
                c55,
                bu,
                h,
                dt,
                source_amplitudes_y=src.view(1, 1, nt),
                source_locations_y=torch.tensor([[[24, 32]]], device=dev),
                receiver_locations_y=torch.tensor([[[40, 32], [24, 48]]], device=dev),
                pml_width=14,
                pml_freq=15.0,
                mpml_fraction=0.15,
            )
            _assert_energy_bounded_and_nontrivial(
                out.receiver_amplitudes_y,
                [out.vy_0],
                early_slice=slice(100, 700),
                late_slice=slice(2000, 2500),
                max_late_to_early_ratio=0.5,
                peak_bound=1e6,
                label="R11 GPU VTI triplication",
            )
        elif case == "visco_q3_jumps":
            ny, nx, h, dt, nt = 52, 52, 5.0, 0.0005, 2000
            la, mu, bu = deepwave.vpvsrho_to_lambmubuoyancy(
                torch.full((ny, nx), 2400.0, device=dev, dtype=torch.float32),
                torch.full((ny, nx), 1300.0, device=dev, dtype=torch.float32),
                torch.full((ny, nx), 2100.0, device=dev, dtype=torch.float32),
            )
            q = torch.full((ny, nx), float("inf"), device=dev, dtype=torch.float32)
            q[20:22, :] = 3.0
            q[22:24, :] = 1e4
            q[24:26, :] = 3.0
            src = deepwave.wavelets.ricker(15.0, nt, dt, 0.08, dtype=torch.float32).to(
                dev
            )
            out = deepwave.viscoelastic(
                la,
                mu,
                bu,
                q,
                q,
                h,
                dt,
                q_n_mechanisms=3,
                q_band=(3.0, 60.0),
                source_amplitudes_y=src.view(1, 1, nt),
                source_locations_y=torch.tensor([[[16, 20]]], device=dev),
                receiver_locations_y=torch.tensor([[[32, 34]]], device=dev),
                pml_width=10,
                pml_freq=15.0,
            )
            _assert_energy_bounded_and_nontrivial(
                out.receiver_amplitudes_y,
                [out.vy_0],
                early_slice=slice(100, 600),
                late_slice=slice(1500, 2000),
                max_late_to_early_ratio=0.25,
                peak_bound=1e6,
                label="R11 GPU visco Q=3..inf L=3",
            )
        else:
            ny, nx, h, dt, nt = 36, 160, 5.0, 0.0005, 2000
            la, mu, bu = deepwave.vpvsrho_to_lambmubuoyancy(
                torch.full((ny, nx), 2800.0, device=dev, dtype=torch.float32),
                torch.full((ny, nx), 1400.0, device=dev, dtype=torch.float32),
                torch.full((ny, nx), 2200.0, device=dev, dtype=torch.float32),
            )
            src = deepwave.wavelets.ricker(18.0, nt, dt, 0.07, dtype=torch.float32).to(
                dev
            )
            out = deepwave.elastic(
                la,
                mu,
                bu,
                h,
                dt,
                source_amplitudes_y=src.view(1, 1, nt),
                source_locations_y=torch.tensor([[[12, 16]]], device=dev),
                receiver_locations_y=torch.tensor([[[12, 90], [18, 130]]], device=dev),
                pml_width=10,
                pml_freq=18.0,
                mpml_fraction=0.15,
            )
            _assert_energy_bounded_and_nontrivial(
                out.receiver_amplitudes_y,
                [out.vy_0, out.vx_0],
                early_slice=slice(150, 900),
                late_slice=slice(1500, 2000),
                max_late_to_early_ratio=0.1,
                peak_bound=1e8,
                label="R11 GPU grazing elastic+mpml",
            )


@pytest.mark.parametrize("case", ["pm_3d_topo_bwd", "vti_3d_mpml_bwd", "visco_3d_bwd"])
@pytest.mark.parametrize("device", _DEVICES)
def test_regime12_3d_long_time_backward_adjoint_stability(
    case: str, device: str
) -> None:
    """3-D long-time forward + backward adjoints stay bounded with live gradients.

    Runs ``nt=260`` on an ``18^3`` volume (multiple 3-D corner/surface transits
    in both forward and reverse time) so any 3-D reverse-time PML/M-PML/PM or
    GSLS adjoint blow-up surfaces as either non-finite gradients or growing
    late-adjoint energy. Do not shrink ``nt`` below 200.
    """
    dev = torch.device(device)
    n, h, dt, nt = 18, 6.0, 0.0005, 260
    dtype = torch.float32
    src = (
        deepwave.wavelets.ricker(18.0, nt, dt, 0.04, dtype=dtype)
        .to(dev)
        .view(1, 1, nt)
        .requires_grad_(True)
    )
    sl = torch.tensor([[[9, 9, 9]]], device=dev)
    rl = torch.tensor([[[9, 12, 12], [12, 9, 12]]], device=dev)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        if case == "pm_3d_topo_bwd":
            vp = torch.full((n, n, n), 2400.0, device=dev, dtype=dtype)
            vs = torch.full((n, n, n), 1200.0, device=dev, dtype=dtype)
            rho = torch.full((n, n, n), 2000.0, device=dev, dtype=dtype)
            vp[:3, :, :] = vs[:3, :, :] = rho[:3, :, :] = 0.0
            vp[3:5, 6:12, 6:12] = vs[3:5, 6:12, 6:12] = rho[3:5, 6:12, 6:12] = 0.0
            la, mu, bu = (
                t.detach().requires_grad_(True)
                for t in deepwave.vpvsrho_to_lambmubuoyancy(vp, vs, rho)
            )
            out = deepwave.elastic(
                la,
                mu,
                bu,
                h,
                dt,
                source_amplitudes_z=src * 1e5,
                source_locations_z=sl,
                receiver_locations_z=rl,
                pml_width=[0, 5, 5, 5, 5, 5],
                pml_freq=18.0,
                mpml_fraction=0.1,
                surface_method="pm",
                backend="compiled",
            )
            rec = out.receiver_amplitudes_z
            targets = (la, mu, bu, src)
        elif case == "vti_3d_mpml_bwd":
            c11, c13, c33, c55, c66, bu = (
                t.detach().requires_grad_(True)
                for t in deepwave.anisotropy.thomsen_to_cij(
                    torch.full((n, n, n), 3000.0, device=dev, dtype=dtype),
                    torch.full((n, n, n), 1400.0, device=dev, dtype=dtype),
                    torch.full((n, n, n), 2300.0, device=dev, dtype=dtype),
                    torch.full((n, n, n), 0.30, device=dev, dtype=dtype),
                    torch.full((n, n, n), -0.15, device=dev, dtype=dtype),
                    gamma=torch.full((n, n, n), 0.20, device=dev, dtype=dtype),
                )
            )
            out = deepwave.elastic_vti(
                c11,
                c13,
                c33,
                c55,
                bu,
                h,
                dt,
                c66=c66,
                source_amplitudes_z=src * 1e5,
                source_locations_z=sl,
                receiver_locations_z=rl,
                pml_width=5,
                pml_freq=18.0,
                mpml_fraction=0.15,
                backend="compiled",
            )
            rec = out.receiver_amplitudes_z
            targets = (c11, c13, c33, c55, c66, bu, src)
        else:
            la, mu, bu = (
                t.detach().requires_grad_(True)
                for t in deepwave.vpvsrho_to_lambmubuoyancy(
                    torch.full((n, n, n), 2600.0, device=dev, dtype=dtype),
                    torch.full((n, n, n), 1300.0, device=dev, dtype=dtype),
                    torch.full((n, n, n), 2100.0, device=dev, dtype=dtype),
                )
            )
            qk = torch.full(
                (n, n, n), 15.0, device=dev, dtype=dtype, requires_grad=True
            )
            qs = torch.full(
                (n, n, n), 10.0, device=dev, dtype=dtype, requires_grad=True
            )
            out = deepwave.viscoelastic(
                la,
                mu,
                bu,
                qk,
                qs,
                h,
                dt,
                q_n_mechanisms=3,
                q_band=(5.0, 50.0),
                source_amplitudes_z=src * 1e5,
                source_locations_z=sl,
                receiver_locations_z=rl,
                pml_width=5,
                pml_freq=18.0,
                mpml_fraction=0.15,
                backend="compiled",
            )
            rec = out.receiver_amplitudes_z
            targets = (la, mu, bu, qk, qs, src)

        _assert_energy_bounded_and_nontrivial(
            rec,
            [],
            early_slice=slice(40, 150),
            late_slice=slice(200, nt),
            max_late_to_early_ratio=0.5,
            peak_bound=1e12,
            label=f"R12 3D fwd {case}/{device}",
        )
        adj_pulse = (
            deepwave.wavelets.ricker(18.0, nt, dt, 0.04, dtype=dtype)
            .to(dev)
            .flip(0)
            .view(1, 1, nt)
        )
        (g_src_pure,) = torch.autograd.grad(
            (rec * adj_pulse).sum(), (src,), retain_graph=True
        )
        grads = torch.autograd.grad(rec.pow(2).sum(), targets)

    for idx, g in enumerate(grads):
        assert torch.isfinite(g).all(), (
            f"R12 3D bwd {case}/{device} g[{idx}] non-finite"
        )
        assert g.abs().max().item() > 0.0, (
            f"R12 3D bwd {case}/{device} g[{idx}] vanished"
        )
    assert torch.isfinite(g_src_pure).all()
    e_adj_early = float(
        g_src_pure[..., nt - 160 : nt - 30].double().square().mean().item()
    )
    e_adj_late = float(g_src_pure[..., 0:60].double().square().mean().item())
    assert e_adj_early > 0.0
    adj_ratio = e_adj_late / e_adj_early
    assert adj_ratio < 0.5, (
        f"R12 3D pure adjoint {case}/{device}: ratio={adj_ratio:.3e}"
    )
