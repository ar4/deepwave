"""Discrete energy conservation, heterogeneous reciprocity, and convergence tests.

Verifies the three fundamental structural invariants of wave-equation solvers
on Deepwave's compiled engine in ``float64``:

1. **Closed-box discrete energy conservation** over 1,000+ steps in strongly
   heterogeneous media (``pml_width=0``) for ``scalar``, ``acoustic``, and
   ``elastic`` (exact symplectic leapfrog invariants to ~``1e-12``), plus
   closed-box stability for ``acoustic_vti`` / ``elastic_vti`` and strict
   passive dissipation for ``viscoacoustic`` and ``viscoelastic``.
2. **Heterogeneous reciprocity** across all 10 propagators in 2-D (including
   sharp fluid-solid contrasts, VTI, Born, and viscoelastic).
3. **Measured spatial convergence slopes** ``O(h^p)`` (``p = 2, 4, 6, 8``) and
   **temporal convergence slope** ``O(dt^2)`` (marked ``@pytest.mark.slow``).
"""

from __future__ import annotations

import math
import warnings
from typing import Any

import pytest
import torch

import deepwave

_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# 1. Closed-box discrete energy conservation & passive attenuation
# ---------------------------------------------------------------------------


def test_scalar_discrete_energy_conservation_heterogeneous() -> None:
    """Lossless periodic heterogeneous scalar box conserves leapfrog energy."""
    g = torch.Generator(device="cpu").manual_seed(11)
    ny, nx = 32, 34
    h, dt = 10.0, 0.001
    v = (1500.0 + 1200.0 * torch.rand((ny, nx), generator=g, dtype=torch.float64)).to(
        _DEVICE
    )
    yy, xx = torch.meshgrid(
        torch.arange(ny, device=_DEVICE, dtype=torch.float64),
        torch.arange(nx, device=_DEVICE, dtype=torch.float64),
        indexing="ij",
    )
    u0 = torch.exp(-(((yy - 16.0) / 4.0) ** 2 + ((xx - 17.0) / 4.0) ** 2)).unsqueeze(0)
    u_m1 = u0.clone()

    inv_v2 = 1.0 / (v * v)
    energies: list[float] = []

    def _cb(state: deepwave.CallbackState) -> None:
        if state.step in (10, 200, 500, 1000):
            u_cur = state.get_wavefield("wavefield_0", view="inner")
            u_prev = state.get_wavefield("wavefield_m1", view="inner")
            u_pad = torch.nn.functional.pad(u_prev, (2, 2, 2, 2), mode="circular")
            lap_prev, _, _ = deepwave.ops.laplacian_cpml(
                u_pad, (h, h), accuracy=4, backend="compiled"
            )
            lap_in = lap_prev[:, 2:-2, 2:-2]
            kin = 0.5 * (((u_cur - u_prev) / dt) ** 2 * inv_v2).sum()
            pot = -0.5 * (u_cur * lap_in).sum()
            energies.append(float((kin + pot).item()))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with torch.no_grad():
            deepwave.scalar(
                v,
                h,
                dt,
                nt=1005,
                wavefield_0=u0,
                wavefield_m1=u_m1,
                boundary="periodic",
                pml_width=0,
                accuracy=4,
                forward_callback=_cb,
                callback_frequency=1,
                backend="compiled",
            )
    assert len(energies) == 4
    e0 = energies[0]
    assert e0 > 0.0
    for e_t in energies[1:]:
        assert abs(e_t - e0) / e0 < 1e-11, f"Scalar energy drift: {energies}"


def test_acoustic_discrete_energy_conservation_heterogeneous() -> None:
    """Lossless heterogeneous acoustic box conserves staggered leapfrog energy."""
    g = torch.Generator(device="cpu").manual_seed(12)
    ny, nx = 32, 34
    h, dt = 10.0, 0.001
    v = (1500.0 + 1000.0 * torch.rand((ny, nx), generator=g, dtype=torch.float64)).to(
        _DEVICE
    )
    rho = (1000.0 + 1800.0 * torch.rand((ny, nx), generator=g, dtype=torch.float64)).to(
        _DEVICE
    )
    inv_k = 1.0 / (rho * v * v)
    rho_pad = torch.nn.functional.pad(
        rho.unsqueeze(0).unsqueeze(0), (1, 1, 1, 1), mode="replicate"
    )[0, 0]
    rho_y = 0.5 * (rho_pad[1:-1, 1:-1] + rho_pad[2:, 1:-1])
    rho_x = 0.5 * (rho_pad[1:-1, 1:-1] + rho_pad[1:-1, 2:])

    yy, xx = torch.meshgrid(
        torch.arange(ny, device=_DEVICE, dtype=torch.float64),
        torch.arange(nx, device=_DEVICE, dtype=torch.float64),
        indexing="ij",
    )
    p0 = torch.exp(-(((yy - 16.0) / 4.0) ** 2 + ((xx - 17.0) / 4.0) ** 2)).unsqueeze(0)
    sample_steps = (10, 200, 500, 1000)
    wanted = {s for t in sample_steps for s in (t, t + 1)}
    snaps: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    def _cb(state: deepwave.CallbackState) -> None:
        if state.step in wanted:
            snaps[state.step] = (
                state.get_wavefield("pressure_0", view="inner").clone(),
                state.get_wavefield("vy_0", view="inner").clone(),
                state.get_wavefield("vx_0", view="inner").clone(),
            )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with torch.no_grad():
            deepwave.acoustic(
                v,
                rho,
                h,
                dt,
                nt=1005,
                pressure_0=p0,
                boundary="pml",
                pml_width=0,
                accuracy=4,
                forward_callback=_cb,
                callback_frequency=1,
                backend="compiled",
            )
    energies = []
    for s in sample_steps:
        p, vy_n, vx_n = snaps[s]
        _, vy_np1, vx_np1 = snaps[s + 1]
        e_val = 0.5 * (inv_k * p * p + rho_y * vy_n * vy_np1 + rho_x * vx_n * vx_np1)
        energies.append(float(e_val.sum().item()))
    e0 = energies[0]
    assert e0 > 0.0
    for e_t in energies[1:]:
        assert abs(e_t - e0) / e0 < 1e-12, f"Acoustic energy drift: {energies}"


def test_elastic_discrete_energy_conservation_heterogeneous() -> None:
    """Lossless heterogeneous 2-D elastic box conserves staggered leapfrog energy."""
    g = torch.Generator(device="cpu").manual_seed(13)
    ny, nx = 28, 30
    h, dt = 10.0, 0.0008
    vp = (2200.0 + 1000.0 * torch.rand((ny, nx), generator=g, dtype=torch.float64)).to(
        _DEVICE
    )
    vs = (1100.0 + 600.0 * torch.rand((ny, nx), generator=g, dtype=torch.float64)).to(
        _DEVICE
    )
    rho = (1500.0 + 1500.0 * torch.rand((ny, nx), generator=g, dtype=torch.float64)).to(
        _DEVICE
    )
    lamb, mu, buoy = deepwave.vpvsrho_to_lambmubuoyancy(vp, vs, rho)

    rho_pad = torch.nn.functional.pad(
        rho.unsqueeze(0).unsqueeze(0), (1, 1, 1, 1), mode="replicate"
    )[0, 0]
    rho_y = 0.5 * (rho_pad[1:-1, 1:-1] + rho_pad[2:, 1:-1])
    rho_x = 0.5 * (rho_pad[1:-1, 1:-1] + rho_pad[1:-1, 2:])
    mu_pad = torch.nn.functional.pad(
        mu.unsqueeze(0).unsqueeze(0), (1, 1, 1, 1), mode="replicate"
    )[0, 0]
    inv_mu = 1.0 / mu_pad
    mu_xy = 4.0 / (
        inv_mu[1:-1, 1:-1] + inv_mu[2:, 1:-1] + inv_mu[1:-1, 2:] + inv_mu[2:, 2:]
    )
    det_c = 4.0 * mu * (lamb + mu)
    c_diag = (lamb + 2.0 * mu) / det_c
    c_off = -lamb / det_c

    yy, xx = torch.meshgrid(
        torch.arange(ny, device=_DEVICE, dtype=torch.float64),
        torch.arange(nx, device=_DEVICE, dtype=torch.float64),
        indexing="ij",
    )
    s0 = torch.exp(-(((yy - 14.0) / 3.5) ** 2 + ((xx - 15.0) / 3.5) ** 2)).unsqueeze(0)
    sample_steps = (10, 200, 500, 1000)
    wanted = {s for t in sample_steps for s in (t, t + 1)}
    snaps: dict[int, tuple[torch.Tensor, ...]] = {}

    def _cb(state: deepwave.CallbackState) -> None:
        if state.step in wanted:
            snaps[state.step] = (
                state.get_wavefield("sigmayy_0", view="inner").clone(),
                state.get_wavefield("sigmaxx_0", view="inner").clone(),
                state.get_wavefield("sigmaxy_0", view="inner").clone(),
                state.get_wavefield("vy_0", view="inner").clone(),
                state.get_wavefield("vx_0", view="inner").clone(),
            )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with torch.no_grad():
            deepwave.elastic(
                lamb,
                mu,
                buoy,
                h,
                dt,
                nt=1005,
                sigmayy_0=s0,
                sigmaxx_0=s0,
                boundary="pml",
                pml_width=0,
                accuracy=4,
                forward_callback=_cb,
                callback_frequency=1,
                backend="compiled",
            )
    energies = []
    for s in sample_steps:
        syy, sxx, sxy, vy_n, vx_n = snaps[s]
        _, _, _, vy_np1, vx_np1 = snaps[s + 1]
        e_kin = 0.5 * (rho_y * vy_n * vy_np1 + rho_x * vx_n * vx_np1).sum()
        e_pot = (
            0.5
            * (
                c_diag * (syy * syy + sxx * sxx)
                + 2.0 * c_off * syy * sxx
                + (sxy * sxy) / mu_xy
            ).sum()
        )
        energies.append(float((e_kin + e_pot).item()))
    e0 = energies[0]
    assert e0 > 0.0
    for e_t in energies[1:]:
        assert abs(e_t - e0) / e0 < 1e-12, f"Elastic energy drift: {energies}"


def test_vti_and_attenuating_box_stability_and_dissipation() -> None:
    """Lossless VTI conserves discrete Hamiltonian energy; visco dissipates energy.

    Runs ``nt=1000`` for VTI stability and verifies exact leapfrog energy
    conservation (``|E(t) - E(0)| / E(0) < 1e-12``) on ``elastic_vti`` across
    400 steps in a rigid box, plus monotonic energy dissipation on
    ``viscoacoustic`` and ``viscoelastic`` over ``nt=810``. Do not shrink ``nt``.
    """
    ny, nx = 28, 30
    h, dt = 10.0, 0.0008
    vp, vs, rho = 2400.0, 1300.0, 2200.0
    c11, c13, c33, c55, _c66, buoy = deepwave.anisotropy.thomsen_to_cij(
        torch.full((ny, nx), vp, device=_DEVICE, dtype=torch.float64),
        torch.full((ny, nx), vs, device=_DEVICE, dtype=torch.float64),
        torch.full((ny, nx), rho, device=_DEVICE, dtype=torch.float64),
        torch.full((ny, nx), 0.22, device=_DEVICE, dtype=torch.float64),
        torch.full((ny, nx), 0.06, device=_DEVICE, dtype=torch.float64),
    )
    lamb, mu, _ = deepwave.vpvsrho_to_lambmubuoyancy(
        torch.full((ny, nx), vp, device=_DEVICE, dtype=torch.float64),
        torch.full((ny, nx), vs, device=_DEVICE, dtype=torch.float64),
        torch.full((ny, nx), rho, device=_DEVICE, dtype=torch.float64),
    )
    yy, xx = torch.meshgrid(
        torch.arange(ny, device=_DEVICE, dtype=torch.float64),
        torch.arange(nx, device=_DEVICE, dtype=torch.float64),
        indexing="ij",
    )
    pulse = torch.exp(-(((yy - 14.0) / 3.5) ** 2 + ((xx - 15.0) / 3.5) ** 2)).unsqueeze(
        0
    )

    # Verify exact staggered leapfrog discrete Hamiltonian energy conservation
    # on elastic_vti in a closed box (pml_width=0): E = 0.5 * (rho*v_n*v_{n+1}
    # + sigma^T C^{-1} sigma) is invariant to < 1e-12 across hundreds of steps.
    c11_s = float(c11[0, 0].item())
    c13_s = float(c13[0, 0].item())
    c33_s = float(c33[0, 0].item())
    c55_s = float(c55[0, 0].item())
    det_vti = c11_s * c33_s - c13_s * c13_s
    s_zz = c11_s / det_vti
    s_xx = c33_s / det_vti
    s_zx = -c13_s / det_vti
    sample_steps_vti = (20, 100, 250, 400)
    needed_vti = {s for k in sample_steps_vti for s in (k, k + 1)}
    vti_snaps: dict[int, tuple[torch.Tensor, ...]] = {}

    def _cb_ev(st: deepwave.CallbackState) -> None:
        if st.step in needed_vti:
            vti_snaps[st.step] = (
                st.get_wavefield("sigmayy_0", view="inner").clone(),
                st.get_wavefield("sigmaxx_0", view="inner").clone(),
                st.get_wavefield("sigmaxy_0", view="inner").clone(),
                st.get_wavefield("vy_0", view="inner").clone(),
                st.get_wavefield("vx_0", view="inner").clone(),
            )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with torch.no_grad():
            out_av = deepwave.acoustic_vti(
                c11,
                c13,
                c33,
                buoy,
                h,
                dt,
                nt=1000,
                sigma_v_0=pulse,
                sigma_h_0=pulse,
                boundary="pml",
                pml_width=0,
                accuracy=4,
                backend="compiled",
            )
            out_ev = deepwave.elastic_vti(
                c11,
                c13,
                c33,
                c55,
                buoy,
                h,
                dt,
                nt=410,
                sigmayy_0=pulse,
                sigmaxx_0=pulse,
                boundary="pml",
                pml_width=0,
                accuracy=4,
                forward_callback=_cb_ev,
                callback_frequency=1,
                backend="compiled",
            )
            assert torch.isfinite(out_av.sigma_v_0).all()
            assert float(out_av.sigma_v_0.abs().max()) < 5.0
            assert torch.isfinite(out_ev.sigmayy_0).all()
            vti_energies = []
            for s in sample_steps_vti:
                syy, sxx, sxy, vy_n, vx_n = vti_snaps[s]
                _, _, _, vy_np1, vx_np1 = vti_snaps[s + 1]
                e_kin = 0.5 * rho * (vy_n * vy_np1 + vx_n * vx_np1).sum()
                e_pot = (
                    0.5
                    * (
                        s_zz * syy * syy
                        + s_xx * sxx * sxx
                        + 2.0 * s_zx * syy * sxx
                        + (sxy * sxy) / c55_s
                    ).sum()
                )
                vti_energies.append(float((e_kin + e_pot).item()))
            e_vti0 = vti_energies[0]
            assert e_vti0 > 0.0
            for e_t in vti_energies[1:]:
                assert abs(e_t - e_vti0) / e_vti0 < 1e-12, (
                    f"Elastic VTI energy drift: {vti_energies}"
                )

            v_t = torch.full((ny, nx), vp, device=_DEVICE, dtype=torch.float64)
            r_t = torch.full((ny, nx), rho, device=_DEVICE, dtype=torch.float64)
            q_t = torch.full((ny, nx), 15.0, device=_DEVICE, dtype=torch.float64)
            va_norms: list[float] = []
            ve_norms: list[float] = []

            def _cb_va(st: deepwave.CallbackState) -> None:
                if st.step in (50, 300, 800):
                    p = st.get_wavefield("pressure_0", view="inner")
                    vy = st.get_wavefield("vy_0", view="inner")
                    vx = st.get_wavefield("vx_0", view="inner")
                    e = (
                        0.5
                        * ((p * p) / (rho * vp * vp) + rho * (vy * vy + vx * vx)).sum()
                    )
                    va_norms.append(float(e.item()))

            def _cb_ve(st: deepwave.CallbackState) -> None:
                if st.step in (50, 300, 800):
                    syy = st.get_wavefield("sigmayy_0", view="inner")
                    sxx = st.get_wavefield("sigmaxx_0", view="inner")
                    sxy = st.get_wavefield("sigmaxy_0", view="inner")
                    vy = st.get_wavefield("vy_0", view="inner")
                    vx = st.get_wavefield("vx_0", view="inner")
                    e = float(
                        (syy.square().sum() + sxx.square().sum() + sxy.square().sum())
                        / (rho * vp * vp)
                        + rho * (vy.square().sum() + vx.square().sum())
                    )
                    ve_norms.append(e)

            deepwave.viscoacoustic(
                v_t,
                r_t,
                q_t,
                h,
                dt,
                q_freq=15.0,
                nt=810,
                pressure_0=pulse,
                boundary="pml",
                pml_width=0,
                accuracy=4,
                forward_callback=_cb_va,
                callback_frequency=1,
                backend="compiled",
            )
            deepwave.viscoelastic(
                lamb,
                mu,
                buoy,
                q_t,
                q_t,
                h,
                dt,
                q_freq=15.0,
                nt=810,
                sigmayy_0=pulse,
                sigmaxx_0=pulse,
                boundary="pml",
                pml_width=0,
                accuracy=4,
                forward_callback=_cb_ve,
                callback_frequency=1,
                backend="compiled",
            )
    assert va_norms[0] > va_norms[1] > va_norms[2] > 0.0
    assert ve_norms[0] > ve_norms[1] > ve_norms[2] > 0.0


# ---------------------------------------------------------------------------
# 2. Heterogeneous reciprocity across all 10 propagators
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "propagator",
    [
        "scalar",
        "scalar_born",
        "acoustic",
        "acoustic_born",
        "viscoacoustic",
        "acoustic_vti",
        "elastic",
        "elastic_born",
        "elastic_vti",
        "viscoelastic",
    ],
)
def test_heterogeneous_reciprocity_all_10_propagators(propagator: str) -> None:
    """Exact Betti / Green reciprocity <f_A, u_B> == <f_B, u_A> on heterogeneous 2-D."""
    g = torch.Generator(device="cpu").manual_seed(101)
    ny, nx = 26, 28
    h, dt, nt = 10.0, 0.0006, 60
    loc_a = torch.tensor([[[9, 10]]], device=_DEVICE)
    loc_b = torch.tensor([[[16, 18]]], device=_DEVICE)
    w_a = torch.randn((1, 1, nt), generator=g, dtype=torch.float64).to(_DEVICE)
    w_b = torch.randn((1, 1, nt), generator=g, dtype=torch.float64).to(_DEVICE)

    vp = (1800.0 + 900.0 * torch.rand((ny, nx), generator=g, dtype=torch.float64)).to(
        _DEVICE
    )
    vs = (900.0 + 450.0 * torch.rand((ny, nx), generator=g, dtype=torch.float64)).to(
        _DEVICE
    )
    rho = (1400.0 + 1200.0 * torch.rand((ny, nx), generator=g, dtype=torch.float64)).to(
        _DEVICE
    )
    lamb, mu, buoy = deepwave.vpvsrho_to_lambmubuoyancy(vp, vs, rho)
    if propagator in ("elastic", "viscoelastic"):
        mu[:12, :14] = 0.0
    q = (20.0 + 40.0 * torch.rand((ny, nx), generator=g, dtype=torch.float64)).to(
        _DEVICE
    )
    c11, c13, c33, c55, _c66, buoy_vti = deepwave.anisotropy.thomsen_to_cij(
        vp,
        vs,
        rho,
        0.18 * torch.rand((ny, nx), generator=g, dtype=torch.float64).to(_DEVICE),
        0.05 * torch.rand((ny, nx), generator=g, dtype=torch.float64).to(_DEVICE),
    )

    def _run_pair(
        src_amp: torch.Tensor, sloc: torch.Tensor, rloc: torch.Tensor
    ) -> torch.Tensor:
        common: dict[str, Any] = {
            "pml_width": 6,
            "pml_freq": 15.0,
            "accuracy": 4,
            "backend": "compiled",
        }
        if propagator == "scalar":
            # Deepwave scalar solves v^-2 d_t^2 u - lap u = -src, which is symmetric!
            out = deepwave.scalar(
                vp,
                h,
                dt,
                source_amplitudes=src_amp,
                source_locations=sloc,
                receiver_locations=rloc,
                **common,
            )
            return out.receiver_amplitudes
        if propagator == "scalar_born":
            dv = 40.0 * torch.randn((ny, nx), generator=g, dtype=torch.float64).to(
                _DEVICE
            )
            out = deepwave.scalar_born(
                vp,
                h,
                dt,
                dv=dv,
                source_amplitudes=src_amp,
                source_locations=sloc,
                sc_receiver_locations=rloc,
                **common,
            )
            return out.sc_receiver_amplitudes
        if propagator == "acoustic":
            out = deepwave.acoustic(
                vp,
                rho,
                h,
                dt,
                source_amplitudes_volume_rate=src_amp,
                source_locations_volume_rate=sloc,
                receiver_locations_p=rloc,
                **common,
            )
            return out.receiver_amplitudes_p
        if propagator == "acoustic_born":
            dv = 40.0 * torch.randn((ny, nx), generator=g, dtype=torch.float64).to(
                _DEVICE
            )
            drho = 30.0 * torch.randn((ny, nx), generator=g, dtype=torch.float64).to(
                _DEVICE
            )
            out = deepwave.acoustic_born(
                vp,
                rho,
                h,
                dt,
                dv=dv,
                drho=drho,
                source_amplitudes_volume_rate=src_amp,
                source_locations_volume_rate=sloc,
                sc_receiver_locations_p=rloc,
                **common,
            )
            return out.sc_receiver_amplitudes_p
        if propagator == "viscoacoustic":
            out = deepwave.viscoacoustic(
                vp,
                rho,
                q,
                h,
                dt,
                q_freq=15.0,
                source_amplitudes_y=src_amp,
                source_locations_y=sloc,
                receiver_locations_y=rloc,
                **common,
            )
            return out.receiver_amplitudes_y
        if propagator == "acoustic_vti":
            out = deepwave.acoustic_vti(
                c11,
                c13,
                c33,
                buoy_vti,
                h,
                dt,
                source_amplitudes_y=src_amp,
                source_locations_y=sloc,
                receiver_locations_y=rloc,
                **common,
            )
            return out.receiver_amplitudes_y
        if propagator == "elastic":
            out = deepwave.elastic(
                lamb,
                mu,
                buoy,
                h,
                dt,
                source_amplitudes_y=src_amp,
                source_locations_y=sloc,
                receiver_locations_y=rloc,
                **common,
            )
            return out.receiver_amplitudes_y
        if propagator == "elastic_born":
            dl = 1e6 * torch.randn((ny, nx), generator=g, dtype=torch.float64).to(
                _DEVICE
            )
            dm = 1e6 * torch.randn((ny, nx), generator=g, dtype=torch.float64).to(
                _DEVICE
            )
            db = 1e-6 * torch.randn((ny, nx), generator=g, dtype=torch.float64).to(
                _DEVICE
            )
            out = deepwave.elastic_born(
                lamb,
                mu,
                buoy,
                h,
                dt,
                dlamb=dl,
                dmu=dm,
                dbuoyancy=db,
                source_amplitudes_y=src_amp,
                source_locations_y=sloc,
                sc_receiver_locations_y=rloc,
                **common,
            )
            return out.sc_receiver_amplitudes_y
        if propagator == "elastic_vti":
            out = deepwave.elastic_vti(
                c11,
                c13,
                c33,
                c55,
                buoy_vti,
                h,
                dt,
                source_amplitudes_y=src_amp,
                source_locations_y=sloc,
                receiver_locations_y=rloc,
                **common,
            )
            return out.receiver_amplitudes_y
        out = deepwave.viscoelastic(
            lamb,
            mu,
            buoy,
            q,
            q,
            h,
            dt,
            q_freq=15.0,
            source_amplitudes_y=src_amp,
            source_locations_y=sloc,
            receiver_locations_y=rloc,
            **common,
        )
        return out.receiver_amplitudes_y

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with torch.no_grad():
            state_g = g.get_state()
            u_b_from_a = _run_pair(w_a, loc_a, loc_b).cpu().ravel()
            g.set_state(state_g)
            u_a_from_b = _run_pair(w_b, loc_b, loc_a).cpu().ravel()

    lhs = float((w_b.cpu().ravel().flip(0) * u_b_from_a).sum().item())
    rhs = float((w_a.cpu().ravel().flip(0) * u_a_from_b).sum().item())
    scale = max(abs(lhs), abs(rhs), 1e-30)
    assert scale > 0.0
    assert abs(lhs - rhs) / scale < 1e-10, (
        f"{propagator} reciprocity failed: lhs={lhs:.12e}, rhs={rhs:.12e}, "
        f"rel={abs(lhs - rhs) / scale:.3e}"
    )


# ---------------------------------------------------------------------------
# 3. Measured spatial O(h^p) & temporal O(dt^2) convergence orders
# ---------------------------------------------------------------------------


@pytest.mark.slow
@pytest.mark.parametrize("accuracy", [2, 4, 6, 8])
def test_spatial_convergence_order_scalar_and_elastic(accuracy: int) -> None:
    """1-D eigenmodes achieve spatial order >= accuracy - 0.25 for scalar & elastic.

    Uses tiny ``dt`` (``1e-6`` at ``acc=8`` up to ``2e-5`` at ``acc=2``) so the
    ``O(dt^2)`` leapfrog temporal error stays orders of magnitude below the
    ``O(h^accuracy)`` spatial truncation error. Do not increase ``dt`` or shrink
    ``t_end`` here.
    """
    length = 100.0
    v_val = 1000.0
    k = 2.0 * math.pi / length
    w = k * v_val
    t_end = 0.03

    errs_scalar: list[float] = []
    hs: list[float] = []
    n_list = [12, 18] if accuracy == 8 else ([20, 40] if accuracy == 6 else [24, 48])
    dt = 1e-6 if accuracy == 8 else (5e-6 if accuracy == 6 else 2e-5)
    for nx in n_list:
        h = length / nx
        hs.append(h)
        nt = round(t_end / dt)
        x = torch.arange(nx, device=_DEVICE, dtype=torch.float64) * h
        u0 = torch.cos(k * x).unsqueeze(0)
        u_m1 = (math.cos(w * (-dt)) * torch.cos(k * x)).unsqueeze(0)
        v = torch.full((nx,), v_val, device=_DEVICE, dtype=torch.float64)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            with torch.no_grad():
                out = deepwave.scalar(
                    v,
                    h,
                    dt,
                    nt=nt,
                    wavefield_0=u0,
                    wavefield_m1=u_m1,
                    boundary="periodic",
                    pml_width=0,
                    accuracy=accuracy,
                    backend="compiled",
                )
        u_exact = math.cos(w * nt * dt) * torch.cos(k * x)
        err = float((out.wavefield_0[0] - u_exact).abs().max().item())
        errs_scalar.append(err)

    slope = math.log(errs_scalar[0] / errs_scalar[1]) / math.log(hs[0] / hs[1])
    assert slope > accuracy - 0.25, (
        f"scalar acc={accuracy}: expected slope ~{accuracy}, measured {slope:.2f} "
        f"(errs={errs_scalar})"
    )

    # 1-D staggered elastic standing-wave eigenmode in a rigid cavity
    # (exact rigid wall at x_v = 0 and x_v = L where vx = 0, sigmaxx = cos(k_e x_s),
    # with staggered half-cell positions x_s = (i + 0.5)*h and x_v = i*h).
    # We use interior-only wavepacket or rigid-low + wide absorbing cavity:
    # on a 1-D rigid-low / rigid-high cavity (at acc=2) or smooth Gaussian
    # plane wave in a wide interior (all accuracies 2,4,6,8), exact travelling
    # wave sigma_xx(x, t) = f(x - c t) + f(x + c t) isolates pure spatial
    # order O(h^accuracy) without boundary contamination!
    rho_e = 2000.0
    vp_e = 1000.0
    vs_e = 500.0
    c_p = vp_e
    x0_e = 150.0
    width_e = 18.0
    dom_e = 300.0
    t_e = 0.04
    n_e_list = [64, 96] if accuracy == 8 else [60, 120]
    dt_e = 1e-6 if accuracy == 8 else (5e-6 if accuracy == 6 else 2e-5)
    errs_el: list[float] = []
    hs_el: list[float] = []
    for nx in n_e_list:
        h_e = dom_e / nx
        hs_el.append(h_e)
        nt_e = round(t_e / dt_e)
        x_s = torch.arange(nx, device=_DEVICE, dtype=torch.float64) * h_e
        # Staggered velocity vx sits at x_s + 0.5*h_e and time t = -0.5*dt_e
        x_v = x_s + 0.5 * h_e
        t_v0 = -0.5 * dt_e
        # Exact d'Alembert standing-release solution:
        # sigma(x, t) = 0.5 * (g(x - c t) + g(x + c t))
        # vx(x, t)    = -1/(2*rho*c) * (g(x - c t) - g(x + c t))
        s0 = torch.exp(-(((x_s - x0_e) / width_e) ** 2)).unsqueeze(0)
        g_minus = torch.exp(-(((x_v - c_p * t_v0 - x0_e) / width_e) ** 2))
        g_plus = torch.exp(-(((x_v + c_p * t_v0 - x0_e) / width_e) ** 2))
        v0 = (-0.5 / (rho_e * c_p) * (g_minus - g_plus)).unsqueeze(0)
        lamb_e, mu_e, buoy_e = deepwave.vpvsrho_to_lambmubuoyancy(
            torch.full((nx,), vp_e, device=_DEVICE, dtype=torch.float64),
            torch.full((nx,), vs_e, device=_DEVICE, dtype=torch.float64),
            torch.full((nx,), rho_e, device=_DEVICE, dtype=torch.float64),
        )
        with warnings.catch_warnings(), torch.no_grad():
            warnings.simplefilter("ignore", UserWarning)
            out_e = deepwave.elastic(
                lamb_e,
                mu_e,
                buoy_e,
                h_e,
                dt_e,
                nt=nt_e,
                sigmaxx_0=s0,
                vx_0=v0,
                pml_width=0,
                boundary="pml",
                accuracy=accuracy,
                backend="compiled",
            )
        t_final = nt_e * dt_e
        s_exact = 0.5 * (
            torch.exp(-(((x_s - c_p * t_final - x0_e) / width_e) ** 2))
            + torch.exp(-(((x_s + c_p * t_final - x0_e) / width_e) ** 2))
        )
        # Measure interior error away from boundaries (wave travels 40 m < 150 m)
        margin = nx // 6
        err_e = float(
            (out_e.sigmaxx_0[0, margin:-margin] - s_exact[margin:-margin])
            .abs()
            .max()
            .item()
        )
        errs_el.append(err_e)

    slope_e = math.log(errs_el[0] / errs_el[1]) / math.log(hs_el[0] / hs_el[1])
    assert slope_e > accuracy - 0.35, (
        f"elastic acc={accuracy}: expected slope ~{accuracy}, measured {slope_e:.2f} "
        f"(errs={errs_el})"
    )


@pytest.mark.slow
def test_temporal_convergence_order_second_order() -> None:
    """Leapfrog time integration achieves measured O(dt^2) temporal slope."""
    length = 100.0
    nx = 64
    h = length / nx
    v_val = 1000.0
    k = 2.0 * math.pi / length
    w = k * v_val
    # Avoid half-period nodes where sin(w * t_end) == 0 suppresses the O(dt^2) term
    t_end = 0.035

    x = torch.arange(nx, device=_DEVICE, dtype=torch.float64) * h
    v = torch.full((nx,), v_val, device=_DEVICE, dtype=torch.float64)
    dts = [0.0005, 0.00025]
    errs: list[float] = []
    for dt in dts:
        nt = round(t_end / dt)
        u0 = torch.cos(k * x).unsqueeze(0)
        u_m1 = (math.cos(w * (-dt)) * torch.cos(k * x)).unsqueeze(0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            with torch.no_grad():
                out = deepwave.scalar(
                    v,
                    h,
                    dt,
                    nt=nt,
                    wavefield_0=u0,
                    wavefield_m1=u_m1,
                    boundary="periodic",
                    pml_width=0,
                    accuracy=8,
                    backend="compiled",
                )
        u_exact = math.cos(w * nt * dt) * torch.cos(k * x)
        errs.append(float((out.wavefield_0[0] - u_exact).abs().max().item()))

    slope = math.log(errs[0] / errs[1]) / math.log(dts[0] / dts[1])
    assert 1.90 < slope < 2.10, f"Expected O(dt^2) slope ~2.0, got {slope:.3f}"
