"""Restored physics, PML, second-order autograd, and constitutive invariants."""

from __future__ import annotations

import importlib
import math
import warnings

import numpy as np
import pytest
import torch

import deepwave
from deepwave.discretisation import cfl_condition, upsample
from deepwave.wavelets import ricker

_DTYPE = torch.float64


# ---------------------------------------------------------------------------
# Pseudo-acoustic VTI: Grechka stability & elastic_vti(c55=c66=0) oracle
# ---------------------------------------------------------------------------


def _make_vti_media(
    ndim: int, n: int = 12, eps: float = 0.2, delta: float = 0.08
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    torch.manual_seed(1)
    shape = (n,) * ndim
    vp = 1500.0 + 300.0 * torch.rand(*shape, dtype=_DTYPE)
    rho = 2000.0 + 300.0 * torch.rand(*shape, dtype=_DTYPE)
    c33 = rho * vp**2
    c11 = c33 * (1.0 + 2.0 * eps)
    c13 = c33 * math.sqrt(1.0 + 2.0 * delta)
    buoyancy = 1.0 / rho
    return c11.detach(), c13.detach(), c33.detach(), buoyancy.detach()


@pytest.mark.parametrize("backend", ["eager", "compiled"])
@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("nt", [24, 25])
@pytest.mark.parametrize("stress_source", [False, True])
def test_acoustic_vti_forward_matches_elastic_vti_oracle(
    backend: str, ndim: int, nt: int, stress_source: bool
) -> None:
    """acoustic_vti forward matches elastic_vti(c55=c66=0) to machine precision."""
    c11, c13, c33, buoyancy = _make_vti_media(ndim)
    n = 12
    dt = 0.001
    freq = 15.0
    amp = ricker(freq, nt, dt, 1.5 / freq, dtype=_DTYPE).reshape(1, 1, -1)
    src = torch.tensor([[[n // 2] * ndim]], dtype=torch.long)
    rec = torch.tensor([[[n // 2 - 2] * ndim]], dtype=torch.long)
    base: dict[str, object] = {
        "dt": dt,
        "receiver_locations_x": rec,
        "receiver_locations_y": rec,
        "pml_width": 4,
        "accuracy": 4,
        "max_vel": 3500.0,
        "pml_freq": freq,
    }
    if ndim == 3:
        base["receiver_locations_z"] = rec

    zero = torch.zeros_like(c11)
    if stress_source:
        av = deepwave.acoustic_vti(
            c11,
            c13,
            c33,
            buoyancy,
            5.0,
            source_amplitudes_sigma_h=amp,
            source_amplitudes_sigma_v=amp,
            source_locations_sigma_h=src,
            source_locations_sigma_v=src,
            backend=backend,
            **base,  # type: ignore[arg-type]
        )
        ev = deepwave.elastic_vti(
            c11,
            c13,
            c33,
            zero,
            buoyancy,
            5.0,
            c66=zero if ndim == 3 else None,
            source_amplitudes_pressure_rate=-amp,
            source_locations_pressure_rate=src,
            backend="eager",
            **base,  # type: ignore[arg-type]
        )
    else:
        av = deepwave.acoustic_vti(
            c11,
            c13,
            c33,
            buoyancy,
            5.0,
            source_amplitudes_x=amp,
            source_locations_x=src,
            backend=backend,
            **base,  # type: ignore[arg-type]
        )
        ev = deepwave.elastic_vti(
            c11,
            c13,
            c33,
            zero,
            buoyancy,
            5.0,
            c66=zero if ndim == 3 else None,
            source_amplitudes_x=amp,
            source_locations_x=src,
            backend="eager",
            **base,  # type: ignore[arg-type]
        )

    pairs = [
        (av.sigma_v_0, ev.sigmazz_0 if ndim == 3 else ev.sigmayy_0),
        (av.sigma_h_0, ev.sigmaxx_0),
        (av.sigma_h_0, ev.sigmayy_0 if ndim == 3 else ev.sigmaxx_0),
        (av.vy_0, ev.vy_0),
        (av.vx_0, ev.vx_0),
        (av.receiver_amplitudes_x, ev.receiver_amplitudes_x),
        (av.receiver_amplitudes_y, ev.receiver_amplitudes_y),
    ]
    if ndim == 3:
        pairs.extend(
            [
                (av.vz_0, ev.vz_0),
                (av.receiver_amplitudes_z, ev.receiver_amplitudes_z),
            ]
        )
    for a, b in pairs:
        scale = max(float(a.abs().max()), 1e-30)
        assert float((a - b).abs().max()) <= scale * 1e-12


def test_acoustic_vti_grechka_guard_raises() -> None:
    """Eps < delta anywhere (c11 * c33 < c13**2) raises a physics-naming error."""
    n = 10
    c33 = torch.full((n, n), 2000.0**2 * 2000.0, dtype=_DTYPE)
    c11 = c33.clone()
    c13 = c33 * 1.2
    buoyancy = torch.full((n, n), 1.0 / 2000.0, dtype=_DTYPE)
    amp = torch.zeros(1, 1, 5, dtype=_DTYPE)
    src = torch.tensor([[[5, 5]]])
    with pytest.raises(ValueError, match=r"epsilon >= delta|c11 \* c33"):
        deepwave.acoustic_vti(
            c11,
            c13,
            c33,
            buoyancy,
            5.0,
            0.001,
            source_amplitudes_x=amp,
            source_locations_x=src,
            pml_freq=15.0,
        )


@pytest.mark.parametrize("backend", ["eager", "compiled"])
def test_acoustic_vti_grechka_stable_run_bounded(backend: str) -> None:
    """A long run with eps > delta everywhere stays finite and decays in PML."""
    c11, c13, c33, buoyancy = _make_vti_media(2, n=30, eps=0.25, delta=0.05)
    nt = 600
    amp = ricker(15.0, nt, 0.001, 0.1, dtype=_DTYPE).reshape(1, 1, -1)
    src = torch.tensor([[[15, 15]]])
    out = deepwave.acoustic_vti(
        c11,
        c13,
        c33,
        buoyancy,
        5.0,
        0.001,
        source_amplitudes_sigma_v=amp,
        source_locations_sigma_v=src,
        source_amplitudes_sigma_h=amp,
        source_locations_sigma_h=src,
        pml_width=10,
        accuracy=4,
        max_vel=3000.0,
        pml_freq=15.0,
        backend=backend,
    )
    assert torch.isfinite(out.sigma_v_0).all()
    assert float(out.sigma_v_0.abs().max()) < 1e-2


# ---------------------------------------------------------------------------
# 2-D and 3-D scalar & acoustic PML absorption monotonicity
# ---------------------------------------------------------------------------


def test_scalar_pml_reflection_decreases_with_width_2d() -> None:
    """A wider PML reflects less energy to an off-axis receiver in 2-D scalar."""
    c, freq, dx = 1500.0, 25.0, 5.0
    dt = 0.5 * dx / c
    n = 60
    src = (n // 2, n // 2)
    rec = (n // 2 + 15, n // 2 + 15)
    model = torch.full((n, n), c, dtype=_DTYPE)
    diag = (2 * (n * dx) ** 2) ** 0.5
    nt = int((1.5 * diag / c + 2 / freq) / dt)
    amp = ricker(freq, nt, dt, 1.5 / freq, dtype=_DTYPE).reshape(1, 1, -1)
    sloc = torch.tensor([[list(src)]])
    rloc = torch.tensor([[list(rec)]])

    def trace(width: int) -> torch.Tensor:
        return deepwave.scalar(
            model,
            dx,
            dt,
            source_amplitudes=amp,
            source_locations=sloc,
            receiver_locations=rloc,
            accuracy=4,
            pml_width=width,
            max_vel=c,
            pml_freq=freq,
        ).receiver_amplitudes[0, 0]

    ref = trace(30)
    coeffs = [float((trace(w) - ref).norm() / ref.norm()) for w in (2, 5, 10)]
    assert all(coeffs[i] < coeffs[i - 1] for i in range(1, len(coeffs))), coeffs
    assert coeffs[0] > 0.05
    assert coeffs[0] > 5 * coeffs[1]
    assert coeffs[-1] < 0.01


def test_scalar_pml_residual_energy_decreases_with_width_3d() -> None:
    """A wider PML traps less residual interior energy in 3-D scalar."""
    c, freq, dx = 1500.0, 25.0, 5.0
    dt = 0.5 * dx / c
    n = 36
    src = (n // 2,) * 3
    model = torch.full((n, n, n), c, dtype=_DTYPE)
    diag = (3 * (n * dx) ** 2) ** 0.5
    nt = int((2.0 * diag / c + 2 / freq) / dt)
    amp = ricker(freq, nt, dt, 1.5 / freq, dtype=_DTYPE).reshape(1, 1, -1)
    sloc = torch.tensor([[list(src)]])

    def residual(width: int) -> float:
        wf = deepwave.scalar(
            model,
            dx,
            dt,
            source_amplitudes=amp,
            source_locations=sloc,
            accuracy=4,
            pml_width=width,
            max_vel=c,
            pml_freq=freq,
        ).wavefield_0
        return float(
            wf[:, width : width + n, width : width + n, width : width + n].norm()
        )

    energies = [residual(w) for w in (2, 5, 10, 16)]
    coeffs = [e / energies[0] for e in energies]
    assert all(energies[i] < energies[i - 1] for i in range(1, len(energies))), coeffs
    assert coeffs[1] < 0.3
    assert coeffs[-1] < 0.05


def test_acoustic_pml_reflection_decreases_with_width_2d() -> None:
    """A wider PML reflects less energy to an off-axis receiver in 2-D acoustic."""
    c, rho, freq, dx = 1500.0, 2000.0, 25.0, 5.0
    dt = 0.5 * dx / c
    n = 60
    src = (n // 2, n // 2)
    rec = (n // 2 + 15, n // 2 + 15)
    v = torch.full((n, n), c, dtype=_DTYPE)
    rho_m = torch.full((n, n), rho, dtype=_DTYPE)
    diag = (2 * (n * dx) ** 2) ** 0.5
    nt = int((1.5 * diag / c + 2 / freq) / dt)
    amp = ricker(freq, nt, dt, 1.5 / freq, dtype=_DTYPE).reshape(1, 1, -1)
    sloc = torch.tensor([[list(src)]])
    rloc = torch.tensor([[list(rec)]])

    def trace(width: int) -> torch.Tensor:
        return deepwave.acoustic(
            v,
            rho_m,
            dx,
            dt,
            source_amplitudes_volume_rate=amp,
            source_locations_volume_rate=sloc,
            receiver_locations_p=rloc,
            accuracy=4,
            pml_width=width,
            max_vel=c,
            pml_freq=freq,
        ).receiver_amplitudes_p[0, 0]

    ref = trace(30)
    coeffs = [float((trace(w) - ref).norm() / ref.norm()) for w in (2, 3, 4)]
    assert all(coeffs[i] < coeffs[i - 1] for i in range(1, len(coeffs))), coeffs
    assert coeffs[0] > 0.05
    assert coeffs[0] > 5 * coeffs[1]
    assert coeffs[-1] < 0.02


def test_acoustic_pml_residual_energy_decreases_with_width_3d() -> None:
    """A wider PML traps less residual interior energy in 3-D acoustic."""
    c, rho, freq, dx = 1500.0, 2000.0, 25.0, 5.0
    dt = 0.5 * dx / c
    n = 32
    widths = (2, 5, 10)
    src = (n // 2,) * 3
    v = torch.full((n, n, n), c, dtype=_DTYPE)
    rho_m = torch.full((n, n, n), rho, dtype=_DTYPE)
    big = n + 2 * max(widths)
    diag = (3 * (big * dx) ** 2) ** 0.5
    nt = int((2.0 * diag / c + 2 / freq) / dt)
    amp = ricker(freq, nt, dt, 1.5 / freq, dtype=_DTYPE).reshape(1, 1, -1)
    sloc = torch.tensor([[list(src)]])

    def residual(width: int) -> float:
        wf = deepwave.acoustic(
            v,
            rho_m,
            dx,
            dt,
            source_amplitudes_volume_rate=amp,
            source_locations_volume_rate=sloc,
            accuracy=4,
            pml_width=width,
            max_vel=c,
            pml_freq=freq,
        ).pressure_0
        return float(
            wf[:, width : width + n, width : width + n, width : width + n].norm()
        )

    energies = [residual(w) for w in widths]
    coeffs = [e / energies[0] for e in energies]
    assert all(energies[i] < energies[i - 1] for i in range(1, len(energies))), coeffs
    assert coeffs[1] < 0.3
    assert coeffs[-1] < 0.05


# ---------------------------------------------------------------------------
# Time-reversal symmetry, double-backprop checkpointing (#120), & acoustic HVP
# ---------------------------------------------------------------------------


def test_scalar_time_reversal_symmetry() -> None:
    """Lossless leapfrog reverses cleanly to the initial wavefield."""
    c, dx = 1500.0, 5.0
    dt = 0.6 * dx / c
    ny, nx = 60, 60
    model = torch.full((ny, nx), c, dtype=_DTYPE)
    yy, xx = torch.meshgrid(torch.arange(ny), torch.arange(nx), indexing="ij")
    bump = (
        torch.exp(-(((yy - ny / 2) ** 2 + (xx - nx / 2) ** 2) / 8.0))
        .to(_DTYPE)
        .unsqueeze(0)
    )
    nt = 120

    def prop(w0: torch.Tensor, wm1: torch.Tensor) -> deepwave.ScalarOutput:
        return deepwave.scalar(
            model,
            dx,
            dt,
            wavefield_0=w0.clone(),
            wavefield_m1=wm1.clone(),
            accuracy=4,
            pml_width=0,
            boundary="free",
            origin=[0, 0],
            pml_freq=25.0,
            max_vel=c,
            nt=nt,
        )

    fwd = prop(bump, bump)
    rev = prop(fwd.wavefield_m1, fwd.wavefield_0)
    recon_err = float((rev.wavefield_0 - bump).norm() / bump.norm())
    assert recon_err < 1e-10, f"time reversal recon error {recon_err:.3e}"


@pytest.mark.parametrize("backend", ["eager", "compiled"])
def test_scalar_checkpoint_double_backprop(backend: str) -> None:
    """Double backprop works through non-reentrant checkpoint (issue #120)."""
    import torch.utils.checkpoint

    ny, nx, dx = 20, 20, 5.0
    nt, freq, dt0, max_vel = 40, 25.0, 0.004, 1600.0
    v = 1500.0 * torch.ones(ny, nx)
    v[ny // 2 :] = 1550.0
    torch.manual_seed(0)
    vec = torch.randn(ny, nx)

    sloc = torch.tensor([[[ny // 2, 4]]], dtype=torch.long)
    rloc = torch.zeros(1, nx, 2, dtype=torch.long)
    rloc[:, :, 0] = torch.arange(nx)
    rloc[:, :, 1] = 4

    dt, step_ratio = cfl_condition(dx, dx, dt0, max_vel)
    amp = upsample(ricker(freq, nt, dt0, 1.5 / freq).reshape(1, 1, -1), step_ratio)

    def run(model: torch.Tensor) -> torch.Tensor:
        return deepwave.scalar(
            model,
            dx,
            dt,
            source_amplitudes=amp,
            source_locations=sloc,
            receiver_locations=rloc,
            pml_freq=freq,
            max_vel=max_vel,
            model_gradient_sampling_interval=1,
            backend=backend,
        ).receiver_amplitudes

    def hvp(checkpointed: bool) -> torch.Tensor:
        model = v.clone().requires_grad_(True)
        rec = (
            torch.utils.checkpoint.checkpoint(run, model, use_reentrant=False)
            if checkpointed
            else run(model)
        )
        assert isinstance(rec, torch.Tensor)
        (grad,) = torch.autograd.grad((rec**2).sum(), model, create_graph=True)
        (out,) = torch.autograd.grad((grad * vec).sum(), model)
        return out

    ref = hvp(checkpointed=False)
    chk = hvp(checkpointed=True)
    assert float(ref.norm()) > 0.0
    assert torch.allclose(ref, chk, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("nt", [5, 6])
def test_acoustic_pml_state_hessian_vector_matches_autograd(nt: int) -> None:
    """Born-backed double backward includes terminal PML auxiliary cotangents."""
    results = []
    for backend in ("compiled", "eager"):
        gen = torch.Generator().manual_seed(913)
        v = torch.full((12, 12), 1500.0, dtype=_DTYPE, requires_grad=True)
        rho = torch.full_like(v, 2200.0, requires_grad=True)
        pressure = (
            1000.0 * torch.randn(1, 20, 20, dtype=_DTYPE, generator=gen)
        ).requires_grad_()
        out = deepwave.acoustic(
            v,
            rho,
            5.0,
            0.0004,
            pressure_0=pressure,
            origin=[0, 0],
            nt=nt,
            pml_width=4,
            pml_freq=25.0,
            max_vel=2000.0,
            backend=backend,
        )
        loss = sum(
            (val * torch.randn(val.shape, dtype=val.dtype, generator=gen)).mean()
            for val in out.auxiliary_state.values()
        )
        leaves = (v, rho, pressure)
        first = torch.autograd.grad(loss, leaves, create_graph=True)
        directions = tuple(
            torch.randn(g.shape, dtype=g.dtype, generator=gen) for g in first
        )
        second = torch.autograd.grad(first, leaves, grad_outputs=directions)
        assert all(torch.isfinite(g).all() for g in second)
        assert any(torch.count_nonzero(g) for g in second)
        results.append(second)
    torch.testing.assert_close(results[0], results[1], rtol=1e-8, atol=1e-10)


# ---------------------------------------------------------------------------
# Viscoacoustic: q_freq validation & direct pressure-rate forcing
# ---------------------------------------------------------------------------


def test_viscoacoustic_pressure_rate_one_step_scaling() -> None:
    """One-step zero-state oracle verifies direct pressure-rate forcing."""
    n = 16
    v = torch.full((n,), 2.0, dtype=_DTYPE, requires_grad=True)
    rho = torch.linspace(2.0, 4.0, n, dtype=_DTYPE, requires_grad=True)
    q = torch.linspace(10.0, 20.0, n, dtype=_DTYPE, requires_grad=True)
    amp = torch.tensor([[[12.5]]], dtype=_DTYPE, requires_grad=True)
    loc = torch.tensor([[[n // 2]]])
    dt = 0.05
    out = deepwave.viscoacoustic(
        v,
        rho,
        q,
        1.0,
        dt,
        source_amplitudes_pressure_rate=amp,
        source_locations_pressure_rate=loc,
        q_freq=0.1,
        max_vel=3.0,
        pml_freq=0.1,
        pml_width=0,
        boundary="rigid",
        accuracy=2,
        backend="eager",
        location_interpolation="none",
    )
    pressure = out.pressure_0.squeeze()
    expected = out.info.internal_dt * amp.item()
    assert out.info.internal_dt == pytest.approx(dt)
    assert pressure[n // 2].item() == pytest.approx(expected)
    assert pressure.sum().item() == pytest.approx(expected)
    assert all(torch.count_nonzero(m) == 0 for m in out.auxiliary_state.values())
    grads = torch.autograd.grad(pressure.sum(), (amp, v, rho, q), allow_unused=True)
    assert grads[0] is not None
    assert grads[0].item() == pytest.approx(out.info.internal_dt)
    for g in grads[1:]:
        assert g is None or torch.count_nonzero(g) == 0


def test_viscoacoustic_q_freq_is_required_and_distinct_from_pml_freq() -> None:
    """An unset q_freq raises and is never inherited from pml_freq."""
    freq = 60.0
    ny, nx, nt, dt, dx = 32, 32, 120, 0.001, 4.0
    v = torch.full((ny, nx), 1500.0, dtype=_DTYPE)
    rho = torch.full((ny, nx), 2200.0, dtype=_DTYPE)
    q = torch.full((ny, nx), 20.0, dtype=_DTYPE)
    src = ricker(freq, nt, dt, 1.0 / freq, dtype=_DTYPE).reshape(1, 1, -1)

    def run(**extra: object) -> torch.Tensor:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=deepwave.PmlFreqInferenceWarning)
            return deepwave.viscoacoustic(
                v,
                rho,
                q,
                dx,
                dt,
                source_amplitudes_pressure_rate=src,
                source_locations_pressure_rate=torch.full(
                    (1, 1, 2), 16, dtype=torch.long
                ),
                receiver_locations_p=torch.full((1, 1, 2), 10, dtype=torch.long),
                pml_width=8,
                **extra,  # type: ignore[arg-type]
            ).receiver_amplitudes_p

    with pytest.raises(deepwave.DeepwaveValueError, match="q_freq is required"):
        run()
    given = run(q_freq=freq)
    assert not torch.equal(given, run(q_freq=25.0))
    assert float(given.abs().max()) > 0.0


@pytest.mark.parametrize("form", ["functional", "module"])
def test_viscoacoustic_q_freq_validation_in_both_forms(form: str) -> None:
    """q_freq is required, refused with multi-mechanism, and must be positive finite."""
    n = 20
    v = torch.full((n, n), 1500.0, dtype=_DTYPE)
    rho = torch.full((n, n), 2200.0, dtype=_DTYPE)
    q = torch.full((n, n), 20.0, dtype=_DTYPE)
    src = torch.zeros(1, 1, 10, dtype=_DTYPE)
    src[0, 0, 3] = 1.0
    kwargs: dict[str, object] = {
        "source_amplitudes_pressure_rate": src,
        "source_locations_pressure_rate": torch.full((1, 1, 2), 10, dtype=torch.long),
        "receiver_locations_p": torch.full((1, 1, 2), 6, dtype=torch.long),
        "pml_width": 3,
        "pml_freq": 25.0,
    }

    def call(**extra: object) -> deepwave.ViscoacousticOutput:
        merged = {**kwargs, **extra}
        if form == "functional":
            return deepwave.viscoacoustic(
                v,
                rho,
                q,
                5.0,
                0.001,
                **merged,  # type: ignore[arg-type]
            )
        return deepwave.Viscoacoustic(v, rho, q, 5.0)(
            0.001,
            **merged,  # type: ignore[arg-type]
        )

    with pytest.raises(deepwave.DeepwaveValueError, match="q_freq is required"):
        call()
    with pytest.raises(deepwave.DeepwaveValueError, match="q_freq must be None"):
        call(q_freq=25.0, q_n_mechanisms=2, q_band=(10.0, 60.0))
    call(q_n_mechanisms=2, q_band=(10.0, 60.0))

    # Mirror the exact same q_freq required/multi-mechanism checks on viscoelastic.
    la = torch.full((n, n), 2.5e9, dtype=_DTYPE)
    mu = torch.full((n, n), 2.0e9, dtype=_DTYPE)
    bu = torch.full((n, n), 1.0 / 2200.0, dtype=_DTYPE)
    ve_kw: dict[str, object] = {
        "source_amplitudes_pressure_rate": src,
        "source_locations_pressure_rate": torch.full((1, 1, 2), 10, dtype=torch.long),
        "receiver_locations_p": torch.full((1, 1, 2), 6, dtype=torch.long),
        "pml_width": 3,
        "pml_freq": 25.0,
    }

    def ve_call(**extra: object) -> deepwave.ViscoelasticOutput:
        merged = {**ve_kw, **extra}
        if form == "functional":
            return deepwave.viscoelastic(
                la,
                mu,
                bu,
                q,
                q,
                5.0,
                0.001,
                **merged,  # type: ignore[arg-type]
            )
        return deepwave.Viscoelastic(la, mu, bu, q, q, 5.0)(
            0.001,
            **merged,  # type: ignore[arg-type]
        )

    with pytest.raises(deepwave.DeepwaveValueError, match="q_freq is required"):
        ve_call()
    with pytest.raises(deepwave.DeepwaveValueError, match="q_freq must be None"):
        ve_call(q_freq=25.0, q_n_mechanisms=2, q_band=(10.0, 60.0))
    ve_call(q_n_mechanisms=2, q_band=(10.0, 60.0))

    for bad, word in (
        (0.0, "positive"),
        (-5.0, "positive"),
        (float("nan"), "finite"),
        (float("inf"), "finite"),
        (float("-inf"), "finite"),
    ):
        with pytest.raises(deepwave.DeepwaveValueError, match=f"q_freq must be {word}"):
            call(q_freq=bad)
    for wrong in (
        "25",
        True,
        False,
        [25.0],
        (25.0,),
        object(),
        torch.tensor([25.0, 30.0]),
    ):
        with pytest.raises(
            deepwave.DeepwaveTypeError, match="q_freq must be a positive number"
        ):
            call(q_freq=wrong)
    for good in (25.0, 25, torch.tensor(25.0), np.float32(25.0)):
        assert torch.isfinite(call(q_freq=good).receiver_amplitudes_p).all()


# ---------------------------------------------------------------------------
# Elastic stress symmetry & ElasticBorn prepare_scatter_parameters
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("shape", "dx", "stress_attrs"),
    [
        ((5,), [4.0], ("sigmaxx_0",)),
        ((5, 5), [4.0, 4.0], ("sigmayy_0", "sigmaxx_0")),
        ((5, 5, 5), [4.0, 4.0, 4.0], ("sigmazz_0", "sigmayy_0", "sigmaxx_0")),
    ],
)
def test_elastic_stress_symmetry(
    shape: tuple[int, ...],
    dx: list[float],
    stress_attrs: tuple[str, ...],
    numerics_device: str,
) -> None:
    """Sum of normal stresses is symmetric under flips for a central pressure source."""
    device = torch.device(numerics_device)
    torch.manual_seed(1)
    nt = 100
    dt = 0.004
    lamb, mu, buoyancy = deepwave.vpvsrho_to_lambmubuoyancy(
        torch.full(shape, 1500.0, dtype=_DTYPE, device=device),
        torch.full(shape, 1000.0, dtype=_DTYPE, device=device),
        torch.full(shape, 2200.0, dtype=_DTYPE, device=device),
    )
    src = torch.randn(1, 1, nt, dtype=_DTYPE, device=device)
    loc = torch.tensor([s // 2 for s in shape], device=device).reshape(1, 1, -1)
    out = deepwave.elastic(
        lamb,
        mu,
        buoyancy,
        dx,
        dt,
        source_amplitudes_pressure_rate=src,
        source_locations_pressure_rate=loc,
        pml_width=5,
        accuracy=2,
        pml_freq=25.0,
    )
    trace_stress = sum(getattr(out, attr) for attr in stress_attrs)
    assert isinstance(trace_stress, torch.Tensor)
    for dim in range(len(shape)):
        flipped = torch.flip(trace_stress, dims=[dim + 1])
        assert torch.allclose(trace_stress, flipped, atol=1e-9)


def test_elastic_born_prepare_scatter_parameters_jvp_and_vacuum_masking() -> None:
    """prepare_scatter_parameters matches JVP of prepare_parameters & masks vacuum."""
    elastic_mod = importlib.import_module("deepwave.elastic")
    eb_mod = importlib.import_module("deepwave.elastic_born")

    shape = [1, 16, 16]
    gen = torch.Generator().manual_seed(42)
    mu = (1.0 + 0.1 * torch.rand(*shape, generator=gen)).to(_DTYPE)
    buoyancy = (1.0 + 0.1 * torch.rand(*shape, generator=gen)).to(_DTYPE)
    dmu = torch.randn(*shape, generator=gen).to(_DTYPE) * 1e-3
    dbuoyancy = torch.randn(*shape, generator=gen).to(_DTYPE) * 1e-3

    result = eb_mod.prepare_scatter_parameters(mu, buoyancy, dmu, dbuoyancy)
    _, expected = torch.func.jvp(
        elastic_mod.prepare_parameters, (mu, buoyancy), (dmu, dbuoyancy)
    )
    for r, e in zip(result, expected, strict=True):
        torch.testing.assert_close(r, e)

    # Vacuum masking: perturbation strictly inside vacuum block stays zero.
    mu_v = torch.ones(*shape, dtype=_DTYPE)
    b_v = torch.ones(*shape, dtype=_DTYPE)
    mu_v[:, :4, :4] = 0.0
    b_v[:, :4, :4] = 0.0
    dmu_v = torch.zeros(*shape, dtype=_DTYPE)
    db_v = torch.zeros(*shape, dtype=_DTYPE)
    dmu_v[:, :3, :3] = 0.05
    db_v[:, :3, :3] = 0.05
    dmu_yx, db_y, db_x = eb_mod.prepare_scatter_parameters(mu_v, b_v, dmu_v, db_v)
    assert torch.all(dmu_yx[:, :3, :3] == 0)
    assert torch.all(db_y[:, :3, :3] == 0)
    assert torch.all(db_x[:, :3, :3] == 0)
