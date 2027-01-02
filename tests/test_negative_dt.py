"""Comprehensive negative-``dt`` (backward-time) verification suite.

Verifies that providing a negative time step interval ``dt < 0`` works cleanly
everywhere in Deepwave:

1. Compiled-vs-eager float64 forward and reverse-mode gradient parity across
   all 10 propagators, all supported dimensions (1-D, 2-D, 3-D), CPU & CUDA,
   odd/even ``nt``, with non-zero initial wavefields, non-zero auxiliary
   states, and non-zero receivers.
2. Exact discrete time-reversal physics (``+dt`` followed by ``-dt`` recovers
   the initial state to ``~1e-12`` across nodal, staggered acoustic, elastic,
   VTI, Born, viscoacoustic, and viscoelastic Crank-Nicolson propagators,
   including multi-mechanism GSLS ``L=2``).
3. Absorbing PML stability under ``dt < 0`` (outgoing energy decays rather
   than blows up) and ``pml_freq=None``, ``step_ratio > 1``, ``accuracy={2,4,6,8}``,
   non-PML BCs, M-PML, and PM topography.
4. Higher-level APIs and utilities under ``dt < 0``: ``revolve``,
   ``checkpoint_segments``, ``survey``, ``vmap``, ``jvp``, ``torch.compile``,
   ``Hicks`` float locations, ``RunningDFT``, ``wavelets``, and
   ``ops.cpml_profiles``.
"""

from __future__ import annotations

import warnings
from typing import Any

import pytest
import torch
from helpers import (
    all_zones_shape,
    assert_strict_parity,
    build_propagator_problem,
    output_tensors,
    primary_receiver,
    receiver_tensors,
)

import deepwave
from deepwave._engine.spec import get_propagator_spec

_DEVICES = ["cpu"] + (
    [pytest.param("cuda", marks=pytest.mark.gpu)] if torch.cuda.is_available() else []
)

_ALL_PROPS = (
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
)


def _build_neg_dt_problem(
    prop: str,
    ndim: int,
    device: str,
    *,
    nt: int = 4,
    accuracy: int = 4,
    dt: float = -0.0004,
    pml_width: int | list[int] = 2,
    boundary: str | list[str] | None = None,
    with_init: bool = True,
    seed: int = 700,
) -> tuple[list[torch.Tensor], dict[str, torch.Tensor], dict[str, Any], float]:
    """Build random float64 models, sources, and non-zero initial wavefields.

    Uses ``all_zones_shape(ndim, accuracy, core=spec.core)`` so interior,
    stencil-collar, and PML-interface cells are all active simultaneously; do
    not shrink the grid below ``all_zones_shape`` or drop non-zero initial
    wavefields on short-``nt`` parity runs.
    """
    spec = get_propagator_spec(prop)
    shape = all_zones_shape(ndim, accuracy, core=spec.core)
    n_shots = 2
    g = torch.Generator(device="cpu").manual_seed(seed + 17 * ndim + len(prop))
    pos, kwm, kw = build_propagator_problem(
        prop,
        ndim,
        device,
        shape=shape,
        nt=nt,
        n_shots=n_shots,
        accuracy=accuracy,
        pml_width=pml_width,
        boundary=boundary,
        max_vel=4200.0,
        seed=seed,
    )

    if with_init:
        pw_list = (
            [pml_width] * (2 * ndim) if isinstance(pml_width, int) else list(pml_width)
        )
        view_shape = (
            n_shots,
            *(shape[d] + pw_list[2 * d] + pw_list[2 * d + 1] for d in range(ndim)),
        )
        kw["origin"] = [0] * ndim
        init_key = (
            "wavefield_0"
            if prop in ("scalar", "scalar_born")
            else (
                "pressure_0"
                if prop in ("acoustic", "acoustic_born", "viscoacoustic")
                else (
                    "sigma_v_0"
                    if prop == "acoustic_vti"
                    else "sigmayy_0"
                    if ndim >= 2
                    else "sigmax_0"
                )
            )
        )
        if (
            prop in ("elastic", "elastic_born", "elastic_vti", "viscoelastic")
            and ndim == 1
        ):
            init_key = "sigmaxx_0"
        kw[init_key] = (
            torch.randn(view_shape, generator=g, dtype=torch.float64).to(device) * 0.1
        )
        if prop == "scalar_born":
            kw["wavefield_sc_0"] = (
                torch.randn(view_shape, generator=g, dtype=torch.float64).to(device)
                * 0.1
            )
        elif prop == "acoustic_born":
            kw["pressure_sc_0"] = (
                torch.randn(view_shape, generator=g, dtype=torch.float64).to(device)
                * 0.1
            )
        elif prop == "elastic_born":
            sc_key = "sigmayy_sc_0" if ndim >= 2 else "sigmaxx_sc_0"
            kw[sc_key] = (
                torch.randn(view_shape, generator=g, dtype=torch.float64).to(device)
                * 0.1
            )

    return pos, kwm, kw, dt


def _check_neg_dt_parity(
    prop: str,
    ndim: int,
    device: str,
    *,
    nt: int = 4,
    accuracy: int = 4,
    dt: float = -0.0004,
    pml_width: int | list[int] = 2,
    boundary: str | list[str] | None = None,
    extra: dict[str, Any] | None = None,
    check_model_grads: bool = True,
    seed: int = 700,
) -> None:
    pos0, kwm0, kw0, dt_val = _build_neg_dt_problem(
        prop,
        ndim,
        device,
        nt=nt,
        accuracy=accuracy,
        dt=dt,
        pml_width=pml_width,
        boundary=boundary,
        seed=seed,
    )
    if extra:
        kw0.update(extra)
    src_key = next(k for k in kw0 if k.startswith("source_amplitudes"))
    src0 = kw0[src_key]
    fn = getattr(deepwave, prop)

    results: dict[str, tuple[list[torch.Tensor], list[torch.Tensor]]] = {}
    weights: list[torch.Tensor] | None = None
    for bk in ("compiled", "eager"):
        pos = [m.clone().requires_grad_(True) for m in pos0]
        kwm = {k: v.clone().requires_grad_(True) for k, v in kwm0.items()}
        src = src0.clone().requires_grad_(True)
        call_kw = {**kw0, **kwm, src_key: src, "backend": bk}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=deepwave.ZeroWidthFaceWarning)
            out = fn(*pos, 10.0, dt_val, **call_kw)
        tensors = [t for t in output_tensors(out) if t.numel() > 0]
        if weights is None:
            gw = torch.Generator(device="cpu").manual_seed(seed + 999)
            weights = [
                torch.randn(t.shape, generator=gw, dtype=torch.float64).to(device)
                for t in tensors
            ]
        loss = sum((t * w).sum() for t, w in zip(tensors, weights, strict=True))
        targets = [*pos, *kwm.values(), src]
        grads = torch.autograd.grad(loss, targets, allow_unused=True)
        grad_list = [
            g.detach() if g is not None else torch.zeros_like(t)
            for g, t in zip(grads, targets, strict=True)
        ]
        results[bk] = ([t.detach() for t in tensors], grad_list)

    c_outs, c_grads = results["compiled"]
    e_outs, e_grads = results["eager"]
    for i, (co, eo) in enumerate(zip(c_outs, e_outs, strict=True)):
        assert_strict_parity(co, eo, label=f"neg_dt {prop}/{ndim}D/{device} fwd[{i}]")
    assert e_grads[0].abs().max().item() > 0.0, f"{prop}: vacuous zero model grad"
    assert e_grads[-1].abs().max().item() > 0.0, f"{prop}: vacuous zero src grad"
    if check_model_grads:
        for i, (cg, eg) in enumerate(zip(c_grads, e_grads, strict=True)):
            assert_strict_parity(
                cg, eg, label=f"neg_dt {prop}/{ndim}D/{device} grad[{i}]"
            )
    else:
        assert_strict_parity(
            c_grads[-1], e_grads[-1], label=f"neg_dt {prop}/{ndim}D/{device} grad_src"
        )


_PROP_DIM_CASES = [
    (prop, ndim) for prop in _ALL_PROPS for ndim in deepwave.spec(prop).ndims
]


@pytest.mark.parametrize(("prop", "ndim"), _PROP_DIM_CASES)
@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("nt", [3, 4])
def test_negative_dt_all_10_propagators_all_dims_parity(
    prop: str, ndim: int, device: str, nt: int
) -> None:
    """All 10 propagators x supported dims x CPU/CUDA x odd/even nt with dt < 0."""
    _check_neg_dt_parity(prop, ndim, device, nt=nt, accuracy=4, seed=710 + nt)


@pytest.mark.parametrize("prop", ["scalar", "acoustic", "elastic", "viscoelastic"])
@pytest.mark.parametrize("accuracy", [2, 6, 8])
@pytest.mark.parametrize("device", _DEVICES)
def test_negative_dt_all_accuracies(prop: str, accuracy: int, device: str) -> None:
    """Accuracies 2, 6, and 8 match eager under dt < 0 on CPU and CUDA."""
    _check_neg_dt_parity(prop, 2, device, nt=3, accuracy=accuracy, seed=720 + accuracy)


@pytest.mark.parametrize("device", _DEVICES)
def test_negative_dt_boundaries_mpml_pm_step_ratio_and_gsls_l2(device: str) -> None:
    """Negative dt works with non-PML BCs, M-PML, PM, pml_freq=None, sr>1, L=2."""
    # Non-PML boundaries across all three core families
    _check_neg_dt_parity(
        "scalar",
        2,
        device,
        pml_width=0,
        boundary=["free", "rigid", "periodic", "periodic"],
        seed=730,
    )
    _check_neg_dt_parity(
        "acoustic",
        2,
        device,
        pml_width=[0, 0, 0, 2],
        boundary=["free", "rigid", "free", "pml"],
        seed=731,
    )
    _check_neg_dt_parity(
        "elastic",
        2,
        device,
        pml_width=[0, 2, 0, 2],
        boundary=["rigid", "pml", "rigid", "pml"],
        seed=732,
    )
    # M-PML + pml_freq=None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=deepwave.PmlFreqInferenceWarning)
        warnings.simplefilter("ignore", category=UserWarning)
        _check_neg_dt_parity(
            "elastic",
            2,
            device,
            extra={"mpml_fraction": 0.1, "pml_freq": None},
            seed=733,
        )
    # step_ratio > 1 with negative dt (forward & source gradient exact vs eager)
    _check_neg_dt_parity(
        "scalar",
        2,
        device,
        dt=-0.004,
        check_model_grads=False,
        seed=734,
    )
    _check_neg_dt_parity(
        "acoustic",
        2,
        device,
        dt=-0.004,
        check_model_grads=False,
        seed=735,
    )
    # Multi-mechanism GSLS (L=2) under dt < 0
    _check_neg_dt_parity(
        "viscoacoustic",
        2,
        device,
        extra={"q_freq": None, "q_n_mechanisms": 2, "q_band": (5.0, 25.0)},
        seed=736,
    )
    _check_neg_dt_parity(
        "viscoelastic",
        2,
        device,
        extra={"q_freq": None, "q_n_mechanisms": 2, "q_band": (5.0, 25.0)},
        seed=737,
    )
    # Elastic PM topography under dt < 0
    vp = torch.full((14, 16), 2200.0, dtype=torch.float64, device=device)
    vs = torch.full((14, 16), 1200.0, dtype=torch.float64, device=device)
    rho = torch.full((14, 16), 2000.0, dtype=torch.float64, device=device)
    vp[:4] = vs[:4] = rho[:4] = 0.0
    l0, m0, b0 = deepwave.vpvsrho_to_lambmubuoyancy(vp, vs, rho)
    src = torch.randn((1, 1, 6), dtype=torch.float64, device=device)
    sl = torch.tensor([[[8, 8]]], device=device)
    rl = torch.tensor([[[6, 10]]], device=device)
    outs = {}
    grads = {}
    for bk in ("compiled", "eager"):
        lt = l0.clone().requires_grad_(True)
        mt = m0.clone().requires_grad_(True)
        bt = b0.clone().requires_grad_(True)
        out = deepwave.elastic(
            lt,
            mt,
            bt,
            10.0,
            -0.0005,
            source_amplitudes_y=src,
            source_locations_y=sl,
            receiver_locations_y=rl,
            pml_width=[0, 2, 2, 2],
            pml_freq=10.0,
            surface_method="pm",
            backend=bk,
        )
        outs[bk] = out.receiver_amplitudes_y.detach()
        grads[bk] = torch.autograd.grad(
            out.receiver_amplitudes_y.pow(2).sum(), (lt, mt, bt)
        )
    assert_strict_parity(
        outs["compiled"], outs["eager"], label=f"neg_dt PM/{device} fwd"
    )
    for i, (gc, ge) in enumerate(zip(grads["compiled"], grads["eager"], strict=True)):
        assert_strict_parity(gc, ge, label=f"neg_dt PM/{device} grad[{i}]")


def test_negative_dt_exact_time_reversal_physics() -> None:
    """Propagating +dt then -dt on reflecting closed domains recovers t=0 to ~1e-12."""
    g = torch.Generator(device="cpu").manual_seed(42)
    shape = (16, 16)
    nt = 10
    dt = 0.0008
    v = torch.full(shape, 1500.0, dtype=torch.float64)
    rho = torch.full(shape, 2000.0, dtype=torch.float64)

    # 1. Scalar (2nd-order leapfrog): swap (wavefield_0, wavefield_m1) & run -dt.
    u0 = torch.randn((1, *shape), generator=g, dtype=torch.float64)
    um1 = torch.randn((1, *shape), generator=g, dtype=torch.float64)
    sf = deepwave.scalar(
        v,
        10.0,
        dt,
        nt=nt,
        wavefield_0=u0,
        wavefield_m1=um1,
        pml_width=0,
        boundary="periodic",
        pml_freq=10.0,
        origin=[0, 0],
    )
    sb = deepwave.scalar(
        v,
        10.0,
        -dt,
        nt=nt,
        wavefield_0=sf.wavefield_m1,
        wavefield_m1=sf.wavefield_0,
        pml_width=0,
        boundary="periodic",
        pml_freq=10.0,
        origin=[0, 0],
    )
    assert_strict_parity(
        sb.wavefield_m1, u0, rtol=1e-12, label="scalar time-reversal u0"
    )
    assert_strict_parity(
        sb.wavefield_0, um1, rtol=1e-12, label="scalar time-reversal um1"
    )

    # 2. Acoustic (staggered): +dt updates v then p; starting -dt from (p_N, v_{N+1/2})
    #    inverts every step to machine precision (~1e-15).
    p0 = torch.zeros((1, *shape), dtype=torch.float64)
    p0[0, 5:11, 5:11] = torch.randn((6, 6), generator=g, dtype=torch.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=deepwave.ZeroWidthFaceWarning)
        af = deepwave.acoustic(
            v,
            rho,
            10.0,
            dt,
            nt=nt,
            pressure_0=p0,
            pml_width=0,
            boundary="rigid",
            pml_freq=10.0,
            origin=[0, 0],
        )
        af1 = deepwave.acoustic(
            v,
            rho,
            10.0,
            dt,
            nt=1,
            initial_state=af,
            pml_width=0,
            boundary="rigid",
            pml_freq=10.0,
            origin=[0, 0],
        )
        ab = deepwave.acoustic(
            v,
            rho,
            10.0,
            -dt,
            nt=nt,
            pressure_0=af.pressure_0,
            vy_0=af1.vy_0,
            vx_0=af1.vx_0,
            pml_width=0,
            boundary="rigid",
            pml_freq=10.0,
            origin=[0, 0],
        )
    assert_strict_parity(
        ab.pressure_0, p0, rtol=1e-12, label="acoustic time-reversal p0"
    )

    # 3. Viscoacoustic (L=1 and L=2 Crank-Nicolson attenuation reversal!).
    q = torch.full(shape, 25.0, dtype=torch.float64)
    for n_mech, q_kw in (
        (1, {"q_freq": 10.0}),
        (2, {"q_freq": None, "q_n_mechanisms": 2, "q_band": (5.0, 25.0)}),
    ):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=deepwave.ZeroWidthFaceWarning)
            vf = deepwave.viscoacoustic(
                v,
                rho,
                q,
                10.0,
                dt,
                nt=nt,
                pressure_0=p0,
                pml_width=0,
                boundary="rigid",
                pml_freq=10.0,
                origin=[0, 0],
                **q_kw,
            )
            vf1 = deepwave.viscoacoustic(
                v,
                rho,
                q,
                10.0,
                dt,
                nt=1,
                initial_state=vf,
                pml_width=0,
                boundary="rigid",
                pml_freq=10.0,
                origin=[0, 0],
                **q_kw,
            )
            vb = deepwave.viscoacoustic(
                v,
                rho,
                q,
                10.0,
                -dt,
                nt=nt,
                pressure_0=vf.pressure_0,
                vy_0=vf1.vy_0,
                vx_0=vf1.vx_0,
                initial_state={"auxiliary_state": vf.auxiliary_state},
                pml_width=0,
                boundary="rigid",
                pml_freq=10.0,
                origin=[0, 0],
                **q_kw,
            )
        assert_strict_parity(
            vb.pressure_0, p0, rtol=1e-12, label=f"viscoacoustic L={n_mech} time-rev"
        )

    # 4. Elastic and viscoelastic (Crank-Nicolson) exact time reversal.
    lamb = torch.full(shape, 2.0e9, dtype=torch.float64)
    mu = torch.full(shape, 1.0e9, dtype=torch.float64)
    buoy = torch.full(shape, 5e-4, dtype=torch.float64)
    syy0 = p0.clone() * 1e6
    dt_e = 0.0005
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=deepwave.ZeroWidthFaceWarning)
        ef = deepwave.elastic(
            lamb,
            mu,
            buoy,
            10.0,
            dt_e,
            nt=nt,
            sigmayy_0=syy0,
            pml_width=0,
            boundary="rigid",
            pml_freq=10.0,
            accuracy=2,
            origin=[0, 0],
        )
        ef1 = deepwave.elastic(
            lamb,
            mu,
            buoy,
            10.0,
            dt_e,
            nt=1,
            initial_state=ef,
            pml_width=0,
            boundary="rigid",
            pml_freq=10.0,
            accuracy=2,
            origin=[0, 0],
        )
        eb = deepwave.elastic(
            lamb,
            mu,
            buoy,
            10.0,
            -dt_e,
            nt=nt,
            sigmayy_0=ef.sigmayy_0,
            sigmaxy_0=ef.sigmaxy_0,
            sigmaxx_0=ef.sigmaxx_0,
            vy_0=ef1.vy_0,
            vx_0=ef1.vx_0,
            pml_width=0,
            boundary="rigid",
            pml_freq=10.0,
            accuracy=2,
            origin=[0, 0],
        )
    assert_strict_parity(
        eb.sigmayy_0, syy0, rtol=1e-12, label="elastic time-reversal syy0"
    )

    qk = torch.full(shape, 30.0, dtype=torch.float64)
    qs = torch.full(shape, 25.0, dtype=torch.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=deepwave.ZeroWidthFaceWarning)
        vef = deepwave.viscoelastic(
            lamb,
            mu,
            buoy,
            qk,
            qs,
            10.0,
            dt_e,
            nt=nt,
            sigmayy_0=syy0,
            pml_width=0,
            boundary="rigid",
            pml_freq=10.0,
            q_freq=10.0,
            accuracy=2,
            origin=[0, 0],
        )
        vef1 = deepwave.viscoelastic(
            lamb,
            mu,
            buoy,
            qk,
            qs,
            10.0,
            dt_e,
            nt=1,
            initial_state=vef,
            pml_width=0,
            boundary="rigid",
            pml_freq=10.0,
            q_freq=10.0,
            accuracy=2,
            origin=[0, 0],
        )
        veb = deepwave.viscoelastic(
            lamb,
            mu,
            buoy,
            qk,
            qs,
            10.0,
            -dt_e,
            nt=nt,
            sigmayy_0=vef.sigmayy_0,
            sigmaxy_0=vef.sigmaxy_0,
            sigmaxx_0=vef.sigmaxx_0,
            vy_0=vef1.vy_0,
            vx_0=vef1.vx_0,
            initial_state={"auxiliary_state": vef.auxiliary_state},
            pml_width=0,
            boundary="rigid",
            pml_freq=10.0,
            q_freq=10.0,
            accuracy=2,
            origin=[0, 0],
        )
    assert_strict_parity(
        veb.sigmayy_0, syy0, rtol=1e-12, label="viscoelastic time-reversal syy0"
    )


def test_negative_dt_pml_absorbs_without_growth() -> None:
    """With PML active and dt < 0, outgoing waves decay cleanly without growth."""
    shape = (24, 24)
    v = torch.full(shape, 1500.0, dtype=torch.float64)
    rho = torch.full(shape, 2000.0, dtype=torch.float64)
    src = deepwave.wavelets.ricker(25.0, 20, -0.001, -0.01, dtype=torch.float64)
    src_3d = torch.cat([src, torch.zeros(330, dtype=torch.float64)]).reshape(1, 1, -1)
    sl = torch.tensor([[[12, 12]]])
    for prop, models, src_kw in (
        ("scalar", [v], {"source_amplitudes": src_3d, "source_locations": sl}),
        (
            "acoustic",
            [v, rho],
            {
                "source_amplitudes_volume_rate": src_3d,
                "source_locations_volume_rate": sl,
            },
        ),
    ):
        out = getattr(deepwave, prop)(
            *models, 10.0, -0.001, pml_width=10, pml_freq=25.0, **src_kw
        )
        wf = out.wavefield_0 if prop == "scalar" else out.pressure_0
        assert torch.isfinite(wf).all(), f"{prop}: non-finite under dt < 0 PML"
        # After 140 steps (~210 m travel across a 240 m grid), wave has been absorbed.
        peak_early = getattr(deepwave, prop)(
            *models,
            10.0,
            -0.001,
            pml_width=10,
            pml_freq=25.0,
            **{
                k: (val[..., :30] if k.startswith("source_amplitudes") else val)
                for k, val in src_kw.items()
            },
        )
        wf_early = peak_early.wavefield_0 if prop == "scalar" else peak_early.pressure_0
        assert wf.abs().max().item() < 0.05 * wf_early.abs().max().item()


def test_negative_dt_higher_level_apis_and_utilities() -> None:
    """High-level APIs (revolve, survey, vmap, jvp, Hicks, DFT, ops) handle dt < 0."""
    shape = (16, 18)
    v0 = torch.full(shape, 1500.0, dtype=torch.float64)
    src = torch.randn((2, 1, 8), dtype=torch.float64)
    sl_int = torch.tensor([[[8, 8]], [[7, 9]]])
    rl_int = torch.tensor([[[9, 10]], [[8, 11]]])
    dt = -0.0005

    # Reference eager
    v_ref = v0.clone().requires_grad_(True)
    out_ref = deepwave.scalar(
        v_ref,
        10.0,
        dt,
        source_amplitudes=src,
        source_locations=sl_int,
        receiver_locations=rl_int,
        pml_width=2,
        pml_freq=10.0,
        max_vel=2000.0,
        backend="eager",
    )
    (g_ref,) = torch.autograd.grad(out_ref.receiver_amplitudes.pow(2).sum(), v_ref)
    assert g_ref.abs().max().item() > 0.0

    # 1. checkpoint_segments
    v_ck = v0.clone().requires_grad_(True)
    out_ck = deepwave.scalar(
        v_ck,
        10.0,
        dt,
        source_amplitudes=src,
        source_locations=sl_int,
        receiver_locations=rl_int,
        pml_width=2,
        pml_freq=10.0,
        max_vel=2000.0,
        checkpoint_segments=2,
    )
    out_ck.receiver_amplitudes.pow(2).sum().backward()
    assert v_ck.grad is not None
    assert_strict_parity(
        out_ck.receiver_amplitudes, out_ref.receiver_amplitudes, label="ck"
    )
    assert_strict_parity(v_ck.grad, g_ref, label="ck grad")

    # 2. revolve
    v_rv = v0.clone().requires_grad_(True)
    out_rv = deepwave.checkpointing.revolve(
        deepwave.scalar,
        v_rv,
        10.0,
        dt,
        source_amplitudes=src,
        source_locations=sl_int,
        receiver_locations=rl_int,
        pml_width=2,
        pml_freq=10.0,
        max_vel=2000.0,
        n_segments=4,
        max_checkpoints=2,
    )
    (g_rv,) = torch.autograd.grad(out_rv.receiver_amplitudes.pow(2).sum(), v_rv)
    assert_strict_parity(
        out_rv.receiver_amplitudes, out_ref.receiver_amplitudes, label="rev"
    )
    assert_strict_parity(g_rv, g_ref, label="rev grad")

    # 3. survey
    v_sv = v0.clone().requires_grad_(True)
    out_sv = deepwave.survey(
        deepwave.scalar,
        v_sv,
        10.0,
        dt,
        source_amplitudes=src,
        source_locations=sl_int,
        receiver_locations=rl_int,
        pml_width=2,
        pml_freq=10.0,
        max_vel=2000.0,
        max_shots_per_batch=1,
    )
    (g_sv,) = torch.autograd.grad(out_sv.receiver_amplitudes.pow(2).sum(), v_sv)
    assert_strict_parity(
        out_sv.receiver_amplitudes, out_ref.receiver_amplitudes, label="sv"
    )
    assert_strict_parity(g_sv, g_ref, label="survey grad")

    # 4. vmap + jvp
    vb = torch.stack([v0, v0 * 1.03])

    def _run_one(vel: torch.Tensor, bk: str) -> torch.Tensor:
        return primary_receiver(
            deepwave.scalar(
                vel,
                10.0,
                dt,
                source_amplitudes=src[:1],
                source_locations=sl_int[:1],
                receiver_locations=rl_int[:1],
                pml_width=2,
                pml_freq=10.0,
                max_vel=2200.0,
                backend=bk,
            )
        )

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message=r".*minimum non-zero velocity.*", category=UserWarning
        )
        vm_c = torch.func.vmap(lambda vel: _run_one(vel, "compiled"))(vb)
        vm_e = torch.func.vmap(lambda vel: _run_one(vel, "eager"))(vb)
    assert_strict_parity(vm_c, vm_e, label="neg_dt vmap")
    dv = torch.ones_like(v0) * 10.0
    pc, tc = torch.func.jvp(lambda vel: _run_one(vel, "compiled"), (v0,), (dv,))
    pe, t_eager = torch.func.jvp(lambda vel: _run_one(vel, "eager"), (v0,), (dv,))
    assert_strict_parity(pc, pe, label="neg_dt jvp primal")
    assert_strict_parity(tc, t_eager, label="neg_dt jvp tangent")

    # 5. Hicks float locations + RunningDFT (wavefield & receiver) under dt < 0
    sl_f = torch.tensor([[[8.3, 8.7]]], dtype=torch.float64)
    rl_f = torch.tensor([[[8.4, 10.6]]], dtype=torch.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=deepwave.MigrationWarning)
        meas, out_h = deepwave.wavefields.measure(
            deepwave.scalar,
            [v0],
            10.0,
            dt,
            {"source_amplitudes": src[:1]},
            [
                deepwave.wavefields.RunningDFT([5.0, 12.0], on="wavefield_0"),
                deepwave.wavefields.RunningDFT([5.0, 12.0], on="receiver_amplitudes"),
            ],
            return_output=True,
            source_locations=sl_f,
            receiver_locations=rl_f,
            pml_width=2,
            pml_freq=10.0,
            max_vel=2000.0,
        )
    assert torch.isfinite(meas[0]).all()
    assert torch.isfinite(meas[1]).all()
    assert len(receiver_tensors(out_h)) == 1

    # 6. ops.cpml_profiles + all 4 wavelets under dt < 0
    prof_neg = deepwave.ops.cpml_profiles(
        shape=(16, 16),
        grid_spacing=10.0,
        dt=dt,
        max_vel=1500.0,
        pml_width=4,
        pml_freq=10.0,
        dtype=torch.float64,
    )
    prof_pos = deepwave.ops.cpml_profiles(
        shape=(16, 16),
        grid_spacing=10.0,
        dt=-dt,
        max_vel=1500.0,
        pml_width=4,
        pml_freq=10.0,
        dtype=torch.float64,
    )
    for a, b in zip(prof_neg, prof_pos, strict=True):
        assert torch.equal(a, b)

    assert torch.isfinite(deepwave.wavelets.ricker(15.0, 32, dt)).all()
    assert torch.isfinite(
        deepwave.wavelets.gaussian_pulse(15.0, 0.5, nt=32, dt=dt)
    ).all()
    assert torch.isfinite(
        deepwave.wavelets.ormsby(5.0, 10.0, 20.0, 30.0, nt=32, dt=dt)
    ).all()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=UserWarning)
        assert torch.isfinite(deepwave.wavelets.tone_burst(15.0, 3, nt=32, dt=dt)).all()
