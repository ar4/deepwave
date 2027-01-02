"""Universal combinatorial gradient, autodiff, and edge-case oracle.

This suite enforces compiled-vs-eager float64 autograd parity (never manual
finite-difference gradchecks) across every structural dimension that narrow
single-configuration tests can miss:

* Non-zero initial wavefields and continuation auxiliary state.
* Partial ``requires_grad`` subsets and mixed batched/unbatched models.
* Multi-mechanism GSLS (``q_n_mechanisms`` up to 9) and ``surface_method="pm"``.
* Higher-order AD (``create_graph=True`` HVPs, mixed-rg cross-derivatives,
  ``torch.func.jvp``, ``torch.autograd.forward_ad``, ``vmap``) on propagators
  and every primitive in :mod:`deepwave.ops`.
* Strict input/bounds/dtype validation on :mod:`deepwave.ops`.
* Callback contracts, ``RunInfo``, ``torch.no_grad()`` + ``storage_mode="none"``,
  batched material-domain checks, float64 resampling precision, vacuum
  free-surface warning suppression, and ``acoustic_vti`` receiver deduplication.
"""

from __future__ import annotations

import warnings
from typing import Any

import pytest
import torch
from helpers import assert_strict_parity

import deepwave
from deepwave import ops

_DEVICES = ["cpu"] + (
    [pytest.param("cuda", marks=pytest.mark.gpu)] if torch.cuda.is_available() else []
)


def _rand_model(
    shape: tuple[int, ...],
    base: float,
    spread: float,
    device: str,
    seed: int,
) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    return (base + spread * torch.rand(shape, generator=g, dtype=torch.float64)).to(
        device
    )


# ---------------------------------------------------------------------------
# 1. Partial requires_grad + mixed batching + non-zero initial wavefields
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(
    "rg_mask",
    [
        (True, False, False),
        (False, True, False),
        (False, False, True),
        (True, True, True),
    ],
)
@pytest.mark.parametrize("nt", [3, 4])
def test_acoustic_partial_rg_mixed_batch_nonzero_init_matches_eager(
    device: str, rg_mask: tuple[bool, bool, bool], nt: int
) -> None:
    """Acoustic compiled matches eager with mixed batching, partial rg, init wf."""
    torch.manual_seed(101 + nt)
    n_shots = 2
    shape = (12, 13)
    pml = 2
    padded = (n_shots, shape[0] + 2 * pml, shape[1] + 2 * pml)
    # v is batched per shot; rho is shared (unbatched) -> mixed batching.
    v0 = _rand_model((n_shots, *shape), 1450.0, 200.0, device, 1)
    r0 = _rand_model(shape, 1800.0, 300.0, device, 2)
    src0 = torch.randn(n_shots, 1, nt, dtype=torch.float64, device=device)
    p0 = torch.randn(padded, dtype=torch.float64, device=device)
    vy0 = torch.randn(padded, dtype=torch.float64, device=device)
    vx0 = torch.randn(padded, dtype=torch.float64, device=device)
    sl = torch.tensor([[[5, 6]], [[6, 5]]], device=device)
    rl = torch.tensor([[[7, 8]], [[8, 7]]], device=device)
    wr = torch.randn(n_shots, 1, nt, dtype=torch.float64, device=device)
    wp = torch.randn(padded, dtype=torch.float64, device=device)
    wv = torch.randn(padded, dtype=torch.float64, device=device)

    res: dict[str, list[torch.Tensor]] = {}
    for bk in ("compiled", "eager"):
        v = v0.clone().requires_grad_(rg_mask[0])
        rho = r0.clone().requires_grad_(rg_mask[1])
        src = src0.clone().requires_grad_(rg_mask[2])
        p = p0.clone().requires_grad_(rg_mask[2])
        vy = vy0.clone().requires_grad_(rg_mask[0])
        vx = vx0.clone().requires_grad_(rg_mask[1])
        out = deepwave.acoustic(
            v,
            rho,
            10.0,
            0.001,
            source_amplitudes_volume_rate=src,
            source_locations_volume_rate=sl,
            receiver_locations_p=rl,
            pressure_0=p,
            vy_0=vy,
            vx_0=vx,
            origin=[0, 0],
            pml_width=pml,
            pml_freq=10.0,
            accuracy=4,
            backend=bk,
        )
        loss = (
            (out.receiver_amplitudes_p * wr).sum()
            + (out.pressure_0 * wp).sum()
            + (out.vy_0 * wv).sum()
        )
        targets = [t for t in (v, rho, src, p, vy, vx) if t.requires_grad]
        grads = torch.autograd.grad(loss, targets)
        res[bk] = [
            out.receiver_amplitudes_p.detach(),
            out.pressure_0.detach(),
            *(g.detach() for g in grads),
        ]

    for idx, (a, b) in enumerate(zip(res["compiled"], res["eager"], strict=True)):
        assert_strict_parity(a, b, label=f"acoustic idx={idx}")


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(
    "rg_mask",
    [
        (True, False, False, False),
        (False, True, False, False),
        (False, False, True, False),
        (False, False, False, True),
        (True, True, True, True),
    ],
)
def test_elastic_partial_rg_mixed_batch_nonzero_init_matches_eager(
    device: str, rg_mask: tuple[bool, bool, bool, bool]
) -> None:
    """Elastic compiled matches eager with mixed batching, partial rg, init wf."""
    torch.manual_seed(202)
    n_shots, nt = 2, 3
    shape = (12, 13)
    pml = 2
    padded = (n_shots, shape[0] + 2 * pml, shape[1] + 2 * pml)
    # Mixed batching: lamb batched, mu unbatched, buoyancy batched.
    la0 = _rand_model((n_shots, *shape), 2.0e9, 4.0e8, device, 10)
    mu0 = _rand_model(shape, 1.0e9, 2.0e8, device, 11)
    bu0 = _rand_model((n_shots, *shape), 4.5e-4, 5.0e-5, device, 12)
    src0 = torch.randn(n_shots, 1, nt, dtype=torch.float64, device=device)
    vy0 = torch.randn(padded, dtype=torch.float64, device=device)
    syy0 = torch.randn(padded, dtype=torch.float64, device=device)
    sl = torch.tensor([[[5, 6]], [[6, 5]]], device=device)
    rl = torch.tensor([[[7, 8]], [[8, 7]]], device=device)
    wr = torch.randn(n_shots, 1, nt, dtype=torch.float64, device=device)
    ws = torch.randn(padded, dtype=torch.float64, device=device)

    res: dict[str, list[torch.Tensor]] = {}
    for bk in ("compiled", "eager"):
        la = la0.clone().requires_grad_(rg_mask[0])
        mu = mu0.clone().requires_grad_(rg_mask[1])
        bu = bu0.clone().requires_grad_(rg_mask[2])
        src = src0.clone().requires_grad_(rg_mask[3])
        vy = vy0.clone().requires_grad_(rg_mask[0])
        syy = syy0.clone().requires_grad_(rg_mask[1])
        out = deepwave.elastic(
            la,
            mu,
            bu,
            10.0,
            0.001,
            source_amplitudes_pressure_rate=src,
            source_locations_pressure_rate=sl,
            receiver_locations_p=rl,
            vy_0=vy,
            sigmayy_0=syy,
            origin=[0, 0],
            pml_width=pml,
            pml_freq=10.0,
            accuracy=4,
            backend=bk,
        )
        loss = (out.receiver_amplitudes_p * wr).sum() + (out.sigmayy_0 * ws).sum()
        targets = [t for t in (la, mu, bu, src, vy, syy) if t.requires_grad]
        grads = torch.autograd.grad(loss, targets)
        res[bk] = [
            out.receiver_amplitudes_p.detach(),
            out.sigmayy_0.detach(),
            *(g.detach() for g in grads),
        ]

    for idx, (a, b) in enumerate(zip(res["compiled"], res["eager"], strict=True)):
        assert_strict_parity(a, b, label=f"elastic idx={idx}")


@pytest.mark.parametrize("device", _DEVICES)
def test_elastic_pm_mixed_batch_matches_eager(device: str) -> None:
    """Elastic surface_method='pm' matches eager with mixed batched lamb/mu.

    Uses ``nt=10`` with source/receiver at row 4 right beneath the PM free
    surface (row 3) so waves interact directly with the PM surface cells and
    produce non-zero gradients on row 3 (asserted below). Do not shrink ``nt``.
    """
    torch.manual_seed(303)
    n_shots, nt = 2, 10
    shape = (14, 14)
    la0 = _rand_model((n_shots, *shape), 2.0e9, 3.0e8, device, 20)
    mu0 = _rand_model(shape, 1.0e9, 2.0e8, device, 21)
    bu0 = _rand_model(shape, 4.5e-4, 5.0e-5, device, 22)
    # Top 3 rows are vacuum to exercise PM free surface cleanly.
    la0[:, :3, :] = 0.0
    mu0[:3, :] = 0.0
    bu0[:3, :] = 0.0
    src0 = torch.randn(n_shots, 1, nt, dtype=torch.float64, device=device)
    sl = torch.tensor([[[4, 6]], [[4, 7]]], device=device)
    rl = torch.tensor([[[4, 7]], [[4, 6]]], device=device)
    wr = torch.randn(n_shots, 1, nt, dtype=torch.float64, device=device)

    res: dict[str, list[torch.Tensor]] = {}
    for bk in ("compiled", "eager"):
        la = la0.clone().requires_grad_(True)
        mu = mu0.clone().requires_grad_(True)
        bu = bu0.clone().requires_grad_(True)
        src = src0.clone().requires_grad_(True)
        out = deepwave.elastic(
            la,
            mu,
            bu,
            10.0,
            0.001,
            source_amplitudes_pressure_rate=src,
            source_locations_pressure_rate=sl,
            receiver_locations_p=rl,
            pml_width=[0, 3, 3, 3],
            pml_freq=10.0,
            surface_method="pm",
            accuracy=4,
            backend=bk,
        )
        loss = (out.receiver_amplitudes_p * wr).sum()
        grads = torch.autograd.grad(loss, (la, mu, bu, src))
        res[bk] = [out.receiver_amplitudes_p.detach(), *(g.detach() for g in grads)]

    for idx, (a, b) in enumerate(zip(res["compiled"], res["eager"], strict=True)):
        assert_strict_parity(
            a, b, rtol=1e-11, require_nonzero=True, label=f"elastic_pm idx={idx}"
        )
    # Verify the PM free-surface row (row 3) itself receives non-zero gradients
    # across lamb (batched), mu (unbatched), and buoyancy.
    assert res["eager"][1][:, 3, :].abs().max().item() > 0.0
    assert res["eager"][2][3, :].abs().max().item() > 0.0
    assert res["eager"][3][3, :].abs().max().item() > 0.0


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("n_mech", [1, 2, 9])
def test_viscoelastic_and_viscoacoustic_multi_mechanism_parity(
    device: str, n_mech: int
) -> None:
    """Multi-mechanism GSLS (including L=9 > 8) matches eager forward+backward.

    ``nt=10`` guarantees every relaxation memory mechanism contributes non-zero
    gradients to ``q``, ``q_k``, and ``q_s`` (asserted with
    ``require_nonzero=True``). Do not shrink ``nt``.
    """
    torch.manual_seed(400 + n_mech)
    nt = 10
    shape = (12, 12)
    sl = torch.tensor([[[6, 6]]], device=device)
    rl = torch.tensor([[[6, 8]]], device=device)
    src0 = torch.randn(1, 1, nt, dtype=torch.float64, device=device)
    wr = torch.randn(1, 1, nt, dtype=torch.float64, device=device)
    q_kw: dict[str, Any] = (
        {"q_freq": 15.0}
        if n_mech == 1
        else {"q_n_mechanisms": n_mech, "q_band": (5.0, 30.0)}
    )

    # Viscoacoustic
    v0 = _rand_model(shape, 1500.0, 150.0, device, 30)
    rho0 = _rand_model(shape, 2000.0, 150.0, device, 31)
    q0 = _rand_model(shape, 25.0, 20.0, device, 32)
    res_va: dict[str, list[torch.Tensor]] = {}
    for bk in ("compiled", "eager"):
        v = v0.clone().requires_grad_(True)
        rho = rho0.clone().requires_grad_(True)
        q = q0.clone().requires_grad_(True)
        src = src0.clone().requires_grad_(True)
        out = deepwave.viscoacoustic(
            v,
            rho,
            q,
            10.0,
            0.001,
            source_amplitudes_pressure_rate=src,
            source_locations_pressure_rate=sl,
            receiver_locations_p=rl,
            pml_width=2,
            pml_freq=10.0,
            accuracy=4,
            backend=bk,
            **q_kw,
        )
        grads = torch.autograd.grad(
            (out.receiver_amplitudes_p * wr).sum(), (v, rho, q, src)
        )
        res_va[bk] = [out.receiver_amplitudes_p.detach(), *(g.detach() for g in grads)]
    for i, (a, b) in enumerate(zip(res_va["compiled"], res_va["eager"], strict=True)):
        assert_strict_parity(
            a,
            b,
            rtol=1e-11,
            require_nonzero=True,
            label=f"viscoacoustic L={n_mech} idx={i}",
        )

    # Viscoelastic
    la0 = _rand_model(shape, 2.0e9, 3.0e8, device, 33)
    mu0 = _rand_model(shape, 1.0e9, 2.0e8, device, 34)
    bu0 = _rand_model(shape, 4.5e-4, 5.0e-5, device, 35)
    qk0 = _rand_model(shape, 30.0, 20.0, device, 36)
    qs0 = _rand_model(shape, 20.0, 15.0, device, 37)
    res_ve: dict[str, list[torch.Tensor]] = {}
    for bk in ("compiled", "eager"):
        la = la0.clone().requires_grad_(True)
        mu = mu0.clone().requires_grad_(True)
        bu = bu0.clone().requires_grad_(True)
        qk = qk0.clone().requires_grad_(True)
        qs = qs0.clone().requires_grad_(True)
        src = src0.clone().requires_grad_(True)
        out = deepwave.viscoelastic(
            la,
            mu,
            bu,
            qk,
            qs,
            10.0,
            0.001,
            source_amplitudes_pressure_rate=src,
            source_locations_pressure_rate=sl,
            receiver_locations_p=rl,
            pml_width=2,
            pml_freq=10.0,
            accuracy=4,
            backend=bk,
            **q_kw,
        )
        assert out.info.surface_method == "ivm"
        grads = torch.autograd.grad(
            (out.receiver_amplitudes_p * wr).sum(), (la, mu, bu, qk, qs, src)
        )
        res_ve[bk] = [out.receiver_amplitudes_p.detach(), *(g.detach() for g in grads)]
    for i, (a, b) in enumerate(zip(res_ve["compiled"], res_ve["eager"], strict=True)):
        assert_strict_parity(
            a,
            b,
            rtol=1e-11,
            require_nonzero=True,
            label=f"viscoelastic L={n_mech} idx={i}",
        )


# ---------------------------------------------------------------------------
# 2. Higher-order AD (HVP, cross-derivatives, JVP) on propagators & ops
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("nt", [3, 4])
def test_propagator_hvp_mixed_rg_and_cross_derivatives(device: str, nt: int) -> None:
    """Scalar/acoustic/elastic compiled HVPs match eager across mixed rg masks."""
    torch.manual_seed(500 + nt)
    shape = (12, 12)
    sl = torch.tensor([[[6, 6]]], device=device)
    rl = torch.tensor([[[6, 8]]], device=device)
    wr = torch.randn(1, 1, nt, dtype=torch.float64, device=device)

    # Scalar cross-derivatives d^2 L / (d_first d_all)
    v0 = _rand_model(shape, 1500.0, 150.0, device, 50)
    f0 = torch.randn(1, 1, nt, dtype=torch.float64, device=device)
    w0 = torch.randn(1, 16, 16, dtype=torch.float64, device=device)
    ww = torch.randn(1, 16, 16, dtype=torch.float64, device=device)
    for first_idx in (0, 1, 2):
        res: dict[str, list[torch.Tensor]] = {}
        for bk in ("compiled", "eager"):
            v = v0.clone().requires_grad_(True)
            f = f0.clone().requires_grad_(True)
            w = w0.clone().requires_grad_(True)
            out = deepwave.scalar(
                v,
                10.0,
                0.001,
                source_amplitudes=f,
                source_locations=sl,
                receiver_locations=rl,
                wavefield_0=w,
                origin=[0, 0],
                pml_width=2,
                pml_freq=10.0,
                accuracy=4,
                backend=bk,
            )
            loss = (out.receiver_amplitudes**2 * wr).sum() + (
                out.wavefield_0**2 * ww
            ).sum()
            ins = (v, f, w)
            (g1,) = torch.autograd.grad(loss, (ins[first_idx],), create_graph=True)
            g_seed = torch.Generator(device="cpu").manual_seed(777)
            wt = torch.randn(g1.shape, generator=g_seed, dtype=torch.float64).to(device)
            g2 = torch.autograd.grad((g1 * wt).sum(), ins, allow_unused=True)
            res[bk] = [
                t.detach() if t is not None else torch.zeros_like(x)
                for t, x in zip(g2, ins, strict=True)
            ]
        for j, (a, b) in enumerate(zip(res["compiled"], res["eager"], strict=True)):
            assert_strict_parity(
                a, b, rtol=1e-10, label=f"scalar HVP nt={nt} ({first_idx},{j})"
            )

    # Elastic mixed-rg HVP
    la0 = _rand_model(shape, 2.0e9, 2.0e8, device, 51)
    mu0 = _rand_model(shape, 1.0e9, 1.0e8, device, 52)
    bu0 = _rand_model(shape, 4.5e-4, 4.0e-5, device, 53)
    res_el: dict[str, list[torch.Tensor]] = {}
    for bk in ("compiled", "eager"):
        la = la0.clone().requires_grad_(False)
        mu = mu0.clone().requires_grad_(True)
        bu = bu0.clone().requires_grad_(False)
        f = f0.clone().requires_grad_(True)
        out = deepwave.elastic(
            la,
            mu,
            bu,
            10.0,
            0.001,
            source_amplitudes_pressure_rate=f,
            source_locations_pressure_rate=sl,
            receiver_locations_p=rl,
            pml_width=2,
            pml_freq=10.0,
            accuracy=4,
            backend=bk,
        )
        loss = (out.receiver_amplitudes_p**2 * wr).sum()
        g1 = torch.autograd.grad(loss, (mu, f), create_graph=True)
        g_seed = torch.Generator(device="cpu").manual_seed(888)
        s = sum(
            (
                g
                * torch.randn(g.shape, generator=g_seed, dtype=torch.float64).to(device)
            ).sum()
            for g in g1
        )
        g2 = torch.autograd.grad(s, (mu, f))
        res_el[bk] = [t.detach() for t in g2]
    for j, (a, b) in enumerate(zip(res_el["compiled"], res_el["eager"], strict=True)):
        assert_strict_parity(a, b, rtol=1e-10, label=f"elastic HVP nt={nt} idx={j}")


@pytest.mark.parametrize("device", _DEVICES)
def test_all_ops_second_order_create_graph_matches_eager(device: str) -> None:
    """Every compiled primitive in deepwave.ops supports exact create_graph=True."""
    torch.manual_seed(600)
    shape = (14, 16)
    pw = [3, 3, 3, 3]
    dx = (5.0, 6.0)
    u0 = torch.randn(2, *shape, dtype=torch.float64, device=device)
    v0 = [torch.randn_like(u0) for _ in range(2)]
    m2 = [torch.randn_like(u0) for _ in range(2)]
    m4 = [torch.randn_like(u0) for _ in range(4)]
    w0 = torch.randn_like(u0)
    profs_sc = ops.cpml_profiles(
        shape,
        dx,
        0.001,
        1500.0,
        pml_width=pw,
        grid="scalar",
        dtype=torch.float64,
        device=device,
    )
    profs_sh = ops.cpml_profiles(
        shape,
        dx,
        0.001,
        1500.0,
        pml_width=pw,
        grid="staggered_half",
        dtype=torch.float64,
        device=device,
    )
    profs_si = ops.cpml_profiles(
        shape,
        dx,
        0.001,
        1500.0,
        pml_width=pw,
        grid="staggered_int",
        dtype=torch.float64,
        device=device,
    )
    profs_el = ops.cpml_profiles(
        shape,
        dx,
        0.001,
        1500.0,
        pml_width=pw,
        grid="elastic",
        dtype=torch.float64,
        device=device,
    )
    loc = torch.tensor([[[5, 6], [7, 8]], [[6, 5], [8, 7]]], device=device)
    amp0 = torch.randn(2, 2, dtype=torch.float64, device=device)
    w_amp = torch.randn_like(amp0)

    def _check_hvp(name: str, fn: Any, inputs: list[torch.Tensor]) -> None:
        res: dict[str, list[torch.Tensor]] = {}
        for bk in ("compiled", "eager"):
            xs = [t.clone().requires_grad_(True) for t in inputs]
            loss = fn(xs, bk)
            g1 = torch.autograd.grad(loss, xs, create_graph=True)
            gen = torch.Generator(device="cpu").manual_seed(601)
            s = sum(
                (
                    g
                    * torch.randn(g.shape, generator=gen, dtype=torch.float64).to(
                        device
                    )
                ).sum()
                for g in g1
            )
            g2 = torch.autograd.grad(s, xs)
            res[bk] = [t.detach() for t in g2]
        for idx, (a, b) in enumerate(zip(res["compiled"], res["eager"], strict=True)):
            assert_strict_parity(a, b, rtol=1e-11, label=f"{name} HVP idx={idx}")

    def _loss_lap(xs: list[torch.Tensor], bk: str) -> torch.Tensor:
        lap, pn, zn = ops.laplacian_cpml(
            xs[0],
            dx,
            pml_profiles=profs_sc,
            pml_width=pw,
            psi=xs[1:3],
            zeta=xs[3:5],
            backend=bk,
        )
        return (
            (lap**2 * w0).sum()
            + sum((p**2).sum() for p in pn)
            + sum((z**2).sum() for z in zn)
        )

    def _loss_sgrad(xs: list[torch.Tensor], bk: str) -> torch.Tensor:
        gs, pn = ops.staggered_grad_cpml(
            xs[0], dx, pml_profiles=profs_sh, pml_width=pw, psi=xs[1:3], backend=bk
        )
        return sum((g**2 * w0).sum() for g in gs) + sum((p**2).sum() for p in pn)

    def _loss_sdiv(xs: list[torch.Tensor], bk: str) -> torch.Tensor:
        div, pn = ops.staggered_div_cpml(
            xs[:2], dx, pml_profiles=profs_si, pml_width=pw, phi=xs[2:4], backend=bk
        )
        return (div**2 * w0).sum() + sum((p**2).sum() for p in pn)

    def _loss_sdiv_el(xs: list[torch.Tensor], bk: str) -> torch.Tensor:
        divs, mn = ops.stress_divergence_cpml(
            xs[:2],
            xs[2:3],
            dx,
            pml_profiles=profs_el,
            pml_width=pw,
            mem=xs[3:7],
            backend=bk,
        )
        return sum((d**2 * w0).sum() for d in divs) + sum((m**2).sum() for m in mn)

    def _loss_strain(xs: list[torch.Tensor], bk: str) -> torch.Tensor:
        en, es, mn = ops.symmetric_strain_rate_cpml(
            xs[:2], dx, pml_profiles=profs_el, pml_width=pw, mem=xs[2:6], backend=bk
        )
        return (
            sum((e**2 * w0).sum() for e in en)
            + (es[0] ** 2 * w0).sum()
            + sum((m**2).sum() for m in mn)
        )

    _check_hvp("laplacian_cpml", _loss_lap, [u0, *m2, *m2])
    _check_hvp("staggered_grad_cpml", _loss_sgrad, [u0, *m2])
    _check_hvp("staggered_div_cpml", _loss_sdiv, [*v0, *m2])
    _check_hvp("stress_divergence_cpml", _loss_sdiv_el, [*v0, u0, *m4])
    _check_hvp("symmetric_strain_rate_cpml", _loss_strain, [*v0, *m4])
    _check_hvp(
        "apply_boundary",
        lambda xs, bk: (
            ops.apply_boundary(
                xs[0], ["free", "rigid", "periodic", "periodic"], accuracy=4, backend=bk
            )
            ** 2
            * w0
        ).sum(),
        [u0],
    )
    _check_hvp(
        "scatter_add",
        lambda xs, bk: (
            ops.scatter_add(xs[0], xs[1], loc, scale=1.5, backend=bk) ** 2 * w0
        ).sum(),
        [u0, amp0],
    )
    _check_hvp(
        "gather",
        lambda xs, bk: (
            ops.gather(xs[0], loc, scale=2.0, backend=bk) ** 2 * w_amp
        ).sum(),
        [u0],
    )


def test_ops_forward_ad_vmap_over_profiles_and_profile_grads() -> None:
    """Ops backend='auto' handles forward_ad, vmap over profiles, and profile rg."""
    torch.manual_seed(700)
    shape = (14, 16)
    pw = [3, 3, 3, 3]
    u = torch.randn(1, *shape, dtype=torch.float64)
    du = torch.randn_like(u)
    profs = ops.cpml_profiles(
        shape, 5.0, 0.001, 1500.0, pml_width=pw, dtype=torch.float64
    )

    # 1. torch.autograd.forward_ad.dual_level() (NOT functorch)
    with torch.autograd.forward_ad.dual_level():
        dual_u = torch.autograd.forward_ad.make_dual(u, du)
        out_auto, _, _ = ops.laplacian_cpml(
            dual_u, 5.0, pml_profiles=profs, pml_width=pw
        )
        out_eager, _, _ = ops.laplacian_cpml(
            dual_u, 5.0, pml_profiles=profs, pml_width=pw, backend="eager"
        )
        t_auto = torch.autograd.forward_ad.unpack_dual(out_auto).tangent
        t_eager = torch.autograd.forward_ad.unpack_dual(out_eager).tangent
        assert t_auto is not None
        assert t_eager is not None
        assert_strict_parity(t_auto, t_eager)

    # 2. vmap over pml_profiles
    batched_profs = [torch.stack([p, p * 0.5]) for p in profs]
    out_v = torch.func.vmap(
        lambda *ps: ops.laplacian_cpml(u, 5.0, pml_profiles=list(ps), pml_width=pw)[0]
    )(*batched_profs)
    out_ref = torch.stack(
        [
            ops.laplacian_cpml(
                u,
                5.0,
                pml_profiles=[bp[i] for bp in batched_profs],
                pml_width=pw,
                backend="eager",
            )[0]
            for i in range(2)
        ]
    )
    assert_strict_parity(out_v, out_ref)

    # 3. Differentiating wrt pml_profiles under backend="auto"
    profs_rg = [p.clone().requires_grad_(True) for p in profs]
    lap, _, _ = ops.laplacian_cpml(u, 5.0, pml_profiles=profs_rg, pml_width=pw)
    grads_auto = torch.autograd.grad((lap**2).sum(), profs_rg, allow_unused=True)
    profs_e = [p.clone().requires_grad_(True) for p in profs]
    lap_e, _, _ = ops.laplacian_cpml(
        u, 5.0, pml_profiles=profs_e, pml_width=pw, backend="eager"
    )
    grads_eager = torch.autograd.grad((lap_e**2).sum(), profs_e, allow_unused=True)
    assert any(g is not None and g.abs().max() > 0 for g in grads_auto)
    for ga, ge in zip(grads_auto, grads_eager, strict=True):
        if ge is not None:
            assert ga is not None
            assert_strict_parity(ga, ge)


def test_ops_strict_input_validation_and_non_aliasing() -> None:
    """Ops validates tiny grids, mismatched dtypes/shapes, bad locations, aliasing."""
    # Tiny grid with accuracy=8 must raise ValueError cleanly (no heap corruption).
    tiny = torch.zeros(1, 3, 3, dtype=torch.float64)
    with pytest.raises(deepwave.DeepwaveValueError):
        ops.apply_boundary(tiny, "free", accuracy=8)
    with pytest.raises(deepwave.DeepwaveValueError):
        ops.laplacian_cpml(tiny, 5.0, accuracy=8)

    # All-PML apply_boundary must return a new tensor (no aliasing).
    u = torch.randn(1, 12, 12, dtype=torch.float64)
    u_bc = ops.apply_boundary(u, "pml", accuracy=4)
    assert u_bc.data_ptr() != u.data_ptr()
    assert torch.equal(u_bc, u)

    # Mismatched pml_profiles dtype must raise ValueError.
    profs_f32 = ops.cpml_profiles(
        (12, 12), 5.0, 0.001, 1500.0, pml_width=3, dtype=torch.float32
    )
    with pytest.raises(deepwave.DeepwaveValueError, match="dtype"):
        ops.laplacian_cpml(u, 5.0, pml_profiles=profs_f32, pml_width=3)

    # Wrong psi shape must raise ValueError.
    profs_f64 = ops.cpml_profiles(
        (12, 12), 5.0, 0.001, 1500.0, pml_width=3, dtype=torch.float64
    )
    with pytest.raises(deepwave.DeepwaveValueError, match="shape"):
        ops.laplacian_cpml(
            u,
            5.0,
            pml_profiles=profs_f64,
            pml_width=3,
            psi=[torch.zeros(1, 10, 10, dtype=torch.float64)] * 2,
        )

    # Floating-point, partial IGNORE_LOCATION, negative/OOB 3-D coordinates must raise.
    amp = torch.ones(1, 1, dtype=torch.float64)
    with pytest.raises(deepwave.DeepwaveTypeError, match="integer"):
        ops.scatter_add(u, amp, torch.tensor([[[5.5, 6.5]]]))
    with pytest.raises(deepwave.DeepwaveValueError, match="IGNORE_LOCATION"):
        ops.gather(u, torch.tensor([[[deepwave.IGNORE_LOCATION, 5]]]))
    with pytest.raises(deepwave.DeepwaveValueError, match="out-of-bounds"):
        ops.gather(u, torch.tensor([[[-1, 5]]]))
    with pytest.raises(deepwave.DeepwaveValueError, match="out-of-bounds"):
        ops.scatter_add(u, amp, torch.tensor([[[5, 12]]]))


# ---------------------------------------------------------------------------
# 3. Callbacks, RunInfo, no_grad+none, material domain, resampling, VTI, vacuum
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", _DEVICES)
def test_callbacks_partial_rg_viscoelastic_and_elastic_pm(device: str) -> None:
    """CallbackState accurately reflects partial rg, 1-D ar_k, and elastic PM."""
    shape = (12, 12)
    la = _rand_model(shape, 2.0e9, 1.0e8, device, 80)
    mu = _rand_model(shape, 1.0e9, 1.0e8, device, 81).requires_grad_(True)
    bu = _rand_model(shape, 4.5e-4, 1.0e-5, device, 82)
    src = torch.randn(1, 1, 3, dtype=torch.float64, device=device)
    sl = torch.tensor([[[6, 6]]], device=device)
    rl = torch.tensor([[[6, 8]]], device=device)

    # 1. Partial requires_grad: lamb.rg=False, mu.rg=True
    seen_partial: list[tuple[bool, bool]] = []

    def cb_partial(state: deepwave.CallbackState) -> None:
        seen_partial.append(
            (state.writable("lamb", "gradient"), state.writable("mu", "gradient"))
        )
        with pytest.raises(KeyError):
            state.get_gradient("lamb", "inner")
        g_mu = state.get_gradient("mu", "inner")
        assert g_mu.shape[-2:] == shape

    out = deepwave.elastic(
        la,
        mu,
        bu,
        10.0,
        0.001,
        source_amplitudes_pressure_rate=src,
        source_locations_pressure_rate=sl,
        receiver_locations_p=rl,
        pml_width=2,
        pml_freq=10.0,
        accuracy=4,
        backward_callback=cb_partial,
    )
    out.receiver_amplitudes_p.pow(2).sum().backward()
    assert seen_partial
    assert all(x == (False, True) for x in seen_partial)

    # 2. Viscoelastic multi-mechanism: get_model("ar_k", "inner") must not crash
    qk = _rand_model(shape, 30.0, 10.0, device, 83)
    qs = _rand_model(shape, 25.0, 10.0, device, 84)
    ar_shapes: list[tuple[int, ...]] = []

    def cb_ve(state: deepwave.CallbackState) -> None:
        ar_shapes.append(tuple(state.get_model("ar_k", "inner").shape))

    deepwave.viscoelastic(
        la,
        mu.detach(),
        bu,
        qk,
        qs,
        10.0,
        0.001,
        source_amplitudes_pressure_rate=src,
        source_locations_pressure_rate=sl,
        receiver_locations_p=rl,
        pml_width=2,
        pml_freq=10.0,
        q_n_mechanisms=2,
        q_band=(5.0, 25.0),
        accuracy=4,
        forward_callback=cb_ve,
    )
    assert ar_shapes
    assert all(s == (2,) for s in ar_shapes)

    # 3. Elastic PM backward callback: lamb not writable, c_yy writable & live
    la_pm = la.clone()
    mu_pm = mu.detach().clone()
    bu_pm = bu.clone()
    la_pm[:3, :] = 0.0
    mu_pm[:3, :] = 0.0
    bu_pm[:3, :] = 0.0
    la_pm.requires_grad_(True)
    pm_flags: list[tuple[bool, bool]] = []

    def cb_pm(state: deepwave.CallbackState) -> None:
        pm_flags.append(
            (state.writable("lamb", "gradient"), state.writable("c_yy", "gradient"))
        )
        for name in ("c_yy", "c_yx", "c_xy", "c_xx"):
            state.get_gradient(name, "full", "write").zero_()

    out_pm = deepwave.elastic(
        la_pm,
        mu_pm,
        bu_pm,
        10.0,
        0.001,
        source_amplitudes_pressure_rate=src,
        source_locations_pressure_rate=sl,
        receiver_locations_p=rl,
        pml_width=[0, 3, 3, 3],
        pml_freq=10.0,
        surface_method="pm",
        accuracy=4,
        backward_callback=cb_pm,
    )
    out_pm.receiver_amplitudes_p.pow(2).sum().backward()
    assert pm_flags
    assert all(x == (False, True) for x in pm_flags)
    assert la_pm.grad is not None
    assert float(la_pm.grad.abs().max().item()) == 0.0


def test_no_grad_with_storage_mode_none_succeeds_on_all_propagators() -> None:
    """storage_mode='none' under torch.no_grad() succeeds with rg=True leaves."""
    shape = (10, 10)
    sl = torch.tensor([[[5, 5]]])
    rl = torch.tensor([[[5, 6]]])
    src = torch.randn(1, 1, 2, dtype=torch.float64)
    v = torch.full(shape, 1500.0, dtype=torch.float64, requires_grad=True)
    dv = torch.zeros(shape, dtype=torch.float64)
    dv[2:-2, 2:-2] = 10.0
    dv.requires_grad_(True)
    rho = torch.full(shape, 2000.0, dtype=torch.float64, requires_grad=True)
    drho = torch.full(shape, 5.0, dtype=torch.float64, requires_grad=True)
    la = torch.full(shape, 2.0e9, dtype=torch.float64, requires_grad=True)
    mu = torch.full(shape, 1.0e9, dtype=torch.float64, requires_grad=True)
    bu = torch.full(shape, 5.0e-4, dtype=torch.float64, requires_grad=True)
    q = torch.full(shape, 30.0, dtype=torch.float64, requires_grad=True)
    c11 = torch.full(shape, 4.0e9, dtype=torch.float64, requires_grad=True)
    c13 = torch.full(shape, 1.5e9, dtype=torch.float64, requires_grad=True)
    c33 = torch.full(shape, 3.5e9, dtype=torch.float64, requires_grad=True)
    c55 = torch.full(shape, 1.0e9, dtype=torch.float64, requires_grad=True)
    common = {"pml_width": 2, "pml_freq": 10.0, "accuracy": 2, "storage_mode": "none"}

    with torch.no_grad():
        outs = [
            deepwave.scalar(
                v,
                10.0,
                0.001,
                source_amplitudes=src,
                source_locations=sl,
                receiver_locations=rl,
                **common,
            ),
            deepwave.scalar_born(
                v,
                10.0,
                0.001,
                dv=dv,
                source_amplitudes=src,
                source_locations=sl,
                sc_receiver_locations=rl,
                **common,
            ),
            deepwave.acoustic(
                v,
                rho,
                10.0,
                0.001,
                source_amplitudes_volume_rate=src,
                source_locations_volume_rate=sl,
                receiver_locations_p=rl,
                **common,
            ),
            deepwave.acoustic_born(
                v,
                rho,
                10.0,
                0.001,
                dv=dv,
                drho=drho,
                source_amplitudes_volume_rate=src,
                source_locations_volume_rate=sl,
                sc_receiver_locations_p=rl,
                **common,
            ),
            deepwave.viscoacoustic(
                v,
                rho,
                q,
                10.0,
                0.001,
                q_freq=10.0,
                source_amplitudes_pressure_rate=src,
                source_locations_pressure_rate=sl,
                receiver_locations_p=rl,
                **common,
            ),
            deepwave.acoustic_vti(
                c11,
                c13,
                c33,
                bu,
                10.0,
                0.001,
                source_amplitudes_pressure_rate=src,
                source_locations_pressure_rate=sl,
                receiver_locations_p=rl,
                **common,
            ),
            deepwave.elastic(
                la,
                mu,
                bu,
                10.0,
                0.001,
                source_amplitudes_pressure_rate=src,
                source_locations_pressure_rate=sl,
                receiver_locations_p=rl,
                **common,
            ),
            deepwave.elastic_born(
                la,
                mu,
                bu,
                10.0,
                0.001,
                dlamb=dv,
                source_amplitudes_pressure_rate=src,
                source_locations_pressure_rate=sl,
                sc_receiver_locations_p=rl,
                **common,
            ),
            deepwave.elastic_vti(
                c11,
                c13,
                c33,
                c55,
                bu,
                10.0,
                0.001,
                source_amplitudes_pressure_rate=src,
                source_locations_pressure_rate=sl,
                receiver_locations_p=rl,
                **common,
            ),
            deepwave.viscoelastic(
                la,
                mu,
                bu,
                q,
                q,
                10.0,
                0.001,
                q_freq=10.0,
                source_amplitudes_pressure_rate=src,
                source_locations_pressure_rate=sl,
                receiver_locations_p=rl,
                **common,
            ),
        ]
    assert len(outs) == 10
    for out in outs:
        tensors = [t for t in out if isinstance(t, torch.Tensor) and t.numel() > 0]
        assert tensors
        assert all(torch.isfinite(t).all() for t in tensors)


def test_batched_material_domain_checks_use_spatial_ndim() -> None:
    """Batched 1-D/2-D elastic & elastic_vti validate against spatial ndim."""
    # Batched 2-D elastic with lamb = -0.8 * mu is valid in 2-D (lamb + mu > 0)
    # even though lamb + 2/3*mu < 0 in 3-D.
    mu2 = torch.full((2, 10, 10), 1.0e9, dtype=torch.float64)
    la2_ok = torch.full((2, 10, 10), -0.8e9, dtype=torch.float64)
    la2_bad = torch.full((2, 10, 10), -1.1e9, dtype=torch.float64)
    bu2 = torch.full((2, 10, 10), 5.0e-4, dtype=torch.float64)
    sl2 = torch.tensor([[[5, 5]], [[5, 6]]])
    rl2 = torch.tensor([[[6, 6]], [[6, 5]]])
    src = torch.randn(2, 1, 2, dtype=torch.float64)
    deepwave.elastic(
        la2_ok,
        mu2,
        bu2,
        10.0,
        0.001,
        source_amplitudes_pressure_rate=src,
        source_locations_pressure_rate=sl2,
        receiver_locations_p=rl2,
        pml_width=2,
        pml_freq=10.0,
        accuracy=2,
    )
    with pytest.raises(deepwave.DeepwaveValueError, match="material requires"):
        deepwave.elastic(
            la2_bad,
            mu2,
            bu2,
            10.0,
            0.001,
            source_amplitudes_pressure_rate=src,
            source_locations_pressure_rate=sl2,
            receiver_locations_p=rl2,
            pml_width=2,
            pml_freq=10.0,
            accuracy=2,
        )

    # Batched 2-D elastic_vti (c11.ndim == 3, c66=None) must reject c13^2 > c11*c33.
    one = torch.ones((2, 10, 10), dtype=torch.float64)
    with pytest.raises(deepwave.DeepwaveValueError, match="normal block"):
        deepwave.elastic_vti(
            one * 4.0e9,
            one * 5.0e9,
            one * 4.0e9,
            one * 1.0e9,
            one * 5.0e-4,
            10.0,
            0.001,
            source_amplitudes_pressure_rate=src,
            source_locations_pressure_rate=sl2,
            receiver_locations_p=rl2,
            pml_width=2,
            pml_freq=10.0,
            accuracy=2,
        )


def test_upsample_and_downsample_preserve_float64_precision() -> None:
    """upsample/downsample keep full float64 precision for window, taper, shift."""
    torch.manual_seed(900)
    sig = torch.randn(2, 32, dtype=torch.float64)
    up = deepwave.discretisation.upsample(sig, 2, freq_taper_frac=0.1, time_taper=True)
    down = deepwave.discretisation.downsample(
        up, 2, freq_taper_frac=0.1, time_taper=True, shift=0.25
    )
    assert up.dtype == torch.float64
    assert down.dtype == torch.float64

    # Verify shift=0.25 exactness against analytic float64 cosine.
    t = torch.arange(64, dtype=torch.float64)
    pure = torch.cos(2.0 * torch.pi * 3.0 * t / 64.0)
    shifted = deepwave.discretisation.downsample(pure, 2, shift=0.25)
    t_down = torch.arange(0, 64, 2, dtype=torch.float64)
    expected = torch.cos(2.0 * torch.pi * 3.0 * (t_down - 0.25) / 64.0)
    assert_strict_parity(
        shifted, expected, rtol=1e-13, label="downsample float64 shift"
    )


def test_acoustic_vti_pressure_receiver_dedup_preserves_within_channel_check() -> None:
    """Duplicate pressure receiver still fails even if also present in sigma_v."""
    shape = (10, 10)
    one = torch.ones(shape, dtype=torch.float64)
    src = torch.randn(1, 1, 2, dtype=torch.float64)
    sl = torch.tensor([[[5, 5]]])
    own_v = torch.tensor([[[6, 6]]])
    dup_p = torch.tensor([[[6, 6], [6, 6]]])
    with pytest.raises(deepwave.DeepwaveRuntimeError, match="unique"):
        deepwave.acoustic_vti(
            one * 4.0e9,
            one * 1.5e9,
            one * 3.5e9,
            one * 5.0e-4,
            10.0,
            0.001,
            source_amplitudes_pressure_rate=src,
            source_locations_pressure_rate=sl,
            receiver_locations_sigma_v=own_v,
            receiver_locations_p=dup_p,
            pml_width=2,
            pml_freq=10.0,
            accuracy=2,
        )


def test_vacuum_free_surface_emits_no_zero_width_face_warning() -> None:
    """Vacuum top layer with pml_width=[0, ...] emits zero ZeroWidthFaceWarning."""
    shape = (12, 12)
    la = torch.full(shape, 2.0e9, dtype=torch.float64)
    mu = torch.full(shape, 1.0e9, dtype=torch.float64)
    bu = torch.full(shape, 5.0e-4, dtype=torch.float64)
    la[:2, :] = 0.0
    mu[:2, :] = 0.0
    bu[:2, :] = 0.0
    src = torch.randn(1, 1, 2, dtype=torch.float64)
    sl = torch.tensor([[[6, 6]]])
    rl = torch.tensor([[[6, 8]]])

    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        deepwave.elastic(
            la,
            mu,
            bu,
            10.0,
            0.001,
            source_amplitudes_pressure_rate=src,
            source_locations_pressure_rate=sl,
            receiver_locations_p=rl,
            pml_width=[0, 3, 3, 3],
            pml_freq=10.0,
            accuracy=4,
        )
    zw = [w for w in record if issubclass(w.category, deepwave.ZeroWidthFaceWarning)]
    assert not zw, [str(w.message) for w in zw]


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("storage_mode", ["device", "cpu", "disk"])
@pytest.mark.parametrize("cb_freq", [1, 2])
def test_storage_modes_chunked_callbacks_and_continuation(
    device: str, storage_mode: str, cb_freq: int, tmp_path: Any
) -> None:
    """All storage modes + chunked callbacks + continuation match eager exactly."""
    torch.manual_seed(999)
    shape = (12, 12)
    v0 = _rand_model(shape, 1500.0, 150.0, device, 90)
    src0 = torch.randn(2, 1, 5, dtype=torch.float64, device=device)
    sl = torch.tensor([[[5, 5]], [[6, 6]]], device=device)
    rl = torch.tensor([[[7, 7]], [[5, 7]]], device=device)
    wr = torch.randn(2, 1, 5, dtype=torch.float64, device=device)

    res: dict[str, list[torch.Tensor]] = {}
    for bk in ("compiled", "eager"):
        v = v0.clone().requires_grad_(True)
        src = src0.clone().requires_grad_(True)
        kw: dict[str, Any] = {
            "source_amplitudes": src,
            "source_locations": sl,
            "receiver_locations": rl,
            "pml_width": 2,
            "pml_freq": 10.0,
            "accuracy": 4,
            "backend": bk,
        }
        if bk == "compiled":
            kw["storage_mode"] = storage_mode
            if storage_mode == "disk":
                kw["storage_path"] = str(tmp_path)
            kw["backward_callback"] = lambda state: None
            kw["callback_frequency"] = cb_freq
        out = deepwave.scalar(v, 10.0, 0.001, **kw)
        g_v, g_s = torch.autograd.grad((out.receiver_amplitudes * wr).sum(), (v, src))
        res[bk] = [out.receiver_amplitudes.detach(), g_v.detach(), g_s.detach()]

    for i, (a, b) in enumerate(zip(res["compiled"], res["eager"], strict=True)):
        assert_strict_parity(a, b, label=f"storage={storage_mode} cb={cb_freq} idx={i}")


@pytest.mark.parametrize("device", _DEVICES)
def test_ops_laplacian_cpml_custom_and_mismatched_profiles_exact_adjoint(
    device: str,
) -> None:
    """laplacian_cpml compiled & eager match even for mismatched/custom profiles."""
    torch.manual_seed(1101)
    n_shots, nx = 2, 20
    # 1) Mismatched accuracy: acc=4 profiles passed to acc=2 laplacian_cpml
    profs_acc4 = deepwave.ops.cpml_profiles(
        (nx,),
        5.0,
        dt=1e-3,
        max_vel=2000.0,
        pml_width=3,
        accuracy=4,
        grid="scalar",
        dtype=torch.float64,
        device=device,
    )
    # 2) Arbitrary custom profiles with non-zero support everywhere
    profs_custom = [
        torch.randn(nx, dtype=torch.float64, device=device) * 0.2 for _ in range(3)
    ]
    for label, profs in (("mismatched_acc", profs_acc4), ("custom", profs_custom)):
        u0 = torch.randn(n_shots, nx, dtype=torch.float64, device=device)
        p0 = torch.randn(n_shots, nx, dtype=torch.float64, device=device)
        z0 = torch.randn(n_shots, nx, dtype=torch.float64, device=device)
        w = [torch.randn_like(u0) for _ in range(3)]
        v = [torch.randn_like(u0) for _ in range(3)]
        res: dict[str, list[torch.Tensor]] = {}
        for bk in ("compiled", "eager"):
            u = u0.clone().requires_grad_(True)
            p = p0.clone().requires_grad_(True)
            z = z0.clone().requires_grad_(True)
            lap, (pn,), (zn,) = deepwave.ops.laplacian_cpml(
                u,
                5.0,
                accuracy=2,
                pml_profiles=profs,
                pml_width=3,
                psi=(p,),
                zeta=(z,),
                backend=bk,
            )
            loss = (lap.pow(2) * w[0] + pn.pow(2) * w[1] + zn.pow(2) * w[2]).sum()
            g1_direct = torch.autograd.grad(loss, (u, p, z), retain_graph=True)
            g1 = torch.autograd.grad(loss, (u, p, z), create_graph=True)
            g2 = torch.autograd.grad(
                sum((gi * vi).sum() for gi, vi in zip(g1, v, strict=True)),
                (u, p, z),
            )
            res[bk] = [
                lap.detach(),
                pn.detach(),
                zn.detach(),
                *(g.detach() for g in g1_direct),
                *(g.detach() for g in g1),
                *(g.detach() for g in g2),
            ]
        for idx, (a, b) in enumerate(zip(res["compiled"], res["eager"], strict=True)):
            assert_strict_parity(
                a, b, label=f"laplacian_cpml {label} {device} idx={idx}"
            )


def test_ops_vmap_over_locations_and_zero_shots_and_mpml_validation() -> None:
    """Vmap over locations, n_shots==0, M-PML shapes, and mpml_fraction >= 0."""
    # 1) vmap over locations alone in scatter_add & gather
    field = torch.randn(1, 8, 8, dtype=torch.float64)
    amp = torch.randn(1, 2, dtype=torch.float64)
    locs = torch.tensor(
        [[[[2, 3], [4, 5]]], [[[1, 1], [6, 6]]], [[[3, 4], [5, 2]]]],
        dtype=torch.long,
    )
    vm_g = torch.func.vmap(lambda loc: deepwave.ops.gather(field, loc))(locs)
    ref_g = torch.stack(
        [deepwave.ops.gather(field, locs[i], backend="eager") for i in range(3)]
    )
    assert_strict_parity(vm_g, ref_g, label="vmap gather over locations")

    vm_s = torch.func.vmap(lambda loc: deepwave.ops.scatter_add(field, amp, loc))(locs)
    ref_s = torch.stack(
        [
            deepwave.ops.scatter_add(field, amp, locs[i], backend="eager")
            for i in range(3)
        ]
    )
    assert_strict_parity(vm_s, ref_s, label="vmap scatter_add over locations")

    # 2) n_shots == 0 on apply_boundary, scatter_add, gather
    u0 = torch.empty(0, 12, 12, dtype=torch.float64)
    a0 = torch.empty(0, 2, dtype=torch.float64)
    l0 = torch.empty(0, 2, 2, dtype=torch.long)
    for bk in ("compiled", "eager"):
        assert deepwave.ops.apply_boundary(
            u0, "free", accuracy=4, backend=bk
        ).shape == (0, 12, 12)
        assert deepwave.ops.scatter_add(u0, a0, l0, backend=bk).shape == (0, 12, 12)
        assert deepwave.ops.gather(u0, l0, backend=bk).shape == (0, 2)

    # 3) M-PML profile strict shape validation (reject 0 or >1 leading dim)
    for bad_shape in ((0, 12, 12), (2, 12, 12), (1, 1, 12, 12)):
        bad_profs = [torch.zeros(bad_shape, dtype=torch.float64) for _ in range(4)]
        with pytest.raises(deepwave.DeepwaveValueError, match="M-PML profile"):
            deepwave.ops.staggered_grad_cpml(
                torch.zeros(1, 12, 12, dtype=torch.float64),
                5.0,
                pml_profiles=bad_profs,
                pml_width=2,
                mpml=True,
            )

    # 4) Negative / NaN mpml_fraction rejected for all grids
    for grid in ("scalar", "staggered_int", "staggered_half", "elastic"):
        for bad_frac in (-0.1, float("nan")):
            with pytest.raises(deepwave.DeepwaveValueError, match="mpml_fraction"):
                deepwave.ops.cpml_profiles(
                    (12, 12), 5.0, 1e-3, 1500.0, grid=grid, mpml_fraction=bad_frac
                )


def test_downsample_and_upsample_integer_signals() -> None:
    """upsample/downsample handle integer signals with time_taper and shift."""
    sig_int = torch.tensor([1, 2, 3, 4, 3, 2, 1, 0], dtype=torch.int64)
    sig_f32 = sig_int.to(torch.float32)
    up_i = deepwave.discretisation.upsample(sig_int, 2, time_taper=True)
    up_f = deepwave.discretisation.upsample(sig_f32, 2, time_taper=True)
    assert_strict_parity(up_i, up_f, rtol=1e-6, label="upsample int64")
    dn_i = deepwave.discretisation.downsample(sig_int, 2, time_taper=True, shift=0.5)
    dn_f = deepwave.discretisation.downsample(sig_f32, 2, time_taper=True, shift=0.5)
    assert_strict_parity(dn_i, dn_f, rtol=1e-6, label="downsample int64")


def test_elastic_pm_forward_callback_exposes_live_stiffness() -> None:
    """elastic(surface_method='pm') forward_callback exposes live c_* stiffness."""
    shape = (12, 12)
    la = torch.full(shape, 2.0e9, dtype=torch.float64)
    mu = torch.full(shape, 1.0e9, dtype=torch.float64)
    bu = torch.full(shape, 5.0e-4, dtype=torch.float64)
    la[:2, :] = 0.0
    mu[:2, :] = 0.0
    bu[:2, :] = 0.0
    src = torch.randn(1, 1, 4, dtype=torch.float64)
    sl = torch.tensor([[[5, 6]]])
    rl = torch.tensor([[[6, 7]]])

    base = deepwave.elastic(
        la,
        mu,
        bu,
        10.0,
        0.001,
        source_amplitudes_pressure_rate=src,
        source_locations_pressure_rate=sl,
        receiver_locations_p=rl,
        pml_width=[0, 3, 3, 3],
        pml_freq=10.0,
        surface_method="pm",
        accuracy=4,
    ).receiver_amplitudes_p

    seen: list[tuple[bool, bool]] = []

    def cb(state: deepwave.CallbackState) -> None:
        seen.append((state.writable("lamb", "model"), state.writable("c_yy", "model")))
        if state.step == 0:
            state.get_model("c_yy", "inner", "write").mul_(0.5)

    with torch.no_grad():
        edited = deepwave.elastic(
            la,
            mu,
            bu,
            10.0,
            0.001,
            source_amplitudes_pressure_rate=src,
            source_locations_pressure_rate=sl,
            receiver_locations_p=rl,
            pml_width=[0, 3, 3, 3],
            pml_freq=10.0,
            surface_method="pm",
            accuracy=4,
            forward_callback=cb,
        ).receiver_amplitudes_p

    assert seen
    assert all(x == (False, True) for x in seen)
    assert float((edited - base).abs().max().item()) > 0.0


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_decompress_large_grid_z_and_double_buf_cpu_storage() -> None:
    """Exercise >65535 grid-stride decompress & repeated double-buf CPU close."""
    # 1) 3-D with nz_padded * n_shots = (64 + 8) * 1025 = 73800 > 65535
    #    (while core1 3-D acc=4 f32 uses bz=2 -> gz=34850 <= 65535).
    v3 = torch.full(
        (64, 4, 4), 1500.0, dtype=torch.float32, device="cuda", requires_grad=True
    )
    n_shots = 1025
    src3 = torch.ones((n_shots, 1, 2), dtype=torch.float32, device="cuda")
    sl3 = torch.full((n_shots, 1, 3), 2, dtype=torch.long, device="cuda")
    rl3 = torch.full((n_shots, 1, 3), 2, dtype=torch.long, device="cuda")
    out3 = deepwave.scalar(
        v3,
        10.0,
        0.001,
        source_amplitudes=src3,
        source_locations=sl3,
        receiver_locations=rl3,
        pml_width=2,
        pml_freq=10.0,
        accuracy=4,
        storage_compression=True,
    )
    (g3,) = torch.autograd.grad(out3.receiver_amplitudes.sum(), (v3,))
    assert torch.isfinite(g3).all()
    assert float(g3.abs().max().item()) > 0.0

    # 2) Repeated CUDA storage_mode="cpu" double-buffered backward close stress
    for comp in (False, True):
        for rep in range(4):
            v = torch.full(
                (16, 16),
                1500.0 + rep,
                dtype=torch.float32,
                device="cuda",
                requires_grad=True,
            )
            src = torch.randn(2, 1, 6, dtype=torch.float32, device="cuda")
            sl = torch.tensor([[[8, 8]], [[8, 9]]], device="cuda")
            rl = torch.tensor([[[8, 10]], [[9, 8]]], device="cuda")
            out = deepwave.scalar(
                v,
                10.0,
                0.001,
                source_amplitudes=src,
                source_locations=sl,
                receiver_locations=rl,
                pml_width=2,
                pml_freq=10.0,
                accuracy=4,
                storage_mode="cpu",
                storage_compression=comp,
            )
            (gv,) = torch.autograd.grad(out.receiver_amplitudes.pow(2).sum(), (v,))
            assert torch.isfinite(gv).all()
