"""Physics, plane-strain, attenuation, and compiled parity tests for viscoelastic."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch
from helpers import assert_strict_parity

from deepwave import (
    Viscoelastic,
    elastic,
    viscoelastic,
    vpvsrho_to_lambmubuoyancy,
)
from deepwave.attenuation import qkqs_to_qpqs, qpqs_to_qkqs
from deepwave.wavelets import ricker

if TYPE_CHECKING:
    from pathlib import Path

_DEVICES = ["cpu"] + (
    [pytest.param("cuda", marks=pytest.mark.gpu)] if torch.cuda.is_available() else []
)


def test_qp_qs_and_qk_qs_roundtrip_and_passivity() -> None:
    """(q_p, q_s) <-> (q_k, q_s) converts invertibly and rejects passive violations."""
    vp = torch.tensor([2500.0, 3200.0], dtype=torch.float64)
    vs = torch.tensor([1200.0, 1800.0], dtype=torch.float64)
    qp = torch.tensor([45.0, 80.0], dtype=torch.float64)
    qs = torch.tensor([25.0, 40.0], dtype=torch.float64)

    qk, qs_out = qpqs_to_qkqs(vp, vs, qp, qs)
    assert torch.all(qk > 0)
    assert torch.equal(qs_out, qs)
    qp_back, qs_back = qkqs_to_qpqs(vp, vs, qk, qs_out)
    assert torch.allclose(qp_back, qp, atol=1e-12, rtol=1e-12)
    assert torch.equal(qs_back, qs)

    # Passivity violation: 1/Q_k = (M/K)/Q_p - (4mu/3K)/Q_s <= 0 when Q_p >> Q_s
    with pytest.raises(ValueError, match=r"passive|positive|Q_k|Q_K|q_k"):
        qpqs_to_qkqs(
            vp[:1],
            vs[:1],
            torch.tensor([1000.0], dtype=torch.float64),
            torch.tensor([5.0], dtype=torch.float64),
        )


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("ndim", [2, 3])
def test_viscoelastic_lossless_limit_matches_elastic(device: str, ndim: int) -> None:
    """In the Q_K = Q_S = +inf limit, viscoelastic reduces exactly to elastic."""
    torch.manual_seed(17 + ndim)
    shape = (12, 12) if ndim == 2 else (9, 9, 9)
    dx, dt, nt = 5.0, 0.0005, 5
    vp = torch.full(
        shape, 2000.0, dtype=torch.float64, device=device
    ) + 40.0 * torch.randn(shape, dtype=torch.float64, device=device)
    vs = torch.full(
        shape, 1100.0, dtype=torch.float64, device=device
    ) + 25.0 * torch.randn(shape, dtype=torch.float64, device=device)
    rho = torch.full(shape, 2000.0, dtype=torch.float64, device=device)
    lamb0, mu0, buoy0 = vpvsrho_to_lambmubuoyancy(vp, vs, rho)
    q_inf = torch.full(shape, float("inf"), dtype=torch.float64, device=device)
    amp0 = torch.randn(1, 1, nt, dtype=torch.float64, device=device)
    c_loc = [[s // 2 for s in shape]]
    r_loc = [[s // 2 - 1 for s in shape]]
    src = torch.tensor([c_loc], device=device)
    rec = torch.tensor([r_loc], device=device)

    l1, m1, b1, a1 = (t.clone().requires_grad_(True) for t in (lamb0, mu0, buoy0, amp0))
    out_ve = viscoelastic(
        l1,
        m1,
        b1,
        q_inf,
        q_inf,
        dx,
        dt,
        q_freq=25.0,
        source_amplitudes_y=a1,
        source_locations_y=src,
        receiver_locations_y=rec,
        pml_width=3,
        pml_freq=25.0,
        accuracy=4,
        backend="compiled",
    )
    g_ve = torch.autograd.grad(
        (out_ve.receiver_amplitudes_y**2).sum(), (l1, m1, b1, a1)
    )

    l2, m2, b2, a2 = (t.clone().requires_grad_(True) for t in (lamb0, mu0, buoy0, amp0))
    out_el = elastic(
        l2,
        m2,
        b2,
        dx,
        dt,
        source_amplitudes_y=a2,
        source_locations_y=src,
        receiver_locations_y=rec,
        pml_width=3,
        pml_freq=25.0,
        accuracy=4,
        backend="compiled",
    )
    g_el = torch.autograd.grad(
        (out_el.receiver_amplitudes_y**2).sum(), (l2, m2, b2, a2)
    )

    assert_strict_parity(out_ve.receiver_amplitudes_y, out_el.receiver_amplitudes_y)
    for ga, gb in zip(g_ve, g_el, strict=True):
        assert_strict_parity(ga, gb)


@pytest.mark.parametrize("device", _DEVICES)
def test_viscoelastic_2d_exact_plane_strain_matches_3d_periodic_slice(
    device: str,
) -> None:
    """2D viscoelastic matches a z-invariant 3D viscoelastic slice (plane strain)."""
    # nz=36 keeps the no-slip rigid z-faces (>16 cells from nz//2) strictly
    # outside the 16-step accuracy=2 cone of dependence of the mid-plane slice,
    # making the 3-D mid-plane an exact plane-strain match to 2-D.
    ny, nx, nz = 18, 18, 36
    dx, dt, nt = 5.0, 0.0005, 16
    freq = 25.0
    vp2 = torch.full((ny, nx), 2200.0, dtype=torch.float64, device=device)
    vs2 = torch.full((ny, nx), 1200.0, dtype=torch.float64, device=device)
    rho2 = torch.full((ny, nx), 2000.0, dtype=torch.float64, device=device)
    lamb2, mu2, buoy2 = vpvsrho_to_lambmubuoyancy(vp2, vs2, rho2)
    qk2 = torch.full((ny, nx), 25.0, dtype=torch.float64, device=device)
    qs2 = torch.full((ny, nx), 15.0, dtype=torch.float64, device=device)
    amp = ricker(freq, nt, dt, 0.004, dtype=torch.float64).reshape(1, 1, nt).to(device)

    out2 = viscoelastic(
        lamb2,
        mu2,
        buoy2,
        qk2,
        qs2,
        dx,
        dt,
        q_band=(5.0, 50.0),
        q_n_mechanisms=2,
        source_amplitudes_y=amp,
        source_locations_y=torch.tensor([[[9, 9]]], device=device),
        receiver_locations_y=torch.tensor([[[6, 11]]], device=device),
        pml_width=4,
        pml_freq=freq,
        accuracy=2,
        backend="compiled",
    )

    # Tile identically along z (axis 0), frictionless rigid on z faces (exact plane
    # strain: vz = 0 and d/dz = 0 everywhere), and uniform line-source along all z.
    lamb3 = lamb2.unsqueeze(0).expand(nz, ny, nx).contiguous()
    mu3 = mu2.unsqueeze(0).expand(nz, ny, nx).contiguous()
    buoy3 = buoy2.unsqueeze(0).expand(nz, ny, nx).contiguous()
    qk3 = qk2.unsqueeze(0).expand(nz, ny, nx).contiguous()
    qs3 = qs2.unsqueeze(0).expand(nz, ny, nx).contiguous()
    src3 = torch.tensor([[[z, 9, 9] for z in range(nz)]], device=device)
    amp3 = amp.expand(1, nz, nt).contiguous()
    rec3 = torch.tensor([[[nz // 2, 6, 11]]], device=device)

    out3 = viscoelastic(
        lamb3,
        mu3,
        buoy3,
        qk3,
        qs3,
        dx,
        dt,
        q_band=(5.0, 50.0),
        q_n_mechanisms=2,
        source_amplitudes_y=amp3,
        source_locations_y=src3,
        receiver_locations_y=rec3,
        pml_width=[0, 0, 4, 4, 4, 4],
        boundary=["rigid", "rigid", "pml", "pml", "pml", "pml"],
        pml_freq=freq,
        accuracy=2,
        backend="compiled",
    )

    assert_strict_parity(
        out2.receiver_amplitudes_y, out3.receiver_amplitudes_y, rtol=1e-11
    )


def test_viscoelastic_attenuation_increases_as_q_decreases() -> None:
    """Peak propagated amplitude decreases monotonically with lower Q."""
    ny, nx = 44, 44
    dx, dt, nt = 5.0, 0.0005, 260
    freq = 25.0
    vp = torch.full((ny, nx), 2000.0, dtype=torch.float64)
    vs = torch.full((ny, nx), 1100.0, dtype=torch.float64)
    rho = torch.full((ny, nx), 2000.0, dtype=torch.float64)
    lamb, mu, buoy = vpvsrho_to_lambmubuoyancy(vp, vs, rho)
    amp = ricker(freq, nt, dt, 1.5 / freq, dtype=torch.float64).reshape(1, 1, nt)
    src = torch.tensor([[[22, 16]]])
    rec = torch.tensor([[[22, 28]]])

    peaks = []
    for q_val in (15.0, 40.0, float("inf")):
        q = torch.full((ny, nx), q_val, dtype=torch.float64)
        out = viscoelastic(
            lamb,
            mu,
            buoy,
            q,
            q,
            dx,
            dt,
            q_band=(5.0, 50.0),
            q_n_mechanisms=3,
            source_amplitudes_y=amp,
            source_locations_y=src,
            receiver_locations_y=rec,
            pml_width=10,
            pml_freq=freq,
            accuracy=4,
        )
        peaks.append(out.receiver_amplitudes_y.abs().max().item())

    assert 0.0 < peaks[0] < peaks[1] < peaks[2]


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("n_mechanisms", [1, 3])
def test_viscoelastic_compiled_matches_eager_all_gradients(
    device: str, ndim: int, n_mechanisms: int
) -> None:
    """Compiled viscoelastic matches eager across model, source, and state grads."""
    torch.manual_seed(31 + ndim * 10 + n_mechanisms)
    shape = (12, 13) if ndim == 2 else (9, 9, 10)
    dx, dt, nt = 5.0, 0.0004, 4
    vp = torch.full(
        shape, 2000.0, dtype=torch.float64, device=device
    ) + 40.0 * torch.randn(shape, dtype=torch.float64, device=device)
    vs = torch.full(
        shape, 1100.0, dtype=torch.float64, device=device
    ) + 25.0 * torch.randn(shape, dtype=torch.float64, device=device)
    rho = torch.full(shape, 2000.0, dtype=torch.float64, device=device)
    lamb0, mu0, buoy0 = vpvsrho_to_lambmubuoyancy(vp, vs, rho)
    qk0 = torch.full(
        shape, 35.0, dtype=torch.float64, device=device
    ) + 3.0 * torch.rand(shape, dtype=torch.float64, device=device)
    qs0 = torch.full(
        shape, 20.0, dtype=torch.float64, device=device
    ) + 2.0 * torch.rand(shape, dtype=torch.float64, device=device)
    amp0 = torch.randn(2, 1, nt, dtype=torch.float64, device=device)
    c1 = [s // 2 for s in shape]
    c2 = [s // 2 - 1 for s in shape]
    src = torch.tensor([[c1], [c2]], device=device)
    rec = torch.tensor([[c2], [c1]], device=device)

    res = {}
    for backend in ("compiled", "eager"):
        ins = [
            t.clone().requires_grad_(True) for t in (lamb0, mu0, buoy0, qk0, qs0, amp0)
        ]
        q_kw = {"q_freq": 25.0} if n_mechanisms == 1 else {"q_band": (5.0, 50.0)}
        out = viscoelastic(
            ins[0],
            ins[1],
            ins[2],
            ins[3],
            ins[4],
            dx,
            dt,
            q_n_mechanisms=n_mechanisms,
            **q_kw,
            source_amplitudes_y=ins[5],
            source_locations_y=src,
            receiver_locations_y=rec,
            pml_width=3,
            pml_freq=25.0,
            mpml_fraction=0.1,
            accuracy=4,
            backend=backend,
        )
        loss = (
            (out.receiver_amplitudes_y**2).sum()
            + (out.vy_0**2).sum()
            + (out.sigmayy_0**2).sum()
        )
        grads = torch.autograd.grad(loss, ins)
        res[backend] = (
            out.receiver_amplitudes_y.detach(),
            *(g.detach() for g in grads),
        )

    for c_val, e_val in zip(res["compiled"], res["eager"], strict=True):
        assert_strict_parity(c_val, e_val, rtol=1e-11)


@pytest.mark.parametrize("device", _DEVICES)
def test_viscoelastic_storage_modes_callbacks_and_module(
    tmp_path: Path, device: str
) -> None:
    """Viscoelastic module, storage modes (device/cpu/disk), and callbacks match."""
    torch.manual_seed(64)
    shape = (12, 12)
    dx, dt, nt = 5.0, 0.0005, 5
    vp = torch.full(shape, 2000.0, dtype=torch.float64, device=device)
    vs = torch.full(shape, 1100.0, dtype=torch.float64, device=device)
    rho = torch.full(shape, 2000.0, dtype=torch.float64, device=device)
    lamb0, mu0, buoy0 = vpvsrho_to_lambmubuoyancy(vp, vs, rho)
    qk0 = torch.full(shape, 30.0, dtype=torch.float64, device=device)
    qs0 = torch.full(shape, 20.0, dtype=torch.float64, device=device)
    amp = torch.randn(1, 1, nt, dtype=torch.float64, device=device)
    src = torch.tensor([[[6, 6]]], device=device)
    rec = torch.tensor([[[4, 7]]], device=device)

    grads = {}
    for mode in ("device", "cpu", "disk"):
        mod = Viscoelastic(
            lamb0.clone(),
            mu0.clone(),
            buoy0.clone(),
            qk0.clone(),
            qs0.clone(),
            dx,
            lamb_requires_grad=True,
            mu_requires_grad=True,
            buoyancy_requires_grad=True,
            q_k_requires_grad=True,
            q_s_requires_grad=True,
        )
        seen_steps: list[int] = []
        out = mod(
            dt,
            q_band=(5.0, 50.0),
            q_n_mechanisms=2,
            source_amplitudes_y=amp,
            source_locations_y=src,
            receiver_locations_y=rec,
            pml_width=3,
            pml_freq=25.0,
            storage_mode=mode,
            **({"storage_path": str(tmp_path)} if mode == "disk" else {}),
            forward_callback=lambda s, log=seen_steps: log.append(s.step),
            callback_frequency=2,
        )
        assert seen_steps == [0, 2, 4]
        (out.receiver_amplitudes_y**2).sum().backward()
        grads[mode] = [
            mod.lamb.grad.detach().clone(),
            mod.mu.grad.detach().clone(),
            mod.buoyancy.grad.detach().clone(),
            mod.q_k.grad.detach().clone(),
            mod.q_s.grad.detach().clone(),
        ]

    for mode in ("cpu", "disk"):
        for g_ref, g_m in zip(grads["device"], grads[mode], strict=True):
            assert_strict_parity(g_m, g_ref, rtol=1e-12)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("ndim", [2, 3])
def test_viscoelastic_fluid_solid_vacuum_triple_interface(
    device: str, ndim: int
) -> None:
    """Fluid (mu=0), solid (mu>0), and vacuum (buoyancy=0) layers match eager."""
    torch.manual_seed(301 + ndim)
    shape = (15, 14) if ndim == 2 else (11, 10, 10)
    dx, dt, nt = 5.0, 0.0004, 5
    lamb0 = torch.full(shape, 4.0e9, dtype=torch.float64, device=device)
    mu0 = torch.full(shape, 2.0e9, dtype=torch.float64, device=device)
    buoy0 = torch.full(shape, 1.0 / 2000.0, dtype=torch.float64, device=device)
    qk0 = torch.full(shape, 40.0, dtype=torch.float64, device=device)
    qs0 = torch.full(shape, 25.0, dtype=torch.float64, device=device)
    # Top vacuum layer (buoyancy = lamb = mu = 0)
    lamb0[:3] = 0.0
    mu0[:3] = 0.0
    buoy0[:3] = 0.0
    # Middle fluid layer (mu = 0, lamb > 0, buoyancy > 0)
    mu0[3:7] = 0.0
    lamb0[3:7] = 2.25e9
    buoy0[3:7] = 1.0 / 1000.0
    amp0 = torch.randn(1, 1, nt, dtype=torch.float64, device=device)
    src_c = [8] + [s // 2 for s in shape[1:]]
    rec_c = [5] + [s // 2 for s in shape[1:]]
    src = torch.tensor([[src_c]], device=device)
    rec = torch.tensor([[rec_c]], device=device)

    def _run(backend: str) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        ins = tuple(
            t.clone().requires_grad_(True) for t in (lamb0, mu0, buoy0, qk0, qs0, amp0)
        )
        out = viscoelastic(
            ins[0],
            ins[1],
            ins[2],
            ins[3],
            ins[4],
            dx,
            dt,
            q_freq=25.0,
            source_amplitudes_y=ins[5],
            source_locations_y=src,
            receiver_locations_p=rec,
            pml_width=[0, 3] + [3, 3] * (ndim - 1),
            pml_freq=25.0,
            accuracy=4,
            backend=backend,
        )
        grads = torch.autograd.grad(out.receiver_amplitudes_p.pow(2).sum(), ins)
        return out.receiver_amplitudes_p, grads

    rc, gc = _run("compiled")
    re_, ge = _run("eager")
    assert_strict_parity(rc, re_, rtol=1e-11)
    for ga, gb in zip(gc, ge, strict=True):
        assert_strict_parity(ga, gb, rtol=1e-10)


@pytest.mark.parametrize(
    "device",
    ["cpu"]
    + (
        [pytest.param("cuda", marks=pytest.mark.gpu)]
        if torch.cuda.is_available()
        else []
    ),
)
@pytest.mark.parametrize("n_mech", [1, 3])
@pytest.mark.parametrize(
    "rg_mask",
    [
        (True, False, False, False, False),
        (False, True, False, False, False),
        (False, False, True, False, False),
        (False, False, False, True, False),
        (False, False, False, False, True),
        (True, False, False, False, True),
        (False, True, False, True, False),
    ],
)
def test_viscoelastic_partial_requires_grad_subsets(
    device: str, n_mech: int, rg_mask: tuple[bool, bool, bool, bool, bool]
) -> None:
    """Partial ``requires_grad`` model subsets match eager for ``L=1`` and ``L=3``.

    Uses ``nt=8`` (do not shrink: at ``accuracy=2`` with source/receiver 2 cells
    apart, fewer steps leave GSLS ``q_k``/``q_s`` gradients zero or tiny).
    """
    from helpers import assert_strict_parity

    torch.manual_seed(400 + n_mech)
    shape = (12, 12)
    lamb0 = torch.full(shape, 4.0e9, dtype=torch.float64, device=device)
    mu0 = torch.full(shape, 2.0e9, dtype=torch.float64, device=device)
    buoy0 = torch.full(shape, 1.0 / 2000.0, dtype=torch.float64, device=device)
    qk0 = torch.full(shape, 35.0, dtype=torch.float64, device=device)
    qs0 = torch.full(shape, 22.0, dtype=torch.float64, device=device)
    amp0 = torch.randn(1, 1, 8, dtype=torch.float64, device=device)
    src = torch.tensor([[[6, 6]]], device=device)
    rec = torch.tensor([[[6, 8]]], device=device)

    def _run(backend: str) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        mods = [
            t.clone().requires_grad_(rg)
            for t, rg in zip((lamb0, mu0, buoy0, qk0, qs0), rg_mask, strict=True)
        ]
        out = viscoelastic(
            *mods,
            5.0,
            0.0004,
            q_freq=25.0 if n_mech == 1 else None,
            q_n_mechanisms=n_mech,
            q_band=(5.0, 50.0) if n_mech > 1 else None,
            source_amplitudes_y=amp0,
            source_locations_y=src,
            receiver_locations_p=rec,
            pml_width=2,
            pml_freq=25.0,
            accuracy=2,
            backend=backend,
        )
        req_mods = tuple(m for m, rg in zip(mods, rg_mask, strict=True) if rg)
        grads = torch.autograd.grad(out.receiver_amplitudes_p.pow(2).sum(), req_mods)
        return out.receiver_amplitudes_p, grads

    rc, gc = _run("compiled")
    re_, ge = _run("eager")
    assert_strict_parity(
        rc, re_, rtol=1e-11, require_nonzero=True, label=f"ve_sub/{device}/rec"
    )
    for idx, (ga, gb) in enumerate(zip(gc, ge, strict=True)):
        assert_strict_parity(
            ga,
            gb,
            rtol=1e-10,
            require_nonzero=True,
            label=f"ve_sub/{device}/L={n_mech}/g[{idx}]",
        )


def test_viscoelastic_input_validation() -> None:
    """``viscoelastic`` rejects 1-D models, bad Q, bad mpml, and small max_vel."""
    lamb1d = torch.full((12,), 4.0e9)
    amp = torch.zeros(1, 1, 4)
    with pytest.raises(ValueError, match=r"2-D|3-D"):
        viscoelastic(
            lamb1d,
            lamb1d * 0.5,
            torch.full((12,), 1.0 / 2000.0),
            torch.full((12,), 30.0),
            torch.full((12,), 20.0),
            5.0,
            0.0004,
            source_amplitudes_x=amp,
            source_locations_x=torch.tensor([[[6]]]),
            q_freq=25.0,
        )
    s = (10, 10)
    lamb = torch.full(s, 4.0e9)
    mu = torch.full(s, 2.0e9)
    b = torch.full(s, 1.0 / 2000.0)
    q = torch.full(s, 30.0)
    sl = torch.tensor([[[5, 5]]])
    with pytest.raises(ValueError, match="q_k > 0"):
        viscoelastic(
            lamb,
            mu,
            b,
            -q,
            q,
            5.0,
            0.0004,
            source_amplitudes_y=amp,
            source_locations_y=sl,
            q_freq=25.0,
        )
    with pytest.raises(ValueError, match="q_s > 0"):
        viscoelastic(
            lamb,
            mu,
            b,
            q,
            torch.zeros(s),
            5.0,
            0.0004,
            source_amplitudes_y=amp,
            source_locations_y=sl,
            q_freq=25.0,
        )
    with pytest.raises(ValueError, match="mpml_fraction"):
        viscoelastic(
            lamb,
            mu,
            b,
            q,
            q,
            5.0,
            0.0004,
            source_amplitudes_y=amp,
            source_locations_y=sl,
            q_freq=25.0,
            mpml_fraction=1.0,
        )
    with pytest.raises(ValueError, match="max_vel"):
        viscoelastic(
            lamb,
            mu,
            b,
            q,
            q,
            5.0,
            0.0004,
            source_amplitudes_y=amp,
            source_locations_y=sl,
            q_freq=25.0,
            max_vel=100.0,
        )


def test_viscoelastic_2d_three_mech_torch_compile_qs_grad_parity() -> None:
    """2-D CPU ``torch.compile`` matches eager on ``q_s.grad`` for ``L=3``.

    Regression test: PyTorch 2.6 CPU Inductor miscompiled ``index_select``
    backward in ``_stagger_inv_q_2d_corners`` at ``q_n_mechanisms=3``,
    silently corrupting ``q_s.grad`` by 15%--132%. Uses ``nt=16`` (do not
    shrink: waves must cross multiple cells and exercise all 3 GSLS modes).
    """
    from helpers import assert_strict_parity

    torch.manual_seed(1010)
    ny, nx, nt, dt = 14, 16, 16, 0.0004
    vp = 1500.0 + 300.0 * torch.rand(ny, nx, dtype=torch.float64)
    vs = 800.0 + 200.0 * torch.rand(ny, nx, dtype=torch.float64)
    rho = 1800.0 + 500.0 * torch.rand(ny, nx, dtype=torch.float64)
    lamb0, mu0, buoy0 = vpvsrho_to_lambmubuoyancy(vp, vs, rho)
    qk0 = 20.0 + 50.0 * torch.rand(ny, nx, dtype=torch.float64)
    qs0 = 15.0 + 40.0 * torch.rand(ny, nx, dtype=torch.float64)
    src0 = torch.randn(1, 1, nt, dtype=torch.float64)
    sl0 = torch.tensor([[[7, 8]]])
    rl0 = torch.tensor([[[4, 5], [10, 11]]])
    w0 = torch.randn(1, 2, nt, dtype=torch.float64)

    def fn(qs: torch.Tensor) -> torch.Tensor:
        return viscoelastic(
            lamb0,
            mu0,
            buoy0,
            qk0,
            qs,
            5.0,
            dt,
            q_n_mechanisms=3,
            q_band=(5.0, 50.0),
            sources={"y": (src0, sl0)},
            receivers={"y": rl0},
            pml_width=4,
            pml_freq=25.0,
            mpml_fraction=0.15,
            max_vel=3500.0,
        ).receiver_amplitudes_y

    qs_ref = qs0.clone().requires_grad_(True)
    (g_ref,) = torch.autograd.grad((fn(qs_ref) * w0).sum(), (qs_ref,))

    qs_cmp = qs0.clone().requires_grad_(True)
    compiled_fn = torch.compile(fn, fullgraph=True)
    (g_cmp,) = torch.autograd.grad((compiled_fn(qs_cmp) * w0).sum(), (qs_cmp,))
    assert_strict_parity(
        g_cmp, g_ref, rtol=1e-11, require_nonzero=True, label="viscoelastic_L3_qs_grad"
    )
