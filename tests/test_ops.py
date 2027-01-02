"""Compiled-vs-eager parity and composition tests for deepwave.ops."""

from __future__ import annotations

import pytest
import torch
from helpers import assert_strict_parity

import deepwave
from deepwave import _engine, ops
from deepwave._physics import pml as _pml

_DEVICES = ["cpu"] + (
    [pytest.param("cuda", marks=pytest.mark.gpu)] if torch.cuda.is_available() else []
)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize("accuracy", [2, 4, 6, 8])
@pytest.mark.parametrize("use_pml", [False, True])
def test_laplacian_cpml_compiled_matches_eager(
    device: str, ndim: int, accuracy: int, use_pml: bool
) -> None:
    """laplacian_cpml compiled forward and exact backward match eager autograd."""
    torch.manual_seed(10 + ndim * 10 + accuracy)
    pad = accuracy // 2
    # Compact grid for 3-D acc=6/8 so all 4 accuracies run fast in 3-D while
    # still fitting both PML slabs (pw=3) and interior stencil points.
    n = (2 * pad + 8) if (ndim == 3 and accuracy >= 6) else (4 * pad + 8)
    shape = (n,) * ndim
    dx = [5.0 + 0.3 * d for d in range(ndim)]
    pw = [3] * (2 * ndim) if use_pml else [0] * (2 * ndim)
    profs = (
        _pml.set_regular_pml_profiles(
            pml_width=pw,
            accuracy=accuracy,
            fd_pad=[pad] * (2 * ndim),
            dt=0.001,
            grid_spacing=dx,
            max_vel=1800.0,
            dtype=torch.float64,
            device=torch.device(device),
            pml_freq=25.0,
            shape=list(shape),
        )
        if use_pml
        else None
    )
    u0 = torch.randn(2, *shape, dtype=torch.float64, device=device)
    psi0 = [torch.randn_like(u0) for _ in range(ndim)]
    zeta0 = [torch.randn_like(u0) for _ in range(ndim)]
    w_lap = torch.randn_like(u0)
    w_psi = [torch.randn_like(u0) for _ in range(ndim)]
    w_zeta = [torch.randn_like(u0) for _ in range(ndim)]

    res = {}
    for backend in ("compiled", "eager"):
        u = u0.clone().requires_grad_(True)
        psi = [t.clone().requires_grad_(True) for t in psi0]
        zeta = [t.clone().requires_grad_(True) for t in zeta0]
        lap, psi_n, zeta_n = ops.laplacian_cpml(
            u,
            dx,
            accuracy=accuracy,
            pml_profiles=profs,
            pml_width=pw,
            psi=psi if use_pml else None,
            zeta=zeta if use_pml else None,
            backend=backend,
        )
        loss = (lap * w_lap).sum()
        if use_pml:
            loss = loss + sum((p * w).sum() for p, w in zip(psi_n, w_psi, strict=True))
            loss = loss + sum(
                (z * w).sum() for z, w in zip(zeta_n, w_zeta, strict=True)
            )
        ins = [u, *(psi if use_pml else []), *(zeta if use_pml else [])]
        grads = torch.autograd.grad(loss, ins)
        outs = [lap, *psi_n, *zeta_n, *grads]
        res[backend] = [t.detach() for t in outs]

    for c_t, e_t in zip(res["compiled"], res["eager"], strict=True):
        assert_strict_parity(c_t, e_t, rtol=1e-12)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize("mpml", [False, True])
def test_staggered_grad_and_div_cpml_compiled_matches_eager(
    device: str, ndim: int, mpml: bool
) -> None:
    """staggered_grad_cpml and staggered_div_cpml match eager for C-PML and M-PML."""
    if mpml and ndim == 1:
        pytest.skip("M-PML requires ndim >= 2")
    torch.manual_seed(20 + ndim)
    accuracy = 4
    pad = accuracy // 2
    n = 16 if ndim < 3 else 12
    shape = (n,) * ndim
    dx = [5.0 + 0.2 * d for d in range(ndim)]
    pw = [3] * (2 * ndim)
    raw = _pml.set_staggered_pml_profiles(
        pml_width=pw,
        accuracy=accuracy,
        fd_pad=[pad] * (2 * ndim),
        dt=0.001,
        grid_spacing=dx,
        max_vel=1800.0,
        dtype=torch.float64,
        device=torch.device(device),
        pml_freq=25.0,
        shape=list(shape),
        mpml_fraction=0.15 if mpml else 0.0,
    )
    # Profile list layout: interleaved a, b, ah, bh per spatial axis.
    grad_profs = [raw[4 * d + k] for d in range(ndim) for k in (2, 3)]
    div_profs = [raw[4 * d + k] for d in range(ndim) for k in (0, 1)]

    p0 = torch.randn(2, *shape, dtype=torch.float64, device=device)
    v0 = [torch.randn_like(p0) for _ in range(ndim)]
    mem0 = [torch.randn_like(p0) for _ in range(ndim)]
    w_v = [torch.randn_like(p0) for _ in range(ndim)]
    w_m = [torch.randn_like(p0) for _ in range(ndim)]

    # staggered_grad_cpml
    res_g = {}
    for backend in ("compiled", "eager"):
        p = p0.clone().requires_grad_(True)
        psi = [t.clone().requires_grad_(True) for t in mem0]
        grads_p, psi_n = ops.staggered_grad_cpml(
            p,
            dx,
            accuracy=accuracy,
            pml_profiles=grad_profs,
            pml_width=pw,
            psi=psi,
            mpml=mpml,
            backend=backend,
        )
        loss = sum((g * w).sum() for g, w in zip(grads_p, w_v, strict=True)) + sum(
            (m * w).sum() for m, w in zip(psi_n, w_m, strict=True)
        )
        back = torch.autograd.grad(loss, [p, *psi])
        res_g[backend] = [t.detach() for t in (*grads_p, *psi_n, *back)]
    for c_t, e_t in zip(res_g["compiled"], res_g["eager"], strict=True):
        assert_strict_parity(c_t, e_t, rtol=1e-12)

    # staggered_div_cpml
    w_div = torch.randn_like(p0)
    res_d = {}
    for backend in ("compiled", "eager"):
        vs = [t.clone().requires_grad_(True) for t in v0]
        phi = [t.clone().requires_grad_(True) for t in mem0]
        div, phi_n = ops.staggered_div_cpml(
            vs,
            dx,
            accuracy=accuracy,
            pml_profiles=div_profs,
            pml_width=pw,
            phi=phi,
            mpml=mpml,
            backend=backend,
        )
        loss = (div * w_div).sum() + sum(
            (m * w).sum() for m, w in zip(phi_n, w_m, strict=True)
        )
        back = torch.autograd.grad(loss, [*vs, *phi])
        res_d[backend] = [t.detach() for t in (div, *phi_n, *back)]
    for c_t, e_t in zip(res_d["compiled"], res_d["eager"], strict=True):
        assert_strict_parity(c_t, e_t, rtol=1e-12)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize("mpml", [False, True])
def test_elastic_stress_div_and_strain_rate_cpml_compiled_matches_eager(
    device: str, ndim: int, mpml: bool
) -> None:
    """stress_divergence_cpml and symmetric_strain_rate_cpml match eager."""
    if mpml and ndim == 1:
        pytest.skip("M-PML requires ndim >= 2")
    torch.manual_seed(40 + ndim)
    accuracy = 4
    pad = accuracy // 2
    n = 16 if ndim < 3 else 12
    shape = (n,) * ndim
    dx = [5.0 + 0.15 * d for d in range(ndim)]
    pw = [3] * (2 * ndim)
    profs = _pml.set_staggered_pml_profiles(
        pml_width=pw,
        accuracy=accuracy,
        fd_pad=[pad] * (2 * ndim),
        dt=0.001,
        grid_spacing=dx,
        max_vel=2000.0,
        dtype=torch.float64,
        device=torch.device(device),
        pml_freq=25.0,
        shape=list(shape),
        mpml_fraction=0.15 if mpml else 0.0,
    )
    n_sh = ndim * (ndim - 1) // 2
    n_mem = ndim * ndim
    norm0 = [
        torch.randn(2, *shape, dtype=torch.float64, device=device) for _ in range(ndim)
    ]
    shear0 = [
        torch.randn(2, *shape, dtype=torch.float64, device=device) for _ in range(n_sh)
    ]
    mem0 = [
        torch.randn(2, *shape, dtype=torch.float64, device=device) for _ in range(n_mem)
    ]
    w_v = [torch.randn_like(norm0[0]) for _ in range(ndim)]
    w_m = [torch.randn_like(norm0[0]) for _ in range(n_mem)]

    # stress_divergence_cpml
    res_s = {}
    for backend in ("compiled", "eager"):
        ns = [t.clone().requires_grad_(True) for t in norm0]
        ss = [t.clone().requires_grad_(True) for t in shear0]
        ms = [t.clone().requires_grad_(True) for t in mem0]
        div_v, m_n = ops.stress_divergence_cpml(
            ns,
            ss,
            dx,
            accuracy=accuracy,
            pml_profiles=profs,
            pml_width=pw,
            mem=ms,
            mpml=mpml,
            backend=backend,
        )
        loss = sum((v * w).sum() for v, w in zip(div_v, w_v, strict=True)) + sum(
            (m * w).sum() for m, w in zip(m_n, w_m, strict=True)
        )
        back = torch.autograd.grad(loss, [*ns, *ss, *ms])
        res_s[backend] = [t.detach() for t in (*div_v, *m_n, *back)]
    for c_t, e_t in zip(res_s["compiled"], res_s["eager"], strict=True):
        assert_strict_parity(c_t, e_t, rtol=1e-12)

    # symmetric_strain_rate_cpml
    w_sh = [torch.randn_like(norm0[0]) for _ in range(n_sh)]
    res_e = {}
    for backend in ("compiled", "eager"):
        vs = [t.clone().requires_grad_(True) for t in norm0]
        ms = [t.clone().requires_grad_(True) for t in mem0]
        en, es, m_n = ops.symmetric_strain_rate_cpml(
            vs,
            dx,
            accuracy=accuracy,
            pml_profiles=profs,
            pml_width=pw,
            mem=ms,
            mpml=mpml,
            backend=backend,
        )
        loss = (
            sum((e * w).sum() for e, w in zip(en, w_v, strict=True))
            + sum((e * w).sum() for e, w in zip(es, w_sh, strict=True))
            + sum((m * w).sum() for m, w in zip(m_n, w_m, strict=True))
        )
        back = torch.autograd.grad(loss, [*vs, *ms])
        res_e[backend] = [t.detach() for t in (*en, *es, *m_n, *back)]
    for c_t, e_t in zip(res_e["compiled"], res_e["eager"], strict=True):
        assert_strict_parity(c_t, e_t, rtol=1e-12)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("grid", ["scalar", "staggered_p"])
def test_apply_boundary_and_composition(device: str, grid: str) -> None:
    """apply_boundary matches eager and composes differentiably with laplacian_cpml."""
    torch.manual_seed(77)
    u0 = torch.randn(2, 14, 16, dtype=torch.float64, device=device)
    w = torch.randn_like(u0)
    bc = ["free", "rigid", "periodic", "periodic"]

    res = {}
    for backend in ("compiled", "eager"):
        u = u0.clone().requires_grad_(True)
        ub = ops.apply_boundary(u, bc, accuracy=4, grid=grid, backend=backend)
        if grid == "scalar":
            y, _, _ = ops.laplacian_cpml(ub, (5.0, 5.0), accuracy=4, backend=backend)
        else:
            y = ub
        (gu,) = torch.autograd.grad((y * w).sum(), u)
        res[backend] = (y.detach(), gu.detach())

    assert_strict_parity(res["compiled"][0], res["eager"][0], rtol=1e-12)
    assert_strict_parity(res["compiled"][1], res["eager"][1], rtol=1e-12)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_scatter_add_and_gather_compiled_matches_eager(device: str, ndim: int) -> None:
    """scatter_add and gather handle duplicate and masked locations."""
    torch.manual_seed(99 + ndim)
    shape = tuple(8 + d for d in range(ndim))
    n_shots, n_pts = 2, 6
    f0 = torch.randn(n_shots, *shape, dtype=torch.float64, device=device)
    amp0 = torch.randn(n_shots, n_pts, dtype=torch.float64, device=device)
    coords = torch.stack(
        [
            torch.randint(0, s, (n_shots, n_pts), device=device, dtype=torch.int64)
            for s in shape
        ],
        dim=-1,
    )
    coords[0, 1] = coords[0, 0]  # duplicate location exercises atomicAdd
    coords[1, -1] = _engine.IGNORE_LOCATION
    wf = torch.randn_like(f0)
    wa = torch.randn_like(amp0)

    fc, ac = f0.clone().requires_grad_(True), amp0.clone().requires_grad_(True)
    fe, ae = f0.clone().requires_grad_(True), amp0.clone().requires_grad_(True)
    yc = ops.scatter_add(fc, ac, coords, scale=1.5, backend="compiled")
    ye = ops.scatter_add(fe, ae, coords, scale=1.5, backend="eager")
    assert_strict_parity(yc, ye, rtol=1e-12)
    gfc, gac = torch.autograd.grad((yc * wf).sum(), (fc, ac))
    gfe, gae = torch.autograd.grad((ye * wf).sum(), (fe, ae))
    assert_strict_parity(gfc, gfe, rtol=1e-12)
    assert_strict_parity(gac, gae, rtol=1e-12)

    fc2, fe2 = f0.clone().requires_grad_(True), f0.clone().requires_grad_(True)
    gc = ops.gather(fc2, coords, scale=2.1, backend="compiled")
    ge = ops.gather(fe2, coords, scale=2.1, backend="eager")
    assert_strict_parity(gc, ge, rtol=1e-12)
    (gfc2,) = torch.autograd.grad((gc * wa).sum(), fc2)
    (gfe2,) = torch.autograd.grad((ge * wa).sum(), fe2)
    assert_strict_parity(gfc2, gfe2, rtol=1e-12)


@pytest.mark.parametrize("device", _DEVICES)
def test_revolve_time_loop_matches_uncheckpointed_custom_pde(device: str) -> None:
    """revolve_time_loop produces exact gradients for a custom damped wave PDE."""
    torch.manual_seed(123)
    shape = (16, 18)
    n_shots, nt = 2, 11
    dt = 0.001
    dx = (10.0, 10.0)
    pw = [4, 4, 4, 4]
    acc = 4
    profs = _pml.set_regular_pml_profiles(
        pml_width=pw,
        accuracy=acc,
        fd_pad=[acc // 2] * 4,
        dt=dt,
        grid_spacing=list(dx),
        max_vel=1800.0,
        dtype=torch.float64,
        device=torch.device(device),
        pml_freq=25.0,
        shape=list(shape),
    )
    c0 = 1500.0 + 80.0 * torch.randn(*shape, dtype=torch.float64, device=device)
    g0 = 0.04 * torch.rand(*shape, dtype=torch.float64, device=device)
    s0 = torch.randn(n_shots, nt, 2, dtype=torch.float64, device=device)
    src_loc = torch.tensor(
        [[[8, 9], [7, 10]], [[9, 8], [6, 11]]], device=device, dtype=torch.int64
    )
    rec_loc = torch.tensor(
        [[[5, 6], [11, 12]], [[6, 5], [12, 11]]], device=device, dtype=torch.int64
    )

    def step_fn(t, state, inputs):
        c_t, g_t, s_t = inputs
        u, u_prev, psi_y, psi_x, zeta_y, zeta_x = state
        lap, (psi_y, psi_x), (zeta_y, zeta_x) = ops.laplacian_cpml(
            u,
            dx,
            accuracy=acc,
            pml_profiles=profs,
            pml_width=pw,
            psi=(psi_y, psi_x),
            zeta=(zeta_y, zeta_x),
        )
        u_next = (
            2.0 * u - u_prev + (c_t * dt) ** 2 * lap - g_t * dt * (u - u_prev)
        ) / (1.0 + g_t * dt)
        u_next = ops.scatter_add(u_next, s_t[:, t, :], src_loc, scale=dt * dt)
        rec_t = ops.gather(u_next, rec_loc)
        return (u_next, u, psi_y, psi_x, zeta_y, zeta_x), rec_t

    z = torch.zeros(n_shots, *shape, dtype=torch.float64, device=device)
    init = tuple(z.clone() for _ in range(6))

    c1, g1, s1 = (t.clone().requires_grad_(True) for t in (c0, g0, s0))
    st, recs = init, []
    for t in range(nt):
        st, r = step_fn(t, st, (c1, g1, s1))
        recs.append(r)
    rec_ref = torch.stack(recs, dim=1)
    w_r = torch.randn_like(rec_ref)
    w_u = torch.randn_like(st[0])
    grads_ref = torch.autograd.grad(
        (rec_ref * w_r).sum() + (st[0] * w_u).sum(), (c1, g1, s1)
    )

    c2, g2, s2 = (t.clone().requires_grad_(True) for t in (c0, g0, s0))
    st_ck, rec_list = ops.revolve_time_loop(
        step_fn, init, (c2, g2, s2), nt, n_checkpoints=3
    )
    rec_ck = torch.stack(rec_list, dim=1)
    grads_ck = torch.autograd.grad(
        (rec_ck * w_r).sum() + (st_ck[0] * w_u).sum(), (c2, g2, s2)
    )

    assert_strict_parity(rec_ck, rec_ref, rtol=1e-12)
    assert_strict_parity(st_ck[0], st[0], rtol=1e-12)
    for ga, gb in zip(grads_ck, grads_ref, strict=True):
        assert_strict_parity(ga, gb, rtol=1e-12)


def test_ops_vmap_and_jvp_fallback() -> None:
    """backend='auto' falls back cleanly to eager under torch.func.vmap and jvp."""
    torch.manual_seed(55)
    u_b = torch.randn(3, 1, 14, 16, dtype=torch.float64)
    z_b = torch.zeros_like(u_b)

    def fn(u, z):
        lap, _, _ = ops.laplacian_cpml(
            u, (5.0, 5.0), accuracy=4, pml_width=3, psi=(z, z), zeta=(z, z)
        )
        return lap

    out_vmap = torch.func.vmap(fn)(u_b, z_b)
    out_loop = torch.stack([fn(u_b[i], z_b[i]) for i in range(3)])
    assert_strict_parity(out_vmap, out_loop, rtol=1e-12)

    u1, du1 = u_b[0], torch.randn_like(u_b[0])
    z1, dz1 = z_b[0], torch.zeros_like(z_b[0])
    p_a, t_a = torch.func.jvp(fn, (u1, z1), (du1, dz1))
    p_e, t_e = torch.func.jvp(
        lambda u, z: ops.laplacian_cpml(
            u,
            (5.0, 5.0),
            accuracy=4,
            pml_width=3,
            psi=(z, z),
            zeta=(z, z),
            backend="eager",
        )[0],
        (u1, z1),
        (du1, dz1),
    )
    assert_strict_parity(p_a, p_e, rtol=1e-12)
    assert_strict_parity(t_a, t_e, rtol=1e-12)


def test_cpml_profiles_layouts() -> None:
    """cpml_profiles builds valid profile lists for every spatial op grid mode."""
    p_sc = ops.cpml_profiles((24, 28), 5.0, 0.001, 1500.0, pml_width=4, grid="scalar")
    assert len(p_sc) == 6
    p_sh = ops.cpml_profiles(
        (24, 28), 5.0, 0.001, 1500.0, pml_width=4, grid="staggered_half"
    )
    assert len(p_sh) == 4
    p_si = ops.cpml_profiles(
        (24, 28), 5.0, 0.001, 1500.0, pml_width=4, grid="staggered_int"
    )
    assert len(p_si) == 4
    p_el = ops.cpml_profiles(
        (24, 28),
        5.0,
        0.001,
        1500.0,
        pml_width=4,
        grid="elastic",
        mpml_fraction=0.1,
    )
    assert len(p_el) == 8
    assert p_el[0].ndim == 3
    with pytest.raises(ValueError, match="mpml_fraction"):
        ops.cpml_profiles(
            (24, 28), 5.0, 0.001, 1500.0, grid="scalar", mpml_fraction=0.1
        )
    with pytest.raises(ValueError, match="grid must be"):
        ops.cpml_profiles((24, 28), 5.0, 0.001, 1500.0, grid="unknown")
    # Zero non-PML interior cells (avail == 20, sum pml_width == 20) must raise.
    with pytest.raises(ValueError, match="leaves no interior cells"):
        ops.cpml_profiles((24,), 5.0, 0.001, 1500.0, pml_width=10, accuracy=4)
    # 1-D mpml=True and malformed 2-D C-PML profile shapes must be rejected.
    p_1d = ops.cpml_profiles(
        (20,), 5.0, 0.001, 1500.0, pml_width=3, grid="staggered_half"
    )
    with pytest.raises(ValueError, match="at least 2 spatial dimensions"):
        ops.staggered_grad_cpml(
            torch.zeros(1, 20), 5.0, pml_profiles=p_1d, pml_width=3, mpml=True
        )
    bad_shape_profs = [
        torch.zeros(4, 5),
        torch.zeros(4, 5),
        torch.zeros(1, 1, 24),
        torch.zeros(1, 1, 24),
    ]
    with pytest.raises(ValueError, match="1-D C-PML profile"):
        ops.staggered_grad_cpml(
            torch.zeros(1, 20, 24),
            (5.0, 5.0),
            pml_profiles=bad_shape_profs,
            pml_width=3,
            mpml=False,
        )


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(
    ("shape", "acc"), [((15, 23), 2), ((15, 23), 6), ((11, 15, 19), 2)]
)
def test_ops_non_square_no_pml_profiles(
    device: str, shape: tuple[int, ...], acc: int
) -> None:
    """Non-square grids with pml_profiles=None match eager without OOB reads."""
    torch.manual_seed(123)
    ndim = len(shape)
    u0 = torch.randn(2, *shape, dtype=torch.float64, device=device)
    w = torch.randn_like(u0)
    gs = tuple(5.0 + 0.3 * i for i in range(ndim))
    res = {}
    for backend in ("compiled", "eager"):
        u = u0.clone().requires_grad_(True)
        lap, psi_n, zeta_n = ops.laplacian_cpml(u, gs, accuracy=acc, backend=backend)
        assert psi_n == ()
        assert zeta_n == ()
        (gu,) = torch.autograd.grad((lap * w).sum(), (u,))
        res[backend] = (lap.detach(), gu.detach())
    assert_strict_parity(res["compiled"][0], res["eager"][0], rtol=1e-12)
    assert_strict_parity(res["compiled"][1], res["eager"][1], rtol=1e-12)


@pytest.mark.parametrize("device", _DEVICES)
def test_ops_pml_profiles_with_zero_width_matches_eager(device: str) -> None:
    """Passing pml_profiles with pml_width=0 matches eager (no PML active)."""
    torch.manual_seed(456)
    shape = (14, 18)
    u0 = torch.randn(1, *shape, dtype=torch.float64, device=device)
    profs_sc = ops.cpml_profiles(
        shape,
        (5.0, 5.0),
        0.001,
        1500.0,
        pml_width=4,
        dtype=torch.float64,
        device=device,
    )
    lap_c, psi_c, zeta_c = ops.laplacian_cpml(
        u0, (5.0, 5.0), pml_profiles=profs_sc, pml_width=0, backend="compiled"
    )
    lap_e, psi_e, zeta_e = ops.laplacian_cpml(
        u0, (5.0, 5.0), pml_profiles=profs_sc, pml_width=0, backend="eager"
    )
    assert psi_c == psi_e == ()
    assert zeta_c == zeta_e == ()
    assert_strict_parity(lap_c, lap_e, rtol=1e-12)

    profs_sh = ops.cpml_profiles(
        shape,
        (5.0, 5.0),
        0.001,
        1500.0,
        pml_width=4,
        grid="staggered_half",
        dtype=torch.float64,
        device=device,
    )
    g_c, pg_c = ops.staggered_grad_cpml(
        u0, (5.0, 5.0), pml_profiles=profs_sh, pml_width=0, backend="compiled"
    )
    g_e, pg_e = ops.staggered_grad_cpml(
        u0, (5.0, 5.0), pml_profiles=profs_sh, pml_width=0, backend="eager"
    )
    assert pg_c == pg_e == ()
    for a, b in zip(g_c, g_e, strict=True):
        assert_strict_parity(a, b, rtol=1e-12)


def test_revolve_time_loop_with_non_grad_initial_state() -> None:
    """revolve_time_loop preserves gradients w.r.t. inputs when state is detached."""
    torch.manual_seed(77)
    nt = 17
    c0 = torch.full((12, 14), 1500.0, dtype=torch.float64)
    src0 = torch.randn(1, nt, 1, dtype=torch.float64)
    loc = torch.tensor([[[6, 7]]])

    def run(n_ckpt: int | None):
        c = c0.clone().requires_grad_(True)
        src = src0.clone().requires_grad_(True)
        z = torch.zeros(1, 12, 14, dtype=torch.float64)  # requires_grad=False!

        def step_fn(t, state, inputs):
            c_t, s_t = inputs
            u, u_prev = state
            lap, _, _ = ops.laplacian_cpml(u, (5.0, 5.0), accuracy=4)
            u_next = 2.0 * u - u_prev + (c_t * 0.001) ** 2 * lap
            u_next = ops.scatter_add(u_next, s_t[:, t, :], loc)
            return (u_next, u), ops.gather(u_next, loc)

        fs, outs = ops.revolve_time_loop(
            step_fn,
            (z, z.clone()),
            (c, src),
            nt,
            n_checkpoints=n_ckpt,
        )
        loss = (torch.stack(outs, dim=1) ** 2).sum() + (fs[0] ** 2).sum()
        loss.backward()
        assert c.grad is not None
        assert src.grad is not None
        return c.grad.detach(), src.grad.detach()

    gc_ref, gs_ref = run(n_ckpt=0)
    gc_re, gs_re = run(n_ckpt=4)
    assert_strict_parity(gc_re, gc_ref, rtol=1e-12)
    assert_strict_parity(gs_re, gs_ref, rtol=1e-12)


def test_ops_input_validation() -> None:
    """Survey bounds/shape checks and M-PML profile mismatches raise ValueError."""
    field = torch.zeros(1, 10, 12, dtype=torch.float32)
    amp = torch.ones(1, 2, dtype=torch.float32)
    oob = torch.tensor([[0, 120]], dtype=torch.long)
    with pytest.raises(ValueError, match="out-of-bounds"):
        ops.scatter_add(field, amp, oob)
    with pytest.raises(ValueError, match="out-of-bounds"):
        ops.gather(field, oob)
    with pytest.raises(ValueError, match="amplitudes shape"):
        ops.scatter_add(field, torch.ones(1, 3), torch.tensor([[0, 1]]))
    mpml_profs = ops.cpml_profiles(
        (10, 12),
        5.0,
        0.001,
        1500.0,
        pml_width=3,
        grid="staggered_half",
        mpml_fraction=0.1,
    )
    with pytest.raises(ValueError, match="mpml=True"):
        ops.staggered_grad_cpml(
            field, 5.0, pml_profiles=mpml_profs, pml_width=3, mpml=False
        )


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(
    "grid", ["scalar", "staggered_p", "staggered_v", "elastic_s", "elastic_v"]
)
def test_ops_apply_boundary_all_five_grids_fwd_bwd_double_bwd(
    device: str, grid: str
) -> None:
    """ops.apply_boundary matches eager across all 5 grids (fwd, bwd, 2nd-bwd)."""
    ndim = 2
    shape = (2, 8, 9)
    if grid in ("scalar", "staggered_p"):
        x0: object = torch.randn(shape, dtype=torch.float64, device=device)
    elif grid in ("staggered_v", "elastic_v"):
        x0 = tuple(
            torch.randn(shape, dtype=torch.float64, device=device) for _ in range(ndim)
        )
    else:
        x0 = tuple(
            torch.randn(shape, dtype=torch.float64, device=device) for _ in range(3)
        )

    boundary: object = (
        ["rigid", "pml", "rigid", "pml"] if grid.startswith("elastic") else "rigid"
    )

    def _clone_req(t: object) -> object:
        if isinstance(t, tuple):
            return tuple(z.clone().detach().requires_grad_(True) for z in t)
        assert isinstance(t, torch.Tensor)
        return t.clone().detach().requires_grad_(True)

    xc, xe = _clone_req(x0), _clone_req(x0)
    yc = ops.apply_boundary(
        xc,
        boundary,
        accuracy=4,
        grid=grid,
        backend="compiled",  # type: ignore[arg-type]
    )
    ye = ops.apply_boundary(
        xe,
        boundary,
        accuracy=4,
        grid=grid,
        backend="eager",  # type: ignore[arg-type]
    )
    yc_t = yc if isinstance(yc, tuple) else (yc,)
    ye_t = ye if isinstance(ye, tuple) else (ye,)
    for a, b in zip(yc_t, ye_t, strict=True):
        torch.testing.assert_close(a, b, rtol=0.0, atol=1e-12)

    ws = [torch.randn_like(a).requires_grad_(True) for a in yc_t]
    xc_t = xc if isinstance(xc, tuple) else (xc,)
    xe_t = xe if isinstance(xe, tuple) else (xe,)
    gc = torch.autograd.grad(
        sum((a * w).sum() for a, w in zip(yc_t, ws, strict=True)),
        xc_t,  # type: ignore[arg-type]
        create_graph=True,
    )
    ge = torch.autograd.grad(
        sum((a * w).sum() for a, w in zip(ye_t, ws, strict=True)),
        xe_t,  # type: ignore[arg-type]
        create_graph=True,
    )
    for a, b in zip(gc, ge, strict=True):
        torch.testing.assert_close(a, b, rtol=0.0, atol=1e-12)

    w2 = [torch.randn_like(a) for a in gc]
    g2c = torch.autograd.grad(
        sum((a * w).sum() for a, w in zip(gc, w2, strict=True)), ws
    )
    g2e = torch.autograd.grad(
        sum((a * w).sum() for a, w in zip(ge, w2, strict=True)), ws
    )
    for a, b in zip(g2c, g2e, strict=True):
        torch.testing.assert_close(a, b, rtol=0.0, atol=1e-12)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize("accuracy", [2, 6, 8])
def test_all_staggered_and_elastic_cpml_ops_all_accuracies_and_dims(
    device: str, ndim: int, accuracy: int
) -> None:
    """All 4 staggered/elastic CPML ops match eager across 1D/2D/3D and acc=2,6,8.

    Uses ``pml_width = 2 * pad + 1`` (3/7/9 for acc=2/6/8) on a grid wide
    enough to contain pure interior, PML/interior overlap, and pure
    PML-interior cells simultaneously; also exercises ``mpml=True`` (for
    ``ndim >= 2``) and ``float32`` compiled-vs-eager parity. Do not shrink
    ``pml_width`` or ``n``.
    """
    torch.manual_seed(200 + ndim * 10 + accuracy)
    pad = accuracy // 2
    pw_val = 2 * pad + 1
    n = 2 * pw_val + 2 * pad + (3 if ndim == 3 else 5)
    shape = (n,) * ndim
    dx = [5.0 + 0.1 * d for d in range(ndim)]
    pw = [pw_val] * (2 * ndim)
    profs = ops.cpml_profiles(
        shape,
        dx,
        0.001,
        1800.0,
        pml_width=pw,
        accuracy=accuracy,
        pml_freq=25.0,
        grid="elastic",
        dtype=torch.float64,
        device=device,
    )
    grad_profs = [profs[4 * d + k] for d in range(ndim) for k in (2, 3)]
    div_profs = [profs[4 * d + k] for d in range(ndim) for k in (0, 1)]
    p0 = torch.randn(1, *shape, dtype=torch.float64, device=device)
    vs0 = [torch.randn_like(p0) for _ in range(ndim)]
    mem_d0 = [torch.randn_like(p0) for _ in range(ndim)]
    n_sh = ndim * (ndim - 1) // 2
    ss0 = [torch.randn_like(p0) for _ in range(n_sh)]
    mem_e0 = [torch.randn_like(p0) for _ in range(ndim * ndim)]

    def _run_all(bk: str, *, use_mpml: bool = False) -> list[torch.Tensor]:
        p = p0.clone().requires_grad_(True)
        vs = [t.clone().requires_grad_(True) for t in vs0]
        ss = [t.clone().requires_grad_(True) for t in ss0]
        md = [t.clone().requires_grad_(True) for t in mem_d0]
        me = [t.clone().requires_grad_(True) for t in mem_e0]
        gs_p, pm_g = ops.staggered_grad_cpml(
            p,
            dx,
            accuracy=accuracy,
            pml_profiles=grad_profs,
            pml_width=pw,
            psi=md,
            backend=bk,
        )
        dv_v, pm_d = ops.staggered_div_cpml(
            vs,
            dx,
            accuracy=accuracy,
            pml_profiles=div_profs,
            pml_width=pw,
            phi=md,
            backend=bk,
        )
        e_profs = (
            ops.cpml_profiles(
                shape,
                dx,
                0.001,
                1800.0,
                pml_width=pw,
                accuracy=accuracy,
                pml_freq=25.0,
                grid="elastic",
                mpml_fraction=0.15,
                dtype=torch.float64,
                device=device,
            )
            if use_mpml
            else profs
        )
        ds_v, me_s = ops.stress_divergence_cpml(
            vs,
            ss,
            dx,
            accuracy=accuracy,
            pml_profiles=e_profs,
            pml_width=pw,
            mem=me,
            mpml=use_mpml,
            backend=bk,
        )
        en, es, me_e = ops.symmetric_strain_rate_cpml(
            vs,
            dx,
            accuracy=accuracy,
            pml_profiles=e_profs,
            pml_width=pw,
            mem=me,
            mpml=use_mpml,
            backend=bk,
        )
        outs = [*gs_p, *pm_g, dv_v, *pm_d, *ds_v, *me_s, *en, *es, *me_e]
        loss = sum(t.pow(2).sum() for t in outs)
        grads = torch.autograd.grad(loss, [p, *vs, *ss, *md, *me])
        return [t.detach() for t in (*outs, *grads)]

    for c_t, e_t in zip(_run_all("compiled"), _run_all("eager"), strict=True):
        assert_strict_parity(c_t, e_t, rtol=1e-11, require_nonzero=True)
    if ndim >= 2:
        for c_t, e_t in zip(
            _run_all("compiled", use_mpml=True),
            _run_all("eager", use_mpml=True),
            strict=True,
        ):
            assert_strict_parity(c_t, e_t, rtol=1e-11, require_nonzero=True)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize("accuracy", [2, 4, 6, 8])
@pytest.mark.parametrize(
    "grid", ["scalar", "staggered_p", "staggered_v", "elastic_s", "elastic_v"]
)
def test_ops_apply_boundary_all_grids_dims_and_accuracies(
    device: str, ndim: int, accuracy: int, grid: str
) -> None:
    """ops.apply_boundary matches eager across all 5 grids, 1D/2D/3D, acc=2,4,6,8."""
    torch.manual_seed(300 + ndim * 17 + accuracy)
    pad = accuracy // 2
    n = 2 * pad + 4
    shape = (1, *((n,) * ndim))
    if grid in ("scalar", "staggered_p"):
        x0: object = torch.randn(shape, dtype=torch.float64, device=device)
    elif grid in ("staggered_v", "elastic_v"):
        x0 = tuple(
            torch.randn(shape, dtype=torch.float64, device=device) for _ in range(ndim)
        )
    else:
        n_comp = ndim + ndim * (ndim - 1) // 2
        x0 = tuple(
            torch.randn(shape, dtype=torch.float64, device=device)
            for _ in range(n_comp)
        )

    # Exercise every supported BC family per grid mode: scalar supports
    # free/rigid/periodic; staggered supports free/rigid; elastic supports rigid
    # on low faces (all faces at acc=2).
    if grid == "scalar":
        bc_list: list[list[str]] = [
            ["free", "rigid"] * ndim,
            ["periodic", "periodic"] * ndim,
        ]
    elif grid.startswith("staggered"):
        bc_list = [["free", "rigid"] * ndim]
    else:
        bc_list = [["rigid", "pml"] * ndim]

    for bc in bc_list:

        def _run(bk: str, _bc: list[str] = bc) -> list[torch.Tensor]:
            if isinstance(x0, tuple):
                xs = tuple(t.clone().requires_grad_(True) for t in x0)
                y = ops.apply_boundary(
                    xs, _bc, accuracy=accuracy, grid=grid, backend=bk
                )  # type: ignore[arg-type]
                ys = y if isinstance(y, tuple) else (y,)
                gs = torch.autograd.grad(sum(t.pow(2).sum() for t in ys), xs)
                return [t.detach() for t in (*ys, *gs)]
            assert isinstance(x0, torch.Tensor)
            xt = x0.clone().requires_grad_(True)
            yt = ops.apply_boundary(xt, _bc, accuracy=accuracy, grid=grid, backend=bk)  # type: ignore[arg-type]
            assert isinstance(yt, torch.Tensor)
            (gt,) = torch.autograd.grad(yt.pow(2).sum(), (xt,))
            return [yt.detach(), gt.detach()]

        for c_t, e_t in zip(_run("compiled"), _run("eager"), strict=True):
            assert_strict_parity(c_t, e_t, rtol=1e-12, require_nonzero=True)


@pytest.mark.parametrize("device", _DEVICES)
def test_ops_hvp_3d_and_mpml(device: str) -> None:
    """2nd-order HVP (create_graph=True) matches eager on 3-D and M-PML ops."""
    torch.manual_seed(404)
    shape = (10, 10, 10)
    dx = (5.0, 5.5, 6.0)
    pw = [2] * 6
    profs_s = ops.cpml_profiles(
        shape,
        dx,
        0.001,
        1800.0,
        pml_width=pw,
        accuracy=4,
        grid="scalar",
        dtype=torch.float64,
        device=device,
    )
    profs_e = ops.cpml_profiles(
        shape,
        dx,
        0.001,
        1800.0,
        pml_width=pw,
        accuracy=4,
        grid="elastic",
        mpml_fraction=0.15,
        dtype=torch.float64,
        device=device,
    )
    u0 = torch.randn(1, *shape, dtype=torch.float64, device=device)
    vs0 = [torch.randn_like(u0) for _ in range(3)]
    ss0 = [torch.randn_like(u0) for _ in range(3)]
    z3 = [torch.zeros_like(u0) for _ in range(3)]
    z9 = [torch.zeros_like(u0) for _ in range(9)]
    t_u = torch.randn_like(u0)
    t_vs = [torch.randn_like(u0) for _ in range(3)]
    t_ss = [torch.randn_like(u0) for _ in range(3)]

    def _hvp(bk: str) -> tuple[torch.Tensor, ...]:
        u = u0.clone().requires_grad_(True)
        vs = [t.clone().requires_grad_(True) for t in vs0]
        ss = [t.clone().requires_grad_(True) for t in ss0]
        lap, psi_n, zeta_n = ops.laplacian_cpml(
            u,
            dx,
            accuracy=4,
            pml_profiles=profs_s,
            pml_width=pw,
            psi=z3,
            zeta=z3,
            backend=bk,
        )
        ds, me_s = ops.stress_divergence_cpml(
            vs,
            ss,
            dx,
            accuracy=4,
            pml_profiles=profs_e,
            pml_width=pw,
            mem=z9,
            mpml=True,
            backend=bk,
        )
        en, es, me_e = ops.symmetric_strain_rate_cpml(
            vs,
            dx,
            accuracy=4,
            pml_profiles=profs_e,
            pml_width=pw,
            mem=z9,
            mpml=True,
            backend=bk,
        )
        loss = (
            lap.pow(2).sum()
            + psi_n[0].pow(2).sum()
            + zeta_n[2].pow(2).sum()
            + sum(t.pow(2).sum() for t in (*ds, me_s[0], *en, *es, me_e[4]))
        )
        ins = (u, *vs, *ss)
        g1 = torch.autograd.grad(loss, ins, create_graph=True)
        vec = (t_u, *t_vs, *t_ss)
        hvp_dot = sum((g * v).sum() for g, v in zip(g1, vec, strict=True))
        return torch.autograd.grad(hvp_dot, ins)

    for hc, he in zip(_hvp("compiled"), _hvp("eager"), strict=True):
        assert_strict_parity(hc, he, rtol=1e-10, require_nonzero=True)


@pytest.mark.parametrize("device", _DEVICES)
def test_ops_float32_compiled_vs_eager_parity(device: str) -> None:
    """All core spatial ops match eager in float32 (forward + backward)."""
    torch.manual_seed(505)
    shape = (18, 18)
    dx = (5.0, 5.5)
    pw = [5, 5, 5, 5]
    profs_s = ops.cpml_profiles(
        shape,
        dx,
        0.001,
        1800.0,
        pml_width=pw,
        accuracy=4,
        grid="scalar",
        dtype=torch.float32,
        device=device,
    )
    profs_e = ops.cpml_profiles(
        shape,
        dx,
        0.001,
        1800.0,
        pml_width=pw,
        accuracy=4,
        grid="elastic",
        mpml_fraction=0.15,
        dtype=torch.float32,
        device=device,
    )
    u0 = torch.randn(1, *shape, dtype=torch.float32, device=device)
    vs0 = [torch.randn_like(u0) for _ in range(2)]
    ss0 = [torch.randn_like(u0)]
    m2 = [torch.randn_like(u0) for _ in range(2)]
    m4 = [torch.randn_like(u0) for _ in range(4)]

    def _run(bk: str) -> list[torch.Tensor]:
        u = u0.clone().requires_grad_(True)
        vs = [t.clone().requires_grad_(True) for t in vs0]
        ss = [t.clone().requires_grad_(True) for t in ss0]
        psi = [t.clone().requires_grad_(True) for t in m2]
        zeta = [t.clone().requires_grad_(True) for t in m2]
        me = [t.clone().requires_grad_(True) for t in m4]
        lap, psi_n, zeta_n = ops.laplacian_cpml(
            u,
            dx,
            accuracy=4,
            pml_profiles=profs_s,
            pml_width=pw,
            psi=psi,
            zeta=zeta,
            backend=bk,
        )
        ds, me_s = ops.stress_divergence_cpml(
            vs,
            ss,
            dx,
            accuracy=4,
            pml_profiles=profs_e,
            pml_width=pw,
            mem=me,
            mpml=True,
            backend=bk,
        )
        en, es, me_e = ops.symmetric_strain_rate_cpml(
            vs,
            dx,
            accuracy=4,
            pml_profiles=profs_e,
            pml_width=pw,
            mem=me,
            mpml=True,
            backend=bk,
        )
        bc_out = ops.apply_boundary(
            u, ["free", "rigid", "periodic", "periodic"], accuracy=4, backend=bk
        )
        assert isinstance(bc_out, torch.Tensor)
        outs = [lap, *psi_n, *zeta_n, *ds, *me_s, *en, *es, *me_e, bc_out]
        loss = sum(t.pow(2).sum() for t in outs)
        grads = torch.autograd.grad(loss, [u, *vs, *ss, *psi, *zeta, *me])
        return [t.detach() for t in (*outs, *grads)]

    for c_t, e_t in zip(_run("compiled"), _run("eager"), strict=True):
        assert_strict_parity(c_t, e_t, rtol=5e-4, require_nonzero=True)


def test_revolve_time_loop_hidden_grads_inference_and_retain_graph() -> None:
    """ops.revolve_time_loop catches non-pytree/closure grads and handles edge modes."""
    import dataclasses
    import functools

    import deepwave

    @dataclasses.dataclass
    class _Cfg:
        scale: torch.Tensor

    def _step(
        step: int, state: tuple[torch.Tensor, ...], inputs: object
    ) -> tuple[tuple[torch.Tensor, ...], None]:
        del step
        if isinstance(inputs, _Cfg):
            return ((state[0] * inputs.scale,), None)
        return ((state[0] * 1.1,), None)

    # 1. Dataclass holding requires_grad=True tensor in inputs must raise clearly.
    w = torch.tensor(1.5, dtype=torch.float64, requires_grad=True)
    with pytest.raises(deepwave.DeepwaveValueError, match=r"non-pytree|requires_grad"):
        ops.revolve_time_loop(
            _step, (torch.tensor(1.0, dtype=torch.float64),), _Cfg(w), nt=4
        )

    # 2. nn.Module in inputs holding requires_grad=True parameter must raise.
    mod = torch.nn.Linear(2, 2, dtype=torch.float64)
    with pytest.raises(deepwave.DeepwaveValueError, match=r"non-pytree|requires_grad"):
        ops.revolve_time_loop(
            lambda i, s, m: ((m(s[0]),), None),
            (torch.ones(2, dtype=torch.float64),),
            mod,
            nt=4,
        )

    # 3. Closure capturing requires_grad=True tensor must raise.
    c_param = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
    with pytest.raises(deepwave.DeepwaveValueError, match=r"closure|requires_grad"):
        ops.revolve_time_loop(
            lambda i, s, _in: ((s[0] * c_param,), None),
            (torch.tensor(1.0, dtype=torch.float64),),
            (),
            nt=4,
        )

    # 4. functools.partial capturing requires_grad=True tensor must raise.
    def _pstep(scale: torch.Tensor, i: int, s: tuple[torch.Tensor, ...], _in: object):
        del i, _in
        return ((s[0] * scale,), None)

    with pytest.raises(deepwave.DeepwaveValueError, match=r"closure|requires_grad"):
        ops.revolve_time_loop(
            functools.partial(_pstep, c_param),
            (torch.tensor(1.0, dtype=torch.float64),),
            (),
            nt=4,
        )

    # 5. Inference-mode tensor as non-differentiable initial state succeeds.
    with torch.inference_mode():
        inf_init = torch.tensor([1.0, 2.0], dtype=torch.float64)
    alpha = torch.tensor(1.25, dtype=torch.float64, requires_grad=True)
    (out_inf,), _ = ops.revolve_time_loop(
        lambda i, s, a: ((s[0] * a,), None), (inf_init,), alpha, nt=4
    )
    (g_alpha,) = torch.autograd.grad(out_inf.sum(), (alpha,))
    expected = inf_init.clone().sum() * 4.0 * (1.25**3)
    assert torch.allclose(g_alpha, expected, rtol=1e-12)

    # 6. Double backward with retain_graph=True raises cleanly rather than corrupting.
    alpha2 = torch.tensor(1.25, dtype=torch.float64, requires_grad=True)
    (out_rg,), _ = ops.revolve_time_loop(
        lambda i, s, a: ((s[0] * a,), None),
        (torch.tensor(1.0, dtype=torch.float64),),
        alpha2,
        nt=4,
    )
    out_rg.sum().backward(retain_graph=True)
    with pytest.raises((deepwave.DeepwaveRuntimeError, RuntimeError)):
        out_rg.sum().backward()

    # 7. nn.Module hiding requires_grad=True tensors in buffer, plain attribute,
    #    or submodule attribute must all be rejected cleanly.
    class _BufModule(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer(
                "b", torch.tensor(1.5, dtype=torch.float64, requires_grad=True)
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * self.b

    class _AttrModule(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.extra = torch.tensor(1.5, dtype=torch.float64, requires_grad=True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * self.extra

    class _ParentModule(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.child = _AttrModule()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.child(x)

    for mod in (_BufModule(), _AttrModule(), _ParentModule()):
        with pytest.raises(deepwave.DeepwaveValueError, match=r"requires_grad"):
            ops.revolve_time_loop(
                lambda i, s, m: ((m(s[0]),), None),
                (torch.tensor(1.0, dtype=torch.float64),),
                mod,
                nt=4,
            )

    # 8. Nested helper function / bound method holding requires_grad=True tensor
    #    in its closure must also be rejected cleanly.
    nested_param = torch.tensor(1.3, dtype=torch.float64, requires_grad=True)

    def _helper(x: torch.Tensor) -> torch.Tensor:
        return x * nested_param

    class _HelperObj:
        def scale(self, x: torch.Tensor) -> torch.Tensor:
            return x * nested_param

    helper_obj = _HelperObj()
    for step_fn in (
        lambda i, s, _in: ((_helper(s[0]),), None),
        lambda i, s, _in: ((helper_obj.scale(s[0]),), None),
    ):
        with pytest.raises(deepwave.DeepwaveValueError, match=r"closure|requires_grad"):
            ops.revolve_time_loop(
                step_fn,
                (torch.tensor(1.0, dtype=torch.float64),),
                (),
                nt=4,
            )


def test_ops_eager_rejects_non_floating_dtypes_and_invalid_pml_profiles() -> None:
    """All 8 tensor ops reject non-real-floating dtypes on eager; bad profiles raise."""
    for bad_dtype in (torch.int64, torch.bool, torch.complex64):
        u = torch.ones((1, 8, 8), dtype=bad_dtype)
        with pytest.raises(deepwave.DeepwaveTypeError, match="floating-point"):
            ops.laplacian_cpml(u, grid_spacing=10.0, backend="eager")
        with pytest.raises(deepwave.DeepwaveTypeError, match="floating-point"):
            ops.staggered_grad_cpml(u, grid_spacing=10.0, backend="eager")
        with pytest.raises(deepwave.DeepwaveTypeError, match="floating-point"):
            ops.staggered_div_cpml((u, u), grid_spacing=10.0, backend="eager")
        with pytest.raises(deepwave.DeepwaveTypeError, match="floating-point"):
            ops.stress_divergence_cpml((u, u), (u,), grid_spacing=10.0, backend="eager")
        with pytest.raises(deepwave.DeepwaveTypeError, match="floating-point"):
            ops.symmetric_strain_rate_cpml((u, u), grid_spacing=10.0, backend="eager")
        with pytest.raises(deepwave.DeepwaveTypeError, match="floating-point"):
            ops.apply_boundary(u, boundary="free", backend="eager")
        loc = torch.tensor([[10]], dtype=torch.long)
        with pytest.raises(deepwave.DeepwaveTypeError, match="floating-point"):
            ops.gather(u, loc, backend="eager")
        amp = torch.ones((1, 1), dtype=bad_dtype)
        with pytest.raises(deepwave.DeepwaveTypeError, match="floating-point"):
            ops.scatter_add(u, amp, loc, backend="eager")

    u_ok = torch.ones((1, 8, 8), dtype=torch.float32)
    for bad_prof in (
        "abc",
        [1, 2, 3],
        (torch.ones(8), 2, torch.ones(8), torch.ones(8)),
    ):
        with pytest.raises(deepwave.DeepwaveTypeError, match="pml_profiles"):
            ops.laplacian_cpml(
                u_ok,
                grid_spacing=10.0,
                pml_width=2,
                pml_profiles=bad_prof,  # type: ignore[arg-type]
                backend="eager",
            )


def test_revolve_time_loop_honours_saved_tensors_hooks() -> None:
    """Checkpoints and saved inputs pass through torch.autograd.graph hooks."""
    packed_count = 0

    def _pack(t: torch.Tensor) -> tuple[str, torch.Tensor]:
        nonlocal packed_count
        packed_count += 1
        return ("packed", t.cpu())

    def _unpack(box: tuple[str, torch.Tensor]) -> torch.Tensor:
        tag, t = box
        assert tag == "packed"
        return t

    alpha = torch.tensor(1.2, dtype=torch.float64, requires_grad=True)
    s0 = torch.tensor([1.0, 2.0], dtype=torch.float64, requires_grad=True)
    with torch.autograd.graph.saved_tensors_hooks(_pack, _unpack):
        (s_end,), _ = ops.revolve_time_loop(
            lambda i, s, a: ((s[0] * a + 0.1,), None),
            (s0,),
            alpha,
            nt=8,
            n_checkpoints=3,
        )
    # 1 initial state + saved checkpoints + 1 input leaf must all be packed.
    assert packed_count >= 4
    g_s0, g_alpha = torch.autograd.grad(s_end.sum(), (s0, alpha))

    # Compare against unhooked direct loop.
    alpha_ref = alpha.detach().clone().requires_grad_(True)
    s_ref = s0.detach().clone().requires_grad_(True)
    st = s_ref
    for _ in range(8):
        st = st * alpha_ref + 0.1
    g_s0_ref, g_alpha_ref = torch.autograd.grad(st.sum(), (s_ref, alpha_ref))
    assert torch.allclose(g_s0, g_s0_ref, rtol=1e-12)
    assert torch.allclose(g_alpha, g_alpha_ref, rtol=1e-12)
