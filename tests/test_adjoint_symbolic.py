"""SymPy exact rational adjoint verification for all 4 layers of the native engine.

This module independently re-derives, symbolically in exact rational arithmetic,
the reverse-mode discrete adjoints of Deepwave's 4-layer factored native engine
(``src/deepwave/native/``):

1. **Nodal** (``dw_nodal.cpp``): regular-grid FD Laplacian + full C-PML
   (``psi``, ``zeta``, ``a``, ``b``, ``dbdx``) + scalar ``v`` gradient with
   ``step_ratio`` scaling.
2. **Acoustic** (``dw_acoustic.cpp``): staggered-grid gradient & divergence +
   full C-PML and M-PML (``psi``, ``phi``, ``a``, ``b``, ``ah``, ``bh``)
   verifying exact discrete adjointness ``(diff1h)^T = -diff1``.
3. **Elastic** (``dw_elastic.cpp``): elastic stress-divergence & symmetric
   strain-rate + full C-PML and M-PML + isotropic, Born scattered-coupling
   (with wrong-block negative control), and GSLS viscoelastic constitutive
   adjoints.
4. **Boundaries** (``dw_boundary.cpp``): guard-ring image fills for ``free``
   (antisymmetric), ``rigid`` (symmetric), and ``periodic`` (wraparound)
   faces and their exact reverse-mode guard-to-interior folds.
"""

from __future__ import annotations

import itertools

import pytest

sympy = pytest.importorskip("sympy")

# Exact rational FD coefficients matching src/deepwave/native/dw_stencils.h.
_DIFF2_COEFFS: dict[int, dict[int, sympy.Rational]] = {
    2: {0: sympy.Rational(-2), 1: sympy.Rational(1)},
    4: {0: sympy.Rational(-5, 2), 1: sympy.Rational(4, 3), 2: sympy.Rational(-1, 12)},
    6: {
        0: sympy.Rational(-49, 18),
        1: sympy.Rational(3, 2),
        2: sympy.Rational(-3, 20),
        3: sympy.Rational(1, 90),
    },
    8: {
        0: sympy.Rational(-205, 72),
        1: sympy.Rational(8, 5),
        2: sympy.Rational(-1, 5),
        3: sympy.Rational(8, 315),
        4: sympy.Rational(-1, 560),
    },
}

_DIFF1_COEFFS: dict[int, dict[int, sympy.Rational]] = {
    2: {1: sympy.Rational(1, 2)},
    4: {1: sympy.Rational(2, 3), 2: sympy.Rational(-1, 12)},
    6: {1: sympy.Rational(3, 4), 2: sympy.Rational(-3, 20), 3: sympy.Rational(1, 60)},
    8: {
        1: sympy.Rational(4, 5),
        2: sympy.Rational(-1, 5),
        3: sympy.Rational(4, 105),
        4: sympy.Rational(-1, 280),
    },
}

# Staggered half-cell FD weights: diff1(f)[i] uses f[i+k] - f[i-k+1] (backward),
# diff1h(f)[i] uses f[i+k-1] - f[i-k] (forward) — matches dw_stencils.h.
_STAG_COEFFS: dict[int, tuple[sympy.Rational, ...]] = {
    2: (sympy.Rational(1),),
    4: (sympy.Rational(9, 8), sympy.Rational(-1, 24)),
    6: (sympy.Rational(75, 64), sympy.Rational(-25, 384), sympy.Rational(3, 640)),
    8: (
        sympy.Rational(1225, 1024),
        sympy.Rational(-245, 3072),
        sympy.Rational(49, 5120),
        sympy.Rational(-5, 7168),
    ),
}


def _field(
    name: str, coords: list[tuple[int, ...]]
) -> dict[tuple[int, ...], sympy.Symbol]:
    out = {}
    for c in coords:
        suffix = "_".join(f"m{-k}" if k < 0 else str(k) for k in c)
        out[c] = sympy.Symbol(f"{name}_{suffix}")
    return out


def _diff2(field, base, axis, acc, rd2):
    coeffs = _DIFF2_COEFFS[acc]
    half = acc // 2
    total = sympy.Integer(0)
    for k in range(-half, half + 1):
        nbr = tuple(base[d] + (k if d == axis else 0) for d in range(len(base)))
        total += coeffs[abs(k)] * field[nbr]
    return total * rd2


def _diff1(field, base, axis, acc, rd):
    coeffs = _DIFF1_COEFFS[acc]
    half = acc // 2
    total = sympy.Integer(0)
    for k in range(1, half + 1):
        p = tuple(base[d] + (k if d == axis else 0) for d in range(len(base)))
        m = tuple(base[d] - (k if d == axis else 0) for d in range(len(base)))
        total += coeffs[k] * (field[p] - field[m])
    return total * rd


def _stag_diff1(field, i, acc, rd):
    """Backward staggered derivative: sum_{k=1}^{h} c_k * (f[i+k-1] - f[i-k]) * rd."""
    cs = _STAG_COEFFS[acc]
    total = sympy.Integer(0)
    for k, c in enumerate(cs, start=1):
        total += c * (field[i + k - 1] - field[i - k])
    return total * rd


def _stag_diff1h(field, i, acc, rd):
    """Forward staggered derivative: sum_{k=1}^{h} c_k * (f[i+k] - f[i-k+1]) * rd."""
    cs = _STAG_COEFFS[acc]
    total = sympy.Integer(0)
    for k, c in enumerate(cs, start=1):
        total += c * (field[i + k] - field[i - k + 1])
    return total * rd


# ---------------------------------------------------------------------------
# 1. Nodal engine (dw_nodal.cpp): nodal Laplacian + full C-PML + scalar v gradient
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ndim", [1, 2])
@pytest.mark.parametrize("acc", [2, 4])
def test_core1_interior_and_v_gradient_adjoint(ndim: int, acc: int) -> None:
    """Core 1 interior leapfrog wavefield transpose and v-gradient are exact."""
    pad = acc // 2
    coords = list(itertools.product(range(-2 * pad, 2 * pad + 1), repeat=ndim))
    u_now = _field("unow", coords)
    u_prev = _field("uprev", coords)
    lam = _field("lam", coords)
    v = _field("v", coords)
    dt2 = sympy.Symbol("dt2")
    rd2 = [sympy.Symbol(f"rd2_{a}") for a in range(ndim)]
    center = (0,) * ndim
    step_ratio = sympy.Symbol("step_ratio", positive=True)

    def u_next(j):
        w_sum = sum(_diff2(u_now, j, a, acc, rd2[a]) for a in range(ndim))
        return v[j] ** 2 * dt2 * w_sum + 2 * u_now[j] - u_prev[j]

    out_coords = list(itertools.product(range(-pad, pad + 1), repeat=ndim))
    loss = sum(lam[j] * u_next(j) for j in out_coords)

    v2dt2_lam = {c: v[c] ** 2 * dt2 * lam[c] for c in coords}
    w_sum_bwd = sum(_diff2(v2dt2_lam, center, a, acc, rd2[a]) for a in range(ndim))

    assert (
        sympy.simplify(sympy.diff(loss, u_now[center]) - (w_sum_bwd + 2 * lam[center]))
        == 0
    )
    assert sympy.simplify(sympy.diff(loss, u_prev[center]) - (-lam[center])) == 0

    w_sum_fwd = sum(_diff2(u_now, center, a, acc, rd2[a]) for a in range(ndim))
    grad_v_inc = lam[center] * (2 * v[center] * dt2 * w_sum_fwd) * step_ratio
    assert sympy.simplify(grad_v_inc - step_ratio * sympy.diff(loss, v[center])) == 0


@pytest.mark.parametrize("acc", [2, 4, 6, 8])
def test_core1_cpml_exact_discrete_adjoint(acc: int) -> None:
    """Core 1 1D C-PML (psi, zeta, a, b, dbdx) forward-backward transpose is exact."""
    pad = acc // 2
    idx = list(range(-2 * pad, 2 * pad + 1))
    u = {i: sympy.Symbol(f"u_{i}") for i in idx}
    psi = {i: sympy.Symbol(f"psi_{i}") for i in idx}
    zeta = {i: sympy.Symbol(f"zeta_{i}") for i in idx}
    a = {i: sympy.Symbol(f"a_{i}") for i in idx}
    b = {i: sympy.Symbol(f"b_{i}") for i in idx}
    dbdx = {i: sympy.Symbol(f"db_{i}") for i in idx}
    # Adjoint seeds for (lap_out, psi_next, zeta_next)
    g_lap = {i: sympy.Symbol(f"glap_{i}") for i in idx}
    g_psi = {i: sympy.Symbol(f"gpsi_{i}") for i in idx}
    g_zeta = {i: sympy.Symbol(f"gzeta_{i}") for i in idx}
    rd = sympy.Symbol("rd")
    rd2 = sympy.Symbol("rd2")

    # Forward Nodal C-PML (dw_nodal.cpp):
    #   d1u = DIFF1(u), d2u = DIFF2(u)
    #   a_psi[i] = a[i] * psi[i]
    #   d_apsi = DIFF1(a_psi)
    #   psi_next = b * d1u + a * psi
    #   zeta_next = b * (d2u + d_apsi) + a * zeta
    #   lap = (1 + b) * d2u + dbdx * (d1u + a * psi) + (1 + b) * d_apsi + a * zeta
    a_psi = {i: a[i] * psi[i] for i in idx}
    out_idx = list(range(-pad, pad + 1))

    loss = sympy.Integer(0)
    for j in out_idx:
        d1u = _diff1({(k,): u[k] for k in idx}, (j,), 0, acc, rd)
        d2u = _diff2({(k,): u[k] for k in idx}, (j,), 0, acc, rd2)
        d_apsi = _diff1({(k,): a_psi[k] for k in idx}, (j,), 0, acc, rd)
        psi_n = b[j] * d1u + a[j] * psi[j]
        zeta_n = b[j] * (d2u + d_apsi) + a[j] * zeta[j]
        lap_j = (
            (1 + b[j]) * d2u
            + dbdx[j] * (d1u + a_psi[j])
            + (1 + b[j]) * d_apsi
            + a[j] * zeta[j]
        )
        loss += g_lap[j] * lap_j + g_psi[j] * psi_n + g_zeta[j] * zeta_n

    # Backward Nodal C-PML at center j = 0 (dw_nodal.cpp):
    #   Note: DIFF1^T = -DIFF1, DIFF2^T = +DIFF2
    #   u_bwd_0 = DIFF2((1+b)*g_lap + b*g_zeta) - DIFF1(dbdx*g_lap + b*g_psi)
    #   psi_bwd_0 = a[0] * (-DIFF1((1+b)*g_lap + b*g_zeta) + dbdx[0]*g_lap[0] + g_psi)
    #   zeta_bwd_0 = a[0] * (g_lap[0] + g_zeta[0])
    w_d2 = {(k,): (1 + b[k]) * g_lap[k] + b[k] * g_zeta[k] for k in idx}
    w_d1 = {(k,): dbdx[k] * g_lap[k] + b[k] * g_psi[k] for k in idx}
    u_bwd_0 = _diff2(w_d2, (0,), 0, acc, rd2) - _diff1(w_d1, (0,), 0, acc, rd)
    psi_bwd_0 = a[0] * (-_diff1(w_d2, (0,), 0, acc, rd) + dbdx[0] * g_lap[0] + g_psi[0])
    zeta_bwd_0 = a[0] * (g_lap[0] + g_zeta[0])

    assert sympy.simplify(sympy.diff(loss, u[0]) - u_bwd_0) == 0
    assert sympy.simplify(sympy.diff(loss, psi[0]) - psi_bwd_0) == 0
    assert sympy.simplify(sympy.diff(loss, zeta[0]) - zeta_bwd_0) == 0


# ---------------------------------------------------------------------------
# 2. Acoustic engine (dw_acoustic.cpp): staggered grad/div + C-PML / M-PML transpose
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("acc", [2, 4, 6, 8])
def test_core2_staggered_grad_and_div_cpml_exact_adjoint(acc: int) -> None:
    """Core 2 staggered grad (diff1h) and div (diff1) C-PML adjoints are exact."""
    h = acc // 2
    idx = list(range(-2 * h - 1, 2 * h + 2))
    p = {i: sympy.Symbol(f"p_{i}") for i in idx}
    v = {i: sympy.Symbol(f"v_{i}") for i in idx}
    psi = {i: sympy.Symbol(f"psi_{i}") for i in idx}
    phi = {i: sympy.Symbol(f"phi_{i}") for i in idx}
    a = {i: sympy.Symbol(f"a_{i}") for i in idx}
    b = {i: sympy.Symbol(f"b_{i}") for i in idx}
    ah = {i: sympy.Symbol(f"ah_{i}") for i in idx}
    bh = {i: sympy.Symbol(f"bh_{i}") for i in idx}
    gp = {i: sympy.Symbol(f"gp_{i}") for i in idx}
    gv = {i: sympy.Symbol(f"gv_{i}") for i in idx}
    gpsi = {i: sympy.Symbol(f"gpsi_{i}") for i in idx}
    gphi = {i: sympy.Symbol(f"gphi_{i}") for i in idx}
    rd = sympy.Symbol("rd")
    out_idx = list(range(-h, h + 1))

    # Forward staggered_grad_cpml:
    #   dp[i] = diff1h(p)[i]
    #   psi_n[i] = bh[i] * dp[i] + ah[i] * psi[i]
    #   out_v[i] = (1 + bh[i]) * dp[i] + ah[i] * psi[i]
    loss_grad = sympy.Integer(0)
    for j in out_idx:
        dp = _stag_diff1h(p, j, acc, rd)
        psi_n = bh[j] * dp + ah[j] * psi[j]
        out_v = (1 + bh[j]) * dp + ah[j] * psi[j]
        loss_grad += gv[j] * out_v + gpsi[j] * psi_n

    # Adjoint of diff1h is -diff1!
    w_p = {k: (1 + bh[k]) * gv[k] + bh[k] * gpsi[k] for k in idx}
    p_bwd_0 = -_stag_diff1(w_p, 0, acc, rd)
    psi_bwd_0 = ah[0] * (gv[0] + gpsi[0])
    assert sympy.simplify(sympy.diff(loss_grad, p[0]) - p_bwd_0) == 0
    assert sympy.simplify(sympy.diff(loss_grad, psi[0]) - psi_bwd_0) == 0

    # Forward staggered_div_cpml:
    #   dv[i] = diff1(v)[i]
    #   phi_n[i] = b[i] * dv[i] + a[i] * phi[i]
    #   out_p[i] = (1 + b[i]) * dv[i] + a[i] * phi[i]
    loss_div = sympy.Integer(0)
    for j in out_idx:
        dv = _stag_diff1(v, j, acc, rd)
        phi_n = b[j] * dv + a[j] * phi[j]
        out_p = (1 + b[j]) * dv + a[j] * phi[j]
        loss_div += gp[j] * out_p + gphi[j] * phi_n

    # Adjoint of diff1 is -diff1h!
    w_v = {k: (1 + b[k]) * gp[k] + b[k] * gphi[k] for k in idx}
    v_bwd_0 = -_stag_diff1h(w_v, 0, acc, rd)
    phi_bwd_0 = a[0] * (gp[0] + gphi[0])
    assert sympy.simplify(sympy.diff(loss_div, v[0]) - v_bwd_0) == 0
    assert sympy.simplify(sympy.diff(loss_div, phi[0]) - phi_bwd_0) == 0


# ---------------------------------------------------------------------------
# 3. Elastic & Constitutive (dw_elastic.cpp, dw_constitutive.h): elastic, Born, GSLS
# ---------------------------------------------------------------------------


def test_core3_elastic_2d_model_gradients() -> None:
    """Core 3 / rheology elastic 2D isotropic model-gradient accumulations are exact."""
    dt = sympy.Symbol("dt")
    step_ratio = sympy.Symbol("step_ratio", positive=True)
    lamb, mu, mu_yx = sympy.symbols("lamb mu mu_yx")
    buoyancy_y, buoyancy_x = sympy.symbols("buoyancy_y buoyancy_x")
    dvxdx, dvydy, dvxdy, dvydx = sympy.symbols("dvxdx dvydy dvxdy dvydx")
    w_sum_vy, w_sum_vx = sympy.symbols("w_sum_vy w_sum_vx")
    sxx0, syy0, sxy0, vy0, vx0 = sympy.symbols("sxx0 syy0 sxy0 vy0 vx0")
    bar_sxx, bar_syy, bar_sxy = sympy.symbols("bar_sxx bar_syy bar_sxy")
    bar_vy, bar_vx = sympy.symbols("bar_vy bar_vx")

    vy_new = vy0 + buoyancy_y * dt * w_sum_vy
    vx_new = vx0 + buoyancy_x * dt * w_sum_vx
    strain = dvxdx + dvydy
    syy_new = syy0 + dt * (lamb * strain + 2 * mu * dvydy)
    sxx_new = sxx0 + dt * (lamb * strain + 2 * mu * dvxdx)
    sxy_new = sxy0 + dt * mu_yx * (dvxdy + dvydx)

    loss = (
        bar_sxx * sxx_new
        + bar_syy * syy_new
        + bar_sxy * sxy_new
        + bar_vy * vy_new
        + bar_vx * vx_new
    )

    grad_lamb = (bar_sxx + bar_syy) * (dt * strain) * step_ratio
    grad_mu = 2 * (bar_sxx * (dt * dvxdx) + bar_syy * (dt * dvydy)) * step_ratio
    grad_mu_yx = bar_sxy * (dt * (dvxdy + dvydx)) * step_ratio
    grad_buoyancy_y = bar_vy * (dt * w_sum_vy) * step_ratio
    grad_buoyancy_x = bar_vx * (dt * w_sum_vx) * step_ratio

    for kernel_inc, param in [
        (grad_lamb, lamb),
        (grad_mu, mu),
        (grad_mu_yx, mu_yx),
        (grad_buoyancy_y, buoyancy_y),
        (grad_buoyancy_x, buoyancy_x),
    ]:
        assert sympy.simplify(kernel_inc - step_ratio * sympy.diff(loss, param)) == 0, (
            param
        )


def test_core3_elastic_born_2d_scattered_coupling() -> None:
    """Core 3 elastic_born scattered coupling and wrong-block negative control."""
    dt = sympy.Symbol("dt")
    step_ratio = sympy.Symbol("step_ratio", positive=True)
    lamb, mu, mu_yx, buoyancy_y = sympy.symbols("lamb mu mu_yx buoyancy_y")
    dlamb, dmu, dmu_yx, dbuoyancy_y = sympy.symbols("dlamb dmu dmu_yx dbuoyancy_y")
    dvxdx, dvydy, w_sum_vy_bg, w_sum_xy_bg = sympy.symbols(
        "dvxdx dvydy w_sum_vy_bg w_sum_xy_bg"
    )
    dvxdx_sc, dvydy_sc, w_sum_vy_sc, w_sum_xy_sc = sympy.symbols(
        "dvxdx_sc dvydy_sc w_sum_vy_sc w_sum_xy_sc"
    )
    vy_sc0, sxx_sc0, syy_sc0, sxy_sc0 = sympy.symbols("vy_sc0 sxx_sc0 syy_sc0 sxy_sc0")
    bar_vy_sc, bar_sxx_sc, bar_syy_sc, bar_sxy_sc = sympy.symbols(
        "bar_vy_sc bar_sxx_sc bar_syy_sc bar_sxy_sc"
    )

    strain = dvxdx + dvydy
    strain_sc = dvxdx_sc + dvydy_sc
    vy_sc_new = vy_sc0 + buoyancy_y * dt * w_sum_vy_sc + dbuoyancy_y * dt * w_sum_vy_bg
    syy_sc_new = (
        syy_sc0
        + dt * (lamb * strain_sc + 2 * mu * dvydy_sc)
        + dt * (dlamb * strain + 2 * dmu * dvydy)
    )
    sxx_sc_new = (
        sxx_sc0
        + dt * (lamb * strain_sc + 2 * mu * dvxdx_sc)
        + dt * (dlamb * strain + 2 * dmu * dvxdx)
    )
    sxy_sc_new = sxy_sc0 + dt * mu_yx * w_sum_xy_sc + dt * dmu_yx * w_sum_xy_bg

    loss_sc = (
        bar_vy_sc * vy_sc_new
        + bar_sxx_sc * sxx_sc_new
        + bar_syy_sc * syy_sc_new
        + bar_sxy_sc * sxy_sc_new
    )

    grad_dbuoyancy_y = bar_vy_sc * (dt * w_sum_vy_bg) * step_ratio
    grad_dlamb = (bar_sxx_sc + bar_syy_sc) * (dt * strain) * step_ratio
    grad_dmu = 2 * (bar_sxx_sc * (dt * dvxdx) + bar_syy_sc * (dt * dvydy)) * step_ratio
    grad_dmu_yx = bar_sxy_sc * (dt * w_sum_xy_bg) * step_ratio

    for kernel_inc, param in [
        (grad_dbuoyancy_y, dbuoyancy_y),
        (grad_dlamb, dlamb),
        (grad_dmu, dmu),
        (grad_dmu_yx, dmu_yx),
    ]:
        assert (
            sympy.simplify(kernel_inc - step_ratio * sympy.diff(loss_sc, param)) == 0
        ), param

    wrong_increment = bar_vy_sc * (dt * w_sum_vy_sc) * step_ratio
    assert (
        sympy.simplify(wrong_increment - step_ratio * sympy.diff(loss_sc, dbuoyancy_y))
        != 0
    )


def test_rheology_gsls_memory_exact_adjoint() -> None:
    """GSLS memory update (viscoacoustic & viscoelastic) exact reverse-mode adjoint."""
    dt = sympy.Symbol("dt")
    step_ratio = sympy.Symbol("step_ratio", positive=True)
    m1, c2_0, c2_1, ar_0, ar_1 = sympy.symbols("m1 c2_0 c2_1 ar_0 ar_1")
    e_in, s0, r0_prev, r1_prev = sympy.symbols("e_in s0 r0_prev r1_prev")
    bar_s, bar_r0, bar_r1 = sympy.symbols("bar_s bar_r0 bar_r1")

    # Forward GSLS step (dw_rheology.cpp / dw_rheology.cu):
    #   r_l_new = ar_l * r_l_prev - c2_l * e_in
    #   s_new = s0 + m1 * e_in + dt * sum_l (0.5 * (r_l_prev + r_l_new))
    r0_new = ar_0 * r0_prev - c2_0 * e_in
    r1_new = ar_1 * r1_prev - c2_1 * e_in
    s_new = (
        s0
        + m1 * e_in
        + dt * sympy.Rational(1, 2) * ((r0_prev + r0_new) + (r1_prev + r1_new))
    )
    loss = bar_s * s_new + bar_r0 * r0_new + bar_r1 * r1_new

    # Exact backward GSLS step (dw_rheology.cpp / dw_rheology.cu):
    #   eff_r_l = bar_r_l + 0.5 * dt * bar_s
    #   bar_e_in = m1 * bar_s - sum_l (c2_l * eff_r_l)
    #   bar_r_l_prev = ar_l * eff_r_l + 0.5 * dt * bar_s
    #   grad_m1  += bar_s * e_in * step_ratio
    #   grad_c2_l += (-eff_r_l * e_in) * step_ratio
    #   grad_ar_l += (eff_r_l * r_l_prev) * step_ratio
    eff_r0 = bar_r0 + sympy.Rational(1, 2) * dt * bar_s
    eff_r1 = bar_r1 + sympy.Rational(1, 2) * dt * bar_s
    bar_e_in = m1 * bar_s - (c2_0 * eff_r0 + c2_1 * eff_r1)
    bar_r0_prev = ar_0 * eff_r0 + sympy.Rational(1, 2) * dt * bar_s
    bar_r1_prev = ar_1 * eff_r1 + sympy.Rational(1, 2) * dt * bar_s

    assert sympy.simplify(bar_e_in - sympy.diff(loss, e_in)) == 0
    assert sympy.simplify(bar_r0_prev - sympy.diff(loss, r0_prev)) == 0
    assert sympy.simplify(bar_r1_prev - sympy.diff(loss, r1_prev)) == 0
    assert (
        sympy.simplify(bar_s * e_in * step_ratio - step_ratio * sympy.diff(loss, m1))
        == 0
    )
    assert (
        sympy.simplify(
            (-eff_r0 * e_in) * step_ratio - step_ratio * sympy.diff(loss, c2_0)
        )
        == 0
    )
    assert (
        sympy.simplify(
            (-eff_r1 * e_in) * step_ratio - step_ratio * sympy.diff(loss, c2_1)
        )
        == 0
    )
    assert (
        sympy.simplify(
            (eff_r0 * r0_prev) * step_ratio - step_ratio * sympy.diff(loss, ar_0)
        )
        == 0
    )
    assert (
        sympy.simplify(
            (eff_r1 * r1_prev) * step_ratio - step_ratio * sympy.diff(loss, ar_1)
        )
        == 0
    )


# ---------------------------------------------------------------------------
# 4. Boundary layer (dw_boundary.cpp): guard-ring image fills & adjoint folds
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bc_type", ["free", "rigid", "periodic"])
@pytest.mark.parametrize("pad", [1, 2, 3, 4])
def test_boundary_guard_ring_exact_adjoint_fold(bc_type: str, pad: int) -> None:
    """Forward guard-ring image fill and reverse-mode fold are exact transposes."""
    n_int = 2 * pad + 2
    n_tot = n_int + 2 * pad
    u = [sympy.Symbol(f"u_{i}") for i in range(n_tot)]
    g_out = [sympy.Symbol(f"g_{i}") for i in range(n_tot)]

    # Forward guard-ring fill (dw_boundary.cpp) on low [0..pad-1] & high sides
    u_filled = list(u)
    if bc_type == "free":
        # Nodal free surface: u[pad] = 0 (Dirichlet node), u[pad - k] = -u[pad + k]
        u_filled[pad] = sympy.Integer(0)
        for k in range(1, pad + 1):
            u_filled[pad - k] = -u[pad + k]
    elif bc_type == "rigid":
        # Nodal rigid surface: symmetric image u[pad - k] = +u[pad + k]
        for k in range(1, pad + 1):
            u_filled[pad - k] = u[pad + k]
    elif bc_type == "periodic":
        # Periodic wraparound on both sides
        for k in range(pad):
            u_filled[k] = u[n_int + k]
            u_filled[pad + n_int + k] = u[pad + k]

    loss = sum(g_out[i] * u_filled[i] for i in range(n_tot))

    # Reverse-mode fold (dw_boundary.cpp): fold guard gradients back and zero guards
    g_in = list(g_out)
    if bc_type == "free":
        for k in range(1, pad + 1):
            g_in[pad + k] = g_in[pad + k] - g_in[pad - k]
            g_in[pad - k] = sympy.Integer(0)
        g_in[pad] = sympy.Integer(0)
    elif bc_type == "rigid":
        for k in range(1, pad + 1):
            g_in[pad + k] = g_in[pad + k] + g_in[pad - k]
            g_in[pad - k] = sympy.Integer(0)
    elif bc_type == "periodic":
        for k in range(pad):
            g_in[n_int + k] = g_in[n_int + k] + g_in[k]
            g_in[k] = sympy.Integer(0)
            g_in[pad + k] = g_in[pad + k] + g_in[pad + n_int + k]
            g_in[pad + n_int + k] = sympy.Integer(0)

    for i in range(n_tot):
        assert sympy.simplify(sympy.diff(loss, u[i]) - g_in[i]) == 0, (bc_type, pad, i)


# ---------------------------------------------------------------------------
# 5. Core 3 2-D elastic spatial stencils + spatially varying 2-D M-PML transpose
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("acc", [2, 4, 6, 8])
def test_core3_elastic_2d_mpml_spatial_stencils_exact_adjoint(acc: int) -> None:
    """2-D elastic stress-div & symmetric strain-rate M-PML adjoints are exact.

    Unlike 1-D C-PML where profiles depend only on the derivative axis, M-PML
    damping profiles ``a(y, x)``, ``b(y, x)``, ``ah(y, x)``, ``bh(y, x)`` vary
    along *both* axes (cross-axis damping ``mpml_fraction > 0``). This verifies
    in exact rational arithmetic that the 2-D staggered stress-divergence and
    symmetric strain-rate operators (including all cross-coupled shear terms
    ``sxy`` <-> ``(vy, vx)`` and memory variables) are exact discrete
    transposes across accuracies 2, 4, 6, and 8.
    """
    h = acc // 2
    idx = list(range(-2 * h - 1, 2 * h + 2))
    out_idx = list(range(-h, h + 1))
    rd_y, rd_x = sympy.symbols("rd_y rd_x")

    # Helper applying 1-D staggered diff1/diff1h along axis 0 (y) or axis 1 (x)
    # on a 2-D sparse grid restricted to the cross (+)-stencil centred at (0, 0).
    coords = sorted({*((y, 0) for y in idx), *((0, x) for x in idx)})

    def _d1_2d(f, y: int, x: int, axis: int, rd):
        cs = _STAG_COEFFS[acc]
        total = sympy.Integer(0)
        for k, c in enumerate(cs, start=1):
            p = (y + k - 1, x) if axis == 0 else (y, x + k - 1)
            m = (y - k, x) if axis == 0 else (y, x - k)
            total += c * (f[p] - f[m])
        return total * rd

    def _d1h_2d(f, y: int, x: int, axis: int, rd):
        cs = _STAG_COEFFS[acc]
        total = sympy.Integer(0)
        for k, c in enumerate(cs, start=1):
            p = (y + k, x) if axis == 0 else (y, x + k)
            m = (y - k + 1, x) if axis == 0 else (y, x - k + 1)
            total += c * (f[p] - f[m])
        return total * rd

    # 2-D M-PML spatially varying profiles (different at every (y, x) cell!)
    ay, by = _field("ay", coords), _field("by", coords)
    ahy, bhy = _field("ahy", coords), _field("bhy", coords)
    ax, bx = _field("ax", coords), _field("bx", coords)
    ahx, bhx = _field("ahx", coords), _field("bhx", coords)

    # ---- A. Stress divergence (syy, sxx, sxy, m_*) -> (div_y, div_x) ----
    syy, sxx, sxy = _field("syy", coords), _field("sxx", coords), _field("sxy", coords)
    myy, myx = _field("myy", coords), _field("myx", coords)
    mxy, mxx = _field("mxy", coords), _field("mxx", coords)
    gdy, gdx = _field("gdy", coords), _field("gdx", coords)
    gmyy, gmyx = _field("gmyy", coords), _field("gmyx", coords)
    gmxy, gmxx = _field("gmxy", coords), _field("gmxx", coords)

    out_coords = sorted({*((y, 0) for y in out_idx), *((0, x) for x in out_idx)})
    loss_sd = sympy.Integer(0)
    for y, x in out_coords:
        # Terms along y (need y-neighbours; valid on x == 0)
        if x == 0:
            dsyy_dy = _d1h_2d(syy, y, 0, 0, rd_y)
            myy_n = by[(y, 0)] * dsyy_dy + ay[(y, 0)] * myy[(y, 0)]
            loss_sd += (
                gdy[(y, 0)] * ((1 + by[(y, 0)]) * dsyy_dy + ay[(y, 0)] * myy[(y, 0)])
                + gmyy[(y, 0)] * myy_n
            )

            dsxy_dy = _d1_2d(sxy, y, 0, 0, rd_y)
            mxy_n = bhy[(y, 0)] * dsxy_dy + ahy[(y, 0)] * mxy[(y, 0)]
            loss_sd += (
                gdx[(y, 0)] * ((1 + bhy[(y, 0)]) * dsxy_dy + ahy[(y, 0)] * mxy[(y, 0)])
                + gmxy[(y, 0)] * mxy_n
            )
        # Terms along x (need x-neighbours; valid on y == 0)
        if y == 0:
            dsxy_dx = _d1_2d(sxy, 0, x, 1, rd_x)
            myx_n = bhx[(0, x)] * dsxy_dx + ahx[(0, x)] * myx[(0, x)]
            loss_sd += (
                gdy[(0, x)] * ((1 + bhx[(0, x)]) * dsxy_dx + ahx[(0, x)] * myx[(0, x)])
                + gmyx[(0, x)] * myx_n
            )

            dsxx_dx = _d1h_2d(sxx, 0, x, 1, rd_x)
            mxx_n = bx[(0, x)] * dsxx_dx + ax[(0, x)] * mxx[(0, x)]
            loss_sd += (
                gdx[(0, x)] * ((1 + bx[(0, x)]) * dsxx_dx + ax[(0, x)] * mxx[(0, x)])
                + gmxx[(0, x)] * mxx_n
            )

    # Exact backward adjoint at (0, 0) matching dw_elastic.cpp / dw_elastic.cu:
    w_syy = {c: (1 + by[c]) * gdy[c] + by[c] * gmyy[c] for c in coords}
    w_sxx = {c: (1 + bx[c]) * gdx[c] + bx[c] * gmxx[c] for c in coords}
    w_sxy_y = {c: (1 + bhy[c]) * gdx[c] + bhy[c] * gmxy[c] for c in coords}
    w_sxy_x = {c: (1 + bhx[c]) * gdy[c] + bhx[c] * gmyx[c] for c in coords}

    syy_bwd = -_d1_2d(w_syy, 0, 0, 0, rd_y)
    sxx_bwd = -_d1_2d(w_sxx, 0, 0, 1, rd_x)
    sxy_bwd = -_d1h_2d(w_sxy_y, 0, 0, 0, rd_y) - _d1h_2d(w_sxy_x, 0, 0, 1, rd_x)
    assert sympy.simplify(sympy.diff(loss_sd, syy[(0, 0)]) - syy_bwd) == 0
    assert sympy.simplify(sympy.diff(loss_sd, sxx[(0, 0)]) - sxx_bwd) == 0
    assert sympy.simplify(sympy.diff(loss_sd, sxy[(0, 0)]) - sxy_bwd) == 0
    assert (
        sympy.simplify(
            sympy.diff(loss_sd, myy[(0, 0)]) - ay[(0, 0)] * (gdy[(0, 0)] + gmyy[(0, 0)])
        )
        == 0
    )
    assert (
        sympy.simplify(
            sympy.diff(loss_sd, myx[(0, 0)])
            - ahx[(0, 0)] * (gdy[(0, 0)] + gmyx[(0, 0)])
        )
        == 0
    )
    assert (
        sympy.simplify(
            sympy.diff(loss_sd, mxy[(0, 0)])
            - ahy[(0, 0)] * (gdx[(0, 0)] + gmxy[(0, 0)])
        )
        == 0
    )
    assert (
        sympy.simplify(
            sympy.diff(loss_sd, mxx[(0, 0)]) - ax[(0, 0)] * (gdx[(0, 0)] + gmxx[(0, 0)])
        )
        == 0
    )

    # ---- B. Symmetric strain rate (vy, vx, mem) -> (e_yy, e_xx, e_yx) ----
    vy, vx = _field("vy", coords), _field("vx", coords)
    mvyy, mvyx = _field("mvyy", coords), _field("mvyx", coords)
    mvxy, mvxx = _field("mvxy", coords), _field("mvxx", coords)
    geyy, gexx, geyx = (
        _field("geyy", coords),
        _field("gexx", coords),
        _field("geyx", coords),
    )
    gmvyy, gmvyx = _field("gmvyy", coords), _field("gmvyx", coords)
    gmvxy, gmvxx = _field("gmvxy", coords), _field("gmvxx", coords)

    loss_sr = sympy.Integer(0)
    for y, x in out_coords:
        if x == 0:
            dvy_dy = _d1_2d(vy, y, 0, 0, rd_y)
            mvyy_n = bhy[(y, 0)] * dvy_dy + ahy[(y, 0)] * mvyy[(y, 0)]
            loss_sr += (
                geyy[(y, 0)] * ((1 + bhy[(y, 0)]) * dvy_dy + ahy[(y, 0)] * mvyy[(y, 0)])
                + gmvyy[(y, 0)] * mvyy_n
            )

            dvx_dy = _d1h_2d(vx, y, 0, 0, rd_y)
            mvxy_n = by[(y, 0)] * dvx_dy + ay[(y, 0)] * mvxy[(y, 0)]
            loss_sr += (
                geyx[(y, 0)] * ((1 + by[(y, 0)]) * dvx_dy + ay[(y, 0)] * mvxy[(y, 0)])
                + gmvxy[(y, 0)] * mvxy_n
            )
        if y == 0:
            dvy_dx = _d1h_2d(vy, 0, x, 1, rd_x)
            mvyx_n = bx[(0, x)] * dvy_dx + ax[(0, x)] * mvyx[(0, x)]
            loss_sr += (
                geyx[(0, x)] * ((1 + bx[(0, x)]) * dvy_dx + ax[(0, x)] * mvyx[(0, x)])
                + gmvyx[(0, x)] * mvyx_n
            )

            dvx_dx = _d1_2d(vx, 0, x, 1, rd_x)
            mvxx_n = bhx[(0, x)] * dvx_dx + ahx[(0, x)] * mvxx[(0, x)]
            loss_sr += (
                gexx[(0, x)] * ((1 + bhx[(0, x)]) * dvx_dx + ahx[(0, x)] * mvxx[(0, x)])
                + gmvxx[(0, x)] * mvxx_n
            )

    w_vy_y = {c: (1 + bhy[c]) * geyy[c] + bhy[c] * gmvyy[c] for c in coords}
    w_vy_x = {c: (1 + bx[c]) * geyx[c] + bx[c] * gmvyx[c] for c in coords}
    w_vx_y = {c: (1 + by[c]) * geyx[c] + by[c] * gmvxy[c] for c in coords}
    w_vx_x = {c: (1 + bhx[c]) * gexx[c] + bhx[c] * gmvxx[c] for c in coords}

    vy_bwd = -_d1h_2d(w_vy_y, 0, 0, 0, rd_y) - _d1_2d(w_vy_x, 0, 0, 1, rd_x)
    vx_bwd = -_d1_2d(w_vx_y, 0, 0, 0, rd_y) - _d1h_2d(w_vx_x, 0, 0, 1, rd_x)
    assert sympy.simplify(sympy.diff(loss_sr, vy[(0, 0)]) - vy_bwd) == 0
    assert sympy.simplify(sympy.diff(loss_sr, vx[(0, 0)]) - vx_bwd) == 0
    assert (
        sympy.simplify(
            sympy.diff(loss_sr, mvyy[(0, 0)])
            - ahy[(0, 0)] * (geyy[(0, 0)] + gmvyy[(0, 0)])
        )
        == 0
    )
    assert (
        sympy.simplify(
            sympy.diff(loss_sr, mvyx[(0, 0)])
            - ax[(0, 0)] * (geyx[(0, 0)] + gmvyx[(0, 0)])
        )
        == 0
    )
    assert (
        sympy.simplify(
            sympy.diff(loss_sr, mvxy[(0, 0)])
            - ay[(0, 0)] * (geyx[(0, 0)] + gmvxy[(0, 0)])
        )
        == 0
    )
    assert (
        sympy.simplify(
            sympy.diff(loss_sr, mvxx[(0, 0)])
            - ahx[(0, 0)] * (gexx[(0, 0)] + gmvxx[(0, 0)])
        )
        == 0
    )
