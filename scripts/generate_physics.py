#!/usr/bin/env python3
"""Generate and symbolically verify Deepwave's pointwise constitutive physics headers.

Each wave equation's pointwise constitutive operator (Hooke, VTI, Born,
parameter-averaged PM, GSLS viscoelastic/viscoacoustic, buoyancy) is specified
once in SymPy.  This script:

1. Symbolically derives the exact discrete adjoint pullback (w.r.t. kinematic
   strain/divergence/flux rates) and exact parameter gradients (w.r.t. every
   constitutive material coefficient) via SymPy differentiation.
2. Proves the exact bilinear adjoint identity
       <y_bar, F(m, x)> == <F_x^T(m, y_bar), x>
   and parameter-gradient identity
       <y_bar, dF(m, x)[dm]> == <g_m(y_bar, x), dm>
   symbolically over Q (exact rational arithmetic, zero floating-point tolerance).
3. Emits clean, dependency-free, pure C++17/CUDA ``DW_HOST_DEVICE`` headers into
   ``src/deepwave/native/physics_gen/`` so wheels and sdists need zero SymPy at
   build time.

Usage:
    python scripts/generate_physics.py          # regenerate headers
    python scripts/generate_physics.py --check  # verify headers are up to date
"""

from __future__ import annotations

import argparse
import pathlib
import sys
from typing import NamedTuple

import sympy as sp

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "src" / "deepwave" / "native" / "physics_gen"


class ConstitutiveLaw(NamedTuple):
    """One bilinear constitutive law y_inc = F(params, inputs)."""

    name: str
    header: str
    params: tuple[sp.Symbol, ...]
    inputs: tuple[sp.Symbol, ...]
    outputs: tuple[sp.Symbol, ...]
    forward_exprs: tuple[sp.Expr, ...]
    scalars: tuple[sp.Symbol, ...] = ()
    emit_grad: bool = True


def _c_expr(expr: sp.Expr) -> str:
    """Emit a template-type-safe C++17/CUDA expression using ``T(...)`` literals."""
    expr = sp.factor(sp.nsimplify(sp.simplify(expr), rational=True))

    def _emit(e: sp.Basic) -> str:
        if isinstance(e, sp.Symbol):
            return e.name
        if isinstance(e, sp.Integer):
            iv = int(e)
            if iv == 0:
                return "T(0)"
            if iv == 1:
                return "T(1)"
            if iv == -1:
                return "T(-1)"
            return f"T({iv})"
        if isinstance(e, sp.Rational):
            return f"(T({e.p}) / T({e.q}))"
        if isinstance(e, sp.Add):
            parts: list[str] = []
            for idx, arg in enumerate(e.args):
                s = _emit(arg)
                if idx == 0:
                    parts.append(s)
                elif s.startswith("-"):
                    parts.append(f" - {s[1:]}")
                else:
                    parts.append(f" + {s}")
            return "(" + "".join(parts) + ")"
        if isinstance(e, sp.Mul):
            args = list(e.args)
            neg = False
            if isinstance(args[0], sp.Integer) and int(args[0]) == -1:
                neg = True
                args = args[1:]
            elif isinstance(args[0], sp.Rational) and args[0] < 0:
                neg = True
                args[0] = -args[0]
            if len(args) == 1:
                inner = _emit(args[0])
            else:
                inner = "(" + " * ".join(_emit(a) for a in args) + ")"
            return f"-{inner}" if neg else inner
        if isinstance(e, sp.Pow):
            base, exp = e.args
            if exp == 2:
                b = _emit(base)
                return f"({b} * {b})"
            raise ValueError(f"Unsupported power in bilinear law: {e}")
        raise ValueError(f"Unsupported SymPy node: {type(e).__name__}: {e}")

    return _emit(expr)


def _derive_and_verify(
    law: ConstitutiveLaw,
) -> tuple[list[sp.Expr], list[sp.Expr]]:
    """Symbolically derive & prove exact rational adjoint and parameter gradients."""
    y_bars = [sp.Symbol(f"bar_{o.name}") for o in law.outputs]
    dx = [sp.Symbol(f"d_{x.name}") for x in law.inputs]
    dm = [sp.Symbol(f"d_{p.name}") for p in law.params]

    # Lagrangian L = <y_bar, F(params, inputs)>
    lagrangian = sum(yb * fe for yb, fe in zip(y_bars, law.forward_exprs, strict=True))

    adj_inputs = [sp.expand(sp.diff(lagrangian, x)) for x in law.inputs]
    grad_params = [sp.expand(sp.diff(lagrangian, p)) for p in law.params]

    # Proof 1: Exact directional derivative w.r.t. inputs matches <adj_inputs, dx>
    fwd_dx = sum(
        yb * sum(sp.diff(fe, x) * dxi for x, dxi in zip(law.inputs, dx, strict=True))
        for yb, fe in zip(y_bars, law.forward_exprs, strict=True)
    )
    adj_dx = sum(ax * dxi for ax, dxi in zip(adj_inputs, dx, strict=True))
    if sp.expand(fwd_dx - adj_dx) != 0:
        raise AssertionError(
            f"Symbolic input-adjoint check failed for {law.name}: "
            f"{sp.expand(fwd_dx - adj_dx)}"
        )

    # Proof 2: Exact directional derivative w.r.t. params matches <grad_params, dm>
    fwd_dm = sum(
        yb * sum(sp.diff(fe, p) * dmi for p, dmi in zip(law.params, dm, strict=True))
        for yb, fe in zip(y_bars, law.forward_exprs, strict=True)
    )
    adj_dm = sum(gp * dmi for gp, dmi in zip(grad_params, dm, strict=True))
    if sp.expand(fwd_dm - adj_dm) != 0:
        raise AssertionError(
            f"Symbolic param-gradient check failed for {law.name}: "
            f"{sp.expand(fwd_dm - adj_dm)}"
        )

    return adj_inputs, grad_params


def _verify_and_derive_gsls() -> dict[int, dict[str, sp.Expr]]:
    """Prove exact rational adjoint of 1st-order GSLS relaxation and return exprs.

    Forward mechanism step (Crank-Nicolson stress coupling):
        r_new = ar * r_old - c2 * e
        s_inc = sign * (dt * m1 * e + (dt/2) * (r_old + r_new))
    For viscoacoustic, sign = -1; for viscoelastic, sign = +1.
    """
    dt, half_dt, m1, c2, ar, e, r_old = sp.symbols("dt half_dt m1 c2 ar e r_old")
    s_bar, r_bar_next = sp.symbols("s_bar r_bar_next")
    h_sym, w_sym = sp.symbols("h w")
    de, dr_old, dm1, dc2, dar = sp.symbols("de dr_old dm1 dc2 dar")
    half = sp.Rational(1, 2)

    derived: dict[int, dict[str, sp.Expr]] = {}
    for sign in (+1, -1):
        r_new = ar * r_old - c2 * e
        s_inc = sign * (dt * m1 * e + half * dt * (r_old + r_new))
        lagrangian = s_bar * s_inc + r_bar_next * r_new

        h_expr = sign * half_dt * s_bar
        w_expr = r_bar_next + h_sym
        c2_w_expr = c2 * w_sym
        r_bar_prev_expr = ar * w_sym + h_sym

        # Substitute tiled temporaries back into the exact rational proof.
        h_val = h_expr.subs(half_dt, half * dt)
        w_val = w_expr.subs(h_sym, h_val)
        e_bar = sign * dt * m1 * s_bar - c2_w_expr.subs(w_sym, w_val)
        r_bar_prev = r_bar_prev_expr.subs({w_sym: w_val, h_sym: h_val})
        g_m1 = sign * dt * s_bar * e
        g_c2 = -e * w_val
        g_ar = r_old * w_val

        lhs = (
            sp.diff(lagrangian, e) * de
            + sp.diff(lagrangian, r_old) * dr_old
            + sp.diff(lagrangian, m1) * dm1
            + sp.diff(lagrangian, c2) * dc2
            + sp.diff(lagrangian, ar) * dar
        )
        rhs = e_bar * de + r_bar_prev * dr_old + g_m1 * dm1 + g_c2 * dc2 + g_ar * dar
        if sp.expand(lhs - rhs) != 0:
            raise AssertionError(f"GSLS adjoint proof failed for sign={sign}")

        derived[sign] = {
            "r_new": r_new,
            "h": h_expr,
            "w": w_expr,
            "c2_w": c2_w_expr,
            "r_bar_prev": r_bar_prev_expr,
        }
    return derived


def _build_laws() -> list[ConstitutiveLaw]:
    dt = sp.Symbol("dt")
    s_dt = sp.Symbol("s_dt")

    # --- Acoustic family ---
    bulk, d_bulk, c11, c13, c33 = sp.symbols("K dK c11 c13 c33")
    b, db = sp.symbols("b db")
    div, div_bg, ez, eh, dp, dp_bg = sp.symbols("div div_bg ez eh dp dp_bg")
    p_inc, sv_inc, sh_inc, v_inc = sp.symbols("p_inc sv_inc sh_inc v_inc")

    # --- Elastic family ---
    lam, mu, dlam, dmu = sp.symbols("lam mu dlam dmu")
    c12 = sp.Symbol("c12")
    ex, ey = sp.symbols("ex ey")
    ex_bg, ey_bg, ez_bg = sp.symbols("ex_bg ey_bg ez_bg")
    es, es_bg, w, w_bg = sp.symbols("es es_bg w w_bg")
    szz_inc, syy_inc, sxx_inc, ssh_inc = sp.symbols("szz_inc syy_inc sxx_inc ssh_inc")

    return [
        # Acoustic family
        ConstitutiveLaw(
            name="acoustic_iso",
            header="dw_constitutive_acoustic.h",
            params=(bulk,),
            inputs=(div,),
            outputs=(p_inc,),
            forward_exprs=(-dt * bulk * div,),
            scalars=(dt,),
        ),
        ConstitutiveLaw(
            name="acoustic_born_sc",
            header="dw_constitutive_acoustic.h",
            params=(bulk, d_bulk),
            inputs=(div, div_bg),
            outputs=(p_inc,),
            forward_exprs=(-dt * (bulk * div + d_bulk * div_bg),),
            scalars=(dt,),
            emit_grad=False,
        ),
        ConstitutiveLaw(
            name="acoustic_vti",
            header="dw_constitutive_acoustic.h",
            params=(c11, c13, c33),
            inputs=(ez, eh),
            outputs=(sv_inc, sh_inc),
            forward_exprs=(
                dt * (c33 * ez + c13 * eh),
                dt * (c13 * ez + c11 * eh),
            ),
            scalars=(dt,),
        ),
        ConstitutiveLaw(
            name="staggered_vel",
            header="dw_constitutive_acoustic.h",
            params=(b,),
            inputs=(dp,),
            outputs=(v_inc,),
            forward_exprs=(s_dt * b * dp,),
            scalars=(s_dt,),
        ),
        ConstitutiveLaw(
            name="staggered_vel_born_sc",
            header="dw_constitutive_acoustic.h",
            params=(b, db),
            inputs=(dp, dp_bg),
            outputs=(v_inc,),
            forward_exprs=(s_dt * (b * dp + db * dp_bg),),
            scalars=(s_dt,),
            emit_grad=False,
        ),
        # Elastic family
        ConstitutiveLaw(
            name="elastic_iso_norm_1d",
            header="dw_constitutive_elastic.h",
            params=(lam, mu),
            inputs=(ex,),
            outputs=(sxx_inc,),
            forward_exprs=(dt * (lam + 2 * mu) * ex,),
            scalars=(dt,),
        ),
        ConstitutiveLaw(
            name="elastic_iso_norm_2d",
            header="dw_constitutive_elastic.h",
            params=(lam, mu),
            inputs=(ey, ex),
            outputs=(syy_inc, sxx_inc),
            forward_exprs=(
                dt * (lam * (ey + ex) + 2 * mu * ey),
                dt * (lam * (ey + ex) + 2 * mu * ex),
            ),
            scalars=(dt,),
        ),
        ConstitutiveLaw(
            name="elastic_iso_norm_3d",
            header="dw_constitutive_elastic.h",
            params=(lam, mu),
            inputs=(ez, ey, ex),
            outputs=(szz_inc, syy_inc, sxx_inc),
            forward_exprs=(
                dt * (lam * (ez + ey + ex) + 2 * mu * ez),
                dt * (lam * (ez + ey + ex) + 2 * mu * ey),
                dt * (lam * (ez + ey + ex) + 2 * mu * ex),
            ),
            scalars=(dt,),
        ),
        ConstitutiveLaw(
            name="elastic_born_norm_2d",
            header="dw_constitutive_elastic.h",
            params=(lam, mu, dlam, dmu),
            inputs=(ey, ex, ey_bg, ex_bg),
            outputs=(syy_inc, sxx_inc),
            forward_exprs=(
                dt
                * (
                    lam * (ey + ex)
                    + 2 * mu * ey
                    + dlam * (ey_bg + ex_bg)
                    + 2 * dmu * ey_bg
                ),
                dt
                * (
                    lam * (ey + ex)
                    + 2 * mu * ex
                    + dlam * (ey_bg + ex_bg)
                    + 2 * dmu * ex_bg
                ),
            ),
            scalars=(dt,),
            emit_grad=False,
        ),
        ConstitutiveLaw(
            name="elastic_born_norm_3d",
            header="dw_constitutive_elastic.h",
            params=(lam, mu, dlam, dmu),
            inputs=(ez, ey, ex, ez_bg, ey_bg, ex_bg),
            outputs=(szz_inc, syy_inc, sxx_inc),
            forward_exprs=(
                dt
                * (
                    lam * (ez + ey + ex)
                    + 2 * mu * ez
                    + dlam * (ez_bg + ey_bg + ex_bg)
                    + 2 * dmu * ez_bg
                ),
                dt
                * (
                    lam * (ez + ey + ex)
                    + 2 * mu * ey
                    + dlam * (ez_bg + ey_bg + ex_bg)
                    + 2 * dmu * ey_bg
                ),
                dt
                * (
                    lam * (ez + ey + ex)
                    + 2 * mu * ex
                    + dlam * (ez_bg + ey_bg + ex_bg)
                    + 2 * dmu * ex_bg
                ),
            ),
            scalars=(dt,),
            emit_grad=False,
        ),
        ConstitutiveLaw(
            name="elastic_vti_norm_2d",
            header="dw_constitutive_elastic.h",
            params=(c11, c13, c33),
            inputs=(ey, ex),
            outputs=(syy_inc, sxx_inc),
            forward_exprs=(
                dt * (c33 * ey + c13 * ex),
                dt * (c13 * ey + c11 * ex),
            ),
            scalars=(dt,),
        ),
        ConstitutiveLaw(
            name="elastic_vti_norm_3d",
            header="dw_constitutive_elastic.h",
            params=(c11, c12, c13, c33),
            inputs=(ez, ey, ex),
            outputs=(szz_inc, syy_inc, sxx_inc),
            forward_exprs=(
                dt * (c33 * ez + c13 * (ey + ex)),
                dt * (c13 * ez + c11 * ey + c12 * ex),
                dt * (c13 * ez + c12 * ey + c11 * ex),
            ),
            scalars=(dt,),
        ),
        ConstitutiveLaw(
            name="elastic_shear",
            header="dw_constitutive_elastic.h",
            params=(mu,),
            inputs=(es,),
            outputs=(ssh_inc,),
            forward_exprs=(dt * mu * es,),
            scalars=(dt,),
        ),
        ConstitutiveLaw(
            name="elastic_shear_born_sc",
            header="dw_constitutive_elastic.h",
            params=(mu, dmu),
            inputs=(es, es_bg),
            outputs=(ssh_inc,),
            forward_exprs=(dt * (mu * es + dmu * es_bg),),
            scalars=(dt,),
            emit_grad=False,
        ),
        ConstitutiveLaw(
            name="elastic_vel",
            header="dw_constitutive_elastic.h",
            params=(b,),
            inputs=(w,),
            outputs=(v_inc,),
            forward_exprs=(dt * b * w,),
            scalars=(dt,),
        ),
        ConstitutiveLaw(
            name="elastic_vel_born_sc",
            header="dw_constitutive_elastic.h",
            params=(b, db),
            inputs=(w, w_bg),
            outputs=(v_inc,),
            forward_exprs=(dt * (b * w + db * w_bg),),
            scalars=(dt,),
            emit_grad=False,
        ),
    ]


def _render_law(law: ConstitutiveLaw) -> str:
    adj_inputs, grad_params = _derive_and_verify(law)
    lines: list[str] = [
        f"/* --- {law.name} (SymPy-proven exact bilinear adjoint) --- */"
    ]

    # 1. Forward inline helper
    fwd_args = (
        [f"T {s.name}" for s in law.scalars]
        + [f"T {p.name}" for p in law.params]
        + [f"T {x.name}" for x in law.inputs]
        + [f"T& {o.name}" for o in law.outputs]
    )
    lines.append("template <typename T>")
    lines.append(
        f"DW_HOST_DEVICE void dw_phys_{law.name}_fwd({', '.join(fwd_args)}) {{"
    )
    for o, fe in zip(law.outputs, law.forward_exprs, strict=True):
        lines.append(f"  {o.name} = {_c_expr(fe)};")
    lines.append("}")

    # 2. Adjoint pullback inline helper
    adj_args = (
        [f"T {s.name}" for s in law.scalars]
        + [f"T {p.name}" for p in law.params]
        + [f"T bar_{o.name}" for o in law.outputs]
        + [f"T& adj_{x.name}" for x in law.inputs]
    )
    lines.append("template <typename T>")
    lines.append(
        f"DW_HOST_DEVICE void dw_phys_{law.name}_adj({', '.join(adj_args)}) {{"
    )
    for x, ae in zip(law.inputs, adj_inputs, strict=True):
        lines.append(f"  adj_{x.name} = {_c_expr(ae)};")
    lines.append("}")

    # 3. Parameter gradient inline helper (returns unscaled per-step contribution;
    # caller multiplies by step_ratio `sr`).
    if law.emit_grad:
        grad_args = (
            [f"T {s.name}" for s in law.scalars]
            + [f"T bar_{o.name}" for o in law.outputs]
            + [f"T {x.name}" for x in law.inputs]
            + [f"T& grad_{p.name}" for p in law.params]
        )
        lines.append("template <typename T>")
        lines.append(
            f"DW_HOST_DEVICE void dw_phys_{law.name}_grad({', '.join(grad_args)}) {{"
        )
        for p, ge in zip(law.params, grad_params, strict=True):
            lines.append(f"  grad_{p.name} = {_c_expr(ge)};")
        lines.append("}")
    lines.append("")
    return "\n".join(lines)


def _render_gsls_helpers(header: str, gsls_exprs: dict[int, dict[str, sp.Expr]]) -> str:
    if header == "dw_constitutive_acoustic.h":
        sign, family, rate_name, bar_name = -1, "acoustic", "div", "p_bar"
    else:
        sign, family, rate_name, bar_name = +1, "elastic", "strain", "s_bar"
    exprs = gsls_exprs[sign]
    subs = {
        sp.Symbol("e"): sp.Symbol(rate_name),
        sp.Symbol("s_bar"): sp.Symbol(bar_name),
        sp.Symbol("r_bar_next"): sp.Symbol("r_bar"),
    }
    r_new_c = _c_expr(exprs["r_new"].subs(subs))
    h_c = _c_expr(exprs["h"].subs(subs))
    w_c = _c_expr(exprs["w"].subs(subs))
    c2_w_c = _c_expr(exprs["c2_w"].subs(subs))
    r_bar_prev_c = _c_expr(exprs["r_bar_prev"].subs(subs))
    pad = " " * (len(f"DW_HOST_DEVICE void dw_phys_gsls_{family}_step_fwd("))
    return (
        f"/* --- visco{family} GSLS mechanism (SymPy-generated exact adjoint) --- */\n"
        "template <typename T>\n"
        f"DW_HOST_DEVICE void dw_phys_gsls_{family}_step_fwd("
        f"T ar, T c2, T {rate_name},\n"
        f"{pad}T& r_state, T& sum_r) {{\n"
        "  T const r_old = r_state;\n"
        f"  T const r_new = {r_new_c};\n"
        "  r_state = r_new;\n"
        "  sum_r += r_old + r_new;\n"
        "}\n"
        "\n"
        "template <typename T>\n"
        f"DW_HOST_DEVICE void dw_phys_gsls_{family}_step_adj("
        "T half_dt, T ar, T c2,\n"
        f"{pad}T {bar_name}, T& r_bar,\n"
        f"{pad}T& c2_w_acc, T& w_out) {{\n"
        f"  T const h = {h_c};\n"
        f"  T const w = {w_c};\n"
        f"  c2_w_acc += {c2_w_c};\n"
        f"  r_bar = {r_bar_prev_c};\n"
        "  w_out = w;\n"
        "}\n"
    )


def render_headers() -> dict[str, str]:
    """Generate header contents keyed by filename and verify all proofs."""
    gsls_exprs = _verify_and_derive_gsls()
    laws = _build_laws()
    by_header: dict[str, list[ConstitutiveLaw]] = {}
    for law in laws:
        by_header.setdefault(law.header, []).append(law)

    rendered: dict[str, str] = {}
    for header, h_laws in by_header.items():
        guard = header.upper().replace(".", "_")
        chunks = [
            f"/* {header} — AUTO-GENERATED by scripts/generate_physics.py.",
            " * DO NOT EDIT BY HAND. Run `python scripts/generate_physics.py --check`",
            " * to verify exact SymPy rational adjoint equivalence.",
            " */",
            "/* clang-format off */",
            f"#ifndef {guard}",
            f"#define {guard}",
            "",
            '#include "../dw_dispatch.h"',
            "",
            "namespace dw {",
            "namespace phys {",
            "",
        ]
        chunks.extend(_render_law(law) for law in h_laws)
        chunks.append(_render_gsls_helpers(header, gsls_exprs))
        chunks.extend(
            [
                "} /* namespace phys */",
                "} /* namespace dw */",
                "",
                f"#endif /* {guard} */",
                "/* clang-format on */",
                "",
            ]
        )
        rendered[header] = "\n".join(chunks)
    return rendered


def main(argv: list[str] | None = None) -> int:
    """Parse CLI arguments and generate or check the physics headers."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify committed headers match SymPy output without modifying files.",
    )
    args = parser.parse_args(argv)
    rendered = render_headers()
    if args.check:
        mismatches: list[str] = []
        for name, content in rendered.items():
            path = OUT_DIR / name
            if not path.is_file() or path.read_text(encoding="utf-8") != content:
                mismatches.append(str(path))
        if mismatches:
            sys.stderr.write(
                "Out-of-date generated physics headers "
                "(run scripts/generate_physics.py):\n"
                + "\n".join(f"  - {m}" for m in mismatches)
                + "\n"
            )
            return 1
        print(
            f"Verified {len(rendered)} SymPy-generated physics headers "
            "(exact rational adjoints OK)."
        )
        return 0

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, content in rendered.items():
        path = OUT_DIR / name
        path.write_text(content, encoding="utf-8")
        print(f"Wrote {path} ({len(content.splitlines())} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
