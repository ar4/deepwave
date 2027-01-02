"""Shared Generalised Standard Linear Solid (GSLS) constant-Q machinery."""

from __future__ import annotations

import functools
import math
from typing import TYPE_CHECKING, Any

import torch

from deepwave import _engine
from deepwave._exceptions import DeepwaveValueError

if TYPE_CHECKING:
    from collections.abc import Callable


def validate_configuration(
    q_freq: float | None,
    q_n_mechanisms: Any,
    q_band: tuple[float, float] | None,
    propagator: str = "viscoacoustic",
) -> tuple[float | None, int, tuple[float, float] | None]:
    """Validate GSLS attenuation arguments before model preparation."""
    q_n_mechanisms = _engine.check_q_n_mechanisms(q_n_mechanisms, propagator=propagator)
    if q_n_mechanisms == 1:
        if q_band is not None:
            raise DeepwaveValueError(
                f"{propagator}: q_band must be None when q_n_mechanisms == 1 "
                "(the default single-mechanism SLS is controlled by q_freq instead)."
            )
        if q_freq is None:
            raise DeepwaveValueError(
                f"{propagator}: q_freq is required. It is the reference frequency at "
                "which Q is specified, in the same units as 1/dt, and it has "
                "no default: pass e.g. q_freq=25.0."
            )
        q_freq = _engine.check_q_freq(q_freq, propagator)
    else:
        if q_band is None:
            raise DeepwaveValueError(
                f"{propagator}: q_band=(f1, f2) is required when q_n_mechanisms > 1."
            )
        try:
            f1, f2 = q_band
        except (TypeError, ValueError) as error:
            raise DeepwaveValueError(
                f"{propagator}: q_band must contain exactly two frequencies."
            ) from error
        f1 = _engine.check_q_freq(f1, propagator, parameter="q_band[0]")
        f2 = _engine.check_q_freq(f2, propagator, parameter="q_band[1]")
        if not f1 < f2:
            raise DeepwaveValueError(
                f"{propagator}: q_band=(f1, f2) must contain finite frequencies "
                f"and satisfy 0 < f1 < f2, but got {(f1, f2)}."
            )
        q_band = (f1, f2)
        if q_freq is not None:
            raise DeepwaveValueError(
                f"{propagator}: q_freq must be None when q_n_mechanisms > 1; "
                "pass the band as q_band=(f1, f2)."
            )
    return q_freq, q_n_mechanisms, q_band


def make_pre_validate_gsls(
    propagator: str = "viscoacoustic",
) -> Callable[[dict[str, Any]], None]:
    """Build a propagator ``pre_validate`` hook for GSLS attenuation options."""

    def _pre_validate(opts: dict[str, Any]) -> None:
        opts["q_freq"], opts["q_n_mechanisms"], opts["q_band"] = validate_configuration(
            opts["q_freq"],
            opts["q_n_mechanisms"],
            opts["q_band"],
            propagator=propagator,
        )

    return _pre_validate


def q_to_relaxation_times(
    q: torch.Tensor, omega0: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Map single-SLS quality factor ``Q`` at ``omega0`` to ``(taueps, tausig)``."""
    inv_q = 1.0 / q
    tausig = 1.0 / (omega0 * (torch.hypot(torch.ones_like(inv_q), inv_q) + inv_q))
    return 1.0 / (omega0**2 * tausig), tausig


def gsls_relaxation_frequencies(
    q_band: tuple[float, float], n_mechanisms: int
) -> list[float]:
    """Log-spaced GSLS peak frequencies across ``q_band``."""
    f1, f2 = q_band
    if n_mechanisms == 1:
        return [f1]
    lf1, lf2 = math.log(f1), math.log(f2)
    return [
        math.exp(lf1 + (lf2 - lf1) * i / (n_mechanisms - 1))
        for i in range(n_mechanisms)
    ]


def _nonnegative_least_squares(design: torch.Tensor) -> torch.Tensor:
    """Deterministic active-set NNLS for a unit target with KKT certificate."""
    n_rows, n_cols = design.shape
    target = torch.ones(n_rows, dtype=torch.float64, device="cpu")
    gram, rhs = design.T @ design, design.T @ target
    weights = torch.zeros(n_cols, dtype=torch.float64, device="cpu")
    active: list[int] = []
    scale = max(1.0, float(rhs.abs().max()))
    tol = 2e-10 * scale
    for _ in range(max(100, 10 * n_cols * n_cols)):
        grad = rhs - gram @ weights
        cands = [i for i in range(n_cols) if i not in active]
        if not cands or max(float(grad[i]) for i in cands) <= tol:
            break
        active.append(max(cands, key=lambda i: (float(grad[i]), -i)))
        for _ in range(max(20, 4 * n_cols)):
            sol = torch.linalg.lstsq(
                design[:, active], target[:, None], driver="gelsd"
            ).solution[:, 0]
            if bool((sol > 0).all()):
                weights[active] = sol
                break
            ratios = [
                float(weights[idx] / (weights[idx] - sol[j]))
                for j, idx in enumerate(active)
                if sol[j] <= 0
            ]
            if not ratios:
                raise DeepwaveValueError("GSLS nonnegative fit failed to advance.")
            alpha = min(ratios)
            for j, idx in enumerate(active):
                weights[idx] += alpha * (sol[j] - weights[idx])
            leaving = [idx for idx in active if weights[idx] <= tol / scale]
            if not leaving:
                raise DeepwaveValueError("GSLS nonnegative fit stalled.")
            for idx in leaving:
                weights[idx] = 0.0
                active.remove(idx)
        else:
            raise DeepwaveValueError("GSLS nonnegative fit did not converge.")
    else:
        raise DeepwaveValueError("GSLS nonnegative fit did not converge.")
    res = gram @ weights - rhs
    pos = weights > 0
    stat = float(res[pos].abs().max()) if bool(pos.any()) else 0.0
    dual = float((-res[~pos]).clamp_min(0).max()) if bool((~pos).any()) else 0.0
    if (
        not bool(torch.isfinite(weights).all())
        or bool((weights < 0).any())
        or stat > tol
        or dual > tol
    ):
        raise DeepwaveValueError(
            "GSLS nonnegative fit failed its scaled optimality check."
        )
    return weights


@functools.lru_cache(maxsize=64)
def _gsls_fit_weights_cpu_cached(
    f1: float, f2: float, n_mechanisms: int, dtype: torch.dtype
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    from deepwave._engine.validation import _base_level_dispatch

    with _base_level_dispatch(), torch.no_grad():
        freqs = gsls_relaxation_frequencies((f1, f2), n_mechanisms)
        tausig64 = torch.tensor(
            [1.0 / (2.0 * math.pi * f) for f in freqs],
            dtype=torch.float64,
            device="cpu",
        )
        log_f = torch.linspace(
            math.log(f1),
            math.log(f2),
            max(200, 20 * n_mechanisms),
            dtype=torch.float64,
            device="cpu",
        )
        log_p = torch.tensor(
            [math.log(f) for f in freqs], dtype=torch.float64, device="cpu"
        )
        e = torch.exp(-(log_f.unsqueeze(1) - log_p.unsqueeze(0)).abs())
        design = e / (1.0 + e.square())
        if not bool(torch.isfinite(tausig64).all()) or bool((tausig64 <= 0).any()):
            raise DeepwaveValueError(
                "GSLS relaxation times are not representable in float64."
            )
        w64 = _nonnegative_least_squares(design)
        times, weights = tausig64.to(dtype=dtype), w64.to(dtype=dtype)
        if (
            not bool(torch.isfinite(times).all())
            or bool((times <= 0).any())
            or not bool(torch.isfinite(weights).all())
            or bool((weights < 0).any())
            or bool(((w64 > 0) & (weights == 0)).any())
        ):
            raise DeepwaveValueError(
                "GSLS fit is not representable in the requested dtype; use float64 "
                "or a narrower frequency band."
            )
        return tuple(float(x) for x in times.tolist()), tuple(
            float(x) for x in weights.tolist()
        )


@_engine.assume_constant_result
def _gsls_fit_weights_const(
    f1: float, f2: float, n_mechanisms: int, dtype: torch.dtype
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    return _gsls_fit_weights_cpu_cached(f1, f2, n_mechanisms, dtype)


@functools.lru_cache(maxsize=64)
def _gsls_fit_weights_device_cached(
    f1: float,
    f2: float,
    n_mechanisms: int,
    dtype: torch.dtype,
    device_type: str,
    device_index: int | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    from deepwave._engine.validation import _base_level_dispatch

    t_tup, w_tup = _gsls_fit_weights_cpu_cached(f1, f2, n_mechanisms, dtype)
    dev = (
        torch.device(device_type, device_index)
        if device_index is not None
        else torch.device(device_type)
    )
    # Build outside inference_mode and functorch layers so cached tensors can
    # safely be saved for backward by any subsequent differentiable call.
    with torch.inference_mode(False), _base_level_dispatch(), torch.no_grad():
        return (
            torch.tensor(t_tup, dtype=dtype, device=dev),
            torch.tensor(w_tup, dtype=dtype, device=dev),
        )


def gsls_fit_weights(
    q_band: tuple[float, float],
    n_mechanisms: int,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(tausig_l, weights_l)`` for constant-Q GSLS across ``q_band``."""
    f1, f2, n_mech = float(q_band[0]), float(q_band[1]), int(n_mechanisms)
    if _engine.torch_is_compiling():
        t_tup, w_tup = _gsls_fit_weights_const(f1, f2, n_mech, dtype)
        return torch.tensor(t_tup, dtype=dtype, device=device), torch.tensor(
            w_tup, dtype=dtype, device=device
        )
    dev = torch.device(device)
    dev_idx = (
        (dev.index if dev.index is not None else torch.cuda.current_device())
        if dev.type == "cuda"
        else dev.index
    )
    return _gsls_fit_weights_device_cached(f1, f2, n_mech, dtype, dev.type, dev_idx)


def unrelaxed_factor(
    q: torch.Tensor, n_mechanisms: int = 1, q_band: tuple[float, float] | None = None
) -> torch.Tensor:
    """Ratio of high-frequency (unrelaxed) modulus to relaxed modulus."""
    if n_mechanisms == 1:
        inv_q = 1.0 / q
        factor: torch.Tensor = (
            torch.hypot(torch.ones_like(inv_q), inv_q) + inv_q
        ).square()
        return factor
    if q_band is None:
        raise DeepwaveValueError("q_band is required when n_mechanisms > 1.")
    _, weights = gsls_fit_weights(q_band, n_mechanisms, q.dtype, q.device)
    return 1.0 + weights.sum() / q


def unrelaxed_speed(
    v: torch.Tensor,
    q: torch.Tensor,
    n_mechanisms: int = 1,
    q_band: tuple[float, float] | None = None,
) -> torch.Tensor:
    """Validate ``q > 0`` and return the unrelaxed CFL speed."""
    if (
        not _engine.torch_is_compiling()
        and _engine.values_readable(q)
        and not bool((q > 0).all())
    ):
        raise DeepwaveValueError(
            "viscoacoustic: q must be positive; +inf denotes the lossless limit."
        )
    speed = v.abs() * unrelaxed_factor(q, n_mechanisms, q_band).sqrt()
    if (
        not _engine.torch_is_compiling()
        and _engine.values_readable(speed)
        and not bool(torch.isfinite(speed).all())
    ):
        raise DeepwaveValueError(
            "viscoacoustic: the unrelaxed wave speed is non-finite. Check v and q, or "
            "use float64."
        )
    return speed


def sls_coefficients(
    modulus: torch.Tensor,
    q: torch.Tensor,
    dt: float,
    omega0: float,
    q_n_mechanisms: int = 1,
    q_band: tuple[float, float] | None = None,
    *,
    check_inputs: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Crank-Nicolson GSLS coefficients ``(m1, c2, ar)`` from modulus and ``Q``."""
    return sls_coefficients_from_inv_q(
        modulus,
        1.0 / q,
        dt,
        omega0,
        q_n_mechanisms=q_n_mechanisms,
        q_band=q_band,
        compact_ar=False,
        check_inputs=check_inputs,
    )


def sls_coefficients_from_inv_q(
    modulus: torch.Tensor,
    inv_q: torch.Tensor,
    dt: float,
    omega0: float,
    q_n_mechanisms: int = 1,
    q_band: tuple[float, float] | None = None,
    *,
    compact_ar: bool = False,
    check_inputs: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Like :func:`sls_coefficients`, accepting ``inv_q = 1 / Q`` directly."""
    dtype = inv_q.dtype
    inv_q64 = inv_q.to(torch.float64)
    dt64 = float(dt)
    readable = (
        check_inputs
        and not _engine.torch_is_compiling()
        and _engine.values_readable(inv_q)
    )
    pole_tol = 16.0 * float(torch.finfo(dtype).eps)

    if q_n_mechanisms == 1:
        root = torch.hypot(torch.ones_like(inv_q64), inv_q64) + inv_q64
        # half = dt / (2 * tausig) = 0.5 * dt * omega0 * root; computing this
        # directly in float64 avoids float32 underflow of tausig at huge q_freq.
        half = (0.5 * dt64 * float(omega0)) * root
        denom = 1.0 + half
        if dt64 < 0.0 and readable and bool((denom <= pole_tol).any()):
            raise DeepwaveValueError(
                "negative dt exceeds the Crank-Nicolson GSLS relaxation "
                "stability limit (|dt| >= 2 * tau_sigma); reduce |dt| or use a "
                "lower q_freq."
            )
        tau = 2.0 * inv_q64 * root
        ar64 = (1.0 - half) / denom
        b_r64 = (2.0 * half) / denom
        tau_cast = tau.to(dtype)
        # Mask lossless cells (inv_q == 0 -> tau == 0) so 0 * inf can never arise.
        lossless = inv_q == 0
        c2 = torch.where(
            lossless,
            torch.zeros_like(modulus),
            modulus * (tau * b_r64).to(dtype),
        )
        m1 = modulus * (1.0 + tau_cast)
        ar = ar64.to(dtype)
    else:
        if q_band is None:
            raise DeepwaveValueError("q_band is required when q_n_mechanisms > 1.")
        tausig_l, weights_l = gsls_fit_weights(
            q_band, q_n_mechanisms, torch.float64, inv_q.device
        )
        bshape = [q_n_mechanisms] + [1] * inv_q.ndim
        half_1d = dt64 / (2.0 * tausig_l)
        denom_1d = 1.0 + half_1d
        if (
            dt64 < 0.0
            and check_inputs
            and not _engine.torch_is_compiling()
            and bool((denom_1d <= pole_tol).any())
        ):
            raise DeepwaveValueError(
                "negative dt exceeds the Crank-Nicolson GSLS relaxation "
                "stability limit (|dt| >= 2 * tau_sigma); reduce |dt| or use a "
                "lower q_band."
            )
        ar_1d = ((1.0 - half_1d) / denom_1d).to(dtype)
        b_r_1d = ((2.0 * half_1d) / denom_1d).reshape(bshape)
        tau64 = weights_l.reshape(bshape) * inv_q64.unsqueeze(0)
        target_shape = _engine.broadcast_shapes(modulus.unsqueeze(0).shape, tau64.shape)
        ar = (
            ar_1d.contiguous()
            if compact_ar
            else ar_1d.reshape(bshape).expand(target_shape).contiguous()
        )
        lossless_b = inv_q.unsqueeze(0) == 0
        c2 = torch.where(
            lossless_b,
            torch.zeros(target_shape, dtype=dtype, device=modulus.device),
            modulus.unsqueeze(0) * (tau64 * b_r_1d).to(dtype),
        )
        m1 = modulus * (1.0 + tau64.sum(0).to(dtype))

    if (
        readable
        and _engine.values_readable(modulus)
        and (
            not bool(torch.isfinite(m1).all())
            or not bool(torch.isfinite(c2).all())
            or not bool(torch.isfinite(ar).all())
        )
    ):
        raise DeepwaveValueError(
            "GSLS attenuation coefficients overflowed or became non-finite in "
            f"{dtype}; check modulus, Q, dt and q_freq/q_band, or use float64."
        )
    return m1, c2, ar


def step_gsls_family(
    r_mem: list[torch.Tensor],
    base: int,
    n_mech: int,
    ar: torch.Tensor,
    c2: torch.Tensor,
    strain: torch.Tensor,
    out_r: list[torch.Tensor],
) -> torch.Tensor:
    """Advance one GSLS memory-variable family and return ``sum(r_old + r_new)``."""
    acc = torch.zeros_like(strain)
    for m in range(n_mech):
        r_old = r_mem[base + m]
        r_new = (ar[m] if n_mech > 1 else ar) * r_old - c2[:, m] * strain
        out_r.append(r_new)
        acc = acc + r_old + r_new
    return acc
