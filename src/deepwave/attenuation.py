"""Constitutive response and Q-parameter converters for attenuating modelling.

Frequencies use cycles per unit time and the positive-loss Fourier convention
``exp(i*omega*t)``.
"""

import math

import torch

from deepwave._exceptions import (
    DeepwaveTypeError as _DeepwaveTypeError,
)
from deepwave._exceptions import (
    DeepwaveValueError as _DeepwaveValueError,
)
from deepwave._physics import gsls as _gsls

__all__ = ["qkqs_to_qpqs", "qpqs_to_qkqs", "response"]


def response(
    q: torch.Tensor,
    frequencies: torch.Tensor,
    *,
    q_freq: float | None = None,
    q_n_mechanisms: int = 1,
    q_band: tuple[float, float] | None = None,
) -> torch.Tensor:
    """Return the dimensionless complex modulus ``M(omega)/K``.

    The output has shape ``(*q.shape, frequencies.numel())`` and complex64 or
    complex128 dtype matching ``q``. Its real and imaginary parts are storage
    and positive loss. At DC the result is one. For multiple mechanisms,
    ``q`` is the weak-loss band target; ``real/imag`` is the *actual* effective
    Q and generally differs from that target, especially at strong loss.
    Gradients with respect to ``q`` are preserved. Positive infinite ``q``
    gives the exact lossless response and the limiting zero Q derivative.
    """
    if not isinstance(q, torch.Tensor) or q.dtype not in (torch.float32, torch.float64):
        raise _DeepwaveTypeError(
            "attenuation.response: q must be a float32/float64 tensor."
        )
    if not isinstance(frequencies, torch.Tensor):
        raise _DeepwaveTypeError("attenuation.response: frequencies must be a tensor.")
    if (
        frequencies.ndim != 1
        or frequencies.is_complex()
        or frequencies.dtype == torch.bool
    ):
        raise _DeepwaveValueError(
            "attenuation.response: frequencies must be a one-dimensional real tensor."
        )
    if not bool((q > 0).all()):
        raise _DeepwaveValueError(
            "attenuation.response: q must be positive; +inf denotes the lossless limit."
        )
    if not bool(((frequencies >= 0) & torch.isfinite(frequencies)).all()):
        raise _DeepwaveValueError(
            "attenuation.response: frequencies must be finite and nonnegative."
        )
    q_freq, q_n_mechanisms, q_band = _gsls.validate_configuration(
        q_freq, q_n_mechanisms, q_band, propagator="attenuation.response"
    )
    frequency = frequencies.to(device=q.device, dtype=q.dtype)
    if not bool(torch.isfinite(frequency).all()):
        raise _DeepwaveValueError(
            "attenuation.response: frequencies are not representable in q's dtype."
        )
    positive = frequency > 0
    log_frequency = torch.where(positive, frequency, 1.0).log()
    if q_n_mechanisms == 1:
        if q_freq is None:
            raise _DeepwaveValueError("attenuation.response: q_freq is required.")
        inv_q = 1.0 / q
        root = torch.hypot(torch.ones_like(inv_q), inv_q) + inv_q
        strength = 2.0 * inv_q * root
        log_times = -math.log(2.0 * math.pi) - math.log(q_freq) - root.log()
        times = log_times.exp()
        log_x = log_frequency - math.log(q_freq) - root.log().unsqueeze(-1)
        strength = strength.unsqueeze(-1)
        mechanism_axis = None
    else:
        if q_band is None:
            raise _DeepwaveValueError("attenuation.response: q_band is required.")
        times_l, weights_l = _gsls.gsls_fit_weights(
            q_band, q_n_mechanisms, q.dtype, q.device
        )
        log_x = (
            times_l.log().reshape((-1,) + (1,) * q.ndim + (1,))
            + log_frequency
            + math.log(2.0 * math.pi)
        )
        strength = weights_l.reshape((-1,) + (1,) * q.ndim + (1,)) / q.unsqueeze(
            0
        ).unsqueeze(-1)
        times = times_l
        mechanism_axis = 0
    if (
        not bool(torch.isfinite(times).all())
        or bool((times <= 0).any())
        or not bool(torch.isfinite(strength).all())
        or bool((strength < 0).any())
    ):
        raise _DeepwaveValueError(
            "attenuation.response: relaxation time or strength is not "
            "representable in q's dtype; use float64 or a less extreme Q/band."
        )
    # Avoid overflowing omega or x, including in an unselected autograd branch.
    # logsumexp also preserves derivatives at the relaxation peak (x == 1).
    dc_frequency = torch.where(positive, 0.0, frequency)
    dc_times = (
        times.unsqueeze(-1)
        if mechanism_axis is None
        else times.reshape((-1,) + (1,) * q.ndim + (1,))
    )
    # Keep the exact rational law at DC, including higher frequency derivatives.
    # Mask before multiplication to keep the unused branch finite.
    dc_x = (dc_times * dc_frequency) * (2.0 * math.pi)
    dc_denominator = 1.0 + dc_x.square()
    storage_basis = torch.where(
        positive, (2.0 * log_x).sigmoid(), dc_x.square() / dc_denominator
    )
    loss_basis = torch.where(
        positive,
        torch.stack((log_x, -log_x)).logsumexp(dim=0).neg().exp(),
        dc_x / dc_denominator,
    )
    storage = strength * storage_basis
    loss = strength * loss_basis
    if mechanism_axis is not None:
        storage = storage.sum(mechanism_axis)
        loss = loss.sum(mechanism_axis)
    modulus = torch.complex(1.0 + storage, loss)
    if not bool(torch.isfinite(modulus).all()):
        raise _DeepwaveValueError(
            "attenuation.response: complex modulus is not representable in q's dtype."
        )
    return modulus


def _validate_q_conversion_inputs(
    fn_name: str,
    vp: torch.Tensor,
    vs: torch.Tensor,
    q1: torch.Tensor,
    q2: torch.Tensor,
    q1_name: str,
    q2_name: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Validate and broadcast inputs for Q_P/Q_S <-> Q_K/Q_S conversion."""
    for name, tensor in (("vp", vp), ("vs", vs), (q1_name, q1), (q2_name, q2)):
        if not isinstance(tensor, torch.Tensor) or tensor.dtype not in (
            torch.float32,
            torch.float64,
        ):
            raise _DeepwaveTypeError(
                f"attenuation.{fn_name}: {name} must be a float32/float64 tensor."
            )
    ref_device, ref_dtype = vp.device, vp.dtype
    for name, tensor in (("vs", vs), (q1_name, q1), (q2_name, q2)):
        if tensor.device != ref_device:
            raise _DeepwaveValueError(
                f"attenuation.{fn_name}: {name} device {tensor.device} must match "
                f"vp device {ref_device}."
            )
        if tensor.dtype != ref_dtype:
            raise _DeepwaveValueError(
                f"attenuation.{fn_name}: {name} dtype {tensor.dtype} must match "
                f"vp dtype {ref_dtype}."
            )
    try:
        from deepwave._engine.validation import broadcast_tensors

        vp_b, vs_b, q1_b, q2_b = broadcast_tensors(vp, vs, q1, q2)
    except RuntimeError as exc:
        raise _DeepwaveValueError(
            f"attenuation.{fn_name}: inputs are not broadcastable: {exc}"
        ) from exc
    if not bool(((vp_b >= 0) & torch.isfinite(vp_b)).all()):
        raise _DeepwaveValueError(
            f"attenuation.{fn_name}: vp must be finite and non-negative."
        )
    if not bool(((vs_b >= 0) & torch.isfinite(vs_b)).all()):
        raise _DeepwaveValueError(
            f"attenuation.{fn_name}: vs must be finite and non-negative."
        )
    if not bool((q1_b > 0).all()):
        raise _DeepwaveValueError(
            f"attenuation.{fn_name}: {q1_name} must be positive; "
            "+inf denotes the lossless limit."
        )
    if not bool((q2_b > 0).all()):
        raise _DeepwaveValueError(
            f"attenuation.{fn_name}: {q2_name} must be positive; "
            "+inf denotes the lossless limit."
        )
    vacuum = vp_b == 0
    if bool((vacuum & (vs_b > 0)).any()):
        raise _DeepwaveValueError(
            f"attenuation.{fn_name}: vs must be zero wherever vp is zero."
        )
    active = ~vacuum
    vp_safe = torch.where(active, vp_b, torch.ones_like(vp_b))
    # Compare ratio (vs / vp)**2 >= 3/4 rather than vp**2 <= (4/3) * vs**2 so
    # very large (1e20) or very small (1e-25) valid float32 wave speeds do not
    # overflow or underflow when squared.
    if bool((active & ((vs_b / vp_safe).square() >= 0.75)).any()):
        raise _DeepwaveValueError(
            f"attenuation.{fn_name}: requires vp**2 > (4/3) * vs**2 wherever vp > 0 "
            "so that the bulk modulus K = rho * (vp**2 - (4/3) * vs**2) is positive."
        )
    return vp_b, vs_b, q1_b, q2_b


def _q_common_scale(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Detached per-cell scale factor ``min(q1, q2)`` (1 where both are +inf).

    Multiplying inverse-Q combinations by ``q_scale`` keeps ``q_scale / q`` in
    ``[0, 1]``, preventing ``1 / q`` from overflowing to ``inf`` for tiny
    positive ``Q`` (e.g. ``1e-40`` in float32) or underflowing to ``0`` for
    huge finite ``Q`` while cancelling exactly in forward values and gradients.
    """
    q_min = torch.minimum(q1, q2)
    return torch.where(torch.isfinite(q_min), q_min, torch.ones_like(q_min)).detach()


def _q_geometry_and_scale(
    vp: torch.Tensor,
    vs: torch.Tensor,
    q1: torch.Tensor,
    q2: torch.Tensor,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Return float64 active mask, shear/bulk fractions, and common Q scale."""
    vp64 = vp.to(torch.float64)
    vs64 = vs.to(torch.float64)
    q1_64 = q1.to(torch.float64)
    q2_64 = q2.to(torch.float64)
    active = vp64 > 0
    vp_safe = torch.where(active, vp64, torch.ones_like(vp64))
    gamma2 = torch.where(active, (vs64 / vp_safe).square(), torch.zeros_like(vp64))
    shear_frac = (4.0 / 3.0) * gamma2
    bulk_frac = torch.where(active, 1.0 - shear_frac, torch.ones_like(vp64))
    q_scale = _q_common_scale(q1_64, q2_64)
    return active, shear_frac, bulk_frac, q1_64, q2_64, q_scale, vp64


def _s_inv_to_q(
    s_inv: torch.Tensor,
    q_scale: torch.Tensor,
    active: torch.Tensor,
    fallback: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Invert scaled ``q_scale / Q`` back to ``Q`` (+inf when zero) in ``out_dtype``."""
    pos = s_inv > 0
    s_inv_safe = torch.where(pos, s_inv, torch.ones_like(s_inv))
    q64 = torch.where(
        pos,
        q_scale / s_inv_safe,
        torch.full_like(s_inv, float("inf")),
    )
    return torch.where(active, q64, fallback).to(out_dtype)


def qpqs_to_qkqs(
    vp: torch.Tensor,
    vs: torch.Tensor,
    qp: torch.Tensor,
    qs: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert P-wave and S-wave quality factors ``(qp, qs)`` to ``(qk, qs)``.

    Uses the standard isotropic 3-D (and 2-D plane-strain) Carcione bulk/shear
    decomposition ``1/Q_P = (1 - (4/3)*gamma**2)/Q_K + (4/3)*gamma**2/Q_S``
    with ``gamma = vs / vp``. Differentiable with respect to all tensor inputs.

    Passive viscoelasticity requires non-negative bulk attenuation
    (``1/Q_K >= 0``), i.e. ``qp <= (3/4) * (vp / vs)**2 * qs`` wherever
    ``vs > 0``; violating this raises :class:`deepwave.DeepwaveValueError`.
    Vacuum cells (``vp == 0, vs == 0``) pass ``(qp, qs)`` through unchanged;
    fluid cells (``vp > 0, vs == 0``) give ``qk = qp``.
    """
    vp_b, vs_b, qp_b, qs_b = _validate_q_conversion_inputs(
        "qpqs_to_qkqs", vp, vs, qp, qs, "qp", "qs"
    )
    # Evaluate in float64 using normalised Q / q_scale >= 1 so subnormal
    # float32 Q values (e.g. 1e-40) keep exact finite values AND gradients.
    active, shear_frac, bulk_frac, qp64, qs64, q_scale, _ = _q_geometry_and_scale(
        vp_b, vs_b, qp_b, qs_b
    )
    s_inv_qp = 1.0 / (qp64 / q_scale)
    s_inv_qs = 1.0 / (qs64 / q_scale)
    num = s_inv_qp - shear_frac * s_inv_qs
    scale = torch.maximum(s_inv_qp, shear_frac * s_inv_qs)
    if bool((active & (num < -1e-6 * scale)).any()):
        raise _DeepwaveValueError(
            "attenuation.qpqs_to_qkqs: non-passive attenuation: "
            "qp > (3/4) * (vp / vs)**2 * qs implies a negative bulk quality "
            "factor Q_K < 0. Lower qp or raise qs so that "
            "qp <= (3/4) * (vp / vs)**2 * qs."
        )
    s_inv_qk = torch.where(active, num.clamp_min(0.0) / bulk_frac, s_inv_qp)
    return _s_inv_to_q(s_inv_qk, q_scale, active, qp64, qp_b.dtype), qs_b


def qkqs_to_qpqs(
    vp: torch.Tensor,
    vs: torch.Tensor,
    qk: torch.Tensor,
    qs: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert bulk and shear quality factors ``(qk, qs)`` to ``(qp, qs)``.

    Exact inverse of :func:`qpqs_to_qkqs`:
    ``1/Q_P = (1 - (4/3)*(vs/vp)**2)/Q_K + (4/3)*(vs/vp)**2/Q_S``.
    Differentiable with respect to all tensor inputs.
    """
    vp_b, vs_b, qk_b, qs_b = _validate_q_conversion_inputs(
        "qkqs_to_qpqs", vp, vs, qk, qs, "qk", "qs"
    )
    active, shear_frac, bulk_frac, qk64, qs64, q_scale, _ = _q_geometry_and_scale(
        vp_b, vs_b, qk_b, qs_b
    )
    s_inv_qp = torch.where(
        active,
        bulk_frac * (1.0 / (qk64 / q_scale)) + shear_frac * (1.0 / (qs64 / q_scale)),
        1.0 / (qk64 / q_scale),
    )
    return _s_inv_to_q(s_inv_qp, q_scale, active, qk64, qk_b.dtype), qs_b
