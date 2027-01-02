"""Tests for deepwave.misfits: l2, envelope and normalised_cross_correlation."""

import pytest
import torch

from deepwave.misfits import envelope, l2, normalised_cross_correlation

DTYPE = torch.float64


# ---------------------------------------------------------------------------
# gradcheck
# ---------------------------------------------------------------------------


def test_envelope_gradcheck_odd_nt() -> None:
    """float64 gradcheck for envelope() with an odd nt (no Nyquist bin)."""
    torch.manual_seed(0)
    pred = torch.randn(2, 3, 7, dtype=DTYPE, requires_grad=True)
    target = torch.randn(2, 3, 7, dtype=DTYPE, requires_grad=True)

    def f(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return envelope(pred, target, reduction="none")

    assert torch.autograd.gradcheck(
        f, (pred, target), eps=1e-6, atol=1e-6, rtol=1e-4, raise_exception=True
    )


def test_envelope_gradcheck_even_nt() -> None:
    """float64 gradcheck for envelope() with an even nt (has a Nyquist bin)."""
    torch.manual_seed(1)
    pred = torch.randn(2, 8, dtype=DTYPE, requires_grad=True)
    target = torch.randn(2, 8, dtype=DTYPE, requires_grad=True)

    def f(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return envelope(pred, target, reduction="mean")

    assert torch.autograd.gradcheck(
        f, (pred, target), eps=1e-6, atol=1e-6, rtol=1e-4, raise_exception=True
    )


def test_ncc_exact_analytical_gradient() -> None:
    """Exact closed-form gradient of normalised_cross_correlation vs autograd."""
    torch.manual_seed(2)
    pred = torch.randn(3, 4, 9, dtype=DTYPE, requires_grad=True)
    target = torch.randn(3, 4, 9, dtype=DTYPE, requires_grad=True)
    w = torch.randn(3, 4, dtype=DTYPE)
    loss = (normalised_cross_correlation(pred, target, reduction="none") * w).sum()
    g_p, g_t = torch.autograd.grad(loss, (pred, target))

    # For loss_i = 1 - (p . t) / (||p|| ||t||):
    #   d(loss_i)/dp = -(t / (||p|| ||t||) - ((p . t) / (||p||^3 ||t||)) * p)
    p = pred.detach()
    t = target.detach()
    pn = p.norm(dim=-1, keepdim=True)
    tn = t.norm(dim=-1, keepdim=True)
    dot = (p * t).sum(dim=-1, keepdim=True)
    w_exp = w.unsqueeze(-1)
    exp_p = -w_exp * (t / (pn * tn) - (dot / (pn.pow(3) * tn)) * p)
    exp_t = -w_exp * (p / (pn * tn) - (dot / (tn.pow(3) * pn)) * t)
    assert torch.allclose(g_p, exp_p, rtol=1e-12, atol=1e-12)
    assert torch.allclose(g_t, exp_t, rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# envelope identity and zero gradient
# ---------------------------------------------------------------------------


def test_envelope_identity_is_zero() -> None:
    """envelope(x, x) is exactly zero for both odd and even nt."""
    torch.manual_seed(3)
    for nt in (7, 8):
        x = torch.randn(2, 3, nt, dtype=DTYPE)
        loss = envelope(x, x, reduction="none")
        assert torch.equal(loss, torch.zeros_like(loss))


def test_envelope_identity_gradient_is_zero() -> None:
    """The gradient of envelope(x, x) w.r.t. x is exactly zero (no NaN)."""
    torch.manual_seed(4)
    for nt in (7, 8):
        x = torch.randn(2, nt, dtype=DTYPE, requires_grad=True)
        loss = envelope(x, x, reduction="mean")
        (grad,) = torch.autograd.grad(loss, x)
        assert not torch.isnan(grad).any()
        assert torch.equal(grad, torch.zeros_like(grad))


# ---------------------------------------------------------------------------
# NCC: scale invariance
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("a", [1e-6, 1e-3, 0.5, 1.0, 5.0, 1e3, 1e6])
def test_ncc_scale_invariance(a: float) -> None:
    """loss(a * x, x) ~= 0 for a > 0, including large and small a."""
    torch.manual_seed(5)
    x = torch.randn(2, 3, 11, dtype=DTYPE)
    loss = normalised_cross_correlation(a * x, x, reduction="none")
    assert torch.allclose(loss, torch.zeros_like(loss), atol=1e-10)


# Regression test: an earlier implementation used a fixed absolute epsilon
# (1e-8) to guard the zero-norm case in normalised_cross_correlation. That
# guard fired for any trace whose norms multiplied to below 1e-8 -- ordinary
# seismic amplitudes, not a degenerate edge case (e.g. this repository's own
# docs/example_elastic_groundroll.py plots receiver data with limits of
# +/-1e-8) -- silently collapsing both the identity property (loss(x, x) == 0)
# and scale invariance at small-but-nonzero amplitudes. The fix normalises
# each trace by its own max absolute value before computing the norm, which
# has no scale threshold at all. These amplitude scales span 1e+3 down to
# 1e-30 in float64 (and the float32 sweep checks down to the float32-normal
# range), well past where the old fixed-epsilon guard broke.
_AMPLITUDE_SCALES_FLOAT64 = [1e3, 1e0, 1e-3, 1e-6, 1e-8, 1e-15, 1e-22, 1e-30]
_AMPLITUDE_SCALES_FLOAT32 = [1e3, 1e0, 1e-3, 1e-6, 1e-8, 1e-15, 1e-20]


@pytest.mark.parametrize("scale", _AMPLITUDE_SCALES_FLOAT64)
def test_ncc_identity_is_zero_across_amplitude_scales_float64(scale: float) -> None:
    """normalised_cross_correlation(x, x) == 0 to round-off from 1e3 to 1e-30."""
    torch.manual_seed(10)
    x = torch.randn(2, 3, 11, dtype=DTYPE) * scale
    loss = normalised_cross_correlation(x, x, reduction="none")
    assert torch.allclose(loss, torch.zeros_like(loss), atol=1e-10)


@pytest.mark.parametrize("scale", _AMPLITUDE_SCALES_FLOAT64)
def test_ncc_scale_invariance_across_amplitude_scales_float64(scale: float) -> None:
    """normalised_cross_correlation(2x, x) == 0 to round-off from 1e3 to 1e-30."""
    torch.manual_seed(11)
    x = torch.randn(2, 3, 11, dtype=DTYPE) * scale
    loss = normalised_cross_correlation(2 * x, x, reduction="none")
    assert torch.allclose(loss, torch.zeros_like(loss), atol=1e-10)


@pytest.mark.parametrize("scale", _AMPLITUDE_SCALES_FLOAT32)
def test_ncc_identity_is_zero_across_amplitude_scales_float32(scale: float) -> None:
    """normalised_cross_correlation(x, x) == 0 (float32 tolerance) across scales."""
    torch.manual_seed(12)
    x = torch.randn(2, 3, 11, dtype=torch.float32) * scale
    loss = normalised_cross_correlation(x, x, reduction="none")
    assert torch.allclose(loss, torch.zeros_like(loss), atol=1e-5)


@pytest.mark.parametrize("scale", _AMPLITUDE_SCALES_FLOAT64)
def test_envelope_identity_is_zero_across_amplitude_scales(scale: float) -> None:
    """envelope(x, x) == 0 exactly across amplitude scales (no epsilon involved)."""
    torch.manual_seed(13)
    x = torch.randn(2, 3, 11, dtype=DTYPE) * scale
    loss = envelope(x, x, reduction="none")
    assert torch.equal(loss, torch.zeros_like(loss))


# ---------------------------------------------------------------------------
# NCC: zero-trace behaviour
# ---------------------------------------------------------------------------


def test_ncc_zero_pred_trace_gives_documented_loss_and_finite_grad() -> None:
    """An all-zero pred trace gives NCC = 0, loss = 1, with a finite gradient."""
    torch.manual_seed(6)
    pred = torch.zeros(1, 5, dtype=DTYPE, requires_grad=True)
    target = torch.randn(1, 5, dtype=DTYPE, requires_grad=True)
    loss = normalised_cross_correlation(pred, target, reduction="none")
    assert torch.allclose(loss, torch.ones_like(loss))
    loss.sum().backward()
    assert pred.grad is not None
    assert target.grad is not None
    assert torch.isfinite(pred.grad).all()
    assert torch.isfinite(target.grad).all()


def test_ncc_both_traces_zero_gives_documented_loss_and_finite_grad() -> None:
    """Both traces all-zero also gives NCC = 0, loss = 1, with a finite gradient."""
    pred = torch.zeros(1, 5, dtype=DTYPE, requires_grad=True)
    target = torch.zeros(1, 5, dtype=DTYPE, requires_grad=True)
    loss = normalised_cross_correlation(pred, target, reduction="none")
    assert torch.allclose(loss, torch.ones_like(loss))
    loss.sum().backward()
    assert pred.grad is not None
    assert target.grad is not None
    assert torch.isfinite(pred.grad).all()
    assert torch.isfinite(target.grad).all()


# ---------------------------------------------------------------------------
# reduction
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("func", [l2, envelope, normalised_cross_correlation])
def test_reduction_none_shape(func) -> None:
    """reduction='none' returns per-trace values with the time axis removed."""
    torch.manual_seed(7)
    pred = torch.randn(2, 3, 6, dtype=DTYPE)
    target = torch.randn(2, 3, 6, dtype=DTYPE)
    out = func(pred, target, reduction="none")
    assert out.shape == (2, 3)


@pytest.mark.parametrize("func", [l2, envelope, normalised_cross_correlation])
def test_reduction_sum_equals_sum_of_none(func) -> None:
    """reduction='sum' equals the sum of the per-trace ('none') values."""
    torch.manual_seed(8)
    pred = torch.randn(2, 3, 6, dtype=DTYPE)
    target = torch.randn(2, 3, 6, dtype=DTYPE)
    per_trace = func(pred, target, reduction="none")
    total = func(pred, target, reduction="sum")
    assert total.shape == ()
    assert torch.allclose(total, per_trace.sum())


@pytest.mark.parametrize("func", [l2, envelope, normalised_cross_correlation])
def test_reduction_mean_equals_mean_of_none(func) -> None:
    """reduction='mean' (the default) equals the mean of the per-trace values."""
    torch.manual_seed(9)
    pred = torch.randn(2, 3, 6, dtype=DTYPE)
    target = torch.randn(2, 3, 6, dtype=DTYPE)
    per_trace = func(pred, target, reduction="none")
    mean_explicit = func(pred, target, reduction="mean")
    mean_default = func(pred, target)
    assert mean_explicit.shape == ()
    assert torch.allclose(mean_explicit, per_trace.mean())
    assert torch.allclose(mean_default, mean_explicit)


# ---------------------------------------------------------------------------
# validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("func", [l2, envelope, normalised_cross_correlation])
def test_shape_mismatch_raises(func) -> None:
    """Mismatched pred/target shapes raise ValueError naming the shapes."""
    pred = torch.randn(2, 5, dtype=DTYPE)
    target = torch.randn(3, 5, dtype=DTYPE)
    with pytest.raises(ValueError, match=r"pred and target must have the same shape"):
        func(pred, target)


@pytest.mark.parametrize("func", [l2, envelope, normalised_cross_correlation])
def test_zero_dim_raises(func) -> None:
    """A 0-dimensional pred/target (no time axis) raises ValueError."""
    pred = torch.tensor(1.0, dtype=DTYPE)
    target = torch.tensor(1.0, dtype=DTYPE)
    with pytest.raises(ValueError, match=r"at least one dimension"):
        func(pred, target)


@pytest.mark.parametrize("func", [l2, envelope, normalised_cross_correlation])
def test_empty_time_axis_raises_consistently(func) -> None:
    """All misfits reject records with no time samples before reducing."""
    pred = torch.empty(2, 0, dtype=DTYPE)
    target = torch.empty_like(pred)
    with pytest.raises(ValueError, match="at least one time sample"):
        func(pred, target)


@pytest.mark.parametrize("func", [l2, envelope, normalised_cross_correlation])
def test_empty_leading_trace_dimensions_raise_consistently(func) -> None:
    """All misfits reject empty batches before reductions or FFT operations."""
    pred = torch.empty(0, 5, dtype=DTYPE)
    target = torch.empty_like(pred)
    with pytest.raises(ValueError, match="at least one trace"):
        func(pred, target)


@pytest.mark.parametrize("func", [l2, envelope, normalised_cross_correlation])
def test_non_floating_dtype_raises(func) -> None:
    """A non-floating-point pred dtype raises TypeError naming the dtype."""
    pred = torch.randint(0, 10, (2, 5))
    target = torch.randn(2, 5)
    with pytest.raises(TypeError, match=r"pred must be a floating-point tensor"):
        func(pred, target)


@pytest.mark.parametrize("func", [l2, envelope, normalised_cross_correlation])
def test_non_floating_target_dtype_raises(func) -> None:
    """A non-floating-point target dtype raises TypeError naming the dtype."""
    pred = torch.randn(2, 5)
    target = torch.randint(0, 10, (2, 5))
    with pytest.raises(TypeError, match=r"target must be a floating-point tensor"):
        func(pred, target)


@pytest.mark.parametrize("func", [l2, envelope, normalised_cross_correlation])
def test_dtype_mismatch_raises(func) -> None:
    """Mismatched pred/target dtypes raise TypeError naming both dtypes."""
    pred = torch.randn(2, 5, dtype=torch.float32)
    target = torch.randn(2, 5, dtype=torch.float64)
    with pytest.raises(TypeError, match=r"pred and target must have the same dtype"):
        func(pred, target)


@pytest.mark.parametrize("func", [l2, envelope, normalised_cross_correlation])
def test_unknown_reduction_raises(func) -> None:
    """An unrecognised reduction raises ValueError naming the bad value."""
    pred = torch.randn(2, 5, dtype=DTYPE)
    target = torch.randn(2, 5, dtype=DTYPE)
    with pytest.raises(ValueError, match=r"reduction must be one of .*bogus"):
        func(pred, target, reduction="bogus")


# ---------------------------------------------------------------------------
# __all__ / top-level exports
# ---------------------------------------------------------------------------


def test_exported_from_module_all() -> None:
    """The three misfit functions are exactly deepwave.misfits.__all__."""
    import deepwave.misfits as misfits_module

    assert set(misfits_module.__all__) == {
        "envelope",
        "l2",
        "normalised_cross_correlation",
    }


def test_deepwave_misfits_is_importable_and_reachable() -> None:
    """deepwave.misfits is reachable as a deepwave attribute, like wavelets."""
    import deepwave

    assert deepwave.misfits.envelope is envelope
    assert deepwave.misfits.l2 is l2
    assert deepwave.misfits.normalised_cross_correlation is normalised_cross_correlation


# ---------------------------------------------------------------------------
# l2
# ---------------------------------------------------------------------------


def test_l2_is_the_per_trace_sum_of_squared_differences() -> None:
    """l2 sums the squared difference over time, one value per trace."""
    torch.manual_seed(20)
    pred = torch.randn(2, 3, 6, dtype=DTYPE)
    target = torch.randn(2, 3, 6, dtype=DTYPE)
    expected = ((pred - target) ** 2).sum(-1)
    out = l2(pred, target, reduction="none")
    assert out.shape == (2, 3)
    assert torch.equal(out, expected)


def test_l2_sum_equals_mse_loss_sum() -> None:
    """l2's 'sum' reduction is torch's mse_loss(reduction='sum')."""
    torch.manual_seed(21)
    pred = torch.randn(2, 3, 6, dtype=DTYPE)
    target = torch.randn(2, 3, 6, dtype=DTYPE)
    assert torch.allclose(
        l2(pred, target, reduction="sum"),
        torch.nn.functional.mse_loss(pred, target, reduction="sum"),
    )


def test_l2_mean_is_per_trace_not_per_sample() -> None:
    """l2's 'mean' averages over traces, not over samples (unlike mse_loss).

    This is the shape contract shared with the other misfits: the time axis is
    summed away first, so 'mean' is nt times mse_loss's element-wise mean.
    """
    torch.manual_seed(22)
    nt = 6
    pred = torch.randn(2, 3, nt, dtype=DTYPE)
    target = torch.randn(2, 3, nt, dtype=DTYPE)
    assert torch.allclose(
        l2(pred, target, reduction="mean"),
        nt * torch.nn.functional.mse_loss(pred, target, reduction="mean"),
    )


def test_l2_of_identical_data_is_exactly_zero_with_zero_gradient() -> None:
    """l2(x, x) is exactly 0 and its gradient is exactly 0 (no NaN)."""
    torch.manual_seed(25)
    x = torch.randn(2, 5, dtype=DTYPE, requires_grad=True)
    loss = l2(x, x, reduction="mean")
    assert loss.item() == 0.0
    loss.backward()
    assert x.grad is not None
    assert bool((x.grad == 0).all())


def test_l2_gradient_is_twice_the_residual() -> None:
    """d/d(pred) of the per-trace l2 is exactly 2 * (pred - target)."""
    torch.manual_seed(23)
    pred = torch.randn(2, 4, dtype=DTYPE, requires_grad=True)
    target = torch.randn(2, 4, dtype=DTYPE)
    l2(pred, target, reduction="sum").backward()
    assert pred.grad is not None
    assert torch.allclose(pred.grad, 2 * (pred.detach() - target))


def test_l2_exact_analytical_gradient() -> None:
    """Exact closed-form gradient of l2 w.r.t. both pred and target."""
    torch.manual_seed(24)
    pred = torch.randn(2, 3, 7, dtype=DTYPE, requires_grad=True)
    target = torch.randn(2, 3, 7, dtype=DTYPE, requires_grad=True)
    w = torch.randn(2, 3, dtype=DTYPE)
    loss = (l2(pred, target, reduction="none") * w).sum()
    g_p, g_t = torch.autograd.grad(loss, (pred, target))
    diff = pred.detach() - target.detach()
    assert torch.allclose(g_p, 2.0 * w.unsqueeze(-1) * diff, rtol=1e-14, atol=1e-14)
    assert torch.allclose(g_t, -2.0 * w.unsqueeze(-1) * diff, rtol=1e-14, atol=1e-14)


def test_envelope_stride0_subnormal_large_finite_and_higher_order() -> None:
    """envelope() handles stride-0 CPU, float32 subnormals, 1e38, jvp, and HVP."""
    # 1. Stride-0 expanded CPU tensor (crashes oneMKL DFTI without .contiguous())
    base = torch.randn(1, 8, dtype=torch.float32)
    pred_s0 = base.expand(3, 8).detach().requires_grad_(True)
    targ_s0 = (base * 1.1).expand(3, 8).detach()
    loss_s0 = envelope(pred_s0, targ_s0)
    assert torch.isfinite(loss_s0)
    loss_s0.backward()
    assert pred_s0.grad is not None
    assert torch.isfinite(pred_s0.grad).all()

    # 2. Float32 subnormal traces (1e-40) and large finite traces stay finite
    #    with exact 0.0 identity loss on CPU (CUDA parity checked below under
    #    @pytest.mark.gpu). Note: for distinct traces x != y, L2 envelope loss
    #    scales as O(scale^2), so it is mathematically finite up to O(1e18) in
    #    float32, while exact identity envelope(x, x.detach()) == 0.0 with zero
    #    grad holds up to 1e38.
    for scale in (1.0e-40, 1.0e-25, 1.0e18, 1.0e38):
        torch.manual_seed(91)
        x0 = torch.randn(2, 8, dtype=torch.float32) * scale
        y0 = torch.randn(2, 8, dtype=torch.float32) * scale
        xp_id = x0.clone().requires_grad_(True)
        id_loss = envelope(xp_id, x0.detach(), reduction="none")
        assert id_loss.abs().max().item() == 0.0
        (g_id,) = torch.autograd.grad(id_loss.sum(), (xp_id,))
        assert torch.isfinite(g_id).all()
        if scale <= 1.0e18:
            xp = x0.clone().requires_grad_(True)
            val = envelope(xp, y0)
            assert torch.isfinite(val), f"scale={scale} non-finite loss"
            (gx,) = torch.autograd.grad(val, (xp,))
            assert torch.isfinite(gx).all(), f"scale={scale} non-finite grad"

    # 3. create_graph=True HVP (leaf, non-leaf, non-contiguous, and standalone
    #    _HilbertEnvelopeFunc) and torch.func.jvp match pure-eager exactly.
    from deepwave.misfits import (
        _hilbert_envelope_eager,
        _HilbertEnvelopeFunc,
    )

    def _hilbert_weight(
        nt: int, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        w = torch.zeros(nt, dtype=dtype, device=device)
        w[0] = 1
        w[1 : (nt + 1) // 2] = 2
        if nt % 2 == 0:
            w[nt // 2] = 1
        return w

    torch.manual_seed(92)
    p0 = torch.randn(2, 16, dtype=DTYPE)
    t0 = torch.randn(2, 16, dtype=DTYPE)
    v0 = torch.randn_like(p0)
    w_ref = _hilbert_weight(16, p0.device, p0.dtype)

    def _eager_env_loss(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        w = _hilbert_weight(x.shape[-1], x.device, x.dtype)
        return (
            (_hilbert_envelope_eager(x, w) - _hilbert_envelope_eager(y, w))
            .square()
            .mean()
        )

    # 3a. Leaf input HVP on envelope() matches pure-eager (includes d^2 env / dx^2)
    p_a = p0.clone().requires_grad_(True)
    p_e = p0.clone().requires_grad_(True)
    (g_a,) = torch.autograd.grad(envelope(p_a, t0), (p_a,), create_graph=True)
    (g_e,) = torch.autograd.grad(_eager_env_loss(p_e, t0), (p_e,), create_graph=True)
    (hvp_a,) = torch.autograd.grad((g_a * v0).sum(), (p_a,))
    (hvp_e,) = torch.autograd.grad((g_e * v0).sum(), (p_e,))
    assert torch.allclose(hvp_a, hvp_e, rtol=1e-12, atol=1e-12)

    # 3b. Non-leaf and non-contiguous input HVP
    p_nl_a = p0.clone().requires_grad_(True)
    p_nl_e = p0.clone().requires_grad_(True)
    x_nl_a = (p_nl_a * 1.7 + 0.3)[:, ::2]
    x_nl_e = (p_nl_e * 1.7 + 0.3)[:, ::2]
    t_nc = t0[:, ::2]
    (gnl_a,) = torch.autograd.grad(envelope(x_nl_a, t_nc), (p_nl_a,), create_graph=True)
    (gnl_e,) = torch.autograd.grad(
        _eager_env_loss(x_nl_e, t_nc), (p_nl_e,), create_graph=True
    )
    (hnl_a,) = torch.autograd.grad((gnl_a * v0).sum(), (p_nl_a,))
    (hnl_e,) = torch.autograd.grad((gnl_e * v0).sum(), (p_nl_e,))
    assert torch.allclose(hnl_a, hnl_e, rtol=1e-12, atol=1e-12)

    # 3c. Standalone _HilbertEnvelopeFunc.apply double backward
    p_f = p0.clone().requires_grad_(True)
    p_fe = p0.clone().requires_grad_(True)
    gw = torch.randn_like(p0)
    (gf_a,) = torch.autograd.grad(
        (_HilbertEnvelopeFunc.apply(p_f, w_ref) * gw).sum(), (p_f,), create_graph=True
    )
    (gf_e,) = torch.autograd.grad(
        (_hilbert_envelope_eager(p_fe, w_ref) * gw).sum(), (p_fe,), create_graph=True
    )
    (hf_a,) = torch.autograd.grad((gf_a * v0).sum(), (p_f,))
    (hf_e,) = torch.autograd.grad((gf_e * v0).sum(), (p_fe,))
    assert torch.allclose(hf_a, hf_e, rtol=1e-12, atol=1e-12)
    assert float(hf_e.abs().max().item()) > 0.0

    # 3d. torch.func.jvp tangent matches pure-eager JVP
    prim_a, tang_a = torch.func.jvp(lambda x: envelope(x, t0), (p0,), (v0,))
    prim_e, tang_e = torch.func.jvp(lambda x: _eager_env_loss(x, t0), (p0,), (v0,))
    assert torch.allclose(prim_a, prim_e, rtol=1e-12, atol=1e-12)
    assert torch.allclose(tang_a, tang_e, rtol=1e-12, atol=1e-12)


@pytest.mark.gpu
def test_envelope_extreme_scales_cuda_matches_cpu() -> None:
    """CUDA envelope() matches CPU across float32 subnormal and 1e38 scales."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    for scale in (1.0e-40, 1.0e-25, 1.0e18, 1.0e38):
        torch.manual_seed(91)
        x0 = torch.randn(2, 8, dtype=torch.float32) * scale
        y0 = torch.randn(2, 8, dtype=torch.float32) * scale
        xg_id = x0.cuda().requires_grad_(True)
        id_loss = envelope(xg_id, x0.cuda().detach(), reduction="none")
        assert id_loss.abs().max().item() == 0.0
        (g_id,) = torch.autograd.grad(id_loss.sum(), (xg_id,))
        assert torch.isfinite(g_id).all()
        if scale <= 1.0e18:
            xc = x0.clone().requires_grad_(True)
            xg = x0.cuda().requires_grad_(True)
            (g_cpu,) = torch.autograd.grad(envelope(xc, y0), (xc,))
            (g_gpu,) = torch.autograd.grad(envelope(xg, y0.cuda()), (xg,))
            assert torch.allclose(g_gpu.cpu(), g_cpu, rtol=1e-4, atol=1e-35)


@pytest.mark.gpu
def test_all_misfits_cuda_matches_cpu() -> None:
    """l2, envelope, and normalised_cross_correlation match CPU on CUDA."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.manual_seed(95)
    p_cpu = torch.randn(3, 4, 16, dtype=DTYPE)
    t_cpu = torch.randn(3, 4, 16, dtype=DTYPE)
    for fn in (l2, envelope, normalised_cross_correlation):
        pc = p_cpu.clone().requires_grad_(True)
        tc = t_cpu.clone().requires_grad_(True)
        lc = fn(pc, tc)
        gpc, gtc = torch.autograd.grad(lc, (pc, tc))

        pg = p_cpu.cuda().requires_grad_(True)
        tg = t_cpu.cuda().requires_grad_(True)
        lg = fn(pg, tg)
        gpg, gtg = torch.autograd.grad(lg, (pg, tg))

        assert torch.allclose(lg.cpu(), lc, rtol=1e-11, atol=1e-11)
        assert torch.allclose(gpg.cpu(), gpc, rtol=1e-11, atol=1e-11)
        assert torch.allclose(gtg.cpu(), gtc, rtol=1e-11, atol=1e-11)


# ---------------------------------------------------------------------------
# the Reduction annotation
# ---------------------------------------------------------------------------


def test_reduction_is_annotated_with_the_reduction_literal() -> None:
    """Every misfit annotates reduction as Reduction, keyword-only."""
    import inspect
    import typing

    import deepwave

    for func in (l2, envelope, normalised_cross_correlation):
        hints = typing.get_type_hints(func)
        assert hints["reduction"] == deepwave.Reduction, func.__name__
        parameter = inspect.signature(func).parameters["reduction"]
        assert parameter.kind is inspect.Parameter.KEYWORD_ONLY, func.__name__
        assert parameter.default == "mean", func.__name__


def test_runtime_reductions_are_single_sourced_from_the_literal() -> None:
    """_REDUCTIONS is derived from the Reduction Literal, not written twice."""
    import typing

    import deepwave
    import deepwave.misfits as misfits_module

    assert typing.get_args(deepwave.Reduction) == misfits_module._REDUCTIONS
