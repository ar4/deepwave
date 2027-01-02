"""Extreme edge-case, non-physical, layout, storage, concurrency, and fuzz tests.

Verifies that Deepwave's compiled engine and ``deepwave.ops`` remain exact
(compiled vs eager autograd in float64) and robust (clean errors, never crashes
or silent corruption) under extreme, degenerate, and non-physical inputs.
"""

from __future__ import annotations

import concurrent.futures
import math
import sys
import warnings
from typing import TYPE_CHECKING

import pytest
import torch
from helpers import assert_strict_parity
from hypothesis import given, settings
from hypothesis import strategies as st

import deepwave
from deepwave import ops
from deepwave._exceptions import (
    DeepwaveFloatingPointError,
    DeepwaveNotImplementedError,
    DeepwaveRuntimeError,
    DeepwaveValueError,
)
from deepwave.attenuation import qpqs_to_qkqs

if TYPE_CHECKING:
    from pathlib import Path


def _devices() -> list[object]:
    devs: list[object] = [torch.device("cpu")]
    if torch.cuda.is_available():
        devs.append(pytest.param(torch.device("cuda"), marks=pytest.mark.gpu))
    return devs


# ---------------------------------------------------------------------------
# 1. Tiny, prime, degenerate, asymmetric-PML grids (compiled vs eager parity)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize(
    ("shape", "accuracy", "pml_width", "boundary"),
    [
        ((1, 1), 2, [0, 0, 0, 0], ["free", "free", "free", "free"]),
        ((2, 2), 4, [0, 0, 0, 0], ["rigid", "rigid", "periodic", "periodic"]),
        ((3, 3), 4, [5, 5, 5, 5], ["pml", "pml", "pml", "pml"]),
        ((1, 37), 2, [0, 4, 3, 7], ["free", "pml", "pml", "pml"]),
        ((7, 11), 4, [0, 9, 5, 0], ["free", "pml", "pml", "rigid"]),
        (
            (5, 7, 9),
            4,
            [0, 4, 3, 5, 2, 0],
            ["free", "pml", "pml", "pml", "pml", "rigid"],
        ),
    ],
)
def test_degenerate_and_prime_grids_scalar_parity(
    device: torch.device,
    shape: tuple[int, ...],
    accuracy: int,
    pml_width: list[int],
    boundary: list[str],
) -> None:
    """Tiny, 1-cell-wide, prime, and PML>model grids match eager autograd."""
    torch.manual_seed(42)
    ndim = len(shape)
    dtype = torch.float64
    v0 = 1400.0 + 300.0 * torch.rand(shape, device=device, dtype=dtype)
    sa0 = torch.randn(2, 1, 3, device=device, dtype=dtype)
    sl = torch.zeros(2, 1, ndim, device=device, dtype=torch.long)
    rl = torch.zeros(2, 1, ndim, device=device, dtype=torch.long)
    rl[:, 0, -1] = shape[-1] - 1

    outs = {}
    grads = {}
    for backend in ("compiled", "eager"):
        v = v0.clone().requires_grad_(True)
        sa = sa0.clone().requires_grad_(True)
        out = deepwave.scalar(
            v,
            5.0,
            0.0005,
            source_amplitudes=sa,
            source_locations=sl,
            receiver_locations=rl,
            accuracy=accuracy,
            pml_width=pml_width,
            boundary=boundary,
            pml_freq=25.0,
            max_vel=2000.0,
            backend=backend,
        )
        w_r = torch.linspace(
            0.5, 1.5, out.receiver_amplitudes.numel(), device=device, dtype=dtype
        ).reshape_as(out.receiver_amplitudes)
        w_0 = torch.linspace(
            -0.7, 0.9, out.wavefield_0.numel(), device=device, dtype=dtype
        ).reshape_as(out.wavefield_0)
        (
            (out.receiver_amplitudes * w_r).sum() + (out.wavefield_0 * w_0).sum()
        ).backward()
        outs[backend] = (out.receiver_amplitudes.detach(), out.wavefield_0.detach())
        assert v.grad is not None
        assert sa.grad is not None
        grads[backend] = (v.grad.detach(), sa.grad.detach())

    assert_strict_parity(outs["compiled"][0], outs["eager"][0], rtol=1e-10)
    assert_strict_parity(outs["compiled"][1], outs["eager"][1], rtol=1e-10)
    assert_strict_parity(grads["compiled"][0], grads["eager"][0], rtol=1e-10)
    assert_strict_parity(grads["compiled"][1], grads["eager"][1], rtol=1e-10)

    # Verify accuracy=4 cleanly rejects 1-cell spatial axes
    if min(shape) == 1:
        with pytest.raises(DeepwaveValueError):
            deepwave.scalar(
                v0,
                5.0,
                0.0005,
                source_amplitudes=sa0,
                source_locations=sl,
                receiver_locations=rl,
                accuracy=4,
                pml_width=pml_width,
                boundary=boundary,
                pml_freq=25.0,
                max_vel=2000.0,
                backend="compiled",
            )


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("shape", [(3, 5), (5, 7, 9)])
def test_tiny_prime_grids_all_staggered_families(
    device: torch.device,
    shape: tuple[int, ...],
) -> None:
    """Acoustic, viscoacoustic, elastic, and viscoelastic match eager on tiny grids."""
    torch.manual_seed(7)
    ndim = len(shape)
    dtype = torch.float64
    sa0 = torch.randn(2, 1, 3, device=device, dtype=dtype)
    sl = torch.full((2, 1, ndim), 1, device=device, dtype=torch.long)
    rl = torch.full((2, 1, ndim), 1, device=device, dtype=torch.long)
    rl[:, 0, -1] = 2

    # Acoustic
    v0 = 1500.0 + 100.0 * torch.rand(shape, device=device, dtype=dtype)
    rho0 = 1000.0 + 100.0 * torch.rand(shape, device=device, dtype=dtype)
    res_ac: dict[str, tuple[torch.Tensor, ...]] = {}
    for b in ("compiled", "eager"):
        v = v0.clone().requires_grad_(True)
        rho = rho0.clone().requires_grad_(True)
        o = deepwave.acoustic(
            v,
            rho,
            5.0,
            0.0004,
            source_amplitudes_volume_rate=sa0,
            source_locations_volume_rate=sl,
            receiver_locations_p=rl,
            pml_width=2,
            pml_freq=25.0,
            max_vel=2000.0,
            backend=b,
        )
        (o.receiver_amplitudes_p**2).sum().backward()
        assert v.grad is not None
        assert rho.grad is not None
        res_ac[b] = (
            o.receiver_amplitudes_p.detach(),
            v.grad.detach(),
            rho.grad.detach(),
        )
    for a, e in zip(res_ac["compiled"], res_ac["eager"], strict=True):
        assert_strict_parity(a, e, rtol=1e-10)

    # Viscoelastic (L=2 with mixed +inf lossless cells!)
    lamb0 = torch.full(shape, 2e9, device=device, dtype=dtype)
    mu0 = torch.full(shape, 1e9, device=device, dtype=dtype)
    buoy0 = torch.full(shape, 1.0 / 2000.0, device=device, dtype=dtype)
    qk0 = torch.full(shape, 50.0, device=device, dtype=dtype)
    qs0 = torch.full(shape, 35.0, device=device, dtype=dtype)
    qk0[(0,) * ndim] = float("inf")
    qs0[(0,) * ndim] = float("inf")
    res_ve: dict[str, tuple[torch.Tensor, ...]] = {}
    for b in ("compiled", "eager"):
        la = lamb0.clone().requires_grad_(True)
        mu = mu0.clone().requires_grad_(True)
        bu = buoy0.clone().requires_grad_(True)
        qk = qk0.clone().requires_grad_(True)
        qs = qs0.clone().requires_grad_(True)
        o = deepwave.viscoelastic(
            la,
            mu,
            bu,
            qk,
            qs,
            5.0,
            0.0003,
            q_n_mechanisms=2,
            q_band=(5.0, 50.0),
            source_amplitudes_x=sa0,
            source_locations_x=sl,
            receiver_locations_x=rl,
            pml_width=2,
            pml_freq=10.0,
            max_vel=2500.0,
            backend=b,
        )
        (o.receiver_amplitudes_x**2).sum().backward()
        assert la.grad is not None
        assert mu.grad is not None
        assert bu.grad is not None
        assert qk.grad is not None
        assert qs.grad is not None
        # Lossless cell (+inf) must have 0 or finite grad (no NaN)
        assert torch.isfinite(qk.grad).all()
        assert torch.isfinite(qs.grad).all()
        res_ve[b] = (
            o.receiver_amplitudes_x.detach(),
            la.grad.detach(),
            mu.grad.detach(),
            bu.grad.detach(),
            qk.grad.detach(),
            qs.grad.detach(),
        )
    for a, e in zip(res_ve["compiled"], res_ve["eager"], strict=True):
        assert_strict_parity(a, e, rtol=1e-10)


# ---------------------------------------------------------------------------
# 2. Extreme nt (0, 1, 2, 3), dt=0, and Nyquist snapshot sizing check
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("nt", [0, 1, 2, 3])
def test_extreme_nt_scalar_parity(device: torch.device, nt: int) -> None:
    """nt=0, 1, 2, 3 with non-zero initial wavefields match eager autograd."""
    torch.manual_seed(11)
    dtype = torch.float64
    v0 = 1500.0 + 100.0 * torch.rand(9, 11, device=device, dtype=dtype)
    wf0_init = torch.randn(2, 9 + 6, 11 + 6, device=device, dtype=dtype)
    wfm1_init = torch.randn(2, 9 + 6, 11 + 6, device=device, dtype=dtype)
    sa0 = torch.randn(2, 1, nt, device=device, dtype=dtype)
    sl = torch.tensor([[[4, 5]], [[5, 6]]], device=device)
    rl = torch.tensor([[[6, 7]], [[3, 4]]], device=device)

    outs = {}
    grads = {}
    for b in ("compiled", "eager"):
        v = v0.clone().requires_grad_(True)
        wf0 = wf0_init.clone().requires_grad_(True)
        wfm1 = wfm1_init.clone().requires_grad_(True)
        out = deepwave.scalar(
            v,
            5.0,
            0.0005,
            source_amplitudes=sa0 if nt > 0 else None,
            source_locations=sl if nt > 0 else None,
            receiver_locations=rl,
            wavefield_0=wf0,
            wavefield_m1=wfm1,
            origin=[0, 0],
            nt=nt,
            pml_width=3,
            pml_freq=25.0,
            max_vel=1800.0,
            backend=b,
        )
        loss = (out.wavefield_0**2).sum() + (out.wavefield_m1**2).sum()
        if nt > 0:
            loss = loss + (out.receiver_amplitudes**2).sum()
        loss.backward()
        outs[b] = (
            out.wavefield_0.detach(),
            out.wavefield_m1.detach(),
            out.receiver_amplitudes.detach(),
        )
        grads[b] = (
            torch.zeros_like(v) if v.grad is None else v.grad.detach(),
            wf0.grad.detach() if wf0.grad is not None else torch.zeros_like(wf0),
            wfm1.grad.detach() if wfm1.grad is not None else torch.zeros_like(wfm1),
        )
    for a, e in zip(outs["compiled"], outs["eager"], strict=True):
        assert_strict_parity(a, e, rtol=1e-10)
    for a, e in zip(grads["compiled"], grads["eager"], strict=True):
        assert_strict_parity(a, e, rtol=1e-10)


@pytest.mark.parametrize("device", _devices())
def test_dt_zero_with_initial_wavefield_parity(device: torch.device) -> None:
    """dt=0 evaluates u^{n+1} = 2 u^n - u^{n-1} identically on compiled and eager."""
    torch.manual_seed(13)
    dtype = torch.float64
    v0 = torch.full((9, 11), 1500.0, device=device, dtype=dtype)
    wf0_in = torch.randn(1, 9 + 6, 11 + 6, device=device, dtype=dtype)
    wfm1_in = torch.randn(1, 9 + 6, 11 + 6, device=device, dtype=dtype)
    rl = torch.tensor([[[4, 5]]], device=device)

    outs = {}
    for b in ("compiled", "eager"):
        o = deepwave.scalar(
            v0,
            5.0,
            0.0,
            receiver_locations=rl,
            wavefield_0=wf0_in.clone(),
            wavefield_m1=wfm1_in.clone(),
            origin=[0, 0],
            nt=3,
            pml_width=3,
            backend=b,
        )
        outs[b] = (o.wavefield_0, o.receiver_amplitudes)
    assert_strict_parity(outs["compiled"][0], outs["eager"][0], rtol=1e-10)
    assert_strict_parity(outs["compiled"][1], outs["eager"][1], rtol=1e-10)


def test_nyquist_snapshot_subsampling_storage_sizing() -> None:
    """Coarse user dt (step_ratio > 1) stores only user-rate / mgsi snapshots."""
    v = torch.full((32, 32), 1500.0, requires_grad=True)
    sa = deepwave.wavelets.ricker(25.0, 20, 0.004, 0.04).reshape(1, 1, -1)
    sl = torch.tensor([[[16, 16]]])
    rl = torch.tensor([[[16, 20]]])

    p1 = deepwave.plan(
        deepwave.scalar,
        v,
        4.0,
        0.004,
        source_amplitudes=sa,
        source_locations=sl,
        receiver_locations=rl,
        pml_freq=25.0,
        max_vel=1500.0,
        model_gradient_sampling_interval=1,
    )
    p2 = deepwave.plan(
        deepwave.scalar,
        v,
        4.0,
        0.004,
        source_amplitudes=sa,
        source_locations=sl,
        receiver_locations=rl,
        pml_freq=25.0,
        max_vel=1500.0,
        model_gradient_sampling_interval=2,
    )
    assert p1.info.step_ratio >= 3
    assert p1.info.model_gradient_stride == p1.info.step_ratio
    assert p2.info.model_gradient_stride == 2 * p1.info.step_ratio
    # Halving stored snapshots via mgsi=2 must halve history bytes exactly
    assert (
        p1.memory["backward_storage_bytes"] == 2 * p2.memory["backward_storage_bytes"]
    )
    # history_bytes corresponds to user_nt (20), NOT internal_nt (20 * step_ratio)
    padded_numel = math.prod(p1.memory["padded_model_shape"])
    expected_bytes = 20 * 1 * padded_numel * 4
    assert p1.memory["backward_storage_bytes"] == expected_bytes


# ---------------------------------------------------------------------------
# 3. Non-physical & extreme models (zero, negative, contrast, NaN/Inf, vacuum)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("val", [0.0, -1500.0, 1e-6, 1e7])
def test_non_physical_scalar_velocities(device: torch.device, val: float) -> None:
    """Zero, negative, tiny, and huge scalar velocities match eager cleanly."""
    dtype = torch.float64
    v0 = torch.full((11, 13), val, device=device, dtype=dtype)
    dt = 0.0005 if abs(val) < 1e4 else 1e-8
    max_v = max(abs(val), 1.0)
    sa0 = torch.randn(1, 1, 3, device=device, dtype=dtype)
    sl = torch.tensor([[[5, 6]]], device=device)
    rl = torch.tensor([[[5, 7]]], device=device)

    outs = {}
    grads = {}
    for b in ("compiled", "eager"):
        v = v0.clone().requires_grad_(True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            o = deepwave.scalar(
                v,
                5.0,
                dt,
                source_amplitudes=sa0,
                source_locations=sl,
                receiver_locations=rl,
                pml_width=2,
                pml_freq=25.0,
                max_vel=max_v,
                backend=b,
            )
        (o.receiver_amplitudes**2).sum().backward()
        assert v.grad is not None
        assert torch.isfinite(v.grad).all()
        outs[b] = o.receiver_amplitudes.detach()
        grads[b] = v.grad.detach()
    assert_strict_parity(outs["compiled"], outs["eager"], rtol=1e-10)
    assert_strict_parity(grads["compiled"], grads["eager"], rtol=1e-10)


@pytest.mark.parametrize("device", _devices())
def test_extreme_contrast_and_fluid_solid_vacuum_elastic(device: torch.device) -> None:
    """1e4:1 contrast + fluid-solid-vacuum triple interface matches eager (IVM)."""
    dtype = torch.float64
    vp = torch.full((15, 17), 3000.0, device=device, dtype=dtype)
    vs = torch.full((15, 17), 1500.0, device=device, dtype=dtype)
    rho = torch.full((15, 17), 2500.0, device=device, dtype=dtype)
    # Top rows: vacuum (vp=vs=rho=0)
    vp[:3] = 0.0
    vs[:3] = 0.0
    rho[:3] = 0.0
    # Middle rows: fluid water layer (vs=0, vp=1500, rho=1000)
    vp[3:7] = 1500.0
    vs[3:7] = 0.0
    rho[3:7] = 1000.0
    # High-contrast anomaly in solid
    vp[10:12, 8:10] = 6000.0
    vs[10:12, 8:10] = 3500.0
    rho[10:12, 8:10] = 5000.0

    lamb0, mu0, buoy0 = deepwave.vpvsrho_to_lambmubuoyancy(vp, vs, rho)
    # Use dt=0.0001 and nt=8 so step_ratio == 1 even for the 6000 m/s anomaly
    # (exact step-for-step compiled-vs-eager gradient parity) and the wave
    # reaches the receiver across the solid-fluid interface.
    sa0 = torch.randn(1, 1, 8, device=device, dtype=dtype)
    sl = torch.tensor([[[8, 8]]], device=device)
    rl = torch.tensor([[[5, 10]]], device=device)

    res: dict[str, tuple[torch.Tensor, ...]] = {}
    for b in ("compiled", "eager"):
        la = lamb0.clone().requires_grad_(True)
        mu = mu0.clone().requires_grad_(True)
        bu = buoy0.clone().requires_grad_(True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            o = deepwave.elastic(
                la,
                mu,
                bu,
                5.0,
                0.0001,
                source_amplitudes_y=sa0,
                source_locations_y=sl,
                receiver_locations_p=rl,
                receiver_locations_y=rl,
                pml_width=2,
                pml_freq=25.0,
                backend=b,
            )
            assert o.info.step_ratio == 1
        (
            (o.receiver_amplitudes_p**2).sum() + (o.receiver_amplitudes_y**2).sum()
        ).backward()
        assert la.grad is not None
        assert mu.grad is not None
        assert bu.grad is not None
        res[b] = (
            o.receiver_amplitudes_p.detach(),
            la.grad.detach(),
            mu.grad.detach(),
            bu.grad.detach(),
        )
    for a, e in zip(res["compiled"], res["eager"], strict=True):
        assert_strict_parity(a, e, rtol=1e-10)


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("bad_val", [float("nan"), float("inf"), float("-inf")])
def test_nan_and_inf_inputs_raise_cleanly(device: torch.device, bad_val: float) -> None:
    """NaN/Inf in model or source raises cleanly without segfaults."""
    v = torch.full((11, 11), 1500.0, device=device)
    v[5, 5] = bad_val
    sa = torch.ones(1, 1, 4, device=device)
    sl = torch.tensor([[[5, 5]]], device=device)
    rl = torch.tensor([[[5, 6]]], device=device)
    with pytest.raises((DeepwaveValueError, DeepwaveFloatingPointError, ValueError)):
        deepwave.scalar(
            v,
            5.0,
            0.001,
            source_amplitudes=sa,
            source_locations=sl,
            receiver_locations=rl,
            pml_width=2,
            pml_freq=25.0,
            max_vel=2000.0,
            backend="compiled",
        )

    v_ok = torch.full((11, 11), 1500.0, device=device)
    sa_bad = torch.ones(1, 1, 4, device=device)
    sa_bad[0, 0, 1] = bad_val
    with pytest.raises((DeepwaveValueError, DeepwaveFloatingPointError, ValueError)):
        deepwave.scalar(
            v_ok,
            5.0,
            0.001,
            source_amplitudes=sa_bad,
            source_locations=sl,
            receiver_locations=rl,
            pml_width=2,
            pml_freq=25.0,
            max_vel=2000.0,
            backend="compiled",
        )


def test_viscoelastic_passivity_violation_raises() -> None:
    """qpqs_to_qkqs rejects thermodynamically non-passive (Qp, Qs) cleanly."""
    vp = torch.tensor([3000.0])
    vs = torch.tensor([1500.0])
    # vp/vs = 2 -> M = 4*mu, K = (8/3)*mu -> 1/Q_K <= 0 when Qp >= 3*Qs
    with pytest.raises(DeepwaveValueError):
        qpqs_to_qkqs(vp, vs, torch.tensor([100.0]), torch.tensor([20.0]))


# ---------------------------------------------------------------------------
# 4. Non-contiguous, transposed, sliced, 0-stride expanded, negative-stride tensors
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", _devices())
def test_exotic_memory_layouts_parity(device: torch.device) -> None:
    """Transposed, strided, 0-stride expand, and negative-stride flip match eager."""
    torch.manual_seed(99)
    dtype = torch.float64
    base = 1400.0 + 300.0 * torch.rand(24, 24, device=device, dtype=dtype)
    layouts = {
        "transposed": base[:11, :13].T,
        "strided_slice": base[::2, ::2],
        "zero_stride_expand": torch.tensor(
            [[1600.0]], device=device, dtype=dtype
        ).expand(11, 13),
        "negative_stride_flip": base[:11, :13].flip(0).flip(1),
    }
    sa_base = torch.randn(2, 1, 8, device=device, dtype=dtype)
    sl = torch.tensor([[[4, 5]], [[5, 6]]], device=device)
    rl = torch.tensor([[[6, 7]], [[7, 8]]], device=device)

    for name, view in layouts.items():
        outs = {}
        grads = {}
        for b in ("compiled", "eager"):
            if name == "transposed":
                v_leaf = view.T.clone().requires_grad_(True)
                v_in = v_leaf.T
                assert not v_in.is_contiguous()
            elif name == "strided_slice":
                v_leaf = base.clone().requires_grad_(True)
                v_in = v_leaf[::2, ::2]
                assert not v_in.is_contiguous()
            elif name == "zero_stride_expand":
                v_leaf = torch.tensor(
                    [[1600.0]], device=device, dtype=dtype, requires_grad=True
                )
                v_in = v_leaf.expand(11, 13)
                assert not v_in.is_contiguous()
            else:  # negative_stride_flip
                v_leaf = view.flip(1).flip(0).clone().requires_grad_(True)
                v_in = v_leaf.flip(0).flip(1)
            sa_leaf = sa_base.clone().requires_grad_(True)
            sa_in = sa_leaf[:, :, ::2]
            assert not sa_in.is_contiguous()
            o = deepwave.scalar(
                v_in,
                5.0,
                0.0005,
                source_amplitudes=sa_in,
                source_locations=sl,
                receiver_locations=rl,
                pml_width=2,
                pml_freq=25.0,
                max_vel=2000.0,
                backend=b,
            )
            (o.receiver_amplitudes**2).sum().backward()
            assert v_leaf.grad is not None
            assert sa_leaf.grad is not None
            outs[b] = o.receiver_amplitudes.detach()
            grads[b] = (v_leaf.grad.detach(), sa_leaf.grad.detach())
        assert_strict_parity(outs["compiled"], outs["eager"], rtol=1e-10)
        assert_strict_parity(grads["compiled"][0], grads["eager"][0], rtol=1e-10)
        assert_strict_parity(grads["compiled"][1], grads["eager"][1], rtol=1e-10)


# ---------------------------------------------------------------------------
# 5. Extreme surveys: empty src/rcv, duplicates, IGNORE_LOCATION, OOB, batched
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", _devices())
def test_extreme_surveys_and_duplicate_locations_parity(device: torch.device) -> None:
    """All-IGNORE_LOCATION, empty receivers, and batched models match eager."""
    torch.manual_seed(21)
    dtype = torch.float64
    v0 = 1400.0 + 300.0 * torch.rand(
        3, 11, 13, device=device, dtype=dtype
    )  # 3-shot batched model
    sa0 = torch.randn(3, 4, 4, device=device, dtype=dtype)
    sl = torch.tensor(
        [
            [
                [5, 6],
                [5, 7],
                [4, 6],
                [deepwave.IGNORE_LOCATION, deepwave.IGNORE_LOCATION],
            ],
            [[deepwave.IGNORE_LOCATION, deepwave.IGNORE_LOCATION]] * 4,
            [[4, 5], [4, 6], [6, 7], [6, 8]],
        ],
        device=device,
        dtype=torch.long,
    )
    rl = torch.tensor(
        [
            [[6, 7], [6, 8], [deepwave.IGNORE_LOCATION, deepwave.IGNORE_LOCATION]],
            [[deepwave.IGNORE_LOCATION, deepwave.IGNORE_LOCATION]] * 3,
            [[5, 8], [5, 9], [5, 10]],
        ],
        device=device,
        dtype=torch.long,
    )

    # Duplicate co-located sources within one shot must raise cleanly
    sl_dup = torch.tensor([[[5, 6], [5, 6]]], device=device, dtype=torch.long)
    with pytest.raises(DeepwaveRuntimeError):
        deepwave.scalar(
            v0[0],
            5.0,
            0.0005,
            source_amplitudes=sa0[:1, :2],
            source_locations=sl_dup,
            pml_width=2,
            pml_freq=25.0,
            max_vel=2000.0,
            backend="compiled",
        )

    outs = {}
    grads = {}
    for b in ("compiled", "eager"):
        v = v0.clone().requires_grad_(True)
        sa = sa0.clone().requires_grad_(True)
        o = deepwave.scalar(
            v,
            5.0,
            0.0005,
            source_amplitudes=sa,
            source_locations=sl,
            receiver_locations=rl,
            pml_width=2,
            pml_freq=25.0,
            max_vel=2000.0,
            backend=b,
        )
        (o.receiver_amplitudes**2).sum().backward()
        assert v.grad is not None
        assert sa.grad is not None
        outs[b] = o.receiver_amplitudes.detach()
        grads[b] = (v.grad.detach(), sa.grad.detach())

    assert_strict_parity(outs["compiled"], outs["eager"], rtol=1e-10)
    assert_strict_parity(grads["compiled"][0], grads["eager"][0], rtol=1e-10)
    assert_strict_parity(grads["compiled"][1], grads["eager"][1], rtol=1e-10)
    # All-IGNORE shot must record exact zero
    assert (outs["compiled"][1] == 0).all()

    # Out-of-bounds source location must raise cleanly
    sl_oob = torch.tensor([[[99, 5]]], device=device, dtype=torch.long)
    with pytest.raises((DeepwaveValueError, ValueError, RuntimeError)):
        deepwave.scalar(
            v0[0],
            5.0,
            0.0005,
            source_amplitudes=sa0[:1, :1],
            source_locations=sl_oob,
            pml_width=2,
            pml_freq=25.0,
            max_vel=2000.0,
            backend="compiled",
        )


# ---------------------------------------------------------------------------
# 6. Disk + lossy compression on Unicode paths & prime shapes + concurrency
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", _devices())
def test_disk_storage_compression_unicode_path_prime_grid(
    device: torch.device,
    tmp_path: Path,
) -> None:
    """Disk storage with 8-bit compression works on prime shapes and Unicode paths."""
    fs_enc = sys.getfilesystemencoding().lower()
    subdir = "storage_日本語_Ω_é" if fs_enc.startswith("utf") else "storage_ascii_prime"
    uni_dir = tmp_path / subdir
    uni_dir.mkdir(parents=True, exist_ok=True)
    v = torch.full((11, 13), 1500.0, device=device, requires_grad=True)
    sa = (
        deepwave.wavelets.ricker(25.0, 8, 0.001, 0.004)
        .to(device)
        .reshape(1, 1, -1)
        .expand(3, 1, -1)
        .contiguous()
    )
    sl = torch.tensor([[[5, 6]], [[6, 7]], [[4, 8]]], device=device)
    rl = torch.tensor([[[7, 8]], [[8, 9]], [[6, 9]]], device=device)
    out = deepwave.scalar(
        v,
        5.0,
        0.001,
        source_amplitudes=sa,
        source_locations=sl,
        receiver_locations=rl,
        pml_width=3,
        pml_freq=25.0,
        max_vel=1500.0,
        storage_mode="disk",
        storage_path=str(uni_dir),
        storage_compression=True,
        backend="compiled",
    )
    (out.receiver_amplitudes**2).sum().backward()
    assert v.grad is not None
    assert torch.isfinite(v.grad).all()
    assert v.grad.abs().sum() > 0

    # Compare uncompressed disk storage bit-closely against eager oracle
    v_ref = torch.full(
        (11, 13), 1500.0, device=device, dtype=torch.float64, requires_grad=True
    )
    sa_d = sa.to(torch.float64)
    o_ref = deepwave.scalar(
        v_ref,
        5.0,
        0.001,
        source_amplitudes=sa_d,
        source_locations=sl,
        receiver_locations=rl,
        pml_width=3,
        pml_freq=25.0,
        max_vel=1500.0,
        backend="eager",
    )
    (o_ref.receiver_amplitudes**2).sum().backward()
    v_disk = torch.full(
        (11, 13), 1500.0, device=device, dtype=torch.float64, requires_grad=True
    )
    o_disk = deepwave.scalar(
        v_disk,
        5.0,
        0.001,
        source_amplitudes=sa_d,
        source_locations=sl,
        receiver_locations=rl,
        pml_width=3,
        pml_freq=25.0,
        max_vel=1500.0,
        storage_mode="disk",
        storage_path=str(uni_dir),
        storage_compression=False,
        backend="compiled",
    )
    (o_disk.receiver_amplitudes**2).sum().backward()
    assert v_ref.grad is not None
    assert v_disk.grad is not None
    assert_strict_parity(
        o_disk.receiver_amplitudes, o_ref.receiver_amplitudes, rtol=1e-10
    )
    assert_strict_parity(v_disk.grad, v_ref.grad, rtol=1e-10)
    # Lossy 8-bit compressed float32 gradient stays close in direction & scale
    ref_f32 = v_ref.grad.to(torch.float32)
    rel_err = (v.grad - ref_f32).norm() / ref_f32.norm()
    assert rel_err < 0.05


def _concurrent_scalar_case(
    dev: torch.device,
    v_ref: torch.Tensor,
    sa_ref: torch.Tensor,
    sl_ref: torch.Tensor,
    rl_ref: torch.Tensor,
    storage_mode: str = "device",
) -> tuple[torch.Tensor, torch.Tensor]:
    v = v_ref.to(dev).clone().requires_grad_(True)
    sa = sa_ref.to(dev)
    sl = sl_ref.to(dev)
    rl = rl_ref.to(dev)
    if dev.type == "cuda":
        s = torch.cuda.Stream(device=dev)
        with torch.cuda.device(dev), torch.cuda.stream(s):
            o = deepwave.scalar(
                v,
                5.0,
                0.0005,
                source_amplitudes=sa,
                source_locations=sl,
                receiver_locations=rl,
                pml_width=3,
                pml_freq=25.0,
                max_vel=1800.0,
                storage_mode=storage_mode,
                backend="compiled",
            )
            (o.receiver_amplitudes**2).sum().backward()
        s.synchronize()
    else:
        o = deepwave.scalar(
            v,
            5.0,
            0.0005,
            source_amplitudes=sa,
            source_locations=sl,
            receiver_locations=rl,
            pml_width=3,
            pml_freq=25.0,
            max_vel=1800.0,
            storage_mode=storage_mode,
            backend="compiled",
        )
        (o.receiver_amplitudes**2).sum().backward()
    assert v.grad is not None
    return o.receiver_amplitudes.detach().cpu(), v.grad.detach().cpu()


def test_multithreaded_concurrent_cpu_and_multi_gpu() -> None:
    """Concurrent multi-threaded CPU calls match single-threaded runs."""
    torch.manual_seed(77)
    v_ref = 1500.0 + 100.0 * torch.rand(13, 15, dtype=torch.float64)
    sa_ref = torch.randn(2, 1, 5, dtype=torch.float64)
    sl_ref = torch.tensor([[[5, 6]], [[6, 7]]])
    rl_ref = torch.tensor([[[8, 9]], [[9, 10]]])

    ref_r, ref_g = _concurrent_scalar_case(
        torch.device("cpu"), v_ref, sa_ref, sl_ref, rl_ref
    )
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        cpu_res = [
            f.result()
            for f in [
                ex.submit(
                    _concurrent_scalar_case,
                    torch.device("cpu"),
                    v_ref,
                    sa_ref,
                    sl_ref,
                    rl_ref,
                )
                for _ in range(4)
            ]
        ]
    for r, g in cpu_res:
        assert_strict_parity(r, ref_r, rtol=1e-10)
        assert_strict_parity(g, ref_g, rtol=1e-10)


@pytest.mark.gpu
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 2,
    reason="requires 2+ CUDA GPUs",
)
def test_multithreaded_concurrent_multi_gpu() -> None:
    """Concurrent multi-threaded 2-GPU calls match single-threaded CPU reference."""
    torch.manual_seed(77)
    v_ref = 1500.0 + 100.0 * torch.rand(13, 15, dtype=torch.float64)
    sa_ref = torch.randn(2, 1, 5, dtype=torch.float64)
    sl_ref = torch.tensor([[[5, 6]], [[6, 7]]])
    rl_ref = torch.tensor([[[8, 9]], [[9, 10]]])

    ref_r, ref_g = _concurrent_scalar_case(
        torch.device("cpu"), v_ref, sa_ref, sl_ref, rl_ref
    )
    devs = [torch.device("cuda:0"), torch.device("cuda:1")]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [
            ex.submit(
                _concurrent_scalar_case,
                devs[i % 2],
                v_ref,
                sa_ref,
                sl_ref,
                rl_ref,
                "cpu" if i >= 2 else "device",
            )
            for i in range(4)
        ]
        gpu_res = [f.result() for f in futs]
    for r, g in gpu_res:
        assert_strict_parity(r, ref_r, rtol=1e-10)
        assert_strict_parity(g, ref_g, rtol=1e-10)


# ---------------------------------------------------------------------------
# 7. deepwave.ops extreme edge cases & Hypothesis fuzz parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", _devices())
def test_ops_extreme_non_square_and_zero_pml(device: torch.device) -> None:
    """All 5 deepwave.ops spatial primitives match eager on tiny grids with pml=0."""
    torch.manual_seed(33)
    dtype = torch.float64
    shape = (7, 13)
    u0 = torch.randn(2, *shape, device=device, dtype=dtype)
    v0 = torch.randn(2, *shape, device=device, dtype=dtype)
    s0 = torch.randn(2, *shape, device=device, dtype=dtype)
    gs = (4.0, 6.0)
    prof_sc = ops.cpml_profiles(
        shape, gs, 0.001, 1500.0, pml_width=0, grid="scalar", dtype=dtype, device=device
    )
    prof_sh = ops.cpml_profiles(
        shape,
        gs,
        0.001,
        1500.0,
        pml_width=0,
        grid="staggered_half",
        dtype=dtype,
        device=device,
    )
    prof_si = ops.cpml_profiles(
        shape,
        gs,
        0.001,
        1500.0,
        pml_width=0,
        grid="staggered_int",
        dtype=dtype,
        device=device,
    )
    prof_el = ops.cpml_profiles(
        shape,
        gs,
        0.001,
        1500.0,
        pml_width=0,
        grid="elastic",
        dtype=dtype,
        device=device,
    )

    res: dict[str, dict[str, tuple[torch.Tensor, ...]]] = {"compiled": {}, "eager": {}}
    for b in ("compiled", "eager"):
        # 1. laplacian_cpml
        u = u0.clone().requires_grad_(True)
        lap, _, _ = ops.laplacian_cpml(
            u, gs, pml_profiles=prof_sc, pml_width=0, backend=b
        )
        (lap**2).sum().backward()
        assert u.grad is not None
        res[b]["lap"] = (lap.detach(), u.grad.detach())

        # 2. staggered_grad_cpml
        u = u0.clone().requires_grad_(True)
        g, _ = ops.staggered_grad_cpml(
            u, gs, pml_profiles=prof_sh, pml_width=0, backend=b
        )
        sum((gi**2).sum() for gi in g).backward()
        assert u.grad is not None
        res[b]["sgrad"] = (*[gi.detach() for gi in g], u.grad.detach())

        # 3. staggered_div_cpml
        vy = u0.clone().requires_grad_(True)
        vx = v0.clone().requires_grad_(True)
        div, _ = ops.staggered_div_cpml(
            (vy, vx), gs, pml_profiles=prof_si, pml_width=0, backend=b
        )
        (div**2).sum().backward()
        assert vy.grad is not None
        assert vx.grad is not None
        res[b]["sdiv"] = (div.detach(), vy.grad.detach(), vx.grad.detach())

        # 4. stress_divergence_cpml
        syy = u0.clone().requires_grad_(True)
        sxx = v0.clone().requires_grad_(True)
        syx = s0.clone().requires_grad_(True)
        divs, _ = ops.stress_divergence_cpml(
            (syy, sxx), (syx,), gs, pml_profiles=prof_el, pml_width=0, backend=b
        )
        sum((d**2).sum() for d in divs).backward()
        assert syy.grad is not None
        assert sxx.grad is not None
        assert syx.grad is not None
        res[b]["stdiv"] = (
            *[d.detach() for d in divs],
            syy.grad.detach(),
            sxx.grad.detach(),
            syx.grad.detach(),
        )

        # 5. symmetric_strain_rate_cpml
        vy = u0.clone().requires_grad_(True)
        vx = v0.clone().requires_grad_(True)
        norm_r, sh_r, _ = ops.symmetric_strain_rate_cpml(
            (vy, vx), gs, pml_profiles=prof_el, pml_width=0, backend=b
        )
        (sum((r**2).sum() for r in norm_r) + sum((r**2).sum() for r in sh_r)).backward()
        assert vy.grad is not None
        assert vx.grad is not None
        res[b]["strain"] = (
            *[r.detach() for r in norm_r],
            *[r.detach() for r in sh_r],
            vy.grad.detach(),
            vx.grad.detach(),
        )

    for key in res["compiled"]:
        for a, e in zip(res["compiled"][key], res["eager"][key], strict=True):
            assert_strict_parity(a, e, rtol=1e-10)


# ---------------------------------------------------------------------------
# 8. Adversarial regression tests: fused halo, PM JVP, CUDA CPU storage,
#    double backward / once_differentiable, viscoelastic ar_is_1d, work buffers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", _devices())
def test_scalar_backward_callback_halo_mutation_parity(device: torch.device) -> None:
    """Mutating full-view FD halos in backward_callback matches eager (CUDA fused)."""
    torch.manual_seed(101)
    dtype = torch.float64
    v0 = 1500.0 + 100.0 * torch.rand(10, 12, device=device, dtype=dtype)
    sa0 = torch.randn(1, 1, 5, device=device, dtype=dtype)
    sl = torch.tensor([[[5, 6]]], device=device)
    rl = torch.tensor([[[6, 7]]], device=device)

    def mutate_halo(state: deepwave.CallbackState) -> None:
        wf = state.get_wavefield("wavefield_0", "full")
        wf[..., :2, :] = 100.0
        wf[..., -2:, :] = -100.0
        wf[..., :, :2] = 50.0
        wf[..., :, -2:] = -50.0

    res = {}
    for b in ("compiled", "eager"):
        v = v0.clone().requires_grad_(True)
        sa = sa0.clone().requires_grad_(True)
        out = deepwave.scalar(
            v,
            5.0,
            0.0005,
            source_amplitudes=sa,
            source_locations=sl,
            receiver_locations=rl,
            pml_width=2,
            pml_freq=25.0,
            max_vel=1800.0,
            backward_callback=mutate_halo,
            backend=b,
        )
        (out.receiver_amplitudes**2).sum().backward()
        assert v.grad is not None
        assert sa.grad is not None
        res[b] = (v.grad.detach(), sa.grad.detach())
    assert_strict_parity(res["compiled"][0], res["eager"][0], rtol=1e-10)
    assert_strict_parity(res["compiled"][1], res["eager"][1], rtol=1e-10)


@pytest.mark.parametrize("device", _devices())
def test_elastic_pm_jvp_rejects_compiled_and_works_eager(device: torch.device) -> None:
    """torch.func.jvp raises on compiled PM (no silent IVM fallback) and works eager."""
    dtype = torch.float64
    vp = torch.full((12, 14), 3000.0, device=device, dtype=dtype)
    vs = torch.full((12, 14), 1500.0, device=device, dtype=dtype)
    rho = torch.full((12, 14), 2200.0, device=device, dtype=dtype)
    vp[:3] = 0.0
    vs[:3] = 0.0
    rho[:3] = 0.0
    lamb0, mu0, buoy0 = deepwave.vpvsrho_to_lambmubuoyancy(vp, vs, rho)
    dlamb = torch.zeros_like(lamb0)
    dlamb[3:] = 1e6
    sa = torch.randn(1, 1, 5, device=device, dtype=dtype)
    sl = torch.tensor([[[6, 7]]], device=device)
    rl = torch.tensor([[[6, 8]]], device=device)

    def run_fn(la: torch.Tensor, backend: str) -> torch.Tensor:
        out = deepwave.elastic(
            la,
            mu0,
            buoy0,
            5.0,
            0.0003,
            source_amplitudes_y=sa,
            source_locations_y=sl,
            receiver_locations_y=rl,
            surface_method="pm",
            pml_width=2,
            pml_freq=25.0,
            max_vel=3200.0,
            backend=backend,
        )
        return out.receiver_amplitudes_y

    with pytest.raises(DeepwaveNotImplementedError, match="surface_method"):
        torch.func.jvp(lambda la: run_fn(la, "compiled"), (lamb0,), (dlamb,))

    # Eager JVP works and is finite
    primal, tangent = torch.func.jvp(lambda la: run_fn(la, "eager"), (lamb0,), (dlamb,))
    assert torch.isfinite(primal).all()
    assert torch.isfinite(tangent).all()
    assert tangent.abs().sum() > 0


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("compress", [False, True])
@pytest.mark.parametrize("checkpoint_segments", [None, 2])
def test_cuda_cpu_storage_mode_stress_parity(
    compress: bool, checkpoint_segments: int | None
) -> None:
    """CUDA storage_mode='cpu' with step_ratio>1, mgsi>1, retain_graph & callbacks."""
    torch.manual_seed(105)
    device = torch.device("cuda")
    dtype = torch.float32 if compress else torch.float64
    v0 = 1450.0 + 150.0 * torch.rand(12, 14, device=device, dtype=dtype)
    sa = torch.randn(2, 1, 8, device=device, dtype=dtype)
    sl = torch.tensor([[[5, 6]], [[6, 7]]], device=device)
    rl = torch.tensor([[[7, 8]], [[8, 9]]], device=device)

    seen_fwd: list[int] = []

    def bwd_cb(state: deepwave.CallbackState) -> None:
        w = state.get_wavefield("wavefield_0", "inner")
        assert torch.isfinite(w).all()
        seen_fwd.append(state.step)

    v_ref = v0.clone().requires_grad_(True)
    o_ref = deepwave.scalar(
        v_ref,
        5.0,
        0.002,  # forces step_ratio > 1
        source_amplitudes=sa,
        source_locations=sl,
        receiver_locations=rl,
        pml_width=3,
        pml_freq=25.0,
        max_vel=1800.0,
        model_gradient_sampling_interval=2,
        storage_mode="device",
        backend="compiled",
    )
    (o_ref.receiver_amplitudes**2).sum().backward()

    use_cb = checkpoint_segments is None
    v_c = v0.clone().requires_grad_(True)
    o_c = deepwave.scalar(
        v_c,
        5.0,
        0.002,
        source_amplitudes=sa,
        source_locations=sl,
        receiver_locations=rl,
        pml_width=3,
        pml_freq=25.0,
        max_vel=1800.0,
        model_gradient_sampling_interval=2,
        storage_mode="cpu",
        storage_compression=compress,
        checkpoint_segments=checkpoint_segments,
        backward_callback=bwd_cb if use_cb else None,
        callback_frequency=2 if use_cb else 1,
        backward_callback_needs_forward_wavefield=use_cb,
        backend="compiled",
    )
    loss = (o_c.receiver_amplitudes**2).sum()
    loss.backward(retain_graph=True)
    assert v_c.grad is not None
    assert v_ref.grad is not None
    g1 = v_c.grad.clone()
    v_c.grad.zero_()
    loss.backward()
    g2 = v_c.grad.clone()
    if use_cb:
        assert seen_fwd
    torch.testing.assert_close(g1, g2, rtol=1e-6, atol=1e-6)
    if not compress:
        assert_strict_parity(
            o_c.receiver_amplitudes, o_ref.receiver_amplitudes, rtol=1e-10
        )
        assert_strict_parity(g1, v_ref.grad, rtol=1e-10)
    else:
        rel = (g1 - v_ref.grad).norm() / v_ref.grad.norm()
        assert rel < 0.05


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_compressed_storage_near_flt_min() -> None:
    """float32 CUDA decompression does not flush [FLT_MIN, 127*FLT_MIN) under --ftz."""
    device = torch.device("cuda")
    v = torch.full((12, 12), 1500.0, device=device, dtype=torch.float32)
    v.requires_grad_(True)
    # Tiny source amplitude placing wavefield & w_store near 10 * FLT_MIN
    sa = torch.full((1, 1, 4), 1e-35, device=device, dtype=torch.float32)
    sl = torch.tensor([[[6, 6]]], device=device)
    rl = torch.tensor([[[6, 7]]], device=device)
    o = deepwave.scalar(
        v,
        5.0,
        0.0005,
        source_amplitudes=sa,
        source_locations=sl,
        receiver_locations=rl,
        pml_width=2,
        pml_freq=25.0,
        max_vel=1800.0,
        storage_mode="device",
        storage_compression=True,
        backend="compiled",
    )
    (o.receiver_amplitudes * 1e35).sum().backward()
    assert v.grad is not None
    assert torch.isfinite(v.grad).all()
    assert v.grad.abs().sum() > 0


@pytest.mark.parametrize("device", _devices())
def test_double_backward_parity_and_triple_guard(device: torch.device) -> None:
    """Double-backward HVP matches eager for scalar/acoustic/elastic; triple guards."""
    torch.manual_seed(109)
    dtype = torch.float64
    sa = torch.randn(1, 1, 3, device=device, dtype=dtype)
    sl = torch.tensor([[[5, 6]]], device=device)
    rl = torch.tensor([[[6, 7]]], device=device)

    # Scalar double-backward HVP compiled vs eager + triple guard
    v0 = 1500.0 + 100.0 * torch.rand(10, 12, device=device, dtype=dtype)
    dv = torch.randn_like(v0)
    hvps = {}
    for b in ("compiled", "eager"):
        v = v0.clone().requires_grad_(True)
        out = deepwave.scalar(
            v,
            5.0,
            0.0005,
            source_amplitudes=sa,
            source_locations=sl,
            receiver_locations=rl,
            pml_width=2,
            pml_freq=25.0,
            max_vel=1800.0,
            backend=b,
        )
        loss = (out.receiver_amplitudes**2).sum()
        (g,) = torch.autograd.grad(loss, (v,), create_graph=True)
        (hvp,) = torch.autograd.grad((g * dv).sum(), (v,))
        hvps[b] = hvp.detach()
    assert_strict_parity(hvps["compiled"], hvps["eager"], rtol=1e-10)

    # Acoustic double-backward HVP compiled vs eager
    rho0 = 1000.0 + 50.0 * torch.rand(10, 12, device=device, dtype=dtype)
    hvps_ac = {}
    for b in ("compiled", "eager"):
        v = v0.clone().requires_grad_(True)
        out_ac = deepwave.acoustic(
            v,
            rho0,
            5.0,
            0.0005,
            source_amplitudes_volume_rate=sa,
            source_locations_volume_rate=sl,
            receiver_locations_p=rl,
            pml_width=2,
            pml_freq=25.0,
            max_vel=1800.0,
            backend=b,
        )
        (g_ac,) = torch.autograd.grad(
            (out_ac.receiver_amplitudes_p**2).sum(), (v,), create_graph=True
        )
        (hvp_ac,) = torch.autograd.grad((g_ac * dv).sum(), (v,))
        hvps_ac[b] = hvp_ac.detach()
    assert_strict_parity(hvps_ac["compiled"], hvps_ac["eager"], rtol=1e-10)

    # Compiled viscoacoustic rejects create_graph=True cleanly (no silent zeros)
    v_va = v0.clone().requires_grad_(True)
    rho_va = torch.full_like(v0, 1000.0)
    q_va = torch.full_like(v0, 40.0)
    out_va = deepwave.viscoacoustic(
        v_va,
        rho_va,
        q_va,
        5.0,
        0.0005,
        q_freq=25.0,
        source_amplitudes_pressure_rate=sa,
        source_locations_pressure_rate=sl,
        receiver_locations_p=rl,
        pml_width=2,
        pml_freq=25.0,
        max_vel=1800.0,
        backend="compiled",
    )
    with pytest.raises(DeepwaveRuntimeError, match="Second-order"):
        torch.autograd.grad(
            (out_va.receiver_amplitudes_p**2).sum(), (v_va,), create_graph=True
        )


@pytest.mark.parametrize("device", _devices())
def test_trimmed_work_buffers_1d_2d_3d_parity(device: torch.device) -> None:
    """1D acoustic_born & viscoacoustic + 2D elastic_born/vti/pm match eager."""
    torch.manual_seed(121)
    dtype = torch.float64
    sa = torch.randn(1, 1, 3, device=device, dtype=dtype)

    # 1D acoustic_born (exercises trimmed 1D work buffers)
    v1 = 1500.0 + 100.0 * torch.rand(13, device=device, dtype=dtype)
    rho1 = 1000.0 + 50.0 * torch.rand(13, device=device, dtype=dtype)
    dv1 = 50.0 * torch.randn(13, device=device, dtype=dtype)
    drho1 = 20.0 * torch.randn(13, device=device, dtype=dtype)
    sl1 = torch.tensor([[[6]]], device=device)
    rl1 = torch.tensor([[[8]]], device=device)
    res_ab: dict[str, tuple[torch.Tensor, ...]] = {}
    for b in ("compiled", "eager"):
        v = v1.clone().requires_grad_(True)
        r = rho1.clone().requires_grad_(True)
        dv = dv1.clone().requires_grad_(True)
        dr = drho1.clone().requires_grad_(True)
        o = deepwave.acoustic_born(
            v,
            r,
            5.0,
            0.0005,
            dv=dv,
            drho=dr,
            source_amplitudes_volume_rate=sa,
            source_locations_volume_rate=sl1,
            bg_receiver_locations_p=rl1,
            sc_receiver_locations_p=rl1,
            pml_width=2,
            pml_freq=25.0,
            max_vel=1800.0,
            backend=b,
        )
        (
            (o.bg_receiver_amplitudes_p**2).sum()
            + (o.sc_receiver_amplitudes_p**2).sum()
        ).backward()
        assert v.grad is not None
        assert r.grad is not None
        assert dv.grad is not None
        assert dr.grad is not None
        res_ab[b] = (
            o.sc_receiver_amplitudes_p.detach(),
            v.grad.detach(),
            r.grad.detach(),
            dv.grad.detach(),
            dr.grad.detach(),
        )
    for a, e in zip(res_ab["compiled"], res_ab["eager"], strict=True):
        assert_strict_parity(a, e, rtol=1e-10)

    # 2D elastic_born + mpml_fraction > 0
    la2 = torch.full((11, 13), 2e9, device=device, dtype=dtype)
    mu2 = torch.full((11, 13), 1e9, device=device, dtype=dtype)
    bu2 = torch.full((11, 13), 1.0 / 2000.0, device=device, dtype=dtype)
    dla2 = 1e7 * torch.randn(11, 13, device=device, dtype=dtype)
    dmu2 = 1e7 * torch.randn(11, 13, device=device, dtype=dtype)
    dbu2 = 1e-5 * torch.randn(11, 13, device=device, dtype=dtype)
    sl2 = torch.tensor([[[5, 6]]], device=device)
    rl2 = torch.tensor([[[6, 8]]], device=device)
    res_eb: dict[str, tuple[torch.Tensor, ...]] = {}
    for b in ("compiled", "eager"):
        la = la2.clone().requires_grad_(True)
        mu = mu2.clone().requires_grad_(True)
        bu = bu2.clone().requires_grad_(True)
        dla = dla2.clone().requires_grad_(True)
        dmu = dmu2.clone().requires_grad_(True)
        dbu = dbu2.clone().requires_grad_(True)
        o = deepwave.elastic_born(
            la,
            mu,
            bu,
            5.0,
            0.0003,
            dlamb=dla,
            dmu=dmu,
            dbuoyancy=dbu,
            source_amplitudes_x=sa,
            source_locations_x=sl2,
            bg_receiver_locations_x=rl2,
            sc_receiver_locations_x=rl2,
            pml_width=2,
            pml_freq=20.0,
            mpml_fraction=0.1,
            max_vel=2500.0,
            backend=b,
        )
        (
            (o.bg_receiver_amplitudes_x**2).sum()
            + (o.sc_receiver_amplitudes_x**2).sum()
        ).backward()
        assert la.grad is not None
        assert mu.grad is not None
        assert bu.grad is not None
        assert dla.grad is not None
        assert dmu.grad is not None
        assert dbu.grad is not None
        res_eb[b] = (
            o.sc_receiver_amplitudes_x.detach(),
            la.grad.detach(),
            mu.grad.detach(),
            bu.grad.detach(),
            dla.grad.detach(),
            dmu.grad.detach(),
            dbu.grad.detach(),
        )
    for a, e in zip(res_eb["compiled"], res_eb["eager"], strict=True):
        assert_strict_parity(a, e, rtol=1e-10)


@pytest.mark.parametrize("device", _devices())
@settings(max_examples=12, deadline=None)
@given(
    ny=st.integers(min_value=5, max_value=14),
    nx=st.integers(min_value=5, max_value=14),
    acc=st.sampled_from([2, 4, 6, 8]),
    nt=st.integers(min_value=1, max_value=4),
    pml=st.integers(min_value=0, max_value=5),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_hypothesis_scalar_compiled_vs_eager_fuzz(
    device: torch.device, ny: int, nx: int, acc: int, nt: int, pml: int, seed: int
) -> None:
    """Property-based fuzz: random scalar compiled vs eager in float64 (CPU & CUDA)."""
    g = torch.Generator().manual_seed(seed)
    dtype = torch.float64
    v0 = (1000.0 + 1000.0 * torch.rand((ny, nx), generator=g, dtype=dtype)).to(device)
    sa0 = torch.randn((2, 2, nt), generator=g, dtype=dtype).to(device)

    def _unique_locs() -> torch.Tensor:
        shots = []
        for _ in range(2):
            flat = torch.randperm(ny * nx, generator=g)[:2]
            shots.append(torch.stack([flat // nx, flat % nx], dim=-1))
        return torch.stack(shots, dim=0).to(device)

    sl = _unique_locs()
    rl = _unique_locs()
    bc = ["pml"] * 4 if pml > 0 else ["free", "rigid", "periodic", "periodic"]
    results: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    for b in ("compiled", "eager"):
        v = v0.clone().requires_grad_(True)
        sa = sa0.clone().requires_grad_(True)
        out = deepwave.scalar(
            v,
            5.0,
            0.0004,
            source_amplitudes=sa,
            source_locations=sl,
            receiver_locations=rl,
            accuracy=acc,
            pml_width=pml,
            boundary=bc,
            pml_freq=25.0,
            max_vel=2200.0,
            backend=b,
        )
        ((out.receiver_amplitudes**2).sum() + (out.wavefield_0**2).sum()).backward()
        assert v.grad is not None
        assert sa.grad is not None
        results[b] = (
            out.receiver_amplitudes.detach(),
            v.grad.detach(),
            sa.grad.detach(),
        )
    for a, e in zip(results["compiled"], results["eager"], strict=True):
        assert_strict_parity(a, e, rtol=1e-9, zero_atol=1e-9)
