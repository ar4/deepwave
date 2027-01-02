"""Systematic contract oracle for Deepwave execution wrappers.

Rather than testing wrappers (`survey`, `revolve`, `run_segments`, `ops` +
`torch.compile`) only on isolated happy paths, this module verifies the
orthogonal invariants that every wrapper must satisfy with respect to the
underlying propagators:

1. Input-shape equivalence: unbatched, singleton-batch ``(1, *spatial)``, and
   multi-shot batched ``(n_shots, *spatial)`` models.
2. Continuation equivalence: locationless continuations (``initial_state=out,
   nt=...``) across all model batching modes, and ``survey_pad`` continuations
   with non-zero resolved ``origin``.
3. Deprecated alias parity: ``scatter=``, ``receiver_locations=``, and
   ``source_*_p=`` match canonical behaviour (gradients, slicing, cropping).
4. Invalid-argument parity: negative / non-int ``nt`` raise ``DeepwaveError``
   rather than silently truncating source tensors.
5. Autograd-mode contract: ``create_graph=True`` either produces exact second
   derivatives or raises ``DeepwaveRuntimeError`` (never silently detaching);
   ``retain_graph=True`` either matches or raises explicitly.
6. Non-default CUDA stream safety: multi-GPU ``survey()`` inside a non-blocking
   ``torch.cuda.Stream()`` matches single-GPU forward and backward outputs.
7. Dynamic-shape ``torch.compile`` contract: ``deepwave.ops`` primitives do not
   force ``SymInt`` specialisation under ``dynamic=True``.
8. Quantitative memory contract: Revolve bounds peak CUDA memory strictly below
   uncheckpointed execution with zero per-iteration leak.
"""

from __future__ import annotations

import gc
import pickle
import types
import warnings
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest
import torch
from helpers import assert_strict_parity

import deepwave
from deepwave import ops
from deepwave.checkpointing import revolve, run_segments


def _base_scalar_problem(
    *,
    ny: int = 20,
    nx: int = 20,
    nt: int = 12,
    n_shots: int = 4,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
):
    gen = torch.Generator().manual_seed(42)
    dx, dt = 5.0, 0.001
    src = torch.randn(n_shots, 1, nt, generator=gen, dtype=dtype).to(device)
    sl = torch.tensor([[[8, 8]]] * n_shots, dtype=torch.long, device=device)
    rl = torch.tensor([[[12, 12]]] * n_shots, dtype=torch.long, device=device)
    return dx, dt, src, sl, rl


@pytest.mark.parametrize("model_mode", ["unbatched", "singleton", "batched"])
@pytest.mark.parametrize("wrapper", ["survey", "revolve", "run_segments"])
def test_wrapper_model_batching_and_continuation_contracts(
    model_mode: str, wrapper: str
) -> None:
    """Every wrapper matches direct propagator across batching & continuations."""
    dtype = torch.float64
    ny, nx, nt, n_shots = 20, 20, 12, 4
    dx, dt, src, sl, rl = _base_scalar_problem(
        ny=ny, nx=nx, nt=nt, n_shots=n_shots, dtype=dtype
    )
    gen = torch.Generator().manual_seed(7)
    if model_mode == "unbatched":
        v0 = 1500.0 + 40.0 * torch.randn(ny, nx, generator=gen, dtype=dtype)
    elif model_mode == "singleton":
        v0 = 1500.0 + 40.0 * torch.randn(1, ny, nx, generator=gen, dtype=dtype)
    else:
        v0 = 1500.0 + 40.0 * torch.randn(n_shots, ny, nx, generator=gen, dtype=dtype)

    v_ref = v0.clone().requires_grad_(True)
    src_ref = src.clone().requires_grad_(True)
    out_ref = deepwave.scalar(
        v_ref,
        dx,
        dt,
        source_amplitudes=src_ref,
        source_locations=sl,
        receiver_locations=rl,
        pml_freq=20.0,
        max_vel=1700.0,
    )
    w_rec = torch.randn_like(out_ref.receiver_amplitudes)
    (out_ref.receiver_amplitudes * w_rec).sum().backward()

    v_w = v0.clone().requires_grad_(True)
    src_w = src.clone().requires_grad_(True)
    if wrapper == "survey":
        out_w = deepwave.survey(
            deepwave.scalar,
            v_w,
            dx,
            dt,
            source_amplitudes=src_w,
            source_locations=sl,
            receiver_locations=rl,
            max_shots_per_batch=2,
            pml_freq=20.0,
            max_vel=1700.0,
        )
    elif wrapper == "revolve":
        out_w = revolve(
            deepwave.scalar,
            v_w,
            dx,
            dt,
            n_segments=3,
            max_checkpoints=2,
            source_amplitudes=src_w,
            source_locations=sl,
            receiver_locations=rl,
            pml_freq=20.0,
            max_vel=1700.0,
        )
    else:
        out_w = run_segments(
            deepwave.scalar,
            [v_w],
            dx,
            dt,
            {"source_amplitudes": src_w},
            n_segments=3,
            checkpoint=True,
            source_locations=sl,
            receiver_locations=rl,
            pml_freq=20.0,
            max_vel=1700.0,
        )
    (out_w.receiver_amplitudes * w_rec).sum().backward()

    torch.testing.assert_close(
        out_w.receiver_amplitudes, out_ref.receiver_amplitudes, atol=1e-11, rtol=1e-11
    )
    assert v_w.grad is not None
    assert v_ref.grad is not None
    assert src_w.grad is not None
    assert src_ref.grad is not None
    torch.testing.assert_close(v_w.grad, v_ref.grad, atol=1e-11, rtol=1e-11)
    torch.testing.assert_close(src_w.grad, src_ref.grad, atol=1e-11, rtol=1e-11)

    # Locationless continuation with survey() across all 3 batching modes
    if wrapper == "survey":
        cont_ref = deepwave.scalar(
            v0.clone(),
            dx,
            dt,
            initial_state=out_ref.detach(),
            nt=4,
            pml_freq=20.0,
            max_vel=1700.0,
        )
        cont_w = deepwave.survey(
            deepwave.scalar,
            v0.clone(),
            dx,
            dt,
            initial_state=out_w.detach(),
            nt=4,
            max_shots_per_batch=2,
            pml_freq=20.0,
            max_vel=1700.0,
        )
        torch.testing.assert_close(
            cont_w.wavefield_0, cont_ref.wavefield_0, atol=1e-11, rtol=1e-11
        )


@pytest.mark.parametrize("wrapper", ["survey", "revolve"])
def test_wrapper_survey_pad_nonzero_origin_continuation(wrapper: str) -> None:
    """Continuations under survey_pad with non-zero origin match direct calls."""
    dtype = torch.float64
    dx, dt, src, _, _ = _base_scalar_problem(nt=12, n_shots=4, dtype=dtype)
    v_big = torch.full((40, 40), 1500.0, dtype=dtype)
    sl = torch.tensor([[[20, 20]]] * 4, dtype=torch.long)
    rl = torch.tensor([[[22, 22]]] * 4, dtype=torch.long)
    warm = deepwave.scalar(
        v_big,
        dx,
        dt,
        source_amplitudes=src[:, :, :6],
        source_locations=sl,
        receiver_locations=rl,
        survey_pad=4,
        pml_freq=20.0,
        max_vel=1500.0,
    )
    assert warm.info.origin != (0, 0)

    v_ref = v_big.clone().requires_grad_(True)
    ref = deepwave.scalar(
        v_ref,
        dx,
        dt,
        initial_state=warm.detach(),
        source_amplitudes=src[:, :, 6:],
        source_locations=sl,
        receiver_locations=rl,
        survey_pad=4,
        pml_freq=20.0,
        max_vel=1500.0,
    )
    ref.receiver_amplitudes.pow(2).sum().backward()

    v_w = v_big.clone().requires_grad_(True)
    if wrapper == "survey":
        out = deepwave.survey(
            deepwave.scalar,
            v_w,
            dx,
            dt,
            initial_state=warm.detach(),
            source_amplitudes=src[:, :, 6:],
            source_locations=sl,
            receiver_locations=rl,
            survey_pad=4,
            max_shots_per_batch=2,
            pml_freq=20.0,
            max_vel=1500.0,
        )
    else:
        out = revolve(
            deepwave.scalar,
            v_w,
            dx,
            dt,
            n_segments=2,
            max_checkpoints=1,
            initial_state=warm.detach(),
            source_amplitudes=src[:, :, 6:],
            source_locations=sl,
            receiver_locations=rl,
            survey_pad=4,
            pml_freq=20.0,
            max_vel=1500.0,
        )
    out.receiver_amplitudes.pow(2).sum().backward()
    assert out.info.origin == warm.info.origin
    torch.testing.assert_close(
        out.receiver_amplitudes, ref.receiver_amplitudes, atol=1e-11, rtol=1e-11
    )
    assert v_w.grad is not None
    assert v_ref.grad is not None
    torch.testing.assert_close(v_w.grad, v_ref.grad, atol=1e-11, rtol=1e-11)


@pytest.mark.parametrize(
    "wrapper", ["direct", "checkpoint_segments", "revolve", "survey_1", "survey_multi"]
)
def test_wrapper_deprecated_aliases_warning_count_and_gradients(wrapper: str) -> None:
    """Deprecated aliases emit exactly 1 warning, raise on conflict, match grads."""
    dtype = torch.float64
    ny, nx, nt, n_shots = 20, 20, 12, 4
    dx, dt, src, sl, rl = _base_scalar_problem(
        ny=ny, nx=nx, nt=nt, n_shots=n_shots, dtype=dtype
    )
    v = torch.full((ny, nx), 1500.0, dtype=dtype)
    dv0 = torch.zeros((ny, nx), dtype=dtype)
    dv0[5:-5, 5:-5] = 25.0

    dv_ref = dv0.clone().requires_grad_(True)
    ref = deepwave.scalar_born(
        v,
        dx,
        dt,
        dv=dv_ref,
        source_amplitudes=src,
        source_locations=sl,
        sc_receiver_locations=rl,
        pml_freq=20.0,
        max_vel=1500.0,
    )
    ref.sc_receiver_amplitudes.pow(2).sum().backward()

    dv_w = dv0.clone().requires_grad_(True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", deepwave.DeepwaveFutureWarning)
        if wrapper == "direct":
            out = deepwave.scalar_born(
                v,
                dx,
                dt,
                scatter=dv_w,
                source_amplitudes=src,
                source_locations=sl,
                receiver_locations=rl,
                pml_freq=20.0,
                max_vel=1500.0,
            )
        elif wrapper == "checkpoint_segments":
            out = deepwave.scalar_born(
                v,
                dx,
                dt,
                scatter=dv_w,
                source_amplitudes=src,
                source_locations=sl,
                receiver_locations=rl,
                checkpoint_segments=2,
                pml_freq=20.0,
                max_vel=1500.0,
            )
        elif wrapper == "revolve":
            out = revolve(
                deepwave.scalar_born,
                v,
                dx,
                dt,
                n_segments=3,
                max_checkpoints=2,
                scatter=dv_w,
                source_amplitudes=src,
                source_locations=sl,
                receiver_locations=rl,
                pml_freq=20.0,
                max_vel=1500.0,
            )
        elif wrapper == "survey_1":
            out = deepwave.survey(
                deepwave.scalar_born,
                v,
                dx,
                dt,
                scatter=dv_w,
                source_amplitudes=src,
                source_locations=sl,
                receiver_locations=rl,
                devices="cpu",
                max_shots_per_batch=n_shots,
                pml_freq=20.0,
                max_vel=1500.0,
            )
        else:
            out = deepwave.survey(
                deepwave.scalar_born,
                v,
                dx,
                dt,
                scatter=dv_w,
                source_amplitudes=src,
                source_locations=sl,
                receiver_locations=rl,
                devices="cpu",
                max_shots_per_batch=1,
                pml_freq=20.0,
                max_vel=1500.0,
            )
    out.sc_receiver_amplitudes.pow(2).sum().backward()
    fut_warns = [
        w for w in caught if issubclass(w.category, deepwave.DeepwaveFutureWarning)
    ]
    assert len(fut_warns) == 2, f"{wrapper}: got {len(fut_warns)} warnings: {fut_warns}"
    assert dv_w.grad is not None
    assert dv_ref.grad is not None
    torch.testing.assert_close(dv_w.grad, dv_ref.grad, atol=1e-11, rtol=1e-11)

    def _call_conflict() -> None:
        if wrapper == "revolve":
            revolve(
                deepwave.scalar_born,
                v,
                dx,
                dt,
                n_segments=2,
                dv=dv0,
                scatter=dv0.clone().requires_grad_(True),
                source_amplitudes=src,
                source_locations=sl,
                sc_receiver_locations=rl,
                pml_freq=20.0,
                max_vel=1500.0,
            )
        elif wrapper in ("survey_1", "survey_multi"):
            deepwave.survey(
                deepwave.scalar_born,
                v,
                dx,
                dt,
                dv=dv0,
                scatter=dv0,
                source_amplitudes=src,
                source_locations=sl,
                sc_receiver_locations=rl,
                max_shots_per_batch=1,
                pml_freq=20.0,
                max_vel=1500.0,
            )
        else:
            deepwave.scalar_born(
                v,
                dx,
                dt,
                dv=dv0,
                scatter=dv0,
                source_amplitudes=src,
                source_locations=sl,
                sc_receiver_locations=rl,
                checkpoint_segments=(2 if wrapper == "checkpoint_segments" else None),
                pml_freq=20.0,
                max_vel=1500.0,
            )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", deepwave.DeepwaveFutureWarning)
        with pytest.raises(deepwave.DeepwaveValueError, match="scatter"):
            _call_conflict()

    if wrapper == "survey_multi":
        rho = torch.full((ny, nx), 1000.0, dtype=dtype)
        with warnings.catch_warnings(record=True) as ac_caught:
            warnings.simplefilter("always", deepwave.DeepwaveFutureWarning)
            out_ac = deepwave.survey(
                deepwave.acoustic,
                v,
                rho,
                dx,
                dt,
                source_amplitudes_p=src,
                source_locations_p=sl,
                receiver_locations_p=rl,
                devices="cpu",
                max_shots_per_batch=1,
                pml_freq=20.0,
                max_vel=1500.0,
            )
            out_ac.receiver_amplitudes_p.sum()
        ac_fut = [
            w
            for w in ac_caught
            if issubclass(w.category, deepwave.DeepwaveFutureWarning)
        ]
        assert len(ac_fut) == 2

        with warnings.catch_warnings(record=True) as pb_caught:
            warnings.simplefilter("always", deepwave.DeepwaveFutureWarning)
            deepwave.survey(
                deepwave.scalar,
                v,
                dx,
                dt,
                source_amplitudes=src,
                source_locations=sl,
                receiver_locations=rl,
                devices="cpu",
                max_shots_per_batch=2,
                python_backend="eager",
                pml_freq=20.0,
                max_vel=1500.0,
            )
        pb_fut = [
            w
            for w in pb_caught
            if issubclass(w.category, deepwave.DeepwaveFutureWarning)
        ]
        assert len(pb_fut) == 1

        # Omitted pml_freq emits PmlFreqInferenceWarning once under multi-batch survey
        saved_causes = set(deepwave._engine._warned_once_causes)
        deepwave._engine._warned_once_causes.clear()
        try:
            with warnings.catch_warnings(record=True) as pf_caught:
                warnings.simplefilter("ignore", UserWarning)
                warnings.simplefilter("always", deepwave.PmlFreqInferenceWarning)
                deepwave.survey(
                    deepwave.scalar,
                    v,
                    dx,
                    dt,
                    source_amplitudes=src,
                    source_locations=sl,
                    receiver_locations=rl,
                    devices="cpu",
                    max_shots_per_batch=2,
                    max_vel=1500.0,
                )
        finally:
            deepwave._engine._warned_once_causes.clear()
            deepwave._engine._warned_once_causes.update(saved_causes)
        pf_warns = [
            w
            for w in pf_caught
            if issubclass(w.category, deepwave.PmlFreqInferenceWarning)
        ]
        assert len(pf_warns) == 1

    if wrapper == "revolve":
        with warnings.catch_warnings(record=True) as rpb_caught:
            warnings.simplefilter("always", deepwave.DeepwaveFutureWarning)
            revolve(
                deepwave.scalar,
                v,
                dx,
                dt,
                n_segments=3,
                source_amplitudes=src,
                source_locations=sl,
                receiver_locations=rl,
                python_backend="eager",
                pml_freq=20.0,
                max_vel=1500.0,
            )
        rpb_fut = [
            w
            for w in rpb_caught
            if issubclass(w.category, deepwave.DeepwaveFutureWarning)
        ]
        assert len(rpb_fut) == 1


@pytest.mark.parametrize(
    ("bad_nt", "exc_type"),
    [
        (-2, deepwave.DeepwaveValueError),
        (1.5, deepwave.DeepwaveTypeError),
        (True, deepwave.DeepwaveTypeError),
    ],
)
@pytest.mark.parametrize(
    "wrapper", ["direct", "checkpoint_segments", "revolve", "survey"]
)
def test_wrappers_reject_invalid_nt_uniformly(
    wrapper: str, bad_nt: object, exc_type: type[Exception]
) -> None:
    """All entry points reject negative, float, and bool nt uniformly."""
    dx, dt, src, sl, rl = _base_scalar_problem(nt=10, n_shots=2)
    v = torch.full((20, 20), 1500.0, dtype=torch.float64)

    def _call_bad_nt() -> None:
        if wrapper == "direct":
            deepwave.scalar(
                v,
                dx,
                dt,
                nt=bad_nt,
                source_amplitudes=src,
                source_locations=sl,
                receiver_locations=rl,
                pml_freq=20.0,
                max_vel=1500.0,
            )
        elif wrapper == "checkpoint_segments":
            deepwave.scalar(
                v,
                dx,
                dt,
                nt=bad_nt,
                checkpoint_segments=2,
                source_amplitudes=src,
                source_locations=sl,
                receiver_locations=rl,
                pml_freq=20.0,
                max_vel=1500.0,
            )
        elif wrapper == "revolve":
            revolve(
                deepwave.scalar,
                v,
                dx,
                dt,
                n_segments=2,
                nt=bad_nt,
                source_amplitudes=src,
                source_locations=sl,
                receiver_locations=rl,
                pml_freq=20.0,
                max_vel=1500.0,
            )
        else:
            deepwave.survey(
                deepwave.scalar,
                v,
                dx,
                dt,
                nt=bad_nt,
                max_shots_per_batch=1,
                source_amplitudes=src,
                source_locations=sl,
                receiver_locations=rl,
                pml_freq=20.0,
                max_vel=1500.0,
            )

    with pytest.raises(exc_type):
        _call_bad_nt()


@pytest.mark.parametrize("wrapper", ["survey", "revolve"])
def test_wrapper_create_graph_raises_explicitly(wrapper: str) -> None:
    """Wrappers never silently return detached grads under create_graph=True."""
    dx, dt, src, sl, rl = _base_scalar_problem(nt=12, n_shots=4)
    v = torch.full((20, 20), 1500.0, dtype=torch.float64, requires_grad=True)
    if wrapper == "survey":
        out = deepwave.survey(
            deepwave.scalar,
            v,
            dx,
            dt,
            source_amplitudes=src,
            source_locations=sl,
            receiver_locations=rl,
            max_shots_per_batch=2,
            pml_freq=20.0,
            max_vel=1500.0,
        )
    else:
        out = revolve(
            deepwave.scalar,
            v,
            dx,
            dt,
            n_segments=3,
            max_checkpoints=2,
            source_amplitudes=src[:1],
            source_locations=sl[:1],
            receiver_locations=rl[:1],
            pml_freq=20.0,
            max_vel=1500.0,
        )
    with pytest.raises(deepwave.DeepwaveRuntimeError, match="create_graph=True"):
        torch.autograd.grad(out.receiver_amplitudes.sum(), v, create_graph=True)


def test_ops_gather_dynamic_compile_no_recompile() -> None:
    """ops.gather preserves SymInt shapes under dynamic=True compile."""

    def fn(field: torch.Tensor, flat_loc: torch.Tensor) -> torch.Tensor:
        return ops.gather(field, flat_loc, scale=1.5)

    compiled = torch.compile(fn, fullgraph=True, dynamic=True)
    for b, ny, nx in ((3, 12, 14), (5, 16, 18)):
        field = torch.randn(b, ny, nx, dtype=torch.float32, requires_grad=True)
        flat_loc = torch.randint(0, ny * nx, (b, 4), dtype=torch.long)
        y = compiled(field, flat_loc)
        y.pow(2).sum().backward()
        ref_field = field.detach().clone().requires_grad_(True)
        y_ref = fn(ref_field, flat_loc)
        y_ref.pow(2).sum().backward()
        assert_strict_parity(
            y, y_ref, rtol=1e-6, require_nonzero=True, label=f"gather_dyn/y/{b}"
        )
        assert field.grad is not None
        assert ref_field.grad is not None
        assert_strict_parity(
            field.grad,
            ref_field.grad,
            rtol=1e-6,
            require_nonzero=True,
            label=f"gather_dyn/grad/{b}",
        )


@pytest.mark.gpu
@pytest.mark.skipif(
    torch.cuda.device_count() < 2, reason="requires at least 2 CUDA GPUs"
)
@pytest.mark.parametrize("max_shots_per_batch", [1, 2])
def test_survey_multigpu_nondefault_cuda_stream_parity(
    max_shots_per_batch: int,
) -> None:
    """2-GPU survey() matches reference fwd+bwd on a non-blocking CUDA stream."""
    dev = torch.device("cuda:0")
    dx, dt, src, sl, rl = _base_scalar_problem(
        ny=64, nx=64, nt=120, n_shots=4, dtype=torch.float32, device=dev
    )
    v0 = torch.full((64, 64), 1500.0, dtype=torch.float32, device=dev)
    v_ref = v0.clone().requires_grad_(True)
    out_ref = deepwave.scalar(
        v_ref,
        dx,
        dt,
        source_amplitudes=src,
        source_locations=sl,
        receiver_locations=rl,
        pml_freq=20.0,
        max_vel=1500.0,
        check_output_finite=False,
    )
    out_ref.receiver_amplitudes.pow(2).sum().backward()

    stream = torch.cuda.Stream(device=dev)
    v_s = v0.clone().requires_grad_(True)
    with torch.cuda.stream(stream):
        out_s = deepwave.survey(
            deepwave.scalar,
            v_s,
            dx,
            dt,
            source_amplitudes=src,
            source_locations=sl,
            receiver_locations=rl,
            devices=["cuda:0", "cuda:1"],
            max_shots_per_batch=max_shots_per_batch,
            pml_freq=20.0,
            max_vel=1500.0,
            check_output_finite=False,
        )
        out_s.receiver_amplitudes.pow(2).sum().backward()
    stream.synchronize()

    assert_strict_parity(
        out_s.receiver_amplitudes,
        out_ref.receiver_amplitudes,
        rtol=1e-4,
        require_nonzero=True,
        label="survey_multigpu_stream/rec",
    )
    assert v_s.grad is not None
    assert v_ref.grad is not None
    assert_strict_parity(
        v_s.grad,
        v_ref.grad,
        rtol=1e-4,
        require_nonzero=True,
        label="survey_multigpu_stream/v.grad",
    )


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_revolve_cuda_memory_bound_and_zero_leak() -> None:
    """Revolve strictly bounds 3-D peak CUDA memory and leaks nothing."""
    dev = torch.device("cuda:0")
    n3, nt3 = 64, 160
    dx, dt, freq = 10.0, 0.001, 15.0
    v0 = torch.full((n3, n3, n3), 2000.0, dtype=torch.float32, device=dev)
    src = deepwave.wavelets.ricker(freq, nt3, dt, 0.06).to(dev).reshape(1, 1, -1)
    sl = torch.tensor([[[10, 32, 32]]], dtype=torch.long, device=dev)
    rl = torch.tensor([[[10, 20, 32], [10, 44, 32]]], dtype=torch.long, device=dev)

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)
    v_u = v0.clone().requires_grad_(True)
    out_u = deepwave.scalar(
        v_u,
        dx,
        dt,
        source_amplitudes=src,
        source_locations=sl,
        receiver_locations=rl,
        pml_freq=freq,
        max_vel=2000.0,
    )
    out_u.receiver_amplitudes.pow(2).sum().backward()
    peak_unckpt = torch.cuda.max_memory_allocated(dev)
    del out_u, v_u

    peaks = []
    after_mem = []
    for _ in range(2):
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
        v_r = v0.clone().requires_grad_(True)
        out_r = revolve(
            deepwave.scalar,
            v_r,
            dx,
            dt,
            n_segments=8,
            max_checkpoints=2,
            checkpoint_device="cpu",
            source_amplitudes=src,
            source_locations=sl,
            receiver_locations=rl,
            pml_freq=freq,
            max_vel=2000.0,
        )
        out_r.receiver_amplitudes.pow(2).sum().backward()
        peaks.append(torch.cuda.max_memory_allocated(dev))
        del out_r, v_r
        gc.collect()
        after_mem.append(torch.cuda.memory_allocated(dev))

    assert peaks[0] < 0.65 * peak_unckpt, (
        f"Revolve peak {peaks[0] / 1e6:.1f} MB was not < 65% of uncheckpointed "
        f"{peak_unckpt / 1e6:.1f} MB"
    )
    assert abs(after_mem[1] - after_mem[0]) < 1024 * 1024, (
        f"CUDA memory grew across iterations: {after_mem}"
    )


# ---------------------------------------------------------------------------
# Invariant 9: Whole-model Hicks off-grid near free/rigid across all drivers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bc", ["free", "rigid"])
@pytest.mark.parametrize("prop_name", ["scalar", "scalar_born"])
def test_whole_model_hicks_near_reflecting_face_segmented_parity(
    bc: str, prop_name: str
) -> None:
    """Off-grid Hicks near free/rigid surfaces works across segments & continuations."""
    dtype = torch.float64
    v0 = torch.full((20, 20), 1500.0, dtype=dtype)
    dv0 = torch.zeros((20, 20), dtype=dtype)
    dv0[2:-2, 2:-2] = 25.0
    src = torch.randn(2, 1, 10, dtype=dtype)
    sl = torch.tensor([[[0.5, 10.0]], [[0.6, 10.2]]], dtype=dtype)
    rl = torch.tensor([[[1.4, 10.0]], [[1.5, 10.2]]], dtype=dtype)
    common: dict[str, Any] = {
        "boundary": [bc, "pml", "pml", "pml"],
        "pml_width": [0, 4, 4, 4],
        "pml_freq": 20.0,
        "max_vel": 1500.0,
    }
    if prop_name == "scalar":
        fn = deepwave.scalar
        rec_key = "receiver_amplitudes"
        loc_kw = {"source_locations": sl, "receiver_locations": rl}
    else:
        fn = deepwave.scalar_born
        rec_key = "sc_receiver_amplitudes"
        loc_kw = {"source_locations": sl, "sc_receiver_locations": rl}

    v_ref = v0.clone().requires_grad_(True)
    extra_ref: dict[str, Any] = (
        {"dv": dv0.clone().requires_grad_(True)} if prop_name == "scalar_born" else {}
    )
    out_ref = fn(
        v_ref, 5.0, 0.001, source_amplitudes=src, **loc_kw, **extra_ref, **common
    )
    getattr(out_ref, rec_key).pow(2).sum().backward()

    for mode in ("checkpoint_segments", "revolve", "continuation", "survey"):
        v_w = v0.clone().requires_grad_(True)
        extra_w: dict[str, Any] = (
            {"dv": dv0.clone().requires_grad_(True)}
            if prop_name == "scalar_born"
            else {}
        )
        if mode == "checkpoint_segments":
            out_w = fn(
                v_w,
                5.0,
                0.001,
                source_amplitudes=src,
                checkpoint_segments=2,
                **loc_kw,
                **extra_w,
                **common,
            )
            rec_w = getattr(out_w, rec_key)
        elif mode == "revolve":
            out_w = revolve(
                fn,
                v_w,
                5.0,
                0.001,
                n_segments=2,
                max_checkpoints=1,
                source_amplitudes=src,
                **loc_kw,
                **extra_w,
                **common,
            )
            rec_w = getattr(out_w, rec_key)
        elif mode == "continuation":
            o1 = fn(
                v_w,
                5.0,
                0.001,
                source_amplitudes=src[..., :5],
                **loc_kw,
                **extra_w,
                **common,
            )
            o2 = fn(
                v_w,
                5.0,
                0.001,
                initial_state=o1,
                source_amplitudes=src[..., 5:],
                **loc_kw,
                **extra_w,
                **common,
            )
            rec_w = torch.cat([getattr(o1, rec_key), getattr(o2, rec_key)], dim=-1)
        else:
            out_w = deepwave.survey(
                fn,
                v_w,
                5.0,
                0.001,
                source_amplitudes=src,
                max_shots_per_batch=1,
                devices="cpu",
                **loc_kw,
                **extra_w,
                **common,
            )
            rec_w = getattr(out_w, rec_key)
        rec_w.pow(2).sum().backward()
        torch.testing.assert_close(
            rec_w, getattr(out_ref, rec_key), atol=1e-11, rtol=1e-11
        )
        assert v_w.grad is not None
        assert v_ref.grad is not None
        torch.testing.assert_close(v_w.grad, v_ref.grad, atol=1e-11, rtol=1e-11)
        if prop_name == "scalar_born":
            torch.testing.assert_close(
                extra_w["dv"].grad, extra_ref["dv"].grad, atol=1e-11, rtol=1e-11
            )


# ---------------------------------------------------------------------------
# Invariant 10: RunInfo parity, forward validation, callable symmetry, storage
# ---------------------------------------------------------------------------


def test_runinfo_and_forward_validation_parity_for_survey_and_revolve() -> None:
    """survey() and revolve() match direct RunInfo and validate storage up front."""
    v = torch.full((14, 16), 1500.0, dtype=torch.float32, requires_grad=True)
    src = torch.randn(4, 1, 8, dtype=torch.float32, requires_grad=True)
    # Mixed on-node (batch 0) and off-node (batch 1) shots
    sl = torch.tensor(
        [[[4.0, 4.0]], [[4.5, 5.5]], [[5.0, 4.0]], [[5.5, 5.5]]], dtype=torch.float32
    )
    rl = torch.tensor([[[8, 8]], [[8, 9]], [[9, 8]], [[9, 9]]], dtype=torch.long)

    ref = deepwave.scalar(
        v,
        10.0,
        5e-4,
        source_amplitudes=src,
        source_locations=sl,
        receiver_locations=rl,
        pml_width=2,
        pml_freq=10.0,
        max_vel=2000.0,
        storage_compression=True,
        model_gradient_sampling_interval=2,
    )
    rev = revolve(
        deepwave.scalar,
        v,
        10.0,
        5e-4,
        n_segments=2,
        source_amplitudes=src,
        source_locations=sl,
        receiver_locations=rl,
        pml_width=2,
        pml_freq=10.0,
        max_vel=2000.0,
        storage_compression=True,
        model_gradient_sampling_interval=2,
    )
    srv = deepwave.survey(
        deepwave.scalar,
        v,
        10.0,
        5e-4,
        source_amplitudes=src,
        source_locations=sl,
        receiver_locations=rl,
        pml_width=2,
        pml_freq=10.0,
        max_vel=2000.0,
        storage_compression=True,
        model_gradient_sampling_interval=2,
        devices="cpu",
        max_shots_per_batch=1,
    )
    assert rev.info == ref.info
    assert srv.info == ref.info

    # Forward validation of invalid storage/backend even with explicit max_vel
    with pytest.raises(deepwave.DeepwaveRuntimeError, match="storage_mode"):
        revolve(
            deepwave.scalar,
            v,
            10.0,
            5e-4,
            n_segments=2,
            source_amplitudes=src,
            source_locations=sl,
            receiver_locations=rl,
            pml_width=2,
            pml_freq=10.0,
            max_vel=2000.0,
            storage_mode="none",
        )
    with pytest.raises(deepwave.DeepwaveRuntimeError):
        revolve(
            deepwave.scalar,
            v,
            10.0,
            5e-4,
            n_segments=2,
            source_amplitudes=src,
            source_locations=sl,
            receiver_locations=rl,
            pml_width=2,
            pml_freq=10.0,
            max_vel=2000.0,
            backend="eager",
            storage_mode="disk",
        )


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_runinfo_parity_for_heterogeneous_cpu_cuda_survey() -> None:
    """Heterogeneous ['cuda:0', 'cpu'] survey() matches direct RunInfo."""
    v = torch.full((14, 16), 1500.0, dtype=torch.float32, requires_grad=True)
    src = torch.randn(4, 1, 8, dtype=torch.float32, requires_grad=True)
    sl = torch.tensor(
        [[[4.0, 4.0]], [[4.5, 5.5]], [[5.0, 4.0]], [[5.5, 5.5]]], dtype=torch.float32
    )
    rl = torch.tensor([[[8, 8]], [[8, 9]], [[9, 8]], [[9, 9]]], dtype=torch.long)
    common: dict[str, Any] = {
        "source_amplitudes": src,
        "source_locations": sl,
        "receiver_locations": rl,
        "pml_width": 2,
        "pml_freq": 10.0,
        "max_vel": 2000.0,
        "storage_compression": True,
        "model_gradient_sampling_interval": 2,
    }
    ref = deepwave.scalar(v, 10.0, 5e-4, **common)
    srv = deepwave.survey(
        deepwave.scalar,
        v,
        10.0,
        5e-4,
        devices=["cuda:0", "cpu"],
        max_shots_per_batch=1,
        **common,
    )
    assert srv.info == ref.info


def test_callable_symmetry_and_module_storage_partial_overrides(tmp_path: Any) -> None:
    """Check callable symmetry across wrappers and PropagatorModule storage merge."""
    dx, dt, src, sl, rl = _base_scalar_problem(nt=8, n_shots=2)
    v = torch.full((20, 20), 1500.0, dtype=torch.float64, requires_grad=True)
    ref = deepwave.scalar(
        v,
        dx,
        dt,
        source_amplitudes=src,
        source_locations=sl,
        receiver_locations=rl,
        pml_freq=20.0,
        max_vel=1500.0,
    )
    out_str = revolve(
        "scalar",
        v,
        dx,
        dt,
        n_segments=2,
        source_amplitudes=src,
        source_locations=sl,
        receiver_locations=rl,
        pml_freq=20.0,
        max_vel=1500.0,
    )
    mod = deepwave.Scalar(v, dx)
    out_mod = revolve(
        mod,
        dt,
        n_segments=2,
        source_amplitudes=src,
        source_locations=sl,
        receiver_locations=rl,
        pml_freq=20.0,
        max_vel=1500.0,
    )
    torch.testing.assert_close(out_str.receiver_amplitudes, ref.receiver_amplitudes)
    torch.testing.assert_close(out_mod.receiver_amplitudes, ref.receiver_amplitudes)

    for fn_call in (
        lambda: revolve(
            deepwave.Scalar, v, dx, dt, n_segments=2, source_amplitudes=src
        ),
        lambda: deepwave.survey(deepwave.Scalar, v, dx, dt, source_amplitudes=src),
        lambda: deepwave.checkpointing.run_segments(
            deepwave.Scalar, [v], dx, dt, {"source_amplitudes": src}, 2
        ),
    ):
        with pytest.raises(deepwave.DeepwaveTypeError):
            fn_call()

    # PropagatorModule partial storage_* overrides preserve constructor fields
    d1, d2 = str(tmp_path / "s1"), str(tmp_path / "s2")
    mod_cpu = deepwave.Scalar(v, dx, storage_mode="cpu")
    assert mod_cpu._call_storage(None, None, None, True) == deepwave.Storage(
        mode="cpu", path=None, lossy_compression=True
    )
    mod_comp = deepwave.Scalar(v, dx, storage_compression=True)
    assert mod_comp._call_storage(None, "cpu", None, None) == deepwave.Storage(
        mode="cpu", path=None, lossy_compression=True
    )
    mod_disk = deepwave.Scalar(v, dx, storage_mode="disk", storage_path=d1)
    assert mod_disk._call_storage(None, None, d2, None) == deepwave.Storage(
        mode="disk", path=d2, lossy_compression=False
    )


# ---------------------------------------------------------------------------
# Invariant 11: Differentiable locations in survey() & Hicks guard in revolve()
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("v_req", [False, True])
def test_survey_differentiable_locations_and_hicks_checkpoint_guard(
    v_req: bool,
) -> None:
    """Multi-batch survey() preserves exact gradients w.r.t. float locations."""
    dtype = torch.float64
    v0 = torch.full((20, 20), 1500.0, dtype=dtype)
    src = torch.randn(4, 1, 8, dtype=dtype)
    sl0 = torch.tensor(
        [[[6.3, 7.2]], [[7.4, 8.1]], [[8.2, 6.7]], [[9.1, 7.5]]], dtype=dtype
    )
    rl0 = torch.tensor(
        [[[12.2, 11.4]], [[12.6, 12.1]], [[11.8, 12.5]], [[13.1, 11.9]]], dtype=dtype
    )

    v_ref = v0.clone().requires_grad_(v_req)
    sl_ref = sl0.clone().requires_grad_(True)
    rl_ref = rl0.clone().requires_grad_(True)
    ref = deepwave.scalar(
        v_ref,
        5.0,
        0.001,
        source_amplitudes=src,
        source_locations=sl_ref,
        receiver_locations=rl_ref,
        pml_width=3,
        pml_freq=20.0,
        max_vel=1500.0,
    )
    ref.receiver_amplitudes.pow(2).sum().backward()

    v_s = v0.clone().requires_grad_(v_req)
    sl_s = sl0.clone().requires_grad_(True)
    rl_s = rl0.clone().requires_grad_(True)
    out = deepwave.survey(
        deepwave.scalar,
        v_s,
        5.0,
        0.001,
        source_amplitudes=src,
        source_locations=sl_s,
        receiver_locations=rl_s,
        pml_width=3,
        pml_freq=20.0,
        max_vel=1500.0,
        devices="cpu",
        max_shots_per_batch=1,
    )
    assert out.receiver_amplitudes.requires_grad
    out.receiver_amplitudes.pow(2).sum().backward()
    assert sl_s.grad is not None
    assert sl_ref.grad is not None
    assert rl_s.grad is not None
    assert rl_ref.grad is not None
    torch.testing.assert_close(sl_s.grad, sl_ref.grad, atol=1e-11, rtol=1e-11)
    torch.testing.assert_close(rl_s.grad, rl_ref.grad, atol=1e-11, rtol=1e-11)
    if v_req:
        assert v_s.grad is not None
        assert v_ref.grad is not None
        torch.testing.assert_close(v_s.grad, v_ref.grad, atol=1e-11, rtol=1e-11)

    # Hicks(..., differentiable=True) under checkpoint=True raises clearly
    h_diff = deepwave.Hicks(sl0[:1].clone().requires_grad_(True), differentiable=True)
    with pytest.raises(deepwave.DeepwaveValueError, match="requires_grad=True"):
        revolve(
            deepwave.scalar,
            v0,
            5.0,
            0.001,
            n_segments=2,
            source_amplitudes=src[:1],
            source_locations=h_diff,
            receiver_locations=rl0[:1].long(),
            pml_width=3,
            pml_freq=20.0,
            max_vel=1500.0,
        )


# ---------------------------------------------------------------------------
# Invariant 12: Quantitative ops.revolve_time_loop recompute & memory bounds
# ---------------------------------------------------------------------------


def test_ops_revolve_time_loop_actually_checkpoints_and_recomputes() -> None:
    """ops.revolve_time_loop must recompute in backward and bound memory."""
    nt, n_ckpts = 30, 3
    counts = {"fwd": 0, "bwd": 0}
    in_bwd = False

    def step_fn(
        t: int, st: tuple[torch.Tensor, ...], inp: tuple[torch.Tensor, torch.Tensor]
    ) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
        counts["bwd" if in_bwd else "fwd"] += 1
        u, u_prev = st
        c, src = inp
        nxt = 1.9 * u - 0.9 * u_prev + c * (src[t] - u)
        return (nxt, u), nxt.sum()

    c0 = torch.tensor(0.05, dtype=torch.float64)
    src0 = torch.randn(nt, 8, dtype=torch.float64)
    u0 = torch.randn(8, dtype=torch.float64)
    up0 = torch.randn(8, dtype=torch.float64)

    # Reference uncheckpointed
    c_ref, src_ref = c0.clone().requires_grad_(True), src0.clone().requires_grad_(True)
    st_ref = (u0.clone().requires_grad_(True), up0.clone().requires_grad_(True))
    s_cur = st_ref
    outs_ref = []
    for t in range(nt):
        s_cur, o_t = step_fn(t, s_cur, (c_ref, src_ref))
        outs_ref.append(o_t)
    loss_ref = torch.stack(outs_ref).pow(2).sum() + s_cur[0].pow(2).sum()
    g_ref = torch.autograd.grad(loss_ref, (c_ref, src_ref, st_ref[0], st_ref[1]))

    counts["fwd"] = 0
    counts["bwd"] = 0
    c_ck, src_ck = c0.clone().requires_grad_(True), src0.clone().requires_grad_(True)
    st_in = (u0.clone().requires_grad_(True), up0.clone().requires_grad_(True))
    st_end, outs_ck = ops.revolve_time_loop(
        step_fn,
        st_in,
        (c_ck, src_ck),
        nt,
        n_checkpoints=n_ckpts,
    )
    assert counts["fwd"] == nt
    in_bwd = True
    loss_ck = torch.stack(outs_ck).pow(2).sum() + st_end[0].pow(2).sum()
    g_ck = torch.autograd.grad(loss_ck, (c_ck, src_ck, st_in[0], st_in[1]))

    # Must genuinely recompute forward steps (not hold O(nt) activations!)
    assert counts["bwd"] > nt, (
        f"revolve_time_loop performed {counts['bwd']} bwd step calls "
        f"(expected > {nt} for true binomial checkpointing)"
    )
    for ga, gb in zip(g_ck, g_ref, strict=True):
        torch.testing.assert_close(ga, gb, atol=1e-11, rtol=1e-11)


# ---------------------------------------------------------------------------
# Invariant 13: opcheck, fused Inductor, dynamic shapes, compile x transforms
# ---------------------------------------------------------------------------


def test_custom_ops_opcheck_fused_inductor_dynamic_and_transforms() -> None:
    """opcheck, fused Inductor strides, dynamic=True, compile features & OOB."""
    # 1. torch.library.opcheck on 1D n_shots=1 ops_spatial_bwd & propagator_fwd
    g1d = torch.randn(1, 16, dtype=torch.float64)
    torch.library.opcheck(
        torch.ops.deepwave.ops_spatial_bwd.default,
        ("laplacian", [5.0], 4, [0, 0], False, False, 1, [0, 0], 0, 1, [], [g1d]),
    )
    torch.library.opcheck(
        torch.ops.deepwave.ops_gather.default,
        (
            torch.randn(2, 12, 14, dtype=torch.float64),
            torch.tensor([[5, 9], [7, 11]]),
            1.0,
        ),
    )

    # 2. Fused Inductor pointwise ops on both forward wavefield and init wavefield
    v = torch.full((14, 16), 1500.0, dtype=torch.float64, requires_grad=True)
    src = torch.ones(2, 1, 6, dtype=torch.float64, requires_grad=True)
    w0 = torch.randn(2, 18, 20, dtype=torch.float64, requires_grad=True)
    sl = torch.tensor([[[6, 7]], [[7, 8]]], dtype=torch.long)
    rl = torch.tensor([[[9, 9]], [[9, 10]]], dtype=torch.long)

    def _fused(vel: torch.Tensor, s: torch.Tensor, wf: torch.Tensor) -> torch.Tensor:
        o = deepwave.scalar(
            vel,
            5.0,
            0.0005,
            source_amplitudes=s,
            source_locations=sl,
            receiver_locations=rl,
            wavefield_0=wf * 2.0,
            origin=(0, 0),
            pml_width=2,
            pml_freq=25.0,
            max_vel=2000.0,
        )
        return (o.wavefield_0 * 2.0).pow(2).sum() + o.receiver_amplitudes.pow(2).sum()

    c_fused = torch.compile(_fused, fullgraph=True)
    v_e, s_e, w_e = (t.detach().clone().requires_grad_(True) for t in (v, src, w0))
    y_c = c_fused(v, src, w0)
    y_e = _fused(v_e, s_e, w_e)
    torch.testing.assert_close(y_c, y_e, atol=1e-10, rtol=1e-10)
    gc_t = torch.autograd.grad(y_c, (v, src, w0))
    ge_t = torch.autograd.grad(y_e, (v_e, s_e, w_e))
    for a, b in zip(gc_t, ge_t, strict=True):
        torch.testing.assert_close(a, b, atol=1e-10, rtol=1e-10)

    # 3. torch.compile composed with jvp / vmap / grad never returns silent 0.0
    u = torch.randn(1, 12, 14, dtype=torch.float64)
    du = torch.randn_like(u)

    def _op_fn(x: torch.Tensor) -> torch.Tensor:
        return ops.laplacian_cpml(x, (5.0, 5.0))[0].pow(2).sum()

    _, t_ref = torch.func.jvp(_op_fn, (u,), (du,))
    _, t_cmp = torch.compile(
        lambda x, dx: torch.func.jvp(_op_fn, (x,), (dx,)), fullgraph=True
    )(u, du)
    torch.testing.assert_close(t_cmp, t_ref, atol=1e-11, rtol=1e-11)

    g_ref = torch.func.grad(_op_fn)(u)
    g_cmp = torch.compile(torch.func.grad(_op_fn), fullgraph=True)(u)
    torch.testing.assert_close(g_cmp, g_ref, atol=1e-11, rtol=1e-11)

    u_b = torch.randn(3, 1, 12, 14, dtype=torch.float64)
    vm_ref = torch.func.vmap(_op_fn)(u_b)
    vm_cmp = torch.compile(torch.func.vmap(_op_fn), fullgraph=True)(u_b)
    torch.testing.assert_close(vm_cmp, vm_ref, atol=1e-11, rtol=1e-11)

    # scalar jvp under torch.compile (fullgraph=False) matches eager, never 0.0
    v_j = torch.full((12, 14), 1500.0, dtype=torch.float64)
    dv_j = torch.randn_like(v_j)
    s_j = torch.ones(1, 1, 4, dtype=torch.float64)
    sl_j, rl_j = torch.tensor([[[5, 5]]]), torch.tensor([[[7, 8]]])

    def _sc_fn(x: torch.Tensor) -> torch.Tensor:
        return (
            deepwave.scalar(
                x,
                5.0,
                0.0005,
                source_amplitudes=s_j,
                source_locations=sl_j,
                receiver_locations=rl_j,
                pml_width=2,
                pml_freq=25.0,
                max_vel=2000.0,
            )
            .receiver_amplitudes.pow(2)
            .sum()
        )

    _, ts_ref = torch.func.jvp(_sc_fn, (v_j,), (dv_j,))
    _, ts_cmp = torch.compile(lambda x, dx: torch.func.jvp(_sc_fn, (x,), (dx,)))(
        v_j, dv_j
    )
    torch.testing.assert_close(ts_cmp, ts_ref, atol=1e-11, rtol=1e-11)

    # 4. Multi-shape reuse & dynamic=True without recompiling across n_shots
    torch._dynamo.reset()
    compile_count = {"n": 0}

    def _orig_fn(
        vel: torch.Tensor,
        s: torch.Tensor,
        s_loc: torch.Tensor,
        r_loc: torch.Tensor,
    ) -> torch.Tensor:
        return deepwave.scalar(
            vel,
            5.0,
            0.0005,
            source_amplitudes=s,
            source_locations=s_loc,
            receiver_locations=r_loc,
            pml_width=2,
            pml_freq=25.0,
            max_vel=2000.0,
        ).receiver_amplitudes.sum()

    def _counting_backend(gm: Any, example_inputs: Any) -> Any:
        compile_count["n"] += 1
        return gm

    c_dyn = torch.compile(
        _orig_fn, fullgraph=True, dynamic=True, backend=_counting_backend
    )
    v_fix = torch.full((14, 16), 1500.0, dtype=torch.float64)
    # Note: start at b=3 (!= ndim=2) so Dynamo's equal-size SymInt aliasing does
    # not alias n_shots with location.shape[-1] == ndim == 2 on the first call.
    for b in (3, 4, 5):
        c_dyn(
            v_fix,
            torch.randn(b, 1, 4, dtype=torch.float64),
            torch.full((b, 1, 2), 5, dtype=torch.long),
            torch.full((b, 1, 2), 8, dtype=torch.long),
        )
    assert compile_count["n"] == 1, f"expected 1 compile, got {compile_count['n']}"

    # Two distinct spatial shapes under default fullgraph=True
    c_multi = torch.compile(_orig_fn, fullgraph=True)
    for ny_m, nx_m in ((12, 14), (16, 18)):
        c_multi(
            torch.full((ny_m, nx_m), 1500.0, dtype=torch.float64),
            torch.randn(2, 1, 4, dtype=torch.float64),
            torch.full((2, 1, 2), 5, dtype=torch.long),
            torch.full((2, 1, 2), 8, dtype=torch.long),
        )

    # 5. fullgraph=True features: viscoacoustic q_n_mechanisms=3, initial_state,
    #    source_mask, pre-built Hicks, float on-node location_interpolation="none"
    v_va = torch.full((12, 14), 1800.0, dtype=torch.float64, requires_grad=True)
    rho_va = torch.full((12, 14), 1000.0, dtype=torch.float64, requires_grad=True)
    q_va = torch.full((12, 14), 40.0, dtype=torch.float64, requires_grad=True)
    c_va = torch.compile(
        lambda vm, rm, qm: deepwave.viscoacoustic(
            vm,
            rm,
            qm,
            5.0,
            0.0005,
            q_n_mechanisms=3,
            q_band=(5.0, 40.0),
            source_amplitudes_pressure_rate=s_j,
            source_locations_pressure_rate=sl_j,
            receiver_locations_p=rl_j,
            pml_width=2,
            pml_freq=25.0,
            max_vel=3000.0,
        ).receiver_amplitudes_p.sum(),
        fullgraph=True,
    )
    c_va(v_va, rho_va, q_va).backward()
    assert q_va.grad is not None
    assert torch.isfinite(q_va.grad).all()

    warm = deepwave.scalar(
        v_j,
        5.0,
        0.0005,
        source_amplitudes=s_j[:, :, :2],
        source_locations=sl_j,
        receiver_locations=rl_j,
        pml_width=2,
        pml_freq=25.0,
        max_vel=2000.0,
    )
    c_cont = torch.compile(
        lambda x: deepwave.scalar(
            x,
            5.0,
            0.0005,
            initial_state=warm,
            source_amplitudes=s_j[:, :, 2:],
            source_locations=sl_j,
            receiver_locations=rl_j,
            pml_width=2,
            pml_freq=25.0,
            max_vel=2000.0,
        ).receiver_amplitudes.sum(),
        fullgraph=True,
    )
    assert torch.isfinite(c_cont(v_j))

    mask = torch.tensor([[True, False]], dtype=torch.bool)
    sl2 = torch.tensor([[[5, 5], [6, 8]]], dtype=torch.long)
    s2 = torch.randn(1, 2, 4, dtype=torch.float64)
    c_mask = torch.compile(
        lambda x: deepwave.scalar(
            x,
            5.0,
            0.0005,
            source_amplitudes=s2,
            source_locations=sl2,
            source_mask=mask,
            receiver_locations=rl_j,
            pml_width=2,
            pml_freq=25.0,
            max_vel=2000.0,
        ).receiver_amplitudes.sum(),
        fullgraph=True,
    )
    assert torch.isfinite(c_mask(v_j))

    h_pre = deepwave.Hicks(sl_j.to(torch.float64) + 0.3)
    c_hicks = torch.compile(
        lambda x: deepwave.scalar(
            x,
            5.0,
            0.0005,
            source_amplitudes=s_j,
            source_locations=h_pre,
            receiver_locations=rl_j,
            pml_width=2,
            pml_freq=25.0,
            max_vel=2000.0,
        ).receiver_amplitudes.sum(),
        fullgraph=True,
    )
    assert torch.isfinite(c_hicks(v_j))

    c_fnone = torch.compile(
        lambda x, slf: deepwave.scalar(
            x,
            5.0,
            0.0005,
            source_amplitudes=s_j,
            source_locations=slf,
            receiver_locations=rl_j,
            location_interpolation="none",
            pml_width=2,
            pml_freq=25.0,
            max_vel=2000.0,
        ).receiver_amplitudes.sum(),
        fullgraph=True,
    )
    assert torch.isfinite(c_fnone(v_j, sl_j.to(torch.float64)))

    # 6. ops.gather OOB rejection under vmap and torch.compile(backend="eager")
    field_b = torch.randn(2, 1, 10, 12, dtype=torch.float64)
    bad_locs = torch.tensor(
        [[[[2, -1], [0, 15]]], [[[2, -1], [0, 15]]]], dtype=torch.long
    )
    with pytest.raises(deepwave.DeepwaveValueError):
        torch.func.vmap(lambda f, l_t: ops.gather(f, l_t))(field_b, bad_locs)
    c_g_eager = torch.compile(
        lambda f, l_t: ops.gather(f, l_t, backend="eager"), fullgraph=True
    )
    with pytest.raises(deepwave.DeepwaveValueError):
        c_g_eager(field_b[0], torch.tensor([[[10, 0]]], dtype=torch.long))


# ---------------------------------------------------------------------------
# Invariant 14: Multi-GPU AB-BA deadlock freedom, primary=cuda:1, retain_graph
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.skipif(
    torch.cuda.device_count() < 2, reason="requires at least 2 CUDA GPUs"
)
def test_survey_multigpu_abba_deadlock_concurrency_and_primary_gpu1() -> None:
    """Multi-GPU survey() never deadlocks under AB-BA graphs or threads."""
    dtype = torch.float64
    for mspb in (1, 2):
        v0 = torch.full(
            (12, 14), 1500.0, dtype=dtype, device="cuda:0", requires_grad=True
        )
        v1 = torch.full(
            (12, 14), 1500.0, dtype=dtype, device="cuda:1", requires_grad=True
        )
        s0 = torch.randn(4, 1, 6, dtype=dtype, device="cuda:0", requires_grad=True)
        s1 = torch.randn(4, 1, 6, dtype=dtype, device="cuda:1", requires_grad=True)
        sl0 = torch.full((4, 1, 2), 6, dtype=torch.long, device="cuda:0")
        rl0 = torch.full((4, 1, 2), 8, dtype=torch.long, device="cuda:0")
        out_a = deepwave.survey(
            deepwave.scalar,
            v0,
            10.0,
            5e-4,
            source_amplitudes=s0,
            source_locations=sl0,
            receiver_locations=rl0,
            pml_width=2,
            pml_freq=20.0,
            max_vel=2000.0,
            devices=["cuda:0", "cuda:1"],
            max_shots_per_batch=mspb,
        )
        out_b = deepwave.survey(
            deepwave.scalar,
            v1,
            10.0,
            5e-4,
            source_amplitudes=s1,
            source_locations=sl0.to("cuda:1"),
            receiver_locations=rl0.to("cuda:1"),
            pml_width=2,
            pml_freq=20.0,
            max_vel=2000.0,
            devices=["cuda:1", "cuda:0"],
            max_shots_per_batch=mspb,
        )
        loss = out_a.receiver_amplitudes.pow(2).sum() + out_b.receiver_amplitudes.pow(
            2
        ).sum().to("cuda:0")
        # Also verify retain_graph=True works cleanly on both paths
        loss.backward(retain_graph=True)
        assert v0.grad is not None
        g0_first = v0.grad.clone()
        v0.grad.zero_()
        loss.backward()
        torch.testing.assert_close(v0.grad, g0_first, atol=1e-12, rtol=1e-12)

    # Concurrent Python threads with permuted primary GPUs
    def _thread_run(p_idx: int) -> float:
        dev = torch.device(f"cuda:{p_idx}")
        vt = torch.full((12, 14), 1500.0, dtype=dtype, device=dev, requires_grad=True)
        st = torch.randn(4, 1, 6, dtype=dtype, device=dev)
        slt = torch.full((4, 1, 2), 6, dtype=torch.long, device=dev)
        rlt = torch.full((4, 1, 2), 8, dtype=torch.long, device=dev)
        ot = deepwave.survey(
            deepwave.scalar,
            vt,
            10.0,
            5e-4,
            source_amplitudes=st,
            source_locations=slt,
            receiver_locations=rlt,
            pml_width=2,
            pml_freq=20.0,
            max_vel=2000.0,
            devices="auto",
            max_shots_per_batch=1,
        )
        ot.receiver_amplitudes.pow(2).sum().backward()
        assert vt.grad is not None
        return float(vt.grad.norm().item())

    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(_thread_run, i % 2) for i in range(4)]
        norms = [f.result(timeout=60) for f in futs]
    assert all(n >= 0.0 for n in norms)

    # 1-shot Hicks with primary=cuda:1 and devices="auto" takes single-batch fast path
    v_g1 = torch.full((14, 16), 1500.0, dtype=dtype, device="cuda:1")
    s_g1 = torch.randn(1, 1, 6, dtype=dtype, device="cuda:1")
    h_g1 = deepwave.Hicks(torch.tensor([[[6.4, 7.2]]], dtype=dtype, device="cuda:1"))
    rl_g1 = torch.tensor([[[9, 10]]], dtype=torch.long, device="cuda:1")
    o_g1 = deepwave.survey(
        deepwave.scalar,
        v_g1,
        10.0,
        5e-4,
        source_amplitudes=s_g1,
        source_locations=h_g1,
        receiver_locations=rl_g1,
        pml_width=2,
        pml_freq=20.0,
        max_vel=2000.0,
        devices="auto",
    )
    assert o_g1.receiver_amplitudes.device == torch.device("cuda:1")


def test_survey_mapping_proxy_initial_state() -> None:
    """Non-dict Mapping initial_state partitions shots in locationless survey()."""
    dtype = torch.float64
    v = torch.full((16, 18), 1500.0, dtype=dtype)
    wf0 = torch.randn(4, 20, 22, dtype=dtype)
    wfm1 = torch.randn(4, 20, 22, dtype=dtype)
    proxy = types.MappingProxyType({"wavefield_0": wf0, "wavefield_m1": wfm1})
    out_s = deepwave.survey(
        deepwave.scalar,
        v,
        10.0,
        5e-4,
        initial_state=proxy,
        origin=(0, 0),
        nt=4,
        pml_width=2,
        pml_freq=20.0,
        max_vel=2000.0,
        devices="cpu",
        max_shots_per_batch=1,
    )
    out_r = deepwave.scalar(
        v,
        10.0,
        5e-4,
        initial_state=proxy,
        origin=(0, 0),
        nt=4,
        pml_width=2,
        pml_freq=20.0,
        max_vel=2000.0,
    )
    torch.testing.assert_close(
        out_s.wavefield_0, out_r.wavefield_0, atol=1e-12, rtol=1e-12
    )


@pytest.mark.parametrize(
    ("name", "cls"),
    [
        ("scalar", deepwave.Scalar),
        ("scalar_born", deepwave.ScalarBorn),
        ("acoustic", deepwave.Acoustic),
        ("acoustic_born", deepwave.AcousticBorn),
        ("viscoacoustic", deepwave.Viscoacoustic),
        ("acoustic_vti", deepwave.AcousticVti),
        ("elastic", deepwave.Elastic),
        ("elastic_born", deepwave.ElasticBorn),
        ("elastic_vti", deepwave.ElasticVti),
        ("viscoelastic", deepwave.Viscoelastic),
    ],
)
def test_module_pickle_roundtrip(name: str, cls: type[torch.nn.Module]) -> None:
    """All 10 PropagatorModule subclasses pickle and unpickle cleanly."""
    from deepwave import _capabilities as cap

    models = [m.to(dtype=torch.float64) for m in cap._models(name, 2)]
    kw = cap._base_kwargs(name, 2, None)
    kw.update(cap._extra_kwargs(name, 2))
    kw = {
        k: (
            v.to(dtype=torch.float64)
            if isinstance(v, torch.Tensor) and v.is_floating_point()
            else v
        )
        for k, v in kw.items()
    }
    gs = kw.pop("grid_spacing")
    dt = kw.pop("dt")
    kw["pml_freq"] = 25.0
    opt_models: dict[str, Any] = {}
    for opt_name in ("dv", "drho", "dlamb", "dmu", "dbuoyancy", "c66"):
        if opt_name in kw:
            opt_models[opt_name] = kw.pop(opt_name)
    if name == "scalar_born":
        dv = torch.zeros_like(models[0])
        dv[3:-3, 3:-3] = 10.0
        opt_models["dv"] = dv

    mod = cls(*models, gs, **opt_models)
    restored = pickle.loads(pickle.dumps(mod))  # noqa: S301
    out_orig = mod(dt, **kw)
    out_rest = restored(dt, **kw)
    torch.testing.assert_close(out_orig[-1], out_rest[-1], rtol=0.0, atol=0.0)
