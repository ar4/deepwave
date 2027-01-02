"""Comprehensive regression, opcheck, ABI, CUDA Graph, and typing tests.

Covers:
  - Runtime ``typing.get_type_hints()`` across every public export in
    ``deepwave.__all__``, ``deepwave.ops.__all__``, and public submodules.
  - ``torch.library.opcheck`` across all 8 registered custom ops.
  - Regressions for Step 1 & Step 2 Python and native safety fixes (uniform
    checkpointing fingerprint retention, ``gsls_fit_weights`` under a CUDA
    default device, ``plan()`` BF16 rejection on eager/compile, ``ops``
    omitted ``pml_width`` with ``pml_profiles``, ``survey()`` multi-microbatch
    metadata and validation, ``cosine_taper_end`` on a leaf with
    ``requires_grad=True``, and GPU FP32 subnormal INT8 storage parity).
  - Mutated-input CUDA Graph replay plus BF16/INT8 and 3-D CUDA Graph capture.
  - Corrupt ``.dwfb`` fatbin parser error codes ``-1..-5`` (isolated subprocess)
    and C ABI ``dw_execute`` / ``dw_op_apply`` defensive boundary checks.
  - ``deepwave.ops`` accuracies ``{2, 6, 8}``, 1-D/3-D ``apply_boundary``,
    ``revolve_time_loop`` edge cases, ``Hicks(differentiable=True)`` 1-D/3-D
    and staggered compiled-vs-eager ``float64`` autograd parity, and
    ``misfits`` / ``time_dispersion`` CUDA & zero-input parity.
"""

from __future__ import annotations

import ctypes
import inspect
import json
import struct
import subprocess
import sys
import typing
import warnings
from typing import TYPE_CHECKING, Any

import pytest
import torch

import deepwave
from deepwave import (
    _engine,
    anisotropy,
    attenuation,
    das,
    discretisation,
    misfits,
    ops,
    time_dispersion,
    transducers,
    wavefields,
    wavelets,
)
from deepwave._engine import native as _native
from deepwave._location_interpolation import Hicks
from deepwave._physics.gsls import gsls_fit_weights

if TYPE_CHECKING:
    from pathlib import Path

_CUDA_AVAILABLE = torch.cuda.is_available() and _native.cuda_available()


# ---------------------------------------------------------------------------
# 1. Runtime typing.get_type_hints() across ALL public exports
# ---------------------------------------------------------------------------


def test_get_type_hints_resolves_all_public_exports() -> None:
    """Every public callable/class resolves cleanly under ``typing.get_type_hints``."""
    modules_to_check = (
        ("deepwave", deepwave),
        ("deepwave.ops", ops),
        ("deepwave.anisotropy", anisotropy),
        ("deepwave.attenuation", attenuation),
        ("deepwave.checkpointing", deepwave.checkpointing),
        ("deepwave.das", das),
        ("deepwave.diagnostics", deepwave.diagnostics),
        ("deepwave.discretisation", discretisation),
        ("deepwave.introspection", deepwave.introspection),
        ("deepwave.misfits", misfits),
        ("deepwave.time_dispersion", time_dispersion),
        ("deepwave.transducers", transducers),
        ("deepwave.wavefields", wavefields),
        ("deepwave.wavelets", wavelets),
    )
    failures: list[str] = []
    checked = 0

    def _check(label: str, obj: Any) -> None:
        nonlocal checked
        try:
            typing.get_type_hints(obj)
            checked += 1
        except Exception as exc:  # noqa: BLE001 -- aggregate every broken target
            failures.append(f"{label}: {type(exc).__name__}: {exc}")

    for mod_label, mod in modules_to_check:
        for name in getattr(mod, "__all__", ()):
            obj = getattr(mod, name)
            if inspect.isfunction(obj):
                _check(f"{mod_label}.{name}", obj)
            elif inspect.isclass(obj):
                if getattr(obj, "__annotations__", None):
                    _check(f"{mod_label}.{name}", obj)
                if inspect.isfunction(getattr(obj, "__init__", None)):
                    _check(f"{mod_label}.{name}.__init__", obj.__init__)
                if issubclass(obj, torch.nn.Module) and inspect.isfunction(
                    getattr(obj, "forward", None)
                ):
                    _check(f"{mod_label}.{name}.forward", obj.forward)

    assert checked >= 80, f"expected broad public coverage, checked only {checked}"
    assert not failures, "get_type_hints failed on:\n  " + "\n  ".join(failures)


# ---------------------------------------------------------------------------
# 2. torch.library.opcheck across ALL 8 custom ops
# ---------------------------------------------------------------------------


def test_torch_library_opcheck_all_eight_custom_ops() -> None:
    """All 8 registered ``deepwave::*`` custom ops pass ``torch.library.opcheck``."""
    op_ns = torch.ops.deepwave
    # 1. validate_ops_locations
    torch.library.opcheck(
        op_ns.validate_ops_locations.default,
        (torch.tensor([[1, 3], [2, 4]], dtype=torch.long), 16),
    )
    # 2. validate_locations
    torch.library.opcheck(
        op_ns.validate_locations.default,
        (torch.tensor([[1, 3], [2, 4]], dtype=torch.long), "source", 16),
    )
    # 3 & 4. ops_scatter_add & ops_gather
    field = torch.randn(2, 10, 12, dtype=torch.float64)
    flat_loc = torch.tensor([[14, 27], [15, 29]], dtype=torch.long)
    amps = torch.randn(2, 2, dtype=torch.float64)
    torch.library.opcheck(op_ns.ops_scatter_add.default, (field, amps, flat_loc, 1.0))
    torch.library.opcheck(op_ns.ops_gather.default, (field, flat_loc, 1.0))

    # 5 & 6. ops_spatial_fwd & ops_spatial_bwd
    u1d = torch.randn(1, 16, dtype=torch.float64)
    torch.library.opcheck(
        op_ns.ops_spatial_fwd.default,
        ("laplacian", [5.0], 4, [0, 0], False, False, 1, [0, 0], 0, [], [u1d]),
    )
    torch.library.opcheck(
        op_ns.ops_spatial_bwd.default,
        ("laplacian", [5.0], 4, [0, 0], False, False, 1, [0, 0], 0, 1, [], [u1d]),
    )

    # 7 & 8. propagator_fwd & propagator_bwd (2-D scalar with active snapshot)
    ny, nx, nt = 14, 14, 4
    v = torch.full((ny, nx), 1500.0, dtype=torch.float64)
    sa = torch.randn(nt, 1, 1, dtype=torch.float64)
    si = torch.tensor([[7 * nx + 7]], dtype=torch.long)
    ri = torch.tensor([[7 * nx + 8]], dtype=torch.long)
    pprof = [torch.zeros(ny, dtype=torch.float64)] * 3 + [
        torch.zeros(nx, dtype=torch.float64)
    ] * 3
    wfs = [torch.empty(0, dtype=torch.float64) for _ in range(6)]
    fwd_args = (
        "scalar",
        [5.0, 5.0],
        0.0005,
        nt,
        1,
        2,
        [2, 2, 2, 2],
        1,
        "device",
        0,
        [0, 0, 0, 0],
        False,
        1,
        True,
        [1],
        [1],
        [0] * 6,
        pprof,
        [v],
        [sa],
        [si],
        [ri],
        wfs,
    )
    torch.library.opcheck(op_ns.propagator_fwd.default, fwd_args)

    fwd_outs = op_ns.propagator_fwd.default(*fwd_args)
    snapshots = fwd_outs[7:]  # 6 wavefields + 1 receiver + snapshots
    g_wfs = [torch.zeros_like(t) for t in fwd_outs[:6]]
    g_recs = [torch.randn_like(fwd_outs[6])]
    bwd_args = (
        "scalar",
        [5.0, 5.0],
        0.0005,
        nt,
        1,
        2,
        [2, 2, 2, 2],
        1,
        "device",
        0,
        [0, 0, 0, 0],
        False,
        1,
        [1],
        [1],
        [0] * 6,
        pprof,
        [v],
        [sa],
        [si],
        [ri],
        wfs,
        snapshots,
        g_wfs,
        g_recs,
    )
    torch.library.opcheck(op_ns.propagator_bwd.default, bwd_args)


# ---------------------------------------------------------------------------
# 3. Step 1 & Step 2 bug-fix regressions
# ---------------------------------------------------------------------------


def test_uniform_checkpointing_fingerprint_retains_no_tensors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Uniform checkpointing strips ``_tensors={}`` from its saved fingerprint."""
    seen_aux: list[deepwave.AuxiliaryState] = []
    orig_from_flat = deepwave.AuxiliaryState._from_flat

    @classmethod  # type: ignore[misc]
    def _spy(cls: Any, tensors: Any, template: Any = None) -> Any:
        if template is not None:
            seen_aux.append(template)
        return orig_from_flat(tensors, template)

    monkeypatch.setattr(deepwave.AuxiliaryState, "_from_flat", _spy)
    v = torch.full((14, 14), 1500.0, dtype=torch.float64, requires_grad=True)
    amp = torch.randn(1, 1, 8, dtype=torch.float64, requires_grad=True)
    sl = torch.tensor([[[7, 7]]])
    rl = torch.tensor([[[7, 9]]])
    out = deepwave.scalar(
        v,
        5.0,
        0.001,
        source_amplitudes=amp,
        source_locations=sl,
        receiver_locations=rl,
        pml_width=2,
        pml_freq=25.0,
        accuracy=2,
        checkpoint_segments=2,
    )
    out.receiver_amplitudes.pow(2).sum().backward()
    assert seen_aux, "expected segment continuation to construct AuxiliaryState"
    assert all(len(t._tensors) == 0 for t in seen_aux)


@pytest.mark.gpu
def test_gsls_fit_weights_safe_under_cuda_default_device() -> None:
    """``gsls_fit_weights`` builds CPU numpy/torch intermediates under CUDA default."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    with torch.device("cuda"):
        fl, weights = gsls_fit_weights(
            (5.0, 50.0), 3, torch.float64, torch.device("cuda")
        )
    assert fl.shape == (3,)
    assert weights.shape == (3,)
    assert torch.isfinite(fl).all()
    assert bool((fl > 0).all())
    assert torch.isfinite(weights).all()
    assert bool((weights > 0).all())


@pytest.mark.parametrize("backend", ["eager", "torch_compile"])
def test_plan_rejects_bfloat16_storage_on_non_compiled_backends(backend: str) -> None:
    """``deepwave.plan()`` rejects ``bfloat16`` storage on eager and compile."""
    v = torch.full((12, 12), 1500.0, dtype=torch.float32, requires_grad=True)
    amp = torch.zeros(1, 1, 4, dtype=torch.float32)
    sl = torch.tensor([[[6, 6]]])
    with warnings.catch_warnings():
        if backend == "torch_compile":
            warnings.filterwarnings("ignore", category=deepwave.DeepwaveFutureWarning)
        with pytest.raises(deepwave.DeepwaveRuntimeError, match="bfloat16"):
            deepwave.plan(
                deepwave.scalar,
                v,
                5.0,
                0.001,
                source_amplitudes=amp,
                source_locations=sl,
                pml_width=2,
                pml_freq=25.0,
                accuracy=2,
                backend=backend,
                storage=deepwave.Storage(dtype=torch.bfloat16),
            )


def test_ops_reject_pml_profiles_without_pml_width_but_allow_zero() -> None:
    """Spatial ops require ``pml_width`` when ``pml_profiles`` is passed."""
    u = torch.randn(1, 12, 12, dtype=torch.float64)
    profs3 = ops.cpml_profiles(
        (12, 12),
        (5.0, 5.0),
        0.001,
        1500.0,
        pml_width=2,
        accuracy=2,
        pml_freq=25.0,
        grid="scalar",
        dtype=torch.float64,
    )
    profs2 = [profs3[0], profs3[1], profs3[3], profs3[4]]
    profs4 = ops.cpml_profiles(
        (12, 12),
        (5.0, 5.0),
        0.001,
        1500.0,
        pml_width=2,
        accuracy=2,
        pml_freq=25.0,
        grid="elastic",
        dtype=torch.float64,
    )
    with pytest.raises(deepwave.DeepwaveValueError, match="pml_width"):
        ops.laplacian_cpml(u, 5.0, accuracy=2, pml_profiles=profs3)
    with pytest.raises(deepwave.DeepwaveValueError, match="pml_width"):
        ops.staggered_grad_cpml(u, 5.0, accuracy=2, pml_profiles=profs2)
    with pytest.raises(deepwave.DeepwaveValueError, match="pml_width"):
        ops.staggered_div_cpml((u, u), 5.0, accuracy=2, pml_profiles=profs2)
    with pytest.raises(deepwave.DeepwaveValueError, match="pml_width"):
        ops.stress_divergence_cpml((u, u), (u,), 5.0, accuracy=2, pml_profiles=profs4)
    with pytest.raises(deepwave.DeepwaveValueError, match="pml_width"):
        ops.symmetric_strain_rate_cpml((u, u), 5.0, accuracy=2, pml_profiles=profs4)

    # Explicit pml_width=0 remains valid
    lap, _, _ = ops.laplacian_cpml(u, 5.0, accuracy=2, pml_profiles=profs3, pml_width=0)
    assert lap.shape == u.shape


def test_cosine_taper_end_differentiable_on_leaf_tensor() -> None:
    """``cosine_taper_end`` works out-of-place on a leaf with ``requires_grad=True``."""
    x = torch.ones(2, 16, dtype=torch.float64, requires_grad=True)
    y = _engine.cosine_taper_end(x, 4)
    assert y.shape == x.shape
    y.pow(2).sum().backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()
    assert x.grad[0, 0].item() == pytest.approx(2.0)
    assert x.grad[0, -1].item() == pytest.approx(0.0, abs=1e-12)


@pytest.mark.gpu
def test_gpu_fp32_subnormal_int8_storage_matches_cpu() -> None:
    """GPU INT8 block codec keeps ``--ftz=false`` so FP32 subnormals match CPU."""
    if not _CUDA_AVAILABLE:
        pytest.skip("CUDA required")
    v_cpu = torch.full((16, 16), 1500.0, dtype=torch.float32, requires_grad=True)
    amp_cpu = torch.full((1, 1, 8), 1e-40, dtype=torch.float32)
    sl = torch.tensor([[[8, 8]]])
    rl = torch.tensor([[[8, 10]]])
    out_cpu = deepwave.scalar(
        v_cpu,
        5.0,
        0.001,
        source_amplitudes=amp_cpu,
        source_locations=sl,
        receiver_locations=rl,
        pml_width=4,
        pml_freq=25.0,
        accuracy=2,
        storage_compression=True,
    )
    (out_cpu.receiver_amplitudes * 1e35).sum().backward()

    v_gpu = torch.full(
        (16, 16), 1500.0, dtype=torch.float32, device="cuda", requires_grad=True
    )
    out_gpu = deepwave.scalar(
        v_gpu,
        5.0,
        0.001,
        source_amplitudes=amp_cpu.cuda(),
        source_locations=sl.cuda(),
        receiver_locations=rl.cuda(),
        pml_width=4,
        pml_freq=25.0,
        accuracy=2,
        storage_compression=True,
    )
    (out_gpu.receiver_amplitudes * 1e35).sum().backward()

    assert v_cpu.grad is not None
    assert v_gpu.grad is not None
    assert v_gpu.grad.abs().max().item() > 1e-10, "GPU flushed subnormals to zero"
    torch.testing.assert_close(v_gpu.grad.cpu(), v_cpu.grad, rtol=1e-4, atol=1e-12)


def test_survey_validation_and_multi_microbatch_runinfo(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """``survey()`` validates ``memory_fraction`` and reports accurate ``RunInfo``."""
    v = torch.full((14, 14), 1500.0, dtype=torch.float32, requires_grad=True)
    amp = torch.randn(4, 1, 6, dtype=torch.float32)
    sl = torch.tensor([[[7, 7]]] * 4)
    rl = torch.tensor([[[7, 9]]] * 4)

    for bad_frac in (0.0, -0.5, 1.5, float("nan"), float("inf"), True):
        with pytest.raises((deepwave.DeepwaveValueError, deepwave.DeepwaveTypeError)):
            deepwave.survey(
                deepwave.scalar,
                v,
                5.0,
                0.001,
                source_amplitudes=amp,
                source_locations=sl,
                receiver_locations=rl,
                pml_width=2,
                pml_freq=25.0,
                accuracy=2,
                devices="cpu",
                memory_fraction=bad_frac,  # type: ignore[arg-type]
            )

    # Multi-microbatch RunInfo preserves resolved storage & lossy_compression_used
    out = deepwave.survey(
        deepwave.scalar,
        v,
        5.0,
        0.001,
        source_amplitudes=amp,
        source_locations=sl,
        receiver_locations=rl,
        pml_width=2,
        pml_freq=25.0,
        accuracy=2,
        devices="cpu",
        max_shots_per_batch=2,
        storage=deepwave.Storage(mode="device", lossy_compression=True),
    )
    assert out.info.storage == deepwave.Storage(mode="device", lossy_compression=True)
    assert out.info.lossy_compression_used is True

    # Multi-microbatching refuses explicit Hicks objects, while accepting float coords
    hicks_sl = Hicks(torch.tensor([[[7.25, 7.25]]] * 4, dtype=torch.float32))
    with pytest.raises(deepwave.DeepwaveNotImplementedError, match="Hicks"):
        deepwave.survey(
            deepwave.scalar,
            v,
            5.0,
            0.001,
            source_amplitudes=amp,
            source_locations=hicks_sl,
            receiver_locations=rl,
            pml_width=2,
            pml_freq=25.0,
            accuracy=2,
            devices="cpu",
            max_shots_per_batch=2,
        )

    # Disk storage + float coordinates under multi-microbatching
    float_sl = torch.tensor([[[7.25, 7.25]]] * 4, dtype=torch.float32)
    out_disk = deepwave.survey(
        deepwave.scalar,
        v,
        5.0,
        0.001,
        source_amplitudes=amp,
        source_locations=float_sl,
        receiver_locations=rl,
        pml_width=2,
        pml_freq=25.0,
        accuracy=2,
        devices="cpu",
        max_shots_per_batch=2,
        storage=deepwave.Storage(mode="disk", path=tmp_path),
    )
    assert out_disk.info.storage is not None
    assert out_disk.info.storage.mode == "disk"
    assert out_disk.info.location_interpolation_used == "hicks"

    # Conflicting storage spellings still rejected through survey()
    with pytest.raises(deepwave.DeepwaveValueError, match="storage"):
        deepwave.survey(
            deepwave.scalar,
            v,
            5.0,
            0.001,
            source_amplitudes=amp,
            source_locations=sl,
            receiver_locations=rl,
            pml_width=2,
            pml_freq=25.0,
            accuracy=2,
            devices="cpu",
            storage="cpu",
            storage_mode="device",
        )

    # Monkeypatched mem_get_info exercises auto micro-batch sizing on CUDA devices
    if _CUDA_AVAILABLE:
        monkeypatch.setattr(
            torch.cuda,
            "mem_get_info",
            lambda _dev=None: (1024, 2 * 1024**3),
        )
        out_auto = deepwave.survey(
            deepwave.scalar,
            v.detach().cuda(),
            5.0,
            0.001,
            source_amplitudes=amp.cuda(),
            source_locations=sl.cuda(),
            receiver_locations=rl.cuda(),
            pml_width=2,
            pml_freq=25.0,
            accuracy=2,
            devices="cuda:0",
            max_shots_per_batch="auto",
        )
        assert out_auto.receiver_amplitudes.shape == (4, 1, 6)


# ---------------------------------------------------------------------------
# 4. Mutated-input CUDA Graph replay + BF16/INT8 + 3-D CUDA Graph capture
# ---------------------------------------------------------------------------


@pytest.mark.gpu
def test_cuda_graph_mutated_input_replay_and_storage_modes() -> None:
    """Mutating graph inputs via ``copy_()`` updates both outputs and gradients."""
    if not _CUDA_AVAILABLE:
        pytest.skip("CUDA required")
    device = torch.device("cuda")
    v_in = torch.full((16, 16), 1500.0, dtype=torch.float32, device=device)
    amp_in = torch.randn(2, 1, 6, dtype=torch.float32, device=device)
    sl = torch.tensor([[[8, 8]], [[8, 9]]], device=device)
    rl = torch.tensor([[[8, 10]], [[8, 11]]], device=device)

    v = v_in.clone().requires_grad_(True)
    amp = amp_in.clone().requires_grad_(True)

    # Warm-up on a side stream (standard PyTorch CUDA Graph protocol)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        for _ in range(2):
            v.grad = None
            amp.grad = None
            out = deepwave.scalar(
                v,
                5.0,
                0.001,
                source_amplitudes=amp,
                source_locations=sl,
                receiver_locations=rl,
                pml_width=2,
                pml_freq=25.0,
                accuracy=2,
                max_vel=2500.0,
                check_inputs=False,
                check_output_finite=False,
            )
            out.receiver_amplitudes.pow(2).sum().backward()
    torch.cuda.current_stream(device).wait_stream(stream)

    graph = torch.cuda.CUDAGraph()
    v.grad = None
    amp.grad = None
    with torch.cuda.graph(graph):
        out_g = deepwave.scalar(
            v,
            5.0,
            0.001,
            source_amplitudes=amp,
            source_locations=sl,
            receiver_locations=rl,
            pml_width=2,
            pml_freq=25.0,
            accuracy=2,
            max_vel=2500.0,
            check_inputs=False,
            check_output_finite=False,
        )
        out_g.receiver_amplitudes.pow(2).sum().backward()

    # Mutate both velocity and source amplitudes, replay, and compare to eager run
    v_new = torch.full((16, 16), 1750.0, dtype=torch.float32, device=device)
    amp_new = torch.randn(2, 1, 6, dtype=torch.float32, device=device)
    with torch.no_grad():
        v.copy_(v_new)
        amp.copy_(amp_new)
    assert v.grad is not None
    assert amp.grad is not None
    v.grad.zero_()
    amp.grad.zero_()
    graph.replay()
    torch.cuda.synchronize(device)

    v_ref = v_new.clone().requires_grad_(True)
    amp_ref = amp_new.clone().requires_grad_(True)
    out_ref = deepwave.scalar(
        v_ref,
        5.0,
        0.001,
        source_amplitudes=amp_ref,
        source_locations=sl,
        receiver_locations=rl,
        pml_width=2,
        pml_freq=25.0,
        accuracy=2,
        max_vel=2500.0,
    )
    out_ref.receiver_amplitudes.pow(2).sum().backward()
    assert v_ref.grad is not None
    assert amp_ref.grad is not None
    from helpers import assert_strict_parity

    assert_strict_parity(
        out_g.receiver_amplitudes,
        out_ref.receiver_amplitudes,
        rtol=1e-5,
        require_nonzero=True,
        label="cuda_graph/rec",
    )
    assert_strict_parity(
        v.grad, v_ref.grad, rtol=1e-4, require_nonzero=True, label="cuda_graph/v.grad"
    )
    assert_strict_parity(
        amp.grad,
        amp_ref.grad,
        rtol=1e-4,
        require_nonzero=True,
        label="cuda_graph/amp.grad",
    )


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("storage", "ndim"),
    [
        (deepwave.Storage(dtype=torch.bfloat16), 2),
        (deepwave.Storage(lossy_compression=True), 2),
        (deepwave.Storage(), 3),
    ],
)
def test_cuda_graph_capture_bf16_int8_and_3d(
    storage: deepwave.Storage, ndim: int
) -> None:
    """BF16, INT8, and 3-D forward+backward capture and replay in a CUDA Graph."""
    if not _CUDA_AVAILABLE:
        pytest.skip("CUDA required")
    device = torch.device("cuda")
    shape = (14, 14) if ndim == 2 else (10, 10, 10)
    c = [s // 2 for s in shape]
    r = [s // 2 for s in shape]
    r[-1] += 1
    v = torch.full(shape, 1500.0, dtype=torch.float32, device=device)
    v.requires_grad_(True)
    amp = torch.randn(1, 1, 5, dtype=torch.float32, device=device, requires_grad=True)
    sl = torch.tensor([[c]], device=device)
    rl = torch.tensor([[r]], device=device)

    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        out = deepwave.scalar(
            v,
            5.0,
            0.001,
            source_amplitudes=amp,
            source_locations=sl,
            receiver_locations=rl,
            pml_width=2,
            pml_freq=25.0,
            accuracy=2,
            max_vel=2000.0,
            storage=storage,
            check_inputs=False,
            check_output_finite=False,
        )
        out.receiver_amplitudes.pow(2).sum().backward()
    torch.cuda.current_stream(device).wait_stream(stream)

    graph = torch.cuda.CUDAGraph()
    v.grad = None
    amp.grad = None
    with torch.cuda.graph(graph):
        out_g = deepwave.scalar(
            v,
            5.0,
            0.001,
            source_amplitudes=amp,
            source_locations=sl,
            receiver_locations=rl,
            pml_width=2,
            pml_freq=25.0,
            accuracy=2,
            max_vel=2000.0,
            storage=storage,
            check_inputs=False,
            check_output_finite=False,
        )
        out_g.receiver_amplitudes.pow(2).sum().backward()
    graph.replay()
    torch.cuda.synchronize(device)
    assert v.grad is not None
    assert amp.grad is not None
    rec_g = out_g.receiver_amplitudes.detach().clone()
    gv_g = v.grad.detach().clone()
    ga_g = amp.grad.detach().clone()

    # Compare graph replay outputs & gradients against a fresh non-graph run.
    v_ref = v.detach().clone().requires_grad_(True)
    amp_ref = amp.detach().clone().requires_grad_(True)
    out_ref = deepwave.scalar(
        v_ref,
        5.0,
        0.001,
        source_amplitudes=amp_ref,
        source_locations=sl,
        receiver_locations=rl,
        pml_width=2,
        pml_freq=25.0,
        accuracy=2,
        max_vel=2000.0,
        storage=storage,
        check_inputs=False,
        check_output_finite=False,
    )
    out_ref.receiver_amplitudes.pow(2).sum().backward()
    assert v_ref.grad is not None
    assert amp_ref.grad is not None
    from helpers import assert_strict_parity

    assert_strict_parity(
        rec_g,
        out_ref.receiver_amplitudes.detach(),
        rtol=1e-5,
        require_nonzero=True,
        label=f"cuda_graph/{ndim}D/rec",
    )
    assert_strict_parity(
        gv_g,
        v_ref.grad.detach(),
        rtol=1e-4,
        require_nonzero=True,
        label=f"cuda_graph/{ndim}D/gv",
    )
    assert_strict_parity(
        ga_g,
        amp_ref.grad.detach(),
        rtol=1e-5,
        require_nonzero=True,
        label=f"cuda_graph/{ndim}D/ga",
    )


# ---------------------------------------------------------------------------
# 5. Corrupt .dwfb fatbin parser (-1..-5) and C ABI boundary guards
# ---------------------------------------------------------------------------


def test_corrupt_dwfb_parser_error_codes_in_subprocess(tmp_path: Path) -> None:
    """``dw_cuda_init_fatbin`` returns exact error codes ``-1..-5`` on bad files."""
    # -1: missing file / truncated (< 16 bytes)
    short_file = tmp_path / "short.dwfb"
    short_file.write_bytes(b"DWFB")
    # -2: wrong magic
    bad_magic = tmp_path / "bad_magic.dwfb"
    bad_magic.write_bytes(b"BADMAGIC" + struct.pack("<II", 1, 0))
    # -3: nmods == 0 and nmods > DW_MAX_MODS (64)
    zero_mods = tmp_path / "zero_mods.dwfb"
    zero_mods.write_bytes(b"DWFB0001" + struct.pack("<II", 0, 0))
    many_mods = tmp_path / "many_mods.dwfb"
    many_mods.write_bytes(b"DWFB0001" + struct.pack("<II", 999, 0))
    # -4: truncated TOC (16 + 1*48 > len)
    trunc_toc = tmp_path / "trunc_toc.dwfb"
    trunc_toc.write_bytes(b"DWFB0001" + struct.pack("<II", 1, 0) + b"\x00" * 16)
    # -5: out-of-bounds entry offset/size
    oob_entry = tmp_path / "oob_entry.dwfb"
    toc = b"mod".ljust(32, b"\x00") + struct.pack("<QQ", 64, 1024)
    oob_entry.write_bytes(b"DWFB0001" + struct.pack("<II", 1, 0) + toc)

    probe = (
        "import ctypes, json, sys\n"
        "dll = ctypes.CDLL(sys.argv[1])\n"
        "dll.dw_cuda_init_fatbin.argtypes = [ctypes.c_char_p]\n"
        "dll.dw_cuda_init_fatbin.restype = ctypes.c_int\n"
        "res = [\n"
        "    int(dll.dw_cuda_init_fatbin(p.encode('utf-8'))) for p in sys.argv[2:]\n"
        "]\n"
        "print(json.dumps(res))\n"
    )
    paths = [
        str(tmp_path / "does_not_exist.dwfb"),
        str(short_file),
        str(bad_magic),
        str(zero_mods),
        str(many_mods),
        str(trunc_toc),
        str(oob_entry),
    ]
    proc = subprocess.run(  # noqa: S603 - isolated Python subprocess with explicit argv
        [sys.executable, "-c", probe, str(_native._LIB_PATH), *paths],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    codes = json.loads(proc.stdout)
    assert codes == [-1, -1, -2, -3, -3, -4, -5]


def test_c_abi_defensive_validation_guards() -> None:
    """``dw_execute`` and ``dw_op_apply`` reject null/invalid ABI structs safely."""
    assert int(_native.dll.dw_execute(None)) != 0
    assert int(_native.dll.dw_op_apply(_native.DW_OP_LAPLACIAN_CPML, None)) != 0

    # Bad ABI version
    bad_abi = _native.DwCall()
    bad_abi.abi_version = 999
    assert int(_native.dll.dw_execute(ctypes.byref(bad_abi))) != 0

    # Invalid ndim, accuracy, dtype, negative start_t, unknown core/op
    for mut in (
        lambda c: setattr(c.grid, "ndim", 4),
        lambda c: setattr(c.grid, "accuracy", 3),
        lambda c: setattr(c.grid, "dtype", 7),
        lambda c: setattr(c.grid, "start_t", -1),
        lambda c: setattr(c.grid, "n_shots", -2),
        lambda c: setattr(c.grid, "step_ratio", 0),
        lambda c: setattr(c, "core", 99),
    ):
        call = _native.DwCall()
        call.abi_version = _native.DW_ABI_VERSION
        call.core = _native.DW_CORE_SCALAR
        call.rheology = _native.DW_RHEO_SCALAR
        call.direction = _native.DW_FWD
        call.grid.ndim = 2
        call.grid.accuracy = 2
        call.grid.dtype = _native.DW_F32
        call.grid.n_shots = 1
        call.grid.nt = 1
        call.grid.step_ratio = 1
        call.grid.dims[0] = 1
        call.grid.dims[1] = 8
        call.grid.dims[2] = 8
        mut(call)
        assert int(_native.dll.dw_execute(ctypes.byref(call))) != 0

    # Unknown op_id
    op_call = _native.DwCall()
    op_call.abi_version = _native.DW_ABI_VERSION
    op_call.grid.ndim = 2
    op_call.grid.accuracy = 2
    op_call.grid.dtype = _native.DW_F32
    op_call.grid.n_shots = 1
    assert int(_native.dll.dw_op_apply(999, ctypes.byref(op_call))) != 0


# ---------------------------------------------------------------------------
# 6. ops.py accuracies {2, 6, 8}, 1-D/3-D apply_boundary, revolve_time_loop
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("accuracy", [2, 6, 8])
def test_ops_spatial_accuracies_compiled_vs_eager(accuracy: int) -> None:
    """``laplacian_cpml`` & ``staggered_grad_cpml`` match eager across acc={2,6,8}."""
    torch.manual_seed(accuracy)
    n = 2 * accuracy + 8
    u0 = torch.randn(2, n, n, dtype=torch.float64)
    profs3 = ops.cpml_profiles(
        (n, n),
        (5.0, 5.0),
        0.001,
        1500.0,
        pml_width=2,
        accuracy=accuracy,
        pml_freq=25.0,
        grid="scalar",
        dtype=torch.float64,
    )
    psi0 = [torch.randn_like(u0) for _ in range(2)]
    zeta0 = [torch.randn_like(u0) for _ in range(2)]

    uc, psic, zetac = (
        u0.clone().requires_grad_(True),
        [t.clone().requires_grad_(True) for t in psi0],
        [t.clone().requires_grad_(True) for t in zeta0],
    )
    u_eager, psie, zetae = (
        u0.clone().requires_grad_(True),
        [t.clone().requires_grad_(True) for t in psi0],
        [t.clone().requires_grad_(True) for t in zeta0],
    )
    lc, _p1c, _z1c = ops.laplacian_cpml(
        uc,
        (5.0, 5.0),
        accuracy=accuracy,
        pml_profiles=profs3,
        pml_width=2,
        psi=psic,
        zeta=zetac,
        backend="compiled",
    )
    le, _p1e, _z1e = ops.laplacian_cpml(
        u_eager,
        (5.0, 5.0),
        accuracy=accuracy,
        pml_profiles=profs3,
        pml_width=2,
        psi=psie,
        zeta=zetae,
        backend="eager",
    )
    torch.testing.assert_close(lc, le, atol=1e-11, rtol=1e-11)
    w = torch.randn_like(lc)
    gc = torch.autograd.grad((lc * w).sum(), (uc, *psic, *zetac))
    ge = torch.autograd.grad((le * w).sum(), (u_eager, *psie, *zetae))
    for a, b in zip(gc, ge, strict=True):
        torch.testing.assert_close(a, b, atol=1e-11, rtol=1e-11)


@pytest.mark.parametrize("ndim", [1, 3])
@pytest.mark.parametrize("bc", ["free", "periodic"])
def test_ops_apply_boundary_1d_and_3d_compiled_vs_eager(ndim: int, bc: str) -> None:
    """1-D and 3-D ``apply_boundary`` forward + backward match eager in float64."""
    torch.manual_seed(100 + ndim)
    shape = (2, 16) if ndim == 1 else (2, 10, 10, 10)
    u0 = torch.randn(shape, dtype=torch.float64)
    uc, u_eager = u0.clone().requires_grad_(True), u0.clone().requires_grad_(True)
    yc = ops.apply_boundary(uc, bc, accuracy=4, grid="scalar", backend="compiled")
    ye = ops.apply_boundary(u_eager, bc, accuracy=4, grid="scalar", backend="eager")
    torch.testing.assert_close(yc, ye, atol=1e-12, rtol=1e-12)
    w = torch.randn_like(yc)
    (gc,) = torch.autograd.grad((yc * w).sum(), (uc,))
    (ge,) = torch.autograd.grad((ye * w).sum(), (u_eager,))
    torch.testing.assert_close(gc, ge, atol=1e-12, rtol=1e-12)


def test_revolve_time_loop_edge_cases() -> None:
    """``revolve_time_loop`` handles nt=0/1, sparse outputs, integer state, and HVP."""
    x0 = torch.tensor([1.5, -0.5], dtype=torch.float64, requires_grad=True)
    a = torch.tensor([0.9], dtype=torch.float64, requires_grad=True)

    # Zero-step time loop
    st0, outs0 = ops.revolve_time_loop(
        lambda t, st, p: ((st[0] * p,), st[0]), (x0,), a, nt=0
    )
    assert torch.equal(st0[0], x0)
    assert outs0 == []

    # Single-step time loop
    st1, outs1 = ops.revolve_time_loop(
        lambda t, st, p: ((st[0] * p,), st[0] + t), (x0,), a, nt=1
    )
    assert len(outs1) == 1
    torch.testing.assert_close(st1[0], x0 * a)

    # Sparse outputs (emit only on even steps) + integer counter state tensor
    def sparse_step(
        t: int, st: tuple[torch.Tensor, torch.Tensor], p: torch.Tensor
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor | None]:
        val, counter = st
        nxt = val * p + 0.1 * t
        return (nxt, counter + 1), (nxt if t % 2 == 0 else None)

    c0 = torch.tensor(0, dtype=torch.int64)
    (fin_val, fin_cnt), sparse_outs = ops.revolve_time_loop(
        sparse_step, (x0, c0), a, nt=6, n_checkpoints=2
    )
    assert fin_cnt.item() == 6
    assert len(sparse_outs) == 3
    loss = fin_val.pow(2).sum() + sum(o.sum() for o in sparse_outs)
    gx, ga = torch.autograd.grad(loss, (x0, a))

    # Compare against uncheckpointed plain loop
    x_ref = x0.detach().clone().requires_grad_(True)
    a_ref = a.detach().clone().requires_grad_(True)
    cur = (x_ref, c0.clone())
    ref_outs = []
    for t in range(6):
        cur, o = sparse_step(t, cur, a_ref)
        if o is not None:
            ref_outs.append(o)
    loss_ref = cur[0].pow(2).sum() + sum(o.sum() for o in ref_outs)
    gx_ref, ga_ref = torch.autograd.grad(loss_ref, (x_ref, a_ref))
    torch.testing.assert_close(gx, gx_ref, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(ga, ga_ref, atol=1e-12, rtol=1e-12)

    # Second-order (create_graph=True) cleanly raises on checkpointed Revolve
    st_h, _ = ops.revolve_time_loop(
        lambda t, st, p: ((st[0] * p,), None), (x0,), a, nt=5, n_checkpoints=2
    )
    with pytest.raises(
        deepwave.DeepwaveRuntimeError, match=r"second-order|create_graph"
    ):
        torch.autograd.grad(st_h[0].sum(), (a,), create_graph=True)


# ---------------------------------------------------------------------------
# 7. Hicks(differentiable=True) 1-D/3-D & staggered compiled-vs-eager parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ndim", [1, 3])
def test_hicks_differentiable_1d_and_3d_compiled_vs_eager(ndim: int) -> None:
    """``Hicks(differentiable=True)`` 1-D & 3-D scalar matches eager in float64."""
    torch.manual_seed(20 + ndim)
    shape = (24,) if ndim == 1 else (14, 14, 14)
    v0 = torch.full(shape, 1500.0, dtype=torch.float64)
    amp0 = torch.randn(1, 1, 6, dtype=torch.float64)
    sl0 = torch.tensor([[[s / 2.0 + 0.3 for s in shape]]], dtype=torch.float64)
    rl0 = torch.tensor([[[s / 2.0 + 1.4 for s in shape]]], dtype=torch.float64)

    def _run(backend: str) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        v = v0.clone().requires_grad_(True)
        amp = amp0.clone().requires_grad_(True)
        sl = sl0.clone().requires_grad_(True)
        rl = rl0.clone().requires_grad_(True)
        out = deepwave.scalar(
            v,
            5.0,
            0.0005,
            source_amplitudes=amp,
            source_locations=Hicks(sl, halfwidth=2, differentiable=True),
            receiver_locations=Hicks(rl, halfwidth=2, differentiable=True),
            pml_width=2,
            pml_freq=25.0,
            accuracy=2,
            backend=backend,
        )
        grads = torch.autograd.grad(
            out.receiver_amplitudes.pow(2).sum(), (v, amp, sl, rl)
        )
        return out.receiver_amplitudes, grads

    from helpers import assert_strict_parity

    rc, gc = _run("compiled")
    re_, ge = _run("eager")
    assert_strict_parity(rc, re_, rtol=1e-11, require_nonzero=True, label="hicks/rec")
    for idx, (a, b) in enumerate(zip(gc, ge, strict=True)):
        assert_strict_parity(a, b, rtol=1e-10, label=f"hicks/grad[{idx}]")


@pytest.mark.parametrize("prop_name", ["acoustic", "elastic", "viscoelastic"])
def test_hicks_differentiable_staggered_compiled_vs_eager(prop_name: str) -> None:
    """``Hicks(differentiable=True)`` on staggered propagators matches eager."""
    torch.manual_seed(55)
    shape = (16, 16)
    amp0 = torch.randn(1, 1, 5, dtype=torch.float64)
    sl0 = torch.tensor([[[8.3, 8.2]]], dtype=torch.float64)
    rl0 = torch.tensor([[[8.7, 9.4]]], dtype=torch.float64)

    def _run(backend: str) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        sl = sl0.clone().requires_grad_(True)
        rl = rl0.clone().requires_grad_(True)
        amp = amp0.clone().requires_grad_(True)
        h_s = Hicks(
            sl,
            halfwidth=2,
            differentiable=True,
            offset=[0.5, 0.0] if prop_name in ("elastic", "viscoelastic") else None,
        )
        h_r = Hicks(rl, halfwidth=2, differentiable=True)
        if prop_name == "acoustic":
            v = torch.full(shape, 1500.0, dtype=torch.float64, requires_grad=True)
            rho = torch.full(shape, 1000.0, dtype=torch.float64, requires_grad=True)
            out = deepwave.acoustic(
                v,
                rho,
                5.0,
                0.0005,
                source_amplitudes_volume_rate=amp,
                source_locations_volume_rate=h_s,
                receiver_locations_p=h_r,
                pml_width=2,
                pml_freq=25.0,
                accuracy=2,
                backend=backend,
            )
            ins = (v, rho, amp, sl, rl)
        elif prop_name == "elastic":
            lamb = torch.full(shape, 4.0e9, dtype=torch.float64, requires_grad=True)
            mu = torch.full(shape, 2.0e9, dtype=torch.float64, requires_grad=True)
            b = torch.full(shape, 1.0 / 2000.0, dtype=torch.float64, requires_grad=True)
            out = deepwave.elastic(
                lamb,
                mu,
                b,
                5.0,
                0.0004,
                source_amplitudes_y=amp,
                source_locations_y=h_s,
                receiver_locations_p=h_r,
                pml_width=2,
                pml_freq=25.0,
                accuracy=2,
                backend=backend,
            )
            ins = (lamb, mu, b, amp, sl, rl)
        else:
            lamb = torch.full(shape, 4.0e9, dtype=torch.float64, requires_grad=True)
            mu = torch.full(shape, 2.0e9, dtype=torch.float64, requires_grad=True)
            b = torch.full(shape, 1.0 / 2000.0, dtype=torch.float64, requires_grad=True)
            qk = torch.full(shape, 35.0, dtype=torch.float64, requires_grad=True)
            qs = torch.full(shape, 25.0, dtype=torch.float64, requires_grad=True)
            out = deepwave.viscoelastic(
                lamb,
                mu,
                b,
                qk,
                qs,
                5.0,
                0.0004,
                q_freq=25.0,
                source_amplitudes_y=amp,
                source_locations_y=h_s,
                receiver_locations_p=h_r,
                pml_width=2,
                pml_freq=25.0,
                accuracy=2,
                backend=backend,
            )
            ins = (lamb, mu, b, qk, qs, amp, sl, rl)
        rec = out.receiver_amplitudes_p
        grads = torch.autograd.grad(rec.pow(2).sum(), ins)
        return rec, grads

    from helpers import assert_strict_parity

    rc, gc = _run("compiled")
    re_, ge = _run("eager")
    assert_strict_parity(
        rc, re_, rtol=1e-10, require_nonzero=True, label=f"hicks/{prop_name}/rec"
    )
    for idx, (a, b) in enumerate(zip(gc, ge, strict=True)):
        assert_strict_parity(a, b, rtol=1e-9, label=f"hicks/{prop_name}/grad[{idx}]")


# ---------------------------------------------------------------------------
# 8. Misfits & time_dispersion CUDA parity + zero-input edge cases
# ---------------------------------------------------------------------------


def test_misfits_and_time_dispersion_zero_and_cuda_parity() -> None:
    """``misfits`` & ``time_dispersion`` handle zero traces with finite gradients."""
    zeros = torch.zeros(2, 3, 32, dtype=torch.float64, requires_grad=True)
    obs = torch.zeros(2, 3, 32, dtype=torch.float64)
    for fn in (
        misfits.l2,
        misfits.normalised_cross_correlation,
        misfits.envelope,
    ):
        val = fn(zeros, obs)
        assert torch.isfinite(val).all()
        (g,) = torch.autograd.grad(val.sum(), (zeros,))
        assert torch.isfinite(g).all()

    td_z = time_dispersion.correct_source(
        torch.zeros(2, 16, dtype=torch.float64), 0.001
    )
    assert torch.equal(td_z, torch.zeros_like(td_z))
    td_iz = time_dispersion.correct_receivers(
        torch.zeros(2, 16, dtype=torch.float64), 0.001
    )
    assert torch.equal(td_iz, torch.zeros_like(td_iz))


@pytest.mark.gpu
@pytest.mark.skipif(not _CUDA_AVAILABLE, reason="CUDA required")
def test_misfits_and_time_dispersion_cuda_parity() -> None:
    """``misfits`` & ``time_dispersion`` match CPU bit-accurately on CUDA."""
    from helpers import assert_strict_parity

    torch.manual_seed(9)
    sig = torch.randn(2, 3, 32, dtype=torch.float64)
    tgt = torch.randn(2, 3, 32, dtype=torch.float64)
    for fn in (
        misfits.l2,
        misfits.normalised_cross_correlation,
        misfits.envelope,
    ):
        assert_strict_parity(
            fn(sig.cuda(), tgt.cuda()).cpu(),
            fn(sig, tgt),
            rtol=1e-12,
            require_nonzero=True,
            label=f"cuda_misfit/{fn.__name__}",
        )
    assert_strict_parity(
        time_dispersion.correct_source(sig.cuda(), 0.001).cpu(),
        time_dispersion.correct_source(sig, 0.001),
        rtol=1e-12,
        require_nonzero=True,
        label="cuda_td/correct_source",
    )
    assert_strict_parity(
        time_dispersion.correct_receivers(sig.cuda(), 0.001).cpu(),
        time_dispersion.correct_receivers(sig, 0.001),
        rtol=1e-12,
        require_nonzero=True,
        label="cuda_td/correct_receivers",
    )


# ---------------------------------------------------------------------------
# 9. Native/autograd edge-case regressions (nt=0, empty vmap, Born sc_only CB)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "device",
    ["cpu"]
    + (
        [pytest.param("cuda", marks=pytest.mark.gpu)]
        if torch.cuda.is_available()
        else []
    ),
)
@pytest.mark.parametrize(
    ("prop", "bc_face", "wf_kw"),
    [
        ("scalar", "free", "wavefield_0"),
        ("scalar_born", "free", "wavefield_0"),
        ("acoustic", "free", "pressure_0"),
        ("acoustic_born", "free", "pressure_0"),
        ("viscoacoustic", "free", "pressure_0"),
        ("acoustic_vti", "rigid", "vx_0"),
        ("elastic", "rigid", "vx_0"),
        ("elastic_born", "rigid", "vx_0"),
        ("elastic_vti", "rigid", "vx_0"),
        ("viscoelastic", "rigid", "vx_0"),
    ],
)
def test_nt_zero_non_pml_boundary_compiled_matches_eager(
    prop: str, bc_face: str, wf_kw: str, device: str
) -> None:
    """Verify nt == 0 with non-PML boundaries matches between compiled and eager."""
    sp = (10, 12)
    pw = [0, 2, 2, 2]
    wf_sp = (sp[0] + pw[0] + pw[1], sp[1] + pw[2] + pw[3])
    gen = torch.Generator(device="cpu").manual_seed(17)
    wf0_base = torch.randn((1, *wf_sp), generator=gen, dtype=torch.float64).to(device)
    weights = torch.randn((1, *wf_sp), generator=gen, dtype=torch.float64).to(device)
    rloc = torch.tensor([[[5, 6]]], device=device)
    bc = [bc_face, "pml", "pml", "pml"]
    v = torch.full(sp, 1500.0, dtype=torch.float64, device=device)
    rho = torch.full(sp, 1000.0, dtype=torch.float64, device=device)
    buoy = 1.0 / rho
    lamb = torch.full(sp, 2.0e9, dtype=torch.float64, device=device)
    mu = torch.full(sp, 1.0e9, dtype=torch.float64, device=device)
    c11 = torch.full(sp, 4.5e9, dtype=torch.float64, device=device)
    c13 = torch.full(sp, 1.5e9, dtype=torch.float64, device=device)
    c33 = torch.full(sp, 3.8e9, dtype=torch.float64, device=device)
    c55 = torch.full(sp, 1.1e9, dtype=torch.float64, device=device)
    q = torch.full(sp, 30.0, dtype=torch.float64, device=device)

    def _run(backend: str) -> tuple[torch.Tensor, torch.Tensor]:
        wf = wf0_base.clone().requires_grad_(True)
        kw: dict[str, Any] = {
            "nt": 0,
            "boundary": bc,
            "pml_width": pw,
            "pml_freq": 10.0,
            "accuracy": 4,
            "origin": [0, 0],
            "backend": backend,
            wf_kw: wf,
        }
        if prop == "scalar":
            out = deepwave.scalar(v, 10.0, 0.001, receiver_locations=rloc, **kw)
        elif prop == "scalar_born":
            out = deepwave.scalar_born(
                v,
                10.0,
                0.001,
                dv=torch.zeros_like(v),
                sc_receiver_locations=rloc,
                **kw,
            )
        elif prop == "acoustic":
            out = deepwave.acoustic(
                v, rho, 10.0, 0.001, receiver_locations_p=rloc, **kw
            )
        elif prop == "acoustic_born":
            out = deepwave.acoustic_born(
                v,
                rho,
                10.0,
                0.001,
                dv=torch.zeros_like(v),
                sc_receiver_locations_p=rloc,
                **kw,
            )
        elif prop == "viscoacoustic":
            out = deepwave.viscoacoustic(
                v, rho, q, 10.0, 0.001, q_freq=25.0, receiver_locations_p=rloc, **kw
            )
        elif prop == "acoustic_vti":
            out = deepwave.acoustic_vti(
                c11, c13, c33, buoy, 10.0, 0.001, receiver_locations_p=rloc, **kw
            )
        elif prop == "elastic":
            out = deepwave.elastic(
                lamb, mu, buoy, 10.0, 0.001, receiver_locations_p=rloc, **kw
            )
        elif prop == "elastic_born":
            out = deepwave.elastic_born(
                lamb,
                mu,
                buoy,
                10.0,
                0.001,
                dlamb=torch.zeros_like(lamb),
                sc_receiver_locations_p=rloc,
                **kw,
            )
        elif prop == "elastic_vti":
            out = deepwave.elastic_vti(
                c11, c13, c33, c55, buoy, 10.0, 0.001, receiver_locations_p=rloc, **kw
            )
        else:
            out = deepwave.viscoelastic(
                lamb,
                mu,
                buoy,
                q,
                q,
                10.0,
                0.001,
                q_freq=25.0,
                receiver_locations_p=rloc,
                **kw,
            )
        wf_out = getattr(out, wf_kw)
        (g,) = torch.autograd.grad((wf_out * weights).sum(), (wf,))
        return wf_out.detach(), g.detach()

    oc, gc = _run("compiled")
    oe, ge = _run("eager")
    torch.testing.assert_close(oc, oe, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(gc, ge, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize(
    "device",
    ["cpu"]
    + (
        [pytest.param("cuda", marks=pytest.mark.gpu)]
        if torch.cuda.is_available()
        else []
    ),
)
@pytest.mark.parametrize("backend", ["compiled", "eager"])
def test_vmap_empty_batch_forward_and_backward_and_nt_zero(
    backend: str, device: str
) -> None:
    """Empty-batch vmap (B=0) supports forward & backward, and nt=0 keeps n_rec."""
    sloc = torch.tensor([[[4, 5]]], device=device)
    rloc = torch.tensor([[[6, 7], [7, 8]]], device=device)

    # 1. batch_size == 0 over velocity model with backward.
    v0 = torch.empty(
        (0, 10, 12), dtype=torch.float64, device=device, requires_grad=True
    )
    src = torch.randn((1, 1, 4), dtype=torch.float64, device=device)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r".*minimum non-zero velocity.*",
            category=UserWarning,
        )
        out = torch.func.vmap(
            lambda vi: (
                deepwave.scalar(
                    vi,
                    10.0,
                    0.001,
                    max_vel=2000.0,
                    source_amplitudes=src,
                    source_locations=sloc,
                    receiver_locations=rloc,
                    pml_width=2,
                    pml_freq=25.0,
                    backend=backend,
                ).receiver_amplitudes
            )
        )(v0)
        assert out.shape == (0, 1, 2, 4)
        (gv,) = torch.autograd.grad((out**2).sum(), (v0,))
        assert gv.shape == v0.shape

        # 2. batch_size == 0 on elastic with backward.
        lamb0 = torch.empty(
            (0, 10, 12), dtype=torch.float64, device=device, requires_grad=True
        )
        mu = torch.full((10, 12), 1.0e9, dtype=torch.float64, device=device)
        buoy = torch.full((10, 12), 1.0 / 2000.0, dtype=torch.float64, device=device)
        out_e = torch.func.vmap(
            lambda li: (
                deepwave.elastic(
                    li,
                    mu,
                    buoy,
                    10.0,
                    0.001,
                    max_vel=3000.0,
                    source_amplitudes_pressure_rate=src,
                    source_locations_pressure_rate=sloc,
                    receiver_locations_p=rloc,
                    pml_width=2,
                    pml_freq=25.0,
                    backend=backend,
                ).receiver_amplitudes_p
            )
        )(lamb0)
        assert out_e.shape == (0, 1, 2, 4)
        (gl,) = torch.autograd.grad((out_e**2).sum(), (lamb0,))
        assert gl.shape == lamb0.shape

        # 3. nt == 0 under vmap preserves n_receivers == 2 on both backends.
        v_ok = torch.full((10, 12), 1500.0, dtype=torch.float64, device=device)
        sa_nt0 = torch.empty((2, 1, 1, 0), dtype=torch.float64, device=device)
        out_nt0 = torch.func.vmap(
            lambda sa: (
                deepwave.scalar(
                    v_ok,
                    10.0,
                    0.001,
                    max_vel=2000.0,
                    source_amplitudes=sa,
                    source_locations=sloc,
                    receiver_locations=rloc,
                    pml_width=2,
                    pml_freq=25.0,
                    backend=backend,
                ).receiver_amplitudes
            )
        )(sa_nt0)
        assert out_nt0.shape == (2, 1, 2, 0)


@pytest.mark.parametrize(
    "device",
    ["cpu"]
    + (
        [pytest.param("cuda", marks=pytest.mark.gpu)]
        if torch.cuda.is_available()
        else []
    ),
)
@pytest.mark.parametrize(
    ("prop", "expected_sc_key", "bg_key"),
    [
        ("scalar_born", "wavefield_sc_0", "wavefield_0"),
        ("acoustic_born", "pressure_sc_0", "pressure_0"),
        ("elastic_born", "sigmayy_sc_0", "sigmayy_0"),
    ],
)
def test_born_sc_only_backward_callback_receives_scattered_wavefield_keys(
    prop: str, expected_sc_key: str, bg_key: str, device: str
) -> None:
    """Born sc_only backward_callback exposes *_sc_0 keys, not background keys."""
    sp = (10, 12)
    src = torch.randn((1, 1, 5), dtype=torch.float64, device=device)
    sloc = torch.tensor([[[4, 5]]], device=device)
    rloc = torch.tensor([[[6, 7]]], device=device)
    seen_calls: list[int] = []

    def cb(state: Any) -> None:
        seen_calls.append(state.step)
        val = state.get_wavefield(expected_sc_key)
        assert val.ndim == 3
        with pytest.raises(KeyError):
            state.get_wavefield(bg_key)

    kw: dict[str, Any] = {
        "pml_width": 2,
        "pml_freq": 10.0,
        "accuracy": 4,
        "backward_callback": cb,
        "backend": "compiled",
    }
    if prop == "scalar_born":
        v = torch.full(sp, 1500.0, dtype=torch.float64, device=device)
        dv = torch.zeros(sp, dtype=torch.float64, device=device)
        dv[2:-2, 2:-2] = 10.0
        dv.requires_grad_(True)
        out = deepwave.scalar_born(
            v,
            10.0,
            0.001,
            dv=dv,
            source_amplitudes=src,
            source_locations=sloc,
            sc_receiver_locations=rloc,
            **kw,
        )
        loss = out.sc_receiver_amplitudes.square().sum()
        leaf = dv
    elif prop == "acoustic_born":
        v = torch.full(sp, 1500.0, dtype=torch.float64, device=device)
        rho = torch.full(sp, 1000.0, dtype=torch.float64, device=device)
        dv = torch.zeros(sp, dtype=torch.float64, device=device, requires_grad=True)
        out = deepwave.acoustic_born(
            v,
            rho,
            10.0,
            0.001,
            dv=dv,
            source_amplitudes_volume_rate=src,
            source_locations_volume_rate=sloc,
            sc_receiver_locations_p=rloc,
            **kw,
        )
        loss = out.sc_receiver_amplitudes_p.square().sum()
        leaf = dv
    else:
        lamb = torch.full(sp, 2.0e9, dtype=torch.float64, device=device)
        mu = torch.full(sp, 1.0e9, dtype=torch.float64, device=device)
        buoy = torch.full(sp, 1.0 / 2000.0, dtype=torch.float64, device=device)
        dlamb = torch.zeros(sp, dtype=torch.float64, device=device, requires_grad=True)
        out = deepwave.elastic_born(
            lamb,
            mu,
            buoy,
            10.0,
            0.001,
            dlamb=dlamb,
            source_amplitudes_pressure_rate=src,
            source_locations_pressure_rate=sloc,
            sc_receiver_locations_p=rloc,
            **kw,
        )
        loss = out.sc_receiver_amplitudes_p.square().sum()
        leaf = dlamb

    loss.backward()
    assert seen_calls, "backward_callback was never invoked"
    assert leaf.grad is not None
    assert torch.isfinite(leaf.grad).all()


# ---------------------------------------------------------------------------
# 10. Step 2 regressions: silent NaN/corruption, non-physical & dt < 0 guards
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("prop", deepwave._engine.PROPAGATOR_NAMES)
@pytest.mark.parametrize("bad_val", [float("nan"), float("inf")])
def test_masked_nan_inf_source_amplitudes_do_not_poison_model_grad(
    prop: str, bad_val: float
) -> None:
    """NaN/Inf in ignored/masked source slots never poisons model.grad."""
    sp = (10, 12)
    sloc = torch.tensor(
        [[[4, 5], [deepwave.IGNORE_LOCATION, deepwave.IGNORE_LOCATION]]]
    )
    rloc = torch.tensor([[[6, 7]]])
    nt = 6
    gen = torch.Generator(device="cpu").manual_seed(77)
    base_sa = torch.randn((1, 2, nt), generator=gen, dtype=torch.float64)
    clean_sa = base_sa.clone()
    clean_sa[:, 1, :] = 0.0
    poison_sa = base_sa.clone()
    poison_sa[:, 1, :] = bad_val

    def _run(sa_in: torch.Tensor, dt: float = 0.001) -> list[torch.Tensor]:
        v = torch.full(sp, 1500.0, dtype=torch.float64, requires_grad=True)
        rho = torch.full(sp, 2000.0, dtype=torch.float64, requires_grad=True)
        buoy = torch.full(sp, 1.0 / 2000.0, dtype=torch.float64, requires_grad=True)
        lamb = torch.full(sp, 2.0e9, dtype=torch.float64, requires_grad=True)
        mu = torch.full(sp, 1.0e9, dtype=torch.float64, requires_grad=True)
        c11 = torch.full(sp, 4.5e9, dtype=torch.float64, requires_grad=True)
        c13 = torch.full(sp, 1.5e9, dtype=torch.float64, requires_grad=True)
        c33 = torch.full(sp, 3.8e9, dtype=torch.float64, requires_grad=True)
        c55 = torch.full(sp, 1.1e9, dtype=torch.float64, requires_grad=True)
        q = torch.full(sp, 30.0, dtype=torch.float64, requires_grad=True)
        qs = torch.full(sp, 25.0, dtype=torch.float64, requires_grad=True)
        dv = torch.zeros(sp, dtype=torch.float64)
        dv[2:-2, 2:-2] = 20.0
        dv.requires_grad_(True)
        drho = torch.full(sp, 20.0, dtype=torch.float64, requires_grad=True)
        dlamb = torch.full(sp, 1e7, dtype=torch.float64, requires_grad=True)
        dmu = torch.full(sp, 1e7, dtype=torch.float64, requires_grad=True)
        dbu = torch.full(sp, 1e-6, dtype=torch.float64, requires_grad=True)
        sa = sa_in.clone().requires_grad_(True)
        kw: dict[str, Any] = {"pml_width": 2, "pml_freq": 10.0, "accuracy": 4}
        if prop == "scalar":
            out = deepwave.scalar(
                v,
                10.0,
                dt,
                source_amplitudes=sa,
                source_locations=sloc,
                receiver_locations=rloc,
                **kw,
            )
            leaves = [v, sa]
            rec = out.receiver_amplitudes
        elif prop == "scalar_born":
            out = deepwave.scalar_born(
                v,
                10.0,
                dt,
                dv=dv,
                source_amplitudes=sa,
                source_locations=sloc,
                sc_receiver_locations=rloc,
                **kw,
            )
            leaves = [v, dv, sa]
            rec = out.sc_receiver_amplitudes
        elif prop == "acoustic":
            out = deepwave.acoustic(
                v,
                rho,
                10.0,
                dt,
                source_amplitudes_volume_rate=sa,
                source_locations_volume_rate=sloc,
                receiver_locations_p=rloc,
                **kw,
            )
            leaves = [v, rho, sa]
            rec = out.receiver_amplitudes_p
        elif prop == "acoustic_born":
            out = deepwave.acoustic_born(
                v,
                rho,
                10.0,
                dt,
                dv=dv,
                drho=drho,
                source_amplitudes_volume_rate=sa,
                source_locations_volume_rate=sloc,
                sc_receiver_locations_p=rloc,
                **kw,
            )
            leaves = [v, rho, dv, drho, sa]
            rec = out.sc_receiver_amplitudes_p
        elif prop == "viscoacoustic":
            out = deepwave.viscoacoustic(
                v,
                rho,
                q,
                10.0,
                dt,
                q_freq=10.0,
                source_amplitudes_pressure_rate=sa,
                source_locations_pressure_rate=sloc,
                receiver_locations_p=rloc,
                **kw,
            )
            leaves = [v, rho, q, sa]
            rec = out.receiver_amplitudes_p
        elif prop == "acoustic_vti":
            out = deepwave.acoustic_vti(
                c11,
                c13,
                c33,
                buoy,
                10.0,
                dt,
                source_amplitudes_pressure_rate=sa,
                source_locations_pressure_rate=sloc,
                receiver_locations_p=rloc,
                **kw,
            )
            leaves = [c11, c13, c33, buoy, sa]
            rec = out.receiver_amplitudes_p
        elif prop == "elastic":
            out = deepwave.elastic(
                lamb,
                mu,
                buoy,
                10.0,
                dt,
                source_amplitudes_y=sa,
                source_locations_y=sloc,
                receiver_locations_p=rloc,
                **kw,
            )
            leaves = [lamb, mu, buoy, sa]
            rec = out.receiver_amplitudes_p
        elif prop == "elastic_born":
            out = deepwave.elastic_born(
                lamb,
                mu,
                buoy,
                10.0,
                dt,
                dlamb=dlamb,
                dmu=dmu,
                dbuoyancy=dbu,
                source_amplitudes_y=sa,
                source_locations_y=sloc,
                sc_receiver_locations_p=rloc,
                **kw,
            )
            leaves = [lamb, mu, buoy, dlamb, dmu, dbu, sa]
            rec = out.sc_receiver_amplitudes_p
        elif prop == "elastic_vti":
            out = deepwave.elastic_vti(
                c11,
                c13,
                c33,
                c55,
                buoy,
                10.0,
                dt,
                source_amplitudes_y=sa,
                source_locations_y=sloc,
                receiver_locations_p=rloc,
                **kw,
            )
            leaves = [c11, c13, c33, c55, buoy, sa]
            rec = out.receiver_amplitudes_p
        else:
            out = deepwave.viscoelastic(
                lamb,
                mu,
                buoy,
                q,
                qs,
                10.0,
                dt,
                q_freq=10.0,
                source_amplitudes_y=sa,
                source_locations_y=sloc,
                receiver_locations_p=rloc,
                **kw,
            )
            leaves = [lamb, mu, buoy, q, qs, sa]
            rec = out.receiver_amplitudes_p
        loss = rec.square().sum() + sum(
            t.square().sum() for t in out if isinstance(t, torch.Tensor) and t.numel()
        )
        grads = torch.autograd.grad(loss, leaves, allow_unused=True)
        return [
            g if g is not None else torch.zeros_like(lv)
            for lv, g in zip(leaves, grads, strict=True)
        ]

    from helpers import assert_strict_parity

    g_clean = _run(clean_sa)
    g_poison = _run(poison_sa)
    for idx, (gc, gp) in enumerate(zip(g_clean, g_poison, strict=True)):
        assert_strict_parity(
            gp,
            gc,
            rtol=1e-12,
            require_nonzero=True,
            label=f"masked_nan/{prop}/g[{idx}]",
        )
    # Also verify step_ratio > 1 FFT upsampling with NaN/Inf in ignored slot.
    if prop in ("scalar", "acoustic"):
        g_clean_sr = _run(clean_sa, dt=0.008)
        g_poison_sr = _run(poison_sa, dt=0.008)
        for idx, (gc, gp) in enumerate(zip(g_clean_sr, g_poison_sr, strict=True)):
            assert_strict_parity(
                gp,
                gc,
                rtol=1e-12,
                require_nonzero=True,
                label=f"masked_nan_sr/{prop}/g[{idx}]",
            )


def test_visco_negative_dt_pole_lossless_and_float32_overflow() -> None:
    """Negative dt in viscoacoustic/viscoelastic enforces CN stability pole cleanly."""
    sp = (12, 14)
    v = torch.full(sp, 1500.0, dtype=torch.float64)
    rho = torch.full(sp, 2000.0, dtype=torch.float64)
    q = torch.full(sp, 40.0, dtype=torch.float64)
    sloc = torch.tensor([[[6, 6]]])
    rloc = torch.tensor([[[6, 8]]])
    src = torch.randn(1, 1, 5, dtype=torch.float64)

    # 1. Crank-Nicolson backward-time pole dt <= -2*tausig raises DeepwaveValueError.
    q_freq = 25.0
    omega0 = 2.0 * torch.pi * q_freq
    inv_q = 1.0 / 40.0
    tausig = 1.0 / (omega0 * ((1.0 + inv_q**2) ** 0.5 + inv_q))
    with pytest.raises(deepwave.DeepwaveValueError, match="stability limit"):
        deepwave.viscoacoustic(
            v,
            rho,
            q,
            100.0,
            -2.0 * tausig,
            q_freq=q_freq,
            source_amplitudes_pressure_rate=src,
            source_locations_pressure_rate=sloc,
            receiver_locations_p=rloc,
            pml_width=2,
            pml_freq=1.0,
            max_vel=1600.0,
        )
    # Even for lossless q=+inf, the pole raises cleanly instead of 0 * inf = NaN.
    with pytest.raises(deepwave.DeepwaveValueError, match="stability limit"):
        deepwave.viscoacoustic(
            v,
            rho,
            torch.full(sp, float("inf"), dtype=torch.float64),
            100.0,
            -1.0 / (torch.pi * q_freq),
            q_freq=q_freq,
            source_amplitudes_pressure_rate=src,
            source_locations_pressure_rate=sloc,
            receiver_locations_p=rloc,
            pml_width=2,
            pml_freq=1.0,
            max_vel=1600.0,
        )
    # 2. Multi-mechanism negative dt beyond fastest relaxation time also raises cleanly.
    with pytest.raises(deepwave.DeepwaveValueError, match="stability limit"):
        deepwave.viscoacoustic(
            v,
            rho,
            q,
            100.0,
            -0.01,
            q_n_mechanisms=3,
            q_band=(5.0, 200.0),
            source_amplitudes_pressure_rate=src,
            source_locations_pressure_rate=sloc,
            receiver_locations_p=rloc,
            pml_width=2,
            pml_freq=1.0,
            max_vel=2000.0,
        )
    # 3. Float32 huge q_freq stays finite (computed in float64) without NaN.
    out_f32 = deepwave.viscoacoustic(
        v.float(),
        rho.float(),
        q.float(),
        10.0,
        0.001,
        q_freq=1e38,
        source_amplitudes_pressure_rate=src.float(),
        source_locations_pressure_rate=sloc,
        receiver_locations_p=rloc,
        pml_width=2,
        pml_freq=10.0,
        max_vel=2000.0,
    )
    assert torch.isfinite(out_f32.receiver_amplitudes_p).all()
    # 4. AuxiliaryState allows time-reversal continuation (+dt -> -dt, same |dt|).
    out_fwd = deepwave.viscoacoustic(
        v,
        rho,
        q,
        10.0,
        0.0005,
        q_freq=10.0,
        source_amplitudes_pressure_rate=src,
        source_locations_pressure_rate=sloc,
        receiver_locations_p=rloc,
        pml_width=2,
        pml_freq=10.0,
    )
    out_rev = deepwave.viscoacoustic(
        v,
        rho,
        q,
        10.0,
        -0.0005,
        nt=4,
        q_freq=10.0,
        initial_state=out_fwd,
        receiver_locations_p=rloc,
        pml_width=2,
        pml_freq=10.0,
    )
    assert torch.isfinite(out_rev.receiver_amplitudes_p).all()


def test_reciprocal_vacuum_safe_and_float32_small_density_and_shear() -> None:
    """Vacuum-safe reciprocal and staggered means are exact down to finfo.tiny."""
    # 1. Exact reciprocal across 50 orders of magnitude in float32 & float64.
    for dt_t, vals in (
        (torch.float64, [0.0, 1e-8, 1e-6, 2500.0, 1e20]),
        (torch.float32, [0.0, 1e-21, 1e-8, 2500.0, 1e20]),
    ):
        x = torch.tensor(vals, dtype=dt_t, requires_grad=True)
        y = deepwave._engine.reciprocal_vacuum_safe(x)
        expected = torch.tensor(
            [0.0 if v == 0.0 else 1.0 / v for v in vals], dtype=dt_t
        )
        torch.testing.assert_close(y, expected, rtol=1e-6, atol=0.0)
        w = torch.tensor([1.0 if v == 0.0 else v for v in vals], dtype=dt_t)
        (g,) = torch.autograd.grad((y * w).sum(), (x,))
        assert torch.isfinite(g).all()
        assert g[0].item() == 0.0

    # 2. lambmubuoyancy_to_vpvsrho has finite 0 gradients at fluid (mu=0) & vacuum.
    lamb = torch.tensor([2e9, 2e9, 0.0], dtype=torch.float64, requires_grad=True)
    mu = torch.tensor([1e9, 0.0, 0.0], dtype=torch.float64, requires_grad=True)
    buoy = torch.tensor([5e-4, 5e-4, 0.0], dtype=torch.float64, requires_grad=True)
    vp, vs, rho = deepwave.lambmubuoyancy_to_vpvsrho(lamb, mu, buoy)
    (gl, gm, gb) = torch.autograd.grad(
        (vp + vs + rho).sum(), (lamb, mu, buoy), retain_graph=True
    )
    assert torch.isfinite(gl).all()
    assert torch.isfinite(gm).all()
    assert torch.isfinite(gb).all()
    assert gm[1].item() == pytest.approx(5e-7, rel=1e-12)
    assert gb[2].item() == 0.0
    (gm_vs,) = torch.autograd.grad(vs.sum(), (mu,))
    assert gm_vs[1].item() == 0.0

    # 3. float32 acoustic with rho=1e-21 and elastic with mu=1e-21 propagate cleanly.
    sp = (12, 12)
    sloc = torch.tensor([[[6, 6]]])
    rloc = torch.tensor([[[6, 7]]])
    src = torch.ones((1, 1, 6), dtype=torch.float32)
    out_ac = deepwave.acoustic(
        torch.full(sp, 1500.0, dtype=torch.float32),
        torch.full(sp, 1e-21, dtype=torch.float32),
        10.0,
        0.001,
        source_amplitudes_volume_rate=src,
        source_locations_volume_rate=sloc,
        receiver_locations_p=rloc,
        pml_width=2,
        pml_freq=10.0,
    )
    assert out_ac.receiver_amplitudes_p.abs().max().item() > 0.0
    from deepwave._physics.elastic_ops import prepare_elastic_parameters

    mu_small = torch.full((1, 8, 8), 1e-21, dtype=torch.float32)
    bu_large = torch.full((1, 8, 8), 1e20, dtype=torch.float32)
    mu_xy, by, bx = prepare_elastic_parameters(mu_small, bu_large)
    assert mu_xy[0, 3, 3].item() == pytest.approx(1e-21, rel=1e-6)
    assert by[0, 3, 3].item() == pytest.approx(1e20, rel=1e-6)
    assert bx[0, 3, 3].item() == pytest.approx(1e20, rel=1e-6)


def test_step2_validation_and_edge_case_guards() -> None:
    """Comprehensive guards for NaN/Inf, empty shots, survey_pad, inference_mode."""
    # 1. anisotropy rejects NaN/Inf & negative c33/c55.
    one = torch.ones(2, dtype=torch.float64)
    nan_t = torch.tensor([float("nan"), 1.0], dtype=torch.float64)
    with pytest.raises(deepwave.DeepwaveValueError, match="finite"):
        deepwave.anisotropy.thomsen_to_cij(nan_t, one * 0.5, one, one * 0.1, one * 0.05)
    with pytest.raises(deepwave.DeepwaveValueError, match="c33 >= 0"):
        deepwave.anisotropy.cij_to_thomsen(one, one * 0.0, -one, one * 0.5, None, one)

    # 2. grid_spacing rejects NaN/Inf in ops, to_cells, das.
    for bad_dx in (float("nan"), float("inf")):
        with pytest.raises(deepwave.DeepwaveValueError, match="finite"):
            deepwave.to_cells(torch.zeros(2, 2), bad_dx)
        with pytest.raises(deepwave.DeepwaveValueError, match="finite"):
            deepwave.ops.laplacian_cpml(torch.zeros(1, 8, 8), bad_dx)
        with pytest.raises(deepwave.DeepwaveValueError, match="finite"):
            deepwave.das.fiber_gauge_locations(
                torch.tensor([[0.0, 0.0], [10.0, 0.0]]), 5.0, bad_dx
            )

    # 3. ops.cpml_profiles accepts dt<0, rejects NaN/neg pml_freq & overlapping PML.
    p_pos = deepwave.ops.cpml_profiles((16, 16), 5.0, 0.001, 1500.0, pml_width=3)
    p_neg = deepwave.ops.cpml_profiles((16, 16), 5.0, -0.001, 1500.0, pml_width=3)
    for a, b in zip(p_pos, p_neg, strict=True):
        assert torch.equal(a, b)
    with pytest.raises(deepwave.DeepwaveValueError, match="pml_freq"):
        deepwave.ops.cpml_profiles(
            (16, 16),
            5.0,
            0.001,
            1500.0,
            pml_width=3,
            pml_freq=-10.0,
            grid="elastic",
            mpml_fraction=0.1,
        )
    with pytest.raises(deepwave.DeepwaveValueError, match="pml_freq"):
        deepwave.ops.cpml_profiles(
            (16, 16),
            5.0,
            0.001,
            1500.0,
            pml_width=3,
            pml_freq=float("nan"),
        )
    with pytest.raises(deepwave.DeepwaveValueError, match="overlaps"):
        deepwave.ops.cpml_profiles((12, 12), 5.0, 0.001, 1500.0, pml_width=10)

    # 4. Negative max_vel rejected; time_dispersion.cfl_internal_dt rejects dt <= 0.
    v = torch.full((12, 12), 1500.0, dtype=torch.float64)
    sloc = torch.tensor([[[6, 6]]])
    src = torch.ones((1, 1, 4), dtype=torch.float64)
    with pytest.raises(deepwave.DeepwaveValueError, match="non-negative"):
        deepwave.scalar(
            v,
            10.0,
            0.001,
            max_vel=-2000.0,
            source_amplitudes=src,
            source_locations=sloc,
            pml_width=2,
            pml_freq=10.0,
        )
    with pytest.raises(deepwave.DeepwaveValueError, match="positive"):
        time_dispersion.cfl_internal_dt(5.0, -0.001, 1500.0, ndim=2)
    with pytest.raises(deepwave.DeepwaveValueError, match="positive"):
        time_dispersion.cfl_internal_dt(5.0, 0.0, 1500.0, ndim=2)

    # 5. upsample/downsample preserve shape on empty tensors & reject non-finite shift.
    assert deepwave.discretisation.upsample(torch.empty(1, 0, 10), 2).shape == (
        1,
        0,
        20,
    )
    assert deepwave.discretisation.downsample(torch.empty(1, 0, 10), 2).shape == (
        1,
        0,
        5,
    )
    with pytest.raises(deepwave.DeepwaveValueError, match="divisible"):
        deepwave.discretisation.downsample(torch.empty(1, 0, 7), 2)
    with pytest.raises(deepwave.DeepwaveValueError, match="finite"):
        deepwave.discretisation.downsample(torch.ones(1, 1, 8), 2, shift=float("nan"))

    # 6. n_shots == 0 returns exact padded spatial shape (even on tiny 2x2 models).
    out_empty = deepwave.scalar(
        torch.full((2, 2), 1500.0, dtype=torch.float64),
        10.0,
        0.001,
        source_amplitudes=torch.empty(0, 1, 4, dtype=torch.float64),
        source_locations=torch.empty(0, 1, 2, dtype=torch.long),
        pml_width=3,
        pml_freq=10.0,
    )
    assert out_empty.wavefield_0.shape == (0, 8, 8)

    # 7. survey_pad with all-masked locations falls back to full model (no crash).
    out_masked = deepwave.scalar(
        v,
        10.0,
        0.001,
        source_amplitudes=src,
        source_locations=sloc,
        source_mask=torch.tensor([[False]]),
        survey_pad=[None, 2, None, 2],
        pml_width=2,
        pml_freq=10.0,
    )
    assert out_masked.info.extent == (12, 12)

    # 8. Post-crop non-PML minimum grid size rejected with DeepwaveValueError.
    with pytest.raises(deepwave.DeepwaveValueError, match="requires at least"):
        deepwave.acoustic(
            torch.full((2, 2), 1500.0, dtype=torch.float64),
            torch.full((2, 2), 1000.0, dtype=torch.float64),
            10.0,
            0.001,
            nt=2,
            pressure_0=torch.zeros(1, 2, 2, dtype=torch.float64),
            origin=[0, 0],
            boundary=["free", "pml", "pml", "pml"],
            pml_width=0,
            pml_freq=10.0,
            accuracy=4,
        )
    with pytest.raises(deepwave.DeepwaveValueError, match="requires at least"):
        deepwave.scalar(
            v,
            10.0,
            0.001,
            source_amplitudes=src,
            source_locations=sloc,
            survey_pad=0,
            boundary="periodic",
            pml_width=0,
            pml_freq=10.0,
            accuracy=8,
        )

    # 9. sz == 0 wavefield extent falls back cleanly to model-region or raises.
    out_sz0 = deepwave.scalar(
        v,
        10.0,
        0.001,
        wavefield_0=torch.zeros(1, 6, 6, dtype=torch.float64),
        origin=[0, 0],
        nt=2,
        pml_width=3,
        pml_freq=10.0,
    )
    assert out_sz0.info.extent == (6, 6)
    with pytest.raises(deepwave.DeepwaveRuntimeError):
        deepwave.scalar(
            torch.full((4, 4), 1500.0, dtype=torch.float64),
            10.0,
            0.001,
            wavefield_0=torch.zeros(1, 6, 6, dtype=torch.float64),
            origin=[0, 0],
            nt=2,
            pml_width=3,
            pml_freq=10.0,
        )

    # 10. inference_mode() tensors work with compiled & checkpoint_segments=2.
    with torch.inference_mode():
        wf_inf = torch.zeros(1, 16, 16, dtype=torch.float64)
    for segs in (1, 2):
        v_rg = v.clone().requires_grad_(True)
        out_inf = deepwave.scalar(
            v_rg,
            10.0,
            0.001,
            source_amplitudes=src,
            source_locations=sloc,
            receiver_locations=sloc,
            initial_state={"wavefield_0": wf_inf},
            origin=[0, 0],
            pml_width=2,
            pml_freq=10.0,
            checkpoint_segments=segs,
        )
        out_inf.receiver_amplitudes.square().sum().backward()
        assert v_rg.grad is not None
        assert torch.isfinite(v_rg.grad).all()

    # 11. Mixed (1, *sp) + (n_shots, *sp) batched models accepted.
    out_mb = deepwave.acoustic(
        torch.full((1, 12, 12), 1500.0, dtype=torch.float64),
        torch.full((2, 12, 12), 2000.0, dtype=torch.float64),
        10.0,
        0.001,
        source_amplitudes_volume_rate=torch.ones((2, 1, 4), dtype=torch.float64),
        source_locations_volume_rate=torch.tensor([[[6, 6]], [[6, 7]]]),
        receiver_locations_p=torch.tensor([[[6, 7]], [[6, 6]]]),
        pml_width=2,
        pml_freq=10.0,
    )
    assert out_mb.receiver_amplitudes_p.shape == (2, 1, 4)

    # 12. 1-D elastic with mu < 0 and lamb + 2*mu > 0 succeeds cleanly.
    out_1d = deepwave.elastic(
        torch.full((12,), 1.0e10, dtype=torch.float64),
        torch.full((12,), -1.0e9, dtype=torch.float64),
        torch.full((12,), 1.0 / 2000.0, dtype=torch.float64),
        10.0,
        0.001,
        source_amplitudes_x=torch.ones((1, 1, 4), dtype=torch.float64),
        source_locations_x=torch.tensor([[[6]]]),
        receiver_locations_x=torch.tensor([[[7]]]),
        pml_width=2,
        pml_freq=10.0,
    )
    assert torch.isfinite(out_1d.receiver_amplitudes_x).all()

    # 13. Bad types/values rejected with clean Deepwave exceptions.
    with pytest.raises(deepwave.DeepwaveTypeError):
        deepwave.scalar(
            v,
            10.0,
            0.001,
            source_amplitudes=src,
            source_locations=torch.tensor([[[True, False]]]),
            pml_width=2,
            pml_freq=10.0,
        )
    with pytest.raises(deepwave.DeepwaveTypeError):
        deepwave.scalar(
            v,
            10.0,
            0.001,
            source_amplitudes=src,
            source_locations=torch.zeros(1, 1, 2, dtype=torch.complex64),
            pml_width=2,
            pml_freq=10.0,
        )
    with pytest.raises(deepwave.DeepwaveValueError):
        deepwave.scalar(
            v,
            10.0,
            0.001,
            source_amplitudes=src,
            source_locations=torch.tensor(6),
            pml_width=2,
            pml_freq=10.0,
        )
    with pytest.raises(deepwave.DeepwaveTypeError):
        deepwave.scalar(
            v,
            10.0,
            "0.001",  # type: ignore[arg-type]
            source_amplitudes=src,
            source_locations=sloc,
            pml_width=2,
            pml_freq=10.0,
        )
    with pytest.raises(deepwave.DeepwaveTypeError):
        deepwave.scalar(
            v,
            10.0,
            0.001,
            courant_number=True,  # type: ignore[arg-type]
            source_amplitudes=src,
            source_locations=sloc,
            pml_width=2,
            pml_freq=10.0,
        )
    with pytest.raises(deepwave.DeepwaveRuntimeError):
        deepwave.scalar(
            v,
            10.0,
            0.001,
            origin=[-1, 0],
            source_amplitudes=src,
            source_locations=sloc,
            pml_width=2,
            pml_freq=10.0,
        )
    with pytest.raises(deepwave.DeepwaveRuntimeError):
        deepwave.scalar(
            v,
            10.0,
            0.001,
            survey_pad=True,  # type: ignore[arg-type]
            source_amplitudes=src,
            source_locations=sloc,
            pml_width=2,
            pml_freq=10.0,
        )


@pytest.mark.gpu
@pytest.mark.skipif(not _CUDA_AVAILABLE, reason="CUDA required")
def test_step2_source_mask_device_mismatch_cuda() -> None:
    """Passing a CUDA source_mask with CPU model/source raises device error."""
    v = torch.full((12, 12), 1500.0, dtype=torch.float64)
    sloc = torch.tensor([[[6, 6]]])
    src = torch.ones((1, 1, 4), dtype=torch.float64)
    with pytest.raises(deepwave.DeepwaveRuntimeError, match="device"):
        deepwave.scalar(
            v,
            10.0,
            0.001,
            source_amplitudes=src,
            source_locations=sloc,
            source_mask=torch.tensor([[True]], device="cuda"),
            pml_width=2,
            pml_freq=10.0,
        )


# ---------------------------------------------------------------------------
# 11. Step 3 regressions: Hicks, RunningDFT, NCC 2nd-order, VTI, PM, ckpt
# ---------------------------------------------------------------------------


def test_hicks_jvp_differentiable_ignore_location_and_nan_guards() -> None:
    """Hicks supports torch.func.jvp, differentiable IGNORE_LOCATION, and NaN guards."""
    sp = (16, 18)
    v = torch.full(sp, 1500.0, dtype=torch.float64)
    dv = torch.randn(sp, dtype=torch.float64) * 10.0
    sloc = torch.tensor([[[8.3, 8.7]]], dtype=torch.float64)
    rloc = torch.tensor([[[8.4, 11.2]]], dtype=torch.float64)
    src = torch.randn((1, 1, 6), dtype=torch.float64)

    # 1. torch.func.jvp with float (Hicks) locations works and matches eager.
    def _fwd(backend: str):
        return lambda vi: (
            deepwave.scalar(
                vi,
                10.0,
                0.001,
                max_vel=2000.0,
                source_amplitudes=src,
                source_locations=sloc,
                receiver_locations=rloc,
                pml_width=2,
                pml_freq=10.0,
                backend=backend,
            ).receiver_amplitudes
        )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=deepwave.MigrationWarning)
        pc, tc = torch.func.jvp(_fwd("compiled"), (v,), (dv,))
        pe, t_eager = torch.func.jvp(_fwd("eager"), (v,), (dv,))
    torch.testing.assert_close(pc, pe, atol=1e-11, rtol=1e-11)
    torch.testing.assert_close(tc, t_eager, atol=1e-11, rtol=1e-11)

    # 2. Hicks(differentiable=True) with IGNORE_LOCATION / source_mask works cleanly.
    sloc2 = torch.tensor(
        [
            [
                [8.3, 8.7],
                [float(deepwave.IGNORE_LOCATION), float(deepwave.IGNORE_LOCATION)],
            ]
        ],
        dtype=torch.float64,
        requires_grad=True,
    )
    src2 = torch.randn((1, 2, 6), dtype=torch.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=deepwave.MigrationWarning)
        out = deepwave.scalar(
            v,
            10.0,
            0.001,
            source_amplitudes=src2,
            source_locations=sloc2,
            receiver_locations=rloc,
            pml_width=2,
            pml_freq=10.0,
        )
    (gloc,) = torch.autograd.grad(out.receiver_amplitudes.square().sum(), (sloc2,))
    assert torch.isfinite(gloc).all()
    assert gloc[0, 0].abs().max().item() > 0.0
    assert gloc[0, 1].abs().max().item() == 0.0

    # 3. Non-finite float locations, mixed IGNORE_LOCATION, and bad eps rejected.
    for bad in (float("nan"), float("inf"), float("-inf")):
        bad_loc = torch.tensor([[[bad, 8.0]]], dtype=torch.float64)
        for mode in ("auto", "none", "hicks"):
            with pytest.raises(deepwave.DeepwaveValueError, match="non-finite"):
                deepwave.scalar(
                    v,
                    10.0,
                    0.001,
                    source_amplitudes=src,
                    source_locations=bad_loc,
                    location_interpolation=mode,
                    pml_width=2,
                    pml_freq=10.0,
                )
        with pytest.raises(deepwave.DeepwaveValueError, match="finite"):
            deepwave.Hicks(bad_loc)
    mixed_ign = torch.tensor([[[8.0, float(deepwave.IGNORE_LOCATION)]]])
    with pytest.raises(deepwave.DeepwaveValueError, match="IGNORE_LOCATION"):
        deepwave.Hicks(mixed_ign)
    with pytest.raises(deepwave.DeepwaveValueError, match="eps"):
        deepwave.Hicks(sloc, eps=-1.0)
    with pytest.raises(deepwave.DeepwaveValueError, match="eps"):
        deepwave.Hicks(sloc, eps=float("nan"))


def test_running_dft_wavefield_matches_receiver_phase_and_initial_state() -> None:
    """RunningDFT on wavefield_0 matches receiver_amplitudes in phase and t=0."""
    ny, nx, dt, nt, pw = 14, 16, 0.002, 12, 3
    v = torch.full((ny, nx), 1500.0, dtype=torch.float64)
    src = deepwave.wavelets.ricker(25.0, nt, dt, 0.01).double().reshape(1, 1, -1)
    sl = torch.tensor([[[7, 8]]])
    ry, rx = 7, 10
    rl = torch.tensor([[[ry, rx]]])
    freqs = [10.0, 25.0, 50.0]

    # 1. Starting from rest: wavefield DFT at receiver cell == receiver DFT.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        (dft_rec, dft_wf), _ = deepwave.wavefields.measure(
            deepwave.scalar,
            [v],
            10.0,
            dt,
            {"source_amplitudes": src},
            [
                deepwave.wavefields.RunningDFT(freqs, on="receiver_amplitudes"),
                deepwave.wavefields.RunningDFT(freqs, on="wavefield_0"),
            ],
            source_locations=sl,
            receiver_locations=rl,
            pml_width=pw,
            pml_freq=25.0,
            max_vel=1500.0,
        )
    torch.testing.assert_close(
        dft_wf[:, ry + pw, rx + pw, :], dft_rec[:, 0, :], atol=1e-12, rtol=1e-12
    )

    # 2. Non-zero initial_state (e.g. photoacoustic): t=0 included & differentiable.
    u0 = torch.randn(
        (1, ny + 2 * pw, nx + 2 * pw), dtype=torch.float64, requires_grad=True
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        (dft_rec2, dft_wf2), _ = deepwave.wavefields.measure(
            deepwave.scalar,
            [v],
            10.0,
            dt,
            {"source_amplitudes": src},
            [
                deepwave.wavefields.RunningDFT(freqs, on="receiver_amplitudes"),
                deepwave.wavefields.RunningDFT(freqs, on="wavefield_0"),
            ],
            initial_state={"wavefield_0": u0},
            origin=[0, 0],
            source_locations=sl,
            receiver_locations=rl,
            pml_width=pw,
            pml_freq=25.0,
            max_vel=1500.0,
        )
    torch.testing.assert_close(
        dft_wf2[:, ry + pw, rx + pw, :], dft_rec2[:, 0, :], atol=1e-12, rtol=1e-12
    )
    (gu0,) = torch.autograd.grad(dft_wf2.abs().square().sum(), (u0,))
    assert torch.isfinite(gu0).all()
    assert gu0.abs().max().item() > 0.0

    # 3. Non-finite frequencies rejected; source_field_to_sources handles n_shots=0.
    with pytest.raises(deepwave.DeepwaveValueError, match="finite"):
        deepwave.wavefields.measure(
            deepwave.scalar,
            [v],
            10.0,
            dt,
            {"source_amplitudes": src},
            [deepwave.wavefields.RunningDFT([float("nan")], on="u")],
            source_locations=sl,
            receiver_locations=rl,
            pml_width=pw,
            pml_freq=25.0,
        )
    amps0, locs0 = deepwave.wavefields.source_field_to_sources(
        torch.empty(0, 4, 3, 3, dtype=torch.float64)
    )
    assert amps0.shape == (0, 9, 4)
    assert locs0.shape == (0, 9, 2)


def test_ncc_second_order_gradient_zero_trace_finite(numerics_device: str) -> None:
    """normalised_cross_correlation 2nd-order grads stay finite on zero traces."""
    pred = torch.randn((2, 3, 16), dtype=torch.float64, device=numerics_device)
    pred[0, 0] = 0.0  # mixed zero trace
    pred.requires_grad_(True)
    target = torch.randn((2, 3, 16), dtype=torch.float64, device=numerics_device)
    loss = misfits.normalised_cross_correlation(pred, target)
    (g1,) = torch.autograd.grad(loss, (pred,), create_graph=True)
    assert torch.isfinite(g1).all()
    (g2,) = torch.autograd.grad(g1.square().sum(), (pred,))
    assert torch.isfinite(g2).all()


def test_acoustic_vti_coincident_sources_and_differentiable_p_receivers() -> None:
    """acoustic_vti sums coincident pressure_rate/sigma sources & keeps p-loc grads."""
    sp = (16, 18)
    c11 = torch.full(sp, 4.5e9, dtype=torch.float64)
    c13 = torch.full(sp, 1.5e9, dtype=torch.float64)
    c33 = torch.full(sp, 3.8e9, dtype=torch.float64)
    buoy = torch.full(sp, 1.0 / 2000.0, dtype=torch.float64)
    sloc = torch.tensor([[[8, 8]]])
    rloc = torch.tensor([[[8, 10]]])
    sa_p = torch.randn((1, 1, 6), dtype=torch.float64)
    sa_v = torch.randn((1, 1, 6), dtype=torch.float64)

    # 1. Coincident pressure_rate + sigma_v sources succeed and match eager.
    outs = {}
    for b in ("compiled", "eager"):
        outs[b] = deepwave.acoustic_vti(
            c11,
            c13,
            c33,
            buoy,
            10.0,
            0.0005,
            source_amplitudes_pressure_rate=sa_p,
            source_locations_pressure_rate=sloc,
            source_amplitudes_sigma_v=sa_v,
            source_locations_sigma_v=sloc,
            receiver_locations_p=rloc,
            pml_width=2,
            pml_freq=10.0,
            backend=b,
        ).receiver_amplitudes_p
    torch.testing.assert_close(outs["compiled"], outs["eager"], atol=1e-11, rtol=1e-11)

    # 2. Differentiable receiver_locations_p sharing coords with sigma_v keeps grads.
    def _run_diff(backend: str) -> tuple[torch.Tensor, torch.Tensor]:
        rp = torch.tensor([[[8.3, 10.4]]], dtype=torch.float64, requires_grad=True)
        rv = torch.tensor([[[8.3, 10.4]]], dtype=torch.float64, requires_grad=True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=deepwave.MigrationWarning)
            out = deepwave.acoustic_vti(
                c11,
                c13,
                c33,
                buoy,
                10.0,
                0.0005,
                source_amplitudes_pressure_rate=sa_p,
                source_locations_pressure_rate=sloc,
                receiver_locations_p=rp,
                receiver_locations_sigma_v=rv,
                pml_width=2,
                pml_freq=10.0,
                backend=backend,
            )
        loss = (
            out.receiver_amplitudes_p.square().sum()
            + out.receiver_amplitudes_sigma_v.square().sum()
        )
        gp, gv = torch.autograd.grad(loss, (rp, rv))
        return gp, gv

    gpc, gvc = _run_diff("compiled")
    gpe, gve = _run_diff("eager")
    assert gpc.abs().max().item() > 0.0
    assert gvc.abs().max().item() > 0.0
    torch.testing.assert_close(gpc, gpe, atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(gvc, gve, atol=1e-10, rtol=1e-10)


def test_elastic_pm_bottom_overhang_and_tangential_force_scaling() -> None:
    """Elastic PM classifies bottom/overhang vacuum and scales surface forces 2x."""
    ny, nx = 14, 16
    # 1. Bottom vacuum face (overhang / cavity ceiling) is detected on face[0].
    vp = torch.full((ny, nx), 2200.0, dtype=torch.float64)
    vs = torch.full((ny, nx), 1200.0, dtype=torch.float64)
    rho = torch.full((ny, nx), 2000.0, dtype=torch.float64)
    vp[10:] = 0.0
    vs[10:] = 0.0
    rho[10:] = 0.0
    _, mu, _ = deepwave.vpvsrho_to_lambmubuoyancy(vp, vs, rho)
    from deepwave._physics.elastic_ops import pm_surface_masks

    face, _ = pm_surface_masks(mu.unsqueeze(0), 2)
    assert bool(face[0][0, 9].all())

    # 2. Tangential x-force directly on horizontal PM top surface matches eager.
    vp2 = torch.full((ny, nx), 2200.0, dtype=torch.float64)
    vs2 = torch.full((ny, nx), 1200.0, dtype=torch.float64)
    rho2 = torch.full((ny, nx), 2000.0, dtype=torch.float64)
    vp2[:4] = 0.0
    vs2[:4] = 0.0
    rho2[:4] = 0.0
    l2, m2, b2 = deepwave.vpvsrho_to_lambmubuoyancy(vp2, vs2, rho2)
    sloc = torch.tensor([[[4, 8]]])  # directly on horizontal free surface
    rloc = torch.tensor([[[6, 10]]])
    src = torch.randn((1, 1, 8), dtype=torch.float64)

    outs, grads = {}, {}
    for b in ("compiled", "eager"):
        lt = l2.clone().requires_grad_(True)
        mt = m2.clone().requires_grad_(True)
        bt = b2.clone().requires_grad_(True)
        st = src.clone().requires_grad_(True)
        out = deepwave.elastic(
            lt,
            mt,
            bt,
            10.0,
            0.001,
            source_amplitudes_x=st,
            source_locations_x=sloc,
            receiver_locations_x=rloc,
            pml_width=[0, 2, 2, 2],
            pml_freq=10.0,
            surface_method="pm",
            backend=b,
        )
        outs[b] = out.receiver_amplitudes_x.detach()
        grads[b] = torch.autograd.grad(
            out.receiver_amplitudes_x.square().sum(), (lt, mt, bt, st)
        )
    from helpers import assert_strict_parity

    assert_strict_parity(
        outs["compiled"],
        outs["eager"],
        rtol=1e-12,
        require_nonzero=True,
        label="pm/out",
    )
    for idx, (gc, ge) in enumerate(zip(grads["compiled"], grads["eager"], strict=True)):
        assert_strict_parity(gc, ge, rtol=1e-11, label=f"pm/grad[{idx}]")


def test_checkpointing_revolve_and_uniform_differentiable_locations() -> None:
    """run_segments, revolve, and checkpoint_segments differentiate float locations."""
    sp = (16, 18)
    v = torch.full(sp, 1500.0, dtype=torch.float64)
    src = torch.randn((1, 1, 8), dtype=torch.float64)
    sl0 = torch.tensor([[[8.3, 8.7]]], dtype=torch.float64)
    rl0 = torch.tensor([[[8.4, 10.6]]], dtype=torch.float64)

    def _direct() -> tuple[torch.Tensor, torch.Tensor]:
        sl = sl0.clone().requires_grad_(True)
        rl = rl0.clone().requires_grad_(True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=deepwave.MigrationWarning)
            out = deepwave.scalar(
                v,
                10.0,
                0.001,
                source_amplitudes=src,
                source_locations=sl,
                receiver_locations=rl,
                pml_width=2,
                pml_freq=10.0,
                max_vel=1500.0,
            )
        gs, gr = torch.autograd.grad(out.receiver_amplitudes.square().sum(), (sl, rl))
        return gs, gr

    gs_ref, gr_ref = _direct()
    assert gs_ref.abs().max().item() > 0.0
    assert gr_ref.abs().max().item() > 0.0

    for schedule in ("uniform", "revolve"):
        sl = sl0.clone().requires_grad_(True)
        rl = rl0.clone().requires_grad_(True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=deepwave.MigrationWarning)
            out = deepwave.checkpointing.run_segments(
                deepwave.scalar,
                [v],
                10.0,
                0.001,
                {"source_amplitudes": src},
                n_segments=2,
                checkpoint=True,
                schedule=schedule,
                use_reentrant=False,
                source_locations=sl,
                receiver_locations=rl,
                pml_width=2,
                pml_freq=10.0,
                max_vel=1500.0,
            )
        gs, gr = torch.autograd.grad(out.receiver_amplitudes.square().sum(), (sl, rl))
        torch.testing.assert_close(gs, gs_ref, atol=1e-11, rtol=1e-11)
        torch.testing.assert_close(gr, gr_ref, atol=1e-11, rtol=1e-11)


def test_step3_submodule_guards_transducers_wavelets_das_attenuation() -> None:
    """Submodule fixes: transducers, ormsby peak, das, and attenuation."""
    # 1. transducers: integer locations in delays_to_focus, nt=0 apply_delays, bool.
    int_locs = torch.tensor([[0, 0], [0, 4], [0, 8]], dtype=torch.long)
    delays = deepwave.transducers.delays_to_focus(int_locs, (10.0, 4.0), c=1.5)
    assert delays.is_floating_point()
    assert delays.shape == (3,)
    with pytest.raises(deepwave.DeepwaveValueError, match="at least 1 sample"):
        deepwave.transducers.apply_delays(torch.empty(0), torch.zeros(2), dt=0.001)
    with pytest.raises(deepwave.DeepwaveTypeError, match="n_shots"):
        deepwave.transducers.element_source(
            torch.ones(8), torch.zeros(2, 2), torch.ones(2), n_shots=True
        )

    # 2. ormsby analytic peak stays finite & small far from peak_time; tone_burst |dt|.
    w_far = deepwave.wavelets.ormsby(
        1.0, 2.0, 3.0, 4.0, nt=1, dt=1.0, peak_time=1.0, dtype=torch.float64
    )
    assert torch.isfinite(w_far).all()
    assert w_far.abs().max().item() < 1e-10
    w_huge = deepwave.wavelets.ormsby(
        1.0, 2.0, 3.0, 4.0, nt=4, dt=1.0, peak_time=1e18, dtype=torch.float64
    )
    assert torch.isfinite(w_huge).all()
    assert w_huge.abs().max().item() < 1e-10
    with pytest.warns(UserWarning, match=r"nt \* \|dt\| = 0\.05"):
        deepwave.wavelets.tone_burst(25.0, 5.0, nt=50, dt=-0.001)

    # 3. das.gauge_average rejects int tensors; strain_rate rejects bool gauge_length.
    with pytest.raises(deepwave.DeepwaveTypeError, match="floating-point"):
        deepwave.das.gauge_average(
            torch.arange(5), gauge_length=2.0, channel_spacing=1.0
        )
    with pytest.raises(deepwave.DeepwaveValueError, match="gauge_length"):
        deepwave.das.strain_rate_from_velocities(
            {"y": torch.zeros(1, 2, 4), "x": torch.zeros(1, 2, 4)},
            {"y": torch.zeros(1, 2, 4), "x": torch.zeros(1, 2, 4)},
            torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
            gauge_length=True,  # type: ignore[arg-type]
        )

    # 4. attenuation.response names itself (not viscoacoustic) in error messages.
    with pytest.raises(deepwave.DeepwaveValueError, match=r"attenuation\.response"):
        deepwave.attenuation.response(
            torch.tensor([20.0]), torch.tensor([10.0]), q_freq=-5.0
        )

    # 5. stagger_density_arithmetic_mean(invert_first=True) preserves Zeng et al.
    #    half-density (2 * b) at vacuum-solid faces and handles 1e-30..1e30 contrast.
    from deepwave._physics.stencils import stagger_density_arithmetic_mean

    b_vac = torch.tensor(
        [[[0.0, 0.0, 5e-4, 5e-4], [0.0, 1e-30, 1e30, 0.0]]],
        dtype=torch.float32,
        requires_grad=True,
    )
    by, bx = stagger_density_arithmetic_mean(b_vac, 2, invert_first=True)
    # Row 0: vac->solid at col 1..2 gives 2 * 5e-4 = 1e-3; solid->solid gives 5e-4.
    assert torch.isclose(bx[0, 0, 1], torch.tensor(1e-3))
    assert torch.isclose(bx[0, 0, 2], torch.tensor(5e-4))
    # Row 1: vac->1e-30 gives 2e-30; 1e-30->1e30 gives 2e-30; 1e30->vac gives 2e30.
    assert torch.isclose(bx[0, 1, 0], torch.tensor(2e-30))
    assert torch.isclose(bx[0, 1, 1], torch.tensor(2e-30))
    assert torch.isclose(bx[0, 1, 2], torch.tensor(2e30))
    assert torch.isfinite(by).all()
    assert torch.isfinite(bx).all()
    (by.sum() + bx.sum()).backward()
    assert b_vac.grad is not None
    assert torch.isfinite(b_vac.grad).all()


# ---------------------------------------------------------------------------
# Regressions for v0.2.0 audit Steps 1, 3, 4, and 5
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "device",
    ["cpu"]
    + ([pytest.param("cuda", marks=pytest.mark.gpu)] if _CUDA_AVAILABLE else []),
)
def test_step1_native_silent_gradient_regressions(device: str) -> None:
    """Regressions for native silent-gradient fixes in acoustic_vti, nodal, and Born."""
    from helpers import assert_strict_parity

    dev = torch.device(device)
    g = torch.Generator(device="cpu").manual_seed(202601)

    # 1. acoustic_vti with M-PML + rigid boundary in 2-D and 3-D.
    #    Previously, the M-PML backward path dropped guard-ring adjoint folds
    #    on rigid faces. Use nt=8 in 2-D and nt=6 in 3-D so the wave interacts
    #    strongly with the rigid face and M-PML corner (do not shrink nt below
    #    the face round-trip or the guard-ring adjoint contribution vanishes).
    for ndim, shape, nt in ((2, (12, 14), 8), (3, (9, 10, 11), 6)):
        c33 = (4.0e9 + 3e8 * torch.rand(shape, generator=g, dtype=torch.float64)).to(
            dev
        )
        c11 = (c33 * 1.15).detach().clone()
        c13 = (c33 * 0.45).detach().clone()
        buoy = (5e-4 + 5e-5 * torch.rand(shape, generator=g, dtype=torch.float64)).to(
            dev
        )
        src = torch.randn((1, 1, nt), generator=g, dtype=torch.float64).to(dev)
        # Place source and receiver 1-2 cells from the rigid low-0 face so the
        # guard-ring stencil hits the rigid boundary from step 1 onward.
        sl = torch.tensor([[[1, *(s // 2 for s in shape[1:])]]], device=dev)
        rl = torch.tensor([[[2, *(s // 2 for s in shape[1:])]]], device=dev)
        bc = ["rigid", "pml"] * ndim
        pw = [0, 3] * ndim

        res_vti: dict[str, tuple[torch.Tensor, ...]] = {}
        for bk in ("compiled", "eager"):
            ms = [t.clone().requires_grad_(True) for t in (c11, c13, c33, buoy)]
            st = src.clone().requires_grad_(True)
            out = deepwave.acoustic_vti(
                *ms,
                10.0,
                0.0004,
                source_amplitudes_pressure_rate=st,
                source_locations_pressure_rate=sl,
                receiver_locations_p=rl,
                boundary=bc,
                pml_width=pw,
                pml_freq=10.0,
                mpml_fraction=0.15,
                accuracy=4,
                backend=bk,
            )
            loss = out.receiver_amplitudes_p.pow(2).sum() + out.sigma_v_0.pow(2).sum()
            grads = torch.autograd.grad(loss, (*ms, st))
            res_vti[bk] = (out.receiver_amplitudes_p.detach(), *grads)

        for idx, (gc, ge) in enumerate(
            zip(res_vti["compiled"], res_vti["eager"], strict=True)
        ):
            assert_strict_parity(
                gc,
                ge,
                rtol=1e-11,
                require_nonzero=True,
                label=f"acoustic_vti_mpml_rigid/{ndim}D/{device}[{idx}]",
            )

    # 2. scalar & scalar_born thin-domain (dim < 2*fd_pad - 1) mixed BC + PML.
    #    At accuracy=8, fd_pad=4 so 2*fd_pad - 1 = 7; choosing dim0 = 4 forces
    #    the low-face and high-face guard rings to overlap on the same axis.
    #    Use nt=8 so waves traverse the thin axis multiple times in both fwd/bwd.
    for prop in ("scalar", "scalar_born"):
        for ndim, shape in ((1, (4,)), (2, (4, 12)), (3, (4, 9, 10))):
            v0 = (
                1500.0 + 150.0 * torch.rand(shape, generator=g, dtype=torch.float64)
            ).to(dev)
            dv0 = (40.0 * torch.randn(shape, generator=g, dtype=torch.float64)).to(dev)
            nt_thin = 8
            src = torch.randn((1, 1, nt_thin), generator=g, dtype=torch.float64).to(dev)
            sl = torch.tensor([[[1, *(s // 2 for s in shape[1:])]]], device=dev)
            rl = torch.tensor([[[2, *(s // 2 for s in shape[1:])]]], device=dev)
            bc = ["free", "pml"] + ["pml", "pml"] * (ndim - 1)
            pw = [0, 2] + [2, 2] * (ndim - 1)

            res_thin: dict[str, tuple[torch.Tensor, ...]] = {}
            for bk in ("compiled", "eager"):
                vt = v0.clone().requires_grad_(True)
                st = src.clone().requires_grad_(True)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", category=deepwave.MigrationWarning)
                    if prop == "scalar":
                        out = deepwave.scalar(
                            vt,
                            10.0,
                            0.0004,
                            source_amplitudes=st,
                            source_locations=sl,
                            receiver_locations=rl,
                            boundary=bc,
                            pml_width=pw,
                            pml_freq=10.0,
                            accuracy=8,
                            backend=bk,
                        )
                        loss = out.receiver_amplitudes.pow(2).sum()
                        grads = torch.autograd.grad(loss, (vt, st))
                        res_thin[bk] = (out.receiver_amplitudes.detach(), *grads)
                    else:
                        dvt = dv0.clone().requires_grad_(True)
                        out = deepwave.scalar_born(
                            vt,
                            10.0,
                            0.0004,
                            dv=dvt,
                            source_amplitudes=st,
                            source_locations=sl,
                            bg_receiver_locations=rl,
                            sc_receiver_locations=rl,
                            boundary=bc,
                            pml_width=pw,
                            pml_freq=10.0,
                            accuracy=8,
                            backend=bk,
                        )
                        loss = (
                            out.bg_receiver_amplitudes.pow(2).sum()
                            + out.sc_receiver_amplitudes.pow(2).sum()
                        )
                        grads = torch.autograd.grad(loss, (vt, dvt, st))
                        res_thin[bk] = (out.sc_receiver_amplitudes.detach(), *grads)

            for idx, (gc, ge) in enumerate(
                zip(res_thin["compiled"], res_thin["eager"], strict=True)
            ):
                assert_strict_parity(
                    gc,
                    ge,
                    rtol=1e-11,
                    require_nonzero=True,
                    label=f"thin_domain/{prop}/{ndim}D/{device}[{idx}]",
                )

    # 3. elastic_born trace-only (frozen models, only source requires_grad):
    #    exercises the CPU trace-only guard in dw_elastic_driver.cpp where
    #    background snapshot storage is omitted while scattered receivers are
    #    differentiated with respect to source_amplitudes.
    sh2 = (12, 14)
    nt_eb = 8  # enough steps for scattered energy to reach sc_receiver
    l0 = (2.0e9 + 2e8 * torch.rand(sh2, generator=g, dtype=torch.float64)).to(dev)
    m0 = (1.0e9 + 1e8 * torch.rand(sh2, generator=g, dtype=torch.float64)).to(dev)
    b0 = (5e-4 + 4e-5 * torch.rand(sh2, generator=g, dtype=torch.float64)).to(dev)
    dl0 = (1e8 * torch.randn(sh2, generator=g, dtype=torch.float64)).to(dev)
    src_eb = torch.randn((1, 1, nt_eb), generator=g, dtype=torch.float64).to(dev)
    sl_eb = torch.tensor([[[5, 6]]], device=dev)
    rl_eb = torch.tensor([[[7, 8]]], device=dev)
    eb_grads: dict[str, torch.Tensor] = {}
    for bk in ("compiled", "eager"):
        st = src_eb.clone().requires_grad_(True)
        out_eb = deepwave.elastic_born(
            l0,
            m0,
            b0,
            10.0,
            0.0005,
            dlamb=dl0,
            source_amplitudes_pressure_rate=st,
            source_locations_pressure_rate=sl_eb,
            sc_receiver_locations_p=rl_eb,
            pml_width=2,
            pml_freq=10.0,
            accuracy=4,
            backend=bk,
        )
        (eb_grads[bk],) = torch.autograd.grad(
            out_eb.sc_receiver_amplitudes_p.pow(2).sum(), (st,)
        )
    assert_strict_parity(
        eb_grads["compiled"],
        eb_grads["eager"],
        rtol=1e-11,
        require_nonzero=True,
        label=f"elastic_born_trace_only/{device}",
    )

    # 4. viscoacoustic ar_is_1d (homogeneous Q with multi-mechanism L=2 and
    #    heterogeneous v, rho) compiled vs eager parity.
    v_va = (1500.0 + 150.0 * torch.rand(sh2, generator=g, dtype=torch.float64)).to(dev)
    r_va = (2000.0 + 200.0 * torch.rand(sh2, generator=g, dtype=torch.float64)).to(dev)
    q_va = torch.full(sh2, 30.0, dtype=torch.float64, device=dev)
    va_res: dict[str, tuple[torch.Tensor, ...]] = {}
    for bk in ("compiled", "eager"):
        vt, rt, qt = (t.clone().requires_grad_(True) for t in (v_va, r_va, q_va))
        out_va = deepwave.viscoacoustic(
            vt,
            rt,
            qt,
            10.0,
            0.0005,
            q_n_mechanisms=2,
            q_band=(5.0, 30.0),
            source_amplitudes_pressure_rate=src_eb,
            source_locations_pressure_rate=sl_eb,
            receiver_locations_p=rl_eb,
            pml_width=2,
            pml_freq=10.0,
            accuracy=4,
            backend=bk,
        )
        grads_va = torch.autograd.grad(
            out_va.receiver_amplitudes_p.pow(2).sum(), (vt, rt, qt)
        )
        va_res[bk] = (out_va.receiver_amplitudes_p.detach(), *grads_va)
    for idx, (gc, ge) in enumerate(
        zip(va_res["compiled"], va_res["eager"], strict=True)
    ):
        assert_strict_parity(
            gc,
            ge,
            rtol=1e-11,
            require_nonzero=True,
            label=f"viscoacoustic_ar1d/{device}[{idx}]",
        )


def test_step3_core_propagator_storage_survey_and_hicks_regressions() -> None:
    """Regressions for survey pml_freq, Storage, PropagatorModule, Hicks, n_batch=0."""
    from deepwave._storage import downgraded_storage_mode

    # 1. survey() pml_freq must match monolithic when nt truncates source_amplitudes.
    v = torch.full((14, 14), 1500.0, dtype=torch.float64)
    dt = 0.004
    # Build a 100-sample wavelet whose first 40 samples oscillate at 15 Hz and
    # whose late tail oscillates at 80 Hz; passing nt=40 must infer pml_freq
    # strictly from [:40] rather than the full 100-sample tensor.
    t = torch.arange(100, dtype=torch.float64) * dt
    w = torch.sin(2.0 * torch.pi * 15.0 * t)
    w[40:] = 10.0 * torch.sin(2.0 * torch.pi * 80.0 * t[40:])
    sa = w.reshape(1, 1, 100).repeat(2, 1, 1)
    sl = torch.tensor([[[6, 6]], [[6, 7]]])
    rl = torch.tensor([[[8, 6]], [[8, 7]]])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=deepwave.PmlFreqInferenceWarning)
        out_mono = deepwave.scalar(
            v,
            10.0,
            dt,
            nt=40,
            source_amplitudes=sa,
            source_locations=sl,
            receiver_locations=rl,
            pml_width=3,
        )
        out_surv = deepwave.survey(
            deepwave.scalar,
            v,
            10.0,
            dt,
            nt=40,
            source_amplitudes=sa,
            source_locations=sl,
            receiver_locations=rl,
            pml_width=3,
            max_shots_per_batch=1,
        )
    assert out_surv.info.pml_freq == pytest.approx(out_mono.info.pml_freq, rel=1e-12)
    assert out_surv.info.pml_freq < 30.0
    torch.testing.assert_close(
        out_surv.receiver_amplitudes, out_mono.receiver_amplitudes, rtol=1e-12, atol=0.0
    )

    # 2. Storage strict bool/path checks and downgraded_storage_mode("cpu:0").
    with pytest.raises(deepwave.DeepwaveTypeError, match="lossy_compression"):
        deepwave.Storage(lossy_compression=1)  # type: ignore[arg-type]
    with pytest.raises(deepwave.DeepwaveValueError, match="storage_mode"):
        deepwave.Storage(mode=123)  # type: ignore[arg-type]
    with pytest.raises(deepwave.DeepwaveTypeError, match="path"):
        deepwave.Storage(mode="disk", path=123)  # type: ignore[arg-type]
    assert downgraded_storage_mode("cpu", torch.device("cpu:0")) == "device"

    # 3. PropagatorModule live storage @property reflection & ScalarBorn(scatter=...).
    mod = deepwave.Scalar(v.clone(), 10.0)
    mod.storage = deepwave.Storage(mode="cpu", lossy_compression=True)
    assert mod.storage_mode == "cpu"
    assert mod.storage_compression is True
    mod_sb = deepwave.ScalarBorn(v.clone(), 10.0, dv=torch.zeros_like(v))
    with pytest.raises(TypeError, match="scatter"):
        mod_sb(
            dt,
            scatter=torch.zeros_like(v),
            source_amplitudes=sa[..., :4],
            source_locations=sl,
        )

    # 4. ElasticVti.__init__ eager 2-D/3-D c66 checks.
    m2 = torch.full((8, 8), 4.0e9, dtype=torch.float64)
    b2 = torch.full((8, 8), 5e-4, dtype=torch.float64)
    with pytest.raises(deepwave.DeepwaveValueError, match="c66"):
        deepwave.ElasticVti(m2, m2 * 0.4, m2, m2 * 0.3, b2, 10.0, c66=m2 * 0.3)
    m3 = torch.full((6, 6, 6), 4.0e9, dtype=torch.float64)
    b3 = torch.full((6, 6, 6), 5e-4, dtype=torch.float64)
    with pytest.raises(deepwave.DeepwaveValueError, match="c66"):
        deepwave.ElasticVti(m3, m3 * 0.4, m3, m3 * 0.3, b3, [10.0, 10.0, 10.0])

    # 5. n_batch == 0 preserves autograd graph across all 10 propagators.
    sh = (8, 8)
    sl0 = torch.empty((0, 1, 2), dtype=torch.long)
    rl0 = torch.empty((0, 1, 2), dtype=torch.long)
    sa0 = torch.empty((0, 1, 4), dtype=torch.float64, requires_grad=True)
    v_rg = torch.full(sh, 1500.0, dtype=torch.float64, requires_grad=True)
    r_rg = torch.full(sh, 2000.0, dtype=torch.float64, requires_grad=True)
    q_rg = torch.full(sh, 30.0, dtype=torch.float64, requires_grad=True)
    la_rg = torch.full(sh, 2.0e9, dtype=torch.float64, requires_grad=True)
    mu_rg = torch.full(sh, 1.0e9, dtype=torch.float64, requires_grad=True)
    bu_rg = torch.full(sh, 5e-4, dtype=torch.float64, requires_grad=True)
    c11_rg = torch.full(sh, 4.5e9, dtype=torch.float64, requires_grad=True)
    c13_rg = torch.full(sh, 1.5e9, dtype=torch.float64, requires_grad=True)
    c33_rg = torch.full(sh, 4.0e9, dtype=torch.float64, requires_grad=True)
    c55_rg = torch.full(sh, 1.1e9, dtype=torch.float64, requires_grad=True)
    dv_rg = torch.zeros(sh, dtype=torch.float64, requires_grad=True)
    zero_batch_calls = [
        (
            "scalar",
            lambda: (
                deepwave.scalar(
                    v_rg,
                    10.0,
                    0.001,
                    source_amplitudes=sa0,
                    source_locations=sl0,
                    receiver_locations=rl0,
                    pml_width=2,
                    pml_freq=10.0,
                ).receiver_amplitudes
            ),
            v_rg,
        ),
        (
            "scalar_born",
            lambda: (
                deepwave.scalar_born(
                    v_rg,
                    10.0,
                    0.001,
                    dv=dv_rg,
                    source_amplitudes=sa0,
                    source_locations=sl0,
                    sc_receiver_locations=rl0,
                    pml_width=2,
                    pml_freq=10.0,
                ).sc_receiver_amplitudes
            ),
            dv_rg,
        ),
        (
            "acoustic",
            lambda: (
                deepwave.acoustic(
                    v_rg,
                    r_rg,
                    10.0,
                    0.001,
                    source_amplitudes_volume_rate=sa0,
                    source_locations_volume_rate=sl0,
                    receiver_locations_p=rl0,
                    pml_width=2,
                    pml_freq=10.0,
                ).receiver_amplitudes_p
            ),
            v_rg,
        ),
        (
            "acoustic_born",
            lambda: (
                deepwave.acoustic_born(
                    v_rg,
                    r_rg,
                    10.0,
                    0.001,
                    dv=dv_rg,
                    source_amplitudes_volume_rate=sa0,
                    source_locations_volume_rate=sl0,
                    sc_receiver_locations_p=rl0,
                    pml_width=2,
                    pml_freq=10.0,
                ).sc_receiver_amplitudes_p
            ),
            dv_rg,
        ),
        (
            "viscoacoustic",
            lambda: (
                deepwave.viscoacoustic(
                    v_rg,
                    r_rg,
                    q_rg,
                    10.0,
                    0.001,
                    q_freq=10.0,
                    source_amplitudes_pressure_rate=sa0,
                    source_locations_pressure_rate=sl0,
                    receiver_locations_p=rl0,
                    pml_width=2,
                    pml_freq=10.0,
                ).receiver_amplitudes_p
            ),
            q_rg,
        ),
        (
            "acoustic_vti",
            lambda: (
                deepwave.acoustic_vti(
                    c11_rg,
                    c13_rg,
                    c33_rg,
                    bu_rg,
                    10.0,
                    0.001,
                    source_amplitudes_pressure_rate=sa0,
                    source_locations_pressure_rate=sl0,
                    receiver_locations_p=rl0,
                    pml_width=2,
                    pml_freq=10.0,
                ).receiver_amplitudes_p
            ),
            c11_rg,
        ),
        (
            "elastic",
            lambda: (
                deepwave.elastic(
                    la_rg,
                    mu_rg,
                    bu_rg,
                    10.0,
                    0.001,
                    source_amplitudes_pressure_rate=sa0,
                    source_locations_pressure_rate=sl0,
                    receiver_locations_p=rl0,
                    pml_width=2,
                    pml_freq=10.0,
                ).receiver_amplitudes_p
            ),
            la_rg,
        ),
        (
            "elastic_born",
            lambda: (
                deepwave.elastic_born(
                    la_rg,
                    mu_rg,
                    bu_rg,
                    10.0,
                    0.001,
                    dlamb=dv_rg,
                    source_amplitudes_pressure_rate=sa0,
                    source_locations_pressure_rate=sl0,
                    sc_receiver_locations_p=rl0,
                    pml_width=2,
                    pml_freq=10.0,
                ).sc_receiver_amplitudes_p
            ),
            dv_rg,
        ),
        (
            "elastic_vti",
            lambda: (
                deepwave.elastic_vti(
                    c11_rg,
                    c13_rg,
                    c33_rg,
                    c55_rg,
                    bu_rg,
                    10.0,
                    0.001,
                    source_amplitudes_pressure_rate=sa0,
                    source_locations_pressure_rate=sl0,
                    receiver_locations_p=rl0,
                    pml_width=2,
                    pml_freq=10.0,
                ).receiver_amplitudes_p
            ),
            c11_rg,
        ),
        (
            "viscoelastic",
            lambda: (
                deepwave.viscoelastic(
                    la_rg,
                    mu_rg,
                    bu_rg,
                    q_rg,
                    q_rg,
                    10.0,
                    0.001,
                    q_freq=10.0,
                    source_amplitudes_pressure_rate=sa0,
                    source_locations_pressure_rate=sl0,
                    receiver_locations_p=rl0,
                    pml_width=2,
                    pml_freq=10.0,
                ).receiver_amplitudes_p
            ),
            q_rg,
        ),
    ]
    for prop_name, call_fn, target in zero_batch_calls:
        rec0 = call_fn()
        assert rec0.shape == (0, 1, 4), f"{prop_name}: wrong zero-batch shape"
        assert rec0.requires_grad, f"{prop_name}: zero-batch disconnected autograd"
        (g_zero,) = torch.autograd.grad(rec0.sum(), (target,))
        assert g_zero.shape == target.shape
        assert torch.all(g_zero == 0)

    # 6. Hicks regressions: 2nd-order on-node monopole & dipole finite grads,
    #    f32 shift-invariance, location_interpolation="none"+requires_grad,
    #    reflecting-surface OOB folding, and vmap guard.
    for is_monopole in (True, False):
        loc_on = torch.tensor([[[5.0]]], dtype=torch.float64, requires_grad=True)
        h_on = Hicks(
            loc_on,
            halfwidth=4,
            monopole=torch.tensor([[is_monopole]]),
            dipole_dim=torch.tensor([[0]]),
            model_shape=[16],
            dtype=torch.float64,
            differentiable=True,
        )
        amp_on = torch.ones((1, 1, 1), dtype=torch.float64)
        out_on = h_on.source(amp_on)
        w_on = torch.arange(1, out_on.shape[1] + 1, dtype=torch.float64).view(1, -1, 1)
        (g1,) = torch.autograd.grad((out_on * w_on).sum(), loc_on, create_graph=True)
        (g2,) = torch.autograd.grad(g1.sum(), loc_on)
        assert torch.isfinite(g1).all()
        assert torch.isfinite(g2).all()

    # Shift-invariance: loc=10.25 vs loc=100000.25 (exact dyadic fraction in
    # float32) and loc=10.3 vs loc=100000.3 (in float64) must yield identical
    # interpolation weights without catastrophic cancellation in floor offsets.
    for dtype_si, base_lo, base_hi in (
        (torch.float32, 10.25, 100000.25),
        (torch.float64, 10.3, 100000.3),
    ):
        h_small = Hicks(
            torch.tensor([[[base_lo]]], dtype=dtype_si), halfwidth=4, dtype=dtype_si
        )
        h_large = Hicks(
            torch.tensor([[[base_hi]]], dtype=dtype_si), halfwidth=4, dtype=dtype_si
        )
        amp1 = torch.ones((1, 1, 1), dtype=dtype_si)
        torch.testing.assert_close(
            h_small.source(amp1), h_large.source(amp1), rtol=1e-6, atol=1e-7
        )

    # location_interpolation="none" + floating locations with requires_grad=True
    with pytest.raises(deepwave.DeepwaveValueError, match="location_interpolation"):
        deepwave.scalar(
            v,
            10.0,
            dt,
            source_amplitudes=sa[..., :4],
            source_locations=torch.tensor(
                [[[5.2, 6.3]], [[6.2, 7.3]]], dtype=torch.float64, requires_grad=True
            ),
            location_interpolation="none",
            pml_width=2,
            pml_freq=10.0,
        )

    # Reflecting surface folding on far-OOB coordinates must not crash or emit
    # out-of-bounds indices (all folded indices remain in [0, 16) or empty).
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=deepwave.MigrationWarning)
        h_oob = Hicks(
            torch.tensor([[[-50.0]]], dtype=torch.float64),
            halfwidth=4,
            model_shape=[16],
            free_surfaces=[True, False],
        )
        locs_oob = h_oob.get_locations()
        assert (locs_oob >= 0).all()
        assert (locs_oob < 16).all()

    # Hicks inside torch.func.vmap raises cleanly instead of silently failing.
    with pytest.raises(deepwave.DeepwaveNotImplementedError, match="vmap"):
        torch.func.vmap(
            lambda loc: Hicks(loc.unsqueeze(0), halfwidth=2).source(torch.ones(1, 1, 1))
        )(torch.tensor([[[5.3]], [[6.3]]], dtype=torch.float64))

    # 7. acoustic_vti mismatched multi-channel checks & staggered m_d==1 / step_ratio.
    with pytest.raises(deepwave.DeepwaveRuntimeError):
        deepwave.acoustic_vti(
            c11_rg.detach(),
            c13_rg.detach(),
            c33_rg.detach(),
            bu_rg.detach(),
            10.0,
            0.0005,
            source_amplitudes_sigma_v=sa[:1, :, :4],
            pml_width=2,
            pml_freq=10.0,
        )
    # Staggered grid requires >= 2 cells along every spatial axis.
    with pytest.raises(deepwave.DeepwaveValueError, match="at least 2"):
        deepwave.acoustic(
            torch.full((1, 8), 1500.0, dtype=torch.float64),
            torch.full((1, 8), 2000.0, dtype=torch.float64),
            10.0,
            0.0005,
            source_amplitudes_volume_rate=sa[:1, :, :4],
            source_locations_volume_rate=torch.tensor([[[0, 4]]]),
            pml_width=2,
            pml_freq=10.0,
        )
    # Pathologically huge dt triggering step_ratio > 100_000 is rejected cleanly.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=UserWarning)
        with pytest.raises(deepwave.DeepwaveValueError, match="step_ratio"):
            deepwave.scalar(
                v,
                1.0,
                1e4,
                source_amplitudes=sa[:1, :, :4],
                source_locations=sl[:1],
                pml_width=2,
                pml_freq=10.0,
            )


def test_step4_helper_modules_and_ops_regressions() -> None:
    """Regressions for CPU MKL FFT stride-0 grad, misfits, ops, and utility modules."""
    from deepwave._engine.validation import reciprocal_vacuum_safe

    # 1. CPU Intel oneMKL FFT stride-0 grad_output crash on .sum()/.mean().backward(),
    #    plus torch.func.grad and torch.func.jvp, across f32 and f64.
    for dtype in (torch.float32, torch.float64):
        sig = torch.randn((2, 1, 32), dtype=dtype, requires_grad=True)
        for out in (
            time_dispersion.correct_source(sig, 0.002),
            time_dispersion.correct_receivers(sig, 0.002),
            discretisation.upsample(sig, 2),
            discretisation.downsample(sig, 2),
            transducers.apply_delays(sig[0, 0], torch.tensor([0.0, 0.001]), 0.002),
        ):
            (g_sum,) = torch.autograd.grad(out.sum(), (sig,), retain_graph=True)
            (g_mean,) = torch.autograd.grad(out.mean(), (sig,))
            assert torch.isfinite(g_sum).all()
            assert torch.isfinite(g_mean).all()

        # Verify torch.func.grad and torch.func.jvp through irfft_grad_safe.
        sig0 = sig.detach().clone()
        g_func = torch.func.grad(lambda x: discretisation.upsample(x, 2).sum())(sig0)
        _, tang = torch.func.jvp(
            lambda x: discretisation.upsample(x, 2), (sig0,), (torch.ones_like(sig0),)
        )
        assert torch.isfinite(g_func).all()
        assert torch.isfinite(tang).all()

    # 2. reciprocal_vacuum_safe preserves NaN -> NaN and +/-Inf -> 0.
    x_rv = torch.tensor([0.0, 2.0, float("nan"), float("inf"), float("-inf")])
    y_rv = reciprocal_vacuum_safe(x_rv)
    assert y_rv[0].item() == 0.0
    assert y_rv[1].item() == pytest.approx(0.5)
    assert torch.isnan(y_rv[2])
    assert y_rv[3].item() == 0.0
    assert y_rv[4].item() == 0.0

    # 3. misfits.normalised_cross_correlation NaN/Inf propagation (even against
    #    all-zero target), misfits.envelope f16/bf16 rejection, device mismatch.
    z_tgt = torch.zeros((1, 2, 16), dtype=torch.float64)
    p_nan = torch.zeros((1, 2, 16), dtype=torch.float64)
    p_nan[0, 0, 3] = float("nan")
    p_inf = torch.zeros((1, 2, 16), dtype=torch.float64)
    p_inf[0, 0, 3] = float("inf")
    assert torch.isnan(misfits.normalised_cross_correlation(p_nan, z_tgt))
    assert torch.isnan(misfits.normalised_cross_correlation(p_inf, z_tgt))
    for bad_dt in (torch.float16, torch.bfloat16):
        with pytest.raises(deepwave.DeepwaveTypeError, match=r"float32|float64"):
            misfits.envelope(
                torch.zeros((1, 8), dtype=bad_dt), torch.zeros((1, 8), dtype=bad_dt)
            )
    with pytest.raises(deepwave.DeepwaveTypeError, match="tensor"):
        misfits.normalised_cross_correlation([1.0, 2.0], torch.ones(2))  # type: ignore[arg-type]

    # 4. ops.revolve_time_loop: in-place state update gives exact grad + functorch
    #    (grad, vmap(grad), jvp) + strict nt/n_checkpoints validation.
    def _inplace_step(t, st, inp):
        (u,) = st
        (a,) = inp
        u.add_(a * (t + 1.0))
        return (u,), u.clone()

    a_ref = torch.tensor([1.5, -0.5], dtype=torch.float64, requires_grad=True)
    u_ref = torch.tensor([0.2, 0.3], dtype=torch.float64)
    st_r = (u_ref.clone(),)
    outs_r = []
    for t_i in range(6):
        st_r, o_i = _inplace_step(t_i, st_r, (a_ref,))
        outs_r.append(o_i)
    (ga_ref,) = torch.autograd.grad(
        torch.stack(outs_r).pow(2).sum() + st_r[0].pow(2).sum(), (a_ref,)
    )

    a_ck = a_ref.detach().clone().requires_grad_(True)
    st_c, outs_c = ops.revolve_time_loop(
        _inplace_step, (u_ref.clone(),), (a_ck,), nt=6, n_checkpoints=2
    )
    (ga_ck,) = torch.autograd.grad(
        torch.stack(outs_c).pow(2).sum() + st_c[0].pow(2).sum(), (a_ck,)
    )
    torch.testing.assert_close(ga_ck, ga_ref, rtol=1e-12, atol=0.0)

    # Functorch grad, vmap(grad), and jvp through revolve_time_loop
    # (out-of-place step required by PyTorch vmap when state is unbatched).
    def _oop_step(t, st, inp):
        (u,) = st
        (a,) = inp
        u_next = u + a * (t + 1.0)
        return (u_next,), u_next

    def _rev_loss(a_in: torch.Tensor) -> torch.Tensor:
        s_out, o_list = ops.revolve_time_loop(
            _oop_step, (u_ref.clone(),), (a_in,), nt=5, n_checkpoints=2
        )
        return torch.stack(o_list).pow(2).sum() + s_out[0].pow(2).sum()

    g_f = torch.func.grad(_rev_loss)(a_ref.detach())
    assert torch.isfinite(g_f).all()
    ab = torch.stack([a_ref.detach(), a_ref.detach() * 2.0])
    gv_f = torch.func.vmap(torch.func.grad(_rev_loss))(ab)
    assert gv_f.shape == ab.shape
    assert torch.isfinite(gv_f).all()
    _, j_f = torch.func.jvp(_rev_loss, (a_ref.detach(),), (torch.ones_like(a_ref),))
    assert torch.isfinite(j_f).all()

    with pytest.raises(deepwave.DeepwaveTypeError, match="nt"):
        ops.revolve_time_loop(_inplace_step, (u_ref,), (a_ref,), nt=True)
    with pytest.raises(deepwave.DeepwaveValueError, match="n_checkpoints"):
        ops.revolve_time_loop(_inplace_step, (u_ref,), (a_ref,), nt=4, n_checkpoints=-1)

    # 5. ops.scatter_add/gather empty field parity, Hicks object error, scale checks,
    #    and cpml_profiles avail < 1 check.
    ef = torch.empty((0, 8, 8), dtype=torch.float64)
    ea = torch.empty((0, 2), dtype=torch.float64)
    el = torch.empty((0, 2, 2), dtype=torch.long)
    assert torch.equal(
        ops.scatter_add(ef, ea, el, backend="compiled"),
        ops.scatter_add(ef, ea, el, backend="eager"),
    )
    assert torch.equal(
        ops.gather(ef, el, backend="compiled"),
        ops.gather(ef, el, backend="eager"),
    )
    h_obj = Hicks(torch.tensor([[[4.2, 4.3]]]))
    with pytest.raises(deepwave.DeepwaveTypeError, match="locations"):
        ops.gather(torch.zeros((1, 8, 8)), h_obj)  # type: ignore[arg-type]
    with pytest.raises(deepwave.DeepwaveValueError, match="scale"):
        ops.gather(torch.zeros((1, 8, 8)), torch.tensor([[[4, 4]]]), scale=float("nan"))
    with pytest.raises(deepwave.DeepwaveTypeError, match="scale"):
        ops.gather(torch.zeros((1, 8, 8)), torch.tensor([[[4, 4]]]), scale=True)
    with pytest.raises(deepwave.DeepwaveTypeError, match="floating-point"):
        ops.gather(torch.zeros((1, 8, 8), dtype=torch.int64), torch.tensor([[[4, 4]]]))
    with pytest.raises(deepwave.DeepwaveValueError, match=r"pml_width|fit|available"):
        ops.cpml_profiles((4, 4), 5.0, 0.001, 1500.0, pml_width=4, accuracy=4)

    # 6. wavelets.ricker product overflow & nt=0 window validation.
    w_ovf = wavelets.ricker(10.0, nt=8, dt=0.001, peak_time=1e18, dtype=torch.float32)
    assert torch.isfinite(w_ovf).all()
    with pytest.raises(deepwave.DeepwaveValueError, match="window"):
        wavelets.tone_burst(10.0, 3.0, nt=0, dt=0.001, window="not_a_window")  # type: ignore[arg-type]

    # 7. attenuation subnormal Q=1e-40 & huge vp=1e20 scale invariance + vs/vp guard.
    vp_h = torch.tensor([1e20], dtype=torch.float64)
    vs_h = torch.tensor([0.5e20], dtype=torch.float64)
    q_sub = torch.tensor([1e-40], dtype=torch.float64)
    qk_h, qs_h = attenuation.qpqs_to_qkqs(vp_h, vs_h, q_sub, q_sub)
    assert torch.isfinite(qk_h).all()
    assert torch.isfinite(qs_h).all()
    qp_b, _qs_b = attenuation.qkqs_to_qpqs(vp_h, vs_h, qk_h, qs_h)
    torch.testing.assert_close(qp_b, q_sub, rtol=1e-12, atol=0.0)
    with pytest.raises(deepwave.DeepwaveValueError, match=r"vs|vp|bulk|0\.75"):
        attenuation.qpqs_to_qkqs(
            torch.tensor([1000.0]),
            torch.tensor([900.0]),
            torch.tensor([30.0]),
            torch.tensor([30.0]),
        )

    # 8. das: int velocity rejection, dtype mismatch, tiny coord norm, strict dim.
    with pytest.raises(deepwave.DeepwaveTypeError, match="floating-point"):
        das.strain_rate_from_velocities(
            {
                "y": torch.zeros((1, 2, 4), dtype=torch.int64),
                "x": torch.zeros((1, 2, 4), dtype=torch.int64),
            },
            {
                "y": torch.zeros((1, 2, 4), dtype=torch.int64),
                "x": torch.zeros((1, 2, 4), dtype=torch.int64),
            },
            torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
            gauge_length=10.0,
        )
    tiny_pts = torch.tensor(
        [[0.0, 0.0], [1e-25, 0.0], [2e-25, 0.0]], dtype=torch.float32
    )
    p_l, m_l, tang_l = das.fiber_gauge_locations(
        tiny_pts, gauge_length=1.0, grid_spacing=1.0
    )
    assert torch.isfinite(p_l).all()
    assert torch.isfinite(m_l).all()
    assert torch.isfinite(tang_l).all()
    with pytest.raises(deepwave.DeepwaveTypeError, match="dim"):
        das.gauge_average(
            torch.randn(8), gauge_length=2.0, channel_spacing=1.0, dim=True
        )

    # 9. discretisation: suggest_discretisation, cosine_taper_end, empty autograd.
    sugg = discretisation.suggest_discretisation(1e-200, 1.0, 2)
    assert sugg.dt > 0.0
    assert torch.isfinite(torch.tensor(sugg.dt))
    with pytest.raises(deepwave.DeepwaveTypeError, match="min_points_per_wavelength"):
        discretisation.suggest_discretisation(
            1500.0, 25.0, 2, min_points_per_wavelength=True
        )
    with pytest.raises(deepwave.DeepwaveValueError, match="dimension"):
        discretisation.cosine_taper_end(torch.tensor(1.0), 1)
    empty_sig = torch.empty((1, 0), dtype=torch.float64, requires_grad=True)
    up_e = discretisation.upsample(empty_sig, 2)
    assert up_e.requires_grad
    (ge_up,) = torch.autograd.grad(up_e.sum(), (empty_sig,))
    assert ge_up.shape == empty_sig.shape

    # 10. anisotropy.elliptical_source_taper huge c11/c33 & epsilon < -0.5.
    c_huge = torch.full((6, 6), 1e20, dtype=torch.float32)
    sl_tap = torch.tensor([[[3, 3]]])
    c13_t = anisotropy.elliptical_source_taper(
        c_huge, c_huge * 0.5, c_huge, sl_tap, 2.0
    )
    assert torch.isfinite(c13_t).all()
    with pytest.raises(deepwave.DeepwaveValueError, match=r"non-negative|negative"):
        anisotropy.elliptical_source_taper(
            torch.full((6, 6), -1.0),
            torch.full((6, 6), 0.5),
            torch.full((6, 6), 1.0),
            sl_tap,
            2.0,
        )
    with pytest.raises(deepwave.DeepwaveValueError, match="epsilon"):
        anisotropy.thomsen_to_cij(
            torch.tensor([2000.0]),
            torch.tensor([1000.0]),
            torch.tensor([2000.0]),
            epsilon=torch.tensor([-0.6]),
            delta=torch.tensor([0.0]),
        )

    # 11. transducers: empty delays, empty wavelet, arc_element > 2pi.
    d_empty = transducers.apply_delays(torch.ones(8), torch.empty(0), dt=0.001)
    assert d_empty.shape == (0, 8)
    with pytest.raises(deepwave.DeepwaveValueError, match="at least 1"):
        transducers.element_source(torch.empty(0), torch.zeros((2, 2)), torch.ones(2))
    with pytest.raises(deepwave.DeepwaveValueError, match="2"):
        transducers.arc_element(
            centre_of_curvature=(0.0, 0.0), radius=5.0, angles=(0.0, 7.0), spacing=1.0
        )

    # 12. wavefields.measure: 0-receiver preserves [n_shots, 0, n_freq] & autograd,
    #     and nt=0 on wavefield measurement raises cleanly.
    v_wf = torch.full((10, 10), 1500.0, dtype=torch.float64, requires_grad=True)
    res_m = wavefields.measure(
        deepwave.scalar,
        [v_wf],
        10.0,
        0.001,
        {"source_amplitudes": torch.ones((1, 1, 4), dtype=torch.float64)},
        [wavefields.RunningDFT(frequencies=[10.0])],
        source_locations=torch.tensor([[[5, 5]]]),
        receiver_locations=torch.empty((1, 0, 2), dtype=torch.long),
        pml_width=2,
        pml_freq=10.0,
    )
    assert res_m.measurements[0].shape == (1, 0, 1)
    assert res_m.measurements[0].requires_grad
    with pytest.raises(deepwave.DeepwaveValueError, match="nt"):
        wavefields.measure(
            deepwave.scalar,
            [v_wf.detach()],
            10.0,
            0.001,
            {"source_amplitudes": torch.empty((1, 1, 0), dtype=torch.float64)},
            [wavefields.RunningDFT(frequencies=[10.0], on="wavefield_0")],
            source_locations=torch.tensor([[[5, 5]]]),
            pml_width=2,
            pml_freq=10.0,
        )


def test_step5_validation_hardening_regressions() -> None:
    """Regressions for estimate_memory, to_cells, AuxiliaryState, spec, survey."""
    # 1. estimate_memory invalid ndim, bool, non-finite float, q_n_mechanisms.
    with pytest.raises(deepwave.DeepwaveValueError, match=r"dimensions|ndim"):
        deepwave.estimate_memory("viscoelastic", (10,), nt=5, n_shots=1)
    with pytest.raises(deepwave.DeepwaveTypeError, match="nt"):
        deepwave.estimate_memory("scalar", (10, 10), nt=True, n_shots=1)
    with pytest.raises(deepwave.DeepwaveValueError, match="q_n_mechanisms"):
        deepwave.estimate_memory(
            "viscoacoustic", (10, 10), nt=5, n_shots=1, q_n_mechanisms=0
        )

    # 2. to_cells rejects bools, 0-D coords, and NaN spacing.
    with pytest.raises(deepwave.DeepwaveTypeError, match="bool"):
        deepwave.to_cells(torch.tensor([[True, False]]), 5.0)
    with pytest.raises(deepwave.DeepwaveValueError, match="at least one"):
        deepwave.to_cells(torch.tensor(5.0), 5.0)
    with pytest.raises(deepwave.DeepwaveValueError, match=r"positive|finite"):
        deepwave.to_cells(torch.tensor([[5.0, 5.0]]), float("nan"))

    # 3. AuxiliaryState rejects non-tensor values and bool/non-int indexing.
    with pytest.raises(deepwave.DeepwaveTypeError):
        deepwave.AuxiliaryState._from_flat({"a": "not_a_tensor"})  # type: ignore[dict-item]

    # 4. introspection: non-Born bg_receiver_locations_kwarg & q_n_mechanisms=None.
    with pytest.raises(deepwave.DeepwaveValueError, match="background"):
        deepwave.spec("scalar").bg_receiver_locations_kwarg("p")
    with pytest.raises(deepwave.DeepwaveTypeError, match="q_n_mechanisms"):
        deepwave.spec("viscoacoustic").output_names(2, q_n_mechanisms=None)  # type: ignore[arg-type]

    # 5. survey() rejects invalid devices and non-tensor models.
    v = torch.full((10, 10), 1500.0, dtype=torch.float64)
    with pytest.raises(deepwave.DeepwaveTypeError):
        deepwave.survey(
            deepwave.scalar,
            "not_a_tensor",  # type: ignore[arg-type]
            10.0,
            0.001,
            source_amplitudes=torch.ones((1, 1, 4), dtype=torch.float64),
            source_locations=torch.tensor([[[5, 5]]]),
        )
    with pytest.raises((deepwave.DeepwaveValueError, deepwave.DeepwaveTypeError)):
        deepwave.survey(
            deepwave.scalar,
            v,
            10.0,
            0.001,
            source_amplitudes=torch.ones((1, 1, 4), dtype=torch.float64),
            source_locations=torch.tensor([[[5, 5]]]),
            devices=[123],  # type: ignore[list-item]
        )

    # 6. checkpointing strict bools and invalid seg_lengths.
    with pytest.raises(deepwave.DeepwaveTypeError, match="checkpoint"):
        deepwave.checkpointing.run_segments(
            deepwave.scalar,
            [v],
            10.0,
            0.001,
            {"source_amplitudes": torch.ones((1, 1, 4), dtype=torch.float64)},
            n_segments=2,
            checkpoint=1,  # type: ignore[arg-type]
            source_locations=torch.tensor([[[5, 5]]]),
        )
    with pytest.raises(deepwave.DeepwaveValueError, match="seg_lengths"):
        deepwave.checkpointing.run_segments(
            deepwave.scalar,
            [v],
            10.0,
            0.001,
            {"source_amplitudes": torch.ones((1, 1, 4), dtype=torch.float64)},
            seg_lengths=[2, 0],
            source_locations=torch.tensor([[[5, 5]]]),
        )

    # 7. vpvsrho_to_lambmubuoyancy & lambmubuoyancy_to_vpvsrho broadcast support
    #    (needed by mixed-batched elastic models) and shape-mismatch rejection.
    vp_b = torch.full((2, 6, 6), 2400.0, dtype=torch.float64)
    vs_s = torch.full((6, 6), 1200.0, dtype=torch.float64)
    rho_s = torch.full((6, 6), 2000.0, dtype=torch.float64)
    la, mu, bu = deepwave.vpvsrho_to_lambmubuoyancy(vp_b, vs_s, rho_s)
    assert la.shape == (2, 6, 6)
    vp2, vs2, rho2 = deepwave.lambmubuoyancy_to_vpvsrho(la, mu, bu)
    assert vp2.shape == (2, 6, 6)
    torch.testing.assert_close(vp2, vp_b)
    torch.testing.assert_close(vs2, vs_s)
    torch.testing.assert_close(rho2, rho_s)
    with pytest.raises(deepwave.DeepwaveValueError, match="broadcast"):
        deepwave.vpvsrho_to_lambmubuoyancy(
            torch.full((6, 6), 2400.0),
            torch.full((6, 7), 1200.0),
            torch.full((6, 6), 2000.0),
        )


# ---------------------------------------------------------------------------
# Commit-2 regressions: PM functorch, GSLS broadcast, n_shots=0 slabs,
# revolve+compile, scale-invariance, and public API/OOM validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "device",
    ["cpu"]
    + (
        [pytest.param("cuda", marks=pytest.mark.gpu)]
        if torch.cuda.is_available()
        else []
    ),
)
def test_compiled_elastic_pm_functorch_grad_vjp_jacrev_parity(device: str) -> None:
    """Compiled elastic(surface_method='pm') matches eager under grad/vjp/jacrev.

    Regression: previously ``setup_context`` saw ``is_grad_enabled()==False``
    and unwrapped ``pm_c`` lost ``requires_grad``, silently zeroing ``lamb``
    gradients under ``torch.func.grad``/``vjp``/``jacrev``.
    """
    from helpers import assert_strict_parity

    dev = torch.device(device)
    ny, nx, nt = 12, 12, 8
    vp = torch.full((ny, nx), 2200.0, dtype=torch.float64, device=dev)
    vs = torch.full((ny, nx), 1200.0, dtype=torch.float64, device=dev)
    rho = torch.full((ny, nx), 2000.0, dtype=torch.float64, device=dev)
    vp[:3, :] = vs[:3, :] = rho[:3, :] = 0.0
    la0, mu0, bu0 = deepwave.vpvsrho_to_lambmubuoyancy(vp, vs, rho)
    torch.manual_seed(2026)
    src = torch.randn((1, 1, nt), dtype=torch.float64, device=dev)
    sl = torch.tensor([[[4, 6]]], device=dev)
    rl = torch.tensor([[[4, 7], [5, 5]]], device=dev)

    def _rec(
        la: torch.Tensor, mu: torch.Tensor, bu: torch.Tensor, bk: str
    ) -> torch.Tensor:
        return deepwave.elastic(
            la,
            mu,
            bu,
            10.0,
            0.0008,
            source_amplitudes_pressure_rate=src,
            source_locations_pressure_rate=sl,
            receiver_locations_p=rl,
            pml_width=[0, 2, 2, 2],
            pml_freq=10.0,
            surface_method="pm",
            backend=bk,
        ).receiver_amplitudes_p

    def _loss(
        la: torch.Tensor, mu: torch.Tensor, bu: torch.Tensor, bk: str
    ) -> torch.Tensor:
        return _rec(la, mu, bu, bk).pow(2).sum()

    # 1. torch.func.grad
    gc = torch.func.grad(lambda a, b, c: _loss(a, b, c, "compiled"), argnums=(0, 1, 2))(
        la0, mu0, bu0
    )
    ge = torch.func.grad(lambda a, b, c: _loss(a, b, c, "eager"), argnums=(0, 1, 2))(
        la0, mu0, bu0
    )
    for idx, (a, b) in enumerate(zip(gc, ge, strict=True)):
        assert_strict_parity(
            a,
            b,
            rtol=1e-11,
            require_nonzero=True,
            label=f"pm_func_grad/{device}[{idx}]",
        )

    # 2. torch.func.vjp
    pr_c, vjp_c = torch.func.vjp(
        lambda a, b, c: _rec(a, b, c, "compiled"), la0, mu0, bu0
    )
    pr_e, vjp_e = torch.func.vjp(lambda a, b, c: _rec(a, b, c, "eager"), la0, mu0, bu0)
    assert_strict_parity(pr_c, pr_e, rtol=1e-11, require_nonzero=True)
    cot = torch.randn_like(pr_e)
    for idx, (a, b) in enumerate(zip(vjp_c(cot), vjp_e(cot), strict=True)):
        assert_strict_parity(
            a, b, rtol=1e-11, require_nonzero=True, label=f"pm_vjp/{device}[{idx}]"
        )

    # 3. torch.func.jacrev (reduce receiver to 2 scalars so Jacobian is tiny)
    jc = torch.func.jacrev(
        lambda a: _rec(a, mu0, bu0, "compiled")[0, :, -1],
    )(la0)
    je = torch.func.jacrev(
        lambda a: _rec(a, mu0, bu0, "eager")[0, :, -1],
    )(la0)
    assert_strict_parity(
        jc, je, rtol=1e-11, require_nonzero=True, label=f"pm_jacrev/{device}"
    )


def test_viscoacoustic_multimech_mixed_batch_and_zero_shots_and_storage_none() -> None:
    """Regressions for mixed-batched multi-mech Q, n_shots=0 slabs, storage='none'."""
    from helpers import assert_strict_parity

    # 1. viscoacoustic(q_n_mechanisms > 1) with batched v/rho and unbatched q.
    torch.manual_seed(3030)
    shape = (12, 12)
    n_shots, nt = 2, 8
    v0 = 1500.0 + 150.0 * torch.rand((n_shots, *shape), dtype=torch.float64)
    r0 = 2000.0 + 150.0 * torch.rand((n_shots, *shape), dtype=torch.float64)
    q0 = 25.0 + 15.0 * torch.rand(shape, dtype=torch.float64)
    src = torch.randn((n_shots, 1, nt), dtype=torch.float64)
    sl = torch.tensor([[[6, 6]], [[5, 7]]])
    rl = torch.tensor([[[6, 8]], [[6, 5]]])
    res: dict[str, tuple[torch.Tensor, tuple[torch.Tensor, ...]]] = {}
    for bk in ("compiled", "eager"):
        v = v0.clone().requires_grad_(True)
        r = r0.clone().requires_grad_(True)
        q = q0.clone().requires_grad_(True)
        out = deepwave.viscoacoustic(
            v,
            r,
            q,
            10.0,
            0.0005,
            q_n_mechanisms=3,
            q_band=(5.0, 30.0),
            source_amplitudes_pressure_rate=src,
            source_locations_pressure_rate=sl,
            receiver_locations_p=rl,
            pml_width=2,
            pml_freq=10.0,
            max_vel=2500.0,
            backend=bk,
        )
        assert out.info.model_batched == (True, True, True, True, True)
        gs = torch.autograd.grad(out.receiver_amplitudes_p.pow(2).sum(), (v, r, q))
        res[bk] = (out.receiver_amplitudes_p.detach(), tuple(g.detach() for g in gs))
    # Unbatched v, rho, q with q_n_mechanisms=3 must report all-False model_batched.
    out_unbatched = deepwave.viscoacoustic(
        v0[0],
        r0[0],
        q0,
        10.0,
        0.0005,
        q_n_mechanisms=3,
        q_band=(5.0, 30.0),
        source_amplitudes_pressure_rate=src,
        source_locations_pressure_rate=sl,
        receiver_locations_p=rl,
        pml_width=2,
        pml_freq=10.0,
        max_vel=2500.0,
    )
    assert out_unbatched.info.model_batched == (False, False, False, False, False)
    assert_strict_parity(
        res["compiled"][0], res["eager"][0], rtol=1e-11, require_nonzero=True
    )
    for idx, (gc, ge) in enumerate(
        zip(res["compiled"][1], res["eager"][1], strict=True)
    ):
        assert_strict_parity(
            gc, ge, rtol=1e-11, require_nonzero=True, label=f"va_mix_q/g[{idx}]"
        )

    # 2. n_shots == 0 compact-PML continuation and checkpoint_segments=2 backward.
    v_s = torch.full((24, 24), 1500.0, dtype=torch.float64, requires_grad=True)
    sa_0 = torch.empty((0, 1, 6), dtype=torch.float64, requires_grad=True)
    sl_0 = torch.empty((0, 1, 2), dtype=torch.long)
    rl_0 = torch.empty((0, 1, 2), dtype=torch.long)
    out_a = deepwave.scalar(
        v_s,
        5.0,
        0.001,
        source_amplitudes=sa_0[:, :, :3],
        source_locations=sl_0,
        receiver_locations=rl_0,
        pml_width=2,
        pml_freq=10.0,
        accuracy=4,
    )
    out_b = deepwave.scalar(
        v_s,
        5.0,
        0.001,
        source_amplitudes=sa_0[:, :, 3:],
        source_locations=sl_0,
        receiver_locations=rl_0,
        initial_state=out_a,
        pml_width=2,
        pml_freq=10.0,
        accuracy=4,
    )
    assert out_b.receiver_amplitudes.shape == (0, 1, 3)
    out_ck = deepwave.scalar(
        v_s,
        5.0,
        0.001,
        source_amplitudes=sa_0,
        source_locations=sl_0,
        receiver_locations=rl_0,
        pml_width=2,
        pml_freq=10.0,
        accuracy=4,
        checkpoint_segments=2,
    )
    out_ck.receiver_amplitudes.sum().backward()
    assert v_s.grad is not None
    assert torch.equal(v_s.grad, torch.zeros_like(v_s))

    # 3. storage_mode="none" blames ONLY the user model with requires_grad=True.
    v_f = torch.full((12, 12), 1500.0, dtype=torch.float64)
    rho_g = torch.full((12, 12), 2000.0, dtype=torch.float64, requires_grad=True)
    src1 = torch.ones((1, 1, 4), dtype=torch.float64)
    sl1 = torch.tensor([[[6, 6]]])
    with pytest.raises(deepwave.DeepwaveRuntimeError) as exc_ac:
        deepwave.acoustic(
            v_f,
            rho_g,
            10.0,
            0.0005,
            source_amplitudes_volume_rate=src1,
            source_locations_volume_rate=sl1,
            pml_width=2,
            pml_freq=10.0,
            storage_mode="none",
        )
    msg_ac = str(exc_ac.value)
    assert "rho" in msg_ac
    assert "'v'" not in msg_ac

    q_f = torch.full((12, 12), 30.0, dtype=torch.float64)
    with pytest.raises(deepwave.DeepwaveRuntimeError) as exc_va:
        deepwave.viscoacoustic(
            v_f,
            rho_g,
            q_f,
            10.0,
            0.0005,
            q_freq=10.0,
            source_amplitudes_pressure_rate=src1,
            source_locations_pressure_rate=sl1,
            pml_width=2,
            pml_freq=10.0,
            storage_mode="none",
        )
    assert "rho" in str(exc_va.value)
    assert "'v'" not in str(exc_va.value)


def test_revolve_time_loop_under_torch_compile_fullgraph() -> None:
    """``ops.revolve_time_loop`` runs under ``torch.compile(fullgraph=True)``."""
    from helpers import assert_strict_parity

    def _step(
        t: int, state: tuple[torch.Tensor, ...], p: torch.Tensor
    ) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
        nxt = state[0] * p + 0.05 * (t + 1)
        return (nxt,), nxt

    def _run(x: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        fin, outs = ops.revolve_time_loop(_step, (x,), p, nt=6, n_checkpoints=2)
        return fin[0].pow(2).sum() + sum(o.sum() for o in outs)

    x0 = torch.tensor([1.2, -0.7], dtype=torch.float64)
    p0 = torch.tensor([0.85], dtype=torch.float64)
    compiled_fn = torch.compile(_run, fullgraph=True, backend="aot_eager")

    xc, pc = x0.clone().requires_grad_(True), p0.clone().requires_grad_(True)
    xe, pe = x0.clone().requires_grad_(True), p0.clone().requires_grad_(True)
    yc = compiled_fn(xc, pc)
    ye = _run(xe, pe)
    assert_strict_parity(yc, ye, rtol=1e-12, require_nonzero=True)
    gxc, gpc = torch.autograd.grad(yc, (xc, pc))
    gxe, gpe = torch.autograd.grad(ye, (xe, pe))
    assert_strict_parity(gxc, gxe, rtol=1e-12, require_nonzero=True)
    assert_strict_parity(gpc, gpe, rtol=1e-12, require_nonzero=True)


def test_physics_scale_invariance_and_extreme_value_regressions() -> None:
    """Scale-invariance regressions for CFL, PM, transducers, misfits, Q, and VTI."""
    import math

    from deepwave._physics.elastic_ops import pm_normal_stiffness, pm_surface_masks
    from deepwave._physics.stencils import (
        elastic_stability_speed,
        pressure_stability_speed,
    )

    # 1. pressure_stability_speed: scale invariance at tiny rho & huge v*rho.
    rho_unit = torch.full((4, 4), 1.0, dtype=torch.float32)
    rho_unit[:, 2:] = 1000.0  # air-water contrast triggers operator-norm CFL boost
    c_unit = pressure_stability_speed(
        torch.full((4, 4), 1500.0, dtype=torch.float32),
        rho_unit,
        4,
        [10.0, 10.0],
    )
    c_tiny = pressure_stability_speed(
        torch.full((4, 4), 1500.0, dtype=torch.float32),
        rho_unit * 1e-25,
        4,
        [10.0, 10.0],
    )
    assert math.isfinite(c_tiny)
    assert c_tiny > 1500.0
    assert abs(c_tiny - c_unit) / c_unit < 1e-5
    c_huge = pressure_stability_speed(
        torch.full((4, 4), 1e15, dtype=torch.float32),
        rho_unit * 1e15,
        4,
        [10.0, 10.0],
    )
    assert math.isfinite(c_huge)
    assert abs(c_huge / 1e15 - c_unit / 1500.0) < 1e-4
    c_el_huge = elastic_stability_speed(
        torch.full((4, 4), 1e30, dtype=torch.float32),
        torch.full((4, 4), 1e-20, dtype=torch.float32),
        4,
        1e5,
    )
    assert math.isfinite(c_el_huge)
    assert c_el_huge >= 1e5

    # 2. pm_normal_stiffness: exact finite outputs & gradients at 1e25 and 1e-25.
    for scale in (1e25, 1e-25):
        la = torch.full((4, 4), 2.0 * scale, dtype=torch.float32)
        mu = torch.full((4, 4), 1.0 * scale, dtype=torch.float32)
        la[0, :] = 0.0
        mu[0, :] = 0.0
        la.requires_grad_(True)
        mu.requires_grad_(True)
        masks = pm_surface_masks(mu, 2)
        c_mat = pm_normal_stiffness(la, mu, masks)
        flat_c = [t for row in c_mat for t in row]
        for t in flat_c:
            assert torch.isfinite(t).all()
        loss = sum(t.sum() for t in flat_c)
        gla, gmu = torch.autograd.grad(loss, (la, mu))
        assert torch.isfinite(gla).all()
        assert torch.isfinite(gmu).all()
        assert gla[1, 1].abs().item() > 0.0
        assert gmu[1, 1].abs().item() > 0.0

    # 3. transducers: extreme scales & spacing underflow guard.
    for scale in (1e25, 1e-25):
        pts = torch.tensor([[0.0, 0.0], [scale, 0.0]], dtype=torch.float64)
        delays = deepwave.transducers.delays_to_focus(pts, (0.0, scale), c=scale)
        assert torch.isfinite(delays).all()
    w_tiny_dt = torch.randn(32, dtype=torch.float64)
    shifted = deepwave.transducers.apply_delays(
        w_tiny_dt, torch.tensor([0.0, 1e-40], dtype=torch.float64), dt=1e-40
    )
    assert torch.isfinite(shifted).all()
    with pytest.raises(deepwave.DeepwaveValueError, match=r"points|spacing"):
        deepwave.transducers.line_element(
            centre=(0.0, 0.0), direction=(1.0, 0.0), length=10.0, spacing=1e-300
        )

    # 4. misfits.normalised_cross_correlation: 100k float16 samples stay finite.
    a16 = torch.ones((1, 1, 100_000), dtype=torch.float16)
    b16 = torch.ones((1, 1, 100_000), dtype=torch.float16)
    ncc16 = deepwave.misfits.normalised_cross_correlation(a16, b16)
    assert torch.isfinite(ncc16).all()
    assert abs(float(ncc16.item())) < 1e-3

    # 5. attenuation: subnormal Q=1e-40 f32 backward, Q=+inf, and shape mismatch.
    vp32 = torch.tensor([2400.0, 2400.0], dtype=torch.float32)
    vs32 = torch.tensor([1200.0, 1200.0], dtype=torch.float32)
    qp_sub = torch.tensor(
        [1e-40, float("inf")], dtype=torch.float32, requires_grad=True
    )
    qs_sub = torch.tensor(
        [1e-40, float("inf")], dtype=torch.float32, requires_grad=True
    )
    qk_out, qs_out = deepwave.attenuation.qpqs_to_qkqs(vp32, vs32, qp_sub, qs_sub)
    assert torch.isfinite(qk_out[0])
    assert torch.isinf(qk_out[1])
    gqp, gqs = torch.autograd.grad(qk_out[0] + qs_out[0], (qp_sub, qs_sub))
    assert torch.isfinite(gqp).all()
    assert torch.isfinite(gqs).all()
    with pytest.raises(deepwave.DeepwaveValueError):
        deepwave.attenuation.qpqs_to_qkqs(
            torch.ones(3), torch.ones(4), torch.full((3,), 20.0), torch.full((3,), 20.0)
        )

    # 6. anisotropy: thomsen_to_cij overflow, active c33==0, source_taper NaN.
    with pytest.raises(deepwave.DeepwaveValueError, match="finite"):
        deepwave.anisotropy.thomsen_to_cij(
            torch.tensor([1e25], dtype=torch.float32),
            torch.tensor([1e24], dtype=torch.float32),
            torch.tensor([1e20], dtype=torch.float32),
            torch.tensor([0.1], dtype=torch.float32),
            torch.tensor([0.05], dtype=torch.float32),
        )
    with pytest.raises(deepwave.DeepwaveValueError, match="c33"):
        deepwave.anisotropy.cij_to_thomsen(
            torch.tensor([1e9]),
            torch.tensor([0.0]),
            torch.tensor([0.0]),
            torch.tensor([1e8]),
            torch.tensor([1e8]),
            torch.tensor([1e-3]),
        )
    c10 = torch.full((10, 10), 4.0e9)
    with pytest.raises(deepwave.DeepwaveValueError):
        deepwave.anisotropy.elliptical_source_taper(
            c10, c10 * 0.8, c10, torch.tensor([[[float("nan"), 5.0]]]), radius=2.0
        )


def test_public_api_oom_and_nonphysical_validation_regressions() -> None:
    """Regressions for step_ratio OOM, np.bool_, 10**400, Hicks, ops, acoustic_vti."""
    import numpy as np

    # 1. step_ratio > 100_000 rejected BEFORE upsampling (no TB OOM on huge dt).
    v = torch.full((10, 10), 1500.0, dtype=torch.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with pytest.raises(deepwave.DeepwaveValueError, match=r"step_ratio|100"):
            deepwave.scalar(
                v,
                1.0,
                1e6,
                source_amplitudes=torch.ones((1, 1, 4)),
                source_locations=torch.tensor([[[5, 5]]]),
                pml_width=2,
                pml_freq=10.0,
            )

    # 2. acoustic_vti duplicate pressure-rate sources & bad receiver_locations_p ndim.
    c33 = torch.full((10, 10), 4.0e9, dtype=torch.float32)
    b = torch.full((10, 10), 5.0e-4, dtype=torch.float32)
    with pytest.raises(deepwave.DeepwaveRuntimeError, match="unique"):
        deepwave.acoustic_vti(
            c33,
            c33 * 0.8,
            c33,
            b,
            10.0,
            0.001,
            source_amplitudes_pressure_rate=torch.ones((1, 2, 4)),
            source_locations_pressure_rate=torch.tensor([[[5, 5], [5, 5]]]),
            pml_width=2,
            pml_freq=10.0,
        )
    with pytest.raises((deepwave.DeepwaveValueError, deepwave.DeepwaveRuntimeError)):
        deepwave.acoustic_vti(
            c33,
            c33 * 0.8,
            c33,
            b,
            10.0,
            0.001,
            source_amplitudes_pressure_rate=torch.ones((1, 1, 4)),
            source_locations_pressure_rate=torch.tensor([[[5, 5]]]),
            receiver_locations_p=torch.tensor([[5, 5]]),  # 2-D instead of 3-D
            pml_width=2,
            pml_freq=10.0,
        )

    # 3. np.bool_ rejected everywhere Python bools are rejected.
    with pytest.raises((deepwave.DeepwaveTypeError, deepwave.DeepwaveValueError)):
        deepwave.scalar(
            v,
            10.0,
            0.001,
            nt=2,
            wavefield_0=torch.zeros((1, 14, 14)),
            origin=[0, 0],
            pml_width=2,
            pml_freq=10.0,
            accuracy=np.bool_(True),  # type: ignore[arg-type]
        )

    # 4. Huge integer 10**400 raises clean DeepwaveValueError (not raw OverflowError).
    with pytest.raises(deepwave.DeepwaveValueError):
        deepwave.discretisation.suggest_discretisation(
            min_vel=10**400, max_vel=2000.0, max_freq=25.0, ndim=2
        )
    with pytest.raises((deepwave.DeepwaveValueError, deepwave.DeepwaveTypeError)):
        deepwave.discretisation.cfl_condition(10**400, 10.0, 0.001, 1500.0)
    with pytest.raises(deepwave.DeepwaveValueError):
        deepwave.discretisation.critical_courant_number(2.0)  # type: ignore[arg-type]

    # 5. Hicks: huge coords (>=2**52), int amplitudes, bad shot_idxs, str shape.
    with pytest.raises(deepwave.DeepwaveValueError):
        deepwave.Hicks(torch.tensor([[[1e20, 5.0]]], dtype=torch.float64))
    with pytest.raises((deepwave.DeepwaveTypeError, deepwave.DeepwaveRuntimeError)):
        deepwave.Hicks(
            torch.tensor([[[5.5, 5.5]]], dtype=torch.float64),
            model_shape="12",  # type: ignore[arg-type]
        )
    h = deepwave.Hicks(torch.tensor([[[5.5, 5.5]]], dtype=torch.float64))
    with pytest.raises(deepwave.DeepwaveTypeError):
        h.source(torch.ones((1, 1, 4), dtype=torch.int64))
    with pytest.raises((deepwave.DeepwaveValueError, deepwave.DeepwaveTypeError)):
        h.source(
            torch.ones((1, 1, 4), dtype=torch.float64), shot_idxs=torch.tensor([5])
        )

    # 6. setup_pml(n_power=nan), empty upsample float dtype, ops, das, ckpt.
    with pytest.raises(deepwave.DeepwaveValueError):
        deepwave._engine.discretise.setup_pml(
            [2, 2],
            [0.0, 8.0],
            10.0,
            0.001,
            10,
            1500.0,
            torch.float64,
            torch.device("cpu"),
            25.0,
            n_power=float("nan"),  # type: ignore[arg-type]
        )
    up_empty = deepwave.discretisation.upsample(
        torch.empty((1, 0), dtype=torch.int32), 2
    )
    assert up_empty.is_floating_point()
    with pytest.raises((deepwave.DeepwaveTypeError, deepwave.DeepwaveValueError)):
        ops.laplacian_cpml("not_a_tensor", (5.0, 5.0))  # type: ignore[arg-type]
    with pytest.raises(deepwave.DeepwaveValueError):
        ops.cpml_profiles(
            (10, 10), (5.0, 5.0), 0.001, 1500.0, mpml_fraction=float("nan")
        )
    with pytest.raises(deepwave.DeepwaveValueError):
        deepwave.das.gauge_average(
            torch.ones((1, 4, 8)), gauge_length=float("inf"), channel_spacing=1.0
        )
    with pytest.raises(deepwave.DeepwaveValueError):
        deepwave.checkpointing.run_segments(
            deepwave.scalar,
            [v],
            10.0,
            0.001,
            {"source_amplitudes": torch.ones((1, 1, 4))},
            seg_lengths=[],
            source_locations=torch.tensor([[[5, 5]]]),
        )
