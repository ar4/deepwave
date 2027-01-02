"""Tests for Storage(dtype=torch.bfloat16) snapshot precision."""

from __future__ import annotations

import warnings

import pytest
import torch
from helpers import assert_strict_parity, build_propagator_problem

import deepwave
from deepwave import Storage, estimate_memory, survey
from deepwave._exceptions import DeepwaveRuntimeError, DeepwaveValueError
from deepwave.checkpointing import run_segments

_DEVICES = [torch.device("cpu")] + (
    [pytest.param(torch.device("cuda"), marks=pytest.mark.gpu)]
    if torch.cuda.is_available()
    else []
)

_ALL_PROPAGATORS = (
    "scalar",
    "scalar_born",
    "acoustic",
    "acoustic_born",
    "acoustic_vti",
    "viscoacoustic",
    "elastic",
    "elastic_born",
    "elastic_vti",
    "viscoelastic",
)


def _make_case(
    name: str,
    ndim: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    shape: tuple[int, ...] | None = None,
    nt: int = 12,
    n_shots: int = 2,
    n_mechanisms: int = 1,
):
    """Build deterministic small random inputs for a propagator."""
    if shape is None:
        shape = (24,) if ndim == 1 else ((19, 23) if ndim == 2 else (13, 15, 17))
    # Elastic/VTI/viscoelastic stiffness moduli are O(1e9 Pa); scale force
    # density by 1e5 so float32 gradients stay well above the FTZ underflow floor
    # (~1.2e-38) and every model gradient is verified non-vacuously.
    amp_scale = (
        1e5
        if name
        in ("acoustic_vti", "elastic", "elastic_born", "elastic_vti", "viscoelastic")
        else 1.0
    )
    pos, kw_models, kw = build_propagator_problem(
        name,
        ndim,
        device,
        shape=shape,
        nt=nt,
        n_shots=n_shots,
        n_rec=2,
        accuracy=4,
        dtype=dtype,
        pml_width=4,
        pml_freq=10.0,
        max_vel=3500.0,
        q_n_mechanisms=n_mechanisms,
        q_band=(5.0, 40.0),
        channel_mode="axis",
        amp_scale=amp_scale,
        requires_grad=True,
        seed=12345,
    )
    rec_fields = tuple(
        k.replace("locations", "amplitudes") for k in kw if "receiver_locations" in k
    )
    return getattr(deepwave, name), pos, 5.0, 0.0005, {**kw, **kw_models}, rec_fields


def _run_grads(fn, models, dx, dt, kw, rec_fields, storage: Storage):
    """Clone leaf tensors, run forward+backward, return (recs, grads)."""
    c_models = [m.detach().clone().requires_grad_(True) for m in models]
    c_kw = dict(kw)
    leaf_extras: list[torch.Tensor] = []
    for k, v in list(c_kw.items()):
        if isinstance(v, torch.Tensor) and v.requires_grad:
            vc = v.detach().clone().requires_grad_(True)
            c_kw[k] = vc
            leaf_extras.append(vc)
    out = fn(*c_models, dx, dt, storage=storage, **c_kw)
    recs = [getattr(out, f) for f in rec_fields]
    loss = sum((r**2).sum() for r in recs)
    loss.backward()
    grads = [m.grad for m in c_models] + [t.grad for t in leaf_extras]
    assert all(g is not None for g in grads)
    return [r.detach() for r in recs], [g.detach() for g in grads if g is not None]


def test_storage_bf16_validation_and_repr() -> None:
    """Storage(dtype=torch.bfloat16) validates options and preserves repr."""
    s_default = Storage()
    assert s_default.dtype is None
    assert "dtype=" not in repr(s_default)

    s_bf16 = Storage(dtype=torch.bfloat16)
    assert s_bf16.dtype == torch.bfloat16
    assert "dtype=torch.bfloat16" in repr(s_bf16)

    with pytest.raises(DeepwaveValueError, match="bfloat16"):
        Storage(dtype=torch.float16)
    with pytest.raises(DeepwaveValueError, match="bfloat16"):
        Storage(dtype=torch.int8)
    with pytest.raises(DeepwaveValueError, match="lossy_compression"):
        Storage(lossy_compression=True, dtype=torch.bfloat16)

    deepwave._engine._warned_once_causes.discard("storage_dtype_ignored")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        Storage(mode="none", dtype=torch.bfloat16)
    assert len(caught) == 1
    assert "mode='none'" in str(caught[0].message)


def test_storage_bf16_rejected_on_eager() -> None:
    """Eager backend rejects Storage(dtype=torch.bfloat16) cleanly."""
    fn, models, dx, dt, kw, _ = _make_case("scalar", 2, torch.device("cpu"))
    with pytest.raises(DeepwaveRuntimeError, match="compiled backend"):
        fn(
            *models,
            dx,
            dt,
            backend="eager",
            storage=Storage(dtype=torch.bfloat16),
            **kw,
        )


def test_estimate_memory_bf16_halves_storage() -> None:
    """estimate_memory accounts for 2-byte bfloat16 snapshots."""
    est_f32 = estimate_memory(
        "viscoelastic",
        (32, 32, 32),
        nt=50,
        n_shots=2,
        dtype=torch.float32,
        pml_width=8,
        q_n_mechanisms=3,
        storage=Storage(mode="device"),
    )
    est_bf16 = estimate_memory(
        "viscoelastic",
        (32, 32, 32),
        nt=50,
        n_shots=2,
        dtype=torch.float32,
        pml_width=8,
        q_n_mechanisms=3,
        storage=Storage(mode="device", dtype=torch.bfloat16),
    )
    assert est_bf16["backward_storage_bytes"] < est_f32["backward_storage_bytes"] * 0.55
    assert est_bf16["backward_storage_bytes"] > est_f32["backward_storage_bytes"] * 0.45


@pytest.mark.parametrize("device", _DEVICES, ids=lambda d: d.type)
@pytest.mark.parametrize("name", _ALL_PROPAGATORS)
def test_all_propagators_2d_bf16_accuracy(name: str, device: torch.device) -> None:
    """All 10 propagators in 2-D match exact f32 gradients within bf16 rounding."""
    fn, models, dx, dt, kw, rec_fields = _make_case(name, 2, device)
    recs_ref, grads_ref = _run_grads(
        fn, models, dx, dt, kw, rec_fields, Storage(mode="device")
    )
    recs_bf16, grads_bf16 = _run_grads(
        fn, models, dx, dt, kw, rec_fields, Storage(mode="device", dtype=torch.bfloat16)
    )
    for r_ref, r_bf in zip(recs_ref, recs_bf16, strict=True):
        assert torch.equal(r_ref, r_bf)
    for g_ref, g_bf in zip(grads_ref, grads_bf16, strict=True):
        denom = g_ref.norm().item()
        assert denom > 0.0, f"2D {name} ({device}): vacuous zero gradient"
        rel = (g_bf - g_ref).norm().item() / denom
        assert rel < 5e-3, f"{name} ({device}): rel grad error {rel:.3e}"


@pytest.mark.parametrize("device", _DEVICES, ids=lambda d: d.type)
@pytest.mark.parametrize("name", _ALL_PROPAGATORS)
def test_3d_bf16_and_carrier_stacking(name: str, device: torch.device) -> None:
    """All 10 3-D propagators match exact f32 gradients within bf16 rounding."""
    n_mech = 3 if name == "viscoelastic" else 1
    fn, models, dx, dt, kw, rec_fields = _make_case(
        name, 3, device, shape=(13, 15, 17), nt=10, n_shots=2, n_mechanisms=n_mech
    )
    recs_ref, grads_ref = _run_grads(
        fn, models, dx, dt, kw, rec_fields, Storage(mode="device")
    )
    recs_bf16, grads_bf16 = _run_grads(
        fn, models, dx, dt, kw, rec_fields, Storage(mode="device", dtype=torch.bfloat16)
    )
    for r_ref, r_bf in zip(recs_ref, recs_bf16, strict=True):
        assert torch.equal(r_ref, r_bf)
    for g_ref, g_bf in zip(grads_ref, grads_bf16, strict=True):
        denom = g_ref.norm().item()
        assert denom > 0.0, f"3D {name} ({device}): vacuous zero gradient"
        rel = (g_bf - g_ref).norm().item() / denom
        assert rel < 5e-3, f"3D {name} ({device}): rel grad error {rel:.3e}"


@pytest.mark.parametrize("device", _DEVICES, ids=lambda d: d.type)
@pytest.mark.parametrize(
    "name",
    [p for p in _ALL_PROPAGATORS if 1 in deepwave.spec(p).ndims],
)
def test_1d_bf16_all_1d_propagators(name: str, device: torch.device) -> None:
    """All 7 1-D-capable propagators match exact f32 gradients within bf16 rounding."""
    fn, models, dx, dt, kw, rec_fields = _make_case(
        name, 1, device, shape=(24,), nt=14, n_shots=2
    )
    recs_ref, grads_ref = _run_grads(
        fn, models, dx, dt, kw, rec_fields, Storage(mode="device")
    )
    recs_bf16, grads_bf16 = _run_grads(
        fn, models, dx, dt, kw, rec_fields, Storage(mode="device", dtype=torch.bfloat16)
    )
    for r_ref, r_bf in zip(recs_ref, recs_bf16, strict=True):
        assert torch.equal(r_ref, r_bf)
    for g_ref, g_bf in zip(grads_ref, grads_bf16, strict=True):
        denom = g_ref.norm().item()
        assert denom > 0.0, f"1D {name} ({device}): vacuous zero gradient"
        rel = (g_bf - g_ref).norm().item() / denom
        assert rel < 5e-3, f"1D {name} ({device}): rel grad error {rel:.3e}"


@pytest.mark.parametrize("device", _DEVICES, ids=lambda d: d.type)
def test_bf16_with_step_ratio_negdt_and_pm(device: torch.device) -> None:
    """bfloat16 storage stays accurate under step_ratio > 1, dt < 0, and elastic PM."""
    # 1. step_ratio > 1 (dt=0.004 at dx=5 forces CFL sub-stepping)
    fn, models, dx, _dt, kw, rec_fields = _make_case("acoustic", 2, device, nt=12)
    recs_ref, grads_ref = _run_grads(
        fn, models, dx, 0.004, kw, rec_fields, Storage(mode="device")
    )
    recs_bf, grads_bf = _run_grads(
        fn,
        models,
        dx,
        0.004,
        kw,
        rec_fields,
        Storage(mode="device", dtype=torch.bfloat16),
    )
    for r_ref, r_bf in zip(recs_ref, recs_bf, strict=True):
        assert torch.equal(r_ref, r_bf)
    for g_ref, g_bf in zip(grads_ref, grads_bf, strict=True):
        denom = g_ref.norm().item()
        assert denom > 0.0
        assert (g_bf - g_ref).norm().item() / denom < 5e-3

    # 2. Negative dt (time reversal)
    fn_e, models_e, dx_e, dt_e, kw_e, rec_e = _make_case("elastic", 2, device, nt=12)
    recs_ref, grads_ref = _run_grads(
        fn_e, models_e, dx_e, -dt_e, kw_e, rec_e, Storage(mode="device")
    )
    recs_bf, grads_bf = _run_grads(
        fn_e,
        models_e,
        dx_e,
        -dt_e,
        kw_e,
        rec_e,
        Storage(mode="device", dtype=torch.bfloat16),
    )
    for r_ref, r_bf in zip(recs_ref, recs_bf, strict=True):
        assert torch.equal(r_ref, r_bf)
    for g_ref, g_bf in zip(grads_ref, grads_bf, strict=True):
        denom = g_ref.norm().item()
        assert denom > 0.0
        assert (g_bf - g_ref).norm().item() / denom < 5e-3

    # 3. surface_method="pm" (parameter-modified free surface with top vacuum)
    models_pm = [m.detach().clone() for m in models_e]
    for m in models_pm:
        m[:3, :] = 0.0
        m.requires_grad_(True)
    kw_pm = {**kw_e, "pml_width": [0, 4, 4, 4], "surface_method": "pm"}
    recs_ref, grads_ref = _run_grads(
        fn_e, models_pm, dx_e, dt_e, kw_pm, rec_e, Storage(mode="device")
    )
    recs_bf, grads_bf = _run_grads(
        fn_e,
        models_pm,
        dx_e,
        dt_e,
        kw_pm,
        rec_e,
        Storage(mode="device", dtype=torch.bfloat16),
    )
    for r_ref, r_bf in zip(recs_ref, recs_bf, strict=True):
        assert torch.equal(r_ref, r_bf)
    for g_ref, g_bf in zip(grads_ref, grads_bf, strict=True):
        denom = g_ref.norm().item()
        assert denom > 0.0
        assert (g_bf - g_ref).norm().item() / denom < 5e-3


@pytest.mark.parametrize("device", _DEVICES, ids=lambda d: d.type)
@pytest.mark.parametrize("name", ["scalar", "acoustic", "viscoelastic"])
def test_bf16_cpu_and_disk_modes_bit_identical(
    name: str, device: torch.device, tmp_path
) -> None:
    """mode='cpu' (async DMA) and mode='disk' match mode='device' identically."""
    fn, models, dx, dt, kw, rec_fields = _make_case(name, 2, device, nt=10)
    _, g_dev = _run_grads(
        fn, models, dx, dt, kw, rec_fields, Storage(mode="device", dtype=torch.bfloat16)
    )
    _, g_cpu = _run_grads(
        fn, models, dx, dt, kw, rec_fields, Storage(mode="cpu", dtype=torch.bfloat16)
    )
    _, g_disk = _run_grads(
        fn,
        models,
        dx,
        dt,
        kw,
        rec_fields,
        Storage(mode="disk", path=str(tmp_path), dtype=torch.bfloat16),
    )
    for gd, gc, gk in zip(g_dev, g_cpu, g_disk, strict=True):
        assert torch.equal(gd, gc)
        assert torch.equal(gd, gk)


def _bf16_offset_acoustic_and_elastic_grads(
    dev: str, st: Storage
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run nonzero-offset 2-D acoustic and 3-D elastic carrier regression cases."""
    ny, nx = 24, 28
    yy, xx = torch.meshgrid(
        torch.linspace(0.0, 1.0, ny, dtype=torch.float64),
        torch.linspace(0.0, 1.0, nx, dtype=torch.float64),
        indexing="ij",
    )
    p0 = (10.0 + 0.05 * torch.exp(-((yy - 0.5) ** 2 + (xx - 0.5) ** 2) / 0.02))[None]
    v = torch.full((ny, nx), 1500.0, dtype=torch.float64)
    rho = torch.full((ny, nx), 2000.0, dtype=torch.float64)
    rloc = torch.tensor([[[ny // 2, nx // 2 + 3]]])

    vt = v.to(dev).requires_grad_(True)
    rt = rho.to(dev).requires_grad_(True)
    p0_pad = torch.nn.functional.pad(p0, (4, 4, 4, 4), mode="replicate").to(dev)
    out_ac = deepwave.acoustic(
        vt,
        rt,
        10.0,
        0.002,
        nt=8,
        receiver_locations_p=rloc.to(dev),
        pressure_0=p0_pad,
        origin=[0, 0],
        pml_width=4,
        pml_freq=15.0,
        storage=st,
        backend="compiled",
    )
    loss_ac = (out_ac.receiver_amplitudes_p**2).sum() + (out_ac.pressure_0**2).sum()
    _, gr_ac = torch.autograd.grad(loss_ac, (vt, rt))

    n3 = 14
    zz, yy3, xx3 = torch.meshgrid(
        torch.linspace(0.0, 1.0, n3, dtype=torch.float64),
        torch.linspace(0.0, 1.0, n3, dtype=torch.float64),
        torch.linspace(0.0, 1.0, n3, dtype=torch.float64),
        indexing="ij",
    )
    vy0 = (
        10.0
        + 0.05
        * torch.exp(-((zz - 0.5) ** 2 + (yy3 - 0.5) ** 2 + (xx3 - 0.5) ** 2) / 0.04)
    )[None]
    lamb = torch.full((n3, n3, n3), 4.0e9, dtype=torch.float64)
    mu = torch.full((n3, n3, n3), 2.0e9, dtype=torch.float64)
    buoy = torch.full((n3, n3, n3), 1.0 / 2000.0, dtype=torch.float64)
    rloc3 = torch.tensor([[[n3 // 2, n3 // 2, n3 // 2 + 2]]])

    lt = lamb.to(dev).requires_grad_(True)
    mt = mu.to(dev).requires_grad_(True)
    bt = buoy.to(dev)
    vy0_pad = torch.nn.functional.pad(vy0, (2, 2, 2, 2, 2, 2), mode="replicate").to(dev)
    out_el = deepwave.elastic(
        lt,
        mt,
        bt,
        10.0,
        0.001,
        nt=5,
        receiver_locations_p=rloc3.to(dev),
        vy_0=vy0_pad,
        origin=[0, 0, 0],
        pml_width=2,
        pml_freq=10.0,
        accuracy=2,
        storage=st,
        backend="compiled",
    )
    loss_el = (out_el.receiver_amplitudes_p**2).sum() + (out_el.sigmayy_0**2).sum()
    gl_el, gm_el = torch.autograd.grad(loss_el, (lt, mt))
    return gr_ac.cpu(), gl_el.cpu(), gm_el.cpu()


def test_bf16_disables_carriers_no_offset_amplification_and_cpu_cuda_parity() -> None:
    """BF16 disables carriers: no >100% derivative noise on CPU."""
    gr_ref, gl_ref, gm_ref = _bf16_offset_acoustic_and_elastic_grads(
        "cpu", Storage(mode="device")
    )
    gr_bf, gl_bf, gm_bf = _bf16_offset_acoustic_and_elastic_grads(
        "cpu", Storage(mode="device", dtype=torch.bfloat16)
    )
    for label, actual, ref in (
        ("2D-ac-rho", gr_bf, gr_ref),
        ("3D-el-lamb", gl_bf, gl_ref),
        ("3D-el-mu", gm_bf, gm_ref),
    ):
        assert_strict_parity(actual, ref, rtol=2e-2, require_nonzero=True, label=label)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_bf16_disables_carriers_cuda_parity() -> None:
    """BF16 disables carriers on CUDA with no CPU-vs-GPU drift."""
    gr_ref, gl_ref, gm_ref = _bf16_offset_acoustic_and_elastic_grads(
        "cpu", Storage(mode="device")
    )
    gr_cpu_bf, _, _ = _bf16_offset_acoustic_and_elastic_grads(
        "cpu", Storage(mode="device", dtype=torch.bfloat16)
    )
    gr_gpu_bf, gl_gpu_bf, gm_gpu_bf = _bf16_offset_acoustic_and_elastic_grads(
        "cuda", Storage(mode="device", dtype=torch.bfloat16)
    )
    for label, actual, ref in (
        ("2D-ac-rho-gpu", gr_gpu_bf, gr_ref),
        ("3D-el-lamb-gpu", gl_gpu_bf, gl_ref),
        ("3D-el-mu-gpu", gm_gpu_bf, gm_ref),
    ):
        assert_strict_parity(actual, ref, rtol=2e-2, require_nonzero=True, label=label)
    assert_strict_parity(
        gr_gpu_bf,
        gr_cpu_bf,
        rtol=1e-6,
        require_nonzero=True,
        label="2D-ac-rho-cpu-vs-gpu",
    )


@pytest.mark.parametrize("device", _DEVICES, ids=lambda d: d.type)
def test_bf16_float64_and_nan_preservation(device: torch.device) -> None:
    """float64 models work with bf16 storage and preserve NaN rather than zeroing."""
    fn, models, dx, dt, kw, rec_fields = _make_case(
        "scalar", 2, device, dtype=torch.float64, nt=8
    )
    _, g_ref = _run_grads(fn, models, dx, dt, kw, rec_fields, Storage(mode="device"))
    _, g_bf = _run_grads(
        fn, models, dx, dt, kw, rec_fields, Storage(mode="device", dtype=torch.bfloat16)
    )
    for idx, (gr, gb) in enumerate(zip(g_ref, g_bf, strict=True)):
        denom = gr.norm().item()
        assert denom > 0.0, f"bf16 f64 ({device}) grad[{idx}]: vacuous zero gradient"
        rel = (gb - gr).norm().item() / denom
        assert rel < 5e-3, f"bf16 f64 ({device}) grad[{idx}]: rel err {rel:.3e}"

    # Inject NaN into wavelet and confirm NaN propagates through bf16 snapshots
    kw_nan = dict(kw)
    w_nan = kw["source_amplitudes"].detach().clone()
    w_nan[0, 0, 1] = float("nan")
    kw_nan["source_amplitudes"] = w_nan.requires_grad_(True)
    kw_nan["check_inputs"] = False
    kw_nan["check_output_finite"] = False
    _, g_nan = _run_grads(
        fn,
        models,
        dx,
        dt,
        kw_nan,
        rec_fields,
        Storage(mode="device", dtype=torch.bfloat16),
    )
    assert torch.isnan(g_nan[0]).any()


@pytest.mark.parametrize("device", _DEVICES, ids=lambda d: d.type)
def test_bf16_with_run_segments_and_survey(device: torch.device) -> None:
    """Storage(dtype=torch.bfloat16) flows through run_segments and survey."""
    fn, models, dx, dt, kw, rec_fields = _make_case(
        "scalar", 2, device, nt=12, n_shots=4
    )
    st = Storage(mode="device", dtype=torch.bfloat16)
    _, g_direct = _run_grads(fn, models, dx, dt, kw, rec_fields, st)

    # Compare against segmented Revolve checkpointing.
    m_seg = [m.detach().clone().requires_grad_(True) for m in models]
    w_seg = kw["source_amplitudes"].detach().clone().requires_grad_(True)
    seg_kw = {k: v for k, v in kw.items() if k != "source_amplitudes"}
    out_seg = run_segments(
        fn,
        m_seg,
        dx,
        dt,
        {"source_amplitudes": w_seg},
        n_segments=3,
        checkpoint=True,
        storage=st,
        **seg_kw,
    )
    (out_seg.receiver_amplitudes**2).sum().backward()
    assert m_seg[0].grad is not None
    assert_strict_parity(
        m_seg[0].grad,
        g_direct[0],
        rtol=1e-5,
        require_nonzero=True,
        label=f"bf16_run_segments({device})",
    )

    # survey micro-batching
    m_surv = [m.detach().clone().requires_grad_(True) for m in models]
    w_surv = kw["source_amplitudes"].detach().clone().requires_grad_(True)
    out_surv = survey(
        fn,
        *m_surv,
        dx,
        dt,
        source_amplitudes=w_surv,
        max_shots_per_batch=2,
        storage=st,
        **seg_kw,
    )
    (out_surv.receiver_amplitudes**2).sum().backward()
    assert m_surv[0].grad is not None
    assert_strict_parity(
        m_surv[0].grad,
        g_direct[0],
        rtol=1e-5,
        require_nonzero=True,
        label=f"bf16_survey({device})",
    )


@pytest.mark.parametrize("device", _DEVICES, ids=lambda d: d.type)
def test_bf16_torch_compile_fullgraph(device: torch.device) -> None:
    """torch.compile(fullgraph=True) supports Storage(dtype=torch.bfloat16)."""
    fn, models, dx, dt, kw, rec_fields = _make_case("scalar", 2, device, nt=8)
    st = Storage(mode="device", dtype=torch.bfloat16)
    recs_eager, g_eager = _run_grads(fn, models, dx, dt, kw, rec_fields, st)

    @torch.compile(fullgraph=True)
    def compiled_step(v: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        out = fn(
            v,
            dx,
            dt,
            source_amplitudes=w,
            source_locations=kw["source_locations"],
            receiver_locations=kw["receiver_locations"],
            pml_width=kw["pml_width"],
            pml_freq=kw["pml_freq"],
            accuracy=kw["accuracy"],
            max_vel=kw["max_vel"],
            storage=st,
        )
        return out.receiver_amplitudes

    v_c = models[0].detach().clone().requires_grad_(True)
    w_c = kw["source_amplitudes"].detach().clone().requires_grad_(True)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"Skipping serialization of skipfiles_inline_module_allowlist",
            category=UserWarning,
        )
        rec_c = compiled_step(v_c, w_c)
        (rec_c**2).sum().backward()
    assert torch.equal(rec_c.detach(), recs_eager[0])
    assert v_c.grad is not None
    assert w_c.grad is not None
    assert_strict_parity(
        v_c.grad,
        g_eager[0],
        rtol=1e-6,
        require_nonzero=True,
        label=f"bf16_compile({device})/v.grad",
    )
    assert_strict_parity(
        w_c.grad,
        g_eager[1],
        rtol=1e-6,
        require_nonzero=True,
        label=f"bf16_compile({device})/w.grad",
    )


@pytest.mark.parametrize("device", _DEVICES, ids=lambda d: d.type)
@pytest.mark.parametrize(
    ("name", "boundary", "pml_width", "mpml_fraction"),
    [
        ("scalar", ["free", "rigid", "periodic", "periodic"], [0, 0, 0, 0], None),
        ("acoustic", ["free", "rigid", "free", "pml"], [0, 0, 0, 4], None),
        ("elastic", ["rigid", "pml", "rigid", "pml"], [0, 4, 0, 4], 0.1),
        ("elastic_vti", ["rigid", "pml", "pml", "pml"], [0, 4, 4, 4], 0.1),
        ("viscoelastic", ["rigid", "pml", "pml", "pml"], [0, 4, 4, 4], 0.1),
    ],
)
def test_bf16_orthogonal_non_pml_boundaries_and_mpml(
    name: str,
    boundary: list[str],
    pml_width: list[int],
    mpml_fraction: float | None,
    device: torch.device,
) -> None:
    """Storage(dtype=bfloat16) matches f32 reference under non-PML BCs and M-PML.

    Uses ``nt=14`` on ``(19, 23)`` so waves reach both non-PML boundary faces
    and M-PML damping layers on every model gradient; do not shrink ``nt``.
    """
    fn, models, dx, dt, kw, rec_fields = _make_case(name, 2, device, nt=14, n_shots=2)
    kw["boundary"] = boundary
    kw["pml_width"] = pml_width
    if mpml_fraction is not None:
        kw["mpml_fraction"] = mpml_fraction
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=deepwave.ZeroWidthFaceWarning)
        recs_ref, grads_ref = _run_grads(
            fn, models, dx, dt, kw, rec_fields, Storage(mode="device")
        )
        recs_bf, grads_bf = _run_grads(
            fn,
            models,
            dx,
            dt,
            kw,
            rec_fields,
            Storage(mode="device", dtype=torch.bfloat16),
        )
    for r_ref, r_bf in zip(recs_ref, recs_bf, strict=True):
        assert torch.equal(r_ref, r_bf)
    for idx, (g_ref, g_bf) in enumerate(zip(grads_ref, grads_bf, strict=True)):
        denom = g_ref.norm().item()
        assert denom > 0.0, f"bf16-bc-mpml {name} ({device}) g[{idx}]: zero grad"
        rel = (g_bf - g_ref).norm().item() / denom
        assert rel < 5e-3, (
            f"bf16-bc-mpml {name} ({device}) g[{idx}]: rel grad error {rel:.3e}"
        )


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_bf16_cuda_peak_memory_reduction() -> None:
    """Storage(dtype=torch.bfloat16) substantially reduces 3-D CUDA peak VRAM."""
    dev = torch.device("cuda")
    fn, models, dx, dt, kw, rec_fields = _make_case(
        "viscoelastic", 3, dev, shape=(32, 32, 32), nt=80, n_shots=2, n_mechanisms=3
    )

    def _peak_mb(st: Storage) -> float:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
        _run_grads(fn, models, dx, dt, kw, rec_fields, st)
        torch.cuda.synchronize(dev)
        return torch.cuda.max_memory_allocated(dev) / (1024 * 1024)

    mb_f32 = _peak_mb(Storage(mode="device"))
    mb_bf16 = _peak_mb(Storage(mode="device", dtype=torch.bfloat16))
    assert mb_bf16 < mb_f32 * 0.65, (
        f"Expected >=35% peak VRAM reduction on 3-D viscoelastic L=3, "
        f"got {mb_f32:.1f} MB -> {mb_bf16:.1f} MB"
    )
