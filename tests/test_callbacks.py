"""Parametrised forward and backward callback tests across all 10 propagators."""

from __future__ import annotations

import os
import uuid
import warnings
from typing import TYPE_CHECKING, Any

import pytest
import torch

import deepwave
from deepwave import _capabilities as cap

if TYPE_CHECKING:
    from pathlib import Path

_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

_ALL_PROPS = (
    "scalar",
    "scalar_born",
    "acoustic",
    "acoustic_born",
    "viscoacoustic",
    "acoustic_vti",
    "elastic",
    "elastic_born",
    "elastic_vti",
    "viscoelastic",
)


def _prop_call_args(
    name: str, device: torch.device
) -> tuple[list[torch.Tensor], float, dict[str, Any]]:
    models = [m.to(device=device, dtype=torch.float64) for m in cap._models(name, 2)]
    kw = cap._base_kwargs(name, 2, None)
    kw.update(cap._extra_kwargs(name, 2))
    kw = {
        k: (
            v.to(device=device, dtype=torch.float64)
            if isinstance(v, torch.Tensor) and v.is_floating_point()
            else (v.to(device=device) if isinstance(v, torch.Tensor) else v)
        )
        for k, v in kw.items()
    }
    if name == "scalar_born":
        dv = torch.zeros_like(models[0])
        dv[4:-4, 4:-4] = 10.0
        kw["dv"] = dv
    elif name == "acoustic_born":
        kw["dv"] = 0.01 * models[0]
        kw["drho"] = 0.01 * models[1]
    elif name == "elastic_born":
        kw["dlamb"] = 0.01 * models[0]
        kw["dmu"] = 0.01 * models[1]
        kw["dbuoyancy"] = 0.01 * models[2]
    grid_spacing = kw.pop("grid_spacing")
    kw["backend"] = "compiled"
    return models, grid_spacing, kw


@pytest.mark.parametrize("name", _ALL_PROPS)
def test_forward_and_backward_callbacks_fire_and_preserve_gradients(name: str) -> None:
    """Callbacks execute on scheduled steps and preserve exact gradients on all 10."""
    models_base, grid_spacing, kw = _prop_call_args(name, _DEVICE)
    fn = getattr(deepwave, name)

    m_ref = [m.clone().detach().requires_grad_(True) for m in models_base]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        out_ref = fn(*m_ref, grid_spacing, **kw)
        loss_ref = sum(
            t.square().sum()
            for t in out_ref
            if isinstance(t, torch.Tensor) and t.numel() > 0
        )
        assert isinstance(loss_ref, torch.Tensor)
        loss_ref.backward()

    fwd_steps: list[int] = []
    bwd_steps: list[int] = []

    def _fwd_cb(state: deepwave.CallbackState) -> None:
        fwd_steps.append(state.step)
        assert state.direction == "forward"
        for wf_name in state._wavefields:
            inner = state.get_wavefield(wf_name, view="inner")
            full = state.get_wavefield(wf_name, view="full")
            assert inner.ndim == full.ndim
            assert torch.isfinite(inner).all()

    def _bwd_cb(state: deepwave.CallbackState) -> None:
        bwd_steps.append(state.step)
        assert state.direction == "backward"
        for g_name in state._gradients:
            g = state.get_gradient(g_name, view="inner")
            assert torch.isfinite(g).all()

    m_cb = [m.clone().detach().requires_grad_(True) for m in models_base]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        out_cb = fn(
            *m_cb,
            grid_spacing,
            forward_callback=_fwd_cb,
            backward_callback=_bwd_cb,
            callback_frequency=2,
            **kw,
        )
        loss_cb = sum(
            t.square().sum()
            for t in out_cb
            if isinstance(t, torch.Tensor) and t.numel() > 0
        )
        assert isinstance(loss_cb, torch.Tensor)
        loss_cb.backward()

    assert len(fwd_steps) >= 2
    assert fwd_steps == sorted(fwd_steps)
    assert len(bwd_steps) == len(fwd_steps)
    assert bwd_steps == sorted(bwd_steps, reverse=True)
    assert torch.allclose(loss_cb, loss_ref, rtol=1e-12, atol=1e-12)
    for mr, mc in zip(m_ref, m_cb, strict=True):
        assert mr.grad is not None
        assert mc.grad is not None
        assert torch.allclose(mc.grad, mr.grad, rtol=1e-11, atol=1e-11)


def test_forward_callback_mutation_allowed_under_no_grad_rejected_under_grad() -> None:
    """In-place wavefield mutation works under no_grad and raises under autograd."""
    v = torch.full((16, 16), 1500.0, dtype=torch.float64, device=_DEVICE)
    src = torch.ones((1, 1, 6), dtype=torch.float64, device=_DEVICE)
    sloc = torch.tensor([[[8, 8]]], device=_DEVICE)
    rloc = torch.tensor([[[8, 9]]], device=_DEVICE)

    def _zero_wf(state: deepwave.CallbackState) -> None:
        state.get_wavefield("wavefield_0", view="inner").zero_()

    with torch.no_grad():
        out = deepwave.scalar(
            v,
            10.0,
            0.001,
            source_amplitudes=src,
            source_locations=sloc,
            receiver_locations=rloc,
            pml_width=3,
            pml_freq=15.0,
            forward_callback=_zero_wf,
            backend="compiled",
        )
    # Callback fires before each step; final step injects only the single source cell
    assert int(torch.count_nonzero(out.wavefield_0)) == 1

    v_rg = v.clone().requires_grad_(True)
    with pytest.raises(deepwave.DeepwaveRuntimeError):
        deepwave.scalar(
            v_rg,
            10.0,
            0.001,
            source_amplitudes=src,
            source_locations=sloc,
            receiver_locations=rloc,
            pml_width=3,
            pml_freq=15.0,
            forward_callback=_zero_wf,
            backend="compiled",
        )


def test_backward_callback_gradient_modification_takes_effect() -> None:
    """Mutating a model gradient inside backward_callback scales the returned grad."""
    v = torch.full((16, 16), 1500.0, dtype=torch.float64, device=_DEVICE)
    src = torch.randn((1, 1, 14), dtype=torch.float64, device=_DEVICE)
    sloc = torch.tensor([[[8, 8]]], device=_DEVICE)
    rloc = torch.tensor([[[8, 9]]], device=_DEVICE)

    v1 = v.clone().requires_grad_(True)
    o1 = deepwave.scalar(
        v1,
        10.0,
        0.001,
        source_amplitudes=src,
        source_locations=sloc,
        receiver_locations=rloc,
        pml_width=3,
        pml_freq=15.0,
        backend="compiled",
    )
    o1.receiver_amplitudes.square().sum().backward()
    assert v1.grad is not None
    assert float(v1.grad.abs().max()) > 0.0

    def _scale_grad_at_end(state: deepwave.CallbackState) -> None:
        if state.step == 0:
            state.get_gradient("v", view="inner").mul_(2.0)

    v2 = v.clone().requires_grad_(True)
    o2 = deepwave.scalar(
        v2,
        10.0,
        0.001,
        source_amplitudes=src,
        source_locations=sloc,
        receiver_locations=rloc,
        pml_width=3,
        pml_freq=15.0,
        backward_callback=_scale_grad_at_end,
        callback_frequency=1,
        backend="compiled",
    )
    o2.receiver_amplitudes.square().sum().backward()
    assert v2.grad is not None
    # Compare away from the source cell (whose Python-side source scaling is post-loop)
    mask = torch.ones_like(v1.grad, dtype=torch.bool)
    mask[8, 8] = False
    assert torch.allclose(v2.grad[mask], 2.0 * v1.grad[mask], rtol=1e-11, atol=1e-11)


def test_eager_forward_callback_and_unsupported_backward_callback() -> None:
    """Eager runs forward_callback and rejects backward_callback on acoustic."""
    v = torch.full((14, 14), 1500.0, dtype=torch.float64, device=_DEVICE)
    rho = torch.full((14, 14), 2000.0, dtype=torch.float64, device=_DEVICE)
    src = torch.ones((1, 1, 4), dtype=torch.float64, device=_DEVICE)
    sloc = torch.tensor([[[7, 7]]], device=_DEVICE)
    steps: list[int] = []
    deepwave.scalar(
        v,
        10.0,
        0.001,
        source_amplitudes=src,
        source_locations=sloc,
        pml_width=2,
        pml_freq=15.0,
        backend="eager",
        forward_callback=lambda st: steps.append(st.step),
    )
    assert steps == [0, 1, 2, 3]

    with pytest.raises(deepwave.DeepwaveRuntimeError, match="backward_callback"):
        deepwave.acoustic(
            v.clone().requires_grad_(True),
            rho,
            10.0,
            0.001,
            source_amplitudes_volume_rate=src,
            source_locations_volume_rate=sloc,
            pml_width=2,
            pml_freq=15.0,
            backend="eager",
            backward_callback=lambda _st: None,
        )


@pytest.mark.parametrize("backend", ["eager", "compiled"])
def test_scalar_callback_wavefield_views_shapes(backend: str) -> None:
    """Explicit view='inner', 'pml', and 'full' return exact expected shapes."""
    v = torch.full((10, 10), 1500.0, dtype=torch.float64)
    src = torch.zeros(1, 1, 10, dtype=torch.float64)
    src[0, 0, 2] = 1.0
    sloc = torch.tensor([[[5, 5]]], dtype=torch.long)
    pml_width = 5
    seen = []

    def _check(state: deepwave.CallbackState) -> None:
        w_inner = state.get_wavefield("wavefield_0", view="inner")
        assert w_inner.shape == (1, 10, 10)
        w_pml = state.get_wavefield("wavefield_0", view="pml")
        assert w_pml.shape == (1, 10 + 2 * pml_width, 10 + 2 * pml_width)
        w_full = state.get_wavefield("wavefield_0", view="full")
        assert w_full.shape == (
            1,
            10 + 2 * pml_width + 2 * 4,
            10 + 2 * pml_width + 2 * 4,
        )
        seen.append(state.step)

    deepwave.scalar(
        v,
        5.0,
        0.001,
        source_amplitudes=src,
        source_locations=sloc,
        pml_width=pml_width,
        pml_freq=25.0,
        accuracy=8,
        forward_callback=_check,
        callback_frequency=10,
        backend=backend,
    )
    assert seen == [0]


def _make_unwritable_disk_storage_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixed_uuid = uuid.UUID(int=0)
    monkeypatch.setattr("deepwave._storage.uuid4", lambda: fixed_uuid)
    storage_dir = tmp_path / f"deepwave_tmp_{os.getpid()}_{fixed_uuid.hex}"
    storage_dir.mkdir(parents=True)
    storage_dir.chmod(0o555)


@pytest.mark.parametrize(
    "device_str",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=[
                pytest.mark.gpu,
                pytest.mark.skipif(
                    not torch.cuda.is_available(), reason="requires CUDA"
                ),
            ],
        ),
    ],
)
def test_scalar_storage_mode_disk_unwritable_path(
    device_str: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Disk storage to an unwritable path raises RuntimeError cleanly."""
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        pytest.skip("running as root bypasses directory permission checks")
    _make_unwritable_disk_storage_dir(tmp_path, monkeypatch)

    device = torch.device(device_str)
    v = torch.full((10, 10), 1500.0, device=device, requires_grad=True)
    src = torch.zeros(1, 1, 12, device=device)
    src[0, 0, 3] = 1.0
    sloc = torch.tensor([[[5, 5]]], dtype=torch.long, device=device)
    rloc = torch.tensor([[[5, 5]]], dtype=torch.long, device=device)

    with pytest.raises(RuntimeError):
        deepwave.scalar(
            v,
            5.0,
            0.001,
            source_amplitudes=src,
            source_locations=sloc,
            receiver_locations=rloc,
            pml_freq=25.0,
            storage_mode="disk",
            storage_path=str(tmp_path),
        )


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_scalar_backward_callback_storage_mode_cpu_bounds_device_memory() -> None:
    """storage_mode='cpu' + backward_callback does not retain a full GPU history."""
    device = torch.device("cuda")
    ny, nx, nt = 48, 48, 80
    v = torch.full((ny, nx), 1500.0, device=device, requires_grad=True)
    src = torch.zeros(1, 1, nt, device=device)
    src[0, 0, 5] = 1.0
    sloc = torch.tensor([[[ny // 2, nx // 2]]], dtype=torch.long, device=device)
    rloc = torch.tensor([[[ny // 2, nx // 2]]], dtype=torch.long, device=device)

    est = deepwave.estimate_memory(
        "scalar",
        model_shape=(ny, nx),
        nt=nt,
        n_shots=1,
        storage_mode="device",
        n_models_requiring_grad=0,
    )
    single_history_bytes = nt * est["padded_model_elements"] * 4

    import gc

    gc.collect()
    torch.cuda.synchronize(device)
    baseline = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    out = deepwave.scalar(
        v,
        5.0,
        0.001,
        source_amplitudes=src,
        source_locations=sloc,
        receiver_locations=rloc,
        pml_freq=25.0,
        storage_mode="cpu",
        backward_callback=lambda _st: None,
        callback_frequency=4,
    )
    out.receiver_amplitudes.sum().backward()
    peak_delta = torch.cuda.max_memory_allocated(device) - baseline
    assert peak_delta < 1.5 * single_history_bytes, (peak_delta, single_history_bytes)


@pytest.mark.parametrize("storage_mode", ["cpu", "disk"])
def test_scalar_backward_callback_raw_forward_matches_across_storage_modes(
    storage_mode: str, numerics_device: str, tmp_path: Path
) -> None:
    """role='forward' wavefields in backward_callback match across storage modes."""
    if storage_mode == "cpu" and numerics_device == "cpu":
        pytest.skip("storage_mode='cpu' is downgraded to 'device' on CPU")

    device = torch.device(numerics_device)
    ny, nx, nt, dt, freq = 16, 16, 25, 0.001, 15.0
    src = (
        deepwave.wavelets.ricker(freq, nt, dt, 1.0 / freq, dtype=torch.float64)
        .reshape(1, 1, nt)
        .to(device)
    )
    sloc = torch.tensor([[[2, nx // 2]]], dtype=torch.long, device=device)
    rloc = torch.tensor(
        [[[2, c] for c in range(2, nx - 2, 4)]], dtype=torch.long, device=device
    )

    def run(mode: str) -> dict[int, torch.Tensor]:
        v = torch.full(
            (ny, nx), 1500.0, dtype=torch.float64, device=device, requires_grad=True
        )
        surfaced: dict[int, torch.Tensor] = {}

        def _bcb(state: deepwave.CallbackState) -> None:
            surfaced[state.step] = (
                state.get_wavefield("wavefield_0", view="pml", role="forward")
                .clone()
                .cpu()
            )

        storage_kw: dict[str, Any] = (
            {"storage_path": str(tmp_path)} if mode == "disk" else {}
        )
        out = deepwave.scalar(
            v,
            5.0,
            dt,
            source_amplitudes=src,
            source_locations=sloc,
            receiver_locations=rloc,
            pml_freq=freq,
            max_vel=1800.0,
            storage_mode=mode,
            **storage_kw,
            backward_callback=_bcb,
            backward_callback_needs_forward_wavefield=True,
            callback_frequency=1,
        )
        out.receiver_amplitudes.pow(2).sum().backward()
        return surfaced

    baseline = run("device")
    other = run(storage_mode)
    common_steps = set(baseline) & set(other)
    assert len(common_steps) >= nt - 2
    for step in common_steps:
        assert torch.equal(baseline[step], other[step]), step


def test_scalar_backward_callback_storage_mode_none_behaviour() -> None:
    """storage_mode='none' allows adjoint-only callback and raises on role='forward'."""
    v = torch.full((10, 10), 1500.0)
    src = torch.zeros(1, 1, 16, requires_grad=True)
    sloc = torch.tensor([[[5, 5]]], dtype=torch.long)
    rloc = torch.tensor([[[5, 5]]], dtype=torch.long)

    calls: list[int] = []
    out = deepwave.scalar(
        v,
        5.0,
        0.001,
        source_amplitudes=src,
        source_locations=sloc,
        receiver_locations=rloc,
        pml_freq=25.0,
        storage_mode="none",
        backward_callback=lambda st: calls.append(st.step),
        callback_frequency=3,
    )
    out.receiver_amplitudes.sum().backward()
    assert len(calls) > 0
    assert src.grad is not None
    assert float(src.grad.abs().sum()) > 0.0

    src2 = torch.zeros(1, 1, 16, requires_grad=True)
    with pytest.raises(deepwave.DeepwaveValueError, match="storage_mode"):
        deepwave.scalar(
            v,
            5.0,
            0.001,
            source_amplitudes=src2,
            source_locations=sloc,
            receiver_locations=rloc,
            pml_freq=25.0,
            storage_mode="none",
            backward_callback=lambda st: st.get_wavefield(
                "wavefield_0", role="forward"
            ),
            backward_callback_needs_forward_wavefield=True,
            callback_frequency=3,
        )


def test_eager_scalar_backward_callback_fires_step0_across_diff_modes() -> None:
    """Eager scalar backward_callback visits step=0 under autograd.grad & inputs=."""
    v0 = torch.full((12, 12), 1500.0, dtype=torch.float64)
    src0 = torch.ones((1, 1, 6), dtype=torch.float64)
    sloc = torch.tensor([[[6, 6]]])
    rloc = torch.tensor([[[6, 7]]])

    for mode in ("backward", "backward_inputs", "autograd_grad"):
        steps_by_bk: dict[str, list[int]] = {}
        for bk in ("compiled", "eager"):
            steps: list[int] = []
            v = v0.clone().requires_grad_(True)
            out = deepwave.scalar(
                v,
                5.0,
                0.001,
                source_amplitudes=src0,
                source_locations=sloc,
                receiver_locations=rloc,
                pml_width=2,
                pml_freq=10.0,
                backward_callback=lambda st, _s=steps: _s.append(st.step),
                callback_frequency=1,
                backend=bk,
            )
            loss = out.receiver_amplitudes.pow(2).sum()
            if mode == "backward":
                loss.backward()
            elif mode == "backward_inputs":
                loss.backward(inputs=[v])
            else:
                torch.autograd.grad(loss, [v])
            steps_by_bk[bk] = steps
        assert 0 in steps_by_bk["eager"], f"{mode}: eager skipped step=0: {steps_by_bk}"
        assert steps_by_bk["eager"] == steps_by_bk["compiled"], (
            f"{mode}: step mismatch {steps_by_bk}"
        )


def test_forward_callback_state_roles_and_accessors() -> None:
    """forward_callback exposes ('forward',) and rejects role='adjoint'."""
    v = torch.full((10, 10), 1500.0, dtype=torch.float64)
    src = torch.ones((1, 1, 4), dtype=torch.float64)
    sloc = torch.tensor([[[5, 5]]])
    rloc = torch.tensor([[[5, 6]]])
    seen_roles: list[tuple[str, ...]] = []
    seen_has_fwd: list[bool] = []
    adjoint_rejected: list[bool] = []

    def _fwd_cb(st: deepwave.CallbackState) -> None:
        seen_roles.append(st.available_roles)
        seen_has_fwd.append(st.has_forward_wavefield)
        wf_default = st.get_wavefield("wavefield_0")
        wf_fwd = st.get_wavefield("wavefield_0", role="forward")
        assert torch.equal(wf_default, wf_fwd)
        try:
            st.get_wavefield("wavefield_0", role="adjoint")
        except deepwave.DeepwaveValueError:
            adjoint_rejected.append(True)

    deepwave.scalar(
        v,
        5.0,
        0.001,
        source_amplitudes=src,
        source_locations=sloc,
        receiver_locations=rloc,
        pml_width=2,
        pml_freq=10.0,
        forward_callback=_fwd_cb,
        callback_frequency=1,
    )
    assert seen_roles
    assert all(r == ("forward",) for r in seen_roles)
    assert all(seen_has_fwd)
    assert len(adjoint_rejected) == len(seen_roles)
