"""Pure-Python ``torch.library.custom_op`` bindings for ``torch.compile``."""
# ruff: noqa: SLF001, UP006, UP045
# Keep typing.Sequence/List/Optional for PyTorch 2.4 infer_schema compatibility.

import math
import typing
from collections.abc import Callable
from typing import Any, Optional, cast

import torch

from deepwave._engine.autograd import (
    CompiledPropagatorForwardFunc,
    reassemble_born_grads,
    run_compiled_backward_direct,
    slice_born_sc_only,
)
from deepwave._engine.runtime import (
    _grid_padding,
    apply_autograd_function,
    unpack_blocks,
)
from deepwave._engine.spec import PropagatorConfig, get_propagator_spec
from deepwave._engine.storage_plan import (
    compute_wf_expand_mask,
    plan_pml_slabs_for_cfg,
)
from deepwave._engine.validation import (
    compiler_disable,
    custom_op,
    in_functorch_or_fwd_ad,
    register_fake,
)
from deepwave._exceptions import DeepwaveRuntimeError
from deepwave._storage import (
    IntermediateStorage,
    StorageManager,
    StorageMode,
    quantised_shot_bytes,
    storage_mode_enum,
)


class _SimpleCtx:
    bc_codes: list[int]
    accuracy: int
    op_id: int
    grid: str

    def __init__(self) -> None:
        self.saved_tensors: tuple[torch.Tensor, ...] = ()

    def save_for_backward(self, *tensors: torch.Tensor) -> None:
        self.saved_tensors = tensors


class _DummyRG:
    def __init__(self, rg: bool) -> None:
        self.requires_grad = rg


def _storage_plan(
    prop_name: str,
    models_rg: typing.Sequence[int],
    ndim: int,
    model_shape: tuple[int, ...],
    accuracy: int,
    pml_width: typing.Sequence[int],
    *,
    is_mpml: bool,
    storage_compression: bool,
    storage_dtype: torch.dtype | None = None,
    n_mechanisms: int,
    device_type: str = "cuda",
) -> Any:
    from deepwave._engine.storage_plan import plan_storage_slots

    spec = get_propagator_spec(prop_name)
    base_flags = spec.get_storage_slot_flags(
        cast("Any", [_DummyRG(bool(x)) for x in models_rg]), ndim, n_mechanisms
    )
    return plan_storage_slots(
        spec,
        base_flags,
        ndim,
        model_shape,
        accuracy,
        pml_width,
        is_mpml=is_mpml,
        storage_compression=storage_compression,
        storage_dtype=storage_dtype,
        device_type=device_type,
    )


def _make_cfg(
    prop_name: str,
    grid_spacing: typing.Sequence[float],
    dt: float,
    nt: int,
    step_ratio: int,
    accuracy: int,
    pml_width: typing.Sequence[int],
    n_shots: int,
    storage_mode_str: str,
    storage_format: int,
    boundary: typing.Sequence[int],
    mpml: bool,
    n_mechanisms: int,
    max_vel_pinned: bool = False,
) -> PropagatorConfig:
    return PropagatorConfig(
        spec_name=prop_name,
        grid_spacing=tuple(float(x) for x in grid_spacing),
        dt=float(dt),
        nt=int(nt),
        step_ratio=int(step_ratio),
        accuracy=int(accuracy),
        pml_width=tuple(int(x) for x in pml_width),
        boundary=tuple(int(x) for x in boundary),
        n_shots=int(n_shots),
        storage_mode=cast("Any", storage_mode_str),
        storage_path="",
        storage_compression=int(storage_format) == 1,
        storage_dtype=torch.bfloat16 if int(storage_format) == 2 else None,
        mpml=bool(mpml),
        n_mechanisms=int(n_mechanisms),
        max_vel_pinned=bool(max_vel_pinned),
    )


def _reconstruct_storage_manager(
    *,
    slot_shapes: typing.Sequence[Optional[tuple[int, ...]]],
    carrier_flags: int,
    snapshots: typing.Sequence[torch.Tensor],
    shot_shape: tuple[int, ...],
    dtype: torch.dtype,
    n_shots: int,
    nt: int,
    step_ratio: int,
    storage_mode_str: str,
    storage_format: int,
    device: torch.device,
    models_rg: list[bool],
) -> StorageManager:
    sm_enum = storage_mode_enum(storage_mode_str)
    if device.type == "cpu" and sm_enum == StorageMode.CPU:
        sm_enum = StorageMode.DEVICE
    is_int8, is_bf16 = storage_format == 1, storage_format == 2
    mgr = StorageManager(
        shot_shape,
        dtype,
        n_shots,
        nt,
        step_ratio,
        sm_enum,
        is_int8,
        "",
        device,
        device.type == "cuda",
        storage_dtype=torch.bfloat16 if is_bf16 else None,
    )
    mgr.models_requires_grad = list(models_rg)
    mgr.carrier_flags = int(carrier_flags)
    snap_idx = 0
    for s_shape in slot_shapes:
        store_1a = store_2 = store_3 = torch.empty(0)
        eff_uncomp = eff_comp = 0
        if s_shape is not None and sm_enum == StorageMode.DEVICE:
            eff_numel = math.prod(s_shape)
            eff_uncomp = eff_numel * mgr.dtype_size
            eff_comp = (
                eff_numel * 2
                if is_bf16
                else (
                    quantised_shot_bytes(s_shape, mgr.dtype_size, numel=eff_numel)
                    if is_int8
                    else 0
                )
            )
            snap = snapshots[snap_idx].contiguous()
            snap_idx += 1
            if storage_format != 0:
                store_1a = torch.zeros(n_shots, *s_shape, device=device, dtype=dtype)
                store_2 = snap
            else:
                store_1a = snap
        storage = IntermediateStorage(
            store_1a,
            store_2,
            store_3,
            None,
            slot_shape=s_shape,
            shot_bytes_uncomp=eff_uncomp,
            shot_bytes_comp=eff_comp,
        )
        mgr.storages.append(storage)
    return mgr


def _expected_contiguous_strides(shape: typing.Sequence[int]) -> tuple[int, ...]:
    if not shape:
        return ()
    strides = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        strides[i] = strides[i + 1] * int(shape[i + 1])
    return tuple(strides)


def _dealias_outputs(
    inputs: typing.Sequence[torch.Tensor], outputs: list[torch.Tensor]
) -> list[torch.Tensor]:
    seen = {t.untyped_storage().data_ptr() for t in inputs if t.numel() > 0}
    result: list[torch.Tensor] = []
    for t in outputs:
        expected = _expected_contiguous_strides(t.shape)
        if t.numel() > 0:
            ptr = t.untyped_storage().data_ptr()
            if (
                ptr in seen
                or not t.is_contiguous()
                or t.storage_offset() != 0
                or tuple(t.stride()) != expected
            ):
                t = t.clone(memory_format=torch.contiguous_format)
                ptr = t.untyped_storage().data_ptr()
            seen.add(ptr)
        elif t.storage_offset() != 0 or tuple(t.stride()) != expected:
            t = t.clone(memory_format=torch.contiguous_format)
        result.append(t)
    return result


# ---------------------------------------------------------------------------
# 1. Runtime location validation custom ops
# ---------------------------------------------------------------------------


@custom_op("deepwave::validate_ops_locations", mutates_args=())
def _validate_ops_locations_op(flat_loc: torch.Tensor, shot_numel: int) -> torch.Tensor:
    from deepwave._exceptions import DeepwaveValueError

    if flat_loc.numel() > 0 and bool((flat_loc >= int(shot_numel)).any().item()):
        raise DeepwaveValueError(
            f"locations contain out-of-bounds index >= {int(shot_numel)}."
        )
    return flat_loc.clone(memory_format=torch.contiguous_format)


@register_fake(_validate_ops_locations_op)
def _validate_ops_locations_fake(
    flat_loc: torch.Tensor, shot_numel: int
) -> torch.Tensor:
    del shot_numel
    return torch.empty_like(flat_loc, memory_format=torch.contiguous_format)


@custom_op("deepwave::validate_locations", mutates_args=())
def _validate_locations_op(
    location_1d: torch.Tensor, name: str, n_cells: int
) -> torch.Tensor:
    from deepwave._engine.survey_prep import _check_unique_locations
    from deepwave._engine.validation import IGNORE_LOCATION

    if location_1d.numel() == 0:
        return location_1d.clone()
    oob = (location_1d != IGNORE_LOCATION) & (
        (location_1d < 0) | (location_1d >= n_cells)
    )
    if bool(oob.any().item()):
        raise DeepwaveRuntimeError(
            f"{name} locations are out of bounds or mix deepwave.IGNORE_LOCATION "
            "with real coordinates within a single point."
        )
    _check_unique_locations(location_1d, name, int(location_1d.shape[0]))
    return location_1d.clone()


@register_fake(_validate_locations_op)
def _validate_locations_fake(
    location_1d: torch.Tensor, name: str, n_cells: int
) -> torch.Tensor:
    del name, n_cells
    return torch.empty_like(location_1d)


# ---------------------------------------------------------------------------
# 2. Compiled propagator custom ops (all 10 propagators)
# ---------------------------------------------------------------------------


@custom_op("deepwave::propagator_fwd", mutates_args=())
def _propagator_fwd_op(
    prop_name: str,
    grid_spacing: typing.Sequence[float],
    dt: float,
    nt: int,
    step_ratio: int,
    accuracy: int,
    pml_width: typing.Sequence[int],
    n_shots: int,
    storage_mode_str: str,
    storage_format: int,
    boundary: typing.Sequence[int],
    mpml: bool,
    n_mechanisms: int,
    max_vel_pinned: bool,
    models_rg: typing.Sequence[int],
    src_rg: typing.Sequence[int],
    wf_rg: typing.Sequence[int],
    pml_profiles: typing.Sequence[torch.Tensor],
    models: typing.Sequence[torch.Tensor],
    source_amplitudes: typing.Sequence[torch.Tensor],
    sources_i: typing.Sequence[torch.Tensor],
    receivers_i: typing.Sequence[torch.Tensor],
    wavefields: typing.Sequence[torch.Tensor],
) -> typing.List[torch.Tensor]:
    ndim = len(grid_spacing)
    cfg = _make_cfg(
        prop_name,
        grid_spacing,
        dt,
        nt,
        step_ratio,
        accuracy,
        pml_width,
        n_shots,
        storage_mode_str,
        storage_format,
        boundary,
        mpml,
        n_mechanisms,
        max_vel_pinned,
    )
    with torch.no_grad():
        raw_out = CompiledPropagatorForwardFunc.forward(
            cfg,
            [p.detach().contiguous() for p in pml_profiles],
            *(
                m.detach().contiguous().requires_grad_(bool(rg))
                for m, rg in zip(models, models_rg, strict=True)
            ),
            *(
                s.detach().contiguous().requires_grad_(bool(rg))
                for s, rg in zip(source_amplitudes, src_rg, strict=True)
            ),
            *(s.detach().contiguous() for s in sources_i),
            *(r.detach().contiguous() for r in receivers_i),
            *(
                w.detach().contiguous().requires_grad_(bool(rg))
                for w, rg in zip(wavefields, wf_rg, strict=True)
            ),
        )
    tensors_out, saved_state = list(raw_out[:-1]), raw_out[-1]
    model_shape = tuple(int(s) for s in models[0].shape[-ndim:])
    splan = _storage_plan(
        prop_name,
        models_rg,
        ndim,
        model_shape,
        int(accuracy),
        [int(x) for x in pml_width],
        is_mpml=bool(mpml),
        storage_compression=int(storage_format) == 1,
        storage_dtype=torch.bfloat16 if int(storage_format) == 2 else None,
        n_mechanisms=int(n_mechanisms),
        device_type=models[0].device.type,
    )
    snapshots = (
        [
            st.store_2 if storage_format != 0 else st.store_1a
            for s_shape, st in zip(
                splan.slot_shapes, saved_state.storage_manager.storages, strict=True
            )
            if s_shape is not None
        ]
        if storage_mode_str == "device"
        else []
    )
    return _dealias_outputs(
        (
            *pml_profiles,
            *models,
            *source_amplitudes,
            *sources_i,
            *receivers_i,
            *wavefields,
        ),
        tensors_out + snapshots,
    )


@register_fake(_propagator_fwd_op)
def _propagator_fwd_fake(
    prop_name: str,
    grid_spacing: typing.Sequence[float],
    dt: float,
    nt: int,
    step_ratio: int,
    accuracy: int,
    pml_width: typing.Sequence[int],
    n_shots: int,
    storage_mode_str: str,
    storage_format: int,
    boundary: typing.Sequence[int],
    mpml: bool,
    n_mechanisms: int,
    max_vel_pinned: bool,
    models_rg: typing.Sequence[int],
    src_rg: typing.Sequence[int],
    wf_rg: typing.Sequence[int],
    pml_profiles: typing.Sequence[torch.Tensor],
    models: typing.Sequence[torch.Tensor],
    source_amplitudes: typing.Sequence[torch.Tensor],
    sources_i: typing.Sequence[torch.Tensor],
    receivers_i: typing.Sequence[torch.Tensor],
    wavefields: typing.Sequence[torch.Tensor],
) -> typing.List[torch.Tensor]:
    del (
        dt,
        boundary,
        max_vel_pinned,
        src_rg,
        wf_rg,
        pml_profiles,
        source_amplitudes,
        sources_i,
        wavefields,
    )
    from deepwave._engine.storage_plan import plan_pml_slabs

    spec = get_propagator_spec(prop_name)
    ndim = len(grid_spacing)
    ref = models[0]
    dtype, device = ref.dtype, ref.device
    model_shape = tuple(ref.shape[-ndim:])
    fd_pad_list = _grid_padding(spec.staggered, int(accuracy) // 2, ndim)
    pml_slab = plan_pml_slabs(
        spec,
        ndim,
        tuple(int(s) for s in model_shape),
        int(accuracy),
        [int(x) for x in pml_width],
        is_mpml=bool(mpml),
        has_callbacks=False,
    )
    out_sp = tuple(
        model_shape[d] - fd_pad_list[2 * d] - fd_pad_list[2 * d + 1]
        for d in range(ndim)
    )
    wf_names_f = spec.wavefield_names_for(ndim, int(n_mechanisms))
    out_wfs = [
        torch.empty(
            (
                n_shots,
                *(pml_slab.view_shape_for(wn) if pml_slab is not None else out_sp),
            ),
            dtype=dtype,
            device=device,
        )
        for wn in wf_names_f
    ]
    out_recs = [
        torch.empty((nt, n_shots, r.shape[1]), dtype=dtype, device=device)
        if (r.ndim == 2 and r.shape[1] > 0)
        else torch.empty(0, dtype=dtype, device=device)
        for r in receivers_i
    ]
    snapshots: list[torch.Tensor] = []
    if storage_mode_str == "device":
        is_int8, is_bf16 = storage_format == 1, storage_format == 2
        splan = _storage_plan(
            prop_name,
            models_rg,
            ndim,
            tuple(int(s) for s in model_shape),
            int(accuracy),
            [int(x) for x in pml_width],
            is_mpml=bool(mpml),
            storage_compression=is_int8,
            storage_dtype=torch.bfloat16 if is_bf16 else None,
            n_mechanisms=int(n_mechanisms),
            device_type=device.type,
        )
        n_stored = nt // int(step_ratio)
        dtype_size = 4 if dtype == torch.float32 else 8
        for s_shape in splan.slot_shapes:
            if s_shape is None:
                continue
            if is_bf16:
                snapshots.append(
                    torch.empty(
                        (n_stored, n_shots, math.prod(s_shape)),
                        dtype=torch.bfloat16,
                        device=device,
                    )
                )
            elif is_int8:
                comp_elems = quantised_shot_bytes(s_shape, dtype_size) // dtype_size
                snapshots.append(
                    torch.empty(
                        (n_stored, n_shots, comp_elems), dtype=dtype, device=device
                    )
                )
            else:
                snapshots.append(
                    torch.empty(
                        (n_stored, n_shots, *s_shape), dtype=dtype, device=device
                    )
                )
    return out_wfs + out_recs + snapshots


@custom_op("deepwave::propagator_bwd", mutates_args=())
def _propagator_bwd_op(
    prop_name: str,
    grid_spacing: typing.Sequence[float],
    dt: float,
    nt: int,
    step_ratio: int,
    accuracy: int,
    pml_width: typing.Sequence[int],
    n_shots: int,
    storage_mode_str: str,
    storage_format: int,
    boundary: typing.Sequence[int],
    mpml: bool,
    n_mechanisms: int,
    models_rg: typing.Sequence[int],
    src_rg: typing.Sequence[int],
    wf_rg: typing.Sequence[int],
    pml_profiles: typing.Sequence[torch.Tensor],
    models: typing.Sequence[torch.Tensor],
    source_amplitudes: typing.Sequence[torch.Tensor],
    sources_i: typing.Sequence[torch.Tensor],
    receivers_i: typing.Sequence[torch.Tensor],
    wavefields: typing.Sequence[torch.Tensor],
    snapshots: typing.Sequence[torch.Tensor],
    grad_wavefields: typing.Sequence[torch.Tensor],
    grad_receivers: typing.Sequence[torch.Tensor],
) -> typing.List[torch.Tensor]:
    spec = get_propagator_spec(prop_name)
    ndim = len(grid_spacing)
    ref = models[0]
    dtype, device = ref.dtype, ref.device
    model_shape = tuple(int(s) for s in ref.shape[-ndim:])
    m_rg = [bool(x) for x in models_rg]
    sa_rg = [bool(x) for x in src_rg]
    wf_rg_b = [bool(x) for x in wf_rg]
    splan = _storage_plan(
        prop_name,
        models_rg,
        ndim,
        model_shape,
        int(accuracy),
        [int(x) for x in pml_width],
        is_mpml=bool(mpml),
        storage_compression=int(storage_format) == 1,
        storage_dtype=torch.bfloat16 if int(storage_format) == 2 else None,
        n_mechanisms=int(n_mechanisms),
        device_type=device.type,
    )
    mgr = _reconstruct_storage_manager(
        slot_shapes=splan.slot_shapes,
        carrier_flags=splan.carrier_flags,
        snapshots=snapshots,
        shot_shape=model_shape,
        dtype=dtype,
        n_shots=int(n_shots),
        nt=int(nt),
        step_ratio=int(step_ratio),
        storage_mode_str=storage_mode_str,
        storage_format=int(storage_format),
        device=device,
        models_rg=m_rg,
    )
    cfg = _make_cfg(
        prop_name,
        grid_spacing,
        dt,
        nt,
        step_ratio,
        accuracy,
        pml_width,
        n_shots,
        storage_mode_str,
        storage_format,
        boundary,
        mpml,
        n_mechanisms,
    )
    m_l = [
        m.detach().contiguous().requires_grad_(rg)
        for m, rg in zip(models, m_rg, strict=True)
    ]
    sa_l = [
        s.detach().contiguous().requires_grad_(rg)
        for s, rg in zip(source_amplitudes, sa_rg, strict=True)
    ]
    si_l = [s.detach().contiguous() for s in sources_i]
    ri_l = [r.detach().contiguous() for r in receivers_i]
    pml_l = [p.detach().contiguous() for p in pml_profiles]
    gwf_l = [g.detach().contiguous() for g in grad_wavefields]
    grec_l = [g.detach().contiguous() for g in grad_receivers]

    pml_slab = plan_pml_slabs_for_cfg(spec, cfg, ndim, model_shape, has_callbacks=False)
    exp_mask_all = compute_wf_expand_mask(
        pml_slab, spec, ndim, int(n_mechanisms), wavefields
    )

    n_m, n_s, n_wf = len(models), len(source_amplitudes), len(wavefields)
    nmh, nsh, nwh = n_m // 2, n_s // 2, n_wf // 2
    sc_only = bool(
        spec.is_born and not (any(m_rg[:nmh]) or any(sa_rg[:nsh]) or any(wf_rg_b[:nwh]))
    )
    eff_gwf, eff_grec, eff_si, eff_ri, eff_sa, eff_sa_rg, _, eff_exp = (
        slice_born_sc_only(
            sc_only,
            models_rg=m_rg,
            sources_i=si_l,
            receivers_i=ri_l,
            source_amplitudes=sa_l,
            source_amplitudes_rg=sa_rg,
            grad_wavefields=gwf_l,
            grad_receivers=grec_l,
            expand_mask=exp_mask_all,
        )
    )
    with torch.no_grad():
        res = run_compiled_backward_direct(
            cfg,
            spec,
            pml_profiles=pml_l,
            models=m_l,
            sources_i=eff_si,
            receivers_i=eff_ri,
            source_amplitudes=eff_sa,
            grad_wavefields=eff_gwf,
            grad_receivers=eff_grec,
            source_amplitudes_requires_grad=eff_sa_rg,
            storage_manager=mgr,
            sc_only=sc_only,
            expand_wf_mask=eff_exp,
        )
        raw_blocks = reassemble_born_grads(sc_only, res, n_m=n_m, n_s=n_s, n_wf=n_wf)

    out = [
        (g if (g is not None and g.numel() > 0) else torch.zeros_like(inp))
        if req
        else torch.empty(0, dtype=dtype, device=device)
        for raw_blk, inp_blk, req_blk in zip(
            raw_blocks,
            (models, source_amplitudes, wavefields),
            (m_rg, sa_rg, wf_rg_b),
            strict=True,
        )
        for g, inp, req in zip(raw_blk, inp_blk, req_blk, strict=True)
    ]
    return _dealias_outputs(
        (
            *pml_profiles,
            *models,
            *source_amplitudes,
            *sources_i,
            *receivers_i,
            *wavefields,
            *snapshots,
            *grad_wavefields,
            *grad_receivers,
        ),
        out,
    )


@register_fake(_propagator_bwd_op)
def _propagator_bwd_fake(
    prop_name: str,
    grid_spacing: typing.Sequence[float],
    dt: float,
    nt: int,
    step_ratio: int,
    accuracy: int,
    pml_width: typing.Sequence[int],
    n_shots: int,
    storage_mode_str: str,
    storage_format: int,
    boundary: typing.Sequence[int],
    mpml: bool,
    n_mechanisms: int,
    models_rg: typing.Sequence[int],
    src_rg: typing.Sequence[int],
    wf_rg: typing.Sequence[int],
    pml_profiles: typing.Sequence[torch.Tensor],
    models: typing.Sequence[torch.Tensor],
    source_amplitudes: typing.Sequence[torch.Tensor],
    sources_i: typing.Sequence[torch.Tensor],
    receivers_i: typing.Sequence[torch.Tensor],
    wavefields: typing.Sequence[torch.Tensor],
    snapshots: typing.Sequence[torch.Tensor],
    grad_wavefields: typing.Sequence[torch.Tensor],
    grad_receivers: typing.Sequence[torch.Tensor],
) -> typing.List[torch.Tensor]:
    del prop_name, grid_spacing, dt, nt, step_ratio, accuracy, pml_width, n_shots
    del storage_mode_str, storage_format, boundary, mpml, n_mechanisms
    del pml_profiles, sources_i, receivers_i, snapshots, grad_wavefields, grad_receivers
    dtype, device = models[0].dtype, models[0].device
    return [
        torch.empty_like(inp, memory_format=torch.contiguous_format)
        if req
        else torch.empty(0, dtype=dtype, device=device)
        for block, flags in (
            (models, models_rg),
            (source_amplitudes, src_rg),
            (wavefields, wf_rg),
        )
        for inp, req in zip(block, flags, strict=True)
    ]


def _propagator_setup_context(
    ctx: Any, inputs: tuple[Any, ...], output: list[torch.Tensor]
) -> None:
    (
        prop_name,
        grid_spacing,
        dt,
        nt,
        step_ratio,
        accuracy,
        pml_width,
        n_shots,
        storage_mode_str,
        storage_format,
        boundary,
        mpml,
        n_mechanisms,
        _max_vel_pinned,
        models_rg,
        src_rg,
        wf_rg,
        pml_profiles,
        models,
        source_amplitudes,
        sources_i,
        receivers_i,
        wavefields,
    ) = inputs
    n_wf, n_rec = len(wavefields), len(receivers_i)
    snapshots = output[n_wf + n_rec :]
    ctx.prop_name = prop_name
    ctx.meta = (
        prop_name,
        list(grid_spacing),
        float(dt),
        nt,
        int(step_ratio),
        int(accuracy),
        list(pml_width),
        n_shots,
        storage_mode_str,
        int(storage_format),
        list(boundary),
        bool(mpml),
        int(n_mechanisms),
        list(models_rg),
        list(src_rg),
        list(wf_rg),
    )
    ctx.counts = (
        len(pml_profiles),
        len(models),
        len(source_amplitudes),
        len(sources_i),
        len(receivers_i),
        n_wf,
        len(snapshots),
    )
    ctx.out_wf_shapes = tuple(tuple(output[i].shape) for i in range(n_wf))
    ctx.save_for_backward(
        *pml_profiles,
        *models,
        *source_amplitudes,
        *sources_i,
        *receivers_i,
        *wavefields,
        *snapshots,
    )


def _propagator_autograd_bwd(
    ctx: Any, grad_outputs: typing.Sequence[Optional[torch.Tensor]]
) -> tuple[Any, ...]:
    if torch.is_grad_enabled():
        raise DeepwaveRuntimeError(
            f"{ctx.prop_name}: second-order differentiation (create_graph=True) "
            "inside outer torch.compile is not yet supported on the compiled "
            'backend; run without outer torch.compile or pass backend="eager".'
        )
    (
        pml_profiles,
        models,
        source_amplitudes,
        sources_i,
        receivers_i,
        wavefields,
        snapshots,
    ) = unpack_blocks(ctx.saved_tensors, *ctx.counts)
    n_pml, n_m, n_sa, n_si, n_ri, n_wf, _ = ctx.counts
    nt, n_shots = ctx.meta[3], ctx.meta[7]
    models_rg, src_rg, wf_rg = ctx.meta[13], ctx.meta[14], ctx.meta[15]
    dtype, device = models[0].dtype, models[0].device

    g_wfs = [
        torch.zeros(ctx.out_wf_shapes[i], dtype=dtype, device=device)
        if grad_outputs[i] is None
        else grad_outputs[i]
        for i in range(n_wf)
    ]
    g_recs = [
        grad_outputs[n_wf + i]
        if grad_outputs[n_wf + i] is not None
        else (
            torch.zeros(
                (nt, n_shots, receivers_i[i].shape[1]), dtype=dtype, device=device
            )
            if (receivers_i[i].ndim == 2 and receivers_i[i].shape[1] > 0)
            else torch.empty(0, dtype=dtype, device=device)
        )
        for i in range(n_ri)
    ]
    bwd_out = _propagator_bwd_op(
        *ctx.meta,
        pml_profiles,
        models,
        source_amplitudes,
        sources_i,
        receivers_i,
        wavefields,
        snapshots,
        g_wfs,
        g_recs,
    )
    return (
        *([None] * 17),
        [None] * n_pml,
        [bwd_out[i] if models_rg[i] else None for i in range(n_m)],
        [bwd_out[n_m + i] if src_rg[i] else None for i in range(n_sa)],
        [None] * n_si,
        [None] * n_ri,
        [bwd_out[n_m + n_sa + i] if wf_rg[i] else None for i in range(n_wf)],
    )


_propagator_fwd_op.register_autograd(
    _propagator_autograd_bwd, setup_context=_propagator_setup_context
)


@compiler_disable
def _fallback_apply(function: Callable[..., Any], *args: Any) -> Any:
    return apply_autograd_function(function, *args)


def dispatch_compiled_custom_op(
    cfg: PropagatorConfig,
    pml_profiles: list[torch.Tensor],
    tensors: tuple[torch.Tensor, ...],
) -> tuple[torch.Tensor, ...]:
    """Route a compiled call through ``deepwave::propagator_fwd`` when possible."""
    storage_mode_str = str(cfg.storage_mode)
    if tensors[0].device.type == "cpu" and storage_mode_str == "cpu":
        storage_mode_str = "device"
    if (
        in_functorch_or_fwd_ad()
        or cfg.forward_callback is not None
        or cfg.backward_callback is not None
        or storage_mode_str not in ("device", "none")
        or cfg.pm_c_batched is not None
    ):
        return cast(
            "tuple[torch.Tensor, ...]",
            _fallback_apply(
                CompiledPropagatorForwardFunc.apply, cfg, pml_profiles, *tensors
            )[:-1],
        )

    spec = get_propagator_spec(cfg.spec_name)
    ndim = len(cfg.grid_spacing)
    n_wf = len(spec.wavefield_names_for(ndim, cfg.n_mechanisms))
    models, source_amplitudes, sources_i, receivers_i, wavefields = (
        spec.split_backend_args(ndim, tensors, n_wf)
    )
    grad_on = torch.is_grad_enabled()
    storage_format = (
        2
        if cfg.storage_dtype == torch.bfloat16
        else (1 if cfg.storage_compression else 0)
    )
    all_outs = _propagator_fwd_op(
        cfg.spec_name,
        list(cfg.grid_spacing),
        cfg.dt,
        cfg.nt,
        cfg.step_ratio,
        cfg.accuracy,
        list(cfg.pml_width),
        cfg.n_shots,
        storage_mode_str,
        storage_format,
        list(cfg.boundary),
        cfg.mpml,
        cfg.n_mechanisms,
        cfg.max_vel_pinned,
        [int(grad_on and m.requires_grad) for m in models],
        [int(grad_on and s.requires_grad) for s in source_amplitudes],
        [int(grad_on and w.requires_grad) for w in wavefields],
        pml_profiles,
        models,
        source_amplitudes,
        sources_i,
        receivers_i,
        wavefields,
    )
    return tuple(all_outs[: n_wf + len(receivers_i)])


# ---------------------------------------------------------------------------
# 3. deepwave.ops custom ops for torch.compile(fullgraph=True)
# ---------------------------------------------------------------------------


def _ops_call_func(
    op_kind: str,
    direction: str,
    grid_spacing: list[float],
    accuracy: int,
    pml_width: list[int],
    has_pml: bool,
    mpml: bool,
    ndim: int,
    bc_codes: list[int],
    op_id: int,
    pml_profiles: list[torch.Tensor],
    inputs: list[torch.Tensor],
) -> list[torch.Tensor]:
    from deepwave import ops

    if op_kind.startswith("apply_boundary:"):
        grid = op_kind.split(":", 1)[1]
        ctx = _SimpleCtx()
        if direction == "fwd":
            return list(
                ops._ApplyBoundaryFunc.forward(
                    ctx, bc_codes, accuracy, grid, op_id, *inputs
                )
            )
        ctx.bc_codes = bc_codes
        ctx.accuracy = accuracy
        ctx.op_id = op_id
        ctx.grid = grid
        with torch.no_grad():
            return list(ops._ApplyBoundaryFunc.backward(ctx, *inputs)[4:])

    spec = ops._SPATIAL_OPS.get(op_kind)
    if spec is None:
        raise DeepwaveRuntimeError(f"Unknown deepwave.ops op_kind {op_kind!r}.")
    if direction == "fwd":
        n_f = spec.n_fields_fn(ndim)
        outs, _ = spec.native_fwd(
            inputs[:n_f],
            pml_profiles,
            inputs[n_f:] if has_pml else [],
            grid_spacing,
            accuracy,
            pml_width,
            has_pml,
            mpml,
            ndim,
        )
        return list(outs)
    with torch.no_grad():
        return list(
            spec.native_bwd(
                inputs,
                pml_profiles,
                grid_spacing,
                accuracy,
                pml_width,
                has_pml,
                mpml,
                ndim,
            )
        )


@custom_op("deepwave::ops_spatial_fwd", mutates_args=())
def _ops_spatial_fwd_op(
    op_kind: str,
    grid_spacing: typing.Sequence[float],
    accuracy: int,
    pml_width: typing.Sequence[int],
    has_pml: bool,
    mpml: bool,
    ndim: int,
    bc_codes: typing.Sequence[int],
    op_id: int,
    pml_profiles: typing.Sequence[torch.Tensor],
    inputs: typing.Sequence[torch.Tensor],
) -> typing.List[torch.Tensor]:
    return _ops_call_func(
        op_kind,
        "fwd",
        list(grid_spacing),
        int(accuracy),
        list(pml_width),
        bool(has_pml),
        bool(mpml),
        int(ndim),
        list(bc_codes),
        int(op_id),
        [p.detach().contiguous() for p in pml_profiles],
        [t.detach().contiguous() for t in inputs],
    )


@register_fake(_ops_spatial_fwd_op)
def _ops_spatial_fwd_fake(
    op_kind: str,
    grid_spacing: typing.Sequence[float],
    accuracy: int,
    pml_width: typing.Sequence[int],
    has_pml: bool,
    mpml: bool,
    ndim: int,
    bc_codes: typing.Sequence[int],
    op_id: int,
    pml_profiles: typing.Sequence[torch.Tensor],
    inputs: typing.Sequence[torch.Tensor],
) -> typing.List[torch.Tensor]:
    del grid_spacing, accuracy, pml_width, mpml, bc_codes, op_id, pml_profiles
    if op_kind.startswith("apply_boundary:"):
        return [
            torch.empty_like(t, memory_format=torch.contiguous_format) for t in inputs
        ]
    from deepwave import ops

    spec = ops._SPATIAL_OPS.get(op_kind)
    if spec is None:
        raise DeepwaveRuntimeError(f"Unknown deepwave.ops op_kind {op_kind!r}.")
    return [
        torch.empty_like(inputs[0], memory_format=torch.contiguous_format)
        for _ in range(spec.n_outputs_fn(int(ndim), bool(has_pml)))
    ]


@custom_op("deepwave::ops_spatial_bwd", mutates_args=())
def _ops_spatial_bwd_op(
    op_kind: str,
    grid_spacing: typing.Sequence[float],
    accuracy: int,
    pml_width: typing.Sequence[int],
    has_pml: bool,
    mpml: bool,
    ndim: int,
    bc_codes: typing.Sequence[int],
    op_id: int,
    n_inputs: int,
    pml_profiles: typing.Sequence[torch.Tensor],
    grad_outputs: typing.Sequence[torch.Tensor],
) -> typing.List[torch.Tensor]:
    del n_inputs
    return _ops_call_func(
        op_kind,
        "bwd",
        list(grid_spacing),
        int(accuracy),
        list(pml_width),
        bool(has_pml),
        bool(mpml),
        int(ndim),
        list(bc_codes),
        int(op_id),
        [p.detach().contiguous() for p in pml_profiles],
        [g.detach().contiguous() for g in grad_outputs],
    )


@register_fake(_ops_spatial_bwd_op)
def _ops_spatial_bwd_fake(
    op_kind: str,
    grid_spacing: typing.Sequence[float],
    accuracy: int,
    pml_width: typing.Sequence[int],
    has_pml: bool,
    mpml: bool,
    ndim: int,
    bc_codes: typing.Sequence[int],
    op_id: int,
    n_inputs: int,
    pml_profiles: typing.Sequence[torch.Tensor],
    grad_outputs: typing.Sequence[torch.Tensor],
) -> typing.List[torch.Tensor]:
    del (
        op_kind,
        grid_spacing,
        accuracy,
        pml_width,
        has_pml,
        mpml,
        ndim,
        bc_codes,
        op_id,
        pml_profiles,
    )
    return [
        torch.empty_like(grad_outputs[0], memory_format=torch.contiguous_format)
        for _ in range(int(n_inputs))
    ]


def _save_ops_meta(
    ctx: Any,
    meta: tuple[Any, ...],
    pml_profiles: typing.Sequence[torch.Tensor],
    ref: torch.Tensor,
) -> None:
    op_kind, gs, acc, pw, has_pml, mpml, ndim, bc, op_id = meta
    ctx.meta = (
        op_kind,
        list(gs),
        int(acc),
        list(pw),
        bool(has_pml),
        bool(mpml),
        int(ndim),
        list(bc),
        int(op_id),
    )
    ctx.ref_shape, ctx.ref_dtype, ctx.ref_device = (
        tuple(ref.shape),
        ref.dtype,
        ref.device,
    )
    ctx.save_for_backward(*pml_profiles)


def _ops_spatial_bwd_setup(
    ctx: Any, inputs: tuple[Any, ...], output: list[torch.Tensor]
) -> None:
    _save_ops_meta(ctx, inputs[:9], inputs[10], output[0])


def _ops_spatial_bwd_autograd(
    ctx: Any, grad_outputs: typing.Sequence[Optional[torch.Tensor]]
) -> tuple[Any, ...]:
    g_in = [
        torch.zeros(ctx.ref_shape, dtype=ctx.ref_dtype, device=ctx.ref_device)
        if g is None
        else g
        for g in grad_outputs
    ]
    pml = list(ctx.saved_tensors)
    return (
        *([None] * 10),
        [None] * len(pml),
        _ops_spatial_fwd_op(*ctx.meta, pml, g_in),
    )


_ops_spatial_bwd_op.register_autograd(
    _ops_spatial_bwd_autograd, setup_context=_ops_spatial_bwd_setup
)


def _ops_spatial_fwd_setup(
    ctx: Any, inputs: tuple[Any, ...], output: list[torch.Tensor]
) -> None:
    _save_ops_meta(ctx, inputs[:9], inputs[9], output[0])
    ctx.n_inputs = len(inputs[10])


def _ops_spatial_fwd_autograd(
    ctx: Any, grad_outputs: typing.Sequence[Optional[torch.Tensor]]
) -> tuple[Any, ...]:
    g_outs = [
        torch.zeros(ctx.ref_shape, dtype=ctx.ref_dtype, device=ctx.ref_device)
        if g is None
        else g
        for g in grad_outputs
    ]
    pml = list(ctx.saved_tensors)
    if torch.is_grad_enabled():
        from deepwave import ops

        op_kind, gs, acc, pw, has_pml, mpml, ndim, bc, _op_id = ctx.meta

        def _fwd_fn(xs: list[torch.Tensor]) -> tuple[torch.Tensor, ...]:
            if op_kind.startswith("apply_boundary:"):
                grid = op_kind.split(":", 1)[1]
                return ops._apply_bc_eager_multi(xs, bc, acc, grid)
            return ops._SPATIAL_OPS[op_kind].eager_flat(
                xs, gs, acc, pw, pml if has_pml else None, has_pml, mpml, ndim
            )

        g_in = list(
            ops._differentiable_linear_backward(
                _fwd_fn, [g_outs[0]] * ctx.n_inputs, g_outs
            )
        )
    else:
        g_in = _ops_spatial_bwd_op(*ctx.meta, ctx.n_inputs, pml, g_outs)
    return (*([None] * 9), [None] * len(pml), g_in)


_ops_spatial_fwd_op.register_autograd(
    _ops_spatial_fwd_autograd, setup_context=_ops_spatial_fwd_setup
)


def _check_survey_bounds(field: torch.Tensor, flat_loc: torch.Tensor) -> None:
    if flat_loc.numel() > 0:
        shot_numel = math.prod(int(s) for s in field.shape[1:])
        if bool((flat_loc >= shot_numel).any().item()):
            from deepwave._exceptions import DeepwaveValueError

            raise DeepwaveValueError(
                f"locations contain out-of-bounds index >= {shot_numel}."
            )


@custom_op("deepwave::ops_scatter_add", mutates_args=())
def _ops_scatter_add_op(
    field: torch.Tensor, amplitudes: torch.Tensor, flat_loc: torch.Tensor, scale: float
) -> torch.Tensor:
    from deepwave import ops
    from deepwave._engine import native

    _check_survey_bounds(field, flat_loc)
    out = field.detach().contiguous().clone()
    if flat_loc.numel() > 0 and out.numel() > 0:
        ops._native_scatter_or_gather(
            native.DW_OP_SCATTER_ADD,
            out,
            amplitudes.detach().contiguous(),
            flat_loc.detach(),
            float(scale),
        )
    return out


@register_fake(_ops_scatter_add_op)
def _ops_scatter_add_fake(
    field: torch.Tensor, amplitudes: torch.Tensor, flat_loc: torch.Tensor, scale: float
) -> torch.Tensor:
    del amplitudes, flat_loc, scale
    return torch.empty_like(field, memory_format=torch.contiguous_format)


@custom_op("deepwave::ops_gather", mutates_args=())
def _ops_gather_op(
    field: torch.Tensor, flat_loc: torch.Tensor, scale: float
) -> torch.Tensor:
    from deepwave import ops
    from deepwave._engine import native

    _check_survey_bounds(field, flat_loc)
    out = torch.zeros(flat_loc.shape, dtype=field.dtype, device=field.device)
    if flat_loc.numel() > 0 and field.numel() > 0:
        ops._native_scatter_or_gather(
            native.DW_OP_GATHER,
            field.detach().contiguous(),
            out,
            flat_loc.detach(),
            float(scale),
        )
    return out


@register_fake(_ops_gather_op)
def _ops_gather_fake(
    field: torch.Tensor, flat_loc: torch.Tensor, scale: float
) -> torch.Tensor:
    del scale
    return torch.empty(flat_loc.shape, dtype=field.dtype, device=field.device)


def _ops_scatter_setup(ctx: Any, inputs: tuple[Any, ...], output: torch.Tensor) -> None:
    del output
    ctx.scale = float(inputs[3])
    ctx.save_for_backward(inputs[2])


def _ops_scatter_bwd(ctx: Any, grad_out: torch.Tensor) -> tuple[Any, ...]:
    (flat_loc,) = ctx.saved_tensors
    return grad_out, _ops_gather_op(grad_out, flat_loc, ctx.scale), None, None


_ops_scatter_add_op.register_autograd(
    _ops_scatter_bwd, setup_context=_ops_scatter_setup
)


def _ops_gather_setup(ctx: Any, inputs: tuple[Any, ...], output: torch.Tensor) -> None:
    del output
    ctx.field_shape, ctx.scale = tuple(inputs[0].shape), float(inputs[2])
    ctx.save_for_backward(inputs[1])


def _ops_gather_bwd(ctx: Any, grad_out: torch.Tensor) -> tuple[Any, ...]:
    (flat_loc,) = ctx.saved_tensors
    zeros = torch.zeros(ctx.field_shape, dtype=grad_out.dtype, device=grad_out.device)
    return _ops_scatter_add_op(zeros, grad_out, flat_loc, ctx.scale), None, None


_ops_gather_op.register_autograd(_ops_gather_bwd, setup_context=_ops_gather_setup)
