"""Unified autograd, vmap, JVP, and Born-HVP bridge for all 10 propagators."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any, cast

import torch
import torch._C._functorch as _functorch

from deepwave._engine import native
from deepwave._engine.runtime import (
    BackendState,
    ForwardSavedState,
    _is_second_order_call,
    _no_second_order_message,
    allocate_model_gradients,
    any_level_requires_grad,
    apply_autograd_function,
    make_vmap_carrier,
    pop_grad_hints,
    push_grad_hints,
    read_saved_tensors,
    resolve_storage_mode,
    run_backward_core,
    run_backward_vmap_aware,
    run_forward_engine,
    saved_state_ndim,
    unpack_blocks,
    unsupported_jvp,
    vmap_backward_cotangent_loop,
    vmap_backward_empty_outputs,
    vmap_flatten_model,
    vmap_flatten_models_for_backward,
    vmap_flatten_shot_tensor,
    vmap_flatten_time_channel,
    vmap_unflatten_backward_outputs,
    vmap_unflatten_shot_tensor,
    vmap_unflatten_time_channel,
)
from deepwave._engine.spec import (
    CoreFamily,
    PropagatorConfig,
    PropagatorSpec,
    get_propagator_spec,
)
from deepwave._engine.validation import (
    _base_level_dispatch,
    _torch_is_compiling,
    apply_autograd,
    compiler_disable,
    once_differentiable,
    unwrap_functorch,
)
from deepwave._exceptions import (
    DeepwaveNotImplementedError,
    DeepwaveRuntimeError,
    warn_at_user_call,
)
from deepwave._storage import StorageManager
from deepwave._storage import StorageMode as StorageModeEnum

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from deepwave.types import StorageMode

_N_FWD_LEAD = 2
_N_BWD_LEAD = 9


def _core1_aux_and_swap(
    *, is_born: bool, ndim: int, is_bwd: bool, sc_only: bool
) -> tuple[
    Callable[[list[torch.Tensor], int], list[torch.Tensor]],
    Callable[[BackendState], None],
]:
    sc = 2 + 2 * ndim
    dual = is_born and not sc_only
    n_pml_aux = 2 * ndim if is_bwd else ndim

    def make_aux(wavefields: list[torch.Tensor], dim: int) -> list[torch.Tensor]:
        del dim
        aux = [torch.zeros_like(wavefields[2 + i]) for i in range(n_pml_aux)]
        if dual:
            aux.extend(
                torch.zeros_like(wavefields[sc + 2 + i]) for i in range(n_pml_aux)
            )
        return aux

    def swap(state: BackendState) -> None:
        w, a = state.wavefields, state.aux_wavefields
        w[0], w[1] = w[1], w[0]
        w[2 : 2 + n_pml_aux], a[:n_pml_aux] = a[:n_pml_aux], w[2 : 2 + n_pml_aux]
        if dual:
            w[sc], w[sc + 1] = w[sc + 1], w[sc]
            w[sc + 2 : sc + 2 + n_pml_aux], a[n_pml_aux:] = (
                a[n_pml_aux:],
                w[sc + 2 : sc + 2 + n_pml_aux],
            )

    return make_aux, swap


def _make_zero_wf_fn(
    spec: PropagatorSpec, cfg: PropagatorConfig, *, sc_only: bool = False
) -> Callable[..., None]:
    base = spec.zero_wavefields
    if base is None:
        raise DeepwaveRuntimeError(
            f"{spec.name}: PropagatorSpec.zero_wavefields is not configured."
        )

    def _zero(
        wavefields: list[torch.Tensor],
        ndim: int,
        fd_pad: int,
        fd_pad_list: list[int],
        pml_width: list[int],
    ) -> None:
        base(
            wavefields,
            ndim,
            fd_pad,
            fd_pad_list,
            pml_width,
            mpml=cfg.mpml,
            n_mechanisms=cfg.n_mechanisms,
            sc_only=sc_only,
        )

    return _zero


def _pm_names(ndim: int) -> list[str]:
    axes = ("z", "y", "x")[-ndim:]
    return [f"c_{axes[i]}{axes[j]}" for i in range(ndim) for j in range(ndim)]


def _make_raw_forward_reader(
    spec: PropagatorSpec,
    raw_mgr: StorageManager,
    ndim: int,
    step_ratio: int,
    callback_frequency: int,
) -> Callable[[int], dict[str, torch.Tensor] | None]:
    wf0_name = spec.wavefield_names(ndim)[0]
    raw_is_full = (
        raw_mgr.storage_mode == StorageModeEnum.DEVICE and raw_mgr.storage_format == 0
    )
    raw_is_stored = raw_mgr.storage_mode != StorageModeEnum.NONE

    def _read(step: int) -> dict[str, torch.Tensor] | None:
        if not raw_is_stored:
            return None
        store_1a = raw_mgr.storages[0].store_1a
        step_slot = step // (
            step_ratio // getattr(callback_frequency, "user_step_ratio", step_ratio)
        )
        if raw_is_full:
            raw = store_1a[step_slot]
        elif store_1a.ndim == ndim + 2:
            raw = store_1a[step_slot & 1]
        else:
            raw = store_1a
        return {wf0_name: raw}

    return _read


def _model_tangent_in_pml(
    dmodel: torch.Tensor, pml_width: Sequence[int], accuracy: int, ndim: int
) -> bool:
    fd_pad = accuracy // 2
    shape = dmodel.shape[-ndim:]
    interior: list[Any] = [slice(None)] * (dmodel.ndim - ndim)
    for i in range(ndim):
        lo = fd_pad + int(pml_width[2 * i])
        hi = shape[i] - fd_pad - int(pml_width[2 * i + 1])
        interior.append(slice(lo, max(lo, hi)))
    edge = dmodel.clone()
    edge[tuple(interior)] = 0
    return bool(edge.ne(0).any())


def slice_born_sc_only(
    sc_only: bool,
    *,
    models_rg: Sequence[bool],
    sources_i: Sequence[torch.Tensor],
    receivers_i: Sequence[torch.Tensor],
    source_amplitudes: Sequence[torch.Tensor],
    source_amplitudes_rg: Sequence[bool],
    grad_wavefields: Sequence[torch.Tensor],
    grad_receivers: Sequence[torch.Tensor],
    expand_mask: Sequence[bool] | None,
) -> tuple[
    list[torch.Tensor],
    list[torch.Tensor],
    list[torch.Tensor],
    list[torch.Tensor],
    list[torch.Tensor],
    list[bool],
    list[bool],
    Sequence[bool] | None,
]:
    """Slice Born backward inputs to the scattered half when ``sc_only`` is active."""
    if not sc_only:
        return (
            list(grad_wavefields),
            list(grad_receivers),
            list(sources_i),
            list(receivers_i),
            list(source_amplitudes),
            list(source_amplitudes_rg),
            list(models_rg),
            expand_mask,
        )
    nmh = len(models_rg) // 2
    nsh = len(sources_i) // 2
    nrh = len(receivers_i) // 2
    nwh = len(grad_wavefields) // 2
    return (
        list(grad_wavefields[nwh:]),
        list(grad_receivers[nrh:]),
        list(sources_i[nsh:]),
        list(receivers_i[nrh:]),
        list(source_amplitudes[nsh:]),
        list(source_amplitudes_rg[nsh:]),
        [False] * nmh + list(models_rg[nmh:]),
        expand_mask[nwh:] if expand_mask is not None else None,
    )


def reassemble_born_grads(
    sc_only: bool,
    bwd_out: Sequence[torch.Tensor | None],
    *,
    n_m: int,
    n_s: int,
    n_wf: int,
) -> tuple[
    list[torch.Tensor | None],
    list[torch.Tensor | None],
    list[torch.Tensor | None],
]:
    """Split backward outputs into ``(grad_models, grad_sources, grad_wfs)``."""
    if sc_only:
        nmh, nsh, nwh = n_m // 2, n_s // 2, n_wf // 2
        return (
            [*([None] * nmh), *bwd_out[nmh:n_m]],
            [*([None] * nsh), *bwd_out[n_m : n_m + nsh]],
            [*([None] * nwh), *bwd_out[n_m + nsh :]],
        )
    return (
        list(bwd_out[:n_m]),
        list(bwd_out[n_m : n_m + n_s]),
        list(bwd_out[n_m + n_s :]),
    )


def run_compiled_backward_direct(
    cfg: PropagatorConfig,
    spec: PropagatorSpec,
    *,
    pml_profiles: list[torch.Tensor],
    models: list[torch.Tensor],
    sources_i: list[torch.Tensor],
    receivers_i: list[torch.Tensor],
    source_amplitudes: list[torch.Tensor],
    grad_wavefields: list[torch.Tensor],
    grad_receivers: list[torch.Tensor],
    source_amplitudes_requires_grad: list[bool],
    storage_manager: StorageManager,
    raw_storage_manager: StorageManager | None = None,
    store_raw_forward: bool = False,
    pm_c: list[torch.Tensor] | None = None,
    pm_c_requires_grad: Sequence[bool] | None = None,
    sc_only: bool = False,
    expand_wf_mask: Sequence[bool] | None = None,
) -> tuple[torch.Tensor, ...]:
    """Execute one compiled backward pass for any of the 10 propagators."""
    from deepwave._engine.storage_plan import plan_pml_slabs_for_cfg

    ndim = len(cfg.grid_spacing)
    model_shape = tuple(int(s) for s in models[0].shape[-ndim:])
    pml_slab = plan_pml_slabs_for_cfg(spec, cfg, ndim, model_shape)
    make_aux, swap = (
        _core1_aux_and_swap(
            is_born=spec.is_born, ndim=ndim, is_bwd=True, sc_only=sc_only
        )
        if spec.core == CoreFamily.SCALAR
        else (None, None)
    )
    direction = native.DW_BWD_SC if sc_only else native.DW_BWD

    grad_pm_c = grad_pm_tmp = None
    extra_models = extra_grad_models = exclude_names = None
    if pm_c is not None and cfg.pm_c_batched is not None:
        if (
            pm_c_requires_grad is not None
            and len(pm_c_requires_grad) == len(pm_c)
            and not torch.is_grad_enabled()
        ):
            pm_c = [
                t if (t.requires_grad or not req) else t.detach().requires_grad_(True)
                for t, req in zip(pm_c, pm_c_requires_grad, strict=True)
            ]
        ref = models[0]
        grad_pm_c, grad_pm_tmp = allocate_model_gradients(
            pm_c,
            [bool(cfg.pm_c_batched)] * len(pm_c),
            cfg.n_shots,
            ref.is_cuda,
            storage_manager.storage_mode,
            ref.device,
            ref.dtype,
            requires_grad_flags=pm_c_requires_grad,
        )
        pm_names = _pm_names(ndim)
        extra_models = dict(zip(pm_names, pm_c, strict=True))
        extra_grad_models = dict(zip(pm_names, grad_pm_c, strict=True))
        exclude_names = ("lamb", "mu")

    def make_call(state: BackendState, step: int, step_nt: int) -> int:
        return native.execute_propagator(
            state,
            step,
            step_nt,
            direction=direction,
            is_mpml=cfg.mpml,
            n_mechanisms=cfg.n_mechanisms,
            raw_storage_manager=raw_storage_manager,
            store_raw_forward=store_raw_forward,
            pm_c=pm_c,
            grad_pm_c=grad_pm_c,
            grad_pm_tmp=grad_pm_tmp,
        )

    all_wf = spec.wavefield_names_for(ndim, cfg.n_mechanisms)
    if sc_only:
        half = len(all_wf) // 2
        wf_names: list[str] | None = all_wf[half:]
    else:
        wf_names = all_wf if cfg.n_mechanisms > 1 else None

    fwd_reader = (
        _make_raw_forward_reader(
            spec, raw_storage_manager, ndim, cfg.step_ratio, cfg.callback_frequency
        )
        if (store_raw_forward and raw_storage_manager is not None)
        else None
    )

    state = run_backward_core(
        spec,
        models=models,
        sources_i=sources_i,
        receivers_i=receivers_i,
        source_amplitudes=source_amplitudes,
        pml_profiles=pml_profiles,
        grad_wavefields=grad_wavefields,
        grad_receivers=grad_receivers,
        grid_spacing=list(cfg.grid_spacing),
        dt=cfg.dt,
        nt=cfg.nt,
        n_shots=cfg.n_shots,
        step_ratio=cfg.step_ratio,
        accuracy=cfg.accuracy,
        pml_width=list(cfg.pml_width),
        source_amplitudes_requires_grad=source_amplitudes_requires_grad,
        storage_manager=storage_manager,
        backward_callback=cfg.backward_callback,
        callback_frequency=cfg.callback_frequency,
        grad_model_batched=lambda m, d: spec.get_grad_model_batched(
            m, d, cfg.n_mechanisms
        ),
        make_aux_wavefields=make_aux,
        zero_wavefields=_make_zero_wf_fn(spec, cfg, sc_only=sc_only),
        make_call=make_call,
        swap=swap,
        wavefield_names=wf_names,
        boundary=list(cfg.boundary),
        forward_wavefields=fwd_reader,
        extra_grad_scratch=grad_pm_tmp,
        extra_models=extra_models,
        exclude_model_names=exclude_names,
        extra_grad_models=extra_grad_models,
        exclude_grad_model_names=exclude_names,
        pml_slab=pml_slab,
    )
    eff_wf_names = wf_names if wf_names is not None else spec.wavefield_names(ndim)
    if pml_slab is not None and expand_wf_mask is not None:
        out_wfs = tuple(
            pml_slab.expand_if_needed(w[state.output_slice_for(w)], wf_name, bool(exp))
            for wf_name, w, exp in zip(
                eff_wf_names, state.wavefields, expand_wf_mask, strict=True
            )
        )
    else:
        out_wfs = tuple(w[state.output_slice_for(w)] for w in state.wavefields)
    base_out = (
        *state.grad_models,
        *state.grad_sources,
        *out_wfs,
    )
    return (*base_out, *grad_pm_c) if grad_pm_c is not None else base_out


def _born_forward_jvp(
    ctx: Any, tangents: tuple[Any, ...]
) -> tuple[torch.Tensor | None, ...]:
    """Forward-mode derivative (JVP) via Born for scalar, acoustic, and elastic."""
    cfg: PropagatorConfig = ctx.cfg
    spec: PropagatorSpec = ctx.spec
    if spec.born_spec_name is None:
        raise DeepwaveRuntimeError(f"{spec.name}: no Born propagator for JVP.")
    if cfg.pm_c_batched is not None:
        raise DeepwaveNotImplementedError(
            'elastic(surface_method="pm"): forward-mode differentiation '
            "(torch.func.jvp / torch.autograd.forward_ad) is not implemented "
            "on the compiled PM kernel because the compiled Born kernel uses "
            "the isotropic IVM stress update. Re-run with "
            'backend="eager" to differentiate through the PM constitutive '
            "matrix with native autograd."
        )
    try:
        depth = _functorch.get_dynamic_layer_stack_depth()
    except (ImportError, AttributeError):
        depth = 0
    if depth > 1:
        raise DeepwaveNotImplementedError(
            f"{spec.name}: the fast-backend forward-mode (jvp) rule "
            "supports a single torch.func.jvp (or torch.autograd.forward_ad) "
            "level, not nested/composed torch.func transforms. Re-run with "
            'backend="eager" to compose transforms through native '
            "autograd (slower)."
        )

    ndim = len(cfg.grid_spacing)
    n_m, n_s = spec.n_models(ndim), spec.n_source_types(ndim)
    n_r, n_wf = spec.n_receiver_types(ndim), spec.n_wavefields(ndim)

    saved = [unwrap_functorch(t) for t in ctx.saved_tensors]
    models, source_amplitudes, sources_i, receivers_i, wavefields = unpack_blocks(
        saved, n_m, n_s, n_s, n_r, n_wf
    )
    pml_profiles = saved[n_m + 2 * n_s + n_r + n_wf :]

    t_body = tangents[_N_FWD_LEAD:]
    model_t, src_t, _, _, wf_t = unpack_blocks(t_body, n_m, n_s, n_s, n_r, n_wf)

    with _base_level_dispatch(), torch.no_grad():
        dm = [
            unwrap_functorch(d) if d is not None else torch.zeros_like(m)
            for d, m in zip(model_t, models, strict=True)
        ]
        ds = [
            unwrap_functorch(d) if d is not None else torch.zeros_like(s)
            for d, s in zip(src_t, source_amplitudes, strict=True)
        ]
        dw = [
            unwrap_functorch(d) if d is not None else torch.zeros_like(w)
            for d, w in zip(wf_t, wavefields, strict=True)
        ]
        if not cfg.max_vel_pinned and any(
            _model_tangent_in_pml(d, cfg.pml_width, cfg.accuracy, ndim) for d in dm
        ):
            warn_at_user_call(
                f"torch.func.jvp of {spec.name}: a model tangent is non-zero "
                "inside the PML, where the PML profile depends on the model "
                "through the maximum wave speed inferred from it and the "
                "Born-based forward-mode derivative does not linearise that "
                "dependence, so the returned tangent is inexact there; pass "
                "max_vel= to pin the profiles, or set pml_width=0, if you need "
                f"an exact tangent everywhere (see the {spec.born_spec_name} "
                "PML caveat).",
                UserWarning,
                2,
            )

        empty_rcv = [
            torch.empty(0, dtype=r.dtype, device=r.device) for r in receivers_i
        ]
        born_cfg = dataclasses.replace(
            cfg,
            spec_name=spec.born_spec_name,
            storage_mode="none",
            storage_path=".",
            storage_compression=False,
            forward_callback=None,
            backward_callback=None,
            callback_frequency=1,
            backward_callback_needs_forward_wavefield=False,
            allow_compact_pml=(
                cfg.allow_compact_pml
                and cfg.forward_callback is None
                and cfg.backward_callback is None
            ),
            pm_c_batched=None,
        )
        born_tensors = tuple(
            t.detach()
            for t in (
                *models,
                *dm,
                *source_amplitudes,
                *ds,
                *sources_i,
                *sources_i,
                *empty_rcv,
                *receivers_i,
                *wavefields,
                *dw,
            )
        )
        pushed = push_grad_hints(())
        try:
            born_out = CompiledPropagatorForwardFunc.forward(
                born_cfg, list(pml_profiles), *born_tensors
            )
        finally:
            if pushed:
                pop_grad_hints()

    return (
        *born_out[n_wf : 2 * n_wf],
        *born_out[2 * n_wf + n_r : 2 * n_wf + 2 * n_r],
        None,
    )


class CompiledPropagatorForwardFunc(torch.autograd.Function):
    """Unified compiled forward/backward/vmap/jvp Function for all 10 propagators."""

    @staticmethod
    @compiler_disable
    def forward(
        cfg: PropagatorConfig,
        pml_profiles: list[torch.Tensor],
        *tensors: torch.Tensor,
    ) -> tuple[Any, ...]:
        spec = get_propagator_spec(cfg.spec_name)
        ndim = len(cfg.grid_spacing)
        n_pm = ndim * ndim if cfg.pm_c_batched is not None else 0
        if n_pm > 0:
            engine_args = tensors[:-n_pm]
            pm_list = [t.contiguous() for t in tensors[-n_pm:]]
            pm_c: list[torch.Tensor] | None = pm_list
            extra_models: dict[str, torch.Tensor] | None = dict(
                zip(_pm_names(ndim), pm_list, strict=True)
            )
            exclude_names: tuple[str, ...] | None = ("lamb", "mu")
        else:
            engine_args, pm_c, extra_models, exclude_names = tensors, None, None, None

        store_raw_forward = bool(
            spec.has_forward_wavefield
            and cfg.backward_callback is not None
            and cfg.backward_callback_needs_forward_wavefield
        )
        raw_mgr: StorageManager | None = None
        if store_raw_forward:
            ref = engine_args[0]
            raw_mgr = StorageManager(
                tuple(ref.shape[-ndim:]),
                ref.dtype,
                cfg.n_shots,
                cfg.nt,
                cfg.step_ratio,
                resolve_storage_mode(cfg.storage_mode, ref.device),
                cfg.storage_compression,
                cfg.storage_path,
                ref.device,
                ref.is_cuda,
                storage_dtype=cfg.storage_dtype,
            )
            raw_mgr.allocate(True)

        make_aux, swap = (
            _core1_aux_and_swap(
                is_born=spec.is_born, ndim=ndim, is_bwd=False, sc_only=False
            )
            if spec.core == CoreFamily.SCALAR
            else (None, None)
        )

        def make_call(state: BackendState, step: int, step_nt: int) -> int:
            return native.execute_propagator(
                state,
                step,
                step_nt,
                direction=native.DW_FWD,
                is_mpml=cfg.mpml,
                n_mechanisms=cfg.n_mechanisms,
                raw_storage_manager=raw_mgr,
                store_raw_forward=store_raw_forward,
                pm_c=pm_c,
            )

        outputs, saved_state = run_forward_engine(
            spec,
            pml_profiles=[unwrap_functorch(p) for p in pml_profiles],
            grid_spacing=list(cfg.grid_spacing),
            dt=cfg.dt,
            nt=cfg.nt,
            step_ratio=cfg.step_ratio,
            accuracy=cfg.accuracy,
            pml_width=list(cfg.pml_width),
            n_shots=cfg.n_shots,
            forward_callback=cfg.forward_callback,
            backward_callback=cfg.backward_callback,
            callback_frequency=cfg.callback_frequency,
            storage_mode_str=cfg.storage_mode,
            storage_path=cfg.storage_path,
            storage_compression=cfg.storage_compression,
            storage_dtype=cfg.storage_dtype,
            args=engine_args,
            storage_flags=lambda m, d: spec.get_storage_slot_flags(
                m, d, cfg.n_mechanisms
            ),
            zero_wavefields=_make_zero_wf_fn(spec, cfg),
            make_call=make_call,
            make_aux_wavefields=make_aux,
            swap=swap,
            boundary=list(cfg.boundary),
            raw_forward_storage_manager=raw_mgr,
            store_raw_forward=store_raw_forward,
            wavefield_names_override=(
                spec.wavefield_names_for(ndim, cfg.n_mechanisms)
                if cfg.n_mechanisms > 1
                else None
            ),
            extra_models=extra_models,
            exclude_model_names=exclude_names,
            is_mpml=cfg.mpml,
            is_pm=pm_c is not None,
            allow_compact_pml=cfg.allow_compact_pml,
            user_models_requiring_grad=cfg.user_models_requiring_grad,
        )
        return (*outputs, saved_state)

    @staticmethod
    def setup_context(
        ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]
    ) -> None:
        cfg: PropagatorConfig = inputs[0]
        pml_profiles = list(inputs[1])
        spec = get_propagator_spec(cfg.spec_name)
        state: ForwardSavedState = output[-1]
        ndim = len(cfg.grid_spacing)
        n_pm = ndim * ndim if cfg.pm_c_batched is not None else 0
        n_wf = len(spec.wavefield_names_for(ndim, cfg.n_mechanisms))

        ctx.cfg, ctx.spec = cfg, spec
        pm_c = list(inputs[-n_pm:]) if n_pm > 0 else []
        ctx.n_pm = n_pm
        if n_pm > 0:
            pm_c_rg: list[bool] | None = [
                bool(t.requires_grad or r)
                for t, r in zip(
                    pm_c,
                    state.extra_models_requires_grad or [False] * n_pm,
                    strict=True,
                )
            ]
        else:
            pm_c_rg = None
        ctx.pm_c_requires_grad = pm_c_rg
        ctx.set_materialize_grads(False)

        models, source_amplitudes, sources_i, receivers_i, wavefields = (
            spec.split_backend_args(
                ndim, inputs[_N_FWD_LEAD : len(inputs) - n_pm], n_wf
            )
        )
        if state.needs_backward:
            ctx.vmap_carrier = make_vmap_carrier(
                (
                    *models,
                    *source_amplitudes,
                    *sources_i,
                    *receivers_i,
                    *wavefields,
                    *pm_c,
                ),
                models[0].device,
            )

            def _saveable(t: torch.Tensor) -> torch.Tensor:
                return t.clone() if t.is_inference() else t

            storage_shell, storage_tensors = state.storage_manager.shell_and_tensors()
            storage_shell.pm_c_requires_grad = pm_c_rg
            if state.raw_forward_storage_manager is not None:
                raw_storage_shell, raw_storage_tensors = (
                    state.raw_forward_storage_manager.shell_and_tensors()
                )
            else:
                raw_storage_shell, raw_storage_tensors = None, ()
            ctx.n_storage_tensors = len(storage_tensors)
            ctx.n_raw_storage_tensors = len(raw_storage_tensors)

            ctx.save_for_backward(
                *(_saveable(t) for t in models),
                *(_saveable(t) for t in sources_i),
                *(_saveable(t) for t in receivers_i),
                *(_saveable(t) for t in source_amplitudes),
                *(
                    (_saveable(t) for t in wavefields)
                    if spec.born_spec_name is not None
                    else ()
                ),
                *(_saveable(t) for t in pml_profiles),
                *(_saveable(t) for t in pm_c),
                *(_saveable(t) for t in storage_tensors),
                *(_saveable(t) for t in raw_storage_tensors),
            )
            ctx.grid_spacing = list(cfg.grid_spacing)
            ctx.dt, ctx.nt, ctx.n_shots = cfg.dt, cfg.nt, cfg.n_shots
            ctx.step_ratio, ctx.accuracy = cfg.step_ratio, cfg.accuracy
            ctx.pml_width = list(cfg.pml_width)
            ctx.source_amplitudes_requires_grad = state.source_amplitudes_requires_grad
            ctx.models_requires_grad = state.models_requires_grad
            ctx.wavefields_requires_grad = state.wavefields_requires_grad
            ctx.input_wf_expand_mask = state.input_wf_expand_mask
            ctx.input_wf_shapes = tuple(
                tuple(int(s) for s in w.shape) for w in wavefields
            )
            ctx.backward_callback = state.backward_callback
            ctx.callback_frequency = state.callback_frequency
            ctx.storage_manager = storage_shell
            ctx.raw_forward_storage_manager = raw_storage_shell
            ctx.store_raw_forward = state.store_raw_forward

        if spec.born_spec_name is not None:
            ctx.save_for_forward(
                *models,
                *source_amplitudes,
                *sources_i,
                *receivers_i,
                *wavefields,
                *pml_profiles,
            )

        if spec.is_born:
            nmh, nsh, nwh = (
                len(models) // 2,
                len(source_amplitudes) // 2,
                len(wavefields) // 2,
            )
            ctx.non_sc = (
                any(any_level_requires_grad(m) for m in models[:nmh])
                or any(any_level_requires_grad(s) for s in source_amplitudes[:nsh])
                or any(any_level_requires_grad(w) for w in wavefields[:nwh])
                or any(state.models_requires_grad[:nmh])
                or any(state.source_amplitudes_requires_grad[:nsh])
                or any(state.wavefields_requires_grad[:nwh])
            )

    @staticmethod
    def jvp(ctx: Any, *tangents: Any) -> tuple[torch.Tensor | None, ...]:
        if ctx.spec.born_spec_name is None:
            return unsupported_jvp(ctx, *tangents)
        return _born_forward_jvp(ctx, tangents)

    @staticmethod
    def vmap(  # pyright: ignore[reportIncompatibleMethodOverride]
        info: Any,
        in_dims: Any,
        cfg: PropagatorConfig,
        pml_profiles: list[torch.Tensor],
        *tensors: torch.Tensor,
    ) -> tuple[Any, Any]:
        spec = get_propagator_spec(cfg.spec_name)
        batch_size = int(info.batch_size)
        if any(_functorch.is_batchedtensor(p) for p in pml_profiles):
            raise DeepwaveNotImplementedError(
                f"{spec.name}: vmap over PML profiles is not supported on the "
                'compiled backend; use backend="eager".'
            )
        if cfg.forward_callback is not None or cfg.backward_callback is not None:
            raise DeepwaveNotImplementedError(
                f"{spec.name}: forward_callback and backward_callback are not "
                "supported inside torch.func.vmap on the compiled backend."
            )
        if cfg.pm_c_batched is not None:
            raise DeepwaveNotImplementedError(
                f'{spec.name}: surface_method="pm" is not supported inside '
                'torch.func.vmap on the compiled backend; use backend="eager".'
            )

        ndim = len(cfg.grid_spacing)
        n_m, n_s = spec.n_models(ndim), spec.n_source_types(ndim)
        n_r = spec.n_receiver_types(ndim)
        n_wf = len(spec.wavefield_names_for(ndim, cfg.n_mechanisms))
        n_shots = cfg.n_shots
        counts = (n_m, n_s, n_s, n_r, n_wf)
        models, src_amps, sources_i, receivers_i, wavefields = unpack_blocks(
            tensors, *counts
        )
        m_dims, sa_dims, si_dims, ri_dims, wf_dims = unpack_blocks(
            in_dims[_N_FWD_LEAD:], *counts
        )

        # Route batch_size == 0 through apply() as well so PyTorch attaches a
        # real autograd grad_fn (making vmap forward+backward work cleanly on
        # empty batches); run_forward_engine sees n_shots == 0 and skips kernels.
        flat_out = cast(
            "tuple[Any, ...]",
            apply_autograd(
                CompiledPropagatorForwardFunc,
                dataclasses.replace(cfg, n_shots=batch_size * n_shots),
                pml_profiles,
                *(
                    vmap_flatten_model(
                        m, d, batch_size, n_shots, ndim, spec.name, i, cfg.n_mechanisms
                    )[0]
                    for i, (m, d) in enumerate(zip(models, m_dims, strict=True))
                ),
                *(
                    vmap_flatten_time_channel(a, d, batch_size, n_shots)
                    for a, d in zip(src_amps, sa_dims, strict=True)
                ),
                *(
                    vmap_flatten_shot_tensor(s, d, batch_size, n_shots)
                    for s, d in zip(sources_i, si_dims, strict=True)
                ),
                *(
                    vmap_flatten_shot_tensor(r, d, batch_size, n_shots)
                    for r, d in zip(receivers_i, ri_dims, strict=True)
                ),
                *(
                    vmap_flatten_shot_tensor(w, d, batch_size, n_shots)
                    for w, d in zip(wavefields, wf_dims, strict=True)
                ),
            ),
        )
        wfs_pairs = [
            vmap_unflatten_shot_tensor(w, batch_size, n_shots) for w in flat_out[:n_wf]
        ]
        rec_pairs = [
            vmap_unflatten_time_channel(r, batch_size, n_shots)
            for r in flat_out[n_wf : n_wf + n_r]
        ]
        return (
            (*(t for t, _ in wfs_pairs), *(t for t, _ in rec_pairs), flat_out[-1]),
            (*(d for _, d in wfs_pairs), *(d for _, d in rec_pairs), None),
        )

    @staticmethod
    def backward(ctx: Any, *args: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        cfg: PropagatorConfig = ctx.cfg
        spec: PropagatorSpec = ctx.spec
        ndim = saved_state_ndim(ctx, spec.name)
        n_m, n_s = spec.n_models(ndim), spec.n_source_types(ndim)
        n_r = spec.n_receiver_types(ndim)
        n_wf = len(spec.wavefield_names_for(ndim, cfg.n_mechanisms))

        args = args[:-1]  # Drop ForwardSavedState grad slot.
        saved = list(read_saved_tensors(ctx))
        n_raw_st = int(getattr(ctx, "n_raw_storage_tensors", 0))
        n_st = int(getattr(ctx, "n_storage_tensors", 0))
        raw_st_tensors: list[torch.Tensor] = saved[-n_raw_st:] if n_raw_st > 0 else []
        if n_raw_st > 0:
            saved = saved[:-n_raw_st]
        st_tensors: list[torch.Tensor] = saved[-n_st:] if n_st > 0 else []
        if n_st > 0:
            saved = saved[:-n_st]
        storage_mgr = ctx.storage_manager.rehydrate(st_tensors)
        raw_storage_mgr = (
            ctx.raw_forward_storage_manager.rehydrate(raw_st_tensors)
            if ctx.raw_forward_storage_manager is not None
            else None
        )
        empty_g = torch.empty(0, device=saved[0].device, dtype=saved[0].dtype)
        grad_receivers = [empty_g if g is None else g for g in args[-n_r:]]
        grad_wavefields = [empty_g if g is None else g for g in args[:-n_r]]

        # Differentiable nested backward (HVP-capable): scalar, acoustic, elastic.
        if spec.born_spec_name is not None:
            models, sources_i, receivers_i, source_amplitudes, wavefields = (
                unpack_blocks(saved, n_m, n_s, n_r, n_s, n_wf)
            )
            n_pm = int(getattr(ctx, "n_pm", 0))
            pm_c: list[torch.Tensor] | None = saved[-n_pm:] if n_pm > 0 else None
            pml_profiles = saved[n_m + 2 * n_s + n_r + n_wf : len(saved) - n_pm]
            pm_tensors = tuple(pm_c) if pm_c is not None else ()
            pm_c_rg: list[bool] | None = getattr(ctx, "pm_c_requires_grad", None)
            vmap_carrier = getattr(
                ctx,
                "vmap_carrier",
                torch.zeros(0, dtype=torch.int8, device=models[0].device),
            )
            direct_fast = (
                not torch.is_grad_enabled()
                and not _functorch.is_functorch_wrapped_tensor(vmap_carrier)
                and not any(
                    _functorch.is_functorch_wrapped_tensor(t)
                    for t in (*grad_receivers, *grad_wavefields, *models, *pm_tensors)
                )
            )
            if direct_fast:
                result = run_compiled_backward_direct(
                    cfg,
                    spec,
                    pml_profiles=[p.contiguous() for p in pml_profiles],
                    models=[m.contiguous() for m in models],
                    sources_i=[s.contiguous() for s in sources_i],
                    receivers_i=[r.contiguous() for r in receivers_i],
                    source_amplitudes=[a.contiguous() for a in source_amplitudes],
                    grad_wavefields=[g.contiguous() for g in grad_wavefields],
                    grad_receivers=[g.contiguous() for g in grad_receivers],
                    source_amplitudes_requires_grad=list(
                        ctx.source_amplitudes_requires_grad
                    ),
                    storage_manager=storage_mgr,
                    raw_storage_manager=raw_storage_mgr,
                    store_raw_forward=bool(ctx.store_raw_forward),
                    pm_c=[t.contiguous() for t in pm_c] if pm_c is not None else None,
                    pm_c_requires_grad=pm_c_rg,
                    expand_wf_mask=getattr(ctx, "input_wf_expand_mask", None),
                )
            else:
                result = apply_autograd_function(
                    CompiledPropagatorBackwardFunc.apply,
                    cfg,
                    pml_profiles,
                    sources_i,
                    receivers_i,
                    storage_mgr,
                    raw_storage_mgr,
                    bool(ctx.store_raw_forward),
                    list(ctx.source_amplitudes_requires_grad),
                    vmap_carrier,
                    *grad_receivers,
                    *models,
                    *source_amplitudes,
                    *grad_wavefields,
                    *wavefields,
                    *pm_tensors,
                )
            grad_models: tuple[torch.Tensor | None, ...] = (
                (None, None, *result[2:n_m])
                if pm_c is not None
                else tuple(result[:n_m])
            )
            grad_sources = result[n_m : n_m + n_s]
            wf_rg = getattr(ctx, "wavefields_requires_grad", None)
            raw_gwf = result[n_m + n_s : n_m + n_s + n_wf]
            grad_wf: tuple[torch.Tensor | None, ...] = (
                tuple(g if req else None for g, req in zip(raw_gwf, wf_rg, strict=True))
                if (not torch.is_grad_enabled() and wf_rg is not None)
                else tuple(raw_gwf)
            )
            raw_gpm = (
                result[n_m + n_s + n_wf : n_m + n_s + n_wf + len(pm_tensors)]
                if pm_c is not None
                else ()
            )
            grad_pm: tuple[torch.Tensor | None, ...] = (
                tuple(
                    g if req else None for g, req in zip(raw_gpm, pm_c_rg, strict=True)
                )
                if pm_c_rg is not None
                else tuple(raw_gpm)
            )
            return (
                None,
                None,
                *grad_models,
                *grad_sources,
                *([None] * n_s),
                *([None] * n_r),
                *grad_wf,
                *grad_pm,
            )

        # First-order-only compiled propagators (7 propagators).
        if torch.is_grad_enabled() and _is_second_order_call(
            saved, (*grad_wavefields, *grad_receivers)
        ):
            raise DeepwaveRuntimeError(_no_second_order_message(spec.name))

        with torch.no_grad():
            models, sources_i, receivers_i, source_amplitudes = unpack_blocks(
                saved, n_m, n_s, n_r, n_s
            )
            pml_profiles = [
                unwrap_functorch(t).contiguous() for t in saved[n_m + 2 * n_s + n_r :]
            ]
            mrg = list(
                getattr(ctx, "models_requires_grad", None)
                or [m.requires_grad for m in models]
            )
            src_rg = list(ctx.source_amplitudes_requires_grad)
            sc_only = bool(spec.is_born and not getattr(ctx, "non_sc", True))

            (
                eff_gwf,
                eff_grec,
                eff_si,
                eff_ri,
                eff_sa,
                eff_src_rg,
                eff_mrg,
                eff_exp,
            ) = slice_born_sc_only(
                sc_only,
                models_rg=mrg,
                sources_i=sources_i,
                receivers_i=receivers_i,
                source_amplitudes=source_amplitudes,
                source_amplitudes_rg=src_rg,
                grad_wavefields=grad_wavefields,
                grad_receivers=grad_receivers,
                expand_mask=getattr(ctx, "input_wf_expand_mask", None),
            )

            counts = (
                len(eff_gwf),
                len(eff_grec),
                n_m,
                len(eff_si),
                len(eff_ri),
                len(eff_sa),
            )

            def _runner(
                eff_n_shots: int, flat_tensors: tuple[torch.Tensor, ...]
            ) -> tuple[torch.Tensor, ...]:
                g_wf, g_rec, m_l, si_l, ri_l, sa_l = [
                    [t.contiguous() for t in blk]
                    for blk in unpack_blocks(flat_tensors, *counts)
                ]
                return run_compiled_backward_direct(
                    dataclasses.replace(cfg, n_shots=eff_n_shots),
                    spec,
                    pml_profiles=pml_profiles,
                    models=m_l,
                    sources_i=si_l,
                    receivers_i=ri_l,
                    source_amplitudes=sa_l,
                    grad_wavefields=g_wf,
                    grad_receivers=g_rec,
                    source_amplitudes_requires_grad=eff_src_rg,
                    storage_manager=storage_mgr,
                    sc_only=sc_only,
                    expand_wf_mask=eff_exp,
                )

            raw_wf_shapes: tuple[tuple[int, ...], ...] = getattr(
                ctx, "input_wf_shapes", ()
            )
            eff_wf_shapes = raw_wf_shapes[len(eff_gwf) :] if sc_only else raw_wf_shapes
            bwd_out = run_backward_vmap_aware(
                runner=_runner,
                spec_name=spec.name,
                ndim=ndim,
                n_shots=cfg.n_shots,
                n_mech=cfg.n_mechanisms,
                models_requires_grad=eff_mrg,
                grad_wavefields=eff_gwf,
                grad_receivers=eff_grec,
                models=models,
                sources_i=eff_si,
                receivers_i=eff_ri,
                source_amplitudes=eff_sa,
                has_backward_callback=cfg.backward_callback is not None,
                vmap_carrier=getattr(ctx, "vmap_carrier", None),
                input_wf_shapes=eff_wf_shapes,
            )
            out_gm, out_gs, out_gw = reassemble_born_grads(
                sc_only, bwd_out, n_m=n_m, n_s=n_s, n_wf=n_wf
            )
            return (
                None,
                None,
                *out_gm,
                *out_gs,
                *([None] * n_s),
                *([None] * n_r),
                *out_gw,
            )


class CompiledPropagatorBackwardFunc(torch.autograd.Function):
    """Differentiable first-order adjoint with Born-powered HVP double-backward."""

    @staticmethod
    def forward(
        cfg: PropagatorConfig,
        pml_profiles: list[torch.Tensor],
        sources_i: list[torch.Tensor],
        receivers_i: list[torch.Tensor],
        storage_manager: StorageManager,
        raw_storage_manager: StorageManager | None,
        store_raw_forward: bool,
        source_amplitudes_requires_grad: list[bool],
        vmap_carrier: torch.Tensor,
        *tensors: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        del vmap_carrier
        spec = get_propagator_spec(cfg.spec_name)
        ndim = len(cfg.grid_spacing)
        n_m, n_s = spec.n_models(ndim), spec.n_source_types(ndim)
        n_r, n_wf = spec.n_receiver_types(ndim), spec.n_wavefields(ndim)
        n_pm = ndim * ndim if cfg.pm_c_batched is not None else 0
        pm_c = [t.contiguous() for t in tensors[-n_pm:]] if n_pm > 0 else None
        body = tensors[:-n_pm] if n_pm > 0 else tensors
        grad_receivers, models, source_amplitudes, grad_wavefields, wavefields = [
            [t.contiguous() for t in blk]
            for blk in unpack_blocks(body, n_r, n_m, n_s, n_wf, n_wf)
        ]
        from deepwave._engine.storage_plan import (
            compute_wf_expand_mask,
            plan_pml_slabs_for_cfg,
        )

        model_shape = tuple(int(s) for s in models[0].shape[-ndim:])
        pml_slab = plan_pml_slabs_for_cfg(spec, cfg, ndim, model_shape)
        expand_wf_mask = compute_wf_expand_mask(
            pml_slab, spec, ndim, cfg.n_mechanisms, wavefields
        )
        return run_compiled_backward_direct(
            cfg,
            spec,
            pml_profiles=[unwrap_functorch(p).contiguous() for p in pml_profiles],
            models=models,
            sources_i=[unwrap_functorch(s).contiguous() for s in sources_i],
            receivers_i=[unwrap_functorch(r).contiguous() for r in receivers_i],
            source_amplitudes=source_amplitudes,
            grad_wavefields=grad_wavefields,
            grad_receivers=grad_receivers,
            source_amplitudes_requires_grad=list(source_amplitudes_requires_grad),
            storage_manager=storage_manager,
            raw_storage_manager=raw_storage_manager,
            store_raw_forward=store_raw_forward,
            pm_c=pm_c,
            pm_c_requires_grad=getattr(storage_manager, "pm_c_requires_grad", None),
            expand_wf_mask=expand_wf_mask,
        )

    @staticmethod
    def setup_context(
        ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]
    ) -> None:
        del output
        (
            cfg,
            pml_profiles,
            sources_i,
            receivers_i,
            storage_manager,
            _raw_mgr,
            _store_raw,
            src_rg,
            _carrier,
            *tensors,
        ) = inputs
        spec = get_propagator_spec(cfg.spec_name)
        ndim = len(cfg.grid_spacing)
        n_m, n_s = spec.n_models(ndim), spec.n_source_types(ndim)
        n_r, n_wf = spec.n_receiver_types(ndim), spec.n_wavefields(ndim)
        n_pm = ndim * ndim if cfg.pm_c_batched is not None else 0
        body = tensors[:-n_pm] if n_pm > 0 else tensors
        g_rec, models, sa, g_wf, wfs = unpack_blocks(body, n_r, n_m, n_s, n_wf, n_wf)

        ctx.cfg, ctx.spec = cfg, spec
        ctx.sources_i, ctx.receivers_i = sources_i, receivers_i
        ctx.source_amplitudes_requires_grad = list(src_rg)
        ctx.storage_mode_str = storage_manager.storage_mode.name.lower()
        ctx.storage_path = storage_manager.storage_path
        ctx.storage_compression = storage_manager.storage_compression
        ctx.storage_dtype = storage_manager.storage_dtype
        ctx.save_for_backward(*g_rec, *models, *sa, *g_wf, *wfs, *pml_profiles)

    @staticmethod
    def vmap(  # pyright: ignore[reportIncompatibleMethodOverride]
        info: Any,
        in_dims: Any,
        cfg: PropagatorConfig,
        pml_profiles: list[torch.Tensor],
        sources_i: list[torch.Tensor],
        receivers_i: list[torch.Tensor],
        storage_manager: StorageManager,
        raw_storage_manager: StorageManager | None,
        store_raw_forward: bool,
        source_amplitudes_requires_grad: list[bool],
        vmap_carrier: torch.Tensor,
        *tensors: torch.Tensor,
    ) -> tuple[tuple[torch.Tensor, ...], tuple[int | None, ...]]:
        spec = get_propagator_spec(cfg.spec_name)
        if cfg.backward_callback is not None:
            raise DeepwaveNotImplementedError(
                f"{spec.name}: backward_callback is not supported inside "
                'torch.func.vmap on the compiled backend; use backend="eager".'
            )
        batch_size = int(info.batch_size)
        ndim = len(cfg.grid_spacing)
        n_m, n_s = spec.n_models(ndim), spec.n_source_types(ndim)
        n_r, n_wf = spec.n_receiver_types(ndim), spec.n_wavefields(ndim)
        n_shots = cfg.n_shots
        carrier_dim, t_dims = in_dims[_N_BWD_LEAD - 1], in_dims[_N_BWD_LEAD:]

        grad_recs, models, src_amps = unpack_blocks(tensors, n_r, n_m, n_s)
        grec_dims, m_dims, sa_dims = unpack_blocks(t_dims, n_r, n_m, n_s)
        all_wfs, wf_dims = tensors[n_r + n_m + n_s :], t_dims[n_r + n_m + n_s :]

        if batch_size == 0:
            return vmap_backward_empty_outputs(
                models, m_dims, src_amps, sa_dims, all_wfs[n_wf:], wf_dims[n_wf:]
            )
        if carrier_dim is None:
            return vmap_backward_cotangent_loop(
                cast(
                    "Callable[..., tuple[torch.Tensor, ...]]",
                    CompiledPropagatorBackwardFunc.apply,
                ),
                (
                    cfg,
                    pml_profiles,
                    sources_i,
                    receivers_i,
                    storage_manager,
                    raw_storage_manager,
                    store_raw_forward,
                    source_amplitudes_requires_grad,
                    vmap_carrier,
                ),
                tensors,
                t_dims,
                batch_size,
            )

        if cfg.pm_c_batched is not None:
            raise DeepwaveNotImplementedError(
                'torch.func.vmap backward on compiled elastic(surface_method="pm") '
                'is not implemented; use backend="eager".'
            )

        flat_models, model_meta = vmap_flatten_models_for_backward(
            models,
            m_dims,
            getattr(storage_manager, "models_requires_grad", None),
            batch_size,
            n_shots,
            ndim,
            spec.name,
            1,
        )

        flat_out = cast(
            "tuple[torch.Tensor, ...]",
            apply_autograd(
                CompiledPropagatorBackwardFunc,
                dataclasses.replace(cfg, n_shots=batch_size * n_shots),
                pml_profiles,
                [
                    vmap_flatten_shot_tensor(s, None, batch_size, n_shots)
                    for s in sources_i
                ],
                [
                    vmap_flatten_shot_tensor(r, None, batch_size, n_shots)
                    for r in receivers_i
                ],
                storage_manager,
                raw_storage_manager,
                store_raw_forward,
                source_amplitudes_requires_grad,
                vmap_carrier.reshape(0),
                *(
                    vmap_flatten_time_channel(r, d, batch_size, n_shots)
                    for r, d in zip(grad_recs, grec_dims, strict=True)
                ),
                *flat_models,
                *(
                    vmap_flatten_time_channel(a, d, batch_size, n_shots)
                    for a, d in zip(src_amps, sa_dims, strict=True)
                ),
                *(
                    vmap_flatten_shot_tensor(w, d, batch_size, n_shots)
                    for w, d in zip(all_wfs, wf_dims, strict=True)
                ),
            ),
        )
        return vmap_unflatten_backward_outputs(
            flat_out,
            model_meta,
            batch_size=batch_size,
            n_shots=n_shots,
            ndim=ndim,
            spec_name=spec.name,
            n_models=n_m,
            n_sources=n_s,
            n_wavefields=n_wf,
            n_mech=1,
        )

    @staticmethod
    def jvp(ctx: Any, *tangents: Any) -> tuple[torch.Tensor | None, ...]:
        del tangents
        spec: PropagatorSpec = ctx.spec
        raise DeepwaveNotImplementedError(
            f"{spec.name}: forward-over-reverse differentiation "
            "(torch.func.jvp(torch.func.grad(...))) is not implemented on the "
            'compiled backend; use backend="eager" or reverse-over-reverse '
            "double backward (create_graph=True)."
        )

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, *args: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        """Double-backward: exact Born-powered Hessian-vector product ``H * h``."""
        cfg: PropagatorConfig = ctx.cfg
        spec: PropagatorSpec = ctx.spec
        if spec.born_spec_name is None:
            raise DeepwaveRuntimeError(f"{spec.name}: no Born propagator for HVP.")
        if cfg.step_ratio > 1:
            raise DeepwaveRuntimeError(
                f"{spec.name}: compiled double backward with sampled model "
                "gradients is unsupported. Use backend='eager' or an effective "
                "sampling stride of 1."
            )
        if ctx.storage_compression or ctx.storage_dtype == torch.bfloat16:
            raise DeepwaveRuntimeError(
                f"{spec.name}: compiled double backward requires lossless "
                "history storage (Storage(lossy_compression=False, dtype=None)). "
                "Use lossless storage or backend='eager'."
            )
        if cfg.pm_c_batched is not None:
            raise DeepwaveNotImplementedError(
                "elastic: second-order differentiation (double-backward / "
                "Hessian-vector products) is not implemented with "
                'surface_method="pm" on the compiled backend. Use '
                'backend="eager" for double-backward (create_graph=True) with '
                "the parameter-modified free surface."
            )

        born_spec = get_propagator_spec(spec.born_spec_name)
        ndim = len(cfg.grid_spacing)
        n_m, n_s = spec.n_models(ndim), spec.n_source_types(ndim)
        n_r, n_wf = spec.n_receiver_types(ndim), spec.n_wavefields(ndim)

        gg_models, gg_sources, gg_wavefields = [
            [a.contiguous() for a in blk] for blk in unpack_blocks(args, n_m, n_s, n_wf)
        ]
        saved = list(ctx.saved_tensors)
        grad_receivers, models, source_amplitudes, grad_wavefields, wavefields = (
            unpack_blocks(saved, n_r, n_m, n_s, n_wf, n_wf)
        )
        models = [m.contiguous() for m in models]
        pml_profiles = [
            unwrap_functorch(p).contiguous()
            for p in saved[n_r + n_m + n_s + 2 * n_wf :]
        ]
        sources_i = [unwrap_functorch(s).contiguous() for s in ctx.sources_i]
        receivers_i = [unwrap_functorch(r).contiguous() for r in ctx.receivers_i]
        device, dtype = models[0].device, models[0].dtype

        gg_models = [
            g if g.numel() > 0 else torch.zeros_like(m)
            for g, m in zip(gg_models, models, strict=True)
        ]
        gg_sources = [
            g if g.numel() > 0 else torch.zeros_like(s)
            for g, s in zip(gg_sources, source_amplitudes, strict=True)
        ]
        gg_wavefields = [
            g if g.numel() > 0 else torch.zeros_like(w)
            for g, w in zip(gg_wavefields, grad_wavefields, strict=True)
        ]
        empty_rcv_i = [torch.empty(0, dtype=torch.long, device=device)] * n_r

        # Step 1: Born forward recomputes forward field (bg) + perturbation h (sc).
        hvp_storage_mode: StorageMode = (
            "device"
            if ctx.storage_mode_str == "none"
            else cast("StorageMode", ctx.storage_mode_str)
        )
        born_cfg = dataclasses.replace(
            cfg,
            spec_name=spec.born_spec_name,
            storage_mode=hvp_storage_mode,
            storage_path=ctx.storage_path,
            storage_compression=ctx.storage_compression,
            storage_dtype=ctx.storage_dtype,
            forward_callback=None,
            backward_callback=None,
            callback_frequency=1,
            backward_callback_needs_forward_wavefield=False,
            allow_compact_pml=(
                cfg.allow_compact_pml
                and cfg.forward_callback is None
                and cfg.backward_callback is None
            ),
            pm_c_batched=None,
        )
        pushed = push_grad_hints(())
        try:
            born_out = CompiledPropagatorForwardFunc.forward(
                born_cfg,
                list(pml_profiles),
                *(m.detach().requires_grad_(True) for m in models),
                *gg_models,
                *source_amplitudes,
                *gg_sources,
                *sources_i,
                *sources_i,
                *empty_rcv_i,
                *receivers_i,
                *wavefields,
                *gg_wavefields,
            )
        finally:
            if pushed:
                pop_grad_hints()

        born_saved_state: ForwardSavedState = born_out[-1]
        sc_forward_wfs = born_out[n_wf : 2 * n_wf]
        gg_receiver_out = born_out[2 * n_wf + n_r : 2 * n_wf + 2 * n_r]

        # Step 2: Born full backward correlates bg/sc adjoint with Step-1 history.
        bwd_out = run_compiled_backward_direct(
            born_cfg,
            born_spec,
            pml_profiles=pml_profiles,
            models=[
                *(m.detach().requires_grad_(True) for m in models),
                *(g.detach() for g in gg_models),
            ],
            sources_i=[*sources_i, *sources_i],
            receivers_i=[*empty_rcv_i, *receivers_i],
            source_amplitudes=[],
            grad_wavefields=[
                *(torch.zeros_like(w) for w in grad_wavefields),
                *(w.contiguous() for w in grad_wavefields),
            ],
            grad_receivers=[
                *(torch.empty(0, device=device, dtype=dtype) for _ in range(n_r)),
                *(r.contiguous() for r in grad_receivers),
            ],
            source_amplitudes_requires_grad=[
                *ctx.source_amplitudes_requires_grad,
                *([False] * n_s),
            ],
            storage_manager=born_saved_state.storage_manager,
            sc_only=False,
            expand_wf_mask=born_saved_state.input_wf_expand_mask,
        )
        n_m2, n_s2 = 2 * n_m, 2 * n_s
        return (
            *([None] * _N_BWD_LEAD),
            *gg_receiver_out,
            *bwd_out[:n_m],
            *bwd_out[n_m2 : n_m2 + n_s],
            *sc_forward_wfs,
            *bwd_out[n_m2 + n_s2 : n_m2 + n_s2 + n_wf],
        )


def dispatch_compiled_propagator(
    cfg: PropagatorConfig,
    pml_profiles: list[torch.Tensor],
    *tensors: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    """Dispatch a compiled propagator call (routing via custom_op under compile)."""
    if _torch_is_compiling():
        from deepwave._engine import custom_ops

        return custom_ops.dispatch_compiled_custom_op(cfg, pml_profiles, tensors)
    return cast(
        "tuple[torch.Tensor, ...]",
        apply_autograd_function(
            CompiledPropagatorForwardFunc.apply, cfg, pml_profiles, *tensors
        )[:-1],
    )
