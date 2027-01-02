"""Shared pure-PyTorch eager time-stepping utilities.

Each propagator implements its own readable PDE step functions (e.g.
``update_velocities``, ``update_pressure``) and uses the lightweight helpers
here to avoid duplicating input masking, padding, vmap-safe receiver recording,
source injection, callback dispatch, and output slicing.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

from deepwave._engine.discretise import BC_PML
from deepwave._engine.runtime import (
    _grid_padding,
    create_or_pad,
    invoke_forward_callback,
    reject_unsupported_python_backend_options,
)
from deepwave._engine.survey_prep import (
    mask_locations,
    mask_receiver_amplitudes,
    mask_source_amplitudes,
)
from deepwave._engine.validation import (
    _torch_is_compiling,
    is_inside_vmap,
)
from deepwave.types import CallbackState

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from deepwave._engine.spec import PropagatorConfig, PropagatorSpec


@dataclass
class EagerContext:
    """Prepared state for a propagator's pure-PyTorch eager/compile time loop."""

    spec: PropagatorSpec
    cfg: PropagatorConfig
    ndim: int
    model_shape: tuple[int, ...]
    flat_shape: int
    size_with_batch: tuple[int, ...]
    fd_pad: int
    fd_pad_list: list[int]
    has_boundary: bool
    is_batched: bool
    device: torch.device
    dtype: torch.dtype
    masked_sources: list[tuple[torch.Tensor, torch.Tensor]]
    masked_receivers: list[tuple[torch.Tensor, torch.Tensor]]
    receiver_amplitudes: list[torch.Tensor]
    receiver_lists: list[list[torch.Tensor]]
    differentiable: bool


def prepare_eager_context(
    spec: PropagatorSpec,
    cfg: PropagatorConfig,
    backend: str,
    models: Sequence[torch.Tensor],
    source_amplitudes: Sequence[torch.Tensor],
    sources_i: Sequence[torch.Tensor],
    receivers_i: Sequence[torch.Tensor],
    wavefields: Sequence[torch.Tensor],
    *,
    extra_tensors: Sequence[torch.Tensor] = (),
) -> tuple[EagerContext, list[torch.Tensor]]:
    """Validate options, pad/zero wavefields, and mask sources/receivers."""
    all_inputs = (
        *models,
        *source_amplitudes,
        *sources_i,
        *receivers_i,
        *wavefields,
        *extra_tensors,
    )
    is_vmapped = any(is_inside_vmap(x) for x in all_inputs)
    reject_unsupported_python_backend_options(
        spec,
        backend,
        storage_mode=cfg.storage_mode,
        storage_compression=cfg.storage_compression,
        has_backward_callback=cfg.backward_callback is not None,
        is_batched=is_vmapped,
        storage_dtype=cfg.storage_dtype,
    )
    is_batched = is_vmapped or _torch_is_compiling()

    ndim = len(cfg.grid_spacing)
    ref = models[0]
    device = ref.device
    dtype = ref.dtype
    model_shape = tuple(int(s) for s in ref.shape[-ndim:])
    flat_shape = math.prod(model_shape)
    size_with_batch = (cfg.n_shots, *model_shape)
    fd_pad = cfg.accuracy // 2
    fd_pad_list = _grid_padding(spec.staggered, fd_pad, ndim)
    has_boundary = any(int(c) != BC_PML for c in cfg.boundary)

    padded_wf = [
        create_or_pad(w, fd_pad_list, device, dtype, size_with_batch)
        for w in wavefields
    ]
    if spec.zero_wavefields is not None:
        spec.zero_wavefields(
            padded_wf,
            ndim,
            fd_pad,
            fd_pad_list,
            list(cfg.pml_width),
            mpml=cfg.mpml,
            n_mechanisms=cfg.n_mechanisms,
            sc_only=False,
            stack_gsls=False,
        )

    receiver_amplitudes = [
        torch.empty(0, device=device, dtype=dtype) for _ in receivers_i
    ]
    receiver_lists: list[list[torch.Tensor]] = [[] for _ in receivers_i]
    for i, locs in enumerate(receivers_i):
        n_per_shot = (
            locs.shape[1]
            if locs.ndim >= 2
            else (locs.numel() // cfg.n_shots if cfg.n_shots > 0 else 0)
        )
        if n_per_shot > 0:
            if not is_batched:
                receiver_amplitudes[i].resize_(cfg.nt, cfg.n_shots, n_per_shot)
                if receiver_amplitudes[i].numel() > 0:
                    receiver_amplitudes[i].fill_(0)
            elif cfg.nt == 0:
                receiver_amplitudes[i] = torch.empty(
                    (0, cfg.n_shots, n_per_shot), device=device, dtype=dtype
                )

    masked_sources: list[tuple[torch.Tensor, torch.Tensor]] = []
    for loc, amp in zip(sources_i, source_amplitudes, strict=True):
        loc_m, mask = mask_locations(loc)
        masked_sources.append((loc_m, mask_source_amplitudes(amp, mask)))

    masked_receivers: list[tuple[torch.Tensor, torch.Tensor]] = []
    for loc in receivers_i:
        loc_m, mask = mask_locations(loc)
        masked_receivers.append((loc_m, mask))

    differentiable = torch.is_grad_enabled() and any(
        t.requires_grad for t in all_inputs if isinstance(t, torch.Tensor)
    )
    ctx = EagerContext(
        spec=spec,
        cfg=cfg,
        ndim=ndim,
        model_shape=model_shape,
        flat_shape=flat_shape,
        size_with_batch=size_with_batch,
        fd_pad=fd_pad,
        fd_pad_list=fd_pad_list,
        has_boundary=has_boundary,
        is_batched=is_batched,
        device=device,
        dtype=dtype,
        masked_sources=masked_sources,
        masked_receivers=masked_receivers,
        receiver_amplitudes=receiver_amplitudes,
        receiver_lists=receiver_lists,
        differentiable=differentiable,
    )
    return ctx, padded_wf


def record_receiver(
    ctx: EagerContext,
    rec_idx: int,
    t: int,
    field: torch.Tensor,
) -> None:
    """Gather receiver channel ``rec_idx`` at step ``t`` from ``field``."""
    loc_m = ctx.masked_receivers[rec_idx][0]
    if loc_m.numel() == 0:
        return
    val = field.reshape(ctx.cfg.n_shots, ctx.flat_shape).gather(1, loc_m)
    if ctx.is_batched:
        ctx.receiver_lists[rec_idx].append(val)
    else:
        ctx.receiver_amplitudes[rec_idx][t] = val


def record_receiver_sum(
    ctx: EagerContext,
    rec_idx: int,
    t: int,
    fields: Sequence[torch.Tensor],
) -> None:
    """Gather the sum of ``fields`` at receiver channel ``rec_idx`` (e.g. trace)."""
    loc_m = ctx.masked_receivers[rec_idx][0]
    if loc_m.numel() == 0:
        return
    val = torch.stack(
        [f.reshape(ctx.cfg.n_shots, ctx.flat_shape).gather(1, loc_m) for f in fields]
    ).sum(dim=0)
    if ctx.is_batched:
        ctx.receiver_lists[rec_idx].append(val)
    else:
        ctx.receiver_amplitudes[rec_idx][t] = val


def inject_source(
    ctx: EagerContext,
    src_idx: int,
    t: int,
    field: torch.Tensor,
) -> torch.Tensor:
    """Out-of-place ``scatter_add`` of source channel ``src_idx`` at step ``t``."""
    loc_m, amp_m = ctx.masked_sources[src_idx]
    if amp_m.numel() == 0:
        return field
    return (
        field.reshape(ctx.cfg.n_shots, ctx.flat_shape)
        .scatter_add(1, loc_m, amp_m[t])
        .reshape(ctx.size_with_batch)
    )


def maybe_invoke_eager_callback(
    ctx: EagerContext,
    step: int,
    wf_names: Sequence[str],
    current_wavefields: Sequence[torch.Tensor],
    callback_models: Mapping[str, torch.Tensor],
    *,
    step_ratio: int,
) -> None:
    """Invoke ``forward_callback`` on scheduled user steps in eager mode."""
    cb = ctx.cfg.forward_callback
    if cb is None or step % int(ctx.cfg.callback_frequency) != 0:
        return
    invoke_forward_callback(
        cb,
        CallbackState(
            ctx.cfg.dt * step_ratio,
            step,
            dict(zip(wf_names, current_wavefields, strict=True)),
            dict(callback_models),
            {},
            ctx.fd_pad_list,
            list(ctx.cfg.pml_width),
            direction="forward",
            n_steps=ctx.cfg.nt // step_ratio,
            internal_dt=ctx.cfg.dt,
        ),
        differentiable=ctx.differentiable,
    )


def finalize_eager_outputs(
    ctx: EagerContext,
    final_wavefields: Sequence[torch.Tensor],
) -> tuple[torch.Tensor, ...]:
    """Stack batched receivers, apply ignore masks, and trim FD padding."""
    recs = list(ctx.receiver_amplitudes)
    if ctx.is_batched:
        for i, chunks in enumerate(ctx.receiver_lists):
            if chunks:
                recs[i] = torch.stack(chunks)
    masked_recs = [
        mask_receiver_amplitudes(amp, ctx.masked_receivers[i][1])
        for i, amp in enumerate(recs)
    ]
    fd = ctx.fd_pad_list
    ms = ctx.model_shape
    out_slice: tuple[Any, ...] = (
        slice(None),
        *(slice(fd[2 * d], ms[d] - fd[2 * d + 1]) for d in range(ctx.ndim)),
    )
    return (*[w[out_slice] for w in final_wavefields], *masked_recs)
