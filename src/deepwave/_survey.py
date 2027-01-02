"""Single-process multi-GPU and auto-microbatched differentiable survey execution.

:func:`survey` partitions a multi-shot propagation across one or more devices
(e.g. all visible GPUs of a node, or a single GPU under a VRAM budget) using
GIL-free worker threads for parallel forward execution and per-device autograd
subgraphs so PyTorch's native C++ autograd engine runs backward passes
concurrently across devices without cross-device thread deadlocks.

When each active device owns a single micro-batch, forward runs directly on
each device with autograd enabled (zero forward recomputation in backward).
When a device owns multiple micro-batches, forward runs under
``torch.no_grad()`` with ``storage_mode="none"`` so VRAM stays bounded by a
single micro-batch per device, and backward recomputes and differentiates one
micro-batch at a time locally on that device's autograd engine thread.
"""

from __future__ import annotations

import atexit
import contextlib
import dataclasses
import inspect
import math
import threading
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Literal, cast

import torch

from deepwave._engine import (
    _INITIAL_FIELD_SUFFIXES,
    _STORAGE_PARAMETERS,
    AuxiliaryState,
    PropagatorModule,
    PropagatorSpec,
    apply_autograd,
    auxiliary_state_of,
    check_outputs_finite,
    enable_grad,
    flat_state,
    inherited_pml_freq,
    normalize_compat_kwargs,
    receiver_output_names,
    record_cuda_event,
    resolve_survey_mappings,
)
from deepwave._engine.discretise import (
    _infer_pml_freq,
    _InferredPmlFreq,
    warn_pml_freq_migration,
)
from deepwave._engine.memory import _propagator_user_model_names, estimate_memory
from deepwave._engine.runtime import unpack_blocks
from deepwave._engine.state import validate_caller_initial_state_keys
from deepwave._engine.survey_prep import reverse_pad
from deepwave._engine.validation import IGNORE_LOCATION
from deepwave._exceptions import (
    DeepwaveNotImplementedError,
    DeepwaveRuntimeError,
    DeepwaveTypeError,
    DeepwaveValueError,
)
from deepwave._plan import plan as _plan
from deepwave._storage import (
    STORAGE_DEFAULT,
    Storage,
    resolve_storage_arguments,
    resolved_storage_for_device,
)
from deepwave.checkpointing import (
    _active_source_order,
    _any_requires_grad,
    _collect_active_grad_pairs,
    _get_spec,
    _ndim_of,
    _no_grad_storage_mode,
    _output_from_flat,
)
from deepwave.types import PropagatorOutput, StorageMode

__all__ = ["survey"]

_POOL_LOCK = threading.Lock()
_SURVEY_POOLS: dict[int, ThreadPoolExecutor] = {}


def _get_survey_pool(n_workers: int) -> ThreadPoolExecutor:
    """Return a reusable thread pool sized for at least ``n_workers`` devices."""
    with _POOL_LOCK:
        for size, pool in _SURVEY_POOLS.items():
            if size >= n_workers:
                return pool
        pool = ThreadPoolExecutor(max_workers=n_workers)
        _SURVEY_POOLS[n_workers] = pool
        return pool


@atexit.register
def _shutdown_survey_pool() -> None:
    with _POOL_LOCK:
        for pool in _SURVEY_POOLS.values():
            pool.shutdown(wait=False)
        _SURVEY_POOLS.clear()


def _resolve_propagator_and_args(
    propagator: str | Callable[..., Any],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    *,
    caller_name: str = "survey",
) -> tuple[Callable[..., Any], PropagatorSpec, dict[str, Any]]:
    """Unwrap a propagator name, functional, or ``PropagatorModule`` instance."""
    import deepwave
    from deepwave.introspection import _resolve_spec

    if isinstance(propagator, type):
        name = _resolve_spec(propagator).name
        raise DeepwaveTypeError(
            f"{caller_name}() cannot run the {propagator.__name__} class "
            f"itself; pass deepwave.{name}, {name!r}, or a constructed "
            f"{propagator.__name__}(...) instance."
        )
    if isinstance(propagator, str):
        spec = _resolve_spec(propagator)
        func: Callable[..., Any] = getattr(deepwave, spec.name)
        norm_kw = dict(kwargs)
        normalize_compat_kwargs(spec.name, norm_kw)
        bound = inspect.signature(func).bind(*args, **norm_kw)
        bound.apply_defaults()
        return func, spec, dict(bound.arguments)
    if isinstance(propagator, PropagatorModule):
        spec = _resolve_spec(propagator)
        func = getattr(deepwave, spec.name)
        sig = inspect.signature(func)
        params = list(sig.parameters)
        req_names = params[: params.index("grid_spacing")]
        all_user_models = {
            m for d in spec.ndims for m in _propagator_user_model_names(spec.name, d)
        }
        opt_names = [n for n in params if n in all_user_models and n not in req_names]
        mod_models = [getattr(propagator, n) for n in req_names]
        merged_kw = dict(kwargs)
        normalize_compat_kwargs(spec.name, merged_kw)
        for n in opt_names:
            if n in merged_kw:
                raise DeepwaveTypeError(
                    f"{type(propagator).__name__}.forward() does not accept model "
                    f"keyword argument {n!r}; pass it to the constructor."
                )
            val = getattr(propagator, n, None)
            if val is not None:
                merged_kw[n] = val
        if any(k in merged_kw for k in _STORAGE_PARAMETERS):
            merged_kw["storage"] = propagator._call_storage(  # noqa: SLF001
                merged_kw.pop("storage", None),
                merged_kw.pop("storage_mode", None),
                merged_kw.pop("storage_path", None),
                merged_kw.pop("storage_compression", None),
            )
        elif propagator.storage is not None:
            merged_kw["storage"] = propagator.storage
        else:
            merged_kw["storage_mode"] = propagator.storage_mode
            if propagator.storage_mode == "disk":
                merged_kw["storage_path"] = propagator.storage_path
            merged_kw["storage_compression"] = propagator.storage_compression
        bound = sig.bind(*mod_models, propagator.grid_spacing, *args, **merged_kw)
        bound.apply_defaults()
        return func, spec, dict(bound.arguments)
    if callable(propagator):
        spec = _get_spec(propagator)
        norm_kw = dict(kwargs)
        normalize_compat_kwargs(spec.name, norm_kw)
        bound = inspect.signature(propagator).bind(*args, **norm_kw)
        bound.apply_defaults()
        return propagator, spec, dict(bound.arguments)
    raise DeepwaveTypeError(
        f"{caller_name}() expects a Deepwave propagator functional, name, or "
        f"PropagatorModule instance; got {type(propagator).__name__}."
    )


def _resolve_devices(
    devices: str | torch.device | Sequence[str | torch.device],
    primary: torch.device,
) -> list[torch.device]:
    """Resolve and deduplicate target execution devices, keeping primary first."""
    if isinstance(devices, str):
        if devices == "auto":
            if primary.type == "cuda":
                count = torch.cuda.device_count()
                if count > 1:
                    p_idx = (
                        primary.index
                        if primary.index is not None
                        else torch.cuda.current_device()
                    )
                    return [
                        torch.device("cuda", p_idx),
                        *(torch.device("cuda", i) for i in range(count) if i != p_idx),
                    ]
            return [primary]
        try:
            raw = [torch.device(devices)]
        except (TypeError, RuntimeError) as exc:
            raise DeepwaveValueError(f"Invalid device {devices!r}: {exc}") from exc
    elif isinstance(devices, torch.device):
        raw = [devices]
    else:
        if isinstance(devices, (bool, int, float)) or not isinstance(devices, Sequence):
            raise DeepwaveTypeError(
                "devices must be 'auto', a device string, a torch.device, or a "
                f"sequence of devices, got {type(devices).__name__}."
            )
        raw = []
        for d in devices:
            if isinstance(d, bool) or not isinstance(d, (str, torch.device)):
                raise DeepwaveTypeError(
                    "Each entry in devices must be a str or torch.device, "
                    f"got {type(d).__name__} ({d!r})."
                )
            try:
                raw.append(torch.device(d))
            except (TypeError, RuntimeError) as exc:
                raise DeepwaveValueError(f"Invalid device {d!r}: {exc}") from exc
    if not raw:
        raise DeepwaveValueError("devices must contain at least one device.")
    dedup: list[torch.device] = []
    seen: set[torch.device] = set()
    for dev in raw:
        if dev.type == "meta":
            raise DeepwaveValueError(
                "survey() does not support the 'meta' device; pass 'cpu' or a "
                "CUDA device."
            )
        if dev.type == "cuda":
            if not torch.cuda.is_available():
                raise DeepwaveValueError(
                    f"CUDA device {dev!r} requested, but CUDA is not available."
                )
            idx = dev.index if dev.index is not None else torch.cuda.current_device()
            count = torch.cuda.device_count()
            if idx < 0 or idx >= count:
                raise DeepwaveValueError(
                    f"Invalid CUDA device {dev!r}: "
                    f"only {count} CUDA device(s) available."
                )
            dev = torch.device("cuda", idx)
        if dev not in seen:
            seen.add(dev)
            dedup.append(dev)
    return dedup


def _shift_locations(loc: torch.Tensor, origin: Sequence[int]) -> torch.Tensor:
    """Shift non-``IGNORE_LOCATION`` coordinates by ``-origin``."""
    out = loc.clone()
    for dim, off in enumerate(origin):
        if off == 0:
            continue
        coord = out[..., dim]
        out[..., dim] = torch.where(coord != IGNORE_LOCATION, coord - off, coord)
    return out


def _rescale_fingerprint(
    fingerprint: AuxiliaryState | None,
    n_shots: int,
    device: torch.device | None = None,
    origin: tuple[int, ...] | None = None,
) -> AuxiliaryState | None:
    """Adjust shot-dimension metadata on an ``AuxiliaryState`` fingerprint."""
    if fingerprint is None:
        return None
    updates: dict[str, Any] = {}
    if fingerprint.field_shapes is not None:
        updates["field_shapes"] = tuple(
            (n_shots, *s[1:]) for s in fingerprint.field_shapes
        )
    if fingerprint.shape is not None and len(fingerprint.shape) > 0:
        updates["shape"] = (n_shots, *fingerprint.shape[1:])
    if device is not None and fingerprint.device is not None:
        updates["device"] = device
    if origin is not None:
        updates["origin"] = origin
    return dataclasses.replace(fingerprint, **updates) if updates else fingerprint


def _record_stream_event(dev: torch.device) -> Any:
    if dev.type != "cuda":
        return None
    return record_cuda_event(dev)


def _wait_stream_events(dev: torch.device, events: Sequence[Any]) -> None:
    if dev.type != "cuda":
        return
    stream = torch.cuda.current_stream(dev)
    for ev in events:
        if ev is not None:
            stream.wait_event(ev)


@dataclasses.dataclass(frozen=True)
class _DeviceChunkConfig:
    """Immutable per-device execution plan for one contiguous shot shard."""

    func: Callable[..., Any]
    spec: PropagatorSpec
    ndim: int
    n_mechanisms: int
    grid_spacing: Any
    dt: float
    device: torch.device
    rel_batches: tuple[tuple[int, int], ...]
    model_names: tuple[str, ...]
    model_is_batched: tuple[bool, ...]
    opt_names: tuple[str, ...]
    opt_is_batched: tuple[bool, ...]
    src_names: tuple[str, ...]
    diff_loc_names: tuple[str, ...]
    state_names: tuple[str, ...]
    public_state_names: dict[str, str]
    boundary_names: tuple[str, ...]
    boundary_internal: tuple[str, ...]
    recv_names: tuple[str, ...]
    static_shot_kw: dict[str, torch.Tensor]
    static_kwargs: dict[str, Any]
    storage: Storage
    no_grad_storage_mode: StorageMode
    initial_fingerprint: AuxiliaryState | None
    has_init: bool
    fp_box: dict[str, Any]


def _build_batch_initial_state(
    cfg: _DeviceChunkConfig,
    state_slices: Sequence[torch.Tensor | None],
) -> dict[str, Any] | None:
    """Convert sliced flat state tensors into a propagator ``initial_state``."""
    from deepwave.checkpointing import _pack_initial_state_mapping

    def _rescale(
        fp: AuxiliaryState | None, folded: dict[str, torch.Tensor]
    ) -> AuxiliaryState | None:
        sample = next(iter(folded.values()))
        return _rescale_fingerprint(fp, int(sample.shape[0]), sample.device)

    return _pack_initial_state_mapping(
        cfg.state_names,
        state_slices,
        cfg.boundary_names,
        cfg.boundary_internal,
        cfg.public_state_names,
        cfg.initial_fingerprint,
        fp_transform=_rescale,
    )


def _capture_batch_outputs(
    cfg: _DeviceChunkConfig, out: PropagatorOutput
) -> tuple[torch.Tensor, ...]:
    if cfg.boundary_names and "fingerprint" not in cfg.fp_box:
        cfg.fp_box["fingerprint"] = dataclasses.replace(
            out.auxiliary_state, _tensors={}
        )
    if "info" not in cfg.fp_box and out.info is not None:
        cfg.fp_box["info"] = out.info
    flat = flat_state(out, cfg.spec, cfg.ndim, cfg.n_mechanisms)
    return tuple(flat[n] for n in cfg.state_names) + tuple(
        getattr(out, n) for n in cfg.recv_names
    )


def _run_device_direct_single(
    cfg: _DeviceChunkConfig,
    models: tuple[torch.Tensor, ...],
    opts: tuple[torch.Tensor, ...],
    srcs: tuple[torch.Tensor, ...],
    diff_locs: tuple[torch.Tensor, ...],
    init_states: tuple[torch.Tensor | None, ...],
) -> tuple[torch.Tensor, ...]:
    """Run a single-batch device shard directly with autograd enabled."""
    b_init = _build_batch_initial_state(cfg, init_states) if cfg.has_init else None
    out = cfg.func(
        *models,
        cfg.grid_spacing,
        cfg.dt,
        **dict(zip(cfg.opt_names, opts, strict=True)),
        **dict(zip(cfg.src_names, srcs, strict=True)),
        **dict(zip(cfg.diff_loc_names, diff_locs, strict=True)),
        **cfg.static_shot_kw,
        initial_state=b_init,
        storage=cfg.storage,
        **cfg.static_kwargs,
    )
    return _capture_batch_outputs(cfg, out)


def _run_device_no_grad_batches(
    cfg: _DeviceChunkConfig,
    models: tuple[torch.Tensor, ...],
    opts: tuple[torch.Tensor, ...],
    srcs: tuple[torch.Tensor, ...],
    diff_locs: tuple[torch.Tensor, ...],
    init_states: tuple[torch.Tensor | None, ...],
) -> tuple[torch.Tensor, ...]:
    """Run all micro-batches on ``cfg.device`` under ``torch.no_grad()``."""
    per_batch: list[tuple[torch.Tensor, ...]] = []
    with torch.no_grad():
        for rs0, rs1 in cfg.rel_batches:
            b_models = [
                m[rs0:rs1] if is_b else m
                for m, is_b in zip(models, cfg.model_is_batched, strict=True)
            ]
            b_opt_kw = {
                n: (o[rs0:rs1] if is_b else o)
                for n, o, is_b in zip(
                    cfg.opt_names, opts, cfg.opt_is_batched, strict=True
                )
            }
            b_init = (
                _build_batch_initial_state(
                    cfg,
                    [t[rs0:rs1] if t is not None else None for t in init_states],
                )
                if cfg.has_init
                else None
            )
            out = cfg.func(
                *b_models,
                cfg.grid_spacing,
                cfg.dt,
                **b_opt_kw,
                **{n: s[rs0:rs1] for n, s in zip(cfg.src_names, srcs, strict=True)},
                **{
                    n: loc[rs0:rs1]
                    for n, loc in zip(cfg.diff_loc_names, diff_locs, strict=True)
                },
                **{n: v[rs0:rs1] for n, v in cfg.static_shot_kw.items()},
                initial_state=b_init,
                storage_mode=cfg.no_grad_storage_mode,
                storage_path=None,
                storage_compression=False,
                **cfg.static_kwargs,
            )
            per_batch.append(_capture_batch_outputs(cfg, out))
    n_out = len(cfg.state_names) + len(cfg.recv_names)
    return tuple(torch.cat([pb[k] for pb in per_batch], dim=0) for k in range(n_out))


class _DeviceChunkFunc(torch.autograd.Function):
    """Device-local memory-bounded micro-batch autograd Function.

    Every input and output lives on ``cfg.device``, so PyTorch's C++ autograd
    engine always executes ``backward`` on ``EngineThread[cfg.device]``.
    Because backward never dispatches work to any other device or spawns
    threads, multi-GPU AB-BA autograd deadlocks are impossible by construction,
    while multiple GPUs still execute their own ``_DeviceChunkFunc.backward``
    calls in true C++ parallelism.
    """

    @staticmethod
    def forward(
        ctx: Any,
        cfg: _DeviceChunkConfig,
        *flat_args: torch.Tensor | None,
    ) -> tuple[torch.Tensor, ...]:
        n_m, n_o, n_s, n_dl = (
            len(cfg.model_names),
            len(cfg.opt_names),
            len(cfg.src_names),
            len(cfg.diff_loc_names),
        )
        m_b, o_b, s_b, dl_b = unpack_blocks(flat_args, n_m, n_o, n_s, n_dl)
        models = tuple(cast("torch.Tensor", t) for t in m_b)
        opts = tuple(cast("torch.Tensor", t) for t in o_b)
        srcs = tuple(cast("torch.Tensor", t) for t in s_b)
        diff_locs = tuple(cast("torch.Tensor", t) for t in dl_b)
        init_states = flat_args[n_m + n_o + n_s + n_dl :]

        dev_ctx: Any = (
            torch.cuda.device(cfg.device)
            if cfg.device.type == "cuda"
            else contextlib.nullcontext()
        )
        with dev_ctx:
            out_tensors = _run_device_no_grad_batches(
                cfg, models, opts, srcs, diff_locs, init_states
            )

        from deepwave.checkpointing import _clone_if_inference

        ctx.save_for_backward(
            *(
                _clone_if_inference(t)
                for t in (*models, *opts, *srcs, *diff_locs, *init_states)
            )
        )
        ctx.cfg = cfg
        return out_tensors

    @staticmethod
    def backward(
        ctx: Any,
        *grad_outputs: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, ...]:
        if torch.is_grad_enabled():
            raise DeepwaveRuntimeError(
                "Second-order differentiation (create_graph=True / "
                "double-backward) is not supported through deepwave.survey() "
                "with multiple micro-batches per device. Call the propagator "
                "directly for Hessian-vector products."
            )
        cfg: _DeviceChunkConfig = ctx.cfg
        n_m, n_o, n_s, n_dl = (
            len(cfg.model_names),
            len(cfg.opt_names),
            len(cfg.src_names),
            len(cfg.diff_loc_names),
        )
        n_state, n_batches = len(cfg.state_names), len(cfg.rel_batches)

        n_init = n_state if cfg.has_init else 0
        models, opts, srcs, diff_locs, init_states = unpack_blocks(
            ctx.saved_tensors, n_m, n_o, n_s, n_dl, n_init
        )
        m_r, o_r, s_r, dl_r, init_r = unpack_blocks(
            ctx.needs_input_grad[1:], n_m, n_o, n_s, n_dl, n_init
        )
        m_req = tuple(bool(x) for x in m_r)
        o_req = tuple(bool(x) for x in o_r)
        s_req = tuple(bool(x) for x in s_r)
        dl_req = tuple(bool(x) for x in dl_r)
        init_req = tuple(bool(x) for x in init_r)

        acc_m: list[torch.Tensor | None] = [None] * n_m
        acc_o: list[torch.Tensor | None] = [None] * n_o
        bm_chunks: list[list[torch.Tensor | None]] = [
            [None] * n_batches for _ in range(n_m)
        ]
        bo_chunks: list[list[torch.Tensor | None]] = [
            [None] * n_batches for _ in range(n_o)
        ]
        bs_chunks: list[list[torch.Tensor | None]] = [
            [None] * n_batches for _ in range(n_s)
        ]
        bdl_chunks: list[list[torch.Tensor | None]] = [
            [None] * n_batches for _ in range(n_dl)
        ]
        bst_chunks: list[list[torch.Tensor | None]] = [
            [None] * n_batches for _ in range(n_state if cfg.has_init else 0)
        ]

        dev_ctx: Any = (
            torch.cuda.device(cfg.device)
            if cfg.device.type == "cuda"
            else contextlib.nullcontext()
        )
        with dev_ctx:
            for b_idx, (rs0, rs1) in enumerate(cfg.rel_batches):
                b_gouts = [g[rs0:rs1] if g is not None else None for g in grad_outputs]
                if all(g is None for g in b_gouts):
                    continue
                with torch.no_grad():
                    m_leaves = [
                        (m[rs0:rs1] if is_b else m).detach().requires_grad_(rg)
                        for m, is_b, rg in zip(
                            models, cfg.model_is_batched, m_req, strict=True
                        )
                    ]
                    o_leaves = [
                        (o[rs0:rs1] if is_b else o).detach().requires_grad_(rg)
                        for o, is_b, rg in zip(
                            opts, cfg.opt_is_batched, o_req, strict=True
                        )
                    ]
                    s_leaves = [
                        s[rs0:rs1].detach().requires_grad_(rg)
                        for s, rg in zip(srcs, s_req, strict=True)
                    ]
                    dl_leaves = [
                        loc[rs0:rs1].detach().requires_grad_(rg)
                        for loc, rg in zip(diff_locs, dl_req, strict=True)
                    ]
                    init_leaves: list[torch.Tensor | None] = (
                        [
                            t[rs0:rs1].detach().requires_grad_(rg)
                            if t is not None
                            else None
                            for t, rg in zip(init_states, init_req, strict=True)
                        ]
                        if cfg.has_init
                        else []
                    )
                    b_static_shot_kw = {
                        n: v[rs0:rs1] for n, v in cfg.static_shot_kw.items()
                    }

                with enable_grad():
                    b_init = (
                        _build_batch_initial_state(cfg, init_leaves)
                        if cfg.has_init
                        else None
                    )
                    out = cfg.func(
                        *m_leaves,
                        cfg.grid_spacing,
                        cfg.dt,
                        **dict(zip(cfg.opt_names, o_leaves, strict=True)),
                        **dict(zip(cfg.src_names, s_leaves, strict=True)),
                        **dict(zip(cfg.diff_loc_names, dl_leaves, strict=True)),
                        **b_static_shot_kw,
                        initial_state=b_init,
                        storage=cfg.storage,
                        **cfg.static_kwargs,
                    )
                    flat = flat_state(out, cfg.spec, cfg.ndim, cfg.n_mechanisms)
                    out_tensors = [flat[n] for n in cfg.state_names] + [
                        getattr(out, n) for n in cfg.recv_names
                    ]

                active_outs, active_grads, active_ins, in_tags = (
                    _collect_active_grad_pairs(
                        out_tensors,
                        b_gouts,
                        (
                            ("m", m_leaves),
                            ("o", o_leaves),
                            ("s", s_leaves),
                            ("dl", dl_leaves),
                            ("st", init_leaves),
                        ),
                    )
                )

                if active_outs and active_ins:
                    torch.autograd.backward(active_outs, grad_tensors=active_grads)
                    for (kind, pos), leaf in zip(in_tags, active_ins, strict=True):
                        g_val = leaf.grad
                        if g_val is None:
                            continue
                        if kind == "m":
                            if cfg.model_is_batched[pos]:
                                bm_chunks[pos][b_idx] = g_val
                            else:
                                prev = acc_m[pos]
                                acc_m[pos] = g_val if prev is None else prev + g_val
                        elif kind == "o":
                            if cfg.opt_is_batched[pos]:
                                bo_chunks[pos][b_idx] = g_val
                            else:
                                prev = acc_o[pos]
                                acc_o[pos] = g_val if prev is None else prev + g_val
                        elif kind == "s":
                            bs_chunks[pos][b_idx] = g_val
                        elif kind == "dl":
                            bdl_chunks[pos][b_idx] = g_val
                        else:
                            bst_chunks[pos][b_idx] = g_val

                del out, flat, out_tensors, active_ins, active_outs, active_grads

        def _cat_chunks(
            chunks: list[torch.Tensor | None], template: torch.Tensor
        ) -> torch.Tensor | None:
            if all(ch is None for ch in chunks):
                return None
            return torch.cat(
                [
                    ch
                    if ch is not None
                    else torch.zeros(
                        (rs1 - rs0, *template.shape[1:]),
                        dtype=template.dtype,
                        device=template.device,
                    )
                    for ch, (rs0, rs1) in zip(chunks, cfg.rel_batches, strict=True)
                ],
                dim=0,
            )

        grad_models = [
            _cat_chunks(bm_chunks[i], models[i])
            if cfg.model_is_batched[i]
            else acc_m[i]
            for i in range(n_m)
        ]
        grad_opts = [
            _cat_chunks(bo_chunks[i], opts[i]) if cfg.opt_is_batched[i] else acc_o[i]
            for i in range(n_o)
        ]
        grad_srcs = [_cat_chunks(bs_chunks[i], srcs[i]) for i in range(n_s)]
        grad_diff_locs = [_cat_chunks(bdl_chunks[i], diff_locs[i]) for i in range(n_dl)]
        grad_init: list[torch.Tensor | None] = (
            [
                None
                if init_states[i] is None
                else _cat_chunks(bst_chunks[i], init_states[i])
                for i in range(n_state)
            ]
            if cfg.has_init
            else []
        )
        return (None, *grad_models, *grad_opts, *grad_srcs, *grad_diff_locs, *grad_init)


def survey(
    propagator: str | Callable[..., Any],
    *args: Any,
    devices: str | torch.device | Sequence[str | torch.device] = "auto",
    max_shots_per_batch: int | Literal["auto"] = "auto",
    memory_fraction: float = 0.7,
    **kwargs: Any,
) -> PropagatorOutput:
    """Run a multi-shot survey across one or more devices with automatic batching.

    Stability: provisional (see :doc:`/stability`).

    Accepts any Deepwave propagator functional (``deepwave.scalar``), name
    (``"scalar"``), or ``nn.Module`` propagator instance (e.g.
    :class:`~deepwave.Scalar`) together with the propagator's positional and
    keyword arguments. Splits
    shots into micro-batches across ``devices`` (default ``"auto"``, using all
    visible CUDA GPUs when the model resides on CUDA, or the model's device
    otherwise) so arbitrarily large seismic surveys run in a single Python
    process without MPI, ``torchrun``, or manual gradient accumulation loops.

    Both ``loss.backward()`` and ``torch.autograd.grad()`` work transparently
    and produce exact gradients matching a single monolithic call (including
    when combined with ``checkpoint_segments=`` and ``storage=``). Note that
    ``survey`` forwards propagator keyword arguments only: it accepts
    ``checkpoint_segments=``, not ``schedule="revolve"`` or
    ``max_checkpoints=`` (for binomial Revolve checkpointing, call
    :func:`deepwave.checkpointing.revolve` per shot batch instead).

    Args:
        propagator: Deepwave propagator functional, string name, or
            ``PropagatorModule`` instance.
        *args: Positional arguments forwarded to ``propagator``.
        devices: ``"auto"`` (all visible CUDA GPUs when inputs are on CUDA,
            otherwise the primary device), a single device, or an explicit
            sequence such as ``["cuda:0", "cuda:1"]``.
        max_shots_per_batch: Maximum number of shots processed simultaneously
            per device, or ``"auto"`` to size from ``deepwave.plan`` and free
            VRAM.
        memory_fraction: Fraction of free VRAM on the smallest target GPU used
            when ``max_shots_per_batch="auto"`` (default ``0.7``).
        **kwargs: Keyword arguments forwarded to ``propagator``.

    Returns:
        Combined :class:`~deepwave.PropagatorOutput` across all shots on the
        primary model's device.
    """
    if max_shots_per_batch != "auto" and (
        isinstance(max_shots_per_batch, bool)
        or not isinstance(max_shots_per_batch, int)
        or max_shots_per_batch < 1
    ):
        raise DeepwaveValueError(
            "max_shots_per_batch must be a positive int or 'auto', got "
            f"{max_shots_per_batch!r}."
        )
    from deepwave._engine.validation import check_strict_float

    memory_fraction = check_strict_float(
        memory_fraction, "memory_fraction", positive=True, max_value=1.0
    )

    func, spec, arguments = _resolve_propagator_and_args(
        propagator, args, kwargs, caller_name="survey"
    )
    resolve_survey_mappings(spec, arguments)
    sig = inspect.signature(func)
    params = list(sig.parameters)

    for cb_name in ("forward_callback", "backward_callback"):
        if arguments.get(cb_name) is not None:
            raise DeepwaveValueError(
                f"survey() does not support {cb_name}= because shots are "
                "partitioned across micro-batches and devices."
            )

    req_model_names = params[: params.index("grid_spacing")]
    model_tensors = [arguments.pop(n) for n in req_model_names]
    for name, m in zip(req_model_names, model_tensors, strict=True):
        if not isinstance(m, torch.Tensor):
            raise DeepwaveTypeError(
                f"survey(): {name} must be a torch.Tensor, got {type(m).__name__}."
            )
    grid_spacing = arguments.pop("grid_spacing")
    dt = arguments.pop("dt")

    initial_state = arguments.pop("initial_state", None)
    indiv_init = {
        n: arguments.pop(n)
        for n in list(arguments)
        if n.endswith(_INITIAL_FIELD_SUFFIXES) and arguments[n] is not None
    }
    if initial_state is not None and indiv_init:
        raise DeepwaveValueError(
            "Pass either initial_state= or individual initial wavefield "
            "keywords, not both."
        )
    if initial_state is not None and not isinstance(
        initial_state, (PropagatorOutput, Mapping)
    ):
        raise DeepwaveTypeError(
            "initial_state must be a PropagatorOutput or mapping, got "
            f"{type(initial_state).__name__}."
        )

    inferred_ndim: int | None = None
    if isinstance(initial_state, PropagatorOutput):
        if initial_state.info is not None:
            inferred_ndim = int(initial_state.info.ndim)
        elif len(initial_state) > 0 and isinstance(initial_state[0], torch.Tensor):
            inferred_ndim = initial_state[0].ndim - 1
    elif isinstance(initial_state, Mapping):
        aux_in = initial_state.get("auxiliary_state")
        if isinstance(aux_in, AuxiliaryState) and aux_in.ndim is not None:
            inferred_ndim = int(aux_in.ndim)
        else:
            for v in initial_state.values():
                if isinstance(v, torch.Tensor):
                    inferred_ndim = v.ndim - 1
                    break
    elif indiv_init:
        first_init = next(iter(indiv_init.values()))
        if isinstance(first_init, torch.Tensor):
            inferred_ndim = first_init.ndim - 1
    ndim = (
        inferred_ndim
        if inferred_ndim is not None
        else _ndim_of(model_tensors, arguments)
    )

    user_model_set = set(_propagator_user_model_names(spec.name, ndim))
    opt_names = [
        n
        for n in params
        if n in user_model_set
        and n not in req_model_names
        and arguments.get(n) is not None
    ]
    opt_tensors = [arguments.pop(n) for n in opt_names]
    src_names = [
        n
        for n in params
        if n.startswith("source_amplitudes") and arguments.get(n) is not None
    ]
    src_tensors = [arguments.pop(n) for n in src_names]
    shot_kw_names = [
        n
        for n in list(arguments)
        if arguments[n] is not None
        and ("locations" in n or n.startswith("source_mask") or "receiver_mask" in n)
    ]

    model_is_batched = tuple(
        m.ndim == ndim + 1 and m.shape[0] > 1 for m in model_tensors
    )
    opt_is_batched = tuple(o.ndim == ndim + 1 and o.shape[0] > 1 for o in opt_tensors)
    primary_device = model_tensors[0].device

    shot_candidates: list[torch.Tensor] = list(src_tensors)
    for n in shot_kw_names:
        v = arguments[n]
        if isinstance(v, torch.Tensor):
            shot_candidates.append(v)
        elif hasattr(v, "get_locations"):
            shot_candidates.append(v.get_locations())
    shot_candidates.extend(indiv_init.values())
    if isinstance(initial_state, PropagatorOutput):
        shot_candidates.append(initial_state[0])
    elif isinstance(initial_state, Mapping):
        for v in initial_state.values():
            if isinstance(v, torch.Tensor):
                shot_candidates.append(v)
                break
    shot_candidates.extend(
        m for m, is_b in zip(model_tensors, model_is_batched, strict=True) if is_b
    )
    shot_candidates.extend(
        o for o, is_b in zip(opt_tensors, opt_is_batched, strict=True) if is_b
    )
    n_shots = next((int(c.shape[0]) for c in shot_candidates if c.ndim > 0), None)
    if n_shots is None or n_shots == 0:
        return cast(
            "PropagatorOutput",
            func(
                *model_tensors,
                grid_spacing,
                dt,
                **dict(zip(opt_names, opt_tensors, strict=True)),
                **dict(zip(src_names, src_tensors, strict=True)),
                initial_state=initial_state,
                **indiv_init,
                **arguments,
            ),
        )

    target_devices = _resolve_devices(devices, primary_device)
    has_float_locations = any(
        isinstance(arguments.get(n), torch.Tensor)
        and cast("torch.Tensor", arguments[n]).is_floating_point()
        for n in shot_kw_names
    )
    has_bare_init = (
        initial_state is not None or bool(indiv_init)
    ) and auxiliary_state_of(initial_state) is None
    needs_global_plan = (
        (arguments.get("survey_pad") is not None and arguments.get("origin") is None)
        or (
            arguments.get("max_vel") is None
            and (any(model_is_batched) or any(opt_is_batched))
        )
        or (max_shots_per_batch != "auto" and max_shots_per_batch is not None)
        or arguments.get("checkpoint_segments") not in (None, 1)
        or has_float_locations
        or has_bare_init
    )
    planned: Any = None
    if needs_global_plan:
        planned = _plan(
            func,
            *model_tensors,
            grid_spacing,
            dt,
            **dict(zip(opt_names, opt_tensors, strict=True)),
            **dict(zip(src_names, src_tensors, strict=True)),
            initial_state=initial_state,
            **indiv_init,
            **arguments,
        )

    if max_shots_per_batch == "auto":
        cuda_targets = [d for d in target_devices if d.type == "cuda"]
        if cuda_targets:
            min_free = min(torch.cuda.mem_get_info(d)[0] for d in cuda_targets)
            budget = max(1, int(min_free * memory_fraction))
            if planned is not None:
                per_shot = max(
                    1, planned.memory["total_bytes_lower_bound"] // max(1, n_shots)
                )
            else:
                nt_est = (
                    int(arguments["nt"])
                    if arguments.get("nt") is not None
                    else (int(src_tensors[0].shape[-1]) if src_tensors else 1)
                )
                resolved_st = resolve_storage_arguments(
                    arguments.get("storage", STORAGE_DEFAULT),
                    arguments.get("storage_mode"),
                    arguments.get("storage_path"),
                    arguments.get("storage_compression"),
                )
                rg_names = [
                    n
                    for n, t in zip(
                        (*req_model_names, *opt_names),
                        (*model_tensors, *opt_tensors),
                        strict=True,
                    )
                    if t.requires_grad
                ]
                mem_est = estimate_memory(
                    spec.name,
                    tuple(int(s) for s in model_tensors[0].shape[-ndim:]),
                    nt_est,
                    1,
                    dtype=model_tensors[0].dtype,
                    pml_width=arguments.get("pml_width", 20),
                    accuracy=arguments.get("accuracy", 4),
                    storage=Storage(
                        mode=resolved_st.mode,
                        lossy_compression=resolved_st.lossy_compression,
                        dtype=resolved_st.dtype if resolved_st.mode != "none" else None,
                    ),
                    model_gradient_sampling_interval=int(
                        arguments.get("model_gradient_sampling_interval", 1)
                    ),
                    models_requiring_grad=rg_names,
                    q_n_mechanisms=int(arguments.get("q_n_mechanisms", 1)),
                )
                per_shot = max(1, int(mem_est["total_bytes_lower_bound"]))
            even_split = max(1, math.ceil(n_shots / len(target_devices)))
            batch_size = max(1, min(even_split, budget // per_shot))
        else:
            batch_size = max(1, math.ceil(n_shots / len(target_devices)))
    else:
        batch_size = min(n_shots, max_shots_per_batch)

    batches = tuple(
        (s0, min(s0 + batch_size, n_shots)) for s0 in range(0, n_shots, batch_size)
    )
    if len(batches) == 1 and target_devices[0] == primary_device:
        return cast(
            "PropagatorOutput",
            func(
                *model_tensors,
                grid_spacing,
                dt,
                **dict(zip(opt_names, opt_tensors, strict=True)),
                **dict(zip(src_names, src_tensors, strict=True)),
                initial_state=initial_state,
                **indiv_init,
                **arguments,
            ),
        )

    shot_kw_tensors: dict[str, torch.Tensor] = {}
    for n in shot_kw_names:
        val = arguments.pop(n)
        if not isinstance(val, torch.Tensor):
            raise DeepwaveNotImplementedError(
                f"survey() cannot partition a {type(val).__name__} object for "
                f"{n!r} across multiple micro-batches or devices. Pass a "
                "floating-point coordinate tensor directly "
                "(location_interpolation='auto') instead."
            )
        shot_kw_tensors[n] = val

    if arguments.get("pml_freq") is None:
        inherited_pf = inherited_pml_freq(None, auxiliary_state_of(initial_state))
        if inherited_pf is not None:
            arguments["pml_freq"] = inherited_pf
        else:
            nt_override = arguments.get("nt")
            src_for_pf = src_tensors
            if nt_override is not None and not isinstance(nt_override, bool):
                nt_int = int(nt_override)
                if nt_int >= 0:
                    src_for_pf = [
                        t[..., :nt_int] if t.shape[-1] > nt_int else t
                        for t in src_tensors
                    ]
            inferred_pf, inferred_from = _infer_pml_freq(
                _active_source_order(
                    func,
                    dict(zip(src_names, src_for_pf, strict=True)),
                    shot_kw_tensors,
                ),
                dt,
            )
            if planned is not None and planned.info.pml_freq is not None:
                inferred_pf = float(planned.info.pml_freq)
            arguments["pml_freq"] = _InferredPmlFreq(inferred_pf)
            warn_pml_freq_migration(
                inferred_pf, stacklevel=3, inferred_from=inferred_from
            )
    if (
        planned is not None
        and arguments.get("max_vel") is None
        and planned.info.max_vel is not None
    ):
        arguments["max_vel"] = planned.info.max_vel

    cropped_origin: tuple[int, ...] | None = None
    if planned is not None and (
        (arguments.get("survey_pad") is not None and arguments.get("origin") is None)
        or has_bare_init
    ):
        g_origin = tuple(int(o) for o in planned.info.origin)
        g_extent = tuple(int(e) for e in planned.info.extent)
        full_spatial = tuple(int(s) for s in model_tensors[0].shape[-ndim:])
        if g_origin != (0,) * ndim or g_extent != full_spatial:
            crop_sl = (
                ...,
                *(slice(o, o + e) for o, e in zip(g_origin, g_extent, strict=True)),
            )
            model_tensors = [m[crop_sl] for m in model_tensors]
            opt_tensors = [o[crop_sl] for o in opt_tensors]
            for n in list(shot_kw_tensors):
                if "locations" in n:
                    shot_kw_tensors[n] = _shift_locations(shot_kw_tensors[n], g_origin)
            cropped_origin = g_origin
        arguments["survey_pad"] = None
        arguments["origin"] = (0,) * ndim if has_bare_init else None

    diff_loc_names: list[str] = []
    diff_loc_tensors: list[torch.Tensor] = []
    static_shot_kw_tensors: dict[str, torch.Tensor] = {}
    for n, val in shot_kw_tensors.items():
        if "locations" in n and val.is_floating_point() and val.requires_grad:
            diff_loc_names.append(n)
            diff_loc_tensors.append(val)
        else:
            static_shot_kw_tensors[n] = val

    storage_val = arguments.pop("storage", None)
    policy = resolve_storage_arguments(
        STORAGE_DEFAULT if storage_val is None else storage_val,
        arguments.pop("storage_mode", None),
        arguments.pop("storage_path", None),
        arguments.pop("storage_compression", None),
    )
    shard_storage = Storage(
        mode=policy.mode,
        path=policy.path if policy.mode == "disk" else None,
        lossy_compression=policy.lossy_compression,
        dtype=policy.dtype if policy.mode != "none" else None,
    )

    n_mechanisms = (
        int(arguments.get("q_n_mechanisms", 1))
        if spec.name in ("viscoacoustic", "viscoelastic")
        else 1
    )
    state_names = tuple(
        spec._names_for_mechanisms(spec.wavefield_names, ndim, n_mechanisms)  # noqa: SLF001
    )
    public_state_names = dict(spec.public_state_name_map(ndim, n_mechanisms))
    boundary_names = tuple(
        spec._names_for_mechanisms(spec.auxiliary_state_names, ndim, n_mechanisms)  # noqa: SLF001
    )
    internal_state_names = spec.internal_state_name_map(ndim, n_mechanisms)
    boundary_internal = tuple(internal_state_names[n] for n in boundary_names)
    recv_set = receiver_output_names(spec)
    recv_names = tuple(n for n in spec.output_names(ndim) if n in recv_set)

    init_state_tensors: tuple[torch.Tensor | None, ...] = ()
    initial_fingerprint: AuxiliaryState | None = None
    if initial_state is not None or indiv_init:
        state_map: dict[str, Any] = {}
        if initial_state is not None:
            state_map = (
                initial_state.as_dict()
                if isinstance(initial_state, PropagatorOutput)
                else dict(initial_state)
            )
            aux = state_map.pop("auxiliary_state", None)
            validate_caller_initial_state_keys(
                state_map,
                aux,
                spec.name,
                state_names,
                boundary_internal,
                public_state_names,
                recv_set,
            )
            if isinstance(aux, AuxiliaryState):
                initial_fingerprint = (
                    dataclasses.replace(aux, _tensors={}, origin=(0,) * ndim)
                    if cropped_origin is not None
                    else dataclasses.replace(aux, _tensors={})
                )
                state_map.update(aux.as_dict())
        else:
            state_map.update(indiv_init)
        flat_init: list[torch.Tensor | None] = []
        for internal_n in state_names:
            pub_n = public_state_names[internal_n]
            val_init = state_map.get(pub_n)
            if val_init is None and indiv_init:
                val_init = state_map.get(f"{pub_n}_0", state_map.get(internal_n))
            if val_init is not None and not isinstance(val_init, torch.Tensor):
                raise DeepwaveTypeError(
                    f"survey(): initial wavefield {pub_n!r} must be a "
                    f"torch.Tensor, got {type(val_init).__name__}."
                )
            flat_init.append(val_init)
        if has_bare_init and planned is not None:
            # Bare unpadded wavefields have spatial shape equal to the global
            # survey extent; differentiably pre-pad them with the global PML
            # width once here so every micro-batch unambiguously receives the
            # same padded simulation domain with origin=(0, ...).
            g_ext = tuple(int(e) for e in planned.info.extent)
            pml_w = tuple(int(w) for w in planned.info.pml_width)
            padded_sp = tuple(
                g_ext[d] + pml_w[2 * d] + pml_w[2 * d + 1] for d in range(ndim)
            )
            if padded_sp != g_ext:
                rpad = reverse_pad(pml_w)
                flat_init = [
                    torch.nn.functional.pad(t, rpad)
                    if t is not None and tuple(t.shape[1:]) == g_ext
                    else t
                    for t in flat_init
                ]
        init_state_tensors = tuple(flat_init)

    n_active = min(len(target_devices), len(batches))
    base, rem = divmod(len(batches), n_active)
    shards: list[tuple[torch.device, int, int, tuple[tuple[int, int], ...]]] = []
    b_cursor = 0
    for d_idx in range(n_active):
        count = base + (1 if d_idx < rem else 0)
        dev_batches = batches[b_cursor : b_cursor + count]
        b_cursor += count
        dev_s0, dev_s1 = dev_batches[0][0], dev_batches[-1][1]
        rel = tuple((s0 - dev_s0, s1 - dev_s0) for s0, s1 in dev_batches)
        shards.append((target_devices[d_idx], dev_s0, dev_s1, rel))

    check_finite_requested = bool(arguments.get("check_output_finite", True))
    static_kwargs = {
        k: v
        for k, v in arguments.items()
        if sig.parameters[k].default is not v or k in ("pml_freq", "max_vel")
    }
    if check_finite_requested and "check_output_finite" in sig.parameters:
        static_kwargs["check_output_finite"] = False
    no_grad_mode = _no_grad_storage_mode(spec, static_kwargs)
    has_init = len(init_state_tensors) > 0
    grad_active = torch.is_grad_enabled() and _any_requires_grad(
        (
            model_tensors,
            opt_tensors,
            src_tensors,
            diff_loc_tensors,
            init_state_tensors,
        )
    )

    staged = []
    for shard_idx, (dev, dev_s0, dev_s1, rel_batches) in enumerate(shards):
        m_dev = tuple(
            (m[dev_s0:dev_s1] if is_b else m).to(dev)
            for m, is_b in zip(model_tensors, model_is_batched, strict=True)
        )
        o_dev = tuple(
            (o[dev_s0:dev_s1] if is_b else o).to(dev)
            for o, is_b in zip(opt_tensors, opt_is_batched, strict=True)
        )
        s_dev = tuple(s[dev_s0:dev_s1].to(dev) for s in src_tensors)
        dl_dev = tuple(loc[dev_s0:dev_s1].to(dev) for loc in diff_loc_tensors)
        init_dev = (
            tuple(
                t[dev_s0:dev_s1].to(dev) if t is not None else None
                for t in init_state_tensors
            )
            if has_init
            else ()
        )
        dev_cfg = _DeviceChunkConfig(
            func=func,
            spec=spec,
            ndim=ndim,
            n_mechanisms=n_mechanisms,
            grid_spacing=grid_spacing,
            dt=dt,
            device=dev,
            rel_batches=rel_batches,
            model_names=tuple(req_model_names),
            model_is_batched=model_is_batched,
            opt_names=tuple(opt_names),
            opt_is_batched=opt_is_batched,
            src_names=tuple(src_names),
            diff_loc_names=tuple(diff_loc_names),
            state_names=state_names,
            public_state_names=public_state_names,
            boundary_names=boundary_names,
            boundary_internal=boundary_internal,
            recv_names=recv_names,
            static_shot_kw={
                n: v[dev_s0:dev_s1].to(dev) for n, v in static_shot_kw_tensors.items()
            },
            static_kwargs=static_kwargs,
            storage=shard_storage,
            no_grad_storage_mode=no_grad_mode,
            initial_fingerprint=initial_fingerprint,
            has_init=has_init,
            fp_box={},
        )
        staged.append((shard_idx, dev_cfg, m_dev, o_dev, s_dev, dl_dev, init_dev))

    def _run_shard(
        item: Any, entry_ev: Any = None, is_remote: bool = False
    ) -> tuple[int, tuple[torch.Tensor, ...], Any]:
        shard_idx, dcfg, m_d, o_d, s_d, dl_d, init_d = item
        dev_ctx: Any = (
            torch.cuda.device(dcfg.device)
            if is_remote and dcfg.device.type == "cuda"
            else contextlib.nullcontext()
        )
        with dev_ctx:
            if entry_ev is not None:
                _wait_stream_events(dcfg.device, (entry_ev,))
            if grad_active:
                with enable_grad():
                    if len(dcfg.rel_batches) == 1:
                        outs = _run_device_direct_single(
                            dcfg, m_d, o_d, s_d, dl_d, init_d
                        )
                    else:
                        outs = cast(
                            "tuple[torch.Tensor, ...]",
                            apply_autograd(
                                _DeviceChunkFunc,
                                dcfg,
                                *m_d,
                                *o_d,
                                *s_d,
                                *dl_d,
                                *init_d,
                            ),
                        )
            else:
                outs = _run_device_no_grad_batches(dcfg, m_d, o_d, s_d, dl_d, init_d)
            done_ev = _record_stream_event(dcfg.device) if is_remote else None
        return shard_idx, outs, done_ev

    inline_items = [it for it in staged if it[1].device == primary_device]
    remote_items = [it for it in staged if it[1].device != primary_device]
    shard_outputs: list[tuple[torch.Tensor, ...] | None] = [None] * len(staged)
    if remote_items:
        entry_ev = _record_stream_event(primary_device)
        pool = _get_survey_pool(len(remote_items))
        futs = [pool.submit(_run_shard, it, entry_ev, True) for it in remote_items]
        for it in inline_items:
            s_idx, outs, _ = _run_shard(it, None, False)
            shard_outputs[s_idx] = outs
        done_evs = []
        for f in futs:
            s_idx, outs, ev = f.result()
            shard_outputs[s_idx] = outs
            if ev is not None:
                done_evs.append(ev)
        _wait_stream_events(primary_device, done_evs)
    else:
        for it in inline_items:
            s_idx, outs, _ = _run_shard(it, None, False)
            shard_outputs[s_idx] = outs

    n_out = len(state_names) + len(recv_names)
    primary_shards = [
        tuple(t.to(primary_device) for t in cast("tuple[torch.Tensor, ...]", so))
        for so in shard_outputs
    ]
    out_tensors = tuple(
        torch.cat([ps[k] for ps in primary_shards], dim=0) for k in range(n_out)
    )

    first_fp_raw = next(
        (it[1].fp_box["fingerprint"] for it in staged if "fingerprint" in it[1].fp_box),
        None,
    )
    first_fp = _rescale_fingerprint(
        first_fp_raw, n_shots, primary_device, cropped_origin
    )
    if planned is not None:
        run_info = planned.info
    else:
        raw_info = next(
            (it[1].fp_box["info"] for it in staged if "info" in it[1].fp_box), None
        )
        if raw_info is not None:
            info_updates: dict[str, Any] = {}
            if raw_info.device != primary_device:
                info_updates["device"] = primary_device
            if cropped_origin is not None and raw_info.origin != cropped_origin:
                info_updates["origin"] = cropped_origin
            resolved_storage = resolved_storage_for_device(policy, primary_device)
            if raw_info.storage != resolved_storage:
                info_updates["storage"] = resolved_storage
            lossy_used = policy.lossy_compression and policy.mode != "none"
            if raw_info.lossy_compression_used != lossy_used:
                info_updates["lossy_compression_used"] = lossy_used
            if (
                grad_active
                and raw_info.model_gradient_stride is None
                and any(t.requires_grad for t in (*model_tensors, *opt_tensors))
            ):
                info_updates["model_gradient_stride"] = (
                    raw_info.step_ratio * raw_info.model_gradient_sampling_interval
                )
            run_info = (
                dataclasses.replace(raw_info, **info_updates)
                if info_updates
                else raw_info
            )
        else:
            run_info = None

    named = dict(zip(state_names, out_tensors[: len(state_names)], strict=True))
    named.update(zip(recv_names, out_tensors[len(state_names) :], strict=True))
    result = _output_from_flat(spec, ndim, named, first_fp, run_info, n_mechanisms)
    if check_finite_requested:
        res_dict = result.as_dict()
        check_outputs_finite(
            spec.name, list(res_dict.keys()), list(res_dict.values()), result.info
        )
    return result


survey.__annotations__ = {
    "propagator": str | Callable[..., Any],
    "args": Any,
    "devices": str | torch.device | Sequence[str | torch.device],
    "max_shots_per_batch": int | Literal["auto"],
    "memory_fraction": float,
    "kwargs": Any,
    "return": PropagatorOutput,
}
survey.__module__ = "deepwave"
