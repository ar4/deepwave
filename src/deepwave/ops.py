"""Composable differentiable wave-equation primitives for custom PDEs.

This module exposes the spatial operators, boundary fills, sparse survey
operations, and binomial checkpointing loop that underpin Deepwave's built-in
propagators. Researchers can compose them with ordinary PyTorch operations to
prototype new wave equations, rheologies, coupling terms, or imaging conditions
while retaining native CPU/CUDA performance and exact discrete adjoints.

All spatial and survey primitives dispatch to Deepwave's compiled native engine
by default (``backend="auto"`` / ``"compiled"``) and fall back cleanly to
differentiable pure-PyTorch implementations under ``torch.func.vmap``,
``torch.func.jvp``, ``torch.compile``, or ``backend="eager"``.
"""

import ctypes
import dataclasses
import functools
import inspect
import math
import types
from collections.abc import Callable, Sequence
from typing import Any, cast

import torch
import torch.nn.functional as F  # noqa: N812
import torch.utils._pytree as _torch_pytree

from deepwave import _physics
from deepwave._engine import discretise, native, revolve, validation
from deepwave._exceptions import DeepwaveRuntimeError as _DeepwaveRuntimeError
from deepwave._exceptions import DeepwaveTypeError as _DeepwaveTypeError
from deepwave._exceptions import DeepwaveValueError as _DeepwaveValueError

__all__ = [
    "apply_boundary",
    "cpml_profiles",
    "gather",
    "laplacian_cpml",
    "revolve_time_loop",
    "scatter_add",
    "staggered_div_cpml",
    "staggered_grad_cpml",
    "stress_divergence_cpml",
    "symmetric_strain_rate_cpml",
]

_GridSpacing = float | Sequence[float]
_PmlWidth = int | Sequence[int]

# Canonical elastic shear-pair metadata matching dw_elastic_driver.cpp:
# (d1, d2, st_s, mv12, mv21, w12, w21, ms12, ms21).
_EL_PAIRS: tuple[tuple[int, int, int, int, int, int, int, int, int], ...] = (
    (0, 1, 6, 12, 14, 3, 5, 21, 23),
    (0, 2, 7, 13, 16, 4, 7, 22, 25),
    (1, 2, 8, 15, 17, 6, 8, 24, 26),
)


def _elastic_pair_indices(ndim: int) -> list[int]:
    return list(range(0 if ndim == 3 else (2 if ndim == 2 else 3), 3))


# ---------------------------------------------------------------------------
# Shared validation, padding, PML masking, and native DwCall dispatch
# ---------------------------------------------------------------------------


def _should_use_eager(
    backend: str,
    tensors: Sequence[torch.Tensor],
    pml_profiles: Sequence[torch.Tensor] | None = None,
    *,
    extra_transform_tensors: Sequence[torch.Tensor] | None = None,
) -> bool:
    if backend not in ("auto", "compiled", "eager"):
        raise _DeepwaveValueError(
            f"backend must be 'auto', 'compiled', or 'eager'; got {backend!r}."
        )
    all_t = [*tensors, *(pml_profiles or ())]
    if any(not t.is_floating_point() for t in all_t):
        bad = next(t.dtype for t in all_t if not t.is_floating_point())
        raise _DeepwaveTypeError(
            f"deepwave.ops requires real floating-point tensors, got {bad}."
        )
    if backend == "eager":
        return True
    xform_t = [*all_t, *(extra_transform_tensors or ())]
    in_xform = validation.in_functorch_or_fwd_ad() or (
        not torch.compiler.is_compiling()
        and (
            any(validation.is_inside_vmap(t) for t in xform_t)
            or any(validation.unpack_dual(t).tangent is not None for t in xform_t)
        )
    )
    if in_xform:
        if backend == "compiled":
            raise _DeepwaveRuntimeError(
                "backend='compiled' does not support torch.func / forward-AD; use "
                "'auto' or 'eager'."
            )
        return True
    if pml_profiles is not None and any(p.requires_grad for p in pml_profiles):
        if backend == "compiled":
            raise _DeepwaveRuntimeError(
                "backend='compiled' does not differentiate pml_profiles; use 'auto' or "
                "'eager'."
            )
        return True
    if any(t.dtype not in (torch.float32, torch.float64) for t in all_t):
        if backend == "compiled":
            raise _DeepwaveValueError(
                "backend='compiled' requires float32 or float64 tensors."
            )
        return True
    if any(t.is_cuda for t in all_t) and not native.cuda_available():
        if backend == "compiled":
            raise _DeepwaveRuntimeError(
                "CUDA native backend is unavailable on this installation."
            )
        return True
    return False


def _validate_spatial_shape(
    shape: Sequence[int],
    accuracy: int,
    op_name: str,
    *,
    min_per_axis: Sequence[int] | None = None,
) -> None:
    dmin = 2 * (accuracy // 2) + 1
    for ax, size in enumerate(shape):
        req = min_per_axis[ax] if min_per_axis is not None else dmin
        if size < req:
            raise _DeepwaveValueError(
                f"{op_name}: spatial axis {ax} has size {size}, "
                f"but accuracy={accuracy} requires >= {req}."
            )


def _validate_tensor_group(
    tensors: Sequence[torch.Tensor],
    ref: torch.Tensor,
    name: str,
    expected_len: int | None = None,
) -> None:
    if expected_len is not None and len(tensors) != expected_len:
        raise _DeepwaveValueError(
            f"{name} must have length {expected_len}, got {len(tensors)}."
        )
    for idx, t in enumerate(tensors):
        if not isinstance(t, torch.Tensor):
            raise _DeepwaveTypeError(
                f"{name}[{idx}] must be a torch.Tensor, got {type(t).__name__}."
            )
        if tuple(t.shape) != tuple(ref.shape):
            raise _DeepwaveValueError(
                f"{name}[{idx}] shape {tuple(t.shape)} must match field shape "
                f"{tuple(ref.shape)}."
            )
        if t.dtype != ref.dtype or t.device != ref.device:
            raise _DeepwaveValueError(
                f"{name}[{idx}] ({t.dtype}, {t.device}) must match field ({ref.dtype}, "
                f"{ref.device})."
            )


def _require_tensor(val: Any, name: str) -> torch.Tensor:
    if not isinstance(val, torch.Tensor):
        raise _DeepwaveTypeError(
            f"{name} must be a torch.Tensor, got {type(val).__name__}."
        )
    return val


def _require_tensor_sequence(val: Any, name: str) -> Sequence[torch.Tensor]:
    if isinstance(val, (torch.Tensor, str, bytes)) or not isinstance(val, Sequence):
        raise _DeepwaveTypeError(
            f"{name} must be a sequence of torch.Tensor, got {type(val).__name__}."
        )
    for idx, item in enumerate(val):
        if not isinstance(item, torch.Tensor):
            raise _DeepwaveTypeError(
                f"{name}[{idx}] must be a torch.Tensor, got {type(item).__name__}."
            )
    return val


def _differentiable_linear_backward(
    fn: Callable[[list[torch.Tensor]], tuple[torch.Tensor, ...]],
    like_tensors: Sequence[torch.Tensor],
    grad_outputs: Sequence[torch.Tensor],
) -> tuple[torch.Tensor, ...]:
    dummies = [torch.zeros_like(t.detach(), requires_grad=True) for t in like_tensors]
    with validation.enable_grad():
        outs = fn(dummies)
    grads = torch.autograd.grad(
        outs, dummies, grad_outputs=grad_outputs, create_graph=True, allow_unused=True
    )
    return tuple(
        g if g is not None else torch.zeros_like(d)
        for g, d in zip(grads, dummies, strict=True)
    )


def _zero_pml_profiles(
    ndim: int, shape: Sequence[int], dtype: torch.dtype, device: torch.device, k: int
) -> list[torch.Tensor]:
    return [
        torch.zeros(shape[a], dtype=dtype, device=device)
        for a in range(ndim)
        for _ in range(k)
    ]


def _validate_pml_profiles(
    profs: Sequence[torch.Tensor],
    ndim: int,
    shape: Sequence[int],
    count_per_axis: int,
    mpml: bool,
    *,
    dtype: torch.dtype | None = None,
    device: torch.device | None = None,
) -> None:
    profs = _require_tensor_sequence(profs, "pml_profiles")
    expected = count_per_axis * ndim
    if len(profs) != expected:
        raise _DeepwaveValueError(
            f"pml_profiles must have length {expected}, got {len(profs)}."
        )
    if mpml and ndim < 2:
        raise _DeepwaveValueError(
            "mpml=True requires at least 2 spatial dimensions (ndim >= 2)."
        )
    spatial = tuple(int(s) for s in shape)
    for ax in range(ndim):
        allowed_1d = {
            (spatial[ax],),
            tuple(spatial[ax] if d == ax else 1 for d in range(ndim)),
            (1, *(spatial[ax] if d == ax else 1 for d in range(ndim))),
        }
        for k in range(count_per_axis):
            idx = ax * count_per_axis + k
            p = profs[idx]
            if dtype is not None and p.dtype != dtype:
                raise _DeepwaveValueError(
                    f"pml_profiles[{idx}] dtype {p.dtype} must match field dtype "
                    f"{dtype}."
                )
            if device is not None and p.device != device:
                raise _DeepwaveValueError(
                    f"pml_profiles[{idx}] device {p.device} must match field device "
                    f"{device}."
                )
            if mpml:
                if tuple(p.shape) not in (spatial, (1, *spatial)):
                    raise _DeepwaveValueError(
                        f"M-PML profile {idx} must have shape {spatial} or "
                        f"{(1, *spatial)}, got {tuple(p.shape)}."
                    )
            elif tuple(p.shape) not in allowed_1d:
                raise _DeepwaveValueError(
                    f"1-D C-PML profile {idx} for axis {ax} must have shape "
                    f"{(spatial[ax],)} or broadcast shape "
                    f"{(1, *(spatial[ax] if d == ax else 1 for d in range(ndim)))}, "
                    f"got {tuple(p.shape)} (pass mpml=True for M-PML)."
                )


def _bcast_prof(p: torch.Tensor, ndim: int, axis: int, mpml: bool) -> torch.Tensor:
    if mpml:
        return p.unsqueeze(0) if p.ndim == ndim else p
    sh = [1] * (ndim + 1)
    sh[1 + axis] = p.numel()
    return p.reshape(sh)


def _slice_prof(
    p: torch.Tensor,
    ndim: int,
    axis: int,
    mpml: bool,
    lo: Sequence[int],
    hi: Sequence[int],
) -> torch.Tensor:
    bp = _bcast_prof(p, ndim, axis, mpml)
    if mpml:
        sl_mpml = (slice(None), *(slice(a, b) for a, b in zip(lo, hi, strict=True)))
        return bp[sl_mpml]
    sl = [slice(None)] * (ndim + 1)
    sl[1 + axis] = slice(lo[axis], hi[axis])
    return bp[tuple(sl)]


def _pml_mask(
    shape: Sequence[int],
    ndim: int,
    axis: int,
    pml_lo: Sequence[int],
    pml_hi: Sequence[int],
    mpml: bool,
    device: torch.device,
) -> torch.Tensor:
    def _1d(a: int) -> torch.Tensor:
        idx = torch.arange(shape[a], device=device)
        sh = [1] * (ndim + 1)
        sh[1 + a] = shape[a]
        return ((idx < pml_lo[a]) | (idx >= pml_hi[a])).view(*sh)

    if not mpml:
        return _1d(axis)
    m = _1d(0)
    for a in range(1, ndim):
        m = m | _1d(a)
    return m


def _slice_mask(
    mask: torch.Tensor, lo: Sequence[int], hi: Sequence[int]
) -> torch.Tensor:
    sl = (
        slice(None),
        *(
            slice(a, b) if mask.shape[1 + d] > 1 else slice(None)
            for d, (a, b) in enumerate(zip(lo, hi, strict=True))
        ),
    )
    return mask[sl]


def _embed(
    inner: torch.Tensor, full_shape: Sequence[int], lo: Sequence[int], hi: Sequence[int]
) -> torch.Tensor:
    pad: list[int] = []
    for d in range(len(full_shape) - 1, -1, -1):
        pad.extend((int(lo[d]), int(full_shape[d]) - int(hi[d])))
    return F.pad(inner, pad)


def _zero_outside_box(
    t: torch.Tensor, lo: Sequence[int], hi: Sequence[int]
) -> torch.Tensor:
    sl = (slice(None), *(slice(a, b) for a, b in zip(lo, hi, strict=True)))
    return _embed(t[sl], t.shape[1:], lo, hi)


def _mask_box(
    t: torch.Tensor, mask: torch.Tensor, lo: Sequence[int], hi: Sequence[int]
) -> torch.Tensor:
    return _zero_outside_box(
        torch.where(mask, t.contiguous(), torch.zeros_like(t)), lo, hi
    )


def _pad_spatial(t: torch.Tensor, pad: int) -> torch.Tensor:
    return F.pad(t, [pad, pad] * (t.ndim - 1)).contiguous()


def _unpad_spatial(t: torch.Tensor, pad: int) -> torch.Tensor:
    sl = (slice(None), *(slice(pad, s - pad) for s in t.shape[1:]))
    return t[sl].clone(memory_format=torch.contiguous_format)


def _mask_profile(
    prof: torch.Tensor,
    ndim: int,
    axis: int,
    pml_lo: Sequence[int],
    pml_hi: Sequence[int],
    mpml: bool,
    shape: Sequence[int],
) -> torch.Tensor:
    if not mpml:
        idx = torch.arange(shape[axis], device=prof.device)
        p1 = prof.reshape(-1)
        return torch.where(
            (idx < pml_lo[axis]) | (idx >= pml_hi[axis]), p1, torch.zeros_like(p1)
        )
    mask = _pml_mask(shape, ndim, axis, pml_lo, pml_hi, True, prof.device).squeeze(0)
    p = prof.squeeze(0) if prof.ndim == ndim + 1 else prof
    return torch.where(mask, p, torch.zeros_like(p))


def _pad_profile(
    prof: torch.Tensor, pad: int, mpml: bool, ndim: int = 1
) -> torch.Tensor:
    return (
        F.pad(prof, [pad, pad] * ndim).contiguous()
        if mpml
        else F.pad(prof.reshape(-1), (pad, pad)).contiguous()
    )


def _scalar_pml_bounds(
    shape: Sequence[int], pw: Sequence[int], pad: int
) -> tuple[list[int], list[int]]:
    lo = [min(int(pw[2 * a]) + 2 * pad, shape[a] - pad) for a in range(len(shape))]
    hi = [
        max(lo[a], shape[a] - int(pw[2 * a + 1]) - 2 * pad) for a in range(len(shape))
    ]
    return lo, hi


def _mask_scalar_profiles(
    profs: Sequence[torch.Tensor],
    ndim: int,
    shape: Sequence[int],
    lo: Sequence[int],
    hi: Sequence[int],
    pad: int,
) -> list[torch.Tensor]:
    a_lo = [lo[d] if lo[d] >= hi[d] else max(0, lo[d] - pad) for d in range(ndim)]
    a_hi = [
        hi[d] if lo[d] >= hi[d] else min(shape[d], hi[d] + pad) for d in range(ndim)
    ]
    return [
        _mask_profile(
            p,
            ndim,
            i // 3,
            a_lo if i % 3 == 0 else lo,
            a_hi if i % 3 == 0 else hi,
            False,
            shape,
        )
        for i, p in enumerate(profs)
    ]


def _stag_pml_bounds(
    shape: Sequence[int], pw: Sequence[int], pad: int
) -> tuple[list[int], list[int], list[int]]:
    lo, hi, h_hi = [], [], []
    for a, s in enumerate(shape):
        ie, pw0, pw1 = s - pad + 1, int(pw[2 * a]), int(pw[2 * a + 1])
        la = min(pad + pw0, ie) if pw0 > 0 else pad
        ha = max(la, ie - pw1) if pw1 > 0 else ie
        lo.append(la)
        hi.append(ha)
        h_hi.append(max(la, ha - 1))
    return lo, hi, h_hi


def _cpml_eager_update(
    d_in: torch.Tensor,
    mem: torch.Tensor,
    a_prof: torch.Tensor,
    b_prof: torch.Tensor,
    ndim: int,
    axis: int,
    pml_lo: Sequence[int],
    pml_hi: Sequence[int],
    mpml: bool,
    shape: Sequence[int],
    lo: Sequence[int],
    hi: Sequence[int],
) -> tuple[torch.Tensor, torch.Tensor]:
    sl = (slice(None), *(slice(x, y) for x, y in zip(lo, hi, strict=True)))
    ap = _slice_prof(a_prof, ndim, axis, mpml, lo, hi)
    bp = _slice_prof(b_prof, ndim, axis, mpml, lo, hi)
    mask = _slice_mask(
        _pml_mask(shape, ndim, axis, pml_lo, pml_hi, mpml, d_in.device), lo, hi
    )
    m_in = torch.where(mask, ap * mem[sl] + bp * d_in, torch.zeros_like(d_in))
    return d_in + m_in, _embed(m_in, shape, lo, hi)


def _build_op_grid(
    *,
    core: int,
    ndim: int,
    shape: Sequence[int],
    accuracy: int,
    dtype: torch.dtype,
    device: torch.device,
    pml_width: list[int],
    grid_spacing: list[float],
    n_shots: int,
    is_mpml: bool = False,
    bc: list[int] | None = None,
) -> native.DwGrid:
    bc_be = (
        ([bc[2 * a] for a in range(ndim)] + [bc[2 * a + 1] for a in range(ndim)])
        if bc is not None
        else [0] * (2 * ndim)
    )
    g = native._build_grid(  # noqa: SLF001
        core=core,
        ndim=ndim,
        dims=tuple(int(s) for s in shape),
        accuracy=accuracy,
        dtype=dtype,
        device=device,
        pml_width=pml_width,
        bc_begins_ends=bc_be,
        grid_spacing=grid_spacing,
        dt=0.0,
        n_shots=n_shots,
        nt=1,
        start_t=0,
        step_ratio=1,
        n_threads=torch.get_num_threads(),
        stream=int(torch.cuda.current_stream(device).cuda_stream)
        if device.type == "cuda"
        else 0,
        is_mpml=is_mpml,
    )
    if core == native.DW_CORE_SCALAR and not any(pml_width):
        pad = accuracy // 2
        for a in range(ndim):
            ax3 = 3 - ndim + a
            g.pml_lo[ax3] = g.pml_b_lo[ax3] = pad
            g.pml_hi[ax3] = g.pml_b_hi[ax3] = int(shape[a]) - pad
    return g


def _dispatch_native_op(
    op_id: int,
    *,
    core: int,
    rheology: int,
    direction: int,
    ndim: int,
    shape: Sequence[int],
    accuracy: int,
    dtype: torch.dtype,
    device: torch.device,
    pml_width: list[int],
    grid_spacing: list[float],
    n_shots: int,
    state: Sequence[torch.Tensor | None],
    work: Sequence[torch.Tensor | None] = (),
    profiles: Sequence[torch.Tensor | None] = (),
    profiles_ptrs: Any = None,
    n_profiles_override: int | None = None,
    is_mpml: bool = False,
    bc: list[int] | None = None,
    label: str = "op",
    keep: tuple[Any, ...] = (),
) -> None:
    st_ptrs = native._void_array(state)  # noqa: SLF001
    work_ptrs = native._void_array(work) if work else None  # noqa: SLF001
    if profiles_ptrs is None and profiles:
        profiles_ptrs = native._void_array(profiles)  # noqa: SLF001
    call = native.DwCall(
        abi_version=native.DW_ABI_VERSION,
        core=core,
        rheology=rheology,
        direction=direction,
        flags=0,
        grid=_build_op_grid(
            core=core,
            ndim=ndim,
            shape=shape,
            accuracy=accuracy,
            dtype=dtype,
            device=device,
            pml_width=pml_width,
            grid_spacing=grid_spacing,
            n_shots=n_shots,
            is_mpml=is_mpml,
            bc=bc,
        ),
        n_state=len(state),
        state=st_ptrs,
        n_profiles=len(profiles)
        if n_profiles_override is None
        else n_profiles_override,
        profiles=profiles_ptrs,
        n_work=len(work),
        work=work_ptrs,
    )
    _keep = (state, work, profiles, keep)
    rc = native.op_apply(op_id, call)
    del _keep
    if rc != 0:
        raise _DeepwaveRuntimeError(f"{label} failed with status {rc}.")


# ---------------------------------------------------------------------------
# Unified spatial CPML autograd wrapper & descriptor registry
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class _SpatialOpSpec:
    name: str
    n_profiles_per_axis: int
    n_fields_fn: Callable[[int], int]
    n_mem_fn: Callable[[int], int]
    n_outputs_fn: Callable[[int, bool], int]
    eager_flat: Callable[..., tuple[torch.Tensor, ...]]
    native_fwd: Callable[..., tuple[tuple[torch.Tensor, ...], list[torch.Tensor]]]
    native_bwd: Callable[..., tuple[torch.Tensor, ...]]


class _SpatialCpmlFunc(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        op_name: str,
        grid_spacing: list[float],
        accuracy: int,
        pml_width: list[int],
        has_pml: bool,
        mpml: bool,
        ndim: int,
        *rest: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        spec = _SPATIAL_OPS[op_name]
        n_f, n_p = (
            spec.n_fields_fn(ndim),
            (spec.n_profiles_per_axis * ndim if has_pml else 0),
        )
        outs, saved_profs = spec.native_fwd(
            [t.contiguous() for t in rest[:n_f]],
            list(rest[n_f : n_f + n_p]),
            list(rest[n_f + n_p :]) if has_pml else [],
            grid_spacing,
            accuracy,
            pml_width,
            has_pml,
            mpml,
            ndim,
        )
        ctx.op_name, ctx.grid_spacing, ctx.accuracy = op_name, grid_spacing, accuracy
        ctx.pml_width, ctx.has_pml, ctx.mpml, ctx.ndim = pml_width, has_pml, mpml, ndim
        ctx.save_for_backward(*(saved_profs if has_pml else ()))
        return outs

    @staticmethod
    def backward(
        ctx: Any, *grad_outputs: torch.Tensor
    ) -> tuple[torch.Tensor | None, ...]:
        spec = _SPATIAL_OPS[ctx.op_name]
        ndim, has_pml = ctx.ndim, ctx.has_pml
        n_f, n_p = (
            spec.n_fields_fn(ndim),
            (spec.n_profiles_per_axis * ndim if has_pml else 0),
        )
        saved_profs = list(ctx.saved_tensors)
        if torch.is_grad_enabled():
            n_in = n_f + (spec.n_mem_fn(ndim) if has_pml else 0)
            grads = _differentiable_linear_backward(
                lambda xs: spec.eager_flat(
                    xs,
                    ctx.grid_spacing,
                    ctx.accuracy,
                    ctx.pml_width,
                    saved_profs if has_pml else None,
                    has_pml,
                    ctx.mpml,
                    ndim,
                ),
                [grad_outputs[0]] * n_in,
                grad_outputs,
            )
        else:
            grads = spec.native_bwd(
                grad_outputs,
                saved_profs,
                ctx.grid_spacing,
                ctx.accuracy,
                ctx.pml_width,
                has_pml,
                ctx.mpml,
                ndim,
            )
        lead = (None,) * 7
        return (
            (*lead, *grads[:n_f], *([None] * n_p), *grads[n_f:])
            if has_pml
            else (*lead, *grads[:n_f])
        )


def _prepare_and_run_spatial(
    op_name: str,
    fields: Sequence[torch.Tensor],
    grid_spacing: _GridSpacing,
    accuracy: int,
    pml_width: _PmlWidth | None,
    pml_profiles: Sequence[torch.Tensor] | None,
    mem_groups: Sequence[tuple[str, Sequence[torch.Tensor] | None, int]],
    mpml: bool,
    backend: str,
) -> tuple[tuple[torch.Tensor, ...], bool]:
    spec = _SPATIAL_OPS[op_name]
    ref = fields[0]
    ndim = ref.ndim - 1
    accuracy = discretise.set_accuracy(accuracy)
    _validate_spatial_shape(ref.shape[1:], accuracy, op_name)
    gs = [float(x) for x in discretise.set_grid_spacing(grid_spacing, ndim)]
    if pml_width is None:
        if pml_profiles is not None:
            raise _DeepwaveValueError(
                f"{op_name}: pml_width must be specified when pml_profiles is "
                "provided (pass pml_width=0 explicitly to disable PML)."
            )
        pml_width = 0
    pw = discretise.set_pml_width(pml_width, ndim)
    has_pml = pml_profiles is not None and any(w > 0 for w in pw)
    if pml_profiles is not None:
        _validate_pml_profiles(
            pml_profiles,
            ndim,
            ref.shape[1:],
            spec.n_profiles_per_axis,
            mpml,
            dtype=ref.dtype,
            device=ref.device,
        )
    mem_list: list[torch.Tensor] = []
    if has_pml and pml_profiles is not None:
        for mname, seq, count in mem_groups:
            if seq is not None:
                _validate_tensor_group(seq, ref, mname, count)
                mem_list.extend(seq)
            else:
                mem_list.extend(torch.zeros_like(ref) for _ in range(count))
    if _should_use_eager(
        backend, [*fields, *mem_list], pml_profiles if has_pml else None
    ):
        return spec.eager_flat(
            [*fields, *mem_list] if has_pml else list(fields),
            gs,
            accuracy,
            pw,
            list(pml_profiles) if pml_profiles is not None else None,
            has_pml,
            mpml,
            ndim,
        ), has_pml
    if torch.compiler.is_compiling():
        from deepwave._engine import custom_ops

        return tuple(
            custom_ops._ops_spatial_fwd_op(  # noqa: SLF001
                op_name,
                gs,
                accuracy,
                pw,
                has_pml,
                mpml,
                ndim,
                [0],
                0,
                list(pml_profiles) if (has_pml and pml_profiles) else [],
                [*fields, *mem_list] if has_pml else list(fields),
            )
        ), has_pml
    rest = (
        [*fields, *pml_profiles, *mem_list]
        if (has_pml and pml_profiles is not None)
        else list(fields)
    )
    return cast(
        "tuple[torch.Tensor, ...]",
        validation.apply_autograd(
            _SpatialCpmlFunc, op_name, gs, accuracy, pw, has_pml, mpml, ndim, *rest
        ),
    ), has_pml


# ---------------------------------------------------------------------------
# 1. Nodal Laplacian with optional C-PML (Core 1)
# ---------------------------------------------------------------------------


def _laplacian_eager(
    xs: list[torch.Tensor],
    gs: list[float],
    acc: int,
    pw: list[int],
    profs: list[torch.Tensor] | None,
    has_pml: bool,
    mpml: bool,
    ndim: int,
) -> tuple[torch.Tensor, ...]:
    del mpml
    u, pad = xs[0], acc // 2
    shape, rd, rd2 = u.shape[1:], [1.0 / d for d in gs], [1.0 / (d * d) for d in gs]
    lo, hi = [pad] * ndim, [s - pad for s in shape]
    sl = (slice(None), *(slice(a, b) for a, b in zip(lo, hi, strict=True)))
    pml_lo, pml_hi = _scalar_pml_bounds(shape, pw, pad)
    mprofs = (
        _mask_scalar_profiles(profs, ndim, shape, pml_lo, pml_hi, pad)
        if (has_pml and profs is not None)
        else None
    )
    psi, zeta = (xs[1 : 1 + ndim], xs[1 + ndim :]) if has_pml else ([], [])
    lap_in: torch.Tensor | None = None
    psi_n: list[torch.Tensor] = []
    zeta_n: list[torch.Tensor] = []
    for a in range(ndim):
        d2u = _physics.reg_diff2(u, a, acc, rd2[a], ndim)[sl]
        if mprofs is None:
            term = d2u
        else:
            a_p = _bcast_prof(mprofs[3 * a], ndim, a, False)
            d1u = _physics.reg_diff1(u, a, acc, rd[a], ndim)[sl]
            d1apsi = _physics.reg_diff1(a_p * psi[a], a, acc, rd[a], ndim)[sl]
            a_in = _slice_prof(mprofs[3 * a], ndim, a, False, lo, hi)
            b_in = _slice_prof(mprofs[3 * a + 1], ndim, a, False, lo, hi)
            db_in = _slice_prof(mprofs[3 * a + 2], ndim, a, False, lo, hi)
            mask = _slice_mask(
                _pml_mask(shape, ndim, a, pml_lo, pml_hi, False, u.device), lo, hi
            )
            tmp = (1.0 + b_in) * d2u + db_in * d1u + d1apsi
            psi_n.append(
                _embed(
                    torch.where(mask, b_in * d1u + a_in * psi[a][sl], 0.0),
                    shape,
                    lo,
                    hi,
                )
            )
            zeta_n.append(
                _embed(
                    torch.where(mask, b_in * tmp + a_in * zeta[a][sl], 0.0),
                    shape,
                    lo,
                    hi,
                )
            )
            term = torch.where(mask, (1.0 + b_in) * tmp + a_in * zeta[a][sl], d2u)
        lap_in = term if lap_in is None else lap_in + term
    lap = _embed(lap_in, shape, lo, hi) if lap_in is not None else torch.zeros_like(u)
    return (lap, *psi_n, *zeta_n) if has_pml else (lap,)


def _laplacian_native_fwd(
    fields: list[torch.Tensor],
    profs: list[torch.Tensor],
    mem: list[torch.Tensor],
    gs: list[float],
    acc: int,
    pw: list[int],
    has_pml: bool,
    mpml: bool,
    ndim: int,
) -> tuple[tuple[torch.Tensor, ...], list[torch.Tensor]]:
    del mpml
    u, pad = fields[0], acc // 2
    shape, out = u.shape[1:], torch.zeros_like(u)
    st: list[torch.Tensor | None] = [None] * 14
    st[0], st[1] = u, out
    if has_pml:
        pml_lo, pml_hi = _scalar_pml_bounds(shape, pw, pad)
        mprofs = _mask_scalar_profiles(profs, ndim, shape, pml_lo, pml_hi, pad)
        lo, hi = [pad] * ndim, [s - pad for s in shape]
        psi_n, zeta_n = [torch.zeros_like(u) for _ in range(ndim)], []
        for a in range(ndim):
            mask = _pml_mask(shape, ndim, a, pml_lo, pml_hi, False, u.device)
            zn = _mask_box(mem[ndim + a], mask, lo, hi)
            zeta_n.append(zn)
            base = 2 + 4 * (3 - ndim + a)
            st[base], st[base + 1], st[base + 2] = mem[a].contiguous(), psi_n[a], zn
    else:
        mprofs, psi_n, zeta_n = (
            _zero_pml_profiles(ndim, shape, u.dtype, u.device, 3),
            [],
            [],
        )
    pkeep, pptrs = native._pack_profiles_scalar(ndim, mprofs)  # noqa: SLF001
    _dispatch_native_op(
        native.DW_OP_LAPLACIAN_CPML,
        core=native.DW_CORE_SCALAR,
        rheology=native.DW_RHEO_SCALAR,
        direction=native.DW_FWD,
        ndim=ndim,
        shape=shape,
        accuracy=acc,
        dtype=u.dtype,
        device=u.device,
        pml_width=pw if has_pml else [0] * (2 * ndim),
        grid_spacing=gs,
        n_shots=u.shape[0],
        state=st,
        profiles_ptrs=pptrs,
        n_profiles_override=9,
        label="laplacian_cpml",
        keep=(pkeep,),
    )
    return ((out, *psi_n, *zeta_n) if has_pml else (out,)), mprofs


def _laplacian_native_bwd(
    grad_outputs: Sequence[torch.Tensor],
    saved_profs: list[torch.Tensor],
    gs: list[float],
    acc: int,
    pw: list[int],
    has_pml: bool,
    mpml: bool,
    ndim: int,
) -> tuple[torch.Tensor, ...]:
    del mpml
    pad, g_out = acc // 2, grad_outputs[0]
    shape = g_out.shape[1:]
    lo, hi = [pad] * ndim, [s - pad for s in shape]
    q = _pad_spatial(_zero_outside_box(g_out.contiguous(), lo, hi), pad)
    pad_shape, zeros, grad_u = q.shape[1:], torch.zeros_like(q), torch.zeros_like(q)
    st: list[torch.Tensor | None] = [None] * 14
    st[0], st[1] = zeros, grad_u
    if has_pml:
        pml_lo, pml_hi = _scalar_pml_bounds(shape, pw, pad)
        mprofs = [
            _pad_profile(p, pad, False)
            for p in _mask_scalar_profiles(
                saved_profs, ndim, shape, pml_lo, pml_hi, pad
            )
        ]
        g_psi_out, g_zeta_out = (
            [torch.zeros_like(q) for _ in range(ndim)],
            [torch.zeros_like(q) for _ in range(ndim)],
        )
        for a in range(ndim):
            mask = _pml_mask(shape, ndim, a, pml_lo, pml_hi, False, q.device)
            base = 2 + 4 * (3 - ndim + a)
            st[base] = _pad_spatial(_mask_box(grad_outputs[1 + a], mask, lo, hi), pad)
            st[base + 1] = g_psi_out[a]
            st[base + 2] = _pad_spatial(
                _mask_box(grad_outputs[1 + ndim + a], mask, lo, hi), pad
            )
            st[base + 3] = g_zeta_out[a]
        pw_bwd = [w + pad for w in pw]
    else:
        mprofs, g_psi_out, g_zeta_out, pw_bwd = (
            _zero_pml_profiles(ndim, pad_shape, q.dtype, q.device, 3),
            [],
            [],
            [0] * (2 * ndim),
        )
    pkeep, pptrs = native._pack_profiles_scalar(ndim, mprofs)  # noqa: SLF001
    _dispatch_native_op(
        native.DW_OP_LAPLACIAN_CPML_ADJ,
        core=native.DW_CORE_SCALAR,
        rheology=native.DW_RHEO_SCALAR,
        direction=native.DW_BWD,
        ndim=ndim,
        shape=pad_shape,
        accuracy=acc,
        dtype=q.dtype,
        device=q.device,
        pml_width=pw_bwd,
        grid_spacing=gs,
        n_shots=g_out.shape[0],
        state=st,
        work=[q, zeros],
        profiles_ptrs=pptrs,
        n_profiles_override=9,
        label="laplacian_cpml backward",
        keep=(pkeep,),
    )
    gu = _unpad_spatial(grad_u, pad)
    return (
        (
            gu,
            *(_unpad_spatial(g, pad) for g in g_psi_out),
            *(_unpad_spatial(g, pad) for g in g_zeta_out),
        )
        if has_pml
        else (gu,)
    )


def laplacian_cpml(
    field: torch.Tensor,
    grid_spacing: _GridSpacing,
    *,
    accuracy: int = 4,
    pml_profiles: Sequence[torch.Tensor] | None = None,
    pml_width: _PmlWidth | None = None,
    psi: Sequence[torch.Tensor] | None = None,
    zeta: Sequence[torch.Tensor] | None = None,
    backend: str = "auto",
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
    """Apply the nodal finite-difference Laplacian with optional C-PML.

    Args:
        field: Input wavefield of shape ``[n_shots, *grid_shape]`` (1-D, 2-D,
            or 3-D spatial grid).
        grid_spacing: Cell spacing (scalar or length-``ndim`` sequence).
        accuracy: Finite-difference spatial accuracy order (2, 4, 6, or 8).
        pml_profiles: Optional length-``3 * ndim`` sequence
            ``[a_0, b_0, db_0, a_1, b_1, db_1, ...]`` of 1-D C-PML profiles
            (e.g. from ``deepwave.ops.cpml_profiles``). When ``None``, computes
            the plain interior Laplacian with no PML memory.
        pml_width: PML thickness in cells (int or length-``2 * ndim``).
        psi: Optional sequence of ``ndim`` first-derivative PML memory tensors.
            Defaults to zeros when ``pml_profiles`` is given.
        zeta: Optional sequence of ``ndim`` second-derivative PML memory
            tensors. Defaults to zeros when ``pml_profiles`` is given.
        backend: ``"auto"``, ``"compiled"``, or ``"eager"``.

    Returns:
        ``(laplacian, psi_next, zeta_next)``. When ``pml_profiles`` is ``None``,
        ``psi_next`` and ``zeta_next`` are empty tuples.
    """
    field = _require_tensor(field, "field")
    ndim = field.ndim - 1
    if ndim not in (1, 2, 3):
        raise _DeepwaveValueError(
            "field must have shape [n_shots, *spatial] with 1..3 spatial dims; got "
            f"{tuple(field.shape)}."
        )
    res, has_pml = _prepare_and_run_spatial(
        "laplacian",
        [field],
        grid_spacing,
        accuracy,
        pml_width,
        pml_profiles,
        [("psi", psi, ndim), ("zeta", zeta, ndim)],
        False,
        backend,
    )
    return (
        (res[0], tuple(res[1 : 1 + ndim]), tuple(res[1 + ndim : 1 + 2 * ndim]))
        if has_pml
        else (res[0], (), ())
    )


# ---------------------------------------------------------------------------
# 2. Staggered gradient & divergence (Core 2)
# ---------------------------------------------------------------------------


def _staggered_grad_eager(
    xs: list[torch.Tensor],
    gs: list[float],
    acc: int,
    pw: list[int],
    profs: list[torch.Tensor] | None,
    has_pml: bool,
    mpml: bool,
    ndim: int,
) -> tuple[torch.Tensor, ...]:
    p, pad = xs[0], acc // 2
    shape, rd = p.shape[1:], [1.0 / d for d in gs]
    lo, int_hi = [pad] * ndim, [s - pad + 1 for s in shape]
    pml_lo, pml_hi, pml_h_hi = _stag_pml_bounds(shape, pw, pad)
    grads, psi_n = [], []
    for a in range(ndim):
        hi = [int_hi[d] - (1 if d == a else 0) for d in range(ndim)]
        sl_dp = (slice(None), *(slice(x, y) for x, y in zip(lo, hi, strict=True)))
        dp = _physics.stag_diff1h(p, a, acc, rd[a], ndim)[sl_dp]
        if has_pml and profs is not None:
            p_hi = [pml_h_hi[d] if d == a else pml_hi[d] for d in range(ndim)]
            dp, mn = _cpml_eager_update(
                dp,
                xs[1 + a],
                profs[2 * a],
                profs[2 * a + 1],
                ndim,
                a,
                pml_lo,
                p_hi,
                mpml,
                shape,
                lo,
                hi,
            )
            psi_n.append(mn)
        grads.append(_embed(dp, shape, lo, hi))
    return (*grads, *psi_n) if has_pml else tuple(grads)


def _staggered_cpml_native_fwd(
    fields: list[torch.Tensor],
    profs_in: list[torch.Tensor],
    mem: list[torch.Tensor],
    gs: list[float],
    acc: int,
    pw: list[int],
    has_pml: bool,
    mpml: bool,
    ndim: int,
    *,
    is_grad: bool,
) -> tuple[tuple[torch.Tensor, ...], list[torch.Tensor]]:
    ref, pad = fields[0], acc // 2
    shape = ref.shape[1:]
    profs_ab = (
        profs_in
        if has_pml
        else _zero_pml_profiles(ndim, shape, ref.dtype, ref.device, 2)
    )
    outs = (
        [torch.zeros_like(ref) for _ in range(ndim)]
        if is_grad
        else [torch.zeros_like(ref)]
    )
    mem_out: list[torch.Tensor] = []
    if has_pml:
        pml_lo, pml_hi, pml_h_hi = _stag_pml_bounds(shape, pw, pad)
        lo, int_hi = [pad] * ndim, [s - pad + 1 for s in shape]
        for a in range(ndim):
            hi = (
                [int_hi[d] - (1 if d == a else 0) for d in range(ndim)]
                if is_grad
                else int_hi
            )
            p_hi = (
                [pml_h_hi[d] if d == a else pml_hi[d] for d in range(ndim)]
                if is_grad
                else pml_hi
            )
            mem_out.append(
                _mask_box(
                    mem[a],
                    _pml_mask(shape, ndim, a, pml_lo, p_hi, mpml, ref.device),
                    lo,
                    hi,
                )
            )
    st: list[torch.Tensor | None] = [
        ref if is_grad else outs[0],
        None,
        None,
        None,
        None,
        None,
        None,
    ]
    profs: list[torch.Tensor | None] = [None] * 6
    for a in range(ndim):
        ax3 = 3 - ndim + a
        st[1 + ax3] = outs[a] if is_grad else fields[a]
        st[4 + ax3] = mem_out[a] if has_pml else None
        profs[2 * ax3] = profs_ab[2 * a].contiguous()
        profs[2 * ax3 + 1] = profs_ab[2 * a + 1].contiguous()
    _dispatch_native_op(
        native.DW_OP_STAGGERED_GRAD_CPML
        if is_grad
        else native.DW_OP_STAGGERED_DIV_CPML,
        core=native.DW_CORE_STAGGERED_SCALAR,
        rheology=native.DW_RHEO_ACOUSTIC,
        direction=native.DW_FWD,
        ndim=ndim,
        shape=shape,
        accuracy=acc,
        dtype=ref.dtype,
        device=ref.device,
        pml_width=pw if has_pml else [0] * (2 * ndim),
        grid_spacing=gs,
        n_shots=ref.shape[0],
        state=st,
        profiles=profs,
        is_mpml=mpml and has_pml,
        label="staggered_grad_cpml" if is_grad else "staggered_div_cpml",
    )
    return ((*outs, *mem_out) if has_pml else tuple(outs)), profs_ab


def _alloc_padded(
    ref: torch.Tensor, pad_shape: tuple[int, ...], count: int
) -> list[torch.Tensor]:
    return [
        torch.zeros((ref.shape[0], *pad_shape), dtype=ref.dtype, device=ref.device)
        for _ in range(count)
    ]


def _adjoint_pml_mem(
    g_field: torch.Tensor,
    g_mem_out: torch.Tensor,
    prof_a: torch.Tensor,
    shape: Sequence[int],
    ndim: int,
    axis: int,
    pml_lo: Sequence[int],
    pml_hi: Sequence[int],
    lo: Sequence[int],
    hi: Sequence[int],
    mpml: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    mask = _pml_mask(shape, ndim, axis, pml_lo, pml_hi, mpml, g_field.device)
    g_mem = _mask_box(g_mem_out, mask, lo, hi)
    grad_old = torch.where(
        mask, _bcast_prof(prof_a, ndim, axis, mpml) * (g_field + g_mem), 0.0
    )
    return g_mem, grad_old


def _adjoint_pml_blend(
    g_field: torch.Tensor,
    g_mem_out: torch.Tensor,
    prof_a: torch.Tensor,
    prof_b: torch.Tensor,
    shape: Sequence[int],
    ndim: int,
    axis: int,
    pml_lo: Sequence[int],
    pml_hi: Sequence[int],
    lo: Sequence[int],
    hi: Sequence[int],
    mpml: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    mask = _pml_mask(shape, ndim, axis, pml_lo, pml_hi, mpml, g_field.device)
    gm = _mask_box(g_mem_out, mask, lo, hi)
    a_b = _bcast_prof(prof_a, ndim, axis, mpml)
    b_b = _bcast_prof(prof_b, ndim, axis, mpml)
    blended = torch.where(mask, (1.0 + b_b) * g_field + b_b * gm, g_field).contiguous()
    grad_mem = torch.where(mask, a_b * (g_field + gm), 0.0)
    return blended, grad_mem


def _staggered_cpml_native_bwd(
    grad_outputs: Sequence[torch.Tensor],
    saved_profs: list[torch.Tensor],
    gs: list[float],
    acc: int,
    pw: list[int],
    has_pml: bool,
    mpml: bool,
    ndim: int,
    *,
    is_grad: bool,
) -> tuple[torch.Tensor, ...]:
    g0, pad = grad_outputs[0], acc // 2
    shape = g0.shape[1:]
    lo, int_hi = [pad] * ndim, [s - pad + 1 for s in shape]
    pml_lo, pml_hi, pml_h_hi = _stag_pml_bounds(shape, pw, pad)
    g_in = (
        [
            _zero_outside_box(
                grad_outputs[a].contiguous(),
                lo,
                [int_hi[d] - (1 if d == a else 0) for d in range(ndim)],
            )
            for a in range(ndim)
        ]
        if is_grad
        else [_zero_outside_box(g0.contiguous(), lo, int_hi)]
    )
    profs_ab = (
        saved_profs
        if has_pml
        else _zero_pml_profiles(ndim, shape, g0.dtype, g0.device, 2)
    )
    g_mem_n, grad_mem_old = [], []
    if has_pml:
        mem_off = ndim if is_grad else 1
        for a in range(ndim):
            hi = (
                [int_hi[d] - (1 if d == a else 0) for d in range(ndim)]
                if is_grad
                else int_hi
            )
            p_hi = (
                [pml_h_hi[d] if d == a else pml_hi[d] for d in range(ndim)]
                if is_grad
                else pml_hi
            )
            gmn, g_old = _adjoint_pml_mem(
                g_in[a] if is_grad else g_in[0],
                grad_outputs[mem_off + a],
                profs_ab[2 * a],
                shape,
                ndim,
                a,
                pml_lo,
                p_hi,
                lo,
                hi,
                mpml,
            )
            g_mem_n.append(gmn)
            grad_mem_old.append(g_old)
    pad_shape = tuple(s + 2 * pad for s in shape)
    out_pad = _alloc_padded(g0, pad_shape, 1 if is_grad else ndim)
    st: list[torch.Tensor | None] = [
        out_pad[0] if is_grad else None,
        None,
        None,
        None,
        None,
        None,
        None,
    ]
    work: list[torch.Tensor | None] = (
        [None] * 3 if is_grad else [_pad_spatial(g_in[0], pad)]
    )
    profs: list[torch.Tensor | None] = [None] * 6
    for a in range(ndim):
        ax3 = 3 - ndim + a
        if is_grad:
            work[ax3] = _pad_spatial(g_in[a], pad)
        else:
            st[1 + ax3] = out_pad[a]
        st[4 + ax3] = _pad_spatial(g_mem_n[a], pad) if has_pml else None
        p_hi = (
            [pml_h_hi[d] if d == a else pml_hi[d] for d in range(ndim)]
            if is_grad
            else pml_hi
        )
        for k in (0, 1):
            pm = (
                _mask_profile(profs_ab[2 * a + k], ndim, a, pml_lo, p_hi, mpml, shape)
                if has_pml
                else profs_ab[2 * a + k]
            )
            profs[2 * ax3 + k] = _pad_profile(pm, pad, mpml and has_pml, ndim)
    _dispatch_native_op(
        native.DW_OP_STAGGERED_GRAD_CPML
        if is_grad
        else native.DW_OP_STAGGERED_DIV_CPML,
        core=native.DW_CORE_STAGGERED_SCALAR,
        rheology=native.DW_RHEO_ACOUSTIC,
        direction=native.DW_BWD,
        ndim=ndim,
        shape=pad_shape,
        accuracy=acc,
        dtype=g0.dtype,
        device=g0.device,
        pml_width=[w + pad for w in pw] if has_pml else [0] * (2 * ndim),
        grid_spacing=gs,
        n_shots=g0.shape[0],
        state=st,
        work=work,
        profiles=profs,
        is_mpml=mpml and has_pml,
        label=(
            "staggered_grad_cpml backward" if is_grad else "staggered_div_cpml backward"
        ),
    )
    outs = [_unpad_spatial(g, pad) for g in out_pad]
    return (*outs, *grad_mem_old) if has_pml else tuple(outs)


def staggered_grad_cpml(
    field: torch.Tensor,
    grid_spacing: _GridSpacing,
    *,
    accuracy: int = 4,
    pml_profiles: Sequence[torch.Tensor] | None = None,
    pml_width: _PmlWidth | None = None,
    psi: Sequence[torch.Tensor] | None = None,
    mpml: bool = False,
    backend: str = "auto",
) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
    """Compute the forward-staggered gradient with optional C-PML or M-PML.

    Args:
        field: Scalar field on integer nodes, shape ``[n_shots, *grid_shape]``.
        grid_spacing: Cell spacing (scalar or length-``ndim`` sequence).
        accuracy: Spatial accuracy order (2, 4, 6, or 8).
        pml_profiles: Optional length-``2 * ndim`` sequence of half-grid
            profiles ``[ah_0, bh_0, ah_1, bh_1, ...]``.
        pml_width: PML width in cells (int or length-``2 * ndim``).
        psi: Optional sequence of ``ndim`` PML memory tensors.
        mpml: Set ``True`` when ``pml_profiles`` are full-grid M-PML profiles.
        backend: ``"auto"``, ``"compiled"``, or ``"eager"``.

    Returns:
        ``(grads, psi_next)`` where ``grads`` has ``ndim`` tensors and
        ``psi_next`` has ``ndim`` tensors (or ``()`` when ``pml_profiles`` is
        ``None``).
    """
    field = _require_tensor(field, "field")
    ndim = field.ndim - 1
    if ndim not in (1, 2, 3):
        raise _DeepwaveValueError(
            f"Expected 1-D..3-D spatial field, got {field.shape}."
        )
    res, has_pml = _prepare_and_run_spatial(
        "staggered_grad",
        [field],
        grid_spacing,
        accuracy,
        pml_width,
        pml_profiles,
        [("psi", psi, ndim)],
        mpml,
        backend,
    )
    return (
        (tuple(res[:ndim]), tuple(res[ndim : 2 * ndim]))
        if has_pml
        else (tuple(res[:ndim]), ())
    )


def _staggered_div_eager(
    xs: list[torch.Tensor],
    gs: list[float],
    acc: int,
    pw: list[int],
    profs: list[torch.Tensor] | None,
    has_pml: bool,
    mpml: bool,
    ndim: int,
) -> tuple[torch.Tensor, ...]:
    v0, pad = xs[0], acc // 2
    shape, rd = v0.shape[1:], [1.0 / d for d in gs]
    lo, hi = [pad] * ndim, [s - pad + 1 for s in shape]
    sl = (slice(None), *(slice(x, y) for x, y in zip(lo, hi, strict=True)))
    pml_lo, pml_hi, _ = _stag_pml_bounds(shape, pw, pad)
    div_in: torch.Tensor | None = None
    phi_n = []
    for a in range(ndim):
        dv = _physics.stag_diff1(xs[a], a, acc, rd[a], ndim)[sl]
        if has_pml and profs is not None:
            dv, mn = _cpml_eager_update(
                dv,
                xs[ndim + a],
                profs[2 * a],
                profs[2 * a + 1],
                ndim,
                a,
                pml_lo,
                pml_hi,
                mpml,
                shape,
                lo,
                hi,
            )
            phi_n.append(mn)
        div_in = dv if div_in is None else div_in + dv
    div = _embed(div_in, shape, lo, hi) if div_in is not None else torch.zeros_like(v0)
    return (div, *phi_n) if has_pml else (div,)


def staggered_div_cpml(
    velocities: Sequence[torch.Tensor],
    grid_spacing: _GridSpacing,
    *,
    accuracy: int = 4,
    pml_profiles: Sequence[torch.Tensor] | None = None,
    pml_width: _PmlWidth | None = None,
    phi: Sequence[torch.Tensor] | None = None,
    mpml: bool = False,
    backend: str = "auto",
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    """Compute the backward-staggered divergence with optional C-PML or M-PML.

    Args:
        velocities: Sequence of ``ndim`` staggered velocity components
            ``(vz, vy, vx)`` of shape ``[n_shots, *grid_shape]``.
        grid_spacing: Cell spacing (scalar or length-``ndim`` sequence).
        accuracy: Spatial accuracy order (2, 4, 6, or 8).
        pml_profiles: Optional length-``2 * ndim`` sequence of integer-grid
            profiles ``[a_0, b_0, a_1, b_1, ...]``.
        pml_width: PML width in cells (int or length-``2 * ndim``).
        phi: Optional sequence of ``ndim`` PML memory tensors.
        mpml: Set ``True`` when ``pml_profiles`` are full-grid M-PML profiles.
        backend: ``"auto"``, ``"compiled"``, or ``"eager"``.

    Returns:
        ``(divergence, phi_next)`` where ``phi_next`` has ``ndim`` tensors (or
        ``()`` when ``pml_profiles`` is ``None``).
    """
    velocities = _require_tensor_sequence(velocities, "velocities")
    ndim = len(velocities)
    if ndim not in (1, 2, 3):
        raise _DeepwaveValueError(f"Expected 1..3 velocity tensors, got {ndim}.")
    if velocities[0].ndim != ndim + 1:
        raise _DeepwaveValueError(
            f"Expected velocity shape [n_shots, *spatial] with {ndim} spatial dims; "
            f"got {tuple(velocities[0].shape)}."
        )
    _validate_tensor_group(velocities, velocities[0], "velocities", ndim)
    res, has_pml = _prepare_and_run_spatial(
        "staggered_div",
        velocities,
        grid_spacing,
        accuracy,
        pml_width,
        pml_profiles,
        [("phi", phi, ndim)],
        mpml,
        backend,
    )
    return (res[0], tuple(res[1 : 1 + ndim])) if has_pml else (res[0], ())


# ---------------------------------------------------------------------------
# 3. Elastic stress divergence & symmetric strain rate (Core 3)
# ---------------------------------------------------------------------------


def _stress_div_eager(
    xs: list[torch.Tensor],
    gs: list[float],
    acc: int,
    pw: list[int],
    profs: list[torch.Tensor] | None,
    has_pml: bool,
    mpml: bool,
    ndim: int,
) -> tuple[torch.Tensor, ...]:
    pair_ids = _elastic_pair_indices(ndim)
    n_st = ndim + len(pair_ids)
    norm_s, shear_s, mem = xs[:ndim], xs[ndim:n_st], (xs[n_st:] if has_pml else [])
    s0, pad, ax_start = norm_s[0], acc // 2, 3 - ndim
    shape, rd = s0.shape[1:], [1.0 / d for d in gs]
    lo, int_hi = [pad] * ndim, [s - pad + 1 for s in shape]
    pml_lo, pml_hi, pml_h_hi = _stag_pml_bounds(shape, pw, pad)
    sh_map: dict[tuple[int, int], tuple[torch.Tensor, int]] = {}
    for idx_p, p_id in enumerate(pair_ids):
        d1, d2 = _EL_PAIRS[p_id][0] - ax_start, _EL_PAIRS[p_id][1] - ax_start
        sh_map[(d1, d2)], sh_map[(d2, d1)] = (
            (shear_s[idx_p], ndim + 2 * idx_p),
            (shear_s[idx_p], ndim + 2 * idx_p + 1),
        )
    divs, mem_n = [], [torch.empty(0)] * (ndim * ndim)
    for a in range(ndim):
        hi = [int_hi[d] - (1 if d == a else 0) for d in range(ndim)]
        sl = (slice(None), *(slice(x, y) for x, y in zip(lo, hi, strict=True)))
        acc_t = _physics.stag_diff1h(norm_s[a], a, acc, rd[a], ndim)[sl]
        if has_pml and profs is not None:
            p_hi = [pml_h_hi[d] if d == a else pml_hi[d] for d in range(ndim)]
            acc_t, mem_n[a] = _cpml_eager_update(
                acc_t,
                mem[a],
                profs[4 * a + 2],
                profs[4 * a + 3],
                ndim,
                a,
                pml_lo,
                p_hi,
                mpml,
                shape,
                lo,
                hi,
            )
        for o in range(ndim):
            if o == a:
                continue
            s_sh, m_idx = sh_map[(a, o)]
            ds = _physics.stag_diff1(s_sh, o, acc, rd[o], ndim)[sl]
            if has_pml and profs is not None:
                ds, mem_n[m_idx] = _cpml_eager_update(
                    ds,
                    mem[m_idx],
                    profs[4 * o],
                    profs[4 * o + 1],
                    ndim,
                    o,
                    pml_lo,
                    pml_hi,
                    mpml,
                    shape,
                    lo,
                    hi,
                )
            acc_t = acc_t + ds
        divs.append(_embed(acc_t, shape, lo, hi))
    return (*divs, *mem_n) if has_pml else tuple(divs)


def _dispatch_elastic_op(
    op_id: int,
    direction: int,
    ref: torch.Tensor,
    shape: Sequence[int],
    gs: list[float],
    acc: int,
    pw: list[int],
    has_pml: bool,
    mpml: bool,
    ndim: int,
    st: list[torch.Tensor | None],
    *,
    work: Sequence[torch.Tensor | None] = (),
    profs: Sequence[torch.Tensor | None] = (),
    label: str,
) -> None:
    _dispatch_native_op(
        op_id,
        core=native.DW_CORE_ELASTIC,
        rheology=native.DW_RHEO_ELASTIC,
        direction=direction,
        ndim=ndim,
        shape=shape,
        accuracy=acc,
        dtype=ref.dtype,
        device=ref.device,
        pml_width=pw if has_pml else [0] * (2 * ndim),
        grid_spacing=gs,
        n_shots=ref.shape[0],
        state=st,
        work=work,
        profiles=profs,
        is_mpml=mpml and has_pml,
        label=label,
    )


def _stress_div_native_fwd(
    fields: list[torch.Tensor],
    profs_in: list[torch.Tensor],
    mem: list[torch.Tensor],
    gs: list[float],
    acc: int,
    pw: list[int],
    has_pml: bool,
    mpml: bool,
    ndim: int,
) -> tuple[tuple[torch.Tensor, ...], list[torch.Tensor]]:
    pair_ids, ax_start = _elastic_pair_indices(ndim), 3 - ndim
    norm_s, shear_s = fields[:ndim], fields[ndim:]
    s0, pad = norm_s[0], acc // 2
    shape = s0.shape[1:]
    p_src = (
        profs_in if has_pml else _zero_pml_profiles(ndim, shape, s0.dtype, s0.device, 4)
    )
    outs = [torch.zeros_like(s0) for _ in range(ndim)]
    mem_out: list[torch.Tensor] = []
    if has_pml:
        lo, int_hi = [pad] * ndim, [s - pad + 1 for s in shape]
        pml_lo, pml_hi, pml_h_hi = _stag_pml_bounds(shape, pw, pad)
        mem_out = [torch.zeros_like(s0) for _ in range(ndim * ndim)]
        for a in range(ndim):
            hi = [int_hi[d] - (1 if d == a else 0) for d in range(ndim)]
            p_hi = [pml_h_hi[d] if d == a else pml_hi[d] for d in range(ndim)]
            mem_out[a] = _mask_box(
                mem[a], _pml_mask(shape, ndim, a, pml_lo, p_hi, mpml, s0.device), lo, hi
            )
        for idx_p, p_id in enumerate(pair_ids):
            d1, d2 = _EL_PAIRS[p_id][0] - ax_start, _EL_PAIRS[p_id][1] - ax_start
            for m_i, va, do in (
                (ndim + 2 * idx_p, d1, d2),
                (ndim + 2 * idx_p + 1, d2, d1),
            ):
                hi = [int_hi[d] - (1 if d == va else 0) for d in range(ndim)]
                mem_out[m_i] = _mask_box(
                    mem[m_i],
                    _pml_mask(shape, ndim, do, pml_lo, pml_hi, mpml, s0.device),
                    lo,
                    hi,
                )
    st: list[torch.Tensor | None] = [None] * 27
    profs: list[torch.Tensor | None] = [None] * 12
    for a in range(ndim):
        ax3 = ax_start + a
        st[ax3], st[3 + ax3], st[18 + ax3] = (
            outs[a],
            norm_s[a],
            (mem_out[a] if has_pml else None),
        )
        for k in range(4):
            profs[4 * ax3 + k] = p_src[4 * a + k].contiguous()
    for idx_p, p_id in enumerate(pair_ids):
        st[_EL_PAIRS[p_id][2]] = shear_s[idx_p]
        st[_EL_PAIRS[p_id][7]] = mem_out[ndim + 2 * idx_p] if has_pml else None
        st[_EL_PAIRS[p_id][8]] = mem_out[ndim + 2 * idx_p + 1] if has_pml else None
    _dispatch_elastic_op(
        native.DW_OP_ELASTIC_STRESS_DIV,
        native.DW_FWD,
        s0,
        shape,
        gs,
        acc,
        pw,
        has_pml,
        mpml,
        ndim,
        st,
        profs=profs,
        label="stress_divergence_cpml",
    )
    return ((*outs, *mem_out) if has_pml else tuple(outs)), p_src


def _stress_div_native_bwd(
    grad_outputs: Sequence[torch.Tensor],
    saved_profs: list[torch.Tensor],
    gs: list[float],
    acc: int,
    pw: list[int],
    has_pml: bool,
    mpml: bool,
    ndim: int,
) -> tuple[torch.Tensor, ...]:
    g0, pad, ax_start = grad_outputs[0], acc // 2, 3 - ndim
    shape, pair_ids = g0.shape[1:], _elastic_pair_indices(ndim)
    lo, int_hi = [pad] * ndim, [s - pad + 1 for s in shape]
    pml_lo, pml_hi, pml_h_hi = _stag_pml_bounds(shape, pw, pad)
    g_divs = [
        _zero_outside_box(
            grad_outputs[a].contiguous(),
            lo,
            [int_hi[d] - (1 if d == a else 0) for d in range(ndim)],
        )
        for a in range(ndim)
    ]
    work: list[torch.Tensor | None] = [None] * 9
    grad_mem: list[torch.Tensor] = (
        [torch.zeros_like(g0)] * (ndim * ndim) if has_pml else []
    )
    if has_pml:
        for a in range(ndim):
            hi = [int_hi[d] - (1 if d == a else 0) for d in range(ndim)]
            p_hi = [pml_h_hi[d] if d == a else pml_hi[d] for d in range(ndim)]
            work[ax_start + a], grad_mem[a] = _adjoint_pml_blend(
                g_divs[a],
                grad_outputs[ndim + a],
                saved_profs[4 * a + 2],
                saved_profs[4 * a + 3],
                shape,
                ndim,
                a,
                pml_lo,
                p_hi,
                lo,
                hi,
                mpml,
            )
        for idx_p, p_id in enumerate(pair_ids):
            d1, d2 = _EL_PAIRS[p_id][0] - ax_start, _EL_PAIRS[p_id][1] - ax_start
            for m_i, va, do, ws in (
                (ndim + 2 * idx_p, d1, d2, _EL_PAIRS[p_id][5]),
                (ndim + 2 * idx_p + 1, d2, d1, _EL_PAIRS[p_id][6]),
            ):
                hi = [int_hi[d] - (1 if d == va else 0) for d in range(ndim)]
                work[ws], grad_mem[m_i] = _adjoint_pml_blend(
                    g_divs[va],
                    grad_outputs[ndim + m_i],
                    saved_profs[4 * do],
                    saved_profs[4 * do + 1],
                    shape,
                    ndim,
                    do,
                    pml_lo,
                    pml_hi,
                    lo,
                    hi,
                    mpml,
                )
    else:
        for a in range(ndim):
            work[ax_start + a] = g_divs[a]
        for p_id in pair_ids:
            work[_EL_PAIRS[p_id][5]], work[_EL_PAIRS[p_id][6]] = (
                g_divs[_EL_PAIRS[p_id][0] - ax_start],
                g_divs[_EL_PAIRS[p_id][1] - ax_start],
            )
    pad_shape = tuple(s + 2 * pad for s in shape)
    gn_pad = _alloc_padded(g0, pad_shape, ndim)
    gs_pad = _alloc_padded(g0, pad_shape, len(pair_ids))
    st: list[torch.Tensor | None] = [None] * 27
    for a in range(ndim):
        st[3 + ax_start + a] = gn_pad[a]
    for idx_p, p_id in enumerate(pair_ids):
        st[_EL_PAIRS[p_id][2]] = gs_pad[idx_p]
    _dispatch_elastic_op(
        native.DW_OP_ELASTIC_STRESS_DIV,
        native.DW_BWD,
        g0,
        pad_shape,
        gs,
        acc,
        [w + pad for w in pw],
        has_pml,
        mpml,
        ndim,
        st,
        work=[_pad_spatial(w, pad) if w is not None else None for w in work],
        label="stress_divergence_cpml backward",
    )
    gn, gs_o = (
        [_unpad_spatial(g, pad) for g in gn_pad],
        [_unpad_spatial(g, pad) for g in gs_pad],
    )
    return (*gn, *gs_o, *grad_mem) if has_pml else (*gn, *gs_o)


def stress_divergence_cpml(
    normal_stresses: Sequence[torch.Tensor],
    shear_stresses: Sequence[torch.Tensor],
    grid_spacing: _GridSpacing,
    *,
    accuracy: int = 4,
    pml_profiles: Sequence[torch.Tensor] | None = None,
    pml_width: _PmlWidth | None = None,
    mem: Sequence[torch.Tensor] | None = None,
    mpml: bool = False,
    backend: str = "auto",
) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
    """Compute staggered elastic stress divergence with optional C-PML or M-PML.

    Args:
        normal_stresses: ``ndim`` tensors ``(szz, syy, sxx)`` on integer nodes.
        shear_stresses: Shear stress tensors: ``()`` in 1-D, ``(syx,)`` in 2-D,
            ``(szy, szx, syx)`` in 3-D.
        grid_spacing: Cell spacing (scalar or length-``ndim`` sequence).
        accuracy: Spatial accuracy order (2, 4, 6, or 8).
        pml_profiles: Optional length-``4 * ndim`` sequence
            ``[a_0, b_0, ah_0, bh_0, ...]`` per axis.
        pml_width: PML width in cells (int or length-``2 * ndim``).
        mem: Optional sequence of ``ndim**2`` PML stress-derivative memory
            tensors (``ndim`` normal memories followed by 2 per shear pair).
        mpml: Set ``True`` when ``pml_profiles`` are full-grid M-PML profiles.
        backend: ``"auto"``, ``"compiled"``, or ``"eager"``.

    Returns:
        ``(divergences, mem_next)``.
    """
    normal_stresses = _require_tensor_sequence(normal_stresses, "normal_stresses")
    shear_stresses = _require_tensor_sequence(shear_stresses, "shear_stresses")
    ndim = len(normal_stresses)
    if ndim not in (1, 2, 3):
        raise _DeepwaveValueError(f"Expected 1..3 normal stress tensors, got {ndim}.")
    n_sh = len(_elastic_pair_indices(ndim))
    if len(shear_stresses) != n_sh:
        raise _DeepwaveValueError(
            f"Expected {ndim} normal stresses and {n_sh} shear stresses; "
            f"got {ndim} and {len(shear_stresses)}."
        )
    s0 = normal_stresses[0]
    if s0.ndim != ndim + 1:
        raise _DeepwaveValueError(
            f"Expected normal stress shape [n_shots, *spatial] with {ndim} spatial "
            f"dims; got {tuple(s0.shape)}."
        )
    _validate_tensor_group(normal_stresses, s0, "normal_stresses", ndim)
    if shear_stresses:
        _validate_tensor_group(shear_stresses, s0, "shear_stresses", n_sh)
    res, has_pml = _prepare_and_run_spatial(
        "stress_div",
        [*normal_stresses, *shear_stresses],
        grid_spacing,
        accuracy,
        pml_width,
        pml_profiles,
        [("mem", mem, ndim * ndim)],
        mpml,
        backend,
    )
    return (
        (tuple(res[:ndim]), tuple(res[ndim : ndim + ndim * ndim]))
        if has_pml
        else (tuple(res[:ndim]), ())
    )


def _strain_rate_eager(
    xs: list[torch.Tensor],
    gs: list[float],
    acc: int,
    pw: list[int],
    profs: list[torch.Tensor] | None,
    has_pml: bool,
    mpml: bool,
    ndim: int,
) -> tuple[torch.Tensor, ...]:
    vs, mem = xs[:ndim], (xs[ndim:] if has_pml else [])
    v0, pad, ax_start = vs[0], acc // 2, 3 - ndim
    shape, rd = v0.shape[1:], [1.0 / d for d in gs]
    lo, int_hi = [pad] * ndim, [s - pad + 1 for s in shape]
    sl_int = (slice(None), *(slice(x, y) for x, y in zip(lo, int_hi, strict=True)))
    pml_lo, pml_hi, pml_h_hi = _stag_pml_bounds(shape, pw, pad)
    norm_o, shear_o, mem_n = [], [], []
    for a in range(ndim):
        dv = _physics.stag_diff1(vs[a], a, acc, rd[a], ndim)[sl_int]
        if has_pml and profs is not None:
            dv, mn = _cpml_eager_update(
                dv,
                mem[a],
                profs[4 * a],
                profs[4 * a + 1],
                ndim,
                a,
                pml_lo,
                pml_hi,
                mpml,
                shape,
                lo,
                int_hi,
            )
            mem_n.append(mn)
        norm_o.append(_embed(dv, shape, lo, int_hi))
    for idx_p, p_id in enumerate(_elastic_pair_indices(ndim)):
        d1, d2 = _EL_PAIRS[p_id][0] - ax_start, _EL_PAIRS[p_id][1] - ax_start
        hi = [int_hi[d] - (1 if d in (d1, d2) else 0) for d in range(ndim)]
        sl_s = (slice(None), *(slice(x, y) for x, y in zip(lo, hi, strict=True)))
        dv12 = _physics.stag_diff1h(vs[d1], d2, acc, rd[d2], ndim)[sl_s]
        dv21 = _physics.stag_diff1h(vs[d2], d1, acc, rd[d1], ndim)[sl_s]
        if has_pml and profs is not None:
            p1 = [pml_h_hi[d] if d == d2 else pml_hi[d] for d in range(ndim)]
            dv12, m1 = _cpml_eager_update(
                dv12,
                mem[ndim + 2 * idx_p],
                profs[4 * d2 + 2],
                profs[4 * d2 + 3],
                ndim,
                d2,
                pml_lo,
                p1,
                mpml,
                shape,
                lo,
                hi,
            )
            p2 = [pml_h_hi[d] if d == d1 else pml_hi[d] for d in range(ndim)]
            dv21, m2 = _cpml_eager_update(
                dv21,
                mem[ndim + 2 * idx_p + 1],
                profs[4 * d1 + 2],
                profs[4 * d1 + 3],
                ndim,
                d1,
                pml_lo,
                p2,
                mpml,
                shape,
                lo,
                hi,
            )
            mem_n.extend((m1, m2))
        shear_o.append(_embed(dv12 + dv21, shape, lo, hi))
    return (*norm_o, *shear_o, *mem_n) if has_pml else (*norm_o, *shear_o)


def _strain_rate_native_fwd(
    fields: list[torch.Tensor],
    profs_in: list[torch.Tensor],
    mem: list[torch.Tensor],
    gs: list[float],
    acc: int,
    pw: list[int],
    has_pml: bool,
    mpml: bool,
    ndim: int,
) -> tuple[tuple[torch.Tensor, ...], list[torch.Tensor]]:
    v0, pad, ax_start = fields[0], acc // 2, 3 - ndim
    shape, pair_ids = v0.shape[1:], _elastic_pair_indices(ndim)
    p_src = (
        profs_in if has_pml else _zero_pml_profiles(ndim, shape, v0.dtype, v0.device, 4)
    )
    norm_o = [torch.zeros_like(v0) for _ in range(ndim)]
    shear_o = [torch.zeros_like(v0) for _ in range(len(pair_ids))]
    mem_out: list[torch.Tensor] = []
    if has_pml:
        lo, int_hi = [pad] * ndim, [s - pad + 1 for s in shape]
        pml_lo, pml_hi, pml_h_hi = _stag_pml_bounds(shape, pw, pad)
        mem_out = [torch.zeros_like(v0) for _ in range(ndim * ndim)]
        for a in range(ndim):
            mem_out[a] = _mask_box(
                mem[a],
                _pml_mask(shape, ndim, a, pml_lo, pml_hi, mpml, v0.device),
                lo,
                int_hi,
            )
        for idx_p, p_id in enumerate(pair_ids):
            d1, d2 = _EL_PAIRS[p_id][0] - ax_start, _EL_PAIRS[p_id][1] - ax_start
            hi = [int_hi[d] - (1 if d in (d1, d2) else 0) for d in range(ndim)]
            for m_i, dax in ((ndim + 2 * idx_p, d2), (ndim + 2 * idx_p + 1, d1)):
                p_hi = [pml_h_hi[d] if d == dax else pml_hi[d] for d in range(ndim)]
                mem_out[m_i] = _mask_box(
                    mem[m_i],
                    _pml_mask(shape, ndim, dax, pml_lo, p_hi, mpml, v0.device),
                    lo,
                    hi,
                )
    st: list[torch.Tensor | None] = [None] * 27
    profs: list[torch.Tensor | None] = [None] * 12
    for a in range(ndim):
        ax3 = ax_start + a
        st[ax3], st[3 + ax3], st[9 + ax3] = (
            fields[a],
            norm_o[a],
            (mem_out[a] if has_pml else None),
        )
        for k in range(4):
            profs[4 * ax3 + k] = p_src[4 * a + k].contiguous()
    for idx_p, p_id in enumerate(pair_ids):
        st[_EL_PAIRS[p_id][2]] = shear_o[idx_p]
        st[_EL_PAIRS[p_id][3]] = mem_out[ndim + 2 * idx_p] if has_pml else None
        st[_EL_PAIRS[p_id][4]] = mem_out[ndim + 2 * idx_p + 1] if has_pml else None
    _dispatch_elastic_op(
        native.DW_OP_ELASTIC_STRAIN_RATE,
        native.DW_FWD,
        v0,
        shape,
        gs,
        acc,
        pw,
        has_pml,
        mpml,
        ndim,
        st,
        profs=profs,
        label="symmetric_strain_rate_cpml",
    )
    return ((*norm_o, *shear_o, *mem_out) if has_pml else (*norm_o, *shear_o)), p_src


def _strain_rate_native_bwd(
    grad_outputs: Sequence[torch.Tensor],
    saved_profs: list[torch.Tensor],
    gs: list[float],
    acc: int,
    pw: list[int],
    has_pml: bool,
    mpml: bool,
    ndim: int,
) -> tuple[torch.Tensor, ...]:
    g0, pad, ax_start = grad_outputs[0], acc // 2, 3 - ndim
    shape, pair_ids = g0.shape[1:], _elastic_pair_indices(ndim)
    n_sh = len(pair_ids)
    lo, int_hi = [pad] * ndim, [s - pad + 1 for s in shape]
    pml_lo, pml_hi, pml_h_hi = _stag_pml_bounds(shape, pw, pad)
    g_norm = [
        _zero_outside_box(grad_outputs[a].contiguous(), lo, int_hi) for a in range(ndim)
    ]
    g_shear = [
        _zero_outside_box(
            grad_outputs[ndim + i].contiguous(),
            lo,
            [
                int_hi[d]
                - (
                    1
                    if d
                    in (_EL_PAIRS[p_id][0] - ax_start, _EL_PAIRS[p_id][1] - ax_start)
                    else 0
                )
                for d in range(ndim)
            ],
        )
        for i, p_id in enumerate(pair_ids)
    ]
    work: list[torch.Tensor | None] = [None] * 9
    grad_mem: list[torch.Tensor] = (
        [torch.zeros_like(g0)] * (ndim * ndim) if has_pml else []
    )
    if has_pml:
        for a in range(ndim):
            work[ax_start + a], grad_mem[a] = _adjoint_pml_blend(
                g_norm[a],
                grad_outputs[ndim + n_sh + a],
                saved_profs[4 * a],
                saved_profs[4 * a + 1],
                shape,
                ndim,
                a,
                pml_lo,
                pml_hi,
                lo,
                int_hi,
                mpml,
            )
        for i, p_id in enumerate(pair_ids):
            d1, d2 = _EL_PAIRS[p_id][0] - ax_start, _EL_PAIRS[p_id][1] - ax_start
            hi = [int_hi[d] - (1 if d in (d1, d2) else 0) for d in range(ndim)]
            for m_i, dax, ws in (
                (ndim + 2 * i, d2, _EL_PAIRS[p_id][5]),
                (ndim + 2 * i + 1, d1, _EL_PAIRS[p_id][6]),
            ):
                p_hi = [pml_h_hi[d] if d == dax else pml_hi[d] for d in range(ndim)]
                work[ws], grad_mem[m_i] = _adjoint_pml_blend(
                    g_shear[i],
                    grad_outputs[ndim + n_sh + m_i],
                    saved_profs[4 * dax + 2],
                    saved_profs[4 * dax + 3],
                    shape,
                    ndim,
                    dax,
                    pml_lo,
                    p_hi,
                    lo,
                    hi,
                    mpml,
                )
    else:
        for a in range(ndim):
            work[ax_start + a] = g_norm[a]
        for i, p_id in enumerate(pair_ids):
            work[_EL_PAIRS[p_id][5]] = work[_EL_PAIRS[p_id][6]] = g_shear[i]
    pad_shape = tuple(s + 2 * pad for s in shape)
    gv_pad = _alloc_padded(g0, pad_shape, ndim)
    st: list[torch.Tensor | None] = [None] * 27
    for a in range(ndim):
        st[ax_start + a] = gv_pad[a]
    _dispatch_elastic_op(
        native.DW_OP_ELASTIC_STRAIN_RATE,
        native.DW_BWD,
        g0,
        pad_shape,
        gs,
        acc,
        [w + pad for w in pw],
        has_pml,
        mpml,
        ndim,
        st,
        work=[_pad_spatial(w, pad) if w is not None else None for w in work],
        label="symmetric_strain_rate_cpml backward",
    )
    gvs = [_unpad_spatial(g, pad) for g in gv_pad]
    return (*gvs, *grad_mem) if has_pml else tuple(gvs)


def symmetric_strain_rate_cpml(
    velocities: Sequence[torch.Tensor],
    grid_spacing: _GridSpacing,
    *,
    accuracy: int = 4,
    pml_profiles: Sequence[torch.Tensor] | None = None,
    pml_width: _PmlWidth | None = None,
    mem: Sequence[torch.Tensor] | None = None,
    mpml: bool = False,
    backend: str = "auto",
) -> tuple[
    tuple[torch.Tensor, ...], tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]
]:
    """Compute staggered symmetric strain rates with optional C-PML or M-PML.

    Args:
        velocities: Sequence of ``ndim`` staggered velocity components
            ``(vz, vy, vx)`` of shape ``[n_shots, *grid_shape]``.
        grid_spacing: Cell spacing (scalar or length-``ndim`` sequence).
        accuracy: Spatial accuracy order (2, 4, 6, or 8).
        pml_profiles: Optional length-``4 * ndim`` sequence
            ``[a_0, b_0, ah_0, bh_0, ...]`` per axis.
        pml_width: PML width in cells (int or length-``2 * ndim``).
        mem: Optional sequence of ``ndim**2`` PML velocity-derivative memory
            tensors.
        mpml: Set ``True`` when ``pml_profiles`` are full-grid M-PML profiles.
        backend: ``"auto"``, ``"compiled"``, or ``"eager"``.

    Returns:
        ``(normal_rates, shear_rates, mem_next)`` where ``normal_rates`` holds
        ``(ezz, eyy, exx)`` and ``shear_rates`` holds the engineering shear
        rates ``(dvz/dy + dvy/dz, ...)``.
    """
    velocities = _require_tensor_sequence(velocities, "velocities")
    ndim = len(velocities)
    if ndim not in (1, 2, 3):
        raise _DeepwaveValueError(f"Expected 1..3 velocity tensors, got {ndim}.")
    if velocities[0].ndim != ndim + 1:
        raise _DeepwaveValueError(
            f"Expected velocity shape [n_shots, *spatial] with {ndim} spatial dims; "
            f"got {tuple(velocities[0].shape)}."
        )
    _validate_tensor_group(velocities, velocities[0], "velocities", ndim)
    n_sh = len(_elastic_pair_indices(ndim))
    res, has_pml = _prepare_and_run_spatial(
        "strain_rate",
        velocities,
        grid_spacing,
        accuracy,
        pml_width,
        pml_profiles,
        [("mem", mem, ndim * ndim)],
        mpml,
        backend,
    )
    if has_pml:
        return (
            tuple(res[:ndim]),
            tuple(res[ndim : ndim + n_sh]),
            tuple(res[ndim + n_sh : ndim + n_sh + ndim * ndim]),
        )
    return tuple(res[:ndim]), tuple(res[ndim : ndim + n_sh]), ()


_SPATIAL_OPS: dict[str, _SpatialOpSpec] = {
    "laplacian": _SpatialOpSpec(
        "laplacian",
        3,
        lambda _d: 1,
        lambda d: 2 * d,
        lambda d, p: 1 + (2 * d if p else 0),
        _laplacian_eager,
        _laplacian_native_fwd,
        _laplacian_native_bwd,
    ),
    "staggered_grad": _SpatialOpSpec(
        "staggered_grad",
        2,
        lambda _d: 1,
        lambda d: d,
        lambda d, p: d + (d if p else 0),
        _staggered_grad_eager,
        lambda *a: _staggered_cpml_native_fwd(*a, is_grad=True),
        lambda *a: _staggered_cpml_native_bwd(*a, is_grad=True),
    ),
    "staggered_div": _SpatialOpSpec(
        "staggered_div",
        2,
        lambda d: d,
        lambda d: d,
        lambda d, p: 1 + (d if p else 0),
        _staggered_div_eager,
        lambda *a: _staggered_cpml_native_fwd(*a, is_grad=False),
        lambda *a: _staggered_cpml_native_bwd(*a, is_grad=False),
    ),
    "stress_div": _SpatialOpSpec(
        "stress_div",
        4,
        lambda d: d + len(_elastic_pair_indices(d)),
        lambda d: d * d,
        lambda d, p: d + (d * d if p else 0),
        _stress_div_eager,
        _stress_div_native_fwd,
        _stress_div_native_bwd,
    ),
    "strain_rate": _SpatialOpSpec(
        "strain_rate",
        4,
        lambda d: d,
        lambda d: d * d,
        lambda d, p: d + len(_elastic_pair_indices(d)) + (d * d if p else 0),
        _strain_rate_eager,
        _strain_rate_native_fwd,
        _strain_rate_native_bwd,
    ),
}


# ---------------------------------------------------------------------------
# 4. Guard-ring boundary conditions
# ---------------------------------------------------------------------------

_BC_OP_IDS: dict[str, int] = {
    "scalar": native.DW_OP_APPLY_BC_SCALAR,
    "staggered_p": native.DW_OP_APPLY_BC_STAGGERED_P,
    "staggered_v": native.DW_OP_APPLY_BC_STAGGERED_V,
    "elastic_s": native.DW_OP_APPLY_BC_ELASTIC_S,
    "elastic_v": native.DW_OP_APPLY_BC_ELASTIC_V,
}


def _apply_bc_eager_multi(
    fields: Sequence[torch.Tensor], bc_codes: list[int], accuracy: int, grid: str
) -> tuple[torch.Tensor, ...]:
    pad = accuracy // 2
    if grid == "scalar":
        return (_physics.fill_scalar_boundary(fields[0], bc_codes, pad),)
    if grid == "staggered_p":
        return (_physics.fill_acoustic_pressure_boundary(fields[0], bc_codes, pad),)
    if grid == "staggered_v":
        return tuple(
            _physics.fill_acoustic_velocity_boundary(list(fields), bc_codes, pad)
        )
    if grid == "elastic_v":
        return tuple(
            _physics.fill_elastic_velocity_boundary(list(fields), bc_codes, pad)
        )
    if grid == "elastic_s":
        ndim = fields[0].ndim - 1
        norm, shear = list(fields[:ndim]), list(fields[ndim:])
        s_mat: list[list[torch.Tensor]] = [[torch.empty(0)] * ndim for _ in range(ndim)]
        idx = 0
        for i in range(ndim):
            s_mat[i][i] = norm[i]
            for j in range(i + 1, ndim):
                s_mat[i][j] = s_mat[j][i] = shear[idx]
                idx += 1
        norm_o, mat_o = _physics.fill_elastic_stress_boundary(
            norm, s_mat, bc_codes, pad
        )
        return (
            *norm_o,
            *(mat_o[i][j] for i in range(ndim) for j in range(i + 1, ndim)),
        )
    raise _DeepwaveValueError(f"Unsupported boundary grid type {grid!r}.")


def _pack_bc_state(
    outs: list[torch.Tensor], grid: str, ndim: int
) -> list[torch.Tensor | None]:
    if grid in ("scalar", "staggered_p"):
        return [outs[0]]
    ax_start = 3 - ndim
    st: list[torch.Tensor | None] = [None] * (
        3 if grid in ("staggered_v", "elastic_v") else 6
    )
    for a in range(ndim):
        st[ax_start + a] = outs[a]
    if grid == "elastic_s":
        p_start = 0 if ndim == 3 else (2 if ndim == 2 else 3)
        for k, s in enumerate(outs[ndim:]):
            st[3 + p_start + k] = s
    return st


class _ApplyBoundaryFunc(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        bc_codes: list[int],
        accuracy: int,
        grid: str,
        op_id: int,
        *fields: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        ndim = fields[0].ndim - 1
        outs = [f.contiguous().clone() for f in fields]
        _dispatch_native_op(
            op_id,
            core=native.DW_CORE_SCALAR,
            rheology=native.DW_RHEO_SCALAR,
            direction=native.DW_FWD,
            ndim=ndim,
            shape=outs[0].shape[1:],
            accuracy=accuracy,
            dtype=outs[0].dtype,
            device=outs[0].device,
            pml_width=[0] * (2 * ndim),
            grid_spacing=[1.0] * ndim,
            n_shots=outs[0].shape[0],
            state=_pack_bc_state(outs, grid, ndim),
            bc=bc_codes,
            label="apply_boundary",
        )
        ctx.bc_codes, ctx.accuracy, ctx.op_id, ctx.grid = (
            bc_codes,
            accuracy,
            op_id,
            grid,
        )
        return tuple(outs)

    @staticmethod
    def backward(ctx: Any, *grad_outs: torch.Tensor) -> tuple[Any, ...]:
        if torch.is_grad_enabled():
            return (
                None,
                None,
                None,
                None,
                *_differentiable_linear_backward(
                    lambda xs: _apply_bc_eager_multi(
                        xs, ctx.bc_codes, ctx.accuracy, ctx.grid
                    ),
                    grad_outs,
                    grad_outs,
                ),
            )
        ndim = grad_outs[0].ndim - 1
        gins = [g.contiguous().clone() for g in grad_outs]
        _dispatch_native_op(
            ctx.op_id,
            core=native.DW_CORE_SCALAR,
            rheology=native.DW_RHEO_SCALAR,
            direction=native.DW_BWD,
            ndim=ndim,
            shape=gins[0].shape[1:],
            accuracy=ctx.accuracy,
            dtype=gins[0].dtype,
            device=gins[0].device,
            pml_width=[0] * (2 * ndim),
            grid_spacing=[1.0] * ndim,
            n_shots=gins[0].shape[0],
            state=_pack_bc_state(gins, ctx.grid, ndim),
            bc=ctx.bc_codes,
            label="apply_boundary backward",
        )
        return (None, None, None, None, *gins)


def apply_boundary(
    field: torch.Tensor | Sequence[torch.Tensor],
    boundary: str | Sequence[str],
    *,
    accuracy: int = 4,
    grid: str = "scalar",
    backend: str = "auto",
) -> Any:
    """Fill guard-ring boundary cells using Deepwave's differentiable image rules.

    Args:
        field: Wavefield tensor of shape ``[n_shots, *grid_shape]`` for
            ``grid="scalar"`` or ``"staggered_p"``, or a non-empty sequence of
            such tensors for multi-component grids: ``ndim`` velocity components
            for ``"staggered_v"`` and ``"elastic_v"``, or ``ndim`` normal
            stresses followed by the shear stresses for ``"elastic_s"``.
        boundary: Face condition string or length-``2 * ndim`` sequence of
            ``"pml"``, ``"free"``, ``"rigid"``, or ``"periodic"``.
        accuracy: Spatial accuracy order (2, 4, 6, or 8).
        grid: Grid layout controlling the image rules: ``"scalar"`` (regular
            nodal grid), ``"staggered_p"`` (staggered integer-node pressure),
            ``"staggered_v"`` (staggered acoustic velocities), ``"elastic_s"``
            (staggered elastic stresses), or ``"elastic_v"`` (staggered elastic
            velocities).
        backend: ``"auto"``, ``"compiled"``, or ``"eager"``.

    Returns:
        New tensor (for ``"scalar"`` and ``"staggered_p"``) or tuple of tensors
        (for multi-component grids) with guard cells populated according to
        ``boundary``.
    """
    if grid not in _BC_OP_IDS:
        raise _DeepwaveValueError(
            f"grid must be one of {tuple(_BC_OP_IDS)}; got {grid!r}."
        )
    single = grid in ("scalar", "staggered_p")
    if single:
        if not isinstance(field, torch.Tensor):
            raise _DeepwaveTypeError(f"apply_boundary(grid={grid!r}) expects a Tensor.")
        fields = [field]
    else:
        fields = list(_require_tensor_sequence(field, "field"))
        if len(fields) == 0:
            raise _DeepwaveTypeError(
                f"apply_boundary(grid={grid!r}) expects a non-empty sequence of "
                "Tensors."
            )
    ref = fields[0]
    ndim = ref.ndim - 1
    if ndim not in (1, 2, 3):
        raise _DeepwaveValueError(f"Expected 1-D..3-D spatial field, got {ref.shape}.")
    exp_n = (
        1
        if single
        else (
            ndim
            if grid in ("staggered_v", "elastic_v")
            else ndim + len(_elastic_pair_indices(ndim))
        )
    )
    _validate_tensor_group(fields, ref, "field", exp_n)
    accuracy = discretise.set_accuracy(accuracy)
    bc_codes = discretise.set_boundary(boundary, [0] * (2 * ndim), ndim)
    pad = accuracy // 2
    min_ax = [
        3 * pad
        if (
            bc_codes[2 * d] != discretise.BC_PML
            or bc_codes[2 * d + 1] != discretise.BC_PML
        )
        else 2 * pad + 1
        for d in range(ndim)
    ]
    _validate_spatial_shape(
        ref.shape[1:], accuracy, "apply_boundary", min_per_axis=min_ax
    )
    use_eager = _should_use_eager(backend, fields)
    if ref.shape[0] == 0 or all(c == discretise.BC_PML for c in bc_codes):
        clones = tuple(f.clone() for f in fields)
        return clones[0] if single else clones
    if use_eager:
        outs = _apply_bc_eager_multi(fields, bc_codes, accuracy, grid)
        return outs[0] if single else outs
    op_id = _BC_OP_IDS[grid]
    if torch.compiler.is_compiling():
        from deepwave._engine import custom_ops

        res = custom_ops._ops_spatial_fwd_op(  # noqa: SLF001
            f"apply_boundary:{grid}",
            [1.0] * ndim,
            accuracy,
            [0] * (2 * ndim),
            False,
            False,
            ndim,
            bc_codes,
            op_id,
            [],
            fields,
        )
        return res[0] if single else tuple(res)
    outs = cast(
        "tuple[torch.Tensor, ...]",
        validation.apply_autograd(
            _ApplyBoundaryFunc, bc_codes, accuracy, grid, op_id, *fields
        ),
    )
    return outs[0] if single else outs


# ---------------------------------------------------------------------------
# 5. Sparse survey scatter & gather
# ---------------------------------------------------------------------------


def _flatten_locations(
    locations: torch.Tensor, grid_shape: Sequence[int], n_shots: int
) -> torch.Tensor:
    if not isinstance(locations, torch.Tensor):
        raise _DeepwaveTypeError(
            f"locations must be an integer torch.Tensor, got "
            f"{type(locations).__name__}; pass Hicks.get_locations() for "
            "integer indices."
        )
    if (
        locations.is_floating_point()
        or locations.is_complex()
        or locations.dtype == torch.bool
    ):
        raise _DeepwaveTypeError(
            f"locations must be an integer tensor (got {locations.dtype}); use "
            "deepwave.Hicks for sub-grid coordinates."
        )
    if locations.ndim == 2:
        if locations.shape[0] != n_shots:
            raise _DeepwaveValueError(
                f"locations batch dim {locations.shape[0]} != n_shots {n_shots}."
            )
        return locations.to(dtype=torch.long).contiguous()
    if locations.ndim != 3:
        raise _DeepwaveValueError(
            "locations must have shape [n_shots, n_pts] or [n_shots, n_pts, ndim]; got "
            f"{tuple(locations.shape)}."
        )
    ndim = len(grid_shape)
    if locations.shape[0] != n_shots or locations.shape[2] != ndim:
        raise _DeepwaveValueError(
            f"locations must have shape [{n_shots}, n_pts, {ndim}]; got "
            f"{tuple(locations.shape)}."
        )
    loc = locations.to(dtype=torch.long)
    is_ign = loc == validation.IGNORE_LOCATION
    ignored = is_ign.all(dim=-1)
    if loc.numel() > 0 and not torch.compiler.is_compiling():
        raw = (
            validation.unwrap_functorch(loc) if validation.is_inside_vmap(loc) else loc
        )
        ign_r = raw == validation.IGNORE_LOCATION
        ign_all = ign_r.all(dim=-1)
        if bool((ign_r.any(dim=-1) & ~ign_all).any()):
            raise _DeepwaveValueError(
                "locations mix IGNORE_LOCATION with real coordinates within one point."
            )
        act = ~ign_all
        for d in range(ndim):
            c = raw[..., d]
            if bool((act & ((c < 0) | (c >= int(grid_shape[d])))).any()):
                raise _DeepwaveValueError(
                    f"locations out-of-bounds along axis {d} (valid [0, "
                    f"{int(grid_shape[d])}))."
                )
    flat = torch.zeros(loc.shape[:2], dtype=torch.long, device=loc.device)
    stride = 1
    for d in range(ndim - 1, -1, -1):
        flat = flat + loc[..., d] * stride
        stride *= int(grid_shape[d])
    flat = torch.where(ignored, torch.full_like(flat, -1), flat)
    if torch.compiler.is_compiling() or not validation.values_readable(loc):
        oob = is_ign.any(dim=-1) & ~ignored
        for d in range(ndim):
            c = loc[..., d]
            oob = oob | ((~ignored) & ((c < 0) | (c >= int(grid_shape[d]))))
        flat = torch.where(oob, torch.full_like(flat, stride), flat)
    return flat.contiguous()


def _scatter_eager(
    field: torch.Tensor, amplitudes: torch.Tensor, flat_loc: torch.Tensor, scale: float
) -> torch.Tensor:
    if flat_loc.numel() == 0 or field.numel() == 0:
        return field + (amplitudes * 0).sum()
    vals = torch.where(flat_loc >= 0, amplitudes * scale, torch.zeros_like(amplitudes))
    return (
        field.flatten(1).scatter_add(1, flat_loc.clamp_min(0), vals).reshape_as(field)
    )


def _gather_eager(
    field: torch.Tensor, flat_loc: torch.Tensor, scale: float
) -> torch.Tensor:
    if flat_loc.numel() == 0 or field.numel() == 0:
        return torch.zeros(flat_loc.shape, dtype=field.dtype, device=field.device) + (
            field.sum() * 0
        )
    return torch.where(
        flat_loc >= 0, field.flatten(1).gather(1, flat_loc.clamp_min(0)) * scale, 0.0
    )


def _native_scatter_or_gather(
    op_id: int,
    field: torch.Tensor,
    amplitudes: torch.Tensor,
    flat_loc: torch.Tensor,
    scale: float,
) -> None:
    ndim = field.ndim - 1
    amp_3d, loc_c = amplitudes.contiguous().unsqueeze(0), flat_loc.contiguous()
    ch_arr = (native.DwSurveyChannel * 1)(
        native.DwSurveyChannel(
            amplitudes=ctypes.c_void_p(amp_3d.data_ptr()),
            locations=ctypes.cast(loc_c.data_ptr(), ctypes.POINTER(ctypes.c_int64)),
            n_per_shot=flat_loc.shape[1],
            field_idx=0,
            stage_slot=0,
            scale=float(scale),
        )
    )
    st, is_sc = [field], (op_id == native.DW_OP_SCATTER_ADD)
    call = native.DwCall(
        abi_version=native.DW_ABI_VERSION,
        core=native.DW_CORE_SCALAR,
        rheology=native.DW_RHEO_SCALAR,
        direction=native.DW_FWD,
        flags=0,
        grid=_build_op_grid(
            core=native.DW_CORE_SCALAR,
            ndim=ndim,
            shape=field.shape[1:],
            accuracy=2,
            dtype=field.dtype,
            device=field.device,
            pml_width=[0] * (2 * ndim),
            grid_spacing=[1.0] * ndim,
            n_shots=field.shape[0],
        ),
        n_state=1,
        state=native._void_array(st),  # noqa: SLF001
        n_sources=1 if is_sc else 0,
        sources=ch_arr if is_sc else None,
        n_receivers=0 if is_sc else 1,
        receivers=None if is_sc else ch_arr,
    )
    rc = native.op_apply(op_id, call)
    del st, ch_arr, amp_3d, loc_c
    if rc != 0:
        raise _DeepwaveRuntimeError(f"Survey op {op_id} failed with status {rc}.")


class _ScatterAddFunc(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        field: torch.Tensor,
        amplitudes: torch.Tensor,
        flat_loc: torch.Tensor,
        scale: float,
    ) -> torch.Tensor:
        out = field.contiguous().clone()
        if flat_loc.numel() > 0 and out.numel() > 0:
            _native_scatter_or_gather(
                native.DW_OP_SCATTER_ADD, out, amplitudes.contiguous(), flat_loc, scale
            )
        ctx.save_for_backward(flat_loc)
        ctx.scale, ctx.amp_rg = scale, amplitudes.requires_grad
        return out

    @staticmethod
    def backward(  # pyright: ignore[reportIncompatibleMethodOverride]
        ctx: Any, grad_out: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None, None, None]:
        (flat_loc,) = ctx.saved_tensors
        if not ctx.amp_rg:
            return grad_out, None, None, None
        if torch.is_grad_enabled():
            return grad_out, _gather_eager(grad_out, flat_loc, ctx.scale), None, None
        g_amp = torch.zeros(
            flat_loc.shape, dtype=grad_out.dtype, device=grad_out.device
        )
        if flat_loc.numel() > 0 and grad_out.numel() > 0:
            _native_scatter_or_gather(
                native.DW_OP_GATHER, grad_out.contiguous(), g_amp, flat_loc, ctx.scale
            )
        return grad_out, g_amp, None, None


class _GatherFunc(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any, field: torch.Tensor, flat_loc: torch.Tensor, scale: float
    ) -> torch.Tensor:
        out = torch.zeros(flat_loc.shape, dtype=field.dtype, device=field.device)
        if flat_loc.numel() > 0 and field.numel() > 0:
            _native_scatter_or_gather(
                native.DW_OP_GATHER, field.contiguous(), out, flat_loc, scale
            )
        ctx.save_for_backward(flat_loc)
        ctx.field_shape, ctx.scale = field.shape, scale
        return out

    @staticmethod
    def backward(  # pyright: ignore[reportIncompatibleMethodOverride]
        ctx: Any, grad_out: torch.Tensor
    ) -> tuple[torch.Tensor, None, None]:
        (flat_loc,) = ctx.saved_tensors
        gf = torch.zeros(ctx.field_shape, dtype=grad_out.dtype, device=grad_out.device)
        if flat_loc.numel() > 0 and gf.numel() > 0:
            if torch.is_grad_enabled():
                return _scatter_eager(gf, grad_out, flat_loc, ctx.scale), None, None
            _native_scatter_or_gather(
                native.DW_OP_SCATTER_ADD, gf, grad_out.contiguous(), flat_loc, ctx.scale
            )
        return gf, None, None


def _validate_survey_inputs(
    field: torch.Tensor, flat_loc: torch.Tensor, amplitudes: torch.Tensor | None = None
) -> None:
    if field.ndim not in (2, 3, 4):
        raise _DeepwaveValueError(
            "field must have shape [n_shots, *spatial] with 1..3 spatial dims; got "
            f"{tuple(field.shape)}."
        )
    if amplitudes is not None:
        if tuple(amplitudes.shape) != tuple(flat_loc.shape):
            raise _DeepwaveValueError(
                f"amplitudes shape {tuple(amplitudes.shape)} must match "
                f"locations shape {tuple(flat_loc.shape)}."
            )
        if amplitudes.dtype != field.dtype or amplitudes.device != field.device:
            raise _DeepwaveValueError(
                f"amplitudes ({amplitudes.dtype}, {amplitudes.device}) must match "
                f"field ({field.dtype}, {field.device})."
            )
    if flat_loc.numel() > 0 and not torch.compiler.is_compiling():
        raw = (
            validation.unwrap_functorch(flat_loc)
            if validation.is_inside_vmap(flat_loc)
            else flat_loc
        )
        numel = math.prod(int(s) for s in field.shape[1:])
        if bool((raw >= numel).any()):
            raise _DeepwaveValueError(
                f"locations contain out-of-bounds index >= {numel}."
            )


def _validate_compiled_eager_locs(
    field: torch.Tensor, flat_loc: torch.Tensor
) -> torch.Tensor:
    if torch.compiler.is_compiling() and not validation.in_functorch_or_fwd_ad():
        from deepwave._engine import custom_ops

        return cast(
            "torch.Tensor",
            custom_ops._validate_ops_locations_op(  # noqa: SLF001
                flat_loc, math.prod(list(field.shape[1:]))
            ),
        )
    return flat_loc


def scatter_add(
    field: torch.Tensor,
    amplitudes: torch.Tensor,
    locations: torch.Tensor,
    *,
    scale: float = 1.0,
    backend: str = "auto",
) -> torch.Tensor:
    """Inject sparse source amplitudes into a wavefield (differentiable).

    Adds ``scale * amplitudes`` into ``field`` at the specified integer grid
    locations, returning a new wavefield tensor without mutating ``field``.

    Args:
        field: Wavefield tensor of shape ``[n_shots, *grid_shape]``.
        amplitudes: Source amplitudes at one step, shape ``[n_shots, n_src]``.
        locations: Either flat 1-D integer indices ``[n_shots, n_src]``
            (negative values masked) or integer coordinates
            ``[n_shots, n_src, ndim]`` (all-``IGNORE_LOCATION`` masked).
            Floating-point coordinates are rejected; for off-grid sources,
            precompute integer indices and weighted amplitudes once outside
            the time loop with :class:`deepwave.Hicks` (``get_locations()``
            and ``source()``).
        scale: Scalar multiplier applied during injection.
        backend: ``"auto"``, ``"compiled"``, or ``"eager"``.

    Returns:
        Updated wavefield tensor of shape ``[n_shots, *grid_shape]``.
    """
    scale = validation.check_strict_float(scale, "scale")
    field = _require_tensor(field, "field")
    amplitudes = _require_tensor(amplitudes, "amplitudes")
    if field.ndim not in (2, 3, 4):
        raise _DeepwaveValueError(
            f"field must have 2..4 dims [n_shots, *spatial], got {tuple(field.shape)}."
        )
    flat_loc = _flatten_locations(locations, field.shape[1:], field.shape[0]).to(
        field.device
    )
    _validate_survey_inputs(field, flat_loc, amplitudes)
    if _should_use_eager(
        backend, [field, amplitudes], extra_transform_tensors=[locations, flat_loc]
    ):
        return _scatter_eager(
            field, amplitudes, _validate_compiled_eager_locs(field, flat_loc), scale
        )
    if torch.compiler.is_compiling():
        from deepwave._engine import custom_ops

        return cast(
            "torch.Tensor",
            custom_ops._ops_scatter_add_op(  # noqa: SLF001
                field, amplitudes, flat_loc, scale
            ),
        )
    return cast(
        "torch.Tensor",
        validation.apply_autograd(_ScatterAddFunc, field, amplitudes, flat_loc, scale),
    )


def gather(
    field: torch.Tensor,
    locations: torch.Tensor,
    *,
    scale: float = 1.0,
    backend: str = "auto",
) -> torch.Tensor:
    """Record sparse receiver samples from a wavefield (differentiable).

    Samples ``scale * field`` at the specified integer grid locations.

    Args:
        field: Wavefield tensor of shape ``[n_shots, *grid_shape]``.
        locations: Either flat 1-D integer indices ``[n_shots, n_rec]``
            (negative values masked) or integer coordinates
            ``[n_shots, n_rec, ndim]`` (all-``IGNORE_LOCATION`` masked).
            Floating-point coordinates are rejected; for off-grid receivers,
            precompute integer indices once outside the time loop with
            :meth:`deepwave.Hicks.get_locations` and map the gathered traces
            back after the loop with :meth:`deepwave.Hicks.receiver`.
        scale: Scalar multiplier applied during recording.
        backend: ``"auto"``, ``"compiled"``, or ``"eager"``.

    Returns:
        Recorded samples of shape ``[n_shots, n_rec]``.
    """
    scale = validation.check_strict_float(scale, "scale")
    field = _require_tensor(field, "field")
    if field.ndim not in (2, 3, 4):
        raise _DeepwaveValueError(
            f"field must have 2..4 dims [n_shots, *spatial], got {tuple(field.shape)}."
        )
    flat_loc = _flatten_locations(locations, field.shape[1:], field.shape[0]).to(
        field.device
    )
    _validate_survey_inputs(field, flat_loc)
    if _should_use_eager(
        backend, [field], extra_transform_tensors=[locations, flat_loc]
    ):
        return _gather_eager(
            field, _validate_compiled_eager_locs(field, flat_loc), scale
        )
    if torch.compiler.is_compiling():
        from deepwave._engine import custom_ops

        return cast(
            "torch.Tensor",
            custom_ops._ops_gather_op(  # noqa: SLF001
                field, flat_loc, scale
            ),
        )
    return cast(
        "torch.Tensor", validation.apply_autograd(_GatherFunc, field, flat_loc, scale)
    )


# ---------------------------------------------------------------------------
# 6. C-PML / M-PML profile generator & Revolve time loop
# ---------------------------------------------------------------------------


def cpml_profiles(
    shape: Sequence[int],
    grid_spacing: _GridSpacing,
    dt: float,
    max_vel: float,
    *,
    pml_width: _PmlWidth = 20,
    accuracy: int = 4,
    pml_freq: float | None = None,
    grid: str = "scalar",
    mpml_fraction: float = 0.0,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
) -> list[torch.Tensor]:
    """Build CFS-C-PML (or M-PML) damping profiles for :mod:`deepwave.ops`.

    Args:
        shape: Total padded spatial grid shape ``(nx,)``, ``(ny, nx)``, or
            ``(nz, ny, nx)``, including both ``pml_width`` and the
            finite-difference guard cells on each face (unlike the built-in
            propagators, which pad ``pml_width`` outside the model). Each axis
            must leave at least one interior cell after subtracting guard cells
            and PML widths.
        grid_spacing: Cell spacing as a float or length-``ndim`` sequence.
        dt: Time step size (same time unit as ``max_vel``).
        max_vel: Maximum wave speed used to scale PML damping.
        pml_width: PML width in cells as an int or length-``2 * ndim`` sequence.
        accuracy: Spatial finite-difference accuracy order (2, 4, 6, or 8).
        pml_freq: Dominant frequency for the C-PML frequency shift (Hz).
            Defaults to ``25.0`` when omitted.
        grid: Operator layout that will consume the profiles:
            ``"scalar"`` (for :func:`laplacian_cpml`, returns ``3 * ndim``
            tensors), ``"staggered_half"`` (for :func:`staggered_grad_cpml`,
            returns ``2 * ndim`` half-node tensors), ``"staggered_int"``
            (for :func:`staggered_div_cpml`, returns ``2 * ndim`` integer-node
            tensors), or ``"elastic"`` (for :func:`stress_divergence_cpml` and
            :func:`symmetric_strain_rate_cpml`, returns ``4 * ndim`` tensors).
        mpml_fraction: Multiaxial PML cross-damping fraction (``>= 0``). When
            positive, returns full-grid M-PML profiles for staggered grids.
        dtype: Output tensor dtype (``torch.float32`` or ``torch.float64``).
        device: Output tensor device.

    Returns:
        List of PML profile tensors in the exact layout expected by the
        corresponding operator's ``pml_profiles`` argument.
    """
    if isinstance(shape, (str, bytes)) or not isinstance(shape, Sequence):
        raise _DeepwaveTypeError(
            "shape must be a sequence of 1..3 positive ints; "
            f"got {type(shape).__name__}."
        )
    ndim = len(shape)
    if ndim not in (1, 2, 3):
        raise _DeepwaveValueError(
            f"shape must be 1-D, 2-D, or 3-D; got {tuple(shape)}."
        )
    if any(
        validation._is_bool(s) or not isinstance(s, int) or s <= 0  # noqa: SLF001
        for s in shape
    ):
        raise _DeepwaveValueError(
            f"shape entries must be positive ints; got {tuple(shape)}."
        )
    dt_f = validation.check_strict_float(dt, "dt")
    if dt_f == 0.0:
        raise _DeepwaveValueError(f"dt must be non-zero and finite; got {dt!r}.")
    max_vel_f = validation.check_strict_float(max_vel, "max_vel", positive=True)
    if dtype not in (torch.float32, torch.float64):
        raise _DeepwaveValueError(
            f"dtype must be torch.float32 or torch.float64; got {dtype!r}."
        )
    accuracy = discretise.set_accuracy(accuracy)
    gs = [float(x) for x in discretise.set_grid_spacing(grid_spacing, ndim)]
    pw = discretise.set_pml_width(pml_width, ndim)
    freq = (
        25.0
        if pml_freq is None
        else validation.check_strict_float(pml_freq, "pml_freq", non_negative=True)
    )
    try:
        dev = torch.device(device)
    except (TypeError, RuntimeError) as exc:
        raise _DeepwaveValueError(f"Invalid device {device!r}: {exc}") from exc
    pad = accuracy // 2
    if grid not in ("scalar", "elastic", "staggered_int", "staggered_half"):
        raise _DeepwaveValueError(
            "grid must be 'scalar', 'staggered_int', 'staggered_half', or 'elastic'; "
            f"got {grid!r}."
        )
    mpml_f = validation.validate_mpml_fraction("cpml_profiles", mpml_fraction, ndim)
    if grid == "scalar" and mpml_f != 0.0:
        raise _DeepwaveValueError(
            "mpml_fraction > 0 is only supported for staggered/elastic grids."
        )
    fd_pad_check = (
        [pad] * (2 * ndim)
        if grid == "scalar"
        else [pad if i % 2 == 0 else pad - 1 for i in range(2 * ndim)]
    )
    for d in range(ndim):
        avail = int(shape[d]) - fd_pad_check[2 * d] - fd_pad_check[2 * d + 1]
        if avail < 1 or pw[2 * d] + pw[2 * d + 1] >= avail:
            raise _DeepwaveValueError(
                f"pml_width {pw[2 * d : 2 * d + 2]} overlaps or leaves no "
                f"interior cells on axis {d} of shape {tuple(shape)} "
                f"(available cells after FD padding: {avail})."
            )
    if grid == "scalar":
        return _physics.set_regular_pml_profiles(
            pw,
            accuracy,
            fd_pad_check,
            dt_f,
            gs,
            max_vel_f,
            dtype,
            dev,
            freq,
            tuple(int(s) for s in shape),
            clone=True,
        )
    all_p = _physics.set_staggered_pml_profiles(
        pw,
        accuracy,
        fd_pad_check,
        dt_f,
        gs,
        max_vel_f,
        dtype,
        dev,
        freq,
        tuple(int(s) for s in shape),
        mpml_fraction=mpml_f,
        clone=True,
    )
    if grid == "elastic":
        return all_p
    off = 0 if grid == "staggered_int" else 2
    return [all_p[4 * a + k] for a in range(ndim) for k in (off, off + 1)]


def _rebuild_pytree(
    leaves: list[Any], spec: Any, pos: list[int], vals: tuple[torch.Tensor, ...]
) -> Any:
    if not pos:
        return _torch_pytree.tree_unflatten(leaves, spec)
    out = list(leaves)
    for p, v in zip(pos, vals, strict=True):
        out[p] = v
    return _torch_pytree.tree_unflatten(out, spec)


class _TimeLoopRevolveAdapter:
    def __init__(
        self,
        step_fn: Callable[..., Any],
        rebuild: Callable[[tuple[torch.Tensor, ...]], Any],
        in_det: tuple[torch.Tensor, ...],
        in_req: tuple[bool, ...],
        out_map: dict[int, int],
        grad_outs: Sequence[torch.Tensor | None],
    ) -> None:
        self.step_fn, self.rebuild, self.in_det, self.in_req = (
            step_fn,
            rebuild,
            in_det,
            in_req,
        )
        self.cur_in = rebuild(in_det)
        self.req_idx = [i for i, r in enumerate(in_req) if r]
        self.out_map, self.grad_outs = out_map, grad_outs
        self.acc_in_grads: list[torch.Tensor | None] = [None] * len(in_det)

    def advance_no_grad(
        self, state: tuple[torch.Tensor, ...], start: int, end: int
    ) -> tuple[torch.Tensor, ...]:
        # Clone incoming state so an in-place step_fn cannot overwrite the
        # caller's checkpoint buffer while recomputing forward segments.
        cur = tuple(s.detach().clone() for s in state)
        with torch.no_grad():
            for t in range(start, end):
                cur = tuple(s.detach() for s in self.step_fn(t, cur, self.cur_in)[0])
        return cur

    def reverse_step(
        self,
        step_idx: int,
        state: tuple[torch.Tensor, ...],
        grad_state: tuple[torch.Tensor | None, ...],
    ) -> tuple[torch.Tensor | None, ...]:
        # Create detached leaf variables and pass non-leaf clones into step_fn
        # so in-place additive or non-differentiable state updates work cleanly
        # without triggering leaf-in-place errors or corrupting checkpoints.
        st_leaves = tuple(
            s.detach().clone().requires_grad_(s.is_floating_point() or s.is_complex())
            for s in state
        )
        in_vars = tuple(
            x.detach().requires_grad_(r)
            for x, r in zip(self.in_det, self.in_req, strict=True)
        )
        with validation.enable_grad():
            st_in = tuple(s.clone() for s in st_leaves)
            next_st, out_t = self.step_fn(step_idx, st_in, self.rebuild(in_vars))
        ys = [
            ns
            for ns, gs in zip(next_st, grad_state, strict=True)
            if ns.requires_grad and gs is not None
        ]
        gs = [
            gs
            for ns, gs in zip(next_st, grad_state, strict=True)
            if ns.requires_grad and gs is not None
        ]
        oi = self.out_map.get(step_idx)
        if (
            oi is not None
            and out_t is not None
            and out_t.requires_grad
            and self.grad_outs[oi] is not None
        ):
            ys.append(out_t)
            gs.append(cast("torch.Tensor", self.grad_outs[oi]))
        st_req_idx = [i for i, s in enumerate(st_leaves) if s.requires_grad]
        diff_inputs = [
            *(st_leaves[i] for i in st_req_idx),
            *(in_vars[i] for i in self.req_idx),
        ]
        if not ys or not diff_inputs:
            return tuple(
                torch.zeros_like(s) if s.requires_grad else None for s in st_leaves
            )
        grads = torch.autograd.grad(
            ys,
            diff_inputs,
            grad_outputs=gs,
            allow_unused=True,
        )
        n_st_req = len(st_req_idx)
        for idx, g_in in zip(self.req_idx, grads[n_st_req:], strict=True):
            if g_in is not None:
                prev = self.acc_in_grads[idx]
                self.acc_in_grads[idx] = g_in if prev is None else prev + g_in
        next_grad_state: list[torch.Tensor | None] = [None] * len(state)
        for pos, g in zip(st_req_idx, grads[:n_st_req], strict=True):
            next_grad_state[pos] = g if g is not None else torch.zeros_like(state[pos])
        return tuple(next_grad_state)

    def pack_checkpoint(self, state: Any) -> Any:
        # Clone state tensors on checkpoint save/restore so in-place updates
        # inside step_fn never silently corrupt saved checkpoints.
        return tuple(s.detach().clone() for s in state)

    def unpack_checkpoint(self, saved: Any) -> Any:
        return tuple(s.detach().clone() for s in saved)


class _RevolveTimeLoopFunc(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        step_fn: Callable[..., Any],
        in_leaves: list[Any],
        in_spec: Any,
        tensor_pos: list[int],
        nt: int,
        budget: int,
        n_state: int,
        *state_and_in: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        # Clone initial state and every packed checkpoint/output so an in-place
        # step_fn cannot mutate saved inputs or checkpoints.
        init_st = tuple(t.detach().clone() for t in state_and_in[:n_state])
        cur_in = _rebuild_pytree(
            in_leaves,
            in_spec,
            tensor_pos,
            tuple(t.detach() for t in state_and_in[n_state:]),
        )
        outs, out_steps = [], []

        def _adv(st: tuple[torch.Tensor, ...], t: int) -> tuple[torch.Tensor, ...]:
            sn, ot = step_fn(t, st, cur_in)
            if ot is not None:
                outs.append(ot.detach().clone())
                out_steps.append(t)
            return tuple(s.detach() for s in sn)

        with torch.no_grad():
            final_st, slots = revolve.run_revolve_forward(
                init_st,
                nt,
                budget,
                advance_one=_adv,
                pack_checkpoint=lambda s: tuple(t.detach().clone() for t in s),
            )
        # Save checkpoints via ctx.save_for_backward so PyTorch saved_tensors_hooks
        # (e.g. torch.autograd.graph.save_on_cpu) offload checkpoints as well as
        # inputs, and replace tensor slots in ctx.in_leaves with None placeholders
        # so input GPU tensors are not pinned outside saved_tensors_hooks.
        slot_steps = tuple(slots.keys())
        flat_ckpts = tuple(t for step in slot_steps for t in slots[step])
        ctx.save_for_backward(
            *(t.clone() if t.is_inference() else t for t in state_and_in),
            *flat_ckpts,
        )
        t_pos_set = set(tensor_pos)
        stripped_leaves = [
            None if i in t_pos_set else v for i, v in enumerate(in_leaves)
        ]
        ctx.consumed = False
        ctx.slot_steps = slot_steps
        ctx.n_state_in = len(state_and_in)
        ctx.step_fn, ctx.in_leaves, ctx.in_spec, ctx.tensor_pos = (
            step_fn,
            stripped_leaves,
            in_spec,
            tensor_pos,
        )
        ctx.nt, ctx.budget, ctx.n_state = nt, budget, n_state
        ctx.out_map = {t_s: i for i, t_s in enumerate(out_steps)}
        ctx.final_meta = tuple((s.shape, s.dtype, s.device) for s in final_st)
        ctx.in_rg = tuple(t.requires_grad for t in state_and_in[n_state:])
        ctx.st_rg = tuple(t.requires_grad for t in state_and_in[:n_state])
        return (*final_st, *outs)

    @staticmethod
    def backward(
        ctx: Any, *grad_outputs: torch.Tensor | None
    ) -> tuple[torch.Tensor | None, ...]:
        if torch.is_grad_enabled():
            raise _DeepwaveRuntimeError(
                "revolve_time_loop does not support create_graph=True; unroll the loop "
                "directly."
            )
        if ctx.consumed:
            raise _DeepwaveRuntimeError(
                "revolve_time_loop checkpoints were freed after the first backward "
                "pass; retain_graph=True with multiple backward passes is not "
                "supported."
            )
        ctx.consumed = True
        saved, n_s, n_si = ctx.saved_tensors, ctx.n_state, ctx.n_state_in
        state_in_saved = saved[:n_si]
        ckpt_saved = saved[n_si:]
        ckpts = {
            step: tuple(ckpt_saved[i * n_s : (i + 1) * n_s])
            for i, step in enumerate(ctx.slot_steps)
        }
        g_st = tuple(
            g if g is not None else torch.zeros(sh, dtype=dt, device=dev)
            for g, (sh, dt, dev) in zip(grad_outputs[:n_s], ctx.final_meta, strict=True)
        )
        adapter = _TimeLoopRevolveAdapter(
            ctx.step_fn,
            lambda vs: _rebuild_pytree(ctx.in_leaves, ctx.in_spec, ctx.tensor_pos, vs),
            tuple(t.detach() for t in state_in_saved[n_s:]),
            ctx.in_rg,
            ctx.out_map,
            grad_outputs[n_s:],
        )
        final_gs = revolve.run_revolve_reverse(
            0,
            ctx.nt,
            ctx.budget,
            tuple(t.detach().clone() for t in state_in_saved[:n_s]),
            g_st,
            interior_ckpts=ckpts,
            adapter=adapter,
        )
        return (
            *([None] * 7),
            *(g if r else None for g, r in zip(final_gs, ctx.st_rg, strict=True)),
            *adapter.acc_in_grads,
        )


def _find_hidden_grad_tensor(
    obj: Any,
    known_ids: set[int],
    visited: set[int],
    *,
    depth: int = 0,
    path: str = "",
) -> str | None:
    """Return a diagnostic label if ``obj`` hides a ``requires_grad`` tensor."""
    if (
        depth > 8
        or obj is None
        or isinstance(obj, (int, float, bool, str, bytes, type, types.ModuleType))
    ):
        return None
    obj_id = id(obj)
    if obj_id in visited:
        return None
    visited.add(obj_id)
    if isinstance(obj, torch.Tensor):
        if obj.requires_grad and obj_id not in known_ids:
            return path or "tensor"
        return None
    if isinstance(obj, torch.nn.Module):
        for name, param in obj.named_parameters():
            if param.requires_grad and id(param) not in known_ids:
                return f"{path}.{name}" if path else f"{type(obj).__name__}.{name}"
        for name, buf in obj.named_buffers():
            if buf.requires_grad and id(buf) not in known_ids:
                return f"{path}.{name}" if path else f"{type(obj).__name__}.{name}"
        # Fall through to __dict__/__slots__ so non-Parameter tensor attributes
        # and nested containers on modules or submodules are also inspected.
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        for f in dataclasses.fields(obj):
            if hasattr(obj, f.name):
                hit = _find_hidden_grad_tensor(
                    getattr(obj, f.name),
                    known_ids,
                    visited,
                    depth=depth + 1,
                    path=f"{path}.{f.name}"
                    if path
                    else f"{type(obj).__name__}.{f.name}",
                )
                if hit is not None:
                    return hit
        return None
    if isinstance(obj, functools.partial):
        for item in (*obj.args, *obj.keywords.values(), obj.func):
            hit = _find_hidden_grad_tensor(
                item,
                known_ids,
                visited,
                depth=depth + 1,
                path=f"{path}(partial)" if path else "partial",
            )
            if hit is not None:
                return hit
        return None
    if inspect.isfunction(obj) or inspect.ismethod(obj):
        mod_name = getattr(obj, "__module__", "") or ""
        top_pkg = mod_name.split(".", 1)[0]
        if top_pkg in ("torch", "deepwave", "numpy", "builtins", "functools", "typing"):
            return None
        bound_self = getattr(obj, "__self__", None)
        if bound_self is not None:
            hit = _find_hidden_grad_tensor(
                bound_self,
                known_ids,
                visited,
                depth=depth + 1,
                path=f"{path}.__self__" if path else "__self__",
            )
            if hit is not None:
                return hit
        try:
            cvars = inspect.getclosurevars(obj)
        except TypeError:
            cvars = None
        if cvars is not None:
            for scope, mapping in (
                ("closure", cvars.nonlocals),
                ("global", cvars.globals),
            ):
                for name, val in mapping.items():
                    hit = _find_hidden_grad_tensor(
                        val,
                        known_ids,
                        visited,
                        depth=depth + 1,
                        path=(
                            f"{path}->{scope} {name!r}"
                            if path
                            else f"{scope} variable {name!r}"
                        ),
                    )
                    if hit is not None:
                        return hit
        return None
    if isinstance(obj, (tuple, list, set, frozenset)):
        for i, item in enumerate(obj):
            hit = _find_hidden_grad_tensor(
                item, known_ids, visited, depth=depth + 1, path=f"{path}[{i}]"
            )
            if hit is not None:
                return hit
        return None
    if isinstance(obj, dict):
        for k, v in obj.items():
            hit = _find_hidden_grad_tensor(
                v, known_ids, visited, depth=depth + 1, path=f"{path}[{k!r}]"
            )
            if hit is not None:
                return hit
        return None
    obj_dict = getattr(obj, "__dict__", None)
    if isinstance(obj_dict, dict):
        for k, v in obj_dict.items():
            hit = _find_hidden_grad_tensor(
                v,
                known_ids,
                visited,
                depth=depth + 1,
                path=f"{path}.{k}" if path else f"{type(obj).__name__}.{k}",
            )
            if hit is not None:
                return hit
    slots = getattr(type(obj), "__slots__", ())
    if isinstance(slots, str):
        slots = (slots,)
    for slot in slots:
        if hasattr(obj, slot):
            hit = _find_hidden_grad_tensor(
                getattr(obj, slot),
                known_ids,
                visited,
                depth=depth + 1,
                path=f"{path}.{slot}" if path else f"{type(obj).__name__}.{slot}",
            )
            if hit is not None:
                return hit
    cls = type(obj)
    cls_top_pkg = (getattr(cls, "__module__", "") or "").split(".", 1)[0]
    if cls_top_pkg not in (
        "builtins",
        "torch",
        "deepwave",
        "numpy",
        "functools",
        "typing",
        "collections",
        "types",
    ):
        for attr_name, attr_val in cls.__dict__.items():
            if inspect.isfunction(attr_val):
                hit = _find_hidden_grad_tensor(
                    attr_val,
                    known_ids,
                    visited,
                    depth=depth + 1,
                    path=(
                        f"{path}.{attr_name}" if path else f"{cls.__name__}.{attr_name}"
                    ),
                )
                if hit is not None:
                    return hit
    return None


def _check_revolve_hidden_grads(
    step_fn: Callable[..., Any],
    leaves: list[Any],
    known_ids: set[int],
) -> None:
    visited: set[int] = set()
    for leaf in leaves:
        if isinstance(leaf, torch.Tensor):
            continue
        hit = _find_hidden_grad_tensor(leaf, known_ids, visited, path="inputs")
        if hit is not None:
            raise _DeepwaveValueError(
                f"revolve_time_loop: {hit} holds a tensor with requires_grad=True "
                "inside a container that PyTorch's pytree does not traverse "
                f"({type(leaf).__name__}), so it would silently receive no gradient. "
                "Pass differentiable tensors in inputs as a Tensor, tuple, list, "
                "dict, or NamedTuple (or register the container with "
                "torch.utils._pytree)."
            )
    # Inspect step_fn closures, functools.partial args/keywords, and bound self.
    fn: Any = step_fn
    while isinstance(fn, functools.partial):
        for item in (*fn.args, *fn.keywords.values()):
            hit = _find_hidden_grad_tensor(
                item, known_ids, visited, path="step_fn(partial)"
            )
            if hit is not None:
                raise _DeepwaveValueError(
                    f"revolve_time_loop: {hit} is captured by functools.partial "
                    "on step_fn with requires_grad=True and would silently receive "
                    "no gradient. Pass all differentiable tensors via inputs=."
                )
        fn = fn.func
    bound_self = getattr(fn, "__self__", None)
    if bound_self is not None:
        hit = _find_hidden_grad_tensor(
            bound_self, known_ids, visited, path="step_fn.__self__"
        )
        if hit is not None:
            raise _DeepwaveValueError(
                f"revolve_time_loop: {hit} is bound on step_fn with "
                "requires_grad=True and would silently receive no gradient. "
                "Pass all differentiable tensors via inputs=."
            )
    if not inspect.isfunction(fn) and not inspect.ismethod(fn):
        hit = _find_hidden_grad_tensor(fn, known_ids, visited, path="step_fn")
        if hit is not None:
            raise _DeepwaveValueError(
                f"revolve_time_loop: {hit} is stored on callable step_fn with "
                "requires_grad=True and would silently receive no gradient. "
                "Pass all differentiable tensors via inputs=."
            )
        call_fn = type(fn).__call__
        if inspect.isfunction(call_fn):
            fn = call_fn
    if inspect.isfunction(fn) or inspect.ismethod(fn):
        try:
            cvars = inspect.getclosurevars(fn)
        except TypeError:
            cvars = None
        if cvars is not None:
            for scope, mapping in (
                ("closure", cvars.nonlocals),
                ("global", cvars.globals),
            ):
                for name, val in mapping.items():
                    hit = _find_hidden_grad_tensor(
                        val, known_ids, visited, path=f"{scope} variable {name!r}"
                    )
                    if hit is not None:
                        raise _DeepwaveValueError(
                            f"revolve_time_loop: {hit} is closed over by step_fn "
                            "with requires_grad=True and would silently receive no "
                            "gradient. Pass all differentiable tensors via inputs=."
                        )


def revolve_time_loop(
    step_fn: Callable[
        [int, tuple[torch.Tensor, ...], Any],
        tuple[tuple[torch.Tensor, ...], torch.Tensor | None],
    ],
    state: Sequence[torch.Tensor],
    inputs: Any,
    nt: int,
    *,
    n_checkpoints: int | None = None,
) -> tuple[tuple[torch.Tensor, ...], list[torch.Tensor]]:
    """Run a differentiable time loop with optimal Revolve binomial checkpointing.

    Splits ``nt`` steps using Griewank & Walther's optimal binomial schedule
    so peak activation memory scales strictly as ``O(n_checkpoints)`` while
    minimising forward recomputation. Both ``loss.backward()`` and
    ``torch.autograd.grad()`` are supported natively.

    Args:
        step_fn: Callable ``(t, state, inputs) -> (next_state, step_output)``
            where ``state`` is a tuple of wavefield tensors and ``step_output``
            is either a tensor (e.g. recorded receiver sample) or ``None``.
        state: Initial sequence of wavefield tensors.
        inputs: Time-invariant parameters and source schedules passed to
            ``step_fn`` (e.g. a tuple or dict of model, source, and module
            parameter tensors). Every tensor with ``requires_grad=True`` read
            by ``step_fn`` must live inside ``state`` or ``inputs`` in a
            standard PyTorch pytree (``Tensor``, ``tuple``, ``list``, ``dict``,
            or ``NamedTuple``) rather than being closed over or wrapped inside
            an ``nn.Module``; otherwise :exc:`deepwave.DeepwaveValueError` is
            raised. When compiling with ``torch.compile(fullgraph=True)``,
            compile a time-independent inner step function (slicing ``t`` in a
            thin Python ``step_fn`` wrapper) rather than compiling ``step_fn``
            directly or wrapping ``revolve_time_loop`` itself.
        nt: Total number of time steps (``>= 0``).
        n_checkpoints: Number of saved state checkpoints. Defaults to
            ``max(1, int(math.ceil(math.sqrt(nt))))`` when ``nt > 1``.

    Returns:
        ``(final_state, outputs)`` where ``final_state`` is the tuple of final
        wavefield tensors and ``outputs`` is the list of non-``None``
        ``step_output`` tensors in chronological order.
    """
    if not callable(step_fn):
        raise _DeepwaveTypeError(
            f"step_fn must be callable, got {type(step_fn).__name__}."
        )
    nt = validation.check_strict_int(nt, "nt", min_value=0)
    cur = tuple(_require_tensor_sequence(state, "state"))
    if nt == 0:
        return cur, []
    budget = (
        max(1, math.ceil(math.sqrt(nt)))
        if n_checkpoints is None
        else validation.check_strict_int(n_checkpoints, "n_checkpoints", min_value=0)
    )
    leaves, spec = _torch_pytree.tree_flatten(inputs)
    t_pos = [i for i, x in enumerate(leaves) if isinstance(x, torch.Tensor)]
    in_t = tuple(leaves[i] for i in t_pos)
    all_t = (*cur, *in_t)
    # Fall back to direct unrolling under torch.compile or functorch/forward-AD
    # transforms (grad/jacrev/vmap/jvp), matching the spatial ops transform
    # contract so Dynamo traces full graphs cleanly without pytree LeafSpec
    # errors and custom autograd.Function does not crash inside torch.func.
    in_xform = (
        torch.compiler.is_compiling()
        or validation.in_functorch_or_fwd_ad()
        or any(validation.is_inside_vmap(t) for t in all_t)
        or any(validation.unpack_dual(t).tangent is not None for t in all_t)
    )
    if in_xform or not torch.is_grad_enabled() or nt <= 1 or budget == 0:
        outs = []
        for t in range(nt):
            sn, ot = step_fn(t, cur, inputs)
            cur = tuple(sn)
            if ot is not None:
                outs.append(ot)
        return cur, outs
    _check_revolve_hidden_grads(step_fn, leaves, {id(t) for t in all_t})
    if not any(t.requires_grad for t in all_t):
        outs = []
        for t in range(nt):
            sn, ot = step_fn(t, cur, inputs)
            cur = tuple(sn)
            if ot is not None:
                outs.append(ot)
        return cur, outs
    packed = cast(
        "tuple[torch.Tensor, ...]",
        validation.apply_autograd(
            _RevolveTimeLoopFunc,
            step_fn,
            leaves,
            spec,
            t_pos,
            nt,
            budget,
            len(cur),
            *cur,
            *in_t,
        ),
    )
    return packed[: len(cur)], list(packed[len(cur) :])
