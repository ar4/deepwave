"""Regular and staggered CFS-C-PML / M-PML profile construction with caching."""

from __future__ import annotations

import math
import threading
from collections import OrderedDict
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable

import torch
import torch._C._functorch as _functorch

from deepwave import _engine
from deepwave._engine.validation import (
    _base_level_dispatch,
    _torch_is_compiling,
    is_current_stream_capturing,
    is_finite_float,
    record_cuda_event,
)
from deepwave._exceptions import DeepwaveValueError
from deepwave._physics.stencils import reg_diff1

_PML_CACHE_LOCK = threading.Lock()
_PML_CACHE: OrderedDict[tuple[Any, ...], tuple[tuple[torch.Tensor, ...], int, Any]] = (
    OrderedDict()
)
_PML_CACHE_MAX = 128


def clear_pml_cache() -> None:
    """Release all cached PML profile tensors and recorded CUDA events."""
    with _PML_CACHE_LOCK:
        _PML_CACHE.clear()


def _canonical_device(device: torch.device) -> torch.device:
    if device.type == "cuda" and device.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return device


def _cached_profiles(
    key: tuple[Any, ...],
    device: torch.device,
    builder: Callable[[], list[torch.Tensor]],
    *,
    clone: bool = False,
) -> list[torch.Tensor]:
    device = _canonical_device(device)
    compiling = _torch_is_compiling()
    if not compiling and device.type == "cuda":
        with torch.cuda.device(device):
            capturing = is_current_stream_capturing()
    else:
        capturing = False
    if not compiling and not capturing:
        with _PML_CACHE_LOCK:
            hit = _PML_CACHE.get(key)
            if hit is not None:
                _PML_CACHE.move_to_end(key)
                profs, src_stream, ev = hit
                if device.type == "cuda" and ev is not None:
                    cur = torch.cuda.current_stream(device)
                    if cur.cuda_stream != src_stream:
                        cur.wait_event(ev)
                        for p in profs:
                            p.record_stream(cur)
                return [p.clone() for p in profs] if clone else list(profs)

    if compiling:
        with torch.no_grad():
            profiles = builder()
    else:
        # Exit both functorch layers and inference_mode before constructing
        # cached tensors so a first call inside torch.func transforms (e.g.
        # grad(grad(...))) or torch.inference_mode() cannot poison _PML_CACHE
        # with wrapped/inference tensors for subsequent autograd calls.
        with _base_level_dispatch(), torch.inference_mode(False), torch.no_grad():
            profiles = builder()

    if (
        not compiling
        and not capturing
        and all(
            not p.requires_grad and not _functorch.is_functorch_wrapped_tensor(p)
            for p in profiles
        )
    ):
        ev = None
        src_stream = 0
        if device.type == "cuda":
            cur = torch.cuda.current_stream(device)
            src_stream = int(cur.cuda_stream)
            ev = record_cuda_event(device, cur)
        with _PML_CACHE_LOCK:
            _PML_CACHE[key] = (tuple(profiles), src_stream, ev)
            if len(_PML_CACHE) > _PML_CACHE_MAX:
                _PML_CACHE.popitem(last=False)
        if clone:
            return [p.clone() for p in profiles]
    return profiles


def _axis_broadcast(vec: torch.Tensor, dim: int, ndim: int) -> torch.Tensor:
    shape = [1] * (ndim + 1)
    shape[1 + dim] = vec.numel()
    return vec.reshape(shape)


def set_regular_pml_profiles(
    pml_width: list[int],
    accuracy: int,
    fd_pad: list[int],
    dt: float,
    grid_spacing: list[float],
    max_vel: float,
    dtype: torch.dtype,
    device: torch.device,
    pml_freq: float,
    shape: tuple[int, ...],
    *,
    clone: bool = False,
) -> list[torch.Tensor]:
    """Build 1-D broadcastable ``[a, b, db]`` per axis for regular-grid CPML."""
    device = _canonical_device(device)
    key = (
        "reg",
        tuple(int(w) for w in pml_width),
        int(accuracy),
        tuple(int(p) for p in fd_pad),
        float(dt),
        tuple(float(g) for g in grid_spacing),
        float(max_vel),
        dtype,
        device,
        float(pml_freq),
        tuple(int(s) for s in shape),
    )

    def _build() -> list[torch.Tensor]:
        ndim = len(shape)
        out: list[torch.Tensor] = []
        for dim in range(ndim):
            p_start = [
                float(fd_pad[dim * 2] + pml_width[dim * 2]),
                float(shape[dim] - 1 - fd_pad[dim * 2 + 1] - pml_width[dim * 2 + 1]),
            ]
            a, b = _engine.setup_pml(
                pml_width[2 * dim : 2 * dim + 2],
                p_start,
                grid_spacing[dim],
                dt,
                shape[dim],
                max_vel,
                dtype,
                device,
                pml_freq,
            )
            db = reg_diff1(b, 0, accuracy, 1 / grid_spacing[dim], 1)
            out.extend(
                [
                    _axis_broadcast(a, dim, ndim),
                    _axis_broadcast(b, dim, ndim),
                    _axis_broadcast(db, dim, ndim),
                ]
            )
        return out

    return _cached_profiles(key, device, _build, clone=clone)


def _mpml_combine(
    sigma_self: torch.Tensor,
    sigma_others: list[torch.Tensor],
    alpha_self: torch.Tensor,
    active: torch.Tensor,
    *,
    logarithmic: bool,
    zero_step: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    sigma = sigma_self
    for other in sigma_others:
        sigma = torch.logaddexp(sigma, other) if logarithmic else sigma + other
    if zero_step:
        return active.to(sigma.dtype), torch.zeros_like(sigma)
    if logarithmic:
        total_log = torch.logaddexp(sigma, alpha_self)
        safe_log = torch.where(torch.isneginf(total_log), 0.0, total_log)
        ratio = (sigma - safe_log).exp().clamp(0, 1)
        total = total_log.exp()
    else:
        total = sigma + alpha_self
        ratio = (sigma / torch.where(total == 0, 1.0, total)).clamp(0, 1)
    return torch.where(active, torch.exp(-total), 0.0), ratio * torch.expm1(
        -total
    ).clamp(-1, 0)


def _mpml_log_combine_chunks(
    sigma: list[torch.Tensor],
    alpha: torch.Tensor,
    active: list[torch.Tensor],
    axis: int,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    zero_step: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    size = math.prod(shape)
    a = torch.empty(size, dtype=dtype, device=alpha.device)
    b = torch.empty_like(a)
    strides = [math.prod(shape[d + 1 :]) for d in range(len(shape))]
    for begin in range(0, size, 65536):
        end = min(size, begin + 65536)
        linear = torch.arange(begin, end, device=alpha.device)
        indices = [(linear // s) % n for s, n in zip(strides, shape, strict=True)]
        damping = [p[idx] for p, idx in zip(sigma, indices, strict=True)]
        mask = active[0][indices[0]]
        for d in range(1, len(shape)):
            mask = mask | active[d][indices[d]]
        ca, cb = _mpml_combine(
            damping[axis],
            [v for d, v in enumerate(damping) if d != axis],
            alpha[indices[axis]],
            mask,
            logarithmic=True,
            zero_step=zero_step,
        )
        a[begin:end], b[begin:end] = ca, cb
    return a.reshape(1, *shape), b.reshape(1, *shape)


def _set_pml_profiles_mpml(
    pml_width: list[int],
    fd_pad: list[int],
    dt: float,
    grid_spacing: list[float],
    max_vel: float,
    dtype: torch.dtype,
    device: torch.device,
    pml_freq: float,
    shape: tuple[int, ...],
    mpml_fraction: float,
) -> list[torch.Tensor]:
    """Build multiaxial (M-PML) profiles (cross-damping ``mpml_fraction``)."""
    if not is_finite_float(pml_freq) or pml_freq < 0.0:
        raise DeepwaveValueError(
            f"pml_freq must be finite and non-negative, but got {pml_freq}."
        )
    ndim = len(shape)
    pml_start = [
        [
            float(fd_pad[d * 2] + pml_width[d * 2]),
            float(shape[d] - 1 - fd_pad[d * 2 + 1] - pml_width[d * 2 + 1]),
        ]
        for d in range(ndim)
    ]
    scale_dt = abs(dt) if dt else 1.0
    vel_scales = [
        _engine.product_ratio_parts(max_vel, scale_dt, g) for g in grid_spacing
    ]
    freq_scale = _engine.product_ratio_parts(pml_freq, scale_dt, 1.0)
    width = max(1, *pml_width)
    finfo = torch.finfo(dtype)
    low = math.frexp(finfo.tiny)[1] + 4 + math.ceil(3 * math.log2(width) + 2)
    high = math.frexp(finfo.max)[1] - 8
    cross_exp = math.frexp(mpml_fraction)[1]
    logarithmic = any(
        m != 0 and not low <= e <= high for m, e in [*vel_scales, freq_scale]
    ) or any(m != 0 and e + cross_exp < low for m, e in vel_scales)
    work_dtype = torch.float64 if logarithmic else dtype

    sigma: dict[float, list[torch.Tensor]] = {0.0: [], 0.5: []}
    alpha: dict[float, list[torch.Tensor]] = {0.0: [], 0.5: []}
    active: dict[float, list[torch.Tensor]] = {0.0: [], 0.5: []}
    fm, fe = freq_scale
    for start in (0.0, 0.5):
        for dim in range(ndim):
            s, al, mask = _engine.pml_sigma_alpha(
                pml_width[2 * dim : 2 * dim + 2],
                pml_start[dim],
                1.0,
                shape[dim],
                1.0,
                work_dtype,
                device,
                1.0,
                start,
                0.001,
                2,
                logarithmic=logarithmic,
            )
            vm, ve = vel_scales[dim]
            if logarithmic:
                s = s + (math.log(vm) + ve * math.log(2) if vm else -math.inf)
                al = al + (math.log(fm) + fe * math.log(2) if fm else -math.inf)
            else:
                s = s * math.ldexp(vm, ve)
                al = al * math.ldexp(fm, fe)
            sigma[start].append(s)
            alpha[start].append(al)
            active[start].append(mask)

    others_scaled = [
        p + math.log(mpml_fraction) if logarithmic else p * mpml_fraction
        for p in sigma[0.0]
    ]
    out: list[torch.Tensor] = []
    for dim in range(ndim):
        for start in (0.0, 0.5):
            profs = [
                sigma[start][k] if k == dim else others_scaled[k] for k in range(ndim)
            ]
            masks = [
                active[start][k] if k == dim else active[0.0][k] for k in range(ndim)
            ]
            if logarithmic:
                a, b = _mpml_log_combine_chunks(
                    profs, alpha[start][dim], masks, dim, shape, dtype, dt == 0
                )
            else:
                bcast = [_axis_broadcast(p, k, ndim) for k, p in enumerate(profs)]
                mask = _axis_broadcast(masks[0], 0, ndim)
                for k in range(1, ndim):
                    mask = mask | _axis_broadcast(masks[k], k, ndim)
                a, b = _mpml_combine(
                    bcast[dim],
                    [v for k, v in enumerate(bcast) if k != dim],
                    _axis_broadcast(alpha[start][dim], dim, ndim),
                    mask,
                    logarithmic=False,
                    zero_step=dt == 0,
                )
            out.extend([a, b])
    return out


def set_staggered_pml_profiles(
    pml_width: list[int],
    accuracy: int,
    fd_pad: list[int],
    dt: float,
    grid_spacing: list[float],
    max_vel: float,
    dtype: torch.dtype,
    device: torch.device,
    pml_freq: float,
    shape: tuple[int, ...],
    mpml_fraction: float = 0.0,
    *,
    clone: bool = False,
) -> list[torch.Tensor]:
    """Build ``[a, b, ah, bh]`` per axis for staggered-grid CPML or M-PML."""
    del accuracy
    if mpml_fraction > 0:
        return _set_pml_profiles_mpml(
            pml_width,
            fd_pad,
            dt,
            grid_spacing,
            max_vel,
            dtype,
            device,
            pml_freq,
            shape,
            mpml_fraction,
        )
    device = _canonical_device(device)
    key = (
        "stag",
        tuple(int(w) for w in pml_width),
        tuple(int(p) for p in fd_pad),
        float(dt),
        tuple(float(g) for g in grid_spacing),
        float(max_vel),
        dtype,
        device,
        float(pml_freq),
        tuple(int(s) for s in shape),
    )

    def _build() -> list[torch.Tensor]:
        ndim = len(shape)
        out: list[torch.Tensor] = []
        for dim in range(ndim):
            p_start = [
                float(fd_pad[dim * 2] + pml_width[dim * 2]),
                float(shape[dim] - 1 - fd_pad[dim * 2 + 1] - pml_width[dim * 2 + 1]),
            ]
            for start in (0.0, 0.5):
                a, b = _engine.setup_pml(
                    pml_width[2 * dim : 2 * dim + 2],
                    p_start,
                    grid_spacing[dim],
                    dt,
                    shape[dim],
                    max_vel,
                    dtype,
                    device,
                    pml_freq,
                    start=start,
                )
                out.extend(
                    [_axis_broadcast(a, dim, ndim), _axis_broadcast(b, dim, ndim)]
                )
        return out

    return _cached_profiles(key, device, _build, clone=clone)


def build_pml_profiles(
    staggered: bool,
    setup: Any,
    fd_pad: list[int],
    model_shape: tuple[int, ...],
    *,
    mpml_fraction: float = 0.0,
) -> list[torch.Tensor]:
    """Build regular or staggered PML profiles from a prepared ``setup`` bundle."""
    if staggered:
        return set_staggered_pml_profiles(
            setup.pml_width,
            setup.accuracy,
            fd_pad,
            setup.dt,
            setup.grid_spacing,
            setup.max_vel,
            setup.dtype,
            setup.device,
            setup.pml_freq,
            model_shape,
            mpml_fraction=mpml_fraction,
        )
    return set_regular_pml_profiles(
        setup.pml_width,
        setup.accuracy,
        fd_pad,
        setup.dt,
        setup.grid_spacing,
        setup.max_vel,
        setup.dtype,
        setup.device,
        setup.pml_freq,
        model_shape,
    )
