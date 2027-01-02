"""Pseudo-acoustic VTI (Duveneck et al. 2008) wave propagation (2-D, 3-D)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, cast

import torch

import deepwave
from deepwave import _engine
from deepwave._engine.options import AcousticVtiOptions, Unpack
from deepwave._exceptions import DeepwaveNotImplementedError, DeepwaveValueError
from deepwave._physics import boundaries as _boundaries
from deepwave._physics import pml as _pml
from deepwave._physics import stencils as _stencils
from deepwave._physics.elastic_ops import (
    prepare_elastic_parameters as _prepare_elastic_parameters,
)
from deepwave.types import LocationsLike, PropagatorOutput

if TYPE_CHECKING:
    from deepwave.types import StorageLike, StorageMode, StoragePath

USER_MODEL_NAMES = ("c11", "c13", "c33", "buoyancy")


def acoustic_vti_model_names(ndim: int) -> list[str]:
    """Return ordered internal model tensor names for ``ndim``."""
    if ndim == 3:
        return ["c11", "c13", "c33", "buoyancy_z", "buoyancy_y", "buoyancy_x"]
    if ndim == 2:
        return ["c11", "c13", "c33", "buoyancy_y", "buoyancy_x"]
    raise DeepwaveValueError(
        "acoustic_vti: only 2 or 3 spatial dimensions are supported."
    )


def internal_model_grad_flags(
    model_requires_grad: Sequence[bool], ndim: int
) -> list[bool]:
    """Expand user model gradient flags to internal model slots."""
    c11, c13, c33, buoyancy = model_requires_grad
    return [c11, c13, c33] + [buoyancy] * ndim


def storage_slot_flags(model_requires_grad: Sequence[bool], ndim: int) -> list[bool]:
    """Return backward storage slot flags for the requested model gradients."""
    c11, c13, c33, buoyancy = model_requires_grad
    cn = c11 or c13 or c33
    return (
        [buoyancy, cn, buoyancy, cn, buoyancy, False]
        if ndim == 3
        else [buoyancy, cn] * ndim
    )


def user_model_grad_flags(models: Sequence[torch.Tensor], ndim: int) -> list[bool]:
    """Return per-user-model gradient requirement flags."""
    del ndim
    return [models[i].requires_grad for i in range(4)]


def acoustic_vti_wavefield_names(ndim: int) -> list[str]:
    """Return ordered internal wavefield names for ``ndim``."""
    if ndim == 3:
        return [
            "vz_0",
            "vy_0",
            "vx_0",
            "sigma_v_0",
            "sigma_h_0",
            "m_vzz_0",
            "m_vyy_0",
            "m_vxx_0",
            "m_sigma_v_z_0",
            "m_sigma_h_y_0",
            "m_sigma_h_x_0",
        ]
    if ndim == 2:
        return [
            "vy_0",
            "vx_0",
            "sigma_v_0",
            "sigma_h_0",
            "m_vyy_0",
            "m_vxx_0",
            "m_sigma_v_y_0",
            "m_sigma_h_x_0",
        ]
    raise DeepwaveValueError(
        "acoustic_vti: only 2 or 3 spatial dimensions are supported."
    )


def acoustic_vti_source_receiver_names(ndim: int) -> list[str]:
    """Return public receiver output field names for ``ndim``."""
    return ["z", "y", "x", "sigma_v", "sigma_h"][-(ndim + 2) :]


def acoustic_vti_source_channels(ndim: int) -> list[str]:
    """Return public source channel names for ``ndim``."""
    return ["pressure_rate", *acoustic_vti_source_receiver_names(ndim)]


def acoustic_vti_receiver_channels(ndim: int) -> list[str]:
    """Return public receiver channel names for ``ndim``."""
    return ["p", *acoustic_vti_source_receiver_names(ndim)]


def acoustic_vti_auxiliary_state_names(ndim: int) -> list[str]:
    """Return public auxiliary-state field names folded into ``AuxiliaryState``."""
    return [n for n in acoustic_vti_wavefield_names(ndim) if n.startswith("m_")]


def acoustic_vti_receiver_names(ndim: int) -> list[str]:
    """Return public receiver output field names for ``ndim``."""
    return [f"receiver_amplitudes_{c}" for c in acoustic_vti_receiver_channels(ndim)]


def acoustic_vti_output_names(ndim: int) -> list[str]:
    """Return ordered public ``PropagatorOutput`` field names for ``ndim``."""
    return [
        *_engine.collapse_auxiliary_state_names(
            acoustic_vti_wavefield_names(ndim), acoustic_vti_auxiliary_state_names(ndim)
        ),
        *acoustic_vti_receiver_names(ndim),
    ]


def _zero_edges_and_interiors_acoustic_vti(
    wavefields: list[torch.Tensor],
    ndim: int,
    fd_pad: int,
    fd_pad_list: list[int],
    pml_width: list[int],
    *,
    mpml: bool = False,
    **_kwargs: Any,
) -> None:
    half_grid = [[False] * ndim for _ in range(len(wavefields))]
    pml_edge_idx: list[list[int]] = []
    for dim in range(ndim):
        half_grid[dim][dim] = True
        half_grid[2 * ndim + 2 + dim][dim] = True
        pml_edge_idx.append([ndim + 2 + dim, 2 * ndim + 2 + dim])
    _stencils.zero_edges_and_interiors(
        wavefields,
        ndim,
        fd_pad,
        fd_pad_list,
        pml_width,
        half_grid,
        pml_edge_idx,
        interior=True,
        mpml=mpml,
    )


def acoustic_vti_pml_slab_axes(ndim: int) -> dict[str, int]:
    """Map C-PML memory-variable field names to their spatial damping axis."""
    if ndim == 3:
        return {
            "m_vzz_0": 0,
            "m_vyy_0": 1,
            "m_vxx_0": 2,
            "m_sigma_v_z_0": 0,
            "m_sigma_h_y_0": 1,
            "m_sigma_h_x_0": 2,
        }
    return {"m_vyy_0": 0, "m_vxx_0": 1, "m_sigma_v_y_0": 0, "m_sigma_h_x_0": 1}


def _vti_storage_slot_flags(
    models: list[torch.Tensor], ndim: int, _n_mechanisms: int = 1
) -> list[bool]:
    buoy, cn = models[-1].requires_grad, any(m.requires_grad for m in models[:3])
    return [buoy, cn, buoy, cn, buoy, False] if ndim == 3 else [buoy, cn] * ndim


SPEC = _engine.PropagatorSpec(
    name="acoustic_vti",
    status="experimental",
    ndims=(2, 3),
    source_channels=acoustic_vti_source_channels,
    receiver_channels=acoustic_vti_receiver_channels,
    synthetic_source_channels=frozenset({"pressure_rate"}),
    synthetic_receiver_channels=frozenset({"p"}),
    supported_options=frozenset({"mpml_fraction"}),
    staggered=True,
    model_names=acoustic_vti_model_names,
    wavefield_names=acoustic_vti_wavefield_names,
    n_source_types=lambda ndim: ndim + 2,
    n_receiver_types=lambda ndim: ndim + 2,
    output_names=acoustic_vti_output_names,
    auxiliary_state_names=acoustic_vti_auxiliary_state_names,
    public_wavefield_names=acoustic_vti_wavefield_names,
    pml_slab_axes=acoustic_vti_pml_slab_axes,
    core=_engine.CoreFamily.STAGGERED_SCALAR,
    zero_wavefields=_zero_edges_and_interiors_acoustic_vti,
    storage_slot_flags_fn=_vti_storage_slot_flags,
)


# ---------------------------------------------------------------------------
# Synthetic pressure channel expansion, constitutive prep, & pure-PyTorch PDE
# ---------------------------------------------------------------------------


def _expand_pressure_rate_sources(
    amplitudes_p: torch.Tensor | None,
    locations_p: LocationsLike | None,
    amplitudes_v: torch.Tensor | None,
    locations_v: LocationsLike | None,
    amplitudes_h: torch.Tensor | None,
    locations_h: LocationsLike | None,
) -> tuple[
    torch.Tensor | None,
    LocationsLike | None,
    torch.Tensor | None,
    LocationsLike | None,
]:
    if amplitudes_p is None and locations_p is None:
        return amplitudes_v, locations_v, amplitudes_h, locations_h
    if amplitudes_p is None or locations_p is None:
        raise _engine.unpaired_source_channel_error(
            "acoustic_vti", "_pressure_rate", amplitudes_p is None
        )
    negated = -amplitudes_p
    out: list[Any] = []
    for channel, amplitudes, locations in (
        ("sigma_v", amplitudes_v, locations_v),
        ("sigma_h", amplitudes_h, locations_h),
    ):
        if amplitudes is None and locations is None:
            out.extend([negated, locations_p])
            continue
        if amplitudes is None or locations is None:
            raise _engine.unpaired_source_channel_error(
                "acoustic_vti", f"_{channel}", amplitudes is None
            )
        if not isinstance(locations_p, torch.Tensor) or not isinstance(
            locations, torch.Tensor
        ):
            raise DeepwaveValueError(
                "acoustic_vti: source_locations_pressure_rate may be a deepwave.Hicks "
                f"object only when {channel} has no sources."
            )
        if (
            amplitudes.ndim != 3
            or negated.ndim != 3
            or amplitudes.shape[0] != negated.shape[0]
            or amplitudes.shape[2] != negated.shape[2]
            or amplitudes.dtype != negated.dtype
            or amplitudes.device != negated.device
        ):
            raise DeepwaveValueError(
                f"acoustic_vti: pressure_rate and {channel} source amplitudes "
                "must be 3-D tensors with matching shot count, nt, dtype, and device."
            )
        if (
            locations.ndim != 3
            or locations_p.ndim != 3
            or locations.shape[0] != locations_p.shape[0]
            or locations.shape[2] != locations_p.shape[2]
            or locations.device != locations_p.device
        ):
            raise DeepwaveValueError(
                f"acoustic_vti: pressure_rate and {channel} source locations "
                "must be 3-D tensors with matching shot count, spatial rank, "
                "and device."
            )
        can_dedup = (
            not locations_p.requires_grad
            and not locations.requires_grad
            and not _engine.torch_is_compiling()
            and _engine.values_readable(locations)
            and _engine.values_readable(locations_p)
            and _all_on_node(locations)
            and _all_on_node(locations_p)
        )
        if not can_dedup:
            out.extend(
                [
                    torch.cat([amplitudes, negated], dim=1),
                    torch.cat([locations, locations_p], dim=1),
                ]
            )
        else:
            # Sum amplitudes when pressure_rate and sigma_v/sigma_h share a
            # grid cell (integer or on-node float) so uniqueness validation
            # does not reject valid combined point sources.
            n_shots = amplitudes.shape[0]
            merged_amps = amplitudes.clone()
            extra_amps = negated.clone()
            extra_locs = locations_p.clone()
            own_int = (
                locations.round().to(torch.int64)
                if locations.is_floating_point()
                else locations
            )
            p_int = (
                locations_p.round().to(torch.int64)
                if locations_p.is_floating_point()
                else locations_p
            )
            for shot in range(n_shots):
                own_l = own_int[shot]
                p_l = p_int[shot]
                not_ign = ~(p_l == deepwave.IGNORE_LOCATION).all(dim=-1)
                active_p = p_l[not_ign]
                if active_p.shape[0] > 1:
                    uniq_p = torch.unique(active_p, dim=0)
                    if uniq_p.shape[0] < active_p.shape[0]:
                        raise DeepwaveValueError(
                            "acoustic_vti: source_locations_pressure_rate "
                            f"contains duplicate cell locations in shot {shot}."
                        )
                # Pairwise equality [n_p, n_own]
                eq = (p_l.unsqueeze(1) == own_l.unsqueeze(0)).all(dim=-1)
                eq = eq & not_ign.unsqueeze(1)
                hit = eq.any(dim=1)
                if bool(hit.any()):
                    match_idx = eq.to(torch.int64).argmax(dim=1)
                    hit_pos = hit.nonzero(as_tuple=False).flatten()
                    dst_idx = match_idx[hit_pos]
                    merged_amps[shot] = merged_amps[shot].index_add(
                        0, dst_idx, extra_amps[shot, hit_pos]
                    )
                    extra_amps[shot, hit_pos] = 0
                    extra_locs[shot, hit_pos] = deepwave.IGNORE_LOCATION
            out.extend(
                [
                    torch.cat([merged_amps, extra_amps], dim=1),
                    torch.cat([locations, extra_locs], dim=1),
                ]
            )
    return (
        cast("torch.Tensor | None", out[0]),
        cast("LocationsLike | None", out[1]),
        cast("torch.Tensor | None", out[2]),
        cast("LocationsLike | None", out[3]),
    )


def _own_receiver_count(locations: LocationsLike | None) -> int:
    if locations is None:
        return 0
    return int(
        locations.shape[1]
        if isinstance(locations, torch.Tensor)
        else locations.locations.shape[1]
    )


def _all_on_node(locs: torch.Tensor) -> bool:
    if not locs.is_floating_point() or locs.numel() == 0:
        return True
    ign = (locs == deepwave.IGNORE_LOCATION).all(dim=-1, keepdim=True)
    active = torch.where(ign, torch.zeros_like(locs), locs)
    return bool(
        torch.isfinite(active).all()
        and ((active - active.round()).abs() <= deepwave.ON_NODE_TOLERANCE).all()
    )


def _pressure_receiver_columns(
    own: torch.Tensor, pressure: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    if (
        own.ndim != 3
        or pressure.ndim != 3
        or own.shape[0] != pressure.shape[0]
        or own.shape[2] != pressure.shape[2]
        or own.device != pressure.device
    ):
        raise DeepwaveValueError(
            "acoustic_vti: pressure and sigma_v/sigma_h receiver locations "
            "must be 3-D tensors with matching shot count, spatial rank, "
            "and device."
        )
    combined = torch.cat([own, pressure], dim=1)
    device, (n_shots, n_total), n_own = (
        combined.device,
        combined.shape[:2],
        own.shape[1],
    )
    columns = torch.arange(n_own, n_total, device=device).expand(n_shots, -1).clone()
    if (
        n_total == 0
        or own.requires_grad
        or pressure.requires_grad
        or _engine.torch_is_compiling()
        or not (_engine.values_readable(own) and _engine.values_readable(pressure))
        or not (_all_on_node(own) and _all_on_node(pressure))
    ):
        return combined, columns
    combined_int = (
        combined.round().to(torch.int64) if combined.is_floating_point() else combined
    )
    positions, p_positions = (
        torch.arange(n_total, device=device),
        torch.arange(n_own, n_total, device=device),
    )
    for shot in range(n_shots):
        _, inverse = torch.unique(combined_int[shot], dim=0, return_inverse=True)
        n_u = int(inverse.max()) + 1
        first = torch.full(
            (n_u,), n_total, dtype=torch.long, device=device
        ).scatter_reduce(0, inverse, positions, reduce="amin")
        inv_p = inverse[n_own:]
        source = first[inv_p]
        is_ignored_p = (combined_int[shot, n_own:] == deepwave.IGNORE_LOCATION).all(
            dim=-1
        )
        first_in_p = torch.full(
            (n_u,), n_total, dtype=torch.long, device=device
        ).scatter_reduce(0, inv_p, p_positions, reduce="amin")
        seen = (source < n_own) & (~is_ignored_p) & (p_positions == first_in_p[inv_p])
        columns[shot] = torch.where(seen, source, columns[shot])
        combined[shot, n_own:][seen] = deepwave.IGNORE_LOCATION
    return combined, columns


def _expand_pressure_receivers(
    locations_p: LocationsLike | None,
    locations_v: LocationsLike | None,
    locations_h: LocationsLike | None,
) -> tuple[
    LocationsLike | None,
    LocationsLike | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    pressure_points = (
        locations_p
        if locations_p is None or isinstance(locations_p, torch.Tensor)
        else getattr(locations_p, "locations", None)
    )
    if locations_p is not None and not isinstance(pressure_points, torch.Tensor):
        raise DeepwaveValueError(
            "acoustic_vti: receiver_locations_p must be a torch.Tensor or "
            f"deepwave.Hicks, got {type(locations_p).__name__}."
        )
    if pressure_points is None:
        return locations_v, locations_h, None, None
    if pressure_points.ndim != 3:
        raise DeepwaveValueError(
            "acoustic_vti: receiver_locations_p must be a 3-D tensor of shape "
            f"[shot, receiver, ndim], got shape {tuple(pressure_points.shape)}."
        )
    if pressure_points.shape[1] == 0:
        return locations_v, locations_h, None, None
    out: list[LocationsLike | None] = []
    columns: list[torch.Tensor | None] = []
    for channel, locations in (("sigma_v", locations_v), ("sigma_h", locations_h)):
        if locations is None:
            out.append(locations_p)
            columns.append(
                torch.arange(
                    pressure_points.shape[1], device=pressure_points.device
                ).expand(1, -1)
            )
            continue
        if not isinstance(locations_p, torch.Tensor) or not isinstance(
            locations, torch.Tensor
        ):
            raise DeepwaveValueError(
                "acoustic_vti: Hicks pressure receivers cannot be combined with own "
                f"{channel} receivers."
            )
        if locations.shape[0] != locations_p.shape[0]:
            raise DeepwaveValueError(
                f"acoustic_vti: receiver_locations_p and {channel} shot counts must "
                "match."
            )
        merged, merged_cols = _pressure_receiver_columns(locations, locations_p)
        out.append(merged)
        columns.append(merged_cols)
    return out[0], out[1], columns[0], columns[1]


def _prepare_buoyancy(buoyancy: torch.Tensor) -> list[torch.Tensor]:
    ndim = buoyancy.ndim - 1
    return _prepare_elastic_parameters(buoyancy, buoyancy)[-ndim:]


def _velocity_extremes_acoustic_vti(
    c11: torch.Tensor, c13: torch.Tensor, c33: torch.Tensor, buoyancy: torch.Tensor
) -> tuple[float, float]:
    del c13
    # Evaluate stiffness * buoyancy in float64 so representable float32 scales
    # (e.g. 1e-25 or 1e20) never underflow to 0 or overflow to inf before sqrt.
    c11d = c11.detach().to(torch.float64)
    c33d = c33.detach().to(torch.float64)
    bd = buoyancy.detach().to(torch.float64)
    max_t = (torch.maximum(c11d, c33d) * bd).clamp(min=0).amax().sqrt()
    vp_a = (c33d * bd).clamp(min=0).sqrt()
    vp_h = (c11d * bd).clamp(min=0).sqrt()
    inf_v = vp_a.new_full((), float("inf"))
    min_t = torch.minimum(
        torch.where(vp_a > 0, vp_a, inf_v).amin(),
        torch.where(vp_h > 0, vp_h, inf_v).amin(),
    )
    max_v, min_v = _engine.read_scalar_pair(max_t, min_t)
    return float(max_v), (float(min_v) if min_v < float("inf") else 0.0)


def _axis_boundary(boundary: list[int]) -> list[int]:
    return [boundary[0], boundary[1], *([_engine.BC_PML] * (len(boundary) - 2))]


def _transverse_boundary(boundary: list[int]) -> list[int]:
    return [_engine.BC_PML, _engine.BC_PML, *boundary[2:]]


def update_velocities_acoustic_vti(
    models: list[torch.Tensor],
    normal_stresses: list[torch.Tensor],
    velocities: list[torch.Tensor],
    s_mem_vars: list[torch.Tensor],
    pml_profiles: list[torch.Tensor],
    grid_spacing: list[float],
    dt: float,
    accuracy: int,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Advance pseudo-acoustic VTI velocities and PML memory variables by one step."""
    ndim = len(grid_spacing)
    ah, bh, buoyancy = pml_profiles[2::4], pml_profiles[3::4], models[-ndim:]
    new_v, new_mem = [], []
    for d in range(ndim):
        stress = normal_stresses[0] if d == 0 else normal_stresses[1]
        grad = _stencils.stag_diff1h(stress, d, accuracy, 1 / grid_spacing[d], ndim)
        mem = ah[d] * s_mem_vars[d] + bh[d] * grad
        new_mem.append(mem)
        new_v.append(velocities[d] + buoyancy[d] * dt * (grad + mem))
    return new_v, new_mem


def update_stresses_acoustic_vti(
    models: list[torch.Tensor],
    velocities: list[torch.Tensor],
    normal_stresses: list[torch.Tensor],
    v_mem_vars: list[torch.Tensor],
    pml_profiles: list[torch.Tensor],
    grid_spacing: list[float],
    dt: float,
    accuracy: int,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Advance pseudo-acoustic VTI stresses and PML memory variables by one step."""
    ndim = len(grid_spacing)
    a, b = pml_profiles[::4], pml_profiles[1::4]
    dvxdx = [
        _stencils.stag_diff1(velocities[d], d, accuracy, 1 / grid_spacing[d], ndim)
        for d in range(ndim)
    ]
    new_mem = []
    for d in range(ndim):
        mem = a[d] * v_mem_vars[d] + b[d] * dvxdx[d]
        dvxdx[d] = dvxdx[d] + mem
        new_mem.append(mem)
    c11, c13, c33 = models[0], models[1], models[2]
    d_axis = dvxdx[0]
    div_h = dvxdx[1] if ndim == 2 else dvxdx[1] + dvxdx[2]
    return [
        normal_stresses[0] + dt * (c33 * d_axis + c13 * div_h),
        normal_stresses[1] + dt * (c13 * d_axis + c11 * div_h),
    ], new_mem


_update_v_cache = _engine.StepCache(update_velocities_acoustic_vti)
_update_s_cache = _engine.StepCache(update_stresses_acoustic_vti)


def _acoustic_vti_eager(
    cfg: _engine.PropagatorConfig,
    pml_profiles: list[torch.Tensor],
    models: list[torch.Tensor],
    source_amplitudes: list[torch.Tensor],
    sources_i: list[torch.Tensor],
    receivers_i: list[torch.Tensor],
    wavefields: list[torch.Tensor],
    *,
    extra_models: Sequence[torch.Tensor] = (),
    backend: str = "eager",
) -> tuple[torch.Tensor, ...]:
    del extra_models
    ctx, wfs = _engine.prepare_eager_context(
        SPEC,
        cfg,
        backend,
        models,
        source_amplitudes,
        sources_i,
        receivers_i,
        wavefields,
    )
    ndim, n_src = ctx.ndim, ctx.ndim + 2
    v, ns = list(wfs[:ndim]), [wfs[ndim], wfs[ndim + 1]]
    v_mem, s_mem = (
        list(wfs[ndim + 2 : 2 * ndim + 2]),
        list(wfs[2 * ndim + 2 : 3 * ndim + 2]),
    )
    wf_names, cb_models = (
        acoustic_vti_wavefield_names(ndim),
        dict(zip(acoustic_vti_model_names(ndim), models, strict=True)),
    )
    update_v, update_s = (
        _update_v_cache.resolve(backend),
        _update_s_cache.resolve(backend),
    )
    grid_spacing, boundary, step_ratio = (
        list(cfg.grid_spacing),
        list(cfg.boundary),
        cfg.step_ratio,
    )
    axis_bc, trans_bc = _axis_boundary(boundary), _transverse_boundary(boundary)

    for step in range(cfg.nt // step_ratio):
        _engine.maybe_invoke_eager_callback(
            ctx,
            step,
            wf_names,
            [*v, *ns, *v_mem, *s_mem],
            cb_models,
            step_ratio=step_ratio,
        )
        for inner in range(step_ratio):
            t = step * step_ratio + inner
            if ctx.has_boundary:
                ns[0] = _boundaries.fill_acoustic_pressure_boundary(
                    ns[0], axis_bc, ctx.fd_pad
                )
                ns[1] = _boundaries.fill_acoustic_pressure_boundary(
                    ns[1], trans_bc, ctx.fd_pad
                )
            for d in range(ndim):
                _engine.record_receiver(ctx, d, t, v[d])
            _engine.record_receiver(ctx, n_src - 2, t, ns[1])
            _engine.record_receiver(ctx, n_src - 1, t, ns[0])
            v, s_mem = update_v(
                models, ns, v, s_mem, pml_profiles, grid_spacing, cfg.dt, cfg.accuracy
            )
            v = [_engine.inject_source(ctx, d, t, v[d]) for d in range(ndim)]
            if ctx.has_boundary:
                v = _boundaries.fill_acoustic_velocity_boundary(v, boundary, ctx.fd_pad)
            ns, v_mem = update_s(
                models, v, ns, v_mem, pml_profiles, grid_spacing, cfg.dt, cfg.accuracy
            )
            ns[1] = _engine.inject_source(ctx, n_src - 2, t, ns[1])
            ns[0] = _engine.inject_source(ctx, n_src - 1, t, ns[0])

    if ctx.has_boundary and cfg.nt > 0:
        ns[0] = _boundaries.fill_acoustic_pressure_boundary(ns[0], axis_bc, ctx.fd_pad)
        ns[1] = _boundaries.fill_acoustic_pressure_boundary(ns[1], trans_bc, ctx.fd_pad)
        v = _boundaries.fill_acoustic_velocity_boundary(list(v), boundary, ctx.fd_pad)
    return _engine.finalize_eager_outputs(ctx, [*v, *ns, *v_mem, *s_mem])


def _assemble_public_receivers(
    outputs: list[torch.Tensor],
    ndim: int,
    n_src: int,
    p_cols_v: torch.Tensor | None,
    p_cols_h: torch.Tensor | None,
    n_own_v: int,
    n_own_h: int,
) -> list[torch.Tensor]:
    outputs[-2], outputs[-1] = outputs[-1], outputs[-2]
    rec_start = len(outputs) - n_src
    if p_cols_v is not None and p_cols_h is not None:
        sp = []
        for idx_pos, cols, n_own in ((-2, p_cols_v, n_own_v), (-1, p_cols_h, n_own_h)):
            rec = outputs[idx_pos]
            at = cols.to(rec.device).expand(rec.shape[0], -1)
            sp.append(rec.gather(1, at[..., None].expand(-1, -1, rec.shape[-1])))
            outputs[idx_pos] = rec[:, :n_own] if n_own > 0 else rec.new_empty(0)
        pressure = -(sp[0] + (ndim - 1) * sp[1]) / ndim
    else:
        pressure = outputs[-1].new_empty(0)
    outputs.insert(rec_start, pressure)
    return outputs


def _run_acoustic_vti(
    front: _engine.FrontEndInputs,
    model_dict: dict[str, Any],
    grid_spacing: Any,
    dt: float,
    opts: dict[str, Any],
) -> PropagatorOutput:
    c11, c13, c33, buoyancy = (
        model_dict["c11"],
        model_dict["c13"],
        model_dict["c33"],
        model_dict["buoyancy"],
    )
    ndim, ch, rwf = front.ndim, front.channels, front.resolved_wavefields
    mpml_fraction = _engine.validate_mpml_fraction(
        "acoustic_vti", opts["mpml_fraction"], ndim
    )
    if front.check_inputs:
        synth_locs = [
            (name, ch[name])
            for name in ("source_locations_pressure_rate", "receiver_locations_p")
            if isinstance(ch[name], torch.Tensor)
        ]
        if synth_locs:
            _engine.check_locations_are_within_model(
                list(c11.shape[-ndim:]),
                [val for _, val in synth_locs],
                [name for name, _ in synth_locs],
                "acoustic_vti",
            )

    sa_v, sl_v, sa_h, sl_h = _expand_pressure_rate_sources(
        ch["source_amplitudes_pressure_rate"],
        ch["source_locations_pressure_rate"],
        ch["source_amplitudes_sigma_v"],
        ch["source_locations_sigma_v"],
        ch["source_amplitudes_sigma_h"],
        ch["source_locations_sigma_h"],
    )
    n_own_v, n_own_h = (
        _own_receiver_count(ch["receiver_locations_sigma_v"]),
        _own_receiver_count(ch["receiver_locations_sigma_h"]),
    )
    rl_v, rl_h, p_cols_v, p_cols_h = _expand_pressure_receivers(
        ch["receiver_locations_p"],
        ch["receiver_locations_sigma_v"],
        ch["receiver_locations_sigma_h"],
    )
    dims = ("z", "y", "x")[-ndim:]
    src_amps_in = [*(ch[f"source_amplitudes_{d}"] for d in dims), sa_h, sa_v]
    src_locs_in = [*(ch[f"source_locations_{d}"] for d in dims), sl_h, sl_v]
    rec_locs_in = [*(ch[f"receiver_locations_{d}"] for d in dims), rl_h, rl_v]
    initial_wavefields = [rwf[n] for n in acoustic_vti_wavefield_names(ndim)]
    offsets: list[list[float] | None] = [
        *_engine.velocity_component_offsets(ndim),
        None,
        None,
    ]

    raw_models = [c11, c13, c33, buoyancy]
    if (
        (_engine.torch_is_compiling() or not front.check_inputs)
        and front.max_vel is not None
    ) or not all(_engine.values_readable(m) for m in raw_models):
        if front.max_vel is None:
            raise _engine.max_vel_unreadable_error("acoustic_vti")
        max_model_vel, min_vel = float(front.max_vel), 0.0
    else:
        max_model_vel, min_vel = _velocity_extremes_acoustic_vti(
            c11, c13, c33, buoyancy
        )

    fd_pad = [opts["accuracy"] // 2, opts["accuracy"] // 2 - 1] * ndim
    setup = _engine.setup_from_opts(
        SPEC,
        front,
        grid_spacing,
        dt,
        opts,
        models=raw_models,
        model_pad_modes=["replicate"] * 4,
        model_names=["c11", "c13", "c33", "buoyancy"],
        initial_wavefields=initial_wavefields,
        source_amplitudes_in=src_amps_in,
        source_locations_in=src_locs_in,
        receiver_locations_in=rec_locs_in,
        source_offsets=offsets,
        receiver_offsets=offsets,
        min_nonzero_model_vel=min_vel,
        max_model_vel=max_model_vel,
        fd_pad=fd_pad,
        staggered_velocity_offset=0,
        warn_zero_width_face=False,
    )
    c11_p, c13_p, c33_p, buoyancy_p = setup.models
    _engine.warn_zero_width_buoyancy_faces(
        front.check_inputs,
        opts["boundary"],
        setup.pml_width,
        buoyancy_p,
        ndim,
        "acoustic_vti",
    )
    models = [c11_p, c13_p, c33_p, *_prepare_buoyancy(buoyancy_p)]
    model_shape, n_src = models[0].shape[-ndim:], ndim + 2
    scaled_sources = list(setup.source_amplitudes)
    for d in range(ndim):
        if scaled_sources[d].numel() > 0:
            scaled_sources[d] = (
                scaled_sources[d]
                * _engine.gather_model_at_sources(
                    models[3 + d], setup.sources_i[d], model_shape, setup.n_shots
                )
                * setup.dt
            )
    for i in (n_src - 2, n_src - 1):
        if scaled_sources[i].numel() > 0:
            scaled_sources[i] = scaled_sources[i] * setup.dt
    pml_profiles = _pml.build_pml_profiles(
        True, setup, fd_pad, model_shape, mpml_fraction=mpml_fraction
    )
    return _engine.finalize_from_opts(
        SPEC,
        front,
        setup,
        dt,
        opts,
        models=models,
        source_amplitudes=scaled_sources,
        pml_profiles=pml_profiles,
        eager_fn=_acoustic_vti_eager,
        mpml_fraction=mpml_fraction,
        postprocess_outputs=lambda outs: _assemble_public_receivers(
            outs, ndim, n_src, p_cols_v, p_cols_h, n_own_v, n_own_h
        ),
    )


@_engine.propagator(
    SPEC,
    required_models=("c11", "c13", "c33", "buoyancy"),
    model_docs={
        "c11": "Horizontal P-wave stiffness ``c11``.",
        "c13": (
            "Anelliptic coupling stiffness ``c13`` (requires ``c11 * c33 >= c13**2``)."
        ),
        "c33": "Vertical (symmetry-axis) P-wave stiffness ``c33``.",
        "buoyancy": "Inverse density ``1 / rho`` (``0`` denotes vacuum).",
    },
    run_physics=_run_acoustic_vti,
)
def acoustic_vti(
    c11: torch.Tensor,
    c13: torch.Tensor,
    c33: torch.Tensor,
    buoyancy: torch.Tensor,
    grid_spacing: float | Sequence[float],
    dt: float,
    **options: Unpack[AcousticVtiOptions],
) -> PropagatorOutput:
    """Propagate the 2-D/3-D pseudo-acoustic VTI (Duveneck 2008) wave equation."""
    raise DeepwaveNotImplementedError  # pragma: no cover


class AcousticVti(_engine.PropagatorModule):
    """``nn.Module`` wrapper for :func:`acoustic_vti` wave propagation."""

    _spec = SPEC
    _functional = staticmethod(acoustic_vti)

    if TYPE_CHECKING:

        def __init__(
            self,
            c11: torch.Tensor,
            c13: torch.Tensor,
            c33: torch.Tensor,
            buoyancy: torch.Tensor,
            grid_spacing: float | Sequence[float],
            *,
            requires_grad: bool | Sequence[str] | None = None,
            c11_requires_grad: bool | None = None,
            c13_requires_grad: bool | None = None,
            c33_requires_grad: bool | None = None,
            buoyancy_requires_grad: bool | None = None,
            storage: StorageLike = ...,
            storage_mode: StorageMode | None = None,
            storage_path: StoragePath | None = None,
            storage_compression: bool | None = None,
        ) -> None:
            """Initialise the propagator module."""
            ...

        def forward(
            self, dt: float, **options: Unpack[AcousticVtiOptions]
        ) -> PropagatorOutput:
            """Run forward propagation."""
            ...

        def __call__(
            self, dt: float, **options: Unpack[AcousticVtiOptions]
        ) -> PropagatorOutput:
            """Call :meth:`forward`."""
            ...
