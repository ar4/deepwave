"""Isotropic elastic velocity-stress wave propagation (1-D, 2-D, 3-D)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import torch

from deepwave import _engine, _physics
from deepwave._engine.options import ElasticOptions, Unpack

if TYPE_CHECKING:
    from deepwave.types import StorageLike, StorageMode, StoragePath
from deepwave._exceptions import DeepwaveNotImplementedError, DeepwaveValueError
from deepwave._physics.elastic_ops import (
    elastic_wavefield_names,
    pack_elastic_wavefields,
    unpack_elastic_wavefields,
)
from deepwave._physics.elastic_ops import pm_modify_buoyancy as _pm_modify_buoyancy
from deepwave._physics.elastic_ops import pm_modify_shear as _pm_modify_shear
from deepwave._physics.elastic_ops import pm_normal_stiffness as _pm_normal_stiffness
from deepwave._physics.elastic_ops import pm_surface_masks as _pm_surface_masks
from deepwave._physics.elastic_ops import (
    prepare_elastic_parameters as prepare_parameters,
)
from deepwave._physics.elastic_ops import stress_divergence as _stress_divergence
from deepwave._physics.elastic_ops import (
    velocity_strain_rates as _velocity_strain_rates,
)
from deepwave._physics.elastic_ops import (
    zero_elastic_wavefields as zero_edges_and_interiors,
)
from deepwave.types import PropagatorOutput

USER_MODEL_NAMES = ("lamb", "mu", "buoyancy")


def elastic_public_wavefield_names(ndim: int) -> list[str]:
    """Return ordered internal wavefield names for ``ndim``."""
    return elastic_wavefield_names(ndim)


def elastic_pml_slab_axes(ndim: int) -> dict[str, int]:
    """Map C-PML memory-variable field names to their spatial damping axis."""
    dims = _engine.dim_names(ndim)
    return {
        n: dims.index(n[-3])
        for n in elastic_wavefield_names(ndim)
        if n.startswith("m_")
    }


def elastic_auxiliary_state_names(ndim: int) -> list[str]:
    """Return public auxiliary-state field names folded into ``AuxiliaryState``."""
    return [n for n in elastic_wavefield_names(ndim) if n.startswith("m_")]


def elastic_receiver_names(ndim: int) -> list[str]:
    """Return public receiver output field names for ``ndim``."""
    return ["receiver_amplitudes_p"] + [
        f"receiver_amplitudes_{d}" for d in _engine.dim_names(ndim)
    ]


def elastic_output_names(ndim: int) -> list[str]:
    """Return ordered public ``PropagatorOutput`` field names for ``ndim``."""
    return [
        *_engine.collapse_auxiliary_state_names(
            elastic_wavefield_names(ndim), elastic_auxiliary_state_names(ndim)
        ),
        *elastic_receiver_names(ndim),
    ]


def elastic_model_names(ndim: int) -> list[str]:
    """Return ordered internal model tensor names for ``ndim``."""
    if ndim >= 3:
        return [
            "lamb",
            "mu",
            "mu_zy",
            "mu_zx",
            "mu_yx",
            "buoyancy_z",
            "buoyancy_y",
            "buoyancy_x",
        ]
    if ndim == 2:
        return ["lamb", "mu", "mu_yx", "buoyancy_y", "buoyancy_x"]
    return ["lamb", "mu", "buoyancy_x"]


def internal_model_grad_flags(
    model_requires_grad: Sequence[bool], ndim: int
) -> list[bool]:
    """Expand user model gradient flags to internal model slots."""
    lamb_rg, mu_rg, buoy_rg = model_requires_grad
    return [lamb_rg, mu_rg] + [mu_rg] * {1: 0, 2: 1, 3: 3}[ndim] + [buoy_rg] * ndim


def storage_slot_flags(model_requires_grad: Sequence[bool], ndim: int) -> list[bool]:
    """Return backward storage slot flags for the requested model gradients."""
    lamb_rg, mu_rg, buoy_rg = model_requires_grad
    trace_only, s_rg = lamb_rg and not mu_rg, lamb_rg or mu_rg
    if ndim == 3:
        return (
            [buoy_rg, True, False, False, buoy_rg, False, False, buoy_rg, False]
            if trace_only
            else [buoy_rg, s_rg, mu_rg, mu_rg, buoy_rg, s_rg, mu_rg, buoy_rg, s_rg]
        )
    if ndim == 2:
        return (
            [buoy_rg, True, False, buoy_rg, False]
            if trace_only
            else [buoy_rg, s_rg, mu_rg, buoy_rg, s_rg]
        )
    return [buoy_rg, s_rg]


def user_model_grad_flags(models: Sequence[torch.Tensor], ndim: int) -> list[bool]:
    """Return per-user-model gradient requirement flags."""
    del ndim
    return [models[0].requires_grad, models[1].requires_grad, models[-1].requires_grad]


SPEC = _engine.PropagatorSpec(
    name="elastic",
    status="stable",
    source_channels=_engine.pressure_rate_velocity_channels,
    receiver_channels=_engine.pressure_velocity_channels,
    deprecated_source_channels={"p": "pressure_rate"},
    supported_options=frozenset({"mpml_fraction", "surface_method"}),
    staggered=True,
    model_names=elastic_model_names,
    wavefield_names=elastic_wavefield_names,
    n_source_types=lambda ndim: ndim + 1,
    n_receiver_types=lambda ndim: ndim + 1,
    output_names=elastic_output_names,
    auxiliary_state_names=elastic_auxiliary_state_names,
    public_wavefield_names=elastic_wavefield_names,
    pml_slab_axes=elastic_pml_slab_axes,
    core=_engine.CoreFamily.ELASTIC,
    born_spec_name="elastic_born",
    zero_wavefields=zero_edges_and_interiors,
    storage_slot_flags_fn=lambda m, d, _l: storage_slot_flags(
        user_model_grad_flags(m, d), d
    ),
)


# ---------------------------------------------------------------------------
# Pure-PyTorch isotropic elastic PDE (exact discrete gradient oracle)
# ---------------------------------------------------------------------------


def _shear_matrix(
    models: list[torch.Tensor], ndim: int, start: int = 2
) -> list[list[torch.Tensor]]:
    e = torch.empty(0)
    if ndim == 3:
        m0, m1, m2 = models[start], models[start + 1], models[start + 2]
        return [[e, m0, m1], [m0, e, m2], [m1, m2, e]]
    return [[e, models[start]], [models[start], e]]


def update_velocities(
    models: list[torch.Tensor],
    normal_stresses: list[torch.Tensor],
    shear_stresses: list[list[torch.Tensor]],
    velocities: list[torch.Tensor],
    s_mem_normal: list[torch.Tensor],
    s_mem_shear: list[list[torch.Tensor]],
    pml_profiles: list[torch.Tensor],
    grid_spacing: list[float],
    dt: float,
    accuracy: int,
    *,
    pm: bool = False,
) -> tuple[list[torch.Tensor], list[torch.Tensor], list[list[torch.Tensor]]]:
    """Advance velocity fields and half-grid PML memory variables by one step."""
    ndim = len(grid_spacing)
    sigma_sum, s_mem_normal, s_mem_shear = _stress_divergence(
        normal_stresses,
        shear_stresses,
        s_mem_normal,
        s_mem_shear,
        pml_profiles,
        grid_spacing,
        accuracy,
    )
    buoy = list(models[-ndim:])
    if pm:
        buoy = _pm_modify_buoyancy(buoy, _pm_surface_masks(models[1], ndim))
    return (
        [velocities[d] + buoy[d] * dt * sigma_sum[d] for d in range(ndim)],
        s_mem_normal,
        s_mem_shear,
    )


def update_stresses(
    models: list[torch.Tensor],
    velocities: list[torch.Tensor],
    normal_stresses: list[torch.Tensor],
    shear_stresses: list[list[torch.Tensor]],
    v_mem_normal: list[torch.Tensor],
    v_mem_shear: list[list[torch.Tensor]],
    pml_profiles: list[torch.Tensor],
    grid_spacing: list[float],
    dt: float,
    accuracy: int,
    *,
    pm: bool = False,
) -> tuple[
    list[torch.Tensor],
    list[list[torch.Tensor]],
    list[torch.Tensor],
    list[list[torch.Tensor]],
]:
    """Advance stress components and integer-grid PML memory variables by one step."""
    ndim = len(grid_spacing)
    dvxdx, dvxdy, v_mem_normal, v_mem_shear = _velocity_strain_rates(
        velocities, v_mem_normal, v_mem_shear, pml_profiles, grid_spacing, accuracy
    )
    masks = _pm_surface_masks(models[1], ndim) if pm else None
    if masks is not None:
        stiff = _pm_normal_stiffness(models[0], models[1], masks)
        normal_stresses = [
            normal_stresses[i]
            + dt
            * sum(
                (stiff[i][j] * dvxdx[j] for j in range(1, ndim)), stiff[i][0] * dvxdx[0]
            )
            for i in range(ndim)
        ]
    else:
        lamb, mu = models[0], models[1]
        v_sum = torch.sum(torch.stack(dvxdx), dim=0)
        normal_stresses = [
            normal_stresses[d] + dt * (lamb * v_sum + 2 * mu * dvxdx[d])
            for d in range(ndim)
        ]
    if ndim > 1:
        sh_m = _shear_matrix(models, ndim)
        if masks is not None and ndim == 3:
            sh_m = _pm_modify_shear(sh_m, masks)
        for d1 in range(ndim):
            for d2 in range(d1 + 1, ndim):
                upd = shear_stresses[d1][d2] + dt * sh_m[d1][d2] * (
                    dvxdy[d1][d2] + dvxdy[d2][d1]
                )
                shear_stresses[d1][d2] = shear_stresses[d2][d1] = upd
    return normal_stresses, shear_stresses, v_mem_normal, v_mem_shear


def update_velocities_pm(*args: Any, **kwargs: Any) -> Any:
    """Advance velocities under the parameter-modified free-surface formulation."""
    return update_velocities(*args, pm=True, **kwargs)


def update_stresses_pm(*args: Any, **kwargs: Any) -> Any:
    """Advance stresses under the parameter-modified free-surface formulation."""
    return update_stresses(*args, pm=True, **kwargs)


_update_v_cache = _engine.StepCache(update_velocities)
_update_s_cache = _engine.StepCache(update_stresses)


def _elastic_eager_core(
    spec: _engine.PropagatorSpec,
    cfg: _engine.PropagatorConfig,
    pml_profiles: list[torch.Tensor],
    models: list[torch.Tensor],
    source_amplitudes: list[torch.Tensor],
    sources_i: list[torch.Tensor],
    receivers_i: list[torch.Tensor],
    wavefields: list[torch.Tensor],
    *,
    update_velocities_fn: Callable[..., Any],
    update_stresses_fn: Callable[..., Any],
    model_names_fn: Callable[[int], list[str]],
    backend: str = "eager",
) -> tuple[torch.Tensor, ...]:
    """Shared pure-PyTorch eager driver for elastic and elastic VTI."""
    ctx, wfs = _engine.prepare_eager_context(
        spec,
        cfg,
        backend,
        models,
        source_amplitudes,
        sources_i,
        receivers_i,
        wavefields,
    )
    ndim = ctx.ndim
    v, ns, ss, vmn, vms, smn, sms = unpack_elastic_wavefields(wfs, ndim)
    wf_names, cb_models = (
        elastic_wavefield_names(ndim),
        dict(zip(model_names_fn(ndim), models, strict=True)),
    )
    gs, boundary, sr = list(cfg.grid_spacing), list(cfg.boundary), cfg.step_ratio

    for step in range(cfg.nt // sr):
        _engine.maybe_invoke_eager_callback(
            ctx,
            step,
            wf_names,
            pack_elastic_wavefields(v, ns, ss, vmn, vms, smn, sms, ndim),
            cb_models,
            step_ratio=sr,
        )
        for inner in range(sr):
            t = step * sr + inner
            if ctx.has_boundary:
                ns, ss = _physics.fill_elastic_stress_boundary(
                    ns, ss, boundary, ctx.fd_pad
                )
            for dim in range(ndim):
                _engine.record_receiver(ctx, dim, t, v[dim])
            _engine.record_receiver_sum(ctx, ndim, t, ns)
            v, smn, sms = update_velocities_fn(
                models, ns, ss, v, smn, sms, pml_profiles, gs, cfg.dt, cfg.accuracy
            )
            v = [_engine.inject_source(ctx, dim, t, v[dim]) for dim in range(ndim)]
            if ctx.has_boundary:
                v = _physics.fill_elastic_velocity_boundary(v, boundary, ctx.fd_pad)
            ns, ss, vmn, vms = update_stresses_fn(
                models, v, ns, ss, vmn, vms, pml_profiles, gs, cfg.dt, cfg.accuracy
            )
            ns = [_engine.inject_source(ctx, ndim, t, ns[dim]) for dim in range(ndim)]

    if ctx.has_boundary and cfg.nt > 0:
        ns, ss = _physics.fill_elastic_stress_boundary(ns, ss, boundary, ctx.fd_pad)
        v = _physics.fill_elastic_velocity_boundary(list(v), boundary, ctx.fd_pad)
    return _engine.finalize_eager_outputs(
        ctx, pack_elastic_wavefields(v, ns, ss, vmn, vms, smn, sms, ndim)
    )


def _elastic_eager(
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
    uv = (
        update_velocities_pm
        if cfg.surface_method == "pm"
        else _update_v_cache.resolve(backend)
    )
    us = (
        update_stresses_pm
        if cfg.surface_method == "pm"
        else _update_s_cache.resolve(backend)
    )
    return _elastic_eager_core(
        SPEC,
        cfg,
        pml_profiles,
        models,
        source_amplitudes,
        sources_i,
        receivers_i,
        wavefields,
        update_velocities_fn=uv,
        update_stresses_fn=us,
        model_names_fn=elastic_model_names,
        backend=backend,
    )


def _reorder_elastic_outputs(
    outputs: list[torch.Tensor], ndim: int
) -> list[torch.Tensor]:
    if outputs[-1] is not None:
        outputs[-1] = -outputs[-1] / ndim
    n_rec = ndim + 1
    return [*outputs[:-n_rec], outputs[-1], *outputs[-n_rec:-1]]


def _scale_elastic_sources(
    setup: Any,
    buoyancies: Sequence[torch.Tensor],
    model_shape: tuple[int, ...],
    ndim: int,
) -> list[torch.Tensor]:
    scaled = list(setup.source_amplitudes)
    for d in range(ndim):
        if scaled[d].numel() > 0:
            scaled[d] = (
                scaled[d]
                * _engine.gather_model_at_sources(
                    buoyancies[d], setup.sources_i[d], model_shape, setup.n_shots
                )
                * setup.dt
            )
    if scaled[-1].numel() > 0:
        scaled[-1] = -scaled[-1] * setup.dt
    return scaled


def _extract_elastic_channels(
    ch: dict[str, Any], ndim: int, *, born: bool = False
) -> tuple[list[Any], list[Any], list[Any], list[list[float] | None]]:
    dims = _engine.dim_names(ndim)
    src_amps = [
        *[ch[f"source_amplitudes_{d}"] for d in dims],
        ch["source_amplitudes_pressure_rate"],
    ]
    src_locs = [
        *[ch[f"source_locations_{d}"] for d in dims],
        ch["source_locations_pressure_rate"],
    ]
    if born:
        rec_locs = [
            *[ch[f"bg_receiver_locations_{d}"] for d in dims],
            ch["bg_receiver_locations_p"],
            *[ch[f"sc_receiver_locations_{d}"] for d in dims],
            ch["sc_receiver_locations_p"],
        ]
    else:
        rec_locs = [
            *[ch[f"receiver_locations_{d}"] for d in dims],
            ch["receiver_locations_p"],
        ]
    offsets: list[list[float] | None] = [
        *_engine.velocity_component_offsets(ndim),
        None,
    ]
    return src_amps, src_locs, rec_locs, offsets


def _elastic_velocity_extremes(
    lamb: torch.Tensor,
    mu: torch.Tensor,
    buoyancy: torch.Tensor,
    front: _engine.FrontEndInputs,
    propagator: str,
) -> tuple[float, float]:
    if (
        (_engine.torch_is_compiling() or not front.check_inputs)
        and front.max_vel is not None
    ) or not all(_engine.values_readable(p) for p in (lamb, mu, buoyancy)):
        if front.max_vel is None:
            raise _engine.max_vel_unreadable_error(propagator)
        return 0.0, float(front.max_vel)
    if front.ndim == 1:
        vp_sq = (
            (lamb.detach().to(torch.float64) + 2 * mu.detach().to(torch.float64))
            * buoyancy.detach().to(torch.float64)
        ).clamp_min(0)
        vp_a = vp_sq.sqrt()
        inf_v = vp_a.new_full((), float("inf"))
        max_model_vel, min_v = _engine.read_scalar_pair(
            vp_a.amax(),
            torch.where(vp_a > 0, vp_a, inf_v).amin(),
        )
        return (float(min_v) if min_v < float("inf") else 0.0), float(max_model_vel)
    vp, vs, _ = _engine.lambmubuoyancy_to_vpvsrho(
        lamb.detach(), mu.detach(), buoyancy.detach()
    )
    vp_a, vs_a = vp.abs(), vs.abs()
    inf_v = vp_a.new_full((), float("inf"))
    max_model_vel, min_v = _engine.read_scalar_pair(
        torch.maximum(vp_a.amax(), vs_a.amax()),
        torch.minimum(
            torch.where(vp_a > 0, vp_a, inf_v).amin(),
            torch.where(vs_a > 0, vs_a, inf_v).amin(),
        ),
    )
    return (float(min_v) if min_v < float("inf") else 0.0), float(max_model_vel)


def _run_elastic(
    front: _engine.FrontEndInputs,
    model_dict: dict[str, Any],
    grid_spacing: Any,
    dt: float,
    opts: dict[str, Any],
) -> PropagatorOutput:
    lamb, mu, buoyancy = model_dict["lamb"], model_dict["mu"], model_dict["buoyancy"]
    ndim = front.ndim
    mpml_fraction = _engine.validate_mpml_fraction(
        "elastic", opts["mpml_fraction"], ndim
    )
    surface_method = opts["surface_method"]
    if surface_method not in ("ivm", "pm"):
        raise DeepwaveValueError(
            f'elastic: surface_method must be "ivm" or "pm", got {surface_method!r}.'
        )
    if surface_method == "pm":
        if front.backend_mode == "compile":
            raise DeepwaveNotImplementedError(
                'elastic: surface_method="pm" is not implemented for '
                'backend="torch_compile".'
            )
        if ndim not in (2, 3) and front.backend_mode != "eager":
            raise DeepwaveNotImplementedError(
                f'elastic: surface_method="pm" in {ndim}D requires backend="eager".'
            )
        if (
            front.check_inputs
            and _engine.values_readable(mu)
            and _engine.values_readable(lamb)
            and not _engine.torch_is_compiling()
        ):
            if not bool((mu == 0).any()):
                raise DeepwaveValueError(
                    'elastic: surface_method="pm" requires vacuum cells (mu == 0).'
                )
            if bool(((mu == 0) & (lamb != 0)).any()):
                raise DeepwaveValueError(
                    'elastic: surface_method="pm" found fluid cells '
                    '(mu == 0, lamb != 0); use "ivm".'
                )

    rwf = front.resolved_wavefields
    src_amps_in, src_locs_in, rec_locs_in, offsets = _extract_elastic_channels(
        front.channels, ndim
    )
    min_vel, max_model_vel = _elastic_velocity_extremes(
        lamb, mu, buoyancy, front, "elastic"
    )

    fd_pad = [opts["accuracy"] // 2, opts["accuracy"] // 2 - 1] * ndim
    setup = _engine.setup_from_opts(
        SPEC,
        front,
        grid_spacing,
        dt,
        opts,
        models=[lamb, mu, buoyancy],
        model_pad_modes=["replicate"] * 3,
        model_names=list(USER_MODEL_NAMES),
        initial_wavefields=[rwf[n] for n in elastic_wavefield_names(ndim)],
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
    lamb_p, mu_p, buoy_p = setup.models
    _engine.warn_zero_width_buoyancy_faces(
        front.check_inputs, opts["boundary"], setup.pml_width, buoy_p, ndim, "elastic"
    )
    models = [lamb_p, mu_p, *prepare_parameters(mu_p, buoy_p)]
    model_shape = models[0].shape[-ndim:]
    masks_pm = _pm_surface_masks(models[1], ndim) if surface_method == "pm" else None
    source_buoyancies = (
        _pm_modify_buoyancy(list(models[-ndim:]), masks_pm)
        if masks_pm is not None
        else list(models[-ndim:])
    )
    scaled_sources = _scale_elastic_sources(setup, source_buoyancies, model_shape, ndim)
    pml_profiles = _physics.build_pml_profiles(
        True, setup, fd_pad, model_shape, mpml_fraction=mpml_fraction
    )
    extra_models: list[torch.Tensor] = []
    pm_c_batched: bool | None = None
    if masks_pm is not None and front.backend_mode is None:
        stiff = _pm_normal_stiffness(models[0], models[1], masks_pm)
        extra_models = [
            stiff[i][j].contiguous() for i in range(ndim) for j in range(ndim)
        ]
        pm_c_batched = _engine.model_batched([extra_models[0]], ndim)[0]
        models[-ndim:] = source_buoyancies
        if ndim == 3:
            sh_pm = _pm_modify_shear(_shear_matrix(models, 3), masks_pm)
            models[2], models[3], models[4] = sh_pm[0][1], sh_pm[0][2], sh_pm[1][2]

    return _engine.finalize_from_opts(
        SPEC,
        front,
        setup,
        dt,
        opts,
        models=models,
        source_amplitudes=scaled_sources,
        pml_profiles=pml_profiles,
        eager_fn=_elastic_eager,
        extra_models=extra_models,
        mpml_fraction=mpml_fraction,
        surface_method=surface_method,
        pm_c_batched=pm_c_batched,
        postprocess_outputs=lambda outs: _reorder_elastic_outputs(outs, ndim),
    )


@_engine.propagator(
    SPEC,
    required_models=("lamb", "mu", "buoyancy"),
    model_docs={
        "lamb": "First Lame parameter ``lambda`` (``0`` in vacuum).",
        "mu": "Second Lame (shear) parameter ``mu`` (``0`` in fluid or vacuum).",
        "buoyancy": "Inverse density ``1 / rho`` (``0`` denotes vacuum).",
    },
    run_physics=_run_elastic,
)
def elastic(
    lamb: torch.Tensor,
    mu: torch.Tensor,
    buoyancy: torch.Tensor,
    grid_spacing: float | Sequence[float],
    dt: float,
    **options: Unpack[ElasticOptions],
) -> PropagatorOutput:
    """Propagate the 1-D, 2-D, or 3-D isotropic elastic wave equation."""
    raise DeepwaveNotImplementedError  # pragma: no cover


class Elastic(_engine.PropagatorModule):
    """``nn.Module`` wrapper for :func:`elastic` wave propagation."""

    _spec = SPEC
    _functional = staticmethod(elastic)

    if TYPE_CHECKING:

        def __init__(
            self,
            lamb: torch.Tensor,
            mu: torch.Tensor,
            buoyancy: torch.Tensor,
            grid_spacing: float | Sequence[float],
            *,
            requires_grad: bool | Sequence[str] | None = None,
            lamb_requires_grad: bool | None = None,
            mu_requires_grad: bool | None = None,
            buoyancy_requires_grad: bool | None = None,
            storage: StorageLike = ...,
            storage_mode: StorageMode | None = None,
            storage_path: StoragePath | None = None,
            storage_compression: bool | None = None,
        ) -> None:
            """Initialise the propagator module."""
            ...

        def forward(
            self, dt: float, **options: Unpack[ElasticOptions]
        ) -> PropagatorOutput:
            """Run forward propagation."""
            ...

        def __call__(
            self, dt: float, **options: Unpack[ElasticOptions]
        ) -> PropagatorOutput:
            """Call :meth:`forward`."""
            ...
