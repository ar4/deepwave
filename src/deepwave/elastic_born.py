"""Isotropic elastic Born (linearised) wave propagation (1-D, 2-D, 3-D)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import torch

from deepwave import _engine, _physics
from deepwave._engine import scattered_state_name as _scattered_name
from deepwave._engine.options import (
    ElasticBornForwardOptions,
    ElasticBornOptions,
    Unpack,
)

if TYPE_CHECKING:
    from deepwave.types import StorageLike, StorageMode, StoragePath
from deepwave._exceptions import (
    DeepwaveNotImplementedError,
)
from deepwave._physics.elastic_ops import elastic_wavefield_names as _el_wf_names
from deepwave._physics.elastic_ops import (
    pack_elastic_wavefields,
    unpack_elastic_wavefields,
)
from deepwave._physics.elastic_ops import (
    prepare_elastic_parameters as _prepare_parameters,
)
from deepwave._physics.elastic_ops import stress_divergence as _stress_divergence
from deepwave._physics.elastic_ops import (
    velocity_strain_rates as _velocity_strain_rates,
)
from deepwave._physics.elastic_ops import zero_elastic_wavefields as _zero_el
from deepwave.elastic import (
    _elastic_velocity_extremes,
    _extract_elastic_channels,
    _shear_matrix,
)
from deepwave.elastic import elastic_model_names as _el_model_names
from deepwave.elastic import elastic_pml_slab_axes as _el_pml_slab_axes
from deepwave.types import PropagatorOutput

USER_MODEL_NAMES = ("lamb", "mu", "buoyancy", "dlamb", "dmu", "dbuoyancy")


def elastic_born_model_names(ndim: int) -> list[str]:
    """Return ordered internal model tensor names for ``ndim``."""
    base = _el_model_names(ndim)
    return base + [f"d{n}" for n in base]


def internal_model_grad_flags(
    model_requires_grad: Sequence[bool], ndim: int
) -> list[bool]:
    """Expand user model gradient flags to internal model slots."""
    lamb, mu, buoy, dlamb, dmu, dbuoy = model_requires_grad
    n_off = {1: 0, 2: 1, 3: 3}[ndim]
    return (
        [lamb, mu]
        + [mu] * n_off
        + [buoy] * ndim
        + [dlamb, dmu]
        + [mu or dmu] * n_off
        + [buoy or dbuoy] * ndim
    )


def storage_slot_flags(model_requires_grad: Sequence[bool], ndim: int) -> list[bool]:
    """Return backward storage slot flags for the requested model gradients."""
    lamb, mu, buoy, dlamb, dmu, dbuoy = model_requires_grad
    any_bg = lamb or mu or buoy
    per_half = {1: 2, 2: 5, 3: 9}[ndim]
    return [any_bg or dlamb or dmu or dbuoy] * per_half + [any_bg] * per_half


def user_model_grad_flags(models: Sequence[torch.Tensor], ndim: int) -> list[bool]:
    """Return per-user-model gradient requirement flags."""
    n_off = {1: 0, 2: 1, 3: 3}[ndim]
    n_bg = 2 + n_off + ndim
    return [
        models[i].requires_grad
        for i in (0, 1, 2 + n_off, n_bg, n_bg + 1, n_bg + 2 + n_off)
    ]


def elastic_born_wavefield_names(ndim: int) -> list[str]:
    """Return ordered internal wavefield names for ``ndim``."""
    base = _el_wf_names(ndim)
    return base + [_scattered_name(n) for n in base]


def elastic_born_auxiliary_state_names(ndim: int) -> list[str]:
    """Return public auxiliary-state field names folded into ``AuxiliaryState``."""
    return [n for n in elastic_born_wavefield_names(ndim) if n.startswith("m_")]


def elastic_born_receiver_names(ndim: int) -> list[str]:
    """Return public receiver output field names for ``ndim``."""
    recs = ["receiver_amplitudes_p"] + [
        f"receiver_amplitudes_{d}" for d in _engine.dim_names(ndim)
    ]
    return ["bg_" + r for r in recs] + ["sc_" + r for r in recs]


def elastic_born_output_names(ndim: int) -> list[str]:
    """Return ordered public ``PropagatorOutput`` field names for ``ndim``."""
    return [
        *_engine.collapse_auxiliary_state_names(
            elastic_born_wavefield_names(ndim), elastic_born_auxiliary_state_names(ndim)
        ),
        *elastic_born_receiver_names(ndim),
    ]


def _zero_born_wavefields(
    wavefields: list[torch.Tensor],
    ndim: int,
    fd_pad: int,
    fd_pad_list: list[int],
    pml_width: list[int],
    *,
    mpml: bool = False,
    sc_only: bool = False,
    **_kwargs: Any,
) -> None:
    if sc_only:
        _zero_el(wavefields, ndim, fd_pad, fd_pad_list, pml_width, mpml=mpml)
        return
    n_wf = len(wavefields) // 2
    bg, sc = wavefields[:n_wf], wavefields[n_wf:]
    _zero_el(bg, ndim, fd_pad, fd_pad_list, pml_width, mpml=mpml)
    _zero_el(sc, ndim, fd_pad, fd_pad_list, pml_width, mpml=mpml)
    wavefields[:n_wf], wavefields[n_wf:] = bg, sc


def _born_storage_slot_flags(
    models: list[torch.Tensor], ndim: int, _n_mechanisms: int = 1
) -> list[bool]:
    n_m = len(models) // 2
    need_bg = any(m.requires_grad for m in models[:n_m])
    per_half = {1: 2, 2: 5, 3: 9}[ndim]
    return [need_bg or any(m.requires_grad for m in models[n_m:])] * per_half + [
        need_bg
    ] * per_half


def elastic_born_pml_slab_axes(ndim: int) -> dict[str, int]:
    """Map C-PML memory-variable field names to their spatial damping axis."""
    base = _el_pml_slab_axes(ndim)
    return {**base, **{_scattered_name(k): v for k, v in base.items()}}


SPEC = _engine.PropagatorSpec(
    name="elastic_born",
    status="experimental",
    source_channels=_engine.pressure_rate_velocity_channels,
    receiver_channels=_engine.pressure_velocity_channels,
    bg_receiver_channels=_engine.pressure_velocity_channels,
    supported_options=frozenset({"mpml_fraction"}),
    staggered=True,
    model_names=elastic_born_model_names,
    wavefield_names=elastic_born_wavefield_names,
    n_source_types=lambda ndim: 2 * (ndim + 1),
    n_receiver_types=lambda ndim: 2 * (ndim + 1),
    output_names=elastic_born_output_names,
    auxiliary_state_names=elastic_born_auxiliary_state_names,
    public_wavefield_names=elastic_born_wavefield_names,
    pml_slab_axes=elastic_born_pml_slab_axes,
    core=_engine.CoreFamily.ELASTIC,
    is_born=True,
    zero_wavefields=_zero_born_wavefields,
    storage_slot_flags_fn=_born_storage_slot_flags,
)


def prepare_scatter_parameters(
    mu: torch.Tensor, buoyancy: torch.Tensor, dmu: torch.Tensor, dbuoyancy: torch.Tensor
) -> list[torch.Tensor]:
    """Compute internal scattered constitutive perturbations for Born modelling."""
    mu, buoyancy, dmu, dbuoyancy = _engine.match_model_batch(
        [mu, buoyancy, dmu, dbuoyancy]
    )
    return _engine.model_preparation_jvp(
        _prepare_parameters, (mu, buoyancy), (dmu, dbuoyancy)
    )


def update_velocities_born(
    bg_models: list[torch.Tensor],
    sc_models: list[torch.Tensor],
    ns: list[torch.Tensor],
    ss: list[list[torch.Tensor]],
    ns_sc: list[torch.Tensor],
    ss_sc: list[list[torch.Tensor]],
    v: list[torch.Tensor],
    v_sc: list[torch.Tensor],
    smn: list[torch.Tensor],
    sms: list[list[torch.Tensor]],
    smn_sc: list[torch.Tensor],
    sms_sc: list[list[torch.Tensor]],
    pml_profiles: list[torch.Tensor],
    grid_spacing: list[float],
    dt: float,
    accuracy: int,
) -> tuple[
    list[torch.Tensor],
    list[torch.Tensor],
    list[torch.Tensor],
    list[list[torch.Tensor]],
    list[torch.Tensor],
    list[list[torch.Tensor]],
]:
    """Advance coupled background and scattered velocities by one step."""
    ndim = len(grid_spacing)
    s_bg, smn, sms = _stress_divergence(
        ns, ss, smn, sms, pml_profiles, grid_spacing, accuracy
    )
    s_sc, smn_sc, sms_sc = _stress_divergence(
        ns_sc, ss_sc, smn_sc, sms_sc, pml_profiles, grid_spacing, accuracy
    )
    buoy, dbuoy = bg_models[-ndim:], sc_models[-ndim:]
    return (
        [v[d] + buoy[d] * dt * s_bg[d] for d in range(ndim)],
        [
            v_sc[d] + buoy[d] * dt * s_sc[d] + dbuoy[d] * dt * s_bg[d]
            for d in range(ndim)
        ],
        smn,
        sms,
        smn_sc,
        sms_sc,
    )


def update_stresses_born(
    bg_models: list[torch.Tensor],
    sc_models: list[torch.Tensor],
    v: list[torch.Tensor],
    v_sc: list[torch.Tensor],
    ns: list[torch.Tensor],
    ss: list[list[torch.Tensor]],
    ns_sc: list[torch.Tensor],
    ss_sc: list[list[torch.Tensor]],
    vmn: list[torch.Tensor],
    vms: list[list[torch.Tensor]],
    vmn_sc: list[torch.Tensor],
    vms_sc: list[list[torch.Tensor]],
    pml_profiles: list[torch.Tensor],
    grid_spacing: list[float],
    dt: float,
    accuracy: int,
) -> tuple[
    list[torch.Tensor],
    list[list[torch.Tensor]],
    list[torch.Tensor],
    list[list[torch.Tensor]],
    list[torch.Tensor],
    list[list[torch.Tensor]],
    list[torch.Tensor],
    list[list[torch.Tensor]],
]:
    """Advance coupled background and scattered stresses by one step."""
    ndim = len(grid_spacing)
    dv, dvy, vmn, vms = _velocity_strain_rates(
        v, vmn, vms, pml_profiles, grid_spacing, accuracy
    )
    dv_sc, dvy_sc, vmn_sc, vms_sc = _velocity_strain_rates(
        v_sc, vmn_sc, vms_sc, pml_profiles, grid_spacing, accuracy
    )
    v_sum, v_sum_sc = (
        torch.sum(torch.stack(dv), dim=0),
        torch.sum(torch.stack(dv_sc), dim=0),
    )
    lamb, mu, dlamb, dmu = bg_models[0], bg_models[1], sc_models[0], sc_models[1]
    ns = [ns[d] + dt * (lamb * v_sum + 2 * mu * dv[d]) for d in range(ndim)]
    ns_sc = [
        ns_sc[d]
        + dt * (lamb * v_sum_sc + 2 * mu * dv_sc[d])
        + dt * (dlamb * v_sum + 2 * dmu * dv[d])
        for d in range(ndim)
    ]
    if ndim > 1:
        sh, dsh = _shear_matrix(bg_models, ndim), _shear_matrix(sc_models, ndim)
        for d1 in range(ndim):
            for d2 in range(d1 + 1, ndim):
                s_bg, s_sc = dvy[d1][d2] + dvy[d2][d1], dvy_sc[d1][d2] + dvy_sc[d2][d1]
                ss[d1][d2] = ss[d2][d1] = ss[d1][d2] + dt * sh[d1][d2] * s_bg
                ss_sc[d1][d2] = ss_sc[d2][d1] = (
                    ss_sc[d1][d2] + dt * sh[d1][d2] * s_sc + dt * dsh[d1][d2] * s_bg
                )
    return ns, ss, ns_sc, ss_sc, vmn, vms, vmn_sc, vms_sc


_update_v_cache = _engine.StepCache(update_velocities_born)
_update_s_cache = _engine.StepCache(update_stresses_born)


def _elastic_born_eager(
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
    ndim, n_src, n_m, n_wf = ctx.ndim, ctx.ndim + 1, len(models) // 2, len(wfs) // 2
    bg_m, sc_m = models[:n_m], models[n_m:]
    v, ns, ss, vmn, vms, smn, sms = unpack_elastic_wavefields(wfs[:n_wf], ndim)
    v_sc, ns_sc, ss_sc, vmn_sc, vms_sc, smn_sc, sms_sc = unpack_elastic_wavefields(
        wfs[n_wf:], ndim
    )
    wf_names, cb_models = (
        elastic_born_wavefield_names(ndim),
        dict(zip(elastic_born_model_names(ndim), models, strict=True)),
    )
    uv, us = _update_v_cache.resolve(backend), _update_s_cache.resolve(backend)
    gs, boundary, sr = list(cfg.grid_spacing), list(cfg.boundary), cfg.step_ratio

    for step in range(cfg.nt // sr):
        _engine.maybe_invoke_eager_callback(
            ctx,
            step,
            wf_names,
            [
                *pack_elastic_wavefields(v, ns, ss, vmn, vms, smn, sms, ndim),
                *pack_elastic_wavefields(
                    v_sc, ns_sc, ss_sc, vmn_sc, vms_sc, smn_sc, sms_sc, ndim
                ),
            ],
            cb_models,
            step_ratio=sr,
        )
        for inner in range(sr):
            t = step * sr + inner
            if ctx.has_boundary:
                ns, ss = _physics.fill_elastic_stress_boundary(
                    ns, ss, boundary, ctx.fd_pad
                )
                ns_sc, ss_sc = _physics.fill_elastic_stress_boundary(
                    ns_sc, ss_sc, boundary, ctx.fd_pad
                )
            for dim in range(ndim):
                _engine.record_receiver(ctx, dim, t, v[dim])
                _engine.record_receiver(ctx, n_src + dim, t, v_sc[dim])
            _engine.record_receiver_sum(ctx, ndim, t, ns)
            _engine.record_receiver_sum(ctx, n_src + ndim, t, ns_sc)
            v, v_sc, smn, sms, smn_sc, sms_sc = uv(
                bg_m,
                sc_m,
                ns,
                ss,
                ns_sc,
                ss_sc,
                v,
                v_sc,
                smn,
                sms,
                smn_sc,
                sms_sc,
                pml_profiles,
                gs,
                cfg.dt,
                cfg.accuracy,
            )
            v = [_engine.inject_source(ctx, dim, t, v[dim]) for dim in range(ndim)]
            v_sc = [
                _engine.inject_source(ctx, n_src + dim, t, v_sc[dim])
                for dim in range(ndim)
            ]
            if ctx.has_boundary:
                v = _physics.fill_elastic_velocity_boundary(v, boundary, ctx.fd_pad)
                v_sc = _physics.fill_elastic_velocity_boundary(
                    v_sc, boundary, ctx.fd_pad
                )
            ns, ss, ns_sc, ss_sc, vmn, vms, vmn_sc, vms_sc = us(
                bg_m,
                sc_m,
                v,
                v_sc,
                ns,
                ss,
                ns_sc,
                ss_sc,
                vmn,
                vms,
                vmn_sc,
                vms_sc,
                pml_profiles,
                gs,
                cfg.dt,
                cfg.accuracy,
            )
            ns = [_engine.inject_source(ctx, ndim, t, ns[dim]) for dim in range(ndim)]
            ns_sc = [
                _engine.inject_source(ctx, n_src + ndim, t, ns_sc[dim])
                for dim in range(ndim)
            ]

    if ctx.has_boundary and cfg.nt > 0:
        ns, ss = _physics.fill_elastic_stress_boundary(ns, ss, boundary, ctx.fd_pad)
        ns_sc, ss_sc = _physics.fill_elastic_stress_boundary(
            ns_sc, ss_sc, boundary, ctx.fd_pad
        )
        v = _physics.fill_elastic_velocity_boundary(list(v), boundary, ctx.fd_pad)
        v_sc = _physics.fill_elastic_velocity_boundary(list(v_sc), boundary, ctx.fd_pad)
    return _engine.finalize_eager_outputs(
        ctx,
        [
            *pack_elastic_wavefields(v, ns, ss, vmn, vms, smn, sms, ndim),
            *pack_elastic_wavefields(
                v_sc, ns_sc, ss_sc, vmn_sc, vms_sc, smn_sc, sms_sc, ndim
            ),
        ],
    )


def _reorder_elastic_born_outputs(
    outputs: list[torch.Tensor], ndim: int, n_wf: int
) -> list[torch.Tensor]:
    n_src = ndim + 1
    bg_rec, sc_rec = (
        outputs[2 * n_wf : 2 * n_wf + n_src],
        outputs[2 * n_wf + n_src : 2 * n_wf + 2 * n_src],
    )
    bg_p = -bg_rec[-1] / ndim if bg_rec[-1].numel() > 0 else bg_rec[-1]
    sc_p = -sc_rec[-1] / ndim if sc_rec[-1].numel() > 0 else sc_rec[-1]
    return [*outputs[: 2 * n_wf], bg_p, *bg_rec[:-1], sc_p, *sc_rec[:-1]]


def _run_elastic_born(
    front: _engine.FrontEndInputs,
    model_dict: dict[str, Any],
    grid_spacing: Any,
    dt: float,
    opts: dict[str, Any],
) -> PropagatorOutput:
    lamb, mu, buoyancy = model_dict["lamb"], model_dict["mu"], model_dict["buoyancy"]
    dlamb = (
        model_dict["dlamb"]
        if model_dict["dlamb"] is not None
        else torch.zeros_like(lamb)
    )
    dmu = model_dict["dmu"] if model_dict["dmu"] is not None else torch.zeros_like(mu)
    dbuoyancy = (
        model_dict["dbuoyancy"]
        if model_dict["dbuoyancy"] is not None
        else torch.zeros_like(buoyancy)
    )
    ndim = front.ndim
    mpml_fraction = _engine.validate_mpml_fraction(
        "elastic_born", opts["mpml_fraction"], ndim
    )

    rwf = front.resolved_wavefields
    src_amps_in, src_locs_in, rec_locs_in, comp_offsets = _extract_elastic_channels(
        front.channels, ndim, born=True
    )
    min_vel, max_model_vel = _elastic_velocity_extremes(
        lamb, mu, buoyancy, front, "elastic_born"
    )

    fd_pad = [opts["accuracy"] // 2, opts["accuracy"] // 2 - 1] * ndim
    setup = _engine.setup_from_opts(
        SPEC,
        front,
        grid_spacing,
        dt,
        opts,
        models=[lamb, mu, buoyancy, dlamb, dmu, dbuoyancy],
        model_pad_modes=["replicate"] * 6,
        model_names=list(USER_MODEL_NAMES),
        initial_wavefields=[rwf[n] for n in elastic_born_wavefield_names(ndim)],
        source_amplitudes_in=src_amps_in,
        source_locations_in=src_locs_in,
        receiver_locations_in=rec_locs_in,
        source_offsets=comp_offsets,
        receiver_offsets=comp_offsets + comp_offsets,
        min_nonzero_model_vel=min_vel,
        max_model_vel=max_model_vel,
        fd_pad=fd_pad,
        staggered_velocity_offset=0,
        duplicate_sources=True,
        warn_zero_width_face=False,
    )
    lamb_p, mu_p, buoy_p, dlamb_p, dmu_p, dbuoy_p = setup.models
    _engine.warn_zero_width_buoyancy_faces(
        front.check_inputs,
        opts["boundary"],
        setup.pml_width,
        buoy_p,
        ndim,
        "elastic_born",
    )
    bg_models = [lamb_p, mu_p, *_prepare_parameters(mu_p, buoy_p)]
    sc_models = [
        dlamb_p,
        dmu_p,
        *prepare_scatter_parameters(mu_p, buoy_p, dmu_p, dbuoy_p),
    ]
    models = bg_models + sc_models
    model_shape, n_src = bg_models[0].shape[-ndim:], ndim + 1
    scaled_sources = list(setup.source_amplitudes)
    empty = torch.empty(0, device=setup.device, dtype=setup.dtype)
    for i in range(ndim):
        base = scaled_sources[i]
        if base.numel() > 0:
            g_bg = _engine.gather_model_at_sources(
                bg_models[-ndim + i], setup.sources_i[i], model_shape, setup.n_shots
            )
            g_sc = _engine.gather_model_at_sources(
                sc_models[-ndim + i], setup.sources_i[i], model_shape, setup.n_shots
            )
            scaled_sources[i + n_src], scaled_sources[i] = (
                base * g_sc * setup.dt,
                base * g_bg * setup.dt,
            )
        else:
            scaled_sources[i + n_src] = base
    if scaled_sources[ndim].numel() > 0:
        scaled_sources[ndim + n_src], scaled_sources[ndim] = (
            empty,
            -scaled_sources[ndim] * setup.dt,
        )
    else:
        scaled_sources[ndim + n_src] = scaled_sources[ndim]

    pml_profiles = _physics.build_pml_profiles(
        True, setup, fd_pad, model_shape, mpml_fraction=mpml_fraction
    )
    _engine.check_born_storage_mode_none(
        SPEC,
        front.backend_mode,
        front.storage_policy.mode,
        models,
        scaled_sources,
        setup.wavefields,
    )
    n_wf = len(_el_wf_names(ndim))
    return _engine.finalize_from_opts(
        SPEC,
        front,
        setup,
        dt,
        opts,
        models=models,
        source_amplitudes=scaled_sources,
        pml_profiles=pml_profiles,
        eager_fn=_elastic_born_eager,
        mpml_fraction=mpml_fraction,
        postprocess_outputs=lambda outs: _reorder_elastic_born_outputs(
            outs, ndim, n_wf
        ),
    )


@_engine.propagator(
    SPEC,
    required_models=("lamb", "mu", "buoyancy"),
    optional_models=("dlamb", "dmu", "dbuoyancy"),
    model_docs={
        "lamb": "Background first Lame parameter.",
        "mu": "Background shear modulus.",
        "buoyancy": "Background inverse density ``1 / rho``.",
        "dlamb": "Perturbation of ``lamb`` (defaults to zeros).",
        "dmu": "Perturbation of ``mu`` (defaults to zeros).",
        "dbuoyancy": "Perturbation of ``buoyancy`` (defaults to zeros).",
    },
    run_physics=_run_elastic_born,
)
def elastic_born(
    lamb: torch.Tensor,
    mu: torch.Tensor,
    buoyancy: torch.Tensor,
    grid_spacing: float | Sequence[float],
    dt: float,
    **options: Unpack[ElasticBornOptions],
) -> PropagatorOutput:
    """Propagate the linearised (Born) isotropic elastic wave equation."""
    raise DeepwaveNotImplementedError  # pragma: no cover


class ElasticBorn(_engine.PropagatorModule):
    """``nn.Module`` wrapper for :func:`elastic_born` wave propagation."""

    _spec = SPEC
    _functional = staticmethod(elastic_born)

    if TYPE_CHECKING:

        def __init__(
            self,
            lamb: torch.Tensor,
            mu: torch.Tensor,
            buoyancy: torch.Tensor,
            grid_spacing: float | Sequence[float],
            *,
            dlamb: torch.Tensor | None = None,
            dmu: torch.Tensor | None = None,
            dbuoyancy: torch.Tensor | None = None,
            requires_grad: bool | Sequence[str] | None = None,
            lamb_requires_grad: bool | None = None,
            mu_requires_grad: bool | None = None,
            buoyancy_requires_grad: bool | None = None,
            dlamb_requires_grad: bool | None = None,
            dmu_requires_grad: bool | None = None,
            dbuoyancy_requires_grad: bool | None = None,
            storage: StorageLike = ...,
            storage_mode: StorageMode | None = None,
            storage_path: StoragePath | None = None,
            storage_compression: bool | None = None,
        ) -> None:
            """Initialise the propagator module."""
            ...

        def forward(
            self, dt: float, **options: Unpack[ElasticBornForwardOptions]
        ) -> PropagatorOutput:
            """Run forward propagation."""
            ...

        def __call__(
            self, dt: float, **options: Unpack[ElasticBornForwardOptions]
        ) -> PropagatorOutput:
            """Call :meth:`forward`."""
            ...
