"""Variable-density acoustic Born (linearised) wave propagation (1-D, 2-D, 3-D)."""

from __future__ import annotations

import importlib
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, cast

import torch

from deepwave import _engine
from deepwave._engine import scattered_state_name as _scattered_name
from deepwave._engine.options import (
    AcousticBornForwardOptions,
    AcousticBornOptions,
    Unpack,
)
from deepwave._exceptions import DeepwaveNotImplementedError, DeepwaveValueError
from deepwave._physics import boundaries as _boundaries
from deepwave._physics import pml as _pml
from deepwave._physics import stencils as _stencils
from deepwave.types import PropagatorOutput

if TYPE_CHECKING:
    from deepwave.types import StorageLike, StorageMode, StoragePath

_acoustic_module = importlib.import_module("deepwave.acoustic")


USER_MODEL_NAMES = ("v", "rho", "dv", "drho")


def acoustic_born_model_names(ndim: int) -> list[str]:
    """Return ordered internal model tensor names for ``ndim``."""
    dims = _engine.dim_names(ndim)
    return ["K"] + [f"B{d}" for d in dims] + ["dK"] + [f"dB{d}" for d in dims]


def internal_model_grad_flags(
    model_requires_grad: Sequence[bool], ndim: int
) -> list[bool]:
    """Expand user model gradient flags to internal model slots."""
    v, rho, dv, drho = model_requires_grad
    return [v or rho] + [rho] * ndim + [v or rho or dv or drho] + [rho or drho] * ndim


def storage_slot_flags(model_requires_grad: Sequence[bool], ndim: int) -> list[bool]:
    """Return backward storage slot flags for the requested model gradients."""
    v, rho, dv, drho = model_requires_grad
    bg = v or rho
    return [bg or dv or drho] * (ndim + 1) + [bg] * (ndim + 1)


def user_model_grad_flags(models: Sequence[torch.Tensor], ndim: int) -> list[bool]:
    """Return per-user-model gradient requirement flags."""
    return [
        models[0].requires_grad,
        models[1].requires_grad,
        models[ndim + 1].requires_grad,
        models[ndim + 2].requires_grad,
    ]


def acoustic_born_wavefield_names(ndim: int) -> list[str]:
    """Return ordered internal wavefield names for ``ndim``."""
    base = cast("list[str]", _acoustic_module.acoustic_wavefield_names(ndim))
    return base + [_scattered_name(name) for name in base]


def acoustic_born_public_wavefield_names(ndim: int) -> list[str]:
    """Return ordered internal wavefield names for ``ndim``."""
    return acoustic_born_wavefield_names(ndim)


def acoustic_born_auxiliary_state_names(ndim: int) -> list[str]:
    """Return public auxiliary-state field names folded into ``AuxiliaryState``."""
    dims = _engine.dim_names(ndim)
    bg = [f"phi_{d}_0" for d in dims] + [f"psi_{d}_0" for d in dims]
    return bg + [_scattered_name(name) for name in bg]


def acoustic_born_receiver_names(ndim: int) -> list[str]:
    """Return public receiver output field names for ``ndim``."""
    recs = ["receiver_amplitudes_p"] + [
        f"receiver_amplitudes_{d}" for d in _engine.dim_names(ndim)
    ]
    return ["bg_" + r for r in recs] + ["sc_" + r for r in recs]


def acoustic_born_output_names(ndim: int) -> list[str]:
    """Return ordered public ``PropagatorOutput`` field names for ``ndim``."""
    return [
        *_engine.collapse_auxiliary_state_names(
            acoustic_born_public_wavefield_names(ndim),
            acoustic_born_auxiliary_state_names(ndim),
        ),
        *acoustic_born_receiver_names(ndim),
    ]


def zero_pml_interiors_born(
    wavefields: list[torch.Tensor],
    ndim: int,
    fd_pad: int,
    fd_pad_list: list[int],
    pml_width: list[int],
    *,
    sc_only: bool = False,
    **_kwargs: Any,
) -> None:
    """Zero staggered edges and PML interiors for background and scattered fields."""
    if sc_only:
        _acoustic_module.zero_edges_and_interiors(
            wavefields, ndim, fd_pad, fd_pad_list, pml_width
        )
        return
    n = len(_acoustic_module.acoustic_wavefield_names(ndim))
    bg, sc = wavefields[:n], wavefields[n:]
    _acoustic_module.zero_edges_and_interiors(bg, ndim, fd_pad, fd_pad_list, pml_width)
    _acoustic_module.zero_edges_and_interiors(sc, ndim, fd_pad, fd_pad_list, pml_width)
    wavefields[:n], wavefields[n:] = bg, sc


def _born_storage_slot_flags(
    models: list[torch.Tensor], ndim: int, _n_mechanisms: int = 1
) -> list[bool]:
    k, *b_bg = models[: ndim + 1]
    dk, *db = models[ndim + 1 :]
    need_bg = k.requires_grad or any(m.requires_grad for m in b_bg)
    need_sc = dk.requires_grad or any(m.requires_grad for m in db)
    return [need_bg or need_sc] * (ndim + 1) + [need_bg] * (ndim + 1)


def acoustic_born_pml_slab_axes(ndim: int) -> dict[str, int]:
    """Map C-PML memory-variable field names to their spatial damping axis."""
    base = _acoustic_module.acoustic_pml_slab_axes(ndim)
    return {**base, **{_scattered_name(k): v for k, v in base.items()}}


SPEC = _engine.PropagatorSpec(
    name="acoustic_born",
    status="experimental",
    source_channels=_engine.volume_rate_velocity_channels,
    receiver_channels=_engine.pressure_velocity_channels,
    bg_receiver_channels=_engine.pressure_velocity_channels,
    staggered=True,
    model_names=acoustic_born_model_names,
    wavefield_names=acoustic_born_wavefield_names,
    n_source_types=lambda ndim: 2 * (ndim + 1),
    n_receiver_types=lambda ndim: 2 * (ndim + 1),
    output_names=acoustic_born_output_names,
    auxiliary_state_names=acoustic_born_auxiliary_state_names,
    public_wavefield_names=acoustic_born_public_wavefield_names,
    pml_slab_axes=acoustic_born_pml_slab_axes,
    core=_engine.CoreFamily.STAGGERED_SCALAR,
    is_born=True,
    zero_wavefields=zero_pml_interiors_born,
    storage_slot_flags_fn=_born_storage_slot_flags,
)


# ---------------------------------------------------------------------------
# Acoustic Born constitutive mapping & pure-PyTorch PDE
# ---------------------------------------------------------------------------


def prepare_scatter(
    v: torch.Tensor,
    rho: torch.Tensor,
    dv: torch.Tensor,
    drho: torch.Tensor,
    *,
    check_inputs: bool = False,
) -> list[torch.Tensor]:
    """Compute exact directional derivative ``[dK, dB_*]`` of ``prepare_models``."""
    v, rho, dv, drho = _engine.match_model_batch([v, rho, dv, drho])
    sc_models = _engine.model_preparation_jvp(
        lambda v_i, rho_i: _acoustic_module.prepare_models(
            v_i, rho_i, check_inputs=False
        ),
        (v, rho),
        (dv, drho),
    )
    if (
        check_inputs
        and not _engine.torch_is_compiling()
        and all(_engine.values_readable(t) for t in sc_models)
        and not all(bool(torch.isfinite(t).all()) for t in sc_models)
    ):
        raise DeepwaveValueError(
            f"acoustic_born: scattered constitutive models (dK, dB) overflowed "
            f"in {v.dtype}; rescale units or use float64."
        )
    return sc_models


def _update_velocities_born(
    bg_models: list[torch.Tensor],
    sc_models: list[torch.Tensor],
    p: torch.Tensor,
    psc: torch.Tensor,
    velocities: list[torch.Tensor],
    velocitiessc: list[torch.Tensor],
    psi: list[torch.Tensor],
    psisc: list[torch.Tensor],
    pml_profiles: list[torch.Tensor],
    grid_spacing: list[float],
    dt: float,
    accuracy: int,
) -> tuple[
    list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]
]:
    ndim = len(grid_spacing)
    ah, bh = pml_profiles[2::4], pml_profiles[3::4]
    buoyancy, dbuoyancy = bg_models[1:], sc_models[1:]
    new_v, new_vsc = list(velocities), list(velocitiessc)
    for d in range(ndim):
        gp = _stencils.stag_diff1h(p, d, accuracy, 1 / grid_spacing[d], ndim)
        psi[d] = ah[d] * psi[d] + bh[d] * gp
        term = gp + psi[d]
        new_v[d] = velocities[d] - dt * buoyancy[d] * term
        gpsc = _stencils.stag_diff1h(psc, d, accuracy, 1 / grid_spacing[d], ndim)
        psisc[d] = ah[d] * psisc[d] + bh[d] * gpsc
        new_vsc[d] = (
            velocitiessc[d]
            - dt * buoyancy[d] * (gpsc + psisc[d])
            - dt * dbuoyancy[d] * term
        )
    return new_v, new_vsc, psi, psisc


def _update_pressure_born(
    bg_models: list[torch.Tensor],
    sc_models: list[torch.Tensor],
    p: torch.Tensor,
    psc: torch.Tensor,
    velocities: list[torch.Tensor],
    velocitiessc: list[torch.Tensor],
    phi: list[torch.Tensor],
    phisc: list[torch.Tensor],
    pml_profiles: list[torch.Tensor],
    grid_spacing: list[float],
    dt: float,
    accuracy: int,
) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
    ndim = len(grid_spacing)
    a, b = pml_profiles[::4], pml_profiles[1::4]
    div_v, div_vsc = torch.zeros_like(p), torch.zeros_like(psc)
    for d in range(ndim):
        dv = _stencils.stag_diff1(velocities[d], d, accuracy, 1 / grid_spacing[d], ndim)
        phi[d] = a[d] * phi[d] + b[d] * dv
        div_v = div_v + dv + phi[d]
        dvsc = _stencils.stag_diff1(
            velocitiessc[d], d, accuracy, 1 / grid_spacing[d], ndim
        )
        phisc[d] = a[d] * phisc[d] + b[d] * dvsc
        div_vsc = div_vsc + dvsc + phisc[d]
    return (
        p - dt * bg_models[0] * div_v,
        psc - dt * bg_models[0] * div_vsc - dt * sc_models[0] * div_v,
        phi,
        phisc,
    )


_update_v_cache = _engine.StepCache(_update_velocities_born)
_update_p_cache = _engine.StepCache(_update_pressure_born)


def _acoustic_born_eager(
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
    ndim = ctx.ndim
    n_bg, n_bg_wf = ndim + 1, 1 + 3 * ndim
    bg_models, sc_models = models[:n_bg], models[n_bg:]
    p, v, phi, psi = (
        wfs[0],
        wfs[1 : 1 + ndim],
        wfs[1 + ndim : 1 + 2 * ndim],
        wfs[1 + 2 * ndim : n_bg_wf],
    )
    psc, vsc, phisc, psisc = (
        wfs[n_bg_wf],
        wfs[n_bg_wf + 1 : n_bg_wf + 1 + ndim],
        wfs[n_bg_wf + 1 + ndim : n_bg_wf + 1 + 2 * ndim],
        wfs[n_bg_wf + 1 + 2 * ndim :],
    )
    wf_names, cb_models = (
        acoustic_born_wavefield_names(ndim),
        dict(zip(acoustic_born_model_names(ndim), models, strict=True)),
    )
    update_v, update_p = (
        _update_v_cache.resolve(backend),
        _update_p_cache.resolve(backend),
    )
    grid_spacing, boundary, step_ratio = (
        list(cfg.grid_spacing),
        list(cfg.boundary),
        cfg.step_ratio,
    )

    for step in range(cfg.nt // step_ratio):
        _engine.maybe_invoke_eager_callback(
            ctx,
            step,
            wf_names,
            [p, *v, *phi, *psi, psc, *vsc, *phisc, *psisc],
            cb_models,
            step_ratio=step_ratio,
        )
        for inner in range(step_ratio):
            t = step * step_ratio + inner
            if ctx.has_boundary:
                p = _boundaries.fill_acoustic_pressure_boundary(p, boundary, ctx.fd_pad)
                psc = _boundaries.fill_acoustic_pressure_boundary(
                    psc, boundary, ctx.fd_pad
                )
            _engine.record_receiver(ctx, 0, t, p)
            _engine.record_receiver(ctx, n_bg, t, psc)
            for d in range(ndim):
                _engine.record_receiver(ctx, 1 + d, t, v[d])
                _engine.record_receiver(ctx, n_bg + 1 + d, t, vsc[d])
            v, vsc, psi, psisc = update_v(
                bg_models,
                sc_models,
                p,
                psc,
                v,
                vsc,
                psi,
                psisc,
                pml_profiles,
                grid_spacing,
                cfg.dt,
                cfg.accuracy,
            )
            v = [_engine.inject_source(ctx, 1 + d, t, v[d]) for d in range(ndim)]
            vsc = [
                _engine.inject_source(ctx, n_bg + 1 + d, t, vsc[d]) for d in range(ndim)
            ]
            if ctx.has_boundary:
                v = _boundaries.fill_acoustic_velocity_boundary(v, boundary, ctx.fd_pad)
                vsc = _boundaries.fill_acoustic_velocity_boundary(
                    vsc, boundary, ctx.fd_pad
                )
            p, psc, phi, phisc = update_p(
                bg_models,
                sc_models,
                p,
                psc,
                v,
                vsc,
                phi,
                phisc,
                pml_profiles,
                grid_spacing,
                cfg.dt,
                cfg.accuracy,
            )
            p = _engine.inject_source(ctx, 0, t, p)
            psc = _engine.inject_source(ctx, n_bg, t, psc)

    if ctx.has_boundary and cfg.nt > 0:
        p = _boundaries.fill_acoustic_pressure_boundary(p, boundary, ctx.fd_pad)
        psc = _boundaries.fill_acoustic_pressure_boundary(psc, boundary, ctx.fd_pad)
        v = _boundaries.fill_acoustic_velocity_boundary(list(v), boundary, ctx.fd_pad)
        vsc = _boundaries.fill_acoustic_velocity_boundary(
            list(vsc), boundary, ctx.fd_pad
        )
    return _engine.finalize_eager_outputs(
        ctx, [p, *v, *phi, *psi, psc, *vsc, *phisc, *psisc]
    )


def _run_acoustic_born(
    front: _engine.FrontEndInputs,
    model_dict: dict[str, Any],
    grid_spacing: Any,
    dt: float,
    opts: dict[str, Any],
) -> PropagatorOutput:
    v, rho = model_dict["v"], model_dict["rho"]
    dv = model_dict["dv"] if model_dict["dv"] is not None else torch.zeros_like(v)
    drho = (
        model_dict["drho"] if model_dict["drho"] is not None else torch.zeros_like(rho)
    )
    ndim, dims, ch, rwf = (
        front.ndim,
        _engine.dim_names(front.ndim),
        front.channels,
        front.resolved_wavefields,
    )
    initial_wavefields = [rwf[n] for n in acoustic_born_wavefield_names(ndim)]
    src_amps_in = [
        ch["source_amplitudes_volume_rate"],
        *[ch[f"source_amplitudes_{d}"] for d in dims],
    ]
    src_locs_in = [
        ch["source_locations_volume_rate"],
        *[ch[f"source_locations_{d}"] for d in dims],
    ]
    rec_locs_in = [
        ch["bg_receiver_locations_p"],
        *[ch[f"bg_receiver_locations_{d}"] for d in dims],
        ch["sc_receiver_locations_p"],
        *[ch[f"sc_receiver_locations_{d}"] for d in dims],
    ]
    comp_offsets: list[list[float] | None] = [
        None,
        *_engine.velocity_component_offsets(ndim),
    ]

    min_vel, max_model_vel = _engine.velocity_extremes(
        v, front.max_vel, "acoustic_born", check_inputs=front.check_inputs
    )
    fd_pad = [opts["accuracy"] // 2, opts["accuracy"] // 2 - 1] * ndim
    setup = _engine.setup_from_opts(
        SPEC,
        front,
        grid_spacing,
        dt,
        opts,
        models=[v, rho, dv, drho],
        model_pad_modes=["replicate"] * 4,
        model_names=["v", "rho", "dv", "drho"],
        initial_wavefields=initial_wavefields,
        source_amplitudes_in=src_amps_in,
        source_locations_in=src_locs_in,
        receiver_locations_in=rec_locs_in,
        source_offsets=comp_offsets,
        receiver_offsets=comp_offsets + comp_offsets,
        min_nonzero_model_vel=min_vel,
        max_model_vel=max_model_vel,
        fd_pad=fd_pad,
        staggered_velocity_offset=1,
        duplicate_sources=True,
    )
    v_p, rho_p, dv_p, drho_p = setup.models
    bg_models = _acoustic_module.prepare_models(
        v_p, rho_p, check_inputs=front.check_inputs
    )
    sc_models = prepare_scatter(
        v_p, rho_p, dv_p, drho_p, check_inputs=front.check_inputs
    )
    models = bg_models + sc_models
    model_shape, n_src = models[0].shape[-ndim:], ndim + 1
    scaled_sources = list(setup.source_amplitudes)
    for i in range(n_src):
        amp = scaled_sources[i]
        if amp.numel() > 0:
            g_bg = _engine.gather_model_at_sources(
                bg_models[i], setup.sources_i[i], model_shape, setup.n_shots
            )
            g_sc = _engine.gather_model_at_sources(
                sc_models[i], setup.sources_i[i], model_shape, setup.n_shots
            )
            scaled_sources[i + n_src] = amp * g_sc * setup.dt
            scaled_sources[i] = amp * g_bg * setup.dt
        else:
            scaled_sources[i + n_src] = amp
    pml_profiles = _pml.build_pml_profiles(True, setup, fd_pad, model_shape)
    _engine.check_born_storage_mode_none(
        SPEC,
        front.backend_mode,
        front.storage_policy.mode,
        models,
        scaled_sources,
        setup.wavefields,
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
        eager_fn=_acoustic_born_eager,
    )


@_engine.propagator(
    SPEC,
    required_models=("v", "rho"),
    optional_models=("dv", "drho"),
    model_docs={
        "v": "Background P-wave velocity model.",
        "rho": "Background density model.",
        "dv": "Velocity perturbation model (defaults to zeros).",
        "drho": "Density perturbation model (defaults to zeros).",
    },
    run_physics=_run_acoustic_born,
)
def acoustic_born(
    v: torch.Tensor,
    rho: torch.Tensor,
    grid_spacing: float | Sequence[float],
    dt: float,
    **options: Unpack[AcousticBornOptions],
) -> PropagatorOutput:
    """Propagate the linearised (Born) variable-density acoustic wave equation."""
    raise DeepwaveNotImplementedError  # pragma: no cover


class AcousticBorn(_engine.PropagatorModule):
    """``nn.Module`` wrapper for :func:`acoustic_born` wave propagation."""

    _spec = SPEC
    _functional = staticmethod(acoustic_born)

    if TYPE_CHECKING:

        def __init__(
            self,
            v: torch.Tensor,
            rho: torch.Tensor,
            grid_spacing: float | Sequence[float],
            *,
            dv: torch.Tensor | None = None,
            drho: torch.Tensor | None = None,
            requires_grad: bool | Sequence[str] | None = None,
            v_requires_grad: bool | None = None,
            rho_requires_grad: bool | None = None,
            dv_requires_grad: bool | None = None,
            drho_requires_grad: bool | None = None,
            storage: StorageLike = ...,
            storage_mode: StorageMode | None = None,
            storage_path: StoragePath | None = None,
            storage_compression: bool | None = None,
        ) -> None:
            """Initialise the propagator module."""
            ...

        def forward(
            self, dt: float, **options: Unpack[AcousticBornForwardOptions]
        ) -> PropagatorOutput:
            """Run forward propagation."""
            ...

        def __call__(
            self, dt: float, **options: Unpack[AcousticBornForwardOptions]
        ) -> PropagatorOutput:
            """Call :meth:`forward`."""
            ...
