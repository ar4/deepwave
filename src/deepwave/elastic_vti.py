"""Elastic VTI velocity-stress wave propagation (2-D, 3-D)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import torch

from deepwave import _engine, _physics
from deepwave._engine.options import (
    ElasticVtiForwardOptions,
    ElasticVtiOptions,
    Unpack,
)

if TYPE_CHECKING:
    from deepwave.types import StorageLike, StorageMode, StoragePath
from deepwave._exceptions import DeepwaveNotImplementedError, DeepwaveValueError
from deepwave._physics.elastic_ops import elastic_wavefield_names
from deepwave._physics.elastic_ops import prepare_elastic_parameters as _prepare_iso
from deepwave._physics.elastic_ops import (
    zero_elastic_wavefields as zero_edges_and_interiors,
)
from deepwave.elastic import (
    _elastic_eager_core,
    _extract_elastic_channels,
    _reorder_elastic_outputs,
    _scale_elastic_sources,
    _shear_matrix,
    elastic_auxiliary_state_names,
    elastic_pml_slab_axes,
    elastic_public_wavefield_names,
    elastic_receiver_names,
    update_velocities,
)
from deepwave.types import PropagatorOutput

USER_MODEL_NAMES = ("c11", "c13", "c33", "c55", "buoyancy")


def user_model_names(ndim: int) -> tuple[str, ...]:
    """Return public user model names for ``ndim``."""
    return (*USER_MODEL_NAMES, "c66") if ndim == 3 else USER_MODEL_NAMES


def elastic_vti_model_names(ndim: int) -> list[str]:
    """Return ordered internal model tensor names for ``ndim``."""
    if ndim == 3:
        return [
            "c11",
            "c12",
            "c13",
            "c33",
            "c55_zy",
            "c55_zx",
            "c66_yx",
            "buoyancy_z",
            "buoyancy_y",
            "buoyancy_x",
        ]
    if ndim == 2:
        return ["c11", "c13", "c33", "c55_yx", "buoyancy_y", "buoyancy_x"]
    raise DeepwaveValueError(
        "elastic_vti: only 2 or 3 spatial dimensions are supported."
    )


def internal_model_grad_flags(
    model_requires_grad: Sequence[bool], ndim: int
) -> list[bool]:
    """Expand user model gradient flags to internal model slots."""
    if ndim == 3:
        c11, c13, c33, c55, buoy, c66 = model_requires_grad
        return [c11, c11 or c66, c13, c33, c55, c55, c66, buoy, buoy, buoy]
    c11, c13, c33, c55, buoy = model_requires_grad
    return [c11, c13, c33, c55, buoy, buoy]


def storage_slot_flags(model_requires_grad: Sequence[bool], ndim: int) -> list[bool]:
    """Return backward storage slot flags for the requested model gradients."""
    if ndim == 3:
        c11, c13, c33, c55, buoy, c66 = model_requires_grad
        cn = c11 or c13 or c33 or c66
        return [buoy, cn, c55, c55, buoy, cn, c66, buoy, cn]
    c11, c13, c33, c55, buoy = model_requires_grad
    cn = c11 or c13 or c33
    return [buoy, cn, c55, buoy, cn]


def user_model_grad_flags(models: Sequence[torch.Tensor], ndim: int) -> list[bool]:
    """Return per-user-model gradient requirement flags."""
    if ndim == 3:
        return [models[i].requires_grad for i in (0, 2, 3, 4, 7, 6)]
    return [models[i].requires_grad for i in range(5)]


def elastic_vti_output_names(ndim: int) -> list[str]:
    """Return ordered public ``PropagatorOutput`` field names for ``ndim``."""
    return [
        *_engine.collapse_auxiliary_state_names(
            elastic_wavefield_names(ndim), elastic_auxiliary_state_names(ndim)
        ),
        *elastic_receiver_names(ndim),
    ]


def _vti_storage_slot_flags(
    models: list[torch.Tensor], ndim: int, _n_mechanisms: int = 1
) -> list[bool]:
    buoy = models[-1].requires_grad
    if ndim == 3:
        cn = any(m.requires_grad for m in models[:4])
        return [
            buoy,
            cn,
            models[4].requires_grad,
            models[4].requires_grad,
            buoy,
            cn,
            models[6].requires_grad,
            buoy,
            cn,
        ]
    cn = any(m.requires_grad for m in models[:3])
    return [buoy, cn, models[3].requires_grad, buoy, cn]


SPEC = _engine.PropagatorSpec(
    name="elastic_vti",
    status="experimental",
    ndims=(2, 3),
    source_channels=_engine.pressure_rate_velocity_channels,
    receiver_channels=_engine.pressure_velocity_channels,
    supported_options=frozenset({"mpml_fraction"}),
    staggered=True,
    model_names=elastic_vti_model_names,
    wavefield_names=elastic_wavefield_names,
    n_source_types=lambda ndim: ndim + 1,
    n_receiver_types=lambda ndim: ndim + 1,
    output_names=elastic_vti_output_names,
    auxiliary_state_names=elastic_auxiliary_state_names,
    public_wavefield_names=elastic_public_wavefield_names,
    pml_slab_axes=elastic_pml_slab_axes,
    core=_engine.CoreFamily.ELASTIC,
    zero_wavefields=zero_edges_and_interiors,
    storage_slot_flags_fn=_vti_storage_slot_flags,
)


def prepare_parameters(
    c55: torch.Tensor, c66: torch.Tensor | None, buoyancy: torch.Tensor
) -> list[torch.Tensor]:
    """Compute internal constitutive parameters from user material models."""
    if c55.ndim - 1 == 3:
        if c66 is None:
            raise DeepwaveValueError("elastic_vti: c66 is required in 3-D.")
        iso55 = _prepare_iso(c55, buoyancy)
        return [iso55[0], iso55[1], _prepare_iso(c66, buoyancy)[2], *iso55[3:]]
    return _prepare_iso(c55, buoyancy)


def update_stresses_vti(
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
) -> tuple[
    list[torch.Tensor],
    list[list[torch.Tensor]],
    list[torch.Tensor],
    list[list[torch.Tensor]],
]:
    """Advance VTI stress components and PML memory variables by one step."""
    ndim = len(grid_spacing)
    dvxdx, dvxdy, v_mem_normal, v_mem_shear = _physics.velocity_strain_rates(
        velocities, v_mem_normal, v_mem_shear, pml_profiles, grid_spacing, accuracy
    )
    if ndim == 3:
        c11, c12, c13, c33 = models[:4]
        normal_stresses = [
            normal_stresses[0] + dt * (c33 * dvxdx[0] + c13 * (dvxdx[1] + dvxdx[2])),
            normal_stresses[1]
            + dt * (c13 * dvxdx[0] + c11 * dvxdx[1] + c12 * dvxdx[2]),
            normal_stresses[2]
            + dt * (c13 * dvxdx[0] + c12 * dvxdx[1] + c11 * dvxdx[2]),
        ]
        sh_m = _shear_matrix(models, 3, start=4)
    else:
        c11, c13, c33 = models[:3]
        normal_stresses = [
            normal_stresses[0] + dt * (c33 * dvxdx[0] + c13 * dvxdx[1]),
            normal_stresses[1] + dt * (c13 * dvxdx[0] + c11 * dvxdx[1]),
        ]
        sh_m = _shear_matrix(models, 2, start=3)
    for d1 in range(ndim):
        for d2 in range(d1 + 1, ndim):
            upd = shear_stresses[d1][d2] + dt * sh_m[d1][d2] * (
                dvxdy[d1][d2] + dvxdy[d2][d1]
            )
            shear_stresses[d1][d2] = shear_stresses[d2][d1] = upd
    return normal_stresses, shear_stresses, v_mem_normal, v_mem_shear


_update_v_cache = _engine.StepCache(update_velocities)
_update_s_cache = _engine.StepCache(update_stresses_vti)


def _elastic_vti_eager(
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
    return _elastic_eager_core(
        SPEC,
        cfg,
        pml_profiles,
        models,
        source_amplitudes,
        sources_i,
        receivers_i,
        wavefields,
        update_velocities_fn=_update_v_cache.resolve(backend),
        update_stresses_fn=_update_s_cache.resolve(backend),
        model_names_fn=elastic_vti_model_names,
        backend=backend,
    )


def _run_elastic_vti(
    front: _engine.FrontEndInputs,
    model_dict: dict[str, Any],
    grid_spacing: Any,
    dt: float,
    opts: dict[str, Any],
) -> PropagatorOutput:
    c11, c13, c33, c55, buoyancy, c66 = (
        model_dict[k] for k in ("c11", "c13", "c33", "c55", "buoyancy", "c66")
    )
    ndim = front.ndim
    mpml_fraction = _engine.validate_mpml_fraction(
        "elastic_vti", opts["mpml_fraction"], ndim
    )
    if ndim == 2 and c66 is not None:
        raise DeepwaveValueError(
            "elastic_vti: c66 must be None in 2-D: it does not enter the 2-D P-SV "
            "equations."
        )
    if ndim == 3 and c66 is None:
        raise DeepwaveValueError(
            "elastic_vti: c66 is required in 3-D: pass c66=<horizontal shear modulus>."
        )
    raw_models = (
        [c11, c13, c33, c55, c66, buoyancy]
        if c66 is not None
        else [c11, c13, c33, c55, buoyancy]
    )
    raw_names = (
        ["c11", "c13", "c33", "c55", "c66", "buoyancy"]
        if c66 is not None
        else ["c11", "c13", "c33", "c55", "buoyancy"]
    )
    if front.check_inputs:
        _engine.check_material_domain(
            dict(zip(raw_names, raw_models, strict=True)), "elastic_vti", ndim=ndim
        )

    rwf = front.resolved_wavefields
    src_amps_in, src_locs_in, rec_locs_in, offsets = _extract_elastic_channels(
        front.channels, ndim
    )

    if (
        (_engine.torch_is_compiling() or not front.check_inputs)
        and front.max_vel is not None
    ) or not all(_engine.values_readable(p) for p in raw_models):
        if front.max_vel is None:
            raise _engine.max_vel_unreadable_error("elastic_vti")
        max_model_vel, min_vel = float(front.max_vel), 0.0
    else:
        # Promote to float64 so stiffness * buoyancy never underflows/overflows
        # in float32 at representable extreme scales before sqrt.
        c11d, c33d, c55d, bd = (
            c11.detach().to(torch.float64),
            c33.detach().to(torch.float64),
            c55.detach().to(torch.float64),
            buoyancy.detach().to(torch.float64),
        )
        bound_sq = (
            torch.maximum(c11d + c66.detach().to(torch.float64) + c55d, c33d + 2 * c55d)
            if c66 is not None
            else (torch.maximum(c11d, c33d) + c55d)
        ) * bd
        vp0, vs0 = (c33d * bd).clamp(min=0).sqrt(), (c55d * bd).clamp(min=0).sqrt()
        inf_v = vp0.new_full((), float("inf"))
        max_model_vel, min_v = _engine.read_scalar_pair(
            bound_sq.clamp(min=0).amax().sqrt(),
            torch.minimum(
                torch.where(vp0 > 0, vp0, inf_v).amin(),
                torch.where(vs0 > 0, vs0, inf_v).amin(),
            ),
        )
        min_vel = float(min_v) if min_v < float("inf") else 0.0

    fd_pad = [opts["accuracy"] // 2, opts["accuracy"] // 2 - 1] * ndim
    setup = _engine.setup_from_opts(
        SPEC,
        front,
        grid_spacing,
        dt,
        opts,
        models=raw_models,
        model_pad_modes=["replicate"] * len(raw_models),
        model_names=raw_names,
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
    if ndim == 3:
        c11_p, c13_p, c33_p, c55_p, c66_p, buoy_p = setup.models
        models = [
            c11_p,
            c11_p - 2 * c66_p,
            c13_p,
            c33_p,
            *prepare_parameters(c55_p, c66_p, buoy_p),
        ]
    else:
        c11_p, c13_p, c33_p, c55_p, buoy_p = setup.models
        models = [c11_p, c13_p, c33_p, *prepare_parameters(c55_p, None, buoy_p)]
    _engine.warn_zero_width_buoyancy_faces(
        front.check_inputs,
        opts["boundary"],
        setup.pml_width,
        buoy_p,
        ndim,
        "elastic_vti",
    )
    model_shape = models[0].shape[-ndim:]
    scaled_sources = _scale_elastic_sources(setup, models[-ndim:], model_shape, ndim)
    pml_profiles = _physics.build_pml_profiles(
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
        eager_fn=_elastic_vti_eager,
        mpml_fraction=mpml_fraction,
        postprocess_outputs=lambda outs: _reorder_elastic_outputs(outs, ndim),
    )


@_engine.propagator(
    SPEC,
    required_models=("c11", "c13", "c33", "c55", "buoyancy"),
    optional_models=("c66",),
    model_docs={
        "c11": "Horizontal P-wave stiffness ``c11``.",
        "c13": "Anelliptic coupling stiffness ``c13``.",
        "c33": "Vertical (symmetry-axis) P-wave stiffness ``c33``.",
        "c55": "Vertical shear stiffness ``c55``.",
        "buoyancy": "Inverse density ``1 / rho`` (``0`` denotes vacuum).",
        "c66": "Horizontal shear stiffness ``c66`` (required in 3-D, ``None`` in 2-D).",
    },
    run_physics=_run_elastic_vti,
    check_model_domain=False,
)
def elastic_vti(
    c11: torch.Tensor,
    c13: torch.Tensor,
    c33: torch.Tensor,
    c55: torch.Tensor,
    buoyancy: torch.Tensor,
    grid_spacing: float | Sequence[float],
    dt: float,
    **options: Unpack[ElasticVtiOptions],
) -> PropagatorOutput:
    """Propagate the 2-D/3-D elastic VTI wave equation."""
    raise DeepwaveNotImplementedError  # pragma: no cover


class ElasticVti(_engine.PropagatorModule):
    """``nn.Module`` wrapper for :func:`elastic_vti` wave propagation."""

    _spec = SPEC
    _functional = staticmethod(elastic_vti)

    if TYPE_CHECKING:

        def __init__(
            self,
            c11: torch.Tensor,
            c13: torch.Tensor,
            c33: torch.Tensor,
            c55: torch.Tensor,
            buoyancy: torch.Tensor,
            grid_spacing: float | Sequence[float],
            *,
            c66: torch.Tensor | None = None,
            requires_grad: bool | Sequence[str] | None = None,
            c11_requires_grad: bool | None = None,
            c13_requires_grad: bool | None = None,
            c33_requires_grad: bool | None = None,
            c55_requires_grad: bool | None = None,
            buoyancy_requires_grad: bool | None = None,
            c66_requires_grad: bool | None = None,
            storage: StorageLike = ...,
            storage_mode: StorageMode | None = None,
            storage_path: StoragePath | None = None,
            storage_compression: bool | None = None,
        ) -> None:
            """Initialise the propagator module."""
            ...

        def forward(
            self, dt: float, **options: Unpack[ElasticVtiForwardOptions]
        ) -> PropagatorOutput:
            """Run forward propagation."""
            ...

        def __call__(
            self, dt: float, **options: Unpack[ElasticVtiForwardOptions]
        ) -> PropagatorOutput:
            """Call :meth:`forward`."""
            ...
