"""Variable-density acoustic wave propagation (1-D, 2-D, 3-D)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import torch

from deepwave import _engine
from deepwave._engine.options import AcousticOptions, Unpack
from deepwave._exceptions import DeepwaveNotImplementedError
from deepwave._physics import boundaries as _boundaries
from deepwave._physics import pml as _pml
from deepwave._physics import stencils as _stencils
from deepwave.types import PropagatorOutput

if TYPE_CHECKING:
    from deepwave.types import StorageLike, StorageMode, StoragePath


USER_MODEL_NAMES = ("v", "rho")


def acoustic_wavefield_names(ndim: int) -> list[str]:
    """Return ordered internal wavefield names for ``ndim``."""
    dims = _engine.dim_names(ndim)
    return (
        ["pressure_0"]
        + [f"v{d}_0" for d in dims]
        + [f"phi_{d}_0" for d in dims]
        + [f"psi_{d}_0" for d in dims]
    )


def acoustic_pml_slab_axes(ndim: int) -> dict[str, int]:
    """Map C-PML memory-variable field names to their spatial damping axis."""
    return {
        f"{p}_{d}_0": i
        for i, d in enumerate(_engine.dim_names(ndim))
        for p in ("phi", "psi")
    }


def acoustic_model_names(ndim: int) -> list[str]:
    """Return ordered internal model tensor names for ``ndim``."""
    return ["K"] + [f"B{d}" for d in _engine.dim_names(ndim)]


def internal_model_grad_flags(
    model_requires_grad: Sequence[bool], ndim: int
) -> list[bool]:
    """Expand user model gradient flags to internal model slots."""
    v_rg, rho_rg = model_requires_grad
    return [v_rg or rho_rg] + [rho_rg] * ndim


def storage_slot_flags(model_requires_grad: Sequence[bool], ndim: int) -> list[bool]:
    """Return backward storage slot flags for the requested model gradients."""
    return _engine.per_model_slot_flags(
        internal_model_grad_flags(model_requires_grad, ndim)
    )


def user_model_grad_flags(models: Sequence[torch.Tensor], ndim: int) -> list[bool]:
    """Return per-user-model gradient requirement flags."""
    del ndim
    return [models[0].requires_grad, models[1].requires_grad]


def acoustic_auxiliary_state_names(ndim: int) -> list[str]:
    """Return public auxiliary-state field names folded into ``AuxiliaryState``."""
    dims = _engine.dim_names(ndim)
    return [f"phi_{d}_0" for d in dims] + [f"psi_{d}_0" for d in dims]


def acoustic_receiver_names(ndim: int) -> list[str]:
    """Return public receiver output field names for ``ndim``."""
    return ["receiver_amplitudes_p"] + [
        f"receiver_amplitudes_{d}" for d in _engine.dim_names(ndim)
    ]


def acoustic_output_names(ndim: int) -> list[str]:
    """Return ordered public ``PropagatorOutput`` field names for ``ndim``."""
    return [
        *_engine.collapse_auxiliary_state_names(
            acoustic_wavefield_names(ndim), acoustic_auxiliary_state_names(ndim)
        ),
        *acoustic_receiver_names(ndim),
    ]


def zero_edges_and_interiors(
    wavefields: list[torch.Tensor],
    ndim: int,
    fd_pad: int,
    fd_pad_list: list[int],
    pml_width: list[int],
    interior: bool = True,
    **_kwargs: Any,
) -> None:
    """Zero staggered half-grid edges and PML memory-variable interiors."""
    half_grid = [[False] * ndim for _ in range(len(wavefields))]
    pml_edge_idx: list[list[int]] = []
    for dim in range(ndim):
        half_grid[1 + dim][dim] = True
        half_grid[1 + 2 * ndim + dim][dim] = True
        pml_edge_idx.append([1 + ndim + dim, 1 + 2 * ndim + dim])
    _stencils.zero_edges_and_interiors(
        wavefields,
        ndim,
        fd_pad,
        fd_pad_list,
        pml_width,
        half_grid,
        pml_edge_idx,
        interior=interior,
    )


def _acoustic_grad_model_batched(
    models: list[torch.Tensor], ndim: int, _n_mechanisms: int = 1
) -> list[bool]:
    batched = [m.ndim == ndim + 1 and m.shape[0] > 1 for m in models[:2]]
    return [batched[0]] + [batched[1]] * (len(models) - 1)


SPEC = _engine.PropagatorSpec(
    name="acoustic",
    status="stable",
    source_channels=_engine.volume_rate_velocity_channels,
    receiver_channels=_engine.pressure_velocity_channels,
    deprecated_source_channels={"p": "volume_rate"},
    staggered=True,
    model_names=acoustic_model_names,
    wavefield_names=acoustic_wavefield_names,
    n_source_types=lambda ndim: ndim + 1,
    n_receiver_types=lambda ndim: ndim + 1,
    output_names=acoustic_output_names,
    auxiliary_state_names=acoustic_auxiliary_state_names,
    pml_slab_axes=acoustic_pml_slab_axes,
    core=_engine.CoreFamily.STAGGERED_SCALAR,
    born_spec_name="acoustic_born",
    zero_wavefields=zero_edges_and_interiors,
    grad_model_batched_fn=_acoustic_grad_model_batched,
)


# ---------------------------------------------------------------------------
# Acoustic constitutive mapping & pure-PyTorch PDE (exact gradient oracle)
# ---------------------------------------------------------------------------


def prepare_models(
    v: torch.Tensor,
    rho: torch.Tensor,
    *,
    check_inputs: bool = True,
) -> list[torch.Tensor]:
    """Compute bulk modulus ``K = rho * v**2`` and staggered buoyancies ``1/rho``."""
    ndim = v.ndim - 1
    bulk = _stencils.compute_bulk_modulus(v, rho, "acoustic", check_inputs=check_inputs)
    return [bulk, *_stencils.stagger_density_arithmetic_mean(rho, ndim)]


def update_velocities(
    models: list[torch.Tensor],
    p: torch.Tensor,
    velocities: list[torch.Tensor],
    psi: list[torch.Tensor],
    pml_profiles: list[torch.Tensor],
    grid_spacing: list[float],
    dt: float,
    accuracy: int,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Advance velocity fields and half-grid PML memory variables by one step."""
    return _stencils.update_staggered_velocities(
        models[1:], p, velocities, psi, pml_profiles, grid_spacing, dt, accuracy
    )


def update_pressure(
    models: list[torch.Tensor],
    p: torch.Tensor,
    velocities: list[torch.Tensor],
    phi: list[torch.Tensor],
    pml_profiles: list[torch.Tensor],
    grid_spacing: list[float],
    dt: float,
    accuracy: int,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Advance pressure and integer-grid PML memory variables by one step."""
    ndim = len(grid_spacing)
    a, b = pml_profiles[::4], pml_profiles[1::4]
    div_v = torch.zeros_like(p)
    for d in range(ndim):
        dv = _stencils.stag_diff1(velocities[d], d, accuracy, 1 / grid_spacing[d], ndim)
        phi[d] = a[d] * phi[d] + b[d] * dv
        div_v = div_v + dv + phi[d]
    return p - dt * models[0] * div_v, phi


_update_velocities_cache = _engine.StepCache(update_velocities)
_update_pressure_cache = _engine.StepCache(update_pressure)


def _acoustic_eager(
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
    p, velocities, phi, psi = (
        wfs[0],
        wfs[1 : 1 + ndim],
        wfs[1 + ndim : 1 + 2 * ndim],
        wfs[1 + 2 * ndim :],
    )
    wf_names, cb_models = (
        acoustic_wavefield_names(ndim),
        dict(zip(acoustic_model_names(ndim), models, strict=True)),
    )
    update_v, update_p = (
        _update_velocities_cache.resolve(backend),
        _update_pressure_cache.resolve(backend),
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
            [p, *velocities, *phi, *psi],
            cb_models,
            step_ratio=step_ratio,
        )
        for inner in range(step_ratio):
            t = step * step_ratio + inner
            if ctx.has_boundary:
                p = _boundaries.fill_acoustic_pressure_boundary(p, boundary, ctx.fd_pad)
            _engine.record_receiver(ctx, 0, t, p)
            for d in range(ndim):
                _engine.record_receiver(ctx, 1 + d, t, velocities[d])
            velocities, psi = update_v(
                models,
                p,
                velocities,
                psi,
                pml_profiles,
                grid_spacing,
                cfg.dt,
                cfg.accuracy,
            )
            velocities = [
                _engine.inject_source(ctx, 1 + d, t, velocities[d]) for d in range(ndim)
            ]
            if ctx.has_boundary:
                velocities = _boundaries.fill_acoustic_velocity_boundary(
                    velocities, boundary, ctx.fd_pad
                )
            p, phi = update_p(
                models,
                p,
                velocities,
                phi,
                pml_profiles,
                grid_spacing,
                cfg.dt,
                cfg.accuracy,
            )
            p = _engine.inject_source(ctx, 0, t, p)

    if ctx.has_boundary and cfg.nt > 0:
        p = _boundaries.fill_acoustic_pressure_boundary(p, boundary, ctx.fd_pad)
        velocities = _boundaries.fill_acoustic_velocity_boundary(
            list(velocities), boundary, ctx.fd_pad
        )
    return _engine.finalize_eager_outputs(ctx, [p, *velocities, *phi, *psi])


def _run_acoustic(
    front: _engine.FrontEndInputs,
    model_dict: dict[str, Any],
    grid_spacing: Any,
    dt: float,
    opts: dict[str, Any],
) -> PropagatorOutput:
    v, rho = model_dict["v"], model_dict["rho"]
    ndim, dims, ch, rwf = (
        front.ndim,
        _engine.dim_names(front.ndim),
        front.channels,
        front.resolved_wavefields,
    )
    initial_wavefields = [
        rwf["pressure_0"],
        *[rwf[f"v{d}_0"] for d in dims],
        *[rwf[f"phi_{d}_0"] for d in dims],
        *[rwf[f"psi_{d}_0"] for d in dims],
    ]
    src_amps_in = [
        ch["source_amplitudes_volume_rate"],
        *[ch[f"source_amplitudes_{d}"] for d in dims],
    ]
    src_locs_in = [
        ch["source_locations_volume_rate"],
        *[ch[f"source_locations_{d}"] for d in dims],
    ]
    rec_locs_in = [
        ch["receiver_locations_p"],
        *[ch[f"receiver_locations_{d}"] for d in dims],
    ]
    offsets: list[list[float] | None] = [
        None,
        *_engine.velocity_component_offsets(ndim),
    ]

    min_vel, max_model_vel = _engine.velocity_extremes(
        v, front.max_vel, "acoustic", check_inputs=front.check_inputs
    )
    fd_pad = [opts["accuracy"] // 2, opts["accuracy"] // 2 - 1] * ndim
    setup = _engine.setup_from_opts(
        SPEC,
        front,
        grid_spacing,
        dt,
        opts,
        models=[v, rho],
        model_pad_modes=["replicate", "replicate"],
        model_names=["v", "rho"],
        initial_wavefields=initial_wavefields,
        source_amplitudes_in=src_amps_in,
        source_locations_in=src_locs_in,
        receiver_locations_in=rec_locs_in,
        source_offsets=offsets,
        receiver_offsets=offsets,
        min_nonzero_model_vel=min_vel,
        max_model_vel=max_model_vel,
        fd_pad=fd_pad,
        staggered_velocity_offset=1,
    )
    models = prepare_models(
        setup.models[0], setup.models[1], check_inputs=front.check_inputs
    )
    model_shape = models[0].shape[-ndim:]
    scaled_sources = [
        (
            src_amp
            * _engine.gather_model_at_sources(
                model, src_loc, model_shape, setup.n_shots
            )
            * setup.dt
            if src_amp.numel() > 0
            else src_amp
        )
        for src_amp, src_loc, model in zip(
            setup.source_amplitudes, setup.sources_i, models, strict=True
        )
    ]
    pml_profiles = _pml.build_pml_profiles(True, setup, fd_pad, model_shape)
    return _engine.finalize_from_opts(
        SPEC,
        front,
        setup,
        dt,
        opts,
        models=models,
        source_amplitudes=scaled_sources,
        pml_profiles=pml_profiles,
        eager_fn=_acoustic_eager,
    )


@_engine.propagator(
    SPEC,
    required_models=("v", "rho"),
    model_docs={
        "v": "P-wave velocity model.",
        "rho": "Density model.",
    },
    run_physics=_run_acoustic,
)
def acoustic(
    v: torch.Tensor,
    rho: torch.Tensor,
    grid_spacing: float | Sequence[float],
    dt: float,
    **options: Unpack[AcousticOptions],
) -> PropagatorOutput:
    """Propagate the 1-D, 2-D, or 3-D variable-density acoustic wave equation."""
    raise DeepwaveNotImplementedError  # pragma: no cover


class Acoustic(_engine.PropagatorModule):
    """``nn.Module`` wrapper for :func:`acoustic` wave propagation."""

    _spec = SPEC
    _functional = staticmethod(acoustic)

    if TYPE_CHECKING:

        def __init__(
            self,
            v: torch.Tensor,
            rho: torch.Tensor,
            grid_spacing: float | Sequence[float],
            *,
            requires_grad: bool | Sequence[str] | None = None,
            v_requires_grad: bool | None = None,
            rho_requires_grad: bool | None = None,
            storage: StorageLike = ...,
            storage_mode: StorageMode | None = None,
            storage_path: StoragePath | None = None,
            storage_compression: bool | None = None,
        ) -> None:
            """Initialise the propagator module."""
            ...

        def forward(
            self, dt: float, **options: Unpack[AcousticOptions]
        ) -> PropagatorOutput:
            """Run forward propagation."""
            ...

        def __call__(
            self, dt: float, **options: Unpack[AcousticOptions]
        ) -> PropagatorOutput:
            """Call :meth:`forward`."""
            ...
