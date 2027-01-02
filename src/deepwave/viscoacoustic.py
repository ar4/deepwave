"""Viscoacoustic (constant-Q GSLS) wave propagation (1-D, 2-D, 3-D)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import torch

from deepwave import _engine
from deepwave._engine.options import Unpack, ViscoacousticOptions
from deepwave._exceptions import (
    DeepwaveNotImplementedError,
    DeepwaveValueError,
)
from deepwave._physics import boundaries as _boundaries
from deepwave._physics import gsls as _gsls
from deepwave._physics import pml as _pml
from deepwave._physics import stencils as _stencils
from deepwave._physics.gsls import gsls_fit_weights as gsls_fit_weights
from deepwave._physics.gsls import (
    gsls_relaxation_frequencies as gsls_relaxation_frequencies,
)
from deepwave._physics.gsls import q_to_relaxation_times as q_to_relaxation_times
from deepwave.types import PropagatorOutput

if TYPE_CHECKING:
    from deepwave.types import StorageLike, StorageMode, StoragePath


USER_MODEL_NAMES = ("v", "rho", "q")


def viscoacoustic_wavefield_names(ndim: int, n_mechanisms: int = 1) -> list[str]:
    """Return ordered internal wavefield names for ``ndim``."""
    dims = _engine.dim_names(ndim)
    return (
        ["pressure_0", *[f"r_{i}" for i in range(n_mechanisms)]]
        + [f"v{d}_0" for d in dims]
        + [f"phi_{d}_0" for d in dims]
        + [f"psi_{d}_0" for d in dims]
    )


def viscoacoustic_pml_slab_axes(ndim: int) -> dict[str, int]:
    """Map C-PML memory-variable field names to their spatial damping axis."""
    return {
        f"{p}_{d}_0": i
        for i, d in enumerate(_engine.dim_names(ndim))
        for p in ("phi", "psi")
    }


def viscoacoustic_model_names(ndim: int) -> list[str]:
    """Return ordered internal model tensor names for ``ndim``."""
    return ["m1", "c2", "ar"] + [f"B{d}" for d in _engine.dim_names(ndim)]


def internal_model_grad_flags(
    model_requires_grad: Sequence[bool], ndim: int
) -> list[bool]:
    """Expand user model gradient flags to internal model slots."""
    v, rho, q = model_requires_grad
    k_rg = v or rho
    return [k_rg or q, k_rg or q, q] + [rho] * ndim


def storage_slot_flags(
    model_requires_grad: Sequence[bool], ndim: int, n_mechanisms: int = 1
) -> list[bool]:
    """Return backward storage slot flags for the requested model gradients."""
    v, rho, q = model_requires_grad
    r_rg = q if n_mechanisms == 1 else False
    return [v or rho or q] + [rho] * ndim + [r_rg] * n_mechanisms


def user_model_grad_flags(models: Sequence[torch.Tensor], ndim: int) -> list[bool]:
    """Return per-user-model gradient requirement flags."""
    del ndim
    return [
        models[0].requires_grad,
        models[3].requires_grad,
        models[1].requires_grad or models[2].requires_grad,
    ]


def viscoacoustic_auxiliary_state_names(ndim: int, n_mechanisms: int = 1) -> list[str]:
    """Return public auxiliary-state field names folded into ``AuxiliaryState``."""
    dims = _engine.dim_names(ndim)
    return (
        [f"r_mech{i}" for i in range(n_mechanisms)]
        + [f"phi_{d}_0" for d in dims]
        + [f"psi_{d}_0" for d in dims]
    )


def viscoacoustic_public_wavefield_order(ndim: int, n_mechanisms: int = 1) -> list[int]:
    """Return permutation from internal to public wavefield order."""
    names = viscoacoustic_wavefield_names(ndim, n_mechanisms)
    gsls_set = {f"r_{i}" for i in range(n_mechanisms)}
    gsls = [i for i, n in enumerate(names) if n in gsls_set]
    rest = [i for i in range(len(names)) if i not in set(gsls)]
    pressure, physical = rest[:1], rest[1:]
    memory = [i for i in physical if names[i].startswith(("phi_", "psi_"))]
    velocities = [i for i in physical if i not in set(memory)]
    return [*pressure, *velocities, *gsls, *memory]


def viscoacoustic_state_name_renames(
    ndim: int, n_mechanisms: int = 1
) -> dict[str, str]:
    """Return internal-to-public state field rename mapping."""
    del ndim
    return {f"r_{i}": f"r_mech{i}" for i in range(n_mechanisms)}


def viscoacoustic_public_wavefield_names(ndim: int, n_mechanisms: int = 1) -> list[str]:
    """Return ordered internal wavefield names for ``ndim``."""
    renames = viscoacoustic_state_name_renames(ndim, n_mechanisms)
    backend = viscoacoustic_wavefield_names(ndim, n_mechanisms)
    return [
        renames.get(backend[i], backend[i])
        for i in viscoacoustic_public_wavefield_order(ndim, n_mechanisms)
    ]


def viscoacoustic_receiver_names(ndim: int) -> list[str]:
    """Return public receiver output field names for ``ndim``."""
    return ["receiver_amplitudes_p"] + [
        f"receiver_amplitudes_{d}" for d in _engine.dim_names(ndim)
    ]


def viscoacoustic_output_names(ndim: int, n_mechanisms: int = 1) -> list[str]:
    """Return ordered public ``PropagatorOutput`` field names for ``ndim``."""
    return [
        *_engine.collapse_auxiliary_state_names(
            viscoacoustic_public_wavefield_names(ndim, n_mechanisms),
            viscoacoustic_auxiliary_state_names(ndim, n_mechanisms),
        ),
        *viscoacoustic_receiver_names(ndim),
    ]


def _stack_gsls_memory_variables(
    wavefields: list[torch.Tensor], n_mechanisms: int
) -> None:
    if n_mechanisms <= 1:
        return
    r_stack = torch.stack(wavefields[1 : 1 + n_mechanisms])
    for mech in range(n_mechanisms):
        wavefields[1 + mech] = r_stack[mech]


def zero_edges_and_interiors(
    wavefields: list[torch.Tensor],
    ndim: int,
    fd_pad: int,
    fd_pad_list: list[int],
    pml_width: list[int],
    interior: bool = True,
    n_mechanisms: int = 1,
    *,
    stack_gsls: bool = True,
    **_kwargs: Any,
) -> None:
    """Zero staggered half-grid edges and PML memory-variable interiors."""
    half_grid = [[False] * ndim for _ in range(len(wavefields))]
    v_start = 1 + n_mechanisms
    phi_start, psi_start = v_start + ndim, v_start + 2 * ndim
    pml_edge_idx: list[list[int]] = []
    for dim in range(ndim):
        half_grid[v_start + dim][dim] = True
        half_grid[psi_start + dim][dim] = True
        pml_edge_idx.append([phi_start + dim, psi_start + dim])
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
    if stack_gsls:
        _stack_gsls_memory_variables(wavefields, n_mechanisms)


def _viscoacoustic_storage_slot_flags(
    models: list[torch.Tensor], ndim: int, n_mechanisms: int = 1
) -> list[bool]:
    del ndim
    return (
        [models[0].requires_grad or models[1].requires_grad]
        + [m.requires_grad for m in models[3:]]
        + [models[2].requires_grad] * n_mechanisms
    )


def _viscoacoustic_grad_model_batched(
    models: list[torch.Tensor], ndim: int, n_mechanisms: int = 1
) -> list[bool]:
    gsls = n_mechanisms > 1
    m1_b = models[0].ndim == ndim + 1 and models[0].shape[0] > 1
    c2_b = (
        (models[1].ndim == ndim + 2 and models[1].shape[1] > 1)
        if gsls
        else (models[1].ndim == ndim + 1 and models[1].shape[0] > 1)
    )
    ar_b = (
        (models[2].ndim == ndim + 2 and models[2].shape[1] > 1)
        if gsls
        else (models[2].ndim == ndim + 1 and models[2].shape[0] > 1)
    )
    return [
        m1_b,
        c2_b,
        ar_b,
        *(m.ndim == ndim + 1 and m.shape[0] > 1 for m in models[3:]),
    ]


SPEC = _engine.PropagatorSpec(
    name="viscoacoustic",
    status="experimental",
    source_channels=_engine.pressure_rate_velocity_channels,
    receiver_channels=_engine.pressure_velocity_channels,
    supported_options=frozenset({"q_freq", "q_n_mechanisms", "q_band"}),
    staggered=True,
    model_names=viscoacoustic_model_names,
    wavefield_names=viscoacoustic_wavefield_names,
    n_source_types=lambda ndim: ndim + 1,
    n_receiver_types=lambda ndim: ndim + 1,
    output_names=viscoacoustic_output_names,
    auxiliary_state_names=viscoacoustic_auxiliary_state_names,
    public_wavefield_names=viscoacoustic_public_wavefield_names,
    state_name_renames=viscoacoustic_state_name_renames,
    pml_slab_axes=viscoacoustic_pml_slab_axes,
    core=_engine.CoreFamily.STAGGERED_SCALAR,
    zero_wavefields=zero_edges_and_interiors,
    storage_slot_flags_fn=_viscoacoustic_storage_slot_flags,
    grad_model_batched_fn=_viscoacoustic_grad_model_batched,
)


# ---------------------------------------------------------------------------
# Viscoacoustic constitutive mapping & pure-PyTorch PDE
# ---------------------------------------------------------------------------


def prepare_models(
    v: torch.Tensor,
    rho: torch.Tensor,
    q: torch.Tensor,
    dt: float,
    omega0: float,
    q_n_mechanisms: int = 1,
    q_band: tuple[float, float] | None = None,
    *,
    check_inputs: bool = True,
) -> list[torch.Tensor]:
    """Compute internal constitutive parameters from user material models."""
    ndim = v.ndim - 1
    bulk = _stencils.compute_bulk_modulus(
        v, rho, "viscoacoustic", check_inputs=check_inputs
    )
    m1, c2, ar = _gsls.sls_coefficients(
        bulk,
        q,
        dt,
        omega0,
        q_n_mechanisms,
        q_band,
        check_inputs=check_inputs,
    )
    if (
        check_inputs
        and not _engine.torch_is_compiling()
        and _engine.values_readable(m1)
        and not bool(torch.isfinite(m1).all())
    ):
        raise DeepwaveValueError(
            f"viscoacoustic: unrelaxed bulk modulus overflowed in "
            f"{v.dtype}; rescale units or use float64."
        )
    return [m1, c2, ar, *_stencils.stagger_density_arithmetic_mean(rho, ndim)]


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
        models[3:], p, velocities, psi, pml_profiles, grid_spacing, dt, accuracy
    )


def update_pressure(
    models: list[torch.Tensor],
    p: torch.Tensor,
    r_list: list[torch.Tensor],
    velocities: list[torch.Tensor],
    phi: list[torch.Tensor],
    pml_profiles: list[torch.Tensor],
    grid_spacing: list[float],
    dt: float,
    accuracy: int,
) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
    """Advance pressure and integer-grid PML memory variables by one step."""
    ndim = len(grid_spacing)
    a, b, (m1, c2, ar) = pml_profiles[::4], pml_profiles[1::4], models[:3]
    div_v = torch.zeros_like(p)
    for d in range(ndim):
        dv = _stencils.stag_diff1(velocities[d], d, accuracy, 1 / grid_spacing[d], ndim)
        phi[d] = a[d] * phi[d] + b[d] * dv
        div_v = div_v + dv + phi[d]
    if len(r_list) == 1:
        r_new = ar * r_list[0] - c2 * div_v
        return p - dt * m1 * div_v - (dt / 2) * (r_list[0] + r_new), [r_new], phi
    new_r: list[torch.Tensor] = []
    sum_r = torch.zeros_like(p)
    for i, r_i in enumerate(r_list):
        r_new_i = ar[i] * r_i - c2[i] * div_v
        new_r.append(r_new_i)
        sum_r = sum_r + r_i + r_new_i
    return p - dt * m1 * div_v - (dt / 2) * sum_r, new_r, phi


_update_v_cache = _engine.StepCache(update_velocities)
_update_p_cache = _engine.StepCache(update_pressure)


def _viscoacoustic_eager(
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
    ndim, n_mech = ctx.ndim, cfg.n_mechanisms
    p, r_list = wfs[0], wfs[1 : 1 + n_mech]
    v = wfs[1 + n_mech : 1 + n_mech + ndim]
    phi = wfs[1 + n_mech + ndim : 1 + n_mech + 2 * ndim]
    psi = wfs[1 + n_mech + 2 * ndim :]
    wf_names, cb_models = (
        viscoacoustic_wavefield_names(ndim, n_mech),
        dict(zip(viscoacoustic_model_names(ndim), models, strict=True)),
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
            [p, *r_list, *v, *phi, *psi],
            cb_models,
            step_ratio=step_ratio,
        )
        for inner in range(step_ratio):
            t = step * step_ratio + inner
            if ctx.has_boundary:
                p = _boundaries.fill_acoustic_pressure_boundary(p, boundary, ctx.fd_pad)
                r_list = [
                    _boundaries.fill_acoustic_pressure_boundary(r, boundary, ctx.fd_pad)
                    for r in r_list
                ]
            _engine.record_receiver(ctx, 0, t, p)
            for d in range(ndim):
                _engine.record_receiver(ctx, 1 + d, t, v[d])
            v, psi = update_v(
                models, p, v, psi, pml_profiles, grid_spacing, cfg.dt, cfg.accuracy
            )
            v = [_engine.inject_source(ctx, 1 + d, t, v[d]) for d in range(ndim)]
            if ctx.has_boundary:
                v = _boundaries.fill_acoustic_velocity_boundary(v, boundary, ctx.fd_pad)
            p, r_list, phi = update_p(
                models,
                p,
                r_list,
                v,
                phi,
                pml_profiles,
                grid_spacing,
                cfg.dt,
                cfg.accuracy,
            )
            p = _engine.inject_source(ctx, 0, t, p)

    if ctx.has_boundary and cfg.nt > 0:
        p = _boundaries.fill_acoustic_pressure_boundary(p, boundary, ctx.fd_pad)
        r_list = [
            _boundaries.fill_acoustic_pressure_boundary(r, boundary, ctx.fd_pad)
            for r in r_list
        ]
        v = _boundaries.fill_acoustic_velocity_boundary(list(v), boundary, ctx.fd_pad)
    return _engine.finalize_eager_outputs(ctx, [p, *r_list, *v, *phi, *psi])


def _reorder_viscoacoustic_state(
    outputs: list[torch.Tensor], ndim: int, n_mechanisms: int
) -> list[torch.Tensor]:
    n_state = len(viscoacoustic_wavefield_names(ndim, n_mechanisms))
    outputs[:n_state] = [
        outputs[i] for i in viscoacoustic_public_wavefield_order(ndim, n_mechanisms)
    ]
    return outputs


_pre_validate_gsls = _gsls.make_pre_validate_gsls()


def _run_viscoacoustic(
    front: _engine.FrontEndInputs,
    model_dict: dict[str, Any],
    grid_spacing: Any,
    dt: float,
    opts: dict[str, Any],
) -> PropagatorOutput:
    v, rho, q = model_dict["v"], model_dict["rho"], model_dict["q"]
    q_freq, q_n_mechanisms, q_band = (
        opts["q_freq"],
        opts["q_n_mechanisms"],
        opts["q_band"],
    )
    if q_n_mechanisms > 1 and front.backend_mode and front.backend_mode != "eager":
        raise DeepwaveNotImplementedError(
            "viscoacoustic: q_n_mechanisms > 1 is supported on compiled and eager "
            'backends (not "torch_compile").'
        )
    ndim, dims, ch, rwf = (
        front.ndim,
        _engine.dim_names(front.ndim),
        front.channels,
        front.resolved_wavefields,
    )
    initial_wavefields = [
        rwf["pressure_0"],
        *[rwf[f"r_mech{i}"] for i in range(q_n_mechanisms)],
        *[rwf[f"v{d}_0"] for d in dims],
        *[rwf[f"phi_{d}_0"] for d in dims],
        *[rwf[f"psi_{d}_0"] for d in dims],
    ]
    src_amps_in = [
        ch["source_amplitudes_pressure_rate"],
        *[ch[f"source_amplitudes_{d}"] for d in dims],
    ]
    src_locs_in = [
        ch["source_locations_pressure_rate"],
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
        v, front.max_vel, "viscoacoustic", check_inputs=front.check_inputs
    )
    if not _engine.values_readable(q) and front.max_vel is None:
        raise _engine.max_vel_unreadable_error("viscoacoustic")
    skip_unrelaxed = (
        _engine.torch_is_compiling() or not front.check_inputs
    ) and front.max_vel is not None
    if not skip_unrelaxed and _engine.values_readable(v) and _engine.values_readable(q):
        unrelaxed = _gsls.unrelaxed_speed(
            v.detach(), q.detach(), q_n_mechanisms, q_band
        )
        max_model_vel = float(unrelaxed.max())
        if _engine.values_readable(rho):
            max_model_vel = _stencils.pressure_stability_speed(
                unrelaxed,
                rho,
                _engine.set_accuracy(opts["accuracy"]),
                _engine.set_grid_spacing(grid_spacing, ndim, "viscoacoustic"),
                opts["courant_number"],
            )
        if front.max_vel is not None:
            _engine.validate_unrelaxed_max_vel(
                "viscoacoustic", front.max_vel, max_model_vel
            )

    fd_pad = [opts["accuracy"] // 2, opts["accuracy"] // 2 - 1] * ndim
    setup = _engine.setup_from_opts(
        SPEC,
        front,
        grid_spacing,
        dt,
        opts,
        models=[v, rho, q],
        model_pad_modes=["replicate"] * 3,
        model_names=["v", "rho", "q"],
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
        q_n_mechanisms=q_n_mechanisms,
    )
    omega0 = 2.0 * math.pi * (float(q_freq) if q_freq is not None else 0.0)
    models = prepare_models(
        setup.models[0],
        setup.models[1],
        setup.models[2],
        setup.dt,
        omega0,
        q_n_mechanisms,
        q_band,
        check_inputs=front.check_inputs,
    )
    model_shape = models[0].shape[-ndim:]
    scaled_sources = [
        (
            amp
            * setup.dt
            * (
                1.0
                if model is None
                else _engine.gather_model_at_sources(
                    model, loc, model_shape, setup.n_shots
                )
            )
            if amp.numel() > 0
            else amp
        )
        for amp, loc, model in zip(
            setup.source_amplitudes, setup.sources_i, [None, *models[3:]], strict=True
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
        eager_fn=_viscoacoustic_eager,
        q_freq=q_freq,
        q_n_mechanisms=q_n_mechanisms,
        q_band=q_band,
        output_names_override=viscoacoustic_output_names(ndim, q_n_mechanisms),
        state_names_override=viscoacoustic_public_wavefield_names(ndim, q_n_mechanisms),
        fold_names_override=viscoacoustic_auxiliary_state_names(ndim, q_n_mechanisms),
        model_batched_override=tuple(
            _viscoacoustic_grad_model_batched(models, ndim, q_n_mechanisms)
        ),
        postprocess_outputs=lambda outs: _reorder_viscoacoustic_state(
            outs, ndim, q_n_mechanisms
        ),
    )


@_engine.propagator(
    SPEC,
    required_models=("v", "rho", "q"),
    model_docs={
        "v": (
            "Relaxed (zero-frequency) P-wave velocity. See "
            ":func:`deepwave.attenuation.response` to convert phase velocity "
            "at ``q_freq``."
        ),
        "rho": "Density model.",
        "q": "Quality factor ``Q > 0`` (``+inf`` for lossless).",
    },
    run_physics=_run_viscoacoustic,
    pre_validate=_pre_validate_gsls,
)
def viscoacoustic(
    v: torch.Tensor,
    rho: torch.Tensor,
    q: torch.Tensor,
    grid_spacing: float | Sequence[float],
    dt: float,
    **options: Unpack[ViscoacousticOptions],
) -> PropagatorOutput:
    """Propagate the constant-Q GSLS viscoacoustic wave equation (1-D, 2-D, 3-D)."""
    raise DeepwaveNotImplementedError  # pragma: no cover


class Viscoacoustic(_engine.PropagatorModule):
    """``nn.Module`` wrapper for :func:`viscoacoustic` wave propagation."""

    _spec = SPEC
    _functional = staticmethod(viscoacoustic)

    if TYPE_CHECKING:

        def __init__(
            self,
            v: torch.Tensor,
            rho: torch.Tensor,
            q: torch.Tensor,
            grid_spacing: float | Sequence[float],
            *,
            requires_grad: bool | Sequence[str] | None = None,
            v_requires_grad: bool | None = None,
            rho_requires_grad: bool | None = None,
            q_requires_grad: bool | None = None,
            storage: StorageLike = ...,
            storage_mode: StorageMode | None = None,
            storage_path: StoragePath | None = None,
            storage_compression: bool | None = None,
        ) -> None:
            """Initialise the propagator module."""
            ...

        def forward(
            self, dt: float, **options: Unpack[ViscoacousticOptions]
        ) -> PropagatorOutput:
            """Run forward propagation."""
            ...

        def __call__(
            self, dt: float, **options: Unpack[ViscoacousticOptions]
        ) -> PropagatorOutput:
            """Call :meth:`forward`."""
            ...
