"""Scalar Born (linearised) wave propagation (1-D, 2-D, 3-D)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import torch

from deepwave import _engine
from deepwave._engine.options import (
    ScalarBornForwardOptions,
    ScalarBornOptions,
    Unpack,
)
from deepwave._exceptions import DeepwaveNotImplementedError, DeepwaveValueError
from deepwave._physics import boundaries as _boundaries
from deepwave._physics import pml as _pml
from deepwave._physics import stencils as _stencils
from deepwave.types import PropagatorOutput

if TYPE_CHECKING:
    from deepwave.types import StorageLike, StorageMode, StoragePath


USER_MODEL_NAMES = ("v", "dv")


def scalar_born_model_names(ndim: int) -> list[str]:
    """Return ordered internal model tensor names for ``ndim``."""
    del ndim
    return ["v", "dv"]


def internal_model_grad_flags(
    model_requires_grad: Sequence[bool], ndim: int
) -> list[bool]:
    """Expand user model gradient flags to internal model slots."""
    del ndim
    return [model_requires_grad[0], model_requires_grad[1]]


def storage_slot_flags(model_requires_grad: Sequence[bool], ndim: int) -> list[bool]:
    """Return backward storage slot flags for the requested model gradients."""
    del ndim
    v_rg, dv_rg = model_requires_grad
    return [v_rg or dv_rg, v_rg]


def user_model_grad_flags(models: Sequence[torch.Tensor], ndim: int) -> list[bool]:
    """Return per-user-model gradient requirement flags."""
    del ndim
    return [models[0].requires_grad, models[1].requires_grad]


def scalar_born_wavefield_names(ndim: int) -> list[str]:
    """Return ordered internal wavefield names for ``ndim``."""
    dims = _engine.dim_names(ndim)
    return (
        ["wavefield_0", "wavefield_m1"]
        + [f"psi{d}_m1" for d in dims]
        + [f"zeta{d}_m1" for d in dims]
        + ["wavefield_sc_0", "wavefield_sc_m1"]
        + [f"psi{d}_sc_m1" for d in dims]
        + [f"zeta{d}_sc_m1" for d in dims]
    )


def scalar_born_pml_slab_axes(ndim: int) -> dict[str, int]:
    """Map C-PML memory-variable field names to their spatial damping axis."""
    return {
        f"{p}{d}{s}_m1": i
        for i, d in enumerate(_engine.dim_names(ndim))
        for p in ("psi", "zeta")
        for s in ("", "_sc")
    }


def scalar_born_auxiliary_state_names(ndim: int) -> list[str]:
    """Return public auxiliary-state field names folded into ``AuxiliaryState``."""
    dims = _engine.dim_names(ndim)
    return (
        [f"psi{d}_m1" for d in dims]
        + [f"zeta{d}_m1" for d in dims]
        + [f"psi{d}_sc_m1" for d in dims]
        + [f"zeta{d}_sc_m1" for d in dims]
    )


def scalar_born_output_names(ndim: int) -> list[str]:
    """Return ordered public ``PropagatorOutput`` field names for ``ndim``."""
    return [
        *_engine.collapse_auxiliary_state_names(
            scalar_born_wavefield_names(ndim), scalar_born_auxiliary_state_names(ndim)
        ),
        "bg_receiver_amplitudes",
        "sc_receiver_amplitudes",
    ]


def _zero_born_pml_interiors(
    wavefields: list[torch.Tensor],
    ndim: int,
    fd_pad: int,
    fd_pad_list: list[int],
    pml_width: list[int],
    *,
    sc_only: bool = False,
    **_kwargs: Any,
) -> None:
    del fd_pad_list
    for base in (2,) if sc_only else (2, 4 + 2 * ndim):
        for i in range(ndim):
            wavefields[base + i] = _engine.zero_interior(
                wavefields[base + i], fd_pad, pml_width, i
            )
            wavefields[base + ndim + i] = _engine.zero_interior(
                wavefields[base + ndim + i], fd_pad, pml_width, i
            )


SPEC = _engine.PropagatorSpec(
    name="scalar_born",
    status="stable",
    source_channels=_engine.scalar_channels,
    receiver_channels=_engine.scalar_channels,
    bg_receiver_channels=_engine.scalar_channels,
    channel_suffixes=False,
    staggered=False,
    model_names=scalar_born_model_names,
    wavefield_names=scalar_born_wavefield_names,
    n_source_types=lambda ndim: 2,
    n_receiver_types=lambda ndim: 2,
    output_names=scalar_born_output_names,
    auxiliary_state_names=scalar_born_auxiliary_state_names,
    pml_slab_axes=scalar_born_pml_slab_axes,
    core=_engine.CoreFamily.SCALAR,
    is_born=True,
    zero_wavefields=_zero_born_pml_interiors,
    storage_slot_flags_fn=lambda m, d, _l: storage_slot_flags(
        user_model_grad_flags(m, d), d
    ),
)


# ---------------------------------------------------------------------------
# Pure-PyTorch linearised scalar PDE (exact discrete gradient oracle)
# ---------------------------------------------------------------------------


def _forward_step(
    v: torch.Tensor,
    scatter: torch.Tensor,
    grid_spacing: list[float],
    dt: float,
    accuracy: int,
    pml_profiles: list[torch.Tensor],
    wavefields: list[torch.Tensor],
) -> list[torch.Tensor]:
    ndim = len(grid_spacing)
    sc = 2 + 2 * ndim
    wfc, wfp = wavefields[:2]
    psi, zeta = wavefields[2 : 2 + ndim], wavefields[2 + ndim : sc]
    wfcsc, wfpsc = wavefields[sc : sc + 2]
    psisc, zetasc = wavefields[sc + 2 : sc + 2 + ndim], wavefields[sc + 2 + ndim :]
    a, b, dbdx = pml_profiles[::3], pml_profiles[1::3], pml_profiles[2::3]

    dudx = [
        _stencils.reg_diff1(wfc, d, accuracy, 1 / grid_spacing[d], ndim)
        for d in range(ndim)
    ]
    duscdx = [
        _stencils.reg_diff1(wfcsc, d, accuracy, 1 / grid_spacing[d], ndim)
        for d in range(ndim)
    ]
    tmp = [
        (1 + b[d])
        * _stencils.reg_diff2(wfc, d, accuracy, 1 / grid_spacing[d] ** 2, ndim)
        + dbdx[d] * dudx[d]
        + _stencils.reg_diff1(a[d] * psi[d], d, accuracy, 1 / grid_spacing[d], ndim)
        for d in range(ndim)
    ]
    tmpsc = [
        (1 + b[d])
        * _stencils.reg_diff2(wfcsc, d, accuracy, 1 / grid_spacing[d] ** 2, ndim)
        + dbdx[d] * duscdx[d]
        + _stencils.reg_diff1(a[d] * psisc[d], d, accuracy, 1 / grid_spacing[d], ndim)
        for d in range(ndim)
    ]
    w_sum = torch.zeros_like(tmp[0])
    wsc_sum = torch.zeros_like(tmpsc[0])
    for d in range(ndim):
        w_sum = w_sum + (1 + b[d]) * tmp[d] + a[d] * zeta[d]
        wsc_sum = wsc_sum + (1 + b[d]) * tmpsc[d] + a[d] * zetasc[d]

    return (
        [v**2 * dt * dt * w_sum + 2 * wfc - wfp, wfc]
        + [b[d] * dudx[d] + a[d] * psi[d] for d in range(ndim)]
        + [b[d] * tmp[d] + a[d] * zeta[d] for d in range(ndim)]
        + [
            v**2 * dt * dt * wsc_sum
            + 2 * wfcsc
            - wfpsc
            + 2 * v * scatter * dt * dt * w_sum,
            wfcsc,
        ]
        + [b[d] * duscdx[d] + a[d] * psisc[d] for d in range(ndim)]
        + [b[d] * tmpsc[d] + a[d] * zetasc[d] for d in range(ndim)]
    )


_forward_step_cache = _engine.StepCache(_forward_step)


def _scalar_born_eager(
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
    v, scatter = models[0], models[1]
    sc = 2 + 2 * ctx.ndim
    wf_names, cb_models = scalar_born_wavefield_names(ctx.ndim), {"v": v, "dv": scatter}
    step_fn = _forward_step_cache.resolve(backend)
    grid_spacing, boundary, step_ratio = (
        list(cfg.grid_spacing),
        list(cfg.boundary),
        cfg.step_ratio,
    )

    for step in range(cfg.nt // step_ratio):
        _engine.maybe_invoke_eager_callback(
            ctx, step, wf_names, wfs, cb_models, step_ratio=step_ratio
        )
        for inner in range(step_ratio):
            t = step * step_ratio + inner
            _engine.record_receiver(ctx, 0, t, wfs[0])
            _engine.record_receiver(ctx, 1, t, wfs[sc])
            if ctx.has_boundary:
                wfs[0] = _boundaries.fill_scalar_boundary(wfs[0], boundary, ctx.fd_pad)
                wfs[sc] = _boundaries.fill_scalar_boundary(
                    wfs[sc], boundary, ctx.fd_pad
                )
            wfs = step_fn(
                v, scatter, grid_spacing, cfg.dt, cfg.accuracy, pml_profiles, wfs
            )
            wfs[0] = _engine.inject_source(ctx, 0, t, wfs[0])
            wfs[sc] = _engine.inject_source(ctx, 1, t, wfs[sc])

    return _engine.finalize_eager_outputs(ctx, wfs)


def _run_scalar_born(
    front: _engine.FrontEndInputs,
    model_dict: dict[str, Any],
    grid_spacing: Any,
    dt: float,
    opts: dict[str, Any],
) -> PropagatorOutput:
    v = model_dict["v"]
    dv = model_dict["dv"]
    ndim, dims, rwf = (
        front.ndim,
        _engine.dim_names(front.ndim),
        front.resolved_wavefields,
    )
    initial_wavefields = [
        rwf["wavefield_0"],
        rwf["wavefield_m1"],
        *[rwf[f"psi{d}_m1"] for d in dims],
        *[rwf[f"zeta{d}_m1"] for d in dims],
        rwf["wavefield_sc_0"],
        rwf["wavefield_sc_m1"],
        *[rwf[f"psi{d}_sc_m1"] for d in dims],
        *[rwf[f"zeta{d}_sc_m1"] for d in dims],
    ]
    ch = front.channels
    src_amp, src_loc, bg_rec, sc_rec = (
        ch["source_amplitudes"],
        ch["source_locations"],
        ch["bg_receiver_locations"],
        ch["sc_receiver_locations"],
    )
    min_vel, max_model_vel = _engine.velocity_extremes(
        v, front.max_vel, "scalar_born", check_inputs=front.check_inputs
    )
    fd_pad = [opts["accuracy"] // 2] * 2 * ndim
    whole_model = _engine.is_whole_model_domain(
        v,
        [src_loc, bg_rec, sc_rec],
        [
            rwf["wavefield_0"],
            rwf["wavefield_m1"],
            rwf["wavefield_sc_0"],
            rwf["wavefield_sc_m1"],
        ],
        front.origin,
        opts["survey_pad"],
        opts["pml_width"],
        opts["initial_state"],
    )
    setup = _engine.setup_from_opts(
        SPEC,
        front,
        grid_spacing,
        dt,
        opts,
        models=[v, dv],
        model_pad_modes=["replicate", "replicate"],
        model_names=["v", "dv"],
        initial_wavefields=initial_wavefields,
        source_amplitudes_in=[src_amp],
        source_locations_in=[src_loc],
        receiver_locations_in=[bg_rec, sc_rec],
        source_offsets=[None],
        receiver_offsets=[None, None],
        min_nonzero_model_vel=min_vel,
        max_model_vel=max_model_vel,
        fd_pad=fd_pad,
        hicks_whole_model=whole_model,
    )
    if front.check_inputs:
        _engine.warn_born_edge_scatter_migration(
            setup.models[1],
            [fd_pad[face] + setup.pml_width[face] for face in range(2 * ndim)],
            ndim,
            stacklevel=3,
        )
    model_shape = setup.models[0].shape[-ndim:]
    src_i, amp = setup.sources_i[0], setup.source_amplitudes[0]
    v_src = _engine.gather_model_at_sources(
        setup.models[0], src_i, model_shape, setup.n_shots
    )
    dv_src = _engine.gather_model_at_sources(
        setup.models[1], src_i, model_shape, setup.n_shots
    )
    scaled_sources = [
        -amp * v_src**2 * setup.dt**2,
        -2 * amp * v_src * dv_src * setup.dt**2,
    ]
    pml_profiles = _pml.build_pml_profiles(False, setup, fd_pad, model_shape)
    return _engine.finalize_from_opts(
        SPEC,
        front,
        setup,
        dt,
        opts,
        models=setup.models,
        source_amplitudes=scaled_sources,
        sources_i=[src_i, src_i],
        pml_profiles=pml_profiles,
        eager_fn=_scalar_born_eager,
    )


def _pre_validate_scalar_born(opts: dict[str, Any]) -> None:
    if opts["dv"] is None:
        raise DeepwaveValueError(
            "scalar_born: at least one scattering model (dv) must be provided."
        )


@_engine.propagator(
    SPEC,
    required_models=("v",),
    optional_models=("dv",),
    model_docs={
        "v": "Background wavespeed model.",
        "dv": "Velocity perturbation model (required).",
    },
    run_physics=_run_scalar_born,
    pre_validate=_pre_validate_scalar_born,
)
def scalar_born(
    v: torch.Tensor,
    grid_spacing: float | Sequence[float],
    dt: float,
    **options: Unpack[ScalarBornOptions],
) -> PropagatorOutput:
    """Propagate the linearised (Born) scalar wave equation in 1-D, 2-D, or 3-D."""
    raise DeepwaveNotImplementedError  # pragma: no cover


class ScalarBorn(_engine.PropagatorModule):
    """``nn.Module`` wrapper for :func:`scalar_born` wave propagation."""

    _spec = SPEC
    _functional = staticmethod(scalar_born)

    if TYPE_CHECKING:

        def __init__(
            self,
            v: torch.Tensor,
            grid_spacing: float | Sequence[float],
            *,
            dv: torch.Tensor | None = None,
            scatter: torch.Tensor | None = None,
            requires_grad: bool | Sequence[str] | None = None,
            v_requires_grad: bool | None = None,
            dv_requires_grad: bool | None = None,
            scatter_requires_grad: bool | None = None,
            storage: StorageLike = ...,
            storage_mode: StorageMode | None = None,
            storage_path: StoragePath | None = None,
            storage_compression: bool | None = None,
        ) -> None:
            """Initialise the propagator module."""
            ...

        def forward(
            self, dt: float, **options: Unpack[ScalarBornForwardOptions]
        ) -> PropagatorOutput:
            """Run forward propagation."""
            ...

        def __call__(
            self, dt: float, **options: Unpack[ScalarBornForwardOptions]
        ) -> PropagatorOutput:
            """Call :meth:`forward`."""
            ...


from deepwave import _compat as _compat  # noqa: E402

_compat.install_scalar_born_compat(ScalarBorn)
