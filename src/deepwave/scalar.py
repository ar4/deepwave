"""Scalar wave propagation: ``d²u/dt² = v² (∇²u - f)`` (1-D, 2-D, 3-D)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, cast

import torch

from deepwave import _engine
from deepwave._engine.options import ScalarOptions, Unpack
from deepwave._exceptions import DeepwaveNotImplementedError, DeepwaveValueError
from deepwave._physics import boundaries as _boundaries
from deepwave._physics import pml as _pml
from deepwave._physics import stencils as _stencils
from deepwave.types import Callback, CallbackState, PropagatorOutput

if TYPE_CHECKING:
    from deepwave.types import StorageLike, StorageMode, StoragePath


USER_MODEL_NAMES = ("v",)


def scalar_model_names(ndim: int) -> list[str]:
    """Return ordered internal model tensor names for ``ndim``."""
    del ndim
    return ["v"]


def internal_model_grad_flags(
    model_requires_grad: Sequence[bool], ndim: int
) -> list[bool]:
    """Expand user model gradient flags to internal model slots."""
    del ndim
    return [model_requires_grad[0]]


def storage_slot_flags(model_requires_grad: Sequence[bool], ndim: int) -> list[bool]:
    """Return backward storage slot flags for the requested model gradients."""
    return _engine.per_model_slot_flags(
        internal_model_grad_flags(model_requires_grad, ndim)
    )


def user_model_grad_flags(models: Sequence[torch.Tensor], ndim: int) -> list[bool]:
    """Return per-user-model gradient requirement flags."""
    del ndim
    return [models[0].requires_grad]


def scalar_wavefield_names(ndim: int) -> list[str]:
    """Return ordered internal wavefield names for ``ndim``."""
    dims = _engine.dim_names(ndim)
    return (
        ["wavefield_0", "wavefield_m1"]
        + [f"psi{d}_m1" for d in dims]
        + [f"zeta{d}_m1" for d in dims]
    )


def scalar_pml_slab_axes(ndim: int) -> dict[str, int]:
    """Map C-PML memory-variable field names to their spatial damping axis."""
    return {
        f"{p}{d}_m1": i
        for i, d in enumerate(_engine.dim_names(ndim))
        for p in ("psi", "zeta")
    }


def scalar_auxiliary_state_names(ndim: int) -> list[str]:
    """Return public auxiliary-state field names folded into ``AuxiliaryState``."""
    dims = _engine.dim_names(ndim)
    return [f"psi{d}_m1" for d in dims] + [f"zeta{d}_m1" for d in dims]


def scalar_output_names(ndim: int) -> list[str]:
    """Return ordered public ``PropagatorOutput`` field names for ``ndim``."""
    return [
        *_engine.collapse_auxiliary_state_names(
            scalar_wavefield_names(ndim), scalar_auxiliary_state_names(ndim)
        ),
        "receiver_amplitudes",
    ]


def _zero_pml_interiors(
    wavefields: list[torch.Tensor],
    ndim: int,
    fd_pad: int,
    fd_pad_list: list[int],
    pml_width: list[int],
    **_kwargs: Any,
) -> None:
    del fd_pad_list
    for i in range(ndim):
        wavefields[2 + i] = _engine.zero_interior(
            wavefields[2 + i], fd_pad, pml_width, i
        )
        wavefields[2 + ndim + i] = _engine.zero_interior(
            wavefields[2 + ndim + i], fd_pad, pml_width, i
        )


SPEC = _engine.PropagatorSpec(
    name="scalar",
    status="stable",
    source_channels=_engine.scalar_channels,
    receiver_channels=_engine.scalar_channels,
    channel_suffixes=False,
    staggered=False,
    model_names=scalar_model_names,
    wavefield_names=scalar_wavefield_names,
    n_source_types=lambda ndim: 1,
    n_receiver_types=lambda ndim: 1,
    output_names=scalar_output_names,
    auxiliary_state_names=scalar_auxiliary_state_names,
    pml_slab_axes=scalar_pml_slab_axes,
    python_backend_backward_callback=True,
    has_forward_wavefield=True,
    core=_engine.CoreFamily.SCALAR,
    born_spec_name="scalar_born",
    zero_wavefields=_zero_pml_interiors,
)


# ---------------------------------------------------------------------------
# Pure-PyTorch wave equation (exact discrete gradient oracle)
# ---------------------------------------------------------------------------


def _forward_step(
    v: torch.Tensor,
    grid_spacing: list[float],
    dt: float,
    accuracy: int,
    pml_profiles: list[torch.Tensor],
    wavefields: list[torch.Tensor],
) -> list[torch.Tensor]:
    """Advance one internal time step of the scalar wave equation with CPML."""
    ndim = len(grid_spacing)
    wfc, wfp = wavefields[:2]
    psi, zeta = wavefields[2 : 2 + ndim], wavefields[2 + ndim :]
    a, b, dbdx = pml_profiles[::3], pml_profiles[1::3], pml_profiles[2::3]

    dudx = [
        _stencils.reg_diff1(wfc, d, accuracy, 1 / grid_spacing[d], ndim)
        for d in range(ndim)
    ]
    tmp = [
        (1 + b[d])
        * _stencils.reg_diff2(wfc, d, accuracy, 1 / grid_spacing[d] ** 2, ndim)
        + dbdx[d] * dudx[d]
        + _stencils.reg_diff1(a[d] * psi[d], d, accuracy, 1 / grid_spacing[d], ndim)
        for d in range(ndim)
    ]
    w_sum = torch.zeros_like(tmp[0])
    for d in range(ndim):
        w_sum = w_sum + (1 + b[d]) * tmp[d] + a[d] * zeta[d]

    return (
        [v**2 * dt * dt * w_sum + 2 * wfc - wfp, wfc]
        + [b[d] * dudx[d] + a[d] * psi[d] for d in range(ndim)]
        + [b[d] * tmp[d] + a[d] * zeta[d] for d in range(ndim)]
    )


_forward_step_cache = _engine.StepCache(_forward_step)


class _ZeroGradAnchor(torch.autograd.Function):
    """Attach a zero-gradient autograd edge from ``w`` to active graph inputs.

    Used by eager ``backward_callback`` so ``torch.autograd.grad(loss, [v])``
    and ``loss.backward(inputs=[v])`` traverse the ``step=0`` wavefield hook
    even when ``wavefield_0`` does not depend on ``v`` — O(1) in forward,
    immune to ``0 * inf == nan``, and returns ``None`` for anchored extras.
    """

    @staticmethod
    def forward(ctx: Any, w: torch.Tensor, *anchors: torch.Tensor) -> torch.Tensor:
        ctx.n_anchors = len(anchors)
        return w.view_as(w)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        return (grad_out, *((None,) * ctx.n_anchors))


def _scalar_eager(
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
    v = models[0]
    wf_names = scalar_wavefield_names(ctx.ndim)
    cb_models = {"v": v}
    step_fn = _forward_step_cache.resolve(backend)
    grid_spacing, boundary, pml_width = (
        list(cfg.grid_spacing),
        list(cfg.boundary),
        list(cfg.pml_width),
    )
    step_ratio, cb_freq = cfg.step_ratio, int(cfg.callback_frequency)

    def _register_bwd_cb(
        cb_step: int, cur_wfs: list[torch.Tensor], cb: Callback
    ) -> None:
        w_fwd = cur_wfs[0]
        if not w_fwd.requires_grad:
            if not (
                torch.is_grad_enabled()
                and (
                    v.requires_grad
                    or ctx.masked_sources[0][1].requires_grad
                    or any(w.requires_grad for w in cur_wfs)
                )
            ):
                return
            w_fwd = w_fwd.detach().requires_grad_()
            cur_wfs[0] = w_fwd
        fwd_snap = (
            {n: w.detach() for n, w in zip(wf_names, cur_wfs, strict=True)}
            if cfg.backward_callback_needs_forward_wavefield
            else None
        )
        z_shape, z_dtype, z_device = w_fwd.shape, w_fwd.dtype, w_fwd.device

        def _hook(grad: torch.Tensor | None) -> None:
            adj = (
                torch.zeros(z_shape, dtype=z_dtype, device=z_device)
                if grad is None
                else grad
            )
            cb(
                CallbackState(
                    cfg.dt * step_ratio,
                    cb_step,
                    {wf_names[0]: adj},
                    cb_models,
                    {},
                    ctx.fd_pad_list,
                    pml_width,
                    forward_wavefields=fwd_snap,
                    direction="backward",
                    n_steps=cfg.nt // step_ratio,
                    internal_dt=cfg.dt,
                )
            )

        reg_hook: Any = w_fwd.register_hook
        reg_hook(_hook)

    # Anchor step-0 wavefield to all active grad inputs once before the loop so
    # torch.autograd.grad(loss, inputs) and loss.backward(inputs=...) visit the
    # step=0 backward_callback hook even when initial wavefield_0 is a leaf or
    # detached from the requested inputs.
    if cfg.backward_callback is not None and torch.is_grad_enabled():
        active_inputs = [
            t
            for t in (
                v,
                *(s for _, s in ctx.masked_sources),
                *wfs,
            )
            if t.requires_grad
        ]
        if active_inputs:
            wfs[0] = cast(
                "torch.Tensor",
                _engine.apply_autograd(_ZeroGradAnchor, wfs[0], *active_inputs),
            )

    for step in range(cfg.nt // step_ratio):
        if step % cb_freq == 0:
            _engine.maybe_invoke_eager_callback(
                ctx, step, wf_names, wfs, cb_models, step_ratio=step_ratio
            )
            if cfg.backward_callback is not None:
                _register_bwd_cb(step, wfs, cfg.backward_callback)
        for inner in range(step_ratio):
            t = step * step_ratio + inner
            _engine.record_receiver(ctx, 0, t, wfs[0])
            if ctx.has_boundary:
                wfs[0] = _boundaries.fill_scalar_boundary(wfs[0], boundary, ctx.fd_pad)
            wfs = step_fn(v, grid_spacing, cfg.dt, cfg.accuracy, pml_profiles, wfs)
            wfs[0] = _engine.inject_source(ctx, 0, t, wfs[0])

    return _engine.finalize_eager_outputs(ctx, wfs)


def _run_scalar(
    front: _engine.FrontEndInputs,
    model_dict: dict[str, Any],
    grid_spacing: Any,
    dt: float,
    opts: dict[str, Any],
) -> PropagatorOutput:
    v = model_dict["v"]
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
    ]
    src_amp, src_loc, rec_loc = (
        front.channels["source_amplitudes"],
        front.channels["source_locations"],
        front.channels["receiver_locations"],
    )
    min_vel, max_model_vel = _engine.velocity_extremes(
        v, front.max_vel, "scalar", check_inputs=front.check_inputs
    )
    fd_pad = [opts["accuracy"] // 2] * 2 * ndim
    whole_model = _engine.is_whole_model_domain(
        v,
        [src_loc, rec_loc],
        [rwf["wavefield_0"], rwf["wavefield_m1"]],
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
        models=[v],
        model_pad_modes=["replicate"],
        model_names=["v"],
        initial_wavefields=initial_wavefields,
        source_amplitudes_in=[src_amp],
        source_locations_in=[src_loc],
        receiver_locations_in=[rec_loc],
        source_offsets=[None],
        receiver_offsets=[None],
        min_nonzero_model_vel=min_vel,
        max_model_vel=max_model_vel,
        fd_pad=fd_pad,
        hicks_whole_model=whole_model,
    )
    model_shape = setup.models[0].shape[-ndim:]
    v_at_src = _engine.gather_model_at_sources(
        setup.models[0], setup.sources_i[0], model_shape, setup.n_shots
    )
    scaled_sources = [-setup.source_amplitudes[0] * v_at_src**2 * setup.dt**2]
    pml_profiles = _pml.build_pml_profiles(False, setup, fd_pad, model_shape)
    needs_fwd = bool(opts["backward_callback_needs_forward_wavefield"])
    if (
        front.backend_mode is None
        and opts["backward_callback"] is not None
        and needs_fwd
    ):
        if front.storage_policy.mode == "none":
            raise DeepwaveValueError(
                "backward_callback_needs_forward_wavefield=True cannot be used "
                'with storage_mode="none" on the compiled backend because '
                "retaining the forward wavefield requires storage. Use "
                'storage="device", "cpu", or "disk" (or backend="eager").'
            )
        if int(setup.callback_schedule) % setup.model_gradient_sampling_interval != 0:
            raise DeepwaveValueError(
                "backward_callback_needs_forward_wavefield requires callback_frequency "
                "to be divisible by model_gradient_sampling_interval on the compiled "
                "backend."
            )
    return _engine.finalize_from_opts(
        SPEC,
        front,
        setup,
        dt,
        opts,
        models=setup.models,
        source_amplitudes=scaled_sources,
        pml_profiles=pml_profiles,
        eager_fn=_scalar_eager,
        backward_callback_needs_forward_wavefield=needs_fwd,
    )


@_engine.propagator(
    SPEC,
    required_models=("v",),
    model_docs={"v": "Wavespeed model."},
    run_physics=_run_scalar,
)
def scalar(
    v: torch.Tensor,
    grid_spacing: float | Sequence[float],
    dt: float,
    **options: Unpack[ScalarOptions],
) -> PropagatorOutput:
    """Propagate the 1-D, 2-D, or 3-D constant-density scalar wave equation."""
    raise DeepwaveNotImplementedError  # pragma: no cover


class Scalar(_engine.PropagatorModule):
    """``nn.Module`` wrapper for :func:`scalar` wave propagation."""

    _spec = SPEC
    _functional = staticmethod(scalar)

    if TYPE_CHECKING:

        def __init__(
            self,
            v: torch.Tensor,
            grid_spacing: float | Sequence[float],
            *,
            requires_grad: bool | Sequence[str] | None = None,
            v_requires_grad: bool | None = None,
            storage: StorageLike = ...,
            storage_mode: StorageMode | None = None,
            storage_path: StoragePath | None = None,
            storage_compression: bool | None = None,
        ) -> None:
            """Initialise the propagator module."""
            ...

        def forward(
            self, dt: float, **options: Unpack[ScalarOptions]
        ) -> PropagatorOutput:
            """Run forward propagation."""
            ...

        def __call__(
            self, dt: float, **options: Unpack[ScalarOptions]
        ) -> PropagatorOutput:
            """Call :meth:`forward`."""
            ...
