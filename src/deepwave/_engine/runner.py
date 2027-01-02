"""Linear, readable front-end pipeline helpers shared by all 10 propagators.

Each propagator's public function reads cleanly top-to-bottom in four stages:

1. :func:`prepare_front_end` — resolves storage, deprecated keyword aliases,
   channel mappings, boolean masks, shared options, backend mode, initial state,
   and dimensionality.
2. :func:`setup_survey_and_grid` — resolves Hicks location interpolation,
   computes CFL subdivision / grid padding / survey cropping via
   ``setup_propagator``, validates boundary conditions, and resolves callback
   scheduling.
3. Propagator-specific physics right in the propagator module: preparing
   internal constitutive models and scaling source amplitudes.
4. :func:`finalize_and_run` — validates continuation auxiliary state, builds
   :class:`deepwave.RunInfo`, handles :func:`deepwave.plan` pre-flight,
   dispatches compiled or eager execution, downsamples / gathers receivers,
   and wraps the result in :class:`deepwave.PropagatorOutput`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import torch

from deepwave._engine.autograd import dispatch_compiled_propagator
from deepwave._engine.discretise import (
    active_source_amplitudes,
    check_boundary_supported,
    downsample_and_movedim,
    set_boundary,
    warn_bare_zero_width_face,
)
from deepwave._engine.runtime import (
    BackendRequest,
    CallbackSchedule,
    _coerce_backend,
    any_level_requires_grad,
    any_requires_grad,
    execution_stride,
    float_grid_spacing,
    model_batched,
    plan_reached,
    receiver_output_names,
    resolved_backend_name,
    resolved_model_gradient_stride,
)
from deepwave._engine.spec import (
    PropagatorConfig,
    PropagatorSpec,
    boundary_condition_names,
    expand_channel_mappings,
)
from deepwave._engine.state import (
    AuxiliaryState,
    auxiliary_state_of,
    check_auxiliary_state,
    check_continuation_survey_pad_origin,
    inherited_max_vel,
    inherited_pml_freq,
    named_output,
    resolve_initial_state,
    resolved_location_interpolation,
)
from deepwave._engine.survey_prep import (
    apply_location_masks,
    apply_receiver_interpolators,
    check_staggered_velocity_locations,
    hicks_grid,
    resolve_receiver_interpolators,
    resolve_source_interpolators,
    setup_propagator,
)
from deepwave._engine.validation import (
    check_callback_frequency,
    check_inputs_not_vmapped,
    check_material_domain,
    check_models,
    get_ndim,
)
from deepwave._exceptions import DeepwaveValueError
from deepwave._storage import (
    ResolvedStorage,
    resolve_storage_arguments,
    resolved_storage_for_device,
)
from deepwave.types import (
    PropagatorOutput,
    RunInfo,
    StorageLike,
    StorageMode,
    StoragePath,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence


@dataclass
class FrontEndInputs:
    """Resolved non-grid inputs returned by :func:`prepare_front_end`."""

    storage_policy: ResolvedStorage
    channels: dict[str, Any]
    backend_request: BackendRequest
    backend_mode: Literal["eager", "compile"] | None
    supplied_auxiliary_state: AuxiliaryState | None
    pml_freq: float | None
    max_vel: float | None
    max_vel_pinned: bool
    resolved_wavefields: dict[str, torch.Tensor | None]
    origin: Sequence[int] | None
    ndim: int
    checked_model_names: tuple[str, ...] = ()
    check_inputs: bool = True


def prepare_front_end(
    spec: PropagatorSpec,
    *,
    models: Sequence[torch.Tensor],
    model_names: Sequence[str],
    channels: dict[str, Any],
    sources: Mapping[str, Any] | None = None,
    receivers: Mapping[str, Any] | None = None,
    bg_receivers: Mapping[str, Any] | None = None,
    storage: StorageLike,
    storage_mode: StorageMode | None,
    storage_path: StoragePath | None,
    storage_compression: bool | None,
    backend: object,
    initial_state: Any = None,
    initial_wavefields_map: Mapping[str, torch.Tensor | None],
    auxiliary_state_names_all: Sequence[str],
    origin: Sequence[int] | None,
    survey_pad: Any,
    pml_freq: float | None,
    max_vel: float | None,
    scalar_wavefields: Sequence[str | torch.Tensor | None],
    z_wavefields: Sequence[str | torch.Tensor | None],
    y_wavefields: Sequence[str | torch.Tensor | None],
    x_wavefields: Sequence[str | torch.Tensor | None],
    location_keys: Sequence[str],
    z_location_keys: Sequence[str] = (),
    y_location_keys: Sequence[str] = (),
    check_model_domain: bool = True,
    check_inputs: bool = True,
) -> FrontEndInputs:
    """Resolve storage, channels, masks, backend, initial state, and ``ndim``."""
    storage_policy = resolve_storage_arguments(
        storage, storage_mode, storage_path, storage_compression
    )
    resolved_channels: dict[str, Any] = {**channels}
    expand_channel_mappings(
        spec,
        resolved_channels,
        sources=sources,
        receivers=receivers,
        bg_receivers=bg_receivers,
    )
    apply_location_masks(spec, resolved_channels)

    check_models(
        list(models),
        list(model_names),
        spec.name,
        check_domain=False,
    )
    backend_request = _coerce_backend(backend)

    supplied_aux = auxiliary_state_of(initial_state)
    resolved_pml_freq = inherited_pml_freq(pml_freq, supplied_aux)
    resolved_max_vel = inherited_max_vel(max_vel, supplied_aux)
    resolved_wf, resolved_origin = resolve_initial_state(
        initial_state,
        {**initial_wavefields_map},
        origin=origin,
        survey_pad=survey_pad,
        ignore=receiver_output_names(spec),
        auxiliary_state_names=list(auxiliary_state_names_all),
        propagator=spec.name,
    )

    from deepwave._exceptions import DeepwaveTypeError

    for key in location_keys:
        loc_val = resolved_channels.get(key)
        if loc_val is not None and not isinstance(loc_val, torch.Tensor):
            get_locs = getattr(loc_val, "get_locations", None)
            if not callable(get_locs):
                raise DeepwaveTypeError(
                    f"{key} must be of type torch.Tensor, "
                    f"but found {type(loc_val).__name__}"
                )
    location_tensors = [resolved_channels.get(k) for k in location_keys]
    z_locations = [resolved_channels.get(k) for k in z_location_keys]
    y_locations = [resolved_channels.get(k) for k in y_location_keys]
    check_inputs_not_vmapped(*location_tensors)
    min_ndim, max_ndim = min(spec.ndims), max(spec.ndims)
    for m_name, m_val in zip(model_names, models, strict=True):
        if m_val.ndim == 0 or m_val.ndim < min_ndim or m_val.ndim > max_ndim + 1:
            supported = " or ".join(f"{d}-D" for d in spec.ndims)
            extra = (
                f"requires at least {min_ndim} spatial dimensions "
                if m_val.ndim < min_ndim
                else ""
            )
            raise DeepwaveValueError(
                f"{spec.name}: {m_name} {extra}(expected a {supported} model "
                f"or batched [{max_ndim + 1}-D max], got {m_val.ndim}-D)."
            )
    ndim = get_ndim(
        list(models),
        [resolved_wf.get(k) if isinstance(k, str) else k for k in scalar_wavefields],
        list(location_tensors),
        [resolved_wf.get(k) if isinstance(k, str) else k for k in z_wavefields],
        [resolved_wf.get(k) if isinstance(k, str) else k for k in y_wavefields],
        [resolved_wf.get(k) if isinstance(k, str) else k for k in x_wavefields],
    )
    if ndim not in spec.ndims:
        supported = " or ".join(f"{d}-D" for d in spec.ndims)
        min_ndim = min(spec.ndims)
        extra = (
            f"requires at least {min_ndim} spatial dimensions "
            if ndim < min_ndim
            else ""
        )
        raise DeepwaveValueError(
            f"{spec.name}: {extra}(expected a {supported} model, got {ndim}-D)."
        )
    if ndim < 3 and any(loc is not None for loc in z_locations):
        raise DeepwaveValueError(
            f"{spec.name}: the propagation was determined to be "
            f"{ndim}d, so locations related to the z dimension should not be provided."
        )
    if ndim < 2 and any(loc is not None for loc in y_locations):
        raise DeepwaveValueError(
            f"{spec.name}: the propagation was determined to be "
            f"{ndim}d, so locations related to the y dimension should not be provided."
        )
    if check_model_domain and check_inputs and spec.name != "elastic_vti":
        check_material_domain(
            dict(zip(model_names, models, strict=True)), spec.name, ndim=ndim
        )

    return FrontEndInputs(
        storage_policy=storage_policy,
        channels=resolved_channels,
        backend_request=backend_request,
        backend_mode=backend_request.mode,
        supplied_auxiliary_state=supplied_aux,
        pml_freq=resolved_pml_freq,
        max_vel=resolved_max_vel,
        max_vel_pinned=resolved_max_vel is not None,
        resolved_wavefields=resolved_wf,
        origin=resolved_origin,
        ndim=ndim,
        checked_model_names=(
            tuple(model_names) if (check_model_domain and check_inputs) else ()
        ),
        check_inputs=check_inputs,
    )


@dataclass
class SurveySetup:
    """Resolved grid, cropped/padded tensors, Hicks stencils, and boundary info."""

    models: list[torch.Tensor]
    source_amplitudes: list[torch.Tensor]
    wavefields: list[torch.Tensor]
    sources_i: list[torch.Tensor]
    receivers_i: list[torch.Tensor]
    receiver_interpolators: list[Any]
    location_interpolation_used: str
    grid_spacing: list[float]
    dt: float
    nt: int
    n_shots: int
    step_ratio: int
    model_gradient_sampling_interval: int
    accuracy: int
    pml_width: list[int]
    pml_freq: float
    max_vel: float
    freq_taper_frac: float
    time_pad_frac: float
    time_taper: bool
    device: torch.device
    dtype: torch.dtype
    resolved_courant_number: float
    survey_origin: list[int]
    survey_extent: list[int]
    boundary_codes: list[int]
    boundary_names: tuple[str, ...]
    callback_schedule: int
    user_models_requiring_grad: tuple[str, ...] = ()


def setup_survey_and_grid(
    spec: PropagatorSpec,
    front: FrontEndInputs,
    *,
    models: Sequence[torch.Tensor],
    model_pad_modes: Sequence[str],
    model_names: Sequence[str],
    initial_wavefields: Sequence[torch.Tensor | None],
    source_amplitudes_in: Sequence[torch.Tensor | None],
    source_locations_in: Sequence[Any],
    receiver_locations_in: Sequence[Any],
    source_offsets: Sequence[list[float] | None],
    receiver_offsets: Sequence[list[float] | None],
    min_nonzero_model_vel: float,
    max_model_vel: float,
    grid_spacing: Any,
    dt: float,
    accuracy: int,
    fd_pad: list[int],
    pml_width: Any,
    boundary: Any,
    courant_number: float | None,
    survey_pad: Any,
    nt: int | None,
    model_gradient_sampling_interval: int,
    freq_taper_frac: float,
    time_pad_frac: float,
    time_taper: bool,
    location_interpolation: Literal["auto", "hicks", "none"],
    location_interpolation_halfwidth: int,
    callback_frequency: int,
    initial_state: Any = None,
    staggered_velocity_offset: int | None = None,
    duplicate_sources: bool = False,
    check_boundary: bool = True,
    warn_zero_width_face: bool = True,
    hicks_whole_model: bool = False,
    q_n_mechanisms: int = 1,
    is_mpml: bool = False,
    is_pm: bool = False,
    has_callbacks: bool = False,
) -> SurveySetup:
    """Resolve Hicks interpolation, ``setup_propagator``, and boundary codes."""
    ndim = front.ndim
    ref = models[0]
    loc_interp_used = resolved_location_interpolation(
        location_interpolation,
        [list(source_locations_in), list(receiver_locations_in)],
        [list(source_offsets), list(receiver_offsets)],
        check_inputs=front.check_inputs,
    )
    pml_infer_amps = active_source_amplitudes(
        list(source_amplitudes_in), list(source_locations_in)
    )
    hgrid = hicks_grid(
        boundary,
        [*source_locations_in, *receiver_locations_in],
        ref,
        spec.name,
        whole_model=hicks_whole_model,
    )
    src_amps_list, src_locs_list = resolve_source_interpolators(
        list(source_locations_in),
        list(source_amplitudes_in),
        list(source_offsets),
        location_interpolation,
        location_interpolation_halfwidth,
        ref.dtype,
        hgrid,
    )
    rec_interps, rec_locs_list = resolve_receiver_interpolators(
        list(receiver_locations_in),
        list(receiver_offsets),
        location_interpolation,
        location_interpolation_halfwidth,
        ref.dtype,
        hgrid,
    )

    if staggered_velocity_offset is not None and front.check_inputs:
        if spec.is_born:
            half_r = len(rec_locs_list) // 2
            bg_r = rec_locs_list[:half_r]
            sc_r = rec_locs_list[half_r:]
            check_staggered_velocity_locations(
                spec.name,
                ref.shape[-ndim:],
                [
                    (src_locs_list, "source"),
                    (bg_r, "bg_receiver"),
                    (sc_r, "sc_receiver"),
                ],
                velocity_offset=staggered_velocity_offset,
            )
            rec_locs_list = bg_r + sc_r
        else:
            check_staggered_velocity_locations(
                spec.name,
                ref.shape[-ndim:],
                [(src_locs_list, "source"), (rec_locs_list, "receiver")],
                velocity_offset=staggered_velocity_offset,
            )

    if duplicate_sources:
        src_amps_list = src_amps_list + src_amps_list
        src_locs_list = src_locs_list + src_locs_list

    aux_in = front.supplied_auxiliary_state
    from_recorded_state = isinstance(initial_state, PropagatorOutput) or (
        aux_in is not None and aux_in.shape is not None
    )
    aux_check_tensors = (
        tuple(aux_in._tensors.values())  # noqa: SLF001
        if aux_in is not None
        else ()
    )
    (
        out_models,
        out_src_amps,
        out_wfs,
        sources_i,
        receivers_i,
        out_grid_spacing,
        out_dt,
        out_nt,
        n_shots,
        step_ratio,
        out_mgsi,
        out_accuracy,
        out_pml_width,
        out_pml_freq,
        out_max_vel,
        out_ftf,
        out_tpf,
        out_tt,
        device,
        dtype,
        resolved_cfl,
        survey_origin,
        survey_extent,
    ) = setup_propagator(
        list(models),
        list(model_pad_modes),
        list(model_names),
        grid_spacing,
        dt,
        src_amps_list,
        src_locs_list,
        rec_locs_list,
        accuracy,
        fd_pad,
        pml_width,
        front.pml_freq,
        front.max_vel,
        min_nonzero_model_vel,
        max_model_vel,
        survey_pad,
        list(initial_wavefields),
        front.origin,
        nt,
        model_gradient_sampling_interval,
        freq_taper_frac,
        time_pad_frac,
        time_taper,
        ndim,
        courant_number=courant_number,
        staggered=spec.staggered,
        storage=front.storage_policy,
        propagator_name=spec.name,
        pml_inference_amplitudes=pml_infer_amps,
        q_n_mechanisms=q_n_mechanisms,
        models_already_checked=(
            spec.name != "elastic_vti"
            and list(model_names) == list(front.checked_model_names)
        ),
        check_inputs=front.check_inputs,
        is_mpml=is_mpml,
        is_pm=is_pm,
        has_callbacks=has_callbacks,
        from_recorded_state=from_recorded_state,
        aux_tensors=aux_check_tensors,
    )

    boundary_codes = set_boundary(boundary, out_pml_width, ndim)
    if check_boundary:
        check_boundary_supported(boundary_codes, out_accuracy, ndim, spec.name)
    pad_half = out_accuracy // 2
    min_axis = pad_half + 1 if spec.staggered else pad_half
    for d in range(ndim):
        m_d = survey_extent[d] + out_pml_width[2 * d] + out_pml_width[2 * d + 1]
        if spec.staggered and m_d < 2:
            raise DeepwaveValueError(
                f"{spec.name}: simulation axis {d} has {m_d} physical+PML "
                f"cell (extent={survey_extent[d]}, pml_width="
                f"{out_pml_width[2 * d : 2 * d + 2]}); staggered-grid "
                "propagators require at least 2 cells along every axis."
            )
        if (boundary_codes[2 * d] != 0 or boundary_codes[2 * d + 1] != 0) and (
            m_d < min_axis
        ):
            raise DeepwaveValueError(
                f"{spec.name}: simulation axis {d} has {m_d} physical+PML "
                f"cells (extent={survey_extent[d]}, pml_width="
                f"{out_pml_width[2 * d : 2 * d + 2]}); non-PML boundary on "
                f"accuracy={out_accuracy} requires at least {min_axis} cells."
            )
    if warn_zero_width_face:
        warn_bare_zero_width_face(boundary, out_pml_width, ndim, spec.name)
    boundary_names = boundary_condition_names(boundary_codes)
    check_continuation_survey_pad_origin(initial_state, survey_pad, survey_origin)
    check_callback_frequency(callback_frequency)
    cb_schedule = CallbackSchedule(callback_frequency, step_ratio)

    return SurveySetup(
        models=out_models,
        source_amplitudes=out_src_amps,
        wavefields=out_wfs,
        sources_i=sources_i,
        receivers_i=receivers_i,
        receiver_interpolators=rec_interps,
        location_interpolation_used=loc_interp_used,
        grid_spacing=out_grid_spacing,
        dt=out_dt,
        nt=out_nt,
        n_shots=n_shots,
        step_ratio=step_ratio,
        model_gradient_sampling_interval=out_mgsi,
        accuracy=out_accuracy,
        pml_width=out_pml_width,
        pml_freq=out_pml_freq,
        max_vel=out_max_vel,
        freq_taper_frac=out_ftf,
        time_pad_frac=out_tpf,
        time_taper=out_tt,
        device=device,
        dtype=dtype,
        resolved_courant_number=resolved_cfl,
        survey_origin=survey_origin,
        survey_extent=survey_extent,
        boundary_codes=boundary_codes,
        boundary_names=boundary_names,
        callback_schedule=cb_schedule,
        user_models_requiring_grad=tuple(
            n
            for n, m in zip(model_names, models, strict=True)
            if any_level_requires_grad(m)
        ),
    )


def finalize_and_run(
    spec: PropagatorSpec,
    front: FrontEndInputs,
    setup: SurveySetup,
    *,
    models: list[torch.Tensor],
    source_amplitudes: list[torch.Tensor],
    pml_profiles: list[torch.Tensor],
    eager_fn: Callable[..., tuple[torch.Tensor, ...]],
    user_dt: float,
    requested_mgsi: int,
    forward_callback: Any,
    backward_callback: Any,
    check_output_finite: bool,
    sources_i: list[torch.Tensor] | None = None,
    receivers_i: list[torch.Tensor] | None = None,
    wavefields: list[torch.Tensor] | None = None,
    extra_models: Sequence[torch.Tensor] = (),
    backend_mode_override: Literal["eager", "compile"] | None = None,
    mpml_fraction: float = 0.0,
    surface_method: Literal["ivm", "pm"] = "ivm",
    pm_c_batched: bool | None = None,
    q_freq: float | None = None,
    q_n_mechanisms: int = 1,
    q_band: tuple[float, float] | None = None,
    backward_callback_needs_forward_wavefield: bool = False,
    output_names_override: Sequence[str] | None = None,
    state_names_override: Sequence[str] | None = None,
    fold_names_override: Sequence[str] | None = None,
    model_batched_override: tuple[bool, ...] | None = None,
    postprocess_outputs: (
        Callable[[list[torch.Tensor]], list[torch.Tensor]] | None
    ) = None,
) -> PropagatorOutput:
    """Validate aux state, build ``RunInfo``, run backend, and wrap outputs."""
    ndim = front.ndim
    eff_sources_i = setup.sources_i if sources_i is None else sources_i
    eff_receivers_i = setup.receivers_i if receivers_i is None else receivers_i
    eff_wavefields = setup.wavefields if wavefields is None else wavefields
    eff_backend_mode = (
        front.backend_mode if backend_mode_override is None else backend_mode_override
    )

    check_auxiliary_state(
        front.supplied_auxiliary_state,
        spec,
        ndim,
        setup.accuracy,
        setup.pml_width,
        setup.boundary_names,
        setup.pml_freq,
        inputs_require_grad=any_requires_grad(
            models, source_amplitudes, eff_wavefields
        ),
        wavefields=eff_wavefields,
        max_vel=setup.max_vel,
        internal_dt=setup.dt,
        grid_spacing=setup.grid_spacing,
        mpml=mpml_fraction > 0.0,
        mpml_fraction=mpml_fraction,
        surface_method=surface_method,
        q_freq=q_freq,
        n_mechanisms=q_n_mechanisms,
        q_band=q_band,
        fold_names=fold_names_override,
    )

    policy = front.storage_policy
    run_info = RunInfo(
        step_ratio=setup.step_ratio,
        model_gradient_sampling_interval=requested_mgsi,
        model_gradient_stride=resolved_model_gradient_stride(
            models,
            eff_backend_mode,
            setup.step_ratio,
            setup.model_gradient_sampling_interval,
        ),
        dt=user_dt,
        grid_spacing=tuple(float(s) for s in setup.grid_spacing),
        accuracy=setup.accuracy,
        boundary=setup.boundary_names,
        mpml_fraction=mpml_fraction,
        surface_method=surface_method,
        q_freq=None if q_freq is None else float(q_freq),
        q_n_mechanisms=q_n_mechanisms,
        q_band=None if q_band is None else (float(q_band[0]), float(q_band[1])),
        internal_dt=setup.dt,
        courant_number=setup.resolved_courant_number,
        nt=setup.nt // setup.step_ratio,
        pml_width=tuple(setup.pml_width),
        pml_freq=setup.pml_freq,
        origin=tuple(setup.survey_origin),
        extent=tuple(setup.survey_extent),
        backend=resolved_backend_name(eff_backend_mode),
        backward_backend=resolved_backend_name(eff_backend_mode),
        max_vel=setup.max_vel,
        ndim=ndim,
        dtype=setup.dtype,
        device=setup.device,
        model_batched=(
            tuple(model_batched(models, ndim))
            if model_batched_override is None
            else model_batched_override
        ),
        location_interpolation_used=setup.location_interpolation_used,
        storage=resolved_storage_for_device(policy, setup.device),
        lossy_compression_used=(policy.lossy_compression and policy.mode != "none"),
    )

    plan_reached(
        spec,
        ndim,
        run_info,
        models,
        policy.mode,
        names=output_names_override,
        state_names=state_names_override,
        fold_names=fold_names_override,
        python_backend=eff_backend_mode,
        storage_compression=policy.lossy_compression,
        has_backward_callback=backward_callback is not None,
        storage_dtype=policy.dtype,
    )

    stride = execution_stride(
        eff_backend_mode, setup.step_ratio, setup.model_gradient_sampling_interval
    )
    cfg = PropagatorConfig(
        spec_name=spec.name,
        grid_spacing=tuple(float_grid_spacing(setup.grid_spacing)),
        dt=float(setup.dt),
        nt=int(setup.nt),
        step_ratio=int(stride),
        accuracy=int(setup.accuracy),
        pml_width=tuple(int(w) for w in setup.pml_width),
        boundary=tuple(int(c) for c in setup.boundary_codes),
        n_shots=int(setup.n_shots),
        storage_mode=policy.mode,
        storage_path=policy.path,
        storage_compression=policy.lossy_compression,
        storage_dtype=policy.dtype,
        mpml=mpml_fraction > 0.0,
        n_mechanisms=q_n_mechanisms,
        max_vel_pinned=front.max_vel_pinned,
        surface_method=surface_method,
        pm_c_batched=pm_c_batched,
        forward_callback=forward_callback,
        backward_callback=backward_callback,
        callback_frequency=setup.callback_schedule,
        backward_callback_needs_forward_wavefield=(
            backward_callback_needs_forward_wavefield
        ),
        user_models_requiring_grad=setup.user_models_requiring_grad,
    )

    if eff_backend_mode is not None:
        raw_out = eager_fn(
            cfg,
            pml_profiles,
            models,
            source_amplitudes,
            eff_sources_i,
            eff_receivers_i,
            eff_wavefields,
            extra_models=extra_models,
            backend=eff_backend_mode,
        )
        # Preserve autograd parity with the compiled backend whenever an eager
        # floating-point output lacks requires_grad (for example nt == 0,
        # n_shots == 0, or nt == 1 on staggered propagators where receivers
        # record the zero initial wavefield before the first update): compiled
        # outputs come from torch.autograd.Function.apply and therefore carry
        # requires_grad whenever any differentiable input does. Using a
        # 0-element slice sum produces an exact 0.0 scalar without Inf*0 -> NaN.
        if torch.is_grad_enabled() and any(
            isinstance(o, torch.Tensor)
            and o.is_floating_point()
            and not o.requires_grad
            for o in raw_out
        ):
            grad_inputs = [
                t
                for t in (
                    *models,
                    *source_amplitudes,
                    *eff_wavefields,
                    *extra_models,
                )
                if isinstance(t, torch.Tensor) and t.requires_grad
            ]
            if grad_inputs:
                zero_link = grad_inputs[0].reshape(-1)[:0].sum()
                for gi in grad_inputs[1:]:
                    zero_link = zero_link + gi.reshape(-1)[:0].sum().to(zero_link.dtype)
                raw_out = tuple(
                    o + zero_link.to(o.dtype)
                    if (
                        isinstance(o, torch.Tensor)
                        and o.is_floating_point()
                        and not o.requires_grad
                    )
                    else o
                    for o in raw_out
                )
    else:
        raw_out = dispatch_compiled_propagator(
            cfg,
            pml_profiles,
            *models,
            *source_amplitudes,
            *eff_sources_i,
            *eff_receivers_i,
            *eff_wavefields,
            *extra_models,
        )

    outputs = list(raw_out)
    n_rec = spec.n_receiver_types(ndim)
    rec_start = len(outputs) - n_rec
    for i in range(rec_start, len(outputs)):
        outputs[i] = downsample_and_movedim(
            outputs[i],
            setup.step_ratio,
            setup.freq_taper_frac,
            setup.time_pad_frac,
            setup.time_taper,
        )
    apply_receiver_interpolators(outputs, setup.receiver_interpolators, rec_start)
    if postprocess_outputs is not None:
        outputs = postprocess_outputs(outputs)

    slab_axes: tuple[tuple[str, int, int, int, int], ...] | None = None
    if eff_backend_mode is None:
        from deepwave._engine.storage_plan import plan_pml_slabs

        pml_slab = plan_pml_slabs(
            spec,
            ndim,
            tuple(int(s) for s in models[0].shape[-ndim:]),
            setup.accuracy,
            setup.pml_width,
            is_mpml=mpml_fraction > 0.0,
            has_callbacks=(
                forward_callback is not None or backward_callback is not None
            ),
        )
        if pml_slab is not None:
            slab_axes = pml_slab.public_slab_axes(spec, q_n_mechanisms)

    return named_output(
        spec,
        ndim,
        outputs,
        info=run_info,
        accuracy=setup.accuracy,
        boundary=setup.boundary_names,
        mpml=mpml_fraction > 0.0,
        check_output_finite=check_output_finite,
        n_mechanisms=q_n_mechanisms,
        names=output_names_override,
        state_names=state_names_override,
        fold_names=fold_names_override,
        slab_axes=slab_axes,
    )
