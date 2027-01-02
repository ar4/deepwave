"""Survey geometry extraction, model/wavefield padding, masks, and unit converters."""

import contextlib
from collections import abc
from typing import TYPE_CHECKING, Any, NamedTuple, Optional, cast

import torch

from deepwave._engine.discretise import (
    _BOUNDARY_NAME_TO_CODE,
    _DEFAULT_COURANT_NUMBER,
    BC_FREE,
    BC_PERIODIC,
    BC_PML,
    _critical_courant_number,
    _InferredPmlFreq,
    cfl_condition_n,
    check_points_per_wavelength,
    fit_source_amplitudes_to_nt,
    normalize_boundary,
    set_accuracy,
    set_freq_taper_frac,
    set_grid_spacing,
    set_max_vel,
    set_model_gradient_sampling_interval,
    set_nt,
    set_pml_freq,
    set_pml_width,
    set_time_pad_frac,
    upsample,
    warn_bare_zero_width_face,
)
from deepwave._engine.memory import _storage_preflight
from deepwave._engine.state import auxiliary_state_of
from deepwave._engine.validation import (
    IGNORE_LOCATION,
    _concrete_ndim,
    _torch_is_compiling,
    broadcast_shapes,
    check_model_dtype,
    check_models,
    check_strict_float,
    compiler_disable,
    in_functorch_or_fwd_ad,
    is_current_stream_capturing,
    is_finite_float,
    is_inside_vmap,
    masked_sqrt,
    reciprocal_vacuum_safe,
    unpack_dual,
    values_readable,
)
from deepwave._exceptions import (
    DeepwaveRuntimeError,
    DeepwaveTypeError,
    DeepwaveValueError,
    warn_at_user_call,
)
from deepwave._storage import ResolvedStorage
from deepwave.types import ON_NODE_TOLERANCE, Accuracy, LocationsLike

if TYPE_CHECKING:
    import deepwave
    from deepwave._engine.spec import PropagatorSpec

_LocationArg = LocationsLike | None
_HICKS_IMAGE_PROPAGATORS = frozenset({"scalar", "scalar_born"})
_NON_SPATIAL_CHANNELS_FIRST = frozenset({"acoustic", "acoustic_born", "viscoacoustic"})
_NON_SPATIAL_CHANNEL_ORDER: dict[str, tuple[str, ...]] = {
    "acoustic_vti": ("sigma_h", "sigma_v"),
}


def mask_locations(locations: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(safe_locations, valid_mask)`` replacing ``IGNORE_LOCATION`` with 0."""
    mask = locations != IGNORE_LOCATION
    return torch.where(mask, locations, torch.zeros_like(locations)), mask


def _mask_amplitudes(amplitudes: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if amplitudes.numel() == 0:
        return torch.zeros_like(amplitudes)
    return torch.where(mask.unsqueeze(0), amplitudes, torch.zeros_like(amplitudes))


mask_source_amplitudes = _mask_amplitudes
mask_receiver_amplitudes = _mask_amplitudes


def velocity_component_offsets(ndim: int) -> list[list[float]]:
    """Per-axis half-cell staggered velocity offsets ordered slowest to fastest."""
    return [[0.5 if i == d else 0.0 for i in range(ndim)] for d in range(ndim)]


def _resolve_channel_interpolators(
    locations: abc.Sequence[_LocationArg],
    offsets: abc.Sequence[list[float] | None],
    location_interpolation: str,
    location_interpolation_halfwidth: int,
    dtype: torch.dtype,
    grid: Optional["HicksGrid"],
    *,
    kind: str,
    group_prefix: str,
) -> tuple[
    list[Optional["deepwave._location_interpolation.Hicks"]],
    list[torch.Tensor | None],
]:
    """Shared interpolator resolution for source and receiver channel groups."""
    import deepwave._location_interpolation as _li

    names = _location_group_names(
        group_prefix,
        len(locations),
        None if grid is None else grid.propagator,
        None if grid is None else len(grid.model_shape),
        kind,
    )
    interps: list[deepwave._location_interpolation.Hicks | None] = []
    grid_locs: list[torch.Tensor | None] = []
    for loc, off, name in zip(locations, offsets, names, strict=True):
        interp = _li._resolve_interpolator(  # noqa: SLF001
            loc,
            location_interpolation,
            location_interpolation_halfwidth,
            offset=off,
            dtype=dtype,
            kind=kind,
            grid=grid,
            name=name,
        )
        interps.append(interp)
        grid_locs.append(_li._grid_locations(loc, interp, offset=off))  # noqa: SLF001
    return interps, grid_locs


def resolve_source_interpolators(
    source_locations: abc.Sequence[_LocationArg],
    source_amplitudes: abc.Sequence[torch.Tensor | None],
    offsets: abc.Sequence[list[float] | None],
    location_interpolation: str,
    location_interpolation_halfwidth: int,
    dtype: torch.dtype,
    grid: Optional["HicksGrid"] = None,
) -> tuple[list[torch.Tensor | None], list[torch.Tensor | None]]:
    """Resolve off-grid source interpolators into spread amplitudes and grid locs."""
    interps, grid_locs = _resolve_channel_interpolators(
        source_locations,
        offsets,
        location_interpolation,
        location_interpolation_halfwidth,
        dtype,
        grid,
        kind="source",
        group_prefix="source_locations",
    )
    new_amps = [
        interp.source(amp) if interp is not None and amp is not None else amp
        for interp, amp in zip(interps, source_amplitudes, strict=True)
    ]
    return new_amps, grid_locs


def resolve_receiver_interpolators(
    receiver_locations: abc.Sequence[_LocationArg],
    offsets: abc.Sequence[list[float] | None],
    location_interpolation: str,
    location_interpolation_halfwidth: int,
    dtype: torch.dtype,
    grid: Optional["HicksGrid"] = None,
) -> tuple[
    list[Optional["deepwave._location_interpolation.Hicks"]],
    list[torch.Tensor | None],
]:
    """Resolve off-grid receiver interpolators and integer grid locations."""
    return _resolve_channel_interpolators(
        receiver_locations,
        offsets,
        location_interpolation,
        location_interpolation_halfwidth,
        dtype,
        grid,
        kind="receiver",
        group_prefix="receiver_locations",
    )


def apply_receiver_interpolators(
    outputs: list[torch.Tensor],
    interpolators: list[Optional["deepwave._location_interpolation.Hicks"]],
    start: int,
) -> None:
    """Gather off-grid receiver data back to original coordinates in place."""
    for i, interp in enumerate(interpolators):
        if interp is not None:
            outputs[start + i] = interp.receiver(outputs[start + i])


def gather_model_at_sources(
    model: torch.Tensor,
    locations: torch.Tensor,
    model_shape: abc.Sequence[int],
    n_shots: int,
) -> torch.Tensor:
    """Gather model values at flattened per-shot source indices."""
    flat_size = 1
    for s in model_shape:
        flat_size *= s
    masked, valid = mask_locations(locations)
    batch_dim = 1 if model.ndim == len(model_shape) else model.shape[0]
    gathered = (
        model.reshape(batch_dim, flat_size).expand(n_shots, flat_size).gather(1, masked)
    )
    return torch.where(valid, gathered, torch.zeros_like(gathered))


def _harmonic_mean_4pt_bound(
    mu: torch.Tensor, d1: int, d2: int, ndim: int
) -> torch.Tensor:
    """4-corner harmonic mean preserving replicate-padded high-face edges."""
    from deepwave._physics.elastic_ops import _harmonic_mean_4pt

    tiny = torch.finfo(mu.dtype).tiny
    # Replicate-pad the high end of (d1, d2) by 1 cell so edge shear moduli match
    # the replicate-padded grid used by prepare_elastic_parameters, then trim the
    # trailing dummy pad cell that _harmonic_mean_4pt appends.
    ax1, ax2 = mu.ndim - ndim + d1, mu.ndim - ndim + d2
    n1, n2 = mu.size(ax1), mu.size(ax2)
    padded = torch.cat([mu, mu.narrow(ax1, n1 - 1, 1)], dim=ax1)
    padded = torch.cat([padded, padded.narrow(ax2, n2 - 1, 1)], dim=ax2)
    hm = _harmonic_mean_4pt(padded, tiny, d1, d2, ndim)
    return hm.narrow(ax1, 0, n1).narrow(ax2, 0, n2)


def _stability_speed_bound(
    propagator_name: str | None,
    models: abc.Sequence[torch.Tensor],
    accuracy: int,
    grid_spacing: list[float],
    ndims: int,
    max_model_vel: float,
    courant_number: float | None,
    *,
    is_pm: bool = False,
) -> float:
    if propagator_name in ("acoustic", "acoustic_born") and all(
        values_readable(m) for m in models[:2]
    ):
        from deepwave._physics.stencils import pressure_stability_speed

        return pressure_stability_speed(
            models[0],
            models[1],
            cast("Accuracy", accuracy),
            grid_spacing,
            courant_number,
        )
    if propagator_name in ("elastic", "elastic_born") and all(
        values_readable(m) for m in models[:3]
    ):
        from deepwave._physics.stencils import elastic_stability_speed

        lamb, mu, buoyancy = (m.detach().to(torch.float64) for m in models[:3])
        bound = lamb + 2 * mu + (ndims - 1) * lamb.abs()
        pairs = (
            [(0, 1), (0, 2), (1, 2)] if ndims == 3 else ([(0, 1)] if ndims == 2 else [])
        )
        shear = [
            (d1, d2, _harmonic_mean_4pt_bound(mu, d1, d2, ndims)) for d1, d2 in pairs
        ]
        return elastic_stability_speed(
            bound,
            buoyancy,
            cast("Accuracy", accuracy),
            max_model_vel,
            courant_number,
            models[:3],
            grid_spacing=grid_spacing,
            shear_stiffnesses=shear,
            pm_mu=mu if is_pm else None,
        )
    if propagator_name in ("elastic_vti", "acoustic_vti") and all(
        values_readable(m) for m in models
    ):
        from deepwave._physics.stencils import elastic_stability_speed

        c11, c13, c33 = (m.detach().to(torch.float64) for m in models[:3])
        if propagator_name == "elastic_vti":
            c55 = models[3].detach().to(torch.float64)
            buoyancy = models[-1].detach().to(torch.float64)
            c66 = models[4].detach().to(torch.float64) if ndims == 3 else c55
            horiz = c11 + (ndims - 2) * (c11 - 2 * c66).abs() + c13.abs()
            bound = torch.maximum(horiz, c33 + (ndims - 1) * c13.abs())
            shear = (
                [
                    (0, 1, _harmonic_mean_4pt_bound(c55, 0, 1, 3)),
                    (0, 2, _harmonic_mean_4pt_bound(c55, 0, 2, 3)),
                    (1, 2, _harmonic_mean_4pt_bound(c66, 1, 2, 3)),
                ]
                if ndims == 3
                else [(0, 1, _harmonic_mean_4pt_bound(c55, 0, 1, 2))]
            )
        else:
            buoyancy = models[3].detach().to(torch.float64)
            bound = torch.maximum(
                (ndims - 1) * c11 + c13.abs(), c33 + (ndims - 1) * c13.abs()
            )
            shear = []
        return elastic_stability_speed(
            bound,
            buoyancy,
            cast("Accuracy", accuracy),
            max_model_vel,
            courant_number,
            models,
            grid_spacing=grid_spacing,
            shear_stiffnesses=shear,
        )
    return max_model_vel


def setup_propagator(
    models: abc.Sequence[torch.Tensor],
    model_pad_modes: abc.Sequence[str],
    model_names: abc.Sequence[str],
    grid_spacing: float | abc.Sequence[float],
    dt: float,
    source_amplitudes: abc.Sequence[torch.Tensor | None],
    source_locations: abc.Sequence[torch.Tensor | None],
    receiver_locations: abc.Sequence[torch.Tensor | None],
    accuracy: int,
    fd_pad: abc.Sequence[int],
    pml_width: int | abc.Sequence[int],
    pml_freq: float | None,
    max_vel: float | None,
    min_nonzero_model_vel: float,
    max_model_vel: float,
    survey_pad: int | abc.Sequence[int | None] | None,
    wavefields: abc.Sequence[torch.Tensor | None],
    origin: abc.Sequence[int] | None,
    nt: int | None,
    model_gradient_sampling_interval: int,
    freq_taper_frac: float,
    time_pad_frac: float,
    time_taper: bool,
    ndims: int,
    courant_number: float | None = None,
    staggered: bool = False,
    storage: ResolvedStorage | None = None,
    propagator_name: str | None = None,
    q_n_mechanisms: int = 1,
    pml_inference_amplitudes: abc.Sequence[torch.Tensor | None] | None = None,
    models_already_checked: bool = False,
    check_inputs: bool = True,
    is_mpml: bool = False,
    is_pm: bool = False,
    has_callbacks: bool = False,
    from_recorded_state: bool = False,
    aux_tensors: abc.Sequence[torch.Tensor] = (),
) -> tuple[
    list[torch.Tensor],
    list[torch.Tensor],
    list[torch.Tensor],
    list[torch.Tensor],
    list[torch.Tensor],
    list[float],
    float,
    int,
    int,
    int,
    int,
    Accuracy,
    list[int],
    float,
    float,
    float,
    float,
    bool,
    torch.device,
    torch.dtype,
    float,
    list[int],
    list[int],
]:
    """Performs common setup for all propagators.

    This includes input validation, calculation of the internal time step,
    PML setup, and preparation of source and receiver tensors.

    Args:
        models:
            A sequence of PyTorch Tensors representing the model
            parameters (e.g., velocity, density).
        model_pad_modes:
            A sequence of strings specifying the padding mode
            for each model
        model_names:
            A sequence of names, one per entry in `models`, used to identify
            the offending model in error messages (e.g. ``"v"``, ``"rho"``).
        grid_spacing:
            The spacing between grid points in each dimension.
            Can be a single float (for isotropic spacing) or a sequence of
            floats (for anisotropic spacing).
        dt:
            The time step interval.
        source_amplitudes:
            A sequence of optional Tensors, where each torch.Tensor
            contains the amplitudes of the sources for a source type.
        source_locations:
            A sequence of optional Tensors, where each torch.Tensor
            contains the locations of the sources for a source type.
        receiver_locations:
            A sequence of optional Tensors, where each torch.Tensor
            contains the locations of the receivers for receiver type.
        accuracy:
            The finite-difference accuracy order (e.g., 2, 4, 6, 8).
        fd_pad:
            A sequence of integers specifying the padding for finite
            difference stencils in each dimension.
        pml_width:
            The width of the PML (Perfectly Matched Layer) in grid
            cells. Can be a single integer for all edges or an
            integer for each edge.
        pml_freq:
            The dominant frequency for PML absorption. If None, it is
            inferred from the peak of `source_amplitudes`' spectrum, or, if
            there are no source amplitudes, from `dt` (see
            :func:`set_pml_freq`).
        max_vel:
            The maximum velocity to use for CFL condition
            calculation. If None, inferred from `max_model_vel`.
        min_nonzero_model_vel:
            The minimum non-zero velocity in the model.
            Used for warning about points per wavelength.
        max_model_vel:
            The maximum velocity in the model. Used for CFL
            condition calculation.
        survey_pad:
            Optional padding around the survey area. Can be an optional
            int for all edges or an optional int for each edge.
        wavefields:
            A sequence of optional Tensors representing initial
            wavefields.
        origin:
            Optional sequence of integers specifying the origin of the
            survey within the full model.
        nt:
            Optional integer specifying the number of time steps. If None,
            inferred from `source_amplitudes`.
        model_gradient_sampling_interval:
            The interval at which to sample
            the wavefield for model gradient calculation.
        freq_taper_frac:
            The fraction of the frequency spectrum to taper.
        time_pad_frac:
            The fraction of the time axis to pad with zeros.
        time_taper:
            Whether to apply a Hann window in time.
        ndims:
            The number of spatial dimensions of the model.
        courant_number:
            Optional Courant number for the CFL time-step calculation. If
            None (default), the conservative default (0.6) is used. If given,
            it is validated against the critical Courant number for this
            accuracy order and scheme.
        staggered:
            Whether the propagator uses a staggered grid (acoustic, elastic).
            Selects the correct critical Courant number table. Default False.
        storage:
            The call's resolved storage policy, if it has one. Given it, the
            setup makes the run's own estimate of its footprint once the
            timing and the padded shape are known but before the wavefield
            history is allocated, which fills in the size clause of the
            default-disk-directory warning and answers
            :func:`deepwave.plan`. The estimate is skipped when neither
            needs it.
        propagator_name:
            The propagator's name, needed to make that estimate. Without it
            the estimate is skipped.
        q_n_mechanisms:
            The number of GSLS relaxation mechanisms, which sets the wavefield
            count for ``viscoacoustic`` and ``viscoelastic``. Ignored by the
            other families.
        pml_inference_amplitudes:
            Active caller-rate source records before spatial interpolation.
            Used only for automatic PML-frequency inference.
        models_already_checked:
            When ``True``, skip redundant model type/shape/dtype validation
            already performed by the front end.
        check_inputs:
            When ``False``, skip data-dependent host-synchronising input checks
            (location bounds/uniqueness and model domain checks).
        is_mpml:
            Whether multiaxial PML cross-damping is active (disables compact
            per-axis C-PML slabs in preflight footprint estimates).
        is_pm:
            Whether the ``"pm"`` free-surface formulation is active (affects
            backward storage slot sizing in preflight estimates).
        has_callbacks:
            Whether forward or backward callbacks are attached (disables
            compact per-axis C-PML slabs in preflight estimates).
        from_recorded_state:
            Whether ``wavefields`` came from a recorded ``PropagatorOutput`` or
            ``AuxiliaryState`` carrying its simulation-domain shape.
        aux_tensors:
            Raw ``AuxiliaryState`` tensors to include in the batched finiteness
            check when ``check_inputs`` is ``True``.

    Returns:
        Tuple:

            - models_out: Processed model Tensors.
            - source_amplitudes_out: Processed source amplitude Tensors.
            - wavefields_out: Processed wavefield Tensors.
            - source_locations_out: Processed source location Tensors.
            - receiver_locations_out: Processed receiver location Tensors.
            - grid_spacing: Processed grid spacing.
            - dt: Internal time step.
            - nt: Number of time steps.
            - n_batch: Batch size.
            - step_ratio: Ratio between user dt and internal dt.
            - model_gradient_sampling_interval: Model gradient sampling interval.
            - accuracy: Finite difference accuracy.
            - pml_width: PML width.
            - pml_freq: PML frequency.
            - max_vel: Maximum velocity.
            - freq_taper_frac: Frequency taper fraction.
            - time_pad_frac: Time padding fraction.
            - time_taper: Time taper flag.
            - device: PyTorch device.
            - dtype: PyTorch data type.
            - resolved_courant_number: The Courant number actually targeted
              (``courant_number`` if given, else the conservative default).
            - survey_origin: The resolved survey origin (one entry per
              dimension) within the full model.
            - survey_extent: The extracted survey region's shape (one entry
              per dimension), before FD/PML padding is added.

    Raises:
        TypeError: If any input is of an incorrect type.
        ValueError: If any input has an invalid value.
        RuntimeError: If there are inconsistencies between inputs.

    """
    if not models_already_checked:
        check_models(
            models, model_names, propagator_name, ndim=ndims, check_domain=check_inputs
        )
    check_model_dtype(models)
    if (
        check_inputs
        and not _torch_is_compiling()
        and not (models_already_checked and propagator_name != "elastic_vti")
    ):
        for name, model in zip(model_names, models, strict=True):
            if (name == "q" and propagator_name == "viscoacoustic") or (
                name in ("q_k", "q_s") and propagator_name == "viscoelastic"
            ):
                continue
            if not values_readable(model):
                continue
            n_nonfinite = int((~torch.isfinite(model)).sum())
            if n_nonfinite:
                raise DeepwaveValueError(
                    f"{name} contains {n_nonfinite} non-finite "
                    f"value{'s' if n_nonfinite != 1 else ''} (NaN or Inf) out of "
                    f"{model.numel()} elements."
                )
    device, dtype = models[0].device, models[0].dtype
    check_source_amplitudes_locations_match(
        source_amplitudes, source_locations, propagator_name, ndims
    )
    n_batch = get_n_batch(source_locations, wavefields)
    grid_spacing = set_grid_spacing(grid_spacing, ndims, propagator_name)
    accuracy = set_accuracy(accuracy)
    for axis, size in enumerate(models[0].shape[-ndims:]):
        if size < accuracy // 2:
            raise DeepwaveValueError(
                f"{propagator_name or 'propagator'}: model axis {axis} has "
                f"{size} cells; accuracy={accuracy} requires at least "
                f"{accuracy // 2} cells per spatial axis."
            )
    if courant_number is not None:
        courant_number = check_strict_float(
            courant_number, "courant_number", positive=True
        )
        max_c = _critical_courant_number(accuracy, staggered)
        if courant_number > max_c:
            raise DeepwaveValueError(
                f"courant_number {courant_number} exceeds the critical Courant "
                f"number {max_c} for this accuracy order and "
                "scheme; the propagation would be unstable. Choose a "
                "courant_number at or below the critical value (see "
                "docs/discretisation.rst)."
            )
    dt = check_strict_float(dt, "dt")
    if not ((_torch_is_compiling() or not check_inputs) and max_vel is not None):
        max_model_vel = _stability_speed_bound(
            propagator_name,
            models,
            accuracy,
            grid_spacing,
            ndims,
            max_model_vel,
            courant_number,
            is_pm=is_pm,
        )
    max_vel = set_max_vel(max_vel, max_model_vel)
    user_dt = dt
    dt, step_ratio = cfl_condition_n(
        grid_spacing, dt, max_vel, courant_number=courant_number
    )
    if step_ratio > 100_000:
        prefix = f"{propagator_name}: " if propagator_name else ""
        raise DeepwaveValueError(
            f"{prefix}required CFL substepping ratio step_ratio={step_ratio} "
            "exceeds the maximum supported ratio (100000). Substantially reduce "
            "dt, increase courant_number, or check grid_spacing / velocity / Q "
            "for a units or scale error."
        )
    resolved_c = _DEFAULT_COURANT_NUMBER if courant_number is None else courant_number
    pml_width = set_pml_width(pml_width, ndims)
    internal_nt = set_nt(nt, source_amplitudes, step_ratio)
    if nt is not None:
        source_amplitudes = fit_source_amplitudes_to_nt(source_amplitudes, nt)
        if pml_inference_amplitudes is not None:
            pml_inference_amplitudes = fit_source_amplitudes_to_nt(
                pml_inference_amplitudes, nt
            )
    nt = internal_nt
    model_gradient_sampling_interval = set_model_gradient_sampling_interval(
        model_gradient_sampling_interval,
        user_nt=nt // step_ratio,
        model_requires_grad=torch.is_grad_enabled()
        and any(m.requires_grad for m in models),
    )
    freq_taper_frac = set_freq_taper_frac(freq_taper_frac)
    time_pad_frac = set_time_pad_frac(time_pad_frac)
    source_amplitudes_out = set_source_amplitudes(
        source_amplitudes,
        n_batch,
        nt,
        step_ratio,
        freq_taper_frac,
        time_pad_frac,
        time_taper,
        device,
        dtype,
        source_locations=source_locations,
    )
    pml_freq_inferred = pml_freq is None or isinstance(pml_freq, _InferredPmlFreq)
    pml_freq = set_pml_freq(
        pml_freq,
        dt,
        source_amplitudes
        if pml_inference_amplitudes is None
        else pml_inference_amplitudes,
        user_dt,
        propagator_name,
    )
    if check_inputs:
        check_points_per_wavelength(
            min_nonzero_model_vel, pml_freq, grid_spacing, inferred=pml_freq_inferred
        )
    models_out, src_locs_out, rec_locs_out, wfs_out, extents = extract_survey(
        models,
        source_locations,
        receiver_locations,
        wavefields,
        survey_pad,
        origin,
        fd_pad,
        pml_width,
        model_pad_modes,
        n_batch,
        ndims,
        device,
        dtype,
        propagator_name,
        check_inputs=check_inputs,
        from_recorded_state=from_recorded_state,
    )
    if check_inputs and not _torch_is_compiling():
        # Batched single-sync upfront finiteness check on active (post-mask)
        # source amplitudes, initial wavefields, and auxiliary_state tensors so
        # non-finite inputs raise DeepwaveValueError immediately rather than
        # misreporting solver divergence (or silently passing at nt=0).
        check_items: list[tuple[str, torch.Tensor]] = []
        for idx, t in enumerate(source_amplitudes_out):
            if t.numel() > 0 and values_readable(t):
                check_items.append((f"source_amplitudes[{idx}]", t))
        for idx, t in enumerate(wfs_out):
            if t.numel() > 0 and values_readable(t):
                check_items.append((f"initial_wavefield[{idx}]", t))
        for idx, t in enumerate(aux_tensors):
            if t.numel() > 0 and values_readable(t):
                check_items.append((f"auxiliary_state[{idx}]", t))
        if check_items:
            all_finite = bool(
                torch.stack([torch.isfinite(t).all() for _, t in check_items])
                .all()
                .item()
            )
            if not all_finite:
                prefix = f"{propagator_name}: " if propagator_name else ""
                for label, t in check_items:
                    if not bool(torch.isfinite(t).all().item()):
                        raise DeepwaveValueError(
                            f"{prefix}{label} must contain only finite values "
                            "(found NaN or Inf)."
                        )
    survey_origin = [e[0] for e in extents]
    survey_extent = [e[1] - e[0] for e in extents]
    if not torch.is_grad_enabled():
        in_transform = any(
            is_inside_vmap(t) or unpack_dual(t).tangent is not None
            for t in (*models_out, *source_amplitudes_out, *wfs_out)
        )
        if not in_transform:
            models = [m.detach() for m in models]
            models_out = [m.detach() for m in models_out]
            source_amplitudes_out = [s.detach() for s in source_amplitudes_out]
            wfs_out = [w.detach() for w in wfs_out]
    _storage_preflight(
        storage,
        propagator_name,
        models,
        model_names,
        models_out,
        ndims,
        n_batch,
        nt // step_ratio,
        model_gradient_sampling_interval,
        dtype,
        device,
        q_n_mechanisms,
        accuracy,
        pml_width,
        is_mpml=is_mpml,
        is_pm=is_pm,
        has_callbacks=has_callbacks,
    )
    return (
        models_out,
        source_amplitudes_out,
        wfs_out,
        src_locs_out,
        rec_locs_out,
        grid_spacing,
        dt,
        nt,
        n_batch,
        step_ratio,
        model_gradient_sampling_interval,
        accuracy,
        pml_width,
        pml_freq,
        max_vel,
        freq_taper_frac,
        time_pad_frac,
        time_taper,
        device,
        dtype,
        resolved_c,
        survey_origin,
        survey_extent,
    )


def get_n_batch(
    source_locations: abc.Sequence[torch.Tensor | None],
    wavefields: abc.Sequence[torch.Tensor | None],
) -> int:
    """Return batch size from the first non-None location or wavefield tensor."""
    for tensor in (*source_locations, *wavefields):
        if tensor is not None:
            if not isinstance(tensor, torch.Tensor):
                raise DeepwaveTypeError(
                    f"Expected a torch.Tensor, but got {type(tensor).__name__}"
                )
            return tensor.shape[0]
    raise DeepwaveRuntimeError(
        "At least one input source_locations or wavefield must be non-None."
    )


class HicksGrid(NamedTuple):
    """What an automatically built ``Hicks`` needs to know about the grid.

    Built once per propagator call by :func:`hicks_grid` and handed to the
    interpolator resolution, which uses it for three things: to fold an
    interpolation window back off a face whose image it can reproduce, to
    refuse (rather than silently truncate) a window that crosses a face whose
    image it cannot, and to report an out-of-bounds location in the
    coordinates the caller wrote rather than in the expanded window indices
    the backend ends up with.

    Attributes:
        model_shape: The spatial shape of the model, in cells.
        free: Per face, whether to fold the window as a free surface.
        rigid: Per face, whether to fold the window as a rigid surface.
        blocked: ``(face, boundary name, reason)`` for each face that is
            neither absorbing nor foldable, so a window crossing it has to be
            refused; the reason is a clause naming why, for the message.
        propagator: The calling propagator's name, for messages.

    """

    model_shape: tuple[int, ...]
    free: tuple[bool, ...]
    rigid: tuple[bool, ...]
    blocked: tuple[tuple[int, str, str], ...]
    propagator: str


def _locations_ndim(locations: abc.Sequence[_LocationArg]) -> int | None:
    for loc in locations:
        if isinstance(loc, torch.Tensor):
            if loc.ndim == 3:
                return _concrete_ndim(loc.shape[2])
        elif loc is not None:
            own = getattr(loc, "locations", None)
            if isinstance(own, torch.Tensor) and own.ndim == 3:
                return _concrete_ndim(own.shape[2])
    return None


def is_whole_model_domain(
    model: torch.Tensor,
    locations: abc.Sequence[_LocationArg],
    wavefields: abc.Sequence[torch.Tensor | None],
    origin: abc.Sequence[int] | None,
    survey_pad: int | abc.Sequence[int | None] | None,
    pml_width: int | abc.Sequence[int],
    initial_state: Any = None,
) -> bool:
    """Return True if the call propagates the full uncropped ``model``."""
    if survey_pad is not None:
        return False
    if origin is not None:
        try:
            if any(o != 0 for o in origin):
                return False
        except TypeError:
            return False
    ndim = _locations_ndim(locations)
    if ndim is None or ndim > model.ndim:
        return False
    model_shape = tuple(model.shape[-ndim:])
    try:
        pw = set_pml_width(pml_width, ndim)
    except (TypeError, ValueError, RuntimeError):
        return False
    expected = tuple(model_shape[d] + pw[2 * d] + pw[2 * d + 1] for d in range(ndim))
    if initial_state is not None:
        fp = auxiliary_state_of(initial_state)
        if fp is not None:
            if fp.origin is not None and any(o != 0 for o in fp.origin):
                return False
            if fp.shape is not None and tuple(fp.shape[1:]) != expected:
                return False
    return all(
        w is None or (w.ndim == ndim + 1 and tuple(w.shape[1:]) == expected)
        for w in wavefields
    )


def hicks_grid(
    boundary: str | abc.Sequence[str] | None,
    locations: abc.Sequence[_LocationArg],
    model: torch.Tensor,
    propagator: str,
    *,
    whole_model: bool = False,
) -> HicksGrid | None:
    """Resolve what interpolation must do at each face of the model.

    ``boundary`` is read leniently here, because this runs before
    :func:`set_boundary` validates it: anything malformed (a wrong length, an
    unrecognised name) yields ``None`` for the *faces*, leaving that function
    to raise the one authoritative error for it a few lines later. The model
    shape is still reported, because an out-of-bounds coordinate is worth
    naming whatever the boundary says.

    Args:
        boundary: The caller's ``boundary`` argument, unvalidated.
        locations: Every source and receiver location argument of the call,
            used only to read the number of spatial dimensions.
        model: Any of the call's model Tensors, for the spatial shape.
        propagator: The calling propagator's name.
        whole_model: Whether the region that will be propagated is the whole
            model, so that the faces named by ``boundary`` really are the
            faces of ``model``. A call that extracts a sub-region
            (``survey_pad``, ``origin``, or an initial wavefield that sets
            the extents) puts them somewhere this function cannot see, so it
            folds nothing and refuses instead.

    Returns:
        The resolved grid, or ``None`` if the number of spatial dimensions
        cannot be read from ``locations`` (no locations were given, so
        nothing will be interpolated).

    """
    ndim = _locations_ndim(locations)
    if ndim is None or ndim > model.ndim:
        return None
    model_shape = (
        tuple(model.shape[-ndim:])
        if _torch_is_compiling()
        else tuple(int(s) for s in model.shape[-ndim:])
    )
    free, rigid = [False] * (2 * ndim), [False] * (2 * ndim)
    blocked: list[tuple[int, str, str]] = []
    if boundary is not None:
        names = normalize_boundary(boundary, ndim)
        if len(names) == 2 * ndim and all(
            isinstance(n, str) and n in _BOUNDARY_NAME_TO_CODE for n in names
        ):
            for face, name in enumerate(names):
                code = _BOUNDARY_NAME_TO_CODE[name]
                if code == BC_PML:
                    continue
                if code == BC_PERIODIC:
                    blocked.append(
                        (face, name, "Hicks interpolation has no periodic wrap")
                    )
                elif propagator not in _HICKS_IMAGE_PROPAGATORS:
                    blocked.append(
                        (
                            face,
                            name,
                            f"the image of a {name!r} face for {propagator}'s "
                            "source and receiver components is not implemented",
                        )
                    )
                elif not whole_model:
                    blocked.append(
                        (
                            face,
                            name,
                            "this call propagates a sub-region of the model "
                            "(survey_pad, origin, or an initial wavefield sets "
                            "its extents), so that face is not at the edge of "
                            "the model these coordinates are measured against",
                        )
                    )
                elif code == BC_FREE:
                    free[face] = True
                else:
                    rigid[face] = True
    return HicksGrid(model_shape, tuple(free), tuple(rigid), tuple(blocked), propagator)


@contextlib.contextmanager
def unchecked_boundary_faces() -> abc.Iterator[None]:
    """Disable ``check_boundary_supported`` temporarily (benchmarks only)."""
    import deepwave._engine.discretise as _disc

    previous = _disc._boundary_faces_unchecked  # noqa: SLF001
    _disc._boundary_faces_unchecked = True  # noqa: SLF001
    try:
        yield
    finally:
        _disc._boundary_faces_unchecked = previous  # noqa: SLF001


def vacuum_faces_from_buoyancy(
    buoyancy: torch.Tensor, pml_width: abc.Sequence[int], ndims: int
) -> list[bool]:
    """Return per-face flags where a zero-width face is entirely vacuum."""
    flags = [False] * (2 * ndims)
    if _torch_is_compiling() or not values_readable(buoyancy):
        return flags
    for face in range(2 * ndims):
        if pml_width[face] != 0:
            continue
        slab = buoyancy.select(-ndims + face // 2, 0 if face % 2 == 0 else -1)
        if slab.numel() > 0 and bool((slab == 0).all()):
            flags[face] = True
    return flags


def warn_zero_width_buoyancy_faces(
    check_inputs: bool,
    boundary: str | abc.Sequence[str] | None,
    pml_width: abc.Sequence[int],
    buoyancy: torch.Tensor,
    ndim: int,
    propagator: str,
) -> None:
    """Warn on bare zero-width PML faces that are not backed by vacuum cells."""
    if not check_inputs:
        return
    warn_bare_zero_width_face(
        boundary,
        pml_width,
        ndim,
        propagator,
        vacuum_faces=vacuum_faces_from_buoyancy(buoyancy, pml_width, ndim),
    )


def check_source_amplitudes_locations_match(
    source_amplitudes: abc.Sequence[torch.Tensor | None],
    source_locations: abc.Sequence[torch.Tensor | None],
    propagator: str | None = None,
    ndims: int | None = None,
) -> None:
    """Validate that source amplitudes and locations are paired and compatible."""
    prefix = f"{propagator}: " if propagator else ""
    if len(source_amplitudes) != len(source_locations):
        raise DeepwaveRuntimeError(
            f"{prefix}the same number of source_amplitudes "
            f"({len(source_amplitudes)}) and source_locations "
            f"({len(source_locations)}) must be provided."
        )
    names = _location_group_names(
        "source_locations", len(source_locations), propagator, ndims, "source"
    )
    suffixes = [
        n.removeprefix("source_locations") if n.startswith("source_locations") else ""
        for n in names
    ]
    for i, (amps, locs) in enumerate(
        zip(source_amplitudes, source_locations, strict=True)
    ):
        if (amps is None) != (locs is None):
            raise unpaired_source_channel_error(propagator, suffixes[i], amps is None)
        if amps is not None and locs is not None:
            if not isinstance(amps, torch.Tensor):
                raise DeepwaveTypeError("source_amplitudes must be a torch.Tensor.")
            if not isinstance(locs, torch.Tensor):
                raise DeepwaveTypeError("source_locations must be a torch.Tensor.")
            if amps.ndim != 3:
                raise DeepwaveRuntimeError(
                    "source amplitudes Tensors should have 3 dimensions, but "
                    f"found one with {amps.ndim}."
                )
            if locs.ndim != 3:
                raise DeepwaveRuntimeError(
                    "source locations Tensors should have 3 dimensions, but "
                    f"found one with {locs.ndim}."
                )
            if amps.shape[1] != locs.shape[1]:
                raise DeepwaveRuntimeError(
                    "Expected source amplitudes and locations to be the same "
                    "size in the n_sources_per_shot dimension, got "
                    f"{amps.shape[1]} and {locs.shape[1]}."
                )


def set_source_amplitudes(
    source_amplitudes: abc.Sequence[torch.Tensor | None],
    n_batch: int,
    nt: int,
    step_ratio: int,
    freq_taper_frac: float,
    time_pad_frac: float,
    time_taper: bool,
    device: torch.device,
    dtype: torch.dtype,
    *,
    source_locations: abc.Sequence[torch.Tensor | None] | None = None,
) -> list[torch.Tensor]:
    """Validate, upsample, and transpose source amplitudes to ``[nt, shot, src]``."""
    result: list[torch.Tensor] = []
    for idx, amps in enumerate(source_amplitudes):
        if amps is None:
            result.append(torch.empty(nt, n_batch, 0, device=device, dtype=dtype))
            continue
        if not isinstance(amps, torch.Tensor):
            raise DeepwaveTypeError("source_amplitudes must be a torch.Tensor.")
        if amps.ndim != 3:
            raise DeepwaveRuntimeError(
                "source amplitudes Tensors should have 3 dimensions, but "
                f"found one with {amps.ndim}."
            )
        if amps.device != device:
            raise DeepwaveRuntimeError(
                "Inconsistent device: Expected all Tensors be on device "
                f"{device}, but found a source amplitudes torch.Tensor on "
                f"device {amps.device}."
            )
        if amps.dtype != dtype:
            raise DeepwaveRuntimeError(
                "Inconsistent dtype: Expected source amplitudes to have "
                f"datatype {dtype}, but found one with dtype {amps.dtype}."
            )
        if amps.shape[0] != n_batch or amps.shape[2] * step_ratio != nt:
            raise DeepwaveRuntimeError(
                f"source_amplitudes has shape {tuple(amps.shape)}, but Deepwave "
                f"expects [shot, source, time] = [{n_batch}, *, {nt // step_ratio}]. "
                "If source_amplitudes is [time, shot, ...] instead of "
                "[shot, ..., time], transpose the first and last axes."
            )
        # Zero ignored/masked source slots via torch.where before upsampling or
        # model-at-source multiplication so NaN/Inf in disabled slots cannot
        # poison FFT resampling or scatter 0 * NaN = NaN into model.grad.
        if (
            source_locations is not None
            and idx < len(source_locations)
            and amps.numel() > 0
        ):
            loc = source_locations[idx]
            if (
                isinstance(loc, torch.Tensor)
                and loc.ndim == 3
                and loc.shape[:2] == amps.shape[:2]
            ):
                valid = ~(loc == IGNORE_LOCATION).all(dim=-1).to(amps.device).unsqueeze(
                    -1
                )
                amps = torch.where(valid, amps, torch.zeros_like(amps))
        up = upsample(
            amps,
            step_ratio=step_ratio,
            freq_taper_frac=freq_taper_frac,
            time_pad_frac=time_pad_frac,
            time_taper=time_taper,
        )
        result.append(torch.movedim(up, -1, 0).contiguous())
    return result


def extract_survey(
    models: abc.Sequence[torch.Tensor],
    source_locations: abc.Sequence[torch.Tensor | None],
    receiver_locations: abc.Sequence[torch.Tensor | None],
    wavefields: abc.Sequence[torch.Tensor | None],
    survey_pad: int | abc.Sequence[int | None] | None,
    origin: abc.Sequence[int] | None,
    fd_pad: abc.Sequence[int],
    pml_width: abc.Sequence[int],
    model_pad_modes: abc.Sequence[str],
    n_batch: int,
    ndims: int,
    device: torch.device,
    dtype: torch.dtype,
    propagator_name: str | None = None,
    check_inputs: bool = True,
    from_recorded_state: bool = False,
) -> tuple[
    list[torch.Tensor],
    list[torch.Tensor],
    list[torch.Tensor],
    list[torch.Tensor],
    list[tuple[int, int]],
]:
    """Extracts a region of the model, pads it and prepares related tensors.

    The region can either be chosen based on `survey_pad` and the
    source and receiver locations, or using `origin` and initial
    wavefields.

    This function extracts the appropriate region of the model and
    adjusts source and receiver locations to be relative to the
    new origin.

    This function performs necessary processing to prepare the models and
    locations. Padding is added to the models, and the locations are adjusted
    appropriately. A batch dimension is added to the models if they don't
    already have one. The device and dtype of all models and locations are
    checked and they are made contiguous. Locations that are None are changed
    to be empty Tensors.

    Args:
        models: A sequence of PyTorch Tensors representing the model
            parameters (e.g., velocity, density).
        source_locations: A sequence of optional Tensors, where each
            torch.Tensor contains the locations of the sources for source type.
        receiver_locations: A sequence of optional Tensors, where each
            torch.Tensor contains the locations of the receivers for a receiver type.
        wavefields: A sequence of optional Tensors representing initial
            wavefields.
        survey_pad: Optional padding around the survey area. Can be an int
            or a sequence of optional ints.
        origin: Optional sequence of integers specifying the origin of the
            survey within the full model.
        fd_pad: A sequence of integers specifying the padding for finite
            difference stencils in each dimension.
        pml_width: The width of the PML (Perfectly Matched Layer) in grid
            cells.
        model_pad_modes: A sequence of strings specifying the padding mode
            for each model.
        n_batch: The batch size.
        ndims: The number of spatial dimensions of the model.
        device: The PyTorch device to which the tensors should be moved.
        dtype: The PyTorch data type to which the tensors should be cast.
        propagator_name: The calling propagator's name, used to name the
            caller's own location arguments in any error raised here. ``None``
            falls back to a positional description.
        check_inputs: When ``False``, skip host-synchronising location bounds
            validation.
        from_recorded_state: Whether ``wavefields`` came from a recorded
            ``PropagatorOutput`` or ``AuxiliaryState`` carrying its
            simulation-domain shape.

    Returns:
        Tuple:

            - models_out: Processed model Tensors.
            - source_locations_out: Processed source location Tensors.
            - receiver_locations_out: Processed receiver location Tensors.
            - wavefields_out: Processed wavefield Tensors.
            - survey_extents: The resolved ``[beginning, end)`` extents (one
              tuple per dimension) of the survey region within the full model.

    """
    if any(not isinstance(m, torch.Tensor) for m in models):
        raise DeepwaveTypeError("Models must be a torch.Tensor.")
    if survey_pad is not None and origin is not None:
        raise DeepwaveRuntimeError("survey_pad and origin cannot both be specified.")
    if origin is not None:
        from deepwave._engine.validation import _is_bool

        if isinstance(origin, (str, bytes)) or not isinstance(origin, abc.Sequence):
            raise DeepwaveTypeError(f"origin must be a sequence of {ndims} integers.")
        if len(origin) != ndims:
            raise DeepwaveRuntimeError(f"origin must be a list of length {ndims}.")
        if any(_is_bool(o) or not isinstance(o, int) for o in origin):
            raise DeepwaveRuntimeError("origin must be a list of integers.")
        if any(o < 0 for o in origin):
            raise DeepwaveRuntimeError("origin coordinates must be non-negative.")
    locations: list[torch.Tensor | None] = [*source_locations, *receiver_locations]
    model_shape = list(models[0].shape[-ndims:])
    if origin is not None and any(
        o >= s for o, s in zip(origin, model_shape, strict=True)
    ):
        raise DeepwaveRuntimeError(
            f"origin {list(origin)} must be strictly less than model shape "
            f"{model_shape} along every dimension."
        )
    loc_names = _location_group_names(
        "source_locations", len(source_locations), propagator_name, ndims, "source"
    ) + _location_group_names(
        "receiver_locations",
        len(receiver_locations),
        propagator_name,
        ndims,
        "receiver",
    )
    if check_inputs:
        check_locations_are_within_model(
            model_shape, locations, loc_names, propagator_name
        )
    pad = [fd + pml for fd, pml in zip(fd_pad, pml_width, strict=True)]
    if survey_pad is None and any(w is not None for w in wavefields):
        extents = get_survey_extents_from_wavefields(
            wavefields,
            origin,
            pml_width,
            model_spatial_shape=model_shape,
            locations=locations if check_inputs else None,
            from_recorded_state=from_recorded_state,
        )
        check_extents_within_model(extents, model_shape)
        if check_inputs:
            check_locations_within_extents(extents, locations)
    else:
        extents = get_survey_extents_from_locations(model_shape, locations, survey_pad)
        check_extents_match_wavefields_shape(extents, wavefields, pml_width)
    return (
        extract_models(models, extents, pad, model_pad_modes, n_batch, device, dtype),
        extract_locations(
            "Source",
            source_locations,
            extents,
            pad,
            n_batch,
            device,
            check_inputs=check_inputs,
        ),
        extract_locations(
            "Receiver",
            receiver_locations,
            extents,
            pad,
            n_batch,
            device,
            check_inputs=check_inputs,
        ),
        prepare_wavefields(wavefields, extents, pml_width, n_batch, device, dtype),
        extents,
    )


def unpaired_source_channel_error(
    propagator: str | None, suffix: str, amplitudes_missing: bool
) -> DeepwaveRuntimeError:
    prefix = f"{propagator}: " if propagator else ""
    given, missing = (
        ("source_locations", "source_amplitudes")
        if amplitudes_missing
        else ("source_amplitudes", "source_locations")
    )
    return DeepwaveRuntimeError(
        f"{prefix}{given}{suffix} was provided but {missing}{suffix} was not "
        "-- the two must be given together, or neither."
    )


def _location_group_names(
    prefix: str,
    n: int,
    propagator: str | None = None,
    ndims: int | None = None,
    kind: str = "source",
) -> list[str]:
    if n <= 1:
        return [prefix]
    if propagator is not None and ndims is not None:
        names = _location_argument_names(propagator, ndims, kind)
        if names is not None and len(names) == n:
            return names
    return [f"{prefix}[{i}]" for i in range(n)]


def _location_argument_names(
    propagator: str, ndims: int, kind: str
) -> list[str] | None:
    try:
        from deepwave.introspection import _resolve_spec

        spec = _resolve_spec(propagator)
        born = spec.has_bg_receivers()
        if kind == "source":
            names = _one_group(spec, propagator, ndims, "source")
            return names * 2 if born else names
        if born:
            return _one_group(spec, propagator, ndims, "bg_receiver") + _one_group(
                spec, propagator, ndims, "sc_receiver"
            )
        return _one_group(spec, propagator, ndims, "receiver")
    except Exception:  # noqa: BLE001
        return None


def _one_group(
    spec: "PropagatorSpec", propagator: str, ndims: int, kind: str
) -> list[str]:
    if kind == "source":
        channels, synthetic, index = (
            list(spec.source_channels(ndims)),
            spec.synthetic_source_channels,
            1,
        )
    else:
        channels, synthetic, index = (
            list(spec.receiver_channels(ndims)),
            spec.synthetic_receiver_channels,
            0,
        )
    channels = [c for c in channels if c not in synthetic]
    spatial = [ax for ax in ("z", "y", "x") if ax in channels]
    other = [c for c in channels if c not in spatial]
    override = _NON_SPATIAL_CHANNEL_ORDER.get(propagator)
    if override is not None:
        other = [c for c in override if c in other] + [
            c for c in other if c not in override
        ]
    ordered = (
        other + spatial
        if propagator in _NON_SPATIAL_CHANNELS_FIRST
        else spatial + other
    )
    return [spec.channel_kwargs(kind, ch)[index] for ch in ordered]


def _apply_one_location_mask(
    propagator: str,
    locations_name: str,
    locations: Any,
    mask_name: str,
    mask: torch.Tensor,
) -> torch.Tensor:
    if locations is None:
        raise DeepwaveValueError(
            f"{propagator}: {mask_name} was given without {locations_name}. A "
            "mask selects which of that component's points are active, so "
            "there must be points for it to select from."
        )
    if not isinstance(locations, torch.Tensor):
        raise DeepwaveValueError(
            f"{propagator}: {mask_name} cannot be combined with a "
            f"deepwave.Hicks object passed as {locations_name}. A Hicks "
            "object carries its own already-resolved points; disable points "
            "inside it by setting all of their coordinates to "
            "deepwave.IGNORE_LOCATION in the locations it was built from."
        )
    locs: torch.Tensor = locations
    if not isinstance(mask, torch.Tensor):
        raise DeepwaveTypeError(
            f"{propagator}: {mask_name} must be a bool torch.Tensor, got "
            f"{type(mask).__name__}."
        )
    if mask.dtype is not torch.bool:
        raise DeepwaveValueError(
            f"{propagator}: {mask_name} must have dtype torch.bool (True = "
            f"active), but has dtype {mask.dtype}."
        )
    if mask.device != locs.device:
        raise DeepwaveRuntimeError(
            f"{propagator}: {mask_name} is on device {mask.device}, but "
            f"{locations_name} is on device {locs.device}."
        )
    if tuple(mask.shape) != tuple(locs.shape[:-1]):
        raise DeepwaveValueError(
            f"{propagator}: {mask_name} has shape {tuple(mask.shape)}, which "
            f"does not match the leading dimensions of {locations_name}, "
            f"shape {tuple(locs.shape)}. A mask must be "
            f"[shot, point] = {tuple(locs.shape[:-1])}."
        )
    if locs.dtype in (torch.uint8, torch.int8, torch.int16):
        locs = locs.to(torch.int64)
    elif locs.dtype not in (
        torch.int32,
        torch.int64,
        torch.float32,
        torch.float64,
    ):
        raise DeepwaveTypeError(
            f"{propagator}: {locations_name} with dtype {locs.dtype} is "
            f"not supported with {mask_name}; use float32, float64, or int64."
        )
    sentinel_rows = (locs == IGNORE_LOCATION).any(dim=-1)
    if _torch_is_compiling():
        masked = locs.masked_fill(~mask.unsqueeze(-1), IGNORE_LOCATION)
        return torch.where(
            sentinel_rows.unsqueeze(-1), torch.full_like(masked, -1), masked
        )
    if bool(sentinel_rows.any()):
        count = int(sentinel_rows.sum())
        raise DeepwaveValueError(
            f"{propagator}: both a mask ({mask_name}) and the "
            f"deepwave.IGNORE_LOCATION sentinel (in {locations_name}) were "
            "given for the same component. Use one or the other: the mask is "
            "the modern spelling ([shot, point] bool, True = active) and the "
            f"sentinel is the original. {count} rows contain the sentinel."
        )
    return locs.masked_fill(~mask.unsqueeze(-1), IGNORE_LOCATION)


def apply_location_masks(spec: "PropagatorSpec", flat: dict[str, Any]) -> None:
    """Fold every ``*_mask`` entry of ``flat`` into its corresponding locations."""
    kinds = ["source", "sc_receiver" if spec.has_bg_receivers() else "receiver"]
    if spec.has_bg_receivers():
        kinds.append("bg_receiver")
    for kind in kinds:
        for ch in spec.all_channels(kind):
            locs_name, mask_name = spec.channel_kwargs(kind, ch)[-2:]
            mask = flat.pop(mask_name, None)
            if mask is not None:
                flat[locs_name] = _apply_one_location_mask(
                    spec.name, locs_name, flat.get(locs_name), mask_name, mask
                )


def _loc_desc(bad_idx: list[int]) -> str:
    if len(bad_idx) >= 2:
        return f"shot {bad_idx[0]}, point {bad_idx[1]}"
    return f"index {bad_idx[0]}" if len(bad_idx) == 1 else "index ()"


def check_locations_are_within_model(
    model_shape: abc.Sequence[int],
    locations: abc.Sequence[torch.Tensor | None],
    names: abc.Sequence[str] | None = None,
    propagator: str | None = None,
) -> None:
    """Checks if all locations are within the bounds of the model.

    The happy path stays a single vectorised reduction (one ``.all()`` per
    location Tensor per dimension, unchanged in kind from the check this
    replaced); the offending index is only looked up -- with further, more
    expensive, data-dependent indexing (``nonzero`` plus a scalar read) --
    once a check has already failed, so this does not add any new
    data-dependent read to the success path. Note that the ``.all()``
    reduction itself is still a data-dependent read: under
    ``torch.compile``/``torch.export`` it is the known, separate,
    pre-existing branch that graph-breaks/raises
    ``GuardOnDataDependentSymNode`` (see ``test_scalar.py``'s
    ``test_torch_export_no_longer_fails_on_velocity_extremes``); fixing that
    is out of scope here.

    The all-or-none ``IGNORE_LOCATION`` check below adds exactly **one** more
    such read per location Tensor (``bool(partial.any())``), on the success
    path, before the per-dimension ones. That is deliberate and accepted: this
    function already performs ``ndim`` of them per Tensor, so it neither
    introduces the graph break/``torch.export`` failure (which the existing
    reads already cause) nor changes its character -- it adds one device
    synchronisation per location Tensor per call alongside the ``ndim`` that
    were already there. There is no cheaper formulation, for the same reason
    the bounds check itself cannot be made static: whether a row mixes the
    sentinel with real coordinates is a property of the values, not the shape.

    This branch is deliberately *not* gated behind
    ``torch.compiler.is_compiling()`` the way some other input-validation
    reads in this module are (see ``mask_locations``,
    ``_validate_location_tensor``). Those are skippable under compilation
    because every consumer downstream re-derives the same safe values
    regardless (e.g. ``mask_locations`` always zeroes ignored entries;
    ``_validate_location_tensor``'s integer check is superseded by an
    unconditional ``.long()`` truncation later). This check is different:
    it is the *only* place that confirms a location coordinate actually
    indexes inside ``model_shape`` before that coordinate is turned into a
    1D offset (``extract_locations``/``_convert_to_1d_and_check_uniqueness``)
    and handed to the C/CUDA backend for direct memory gather/scatter. There
    is no independent bounds check on that path (by design, the backend
    trusts the offsets it is given), so skipping this under
    ``torch.compiler.is_compiling()`` would let an out-of-bounds location
    reach the backend as silent undefined behaviour (out-of-bounds memory
    access) instead of a clear Python exception -- a correctness/memory
    -safety regression, not merely a lost diagnostic. There is also no
    bounded rewrite that keeps the check itself static: the whole point of
    the check is to branch on tensor *values* supplied at run time, and a
    static (shape-only) approximation cannot tell whether those values are
    in bounds. So this data-dependent branch, and the resulting
    ``torch.export`` failure, are retained on purpose.

    Args:
        model_shape: A sequence of integers representing the spatial shape
            of the model.
        locations: A sequence of optional Tensors, where each torch.Tensor
            contains the locations to check. Each Tensor is expected to have
            shape ``[shot, point, len(model_shape)]``.
        names: Optional argument name for each entry of `locations`, used to
            identify which input a failure came from (e.g.
            ``"source_locations"``). Defaults to ``"locations[i]"`` when not
            given, or for entries beyond the end of `names`.
        propagator: The calling propagator's name, which the out-of-bounds
            message begins with, matching the propagator-level staggered
            -location bounds errors raised for the same mistake in the same
            code path. `None` (the shared helpers' own tests,
            ``deepwave.plan``'s probes) omits the prefix.

    Raises:
        deepwave.DeepwaveValueError: If `model_shape` is empty or contains
            non-positive elements. This is also a `ValueError`, so an
            existing ``except ValueError`` still catches it.
        deepwave.DeepwaveRuntimeError: If any location is outside the model
            bounds, or mixes `IGNORE_LOCATION` with real coordinates within
            one point. This is also a `RuntimeError`, so an existing
            ``except RuntimeError`` still catches it.

    """
    if not model_shape:
        raise DeepwaveValueError("model_shape must not be empty.")
    if any(s <= 0 for s in model_shape):
        raise DeepwaveValueError("model_shape elements must be positive.")
    prefix = f"{propagator}: " if propagator else ""
    active: list[tuple[str, torch.Tensor]] = []
    for i, loc in enumerate(locations):
        if loc is None:
            continue
        name = names[i] if names is not None and i < len(names) else f"locations[{i}]"
        if loc.dtype is torch.bool or loc.is_complex():
            raise DeepwaveTypeError(
                f"{prefix}{name} must have integer or real floating-point dtype, "
                f"but got {loc.dtype}."
            )
        if loc.ndim == 0:
            raise DeepwaveValueError(
                f"{prefix}{name} must have 3 dimensions, but got a 0-D tensor."
            )
        if loc.shape[-1] != len(model_shape):
            raise AssertionError(
                f"{name} has {loc.shape[-1]} coordinate columns, but "
                f"the model has {len(model_shape)} spatial dimensions."
            )
        if not _torch_is_compiling():
            active.append((name, loc))
    if not active:
        return

    by_dev: dict[torch.device, list[torch.Tensor]] = {}
    for _, loc in active:
        ign = loc == IGNORE_LOCATION
        checks = by_dev.setdefault(loc.device, [])
        checks.append(~(ign.any(-1) & ~ign.all(-1)).any())
        for d, sz in enumerate(model_shape):
            c = loc[..., d]
            checks.append(((c == IGNORE_LOCATION) | ((c >= 0) & (c < sz))).all())
    if all(bool(torch.stack(cs).all().item()) for cs in by_dev.values()):
        return

    for name, loc in active:
        ign = loc == IGNORE_LOCATION
        partial = ign.any(-1) & ~ign.all(-1)
        if bool(partial.any()):
            bad = partial.nonzero()[0].tolist()
            raise DeepwaveRuntimeError(
                f"{name} mixes deepwave.IGNORE_LOCATION with real coordinates "
                f"within a single point: at {_loc_desc(bad)} the coordinates "
                f"are {loc[tuple(bad)].tolist()}. IGNORE_LOCATION (currently "
                f"{IGNORE_LOCATION}) marks an entire unused source/receiver slot, "
                "so it must be set in every dimension of a point or in none of "
                "them. Set the remaining coordinate(s) of this point to "
                "IGNORE_LOCATION to skip it, or give it a real index."
            )
        for d, sz in enumerate(model_shape):
            c = loc[..., d]
            valid = (c == IGNORE_LOCATION) | ((c >= 0) & (c < sz))
            if bool(valid.all()):
                continue
            bad = (~valid).nonzero()[0].tolist()
            val = c[tuple(bad)].item()
            problem = (
                f"is negative ({val})"
                if val < 0
                else (
                    f"is {val}, but the model has only {sz} cells "
                    f"(valid indices 0 to {sz - 1})"
                )
            )
            raise DeepwaveRuntimeError(
                f"{prefix}{name} is out of bounds: at {_loc_desc(bad)}, dimension "
                f"{d} (of {len(model_shape)}), the coordinate {problem}. "
                "Locations are grid-cell indices, not physical distances -- "
                "if you have coordinates in metres (or another physical "
                "unit), divide by grid_spacing first. Negative indices are "
                "not supported, except the sentinel deepwave.IGNORE_LOCATION "
                f"(currently {IGNORE_LOCATION}), which marks an unused "
                "source/receiver slot."
            )


def check_staggered_velocity_locations(
    propagator_name: str,
    model_shape: abc.Sequence[int],
    location_groups: abc.Sequence[tuple[list[torch.Tensor | None], str]],
    *,
    velocity_offset: int,
) -> None:
    """Reject staggered velocity coordinates on the last cell of their axis."""
    ndim = len(model_shape)
    compiling = _torch_is_compiling()
    for d in range(ndim):
        ax = ("z", "y", "x")[-ndim + d]
        limit = int(model_shape[d]) - 1
        idx = d + velocity_offset
        for locs, kind in location_groups:
            loc = locs[idx]
            if loc is None:
                continue
            c = loc[..., d]
            if compiling:
                bad = (
                    ((c != IGNORE_LOCATION) & (c >= limit)).unsqueeze(-1).expand_as(loc)
                )
                locs[idx] = torch.where(bad, torch.full_like(loc, -1), loc)
            else:
                active = c[c != IGNORE_LOCATION]
                if active.numel() > 0 and active.max() >= limit:
                    raise DeepwaveRuntimeError(
                        f"{propagator_name}: {kind}_locations_{ax} is "
                        f"out of bounds: a {ax} location is staggered "
                        f"half a cell past the node it names, so its "
                        f"{ax} coordinate must be less than {limit}."
                    )


def set_survey_pad(
    survey_pad: int | abc.Sequence[int | None] | None, ndim: int
) -> list[int]:
    """Validate and expand ``survey_pad`` into ``2 * ndim`` ints (``-1`` = edge)."""
    from deepwave._engine.validation import _is_bool

    if ndim <= 0:
        raise DeepwaveRuntimeError("ndim must be positive.")
    if survey_pad is None:
        return [-1] * (2 * ndim)
    if _is_bool(survey_pad):
        raise DeepwaveRuntimeError("survey_pad must be None or a non-negative int.")
    if isinstance(survey_pad, int):
        if survey_pad < 0:
            raise DeepwaveRuntimeError("survey_pad must be non-negative.")
        return [survey_pad] * (2 * ndim)
    if isinstance(survey_pad, (str, bytes)) or not isinstance(survey_pad, abc.Sequence):
        raise DeepwaveTypeError(
            "survey_pad must be None, a non-negative int, or a sequence of "
            f"{2 * ndim} ints/None."
        )
    out: list[int] = []
    for pad in survey_pad:
        if pad is None:
            out.append(-1)
        elif not _is_bool(pad) and isinstance(pad, int) and pad >= 0:
            out.append(pad)
        else:
            raise DeepwaveRuntimeError(
                "survey_pad entries must be None or non-negative ints."
            )
    if len(out) != 2 * ndim:
        raise DeepwaveRuntimeError(
            f"survey_pad must have length 2 * dims in model, but got {len(out)}."
        )
    return out


def get_survey_extents_from_locations(
    model_shape: abc.Sequence[int],
    locations: abc.Sequence[torch.Tensor | None],
    survey_pad: int | abc.Sequence[int | None] | None,
) -> list[tuple[int, int]]:
    """Compute per-axis ``[begin, end)`` survey extents from locations and pad."""
    if not model_shape:
        raise DeepwaveValueError("model_shape must not be empty.")
    if any(s <= 0 for s in model_shape):
        raise DeepwaveValueError("model_shape elements must be positive.")
    ndims = len(model_shape)
    pads = set_survey_pad(survey_pad, ndims)
    return [
        (
            get_survey_extents_one_side(
                pads[2 * d], "left", d, locations, model_shape[d]
            ),
            get_survey_extents_one_side(
                pads[2 * d + 1], "right", d, locations, model_shape[d]
            ),
        )
        for d in range(ndims)
    ]


def get_survey_extents_one_side(
    pad: int,
    side: str,
    dim: int,
    locations: abc.Sequence[torch.Tensor | None],
    shape: int,
) -> int:
    """Compute one side (``'left'`` or ``'right'``) of a survey extent along ``dim``."""
    if pad < 0 or not any(loc is not None for loc in locations):
        return 0 if side == "left" else shape
    extreme = shape if side == "left" else 0
    seen = False
    for loc in locations:
        if loc is None:
            continue
        c = loc[..., dim]
        c = c[c != IGNORE_LOCATION]
        if c.numel() == 0:
            continue
        seen = True
        if c.min() < 0:
            raise DeepwaveRuntimeError("Locations must be >= 0.")
        if c.max() >= shape:
            raise DeepwaveRuntimeError(
                f"Locations must be within model bounds (0 to {shape - 1})."
            )
        if side == "left":
            extreme = min(extreme, int(c.min().item()) - pad)
        else:
            extreme = max(extreme, int(c.max().item()) + pad)
    if not seen:
        return 0 if side == "left" else shape
    if side == "right":
        extreme += 1
    return min(max(extreme, 0), shape)


def padded_spatial_shape(
    extents: abc.Sequence[tuple[int, int]], pml_width: abc.Sequence[int]
) -> list[int]:
    return [
        extents[d][1] - extents[d][0] + pml_width[2 * d] + pml_width[2 * d + 1]
        for d in range(len(extents))
    ]


def model_spatial_shape_of_extents(extents: abc.Sequence[tuple[int, int]]) -> list[int]:
    return [e - b for b, e in extents]


def _initial_wavefield_name(
    index: int, wavefield_names: abc.Sequence[str] | None
) -> str:
    return (
        wavefield_names[index]
        if (wavefield_names is not None and index < len(wavefield_names))
        else f"initial wavefield {index}"
    )


def _check_wavefield_spatial_shape(
    wavefield: torch.Tensor,
    extents: abc.Sequence[tuple[int, int]],
    pml_width: abc.Sequence[int],
    index: int,
    wavefield_names: abc.Sequence[str] | None,
) -> bool:
    actual = list(wavefield.shape[1:])
    padded = padded_spatial_shape(extents, pml_width)
    if actual == padded:
        return False
    model = model_spatial_shape_of_extents(extents)
    if actual == model:
        return True
    name = _initial_wavefield_name(index, wavefield_names)
    region = (
        f"This call propagates the region origin={[e[0] for e in extents]}, "
        f"extent={model}. "
    )
    remedy = (
        "or pass initial_state=out from the previous call (with no "
        "survey_pad or origin), which continues in the region that call "
        "used rather than the one selected here."
    )
    if padded == model:
        raise DeepwaveValueError(
            f"{name} has spatial shape {actual}. {region}For this call the "
            f"accepted shape is {model} (the extracted model region; there "
            f"is no PML on this call for Deepwave to add). Pass that, {remedy}"
        )
    raise DeepwaveValueError(
        f"{name} has spatial shape {actual}. {region}For this call the "
        f"accepted shapes are {padded} (the simulation domain: the extracted "
        "region plus the PML, which is what a previous call returned) or "
        f"{model} (the extracted model region, which Deepwave will pad for "
        f"you). Pass one of those, {remedy}"
    )


def _extents_are_valid(
    extents: abc.Sequence[tuple[int, int]],
    model_spatial_shape: abc.Sequence[int],
    locations: abc.Sequence[torch.Tensor | None] | None,
) -> bool:
    for (b, e), sz in zip(extents, model_spatial_shape, strict=True):
        if b < 0 or sz < e:
            return False
    if locations is not None and not _torch_is_compiling():
        try:
            check_locations_within_extents(extents, locations)
        except DeepwaveRuntimeError:
            return False
    return True


def get_survey_extents_from_wavefields(
    wavefields: abc.Sequence[torch.Tensor | None],
    origin: abc.Sequence[int] | None,
    pml_width: abc.Sequence[int],
    *,
    model_spatial_shape: abc.Sequence[int] | None = None,
    locations: abc.Sequence[torch.Tensor | None] | None = None,
    from_recorded_state: bool = False,
) -> list[tuple[int, int]]:
    """Determine survey extents from provided initial wavefields and ``origin``."""
    if not isinstance(pml_width, abc.Sequence):
        raise DeepwaveRuntimeError("pml_width must be an abc.Sequence")
    ndims = len(pml_width) // 2
    if origin is not None:
        from deepwave._engine.validation import _is_bool

        if isinstance(origin, (str, bytes)) or not isinstance(origin, abc.Sequence):
            raise DeepwaveTypeError(f"origin must be a sequence of {ndims} integers.")
        if len(origin) != ndims:
            raise DeepwaveRuntimeError(f"origin must be a list of length {ndims}.")
        if any(_is_bool(o) or not isinstance(o, int) for o in origin):
            raise DeepwaveRuntimeError("origin must be a list of integers.")
        if any(o < 0 for o in origin):
            raise DeepwaveRuntimeError("origin coordinates must be non-negative.")
    if any(w < 0 for w in pml_width):
        raise DeepwaveRuntimeError("pml_width must be non-negative.")

    for wf in wavefields:
        if wf is None:
            continue
        if wf.ndim != ndims + 1:
            raise DeepwaveRuntimeError(
                f"wavefields must have {ndims + 1} dimensions (batch + spatial)."
            )
        spatial = list(wf.shape[1:])
        origins = [0 if origin is None else origin[d] for d in range(ndims)]
        padded_ext: list[tuple[int, int]] = []
        neg_dim: int | None = None
        for d in range(ndims):
            sz = spatial[d] - pml_width[2 * d] - pml_width[2 * d + 1]
            if sz <= 0:
                neg_dim = d
                break
            padded_ext.append((origins[d], origins[d] + sz))
        model_ext = [(origins[d], origins[d] + spatial[d]) for d in range(ndims)]
        padded_ok = neg_dim is None and (
            model_spatial_shape is None
            or _extents_are_valid(padded_ext, model_spatial_shape, locations)
        )
        model_ok = model_spatial_shape is not None and _extents_are_valid(
            model_ext, model_spatial_shape, locations
        )
        if padded_ok:
            extents = padded_ext
        elif model_ok:
            extents = model_ext
        elif neg_dim is not None:
            raise DeepwaveRuntimeError(
                "A calculated survey extent was negative, which probably "
                "means that a provided wavefield has the wrong shape. "
                "Did you forget to add PML padding? The wavefield has "
                f"length {spatial[neg_dim]}, and the "
                f"PML widths are {pml_width[neg_dim * 2]}, "
                f"{pml_width[neg_dim * 2 + 1]} in the dimension."
            )
        else:
            extents = padded_ext

        ambiguous = (
            not from_recorded_state
            and padded_ok
            and model_ok
            and padded_ext != model_ext
        )
        if origin is None or ambiguous:
            parts: list[str] = []
            if origin is None:
                parts.append(
                    "Survey extents were inferred from the wavefield shape "
                    f"to be {extents} because origin was not provided; pass "
                    f"origin explicitly (origin={origins}) if this is "
                    "not what you intended. Initial wavefields given as "
                    "bare tensors carry no record of the region they came "
                    "from, unlike a previous call's output, whose RunInfo "
                    "and auxiliary state both record it: if these came from "
                    "a call that used survey_pad or origin, pass that "
                    "call's output (initial_state=out) where you can, and "
                    "the region is reused with nothing to infer. Where you "
                    "cannot -- a checkpointed loop threads plain tensors, "
                    "so the output object does not survive it -- the "
                    f"explicit origin={origins} above is the remedy."
                )
            if ambiguous:
                whole = [
                    spatial[d] + pml_width[2 * d] + pml_width[2 * d + 1]
                    for d in range(ndims)
                ]
                parts.append(
                    f"The wavefield's spatial shape {spatial} is "
                    "ambiguous: read as a simulation domain (the model "
                    "region plus the PML) it selects survey extents "
                    f"{padded_ext}, and read as the model region for "
                    "Deepwave to pad it selects survey extents "
                    f"{model_ext}. Both fit inside the model and "
                    "contain every source and receiver of this call, so "
                    "the shape alone cannot say which was meant."
                )
                if model_spatial_shape is not None and spatial == list(
                    model_spatial_shape
                ):
                    parts.append("The shape also matches the whole model unpadded.")
                parts.append(
                    "The first (simulation domain) reading is used, because "
                    "it is the one this call has always had. Passing origin "
                    "does not remove this ambiguity, and neither reading is "
                    "silenced by it. If you meant the model region for "
                    "Deepwave to pad, pass a wavefield that includes the PML "
                    f"(spatial shape {whole}); to continue a previous "
                    "call without any shape ambiguity, pass "
                    "initial_state=out from it."
                )
            warn_at_user_call(" ".join(parts), UserWarning, 5)
        return extents
    raise DeepwaveRuntimeError("At least one wavefield must be non-None.")


def check_extents_within_model(
    extents: abc.Sequence[tuple[int, int]], model_shape: abc.Sequence[int]
) -> None:
    for (b, e), sz in zip(extents, model_shape, strict=True):
        if b < 0 or sz < e:
            raise DeepwaveRuntimeError(
                "Survey extents are larger than the model. "
                "This probably occurred because you provided "
                "an initial wavefield of the wrong shape."
            )


def check_locations_within_extents(
    extents: abc.Sequence[tuple[int, int]],
    locations: abc.Sequence[torch.Tensor | None],
) -> None:
    if _torch_is_compiling():
        return
    for loc in locations:
        if loc is None:
            continue
        for d in range(loc.shape[-1]):
            c = loc[..., d]
            c = c[c != IGNORE_LOCATION]
            if c.numel() > 0 and (c.min() < extents[d][0] or extents[d][1] <= c.max()):
                raise DeepwaveRuntimeError(
                    "Locations are not within survey extents. This probably "
                    "occurred because you provided an initial wavefield that "
                    "does not cover all source and receiver locations, given "
                    "the specified origin."
                )


def _check_consistent_wavefield_convention(
    first_padding: tuple[int, bool] | None,
    needs_pad: bool,
    extents: abc.Sequence[tuple[int, int]],
    pad: abc.Sequence[int],
    idx: int,
    wavefield_names: abc.Sequence[str] | None,
) -> tuple[int, bool]:
    if first_padding is None:
        return (idx, needs_pad)
    first_idx, first_needs_pad = first_padding
    if needs_pad != first_needs_pad:
        padded = padded_spatial_shape(extents, pad)
        model = model_spatial_shape_of_extents(extents)
        raise DeepwaveValueError(
            f"Initial wavefields mix simulation-domain (padded) shape {padded} "
            f"and model-region (unpadded) shape {model} in the same call "
            f"({_initial_wavefield_name(first_idx, wavefield_names)} vs "
            f"{_initial_wavefield_name(idx, wavefield_names)}). Pass all "
            "initial wavefields in one convention (prefer simulation-domain "
            f"shape {padded}), or pass initial_state=out from a previous call."
        )
    return first_padding


def check_extents_match_wavefields_shape(
    extents: abc.Sequence[tuple[int, int]],
    wavefields: abc.Sequence[torch.Tensor | None],
    pad: abc.Sequence[int],
    wavefield_names: abc.Sequence[str] | None = None,
) -> None:
    ndims = len(extents)
    if len(pad) != 2 * ndims:
        raise AssertionError("Expected len(pad) == 2 * ndims")
    first_padding: tuple[int, bool] | None = None
    for idx, wf in enumerate(wavefields):
        if wf is None:
            continue
        if len(wf.shape) - 1 != ndims:
            raise DeepwaveRuntimeError(
                f"Expected a wavefield with {ndims + 1} dimensions (batch "
                f"+ spatial), but found one with {len(wf.shape)}."
            )
        needs_pad = _check_wavefield_spatial_shape(
            wf, extents, pad, idx, wavefield_names
        )
        first_padding = _check_consistent_wavefield_convention(
            first_padding, needs_pad, extents, pad, idx, wavefield_names
        )


def reverse_pad(pad: abc.Sequence[int]) -> list[int]:
    """Reverse per-axis ``[lo, hi]`` pairs for ``torch.nn.functional.pad``."""
    out: list[int] = []
    for d in range(len(pad) // 2 - 1, -1, -1):
        out.extend((pad[2 * d], pad[2 * d + 1]))
    return out


def replicate_pad(x: torch.Tensor, pad: abc.Sequence[int]) -> torch.Tensor:
    """Deterministic replicate padding (avoids non-deterministic CUDA atomicAdd bwd)."""
    if any(w < 0 for w in pad):
        return torch.nn.functional.pad(x, pad=list(pad), mode="replicate")
    if not any(pad):
        return x.clone()
    # On CPU, F.pad(..., mode="replicate") is deterministic (unlike CUDA's
    # atomicAdd backward) and avoids a PyTorch 2.6 CPU Inductor C++ codegen
    # error (VectorizedN<double, 2> vs double) when fusing multi-axis
    # narrow+expand+cat backward with float64 PM parameter preparation.
    if (
        not x.is_cuda
        and not in_functorch_or_fwd_ad()
        and x.numel() > 0
        and len(pad) <= 6
        and x.ndim in (len(pad) // 2 + 1, len(pad) // 2 + 2)
    ):
        return torch.nn.functional.pad(x, pad=list(pad), mode="replicate")
    padded = False
    for k in range(len(pad) // 2):
        dim = x.ndim - 1 - k
        lo, hi = pad[2 * k], pad[2 * k + 1]
        if lo == 0 and hi == 0:
            continue
        parts = []
        if lo > 0:
            s = list(x.shape)
            s[dim] = lo
            parts.append(x.narrow(dim, 0, 1).expand(s))
        parts.append(x)
        if hi > 0:
            s = list(x.shape)
            s[dim] = hi
            parts.append(x.narrow(dim, x.shape[dim] - 1, 1).expand(s))
        x = torch.cat(parts, dim)
        padded = True
    return x if padded else x.clone()


def extract_models(
    models: abc.Sequence[torch.Tensor],
    extents: abc.Sequence[tuple[int, int]],
    pad: abc.Sequence[int],
    pad_modes: abc.Sequence[str],
    n_batch: int,
    device: torch.device,
    dtype: torch.dtype,
) -> list[torch.Tensor]:
    """Extract and pad survey sub-models with a leading batch dimension."""
    ndims = len(pad) // 2
    if len(models) != len(pad_modes):
        raise AssertionError("Expected len(models) == len(pad_modes)")
    if len(extents) != ndims:
        raise AssertionError("Expected len(extents) == ndims")
    spatial_shape = models[0].shape[-ndims:]
    for m in models:
        if not isinstance(m, torch.Tensor):
            raise DeepwaveTypeError("Models must be a torch.Tensor.")
        if m.ndim not in (ndims, ndims + 1):
            raise DeepwaveRuntimeError(
                f"Models must have {ndims} or {ndims + 1} dimensions."
            )
        if m.device != device:
            raise DeepwaveRuntimeError(f"All models must be on device {device}.")
        if m.dtype != dtype:
            raise DeepwaveRuntimeError(f"All models must have dtype {dtype}.")
        if m.shape[-ndims:] != spatial_shape:
            raise DeepwaveRuntimeError("All models must have the same spatial shape.")

    models = [m.unsqueeze(0) if m.ndim == ndims else m for m in models]
    for m in models:
        if m.shape[0] not in (1, n_batch):
            raise DeepwaveRuntimeError(
                f"The batch dimension of models must be of size 1 or {n_batch}."
            )
    region = (slice(None), *(slice(b, e) for b, e in extents))
    rpad = reverse_pad(pad)
    if n_batch == 0:
        padded_sp = [
            extents[d][1] - extents[d][0] + pad[2 * d] + pad[2 * d + 1]
            for d in range(ndims)
        ]
        return [
            (
                m.new_empty((0, *padded_sp)) + m.sum() * 0
                if m.requires_grad
                else m.new_empty((0, *padded_sp))
            )
            for m in models
        ]
    return [
        (
            replicate_pad(m[region], rpad)
            if mode == "replicate"
            else torch.nn.functional.pad(m[region], pad=rpad, mode=mode)
        ).contiguous()
        for m, mode in zip(models, pad_modes, strict=True)
    ]


def _validate_location_tensor(
    location: torch.Tensor, name: str, ndims: int, n_batch: int, eps: float
) -> None:
    if not isinstance(location, torch.Tensor):
        raise DeepwaveTypeError("locations must be a torch.Tensor.")
    if location.dtype is torch.bool or location.is_complex():
        raise DeepwaveTypeError(
            f"{name} location Tensors must have integer or real floating-point "
            f"dtype, but got {location.dtype}."
        )
    if (
        location.is_floating_point()
        and not _torch_is_compiling()
        and location.numel() > 0
        and eps < (location - location.long()).abs().max()
    ):
        raise DeepwaveValueError(
            "Locations should be specified as integer numbers of cells "
            f"(within {eps:g} of an integer). If you wish to have a source "
            "or receiver that is not centred on a cell, please consider "
            "using the Hick's method, which is implemented in deepwave.Hicks."
        )
    if location.ndim != 3:
        raise DeepwaveRuntimeError(
            name + " location Tensors must have three dimensions"
        )
    if location.shape[0] != n_batch:
        raise DeepwaveRuntimeError(
            "Inconsistent batch size: Expected all Tensors to have a "
            f"batch size of {n_batch}, but found a {name.lower()} "
            f"locations torch.Tensor with a batch size of {location.shape[0]}."
        )
    if location.shape[-1] != ndims:
        raise DeepwaveRuntimeError(
            f"{name} locations must have {ndims} dimensional "
            f"coordinates, but found one with {location.shape[-1]}."
        )


def _calculate_origin_and_stride(
    extents: abc.Sequence[tuple[int, int]], pad: abc.Sequence[int], ndims: int
) -> tuple[list[int], list[int]]:
    origin = [extents[d][0] - pad[2 * d] for d in range(ndims)]
    shape = [
        extents[d][1] - extents[d][0] + pad[2 * d] + pad[2 * d + 1]
        for d in range(ndims)
    ]
    stride = [1] * ndims
    for d in range(ndims - 2, -1, -1):
        stride[d] = stride[d + 1] * shape[d + 1]
    return origin, stride


@compiler_disable
def _check_unique_locations(location_1d: torch.Tensor, name: str, n_batch: int) -> None:
    if n_batch == 0 or location_1d.shape[1] <= 1:
        return
    sorted_loc, _ = torch.sort(location_1d[:n_batch], dim=1)
    dups = (sorted_loc[:, 1:] == sorted_loc[:, :-1]) & (
        sorted_loc[:, 1:] != IGNORE_LOCATION
    )
    if not bool(dups.any().item()):
        return
    for b in range(n_batch):
        shot = location_1d[b]
        shot = shot[shot != IGNORE_LOCATION]
        n_uniq = len(torch.unique(shot))
        if len(shot) != n_uniq:
            raise DeepwaveRuntimeError(
                f"{name} locations must be unique within each shot. "
                f"You cannot have two in the same cell, but in shot {b} "
                f"there is/are {len(shot)} active {name.lower()} locations "
                f"while only {n_uniq} is/are unique."
            )


def _convert_to_1d_and_check_uniqueness(
    location: torch.Tensor,
    name: str,
    ndims: int,
    n_batch: int,
    origin: list[int],
    stride: list[int],
    device: torch.device,
    *,
    extents: abc.Sequence[tuple[int, int]] | None = None,
    n_cells: int | None = None,
    check_inputs: bool = True,
) -> torch.Tensor:
    loc = (
        location
        if (location.device == device and location.dtype == torch.long)
        else location.to(device=device, dtype=torch.long)
    )
    compiling = _torch_is_compiling()
    oob: torch.Tensor | None = None
    if compiling and extents is not None:
        ign_all = loc == IGNORE_LOCATION
        oob = ign_all.any(dim=-1) & ~ign_all.all(dim=-1)
        for d in range(ndims):
            c = loc[..., d]
            oob = oob | (
                (c != IGNORE_LOCATION) & ((c < extents[d][0]) | (c >= extents[d][1]))
            )
    is_ign = loc[..., 0] == IGNORE_LOCATION
    offset = sum(o * s for o, s in zip(origin, stride, strict=True))
    loc_1d = loc[..., ndims - 1] - offset if offset != 0 else loc[..., ndims - 1]
    for d in range(ndims - 1):
        loc_1d = loc_1d + loc[..., d] * stride[d]
    loc_1d = torch.where(is_ign, IGNORE_LOCATION, loc_1d)
    if compiling and check_inputs and not in_functorch_or_fwd_ad():
        if oob is not None:
            loc_1d = torch.where(oob, torch.full_like(loc_1d, -1), loc_1d)
        from deepwave._engine import custom_ops

        return cast(
            "torch.Tensor",
            custom_ops._validate_locations_op(  # noqa: SLF001
                loc_1d.contiguous(),
                name,
                int(n_cells if n_cells is not None else (1 << 62)),
            ),
        )
    if check_inputs and not compiling:
        _check_unique_locations(loc_1d, name, n_batch)
    return loc_1d.contiguous()


def extract_locations(
    name: str,
    locations: abc.Sequence[torch.Tensor | None],
    extents: abc.Sequence[tuple[int, int]],
    pad: abc.Sequence[int],
    n_batch: int,
    device: torch.device,
    dtype: torch.dtype = torch.long,
    eps: float = 1e-6,
    check_inputs: bool = True,
) -> list[torch.Tensor]:
    """Validate and flatten source/receiver coordinates to 1-D cell indices."""
    ndims = len(extents)
    origin, stride = _calculate_origin_and_stride(extents, pad, ndims)
    n_cells = 1
    for d in range(ndims):
        n_cells *= extents[d][1] - extents[d][0] + pad[2 * d] + pad[2 * d + 1]
    out: list[torch.Tensor] = []
    for loc in locations:
        if loc is not None:
            _validate_location_tensor(loc, name, ndims, n_batch, eps)
            out.append(
                _convert_to_1d_and_check_uniqueness(
                    loc,
                    name,
                    ndims,
                    n_batch,
                    origin,
                    stride,
                    device,
                    extents=extents,
                    n_cells=n_cells,
                    check_inputs=check_inputs,
                )
            )
        else:
            out.append(torch.empty(n_batch, 0, device=device, dtype=dtype))
    return out


def prepare_wavefields(
    wavefields: abc.Sequence[torch.Tensor | None],
    extents: abc.Sequence[tuple[int, int]],
    pad: abc.Sequence[int],
    n_batch: int,
    device: torch.device,
    dtype: torch.dtype,
    wavefield_names: abc.Sequence[str] | None = None,
) -> list[torch.Tensor]:
    """Validate initial wavefields and pad model-shaped fields to the grid."""
    ndims = len(extents)
    out: list[torch.Tensor] = []
    first_padding: tuple[int, bool] | None = None
    for idx, wf in enumerate(wavefields):
        if wf is None:
            out.append(torch.empty(0, device=device, dtype=dtype))
            continue
        if not isinstance(wf, torch.Tensor):
            raise DeepwaveTypeError("Wavefields must be a torch.Tensor.")
        if wf.device != device:
            raise DeepwaveRuntimeError(
                "Inconsistent device: Expected all Tensors be on device "
                f"{device}, but found a wavefield torch.Tensor on device {wf.device}."
            )
        if wf.dtype != dtype:
            raise DeepwaveRuntimeError(
                "Inconsistent dtype: Expected wavefields to have "
                f"datatype {dtype}, but found one with dtype {wf.dtype}."
            )
        if wf.ndim != ndims + 1:
            raise DeepwaveRuntimeError(
                f"Wavefields must have {ndims + 1} dimensions, but found "
                f"one with {wf.ndim}."
            )
        if wf.shape[0] != n_batch:
            raise DeepwaveRuntimeError(
                "Inconsistent batch size: Expected all Tensors to have a "
                f"batch size of {n_batch}, but found a wavefield with a "
                f"batch size of {wf.shape[0]}."
            )
        needs_pad = _check_wavefield_spatial_shape(
            wf, extents, pad, idx, wavefield_names
        )
        first_padding = _check_consistent_wavefield_convention(
            first_padding, needs_pad, extents, pad, idx, wavefield_names
        )
        if needs_pad:
            wf = torch.nn.functional.pad(wf, reverse_pad(pad))
        out.append(wf)
    return out


def _validate_triple_tensors(
    fn_name: str,
    names: tuple[str, str, str],
    tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> None:
    ref = tensors[0]
    for name, t in zip(names, tensors, strict=True):
        if not isinstance(t, torch.Tensor) or not t.is_floating_point():
            got = type(t).__name__ if not isinstance(t, torch.Tensor) else t.dtype
            raise DeepwaveTypeError(
                f"{fn_name}: {name} must be a floating-point torch.Tensor, got {got}."
            )
    try:
        broadcast_shapes(ref.shape, tensors[1].shape, tensors[2].shape)
    except RuntimeError as exc:
        raise DeepwaveValueError(
            f"{fn_name}: {names[0]}, {names[1]}, and {names[2]} must have "
            f"broadcast-compatible shapes, got {tuple(ref.shape)}, "
            f"{tuple(tensors[1].shape)}, and {tuple(tensors[2].shape)}."
        ) from exc
    if tensors[1].dtype != ref.dtype or tensors[2].dtype != ref.dtype:
        raise DeepwaveTypeError(
            f"{fn_name}: {names[0]}, {names[1]}, and {names[2]} must have the "
            f"same dtype, got {ref.dtype}, {tensors[1].dtype}, and "
            f"{tensors[2].dtype}."
        )
    if tensors[1].device != ref.device or tensors[2].device != ref.device:
        raise DeepwaveRuntimeError(
            f"{fn_name}: {names[0]}, {names[1]}, and {names[2]} must be on the "
            f"same device, got {ref.device}, {tensors[1].device}, and "
            f"{tensors[2].device}."
        )


def vpvsrho_to_lambmubuoyancy(
    vp: torch.Tensor,
    vs: torch.Tensor,
    rho: torch.Tensor,
    eps: float = 1e-15,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Converts vp, vs, rho to lambda, mu, buoyancy.

    All input Tensors must have broadcast-compatible shapes.

    Args:
        vp: A torch.Tensor containing the p wavespeed.
        vs: A torch.Tensor containing the s wavespeed.
        rho: A torch.Tensor containing the density.
        eps: Retained for ``v0.0.27`` signature compatibility; IEEE
            ``finfo.tiny`` guards exact-zero and subnormal division. Default
            1e-15.

    Returns:
        Tuple:

            - lambda: A torch.Tensor containing the first Lamé parameter.
            - mu: A torch.Tensor containing the second Lamé parameter.
            - buoyancy: The buoyancy (1/density) model. A cell with
              ``buoyancy = 0`` is a vacuum, not an infinitely dense cell
              (``rho = 0`` maps to ``buoyancy = 0``); see
              :ref:`the vacuum sentinel <vacuum-sentinel>` in
              :doc:`/boundaries`.
    """
    _validate_triple_tensors(
        "vpvsrho_to_lambmubuoyancy", ("vp", "vs", "rho"), (vp, vs, rho)
    )
    buoyancy = reciprocal_vacuum_safe(rho, eps)
    # Keep vacuum consistency when sub-tiny rho maps to buoyancy == 0 in float32
    # while preserving NaN/Inf propagation (zero-sync, CUDAGraph/vmap safe).
    # Promote intermediates to float64 so representable extreme float32 inputs
    # (e.g. vp=1e20, rho=1e-20) do not overflow vp**2 to inf - inf = nan.
    out_dtype = torch.promote_types(vp.dtype, torch.promote_types(vs.dtype, rho.dtype))
    vp64, vs64, rho64 = (
        vp.to(torch.float64),
        vs.to(torch.float64),
        rho.to(torch.float64),
    )
    active = (buoyancy != 0) | ~torch.isfinite(rho)
    zeros = torch.zeros_like(buoyancy)
    lamb = torch.where(
        active, ((vp64.square() - 2 * vs64.square()) * rho64).to(out_dtype), zeros
    )
    mu = torch.where(active, (vs64.square() * rho64).to(out_dtype), zeros)
    return lamb, mu, buoyancy


def lambmubuoyancy_to_vpvsrho(
    lamb: torch.Tensor,
    mu: torch.Tensor,
    buoyancy: torch.Tensor,
    eps: float = 1e-15,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Converts lambda, mu, buoyancy to vp, vs, rho.

    All input Tensors must have broadcast-compatible shapes.

    Args:
        lamb: A torch.Tensor containing the first Lamé parameter.
        mu: A torch.Tensor containing the second Lamé parameter.
        buoyancy: A cell with ``buoyancy = 0`` is a vacuum, not an infinitely
            dense cell (maps back to ``rho = 0``). The buoyancy (1/density)
            model; see :ref:`the vacuum sentinel <vacuum-sentinel>` in
            :doc:`/boundaries`.
        eps: Retained for ``v0.0.27`` signature compatibility; IEEE
            ``finfo.tiny`` guards exact-zero and subnormal division. Default
            1e-15.

    Returns:
        Tuple:

            - vp: A torch.Tensor containing the p wavespeed.
            - vs: A torch.Tensor containing the s wavespeed.
            - rho: A torch.Tensor containing the density.
    """
    _validate_triple_tensors(
        "lambmubuoyancy_to_vpvsrho", ("lamb", "mu", "buoyancy"), (lamb, mu, buoyancy)
    )
    # Vacuum/fluid-safe differentiable sqrt: compute rho first and zero
    # subnormal vacuum buoyancies before multiplication so rho == 0 always
    # implies vp == vs == 0 with finite zero gradients (zero-sync, CUDAGraph
    # and vmap safe). Promote intermediates to float64 so representable extreme
    # float32 products neither underflow to 0 nor overflow to inf before sqrt.
    rho = reciprocal_vacuum_safe(buoyancy, eps)
    out_dtype = torch.promote_types(
        lamb.dtype, torch.promote_types(mu.dtype, buoyancy.dtype)
    )
    active = (rho != 0) | ~torch.isfinite(buoyancy)
    b64 = buoyancy.to(torch.float64)
    b64_act = torch.where(active, b64, torch.zeros_like(b64))
    l64, m64 = lamb.to(torch.float64), mu.to(torch.float64)
    vs = masked_sqrt(m64 * b64_act).to(out_dtype)
    vp = masked_sqrt((l64 + 2 * m64) * b64_act).to(out_dtype)
    return vp, vs, rho


def to_cells(
    coordinates: torch.Tensor,
    grid_spacing: float | abc.Sequence[float],
    grid_origin: float | abc.Sequence[float] | None = None,
    *,
    snap: bool | float = False,
) -> torch.Tensor:
    """Converts physical-unit coordinates to float grid-cell coordinates.

    Computes ``(coordinates - grid_origin) / grid_spacing`` elementwise, with
    ``grid_spacing``/``grid_origin`` broadcasting over the last (``ndim``)
    dimension of ``coordinates``. The result is suitable as float
    ``source_locations``/``receiver_locations`` for the propagators, which
    auto-detect off-grid-node coordinates and Hicks-interpolate them (see
    :class:`deepwave.Hicks`); on-node results are used
    directly by the exact (integer) path.

    With the default ``snap=False`` this function does **not** round: an
    off-node result is returned as-is, and even a physically on-node
    coordinate may not come back as an exact integer due to floating-point
    error. Snapping to the nearest integer grid cell is the propagators'
    documented behaviour, not this function's; call ``.round().long()``
    yourself first if you specifically want integer cell indices, or pass
    ``snap=True`` to clean up the floating-point error only (below).

    Args:
        coordinates: A ``[..., ndim]`` float Tensor of physical-unit
            coordinates.
        grid_spacing: The grid cell spacing: a single float (applied to
            every dimension) or a sequence of ``ndim`` floats.
        grid_origin: The physical-unit coordinate of grid cell 0 in each
            dimension: a single float, a sequence of ``ndim`` floats, or
            ``None`` (default), meaning zero in every dimension. Named for
            the grid, not for the propagators' ``origin``, which is the
            cell index at which a model region begins.
        snap: Whether to remove floating-point error from results that
            should have landed exactly on a node. ``False`` (the default)
            returns the division's result untouched, bit-for-bit.
            ``True`` replaces any result within
            :data:`deepwave.ON_NODE_TOLERANCE` cells of an integer by that
            integer. A float instead of ``True`` uses that tolerance, in
            cells, in place of ``ON_NODE_TOLERANCE``.

            This is a **cleanup of floating-point error, not a rounding of
            genuinely off-node coordinates**: a coordinate that is really
            0.4 cells off a node is returned unchanged, whatever ``snap``
            is, and will still be Hicks-interpolated. Its purpose is the
            case where ``(coordinates - grid_origin) / grid_spacing`` is
            arithmetically an integer but comes back as ``6.999999999999999``
            -- which, without snapping, routes an exactly-on-node survey
            through the interpolated path and changes the numbers. Keyword-only,
            because the other three parameters are positional in released code.

    Returns:
        A ``[..., ndim]`` float Tensor of cell coordinates, the same shape,
        dtype and device as the unsnapped result. The dtype is
        ``coordinates``' own if that is a floating type, and the default
        float dtype otherwise (an integer ``coordinates`` tensor is
        accepted: the conversion is done in floating point, so a fractional
        ``grid_spacing``/``origin`` is not truncated).

    Raises:
        DeepwaveValueError: If ``snap`` is a negative number.

    """
    if not isinstance(coordinates, torch.Tensor):
        raise DeepwaveTypeError("coordinates must be a torch.Tensor.")
    if coordinates.dtype is torch.bool or coordinates.is_complex():
        raise DeepwaveTypeError(
            f"coordinates must be a real numeric tensor, got {coordinates.dtype}."
        )
    if coordinates.ndim < 1 or coordinates.shape[-1] < 1:
        raise DeepwaveValueError(
            "coordinates must have at least one dimension with ndim >= 1, "
            f"got shape {tuple(coordinates.shape)}."
        )
    ndim = coordinates.shape[-1]
    out_dtype = (
        coordinates.dtype
        if coordinates.is_floating_point()
        else torch.get_default_dtype()
    )
    coords = coordinates.to(out_dtype)
    spacing = torch.as_tensor(
        set_grid_spacing(grid_spacing, ndim), dtype=out_dtype, device=coords.device
    )
    if grid_origin is None:
        cells = coords / spacing
    else:
        from deepwave._engine.discretise import _parse_float_seq

        origin_seq = _parse_float_seq(
            grid_origin,
            ndim,
            "grid_origin must be None, a float, or a sequence of floats.",
        )
        if len(origin_seq) != ndim:
            raise DeepwaveRuntimeError(
                f"grid_origin must have {ndim} elements, got {len(origin_seq)}."
            )
        if any(not is_finite_float(o) for o in origin_seq):
            raise DeepwaveValueError(
                f"grid_origin elements must be finite, got {origin_seq}."
            )
        cells = (
            coords - torch.as_tensor(origin_seq, dtype=out_dtype, device=coords.device)
        ) / spacing
    if (
        not _torch_is_compiling()
        and not in_functorch_or_fwd_ad()
        and not is_inside_vmap(cells)
        and values_readable(cells)
        and not (cells.is_cuda and is_current_stream_capturing())
        and not bool(torch.isfinite(cells).all())
    ):
        raise DeepwaveValueError(
            "to_cells: coordinates must be finite and remain finite after "
            "converting to grid cells (do not pass IGNORE_LOCATION to to_cells)."
        )
    return _snap_to_nodes(cells, snap)


def _snap_to_nodes(cells: torch.Tensor, snap: bool | float) -> torch.Tensor:
    if snap is False:
        return cells
    if snap is True:
        tol = ON_NODE_TOLERANCE
    else:
        if isinstance(snap, (str, bytes)):
            raise DeepwaveTypeError(
                f"to_cells' snap must be a bool or float, got {type(snap).__name__}."
            )
        try:
            tol = float(snap)
        except (TypeError, ValueError, OverflowError) as exc:
            raise DeepwaveTypeError(
                f"to_cells' snap must be a bool or float, got {type(snap).__name__}."
            ) from exc
    if not is_finite_float(tol) or tol < 0:
        raise DeepwaveValueError(
            f"to_cells' snap must be True, False, or a non-negative tolerance "
            f"in cells, but got {snap!r}."
        )
    cells_det = cells.detach()
    nearest = cells_det.round() + 0.0
    snapped = torch.where((cells_det - nearest).abs() <= tol, nearest, cells_det)
    # Straight-through estimator: bit-exact snapped forward value with exact
    # derivative 1 / grid_spacing on both on-node and off-node coordinates
    # (supports reverse-mode autograd, jvp, vmap, and torch.compile).
    return snapped + torch.where(
        torch.isfinite(cells), cells - cells_det, torch.zeros_like(cells)
    )
