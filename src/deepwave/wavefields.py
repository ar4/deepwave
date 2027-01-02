"""Wavefield-space tools: volumetric sources, on-the-fly reductions, trace replay.

This module extends Deepwave from a differentiable *shot-data* operator toward
a differentiable *wavefield* operator: the propagators record and inject at
points, and these helpers let you drive and observe the field itself.
Everything here is additive, pure Python, and built on
the public propagator interface (and, for the segment drivers, on
:mod:`deepwave.checkpointing`'s ``run_segments`` machinery); no compiled-backend
or ABI change is required.

Three capabilities are provided:

* **Volumetric / extended source fields** (:func:`source_field_to_sources`):
  add a dense or region-masked forcing ``[shot, nt, *spatial]`` to the
  wavefield every outer step, differentiable w.r.t. the field. Used for WRI
  (wavefield reconstruction inversion) and source encoding. The field is
  mapped to one exact single-cell source per (masked) cell, which sidesteps
  the unique-cell constraint that applies to hand-placed point sources.

* **Differentiable on-the-fly reductions** (:class:`RunningDFT`, :func:`measure`):
  accumulate a declarative reduction -- a running discrete Fourier transform at
  chosen frequencies -- across segments, returned inside the autograd graph. The
  DFT accumulators cost ``O(n_freqs)`` per receiver. Peak memory also includes
  each segment's receiver traces and propagation history. The reduction matches
  an offline FFT of the full traces to round-off (values and gradients).

* **Boundary record / reinject** (:func:`boundary_surface_locations`,
  :func:`record_boundary`, :func:`reinject_boundary`): record traces on a
  rectangular surface with dense receivers, then replay those traces as
  source amplitudes at the surface cells.
"""

import dataclasses
import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any, NamedTuple, cast

import torch

import deepwave
from deepwave._engine import receiver_output_names as _receiver_output_names
from deepwave._engine.validation import check_strict_int as _check_strict_int
from deepwave._exceptions import DeepwaveRuntimeError as _DeepwaveRuntimeError
from deepwave._exceptions import DeepwaveTypeError as _DeepwaveTypeError
from deepwave._exceptions import DeepwaveValueError as _DeepwaveValueError
from deepwave._exceptions import warn_at_user_call as _warn_at_user_call
from deepwave.checkpointing import (
    _SEGMENT_DRIVER_RESERVED,
    _absorb_survey_kwargs,
    _get_spec,
    _ndim_of,
    _normalize_segment_compat,
    _nt_of,
    _reject_renamed_kwargs,
    _reject_storage_mode_kwarg,
    _validate_step_ratio,
)
from deepwave.checkpointing import run_segments as _run_segments
from deepwave.types import InitialState as _InitialState
from deepwave.types import PropagatorOutput as _PropagatorOutput

__all__ = [
    "BoundaryRecording",
    "MeasureResult",
    "RunningDFT",
    "boundary_surface_locations",
    "measure",
    "merge_point_sources",
    "record_boundary",
    "reinject_boundary",
    "source_field_to_sources",
]


class MeasureResult(NamedTuple):
    """The result of :func:`deepwave.wavefields.measure`.

    Returned for both values of ``return_output``; unpack it as
    ``measurements, output = measure(...)``, or read
    ``measure(...).measurements``.

    Stability: provisional (see :doc:`/stability`).

    Attributes:
        measurements: One accumulated complex tensor per
            :class:`RunningDFT`, in the order they were given.
        output: The final :class:`~deepwave.PropagatorOutput`, or ``None``
            unless ``return_output=True``.

    """

    measurements: tuple[torch.Tensor, ...]
    output: _PropagatorOutput | None


class BoundaryRecording(NamedTuple):
    """The result of :func:`deepwave.wavefields.record_boundary`.

    A named two-tuple, so ``recording, surface = record_boundary(...)``
    still unpacks and still composes with
    :func:`reinject_boundary`.

    Stability: provisional (see :doc:`/stability`).

    Attributes:
        recording: The recorded surface traces,
            ``[shot, surface_cell, time]``.
        surface_locations: The surface cell coordinates,
            ``[surface_cell, ndim]``.

    """

    recording: torch.Tensor
    surface_locations: torch.Tensor


def source_field_to_sources(
    source_field: torch.Tensor,
    *,
    origin: Sequence[int] | None = None,
    mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert a volumetric source field into per-cell point sources.

    Stability: provisional (see :doc:`/stability`).

    A volumetric (extended) source is a forcing ``f(shot, t, *cell)`` added to
    the wavefield at every cell of a region on every outer time step. Deepwave
    injects a point source at an integer grid cell as an *exact* single-cell
    forcing (the Hicks windowed-sinc interpolation collapses to a Kronecker delta
    at an on-node location), so a volumetric field is represented exactly by one
    integer-located point source per cell, with that cell's time series as its
    amplitude. Because each cell appears once, the resulting source locations are
    automatically unique -- the unique-cell constraint that governs hand-placed
    point sources never bites for field forcing.

    The mapping is a pure reshape/gather, so the returned amplitudes are
    differentiable w.r.t. ``source_field``: a gradient on the receiver data or on
    a later wavefield flows straight back to the field.

    Args:
        source_field: The forcing, shape ``[shot, nt, *region_shape]`` where
            ``region_shape`` has ``ndim`` entries (e.g. ``[shot, nt, ny, nx]`` in
            2-D). ``nt`` is the number of time steps and defines the propagation
            length.
        origin: The model cell index (length ``ndim``) of the region's first
            cell, i.e. ``region`` cell ``(0, ..., 0)`` sits at model cell
            ``origin``. Defaults to all zeros (the region starts at the model
            origin). This is added to the in-region cell indices to give
            model-relative source locations.
        mask: An optional boolean tensor of shape ``region_shape`` selecting which
            cells are active. If given, only the ``True`` cells become sources
            (the field values at ``False`` cells are ignored); this is the
            region-masked form and keeps the source count (and cost) down for
            sparse regions.

    Returns:
        A tuple ``(source_amplitudes, source_locations)`` with
        ``source_amplitudes`` of shape ``[shot, n_cell, nt]`` and
        ``source_locations`` of shape ``[shot, n_cell, ndim]`` (integer,
        model-relative), ready to pass to any Deepwave propagator.
    """
    if not isinstance(source_field, torch.Tensor):
        raise _DeepwaveTypeError("source_field must be a torch.Tensor.")
    if source_field.dim() < 3:
        raise _DeepwaveValueError(
            "source_field must have shape [shot, nt, *region_shape] (at least 3 "
            f"dimensions: shot, time, and >= 1 spatial), got shape "
            f"{tuple(source_field.shape)}."
        )
    n_shots, nt = source_field.shape[0], source_field.shape[1]
    region_shape = source_field.shape[2:]
    ndim = len(region_shape)
    device = source_field.device

    if origin is None:
        origin_list = [0] * ndim
    else:
        if isinstance(origin, (str, bytes)):
            raise _DeepwaveTypeError("origin must be a sequence of ints.")
        origin_list = [
            _check_strict_int(o, f"origin[{i}]") for i, o in enumerate(origin)
        ]
        if len(origin_list) != ndim:
            raise _DeepwaveValueError(
                f"origin must have {ndim} entries (one per spatial dimension), "
                f"got {len(origin_list)}."
            )

    coord_axes = [
        torch.arange(n, device=device) + origin_list[d]
        for d, n in enumerate(region_shape)
    ]
    grids = torch.meshgrid(*coord_axes, indexing="ij")
    coords = torch.stack([g.reshape(-1) for g in grids], dim=-1)
    amp = source_field.movedim(1, -1).reshape(n_shots, coords.shape[0], nt)

    if mask is not None:
        if not isinstance(mask, torch.Tensor):
            raise _DeepwaveTypeError(
                f"mask must be a bool torch.Tensor, got {type(mask).__name__}."
            )
        if mask.dtype != torch.bool:
            raise _DeepwaveValueError("mask must have dtype torch.bool.")
        if tuple(mask.shape) != tuple(region_shape):
            raise _DeepwaveValueError(
                f"mask shape {tuple(mask.shape)} must equal the source_field "
                f"spatial shape {tuple(region_shape)}."
            )
        flat_mask = mask.reshape(-1).to(device)
        coords = coords[flat_mask]
        amp = amp[:, flat_mask]

    if coords.shape[0] == 0:
        raise _DeepwaveValueError(
            "source_field / mask selected zero cells; nothing to inject."
        )
    locations = coords.unsqueeze(0).expand(n_shots, -1, -1).to(torch.long)
    return amp.contiguous(), locations.contiguous()


def merge_point_sources(
    field_amplitudes: torch.Tensor,
    field_locations: torch.Tensor,
    source_amplitudes: torch.Tensor | None,
    source_locations: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Concatenates field-derived sources with explicit point sources.

    The second half of the volumetric-source recipe.
    :func:`source_field_to_sources` turns an extended forcing into one exact
    single-cell source per cell; this merges that set with any point sources
    of your own, so that both can be passed through the propagator's single
    source-amplitude/location pair::

        amp, loc = deepwave.wavefields.source_field_to_sources(
            field, origin=origin, mask=mask
        )
        amp, loc = deepwave.wavefields.merge_point_sources(
            amp, loc, source_amplitudes, source_locations
        )
        out = deepwave.scalar(v, dx, dt, sources={"u": (amp, loc)},
                              receivers={"u": receiver_locations})

    The combined location set still has to be unique within each shot, so
    the explicit source cells must be disjoint from the field's cells (fold
    any coincident point source into the field instead).

    Stability: provisional (see :doc:`/stability`).

    Args:
        field_amplitudes: The amplitudes returned by
            :func:`source_field_to_sources`.
        field_locations: The locations returned by
            :func:`source_field_to_sources`.
        source_amplitudes: The explicit point sources' amplitudes of shape
            ``[shot, point, nt]``, or ``None`` for "no point sources", in which
            case the field's own amplitudes and locations are returned
            unchanged.
        source_locations: The explicit point sources' locations of shape
            ``[shot, point, ndim]``, as an integer torch.Tensor. Off-grid
            (floating-point or :class:`deepwave.Hicks`) point sources cannot
            share the field's exact-node source slot and are rejected.

    Returns:
        Tuple:

            - The concatenated source amplitudes.
            - The concatenated source locations.

    Raises:
        DeepwaveValueError: If ``source_amplitudes`` and ``source_locations``
            are not supplied together, if shapes or time lengths do not match,
            or if ``field_locations`` or ``source_locations`` is not an integer
            tensor.
        DeepwaveTypeError: If any tensor argument has the wrong type or if
            ``field_amplitudes`` and ``source_amplitudes`` have different
            dtypes.
        DeepwaveRuntimeError: If amplitudes or locations are on mismatched
            devices.

    """
    if not isinstance(field_amplitudes, torch.Tensor) or not isinstance(
        field_locations, torch.Tensor
    ):
        raise _DeepwaveTypeError(
            "field_amplitudes and field_locations must be torch.Tensors."
        )
    if (
        torch.is_floating_point(field_locations)
        or field_locations.is_complex()
        or field_locations.dtype is torch.bool
    ):
        raise _DeepwaveValueError(
            f"field_locations must be an integer tensor, got {field_locations.dtype}."
        )
    if field_amplitudes.dim() != 3 or field_locations.dim() != 3:
        raise _DeepwaveValueError(
            "field_amplitudes and field_locations must be 3-D tensors, got "
            f"{tuple(field_amplitudes.shape)} and {tuple(field_locations.shape)}."
        )
    if field_amplitudes.shape[:2] != field_locations.shape[:2]:
        raise _DeepwaveValueError(
            "field_amplitudes and field_locations must have matching [shot, point] "
            f"shapes, got {tuple(field_amplitudes.shape[:2])} and "
            f"{tuple(field_locations.shape[:2])}."
        )
    if source_amplitudes is None:
        if source_locations is not None:
            raise _DeepwaveValueError(
                "source_amplitudes must be provided when source_locations is given "
                "to merge_point_sources."
            )
        return field_amplitudes, field_locations
    if source_locations is None:
        raise _DeepwaveValueError(
            "source_locations must be provided when source_amplitudes is given "
            "to merge_point_sources."
        )
    if not isinstance(source_amplitudes, torch.Tensor):
        raise _DeepwaveTypeError("source_amplitudes must be a torch.Tensor.")
    if source_amplitudes.dim() != 3:
        raise _DeepwaveValueError(
            "source_amplitudes must have shape [shot, point, nt], got "
            f"{tuple(source_amplitudes.shape)}."
        )
    if source_amplitudes.shape[0] != field_amplitudes.shape[0]:
        raise _DeepwaveValueError(
            "field_amplitudes and source_amplitudes must have the same number of "
            f"shots, got {field_amplitudes.shape[0]} (field) and "
            f"{source_amplitudes.shape[0]} (points)."
        )
    if source_amplitudes.shape[-1] != field_amplitudes.shape[-1]:
        raise _DeepwaveValueError(
            "field_amplitudes and source_amplitudes must have the same number of "
            f"time samples, got {field_amplitudes.shape[-1]} (field) and "
            f"{source_amplitudes.shape[-1]} (points)."
        )
    if source_amplitudes.dtype != field_amplitudes.dtype:
        raise _DeepwaveTypeError(
            "field_amplitudes and source_amplitudes must have the same dtype, got "
            f"{field_amplitudes.dtype} and {source_amplitudes.dtype}."
        )
    if source_amplitudes.device != field_amplitudes.device:
        raise _DeepwaveRuntimeError(
            "field_amplitudes and source_amplitudes must be on the same device, got "
            f"{field_amplitudes.device} and {source_amplitudes.device}."
        )
    if (
        not isinstance(source_locations, torch.Tensor)
        or torch.is_floating_point(source_locations)
        or source_locations.is_complex()
        or source_locations.dtype is torch.bool
    ):
        raise _DeepwaveValueError(
            "source_locations must be an integer tensor when combined with "
            "field_locations (off-grid / Hicks point sources cannot share the "
            "field's exact-node source slot)."
        )
    if source_locations.dim() != 3 or (
        source_locations.shape[0] != field_locations.shape[0]
        or source_locations.shape[2] != field_locations.shape[2]
    ):
        raise _DeepwaveValueError(
            "source_locations must have shape "
            f"[{field_locations.shape[0]}, point, {field_locations.shape[2]}], "
            f"got {tuple(source_locations.shape)}."
        )
    if source_locations.shape[1] != source_amplitudes.shape[1]:
        raise _DeepwaveValueError(
            "source_locations and source_amplitudes must have the same number of "
            f"points per shot, got {source_locations.shape[1]} and "
            f"{source_amplitudes.shape[1]}."
        )
    if source_locations.device != field_locations.device:
        raise _DeepwaveRuntimeError(
            "source_locations must be on the same device as field_locations "
            f"({field_locations.device}), got {source_locations.device}."
        )
    common_dtype = torch.promote_types(field_locations.dtype, source_locations.dtype)
    return (
        torch.cat([field_amplitudes, source_amplitudes], dim=1),
        torch.cat(
            [field_locations.to(common_dtype), source_locations.to(common_dtype)],
            dim=1,
        ),
    )


_merge_point_sources = merge_point_sources


@dataclasses.dataclass(frozen=True)
class RunningDFT:
    """Declarative running-DFT measurement, accumulated segment-wise.

    Stability: provisional (see :doc:`/stability`).

    Accumulates ``X[f] = sum_t x[t] * exp(-2j*pi*f*t*dt)`` over the propagation,
    where ``x`` is either a receiver-amplitude output or a wavefield of the
    propagator. The sum is built incrementally as segments complete. The DFT
    accumulators scale with the number of frequencies; each segment's trace and
    propagation history also contribute to peak memory. The result matches an
    offline DFT of the assembled trace to round-off and is differentiable.

    Args:
        frequencies: The frequencies at which to evaluate the transform, in the
            reciprocal of ``dt``'s time unit (Hz when ``dt`` is in seconds).
        on: The propagator channel or output to transform. For receiver
            transforms, pass a short channel name (e.g. ``"u"`` for scalar,
            ``"p"`` for acoustic/elastic — resolving to scattered data on Born
            propagators) or a full receiver-amplitude output name (e.g.
            ``"receiver_amplitudes"``, ``"receiver_amplitudes_p"``). ``None``
            (default) selects the propagator's first receiver-amplitude output
            (which on Born propagators is the *background* data, so naming a
            channel explicitly is recommended). It may instead be a *wavefield*
            name (e.g. ``"wavefield_0"``), which requires per-step segmentation
            (see :func:`measure`), or one of the keys of the propagator's
            ``auxiliary_state`` (e.g. ``"psiy_m1"``), which is treated the same
            way. Those keys are implementation state, not part of the public
            interface: their names, number and shapes may change in any
            release (see :doc:`/stability`).
    """

    frequencies: Sequence[float]
    on: str | None = None

    def __post_init__(self) -> None:
        """Validate and freeze ``frequencies`` as a non-empty tuple of finite floats."""
        if isinstance(self.frequencies, (str, bytes)) or not isinstance(
            self.frequencies, Sequence
        ):
            raise _DeepwaveTypeError(
                "RunningDFT frequencies must be a sequence of finite real numbers."
            )
        if len(self.frequencies) == 0:
            raise _DeepwaveValueError(
                "RunningDFT frequencies must contain at least one frequency."
            )
        validated: list[float] = []
        for idx, freq in enumerate(self.frequencies):
            if isinstance(freq, bool) or not isinstance(freq, (int, float)):
                raise _DeepwaveTypeError(
                    f"RunningDFT frequencies[{idx}] must be a real number, got "
                    f"{type(freq).__name__}."
                )
            f_val = float(freq)
            if not math.isfinite(f_val):
                raise _DeepwaveValueError(
                    f"RunningDFT frequencies[{idx}] must be finite, got {freq!r}."
                )
            validated.append(f_val)
        object.__setattr__(self, "frequencies", tuple(validated))


def _resolve_measurement_target(
    on: str | None,
    spec: Any,
    ndim: int,
    output_names: Sequence[str],
) -> str:
    if on is None:
        receiver_names = _receiver_output_names(spec)
        return next(name for name in output_names if name in receiver_names)
    public = deepwave.spec(spec.name)
    canonical = public.channel_aliases().get(on, on)
    if canonical in public.receiver_channels(ndim):
        return public.receiver_output_name(canonical)
    return on


def _dft_kernel(
    frequencies: Sequence[float],
    sample_offset: int,
    length: int,
    dt: float,
    real_dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Complex DFT kernel ``exp(-2j*pi*f*t*dt)`` of shape ``[n_freq, length]``.

    ``t`` runs over the global sample indices
    ``sample_offset .. sample_offset + length - 1`` so that the per-segment
    contributions of a partitioned trace sum to the whole-trace transform.

    Frequencies, sample indices and phase are evaluated in float64 for both
    input dtypes. This avoids losing phase precision on long float32 traces;
    the phase is reduced modulo ``2*pi`` before casting to the input's complex
    precision. Constructing frequencies directly at float64 precision also
    avoids losing precision for float64 runs before the transform begins.
    """
    complex_dtype = torch.complex128 if real_dtype == torch.float64 else torch.complex64
    # Always accumulate DFT phases in float64 (including for float16/bfloat16)
    # before wrapping modulo 2*pi so long traces never lose phase accuracy.
    phase_dtype = torch.float64
    t = torch.arange(
        sample_offset, sample_offset + length, device=device, dtype=phase_dtype
    )
    freqs = torch.as_tensor(frequencies, dtype=phase_dtype, device=device)
    if freqs.numel() > 0 and not bool(torch.isfinite(freqs).all()):
        raise _DeepwaveValueError("RunningDFT frequencies must be finite.")
    phase = (-2.0 * torch.pi * dt) * freqs.reshape(-1, 1) * t.reshape(1, -1)
    phase = torch.remainder(phase + math.pi, 2.0 * math.pi) - math.pi
    return torch.exp(phase.to(complex_dtype) * 1j)


def measure(
    propagator: Callable[..., Any],
    model_args: Sequence[torch.Tensor],
    grid_spacing: float | int | Sequence[float],
    dt: float,
    source_amplitudes: Mapping[str, torch.Tensor],
    measurements: Sequence[RunningDFT],
    *,
    n_segments: int = 1,
    initial_state: _InitialState | None = None,
    return_output: bool = False,
    **kwargs: Any,
) -> MeasureResult:
    """Run a propagator while accumulating declarative reductions on the fly.

    Stability: provisional (see :doc:`/stability`).

    Runs ``propagator`` from step 0 to ``nt`` in ``n_segments`` contiguous
    segments (threading state through ``initial_state``), accumulating each
    :class:`RunningDFT` in ``measurements`` as the segments complete. Nothing but
    the running accumulators (and, if ``return_output``, the final state) is kept
    across segments. The accumulators cost ``O(n_freqs)`` per receiver; peak
    memory includes a segment's trace and propagation history. The result is
    returned inside the autograd graph.

    Receiver-amplitude measurements work at any ``n_segments``. A measurement on
    a *wavefield* (``on`` names a wavefield, or one of the propagator's
    ``auxiliary_state`` keys) needs the field at every outer
    step, so it forces per-step segmentation (``n_segments = nt``); this makes the
    call ``nt`` propagator invocations. If a different ``n_segments`` was
    explicitly requested, this override is reported via a warning (the
    per-step segmentation itself is exact but has Python-per-step overhead --
    prefer receiver measurements when you can).

    **Requires ``step_ratio == 1`` when the run is segmented** (whenever the
    resolved ``n_segments > 1``, including the per-step wavefield path). Otherwise
    a ``ValueError`` is raised, because splitting a propagation into segments is
    only bit-exact -- and hence the accumulated reduction only equals an offline
    reduction of the whole trace -- when the user ``dt`` already satisfies the CFL
    condition, so Deepwave does no internal sub-stepping (the source amplitudes
    are otherwise resampled to the internal time step with a global FFT that does
    not decompose across a segment boundary; see
    :mod:`deepwave.checkpointing`'s module docstring). A single-segment
    (``n_segments == 1``) receiver measurement runs at any ``step_ratio``.

    Args:
        propagator: A Deepwave propagator function (``deepwave.scalar`` etc.).
        model_args: Model tensors in positional order (``(v,)`` for scalar).
        grid_spacing: Grid spacing, as passed to the propagator.
        dt: The user time step.
        source_amplitudes: Mapping from source-amplitude argument name to tensor,
            defining ``nt`` (e.g. ``{"source_amplitudes": src}``).
        measurements: The reductions to accumulate.
        n_segments: Number of contiguous segments (default 1). Ignored (forced to
            ``nt``) if any measurement is on a wavefield.
        initial_state: Optional starting state threaded into the first segment.
        return_output: If True, populate the result's ``output`` field with the
            final segment's :class:`~deepwave.PropagatorOutput` (carrying the
            end-of-run final wavefields and auxiliary state, and the final
            segment's receiver traces when ``n_segments > 1``); it is ``None``
            otherwise. The shape of the return value does not depend on this:
            :class:`MeasureResult` is a ``tuple`` subclass, so a result that
            was sometimes a bare list and sometimes a pair would make
            ``for m in measure(...)`` iterate the wrong thing.
        **kwargs: Remaining propagator keyword arguments forwarded to every
            segment. ``storage_mode`` and
            :func:`deepwave.checkpointing.run_segments`'s checkpointing
            parameters must not appear.

    Returns:
        A :class:`MeasureResult`; unpack it as
        ``measurements, output = measure(...)``. ``measurements`` holds one
        accumulated complex tensor per measurement, in the order of
        ``measurements`` (``result.measurements[i]`` is the reduction of
        ``measurements[i]``). Receiver transforms have shape
        ``[shot, receiver, n_freq]``; wavefield transforms have shape
        ``[shot, *wavefield_spatial, n_freq]``. ``output`` is the final
        segment's :class:`~deepwave.PropagatorOutput` if ``return_output`` is
        True, and ``None`` otherwise.
    """
    _reject_storage_mode_kwarg(
        kwargs, "measure", ("storage", "storage_mode", *_SEGMENT_DRIVER_RESERVED)
    )
    spec = _get_spec(propagator)
    source_amplitudes, _ = _normalize_segment_compat(
        spec.name, source_amplitudes, None, kwargs
    )
    source_amplitudes = _absorb_survey_kwargs(propagator, kwargs, source_amplitudes)
    _reject_renamed_kwargs(kwargs, "measure")
    if not source_amplitudes:
        raise _DeepwaveValueError(
            "measure() requires at least one source-amplitude tensor to define "
            "the number of time steps."
        )
    n_segments = _check_strict_int(n_segments, "n_segments", min_value=1)
    if isinstance(measurements, (str, bytes)) or not isinstance(measurements, Sequence):
        raise _DeepwaveTypeError(
            "measure() measurements must be a sequence of RunningDFT."
        )
    if not measurements:
        raise _DeepwaveValueError("measure() requires at least one measurement.")
    for idx, m in enumerate(measurements):
        if not isinstance(m, RunningDFT):
            raise _DeepwaveTypeError(
                f"measure() measurements[{idx}] must be a RunningDFT, got "
                f"{type(m).__name__}."
            )

    ndim = _ndim_of(model_args, kwargs)
    output_names = spec.output_names(ndim)
    receiver_names = _receiver_output_names(spec)
    recv_names = [n for n in output_names if n in receiver_names]
    state_field_names = {
        n for n in output_names if n not in receiver_names and n != "auxiliary_state"
    }
    raw_n_mech = kwargs.get("q_n_mechanisms", 1)
    q_n_mechanisms = (
        deepwave._engine.check_q_n_mechanisms(raw_n_mech)  # noqa: SLF001
        if "q_n_mechanisms" in spec.supported_options
        else 1
    )
    aux_names_fn = cast("Callable[..., list[str]]", spec.auxiliary_state_names)
    boundary_names = list(
        aux_names_fn(ndim, q_n_mechanisms)
        if "q_n_mechanisms" in spec.supported_options
        else aux_names_fn(ndim)
    )
    boundary_targets = set(boundary_names)
    if not recv_names:
        raise _DeepwaveValueError("propagator has no receiver-amplitude outputs.")

    nt = _nt_of(source_amplitudes)
    targets: list[str] = []
    on_wavefield = False
    for m in measurements:
        name = _resolve_measurement_target(m.on, spec, ndim, output_names)
        if name not in output_names and name not in boundary_targets:
            raise _DeepwaveValueError(
                f"measurement target {m.on!r} is not something that can be "
                "measured on this propagator; available channels: "
                f"{list(spec.receiver_channels(ndim))}; available output "
                f"names: {[n for n in output_names if n != 'auxiliary_state']}; "
                "auxiliary_state keys, which are the internal auxiliary-field "
                "names listed on the callback-names page (the bundle itself is "
                f"opaque as an output element): {boundary_names}."
            )
        if name == "auxiliary_state":
            raise _DeepwaveValueError(
                f"measurement target {name!r} is not an output that can be "
                f"measured on this propagator; available outputs: "
                f"{[n for n in output_names if n != 'auxiliary_state']}. The "
                "absorbing boundary's memory variables are carried opaquely "
                f"in auxiliary_state, which is a collection of tensors rather "
                f"than a tensor; name one of its keys ({boundary_names}) to "
                "measure one of them."
            )
        if name in state_field_names or name in boundary_targets:
            on_wavefield = True
        targets.append(name)

    if on_wavefield:
        if nt == 0:
            raise _DeepwaveValueError(
                "measure() on a wavefield requires nt >= 1 (got nt=0)."
            )
        if n_segments != 1 and n_segments != nt:
            _warn_at_user_call(
                "a wavefield measurement needs the wavefield at every outer "
                "step, so n_segments is forced to nt (per-step segmentation) "
                f"and the requested n_segments={n_segments} is ignored; pass "
                "n_segments=nt (or omit it) to silence this.",
                UserWarning,
                2,
            )
        n_segments = nt

    if n_segments > 1:
        from deepwave._plan import plan

        prepared = plan(
            propagator,
            *model_args,
            grid_spacing,
            dt,
            **source_amplitudes,
            initial_state=initial_state,
            **kwargs,
        )
        kwargs = {**kwargs, "max_vel": prepared.info.max_vel}
        _validate_step_ratio(
            model_args,
            grid_spacing,
            dt,
            kwargs.get("max_vel"),
            kwargs.get("courant_number"),
            "measure",
            kwargs,
        )

    freqs_by_measurement = [list(m.frequencies) for m in measurements]
    for freqs in freqs_by_measurement:
        if any(not math.isfinite(float(f)) for f in freqs):
            raise _DeepwaveValueError("RunningDFT frequencies must be finite.")
    accumulators: list[torch.Tensor | None] = [None] * len(measurements)

    if on_wavefield and initial_state is not None and nt > 0:
        zero_sources = {k: v[..., :0] for k, v in source_amplitudes.items()}
        out0: _PropagatorOutput = propagator(
            *model_args,
            grid_spacing,
            dt,
            **zero_sources,
            initial_state=initial_state,
            **{k: v for k, v in kwargs.items() if k != "nt"},
        )
        for mi, target in enumerate(targets):
            if target in state_field_names or target in boundary_targets:
                x0 = (
                    out0.auxiliary_state[target]
                    if target in boundary_targets
                    else getattr(out0, target)
                )
                real_dtype = (
                    x0.dtype
                    if torch.is_floating_point(x0)
                    else torch.get_default_dtype()
                )
                kernel0 = _dft_kernel(
                    freqs_by_measurement[mi], 0, 1, dt, real_dtype, x0.device
                )
                accumulators[mi] = x0.to(kernel0.dtype).unsqueeze(-1) * kernel0.reshape(
                    *([1] * x0.dim()), -1
                )

    def accumulate(cumulative_step: int, out: _PropagatorOutput) -> None:
        for mi, target in enumerate(targets):
            x = (
                out.auxiliary_state[target]
                if target in boundary_targets
                else getattr(out, target)
            )
            if target in state_field_names or target in boundary_targets:
                real_dtype = (
                    x.dtype if torch.is_floating_point(x) else torch.get_default_dtype()
                )
                complex_dtype = (
                    torch.complex128 if real_dtype == torch.float64 else torch.complex64
                )
                # Pre-step alignment: segment k finishes at t = cumulative_step * dt.
                # Samples t = 0..nt-1 match receiver_amplitudes[..., 0..nt-1] exactly
                # (t = 0 is accumulated from initial_state above, or 0 from rest;
                # t = 1..nt-1 come from cumulative_step < nt).
                if cumulative_step < nt:
                    kernel = _dft_kernel(
                        freqs_by_measurement[mi],
                        cumulative_step,
                        1,
                        dt,
                        real_dtype,
                        x.device,
                    )
                    contrib = x.to(kernel.dtype).unsqueeze(-1) * kernel.reshape(
                        *([1] * x.dim()), -1
                    )
                else:
                    if accumulators[mi] is None:
                        accumulators[mi] = torch.zeros(
                            (*x.shape, len(freqs_by_measurement[mi])),
                            dtype=complex_dtype,
                            device=x.device,
                        )
                    continue
            else:
                real_dtype = (
                    x.dtype if torch.is_floating_point(x) else torch.get_default_dtype()
                )
                complex_dtype = (
                    torch.complex128 if real_dtype == torch.float64 else torch.complex64
                )
                if x.numel() == 0 or x.shape[-1] == 0:
                    # Preserve [n_shots, n_receivers, n_freq] shape and autograd
                    # connectivity even when there are 0 receivers or 0 steps.
                    if accumulators[mi] is None:
                        empty_acc = torch.zeros(
                            (*x.shape[:-1], len(freqs_by_measurement[mi])),
                            dtype=complex_dtype,
                            device=x.device,
                        )
                        if x.requires_grad:
                            empty_acc = empty_acc + x.sum().to(complex_dtype) * 0
                        accumulators[mi] = empty_acc
                    continue
                seg_len = x.shape[-1]
                kernel = _dft_kernel(
                    freqs_by_measurement[mi],
                    cumulative_step - seg_len,
                    seg_len,
                    dt,
                    real_dtype,
                    x.device,
                )
                contrib = torch.einsum("srt,ft->srf", x.to(kernel.dtype), kernel)
            acc = accumulators[mi]
            accumulators[mi] = contrib if acc is None else acc + contrib

    final_output: _PropagatorOutput | None = _run_segments(
        propagator,
        model_args,
        grid_spacing,
        dt,
        source_amplitudes,
        n_segments,
        initial_state=initial_state,
        segment_callback=accumulate,
        storage_mode="device",
        combine=False,
        **kwargs,
    )

    sample_src = next(iter(source_amplitudes.values()))
    fallback_complex = (
        torch.complex128 if sample_src.dtype == torch.float64 else torch.complex64
    )
    results = [
        acc
        if acc is not None
        else torch.zeros(
            0,
            0,
            len(list(measurements[mi].frequencies)),
            dtype=fallback_complex,
            device=sample_src.device,
        )
        for mi, acc in enumerate(accumulators)
    ]
    return MeasureResult(tuple(results), final_output if return_output else None)


def boundary_surface_locations(box: Sequence[tuple[int, int]]) -> torch.Tensor:
    """Integer cell coordinates of the surface (faces) of a rectangular box.

    Stability: provisional (see :doc:`/stability`).

    Enumerates every cell lying on the boundary faces of the axis-aligned box
    ``box`` (each dimension given as a ``(start, stop)`` half-open range, in model
    cell indices). Corner and edge cells appear exactly once. The result is the
    dense receiver/source set for :func:`record_boundary` / :func:`reinject_boundary`.

    Args:
        box: A sequence of ``ndim`` ``(start, stop)`` tuples giving the box extent
            in model cell indices (half-open: cells ``start .. stop - 1``).

    Returns:
        An integer tensor of shape ``[n_surface, ndim]`` of the surface cell
        coordinates.
    """
    if isinstance(box, (str, bytes)) or not isinstance(box, Sequence):
        raise _DeepwaveTypeError("box must be a sequence of (start, stop) int pairs.")
    if not box:
        raise _DeepwaveValueError("box must be non-empty.")
    bounds: list[tuple[int, int]] = []
    for d, entry in enumerate(box):
        if (
            isinstance(entry, (str, bytes))
            or not isinstance(entry, Sequence)
            or len(entry) != 2
        ):
            raise _DeepwaveValueError(f"box[{d}] must be a (start, stop) pair of ints.")
        s0 = _check_strict_int(entry[0], f"box[{d}][0]")
        s1 = _check_strict_int(entry[1], f"box[{d}][1]")
        bounds.append((s0, s1))
    ndim = len(bounds)
    for d, (s0, s1) in enumerate(bounds):
        if s1 < s0:
            raise _DeepwaveValueError(f"box[{d}] has stop ({s1}) < start ({s0}).")
    if any(s1 == s0 for s0, s1 in bounds):
        return torch.empty((0, ndim), dtype=torch.long)

    parts: list[torch.Tensor] = []
    for d, (s0, s1) in enumerate(bounds):
        for fv in [s0] if s1 - s0 == 1 else [s0, s1 - 1]:
            axis_tensors: list[torch.Tensor] = []
            empty_face = False
            for k, (k0, k1) in enumerate(bounds):
                if k == d:
                    axis_tensors.append(torch.tensor([fv], dtype=torch.long))
                elif k < d:
                    if k1 - 1 <= k0 + 1:
                        empty_face = True
                        break
                    axis_tensors.append(torch.arange(k0 + 1, k1 - 1, dtype=torch.long))
                else:
                    axis_tensors.append(torch.arange(k0, k1, dtype=torch.long))
            if empty_face:
                continue
            grids = torch.meshgrid(*axis_tensors, indexing="ij")
            parts.append(torch.stack([g.reshape(-1) for g in grids], dim=-1))
    if not parts:
        return torch.empty((0, ndim), dtype=torch.long)
    return torch.cat(parts, dim=0).contiguous()


def _resolve_receiver_target(
    caller: str,
    propagator: Callable[..., Any],
    ndim: int,
    channel: str | None,
    receiver_kwarg: str | None,
    output_name: str | None,
) -> tuple[str, str]:
    if channel is not None and (receiver_kwarg is not None or output_name is not None):
        raise _DeepwaveValueError(
            f"{caller}: pass either channel= or the explicit "
            "receiver_kwarg=/output_name= overrides, not both. channel= "
            "resolves them both through deepwave.spec()."
        )
    spec = deepwave.spec(propagator)
    resolved = channel if channel is not None else spec.receiver_channels(ndim)[0]
    if receiver_kwarg is None:
        receiver_kwarg = spec.receiver_locations_kwarg(resolved)
    if output_name is None:
        output_name = spec.receiver_output_name(resolved)
    return receiver_kwarg, output_name


def record_boundary(
    propagator: Callable[..., Any],
    model_args: Sequence[torch.Tensor],
    grid_spacing: float | int | Sequence[float],
    dt: float,
    source_amplitudes: torch.Tensor,
    source_locations: torch.Tensor,
    box: Sequence[tuple[int, int]],
    *,
    channel: str | None = None,
    source_channel: str | None = None,
    receiver_kwarg: str | None = None,
    output_name: str | None = None,
    **kwargs: Any,
) -> BoundaryRecording:
    """Record the wavefield on a rectangular surface with dense receivers.

    Stability: provisional (see :doc:`/stability`).

    Places a receiver at every cell on the faces of ``box`` (via
    :func:`boundary_surface_locations`) and runs the propagator, returning the
    recorded surface traces and the surface cell coordinates. The source traces
    supplied by the caller excite the selected source channel.

    Use the same explicit ``pml_freq`` when comparing this run with a replay
    run, so their absorbing boundaries have the same configuration.

    Args:
        propagator: A Deepwave propagator function -- any that
            :func:`deepwave.spec` accepts.
        model_args: Model tensors in positional order.
        grid_spacing: Grid spacing.
        dt: Time step.
        source_amplitudes: Source amplitudes ``[shot, source, nt]``.
        source_locations: Source locations ``[shot, source, ndim]``.
        box: The recording surface, as ``(start, stop)`` per dimension.
        channel: The receiver channel to record, e.g. ``"u"`` on
            :func:`deepwave.scalar`, ``"p"`` on :func:`deepwave.elastic`.
            Both the receiver keyword and the output field are resolved from
            it through :func:`deepwave.spec`, so callers name a channel --
            which is stable -- rather than a keyword spelling, which is not.
            Defaults to the propagator's first receiver channel, which is
            ``"u"`` on ``scalar`` and reproduces this function's original
            behaviour exactly.
        source_channel: The source channel to excite, resolved independently
            of ``channel``. Defaults to the propagator's first source channel
            for the dimension of ``box``. For example, use ``"volume_rate"``
            for the acoustic Born background source.
        receiver_kwarg: An explicit override of the receiver-locations
            keyword, for anything the spec cannot express. Passing it
            together with ``channel`` raises.
        output_name: An explicit override of the output field holding the
            recorded traces. Passing it together with ``channel`` raises.
        **kwargs: Remaining propagator keyword arguments.

    Returns:
        A :class:`BoundaryRecording`, a named
        ``(recording, surface_locations)`` tuple where ``recording`` has shape
        ``[shot, n_surface, nt]`` and ``surface_locations`` is
        ``[n_surface, ndim]`` -- the two arguments
        :func:`reinject_boundary` takes, in that order.
    """
    ndim = len(box)
    receiver_kwarg, output_name = _resolve_receiver_target(
        "record_boundary", propagator, ndim, channel, receiver_kwarg, output_name
    )
    spec = deepwave.spec(propagator)
    resolved_source = (
        source_channel if source_channel is not None else spec.source_channels(ndim)[0]
    )
    surface = boundary_surface_locations(box)
    recv_locations = (
        surface.unsqueeze(0).expand(source_amplitudes.shape[0], -1, -1).contiguous()
    )
    out = propagator(
        *model_args,
        grid_spacing,
        dt,
        **{
            spec.source_amplitudes_kwarg(resolved_source): source_amplitudes,
            spec.source_locations_kwarg(resolved_source): source_locations,
            receiver_kwarg: recv_locations,
        },
        **kwargs,
    )
    return BoundaryRecording(getattr(out, output_name), surface)


def reinject_boundary(
    propagator: Callable[..., Any],
    model_args: Sequence[torch.Tensor],
    grid_spacing: float | int | Sequence[float],
    dt: float,
    recording: torch.Tensor,
    surface_locations: torch.Tensor,
    *,
    channel: str | None = None,
    amplitude_scale: float = 1.0,
    **kwargs: Any,
) -> _PropagatorOutput:
    """Replay boundary traces as sources at the supplied surface cells.

    Stability: provisional (see :doc:`/stability`).

    This helper multiplies the supplied traces by ``amplitude_scale`` and uses
    them as source amplitudes at the supplied surface cells. It applies no
    boundary-integral weights, normal derivatives, dipole terms, or automatic
    conversion from recorded-field units to source units. It does not in
    general reconstruct the original field or preserve its phase or amplitude.

    Use the same explicit ``pml_freq`` when comparing the recording and replay
    runs, so their absorbing boundaries have the same configuration.

    Args:
        propagator: A Deepwave propagator function.
        model_args: Model tensors for the replay run.
        grid_spacing: Grid spacing.
        dt: Time step.
        recording: Boundary recording ``[shot, n_surface, nt]`` from
            :func:`record_boundary`.
        surface_locations: Surface cell coordinates ``[n_surface, ndim]``.
        channel: The physical channel to inject into, e.g. ``"u"`` on
            :func:`deepwave.scalar`, ``"pressure_rate"`` on
            :func:`deepwave.elastic`. The
            source amplitude and location keywords are resolved from it
            through :func:`deepwave.spec`, so this works on every propagator
            rather than only the ones that spell their source keywords the
            way ``scalar`` does. Defaults to the propagator's first source
            channel, reproducing this function's original behaviour on
            ``scalar``.
        amplitude_scale: A scalar multiplying the supplied traces before
            injection. Default ``1.0``.
        **kwargs: Remaining propagator keyword arguments.

    Returns:
        The propagator output of the replay run.
    """
    spec = deepwave.spec(propagator)
    resolved = (
        channel
        if channel is not None
        else spec.source_channels(surface_locations.shape[-1])[0]
    )
    src_locations = (
        surface_locations.unsqueeze(0).expand(recording.shape[0], -1, -1).contiguous()
    )
    return cast(
        "_PropagatorOutput",
        propagator(
            *model_args,
            grid_spacing,
            dt,
            **{
                spec.source_amplitudes_kwarg(resolved): recording * amplitude_scale,
                spec.source_locations_kwarg(resolved): src_locations,
            },
            **kwargs,
        ),
    )
