"""Segmented propagation helpers shared by Deepwave's checkpointing features.

This module adds an *additive* storage strategy for the backward pass of the
Deepwave propagators: instead of storing a forward-wavefield snapshot at every
time step (the ``storage_mode="device"`` / ``"cpu"`` / ``"disk"`` behaviour),
the propagation is split into ``n_segments`` contiguous segments in time and
each segment is threaded to the next via ``initial_state``. Wrapping each
segment in ``torch.utils.checkpoint`` (non-reentrant mode by default) -- which
:func:`run_segments` does for you with ``checkpoint=True`` --
recomputes a segment's forward pass on demand during the backward pass instead
of keeping every segment's activations alive at once, trading extra forward
compute for a large reduction in backward-pass memory: the classic time/memory
trade-off that makes single-device 3-D FWI feasible when ``nt`` is large. See
``docs/example_checkpointing.rst`` for the worked recipe and
:func:`run_segments`'s docstring for the underlying driver.

Exactness
---------
A run split with :func:`run_segments` uses the same whole-trace source
upsampling and receiver downsampling as the equivalent combined run, and
:func:`snapshots` inherits that. Forward values and gradients agree within
floating-point rounding for the same configuration. Bitwise equality is not
unconditional: segment boundaries and checkpoint recomputation can change
the order in which floating-point contributions accumulate. An omitted
``max_vel`` is resolved by the propagator's own preparation
before the whole record is resampled, including heterogeneous and attenuation
CFL bounds. :func:`deepwave.wavefields.measure` still requires
``step_ratio == 1`` for a segmented measurement, because its streaming DFT is
defined on user-rate samples.

A caller driving segments in its *own* outer loop (calling ``run_segments`` or
a propagator once per segment) must still pre-upsample the source itself, with
:func:`deepwave.discretisation.cfl_condition_n` and
:func:`deepwave.discretisation.upsample`, and downsample the concatenated
receiver output at the end (see ``docs/usage.rst``); that bracketing cannot be
done from inside a single segment's call. See :doc:`/design/checkpointing` for
why, and for the alternatives that were considered and rejected.

Public API
----------
* :func:`run_segments` -- the segment driver, with a per-boundary
  ``segment_callback``, optional per-segment ``torch.utils.checkpoint`` wrapping
  (``checkpoint=True``, the standard way to bound backward-pass
  memory), and automatic whole-trace resampling at ``step_ratio > 1``. Reused by
  :func:`snapshots` and :func:`deepwave.wavefields.measure`. Under
  ``checkpoint=True`` the PML memory-variable fields of the state
  threaded between segments are stored as their two per-axis boundary slabs
  rather than full-size, which shrinks the dominant
  ``n_segments x auxiliary-state`` term of checkpointed peak memory without
  changing any value or gradient.
* :func:`snapshots` -- differentiable intermediate wavefield snapshots at chosen
  outer steps, threaded through the autograd graph. Returns a
  :class:`SnapshotResult`.
"""

import contextlib
import dataclasses
import importlib
import inspect
import math
import operator
from collections.abc import Callable, Container, Iterator, Mapping, Sequence
from typing import Any, Literal, NamedTuple, cast

import torch
import torch.utils.checkpoint

from deepwave._engine import (
    AuxiliaryState as _AuxiliaryState,
)
from deepwave._engine import (
    ContinuationOriginError as _ContinuationOriginError,
)
from deepwave._engine import (
    PropagatorSpec as _PropagatorSpec,
)
from deepwave._engine import (
    _stored_region_text,
)
from deepwave._engine import (
    apply_autograd as _apply_autograd,
)
from deepwave._engine import (
    auxiliary_state_of as _auxiliary_state_of,
)
from deepwave._engine import (
    collapse_auxiliary_state_values as _collapse_auxiliary_state_values,
)
from deepwave._engine import (
    enable_grad as _enable_grad,
)
from deepwave._engine import (
    expand_channel_mappings as _expand_channel_mappings,
)
from deepwave._engine import (
    flat_state as _flat_state,
)
from deepwave._engine import (
    inherited_max_vel as _inherited_max_vel,
)
from deepwave._engine import (
    inherited_pml_freq as _inherited_pml_freq,
)
from deepwave._engine import (
    normalize_compat_kwargs as _normalize_compat_kwargs,
)
from deepwave._engine import (
    receiver_output_names as _receiver_output_names,
)
from deepwave._engine.discretise import (
    _infer_pml_freq,
    _InferredPmlFreq,
)
from deepwave._engine.discretise import (
    active_source_amplitudes as _active_source_amplitudes,
)
from deepwave._engine.discretise import (
    cfl_condition_n as _cfl_condition_n,
)
from deepwave._engine.discretise import (
    downsample as _downsample,
)
from deepwave._engine.discretise import (
    fit_source_amplitudes_to_nt as _fit_source_amplitudes_to_nt,
)
from deepwave._engine.discretise import (
    set_accuracy as _set_accuracy,
)
from deepwave._engine.discretise import (
    set_grid_spacing as _set_grid_spacing,
)
from deepwave._engine.discretise import (
    set_nt as _set_nt,
)
from deepwave._engine.discretise import (
    set_pml_width as _set_pml_width,
)
from deepwave._engine.discretise import (
    upsample as _upsample,
)
from deepwave._engine.discretise import (
    warn_pml_freq_migration as _warn_pml_freq_migration,
)
from deepwave._engine.memory import _propagator_user_model_names
from deepwave._engine.revolve import (
    binomial_forward_checkpoints as _binomial_forward_checkpoints,
)
from deepwave._engine.revolve import (
    revolve_split as _revolve_split,  # noqa: F401
)
from deepwave._engine.revolve import (
    run_revolve_reverse as _run_revolve_reverse,
)
from deepwave._engine.runtime import (
    resolved_model_gradient_stride as _resolved_model_gradient_stride,
)
from deepwave._engine.runtime import unpack_blocks as _unpack_blocks
from deepwave._engine.validation import (
    check_q_n_mechanisms as _check_q_n_mechanisms,
)
from deepwave._engine.validation import (
    check_strict_int as _check_strict_int,
)
from deepwave._exceptions import (
    DeepwaveRuntimeError as _DeepwaveRuntimeError,
)
from deepwave._exceptions import (
    DeepwaveTypeError as _DeepwaveTypeError,
)
from deepwave._exceptions import (
    DeepwaveValueError as _DeepwaveValueError,
)
from deepwave._storage import (
    STORAGE_DEFAULT as _STORAGE_DEFAULT,
)
from deepwave._storage import (
    Storage as _Storage,
)
from deepwave._storage import (
    resolve_storage_arguments as _resolve_storage_arguments,
)
from deepwave._storage import (
    resolved_storage_for_device as _resolved_storage_for_device,
)
from deepwave.types import (
    InitialState as _InitialState,
)
from deepwave.types import (
    PropagatorOutput as _PropagatorOutput,
)
from deepwave.types import (
    StorageLike as _StorageLike,
)
from deepwave.types import (
    StorageMode as _StorageMode,
)
from deepwave.types import (
    StoragePath as _StoragePath,
)

__all__ = ["SnapshotResult", "revolve", "run_segments", "snapshots"]


class SnapshotResult(NamedTuple):
    """The result of :func:`deepwave.checkpointing.snapshots`.

    A named two-tuple, so ``combined, snaps = snapshots(...)`` and
    ``result.snapshots`` both read naturally.

    Stability: provisional (see :doc:`/stability`).

    Attributes:
        output: The whole propagation's
            :class:`~deepwave.PropagatorOutput`, as a direct call would
            return it.
        snapshots: A mapping from each requested outer step to that step's
            ``{wavefield_name: tensor}`` wavefield state.

    """

    output: _PropagatorOutput
    snapshots: dict[int, dict[str, torch.Tensor]]


_SEGMENT_DRIVER_RESERVED: tuple[str, ...] = (
    "checkpoint",
    "checkpoint_device",
    "use_reentrant",
    "schedule",
    "max_checkpoints",
)
_SEGMENT_DRIVER_SURVEY_RESERVED: tuple[str, ...] = (
    "sources",
    "receivers",
    "bg_receivers",
)
_SEGMENT_DRIVER_RENAMED: dict[str, str] = {
    "callback": "segment_callback",
    "checkpoint_use_reentrant": "use_reentrant",
    "slab_pml": "_slab_pml",
    "checkpoint_slab_pml": "_slab_pml",
}
_STEP_RATIO_REMEDIES: dict[str, str] = {
    "measure": (
        "to use a segmented measurement, or pass n_segments=1 for a "
        "receiver-only measurement (a single-segment run has no step_ratio "
        "restriction)"
    ),
}


def _normalize_segment_compat(
    spec_name: str,
    source_amplitudes: Mapping[str, torch.Tensor],
    optional_model_args: Mapping[str, torch.Tensor] | None,
    kwargs: dict[str, Any],
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor] | None]:
    """Translate v0.1.0-deprecated spellings once before segmenting."""
    if not isinstance(source_amplitudes, Mapping):
        raise _DeepwaveTypeError(
            "source_amplitudes must be a mapping from source channel name to "
            f"torch.Tensor, got {type(source_amplitudes).__name__}."
        )
    amps = dict(source_amplitudes)
    opt_args = dict(optional_model_args) if optional_model_args is not None else None
    if spec_name == "scalar_born" and opt_args is not None and "scatter" in opt_args:
        sc = opt_args.pop("scatter")
        if opt_args.get("dv") is not None or kwargs.get("dv") is not None:
            raise _DeepwaveValueError("Specify either dv or scatter, not both.")
        from deepwave._exceptions import warn_deprecated_name

        warn_deprecated_name("scatter", "dv", stacklevel=3)
        opt_args["dv"] = sc
    if (
        spec_name == "scalar_born"
        and "scatter" in kwargs
        and kwargs["scatter"] is not None
        and opt_args is not None
        and opt_args.get("dv") is not None
    ):
        raise _DeepwaveValueError("Specify either dv or scatter, not both.")
    if "source_amplitudes_p" in amps:
        p_probe: dict[str, Any] = {
            "source_amplitudes_p": amps.pop("source_amplitudes_p")
        }
        for key in list(amps):
            p_probe[key] = amps[key]
        _normalize_compat_kwargs(spec_name, p_probe)
        amps = p_probe
    _normalize_compat_kwargs(spec_name, kwargs)
    if kwargs.get("backend") == "torch_compile":
        from deepwave._engine.runtime import (
            _CompatBackendStr,
            _warn_torch_compile_deprecated,
        )

        if not isinstance(kwargs["backend"], _CompatBackendStr):
            _warn_torch_compile_deprecated(stacklevel=4)
            kwargs["backend"] = _CompatBackendStr("torch_compile")
    return amps, opt_args


def _absorb_survey_kwargs(
    propagator: Callable[..., Any],
    kwargs: dict[str, Any],
    source_amplitudes: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Resolves a survey given in the propagator's own call forms.

    A segment driver's ``source_amplitudes=`` mapping is the *driver's*
    spelling of the survey, because the driver is what slices it. That is no
    reason for the propagator's own spellings to be refused: a caller who
    writes ``sources={"p": (amp, loc)}`` for a direct call should be able to
    write it here, and a caller who writes the flat
    ``source_amplitudes_p=``/``source_locations_p=`` keywords should too.

    Both are accepted by resolving them the way the propagator itself would
    -- through :func:`deepwave._engine.expand_channel_mappings`, so the
    duplicate-spelling and unknown-channel errors are the ones a direct call
    gives -- and then lifting the resulting amplitudes out of the forwarded
    keywords into the mapping the driver slices. What each segment receives
    is therefore always the flat locations plus its own slice of the
    amplitudes, exactly as before; only the spellings the caller may use
    have widened.

    Args:
        propagator: The propagator being segmented, whose spec names its
            channels.
        kwargs: The keywords destined for each segment. Modified in place:
            the mappings are removed, their flat equivalents added, and the
            amplitude entries removed.
        source_amplitudes: The driver's own amplitude mapping.

    Returns:
        The amplitude mapping the driver should slice: ``source_amplitudes``
        plus any amplitudes recovered from ``kwargs``, fitted to the whole-run
        ``nt`` if supplied. That keyword is consumed here so it cannot pad or
        truncate each segment separately.

    Raises:
        DeepwaveValueError: If a channel is given in both forms.
        DeepwaveTypeError: If a mapping value has the wrong shape.

    """
    mappings = {
        name: kwargs.pop(name)
        for name in _SEGMENT_DRIVER_SURVEY_RESERVED
        if name in kwargs
    }
    if any(value is not None for value in mappings.values()):
        _expand_channel_mappings(_get_spec(propagator), kwargs, **mappings)
    amplitudes = dict(source_amplitudes)
    for name in list(kwargs):
        if not name.startswith("source_amplitudes"):
            continue
        value = kwargs.pop(name)
        if value is None:
            continue
        if name in amplitudes:
            raise _DeepwaveValueError(
                f"{name} was given both as {name}= and as an entry of "
                "source_amplitudes=. Give it once."
            )
        amplitudes[name] = value
    nt = kwargs.pop("nt", None)
    if nt is not None:
        nt = _set_nt(nt, list(amplitudes.values()), 1)
        fitted = _fit_source_amplitudes_to_nt(list(amplitudes.values()), nt)
        amplitudes = {
            name: cast("torch.Tensor", value)
            for name, value in zip(amplitudes, fitted, strict=True)
        }
    return amplitudes


def _reject_renamed_kwargs(kwargs: Mapping[str, Any], func_name: str) -> None:
    """Raises for a keyword this function used to have, naming its replacement.

    Also refuses ``checkpoint_segments=``, which is not a rename but a
    collision: it is the propagator's own spelling of the segmentation this
    function is performing, and forwarding it would nest one segmentation
    inside the other.

    Args:
        kwargs: The keywords destined for the propagator.
        func_name: The name to blame, which is this function rather than the
            propagator.

    Raises:
        DeepwaveTypeError: If any retired or colliding keyword is present.

    """
    for old, new in _SEGMENT_DRIVER_RENAMED.items():
        if old in kwargs:
            raise _DeepwaveTypeError(
                f"{func_name}() has no {old}= argument: it is now {new}=. "
                f"Pass {new}= instead. (The propagator has no {old}= either, "
                "so leaving this to be forwarded would blame the propagator "
                "for a keyword you typed here.)"
            )
    if "checkpoint_segments" in kwargs:
        raise _DeepwaveTypeError(
            f"{func_name}() has no checkpoint_segments= argument: it is "
            "already the segment driver, and the number of segments is "
            "n_segments= (or seg_lengths=). The propagator does have "
            "checkpoint_segments=, so forwarding this would make every "
            f"segment of the {func_name}() run segment itself again -- "
            "n_segments=a with checkpoint_segments=b would quietly run a*b "
            "segments. Pass the total segment count as n_segments=."
        )


def _get_spec(propagator: Callable[..., Any]) -> _PropagatorSpec:
    """Returns the :class:`PropagatorSpec` for a public propagator function.

    Deepwave-internal API consumed across modules (checkpointing.py,
    wavefields.py); not a public interface.
    """
    from deepwave._engine import PropagatorModule

    if isinstance(propagator, (type, PropagatorModule)) or not callable(propagator):
        raise _DeepwaveTypeError(
            f"{propagator!r} is not a Deepwave propagator function; pass the "
            "functional entry point (e.g. deepwave.scalar)."
        )
    mod_name = getattr(propagator, "__module__", None)
    if not isinstance(mod_name, str):
        raise _DeepwaveTypeError(
            f"{propagator!r} does not look like a Deepwave propagator function."
        )
    module = importlib.import_module(mod_name)
    spec = getattr(module, "SPEC", None)
    if (
        not isinstance(spec, _PropagatorSpec)
        or getattr(module, spec.name, None) is not propagator
    ):
        raise _DeepwaveTypeError(
            f"{propagator!r} does not look like a Deepwave propagator function "
            "(its module has no PropagatorSpec named SPEC). revolve(), "
            "snapshots(), run_segments(), and deepwave.wavefields.measure() "
            "operate on any Deepwave propagator whose module exposes one -- "
            "currently every propagator deepwave provides."
        )
    return spec


def _ndim_of(
    model_args: Sequence[torch.Tensor],
    kwargs: Mapping[str, Any] | None = None,
) -> int:
    """Number of spatial dimensions of the propagation.

    Determined the way the propagators themselves determine it (see
    :func:`deepwave._engine.validation.get_ndim`): from the trailing dimension of a
    location argument (``source_locations``, ``receiver_locations_y``, ...) in
    ``kwargs``. A model tensor cannot be used, because the propagators accept
    models that are either unbatched (``ndim`` dimensions, shared by every shot)
    or batched per shot (``ndim + 1`` dimensions), so a three-dimensional model
    may equally be a batched 2-D model or an unbatched 3-D one. A
    :class:`deepwave.Hicks` interpolator passed in place of a location tensor
    carries the same information in its interpolated locations, as it does for
    the propagators. ``grid_spacing`` cannot be used either, as it may be a
    single value (meaning equal spacing in every dimension), which would be
    indistinguishable from a 1-D grid.

    The model tensors are only used when no location argument is provided, in
    which case they are taken to be unbatched: a batched model without any
    location argument could not be propagated at all, since the propagators
    would themselves be unable to determine the number of dimensions.

    Deepwave-internal API consumed across modules (checkpointing.py,
    wavefields.py); not a public interface.
    """
    if not model_args:
        raise _DeepwaveValueError("at least one model tensor is required.")
    for name, value in (kwargs or {}).items():
        if "locations" not in name or value is None:
            continue
        locations = value
        if not isinstance(locations, torch.Tensor):
            get_locations = getattr(locations, "get_locations", None)
            if not callable(get_locations):
                continue
            locations = get_locations()
        if isinstance(locations, torch.Tensor) and locations.dim() > 0:
            return int(locations.shape[-1])
    return model_args[0].dim()


def _segment_lengths(nt: int, n_segments: int) -> list[int]:
    """Splits ``nt`` time steps into ``n_segments`` near-equal contiguous parts.

    The first ``nt % n_segments`` segments are one step longer. Because
    continuation is bit-exact at any boundary when ``step_ratio == 1`` -- which
    :func:`run_segments` arranges for every segment, by driving them at the
    internal time step when the user ``dt`` needs sub-stepping -- the split need
    not be even.
    """
    n_segments = _check_strict_int(n_segments, "n_segments", min_value=1)
    if n_segments > nt:
        raise _DeepwaveValueError(
            f"n_segments ({n_segments}) cannot exceed the number of time steps "
            f"({nt}); each segment must contain at least one step."
        )
    base, extra = divmod(nt, n_segments)
    return [base + (1 if i < extra else 0) for i in range(n_segments)]


def _nt_of(source_amplitudes: Mapping[str, torch.Tensor]) -> int:
    """Number of time steps shared by every source-amplitude tensor.

    All source-amplitude tensors define the propagation length through their last
    (time) dimension and must agree; raises a clear error if they do not. Callers
    guarantee ``source_amplitudes`` is non-empty (they validate that first).

    Deepwave-internal API consumed across modules (checkpointing.py,
    wavefields.py); not a public interface.
    """
    nts = {name: t.shape[-1] for name, t in source_amplitudes.items()}
    nt = next(iter(nts.values()))
    if any(v != nt for v in nts.values()):
        raise _DeepwaveValueError(
            f"all source-amplitude tensors must share the same time length; got {nts}."
        )
    return nt


def _validate_step_ratio(
    model_args: Sequence[torch.Tensor],
    grid_spacing: float | int | Sequence[float],
    dt: float,
    max_vel: float | None,
    courant_number: float | None,
    func_name: str,
    kwargs: Mapping[str, Any] | None = None,
) -> None:
    """Raises unless ``step_ratio == 1`` for this call (see module exactness note).

    ``max_vel`` must already be resolved by the propagator's own preparation.
    Raw material magnitudes are not a wavespeed bound: their units differ,
    and a weighted heterogeneous stencil can exceed pointwise speeds.

    ``func_name`` is the caller's own name (currently only ``"measure"``), used
    both to name it in the message and to select an appropriate remedy from
    :data:`_STEP_RATIO_REMEDIES` (see its comment).

    ``kwargs`` are the propagator keyword arguments, used only to determine the
    number of spatial dimensions (see :func:`_ndim_of`), which sets how a single
    ``grid_spacing`` value is expanded and hence the CFL bound.

    Deepwave-internal API consumed across modules (checkpointing.py,
    wavefields.py); not a public interface.
    """
    ndim = _ndim_of(model_args, kwargs)
    gs = _set_grid_spacing(grid_spacing, ndim)
    if max_vel is None:
        raise _DeepwaveValueError("Resolve max_vel before validating segmentation.")
    _, step_ratio = _cfl_condition_n(
        gs, dt, float(max_vel), courant_number=courant_number
    )
    if step_ratio != 1:
        remedy = _STEP_RATIO_REMEDIES.get(func_name, "to avoid internal sub-stepping")
        raise _DeepwaveValueError(
            f"{func_name}() requires "
            f"step_ratio == 1, but this call has step_ratio == {step_ratio} "
            "(the user dt is being internally sub-stepped to satisfy the CFL "
            "condition). Segmented propagation only reproduces an unsegmented "
            "run -- forward values and gradients alike -- when step_ratio == "
            "1, because the source amplitudes are resampled to the internal time "
            "step with a global FFT that does not decompose across segment "
            "boundaries. Reduce dt (so that dt <= courant_number * min(dx) / "
            f"max_vel and no sub-stepping is needed) {remedy}."
        )


def _ordered_source_names(
    propagator: Callable[..., Any],
    source_amplitudes: Mapping[str, torch.Tensor],
) -> list[str]:
    try:
        declared = list(inspect.signature(propagator).parameters)
    except (TypeError, ValueError):
        declared = []
    pos = {name: i for i, name in enumerate(declared)}
    return sorted(source_amplitudes, key=lambda n: pos.get(n, len(pos)))


def _active_source_order(
    propagator: Callable[..., Any],
    source_amplitudes: Mapping[str, torch.Tensor],
    kwargs: Mapping[str, Any],
) -> list[torch.Tensor | None]:
    """Return active, masked source amplitudes in canonical propagator order."""
    names = _ordered_source_names(propagator, source_amplitudes)
    amplitudes = [source_amplitudes[n] for n in names]
    locations = [
        kwargs.get(n.replace("source_amplitudes", "source_locations", 1)) for n in names
    ]
    active = _active_source_amplitudes(amplitudes, locations)
    for i, name in enumerate(names):
        mask = kwargs.get(name.replace("source_amplitudes", "source_mask", 1))
        if mask is not None:
            if not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool:
                raise _DeepwaveValueError("source masks must have dtype torch.bool.")
            amp = active[i]
            if amp is not None:
                active[i] = amp.masked_fill(~mask.to(amp.device).unsqueeze(-1), 0)
    return active


def _split_sources(
    source_amplitudes: Mapping[str, torch.Tensor], seg_lengths: Sequence[int]
) -> list[dict[str, torch.Tensor]]:
    """Slice each source tensor along its trailing time dimension per segment."""
    per_segment: list[dict[str, torch.Tensor]] = [{} for _ in range(len(seg_lengths))]
    for name, tensor in source_amplitudes.items():
        for i, chunk in enumerate(torch.split(tensor, list(seg_lengths), dim=-1)):
            per_segment[i][name] = chunk
    return per_segment


@dataclasses.dataclass(frozen=True)
class _SegmentResampling:
    """Resolved whole-trace resampling for a multi-segment run at step_ratio > 1.

    ``dt`` is the internal time step each segment is driven with
    (user dt / step_ratio); the taper fields mirror the propagator kwargs of
    the same names and are applied to both the one-time source upsample and
    the one-time receiver downsample, exactly as a direct call applies them
    to its own internal resampling.
    """

    dt: float
    step_ratio: int
    freq_taper_frac: float
    time_pad_frac: float
    time_taper: bool

    def upsample(self, signal: torch.Tensor) -> torch.Tensor:
        """Upsample a source tensor from user rate to internal rate."""
        if signal.numel() == 0:
            return signal.new_zeros(
                *signal.shape[:-1], signal.shape[-1] * self.step_ratio
            )
        return _upsample(
            signal,
            self.step_ratio,
            freq_taper_frac=self.freq_taper_frac,
            time_pad_frac=self.time_pad_frac,
            time_taper=self.time_taper,
        )

    def downsample(self, signal: torch.Tensor) -> torch.Tensor:
        """Downsample a receiver tensor from internal rate to user rate."""
        if signal.numel() == 0:
            return signal
        return _downsample(
            signal,
            self.step_ratio,
            freq_taper_frac=self.freq_taper_frac,
            time_pad_frac=self.time_pad_frac,
            time_taper=self.time_taper,
        )


def _resolve_segment_resampling(
    grid_spacing: float | int | Sequence[float],
    dt: float,
    ndim: int,
    n_segments: int,
    kwargs: Mapping[str, Any],
) -> _SegmentResampling | None:
    """Resolves whole-trace resampling for a segmented run, or None if not needed.

    Returns ``None`` when the run needs no internal sub-stepping (``step_ratio
    == 1``, so each segment's own resampling is the identity and segmentation is
    already exact) or when there is only one segment (a single segment is a
    plain propagator call, whose own internal resampling is exact -- there is no
    segment boundary to protect).

    ``max_vel`` is resolved from the whole call before this helper runs, so
    the resampling uses exactly the speed chosen by the propagator.

    Deepwave-internal helper; not a public interface.
    """
    if n_segments < 2:
        return None
    gs = _set_grid_spacing(grid_spacing, ndim)
    max_vel = kwargs.get("max_vel")
    courant_number = kwargs.get("courant_number")
    if max_vel is None:
        raise _DeepwaveValueError("Resolve max_vel before segment resampling.")
    speed = abs(float(max_vel))
    inner_dt, step_ratio = _cfl_condition_n(
        gs, dt, speed, courant_number=courant_number
    )
    if step_ratio == 1:
        return None
    _, check = _cfl_condition_n(gs, inner_dt, speed, courant_number=courant_number)
    if check != 1:
        raise _DeepwaveRuntimeError(
            "the internally computed dt / step_ratio "
            f"({dt} / {step_ratio}) still fails the CFL check (it would itself "
            f"need step_ratio == {check}), which can only happen through "
            "floating-point rounding. Reduce dt slightly."
        )
    return _SegmentResampling(
        dt=inner_dt,
        step_ratio=step_ratio,
        freq_taper_frac=float(kwargs.get("freq_taper_frac", 0.0)),
        time_pad_frac=float(kwargs.get("time_pad_frac", 0.0)),
        time_taper=bool(kwargs.get("time_taper", False)),
    )


def _output_from_flat(
    spec: _PropagatorSpec,
    ndim: int,
    values: Mapping[str, torch.Tensor],
    fingerprint: _AuxiliaryState | None,
    info: Any | None,
    n_mechanisms: int = 1,
) -> _PropagatorOutput:
    """Rebuilds a public :class:`PropagatorOutput` from flat state tensors.

    The inverse of :func:`deepwave._engine.flat_state`: ``values`` is keyed by
    the internal wavefield names plus the receiver names, and the result is the
    propagator's public tuple -- in public order, under the public spellings --
    with the auxiliary-state block folded back into a single
    :class:`AuxiliaryState` carrying ``fingerprint``'s recorded run parameters.
    """
    state_names = spec.public_state_names(ndim, n_mechanisms)
    internal = spec.internal_state_name_map(ndim, n_mechanisms)
    folded = _collapse_auxiliary_state_values(
        state_names,
        [values[internal[n]] for n in state_names],
        spec._names_for_mechanisms(spec.auxiliary_state_names, ndim, n_mechanisms),  # noqa: SLF001
        lambda tensors: _AuxiliaryState._from_flat(tensors, fingerprint),  # noqa: SLF001
    )
    names = spec.output_names(ndim)
    folded.extend(values[n] for n in names[len(folded) :])
    return _PropagatorOutput(names, folded, info=info)


def _collect_active_grad_pairs(
    out_tensors: Sequence[torch.Tensor],
    grad_outputs: Sequence[torch.Tensor | None],
    tagged_inputs: Sequence[tuple[str, Sequence[torch.Tensor | None]]],
) -> tuple[
    list[torch.Tensor],
    list[torch.Tensor],
    list[torch.Tensor],
    list[tuple[str, int]],
]:
    """Filter outputs with non-None grads and inputs with ``requires_grad``."""
    active_outs: list[torch.Tensor] = []
    active_grads: list[torch.Tensor] = []
    for o, g in zip(out_tensors, grad_outputs, strict=True):
        if g is not None and o.requires_grad:
            active_outs.append(o)
            active_grads.append(g)
    active_ins: list[torch.Tensor] = []
    in_tags: list[tuple[str, int]] = []
    for kind, seq in tagged_inputs:
        for pos, t_opt in enumerate(seq):
            if t_opt is not None and t_opt.requires_grad:
                active_ins.append(t_opt)
                in_tags.append((kind, pos))
    return active_outs, active_grads, active_ins, in_tags


def _check_caller_state_keys(
    supplied: Mapping[str, Any],
    caller_state: Any,
    spec: _PropagatorSpec,
    state_names: Sequence[str],
    boundary_internal: Sequence[str],
    public_state_names: Mapping[str, str],
    receiver_names: Container[str],
) -> None:
    """Applies a propagator's ``initial_state`` key rules to a caller's bundle."""
    from deepwave._engine.state import validate_caller_initial_state_keys

    validate_caller_initial_state_keys(
        supplied,
        caller_state,
        spec.name,
        state_names,
        boundary_internal,
        public_state_names,
        receiver_names,
    )


def _combine_outputs(
    spec: _PropagatorSpec,
    ndim: int,
    final_output: _PropagatorOutput,
    receiver_chunks: list[dict[str, torch.Tensor]],
    resampling: _SegmentResampling | None = None,
    nt: int | None = None,
    requested_model_gradient_sampling_interval: int = 1,
) -> _PropagatorOutput:
    """Builds a combined :class:`PropagatorOutput` for the whole propagation.

    The wavefield (state) fields come from the last segment's output; the
    receiver-amplitude fields are the time-concatenation of every segment's
    receiver output. If ``resampling`` is given (the segments ran at the
    internal time step), the concatenated receiver trace is downsampled once,
    as a whole, back to the user rate -- mirroring what a direct call does to
    its own internal-rate receiver trace. State fields are never resampled.

    ``nt`` is the whole propagation's user-level step count. The metadata is
    otherwise the last segment's, which is right for every field of it except
    ``nt``: that one describes a segment, not the record, and would make
    ``out.info.nt`` disagree with the length of ``out``'s own receiver
    amplitudes. ``pml_freq`` needs no such correction -- :func:`run_segments`
    resolves it once from the whole source record and pins every segment to
    it, so the last segment's is the record's.
    """
    names = spec.output_names(ndim)
    receiver_names = _receiver_output_names(spec)
    final_map = final_output.as_dict()
    values: list[Any] = []
    for name in names:
        if name not in receiver_names:
            values.append(final_map[name])
        else:
            cat = torch.cat([rc[name] for rc in receiver_chunks], dim=-1)
            if cat.numel() == 0:
                values.append(
                    cat.reshape(
                        cat.shape[0], cat.shape[1], cat.shape[-1] if nt is None else nt
                    )
                )
            else:
                values.append(cat if resampling is None else resampling.downsample(cat))
    info = final_output.info
    if info is not None and nt is not None:
        if resampling is None:
            info = dataclasses.replace(info, nt=nt)
        else:
            info = dataclasses.replace(
                info,
                nt=nt,
                dt=info.internal_dt * resampling.step_ratio,
                step_ratio=resampling.step_ratio,
                model_gradient_sampling_interval=(
                    requested_model_gradient_sampling_interval
                ),
            )
    return _PropagatorOutput(names, values, info=info)


def _reject_storage_mode_kwarg(
    kwargs: dict[str, Any],
    func_name: str,
    names: Sequence[str] = ("storage_mode",),
) -> None:
    """Raises if any of ``names`` is present in ``kwargs``.

    ``func_name`` already controls these names itself (as an explicit
    parameter, or set internally); accepting one again from ``**kwargs``
    would be ambiguous, so every entry point that forwards arbitrary
    ``**kwargs`` to a propagator rejects them up front with this one shared
    message. ``names`` defaults to just ``"storage_mode"``; ``run_segments()``
    additionally reserves ``storage_path`` and ``storage_compression`` (it
    exposes all three as explicit parameters), so it passes all three here,
    while ``snapshots()``/``measure()`` add
    :data:`_SEGMENT_DRIVER_RESERVED` (the checkpointing parameters
    ``run_segments()`` names, which they set themselves) to theirs.
    """
    for name in names:
        if name in kwargs:
            raise _DeepwaveValueError(
                f"{func_name}() controls {name!r}; do not pass it in kwargs."
            )


@dataclasses.dataclass(frozen=True)
class _SlabSpec:
    """Kept-slab geometry for one per-axis PML memory variable (pml view)."""

    axis: int
    lo: int
    hi: int
    full: int


def _signature_default(propagator: Callable[..., Any], name: str) -> Any:
    param = inspect.signature(propagator).parameters.get(name)
    if param is None or param.default is inspect.Parameter.empty:
        return None
    return param.default


def _build_slab_plan(
    spec: _PropagatorSpec,
    propagator: Callable[..., Any],
    ndim: int,
    kwargs: Mapping[str, Any],
    state_names: Sequence[str],
    state: Mapping[str, torch.Tensor],
) -> dict[str, _SlabSpec] | None:
    """Plans which threaded state fields may be stored as boundary slabs.

    Returns ``None`` -- meaning "thread every field full-size, exactly as
    without this optimisation" -- whenever the zero-outside-the-slabs invariant
    documented above is not established for this run: an undeclared propagator,
    a request for anything but the compiled backend (``"auto"`` counts, since
    on a propagator that has a compiled kernel it resolves to exactly that),
    M-PML, a non-default ``boundary``, or a propagator whose
    ``accuracy``/``pml_width`` cannot be resolved.
    Individual fields whose two slabs would already span the whole axis (tiny
    or heavily clamped geometries, where the PML regions overlap and the kernel
    may write anywhere) are left out of the plan while the rest still compress.
    """
    if spec.pml_slab_axes is None or not spec.has_compiled_backend:
        return None
    if kwargs.get("backend", "auto") not in ("auto", "compiled"):
        return None
    if kwargs.get("boundary") is not None:
        return None
    if float(kwargs.get("mpml_fraction") or 0.0) != 0.0:
        return None
    accuracy_val = kwargs.get("accuracy", _signature_default(propagator, "accuracy"))
    pml_val = kwargs.get("pml_width", _signature_default(propagator, "pml_width"))
    if accuracy_val is None or pml_val is None:
        return None
    accuracy = _set_accuracy(accuracy_val)
    pml = _set_pml_width(pml_val, ndim)
    axes = spec.pml_slab_axes(ndim)
    plan: dict[str, _SlabSpec] = {}
    for name in state_names:
        axis = axes.get(name)
        if axis is None:
            continue
        full = state[name].shape[1 + axis]
        lo, hi = pml[2 * axis] + accuracy, pml[2 * axis + 1] + accuracy
        if lo + hi < full:
            plan[name] = _SlabSpec(axis=axis, lo=lo, hi=hi, full=full)
    return plan or None


def _compress_state(
    state_tensors: tuple[torch.Tensor | None, ...],
    state_names: Sequence[str],
    plan: Mapping[str, _SlabSpec],
) -> tuple[torch.Tensor | None, ...]:
    """Replaces each planned state field by its two concatenated end slabs.

    ``torch.cat`` allocates fresh contiguous storage, so the full-size tensor
    is genuinely released rather than kept alive by a view -- which is the
    whole point, since reentrant checkpointing saves its tensor inputs.
    """
    compressed: list[torch.Tensor | None] = []
    for name, tensor in zip(state_names, state_tensors, strict=True):
        slab = plan.get(name)
        if tensor is None or slab is None:
            compressed.append(tensor)
            continue
        dim = slab.axis + 1
        if tensor.shape[dim] != slab.full:
            raise AssertionError(
                f"state field {name!r} has extent {tensor.shape[dim]} along "
                f"dim {dim}, but the slab plan was built for {slab.full}."
            )
        compressed.append(
            torch.cat(
                [
                    tensor.narrow(dim, 0, slab.lo),
                    tensor.narrow(dim, slab.full - slab.hi, slab.hi),
                ],
                dim=dim,
            )
        )
    return tuple(compressed)


def _decompress_state(
    state: dict[str, torch.Tensor],
    plan: Mapping[str, _SlabSpec],
) -> dict[str, torch.Tensor]:
    """Rebuild full-size state fields from boundary slabs, zero-filling the gap."""
    for name, slab in plan.items():
        compressed = state.get(name)
        if compressed is None:
            continue
        dim = slab.axis + 1
        middle = list(compressed.shape)
        middle[dim] = slab.full - slab.lo - slab.hi
        state[name] = torch.cat(
            [
                compressed.narrow(dim, 0, slab.lo),
                compressed.new_zeros(middle),
                compressed.narrow(dim, slab.lo, slab.hi),
            ],
            dim=dim,
        )
    return state


def _pack_checkpoint_tensors(
    state_t: tuple[torch.Tensor | None, ...],
    state_names: Sequence[str],
    slab_plan: Mapping[str, _SlabSpec] | None,
    checkpoint_device: str | torch.device | None,
) -> tuple[torch.Tensor | None, ...]:
    packed = (
        _compress_state(state_t, state_names, slab_plan)
        if slab_plan is not None
        else state_t
    )
    if checkpoint_device is not None:
        return tuple(
            t.detach().to(checkpoint_device) if t is not None else None for t in packed
        )
    return tuple(t.detach() if t is not None else None for t in packed)


def _suggest_aligned_n_segments(nt: int, mgsi: int, requested: int) -> int | None:
    """A segment count whose near-equal split is all multiples of ``mgsi``.

    :func:`_segment_lengths` gives ``k`` lengths that differ by at most one
    step, so with ``mgsi > 1`` they can only all be multiples of ``mgsi`` if
    they are all equal, i.e. ``k`` divides ``nt`` and ``mgsi`` divides
    ``nt // k``. Both hold exactly when ``k`` divides ``nt // mgsi``, so the
    candidates are the divisors of that quotient; the one nearest
    ``requested`` is returned (ties go to the smaller, i.e. the longer
    segments). ``None`` means there is no such count -- which happens when
    ``mgsi`` does not divide ``nt`` at all, in which case an unsegmented call
    would be refused too and suggesting a segment count would be wrong.
    """
    if mgsi < 1 or nt % mgsi != 0:
        return None
    quotient = nt // mgsi
    divisors = [k for k in range(1, quotient + 1) if quotient % k == 0]
    if not divisors:
        return None
    return min(divisors, key=lambda k: (abs(k - requested), k))


def _check_segment_mgsi_alignment(
    lengths: Sequence[int], mgsi: int, step_ratio: int
) -> None:
    """Raises unless every segment length is a multiple of ``mgsi``.

    Each segment restarts the model-gradient sampling phase at 0, so a segment
    boundary that falls part-way through a sampling period makes the segments
    sample the gradient integral at different steps from the single call they
    replace. ``lengths`` and ``mgsi`` are both in **user** time steps; when the
    run is internally sub-stepped both are multiplied by ``step_ratio``, which
    leaves the divisibility unchanged, so checking the user-level pair covers
    the internal one too. ``step_ratio`` is named only so the message can say
    what the segments will actually run at.
    """
    if mgsi < 2 or len(lengths) < 2:
        return
    misaligned = next((i for i, n in enumerate(lengths) if n % mgsi != 0), None)
    if misaligned is None:
        return
    nt = sum(lengths)
    scaled = (
        ""
        if step_ratio == 1
        else (
            f" (the internal sampling interval is {mgsi * step_ratio} after "
            f"scaling by step_ratio={step_ratio})"
        )
    )
    suggestion = _suggest_aligned_n_segments(nt, mgsi, len(lengths))
    advice = (
        ""
        if suggestion is None
        else (
            f"Use n_segments={suggestion} (lengths "
            f"{', '.join(str(x) for x in _segment_lengths(nt, suggestion))}) or "
        )
    )
    raise _DeepwaveValueError(
        f"Segment {misaligned + 1} of {len(lengths)} is {lengths[misaligned]} "
        "time steps long, which is not a multiple of "
        f"model_gradient_sampling_interval={mgsi}{scaled}. Each segment "
        "restarts the gradient-sampling phase at 0, so a segment boundary that "
        "splits a sampling period would sample the model gradient at the wrong "
        f"steps. Segment lengths are {', '.join(str(x) for x in lengths)}. "
        f"{advice}pass seg_lengths= with every length a multiple of {mgsi}."
    )


@contextlib.contextmanager
def _segment_region_errors() -> Iterator[None]:
    """Restates a continuation-region error in :func:`run_segments`' own terms.

    Each segment continues the previous one, so :func:`run_segments` builds
    the ``initial_state`` every segment after the first is given. The
    propagator's own message for a region disagreement therefore names an
    ``initial_state`` this caller never passed, and offers a remedy ("pass
    initial wavefields that belong to the region") that a
    :func:`run_segments` caller has no way to act on. The disagreement here
    is between the region requested for every segment and the region the
    segments are actually running in, and the remedy is to stop requesting
    one.
    """
    try:
        yield
    except _ContinuationOriginError as err:
        raise _DeepwaveValueError(
            f"{err.selector}= selects the region "
            f"at origin {list(err.selected_origin)}, which disagrees with "
            "the region the wavefields this segment continues were produced "
            f"in ({_stored_region_text(err.stored_origin, err.stored_extent)})"
            f". run_segments passes {err.selector}= to every segment and "
            "builds each segment's initial_state from the previous segment's "
            f"output, so omit {err.selector}= to let run_segments continue "
            "in the region it is already using."
        ) from None


def _clone_if_inference(t: Any) -> Any:
    """Clone an inference-mode tensor so autograd can save/track it normally."""
    return t.clone() if isinstance(t, torch.Tensor) and t.is_inference() else t


def _has_grad_tensor(obj: Any) -> bool:
    """Return True if ``obj`` holds any tensor with ``requires_grad=True``."""
    if isinstance(obj, torch.Tensor):
        return bool(obj.requires_grad)
    from deepwave._location_interpolation import Hicks

    if isinstance(obj, Hicks):
        return _has_grad_tensor(obj.locations) or _has_grad_tensor(obj.weights)
    if isinstance(obj, (_PropagatorOutput, _AuxiliaryState)):
        return any(_has_grad_tensor(v) for v in obj.as_dict().values())
    if isinstance(obj, Mapping):
        return any(_has_grad_tensor(v) for v in obj.values())
    if isinstance(obj, (list, tuple, set, frozenset)):
        return any(_has_grad_tensor(v) for v in obj)
    return False


def _any_requires_grad(obj: Any) -> bool:
    """Reports whether ``obj`` holds any tensor with ``requires_grad=True``.

    Recurses into mappings, sequences and the two Deepwave containers that
    hold tensors opaquely (:class:`~deepwave.PropagatorOutput` and
    :class:`~deepwave.AuxiliaryState`), so that a differentiable tensor nested
    inside a keyword argument or a caller's state bundle is still seen. Any
    other object is reported as not requiring grad: nothing else in the input
    set :func:`run_segments` scans can hold a tensor.
    """
    return _has_grad_tensor(obj)


def _no_grad_storage_mode(
    spec: _PropagatorSpec, kwargs: Mapping[str, Any]
) -> _StorageMode:
    """Storage mode for pure forward (``torch.no_grad``) sweeps."""
    if spec.has_compiled_backend and kwargs.get("backend", "auto") in (
        "auto",
        "compiled",
    ):
        return "none"
    return "device"


@dataclasses.dataclass(frozen=True)
class _RevolveConfig:
    """Immutable configuration shared between Revolve forward and backward."""

    propagator: Callable[..., Any]
    spec: _PropagatorSpec
    ndim: int
    n_mechanisms: int
    grid_spacing: float | int | Sequence[float]
    seg_dt: float
    lengths: tuple[int, ...]
    split_lengths: tuple[int, ...]
    n_model: int
    opt_names: tuple[str, ...]
    source_names: tuple[str, ...]
    state_names: tuple[str, ...]
    public_state_names: Mapping[str, str]
    boundary_names: tuple[str, ...]
    boundary_internal: tuple[str, ...]
    recv_names: tuple[str, ...]
    storage: _Storage
    no_grad_storage_mode: _StorageMode
    combine: bool
    max_checkpoints: int
    checkpoint_device: str | torch.device | None
    slab_enabled: bool
    pin_origin: bool
    seg_kwargs: Mapping[str, Any]
    initial_fingerprint: _AuxiliaryState | None
    segment_callback: Callable[[int, _PropagatorOutput], None] | None
    compute_device: torch.device
    result_box: dict[str, Any]


def _pack_initial_state_mapping(
    state_names: Sequence[str],
    state_tensors: Sequence[torch.Tensor | None],
    boundary_names: Sequence[str],
    boundary_internal: Sequence[str],
    public_state_names: Mapping[str, str],
    fingerprint: _AuxiliaryState | None,
    *,
    device: torch.device | None = None,
    state_plan: Any | None = None,
    fp_transform: Callable[
        [_AuxiliaryState | None, dict[str, torch.Tensor]], _AuxiliaryState | None
    ]
    | None = None,
) -> dict[str, Any] | None:
    """Convert flat internal state tensors into a propagator ``initial_state``."""
    seg_state: dict[str, Any] = {
        n: (t.to(device) if device is not None else t)
        for n, t in zip(state_names, state_tensors, strict=True)
        if t is not None
    }
    if not seg_state:
        return None
    if state_plan is not None:
        seg_state = dict(_decompress_state(seg_state, state_plan))
    if boundary_names:
        folded = {
            public_state_names[n]: seg_state.pop(n)
            for n in boundary_internal
            if n in seg_state
        }
        if folded:
            fp = (
                fp_transform(fingerprint, folded)
                if fp_transform is not None
                else fingerprint
            )
            seg_state["auxiliary_state"] = _AuxiliaryState._from_flat(  # noqa: SLF001
                folded, fp
            )
    return {public_state_names.get(n, n): t for n, t in seg_state.items()}


def _build_segment_initial_state(
    cfg: _RevolveConfig,
    state_tensors: Sequence[torch.Tensor | None],
    fingerprint: _AuxiliaryState | None,
) -> dict[str, Any] | None:
    """Convert flat internal state tensors into a propagator ``initial_state``."""
    return _pack_initial_state_mapping(
        cfg.state_names,
        state_tensors,
        cfg.boundary_names,
        cfg.boundary_internal,
        cfg.public_state_names,
        fingerprint,
    )


def _call_revolve_segment(
    cfg: _RevolveConfig,
    models: Sequence[torch.Tensor],
    src_kwargs: Mapping[str, torch.Tensor],
    opt_kwargs: Mapping[str, torch.Tensor],
    cur_kwargs: Mapping[str, Any],
    state_tensors: Sequence[torch.Tensor | None],
    fingerprint: _AuxiliaryState | None,
    *,
    with_storage: bool,
) -> _PropagatorOutput:
    """Invoke ``cfg.propagator`` for one Revolve segment (forward or recompute)."""
    seg_init = (
        _build_segment_initial_state(cfg, state_tensors, fingerprint)
        if state_tensors
        else None
    )
    storage_kw: dict[str, Any] = (
        {"storage": cfg.storage}
        if with_storage
        else {
            "storage_mode": cfg.no_grad_storage_mode,
            "storage_path": None,
            "storage_compression": False,
        }
    )
    with _segment_region_errors():
        return cast(
            "_PropagatorOutput",
            cfg.propagator(
                *models,
                cfg.grid_spacing,
                cfg.seg_dt,
                **src_kwargs,
                initial_state=seg_init,
                **storage_kw,
                **opt_kwargs,
                **cur_kwargs,
            ),
        )


class _RevolveSegmentsFunc(torch.autograd.Function):
    """Griewank-Walther optimal binomial checkpointing over propagator segments.

    During forward, runs every segment once under ``torch.no_grad()`` with
    ``storage_mode="none"`` (zero forward wavefield history) while saving at
    most ``max_checkpoints`` slab-PML-compressed boundary states in a fixed
    slot pool. During backward, reverses the segments in strictly decreasing
    chronological order using the provably optimal binomial recomputation tree,
    freeing each segment's forward history immediately after differentiating it
    and supporting both ``loss.backward()`` and ``torch.autograd.grad()``.
    """

    @staticmethod
    def forward(
        ctx: Any,
        cfg: _RevolveConfig,
        *flat_args: torch.Tensor | None,
    ) -> tuple[torch.Tensor, ...]:
        n_m, n_o, n_s = cfg.n_model, len(cfg.opt_names), len(cfg.source_names)
        m_blk, o_blk, s_blk = _unpack_blocks(flat_args, n_m, n_o, n_s)
        models = tuple(cast("torch.Tensor", t) for t in m_blk)
        opts = tuple(cast("torch.Tensor", t) for t in o_blk)
        srcs = tuple(cast("torch.Tensor", t) for t in s_blk)
        init_states = flat_args[n_m + n_o + n_s :]
        has_init = len(init_states) > 0

        n_segs = len(cfg.lengths)
        c_eff = min(n_segs, cfg.max_checkpoints + (1 if not has_init else 0))
        init_ckpts = _binomial_forward_checkpoints(0, n_segs, c_eff)

        per_seg_srcs = _split_sources(
            dict(zip(cfg.source_names, srcs, strict=True)), cfg.split_lengths
        )
        opt_kwargs = dict(zip(cfg.opt_names, opts, strict=True))
        seg0_kwargs = dict(cfg.seg_kwargs)
        later_kwargs = (
            {**cfg.seg_kwargs, "check_inputs": False}
            if not cfg.seg_kwargs.get("check_output_finite", True)
            else dict(cfg.seg_kwargs)
        )
        seg_fingerprint = cfg.initial_fingerprint
        slab_plan: dict[str, _SlabSpec] | None = None
        seg_info: Any = None

        slots: dict[int, tuple[torch.Tensor | None, ...]] = {
            0: (
                ()
                if not has_init
                else _pack_checkpoint_tensors(
                    init_states, cfg.state_names, None, cfg.checkpoint_device
                )
            )
        }
        cur_state: tuple[torch.Tensor | None, ...] = (
            tuple(
                t.to(cfg.compute_device) if t is not None else None for t in init_states
            )
            if has_init
            else ()
        )
        recv_lists: dict[str, list[torch.Tensor]] = {n: [] for n in cfg.recv_names}
        last_recvs: tuple[torch.Tensor, ...] = ()
        cumulative_step = 0

        for i, length in enumerate(cfg.lengths):
            cur_kw = seg0_kwargs if i == 0 else later_kwargs
            out = _call_revolve_segment(
                cfg,
                models,
                per_seg_srcs[i],
                opt_kwargs,
                cur_kw,
                cur_state,
                seg_fingerprint,
                with_storage=False,
            )
            seg_info = out.info
            if cfg.boundary_names and seg_fingerprint is None:
                seg_fingerprint = dataclasses.replace(out.auxiliary_state, _tensors={})
            if i == 0 and cfg.pin_origin and seg_info is not None:
                pinned = getattr(seg_info, "origin", None)
                if pinned is not None:
                    later_kwargs = {**later_kwargs, "origin": list(pinned)}

            flat = _flat_state(out, cfg.spec, cfg.ndim, cfg.n_mechanisms)
            cur_state = tuple(flat[n] for n in cfg.state_names)
            if i == 0 and cfg.slab_enabled:
                slab_plan = _build_slab_plan(
                    cfg.spec,
                    cfg.propagator,
                    cfg.ndim,
                    later_kwargs,
                    cfg.state_names,
                    {n: flat[n] for n in cfg.state_names},
                )
            if (i + 1) in init_ckpts:
                slots[i + 1] = _pack_checkpoint_tensors(
                    cur_state, cfg.state_names, slab_plan, cfg.checkpoint_device
                )

            if cfg.combine:
                for n in cfg.recv_names:
                    recv_lists[n].append(getattr(out, n))
            elif i == n_segs - 1:
                last_recvs = tuple(getattr(out, n) for n in cfg.recv_names)

            cumulative_step += length
            if cfg.segment_callback is not None:
                cfg.segment_callback(cumulative_step, out)

        out_recvs = (
            tuple(torch.cat(recv_lists[n], dim=-1) for n in cfg.recv_names)
            if cfg.combine
            else last_recvs
        )
        ctx.save_for_backward(
            *(_clone_if_inference(t) for t in (*models, *opts, *srcs))
        )
        ctx.cfg = cfg
        ctx.slots = slots
        ctx.has_init = has_init
        ctx.init_state_req_grad = tuple(
            bool(t.requires_grad) if t is not None else False for t in init_states
        )
        ctx.init_state_devices = tuple(
            t.device if t is not None else None for t in init_states
        )
        ctx.slab_plan = slab_plan
        ctx.seg0_kwargs = seg0_kwargs
        ctx.later_kwargs = later_kwargs
        ctx.seg_fingerprint = seg_fingerprint
        ctx.c_eff = c_eff
        ctx.consumed = False
        cfg.result_box["info"] = seg_info
        cfg.result_box["fingerprint"] = seg_fingerprint

        final_states = tuple(cast("torch.Tensor", t) for t in cur_state)
        return (*final_states, *out_recvs)

    @staticmethod
    def backward(
        ctx: Any,
        *grad_outputs: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, ...]:
        if torch.is_grad_enabled():
            raise _DeepwaveRuntimeError(
                'Revolve checkpointing (schedule="revolve") does not support '
                "second-order differentiation (create_graph=True); use "
                'schedule="uniform" with use_reentrant=False instead.'
            )
        if ctx.consumed:
            raise _DeepwaveRuntimeError(
                'Revolve checkpointing (schedule="revolve") does not support '
                "backward(retain_graph=True); re-run the forward pass instead."
            )
        ctx.consumed = True

        cfg: _RevolveConfig = ctx.cfg
        n_m, n_o, n_s = cfg.n_model, len(cfg.opt_names), len(cfg.source_names)
        n_state, n_recv, n_segs = (
            len(cfg.state_names),
            len(cfg.recv_names),
            len(cfg.lengths),
        )

        models, opts, srcs = _unpack_blocks(ctx.saved_tensors, n_m, n_o, n_s)
        m_req_l, o_req_l, s_req_l = _unpack_blocks(
            ctx.needs_input_grad[1:], n_m, n_o, n_s
        )
        m_req = tuple(bool(x) for x in m_req_l)
        o_req = tuple(bool(x) for x in o_req_l)
        s_req = tuple(bool(x) for x in s_req_l)

        per_seg_srcs = _split_sources(
            dict(zip(cfg.source_names, srcs, strict=True)), cfg.split_lengths
        )
        slots: dict[int, tuple[torch.Tensor | None, ...]] = ctx.slots
        slab_plan: dict[str, _SlabSpec] | None = ctx.slab_plan
        seg_fingerprint: _AuxiliaryState | None = ctx.seg_fingerprint

        grad_rec_all = grad_outputs[n_state:]
        grad_rec_chunks: list[list[torch.Tensor | None]] = [
            [None] * n_recv for _ in range(n_segs)
        ]
        if cfg.combine:
            for r_idx, g_rec in enumerate(grad_rec_all):
                if g_rec is None:
                    continue
                for seg_i, piece in enumerate(
                    torch.split(g_rec, list(cfg.split_lengths), dim=-1)
                ):
                    grad_rec_chunks[seg_i][r_idx] = piece
        else:
            grad_rec_chunks[n_segs - 1] = list(grad_rec_all)

        grad_models: list[torch.Tensor | None] = [None] * n_m
        grad_opts: list[torch.Tensor | None] = [None] * n_o
        grad_src_chunks: list[list[torch.Tensor | None]] = [
            [None] * n_segs for _ in range(n_s)
        ]

        class _SegmentAdapter:
            def pack_checkpoint(
                self, state: tuple[torch.Tensor | None, ...]
            ) -> tuple[bool, tuple[torch.Tensor | None, ...]]:
                return (
                    True,
                    _pack_checkpoint_tensors(
                        state, cfg.state_names, slab_plan, cfg.checkpoint_device
                    ),
                )

            def unpack_checkpoint(
                self, saved: tuple[bool, tuple[torch.Tensor | None, ...]]
            ) -> tuple[torch.Tensor | None, ...]:
                compressed, packed = saved
                if not packed:
                    return ()
                on_dev = {
                    n: t.to(cfg.compute_device)
                    for n, t in zip(cfg.state_names, packed, strict=True)
                    if t is not None
                }
                if compressed and slab_plan is not None:
                    on_dev = _decompress_state(on_dev, slab_plan)
                return tuple(on_dev.get(n) for n in cfg.state_names)

            def advance_no_grad(
                self,
                state: tuple[torch.Tensor | None, ...],
                start: int,
                end: int,
            ) -> tuple[torch.Tensor | None, ...]:
                cur = state
                opt_kw = dict(zip(cfg.opt_names, opts, strict=True))
                with torch.no_grad():
                    for j in range(start, end):
                        cur_kw = ctx.seg0_kwargs if j == 0 else ctx.later_kwargs
                        out = _call_revolve_segment(
                            cfg,
                            models,
                            per_seg_srcs[j],
                            opt_kw,
                            cur_kw,
                            cur,
                            seg_fingerprint,
                            with_storage=False,
                        )
                        flat = _flat_state(out, cfg.spec, cfg.ndim, cfg.n_mechanisms)
                        cur = tuple(flat[n] for n in cfg.state_names)
                        del out, flat
                return cur

            def reverse_step(
                self,
                step_idx: int,
                state: tuple[torch.Tensor | None, ...],
                grad_state: tuple[torch.Tensor | None, ...],
            ) -> tuple[torch.Tensor | None, ...]:
                idx, unpacked, adj_state = step_idx, state, grad_state
                rec_grads = grad_rec_chunks[idx]
                if all(g is None for g in adj_state) and all(
                    g is None for g in rec_grads
                ):
                    return tuple([None] * n_state)

                with torch.no_grad():
                    m_leaves = [
                        t.detach().requires_grad_(rg)
                        for t, rg in zip(models, m_req, strict=True)
                    ]
                    o_leaves = [
                        t.detach().requires_grad_(rg)
                        for t, rg in zip(opts, o_req, strict=True)
                    ]
                    src_leaves = [
                        per_seg_srcs[idx][name].detach().requires_grad_(rg)
                        for name, rg in zip(cfg.source_names, s_req, strict=True)
                    ]
                    if idx == 0:
                        s_leaves: list[torch.Tensor | None] = (
                            [
                                t.detach().requires_grad_(rg) if t is not None else None
                                for t, rg in zip(
                                    unpacked, ctx.init_state_req_grad, strict=True
                                )
                            ]
                            if unpacked
                            else []
                        )
                    else:
                        s_leaves = [
                            t.detach().requires_grad_(True) if t is not None else None
                            for t in unpacked
                        ]

                cur_kw = ctx.seg0_kwargs if idx == 0 else ctx.later_kwargs
                with _enable_grad():
                    out = _call_revolve_segment(
                        cfg,
                        m_leaves,
                        dict(zip(cfg.source_names, src_leaves, strict=True)),
                        dict(zip(cfg.opt_names, o_leaves, strict=True)),
                        cur_kw,
                        s_leaves,
                        seg_fingerprint,
                        with_storage=True,
                    )
                    flat = _flat_state(out, cfg.spec, cfg.ndim, cfg.n_mechanisms)
                    out_tensors = [flat[n] for n in cfg.state_names] + [
                        getattr(out, n) for n in cfg.recv_names
                    ]
                    active_outs, active_grads, active_ins, in_tags = (
                        _collect_active_grad_pairs(
                            out_tensors,
                            (*adj_state, *rec_grads),
                            (
                                ("m", m_leaves),
                                ("o", o_leaves),
                                ("s", src_leaves),
                                ("st", s_leaves),
                            ),
                        )
                    )

                    next_adj: list[torch.Tensor | None] = [None] * n_state
                    if active_outs and active_ins:
                        grads = torch.autograd.grad(
                            active_outs,
                            active_ins,
                            grad_outputs=active_grads,
                            allow_unused=True,
                        )
                        for (kind, pos), g_val in zip(in_tags, grads, strict=True):
                            if g_val is None:
                                continue
                            if kind == "m":
                                prev = grad_models[pos]
                                grad_models[pos] = (
                                    g_val if prev is None else prev + g_val
                                )
                            elif kind == "o":
                                prev = grad_opts[pos]
                                grad_opts[pos] = g_val if prev is None else prev + g_val
                            elif kind == "s":
                                grad_src_chunks[pos][idx] = g_val
                            else:
                                next_adj[pos] = g_val
                    del out, flat, active_outs, active_grads, active_ins
                return tuple(next_adj)

        interior_ckpts: dict[int, Any] = {
            k: (True, v) for k, v in slots.items() if k > 0
        }
        start_entry = (False, slots[0])
        slots.clear()

        final_adj = _run_revolve_reverse(
            0,
            n_segs,
            ctx.c_eff,
            start_entry,
            tuple(grad_outputs[:n_state]),
            interior_ckpts=interior_ckpts,
            adapter=_SegmentAdapter(),
        )
        grad_init: list[torch.Tensor | None] = (
            [
                g.to(dev) if (g is not None and dev is not None) else g
                for g, dev in zip(final_adj, ctx.init_state_devices, strict=True)
            ]
            if ctx.has_init
            else []
        )

        grad_srcs: list[torch.Tensor | None] = []
        for s_idx, orig_src in enumerate(srcs):
            chunks = grad_src_chunks[s_idx]
            if all(ch is None for ch in chunks):
                grad_srcs.append(None)
            else:
                filled = [
                    ch
                    if ch is not None
                    else torch.zeros(
                        (*orig_src.shape[:-1], seg_len),
                        dtype=orig_src.dtype,
                        device=orig_src.device,
                    )
                    for ch, seg_len in zip(chunks, cfg.split_lengths, strict=True)
                ]
                grad_srcs.append(torch.cat(filled, dim=-1))

        return (None, *grad_models, *grad_opts, *grad_srcs, *grad_init)


def _unpack_checkpoint_initial_state(
    initial_state: _InitialState | None,
    spec: _PropagatorSpec,
    state_names: Sequence[str],
    boundary_internal: Sequence[str],
    public_state_names: Mapping[str, str],
    recv_set: Container[str],
) -> tuple[tuple[torch.Tensor | None, ...], _AuxiliaryState | None]:
    """Unpack a caller's ``initial_state`` into flat tensors + stripped fingerprint."""
    if initial_state is None:
        return (), None
    state_map = (
        initial_state.as_dict()
        if isinstance(initial_state, _PropagatorOutput)
        else dict(initial_state)
    )
    if "auxiliary_state" in state_map and not isinstance(
        state_map["auxiliary_state"], _AuxiliaryState
    ):
        bad = state_map["auxiliary_state"]
        raise _DeepwaveTypeError(
            "initial_state's 'auxiliary_state' entry must be a "
            "deepwave.AuxiliaryState (take it from a previous call's "
            f"out.auxiliary_state), got {type(bad).__name__}."
        )
    caller_state = state_map.pop("auxiliary_state", None)
    supplied = dict(state_map)
    fingerprint: _AuxiliaryState | None = None
    if isinstance(caller_state, _AuxiliaryState):
        fingerprint = dataclasses.replace(caller_state, _tensors={})
        state_map.update(caller_state.as_dict())
    _check_caller_state_keys(
        supplied,
        caller_state,
        spec,
        state_names,
        boundary_internal,
        public_state_names,
        recv_set,
    )
    tensors = tuple(
        cast("torch.Tensor | None", state_map.get(public_state_names[n]))
        for n in state_names
    )
    return tensors, fingerprint


def run_segments(
    propagator: Callable[..., Any],
    model_args: Sequence[torch.Tensor],
    grid_spacing: float | int | Sequence[float],
    dt: float,
    source_amplitudes: Mapping[str, torch.Tensor],
    n_segments: int | None = None,
    *,
    seg_lengths: Sequence[int] | None = None,
    initial_state: _InitialState | None = None,
    segment_callback: Callable[[int, _PropagatorOutput], None] | None = None,
    storage: _StorageLike = _STORAGE_DEFAULT,
    storage_mode: _StorageMode | None = None,
    storage_path: _StoragePath | None = None,
    storage_compression: bool | None = None,
    combine: bool = True,
    optional_model_args: Mapping[str, torch.Tensor] | None = None,
    checkpoint: bool = False,
    checkpoint_device: str | torch.device | None = None,
    use_reentrant: bool = False,
    schedule: Literal["uniform", "revolve"] = "uniform",
    max_checkpoints: int | None = None,
    _slab_pml: bool = True,
    **kwargs: Any,
) -> _PropagatorOutput:
    """Runs a propagator segment-by-segment, threading state via ``initial_state``.

    Stability: provisional (see :doc:`/stability`).

    This is the general driver underlying :func:`snapshots` and
    :func:`deepwave.wavefields.measure`; it is also reusable on its own (e.g. to
    emit a wavefield snapshot at each segment boundary via ``segment_callback``,
    or to bound backward-pass memory with ``checkpoint=True``). Apart from
    the optional per-segment ``torch.utils.checkpoint`` wrapping it performs no
    gradient bookkeeping of its own -- whether the result is differentiable is
    governed entirely by whether the inputs require grad and by ``storage_mode``
    (as for a normal propagator call).

    This takes ``model_args`` as a positional sequence and ``source_amplitudes``
    as a name->tensor mapping. That generic-wrapper convention is what lets one
    implementation drive any current or future Deepwave propagator, but it is
    provisional and it is not the ergonomic way to segment a run: most users
    should reach for ``checkpoint_segments=`` on the propagator itself, which
    builds this call for them.

    **Internal sub-stepping (``step_ratio > 1``) is handled automatically.**
    When the user ``dt`` does not satisfy the CFL condition, Deepwave runs
    internally at a smaller time step, resampling the source amplitudes up and
    the receiver amplitudes down with a global FFT. Because that resampling does
    not decompose across a segment boundary, a run of two or more segments at
    ``step_ratio > 1`` instead resamples the *whole trace* once: every source
    tensor is upsampled a single time, every segment is driven at the internal
    time step (so each segment's own ``step_ratio`` is 1),
    ``model_gradient_sampling_interval`` is scaled so the model
    gradient is sampled at the same steps a direct call samples it, and the
    time-concatenated receiver output is downsampled once at the end. Forward
    values and gradients then match an unsegmented direct call within rounding,
    given the same numerical setup. An omitted ``max_vel`` is resolved once
    through the propagator's own preparation, including its heterogeneous
    and attenuation CFL bounds, before the record is split. This is behaviour, not an
    option: a caller wanting raw segments at the internal rate simply passes the
    internal ``dt`` itself, making ``step_ratio`` 1.

    **Combining with ``model_gradient_sampling_interval > 1``:** the
    model-gradient match above holds only if every segment boundary falls on a
    multiple of the sampling interval, because each segment's sampling phase
    restarts at 0 and a boundary that splits a sampling period would sample the
    gradient at the wrong steps. Rather than leave that to the caller, a
    misaligned split raises ``DeepwaveValueError`` up front, in the forward
    pass, naming the offending segment and a segment count that would work.
    The check is skipped when no model gradient will be computed, since there
    is then nothing for the interval to sample. This is unrelated to
    ``step_ratio`` and applies whether or not internal sub-stepping is
    happening.

    Args:
        propagator: A Deepwave propagator function -- any propagator that
            :func:`deepwave.spec` accepts, currently every propagator
            deepwave provides
            (e.g. ``deepwave.scalar``, ``acoustic``, ``elastic``,
            ``elastic_vti``, ``acoustic_vti``, ``scalar_born``,
            ``viscoacoustic``, ``acoustic_born``, ``elastic_born``). Every
            propagator (including the Born family) takes its required models
            positional (before ``grid_spacing``/``dt``) and its optional
            scattering models
            (``dv``/``drho``/``dlamb``/``dmu``/``dbuoyancy``/``c66``)
            keyword-only (after ``dt``); since ``run_segments`` calls the
            propagator directly (not through a ``torch.autograd.Function``
            boundary), those optional models may simply be passed in
            ``**kwargs`` like any other keyword argument and remain fully
            differentiable -- unless ``checkpoint=True``, which does
            cross such a boundary, and so needs them in
            ``optional_model_args`` instead (see below).
        model_args: The model tensors, in the order the propagator takes them
            positionally (e.g. ``(v,)`` for scalar; ``(lamb, mu, buoyancy)`` for
            elastic).
        grid_spacing: The grid spacing (as passed to the propagator).
        dt: The user time step.
        source_amplitudes: Mapping from source-amplitude argument name (e.g.
            ``"source_amplitudes"``, or ``"source_amplitudes_y"``) to its tensor
            of shape ``[shot, source, time]``. All must share the same time
            length, which defines ``nt``.
        n_segments: The number of near-equal contiguous time segments to split
            into. Exactly one of ``n_segments`` or ``seg_lengths`` must be given.
        seg_lengths: Explicit per-segment step counts (must sum to ``nt``), for
            splits that are not near-equal (e.g. snapshot boundaries). Exactly one
            of ``n_segments`` or ``seg_lengths`` must be given.
        initial_state: An optional starting state (a
            :class:`~deepwave.PropagatorOutput` or a name->tensor mapping),
            passed to the first segment.
        segment_callback: An optional
            ``segment_callback(cumulative_step, output)`` invoked after
            each segment completes, with ``cumulative_step`` the number of
            **user** time steps run so far (running total of the segment
            lengths, ending at ``nt``) and ``output`` that segment's
            :class:`~deepwave.PropagatorOutput`. Segment boundaries always fall
            on user steps, so this count is unaffected by automatic resampling;
            the per-segment ``output``'s receiver fields, however, are at the
            **internal** sample rate while resampling is active (they are
            downsampled only once, after the last segment) -- detect that case
            by comparing the per-segment ``output.info.internal_dt`` with the
            ``dt`` you passed.

            This is distinct from a per-step
            ``forward_callback``/``backward_callback`` forwarded in
            ``kwargs``, which ``kwargs`` passes through to each segment's own
            propagator call. Two things about those are easy to get wrong.
            ``callback_frequency`` counts the steps of each segment's call.
            When whole-trace resampling is active, these are **internal**
            steps, with interval ``output.info.internal_dt``; otherwise they
            are user steps. Multiply the desired user-step frequency by the
            whole-run ``step_ratio`` when resampling is active.
            And **each segment is a fresh propagator call, so**
            ``CallbackState.step`` **restarts at 0 in every segment**: a
            callback that indexes a whole-run array by ``state.step`` will
            overwrite the first segment's entries with every later segment's.
            During the original forward pass, a whole-run time is the
            preceding segment's ``cumulative_step * dt`` plus
            ``state.step * state.dt``. Do not use a mutable segment offset
            for backward callbacks or checkpoint recomputation: they execute
            after that offset has advanced. Forward callbacks can run again
            during checkpoint recomputation, so their side effects must be
            safe to repeat. Use ``segment_callback`` for observations made
            once per segment in the original forward pass.
        storage: The storage policy passed to each segment, as one object:
            either a mode string or a :class:`deepwave.Storage`. An
            alternative spelling for the three individual ``storage_*``
            arguments below, which are permanent and not deprecated; passing
            both spellings raises ``DeepwaveValueError``. Resolved once, here,
            so that every segment runs the same policy.
        storage_mode: The ``storage_mode`` passed to each segment. Defaults to
            ``"device"``, matching the propagators' own default (so a segmented
            run is differentiable by default, the same as a direct call).
        storage_path: The ``storage_path`` passed to each segment (used only by
            ``storage_mode="disk"``). Defaults to the system temporary directory
            (``tempfile.gettempdir()``).
        storage_compression: The ``storage_compression`` passed to
            each segment. **Lossy -- changes the model gradient by about
            0.2-4% in 2-D and 0.2-8% in 3-D.** See :func:`deepwave.elastic`.
            Defaults to False.
        combine: Which sample rate the returned receiver amplitudes are at, and
            how much is retained to produce them. If True (default) return a
            combined :class:`~deepwave.PropagatorOutput` for the whole run --
            final wavefield state plus time-concatenated receiver amplitudes,
            downsampled once as a whole to the **user** sample rate if the run
            was internally sub-stepped. If False return the *last segment's*
            output directly, at the **internal** sample rate, and do not retain
            the per-segment receiver traces, which keeps a purely streaming
            driver (used by :func:`deepwave.wavefields.measure`, whose
            ``segment_callback`` reduces each segment on the fly). Because the
            downsampling FFT is global in time and cannot be applied per
            segment, ``combine=False`` together with active resampling
            (two or more segments at ``step_ratio > 1``) raises
            ``DeepwaveValueError`` rather than quietly returning
            internal-rate data.
        optional_model_args: The keyword-only optional model tensors (``dv``,
            ``drho``, ``dlamb``, ``dmu``, ``dbuoyancy``, ``c66``) as a
            name->tensor mapping. Without ``checkpoint`` these are
            simply merged into ``**kwargs`` (passing them in ``kwargs`` directly
            remains supported and equivalent). With ``checkpoint=True``
            they must be given here rather than in ``kwargs``, because they are
            then threaded positionally through each checkpoint boundary so they
            receive gradients (closure-captured tensors get none under reentrant
            checkpointing). A name given both here and in ``kwargs`` is a
            ``ValueError``.
        checkpoint: If True, wrap each segment except the last in
            ``torch.utils.checkpoint.checkpoint``, so that segment's forward
            activations (the stored wavefield history) are freed after it runs
            and recomputed on demand during the backward pass. This is the
            standard way to bound backward-pass memory: peak backward memory
            becomes roughly one segment's history plus the auxiliary states,
            instead of the whole run's history, at the cost of one extra forward
            pass per checkpointed segment. The last segment is deliberately not
            checkpointed (recomputing it would cost time and save no peak
            memory, since its history is needed immediately). A pass with
            nothing to differentiate -- no model, source, optional-model,
            initial-state or keyword tensor requires grad, or grad mode is off
            -- skips the wrapper entirely and calls each segment directly,
            since recomputation buys nothing without a backward pass. That is
            bit-exact (the wrapper runs the same code, only under
            ``torch.no_grad()``), marginally cheaper, and free of the
            per-segment "None of the inputs have requires_grad=True" warning
            torch would otherwise emit, so ``checkpoint=True`` is safe to
            leave set on a forward-only run. The PML memory-variable fields of
            the state threaded between checkpointed segments are stored as
            their two per-axis boundary
            slabs (thickness ``pml_width + accuracy`` per side) rather than
            full-size, and rebuilt inside the segment: those fields are exactly
            zero outside the slabs, so this is bitwise-exact in both the
            forward values and every gradient, and it shrinks the
            ``n_segments x auxiliary-state`` term that dominates checkpointed
            peak memory by roughly 2-3x, growing with grid size. It applies to
            the threaded state only -- ``segment_callback`` and every returned
            output still see full-size tensors -- and falls back silently and
            exactly to full-size states for propagators that do not declare
            ``PropagatorSpec.pml_slab_axes``, for backends other than the
            compiled one, for ``mpml_fraction > 0``, for a non-default ``boundary``,
            and for grids too small for a slab to be smaller than the field.
            Defaults to False.
        checkpoint_device: If given (with ``checkpoint=True``), the
            state tensors threaded between segments are moved to this device
            after each checkpointed segment and moved back to the compute device
            inside the next segment, freeing compute-device memory between
            segments (e.g. ``"cpu"``). Device transfers are differentiable, so
            this does not change gradients. It is not applied after the final
            segment, so the returned state is on the compute device exactly as
            without it. Giving it without ``checkpoint`` is a
            ``ValueError``.
        use_reentrant: The ``use_reentrant`` value passed to every
            ``torch.utils.checkpoint.checkpoint`` call when
            ``schedule="uniform"``. Defaults to False, so both
            ``.backward()`` and ``torch.autograd.grad()`` (as well as
            ``backward(inputs=...)`` and ``create_graph=True``) work
            transparently while retaining only one segment's native wavefield
            history at a time. Set True for legacy reentrant checkpointing
            (which runs the initial forward pass under ``torch.no_grad()`` and
            supports only plain ``.backward()``). Prefer
            ``schedule="revolve"`` (or :func:`revolve`) when peak memory must
            be bounded by a fixed checkpoint budget ``max_checkpoints``.
        schedule: Checkpointing schedule when ``checkpoint=True``:
            ``"uniform"`` (default, saves one compressed boundary state per
            segment via ``torch.utils.checkpoint``) or ``"revolve"`` (optimal
            Griewank-Walther binomial checkpointing bounded to
            ``max_checkpoints`` compressed states, supporting both
            ``.backward()`` and ``torch.autograd.grad()``).
        max_checkpoints: Maximum number of compressed segment-boundary states
            held live under ``schedule="revolve"``. Defaults to
            ``max(1, min(n_segments - 1, ceil(sqrt(n_segments))))``.
        _slab_pml: Set False to thread the PML memory-variable fields of the
            checkpointed state full-size instead of as their two per-axis
            boundary slabs. Underscored and outside the stability policy, for
            Deepwave's own tests.
        **kwargs: Remaining keyword arguments forwarded unchanged to every
            segment (``source_locations``, ``receiver_locations``, ``pml_freq``,
            ``max_vel``, ``accuracy``, ``origin``, ...). The survey may be
            given in any call form the propagator itself accepts: a
            ``sources=``/``receivers=``/``bg_receivers=`` mapping is resolved
            into the flat keywords before the first segment runs, and a flat
            ``source_amplitudes*`` keyword is lifted into the
            ``source_amplitudes`` mapping this function slices per segment.
            Neither is forwarded whole, which would give every segment the
            entire record. ``nt``, if supplied, pads or truncates the whole
            source record before splitting it, as on a direct propagator call.
            Giving one channel's amplitudes both ways raises.
            ``storage_mode``,
            ``storage_path``, and ``storage_compression`` must not appear here
            (use the parameters above). Under ``checkpoint=True`` a
            tensor here that requires grad is rejected, since ``kwargs`` are
            captured by the checkpointed closure and would silently receive no
            gradient (only top-level tensor values are checked). If
            ``pml_freq`` is absent, it is resolved **once, from the whole
            source record** (not per segment, which would give the segments
            different PML profiles while one set of boundary memory variables
            is threaded through them all) and then passed to every segment
            explicitly.

    Returns:
        A combined :class:`~deepwave.PropagatorOutput` (``combine=True``)
        or the last segment's output (``combine=False``).
    """
    from deepwave._engine.validation import check_strict_bool

    check_strict_bool(checkpoint, "checkpoint")
    check_strict_bool(combine, "combine")
    check_strict_bool(use_reentrant, "use_reentrant")
    if initial_state is not None and not isinstance(
        initial_state, (_PropagatorOutput, Mapping)
    ):
        raise _DeepwaveTypeError(
            "initial_state must be a PropagatorOutput or a mapping from "
            "initial-wavefield name to Tensor, got "
            f"{type(initial_state).__name__}."
        )
    _reject_storage_mode_kwarg(
        kwargs,
        "run_segments",
        ("storage", "storage_mode", "storage_path", "storage_compression"),
    )
    policy = _resolve_storage_arguments(
        storage, storage_mode, storage_path, storage_compression
    )
    segment_storage = _Storage(
        mode=policy.mode,
        path=policy.path if policy.mode == "disk" else None,
        lossy_compression=policy.lossy_compression,
        dtype=policy.dtype if policy.mode != "none" else None,
    )
    spec = _get_spec(propagator)
    source_amplitudes, optional_model_args = _normalize_segment_compat(
        spec.name, source_amplitudes, optional_model_args, kwargs
    )
    source_amplitudes = _absorb_survey_kwargs(propagator, kwargs, source_amplitudes)
    _reject_renamed_kwargs(kwargs, "run_segments")
    if not source_amplitudes:
        raise _DeepwaveValueError(
            "run_segments requires at least one source-amplitude tensor to "
            "define the number of time steps."
        )
    if (n_segments is None) == (seg_lengths is None):
        raise _DeepwaveValueError(
            "run_segments requires exactly one of n_segments or seg_lengths."
        )
    ndim = _ndim_of(model_args, kwargs)
    nt = _nt_of(source_amplitudes)
    if seg_lengths is not None:
        if isinstance(seg_lengths, (str, bytes)) or not isinstance(
            seg_lengths, Sequence
        ):
            raise _DeepwaveTypeError("seg_lengths must be a sequence of positive ints.")
        lengths = list(seg_lengths)
        if not lengths:
            raise _DeepwaveValueError("seg_lengths must be non-empty.")
        if any(
            isinstance(length, bool) or not isinstance(length, int)
            for length in lengths
        ):
            raise _DeepwaveTypeError("seg_lengths entries must be ints.")
        if any(length < 1 for length in lengths):
            raise _DeepwaveValueError(f"seg_lengths must all be >= 1, got {lengths}.")
        if sum(lengths) != nt:
            raise _DeepwaveValueError(
                f"seg_lengths must sum to nt (= {nt}), got {lengths} "
                f"(sum {sum(lengths)})."
            )
    elif n_segments is not None:
        lengths = _segment_lengths(nt, n_segments)
    else:
        raise _DeepwaveValueError(
            "run_segments requires exactly one of n_segments or seg_lengths."
        )

    optional_names = set(_propagator_user_model_names(spec.name, ndim))
    grad_models = [
        *model_args,
        *(optional_model_args or {}).values(),
        *(
            v
            for n, v in kwargs.items()
            if n in optional_names and isinstance(v, torch.Tensor)
        ),
    ]
    if optional_model_args:
        clashes = sorted(set(optional_model_args) & set(kwargs))
        if clashes:
            raise _DeepwaveValueError(
                f"{clashes} appear in both optional_model_args and kwargs; pass "
                "each optional model tensor exactly once."
            )
        if not checkpoint:
            kwargs = {**kwargs, **optional_model_args}
            optional_model_args = None
    if checkpoint_device is not None and not checkpoint:
        raise _DeepwaveValueError(
            "checkpoint_device only applies to the state threaded between "
            "checkpointed segments, so it requires checkpoint=True."
        )
    if schedule not in ("uniform", "revolve"):
        raise _DeepwaveValueError(
            f"schedule must be 'uniform' or 'revolve', got {schedule!r}."
        )
    if schedule == "revolve" and not checkpoint:
        raise _DeepwaveValueError('schedule="revolve" requires checkpoint=True.')
    if max_checkpoints is not None:
        if schedule != "revolve":
            raise _DeepwaveValueError(
                'max_checkpoints is only used with schedule="revolve".'
            )
        if isinstance(max_checkpoints, bool):
            raise _DeepwaveTypeError(
                f"max_checkpoints must be an int, not bool (got {max_checkpoints!r})."
            )
        if not isinstance(max_checkpoints, int) or max_checkpoints < 1:
            raise _DeepwaveValueError(
                f"max_checkpoints must be a positive int, got {max_checkpoints!r}."
            )

    def _is_location_kwarg(name: str) -> bool:
        return name in {
            "source_locations",
            "receiver_locations",
            "bg_receiver_locations",
            "sc_receiver_locations",
        } or name.startswith(
            (
                "source_locations_",
                "receiver_locations_",
                "bg_receiver_locations_",
                "sc_receiver_locations_",
            )
        )

    if checkpoint:
        for name, value in kwargs.items():
            if _has_grad_tensor(value):
                if _is_location_kwarg(name) and isinstance(value, torch.Tensor):
                    continue
                raise _DeepwaveValueError(
                    f"kwargs entry {name!r} carries a tensor with "
                    "requires_grad=True; under checkpoint=True keyword "
                    "arguments are closure-captured and would receive no "
                    "gradient -- pass differentiable optional model tensors via "
                    "optional_model_args instead."
                )

    aux_in = _auxiliary_state_of(initial_state)
    if kwargs.get("pml_freq") is None:
        inherited = _inherited_pml_freq(None, aux_in)
        if inherited is not None:
            kwargs = {**kwargs, "pml_freq": inherited}
    if kwargs.get("max_vel") is None:
        inherited_speed = _inherited_max_vel(None, aux_in)
        if inherited_speed is not None:
            kwargs = {**kwargs, "max_vel": inherited_speed}

    if spec.name in ("viscoacoustic", "viscoelastic"):
        from deepwave._physics import gsls as _gsls

        frequency, mechanisms, band = _gsls.validate_configuration(
            kwargs.get("q_freq"),
            kwargs.get("q_n_mechanisms", 1),
            kwargs.get("q_band"),
            propagator=spec.name,
        )
        kwargs = {
            **kwargs,
            "q_freq": frequency,
            "q_n_mechanisms": mechanisms,
            "q_band": band,
        }

    if kwargs.get("pml_freq") is None:
        kwargs = dict(kwargs)
        inferred, inferred_from = _infer_pml_freq(
            _active_source_order(propagator, source_amplitudes, kwargs), dt
        )
        kwargs["pml_freq"] = _InferredPmlFreq(inferred)
        _warn_pml_freq_migration(inferred, stacklevel=3, inferred_from=inferred_from)

    compiling = torch.compiler.is_compiling()
    planned_info: Any = None
    if (
        len(lengths) > 1
        and (
            kwargs.get("max_vel") is None
            or (schedule == "revolve" and kwargs.get("check_inputs", True))
        )
        and not compiling
    ):
        from deepwave._plan import plan

        prepared = plan(
            propagator,
            *model_args,
            grid_spacing,
            dt,
            **source_amplitudes,
            **(optional_model_args or {}),
            initial_state=initial_state,
            storage=segment_storage,
            **kwargs,
        )
        planned_info = prepared.info
        kwargs = {**kwargs, "max_vel": prepared.info.max_vel}

    if (
        schedule == "revolve"
        and len(lengths) > 1
        and torch.is_grad_enabled()
        and any(m.requires_grad for m in grad_models)
        and segment_storage.mode == "none"
    ):
        raise _DeepwaveRuntimeError(
            f"{spec.name}: storage_mode='none' cannot be used when a model "
            "requires gradients. Use storage='device', 'cpu', or 'disk'."
        )

    resampling = _resolve_segment_resampling(
        grid_spacing, dt, ndim, len(lengths), kwargs
    )
    if not combine and resampling is not None:
        raise _DeepwaveValueError(
            "combine=False returns the last segment's receiver amplitudes at "
            f"the internal sample rate (step_ratio={resampling.step_ratio}), "
            "because the downsampling FFT is global in time and cannot be "
            "applied per segment. Use combine=True to get user-rate receiver "
            "amplitudes for the whole run, or pass the internal time step "
            f"dt={resampling.dt:.6g} yourself so no resampling is needed."
        )
    mgsi = _check_strict_int(
        kwargs.get("model_gradient_sampling_interval", 1),
        "model_gradient_sampling_interval",
        min_value=1,
    )
    if torch.is_grad_enabled() and any(m.requires_grad for m in grad_models):
        _check_segment_mgsi_alignment(
            lengths, mgsi, 1 if resampling is None else resampling.step_ratio
        )

    from deepwave._plan import active_probe

    probe = active_probe()
    if probe is not None and probe.n_segments is not None:
        return cast(
            "_PropagatorOutput",
            propagator(
                *model_args,
                grid_spacing,
                dt,
                **source_amplitudes,
                **(optional_model_args or {}),
                initial_state=initial_state,
                storage=segment_storage,
                **kwargs,
            ),
        )

    if resampling is not None:
        source_amplitudes = {
            name: resampling.upsample(t) for name, t in source_amplitudes.items()
        }
        split_lengths = [length * resampling.step_ratio for length in lengths]
        seg_dt = resampling.dt
        seg_kwargs = {
            **kwargs,
            "model_gradient_sampling_interval": (
                int(kwargs.get("model_gradient_sampling_interval", 1))
                * resampling.step_ratio
            ),
        }
    else:
        split_lengths = list(lengths)
        seg_dt = dt
        seg_kwargs = kwargs

    # When check_output_finite=False across multiple segments, an earlier
    # segment is explicitly allowed to diverge to NaN/Inf and hand that state
    # to the next segment.  Validate all source amplitudes upfront while
    # check_inputs=True, then exempt later segments' carried-over intermediate
    # wavefields from re-failing check_inputs.
    relax_later_check_inputs = (
        len(lengths) > 1
        and seg_kwargs.get("check_inputs", True)
        and not seg_kwargs.get("check_output_finite", True)
    )
    if relax_later_check_inputs and not compiling:
        from deepwave._engine import IGNORE_LOCATION
        from deepwave._location_interpolation import Hicks as _Hicks

        for s_name, s_tensor in source_amplitudes.items():
            if s_tensor.numel() > 0 and s_tensor.device.type != "meta":
                check_t = s_tensor
                loc_name = s_name.replace("source_amplitudes", "source_locations", 1)
                loc = seg_kwargs.get(loc_name)
                loc_t = loc.locations if isinstance(loc, _Hicks) else loc
                if (
                    isinstance(loc_t, torch.Tensor)
                    and loc_t.ndim == 3
                    and loc_t.shape[:2] == s_tensor.shape[:2]
                ):
                    valid = ~(loc_t == IGNORE_LOCATION).all(dim=-1).to(
                        s_tensor.device
                    ).unsqueeze(-1)
                    check_t = torch.where(valid, check_t, torch.zeros_like(check_t))
                mask_name = s_name.replace("source_amplitudes", "source_mask", 1)
                mask = seg_kwargs.get(mask_name)
                if (
                    isinstance(mask, torch.Tensor)
                    and mask.ndim == 2
                    and mask.shape == s_tensor.shape[:2]
                ):
                    check_t = torch.where(
                        mask.to(device=s_tensor.device, dtype=torch.bool).unsqueeze(-1),
                        check_t,
                        torch.zeros_like(check_t),
                    )
                if not bool(torch.isfinite(check_t).all().item()):
                    raise _DeepwaveValueError(
                        f"{spec.name}: {s_name} must contain only finite values "
                        "(found NaN or Inf)."
                    )
    per_segment_sources = _split_sources(source_amplitudes, split_lengths)

    receiver_chunks: list[dict[str, torch.Tensor]] = []
    n_mechanisms = (
        kwargs["q_n_mechanisms"]
        if spec.name in ("viscoacoustic", "viscoelastic")
        else 1
    )
    state_names = list(
        spec._names_for_mechanisms(spec.wavefield_names, ndim, n_mechanisms)  # noqa: SLF001
    )
    public_state_names = spec.public_state_name_map(ndim, n_mechanisms)
    boundary_names = list(
        spec._names_for_mechanisms(spec.auxiliary_state_names, ndim, n_mechanisms)  # noqa: SLF001
    )
    internal_state_names = spec.internal_state_name_map(ndim, n_mechanisms)
    boundary_internal = [internal_state_names[n] for n in boundary_names]
    output_names = spec.output_names(ndim)
    recv_set = _receiver_output_names(spec)
    recv_names = [n for n in output_names if n in recv_set]
    last_output: _PropagatorOutput | None = None
    cumulative_step = 0

    if not checkpoint:
        state: Any = initial_state
        later_no_ckpt_kwargs = (
            {**seg_kwargs, "check_inputs": False}
            if relax_later_check_inputs
            else seg_kwargs
        )
        for i, length in enumerate(lengths):
            with _segment_region_errors():
                out = propagator(
                    *model_args,
                    grid_spacing,
                    seg_dt,
                    **per_segment_sources[i],
                    initial_state=state,
                    storage=segment_storage,
                    **(seg_kwargs if i == 0 else later_no_ckpt_kwargs),
                )
            if combine:
                receiver_chunks.append({n: getattr(out, n) for n in recv_names})
            state = out
            last_output = out
            cumulative_step += length
            if segment_callback is not None:
                segment_callback(cumulative_step, out)
    else:
        source_names = list(source_amplitudes.keys())
        opt_names = list(optional_model_args) if optional_model_args else []
        opt_tensors = (
            [optional_model_args[n] for n in opt_names] if optional_model_args else []
        )
        # Thread differentiable floating-point location tensors through the
        # checkpoint boundary alongside optional_model_args so location
        # optimisation works under run_segments / revolve / checkpoint_segments.
        diff_loc_keys = [
            k
            for k, v in seg_kwargs.items()
            if _is_location_kwarg(k)
            and isinstance(v, torch.Tensor)
            and v.requires_grad
            and k not in opt_names
        ]
        if diff_loc_keys:
            seg_kwargs = dict(seg_kwargs)
            for k in diff_loc_keys:
                opt_names.append(k)
                opt_tensors.append(seg_kwargs.pop(k))
        n_model, n_opt, n_src = len(model_args), len(opt_names), len(source_names)
        compute_device = model_args[0].device

        info = getattr(initial_state, "info", None)
        pin_origin = (
            seg_kwargs.get("origin") is None and seg_kwargs.get("survey_pad") is None
        )
        if info is not None and pin_origin:
            seg_kwargs = {**seg_kwargs, "origin": list(info.origin)}
            pin_origin = False

        seg_fingerprint: list[_AuxiliaryState | None] = [None]
        seg_info: list[Any] = [None]

        def wrap(
            state_plan: dict[str, _SlabSpec] | None,
            segment_kwargs: Mapping[str, Any],
            *args: Any,
        ) -> Any:
            margs, oargs, sargs = _unpack_blocks(args, n_model, n_opt, n_src)
            state_args = args[n_model + n_opt + n_src :]
            segment_state = (
                _pack_initial_state_mapping(
                    state_names,
                    state_args,
                    boundary_names,
                    boundary_internal,
                    public_state_names,
                    seg_fingerprint[0],
                    device=compute_device,
                    state_plan=state_plan,
                )
                if state_args
                else None
            )
            with _segment_region_errors():
                out = propagator(
                    *margs,
                    grid_spacing,
                    seg_dt,
                    **dict(zip(source_names, sargs, strict=True)),
                    initial_state=segment_state,
                    storage=segment_storage,
                    **dict(zip(opt_names, oargs, strict=True)),
                    **segment_kwargs,
                )
            seg_info[0] = out.info
            if boundary_names and seg_fingerprint[0] is None:
                seg_fingerprint[0] = dataclasses.replace(
                    out.auxiliary_state, _tensors={}
                )
            flat = _flat_state(out, spec, ndim, n_mechanisms)
            return tuple(flat[n] for n in state_names) + tuple(
                getattr(out, n) for n in recv_names
            )

        state_tensors, init_fp = _unpack_checkpoint_initial_state(
            initial_state,
            spec,
            state_names,
            boundary_internal,
            public_state_names,
            recv_set,
        )
        if init_fp is not None:
            seg_fingerprint[0] = init_fp

        grad_active = torch.is_grad_enabled() and _any_requires_grad(
            (
                model_args,
                opt_tensors,
                per_segment_sources,
                state_tensors,
                initial_state,
                seg_kwargs,
            )
        )
        slab_enabled = _slab_pml and len(lengths) > 1
        slab_plan: dict[str, _SlabSpec] | None = None
        state_plan: dict[str, _SlabSpec] | None = None

        if grad_active:
            model_args = [_clone_if_inference(t) for t in model_args]
            opt_tensors = [_clone_if_inference(t) for t in opt_tensors]
            per_segment_sources = [
                {k: _clone_if_inference(t) for k, t in seg.items()}
                for seg in per_segment_sources
            ]
            state_tensors = tuple(_clone_if_inference(t) for t in state_tensors)

        if schedule == "revolve" and len(lengths) > 1 and grad_active and not compiling:
            budget = (
                max(1, min(len(lengths) - 1, math.ceil(math.sqrt(len(lengths)))))
                if max_checkpoints is None
                else max_checkpoints
            )
            result_box: dict[str, Any] = {}
            rev_cfg = _RevolveConfig(
                propagator=propagator,
                spec=spec,
                ndim=ndim,
                n_mechanisms=n_mechanisms,
                grid_spacing=grid_spacing,
                seg_dt=seg_dt,
                lengths=tuple(lengths),
                split_lengths=tuple(split_lengths),
                n_model=n_model,
                opt_names=tuple(opt_names),
                source_names=tuple(source_names),
                state_names=tuple(state_names),
                public_state_names=public_state_names,
                boundary_names=tuple(boundary_names),
                boundary_internal=tuple(boundary_internal),
                recv_names=tuple(recv_names),
                storage=segment_storage,
                no_grad_storage_mode=_no_grad_storage_mode(spec, seg_kwargs),
                combine=combine,
                max_checkpoints=budget,
                checkpoint_device=checkpoint_device,
                slab_enabled=slab_enabled,
                pin_origin=pin_origin,
                seg_kwargs=dict(seg_kwargs),
                initial_fingerprint=seg_fingerprint[0],
                segment_callback=segment_callback,
                compute_device=compute_device,
                result_box=result_box,
            )
            rev_out = cast(
                "tuple[torch.Tensor, ...]",
                _apply_autograd(
                    _RevolveSegmentsFunc,
                    rev_cfg,
                    *model_args,
                    *opt_tensors,
                    *(source_amplitudes[n] for n in source_names),
                    *state_tensors,
                ),
            )
            named = dict(zip(state_names, rev_out[: len(state_names)], strict=True))
            named.update(zip(recv_names, rev_out[len(state_names) :], strict=True))
            if combine:
                receiver_chunks.append({n: named[n] for n in recv_names})
            rev_info = result_box.get("info")
            if rev_info is not None:
                if planned_info is not None:
                    rev_info = dataclasses.replace(
                        rev_info,
                        storage=planned_info.storage,
                        lossy_compression_used=planned_info.lossy_compression_used,
                        model_gradient_stride=planned_info.model_gradient_stride,
                    )
                else:
                    eff_mgsi = int(kwargs.get("model_gradient_sampling_interval", 1))
                    eff_sr = 1 if resampling is None else resampling.step_ratio
                    rev_info = dataclasses.replace(
                        rev_info,
                        storage=_resolved_storage_for_device(policy, rev_info.device),
                        lossy_compression_used=(
                            policy.lossy_compression and policy.mode != "none"
                        ),
                        model_gradient_stride=_resolved_model_gradient_stride(
                            grad_models,
                            None
                            if rev_info.backend == "compiled"
                            else rev_info.backend,
                            eff_sr,
                            eff_mgsi,
                        ),
                    )
            last_output = _output_from_flat(
                spec,
                ndim,
                named,
                result_box.get("fingerprint"),
                rev_info,
                n_mechanisms,
            )
        else:
            for i, length in enumerate(lengths):
                args = (
                    *model_args,
                    *opt_tensors,
                    *(per_segment_sources[i][n] for n in source_names),
                    *state_tensors,
                )
                if i == len(lengths) - 1 or not grad_active:
                    out_values: tuple[Any, ...] = wrap(state_plan, seg_kwargs, *args)
                else:
                    out_values = cast(
                        "tuple[Any, ...]",
                        torch.utils.checkpoint.checkpoint(
                            wrap,
                            state_plan,
                            seg_kwargs,
                            *args,
                            use_reentrant=(
                                False
                                if (compiling and schedule == "revolve")
                                else use_reentrant
                            ),
                        ),
                    )
                if i == 0 and pin_origin and seg_info[0] is not None:
                    pinned = getattr(seg_info[0], "origin", None)
                    if pinned is not None:
                        seg_kwargs = {**seg_kwargs, "origin": list(pinned)}
                    pin_origin = False
                if i == 0 and relax_later_check_inputs:
                    seg_kwargs = {**seg_kwargs, "check_inputs": False}
                named = dict(
                    zip(state_names, out_values[: len(state_names)], strict=True)
                )
                named.update(
                    zip(recv_names, out_values[len(state_names) :], strict=True)
                )
                if combine:
                    receiver_chunks.append({n: named[n] for n in recv_names})
                state_tensors = tuple(named[n] for n in state_names)
                if not all(
                    t is None or isinstance(t, torch.Tensor) for t in state_tensors
                ):
                    raise AssertionError(
                        "run_segments threads state as plain tensors, but "
                        f"{spec.name} produced a non-tensor state field."
                    )
                if slab_enabled and i < len(lengths) - 1:
                    if slab_plan is None:
                        slab_plan = _build_slab_plan(
                            spec,
                            propagator,
                            ndim,
                            seg_kwargs,
                            state_names,
                            {n: named[n] for n in state_names},
                        )
                        if slab_plan is None:
                            slab_enabled = False
                    if slab_plan is not None:
                        state_tensors = _compress_state(
                            state_tensors, state_names, slab_plan
                        )
                        state_plan = slab_plan
                if checkpoint_device is not None and i < len(lengths) - 1:
                    state_tensors = tuple(
                        t.to(checkpoint_device) if t is not None else None
                        for t in state_tensors
                    )
                last_output = _output_from_flat(
                    spec, ndim, named, seg_fingerprint[0], seg_info[0], n_mechanisms
                )
                cumulative_step += length
                if segment_callback is not None:
                    segment_callback(cumulative_step, last_output)

    if last_output is None:
        raise AssertionError("no segments were run (n_segments must be >= 1).")
    if not combine:
        return last_output
    return _combine_outputs(
        spec,
        ndim,
        last_output,
        receiver_chunks,
        resampling,
        nt=sum(lengths),
        requested_model_gradient_sampling_interval=kwargs.get(
            "model_gradient_sampling_interval", 1
        ),
    )


def snapshots(
    propagator: Callable[..., Any],
    model_args: Sequence[torch.Tensor],
    grid_spacing: float | int | Sequence[float],
    dt: float,
    source_amplitudes: Mapping[str, torch.Tensor],
    snapshot_steps: Sequence[int],
    *,
    initial_state: _InitialState | None = None,
    max_vel: float | None = None,
    courant_number: float | None = None,
    **kwargs: Any,
) -> SnapshotResult:
    """Differentiable intermediate wavefield snapshots of a propagation.

    Stability: provisional (see :doc:`/stability`).

    Runs ``propagator`` once, from step 0 to ``nt``, but breaks the run into
    contiguous segments at the requested ``snapshot_steps`` (outer-step indices)
    and returns the full wavefield state at each of those steps **inside the
    autograd graph**. A loss built on any returned snapshot is differentiable
    w.r.t. the model and source tensors, exactly as a loss on the final output
    is (the segments are chained through ``initial_state``, so autograd threads
    the adjoint state across every boundary).

    This is the read-write counterpart to the read-only ``forward_callback``
    wavefield surface: instead of *observing* a detached wavefield mid-run, the
    returned snapshots are live graph nodes you can put a loss on (e.g. to match
    a measured wavefield at an intermediate time, to regularise the field, or to
    build a wavefield-space objective for WRI-style inversion).

    Implemented as a thin, propagator-agnostic layer over :func:`run_segments`
    (each segment is a normal, differentiable propagator call with
    ``storage_mode="device"``). It therefore inherits that function's exactness
    behaviour, and the same ``model_args`` (positional)/``source_amplitudes``
    (name->tensor mapping) generic-wrapper convention: what lets one
    implementation drive any propagator, and provisional along with the rest of
    this module. Users who only want to bound backward-pass memory, rather than
    to differentiate a mid-run wavefield, should reach for
    ``checkpoint_segments=`` on the propagator itself instead.

    Snapshots are supported at any ``step_ratio``. When the user ``dt`` requires
    internal sub-stepping (``step_ratio > 1``), the driver resolves ``max_vel``
    from the whole call if omitted and resamples the whole propagation once,
    so a snapshot still equals the
    wavefield a single unsegmented run would have reached; see
    :func:`run_segments`.

    The snapshot at outer step ``s`` is the wavefield state *after* ``s`` outer
    (user) steps have been applied -- i.e. after ``s * step_ratio`` internal
    steps, the same wavefield a ``forward_callback`` observes when it is invoked
    at ``step == s`` (the forward callback fires *before* the chunk starting at
    ``step``). Snapshots are returned in the propagator's "pml" view (model
    region plus PML, finite-difference padding removed), matching
    ``CallbackState.get_wavefield(name, view="pml")``.

    Args:
        propagator: A Deepwave propagator function (``deepwave.scalar`` etc.).
        model_args: The model tensors in positional order (``(v,)`` for scalar;
            ``(lamb, mu, buoyancy)`` for elastic). Those with ``requires_grad``
            receive a gradient from any loss on the snapshots or final output.
        grid_spacing: Grid spacing, as passed to the propagator.
        dt: The user time step.
        source_amplitudes: Mapping from the propagator's flat source-amplitude
            keyword name to its tensor (e.g. ``{"source_amplitudes": src}``
            for ``scalar``, ``{"source_amplitudes_volume_rate": src}`` for
            ``acoustic``), defining ``nt``.
        snapshot_steps: The outer-step indices at which to return a snapshot.
            Each must satisfy ``1 <= step <= nt``. Duplicates are ignored and the
            order does not matter (the returned mapping is keyed by step).
        initial_state: Optional starting state (PropagatorOutput or mapping),
            threaded into the first segment.
        max_vel: Maximum wave speed, used to resolve the internal time step for
            the whole-trace resampling and passed to the propagator. If omitted,
            the propagator's preparation resolves its conservative bound.
        courant_number: Optional Courant number, affecting the resolved
            ``step_ratio`` and passed to the propagator.
        **kwargs: Remaining propagator keyword arguments forwarded to every
            segment (``source_locations``, ``receiver_locations``, ``pml_freq``,
            ``accuracy``, ``origin``, ...). ``storage_mode`` and
            :func:`run_segments`'s checkpointing parameters must not appear.

    Returns:
        A :class:`SnapshotResult`, a named ``(output, snapshots)`` tuple.
        ``output`` is the whole propagation's
        :class:`~deepwave.PropagatorOutput` (receiver amplitudes over all
        ``nt`` steps and the final wavefield state), as for a direct
        propagator call. ``snapshots`` is a ``dict`` mapping each requested
        step to a ``{wavefield_name: tensor}`` dict of that step's wavefield
        state (differentiable), keyed by :func:`deepwave.wavefield_names`
        (e.g. ``"wavefield_0"`` for ``scalar``, ``"pressure_0"``/``"vy_0"``/
        ``"vx_0"`` for 2-D ``acoustic`` -- not channel names such as ``"u"``).
    """
    _reject_storage_mode_kwarg(
        kwargs, "snapshots", ("storage", "storage_mode", *_SEGMENT_DRIVER_RESERVED)
    )
    spec = _get_spec(propagator)
    source_amplitudes, _ = _normalize_segment_compat(
        spec.name, source_amplitudes, None, kwargs
    )
    source_amplitudes = _absorb_survey_kwargs(propagator, kwargs, source_amplitudes)
    _reject_renamed_kwargs(kwargs, "snapshots")
    if not source_amplitudes:
        raise _DeepwaveValueError(
            "snapshots() requires at least one source-amplitude tensor to "
            "define the number of time steps."
        )
    model_args = list(model_args)
    if max_vel is not None:
        kwargs.setdefault("max_vel", max_vel)
    if courant_number is not None:
        kwargs.setdefault("courant_number", courant_number)

    ndim = _ndim_of(model_args, kwargs)
    nt = _nt_of(source_amplitudes)

    steps_set: set[int] = set()
    for step in snapshot_steps:
        if isinstance(step, bool):
            raise _DeepwaveTypeError(
                "snapshot_steps must contain integer step indices, not bool."
            )
        try:
            steps_set.add(operator.index(step))
        except TypeError as exc:
            raise _DeepwaveTypeError(
                "snapshot_steps must contain integer step indices, got "
                f"{type(step).__name__}."
            ) from exc
    steps = sorted(steps_set)
    if not steps:
        raise _DeepwaveValueError("snapshot_steps must contain at least one step.")
    if steps[0] < 1 or steps[-1] > nt:
        raise _DeepwaveValueError(
            f"every snapshot step must satisfy 1 <= step <= nt (= {nt}); got "
            f"{steps}. Step s returns the wavefield after s "
            "outer steps (step nt is the final state; the pre-run initial state "
            "is simply initial_state)."
        )

    boundaries = list(steps)
    if boundaries[-1] != nt:
        boundaries.append(nt)
    seg_lengths = [boundaries[0]] + [
        boundaries[i] - boundaries[i - 1] for i in range(1, len(boundaries))
    ]
    snaps: dict[int, dict[str, torch.Tensor]] = {}
    raw_n_mech = kwargs.get("q_n_mechanisms", 1)
    n_mechanisms = (
        _check_q_n_mechanisms(raw_n_mech)
        if spec.name in ("viscoacoustic", "viscoelastic")
        else 1
    )

    def grab_snapshot(cumulative_step: int, out: _PropagatorOutput) -> None:
        if cumulative_step in steps_set:
            snaps[cumulative_step] = _flat_state(out, spec, ndim, n_mechanisms)

    combined = run_segments(
        propagator,
        model_args,
        grid_spacing,
        dt,
        source_amplitudes,
        seg_lengths=seg_lengths,
        initial_state=initial_state,
        segment_callback=grab_snapshot,
        storage_mode="device",
        **kwargs,
    )
    return SnapshotResult(combined, snaps)


def revolve(
    propagator: str | Callable[..., Any],
    *args: Any,
    n_segments: int,
    max_checkpoints: int | None = None,
    checkpoint_device: str | torch.device | None = None,
    **kwargs: Any,
) -> _PropagatorOutput:
    """Run any Deepwave propagator with optimal Revolve binomial checkpointing.

    Stability: provisional (see :doc:`/stability`).

    Accepts a propagator functional (``deepwave.scalar``), propagator name
    (``"scalar"``), or ``nn.Module`` propagator instance (e.g.
    :class:`~deepwave.Scalar`) together with the propagator's positional and
    keyword arguments, and executes the run via :func:`run_segments` with
    ``checkpoint=True`` and ``schedule="revolve"``.

    Peak wavefield-state memory is strictly bounded by ``max_checkpoints``
    slab-PML-compressed states (plus one segment's forward history during
    backward recomputation), and both ``loss.backward()`` and
    ``torch.autograd.grad()`` are supported natively.

    Args:
        propagator: Any Deepwave propagator functional (``deepwave.scalar``,
            ``deepwave.acoustic``, ``deepwave.elastic``, ...), its string name,
            or a constructed ``PropagatorModule`` instance.
        *args: Positional arguments forwarded to ``propagator`` (models,
            ``grid_spacing``, ``dt`` — or starting from ``dt`` when
            ``propagator`` is a module instance).
        n_segments: Number of contiguous time segments to split into.
        max_checkpoints: Maximum number of compressed segment-boundary states
            held live in memory. Defaults to
            ``max(1, min(n_segments - 1, ceil(sqrt(n_segments))))``.
        checkpoint_device: Optional device (e.g. ``"cpu"``) on which to park
            saved checkpoint states between recomputations.
        **kwargs: Remaining keyword arguments forwarded to ``propagator``.

    Returns:
        The combined :class:`~deepwave.PropagatorOutput` for the whole run.
    """
    from deepwave._engine import delegate_checkpoint_segments
    from deepwave._survey import _resolve_propagator_and_args

    func, spec, arguments = _resolve_propagator_and_args(
        propagator, args, kwargs, caller_name="revolve"
    )
    if arguments.pop("checkpoint_segments", None) is not None:
        raise _DeepwaveTypeError(
            "revolve() controls segmentation via n_segments=; do not pass "
            "checkpoint_segments=."
        )
    return delegate_checkpoint_segments(
        func,
        spec,
        arguments,
        n_segments=n_segments,
        schedule="revolve",
        max_checkpoints=max_checkpoints,
        checkpoint_device=checkpoint_device,
    )
