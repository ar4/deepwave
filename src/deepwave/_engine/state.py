"""AuxiliaryState container, initial-state resolution, and output assembly."""

import math
from collections import abc
from collections.abc import Callable
from dataclasses import dataclass, field, fields, replace
from typing import TYPE_CHECKING, Any, Optional, cast

import torch
import torch._C._functorch as _functorch

from deepwave import _pytree
from deepwave._engine.spec import collapse_auxiliary_state_names
from deepwave._engine.validation import (
    IGNORE_LOCATION,
    _torch_is_compiling,
    _warn_once,
    is_vmap_batched,
)
from deepwave._exceptions import (
    DeepwaveFloatingPointError,
    DeepwaveNotImplementedError,
    DeepwaveRuntimeError,
    DeepwaveTypeError,
    DeepwaveValueError,
)
from deepwave.types import _RECEIVER_PREFIXES, PropagatorOutput, RunInfo

if TYPE_CHECKING:
    from deepwave._engine.spec import PropagatorSpec

AUXILIARY_STATE_FORMAT_VERSION = 2


@dataclass(frozen=True)
class _StateDescription:
    """Versioned numerical fingerprint of an auxiliary tensor bundle."""

    format_version: int
    propagator: str | None
    ndim: int | None
    accuracy: int | None
    grid_spacing: tuple[float, ...] | None
    pml_width: tuple[int, ...] | None
    boundary: tuple[str, ...] | None
    pml_freq: float | None
    max_vel: float | None
    internal_dt: float | None
    mpml_fraction: float | None
    surface_method: str | None
    q_freq: float | None
    q_band: tuple[float, float] | None
    n_mechanisms: int | None
    fit_convention: str | None
    scheme: str | None
    origin: tuple[int, ...] | None
    shape: tuple[int, ...] | None
    field_names: tuple[str, ...] | None
    field_shapes: tuple[tuple[int, ...], ...] | None


_STATE_DESCRIPTION_FIELDS: tuple[str, ...] = tuple(
    item.name for item in fields(_StateDescription) if item.name != "format_version"
)


def _is_axis_already_expanded(
    full_shape: tuple[int, ...] | None,
    tensor: Any,
    axis: int,
    slab_ndim: int,
) -> bool:
    """Return True when ``tensor`` already holds the full extent along ``axis``."""
    if (
        not isinstance(tensor, torch.Tensor)
        or full_shape is None
        or len(full_shape) < slab_ndim
        or tensor.ndim < slab_ndim
    ):
        return False
    dim = tensor.ndim - slab_ndim + axis
    full_dim = len(full_shape) - slab_ndim + axis
    return tensor.shape[dim] == full_shape[full_dim]


def _effective_slab_axes(
    values: abc.Mapping[str, torch.Tensor],
    full_shape: tuple[int, ...] | None,
    slab_axes: tuple[tuple[str, int, int, int, int], ...] | None,
) -> tuple[tuple[str, int, int, int, int], ...] | None:
    """Strip ``slab_axes`` when every tracked tensor present is already expanded."""
    if not slab_axes or full_shape is None:
        return slab_axes
    if all(
        (t := values.get(s_name)) is None
        or _is_axis_already_expanded(full_shape, t, axis, slab_ndim)
        for s_name, axis, _cut, shift, slab_ndim in slab_axes
        if shift > 0
    ):
        return None
    return slab_axes


@dataclass(frozen=True, eq=False, repr=False)
class AuxiliaryState:
    """Opaque absorbing-boundary and auxiliary state of one propagation.

    A propagator's absorbing boundary (a CFS-CPML) carries memory variables
    from one time step to the next, and continuing a simulation exactly
    requires carrying them across the join. They are implementation state, not
    physics: this object holds them so that a continuation is a matter of
    passing one value back (``prop(..., initial_state=out)``) rather than of
    naming fields whose number and shape are properties of the
    absorbing-boundary implementation.

    **The bundle is opaque as an output element**: do not index it
    positionally, and do not build on how many tensors it holds, on their
    order or on their shapes (see :doc:`/stability`). Its keys are named --
    they are the provisional internal diagnostic names listed in
    :doc:`/callback_names`. The mapping surface exists for inspection and
    debugging; the supported continuation use is to hand an ``AuxiliaryState`` back to
    a propagator unchanged.

    It is a read-only mapping from name to :class:`torch.Tensor`
    (:meth:`names`, ``bs[name]``, ``name in bs``, ``len(bs)``, iteration,
    :meth:`keys`, :meth:`items`, :meth:`values`, :meth:`as_dict`), plus
    :meth:`to` for moving it between devices and dtypes and :meth:`detach`
    for cutting the autograd graph at a join on purpose. It is not a
    :class:`torch.Tensor` and never becomes one; the tensors it holds keep
    their ``grad_fn``, so a continuation is differentiable end to end.

    ``==`` is identity comparison, deliberately: a generated ``__eq__`` would
    compare the tensors and return a ``Tensor``, making ``bs1 == bs2`` raise
    inside any ``if`` or ``in``. Use :meth:`compatible_with` to ask whether
    one auxiliary state may be reused by another call.

    Registered as a **pytree node**, so ``torch.func`` and ``torch.compile``
    reach the tensors it holds (it is one element of every propagator's
    output, so without that the output could not be flattened to tensors at
    all). C-PML memory variables may be backed internally by compact per-axis
    boundary slabs (expanded transparently on mapping access such as
    ``aux[name]``); pytree flattening preserves those compact backing tensors
    without expanding them to the full grid. The children are the tensors;
    the tensor names, slab layout metadata, and every recorded run parameter,
    ``format_version`` included, travel as the node's context and come back
    unchanged, so a state that has been through a transform is still one a
    continuation checks itself against rather than an unrecorded bundle.

    Attributes:
        propagator: The name of the propagator that produced it (e.g.
            ``"scalar"``), or ``None`` for a state that was assembled by hand
            rather than returned by a run.
        ndim: The number of spatial dimensions of the run that produced it.
        accuracy: The finite-difference order of accuracy that run used.
        pml_width: The resolved per-face PML widths, length ``2 * ndim``.
        boundary: The resolved per-face boundary conditions, length
            ``2 * ndim``, from ``{"pml", "free", "rigid", "periodic"}``.
        n_mechanisms: The number of relaxation mechanisms (1 except for the
            ``viscoacoustic`` and ``viscoelastic`` propagators).
        mpml: Whether multiaxial PML cross-damping was in use.
        shape: The shape of the tensors, ``[n_shot, *spatial]``, where the
            spatial part is the extracted survey region plus the PML. Checked:
            a continuation whose resolved simulation domain is a different
            shape is not continuing the same simulation.
        dtype: The dtype of the tensors.
        device: The device the tensors are on.
        origin: The index, in the full model, of cell 0 of the region the run
            extracted, length ``ndim``. Used (not checked) to restore the same
            survey region on a continuation. The region's *size* is checked,
            through ``shape``.
        pml_freq: The PML frequency, in Hz, that run resolved.
        max_vel: The maximum wavespeed, in m/s, that run used to build the
            PML profiles and choose its internal time step. A changed resolved
            value is incompatible with checked continuation.
        internal_dt: The internal (sub-stepped) time step, in seconds, that
            run took. Checked: it is the condition every propagator's
            ``initial_state`` documentation names for a continuation that
            exactly reproduces a single combined run.
        scheme: Names the absorbing-boundary implementation the tensors belong
            to, so that a future change of scheme cannot silently reuse state
            from the old one.
        detached_deliberately: Whether the tensors were detached from the
            autograd graph on purpose, by :meth:`detach`. A state that arrived
            detached by accident (see :meth:`detach`) is warned about; one
            marked this way is accepted silently. It is not part of
            :meth:`compatible_with`: it says nothing about what the tensors
            mean.
        format_version: The version of the tensor bundle's layout and numerical
            interpretation. A correction can require a new version, including
            in a patch release. Saved states require a compatible implementation;
            they are not a long-term interchange format. Handing
            back a state whose ``format_version`` differs from the one this
            release writes raises :class:`deepwave.DeepwaveValueError`, naming
            both versions, rather than reading the tensors as something they
            are not.

    A field recorded as ``None`` was not supplied by a run and is neither
    reported nor checked.

    """

    _tensors: abc.Mapping[str, torch.Tensor]
    propagator: str | None = None
    ndim: int | None = None
    accuracy: int | None = None
    pml_width: tuple[int, ...] | None = None
    boundary: tuple[str, ...] | None = None
    n_mechanisms: int | None = None
    mpml: bool | None = None
    mpml_fraction: float | None = None
    grid_spacing: tuple[float, ...] | None = None
    surface_method: str | None = None
    q_freq: float | None = None
    q_band: tuple[float, float] | None = None
    fit_convention: str | None = None
    field_names: tuple[str, ...] | None = None
    field_shapes: tuple[tuple[int, ...], ...] | None = None
    shape: tuple[int, ...] | None = None
    dtype: torch.dtype | None = None
    device: torch.device | None = None
    origin: tuple[int, ...] | None = None
    pml_freq: float | None = None
    scheme: str | None = "cfs-cpml"
    detached_deliberately: bool = False
    max_vel: float | None = None
    internal_dt: float | None = None
    format_version: int = AUXILIARY_STATE_FORMAT_VERSION
    _slab_axes: tuple[tuple[str, int, int, int, int], ...] | None = None
    _description: _StateDescription = field(init=False, repr=False, compare=False)
    _expanded_cache: dict[tuple[str, bool], torch.Tensor] = field(
        init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if not isinstance(self._tensors, abc.Mapping):
            raise DeepwaveTypeError(
                "AuxiliaryState requires a mapping of field names to torch.Tensors, "
                f"got {type(self._tensors).__name__}."
            )
        raw_tensors = dict(self._tensors)
        for k, v in raw_tensors.items():
            if not isinstance(k, str):
                raise DeepwaveTypeError(
                    f"auxiliary_state keys must be str, got {type(k).__name__}."
                )
            if not isinstance(v, torch.Tensor):
                raise DeepwaveTypeError(
                    f"auxiliary_state[{k!r}] must be a torch.Tensor, got "
                    f"{type(v).__name__}."
                )
        object.__setattr__(self, "_tensors", raw_tensors)
        object.__setattr__(self, "_expanded_cache", {})
        # Coerce list metadata to tuples (never str/bytes) so equality checks
        # and TorchDynamo pytree contexts remain hashable and consistent.
        for seq_field in (
            "pml_width",
            "boundary",
            "grid_spacing",
            "origin",
            "shape",
            "q_band",
            "field_names",
        ):
            val = getattr(self, seq_field)
            if isinstance(val, list):
                object.__setattr__(self, seq_field, tuple(val))
        for nested_field in ("field_shapes", "_slab_axes"):
            val = getattr(self, nested_field)
            if isinstance(val, list) or (
                isinstance(val, tuple) and any(isinstance(x, list) for x in val)
            ):
                object.__setattr__(
                    self,
                    nested_field,
                    tuple(tuple(x) if isinstance(x, list) else x for x in val),
                )
        if not isinstance(self.format_version, int) or isinstance(
            self.format_version, bool
        ):
            raise DeepwaveTypeError(
                "auxiliary_state's format_version must be an int, but got "
                f"{self.format_version!r} of type {type(self.format_version).__name__}."
            )
        names, shapes = self.field_names, self.field_shapes
        if names is None and self._tensors:
            names = tuple(self._tensors)
            object.__setattr__(self, "field_names", names)
        if shapes is None and self._tensors:
            slab_map = (
                {n: (ax, sh, s_ndim) for n, ax, _cut, sh, s_ndim in self._slab_axes}
                if self._slab_axes
                else {}
            )
            logical_shapes: list[tuple[int, ...]] = []
            for name, t in self._tensors.items():
                shp = list(t.shape)
                info = slab_map.get(name)
                if info is not None:
                    ax, sh, s_ndim = info
                    dim = t.ndim - s_ndim + ax
                    if 0 <= dim < len(shp) and not _is_axis_already_expanded(
                        self.shape, t, ax, s_ndim
                    ):
                        shp[dim] += sh
                logical_shapes.append(tuple(shp))
            shapes = tuple(logical_shapes)
            object.__setattr__(self, "field_shapes", shapes)
        object.__setattr__(
            self,
            "_description",
            _StateDescription(
                self.format_version,
                self.propagator,
                self.ndim,
                self.accuracy,
                self.grid_spacing,
                self.pml_width,
                self.boundary,
                self.pml_freq,
                self.max_vel,
                self.internal_dt,
                self.mpml_fraction,
                self.surface_method,
                self.q_freq,
                self.q_band,
                self.n_mechanisms,
                self.fit_convention,
                self.scheme,
                self.origin,
                self.shape,
                names,
                shapes,
            ),
        )

    @classmethod
    def _from_flat(
        cls,
        tensors: abc.Mapping[str, torch.Tensor],
        fingerprint: Optional["AuxiliaryState"] = None,
    ) -> "AuxiliaryState":
        values = dict(tensors)
        if fingerprint is None:
            return cls(values)
        first_shape = fingerprint.shape
        slab_axes = fingerprint._slab_axes  # noqa: SLF001
        if not slab_axes:
            for val in values.values():
                first_shape = tuple(val.shape)
                break
        else:
            slab_axes = _effective_slab_axes(values, first_shape, slab_axes)
        return replace(
            fingerprint,
            _tensors=values,
            shape=first_shape,
            _slab_axes=slab_axes,
            detached_deliberately=(
                fingerprint.detached_deliberately
                and all(not t.requires_grad for t in values.values())
            ),
        )

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_expanded_cache"] = {}
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        for key, value in state.items():
            object.__setattr__(self, key, value)
        if "_expanded_cache" not in self.__dict__:
            object.__setattr__(self, "_expanded_cache", {})

    def _expand_tensor(
        self, name: str, tensor: torch.Tensor, *, cache: bool = True
    ) -> torch.Tensor:
        if not self._slab_axes:
            return tensor
        for s_name, axis, cut_lo_view, shift, slab_ndim in self._slab_axes:
            if s_name == name:
                if shift <= 0 or tensor.ndim < slab_ndim:
                    return tensor
                if _is_axis_already_expanded(self.shape, tensor, axis, slab_ndim):
                    return tensor
                dim = tensor.ndim - slab_ndim + axis
                can_cache = (
                    cache
                    and not _torch_is_compiling()
                    and not _functorch.is_functorch_wrapped_tensor(tensor)
                    and torch.autograd.forward_ad._current_level < 0  # noqa: SLF001
                    and not torch.is_inference_mode_enabled()
                )
                cache_key = (name, torch.is_grad_enabled())
                if can_cache:
                    cached = self._expanded_cache.get(cache_key)
                    if cached is not None:
                        return cached
                from deepwave._engine.storage_plan import expand_pml_slab

                expanded = expand_pml_slab(tensor, dim, cut_lo_view, shift)
                if can_cache:
                    self._expanded_cache[cache_key] = expanded
                return expanded
        return tensor

    @property
    def names(self) -> tuple[str, ...]:
        """The names of the tensors, in order."""
        return tuple(self._tensors)

    def keys(self) -> abc.KeysView[str]:
        """The names of the tensors, as a mapping view."""
        return self._tensors.keys()

    def items(self) -> abc.ItemsView[str, torch.Tensor]:
        """The ``(name, tensor)`` pairs, as a mapping view."""
        return self.as_dict().items()

    def values(self) -> abc.ValuesView[torch.Tensor]:
        """The tensors, as a mapping view."""
        return self.as_dict().values()

    def as_dict(self) -> dict[str, torch.Tensor]:
        """A fresh ``dict`` of the tensors (expanding compact C-PML slabs lazily)."""
        if not self._slab_axes:
            return dict(self._tensors)
        return {n: self._expand_tensor(n, t) for n, t in self._tensors.items()}

    def __getitem__(self, name: str) -> torch.Tensor:
        try:
            tensor = self._tensors[name]
        except KeyError:
            raise KeyError(
                f"{name!r} is not part of this auxiliary state; it holds "
                f"{', '.join(self._tensors) or '(nothing)'}."
            ) from None
        return self._expand_tensor(name, tensor)

    def __contains__(self, name: object) -> bool:
        return name in self._tensors

    def __iter__(self) -> abc.Iterator[str]:
        return iter(self._tensors)

    def __len__(self) -> int:
        return len(self._tensors)

    def to(
        self,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> "AuxiliaryState":
        """A copy with the tensors moved to ``device`` and/or cast to ``dtype``.

        The recorded ``device``/``dtype`` are updated to match. Neither is part
        of the compatibility check (:meth:`compatible_with`), so a round trip
        through another device -- which is what
        :func:`deepwave.checkpointing.run_segments`'s ``checkpoint_device``
        does -- is legitimate.
        """
        if device is None and dtype is None:
            return self
        moved = {n: t.to(device=device, dtype=dtype) for n, t in self._tensors.items()}
        first: torch.Tensor | None = None
        for val in moved.values():
            first = val
            break
        return replace(
            self,
            _tensors=moved,
            dtype=self.dtype if first is None else first.dtype,
            device=self.device if first is None else first.device,
        )

    def detach(self) -> "AuxiliaryState":
        """A copy whose tensors are detached from the autograd graph.

        Cutting the graph at a segment join deliberately -- truncated
        backpropagation through a long simulation -- is indistinguishable,
        from inside a propagator, from having lost the gradient by accident,
        so this records the intent: a state detached this way is accepted
        silently, while one that arrived detached is warned about.

        This detaches the auxiliary state alone, which is **not** by itself
        enough to truncate anything: the physical wavefields of the same join
        are separate fields and stay attached, so the graph is not cut, no
        memory is freed, and the gradient is still the full one. Use
        :meth:`PropagatorOutput.detach`, which cuts every field of the join,
        unless you are assembling the continuation state field by field and
        detaching the rest yourself.
        """
        return replace(
            self,
            _tensors={n: t.detach() for n, t in self._tensors.items()},
            detached_deliberately=True,
        )

    def _mismatches(self, other: "AuxiliaryState") -> list[str]:
        differing: list[str] = []
        for name in _STATE_DESCRIPTION_FIELDS:
            mine = getattr(self._description, name)
            theirs = getattr(other._description, name)  # noqa: SLF001
            if mine is None or theirs is None:
                continue
            if isinstance(mine, float) and isinstance(theirs, float):
                if name == "internal_dt" and mine != 0.0 and theirs != 0.0:
                    same = math.isclose(
                        abs(mine), abs(theirs), rel_tol=1e-12, abs_tol=0.0
                    )
                else:
                    same = math.isclose(mine, theirs, rel_tol=1e-12, abs_tol=0.0)
            elif (
                isinstance(mine, tuple)
                and isinstance(theirs, tuple)
                and len(mine) == len(theirs)
                and all(isinstance(x, float) for x in mine + theirs)
            ):
                same = all(
                    math.isclose(x, y, rel_tol=1e-12, abs_tol=0.0)
                    for x, y in zip(mine, theirs, strict=True)
                )
            else:
                same = mine == theirs
            if not same:
                differing.append(name)
        if self.mpml is not None and other.mpml is not None and self.mpml != other.mpml:
            differing.append("mpml")
        return differing

    def compatible_with(self, other: "AuxiliaryState") -> bool:
        """Whether a call described by ``other`` may reuse this auxiliary state.

        Compares ``format_version`` -- a bundle written to a different layout
        is not readable as this one whatever else matches -- and then the
        recorded run parameters that determine what the tensors
        mean: propagator, ndim, accuracy, pml_width, boundary, n_mechanisms,
        mpml, scheme, shape and internal_dt, as well as the resolved grid,
        attenuation and absorbing-boundary profile. ``dtype`` and ``device``
        are deliberately excluded (see :meth:`to`). A changed ``pml_freq`` or
        ``max_vel`` is incompatible with checked continuation.

        ``shape`` is included -- although :meth:`to` cannot change it -- because
        it is what pins the *size* of the survey region the tensors describe.
        ``origin`` pins where that region starts; without ``shape`` a
        continuation whose sources or receivers have moved outside the
        previous region can have the state re-read at a larger extent and
        silently zero-padded, displacing every field.
        """
        if not isinstance(other, AuxiliaryState):
            raise DeepwaveTypeError(
                "compatible_with expects an AuxiliaryState, got "
                f"{type(other).__name__}."
            )
        return self.format_version == other.format_version and not self._mismatches(
            other
        )

    def _check_compatible(self, other: "AuxiliaryState", stacklevel: int = 3) -> None:
        if self.format_version != other.format_version:
            raise DeepwaveValueError(
                f"This auxiliary_state has format_version={self.format_version!r}, "
                f"but this version of Deepwave writes and reads "
                f"format_version={other.format_version!r}. The layout of the "
                "auxiliary state changed between the two, so its tensors cannot "
                "be read as this call's state. Produce the state again with this "
                "version of Deepwave, or drop initial_state to start from rest."
            )
        differing = self._mismatches(other)
        if differing:
            recorded = ", ".join(f"{n}={getattr(self, n)!r}" for n in differing)
            requested = ", ".join(f"{n}={getattr(other, n)!r}" for n in differing)
            source = (
                "a previous run"
                if self.propagator is None
                else f"a {self.propagator} run"
            )
            raise DeepwaveValueError(
                f"This auxiliary_state came from {source} with {recorded}; this "
                f"call has {requested}. An auxiliary state can only be reused by "
                "a call with the same propagator, ndim, accuracy, pml_width, "
                "boundary, number of relaxation mechanisms, PML scheme, "
                "simulation-domain shape and internal time step. Drop "
                "initial_state to start from rest, or re-run the first call with "
                "the settings you want."
            )
        if self.propagator is None and len(self._tensors):
            _warn_once(
                f"auxiliary_state_unrecorded:{other.propagator}",
                "This auxiliary_state records no propagator, so none of the "
                "consistency checks could be performed: it was assembled by "
                "hand, or its recorded run parameters were blanked, rather "
                "than being returned by a propagation. Deepwave cannot tell "
                "whether these tensors belong to this call's propagator, "
                "accuracy, PML or grid, and a mismatch will produce finite "
                "but wrong numbers rather than an error. Pass a boundary "
                "state that a run returned (initial_state=out, or "
                "out.final_state) if you want it checked.",
                UserWarning,
                stacklevel,
            )

    def __repr__(self) -> str:
        parts = [self.propagator if self.propagator is not None else "unrecorded"]
        if self.ndim is not None:
            parts.append(f"ndim={self.ndim}")
        if self.accuracy is not None:
            parts.append(f"accuracy={self.accuracy}")
        if self.pml_width is not None:
            parts.append(f"pml_width={self.pml_width}")
        parts.append(f"{len(self._tensors)} fields")
        if self.shape is not None:
            parts.append(f"shape={self.shape}")
        if self.dtype is not None:
            parts.append(str(self.dtype).replace("torch.", ""))
        if self.device is not None:
            parts.append(str(self.device))
        if self.detached_deliberately:
            parts.append("detached_deliberately")
        return f"{type(self).__name__}({', '.join(parts)})"

    __str__ = __repr__


AuxiliaryState.__module__ = "deepwave"

AUXILIARY_STATE_PARAMETER_NAMES: tuple[str, ...] = tuple(
    item.name
    for item in fields(AuxiliaryState)
    if item.name not in ("_tensors", "_description", "_expanded_cache", "_slab_axes")
)
_AuxiliaryStateContext = tuple[
    tuple[str, ...],
    tuple[Any, ...],
    tuple[tuple[str, int, int, int, int], ...] | None,
]


def _flatten_auxiliary_state(
    state: AuxiliaryState,
) -> tuple[list[Any], _AuxiliaryStateContext]:
    # Preserve compact PML slabs through pytree roundtrips (vmap/jvp/grad/
    # checkpoint) rather than eagerly expanding and caching full-grid tensors.
    return list(state._tensors.values()), (  # noqa: SLF001
        state.names,
        tuple(getattr(state, name) for name in AUXILIARY_STATE_PARAMETER_NAMES),
        state._slab_axes,  # noqa: SLF001
    )


def _unflatten_auxiliary_state(
    children: abc.Iterable[Any], context: _AuxiliaryStateContext
) -> AuxiliaryState:
    names, parameters, slab_axes = context
    values = tuple(children)
    if len(values) != len(names):
        raise DeepwaveValueError(
            f"AuxiliaryState: cannot be rebuilt from {len(values)} tensors, "
            f"because the {len(names)} names it was flattened from "
            f"({', '.join(names)}) each need one. A pytree unflatten must be "
            "given back exactly the children the matching flatten produced."
        )
    param_map = dict(zip(AUXILIARY_STATE_PARAMETER_NAMES, parameters, strict=True))
    tensor_map = dict(zip(names, values, strict=True))
    eff_slabs = _effective_slab_axes(tensor_map, param_map.get("shape"), slab_axes)
    if not all(isinstance(value, torch.Tensor) for value in values):
        # PyTorch's ``torch.func.vmap`` builds a temporary output template by
        # unflattening integer sentinels before rebuilding with real tensors.
        # Construct only the metadata-bearing template here; normal public
        # construction still validates every auxiliary field as a Tensor.
        placeholder = object.__new__(AuxiliaryState)
        object.__setattr__(placeholder, "_tensors", tensor_map)
        object.__setattr__(placeholder, "_slab_axes", eff_slabs)
        object.__setattr__(placeholder, "_expanded_cache", {})
        object.__setattr__(placeholder, "_description", None)
        for name, value in param_map.items():
            object.__setattr__(placeholder, name, value)
        return placeholder
    return AuxiliaryState(tensor_map, _slab_axes=eff_slabs, **param_map)


def _flatten_auxiliary_state_with_keys(
    state: AuxiliaryState,
) -> tuple[list[tuple[Any, Any]], _AuxiliaryStateContext]:
    children, context = _flatten_auxiliary_state(state)
    return [
        (_pytree.mapping_key(name), child)
        for name, child in zip(state.names, children, strict=True)
    ], context


_pytree.register(
    AuxiliaryState,
    _flatten_auxiliary_state,
    _unflatten_auxiliary_state,
    _flatten_auxiliary_state_with_keys,
)


def collapse_auxiliary_state_values(
    public_wavefield_names: abc.Sequence[str],
    values: abc.Sequence[torch.Tensor],
    auxiliary_state_names: abc.Collection[str],
    make_state: Callable[[dict[str, torch.Tensor]], AuxiliaryState],
) -> list[Any]:
    """Fold ``auxiliary_state_names`` out of ``values`` into one ``AuxiliaryState``."""
    if not auxiliary_state_names:
        return list(values)
    if len(public_wavefield_names) != len(values):
        raise AssertionError(
            f"Got {len(values)} state values for {len(public_wavefield_names)} state "
            "names."
        )
    collected: dict[str, torch.Tensor] = {}
    collapsed: list[Any] = []
    slot: int | None = None
    for name, value in zip(public_wavefield_names, values, strict=True):
        if name in auxiliary_state_names:
            collected[name] = value
            if slot is None:
                slot = len(collapsed)
                collapsed.append(None)
            continue
        collapsed.append(value)
    if slot is None:
        raise AssertionError(
            f"None of the auxiliary-state names {sorted(auxiliary_state_names)} "
            f"appear in the public wavefield names {list(public_wavefield_names)}."
        )
    collapsed[slot] = make_state(collected)
    return collapsed


_INITIAL_FIELD_SUFFIXES = ("_0", "_m1")
_STORAGE_PARAMETERS = ("storage", "storage_mode", "storage_path", "storage_compression")


def non_finite_output_message(
    propagator: str,
    name: str,
    n_non_finite: int,
    info: RunInfo | None = None,
) -> str:
    ran = ""
    if info is not None:
        ran = (
            f" (nt={info.nt}, dt={info.internal_dt * info.step_ratio:g} for the "
            "propagation that produced it, which under checkpoint_segments is "
            "one segment rather than the whole run)"
        )
    return (
        f"deepwave.{propagator} produced non-finite output: {name!r} contains "
        f"{n_non_finite} non-finite values{ran}. This usually means the "
        "simulation diverged. Check the CFL condition "
        "(deepwave.discretisation.cfl_condition), that the model contains no "
        "zero, negative or non-finite values, and that any initial wavefield "
        "and the source amplitudes are finite. Pass check_output_finite=False "
        "to disable this check."
    )


def check_outputs_finite(
    propagator: str,
    names: abc.Sequence[str],
    values: abc.Sequence[Any],
    info: RunInfo | None = None,
) -> None:
    """Raises if any tensor a propagator is about to return is non-finite.

    The output-only divergence check behind every propagator's
    ``check_output_finite`` argument. It costs **one** device
    synchronisation, not one per output: each output tensor is reduced to a
    0-dimensional flag on the device, the flags are stacked, and a single
    ``.item()`` reads the answer back. The per-output second pass that names
    the offender and counts its bad elements runs only when the run has
    already failed, so its cost never lands on a healthy call.

    ``torch.isfinite`` materialises a boolean mask before reducing it, so the
    check transiently allocates one byte per element of the largest output it
    is looking at. That is small beside the output itself (one byte against
    four or eight) and is freed as soon as the reduction is done, but it is
    not nothing on a run that is already at the edge of its memory.

    All top-level tensors and any tensors inside ``auxiliary_state`` are
    checked in **one** device synchronisation (inspecting compact PML slabs
    directly without expanding them). A non-finite tensor inside
    ``auxiliary_state`` is reported under the public output name
    ``"auxiliary_state"`` rather than an internal diagnostic key name.

    The check is also skipped for outputs carrying a functorch wrapper
    (``vmap``, ``jvp``, ``torch.func.grad``): reading a value back from a
    batched tensor is not permitted inside those transforms.

    Args:
        propagator: The propagator's public name (e.g. ``"scalar"``).
        names: The public output field names.
        values: The matching output values, in the same order. Entries that
            are neither tensors nor :class:`deepwave.AuxiliaryState` are
            ignored.
        info: The run metadata, quoted in the message.

    Raises:
        deepwave.DeepwaveFloatingPointError: If any checked output contains a
            ``NaN`` or an ``Inf``.

    """
    if _torch_is_compiling():
        return
    tensor_fields: list[tuple[str, torch.Tensor]] = []
    for n, v in zip(names, values, strict=True):
        if isinstance(v, torch.Tensor):
            tensor_fields.append((n, v))
        elif isinstance(v, AuxiliaryState):
            # Inspect raw _tensors directly so compact PML slabs are never
            # lazily expanded during finiteness checks.
            tensor_fields.extend(
                (n, t)
                for t in v._tensors.values()  # noqa: SLF001
                if t.numel() > 0
            )
    if not tensor_fields or any(
        _functorch.is_functorch_wrapped_tensor(v) for _, v in tensor_fields
    ):
        return
    if bool(
        torch.stack([torch.isfinite(v).all() for _, v in tensor_fields]).all().item()
    ):
        return
    for name, value in tensor_fields:
        finite = torch.isfinite(value)
        if not bool(finite.all().item()):
            raise DeepwaveFloatingPointError(
                non_finite_output_message(
                    propagator, name, int((~finite).sum().item()), info
                )
            )
    raise AssertionError(
        f"deepwave.{propagator}'s output finiteness check disagreed between passes."
    )


def link_empty_outputs(outputs: abc.Sequence[torch.Tensor]) -> tuple[torch.Tensor, ...]:
    """Gives an empty output the autograd connection the others carry.

    An unrequested receiver channel is returned as an empty Tensor rather
    than omitted, so that the positional return and the named view have the
    same fields on every call. How that Tensor is *built*, though,
    used to differ between the backends: the compiled backend allocates it
    inside its ``torch.autograd.Function``, which marks every returned
    Tensor differentiable, while an eager core allocates it with
    ``torch.empty`` in plain Python and then never writes to it, leaving a
    detached leaf. ``acoustic_vti`` managed to disagree with *itself*, its
    synthetic pressure channel and its cut-back stress channels going
    through ``Tensor.new_empty``, which does not inherit the flag, on both
    backends.

    So ``out.receivers["y"].sum().backward()`` on an unrequested channel
    raised ``RuntimeError: element 0 of tensors does not require grad``
    under ``backend="eager"`` and quietly succeeded under
    ``backend="compiled"`` -- output autograd behaviour that depended on the
    backend, which the interface forbids. The working behaviour is the one
    to keep: an empty Tensor contributes nothing to any gradient, so
    backward through it is a no-op, and a spurious error on an output the
    caller did not ask for is not something to preserve.

    Attaching the empties to the graph here, on the one funnel every
    propagator returns through, makes that behaviour the behaviour
    everywhere: an empty output requires grad exactly when the call's
    non-empty outputs do, and backward through it reaches the same inputs
    with a zero gradient, on every backend and every propagator. When
    nothing in the call requires grad (including under ``torch.no_grad``),
    there is nothing to attach to and the outputs are returned unchanged.

    Args:
        outputs: A propagator's flat positional outputs.

    Returns:
        The same outputs, with any detached empty ones reattached.

    """
    outputs = tuple(outputs)
    empty = [
        i
        for i, t in enumerate(outputs)
        if t.numel() == 0 and not t.requires_grad and t.is_floating_point()
    ]
    if not empty:
        return outputs
    anchors = [t for t in outputs if t.requires_grad and t.ndim > 0]
    if not anchors:
        return outputs
    link = anchors[0].reshape(-1)[:0].sum()
    for anchor in anchors[1:]:
        link = link + anchor.reshape(-1)[:0].sum().to(link.dtype)
    linked = list(outputs)
    for i in empty:
        linked[i] = outputs[i] + link.to(outputs[i].dtype)
    return tuple(linked)


def shape_empty_receivers(
    outputs: abc.Sequence[torch.Tensor],
    names: abc.Sequence[str],
    info: RunInfo | None,
) -> tuple[torch.Tensor, ...]:
    """Ensure every empty receiver output has 3-D shape ``[n_shots, 0, nt]``."""
    outputs = tuple(outputs)
    n_rec = sum(1 for name in names if name.startswith(_RECEIVER_PREFIXES))
    if n_rec == 0:
        return outputs
    start = len(outputs) - n_rec
    receivers = outputs[start:]
    if all(a.dim() == 3 for a in receivers):
        return outputs
    n_shots, nt = 0, 0
    for a in receivers:
        if a.dim() == 3:
            n_shots, nt = a.shape[0], a.shape[2]
            break
    else:
        for t in outputs[:start]:
            if t.dim() > 1:
                n_shots = t.shape[0]
                break
        nt = 0 if info is None else info.nt
    shaped = list(outputs)
    for i in range(start, len(outputs)):
        if outputs[i].dim() != 3:
            shaped[i] = outputs[i].reshape(n_shots, 0, nt)
    return tuple(shaped)


def _make_propagator_output(
    out_names: abc.Sequence[str],
    out_values: abc.Sequence[Any],
    out_info: RunInfo | None,
) -> PropagatorOutput:
    if torch.compiler.is_compiling():
        from deepwave.types import _CompiledPropagatorOutput

        return cast(
            "PropagatorOutput",
            _CompiledPropagatorOutput(out_names, out_values, info=out_info),
        )
    return PropagatorOutput(out_names, out_values, info=out_info)


def named_output(
    spec: "PropagatorSpec",
    ndim: int,
    outputs: abc.Sequence[torch.Tensor],
    info: RunInfo | None = None,
    *,
    accuracy: int | None = None,
    boundary: abc.Sequence[str] | None = None,
    n_mechanisms: int = 1,
    mpml: bool = False,
    scheme: str = "cfs-cpml",
    names: abc.Sequence[str] | None = None,
    state_names: abc.Sequence[str] | None = None,
    fold_names: abc.Sequence[str] | None = None,
    check_output_finite: bool = True,
    slab_axes: tuple[tuple[str, int, int, int, int], ...] | None = None,
) -> PropagatorOutput:
    """Wraps a propagator's positional outputs in a :class:`PropagatorOutput`.

    ``outputs`` is the flat list of state tensors in *public* order (see
    ``PropagatorSpec.public_wavefield_names``) followed by the receiver
    amplitudes. The names come from ``spec.output_names(ndim)``, so the named
    view tracks the positional return automatically. Any state fields the spec
    declares as auxiliary state are collected into a single
    :class:`AuxiliaryState` occupying the position of the first of them.

    ``info`` is attached as run metadata. The three fields the engine can fill
    itself -- ``ndim``, ``wavefield_names`` and ``receiver_names`` -- are
    filled here when the propagator left them at their defaults, so that every
    propagator gets them without repeating the derivation.

    Args:
        spec: The calling propagator's specification.
        ndim: The number of spatial dimensions.
        outputs: The flat positional outputs, before the collapse.
        info: The run metadata (see :class:`RunInfo`).
        accuracy: The finite-difference order of accuracy this call resolved,
            recorded in the auxiliary state's compatibility fingerprint.
        boundary: The resolved per-face boundary conditions (see
            :func:`boundary_condition_names`), likewise recorded.
        n_mechanisms: The number of relaxation mechanisms, likewise recorded.
        mpml: Whether multiaxial PML cross-damping was used, likewise recorded.
        scheme: Names the absorbing-boundary implementation, likewise recorded.
        names: The public output names, overriding ``spec.output_names(ndim)``.
            Only the attenuating propagators pass this: their field count
            depends on ``q_n_mechanisms``, which the spec's
            ``Callable[[int], list[str]]`` name functions cannot see.
        state_names: The public state names, overriding
            ``spec.public_state_names(ndim)``, for the same reason. Pass both
            or neither.
        fold_names: The state names carried opaquely in the auxiliary state,
            overriding ``spec.auxiliary_state_names(ndim)``, for the same
            reason: the attenuating propagators fold their GSLS memory
            variables, and how many of those there are depends on
            ``q_n_mechanisms``.
        check_output_finite: Whether to check that the returned wavefields and
            receiver amplitudes contain no ``NaN`` or ``Inf`` (see
            :func:`check_outputs_finite`). This is the single funnel every
            propagator returns through, so the check lives here rather than in
            each of them.
        slab_axes: Optional compact per-axis C-PML slab descriptors
            ``(name, axis, cut, shift, ndim)`` recorded on the returned
            :class:`AuxiliaryState`.

    Raises:
        deepwave.DeepwaveFloatingPointError: If ``check_output_finite`` and any
            returned wavefield or receiver-amplitude tensor is non-finite.

    """
    if (names is None) != (state_names is None):
        raise AssertionError(
            "named_output's names and state_names overrides must be given together."
        )
    if not isinstance(check_output_finite, bool):
        raise DeepwaveTypeError(
            "check_output_finite must be a bool, "
            f"got {type(check_output_finite).__name__}."
        )
    resolved_names, n_public_state = resolved_output_names(
        spec, ndim, names, state_names, fold_names
    )
    outputs = shape_empty_receivers(link_empty_outputs(outputs), resolved_names, info)
    state_list = list(
        spec.public_state_names(ndim) if state_names is None else state_names
    )
    fold = spec.auxiliary_state_names(ndim) if fold_names is None else list(fold_names)
    if not fold:
        if len(resolved_names) != len(outputs):
            raise AssertionError(
                f"{spec.name} returned {len(outputs)} outputs "
                f"for {len(resolved_names)} names."
            )
        if check_output_finite:
            check_outputs_finite(spec.name, resolved_names, outputs, info)
        return _make_propagator_output(
            resolved_names,
            outputs,
            complete_run_info(info, ndim, resolved_names, n_public_state),
        )
    if len(resolved_names) != len(outputs) - len(fold) + 1:
        raise AssertionError(
            f"{spec.name} returned {len(outputs)} outputs for {len(resolved_names)} "
            "names "
            f"with {len(fold)} folded into auxiliary_state."
        )
    n_state = len(state_list)
    logical_shape: tuple[int, ...] | None = (
        tuple(outputs[0].shape) if (n_state > 0 and outputs[0].ndim > 1) else None
    )

    def make_state(tensors: "dict[str, torch.Tensor]") -> AuxiliaryState:
        first: torch.Tensor | None = None
        for val in tensors.values():
            first = val
            break
        return AuxiliaryState(
            tensors,
            propagator=spec.name,
            ndim=ndim,
            accuracy=accuracy,
            pml_width=None if info is None else tuple(info.pml_width),
            boundary=None if boundary is None else tuple(boundary),
            n_mechanisms=n_mechanisms,
            mpml=mpml,
            mpml_fraction=None if info is None else info.mpml_fraction,
            grid_spacing=None if info is None else info.grid_spacing,
            surface_method=None if info is None else info.surface_method,
            q_freq=None if info is None else info.q_freq,
            q_band=None if info is None else info.q_band,
            fit_convention=(
                ("gsls-nnls-debye-v1" if n_mechanisms > 1 else "single-sls-exact-v1")
                if spec.name in ("viscoacoustic", "viscoelastic")
                else None
            ),
            shape=(
                logical_shape
                if logical_shape is not None
                else (None if first is None else tuple(first.shape))
            ),
            dtype=None if first is None else first.dtype,
            device=None if first is None else first.device,
            origin=None if info is None else tuple(info.origin),
            pml_freq=None if info is None else info.pml_freq,
            scheme=scheme,
            max_vel=None if info is None else info.max_vel,
            internal_dt=None if info is None else info.internal_dt,
            _slab_axes=slab_axes if slab_axes else None,
        )

    values = collapse_auxiliary_state_values(
        state_list, outputs[:n_state], fold, make_state
    )
    values.extend(outputs[n_state:])
    if check_output_finite:
        check_outputs_finite(spec.name, resolved_names, values, info)
    return _make_propagator_output(
        resolved_names,
        values,
        complete_run_info(info, ndim, resolved_names, n_public_state),
    )


def resolved_output_names(
    spec: "PropagatorSpec",
    ndim: int,
    names: abc.Sequence[str] | None = None,
    state_names: abc.Sequence[str] | None = None,
    fold_names: abc.Sequence[str] | None = None,
) -> tuple[list[str], int]:
    """Return ``(public_output_names, n_public_state_fields)``."""
    if (names is None) != (state_names is None):
        raise AssertionError("the output-name overrides must be given together.")
    resolved = list(spec.output_names(ndim) if names is None else names)
    resolved_state = list(
        spec.public_state_names(ndim) if state_names is None else state_names
    )
    fold = spec.auxiliary_state_names(ndim) if fold_names is None else list(fold_names)
    if not fold:
        return resolved, len(resolved_state)
    return resolved, len(collapse_auxiliary_state_names(resolved_state, fold))


_RUN_INFO_FIELDS: tuple[str, ...] = tuple(f.name for f in fields(RunInfo))


def complete_run_info(
    info: RunInfo | None,
    ndim: int,
    output_names: abc.Sequence[str],
    n_state_fields: int,
) -> RunInfo | None:
    """Fill engine-determined ``ndim``, ``wavefield_names``, and ``receiver_names``."""
    if info is None:
        return None
    updates: dict[str, Any] = {}
    if not info.ndim:
        updates["ndim"] = ndim
    if not info.wavefield_names:
        updates["wavefield_names"] = tuple(output_names[:n_state_fields])
    if not info.receiver_names:
        updates["receiver_names"] = tuple(output_names[n_state_fields:])
    if not updates:
        return info
    return RunInfo(**{n: updates.get(n, getattr(info, n)) for n in _RUN_INFO_FIELDS})


def auxiliary_state_of(initial_state: Any | None) -> AuxiliaryState | None:
    if isinstance(initial_state, PropagatorOutput):
        try:
            return initial_state.auxiliary_state
        except AttributeError:
            return None
    if isinstance(initial_state, abc.Mapping):
        candidate = initial_state.get("auxiliary_state")
        if isinstance(candidate, AuxiliaryState):
            return candidate
    return None


def inherited_pml_freq(
    pml_freq: float | None, auxiliary_state: AuxiliaryState | None
) -> float | None:
    return (
        auxiliary_state.pml_freq
        if (pml_freq is None and auxiliary_state is not None)
        else pml_freq
    )


def inherited_max_vel(
    max_vel: float | None, auxiliary_state: AuxiliaryState | None
) -> float | None:
    return (
        auxiliary_state.max_vel
        if (max_vel is None and auxiliary_state is not None)
        else max_vel
    )


def stored_region_of(
    initial_state: Any | None,
) -> tuple[tuple[int, ...] | None, tuple[int, ...] | None]:
    origin: tuple[int, ...] | None = None
    extent: tuple[int, ...] | None = None
    if isinstance(initial_state, PropagatorOutput) and initial_state.info is not None:
        origin = tuple(initial_state.info.origin)
        extent = tuple(initial_state.info.extent)
    if origin is None:
        state = auxiliary_state_of(initial_state)
        if state is not None and state.origin is not None:
            origin = tuple(state.origin)
    return origin, extent


def _channel_interpolates(
    mode: str,
    location: Any,
    offset: list[float] | None,
    *,
    check_all_ignored: bool = True,
    check_inputs: bool = True,
) -> bool | None:
    from deepwave import _location_interpolation as _li

    if isinstance(location, _li.Hicks):
        return True
    if not isinstance(location, torch.Tensor) or location.numel() == 0:
        return None
    if is_vmap_batched(location):
        raise DeepwaveNotImplementedError(
            "source/receiver locations do not support vmap."
        )
    if _torch_is_compiling():
        return _li._should_interpolate(location, mode, offset=offset)  # noqa: SLF001
    if (not check_all_ignored or not check_inputs) and (
        mode == "none" or not location.is_floating_point()
    ):
        return False
    if not check_inputs and (
        mode == "hicks"
        or (mode == "auto" and location.is_floating_point() and location.requires_grad)
    ):
        return True
    if bool(torch.all(location == IGNORE_LOCATION)):
        return None
    return _li._should_interpolate(location, mode, offset=offset)  # noqa: SLF001


def resolved_location_interpolation(
    mode: str,
    location_groups: abc.Sequence[abc.Sequence[Any]],
    offset_groups: abc.Sequence[abc.Sequence[list[float] | None] | None] | None = None,
    *,
    check_inputs: bool = True,
) -> str:
    """Which location interpolation a call's coordinates actually resolve to.

    ``"auto"`` -- the default -- means "interpolate only where it is needed",
    so what it resolved to is a property of the coordinates, not of the
    argument. This reports the answer for the call as a whole:

    * ``"none"`` -- nothing was interpolated; every channel that has locations
      took the exact on-node path;
    * ``"hicks"`` -- something was interpolated, and within each kind of
      location (the sources, the receivers, ...) every channel that has
      locations took the same path;
    * ``"mixed"`` -- one kind of location was split across the two paths: some
      of its channels were interpolated and others were not.

    ``"none"`` and ``"hicks"`` are deliberately the same words the
    ``location_interpolation`` argument uses, so that the answer is spelled
    the way the request would be. ``"mixed"`` has no argument counterpart
    because it is not a mode you can ask for: it is what per-component
    routing produces on a multi-channel propagator whose channels differ,
    and reporting it as plain ``"hicks"`` would tell a reader that
    coordinates were band-limited when some of them were not.

    Sources are compared with sources and receivers with receivers, never with
    each other, so the ordinary single-channel arrangement of an off-node
    source and on-node receivers is ``"hicks"`` and not ``"mixed"``: there is
    no per-component routing there to report. Only a propagator with several
    channels of one kind can be ``"mixed"``.

    Channels with no locations are ignored: a propagator with nothing on a
    channel has taken neither path there. ``None``, an empty Tensor and a
    Tensor of nothing but :data:`deepwave.IGNORE_LOCATION` all count as
    nothing.

    Recorded in :attr:`RunInfo.location_interpolation_used`.

    Args:
        mode: The ``location_interpolation`` argument.
        location_groups: The propagator's location arguments, grouped by kind
            (one group for the sources, one for each set of receivers), before
            they are resolved to integer grid indices. Each entry of a group is
            one channel: a Tensor, a :class:`deepwave.Hicks`, or ``None``.
        offset_groups: The half-cell component offsets, parallel to
            ``location_groups``. ``None``, either for the whole argument or for
            one group, means those channels are on the reference node, which is
            the case for the regular-grid propagators.
        check_inputs: When ``False``, avoid host-synchronising
            ``IGNORE_LOCATION`` checks when the interpolation mode is already
            unambiguously ``"hicks"``.

    """
    if offset_groups is None:
        offset_groups = [None] * len(location_groups)
    interpolated, mixed = 0, False
    for locations, offsets in zip(location_groups, offset_groups, strict=True):
        g_off: abc.Sequence[list[float] | None] = (
            [None] * len(locations) if offsets is None else offsets
        )
        raw = [
            _channel_interpolates(
                mode, loc, off, check_all_ignored=False, check_inputs=check_inputs
            )
            for loc, off in zip(locations, g_off, strict=True)
        ]
        if any(s is True for s in raw) and any(s is False for s in raw):
            raw = [
                _channel_interpolates(
                    mode, loc, off, check_all_ignored=True, check_inputs=check_inputs
                )
                if s is False
                else s
                for s, loc, off in zip(raw, locations, g_off, strict=True)
            ]
        states = [s for s in raw if s is not None]
        if states and not all(s == states[0] for s in states):
            mixed = True
        interpolated += sum(states)
    return "mixed" if mixed else ("none" if interpolated == 0 else "hicks")


def resolved_state_shape(
    wavefields: abc.Sequence[torch.Tensor | None] | None,
) -> tuple[int, ...] | None:
    if wavefields is None:
        return None
    for wf in wavefields:
        if wf is not None and wf.dim() > 1:
            return tuple(wf.shape)
    return None


def check_auxiliary_state(
    auxiliary_state: AuxiliaryState | None,
    spec: "PropagatorSpec",
    ndim: int,
    accuracy: int,
    pml_width: abc.Sequence[int],
    boundary: abc.Sequence[str],
    pml_freq: float,
    n_mechanisms: int = 1,
    mpml: bool = False,
    scheme: str = "cfs-cpml",
    *,
    inputs_require_grad: bool,
    wavefields: abc.Sequence[torch.Tensor | None] | None = None,
    max_vel: float | None = None,
    internal_dt: float | None = None,
    grid_spacing: float | abc.Sequence[float] | None = None,
    mpml_fraction: float | None = None,
    surface_method: str | None = None,
    q_freq: float | None = None,
    q_band: tuple[float, float] | None = None,
    fold_names: abc.Sequence[str] | None = None,
) -> None:
    """Rejects an auxiliary state that this call cannot reuse.

    Raises :class:`deepwave.DeepwaveValueError` when any of the recorded
    propagator, ndim, accuracy, pml_width, boundary, number of relaxation
    mechanisms, mpml flag, scheme, simulation-domain shape or internal time
    step or other recorded numerical configuration differs from this call's
    resolved value. An unidentifiable manually constructed state can only be
    checked for the fields it records.

    ``dtype`` and ``device`` are deliberately not checked here:
    :func:`deepwave.prepare_wavefields` already raises specific,
    better-worded errors for both, and checking them here would break the
    legitimate device round trip of
    :func:`deepwave.checkpointing.run_segments`'s ``checkpoint_device``.

    The *shape* is checked, from ``wavefields`` -- this call's prepared
    (padded) state tensors, whose spatial shape is the simulation domain it
    resolved. A state returned by a run knows the domain it belongs to, and
    :func:`deepwave.get_survey_extents_from_wavefields` will otherwise
    fall back to reading it as an unpadded model-region wavefield when the
    padded reading no longer contains every source and receiver -- silently
    continuing at a different extent, with every field displaced by the PML
    width. ``prepare_wavefields`` cannot catch that, because by then the
    extents have already been chosen to make the shape fit.

    ``inputs_require_grad`` says whether any model, source-amplitude or
    initial-wavefield tensor of *this* call requires grad; the caller computes
    it from the tensors it already holds (:func:`any_requires_grad`). It is one
    of the four conditions of :func:`warn_if_gradient_history_lost`.
    """
    if auxiliary_state is None:
        return
    expected_names = (
        spec.auxiliary_state_names(ndim) if fold_names is None else list(fold_names)
    )
    if len(auxiliary_state) and expected_names:
        missing = [n for n in expected_names if n not in auxiliary_state]
        if missing:
            raise DeepwaveValueError(
                "initial_state's auxiliary_state is missing "
                f"{', '.join(repr(n) for n in missing)}. A boundary state is "
                "one opaque bundle and must be passed back whole "
                f"(this call's has {len(expected_names)} fields; the one "
                f"supplied has {len(auxiliary_state)}). Pass initial_state=out, "
                "or out.auxiliary_state unchanged; leave auxiliary_state out "
                "of initial_state altogether to start its fields from rest."
            )
    state_shape = resolved_state_shape(wavefields)
    auxiliary_state._check_compatible(  # noqa: SLF001
        AuxiliaryState(
            {},
            propagator=spec.name,
            ndim=ndim,
            accuracy=accuracy,
            pml_width=tuple(pml_width),
            boundary=tuple(boundary),
            n_mechanisms=n_mechanisms,
            mpml=mpml,
            mpml_fraction=mpml_fraction,
            grid_spacing=(
                None
                if grid_spacing is None
                else tuple(float(x) for x in grid_spacing)
                if isinstance(grid_spacing, abc.Sequence)
                else (float(grid_spacing),) * ndim
            ),
            surface_method=surface_method,
            q_freq=q_freq,
            q_band=q_band,
            fit_convention=(
                ("gsls-nnls-debye-v1" if n_mechanisms > 1 else "single-sls-exact-v1")
                if spec.name in ("viscoacoustic", "viscoelastic")
                else None
            ),
            shape=state_shape,
            field_names=tuple(expected_names),
            field_shapes=(
                tuple(state_shape for _ in expected_names)
                if state_shape is not None
                else None
            ),
            origin=None,
            pml_freq=pml_freq,
            scheme=scheme,
            max_vel=max_vel,
            internal_dt=internal_dt,
        ),
        stacklevel=4,
    )
    warn_if_gradient_history_lost(auxiliary_state, inputs_require_grad, stacklevel=3)


def warn_if_gradient_history_lost(
    auxiliary_state: AuxiliaryState | None,
    inputs_require_grad: bool,
    stacklevel: int = 3,
) -> None:
    """Warns when an auxiliary state arrived detached but ought not to have.

    ``torch.utils.checkpoint(..., use_reentrant=True)`` runs the wrapped
    function under ``torch.no_grad()`` and re-attaches only the top-level
    :class:`torch.Tensor` elements of its return, so the tensors held inside
    a returned ``auxiliary_state`` come back detached. Threading such a state
    into the next call severs the gradient across the join, and nothing
    raises: the gradient is simply computed as though the earlier run had not
    happened.

    The warning fires only when all four of these hold, so that legitimate
    code is not nagged:

    1. the state has a recorded fingerprint, so it came from a real run
       rather than being assembled by hand;
    2. *every* one of its tensors is detached;
    3. gradients are enabled at this call;
    4. some model, source-amplitude or initial-wavefield input to this call
       requires grad. The initial wavefields are included because inverting
       for one of them -- a photoacoustic initial-pressure reconstruction,
       say -- with no model or source parameter under inversion is precisely
       a case where the severed gradient matters and nothing else would
       report it.

    A state marked by :meth:`AuxiliaryState.detach` is exempt: the detachment
    was asked for.
    """
    if (
        auxiliary_state is None
        or auxiliary_state.detached_deliberately
        or auxiliary_state.propagator is None
        or not len(auxiliary_state)
        or not inputs_require_grad
        or not torch.is_grad_enabled()
        or any(t.requires_grad for t in auxiliary_state._tensors.values())  # noqa: SLF001
    ):
        return
    _warn_once(
        f"auxiliary_state_detached:{auxiliary_state.propagator}",
        "This auxiliary_state's tensors carry no gradient history, so the "
        "gradient of this call will not reach the run that produced it. A "
        "propagator wrapped in `torch.utils.checkpoint(..., "
        "use_reentrant=True)` returns its auxiliary state detached, because "
        "the reentrant implementation re-attaches only the tensors at the "
        "top level of the return. Pass `use_reentrant=False`, or, if the "
        "detachment is intended (truncated backpropagation), pass "
        "`initial_state=out.detach()`.",
        UserWarning,
        stacklevel,
    )


class ContinuationOriginError(DeepwaveValueError):
    """A continuation was asked for a different region than its state covers.

    A :class:`deepwave.DeepwaveValueError`, so it is caught and reported like
    any other bad argument; the distinct type exists only so that
    :func:`deepwave.checkpointing.run_segments`, which manufactures the
    ``initial_state`` its later segments are given, can recognise this one
    error and restate it in terms the caller can act on (it never passed that
    state, so advice about it is unactionable). Not exported.

    The three arguments the restatement needs are carried on the exception
    rather than parsed back out of its message.
    """

    def __init__(
        self,
        message: str,
        *,
        selector: str,
        selected_origin: abc.Sequence[int],
        stored_origin: abc.Sequence[int],
        stored_extent: abc.Sequence[int] | None,
    ) -> None:
        super().__init__(message)
        self.selector = selector
        self.selected_origin = tuple(selected_origin)
        self.stored_origin = tuple(stored_origin)
        self.stored_extent = None if stored_extent is None else tuple(stored_extent)


def _stored_region_text(
    stored_origin: abc.Sequence[int], stored_extent: abc.Sequence[int] | None
) -> str:
    extent = f", extent {list(stored_extent)}" if stored_extent is not None else ""
    return f"origin {list(stored_origin)}{extent}"


def _initial_state_supplies_a_field(initial_state: Any | None) -> bool:
    if isinstance(initial_state, PropagatorOutput):
        try:
            items: dict[str, Any] = dict(initial_state.final_state)
        except (AttributeError, DeepwaveRuntimeError):
            return False
    elif isinstance(initial_state, abc.Mapping):
        items = dict(initial_state)
    else:
        return False
    state = items.pop("auxiliary_state", None)
    if isinstance(state, AuxiliaryState) and len(state):
        return True
    return any(v is not None for v in items.values())


def check_continuation_survey_pad_origin(
    initial_state: Any | None,
    survey_pad: int | abc.Sequence[int | None] | None,
    survey_origin: abc.Sequence[int],
) -> None:
    """Polices the ``survey_pad`` half of the continuation rule.

    The companion of :func:`_check_continuation_origin`, which covers an
    explicit ``origin=``. ``survey_pad`` cannot be checked there: the region
    it selects is not known until the survey extents have been resolved
    against *this* call's own source and receiver positions, which happens
    after ``initial_state`` has been merged. So it is checked here, from the
    origin the call actually resolved.

    Without it, a continuation that moves the survey -- the same
    ``survey_pad`` around sources that have moved -- selects a
    same-shaped region somewhere else in the model and continues the stored
    wavefields there. The shape check passes (the shapes do agree), nothing
    else looks at the region in model coordinates, and every field is
    silently propagated through the wrong part of the model.

    Args:
        initial_state: The caller's ``initial_state`` argument, if any.
        survey_pad: The caller's ``survey_pad`` argument. ``None`` means this
            call did not select its region that way, so there is nothing for
            this function to check.
        survey_origin: The origin this call resolved, which with
            ``survey_pad`` given is the one ``survey_pad`` selected.

    Raises:
        ContinuationOriginError: If the region ``survey_pad`` selected is not
            the region ``initial_state`` was produced in.
    """
    if survey_pad is None or initial_state is None:
        return
    stored_origin, stored_extent = stored_region_of(initial_state)
    if (
        stored_origin is None
        or not _initial_state_supplies_a_field(initial_state)
        or tuple(survey_origin) == stored_origin
    ):
        return
    raise ContinuationOriginError(
        f"survey_pad selects the region at origin {list(survey_origin)}, "
        "which disagrees with the region the initial_state was produced in "
        f"({_stored_region_text(stored_origin, stored_extent)}). Continuing "
        "there would propagate the stored wavefields through a different "
        "part of the model. Omit survey_pad to continue in the stored "
        "region, or start a new simulation (leave initial_state out) if the "
        "survey really has moved.",
        selector="survey_pad",
        selected_origin=tuple(survey_origin),
        stored_origin=stored_origin,
        stored_extent=stored_extent,
    )


def _check_continuation_origin(
    *,
    origin: abc.Sequence[int] | None,
    stored_origin: tuple[int, ...] | None,
    stored_extent: tuple[int, ...] | None,
    state_has_fields: bool,
) -> None:
    if not state_has_fields or origin is None or stored_origin is None:
        return
    if tuple(origin) != stored_origin:
        raise ContinuationOriginError(
            f"origin={list(origin)} disagrees with the region the "
            "initial_state was produced in "
            f"({_stored_region_text(stored_origin, stored_extent)}). Omit "
            "origin to continue in the stored region, or pass initial "
            f"wavefields that belong to the region origin={list(origin)} "
            "selects.",
            selector="origin",
            selected_origin=tuple(origin),
            stored_origin=stored_origin,
            stored_extent=stored_extent,
        )


def resolve_initial_state(
    initial_state: Any | None,
    wavefield_args: dict[str, torch.Tensor | None],
    origin: abc.Sequence[int] | None = None,
    survey_pad: int | abc.Sequence[int | None] | None = None,
    ignore: abc.Container[str] = (),
    auxiliary_state_names: abc.Collection[str] = (),
    propagator: str | None = None,
) -> tuple[dict[str, torch.Tensor | None], list[int] | None]:
    """Merges an optional ``initial_state`` bundle into explicit wavefield args.

    ``initial_state`` lets a previous propagation's state be fed straight back
    in to continue a simulation, without naming every initial-wavefield
    argument by hand. It may be either:

    - a :class:`PropagatorOutput` (e.g. the return of a previous propagation
      call); its receiver-amplitude fields are ignored (they are outputs, not
      state) so a whole output can be passed directly; or
    - any mapping from public state name to tensor, plus the key
      ``"auxiliary_state"`` holding a :class:`AuxiliaryState` -- which is what
      :attr:`PropagatorOutput.final_state` is.

    Each entry fills the correspondingly-named initial-wavefield argument that
    was not given explicitly. Because the propagators name their output
    wavefields with the *same* names as their initial-wavefield arguments, the
    round trip ``out = scalar(...); scalar(..., initial_state=out)`` continues
    the simulation (see the propagators' ``initial_state`` documentation for
    the condition under which it exactly reproduces a single combined run).

    A ``"auxiliary_state"`` entry is unpacked into the individual internal
    wavefield slots it holds. Supplying a field both inside it and as a
    separate key, or both in ``initial_state`` and as an explicit argument,
    raises rather than silently preferring one, and so does supplying a
    auxiliary state that holds only some of its fields (it is one bundle, and
    the absent fields would otherwise silently start from rest). An empty
    auxiliary state is accepted, and means exactly that.

    The individual absorbing-boundary and attenuation-memory auxiliary field
    names are not accepted as keys on any propagator: they are carried
    opaquely, under the one ``"auxiliary_state"`` key, and a call that names
    one raises pointing at ``initial_state=out``.

    When ``initial_state`` is a :class:`PropagatorOutput` carrying a
    :class:`RunInfo` (i.e. it was produced by an earlier propagation, not
    hand-built), and the caller supplied neither ``origin`` nor
    ``survey_pad`` themselves, the survey origin of that earlier run is
    recovered from its ``RunInfo`` and returned so the continuation call
    extracts the same region rather than guessing origin zero from the
    wavefield shape. A bare :class:`AuxiliaryState` records its own ``origin``
    and is used the same way.

    Args:
        initial_state: The bundle, or ``None`` (in which case ``wavefield_args``
            is returned unchanged, paired with ``origin``).
        wavefield_args: An ordered mapping from each initial-wavefield argument
            name to the value passed explicitly (or ``None``). Defines the set
            of valid names, in the propagator's internal flat order.
        origin: The caller's own ``origin`` argument, if any. Passed through
            unchanged unless it is ``None`` and can be recovered from
            ``initial_state``.
        survey_pad: The caller's own ``survey_pad`` argument, if any. Only
            used to decide whether recovering ``origin`` is appropriate
            (``survey_pad`` and ``origin`` are mutually exclusive), so it is
            not itself returned.
        ignore: Names to skip silently if present in ``initial_state`` (the
            receiver output names of a full :class:`PropagatorOutput`).
        auxiliary_state_names: The names this propagator carries in its
            :class:`AuxiliaryState`, spelled as the bundle keys them and as
            ``wavefield_args`` names their slots. That is the internal
            spelling for the absorbing-boundary auxiliaries, whose two
            spellings coincide, but not for the attenuating propagators'
            GSLS memory, which is ``r_0`` internally and ``r_mech0`` here.
            Empty for a propagator that folds nothing, which leaves every
            name a public one.
        propagator: The calling propagator's name, used to decide whether the
            pre-fold auxiliary key spellings are deprecated or rejected.

    Returns:
        A tuple of:

        - ``wavefield_args`` with the ``None`` entries filled from
          ``initial_state``. The order (hence unpacking order) is preserved.
        - The resolved ``origin``: ``origin`` unchanged if given, otherwise
          recovered from ``initial_state`` when possible, otherwise ``None``.

    Raises:
        DeepwaveTypeError: if ``initial_state`` is neither a
            :class:`PropagatorOutput` nor a mapping, or if its
            ``"auxiliary_state"`` entry is not a :class:`AuxiliaryState`.
        DeepwaveValueError: if a wavefield is supplied both in
            ``initial_state`` and as an explicit argument (ambiguous), if
            ``initial_state`` contains an unrecognised key (catches typos), or
            if its ``"auxiliary_state"`` holds some but not all of this
            propagator's auxiliary-state fields.

    """
    resolved_origin = list(origin) if origin is not None else None
    if initial_state is None:
        return wavefield_args, resolved_origin
    recovering_origin = resolved_origin is None and survey_pad is None
    stored_origin: tuple[int, ...] | None = None
    stored_extent: tuple[int, ...] | None = None
    if isinstance(initial_state, PropagatorOutput):
        items: dict[str, Any] = dict(initial_state.as_dict())
        if initial_state.info is not None:
            stored_origin = tuple(initial_state.info.origin)
            stored_extent = tuple(initial_state.info.extent)
        if recovering_origin and stored_origin is not None:
            resolved_origin = list(stored_origin)
    elif isinstance(initial_state, abc.Mapping):
        items = dict(initial_state)
    else:
        raise DeepwaveTypeError(
            "initial_state must be a PropagatorOutput or a mapping from "
            f"initial-wavefield name to Tensor, got {type(initial_state).__name__}."
        )

    from_aux: set[str] = set()
    if "auxiliary_state" in items:
        state = items.pop("auxiliary_state")
        if not isinstance(state, AuxiliaryState):
            raise DeepwaveTypeError(
                "initial_state's 'auxiliary_state' entry must be a "
                "deepwave.AuxiliaryState (take it from a previous call's "
                f"out.auxiliary_state), got {type(state).__name__}."
            )
        if stored_origin is None and state.origin is not None:
            stored_origin = tuple(state.origin)
        if resolved_origin is None and recovering_origin and state.origin is not None:
            resolved_origin = list(state.origin)
        for name, raw in state._tensors.items():  # noqa: SLF001
            value = state._expand_tensor(name, raw, cache=False)  # noqa: SLF001
            if name in items:
                raise DeepwaveValueError(
                    f"{name!r} was given both inside initial_state's "
                    "auxiliary_state and as a separate initial_state key; "
                    "provide it in only one place."
                )
            items[name] = value
            from_aux.add(name)

    _check_continuation_origin(
        origin=origin,
        stored_origin=stored_origin,
        stored_extent=stored_extent,
        state_has_fields=any(
            v is not None for n, v in items.items() if n not in ignore
        ),
    )

    resolved = {**wavefield_args}
    legacy: list[str] = []
    for name, value in items.items():
        if name not in resolved:
            if name in ignore:
                continue
            valid = _public_state_key_names(resolved, auxiliary_state_names)
            raise DeepwaveValueError(
                f"initial_state contains unexpected key {name!r}; the valid "
                f"initial-state names are: {', '.join(valid)}."
            )
        if value is not None and name in auxiliary_state_names and name not in from_aux:
            legacy.append(name)
        if value is None:
            continue
        if resolved[name] is not None:
            container = (
                "initial_state's auxiliary_state"
                if name in from_aux
                else "initial_state"
            )
            raise DeepwaveValueError(
                f"{name!r} was given both in {container} and as an explicit "
                "argument; provide it in only one place."
            )
        resolved[name] = value
    if legacy:
        _reject_legacy_state_keys(legacy, propagator)
    return resolved, resolved_origin


def _public_state_key_names(
    wavefield_args: abc.Mapping[str, Any], auxiliary_state_names: abc.Collection[str]
) -> list[str]:
    names = [n for n in wavefield_args if n not in auxiliary_state_names]
    if auxiliary_state_names:
        names.append("auxiliary_state")
    return names


def _reject_legacy_state_keys(names: abc.Sequence[str], propagator: str | None) -> None:
    listed = ", ".join(repr(n) for n in names)
    plural, verb = ("keys", "name") if len(names) > 1 else ("key", "names")
    prefix = "" if propagator is None else f"{propagator}: "
    raise DeepwaveValueError(
        f"{prefix}initial_state {plural} {listed} {verb} absorbing-boundary "
        "or attenuation-memory auxiliary fields, which are not accepted as "
        "initial_state keys. To continue a run, pass the previous output as "
        "initial_state=out (or initial_state=out.final_state, or its auxiliary_state)."
    )


def validate_caller_initial_state_keys(
    supplied: abc.Mapping[str, Any],
    caller_state: Any,
    propagator_name: str,
    state_names: abc.Sequence[str],
    boundary_internal: abc.Sequence[str],
    public_state_names: abc.Mapping[str, str],
    receiver_names: abc.Container[str],
) -> None:
    """Validate an unpacked ``initial_state`` mapping and its ``auxiliary_state``.

    Shared by :mod:`deepwave.checkpointing` and :func:`deepwave.survey` so both
    multi-segment and multi-batch entry points enforce identical key,
    ``AuxiliaryState``-type, and legacy-key rules as direct propagator calls.
    """
    if caller_state is not None and not isinstance(caller_state, AuxiliaryState):
        raise DeepwaveTypeError(
            "initial_state's 'auxiliary_state' entry must be a "
            "deepwave.AuxiliaryState (take it from a previous call's "
            f"out.auxiliary_state), got {type(caller_state).__name__}."
        )
    valid = [public_state_names[n] for n in state_names if n not in boundary_internal]
    if boundary_internal:
        valid.append("auxiliary_state")
    boundary_public = {public_state_names[n] for n in boundary_internal}
    known = set(public_state_names.values())
    if isinstance(caller_state, AuxiliaryState):
        for name in supplied:
            if name in caller_state:
                raise DeepwaveValueError(
                    f"{name!r} was given both inside initial_state's "
                    "auxiliary_state and as a separate initial_state key; "
                    "provide it in only one place."
                )
    for name in supplied:
        if name not in known and name not in receiver_names:
            raise DeepwaveValueError(
                f"initial_state contains unexpected key {name!r}; the valid "
                f"initial-state names are: {', '.join(valid)}."
            )
    legacy = [
        name
        for name, value in supplied.items()
        if name in boundary_public and value is not None
    ]
    if legacy:
        _reject_legacy_state_keys(legacy, propagator_name)
