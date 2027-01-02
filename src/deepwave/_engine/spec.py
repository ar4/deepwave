"""Declarative propagator specification, config, and channel/option schemas."""

import importlib
import inspect
from collections import abc
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Literal

import torch

from deepwave._engine.validation import assume_constant_result
from deepwave._exceptions import (
    DEPRECATION_REMOVAL_VERSION as _DEPRECATION_REMOVAL_VERSION,
)
from deepwave._exceptions import (
    DeepwaveTypeError,
    DeepwaveValueError,
    warn_deprecated_name,
)
from deepwave.types import StorageMode


def dim_names(ndim: int) -> list[str]:
    """Return trailing axis names for ``ndim`` (``['x']``, ``['y', 'x']``, ...)."""
    return ["z", "y", "x"][3 - ndim :]


class CoreFamily(IntEnum):
    """Native engine kinematic core family (matches ``dw_abi.h``)."""

    SCALAR = 1
    STAGGERED_SCALAR = 2
    ELASTIC = 3


@dataclass(frozen=True)
class PropagatorConfig:
    """Canonical immutable non-tensor config shared across all 10 propagators."""

    spec_name: str
    grid_spacing: tuple[float, ...]
    dt: float
    nt: int
    step_ratio: int
    accuracy: int
    pml_width: tuple[int, ...]
    boundary: tuple[int, ...]
    n_shots: int
    storage_mode: StorageMode
    storage_path: str
    storage_compression: bool
    storage_dtype: torch.dtype | None = None
    mpml: bool = False
    n_mechanisms: int = 1
    max_vel_pinned: bool = False
    surface_method: Literal["ivm", "pm"] = "ivm"
    pm_c_batched: bool | None = None
    forward_callback: Any | None = None
    backward_callback: Any | None = None
    callback_frequency: int = 1
    backward_callback_needs_forward_wavefield: bool = False
    allow_compact_pml: bool = True
    user_models_requiring_grad: tuple[str, ...] = ()


Stability = Literal["stable", "provisional", "experimental", "deprecated"]


def _no_auxiliary_state_names(ndim: int) -> list[str]:
    del ndim
    return []


def _no_channels(ndim: int) -> list[str]:
    del ndim
    return []


def scalar_channels(ndim: int) -> list[str]:
    del ndim
    return ["u"]


def velocity_channels(ndim: int) -> list[str]:
    return ["z", "y", "x"][-ndim:]


def pressure_velocity_channels(ndim: int) -> list[str]:
    return ["p", *velocity_channels(ndim)]


def volume_rate_velocity_channels(ndim: int) -> list[str]:
    return ["volume_rate", *velocity_channels(ndim)]


def pressure_rate_velocity_channels(ndim: int) -> list[str]:
    return ["pressure_rate", *velocity_channels(ndim)]


_EMPTY_ALIASES: abc.Mapping[str, str] = {}

_CHANNEL_KIND_STEMS: abc.Mapping[str, tuple[str, ...]] = {
    "source": ("source_amplitudes", "source_locations", "source_mask"),
    "receiver": ("receiver_locations", "receiver_mask"),
    "bg_receiver": ("bg_receiver_locations", "bg_receiver_mask"),
    "sc_receiver": ("sc_receiver_locations", "sc_receiver_mask"),
}

_FN_ACCEPTS_N_MECH: dict[Any, bool] = {}


@dataclass(frozen=True)
class PropagatorSpec:
    """Declarative metadata describing one wave propagator family."""

    name: str
    staggered: bool
    model_names: Callable[[int], list[str]]
    wavefield_names: Callable[[int], list[str]]
    n_source_types: Callable[[int], int]
    n_receiver_types: Callable[[int], int]
    output_names: Callable[[int], list[str]]
    status: Stability = "stable"
    ndims: tuple[int, ...] = (1, 2, 3)
    source_channels: Callable[[int], list[str]] = _no_channels
    receiver_channels: Callable[[int], list[str]] = _no_channels
    bg_receiver_channels: Callable[[int], list[str]] = _no_channels
    channel_suffixes: bool = True
    channel_aliases: abc.Mapping[str, str] = field(
        default_factory=lambda: _EMPTY_ALIASES
    )
    deprecated_source_channels: abc.Mapping[str, str] = field(
        default_factory=lambda: _EMPTY_ALIASES
    )
    synthetic_source_channels: frozenset[str] = frozenset()
    synthetic_receiver_channels: frozenset[str] = frozenset()
    supported_options: frozenset[str] = frozenset()
    auxiliary_state_names: Callable[[int], list[str]] = _no_auxiliary_state_names
    public_wavefield_names: Callable[[int], list[str]] | None = None
    state_name_renames: Callable[[int], dict[str, str]] | None = None
    python_backend_storage_modes: tuple[str, ...] = ("device",)
    python_backend_backward_callback: bool = False
    has_compiled_backend: bool = True
    has_forward_wavefield: bool = False
    pml_slab_axes: Callable[[int], dict[str, int]] | None = None
    core: CoreFamily = CoreFamily.STAGGERED_SCALAR
    is_born: bool = False
    born_spec_name: str | None = None
    zero_wavefields: Callable[..., None] | None = None
    storage_slot_flags_fn: (
        Callable[[list[torch.Tensor], int, int], list[bool]] | None
    ) = None
    grad_model_batched_fn: (
        Callable[[list[torch.Tensor], int, int], list[bool]] | None
    ) = None

    def wavefield_names_for(self, ndim: int, n_mechanisms: int = 1) -> list[str]:
        return list(
            self._names_for_mechanisms(self.wavefield_names, ndim, n_mechanisms)
        )

    def get_storage_slot_flags(
        self, models: list[torch.Tensor], ndim: int, n_mechanisms: int = 1
    ) -> list[bool]:
        if self.storage_slot_flags_fn is not None:
            return self.storage_slot_flags_fn(models, ndim, n_mechanisms)
        return [m.requires_grad for m in models]

    def get_grad_model_batched(
        self, models: list[torch.Tensor], ndim: int, n_mechanisms: int = 1
    ) -> list[bool]:
        if self.grad_model_batched_fn is not None:
            return self.grad_model_batched_fn(models, ndim, n_mechanisms)
        return [m.ndim == ndim + 1 and m.shape[0] > 1 for m in models]

    def n_models(self, ndim: int) -> int:
        return len(self.model_names(ndim))

    def n_wavefields(self, ndim: int) -> int:
        return len(self.wavefield_names(ndim))

    def has_bg_receivers(self) -> bool:
        return bool(self.bg_receiver_channels(2))

    def all_channels(self, kind: str) -> list[str]:
        channels = self._channels(kind, 3)
        return list(channels) + [
            c for c in self._channels(kind, 2) if c not in channels
        ]

    def _channels(self, kind: str, ndim: int) -> list[str]:
        if kind == "source":
            return list(self.source_channels(ndim))
        if kind in ("receiver", "sc_receiver"):
            return list(self.receiver_channels(ndim))
        if kind == "bg_receiver":
            return list(self.bg_receiver_channels(ndim))
        raise AssertionError(f"unknown channel kind {kind!r}")

    def channel_kwargs(self, kind: str, channel: str) -> tuple[str, ...]:
        stems = _CHANNEL_KIND_STEMS.get(kind)
        if stems is None:
            raise AssertionError(f"unknown channel kind {kind!r}")
        return (
            stems
            if not self.channel_suffixes
            else tuple(f"{s}_{channel}" for s in stems)
        )

    @assume_constant_result
    def canonical_channel(self, channel: str, kind: str = "receiver") -> str:
        channel = self.channel_aliases.get(channel, channel)
        return (
            self.deprecated_source_channels.get(channel, channel)
            if kind == "source"
            else channel
        )

    @assume_constant_result
    def deprecated_channel_replacement(self, kind: str, channel: str) -> str | None:
        if kind != "source":
            return None
        return self.deprecated_source_channels.get(
            self.channel_aliases.get(channel, channel)
        )

    def channel_alias_groups(self) -> dict[str, list[str]]:
        groups: dict[str, list[str]] = {}
        for alias, canonical in self.channel_aliases.items():
            groups.setdefault(canonical, []).append(alias)
        return groups

    def describe_channels(self, kind: str) -> str:
        two_d = set(self._channels(kind, 2))
        groups = self.channel_alias_groups()
        deprecated: dict[str, list[str]] = {}
        if kind == "source":
            for old, new in self.deprecated_source_channels.items():
                deprecated.setdefault(new, []).append(old)
        parts = []
        for ch in self.all_channels(kind):
            part = repr(ch)
            aliases = groups.get(ch, [])
            if aliases:
                s = ", ".join(repr(a) for a in sorted(aliases))
                part += f" (alias {s})" if len(aliases) == 1 else f" ({s})"
            old_names = deprecated.get(ch, [])
            if old_names:
                old_list = ", ".join(repr(a) for a in sorted(old_names))
                part += f" (replaces the deprecated {old_list})"
            if ch not in two_d:
                part += " (3-D only)"
            parts.append(part)
        return ", ".join(parts)

    def __post_init__(self) -> None:
        for fn in (
            self.wavefield_names,
            self.public_wavefield_names,
            self.auxiliary_state_names,
            self.state_name_renames,
        ):
            if fn is not None and fn not in _FN_ACCEPTS_N_MECH:
                _FN_ACCEPTS_N_MECH[fn] = (
                    "n_mechanisms" in inspect.signature(fn).parameters
                )

    @staticmethod
    def _fn_accepts_n_mechanisms(fn: Callable[..., Any]) -> bool:
        cached = _FN_ACCEPTS_N_MECH.get(fn)
        if cached is not None:
            return cached
        res = "n_mechanisms" in inspect.signature(fn).parameters
        _FN_ACCEPTS_N_MECH[fn] = res
        return res

    @staticmethod
    def _names_for_mechanisms(
        names: Callable[..., Any], ndim: int, n_mechanisms: int
    ) -> Any:
        if PropagatorSpec._fn_accepts_n_mechanisms(names):
            return names(ndim, n_mechanisms=n_mechanisms)
        return names(ndim)

    def public_state_names(self, ndim: int, n_mechanisms: int = 1) -> list[str]:
        fn = (
            self.wavefield_names
            if self.public_wavefield_names is None
            else self.public_wavefield_names
        )
        return list(self._names_for_mechanisms(fn, ndim, n_mechanisms))

    def public_state_name_map(self, ndim: int, n_mechanisms: int = 1) -> dict[str, str]:
        renames = (
            {}
            if self.state_name_renames is None
            else self._names_for_mechanisms(self.state_name_renames, ndim, n_mechanisms)
        )
        return {
            n: renames.get(n, n)
            for n in self._names_for_mechanisms(
                self.wavefield_names, ndim, n_mechanisms
            )
        }

    def internal_state_name_map(
        self, ndim: int, n_mechanisms: int = 1
    ) -> dict[str, str]:
        return {
            pub: it
            for it, pub in self.public_state_name_map(ndim, n_mechanisms).items()
        }

    def split_backend_args(
        self,
        ndim: int,
        args: abc.Sequence[torch.Tensor],
        n_wavefields_override: int | None = None,
    ) -> tuple[
        list[torch.Tensor],
        list[torch.Tensor],
        list[torch.Tensor],
        list[torch.Tensor],
        list[torch.Tensor],
    ]:
        n_m = self.n_models(ndim)
        n_s = self.n_source_types(ndim)
        n_r = self.n_receiver_types(ndim)
        n_w = (
            self.n_wavefields(ndim)
            if n_wavefields_override is None
            else n_wavefields_override
        )
        expected = n_m + 2 * n_s + n_r + n_w
        if len(args) != expected:
            raise AssertionError(
                f"Expected {expected} backend tensors for {self.name} (ndim={ndim}), "
                f"got {len(args)}."
            )
        items = list(args)
        i1, i2, i3, i4 = n_m, n_m + n_s, n_m + 2 * n_s, n_m + 2 * n_s + n_r
        return items[:i1], items[i1:i2], items[i2:i3], items[i3:i4], items[i4:]


def channel_kwargs(spec: PropagatorSpec, kind: str, channel: str) -> tuple[str, ...]:
    return spec.channel_kwargs(kind, channel)


def _spec_value_error(spec: PropagatorSpec, message: str) -> DeepwaveValueError:
    return DeepwaveValueError(f"{spec.name}: {message}")


def _normalise_source_spec(
    spec: PropagatorSpec, channel: str, value: Any
) -> tuple[Any, Any, Any]:
    if isinstance(value, torch.Tensor) or not isinstance(value, tuple):
        raise DeepwaveTypeError(
            f"{spec.name}: sources[{channel!r}] must be a tuple "
            f"(amplitudes, locations) or (amplitudes, locations, mask), not "
            f"{type(value).__name__}."
        )
    if len(value) == 2:
        return (value[0], value[1], None)
    if len(value) == 3:
        return (value[0], value[1], value[2])
    raise DeepwaveTypeError(
        f"{spec.name}: sources[{channel!r}] must be a 2-tuple "
        f"(amplitudes, locations) or a 3-tuple (amplitudes, locations, mask), "
        f"but has {len(value)} elements."
    )


def _normalise_receiver_spec(
    spec: PropagatorSpec, kind: str, channel: str, value: Any
) -> tuple[Any, Any]:
    parameter = "bg_receivers" if kind == "bg_receiver" else "receivers"
    if isinstance(value, tuple):
        if len(value) == 2:
            return (value[0], value[1])
        raise DeepwaveTypeError(
            f"{spec.name}: {parameter}[{channel!r}] must be a locations "
            f"object or a 2-tuple (locations, mask), but has {len(value)} elements."
        )
    return (value, None)


def _reject_duplicate_channel(
    spec: PropagatorSpec,
    kind: str,
    parameter: str,
    channel: str,
    flat: abc.Mapping[str, Any],
    names: abc.Sequence[str],
) -> None:
    given = [n for n in names if flat.get(n) is not None]
    if not given:
        return
    spelled = "=/".join(given) + "="
    key = spec.canonical_channel(channel, kind)
    example = (
        f"{parameter}={{{key!r}: (amplitudes, locations)}}"
        if parameter == "sources"
        else f"{parameter}={{{key!r}: locations}}"
    )
    raise _spec_value_error(
        spec,
        f"channel {channel!r} was given both in {parameter}= and as the flat "
        f"keywords {spelled}. Pass the channel once: either {example} (the "
        f"documented form) or the flat {spelled} keywords.",
    )


def _reject_duplicate_mapping_key(
    spec: PropagatorSpec,
    parameter: str,
    key: str,
    channel: str,
    names: abc.Sequence[str],
    written: abc.Mapping[str, str],
) -> None:
    for n in names:
        if n in written:
            raise _spec_value_error(
                spec,
                f"channel {channel!r} was given twice inside {parameter}=, under "
                f"two of its spellings ({written[n]!r} and {key!r}). Pass it once, "
                "under either spelling.",
            )


def _resolve_mapping_channel(
    spec: PropagatorSpec, kind: str, parameter: str, key: str
) -> str:
    if not isinstance(key, str):
        raise DeepwaveTypeError(
            f"{spec.name}: {parameter} keys must be channel-name strings, "
            f"but got {type(key).__name__}."
        )
    replacement = spec.deprecated_channel_replacement(kind, key)
    if replacement is not None:
        warn_deprecated_channel_spelling(
            spec,
            f"the {parameter}= channel key {key!r}",
            f"{replacement!r}",
            stacklevel=6,
        )
    channel = spec.canonical_channel(key, kind)
    if channel not in spec.all_channels(kind):
        introspection = "receiver" if kind == "sc_receiver" else kind
        raise _spec_value_error(
            spec,
            f"{parameter}: unknown channel {key!r}. Valid "
            f"{kind.replace('_', ' ')} channels are {spec.describe_channels(kind)}. "
            f"Use deepwave.spec(deepwave.{spec.name}).{introspection}_channels(ndim) "
            "to list them.",
        )
    return channel


def _merge_one_mapping(
    spec: PropagatorSpec,
    kind: str,
    parameter: str,
    mapping: abc.Mapping[str, Any] | None,
    flat: dict[str, Any],
) -> None:
    if mapping is None:
        return
    if not isinstance(mapping, abc.Mapping):
        shape = (
            "(amplitudes, locations[, mask])"
            if kind == "source"
            else "locations, or (locations, mask)"
        )
        raise DeepwaveTypeError(
            f"{spec.name}: {parameter}= must be a mapping of channel name to "
            f"{shape}, not {type(mapping).__name__}."
        )
    written: dict[str, str] = {}
    for key, value in mapping.items():
        channel = _resolve_mapping_channel(spec, kind, parameter, key)
        names = channel_kwargs(spec, kind, channel)
        _reject_duplicate_mapping_key(spec, parameter, key, channel, names, written)
        _reject_duplicate_channel(spec, kind, parameter, key, flat, names)
        written.update(dict.fromkeys(names, key))
        if kind == "source":
            flat[names[0]], flat[names[1]], flat[names[2]] = _normalise_source_spec(
                spec, key, value
            )
        else:
            flat[names[0]], flat[names[1]] = _normalise_receiver_spec(
                spec, kind, key, value
            )


def expand_channel_mappings(
    spec: PropagatorSpec,
    flat: dict[str, Any],
    *,
    sources: abc.Mapping[str, Any] | None = None,
    receivers: abc.Mapping[str, Any] | None = None,
    bg_receivers: abc.Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Expand ``sources``/``receivers``/``bg_receivers`` mappings into ``flat``."""
    _merge_one_mapping(spec, "source", "sources", sources, flat)
    _merge_one_mapping(
        spec,
        "sc_receiver" if spec.has_bg_receivers() else "receiver",
        "receivers",
        receivers,
        flat,
    )
    _merge_one_mapping(spec, "bg_receiver", "bg_receivers", bg_receivers, flat)
    return flat


def warn_deprecated_channel_spelling(
    spec: PropagatorSpec, subject: str, replacement: str, *, stacklevel: int
) -> None:
    warn_deprecated_name(f"{spec.name}: {subject}", replacement, stacklevel=stacklevel)


SURVEY_MAPPING_PARAMETERS = ("sources", "receivers", "bg_receivers")


def resolve_survey_mappings(
    spec: PropagatorSpec, arguments: dict[str, Any]
) -> dict[str, Any]:
    """Expand survey mappings in ``arguments`` before segment delegation."""
    mappings = {
        n: arguments.get(n) for n in SURVEY_MAPPING_PARAMETERS if n in arguments
    }
    if any(v is not None for v in mappings.values()):
        expand_channel_mappings(spec, arguments, **mappings)
        for n in mappings:
            arguments[n] = None
    return arguments


PROPAGATOR_NAMES: tuple[str, ...] = (
    "scalar",
    "scalar_born",
    "acoustic",
    "acoustic_born",
    "acoustic_vti",
    "viscoacoustic",
    "elastic",
    "elastic_born",
    "elastic_vti",
    "viscoelastic",
)

_PROPAGATOR_SPECS: dict[str, PropagatorSpec] = {}


def propagator_spec(name: str) -> PropagatorSpec:
    """Return the cached :class:`PropagatorSpec` for propagator ``name``."""
    cached = _PROPAGATOR_SPECS.get(name)
    if cached is not None:
        return cached
    spec = getattr(importlib.import_module(f"deepwave.{name}"), "SPEC", None)
    if not isinstance(spec, PropagatorSpec):
        raise AssertionError(f"deepwave.{name} has no PropagatorSpec named SPEC")  # noqa: TRY004
    _PROPAGATOR_SPECS[name] = spec
    return spec


get_propagator_spec = propagator_spec


DEPRECATION_REMOVAL_VERSION = _DEPRECATION_REMOVAL_VERSION
BOUNDARY_CONDITION_NAMES: tuple[str, ...] = ("pml", "free", "rigid", "periodic")


def boundary_condition_names(codes: abc.Sequence[int]) -> tuple[str, ...]:
    return tuple(BOUNDARY_CONDITION_NAMES[c] for c in codes)


def scattered_state_name(name: str) -> str:
    """Insert ``_sc`` before the trailing time index of state field ``name``."""
    stem, sep, index = name.rpartition("_")
    if not sep or not (
        index.isdigit() or (index.startswith("m") and index[1:].isdigit())
    ):
        raise AssertionError(f"{name!r} does not end in a time index")
    return f"{stem}_sc_{index}"


def collapse_auxiliary_state_names(
    public_wavefield_names: abc.Sequence[str],
    auxiliary_state_names: abc.Collection[str],
) -> list[str]:
    """Fold ``auxiliary_state_names`` in ``public_wavefield_names`` into one entry."""
    if not auxiliary_state_names:
        return list(public_wavefield_names)
    collapsed: list[str] = []
    inserted = False
    for name in public_wavefield_names:
        if name in auxiliary_state_names:
            if not inserted:
                collapsed.append("auxiliary_state")
                inserted = True
            continue
        collapsed.append(name)
    if not inserted:
        raise AssertionError(
            f"None of the auxiliary-state names {sorted(auxiliary_state_names)} "
            f"appear in the public wavefield names {list(public_wavefield_names)}."
        )
    return collapsed
