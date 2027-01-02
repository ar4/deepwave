"""Quarantined v0.1.0 compatibility layer (scheduled for removal in 0.4.0).

Every alias and legacy module shim promised by Deepwave 0.1.0's stability
policy lives here so the core physics engine stays completely free of legacy
plumbing. Each shim or alias emits :class:`deepwave.DeepwaveFutureWarning`
naming its canonical replacement and removal release (``0.4.0``).
"""

import importlib
from collections.abc import Callable, Mapping
from typing import Any

from deepwave._exceptions import (
    DeepwaveValueError,
    warn_deprecated_name,
)

_PYTHON_BACKEND_PROPAGATORS = frozenset(
    {"scalar", "scalar_born", "acoustic", "elastic"}
)
_P_SOURCE_REPLACEMENT: Mapping[str, str] = {
    "acoustic": "volume_rate",
    "elastic": "pressure_rate",
}


def make_target_shim_getattr(
    module_name: str,
    targets: Mapping[str, tuple[Any, str]],
    *,
    missing_hint: str,
    detail: str,
) -> Callable[[str], Any]:
    """Build a PEP 562 ``__getattr__`` backed by direct target callables."""

    def _getattr(name: str) -> Any:
        entry = targets.get(name)
        if entry is None:
            raise AttributeError(
                f"module 'deepwave.{module_name}' has no attribute {name!r}. "
                f"{missing_hint}"
            )
        target, canonical = entry
        warn_deprecated_name(
            f"deepwave.{module_name}.{name}",
            canonical,
            stacklevel=2,
            detail=detail,
        )
        return target

    return _getattr


def make_shim_getattr(
    module_name: str,
    aliases: Mapping[str, tuple[str, str, str]],
    *,
    elsewhere: Mapping[str, str] | None = None,
    detail: str = "",
) -> Callable[[str], Any]:
    """Build a PEP 562 ``__getattr__`` for a deprecated v0.0.27 module shim."""
    elsewhere_map = elsewhere if elsewhere is not None else {}

    def _getattr(name: str) -> Any:
        entry = aliases.get(name)
        if entry is not None:
            mod_path, attr_name, suggested = entry
            warn_deprecated_name(
                f"deepwave.{module_name}.{name}",
                suggested,
                stacklevel=2,
                detail=detail,
            )
            return getattr(importlib.import_module(mod_path), attr_name)
        hint = elsewhere_map.get(name)
        if hint is not None:
            raise AttributeError(
                f"module 'deepwave.{module_name}' has no attribute {name!r}; "
                f"use {hint}."
            )
        raise AttributeError(
            f"module 'deepwave.{module_name}' has no attribute {name!r}."
        )

    return _getattr


def _coerce_python_backend(value: Any) -> str:
    """Map v0.0.27 ``python_backend`` values to canonical ``backend`` strings."""
    if value is False or value is None:
        return "auto"
    if value is True:
        from deepwave._engine import native
        from deepwave._engine.runtime import _CompatBackendStr

        return _CompatBackendStr("torch_compile") if native.USE_OPENMP else "eager"
    if value in ("eager", "jit", "torch_jit"):
        return "eager"
    if value in ("compile", "torch_compile"):
        from deepwave._engine.runtime import _CompatBackendStr

        return _CompatBackendStr("torch_compile")
    raise DeepwaveValueError(
        "python_backend must be None, a bool, 'eager', 'jit', or 'compile', "
        f"got {value!r}."
    )


def normalize_propagator_kwargs(spec_name: str, kwargs: dict[str, Any]) -> None:
    """Translate v0.1.0-deprecated propagator kwargs in place with warnings."""
    if spec_name in _PYTHON_BACKEND_PROPAGATORS and "python_backend" in kwargs:
        pb = kwargs.pop("python_backend")
        if pb is not None:
            warn_deprecated_name("python_backend", "backend", stacklevel=3)
            if "backend" in kwargs and kwargs["backend"] is not None:
                raise DeepwaveValueError(
                    "Pass only backend, not both backend and the deprecated "
                    "python_backend."
                )
            kwargs["backend"] = _coerce_python_backend(pb)

    if spec_name == "scalar_born":
        if "scatter" in kwargs:
            sc = kwargs.pop("scatter")
            if sc is not None:
                if kwargs.get("dv") is not None:
                    raise DeepwaveValueError("Specify either dv or scatter, not both.")
                warn_deprecated_name("scatter", "dv", stacklevel=3)
                kwargs["dv"] = sc
        if "receiver_locations" in kwargs:
            rl = kwargs.pop("receiver_locations")
            if rl is not None:
                if kwargs.get("sc_receiver_locations") is not None:
                    raise DeepwaveValueError(
                        "Specify either sc_receiver_locations or "
                        "receiver_locations, not both."
                    )
                warn_deprecated_name(
                    "receiver_locations", "sc_receiver_locations", stacklevel=3
                )
                kwargs["sc_receiver_locations"] = rl

    replacement = _P_SOURCE_REPLACEMENT.get(spec_name)
    if replacement is not None:
        for stem in ("source_amplitudes", "source_locations"):
            old_k = f"{stem}_p"
            new_k = f"{stem}_{replacement}"
            if old_k in kwargs:
                val = kwargs.pop(old_k)
                if val is not None:
                    if kwargs.get(new_k) is not None:
                        raise DeepwaveValueError(
                            f"Specify either {new_k} or {old_k}, not both."
                        )
                    warn_deprecated_name(old_k, new_k, stacklevel=3)
                    kwargs[new_k] = val
        sources = kwargs.get("sources")
        if isinstance(sources, Mapping) and "p" in sources:
            if replacement in sources:
                raise DeepwaveValueError(
                    f"{spec_name}: channel {replacement!r} was given twice inside "
                    f"sources= (as 'p' and {replacement!r})."
                )
            warn_deprecated_name(
                "sources['p']", f"sources[{replacement!r}]", stacklevel=3
            )
            remapped = dict(sources)
            remapped[replacement] = remapped.pop("p")
            kwargs["sources"] = remapped


def normalize_module_init_kwargs(spec_name: str, kwargs: dict[str, Any]) -> None:
    """Translate v0.1.0-deprecated ``Module.__init__`` kwargs in place."""
    if spec_name != "scalar_born":
        return
    has_scatter = "scatter" in kwargs and kwargs["scatter"] is not None
    if "scatter" in kwargs:
        sc = kwargs.pop("scatter")
        if sc is not None:
            if kwargs.get("dv") is not None:
                raise DeepwaveValueError("Specify either dv or scatter, not both.")
            warn_deprecated_name("scatter", "dv", stacklevel=3)
            kwargs["dv"] = sc
    if "scatter_requires_grad" in kwargs:
        srg = kwargs.pop("scatter_requires_grad")
        if srg is not None:
            if not has_scatter:
                raise DeepwaveValueError(
                    "scatter_requires_grad was given without scatter; "
                    "use dv and dv_requires_grad instead."
                )
            if kwargs.get("dv_requires_grad") is not None:
                raise DeepwaveValueError(
                    "Specify either dv_requires_grad or scatter_requires_grad, "
                    "not both."
                )
            warn_deprecated_name(
                "scatter_requires_grad", "dv_requires_grad", stacklevel=3
            )
            kwargs["dv_requires_grad"] = srg


def _scalar_born_get_scatter(self: Any) -> Any:
    warn_deprecated_name("ScalarBorn.scatter", "ScalarBorn.dv", stacklevel=2)
    return self.dv


def _scalar_born_load_hook(
    state_dict: dict[str, Any],
    prefix: str,
    *args: Any,
) -> None:
    del args
    old_key = f"{prefix}scatter"
    new_key = f"{prefix}dv"
    if old_key in state_dict and new_key not in state_dict:
        warn_deprecated_name(
            "The state_dict key 'scatter'",
            "'dv'",
            stacklevel=2,
            detail=(
                "It has been loaded as 'dv'; re-save the checkpoint to silence this."
            ),
        )
        state_dict[new_key] = state_dict.pop(old_key)


def install_scalar_born_compat(cls: type[Any]) -> None:
    """Attach v0.1.0-deprecated ``.scatter`` property and state_dict hook."""
    cls.scatter = property(_scalar_born_get_scatter)
    orig_load = cls._load_from_state_dict

    def _load_from_state_dict_compat(
        self: Any,
        state_dict: dict[str, Any],
        prefix: str,
        local_metadata: dict[str, Any],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        _scalar_born_load_hook(state_dict, prefix)
        orig_load(
            self,
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    cls._load_from_state_dict = _load_from_state_dict_compat
