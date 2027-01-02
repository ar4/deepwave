"""Compatibility shim for the ``deepwave.backend_utils`` spelling.

Deepwave 0.0.27 exposed this module at the package's top level. It was never
a designed interface -- it is the ``ctypes`` plumbing that finds the compiled
library and builds argument-type lists for its entry points -- but it *was*
importable, and Deepwave honours its 0.1.0 stability promise by keeping the
shim until 0.4.0. The native ABI now lives in ``deepwave._engine.native``.

**Deprecated.** Every attribute access here emits a
:class:`deepwave.DeepwaveFutureWarning` naming the private module. The shim is
removed in Deepwave 0.4.0. Importing :mod:`deepwave` does not warn -- only
touching one of these names does.
"""

from collections.abc import Callable as _Callable
from ctypes import c_float as _c_float
from typing import TYPE_CHECKING as _TYPE_CHECKING
from typing import Any as _Any

import torch as _torch

from deepwave._engine import native as _native
from deepwave._engine.spec import propagator_spec as _propagator_spec
from deepwave._exceptions import (
    DeepwaveRuntimeError as _DeepwaveRuntimeError,
)
from deepwave._exceptions import (
    warn_deprecated_name as _warn_deprecated_name,
)

_FORWARDED: tuple[str, ...] = (
    "CFunctionPointer",
    "FLOAT_TYPE",
    "SO_EXT",
    "USE_OPENMP",
    "current_accuracy",
    "current_dtype",
    "current_ndim",
    "dll",
    "get_acoustic_backward_template",
    "get_acoustic_forward_template",
    "get_backend_function",
    "get_elastic_backward_template",
    "get_elastic_forward_template",
    "get_scalar_backward_template",
    "get_scalar_born_backward_sc_template",
    "get_scalar_born_backward_template",
    "get_scalar_born_forward_template",
    "get_scalar_forward_template",
    "templates",
)

__all__ = [
    "FLOAT_TYPE",
    "SO_EXT",
    "USE_OPENMP",
    "CFunctionPointer",
    "current_accuracy",
    "current_dtype",
    "current_ndim",
    "dll",
    "get_acoustic_backward_template",
    "get_acoustic_forward_template",
    "get_backend_function",
    "get_elastic_backward_template",
    "get_elastic_forward_template",
    "get_scalar_backward_template",
    "get_scalar_born_backward_sc_template",
    "get_scalar_born_backward_template",
    "get_scalar_born_forward_template",
    "get_scalar_forward_template",
    "templates",
]

if _TYPE_CHECKING:  # pragma: no cover -- static declarations for PEP 562 shim
    CFunctionPointer: _Any
    FLOAT_TYPE: type
    SO_EXT: str
    USE_OPENMP: bool
    current_accuracy: int | None
    current_dtype: _torch.dtype | None
    current_ndim: int | None
    dll: _Any
    get_acoustic_backward_template: _Callable[[int], list[_Any]]
    get_acoustic_forward_template: _Callable[[int], list[_Any]]
    get_backend_function: _Callable[..., _Any]
    get_elastic_backward_template: _Callable[[int], list[_Any]]
    get_elastic_forward_template: _Callable[[int], list[_Any]]
    get_scalar_backward_template: _Callable[[int], list[_Any]]
    get_scalar_born_backward_sc_template: _Callable[[int], list[_Any]]
    get_scalar_born_backward_template: _Callable[[int], list[_Any]]
    get_scalar_born_forward_template: _Callable[[int], list[_Any]]
    get_scalar_forward_template: _Callable[[int], list[_Any]]
    templates: dict[str, _Callable[[int], list[_Any]]]

_current_ndim: int | None = None
_current_accuracy: int | None = None
_current_dtype: _torch.dtype | None = None


def _legacy_template_removed(name: str) -> _Callable[[int], list[_Any]]:
    def _stub(_ndim: int) -> list[_Any]:
        raise _DeepwaveRuntimeError(
            f"deepwave.backend_utils.{name} was removed when Deepwave moved "
            "to the unified DwCall ABI (deepwave._engine.native.execute)."
        )

    _stub.__name__ = name
    return _stub


def _get_backend_function(
    propagator: str,
    ndim: int,
    direction: str,
    accuracy: int,
    dtype: _torch.dtype,
    device: _torch.device,
    extra: str = "",
) -> _Any:
    global _current_ndim, _current_accuracy, _current_dtype
    del direction, extra
    spec = _propagator_spec(propagator)
    _native.validate_compiled_target(spec, ndim, accuracy, dtype, device)
    _current_ndim = ndim
    _current_accuracy = accuracy
    _current_dtype = dtype
    return _native.dll.dw_execute


_TEMPLATE_STUBS: dict[str, _Callable[[int], list[_Any]]] = {
    name: _legacy_template_removed(name)
    for name in _FORWARDED
    if name.startswith("get_") and name.endswith("_template")
}
_EMPTY_TEMPLATES: dict[str, _Callable[[int], list[_Any]]] = {}


def __getattr__(name: str) -> _Any:
    """Resolve a deprecated ``deepwave.backend_utils`` name with a warning."""
    if name not in _FORWARDED:
        raise AttributeError(
            f"module 'deepwave.backend_utils' has no attribute {name!r}. It "
            "is a compatibility shim carrying the nineteen names that "
            "Deepwave 0.0.27's deepwave.backend_utils defined itself: "
            f"{', '.join(_FORWARDED)}. None of this is a supported interface; "
            "the native engine ABI lives in deepwave._engine.native."
        )
    _warn_deprecated_name(
        f"deepwave.backend_utils.{name}",
        f"deepwave._engine.native.{name}",
        stacklevel=2,
        detail=(
            "deepwave.backend_utils was never a supported interface -- it is "
            "the compiled backend's ctypes plumbing -- so private engine "
            "internals may change in any release."
        ),
    )
    if name in ("dll", "USE_OPENMP", "SO_EXT"):
        return getattr(_native, name)
    if name == "CFunctionPointer":
        return _Any
    if name == "FLOAT_TYPE":
        return _c_float
    if name == "current_ndim":
        return _current_ndim
    if name == "current_accuracy":
        return _current_accuracy
    if name == "current_dtype":
        return _current_dtype
    if name == "get_backend_function":
        return _get_backend_function
    if name == "templates":
        return _EMPTY_TEMPLATES
    return _TEMPLATE_STUBS[name]


def __dir__() -> list[str]:
    """Return the deprecated names so tab-completion still finds them."""
    return sorted(_FORWARDED)
