"""Compatibility shim for the ``deepwave.location_interpolation`` spelling.

Deepwave 0.0.27 exposed this module, and ``Hicks`` and ``DEFAULT_EPS``
through it. The canonical spellings are now :class:`deepwave.Hicks` and
:data:`deepwave.ON_NODE_TOLERANCE`.

**Deprecated.** Every attribute access here emits a
:class:`deepwave.DeepwaveFutureWarning` naming the canonical spelling. The
module is removed in Deepwave 0.4.0. Importing :mod:`deepwave` does not warn --
only touching one of these names does.
"""

from typing import TYPE_CHECKING as _TYPE_CHECKING

from deepwave._compat import make_shim_getattr as _make_shim_getattr

__all__ = ["DEFAULT_EPS", "Hicks"]

_ALIASES = {
    "Hicks": ("deepwave", "Hicks", "deepwave.Hicks"),
    "DEFAULT_EPS": ("deepwave", "ON_NODE_TOLERANCE", "deepwave.ON_NODE_TOLERANCE"),
}

if _TYPE_CHECKING:  # pragma: no cover -- lets mypy resolve the aliases
    from deepwave._location_interpolation import Hicks as Hicks

    DEFAULT_EPS: float

__getattr__ = _make_shim_getattr("location_interpolation", _ALIASES)


def __dir__() -> list[str]:
    """Return the deprecated aliases so tab-completion still finds them."""
    return sorted(_ALIASES)
