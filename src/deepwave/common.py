"""Compatibility shim for the ``deepwave.common.*`` spelling.

Everything here has a canonical home elsewhere -- at the top level
(``deepwave.IGNORE_LOCATION``) or in :mod:`deepwave.discretisation`
(``deepwave.discretisation.upsample``). This module exists only so that code
written against Deepwave 0.0.27, which reached these helpers through
``deepwave.common``, keeps working.

**Deprecated.** Every attribute access here emits a
:class:`deepwave.DeepwaveFutureWarning` naming the canonical spelling. The
module is removed in Deepwave 0.4.0. Importing :mod:`deepwave` does not warn --
only touching one of these names does.
"""

from typing import TYPE_CHECKING as _TYPE_CHECKING

from deepwave._compat import make_shim_getattr as _make_shim_getattr

__all__ = [
    "IGNORE_LOCATION",
    "Callback",
    "CallbackState",
    "cfl_condition",
    "cfl_condition_n",
    "cosine_taper_end",
    "downsample",
    "lambmubuoyancy_to_vpvsrho",
    "upsample",
    "vpvsrho_to_lambmubuoyancy",
]

_ALIASES = {
    "IGNORE_LOCATION": ("deepwave", "IGNORE_LOCATION", "deepwave.IGNORE_LOCATION"),
    "Callback": ("deepwave", "Callback", "deepwave.Callback"),
    "CallbackState": ("deepwave", "CallbackState", "deepwave.CallbackState"),
    "cfl_condition": (
        "deepwave.discretisation",
        "cfl_condition",
        "deepwave.discretisation.cfl_condition",
    ),
    "cfl_condition_n": (
        "deepwave.discretisation",
        "cfl_condition_n",
        "deepwave.discretisation.cfl_condition_n",
    ),
    "cosine_taper_end": (
        "deepwave.discretisation",
        "cosine_taper_end",
        "deepwave.discretisation.cosine_taper_end",
    ),
    "downsample": (
        "deepwave.discretisation",
        "downsample",
        "deepwave.discretisation.downsample",
    ),
    "lambmubuoyancy_to_vpvsrho": (
        "deepwave",
        "lambmubuoyancy_to_vpvsrho",
        "deepwave.lambmubuoyancy_to_vpvsrho",
    ),
    "upsample": (
        "deepwave.discretisation",
        "upsample",
        "deepwave.discretisation.upsample",
    ),
    "vpvsrho_to_lambmubuoyancy": (
        "deepwave",
        "vpvsrho_to_lambmubuoyancy",
        "deepwave.vpvsrho_to_lambmubuoyancy",
    ),
}

_ELSEWHERE = {
    "StorageMode": (
        "deepwave.StorageMode, which is now a Literal of strings "
        "('device', 'cpu', 'disk', 'none') rather than an IntEnum"
    ),
    "check_finite": "deepwave.check_finite",
    "critical_courant_number": "deepwave.discretisation.critical_courant_number",
    "estimate_memory": "deepwave.estimate_memory",
    "to_cells": "deepwave.to_cells",
}

if _TYPE_CHECKING:  # pragma: no cover -- lets mypy resolve the aliases
    from deepwave._engine.survey_prep import (
        lambmubuoyancy_to_vpvsrho as lambmubuoyancy_to_vpvsrho,
    )
    from deepwave._engine.survey_prep import (
        vpvsrho_to_lambmubuoyancy as vpvsrho_to_lambmubuoyancy,
    )
    from deepwave._engine.validation import (
        IGNORE_LOCATION as IGNORE_LOCATION,
    )
    from deepwave.discretisation import (
        cfl_condition as cfl_condition,
    )
    from deepwave.discretisation import (
        cfl_condition_n as cfl_condition_n,
    )
    from deepwave.discretisation import (
        cosine_taper_end as cosine_taper_end,
    )
    from deepwave.discretisation import (
        downsample as downsample,
    )
    from deepwave.discretisation import (
        upsample as upsample,
    )
    from deepwave.types import (
        Callback as Callback,
    )
    from deepwave.types import (
        CallbackState as CallbackState,
    )

__getattr__ = _make_shim_getattr("common", _ALIASES, elsewhere=_ELSEWHERE)


def __dir__() -> list[str]:
    """Return the deprecated aliases so tab-completion still finds them."""
    return sorted(_ALIASES)
