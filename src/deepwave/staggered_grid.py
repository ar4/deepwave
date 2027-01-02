"""Compatibility shim for the ``deepwave.staggered_grid`` spelling.

Deepwave 0.0.27 exposed this module at the package's top level for the
staggered-grid finite-difference stencils and PML profile builder used by the
acoustic and elastic propagators' pure-PyTorch time loop. For supported public
composable operators, use :mod:`deepwave.ops`
(:func:`deepwave.ops.staggered_grad_cpml`,
:func:`deepwave.ops.staggered_div_cpml`, and
:func:`deepwave.ops.cpml_profiles`).

**Deprecated.** Every attribute access here emits a
:class:`deepwave.DeepwaveFutureWarning` naming the canonical public API. The
shim is removed in Deepwave 0.4.0. Importing :mod:`deepwave` does not warn --
only touching one of these names does.
"""

from typing import TYPE_CHECKING as _TYPE_CHECKING
from typing import Any as _Any

from deepwave._compat import make_target_shim_getattr as _make_target_shim_getattr
from deepwave._physics import pml as _pml
from deepwave._physics import stencils as _stencils

if _TYPE_CHECKING:  # pragma: no cover -- lets mypy resolve the forwards
    from collections.abc import Callable as _Callable

    import torch as _torch

    from deepwave._physics.pml import (
        set_staggered_pml_profiles as set_pml_profiles,
    )
    from deepwave._physics.stencils import stag_diff1 as diff1
    from deepwave._physics.stencils import stag_diff1h as diff1h

    diffx1: _Callable[[_torch.Tensor, int, float], _torch.Tensor]
    diffxh1: _Callable[[_torch.Tensor, int, float], _torch.Tensor]
    diffy1: _Callable[[_torch.Tensor, int, float], _torch.Tensor]
    diffyh1: _Callable[[_torch.Tensor, int, float], _torch.Tensor]
    diffz1: _Callable[[_torch.Tensor, int, float], _torch.Tensor]
    diffzh1: _Callable[[_torch.Tensor, int, float], _torch.Tensor]

__all__ = [
    "diff1",
    "diff1h",
    "diffx1",
    "diffxh1",
    "diffy1",
    "diffyh1",
    "diffz1",
    "diffzh1",
    "set_pml_profiles",
]


def _axis_diff(fn: _Any, ndim: int) -> _Any:
    return lambda a, accuracy, rd: fn(a, 0, accuracy, rd, ndim)


_TARGETS: dict[str, tuple[_Any, str]] = {
    "diff1": (_stencils.stag_diff1, "deepwave.ops.staggered_div_cpml"),
    "diff1h": (_stencils.stag_diff1h, "deepwave.ops.staggered_grad_cpml"),
    "diffx1": (_axis_diff(_stencils.stag_diff1, 1), "deepwave.ops.staggered_div_cpml"),
    "diffxh1": (
        _axis_diff(_stencils.stag_diff1h, 1),
        "deepwave.ops.staggered_grad_cpml",
    ),
    "diffy1": (_axis_diff(_stencils.stag_diff1, 2), "deepwave.ops.staggered_div_cpml"),
    "diffyh1": (
        _axis_diff(_stencils.stag_diff1h, 2),
        "deepwave.ops.staggered_grad_cpml",
    ),
    "diffz1": (_axis_diff(_stencils.stag_diff1, 3), "deepwave.ops.staggered_div_cpml"),
    "diffzh1": (
        _axis_diff(_stencils.stag_diff1h, 3),
        "deepwave.ops.staggered_grad_cpml",
    ),
    "set_pml_profiles": (
        _pml.set_staggered_pml_profiles,
        "deepwave.ops.cpml_profiles",
    ),
}

__getattr__ = _make_target_shim_getattr(
    "staggered_grid",
    _TARGETS,
    missing_hint=(
        "Use deepwave.ops.staggered_grad_cpml, deepwave.ops.staggered_div_cpml, "
        "and deepwave.ops.cpml_profiles."
    ),
    detail=(
        "deepwave.staggered_grid was never a supported interface -- use "
        "the public operators in deepwave.ops instead."
    ),
)


def __dir__() -> list[str]:
    """Return the deprecated names so tab-completion still finds them."""
    return sorted(_TARGETS)
