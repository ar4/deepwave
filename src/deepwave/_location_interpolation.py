"""Interpolation of sources and receivers at arbitrary locations onto a grid."""

import math
from collections.abc import Sequence
from typing import Optional, Union, cast

import torch

from deepwave import _engine
from deepwave._engine import validation as _validation
from deepwave._exceptions import (
    DEPRECATION_REMOVAL_VERSION as _DEPRECATION_REMOVAL_VERSION,
)
from deepwave._exceptions import (
    DeepwaveNotImplementedError,
    DeepwaveRuntimeError,
    DeepwaveTypeError,
    DeepwaveValueError,
    DeepwaveWarning,
    MigrationWarning,
    warn_at_user_call,
)
from deepwave.types import ON_NODE_TOLERANCE

__all__ = ["Hicks"]

_DEFAULT_EPS = ON_NODE_TOLERANCE
_MAX_COORD_MAG = float(1 << 52)
_LOCATION_INTERPOLATION_MODES = ("auto", "hicks", "none")
_V0027_TRUNCATION_LIMIT = 0.1
_TRUNCATED_COORDINATE_CAUSE = "migration:truncated-float-coordinate"
_STENCIL_CAUSE = "migration:hicks-stencil-indices"
_KAISER_BETAS = (0.0, 1.84, 3.04, 4.14, 5.26, 6.40, 7.51, 8.56, 9.56, 10.64)
_LOCATION_UNITS_HINT = (
    "Locations are grid-cell indices, not physical distances -- if you have "
    "coordinates in metres (or another physical unit), divide by "
    "grid_spacing first. Negative indices are not supported, except the "
    "sentinel deepwave.IGNORE_LOCATION (currently "
    f"{_engine.IGNORE_LOCATION}), which marks an unused source/receiver slot."
)


def _offset_tensor(
    offset: list[float] | None, locations: torch.Tensor
) -> torch.Tensor | None:
    """Build a broadcastable offset tensor in ``locations``' dtype and device."""
    if offset is None or all(o == 0 for o in offset):
        return None
    return torch.tensor(offset, dtype=locations.dtype, device=locations.device)


def _has_off_node_coord(
    locations: torch.Tensor,
    offset: list[float] | None,
    eps: float,
    *,
    warn_truncated: bool = False,
) -> bool:
    """Whether any non-ignored coordinate lies more than ``eps`` off its node.

    The test is made in the component's own index space: a coordinate is "on a
    node" when ``location - offset`` is within ``eps`` of an integer (see
    :func:`_should_interpolate`). Ignored coordinates (the ``IGNORE_LOCATION``
    sentinel) are excluded so they never count as off-node.

    With ``warn_truncated``, the same reduction also answers whether any
    coordinate is one Deepwave 0.0.27 accepted and truncated (see
    :func:`_warn_truncated_coordinate_migration`), and the warning is emitted
    from here. The two questions are answered by one fused reduction and a
    single transfer to the host, so asking the second costs no additional
    device synchronisation: on CUDA this function performs exactly one either
    way.
    """
    with _engine._base_level_dispatch():  # noqa: SLF001
        raw_loc = _engine.unwrap_functorch(locations)
        offset_t = _offset_tensor(offset, raw_loc)
        shifted = raw_loc - offset_t if offset_t is not None else raw_loc
        frac = (shifted - shifted.round()).abs()
        valid = raw_loc != float(_engine.IGNORE_LOCATION)
        off_node = (frac > eps) & valid
        if not warn_truncated:
            return bool(off_node.any())
        truncated = raw_loc - raw_loc.floor()
        in_band = (truncated > eps) & (truncated <= _V0027_TRUNCATION_LIMIT)
        answers = torch.stack((off_node.any(), (off_node & in_band).any()))
        any_off_node, any_truncated = answers.tolist()
    if any_truncated:
        _warn_truncated_coordinate_migration(eps)
    return bool(any_off_node)


def _warn_truncated_coordinate_migration(eps: float) -> None:
    """Warn once when a float coordinate is interpolated where 0.0.27 truncated it."""
    _engine._warn_once_per_cause(  # noqa: SLF001
        _TRUNCATED_COORDINATE_CAUSE,
        "a float source or receiver coordinate lies more than "
        f"{eps} cells off its grid node but no more than "
        f"{_V0027_TRUNCATION_LIMIT} cells past the node below it. Deepwave "
        "0.0.27 and earlier accepted such a coordinate and truncated it to "
        "that node; it is now interpolated onto the grid (deepwave.Hicks), so "
        "it is modelled where you put it and this call's output differs from "
        "what that release produced. Pass locations.floor().long() to "
        "reproduce the old placement exactly, or "
        "location_interpolation='none' to have an off-node coordinate "
        "rejected instead (either silences this message, a migration warning "
        "that is removed in Deepwave "
        f"{_DEPRECATION_REMOVAL_VERSION}). Silence it with: "
        'warnings.filterwarnings("ignore", '
        "category=deepwave.MigrationWarning).",
        MigrationWarning,
        stacklevel=4,
    )


def _warn_hicks_dtype_migration(default_dtype: torch.dtype) -> None:
    """Warn once when omitted ``Hicks(dtype=)`` follows a non-float32 default dtype."""
    if default_dtype is torch.float32:
        return
    _engine._warn_once_per_cause(  # noqa: SLF001
        f"migration:hicks-default-dtype:{default_dtype}",
        f"Hicks was built with no dtype= and the default dtype is "
        f"{default_dtype}, so its interpolation weights are built in "
        f"{default_dtype}. Deepwave 0.0.27 and earlier always built them in "
        "torch.float32 and promoted them afterwards, so this call's weights, "
        "and any receiver amplitude or gradient computed through them, are "
        "rounded differently from what that release produced: the same window "
        "of cells, with the weights on them computed in a different dtype. A "
        "window whose cells differ from that release's is a separate change, "
        "with a migration warning of its own. Pass "
        "dtype=torch.float32 to reproduce the old weights exactly, or "
        f"dtype={default_dtype} to say that the new ones are what you want "
        "(either silences this message, a migration warning that is removed "
        f"in Deepwave {_DEPRECATION_REMOVAL_VERSION}). Silence it with: "
        'warnings.filterwarnings("ignore", '
        "category=deepwave.MigrationWarning).",
        MigrationWarning,
        stacklevel=3,
    )


def _should_interpolate(
    locations: torch.Tensor | None,
    mode: str = "auto",
    eps: float = _DEFAULT_EPS,
    offset: list[float] | None = None,
) -> bool:
    """Decide whether source/receiver locations need Hicks interpolation.

    This implements the auto-detection policy used by the propagators when float
    coordinates are provided:

    - ``"none"``: never interpolate. The caller must provide coordinates that
      lie exactly on grid nodes (integer cells, or a float Tensor whose
      coordinates are all on-node); :func:`_resolve_interpolator` raises a
      ``ValueError`` for an off-node float coordinate rather than silently
      rounding it (see :func:`_resolve_interpolator`).
    - ``"hicks"``: always interpolate.
    - ``"auto"`` (default): interpolate only if ``locations`` is a floating-point
      tensor with at least one (non-ignored) coordinate that does not lie on a
      node of the field component being placed. On-node coordinates can be
      snapped to the exact integer path, giving behaviour identical to integer
      inputs. A floating-point tensor with ``requires_grad=True`` always
      interpolates (even fully on-node): only the interpolated, differentiable
      path can carry gradients back to the positions.

    The node test is made in the component's own index space: a coordinate is
    "on a node" when ``location - offset`` is within ``eps`` of an integer. For
    the regular grid (``offset`` is zero/None) this is just proximity to an
    integer; for a staggered velocity component (e.g. ``offset`` 0.5) the nodes
    sit at half-integer physical positions, so a coordinate that happens to be a
    whole number is correctly treated as off-node and interpolated.

    Args:
        locations: The source or receiver locations, or ``None``.
        mode: One of ``"auto"``, ``"hicks"``, or ``"none"``.
        eps: Tolerance (in cells) for treating a coordinate as on a node.
        offset: Optional per-dimension half-cell component offset (see
            :class:`Hicks`). The on-node test is performed relative to this.

    Returns:
        ``True`` if Hicks interpolation should be applied.

    """
    if mode not in _LOCATION_INTERPOLATION_MODES:
        raise DeepwaveValueError(
            "location_interpolation must be one of "
            f"{_LOCATION_INTERPOLATION_MODES}, got {mode!r}."
        )
    if locations is None:
        return False
    if mode == "none":
        if locations.is_floating_point() and locations.requires_grad:
            raise DeepwaveValueError(
                "location_interpolation='none' cannot differentiate with "
                "respect to floating-point locations (requires_grad=True); "
                "use location_interpolation='auto' or 'hicks'."
            )
        return False
    if mode == "hicks":
        return True
    if not locations.is_floating_point() or locations.numel() == 0:
        return False
    if locations.requires_grad:
        return True
    return _has_off_node_coord(locations, offset, eps, warn_truncated=True)


def _i0_sqrt_smooth(beta: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """Evaluate ``I_0(beta * sqrt(u))`` smoothly across ``u = 0`` for all AD orders."""
    near_zero = u.abs() < 1e-3
    # Power series I_0(beta*sqrt(u)) = sum_{k=0}^{7} (beta^2 * u / 4)^k / (k!)^2
    # is exact to < 4e-21 for |u| < 1e-3, beta <= 12.6 and C-infinity at u = 0.
    w = (beta * beta * 0.25) * torch.where(near_zero, u, torch.zeros_like(u))
    series = torch.ones_like(w)
    term = torch.ones_like(w)
    for k in range(1, 8):
        term = term * (w / float(k * k))
        series = series + term
    u_pos = torch.where(near_zero, torch.ones_like(u), u.clamp(min=0.0))
    return torch.where(near_zero, series, torch.i0(beta * u_pos.sqrt()))


def _hicks_window_weights(
    x: torch.Tensor,
    beta: torch.Tensor,
    halfwidth: int,
    monopole: bool,
    eps: float,
    grad_safe: bool = False,
) -> torch.Tensor:
    """Kaiser-windowed-sinc (monopole) or its derivative (dipole) weights.

    This is the analytic core shared by the cached default path and the
    differentiable path. The weights are a smooth function of the sub-cell
    offset encoded in ``x`` (the integer window-node positions minus the
    fractional part of the location), so ``d(weights)/d(location)`` is a
    well-defined torch expression; only the choice of integer support cells
    (which set the constant offset of ``x``) is non-differentiable.

    With ``grad_safe=False`` the expression is written identically to the
    historical inline form so the default (non-differentiable) path stays
    bit-for-bit unchanged.

    ``grad_safe=True`` (the differentiable path) evaluates the Kaiser window
    near ``u = 1 - (x/halfwidth)**2 = 0`` with its exact even power series
    in ``u`` rather than differentiating ``sqrt(u)`` at ``u = 0``, making
    first-, second-, and higher-order derivatives finite at on-node locations.

    Args:
        x: The window-node offsets (``grid node - location``) as a tensor.
        beta: Kaiser window parameter.
        halfwidth: Halfwidth of the interpolation window.
        monopole: If True, monopole weights; otherwise dipole (derivative)
            weights along this dimension.
        eps: Small value to prevent division by zero in the dipole expression.
        grad_safe: If True, use the C-infinity series around ``u = 0`` so
            1st- and 2nd-order backward passes are finite at on-node locations.
            Only used by the differentiable path; the default path keeps the
            historical expression bit-for-bit.

    Returns:
        A 1-D tensor of weights, the same length as ``x``.

    """
    u = 1 - (x / halfwidth) ** 2
    if monopole and not grad_safe:
        # Keep the historical (sinc * i0) / i0(beta) association bit-identical
        # for the default non-differentiable path.
        return torch.sinc(x) * torch.i0(beta * u.sqrt()) / torch.i0(beta)
    window = (
        _i0_sqrt_smooth(beta, u) / torch.i0(beta)
        if grad_safe
        else torch.i0(beta * u.sqrt()) / torch.i0(beta)
    )
    if monopole:
        # PyTorch's torch.sinc 2nd-order backward produces NaN at x == 0; use
        # the exact even Taylor series on |x| < 1e-3 (error < 3e-33 in f64).
        small = x.abs() < 1e-3
        x_safe = torch.where(small, torch.ones_like(x), x)
        px2 = (math.pi * torch.where(small, x, torch.zeros_like(x))) ** 2
        sinc_taylor = 1.0 - px2 * (
            1.0 / 6.0 - px2 * (1.0 / 120.0 - px2 * (1.0 / 5040.0 - px2 / 362880.0))
        )
        return torch.where(small, sinc_taylor, torch.sinc(x_safe)) * window
    del eps
    small = x.abs() < 1e-3
    x_safe = torch.where(small, torch.ones_like(x), x)
    x2 = x * x
    pi2 = math.pi * math.pi
    taylor = x * (-(pi2 / 3.0) + x2 * ((pi2 * pi2 / 30.0) - x2 * (pi2**3 / 840.0)))
    exact = (torch.cos(math.pi * x_safe) - torch.sinc(x_safe)) / x_safe
    return torch.where(small, taylor, exact) * window


def _get_hicks_for_one_location_dim_differentiable(
    location: torch.Tensor,
    halfwidth: int,
    beta: torch.Tensor,
    monopole: bool,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable Hicks weights for one dimension (no reflecting surfaces).

    ``location`` is a 0-D floating-point tensor (it may require grad). The
    integer support cells are selected by ``floor(location)`` and are returned
    as a detached ``long`` tensor: they are piecewise constant in position, so
    they carry no gradient. The weights are a differentiable torch expression of
    ``location`` via the offset ``x``, so ``d(weights)/d(location)`` flows to the
    position.

    No on-node shortcut is taken (unlike the default path): the full window is
    always emitted so the gradient is defined everywhere. At an exactly on-node
    location the window reduces numerically to a unit spike (``sinc`` of a
    non-zero integer is the round-off of ``sin(n*pi)``, ~1e-16), so the
    spread/gather values match the exact path to round-off; the extra cells
    carry only negligible weight.

    As ``location`` crosses an integer the leftmost support cell leaves and a new
    rightmost cell enters. The support is piecewise differentiable: a monopole
    value is continuous at the crossing but its position derivative can jump.
    A dipole value can jump because its endpoint weight need not vanish. Avoid
    crossing an integer position when a continuous position derivative is
    required.

    Args:
        location: A 0-D floating-point tensor giving the location (in this
            dimension's own index space, i.e. with any component offset already
            removed).
        halfwidth: Halfwidth of the interpolation window.
        beta: Kaiser window parameter.
        monopole: If True, monopole weights; otherwise dipole weights along this
            dimension.
        eps: Small value to prevent division by zero in the dipole expression.

    Returns:
        Tuple[torch.Tensor, torch.Tensor]: Detached ``long`` grid indices and
            the corresponding differentiable weights.

    """
    with _engine._base_level_dispatch():  # noqa: SLF001
        raw_loc = _engine.unwrap_functorch(location).detach()
        if raw_loc.numel() != 1:
            raise DeepwaveNotImplementedError(
                "Hicks(differentiable=True) does not support torch.func.vmap "
                "over batched locations."
            )
        floor_loc = math.floor(float(raw_loc))
        steps = torch.arange(-halfwidth + 1, halfwidth + 1, device=beta.device)
        locations = (steps + floor_loc).long()
    x = steps.to(beta.dtype) - (location - floor_loc)
    weights = _hicks_window_weights(x, beta, halfwidth, monopole, eps, grad_safe=True)
    return locations, weights


def _v0027_stencil_indices(
    location: float,
    halfwidth: int,
    dtype: torch.dtype,
    monopole: bool,
    eps: float,
) -> list[int]:
    """Return the integer cell indices Deepwave 0.0.27 used for one dimension."""
    if monopole and abs(location - round(location)) < eps:
        return [round(location)]
    with _engine._base_level_dispatch():  # noqa: SLF001
        steps = torch.arange(-halfwidth + 1, halfwidth + 1, dtype=dtype)
        x = steps - location + int(location)
        return cast("list[int]", (location + x).long().tolist())


def _warn_if_stencil_changed(
    location: float,
    floor_location: int,
    halfwidth: int,
    dtype: torch.dtype,
    monopole: bool,
    eps: float,
) -> None:
    """Warn once when exact integer Hicks stencil cells differ from 0.0.27's."""
    old = _v0027_stencil_indices(location, halfwidth, dtype, monopole, eps)
    new = [floor_location + step for step in range(-halfwidth + 1, halfwidth + 1)]
    if old == new:
        return
    _engine._warn_once_per_cause(  # noqa: SLF001
        _STENCIL_CAUSE,
        f"the Hicks interpolation window for a coordinate at {location} cells "
        f"covers cells {new}, where Deepwave 0.0.27 and earlier would have "
        f"used {old}. That release built the cell indices by truncating a "
        "floating-point sum, which put one cell of the window a whole cell "
        "away from where it belonged; they are now built in exact integer "
        "arithmetic. The interpolation weights are unchanged, so this is a bug "
        "fix with no way to ask for the old cells back, but it does mean that "
        "output computed for an off-node coordinate differs from what that "
        "release produced. This is a migration warning, and is removed in "
        f"Deepwave {_DEPRECATION_REMOVAL_VERSION}. Silence it with: "
        'warnings.filterwarnings("ignore", '
        "category=deepwave.MigrationWarning).",
        MigrationWarning,
        stacklevel=5,
    )


def _get_hicks_for_one_location_dim(
    hicks_weight_cache: dict[tuple[float, int, int], torch.Tensor],
    location: float,
    halfwidth: int,
    beta: torch.Tensor,
    free_surface: list[bool],
    free_surface_loc: list[float],
    size: int,
    monopole: bool = True,
    eps: float = _DEFAULT_EPS,
    rigid_surface: list[bool] | None = None,
    compare_v0027: bool = False,
    v0027_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Calculate Hicks interpolation locations and weights for one dimension.

    Near a reflecting surface the interpolation window extends past the edge of
    the model into the (non-existent) exterior. The method of images is used to
    fold that part of the window back into the model:

    - A **free surface** (the field is zero on the surface; an odd/antisymmetric
      mirror) folds the exterior weights back with a **sign flip** (subtraction).
      A surface lying exactly on a grid node forces that node's value to zero, so
      the node is dropped from the output (which also avoids emitting an
      out-of-model index when the surface sits at or beyond the model edge).
    - A **rigid surface** (the field has zero normal gradient on the surface; an
      even/symmetric mirror) folds the exterior weights back with the **same
      sign** (addition). A surface lying exactly on a node doubles that node's
      weight (the real point and its image coincide there), so the node is kept.

    See :class:`Hicks` for the per-propagator surface conventions (which
    reflection type and surface location match each Deepwave boundary).

    Args:
        hicks_weight_cache: Cache for Hicks weights to avoid recomputing.
        location: The floating-point location to interpolate.
        halfwidth: Halfwidth of the interpolation window.
        beta: Kaiser window parameter.
        free_surface: List of two booleans indicating free surface presence at
            the beginning and end of this dimension.
        free_surface_loc: List of two floats indicating the surface locations
            (used for both free and rigid surfaces on this dimension).
        size: Size of the grid in this dimension.
        monopole: If True, calculate for a monopole; otherwise, for a dipole.
        eps: Small value to prevent division by zero.
        rigid_surface: Optional list of two booleans indicating rigid surface
            presence at the beginning and end of this dimension. A face must not
            be both free and rigid.
        compare_v0027: Whether this dimension is one Deepwave 0.0.27 could
            have interpolated, so that a window whose cells differ from the
            ones its arithmetic gave is worth saying out loud (see
            :func:`_warn_if_stencil_changed`). False for a staggered component
            offset and for a rigid surface, neither of which that release had.
        v0027_dtype: The dtype Deepwave 0.0.27 would have built the weights in
            for this call, used only by that comparison. ``None`` means
            ``beta.dtype``, this release's own weight dtype. The two differ
            when ``Hicks(dtype=None)`` follows a default dtype other than
            float32: 0.0.27's ``dtype`` argument defaulted to ``torch.float``
            and never consulted the default dtype, so comparing in the current
            default would miss a genuine window change (see
            :class:`Hicks`).

    Returns:
        Tuple[torch.Tensor, torch.Tensor]: Locations and corresponding weights.

    """
    if rigid_surface is None:
        rigid_surface = [False, False]
    if isinstance(halfwidth, bool) or not isinstance(halfwidth, int):
        raise DeepwaveTypeError("halfwidth must be an int.")
    if halfwidth < 1 or halfwidth > 10:
        raise DeepwaveRuntimeError("halfwidth must be in [1, 10].")
    if beta < 0:
        raise DeepwaveRuntimeError("beta must be non-negative.")
    if (
        not isinstance(free_surface_loc, list)
        or len(free_surface_loc) != 2
        or not all(isinstance(f, (int, float)) for f in free_surface_loc)
    ):
        raise DeepwaveRuntimeError("extent must be a list of two floats.")
    if any(f and r for f, r in zip(free_surface, rigid_surface, strict=True)):
        raise DeepwaveRuntimeError("a face cannot be both a free and a rigid surface.")
    surface = [free_surface[s] or rigid_surface[s] for s in range(2)]
    if any(surface) and size <= 0:
        raise DeepwaveRuntimeError("n_grid_points must be positive.")

    snapped = round(location)
    on_surface = (surface[0] and snapped <= free_surface_loc[0]) or (
        surface[1] and snapped >= free_surface_loc[1]
    )
    if monopole and abs(location - snapped) < eps and not on_surface:
        locations = torch.tensor([location]).round().long().to(beta.device)
        return locations, torch.ones(1, dtype=beta.dtype, device=beta.device)

    floor_loc = math.floor(location)
    if compare_v0027 and not _engine._already_warned_once(_STENCIL_CAUSE):  # noqa: SLF001
        _warn_if_stencil_changed(
            location,
            floor_loc,
            halfwidth,
            beta.dtype if v0027_dtype is None else v0027_dtype,
            monopole,
            eps,
        )
    frac = float(location - floor_loc)
    key = (round(frac, 12), halfwidth, int(monopole))
    steps = torch.arange(-halfwidth + 1, halfwidth + 1, device=beta.device)
    locations = (steps + floor_loc).long()
    if key in hicks_weight_cache:
        weights = hicks_weight_cache[key].clone()
    else:
        x = steps.to(beta.dtype) - frac
        weights = _hicks_window_weights(x, beta, halfwidth, monopole, eps)
        hicks_weight_cache[key] = weights.clone()

    if surface[0]:
        if len(locations) > 0 and locations[0].item() <= free_surface_loc[0]:
            sign = -1.0 if free_surface[0] else 1.0
            idx0 = math.ceil(free_surface_loc[0] - locations[0].item())
            idx1 = idx0 + int(
                math.isclose(round(free_surface_loc[0]), free_surface_loc[0])
            )
            if idx0 < len(weights):
                flipped = weights[: min(idx1, len(weights))].flip(0)
                n = min(len(flipped), len(weights) - idx0)
                if n > 0:
                    weights[idx0 : idx0 + n] += sign * flipped[:n]
            start = min(idx1 if free_surface[0] else idx0, len(weights))
            locations, weights = locations[start:], weights[start:]
        in_model = locations >= 0
        locations, weights = locations[in_model], weights[in_model]

    if surface[1]:
        if len(locations) > 0 and locations[-1].item() >= free_surface_loc[1]:
            sign = -1.0 if free_surface[1] else 1.0
            idx0 = (
                len(weights) - 1 - math.ceil(locations[-1].item() - free_surface_loc[1])
            )
            idx1 = idx0 - int(
                math.isclose(round(free_surface_loc[1]), free_surface_loc[1])
            )
            if idx0 >= 0:
                flipped = weights[max(0, idx1 + 1) :].flip(0)
                start_w = idx0 + 1 - len(flipped)
                if start_w < 0:
                    flipped = flipped[-start_w:]
                    start_w = 0
                if len(flipped) > 0:
                    weights[start_w : idx0 + 1] += sign * flipped
            end = max(0, idx1 + 1 if free_surface[1] else idx0 + 1)
            locations, weights = locations[:end], weights[:end]
        in_model = locations < size
        locations, weights = locations[in_model], weights[in_model]

    return locations, weights


def _get_hicks_locations_and_weights(
    locations: torch.Tensor,
    halfwidth: int,
    beta: torch.Tensor,
    free_surfaces: list[bool],
    free_surface_locs: list[float],
    model_shape: list[int],
    monopole: torch.Tensor | bool = True,
    dipole_dim: torch.Tensor | int = 0,
    eps: float = _DEFAULT_EPS,
    offset: list[float] | None = None,
    rigid_surfaces: list[bool] | None = None,
    differentiable: bool = False,
    v0027_dtype: torch.dtype | None = None,
    ignore_flags: list[list[bool]] | None = None,
) -> tuple[torch.Tensor, list[list[list[int]]], list[list[list[torch.Tensor]]]]:
    """Calculate Hicks interpolation locations and weights for all shots/sources.

    This supports an arbitrary number of spatial dimensions (1, 2, or 3),
    matching the number of dimensions of the Deepwave propagator being used.

    Args:
        locations: A torch.Tensor [shot, per_shot, ndim] of original
            source/receiver locations.
        halfwidth: Halfwidth of the interpolation window.
        beta: Kaiser window parameter.
        free_surfaces: List of ``2 * ndim`` booleans indicating free surface
            presence (beginning then end of each dimension).
        free_surface_locs: List of ``2 * ndim`` floats indicating free surface
            locations.
        model_shape: Shape of the model grid (``ndim`` integers).
        monopole: Boolean or torch.Tensor indicating if sources/receivers are
            monopoles.
        dipole_dim: Integer or torch.Tensor in ``[0, ndim)`` indicating the
            dipole orientation dimension.
        eps: Small value to prevent division by zero.
        offset: Optional list of ``ndim`` floats giving the half-cell offset of
            the field component being interpolated relative to the reference
            (pressure / regular-grid) node. Interpolation is performed in the
            component's own index space, so a staggered velocity component
            (offset 0.5 in its propagation direction) is interpolated about its
            true node location. Defaults to zero offset in every dimension.
        rigid_surfaces: Optional list of ``2 * ndim`` booleans indicating rigid
            surface presence (beginning then end of each dimension). Defaults to
            no rigid surfaces. A face must not be both free and rigid.
        differentiable: If True, build the weights as differentiable torch
            expressions of ``locations`` (no float-keyed cache) so gradients flow
            to the positions. Free/rigid surfaces are not supported in this mode.
        v0027_dtype: The dtype Deepwave 0.0.27 would have built the weights in
            for this call, used only by the changed-stencil comparison (see
            :func:`_get_hicks_for_one_location_dim`). ``None`` means
            ``beta.dtype``.
        ignore_flags: Optional ``[n_shots][n_per_shot]`` boolean table marking
            ignored entries so differentiable mode skips them without
            evaluating Hicks weights on sentinel coordinates.

    Returns:
        Tuple[torch.Tensor, List[List[List[int]]], List[List[List[torch.Tensor]]]]:
            Interpolated locations, indices, and weights.

    """
    ndim = locations.shape[2]
    if offset is None:
        offset = [0.0] * ndim
    if rigid_surfaces is None:
        rigid_surfaces = [False] * (2 * ndim)
    if differentiable and (any(free_surfaces) or any(rigid_surfaces)):
        raise DeepwaveNotImplementedError(
            "differentiable=True does not support free or rigid surfaces."
        )

    cache: dict[tuple[float, int, int], torch.Tensor] = {}
    n_shots, n_per_shot, _ = locations.shape
    with _engine._base_level_dispatch():  # noqa: SLF001
        raw_beta = _engine.unwrap_functorch(beta).detach()
        locs_cpu = (
            None
            if differentiable
            else _engine.unwrap_functorch(locations).detach().cpu().tolist()
        )
        mono_list = (
            _engine.unwrap_functorch(monopole).detach().cpu().bool().tolist()
            if isinstance(monopole, torch.Tensor)
            else None
        )
        dip_list = (
            _engine.unwrap_functorch(dipole_dim).detach().cpu().long().tolist()
            if isinstance(dipole_dim, torch.Tensor)
            else None
        )

    hicks_locations_list: list[list[tuple[int, ...]]] = []
    hicks_idxs: list[list[list[int]]] = []
    weights: list[list[list[torch.Tensor]]] = []
    n_per_shot_hicks = 0

    for s in range(n_shots):
        shot_idxs: list[list[int]] = []
        shot_weights: list[list[torch.Tensor]] = []
        locations_dict: dict[tuple[int, ...], int] = {}
        for i in range(n_per_shot):
            if ignore_flags is not None and ignore_flags[s][i]:
                shot_weights.append([])
                shot_idxs.append([])
                continue
            mono_i = bool(mono_list[s][i]) if mono_list is not None else bool(monopole)
            dip_i = int(dip_list[s][i]) if dip_list is not None else int(dipole_dim)
            dim_locs_cpu: list[list[int]] = []
            dim_weights: list[torch.Tensor] = []
            for d in range(ndim):
                dim_mono = mono_i or (dip_i != d)
                if differentiable:
                    loc_d, w_d = _get_hicks_for_one_location_dim_differentiable(
                        locations[s, i, d] - offset[d], halfwidth, beta, dim_mono, eps
                    )
                else:
                    if locs_cpu is None:
                        raise AssertionError("locs_cpu missing on cached path")
                    with _engine._base_level_dispatch():  # noqa: SLF001
                        loc_d, w_d = _get_hicks_for_one_location_dim(
                            cache,
                            float(locs_cpu[s][i][d]) - offset[d],
                            halfwidth,
                            raw_beta,
                            free_surfaces[2 * d : 2 * d + 2],
                            [
                                fl - offset[d]
                                for fl in free_surface_locs[2 * d : 2 * d + 2]
                            ],
                            model_shape[d],
                            dim_mono,
                            eps=eps,
                            rigid_surface=rigid_surfaces[2 * d : 2 * d + 2],
                            compare_v0027=(
                                offset[d] == 0.0
                                and not any(rigid_surfaces[2 * d : 2 * d + 2])
                            ),
                            v0027_dtype=v0027_dtype,
                        )
                with _engine._base_level_dispatch():  # noqa: SLF001
                    dim_locs_cpu.append(
                        _engine.unwrap_functorch(loc_d).detach().cpu().tolist()
                    )
                dim_weights.append(w_d)
            shot_weights.append(dim_weights)

            combos: list[tuple[int, ...]] = [()]
            for axis_locs in dim_locs_cpu:
                combos = [(*prefix, int(c)) for prefix in combos for c in axis_locs]
            i_idxs: list[int] = []
            for loc_tuple in combos:
                idx = locations_dict.get(loc_tuple)
                if idx is None:
                    idx = len(locations_dict)
                    locations_dict[loc_tuple] = idx
                i_idxs.append(idx)
            shot_idxs.append(i_idxs)
        hicks_idxs.append(shot_idxs)
        weights.append(shot_weights)
        n_per_shot_hicks = max(n_per_shot_hicks, len(locations_dict))
        hicks_locations_list.append(list(locations_dict.keys()))

    hicks_locations = torch.full(
        (n_shots, n_per_shot_hicks, ndim),
        _engine.IGNORE_LOCATION,
        dtype=torch.long,
        device=locations.device,
    )
    for s, shot_locs in enumerate(hicks_locations_list):
        if shot_locs:
            hicks_locations[s, : len(shot_locs)] = torch.tensor(
                shot_locs, dtype=torch.long, device=locations.device
            )
    return hicks_locations, hicks_idxs, weights


def _describe_offset(offset: Sequence[float]) -> str:
    staggered = [d for d, value in enumerate(offset) if value != 0]
    if not staggered:
        return "the regular grid (pressure/wavefield nodes)"
    dims = ", ".join(str(d) for d in staggered)
    plural = "s" if len(staggered) > 1 else ""
    return f"a component staggered half a cell in dimension{plural} {dims}"


def _warn_on_offset_mismatch(
    interpolator: "Hicks", offset: list[float] | None, kind: str
) -> None:
    """Warns when a user-supplied ``Hicks`` was built for a different node.

    A ``Hicks`` passed as a location argument is used *as-is*: the
    component's own half-cell ``offset`` is not applied to it, because the
    object already carries whatever offset it was built with. That is the
    right behaviour -- it is how a user requests a custom offset -- but it
    is silent, so a ``Hicks`` built with the default (regular-grid) offset
    and then passed for a staggered velocity component interpolates about
    the wrong nodes, half a cell out, with no indication at all.

    The component is identified by its offset rather than by an argument
    name: the offset is what actually differs, it says physically which
    component is meant, and it is the value the fix has to use.

    Emitted at most once per process per ``(kind, offsets)`` pair.

    Args:
        interpolator: The user-supplied ``Hicks``.
        offset: The half-cell offset of the component it is being used for.
            ``None`` means the regular-grid node (all zeros).
        kind: ``"source"`` or ``"receiver"``, for the message.

    """
    expected = [0.0] * len(interpolator.offset) if offset is None else list(offset)
    actual = list(interpolator.offset)
    if actual == expected:
        return
    displacement = [a - e for a, e in zip(actual, expected, strict=True)]
    _engine._warn_once_per_cause(  # noqa: SLF001
        f"hicks-offset-mismatch:{kind}:{actual}:{expected}",
        f"deepwave: a Hicks object passed as a {kind} location argument was "
        f"built with offset={actual!r} ({_describe_offset(actual)}), but it "
        f"is being used for a {kind} component whose grid nodes are at "
        f"offset={expected!r} ({_describe_offset(expected)}). A Hicks is "
        "used exactly as given -- it keeps its own offset, and the "
        "component's is not applied to it -- so this interpolates about "
        f"nodes displaced by {displacement!r} cells. If that is deliberate, "
        "ignore this. Otherwise rebuild it as "
        f"Hicks(..., offset={expected!r}), or pass the coordinates as a "
        "plain floating-point Tensor and let Deepwave build an interpolator "
        "with the right offset for each component.",
        UserWarning,
        3,
    )


def _window_reach(
    locations: torch.Tensor,
    halfwidth: int,
    offset: Sequence[float] | None,
    dim: int,
    eps: float,
    *,
    differentiable: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The lowest and highest grid index each point's window would occupy.

    In ``dim``, in the component's own index space, and exactly as
    :func:`_get_hicks_for_one_location_dim` builds it: a monopole within
    ``eps`` of a node occupies that node alone, and anything else occupies
    ``floor(x) - halfwidth + 1 .. floor(x) + halfwidth``. Points flagged with
    :data:`deepwave.IGNORE_LOCATION` are reported at index 0, the safe
    coordinate ``Hicks`` itself substitutes for them.
    """
    ignored = (locations == _engine.IGNORE_LOCATION).all(dim=-1)
    shifted = locations[..., dim] - (0.0 if offset is None else offset[dim])
    if differentiable:
        low, high = shifted.floor() - (halfwidth - 1), shifted.floor() + halfwidth
    else:
        snapped = shifted.round()
        on_node = (shifted - snapped).abs() < eps
        low = torch.where(on_node, snapped, shifted.floor() - (halfwidth - 1))
        high = torch.where(on_node, snapped, shifted.floor() + halfwidth)
    zero = torch.zeros_like(low)
    return torch.where(ignored, zero, low), torch.where(ignored, zero, high)


def _point_description(flat_index: int, per_shot: int) -> str:
    return f"shot {flat_index // per_shot}, point {flat_index % per_shot}"


def _check_interpolated_bounds(
    locations: torch.Tensor,
    halfwidth: int,
    offset: Sequence[float] | None,
    eps: float,
    grid: "_engine.HicksGrid",
    name: str,
    *,
    differentiable: bool,
) -> None:
    """Refuse an interpolation window that leaves the model.

    The window of a point that is not on a node spans ``2 * halfwidth``
    cells, so a point fewer than ``halfwidth - 1`` cells from a face has part
    of it outside the model. What happens then depends on the face:

    * a ``free`` or ``rigid`` face whose image :class:`Hicks` reproduces is
      folded back, and is not an error (it is not checked here);
    * any other named face is refused with a
      :exc:`deepwave.DeepwaveNotImplementedError` that says why and names the
      two ways round it;
    * an absorbing (``pml``) face is out of bounds, as it has always been,
      but the message now reports the coordinate the caller wrote rather than
      the expanded window index that first left the model.

    Raised here, before the window is built, so that every message can still
    name the caller's own coordinate.
    """
    if (
        locations.ndim != 3
        or locations.shape[2] != len(grid.model_shape)
        or locations.numel() == 0
        or not _engine.values_readable(locations)
    ):
        return
    with _engine._base_level_dispatch():  # noqa: SLF001
        raw_locations = _engine.unwrap_functorch(locations).detach()
        per_shot = max(int(raw_locations.shape[1]), 1)
        ndim = raw_locations.shape[2]
        blocked = {face: (why, reason) for face, why, reason in grid.blocked}
        for dim in range(ndim):
            size = grid.model_shape[dim]
            off = float(offset[dim]) if offset is not None else 0.0
            # On staggered velocity/shear axes (offset == 0.5), valid integer
            # node indices are 0..size-2 (physical half-integer coordinates
            # 0.5..size-1.5), NOT 0..size-1.
            max_idx = size - 2 if off == 0.5 else size - 1
            low, high = _window_reach(
                raw_locations,
                halfwidth,
                offset,
                dim,
                eps,
                differentiable=differentiable,
            )
            for face, outside in ((2 * dim, low < 0), (2 * dim + 1, high > max_idx)):
                folded = grid.free[face] or grid.rigid[face]
                if (folded and not differentiable) or not bool(outside.any()):
                    continue
                flat = int(outside.reshape(-1).nonzero()[0].item())
                where = _point_description(flat, per_shot)
                coordinate = raw_locations.reshape(-1, ndim)[flat, dim].item()
                shifted_index = math.floor(coordinate - off)
                if not 0 <= shifted_index <= max_idx:
                    raise DeepwaveRuntimeError(
                        f"{grid.propagator}: {name} is out of bounds: at {where}, "
                        f"dimension {dim} (of {ndim}), the coordinate is "
                        f"{coordinate} (grid cell {shifted_index}), but the model "
                        f"has only {size} cells (valid indices 0 to {max_idx}). "
                        f"{_LOCATION_UNITS_HINT}"
                    )
                reach = int(
                    low.reshape(-1)[flat].item()
                    if face % 2 == 0
                    else high.reshape(-1)[flat].item()
                )
                lo_lim = halfwidth - 1 + off
                hi_lim = max_idx + 1 - halfwidth + off
                limit = (
                    f"a coordinate of {lo_lim:g} or more"
                    if face % 2 == 0
                    else f"a coordinate at or below {hi_lim:g}"
                )
                node_desc = (
                    "a half-integer (i + 0.5, on-node)"
                    if off == 0.5
                    else "an integer (on-node)"
                )
                window = (
                    f"the coordinate is {coordinate}, which is inside the model, "
                    "but it is not on a grid node, so it is interpolated over a "
                    f"window of halfwidth {halfwidth} that reaches grid cell "
                    f"{reach}, past {_engine.face_description(face)}"
                )
                workaround = (
                    f"Give that point {node_desc} coordinate in this "
                    f"dimension, move it to {limit}, or pass a smaller "
                    "location_interpolation_halfwidth"
                )
                if folded:
                    raise DeepwaveNotImplementedError(
                        f"{grid.propagator}: {name} at {where}, dimension {dim} "
                        f"(of {ndim}): {window}, which this call makes a "
                        "reflecting surface. Folding the window back off it is "
                        "not implemented for a location Tensor with "
                        f"requires_grad=True. {workaround}, or detach the locations."
                    )
                if face in blocked:
                    why, reason = blocked[face]
                    raise DeepwaveNotImplementedError(
                        f"{grid.propagator}: {name} at {where}, dimension {dim} "
                        f"(of {ndim}): {window}, which this call gives "
                        f"boundary={why!r}. Deepwave cannot fold the window back "
                        f"off that face here, because {reason}. {workaround}."
                    )
                raise DeepwaveRuntimeError(
                    f"{grid.propagator}: {name} is out of bounds: at {where}, "
                    f"dimension {dim} (of {ndim}), {window}, which is outside the "
                    f"model (valid indices 0 to {max_idx}). {workaround}."
                )


def _check_finite_bounded_coords(locations: torch.Tensor, label: str) -> None:
    """Reject NaN/Inf or out-of-int64-range float coordinates (ignoring sentinel)."""
    if (
        locations.is_floating_point()
        and locations.numel() > 0
        and not _engine._torch_is_compiling()  # noqa: SLF001
        and _engine.values_readable(locations)
    ):
        with _engine._base_level_dispatch():  # noqa: SLF001
            raw_loc = _engine.unwrap_functorch(locations)
            if not bool(torch.isfinite(raw_loc).all()):
                raise DeepwaveValueError(
                    f"{label} contains non-finite values (NaN or Inf)."
                )
            non_ign = raw_loc != float(_engine.IGNORE_LOCATION)
            if bool((non_ign & (raw_loc.abs() > _MAX_COORD_MAG)).any()):
                raise DeepwaveValueError(
                    f"{label} contains coordinates exceeding the representable "
                    "integer grid range."
                )


def _resolve_interpolator(
    locations: Union[torch.Tensor, "Hicks", None],
    mode: str = "auto",
    halfwidth: int = 4,
    offset: list[float] | None = None,
    dtype: torch.dtype | None = None,
    eps: float = _DEFAULT_EPS,
    kind: str | None = None,
    grid: Optional["_engine.HicksGrid"] = None,
    name: str = "locations",
) -> Optional["Hicks"]:
    """Resolve a propagator location argument to a Hicks interpolator, or None.

    This is the single entry point the propagators use to support off-grid and
    directional (dipole) sources/receivers. The location argument may be:

    - a :class:`Hicks` instance, which is returned as-is (this is how a user
      requests dipoles, a custom component ``offset``, or free surfaces — the
      propagator then performs the spread/gather automatically);
    - a floating-point Tensor, which is routed through a freshly built Hicks
      (with the given per-component ``offset``) when interpolation is needed;
    - an integer/``torch.long`` Tensor (or ``None``), for which ``None`` is
      returned so the exact, non-interpolated path is used unchanged.

    When the float location Tensor has ``requires_grad=True`` the auto-built
    Hicks is created in differentiable mode, so gradients flow back to the
    source/receiver positions (survey design, source localisation). A plain
    float Tensor keeps the fast cached, bit-identical path.

    Args:
        locations: The source/receiver location argument (Tensor, Hicks, or
            None).
        mode: The ``location_interpolation`` mode (``"auto"``/``"hicks"``/
            ``"none"``); ignored when ``locations`` is a Hicks instance. In
            ``"none"`` mode an off-node float coordinate is an error (see
            Raises) -- the exact integer path only.
        halfwidth: Halfwidth for an auto-built Hicks.
        offset: Per-dimension component offset for an auto-built Hicks (the
            staggered half-cell offset of the field component).
        dtype: Datatype for an auto-built Hicks. ``None`` means the default
            dtype.
        eps: On-grid tolerance for :func:`_should_interpolate`.
        kind: ``"source"`` or ``"receiver"``, used only in the
            offset-mismatch warning. ``None`` disables that check.
        grid: The model shape and the boundary condition at each of its faces
            (see :func:`deepwave._engine.hicks_grid`). Given one, an
            auto-built interpolator folds its window back off a reflecting
            face it can image, and a window that leaves the model any other
            way is refused here -- naming the caller's own coordinate --
            rather than reaching the shared bounds check as an expanded
            window index. ``None`` (the helpers' own tests) builds the
            interpolator knowing nothing about the faces, as before.
        name: The location argument's name, for those messages.

    Returns:
        A :class:`Hicks` interpolator, or ``None`` if no interpolation is
        needed.

    Raises:
        ValueError: if ``mode`` is ``"none"`` and ``locations`` is a float
            Tensor with any coordinate more than ``eps`` off its grid node
            (``"none"`` is the exact integer path only; it no longer silently
            truncates an off-node coordinate).

    """
    if isinstance(locations, Hicks):
        if kind is not None:
            _warn_on_offset_mismatch(locations, offset, kind)
        return locations
    if isinstance(locations, torch.Tensor):
        _check_finite_bounded_coords(locations, name)
    if (
        mode == "none"
        and isinstance(locations, torch.Tensor)
        and locations.is_floating_point()
        and locations.numel() > 0
        and not _engine._torch_is_compiling()  # noqa: SLF001
        and _has_off_node_coord(locations, offset, eps)
    ):
        has_stagger = offset is not None and any(o != 0 for o in offset)
        snap_hint = (
            "subtract the component half-cell offset before converting to integer "
            "indices (e.g. (locations - offset).floor().long(); integer index i "
            "sits at coordinate i + 0.5 on staggered axes)"
            if has_stagger
            else "truncate the coordinates to integer cells yourself, e.g. "
            "locations.floor().long()"
        )
        raise DeepwaveValueError(
            "location_interpolation='none' requires source/receiver coordinates "
            "that lie exactly on grid nodes (within "
            f"{eps} cells), but a float location Tensor has one or more off-node "
            "coordinates. 'none' selects the exact integer path only and no "
            "longer silently truncates an off-node coordinate to the node below "
            "it, as Deepwave 0.0.27 did. Pass "
            "location_interpolation='auto' (or 'hicks') to interpolate them, or "
            f"{snap_hint}."
        )
    if not _should_interpolate(locations, mode, eps, offset):
        return None
    tensor = cast("torch.Tensor", locations)
    differentiable = tensor.requires_grad
    if grid is None:
        return Hicks(
            tensor,
            halfwidth=halfwidth,
            offset=offset,
            dtype=dtype,
            differentiable=differentiable,
        )
    _check_interpolated_bounds(
        tensor, halfwidth, offset, eps, grid, name, differentiable=differentiable
    )
    surfaces = (any(grid.free) or any(grid.rigid)) and not differentiable
    return Hicks(
        tensor,
        halfwidth=halfwidth,
        offset=offset,
        dtype=dtype,
        differentiable=differentiable,
        free_surfaces=list(grid.free) if surfaces else None,
        rigid_surfaces=list(grid.rigid) if surfaces else None,
        model_shape=list(grid.model_shape) if surfaces else None,
    )


def _grid_locations(
    locations: Union[torch.Tensor, "Hicks", None],
    interpolator: Optional["Hicks"],
    offset: list[float] | None = None,
) -> torch.Tensor | None:
    """Return the integer grid locations to hand to the propagator backend.

    When an ``interpolator`` is present, its interpolated grid locations are
    used. Otherwise a floating-point location Tensor that did not need
    interpolation (it lies on a component node) is snapped to that component's
    nearest integer array index: ``round(location - offset)``. For the regular
    grid (``offset`` zero/None) this is just ``round(location)``. Because an
    on-node float rounds to the same index an integer input would give, the
    result is bit-identical to passing the integer cells directly. Integer
    Tensors and ``None`` are returned unchanged.

    This rounds *on-node* floats only: an off-node float never reaches here in
    ``location_interpolation="none"`` mode (:func:`_resolve_interpolator` raises
    for it) nor in ``"auto"``/``"hicks"`` mode (an interpolator is built), so
    this snap never silently moves an off-node coordinate.

    Args:
        locations: The original location argument.
        interpolator: The resolved interpolator from
            :func:`_resolve_interpolator`, or ``None``.
        offset: Optional per-dimension half-cell component offset (see
            :class:`Hicks`), so the snap maps to the component's array index.

    Returns:
        An integer location Tensor (or ``None``).

    """
    if interpolator is not None:
        return interpolator.get_locations()
    if isinstance(locations, torch.Tensor) and locations.is_floating_point():
        _check_finite_bounded_coords(locations, "locations")
        offset_t = _offset_tensor(offset, locations)
        shifted = locations - offset_t if offset_t is not None else locations
        rounded = shifted.round()
        valid = locations != float(_engine.IGNORE_LOCATION)
        idx = torch.where(
            valid,
            rounded.long(),
            torch.full_like(rounded, _engine.IGNORE_LOCATION, dtype=torch.long),
        )
        if _engine._torch_is_compiling():  # noqa: SLF001
            off_node = ((shifted - rounded).abs() > ON_NODE_TOLERANCE) & valid
            return torch.where(off_node, torch.full_like(idx, -1), idx)
        return idx
    return cast("torch.Tensor | None", locations)


def _combine_weights(dim_weights: list[torch.Tensor]) -> torch.Tensor:
    """Combine per-dimension Hicks weights into a flat outer product.

    The flattening order (first dimension slowest, last dimension fastest)
    matches the ordering of ``torch.cartesian_prod`` used to build the
    corresponding interpolated grid locations.

    Args:
        dim_weights: A list of ``ndim`` 1-D weight tensors, one per dimension.

    Returns:
        A 1-D tensor of length ``prod(len(w) for w in dim_weights)``.

    """
    combined = dim_weights[0]
    for w_d in dim_weights[1:]:
        combined = combined.unsqueeze(-1) * w_d
    return combined.reshape(-1)


def _check_shot_idxs(
    n_total_shots: int,
    amplitudes: torch.Tensor | None,
    shot_idxs: torch.Tensor | None = None,
) -> None:
    if shot_idxs is None:
        if amplitudes is not None and len(amplitudes) > n_total_shots:
            raise DeepwaveValueError(
                f"amplitudes has {len(amplitudes)} shots, exceeding the "
                f"{n_total_shots} shot(s) stored in this Hicks instance."
            )
        return
    if not isinstance(shot_idxs, torch.Tensor):
        raise DeepwaveTypeError("shot_idxs must be a 1-D integer torch.Tensor.")
    if (
        shot_idxs.is_floating_point()
        or shot_idxs.is_complex()
        or shot_idxs.dtype is torch.bool
    ):
        raise DeepwaveTypeError(
            f"shot_idxs must have an integer dtype, got {shot_idxs.dtype}."
        )
    if shot_idxs.ndim != 1:
        raise DeepwaveRuntimeError("shot_idxs must be 1-D.")
    if amplitudes is not None and shot_idxs.shape != (len(amplitudes),):
        raise DeepwaveRuntimeError("shot_idxs must have the same length as amplitudes")
    if (
        shot_idxs.numel() > 0
        and not _engine._torch_is_compiling()  # noqa: SLF001
        and _engine.values_readable(shot_idxs)
    ):
        lo = int(shot_idxs.min().item())
        hi = int(shot_idxs.max().item())
        if lo < 0 or hi >= n_total_shots:
            raise DeepwaveValueError(
                f"shot_idxs values must lie in [0, {n_total_shots}), got range "
                f"[{lo}, {hi}]."
            )


def _validate_surface_flags(
    name: str, flags: Sequence[bool] | None, ndim: int
) -> list[bool]:
    if flags is None:
        return [False] * (2 * ndim)
    if (
        not isinstance(flags, Sequence)
        or len(flags) != 2 * ndim
        or any(not isinstance(f, bool) for f in flags)
    ):
        raise DeepwaveRuntimeError(f"{name} must be a sequence of {2 * ndim} bools")
    return list(flags)


class Hicks:
    """Location interpolation onto grid using method of Hicks.

    Hicks (2002, https://doi.org/10.1190/1.1451454) proposed
    using a Kaiser windowed sinc function to interpolate
    source and receiver locations onto a grid when they are
    not centred on a grid point. This class implements this
    approach. It can also be used to create dipole sources
    and receivers.

    The interpolator supports 1, 2, and 3 spatial dimensions (matching the
    Deepwave propagator being used) and is staggered-grid aware via the
    ``offset`` argument, so a field component that does not live on the
    regular-grid (pressure) node can still be interpolated about its true
    location.

    Note that a ``Hicks`` object passed as a propagator location argument
    cannot be combined with ``source_mask``/``receiver_mask`` (mark unused
    points with :data:`deepwave.IGNORE_LOCATION` inside ``locations``
    instead), and ``free_surfaces``/``rigid_surfaces`` require
    ``model_shape`` and are not supported with ``differentiable=True``.

    Args:
        locations:
            A three dimensional torch.Tensor [shot, per_shot, ndim] specifying
            the locations to interpolate, provided as float values in
            units of cells relative to the origin of the grid, so
            [[[0.5, 0.5]]] corresponds to the point half a cell from
            the origin in both dimensions. ``ndim`` may be 1, 2, or 3.
        halfwidth:
            An integer specifying the halfwidth of the window that
            will be used to interpolate each point onto the grid. A
            halfwidth of 4 (the default) means that an 8x8 window will
            be used. Possible values are in [1, 10].
        free_surfaces:
            A sequence of ``2 * ndim`` booleans specifying whether the
            corresponding edge of the grid is a free surface, in the order:
            [beginning of first dimension, end of first dimension,
            beginning of second dimension, end of second dimension, ...].
            For example, in 2D `[True, False, False, True]` means that the
            beginning of the first dimension and end of the second dimension are
            free surfaces, while the other two edges are not.
            Defaults to no edges being free surfaces.

            A free surface is a point at which the field is zero (an
            odd/antisymmetric mirror, also called a Dirichlet or
            pressure-release boundary). Part of the interpolation window that
            extends past the surface is folded back into the model with a sign
            flip (the method of images).

            .. note::

                **Matching a Deepwave boundary.** Which condition a face with
                ``pml_width = 0`` produces, and where its mirror plane sits,
                depends on the propagator and the field component; the
                measured table is at :ref:`bare-zero-width-face`, and is the
                single source for it. What ``Hicks`` needs from that table is
                only the surface *location*, which is what
                ``free_surface_locs`` defaults to: one cell outside the model
                edge for a free surface, half a cell outside for a rigid one.
                Choose the surface type and location to match the propagator
                and field component you are placing.

                ``scalar`` and ``scalar_born`` need no ``Hicks`` of their own
                for this: their source and receiver points are on the regular
                grid and their ``boundary="free"``/``"rigid"`` faces mirror
                about exactly these default planes, so a plain float location
                next to such a face is folded automatically, giving bit for
                bit what building this class with those surfaces gives. The
                other eight propagators carry their components on staggered
                nodes, where the image is component dependent, and refuse a
                float location whose window would cross such a face.
        free_surface_locs:
            An optional sequence of ``2 * ndim`` floats giving the location (in
            cells) of each face named in ``free_surfaces``/``rigid_surfaces``,
            in the same order. Defaults to the location Deepwave's own
            boundaries use: one cell outside the model edge (``-1``/
            ``model_shape``) for a free surface, half a cell outside
            (``-0.5``/``model_shape - 0.5``) for a rigid surface.
        model_shape:
            A sequence of ``ndim`` integers specifying the size of the grid.
            **Required** whenever any entry of ``free_surfaces`` or
            ``rigid_surfaces`` is ``True`` (omitting it raises
            :exc:`deepwave.DeepwaveRuntimeError`); unused otherwise.
        monopole:
            A boolean or torch.Tensor of booleans (of shape [shot, per_shot])
            specifying whether the source/receiver is a monopole. If
            False, the point will be a dipole. Default True.
        dipole_dim:
            An integer or torch.Tensor of integers (of shape [shot, per_shot])
            in ``[0, ndim)`` specifying the dimension in which the
            dipole is oriented. This is only used for points that are
            dipoles (not monopoles). Default 0.
        dtype:
            The datatype to use for the interpolation weights. ``None`` (the
            default) means ``torch.get_default_dtype()``, matching the other
            ``dtype`` parameters in the package. Under the usual float32
            default this is the dtype the weights were always built in, so a
            propagator's results are bit-identical. Under a float64 default
            the weights are built in float64 and then promoted (or demoted)
            to the propagator's own dtype when they are used, which is a
            different rounding path from building them in float32: measured
            differences of order 1e-6 relative in the weights themselves and
            in receiver amplitudes from a float32 model, and of order 5e-8
            relative from a float64 model. Pass ``dtype=torch.float`` to
            build the weights in float32 regardless of the default.
        eps:
            A small value to prevent division by zero. Points closer to
            a grid cell centre than this will be rounded to the grid cell.
            Default 1e-5.
        offset:
            An optional sequence of ``ndim`` floats giving the half-cell offset
            of the field component being interpolated relative to the
            regular-grid (pressure) node, used to make interpolation
            staggered-grid aware. Defaults to zero offset in every dimension
            (regular grid).

            .. note::

                **Staggered surfaces.** The default surface locations and the
                ``offset`` shift applied to them are validated for the regular
                grid (zero ``offset``), which covers the ``scalar`` free surface
                and the ``acoustic`` pressure (rigid) surface. For a *staggered*
                component (non-zero ``offset``) the image symmetry is component
                dependent (Robertsson, 1996): different components reflect with
                different signs and about different planes. Out-of-model cells
                are always dropped so the result is safe to use, but to be
                physically exact for a staggered component you should pass the
                correct ``free_surfaces``/``rigid_surfaces`` and explicit
                ``free_surface_locs`` for that component.
        rigid_surfaces:
            A sequence of ``2 * ndim`` booleans specifying whether the
            corresponding edge of the grid is a rigid surface, in the same
            order as ``free_surfaces``. Defaults to no edges being rigid
            surfaces. A face must not be both a free and a rigid surface.

            A rigid surface is a point at which the field has zero normal
            gradient (an even/symmetric mirror, also called a Neumann or
            zero-normal-velocity boundary). The part of the interpolation window
            past the surface is folded back into the model with the **same** sign
            (no flip); a point exactly on the surface has its weight doubled.
        differentiable:
            If True, the interpolation weights are built as differentiable torch
            expressions of ``locations`` (with no float-keyed weight cache), so
            gradients flow from :meth:`source`/:meth:`receiver` back to the
            source/receiver positions. This enables gradient-based survey design
            and source localisation. Default False (the fast, cached,
            bit-for-bit-stable path).

            Stability: provisional (see :doc:`/stability`).

            Weights are differentiable within a cell. At integer crossings the
            support changes: monopole values remain continuous, but their
            position gradients can jump; dipole values can jump too. The
            support indices are detached from autograd.

            ``float64`` is recommended for gradient work. ``IGNORE_LOCATION``
            sentinel points are handled as usual (their gradient is zero). Free
            and rigid surfaces are **not** supported in this mode (a
            ``NotImplementedError`` is raised); dipole sources/receivers are
            supported. See the "Differentiable positions" section of the usage
            documentation for the recommended recipe.

            .. note::

                A ``differentiable=True`` instance holds its interpolation
                weights **in the autograd graph** (they are torch expressions of
                ``locations``). Calling ``backward()`` frees that graph, so a
                second backward through the *same* instance raises the usual
                "backward through the graph a second time" error. In an
                optimisation loop either construct a **fresh** ``Hicks`` instance
                each iteration (the normal pattern: build it from the current
                positions inside the loop), or pass ``retain_graph=True`` to
                ``backward()`` if you deliberately reuse one instance across
                steps.

    """

    def __init__(
        self,
        locations: torch.Tensor,
        halfwidth: int = 4,
        *,
        free_surfaces: Sequence[bool] | None = None,
        free_surface_locs: Sequence[float] | None = None,
        model_shape: Sequence[int] | None = None,
        monopole: torch.Tensor | bool = True,
        dipole_dim: torch.Tensor | int = 0,
        dtype: torch.dtype | None = None,
        eps: float = _DEFAULT_EPS,
        offset: Sequence[float] | None = None,
        rigid_surfaces: Sequence[bool] | None = None,
        differentiable: bool = False,
    ) -> None:
        """Initialises the Hicks interpolation class.

        See the class docstring for a description of the arguments.
        """
        if not isinstance(differentiable, bool):
            raise DeepwaveTypeError("differentiable must be a bool.")
        if not isinstance(locations, torch.Tensor):
            raise DeepwaveTypeError("locations must be a torch.Tensor.")
        with _engine._base_level_dispatch():  # noqa: SLF001
            if _engine.unwrap_functorch(locations).ndim != locations.ndim:
                raise DeepwaveNotImplementedError(
                    "Hicks interpolation does not support torch.func.vmap "
                    "over batched locations."
                )
        if locations.dtype is torch.bool or locations.is_complex():
            raise DeepwaveTypeError(
                "Hicks locations must have an integer or real floating-point "
                f"dtype, got {locations.dtype}."
            )
        if locations.ndim != 3:
            raise DeepwaveRuntimeError("locations must have three dimensions.")
        ndim = locations.shape[2]
        if ndim not in (1, 2, 3):
            raise DeepwaveRuntimeError(
                "locations must have a final dimension of size 1, 2, or 3."
            )
        v0027_dtype = torch.float32 if dtype is None else dtype
        if dtype is None:
            dtype = torch.get_default_dtype()
            _warn_hicks_dtype_migration(dtype)
        if not isinstance(dtype, torch.dtype):
            raise DeepwaveTypeError("dtype must be a torch.dtype or None.")
        if not dtype.is_floating_point:
            raise DeepwaveTypeError(
                f"dtype must be a real floating-point torch.dtype, got {dtype}."
            )
        if isinstance(halfwidth, bool) or not isinstance(halfwidth, int):
            raise DeepwaveTypeError("halfwidth must be an integer")
        if halfwidth < 1 or halfwidth > 10:
            raise DeepwaveRuntimeError("halfwidth must be in [1, 10]")
        eps = _validation.check_strict_float(eps, "eps", non_negative=True)
        _check_finite_bounded_coords(locations, "Hicks locations")
        if (
            locations.numel() > 0
            and not _engine._torch_is_compiling()  # noqa: SLF001
            and _engine.values_readable(locations)
        ):
            with _engine._base_level_dispatch():  # noqa: SLF001
                ign = _engine.unwrap_functorch(locations) == _engine.IGNORE_LOCATION
                if bool((ign.any(dim=-1) & ~ign.all(dim=-1)).any()):
                    raise DeepwaveValueError(
                        "Hicks locations cannot mix IGNORE_LOCATION with real "
                        "coordinates in the same point."
                    )

        free_list = _validate_surface_flags("free_surfaces", free_surfaces, ndim)
        rigid_list = _validate_surface_flags("rigid_surfaces", rigid_surfaces, ndim)
        if any(f and r for f, r in zip(free_list, rigid_list, strict=True)):
            raise DeepwaveRuntimeError(
                "a face cannot be both a free and a rigid surface"
            )
        has_surfaces = any(free_list) or any(rigid_list)
        if differentiable:
            if not locations.is_floating_point():
                raise DeepwaveRuntimeError(
                    "differentiable=True requires floating-point locations."
                )
            if has_surfaces:
                raise DeepwaveNotImplementedError(
                    "differentiable=True does not support free or rigid "
                    "surfaces; build the Hicks without surfaces (gradients still "
                    "flow to positions), or use differentiable=False."
                )
        elif torch.is_grad_enabled() and locations.requires_grad:
            warn_at_user_call(
                "Hicks was constructed with locations.requires_grad=True and "
                "differentiable=False; gradients will NOT flow back to "
                "locations. Pass differentiable=True to differentiate with "
                "respect to positions, or detach locations (or construct "
                "Hicks inside torch.no_grad()) to silence this "
                "DeepwaveWarning.",
                DeepwaveWarning,
                2,
            )
        if has_surfaces and model_shape is None:
            raise DeepwaveRuntimeError(
                "If there are free or rigid surfaces then model_shape must be specified"
            )

        if model_shape is not None:
            if (
                isinstance(model_shape, (str, bytes))
                or not isinstance(model_shape, Sequence)
                or len(model_shape) != ndim
            ):
                raise DeepwaveRuntimeError(
                    f"model_shape must be a sequence with {ndim} int entries"
                )
            if any(isinstance(v, bool) or not isinstance(v, int) for v in model_shape):
                raise DeepwaveTypeError(
                    "model_shape entries must be convertible to int (not bool or float)"
                )
            shape_list = [int(v) for v in model_shape]
            if any(v <= 0 for v in shape_list):
                raise DeepwaveValueError("model_shape entries must be positive ints.")
        else:
            shape_list = [-1] * ndim

        if free_surface_locs is not None:
            if (
                not isinstance(free_surface_locs, Sequence)
                or isinstance(free_surface_locs, (str, bytes))
                or len(free_surface_locs) != 2 * ndim
            ):
                raise DeepwaveRuntimeError(
                    f"free_surface_locs must be a sequence of {2 * ndim} floats"
                )
            if any(isinstance(v, bool) for v in free_surface_locs):
                raise DeepwaveTypeError(
                    "free_surface_locs entries must be convertible to float"
                )
            try:
                surf_locs = [float(v) for v in free_surface_locs]
            except (ValueError, TypeError) as exc:
                raise DeepwaveTypeError(
                    "free_surface_locs entries must be convertible to float"
                ) from exc
            if any(not math.isfinite(v) for v in surf_locs):
                raise DeepwaveValueError("free_surface_locs entries must be finite.")
        else:
            surf_locs = []
            for d in range(ndim):
                surf_locs.append(-1.0 if free_list[2 * d] else -0.5)
                surf_locs.append(
                    float(shape_list[d])
                    if free_list[2 * d + 1]
                    else shape_list[d] - 0.5
                )

        if offset is None:
            offset_list = [0.0] * ndim
        else:
            if (
                not isinstance(offset, Sequence)
                or isinstance(offset, (str, bytes))
                or len(offset) != ndim
            ):
                raise DeepwaveRuntimeError(
                    f"offset must be a sequence of {ndim} floats"
                )
            if any(isinstance(v, bool) for v in offset):
                raise DeepwaveTypeError("offset entries must be convertible to float")
            try:
                offset_list = [float(v) for v in offset]
            except (ValueError, TypeError) as exc:
                raise DeepwaveTypeError(
                    "offset entries must be convertible to float"
                ) from exc
            if any(not math.isfinite(v) for v in offset_list):
                raise DeepwaveValueError("offset entries must be finite.")

        if isinstance(monopole, torch.Tensor):
            if monopole.ndim != 2 or monopole.shape != locations.shape[:2]:
                raise DeepwaveRuntimeError(
                    "monopole must have dimensions [shot, per_shot]"
                )
            if monopole.dtype is not torch.bool:
                raise DeepwaveTypeError(
                    f"monopole tensor must have dtype torch.bool, got {monopole.dtype}."
                )
        elif not isinstance(monopole, bool):
            raise DeepwaveTypeError("monopole must be a bool or 2-D bool torch.Tensor.")
        if isinstance(dipole_dim, torch.Tensor):
            if dipole_dim.ndim != 2 or dipole_dim.shape != locations.shape[:2]:
                raise DeepwaveRuntimeError(
                    "dipole_dim must have dimensions [shot, per_shot]"
                )
            if (
                dipole_dim.is_floating_point()
                or dipole_dim.is_complex()
                or (dipole_dim.dtype is torch.bool)
            ):
                raise DeepwaveTypeError(
                    "dipole_dim tensor must have an integer dtype, "
                    f"got {dipole_dim.dtype}."
                )
            if dipole_dim.numel() and _engine.values_readable(dipole_dim):
                with _engine._base_level_dispatch():  # noqa: SLF001
                    raw_dip = _engine.unwrap_functorch(dipole_dim)
                    if int(raw_dip.min()) < 0 or int(raw_dip.max()) >= ndim:
                        raise DeepwaveRuntimeError(
                            "dipole_dim entries must be in [0, ndim)"
                        )
        elif isinstance(dipole_dim, bool) or not isinstance(dipole_dim, int):
            raise DeepwaveTypeError(
                "dipole_dim must be an int or 2-D integer torch.Tensor."
            )
        elif not 0 <= dipole_dim < ndim:
            raise DeepwaveRuntimeError("dipole_dim must be in [0, ndim)")

        beta = torch.tensor(_KAISER_BETAS[halfwidth - 1]).to(dtype).to(locations.device)
        self.differentiable = differentiable
        self.locations = locations
        self.offset: list[float] = list(offset_list)
        with _engine._base_level_dispatch():  # noqa: SLF001
            raw_locs = _engine.unwrap_functorch(locations)
            raw_mask = (
                (raw_locs == _engine.IGNORE_LOCATION).all(dim=-1)
                if raw_locs.numel()
                else torch.zeros(
                    raw_locs.shape[:2], dtype=torch.bool, device=raw_locs.device
                )
            )
            self.ignore_mask = raw_mask
            self._ignore_flags: list[list[bool]] = (
                raw_mask.tolist()
                if not _engine._torch_is_compiling()  # noqa: SLF001
                and _engine.values_readable(locations)
                else []
            )
            has_ignored = (
                bool(raw_mask.any())
                if not _engine._torch_is_compiling()  # noqa: SLF001
                and _engine.values_readable(locations)
                else False
            )
        safe_locations = locations
        if has_ignored:
            safe_locations = locations.clone()
            safe_locations[self.ignore_mask] = torch.tensor(
                offset_list, dtype=locations.dtype, device=locations.device
            )
        self.hicks_locations, self.idxs, self.weights = (
            _get_hicks_locations_and_weights(
                safe_locations,
                halfwidth,
                beta,
                free_list,
                surf_locs,
                shape_list,
                monopole,
                dipole_dim,
                eps,
                offset_list,
                rigid_list,
                differentiable,
                v0027_dtype,
                ignore_flags=self._ignore_flags if self._ignore_flags else None,
            )
        )
        # Pre-materialise per-point index tensors (and combined weights when
        # non-differentiable) on locations.device so pre-built Hicks instances
        # perform zero pageable H2D cudaMemcpy syncs during CUDA Graph capture
        # or zero-sync GPU loops.
        self._idx_cache: dict[torch.device, list[list[torch.Tensor | None]]] = {}
        self._weight_cache: dict[
            tuple[torch.device, torch.dtype], list[list[torch.Tensor | None]]
        ] = {}
        if not _engine._torch_is_compiling() and locations.device.type != "meta":  # noqa: SLF001
            self._prepare_device_cache(locations.device, dtype)

    def _prepare_device_cache(
        self, device: torch.device, dtype: torch.dtype
    ) -> tuple[list[list[torch.Tensor | None]], list[list[torch.Tensor | None]] | None]:
        if device not in self._idx_cache:
            with (
                torch.inference_mode(False),
                _engine._base_level_dispatch(),  # noqa: SLF001
                torch.no_grad(),
            ):
                idx_grid: list[list[torch.Tensor | None]] = []
                for h_idx, shot_idxs in enumerate(self.idxs):
                    row: list[torch.Tensor | None] = []
                    for i, pt_idxs in enumerate(shot_idxs):
                        if self._is_ignored(h_idx, i):
                            row.append(None)
                        else:
                            row.append(
                                torch.tensor(pt_idxs, dtype=torch.long, device=device)
                            )
                    idx_grid.append(row)
                self._idx_cache[device] = idx_grid
        w_grid: list[list[torch.Tensor | None]] | None = None
        if not self.differentiable:
            w_key = (device, dtype)
            if w_key not in self._weight_cache:
                with (
                    torch.inference_mode(False),
                    _engine._base_level_dispatch(),  # noqa: SLF001
                    torch.no_grad(),
                ):
                    w_grid = []
                    for h_idx, shot_ws in enumerate(self.weights):
                        w_row: list[torch.Tensor | None] = []
                        for i, pt_ws in enumerate(shot_ws):
                            if self._is_ignored(h_idx, i):
                                w_row.append(None)
                            else:
                                w_row.append(
                                    _combine_weights(pt_ws).to(
                                        device=device, dtype=dtype
                                    )
                                )
                        w_grid.append(w_row)
                    self._weight_cache[w_key] = w_grid
            else:
                w_grid = self._weight_cache[w_key]
        return self._idx_cache[device], w_grid

    def _is_ignored(self, hicks_shotidx: int, i: int) -> bool:
        return (
            self._ignore_flags[hicks_shotidx][i]
            if self._ignore_flags
            else bool(self.ignore_mask[hicks_shotidx, i])
        )

    def get_locations(self, shot_idxs: torch.Tensor | None = None) -> torch.Tensor:
        """Get the interpolated locations.

        The interpolated locations can be provided to a Deepwave
        propagator as the source or receiver locations.

        Args:
            shot_idxs:
                A 1D torch.Tensor containing the indices of the shots that
                amplitudes are being provided for, within the locations
                provided at initialisation. This is useful if shots are
                being used in batches, so only some of the shots are
                needed now. Default (None) means all shots.

        Returns:
            A torch.Tensor containing the interpolated locations.

        """
        _check_shot_idxs(self.locations.shape[0], None, shot_idxs)
        return (
            self.hicks_locations[shot_idxs]
            if shot_idxs is not None
            else self.hicks_locations
        )

    def _prepare_amplitudes(
        self,
        amplitudes: torch.Tensor,
        shot_idxs: torch.Tensor | None,
        expected_dim1: int,
        expected_desc: str,
        out_dim1: int,
    ) -> tuple[
        torch.Tensor,
        list[list[torch.Tensor | None]] | None,
        list[list[torch.Tensor | None]] | None,
    ]:
        """Validate amplitudes, allocate output, and fetch cached device weights."""
        if not isinstance(amplitudes, torch.Tensor):
            raise DeepwaveTypeError("amplitudes must be a torch.Tensor.")
        if not amplitudes.is_floating_point():
            raise DeepwaveTypeError(
                f"amplitudes must be a floating-point tensor, got {amplitudes.dtype}."
            )
        if amplitudes.ndim != 3:
            raise DeepwaveRuntimeError("amplitudes must have three dimensions.")
        _check_shot_idxs(self.locations.shape[0], amplitudes, shot_idxs)
        n_shots, n_in, nt = amplitudes.shape
        if n_in != expected_dim1:
            raise DeepwaveValueError(
                f"amplitudes.shape[1] ({n_in}) must match the number of "
                f"{expected_desc} ({expected_dim1})."
            )
        out = torch.zeros(
            n_shots,
            out_dim1,
            nt,
            dtype=amplitudes.dtype,
            device=amplitudes.device,
        )
        idx_grid, w_grid = (
            (None, None)
            if _engine._torch_is_compiling()  # noqa: SLF001
            else self._prepare_device_cache(amplitudes.device, amplitudes.dtype)
        )
        return out, idx_grid, w_grid

    def source(
        self, amplitudes: torch.Tensor, shot_idxs: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Calculate the amplitudes of the interpolated sources.

        Args:
            amplitudes:
                A torch.Tensor containing the amplitudes of the sources at the
                original locations.
            shot_idxs:
                A 1D torch.Tensor containing the indices of the shots that
                amplitudes are being provided for, within the locations
                provided at initialisation. This is useful if shots are
                being used in batches, so only some of the shots are
                needed now. Default (None) means all shots.

        Returns:
            The amplitudes of the interpolated sources, ready to be provided
            to a Deepwave propagator.

        """
        out, idx_grid, w_grid = self._prepare_amplitudes(
            amplitudes,
            shot_idxs,
            self.locations.shape[1],
            "locations per shot",
            self.hicks_locations.shape[1],
        )
        n_shots, n_per_shot, _ = amplitudes.shape
        any_active = False
        for shotidx in range(n_shots):
            h_idx = int(shot_idxs[shotidx]) if shot_idxs is not None else shotidx
            shot_out = out[shotidx]
            for i in range(n_per_shot):
                if self._is_ignored(h_idx, i):
                    continue
                any_active = True
                if w_grid is not None:
                    combined = w_grid[h_idx][i]
                    assert combined is not None  # noqa: S101
                else:
                    combined = _combine_weights(self.weights[h_idx][i]).to(
                        device=amplitudes.device, dtype=amplitudes.dtype
                    )
                if idx_grid is not None:
                    idx_t = idx_grid[h_idx][i]
                    assert idx_t is not None  # noqa: S101
                else:
                    idx_t = torch.tensor(
                        self.idxs[h_idx][i], dtype=torch.long, device=amplitudes.device
                    )
                shot_out.index_add_(
                    0, idx_t, amplitudes[shotidx, i][None] * combined[..., None]
                )
        if not any_active and torch.is_grad_enabled():
            # Preserve autograd connectivity (matching raw IGNORE_LOCATION) so
            # downstream backward() yields zero gradients instead of crashing
            # with "does not require grad".
            anchor = self._zero_grad_anchor(amplitudes)
            if anchor is not None:
                out = out + anchor
        return out

    def _zero_grad_anchor(self, amplitudes: torch.Tensor) -> torch.Tensor | None:
        """Return a zero scalar connected to differentiable inputs if any."""
        anchor: torch.Tensor | None = None
        if amplitudes.requires_grad:
            anchor = amplitudes.reshape(-1)[:1].sum() * 0.0
        if (
            self.differentiable
            and self.locations.requires_grad
            and self.locations.numel() > 0
        ):
            loc_zero = (
                self.locations.reshape(-1)[:1]
                .to(device=amplitudes.device, dtype=amplitudes.dtype)
                .sum()
                * 0.0
            )
            anchor = loc_zero if anchor is None else anchor + loc_zero
        return anchor

    def receiver(
        self, amplitudes: torch.Tensor, shot_idxs: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Convert receiver amplitudes from interpolated to original locations.

        Args:
            amplitudes:
                A torch.Tensor containing the amplitudes recorded at interpolated
                receiver locations.
            shot_idxs:
                A 1D torch.Tensor containing the indices of the shots that
                amplitudes are being provided for, within the locations
                provided at initialisation. This is useful if shots are
                being used in batches, so only some of the shots are
                needed now. Default (None) means all shots.

        Returns:
            The amplitudes of receivers at the original locations.

        """
        n_per_shot = self.locations.shape[1]
        out, idx_grid, w_grid = self._prepare_amplitudes(
            amplitudes,
            shot_idxs,
            self.hicks_locations.shape[1],
            "interpolated locations per shot",
            n_per_shot,
        )
        n_shots = amplitudes.shape[0]
        any_active = False
        for shotidx in range(n_shots):
            h_idx = int(shot_idxs[shotidx]) if shot_idxs is not None else shotidx
            for i in range(n_per_shot):
                if self._is_ignored(h_idx, i):
                    continue
                any_active = True
                if w_grid is not None:
                    combined = w_grid[h_idx][i]
                    assert combined is not None  # noqa: S101
                else:
                    combined = _combine_weights(
                        [w.to(amplitudes.device) for w in self.weights[h_idx][i]]
                    ).to(dtype=amplitudes.dtype)
                if idx_grid is not None:
                    idx_t = idx_grid[h_idx][i]
                    assert idx_t is not None  # noqa: S101
                    gathered = amplitudes[shotidx].index_select(0, idx_t)
                else:
                    gathered = amplitudes[shotidx, self.idxs[h_idx][i]]
                out[shotidx, i, :] = (gathered * combined[..., None]).sum(dim=0)
        if not any_active and torch.is_grad_enabled():
            anchor = self._zero_grad_anchor(amplitudes)
            if anchor is not None:
                out = out + anchor
        return out
