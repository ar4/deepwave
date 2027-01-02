"""Transducer-array helpers for ultrasound and NDT.

Stability: provisional (see :doc:`/stability`) -- this module is expected to
gain element types, functions and constructor keywords. The unit convention
has settled -- positions in grid cells, speeds in cells per unit time, delays
and ``dt`` in one time unit of your choosing -- and what it has today is not
respelled or withdrawn without a release's notice under
:class:`deepwave.DeepwaveFutureWarning`.

Deepwave's propagators inject and record at point sources/receivers whose
locations are given in **grid cells** (see
``docs/dev/location_coordinate_semantics.md`` and :doc:`boundaries`). A
physical transducer element is an *extended* aperture:
a line, arc, disc or focused bowl. The standard way to represent such an element
in a grid-based finite-difference code (as in k-Wave's ``kWaveArray``) is to
tessellate the aperture into many closely spaced points and drive/record them
together, optionally with per-point apodisation weights and per-point time
delays for beam focusing/steering.

This module provides exactly that, as pure tensor-in/tensor-out functions that
compose with the propagators' floating-point location support (float locations
are automatically band-limited-interpolated onto the grid via Hicks):

* element builders -- :func:`line_element`, :func:`arc_element` (2-D),
  :func:`disc_element` and :func:`bowl_element` (3-D) -- each return a
  ``(locations, weights)`` tuple. ``locations`` has shape ``[n, ndim]`` in grid
  cells; ``weights`` has shape ``[n]`` and holds the window (apodisation)
  amplitude;
* :func:`window_weights` builds standalone per-point window weights;
* :func:`delays_to_focus` computes per-point transmit delays to focus/steer a
  beam, and :func:`apply_delays` turns a base wavelet into per-point amplitudes
  ``[n, nt]`` by spectrally exact (FFT phase-shift) fractional-delay shifting --
  differentiable with respect to both the base wavelet and the delays;
* :func:`element_source` assembles a builder's ``(locations, weights)``, an
  optional delay law and a base wavelet into the
  ``(source_amplitudes, source_locations)`` pair a propagator takes;
* :func:`element_receiver_trace` collapses the per-point receiver traces of an
  element into a single weighted element trace.

**Units.** All quantities are in **your** units. Positions are in grid cells.
``c`` is a speed in **cells per unit time**, and delays and ``dt`` are in the
same unit of time. If your model is in metres and seconds, ``c_cells =
c_physical / grid_spacing``. Nothing in this module needs to know what a metre
is.

For water at 1500 m/s, in the two unit systems :doc:`/ultrasound` describes::

    c = 1.5 / 0.1        # mm/us/MHz: 1.5 mm/us on 0.1 mm cells -> 15 cells/us
    c = 1500.0 / 1e-4    # SI: 1500 m/s on 1e-4 m cells -> 1.5e7 cells/s

The first gives delays in microseconds, to pair with a ``dt`` in
microseconds; the second gives delays in seconds, to pair with a ``dt`` in
seconds.
"""

import math
from collections.abc import Sequence

import torch

from deepwave import _windows
from deepwave._engine.validation import (
    check_strict_float as _check_strict_float,
)
from deepwave._engine.validation import (
    check_strict_int as _check_strict_int,
)
from deepwave._engine.validation import (
    irfft_grad_safe as _irfft_grad_safe,
)
from deepwave._engine.validation import (
    values_readable as _values_readable,
)
from deepwave._exceptions import (
    DeepwaveTypeError as _DeepwaveTypeError,
)
from deepwave._exceptions import (
    DeepwaveValueError as _DeepwaveValueError,
)

__all__ = [
    "apply_delays",
    "arc_element",
    "bowl_element",
    "delays_to_focus",
    "disc_element",
    "element_receiver_trace",
    "element_source",
    "line_element",
    "window_weights",
]


def _validate_float_dtype(dtype: torch.dtype | None) -> torch.dtype:
    resolved = torch.get_default_dtype() if dtype is None else dtype
    if not isinstance(resolved, torch.dtype) or not resolved.is_floating_point:
        raise _DeepwaveTypeError(
            f"dtype must be a floating-point torch.dtype or None, got {dtype!r}."
        )
    return resolved


def _point_window(
    n: int,
    kind: str,
    dtype: torch.dtype | None = None,
    device: torch.device | None = None,
) -> torch.Tensor:
    n = _check_strict_int(n, "n")
    if n < 1:
        raise _DeepwaveValueError("n must be at least 1.")
    resolved_dtype = _validate_float_dtype(dtype)
    if n == 1:
        _windows.canonicalize(kind)
        return torch.ones(1, dtype=resolved_dtype, device=device)
    k = torch.arange(float(n), dtype=resolved_dtype, device=device)
    return _windows.weights(2 * k / (n - 1) - 1, kind)


def window_weights(
    n: int,
    kind: str = _windows.DEFAULT,
    dtype: torch.dtype | None = None,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Return per-point window (apodisation) weights for an ``n``-point element.

    A window/taper shapes the amplitude across an aperture, most commonly to
    reduce beam side lobes. The returned window is *not* normalised (its peak
    is 1 for the tapered windows, and every value is 1 for ``"rect"``);
    normalise it yourself if you need the element's total amplitude to be
    independent of ``kind``.

    ``kind`` defaults to ``"hann"`` here, while the element builders'
    ``window`` parameter defaults to ``"rect"``. The difference is deliberate:
    an element should not be apodised unless you ask for it, whereas calling
    this function at all is asking for a window.

    Args:
        n: The number of points in the element.
        kind: The window type: ``"rect"`` (a.k.a. ``"uniform"``, ``"boxcar"``
            or ``"none"``; all ones), ``"hann"`` (a.k.a. ``"hanning"``,
            default), ``"hamming"``, or ``"blackman"``.
        dtype: The PyTorch datatype. Optional, defaults to PyTorch's default.
        device: The PyTorch device. Optional, defaults to the CPU.

    Returns:
        A tensor of shape ``[n]`` containing the weights.

    """
    return _point_window(n, kind, dtype=dtype, device=device)


_MAX_ELEMENT_POINTS = 10_000_000


def _as_tensor(
    x: Sequence[float] | torch.Tensor,
    dtype: torch.dtype,
    device: torch.device | None = None,
) -> torch.Tensor:
    if isinstance(x, (str, bytes)):
        raise _DeepwaveTypeError(
            "geometry coordinates and directions must be a sequence of numbers "
            "or a Tensor."
        )
    if isinstance(x, torch.Tensor):
        if x.dtype is torch.bool or x.is_complex():
            raise _DeepwaveTypeError(
                "geometry coordinates and directions must be real numeric, "
                f"got {x.dtype}."
            )
    elif isinstance(x, Sequence) and any(
        isinstance(v, (bool, str, bytes, complex)) for v in x
    ):
        raise _DeepwaveTypeError(
            "geometry coordinates and directions must be real numbers."
        )
    try:
        value = torch.as_tensor(x, dtype=dtype, device=device)
    except (TypeError, ValueError, RuntimeError, OverflowError) as exc:
        raise _DeepwaveTypeError(
            "geometry coordinates and directions must be a sequence of real numbers "
            "or a real numeric torch.Tensor."
        ) from exc
    if not bool(torch.isfinite(value).all()):
        raise _DeepwaveValueError("geometry coordinates and directions must be finite.")
    return value


def _safe_unit_vector(v: torch.Tensor, name: str) -> torch.Tensor:
    """Scale-invariant normalisation safe against vector_norm over/underflow."""
    scale = v.detach().abs().max()
    if scale == 0:
        raise _DeepwaveValueError(f"{name} must be non-zero.")
    scaled = v / scale
    unit: torch.Tensor = scaled / torch.linalg.vector_norm(scaled)
    return unit


def _device_of(*xs: Sequence[float] | torch.Tensor) -> torch.device | None:
    for x in xs:
        if isinstance(x, torch.Tensor):
            return x.device
    return None


def _validate_spacing(spacing: float) -> float:
    return _check_strict_float(spacing, "spacing", positive=True)


def _checked_count(ratio: float, label: str = "element point count") -> int:
    if not math.isfinite(ratio) or ratio > _MAX_ELEMENT_POINTS:
        raise _DeepwaveValueError(
            f"{label} exceeds maximum supported tessellation size "
            f"({_MAX_ELEMENT_POINTS}); increase spacing or reduce element size."
        )
    return math.ceil(ratio)


def _n_points_for_length(length: float, spacing: float) -> int:
    spacing = _validate_spacing(spacing)
    length = _check_strict_float(length, "length", non_negative=True)
    return 1 if length <= 0 else _checked_count(length / spacing) + 1


def _radial_window(
    fracs: Sequence[float],
    kind: str,
    dtype: torch.dtype,
    device: torch.device | None = None,
) -> torch.Tensor:
    return _windows.weights(torch.as_tensor(fracs, dtype=dtype, device=device), kind)


def _orthonormal_basis(normal: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    ref = torch.zeros(3, dtype=normal.dtype, device=normal.device)
    ref[int(normal.abs().argmin())] = 1.0
    u = _safe_unit_vector(torch.linalg.cross(normal, ref), "normal")
    w = _safe_unit_vector(torch.linalg.cross(normal, u), "normal")
    return u, w


def _ring_radii(max_radius: float, spacing: float) -> list[float]:
    spacing = _validate_spacing(spacing)
    n_rings = (
        _checked_count(max_radius / spacing, "ring count") if max_radius > 0 else 0
    )
    if not n_rings:
        return [0.0]
    # Fast O(1) area upper bound before summing exact per-ring counts so huge
    # radii cannot bypass _MAX_ELEMENT_POINTS or spend time iterating rings.
    if (math.pi * (max_radius / spacing) ** 2) > _MAX_ELEMENT_POINTS:
        raise _DeepwaveValueError(
            f"element point count exceeds maximum supported tessellation size "
            f"({_MAX_ELEMENT_POINTS}); increase spacing or reduce radius."
        )
    radii = [max_radius * i / n_rings for i in range(n_rings + 1)]
    total = 1 + sum(max(3, math.ceil(2.0 * math.pi * r / spacing)) for r in radii[1:])
    if total > _MAX_ELEMENT_POINTS:
        raise _DeepwaveValueError(
            f"element point count ({total}) exceeds maximum supported "
            f"tessellation size ({_MAX_ELEMENT_POINTS}); increase spacing or "
            "reduce radius."
        )
    return radii


def line_element(
    centre: Sequence[float] | torch.Tensor,
    direction: Sequence[float] | torch.Tensor,
    length: float,
    spacing: float = 1.0,
    window: str = "rect",
    dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Tessellate a straight line-segment aperture (2-D or 3-D).

    The element is a line segment of the given ``length`` (in grid cells),
    centred on ``centre`` and oriented along ``direction``. It is sampled by
    ``n`` equally spaced points whose spacing is ``<= spacing`` cells; the
    endpoints are symmetric about ``centre``.

    Args:
        centre: The centre of the segment, shape ``[ndim]`` (grid cells).
        direction: The orientation vector, shape ``[ndim]`` (need not be
            normalised).
        length: The total length of the segment (grid cells); must be
            non-negative (a length of 0 gives a single point at ``centre``).
        spacing: The maximum spacing between adjacent points (grid cells).
            Optional, default 1 cell.
        window: Window (apodisation) type passed to :func:`window_weights`.
            Optional, default ``"rect"`` (uniform) -- note that this differs
            from :func:`window_weights`'s own ``"hann"`` default, because an
            element should not be apodised unless you ask for it.
        dtype: The PyTorch datatype. Optional, defaults to PyTorch's default.

    Returns:
        ``(locations, weights)`` where ``locations`` has shape ``[n, ndim]``
        (grid cells) and ``weights`` has shape ``[n]``. Prefer passing both to
        :func:`element_source`, which applies the weights (and any delay law)
        and returns the ``(source_amplitudes, source_locations)`` pair a
        propagator takes; the raw pair is the low-level path, and forgetting
        to apply ``weights`` silently changes the beam pattern.

    """
    dtype = _validate_float_dtype(dtype)
    length = _check_strict_float(length, "length", non_negative=True)
    device = _device_of(centre, direction)
    centre_t = _as_tensor(centre, dtype, device)
    direction_t = _as_tensor(direction, dtype, device)
    if centre_t.shape != direction_t.shape or centre_t.dim() != 1:
        raise _DeepwaveValueError("centre and direction must be 1-D of equal length.")
    unit = _safe_unit_vector(direction_t, "direction")
    n = _n_points_for_length(length, spacing)
    offsets = (
        torch.zeros(1, dtype=dtype, device=device)
        if n == 1
        else torch.linspace(-length / 2, length / 2, n, dtype=dtype, device=device)
    )
    locations = centre_t.unsqueeze(0) + offsets.unsqueeze(1) * unit.unsqueeze(0)
    return locations, _point_window(n, window, dtype=dtype, device=device)


def arc_element(
    centre_of_curvature: Sequence[float] | torch.Tensor,
    radius: float,
    angles: Sequence[float],
    spacing: float = 1.0,
    window: str = "rect",
    dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    r"""Tessellate a circular-arc aperture (2-D only).

    Models a curved (focused) 2-D element: points lie on a circle of the given
    ``radius`` about ``centre_of_curvature``, spanning the angular range
    ``angles = (theta_start, theta_end)`` in radians. The arc's centre of
    curvature is *not* a point on the arc. The point at angle :math:`\theta` is
    at ``centre_of_curvature + radius * [cos(theta), sin(theta)]``, i.e.
    ``theta`` is measured from the first (slow) grid dimension towards the
    second. Adjacent points are spaced ``<= spacing`` cells along the arc.

    A curved array focused at a point is obtained by placing an arc of the
    desired radius about that focal point.

    For a *full* circle (an angular span of :math:`2\pi`) the final sample
    would coincide with the first; the duplicated seam point is dropped so
    every returned cell is distinct. Spans greater than :math:`2\pi` are
    rejected because multi-revolution arcs would overlap.

    Args:
        centre_of_curvature: The centre of the circle the arc lies on, shape
            ``[2]`` (grid cells). This is the arc's geometric focus, not a
            point on the arc itself.
        radius: The arc radius (grid cells).
        angles: ``(theta_start, theta_end)`` in radians.
        spacing: Maximum arc spacing between adjacent points (grid cells).
        window: Window (apodisation) type passed to :func:`window_weights`.
            Optional, default ``"rect"`` (uniform) -- note that this differs
            from :func:`window_weights`'s own ``"hann"`` default, because an
            element should not be apodised unless you ask for it.
        dtype: The PyTorch datatype. Optional.

    Returns:
        ``(locations, weights)`` with ``locations`` of shape ``[n, 2]``. Prefer
        passing both to :func:`element_source`, which applies the weights (and
        any delay law) and returns the
        ``(source_amplitudes, source_locations)`` pair a propagator takes; the
        raw pair is the low-level path, and forgetting to apply ``weights``
        silently changes the beam pattern.

    """
    dtype = _validate_float_dtype(dtype)
    device = _device_of(centre_of_curvature)
    centre_t = _as_tensor(centre_of_curvature, dtype, device)
    if centre_t.shape != (2,):
        raise _DeepwaveValueError(
            "arc_element is 2-D: centre_of_curvature must have shape [2]."
        )
    if not isinstance(angles, Sequence) or isinstance(angles, (str, bytes)):
        raise _DeepwaveTypeError("angles must be a sequence (theta_start, theta_end).")
    if len(angles) != 2:
        raise _DeepwaveValueError("angles must be (theta_start, theta_end).")
    radius = _check_strict_float(radius, "radius", positive=True)
    theta0 = _check_strict_float(angles[0], "angles[0]")
    theta1 = _check_strict_float(angles[1], "angles[1]")
    span = abs(theta1 - theta0)
    if span > 2 * math.pi + 1e-9:
        raise _DeepwaveValueError(
            "arc_element angular span |theta_end - theta_start| must be <= "
            f"2*pi (multi-revolution arcs would overlap), got {span}."
        )
    n = _n_points_for_length(radius * span, spacing)
    full_circle = n > 1 and abs(span - 2 * math.pi) < 1e-9
    theta = torch.linspace(theta0, theta1, n, dtype=dtype, device=device)
    if full_circle:
        theta = theta[:-1]
        n -= 1
    offsets = torch.stack([radius * torch.cos(theta), radius * torch.sin(theta)], dim=1)
    return centre_t.unsqueeze(0) + offsets, _point_window(
        n, window, dtype=dtype, device=device
    )


def disc_element(
    centre: Sequence[float] | torch.Tensor,
    radius: float,
    normal: Sequence[float] | torch.Tensor,
    spacing: float = 1.0,
    window: str = "rect",
    dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Tessellate a flat circular-disc aperture (3-D).

    Points fill a flat disc of the given ``radius`` centred on ``centre`` and
    lying in the plane whose normal is ``normal`` (an unfocused, planar circular
    element). The disc is tessellated by concentric rings spaced ``<= spacing``
    cells, with points spaced ``<= spacing`` along each ring, giving an
    approximately uniform areal density.

    Args:
        centre: The disc centre, shape ``[3]`` (grid cells).
        radius: The disc radius (grid cells).
        normal: The disc-plane normal, shape ``[3]`` (need not be normalised).
        spacing: Target point spacing (grid cells).
        window: Window (apodisation) applied as a function of the *radial*
            fraction (0 at centre, 1 at the rim); see :func:`window_weights`
            for the available types. Optional, default ``"rect"`` (uniform) --
            note that this differs from :func:`window_weights`'s own
            ``"hann"`` default, because an element should not be apodised
            unless you ask for it.
        dtype: The PyTorch datatype. Optional.

    Returns:
        ``(locations, weights)`` with ``locations`` of shape ``[n, 3]``. Prefer
        passing both to :func:`element_source`, which applies the weights (and
        any delay law) and returns the
        ``(source_amplitudes, source_locations)`` pair a propagator takes; the
        raw pair is the low-level path, and forgetting to apply ``weights``
        silently changes the beam pattern.

    """
    dtype = _validate_float_dtype(dtype)
    device = _device_of(centre, normal)
    centre_t = _as_tensor(centre, dtype, device)
    normal_t = _as_tensor(normal, dtype, device)
    if centre_t.shape != (3,) or normal_t.shape != (3,):
        raise _DeepwaveValueError(
            "disc_element is 3-D: centre and normal need shape [3]."
        )
    radius = _check_strict_float(radius, "radius", positive=True)
    u, w = _orthonormal_basis(_safe_unit_vector(normal_t, "normal"))

    points, radial_frac = [], []
    for r in _ring_radii(radius, spacing):
        if r == 0:
            points.append(centre_t)
            radial_frac.append(0.0)
            continue
        # Require at least 3 evenly spaced points on any non-zero ring so both
        # the centroid and the 2-D second-moment tensor remain axisymmetric.
        n_on_ring = max(3, math.ceil(2 * math.pi * r / spacing))
        for j in range(n_on_ring):
            psi = 2 * math.pi * j / n_on_ring
            points.append(centre_t + r * (math.cos(psi) * u + math.sin(psi) * w))
            radial_frac.append(r / radius)
    return torch.stack(points, dim=0), _radial_window(
        radial_frac, window, dtype, device
    )


def bowl_element(
    apex: Sequence[float] | torch.Tensor,
    radius: float,
    diameter: float,
    focus: Sequence[float] | torch.Tensor,
    spacing: float = 1.0,
    window: str = "rect",
    dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Tessellate an axisymmetric focused-bowl aperture (3-D).

    Models a spherically focused single-element transducer (a spherical cap),
    the workhorse geometry of therapeutic and photoacoustic ultrasound. The
    bowl is the cap of a sphere of radius-of-curvature ``radius`` whose centre
    of curvature is at ``focus``; ``apex`` is the pole of the cap on the
    sphere, and the axis points from ``apex`` toward ``focus``. The cap
    extends out to an aperture of the given ``diameter``. The surface is
    tessellated by concentric rings of constant polar angle, spaced ``<=
    spacing`` cells along the surface.

    This mirrors k-Wave's ``makeBowl`` parameterisation (apex position, radius
    of curvature, aperture diameter, focus direction).

    Args:
        apex: The bowl apex/pole, shape ``[3]`` (grid cells). This is a point
            *on* the bowl surface; the bowl's centre of curvature is the
            separate ``focus`` argument.
        radius: The radius of curvature (grid cells).
        diameter: The aperture diameter (grid cells); must be ``<= 2*radius``.
        focus: The centre of curvature / geometric focus, shape ``[3]`` (grid
            cells). Its distance from ``apex`` should be ``radius``; only its
            direction from ``apex`` is used to define the axis.
        spacing: Target surface point spacing (grid cells).
        window: Window (apodisation) as a function of polar-angle fraction
            (0 at apex, 1 at rim); see :func:`window_weights` for the
            available types. Optional, default ``"rect"`` (uniform) -- note
            that this differs from :func:`window_weights`'s own ``"hann"``
            default, because an element should not be apodised unless you ask
            for it.
        dtype: The PyTorch datatype. Optional.

    Returns:
        ``(locations, weights)`` with ``locations`` of shape ``[n, 3]``. Prefer
        passing both to :func:`element_source`, which applies the weights (and
        any delay law) and returns the
        ``(source_amplitudes, source_locations)`` pair a propagator takes; the
        raw pair is the low-level path, and forgetting to apply ``weights``
        silently changes the beam pattern.

    """
    dtype = _validate_float_dtype(dtype)
    device = _device_of(apex, focus)
    apex_t = _as_tensor(apex, dtype, device)
    focus_t = _as_tensor(focus, dtype, device)
    if apex_t.shape != (3,) or focus_t.shape != (3,):
        raise _DeepwaveValueError("bowl_element is 3-D: apex and focus need shape [3].")
    radius = _check_strict_float(radius, "radius", positive=True)
    diameter = _check_strict_float(diameter, "diameter", positive=True)
    if diameter > 2 * radius:
        raise _DeepwaveValueError("diameter must be in (0, 2*radius].")
    _validate_spacing(spacing)
    axis_raw = focus_t - apex_t
    if not bool(torch.isfinite(axis_raw).all()):
        raise _DeepwaveValueError("focus - apex overflowed to a non-finite vector.")
    if axis_raw.abs().max() == 0:
        raise _DeepwaveValueError(
            "focus must differ from apex (the axis is undefined)."
        )
    axis = _safe_unit_vector(axis_raw, "focus - apex")
    u, w = _orthonormal_basis(axis)
    cc = apex_t + radius * axis
    phi_max = math.asin(min(1.0, (diameter / 2) / radius))
    n_rings = (
        _checked_count(radius * phi_max / spacing, "ring count")
        if radius * phi_max > 0
        else 0
    )
    # Spherical-cap surface area 4*pi*R^2*sin^2(phi_max/2) gives an O(1)
    # lower bound on total point count before summing per-ring counts.
    cap_area_pts = (
        4.0 * math.pi * (radius / spacing) ** 2 * (math.sin(0.5 * phi_max) ** 2)
    )
    if n_rings and (
        not math.isfinite(cap_area_pts) or cap_area_pts > _MAX_ELEMENT_POINTS
    ):
        raise _DeepwaveValueError(
            f"element point count exceeds maximum supported tessellation size "
            f"({_MAX_ELEMENT_POINTS}); increase spacing or reduce element size."
        )
    ring_phis = (
        [phi_max * i / n_rings for i in range(n_rings + 1)] if n_rings else [0.0]
    )
    if n_rings:
        total_bowl = 1 + sum(
            max(3, math.ceil(2.0 * math.pi * radius * math.sin(phi) / spacing))
            for phi in ring_phis[1:]
        )
        if total_bowl > _MAX_ELEMENT_POINTS:
            raise _DeepwaveValueError(
                f"element point count ({total_bowl}) exceeds maximum supported "
                f"tessellation size ({_MAX_ELEMENT_POINTS}); increase spacing or "
                "reduce element size."
            )

    points, polar_frac = [], []
    for phi in ring_phis:
        if phi == 0:
            points.append(cc - radius * axis)
            polar_frac.append(0.0)
            continue
        # Require at least 3 evenly spaced points on any non-zero ring so both
        # the centroid and the 2-D second-moment tensor remain axisymmetric.
        n_on_ring = max(3, math.ceil(2 * math.pi * radius * math.sin(phi) / spacing))
        for j in range(n_on_ring):
            psi = 2 * math.pi * j / n_on_ring
            in_plane = math.cos(psi) * u + math.sin(psi) * w
            direction = -math.cos(phi) * axis + math.sin(phi) * in_plane
            points.append(cc + radius * direction)
            polar_frac.append(phi / phi_max if phi_max > 0 else 0.0)
    return torch.stack(points, dim=0), _radial_window(polar_frac, window, dtype, device)


def delays_to_focus(
    locations: torch.Tensor,
    focus: Sequence[float] | torch.Tensor,
    c: float,
) -> torch.Tensor:
    """Per-point transmit delays to focus/steer a beam at ``focus``.

    For each element point, returns the time delay to apply on transmit so
    that all points' contributions arrive in phase at the focal point. Points
    farther from the focus fire earlier; the delays are non-negative and the
    point nearest the focus has the largest delay. Placing the focus far away
    in a chosen direction approximates plane-wave steering.

    This helper assumes isotropic physical cell spacing. Convert physical
    speed to cells per unit time with the single common grid spacing; for an
    anisotropic grid, compute delays from physical coordinates separately.

    All quantities are in **your** units. Positions are in grid cells, ``c``
    is a speed in **cells per unit time**, and the returned delays are in that
    same unit of time -- the one to use for ``dt``. If your model is in metres
    and seconds, ``c_cells = c_physical / grid_spacing``, and the delays come
    back in seconds.

    Args:
        locations: Element point locations, shape ``[n, ndim]`` (grid cells).
        focus: The focal point, shape ``[ndim]`` (grid cells).
        c: The wave speed between the element and the focus, in grid cells per
            unit time.

    Returns:
        A tensor of shape ``[n]`` of non-negative delays, in the time unit
        implied by ``c``.

    """
    c = _check_strict_float(c, "c", positive=True)
    if not isinstance(locations, torch.Tensor):
        raise _DeepwaveTypeError("locations must be a torch.Tensor.")
    if locations.dim() != 2:
        raise _DeepwaveValueError(
            f"locations must have shape [n, ndim], got {list(locations.shape)}."
        )
    if locations.dtype is torch.bool or locations.is_complex():
        raise _DeepwaveTypeError(
            f"locations must be a real numeric tensor, got {locations.dtype}."
        )
    dtype = (
        locations.dtype if locations.is_floating_point() else torch.get_default_dtype()
    )
    locations_f = locations.to(dtype=dtype)
    ndim = locations_f.shape[-1]
    focus_t = _as_tensor(focus, dtype=dtype, device=locations_f.device)
    if focus_t.shape != (ndim,):
        raise _DeepwaveValueError(
            f"focus must have shape [{ndim}] (locations.shape[-1]), got "
            f"{list(focus_t.shape)}."
        )
    if not torch.isfinite(locations_f).all() or not torch.isfinite(focus_t).all():
        raise _DeepwaveValueError("locations and focus must be finite.")
    if locations_f.shape[0] == 0:
        return torch.empty(0, dtype=dtype, device=locations_f.device)
    diff = locations_f - focus_t
    if not bool(torch.isfinite(diff).all()):
        raise _DeepwaveValueError(
            "locations - focus overflowed to a non-finite displacement."
        )
    scale = diff.detach().abs().max()
    if scale == 0:
        dist = torch.zeros(locations_f.shape[0], dtype=dtype, device=locations_f.device)
    else:
        dist = torch.linalg.vector_norm(diff / scale, dim=1) * scale
    delays: torch.Tensor = (dist.max() - dist) / c
    if not bool(torch.isfinite(delays).all()):
        raise _DeepwaveValueError(
            "delays_to_focus overflowed to non-finite delays in the input dtype."
        )
    return delays


def _resample_wavelet(wavelet: torch.Tensor, nt: int | None) -> torch.Tensor:
    if nt is None:
        return wavelet
    if isinstance(nt, bool) or not isinstance(nt, int) or nt < 1:
        raise _DeepwaveValueError(f"nt must be a positive int, got {nt!r}.")
    if nt == wavelet.shape[-1]:
        return wavelet
    if nt < wavelet.shape[-1]:
        return wavelet[..., :nt]
    return torch.nn.functional.pad(wavelet, (0, nt - wavelet.shape[-1]))


def _fft_delay_shift(
    wavelet: torch.Tensor, delays: torch.Tensor, dt: float
) -> torch.Tensor:
    n_time = wavelet.shape[-1]
    if delays.shape[0] == 0 or wavelet.numel() == 0:
        # Avoid CPU MKL FFT failure on empty batch axes while preserving shape
        # and autograd graph connectivity to both wavelet and delays.
        out = wavelet.new_empty((*wavelet.shape[:-1], delays.shape[0], n_time))
        if wavelet.requires_grad or delays.requires_grad:
            out = out + (wavelet.sum() + delays.sum()) * 0
        return out
    # Contiguous input avoids Intel oneMKL DFTI errors on stride-0 expanded CPU tensors.
    spectrum = torch.fft.rfft(wavelet.contiguous())
    # Use dimensionless cycles-per-sample frequencies in float64 multiplied by
    # (delays / dt) and wrap cycles modulo 1 via cycles - round(cycles) before
    # casting to wavelet.dtype so large |delay / dt| never overflows float32
    # phase to +/-inf -> NaN while preserving exact 1st/2nd-order autograd.
    freqs_norm = torch.fft.rfftfreq(
        n_time, d=1.0, dtype=torch.float64, device=wavelet.device
    )
    delay_samples = delays.to(torch.float64) / float(dt)
    if (
        not torch.compiler.is_compiling()
        and _values_readable(delay_samples)
        and not bool(torch.isfinite(delay_samples).all())
    ):
        raise _DeepwaveValueError(
            "delays / dt overflowed to a non-finite sample delay in float64; "
            "rescale time units."
        )
    cycles = freqs_norm.unsqueeze(0) * delay_samples.unsqueeze(1)
    wrapped = cycles - torch.round(cycles)
    phase = (-(2.0 * math.pi) * wrapped).to(wavelet.dtype)
    shifted = spectrum.unsqueeze(-2) * torch.polar(torch.ones_like(phase), phase)
    result: torch.Tensor = _irfft_grad_safe(shifted, n=n_time, dim=-1)
    return result


def apply_delays(
    wavelet: torch.Tensor,
    delays: torch.Tensor,
    dt: float,
    nt: int | None = None,
) -> torch.Tensor:
    """Build per-point amplitudes by fractional-delay-shifting a base wavelet.

    Each element point emits the same base ``wavelet`` shifted in time by its
    delay. Shifting is done by a spectral (FFT) phase ramp, which applies an
    arbitrary *fractional* (sub-sample) delay exactly for a band-limited signal
    -- the same spectral philosophy Deepwave uses for source/receiver time
    resampling. A positive delay shifts the wavelet later in time.

    The operation is differentiable with respect to both ``wavelet`` and
    ``delays`` (the phase ramp is a smooth function of the delays), so delay
    laws can be optimised end-to-end.

    ``delays`` and ``dt`` are in the same unit of time, whichever unit that is
    -- the one :func:`delays_to_focus` returns for your ``c``. Nothing here
    needs to know what a second is.

    .. note::

        The FFT shift is circular: energy shifted past the end of the record
        wraps to the beginning. Make ``nt`` long enough (and pad the base
        wavelet) that the delayed wavelet stays within the record.

    Args:
        wavelet: The base wavelet, shape ``[nt0]``.
        delays: Per-point delays, shape ``[n]``, in the same time unit as
            ``dt``. May be negative.
        dt: The time sample spacing.
        nt: The output number of time samples. Optional; if given and different
            from ``len(wavelet)`` the wavelet is zero-padded or truncated to
            ``nt`` before shifting.

    Returns:
        A tensor of shape ``[n, nt]`` of per-point amplitudes.

    """
    dt = _check_strict_float(dt, "dt", positive=True)
    if not isinstance(wavelet, torch.Tensor) or wavelet.dtype not in (
        torch.float32,
        torch.float64,
    ):
        got = (
            type(wavelet).__name__
            if not isinstance(wavelet, torch.Tensor)
            else wavelet.dtype
        )
        raise _DeepwaveTypeError(
            f"wavelet must be a float32 or float64 torch.Tensor, got {got}."
        )
    if wavelet.dim() != 1:
        raise _DeepwaveValueError("wavelet must be 1-D of shape [nt].")
    if nt is None and wavelet.shape[-1] < 1:
        raise _DeepwaveValueError(
            "wavelet must contain at least 1 sample when nt is omitted."
        )
    if not isinstance(delays, torch.Tensor) or (
        delays.dtype is torch.bool or delays.is_complex()
    ):
        got = (
            type(delays).__name__
            if not isinstance(delays, torch.Tensor)
            else delays.dtype
        )
        raise _DeepwaveTypeError(
            f"delays must be a real numeric torch.Tensor, got {got}."
        )
    if delays.dim() != 1:
        raise _DeepwaveValueError(
            f"delays must be 1-D of shape [n], got shape {list(delays.shape)}."
        )
    if not torch.isfinite(delays).all():
        raise _DeepwaveValueError("delays must be finite.")
    delays_t = delays.to(device=wavelet.device, dtype=wavelet.dtype)
    return _fft_delay_shift(_resample_wavelet(wavelet, nt), delays_t, dt)


def element_source(
    wavelet: torch.Tensor,
    locations: torch.Tensor,
    weights: torch.Tensor,
    *,
    delays: torch.Tensor | None = None,
    dt: float | None = None,
    nt: int | None = None,
    n_shots: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Assemble an element into the source pair a propagator takes.

    Takes the ``(locations, weights)`` an element builder returns, a base
    ``wavelet``, and an optional delay law, and returns
    ``(source_amplitudes, source_locations)`` of shapes ``[n_shots, n, nt]``
    and ``[n_shots, n, ndim]``, ready to pass straight to a propagator. This
    is the recommended way to drive an element: it applies the apodisation
    ``weights``, which are easy to forget and whose omission silently changes
    the beam pattern.

    Every step is differentiable, with respect to ``wavelet``, ``weights``,
    ``locations`` and ``delays`` alike, so a delay law or an apodisation can
    itself be optimised.

    ``delays`` and ``dt`` are in the same unit of time, whichever unit that is
    -- the one :func:`delays_to_focus` returns for a ``c`` in cells per unit
    time. Nothing here needs to know what a second is.

    The shot dimension is added with :meth:`torch.Tensor.expand`, so a
    single-shot wavelet costs no extra memory when broadcast to many shots.

    Args:
        wavelet: The base wavelet, shape ``[nt0]`` (the same wavelet in every
            shot) or ``[n_shots, nt0]`` (one per shot).
        locations: Element point locations, shape ``[n, ndim]`` (grid cells),
            from an element builder.
        weights: Per-point apodisation weights, shape ``[n]``, from the same
            builder.
        delays: Per-point transmit delays, shape ``[n]``, e.g. from
            :func:`delays_to_focus`. Optional; if given, ``dt`` is required.
        dt: The time sample spacing, in the same unit as ``delays``. Required
            if and only if ``delays`` is given.
        nt: The output number of time samples. Optional; if given and
            different from ``wavelet.shape[-1]`` the wavelet is zero-padded or
            truncated to ``nt``, exactly as in :func:`apply_delays`.
        n_shots: The number of shots. Optional; defaults to 1 for a 1-D
            wavelet and to ``wavelet.shape[0]`` for a 2-D one. Giving a value
            that disagrees with a 2-D wavelet's leading dimension raises
            rather than broadcasting.

    Returns:
        ``(source_amplitudes, source_locations)`` of shapes
        ``[n_shots, n, nt]`` and ``[n_shots, n, ndim]``.

    Raises:
        DeepwaveValueError: If ``delays`` is given without ``dt``; if
            ``weights`` and ``locations`` describe different numbers of
            points; if ``wavelet`` is neither 1-D nor 2-D; if ``delays`` is
            not 1-D of length ``n``; or if ``n_shots`` disagrees with a 2-D
            wavelet's leading dimension.

    """
    if not isinstance(locations, torch.Tensor):
        raise _DeepwaveTypeError("locations must be a torch.Tensor.")
    if locations.dim() != 2:
        raise _DeepwaveValueError(
            f"locations must have shape [n, ndim], got {list(locations.shape)}."
        )
    if not isinstance(weights, torch.Tensor) or (
        weights.dtype is torch.bool or weights.is_complex()
    ):
        got = (
            type(weights).__name__
            if not isinstance(weights, torch.Tensor)
            else weights.dtype
        )
        raise _DeepwaveTypeError(
            f"weights must be a real numeric torch.Tensor, got {got}."
        )
    if weights.dim() != 1:
        raise _DeepwaveValueError(
            f"weights must have shape [n], got {list(weights.shape)}."
        )
    if weights.shape[0] != locations.shape[0]:
        raise _DeepwaveValueError(
            f"weights and locations must describe the same number of points, "
            f"got weights {list(weights.shape)} and locations "
            f"{list(locations.shape)}; they should come from the same element "
            f"builder call."
        )
    if not isinstance(wavelet, torch.Tensor) or not wavelet.is_floating_point():
        got = (
            type(wavelet).__name__
            if not isinstance(wavelet, torch.Tensor)
            else wavelet.dtype
        )
        raise _DeepwaveTypeError(
            f"wavelet must be a floating-point torch.Tensor, got {got}."
        )
    if wavelet.dim() not in (1, 2):
        raise _DeepwaveValueError(
            f"wavelet must have shape [nt] or [n_shots, nt], got {list(wavelet.shape)}."
        )
    if nt is None and wavelet.shape[-1] < 1:
        raise _DeepwaveValueError(
            "wavelet must contain at least 1 sample when nt is omitted."
        )
    n_points = locations.shape[0]
    if n_shots is not None and (
        isinstance(n_shots, bool) or not isinstance(n_shots, int)
    ):
        raise _DeepwaveTypeError(f"n_shots must be an int or None, got {n_shots!r}.")
    if wavelet.dim() == 2:
        if n_shots is not None and n_shots != wavelet.shape[0]:
            raise _DeepwaveValueError(
                f"n_shots={n_shots} disagrees with the wavelet's leading "
                f"dimension, {list(wavelet.shape)}. Omit n_shots to take it "
                f"from the wavelet, or pass a 1-D wavelet to repeat one "
                f"wavelet over {n_shots} shots."
            )
        n_shots_out = wavelet.shape[0]
    else:
        n_shots_out = 1 if n_shots is None else n_shots
        if n_shots_out < 1:
            raise _DeepwaveValueError(f"n_shots must be at least 1, got {n_shots}.")

    base = _resample_wavelet(wavelet, nt)
    if delays is None:
        amplitudes = base.unsqueeze(-2).expand(
            *base.shape[:-1], n_points, base.shape[-1]
        )
    else:
        if dt is None:
            raise _DeepwaveValueError(
                f"dt is required when delays is given, but dt is None (delays "
                f"has shape {list(delays.shape)}). delays and dt must be in "
                f"the same unit of time."
            )
        dt = _check_strict_float(dt, "dt", positive=True)
        if wavelet.dtype not in (torch.float32, torch.float64):
            raise _DeepwaveTypeError(
                "wavelet must be float32 or float64 when delays is given, "
                f"got {wavelet.dtype}."
            )
        if not isinstance(delays, torch.Tensor) or (
            delays.dtype is torch.bool or delays.is_complex()
        ):
            raise _DeepwaveTypeError("delays must be a real numeric torch.Tensor.")
        if delays.dim() != 1 or delays.shape[0] != n_points:
            raise _DeepwaveValueError(
                f"delays must have shape [n] matching the {n_points} element "
                f"points, got {list(delays.shape)} with locations "
                f"{list(locations.shape)}."
            )
        if not torch.isfinite(delays).all():
            raise _DeepwaveValueError("delays must be finite.")
        amplitudes = _fft_delay_shift(
            base, delays.to(device=base.device, dtype=base.dtype), dt
        )
    amplitudes = amplitudes * weights.to(
        device=amplitudes.device, dtype=amplitudes.dtype
    ).unsqueeze(-1)
    if amplitudes.dim() == 2:
        amplitudes = amplitudes.unsqueeze(0).expand(n_shots_out, -1, -1)
    return amplitudes, locations.unsqueeze(0).expand(n_shots_out, -1, -1)


def element_receiver_trace(
    receiver_amplitudes: torch.Tensor, weights: torch.Tensor
) -> torch.Tensor:
    """Collapse an element's per-point receiver traces into one trace.

    Returns the discrete (apodisation-)weighted sum of traces at the element's
    tessellation points. Builder weights do not include area quadrature or
    normalisation, so the result and its units depend on point density.

    Args:
        receiver_amplitudes: Recorded traces with the element's points on the
            second-to-last axis, shape ``[..., n, nt]`` (e.g. the propagator's
            ``[shot, receiver, time]`` output with ``receiver == n``).
        weights: Per-point weights, shape ``[n]`` (e.g. from an element
            builder or :func:`window_weights`).

    Returns:
        The weighted-sum element trace, shape ``[..., nt]``.

    """
    if not isinstance(weights, torch.Tensor) or (
        weights.dtype is torch.bool or weights.is_complex()
    ):
        raise _DeepwaveTypeError("weights must be a real numeric torch.Tensor.")
    if not isinstance(receiver_amplitudes, torch.Tensor) or (
        not receiver_amplitudes.is_floating_point()
    ):
        raise _DeepwaveTypeError(
            "receiver_amplitudes must be a floating-point torch.Tensor."
        )
    if weights.dim() != 1:
        raise _DeepwaveValueError("weights must be 1-D of shape [n].")
    if receiver_amplitudes.dim() < 2:
        raise _DeepwaveValueError(
            "receiver_amplitudes must have at least 2 dimensions [..., n, nt], "
            f"got shape {list(receiver_amplitudes.shape)}."
        )
    if receiver_amplitudes.shape[-2] != weights.shape[0]:
        raise _DeepwaveValueError(
            "receiver_amplitudes.shape[-2] must equal the number of weights."
        )
    w = weights.to(device=receiver_amplitudes.device, dtype=receiver_amplitudes.dtype)
    return (receiver_amplitudes * w.unsqueeze(-1)).sum(dim=-2)
