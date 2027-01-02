"""Anisotropic-model helpers: Thomsen/Alkhalifah conversions and a taper.

Stability: provisional (see :doc:`/stability`) -- this module is expected to
gain conversions, so its shape may still be corrected.

The home for the conversions between the parameterisations the anisotropic
propagators accept, and for the near-source stability tapers
(:func:`isotropic_source_taper` and :func:`elliptical_source_taper`) that
:func:`deepwave.acoustic_vti` needs.

The isotropic converters :func:`deepwave.vpvsrho_to_lambmubuoyancy` and
:func:`deepwave.lambmubuoyancy_to_vpvsrho` deliberately stay at the top
level: they are not anisotropic, and they shipped at that spelling.
"""

import torch

from deepwave import _engine
from deepwave._engine.validation import check_strict_float as _check_strict_float
from deepwave._engine.validation import masked_sqrt as _masked_sqrt
from deepwave._exceptions import DeepwaveRuntimeError as _DeepwaveRuntimeError
from deepwave._exceptions import DeepwaveTypeError as _DeepwaveTypeError
from deepwave._exceptions import DeepwaveValueError as _DeepwaveValueError
from deepwave._exceptions import warn_deprecated_name as _warn_deprecated_name

__all__ = [
    "alkhalifah_to_thomsen",
    "cij_to_thomsen",
    "elliptical_source_taper",
    "isotropic_source_taper",
    "source_taper",
    "thomsen_to_alkhalifah",
    "thomsen_to_cij",
]


def _validate_float_tensors(
    fn_name: str, items: tuple[tuple[str, torch.Tensor], ...]
) -> None:
    for name, val in items:
        if not isinstance(val, torch.Tensor) or not val.is_floating_point():
            raise _DeepwaveTypeError(
                f"{fn_name}: {name} must be a floating-point torch.Tensor."
            )
        if not bool(torch.isfinite(val).all()):
            raise _DeepwaveValueError(
                f"{fn_name}: {name} must contain only finite values."
            )


def _taper_weight(
    c11: torch.Tensor,
    c13: torch.Tensor,
    c33: torch.Tensor,
    source_locations: torch.Tensor,
    radius: float,
    fn_name: str,
) -> torch.Tensor:
    radius = _check_strict_float(radius, "radius", positive=True)
    for _name, _val in (("c11", c11), ("c13", c13), ("c33", c33)):
        if not isinstance(_val, torch.Tensor) or not _val.is_floating_point():
            raise _DeepwaveTypeError(
                f"{fn_name}: {_name} must be a floating-point torch.Tensor."
            )
    if not isinstance(source_locations, torch.Tensor):
        raise _DeepwaveTypeError(f"{fn_name}: source_locations must be a tensor.")
    if source_locations.dtype is torch.bool or source_locations.is_complex():
        raise _DeepwaveTypeError(
            f"{fn_name}: source_locations must be a real numeric tensor, "
            f"got {source_locations.dtype}."
        )
    compiling = _engine.torch_is_compiling()
    if (
        not compiling
        and _engine.values_readable(source_locations)
        and source_locations.is_floating_point()
        and not bool(torch.isfinite(source_locations).all())
    ):
        raise _DeepwaveValueError(
            f"{fn_name}: source_locations must contain only finite values."
        )
    if source_locations.ndim < 1:
        raise _DeepwaveValueError(
            f"{fn_name}: source_locations must have at least 1 dimension [..., ndim]."
        )
    ndim = source_locations.shape[-1]
    if ndim < 1 or ndim > c13.ndim:
        raise _DeepwaveValueError(
            f"{fn_name}: source_locations last dim ({ndim}) must be in [1, {c13.ndim}]."
        )
    spatial_shape = c13.shape[-ndim:]
    if c11.shape != c13.shape or c33.shape != c13.shape:
        raise _DeepwaveValueError(
            f"{fn_name}: c11, c13, and c33 must have the same shape."
        )
    if c11.dtype != c13.dtype or c33.dtype != c13.dtype:
        raise _DeepwaveTypeError(
            f"{fn_name}: c11, c13, and c33 must have the same dtype."
        )
    if c11.device != c13.device or c33.device != c13.device:
        raise _DeepwaveRuntimeError(
            f"{fn_name}: c11, c13, and c33 must be on the same device."
        )
    if not compiling:
        for _name, _val in (("c11", c11), ("c13", c13), ("c33", c33)):
            if _engine.values_readable(_val) and not bool(torch.isfinite(_val).all()):
                raise _DeepwaveValueError(
                    f"{fn_name}: {_name} must contain only finite values."
                )
        if (_engine.values_readable(c11) and bool((c11 < 0).any())) or (
            _engine.values_readable(c33) and bool((c33 < 0).any())
        ):
            raise _DeepwaveValueError(f"{fn_name}: c11 and c33 must be non-negative.")
    device = c13.device
    locs = source_locations.reshape(-1, ndim).to(device=device, dtype=c13.dtype)
    axes = [torch.arange(int(n), device=device, dtype=c13.dtype) for n in spatial_shape]
    grids = torch.meshgrid(*axes, indexing="ij")
    dist_sq = torch.full(
        tuple(spatial_shape), float("inf"), device=device, dtype=c13.dtype
    )
    for loc in locs:
        d = (grids[0] - loc[0]) ** 2
        for d_i in range(1, ndim):
            d = d + (grids[d_i] - loc[d_i]) ** 2
        dist_sq = torch.minimum(dist_sq, d)
    dist = dist_sq.sqrt()
    return torch.where(
        dist < radius,
        0.5 * (1 + torch.cos(torch.pi * dist / radius)),
        torch.zeros_like(dist),
    ).reshape((1,) * (c13.ndim - ndim) + tuple(spatial_shape))


def elliptical_source_taper(
    c11: torch.Tensor,
    c13: torch.Tensor,
    c33: torch.Tensor,
    source_locations: torch.Tensor,
    radius: float,
) -> torch.Tensor:
    """Locally elliptical ``c13`` around sources to suppress pseudo-shear.

    **Important — source polarisation for elliptical vs isotropic tapers:**
    This function blends only ``c13`` toward ``sqrt(c11 * c33)``, leaving
    ``c11 != c33`` (locally elliptical anisotropy). In a locally elliptical
    medium, the zero-velocity pseudo-shear null-space is orthogonal to the qP
    eigenvector ``(sigma_v, sigma_h) ~ (1, sqrt(c11 / c33))``: injecting a
    standard isotropic ``pressure_rate`` source (equal ``(-s, -s)`` into
    ``sigma_v`` and ``sigma_h``) excites that null-space and can make the
    pseudo-shear artefact *larger* as the wave crosses the taper boundary.
    When using standard ``pressure_rate`` sources, prefer
    :func:`isotropic_source_taper` (which blends both ``c11`` and ``c13``
    toward ``c33``, following Duveneck et al. 2008). Use
    :func:`elliptical_source_taper` when injecting along the qP eigenvector
    ``sigma_v = -s, sigma_h = -sqrt(c11 / c33) * s``.

    **This returns a modified model, not a mask or a window.** The ``c13``
    it gives back has been blended towards ``sqrt(c11 c33)`` within
    ``radius`` cells of every source, so a propagator run on it is running on
    a medium that differs from the one you passed in, near the sources: the
    anisotropy there has been made elliptical. Keep ``radius`` small (a few
    cells), and if the near-source medium matters to you, do not use this.

    The raised-cosine blend is::

        w(r) = 0.5 (1 + cos(pi r / radius))   for r < radius, else 0
        c13_tapered = w sqrt(c11 c33) + (1 - w) c13

    so ``c13`` equals ``sqrt(c11 c33)`` exactly at a source (``r = 0``, ``w = 1``)
    and is returned unchanged at and beyond ``radius`` (``w = 0``), varying
    smoothly in between.

    The taper is the union over every location in ``source_locations`` (the
    nearest source governs each cell), and is applied on the model's trailing
    ``ndim`` spatial dimensions (broadcasting over any leading shot dimension of
    the models). Distances are measured in grid cells (Euclidean).

    Args:
        c11: The c11 stiffness model.
        c13: The c13 stiffness model (the one that is tapered).
        c33: The c33 stiffness model.
        source_locations: Integer source locations, shape
            ``[..., ndim]`` (e.g. ``[n_shots, n_sources, ndim]``); the leading
            dimensions are flattened and every listed location contributes.
            This helper does not interpret
            :data:`deepwave.IGNORE_LOCATION`: pass only the locations you
            want tapered.
        radius: The taper radius in grid cells (``> 0``).

    Returns:
        A new ``c13`` tensor (same shape/dtype/device as the input ``c13``) with
        the near-source blend applied. Differentiable with respect to
        ``c11``, ``c13``, and ``c33``.
    """
    weight = _taper_weight(
        c11, c13, c33, source_locations, radius, "elliptical_source_taper"
    )
    # Compute sqrt(c11) * sqrt(c33) rather than sqrt(c11 * c33) so large
    # stiffnesses (> 1.8e19 in float32) do not overflow when multiplied.
    c13_elliptical = _masked_sqrt(c11) * _masked_sqrt(c33)
    out: torch.Tensor = weight * c13_elliptical + (1 - weight) * c13
    return out


def source_taper(
    c11: torch.Tensor,
    c13: torch.Tensor,
    c33: torch.Tensor,
    source_locations: torch.Tensor,
    radius: float,
) -> torch.Tensor:
    """Deprecated alias for :func:`elliptical_source_taper`.

    .. deprecated:: 0.2.0
       Use :func:`isotropic_source_taper` for standard isotropic
       ``pressure_rate`` sources, or :func:`elliptical_source_taper` when
       injecting along the qP eigenvector
       ``(sigma_v, sigma_h) = (-s, -sqrt(c11 / c33) * s)``.
       ``source_taper`` will be removed in Deepwave ``0.4.0``.
    """
    _warn_deprecated_name(
        "deepwave.anisotropy.source_taper",
        "deepwave.anisotropy.elliptical_source_taper",
        stacklevel=2,
        detail=(
            "For standard isotropic pressure_rate sources, prefer "
            "deepwave.anisotropy.isotropic_source_taper instead."
        ),
        removal_version="0.4.0",
    )
    weight = _taper_weight(c11, c13, c33, source_locations, radius, "source_taper")
    c13_elliptical = _masked_sqrt(c11) * _masked_sqrt(c33)
    out: torch.Tensor = weight * c13_elliptical + (1 - weight) * c13
    return out


def isotropic_source_taper(
    c11: torch.Tensor,
    c13: torch.Tensor,
    c33: torch.Tensor,
    source_locations: torch.Tensor,
    radius: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Locally isotropic ``(c11, c13, c33)`` around sources for ``pressure_rate``.

    Following Duveneck et al. (2008), blends both ``c11`` and ``c13`` toward
    ``c33`` (setting ``epsilon = delta = 0`` at the source) with a raised-cosine
    taper within ``radius`` cells of every source location::

        w(r) = 0.5 (1 + cos(pi r / radius))   for r < radius, else 0
        c11_tapered = w * c33 + (1 - w) * c11
        c13_tapered = w * c33 + (1 - w) * c13

    Unlike :func:`elliptical_source_taper` (which leaves ``c11 != c33``), an
    isotropic source neighbourhood aligns the qP eigenvector with equal
    ``(sigma_v, sigma_h) = (-s, -s)`` ``pressure_rate`` injection and
    suppresses the pseudo-shear diamond artefact without modifying the source
    polarisation. By Jensen's inequality on ``x**2``,
    ``c13_tapered**2 <= c11_tapered * c33`` holds everywhere whenever the input
    satisfies ``c13**2 <= c11 * c33``.

    Args:
        c11: The c11 stiffness model.
        c13: The c13 stiffness model.
        c33: The c33 stiffness model (returned unchanged as the 3rd element).
        source_locations: Source locations, shape ``[..., ndim]``.
        radius: The taper radius in grid cells (``> 0``).

    Returns:
        ``(c11_tapered, c13_tapered, c33)`` ready to pass to
        :func:`deepwave.acoustic_vti`. Differentiable with respect to
        ``c11``, ``c13``, and ``c33``.
    """
    weight = _taper_weight(
        c11, c13, c33, source_locations, radius, "isotropic_source_taper"
    )
    c11_t: torch.Tensor = weight * c33 + (1 - weight) * c11
    c13_t: torch.Tensor = weight * c33 + (1 - weight) * c13
    return c11_t, c13_t, c33


def thomsen_to_cij(
    vp: torch.Tensor,
    vs: torch.Tensor,
    rho: torch.Tensor,
    epsilon: torch.Tensor,
    delta: torch.Tensor,
    gamma: torch.Tensor | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor,
]:
    """Converts Thomsen (1986) parameters to VTI stiffnesses.

    Uses the exact (not weak-anisotropy linearised) relations. With the
    symmetry axis as the Voigt "3" direction::

        c33 = rho * vp**2
        c55 = rho * vs**2
        c11 = c33 * (1 + 2 * epsilon)
        c66 = c55 * (1 + 2 * gamma)
        c13 = sqrt(2 * delta * c33 * (c33 - c55) + (c33 - c55)**2) - c55
        buoyancy = 1 / rho

    where ``vp`` and ``vs`` are the P and S wave speeds *along the symmetry
    axis*. The ``c13`` expression inverts Thomsen's exact definition
    ``delta = ((c13 + c55)**2 - (c33 - c55)**2) / (2 c33 (c33 - c55))``,
    taking the positive square-root branch, which corresponds to
    ``c13 + c55 > 0``. This branch holds for virtually all real materials;
    "anomalous" media with ``c13 + c55 < 0`` cannot be represented in Thomsen
    parameters unambiguously and are not supported. The argument of the
    square root is non-negative iff
    ``delta >= -(c33 - c55) / (2 c33)``; more negative ``delta`` values are
    rejected with an error. Cells with ``rho = 0`` (or ``vp = vs = 0``), the
    vacuum convention of the elastic propagators, map to all-zero
    stiffnesses (the square root is masked there so no NaN gradients are
    produced) and to ``buoyancy = 0`` exactly, which is the vacuum sentinel
    the propagators themselves expect.

    The buoyancy (the reciprocal of the density) is returned alongside the
    stiffnesses because it, not ``rho``, is what
    :func:`deepwave.elastic_vti` and
    :func:`deepwave.acoustic_vti` take, so the returned tuple can be passed
    straight to them. It is computed with the same zero-guarded reciprocal as
    :func:`deepwave.vpvsrho_to_lambmubuoyancy`, so a vacuum cell yields
    exactly ``0`` rather than ``inf``.

    The function is differentiable, so gradients with respect to the Thomsen
    parameters may be obtained by chaining autograd through it (inverting in
    Thomsen space).

    Args:
        vp: P-wave speed along the symmetry axis.
        vs: S-wave speed along the symmetry axis.
        rho: Density.
        epsilon: Thomsen's epsilon, ``(c11 - c33) / (2 c33)``.
        delta: Thomsen's delta (exact definition, see above).
        gamma: Thomsen's gamma, ``(c66 - c55) / (2 c55)``. Required to build
            ``c66``, which is only used in 3-D. Optional, default None.

    Returns:
        Tuple[torch.Tensor, ...]: ``(c11, c13, c33, c55, c66, buoyancy)``,
        with ``c66`` set to ``None`` when ``gamma`` is ``None``. In 2-D,
        where ``c66`` does not enter the equations, unpack it into ``_``;
        in 3-D pass it to the propagator's ``c66`` keyword argument.

    Raises:
        DeepwaveValueError: If ``vp``, ``vs`` or ``rho`` contains negative
            values, if ``c33 < c55`` (``vp < vs``) anywhere, or if ``delta``
            is more negative than ``-(c33 - c55) / (2 c33)`` anywhere.

    """
    _validate_float_tensors(
        "thomsen_to_cij",
        (
            ("vp", vp),
            ("vs", vs),
            ("rho", rho),
            ("epsilon", epsilon),
            ("delta", delta),
            *([] if gamma is None else [("gamma", gamma)]),
        ),
    )
    if bool((rho < 0).any()) or bool((vp < 0).any()) or bool((vs < 0).any()):
        raise _DeepwaveValueError(
            "vp, vs, and rho must be non-negative, but their minimum values "
            f"are {float(vp.detach().min())}, {float(vs.detach().min())} and "
            f"{float(rho.detach().min())}. Vacuum cells are represented by "
            "vp = vs = rho = 0, not by negative values."
        )
    # Evaluate rho * vp**2 and rho * vs**2 in float64 before casting back so
    # representable float32 scales (e.g. vp=1e20, rho=1e-20) do not prematurely
    # overflow or underflow intermediate vp**2.
    out_dtype = torch.promote_types(vp.dtype, torch.promote_types(vs.dtype, rho.dtype))
    vp64, vs64, rho64 = (
        vp.to(torch.float64),
        vs.to(torch.float64),
        rho.to(torch.float64),
    )
    c33_64 = rho64 * vp64.square()
    c55_64 = rho64 * vs64.square()
    if bool((c33_64 < c55_64).any()):
        raise _DeepwaveValueError(
            "thomsen_to_cij requires c33 >= c55 (vp >= vs along the symmetry "
            f"axis), but the largest c55 - c33 is "
            f"{float((c55_64 - c33_64).detach().max())}."
        )
    c33 = c33_64.to(out_dtype)
    c55 = c55_64.to(out_dtype)
    if bool(((c33 > 0) & (epsilon < -0.5)).any()):
        raise _DeepwaveValueError(
            "thomsen_to_cij requires epsilon >= -0.5 wherever c33 > 0 so "
            f"c11 = c33 * (1 + 2*epsilon) >= 0, got min epsilon = "
            f"{float(epsilon.detach().min())}."
        )
    if gamma is not None and bool(((c55 > 0) & (gamma < -0.5)).any()):
        raise _DeepwaveValueError(
            "thomsen_to_cij requires gamma >= -0.5 wherever c55 > 0 so "
            f"c66 = c55 * (1 + 2*gamma) >= 0, got min gamma = "
            f"{float(gamma.detach().min())}."
        )
    c11 = c33 * (1 + 2 * epsilon)
    # Normalise by detached c33 before squaring so large representable
    # stiffnesses (e.g. 1e20 in float32) do not overflow (c33 - c55)**2.
    tiny = torch.finfo(c33.dtype).tiny
    c_scale = torch.where(c33 > tiny, c33, torch.ones_like(c33)).detach()
    c33_n = c33 / c_scale
    c55_n = c55 / c_scale
    dc_n = c33_n - c55_n
    arg_n = 2 * delta * c33_n * dc_n + dc_n**2
    if bool((arg_n < 0).any()):
        raise _DeepwaveValueError(
            "The argument of the square root in the exact c13 relation, "
            "2*delta*c33*(c33-c55) + (c33-c55)**2, is negative for at least "
            "one cell. This requires delta >= -(c33-c55)/(2*c33); more "
            "negative delta values do not correspond to a real c13 with "
            "c13 + c55 > 0 and are not supported. The most negative value "
            f"of that argument is {float((arg_n * c_scale**2).min())}."
        )
    c13 = _masked_sqrt(arg_n) * c_scale - c55
    c66 = c55 * (1 + 2 * gamma) if gamma is not None else None
    buoyancy = _engine.reciprocal_vacuum_safe(rho)
    # Keep vacuum consistency when sub-tiny rho maps to buoyancy == 0 in float32.
    active = (buoyancy != 0) | ~torch.isfinite(rho)
    zeros = torch.zeros_like(buoyancy)
    c11 = torch.where(active, c11, zeros)
    c13 = torch.where(active, c13, zeros)
    c33 = torch.where(active, c33, zeros)
    c55 = torch.where(active, c55, zeros)
    if c66 is not None:
        c66 = torch.where(active, c66, zeros)
    for _name, _out in (
        ("c11", c11),
        ("c13", c13),
        ("c33", c33),
        ("c55", c55),
        *([] if c66 is None else [("c66", c66)]),
        ("buoyancy", buoyancy),
    ):
        if not bool(torch.isfinite(_out).all()):
            raise _DeepwaveValueError(
                f"thomsen_to_cij: output {_name} overflowed to a non-finite "
                f"value in {_out.dtype}; use float64 or rescale inputs."
            )
    return c11, c13, c33, c55, c66, buoyancy


def cij_to_thomsen(
    c11: torch.Tensor,
    c13: torch.Tensor,
    c33: torch.Tensor,
    c55: torch.Tensor,
    c66: torch.Tensor | None,
    buoyancy: torch.Tensor,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
]:
    """Converts VTI stiffnesses to Thomsen (1986) parameters.

    The exact inverse of :func:`deepwave.anisotropy.thomsen_to_cij` (not the
    weak-anisotropy linearised approximation). With the symmetry axis as the Voigt "3"
    direction, this inverts the relations documented in
    :func:`deepwave.anisotropy.thomsen_to_cij`::

        rho = 1 / buoyancy
        vp = sqrt(c33 * buoyancy)
        vs = sqrt(c55 * buoyancy)
        epsilon = (c11 - c33) / (2 * c33)
        delta = ((c13 + c55)**2 - (c33 - c55)**2) / (2 * c33 * (c33 - c55))
        gamma = (c66 - c55) / (2 * c55)

    The arguments are in the order :func:`deepwave.anisotropy.thomsen_to_cij` returns
    them, and the return values are in the order
    :func:`deepwave.anisotropy.thomsen_to_cij` takes them, so the two compose directly
    in both directions:
    ``cij_to_thomsen(*thomsen_to_cij(vp, vs, rho, epsilon, delta, gamma))``
    round-trips to the inputs (to floating-point precision) whenever
    ``vp > vs`` (so ``c33 != c55`` and ``delta`` is not degenerate) and
    ``rho > 0``, and ``thomsen_to_cij(*cij_to_thomsen(...))`` likewise
    returns the stiffnesses it was given. Note that this function takes
    ``buoyancy``, not ``rho``: that is what the propagators use, and what
    :func:`deepwave.anisotropy.thomsen_to_cij` now returns.

    A vacuum cell (``buoyancy == 0``, equivalently ``rho == 0``, the vacuum
    convention of the elastic propagators) has no recoverable Thomsen
    parameters at all: :func:`deepwave.anisotropy.thomsen_to_cij` maps every such cell
    to all-zero stiffnesses whatever its ``vp``/``vs``/``epsilon``/``delta``/
    ``gamma`` were. It is mapped here to ``vp = vs = rho = epsilon = delta =
    gamma = 0``, which is the canonical vacuum representative: feeding it
    back to :func:`deepwave.anisotropy.thomsen_to_cij` reproduces exactly the all-zero
    stiffnesses and ``buoyancy = 0`` it came from. The masking also keeps the
    gradients there finite.

    A fluid cell (``c55 == 0`` with ``c66 == 0``) has no shear wave, so
    ``gamma`` is mapped cleanly to ``0`` with finite zero gradients (while
    ``c55 == 0`` with ``c66 > 0`` raises :exc:`deepwave.DeepwaveValueError`).
    Likewise, an isotropic limit ``c33 == c55`` with ``c13 == -c55`` (as
    produced by :func:`thomsen_to_cij` when ``vp == vs``) maps ``delta`` to
    ``0`` with finite zero gradients, whereas ``c33 == c55`` with
    ``c13 != -c55`` or ``c33 < c55`` raises :exc:`deepwave.DeepwaveValueError`.

    Args:
        c11: The c11 stiffness.
        c13: The c13 stiffness.
        c33: The c33 stiffness.
        c55: The c55 stiffness (shear modulus along the symmetry axis).
        c66: The c66 stiffness (horizontal-plane shear modulus), or ``None``
            if it is not available (in 2-D it does not enter the equations).
            ``gamma`` is then ``None`` too.
        buoyancy: The reciprocal of density, as the propagators take it.

    Returns:
        Tuple[torch.Tensor, ...]: ``(vp, vs, rho, epsilon, delta, gamma)``,
        with ``gamma`` set to ``None`` when ``c66`` is ``None``.

    Raises:
        DeepwaveValueError: If ``buoyancy`` contains negative values.

    """
    _validate_float_tensors(
        "cij_to_thomsen",
        (
            ("c11", c11),
            ("c13", c13),
            ("c33", c33),
            ("c55", c55),
            *([] if c66 is None else [("c66", c66)]),
            ("buoyancy", buoyancy),
        ),
    )
    if bool((buoyancy < 0).any()):
        raise _DeepwaveValueError(
            "buoyancy must be non-negative, but its minimum value is "
            f"{float(buoyancy.detach().min())}. Vacuum cells are represented by "
            "buoyancy = 0, not by a negative value."
        )
    if bool((c11 < 0).any()) or bool((c33 < 0).any()) or bool((c55 < 0).any()):
        raise _DeepwaveValueError(
            "cij_to_thomsen requires c11 >= 0, c33 >= 0, and c55 >= 0, but "
            f"their minimum values are {float(c11.detach().min())}, "
            f"{float(c33.detach().min())}, and {float(c55.detach().min())}."
        )
    if c66 is not None and bool((c66 < 0).any()):
        raise _DeepwaveValueError(
            "cij_to_thomsen requires c66 >= 0, but its minimum value is "
            f"{float(c66.detach().min())}."
        )
    rho = _engine.reciprocal_vacuum_safe(buoyancy)
    solid = rho > 0
    if bool((solid & (c33 == 0)).any()):
        raise _DeepwaveValueError(
            "cij_to_thomsen requires c33 > 0 wherever buoyancy > 0 (vacuum "
            "cells must set buoyancy = 0)."
        )
    if bool((solid & (c33 < c55)).any()):
        raise _DeepwaveValueError(
            "cij_to_thomsen requires c33 >= c55 (vp >= vs along the symmetry "
            f"axis), but the largest c55 - c33 is {float((c55 - c33).max())}."
        )
    if bool((solid & (c33 == c55) & ((c13 + c55) != 0)).any()):
        raise _DeepwaveValueError(
            "cij_to_thomsen: delta is undefined where c33 == c55 and c13 != -c55."
        )
    if c66 is not None and bool((solid & (c55 == 0) & (c66 > 0)).any()):
        raise _DeepwaveValueError(
            "cij_to_thomsen: gamma is infinite where c55 == 0 and c66 > 0."
        )

    def _mask_vacuum(v: torch.Tensor) -> torch.Tensor:
        return torch.where(solid, v, torch.zeros_like(v))

    def _safe(d: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        m = solid if mask is None else mask
        return torch.where(m, d, torch.ones_like(d))

    # Promote c33 * buoyancy and c55 * buoyancy to float64 before sqrt so
    # representable extreme float32 scales (e.g. 1e-25 or 1e20) neither
    # underflow to 0 nor overflow to inf. Mask vacuum before sqrt for safe grads.
    out_dtype = torch.promote_types(c33.dtype, buoyancy.dtype)
    b64 = torch.where(
        solid,
        buoyancy.to(torch.float64),
        torch.zeros_like(buoyancy, dtype=torch.float64),
    )
    vp = _masked_sqrt(c33.to(torch.float64) * b64).to(out_dtype)
    vs = _masked_sqrt(c55.to(torch.float64) * b64).to(out_dtype)
    c33_safe = _safe(c33)
    epsilon = _mask_vacuum((c11 - c33) / (2 * c33_safe))
    # Normalise stiffnesses by detached c33 before squaring so representable
    # large moduli (e.g. 1e20 in float32) never overflow (c13 + c55)**2.
    c_scale = c33_safe.detach()
    c13_n = c13 / c_scale
    c55_n = c55 / c_scale
    c33_n = c33 / c_scale
    dc_n = c33_n - c55_n
    has_dc = solid & (c33 > c55)
    delta_raw = ((c13_n + c55_n) ** 2 - dc_n**2) / (
        2 * _safe(c33_n, has_dc) * _safe(dc_n, has_dc)
    )
    delta = torch.where(has_dc, delta_raw, torch.zeros_like(delta_raw))
    if c66 is not None:
        has_shear = solid & (c55 > 0)
        gamma_raw = (c66 - c55) / (2 * _safe(c55, has_shear))
        gamma: torch.Tensor | None = torch.where(
            has_shear, gamma_raw, torch.zeros_like(gamma_raw)
        )
    else:
        gamma = None
    return vp, vs, rho, epsilon, delta, gamma


def alkhalifah_to_thomsen(
    vp: torch.Tensor,
    vnmo: torch.Tensor,
    eta: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Converts Alkhalifah-Tsvankin (1995) parameters to Thomsen (1986) epsilon/delta.

    P-wave surface seismic data alone cannot resolve the full Thomsen
    parameter set: time processing (NMO, DMO, time migration) in a VTI
    medium is controlled only by the *P-wave NMO velocity* and the
    *anellipticity* parameter ``eta``, not by ``epsilon``/``delta``
    individually (Alkhalifah and Tsvankin, "Velocity analysis for
    transversely isotropic media", *Geophysics* **60**, 1995, 1550-1566).
    This helper converts that P-wave-derivable parameterisation back to
    Thomsen's ``epsilon``/``delta`` using the exact relations::

        delta = (vnmo**2 / vp**2 - 1) / 2
        epsilon = eta * (1 + 2 * delta) + delta

    which invert Alkhalifah and Tsvankin's defining pair ``vnmo = vp *
    sqrt(1 + 2*delta)`` and ``eta = (epsilon - delta) / (1 + 2*delta)``.

    The function is plain differentiable PyTorch arithmetic (no in-place
    ops), so gradients with respect to ``vp``/``vnmo``/``eta`` may be
    obtained by chaining autograd through it -- e.g. inverting directly in
    Alkhalifah-Tsvankin parameter space, then continuing the chain through
    :func:`deepwave.anisotropy.thomsen_to_cij` to build a VTI stiffness model (see that
    function, and :func:`deepwave.elastic_vti`/:func:`deepwave.acoustic_vti`
    for the propagators that consume the resulting Cij).

    Args:
        vp: P-wave velocity along the symmetry axis (the vertical P-wave
            velocity).
        vnmo: The short-spread P-wave normal-moveout (NMO) velocity, the
            quantity conventional velocity analysis of surface seismic data
            actually estimates.
        eta: Alkhalifah and Tsvankin's anellipticity parameter, which
            controls P-wave time processing beyond the NMO velocity (dip
            moveout, time migration); zero for elliptical anisotropy
            (``epsilon == delta``).

    Returns:
        Tuple[torch.Tensor, torch.Tensor]: ``(epsilon, delta)``, Thomsen's
        parameters, suitable as input to :func:`deepwave.anisotropy.thomsen_to_cij`
        (with a chosen ``vs``, since shear information is not recoverable from
        P-wave-only ``vnmo``/``eta``).

    """
    _validate_float_tensors(
        "alkhalifah_to_thomsen", (("vp", vp), ("vnmo", vnmo), ("eta", eta))
    )
    if bool((vp < 0).any()) or bool((vnmo < 0).any()):
        raise _DeepwaveValueError(
            "alkhalifah_to_thomsen requires vp >= 0 and vnmo >= 0."
        )
    vacuum = vp == 0
    if bool((vacuum & (vnmo > 0)).any()):
        raise _DeepwaveValueError(
            "alkhalifah_to_thomsen requires vnmo == 0 wherever vp == 0 (vacuum "
            "cells cannot carry a positive NMO velocity)."
        )
    if bool(((~vacuum) & (vnmo == 0)).any()):
        raise _DeepwaveValueError(
            "alkhalifah_to_thomsen requires vnmo > 0 wherever vp > 0 (vnmo == 0 "
            "implies delta == -0.5)."
        )
    if bool(((~vacuum) & (eta < -0.5)).any()):
        raise _DeepwaveValueError(
            "alkhalifah_to_thomsen requires eta >= -0.5 wherever vp > 0 so "
            f"1 + 2*epsilon >= 0, got min eta = {float(eta.detach().min())}."
        )
    vp_safe = torch.where(vacuum, torch.ones_like(vp), vp)
    # Divide vnmo / vp before squaring so large/small wave speeds do not
    # overflow/underflow float32.
    ratio = vnmo / vp_safe
    delta = torch.where(vacuum, torch.zeros_like(vp), (ratio * ratio - 1) / 2)
    epsilon = torch.where(vacuum, torch.zeros_like(vp), eta * (1 + 2 * delta) + delta)
    return epsilon, delta


def thomsen_to_alkhalifah(
    vp: torch.Tensor,
    epsilon: torch.Tensor,
    delta: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Converts Thomsen (1986) epsilon/delta to Alkhalifah-Tsvankin (1995) parameters.

    The exact inverse of :func:`alkhalifah_to_thomsen`, using Alkhalifah and
    Tsvankin's defining pair directly::

        vnmo = vp * sqrt(1 + 2 * delta)
        eta = (epsilon - delta) / (1 + 2 * delta)

    so ``alkhalifah_to_thomsen(vp, *thomsen_to_alkhalifah(vp, epsilon,
    delta))`` returns ``(epsilon, delta)`` and ``thomsen_to_alkhalifah(vp,
    *alkhalifah_to_thomsen(vp, vnmo, eta))`` returns ``(vnmo, eta)``, both to
    floating-point precision. It is the conversion to use when a model is
    held in Thomsen parameters but the *P-wave-derivable* quantities are
    wanted -- to compare with, or initialise from, a conventional
    NMO-velocity/anellipticity model, or to invert in the parameterisation
    that surface P-wave data actually constrains (see
    :func:`alkhalifah_to_thomsen` for why that is the NMO velocity and
    ``eta``, not ``epsilon`` and ``delta`` individually).

    The function is plain differentiable PyTorch arithmetic (no in-place
    ops), so gradients with respect to ``vp``/``epsilon``/``delta`` may be
    obtained by chaining autograd through it.

    Args:
        vp: P-wave velocity along the symmetry axis (the vertical P-wave
            velocity).
        epsilon: Thomsen's epsilon, ``(c11 - c33) / (2 c33)``.
        delta: Thomsen's delta (exact definition, see
            :func:`deepwave.anisotropy.thomsen_to_cij`). Must be greater than ``-0.5``
            everywhere, since ``1 + 2 delta`` is the squared ratio of the NMO
            to the vertical velocity.

    Returns:
        Tuple[torch.Tensor, torch.Tensor]: ``(vnmo, eta)``, the short-spread
        P-wave normal-moveout velocity and the anellipticity parameter,
        suitable as input to :func:`alkhalifah_to_thomsen`.

    Raises:
        DeepwaveValueError: If ``delta <= -0.5`` anywhere, which would make
            ``1 + 2*delta`` non-positive and ``vnmo`` imaginary.

    References:
        T. Alkhalifah, I. Tsvankin, "Velocity analysis for transversely
        isotropic media," Geophysics, vol. 60, no. 5, 1995.

    """
    _validate_float_tensors(
        "thomsen_to_alkhalifah", (("vp", vp), ("epsilon", epsilon), ("delta", delta))
    )
    if bool((vp < 0).any()):
        raise _DeepwaveValueError("thomsen_to_alkhalifah requires vp >= 0.")
    moveout = 1 + 2 * delta
    if bool((moveout <= 0).any()):
        raise _DeepwaveValueError(
            "thomsen_to_alkhalifah requires delta > -0.5, so that "
            "1 + 2*delta (the squared ratio of the NMO to the vertical "
            "velocity) is positive, but the minimum value of delta is "
            f"{float(delta.detach().min())}."
        )
    return vp * torch.sqrt(moveout), (epsilon - delta) / moveout
