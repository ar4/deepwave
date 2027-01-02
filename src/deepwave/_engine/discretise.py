"""CFL discretisation, resampling, PML profile parameters, and boundary codes."""

import math
from collections import abc
from typing import TYPE_CHECKING, Any, Union, cast

import torch
import torch.fft

from deepwave._engine.validation import (
    IGNORE_LOCATION,
    _already_warned_once,
    _base_level_dispatch,
    _float_value,
    _fmt_3sf,
    _int_value,
    _is_bool,
    _iterable_values,
    _round_3sf,
    _torch_is_compiling,
    _validate_unit_fraction,
    _warn_once_per_cause,
    check_strict_float,
    irfft_grad_safe,
    is_finite_float,
    product_ratio_parts,
    reject_model_as_grid_spacing,
    unwrap_functorch,
    values_readable,
)
from deepwave._exceptions import (
    DeepwaveNotImplementedError,
    DeepwaveRuntimeError,
    DeepwaveTypeError,
    DeepwaveValueError,
    MigrationWarning,
    PmlFreqInferenceWarning,
    ZeroWidthFaceWarning,
    warn_at_user_call,
)
from deepwave.types import Accuracy

if TYPE_CHECKING:
    import deepwave

BC_PML = 0
BC_FREE = 1
BC_RIGID = 2
BC_PERIODIC = 3

_BOUNDARY_NAME_TO_CODE = {
    "pml": BC_PML,
    "free": BC_FREE,
    "rigid": BC_RIGID,
    "periodic": BC_PERIODIC,
}
_BOUNDARY_CODE_TO_NAME = {v: k for k, v in _BOUNDARY_NAME_TO_CODE.items()}
_boundary_faces_unchecked = False

_UNAVAILABLE_BOUNDARY_FACES: dict[str, dict[str, str]] = {
    "scalar": {},
    "scalar_born": {},
    "acoustic": {"free": "high", "periodic": "all"},
    "acoustic_born": {"free": "high", "periodic": "all"},
    "viscoacoustic": {"free": "high", "periodic": "all"},
    "acoustic_vti": {"free": "all", "periodic": "all"},
    "elastic": {"free": "all", "rigid": "high", "periodic": "all"},
    "elastic_vti": {"free": "all", "rigid": "high", "periodic": "all"},
    "elastic_born": {"free": "all", "rigid": "high", "periodic": "all"},
    "viscoelastic": {"free": "all", "rigid": "high", "periodic": "all"},
}

_ELASTIC_RIGID_CAVEAT = (
    " Note that boundary='rigid' is not quite this condition: it is no-slip, "
    "clamping the tangential velocity too (measured -0.991 to -1.000 on it), "
    "whereas a bare zero-width face leaves it free. Use 'rigid' if you want a "
    "genuinely clamped wall; there is no named condition for the frictionless one."
)

_BARE_ZERO_WIDTH_CONDITION: dict[str, tuple[str, str, str, str]] = {
    "scalar": (
        "a free surface",
        "the wavefield reflects with inverted polarity, measured reflection "
        "coefficient -1.000 to -1.004",
        "free",
        "",
    ),
    "scalar_born": (
        "a free surface",
        "the wavefield reflects with inverted polarity, measured reflection "
        "coefficient -1.000 to -1.004 on both the background and the "
        "scattered wavefield",
        "free",
        "",
    ),
    "acoustic": (
        "a rigid surface for pressure",
        "pressure reflects with the same polarity, measured reflection "
        "coefficient +1.000",
        "rigid",
        "",
    ),
    "acoustic_born": (
        "a rigid surface for pressure",
        "pressure reflects with the same polarity, measured reflection "
        "coefficient +1.000 to +1.006",
        "rigid",
        "",
    ),
    "acoustic_vti": (
        "a rigid surface for pressure",
        "the stresses reflect with the same polarity, measured reflection "
        "coefficient +1.000 on both axes",
        "rigid",
        "",
    ),
    "viscoacoustic": (
        "a rigid surface for pressure",
        "pressure reflects with the same polarity, measured reflection "
        "coefficient +0.998 to +0.999 (the deficit is Q attenuation over the "
        "reflected path, not boundary error)",
        "rigid",
        "",
    ),
    "elastic": (
        "a frictionless rigid wall",
        "the normal stress reflects with the same polarity, measured "
        "reflection coefficient +1.000; the normal velocity is clamped "
        "(measured -1.000) but the tangential velocity is left free "
        "(measured +1.000)",
        "rigid",
        _ELASTIC_RIGID_CAVEAT,
    ),
    "elastic_born": (
        "a frictionless rigid wall",
        "the normal stress reflects with the same polarity, measured "
        "reflection coefficient +1.000 to +1.003; the normal velocity is "
        "clamped but the tangential velocity is left free",
        "rigid",
        _ELASTIC_RIGID_CAVEAT,
    ),
    "elastic_vti": (
        "a frictionless rigid wall",
        "the normal stress reflects with the same polarity, measured "
        "reflection coefficient +1.000 on both axes; the normal velocity is "
        "clamped but the tangential velocity is left free",
        "rigid",
        _ELASTIC_RIGID_CAVEAT,
    ),
    "viscoelastic": (
        "a frictionless rigid wall",
        "the normal stress reflects with the same polarity, measured "
        "reflection coefficient +0.998 (attenuated by Q along the reflected "
        "path); the normal velocity is clamped but the tangential velocity "
        "is left free",
        "rigid",
        _ELASTIC_RIGID_CAVEAT,
    ),
}

_PML_FREQ_MIN_PEAK_BIN = 64
_PML_FREQ_MAX_FFT_LENGTH = 1 << 18
_PML_FREQ_MAX_FFT_ELEMENTS = 1 << 22
_PML_FREQ_LEGACY_DEFAULT = 25.0
_PML_FREQ_FROM_SPECTRUM = "the peak of the source amplitudes' energy spectrum"
_PML_FREQ_FROM_NO_SOURCES = (
    "a fifth of the Nyquist frequency (0.5 / dt / 5), because this call has no "
    "source amplitudes to infer a dominant frequency from"
)
_PML_FREQ_FROM_DEFAULT = (
    "a fifth of the Nyquist frequency (0.5 / dt / 5), because no dominant "
    "frequency could be inferred from the source amplitudes"
)
_PML_FREQ_FROM_ZERO_DT = "the zero-time-step limit"

_DEFAULT_COURANT_NUMBER = 0.6
_CRITICAL_COURANT_REGULAR = {
    2: 1.0,
    4: 0.8660254037844386,
    6: 0.8134892168024669,
    8: 0.7843687748745656,
}
_CRITICAL_COURANT_STAGGERED = {
    2: 1.0,
    4: 0.8571428571428571,
    6: 0.8053691275167785,
    8: 0.7774178620857286,
}


def _parse_float_seq(value: Any, repeat: int, err_msg: str) -> list[float]:
    if _is_bool(value) or isinstance(value, (str, bytes)):
        raise DeepwaveTypeError(err_msg)
    if isinstance(value, torch.Tensor):
        if value.dtype is torch.bool or value.is_complex():
            raise DeepwaveTypeError(err_msg)
        if value.ndim == 0:
            try:
                return [_float_value(value)] * repeat
            except (TypeError, ValueError, OverflowError) as e:
                raise DeepwaveTypeError(err_msg) from e
        if value.ndim == 1:
            try:
                return [_float_value(v) for v in value]
            except (TypeError, ValueError, OverflowError) as e:
                raise DeepwaveTypeError(err_msg) from e
        raise DeepwaveTypeError(err_msg)
    if isinstance(value, (list, tuple)):
        if any(_is_bool(v) or isinstance(v, (str, bytes)) for v in value):
            raise DeepwaveTypeError(err_msg)
        try:
            return [_float_value(v) for v in value]
        except (TypeError, ValueError, OverflowError) as e:
            raise DeepwaveTypeError(err_msg) from e
    try:
        return [_float_value(value)] * repeat
    except (TypeError, ValueError, OverflowError):
        try:
            vals = list(_iterable_values(value))
            if any(_is_bool(v) or isinstance(v, (str, bytes)) for v in vals):
                raise DeepwaveTypeError(err_msg)
            return [_float_value(v) for v in vals]
        except (TypeError, ValueError, OverflowError) as e:
            raise DeepwaveTypeError(err_msg) from e


def downsample_and_movedim(
    receiver_amplitudes: torch.Tensor,
    step_ratio: int,
    freq_taper_frac: float = 0.0,
    time_pad_frac: float = 0.0,
    time_taper: bool = False,
    shift: float = 0.0,
) -> torch.Tensor:
    """Downsample receiver data and move the time dimension to the last axis.

    This is a convenience function that combines the downsampling of
    receiver data (if `step_ratio` > 1) with moving the time dimension
    to be the last dimension, which is the format expected by the user.

    Args:
        receiver_amplitudes: A torch.Tensor containing the receiver amplitudes.
        step_ratio: The integer factor by which to downsample.
        freq_taper_frac: The fraction of the end of the frequency spectrum
            to taper.
        time_pad_frac: The fraction of the time axis to pad with zeros.
        time_taper: Whether to apply a Hann window in time.
        shift: The amount to shift the data in time before downsampling.

    Returns:
        The processed receiver amplitudes.

    """
    out = torch.movedim(receiver_amplitudes, 0, -1)
    if out.numel() > 0:
        return downsample(
            out,
            step_ratio,
            freq_taper_frac=freq_taper_frac,
            time_pad_frac=time_pad_frac,
            time_taper=time_taper,
            shift=shift,
        )
    return out[..., ::step_ratio] if (out.ndim == 3 and step_ratio > 1) else out


def set_grid_spacing(
    grid_spacing: float | abc.Sequence[float],
    ndims: int,
    propagator_name: str | None = None,
) -> list[float]:
    """Ensures grid_spacing is a sequence of length ndims.

    Args:
        grid_spacing: The spacing between grid points in each dimension.
            Can be a single float (for isotropic spacing) or a float for
            each dimension (for anisotropic spacing).
        ndims: The number of spatial dimensions.
        propagator_name: The name of the calling propagator, if there is
            one. Used only to make the "a model was passed as the grid
            spacing" message name the call the caller actually wrote.

    Returns:
        A list of floats representing the grid spacing for each dimension.

    Raises:
        DeepwaveTypeError: If `grid_spacing` is a model-sized Tensor.
        TypeError: If `grid_spacing` is not a float or sequence of floats.
        ValueError: If any element of `grid_spacing` is not positive.
        RuntimeError: If the length of `grid_spacing` is not 1 or `ndims`.

    """
    reject_model_as_grid_spacing(grid_spacing, ndims, propagator_name)
    out = _parse_float_seq(
        grid_spacing, ndims, "grid_spacing must be a float or sequence of floats."
    )
    if any(not is_finite_float(s) or s <= 0 for s in out):
        raise DeepwaveValueError("grid_spacing elements must be finite and positive.")
    if len(out) != ndims:
        raise DeepwaveRuntimeError(
            f"grid_spacing must have {ndims} elements, got {len(out)}."
        )
    return out


def set_accuracy(accuracy: int) -> Accuracy:
    """Validates finite difference accuracy.

    Args:
        accuracy: The finite-difference accuracy order (e.g., 2, 4, 6, 8).

    Returns:
        The validated accuracy.

    Raises:
        TypeError: If `accuracy` is not an integer.
        ValueError: If `accuracy` is not one of 2, 4, 6, or 8.

    """
    if _is_bool(accuracy) or not isinstance(accuracy, int):
        raise DeepwaveTypeError("accuracy must be an int.")
    if accuracy not in (2, 4, 6, 8):
        raise DeepwaveValueError(f"accuracy must be 2, 4, 6, or 8, got {accuracy}")
    return cast("Accuracy", accuracy)


def set_pml_width(pml_width: int | abc.Sequence[int], ndims: int) -> list[int]:
    """Ensures pml_width is a sequence of length 2 * ndims.

    Args:
        pml_width: The width of the PML (Perfectly Matched Layer) in grid
            cells. Can be a single integer or a sequence of integers for
            each side of each dimension.
        ndims: The number of spatial dimensions.

    Returns:
        A list of integers representing the PML width for each side of each
        dimension.

    Raises:
        TypeError: If `pml_width` is not an int or sequence of ints.
        ValueError: If any element of `pml_width` is negative.
        RuntimeError: If the length of `pml_width` is not `2 * ndims`.

    """
    err = "pml_width must be an int or sequence of ints."
    if _is_bool(pml_width) or isinstance(pml_width, (str, bytes)):
        raise DeepwaveTypeError(err)
    if isinstance(pml_width, (list, tuple)):
        try:
            raw = list(pml_width)
            if any(
                _is_bool(w)
                or isinstance(w, (str, bytes))
                or _float_value(w) != float(_int_value(w))
                for w in raw
            ):
                raise DeepwaveTypeError(err)
            out = [_int_value(w) for w in raw]
        except (TypeError, ValueError, OverflowError) as e:
            raise DeepwaveTypeError(err) from e
    else:
        try:
            iv = _int_value(pml_width)
            if _float_value(pml_width) != float(iv):
                raise DeepwaveTypeError(err)
            out = [iv] * (2 * ndims)
        except (TypeError, ValueError, OverflowError):
            try:
                raw = list(_iterable_values(pml_width))
                if any(
                    _is_bool(w)
                    or isinstance(w, (str, bytes))
                    or _float_value(w) != float(_int_value(w))
                    for w in raw
                ):
                    raise DeepwaveTypeError(err)
                out = [_int_value(w) for w in raw]
            except (TypeError, ValueError, OverflowError) as e:
                raise DeepwaveTypeError(err) from e
    if any(w < 0 for w in out):
        raise DeepwaveValueError("pml_width must be non-negative.")
    if len(out) != 2 * ndims:
        raise DeepwaveRuntimeError(
            f"Expected pml_width to be of length 1 or {2 * ndims}, got {len(out)}."
        )
    return out


def normalize_boundary(boundary: str | abc.Sequence[str], ndims: int) -> list[str]:
    return [boundary] * (2 * ndims) if isinstance(boundary, str) else list(boundary)


def set_boundary(
    boundary: str | abc.Sequence[str] | None,
    pml_width: abc.Sequence[int],
    ndims: int,
) -> list[int]:
    """Validate the ``boundary`` argument and return per-face integer codes.

    Args:
        boundary: ``None`` (all faces absorbing/PML, the default and
            bit-identical to previous behaviour), a single string applying
            to every face, or a sequence of ``2 * ndims``
            strings from ``{"pml", "free", "rigid", "periodic"}``, in the same
            face order as ``pml_width`` (begin dim 0, end dim 0, begin dim 1,
            ...).
        pml_width: The validated per-face PML widths (length ``2 * ndims``).
        ndims: The number of spatial dimensions.

    Returns:
        A list of ``2 * ndims`` integer face codes (see ``BC_*``). ``None``
        maps to all-``BC_PML``.

    Raises:
        TypeError: If ``boundary`` is not a string or a sequence of strings.
        ValueError: If a name is unrecognised, a ``free``/``rigid``/``periodic``
            face does not have ``pml_width == 0``, or ``periodic`` is not set on
            both faces of a dimension.
        RuntimeError: If the length is not ``2 * ndims``.
    """
    if boundary is None:
        return [BC_PML] * (2 * ndims)
    try:
        names = normalize_boundary(boundary, ndims)
    except TypeError as e:
        raise DeepwaveTypeError(
            "boundary must be None, a string, or a sequence of strings."
        ) from e
    if len(names) != 2 * ndims:
        raise DeepwaveRuntimeError(
            f"Expected boundary to be of length {2 * ndims}, got {len(names)}."
        )
    codes: list[int] = []
    for name in names:
        if not isinstance(name, str) or name not in _BOUNDARY_NAME_TO_CODE:
            raise DeepwaveValueError(
                f"Each boundary entry must be one of {sorted(_BOUNDARY_NAME_TO_CODE)}, "
                f"got {name!r}."
            )
        codes.append(_BOUNDARY_NAME_TO_CODE[name])
    for face, code in enumerate(codes):
        if code != BC_PML and pml_width[face] != 0:
            raise DeepwaveValueError(
                f"Face {face} has boundary {names[face]!r}, which requires "
                f"pml_width == 0 on that face, but got pml_width {pml_width[face]}."
            )
    for dim in range(ndims):
        if (codes[2 * dim] == BC_PERIODIC) != (codes[2 * dim + 1] == BC_PERIODIC):
            raise DeepwaveValueError(
                f"'periodic' must be set on both faces of dimension {dim}; "
                f"got {names[2 * dim]!r} and {names[2 * dim + 1]!r}."
            )
    return codes


def check_boundary_supported(
    boundary_codes: abc.Sequence[int], accuracy: int, ndims: int, propagator: str
) -> None:
    """Rejects a ``boundary`` face this propagator does not offer.

    Called by every propagator immediately after :func:`set_boundary`, so the
    refusal happens while the arguments are being validated, before anything
    is computed, on every backend and through the Module form alike.

    The faces refused are listed in :data:`_UNAVAILABLE_BOUNDARY_FACES`, whose
    comment says what they have in common: the guard-ring fill that implements
    them does not conserve a discrete energy, so the solution can grow without
    bound. Offering a face that has no bound is worse than not offering it,
    and re-offering one later is an additive change, so they are refused
    rather than documented as unreliable.

    Args:
        boundary_codes: The per-face ``BC_*`` codes from :func:`set_boundary`,
            in its interleaved face order (``[d0_lo, d0_hi, d1_lo, ...]``).
        accuracy: The spatial accuracy order of the call.
        ndims: The number of spatial dimensions.
        propagator: The propagator's name, for the message.

    Raises:
        DeepwaveNotImplementedError: If a face is not offered. The message
            names the face, says why it is not offered, and gives the
            alternative.

    """
    del ndims
    if _boundary_faces_unchecked:
        return
    unavailable = _UNAVAILABLE_BOUNDARY_FACES[propagator]
    for face, code in enumerate(boundary_codes):
        name = _BOUNDARY_CODE_TO_NAME[code]
        extent = unavailable.get(name)
        if extent is None:
            continue
        dim, high = face // 2, face % 2 == 1
        if extent == "high" and not (high and accuracy >= 4):
            continue
        place = f"face {face}, the {'end' if high else 'beginning'} of dimension {dim}"
        reason = (
            f"{propagator}: boundary {name!r} is not available on this "
            f"propagator ({place}): its guard-ring fill does not conserve a "
            "discrete energy, so the solution can grow without bound."
        )
        if name == "periodic":
            remedy = (
                "There is no periodic face on this propagator; 'scalar' and "
                "'scalar_born' accept 'periodic'."
            )
        elif extent == "high":
            remedy = (
                f"Put the face at the beginning of dimension {dim} instead "
                "(flip the model along that axis), where it does conserve, "
                "or use accuracy=2."
            )
        else:
            remedy = (
                "Model a free surface with a vacuum layer instead -- zero "
                "velocities and density, and so zero stiffnesses and zero "
                "buoyancy, in the cells above the surface, with pml_width 0 "
                "on that face -- as described under 'Free surface in the "
                "elastic propagator' in the boundary conditions documentation."
            )
        raise DeepwaveNotImplementedError(f"{reason} {remedy}")


def face_description(face: int) -> str:
    """Return a readable face label such as ``'the beginning of dimension 0'``."""
    return f"the {'end' if face % 2 else 'beginning'} of dimension {face // 2}"


def warn_bare_zero_width_face(
    boundary: str | abc.Sequence[str] | None,
    pml_width: abc.Sequence[int],
    ndims: int,
    propagator: str,
    stacklevel: int = 3,
    *,
    vacuum_faces: abc.Sequence[bool] | None = None,
) -> None:
    """Warns that a zero-width PML face is silently a reflecting boundary.

    A face whose ``pml_width`` is zero does not absorb. It becomes a
    reflecting boundary whose type depends on the propagator and the field
    component, and it is an *approximate* one: because the face is
    internally still ``BC_PML``, no guard-ring fill ever runs on it, so it
    gets the accidental all-zero exterior rather than the exact odd/even
    image that ``boundary="free"``/``"rigid"`` install. The output is
    unaffected by this warning -- it is the same call, with a message.

    **Which faces warn.** For each face, this warns when::

        pml_width[face] == 0 and (boundary is None or boundary[face] == "pml")

    against the *normalised* ``boundary`` (see :func:`normalize_boundary`),
    so all three spellings of the same call warn identically: ``boundary``
    omitted, the single string ``"pml"``, and the per-face
    ``["pml"] * 2 * ndims``. ``"pml"`` is the spelled-out default, so
    spelling it out cannot change what a call does -- including what it
    says. A face explicitly named ``"free"``, ``"rigid"`` or ``"periodic"``
    never warns -- the user has said what they meant, and such a face cannot
    have a non-zero width anyway (:func:`set_boundary` enforces that). A
    face named ``"pml"`` with width 0 **does** warn: naming it ``"pml"``
    says it absorbs, and it does not.

    Emitted at most once per process per ``(propagator, face)``, guarded by
    :func:`_warn_once_per_cause` rather than by Python's warning filters,
    because an FWI loop would otherwise emit one per iteration. That also
    means ``warnings.simplefilter("always")`` will not make it repeat; the
    set is the suppression mechanism. To silence it, either name the
    condition with ``boundary=`` (the point of the warning) or filter on its
    category::

        warnings.filterwarnings(
            "ignore", category=deepwave.ZeroWidthFaceWarning
        )

    Not folded into :func:`set_boundary`, which does not know which
    propagator it is serving and so could not name the condition that
    propagator actually produces.

    Args:
        boundary: The user's ``boundary`` argument, before resolution --
            ``None``, or the sequence of names. Needed *unresolved*, because
            the resolved codes cannot distinguish "the user wrote 'pml'"
            from "the user wrote nothing".
        pml_width: The per-face PML width, as resolved by
            :func:`set_pml_width`.
        ndims: The number of spatial dimensions.
        propagator: The calling propagator's name; selects the row of
            ``_BARE_ZERO_WIDTH_CONDITION`` and appears in the message.
        vacuum_faces: Optional length-``2 * ndims`` boolean sequence marking
            faces covered by an explicit vacuum layer (which intentionally
            model a free surface without a ``boundary="free"`` tag).
        stacklevel: The stack level to fall back on if every frame above
            this one belongs to Deepwave or PyTorch. The default of 3 matches
            the intended chain (user code -> the propagator's public function
            -> this function).

    """
    condition, coeff, suggested_name, caveat = _BARE_ZERO_WIDTH_CONDITION[propagator]
    if boundary is not None:
        boundary = normalize_boundary(boundary, ndims)
    for face in range(2 * ndims):
        if pml_width[face] != 0:
            continue
        if boundary is not None and boundary[face] != "pml":
            continue
        if vacuum_faces is not None and vacuum_faces[face]:
            continue
        suggested = [suggested_name if o == face else "pml" for o in range(2 * ndims)]
        exactness = (
            "which also uses the exact image rather than this approximate "
            "one, and silences this message"
            if not caveat
            else "which silences this message"
        )
        _warn_once_per_cause(
            f"bare-zero-width-face:{propagator}:{face}",
            f"deepwave: zero-width PML face on {face_description(face)} of "
            f"{propagator} is not absorbing -- it is {condition} "
            f"({coeff}). This is implied by pml_width={list(pml_width)!r} "
            f"alone; nothing in the call says so. Pass boundary={suggested!r} "
            f"to state a condition explicitly ({exactness}).{caveat} Or pass "
            f"deepwave.boundaries({ndims}, "
            f"dim{face // 2}_{'end' if face % 2 else 'begin'}={suggested_name!r}) "
            "to build a matching (boundary, pml_width) pair. If you meant the "
            "face to absorb, give it a non-zero pml_width. Silence this warning "
            'with: warnings.filterwarnings("ignore", '
            "category=deepwave.ZeroWidthFaceWarning).",
            ZeroWidthFaceWarning,
            stacklevel,
        )


def boundaries(
    ndim: int,
    *,
    default: str = "pml",
    width: int | abc.Sequence[int] = 20,
    top: str | None = None,
    dim0_begin: str | None = None,
    dim0_end: str | None = None,
    dim1_begin: str | None = None,
    dim1_end: str | None = None,
    dim2_begin: str | None = None,
    dim2_end: str | None = None,
) -> tuple[list[str], list[int]]:
    """Builds a matching ``(boundary, pml_width)`` pair.

    The two arguments have to agree -- a named boundary face must have
    ``pml_width`` 0, and a zero-width face that is *not* named is an
    implicit reflector (see :ref:`bare-zero-width-face`). Building them
    together makes it impossible to get that wrong::

        boundary, pml_width = deepwave.boundaries(2, top="free")
        out = deepwave.scalar(
            v, dx, dt, ..., boundary=boundary, pml_width=pml_width
        )

    In 3-D, and with a per-face width::

        boundary, pml_width = deepwave.boundaries(
            3, top="free", width=[0, 20, 20, 20, 20, 20]
        )

    Faces are named by axis, in the same order and with the same words the
    ``pml_width`` argument uses:

    - beginning of first (slowest) dimension -- ``dim0_begin``
    - end of first dimension -- ``dim0_end``
    - beginning of second dimension -- ``dim1_begin``
    - end of second dimension -- ``dim1_end``
    - ...

    ``top`` is an alias for ``dim0_begin``, provided because the beginning
    of dimension 0 is conventionally the free surface in seismic models;
    Deepwave itself gives no axis a physical meaning, so use
    ``dim0_begin``...``dim2_end`` if your model is oriented differently.
    There are deliberately no ``bottom``/``left``/``right``/``front``/
    ``back`` spellings: they cannot be defined without inventing a
    handedness convention that the rest of the library refuses to fix (see
    :doc:`/units`).

    Args:
        ndim: The number of spatial dimensions: 1, 2 or 3.
        default: The condition for every face not named by a keyword. One of
            ``"pml"`` (the default), ``"free"``, ``"rigid"``, ``"periodic"``.
        width: The PML width in cells, applied **only to** ``"pml"`` faces:
            a single non-negative int, or a sequence of ``2 * ndim`` of them.
            Every non-``"pml"`` face gets width 0 automatically, which is
            what keeps the two returned lists consistent.
        top: An alias for ``dim0_begin``. Giving both raises.
        dim0_begin: The condition for the beginning of dimension 0.
        dim0_end: The condition for the end of dimension 0.
        dim1_begin: The condition for the beginning of dimension 1.
        dim1_end: The condition for the end of dimension 1.
        dim2_begin: The condition for the beginning of dimension 2.
        dim2_end: The condition for the end of dimension 2.

    Returns:
        ``(boundary, pml_width)``: a list of ``2 * ndim`` condition names and
        a list of ``2 * ndim`` widths, ready to pass straight to any
        propagator's ``boundary=`` and ``pml_width=`` arguments. This helper
        does not know which propagator the pair is for, so it builds any
        combination of names; a propagator that does not accept one of them
        (see :ref:`boundary-faces-accepted`) raises when it is given the pair.

    Raises:
        DeepwaveValueError: If ``ndim`` is not 1, 2 or 3; if a ``dim{k}_*``
            keyword is given for a ``k`` that ``ndim`` does not have; if both
            ``top`` and ``dim0_begin`` are given; if a condition name is not
            recognised; if ``width`` is negative or the wrong length; or if a
            ``"pml"`` face would end up with width 0, which is the implicit
            reflector this helper exists to replace.

    Stability: provisional (see :doc:`/stability`).

    """
    if isinstance(ndim, bool) or not isinstance(ndim, int) or ndim not in (1, 2, 3):
        raise DeepwaveValueError(
            f"deepwave.boundaries' ndim must be 1, 2 or 3, but got {ndim!r}."
        )
    per_face = [
        (dim0_begin, "dim0_begin"),
        (dim0_end, "dim0_end"),
        (dim1_begin, "dim1_begin"),
        (dim1_end, "dim1_end"),
        (dim2_begin, "dim2_begin"),
        (dim2_end, "dim2_end"),
    ]
    if top is not None:
        if dim0_begin is not None:
            raise DeepwaveValueError(
                "deepwave.boundaries was given both top and dim0_begin, which "
                "name the same face (top is an alias for dim0_begin). Pass only one."
            )
        per_face[0] = (top, "top")
    for val, kw in per_face[2 * ndim :]:
        if val is not None:
            raise DeepwaveValueError(
                f"deepwave.boundaries was given {kw} but ndim={ndim}; "
                f"dimensions are numbered 0..{ndim - 1}."
            )
    accepted = sorted(_BOUNDARY_NAME_TO_CODE)
    for val, kw in [*per_face[: 2 * ndim], (default, "default")]:
        if val is not None and val not in _BOUNDARY_NAME_TO_CODE:
            raise DeepwaveValueError(
                f"deepwave.boundaries' {kw} must be one of {accepted}, but got {val!r}."
            )
    boundary = [default if v is None else v for v, _ in per_face[: 2 * ndim]]
    try:
        if _is_bool(width) or isinstance(width, (str, bytes)):
            raise DeepwaveValueError("Boundary widths must be whole cell counts.")
        if isinstance(width, int):
            widths = [width] * (2 * ndim)
        else:
            raw_w = list(width)
            widths = [int(w) for w in raw_w]
            if any(
                _is_bool(w) or isinstance(w, (str, bytes)) or w != c
                for w, c in zip(raw_w, widths, strict=True)
            ):
                raise DeepwaveValueError("Boundary widths must be whole cell counts.")
    except (TypeError, ValueError, OverflowError) as e:
        raise DeepwaveValueError(
            "deepwave.boundaries' width must be an int or a sequence of "
            f"{2 * ndim} ints, but got {width!r}."
        ) from e
    if len(widths) != 2 * ndim:
        raise DeepwaveValueError(
            f"deepwave.boundaries' width must be an int or a sequence of {2 * ndim} "
            f"entries for ndim={ndim}, but got {len(widths)}."
        )
    if any(w < 0 for w in widths):
        raise DeepwaveValueError(
            f"deepwave.boundaries' width must be non-negative, got {widths!r}."
        )
    for face, (name, w) in enumerate(zip(boundary, widths, strict=True)):
        if name == "pml" and w == 0:
            raise DeepwaveValueError(
                f"deepwave.boundaries would give {face_description(face)} the "
                "condition 'pml' with width 0, which is the implicit "
                "reflector this helper exists to replace. Pass "
                "default='free' or default='rigid' (or a per-face name such "
                f"as dim{face // 2}_{'end' if face % 2 else 'begin'}='free') "
                "to say which condition you mean, or give the face a "
                "non-zero width so that it really absorbs."
            )
    pml_width = [
        w if name == "pml" else 0 for name, w in zip(boundary, widths, strict=True)
    ]
    try:
        set_boundary(boundary, pml_width, ndim)
    except (ValueError, RuntimeError, TypeError) as e:
        raise DeepwaveValueError(
            f"deepwave.boundaries would return boundary={boundary!r}, "
            f"pml_width={pml_width!r}, which the propagators reject: {e}"
        ) from e
    return boundary, pml_width


class _InferredPmlFreq(float):
    """A ``pml_freq`` that a caller inferred on the propagator's behalf.

    A plain ``float`` in every respect -- ``setup_propagator`` converts it to
    one immediately -- carrying one extra bit: that the user did not choose
    this value. :func:`deepwave.checkpointing.run_segments` resolves
    ``pml_freq`` once for the whole source record and then passes it
    explicitly to each segment; wrapping it lets those segments still report
    "inferred from the source amplitudes" in the grid-cells-per-wavelength
    warning, rather than blaming the user for a value they never gave.

    A ``float`` subclass rather than an extra argument so that it travels
    unchanged through the ``**kwargs`` of any wrapper between the caller and
    the propagator.
    """

    __slots__ = ()


def default_pml_freq(dt: float) -> float:
    return 0.5 / abs(dt) / 5 if dt != 0 else 0.0


def infer_pml_freq(
    source_amplitudes: abc.Sequence[torch.Tensor | None], dt: float
) -> float:
    """Infers a PML frequency from the source amplitudes.

    Returns the peak of the source amplitudes' *energy* spectrum -- the
    frequency at which the sources put the most energy into the model, which
    is the frequency the PML should be tuned to absorb. For a Ricker wavelet
    this returns the wavelet's own centre frequency, so a call that used to
    rely on the fixed 25.0 default with a 25 Hz Ricker keeps the same PML (and
    therefore the same numbers) it had in Deepwave <= 0.0.27.

    The spectra of all shots and all sources within a source-amplitude tensor
    are combined as a **sum of squared magnitudes**, not as the spectrum of
    their sum. That is invariant to each source's delay and polarity, so a
    survey whose sources fire at different times, or with opposite signs, gets
    the same answer as a single source with the same wavelet, rather than one
    dominated by interference between the sources. It is also invariant to
    zero-padding the wavelet in time (the zeros contribute nothing), so
    padding a record out to a longer ``nt`` does not move the inferred value.

    Different source-amplitude *channels* (e.g.
    ``source_amplitudes_pressure_rate``, a pressure rate, and
    ``source_amplitudes_y``, a body force) are in different
    units, so their raw magnitudes are not comparable. Each channel's spectrum
    is therefore normalised to unit total energy before the channels are
    summed: every channel that is present contributes equally, whatever its
    units.

    A record whose spectrum peaks at DC -- a step or a constant, with no
    dominant frequency to speak of -- falls back rather than reporting a
    near-zero frequency: ``pml_freq`` near zero means ``alpha`` near zero,
    i.e. a classic (unshifted) PML, which measures worse than any sensible
    non-zero choice.

    Falls back to :func:`default_pml_freq` when there is nothing usable to
    infer from: no source amplitudes, an all-zero or single-sample record, a
    record with no energy away from DC, or amplitudes whose values cannot be
    read (inside ``vmap`` or ``torch.compile``, where a data-dependent read is
    not permitted; that case also warns, since the run would otherwise get a
    silently different PML from the same call outside the transform). A
    forward-mode dual from ``torch.func.jvp`` is *not* such a case: its primal
    is readable, and it is inferred from exactly as the untransformed call
    is.

    Args:
        source_amplitudes: The user's source-amplitude tensors, one per source
            channel, ``None`` for absent channels. Shape ``(shot, source,
            time)``, at the user's ``dt`` (not the internal, sub-stepped one).
        dt: The user's time step interval.

    Returns:
        The inferred PML frequency, in the same units as ``1 / dt``.

    """
    return _infer_pml_freq(source_amplitudes, dt)[0]


def active_source_amplitudes(
    amplitudes: abc.Sequence[torch.Tensor | None],
    locations: abc.Sequence[Union[torch.Tensor, "deepwave.Hicks"] | None],
) -> list[torch.Tensor | None]:
    """Return caller-rate source records with ignored points zeroed.

    Inference happens before spatial Hicks spreading, so the answer does not
    depend on a point's stencil weights.
    """
    from deepwave._location_interpolation import Hicks

    out: list[torch.Tensor | None] = []
    for amp, loc in zip(amplitudes, locations, strict=True):
        if amp is None or loc is None:
            out.append(amp)
            continue
        if not isinstance(amp, torch.Tensor):
            raise DeepwaveTypeError("source_amplitudes must be a torch.Tensor.")
        if not isinstance(loc, (torch.Tensor, Hicks)):
            raise DeepwaveTypeError("source_locations must be a torch.Tensor or Hicks.")
        pos = loc if isinstance(loc, torch.Tensor) else loc.locations
        if amp.ndim != 3 or pos.ndim != 3 or pos.shape[:2] != amp.shape[:2]:
            out.append(amp)
            continue
        inactive = (pos == IGNORE_LOCATION).all(dim=-1).to(amp.device)
        out.append(amp.masked_fill(inactive.unsqueeze(-1), 0))
    return out


def _infer_pml_freq(
    source_amplitudes: abc.Sequence[torch.Tensor | None], dt: float
) -> tuple[float, str]:
    fallback = default_pml_freq(dt)
    if dt == 0:
        return fallback, _PML_FREQ_FROM_ZERO_DT
    present = [a for a in source_amplitudes if a is not None and a.numel() > 0]
    amps = [a for a in present if a.shape[-1] > 1]
    if not present:
        return fallback, _PML_FREQ_FROM_NO_SOURCES
    if not amps:
        return fallback, _PML_FREQ_FROM_DEFAULT
    if _torch_is_compiling() or not all(values_readable(a) for a in amps):
        _warn_once_per_cause(
            "pml_freq_not_inferable",
            "pml_freq was not specified and could not be inferred from the "
            "source amplitudes, because their values cannot be read while "
            "vmapped or inside torch.compile; using "
            f"{_fmt_3sf(fallback)} (a fifth of the Nyquist frequency). Pass "
            "pml_freq=<your dominant frequency> to make this deterministic "
            "and to match what the same call infers outside the transform.",
            UserWarning,
            stacklevel=5,
        )
        return fallback, _PML_FREQ_FROM_DEFAULT
    peak = _pml_freq_from_spectrum(amps, dt)
    return (
        (fallback, _PML_FREQ_FROM_DEFAULT)
        if peak is None
        else (peak, _PML_FREQ_FROM_SPECTRUM)
    )


def _pml_freq_from_spectrum(amplitudes: list[torch.Tensor], dt: float) -> float | None:
    with _base_level_dispatch():
        return _pml_freq_peak([unwrap_functorch(a) for a in amplitudes], dt)


def _pml_freq_peak(amplitudes: list[torch.Tensor], dt: float) -> float | None:
    n_time = max(a.shape[-1] for a in amplitudes)
    n_fft = n_time
    power = _source_power_spectrum(amplitudes, n_fft)
    peak = _spectrum_peak_bin(power)
    if peak is None:
        return None
    if peak < _PML_FREQ_MIN_PEAK_BIN:
        pad = -(-_PML_FREQ_MIN_PEAK_BIN // peak)
        n_fft = min(pad * n_time, max(n_time, _PML_FREQ_MAX_FFT_LENGTH))
        if n_fft > n_time:
            power = _source_power_spectrum(amplitudes, n_fft)
            peak = _spectrum_peak_bin(power)
            if peak is None:
                return None
    offset = 0.0
    if peak + 1 < power.numel():
        tiny = torch.finfo(torch.float64).tiny
        lp = torch.log(power[peak - 1 : peak + 2] + tiny)
        left, mid, right = (lp[i].item() for i in range(3))
        curv = left - 2 * mid + right
        if curv < 0:
            offset = min(max(0.5 * (left - right) / curv, -0.5), 0.5)
    freq = (peak + offset) / (n_fft * abs(dt))
    if not is_finite_float(freq) or freq <= 0:
        return None
    return min(_round_3sf(freq), 0.5 / abs(dt))


def _source_power_spectrum(
    amplitudes: abc.Sequence[torch.Tensor], n_fft: int
) -> torch.Tensor:
    n_freq = n_fft // 2 + 1
    chunk = max(1, _PML_FREQ_MAX_FFT_ELEMENTS // n_freq)
    total = torch.zeros(n_freq, dtype=torch.float64, device=amplitudes[0].device)
    tiny = torch.finfo(torch.float64).tiny
    for amp in amplitudes:
        flat = amp.detach().contiguous().reshape(-1, amp.shape[-1])
        ch = torch.zeros(n_freq, dtype=torch.float64, device=flat.device)
        for s in range(0, flat.shape[0], chunk):
            ch += (
                torch.fft.rfft(flat[s : s + chunk].contiguous(), n=n_fft).abs().double()
                ** 2
            ).sum(0)
        total += ch / ch.sum().clamp(min=tiny)
    return total.cpu()


def _spectrum_peak_bin(power: torch.Tensor) -> int | None:
    if power.numel() < 2 or not bool(torch.isfinite(power).all()):
        return None
    peak = int(power.argmax())
    return None if (peak == 0 or float(power[1:].sum()) <= 0) else peak


def set_pml_freq(
    pml_freq: float | None,
    dt: float,
    source_amplitudes: abc.Sequence[torch.Tensor | None] = (),
    user_dt: float | None = None,
    propagator: str | None = None,
) -> float:
    """Sets or validates the PML frequency.

    An explicitly-provided `pml_freq` is used exactly as given (it is never
    overridden or second-guessed). If it is None, it is inferred from the
    source amplitudes by :func:`infer_pml_freq`, or, when there are no source
    amplitudes to infer from, taken from :func:`default_pml_freq`.

    Args:
        pml_freq: The dominant frequency for PML absorption. If None, it is
            inferred (see above).
        dt: The internal time step interval, used to calculate the Nyquist
            frequency that `pml_freq` is checked against.
        source_amplitudes: The user's source-amplitude tensors, used only when
            `pml_freq` is None. Default: no sources.
        user_dt: The user's time step interval, which is the sample interval
            of `source_amplitudes`. Defaults to `dt` (correct when the
            propagator is not sub-stepping).
        propagator: The calling propagator's name, which every message
            raised here begins with. `None` omits the prefix.

    Returns:
        The resolved PML frequency.

    Raises:
        DeepwaveTypeError: If `pml_freq` is not None or convertible to a
            float.
        DeepwaveValueError: If `pml_freq` is negative. Signed and zero time
            steps are permitted.

    """
    prefix = f"{propagator}: " if propagator else ""
    if pml_freq is not None:
        if isinstance(pml_freq, (bool, str, bytes)):
            raise DeepwaveTypeError(
                f"{prefix}pml_freq must be None or convertible to a float, "
                f"but got {pml_freq!r}."
            )
        try:
            pml_freq = float(pml_freq)
        except (TypeError, ValueError, OverflowError) as e:
            raise DeepwaveTypeError(
                f"{prefix}pml_freq must be None or convertible to a float, "
                f"but got {pml_freq!r}."
            ) from e
    if not isinstance(dt, float):
        raise DeepwaveTypeError(f"{prefix}dt must be a float, but got {dt!r}.")
    nyquist = 0.5 / abs(dt) if dt != 0 else math.inf
    if pml_freq is None:
        pml_freq, inferred_from = _infer_pml_freq(
            source_amplitudes, dt if user_dt is None else user_dt
        )
        warn_pml_freq_migration(pml_freq, stacklevel=5, inferred_from=inferred_from)
    if not is_finite_float(pml_freq) or pml_freq < 0:
        raise DeepwaveValueError(
            f"{prefix}pml_freq must be finite and non-negative, but got {pml_freq}."
        )
    if pml_freq > nyquist:
        warn_at_user_call(
            f"pml_freq {pml_freq} is greater than the Nyquist frequency {nyquist}; "
            "pass a smaller pml_freq, or reduce dt so the Nyquist frequency "
            "rises above it.",
            UserWarning,
            4,
        )
    return pml_freq


def warn_pml_freq_migration(
    pml_freq: float, stacklevel: int, inferred_from: str
) -> None:
    """Warn once per rounded frequency when inferred ``pml_freq`` differs from 25.0.

    Args:
        pml_freq: The inferred PML frequency.
        stacklevel: Fallback stack level when no caller frame lies outside
            Deepwave or PyTorch.
        inferred_from: Description of how the frequency was inferred.
    """
    if pml_freq == _PML_FREQ_LEGACY_DEFAULT or inferred_from == _PML_FREQ_FROM_ZERO_DT:
        return
    _warn_once_per_cause(
        f"pml_freq_migration:{_fmt_3sf(pml_freq)}",
        "pml_freq was not specified, so it was resolved to "
        f"{_fmt_3sf(pml_freq)} -- {inferred_from} (see docs/boundaries.rst). "
        f"Deepwave 0.0.27 and earlier instead always used "
        f"{_PML_FREQ_LEGACY_DEFAULT} here, so this call's absorbing boundary, "
        "and therefore its output, differs from what that release produced. "
        "Pass pml_freq=25.0 to restore the old PML frequency setting, or pass "
        "pml_freq=<your dominant frequency> to say what you meant (either "
        "silences this message, a migration warning that is removed in "
        "Deepwave 0.4.0). Silence it with: "
        'warnings.filterwarnings("ignore", '
        "category=deepwave.PmlFreqInferenceWarning).",
        PmlFreqInferenceWarning,
        stacklevel=stacklevel,
    )


def warn_born_edge_scatter_migration(
    scatter: torch.Tensor,
    pad: abc.Sequence[int],
    ndim: int,
    stacklevel: int,
) -> None:
    """Warn once when ``scalar_born`` extends non-zero edge ``dv`` into padding.

    Args:
        scatter: Padded scattering model returned by :func:`setup_propagator`.
        pad: Per-face padding ``fd_pad + pml_width``, length ``2 * ndim``.
        ndim: Number of spatial dimensions.
        stacklevel: Fallback stack level when no caller frame lies outside
            Deepwave or PyTorch.
    """
    cause = "born_edge_scatter"
    if (
        _already_warned_once(cause)
        or _torch_is_compiling()
        or not values_readable(scatter)
        or scatter.numel() == 0
    ):
        return
    if not _region_edge_is_nonzero(scatter, pad, ndim):
        return
    _warn_once_per_cause(
        cause,
        "dv is non-zero in the outermost cells of the model region, and "
        "those values are now extended outwards into the padding around it "
        "(the absorbing layer and the finite-difference halo) instead of "
        "being replaced by zeros there. Deepwave 0.0.27 and earlier put "
        "zeros in that padding, so this call's scattered wavefield differs "
        "from what that release computed -- only through those edge cells' "
        "extension into the padding, and only for a dv like this one; a dv "
        "that is zero in the outermost cells of the region computes what it "
        "always did. The scattered wavefield is now the linearisation of "
        "scalar with respect to the velocity for any dv, which is what "
        "acoustic_born and elastic_born already gave. No argument restores "
        "the old numbers: to reproduce a 0.0.27 result, enlarge the model "
        "(or the region survey_pad extracts) so that dv is zero in its "
        "outermost cells. This is a migration warning, removed in Deepwave "
        "0.4.0. Silence it with: "
        'warnings.filterwarnings("ignore", '
        "category=deepwave.MigrationWarning).",
        MigrationWarning,
        stacklevel=stacklevel,
    )


def _region_edge_is_nonzero(
    model: torch.Tensor, pad: abc.Sequence[int], ndim: int
) -> bool:
    for d in range(ndim):
        ax = model.dim() - ndim + d
        for side in range(2):
            p = pad[2 * d + side]
            if p == 0:
                continue
            idx = p if side == 0 else model.shape[ax] - p - 1
            if 0 <= idx < model.shape[ax] and bool(model.select(ax, idx).any()):
                return True
    return False


def check_q_freq(q_freq: Any, propagator: str, *, parameter: str = "q_freq") -> float:
    """Validates a given (non-None) ``q_freq`` and returns it as a float.

    ``q_freq`` is the reference frequency at which the ``Q`` model was
    specified, so it has to be a single positive, finite number: a
    non-finite one makes ``omega0 = 2*pi*q_freq`` (or the relaxation times
    derived from it) non-finite and fills the whole wavefield with NaNs
    several thousand time steps later, and a value of the wrong type used to
    fail with whatever error the first arithmetic on it happened to raise.
    Both are caught here instead, with a message naming the propagator and
    the value, as :mod:`deepwave._exceptions` requires.

    A one-element tensor or a NumPy scalar is accepted, as any number-like
    value is: the check is on what the value *is*, not on which library
    produced it. A ``bool`` is not a frequency, and a ``str`` is not either,
    even though ``float("25")`` would succeed.

    Args:
        q_freq: The user's ``q_freq``, already known not to be ``None``.
        propagator: The calling propagator's name, for the message.
        parameter: The argument name, also used for attenuation-band endpoints.

    Returns:
        ``q_freq`` as a float.

    Raises:
        deepwave.DeepwaveTypeError: If ``q_freq`` is not a single number.
        deepwave.DeepwaveValueError: If it is not positive and finite.

    """
    err = (
        f"{propagator}: {parameter} must be a positive number (the frequency at "
        f"which Q is specified), but got {q_freq!r}."
    )
    if isinstance(q_freq, (bool, str, bytes)):
        raise DeepwaveTypeError(err)
    try:
        val = float(q_freq)
    except (TypeError, ValueError, RuntimeError) as e:
        raise DeepwaveTypeError(err) from e
    if not is_finite_float(val):
        raise DeepwaveValueError(
            f"{propagator}: {parameter} must be finite, but got {q_freq}."
        )
    if val <= 0:
        raise DeepwaveValueError(
            f"{propagator}: {parameter} must be positive, but got {q_freq}."
        )
    return val


def set_max_vel(max_vel: float | None, max_abs_model_vel: float) -> float:
    """Sets or validates the maximum velocity for the CFL condition.

    Args:
        max_vel: The user-specified maximum velocity. If None, `max_abs_model_vel`
            is used.
        max_abs_model_vel: The maximum absolute velocity present in the model.

    Returns:
        The validated maximum absolute velocity.

    Raises:
        TypeError: If `max_vel` or `max_model_vel` are not convertible to a float.
        ValueError: If an explicit `max_vel` is nonfinite or below the
            conservative model speed.

    """
    if max_vel is not None:
        if isinstance(max_vel, (bool, str, bytes)):
            raise DeepwaveTypeError(
                f"max_vel must be None or a float, not {type(max_vel).__name__}."
            )
        try:
            max_vel = float(max_vel)
        except (TypeError, ValueError, OverflowError) as e:
            raise DeepwaveTypeError(
                "max_vel must be None or convertible to a float."
            ) from e
    try:
        max_abs_model_vel = float(max_abs_model_vel)
    except (TypeError, ValueError) as e:
        raise DeepwaveTypeError(
            "max_abs_model_vel must be convertible to a float."
        ) from e
    if max_vel is None:
        return max_abs_model_vel
    if not is_finite_float(max_vel) or max_vel < 0:
        raise DeepwaveValueError(
            f"max_vel must be finite and non-negative, but got {max_vel}."
        )
    if max_vel < max_abs_model_vel and not math.isclose(
        max_vel, max_abs_model_vel, rel_tol=1e-12
    ):
        raise DeepwaveValueError(
            f"max_vel={max_vel} is less than the model's conservative maximum "
            f"wave speed (~{max_abs_model_vel:.6g}, including the "
            "density-weighted stencil bound where applicable). Increase max_vel or "
            "omit it so Deepwave derives the bound from the material."
        )
    return max_vel


def set_nt(
    nt: int | None,
    source_amplitudes: abc.Sequence[torch.Tensor | None],
    step_ratio: int,
) -> int:
    """Sets or validates the number of time steps.

    Args:
        nt: The desired number of time steps. If None, it is inferred from
            `source_amplitudes`. When both are given, `nt` wins: the
            amplitudes are zero-padded or truncated in time to that length
            (see :func:`set_source_amplitudes`).
        source_amplitudes: A sequence of optional Tensors, where each torch.Tensor
            contains the amplitudes of the sources for a source type.
        step_ratio: The ratio between the user-specified time step and the
            internal time step.

    Returns:
        The total number of time steps, adjusted by `step_ratio`.

    Raises:
        TypeError: If `nt` is not an int or None, or if `source_amplitudes`
            contains non-torch.Tensor elements.
        ValueError: If `step_ratio` is less than 1, or if `nt` is negative.
        RuntimeError: If `nt` and `source_amplitudes` are both None.

    """
    if nt is not None and (isinstance(nt, bool) or not isinstance(nt, int)):
        raise DeepwaveTypeError("nt must be an int or None.")
    if step_ratio < 1:
        raise DeepwaveValueError("step_ratio must be >= 1")
    src_nt: int | None = None
    for amp in source_amplitudes:
        if amp is not None:
            if not isinstance(amp, torch.Tensor):
                raise DeepwaveTypeError(
                    "source_amplitudes must be a torch.Tensor or None."
                )
            src_nt = amp.shape[-1]
            break
    if nt is None:
        if src_nt is None:
            raise DeepwaveRuntimeError("nt or source amplitudes must be specified")
        nt = src_nt
    if nt < 0:
        raise DeepwaveValueError("nt must be >= 0")
    return nt * step_ratio


def set_model_gradient_sampling_interval(
    model_gradient_sampling_interval: int,
    *,
    user_nt: int | None = None,
    model_requires_grad: bool = True,
) -> int:
    """Validates the model gradient sampling interval.

    ``model_gradient_sampling_interval`` (``mgsi``) multiplies the CFL
    ``step_ratio`` to give the interval at which the forward wavefield is
    stored for the gradient quadrature. The current history allocation uses
    complete sampling blocks and requires ``user_nt % mgsi == 0``. Integration
    chunks and callback observations are scheduled independently of that
    history stride; this restriction is checked before any stepping.

    When no model requires a gradient there is nothing for ``mgsi`` to
    sample, so it is reset to 1: the interval then has no effect on any
    returned value and no reason to shorten the propagation.

    Args:
        model_gradient_sampling_interval: The interval at which to sample
            the wavefield for model gradient calculation. It multiplies
            `step_ratio` to give the interval at which the forward wavefield
            is stored, which is used as a divisor and modulus, so it must be
            at least 1 (1 means every step is sampled).
        user_nt: The number of time steps the user asked for (*before* the
            CFL `step_ratio` upsampling). ``None`` skips the divisibility
            check, for callers that only want the type/range validation.
        model_requires_grad: Whether any model requires a gradient *and* a
            gradient will actually be recorded (callers should combine
            ``requires_grad`` with :func:`torch.is_grad_enabled`, so that an
            inference run under ``torch.no_grad()`` is not refused for a
            gradient it will never compute). When ``False`` the returned
            interval is 1 regardless of what was requested.

    Returns:
        The validated sampling interval, or 1 if no model requires a
        gradient.

    Raises:
        deepwave.DeepwaveTypeError: If `model_gradient_sampling_interval` is
            not an integer. This is also a `TypeError`, so an existing
            ``except TypeError`` still catches it.
        deepwave.DeepwaveValueError: If `model_gradient_sampling_interval` is
            less than 1, or if it does not divide `user_nt`. This is also a
            `ValueError`, so an existing ``except ValueError`` still catches
            it.

    """
    mgsi = model_gradient_sampling_interval
    if isinstance(mgsi, bool) or not isinstance(mgsi, int):
        raise DeepwaveTypeError("model_gradient_sampling_interval must be an int.")
    if mgsi < 1:
        raise DeepwaveValueError("model_gradient_sampling_interval must be >= 1.")
    if not model_requires_grad:
        return 1
    if user_nt is not None and mgsi > 1 and user_nt % mgsi != 0:
        rem = user_nt % mgsi
        raise DeepwaveValueError(
            f"model_gradient_sampling_interval ({mgsi}) must divide the number of "
            f"time steps ({user_nt}), but leaves a remainder of {rem}. The "
            "model-gradient history layout requires complete sampling blocks. "
            "Use a number of time steps that is a multiple of "
            f"model_gradient_sampling_interval (e.g. {user_nt - rem} or "
            f"{user_nt - rem + mgsi}), or a sampling interval that divides it."
        )
    return mgsi


def set_freq_taper_frac(freq_taper_frac: float) -> float:
    return _validate_unit_fraction(freq_taper_frac, "freq_taper_frac")


def set_time_pad_frac(time_pad_frac: float) -> float:
    return _validate_unit_fraction(time_pad_frac, "time_pad_frac")


def fit_source_amplitudes_to_nt(
    source_amplitudes: abc.Sequence[torch.Tensor | None], user_nt: int
) -> list[torch.Tensor | None]:
    """Zero-pads or truncates source amplitudes in time to ``user_nt``.

    Applied when the caller gave ``nt`` explicitly, which then sets the
    length of the run: a record shorter than ``nt`` is zero-padded at the end
    (the sources fall silent and the propagation continues), and a longer one
    is truncated (the samples beyond ``nt`` are never injected, so no
    gradient reaches them). It works in the caller's own time samples, before
    any internal resampling, so the result is exactly what passing a
    hand-padded or hand-truncated record would have produced.

    Anything that is not a three-dimensional Tensor is passed through
    untouched, for :func:`set_source_amplitudes` to reject with its own
    message.

    Args:
        source_amplitudes: One optional Tensor per source channel.
        user_nt: The requested number of user-level time samples.

    Returns:
        The amplitudes, each of length ``user_nt``.

    """
    out: list[torch.Tensor | None] = []
    for a in source_amplitudes:
        if not isinstance(a, torch.Tensor) or a.ndim != 3 or a.shape[-1] == user_nt:
            out.append(a)
        elif a.shape[-1] > user_nt:
            out.append(a[..., :user_nt])
        else:
            out.append(torch.nn.functional.pad(a, (0, user_nt - a.shape[-1])))
    return out


def check_points_per_wavelength(
    min_nonzero_vel: float,
    pml_freq: float,
    grid_spacing: abc.Sequence[float],
    inferred: bool = False,
) -> None:
    """Checks if there are enough grid points per wavelength.

    Warns the user if the number of grid cells per wavelength falls below
    a recommended threshold (6 cells per wavelength).

    Args:
        min_nonzero_vel: The minimum non-zero velocity in the model.
        pml_freq: The dominant frequency for PML absorption.
        grid_spacing: The spacing between grid points in each spatial dimension.
        inferred: Whether `pml_freq` was inferred from the source amplitudes
            rather than provided by the user. Only affects the wording of the
            warning, which then says where the frequency came from.

    Raises:
        ValueError: If `min_nonzero_vel`, `pml_freq`, or any element of
            `grid_spacing` is negative or zero.

    """
    if min_nonzero_vel == 0:
        warn_at_user_call(
            "The test for the number of grid cells per wavelength is being "
            "skipped because the model's minimum non-zero velocity could not "
            "be determined (e.g. under vmap or torch.compile, or every "
            "velocity is zero); check resolution manually if in doubt.",
            UserWarning,
            4,
        )
        return
    if min_nonzero_vel < 0:
        raise DeepwaveValueError("min_nonzero_vel must be non-negative.")
    if pml_freq < 0:
        raise DeepwaveValueError("pml_freq must be non-negative.")
    if any(g <= 0 for g in grid_spacing):
        raise DeepwaveValueError("grid_spacing elements must be positive.")
    min_wl = float("inf") if pml_freq == 0 else abs(min_nonzero_vel / pml_freq)
    max_dx = max(abs(g) for g in grid_spacing)
    cpw = min_wl / max_dx
    # Allow a 1e-5 relative tolerance at the 6.0 threshold so an exact 6.0 ppw
    # medium (e.g. vs=750, f=25, dx=5) does not spuriously warn "only 6.00"
    # after a 1-ULP float32 reciprocal roundtrip of buoyancy = 1 / rho.
    if cpw < 6.0 - 1e-5:
        _warn_once_per_cause(
            "points_per_wavelength",
            "At least six grid cells per wavelength is recommended, but there "
            f"are only {cpw:.2f} (frequency ~{_fmt_3sf(pml_freq)}"
            f"{', inferred from the source amplitudes' if inferred else ''}, "
            f"minimum non-zero velocity ~{_fmt_3sf(min_nonzero_vel)}, grid "
            f"spacing ~{_fmt_3sf(max_dx)}). The velocity is the smallest "
            "non-zero value in the model, so a single slow cell, such as a thin "
            "fluid or near-vacuum layer, can set it. Use a finer grid_spacing; "
            "pass pml_freq=<your dominant frequency> if this is not the "
            "frequency you need to resolve; or raise accuracy, which lowers "
            "dispersion at the same sampling, though this six-cell figure is "
            "calibrated for the default accuracy=4 and does not move with it. "
            "deepwave.suggest_discretisation returns a grid spacing and time "
            "step that satisfy both this check and the CFL condition.",
            UserWarning,
            stacklevel=4,
        )


def cosine_taper_end(signal: torch.Tensor, n_taper: int) -> torch.Tensor:
    """Tapers the end of the final dimension of a torch.Tensor using a cosine.

    A half period, shifted and scaled to taper from 1 to 0, is used. The
    taper is dimensionless, so the result is in the same units as `signal`,
    whatever they are, and the sample interval of the final dimension is
    unchanged.

    Args:
        signal:
            The torch.Tensor that will have its final dimension tapered. Its
            units are the caller's own and are carried through.
        n_taper:
            The length of the cosine taper, in number of samples of the
            final dimension.

    Returns:
        The tapered signal, in the units of `signal`.

    """
    if not isinstance(signal, torch.Tensor):
        raise DeepwaveTypeError("signal must be a torch.Tensor.")
    if signal.dim() == 0:
        raise DeepwaveValueError("signal must have at least one dimension.")
    if signal.dtype is torch.bool or (
        not signal.is_floating_point() and not signal.is_complex()
    ):
        raise DeepwaveTypeError(
            "cosine_taper_end requires a floating-point or complex tensor, "
            f"got {signal.dtype}."
        )
    if isinstance(n_taper, bool) or not isinstance(n_taper, int):
        raise DeepwaveTypeError("n_taper must be an int.")
    if n_taper < 0:
        raise DeepwaveValueError("n_taper must be non-negative.")
    n_taper = min(n_taper, signal.shape[-1])
    if n_taper > 0:
        real_dtype = signal.real.dtype if signal.is_complex() else signal.dtype
        taper = (
            (
                torch.cos(
                    torch.arange(1, n_taper + 1, dtype=real_dtype, device=signal.device)
                    / n_taper
                    * math.pi
                )
                + 1
            )
            / 2
        ).to(signal.dtype)
        if n_taper == signal.shape[-1]:
            return signal * taper
        return torch.cat(
            [signal[..., :-n_taper], signal[..., -n_taper:] * taper], dim=-1
        )
    return signal


def zero_last_element_of_final_dimension(signal: torch.Tensor) -> torch.Tensor:
    if not isinstance(signal, torch.Tensor):
        raise DeepwaveTypeError("signal must be a torch.Tensor.")
    if signal.numel() > 0:
        signal[..., -1] = 0
    return signal


def _validate_sample_args(
    signal: torch.Tensor,
    step_ratio: int,
    freq_taper_frac: float,
    time_pad_frac: float,
    time_taper: bool,
    shift: float | None = None,
) -> tuple[float, float, float | None]:
    if not isinstance(signal, torch.Tensor):
        raise DeepwaveTypeError("signal must be a torch.Tensor.")
    if signal.dim() == 0:
        raise DeepwaveValueError("signal must have at least one dimension.")
    if (
        signal.dtype is torch.bool
        or signal.is_complex()
        or (
            signal.is_floating_point()
            and signal.dtype not in (torch.float32, torch.float64)
        )
    ):
        raise DeepwaveTypeError(
            f"signal must be a float32, float64, or integer tensor, got {signal.dtype}."
        )
    if _is_bool(step_ratio) or not isinstance(step_ratio, int):
        raise DeepwaveTypeError("step_ratio must be an int.")
    if step_ratio <= 0:
        raise DeepwaveValueError("step_ratio must be positive.")
    ft = _validate_unit_fraction(freq_taper_frac, "freq_taper_frac")
    tp = _validate_unit_fraction(time_pad_frac, "time_pad_frac")
    if not isinstance(time_taper, bool):
        raise DeepwaveTypeError("time_taper must be a bool.")
    if shift is not None:
        if _is_bool(shift) or isinstance(shift, (str, bytes)):
            raise DeepwaveTypeError("shift must be a float.")
        try:
            shift = float(shift)
        except (TypeError, ValueError, OverflowError) as e:
            raise DeepwaveTypeError("shift must be a float.") from e
        if not is_finite_float(shift):
            raise DeepwaveValueError(f"shift must be finite, but got {shift}.")
    return ft, tp, shift


def _hann_taper(signal: torch.Tensor) -> torch.Tensor:
    win_dtype = (
        signal.dtype
        if signal.is_floating_point()
        else (signal.real.dtype if signal.is_complex() else torch.get_default_dtype())
    )
    return signal * torch.hann_window(
        signal.shape[-1], periodic=False, dtype=win_dtype, device=signal.device
    )


def upsample(
    signal: torch.Tensor,
    step_ratio: int,
    freq_taper_frac: float = 0.0,
    time_pad_frac: float = 0.0,
    time_taper: bool = False,
) -> torch.Tensor:
    """Upsamples the final dimension of a torch.Tensor by a factor.

    Low-pass upsampling is used to produce an upsampled signal without
    introducing higher frequencies than were present in the input. The
    Nyquist frequency of the input will be zeroed.

    Units are the caller's own and are carried through: the result is in the
    same units as `signal`, and its sample interval is `signal`'s divided by
    `step_ratio`. `step_ratio` is a count and the two fractions are
    dimensionless.

    Args:
        signal:
            The torch.Tensor that will have its final dimension upsampled.
            Its final dimension is time, uniformly sampled; its units are
            the caller's own.
        step_ratio:
            The integer factor by which the signal will be upsampled.
            The input signal is returned if this is 1 (freq_taper_frac,
            time_pad_frac, and time_taper will be ignored).
        freq_taper_frac:
            A float specifying the fraction of the end of the signal
            amplitude in the frequency domain to cosine taper. This
            might be useful to reduce ringing. A value of 0.1 means
            that the top 10% of frequencies will be tapered before
            upsampling. Defaults to 0.0 (no tapering).
        time_pad_frac:
            A float specifying the amount of zero padding that will
            be added to the signal before upsampling and removed
            afterwards, as a fraction of the length of the final
            dimension of the input signal. This might be useful to reduce
            wraparound artifacts. A value of 0.1 means that zero padding
            of 10% of the length of the signal will be used. Defaults to 0.0.
        time_taper:
            A bool specifying whether to force the upsampled signal to zero
            at both edges (with a Hann window) after its inverse FFT. The
            FFT-based resampling treats the time axis as periodic. A signal
            that does not already decay to (near) zero at its edges -- e.g.
            real/field data cropped from a longer recording -- otherwise
            produces wraparound ringing in the resampled result. Leave as
            False if the signal already tapers to (near) zero at its edges,
            since the window also attenuates genuine signal there.

    Returns:
        The signal after upsampling, in the units of `signal`, at a sample
        interval of `signal`'s divided by `step_ratio`.

    """
    freq_taper_frac, time_pad_frac, _ = _validate_sample_args(
        signal, step_ratio, freq_taper_frac, time_pad_frac, time_taper
    )
    if step_ratio == 1:
        return signal
    if signal.numel() == 0:
        out_dtype = (
            signal.dtype if signal.is_floating_point() else torch.get_default_dtype()
        )
        out_empty = signal.new_empty(
            (*signal.shape[:-1], signal.shape[-1] * step_ratio), dtype=out_dtype
        )
        return out_empty + signal.sum() * 0 if signal.requires_grad else out_empty
    if unwrap_functorch(signal).numel() == 0:
        return signal.repeat_interleave(step_ratio, dim=-1)
    n_pad = int(time_pad_frac * signal.shape[-1]) if time_pad_frac > 0.0 else 0
    if n_pad > 0:
        signal = torch.nn.functional.pad(signal, (0, n_pad))
    nt = signal.shape[-1]
    up_nt = nt * step_ratio
    # Contiguous input avoids Intel oneMKL DFTI errors on stride-0 expanded CPU tensors.
    sig_f = torch.fft.rfft(signal.contiguous(), norm="ortho") * math.sqrt(step_ratio)
    if freq_taper_frac > 0.0:
        sig_f = cosine_taper_end(sig_f, int(freq_taper_frac * sig_f.shape[-1]))
    if nt % 2 == 0 and sig_f.shape[-1] > 1:
        sig_f = zero_last_element_of_final_dimension(sig_f)
    pad_len = up_nt // 2 + 1 - sig_f.shape[-1]
    if pad_len > 0:
        sig_f = torch.nn.functional.pad(sig_f, (0, pad_len))
    signal = irfft_grad_safe(sig_f, n=up_nt, norm="ortho")
    if n_pad > 0:
        signal = signal[..., : signal.shape[-1] - n_pad * step_ratio]
    return _hann_taper(signal) if time_taper else signal


def downsample(
    signal: torch.Tensor,
    step_ratio: int,
    freq_taper_frac: float = 0.0,
    time_pad_frac: float = 0.0,
    time_taper: bool = False,
    shift: float = 0.0,
) -> torch.Tensor:
    """Downsamples the final dimension of a torch.Tensor by a factor.

    Frequencies higher than or equal to the Nyquist frequency of the
    downsampled signal will be zeroed before downsampling.

    The input time length must be divisible by ``step_ratio``. Pad or trim
    the signal explicitly when a different output length is needed.

    Units are the caller's own and are carried through: the result is in the
    same units as `signal`, and its sample interval is `signal`'s multiplied
    by `step_ratio`. `step_ratio` is a count, the two fractions are
    dimensionless, and `shift` is in samples of `signal`.

    Args:
        signal:
            The torch.Tensor that will have its final dimension downsampled.
            Its final dimension is time, uniformly sampled; its units are
            the caller's own. Its length must be divisible by
            ``step_ratio``.
        step_ratio:
            The integer factor by which the signal will be downsampled.
            The input signal is returned if this is 1 and shift is 0
            (freq_taper_frac, time_pad_frac, and time_taper will be
            ignored).
        freq_taper_frac:
            A float specifying the fraction of the end of the signal
            amplitude in the frequency domain to cosine taper. This
            might be useful to reduce ringing. A value of 0.1 means
            that the top 10% of frequencies will be tapered after
            downsampling. Defaults to 0.0 (no tapering).
        time_pad_frac:
            A float specifying the amount of zero padding that will
            be added to the signal before downsampling and removed
            afterwards, as a fraction of the length of the final
            dimension of the output signal. This might be useful to reduce
            wraparound artifacts. A value of 0.1 means that zero padding
            of 10% of the length of the output signal will be used.
            Defaults to 0.0.
        time_taper:
            A bool specifying whether to force the signal to zero at both
            edges (with a Hann window) before this function's FFT-based
            resampling, which treats the time axis as periodic. A signal
            that does not already decay to (near) zero at its edges -- e.g.
            real/field data cropped from a longer recording -- otherwise
            produces wraparound ringing in the resampled result. Leave as
            False if the signal already tapers to (near) zero at its edges,
            since the window also attenuates genuine signal there.
        shift:
            Amount, in samples of the input ``signal``, to shift the data in
            time before downsampling via a periodic Fourier phase factor
            ``exp(-2j * pi * f * shift)``. A positive ``shift`` delays the
            signal (moves features to later sample indices, evaluating
            ``signal(t - shift)``); a negative ``shift`` advances it.
            Defaults to 0.0.

    Returns:
        The signal after downsampling, in the units of `signal`, at a sample
        interval of `signal`'s multiplied by `step_ratio`.

    """
    freq_taper_frac, time_pad_frac, val_shift = _validate_sample_args(
        signal, step_ratio, freq_taper_frac, time_pad_frac, time_taper, shift=shift
    )
    shift = shift if val_shift is None else val_shift
    if step_ratio == 1 and shift == 0.0:
        return signal
    if signal.shape[-1] % step_ratio != 0:
        raise DeepwaveValueError(
            "signal time length must be divisible by step_ratio for downsampling; "
            "pad or trim the signal explicitly."
        )
    if signal.numel() == 0:
        out_dtype = (
            signal.dtype if signal.is_floating_point() else torch.get_default_dtype()
        )
        out_empty = signal.new_empty(
            (*signal.shape[:-1], signal.shape[-1] // step_ratio), dtype=out_dtype
        )
        return out_empty + signal.sum() * 0 if signal.requires_grad else out_empty
    if unwrap_functorch(signal).numel() == 0:
        return signal[..., ::step_ratio]
    if time_taper:
        signal = _hann_taper(signal)
    n_pad = (
        int(time_pad_frac * (signal.shape[-1] // step_ratio))
        if time_pad_frac > 0.0
        else 0
    )
    if n_pad > 0:
        signal = torch.nn.functional.pad(signal, (0, n_pad * step_ratio))
    down_nt = signal.shape[-1] // step_ratio
    # Contiguous input avoids Intel oneMKL DFTI errors on stride-0 expanded CPU tensors.
    sig_f = torch.fft.rfft(signal.contiguous(), norm="ortho")[..., : down_nt // 2 + 1]
    if freq_taper_frac > 0.0:
        sig_f = cosine_taper_end(sig_f, int(freq_taper_frac * sig_f.shape[-1]))
    if down_nt % 2 == 0 and sig_f.shape[-1] > 1:
        sig_f = zero_last_element_of_final_dimension(sig_f)
    if shift != 0.0:
        freqs = torch.fft.rfftfreq(
            signal.shape[-1], dtype=sig_f.real.dtype, device=signal.device
        )[: down_nt // 2 + 1]
        sig_f *= torch.exp(-1j * 2 * math.pi * freqs * shift)
    signal = irfft_grad_safe(sig_f, n=down_nt, norm="ortho") / math.sqrt(step_ratio)
    return signal[..., : signal.shape[-1] - n_pad] if n_pad > 0 else signal


def _critical_courant_number(accuracy: Accuracy, staggered: bool) -> float:
    table = _CRITICAL_COURANT_STAGGERED if staggered else _CRITICAL_COURANT_REGULAR
    if _is_bool(accuracy) or not isinstance(accuracy, int) or accuracy not in table:
        raise DeepwaveValueError(
            f"accuracy must be one of {sorted(table)}, got {accuracy!r}."
        )
    return table[accuracy]


def cfl_condition_n(
    grid_spacing: float | abc.Sequence[float],
    dt: float,
    max_vel: float,
    eps: float = 1e-15,
    courant_number: float | None = None,
) -> tuple[float, int]:
    """Calculates the time step interval to obey the CFL condition.

    The output time step will be a factor of the input time step.

    We use the maximum dt to calculate the integer factor
    (step_ratio) we need to divide the provided dt by to ensure it is
    less than or equal to this value.

    Units are the caller's own: any length unit and any time unit will do,
    as long as `grid_spacing`, `dt` and `max_vel` are expressed in the same
    pair. `step_ratio` and the Courant number are dimensionless, and
    `inner_dt` comes back in the unit `dt` was given in.

    Args:
        grid_spacing: The grid spacing in each spatial dimension, in the
            length unit `max_vel` is expressed in. Can be a
            single float (applied as the only entry) or a sequence of floats.
        dt: The time step interval, in the time unit `max_vel` is expressed
            in.
        max_vel: The maximum absolute wavespeed in the model, in
            `grid_spacing` units per `dt` unit.
        eps: Retained for call compatibility. Zero speed is handled explicitly,
            so this parameter no longer regularises the speed or changes the
            selected time step.
        courant_number: An optional Courant number to use instead of the
            conservative default (0.6). If None (the default), 0.6 is used.
            If given, it is
            the actual dimensionless Courant number the time step will target;
            a larger value gives a larger ``inner_dt`` (fewer internal steps).
            This function does not itself enforce an upper bound: a caller
            that needs to guarantee stability should compare it against
            :func:`deepwave.discretisation.critical_courant_number` first
            and raise if it is exceeded, which is what the propagators do
            while setting up a call.

    Returns:
        Tuple:

            - inner_dt: A time step interval that obeys the CFL
              condition, in the same time unit as `dt`.
            - step_ratio: The integer dt / inner_dt, dimensionless.

    """
    check_strict_float(eps, "eps", non_negative=True)
    spacings = _parse_float_seq(
        grid_spacing, 1, "grid_spacing must be a float or sequence of floats."
    )
    if not spacings:
        raise DeepwaveValueError("grid_spacing must not be empty.")
    for g in spacings:
        if not is_finite_float(g):
            raise DeepwaveValueError("grid_spacing elements must be finite.")
        if g <= 0:
            raise DeepwaveValueError("grid_spacing elements must be positive.")
    dt = check_strict_float(dt, "dt")
    if _is_bool(max_vel) or isinstance(max_vel, (str, bytes)):
        raise DeepwaveTypeError("max_vel must be a float.")
    try:
        max_vel = float(max_vel)
    except (TypeError, ValueError, OverflowError) as e:
        raise DeepwaveTypeError("max_vel must be a float.") from e
    if not is_finite_float(max_vel) or max_vel < 0:
        raise DeepwaveRuntimeError("max_vel must be finite and non-negative.")
    if courant_number is not None:
        courant_number = check_strict_float(
            courant_number, "courant_number", positive=True
        )
    c_max = _DEFAULT_COURANT_NUMBER if courant_number is None else courant_number
    if dt == 0 or max_vel == 0:
        return dt, 1

    min_dx = min(spacings)
    spatial_norm = math.hypot(*(min_dx / g for g in spacings))
    dt_m, dt_e = math.frexp(abs(dt))
    v_m, v_e = math.frexp(max_vel)
    dx_m, dx_e = math.frexp(min_dx)
    c_m, c_e = math.frexp(c_max)
    try:
        ratio = math.ldexp(
            dt_m * v_m * spatial_norm / dx_m / c_m, dt_e + v_e - dx_e - c_e
        )
    except OverflowError as e:
        raise DeepwaveValueError("The required CFL step ratio is too large.") from e
    step_ratio = max(1, math.ceil(ratio))
    inner_dt = dt / step_ratio
    if inner_dt == 0:
        raise DeepwaveValueError("The CFL-stable time step is too small to represent.")
    if step_ratio >= 20:
        _warn_once_per_cause(
            "cfl_step_ratio_extreme",
            f"dt~{_fmt_3sf(dt)} greatly exceeds the CFL-stable internal time step, so "
            f"Deepwave is taking step_ratio={step_ratio} internal steps per "
            "output sample. Substantially reduce dt, increase courant_number, "
            "or check max_vel/grid_spacing for a units mistake.",
            UserWarning,
            stacklevel=4,
        )
    elif step_ratio >= 8:
        _warn_once_per_cause(
            "cfl_step_ratio_mild",
            f"dt~{_fmt_3sf(dt)} exceeds the stable internal time step; Deepwave is "
            f"taking step_ratio={step_ratio} internal steps per output "
            f"sample (~{step_ratio}x compute). Reduce dt, or see "
            "courant_number/max_vel.",
            UserWarning,
            stacklevel=4,
        )
    return inner_dt, step_ratio


def cfl_condition(dy: float, dx: float, *args: Any, **kwargs: Any) -> tuple[float, int]:
    """Calculates the time step interval for 2D models.

    This is a convenience wrapper around `cfl_condition_n` for 2D models,
    and takes its units: any length unit and any time unit, as long as the
    grid spacings, `dt` and `max_vel` share the same pair.

    Args:
        dy: The grid spacing in the y-dimension, in the length unit
            `max_vel` is expressed in.
        dx: The grid spacing in the x-dimension, in the same unit as `dy`.
        *args: Additional positional arguments to pass to `cfl_condition_n`.
        **kwargs: Additional keyword arguments to pass to `cfl_condition_n`.

    Returns:
        Tuple:

            - inner_dt: A time step interval that obeys the CFL
              condition, in the same time unit as `dt`.
            - step_ratio: The integer dt / inner_dt, dimensionless.

    """
    return cfl_condition_n([dy, dx], *args, **kwargs)


def setup_pml(
    pml_width: abc.Sequence[int],
    pml_start: abc.Sequence[float],
    grid_spacing: float,
    dt: float,
    n: int,
    max_vel: float,
    dtype: torch.dtype,
    device: torch.device,
    pml_freq: float,
    start: float = 0.0,
    r_val: float = 0.001,
    n_power: int = 2,
    eps: float = 1e-9,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Creates a and b profiles for C-PML.

    Only the first fd_pad[0]+pml_width[0] and last fd_pad[1]+pml_width[1]
    elements of the profiles will be non-zero.

    Args:
        pml_width: List of two integers specifying the width of the PML
            region.
        pml_start: List of two floats specifying the coordinates (in grid
            cells) of the start of the PML regions.
        grid_spacing: Cell size along this axis, in distance units. Each face
            is normalised by its own physical PML width.
        dt: Time step interval.
        n: Integer specifying desired profile length, including fd_pad and
           pml_width.
        max_vel: Maximum wave speed.
        dtype: PyTorch datatype to use.
        device: PyTorch device to use.
        pml_freq: The frequency value to use for the profile, usually the
            dominant frequency in the wavefield.
        start: Float specifying the coordinate (in grid cells) of the first
            element. Optional, default 0.
        r_val: The target reflection coefficient, in (0, 1]. Default 0.001.
        n_power: The non-negative polynomial degree. Default 2.
        eps: Retained for call compatibility. An exactly zero denominator is
            handled explicitly, without imposing a unit-dependent damping floor.

    Returns:
        A tuple containing the a and b profiles as Tensors.

    """
    del eps
    if not is_finite_float(grid_spacing) or grid_spacing <= 0:
        raise DeepwaveValueError("PML grid_spacing must be finite and positive.")
    if not is_finite_float(dt):
        raise DeepwaveValueError("PML dt must be finite.")
    if not all(is_finite_float(v) and v >= 0 for v in (max_vel, pml_freq)):
        raise DeepwaveValueError(
            "PML max_vel and pml_freq must be finite and non-negative."
        )
    if (
        _is_bool(r_val)
        or _is_bool(n_power)
        or not is_finite_float(r_val)
        or not is_finite_float(n_power)
        or not 0 < r_val <= 1
        or n_power < 0
    ):
        raise DeepwaveValueError("PML requires 0 < r_val <= 1 and finite n_power >= 0.")

    vel_scale = product_ratio_parts(max_vel, abs(dt), grid_spacing)
    freq_scale = product_ratio_parts(pml_freq, abs(dt), 1.0)
    scales = (vel_scale, freq_scale)
    bound = max(1.0, math.pi, abs((1 + n_power) * math.log(r_val)))
    finfo = torch.finfo(dtype)
    span = 0.0
    for width, iface in zip(pml_width, pml_start, strict=True):
        if width:
            # Under torch.compile(dynamic=True), ``iface`` can be a SymFloat
            # derived from a symbolic grid extent; PyTorch 2.4 rejects
            # ``math.remainder(SymFloat, 1.0)``. Grid interfaces are integer or
            # half-integer, so 0.5 is a conservative lower bound on the gap.
            gap = (
                0.5
                if _torch_is_compiling()
                else (abs(math.remainder(iface - start, 1.0)) or 1.0)
            )
            wl2 = math.log2(width)
            span = max(span, wl2 + n_power * max(0.0, wl2 - math.log2(gap)))
    if r_val < 1:
        span += max(0.0, -math.log2(-math.log(r_val)))
    low = math.frexp(finfo.tiny)[1] + 4 + math.ceil(span)
    high = math.frexp(finfo.max)[1] - 4 - math.ceil(math.log2(bound))
    logarithmic = any(m != 0 and not low <= e <= high for m, e in scales)
    work_dtype = torch.float64 if logarithmic else dtype
    sigma_s, alpha_s, active = pml_sigma_alpha(
        pml_width,
        pml_start,
        1.0,
        n,
        1.0,
        work_dtype,
        device,
        1.0,
        start,
        r_val,
        n_power,
        logarithmic=logarithmic,
    )
    if not logarithmic:
        sigma = sigma_s * math.ldexp(*vel_scale)
        alpha = alpha_s * math.ldexp(*freq_scale)
        total = sigma + alpha
        ratio = (sigma / torch.where(total == 0, torch.ones_like(total), total)).clamp(
            0, 1
        )
    else:
        v_log, f_log = (
            math.log(m) + e * math.log(2) if m else -math.inf for m, e in scales
        )
        s_log, a_log = sigma_s + v_log, alpha_s + f_log
        t_log = torch.logaddexp(s_log, a_log)
        safe_t = torch.where(torch.isneginf(t_log), torch.zeros_like(t_log), t_log)
        ratio = (s_log - safe_t).exp().clamp(0, 1)
        total = t_log.exp()
    a = torch.exp(-total)
    b = ratio * torch.expm1(-total).clamp(-1, 0)
    a[~active] = 0
    return a.to(dtype), b.to(dtype)


def setup_pml_sigma_alpha(
    pml_width: abc.Sequence[int],
    pml_start: abc.Sequence[float],
    grid_spacing: float,
    n: int,
    max_vel: float,
    dtype: torch.dtype,
    device: torch.device,
    pml_freq: float,
    start: float = 0.0,
    r_val: float = 0.001,
    n_power: int = 2,
) -> tuple[torch.Tensor, torch.Tensor]:
    sigma, alpha, _ = pml_sigma_alpha(
        pml_width,
        pml_start,
        grid_spacing,
        n,
        max_vel,
        dtype,
        device,
        pml_freq,
        start,
        r_val,
        n_power,
    )
    return sigma, alpha


def pml_sigma_alpha(
    pml_width: abc.Sequence[int],
    pml_start: abc.Sequence[float],
    grid_spacing: float,
    n: int,
    max_vel: float,
    dtype: torch.dtype,
    device: torch.device,
    pml_freq: float,
    start: float,
    r_val: float,
    n_power: int,
    *,
    logarithmic: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Polynomial C-PML damping and frequency-shift profiles for one axis."""
    x = torch.arange(start, start + n, device=device, dtype=dtype)
    zero = torch.zeros_like(x)
    absent = torch.full_like(x, -math.inf) if logarithmic else zero
    if not any(pml_width):
        return absent, absent.clone(), torch.zeros_like(x, dtype=torch.bool)
    fracs, damps = [], []
    for side, width in enumerate(pml_width):
        if width == 0:
            fracs.append(zero)
            damps.append(absent)
            continue
        dist = pml_start[side] - x if side == 0 else x - pml_start[side]
        frac = (dist / width).clamp(min=0, max=1)
        fracs.append(frac)
        if logarithmic:
            log_f = dist.clamp(min=0, max=width).log() - math.log(width)
            log_p = (
                torch.where(dist > 0, zero, absent) if n_power == 0 else n_power * log_f
            )
            log_s0 = (
                math.log1p(n_power)
                + math.log(max_vel)
                + math.log(-math.log(r_val))
                - math.log(2)
                - math.log(width)
                - math.log(grid_spacing)
                if max_vel > 0 and r_val < 1
                else -math.inf
            )
            damps.append(log_s0 + log_p)
        else:
            s0 = -(1 + n_power) * max_vel * math.log(r_val) / (2 * width * grid_spacing)
            prof = (frac != 0).to(dtype) if n_power == 0 else frac**n_power
            damps.append(s0 * prof)
    frac = torch.maximum(fracs[0], fracs[1])
    if logarithmic:
        log_a0 = math.log(math.pi) + math.log(pml_freq) if pml_freq else -math.inf
        return (
            torch.logaddexp(damps[0], damps[1]),
            log_a0 + torch.log1p(-frac),
            frac != 0,
        )
    return damps[0] + damps[1], math.pi * pml_freq * (1 - frac), frac != 0


def zero_interior(
    tensor: torch.Tensor,
    fd_pad: int | abc.Sequence[int],
    pml_width: abc.Sequence[int],
    dim: int,
) -> torch.Tensor:
    """Zeros out the interior region of a tensor.

    Args:
        tensor: The input torch.Tensor.
        fd_pad: The finite-difference padding. Can be an integer or a sequence
            of integers (e.g., [top, bottom, left, right] for 2D).
        pml_width: The width of the PML regions for each side
            (e.g., [top, bottom, left, right] for 2D).
        dim: The spatial dimension to zero.

    Returns:
        torch.Tensor: A new torch.Tensor with the interior region zeroed out.

    """
    shape = tensor.shape[1:]
    if isinstance(fd_pad, int):
        fd_pad = [fd_pad] * (2 * len(shape))
    sl = (slice(None),) * (dim + 1) + (
        slice(
            fd_pad[2 * dim] + pml_width[2 * dim],
            shape[dim] - pml_width[2 * dim + 1] - fd_pad[2 * dim + 1],
        ),
    )
    tensor[sl].fill_(0)
    return tensor


def zero_interior_box(
    tensor: torch.Tensor,
    fd_pad: int | abc.Sequence[int],
    pml_width: abc.Sequence[int],
) -> torch.Tensor:
    """Zeros the pure-interior box (interior along *every* spatial dim).

    Used by the multiaxial-PML (M-PML) elastic path: unlike the standard
    per-axis :func:`zero_interior` slabs, an M-PML memory variable is
    legitimately nonzero anywhere any axis is inside its PML (the cross-axis
    damping), so only the intersection of all axes' interiors may be zeroed.

    Args:
        tensor: The input torch.Tensor (batch dim first).
        fd_pad: The finite-difference padding (int or per-side sequence).
        pml_width: The width of the PML regions for each side.

    Returns:
        torch.Tensor: The tensor with the pure-interior box zeroed (in-place).

    """
    shape = tensor.shape[1:]
    if isinstance(fd_pad, int):
        fd_pad = [fd_pad] * (2 * len(shape))
    slices: list[slice] = [slice(None)]
    for d in range(len(shape)):
        s = fd_pad[2 * d] + pml_width[2 * d]
        e = shape[d] - pml_width[2 * d + 1] - fd_pad[2 * d + 1]
        if e <= s:
            return tensor
        slices.append(slice(s, e))
    tensor[tuple(slices)].fill_(0)
    return tensor
