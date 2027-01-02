"""Shared test helpers, imported by name -- NOT a pytest test module.

This file deliberately does not match pytest's ``test_*.py`` collection
pattern, so it is never collected as a suite of tests itself; it exists so
several test files can share one implementation of small, general-purpose
helpers (analytic Green's-function references, source/coordinate builders,
and cross-backend equivalence checks) instead of each keeping its own copy.

``tests/test_utils.py`` (which unit-tests these functions) imports them from
here, as do ``test_acoustic.py``, ``test_elastic.py``, ``test_scalar.py``,
``test_scalar_born.py``, and ``test_location_interpolation.py``.
"""

import math
from collections.abc import Callable, Sequence
from typing import Any

import scipy.special
import torch

import deepwave
import deepwave._engine.native as _dw_native
import deepwave._engine.spec as _dw_spec


def element_tensors(value: Any) -> list[torch.Tensor]:
    """The tensors held by one element of a propagator's output tuple.

    Every element is a ``torch.Tensor`` except ``auxiliary_state``, which is a
    ``deepwave.AuxiliaryState`` holding several. Returning a list either way
    lets a caller treat the output uniformly.
    """
    if isinstance(value, torch.Tensor):
        return [value]
    if isinstance(value, deepwave.AuxiliaryState):
        return list(value.values())
    raise TypeError(f"Unexpected propagator output element {type(value).__name__}.")


def output_tensors(out: Sequence[Any]) -> list[torch.Tensor]:
    """Every tensor of a propagator output, with the auxiliary state expanded."""
    tensors: list[torch.Tensor] = []
    for value in out:
        tensors.extend(element_tensors(value))
    return tensors


def receiver_tensors(out: Any, *, allow_empty: bool = False) -> list[torch.Tensor]:
    """Return every active receiver tensor from a propagator output.

    A receiver channel is considered active when its receiver-count axis
    (``shape[-2]``) is non-zero; this keeps zero-batch ``vmap`` outputs
    (``shape == (0, n_rec, nt)``) intact while rejecting unrequested channels
    such as ``receiver_amplitudes_x`` when only ``receiver_locations_p`` was
    passed. Raises ``AssertionError`` if no active receiver channel exists
    unless ``allow_empty=True``.
    """
    fields = getattr(out, "_names", None) or getattr(out, "_fields", None)
    recs: list[torch.Tensor] = []
    if fields is not None:
        for name, val in zip(fields, out, strict=True):
            if (
                "receiver_amplitudes" in name
                and isinstance(val, torch.Tensor)
                and val.ndim >= 2
                and val.shape[-2] > 0
            ):
                recs.append(val)
    elif isinstance(out, torch.Tensor):
        if out.ndim >= 2 and out.shape[-2] > 0:
            recs.append(out)
    else:
        recs.extend(
            val
            for val in out
            if isinstance(val, torch.Tensor) and val.ndim >= 2 and val.shape[-2] > 0
        )
    if not recs and not allow_empty:
        raise AssertionError(
            "Vacuous test: propagator output has no active receiver channel "
            f"(fields={fields})."
        )
    return recs


def primary_receiver(out: Any) -> torch.Tensor:
    """Return the primary active receiver tensor (preferring scattered on Born).

    Never silently returns an empty trailing ``receiver_amplitudes_x`` tensor;
    raises ``AssertionError`` when no receiver channel is active.
    """
    fields = getattr(out, "_names", None) or getattr(out, "_fields", None)
    if fields is not None:
        for prefix in ("sc_receiver_amplitudes", "receiver_amplitudes"):
            for name, val in zip(fields, out, strict=True):
                if (
                    name.startswith(prefix)
                    and isinstance(val, torch.Tensor)
                    and val.ndim >= 2
                    and val.shape[-2] > 0
                ):
                    return val
    return receiver_tensors(out)[0]


def all_zones_shape(
    ndim: int, accuracy: int, *, core: str | _dw_spec.CoreFamily = "any"
) -> tuple[int, ...]:
    """Minimum user-grid shape activating interior, all stencil zones, and PML slabs."""
    if isinstance(core, _dw_spec.CoreFamily):
        core_name = core.name.lower()
    elif isinstance(core, str):
        core_name = core
    else:
        raise TypeError(
            f"core must be a CoreFamily or str, got {type(core).__name__} ({core!r})."
        )
    pad = accuracy // 2
    if core_name == "elastic":
        base = 2 * pad + 3
    elif core_name == "staggered_scalar":
        base = 4 * pad + 2
    else:
        base = 6 * pad + 1
    return tuple(base + d for d in range(ndim))


def build_propagator_problem(
    prop: str,
    ndim: int,
    device: str | torch.device = "cpu",
    *,
    shape: tuple[int, ...] | None = None,
    nt: int = 4,
    n_shots: int = 2,
    n_src: int = 1,
    n_rec: int = 1,
    accuracy: int = 4,
    dtype: torch.dtype = torch.float64,
    pml_width: int | list[int] = 2,
    pml_freq: float = 10.0,
    boundary: str | list[str] | None = None,
    mpml_fraction: float | None = None,
    batched_mask: tuple[bool, ...] | None = None,
    max_vel: float | None = None,
    q_value: float | None = None,
    q_n_mechanisms: int = 1,
    q_band: tuple[float, float] = (5.0, 40.0),
    q_freq: float | None = None,
    channel_mode: str = "pressure",
    uniform_models: bool = False,
    amp_scale: float = 1.0,
    src_mode: str = "randn",
    requires_grad: bool = False,
    seed: int = 1000,
) -> tuple[list[torch.Tensor], dict[str, torch.Tensor], dict[str, Any]]:
    """Build deterministic models, sources, and kwargs for any of the 10 propagators.

    Shared factory used by combinatorial, storage, PML-slab, negative-``dt``,
    non-physical, and Revolve test suites to avoid duplicating per-propagator
    parameter boilerplate.

    Returns ``(pos_models, kw_models, call_kw)`` where ``kw_models`` holds
    optional keyword model tensors (Born perturbations and 3-D ``c66``) and
    ``call_kw`` holds source/receiver tensors, ``pml_width``, ``pml_freq``,
    ``accuracy``, and any requested ``boundary``/``mpml_fraction``/``q_*``
    arguments. Born perturbations are zeroed on the outer boundary rim so
    default runs emit no ``MigrationWarning``.
    """
    spec = _dw_spec.get_propagator_spec(prop)
    if shape is None:
        shape = all_zones_shape(ndim, accuracy, core=spec.core)

    g = torch.Generator(device="cpu").manual_seed(seed + 17 * ndim + len(prop))

    def _model(idx: int, base: float, spread: float) -> torch.Tensor:
        is_b = batched_mask[idx] if batched_mask and idx < len(batched_mask) else False
        mshape = (n_shots, *shape) if is_b else shape
        if uniform_models:
            t = torch.full(mshape, base, dtype=dtype)
        else:
            t = base + spread * torch.rand(mshape, generator=g, dtype=dtype)
        t = t.to(device)
        return t.requires_grad_(True) if requires_grad else t

    def _pert(idx: int, amp: float) -> torch.Tensor:
        is_b = batched_mask[idx] if batched_mask and idx < len(batched_mask) else False
        mshape = (n_shots, *shape) if is_b else shape
        t = torch.zeros(mshape, dtype=dtype)
        # Keep non-zero strictly in interior so Born calls emit no MigrationWarning.
        sl_in = (..., *(slice(1, max(2, s - 1)) for s in shape))
        if uniform_models:
            t[sl_in] = amp
        else:
            t[sl_in] = amp * torch.randn(t[sl_in].shape, generator=g, dtype=dtype)
        t = t.to(device)
        return t.requires_grad_(True) if requires_grad else t

    center = [s // 2 for s in shape]
    rec_base = [min(s - 2, s // 2 + 1) for s in shape]
    sl_rows = [
        [
            [max(1, c - 1) for c in center]
            if (s_idx % 2 == 1 and n_shots >= 2)
            else center
            for _ in range(n_src)
        ]
        for s_idx in range(n_shots)
    ]
    rl_rows = [
        [
            [
                min(shape[d] - 2, rec_base[d] + (r_idx if d == ndim - 1 else 0))
                for d in range(ndim)
            ]
            for r_idx in range(n_rec)
        ]
        for _ in range(n_shots)
    ]
    sl = (
        torch.tensor(sl_rows, dtype=torch.long, device=device)
        if n_shots > 0 and n_src > 0
        else torch.empty((n_shots, n_src, ndim), dtype=torch.long, device=device)
    )
    rl = (
        torch.tensor(rl_rows, dtype=torch.long, device=device)
        if n_shots > 0 and n_rec > 0
        else torch.empty((n_shots, n_rec, ndim), dtype=torch.long, device=device)
    )

    if src_mode == "ones":
        src = torch.full((n_shots, n_src, nt), amp_scale, dtype=dtype, device=device)
    else:
        src = (
            torch.randn((n_shots, n_src, nt), generator=g, dtype=dtype) * amp_scale
        ).to(device)
    if requires_grad:
        src = src.requires_grad_(True)

    kw: dict[str, Any] = {
        "pml_width": pml_width,
        "pml_freq": pml_freq,
        "accuracy": accuracy,
    }
    if boundary is not None:
        kw["boundary"] = boundary
    if mpml_fraction is not None:
        kw["mpml_fraction"] = mpml_fraction
    if max_vel is not None:
        kw["max_vel"] = max_vel

    pos_models: list[torch.Tensor] = []
    kw_models: dict[str, torch.Tensor] = {}

    # Choose source/receiver channels
    if channel_mode == "axis":
        elastic_ch = "x" if ndim == 1 else "y"
    else:
        elastic_ch = "pressure_rate"

    if prop == "scalar":
        pos_models = [_model(0, 1500.0, 200.0)]
        kw.update(source_amplitudes=src, source_locations=sl, receiver_locations=rl)
    elif prop == "scalar_born":
        pos_models = [_model(0, 1500.0, 200.0)]
        kw_models["dv"] = _pert(1, 50.0)
        kw.update(
            source_amplitudes=src,
            source_locations=sl,
            bg_receiver_locations=rl,
            sc_receiver_locations=rl,
        )
    elif prop == "acoustic":
        pos_models = [_model(0, 1500.0, 200.0), _model(1, 2000.0, 250.0)]
        kw.update(
            source_amplitudes_volume_rate=src,
            source_locations_volume_rate=sl,
            receiver_locations_p=rl,
        )
    elif prop == "acoustic_born":
        pos_models = [_model(0, 1500.0, 200.0), _model(1, 2000.0, 250.0)]
        kw_models["dv"] = _pert(2, 40.0)
        kw_models["drho"] = _pert(3, 50.0)
        kw.update(
            source_amplitudes_volume_rate=src,
            source_locations_volume_rate=sl,
            bg_receiver_locations_p=rl,
            sc_receiver_locations_p=rl,
        )
    elif prop == "viscoacoustic":
        q_t = (
            torch.full(shape, q_value, dtype=dtype, device=device)
            if q_value is not None
            else _model(2, 25.0, 15.0)
        )
        if q_value is not None and requires_grad:
            q_t = q_t.requires_grad_(True)
        pos_models = [_model(0, 1500.0, 200.0), _model(1, 2000.0, 250.0), q_t]
        if q_n_mechanisms == 1:
            kw["q_freq"] = q_freq if q_freq is not None else pml_freq
        else:
            kw["q_n_mechanisms"] = q_n_mechanisms
            kw["q_band"] = q_band
        kw.update(
            source_amplitudes_pressure_rate=src,
            source_locations_pressure_rate=sl,
            receiver_locations_p=rl,
        )
    elif prop == "acoustic_vti":
        pos_models = [
            _model(0, 4.5e9, 4.0e8),
            _model(1, 1.5e9, 2.0e8),
            _model(2, 3.8e9, 3.0e8),
            _model(3, 4.5e-4, 5.0e-5),
        ]
        kw.update(
            source_amplitudes_pressure_rate=src,
            source_locations_pressure_rate=sl,
            receiver_locations_p=rl,
        )
    elif prop == "elastic":
        pos_models = [
            _model(0, 2.0e9, 3.0e8),
            _model(1, 1.0e9, 2.0e8),
            _model(2, 4.5e-4, 5.0e-5),
        ]
        rec_ch = "p" if elastic_ch == "pressure_rate" else elastic_ch
        kw[f"source_amplitudes_{elastic_ch}"] = src
        kw[f"source_locations_{elastic_ch}"] = sl
        kw[f"receiver_locations_{rec_ch}"] = rl
    elif prop == "elastic_born":
        pos_models = [
            _model(0, 2.0e9, 3.0e8),
            _model(1, 1.0e9, 2.0e8),
            _model(2, 4.5e-4, 5.0e-5),
        ]
        kw_models["dlamb"] = _pert(3, 1.0e8)
        kw_models["dmu"] = _pert(4, 5.0e7)
        kw_models["dbuoyancy"] = _pert(5, 2.0e-5)
        rec_ch = "p" if elastic_ch == "pressure_rate" else elastic_ch
        kw[f"source_amplitudes_{elastic_ch}"] = src
        kw[f"source_locations_{elastic_ch}"] = sl
        kw[f"bg_receiver_locations_{rec_ch}"] = rl
        kw[f"sc_receiver_locations_{rec_ch}"] = rl
    elif prop == "elastic_vti":
        pos_models = [
            _model(0, 4.5e9, 4.0e8),
            _model(1, 1.5e9, 2.0e8),
            _model(2, 3.8e9, 3.0e8),
            _model(3, 1.1e9, 1.5e8),
            _model(4, 4.5e-4, 5.0e-5),
        ]
        if ndim == 3:
            kw_models["c66"] = _model(5, 1.3e9, 1.5e8)
        rec_ch = "p" if elastic_ch == "pressure_rate" else elastic_ch
        kw[f"source_amplitudes_{elastic_ch}"] = src
        kw[f"source_locations_{elastic_ch}"] = sl
        kw[f"receiver_locations_{rec_ch}"] = rl
    elif prop == "viscoelastic":
        qk_t = (
            torch.full(shape, q_value, dtype=dtype, device=device)
            if q_value is not None
            else _model(3, 30.0, 15.0)
        )
        qs_t = (
            torch.full(shape, q_value, dtype=dtype, device=device)
            if q_value is not None
            else _model(4, 22.0, 12.0)
        )
        if q_value is not None and requires_grad:
            qk_t = qk_t.requires_grad_(True)
            qs_t = qs_t.requires_grad_(True)
        pos_models = [
            _model(0, 2.0e9, 3.0e8),
            _model(1, 1.0e9, 2.0e8),
            _model(2, 4.5e-4, 5.0e-5),
            qk_t,
            qs_t,
        ]
        if q_n_mechanisms == 1:
            kw["q_freq"] = q_freq if q_freq is not None else pml_freq
        else:
            kw["q_n_mechanisms"] = q_n_mechanisms
            kw["q_band"] = q_band
        rec_ch = "p" if elastic_ch == "pressure_rate" else elastic_ch
        kw[f"source_amplitudes_{elastic_ch}"] = src
        kw[f"source_locations_{elastic_ch}"] = sl
        kw[f"receiver_locations_{rec_ch}"] = rl
    else:
        raise ValueError(prop)

    return pos_models, kw_models, kw


def assert_strict_parity(
    actual: torch.Tensor,
    expected: torch.Tensor,
    *,
    rtol: float = 1e-11,
    zero_atol: float = 0.0,
    require_nonzero: bool = False,
    min_nonzero_fraction: float | None = None,
    label: str = "",
) -> None:
    """Assert strict relative parity with no unscaled ``1.0`` floor or ``atol``.

    Elastic/VTI/viscoelastic stiffness moduli are O(1e9..1e10 Pa) while test
    sources are O(1), so exact stiffness gradients have magnitudes O(1e-14..1e-33)
    and buoyancy gradients O(1e-12..1e-19). Comparing against
    ``max(|ref|, 1.0) * 1e-11`` or a fixed ``atol=1e-11`` makes those checks
    completely vacuous (an all-zero or sign-flipped gradient would pass).

    Here the tolerance is strictly ``rtol * max(|expected|)`` whenever
    ``expected`` is non-zero, and ``zero_atol`` (default ``0.0``) when
    ``expected`` is identically zero.
    """
    prefix = f"{label}: " if label else ""
    assert actual.shape == expected.shape, (
        f"{prefix}shape mismatch {tuple(actual.shape)} != {tuple(expected.shape)}"
    )
    if expected.numel() == 0:
        return
    assert bool(torch.isfinite(actual).all()), f"{prefix}actual contains NaN/Inf"
    assert bool(torch.isfinite(expected).all()), f"{prefix}expected contains NaN/Inf"
    ref_max = float(expected.abs().max().item())
    diff = float((actual - expected).abs().max().item())
    if require_nonzero:
        assert ref_max > 0.0, (
            f"{prefix}vacuous parity check: expected tensor is identically zero"
        )
    if min_nonzero_fraction is not None:
        nz_frac = float((expected != 0).sum().item()) / expected.numel()
        assert nz_frac >= min_nonzero_fraction, (
            f"{prefix}only {nz_frac:.1%} of expected entries are non-zero "
            f"(required >= {min_nonzero_fraction:.1%})"
        )
    if ref_max == 0.0:
        assert diff <= zero_atol, (
            f"{prefix}expected all zeros, got max(|actual|)={diff:.3e} "
            f"> {zero_atol:.3e}"
        )
        return
    rel = diff / ref_max
    assert rel <= rtol, (
        f"{prefix}max_diff={diff:.3e}, ref_max={ref_max:.3e}, "
        f"rel_err={rel:.3e} > rtol={rtol:.3e}"
    )


def elements_equal(a: Any, b: Any) -> bool:
    """``torch.equal`` extended to an ``auxiliary_state`` element."""
    tensors_a = element_tensors(a)
    tensors_b = element_tensors(b)
    if isinstance(a, deepwave.AuxiliaryState) != isinstance(b, deepwave.AuxiliaryState):
        return False
    if isinstance(a, deepwave.AuxiliaryState) and a.names != b.names:
        return False
    return len(tensors_a) == len(tensors_b) and all(
        torch.equal(x, y) for x, y in zip(tensors_a, tensors_b, strict=True)
    )


def c_backend_available(
    propagator: str,
    ndim: int = 2,
    direction: str = "forward",
    accuracy: int = 2,
    dtype: torch.dtype = torch.float64,
    device: torch.device | None = None,
) -> bool:
    """Whether the compiled ``propagator`` symbols exist in the loaded DLL.

    A single parametrised implementation of the ``_c_backend_available()``
    helper that ``test_elastic_vti.py`` and ``test_viscoacoustic.py`` each used
    to define separately (identical except for the propagator name).
    """
    del direction
    if device is None:
        device = torch.device("cpu")
    try:
        spec = _dw_spec.get_propagator_spec(propagator)
        _dw_native.validate_compiled_target(spec, ndim, accuracy, dtype, device)
    except (AttributeError, KeyError, ValueError, RuntimeError):
        return False
    return bool(spec.has_compiled_backend)


def _shift(f: torch.Tensor, t_shift: float) -> torch.Tensor:
    """Shift a 1D tensor by a fractional amount in time."""
    nt = len(f)
    w = torch.fft.rfftfreq(nt, 1.0)
    fw = torch.fft.rfft(f)
    fw_shifted = fw * torch.exp(-1j * 2 * torch.pi * w * t_shift)
    return torch.fft.irfft(fw_shifted, nt)


def direct_1d(
    x: torch.Tensor,
    x_s: torch.Tensor,
    dx: torch.Tensor,
    dt: int | float,
    c: int | float,
    f: torch.Tensor,
) -> torch.Tensor:
    """Calculate receiver data using the 1D Green's function."""
    r = torch.abs(x - x_s).item() * dx.item()
    t_shift = r / c / dt
    # The analytical solution involves a scaled, time-shifted,
    # cumulative sum of the source.
    f_cumsum = torch.cumsum(f, dim=0)
    f_shifted_cumsum = _shift(f_cumsum, t_shift)
    return f_shifted_cumsum * dx.item() * dt * c / 2


def direct_2d_approx(
    x: torch.Tensor,
    x_s: torch.Tensor,
    dx: torch.Tensor,
    dt: int | float,
    c: int | float,
    f: torch.Tensor,
) -> torch.Tensor:
    """Calculates the 2D Green's function approximation for wavefield at a location.

    This function uses an approximation of the 2D Green's function to calculate the
    wavefield at a given location due to the given source.
    """
    if not isinstance(x, torch.Tensor):
        raise TypeError("x must be a torch.Tensor.")
    if x.ndim != 1 or x.shape[0] != 2:
        raise RuntimeError("x must be a 1D Tensor of length 2.")
    if not isinstance(x_s, torch.Tensor):
        raise TypeError("x_s must be a torch.Tensor.")
    if x_s.ndim != 1 or x_s.shape[0] != 2:
        raise RuntimeError("x_s must be a 1D Tensor of length 2.")
    if not isinstance(dx, torch.Tensor):
        raise TypeError("dx must be a torch.Tensor.")
    if dx.ndim != 1 or dx.shape[0] != 2:
        raise RuntimeError("dx must be a 1D Tensor of length 2.")
    if not isinstance(dt, (int, float)):
        raise TypeError("dt must be a number.")
    if dt <= 0:
        raise ValueError("dt must be positive.")
    if not isinstance(c, (int, float)):
        raise TypeError("c must be a number.")
    if c <= 0:
        raise ValueError("c must be positive.")
    if not isinstance(f, torch.Tensor):
        raise TypeError("f must be a torch.Tensor.")
    if f.ndim != 1:
        raise RuntimeError("f must be a 1D Tensor.")

    r = torch.norm(x.double() * dx - x_s.double() * dx).item()
    nt = len(f)
    w = torch.fft.rfftfreq(nt, dt)
    fw = torch.fft.rfft(f)
    h = scipy.special.hankel1(0, -2 * math.pi * w.numpy() * r / c)
    g = 1j / 4 * torch.tensor(h)
    g[0] = 0
    s = g * fw * torch.prod(dx).item()
    return torch.fft.irfft(s, nt)


def direct_3d(
    x: torch.Tensor,
    x_s: torch.Tensor,
    dx: torch.Tensor,
    dt: float,
    c: float,
    f: torch.Tensor,
) -> torch.Tensor:
    """Calculate receiver data using the 3D Green's function."""
    r = torch.norm(x.double() * dx - x_s.double() * dx).item()
    t_shift = (r / c) / dt
    return torch.prod(dx) / 4 / torch.pi / r * _shift(f, t_shift)


def scattered(
    x: torch.Tensor,
    x_s: torch.Tensor,
    x_p: torch.Tensor,
    dx: torch.Tensor,
    dt: int | float,
    c: int | float,
    dc: int | float,
    f: torch.Tensor,
    ndim: int,
) -> torch.Tensor:
    """Calculate the scattered wavefield at a given location."""
    if not isinstance(x, torch.Tensor):
        raise TypeError("x must be a torch.Tensor.")
    if x.ndim != 1 or x.shape[0] != ndim:
        raise RuntimeError("x must be a 1D Tensor of length ndim.")
    if not isinstance(x_s, torch.Tensor):
        raise TypeError("x_s must be a torch.Tensor.")
    if x_s.ndim != 1 or x_s.shape[0] != ndim:
        raise RuntimeError("x_s must be a 1D Tensor of length ndim.")
    if not isinstance(x_p, torch.Tensor):
        raise TypeError("x_p must be a torch.Tensor.")
    if x_p.ndim != 1 or x_p.shape[0] != ndim:
        raise RuntimeError("x_p must be a 1D Tensor of length ndim.")
    if not isinstance(dx, torch.Tensor):
        raise TypeError("dx must be a torch.Tensor.")
    if dx.ndim != 1 or dx.shape[0] != ndim:
        raise RuntimeError("dx must be a 1D Tensor of length ndim.")
    if not isinstance(dt, (int, float)):
        raise TypeError("dt must be a number.")
    if dt <= 0:
        raise ValueError("dt must be positive.")
    if not isinstance(c, (int, float)):
        raise TypeError("c must be a number.")
    if c <= 0:
        raise ValueError("c must be positive.")
    if not isinstance(dc, (int, float)):
        raise TypeError("dc must be a number.")
    if not isinstance(f, torch.Tensor):
        raise TypeError("f must be a torch.Tensor.")
    if f.ndim != 1:
        raise RuntimeError("f must be a 1D Tensor.")
    if not isinstance(ndim, int):
        raise TypeError("ndim must be an integer.")
    if ndim < 1 or ndim > 3:
        raise ValueError("ndim must be 1, 2, or 3.")

    if ndim == 1:
        direct = direct_1d
    elif ndim == 2:
        direct = direct_2d_approx
    else:
        direct = direct_3d

    u_p = direct(x_p, x_s, dx, dt, c, f)
    du_pdt2 = _second_deriv(u_p, dt)
    return 2 * dc / c**3 * direct(x, x_p, dx, dt, c, du_pdt2)


def _second_deriv(arr: torch.Tensor, dt: int | float) -> torch.Tensor:
    """Calculate the second derivative."""
    if not isinstance(arr, torch.Tensor):
        raise TypeError("arr must be a torch.Tensor.")
    if arr.ndim != 1:
        raise RuntimeError("arr must be a 1D Tensor.")
    if arr.numel() < 3:
        raise ValueError(
            "arr must have at least 3 elements for second derivative calculation.",
        )
    if not isinstance(dt, (int, float)):
        raise TypeError("dt must be a number.")
    if dt <= 0:
        raise ValueError("dt must be positive.")

    d2dt2 = torch.zeros_like(arr)
    d2dt2[1:-1] = (arr[2:] - 2 * arr[1:-1] + arr[:-2]) / dt**2
    d2dt2[0] = d2dt2[1]
    d2dt2[-1] = d2dt2[-2]
    return d2dt2


def assert_compiled_matches_eager_forward_and_grad(
    f, args, compiled_backend="compiled", tol=1e-6
):
    """Compare compiled- vs eager-backend forward output and full gradient tuple.

    Checks both the forward output and every input gradient using scale-free
    ``assert_strict_parity(..., require_nonzero=True)`` (no fixed ``atol`` or
    unscaled floor) and returns the compiled-side gradient tuple ``g_c`` so
    callers can reuse it for a downstream check. ``f`` must accept
    ``(*args, backend)`` and return a tensor to sum before differentiating.
    ``compiled_backend`` is the value passed for the non-eager side (usually
    the default ``"compiled"``; some call sites pass an explicit non-default
    mode instead, so this is a parameter, not hardcoded).
    """
    out_c = f(*args, compiled_backend)
    g_c = torch.autograd.grad(out_c.sum(), args)
    args2 = tuple(a.detach().requires_grad_(True) for a in args)
    out_e = f(*args2, "eager")
    g_e = torch.autograd.grad(out_e.sum(), args2)
    assert_strict_parity(
        out_c, out_e, rtol=tol, require_nonzero=True, label="compiled_vs_eager/fwd"
    )
    for idx, (a, b) in enumerate(zip(g_c, g_e, strict=True)):
        assert_strict_parity(
            a,
            b,
            rtol=tol,
            require_nonzero=True,
            label=f"compiled_vs_eager/grad[{idx}]",
        )
    return g_c


def assert_compiled_matches_eager_forward_and_grad_on_device(
    f, args, device, compiled_backend="compiled", tol=1e-6
):
    """Device sibling of ``assert_compiled_matches_eager_forward_and_grad``.

    ``f`` must accept ``(*args, backend, dev="cpu")``: the compiled
    side runs on ``device``; the eager side always runs on CPU, and
    compiled-side outputs/gradients are moved to CPU before comparison.
    Returns the (still ``device``-resident) compiled-side gradient tuple
    ``g_c`` so callers can reuse it for a downstream check.
    """
    out_c = f(*args, compiled_backend, device)
    g_c = torch.autograd.grad(out_c.sum(), args)
    args2 = tuple(a.detach().requires_grad_(True) for a in args)
    out_e = f(*args2, "eager")
    g_e = torch.autograd.grad(out_e.sum(), args2)
    assert_strict_parity(
        out_c.cpu(),
        out_e,
        rtol=tol,
        require_nonzero=True,
        label=f"compiled_vs_eager({device})/fwd",
    )
    for idx, (a, b) in enumerate(zip(g_c, g_e, strict=True)):
        assert_strict_parity(
            a.cpu(),
            b,
            rtol=tol,
            require_nonzero=True,
            label=f"compiled_vs_eager({device})/grad[{idx}]",
        )
    return g_c


def run_checkpoint_equivalence(
    model: torch.Tensor,
    call: Callable[[torch.Tensor], tuple[torch.Tensor, ...]],
    use_reentrant: bool,
    atol: float = 0.0,
    rtol: float = 1e-5,
) -> None:
    """Assert that ``torch.utils.checkpoint`` does not change a gradient.

    This is a regression guard for issue #120, where wrapping a propagator in
    ``torch.utils.checkpoint`` (the pattern in ``docs/example_checkpointing.py``)
    silently produced a wrong gradient. ``call(m)`` runs a propagator and
    returns its tuple of output Tensors; the gradient of the sum of squares of
    those outputs w.r.t. ``model`` must be identical whether or not the call is
    wrapped in a checkpoint, because checkpointing only trades compute for
    memory.

    It catches the two ways of breaking checkpointing:

    * A propagator returning a ``list`` rather than a ``tuple``. Reentrant
      checkpoint wraps the call in an autograd ``Function`` whose outputs only
      get ``requires_grad`` propagated when forward returns a Tensor or a tuple
      of Tensors, so a list detaches every output and ``backward`` raises here.
    * A ``backward`` that reads ``ctx.saved_tensors`` more than once, which
      makes the non-reentrant checkpoint unpack hook raise.

    The loss covers the tensors held in ``auxiliary_state`` only under
    ``use_reentrant=False``. Under ``use_reentrant=True`` the reentrant
    implementation re-attaches only the top-level ``Tensor`` elements of the
    return, so those tensors come back detached and would contribute a
    constant to the checkpointed loss and a gradient to the reference one --
    the documented behaviour, pinned by
    ``tests/test_auxiliary_state.py``'s reentrant tests, not a regression for
    this helper to catch.
    """
    import torch.utils.checkpoint

    def grad(checkpointed: bool) -> torch.Tensor:
        leaf = model.clone().requires_grad_(True)
        if checkpointed:
            outputs = torch.utils.checkpoint.checkpoint(
                call, leaf, use_reentrant=use_reentrant
            )
        else:
            outputs = call(leaf)
        tensors = (
            [o for o in outputs if isinstance(o, torch.Tensor)]
            if use_reentrant
            else output_tensors(outputs)
        )
        loss = sum((tensor**2).sum() for tensor in tensors)
        loss.backward()
        assert leaf.grad is not None
        return leaf.grad.clone()

    reference = grad(checkpointed=False)
    checkpointed = grad(checkpointed=True)
    # A non-trivial reference gradient ensures the comparison is meaningful.
    assert reference.norm() > 0
    if atol == 0.0:
        assert_strict_parity(
            checkpointed,
            reference,
            rtol=rtol,
            require_nonzero=True,
            label="checkpoint gradient",
        )
        return
    if not torch.allclose(reference, checkpointed, atol=atol, rtol=rtol):
        error = (reference - checkpointed).abs()
        limit = atol + rtol * reference.abs()
        indices = (error > limit).nonzero(as_tuple=False)[:8]
        details = [
            (
                tuple(int(index) for index in row),
                float(reference[tuple(row)].item()),
                float(checkpointed[tuple(row)].item()),
            )
            for row in indices
        ]
        raise AssertionError(
            f"checkpoint gradient mismatches (index, expected, actual): {details}"
        )
    torch.testing.assert_close(reference, checkpointed, atol=atol, rtol=rtol)
