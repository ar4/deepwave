"""Input validation, warning helpers, functorch predicates, and docstring utilities."""

import contextlib
import functools
import math
import operator
from collections import abc
from collections.abc import Callable
from typing import Any, TypeVar, cast

import torch
import torch._C._functorch as _functorch

from deepwave._exceptions import (
    DeepwaveFloatingPointError,
    DeepwaveNotImplementedError,
    DeepwaveRuntimeError,
    DeepwaveTypeError,
    DeepwaveValueError,
    warn_at_user_call,
)
from deepwave.types import LocationsLike

_warned_once_causes: set[str] = set()
IGNORE_LOCATION = -1 << 31
_SUPPORTED_MODEL_DTYPES = (torch.float32, torch.float64)
_ANISOTROPIC_PROPAGATOR_NAMES = frozenset({"acoustic_vti", "elastic_vti"})
F = TypeVar("F", bound=Callable[..., Any])
_OnceDiffFn = TypeVar("_OnceDiffFn", bound=Callable[..., Any])


def _torch_is_compiling() -> bool:
    return bool(torch.compiler.is_compiling())


torch_is_compiling = _torch_is_compiling


def is_finite_float(value: float) -> bool:
    """True when ``value`` is neither NaN nor +/-Inf (Dynamo dynamic=True safe)."""
    return -math.inf < value < math.inf


# Version-independent typed wrappers for PyTorch APIs whose stub annotations
# differ across supported PyTorch releases (2.4 through 2.16+), keeping
# ``mypy --strict`` (with ``warn_unused_ignores`` and ``warn_redundant_casts``)
# clean without scattered ``# type: ignore`` comments.


def apply_autograd(func_cls: type[torch.autograd.Function], *args: Any) -> Any:
    """Invoke ``func_cls.apply(*args)`` with version-independent typing."""
    apply_fn: Any = func_cls.apply
    return apply_fn(*args)


def enable_grad() -> contextlib.AbstractContextManager[None]:
    """Return a ``torch.enable_grad()`` context manager."""
    fn: Any = torch.enable_grad
    ctx: contextlib.AbstractContextManager[None] = fn()
    return ctx


def compiler_disable(fn: F) -> F:
    """Typed wrapper around ``torch.compiler.disable``."""
    dec: Any = torch.compiler.disable
    wrapped: F = dec(fn)
    return wrapped


def assume_constant_result(fn: F) -> F:
    """Typed wrapper around ``torch.compiler.assume_constant_result``."""
    # PyTorch 2.4's OutputGraph.register_attr_or_module stores the folded
    # constant in ``global_scope[module_key_name(fn.__code__.co_name)]``
    # without checking whether that key already exists in ``global_scope``,
    # clobbering any module global imported under ``fn.__name__``. Prefixing
    # the wrapper's ``co_name`` avoids colliding with live module bindings.
    dec: Any = torch.compiler.assume_constant_result

    def _dw_const(*args: Any, **kwargs: Any) -> Any:
        return fn(*args, **kwargs)

    _dw_const.__code__ = _dw_const.__code__.replace(co_name=f"_dw_const_{fn.__name__}")
    wrapped: F = dec(functools.wraps(fn)(_dw_const))
    return wrapped


def custom_op(
    name: str, *, mutates_args: tuple[str, ...] | str = ()
) -> Callable[[Callable[..., Any]], Any]:
    """Typed wrapper around ``torch.library.custom_op``."""
    dec: Any = torch.library.custom_op
    wrapper: Callable[[Callable[..., Any]], Any] = dec(name, mutates_args=mutates_args)
    return wrapper


def register_fake(op: Any) -> Callable[[F], F]:
    """Typed wrapper around ``CustomOpDef.register_fake``."""
    reg: Any = op.register_fake

    def _decorator(fn: F) -> F:
        reg(fn)
        return fn

    return _decorator


def is_current_stream_capturing() -> bool:
    """Typed wrapper around ``torch.cuda.is_current_stream_capturing()``."""
    fn: Any = torch.cuda.is_current_stream_capturing
    return bool(fn())


def record_cuda_event(device: torch.device, stream: Any | None = None) -> Any:
    """Create and record a CUDA event on ``stream`` (or current stream)."""
    event_cls: Any = torch.cuda.Event
    event: Any = event_cls()
    target_stream = torch.cuda.current_stream(device) if stream is None else stream
    event.record(target_stream)
    return event


def make_dual(primal: torch.Tensor, tangent: torch.Tensor) -> torch.Tensor:
    """Typed wrapper around ``torch.autograd.forward_ad.make_dual``."""
    fn: Any = torch.autograd.forward_ad.make_dual
    res: torch.Tensor = fn(primal, tangent)
    return res


def unpack_dual(tensor: torch.Tensor) -> Any:
    """Typed wrapper around ``torch.autograd.forward_ad.unpack_dual``."""
    fn: Any = torch.autograd.forward_ad.unpack_dual
    return fn(tensor)


def broadcast_shapes(*shapes: tuple[int, ...]) -> tuple[int, ...]:
    """Typed wrapper around ``torch.broadcast_shapes``."""
    fn: Any = torch.broadcast_shapes
    return tuple(int(dim) for dim in fn(*shapes))


def broadcast_tensors(*tensors: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Typed wrapper around ``torch.broadcast_tensors``."""
    fn: Any = torch.broadcast_tensors
    res: tuple[torch.Tensor, ...] = tuple(fn(*tensors))
    return res


def _already_warned_once(cause: str) -> bool:
    return cause in _warned_once_causes


def _warn_once_per_cause(
    cause: str, message: str, category: type[Warning], stacklevel: int
) -> None:
    """Emit ``message`` at most once per process for ``cause``."""
    from deepwave import _plan

    probing = _plan.active_probe() is not None
    if not probing and cause in _warned_once_causes:
        return
    if not probing:
        _warned_once_causes.add(cause)
    warn_at_user_call(message, category, stacklevel + 1)


_warn_once = _warn_once_per_cause


def _round_3sf(x: float) -> float:
    if x == 0 or not is_finite_float(x):
        return x
    return round(x, 2 - math.floor(math.log10(abs(x))))


def _fmt_3sf(x: float) -> str:
    return "0" if x == 0 else f"{_round_3sf(x):g}"


def _is_bool(value: Any) -> bool:
    """True for Python ``bool`` and NumPy ``np.bool_`` scalars."""
    if isinstance(value, bool):
        return True
    if (
        isinstance(value, (int, float, complex, str, bytes, torch.Tensor))
        or value is None
    ):
        return False
    if _torch_is_compiling():
        return False
    cls = type(value)
    return cls.__name__ == "bool_" and cls.__module__ == "numpy"


def check_strict_bool(value: Any, name: str) -> bool:
    """Validate that ``value`` is strictly a Python ``bool``."""
    if not isinstance(value, bool):
        raise DeepwaveTypeError(f"{name} must be a bool, got {type(value).__name__}.")
    return value


def check_strict_int(
    value: Any,
    name: str,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    """Validate that ``value`` is strictly an ``int`` (no ``bool``/float)."""
    if _is_bool(value) or not isinstance(value, int):
        raise DeepwaveTypeError(f"{name} must be an int, got {type(value).__name__}.")
    if min_value is not None and value < min_value:
        raise DeepwaveValueError(f"{name} must be >= {min_value}, got {value}.")
    if max_value is not None and value > max_value:
        raise DeepwaveValueError(f"{name} must be <= {max_value}, got {value}.")
    return value


def check_q_n_mechanisms(value: Any, *, propagator: str | None = None) -> int:
    """Validate GSLS ``q_n_mechanisms`` is a positive integer (no bools)."""
    prefix = f"{propagator}: " if propagator else ""
    if _is_bool(value):
        raise DeepwaveTypeError(
            f"{prefix}q_n_mechanisms must be a positive integer, got {value!r}."
        )
    try:
        n_mech = operator.index(value)
    except TypeError as exc:
        raise DeepwaveTypeError(
            f"{prefix}q_n_mechanisms must be a positive integer, got {value!r}."
        ) from exc
    if n_mech < 1:
        raise DeepwaveValueError(f"{prefix}q_n_mechanisms must be >= 1, got {n_mech}.")
    return n_mech


def check_strict_float(
    value: Any,
    name: str,
    *,
    finite: bool = True,
    positive: bool = False,
    non_negative: bool = False,
    min_value: float | None = None,
    max_value: float | None = None,
) -> float:
    """Validate that ``value`` is a real numeric scalar (no ``bool``/``str``)."""
    if _is_bool(value) or isinstance(value, (str, bytes)):
        raise DeepwaveTypeError(
            f"{name} must be a real number, got {type(value).__name__}."
        )
    try:
        out = float(value)
    except OverflowError as exc:
        raise DeepwaveValueError(
            f"{name} is too large to represent as a float."
        ) from exc
    except (TypeError, ValueError) as exc:
        raise DeepwaveTypeError(
            f"{name} must be a real number, got {type(value).__name__}."
        ) from exc
    if finite and not is_finite_float(out):
        raise DeepwaveValueError(f"{name} must be finite, got {out}.")
    if positive and not (out > 0.0):
        raise DeepwaveValueError(f"{name} must be positive, got {out}.")
    if non_negative and not (out >= 0.0):
        raise DeepwaveValueError(f"{name} must be non-negative, got {out}.")
    if min_value is not None and out < min_value:
        raise DeepwaveValueError(f"{name} must be >= {min_value}, got {out}.")
    if max_value is not None and out > max_value:
        raise DeepwaveValueError(f"{name} must be <= {max_value}, got {out}.")
    return out


def masked_sqrt(x: torch.Tensor) -> torch.Tensor:
    """Differentiable square root returning 0 wherever ``x <= 0`` (keeps NaN)."""
    zero_or_neg = x <= 0
    return torch.where(
        zero_or_neg,
        torch.zeros_like(x),
        torch.sqrt(torch.where(zero_or_neg, torch.ones_like(x), x)),
    )


def validate_mpml_fraction(propagator: str, value: Any, ndim: int) -> float:
    """Validate multiaxial PML cross-damping fraction ``mpml_fraction in [0, 1)``."""
    out = check_strict_float(value, f"{propagator}: mpml_fraction", finite=False)
    if not (0.0 <= out < 1.0):
        raise DeepwaveValueError(
            f"{propagator}: mpml_fraction must be in [0, 1), got {out}."
        )
    if out > 0.0 and ndim < 2:
        raise DeepwaveValueError(
            f"{propagator}: mpml_fraction > 0 requires at least two spatial "
            f"dimensions, got {ndim}."
        )
    return out


def validate_unrelaxed_max_vel(
    propagator: str,
    max_vel: Any,
    max_model_vel: float,
    *,
    speed_label: str = "unrelaxed wave speed",
) -> float:
    """Validate explicit ``max_vel`` against the viscoelastic/viscoacoustic bound."""
    if _is_bool(max_vel) or isinstance(max_vel, (str, bytes)):
        raise DeepwaveTypeError(f"{propagator}: max_vel must be a float.")
    try:
        mv = float(max_vel)
    except (TypeError, ValueError, OverflowError) as exc:
        raise DeepwaveTypeError(f"{propagator}: max_vel must be a float.") from exc
    if not is_finite_float(mv) or mv < 0.0:
        raise DeepwaveValueError(
            f"{propagator}: max_vel must be finite and non-negative, got {mv}."
        )
    # Match discretise.set_max_vel's 1e-12 relative tolerance so passing an
    # exact computed unrelaxed speed does not fail from 1-ULP rounding.
    if mv < max_model_vel and not math.isclose(mv, max_model_vel, rel_tol=1e-12):
        raise DeepwaveValueError(
            f"{propagator}: max_vel must bound the {speed_label} "
            f"(at least {max_model_vel:.6g})."
        )
    return mv


class _ContiguousGrad(torch.autograd.Function):
    """Ensure backward grad_output is contiguous on CPU.

    PyTorch's CPU Intel oneMKL ``irfft`` backward crashes with
    ``DFTI ERROR: Inconsistent configuration parameters`` when given a
    stride-0 expanded ``grad_output`` (for example from ``.sum().backward()``
    or ``.mean().backward()``). Materialising a contiguous gradient on CPU
    prevents the crash while remaining transparent to higher-order AD,
    ``torch.func.vmap``, and ``torch.compile``.
    """

    @staticmethod
    def forward(x: torch.Tensor) -> torch.Tensor:
        return x.view_as(x)

    @staticmethod
    def setup_context(ctx: Any, inputs: tuple[Any, ...], output: torch.Tensor) -> None:
        del ctx, inputs, output

    @staticmethod
    def backward(  # pyright: ignore[reportIncompatibleMethodOverride]
        ctx: Any, grad_out: torch.Tensor
    ) -> torch.Tensor:
        del ctx
        return grad_out.contiguous() if grad_out.device.type == "cpu" else grad_out

    @staticmethod
    def vmap(
        info: Any, in_dims: tuple[int | None, ...], x: torch.Tensor
    ) -> tuple[torch.Tensor, int | None]:
        del info
        res: torch.Tensor = apply_autograd(_ContiguousGrad, x)
        return res, in_dims[0]


def irfft_grad_safe(
    spectrum: torch.Tensor,
    n: int | None = None,
    dim: int = -1,
    norm: str | None = None,
) -> torch.Tensor:
    """``torch.fft.irfft`` safe against CPU MKL stride-0 ``grad_output`` crashes."""
    out: torch.Tensor = torch.fft.irfft(spectrum, n=n, dim=dim, norm=norm)
    if out.device.type == "cpu" and out.requires_grad and not _torch_is_compiling():
        # Forward-mode AD (jvp) never invokes irfft backward, and AOTAutograd /
        # TorchInductor already materialises contiguous backward buffers while
        # Dynamo cannot trace setup_context-style autograd Functions.
        in_fwd_ad = unpack_dual(out).tangent is not None
        if not in_fwd_ad:
            out = apply_autograd(_ContiguousGrad, out)
    return out


def check_callback_frequency(callback_frequency: int) -> None:
    if _is_bool(callback_frequency) or not isinstance(callback_frequency, int):
        raise DeepwaveTypeError("callback_frequency must be an int.")
    if callback_frequency <= 0:
        raise DeepwaveValueError("callback_frequency must be positive.")


def check_requires_grad_flag(requires_grad: bool, name: str) -> None:
    if not isinstance(requires_grad, bool):
        raise DeepwaveTypeError(
            f"{name}_requires_grad must be bool, got {type(requires_grad).__name__}"
        )


def make_model_parameter(
    model: torch.Tensor, requires_grad: bool, name: str
) -> torch.nn.Parameter:
    check_requires_grad_flag(requires_grad, name)
    if not isinstance(model, torch.Tensor):
        raise DeepwaveTypeError(f"{name} must be a torch.Tensor.")
    if requires_grad and not model.is_floating_point():
        raise DeepwaveTypeError(
            f"{name} must have a floating-point dtype when requires_grad=True, "
            f"got {model.dtype}."
        )
    return torch.nn.Parameter(model, requires_grad=requires_grad)


MODEL_OWNERSHIP_DOC = """Model ownership and gradients
    Every model tensor given to the constructor is wrapped in a new
    ``torch.nn.Parameter`` that this module owns. The Parameter is a
    distinct leaf tensor that *shares storage* with the tensor you
    passed in: it is not a copy, so an in-place edit of one is visible
    in the other, but it is not the same object. Gradients therefore
    accumulate on the module's own attribute (``module.<model>.grad``)
    and never on the tensor you passed in. A model requires a gradient
    only if you ask for one, through the constructor's ``requires_grad``
    argument or by calling ``module.<model>.requires_grad_(True)``
    afterwards; hand ``module.parameters()`` to a ``torch.optim``
    optimiser as usual. An optional model left as ``None`` is not a
    Parameter at all, so it appears in neither ``parameters()`` nor
    ``state_dict()``; assigning a tensor to that attribute later stores
    a plain tensor rather than registering a Parameter, so it stays out
    of ``parameters()`` and ``state_dict()`` (and out of any checkpoint)
    -- give the model to the constructor, or wrap it yourself in
    ``torch.nn.Parameter``. Because the module owns a *leaf* Parameter, it
    cannot carry an upstream autograd graph: if the model is itself
    produced by another operation -- a network mapping a latent vector
    to a wavespeed, a reparameterisation, a smoothing filter -- wrapping
    it in a module severs that graph and no gradient reaches the
    producer. Use the functional interface for anything
    graph-producing; it takes the model as an ordinary tensor argument
    and backpropagates through it."""


def resolve_requires_grad(
    requires_grad: bool | abc.Sequence[str] | None,
    owned: abc.Sequence[str],
    supplied: abc.Sequence[str],
    individual: abc.Mapping[str, bool | None],
    class_name: str,
) -> dict[str, bool]:
    """Resolves a constructor's ``requires_grad`` argument to a flag per model.

    Args:
        requires_grad: The one-argument form: ``None`` (defer entirely to the
            individual flags), ``True``/``False`` (every model this instance
            owns, or none of them), or a sequence of model names.
        owned: Every model name this class can own, in constructor order.
        supplied: The subset of ``owned`` that was actually given a tensor;
            an optional model left as ``None`` is not owned by the instance
            and so cannot be named.
        individual: The ``<model>_requires_grad`` flags this class accepts,
            by model name, with ``None`` for a flag the caller did not pass.
            Every propagator ``Module`` offers one per model it can own, so
            this covers all of ``owned``; it is keyed by the *public* model
            names, which is what the constructor takes.
        class_name: The Module class name, for error messages.

    Returns:
        One flag per name in ``owned``.

    Raises:
        ValueError: If ``requires_grad`` is combined with an explicitly
            given individual flag, names a model this class does not have,
            or names an optional model that was not supplied.
        TypeError: If ``requires_grad`` is neither a bool, a sequence of
            strings, nor ``None``.
    """
    for name, flag in individual.items():
        if flag is not None:
            check_requires_grad_flag(flag, name)
            if name not in supplied:
                raise DeepwaveValueError(
                    f"{name}_requires_grad was given, but no {name} was given "
                    f"to {class_name}, so this module does not own one."
                )
    if requires_grad is None:
        return {name: bool(individual.get(name)) for name in owned}
    conflicting = sorted(n for n, flag in individual.items() if flag is not None)
    if conflicting:
        raise DeepwaveValueError(
            f"Pass only requires_grad, not both requires_grad and "
            f"{conflicting[0]}_requires_grad."
        )
    if isinstance(requires_grad, bool):
        chosen = set(supplied) if requires_grad else set()
    elif isinstance(requires_grad, str) or not isinstance(requires_grad, abc.Sequence):
        raise DeepwaveTypeError(
            "requires_grad must be a bool, a sequence of model names, or "
            f"None, got {type(requires_grad).__name__}."
        )
    else:
        chosen = set()
        for name in requires_grad:
            if name not in owned:
                valid = ", ".join(repr(m) for m in owned)
                raise DeepwaveValueError(
                    f"{class_name} has no model {name!r}; requires_grad may "
                    f"name any of: {valid}."
                )
            if name not in supplied:
                raise DeepwaveValueError(
                    f"requires_grad names {name!r}, but no {name} was given "
                    f"to {class_name}, so this module does not own one."
                )
            chosen.add(name)
    return {name: name in chosen for name in owned}


SHARED_PROPAGATOR_ARGS_DOC: dict[str, str] = {
    "grid_spacing": (
        "    grid_spacing: Spatial cell size (a float for isotropic spacing or a\n"
        "        length-``ndim`` sequence). Deepwave is unit-agnostic: use one\n"
        "        consistent system of units across models, ``grid_spacing``, and\n"
        "        ``dt`` (see :doc:`/units`)."
    ),
    "dt": (
        "    dt: Time step interval. Internally sub-stepped to satisfy the CFL\n"
        "        condition when necessary (see ``out.info.step_ratio``).\n"
        "        Negative values run discrete time reversal (see :doc:`/usage`)."
    ),
    "initial_state": (
        "    initial_state: Optional previous :class:`deepwave.PropagatorOutput`,\n"
        "        its ``final_state`` mapping, or a dict of initial wavefields and\n"
        "        ``auxiliary_state`` for time continuation. Passing the previous\n"
        "        output reuses its recorded domain origin, ``pml_freq``, and\n"
        "        ``max_vel`` automatically (see :doc:`/usage`)."
    ),
    "accuracy": (
        "    accuracy: Spatial finite-difference order (``2``, ``4``, ``6``, or\n"
        "        ``8``; default ``4``)."
    ),
    "pml_width": (
        "    pml_width: Width of the absorbing PML in cells: a single int for\n"
        "        every edge or a length-``2 * ndim`` sequence\n"
        "        ``[dim0_begin, dim0_end, ...]`` (default ``20``). A zero-width\n"
        "        face without an explicit ``boundary`` acts as an implicit\n"
        "        reflector (see :ref:`bare-zero-width-face`)."
    ),
    "boundary": (
        "    boundary: Optional per-face boundary condition: a single string or a\n"
        '        length-``2 * ndim`` sequence of ``"pml"``, ``"free"``,\n'
        '        ``"rigid"``, or ``"periodic"`` (supported names vary by\n'
        "        propagator; see :doc:`/boundaries` and\n"
        "        :func:`deepwave.boundaries`)."
    ),
    "pml_freq": (
        "    pml_freq: Reference frequency (in ``1/dt`` units) for PML tuning.\n"
        "        Inferred from the source spectrum (or ``0.1 / dt`` without\n"
        "        sources, or ``initial_state`` on continuation) when omitted.\n"
        "        Pin explicitly for reproducible inversions and source gradients\n"
        "        (see :ref:`pml-freq`)."
    ),
    "max_vel": (
        "    max_vel: Optional upper bound on wave speed used for CFL\n"
        "        sub-stepping and PML construction. Read from the model (or\n"
        "        ``initial_state``) when omitted. Pin explicitly for fixed-step\n"
        "        inversions, :func:`torch.func.vmap`, and ``torch.compile``.\n"
        "        Must cover the conservative stability bound (which can exceed\n"
        "        pointwise ``vp.max()`` on attenuating, VTI, or high-contrast\n"
        "        heterogeneous staggered models; inspect\n"
        "        ``deepwave.plan(...).info.max_vel`` when pinning)."
    ),
    "courant_number": (
        "    courant_number: Optional target Courant number (default\n"
        "        :data:`deepwave.DEFAULT_COURANT_NUMBER`); validated against the\n"
        "        stability limit for ``accuracy``."
    ),
    "survey_pad": (
        "    survey_pad: Optional crop margin in cells around active sources and\n"
        "        receivers (an int/``None`` or length-``2 * ndim`` sequence).\n"
        "        Mutually exclusive with ``origin``."
    ),
    "origin": (
        "    origin: Optional length-``ndim`` cell origin of provided initial\n"
        "        wavefields relative to the model (excluding PML). Pass\n"
        "        explicitly (e.g. ``origin=[0, 0]``) when supplying bare initial\n"
        "        wavefields to avoid an inferred-extents warning, or pass\n"
        "        ``initial_state=out`` from a previous run. Mutually exclusive\n"
        "        with ``survey_pad``."
    ),
    "nt": (
        "    nt: Number of user time steps. Inferred from source amplitudes when\n"
        "        omitted; zero-pads or truncates sources if both are given."
    ),
    "model_gradient_sampling_interval": (
        "    model_gradient_sampling_interval: User-step stride between\n"
        "        model-gradient accumulations on the compiled backend (default\n"
        "        ``1``; multiplied by ``step_ratio``). Must divide ``nt`` when\n"
        "        any model requires a gradient (see\n"
        "        :doc:`/what_deepwave_calculates`)."
    ),
    "checkpoint_segments": (
        "    checkpoint_segments: Optional number of checkpointed time segments\n"
        "        (shorthand for :func:`deepwave.checkpointing.run_segments`).\n"
        "        For optimal logarithmic-memory binomial checkpointing, use\n"
        "        :func:`deepwave.checkpointing.revolve`."
    ),
    "freq_taper_frac": (
        "    freq_taper_frac: High-frequency cosine-taper fraction applied when\n"
        "        CFL resampling occurs (default ``0.0``)."
    ),
    "time_pad_frac": (
        "    time_pad_frac: Zero-padding fraction applied before FFT resampling\n"
        "        (default ``0.0``)."
    ),
    "time_taper": (
        "    time_taper: Apply a Hann time window during CFL resampling (default\n"
        "        ``False``)."
    ),
    "check_output_finite": (
        "    check_output_finite: Raise\n"
        "        :class:`deepwave.DeepwaveFloatingPointError` if any output\n"
        "        contains ``NaN`` or ``Inf`` (default ``True``)."
    ),
    "forward_callback": (
        "    forward_callback: Optional forward-pass callback receiving a\n"
        "        :class:`deepwave.CallbackState`."
    ),
    "backward_callback": (
        "    backward_callback: Optional backward-pass callback receiving a\n"
        "        :class:`deepwave.CallbackState`."
    ),
    "callback_frequency": (
        "    callback_frequency: Invoke callbacks every ``N`` user time steps\n"
        "        (default ``1``)."
    ),
    "backend": (
        '    backend: Execution backend: ``"auto"`` (default compiled C/CUDA),\n'
        '        ``"compiled"``, ``"eager"``, or ``"torch_compile"``. The\n'
        "        compiled backend also supports outer\n"
        "        ``torch.compile(fullgraph=True)`` and native\n"
        "        :func:`torch.func.vmap` / ``vmap(grad)`` (see\n"
        "        :doc:`/capabilities`)."
    ),
    "storage": (
        "    storage: Forward-history storage policy (:class:`deepwave.Storage`\n"
        '        or mode string; default ``Storage("device")``).'
    ),
    "storage_mode": (
        "    storage_mode: Where forward snapshots are kept for backpropagation:\n"
        '        ``"device"`` (default), ``"cpu"``, ``"disk"``, or ``"none"``.'
    ),
    "storage_path": (
        "    storage_path: Directory for temporary files when\n"
        '        ``storage_mode="disk"`` (default ``None``, which resolves to\n'
        "        the system temporary directory at call time)."
    ),
    "storage_compression": (
        "    storage_compression: **Lossy** 8-bit forward-snapshot compression\n"
        "        (changes model gradients by roughly 0.2--4% in 2-D and\n"
        "        0.2--8% in 3-D; default ``False``)."
    ),
    "location_interpolation": (
        '    location_interpolation: Off-grid location mode: ``"auto"``\n'
        "        (default; interpolates floating-point coordinates off-node by\n"
        '        more than :data:`deepwave.ON_NODE_TOLERANCE`), ``"hicks"``, or\n'
        '        ``"none"``.'
    ),
    "location_interpolation_halfwidth": (
        "    location_interpolation_halfwidth: Hicks sinc interpolation\n"
        "        half-width in cells (default ``4``)."
    ),
    "mpml_fraction": (
        "    mpml_fraction: Multiaxial PML (M-PML) cross-damping fraction for\n"
        "        stabilising anisotropic or high-Poisson-ratio media (default\n"
        "        ``0.0``; see :doc:`/boundaries`)."
    ),
    "surface_method": (
        '    surface_method: Free-surface formulation (``"ivm"`` default or\n'
        '        provisional ``"pm"``; see :doc:`/boundaries`).'
    ),
}

_AXIS_CONVENTION_DOC = (
    "Deepwave orders spatial dimensions from slowest-varying to "
    "fastest-varying and attaches no physical meaning to any of them; the "
    "component suffixes count from the fastest axis, so a 2-D run uses "
    "``_y`` and ``_x`` and a 3-D run uses ``_z``, ``_y`` and ``_x``. See "
    ":ref:`axis-convention`."
)
_ANISOTROPIC_AXIS_CARVE_OUT_DOC = (
    "The one exception to that freedom is this family: its symmetry axis "
    "is dimension 0 by construction, so here the axis order is a physics "
    "constraint rather than a documentation convention."
)


def check_models(
    models: abc.Sequence[Any],
    names: abc.Sequence[str],
    propagator: str | None = None,
    *,
    ndim: int | None = None,
    check_domain: bool = True,
) -> None:
    """Rejects non-Tensor or empty model arguments, naming the offender.

    Deliberately cheap (an ``isinstance`` check and a ``numel()`` shape
    query, neither of which reads tensor values): safe to call as the very
    first thing a propagator does with its model arguments, before a
    vmapped-input check has run, and before any other code derives a
    dtype/ndim from them. Without this guard, a Python list or a 0-element
    Tensor passed as a model instead surfaces as an opaque ``AttributeError``
    or ``RuntimeError`` from whatever internal computation first touches it
    (e.g. ``'list' object has no attribute 'dtype'``), far from the actual
    mistake.

    It is also where the **shared model-shape check** lives. The
    cross-model shape comparison used to happen only in
    :func:`extract_models`, deep inside :func:`setup_propagator`, and
    several propagators multiply two models together before they get there
    (to find the maximum wave speed for the CFL condition and the PML:
    ``mu * buoyancy`` on the elastic families, ``c33 * buoyancy`` on the
    stiffness families). A mismatched pair therefore reached the user as
    ``torch`` 's own broadcast error -- "The size of tensor a (29) must
    match the size of tensor b (30)" -- which names neither the models nor
    the propagator. Checking here, in the one function every propagator
    already calls before any arithmetic, means all ten give the same
    message for the same mistake; :func:`extract_models` keeps its own
    check for the models it is handed directly.

    Args:
        models: The model tensors (e.g. velocity, density) passed to the
            propagator.
        names: A name for each entry in `models`, used in error messages
            (e.g. ``"v"``, ``"rho"``).
        propagator: The calling propagator's name, which every message it
            raises begins with. ``None`` omits the prefix, for the helpers
            and tests that call this without one.
        ndim: Optional spatial dimensionality override for batched models
            (where ``model.ndim == ndim + 1``).
        check_domain: When ``True`` (default), also run
            :func:`check_material_domain` on readable models.

    Raises:
        DeepwaveTypeError: If a model is not a ``torch.Tensor``.
        DeepwaveValueError: If a model Tensor has no elements, or if two
            models have different spatial shapes.

    """
    prefix = f"{propagator}: " if propagator else ""
    for name, m in zip(names, models, strict=True):
        if not isinstance(m, torch.Tensor):
            raise DeepwaveTypeError(
                f"{prefix}{name} must be a torch.Tensor, but got {type(m).__name__}. "
                "Convert a Python list with torch.tensor(...) or a NumPy "
                "array with torch.from_numpy(...) first."
            )
        if m.numel() == 0:
            raise DeepwaveValueError(
                f"{prefix}{name} must not be empty, but has shape {tuple(m.shape)}."
            )
    check_model_shapes_match(models, names, propagator, ndim=ndim)
    check_model_dtypes_and_devices(models, names, propagator)
    check_model_dtype(models)
    if propagator is not None and propagator != "elastic_vti" and check_domain:
        check_material_domain(
            dict(zip(names, models, strict=True)), propagator, ndim=ndim
        )


def check_material_domain(
    models: abc.Mapping[str, torch.Tensor],
    propagator: str,
    *,
    ndim: int | None = None,
) -> None:
    """Validate physical positivity and finiteness of material parameters."""
    if (
        _torch_is_compiling()
        or any(m.dtype not in _SUPPORTED_MODEL_DTYPES for m in models.values())
        or not all(values_readable(m) for m in models.values())
    ):
        return
    checks: list[tuple[torch.Tensor, Callable[[], Exception]]] = []

    def add_check(cond: torch.Tensor, desc: str) -> None:
        def _make_err(d: str = desc) -> Exception:
            return DeepwaveValueError(f"{propagator}: material requires {d}.")

        checks.append((cond.all(), _make_err))

    for name, m in models.items():
        if name in ("q", "q_k", "q_s"):
            add_check(
                m > 0, f"{name} > 0 (positive infinity denotes the lossless limit)"
            )
            continue
        fin = torch.isfinite(m)

        def _err(
            n: str = name, t: torch.Tensor = m, f: torch.Tensor = fin
        ) -> Exception:
            c = int((~f).sum())
            plural = "s" if c != 1 else ""
            return DeepwaveValueError(
                f"{n} contains {c} non-finite value{plural} (NaN or Inf) "
                f"out of {t.numel()} elements; {propagator}: material requires finite "
                f"{n}."
            )

        checks.append((fin.all(), _err))

    if "v" in models and "rho" in models:
        add_check(models["rho"] >= 0, "rho >= 0")
    elif {"lamb", "mu", "buoyancy"} <= models.keys():
        lamb, mu, buoy = models["lamb"], models["mu"], models["buoyancy"]
        # Match reciprocal_vacuum_safe and stagger_density_arithmetic_mean:
        # subnormal buoyancies (< finfo.tiny) map to vacuum (0) and must carry
        # zero stiffnesses.
        tiny_b = torch.finfo(buoy.dtype).tiny
        active = buoy >= tiny_b
        add_check(buoy >= 0, "buoyancy >= 0")
        add_check(active | ((lamb == 0) & (mu == 0)), "zero stiffness in vacuum")
        s_ndim = ndim if ndim is not None else lamb.ndim
        scale = torch.maximum(lamb.abs(), mu.abs()).clamp_min(1.0)
        if s_ndim == 1:
            mod = lamb / scale + 2.0 * (mu / scale)
        elif s_ndim == 2 and propagator != "viscoelastic":
            add_check(mu >= 0, "mu >= 0 in 2-D")
            mod = lamb / scale + mu / scale
        else:
            add_check(mu >= 0, "mu >= 0")
            mod = lamb / scale + (2.0 / 3.0) * (mu / scale)
        add_check(~active | (mod > 0), "positive represented elastic energy")
    elif {"c11", "c13", "c33", "buoyancy"} <= models.keys():
        c11, c13, c33, buoy = (
            models["c11"],
            models["c13"],
            models["c33"],
            models["buoyancy"],
        )
        tiny_b = torch.finfo(buoy.dtype).tiny
        active = buoy >= tiny_b
        add_check(buoy >= 0, "buoyancy >= 0")
        stiffs = [c11, c13, c33] + [models[k] for k in ("c55", "c66") if k in models]
        zero_s = stiffs[0] == 0
        for s in stiffs[1:]:
            zero_s = zero_s & (s == 0)
        add_check(active | zero_s, "zero stiffness in vacuum")
        add_check(~active | ((c11 > 0) & (c33 > 0)), "c11, c33 > 0 in material")
        normal = c11 - models["c66"] if "c66" in models else c11
        safe_n = torch.where(normal > 0, normal, torch.ones_like(normal))
        safe_c33 = torch.where(c33 > 0, c33, torch.ones_like(c33))
        # Exact power-of-2 rescaling in float64 (zero mantissa rounding) avoids
        # both float32 1-ULP sqrt rounding holes and overflow when checking
        # strict positive-definiteness c13**2 < normal * c33.
        n64 = safe_n.to(torch.float64)
        c33_64 = safe_c33.to(torch.float64)
        c13_64 = c13.abs().to(torch.float64)
        inv_s = torch.exp2(
            -torch.floor(torch.log2(torch.maximum(n64, c33_64).clamp_min(1.0e-300)))
        )
        strict_pd = (c13_64 * inv_s).square() < (n64 * inv_s) * (c33_64 * inv_s)
        coupling = (c13.abs() / safe_n.sqrt()) / safe_c33.sqrt()
        eps8 = 8.0 * torch.finfo(c13.dtype).eps
        if "c55" in models:
            shear = models["c55"]
            add_check(shear >= 0, "c55 >= 0")
            if "c66" in models:
                add_check(models["c66"] >= 0, "c66 >= 0")
            add_check(~active | (normal > 0), "positive VTI normal stiffness")
            # Positive normal block is required whenever ANY shear stiffness is
            # positive; only a true zero-shear fluid (c55 == 0 and c66 == 0)
            # permits a semidefinite normal block.
            strict = (shear > 0) | (
                (models["c66"] > 0) if "c66" in models else torch.zeros_like(active)
            )
            add_check(
                ~active | torch.where(strict, strict_pd, coupling <= 1 + eps8),
                "positive or permitted semidefinite VTI normal block",
            )
        else:
            add_check(
                ~active | (coupling <= 1 + eps8),
                "c11 * c33 >= c13**2 (epsilon >= delta) in the "
                "positive semidefinite pseudo-acoustic block",
            )

    if not checks:
        return
    flags = torch.stack([f for f, _ in checks])
    if bool(flags.all().item()):
        return
    with _base_level_dispatch():
        flag_list = unwrap_functorch(flags).tolist()
    for passed, make_err in zip(flag_list, (err for _, err in checks), strict=True):
        if not passed:
            raise make_err()


def check_model_dtypes_and_devices(
    models: abc.Sequence[torch.Tensor],
    names: abc.Sequence[str],
    propagator: str | None = None,
) -> None:
    if len(models) < 2:
        return
    prefix = f"{propagator}: " if propagator else ""
    first_name, first = names[0], models[0]
    for name, m in zip(names[1:], models[1:], strict=True):
        if m.dtype != first.dtype:
            raise DeepwaveRuntimeError(
                f"{prefix}all models must have the same dtype, but "
                f"{first_name} has dtype {first.dtype} and {name} has dtype {m.dtype}."
            )
        if m.device != first.device:
            raise DeepwaveRuntimeError(
                f"{prefix}all models must be on the same device, but "
                f"{first_name} is on {first.device} and {name} is on {m.device}."
            )


def check_model_shapes_match(
    models: abc.Sequence[torch.Tensor],
    names: abc.Sequence[str],
    propagator: str | None = None,
    *,
    ndim: int | None = None,
) -> None:
    if len(models) < 2:
        return
    first_name, first = names[0], models[0]
    for name, m in zip(names[1:], models[1:], strict=True):
        if ndim is not None and first.dim() >= ndim and m.dim() >= ndim:
            spatial_match = tuple(first.shape[-ndim:]) == tuple(m.shape[-ndim:])
        else:
            n = min(first.dim(), m.dim())
            if (
                first.dim() == m.dim()
                and n > 1
                and (first.shape[0] == 1 or m.shape[0] == 1)
            ):
                spatial_match = tuple(first.shape[1:]) == tuple(m.shape[1:])
            else:
                spatial_match = n == 0 or tuple(first.shape[-n:]) == tuple(m.shape[-n:])
        if not spatial_match:
            prefix = f"{propagator}: " if propagator else ""
            raise DeepwaveValueError(
                f"{prefix}all models must have the same spatial shape, but "
                f"{first_name} has shape {tuple(first.shape)} and {name} has "
                f"shape {tuple(m.shape)}."
            )


def check_model_dtype(models: abc.Sequence[torch.Tensor]) -> None:
    for i, m in enumerate(models):
        if m.dtype not in _SUPPORTED_MODEL_DTYPES:
            raise DeepwaveTypeError(
                f"Model tensor {i} (of {len(models)}) has dtype {m.dtype}, "
                "but Deepwave's propagators require torch.float32 or "
                "torch.float64 -- the compiled finite-difference backend "
                "does not implement half precision. Note that "
                "torch.autocast / torch.cuda.amp are not supported by "
                "Deepwave and are a no-op for it: if a model tensor ended up "
                "in float16/bfloat16 because of an enclosing autocast "
                "context, cast it back explicitly (e.g. `v = v.float()`) "
                "before calling the propagator; do not rely on autocast to "
                "restore full precision here."
            )


def reject_model_as_grid_spacing(
    grid_spacing: float | abc.Sequence[float],
    ndims: int,
    propagator_name: str | None,
) -> None:
    if not isinstance(grid_spacing, torch.Tensor) or grid_spacing.numel() <= ndims:
        return
    if propagator_name == "scalar_born":
        fix = (
            "In Deepwave 0.0.27 scalar_born's second positional argument was "
            "the scattering model; it is now grid_spacing, and the scattering "
            "model is the keyword argument dv (formerly scatter). Fix: "
            "scalar_born(v, grid_spacing, dt, dv=dv, ...)."
        )
    else:
        name = propagator_name or "this propagator"
        fix = (
            f"Check the order of {name}'s positional arguments: every "
            "argument after dt is keyword-only in Deepwave 0.1.0, so a model "
            "must be named."
        )
    raise DeepwaveTypeError(
        "grid_spacing must be a float or a sequence of floats, but a "
        f"torch.Tensor of shape {tuple(grid_spacing.shape)} was passed. A "
        f"grid spacing for a {ndims}-dimensional model is one value, or one "
        f"per dimension ({ndims}); a Tensor with more entries than that is a "
        f"model, not a spacing. {fix} See the Upgrading page of the "
        "documentation."
    )


def _float_value(value: Any) -> float:
    return float(value)


def _int_value(value: Any) -> int:
    return int(value)


def _iterable_values(value: Any) -> abc.Iterable[object]:
    return cast("abc.Iterable[object]", iter(value))


def _concrete_ndim(val: Any) -> int:
    return 1 if val == 1 else (2 if val == 2 else (3 if val == 3 else int(val)))


def _base_level_dispatch() -> Any:
    try:
        from torch._functorch.pyfunctorch import temporarily_clear_interpreter_stack
    except ImportError:
        return contextlib.nullcontext()
    return temporarily_clear_interpreter_stack()


def unwrap_functorch(t: torch.Tensor) -> torch.Tensor:
    if _torch_is_compiling():
        return t
    while _functorch.is_functorch_wrapped_tensor(t):
        t = _functorch.get_unwrapped(t)
    return t


def _validate_unit_fraction(value: float, name: str) -> float:
    if isinstance(value, (bool, str, bytes)):
        raise DeepwaveTypeError(f"{name} must be a float.")
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError) as e:
        raise DeepwaveTypeError(f"{name} must be a float.") from e
    if not 0.0 <= value <= 1.0:
        raise DeepwaveValueError(f"{name} must be in [0, 1], got {value}.")
    return value


def reciprocal_vacuum_safe(x: torch.Tensor, eps: float = 1e-15) -> torch.Tensor:
    """Differentiable vacuum-safe reciprocal mapping 0 -> 0 across all float scales.

    Preserves IEEE semantics for non-finite inputs: ``NaN -> NaN`` and
    ``+/-Inf -> 0`` (rather than silently mapping ``NaN`` to vacuum ``0`` or
    ``Inf`` to ``NaN`` via ``Inf / Inf``).
    """
    del eps
    if not x.is_floating_point():
        nz = x != 0
        safe_x = torch.where(nz, x, torch.ones_like(x))
        return torch.where(nz, torch.reciprocal(safe_x), torch.zeros_like(x))
    tiny = torch.finfo(x.dtype).tiny
    finite_nz = torch.isfinite(x) & (x.abs() >= tiny)
    safe_x = torch.where(finite_nz, x, torch.ones_like(x))
    # Scale-invariant evaluation avoids squaring x (which overflows >1e19 or
    # underflows <5e-20 in float32) while staying 100% composable with vmap/jvp/HVP.
    # Use unary reciprocal() rather than ``1.0 / unit`` to avoid a PyTorch 2.4
    # AOTAutograd decomposition bug on scalar-by-tensor rdiv under jvp.
    scale = safe_x.abs().detach()
    unit = safe_x / scale
    inv = torch.where(finite_nz, unit.reciprocal() / scale, torch.zeros_like(x))
    return torch.where(torch.isnan(x), x, inv)


def product_ratio_parts(a: float, b: float, divisor: float) -> tuple[float, int]:
    am, ae = math.frexp(a)
    bm, be = math.frexp(b)
    dm, de = math.frexp(divisor)
    m, e = math.frexp(am * bm / dm)
    return m, ae + be - de + e


class _UnwrappedCtxProxy:
    def __init__(self, ctx: Any, level: int) -> None:
        self._ctx, self._level = ctx, level
        self._saved: tuple[torch.Tensor, ...] | None = None

    @property
    def saved_tensors(self) -> tuple[torch.Tensor, ...]:
        if self._saved is None:
            unwrap = cast("Any", _functorch)._unwrap_for_grad  # noqa: SLF001
            self._saved = tuple(
                unwrap(t, self._level) if isinstance(t, torch.Tensor) else t
                for t in self._ctx.saved_tensors
            )
        return self._saved

    def __getattr__(self, name: str) -> Any:
        val = getattr(self._ctx, name)
        unwrap = cast("Any", _functorch)._unwrap_for_grad  # noqa: SLF001
        if isinstance(val, torch.Tensor):
            return unwrap(val, self._level)
        if isinstance(val, list) and any(isinstance(x, torch.Tensor) for x in val):
            return [
                unwrap(x, self._level) if isinstance(x, torch.Tensor) else x
                for x in val
            ]
        return val


def once_differentiable(fn: _OnceDiffFn) -> _OnceDiffFn:
    """Typed ``once_differentiable`` wrapper for single-level ``torch.func.grad``."""

    @functools.wraps(fn)
    def _functorch_safe(ctx: Any, *args: Any) -> Any:
        depth = _functorch.get_dynamic_layer_stack_depth()
        if depth == 0:
            return fn(ctx, *args)
        ft: Any = _functorch
        top = ft.peek_interpreter_stack()
        if depth > 1 or str(top.key()) != "TransformType.Grad":
            raise DeepwaveRuntimeError(
                "Higher-order or transformed double-backward differentiation "
                "is not supported on the compiled backend; use backend='eager'."
            )
        level = top.level()
        u_args = tuple(
            ft._unwrap_for_grad(a, level) if isinstance(a, torch.Tensor) else a  # noqa: SLF001
            for a in args
        )
        with _base_level_dispatch(), torch.no_grad():
            out = fn(_UnwrappedCtxProxy(ctx, level), *u_args)
        if isinstance(out, tuple):
            return tuple(
                ft._wrap_for_grad(t, level) if isinstance(t, torch.Tensor) else t  # noqa: SLF001
                for t in out
            )
        return ft._wrap_for_grad(out, level) if isinstance(out, torch.Tensor) else out  # noqa: SLF001

    wrapped = cast("Any", torch.autograd.function.once_differentiable)(_functorch_safe)

    @functools.wraps(fn)
    def _guard_higher_order(ctx: Any, *args: Any) -> Any:
        # Check BEFORE torch.autograd.function.once_differentiable enters
        # torch.no_grad(): nested create_graph=True (3rd-order AD) and
        # torch.autograd.functional.hvp arrive here with depth == 0 and
        # is_grad_enabled() == True, and would otherwise silently detach the
        # compiled double-backward result while outer Python ops still carry
        # grad_fn (producing bogus 80%--106% wrong 3rd derivatives).
        if _functorch.get_dynamic_layer_stack_depth() == 0 and torch.is_grad_enabled():
            raise DeepwaveRuntimeError(
                "Higher-order (3rd-order and above) differentiation is not "
                "supported on the compiled backend; use backend='eager'."
            )
        return wrapped(ctx, *args)

    return cast("_OnceDiffFn", _guard_higher_order)


def match_model_batch(models: abc.Sequence[torch.Tensor]) -> list[torch.Tensor]:
    batch = max(m.shape[0] for m in models)
    return [
        m if m.shape[0] == batch else m.expand(batch, *m.shape[1:]).contiguous()
        for m in models
    ]


def get_ndim(
    models: abc.Sequence[torch.Tensor],
    wavefields: abc.Sequence[torch.Tensor | None],
    locations: abc.Sequence[LocationsLike | None],
    z_fields: abc.Sequence[torch.Tensor | None],
    y_fields: abc.Sequence[torch.Tensor | None],
    x_fields: abc.Sequence[torch.Tensor | None],
) -> int:
    """Infer and validate spatial dimensionality from wavefields and models."""
    ndim = -1
    ndim_from_wavefield = False
    seen_wavefields: list[torch.Tensor] = []

    def _missing_shot_hint(candidate_ndim: int) -> str:
        if (
            ndim_from_wavefield
            and any(wf.ndim == candidate_ndim for wf in seen_wavefields)
            and models
            and all(
                isinstance(m, torch.Tensor)
                and m.ndim in (candidate_ndim, candidate_ndim + 1)
                for m in models
            )
        ):
            return (
                " Initial wavefields must include a leading shot dimension "
                "[n_shots, *spatial]; if a wavefield omitted it, ndim was "
                f"inferred as {ndim} instead of {candidate_ndim}."
            )
        return ""

    def _check_wf(field: Any) -> None:
        nonlocal ndim, ndim_from_wavefield
        if not isinstance(field, torch.Tensor):
            raise DeepwaveTypeError(
                "Wavefields must be of type torch.Tensor, but found "
                f"{type(field).__name__}"
            )
        if field.ndim < 2:
            raise DeepwaveValueError(
                "Initial wavefields must have at least 2 dimensions "
                f"[n_shots, *spatial], but found {field.ndim}."
            )
        seen_wavefields.append(field)
        if ndim < 0:
            ndim = field.ndim - 1
            ndim_from_wavefield = True
        elif ndim != field.ndim - 1:
            raise DeepwaveValueError(
                "There is an inconsistency in the number of wavefield dimensions: "
                f"Expected {ndim + 1}, but found {field.ndim}."
            )

    for f in wavefields:
        if f is not None:
            _check_wf(f)
    for loc in locations:
        if loc is None:
            continue
        if not isinstance(loc, torch.Tensor):
            getter = getattr(loc, "get_locations", None)
            if callable(getter):
                loc = getter()
            if not isinstance(loc, torch.Tensor):
                raise DeepwaveTypeError(
                    "Locations must be of type torch.Tensor, but found "
                    f"{type(loc).__name__}"
                )
        if loc.dtype is torch.bool or loc.is_complex():
            raise DeepwaveTypeError(
                "Location Tensors must have integer or real floating-point dtype, "
                f"but got {loc.dtype}."
            )
        if loc.ndim == 0:
            raise DeepwaveValueError(
                "Location Tensors must have 3 dimensions [shot, point, ndim], "
                "but got a 0-D tensor."
            )
        if ndim < 0:
            ndim = _concrete_ndim(loc.shape[-1])
        elif ndim != loc.shape[-1]:
            hint = _missing_shot_hint(int(loc.shape[-1]))
            raise DeepwaveValueError(
                "The number of spatial coordinates in a location Tensor does not "
                f"match expectations: Expected {ndim}, but found {loc.shape[-1]}."
                f"{hint}"
            )
    for dim, (fields, ax) in enumerate(
        ((x_fields, "x"), (y_fields, "y"), (z_fields, "z"))
    ):
        for f in fields:
            if f is None:
                continue
            _check_wf(f)
            if dim + 1 > ndim:
                hint = _missing_shot_hint(f.ndim) if f.ndim >= dim + 1 else ""
                raise DeepwaveValueError(
                    f"The propagation was determined to be {ndim}d, so fields "
                    f"related to the {ax} dimension should not be provided.{hint}"
                )
    if ndim < 0:
        raise DeepwaveRuntimeError(
            "The number of spatial dimensions could not be determined. Please "
            "provide at least one source or initial wavefield. These are also "
            "what set the number of shots, so a call with neither has no shot count "
            "either."
        )
    for m in models:
        if not isinstance(m, torch.Tensor):
            raise DeepwaveTypeError(
                f"Models must be of type torch.Tensor, but found {type(m).__name__}"
            )
        if m.ndim not in (ndim, ndim + 1):
            raise DeepwaveValueError(
                f"The propagation was determined to be {ndim}d, so the provided "
                f"models must have either {ndim} or {ndim + 1} dimensions, but "
                f"found {m.ndim} dimensions."
            )
    return _concrete_ndim(ndim)


@assume_constant_result
def in_functorch_or_fwd_ad() -> bool:
    return (
        _functorch.get_dynamic_layer_stack_depth() > 0
        or getattr(torch.autograd.forward_ad, "_current_level", -1) >= 0
    )


def is_inside_vmap(tensor: torch.Tensor) -> bool:
    if _torch_is_compiling():
        return False
    return _functorch.is_functorch_wrapped_tensor(
        tensor
    ) or _functorch.is_batchedtensor(tensor)


def values_readable(tensor: torch.Tensor) -> bool:
    """Whether ``tensor``'s values can be read as Python numbers.

    The ordinary tensors all read normally: a plain tensor, one that requires
    grad, the forward-mode dual :func:`torch.func.jvp` builds, the tensor
    :func:`torch.func.grad`/:func:`torch.func.jacrev` differentiates with
    respect to, and a tensor inside :func:`torch.compile` (at the cost of a
    graph break, as any ``.item()`` there is).

    Two kinds of tensor do not. ``torch.func.vmap`` maps its function over a
    batch dimension that the function cannot see, so a single number read out
    of a batched tensor is not defined and PyTorch raises rather than
    answering. A tensor that holds no data at all -- one on the ``meta``
    device, a ``FakeTensor``, a nested tensor -- also raises, for its own
    reason. Both answer this function's question the same way: no number can
    be had here.

    The question is asked by attempting the read, on one element and detached,
    rather than by inspecting the tensor's transform wrapper: PyTorch exposes
    no public predicate for "is this a vmap batched tensor, at any level", and
    the attempted read answers the question that actually matters -- can this
    value be used as a number? -- instead of a question about wrapper types
    that would have to be kept in step with them. What it does *not* do is
    identify *why* the read failed, so a caller reporting the failure has to
    word it for every one of these cases (see
    :func:`max_vel_unreadable_error`).

    Args:
        tensor: The tensor to try to read.

    Returns:
        Whether one of its values could be read as a ``float``.

    """
    if _torch_is_compiling():
        return True
    if tensor.device.type == "meta" or getattr(tensor, "is_nested", False):
        return False
    if _functorch.is_functorch_wrapped_tensor(tensor):
        return not is_vmap_batched(tensor)
    from torch._subclasses.fake_tensor import FakeTensor

    return not isinstance(tensor, FakeTensor)


def max_vel_unreadable_error(propagator_name: str) -> DeepwaveRuntimeError:
    return DeepwaveRuntimeError(
        f"{propagator_name}: max_vel was not specified and the model's values "
        "could not be read at this point, so the maximum wavespeed could not "
        "be inferred from them. torch.func.vmap does this to a model it maps "
        "over: a batched tensor stands for one model per batch entry, so it "
        "has no single maximum. A tensor that holds no values -- one on the "
        "meta device, a fake tensor, a nested tensor -- cannot be read "
        "either. Pass max_vel=<the maximum absolute wavespeed over every "
        "model the call stands for>: it scales the absorbing boundary's "
        "profiles and sets the internal time step, which are one set of "
        "numbers for the whole call."
    )


@compiler_disable
def read_scalar_pair(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float]:
    with _base_level_dispatch():
        ap = unpack_dual(unwrap_functorch(a)).primal.detach()
        bp = unpack_dual(unwrap_functorch(b)).primal.detach()
        va, vb = torch.stack((ap, bp)).tolist()
    return float(va), float(vb)


def velocity_extremes(
    v: torch.Tensor,
    max_vel: float | None,
    propagator_name: str,
    *,
    check_inputs: bool = True,
) -> tuple[float, float]:
    """Returns ``(min_nonzero_abs_vel, max_abs_vel)`` for a velocity model.

    Used by the single-velocity propagators (scalar, scalar_born, acoustic,
    acoustic_born, viscoacoustic) to derive the values needed for the CFL
    condition and PML construction. When the model's values cannot be read --
    which is what ``vmap`` does to a model it batches -- ``max_vel`` must be
    supplied and the minimum is reported as ``0``; under any other
    ``torch.func`` transform the values are read as usual, so nothing has to be
    supplied.

    Both extremes are normally obtained with data-dependent reads (``.item()``
    on a possibly ``nonzero``-filtered tensor), which are opaque to
    ``torch.compile``/``torch.export`` and force a graph break, so both are
    skipped while ``torch.compiler.is_compiling()`` is true: the maximum falls
    back to the user-supplied ``max_vel`` if given (a data-dependent read of
    the actual model maximum is unavoidable, and not skipped, when ``max_vel``
    is not given), and the minimum is reported as ``0.0``, which causes
    :func:`check_points_per_wavelength` to emit its existing "test ... is
    being skipped" warning rather than perform a data-dependent read.

    Outside of compilation the real model maximum is always computed, in a
    single ``torch.aminmax`` pass over ``v.abs()``, even when ``max_vel`` is
    supplied: :func:`set_max_vel` still uses the user-supplied ``max_vel`` as
    the CFL/PML value in that case (this function's return value is not
    substituted for it), but needs the real maximum to reject an
    underestimated ``max_vel``.

    Both extremes leave as Python floats, so neither is part of the autograd
    graph: an inferred maximum reshapes the absorbing boundary and
    chooses the time step, which are properties of the discretisation rather
    than differentiable functions of the model. ``.item()`` is what severs the
    graph; the ``detach()`` before it states that intent at the read rather
    than leaving it implicit.

    Args:
        v: The velocity model.
        max_vel: The user-supplied maximum velocity, or ``None``.
        propagator_name: The propagator's public name, for the error message.
        check_inputs: When ``False`` and ``max_vel`` is supplied, skip
            host-synchronising min/max reads on ``v``.

    Returns:
        ``(min_nonzero_abs_vel, max_abs_vel)``.

    Raises:
        DeepwaveRuntimeError: If ``v``'s values cannot be read (a ``vmap``
            batched model) and ``max_vel`` was not given.

    """
    if not values_readable(v):
        if max_vel is None:
            raise max_vel_unreadable_error(propagator_name)
        return 0.0, max_vel
    if not check_inputs and max_vel is not None:
        return 0.0, float(max_vel)
    if _torch_is_compiling():
        return 0.0, max_vel if max_vel is not None else v.detach().abs().max().item()
    with _base_level_dispatch():
        v_abs = unpack_dual(unwrap_functorch(v)).primal.detach().abs()
        min_nz, max_abs = read_scalar_pair(
            torch.where(v_abs > 0, v_abs, v_abs.new_full((), float("inf"))).amin(),
            v_abs.amax(),
        )
    return (float(min_nz) if is_finite_float(min_nz) else 0.0), float(max_abs)


def is_vmap_batched(tensor: torch.Tensor) -> bool:
    if _torch_is_compiling():
        return False
    t = tensor
    while _functorch.is_functorch_wrapped_tensor(t):
        if _functorch.is_batchedtensor(t):
            return True
        t = _functorch.get_unwrapped(t)
    return False


def check_inputs_not_vmapped(*args: LocationsLike | None) -> None:
    for t in args:
        if t is not None and isinstance(t, torch.Tensor) and is_vmap_batched(t):
            raise DeepwaveNotImplementedError(
                "Source and receiver locations do not support vmap currently; "
                "pass distinct locations along the shot batch dimension instead."
            )


def check_finite(x: torch.Tensor, name: str = "tensor") -> torch.Tensor:
    """Raises if `x` contains a NaN or Inf, otherwise returns `x` unchanged.

    A cheap (one reduction over `x`) sanity check for a diverged simulation,
    for the tensors Deepwave does not check itself. Every propagator now
    checks its own outputs -- the final wavefields and the receiver
    amplitudes -- before returning them, and raises this same error type if
    any is non-finite; that is what ``check_output_finite=True`` (the
    default) does. What Deepwave still does not check is every *step*, which
    would cost a synchronisation per step and is prohibitively slow, nor any
    tensor that is not a propagator output: a gradient, a loss, or a model an
    optimiser has just updated. Call this on those (or, for early detection
    during a long run, from inside a ``forward_callback``/
    ``backward_callback`` on the wavefield -- see the "Detecting divergence
    (NaN) early" recipe in :doc:`/troubleshooting`) to fail fast with a clear
    message instead of discovering the ``NaN`` much later.

    Args:
        x: The tensor to check.
        name: A label for `x`, used in the error message (e.g.
            ``"receiver data"``, ``"v.grad"``).

    Returns:
        `x`, unchanged, so the call can be chained inline.

    Raises:
        deepwave.DeepwaveFloatingPointError: If `x` contains any non-finite
            (``NaN`` or ``Inf``) value. This is also a `FloatingPointError`
            (the type this function raised historically), so an existing
            ``except FloatingPointError`` still catches it, and it is a
            `deepwave.DeepwaveError`, so ``except deepwave.DeepwaveError``
            catches it alongside Deepwave's other errors.

    Example:
        >>> import deepwave
        >>> out = deepwave.scalar(v, grid_spacing, dt, ...)
        >>> receiver_data = deepwave.check_finite(
        ...     out.receiver_amplitudes, "receiver data"
        ... )

    Stability: provisional (see :doc:`/stability`).

    """
    if not isinstance(x, torch.Tensor):
        raise DeepwaveTypeError(
            f"check_finite expects a torch.Tensor for {name!r}, got {type(x).__name__}."
        )
    if not torch.isfinite(x).all():
        n_nan, n_inf = int(torch.isnan(x).sum()), int(torch.isinf(x).sum())
        raise DeepwaveFloatingPointError(
            f"{name} contains non-finite values ({n_nan} NaN, {n_inf} Inf, "
            f"out of {x.numel()} elements). This usually means the "
            "simulation diverged. Common causes: dt/grid_spacing violating "
            "the CFL condition (see the max_vel argument and the accuracy "
            "documentation page), an unstable optimiser step during FWI "
            "producing an extreme velocity/model update, or a NaN already "
            "present in the input model/source amplitudes. See the "
            "'Detecting divergence (NaN) early' section of the "
            "troubleshooting documentation page for a forward_callback "
            "recipe that catches this at the first bad time step instead of "
            "at the end of the run."
        )
    return x
