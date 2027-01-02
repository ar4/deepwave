"""Compiled forward/backward execution engine, backend dispatch, and vmap helpers."""

import inspect
import threading
from collections import abc
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    NamedTuple,
    Optional,
    Union,
    cast,
)

import torch
import torch._C._functorch as _functorch

from deepwave._engine.discretise import fit_source_amplitudes_to_nt, set_nt
from deepwave._engine.memory import (
    _propagator_models_requiring_grad,
    _propagator_user_model_names,
    estimate_memory,
)
from deepwave._engine.spec import PropagatorSpec, resolve_survey_mappings
from deepwave._engine.state import _INITIAL_FIELD_SUFFIXES, _STORAGE_PARAMETERS
from deepwave._engine.survey_prep import reverse_pad
from deepwave._engine.validation import (
    _torch_is_compiling,
    apply_autograd,
    is_vmap_batched,
    make_dual,
    unpack_dual,
)
from deepwave._exceptions import (
    DeepwaveNotImplementedError,
    DeepwaveRuntimeError,
    DeepwaveTypeError,
    DeepwaveValueError,
    warn_deprecated_name,
)
from deepwave._plan import plan_reached as plan_reached
from deepwave._storage import (
    StorageManager,
    downgraded_storage_mode,
    storage_mode_enum,
)
from deepwave._storage import StorageMode as _StorageModeEnum
from deepwave.types import PropagatorOutput, StorageMode

if TYPE_CHECKING:
    from deepwave.types import Callback, CallbackState

BackendMode = Literal["eager", "compile"]
BACKEND_VALUES = ("auto", "compiled", "eager", "torch_compile")
_BACKEND_MODES: abc.Mapping[str, BackendMode | None] = {
    "auto": None,
    "compiled": None,
    "eager": "eager",
    "torch_compile": "compile",
}
_RESOLVED_BACKEND_NAMES: abc.Mapping[str | None, str] = {
    None: "compiled",
    "eager": "eager",
    "compile": "torch_compile",
}
_ALL_STORAGE_MODES: tuple[str, ...] = ("device", "cpu", "disk", "none")

# Forward-AD level stack lock (shared by Born model-preparation paths).
_internal_jvp_lock = threading.Lock()
_grad_hint_tls = threading.local()


def unpack_blocks(seq: abc.Sequence[Any], *counts: int) -> list[list[Any]]:
    """Slice ``seq`` sequentially into contiguous blocks of lengths ``counts``."""
    out: list[list[Any]] = []
    idx = 0
    for count in counts:
        out.append(list(seq[idx : idx + count]))
        idx += count
    return out


def apply_autograd_function(function: Any, *args: Any) -> Any:
    """Invoke ``torch.autograd.Function.apply``, recording functorch grad hints."""
    pushed = push_grad_hints(args)
    if not pushed:
        return function(*args)
    try:
        return function(*args)
    finally:
        pop_grad_hints()


def model_preparation_jvp(
    function: Callable[..., list[torch.Tensor]],
    primals: tuple[torch.Tensor, ...],
    tangents: tuple[torch.Tensor, ...],
) -> list[torch.Tensor]:
    """Differentiate model preparation while preserving saved-tensor hooks."""
    if _torch_is_compiling():
        jvp = cast(
            "Callable[..., tuple[list[torch.Tensor], list[torch.Tensor]]]",
            cast("Any", torch.func).jvp,
        )
        _, result = jvp(function, primals, tangents)
        return list(result)
    with _internal_jvp_lock:
        if torch.autograd.forward_ad._current_level >= 0 or any(  # noqa: SLF001
            _functorch.is_functorch_wrapped_tensor(t) for t in (*primals, *tangents)
        ):
            jvp = cast(
                "Callable[..., tuple[list[torch.Tensor], list[torch.Tensor]]]",
                cast("Any", torch.func).jvp,
            )
            _, result = jvp(function, primals, tangents)
            return list(result)
        with (
            torch.autograd.forward_ad._set_fwd_grad_enabled(True),  # noqa: SLF001
            torch.autograd.forward_ad.dual_level(),
        ):
            duals = [make_dual(p, t) for p, t in zip(primals, tangents, strict=True)]
            out_tangents: list[torch.Tensor] = []
            for output in function(*duals):
                _, tangent = unpack_dual(output)
                out_tangents.append(
                    torch.zeros_like(output) if tangent is None else tangent
                )
            return out_tangents


def create_or_pad(
    tensor: torch.Tensor,
    fd_pad: int | abc.Sequence[int],
    device: torch.device,
    dtype: torch.dtype,
    size: abc.Sequence[int],
) -> torch.Tensor:
    """Create a zero tensor of ``size`` when empty, otherwise pad by ``fd_pad``."""
    if isinstance(fd_pad, int):
        fd_pad = [fd_pad] * (len(size) - 1) * 2
    if tensor.numel() == 0:
        return torch.zeros(size, device=device, dtype=dtype)
    if max(fd_pad) == 0:
        return tensor.clone()
    padded = torch.nn.functional.pad(tensor, reverse_pad(fd_pad))
    if (
        padded.requires_grad != tensor.requires_grad
        and not _torch_is_compiling()
        and not _functorch.is_functorch_wrapped_tensor(padded)
    ):
        padded = padded.requires_grad_(tensor.requires_grad)
    return padded


def resolve_storage_mode(
    storage_mode_str: StorageMode, device: torch.device
) -> "_StorageModeEnum":
    """Resolve ``storage_mode_str`` into ``StorageMode`` enum (downgrading CPU)."""
    return storage_mode_enum(downgraded_storage_mode(storage_mode_str, device))


def resolve_backend_mode(backend: str) -> str:
    """Validate and lowercase a Python step-function mode (``compile``/``eager``)."""
    if not isinstance(backend, str):
        raise DeepwaveTypeError(f"backend must be str, but got {type(backend)}")
    mode = backend.lower()
    if mode not in ("compile", "eager"):
        raise DeepwaveValueError(f"Unknown backend value {mode!r}.")
    return mode


@dataclass
class StepCache:
    """Lazily compile a step function once via ``torch.compile``."""

    base: Callable[..., Any]
    _compile: Callable[..., Any] | None = field(default=None, init=False, repr=False)

    def resolve(self, backend: str | None) -> Callable[..., Any]:
        """Return ``base`` or its cached ``torch.compile`` wrapper."""
        if not backend:
            return self.base
        if resolve_backend_mode(backend) == "compile":
            if self._compile is None:
                self._compile = torch.compile(self.base)
            return self._compile
        return self.base


def float_grid_spacing(grid_spacing: abc.Sequence[float]) -> list[float]:
    """Coerce spacings to Python ``float`` (avoids Triton int-division fp32 loss)."""
    return [float(s) for s in grid_spacing]


class BackendRequest(NamedTuple):
    """Canonicalised caller ``backend`` request and resolved internal mode."""

    canonical: str
    mode: BackendMode | None

    @property
    def strict(self) -> bool:
        """True only when ``backend='compiled'`` was explicitly requested."""
        return self.canonical == "compiled"


def resolved_backend_name(mode: str | None) -> str:
    """Map internal mode (``None``/``'eager'``/``'compile'``) to public name."""
    return _RESOLVED_BACKEND_NAMES[mode]


def resolved_model_gradient_stride(
    models: abc.Sequence[torch.Tensor],
    backend_mode: str | None,
    step_ratio: int,
    sampling_interval: int,
) -> int | None:
    """Return effective model-gradient sampling stride, or ``None`` if disabled."""
    if not torch.is_grad_enabled() or not any(m.requires_grad for m in models):
        return None
    return step_ratio * sampling_interval if backend_mode is None else 1


class _CallbackSchedule(int):
    """User-step callback frequency carrying the call's CFL ``user_step_ratio``."""

    user_step_ratio: int

    def __new__(cls, frequency: int, user_step_ratio: int) -> "_CallbackSchedule":
        result = super().__new__(cls, frequency)
        result.user_step_ratio = user_step_ratio
        return result


def CallbackSchedule(frequency: int, user_step_ratio: int) -> int:  # noqa: N802
    """Return a callback schedule with ``user_step_ratio`` (plain int in compile)."""
    if torch.compiler.is_compiling():
        return int(frequency)
    return _CallbackSchedule(frequency, user_step_ratio)


def execution_stride(
    backend_mode: str | None, step_ratio: int, sampling_interval: int
) -> int:
    """Native history stride, or one user step for eager differentiation."""
    return step_ratio * sampling_interval if backend_mode is None else step_ratio


class _CompatBackendStr(str):
    """Sentinel ``str`` for ``"torch_compile"`` translated from ``python_backend=``."""


def _warn_torch_compile_deprecated(stacklevel: int = 4) -> None:
    warn_deprecated_name(
        'backend="torch_compile"',
        'outer torch.compile(..., fullgraph=True) with backend="auto" '
        '(or backend="eager" for eager-only transforms)',
        stacklevel=stacklevel,
        removal_version="0.4.0",
    )


def _coerce_backend(backend: object) -> BackendRequest:
    """Validate and canonicalise the ``backend`` argument."""
    if not isinstance(backend, str) or backend not in BACKEND_VALUES:
        accepted = ", ".join(repr(v) for v in BACKEND_VALUES)
        raise DeepwaveValueError(f"backend must be one of {accepted}, got {backend!r}.")
    if backend == "torch_compile" and not isinstance(backend, _CompatBackendStr):
        _warn_torch_compile_deprecated(stacklevel=4)
    return BackendRequest(canonical=str(backend), mode=_BACKEND_MODES[backend])


def get_aux_and_stream(
    model: torch.Tensor,
    is_cuda: bool,
) -> tuple[int, Union[int, "torch.Stream"]]:
    """Return ``(device_id, cuda_stream)`` on CUDA or ``(n_threads, 0)`` on CPU."""
    if is_cuda:
        aux = model.get_device()
        return aux, torch.cuda.current_stream(aux)
    from deepwave._engine.native import USE_OPENMP

    return (max(1, torch.get_num_threads()), 0) if USE_OPENMP else (1, 0)


def allocate_model_gradients(
    models: abc.Sequence[torch.Tensor],
    model_batched: abc.Sequence[bool],
    n_shots: int,
    is_cuda: bool,
    storage_mode: "_StorageModeEnum",
    device: torch.device,
    dtype: torch.dtype,
    *,
    requires_grad_flags: abc.Sequence[bool] | None = None,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Allocate gradient and per-shot CUDA scratch buffers for models."""
    rg_flags = (
        [m.requires_grad for m in models]
        if requires_grad_flags is None
        else [bool(f) for f in requires_grad_flags]
    )
    grad_models = [torch.empty(0, device=device, dtype=dtype) for _ in models]
    grad_models_tmp = [torch.empty(0, device=device, dtype=dtype) for _ in models]
    for i, model in enumerate(models):
        if rg_flags[i]:
            grad_models[i].resize_(*model.shape)
            grad_models[i].fill_(0)

    if storage_mode == _StorageModeEnum.NONE:
        return grad_models, grad_models_tmp

    if is_cuda and n_shots > 1:
        for i, model in enumerate(models):
            if rg_flags[i] and not model_batched[i]:
                grad_models_tmp[i].resize_(n_shots, *model.shape)
                grad_models_tmp[i].fill_(0)

    return grad_models, grad_models_tmp


def models_requiring_grad_names(
    spec: "PropagatorSpec", models: abc.Sequence[torch.Tensor], ndim: int
) -> tuple[list[str], str]:
    """Return ``(names, qualifier)`` for models with ``requires_grad=True``."""
    try:
        return _propagator_models_requiring_grad(spec.name, models, ndim), ""
    except AttributeError:
        return (
            [
                n
                for n, m in zip(spec.model_names(ndim), models, strict=True)
                if m.requires_grad
            ],
            " (internal model names, derived from the model arguments)",
        )


def check_born_storage_mode_none(
    spec: "PropagatorSpec",
    backend_mode: str | None,
    storage_mode: str,
    models: abc.Sequence[torch.Tensor],
    sources: abc.Sequence[torch.Tensor],
    wavefields: abc.Sequence[torch.Tensor],
) -> None:
    """Reject ``storage_mode='none'`` on Born propagators needing any gradient."""
    if (
        backend_mode is None
        and storage_mode == "none"
        and torch.is_grad_enabled()
        and any_requires_grad(models, sources, wavefields)
    ):
        raise DeepwaveRuntimeError(
            f'{spec.name}: storage_mode="none" cannot compute gradients; '
            'use "device", "cpu", or "disk".'
        )


def check_storage_mode_model_gradient(
    spec: "PropagatorSpec",
    models: abc.Sequence[torch.Tensor],
    ndim: int,
    storage_mode: "_StorageModeEnum",
    *,
    user_models_requiring_grad: abc.Sequence[str] | None = None,
) -> None:
    """Reject ``storage_mode='none'`` when any model requires a gradient."""
    if storage_mode != _StorageModeEnum.NONE:
        return
    if not any(m.requires_grad for m in models):
        return
    if user_models_requiring_grad:
        requiring, qualifier = list(user_models_requiring_grad), ""
    else:
        requiring, qualifier = models_requiring_grad_names(spec, models, ndim)
    if not requiring:
        return
    raise DeepwaveRuntimeError(
        f'{spec.name} storage_mode="none" retains no forward '
        "wavefield history, so it cannot compute a model "
        "gradient; it is a forward-only (no-grad) low-memory "
        f"mode. {', '.join(requiring)}{qualifier} "
        f"require{'s' if len(requiring) == 1 else ''} grad -- use "
        'storage_mode of "device", "cpu", or "disk" for the '
        "backward pass. (Gradients with respect to the source "
        "amplitudes and the initial wavefields do not need the "
        'forward history and remain available in "none" mode for '
        "this propagator; acoustic_born and elastic_born reject "
        'every gradient in "none" mode, including those.)'
    )


def backend_failure_message(
    propagator: str,
    direction: str,
    status: int,
    storage_mode_str: str = "device",
    storage_path: str | None = None,
) -> str:
    """Build diagnostic error message for a non-zero native status code."""
    disk_clause = ""
    if storage_mode_str == "disk" and storage_path is not None:
        from deepwave._storage import _free_bytes, format_bytes

        free = _free_bytes(storage_path)
        room = "" if free is None else f" has {format_bytes(free)} free and"
        disk_clause = (
            f' With storage_mode="disk" this is most often a disk write '
            f"failure: storage_path={storage_path!r}{room} this run's "
            "wavefield history is written there. Check that the directory is "
            'writable and has room, or use storage_mode="cpu".'
        )
    return (
        f"Compiled backend failed: the {propagator!r} propagator's compiled "
        f"{direction} pass returned non-zero status code {status}."
        f"{disk_clause} See "
        "docs/troubleshooting.rst (the 'Compiled backend failed' section) "
        "for common causes and how to get more diagnostic information."
    )


def invoke_forward_callback(
    callback: "Callback", state: "CallbackState", *, differentiable: bool
) -> None:
    """Invoke a forward callback, forbidding in-place edits under autograd."""
    state._forward_mutation_allowed = not differentiable  # noqa: SLF001
    if not differentiable:
        callback(state)
        return
    tracked = [*state._wavefields.values(), *state._models.values()]  # noqa: SLF001
    versions = [t._version for t in tracked]  # noqa: SLF001
    callback(state)
    if any(t._version != v for t, v in zip(tracked, versions, strict=True)):  # noqa: SLF001
        raise DeepwaveRuntimeError(
            "A forward_callback changed a wavefield or model during a "
            "differentiable run. The callback has no adjoint for that edit; "
            "use an observational callback or run under torch.no_grad()."
        )


def run_backend_loop(
    *,
    propagator: str,
    direction: str,
    active: bool,
    n_outer: int,
    step_ratio: int,
    callback: Optional["Callback"],
    callback_frequency: int,
    call: Callable[[int, int], int],
    build_state: Callable[[int], "CallbackState"],
    swap: Callable[[], None] | None = None,
    grad_scratch: abc.Sequence[torch.Tensor] | None = None,
    storage_mode_str: str = "device",
    storage_path: str | None = None,
    forbid_forward_mutation: bool = False,
) -> None:
    """Run the chunked forward/backward time-stepping loop with callbacks."""
    if not active:
        return
    if direction not in ("forward", "backward"):
        raise DeepwaveValueError(
            f"direction must be 'forward' or 'backward', got {direction}"
        )
    internal_nt = n_outer * step_ratio
    user_step_ratio = getattr(callback_frequency, "user_step_ratio", step_ratio)
    if internal_nt % user_step_ratio:
        raise AssertionError("callback user steps must align with internal time")
    user_nt = internal_nt // user_step_ratio
    observed = list(range(0, user_nt, int(callback_frequency))) if callback else [0]
    boundaries = [step * user_step_ratio for step in observed] + [internal_nt]
    chunks = len(observed)
    zero_scratch = (
        [t for t in (grad_scratch or ()) if t.numel() > 0]
        if direction == "backward" and chunks > 1
        else []
    )
    sequence = range(chunks) if direction == "forward" else range(chunks - 1, -1, -1)
    for chunk, index in enumerate(sequence):
        user_step = observed[index]
        start, end = boundaries[index], boundaries[index + 1]
        if zero_scratch and chunk > 0:
            for scratch in zero_scratch:
                scratch.zero_()
        if direction == "forward" and callback is not None:
            invoke_forward_callback(
                callback, build_state(user_step), differentiable=forbid_forward_mutation
            )
        length = end - start
        status = call(start if direction == "forward" else end, length)
        if status != 0:
            raise DeepwaveRuntimeError(
                backend_failure_message(
                    propagator, direction, status, storage_mode_str, storage_path
                )
            )
        if swap is not None and length % 2 != 0:
            swap()
        if direction == "backward" and callback is not None:
            callback(build_state(user_step))


def reject_unsupported_python_backend_options(
    spec: PropagatorSpec,
    backend: str,
    *,
    storage_mode: StorageMode,
    storage_compression: bool,
    has_backward_callback: bool,
    is_batched: bool,
    storage_dtype: torch.dtype | None = None,
) -> None:
    """Reject storage/callback options unsupported by a pure-Python backend."""
    storage_mode_enum(storage_mode)
    backend_label = "torch_compile" if backend == "compile" else backend

    def _remedy(feature: str) -> str:
        if spec.has_compiled_backend:
            suffix = f" for {feature}" if feature else ""
            return (
                'use the default backend="auto" (which selects the compiled '
                f"backend here){suffix}."
            )
        return (
            f"{feature or 'backward_callback'} is not available for {spec.name} at all "
            "(it has no compiled C/CUDA backend to fall back to)."
        )

    if storage_mode not in spec.python_backend_storage_modes:
        supported = " or ".join(f'"{m}"' for m in spec.python_backend_storage_modes)
        unsupported = "/".join(
            m for m in _ALL_STORAGE_MODES if m not in spec.python_backend_storage_modes
        )
        raise DeepwaveRuntimeError(
            f'storage_mode="{storage_mode}" is not supported by {spec.name}\'s '
            f'backend="{backend}" (supported: {supported}); '
            f"{_remedy(f'{unsupported} storage')}"
        )
    if storage_compression:
        raise DeepwaveRuntimeError(
            f"Storage compression is not supported by {spec.name}'s "
            f'backend="{backend}"; {_remedy("compressed storage")}'
        )
    if storage_dtype is not None:
        raise DeepwaveRuntimeError(
            f"Storage(dtype={storage_dtype}) is only supported on the "
            f'compiled backend (got backend="{backend_label}"); '
            'pass backend="auto" or backend="compiled".'
        )
    if has_backward_callback:
        if not spec.python_backend_backward_callback:
            raise DeepwaveRuntimeError(
                f"backward_callback is not supported by {spec.name}'s "
                f'backend="{backend}"; {_remedy("")}'
            )
        if is_batched:
            raise DeepwaveRuntimeError(
                "backward_callback is not supported inside vmap by "
                f'{spec.name}\'s backend="{backend}".'
            )


def check_checkpoint_segments(
    propagator: Callable[..., Any],
    spec: "PropagatorSpec",
    arguments: "abc.Mapping[str, Any]",
    n_segments: Any,
) -> tuple[list[str], list[str], list[str]]:
    """Validate ``checkpoint_segments=`` and extract model/source parameter roles."""
    if isinstance(n_segments, bool):
        raise DeepwaveTypeError(
            "checkpoint_segments must be an int (a number of time segments), "
            f"not a bool, but got {n_segments!r}."
        )
    if not isinstance(n_segments, int) or n_segments < 1:
        raise DeepwaveValueError(
            "checkpoint_segments must be a positive int (a number of time "
            f"segments), but got {n_segments!r}."
        )
    parameters = list(inspect.signature(propagator).parameters)
    required_models = parameters[: parameters.index("grid_spacing")]
    model_names = {
        n for ndim in spec.ndims for n in _propagator_user_model_names(spec.name, ndim)
    }
    optional_models = [
        n for n in parameters if n in model_names and n not in required_models
    ]
    source_names = [n for n in parameters if n.startswith("source_amplitudes")]

    def reject(name: str, why: str, instead: str) -> None:
        raise DeepwaveValueError(
            f"{name}= is not supported with checkpoint_segments=: {why} {instead}"
        )

    if arguments.get("nt") is not None and not any(
        arguments.get(n) is not None for n in source_names
    ):
        reject(
            "nt",
            "with no source amplitudes there is no record for the driver to "
            "divide into segments, and nt would be re-applied to every one "
            "of them.",
            "Pass source amplitudes of the length you want.",
        )
    for name in parameters:
        if name.endswith(_INITIAL_FIELD_SUFFIXES) and arguments.get(name) is not None:
            reject(
                name,
                "an initial field would be re-applied at every segment "
                "boundary, overwriting the state threaded between segments.",
                "Pass initial_state= instead.",
            )
    for name in ("forward_callback", "backward_callback"):
        if arguments.get(name) is not None:
            reject(
                name,
                "each segment restarts the step counter, so the step index "
                "the callback sees would be wrong and the per-segment "
                "histories would not compose.",
                "Drive the segments yourself with "
                "deepwave.checkpointing.run_segments if you need per-step "
                "callbacks.",
            )
    return required_models, optional_models, source_names


def delegate_checkpoint_segments(
    propagator: Callable[..., Any],
    spec: "PropagatorSpec",
    arguments: dict[str, Any],
    *,
    n_segments: int | None = None,
    schedule: Literal["uniform", "revolve"] = "uniform",
    max_checkpoints: int | None = None,
    checkpoint_device: str | torch.device | None = None,
) -> "PropagatorOutput":
    """Delegate a segmented or ``revolve()`` propagator call to ``run_segments``."""
    from deepwave.checkpointing import run_segments

    if n_segments is None:
        n_segments = arguments.pop("checkpoint_segments")
    resolve_survey_mappings(spec, arguments)
    required_models, optional_models, source_names = check_checkpoint_segments(
        propagator, spec, arguments, n_segments
    )
    signature = inspect.signature(propagator)
    model_args = [arguments.pop(n) for n in required_models]
    grid_spacing = arguments.pop("grid_spacing")
    dt = arguments.pop("dt")
    source_amplitudes: dict[str, torch.Tensor] = {
        n: val for n in source_names if (val := arguments.pop(n)) is not None
    }
    nt = arguments.pop("nt", None)
    if nt is not None:
        nt = set_nt(nt, list(source_amplitudes.values()), 1)
        fitted = fit_source_amplitudes_to_nt(list(source_amplitudes.values()), nt)
        source_amplitudes = {
            k: v
            for k, v in zip(source_amplitudes, fitted, strict=True)
            if v is not None
        }
    optional_model_args = {
        n: val for n in optional_models if (val := arguments.pop(n)) is not None
    }
    storage_arguments = {
        n: arguments.pop(n) for n in _STORAGE_PARAMETERS if n in arguments
    }
    initial_state = arguments.pop("initial_state", None)
    forwarded = {
        n: v for n, v in arguments.items() if signature.parameters[n].default is not v
    }
    # For uniform checkpoint_segments on propagators and survey(), use
    # non-reentrant torch.utils.checkpoint so backward(), backward(inputs=...),
    # retain_graph, torch.autograd.grad(), create_graph=True, and torch.compile
    # all work transparently with the same per-segment memory footprint.
    eff_use_reentrant = schedule != "uniform"
    return run_segments(
        propagator,
        model_args,
        grid_spacing,
        dt,
        source_amplitudes,
        n_segments,
        initial_state=initial_state,
        checkpoint=True,
        schedule=schedule,
        max_checkpoints=max_checkpoints,
        checkpoint_device=checkpoint_device,
        use_reentrant=eff_use_reentrant,
        optional_model_args=optional_model_args or None,
        **storage_arguments,
        **forwarded,
    )


def receiver_output_names(spec: "PropagatorSpec") -> abc.Set[str]:
    """Return output names corresponding to receiver recordings (non-state)."""
    return (
        set(spec.output_names(3))
        - set(spec.wavefield_names(3))
        - set(spec.public_state_names(3))
        - {"auxiliary_state"}
    )


def flat_state(
    out: PropagatorOutput, spec: "PropagatorSpec", ndim: int, n_mechanisms: int = 1
) -> dict[str, torch.Tensor]:
    """Flatten a ``PropagatorOutput``'s state into ``{internal_name: tensor}``."""
    values = out.as_dict()
    state = values.pop("auxiliary_state", None)
    if state is not None:
        values.update(state.as_dict())
    public = spec.public_state_name_map(ndim, n_mechanisms)
    return {name: values[public[name]] for name in public}


def any_requires_grad(*groups: Any) -> bool:
    """Return True if any tensor in ``groups`` (tensors or iterables) requires grad."""
    for group in groups:
        if group is None:
            continue
        if isinstance(group, torch.Tensor):
            if group.requires_grad:
                return True
            continue
        for t in group:
            if t is not None and t.requires_grad:
                return True
    return False


@dataclass
class BackendState:
    """Prepared tensors and metadata passed to the native C/CUDA engine."""

    spec: "PropagatorSpec"
    ndim: int
    models: list[torch.Tensor]
    source_amplitudes: list[torch.Tensor]
    sources_i: list[torch.Tensor]
    receivers_i: list[torch.Tensor]
    wavefields: list[torch.Tensor]
    receiver_amplitudes: list[torch.Tensor]
    storage_manager: "StorageManager"
    pml_profiles: list[torch.Tensor]
    grid_spacing: list[float]
    dt: float
    nt: int
    step_ratio: int
    pml_width: list[int]
    n_shots: int
    model_shape: tuple[int, ...]
    fd_pad: int
    fd_pad_list: list[int]
    bc: list[int]
    n_sources_per_shot: list[int]
    n_receivers_per_shot: list[int]
    aux: int
    stream: Any
    grad_models: list[torch.Tensor]
    grad_models_tmp: list[torch.Tensor]
    grad_sources: list[torch.Tensor]
    grad_receivers: list[torch.Tensor]
    aux_wavefields: list[torch.Tensor]
    native_work: list[torch.Tensor | None] | None = None
    pml_slab: Any | None = None

    def output_slice_for(self, tensor: torch.Tensor) -> tuple[Any, ...]:
        fd = self.fd_pad_list
        return (
            slice(None),
            *(
                slice(fd[2 * i], tensor.shape[1 + i] - fd[2 * i + 1])
                for i in range(self.ndim)
            ),
        )

    def storage_grad_flag(self, requires_grad: bool) -> bool:
        return (
            requires_grad and self.storage_manager.storage_mode != _StorageModeEnum.NONE
        )


def _grid_padding(staggered: bool, fd_pad: int, ndim: int) -> list[int]:
    return [fd_pad, fd_pad - 1] * ndim if staggered else [fd_pad] * (2 * ndim)


def _pml_region(
    staggered: bool,
    direction: str,
    model_shape: abc.Sequence[int],
    pml_width: abc.Sequence[int],
    fd_pad: int,
    ndim: int,
) -> tuple[list[int], list[int]]:
    """Compute ``[pml_b, pml_e)`` interior bounds skipped by PML kernels."""
    if staggered:
        lo = fd_pad if direction == "forward" else 2 * fd_pad
        hi = (fd_pad - 1) if direction == "forward" else (2 * fd_pad - 1)
        clamp = fd_pad - 1
    else:
        lo = hi = 2 * fd_pad if direction == "forward" else 3 * fd_pad
        clamp = fd_pad
    pml_b = [min(pml_width[2 * i] + lo, model_shape[i] - clamp) for i in range(ndim)]
    pml_e = [
        max(pml_b[i], model_shape[i] - pml_width[2 * i + 1] - hi) for i in range(ndim)
    ]
    return pml_b, pml_e


def bc_begins_ends(boundary: list[int] | None, ndim: int) -> list[int]:
    """Reorder face boundary codes to begins-then-ends order for C/CUDA."""
    if boundary is None:
        return []
    return [int(boundary[2 * i]) for i in range(ndim)] + [
        int(boundary[2 * i + 1]) for i in range(ndim)
    ]


def model_batched(models: list[torch.Tensor], ndim: int) -> list[bool]:
    return [m.ndim == ndim + 1 and m.shape[0] > 1 for m in models]


def per_model_slot_flags(model_requires_grad: abc.Sequence[bool]) -> list[bool]:
    return list(model_requires_grad)


def _per_model_storage_flags(models: list[torch.Tensor], ndim: int) -> list[bool]:
    del ndim
    return [m.requires_grad for m in models]


@dataclass
class ForwardSavedState:
    """State bundled from ``run_forward_engine`` to ``Function.setup_context``."""

    needs_backward: bool
    grid_spacing: list[float]
    dt: float
    nt: int
    n_shots: int
    step_ratio: int
    accuracy: int
    pml_width: list[int]
    source_amplitudes_requires_grad: list[bool]
    backward_callback: Optional["Callback"]
    callback_frequency: int
    storage_manager: "StorageManager"
    raw_forward_storage_manager: Optional["StorageManager"] = None
    store_raw_forward: bool = False
    models_requires_grad: list[bool] = field(default_factory=list)
    wavefields_requires_grad: list[bool] = field(default_factory=list)
    extra_models_requires_grad: list[bool] = field(default_factory=list)
    input_wf_expand_mask: tuple[bool, ...] = ()


def any_level_requires_grad(tensor: torch.Tensor) -> bool:
    """Return True if ``tensor`` requires grad at any active functorch level."""
    if not torch.is_grad_enabled():
        return False
    if _torch_is_compiling():
        return bool(tensor.requires_grad)
    cur = tensor
    while True:
        if cur.requires_grad:
            return True
        if _functorch.is_functorch_wrapped_tensor(cur):
            cur = _functorch.get_unwrapped(cur)
        else:
            return False


def push_grad_hints(args: tuple[Any, ...]) -> bool:
    """Push per-tensor ``requires_grad`` hints when inside a functorch transform."""
    if _torch_is_compiling():
        return False
    stack = getattr(_grad_hint_tls, "stack", None)
    if not torch.is_grad_enabled():
        if stack:
            stack.append(None)
            return True
        return False
    first_tensor_idx = -1
    has_functorch = False
    for idx, arg in enumerate(args):
        if isinstance(arg, torch.Tensor):
            if first_tensor_idx < 0:
                first_tensor_idx = idx
            if _functorch.is_functorch_wrapped_tensor(arg):
                has_functorch = True
    if not has_functorch or first_tensor_idx < 0:
        if stack:
            stack.append(None)
            return True
        return False
    hints = tuple(
        any_level_requires_grad(a) if isinstance(a, torch.Tensor) else False
        for a in args[first_tensor_idx:]
    )
    if stack is None:
        stack = []
        _grad_hint_tls.stack = stack
    stack.append(hints)
    return True


def pop_grad_hints() -> None:
    stack = getattr(_grad_hint_tls, "stack", None)
    if stack:
        stack.pop()


def _current_grad_hints() -> tuple[bool, ...] | None:
    stack = getattr(_grad_hint_tls, "stack", None)
    return stack[-1] if stack else None


def make_vmap_carrier(
    tensors: abc.Sequence[torch.Tensor], device: torch.device
) -> torch.Tensor:
    """Build a 0-byte tensor tagged with every active forward ``vmap`` layer."""
    carrier = torch.zeros(0, dtype=torch.int8, device=device)
    for t in tensors:
        if is_vmap_batched(t):
            carrier = carrier + t.reshape(t.numel())[:0].to(torch.int8)
    return carrier


def _forward_oom_estimate_line(
    spec: "PropagatorSpec",
    model_shape: tuple[int, ...],
    nt: int,
    n_shots: int,
    dtype: torch.dtype,
    device: torch.device,
    accuracy: int,
    pml_width: list[int],
    step_ratio: int,
    storage_mode_str: StorageMode,
    storage_compression: bool,
    models: abc.Sequence[torch.Tensor] | None = None,
) -> str | None:
    try:
        ndim = len(model_shape)
        fd_pad_total = accuracy - 1 if spec.staggered else accuracy
        unpadded = tuple(
            model_shape[d] - fd_pad_total - pml_width[2 * d] - pml_width[2 * d + 1]
            for d in range(ndim)
        )
        if not all(s > 0 for s in unpadded):
            return None
        mrg = (
            None
            if models is None
            else _propagator_models_requiring_grad(spec.name, models, ndim)
        )
        est = estimate_memory(
            spec.name,
            unpadded,
            nt,
            n_shots,
            dtype,
            accuracy=accuracy,
            pml_width=pml_width,
            model_gradient_sampling_interval=step_ratio,
            storage_mode=storage_mode_str,
            models_requiring_grad=mrg,
            storage_compression=storage_compression,
            device=device,
        )
        return (
            " deepwave.estimate_memory predicts at least "
            f"{est['total_bytes_lower_bound'] / 1e9:.2f} GB "
            "(forward + backward) for this configuration."
        )
    except Exception:  # noqa: BLE001 - best-effort estimate; never mask OOM
        return None


def _forward_oom_message(
    spec: "PropagatorSpec",
    model_shape: tuple[int, ...],
    nt: int,
    n_shots: int,
    dtype: torch.dtype,
    device: torch.device,
    accuracy: int,
    pml_width: list[int],
    step_ratio: int,
    storage_mode_str: StorageMode,
    storage_compression: bool,
    models: abc.Sequence[torch.Tensor] | None = None,
) -> str:
    msg = (
        f"{spec.name} propagation ran out of GPU memory for this "
        f"configuration: padded model shape {model_shape}, nt={nt}, "
        f"n_shots={n_shots}, dtype={dtype}."
    )
    est_line = _forward_oom_estimate_line(
        spec,
        model_shape,
        nt,
        n_shots,
        dtype,
        device,
        accuracy,
        pml_width,
        step_ratio,
        storage_mode_str,
        storage_compression,
        models,
    )
    if est_line is not None:
        msg += est_line
    return (
        msg + " To reduce memory use, consider: shot batching (chunk n_shots "
        'across calls), storage_mode="cpu" or "disk"'
        + ("" if storage_compression else ", storage_compression=True")
        + ", model_gradient_sampling_interval, or "
        "checkpointing via torch.utils.checkpoint over "
        "deepwave.checkpointing.run_segments."
    )


def _n_per_shot(tensors: abc.Sequence[torch.Tensor], n_shots: int) -> list[int]:
    return [
        t.shape[1] if t.ndim >= 2 else (t.numel() // n_shots if n_shots > 0 else 0)
        for t in tensors
    ]


def _build_model_dict(
    names: abc.Sequence[str],
    tensors: abc.Sequence[torch.Tensor],
    *,
    exclude: abc.Sequence[str] | None = None,
    extra: abc.Mapping[str, torch.Tensor] | None = None,
    nonempty_only: bool = False,
) -> dict[str, torch.Tensor]:
    out = {
        n: t
        for n, t in zip(names, tensors, strict=True)
        if not nonempty_only or t.numel() > 0
    }
    if exclude:
        for n in exclude:
            out.pop(n, None)
    if extra:
        out.update(
            {n: t for n, t in extra.items() if not nonempty_only or t.numel() > 0}
        )
    return out


def run_forward_engine(
    spec: "PropagatorSpec",
    *,
    pml_profiles: list[torch.Tensor],
    grid_spacing: list[float],
    dt: float,
    nt: int,
    step_ratio: int,
    accuracy: int,
    pml_width: list[int],
    n_shots: int,
    forward_callback: Optional["Callback"],
    backward_callback: Optional["Callback"],
    callback_frequency: int,
    storage_mode_str: StorageMode,
    storage_path: str,
    storage_compression: bool,
    storage_dtype: torch.dtype | None = None,
    args: abc.Sequence[torch.Tensor],
    storage_flags: Callable[
        [list[torch.Tensor], int], list[bool]
    ] = _per_model_storage_flags,
    zero_wavefields: Callable[..., None],
    make_call: Callable[["BackendState", int, int], int],
    make_aux_wavefields: Callable[[list[torch.Tensor], int], list[torch.Tensor]]
    | None = None,
    swap: Callable[["BackendState"], None] | None = None,
    boundary: list[int] | None = None,
    raw_forward_storage_manager: Optional["StorageManager"] = None,
    store_raw_forward: bool = False,
    wavefield_names_override: list[str] | None = None,
    extra_models: abc.Mapping[str, torch.Tensor] | None = None,
    exclude_model_names: abc.Sequence[str] | None = None,
    is_mpml: bool = False,
    is_pm: bool = False,
    allow_compact_pml: bool = True,
    user_models_requiring_grad: abc.Sequence[str] | None = None,
) -> tuple[tuple[torch.Tensor, ...], "ForwardSavedState"]:
    """Execute one compiled forward pass and return ``(outputs, ForwardSavedState)``."""
    from deepwave._engine.native import validate_compiled_target
    from deepwave._engine.storage_plan import (
        compute_wf_expand_mask,
        plan_pml_slabs,
        plan_storage_slots,
    )
    from deepwave.types import CallbackState

    ndim = len(grid_spacing)
    n_wf_override = (
        len(wavefield_names_override) if wavefield_names_override is not None else None
    )
    models, source_amplitudes, sources_i, receivers_i, wavefields = (
        spec.split_backend_args(ndim, args, n_wf_override)
    )
    models = [m.contiguous() for m in models]
    source_amplitudes = [a.contiguous() for a in source_amplitudes]
    pml_profiles = [p.contiguous() for p in pml_profiles]
    sources_i = [s.contiguous() for s in sources_i]
    receivers_i = [r.contiguous() for r in receivers_i]

    hints = _current_grad_hints()
    n_m, n_s, n_w = len(models), len(source_amplitudes), len(wavefields)
    extra_vals = list(extra_models.values()) if extra_models else []
    n_extra = len(extra_vals)
    if hints is not None and len(hints) >= n_m + n_s + n_w:
        wf_end = len(hints) - n_extra
        m_rg = [m.requires_grad or h for m, h in zip(models, hints[:n_m], strict=True)]
        s_rg = [
            a.requires_grad or h
            for a, h in zip(source_amplitudes, hints[n_m : n_m + n_s], strict=True)
        ]
        w_rg = [
            w.requires_grad or h
            for w, h in zip(wavefields, hints[wf_end - n_w : wf_end], strict=True)
        ]
        extra_rg = [
            e.requires_grad or h
            for e, h in zip(extra_vals, hints[wf_end:], strict=True)
        ]
    else:
        m_rg = [m.requires_grad for m in models]
        s_rg = [a.requires_grad for a in source_amplitudes]
        w_rg = [w.requires_grad for w in wavefields]
        extra_rg = [e.requires_grad for e in extra_vals]

    flag_models = [
        m if (m.requires_grad or not req) else m.detach().requires_grad_(True)
        for m, req in zip(models, m_rg, strict=True)
    ]
    device, dtype, is_cuda = models[0].device, models[0].dtype, models[0].is_cuda
    model_shape = tuple(models[0].shape[-ndim:])
    try:
        storage_mode = resolve_storage_mode(storage_mode_str, device)
        check_storage_mode_model_gradient(
            spec,
            flag_models,
            ndim,
            storage_mode,
            user_models_requiring_grad=user_models_requiring_grad,
        )
        n_src_per = _n_per_shot(sources_i, n_shots)
        n_rec_per = _n_per_shot(receivers_i, n_shots)

        fd_pad = accuracy // 2
        fd_pad_list = _grid_padding(spec.staggered, fd_pad, ndim)
        bc = bc_begins_ends(boundary, ndim)
        validate_compiled_target(spec, ndim, accuracy, dtype, device)

        splan = plan_storage_slots(
            spec,
            storage_flags(flag_models, ndim),
            ndim,
            model_shape,
            accuracy,
            pml_width,
            is_mpml=is_mpml,
            storage_compression=bool(storage_compression),
            storage_dtype=storage_dtype,
            is_pm=is_pm,
            device_type=device.type,
        )
        storage_manager = StorageManager(
            model_shape,
            dtype,
            n_shots,
            nt,
            step_ratio,
            storage_mode,
            storage_compression,
            storage_path,
            device,
            is_cuda,
            storage_dtype=storage_dtype,
        )
        storage_manager.models_requires_grad = list(m_rg)
        storage_manager.pm_c_requires_grad = list(extra_rg) if extra_rg else None
        storage_manager.carrier_flags = splan.carrier_flags
        for s_shape in splan.slot_shapes:
            storage_manager.allocate(s_shape is not None, slot_shape=s_shape)

        needs_backward = any(m_rg) or any(s_rg) or any(w_rg) or any(extra_rg)
        cb_wf_names = (
            wavefield_names_override
            if wavefield_names_override is not None
            else spec.wavefield_names(ndim)
        )
        pml_slab = plan_pml_slabs(
            spec,
            ndim,
            model_shape,
            accuracy,
            pml_width,
            is_mpml=is_mpml,
            has_callbacks=(
                not allow_compact_pml
                or forward_callback is not None
                or backward_callback is not None
            ),
        )
        mask = compute_wf_expand_mask(
            pml_slab, spec, ndim, 1, wavefields, wf_names=cb_wf_names
        )
        input_wf_expand_mask = mask if mask is not None else (False,) * len(wavefields)
        saved_state = ForwardSavedState(
            needs_backward=needs_backward,
            grid_spacing=grid_spacing,
            dt=dt,
            nt=nt,
            n_shots=n_shots,
            step_ratio=step_ratio,
            accuracy=accuracy,
            pml_width=pml_width,
            source_amplitudes_requires_grad=s_rg,
            backward_callback=backward_callback,
            callback_frequency=callback_frequency,
            storage_manager=storage_manager,
            raw_forward_storage_manager=raw_forward_storage_manager,
            store_raw_forward=store_raw_forward,
            models_requires_grad=m_rg,
            wavefields_requires_grad=w_rg,
            extra_models_requires_grad=extra_rg,
            input_wf_expand_mask=input_wf_expand_mask,
        )

        size_with_batch = (n_shots, *model_shape)
        all_wf_empty = all(w.numel() == 0 for w in wavefields)
        if pml_slab is not None:
            wavefields = [
                create_or_pad(
                    pml_slab.pack_if_full(w, wf_name),
                    fd_pad_list,
                    device,
                    dtype,
                    (n_shots, *pml_slab.padded_shape_for(wf_name)),
                )
                for wf_name, w in zip(cb_wf_names, wavefields, strict=True)
            ]
        else:
            wavefields = [
                create_or_pad(w, fd_pad_list, device, dtype, size_with_batch)
                for w in wavefields
            ]
        aux_wavefields = (
            make_aux_wavefields(wavefields, ndim)
            if make_aux_wavefields is not None
            else []
        )
        if not (all_wf_empty and spec.name not in ("viscoacoustic", "viscoelastic")):
            zero_wavefields(wavefields, ndim, fd_pad, fd_pad_list, pml_width)

        receiver_amplitudes = [
            torch.zeros((nt, n_shots, n_per), device=device, dtype=dtype)
            if n_per > 0
            else torch.empty(0, device=device, dtype=dtype)
            for n_per in n_rec_per
        ]
        aux, stream = get_aux_and_stream(models[0], is_cuda)
        state = BackendState(
            spec=spec,
            ndim=ndim,
            models=models,
            source_amplitudes=source_amplitudes,
            sources_i=sources_i,
            receivers_i=receivers_i,
            wavefields=wavefields,
            receiver_amplitudes=receiver_amplitudes,
            storage_manager=storage_manager,
            pml_profiles=pml_profiles,
            grid_spacing=grid_spacing,
            dt=dt,
            nt=nt,
            step_ratio=step_ratio,
            pml_width=pml_width,
            n_shots=n_shots,
            model_shape=model_shape,
            fd_pad=fd_pad,
            fd_pad_list=fd_pad_list,
            bc=bc,
            n_sources_per_shot=n_src_per,
            n_receivers_per_shot=n_rec_per,
            aux=aux,
            stream=stream,
            grad_models=[],
            grad_models_tmp=[],
            grad_sources=[],
            grad_receivers=[],
            aux_wavefields=aux_wavefields,
            pml_slab=pml_slab,
        )
        model_dict = _build_model_dict(
            spec.model_names(ndim),
            models,
            exclude=exclude_model_names,
            extra=extra_models,
        )

        def build_state(step: int) -> "CallbackState":
            user_ratio = getattr(callback_frequency, "user_step_ratio", step_ratio)
            return CallbackState(
                dt * user_ratio,
                step,
                dict(zip(cb_wf_names, wavefields, strict=True)),
                model_dict,
                {},
                fd_pad_list,
                pml_width,
                direction="forward",
                n_steps=nt // user_ratio,
                internal_dt=dt,
            )

        run_backend_loop(
            propagator=spec.name,
            direction="forward",
            active=wavefields[0].numel() > 0 and nt > 0,
            n_outer=nt // step_ratio,
            step_ratio=step_ratio,
            callback=forward_callback,
            callback_frequency=callback_frequency,
            call=lambda step, step_nt: make_call(state, step, step_nt),
            swap=(lambda: swap(state)) if swap is not None else None,
            build_state=build_state,
            storage_mode_str=storage_mode_str,
            storage_path=storage_path,
            forbid_forward_mutation=needs_backward
            or any_requires_grad(tuple(extra_models.values()) if extra_models else ()),
        )
        return (
            *[w[state.output_slice_for(w)] for w in wavefields],
            *receiver_amplitudes,
        ), saved_state
    except torch.cuda.OutOfMemoryError as e:
        raise type(e)(
            _forward_oom_message(
                spec,
                model_shape,
                nt,
                n_shots,
                dtype,
                device,
                accuracy,
                pml_width,
                step_ratio,
                storage_mode_str,
                storage_compression,
                models,
            )
        ) from e


def _no_second_order_message(propagator: str) -> str:
    return (
        f"Second-order differentiation (double-backward / Hessian-vector "
        f"products) is not implemented for the {propagator} propagator. Its "
        f"hand-derived adjoint has no analytic second-order path, so attempting "
        f"to differentiate through its backward pass (for example, calling "
        f"torch.autograd.grad(..., create_graph=True) and then differentiating "
        f"the resulting gradient) would silently return incorrect (typically "
        f"zero) results rather than the true second-order derivative. Deepwave "
        f"therefore raises this error instead of returning a wrong answer. "
        f'Re-run the call with backend="eager": that backend steps the same '
        f"physics under native autograd, which differentiates its own backward "
        f"pass, so create_graph=True and the torch.func transforms built on it "
        f"(torch.func.jacrev, torch.func.hessian, torch.func.jvp) give correct "
        f"second-order results there. It is slower than the compiled backend. "
        f"The scalar, acoustic, and elastic propagators support second-order "
        f"differentiation on the compiled backend as well. Failing that, "
        f"compute Hessian-vector products via finite differences of first-order "
        f"gradients (perturb the model, recompute the gradient, and take the "
        f"difference)."
    )


def _is_second_order_call(
    saved_tensors: abc.Sequence[Any], grad_outputs: abc.Sequence[Any]
) -> bool:
    """Return True if backward is inside a genuine second-order autograd graph."""
    if not torch.is_grad_enabled():
        return False
    if _torch_is_compiling():
        return True
    max_gt = 0
    any_dual = False
    any_raw_rg = False
    for tensor in (*saved_tensors, *grad_outputs):
        if not isinstance(tensor, torch.Tensor):
            continue
        n_gt = 0
        cur = tensor
        while _functorch.is_functorch_wrapped_tensor(cur):
            if _functorch.is_gradtrackingtensor(cur):
                n_gt += 1
            elif not _functorch.is_batchedtensor(cur):
                any_dual = True
            cur = _functorch.get_unwrapped(cur)
        max_gt = max(max_gt, n_gt)
        if cur.requires_grad:
            any_raw_rg = True
    return max_gt == 0 or max_gt >= 2 or any_dual or any_raw_rg


def read_saved_tensors(ctx: Any) -> list[torch.Tensor]:
    """Read ``ctx.saved_tensors`` as a mutable list."""
    return list(ctx.saved_tensors)


def _functorch_unsupported_message(transform: str) -> str:
    return (
        f"torch.func.{transform} is not supported on Deepwave's compiled "
        f"(C/CUDA) propagator backend for this propagator/configuration. Re-run "
        f'the propagator with the pure-PyTorch eager backend, backend="eager" '
        f"(slower but fully differentiable and functorch-compatible), which "
        f"supports {transform} through native autograd."
    )


def saved_state_ndim(ctx: Any, propagator: str) -> int:
    """Return ``len(ctx.grid_spacing)``, raising an actionable error if absent."""
    grid_spacing = getattr(ctx, "grid_spacing", None)
    if grid_spacing is None:
        raise DeepwaveRuntimeError(
            f"deepwave.{propagator}'s backward pass was reached without the "
            "state that its forward pass saves. On Deepwave's compiled "
            "(C/CUDA) backend that happens under the reverse-mode torch.func "
            "transforms -- torch.func.grad, torch.func.vjp, torch.func.jacrev "
            "and torch.func.hessian -- which hide the inputs' requires_grad "
            "from the forward pass and then differentiate anyway. Re-run the "
            'propagator with the pure-PyTorch eager backend, backend="eager" '
            "(slower, but every torch.func transform works through native "
            "autograd there). An ordinary .backward() or torch.autograd.grad "
            "on the compiled backend is unaffected, and forward-mode "
            "torch.func.jvp is supported on the compiled backend of scalar, "
            "acoustic and elastic."
        )
    return len(grid_spacing)


def unsupported_jvp(ctx: Any, *tangents: Any) -> tuple[torch.Tensor, ...]:
    del ctx, tangents
    raise DeepwaveRuntimeError(_functorch_unsupported_message("jvp"))


def run_backward_core(
    spec: "PropagatorSpec",
    *,
    models: list[torch.Tensor],
    sources_i: list[torch.Tensor],
    receivers_i: list[torch.Tensor],
    source_amplitudes: list[torch.Tensor],
    pml_profiles: list[torch.Tensor],
    grad_wavefields: list[torch.Tensor],
    grad_receivers: list[torch.Tensor],
    grid_spacing: list[float],
    dt: float,
    nt: int,
    n_shots: int,
    step_ratio: int,
    accuracy: int,
    pml_width: list[int],
    source_amplitudes_requires_grad: list[bool],
    storage_manager: "StorageManager",
    backward_callback: Optional["Callback"],
    callback_frequency: int,
    grad_model_batched: Callable[[list[torch.Tensor], int], list[bool]] = model_batched,
    make_aux_wavefields: Callable[[list[torch.Tensor], int], list[torch.Tensor]]
    | None = None,
    zero_wavefields: Callable[..., None],
    make_call: Callable[["BackendState", int, int], int],
    swap: Callable[["BackendState"], None] | None = None,
    wavefield_names: list[str] | None = None,
    boundary: list[int] | None = None,
    forward_wavefields: Callable[[int], dict[str, torch.Tensor] | None] | None = None,
    extra_grad_scratch: abc.Sequence[torch.Tensor] | None = None,
    extra_models: abc.Mapping[str, torch.Tensor] | None = None,
    exclude_model_names: abc.Sequence[str] | None = None,
    extra_grad_models: abc.Mapping[str, torch.Tensor] | None = None,
    exclude_grad_model_names: abc.Sequence[str] | None = None,
    pml_slab: Any | None = None,
) -> "BackendState":
    """Execute one compiled adjoint pass and return its populated ``BackendState``."""
    from deepwave._engine.native import validate_compiled_target
    from deepwave.types import CallbackState

    ndim = len(grid_spacing)
    models = [m.contiguous() for m in models]
    eff_mrg = getattr(storage_manager, "models_requires_grad", None)
    if (
        eff_mrg is not None
        and len(eff_mrg) == len(models)
        and not torch.is_grad_enabled()
    ):
        models = [
            m if (m.requires_grad or not req) else m.detach().requires_grad_(True)
            for m, req in zip(models, eff_mrg, strict=True)
        ]

    device, dtype, is_cuda = models[0].device, models[0].dtype, models[0].is_cuda
    model_shape = tuple(models[0].shape[-ndim:])
    n_src_per = _n_per_shot(sources_i, n_shots)
    n_rec_per = _n_per_shot(receivers_i, n_shots)

    grad_sources = [
        torch.zeros((nt, n_shots, n_src_per[i]), device=device, dtype=dtype)
        if req
        else torch.empty(0, device=device, dtype=dtype)
        for i, req in enumerate(source_amplitudes_requires_grad)
    ]

    fd_pad = accuracy // 2
    fd_pad_list = _grid_padding(spec.staggered, fd_pad, ndim)
    size_with_batch = (n_shots, *model_shape)
    names = (
        wavefield_names if wavefield_names is not None else spec.wavefield_names(ndim)
    )
    all_gwf_empty = all(w.numel() == 0 for w in grad_wavefields)
    if pml_slab is not None:
        grad_wavefields = [
            create_or_pad(
                pml_slab.pack_if_full(w, wf_name),
                fd_pad_list,
                device,
                dtype,
                (n_shots, *pml_slab.padded_shape_for(wf_name)),
            )
            for wf_name, w in zip(names, grad_wavefields, strict=True)
        ]
    elif all_gwf_empty and grad_wavefields:
        slab = torch.zeros(
            (len(grad_wavefields), *size_with_batch), device=device, dtype=dtype
        )
        grad_wavefields = [slab[i] for i in range(len(grad_wavefields))]
    else:
        grad_wavefields = [
            create_or_pad(w, fd_pad_list, device, dtype, size_with_batch)
            for w in grad_wavefields
        ]
    aux_wavefields = (
        make_aux_wavefields(grad_wavefields, ndim)
        if make_aux_wavefields is not None
        else []
    )
    if not (all_gwf_empty and spec.name not in ("viscoacoustic", "viscoelastic")):
        zero_wavefields(grad_wavefields, ndim, fd_pad, fd_pad_list, pml_width)

    aux, stream = get_aux_and_stream(models[0], is_cuda)
    grad_models, grad_models_tmp = allocate_model_gradients(
        models,
        grad_model_batched(models, ndim),
        n_shots,
        is_cuda,
        storage_manager.storage_mode,
        device,
        dtype,
    )
    validate_compiled_target(spec, ndim, accuracy, dtype, device)

    state = BackendState(
        spec=spec,
        ndim=ndim,
        models=models,
        source_amplitudes=source_amplitudes,
        sources_i=sources_i,
        receivers_i=receivers_i,
        wavefields=grad_wavefields,
        receiver_amplitudes=[],
        storage_manager=storage_manager,
        pml_profiles=pml_profiles,
        grid_spacing=grid_spacing,
        dt=dt,
        nt=nt,
        step_ratio=step_ratio,
        pml_width=pml_width,
        n_shots=n_shots,
        model_shape=model_shape,
        fd_pad=fd_pad,
        fd_pad_list=fd_pad_list,
        bc=bc_begins_ends(boundary, ndim),
        n_sources_per_shot=n_src_per,
        n_receivers_per_shot=n_rec_per,
        aux=aux,
        stream=stream,
        grad_models=grad_models,
        grad_models_tmp=grad_models_tmp,
        grad_sources=grad_sources,
        grad_receivers=grad_receivers,
        aux_wavefields=aux_wavefields,
        pml_slab=pml_slab,
    )
    model_names = spec.model_names(ndim)
    model_dict = _build_model_dict(
        model_names, models, exclude=exclude_model_names, extra=extra_models
    )
    grad_model_dict = _build_model_dict(
        model_names,
        grad_models,
        exclude=exclude_grad_model_names,
        extra=extra_grad_models,
        nonempty_only=True,
    )

    def build_state(step: int) -> "CallbackState":
        user_ratio = getattr(callback_frequency, "user_step_ratio", step_ratio)
        return CallbackState(
            dt * user_ratio,
            step,
            dict(zip(names, grad_wavefields, strict=True)),
            model_dict,
            grad_model_dict,
            fd_pad_list,
            pml_width,
            forward_wavefields=(
                forward_wavefields(step) if forward_wavefields is not None else None
            ),
            direction="backward",
            n_steps=nt // user_ratio,
            internal_dt=dt,
        )

    with storage_manager.backward_lock:
        run_backend_loop(
            propagator=spec.name,
            direction="backward",
            active=grad_wavefields[0].numel() > 0 and nt > 0,
            n_outer=nt // step_ratio,
            step_ratio=step_ratio,
            callback=backward_callback,
            callback_frequency=callback_frequency,
            call=lambda step, step_nt: make_call(state, step, step_nt),
            swap=(lambda: swap(state)) if swap is not None else None,
            build_state=build_state,
            grad_scratch=[*grad_models_tmp, *(extra_grad_scratch or ())],
            storage_mode_str=storage_manager.storage_mode.name.lower(),
            storage_path=storage_manager.storage_path,
        )
    return state


# ---------------------------------------------------------------------------
# Compiled vmap flattening / unflattening helpers
# ---------------------------------------------------------------------------


def _model_batch_axis(
    spec_name: str, model_idx: int, model: torch.Tensor, ndim: int, n_mech: int
) -> int | None:
    del ndim
    if spec_name == "viscoacoustic" and n_mech > 1 and model_idx in (1, 2):
        return 1
    if spec_name == "viscoelastic" and n_mech > 1 and model.ndim == 1:
        return None
    return 0


def _is_viscoelastic_c2_slot(spec_name: str, model_idx: int, ndim: int) -> bool:
    if spec_name != "viscoelastic":
        return False
    return model_idx in ((1, 4, 7, 10, 13) if ndim == 3 else (1, 4, 7))


def vmap_flatten_model(
    model: torch.Tensor,
    in_dim: int | None,
    batch_size: int,
    n_shots: int,
    ndim: int,
    spec_name: str,
    model_idx: int,
    n_mech: int,
    *,
    force_per_shot: bool = False,
) -> tuple[torch.Tensor, bool, bool]:
    """Flatten one model tensor across ``(B, S) -> B * S``."""
    inner_ndim = model.ndim - (1 if in_dim is not None else 0)
    if spec_name == "viscoelastic" and n_mech > 1 and inner_ndim == 1:
        if in_dim is not None:
            raise DeepwaveNotImplementedError(
                "viscoelastic: vmap over multi-mechanism relaxation rates is "
                "not supported on the compiled backend."
            )
        return model, False, False

    if spec_name == "viscoacoustic" and n_mech > 1 and model_idx in (1, 2):
        if in_dim is None:
            s_in = model.shape[1]
            if s_in == 1 and not force_per_shot:
                return model.contiguous(), True, True
            flat = (
                model.unsqueeze(1)
                .expand(model.shape[0], batch_size, n_shots, *model.shape[2:])
                .reshape(model.shape[0], batch_size * n_shots, *model.shape[2:])
                .contiguous()
            )
            return flat, s_in == 1, True
        mb = model.movedim(in_dim, 0)
        s_in = mb.shape[2]
        if s_in == 1 and n_shots > 1:
            mb = mb.expand(batch_size, mb.shape[1], n_shots, *mb.shape[3:])
        flat = (
            mb.movedim(0, 1)
            .reshape(mb.shape[1], batch_size * n_shots, *mb.shape[3:])
            .contiguous()
        )
        return flat, s_in == 1, True

    expected_batched = ndim + (
        2 if _is_viscoelastic_c2_slot(spec_name, model_idx, ndim) else 1
    )
    if in_dim is None:
        has_bdim = model.ndim == expected_batched
        if not has_bdim:
            if not force_per_shot:
                return model.contiguous(), True, False
            return (
                model.unsqueeze(0)
                .expand(batch_size * n_shots, *model.shape)
                .contiguous(),
                True,
                False,
            )
        s_in = model.shape[0]
        if s_in == 1 and not force_per_shot:
            return model.contiguous(), True, True
        return (
            model.unsqueeze(0)
            .expand(batch_size, n_shots, *model.shape[1:])
            .reshape(batch_size * n_shots, *model.shape[1:])
            .contiguous(),
            s_in == 1,
            True,
        )

    mb = model.movedim(in_dim, 0)
    inner_shape = mb.shape[1:]
    if len(inner_shape) != expected_batched:
        flat = (
            mb.contiguous()
            if n_shots == 1
            else mb.unsqueeze(1)
            .expand(batch_size, n_shots, *inner_shape)
            .reshape(batch_size * n_shots, *inner_shape)
            .contiguous()
        )
        return flat, True, False
    s_in, rest = inner_shape[0], inner_shape[1:]
    if s_in == 1 and n_shots > 1:
        mb = mb.expand(batch_size, n_shots, *rest)
    return mb.reshape(batch_size * n_shots, *rest).contiguous(), s_in == 1, True


def vmap_unflatten_grad_model(
    grad_flat: torch.Tensor,
    batch_size: int,
    n_shots: int,
    ndim: int,
    spec_name: str,
    model_idx: int,
    n_mech: int,
    was_shot_broadcast: bool,
    had_batch_dim: bool,
) -> tuple[torch.Tensor, int | None]:
    if grad_flat.numel() == 0:
        return grad_flat, None
    b_ax = _model_batch_axis(spec_name, model_idx, grad_flat, ndim, n_mech)
    if b_ax is None:
        return grad_flat, None
    if b_ax == 1:
        g = grad_flat.reshape(
            grad_flat.shape[0], batch_size, n_shots, *grad_flat.shape[2:]
        )
        return (g.sum(dim=2, keepdim=True) if was_shot_broadcast else g), 1
    g = grad_flat.reshape(batch_size, n_shots, *grad_flat.shape[1:])
    return (g.sum(dim=1, keepdim=had_batch_dim) if was_shot_broadcast else g), 0


def vmap_flatten_time_channel(
    tensor: torch.Tensor, in_dim: int | None, batch_size: int, n_shots: int
) -> torch.Tensor:
    if tensor.ndim < 3:
        if tensor.numel() == 0:
            return tensor
        raise DeepwaveRuntimeError(
            f"Unexpected source/receiver tensor shape under vmap: {tuple(tensor.shape)}"
        )
    if in_dim is None:
        nt, _, n_per = tensor.shape
        return (
            tensor.unsqueeze(1)
            .expand(nt, batch_size, n_shots, n_per)
            .reshape(nt, batch_size * n_shots, n_per)
        )
    tb = tensor.movedim(in_dim, 0)
    return tb.movedim(0, 1).reshape(tb.shape[1], batch_size * n_shots, tb.shape[3])


def vmap_flatten_shot_tensor(
    tensor: torch.Tensor, in_dim: int | None, batch_size: int, n_shots: int
) -> torch.Tensor:
    if tensor.ndim <= 1 and tensor.numel() == 0:
        return tensor
    if in_dim is None:
        return (
            tensor.unsqueeze(0)
            .expand(batch_size, n_shots, *tensor.shape[1:])
            .reshape(batch_size * n_shots, *tensor.shape[1:])
        )
    tb = tensor.movedim(in_dim, 0)
    return tb.reshape(batch_size * n_shots, *tb.shape[2:])


def vmap_unflatten_time_channel(
    tensor: torch.Tensor, batch_size: int, n_shots: int
) -> tuple[torch.Tensor, int | None]:
    if tensor.ndim < 3:
        return tensor, None
    return tensor.reshape(tensor.shape[0], batch_size, n_shots, tensor.shape[2]), 1


def vmap_unflatten_shot_tensor(
    tensor: torch.Tensor, batch_size: int, n_shots: int
) -> tuple[torch.Tensor, int | None]:
    if tensor.ndim <= 1 and tensor.numel() == 0:
        return tensor, None
    return tensor.reshape(batch_size, n_shots, *tensor.shape[1:]), 0


def vmap_unflatten_backward_outputs(
    flat_out: abc.Sequence[torch.Tensor],
    model_meta: abc.Sequence[tuple[bool, bool]],
    *,
    batch_size: int,
    n_shots: int,
    ndim: int,
    spec_name: str,
    n_models: int,
    n_sources: int,
    n_wavefields: int,
    n_mech: int,
) -> tuple[tuple[torch.Tensor, ...], tuple[int | None, ...]]:
    """Unflatten ``(grad_models, grad_sources, grad_wavefields)`` after vmap bwd."""
    out_t: list[torch.Tensor] = []
    out_d: list[int | None] = []
    for i, gm in enumerate(flat_out[:n_models]):
        ug, od = vmap_unflatten_grad_model(
            gm, batch_size, n_shots, ndim, spec_name, i, n_mech, *model_meta[i]
        )
        out_t.append(ug)
        out_d.append(od)
    for gs in flat_out[n_models : n_models + n_sources]:
        ug, od = vmap_unflatten_time_channel(gs, batch_size, n_shots)
        out_t.append(ug)
        out_d.append(od)
    for gw in flat_out[n_models + n_sources : n_models + n_sources + n_wavefields]:
        ug, od = vmap_unflatten_shot_tensor(gw, batch_size, n_shots)
        out_t.append(ug)
        out_d.append(od)
    return tuple(out_t), tuple(out_d)


def vmap_backward_empty_outputs(
    models: abc.Sequence[torch.Tensor],
    m_dims: abc.Sequence[int | None],
    src_amps: abc.Sequence[torch.Tensor],
    sa_dims: abc.Sequence[int | None],
    grad_wfs: abc.Sequence[torch.Tensor],
    gwf_dims: abc.Sequence[int | None],
) -> tuple[tuple[torch.Tensor, ...], tuple[int | None, ...]]:
    """Build correctly shaped ``batch_size == 0`` outputs for backward vmap."""
    out_t: list[torch.Tensor] = []
    out_d: list[int | None] = []
    for t, d in (
        *zip(models, m_dims, strict=True),
        *zip(src_amps, sa_dims, strict=True),
        *zip(grad_wfs, gwf_dims, strict=True),
    ):
        if d is not None:
            out_t.append(torch.empty(t.shape, dtype=t.dtype, device=t.device))
            out_d.append(d)
        elif t.numel() == 0:
            out_t.append(torch.empty(0, dtype=t.dtype, device=t.device))
            out_d.append(None)
        else:
            out_t.append(torch.empty((0, *t.shape), dtype=t.dtype, device=t.device))
            out_d.append(0)
    return tuple(out_t), tuple(out_d)


def vmap_backward_cotangent_loop(
    apply_fn: Callable[..., tuple[torch.Tensor, ...]],
    fixed_args: tuple[Any, ...],
    tensors: abc.Sequence[torch.Tensor],
    t_dims: abc.Sequence[int | None],
    batch_size: int,
) -> tuple[tuple[torch.Tensor, ...], tuple[int | None, ...]]:
    """Evaluate a cotangent-only backward ``vmap`` without inflating ``n_shots``."""
    per_b = [
        apply_fn(
            *fixed_args,
            *(
                t if d is None else torch.select(t, d, b)
                for t, d in zip(tensors, t_dims, strict=True)
            ),
        )
        for b in range(batch_size)
    ]
    out_t: list[torch.Tensor] = []
    out_d: list[int | None] = []
    for k in range(len(per_b[0])):
        first = per_b[0][k]
        if first.numel() == 0:
            out_t.append(first)
            out_d.append(None)
        else:
            out_t.append(torch.stack([o[k] for o in per_b], dim=0))
            out_d.append(0)
    return tuple(out_t), tuple(out_d)


def vmap_flatten_models_for_backward(
    models: abc.Sequence[torch.Tensor],
    m_dims: abc.Sequence[int | None],
    models_requires_grad: abc.Sequence[bool] | None,
    batch_size: int,
    n_shots: int,
    ndim: int,
    spec_name: str,
    n_mech: int,
) -> tuple[list[torch.Tensor], list[tuple[bool, bool]]]:
    """Flatten vmapped models for compiled backward, recording unflatten metadata."""
    flat_models: list[torch.Tensor] = []
    model_meta: list[tuple[bool, bool]] = []
    for i, (m, d) in enumerate(zip(models, m_dims, strict=True)):
        req = (
            bool(models_requires_grad[i])
            if models_requires_grad and i < len(models_requires_grad)
            else True
        )
        fm, wb, hb = vmap_flatten_model(
            m, d, batch_size, n_shots, ndim, spec_name, i, n_mech, force_per_shot=req
        )
        flat_models.append(fm)
        model_meta.append((wb, hb))
    return flat_models, model_meta


class _CompiledBackwardVmapFunc(torch.autograd.Function):
    """Vmap-composable wrapper around a first-order compiled backward pass."""

    @staticmethod
    def forward(
        runner: Callable[..., tuple[torch.Tensor, ...]],
        spec_name: str,
        ndim: int,
        n_shots: int,
        n_models: int,
        n_sources: int,
        n_receivers: int,
        n_wavefields: int,
        n_mech: int,
        models_requires_grad: tuple[bool, ...],
        has_backward_callback: bool,
        input_wf_shapes: tuple[tuple[int, ...], ...],
        vmap_carrier: torch.Tensor,
        *tensors: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        del spec_name, ndim, n_models, n_sources, n_receivers, n_wavefields
        del n_mech, models_requires_grad, has_backward_callback
        del input_wf_shapes, vmap_carrier
        return runner(n_shots, tensors)

    @staticmethod
    def setup_context(
        ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]
    ) -> None:
        del ctx, inputs, output

    @staticmethod
    def backward(ctx: Any, *grad_outputs: torch.Tensor) -> tuple[Any, ...]:
        del ctx, grad_outputs
        raise DeepwaveRuntimeError(
            "Second-order differentiation inside torch.func.vmap is not "
            'supported on the compiled backend; use backend="eager".'
        )

    @staticmethod
    def vmap(  # pyright: ignore[reportIncompatibleMethodOverride]
        info: Any,
        in_dims: Any,
        runner: Callable[..., tuple[torch.Tensor, ...]],
        spec_name: str,
        ndim: int,
        n_shots: int,
        n_models: int,
        n_sources: int,
        n_receivers: int,
        n_wavefields: int,
        n_mech: int,
        models_requires_grad: tuple[bool, ...],
        has_backward_callback: bool,
        input_wf_shapes: tuple[tuple[int, ...], ...],
        vmap_carrier: torch.Tensor,
        *tensors: torch.Tensor,
    ) -> tuple[tuple[torch.Tensor, ...], tuple[int | None, ...]]:
        if has_backward_callback:
            raise DeepwaveNotImplementedError(
                f"{spec_name}: backward_callback is not supported inside "
                'torch.func.vmap on the compiled backend; use backend="eager".'
            )
        batch_size = int(info.batch_size)
        carrier_dim, t_dims = in_dims[12], in_dims[13:]
        counts = (
            n_wavefields,
            n_receivers,
            n_models,
            n_sources,
            n_receivers,
            n_sources,
        )
        grad_wfs, grad_recs, models, sources_i, receivers_i, source_amps = (
            unpack_blocks(tensors, *counts)
        )
        gwf_dims, grec_dims, m_dims, si_dims, ri_dims, sa_dims = unpack_blocks(
            t_dims, *counts
        )
        if batch_size == 0:
            if input_wf_shapes:
                ref = models[0]
                wf_templates = [
                    torch.empty(shp, dtype=ref.dtype, device=ref.device)
                    if len(shp) > 1 or (len(shp) == 1 and shp[0] > 0)
                    else torch.empty(0, dtype=ref.dtype, device=ref.device)
                    for shp in input_wf_shapes
                ]
                wf_t_dims: list[int | None] = [None] * len(wf_templates)
                return vmap_backward_empty_outputs(
                    models, m_dims, source_amps, sa_dims, wf_templates, wf_t_dims
                )
            return vmap_backward_empty_outputs(
                models, m_dims, source_amps, sa_dims, grad_wfs, gwf_dims
            )
        if carrier_dim is None:
            return vmap_backward_cotangent_loop(
                cast(
                    "Callable[..., tuple[torch.Tensor, ...]]",
                    _CompiledBackwardVmapFunc.apply,
                ),
                (
                    runner,
                    spec_name,
                    ndim,
                    n_shots,
                    n_models,
                    n_sources,
                    n_receivers,
                    n_wavefields,
                    n_mech,
                    models_requires_grad,
                    has_backward_callback,
                    input_wf_shapes,
                    vmap_carrier,
                ),
                tensors,
                t_dims,
                batch_size,
            )

        flat_models, model_meta = vmap_flatten_models_for_backward(
            models,
            m_dims,
            models_requires_grad,
            batch_size,
            n_shots,
            ndim,
            spec_name,
            n_mech,
        )
        flat_out = cast(
            "tuple[torch.Tensor, ...]",
            apply_autograd(
                _CompiledBackwardVmapFunc,
                runner,
                spec_name,
                ndim,
                batch_size * n_shots,
                n_models,
                n_sources,
                n_receivers,
                n_wavefields,
                n_mech,
                models_requires_grad,
                has_backward_callback,
                input_wf_shapes,
                vmap_carrier.reshape(0),
                *(
                    vmap_flatten_shot_tensor(w, d, batch_size, n_shots)
                    for w, d in zip(grad_wfs, gwf_dims, strict=True)
                ),
                *(
                    vmap_flatten_time_channel(r, d, batch_size, n_shots)
                    for r, d in zip(grad_recs, grec_dims, strict=True)
                ),
                *flat_models,
                *(
                    vmap_flatten_shot_tensor(s, d, batch_size, n_shots)
                    for s, d in zip(sources_i, si_dims, strict=True)
                ),
                *(
                    vmap_flatten_shot_tensor(r, d, batch_size, n_shots)
                    for r, d in zip(receivers_i, ri_dims, strict=True)
                ),
                *(
                    vmap_flatten_time_channel(a, d, batch_size, n_shots)
                    for a, d in zip(source_amps, sa_dims, strict=True)
                ),
            ),
        )
        return vmap_unflatten_backward_outputs(
            flat_out,
            model_meta,
            batch_size=batch_size,
            n_shots=n_shots,
            ndim=ndim,
            spec_name=spec_name,
            n_models=n_models,
            n_sources=n_sources,
            n_wavefields=n_wavefields,
            n_mech=n_mech,
        )


def run_backward_vmap_aware(
    *,
    runner: Callable[..., tuple[torch.Tensor, ...]],
    spec_name: str,
    ndim: int,
    n_shots: int,
    n_mech: int,
    models_requires_grad: abc.Sequence[bool],
    grad_wavefields: abc.Sequence[torch.Tensor],
    grad_receivers: abc.Sequence[torch.Tensor],
    models: abc.Sequence[torch.Tensor],
    sources_i: abc.Sequence[torch.Tensor],
    receivers_i: abc.Sequence[torch.Tensor],
    source_amplitudes: abc.Sequence[torch.Tensor],
    has_backward_callback: bool = False,
    vmap_carrier: torch.Tensor | None = None,
    input_wf_shapes: tuple[tuple[int, ...], ...] = (),
) -> tuple[torch.Tensor, ...]:
    """Run compiled backward ``runner``, lowering via vmap when batched."""
    all_tensors = (
        *grad_wavefields,
        *grad_receivers,
        *models,
        *sources_i,
        *receivers_i,
        *source_amplitudes,
    )
    carrier = (
        vmap_carrier
        if vmap_carrier is not None
        else torch.zeros(0, dtype=torch.int8, device=models[0].device)
    )
    if not _torch_is_compiling() and (
        _functorch.is_functorch_wrapped_tensor(carrier)
        or any(_functorch.is_functorch_wrapped_tensor(t) for t in all_tensors)
    ):
        return cast(
            "tuple[torch.Tensor, ...]",
            apply_autograd(
                _CompiledBackwardVmapFunc,
                runner,
                spec_name,
                ndim,
                n_shots,
                len(models),
                len(sources_i),
                len(receivers_i),
                len(grad_wavefields),
                n_mech,
                tuple(models_requires_grad),
                has_backward_callback,
                input_wf_shapes,
                carrier,
                *all_tensors,
            ),
        )
    return runner(n_shots, all_tensors)
