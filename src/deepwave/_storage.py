"""Wavefield storage abstraction for Deepwave propagators.

This module holds the storage-mode enum, the public :class:`Storage` policy
object, the single funnel that resolves the several spellings of the storage
arguments into one answer, and the classes that manage intermediate wavefield
storage (device, CPU, or disk) used by the backward pass of every propagator.

It is deliberately a leaf: it imports nothing from Deepwave except
``_exceptions`` (which itself imports nothing), so that every other module is
free to import it. The two places that need Deepwave's warn-once registry
import it inside the function body for the same reason.
"""

import contextlib
import ctypes
import dataclasses
import math
import os
import shutil
import tempfile
import threading
from collections.abc import Sequence
from enum import IntEnum
from pathlib import Path
from typing import Literal, Optional, cast
from uuid import uuid4

import torch

from deepwave._exceptions import (
    DeepwaveOSError,
    DeepwaveTypeError,
    DeepwaveValueError,
)

_StorageModeStr = Literal["device", "cpu", "disk", "none"]
StoragePath = str | os.PathLike[str]

STORAGE_MODES: tuple[str, ...] = ("device", "cpu", "disk", "none")
STORAGE_DEFAULT = None
_EMPTY_STORAGE_TENSOR: torch.Tensor = torch.empty(0)


def storage_mode_error_message(value: object) -> str:
    """The one wording for an unrecognised ``storage_mode``/``mode``.

    The text is the one the engine has always used, character for character,
    because it is the wording users have seen and tests pin. The duplicate
    that had grown up alongside it interpolated ``repr(value)`` and ended in a
    full stop; that copy is gone and this is now the only source.

    Args:
        value: The rejected value, interpolated into the message.

    Returns:
        The message text, identical whichever of the three call paths
        (propagator, :class:`Storage`, :func:`deepwave.estimate_memory`)
        rejected the value.

    """
    return f"storage_mode must be 'device', 'cpu', 'disk', or 'none', but got {value}"


class StorageMode(IntEnum):
    """Storage modes for intermediate wavefields."""

    DEVICE = 0
    CPU = 1
    DISK = 2
    NONE = 3


_MODE_MAP: dict[str, StorageMode] = {
    "device": StorageMode.DEVICE,
    "cpu": StorageMode.CPU,
    "disk": StorageMode.DISK,
    "none": StorageMode.NONE,
}


def storage_mode_enum(value: object) -> StorageMode:
    """Maps a ``storage_mode`` string to the backend's internal enum.

    The one place the mapping and its rejection message live. Three copies of
    both had grown up (the engine's ``resolve_storage_mode``, the engine's
    python-backend option check, and ``estimate_memory``) and two of them had
    already drifted apart in user-visible text.

    Args:
        value: The ``storage_mode`` string to map.

    Returns:
        The corresponding :class:`StorageMode`.

    Raises:
        DeepwaveValueError: If ``value`` is not one of the four modes.

    """
    if not isinstance(value, str) or value not in _MODE_MAP:
        raise DeepwaveValueError(storage_mode_error_message(value))
    return _MODE_MAP[value]


def format_bytes(n: int | float) -> str:
    """Renders a byte count in the largest unit that keeps it readable.

    Args:
        n: A number of bytes.

    Returns:
        A short string such as ``"8.0 GB"`` or ``"512.0 MB"``. Powers of 1000
        (not 1024), matching how disks and ``shutil.disk_usage`` are labelled.

    """
    size = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(size) < 1000.0 or unit == "TB":
            return f"{int(size)} B" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1000.0
    raise AssertionError


@dataclasses.dataclass(frozen=True)
class Storage:
    """Where and how the wavefield history for the model gradient is kept.

    One object carrying the whole storage policy, accepted as ``storage=`` by
    every propagator (functional and :class:`~torch.nn.Module`, on both the
    constructor and ``forward``), by
    :func:`deepwave.checkpointing.run_segments`, by
    :func:`deepwave.estimate_memory`. It is an
    alternative spelling, never a requirement: the individual
    ``storage_mode``/``storage_path``/``storage_compression`` arguments are
    permanent and are not deprecated. Passing both spellings in one call
    raises, because there would be no honest way to merge them.

    It is plain data -- it carries no device, no time-step count and no
    shapes, so one object can be reused across a sweep. Derive a variant with
    ``dataclasses.replace(storage, mode="disk")``.

    Stability: provisional (see :doc:`/stability`) -- fields may be added as
    more of a storage policy becomes worth recording. The fields it has are
    not renamed or withdrawn without a release's notice under
    :class:`deepwave.DeepwaveFutureWarning`, and the individual
    ``storage_mode`` / ``storage_path`` /
    ``storage_compression`` arguments it is an alternative spelling for
    are stable, as is passing a plain mode string to ``storage=``.

    Args:
        mode: One of ``"device"`` (keep the history on the compute device,
            the default and the fastest), ``"cpu"`` (offload it to host
            memory), ``"disk"`` (write it to files under ``path``), or
            ``"none"`` (keep nothing, which makes the call forward-only with
            respect to the model gradient). On a CPU device ``"cpu"`` and
            ``"device"`` are the same thing and the engine resolves the former
            to the latter; :attr:`deepwave.RunInfo.storage` records which
            was used.
        path: The directory ``mode="disk"`` writes into. ``None`` (the
            default) means the system temporary directory, resolved **when you
            call**, so ``TMPDIR`` set after ``import deepwave`` is honoured.
            Accepts ``str`` or any ``os.PathLike`` (a ``pathlib.Path``).
            Ignored, with a warning, by every other mode. Each run makes its
            own ``deepwave_tmp_<pid>_<random hex>`` subdirectory here when it
            allocates its wavefield history, and removes the whole
            subdirectory once nothing refers to that history any more (after
            ``backward()``, or when the output and its graph go out of
            scope). Only a process killed outright leaves one behind, since
            no destructor runs then.
        lossy_compression: If True, store the history as 8-bit block max-abs
            quantisation. **This is lossy and it changes the model gradient**
            -- see :func:`deepwave.scalar`'s ``storage_compression``
            entry for the measured error and what is unaffected. Mutually
            exclusive with ``dtype=torch.bfloat16``. Defaults to False.
        dtype: Optional reduced-precision storage dtype for the forward
            wavefield history: ``None`` (default, store in the simulation's
            native ``float32``/``float64`` dtype) or ``torch.bfloat16``
            (half-precision bfloat16 snapshots, halving storage footprint in
            ``float32`` and quartering it in ``float64`` with ~0.1--0.4%
            typical model-gradient change). Mutually exclusive with
            ``lossy_compression=True``. Ignored with a warning when
            ``mode="none"``.

    """

    mode: _StorageModeStr = "device"
    path: StoragePath | None = None
    lossy_compression: bool = False
    dtype: torch.dtype | None = None

    def __post_init__(self) -> None:
        """Validates the policy fields, raising or warning as each deserves."""
        if self.mode not in STORAGE_MODES:
            raise DeepwaveValueError(storage_mode_error_message(self.mode))
        if not isinstance(self.lossy_compression, bool):
            raise DeepwaveTypeError(
                "Storage.lossy_compression must be a bool, "
                f"got {type(self.lossy_compression).__name__}."
            )
        if self.path is not None:
            if not isinstance(self.path, (str, os.PathLike)):
                raise DeepwaveTypeError(
                    "Storage.path must be a str, os.PathLike, or None, "
                    f"got {type(self.path).__name__}."
                )
            path_str = os.fspath(self.path)
            if not isinstance(path_str, str):
                raise DeepwaveTypeError(
                    "Storage.path must resolve to a str path, "
                    f"got {type(path_str).__name__}."
                )
            if self.mode == "disk" and path_str == "":
                raise DeepwaveValueError(
                    "Storage.path must not be empty when mode='disk'; "
                    "pass None to use the system temporary directory."
                )
        if self.dtype is not None and self.dtype != torch.bfloat16:
            raise DeepwaveValueError(
                f"Storage.dtype must be None or torch.bfloat16, but got {self.dtype!r}."
            )
        if self.lossy_compression and self.dtype is not None:
            raise DeepwaveValueError(
                "Pass either lossy_compression=True (8-bit block quantisation) "
                "or dtype=torch.bfloat16, not both."
            )
        from deepwave._engine.validation import _warn_once_per_cause

        if self.path is not None and self.mode != "disk":
            _warn_once_per_cause(
                "storage_path_ignored",
                f"storage path {os.fspath(self.path)!r} is ignored when "
                f"mode={self.mode!r}; it is used only by mode='disk'.",
                UserWarning,
                stacklevel=4,
            )
        if self.lossy_compression and self.mode == "none":
            _warn_once_per_cause(
                "storage_compression_ignored",
                "lossy_compression=True is ignored when mode='none', which "
                "stores no wavefield history to compress.",
                UserWarning,
                stacklevel=4,
            )
        if self.dtype is not None and self.mode == "none":
            _warn_once_per_cause(
                "storage_dtype_ignored",
                f"dtype={self.dtype} is ignored when mode='none', which "
                "stores no wavefield history.",
                UserWarning,
                stacklevel=4,
            )

    def __repr__(self) -> str:
        """Short summary showing unresolved default path honestly."""
        path = (
            "None (resolved at call time)"
            if self.path is None
            else repr(os.fspath(self.path))
        )
        dtype_part = "" if self.dtype is None else f", dtype={self.dtype}"
        return (
            f"Storage(mode={self.mode!r}, path={path}, "
            f"lossy_compression={self.lossy_compression}{dtype_part})"
        )

    __str__ = __repr__


Storage.__module__ = "deepwave"


def _describe(name: str, value: object) -> str:
    if isinstance(value, os.PathLike):
        value = os.fspath(value)
    return f"{name}={value!r}"


def resolve_storage(
    storage: str | Storage | None = STORAGE_DEFAULT,
    storage_mode: Optional["_StorageModeStr"] = None,
    storage_path: Optional["StoragePath"] = None,
    storage_compression: bool | None = None,
) -> Storage | None:
    """Collapses the four spellings of the storage policy into one answer.

    This is the single funnel. Every entry point that accepts storage
    arguments -- the ten functionals, the ten Modules' ``__init__`` and
    ``forward``, :func:`deepwave.checkpointing.run_segments`,
    :func:`deepwave.estimate_memory` and :func:`deepwave.plan` -- calls it, so
    the conflict rules and the alias mapping cannot differ between them.

    Args:
        storage: The combined spelling: a mode string or a :class:`Storage`.
            ``None`` means the caller did not provide a policy.
        storage_mode: The individual mode, or None if not passed.
        storage_path: The individual path, or None if not passed.
        storage_compression: The individual compression flag, or None if
            not passed.

    Returns:
        A :class:`Storage` carrying the resolved policy, or ``None`` when the
        caller passed none of the four -- which lets a ``Module.forward`` tell
        "no override" from "override with the defaults" and fall back to the
        value its constructor was given.

    Raises:
        DeepwaveValueError: If ``storage=`` is combined with any individual
            argument.

    """
    given = [
        (name, value)
        for name, value in (
            ("storage_mode", storage_mode),
            ("storage_path", storage_path),
            ("storage_compression", storage_compression),
        )
        if value is not None
    ]
    if storage is not None and given:
        combined = ", ".join(_describe(name, value) for name, value in given)
        raise DeepwaveValueError(
            "Pass either storage= or the individual storage_mode/"
            "storage_path/storage_compression arguments, not both (got "
            f"{_describe('storage', storage)} and {combined}). The individual "
            "arguments are permanent aliases for the fields of Storage: "
            "storage=deepwave.Storage(mode='disk', path='/scratch') is the "
            "combined form."
        )
    if storage is not None:
        if isinstance(storage, Storage):
            return storage
        if isinstance(storage, str):
            return Storage(mode=cast("_StorageModeStr", storage))
        raise DeepwaveValueError(
            "storage must be a mode string ('device', 'cpu', 'disk' or "
            f"'none') or a deepwave.Storage, but got {storage!r} of type "
            f"{type(storage).__name__}."
        )
    if not given:
        return None
    if storage_compression is not None and not isinstance(storage_compression, bool):
        raise DeepwaveTypeError(
            "storage_compression must be a bool, "
            f"got {type(storage_compression).__name__}."
        )
    return Storage(
        mode="device" if storage_mode is None else storage_mode,
        path=storage_path,
        lossy_compression=False if storage_compression is None else storage_compression,
    )


@dataclasses.dataclass(frozen=True)
class ResolvedStorage:
    """A :class:`Storage` with everything a run needs actually filled in.

    The difference from :class:`Storage` is that ``path`` is a real directory
    string rather than ``None``, and ``used_default_path`` records whether the
    user chose it -- which is what the tmpfs warning keys on.
    """

    mode: "_StorageModeStr"
    path: str
    lossy_compression: bool
    used_default_path: bool
    dtype: torch.dtype | None = None

    def as_storage(self) -> Storage:
        """The public view recorded in :attr:`deepwave.RunInfo.storage`.

        ``path`` is reported only for ``mode="disk"``, the one mode that reads
        it; for the others it stays ``None`` rather than advertising a
        temporary directory the run never touched.
        """
        return Storage(
            mode=self.mode,
            path=self.path if self.mode == "disk" else None,
            lossy_compression=self.lossy_compression,
            dtype=self.dtype if self.mode != "none" else None,
        )


def downgraded_storage_mode(
    mode: "_StorageModeStr", device: object
) -> "_StorageModeStr":
    """Applies the one device-dependent adjustment to a storage mode.

    On a CPU device ``"cpu"`` and ``"device"`` name the same memory, so the
    former is transparently downgraded to the latter. Single-sourced here
    because two places need the answer and they must not disagree: the engine,
    which acts on it, and :attr:`deepwave.RunInfo.storage`, which reports it.

    Args:
        mode: The requested mode.
        device: The device the propagation will run on.

    Returns:
        The mode that will actually be used.

    """
    try:
        is_cpu = (
            isinstance(device, (str, torch.device))
            and torch.device(device).type == "cpu"
        )
    except (TypeError, RuntimeError):
        is_cpu = str(device) == "cpu"
    return "device" if is_cpu and mode == "cpu" else mode


def resolved_storage_for_device(storage: ResolvedStorage, device: object) -> Storage:
    """The public view of a resolved policy, as the run will really use it.

    Args:
        storage: The resolved policy.
        device: The device the propagation will run on.

    Returns:
        The :class:`Storage` recorded in :attr:`deepwave.RunInfo.storage`.

    """
    mode = downgraded_storage_mode(storage.mode, device)
    return Storage(
        mode=mode,
        path=storage.path if mode == "disk" else None,
        lossy_compression=storage.lossy_compression,
        dtype=storage.dtype if mode != "none" else None,
    )


def default_storage_directory() -> str:
    """The directory ``storage_path=None`` means, resolved now.

    Not simply ``tempfile.gettempdir()``: that function computes its answer
    once and **caches it** in the module-global ``tempfile.tempdir``, so the
    first call anywhere in the process -- very often made by an unrelated
    library long before Deepwave is asked to store anything -- freezes the
    value. ``TMPDIR`` set after that point would be silently ignored, which
    is precisely the defect that moving this resolution out of the
    default-argument expressions was meant to fix. Consulting the environment
    first, in the same order ``tempfile`` itself does, makes the answer
    genuinely current, and ``gettempdir`` remains the fallback so that the
    platform-specific search (and its writability check) still applies when
    no variable is set.

    Returns:
        The directory, as a string.

    """
    for variable in ("TMPDIR", "TEMP", "TMP"):
        value = os.environ.get(variable)
        if value:
            return value
    return tempfile.gettempdir()


def materialise_storage(policy: Storage | None) -> ResolvedStorage:
    """Fills in the parts of a storage policy that depend on the call.

    Resolving the path here, rather than in a default-argument expression, is
    the whole point of resolving it at call time: ``tempfile.gettempdir()`` is read
    rather than when Deepwave was imported, so ``TMPDIR`` set at any point
    before the call is honoured, the rendered signature does not hard-code one
    machine's temporary directory, and ``pathlib.Path`` is accepted.

    Args:
        policy: The resolved policy, or ``None`` for "nothing was passed",
            which means the defaults.

    Returns:
        The policy with ``path`` materialised.

    """
    if policy is None:
        policy = Storage()
    used_default_path = policy.path is None
    if policy.path is None:
        path = (
            ""
            if policy.mode != "disk" and torch.compiler.is_compiling()
            else default_storage_directory()
        )
    else:
        path = os.fspath(policy.path)
    return ResolvedStorage(
        mode=policy.mode,
        path=path,
        lossy_compression=policy.lossy_compression,
        used_default_path=used_default_path,
        dtype=policy.dtype if policy.mode != "none" else None,
    )


def _free_bytes(path: str) -> int | None:
    try:
        return int(shutil.disk_usage(path).free)
    except OSError:
        return None


def warn_if_storage_path_too_small(
    path: str, history_bytes: int | None, stacklevel: int = 3
) -> None:
    """Warns when the chosen disk-storage directory looks too small.

    A warning rather than an error on purpose: ``history_bytes`` is a
    documented lower bound and free space can change between this check and
    the writes, so refusing here would sometimes refuse a run that would have
    succeeded.

    Args:
        path: The directory that will be written to.
        history_bytes: The estimated bytes to be written, or None to skip.
        stacklevel: Passed through so the warning points at the user's call.

    """
    if history_bytes is None:
        return
    free = _free_bytes(path)
    if free is None or free >= history_bytes:
        return
    from deepwave._engine.validation import _warn_once_per_cause

    _warn_once_per_cause(
        "storage_path_too_small",
        f"storage_path={path!r} has {format_bytes(free)} free but this run's "
        f"wavefield history is about {format_bytes(history_bytes)}. The run "
        "will probably fail partway through with a disk write error. Pass "
        "storage_path= a larger filesystem, or use storage_mode='cpu'.",
        UserWarning,
        stacklevel=stacklevel,
    )


def warn_if_default_disk_path(
    storage: ResolvedStorage, history_bytes: int | None, stacklevel: int
) -> None:
    """Warns that ``mode="disk"`` fell back to the system temporary directory.

    On many systems that directory is a RAM-backed ``tmpfs`` far smaller than
    the disk, so the mode chosen to *avoid* exhausting memory can exhaust it
    instead. Emitted once per process, and only when the user did not choose
    the directory themselves.

    Args:
        storage: The resolved storage policy.
        history_bytes: The estimated size of the wavefield history, or None if
            it could not be computed (the clause is then omitted).
        stacklevel: Passed through so the warning points at the user's call.

    """
    if storage.mode != "disk" or not storage.used_default_path:
        return
    from deepwave._engine.validation import _warn_once_per_cause

    size_clause = (
        ""
        if history_bytes is None
        else f" This run's wavefield history is about {format_bytes(history_bytes)}."
    )
    free = _free_bytes(storage.path)
    free_clause = "" if free is None else f" (this one has {format_bytes(free)} free)"
    _warn_once_per_cause(
        "storage_default_disk_path",
        f'storage_mode="disk" is writing to the default directory '
        f"{storage.path}, which is where tempfile.gettempdir() points on "
        f"this machine.{size_clause} On many systems that directory is a "
        f"RAM-backed tmpfs{free_clause}, so a large run can exhaust memory "
        'rather than disk. Pass storage_path="/path/on/a/real/disk" (or '
        'storage=deepwave.Storage(mode="disk", path=...)) to choose the '
        "directory, or set TMPDIR before the call.",
        UserWarning,
        stacklevel=stacklevel,
    )


class TemporaryStorage:
    """Manages temporary files for disk storage.

    Creates a unique subdirectory for each instantiation to prevent collisions.
    """

    def __init__(
        self,
        base_path: str,
        num_files: int,
        history_bytes: int | None = None,
    ) -> None:
        """Initialise the temporary storage.

        Args:
            base_path: The base path for the temporary directory.
            num_files: The number of files to create.
            history_bytes: An estimate of the bytes this run will write here,
                used only to make the failure messages concrete. ``None``
                omits the size clauses.
        """
        self.base_dir = Path(base_path) / f"deepwave_tmp_{os.getpid()}_{uuid4().hex}"
        try:
            self.base_dir.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            needs = (
                ""
                if history_bytes is None
                else f" This run needs about {format_bytes(history_bytes)} there."
            )
            raise DeepwaveOSError(
                f"Could not create the disk-storage directory under "
                f"storage_path={base_path!r} (mode='disk'): {e.strerror or e}."
                f"{needs} Pass storage_path= (or "
                'storage=deepwave.Storage(mode="disk", path=...)) to a '
                "writable directory with enough free space, or use "
                'storage_mode="cpu" to keep the history in host memory '
                "instead."
            ) from e
        warn_if_storage_path_too_small(str(self.base_dir), history_bytes)
        self.filenames = [
            str(self.base_dir / f"shot_{i}.bin").encode("utf-8")
            for i in range(num_files)
        ]
        self.filenames_ptr = (ctypes.c_char_p * len(self.filenames))(*self.filenames)

    def get_filenames_ptr(self) -> ctypes.Array[ctypes.c_char_p]:
        """Return a ctypes pointer array of UTF-8 encoded filenames."""
        return self.filenames_ptr

    def close(self) -> None:
        """Remove the temporary directory if it still exists."""
        if self.base_dir.exists():
            with contextlib.suppress(OSError):
                shutil.rmtree(self.base_dir)

    def __del__(self) -> None:
        """Clean up temporary files on garbage collection."""
        self.close()


class IntermediateStorage:
    """Holds staging/storage tensors and optional disk handle for one slot."""

    def __init__(
        self,
        store_1a: torch.Tensor,
        store_2: torch.Tensor,
        store_3: torch.Tensor,
        temporary_storage: TemporaryStorage | None,
        *,
        slot_shape: tuple[int, ...] | None = None,
        shot_bytes_uncomp: int = 0,
        shot_bytes_comp: int = 0,
    ) -> None:
        """Record storage buffers and per-shot byte counts."""
        self.store_1a = store_1a
        self.store_2 = store_2
        self.store_3 = store_3
        self.temporary_storage = temporary_storage
        self.slot_shape = slot_shape
        self.shot_bytes_uncomp = shot_bytes_uncomp
        self.shot_bytes_comp = shot_bytes_comp


def quantised_shot_bytes(
    shape: Sequence[int], dtype_size: int, *, numel: int | None = None
) -> int:
    """Return aligned byte size for one block-INT8 compressed shot snapshot."""
    n_elems = math.prod(shape) if numel is None else numel
    n_blocks = math.prod((dim + 7) // 8 for dim in shape)
    return (
        (n_elems + n_blocks * dtype_size + dtype_size - 1) // dtype_size
    ) * dtype_size


class StorageManager:
    """Allocates and manages wavefield-history slots for compiled propagators."""

    def __init__(
        self,
        shot_shape: tuple[int, ...],
        dtype: torch.dtype,
        n_shots: int,
        nt: int,
        step_ratio: int,
        storage_mode: "StorageMode",
        storage_compression: bool,
        storage_path: str,
        device: torch.device,
        is_cuda: bool,
        storage_dtype: torch.dtype | None = None,
    ) -> None:
        """Initialise the StorageManager.

        Args:
            shot_shape: The spatial shape of a single shot's wavefield.
            dtype: The data type of the stored wavefields.
            n_shots: The number of shots being simulated.
            nt: The total number of time steps.
            step_ratio: The ratio between the user time step and the internal time step.
            storage_mode: The active :class:`StorageMode` (device, CPU, disk, or
                none).
            storage_compression: Whether to apply lossy 8-bit block
                quantisation to the stored wavefield history.
            storage_path: The path to the directory for disk storage.
            device: The PyTorch device for computation.
            is_cuda: Whether the device is a CUDA device.
            storage_dtype: Optional reduced-precision snapshot dtype
                (``torch.bfloat16`` or ``None`` for native precision).
        """
        self.shot_shape = shot_shape
        self.dtype = dtype
        self.n_shots = n_shots
        self.nt = nt
        self.step_ratio = step_ratio
        self.models_requires_grad: list[bool] | None = None
        self.storage_mode = storage_mode
        self.storage_compression = storage_compression
        self.storage_dtype = storage_dtype
        self.storage_bf16 = storage_dtype == torch.bfloat16
        self.storage_format = (
            2 if self.storage_bf16 else (1 if storage_compression else 0)
        )
        self.storage_path = storage_path
        self.device = device
        self.is_cuda = is_cuda

        self.dtype_size = 4 if dtype == torch.float32 else 8
        self.num_elements_per_shot = math.prod(shot_shape)
        self.shot_bytes_uncomp = self.num_elements_per_shot * self.dtype_size
        self.shot_bytes_comp = 0
        if self.storage_bf16 and storage_mode != StorageMode.NONE:
            self.shot_bytes_comp = self.num_elements_per_shot * 2
        elif storage_compression and storage_mode != StorageMode.NONE:
            self.shot_bytes_comp = quantised_shot_bytes(
                shot_shape, self.dtype_size, numel=self.num_elements_per_shot
            )

        self.storages: list[IntermediateStorage] = []
        self.carrier_flags: int = 0
        self.pm_c_requires_grad: list[bool] | None = None
        self.backward_lock = threading.RLock()

    def allocate(
        self,
        requires_grad: bool,
        *,
        slot_shape: tuple[int, ...] | None = None,
    ) -> None:
        """Allocates storage tensors and handles disk storage if needed."""
        store_1a = torch.empty(0)
        store_2 = torch.empty(0)
        store_3 = torch.empty(0)
        temporary_storage: TemporaryStorage | None = None

        eff_shape = self.shot_shape if slot_shape is None else slot_shape
        eff_numel = math.prod(eff_shape)
        if eff_shape == self.shot_shape:
            eff_bytes_uncomp = self.shot_bytes_uncomp
            eff_bytes_comp = self.shot_bytes_comp
        else:
            eff_bytes_uncomp = eff_numel * self.dtype_size
            eff_bytes_comp = 0
            if self.storage_bf16 and self.storage_mode != StorageMode.NONE:
                eff_bytes_comp = eff_numel * 2
            elif self.storage_compression and self.storage_mode != StorageMode.NONE:
                eff_bytes_comp = quantised_shot_bytes(
                    eff_shape, self.dtype_size, numel=eff_numel
                )

        use_codec = self.storage_format != 0
        comp_dtype = torch.bfloat16 if self.storage_bf16 else self.dtype
        comp_elems = (
            eff_numel if self.storage_bf16 else (eff_bytes_comp // self.dtype_size)
        )
        size_3 = comp_elems if use_codec else (eff_bytes_uncomp // self.dtype_size)
        dtype_3 = comp_dtype if use_codec else self.dtype

        if requires_grad and self.storage_mode != StorageMode.NONE:
            num_steps = self.nt // self.step_ratio
            if self.storage_mode == StorageMode.DEVICE:
                if use_codec:
                    store_1a = torch.zeros(
                        self.n_shots, *eff_shape, device=self.device, dtype=self.dtype
                    )
                    store_2 = torch.zeros(
                        num_steps,
                        self.n_shots,
                        comp_elems,
                        device=self.device,
                        dtype=comp_dtype,
                    )
                else:
                    store_1a = torch.zeros(
                        num_steps,
                        self.n_shots,
                        *eff_shape,
                        device=self.device,
                        dtype=self.dtype,
                    )
            elif self.storage_mode == StorageMode.CPU:
                prefix = (2, self.n_shots) if self.is_cuda else (self.n_shots,)
                store_1a = torch.zeros(
                    *prefix, *eff_shape, device=self.device, dtype=self.dtype
                )
                if use_codec:
                    store_2 = torch.zeros(
                        *prefix, comp_elems, device=self.device, dtype=comp_dtype
                    )
                store_3 = (torch.empty if self.is_cuda else torch.zeros)(
                    num_steps,
                    self.n_shots,
                    size_3,
                    device="cpu",
                    pin_memory=self.is_cuda,
                    dtype=dtype_3,
                )
            elif self.storage_mode == StorageMode.DISK:
                temporary_storage = TemporaryStorage(self.storage_path, self.n_shots)
                store_1a = torch.zeros(
                    self.n_shots, *eff_shape, device=self.device, dtype=self.dtype
                )
                if use_codec:
                    store_2 = torch.zeros(
                        self.n_shots, comp_elems, device=self.device, dtype=comp_dtype
                    )
                if self.is_cuda:
                    store_3 = torch.zeros(
                        self.n_shots,
                        size_3,
                        device="cpu",
                        pin_memory=True,
                        dtype=dtype_3,
                    )

        storage = IntermediateStorage(
            store_1a,
            store_2,
            store_3,
            temporary_storage,
            slot_shape=eff_shape if requires_grad else None,
            shot_bytes_uncomp=eff_bytes_uncomp if requires_grad else 0,
            shot_bytes_comp=eff_bytes_comp if requires_grad else 0,
        )
        self.storages.append(storage)

    def shell_and_tensors(
        self,
    ) -> tuple["StorageManager", tuple[torch.Tensor, ...]]:
        """Return a tensor-free shallow shell of ``self`` plus all storage tensors.

        Does **not** mutate ``self`` (important when PyTorch invokes
        ``setup_context`` multiple times on the same forward output under
        nested ``torch.func`` transforms such as ``grad`` and ``vmap(grad)``).

        The returned flat tuple holds ``3 * len(self.storages)`` tensors
        (``store_1a``, ``store_2``, ``store_3`` per slot) suitable for passing
        to ``ctx.save_for_backward(...)`` so PyTorch's ``saved_tensors_hooks``
        (including non-reentrant ``torch.utils.checkpoint`` and
        ``torch.autograd.graph.save_on_cpu``) manage their lifetime instead of
        pinning them on the autograd context.
        """
        tensors: list[torch.Tensor] = []
        shell = object.__new__(StorageManager)
        shell.__dict__.update(self.__dict__)
        shell_storages: list[IntermediateStorage] = []
        for st in self.storages:
            tensors.extend((st.store_1a, st.store_2, st.store_3))
            shell_storages.append(
                IntermediateStorage(
                    _EMPTY_STORAGE_TENSOR,
                    _EMPTY_STORAGE_TENSOR,
                    _EMPTY_STORAGE_TENSOR,
                    st.temporary_storage,
                    slot_shape=st.slot_shape,
                    shot_bytes_uncomp=st.shot_bytes_uncomp,
                    shot_bytes_comp=st.shot_bytes_comp,
                )
            )
        shell.storages = shell_storages
        return shell, tuple(tensors)

    def rehydrate(self, tensors: Sequence[torch.Tensor]) -> "StorageManager":
        """Return a shallow copy of ``self`` populated with ``tensors``.

        Never mutates ``self``, so repeated ``backward(retain_graph=True)``
        passes and concurrent backward calls remain thread-safe and release
        rehydrated tensor references as soon as the backward call finishes.
        """
        expected = 3 * len(self.storages)
        if len(tensors) != expected:
            raise DeepwaveValueError(
                f"StorageManager.rehydrate expected {expected} tensors, "
                f"got {len(tensors)}."
            )
        view = object.__new__(StorageManager)
        view.__dict__.update(self.__dict__)
        view.storages = [
            IntermediateStorage(
                tensors[3 * i],
                tensors[3 * i + 1],
                tensors[3 * i + 2],
                st.temporary_storage,
                slot_shape=st.slot_shape,
                shot_bytes_uncomp=st.shot_bytes_uncomp,
                shot_bytes_comp=st.shot_bytes_comp,
            )
            for i, st in enumerate(self.storages)
        ]
        return view


def resolve_storage_arguments(
    storage: str | Storage | None,
    storage_mode: Optional["_StorageModeStr"],
    storage_path: Optional["StoragePath"],
    storage_compression: bool | None,
) -> ResolvedStorage:
    """The one call every entry point makes to settle its storage policy.

    Composes :func:`resolve_storage` (which spelling did the caller use, and
    do the spellings conflict?) with :func:`materialise_storage` (what does
    that mean for *this* call, right now?).

    It deliberately emits no warning about the resolved directory. That
    warning names the size of the history the run is about to write, which is
    not known until the timing and the padded shape are resolved, so it is
    emitted from the shared setup instead -- which also keeps a call that only
    *estimates* a run from warning about a directory nothing will be written
    to.

    Args:
        storage: The combined spelling, or ``None`` when unspecified.
        storage_mode: The individual mode, or None.
        storage_path: The individual path, or None.
        storage_compression: The individual compression flag, or None.

    Returns:
        The fully resolved policy, with ``path`` a real directory.

    """
    return materialise_storage(
        resolve_storage(storage, storage_mode, storage_path, storage_compression)
    )
