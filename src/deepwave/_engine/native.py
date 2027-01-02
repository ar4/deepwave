"""Flat C-struct ctypes bridge to Deepwave's 3-core factored native engine."""

from __future__ import annotations

import ctypes
import importlib.util
import os
import pathlib
import platform
from typing import TYPE_CHECKING, Any, cast

import torch

from deepwave._engine.storage_plan import (
    DW_FLAG_PRESSURE_CARRIER as DW_FLAG_PRESSURE_CARRIER,
)
from deepwave._engine.storage_plan import (
    DW_FLAG_VELOCITY_CARRIER as DW_FLAG_VELOCITY_CARRIER,
)
from deepwave._engine.validation import compiler_disable
from deepwave._exceptions import (
    DeepwaveRuntimeError,
    DeepwaveTypeError,
    DeepwaveValueError,
)
from deepwave._storage import StorageMode

if TYPE_CHECKING:
    from collections.abc import Sequence

    from deepwave._engine.runtime import BackendState
    from deepwave._storage import IntermediateStorage, StorageManager

# ---------------------------------------------------------------------------
# ABI constants (must match src/deepwave/native/dw_abi.h)
# ---------------------------------------------------------------------------

DW_ABI_VERSION = 2
DW_CORE_SCALAR, DW_CORE_STAGGERED_SCALAR, DW_CORE_ELASTIC = 1, 2, 3
DW_RHEO_SCALAR, DW_RHEO_SCALAR_BORN = 1, 2
DW_RHEO_ACOUSTIC, DW_RHEO_ACOUSTIC_BORN, DW_RHEO_ACOUSTIC_VTI, DW_RHEO_VISCOACOUSTIC = (
    3,
    4,
    5,
    6,
)
(
    DW_RHEO_ELASTIC,
    DW_RHEO_ELASTIC_PM,
    DW_RHEO_ELASTIC_BORN,
    DW_RHEO_ELASTIC_VTI,
    DW_RHEO_VISCOELASTIC,
) = 7, 8, 9, 10, 11
DW_F32, DW_F64 = 0, 1
DW_FWD, DW_BWD, DW_BWD_SC = 0, 1, 2
DW_BC_PML, DW_BC_FREE, DW_BC_RIGID, DW_BC_PERIODIC = 0, 1, 2, 3
DW_STORAGE_DEVICE, DW_STORAGE_CPU, DW_STORAGE_DISK, DW_STORAGE_NONE = 0, 1, 2, 3
DW_COMPRESS_NONE, DW_COMPRESS_INT8, DW_COMPRESS_BF16 = 0, 1, 2
DW_OP_LAPLACIAN_CPML, DW_OP_LAPLACIAN_CPML_ADJ = 1, 2
DW_OP_STAGGERED_GRAD_CPML, DW_OP_STAGGERED_DIV_CPML = 3, 4
DW_OP_ELASTIC_STRESS_DIV, DW_OP_ELASTIC_STRAIN_RATE = 5, 6
DW_OP_APPLY_BC_SCALAR, DW_OP_APPLY_BC_STAGGERED_P, DW_OP_APPLY_BC_STAGGERED_V = (
    10,
    11,
    12,
)
DW_OP_APPLY_BC_ELASTIC_S, DW_OP_APPLY_BC_ELASTIC_V = 13, 14
DW_OP_SCATTER_ADD, DW_OP_GATHER = 20, 21
DW_FLAG_SKIP_POST_BC, DW_FLAG_STORAGE_DBL_BUF = 1, 2


class DwGrid(ctypes.Structure):
    _fields_ = [
        ("ndim", ctypes.c_int32),
        ("accuracy", ctypes.c_int32),
        ("dtype", ctypes.c_int32),
        ("is_cuda", ctypes.c_int32),
        ("device_id", ctypes.c_int32),
        ("n_threads", ctypes.c_int32),
        ("is_mpml", ctypes.c_int32),
        ("n_mech", ctypes.c_int32),
        ("ar_is_1d", ctypes.c_int32),
        ("has_bc", ctypes.c_int32),
        ("bc", ctypes.c_int32 * 6),
        ("dims", ctypes.c_int64 * 3),
        ("pml_lo", ctypes.c_int64 * 3),
        ("pml_hi", ctypes.c_int64 * 3),
        ("pml_b_lo", ctypes.c_int64 * 3),
        ("pml_b_hi", ctypes.c_int64 * 3),
        ("slab_hi_beg", ctypes.c_int64 * 3),
        ("slab_shift", ctypes.c_int64 * 3),
        ("slab_len", ctypes.c_int64 * 3),
        ("n_shots", ctypes.c_int64),
        ("nt", ctypes.c_int64),
        ("start_t", ctypes.c_int64),
        ("step_ratio", ctypes.c_int64),
        ("dt", ctypes.c_double),
        ("rd", ctypes.c_double * 3),
        ("rd2", ctypes.c_double * 3),
        ("stream", ctypes.c_void_p),
    ]


class DwSurveyChannel(ctypes.Structure):
    _fields_ = [
        ("amplitudes", ctypes.c_void_p),
        ("locations", ctypes.POINTER(ctypes.c_int64)),
        ("n_per_shot", ctypes.c_int64),
        ("field_idx", ctypes.c_int32),
        ("stage_slot", ctypes.c_int32),
        ("scale", ctypes.c_double),
    ]


class DwStorageSlot(ctypes.Structure):
    _fields_ = [
        ("active", ctypes.c_int32),
        ("compress", ctypes.c_int32),
        ("buf_device", ctypes.c_void_p),
        ("buf_aux", ctypes.c_void_p),
        ("buf_pinned", ctypes.c_void_p),
        ("filenames", ctypes.POINTER(ctypes.c_char_p)),
        ("shot_bytes_uncomp", ctypes.c_int64),
        ("shot_bytes_comp", ctypes.c_int64),
    ]


class DwCall(ctypes.Structure):
    _fields_ = [
        ("abi_version", ctypes.c_int32),
        ("core", ctypes.c_int32),
        ("rheology", ctypes.c_int32),
        ("direction", ctypes.c_int32),
        ("flags", ctypes.c_uint32),
        ("grid", DwGrid),
        ("n_state", ctypes.c_int32),
        ("state", ctypes.POINTER(ctypes.c_void_p)),
        ("n_model", ctypes.c_int32),
        ("model", ctypes.POINTER(ctypes.c_void_p)),
        ("model_batched_mask", ctypes.c_uint64),
        ("model_grad_mask", ctypes.c_uint64),
        ("grad_model", ctypes.POINTER(ctypes.c_void_p)),
        ("grad_thread_scratch", ctypes.POINTER(ctypes.c_void_p)),
        ("n_profiles", ctypes.c_int32),
        ("profiles", ctypes.POINTER(ctypes.c_void_p)),
        ("n_work", ctypes.c_int32),
        ("work", ctypes.POINTER(ctypes.c_void_p)),
        ("n_sources", ctypes.c_int32),
        ("sources", ctypes.POINTER(DwSurveyChannel)),
        ("n_receivers", ctypes.c_int32),
        ("receivers", ctypes.POINTER(DwSurveyChannel)),
        ("storage_mode", ctypes.c_int32),
        ("storage_compression", ctypes.c_int32),
        ("n_storage", ctypes.c_int32),
        ("storage", ctypes.POINTER(DwStorageSlot)),
    ]


# ---------------------------------------------------------------------------
# Library discovery, ABI check, CPU ISA guard, and CUDA fatbin init
# ---------------------------------------------------------------------------

SO_EXT = {"Linux": "so", "Darwin": "dylib", "Windows": "dll"}.get(platform.system())
if SO_EXT is None:
    raise DeepwaveRuntimeError("Unsupported OS or platform type")

_PKG_ROOT = pathlib.Path(__file__).resolve().parent.parent


def _find_compiled_library() -> pathlib.Path:
    override = os.environ.get("DEEPWAVE_NATIVE_LIBRARY")
    if override:
        p = pathlib.Path(override).expanduser().resolve()
        if not p.is_file():
            raise DeepwaveRuntimeError(
                f"DEEPWAVE_NATIVE_LIBRARY does not point to a file: {p}"
            )
        return p
    spec = importlib.util.find_spec("deepwave.libdeepwave_C")
    if spec is not None and spec.origin is not None:
        return pathlib.Path(spec.origin).resolve()
    fb = _PKG_ROOT / f"libdeepwave_C.{SO_EXT}"
    if fb.is_file():
        return fb
    raise DeepwaveRuntimeError(
        f"Could not locate libdeepwave_C.{SO_EXT}. Is Deepwave installed correctly?"
    )


_LIB_PATH = _find_compiled_library()
dll = ctypes.CDLL(str(_LIB_PATH))
for _sym, _args, _res in (
    ("dw_abi_version", [], ctypes.c_int),
    ("dw_cuda_available", [], ctypes.c_int),
    ("dw_cuda_init_fatbin", [ctypes.c_char_p], ctypes.c_int),
    ("dw_execute", [ctypes.POINTER(DwCall)], ctypes.c_int),
    ("dw_op_apply", [ctypes.c_int, ctypes.POINTER(DwCall)], ctypes.c_int),
    ("dw_cpu_features", [], ctypes.c_uint32),
):
    fn = getattr(dll, _sym)
    fn.argtypes, fn.restype = _args, _res

_CPU_FEATURE_BITS = int(dll.dw_cpu_features())
_CPU_FEATURE_NAMES = ("sse2", "avx", "avx2", "avx512f")
_DW_CPU_BIT_MAP = {"sse2": 1 << 0, "avx": 1 << 1, "avx2": 1 << 2, "avx512f": 1 << 3}
_DW_CPU_BASELINE_AVX2, _DW_CPU_OPENMP = 1 << 8, 1 << 16
USE_OPENMP = bool(_CPU_FEATURE_BITS & _DW_CPU_OPENMP)

if int(dll.dw_abi_version()) != DW_ABI_VERSION:
    raise DeepwaveRuntimeError(
        f"Deepwave native library ABI mismatch: expected {DW_ABI_VERSION}, got "
        f"{int(dll.dw_abi_version())} from {_LIB_PATH}."
    )


def _find_fatbin_bundle() -> pathlib.Path | None:
    override = os.environ.get("DEEPWAVE_CUDA_FATBIN")
    if override:
        p = pathlib.Path(override).expanduser().resolve()
        return p if p.is_file() else None
    for cand in (
        _LIB_PATH.parent / "deepwave_cuda.dwfb",
        _PKG_ROOT / "deepwave_cuda.dwfb",
    ):
        if cand.is_file():
            return cand
    return None


_FATBIN_PATH = _find_fatbin_bundle()
_FATBIN_INITIALIZED = (
    _FATBIN_PATH is not None
    and int(dll.dw_cuda_init_fatbin(os.fsencode(str(_FATBIN_PATH)))) == 0
)
_CUDA_AVAILABLE = bool(_FATBIN_INITIALIZED and int(dll.dw_cuda_available()) != 0)


def cuda_available() -> bool:
    """Return whether the native engine has both CUDA Driver API and fatbins."""
    return _CUDA_AVAILABLE


def _cpu_supports(feature: str) -> int | None:
    bit = _DW_CPU_BIT_MAP.get(feature)
    if bit is None or platform.machine().lower() not in (
        "x86_64",
        "amd64",
        "i386",
        "i686",
    ):
        return None
    return 1 if (_CPU_FEATURE_BITS & bit) else 0


def _required_baseline() -> str:
    return "avx2" if (_CPU_FEATURE_BITS & _DW_CPU_BASELINE_AVX2) else ""


def cpu_features() -> dict[str, Any]:
    """Report the running CPU's SIMD support and the backend's ISA baseline."""
    feats: dict[str, Any] = {
        n: (None if (r := _cpu_supports(n)) is None else bool(r))
        for n in _DW_CPU_BIT_MAP
    }
    feats["required_baseline"] = _required_baseline()
    feats["machine"] = platform.machine()
    return feats


if _required_baseline() and _cpu_supports(_required_baseline()) == 0:
    raise DeepwaveRuntimeError(
        f"This Deepwave binary requires {_required_baseline()!r}, unsupported by this "
        "CPU."
    )


@compiler_disable
def execute(call: DwCall) -> int:
    """Invoke ``dw_execute`` on a populated :class:`DwCall`."""
    if call.grid.is_cuda and not _FATBIN_INITIALIZED:
        raise DeepwaveRuntimeError(
            "Deepwave was built without CUDA fatbins (deepwave_cuda.dwfb not found); "
            'pass backend="eager".'
        )
    if call.grid.is_cuda and call.storage_mode == DW_STORAGE_CPU and call.n_storage > 0:
        call.flags |= DW_FLAG_STORAGE_DBL_BUF
    return int(dll.dw_execute(ctypes.byref(call)))


@compiler_disable
def op_apply(op_id: int, call: DwCall) -> int:
    """Invoke ``dw_op_apply`` on a populated :class:`DwCall`."""
    if call.grid.is_cuda and not _FATBIN_INITIALIZED:
        raise DeepwaveRuntimeError(
            "Deepwave CUDA fatbins (deepwave_cuda.dwfb) are not available."
        )
    return int(dll.dw_op_apply(op_id, ctypes.byref(call)))


# ---------------------------------------------------------------------------
# Marshalling helpers
# ---------------------------------------------------------------------------

_ChannelSpec = tuple[torch.Tensor, torch.Tensor, int, int, int, float]
_StorageMapping = list[tuple["StorageManager", int] | None]


def _ptr(t: torch.Tensor | None) -> int:
    return 0 if (t is None or t.numel() == 0) else int(t.data_ptr())


def _void_array(tensors: Sequence[torch.Tensor | None]) -> Any:
    return (ctypes.c_void_p * len(tensors))(*(_ptr(t) for t in tensors))


def _dtype_code(dtype: torch.dtype) -> int:
    if dtype == torch.float32:
        return DW_F32
    if dtype == torch.float64:
        return DW_F64
    raise DeepwaveRuntimeError(f"Unsupported native dtype: {dtype}")


def _device_id(device: torch.device) -> int:
    return (
        0
        if device.type != "cuda"
        else (
            torch.cuda.current_device() if device.index is None else int(device.index)
        )
    )


def _stream_ptr(device: torch.device) -> int:
    return (
        0
        if device.type != "cuda"
        else int(torch.cuda.current_stream(device).cuda_stream)
    )


def _build_grid(
    *,
    core: int,
    ndim: int,
    dims: Sequence[int],
    accuracy: int,
    dtype: torch.dtype,
    device: torch.device,
    pml_width: Sequence[int],
    bc_begins_ends: Sequence[int],
    grid_spacing: Sequence[float],
    dt: float,
    n_shots: int,
    nt: int,
    start_t: int,
    step_ratio: int,
    n_threads: int = 0,
    is_mpml: bool = False,
    n_mech: int = 0,
    ar_is_1d: bool = False,
    stream: int | None = None,
    pml_slab: Any = None,
) -> DwGrid:
    pad = accuracy // 2
    dims3 = (1,) * (3 - ndim) + tuple(int(d) for d in dims)
    is_cuda = device.type == "cuda"
    g = DwGrid(
        ndim=ndim,
        accuracy=accuracy,
        dtype=_dtype_code(dtype),
        is_cuda=int(is_cuda),
        device_id=_device_id(device) if is_cuda else 0,
        n_threads=0 if is_cuda else int(n_threads),
        is_mpml=int(is_mpml),
        n_mech=int(n_mech),
        ar_is_1d=int(ar_is_1d),
        n_shots=int(n_shots),
        nt=int(nt),
        start_t=int(start_t),
        step_ratio=int(step_ratio),
        dt=float(dt),
    )
    bc6, pml_lo, pml_hi, pml_b_lo, pml_b_hi = (
        [0] * 6,
        [0, 0, 0],
        [1, 1, 1],
        [0, 0, 0],
        [1, 1, 1],
    )
    rd, rd2 = [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
    ax_start, has_bc_in = 3 - ndim, len(bc_begins_ends) == 2 * ndim
    for a in range(ndim):
        ax3, nax = ax_start + a, dims3[ax_start + a]
        pw0, pw1 = int(pml_width[2 * a]), int(pml_width[2 * a + 1])
        if has_bc_in:
            bc6[2 * ax3], bc6[2 * ax3 + 1] = (
                int(bc_begins_ends[a]),
                int(bc_begins_ends[ndim + a]),
            )
        if core == DW_CORE_SCALAR:
            pml_lo[ax3] = min(pw0 + 2 * pad, nax - pad)
            pml_hi[ax3] = max(pml_lo[ax3], nax - pw1 - 2 * pad)
            pml_b_lo[ax3] = min(pw0 + 3 * pad, nax - pad)
            pml_b_hi[ax3] = max(pml_b_lo[ax3], nax - pw1 - 3 * pad)
        else:
            int_end = nax - pad + 1
            pml_lo[ax3] = min(pad + pw0, int_end) if pw0 > 0 else pad
            pml_hi[ax3] = max(pml_lo[ax3], int_end - pw1) if pw1 > 0 else int_end
            pml_b_lo[ax3] = min(pad + pw0 + pad, int_end) if pw0 > 0 else pad
            pml_b_hi[ax3] = (
                max(pml_b_lo[ax3], int_end - pw1 - pad) if pw1 > 0 else int_end
            )
        inv_d = 1.0 / float(grid_spacing[a])
        rd[ax3], rd2[ax3] = inv_d, inv_d * inv_d

    g.has_bc = int(any(c != 0 for c in bc6))
    for i in range(6):
        g.bc[i] = bc6[i]
    for i in range(3):
        g.dims[i], g.pml_lo[i], g.pml_hi[i] = dims3[i], pml_lo[i], pml_hi[i]
        g.pml_b_lo[i], g.pml_b_hi[i], g.rd[i], g.rd2[i] = (
            pml_b_lo[i],
            pml_b_hi[i],
            rd[i],
            rd2[i],
        )
        if pml_slab is not None and pml_slab.shift[i] > 0:
            g.slab_hi_beg[i] = int(pml_slab.hi_beg[i])
            g.slab_shift[i] = int(pml_slab.shift[i])
            g.slab_len[i] = int(pml_slab.slab_len[i])
        else:
            g.slab_hi_beg[i] = dims3[i]
            g.slab_shift[i] = 0
            g.slab_len[i] = dims3[i]
    if is_cuda:
        g.stream = (
            _stream_ptr(device)
            if stream is None
            else int(getattr(stream, "cuda_stream", stream))
        )
    return g


def _fill_storage_slot(
    slot: DwStorageSlot, entry: IntermediateStorage | None, mgr: StorageManager
) -> list[Any]:
    keep: list[Any] = []
    mode = mgr.storage_mode
    if entry is None or entry.store_1a.numel() == 0 or mode == StorageMode.NONE:
        slot.active = 0
        return keep
    fmt = int(mgr.storage_format)
    use_codec = fmt != 0
    slot.active, slot.compress = 1, fmt
    slot.shot_bytes_uncomp = int(entry.shot_bytes_uncomp or mgr.shot_bytes_uncomp)
    slot.shot_bytes_comp = int(entry.shot_bytes_comp or mgr.shot_bytes_comp)
    slot.buf_device = _ptr(entry.store_1a)
    if mode == StorageMode.DEVICE and use_codec:
        slot.buf_aux = _ptr(entry.store_2)
    elif mode == StorageMode.CPU:
        slot.buf_aux = _ptr(entry.store_3)
        if use_codec and mgr.is_cuda:
            slot.buf_pinned = _ptr(entry.store_2)
    elif mode == StorageMode.DISK:
        if mgr.is_cuda:
            slot.buf_aux = _ptr(entry.store_3)
            if use_codec:
                slot.buf_pinned = _ptr(entry.store_2)
        elif use_codec:
            slot.buf_aux = _ptr(entry.store_2)
        if entry.temporary_storage is not None:
            fn_arr = entry.temporary_storage.get_filenames_ptr()
            keep.append(fn_arr)
            slot.filenames = fn_arr
    return keep


def _build_storage_array(
    mapping: Sequence[tuple[StorageManager, int] | None],
) -> tuple[Any, list[Any]]:
    arr, keep = (DwStorageSlot * len(mapping))(), []
    for i, item in enumerate(mapping):
        if item is not None and 0 <= item[1] < len(item[0].storages):
            keep.extend(_fill_storage_slot(arr[i], item[0].storages[item[1]], item[0]))
    return arr, keep


def _build_channels(specs: Sequence[_ChannelSpec]) -> tuple[int, Any, list[Any]]:
    active = [s for s in specs if s[2] > 0 and s[0].numel() > 0 and s[1].numel() > 0]
    if not active:
        return 0, None, []
    arr = (DwSurveyChannel * len(active))()
    keep: list[Any] = []
    for i, (amps, locs, n_ps, f_idx, stg, scale) in enumerate(active):
        ac, lc = amps.contiguous(), locs.contiguous()
        keep.extend((ac, lc))
        arr[i] = DwSurveyChannel(
            amplitudes=_ptr(ac),
            locations=ctypes.cast(lc.data_ptr(), ctypes.POINTER(ctypes.c_int64)),
            n_per_shot=int(n_ps),
            field_idx=int(f_idx),
            stage_slot=int(stg),
            scale=float(scale),
        )
    return len(active), arr, keep


def _state_channels(
    state: BackendState,
    *,
    is_fwd: bool,
    f_idx: Sequence[int],
    stg: Sequence[int],
    src_i_map: Sequence[int] | None = None,
) -> tuple[list[_ChannelSpec], list[_ChannelSpec]]:
    src_amps = state.source_amplitudes if is_fwd else state.grad_sources
    rec_amps = state.receiver_amplitudes if is_fwd else state.grad_receivers
    s_specs, r_specs = [], []
    for c in range(len(f_idx)):
        si = c if src_i_map is None else src_i_map[c]
        s_specs.append(
            (
                src_amps[c],
                state.sources_i[si],
                state.n_sources_per_shot[si],
                f_idx[c],
                stg[c],
                1.0,
            )
        )
        rn = state.n_receivers_per_shot[c] if (is_fwd or rec_amps[c].numel() > 0) else 0
        r_specs.append((rec_amps[c], state.receivers_i[c], rn, f_idx[c], stg[c], 1.0))
    return s_specs, r_specs


def _pack_profiles_scalar(
    ndim: int, pml_profiles: Sequence[torch.Tensor]
) -> tuple[list[torch.Tensor | None], Any]:
    arr: list[torch.Tensor | None] = [None] * 9
    for a in range(ndim):
        for k in range(3):
            arr[3 * (3 - ndim + a) + k] = (
                pml_profiles[3 * a + k].reshape(-1).contiguous()
            )
    return arr, _void_array(arr)


def _pack_profiles_staggered(
    ndim: int, pml_profiles: Sequence[torch.Tensor], is_mpml: bool
) -> tuple[list[torch.Tensor | None], Any]:
    arr: list[torch.Tensor | None] = [None] * 12
    for a in range(ndim):
        for k in range(4):
            t = pml_profiles[4 * a + k]
            arr[4 * (3 - ndim + a) + k] = (
                t.contiguous() if is_mpml else t.reshape(-1).contiguous()
            )
    return arr, _void_array(arr)


def _is_batched(t: torch.Tensor | None, ndim: int) -> bool:
    return t is not None and t.numel() > 0 and t.ndim == ndim + 1 and t.shape[0] > 1


def _batched_mask(models: Sequence[torch.Tensor | None], ndim: int) -> int:
    return sum((1 << i) for i, m in enumerate(models) if _is_batched(m, ndim))


def _grad_mask(
    state: BackendState,
    models: Sequence[torch.Tensor | None],
    slot_range: range | None = None,
) -> int:
    idxs = range(len(models)) if slot_range is None else slot_range
    mask = 0
    for i in idxs:
        m = models[i]
        if m is not None and state.storage_grad_flag(m.requires_grad):
            mask |= 1 << i
    return mask


def _grad_scratch(
    state: BackendState, m_idx: int, batched: bool
) -> torch.Tensor | None:
    if (
        not state.models[0].is_cuda
        or batched
        or state.n_shots <= 1
        or m_idx >= len(state.grad_models_tmp)
    ):
        return None
    tmp = state.grad_models_tmp[m_idx]
    return tmp if tmp.numel() > 0 else None


def _pack_indexed(
    tensors: Sequence[torch.Tensor], idx_map: Sequence[int | None]
) -> list[torch.Tensor | None]:
    return [None if idx is None else tensors[idx] for idx in idx_map]


def _pack_indexed_grads(
    state: BackendState,
    idx_map: Sequence[int | None],
    m_nat: Sequence[torch.Tensor | None],
    bat_mask: int,
    slot_range: range | None = None,
) -> tuple[list[torch.Tensor | None], list[torch.Tensor | None], int]:
    active = set(range(len(idx_map)) if slot_range is None else slot_range)
    gm = [
        None if (idx is None or i not in active) else state.grad_models[idx]
        for i, idx in enumerate(idx_map)
    ]
    gs = [
        None
        if (idx is None or i not in active)
        else _grad_scratch(state, idx, bool((bat_mask >> i) & 1))
        for i, idx in enumerate(idx_map)
    ]
    return gm, gs, _grad_mask(state, m_nat, slot_range)


def _work_buffers(
    state: BackendState,
    count: int,
    active_slots: Sequence[int] | None = None,
    *,
    zero: bool = True,
) -> tuple[list[torch.Tensor | None], Any]:
    if count <= 0:
        return [], None
    slots = range(count) if active_slots is None else active_slots
    cache = state.native_work
    if cache is None:
        init_cache: list[torch.Tensor | None] = [None] * count
        cache = state.native_work = init_cache
    elif len(cache) < count:
        cache.extend([None] * (count - len(cache)))
    ref, alloc = state.wavefields[0], torch.zeros_like if zero else torch.empty_like
    for s in slots:
        if cache[s] is None:
            cache[s] = alloc(ref)
    active = set(slots)
    bufs = [cache[i] if i in active else None for i in range(count)]
    return bufs, _void_array(bufs)


def _has_bc(state: BackendState) -> bool:
    return any(int(c) != 0 for c in state.bc)


def _chunk_flags(is_fwd: bool, step: int, step_nt: int, total_nt: int) -> int:
    return (
        DW_FLAG_SKIP_POST_BC
        if ((step + step_nt < total_nt) if is_fwd else (step < total_nt))
        else 0
    )


def _dispatch_state_call(
    state: BackendState,
    step: int,
    step_nt: int,
    *,
    core: int,
    rheology: int,
    direction: int,
    flags: int,
    state_tensors: Sequence[torch.Tensor | None],
    model_tensors: Sequence[torch.Tensor | None],
    bat_mask: int,
    src_specs: Sequence[_ChannelSpec],
    rec_specs: Sequence[_ChannelSpec],
    stor_map: Sequence[tuple[StorageManager, int] | None],
    grad_models: Sequence[torch.Tensor | None] | None = None,
    grad_scratch: Sequence[torch.Tensor | None] | None = None,
    grad_mask: int = 0,
    n_work: int = 0,
    work_slots: Sequence[int] | None = None,
    is_mpml: bool = False,
    n_mech: int = 0,
    ar_is_1d: bool = False,
    extra_keep: Sequence[Any] = (),
) -> int:
    ndim = state.ndim
    grid = _build_grid(
        core=core,
        ndim=ndim,
        dims=state.model_shape,
        accuracy=state.fd_pad * 2,
        dtype=state.models[0].dtype,
        device=state.models[0].device,
        pml_width=state.pml_width,
        bc_begins_ends=state.bc,
        grid_spacing=state.grid_spacing,
        dt=state.dt,
        n_shots=state.n_shots,
        nt=step_nt,
        start_t=step,
        step_ratio=state.step_ratio,
        n_threads=state.aux,
        is_mpml=is_mpml,
        n_mech=n_mech,
        ar_is_1d=ar_is_1d,
        stream=state.stream,
        pml_slab=state.pml_slab,
    )
    st_ptrs, m_ptrs = _void_array(state_tensors), _void_array(model_tensors)
    gm_ptrs = _void_array(grad_models) if grad_models is not None else None
    gs_ptrs = _void_array(grad_scratch) if grad_scratch is not None else None
    prof_keep, prof_ptrs = (
        _pack_profiles_scalar(ndim, state.pml_profiles)
        if core == DW_CORE_SCALAR
        else _pack_profiles_staggered(ndim, state.pml_profiles, is_mpml)
    )
    work_keep, work_ptrs = _work_buffers(
        state, n_work, work_slots, zero=(direction == DW_FWD)
    )
    n_src, src_arr, src_keep = _build_channels(src_specs)
    n_rec, rec_arr, rec_keep = _build_channels(rec_specs)
    stor_arr, stor_keep = _build_storage_array(stor_map)
    call = DwCall(
        abi_version=DW_ABI_VERSION,
        core=core,
        rheology=rheology,
        direction=direction,
        flags=flags,
        grid=grid,
        n_state=len(state_tensors),
        state=st_ptrs,
        n_model=len(model_tensors),
        model=m_ptrs,
        model_batched_mask=bat_mask,
        model_grad_mask=grad_mask,
        grad_model=gm_ptrs,
        grad_thread_scratch=gs_ptrs,
        n_profiles=len(prof_keep),
        profiles=prof_ptrs,
        n_work=n_work,
        work=work_ptrs,
        n_sources=n_src,
        sources=src_arr,
        n_receivers=n_rec,
        receivers=rec_arr,
        storage_mode=int(state.storage_manager.storage_mode),
        storage_compression=int(state.storage_manager.storage_format),
        n_storage=len(stor_map),
        storage=stor_arr,
    )
    _keep = (
        state_tensors,
        model_tensors,
        grad_models,
        grad_scratch,
        st_ptrs,
        m_ptrs,
        gm_ptrs,
        gs_ptrs,
        prof_keep,
        prof_ptrs,
        work_keep,
        work_ptrs,
        src_arr,
        src_keep,
        rec_arr,
        rec_keep,
        stor_arr,
        stor_keep,
        extra_keep,
    )
    rc = execute(call)
    del _keep
    return rc


# ---------------------------------------------------------------------------
# 3 Physics-Core Dispatchers (Core 1: nodal, Core 2: acoustic, Core 3: elastic)
# ---------------------------------------------------------------------------

_EL_FLAT_TO_CANON: dict[int, tuple[int, ...]] = {
    1: (2, 5, 11, 20),
    2: (1, 2, 4, 8, 5, 10, 15, 17, 11, 19, 26, 24, 20),
    3: (
        0,
        1,
        2,
        3,
        6,
        7,
        4,
        8,
        5,
        9,
        12,
        13,
        14,
        16,
        10,
        15,
        17,
        11,
        18,
        21,
        22,
        23,
        25,
        19,
        26,
        24,
        20,
    ),
}
_EL_STOR_MAP: dict[int, tuple[int | None, ...]] = {
    1: (None, None, 1, None, None, None, None, None, 0),
    2: (None, 1, 4, None, None, 2, None, 0, 3),
    3: (1, 5, 8, 3, 2, 6, 0, 4, 7),
}
_EL_MODELS8_MAP: dict[int, tuple[int | None, ...]] = {
    1: (0, 1, None, None, None, None, None, 2),
    2: (0, 1, None, None, 2, None, 3, 4),
    3: (0, 1, 2, 3, 4, 5, 6, 7),
}


def _pack_core1_block(
    wf: Sequence[torch.Tensor], aux: Sequence[torch.Tensor], ndim: int, is_bwd: bool
) -> list[torch.Tensor | None]:
    block: list[torch.Tensor | None] = [None] * 14
    block[0], block[1] = wf[0], wf[1]
    for a in range(ndim):
        base = 2 + 4 * (3 - ndim + a)
        block[base], block[base + 1], block[base + 2] = (
            wf[2 + a],
            aux[a],
            wf[2 + ndim + a],
        )
        if is_bwd:
            block[base + 3] = aux[ndim + a]
    return block


def _exec_nodal(
    state: BackendState,
    step: int,
    step_nt: int,
    *,
    direction: int,
    is_born: bool,
    raw_storage_manager: StorageManager | None = None,
    store_raw_forward: bool = False,
) -> int:
    ndim, is_fwd, is_sc = state.ndim, direction == DW_FWD, direction == DW_BWD_SC
    sc, fused_cuda = 2 + 2 * ndim, state.models[0].is_cuda and not _has_bc(state)
    models = (state.models[0], state.models[1]) if is_born else (state.models[0],)
    bat_mask = _batched_mask(models, ndim)
    if not is_born or is_sc:
        st = _pack_core1_block(state.wavefields, state.aux_wavefields, ndim, not is_fwd)
        src_specs, rec_specs = _state_channels(
            state, is_fwd=is_fwd, f_idx=(0,), stg=(0,)
        )
        stor_map: _StorageMapping = [(state.storage_manager, 0)]
        if not is_born and store_raw_forward and raw_storage_manager is not None:
            stor_map.append((raw_storage_manager, 0))
        n_work = 0 if (is_fwd or fused_cuda) else 1
    else:
        aux_h = ndim if is_fwd else 2 * ndim
        st = _pack_core1_block(
            state.wavefields[:sc], state.aux_wavefields[:aux_h], ndim, not is_fwd
        ) + _pack_core1_block(
            state.wavefields[sc:], state.aux_wavefields[aux_h:], ndim, not is_fwd
        )
        src_specs, rec_specs = _state_channels(
            state, is_fwd=is_fwd, f_idx=(0, 14), stg=(0, 0), src_i_map=(0, 0)
        )
        stor_map = [(state.storage_manager, 0), (state.storage_manager, 1)]
        n_work = (
            (0 if state.models[0].is_cuda else 1)
            if is_fwd
            else (0 if fused_cuda else 2)
        )
    gm, gs, grad_mask = (
        (None, None, 0)
        if is_fwd
        else _pack_indexed_grads(
            state,
            tuple(range(len(models))),
            models,
            bat_mask,
            slot_range=range(1, 2) if is_sc else None,
        )
    )
    return _dispatch_state_call(
        state,
        step,
        step_nt,
        core=DW_CORE_SCALAR,
        rheology=DW_RHEO_SCALAR_BORN if is_born else DW_RHEO_SCALAR,
        direction=direction,
        flags=0,
        state_tensors=st,
        model_tensors=models,
        bat_mask=bat_mask,
        grad_models=gm,
        grad_scratch=gs,
        grad_mask=grad_mask,
        n_work=n_work,
        src_specs=src_specs,
        rec_specs=rec_specs,
        stor_map=stor_map,
    )


def _pack_core2_acoustic(
    wf: Sequence[torch.Tensor], ndim: int
) -> list[torch.Tensor | None]:
    st: list[torch.Tensor | None] = [None] * 12
    st[0] = wf[0]
    for a in range(ndim):
        ax3 = 3 - ndim + a
        st[2 + ax3], st[5 + ax3], st[8 + ax3] = (
            wf[1 + a],
            wf[1 + ndim + a],
            wf[1 + 2 * ndim + a],
        )
    return st


def _core2_buoy_map(ndim: int, offset: int = 0) -> list[int | None]:
    m: list[int | None] = [offset, None, None, None]
    for a in range(ndim):
        m[1 + 3 - ndim + a] = offset + 1 + a
    return m


def _exec_acoustic(
    state: BackendState,
    step: int,
    step_nt: int,
    *,
    name: str,
    direction: int,
    is_mpml: bool = False,
    n_mechanisms: int = 1,
) -> int:
    ndim, ax_start = state.ndim, 3 - state.ndim
    is_fwd, is_sc = direction == DW_FWD, direction == DW_BWD_SC
    fused_cuda = (not is_fwd) and state.models[0].is_cuda and not _has_bc(state)
    p_carrier = bool(state.storage_manager.carrier_flags & DW_FLAG_PRESSURE_CARRIER)
    flags = _chunk_flags(is_fwd, step, step_nt, state.nt)
    n_mech_arg = 0
    work_slots: tuple[int, ...] | None = None

    if name == "acoustic":
        rheo, idx_map = DW_RHEO_ACOUSTIC, _core2_buoy_map(ndim)
        st = _pack_core2_acoustic(state.wavefields, ndim)
        f_idx, stg = [0, *(2 + ax_start + a for a in range(ndim))], [1, *([0] * ndim)]
        stor_map: _StorageMapping = (
            [
                (state.storage_manager, 0),
                (state.storage_manager, 1),
                (state.storage_manager, 2),
                None,
            ]
            if p_carrier
            else [None if i is None else (state.storage_manager, i) for i in idx_map]
        )
        n_work = 0 if (is_fwd or fused_cuda) else 4
        if n_work:
            work_slots = (0, *(1 + ax_start + a for a in range(ndim)))
        if p_carrier:
            flags |= DW_FLAG_PRESSURE_CARRIER
    elif name == "acoustic_born":
        rheo = DW_RHEO_ACOUSTIC_BORN
        bg_map, sc_map = _core2_buoy_map(ndim, 0), _core2_buoy_map(ndim, ndim + 1)
        idx_map = bg_map + sc_map
        f_bg, stg_h, n_bg_wf = (
            [0, *(2 + ax_start + a for a in range(ndim))],
            [1, *([0] * ndim)],
            1 + 3 * ndim,
        )
        if is_sc:
            st, f_idx, stg, n_work = (
                _pack_core2_acoustic(state.wavefields, ndim),
                f_bg,
                stg_h,
                4,
            )
            stor_map = [
                None if i is None else (state.storage_manager, i) for i in bg_map
            ] + [None] * 4
        else:
            st = _pack_core2_acoustic(
                state.wavefields[:n_bg_wf], ndim
            ) + _pack_core2_acoustic(state.wavefields[n_bg_wf:], ndim)
            f_idx, stg, n_work = (
                f_bg + [12 + x for x in f_bg],
                stg_h + stg_h,
                (4 if is_fwd else 8),
            )
            stor_map = [
                None if i is None else (state.storage_manager, i) for i in idx_map
            ]
        work_slots = (
            (
                0,
                1,
                *(2 + ax_start + a for a in range(ndim)),
                *(5 + ax_start + a for a in range(ndim)),
            )
            if n_work == 8
            else (0, *(1 + ax_start + a for a in range(ndim)))
        )
    elif name == "viscoacoustic":
        rheo, n_mech_arg = DW_RHEO_VISCOACOUSTIC, n_mechanisms
        wf, base_v = state.wavefields, 1 + n_mechanisms
        st = cast("list[torch.Tensor | None]", [None] * 12)
        st[0], st[11] = wf[0], wf[1]
        for a in range(ndim):
            ax3 = ax_start + a
            st[2 + ax3], st[5 + ax3], st[8 + ax3] = (
                wf[base_v + a],
                wf[base_v + ndim + a],
                wf[base_v + 2 * ndim + a],
            )
        idx_map = [0, 1, 2, None, None, None]
        for a in range(ndim):
            idx_map[3 + ax_start + a] = 3 + a
        f_idx, stg = [0, *(2 + ax_start + a for a in range(ndim))], [1, *([0] * ndim)]
        stor_map = [None] * (4 + n_mechanisms)
        stor_map[0] = (state.storage_manager, 0)
        if p_carrier:
            stor_map[1], stor_map[2] = (
                (state.storage_manager, 1),
                (state.storage_manager, 2),
            )
            flags |= DW_FLAG_PRESSURE_CARRIER
        else:
            for a in range(ndim):
                stor_map[1 + ax_start + a] = (state.storage_manager, 1 + a)
        for l_idx in range(n_mechanisms):
            stor_map[4 + l_idx] = (state.storage_manager, 1 + ndim + l_idx)
        n_work, work_slots = (
            (0, None)
            if is_fwd
            else (
                (1, (0,))
                if fused_cuda
                else (4, (0, *(1 + ax_start + a for a in range(ndim))))
            )
        )
    else:  # acoustic_vti
        rheo, wf = DW_RHEO_ACOUSTIC_VTI, state.wavefields
        st = cast("list[torch.Tensor | None]", [None] * 12)
        st[0], st[1] = wf[ndim], wf[ndim + 1]
        for a in range(ndim):
            ax3 = ax_start + a
            st[2 + ax3], st[5 + ax3], st[8 + ax3] = (
                wf[a],
                wf[ndim + 2 + a],
                wf[2 * ndim + 2 + a],
            )
        idx_map = [0, 1, 2, None, None, None]
        for a in range(ndim):
            idx_map[3 + ax_start + a] = 3 + a
        f_idx, stg = (
            [*(2 + ax_start + a for a in range(ndim)), 1, 0],
            [*([0] * ndim), 1, 1],
        )
        stor_map = [None] * 6
        for a in range(ndim):
            stor_map[ax_start + a] = (state.storage_manager, 2 * a + 1)
            stor_map[3 + ax_start + a] = (state.storage_manager, 2 * a)
        n_work, work_slots = (
            (0, None)
            if is_fwd
            else (
                (2, (0, 1))
                if fused_cuda
                else (5, (0, 1, *(2 + ax_start + a for a in range(ndim))))
            )
        )

    m_nat = _pack_indexed(state.models, idx_map)
    if name == "viscoacoustic" and n_mechanisms > 1:
        bat_mask = (
            int(_is_batched(state.models[0], ndim))
            | (
                2
                if (state.models[1].ndim == ndim + 2 and state.models[1].shape[1] > 1)
                else 0
            )
            | (
                4
                if (state.models[2].ndim == ndim + 2 and state.models[2].shape[1] > 1)
                else 0
            )
            | sum(
                (1 << (3 + ax_start + a))
                for a in range(ndim)
                if _is_batched(state.models[3 + a], ndim)
            )
        )
    else:
        bat_mask = _batched_mask(m_nat, ndim)
    src_specs, rec_specs = _state_channels(state, is_fwd=is_fwd, f_idx=f_idx, stg=stg)
    gm, gs, grad_mask = (
        (None, None, 0)
        if is_fwd
        else _pack_indexed_grads(
            state, idx_map, m_nat, bat_mask, slot_range=range(4, 8) if is_sc else None
        )
    )
    return _dispatch_state_call(
        state,
        step,
        step_nt,
        core=DW_CORE_STAGGERED_SCALAR,
        rheology=rheo,
        direction=direction,
        flags=flags,
        state_tensors=st,
        model_tensors=m_nat,
        bat_mask=bat_mask,
        grad_models=gm,
        grad_scratch=gs,
        grad_mask=grad_mask,
        n_work=n_work,
        work_slots=work_slots,
        src_specs=src_specs,
        rec_specs=rec_specs,
        stor_map=stor_map,
        is_mpml=is_mpml,
        n_mech=n_mech_arg,
        ar_is_1d=(
            name == "viscoacoustic" and m_nat[2] is not None and m_nat[2].ndim == 1
        ),
    )


def _pack_core3_state(
    wf: Sequence[torch.Tensor], ndim: int
) -> list[torch.Tensor | None]:
    st: list[torch.Tensor | None] = [None] * 27
    for flat_i, cslot in enumerate(_EL_FLAT_TO_CANON[ndim]):
        st[cslot] = wf[flat_i]
    return st


def _el_stor_map(mgr: StorageManager, ndim: int, offset: int = 0) -> _StorageMapping:
    return [None if idx is None else (mgr, offset + idx) for idx in _EL_STOR_MAP[ndim]]


def _core3_bwd_slots(ndim: int, fused_cuda: bool = False) -> tuple[int, ...]:
    if ndim == 3:
        return (0, 1, 2, 3, 4, 6) if fused_cuda else (0, 1, 2, 3, 4, 5, 6, 7, 8)
    return ((1, 2, 6) if fused_cuda else (1, 2, 6, 8)) if ndim == 2 else (2,)


def _exec_elastic(
    state: BackendState,
    step: int,
    step_nt: int,
    *,
    name: str,
    direction: int,
    is_mpml: bool = False,
    n_mechanisms: int = 1,
    pm_c: Sequence[torch.Tensor] | None = None,
    grad_pm_c: Sequence[torch.Tensor] | None = None,
    grad_pm_tmp: Sequence[torch.Tensor] | None = None,
) -> int:
    ndim, ax_start = state.ndim, 3 - state.ndim
    is_fwd, is_sc = direction == DW_FWD, direction == DW_BWD_SC
    n_wf, n_sh = len(_EL_FLAT_TO_CANON[ndim]), {1: 0, 2: 1, 3: 3}[ndim]
    f_bg, stg_h = [*(ax_start + a for a in range(ndim)), -1], [*([0] * ndim), 1]
    flags = _chunk_flags(is_fwd, step, step_nt, state.nt)
    v_carrier = (
        DW_FLAG_VELOCITY_CARRIER
        if (state.storage_manager.carrier_flags & DW_FLAG_VELOCITY_CARRIER)
        else 0
    )
    fused_cuda_ok = (
        (not is_fwd)
        and state.models[0].is_cuda
        and ndim in (2, 3)
        and pm_c is None
        and not _has_bc(state)
    )
    keep_models: list[torch.Tensor] = []
    transposed_c2: list[tuple[int, torch.Tensor]] = []
    gm: list[torch.Tensor | None] | None = None
    gs: list[torch.Tensor | None] | None = None
    grad_mask, n_mech_arg, ar_is_1d = 0, 0, False

    if name == "elastic":
        st = _pack_core3_state(state.wavefields, ndim)
        f_idx, stg, stor_map = f_bg, stg_h, _el_stor_map(state.storage_manager, ndim)
        n_work = 0 if is_fwd else 9
        work_slots = None if is_fwd else _core3_bwd_slots(ndim, fused_cuda_ok)
        flags |= v_carrier
        if pm_c is not None:
            rheo = DW_RHEO_ELASTIC_PM
            m_nat: list[torch.Tensor | None] = [None] * 15
            for i in range(ndim):
                for j in range(ndim):
                    m_nat[(ax_start + i) * 3 + (ax_start + j)] = pm_c[i * ndim + j]
            if ndim == 3:
                m_nat[9:12] = list(state.models[2:5])
            else:
                m_nat[11] = state.models[2]
            for a in range(ndim):
                m_nat[12 + ax_start + a] = state.models[2 + n_sh + a]
            bat_mask = _batched_mask(m_nat, ndim)
            if not is_fwd and grad_pm_c is not None and grad_pm_tmp is not None:
                gm_pm: list[torch.Tensor | None] = [None] * 15
                gs_pm: list[torch.Tensor | None] = [None] * 15
                for i in range(ndim):
                    for j in range(ndim):
                        s_ij, idx_ij = (ax_start + i) * 3 + (ax_start + j), i * ndim + j
                        gm_pm[s_ij] = grad_pm_c[idx_ij]
                        if (
                            state.models[0].is_cuda
                            and not ((bat_mask >> s_ij) & 1)
                            and state.n_shots > 1
                            and grad_pm_tmp[idx_ij].numel() > 0
                        ):
                            gs_pm[s_ij] = grad_pm_tmp[idx_ij]
                tail = (
                    [(9 + p, 2 + p) for p in range(3)] if ndim == 3 else [(11, 2)]
                ) + [(12 + ax_start + a, 2 + n_sh + a) for a in range(ndim)]
                for c_s, m_i in tail:
                    gm_pm[c_s] = state.grad_models[m_i]
                    gs_pm[c_s] = _grad_scratch(state, m_i, bool((bat_mask >> c_s) & 1))
                gm, gs = gm_pm, gs_pm
                grad_mask = _grad_mask(state, m_nat)
        else:
            rheo, m_nat = (
                DW_RHEO_ELASTIC,
                _pack_indexed(state.models, _EL_MODELS8_MAP[ndim]),
            )
            bat_mask = _batched_mask(m_nat, ndim)
            if not is_fwd:
                gm, gs, grad_mask = _pack_indexed_grads(
                    state, _EL_MODELS8_MAP[ndim], m_nat, bat_mask
                )
    elif name == "elastic_vti":
        rheo, st = DW_RHEO_ELASTIC_VTI, _pack_core3_state(state.wavefields, ndim)
        idx_map: tuple[int | None, ...] = (
            tuple(range(10))
            if ndim == 3
            else (0, None, 1, 2, None, None, 3, None, 4, 5)
        )
        m_nat = _pack_indexed(state.models, idx_map)
        bat_mask = _batched_mask(m_nat, ndim)
        f_idx, stg, stor_map = f_bg, stg_h, _el_stor_map(state.storage_manager, ndim)
        n_work, work_slots = (
            (0, None) if is_fwd else (9, _core3_bwd_slots(ndim, fused_cuda_ok))
        )
        flags |= v_carrier
        if not is_fwd:
            gm, gs, grad_mask = _pack_indexed_grads(state, idx_map, m_nat, bat_mask)
    elif name == "viscoelastic":
        rheo, n_mech_arg, ar_is_1d = (
            DW_RHEO_VISCOELASTIC,
            n_mechanisms,
            n_mechanisms > 1,
        )
        st = [*_pack_core3_state(state.wavefields[:n_wf], ndim), state.wavefields[n_wf]]
        idx_map = (
            tuple(range(18))
            if ndim == 3
            else (
                0,
                1,
                2,
                3,
                4,
                5,
                None,
                None,
                None,
                None,
                None,
                None,
                6,
                7,
                8,
                None,
                9,
                10,
            )
        )
        c2_slots, ar_slots = {1, 4, 7, 10, 13}, {2, 5, 8, 11, 14}
        m_nat = [None] * 18
        bat_mask = 0
        for c_i, m_opt in enumerate(idx_map):
            if m_opt is None:
                continue
            t = state.models[m_opt]
            if c_i in c2_slots and t.ndim == ndim + 2 and t.shape[0] > 1:
                bat_mask |= 1 << c_i
                t_nat = t.transpose(0, 1).contiguous()
                keep_models.append(t_nat)
                m_nat[c_i] = t_nat
            else:
                if (
                    c_i not in c2_slots
                    and not (ar_is_1d and c_i in ar_slots)
                    and _is_batched(t, ndim)
                ):
                    bat_mask |= 1 << c_i
                m_nat[c_i] = t
        f_idx, stg = f_bg, stg_h
        n_r_groups = 6 if ndim == 3 else 4
        stor_map = cast("_StorageMapping", [None] * (9 + n_r_groups * n_mechanisms))
        r_base = 9 if ndim == 3 else 5
        for slot, idx in (
            zip(range(9), range(9), strict=True)
            if ndim == 3
            else ((1, 0), (2, 1), (5, 2), (7, 3), (8, 4))
        ):
            stor_map[slot] = (state.storage_manager, idx)
        for k in range(n_r_groups * n_mechanisms):
            stor_map[9 + k] = (state.storage_manager, r_base + k)
        n_work, work_slots = (0, None) if is_fwd else (9, _core3_bwd_slots(ndim))
        flags |= v_carrier
        if not is_fwd:
            gm_v: list[torch.Tensor | None] = [None] * 18
            gs_v: list[torch.Tensor | None] = [None] * 18
            for c_i, m_opt in enumerate(idx_map):
                if m_opt is None:
                    continue
                g = state.grad_models[m_opt]
                if c_i in c2_slots and bool((bat_mask >> c_i) & 1) and g.numel() > 0:
                    g_nat = torch.zeros(
                        (n_mechanisms, g.shape[0], *state.model_shape),
                        dtype=g.dtype,
                        device=g.device,
                    )
                    transposed_c2.append((m_opt, g_nat))
                    gm_v[c_i] = g_nat
                else:
                    gm_v[c_i] = g
                if not (ar_is_1d and c_i in ar_slots):
                    gs_v[c_i] = _grad_scratch(state, m_opt, bool((bat_mask >> c_i) & 1))
                if state.storage_grad_flag(state.models[m_opt].requires_grad):
                    grad_mask |= 1 << c_i
            gm, gs = gm_v, gs_v
    else:  # elastic_born
        rheo, n_m, per_h = (
            DW_RHEO_ELASTIC_BORN,
            2 + n_sh + ndim,
            {1: 2, 2: 5, 3: 9}[ndim],
        )
        bg_map = _EL_MODELS8_MAP[ndim]
        idx_map = bg_map + tuple(None if i is None else n_m + i for i in bg_map)
        m_nat = _pack_indexed(state.models, idx_map)
        bat_mask = _batched_mask(m_nat, ndim)
        f_sc = [*(27 + ax_start + a for a in range(ndim)), -2]
        if is_sc:
            st, f_idx, stg, n_work = (
                _pack_core3_state(state.wavefields, ndim),
                f_bg,
                stg_h,
                9,
            )
            stor_map = _el_stor_map(state.storage_manager, ndim, 0) + [None] * 9
            work_slots = _core3_bwd_slots(ndim)
        else:
            st = _pack_core3_state(state.wavefields[:n_wf], ndim) + _pack_core3_state(
                state.wavefields[n_wf:], ndim
            )
            f_idx, stg, n_work = f_bg + f_sc, stg_h + stg_h, (9 if is_fwd else 18)
            stor_map = _el_stor_map(state.storage_manager, ndim, 0) + _el_stor_map(
                state.storage_manager, ndim, per_h
            )
            if is_fwd:
                work_slots = (
                    (0, 1, 2, 3, 4, 5, 6, 7, 8)
                    if ndim == 3
                    else ((1, 2, 5, 7, 8) if ndim == 2 else (2, 8))
                )
            else:
                bs = _core3_bwd_slots(ndim)
                work_slots = bs + tuple(9 + s for s in bs)
        if not is_fwd:
            gm, gs, grad_mask = _pack_indexed_grads(
                state,
                idx_map,
                m_nat,
                bat_mask,
                slot_range=range(8, 16) if is_sc else None,
            )

    src_specs, rec_specs = _state_channels(state, is_fwd=is_fwd, f_idx=f_idx, stg=stg)
    rc = _dispatch_state_call(
        state,
        step,
        step_nt,
        core=DW_CORE_ELASTIC,
        rheology=rheo,
        direction=direction,
        flags=flags,
        state_tensors=st,
        model_tensors=m_nat,
        bat_mask=bat_mask,
        grad_models=gm,
        grad_scratch=gs,
        grad_mask=grad_mask,
        n_work=n_work,
        work_slots=work_slots,
        src_specs=src_specs,
        rec_specs=rec_specs,
        stor_map=stor_map,
        is_mpml=is_mpml,
        n_mech=n_mech_arg,
        ar_is_1d=ar_is_1d,
        extra_keep=keep_models,
    )
    if rc == 0 and transposed_c2:
        for m_i, g_nat in transposed_c2:
            state.grad_models[m_i].add_(g_nat.transpose(0, 1))
    return rc


def execute_propagator(
    state: BackendState,
    step: int,
    step_nt: int,
    *,
    direction: int,
    is_mpml: bool = False,
    n_mechanisms: int = 1,
    raw_storage_manager: StorageManager | None = None,
    store_raw_forward: bool = False,
    pm_c: Sequence[torch.Tensor] | None = None,
    grad_pm_c: Sequence[torch.Tensor] | None = None,
    grad_pm_tmp: Sequence[torch.Tensor] | None = None,
) -> int:
    """Unified native dispatch for all 10 propagators across the 3 physics cores."""
    name = state.spec.name
    if name in ("scalar", "scalar_born"):
        return _exec_nodal(
            state,
            step,
            step_nt,
            direction=direction,
            is_born=(name == "scalar_born"),
            raw_storage_manager=raw_storage_manager,
            store_raw_forward=store_raw_forward,
        )
    if name in ("acoustic", "acoustic_born", "viscoacoustic", "acoustic_vti"):
        return _exec_acoustic(
            state,
            step,
            step_nt,
            name=name,
            direction=direction,
            is_mpml=is_mpml,
            n_mechanisms=n_mechanisms,
        )
    if name in ("elastic", "elastic_vti", "viscoelastic", "elastic_born"):
        return _exec_elastic(
            state,
            step,
            step_nt,
            name=name,
            direction=direction,
            is_mpml=is_mpml,
            n_mechanisms=n_mechanisms,
            pm_c=pm_c,
            grad_pm_c=grad_pm_c,
            grad_pm_tmp=grad_pm_tmp,
        )
    raise DeepwaveRuntimeError(f"Unknown propagator for native execution: {name!r}")


def validate_compiled_target(
    spec: Any, ndim: int, accuracy: int, dtype: torch.dtype, device: torch.device
) -> None:
    """Validate that the native C/CUDA engine supports this target."""
    if ndim not in spec.ndims:
        raise DeepwaveValueError(f"{spec.name}: unsupported dimensionality {ndim}")
    if accuracy not in (2, 4, 6, 8):
        raise DeepwaveValueError(
            f"{spec.name}: accuracy must be 2, 4, 6, or 8, got {accuracy}"
        )
    if dtype not in (torch.float32, torch.float64):
        raise DeepwaveTypeError(
            f"{spec.name}: dtype must be float32 or float64, got {dtype}"
        )
    if device.type not in ("cpu", "cuda"):
        raise DeepwaveValueError(
            f"{spec.name}: unsupported device type {device.type!r}"
        )
    if device.type == "cuda" and not cuda_available():
        raise DeepwaveRuntimeError(
            f"Compiled CUDA backend unavailable for {spec.name} "
            "(deepwave_cuda.dwfb not loaded or no CUDA driver)."
        )
