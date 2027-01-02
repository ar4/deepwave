"""Direct native C/C++ safety tests for stencils, storage limits, and fault handling."""

# ruff: noqa: S603 - compile and execute fixed, locally generated test harnesses
from __future__ import annotations

import ctypes
import math
import os
import platform
import shutil
import subprocess
from decimal import Decimal, localcontext
from pathlib import Path
from typing import Any

import pytest
import torch

_NATIVE_DIR = Path(__file__).resolve().parents[1] / "src" / "deepwave" / "native"

_DW_CUDA_STUBS = r"""
#include <string.h>
#include "dw_cuda_driver.h"

static int g_fail_create = 0;
static int g_fail_memcpy = 0;
static int g_fail_sync = 0;
static int g_fail_event = 0;
static int g_sync_created = 0;
static int g_sync_destroyed = 0;
static int g_dummy_stream = 1;
static int g_dummy_ev[4] = {1, 2, 3, 4};

void dw_test_reset_faults(void) {
  g_fail_create = g_fail_memcpy = g_fail_sync = g_fail_event = 0;
  g_sync_created = g_sync_destroyed = 0;
}
void dw_test_set_faults(int fc, int fm, int fs, int fe) {
  g_fail_create = fc;
  g_fail_memcpy = fm;
  g_fail_sync = fs;
  g_fail_event = fe;
}
int dw_test_sync_balance(void) { return g_sync_created - g_sync_destroyed; }
int dw_test_sync_created(void) { return g_sync_created; }

int dw_cuda_is_available(void) { return 0; }
int dw_cuda_load_bundle(const char* path) { (void)path; return 0; }
int dw_cuda_push_ctx(int d, dw_cucontext* p, int* s) {
  (void)d; if (p) *p = NULL; if (s) *s = 0; return 0;
}
void dw_cuda_pop_ctx(dw_cucontext p, int s) { (void)p; (void)s; }
dw_cufunction dw_cuda_get_fn(int d, const char* m, const char* f) {
  (void)d; (void)m; (void)f; return NULL;
}
int dw_cuda_launch_fn_1(dw_cufunction fn, const char* n, unsigned gx,
                        unsigned gy, unsigned gz, unsigned bx, unsigned by,
                        unsigned bz, dw_custream st, void* p) {
  (void)fn; (void)n; (void)gx; (void)gy; (void)gz;
  (void)bx; (void)by; (void)bz; (void)st; (void)p;
  return 0;
}
int dw_cuda_launch_1(int d, const char* m, const char* f, unsigned gx,
                     unsigned gy, unsigned gz, unsigned bx, unsigned by,
                     unsigned bz, dw_custream st, void* p) {
  (void)d; (void)m; (void)f; (void)gx; (void)gy; (void)gz;
  (void)bx; (void)by; (void)bz; (void)st; (void)p;
  return 0;
}
int dw_cuda_launch_n(int d, const char* m, const char* f, unsigned gx,
                     unsigned gy, unsigned gz, unsigned bx, unsigned by,
                     unsigned bz, dw_custream st, void** a) {
  (void)d; (void)m; (void)f; (void)gx; (void)gy; (void)gz;
  (void)bx; (void)by; (void)bz; (void)st; (void)a;
  return 0;
}
int dw_cuda_memcpy_dtoh_async(void* dst, const void* src, size_t bytes,
                              dw_custream st) {
  (void)st;
  if (g_fail_memcpy) return -1;
  memcpy(dst, src, bytes);
  return 0;
}
int dw_cuda_memcpy_htod_async(void* dst, const void* src, size_t bytes,
                              dw_custream st) {
  (void)st;
  if (g_fail_memcpy) return -1;
  memcpy(dst, src, bytes);
  return 0;
}
int dw_cuda_memcpy_dtod_async(void* dst, const void* src, size_t bytes,
                              dw_custream st) {
  (void)st;
  if (g_fail_memcpy) return -1;
  memcpy(dst, src, bytes);
  return 0;
}
int dw_cuda_memset_d8_async(void* dst, unsigned char val, size_t bytes,
                            dw_custream st) {
  (void)st;
  if (g_fail_memcpy) return -1;
  memset(dst, val, bytes);
  return 0;
}
int dw_cuda_create_storage_sync(int d, dw_custream* out_s,
                                dw_cuevent out_ec[2], dw_cuevent out_es[2]) {
  (void)d;
  if (g_fail_create) return -1;
  ++g_sync_created;
  *out_s = &g_dummy_stream;
  out_ec[0] = &g_dummy_ev[0];
  out_ec[1] = &g_dummy_ev[1];
  out_es[0] = &g_dummy_ev[2];
  out_es[1] = &g_dummy_ev[3];
  return 0;
}
void dw_cuda_destroy_storage_sync(dw_custream s, dw_cuevent ec[2],
                                  dw_cuevent es[2]) {
  (void)s; (void)ec; (void)es;
  ++g_sync_destroyed;
}
int dw_cuda_event_record(dw_cuevent ev, dw_custream st) {
  (void)ev; (void)st; return g_fail_event ? -1 : 0;
}
int dw_cuda_stream_wait_event(dw_custream st, dw_cuevent ev) {
  (void)st; (void)ev; return g_fail_event ? -1 : 0;
}
int dw_cuda_event_synchronize(dw_cuevent ev) {
  (void)ev; return g_fail_sync ? -1 : 0;
}
int dw_cuda_stream_synchronize(dw_custream st) {
  (void)st; return g_fail_sync ? -1 : 0;
}
"""


def _standalone_env() -> dict[str, str]:
    """Strip any ASan preload when executing standalone compiled probes."""
    env = os.environ.copy()
    env.pop("LD_PRELOAD", None)
    return env


# ---------------------------------------------------------------------------
# Stencil fast-math safety (dw_stencils.h::dw::diff2)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module", params=["g++", "clang++"])
def stencil_cxx(request: pytest.FixtureRequest) -> str:
    """Exercise each available C++ compiler independently of the wheel build."""
    compiler = shutil.which(request.param)
    if compiler is None:
        pytest.skip(f"{request.param} is unavailable")
    return compiler


@pytest.fixture(scope="module", params=[2, 4, 6, 8])
def native_stencil(
    request: pytest.FixtureRequest,
    stencil_cxx: str,
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[dict[torch.dtype, tuple[Any, Any]], int]:
    """Compile dw::diff2<Acc, T> under -ffast-math -fno-associative-math."""
    if os.name == "nt":
        pytest.skip("GCC/Clang fast-math stencil harness requires POSIX")
    directory = tmp_path_factory.mktemp("native-stencil")
    acc = int(request.param)
    source = directory / "probe.cpp"
    source.write_text(
        '#include "dw_stencils.h"\n'
        'extern "C" void probe_f32(const float* f, float* out) {\n'
        "  const float rd2 = 0.04f;\n"
        f"  out[0] = dw::diff2<{acc}>(f, 364, 81, rd2);\n"
        f"  out[1] = dw::diff2<{acc}>(f, 364, 9, rd2);\n"
        f"  out[2] = dw::diff2<{acc}>(f, 364, 1, rd2);\n"
        "}\n"
        'extern "C" void probe_f64(const double* f, double* out) {\n'
        "  const double rd2 = 0.04;\n"
        f"  out[0] = dw::diff2<{acc}>(f, 364, 81, rd2);\n"
        f"  out[1] = dw::diff2<{acc}>(f, 364, 9, rd2);\n"
        f"  out[2] = dw::diff2<{acc}>(f, 364, 1, rd2);\n"
        "}\n",
        encoding="utf-8",
    )
    library = directory / f"probe_a{acc}.so"
    subprocess.run(
        [
            stencil_cxx,
            "-std=c++17",
            "-O3",
            "-ffast-math",
            "-fno-associative-math",
            "-Werror",
            "-fPIC",
            "-shared",
            "-I",
            str(_NATIVE_DIR),
            str(source),
            "-o",
            str(library),
        ],
        check=True,
    )
    dll = ctypes.CDLL(str(library))
    funcs: dict[torch.dtype, tuple[Any, Any]] = {}
    for dtype, sym, ctype in (
        (torch.float32, "probe_f32", ctypes.c_float),
        (torch.float64, "probe_f64", ctypes.c_double),
    ):
        fn = getattr(dll, sym)
        fn.argtypes = [ctypes.POINTER(ctype), ctypes.POINTER(ctype)]
        fn.restype = None
        funcs[dtype] = (fn, ctype)
    return funcs, acc


def _eval_stencil(
    native_stencil: tuple[dict[torch.dtype, tuple[Any, Any]], int],
    field: torch.Tensor,
) -> torch.Tensor:
    fn, ctype = native_stencil[0][field.dtype]
    out = (ctype * 3)()
    fn(ctypes.cast(field.data_ptr(), ctypes.POINTER(ctype)), out)
    return torch.tensor(list(out), dtype=field.dtype)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_native_second_derivative_preserves_constants(
    native_stencil: tuple[dict[torch.dtype, tuple[Any, Any]], int],
    dtype: torch.dtype,
) -> None:
    """Zero curvature survives both signs and representable finite limits."""
    for mag in (0.0, 0.1, 1.0, torch.finfo(dtype).tiny, torch.finfo(dtype).max):
        for sign in (-1, 1):
            field = torch.full((9, 9, 9), sign * mag, dtype=dtype)
            assert torch.equal(_eval_stencil(native_stencil, field), torch.zeros(3))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_native_second_derivative_of_quadratic(
    native_stencil: tuple[dict[torch.dtype, tuple[Any, Any]], int],
    dtype: torch.dtype,
) -> None:
    """Check stencil scale and axis strides against exact quadratic calculus."""
    coords = torch.arange(-4, 5, dtype=dtype)
    z, y, x = torch.meshgrid(coords, coords, coords, indexing="ij")
    field = z.square() + 2 * y.square() + 3 * x.square()
    torch.testing.assert_close(
        _eval_stencil(native_stencil, field),
        torch.tensor([0.08, 0.16, 0.24], dtype=dtype),
        rtol=8 * torch.finfo(dtype).eps,
        atol=0,
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("sign", [-1, 1])
def test_native_stencil_avoids_neighbour_sum_overflow(
    native_stencil: tuple[dict[torch.dtype, tuple[Any, Any]], int],
    dtype: torch.dtype,
    sign: int,
) -> None:
    """Finite neighbour differences survive an overflowing neighbour sum."""
    coefficients = {
        2: [1.0],
        4: [4.0 / 3.0, -1.0 / 12.0],
        6: [3.0 / 2.0, -3.0 / 20.0, 1.0 / 90.0],
        8: [8.0 / 5.0, -1.0 / 5.0, 8.0 / 315.0, -1.0 / 560.0],
    }[native_stencil[1]]
    field = torch.full((9, 9, 9), sign * 0.7 * torch.finfo(dtype).max, dtype=dtype)
    field[4, 4, 4] = sign * 0.4 * torch.finfo(dtype).max
    with localcontext() as ctx:
        ctx.prec = 400
        delta = Decimal(field[0, 0, 0].item()) - Decimal(field[4, 4, 4].item())
        weights = [Decimal(torch.tensor(c, dtype=dtype).item()) for c in coefficients]
        expected = float(2 * delta * sum(weights) * Decimal.from_float(0.04))
    torch.testing.assert_close(
        _eval_stencil(native_stencil, field),
        torch.full((3,), expected, dtype=dtype),
        rtol=16 * torch.finfo(dtype).eps,
        atol=0,
    )


# ---------------------------------------------------------------------------
# Native storage compression, 64-bit seek, -mlong-double-64, and fault safety
# ---------------------------------------------------------------------------


def _build_storage_probe_so(
    compiler: str,
    directory: Path,
    extra_flags: list[str] | None = None,
) -> ctypes.CDLL:
    source = directory / "storage_probe.c"
    source.write_text(
        _DW_CUDA_STUBS
        + '\n#include "dw_storage.c"\n'
        + "int dw_test_seek(FILE* fp, int64_t step_idx, int64_t step_bytes) {\n"
        + "  return dw_seek_snap(fp, step_idx, step_bytes);\n"
        + "}\n",
        encoding="utf-8",
    )
    library = directory / "storage_probe.so"
    subprocess.run(
        [
            compiler,
            "-std=gnu11",
            "-O2",
            "-fPIC",
            "-shared",
            *(extra_flags or []),
            "-I",
            str(_NATIVE_DIR),
            str(source),
            "-lm",
            "-o",
            str(library),
        ],
        check=True,
    )
    return ctypes.CDLL(str(library))


@pytest.fixture(scope="module")
def storage_probe_dll(tmp_path_factory: pytest.TempPathFactory) -> ctypes.CDLL:
    """Compile dw_storage.c directly into a standalone probe library."""
    if os.name == "nt":
        pytest.skip("POSIX C probe harness")
    cc = shutil.which("gcc") or shutil.which("clang") or shutil.which("cc")
    if cc is None:
        pytest.skip("no C compiler available")
    return _build_storage_probe_so(cc, tmp_path_factory.mktemp("storage-probe"))


def _check_compression_roundtrip(
    library: ctypes.CDLL,
    ctype: type[ctypes.c_float] | type[ctypes.c_double],
    peak: float,
    shape: tuple[int, ...],
) -> None:
    suffix = "f32" if ctype is ctypes.c_float else "f64"
    ndim = len(shape)
    nz = shape[0] if ndim == 3 else 1
    ny = shape[-2] if ndim >= 2 else 1
    nx = shape[-1]
    n = nz * ny * nx
    nbz = (nz + 7) // 8 if ndim == 3 else 1
    nby = (ny + 7) // 8 if ndim >= 2 else 1
    nbx = (nx + 7) // 8
    blocks = nbz * nby * nbx
    pattern = [peak, -peak, peak / 2.0, -peak / 2.0, 0.0, 0.0, 0.0, 0.0]
    original = (ctype * n)(*(pattern[i % 8] for i in range(n)))
    packed = (ctypes.c_ubyte * (blocks * ctypes.sizeof(ctype) + n))()
    recovered = (ctype * n)()

    compress = getattr(library, f"dw_compress_cpu_{suffix}")
    decompress = getattr(library, f"dw_decompress_cpu_{suffix}")
    argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
    ]
    compress.argtypes = decompress.argtypes = argtypes
    compress.restype = decompress.restype = None
    compress(original, packed, ndim, nz, ny, nx)
    decompress(packed, recovered, ndim, nz, ny, nx)

    actual_peak = max(abs(x) for x in original)
    errors = [abs(a - b) for a, b in zip(original, recovered, strict=True)]
    min_subnormal = 1.4e-45 if ctype is ctypes.c_float else 5e-324
    assert max(errors) <= actual_peak / 254.0 + actual_peak * 1e-6 + 2 * min_subnormal
    assert all(b == 0.0 for a, b in zip(original, recovered, strict=True) if a == 0.0)
    assert all(math.isfinite(b) for b in recovered)


@pytest.mark.parametrize(
    ("ctype", "peak"),
    [
        (ctypes.c_float, 0.0),
        (ctypes.c_float, 1.0),
        (ctypes.c_float, 1e30),
        (ctypes.c_float, 1e-37),
        (ctypes.c_float, 4e-37),
        (ctypes.c_float, 1e-36),
        (ctypes.c_float, 1e-44),
        (ctypes.c_float, float(torch.finfo(torch.float32).max)),
        (ctypes.c_double, 1e-306),
        (ctypes.c_double, 1e300),
        (ctypes.c_double, 1e-320),
        (ctypes.c_double, 1e-322),
        (ctypes.c_double, float(torch.finfo(torch.float64).max)),
    ],
)
@pytest.mark.parametrize("shape", [(8,), (3, 9), (2, 3, 9)])
def test_native_compression_tiny_blocks(
    storage_probe_dll: ctypes.CDLL,
    ctype: type[ctypes.c_float] | type[ctypes.c_double],
    peak: float,
    shape: tuple[int, ...],
) -> None:
    """Quantisation error stays within half a level, including subnormal blocks."""
    _check_compression_roundtrip(storage_probe_dll, ctype, peak, shape)


@pytest.mark.parametrize("compiler", ["gcc", "clang"])
def test_compression_with_64_bit_long_double(compiler: str, tmp_path: Path) -> None:
    """Exercise 64-bit long double hosts (Apple Silicon / Windows) on x86_64."""
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        pytest.skip("-mlong-double-64 regression harness requires Linux x86_64")
    cc = shutil.which(compiler)
    if cc is None:
        pytest.skip(f"{compiler} is unavailable")
    dll = _build_storage_probe_so(cc, tmp_path, extra_flags=["-mlong-double-64"])
    for peak in (
        0.0,
        1e-322,
        1e-320,
        1e-306,
        1.0,
        float(torch.finfo(torch.float64).max),
    ):
        _check_compression_roundtrip(dll, ctypes.c_double, peak, (8,))


def test_storage_seek_beyond_4_gib_and_overflow_rejection(tmp_path: Path) -> None:
    """dw_seek_snap handles >4 GiB 64-bit offsets and rejects overflow/negative."""
    if os.name == "nt":
        pytest.skip("POSIX 64-bit ftello seek harness")
    cc = shutil.which("gcc") or shutil.which("clang") or shutil.which("cc")
    if cc is None:
        pytest.skip("C compiler unavailable")
    source = tmp_path / "seek_check.c"
    source.write_text(
        _DW_CUDA_STUBS
        + '\n#include "dw_storage.c"\n'
        + "int main(void) {\n"
        + "  FILE* fp = tmpfile();\n"
        + "  if (!fp) return 1;\n"
        + "  if (dw_seek_snap(fp, (1LL << 30) + 3, 4)) return 2;\n"
        + "  if (ftello(fp) != (1LL << 32) + 12) return 3;\n"
        + "  if (fputc(0x5a, fp) == EOF) return 4;\n"
        + "  if (dw_seek_snap(fp, (1LL << 30) + 3, 4)) return 5;\n"
        + "  if (fgetc(fp) != 0x5a) return 6;\n"
        + "  if (dw_seek_snap(fp, (1LL << 29) + 5, 4)) return 7;\n"
        + "  if (ftello(fp) != (1LL << 31) + 20) return 8;\n"
        + "  if (!dw_seek_snap(fp, INT64_MAX, 2)) return 9;\n"
        + "  if (!dw_seek_snap(fp, -1, 4)) return 10;\n"
        + "  if (!dw_seek_snap(fp, 0, -1)) return 11;\n"
        + "  if (!dw_seek_snap(NULL, 0, 4)) return 12;\n"
        + "  fclose(fp);\n"
        + "  return 0;\n"
        + "}\n",
        encoding="utf-8",
    )
    exe = tmp_path / "seek_check"
    subprocess.run(
        [
            cc,
            "-std=gnu11",
            "-Wall",
            "-Werror",
            "-I",
            str(_NATIVE_DIR),
            str(source),
            "-lm",
            "-o",
            str(exe),
        ],
        check=True,
    )
    subprocess.run([str(exe)], check=True, env=_standalone_env(), timeout=10)


def test_native_storage_cuda_and_disk_fault_injection(tmp_path: Path) -> None:
    """CUDA API and disk-open faults fail cleanly and close all resources."""
    if os.name == "nt":
        pytest.skip("POSIX fault-injection harness")
    cc = shutil.which("gcc") or shutil.which("clang") or shutil.which("cc")
    if cc is None:
        pytest.skip("C compiler unavailable")
    good_file = tmp_path / "slot0.bin"
    missing_file = tmp_path / "no_such_dir" / "slot1.bin"
    source = tmp_path / "fault_check.c"
    source.write_text(
        _DW_CUDA_STUBS
        + '\n#include "dw_storage.c"\n'
        + "#include <assert.h>\n"
        + "int main(void) {\n"
        + "  float dev_buf[16] = {0};\n"
        + "  float aux_buf[32] = {0};\n"
        + "  DwCall call;\n"
        + "  memset(&call, 0, sizeof(call));\n"
        + "  call.grid.ndim = 1;\n"
        + "  call.grid.dims[0] = 1;\n"
        + "  call.grid.dims[1] = 1;\n"
        + "  call.grid.dims[2] = 8;\n"
        + "  call.grid.n_shots = 1;\n"
        + "  call.grid.dtype = DW_F32;\n"
        + "  call.grid.is_cuda = 1;\n"
        + "  call.storage_mode = DW_STORAGE_DISK;\n"
        + "  call.storage_compression = DW_COMPRESS_NONE;\n"
        + "  const char* fn0[1] = { "
        + f'"{good_file.as_posix()}"'
        + " };\n"
        + "  const char* fn1[1] = { "
        + f'"{missing_file.as_posix()}"'
        + " };\n"
        + "  DwStorageSlot slots[2];\n"
        + "  memset(slots, 0, sizeof(slots));\n"
        + "  slots[0].active = 1;\n"
        + "  slots[0].compress = DW_COMPRESS_NONE;\n"
        + "  slots[0].buf_device = dev_buf;\n"
        + "  slots[0].buf_aux = aux_buf;\n"
        + "  slots[0].filenames = fn0;\n"
        + "  slots[0].shot_bytes_uncomp = 32;\n"
        + "  slots[0].shot_bytes_comp = 32;\n"
        + "  slots[1] = slots[0];\n"
        + "  slots[1].filenames = fn1;\n"
        + "  call.n_storage = 2;\n"
        + "  call.storage = slots;\n"
        + "  /* 1. Slot 1 missing dir must fail and clean up slot 0 + sync. */\n"
        + "  dw_test_reset_faults();\n"
        + "  DwStorageSession sess;\n"
        + "  assert(dw_storage_open(&sess, &call, 1) != 0);\n"
        + "  assert(sess.files == NULL);\n"
        + "  assert(dw_test_sync_created() == 1);\n"
        + "  assert(dw_test_sync_balance() == 0);\n"
        + "  /* 2. Failed CUDA sync creation must fail cleanly with zero balance. */\n"
        + "  dw_test_reset_faults();\n"
        + "  dw_test_set_faults(1, 0, 0, 0);\n"
        + "  call.storage_mode = DW_STORAGE_CPU;\n"
        + "  call.n_storage = 1;\n"
        + "  assert(dw_storage_open(&sess, &call, 1) != 0);\n"
        + "  assert(dw_test_sync_balance() == 0);\n"
        + "  /* 3. Failed async memcpy propagates error; close destroys sync. */\n"
        + "  dw_test_reset_faults();\n"
        + "  assert(dw_storage_open(&sess, &call, 1) == 0);\n"
        + "  dw_test_set_faults(0, 1, 0, 0);\n"
        + "  assert(dw_storage_save_step(&sess, 0, -1, NULL) != 0);\n"
        + "  dw_test_set_faults(0, 0, 0, 0);\n"
        + "  assert(dw_storage_close(&sess, NULL) == 0);\n"
        + "  assert(dw_test_sync_balance() == 0);\n"
        + "  /* 4. Unknown codec value must be rejected, not fall into INT8. */\n"
        + "  dw_test_reset_faults();\n"
        + "  call.grid.is_cuda = 0;\n"
        + "  slots[0].compress = 99;\n"
        + "  assert(dw_storage_open(&sess, &call, 1) != 0);\n"
        + "  return 0;\n"
        + "}\n",
        encoding="utf-8",
    )
    exe = tmp_path / "fault_check"
    subprocess.run(
        [
            cc,
            "-std=gnu11",
            "-O2",
            "-I",
            str(_NATIVE_DIR),
            str(source),
            "-lm",
            "-o",
            str(exe),
        ],
        check=True,
    )
    subprocess.run([str(exe)], check=True, env=_standalone_env(), timeout=10)
