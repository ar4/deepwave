/* dw_storage.c — Unified CPU & CUDA-Driver snapshot storage + 8-bit
 * quantization with ping-pong async DMA & backward prefetch. */
#ifndef _WIN32
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L /* NOLINT(bugprone-reserved-identifier) */
#endif
#ifndef _FILE_OFFSET_BITS
#define _FILE_OFFSET_BITS 64
#endif
#endif

#include "dw_storage.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
/* clang-format off */
#define DW_OMP_PARALLEL_FOR_BLOCKS \
  _Pragma("omp parallel for default(none) schedule(static) firstprivate(n_blocks, ndim, nz, ny, nx, nby, nbx, max_abs_bytes, comp, input, output) if(n_blocks >= 256 && !omp_in_parallel())")
/* clang-format on */
#else
#define DW_OMP_PARALLEL_FOR_BLOCKS
#endif

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

#include "dw_boundary.h"
#include "dw_codec.h"
#include "dw_cuda_driver.h"

/* --- UTF-8 file open & 64-bit overflow-checked seek ---------------------- */
static FILE* dw_open_utf8(const char* filename, const char* mode) {
  if (!filename || !mode) return NULL;
#ifdef _WIN32
  int path_len =
      MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, filename, -1, NULL, 0);
  int mode_len =
      MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, mode, -1, NULL, 0);
  if (path_len == 0 || mode_len == 0) return NULL;
  wchar_t* path = (wchar_t*)malloc((size_t)path_len * sizeof(wchar_t));
  wchar_t* wmode = (wchar_t*)malloc((size_t)mode_len * sizeof(wchar_t));
  if (!path || !wmode) {
    free(path);
    free(wmode);
    return NULL;
  }
  FILE* fp = NULL;
  if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, filename, -1, path,
                          path_len) != 0 &&
      MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, mode, -1, wmode,
                          mode_len) != 0) {
    fp = _wfopen(path, wmode);
  }
  free(path);
  free(wmode);
  return fp;
#else
  return fopen(filename, mode);
#endif
}

static int dw_seek_snap(FILE* fp, int64_t step_idx, int64_t step_bytes) {
  if (!fp || step_idx < 0 || step_bytes < 0) return 1;
  if (step_bytes != 0 && step_idx > INT64_MAX / step_bytes) return 1;
  int64_t off = step_idx * step_bytes;
#ifdef _WIN32
  return _fseeki64(fp, off, SEEK_SET) != 0;
#else
  if (sizeof(off_t) < sizeof(int64_t)) return 1;
  return fseeko(fp, (off_t)off, SEEK_SET) != 0;
#endif
}

/* --- CPU 8-bit block quantization (OpenMP-parallel, NaN/Inf-safe) -------- */
typedef struct {
  size_t z0, z1, y0, y1, x0, x1;
} DwBlockBounds;

static inline DwBlockBounds dw_block_bounds(int64_t bidx, int ndim, int64_t nz,
                                            int64_t ny, int64_t nx, int64_t nby,
                                            int64_t nbx) {
  int64_t const b_plane = nby * nbx;
  int64_t const bz = bidx / b_plane;
  int64_t const rem = bidx - bz * b_plane;
  int64_t const by = rem / nbx;
  int64_t const bx = rem - by * nbx;
  DwBlockBounds b;
  b.z0 = (size_t)(bz * DW_COMPRESS_BLOCK);
  b.z1 = (ndim >= 3 && b.z0 + DW_COMPRESS_BLOCK < (size_t)nz)
             ? b.z0 + DW_COMPRESS_BLOCK
             : (ndim >= 3 ? (size_t)nz : 1);
  b.y0 = (size_t)(by * DW_COMPRESS_BLOCK);
  b.y1 = (ndim >= 2 && b.y0 + DW_COMPRESS_BLOCK < (size_t)ny)
             ? b.y0 + DW_COMPRESS_BLOCK
             : (ndim >= 2 ? (size_t)ny : 1);
  b.x0 = (size_t)(bx * DW_COMPRESS_BLOCK);
  b.x1 = (b.x0 + DW_COMPRESS_BLOCK < (size_t)nx) ? b.x0 + DW_COMPRESS_BLOCK
                                                 : (size_t)nx;
  return b;
}

#define DEFINE_COMPRESS_CPU(SUFFIX, T)                                       \
  void dw_compress_cpu_##SUFFIX(const T* input, void* output, int ndim,      \
                                int64_t nz, int64_t ny, int64_t nx) {        \
    int64_t const nbx = (nx + DW_COMPRESS_BLOCK - 1) / DW_COMPRESS_BLOCK;    \
    int64_t const nby =                                                      \
        ndim >= 2 ? ((ny + DW_COMPRESS_BLOCK - 1) / DW_COMPRESS_BLOCK) : 1;  \
    int64_t const nbz =                                                      \
        ndim >= 3 ? ((nz + DW_COMPRESS_BLOCK - 1) / DW_COMPRESS_BLOCK) : 1;  \
    int64_t const n_blocks = nbz * nby * nbx;                                \
    uint8_t* const max_abs_bytes = (uint8_t*)output;                         \
    uint8_t* const comp = (uint8_t*)output + (size_t)n_blocks * sizeof(T);   \
    int64_t bidx;                                                            \
    DW_OMP_PARALLEL_FOR_BLOCKS                                               \
    for (bidx = 0; bidx < n_blocks; ++bidx) {                                \
      DwBlockBounds const b =                                                \
          dw_block_bounds(bidx, ndim, nz, ny, nx, nby, nbx);                 \
      T max_abs = 0;                                                         \
      for (size_t z = b.z0; z < b.z1; ++z)                                   \
        for (size_t y = b.y0; y < b.y1; ++y)                                 \
          for (size_t x = b.x0; x < b.x1; ++x) {                             \
            size_t const idx = (z * (size_t)ny + y) * (size_t)nx + x;        \
            T v = input[idx];                                                \
            if (!isfinite(v)) continue;                                      \
            if (v < 0) v = -v;                                               \
            if (v > max_abs) max_abs = v;                                    \
          }                                                                  \
      memcpy(max_abs_bytes + (size_t)bidx * sizeof(T), &max_abs, sizeof(T)); \
      for (size_t z = b.z0; z < b.z1; ++z)                                   \
        for (size_t y = b.y0; y < b.y1; ++y)                                 \
          for (size_t x = b.x0; x < b.x1; ++x) {                             \
            size_t const idx = (z * (size_t)ny + y) * (size_t)nx + x;        \
            comp[idx] = dw_int8_encode_##SUFFIX(input[idx], max_abs);        \
          }                                                                  \
    }                                                                        \
  }                                                                          \
  void dw_decompress_cpu_##SUFFIX(                                           \
      const void* input, T* output /* NOLINT(bugprone-macro-parentheses) */, \
      int ndim, int64_t nz, int64_t ny, int64_t nx) {                        \
    int64_t const nbx = (nx + DW_COMPRESS_BLOCK - 1) / DW_COMPRESS_BLOCK;    \
    int64_t const nby =                                                      \
        ndim >= 2 ? ((ny + DW_COMPRESS_BLOCK - 1) / DW_COMPRESS_BLOCK) : 1;  \
    int64_t const nbz =                                                      \
        ndim >= 3 ? ((nz + DW_COMPRESS_BLOCK - 1) / DW_COMPRESS_BLOCK) : 1;  \
    int64_t const n_blocks = nbz * nby * nbx;                                \
    const uint8_t* const max_abs_bytes = (const uint8_t*)input;              \
    const uint8_t* const comp =                                              \
        (const uint8_t*)input + (size_t)n_blocks * sizeof(T);                \
    int64_t bidx;                                                            \
    DW_OMP_PARALLEL_FOR_BLOCKS                                               \
    for (bidx = 0; bidx < n_blocks; ++bidx) {                                \
      DwBlockBounds const b =                                                \
          dw_block_bounds(bidx, ndim, nz, ny, nx, nby, nbx);                 \
      T max_abs;                                                             \
      memcpy(&max_abs, max_abs_bytes + (size_t)bidx * sizeof(T), sizeof(T)); \
      for (size_t z = b.z0; z < b.z1; ++z)                                   \
        for (size_t y = b.y0; y < b.y1; ++y)                                 \
          for (size_t x = b.x0; x < b.x1; ++x) {                             \
            size_t const idx = (z * (size_t)ny + y) * (size_t)nx + x;        \
            output[idx] = dw_int8_decode_##SUFFIX(comp[idx], max_abs);       \
          }                                                                  \
    }                                                                        \
  }

DEFINE_COMPRESS_CPU(f32, float)
DEFINE_COMPRESS_CPU(f64, double)

/* --- Portable IEEE-754 RNE bfloat16 CPU pack/unpack (via dw_codec.h) ----- */
#ifdef _OPENMP
/* clang-format off */
#define DW_OMP_PARALLEL_FOR_BF16 \
  _Pragma("omp parallel for default(none) schedule(static) firstprivate(in, out, numel) if(numel >= 65536 && !omp_in_parallel())")
/* clang-format on */
#else
#define DW_OMP_PARALLEL_FOR_BF16
#endif

#define DEFINE_BF16_CPU(SUFFIX, T)                                         \
  static void dw_bf16_pack_cpu_##SUFFIX(const T* in, uint16_t* out,        \
                                        int64_t numel) {                   \
    int64_t i;                                                             \
    DW_OMP_PARALLEL_FOR_BF16                                               \
    for (i = 0; i < numel; ++i) out[i] = dw_##SUFFIX##_to_bf16_rne(in[i]); \
  }                                                                        \
  static void dw_bf16_unpack_cpu_##SUFFIX(                                 \
      const uint16_t* in, T* out /* NOLINT(bugprone-macro-parentheses) */, \
      int64_t numel) {                                                     \
    int64_t i;                                                             \
    DW_OMP_PARALLEL_FOR_BF16                                               \
    for (i = 0; i < numel; ++i) out[i] = dw_bf16_to_##SUFFIX(in[i]);       \
  }

DEFINE_BF16_CPU(f32, float)
DEFINE_BF16_CPU(f64, double)

static int encode_slot_cpu(const DwStorageSession* sess,
                           const DwStorageSlot* sl, const void* src,
                           void* dst) {
  if (sl->compress == DW_COMPRESS_BF16) {
    if (sess->dtype == DW_F32)
      dw_bf16_pack_cpu_f32((const float*)src, (uint16_t*)dst,
                           sl->shot_bytes_uncomp / 4);
    else
      dw_bf16_pack_cpu_f64((const double*)src, (uint16_t*)dst,
                           sl->shot_bytes_uncomp / 8);
    return 0;
  }
  if (sl->compress == DW_COMPRESS_INT8) {
    if (sess->dtype == DW_F32)
      dw_compress_cpu_f32((const float*)src, dst, sess->ndim, sess->dims[0],
                          sess->dims[1], sess->dims[2]);
    else
      dw_compress_cpu_f64((const double*)src, dst, sess->ndim, sess->dims[0],
                          sess->dims[1], sess->dims[2]);
    return 0;
  }
  return -1;
}

static int decode_slot_cpu(const DwStorageSession* sess,
                           const DwStorageSlot* sl, const void* src,
                           void* dst) {
  if (sl->compress == DW_COMPRESS_BF16) {
    if (sess->dtype == DW_F32)
      dw_bf16_unpack_cpu_f32((const uint16_t*)src, (float*)dst,
                             sl->shot_bytes_uncomp / 4);
    else
      dw_bf16_unpack_cpu_f64((const uint16_t*)src, (double*)dst,
                             sl->shot_bytes_uncomp / 8);
    return 0;
  }
  if (sl->compress == DW_COMPRESS_INT8) {
    if (sess->dtype == DW_F32)
      dw_decompress_cpu_f32(src, (float*)dst, sess->ndim, sess->dims[0],
                            sess->dims[1], sess->dims[2]);
    else
      dw_decompress_cpu_f64(src, (double*)dst, sess->ndim, sess->dims[0],
                            sess->dims[1], sess->dims[2]);
    return 0;
  }
  return -1;
}

static int launch_cuda_bf16(const DwStorageSession* sess,
                            const DwStorageSlot* sl, const void* in, void* out,
                            int is_unpack, void* stream) {
  int64_t const elem_sz = (sess->dtype == DW_F32) ? 4 : 8;
  int64_t const numel = sess->n_shots * (sl->shot_bytes_uncomp / elem_sz);
  if (numel <= 0) return 0;
  DwBf16Params p;
  p.input = in;
  p.output = out;
  p.numel = numel;
  int64_t const work = (sess->dtype == DW_F32) ? ((numel + 3) / 4) : numel;
  int64_t const gx64 = (work + 255) / 256;
  unsigned const gx = (unsigned)(gx64 > 65535 ? 65535 : gx64);
  const char* mod = (sess->dtype == DW_F32) ? "boundary_f32" : "boundary_f64";
  const char* fn = is_unpack ? ((sess->dtype == DW_F32) ? "dw_bf16_unpack_f32"
                                                        : "dw_bf16_unpack_f64")
                             : ((sess->dtype == DW_F32) ? "dw_bf16_pack_f32"
                                                        : "dw_bf16_pack_f64");
  return dw_cuda_launch_1(sess->device_id, mod, fn, gx, 1u, 1u, 256u, 1u, 1u,
                          stream, &p);
}

static int launch_cuda_compress(const DwStorageSession* sess, const void* in,
                                void* out, int is_decompress, void* stream) {
  int64_t nz = sess->dims[0], ny = sess->dims[1], nx = sess->dims[2];
  int64_t nbx = (nx + DW_COMPRESS_BLOCK - 1) / DW_COMPRESS_BLOCK;
  int64_t nby =
      sess->ndim >= 2 ? (ny + DW_COMPRESS_BLOCK - 1) / DW_COMPRESS_BLOCK : 1;
  int64_t nbz =
      sess->ndim >= 3 ? (nz + DW_COMPRESS_BLOCK - 1) / DW_COMPRESS_BLOCK : 1;
  int64_t n_blocks = nbz * nby * nbx;
  DwCompressParams p;
  p.input = in;
  p.output = out;
  p.nz = nz;
  p.ny = ny;
  p.nx = nx;
  p.nbz = nbz;
  p.nby = nby;
  p.nbx = nbx;
  p.n_blocks_per_shot = n_blocks;
  p.n_shots = sess->n_shots;
  p.ndim = sess->ndim;

  const char* fn =
      is_decompress
          ? ((sess->dtype == DW_F32) ? "dw_decompress_f32"
                                     : "dw_decompress_f64")
          : ((sess->dtype == DW_F32) ? "dw_compress_f32" : "dw_compress_f64");
  unsigned gx = 1u, gy = 1u, gz = 1u, bx = 32u, by = 8u, bz = 1u;
  if (sess->ndim == 1) {
    bx = 256u;
    by = 1u;
    gx = (unsigned)((nx + 255) / 256);
    gy = (unsigned)(sess->n_shots > 65535 ? 65535 : sess->n_shots);
  } else {
    gx = (unsigned)((nx + 31) / 32);
    int64_t const gy64 = is_decompress ? ((ny + 7) / 8) : nby;
    gy = (unsigned)(gy64 > 65535 ? 65535 : gy64);
    int64_t const z_tot = (sess->ndim == 3)
                              ? ((is_decompress ? nz : nbz) * sess->n_shots)
                              : sess->n_shots;
    gz = (unsigned)(z_tot > 65535 ? 65535 : z_tot);
  }
  return dw_cuda_launch_1(
      sess->device_id,
      (sess->dtype == DW_F32) ? "boundary_f32" : "boundary_f64", fn, gx, gy, gz,
      bx, by, bz, stream, &p);
}

static int launch_cuda_slot_codec(const DwStorageSession* sess,
                                  const DwStorageSlot* sl, const void* in,
                                  void* out, int is_decompress, void* stream) {
  if (sl->compress == DW_COMPRESS_BF16)
    return launch_cuda_bf16(sess, sl, in, out, is_decompress, stream);
  if (sl->compress == DW_COMPRESS_INT8)
    return launch_cuda_compress(sess, in, out, is_decompress, stream);
  return -1;
}

static int64_t slot_shot_bytes(const DwStorageSlot* sl) {
  return sl->compress ? sl->shot_bytes_comp : sl->shot_bytes_uncomp;
}

static size_t slot_step_bytes(const DwStorageSession* sess,
                              const DwStorageSlot* sl) {
  return (size_t)sess->n_shots * (size_t)slot_shot_bytes(sl);
}

static void* slot_host_ptr(const DwStorageSession* sess,
                           const DwStorageSlot* sl, int64_t step_idx) {
  if (sess->storage_mode == DW_STORAGE_CPU) {
    return (uint8_t*)sl->buf_aux + (size_t)step_idx * slot_step_bytes(sess, sl);
  }
  return sl->buf_aux;
}

static void* slot_dev_buf(const DwStorageSession* sess, const DwStorageSlot* sl,
                          int p) {
  if (!sess->double_buf || p == 0) return sl->buf_device;
  return (uint8_t*)sl->buf_device +
         (size_t)sess->n_shots * (size_t)sl->shot_bytes_uncomp;
}

static void* slot_comp_buf(const DwStorageSession* sess,
                           const DwStorageSlot* sl, int p) {
  if (!sess->double_buf || p == 0) return sl->buf_pinned;
  return (uint8_t*)sl->buf_pinned +
         (size_t)sess->n_shots * (size_t)sl->shot_bytes_comp;
}

static int queue_cpu_prefetch(DwStorageSession* sess, int64_t step_idx) {
  int const p = (int)(step_idx & 1);
  int any = 0;
  for (int s = 0; s < sess->n_slots; ++s) {
    const DwStorageSlot* sl = &sess->slots[s];
    if (!sl->active) continue;
    size_t const step_bytes = slot_step_bytes(sess, sl);
    const void* src_host = slot_host_ptr(sess, sl, step_idx);
    void* dst_dev =
        sl->compress ? slot_comp_buf(sess, sl, p) : slot_dev_buf(sess, sl, p);
    if (dw_cuda_memcpy_htod_async(dst_dev, src_host, step_bytes,
                                  sess->storage_stream) != 0) {
      if (any) sess->pending_slot[p] = 2;
      return -1;
    }
    any = 1;
  }
  if (!any) return 0;
  if (dw_cuda_event_record(sess->ev_storage[p], sess->storage_stream) != 0) {
    sess->pending_slot[p] = 2;
    return -1;
  }
  sess->pending_slot[p] = 1;
  sess->prefetched_step = step_idx;
  return 0;
}

int dw_storage_open(DwStorageSession* sess, const DwCall* call, int is_write) {
  memset(sess, 0, sizeof(*sess));
  sess->storage_mode = call->storage_mode;
  sess->is_cuda = call->grid.is_cuda;
  sess->device_id = call->grid.device_id;
  sess->ndim = call->grid.ndim;
  sess->dtype = call->grid.dtype;
  sess->dims[0] = call->grid.dims[0];
  sess->dims[1] = call->grid.dims[1];
  sess->dims[2] = call->grid.dims[2];
  sess->n_shots = call->grid.n_shots;
  sess->n_slots = call->n_storage;
  sess->slots = call->storage;
  sess->prefetched_step = -1;
  sess->double_buf = (sess->is_cuda && sess->storage_mode == DW_STORAGE_CPU &&
                      ((call->flags & DW_FLAG_STORAGE_DBL_BUF) != 0));

  if (sess->storage_mode == DW_STORAGE_NONE || sess->n_slots == 0) return 0;

  int64_t const elem_sz = (sess->dtype == DW_F32) ? 4 : 8;
  int64_t const shot_numel = sess->dims[0] * sess->dims[1] * sess->dims[2];
  int64_t const nbx =
      (sess->dims[2] + DW_COMPRESS_BLOCK - 1) / DW_COMPRESS_BLOCK;
  int64_t const nby =
      sess->ndim >= 2
          ? ((sess->dims[1] + DW_COMPRESS_BLOCK - 1) / DW_COMPRESS_BLOCK)
          : 1;
  int64_t const nbz =
      sess->ndim >= 3
          ? ((sess->dims[0] + DW_COMPRESS_BLOCK - 1) / DW_COMPRESS_BLOCK)
          : 1;
  int64_t const n_blocks = nbz * nby * nbx;
  int64_t const min_int8_bytes =
      ((shot_numel + n_blocks * elem_sz + elem_sz - 1) / elem_sz) * elem_sz;

  int any_active = 0;
  for (int s = 0; s < sess->n_slots; ++s) {
    const DwStorageSlot* sl = &sess->slots[s];
    if (!sl->active) continue;
    int32_t const c = sl->compress;
    if (c != DW_COMPRESS_NONE && c != DW_COMPRESS_INT8 &&
        c != DW_COMPRESS_BF16) {
      return -1;
    }
    if (sl->shot_bytes_uncomp < 0 || sl->shot_bytes_comp < 0) return -1;
    if (c == DW_COMPRESS_INT8) {
      if (sl->shot_bytes_uncomp != shot_numel * elem_sz ||
          sl->shot_bytes_comp != min_int8_bytes) {
        return -1;
      }
    } else if (c == DW_COMPRESS_BF16) {
      if ((sl->shot_bytes_uncomp % elem_sz) != 0 ||
          sl->shot_bytes_comp != (sl->shot_bytes_uncomp / elem_sz) * 2) {
        return -1;
      }
    }
    if (sess->n_shots > 0) {
      if (!sl->buf_device) return -1;
      if (sess->storage_mode == DW_STORAGE_DEVICE && c != DW_COMPRESS_NONE &&
          !sl->buf_aux) {
        return -1;
      }
      if (sess->storage_mode == DW_STORAGE_CPU) {
        if (!sl->buf_aux) return -1;
        if (sess->is_cuda && c != DW_COMPRESS_NONE && !sl->buf_pinned) {
          return -1;
        }
      }
      if (sess->storage_mode == DW_STORAGE_DISK) {
        if (!sl->filenames) return -1;
        if ((sess->is_cuda || c != DW_COMPRESS_NONE) && !sl->buf_aux) return -1;
        if (sess->is_cuda && c != DW_COMPRESS_NONE && !sl->buf_pinned) {
          return -1;
        }
      }
    }
    any_active = 1;
  }
  sess->any_active = any_active;
  if (!any_active) return 0;

  if (sess->is_cuda && (sess->storage_mode == DW_STORAGE_CPU ||
                        sess->storage_mode == DW_STORAGE_DISK)) {
    if (dw_cuda_create_storage_sync(sess->device_id, &sess->storage_stream,
                                    sess->ev_compute, sess->ev_storage) != 0) {
      return -1;
    }
  }

  /* Backward double-buffered CPU mode: kick off async H2D prefetch of the
   * first needed step immediately on storage_stream! */
  if (!is_write && sess->double_buf && call->grid.nt > 0 &&
      call->grid.step_ratio > 0) {
    int64_t const sr = call->grid.step_ratio;
    int64_t const min_t = call->grid.start_t - call->grid.nt;
    int64_t const max_t = call->grid.start_t - 1;
    int64_t const min_si = (min_t <= 0) ? 0 : ((min_t + sr - 1) / sr);
    int64_t const max_si = (max_t < 0) ? -1 : (max_t / sr);
    sess->min_step_idx = min_si;
    if (max_si >= min_si) {
      if (dw_cuda_event_record(sess->ev_compute[0], call->grid.stream) != 0 ||
          dw_cuda_stream_wait_event(sess->storage_stream,
                                    sess->ev_compute[0]) != 0 ||
          queue_cpu_prefetch(sess, max_si) != 0) {
        dw_storage_close(sess, call->grid.stream);
        return -1;
      }
    }
  }

  if (sess->storage_mode == DW_STORAGE_DISK) {
    size_t total = (size_t)sess->n_slots * (size_t)sess->n_shots;
    sess->files = (FILE**)calloc(total, sizeof(FILE*));
    if (!sess->files) {
      dw_storage_close(sess, call->grid.stream);
      return -1;
    }
    for (int s = 0; s < sess->n_slots; ++s) {
      if (!sess->slots[s].active) continue;
      if (!sess->slots[s].filenames) {
        dw_storage_close(sess, call->grid.stream);
        return -1;
      }
      for (int64_t sh = 0; sh < sess->n_shots; ++sh) {
        FILE* fp = NULL;
        if (is_write) {
          fp = dw_open_utf8(sess->slots[s].filenames[sh], "r+b");
          if (!fp) fp = dw_open_utf8(sess->slots[s].filenames[sh], "w+b");
        } else {
          fp = dw_open_utf8(sess->slots[s].filenames[sh], "rb");
        }
        if (!fp) {
          dw_storage_close(sess, call->grid.stream);
          return -1;
        }
        sess->files[(size_t)s * (size_t)sess->n_shots + (size_t)sh] = fp;
      }
    }
  }
  return 0;
}

int dw_storage_close(DwStorageSession* sess, void* compute_stream) {
  int err = 0;
  if (sess->is_cuda) {
    for (int p = 0; p < 2; ++p) {
      if (!sess->pending_slot[p]) continue;
      if (sess->pending_slot[p] == 1 && sess->ev_storage[p]) {
        if (dw_cuda_stream_wait_event(compute_stream, sess->ev_storage[p]) != 0)
          err = -1;
        if (sess->storage_mode == DW_STORAGE_DISK ||
            sess->storage_mode == DW_STORAGE_CPU) {
          if (dw_cuda_event_synchronize(sess->ev_storage[p]) != 0) err = -1;
        }
      }
      sess->pending_slot[p] = 0;
    }
    if (sess->storage_stream) {
      /* Always host-sync our private storage_stream before returning so no
       * async H2D/D2H touching pinned host buf_aux remains in flight when the
       * caller frees or reads the host buffer (including double-buffered
       * backward after the final GPU-side stream_wait_event clears
       * pending_slot[p]). */
      if (dw_cuda_stream_synchronize(sess->storage_stream) != 0) err = -1;
    }
    if (sess->pending_host_compute && sess->ev_compute[0]) {
      if (dw_cuda_event_record(sess->ev_compute[0], compute_stream) != 0 ||
          dw_cuda_event_synchronize(sess->ev_compute[0]) != 0)
        err = -1;
      sess->pending_host_compute = 0;
    }
    if (sess->storage_stream || sess->ev_compute[0] || sess->ev_storage[0]) {
      dw_cuda_destroy_storage_sync(sess->storage_stream, sess->ev_compute,
                                   sess->ev_storage);
      sess->storage_stream = NULL;
      sess->ev_compute[0] = sess->ev_compute[1] = NULL;
      sess->ev_storage[0] = sess->ev_storage[1] = NULL;
    }
  }
  if (sess->files) {
    size_t total = (size_t)sess->n_slots * (size_t)sess->n_shots;
    for (size_t i = 0; i < total; ++i) {
      if (sess->files[i]) {
        if (fclose(sess->files[i]) != 0) err = -1;
        sess->files[i] = NULL;
      }
    }
    free((void*)sess->files);
    sess->files = NULL;
  }
  return err;
}

void* dw_storage_step_ptr(const DwStorageSession* sess, int slot_idx,
                          int64_t step_idx) {
  if (slot_idx < 0 || slot_idx >= sess->n_slots) return NULL;
  const DwStorageSlot* sl = &sess->slots[slot_idx];
  if (!sl->active || !sl->buf_device) return NULL;
  if (sess->storage_mode == DW_STORAGE_DEVICE && !sl->compress) {
    size_t stride = (size_t)sess->n_shots * (size_t)sl->shot_bytes_uncomp;
    return (uint8_t*)sl->buf_device + (size_t)step_idx * stride;
  }
  if (sess->double_buf) {
    return slot_dev_buf(sess, sl, (int)(step_idx & 1));
  }
  return sl->buf_device;
}

int dw_storage_begin_save_step(DwStorageSession* sess, int64_t step_idx,
                               void* compute_stream) {
  if (!sess->is_cuda) return 0;
  if (sess->storage_mode == DW_STORAGE_CPU ||
      sess->storage_mode == DW_STORAGE_DISK) {
    int const p = sess->double_buf ? (int)(step_idx & 1) : 0;
    if (sess->pending_slot[p]) {
      if (dw_cuda_stream_wait_event(compute_stream, sess->ev_storage[p]) != 0)
        return -1;
      sess->pending_slot[p] = 0;
    }
  }
  return 0;
}

int dw_storage_save_step(DwStorageSession* sess, int64_t step_idx,
                         int64_t shot_idx, void* compute_stream) {
  if (sess->storage_mode == DW_STORAGE_NONE || !sess->any_active) return 0;

  if (!sess->is_cuda) {
    /* CPU path: shot_idx is the shot currently being processed */
    int64_t sh0 = (shot_idx >= 0) ? shot_idx : 0;
    int64_t sh1 = (shot_idx >= 0) ? (shot_idx + 1) : sess->n_shots;
    for (int s = 0; s < sess->n_slots; ++s) {
      const DwStorageSlot* sl = &sess->slots[s];
      if (!sl->active) continue;
      int64_t const step_bytes = slot_shot_bytes(sl);
      for (int64_t sh = sh0; sh < sh1; ++sh) {
        const void* src_uncomp = (const uint8_t*)sl->buf_device +
                                 (size_t)sh * (size_t)sl->shot_bytes_uncomp;
        if (sess->storage_mode == DW_STORAGE_DEVICE) {
          if (!sl->compress)
            continue; /* already written directly into history */
          void* dst = (uint8_t*)sl->buf_aux +
                      ((size_t)step_idx * (size_t)sess->n_shots + (size_t)sh) *
                          (size_t)sl->shot_bytes_comp;
          if (encode_slot_cpu(sess, sl, src_uncomp, dst) != 0) return -1;
        } else if (sess->storage_mode == DW_STORAGE_CPU) {
          void* dst = (uint8_t*)sl->buf_aux +
                      ((size_t)step_idx * (size_t)sess->n_shots + (size_t)sh) *
                          (size_t)step_bytes;
          if (sl->compress) {
            if (encode_slot_cpu(sess, sl, src_uncomp, dst) != 0) return -1;
          } else {
            memcpy(dst, src_uncomp, (size_t)step_bytes);
          }
        } else if (sess->storage_mode == DW_STORAGE_DISK) {
          const void* to_write = src_uncomp;
          if (sl->compress) {
            void* stage = (uint8_t*)sl->buf_aux +
                          (size_t)sh * (size_t)sl->shot_bytes_comp;
            if (encode_slot_cpu(sess, sl, src_uncomp, stage) != 0) return -1;
            to_write = stage;
          }
          FILE* fp =
              sess->files[(size_t)s * (size_t)sess->n_shots + (size_t)sh];
          if (dw_seek_snap(fp, step_idx, step_bytes) != 0) return -1;
          if (fwrite(to_write, 1, (size_t)step_bytes, fp) != (size_t)step_bytes)
            return -1;
        }
      }
    }
    return 0;
  }

  /* CUDA path (all shots at once) */
  if (sess->storage_mode == DW_STORAGE_DEVICE) {
    for (int s = 0; s < sess->n_slots; ++s) {
      const DwStorageSlot* sl = &sess->slots[s];
      if (!sl->active || !sl->compress) continue;
      void* dst = (uint8_t*)sl->buf_aux + (size_t)step_idx *
                                              (size_t)sess->n_shots *
                                              (size_t)sl->shot_bytes_comp;
      if (launch_cuda_slot_codec(sess, sl, sl->buf_device, dst, 0,
                                 compute_stream) != 0)
        return -1;
    }
    return 0;
  }

  /* CUDA -> CPU or DISK: ping-pong async D2H on storage_stream */
  int const p = sess->double_buf ? (int)(step_idx & 1) : 0;
  if (sess->pending_slot[p]) {
    if (dw_cuda_stream_wait_event(compute_stream, sess->ev_storage[p]) != 0)
      return -1;
    sess->pending_slot[p] = 0;
  }
  for (int s = 0; s < sess->n_slots; ++s) {
    const DwStorageSlot* sl = &sess->slots[s];
    if (!sl->active || !sl->compress) continue;
    if (launch_cuda_slot_codec(sess, sl, slot_dev_buf(sess, sl, p),
                               slot_comp_buf(sess, sl, p), 0,
                               compute_stream) != 0)
      return -1;
  }
  if (dw_cuda_event_record(sess->ev_compute[p], compute_stream) != 0) return -1;
  if (dw_cuda_stream_wait_event(sess->storage_stream, sess->ev_compute[p]) != 0)
    return -1;

  int any_d2h = 0;
  for (int s = 0; s < sess->n_slots; ++s) {
    const DwStorageSlot* sl = &sess->slots[s];
    if (!sl->active) continue;
    size_t const step_bytes = slot_step_bytes(sess, sl);
    const void* src_dev =
        sl->compress ? slot_comp_buf(sess, sl, p) : slot_dev_buf(sess, sl, p);
    void* dst_host = slot_host_ptr(sess, sl, step_idx);
    if (dw_cuda_memcpy_dtoh_async(dst_host, src_dev, step_bytes,
                                  sess->storage_stream) != 0) {
      if (any_d2h) sess->pending_slot[p] = 2;
      return -1;
    }
    any_d2h = 1;
  }
  if (!any_d2h) return 0;
  if (dw_cuda_event_record(sess->ev_storage[p], sess->storage_stream) != 0) {
    sess->pending_slot[p] = 2;
    return -1;
  }
  sess->pending_slot[p] = 1;

  if (sess->storage_mode == DW_STORAGE_DISK) {
    if (dw_cuda_event_synchronize(sess->ev_storage[p]) != 0) return -1;
    sess->pending_slot[p] = 0;
    for (int s = 0; s < sess->n_slots; ++s) {
      const DwStorageSlot* sl = &sess->slots[s];
      if (!sl->active) continue;
      int64_t const sh_bytes = slot_shot_bytes(sl);
      for (int64_t sh = 0; sh < sess->n_shots; ++sh) {
        const void* src =
            (const uint8_t*)sl->buf_aux + (size_t)sh * (size_t)sh_bytes;
        FILE* fp = sess->files[(size_t)s * (size_t)sess->n_shots + (size_t)sh];
        if (dw_seek_snap(fp, step_idx, sh_bytes) != 0) return -1;
        if (fwrite(src, 1, (size_t)sh_bytes, fp) != (size_t)sh_bytes) return -1;
      }
    }
  }
  return 0;
}

int dw_storage_load_step(DwStorageSession* sess, int64_t step_idx,
                         int64_t shot_idx, void* compute_stream) {
  if (sess->storage_mode == DW_STORAGE_NONE || !sess->any_active) return 0;

  if (!sess->is_cuda) {
    int64_t sh0 = (shot_idx >= 0) ? shot_idx : 0;
    int64_t sh1 = (shot_idx >= 0) ? (shot_idx + 1) : sess->n_shots;
    for (int s = 0; s < sess->n_slots; ++s) {
      const DwStorageSlot* sl = &sess->slots[s];
      if (!sl->active) continue;
      int64_t const step_bytes = slot_shot_bytes(sl);
      for (int64_t sh = sh0; sh < sh1; ++sh) {
        void* dst_uncomp = (uint8_t*)sl->buf_device +
                           (size_t)sh * (size_t)sl->shot_bytes_uncomp;
        if (sess->storage_mode == DW_STORAGE_DEVICE) {
          if (!sl->compress) continue;
          const void* src =
              (const uint8_t*)sl->buf_aux +
              ((size_t)step_idx * (size_t)sess->n_shots + (size_t)sh) *
                  (size_t)sl->shot_bytes_comp;
          if (decode_slot_cpu(sess, sl, src, dst_uncomp) != 0) return -1;
        } else if (sess->storage_mode == DW_STORAGE_CPU) {
          const void* src =
              (const uint8_t*)sl->buf_aux +
              ((size_t)step_idx * (size_t)sess->n_shots + (size_t)sh) *
                  (size_t)step_bytes;
          if (sl->compress) {
            if (decode_slot_cpu(sess, sl, src, dst_uncomp) != 0) return -1;
          } else {
            memcpy(dst_uncomp, src, (size_t)step_bytes);
          }
        } else if (sess->storage_mode == DW_STORAGE_DISK) {
          FILE* fp =
              sess->files[(size_t)s * (size_t)sess->n_shots + (size_t)sh];
          if (dw_seek_snap(fp, step_idx, step_bytes) != 0) return -1;
          if (sl->compress) {
            void* stage = (uint8_t*)sl->buf_aux +
                          (size_t)sh * (size_t)sl->shot_bytes_comp;
            if (fread(stage, 1, (size_t)step_bytes, fp) != (size_t)step_bytes)
              return -1;
            if (decode_slot_cpu(sess, sl, stage, dst_uncomp) != 0) return -1;
          } else {
            if (fread(dst_uncomp, 1, (size_t)step_bytes, fp) !=
                (size_t)step_bytes)
              return -1;
          }
        }
      }
    }
    return 0;
  }

  /* CUDA path */
  if (sess->storage_mode == DW_STORAGE_DEVICE) {
    for (int s = 0; s < sess->n_slots; ++s) {
      const DwStorageSlot* sl = &sess->slots[s];
      if (!sl->active || !sl->compress) continue;
      const void* src = (const uint8_t*)sl->buf_aux +
                        (size_t)step_idx * (size_t)sess->n_shots *
                            (size_t)sl->shot_bytes_comp;
      if (launch_cuda_slot_codec(sess, sl, src, sl->buf_device, 1,
                                 compute_stream) != 0)
        return -1;
    }
    return 0;
  }

  if (sess->double_buf) {
    /* Ping-pong async H2D prefetch on storage_stream:
     * 1) Record ev_compute[1-p] BEFORE waiting on ev_storage[p] so
     *    storage_stream knows compute_stream is done with slot (1-p) from
     *    step_idx + 1.
     * 2) Wait on ev_storage[p] (prefetched step_idx), decompress if needed.
     * 3) Prefetch step_idx - 1 into slot (1-p) on storage_stream! */
    int const p = (int)(step_idx & 1);
    int const pn = 1 - p;
    if (step_idx - 1 >= sess->min_step_idx) {
      if (dw_cuda_event_record(sess->ev_compute[pn], compute_stream) != 0)
        return -1;
    }
    if (sess->prefetched_step == step_idx && sess->pending_slot[p]) {
      if (dw_cuda_stream_wait_event(compute_stream, sess->ev_storage[p]) != 0)
        return -1;
      sess->pending_slot[p] = 0;
      sess->prefetched_step = -1;
    } else {
      if (sess->pending_slot[p] == 1) {
        if (dw_cuda_stream_wait_event(compute_stream, sess->ev_storage[p]) != 0)
          return -1;
        sess->pending_slot[p] = 0;
      } else if (sess->pending_slot[p] == 2) {
        if (dw_cuda_stream_synchronize(sess->storage_stream) != 0) return -1;
        sess->pending_slot[p] = 0;
      }
      for (int s = 0; s < sess->n_slots; ++s) {
        const DwStorageSlot* sl = &sess->slots[s];
        if (!sl->active) continue;
        size_t const step_bytes = slot_step_bytes(sess, sl);
        const void* src_host = slot_host_ptr(sess, sl, step_idx);
        void* dst_dev = sl->compress ? slot_comp_buf(sess, sl, p)
                                     : slot_dev_buf(sess, sl, p);
        if (dw_cuda_memcpy_htod_async(dst_dev, src_host, step_bytes,
                                      compute_stream) != 0)
          return -1;
        sess->pending_host_compute = 1;
      }
    }
    for (int s = 0; s < sess->n_slots; ++s) {
      const DwStorageSlot* sl = &sess->slots[s];
      if (!sl->active || !sl->compress) continue;
      if (launch_cuda_slot_codec(sess, sl, slot_comp_buf(sess, sl, p),
                                 slot_dev_buf(sess, sl, p), 1,
                                 compute_stream) != 0)
        return -1;
    }
    if (step_idx - 1 >= sess->min_step_idx) {
      if (dw_cuda_stream_wait_event(sess->storage_stream,
                                    sess->ev_compute[pn]) != 0)
        return -1;
      if (queue_cpu_prefetch(sess, step_idx - 1) != 0) return -1;
    }
    return 0;
  }

  if (sess->storage_mode == DW_STORAGE_DISK) {
    if (sess->pending_slot[0]) {
      if (dw_cuda_event_synchronize(sess->ev_storage[0]) != 0) return -1;
      sess->pending_slot[0] = 0;
    }
    for (int s = 0; s < sess->n_slots; ++s) {
      const DwStorageSlot* sl = &sess->slots[s];
      if (!sl->active) continue;
      int64_t const sh_bytes = slot_shot_bytes(sl);
      for (int64_t sh = 0; sh < sess->n_shots; ++sh) {
        void* dst = (uint8_t*)sl->buf_aux + (size_t)sh * (size_t)sh_bytes;
        FILE* fp = sess->files[(size_t)s * (size_t)sess->n_shots + (size_t)sh];
        if (dw_seek_snap(fp, step_idx, sh_bytes) != 0) return -1;
        if (fread(dst, 1, (size_t)sh_bytes, fp) != (size_t)sh_bytes) return -1;
      }
    }
  }

  /* H2D copy directly onto compute_stream (single-buffered CPU / DISK) */
  int any_h2d = 0;
  for (int s = 0; s < sess->n_slots; ++s) {
    const DwStorageSlot* sl = &sess->slots[s];
    if (!sl->active) continue;
    size_t const step_bytes = slot_step_bytes(sess, sl);
    const void* src_host = slot_host_ptr(sess, sl, step_idx);
    void* dst_dev = sl->compress ? sl->buf_pinned : sl->buf_device;
    if (dw_cuda_memcpy_htod_async(dst_dev, src_host, step_bytes,
                                  compute_stream) != 0)
      return -1;
    any_h2d = 1;
    sess->pending_host_compute = 1;
  }
  if (any_h2d && sess->storage_mode == DW_STORAGE_DISK) {
    /* DISK reuses single-step host staging buf_aux on next load_step. */
    if (dw_cuda_event_record(sess->ev_storage[0], compute_stream) != 0)
      return -1;
    sess->pending_slot[0] = 1;
    sess->pending_host_compute = 0;
  }

  for (int s = 0; s < sess->n_slots; ++s) {
    const DwStorageSlot* sl = &sess->slots[s];
    if (!sl->active || !sl->compress) continue;
    if (launch_cuda_slot_codec(sess, sl, sl->buf_pinned, sl->buf_device, 1,
                               compute_stream) != 0)
      return -1;
  }
  return 0;
}
