/* dw_storage.h — Unified CPU + CUDA Driver-API snapshot storage & 8-bit
 * compression.
 *
 * Replaces all per-propagator storage macros, storage_utils.{c,cu,h}, and
 * simple_compress.{c,cu,h} with one accuracy-independent C module.
 */
#ifndef DW_STORAGE_H
#define DW_STORAGE_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#include "dw_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

#define DW_COMPRESS_BLOCK 8

/* Runtime handle for open disk files and CUDA storage synchronisation across a
 * chunk execution. */
typedef struct DwStorageSession {
  int storage_mode;
  int is_cuda;
  int device_id;
  int ndim;
  int dtype;
  int64_t dims[3];
  int64_t n_shots;
  int n_slots;
  int any_active;
  const DwStorageSlot* slots;
  FILE** files; /* [n_slots * n_shots] when mode == DW_STORAGE_DISK */
  void* storage_stream;
  void* ev_compute[2];
  void* ev_storage[2];
  int pending_slot[2]; /* 0=idle, 1=event recorded, 2=partial error -> stream
                          sync */
  int pending_host_compute;
  int double_buf;
  int64_t min_step_idx;
  int64_t prefetched_step;
} DwStorageSession;

int dw_storage_open(DwStorageSession* sess, const DwCall* call, int is_write);
int dw_storage_close(DwStorageSession* sess, void* compute_stream);

/* Compute pointer to the device working buffer for slot `s` at `step_idx`
 * (step_idx = t / step_ratio).
 * For DEVICE uncompressed: returns the direct slice in full history (zero
 * copy). For CPU double-buffered on CUDA: returns ping-pong slot (step_idx &
 * 1). For DEVICE compressed / DISK / single-buffered CPU: returns the 1-step
 * buffer.
 */
void* dw_storage_step_ptr(const DwStorageSession* sess, int slot_idx,
                          int64_t step_idx);

/* Ensure prior async D2H copy for this ping-pong slot finishes before compute
 * overwrites staging buf. */
int dw_storage_begin_save_step(DwStorageSession* sess, int64_t step_idx,
                               void* compute_stream);

/* Save all active slots produced at `step_idx` (after forward kernels finish on
 * compute_stream). On CPU, called per shot (`shot_idx >= 0`) or all shots
 * (`shot_idx == -1`). */
int dw_storage_save_step(DwStorageSession* sess, int64_t step_idx,
                         int64_t shot_idx, void* compute_stream);

/* Load all active slots needed for `step_idx` (before backward kernels run on
 * compute_stream). */
int dw_storage_load_step(DwStorageSession* sess, int64_t step_idx,
                         int64_t shot_idx, void* compute_stream);

/* CPU 8-bit block codec helpers. Kept with external linkage for standalone
 * unit tests in tests/test_native_safety.py; libdeepwave_C.so hides all
 * non-ABI symbols via its linker version script. */
void dw_compress_cpu_f32(const float* input, void* output, int ndim, int64_t nz,
                         int64_t ny, int64_t nx);
void dw_decompress_cpu_f32(const void* input, float* output, int ndim,
                           int64_t nz, int64_t ny, int64_t nx);
void dw_compress_cpu_f64(const double* input, void* output, int ndim,
                         int64_t nz, int64_t ny, int64_t nx);
void dw_decompress_cpu_f64(const void* input, double* output, int ndim,
                           int64_t nz, int64_t ny, int64_t nx);

#ifdef __cplusplus
}
#endif

#endif /* DW_STORAGE_H */
