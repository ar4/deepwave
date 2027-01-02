/* dw_cuda_driver.h — Pure C11 CUDA Driver API shim (dlopen libcuda / nvcuda).
 *
 * Zero libcudart dependency, zero __constant__ globals, zero global execution
 * mutex, zero cudaDeviceSynchronize() stalls.
 * Loads named uncompressed fatbins lazily from deepwave_cuda.dwfb.
 */
#ifndef DW_CUDA_DRIVER_H
#define DW_CUDA_DRIVER_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef int dw_curesult;
typedef void* dw_cucontext;
typedef void* dw_cumodule;
typedef void* dw_cufunction;
typedef void* dw_custream;
typedef void* dw_cuevent;

/* Bundle binary header ("DWFB0001") */
#define DW_FATBIN_MAGIC "DWFB0001"

/* Returns 1 if libcuda + fatbin bundle are available and usable, 0 otherwise.
 */
int dw_cuda_is_available(void);

/* Explicitly load a .dwfb fatbin bundle (auto-discovered beside libdeepwave_C
 * if never called explicitly). Returns 0 on success. */
int dw_cuda_load_bundle(const char* path);

/* Bind device_id's primary CUDA context on the calling thread, saving the
 * caller's previous context so dw_cuda_pop_ctx restores it unconditionally. */
int dw_cuda_push_ctx(int device_id, dw_cucontext* prev_out, int* switched_out);
void dw_cuda_pop_ctx(dw_cucontext prev, int switched);

/* Ensure current thread has CUDA context for device_id (if caller hasn't
 * already bound one) and look up a cached CUfunction handle.
 * Lazy-loads the named module ("boundary_f32", "boundary_f64",
 * "constitutive_f32", "nodal_f32_a4", ...) on first use per device. */
dw_cufunction dw_cuda_get_fn(int device_id, const char* mod_name,
                             const char* fn_name);

/* Launch a kernel with a single by-value parameter struct (or multiple args).
 * dw_cuda_launch_fn_1 launches a pre-resolved CUfunction handle directly with
 * zero hash-table lookup or string comparisons inside tight time loops.
 * Returns 0 on success or CUDA error code. */
int dw_cuda_launch_fn_1(dw_cufunction fn, const char* fn_name, unsigned gx,
                        unsigned gy, unsigned gz, unsigned bx, unsigned by,
                        unsigned bz, dw_custream stream, void* param_struct);

int dw_cuda_launch_1(int device_id, const char* mod_name, const char* fn_name,
                     unsigned gx, unsigned gy, unsigned gz, unsigned bx,
                     unsigned by, unsigned bz, dw_custream stream,
                     void* param_struct);

/* Async memory copies & cached per-device storage stream / events. */
int dw_cuda_memcpy_dtoh_async(void* dst_host, const void* src_dev, size_t bytes,
                              dw_custream stream);
int dw_cuda_memcpy_htod_async(void* dst_dev, const void* src_host, size_t bytes,
                              dw_custream stream);
int dw_cuda_memcpy_dtod_async(void* dst_dev, const void* src_dev, size_t bytes,
                              dw_custream stream);
int dw_cuda_memset_d8_async(void* dst_dev, unsigned char val, size_t bytes,
                            dw_custream stream);

/* Per-session non-blocking storage stream and ping-pong sync events for async
 * CPU/disk storage overlap. Never calls cudaDeviceSynchronize()! */
int dw_cuda_create_storage_sync(int device_id, dw_custream* out_storage_stream,
                                dw_cuevent out_ev_compute[2],
                                dw_cuevent out_ev_storage[2]);
void dw_cuda_destroy_storage_sync(dw_custream storage_stream,
                                  dw_cuevent ev_compute[2],
                                  dw_cuevent ev_storage[2]);
int dw_cuda_event_record(dw_cuevent ev, dw_custream stream);
int dw_cuda_stream_wait_event(dw_custream stream, dw_cuevent ev);
int dw_cuda_event_synchronize(dw_cuevent ev);
int dw_cuda_stream_synchronize(dw_custream stream);

#ifdef __cplusplus
}
#endif

#if defined(__cplusplus) && !defined(__CUDACC__)
template <typename T>
static inline dw_cufunction dw_cuda_get_fn_typed(int device_id,
                                                 const char* mod_name,
                                                 const char* fn_f32,
                                                 const char* fn_f64) {
  return dw_cuda_get_fn(device_id, mod_name, sizeof(T) == 4 ? fn_f32 : fn_f64);
}
#endif

#endif /* DW_CUDA_DRIVER_H */
