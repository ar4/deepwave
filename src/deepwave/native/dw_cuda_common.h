/* dw_cuda_common.h — Shared CUDA device helpers across all .cu modules.
 *
 * Centralises compute_50-safe double atomicAdd, per-shot/atomic gradient
 * accumulation, small compile-time pointer selectors, and grid-stride N-D
 * loop scaffolding without inflating uncompressed fatbin sizes.
 */
#ifndef DW_CUDA_COMMON_H
#define DW_CUDA_COMMON_H

#include <stdint.h>

/* Portable atomicAdd for both float and double (compute_50 safe!) */
__device__ __forceinline__ void dw_atomic_add(float* addr, float val) {
  atomicAdd(addr, val);
}

__device__ __forceinline__ void dw_atomic_add(double* addr, double val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 600
  atomicAdd(addr, val);
#else
  // cppcheck-suppress invalidPointerCast
  unsigned long long* addr_ull = reinterpret_cast<unsigned long long*>(addr);
  unsigned long long old = *addr_ull;
  unsigned long long assumed = 0ULL;
  do {
    assumed = old;
    old = atomicCAS(
        addr_ull, assumed,
        static_cast<unsigned long long>(__double_as_longlong(
            val + __longlong_as_double(static_cast<long long>(assumed)))));
  } while (assumed != old);
#endif
}

template <typename T>
__device__ __forceinline__ void dw_acc_grad(T* dst, int64_t i, int64_t j,
                                            int32_t per_shot, int64_t n_shots,
                                            T val) {
  if (per_shot || n_shots == 1)
    dst[per_shot ? i : j] += val;
  else
    dw_atomic_add(dst + j, val);
}

__device__ __forceinline__ int64_t dw_min2(int64_t a, int64_t b) {
  return a < b ? a : b;
}

__device__ __forceinline__ int64_t dw_max2(int64_t a, int64_t b) {
  return a > b ? a : b;
}

__device__ __forceinline__ int64_t dw_pick3_i64(int d, int64_t a, int64_t b,
                                                int64_t c) {
  return (d == 0) ? a : ((d == 1) ? b : c);
}

template <typename PtrT>
__device__ __forceinline__ PtrT dw_pick8_ptr(int l, PtrT const p[8]) {
  switch (l) {
    case 0:
      return p[0];
    case 1:
      return p[1];
    case 2:
      return p[2];
    case 3:
      return p[3];
    case 4:
      return p[4];
    case 5:
      return p[5];
    case 6:
      return p[6];
    default:
      return p[7];
  }
}

/* Full grid-stride Y and Z decode (safe for ny > 65535 and arbitrary shots). */
#define DW_GPU_LOOP_BEGIN(ONLY2D)                                           \
  int64_t const x = (int64_t)blockIdx.x * blockDim.x + threadIdx.x + P.x0;  \
  if (x >= P.x1) return;                                                    \
  int64_t const y_init =                                                    \
      ((ONLY2D) || P.ndim >= 2)                                             \
          ? ((int64_t)blockIdx.y * blockDim.y + threadIdx.y + P.y0)         \
          : 0;                                                              \
  int64_t const y_step =                                                    \
      ((ONLY2D) || P.ndim >= 2) ? ((int64_t)gridDim.y * blockDim.y) : 1;    \
  int64_t const y_lim = ((ONLY2D) || P.ndim >= 2) ? P.y1 : 1;               \
  int64_t const z_init = (int64_t)blockIdx.z * blockDim.z + threadIdx.z;    \
  int64_t const z_step = (int64_t)gridDim.z * blockDim.z;                   \
  int64_t const z_lim =                                                     \
      (ONLY2D) ? P.n_shots                                                  \
               : ((P.ndim == 3) ? ((P.z1 - P.z0) * P.n_shots) : P.n_shots); \
  for (int64_t y = y_init; y < y_lim; y += y_step) {                        \
    for (int64_t z_all = z_init; z_all < z_lim; z_all += z_step) {          \
      int64_t z = 0, shot = 0;                                              \
      if constexpr (ONLY2D) {                                               \
        shot = z_all;                                                       \
      } else if (P.ndim == 3) {                                             \
        int64_t const nz_box = P.z1 - P.z0;                                 \
        if (P.n_shots == 1) {                                               \
          shot = 0;                                                         \
          z = z_all + P.z0;                                                 \
        } else {                                                            \
          shot = z_all / nz_box;                                            \
          z = z_all - shot * nz_box + P.z0;                                 \
        }                                                                   \
      } else {                                                              \
        shot = z_all;                                                       \
      }

#define DW_GPU_LOOP_2D_BEGIN                                               \
  int64_t const x = (int64_t)blockIdx.x * blockDim.x + threadIdx.x + P.x0; \
  if (x >= P.x1) return;                                                   \
  int64_t const y_init =                                                   \
      (int64_t)blockIdx.y * blockDim.y + threadIdx.y + P.y0;               \
  int64_t const y_step = (int64_t)gridDim.y * blockDim.y;                  \
  int64_t const s_init = (int64_t)blockIdx.z * blockDim.z + threadIdx.z;   \
  int64_t const s_step = (int64_t)gridDim.z * blockDim.z;                  \
  for (int64_t y = y_init; y < P.y1; y += y_step) {                        \
    for (int64_t shot = s_init; shot < P.n_shots; shot += s_step) {
#define DW_GPU_LOOP_END \
  }                     \
  }

#endif /* DW_CUDA_COMMON_H */
