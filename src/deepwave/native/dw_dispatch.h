/* dw_dispatch.h — Portability, ISA multiversioning, FTZ/DAZ guard, and
 * OpenMP row-slice dispatch helpers. */
#ifndef DW_DISPATCH_H
#define DW_DISPATCH_H

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _MSC_VER
#include <intrin.h>
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

#include "dw_abi.h"

#ifdef __CUDACC__
#define DW_HOST_DEVICE __host__ __device__ __forceinline__
#elif defined(_MSC_VER)
#define DW_HOST_DEVICE __forceinline
#else
#define DW_HOST_DEVICE inline __attribute__((always_inline))
#endif

#if defined(__CUDACC__) || defined(_MSC_VER)
#define DW_RESTRICT __restrict
#else
#define DW_RESTRICT __restrict__
#endif

#if defined(DW_X86_MULTIVERSION) && !defined(__CUDACC__)
#ifdef DW_X86_MULTIVERSION_V3
#define DW_TARGET_CLONES \
  __attribute__((target_clones("default,arch=x86-64-v3,avx512f")))
#else
#define DW_TARGET_CLONES __attribute__((target_clones("default,avx2,avx512f")))
#endif
#else
#define DW_TARGET_CLONES
#endif

/* L1d row-tile length for CPU O(D) per-axis PML + fused rheology pipelines.
 * 256 floats = 1 KB, 256 doubles = 2 KB: fits comfortably in 32 KB L1d. */
#define DW_TILE_X 256

/* Scoped per-thread FTZ/DAZ guard on x86 SSE+ (used ONLY on float32 CPU paths
 * to prevent subnormal slowdowns in decaying PML tails without mutating
 * process-wide FP state or affecting float64 precision). Defined out-of-line
 * in dw_engine.cpp with a one-time cached MXCSR mask. */
#ifdef __cplusplus
struct DwScopedFtzDaz {
  unsigned int prev;
  DwScopedFtzDaz() noexcept;
  ~DwScopedFtzDaz() noexcept;
  DwScopedFtzDaz(const DwScopedFtzDaz&) = delete;
  DwScopedFtzDaz& operator=(const DwScopedFtzDaz&) = delete;
  DwScopedFtzDaz(DwScopedFtzDaz&&) = delete;
  DwScopedFtzDaz& operator=(DwScopedFtzDaz&&) = delete;
};

/* Default 1D/2D/3D CUDA block shape for standard stencil kernels. */
static inline void dw_default_gpu_block(int ndim, size_t elem_size,
                                        unsigned* bx, unsigned* by,
                                        unsigned* bz) {
  *bx = (ndim == 1) ? 128u : 32u;
  *by = (ndim == 1) ? 1u : (ndim == 2 ? (elem_size == 8 ? 4u : 8u) : 4u);
  *bz = (ndim == 3) ? (elem_size == 8 ? 1u : 2u) : 1u;
}

/* Clamp CUDA grid dimensions to hardware maxGridSize (y,z <= 65535).
 * For ndim == 1, shots are mapped to gridDim.z (gy = 1) so ALL CUDA kernels
 * need only ONE tight grid-stride loop over z/shot with ZERO outer y-loop
 * register overhead. */
static inline void dw_compute_gpu_grid(int ndim, int64_t nz_b, int64_t ny_b,
                                       int64_t nx_b, int64_t n_shots,
                                       unsigned bx, unsigned by, unsigned bz,
                                       unsigned* gx, unsigned* gy,
                                       unsigned* gz) {
  if (nx_b <= 0 || n_shots <= 0 || (ndim >= 2 && ny_b <= 0) ||
      (ndim >= 3 && nz_b <= 0)) {
    *gx = 0u;
    *gy = 0u;
    *gz = 0u;
    return;
  }
  *gx = (unsigned)((nx_b + bx - 1) / bx);
  if (ndim == 3) {
    int64_t const gy64 = (ny_b + by - 1) / by;
    int64_t const gz64 = (nz_b * n_shots + bz - 1) / bz;
    *gy = (unsigned)(gy64 > 65535 ? 65535 : gy64);
    *gz = (unsigned)(gz64 > 65535 ? 65535 : gz64);
  } else if (ndim == 2) {
    int64_t const gy64 = (ny_b + by - 1) / by;
    *gy = (unsigned)(gy64 > 65535 ? 65535 : gy64);
    *gz = (unsigned)(n_shots > 65535 ? 65535 : n_shots);
  } else {
    *gy = 1u;
    *gz = (unsigned)(n_shots > 65535 ? 65535 : n_shots);
  }
}

/* 2.5D Z-streaming grid: each block owns (32, 8) in XY and streams up to
 * z_chunk planes in Z. */
static inline void dw_compute_gpu_grid_25d(int64_t nz_b, int64_t ny_b,
                                           int64_t nx_b, int64_t n_shots,
                                           int64_t z_chunk, unsigned* gx,
                                           unsigned* gy, unsigned* gz) {
  if (nz_b <= 0 || ny_b <= 0 || nx_b <= 0 || n_shots <= 0 || z_chunk <= 0) {
    *gx = 0u;
    *gy = 0u;
    *gz = 0u;
    return;
  }
  *gx = (unsigned)((nx_b + 31) / 32);
  int64_t const gy64 = (ny_b + 7) / 8;
  *gy = (unsigned)(gy64 > 65535 ? 65535 : gy64);
  int64_t const nz_chunks = (nz_b + z_chunk - 1) / z_chunk;
  int64_t const gz64 = nz_chunks * n_shots;
  *gz = (unsigned)(gz64 > 65535 ? 65535 : gz64);
}

static inline void dw_compute_gpu_grid_box(int64_t nz_b, int64_t ny_b,
                                           int64_t nx_b, int64_t n_shots,
                                           unsigned bx, unsigned by,
                                           unsigned bz, unsigned* gx,
                                           unsigned* gy, unsigned* gz) {
  if (nz_b <= 0 || ny_b <= 0 || nx_b <= 0 || n_shots <= 0) {
    *gx = 0u;
    *gy = 0u;
    *gz = 0u;
    return;
  }
  int64_t const gx64 = (nx_b + bx - 1) / bx;
  int64_t const gy64 = (ny_b + by - 1) / by;
  int64_t const gz64 = (nz_b * n_shots + bz - 1) / bz;
  *gx = (unsigned)gx64;
  *gy = (unsigned)(gy64 > 65535 ? 65535 : gy64);
  *gz = (unsigned)(gz64 > 65535 ? 65535 : gz64);
}

/* Shared CUDA module-name lookup tables across nodal, acoustic, elastic, and
 * constitutive cores (avoids repeating per-driver switch boilerplate). */
static inline const char* dw_core_mod_name(int core, int dtype, int acc) {
  int const di = (dtype == DW_F32) ? 0 : ((dtype == DW_F64) ? 1 : -1);
  int const ai = (acc == 2)   ? 0
                 : (acc == 4) ? 1
                 : (acc == 6) ? 2
                 : (acc == 8) ? 3
                              : -1;
  if (di < 0 || ai < 0) return nullptr;
  static const char* const kNames[3][2][4] = {
      {{"nodal_f32_a2", "nodal_f32_a4", "nodal_f32_a6", "nodal_f32_a8"},
       {"nodal_f64_a2", "nodal_f64_a4", "nodal_f64_a6", "nodal_f64_a8"}},
      {{"acoustic_f32_a2", "acoustic_f32_a4", "acoustic_f32_a6",
        "acoustic_f32_a8"},
       {"acoustic_f64_a2", "acoustic_f64_a4", "acoustic_f64_a6",
        "acoustic_f64_a8"}},
      {{"elastic_f32_a2", "elastic_f32_a4", "elastic_f32_a6", "elastic_f32_a8"},
       {"elastic_f64_a2", "elastic_f64_a4", "elastic_f64_a6",
        "elastic_f64_a8"}},
  };
  int const ci = (core == DW_CORE_SCALAR)             ? 0
                 : (core == DW_CORE_STAGGERED_SCALAR) ? 1
                 : (core == DW_CORE_ELASTIC)          ? 2
                                                      : -1;
  return (ci >= 0) ? kNames[ci][di][ai] : nullptr;
}

static inline const char* dw_const_mod_name(int dtype) {
  return (dtype == DW_F32) ? "constitutive_f32" : "constitutive_f64";
}

/* Token-pasting & symbol-naming helpers for accuracy-specialised CPU TUs. */
#define DW_CAT_I(a, b) a##b
#define DW_CAT(a, b) DW_CAT_I(a, b)
#define DW_ACC_SYM(base, acc, suf) DW_CAT(DW_CAT(base##_a, acc), _##suf)

/* Define multiversioned (serial) f32/f64 CPU row-slice workers plus their
 * `extern "C"` OpenMP row-dispatch entry points for one accuracy-specialised
 * kernel (eliminates ~240 lines of boilerplate across nodal/acoustic/elastic).
 * Must be invoked at file scope (outside any namespace). */
/* NOLINTBEGIN(bugprone-macro-parentheses) */
#define DW_DEFINE_CPU_ROW_KERNEL_ACC(C_BASE, PARAMS_T, ROWS_FN, THRESH)        \
  namespace {                                                                  \
  DW_TARGET_CLONES void DW_CAT(C_BASE, _f32_mv)(const PARAMS_T<float>* p,      \
                                                int64_t sh, int64_t r0,        \
                                                int64_t r1) {                  \
    ROWS_FN<DW_ACC, float>(p, sh, r0, r1);                                     \
  }                                                                            \
  DW_TARGET_CLONES void DW_CAT(C_BASE, _f64_mv)(const PARAMS_T<double>* p,     \
                                                int64_t sh, int64_t r0,        \
                                                int64_t r1) {                  \
    ROWS_FN<DW_ACC, double>(p, sh, r0, r1);                                    \
  }                                                                            \
  } /* namespace */                                                            \
  extern "C" {                                                                 \
  void DW_ACC_SYM(C_BASE, DW_ACC, f32)(const PARAMS_T<float>* p, int64_t sh) { \
    int64_t const n_rows = (p->z1 - p->z0) * (p->y1 - p->y0);                  \
    dw_parallel_rows<float>(n_rows, p->x1 - p->x0, (THRESH),                   \
                            [&](int64_t r0, int64_t r1) {                      \
                              DW_CAT(C_BASE, _f32_mv)(p, sh, r0, r1);          \
                            });                                                \
  }                                                                            \
  void DW_ACC_SYM(C_BASE, DW_ACC, f64)(const PARAMS_T<double>* p,              \
                                       int64_t sh) {                           \
    int64_t const n_rows = (p->z1 - p->z0) * (p->y1 - p->y0);                  \
    dw_parallel_rows<double>(n_rows, p->x1 - p->x0, (THRESH),                  \
                             [&](int64_t r0, int64_t r1) {                     \
                               DW_CAT(C_BASE, _f64_mv)(p, sh, r0, r1);         \
                             });                                               \
  }                                                                            \
  }

/* Define a standard CPU+CUDA accuracy-specialised kernel launcher for drivers.
 */
#define DW_DEFINE_CORE_LAUNCHER(NAME, CORE_TAG, STRUCT_T, CPU_BASE, GPU_F32,   \
                                GPU_F64)                                       \
  template <typename T>                                                        \
  int launch_##NAME(const DwCall* call, const STRUCT_T<T>* P,                  \
                    int64_t shot_idx) {                                        \
    const DwGrid& G = call->grid;                                              \
    if (!G.is_cuda) {                                                          \
      DW_DISPATCH_CPU_ACC(G, CPU_BASE, P, shot_idx);                           \
      return 0;                                                                \
    }                                                                          \
    unsigned bx = 0u, by = 0u, bz = 0u, gx = 0u, gy = 0u, gz = 0u;             \
    dw_default_gpu_block(G.ndim, sizeof(T), &bx, &by, &bz);                    \
    dw_compute_gpu_grid(G.ndim, P->z1 - P->z0, P->y1 - P->y0, P->x1 - P->x0,   \
                        G.n_shots, bx, by, bz, &gx, &gy, &gz);                 \
    STRUCT_T<T> copy = *(P);                                                   \
    const char* fn = (sizeof(T) == 4) ? (GPU_F32) : (GPU_F64);                 \
    return dw_cuda_launch_1(G.device_id,                                       \
                            dw_core_mod_name((CORE_TAG), G.dtype, G.accuracy), \
                            fn, gx, gy, gz, bx, by, bz, G.stream, &copy);      \
  }

/* Define `extern "C"` dtype-dispatched driver entry points. */
#define DW_DEFINE_DTYPE_DISPATCH_1(C_NAME, TYPED_FN)               \
  extern "C" int C_NAME(const DwCall* call) {                      \
    if (!call) return -1;                                          \
    if (call->grid.dtype == DW_F32) return TYPED_FN<float>(call);  \
    if (call->grid.dtype == DW_F64) return TYPED_FN<double>(call); \
    return -1;                                                     \
  }

#define DW_DEFINE_DTYPE_DISPATCH_OP(C_NAME, TYPED_FN)                      \
  extern "C" int C_NAME(const DwCall* call, int is_adj) {                  \
    if (!call) return -1;                                                  \
    if (call->grid.dtype == DW_F32) return TYPED_FN<float>(call, is_adj);  \
    if (call->grid.dtype == DW_F64) return TYPED_FN<double>(call, is_adj); \
    return -1;                                                             \
  }
/* NOLINTEND(bugprone-macro-parentheses) */

/* Shared 1D packed PML collar index calculation (used by acoustic & elastic).
 */
DW_HOST_DEVICE int64_t dw_collar_slab_idx(
    const int64_t lo_end[3], const int64_t hi_beg[3], const int64_t lo_cnt[3],
    const int64_t slab_len[3], int64_t base_off, int ax, int64_t z, int64_t y,
    int64_t x, int64_t ny, int64_t nx, int64_t z0, int64_t y0, int64_t x0) {
  if (ax == 0) {
    int64_t const loc =
        (z < lo_end[0]) ? (z - z0) : (lo_cnt[0] + (z - hi_beg[0]));
    return base_off + (loc * ny + y) * nx + x;
  }
  if (ax == 1) {
    int64_t const loc =
        (y < lo_end[1]) ? (y - y0) : (lo_cnt[1] + (y - hi_beg[1]));
    return base_off + (z * slab_len[1] + loc) * nx + x;
  }
  int64_t const loc =
      (x < lo_end[2]) ? (x - x0) : (lo_cnt[2] + (x - hi_beg[2]));
  return base_off + (z * ny + y) * slab_len[2] + loc;
}

/* Declare all 8 CPU accuracy x dtype entry points for one kernel family. */
#define DW_DECL_CPU_ACC(CPU_BASE, PARAMS_T)                      \
  void CPU_BASE##_a2_f32(const PARAMS_T<float>* p, int64_t sh);  \
  void CPU_BASE##_a4_f32(const PARAMS_T<float>* p, int64_t sh);  \
  void CPU_BASE##_a6_f32(const PARAMS_T<float>* p, int64_t sh);  \
  void CPU_BASE##_a8_f32(const PARAMS_T<float>* p, int64_t sh);  \
  void CPU_BASE##_a2_f64(const PARAMS_T<double>* p, int64_t sh); \
  void CPU_BASE##_a4_f64(const PARAMS_T<double>* p, int64_t sh); \
  void CPU_BASE##_a6_f64(const PARAMS_T<double>* p, int64_t sh); \
  void CPU_BASE##_a8_f64(const PARAMS_T<double>* p, int64_t sh);

/* Dispatch a CPU accuracy-specialised kernel (a2/a4/a6/a8 x f32/f64) inside a
 * templated driver launcher (`T` = float or double). */
#define DW_DISPATCH_CPU_ACC(G, CPU_BASE, P, SHOT_IDX) \
  do {                                                \
    if constexpr (sizeof(T) == 4) {                   \
      switch ((G).accuracy) {                         \
        case 2:                                       \
          CPU_BASE##_a2_f32((P), (SHOT_IDX));         \
          break;                                      \
        case 4:                                       \
          CPU_BASE##_a4_f32((P), (SHOT_IDX));         \
          break;                                      \
        case 6:                                       \
          CPU_BASE##_a6_f32((P), (SHOT_IDX));         \
          break;                                      \
        case 8:                                       \
          CPU_BASE##_a8_f32((P), (SHOT_IDX));         \
          break;                                      \
        default:                                      \
          return -1;                                  \
      }                                               \
    } else {                                          \
      switch ((G).accuracy) {                         \
        case 2:                                       \
          CPU_BASE##_a2_f64((P), (SHOT_IDX));         \
          break;                                      \
        case 4:                                       \
          CPU_BASE##_a4_f64((P), (SHOT_IDX));         \
          break;                                      \
        case 6:                                       \
          CPU_BASE##_a6_f64((P), (SHOT_IDX));         \
          break;                                      \
        case 8:                                       \
          CPU_BASE##_a8_f64((P), (SHOT_IDX));         \
          break;                                      \
        default:                                      \
          return -1;                                  \
      }                                               \
    }                                                 \
  } while (0)

/* Run `fn(r_begin, r_end)` across static per-thread row chunks [0, n_rows).
 *
 * Keeping `#pragma omp parallel` OUTSIDE `DW_TARGET_CLONES` is critical:
 * GCC's OpenMP expansion (`ompexp`) runs before `target_clones` cloning, so
 * any `#pragma omp parallel` inside a cloned function would be outlined into
 * a single baseline-SSE2 `._omp_fn`! Calling a serial `DW_TARGET_CLONES`
 * row-slice worker from inside this helper guarantees true AVX2+FMA / AVX-512
 * code generation on both GCC and Clang. */
template <typename T, typename Fn>
static inline void dw_parallel_rows(int64_t n_rows, int64_t row_len,
                                    int64_t thresh, Fn&& fn) {
  if (n_rows <= 0 || row_len <= 0) return;
#ifdef _OPENMP
  if (omp_in_parallel() || n_rows * row_len < thresh) {
    if constexpr (sizeof(T) == 4) {
      DwScopedFtzDaz ftz_guard;
      fn(0, n_rows);
    } else {
      fn(0, n_rows);
    }
    return;
  }
#pragma omp parallel default(none) shared(fn) firstprivate(n_rows)
  {
    auto run_chunk = [&]() {
      int64_t const tid = omp_get_thread_num();
      int64_t const nt = omp_get_num_threads();
      int64_t const base = n_rows / nt;
      int64_t const rem = n_rows % nt;
      int64_t const r0 = tid * base + (tid < rem ? tid : rem);
      int64_t const r1 = r0 + base + (tid < rem ? 1 : 0);
      if (r0 < r1) fn(r0, r1);
    };
    if constexpr (sizeof(T) == 4) {
      DwScopedFtzDaz ftz_guard;
      run_chunk();
    } else {
      run_chunk();
    }
  }
#else
  (void)thresh;
  if constexpr (sizeof(T) == 4) {
    DwScopedFtzDaz ftz_guard;
    fn(0, n_rows);
  } else {
    fn(0, n_rows);
  }
#endif
}

/* Outer-shot CPU OpenMP thread-local gradient accumulator (zero libstdc++,
 * 100% deterministic reduction across threads in fixed tid order). */
#define DW_MAX_MODEL_SLOTS 32

template <typename T>
struct DwCpuShotGradScratch {
  int n_threads = 0;
  int n_model = 0;
  T* bufs[DW_MAX_MODEL_SLOTS]{};
  int64_t counts[DW_MAX_MODEL_SLOTS]{};

  DwCpuShotGradScratch() noexcept = default;
  DwCpuShotGradScratch(const DwCpuShotGradScratch&) = delete;
  DwCpuShotGradScratch& operator=(const DwCpuShotGradScratch&) = delete;
  DwCpuShotGradScratch(DwCpuShotGradScratch&&) = delete;
  DwCpuShotGradScratch& operator=(DwCpuShotGradScratch&&) = delete;

  ~DwCpuShotGradScratch() noexcept {
    for (int m = 0; m < DW_MAX_MODEL_SLOTS; ++m) {
      if (bufs[m]) {
        free(bufs[m]);
        bufs[m] = nullptr;
      }
    }
  }

  template <typename CountFn>
  int init(const DwCall* call, int nt_use, CountFn&& count_for_model) noexcept {
    n_threads = nt_use;
    n_model =
        call->n_model < DW_MAX_MODEL_SLOTS ? call->n_model : DW_MAX_MODEL_SLOTS;
    if (!call->grad_model || nt_use <= 1) return 0;
    for (int m = 0; m < n_model; ++m) {
      if (!call->grad_model[m]) continue;
      if (((call->model_batched_mask >> m) & 1u) != 0u) continue;
      if (((call->model_grad_mask >> m) & 1u) == 0u) continue;
      int64_t const cnt = count_for_model(m);
      if (cnt <= 0) continue;
      counts[m] = cnt;
      /* NUMA first-touch: allocate raw memory and zero each thread's own slice
       * on its executing NUMA node instead of single-threaded calloc(). */
      size_t const total_bytes = (size_t)nt_use * (size_t)cnt * sizeof(T);
      bufs[m] = (T*)malloc(total_bytes);
      if (!bufs[m]) return -1;
#ifdef _OPENMP
      if (cnt >= 4096 && !omp_in_parallel()) {
        T** const shared_bufs = bufs;
#pragma omp parallel for default(none) schedule(static) num_threads(nt_use) \
    shared(shared_bufs) firstprivate(m, nt_use, cnt)
        for (int t = 0; t < nt_use; ++t) {
          memset(shared_bufs[m] + (size_t)t * (size_t)cnt, 0,
                 (size_t)cnt * sizeof(T));
        }
      } else {
        memset(bufs[m], 0, total_bytes);
      }
#else
      memset(bufs[m], 0, total_bytes);
#endif
    }
    return 0;
  }

  T* grad_ptr(const DwCall* call, int midx, int tid) const noexcept {
    if (!call->grad_model || midx >= call->n_model || !call->grad_model[midx])
      return nullptr;
    if (midx < DW_MAX_MODEL_SLOTS && bufs[midx] && tid >= 0) {
      return bufs[midx] + (int64_t)tid * counts[midx];
    }
    return (T*)call->grad_model[midx];
  }

  void reduce_into(const DwCall* call) const noexcept {
    if (!call->grad_model || n_threads <= 1) return;
    for (int m = 0; m < n_model; ++m) {
      if (!bufs[m] || !call->grad_model[m] || counts[m] <= 0) continue;
      T* dst = (T*)call->grad_model[m];
      int64_t const cnt = counts[m];
      for (int t = 0; t < n_threads; ++t) {
        const T* src = bufs[m] + (int64_t)t * cnt;
        for (int64_t i = 0; i < cnt; ++i) dst[i] += src[i];
      }
    }
  }
};

static inline int dw_choose_cpu_shot_threads(const DwGrid& G,
                                             int64_t shot_numel) noexcept {
#ifdef _OPENMP
  if (G.is_cuda || G.n_shots < 4) return 1;
  int max_t = omp_get_max_threads();
  if (G.n_threads > 0 && G.n_threads < max_t) max_t = G.n_threads;
  if (max_t <= 1) return 1;
  if (G.n_shots >= max_t || shot_numel <= 262144) {
    return (G.n_shots < max_t) ? (int)G.n_shots : max_t;
  }
#else
  (void)G;
  (void)shot_numel;
#endif
  return 1;
}

template <typename Fn>
static inline int dw_run_outer_shots(int n_shot_threads, int64_t n_outer_shots,
                                     Fn&& run_shot) {
#ifdef _OPENMP
  if (n_shot_threads > 1 && n_outer_shots > 1) {
#ifdef _MSC_VER
    long err = 0;
#else
    int err = 0;
#endif
#pragma omp parallel default(none) num_threads(n_shot_threads) \
    shared(err, run_shot) firstprivate(n_outer_shots)
    {
      int const tid = omp_get_thread_num();
      int const nt = omp_get_num_threads();
      int64_t const base = n_outer_shots / nt;
      int64_t const rem = n_outer_shots % nt;
      int64_t const s0 = tid * base + (tid < rem ? tid : rem);
      int64_t const s1 = s0 + base + (tid < rem ? 1 : 0);
      int local_rc = 0;
      for (int64_t sh = s0; sh < s1 && local_rc == 0; ++sh) {
        local_rc = run_shot(sh, tid);
      }
      if (local_rc != 0) {
#ifdef _MSC_VER
        (void)_InterlockedCompareExchange(&err, static_cast<long>(local_rc),
                                          0L);
#else
#pragma omp atomic write
        err = local_rc;
#endif
      }
    }
#ifdef _MSC_VER
    return static_cast<int>(err);
#else
    return err;
#endif
  }
#else
  (void)n_shot_threads;
#endif
  int rc = 0;
  for (int64_t sh = 0; sh < n_outer_shots && rc == 0; ++sh) {
    rc = run_shot(sh, -1);
  }
  return rc;
}
struct DwXSeg {
  int64_t lo[3];
  int64_t hi[3];
  int pml[3];
};

DW_HOST_DEVICE DwXSeg dw_make_xseg(int64_t x0, int64_t x1, int64_t px0,
                                   int64_t px1) {
  int64_t const x_lo = (px0 > x0) ? (px0 < x1 ? px0 : x1) : x0;
  int64_t const x_hi = (px1 > x_lo) ? (px1 < x1 ? px1 : x1) : x_lo;
  return {{x0, x_lo, x_hi}, {x_lo, x_hi, x1}, {1, 0, 1}};
}

/* Resolve destination gradient pointer for model slot `midx` across CPU
 * thread-local scratch, CUDA per-shot scratch, batched models, and 1D CUDA ar
 * direct block-atomic reduction. */
template <typename T>
static inline T* dw_resolve_grad_ptr(const DwCall* call,
                                     const DwCpuShotGradScratch<T>& cpu_gscr,
                                     int midx, int tid, bool direct_cuda_1d_ar,
                                     int* per_shot) noexcept {
  if (!call->grad_model || midx >= call->n_model || !call->grad_model[midx]) {
    *per_shot = 0;
    return nullptr;
  }
  if (direct_cuda_1d_ar) {
    *per_shot = 0;
    return (T*)call->grad_model[midx];
  }
  const DwGrid& G = call->grid;
  int const bat = (int)((call->model_batched_mask >> midx) & 1u);
  int const has_scr =
      (G.is_cuda && !bat && G.n_shots > 1 && call->grad_thread_scratch &&
       call->grad_thread_scratch[midx] != nullptr);
  *per_shot = (bat || has_scr) ? 1 : 0;
  if (has_scr) return (T*)call->grad_thread_scratch[midx];
  return G.is_cuda ? (T*)call->grad_model[midx]
                   : cpu_gscr.grad_ptr(call, midx, tid);
}

/* Compute half-node PML bounds (high side shifted by -1, clamped to lo). */
static inline void dw_compute_pml_half_bounds(const int64_t lo[3],
                                              const int64_t hi[3],
                                              int64_t h_lo[3],
                                              int64_t h_hi[3]) noexcept {
  for (int a = 0; a < 3; ++a) {
    h_lo[a] = lo[a];
    h_hi[a] = (hi[a] - 1 > lo[a]) ? (hi[a] - 1) : lo[a];
  }
}

/* Compute packed 1-D PML collar bounds along one axis [int_lo, int_hi). */
static inline void dw_compute_collar_axis(int64_t pml_lo, int64_t pml_hi,
                                          int64_t int_lo, int64_t int_hi,
                                          int64_t* lo_end_out,
                                          int64_t* hi_beg_out,
                                          int64_t* lo_cnt_out,
                                          int64_t* slab_len_out) noexcept {
  int64_t const lo_c = (pml_lo > int_lo) ? pml_lo : int_lo;
  int64_t const lo_end = (lo_c < int_hi) ? lo_c : int_hi;
  int64_t const hi_c = (pml_hi < int_hi) ? pml_hi : int_hi;
  int64_t const hi_beg = (hi_c > lo_end) ? hi_c : lo_end;
  *lo_end_out = lo_end;
  *hi_beg_out = hi_beg;
  *lo_cnt_out = lo_end - int_lo;
  *slab_len_out = *lo_cnt_out + (int_hi - hi_beg);
}

template <typename RunnerT>
static inline int dw_run_typed_driver(const DwCall* call) {
  const DwGrid& G = call->grid;
  if (G.ndim < 1 || G.ndim > 3) return -1;
  if (G.nt <= 0 || G.n_shots <= 0) return 0;
  if (G.step_ratio <= 0) return -1;
  RunnerT runner(call);
  int rc = runner.setup();
  if (rc == 0) {
    rc = dw_run_outer_shots(runner.n_shot_threads, runner.n_outer_shots,
                            [&](int64_t sh_iter, int tid) -> int {
                              return runner.run_shot(sh_iter, tid);
                            });
  }
  if (rc == 0 && !runner.is_fwd) {
    rc = runner.finalize_bwd();
  }
  return runner.cleanup(rc);
}
#endif

#endif /* DW_DISPATCH_H */
