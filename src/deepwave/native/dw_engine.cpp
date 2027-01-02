/* dw_engine.cpp — Top-level C ABI entry points, strict input validation,
 * FTZ/DAZ guard, and dispatch to nodal / acoustic / elastic / boundary cores.
 */
#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "dw_abi.h"
#include "dw_acoustic.h"
#include "dw_boundary.h"
#include "dw_cuda_driver.h"
#include "dw_dispatch.h"
#include "dw_elastic.h"
#include "dw_nodal.h"

/* Compile-time ABI layout sanity assertions */
static_assert(sizeof(int32_t) == 4 && sizeof(int64_t) == 8,
              "Fixed-width integer size mismatch");
static_assert(offsetof(DwCall, abi_version) == 0,
              "DwCall.abi_version must stay at offset 0");

#if (defined(__x86_64__) || defined(_M_X64) || defined(__SSE__) || \
     (defined(_M_IX86_FP) && _M_IX86_FP >= 1)) &&                  \
    defined(DW_ENABLE_FTZ_DAZ) && !defined(__CUDACC__)
#include <pmmintrin.h>
#include <xmmintrin.h>
#ifdef _MSC_VER
#include <intrin.h>
#endif

namespace {

unsigned int dw_supported_mxcsr_mask() {
#ifdef _MSC_VER
  __declspec(align(16)) unsigned char state[512] = {0};
  _fxsave(state);
#else
  unsigned char state[512] __attribute__((aligned(16))) = {0};
  __asm__ volatile("fxsave %0" : "=m"(state));
#endif
  unsigned int mask = 0;
  memcpy(&mask, state + 28, sizeof(mask));
  return mask;
}

unsigned int dw_cached_mxcsr_mask() {
#ifdef _MSC_VER
  static volatile long cached = 0;
  long const v = cached;
  if (v == 0) {
    unsigned int const raw = dw_supported_mxcsr_mask();
    unsigned int const m = raw == 0u ? 0xFFBFu : raw;
    _InterlockedExchange(&cached, (long)m);
    return m;
  }
  return (unsigned int)v;
#else
  static unsigned int cached = 0u;
  unsigned int m = __atomic_load_n(&cached, __ATOMIC_RELAXED);
  if (m == 0u) {
    unsigned int const raw = dw_supported_mxcsr_mask();
    m = raw == 0u ? 0xFFBFu : raw;
    __atomic_store_n(&cached, m, __ATOMIC_RELAXED);
  }
  return m;
#endif
}

} /* namespace */

DwScopedFtzDaz::DwScopedFtzDaz() noexcept : prev(_mm_getcsr()) {
  unsigned int const mask = dw_cached_mxcsr_mask();
  _mm_setcsr((prev | _MM_FLUSH_ZERO_ON | _MM_DENORMALS_ZERO_ON) & mask);
}
DwScopedFtzDaz::~DwScopedFtzDaz() noexcept { _mm_setcsr(prev); }
#else
DwScopedFtzDaz::DwScopedFtzDaz() noexcept : prev(0u) {}
DwScopedFtzDaz::~DwScopedFtzDaz() noexcept {}
#endif

namespace {

struct DwCudaCtxGuard {
  dw_cucontext prev = nullptr;
  int switched = 0;
  int err = 0;
  explicit DwCudaCtxGuard(const DwGrid& G) {
    if (G.is_cuda) {
      err = dw_cuda_push_ctx(G.device_id, &prev, &switched);
    }
  }
  DwCudaCtxGuard(const DwCudaCtxGuard&) = delete;
  DwCudaCtxGuard& operator=(const DwCudaCtxGuard&) = delete;
  DwCudaCtxGuard(DwCudaCtxGuard&&) = delete;
  DwCudaCtxGuard& operator=(DwCudaCtxGuard&&) = delete;
  ~DwCudaCtxGuard() {
    if (switched) dw_cuda_pop_ctx(prev, switched);
  }
};

struct DwOmpThreadsGuard {
  int prev_threads = 0;
  explicit DwOmpThreadsGuard(const DwGrid& G) noexcept {
#ifdef _OPENMP
    if (!G.is_cuda && G.n_threads > 0) {
      prev_threads = omp_get_max_threads();
      omp_set_num_threads(G.n_threads);
    }
#else
    (void)G;
#endif
  }
  DwOmpThreadsGuard(const DwOmpThreadsGuard&) = delete;
  DwOmpThreadsGuard& operator=(const DwOmpThreadsGuard&) = delete;
  DwOmpThreadsGuard(DwOmpThreadsGuard&&) = delete;
  DwOmpThreadsGuard& operator=(DwOmpThreadsGuard&&) = delete;
  ~DwOmpThreadsGuard() noexcept {
#ifdef _OPENMP
    if (prev_threads > 0) omp_set_num_threads(prev_threads);
#endif
  }
};

int validate_grid_slabs(const DwGrid& G, int core, int check_pml) {
  int64_t const P = G.accuracy / 2;
  int const ax_start = 3 - G.ndim;
  for (int a = 0; a < ax_start; ++a) {
    if (G.slab_shift[a] != 0) return -1;
    if (G.slab_len[a] != 0 && G.slab_len[a] != G.dims[a]) return -1;
  }
  for (int a = ax_start; a < 3; ++a) {
    if (G.slab_shift[a] < 0 || G.slab_shift[a] >= G.dims[a]) return -1;
    if (G.slab_shift[a] > 0) {
      if (G.is_mpml != 0) return -1;
      if (G.slab_len[a] != G.dims[a] - G.slab_shift[a]) return -1;
      if (G.slab_hi_beg[a] < G.slab_shift[a] || G.slab_hi_beg[a] > G.dims[a])
        return -1;
      if (check_pml) {
        int64_t const lo_bound = G.slab_hi_beg[a] - G.slab_shift[a];
        if (core == DW_CORE_SCALAR) {
          if (G.pml_lo[a] > G.pml_b_lo[a] || G.pml_b_hi[a] > G.pml_hi[a])
            return -1;
          if (lo_bound < G.pml_b_lo[a] + 2 * P ||
              G.slab_hi_beg[a] > G.pml_b_hi[a])
            return -1;
        } else if (core == DW_CORE_STAGGERED_SCALAR) {
          if (G.pml_lo[a] > G.pml_b_lo[a] || G.pml_b_hi[a] > G.pml_hi[a])
            return -1;
          int64_t const hi_lim = (G.pml_b_hi[a] > G.pml_b_lo[a])
                                     ? (G.pml_b_hi[a] - 1)
                                     : G.pml_b_lo[a];
          if (lo_bound < G.pml_b_lo[a] + 2 * P || G.slab_hi_beg[a] > hi_lim)
            return -1;
        } else if (core == DW_CORE_ELASTIC) {
          int64_t const hi_lim =
              (G.pml_hi[a] > G.pml_lo[a]) ? (G.pml_hi[a] - 1) : G.pml_lo[a];
          if (lo_bound < G.pml_lo[a] || G.slab_hi_beg[a] > hi_lim) return -1;
        } else {
          if (lo_bound < G.pml_lo[a] || G.slab_hi_beg[a] > G.pml_hi[a])
            return -1;
        }
      }
    } else if (G.slab_len[a] != 0 && G.slab_len[a] != G.dims[a]) {
      return -1;
    }
  }
  return 0;
}

int mul_overflow_i64(int64_t a, int64_t b, int64_t* out) {
  if (a < 0 || b < 0) return 1;
  if (a > 0 && b > INT64_MAX / a) return 1;
  *out = a * b;
  return 0;
}

int validate_grid_dims_overflow(const DwGrid& G) {
  int64_t xy = 0;
  int64_t shot_numel = 0;
  int64_t total_numel = 0;
  int64_t total_bytes = 0;
  int64_t const elem_sz = (G.dtype == DW_F32) ? 4 : 8;
  if (mul_overflow_i64(G.dims[1], G.dims[2], &xy)) return -1;
  if (mul_overflow_i64(G.dims[0], xy, &shot_numel)) return -1;
  if (mul_overflow_i64(shot_numel, G.n_shots, &total_numel)) return -1;
  if (mul_overflow_i64(total_numel, elem_sz, &total_bytes)) return -1;
  if (G.n_mech > 0) {
    int64_t mech_bytes = 0;
    if (mul_overflow_i64(total_bytes, G.n_mech, &mech_bytes)) return -1;
  }
  return 0;
}

int validate_grid_axes(const DwGrid& G, int check_stencil, int check_pml,
                       int check_bc_codes, int check_bc_min_width) {
  int64_t const P = G.accuracy / 2;
  int const ax_start = 3 - G.ndim;
  for (int a = 0; a < ax_start; ++a) {
    if (G.dims[a] != 1) return -1;
  }
  if (check_bc_codes) {
    int any_non_pml = 0;
    for (int i = 0; i < 6; ++i) {
      if (G.bc[i] != DW_BC_PML && G.bc[i] != DW_BC_FREE &&
          G.bc[i] != DW_BC_RIGID && G.bc[i] != DW_BC_PERIODIC)
        return -1;
      if (G.bc[i] != DW_BC_PML) any_non_pml = 1;
    }
    if (check_bc_min_width && !G.has_bc && any_non_pml) return -1;
  }
  for (int a = ax_start; a < 3; ++a) {
    if (G.dims[a] <= 0) return -1;
    if (check_stencil) {
      if (G.accuracy != 2 && G.accuracy != 4 && G.accuracy != 6 &&
          G.accuracy != 8)
        return -1;
      if (G.dims[a] <= 2 * P) return -1;
      if (check_pml) {
        if (G.pml_lo[a] < 0 || G.pml_hi[a] > G.dims[a] ||
            G.pml_lo[a] > G.pml_hi[a])
          return -1;
        if (G.pml_b_lo[a] < 0 || G.pml_b_hi[a] > G.dims[a] ||
            G.pml_b_lo[a] > G.pml_b_hi[a])
          return -1;
      }
      if (check_bc_min_width &&
          (G.bc[2LL * a] != DW_BC_PML || G.bc[2LL * a + 1] != DW_BC_PML) &&
          G.dims[a] < 3 * P)
        return -1;
    }
  }
  return validate_grid_dims_overflow(G);
}

int validate_core_rheology(int32_t core, int32_t rheology) {
  switch (core) {
    case DW_CORE_SCALAR:
      return (rheology == DW_RHEO_SCALAR || rheology == DW_RHEO_SCALAR_BORN)
                 ? 0
                 : -1;
    case DW_CORE_STAGGERED_SCALAR:
      return (rheology == DW_RHEO_ACOUSTIC ||
              rheology == DW_RHEO_ACOUSTIC_BORN ||
              rheology == DW_RHEO_ACOUSTIC_VTI ||
              rheology == DW_RHEO_VISCOACOUSTIC)
                 ? 0
                 : -1;
    case DW_CORE_ELASTIC:
      return (rheology == DW_RHEO_ELASTIC || rheology == DW_RHEO_ELASTIC_PM ||
              rheology == DW_RHEO_ELASTIC_BORN ||
              rheology == DW_RHEO_ELASTIC_VTI ||
              rheology == DW_RHEO_VISCOELASTIC)
                 ? 0
                 : -1;
    default:
      return -2;
  }
}

int validate_channels(const DwCall* call, const DwSurveyChannel* chans,
                      int32_t count, int neg_trace_mode, int scalar_dual_mode) {
  for (int32_t i = 0; i < count; ++i) {
    const DwSurveyChannel& ch = chans[i];
    if (ch.n_per_shot < 0) return -1;
    if (ch.n_per_shot > 0 && (!ch.locations || !ch.amplitudes)) return -1;
    if (scalar_dual_mode >= 0) {
      if (ch.field_idx != 0 && (scalar_dual_mode <= 0 || ch.field_idx != 14))
        return -1;
      if (ch.field_idx >= call->n_state || !call->state ||
          !call->state[ch.field_idx])
        return -1;
    } else if (ch.field_idx >= 0) {
      if (ch.field_idx >= call->n_state || !call->state ||
          !call->state[ch.field_idx])
        return -1;
    } else if (neg_trace_mode == 0 ||
               (ch.field_idx != -1 &&
                (neg_trace_mode < 2 || ch.field_idx != -2))) {
      return -1;
    }
  }
  return 0;
}

struct ElasticPairSlots {
  int d1, d2;
  int st_s;
  int mv12, mv21;
  int w12, w21;
  int ms12, ms21;
};
constexpr ElasticPairSlots kElasticPairs[3] = {
    {0, 1, 6, 12, 14, 3, 5, 21, 23},
    {0, 2, 7, 13, 16, 4, 7, 22, 25},
    {1, 2, 8, 15, 17, 6, 8, 24, 26},
};

int validate_elastic_bwd_work(const DwCall* call, int base, int fused_cuda) {
  int const ndim = call->grid.ndim;
  if (ndim == 1) {
    return call->work[base + 2] ? 0 : -1;
  }
  if (ndim == 2) {
    if (!call->work[base + 1] || !call->work[base + 2] || !call->work[base + 6])
      return -1;
    if (!fused_cuda && !call->work[base + 8]) return -1;
    return 0;
  }
  for (int k = 0; k < 5; ++k) {
    if (!call->work[base + k]) return -1;
  }
  if (!call->work[base + 6]) return -1;
  if (!fused_cuda &&
      (!call->work[base + 5] || !call->work[base + 7] || !call->work[base + 8]))
    return -1;
  return 0;
}

int stag_axis_has_pml(const DwGrid& G, int ax, int is_bwd) {
  int64_t const P = G.accuracy / 2;
  int64_t const int_end = G.dims[ax] - P + 1;
  int64_t const lo = is_bwd ? G.pml_b_lo[ax] : G.pml_lo[ax];
  int64_t const hi = is_bwd ? G.pml_b_hi[ax] : G.pml_hi[ax];
  return (lo > P || hi < int_end) ? 1 : 0;
}

int stag_any_axis_has_pml(const DwGrid& G, int is_bwd) {
  int const ax_start = 3 - G.ndim;
  for (int ax = ax_start; ax < 3; ++ax) {
    if (stag_axis_has_pml(G, ax, is_bwd)) return 1;
  }
  return 0;
}

int validate_execute_arrays(const DwCall* call) {
  const DwGrid& G = call->grid;
  if (G.nt == 0 || G.n_shots == 0) return 0;
  int const ax_start = 3 - G.ndim;
  int const is_fwd = (call->direction == DW_FWD) ? 1 : 0;
  int const is_sc = (call->direction == DW_BWD_SC) ? 1 : 0;

  if (call->core == DW_CORE_SCALAR) {
    int const is_born = (call->rheology == DW_RHEO_SCALAR_BORN) ? 1 : 0;
    int const dual = (is_born && !is_sc) ? 1 : 0;
    if (call->n_state < (dual ? 28 : 14) || !call->state[0] || !call->state[1])
      return -1;
    if (dual && (!call->state[14] || !call->state[15])) return -1;
    for (int ax = ax_start; ax < 3; ++ax) {
      int const base = 2 + 4 * ax;
      if (!call->state[base] || !call->state[base + 1] ||
          !call->state[base + 2])
        return -1;
      if (!is_fwd && !call->state[base + 3]) return -1;
      if (dual) {
        if (!call->state[14 + base] || !call->state[14 + base + 1] ||
            !call->state[14 + base + 2])
          return -1;
        if (!is_fwd && !call->state[14 + base + 3]) return -1;
      }
    }
    if (call->n_model < (is_born ? 2 : 1) || !call->model[0]) return -1;
    if (is_born && !call->model[1]) return -1;
    if (call->n_profiles < 9) return -1;
    for (int ax = ax_start; ax < 3; ++ax) {
      if (!call->profiles[3 * ax + 0] || !call->profiles[3 * ax + 1] ||
          !call->profiles[3 * ax + 2])
        return -1;
    }
    if (is_fwd) {
      if (is_born && !G.is_cuda && (call->n_work < 1 || !call->work[0]))
        return -1;
    } else if (!G.is_cuda || G.has_bc) {
      if (call->n_work < (dual ? 2 : 1) || !call->work[0]) return -1;
      if (dual && !call->work[1]) return -1;
    }
    if (validate_channels(call, call->sources, call->n_sources, 0, dual) != 0 ||
        validate_channels(call, call->receivers, call->n_receivers, 0, dual) !=
            0)
      return -1;
    return 0;
  }

  if (call->core == DW_CORE_STAGGERED_SCALAR) {
    int const is_born = (call->rheology == DW_RHEO_ACOUSTIC_BORN) ? 1 : 0;
    int const is_vti = (call->rheology == DW_RHEO_ACOUSTIC_VTI) ? 1 : 0;
    int const is_visco = (call->rheology == DW_RHEO_VISCOACOUSTIC) ? 1 : 0;
    int const dual = (is_born && !is_sc) ? 1 : 0;
    if (is_visco && G.n_mech <= 0) return -1;
    if (call->n_state < (dual ? 24 : 12) || !call->state[0]) return -1;
    if (is_vti && !call->state[1]) return -1;
    if (is_visco && !call->state[11]) return -1;
    if (dual && !call->state[12]) return -1;
    for (int ax = ax_start; ax < 3; ++ax) {
      if (!call->state[2 + ax] || !call->state[5 + ax] || !call->state[8 + ax])
        return -1;
      if (dual && (!call->state[14 + ax] || !call->state[17 + ax] ||
                   !call->state[20 + ax]))
        return -1;
    }
    int const req_m = is_born ? 8 : ((is_vti || is_visco) ? 6 : 4);
    int const b_off = (is_vti || is_visco) ? 3 : 1;
    if (call->n_model < req_m || !call->model[0]) return -1;
    if ((is_vti || is_visco) && (!call->model[1] || !call->model[2])) return -1;
    if (is_born && !call->model[4]) return -1;
    for (int ax = ax_start; ax < 3; ++ax) {
      if (!call->model[b_off + ax]) return -1;
      if (is_born && !call->model[5 + ax]) return -1;
    }
    if (call->n_profiles < 12) return -1;
    for (int ax = ax_start; ax < 3; ++ax) {
      for (int k = 0; k < 4; ++k) {
        if (!call->profiles[4 * ax + k]) return -1;
      }
    }
    if (is_fwd) {
      if (is_born) {
        if (call->n_work < 4 || !call->work[0]) return -1;
        for (int ax = ax_start; ax < 3; ++ax) {
          if (!call->work[1 + ax]) return -1;
        }
      }
    } else {
      int const fused_cuda = (G.is_cuda && !G.has_bc && !is_born) ? 1 : 0;
      if (is_born) {
        if (dual) {
          if (call->n_work < 8 || !call->work[0] || !call->work[1]) return -1;
          for (int ax = ax_start; ax < 3; ++ax) {
            if (!call->work[2 + ax] || !call->work[5 + ax]) return -1;
          }
        } else {
          if (call->n_work < 4 || !call->work[0]) return -1;
          for (int ax = ax_start; ax < 3; ++ax) {
            if (!call->work[1 + ax]) return -1;
          }
        }
      } else if (is_vti) {
        if (call->n_work < (fused_cuda ? 2 : 5) || !call->work[0] ||
            !call->work[1])
          return -1;
        if (!fused_cuda) {
          for (int ax = ax_start; ax < 3; ++ax) {
            if (!call->work[2 + ax]) return -1;
          }
        }
      } else if (is_visco) {
        if (call->n_work < (fused_cuda ? 1 : 4) || !call->work[0]) return -1;
        if (!fused_cuda) {
          for (int ax = ax_start; ax < 3; ++ax) {
            if (!call->work[1 + ax]) return -1;
          }
        }
      } else if (!fused_cuda) {
        if (call->n_work < 4 || !call->work[0]) return -1;
        for (int ax = ax_start; ax < 3; ++ax) {
          if (!call->work[1 + ax]) return -1;
        }
      }
    }
    if (validate_channels(call, call->sources, call->n_sources, 0, -1) != 0 ||
        validate_channels(call, call->receivers, call->n_receivers, 0, -1) != 0)
      return -1;
    return 0;
  }

  if (call->core == DW_CORE_ELASTIC) {
    int const is_born = (call->rheology == DW_RHEO_ELASTIC_BORN) ? 1 : 0;
    int const is_visco = (call->rheology == DW_RHEO_VISCOELASTIC) ? 1 : 0;
    int const is_pm = (call->rheology == DW_RHEO_ELASTIC_PM) ? 1 : 0;
    int const is_vti = (call->rheology == DW_RHEO_ELASTIC_VTI) ? 1 : 0;
    int const dual = (is_born && !is_sc) ? 1 : 0;
    int const p_start = (G.ndim == 3) ? 0 : ((G.ndim == 2) ? 2 : 3);
    if (is_visco && G.n_mech <= 0) return -1;
    int const req_st = is_visco ? 28 : (dual ? 54 : 27);
    if (call->n_state < req_st) return -1;
    if (is_visco && !call->state[27]) return -1;
    for (int ax = ax_start; ax < 3; ++ax) {
      if (!call->state[ax] || !call->state[3 + ax] || !call->state[9 + ax] ||
          !call->state[18 + ax])
        return -1;
      if (dual && (!call->state[27 + ax] || !call->state[30 + ax] ||
                   !call->state[36 + ax] || !call->state[45 + ax]))
        return -1;
    }
    for (int p = p_start; p < 3; ++p) {
      const ElasticPairSlots& ep = kElasticPairs[p];
      if (!call->state[ep.st_s] || !call->state[ep.mv12] ||
          !call->state[ep.mv21] || !call->state[ep.ms12] ||
          !call->state[ep.ms21])
        return -1;
      if (dual && (!call->state[27 + ep.st_s] || !call->state[27 + ep.mv12] ||
                   !call->state[27 + ep.mv21] || !call->state[27 + ep.ms12] ||
                   !call->state[27 + ep.ms21]))
        return -1;
    }
    int const req_m = is_visco  ? 18
                      : is_born ? 16
                      : is_pm   ? 15
                      : is_vti  ? 10
                                : 8;
    if (call->n_model < req_m) return -1;
    if (is_visco) {
      for (int k = 0; k < 6; ++k) {
        if (!call->model[k]) return -1;
      }
      if (G.ndim == 3) {
        for (int k = 6; k < 18; ++k) {
          if (!call->model[k]) return -1;
        }
      } else {
        if (!call->model[12] || !call->model[13] || !call->model[14] ||
            !call->model[16] || !call->model[17])
          return -1;
      }
    } else if (is_pm) {
      for (int i = ax_start; i < 3; ++i) {
        for (int j = ax_start; j < 3; ++j) {
          if (!call->model[i * 3 + j]) return -1;
        }
      }
      for (int p = p_start; p < 3; ++p) {
        if (!call->model[9 + p]) return -1;
      }
      for (int ax = ax_start; ax < 3; ++ax) {
        if (!call->model[12 + ax]) return -1;
      }
    } else if (is_vti) {
      if (G.ndim == 3) {
        for (int k = 0; k < 10; ++k) {
          if (!call->model[k]) return -1;
        }
      } else {
        if (!call->model[0] || !call->model[2] || !call->model[3] ||
            !call->model[6] || !call->model[8] || !call->model[9])
          return -1;
      }
    } else {
      if (!call->model[0] || !call->model[1]) return -1;
      if (is_born && (!call->model[8] || !call->model[9])) return -1;
      for (int p = p_start; p < 3; ++p) {
        if (!call->model[2 + p]) return -1;
        if (is_born && !call->model[10 + p]) return -1;
      }
      for (int ax = ax_start; ax < 3; ++ax) {
        if (!call->model[5 + ax]) return -1;
        if (is_born && !call->model[13 + ax]) return -1;
      }
    }
    if (call->n_profiles < 12) return -1;
    for (int ax = ax_start; ax < 3; ++ax) {
      for (int k = 0; k < 4; ++k) {
        if (!call->profiles[4 * ax + k]) return -1;
      }
    }
    if (is_fwd) {
      if (is_born) {
        if (call->n_work < 9) return -1;
        for (int ax = ax_start; ax < 3; ++ax) {
          if (!call->work[ax] || !call->work[6 + ax]) return -1;
        }
        for (int p = p_start; p < 3; ++p) {
          if (!call->work[3 + p]) return -1;
        }
      }
    } else {
      int const fused_cuda = (G.is_cuda && !G.has_bc && !is_born && !is_pm &&
                              (G.ndim == 3 || (G.ndim == 2 && !is_visco)))
                                 ? 1
                                 : 0;
      if (call->n_work < (dual ? 18 : 9)) return -1;
      if (validate_elastic_bwd_work(call, 0, fused_cuda) != 0) return -1;
      if (dual && validate_elastic_bwd_work(call, 9, 0) != 0) return -1;
    }
    int const neg_mode = dual ? 2 : 1;
    if (validate_channels(call, call->sources, call->n_sources, neg_mode, -1) !=
            0 ||
        validate_channels(call, call->receivers, call->n_receivers, neg_mode,
                          -1) != 0)
      return -1;
    return 0;
  }
  return -2;
}

int validate_op_arrays(int op_id, const DwCall* call, int is_adj) {
  const DwGrid& G = call->grid;
  if (call->direction != DW_FWD && call->direction != DW_BWD &&
      call->direction != DW_BWD_SC)
    return -1;
  if (op_id == DW_OP_LAPLACIAN_CPML && call->direction != DW_FWD) return -1;
  if (op_id == DW_OP_LAPLACIAN_CPML_ADJ && call->direction == DW_FWD) return -1;
  if (G.n_shots == 0) return 0;
  int64_t const P = G.accuracy / 2;
  int const ax_start = 3 - G.ndim;
  int const p_start = (G.ndim == 3) ? 0 : ((G.ndim == 2) ? 2 : 3);
  switch (op_id) {
    case DW_OP_LAPLACIAN_CPML:
    case DW_OP_LAPLACIAN_CPML_ADJ: {
      int const eff_adj = (op_id == DW_OP_LAPLACIAN_CPML_ADJ) ? 1 : 0;
      if (call->n_state < 14 || call->n_profiles < 9) return -1;
      if (!call->state[1]) return -1;
      if (!eff_adj && !call->state[0]) return -1;
      if (eff_adj && (call->n_work < 2 || !call->work[0] || !call->work[1]))
        return -1;
      for (int ax = ax_start; ax < 3; ++ax) {
        if (!call->profiles[3 * ax + 0] || !call->profiles[3 * ax + 1] ||
            !call->profiles[3 * ax + 2])
          return -1;
        int64_t const lo = eff_adj ? G.pml_b_lo[ax] : G.pml_lo[ax];
        int64_t const hi = eff_adj ? G.pml_b_hi[ax] : G.pml_hi[ax];
        if (lo > P || hi < G.dims[ax] - P) {
          int const base = 2 + 4 * ax;
          if (!call->state[base] || !call->state[base + 1] ||
              !call->state[base + 2])
            return -1;
          if (eff_adj && !call->state[base + 3]) return -1;
        }
      }
      return 0;
    }
    case DW_OP_STAGGERED_GRAD_CPML:
    case DW_OP_STAGGERED_DIV_CPML: {
      if (call->n_state < 7 || call->n_profiles < 6) return -1;
      int const any_pml = stag_any_axis_has_pml(G, is_adj);
      for (int ax = ax_start; ax < 3; ++ax) {
        if (!call->profiles[2 * ax + 1]) return -1;
        if (!is_adj && !call->profiles[2 * ax + 0]) return -1;
        int const ax_pml =
            G.is_mpml ? any_pml : stag_axis_has_pml(G, ax, is_adj);
        if (ax_pml && !call->state[4 + ax]) return -1;
      }
      if (op_id == DW_OP_STAGGERED_GRAD_CPML) {
        if (!call->state[0]) return -1;
        if (!is_adj) {
          for (int ax = ax_start; ax < 3; ++ax) {
            if (!call->state[1 + ax]) return -1;
          }
        } else {
          if (call->n_work < 3) return -1;
          for (int ax = ax_start; ax < 3; ++ax) {
            if (!call->work[ax]) return -1;
          }
        }
      } else {
        if (!is_adj && !call->state[0]) return -1;
        if (is_adj && (call->n_work < 1 || !call->work[0])) return -1;
        for (int ax = ax_start; ax < 3; ++ax) {
          if (!call->state[1 + ax]) return -1;
        }
      }
      return 0;
    }
    case DW_OP_ELASTIC_STRESS_DIV:
    case DW_OP_ELASTIC_STRAIN_RATE: {
      if (call->n_state < 27) return -1;
      if (!is_adj) {
        if (call->n_profiles < 12) return -1;
        int const any_pml = stag_any_axis_has_pml(G, 0);
        for (int ax = ax_start; ax < 3; ++ax) {
          if (!call->state[ax] || !call->state[3 + ax]) return -1;
          for (int k = 0; k < 4; ++k) {
            if (!call->profiles[4 * ax + k]) return -1;
          }
          int const ax_pml = G.is_mpml ? any_pml : stag_axis_has_pml(G, ax, 0);
          if (ax_pml) {
            int const mem_slot =
                (op_id == DW_OP_ELASTIC_STRESS_DIV) ? (18 + ax) : (9 + ax);
            if (!call->state[mem_slot]) return -1;
          }
        }
        for (int p = p_start; p < 3; ++p) {
          const ElasticPairSlots& ep = kElasticPairs[p];
          if (!call->state[ep.st_s]) return -1;
          int const pml_d1 =
              G.is_mpml ? any_pml : stag_axis_has_pml(G, ep.d1, 0);
          int const pml_d2 =
              G.is_mpml ? any_pml : stag_axis_has_pml(G, ep.d2, 0);
          if (op_id == DW_OP_ELASTIC_STRESS_DIV) {
            if (pml_d2 && !call->state[ep.ms12]) return -1;
            if (pml_d1 && !call->state[ep.ms21]) return -1;
          } else {
            if (pml_d2 && !call->state[ep.mv12]) return -1;
            if (pml_d1 && !call->state[ep.mv21]) return -1;
          }
        }
      } else {
        int const req_w = (G.ndim >= 2) ? 9 : 3;
        if (call->n_work < req_w) return -1;
        for (int ax = ax_start; ax < 3; ++ax) {
          if (op_id == DW_OP_ELASTIC_STRESS_DIV) {
            if (!call->state[3 + ax] || !call->work[ax]) return -1;
          } else {
            if (!call->state[ax] || !call->work[ax]) return -1;
          }
        }
        for (int p = p_start; p < 3; ++p) {
          const ElasticPairSlots& ep = kElasticPairs[p];
          if (!call->work[ep.w12] || !call->work[ep.w21]) return -1;
          if (op_id == DW_OP_ELASTIC_STRESS_DIV && !call->state[ep.st_s])
            return -1;
        }
      }
      return 0;
    }
    default:
      return 0;
  }
}

int validate_dw_execute(const DwCall* call) {
  if (!call || call->abi_version != DW_ABI_VERSION) return -1;
  int const cr_rc = validate_core_rheology(call->core, call->rheology);
  if (cr_rc != 0) return cr_rc;
  if (call->direction != DW_FWD && call->direction != DW_BWD &&
      call->direction != DW_BWD_SC)
    return -1;
  const DwGrid& G = call->grid;
  if (G.ndim < 1 || G.ndim > 3) return -1;
  if (G.ndim < 2 && (call->rheology == DW_RHEO_ACOUSTIC_VTI ||
                     call->rheology == DW_RHEO_ELASTIC_VTI ||
                     call->rheology == DW_RHEO_ELASTIC_PM ||
                     call->rheology == DW_RHEO_VISCOELASTIC))
    return -1;
  if (G.accuracy != 2 && G.accuracy != 4 && G.accuracy != 6 && G.accuracy != 8)
    return -1;
  if (G.dtype != DW_F32 && G.dtype != DW_F64) return -1;
  if (G.n_shots < 0 || G.nt < 0 || G.step_ratio <= 0 || G.n_threads < 0)
    return -1;
  /* Mechanisms beyond DW_MAX_MECH_C (e.g. L=9) are supported when r_stores and
     ar gradients are inactive; drivers enforce that exact condition. */
  if (G.n_mech < 0) return -1;
  if (call->direction == DW_FWD) {
    if (G.start_t < 0 || G.start_t > INT64_MAX - G.nt) return -1;
  } else {
    if (G.start_t < G.nt) return -1;
  }
  if (call->storage_mode != DW_STORAGE_DEVICE &&
      call->storage_mode != DW_STORAGE_CPU &&
      call->storage_mode != DW_STORAGE_DISK &&
      call->storage_mode != DW_STORAGE_NONE)
    return -1;
  if (call->storage_compression != DW_COMPRESS_NONE &&
      call->storage_compression != DW_COMPRESS_INT8 &&
      call->storage_compression != DW_COMPRESS_BF16)
    return -1;
  if (call->n_state < 0 || call->n_model < 0 ||
      call->n_model > DW_MAX_MODEL_SLOTS || call->n_profiles < 0 ||
      call->n_work < 0 || call->n_sources < 0 || call->n_receivers < 0 ||
      call->n_storage < 0)
    return -1;
  if (call->n_state > 0 && !call->state) return -1;
  if (call->n_model > 0 && !call->model) return -1;
  if (call->n_profiles > 0 && !call->profiles) return -1;
  if (call->n_work > 0 && !call->work) return -1;
  if (call->n_sources > 0 && !call->sources) return -1;
  if (call->n_receivers > 0 && !call->receivers) return -1;
  if (call->n_storage > 0 && !call->storage) return -1;
  for (int s = 0; s < call->n_storage; ++s) {
    if (call->storage[s].active) {
      int32_t const c = call->storage[s].compress;
      if (c != DW_COMPRESS_NONE && c != DW_COMPRESS_INT8 &&
          c != DW_COMPRESS_BF16)
        return -1;
    }
  }
  if (validate_grid_axes(G, 1, 1, 1, 1) != 0) return -1;
  if (validate_grid_slabs(G, call->core, 1) != 0) return -1;
  return validate_execute_arrays(call);
}

} /* namespace */

extern "C" {

DW_EXPORT int dw_abi_version(void) { return DW_ABI_VERSION; }

DW_EXPORT int dw_execute(const DwCall* call) {
  int const vrc = validate_dw_execute(call);
  if (vrc != 0) return vrc;
  DwCudaCtxGuard const ctx_guard(call->grid);
  if (ctx_guard.err != 0) return ctx_guard.err;
  DwOmpThreadsGuard const omp_guard(call->grid);
  switch (call->core) {
    case DW_CORE_SCALAR:
      return dw_nodal_execute(call);
    case DW_CORE_STAGGERED_SCALAR:
      return dw_acoustic_execute(call);
    case DW_CORE_ELASTIC:
      return dw_elastic_execute(call);
    default:
      return -2;
  }
}

DW_EXPORT int dw_op_apply(int op_id, const DwCall* call) {
  if (!call || call->abi_version != DW_ABI_VERSION) return -1;
  const DwGrid& G = call->grid;
  if (G.ndim < 1 || G.ndim > 3) return -1;
  if (G.dtype != DW_F32 && G.dtype != DW_F64) return -1;
  if (G.n_shots < 0 || G.start_t < 0 || G.n_threads < 0) return -1;
  if (call->n_state < 0 || call->n_model < 0 || call->n_profiles < 0 ||
      call->n_work < 0 || call->n_sources < 0 || call->n_receivers < 0)
    return -1;
  if (call->n_state > 0 && !call->state) return -1;
  if (call->n_model > 0 && !call->model) return -1;
  if (call->n_profiles > 0 && !call->profiles) return -1;
  if (call->n_work > 0 && !call->work) return -1;
  if (call->n_sources > 0 && !call->sources) return -1;
  if (call->n_receivers > 0 && !call->receivers) return -1;
  int64_t const P = G.accuracy / 2;
  int const ax_start = 3 - G.ndim;
  int const is_bc_op =
      (op_id == DW_OP_APPLY_BC_SCALAR || op_id == DW_OP_APPLY_BC_STAGGERED_P ||
       op_id == DW_OP_APPLY_BC_STAGGERED_V ||
       op_id == DW_OP_APPLY_BC_ELASTIC_S || op_id == DW_OP_APPLY_BC_ELASTIC_V);
  int op_core = 0;
  int check_op_pml = 0;
  if (op_id == DW_OP_LAPLACIAN_CPML || op_id == DW_OP_LAPLACIAN_CPML_ADJ) {
    op_core = DW_CORE_SCALAR;
    check_op_pml = 1;
  } else if (op_id == DW_OP_STAGGERED_GRAD_CPML ||
             op_id == DW_OP_STAGGERED_DIV_CPML) {
    op_core = DW_CORE_STAGGERED_SCALAR;
    check_op_pml = 1;
  } else if (op_id == DW_OP_ELASTIC_STRESS_DIV ||
             op_id == DW_OP_ELASTIC_STRAIN_RATE) {
    op_core = DW_CORE_ELASTIC;
    check_op_pml = 1;
  }
  int const is_survey_op =
      (op_id == DW_OP_SCATTER_ADD || op_id == DW_OP_GATHER);
  if (validate_grid_axes(G, !is_survey_op, check_op_pml, is_bc_op,
                         /*check_bc_min_width=*/0) != 0)
    return -1;
  if (is_bc_op) {
    for (int a = ax_start; a < 3; ++a) {
      if ((G.bc[2LL * a] != DW_BC_PML || G.bc[2LL * a + 1] != DW_BC_PML) &&
          G.dims[a] < 3 * P)
        return -1;
    }
  }
  if (!is_survey_op && validate_grid_slabs(G, op_core, check_op_pml) != 0)
    return -1;
  int const is_adj = (call->direction != DW_FWD) ? 1 : 0;
  if (validate_op_arrays(op_id, call, is_adj) != 0) return -1;
  DwCudaCtxGuard const ctx_guard(G);
  if (ctx_guard.err != 0) return ctx_guard.err;
  DwOmpThreadsGuard const omp_guard(G);
  int64_t const shot_numel = G.dims[0] * G.dims[1] * G.dims[2];
  int rc = -2;
  switch (op_id) {
    case DW_OP_LAPLACIAN_CPML:
      rc = dw_nodal_op_laplacian(call, 0);
      break;
    case DW_OP_LAPLACIAN_CPML_ADJ:
      rc = dw_nodal_op_laplacian(call, 1);
      break;
    case DW_OP_STAGGERED_GRAD_CPML:
      rc = dw_acoustic_op_grad(call, is_adj);
      break;
    case DW_OP_STAGGERED_DIV_CPML:
      rc = dw_acoustic_op_div(call, is_adj);
      break;
    case DW_OP_ELASTIC_STRESS_DIV:
      rc = dw_elastic_op_stress_div(call, is_adj);
      break;
    case DW_OP_ELASTIC_STRAIN_RATE:
      rc = dw_elastic_op_strain_rate(call, is_adj);
      break;
    case DW_OP_APPLY_BC_SCALAR:
      if (call->n_state < 1 || !call->state || !call->state[0]) {
        rc = -1;
        break;
      }
      rc = dw_bc_apply_all_axes(G.is_cuda, G.device_id, G.stream, G.dtype,
                                G.ndim, G.dims, G.n_shots, -1, P, G.bc,
                                dw::DW_LINE_REG, is_adj, call->state[0]);
      break;
    case DW_OP_APPLY_BC_STAGGERED_P:
      if (call->n_state < 1 || !call->state || !call->state[0]) {
        rc = -1;
        break;
      }
      rc = dw_bc_apply_all_axes(G.is_cuda, G.device_id, G.stream, G.dtype,
                                G.ndim, G.dims, G.n_shots, -1, P, G.bc,
                                dw::DW_LINE_STAG_P, is_adj, call->state[0]);
      break;
    case DW_OP_APPLY_BC_STAGGERED_V: {
      rc = 0;
      for (int ax = ax_start; ax < 3 && rc == 0; ++ax) {
        if (ax >= call->n_state || !call->state || !call->state[ax]) {
          rc = -1;
          break;
        }
        rc = dw_bc_apply_axis(G.is_cuda, G.device_id, G.stream, G.dtype, G.ndim,
                              G.dims, G.n_shots, -1, P, ax, dw::DW_LINE_STAG_V,
                              is_adj, G.bc[2LL * ax], G.bc[2LL * ax + 1],
                              call->state[ax]);
      }
      break;
    }
    case DW_OP_APPLY_BC_ELASTIC_S:
      rc = dw_bc_apply_elastic_s(G.is_cuda, G.device_id, G.stream, G.dtype,
                                 G.ndim, G.dims, G.n_shots, -1, P, G.bc, is_adj,
                                 call->state, call->n_state);
      break;
    case DW_OP_APPLY_BC_ELASTIC_V:
      rc = dw_bc_apply_elastic_v(G.is_cuda, G.device_id, G.stream, G.dtype,
                                 G.ndim, G.dims, G.n_shots, -1, P, G.bc, is_adj,
                                 call->state, call->n_state);
      break;
    case DW_OP_SCATTER_ADD: {
      if (call->n_sources <= 0) {
        rc = 0;
        break;
      }
      if (validate_channels(call, call->sources, call->n_sources, 0, -1) != 0) {
        rc = -1;
        break;
      }
      rc = 0;
      for (int32_t s = 0; s < call->n_sources && rc == 0; ++s) {
        const DwSurveyChannel& ch = call->sources[s];
        rc = dw_scatter_add(G.is_cuda, G.device_id, G.stream, G.dtype,
                            G.n_shots, -1, shot_numel, ch.n_per_shot, G.start_t,
                            ch.locations, ch.amplitudes, ch.scale,
                            call->state[ch.field_idx]);
      }
      break;
    }
    case DW_OP_GATHER: {
      if (call->n_receivers <= 0) {
        rc = 0;
        break;
      }
      if (validate_channels(call, call->receivers, call->n_receivers, 0, -1) !=
          0) {
        rc = -1;
        break;
      }
      rc = 0;
      for (int32_t r = 0; r < call->n_receivers && rc == 0; ++r) {
        const DwSurveyChannel& ch = call->receivers[r];
        rc = dw_gather(G.is_cuda, G.device_id, G.stream, G.dtype, G.n_shots, -1,
                       shot_numel, ch.n_per_shot, G.start_t, ch.locations,
                       ch.amplitudes, ch.scale, call->state[ch.field_idx]);
      }
      break;
    }
    default:
      rc = -2;
      break;
  }
  return rc;
}

} /* extern "C" */
