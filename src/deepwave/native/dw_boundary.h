/* dw_boundary.h — Layer B: Runtime-fd_pad guard-ring BC fills, exact adjoint
 * folds B^T, and generic kinematic guard-ring gathers.
 *
 * Single DW_HOST_DEVICE header compiled ONCE for CPU (dw_boundary.cpp) and
 * ONCE for CUDA (dw_boundary.cu), eliminating ~8-10 MiB of per-accuracy
 * duplicated BC machine code across 180+ TUs.
 */
#ifndef DW_BOUNDARY_H
#define DW_BOUNDARY_H

#include <stdint.h>

#include "dw_abi.h"

/* --- Shared Layer B / Storage CUDA parameter structs (C11/C++17/CUDA) ---- */
typedef struct DwBcLineParams {
  void* field;
  int64_t nz, ny, nx, n_shots, shot_numel, fd_pad;
  int32_t axis, rule, is_adj, bc_lo, bc_hi;
} DwBcLineParams;

typedef struct DwGatherPml {
  const void* b;
  const void* db;
  const void* psi;
  const void* zeta;
  int64_t slab_hi_beg, slab_shift, slab_len, slab_shot_numel;
  int32_t is_mpml;
} DwGatherPml;

typedef struct DwGatherRegParams {
  void* dst;
  const void* q;
  const void* b;
  const void* db;
  const void* psi;
  const void* zeta;
  int64_t nz, ny, nx, n_shots, shot_numel, fd_pad;
  int64_t slab_hi_beg, slab_shift, slab_len, slab_shot_numel;
  int32_t axis, bc_lo, bc_hi;
  double rd, rd2;
} DwGatherRegParams;

typedef struct DwGatherStagParams {
  void* dst;
  const void* dual;
  const void* b_prof;
  const void* mem;
  int64_t nz, ny, nx, n_shots, shot_numel, fd_pad;
  int64_t lo0, lo1, lo2, hi0, hi1, hi2;
  int64_t slab_hi_beg, slab_shift, slab_len, slab_shot_numel;
  int32_t axis, fwd_is_h1, include_hi_edge, bc_lo, bc_hi, is_mpml;
  double scale;
} DwGatherStagParams;

typedef struct DwSurveyParams {
  void* f0;
  void* f1;
  void* f2;
  const int64_t* locations;
  void* amplitudes;
  int64_t n_shots, shot_numel, n_per_shot, t_offset;
  int32_t n_fields;
  double scale;
} DwSurveyParams;

typedef struct DwUnaryParams {
  void* buf;
  int64_t numel;
} DwUnaryParams;

typedef struct DwReduceShotsParams {
  void* grad_dst;
  const void* grad_shots;
  int64_t n_shots, shot_numel;
} DwReduceShotsParams;

typedef struct DwCompressParams {
  const void* input;
  void* output;
  int64_t nz, ny, nx;
  int64_t nbz, nby, nbx;
  int64_t n_blocks_per_shot;
  int64_t n_shots;
  int32_t ndim;
} DwCompressParams;

typedef struct DwBf16Params {
  const void* input;
  void* output;
  int64_t numel;
} DwBf16Params;

#ifdef __cplusplus
#include "dw_dispatch.h"
#include "dw_stencils.h"

namespace dw {

/* Line rule tags matching Deepwave's exact boundary conventions:
 *   0 = Regular nodal (scalar / scalar_born), interior [P, nax - P)
 *   1 = Staggered integer-node (p, sigma_v/h, sigma_AA), interior [P, nax - P]
 *   2 = Staggered acoustic velocity (v_A), interior [P, nax - P)
 *   3 = Elastic on-row velocity (v_B, B != A), interior [P, nax - P]
 *   4 = Elastic off-row velocity (v_A), interior [P, nax - P)
 *   5 = Elastic shear stress (sigma_AB on face A or B), interior [P, nax - P)
 */
enum DwLineRule {
  DW_LINE_REG = 0,
  DW_LINE_STAG_P = 1,
  DW_LINE_STAG_V = 2,
  DW_LINE_EL_V_ON = 3,
  DW_LINE_EL_V_OFF = 4,
  DW_LINE_EL_SHEAR = 5
};

/* Algebraically transpose-by-construction primitive:
 * Forward (IsAdj=false):  f[dst] = sign * f[src]
 * Adjoint (IsAdj=true):   f[src] += sign * f[dst]; f[dst] = 0
 * Combined with running phases (edge, lo, hi) in forward order and exact
 * reverse (hi, lo, edge) in adjoint, forward and adjoint are exact transposes
 * by construction across all 6 boundary line rules. */
template <bool IsAdj, typename T>
DW_HOST_DEVICE void bc_op(T* DW_RESTRICT f, int64_t base, int64_t stride,
                          int64_t dst, int64_t src, int sign) {
  int64_t const d = base + dst * stride;
  int64_t const s = base + src * stride;
  if constexpr (!IsAdj) {
    f[d] = (sign > 0) ? f[s] : -f[s];
  } else {
    if (sign > 0)
      f[s] += f[d];
    else
      f[s] -= f[d];
    f[d] = T(0);
  }
}

template <bool IsAdj, typename EdgeFn, typename LoFn, typename HiFn>
DW_HOST_DEVICE void bc_run_phases(EdgeFn&& edge, LoFn&& lo, HiFn&& hi) {
  if constexpr (!IsAdj) {
    edge();
    lo();
    hi();
  } else {
    hi();
    lo();
    edge();
  }
}

/* ---- 0. Regular nodal (scalar): interior [P, nax - P) ------------------- */
template <bool IsAdj, typename T>
DW_HOST_DEVICE void reg_line(T* DW_RESTRICT wf, int64_t base, int64_t nax,
                             int64_t stride, int64_t P, int bc_lo, int bc_hi) {
  int64_t const m = nax - 2 * P;
  bc_run_phases<IsAdj>(
      []() {},
      [&]() {
        if (bc_lo == DW_BC_PML) return;
        for (int64_t g = 0; g < P; ++g) {
          if (bc_lo == DW_BC_PERIODIC) {
            bc_op<IsAdj>(wf, base, stride, g, g + m, +1);
          } else if (bc_lo == DW_BC_RIGID) {
            bc_op<IsAdj>(wf, base, stride, g, 2 * P - 1 - g, +1);
          } else if (g == P - 1) { /* DW_BC_FREE: odd about P-1 */
            wf[base + g * stride] = T(0);
          } else {
            bc_op<IsAdj>(wf, base, stride, g, 2 * P - 2 - g, -1);
          }
        }
      },
      [&]() {
        if (bc_hi == DW_BC_PML) return;
        for (int64_t j = 0; j < P; ++j) {
          int64_t const x = nax - P + j;
          if (bc_hi == DW_BC_PERIODIC) {
            bc_op<IsAdj>(wf, base, stride, x, P + j, +1);
          } else if (bc_hi == DW_BC_RIGID) {
            bc_op<IsAdj>(wf, base, stride, x, nax - P - 1 - j, +1);
          } else if (j == 0) { /* DW_BC_FREE: odd about nax-P */
            wf[base + x * stride] = T(0);
          } else {
            bc_op<IsAdj>(wf, base, stride, x, nax - P - j, -1);
          }
        }
      });
}

/* ---- 1. Staggered pressure / sigma_AA: interior [P, nax - P] ------------ */
template <bool IsAdj, typename T>
DW_HOST_DEVICE void stag_p_line(T* DW_RESTRICT p, int64_t base, int64_t nax,
                                int64_t stride, int64_t P, int bc_lo,
                                int bc_hi) {
  int64_t const m = nax - 2 * P + 1;
  bc_run_phases<IsAdj>(
      [&]() {
        if (bc_lo == DW_BC_FREE) p[base + P * stride] = T(0);
        if (bc_hi == DW_BC_FREE) p[base + (nax - P) * stride] = T(0);
      },
      [&]() {
        if (bc_lo == DW_BC_PML) return;
        for (int64_t g = 0; g < P; ++g) {
          if (bc_lo == DW_BC_PERIODIC)
            bc_op<IsAdj>(p, base, stride, g, m - 1 + g, +1);
          else if (bc_lo == DW_BC_RIGID)
            bc_op<IsAdj>(p, base, stride, g, 2 * P - 1 - g, +1);
          else
            bc_op<IsAdj>(p, base, stride, g, 2 * P - g, -1);
        }
      },
      [&]() {
        if (bc_hi == DW_BC_PML) return;
        for (int64_t j = 0; j < P - 1; ++j) {
          int64_t const xh = nax - P + 1 + j;
          if (bc_hi == DW_BC_PERIODIC)
            bc_op<IsAdj>(p, base, stride, xh, P + 1 + j, +1);
          else if (bc_hi == DW_BC_RIGID)
            bc_op<IsAdj>(p, base, stride, xh, P + m - 1 - j, +1);
          else
            bc_op<IsAdj>(p, base, stride, xh, P + m - 2 - j, -1);
        }
      });
}

/* ---- 2. Staggered acoustic velocity: interior [P, nax - P) -------------- */
template <bool IsAdj, typename T>
DW_HOST_DEVICE void stag_v_line(T* DW_RESTRICT v, int64_t base, int64_t nax,
                                int64_t stride, int64_t P, int bc_lo,
                                int bc_hi) {
  int64_t const m = nax - 2 * P + 1;
  bc_run_phases<IsAdj>(
      [&]() {
        if (bc_hi == DW_BC_RIGID)
          v[base + (nax - P) * stride] = T(0);
        else if (bc_hi == DW_BC_PERIODIC)
          bc_op<IsAdj>(v, base, stride, nax - P, P, +1);
      },
      [&]() {
        if (bc_lo == DW_BC_PML) return;
        for (int64_t g = 0; g < P; ++g) {
          if (bc_lo == DW_BC_PERIODIC)
            bc_op<IsAdj>(v, base, stride, g, m - 1 + g, +1);
          else if (bc_lo == DW_BC_FREE)
            bc_op<IsAdj>(v, base, stride, g, 2 * P - 1 - g, +1);
          else if (g == P - 1) /* DW_BC_RIGID */
            v[base + g * stride] = T(0);
          else
            bc_op<IsAdj>(v, base, stride, g, 2 * P - 2 - g, -1);
        }
      },
      [&]() {
        if (bc_hi == DW_BC_PML) return;
        for (int64_t j = 0; j < P - 1; ++j) {
          int64_t const xh = nax - P + 1 + j;
          if (bc_hi == DW_BC_PERIODIC)
            bc_op<IsAdj>(v, base, stride, xh, P + 1 + j, +1);
          else if (bc_hi == DW_BC_FREE)
            bc_op<IsAdj>(v, base, stride, xh, P + m - 3 - j, +1);
          else
            bc_op<IsAdj>(v, base, stride, xh, P + m - 2 - j, -1);
        }
      });
}

/* ---- 3. Elastic on-row velocity ----------------------------------------- */
template <bool IsAdj, typename T>
DW_HOST_DEVICE void el_v_on_line(T* DW_RESTRICT v, int64_t base, int64_t nax,
                                 int64_t stride, int64_t P, int bc_lo,
                                 int bc_hi) {
  int64_t const m = nax - 2 * P + 1;
  bc_run_phases<IsAdj>(
      [&]() {
        if (bc_lo == DW_BC_RIGID) v[base + P * stride] = T(0);
        if (bc_hi == DW_BC_RIGID) v[base + (nax - P) * stride] = T(0);
      },
      [&]() {
        if (bc_lo == DW_BC_PML) return;
        for (int64_t g = 0; g < P; ++g) {
          if (bc_lo == DW_BC_FREE)
            v[base + g * stride] = T(0);
          else if (bc_lo == DW_BC_PERIODIC)
            bc_op<IsAdj>(v, base, stride, g, m - 1 + g, +1);
          else
            bc_op<IsAdj>(v, base, stride, g, 2 * P - g, -1);
        }
      },
      [&]() {
        if (bc_hi == DW_BC_PML) return;
        for (int64_t j = 0; j < P - 1; ++j) {
          int64_t const xh = nax - P + 1 + j;
          if (bc_hi == DW_BC_FREE)
            v[base + xh * stride] = T(0);
          else if (bc_hi == DW_BC_PERIODIC)
            bc_op<IsAdj>(v, base, stride, xh, P + 1 + j, +1);
          else
            bc_op<IsAdj>(v, base, stride, xh, P + m - 2 - j, -1);
        }
      });
}

/* ---- 4. Elastic off-row velocity ---------------------------------------- */
template <bool IsAdj, typename T>
DW_HOST_DEVICE void el_v_off_line(T* DW_RESTRICT v, int64_t base, int64_t nax,
                                  int64_t stride, int64_t P, int bc_lo,
                                  int bc_hi) {
  int64_t const m = nax - 2 * P + 1;
  bc_run_phases<IsAdj>(
      [&]() {
        if (bc_hi == DW_BC_RIGID)
          v[base + (nax - P) * stride] = T(0);
        else if (bc_hi == DW_BC_PERIODIC)
          bc_op<IsAdj>(v, base, stride, nax - P, P, +1);
      },
      [&]() {
        if (bc_lo == DW_BC_PML) return;
        for (int64_t g = 0; g < P; ++g) {
          if (bc_lo == DW_BC_FREE || (bc_lo == DW_BC_RIGID && g == P - 1))
            v[base + g * stride] = T(0);
          else if (bc_lo == DW_BC_PERIODIC)
            bc_op<IsAdj>(v, base, stride, g, m - 1 + g, +1);
          else
            bc_op<IsAdj>(v, base, stride, g, 2 * P - 2 - g, -1);
        }
      },
      [&]() {
        if (bc_hi == DW_BC_PML) return;
        for (int64_t j = 0; j < P - 1; ++j) {
          int64_t const xh = nax - P + 1 + j;
          if (bc_hi == DW_BC_FREE)
            v[base + xh * stride] = T(0);
          else if (bc_hi == DW_BC_PERIODIC)
            bc_op<IsAdj>(v, base, stride, xh, P + 1 + j, +1);
          else
            bc_op<IsAdj>(v, base, stride, xh, P + m - 2 - j, -1);
        }
      });
}

/* ---- 5. Elastic shear stress -------------------------------------------- */
template <bool IsAdj, typename T>
DW_HOST_DEVICE void el_shear_line(T* DW_RESTRICT s, int64_t base, int64_t nax,
                                  int64_t stride, int64_t P, int bc_lo,
                                  int bc_hi) {
  int64_t const m = nax - 2 * P + 1;
  bc_run_phases<IsAdj>(
      [&]() {
        if (bc_hi == DW_BC_PERIODIC)
          bc_op<IsAdj>(s, base, stride, nax - P, P, +1);
      },
      [&]() {
        if (bc_lo == DW_BC_PML) return;
        for (int64_t g = 0; g < P; ++g) {
          if (bc_lo == DW_BC_PERIODIC)
            bc_op<IsAdj>(s, base, stride, g, m - 1 + g, +1);
          else
            bc_op<IsAdj>(s, base, stride, g, 2 * P - 1 - g,
                         (bc_lo == DW_BC_FREE) ? -1 : +1);
        }
      },
      [&]() {
        if (bc_hi == DW_BC_PML) return;
        for (int64_t j = 0; j < P - 1; ++j) {
          int64_t const xh = nax - P + 1 + j;
          if (bc_hi == DW_BC_PERIODIC)
            bc_op<IsAdj>(s, base, stride, xh, P + 1 + j, +1);
          else if (bc_hi == DW_BC_FREE)
            bc_op<IsAdj>(s, base, stride, xh, P + m - 3 - j, -1);
          else
            bc_op<IsAdj>(s, base, stride, xh, P + m - 2 - j, +1);
        }
      });
}

template <bool IsAdj, typename T>
DW_HOST_DEVICE void dispatch_line_rule(int rule, T* DW_RESTRICT f, int64_t base,
                                       int64_t nax, int64_t stride, int64_t P,
                                       int bc_lo, int bc_hi) {
  switch (rule) {
    case DW_LINE_REG:
      reg_line<IsAdj>(f, base, nax, stride, P, bc_lo, bc_hi);
      break;
    case DW_LINE_STAG_P:
      stag_p_line<IsAdj>(f, base, nax, stride, P, bc_lo, bc_hi);
      break;
    case DW_LINE_STAG_V:
      stag_v_line<IsAdj>(f, base, nax, stride, P, bc_lo, bc_hi);
      break;
    case DW_LINE_EL_V_ON:
      el_v_on_line<IsAdj>(f, base, nax, stride, P, bc_lo, bc_hi);
      break;
    case DW_LINE_EL_V_OFF:
      el_v_off_line<IsAdj>(f, base, nax, stride, P, bc_lo, bc_hi);
      break;
    case DW_LINE_EL_SHEAR:
      el_shear_line<IsAdj>(f, base, nax, stride, P, bc_lo, bc_hi);
      break;
    default:
      break;
  }
}

template <typename T>
DW_HOST_DEVICE void apply_line_rule(int rule, int is_adj, T* DW_RESTRICT f,
                                    int64_t base, int64_t nax, int64_t stride,
                                    int64_t P, int bc_lo, int bc_hi) {
  if (!is_adj)
    dispatch_line_rule<false>(rule, f, base, nax, stride, P, bc_lo, bc_hi);
  else
    dispatch_line_rule<true>(rule, f, base, nax, stride, P, bc_lo, bc_hi);
}

/* ---- Generic kinematic guard-ring gathers (exact B^T o E^T o C^T) ------- */
/* Regular 2nd-derivative (plus optional C-PML 1st/2nd-derivative) guard
 * gather: adds exact spatial-operator transpose onto guard cells [0, P)
 * (if bc_lo != DW_BC_PML) and [nax - P, nax) (if bc_hi != DW_BC_PML), where q
 * is active on interior [P, nax - P). Including the PML terms keeps thin
 * domains with mixed non-PML + PML faces on the same axis exact. */
template <typename T>
DW_HOST_DEVICE void gather_reg_d2_line(
    T* DW_RESTRICT dst, const T* DW_RESTRICT q, const T* DW_RESTRICT b,
    const T* DW_RESTRICT db, const T* DW_RESTRICT psi,
    const T* DW_RESTRICT zeta, int64_t base, int64_t nax, int64_t stride,
    int64_t slab_base, int64_t slab_stride, int64_t slab_hi_beg,
    int64_t slab_shift, int64_t P, T rd, T rd2, int bc_lo, int bc_hi) {
  int64_t const i0 = P, i1 = nax - P;
  int const pi = (int)P;
  auto eval_m = [&](int64_t m, T& u1, T& u2) {
    T const qm = q[base + m * stride];
    if (!b) {
      u1 = T(0);
      u2 = qm;
      return;
    }
    T const bm = b[m];
    T const dbm = db ? db[m] : T(0);
    if (bm == T(0) && dbm == T(0)) {
      u1 = T(0);
      u2 = qm;
      return;
    }
    int64_t const ms = (m < slab_hi_beg) ? m : (m - slab_shift);
    int64_t const si = slab_base + ms * slab_stride;
    T const zval = (bm != T(0) && zeta) ? zeta[si] : T(0);
    T const pval = (bm != T(0) && psi) ? psi[si] : T(0);
    T const pt = (T(1) + bm) * qm + bm * zval;
    u1 = dbm * pt + bm * pval;
    u2 = (T(1) + bm) * pt;
  };
  if (bc_lo != DW_BC_PML) {
#ifdef __CUDACC__
#pragma unroll 1
#endif
    for (int64_t g = 0; g < P; ++g) {
      T acc2 = T(0), acc1 = T(0);
#ifdef __CUDACC__
#pragma unroll 1
#endif
      for (int64_t k = 1; k <= P; ++k) {
        int64_t const hi = g + k;
        if (hi >= i0 && hi < i1) {
          T u1, u2;
          eval_m(hi, u1, u2);
          acc2 += reg_d2_weight<T>(pi, (int)k) * u2;
          acc1 -= reg_d1_weight<T>(pi, (int)k) * u1;
        }
      }
      dst[base + g * stride] += rd2 * acc2 + rd * acc1;
    }
  }
  if (bc_hi != DW_BC_PML) {
#ifdef __CUDACC__
#pragma unroll 1
#endif
    for (int64_t g = nax - P; g < nax; ++g) {
      T acc2 = T(0), acc1 = T(0);
#ifdef __CUDACC__
#pragma unroll 1
#endif
      for (int64_t k = 1; k <= P; ++k) {
        int64_t const lo = g - k;
        if (lo >= i0 && lo < i1) {
          T u1, u2;
          eval_m(lo, u1, u2);
          acc2 += reg_d2_weight<T>(pi, (int)k) * u2;
          acc1 += reg_d1_weight<T>(pi, (int)k) * u1;
        }
      }
      dst[base + g * stride] += rd2 * acc2 + rd * acc1;
    }
  }
}

/* Generic staggered 1st-derivative guard gather (with optional C-PML / M-PML
 * weighting `(1 + b) * dual + b * mem`):
 * Forward operator wrote `dual_i` on [src_i0, src_i1) using:
 *   fwd_is_h1 == 1 (DIFF*H1): sum_q w[q] * (u[i + 1 + q] - u[i - q])
 *     => transpose at target y: sum_q w[q] * (dual[y - 1 - q] - dual[y + q])
 *   fwd_is_h1 == 0 (DIFF*1):  sum_q w[q] * (u[i + q] - u[i - 1 - q])
 *     => transpose at target y: sum_q w[q] * (dual[y - q] - dual[y + 1 + q])
 * Adds `scale * transpose` into dst at guard cells (and optionally node nax-P
 * when include_hi_edge == 1, i.e. target is half-node with interior [P,
 * nax-P)).
 */
template <typename T>
DW_HOST_DEVICE void gather_stag_line(
    T* DW_RESTRICT dst, const T* DW_RESTRICT dual, const T* DW_RESTRICT b_prof,
    const T* DW_RESTRICT mem, int64_t base, int64_t nax, int64_t stride,
    int64_t slab_base, int64_t slab_stride, int64_t slab_hi_beg,
    int64_t slab_shift, int64_t P, int64_t src_i0, int64_t src_i1,
    int fwd_is_h1, int include_hi_edge, int is_mpml, T scale, int bc_lo,
    int bc_hi) {
  int const pi = (int)P;
  auto dual_at = [&](int64_t c) -> T {
    T const d = dual[base + c * stride];
    if (!b_prof || !mem) return d;
    T const bv = is_mpml ? b_prof[base + c * stride] : b_prof[c];
    if (bv == T(0)) return d;
    int64_t const cs = (c < slab_hi_beg) ? c : (c - slab_shift);
    return (T(1) + bv) * d + bv * mem[slab_base + cs * slab_stride];
  };
  auto eval_y = [&](int64_t y) {
    T acc = T(0);
#ifdef __CUDACC__
#pragma unroll 1
#endif
    for (int64_t q = 0; q < P; ++q) {
      int64_t const ip = fwd_is_h1 ? (y - 1 - q) : (y - q);
      int64_t const im = fwd_is_h1 ? (y + q) : (y + 1 + q);
      T const wq = stag_weight<T>(pi, (int)q);
      if (ip >= src_i0 && ip < src_i1) acc += wq * dual_at(ip);
      if (im >= src_i0 && im < src_i1) acc -= wq * dual_at(im);
    }
    dst[base + y * stride] += scale * acc;
  };
  if (bc_lo != DW_BC_PML) {
#ifdef __CUDACC__
#pragma unroll 1
#endif
    for (int64_t g = 0; g < P; ++g) eval_y(g);
  }
  if (bc_hi != DW_BC_PML) {
    if (include_hi_edge) eval_y(nax - P);
#ifdef __CUDACC__
#pragma unroll 1
#endif
    for (int64_t j = 0; j < P - 1; ++j) eval_y(nax - P + 1 + j);
  }
}

} /* namespace dw */
#endif /* __cplusplus */

/* ---- Host-callable Layer B entry points (CPU + CUDA dispatch) ----------- */
#ifdef __cplusplus
extern "C" {
#endif

/* Apply a line rule along one axis (axis: 0=z, 1=y, 2=x) across one shot (CPU,
 * shot_idx >= 0) or all shots (CUDA, shot_idx == -1). */
int dw_bc_apply_axis(int is_cuda, int device_id, void* stream, int dtype,
                     int ndim, const int64_t dims[3], int64_t n_shots,
                     int64_t shot_idx, int64_t fd_pad, int axis, int rule,
                     int is_adj, int bc_lo, int bc_hi, void* field);

/* Apply a regular-grid guard fill or fold across all non-PML axes in canonical
 * order (forward: x, y, z; adjoint: z, y, x). */
int dw_bc_apply_all_axes(int is_cuda, int device_id, void* stream, int dtype,
                         int ndim, const int64_t dims[3], int64_t n_shots,
                         int64_t shot_idx, int64_t fd_pad, const int32_t bc[6],
                         int rule, int is_adj, void* field);

/* Apply elastic stress BCs (normal s[0..2] + shear s[3..5]) in canonical
 * forward or exact reverse adjoint order. */
int dw_bc_apply_elastic_s(int is_cuda, int device_id, void* stream, int dtype,
                          int ndim, const int64_t dims[3], int64_t n_shots,
                          int64_t shot_idx, int64_t fd_pad, const int32_t bc[6],
                          int is_adj, void* const* s_fields, int n_fields);

/* Apply elastic velocity BCs (v[0..2]) in canonical forward or exact reverse
 * adjoint order. */
int dw_bc_apply_elastic_v(int is_cuda, int device_id, void* stream, int dtype,
                          int ndim, const int64_t dims[3], int64_t n_shots,
                          int64_t shot_idx, int64_t fd_pad, const int32_t bc[6],
                          int is_adj, void* const* v_fields, int n_fields);

/* Regular 2nd-derivative (plus optional C-PML) guard gather along one axis. */
int dw_bc_gather_reg_d2(int is_cuda, int device_id, void* stream, int dtype,
                        int ndim, const int64_t dims[3], int64_t n_shots,
                        int64_t shot_idx, int64_t fd_pad, int axis, int bc_lo,
                        int bc_hi, double rd, double rd2, void* dst,
                        const void* q, const DwGatherPml* pml);

/* Staggered 1st-derivative guard gather along one axis (other axes bounded by
 * [o_lo, o_hi) so only active dual cells are read; optional PML weighting). */
int dw_bc_gather_stag(int is_cuda, int device_id, void* stream, int dtype,
                      int ndim, const int64_t dims[3], int64_t n_shots,
                      int64_t shot_idx, int64_t fd_pad, int axis,
                      const int64_t box_lo[3], const int64_t box_hi[3],
                      int fwd_is_h1, int include_hi_edge, int bc_lo, int bc_hi,
                      double scale, void* dst, const void* dual,
                      const DwGatherPml* pml);

/* Sparse source scatter-add and receiver gather (supports single field or
 * pressure trace over up to 3 normal-stress fields!). */
int dw_scatter_add(int is_cuda, int device_id, void* stream, int dtype,
                   int64_t n_shots, int64_t shot_idx, int64_t shot_numel,
                   int64_t n_per_shot, int64_t t_offset,
                   const int64_t* locations, const void* amplitudes,
                   double scale, void* field);

int dw_gather(int is_cuda, int device_id, void* stream, int dtype,
              int64_t n_shots, int64_t shot_idx, int64_t shot_numel,
              int64_t n_per_shot, int64_t t_offset, const int64_t* locations,
              void* amplitudes, double scale, const void* field);

int dw_scatter_add_trace(int is_cuda, int device_id, void* stream, int dtype,
                         int ndim, int64_t n_shots, int64_t shot_idx,
                         int64_t shot_numel, int64_t n_per_shot,
                         int64_t t_offset, const int64_t* locations,
                         const void* amplitudes, double scale, void* s0,
                         void* s1, void* s2);

int dw_gather_trace(int is_cuda, int device_id, void* stream, int dtype,
                    int ndim, int64_t n_shots, int64_t shot_idx,
                    int64_t shot_numel, int64_t n_per_shot, int64_t t_offset,
                    const int64_t* locations, void* amplitudes, double scale,
                    const void* s0, const void* s1, const void* s2);

/* Negate an array in place (scalar wfp sign flip at backward chunk boundaries).
 */
int dw_negate_buf(int is_cuda, int device_id, void* stream, int dtype,
                  int64_t numel, void* buf);

/* Zero an array (or per-shot slice). */
int dw_zero_buf(int is_cuda, int device_id, void* stream, int dtype,
                int64_t numel, void* buf);

/* Reduce per-shot gradient scratch [n_shots, shot_numel] into grad_dst
 * [shot_numel] on CPU or CUDA. */
int dw_reduce_shots_grad(int is_cuda, int device_id, void* stream, int dtype,
                         void* grad_dst, const void* grad_shots,
                         int64_t n_shots, int64_t shot_numel);

#ifdef __cplusplus
}

/* Shared CUDA multi-shot gradient scratch reduction across all 3 drivers. */
template <typename T, typename MultFn>
static inline int dw_reduce_bwd_scratch_cuda(const DwCall* call,
                                             int64_t shot_numel,
                                             int64_t r_lstride,
                                             MultFn&& mult_for_model) {
  const DwGrid& G = call->grid;
  if (!G.is_cuda || G.n_shots <= 1 || !call->grad_thread_scratch ||
      !call->grad_model)
    return 0;
  int rc = 0;
  for (int m = 0; m < call->n_model && rc == 0; ++m) {
    if (((call->model_batched_mask >> m) & 1u) != 0u) continue;
    if (((call->model_grad_mask >> m) & 1u) == 0u) continue;
    if (!call->grad_thread_scratch[m] || !call->grad_model[m]) continue;
    int64_t const mult = mult_for_model(m);
    if (mult <= 0) continue;
    for (int64_t l = 0; l < mult && rc == 0; ++l) {
      T* dst_l = (T*)call->grad_model[m] + l * shot_numel;
      const T* src_l = (const T*)call->grad_thread_scratch[m] + l * r_lstride;
      rc = dw_reduce_shots_grad(1, G.device_id, G.stream, G.dtype, dst_l, src_l,
                                G.n_shots, shot_numel);
    }
  }
  return rc;
}
#endif

#endif /* DW_BOUNDARY_H */
