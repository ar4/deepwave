/* dw_nodal.cu — CUDA nodal wave-equation kernels (scalar, scalar_born).
 *
 * Compiled per (DW_DTYPE, DW_ACC):
 *   DW_DTYPE=0 -> nodal_f32_a{2,4,6,8}.fatbin (SASS + PTX)
 *   DW_DTYPE=1 -> nodal_f64_a{2,4,6,8}.fatbin (PTX-only)
 *
 * Features:
 *   - 2.5D Z-streaming + XY SMEM 3D forward and fused 3D backward (zero q
 *     DRAM round-trip when !has_bc).
 *   - Exact FD-halo masking in diff2_q when pml_width == 0.
 *   - Full grid-stride Y and Z loops (safe for ny > 65535 and arbitrary shots).
 */
#ifndef DW_ACC
#error "DW_ACC must be defined to 2, 4, 6, or 8"
#endif
#ifndef DW_DTYPE
#error "DW_DTYPE must be defined to 0 (f32) or 1 (f64)"
#endif

#include <stdint.h>

#include "dw_cuda_common.h"
#include "dw_nodal.h"
#include "dw_stencils.h"

#if DW_DTYPE == 0
using DwReal = float;
#define DW_FN(base) base##_f32
#define DW_FN_2D(base) base##_f32_2d
#define DW_LB_STD 256
#define DW_LB_BWD 256, 4
#else
using DwReal = double;
#define DW_FN(base) base##_f64
#define DW_FN_2D(base) base##_f64_2d
#define DW_LB_STD 128
#define DW_LB_BWD 128
#endif

namespace {

template <int Acc, typename T>
__device__ __forceinline__ T nodal_fwd_axis(
    const T* __restrict__ wfc, const T* __restrict__ psi, T* __restrict__ psin,
    T* __restrict__ zeta, const T* __restrict__ a, const T* __restrict__ b,
    const T* __restrict__ db, int64_t c, int64_t pml_lo, int64_t pml_hi,
    int64_t i, int64_t s, T rd, T rd2, const DwPmlSlab& slab, int ax,
    int64_t shot, int64_t z, int64_t y, int64_t x, int64_t ny, int64_t nx) {
  if (c < pml_lo || c >= pml_hi) {
    int64_t const si = dw_slab_i(slab, ax, shot, z, y, x, ny, nx);
    T const d1 = dw::diff1<Acc>(wfc, i, s, rd);
    T const b0 = b[c], a0 = a[c];
    T const tmp = (T(1) + b0) * dw::diff2<Acc>(wfc, i, s, rd2) + db[c] * d1 +
                  dw::diff1_prod<Acc>(a, psi, c, si, s, rd);
    T const out = (T(1) + b0) * tmp + a0 * zeta[si];
    psin[si] = b0 * d1 + a0 * psi[si];
    zeta[si] = b0 * tmp + a0 * zeta[si];
    return out;
  }
  return dw::diff2<Acc>(wfc, i, s, rd2);
}

/* ---- 1a. Forward (1D/2D/3D) --------------------------------------------- */
template <int Acc, typename T, bool Only2D>
__device__ __forceinline__ void nodal_fwd_gpu_impl(DwNodalFwdParams<T> P) {
  int64_t const sy = P.nx, sz = P.ny * P.nx;
  const T* __restrict__ wfc = P.wfc;
  T* __restrict__ wfp = P.wfp;
  const T* __restrict__ v = P.v;

  DW_GPU_LOOP_BEGIN(Only2D)
  int64_t const j = Only2D ? (y * sy + x) : (z * sz + y * sy + x);
  int64_t const i = shot * P.shot_numel + j;
  T w = T(0);
  if constexpr (!Only2D) {
    if (P.ndim >= 3) {
      w += nodal_fwd_axis<Acc>(wfc, P.psiz, P.psizn, P.zetaz, P.az, P.bz, P.dbz,
                               z, P.pml_z0, P.pml_z1, i, sz, P.rdz, P.rdz2,
                               P.slab, 0, shot, z, y, x, P.ny, P.nx);
    }
  }
  if (Only2D || P.ndim >= 2) {
    w += nodal_fwd_axis<Acc>(wfc, P.psiy, P.psiyn, P.zetay, P.ay, P.by, P.dby,
                             y, P.pml_y0, P.pml_y1, i, sy, P.rdy, P.rdy2,
                             P.slab, 1, shot, Only2D ? 0 : z, y, x, P.ny, P.nx);
  }
  w += nodal_fwd_axis<Acc>(wfc, P.psix, P.psixn, P.zetax, P.ax, P.bx, P.dbx, x,
                           P.pml_x0, P.pml_x1, i, 1, P.rdx, P.rdx2, P.slab, 2,
                           shot, Only2D ? 0 : z, y, x, P.ny, P.nx);
  if (P.w_bg_out) P.w_bg_out[i] = w;
  if (wfp && v) {
    T const vs = v[P.v_batched ? i : j];
    if (P.store_mode_scale == 1 && P.w_store)
      P.w_store[i] = T(2) * vs * P.dt2 * w;
    else if (P.store_mode_scale == 2 && P.w_store)
      P.w_store[i] = w;
    T val = vs * vs * P.dt2 * w + T(2) * wfc[i] - wfp[i];
    if constexpr (!Only2D) {
      if (P.extra_w && P.scatter) {
        T const sc = P.scatter[P.sc_batched ? i : j];
        val += T(2) * vs * sc * P.dt2 * P.extra_w[i];
      }
    }
    wfp[i] = val;
  }
  DW_GPU_LOOP_END
}

/* ---- 1b. Fused scalar_born Forward (zero w_bg DRAM round-trip!) --------- */
template <int Acc, typename T, bool Only2D>
__device__ __forceinline__ void nodal_born_fwd_gpu_impl(
    DwNodalBornFwdParams<T> P) {
  int64_t const sy = P.nx, sz = P.ny * P.nx;
  const T* __restrict__ wfc_bg = P.wfc_bg;
  T* __restrict__ wfp_bg = P.wfp_bg;
  const T* __restrict__ wfc_sc = P.wfc_sc;
  T* __restrict__ wfp_sc = P.wfp_sc;
  const T* __restrict__ v = P.v;
  const T* __restrict__ sc_arr = P.scatter;

  DW_GPU_LOOP_BEGIN(Only2D)
  int64_t const j = Only2D ? (y * sy + x) : (z * sz + y * sy + x);
  int64_t const i = shot * P.shot_numel + j;
  T w_bg = T(0), w_sc = T(0);
  if constexpr (!Only2D) {
    if (P.ndim >= 3) {
      w_bg +=
          nodal_fwd_axis<Acc>(wfc_bg, P.psiz_bg, P.psizn_bg, P.zetaz_bg, P.az,
                              P.bz, P.dbz, z, P.pml_z0, P.pml_z1, i, sz, P.rdz,
                              P.rdz2, P.slab, 0, shot, z, y, x, P.ny, P.nx);
      w_sc +=
          nodal_fwd_axis<Acc>(wfc_sc, P.psiz_sc, P.psizn_sc, P.zetaz_sc, P.az,
                              P.bz, P.dbz, z, P.pml_z0, P.pml_z1, i, sz, P.rdz,
                              P.rdz2, P.slab, 0, shot, z, y, x, P.ny, P.nx);
    }
  }
  if (Only2D || P.ndim >= 2) {
    w_bg +=
        nodal_fwd_axis<Acc>(wfc_bg, P.psiy_bg, P.psiyn_bg, P.zetay_bg, P.ay,
                            P.by, P.dby, y, P.pml_y0, P.pml_y1, i, sy, P.rdy,
                            P.rdy2, P.slab, 1, shot, z, y, x, P.ny, P.nx);
    w_sc +=
        nodal_fwd_axis<Acc>(wfc_sc, P.psiy_sc, P.psiyn_sc, P.zetay_sc, P.ay,
                            P.by, P.dby, y, P.pml_y0, P.pml_y1, i, sy, P.rdy,
                            P.rdy2, P.slab, 1, shot, z, y, x, P.ny, P.nx);
  }
  w_bg += nodal_fwd_axis<Acc>(wfc_bg, P.psix_bg, P.psixn_bg, P.zetax_bg, P.ax,
                              P.bx, P.dbx, x, P.pml_x0, P.pml_x1, i, 1, P.rdx,
                              P.rdx2, P.slab, 2, shot, z, y, x, P.ny, P.nx);
  w_sc += nodal_fwd_axis<Acc>(wfc_sc, P.psix_sc, P.psixn_sc, P.zetax_sc, P.ax,
                              P.bx, P.dbx, x, P.pml_x0, P.pml_x1, i, 1, P.rdx,
                              P.rdx2, P.slab, 2, shot, z, y, x, P.ny, P.nx);

  T const vs = v[P.v_batched ? i : j];
  T const sc = sc_arr[P.sc_batched ? i : j];
  T const v2dt2 = vs * vs * P.dt2;
  if (P.w_store_bg) P.w_store_bg[i] = w_bg;
  if (P.w_store_sc) P.w_store_sc[i] = w_sc;
  wfp_bg[i] = v2dt2 * w_bg + T(2) * wfc_bg[i] - wfp_bg[i];
  wfp_sc[i] = v2dt2 * w_sc + T(2) * vs * sc * P.dt2 * w_bg + T(2) * wfc_sc[i] -
              wfp_sc[i];
  DW_GPU_LOOP_END
}

/* ---- 2a. Backward PML Axis Helper --------------------------------------- */
template <int Acc, typename T, typename QAtK>
__device__ __forceinline__ void nodal_bwd_pml_axis_fn(
    QAtK&& q_at_k, const T* __restrict__ psi, const T* __restrict__ zeta,
    const T* __restrict__ a, const T* __restrict__ b, const T* __restrict__ db,
    int64_t c, int64_t i, int64_t s, T rd, T rd2, T& w, T& psin_out,
    T& zetan_out) {
  T const b0 = b[c];
  T const a0 = a[c];
  T const q0 = q_at_k(0);
  T const z0 = zeta[i];
  T const pt0 = (T(1) + b0) * q0 + b0 * z0;
  T const ut2_0 = (T(1) + b0) * pt0;

  T d1_pt = T(0), d1_ut1 = T(0), d2_ut2 = T(0);
  auto tap = [&](int k, T c1, T c2) {
    T const bp = b[c + k], bm = b[c - k];
    T const ptp = (T(1) + bp) * q_at_k(k) + bp * zeta[i + k * s];
    T const ptm = (T(1) + bm) * q_at_k(-k) + bm * zeta[i - k * s];
    d1_pt += c1 * (ptp - ptm);
    T const ut1p = db[c + k] * ptp + bp * psi[i + k * s];
    T const ut1m = db[c - k] * ptm + bm * psi[i - k * s];
    d1_ut1 += c1 * (ut1p - ut1m);
    T const ut2p = (T(1) + bp) * ptp;
    T const ut2m = (T(1) + bm) * ptm;
    d2_ut2 += c2 * ((ut2p - ut2_0) + (ut2m - ut2_0));
  };

#pragma unroll
  for (int k = 1; k <= Acc / 2; ++k) {
    tap(k, dw::reg_d1_weight<T>(Acc / 2, k), dw::reg_d2_weight<T>(Acc / 2, k));
  }

  w += -d1_ut1 * rd + d2_ut2 * rd2;
  psin_out = -a0 * (d1_pt * rd) + a0 * psi[i];
  zetan_out = a0 * q0 + a0 * z0;
}

template <int Acc, typename T>
__device__ __forceinline__ void nodal_bwd_pml_axis(
    const T* __restrict__ q, const T* __restrict__ psi,
    const T* __restrict__ zeta, const T* __restrict__ a,
    const T* __restrict__ b, const T* __restrict__ db, int64_t c, int64_t i,
    int64_t si, int64_t s, T rd, T rd2, T& w, T& psin_out, T& zetan_out) {
  nodal_bwd_pml_axis_fn<Acc>([&](int k) -> T { return q[i + (int64_t)k * s]; },
                             psi, zeta, a, b, db, c, si, s, rd, rd2, w,
                             psin_out, zetan_out);
}

/* ---- 2b. Fused Scalar / Born Backward (Exact FD-halo mask for pml=0!) --- */
template <int Acc, typename T, bool Only2D, int BornMode>
__device__ __forceinline__ void nodal_bwd_fused_gpu_impl(
    DwNodalBwdFusedParams<T> P) {
  constexpr int64_t R = Acc / 2;
  int64_t const sy = P.nx, sz = P.ny * P.nx;
  const T* __restrict__ wfc = P.wfc;
  T* __restrict__ wfp = P.wfp;
  const T* __restrict__ wfc_sc = P.wfc_sc;
  const T* __restrict__ v_all = P.v;
  const T* __restrict__ sc_all = P.scatter;
  T const dt2 = P.dt2;

  if constexpr (BornMode == 2) {
    if (sc_all == nullptr || wfc_sc == nullptr) return;
  }
  DW_GPU_LOOP_BEGIN(Only2D)

  int64_t const j = Only2D ? (y * sy + x) : (z * sz + y * sy + x);
  int64_t const i = shot * P.shot_numel + j;
  const T* __restrict__ v_shot =
      P.v_batched ? (v_all + shot * P.shot_numel) : v_all;
  const T* __restrict__ sc_shot =
      (BornMode == 2) ? (P.sc_batched ? (sc_all + shot * P.shot_numel) : sc_all)
                      : nullptr;

  auto q_at = [&](int64_t off) -> T {
    T const vs = v_shot[j + off];
    T qv = vs * vs * dt2 * wfc[i + off];
    if constexpr (BornMode == 2) {
      qv += T(2) * vs * sc_shot[j + off] * dt2 * wfc_sc[i + off];
    }
    return qv;
  };
  T const q0 = q_at(0);

  auto diff2_q_plain = [&](int64_t s, T rd2) -> T {
    return dw::diff2_fn<Acc, T>(
        [&](int k) -> T { return q_at((int64_t)k * s); }, q0, rd2);
  };

  /* Exact halo-masked diff2_q: when pml_width == 0, cells within R of the
   * boundary take the interior branch and MUST zero FD halo taps! */
  auto diff2_q_masked = [&](int64_t coord, int64_t n_ax, int64_t s,
                            T rd2) -> T {
    if (coord >= 2 * R && coord < n_ax - 2 * R) return diff2_q_plain(s, rd2);
    return dw::diff2_fn<Acc, T>(
        [&](int k) -> T {
          int64_t const cc = coord + (int64_t)k;
          if (cc < R || cc >= n_ax - R) return T(0);
          return q_at((int64_t)k * s);
        },
        q0, rd2);
  };

  bool const strict_int =
      (x >= P.pml_x0 && x < P.pml_x1 && x >= 2 * R && x < P.nx - 2 * R) &&
      ((!Only2D && P.ndim < 2) ||
       (y >= P.pml_y0 && y < P.pml_y1 && y >= 2 * R && y < P.ny - 2 * R)) &&
      (Only2D || P.ndim < 3 ||
       (z >= P.pml_z0 && z < P.pml_z1 && z >= 2 * R && z < P.nz - 2 * R));

  T w = T(0);
  if (strict_int) {
    if constexpr (!Only2D) {
      if (P.ndim >= 3) w += diff2_q_plain(sz, P.rdz2);
    }
    if (Only2D || P.ndim >= 2) w += diff2_q_plain(sy, P.rdy2);
    w += diff2_q_plain(1, P.rdx2);
  } else {
    if constexpr (!Only2D) {
      if (P.ndim >= 3) {
        if (z < P.pml_z0 || z >= P.pml_z1) {
          int64_t const si = dw_slab_i(P.slab, 0, shot, z, y, x, P.ny, P.nx);
          nodal_bwd_pml_axis_fn<Acc>(
              [&](int k) -> T {
                int64_t const cc = z + (int64_t)k;
                if (cc < R || cc >= P.nz - R) return T(0);
                return q_at((int64_t)k * sz);
              },
              P.psiz, P.zetaz, P.az, P.bz, P.dbz, z, si, sz, P.rdz, P.rdz2, w,
              P.psizn[si], P.zetazn[si]);
        } else {
          w += diff2_q_masked(z, P.nz, sz, P.rdz2);
        }
      }
    }
    if (Only2D || P.ndim >= 2) {
      if (y < P.pml_y0 || y >= P.pml_y1) {
        int64_t const si = dw_slab_i(P.slab, 1, shot, z, y, x, P.ny, P.nx);
        nodal_bwd_pml_axis_fn<Acc>(
            [&](int k) -> T {
              int64_t const cc = y + (int64_t)k;
              if (cc < R || cc >= P.ny - R) return T(0);
              return q_at((int64_t)k * sy);
            },
            P.psiy, P.zetay, P.ay, P.by, P.dby, y, si, sy, P.rdy, P.rdy2, w,
            P.psiyn[si], P.zetayn[si]);
      } else {
        w += diff2_q_masked(y, P.ny, sy, P.rdy2);
      }
    }
    if (x < P.pml_x0 || x >= P.pml_x1) {
      int64_t const si = dw_slab_i(P.slab, 2, shot, z, y, x, P.ny, P.nx);
      nodal_bwd_pml_axis_fn<Acc>(
          [&](int k) -> T {
            int64_t const cc = x + (int64_t)k;
            if (cc < R || cc >= P.nx - R) return T(0);
            return q_at((int64_t)k);
          },
          P.psix, P.zetax, P.ax, P.bx, P.dbx, x, si, 1, P.rdx, P.rdx2, w,
          P.psixn[si], P.zetaxn[si]);
    } else {
      w += diff2_q_masked(x, P.nx, 1, P.rdx2);
    }
  }

  T const u = wfc[i];
  wfp[i] = w + T(2) * u - wfp[i];
  if (P.do_grad_v && P.grad_v) {
    T g;
    if constexpr (BornMode == 0) {
      g = u * P.w_store[i] * P.sr;
    } else if constexpr (BornMode == 1) {
      g = T(2) * v_shot[j] * dt2 * u * P.w_store[i] * P.sr;
    } else {
      T const vs = v_shot[j];
      T const sc = sc_shot[j];
      T const wb = P.w_store ? P.w_store[i] : T(0);
      T const ws = P.wsc_store ? P.wsc_store[i] : T(0);
      T const usc = wfc_sc[i];
      g = (T(2) * vs * dt2 * u * wb + T(2) * sc * dt2 * usc * wb +
           T(2) * vs * dt2 * usc * ws) *
          P.sr;
    }
    dw_acc_grad(P.grad_v, i, j, P.grad_v_per_shot, P.n_shots, g);
  }
  DW_GPU_LOOP_END
}

/* ---- 2c. Unfused Backward (has_bc / ops.laplacian_cpml) ----------------- */
template <int Acc, typename T>
__device__ __forceinline__ void nodal_bwd_gpu_impl(DwNodalBwdParams<T> P) {
  int64_t const sy = P.nx, sz = P.ny * P.nx;
  const T* __restrict__ q = P.q;
  DW_GPU_LOOP_BEGIN(false)
  int64_t const i = shot * P.shot_numel + z * sz + y * sy + x;
  T w = T(0);
  if (P.ndim >= 3) {
    if (z < P.pml_z0 || z >= P.pml_z1) {
      int64_t const si = dw_slab_i(P.slab, 0, shot, z, y, x, P.ny, P.nx);
      nodal_bwd_pml_axis<Acc>(q, P.psiz, P.zetaz, P.az, P.bz, P.dbz, z, i, si,
                              sz, P.rdz, P.rdz2, w, P.psizn[si], P.zetazn[si]);
    } else {
      w += dw::diff2<Acc>(q, i, sz, P.rdz2);
    }
  }
  if (P.ndim >= 2) {
    if (y < P.pml_y0 || y >= P.pml_y1) {
      int64_t const si = dw_slab_i(P.slab, 1, shot, z, y, x, P.ny, P.nx);
      nodal_bwd_pml_axis<Acc>(q, P.psiy, P.zetay, P.ay, P.by, P.dby, y, i, si,
                              sy, P.rdy, P.rdy2, w, P.psiyn[si], P.zetayn[si]);
    } else {
      w += dw::diff2<Acc>(q, i, sy, P.rdy2);
    }
  }
  if (x < P.pml_x0 || x >= P.pml_x1) {
    int64_t const si = dw_slab_i(P.slab, 2, shot, z, y, x, P.ny, P.nx);
    nodal_bwd_pml_axis<Acc>(q, P.psix, P.zetax, P.ax, P.bx, P.dbx, x, i, si, 1,
                            P.rdx, P.rdx2, w, P.psixn[si], P.zetaxn[si]);
  } else {
    w += dw::diff2<Acc>(q, i, 1, P.rdx2);
  }
  P.wfp[i] = w + T(2) * P.wfc[i] - P.wfp[i];
  DW_GPU_LOOP_END
}

/* ---- 1c. Unified 2.5D Z-Streaming + XY SMEM 3D Forward ------------------ */
template <int Acc, typename T>
__device__ __forceinline__ T nodal_fwd_axis_buf(
    const T* __restrict__ buf, int64_t b_idx, int64_t b_stride,
    const T* __restrict__ psi, T* __restrict__ psin, T* __restrict__ zeta,
    const T* __restrict__ a, const T* __restrict__ b, const T* __restrict__ db,
    int64_t c, int64_t pml_lo, int64_t pml_hi, int64_t s, T rd, T rd2,
    const DwPmlSlab& slab, int ax, int64_t shot, int64_t z, int64_t y,
    int64_t x, int64_t ny, int64_t nx) {
  if (c < pml_lo || c >= pml_hi) {
    int64_t const si = dw_slab_i(slab, ax, shot, z, y, x, ny, nx);
    T const d1 = dw::diff1<Acc>(buf, b_idx, b_stride, rd);
    T const b0 = b[c], a0 = a[c];
    T const tmp = (T(1) + b0) * dw::diff2<Acc>(buf, b_idx, b_stride, rd2) +
                  db[c] * d1 + dw::diff1_prod<Acc>(a, psi, c, si, s, rd);
    T const out = (T(1) + b0) * tmp + a0 * zeta[si];
    psin[si] = b0 * d1 + a0 * psi[si];
    zeta[si] = b0 * tmp + a0 * zeta[si];
    return out;
  }
  return dw::diff2<Acc>(buf, b_idx, b_stride, rd2);
}

template <int Acc, typename T>
__device__ __forceinline__ void nodal_bwd_pml_axis_buf(
    const T* __restrict__ qbuf, int64_t q_idx, int64_t q_stride,
    const T* __restrict__ psi, const T* __restrict__ zeta,
    const T* __restrict__ a, const T* __restrict__ b, const T* __restrict__ db,
    int64_t c, int64_t i, int64_t s, T rd, T rd2, T& w, T& psin_out,
    T& zetan_out) {
  nodal_bwd_pml_axis_fn<Acc>(
      [&](int k) -> T { return qbuf[q_idx + (int64_t)k * q_stride]; }, psi,
      zeta, a, b, db, c, i, s, rd, rd2, w, psin_out, zetan_out);
}

template <int Acc, typename T>
__device__ __forceinline__ void nodal_fwd_3d_gpu_impl(DwNodalFwdParams<T> P) {
  constexpr int R = Acc / 2;
  constexpr int SX = 32 + 2 * R + 1;
  constexpr int SY = 8 + 2 * R;
  __shared__ T smem[SY][SX];

  int const tx = (int)threadIdx.x;
  int const ty = (int)threadIdx.y;
  int64_t const bx0 = (int64_t)blockIdx.x * 32 + P.x0;
  int64_t const x = bx0 + tx;
  int64_t const sy = P.nx, sz = P.ny * P.nx;
  int64_t const nz_box = P.z1 - P.z0;
  int64_t const nz_chunks = (nz_box + 31) >> 5;
  int64_t const z_lim = nz_chunks * P.n_shots;
  int64_t const ny_tiles = (P.y1 - P.y0 + 7) >> 3;

  for (int64_t by_tile = (int64_t)blockIdx.y; by_tile < ny_tiles;
       by_tile += (int64_t)gridDim.y) {
    int64_t const by0 = by_tile * 8 + P.y0;
    int64_t const y = by0 + ty;
    bool const in_xy = (x < P.x1) && (y < P.y1);
    bool const in_pad_xy = !in_xy && (x < P.nx) && (y < P.ny);
    bool const blk_xy_int = (bx0 >= P.pml_x0) && (bx0 + 32 <= P.pml_x1) &&
                            (by0 >= P.pml_y0) && (by0 + 8 <= P.pml_y1);
    int64_t const xy_off = y * sy + x;

    for (int64_t cz = (int64_t)blockIdx.z; cz < z_lim;
         cz += (int64_t)gridDim.z) {
      int64_t const shot = (P.n_shots == 1) ? 0 : (cz / nz_chunks);
      int64_t const zc = cz - shot * nz_chunks;
      int64_t const zb0 = P.z0 + (zc << 5);
      int64_t const zb1 = (zb0 + 32 < P.z1) ? (zb0 + 32) : P.z1;
      int64_t const sh_off = shot * P.shot_numel;

      const T* __restrict__ wfc_s = P.wfc + sh_off;
      T* __restrict__ wfp_s = P.wfp ? (P.wfp + sh_off) : nullptr;
      T* __restrict__ wst_s = P.w_store ? (P.w_store + sh_off) : nullptr;
      T* __restrict__ wbg_s = P.w_bg_out ? (P.w_bg_out + sh_off) : nullptr;
      const T* __restrict__ v_s =
          P.v ? (P.v_batched ? (P.v + sh_off) : P.v) : nullptr;
      const T* __restrict__ sc_s =
          (P.extra_w && P.scatter)
              ? (P.sc_batched ? (P.scatter + sh_off) : P.scatter)
              : nullptr;
      const T* __restrict__ ew_s = P.extra_w ? (P.extra_w + sh_off) : nullptr;

      T zp[2 * R + 1];
      if (in_xy) {
#pragma unroll
        for (int r = 0; r < 2 * R; ++r) {
          zp[r] = wfc_s[(zb0 - R + r) * sz + xy_off];
        }
      }

      for (int64_t z = zb0; z < zb1; ++z) {
        int64_t const z_off = z * sz;
        if (in_xy) {
          zp[2 * R] = wfc_s[(z + R) * sz + xy_off];
          smem[ty + R][tx + R] = zp[R];
        } else if (in_pad_xy) {
          smem[ty + R][tx + R] = wfc_s[z_off + xy_off];
        }
        if (ty < R && x < P.x1) {
          smem[ty][tx + R] = wfc_s[z_off + (by0 - R + ty) * sy + x];
          int64_t const yhi = by0 + 8 + ty;
          if (yhi < P.ny)
            smem[ty + 8 + R][tx + R] = wfc_s[z_off + yhi * sy + x];
        }
        if (tx < R && y < P.y1) {
          smem[ty + R][tx] = wfc_s[z_off + y * sy + (bx0 - R + tx)];
          int64_t const xhi = bx0 + 32 + tx;
          if (xhi < P.nx)
            smem[ty + R][tx + 32 + R] = wfc_s[z_off + y * sy + xhi];
        }
        __syncthreads();

        if (in_xy) {
          int64_t const j = z_off + xy_off;
          T w;
          if (blk_xy_int && z >= P.pml_z0 && z < P.pml_z1) {
            w = dw::diff2<Acc>(&smem[ty + R][0], tx + R, 1, P.rdx2) +
                dw::diff2<Acc>(&smem[0][0], (ty + R) * SX + (tx + R), SX,
                               P.rdy2) +
                dw::diff2<Acc>(zp, R, 1, P.rdz2);
          } else {
            w = nodal_fwd_axis_buf<Acc>(zp, R, 1, P.psiz, P.psizn, P.zetaz,
                                        P.az, P.bz, P.dbz, z, P.pml_z0,
                                        P.pml_z1, sz, P.rdz, P.rdz2, P.slab, 0,
                                        shot, z, y, x, P.ny, P.nx) +
                nodal_fwd_axis_buf<Acc>(
                    &smem[0][0], (ty + R) * SX + (tx + R), SX, P.psiy, P.psiyn,
                    P.zetay, P.ay, P.by, P.dby, y, P.pml_y0, P.pml_y1, sy,
                    P.rdy, P.rdy2, P.slab, 1, shot, z, y, x, P.ny, P.nx) +
                nodal_fwd_axis_buf<Acc>(&smem[ty + R][0], tx + R, 1, P.psix,
                                        P.psixn, P.zetax, P.ax, P.bx, P.dbx, x,
                                        P.pml_x0, P.pml_x1, 1, P.rdx, P.rdx2,
                                        P.slab, 2, shot, z, y, x, P.ny, P.nx);
          }
          if (wbg_s) wbg_s[j] = w;
          if (wfp_s && v_s) {
            T const vs = v_s[j];
            if (P.store_mode_scale == 1 && wst_s)
              wst_s[j] = T(2) * vs * P.dt2 * w;
            else if (P.store_mode_scale == 2 && wst_s)
              wst_s[j] = w;
            T val = vs * vs * P.dt2 * w + T(2) * zp[R] - wfp_s[j];
            if (ew_s && sc_s) val += T(2) * vs * sc_s[j] * P.dt2 * ew_s[j];
            wfp_s[j] = val;
          }
#pragma unroll
          for (int r = 0; r < 2 * R; ++r) zp[r] = zp[r + 1];
        }
        __syncthreads();
      }
    }
  }
}

/* ---- 2e. Unified 2D XY Shared-Memory Backward (Int + PML!) -------------- */
template <int Acc, typename T>
__device__ __forceinline__ void nodal_bwd_2d_gpu_impl(
    DwNodalBwdFusedParams<T> P) {
  constexpr int R = Acc / 2;
  constexpr int SX = 32 + 2 * R + 1;
  constexpr int SY = 8 + 2 * R;
  __shared__ T smem[SY][SX];

  int const tx = (int)threadIdx.x;
  int const ty = (int)threadIdx.y;
  int64_t const bx0 = (int64_t)blockIdx.x * 32 + P.x0;
  int64_t const x = bx0 + tx;
  int64_t const sy = P.nx;
  int64_t const ny_tiles = (P.y1 - P.y0 + 7) >> 3;
  T const dt2 = P.dt2;

  for (int64_t by_tile = (int64_t)blockIdx.y; by_tile < ny_tiles;
       by_tile += (int64_t)gridDim.y) {
    int64_t const by0 = by_tile * 8 + P.y0;
    int64_t const y = by0 + ty;
    bool const in_xy = (x < P.x1) && (y < P.y1);
    bool const blk_xy_int = (bx0 >= P.pml_x0) && (bx0 + 32 <= P.pml_x1) &&
                            (by0 >= P.pml_y0) && (by0 + 8 <= P.pml_y1);
    int64_t const j = y * sy + x;

    for (int64_t shot = (int64_t)blockIdx.z; shot < P.n_shots;
         shot += (int64_t)gridDim.z) {
      int64_t const sh_off = shot * P.shot_numel;
      const T* __restrict__ wfc_s = P.wfc + sh_off;
      T* __restrict__ wfp_s = P.wfp + sh_off;
      const T* __restrict__ v_s = P.v_batched ? (P.v + sh_off) : P.v;
      const T* __restrict__ ws_s = P.w_store ? (P.w_store + sh_off) : nullptr;
      T* __restrict__ gv_s =
          (P.do_grad_v && P.grad_v)
              ? (P.grad_v_per_shot ? (P.grad_v + sh_off) : P.grad_v)
              : nullptr;

      auto q_at = [&](int64_t jj) -> T {
        T const vs = v_s[jj];
        return vs * vs * dt2 * wfc_s[jj];
      };

      T u = T(0);
      if (in_xy) {
        u = wfc_s[j];
        T const vs = v_s[j];
        smem[ty + R][tx + R] = vs * vs * dt2 * u;
      } else {
        smem[ty + R][tx + R] = T(0);
      }
      if (ty < R && x < P.x1) {
        int64_t const ylo = by0 - R + ty;
        smem[ty][tx + R] = (ylo >= P.y0) ? q_at(ylo * sy + x) : T(0);
        int64_t const yhi = by0 + 8 + ty;
        smem[ty + 8 + R][tx + R] = (yhi < P.y1) ? q_at(yhi * sy + x) : T(0);
      }
      if (tx < R && y < P.y1) {
        int64_t const xlo = bx0 - R + tx;
        smem[ty + R][tx] = (xlo >= P.x0) ? q_at(y * sy + xlo) : T(0);
        int64_t const xhi = bx0 + 32 + tx;
        smem[ty + R][tx + 32 + R] = (xhi < P.x1) ? q_at(y * sy + xhi) : T(0);
      }
      __syncthreads();

      if (in_xy) {
        T w = T(0);
        if (blk_xy_int) {
          w = dw::diff2<Acc>(&smem[ty + R][0], tx + R, 1, P.rdx2) +
              dw::diff2<Acc>(&smem[0][0], (ty + R) * SX + (tx + R), SX, P.rdy2);
        } else {
          if (y < P.pml_y0 || y >= P.pml_y1) {
            int64_t const si = dw_slab_i(P.slab, 1, shot, 0, y, x, P.ny, P.nx);
            nodal_bwd_pml_axis_buf<Acc>(&smem[0][0], (ty + R) * SX + (tx + R),
                                        SX, P.psiy, P.zetay, P.ay, P.by, P.dby,
                                        y, si, sy, P.rdy, P.rdy2, w,
                                        P.psiyn[si], P.zetayn[si]);
          } else {
            w += dw::diff2<Acc>(&smem[0][0], (ty + R) * SX + (tx + R), SX,
                                P.rdy2);
          }
          if (x < P.pml_x0 || x >= P.pml_x1) {
            int64_t const si = dw_slab_i(P.slab, 2, shot, 0, y, x, P.ny, P.nx);
            nodal_bwd_pml_axis_buf<Acc>(
                &smem[ty + R][0], tx + R, 1, P.psix, P.zetax, P.ax, P.bx, P.dbx,
                x, si, 1, P.rdx, P.rdx2, w, P.psixn[si], P.zetaxn[si]);
          } else {
            w += dw::diff2<Acc>(&smem[ty + R][0], tx + R, 1, P.rdx2);
          }
        }
        wfp_s[j] = w + T(2) * u - wfp_s[j];
        if (gv_s && ws_s) {
          T const g = u * ws_s[j] * P.sr;
          if (P.grad_v_per_shot || P.n_shots == 1)
            gv_s[j] += g;
          else
            dw_atomic_add(gv_s + j, g);
        }
      }
      __syncthreads();
    }
  }
}

} /* namespace */

extern "C" {
__global__ __launch_bounds__(256) void DW_FN(dw_nodal_fwd_3d)(
    DwNodalFwdParams<DwReal> P) {
  nodal_fwd_3d_gpu_impl<DW_ACC, DwReal>(P);
}
__global__ __launch_bounds__(256) void DW_FN(dw_nodal_bwd_2d)(
    DwNodalBwdFusedParams<DwReal> P) {
  nodal_bwd_2d_gpu_impl<DW_ACC, DwReal>(P);
}
__global__ __launch_bounds__(DW_LB_STD) void DW_FN_2D(dw_nodal_fwd)(
    DwNodalFwdParams<DwReal> P) {
  nodal_fwd_gpu_impl<DW_ACC, DwReal, true>(P);
}
__global__ __launch_bounds__(DW_LB_STD) void DW_FN(dw_nodal_fwd)(
    DwNodalFwdParams<DwReal> P) {
  nodal_fwd_gpu_impl<DW_ACC, DwReal, false>(P);
}
__global__ __launch_bounds__(DW_LB_STD) void DW_FN_2D(dw_nodal_born_fwd)(
    DwNodalBornFwdParams<DwReal> P) {
  nodal_born_fwd_gpu_impl<DW_ACC, DwReal, true>(P);
}
__global__ __launch_bounds__(DW_LB_STD) void DW_FN(dw_nodal_born_fwd)(
    DwNodalBornFwdParams<DwReal> P) {
  nodal_born_fwd_gpu_impl<DW_ACC, DwReal, false>(P);
}
__global__ __launch_bounds__(DW_LB_STD) void DW_FN(dw_nodal_bwd)(
    DwNodalBwdParams<DwReal> P) {
  nodal_bwd_gpu_impl<DW_ACC, DwReal>(P);
}
__global__ __launch_bounds__(DW_LB_BWD) void DW_FN(dw_nodal_bwd_fused)(
    DwNodalBwdFusedParams<DwReal> P) {
  nodal_bwd_fused_gpu_impl<DW_ACC, DwReal, false, 0>(P);
}
__global__ __launch_bounds__(DW_LB_STD) void DW_FN_2D(dw_nodal_bwd_sc_fused)(
    DwNodalBwdFusedParams<DwReal> P) {
  nodal_bwd_fused_gpu_impl<DW_ACC, DwReal, true, 1>(P);
}
__global__ __launch_bounds__(DW_LB_STD) void DW_FN(dw_nodal_bwd_sc_fused)(
    DwNodalBwdFusedParams<DwReal> P) {
  nodal_bwd_fused_gpu_impl<DW_ACC, DwReal, false, 1>(P);
}
__global__ __launch_bounds__(DW_LB_STD) void DW_FN_2D(dw_nodal_bwd_bg_fused)(
    DwNodalBwdFusedParams<DwReal> P) {
  nodal_bwd_fused_gpu_impl<DW_ACC, DwReal, true, 2>(P);
}
__global__ __launch_bounds__(DW_LB_STD) void DW_FN(dw_nodal_bwd_bg_fused)(
    DwNodalBwdFusedParams<DwReal> P) {
  nodal_bwd_fused_gpu_impl<DW_ACC, DwReal, false, 2>(P);
}
}
