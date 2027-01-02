/* dw_elastic.cu — CUDA elastic / elastic_vti / elastic_pm / elastic_born /
 * viscoelastic device kernels.
 *
 * Compiled per (DW_DTYPE, DW_ACC):
 *   DW_DTYPE=0 -> elastic_f32_a{2,4,6,8}.fatbin (SASS + PTX)
 *   DW_DTYPE=1 -> elastic_f64_a{2,4,6,8}.fatbin (PTX-only)
 *
 * Features:
 *   - High-occupancy fused 2D and direct 3D kernels with strict-interior fast
 *     paths across all 4 hot stages: fwd_v, fwd_s, bwd_v_f, bwd_s_f (0 register
 *     spills).
 *   - SymPy-verified constitutive updates via
 * physics_gen/dw_constitutive_elastic.h.
 *   - Accuracy-independent prep & PML kernels live in dw_constitutive.cu.
 *   - Full grid-stride Y and Z loops across every kernel (safe for ny > 65535).
 */
#ifndef DW_ACC
#error "DW_ACC must be defined to 2, 4, 6, or 8"
#endif
#ifndef DW_DTYPE
#error "DW_DTYPE must be defined to 0 (f32) or 1 (f64)"
#endif

#include <stdint.h>

#include "dw_cuda_common.h"
#include "dw_elastic.h"
#include "dw_stencils.h"
#include "physics_gen/dw_constitutive_elastic.h"

#if DW_DTYPE == 0
using DwReal = float;
#define DW_FN(base) base##_f32
#define DW_LB_STD 256
#define DW_LB_3 256, 3
#define DW_LB_4 256, 4
#else
using DwReal = double;
#define DW_FN(base) base##_f64
#define DW_LB_STD 128
#define DW_LB_3 128
#define DW_LB_4 128
#endif

namespace {

template <typename T>
__device__ __forceinline__ T
elastic_cpml_slab_step(int is_mpml, const DwPmlSlab& slab, int ax, int64_t shot,
                       int64_t z, int64_t y, int64_t x, int64_t ny, int64_t nx,
                       int64_t j, int64_t coord, const T* __restrict__ a,
                       const T* __restrict__ b, T* __restrict__ mem, T deriv) {
  int64_t const si = dw_slab_i(slab, ax, shot, z, y, x, ny, nx);
  T const a0 = is_mpml ? a[j] : a[coord];
  T const b0 = is_mpml ? b[j] : b[coord];
  T const m = a0 * mem[si] + b0 * deriv;
  mem[si] = m;
  return m;
}

template <typename T>
__device__ __forceinline__ void elastic_fwd_s_norm_3d_update(
    const DwElasticFwdS3DParams<T>& P, int64_t i, int64_t j, uint32_t mb, T dt,
    T ez, T ey, T ex) {
  if (P.st_n[0] && !P.st_n[1] && !P.st_n[2]) {
    P.st_n[0][i] = ez + ey + ex;
  } else {
    if (P.st_n[0]) P.st_n[0][i] = ez;
    if (P.st_n[1]) P.st_n[1][i] = ey;
    if (P.st_n[2]) P.st_n[2][i] = ex;
  }
  T szz_inc = T(0), syy_inc = T(0), sxx_inc = T(0);
  if (!P.is_vti) {
    dw::phys::dw_phys_elastic_iso_norm_3d_fwd(
        dt, P.m_n[0][(mb & 1u) ? i : j], P.m_n[1][((mb >> 1) & 1u) ? i : j], ez,
        ey, ex, szz_inc, syy_inc, sxx_inc);
  } else {
    dw::phys::dw_phys_elastic_vti_norm_3d_fwd(
        dt, P.m_n[0][(mb & 1u) ? i : j], P.m_n[1][((mb >> 1) & 1u) ? i : j],
        P.m_n[2][((mb >> 2) & 1u) ? i : j], P.m_n[3][((mb >> 3) & 1u) ? i : j],
        ez, ey, ex, szz_inc, syy_inc, sxx_inc);
  }
  P.s_n[0][i] += szz_inc;
  P.s_n[1][i] += syy_inc;
  P.s_n[2][i] += sxx_inc;
}

/* ---- 1a. Generic Stage V Forward (Born / 1D / ops) ---------------------- */
template <int Acc, typename T>
__device__ __forceinline__ void elastic_fwd_v_gpu_impl(
    DwElasticFwdVParams<T> P) {
  int64_t const sy = P.nx, sz = P.ny * P.nx;
  int64_t const st_ax = dw_pick3_i64(P.axis, sz, sy, 1);
  int64_t const ph_lo =
      dw_pick3_i64(P.axis, P.pml_h_lo[0], P.pml_h_lo[1], P.pml_h_lo[2]);
  int64_t const ph_hi =
      dw_pick3_i64(P.axis, P.pml_h_hi[0], P.pml_h_hi[1], P.pml_h_hi[2]);
  DW_GPU_LOOP_BEGIN(false)
  int64_t const j = z * sz + y * sy + x;
  int64_t const i = shot * P.shot_numel + j;
  int64_t const c_ax = dw_pick3_i64(P.axis, z, y, x);

  int pn = 0;
  if (P.is_mpml) {
    int const iz =
        (P.ndim >= 3) && (z < (P.axis == 0 ? P.pml_h_lo[0] : P.pml_lo[0]) ||
                          z >= (P.axis == 0 ? P.pml_h_hi[0] : P.pml_hi[0]));
    int const iy =
        (P.ndim >= 2) && (y < (P.axis == 1 ? P.pml_h_lo[1] : P.pml_lo[1]) ||
                          y >= (P.axis == 1 ? P.pml_h_hi[1] : P.pml_hi[1]));
    int const ix = (x < (P.axis == 2 ? P.pml_h_lo[2] : P.pml_lo[2]) ||
                    x >= (P.axis == 2 ? P.pml_h_hi[2] : P.pml_hi[2]));
    pn = iz || iy || ix;
  } else {
    pn = (c_ax < ph_lo || c_ax >= ph_hi);
  }
  T w = dw::stag_fwd<Acc>(P.s_n, i, st_ax, P.rd_ax);
  if (pn) {
    int64_t const si = dw_slab_i(P.slab, P.axis, shot, z, y, x, P.ny, P.nx);
    T const a0 = P.is_mpml ? P.ah_ax[j] : P.ah_ax[c_ax];
    T const b0 = P.is_mpml ? P.bh_ax[j] : P.bh_ax[c_ax];
    T const m = a0 * P.ms_n[si] + b0 * w;
    P.ms_n[si] = m;
    w += m;
  }

  int const in_any_int =
      ((P.ndim >= 3) && (z < P.pml_lo[0] || z >= P.pml_hi[0])) ||
      ((P.ndim >= 2) && (y < P.pml_lo[1] || y >= P.pml_hi[1])) ||
      (x < P.pml_lo[2] || x >= P.pml_hi[2]);
  if (P.n_sh >= 1) {
    int64_t const st0 = dw_pick3_i64(P.o0, sz, sy, 1);
    int64_t const c0 = dw_pick3_i64(P.o0, z, y, x);
    int64_t const p0_lo =
        dw_pick3_i64(P.o0, P.pml_lo[0], P.pml_lo[1], P.pml_lo[2]);
    int64_t const p0_hi =
        dw_pick3_i64(P.o0, P.pml_hi[0], P.pml_hi[1], P.pml_hi[2]);
    T d = dw::stag_bwd<Acc>(P.s_s0, i, st0, P.rd_o0);
    if (P.is_mpml ? in_any_int : (c0 < p0_lo || c0 >= p0_hi)) {
      int64_t const si = dw_slab_i(P.slab, P.o0, shot, z, y, x, P.ny, P.nx);
      T const a0 = P.is_mpml ? P.a_o0[j] : P.a_o0[c0];
      T const b0 = P.is_mpml ? P.b_o0[j] : P.b_o0[c0];
      T const m = a0 * P.ms_s0[si] + b0 * d;
      P.ms_s0[si] = m;
      d += m;
    }
    w += d;
  }
  if (P.n_sh >= 2) {
    int64_t const st1 = dw_pick3_i64(P.o1, sz, sy, 1);
    int64_t const c1 = dw_pick3_i64(P.o1, z, y, x);
    int64_t const p1_lo =
        dw_pick3_i64(P.o1, P.pml_lo[0], P.pml_lo[1], P.pml_lo[2]);
    int64_t const p1_hi =
        dw_pick3_i64(P.o1, P.pml_hi[0], P.pml_hi[1], P.pml_hi[2]);
    T d = dw::stag_bwd<Acc>(P.s_s1, i, st1, P.rd_o1);
    if (P.is_mpml ? in_any_int : (c1 < p1_lo || c1 >= p1_hi)) {
      int64_t const si = dw_slab_i(P.slab, P.o1, shot, z, y, x, P.ny, P.nx);
      T const a1 = P.is_mpml ? P.a_o1[j] : P.a_o1[c1];
      T const b1 = P.is_mpml ? P.b_o1[j] : P.b_o1[c1];
      T const m = a1 * P.ms_s1[si] + b1 * d;
      P.ms_s1[si] = m;
      d += m;
    }
    w += d;
  }

  if (P.w_bg_out) P.w_bg_out[i] = w;
  if (P.w_store) P.w_store[i] = w;
  if (P.v && P.buoy) {
    T dv = T(0);
    if (P.w_bg_in && P.dbuoy) {
      dw::phys::dw_phys_elastic_vel_born_sc_fwd(
          P.dt, P.buoy[P.b_batched ? i : j], P.dbuoy[P.db_batched ? i : j], w,
          P.w_bg_in[i], dv);
    } else {
      dw::phys::dw_phys_elastic_vel_fwd(P.dt, P.buoy[P.b_batched ? i : j], w,
                                        dv);
    }
    P.v[i] += dv;
  }
  DW_GPU_LOOP_END
}

/* ---- 1b. Fused 2D Stage V & S Forward ----------------------------------- */
template <int Acc, typename T>
__device__ __forceinline__ void elastic_fwd_v_2d_gpu_impl(
    DwElasticFwdV2DParams<T> P) {
  int64_t const sy = P.nx;
  DW_GPU_LOOP_2D_BEGIN
  int64_t const j = y * sy + x;
  int64_t const i = shot * P.shot_numel + j;

  int const in_y_i = (y < P.pml_y0 || y >= P.pml_y1);
  int const in_x_i = (x < P.pml_x0 || x >= P.pml_x1);

  if (y < P.y1_h) {
    int const in_yh = (y < P.pml_hy0 || y >= P.pml_hy1);
    int const pn = P.is_mpml ? (in_yh || in_x_i) : in_yh;
    T wy = dw::stag_fwd<Acc>(P.syy, i, sy, P.rdy);
    if (pn) {
      int64_t const si = dw_slab_i(P.slab, 1, shot, 0, y, x, P.ny, P.nx);
      T const a0 = P.is_mpml ? P.ahy[j] : P.ahy[y];
      T const b0 = P.is_mpml ? P.bhy[j] : P.bhy[y];
      T const m = a0 * P.ms_yy[si] + b0 * wy;
      P.ms_yy[si] = m;
      wy += m;
    }
    T ds = dw::stag_bwd<Acc>(P.syx, i, 1, P.rdx);
    if (P.is_mpml ? (in_y_i || in_x_i) : in_x_i) {
      int64_t const si = dw_slab_i(P.slab, 2, shot, 0, y, x, P.ny, P.nx);
      T const a0 = P.is_mpml ? P.ax[j] : P.ax[x];
      T const b0 = P.is_mpml ? P.bx_p[j] : P.bx_p[x];
      T const m = a0 * P.ms_yx[si] + b0 * ds;
      P.ms_yx[si] = m;
      ds += m;
    }
    wy += ds;
    if (P.wst_y) P.wst_y[i] = wy;
    P.vy[i] += P.dt * P.by[P.by_batched ? i : j] * wy;
  }

  if (x < P.x1_h) {
    int const in_xh = (x < P.pml_hx0 || x >= P.pml_hx1);
    int const pn = P.is_mpml ? (in_y_i || in_xh) : in_xh;
    T wx = dw::stag_fwd<Acc>(P.sxx, i, 1, P.rdx);
    if (pn) {
      int64_t const si = dw_slab_i(P.slab, 2, shot, 0, y, x, P.ny, P.nx);
      T const a0 = P.is_mpml ? P.ahx[j] : P.ahx[x];
      T const b0 = P.is_mpml ? P.bhx[j] : P.bhx[x];
      T const m = a0 * P.ms_xx[si] + b0 * wx;
      P.ms_xx[si] = m;
      wx += m;
    }
    T ds = dw::stag_bwd<Acc>(P.syx, i, sy, P.rdy);
    if (P.is_mpml ? (in_y_i || in_x_i) : in_y_i) {
      int64_t const si = dw_slab_i(P.slab, 1, shot, 0, y, x, P.ny, P.nx);
      T const a0 = P.is_mpml ? P.ay[j] : P.ay[y];
      T const b0 = P.is_mpml ? P.by_p[j] : P.by_p[y];
      T const m = a0 * P.ms_xy[si] + b0 * ds;
      P.ms_xy[si] = m;
      ds += m;
    }
    wx += ds;
    if (P.wst_x) P.wst_x[i] = wx;
    P.vx[i] += P.dt * P.bx[P.bx_batched ? i : j] * wx;
  }
  DW_GPU_LOOP_END
}

template <int Acc, typename T>
__device__ __forceinline__ void elastic_fwd_s_2d_gpu_impl(
    DwElasticFwdS2DParams<T> P) {
  int64_t const sy = P.nx;
  uint32_t const mb = P.m_batched_mask;
  T const dt = P.dt;
  DW_GPU_LOOP_2D_BEGIN
  int64_t const j = y * sy + x;
  int64_t const i = shot * P.shot_numel + j;

  int const in_y = (y < P.pml_y0 || y >= P.pml_y1);
  int const in_x = (x < P.pml_x0 || x >= P.pml_x1);

  T ex = dw::stag_bwd<Acc>(P.vx, i, 1, P.rdx);
  if (P.is_mpml ? (in_y || in_x) : in_x) {
    int64_t const si = dw_slab_i(P.slab, 2, shot, 0, y, x, P.ny, P.nx);
    T const a0 = P.is_mpml ? P.ax[j] : P.ax[x];
    T const b0 = P.is_mpml ? P.bx[j] : P.bx[x];
    T const m = a0 * P.mv_xx[si] + b0 * ex;
    P.mv_xx[si] = m;
    ex += m;
  }
  T ey = dw::stag_bwd<Acc>(P.vy, i, sy, P.rdy);
  if (P.is_mpml ? (in_y || in_x) : in_y) {
    int64_t const si = dw_slab_i(P.slab, 1, shot, 0, y, x, P.ny, P.nx);
    T const a0 = P.is_mpml ? P.ay[j] : P.ay[y];
    T const b0 = P.is_mpml ? P.by[j] : P.by[y];
    T const m = a0 * P.mv_yy[si] + b0 * ey;
    P.mv_yy[si] = m;
    ey += m;
  }
  if (P.st_y && !P.st_x) {
    P.st_y[i] = ey + ex;
  } else {
    if (P.st_y) P.st_y[i] = ey;
    if (P.st_x) P.st_x[i] = ex;
  }

  T syy_inc = T(0), sxx_inc = T(0);
  if (!P.is_vti) {
    dw::phys::dw_phys_elastic_iso_norm_2d_fwd(dt, P.m0[(mb & 1u) ? i : j],
                                              P.m1[((mb >> 1) & 1u) ? i : j],
                                              ey, ex, syy_inc, sxx_inc);
  } else {
    dw::phys::dw_phys_elastic_vti_norm_2d_fwd(
        dt, P.m0[(mb & 1u) ? i : j], P.m1[((mb >> 1) & 1u) ? i : j],
        P.m2[((mb >> 2) & 1u) ? i : j], ey, ex, syy_inc, sxx_inc);
  }
  P.syy[i] += syy_inc;
  P.sxx[i] += sxx_inc;

  if (y < P.y1_h && x < P.x1_h) {
    int const in_yh = (y < P.pml_hy0 || y >= P.pml_hy1);
    int const in_xh = (x < P.pml_hx0 || x >= P.pml_hx1);
    T d12 = dw::stag_fwd<Acc>(P.vy, i, 1, P.rdx);
    if (P.is_mpml ? (in_y || in_xh) : in_xh)
      d12 += elastic_cpml_slab_step(P.is_mpml, P.slab, 2, shot, 0, y, x, P.ny,
                                    P.nx, j, x, P.ahx, P.bhx, P.mv_yx, d12);
    T d21 = dw::stag_fwd<Acc>(P.vx, i, sy, P.rdy);
    if (P.is_mpml ? (in_yh || in_x) : in_yh)
      d21 += elastic_cpml_slab_step(P.is_mpml, P.slab, 1, shot, 0, y, x, P.ny,
                                    P.nx, j, y, P.ahy, P.bhy, P.mv_xy, d21);
    T const sv = d12 + d21;
    if (P.st_yx) P.st_yx[i] = sv;
    T syx_inc = T(0);
    dw::phys::dw_phys_elastic_shear_fwd(dt, P.mu_s[((mb >> 3) & 1u) ? i : j],
                                        sv, syx_inc);
    P.syx[i] += syx_inc;
  }
  DW_GPU_LOOP_END
}

/* ---- 1c. High-Occupancy Direct 3D Stage V Forward (with strict_int) ----- */
template <int Acc, typename T>
__device__ __forceinline__ void elastic_fwd_v_3d_gpu_impl(
    DwElasticFwdV3DParams<T> P) {
  int64_t const sy = P.nx, sz = P.ny * P.nx;
  uint32_t const bm = P.b_batched_mask;
  T const dt = P.dt;
  int64_t const x_ilo = dw_max2(P.pml_lo[2], P.pml_h_lo[2]);
  int64_t const x_ihi = dw_min2(P.x1_h, dw_min2(P.pml_hi[2], P.pml_h_hi[2]));
  int64_t const y_ilo = dw_max2(P.pml_lo[1], P.pml_h_lo[1]);
  int64_t const y_ihi = dw_min2(P.y1_h, dw_min2(P.pml_hi[1], P.pml_h_hi[1]));
  int64_t const z_ilo = dw_max2(P.pml_lo[0], P.pml_h_lo[0]);
  int64_t const z_ihi = dw_min2(P.z1_h, dw_min2(P.pml_hi[0], P.pml_h_hi[0]));

  int64_t const x = (int64_t)blockIdx.x * blockDim.x + threadIdx.x + P.x0;
  if (x >= P.x1) return;
  int64_t const y_init = (int64_t)blockIdx.y * blockDim.y + threadIdx.y + P.y0;
  int64_t const y_step = (int64_t)gridDim.y * blockDim.y;
  int64_t const z_init = (int64_t)blockIdx.z * blockDim.z + threadIdx.z;
  int64_t const z_step = (int64_t)gridDim.z * blockDim.z;
  int64_t const nz_box = P.z1 - P.z0;
  int64_t const z_lim = nz_box * P.n_shots;
  bool const x_int = (x >= x_ilo && x < x_ihi);

  for (int64_t y = y_init; y < P.y1; y += y_step) {
    bool const xy_int = x_int && (y >= y_ilo && y < y_ihi);
    for (int64_t z_all = z_init; z_all < z_lim; z_all += z_step) {
      int64_t const shot = (P.n_shots == 1) ? 0 : (z_all / nz_box);
      int64_t const z = (z_all - shot * nz_box) + P.z0;
      int64_t const j = z * sz + y * sy + x;
      int64_t const i = shot * P.shot_numel + j;

      if (xy_int && z >= z_ilo && z < z_ihi) {
        T const wz = dw::stag_fwd<Acc>(P.s_n[0], i, sz, P.rd[0]) +
                     dw::stag_bwd<Acc>(P.s_sh[0], i, sy, P.rd[1]) +
                     dw::stag_bwd<Acc>(P.s_sh[1], i, 1, P.rd[2]);
        T const wy = dw::stag_fwd<Acc>(P.s_n[1], i, sy, P.rd[1]) +
                     dw::stag_bwd<Acc>(P.s_sh[0], i, sz, P.rd[0]) +
                     dw::stag_bwd<Acc>(P.s_sh[2], i, 1, P.rd[2]);
        T const wx = dw::stag_fwd<Acc>(P.s_n[2], i, 1, P.rd[2]) +
                     dw::stag_bwd<Acc>(P.s_sh[1], i, sz, P.rd[0]) +
                     dw::stag_bwd<Acc>(P.s_sh[2], i, sy, P.rd[1]);
        if (P.wst[0]) P.wst[0][i] = wz;
        if (P.wst[1]) P.wst[1][i] = wy;
        if (P.wst[2]) P.wst[2][i] = wx;
        P.v[0][i] += dt * P.buoy[0][(bm & 1u) ? i : j] * wz;
        P.v[1][i] += dt * P.buoy[1][((bm >> 1) & 1u) ? i : j] * wy;
        P.v[2][i] += dt * P.buoy[2][((bm >> 2) & 1u) ? i : j] * wx;
        continue;
      }

      int const iz = (z < P.pml_lo[0] || z >= P.pml_hi[0]);
      int const iy = (y < P.pml_lo[1] || y >= P.pml_hi[1]);
      int const ix = (x < P.pml_lo[2] || x >= P.pml_hi[2]);
      int const in_any = iz || iy || ix;

      if (z < P.z1_h) {
        int const izh = (z < P.pml_h_lo[0] || z >= P.pml_h_hi[0]);
        T wz = dw::stag_fwd<Acc>(P.s_n[0], i, sz, P.rd[0]);
        if (P.is_mpml ? (izh || iy || ix) : izh) {
          int64_t const si = dw_slab_i(P.slab, 0, shot, z, y, x, P.ny, P.nx);
          T const a0 = P.is_mpml ? P.ah[0][j] : P.ah[0][z];
          T const b0 = P.is_mpml ? P.bh[0][j] : P.bh[0][z];
          T const m = a0 * P.ms_n[0][si] + b0 * wz;
          P.ms_n[0][si] = m;
          wz += m;
        }
        T dy = dw::stag_bwd<Acc>(P.s_sh[0], i, sy, P.rd[1]);
        if (P.is_mpml ? in_any : iy) {
          int64_t const si = dw_slab_i(P.slab, 1, shot, z, y, x, P.ny, P.nx);
          T const a0 = P.is_mpml ? P.a[1][j] : P.a[1][y];
          T const b0 = P.is_mpml ? P.b[1][j] : P.b[1][y];
          T const m = a0 * P.ms_sh[0][si] + b0 * dy;
          P.ms_sh[0][si] = m;
          dy += m;
        }
        T dx = dw::stag_bwd<Acc>(P.s_sh[1], i, 1, P.rd[2]);
        if (P.is_mpml ? in_any : ix) {
          int64_t const si = dw_slab_i(P.slab, 2, shot, z, y, x, P.ny, P.nx);
          T const a0 = P.is_mpml ? P.a[2][j] : P.a[2][x];
          T const b0 = P.is_mpml ? P.b[2][j] : P.b[2][x];
          T const m = a0 * P.ms_sh[1][si] + b0 * dx;
          P.ms_sh[1][si] = m;
          dx += m;
        }
        wz += dy + dx;
        if (P.wst[0]) P.wst[0][i] = wz;
        P.v[0][i] += dt * P.buoy[0][(bm & 1u) ? i : j] * wz;
      }

      if (y < P.y1_h) {
        int const iyh = (y < P.pml_h_lo[1] || y >= P.pml_h_hi[1]);
        T wy = dw::stag_fwd<Acc>(P.s_n[1], i, sy, P.rd[1]);
        if (P.is_mpml ? (iz || iyh || ix) : iyh) {
          int64_t const si = dw_slab_i(P.slab, 1, shot, z, y, x, P.ny, P.nx);
          T const a0 = P.is_mpml ? P.ah[1][j] : P.ah[1][y];
          T const b0 = P.is_mpml ? P.bh[1][j] : P.bh[1][y];
          T const m = a0 * P.ms_n[1][si] + b0 * wy;
          P.ms_n[1][si] = m;
          wy += m;
        }
        T dz = dw::stag_bwd<Acc>(P.s_sh[0], i, sz, P.rd[0]);
        if (P.is_mpml ? in_any : iz) {
          int64_t const si = dw_slab_i(P.slab, 0, shot, z, y, x, P.ny, P.nx);
          T const a0 = P.is_mpml ? P.a[0][j] : P.a[0][z];
          T const b0 = P.is_mpml ? P.b[0][j] : P.b[0][z];
          T const m = a0 * P.ms_sh[2][si] + b0 * dz;
          P.ms_sh[2][si] = m;
          dz += m;
        }
        T dx = dw::stag_bwd<Acc>(P.s_sh[2], i, 1, P.rd[2]);
        if (P.is_mpml ? in_any : ix) {
          int64_t const si = dw_slab_i(P.slab, 2, shot, z, y, x, P.ny, P.nx);
          T const a0 = P.is_mpml ? P.a[2][j] : P.a[2][x];
          T const b0 = P.is_mpml ? P.b[2][j] : P.b[2][x];
          T const m = a0 * P.ms_sh[3][si] + b0 * dx;
          P.ms_sh[3][si] = m;
          dx += m;
        }
        wy += dz + dx;
        if (P.wst[1]) P.wst[1][i] = wy;
        P.v[1][i] += dt * P.buoy[1][((bm >> 1) & 1u) ? i : j] * wy;
      }

      if (x < P.x1_h) {
        int const ixh = (x < P.pml_h_lo[2] || x >= P.pml_h_hi[2]);
        T wx = dw::stag_fwd<Acc>(P.s_n[2], i, 1, P.rd[2]);
        if (P.is_mpml ? (iz || iy || ixh) : ixh) {
          int64_t const si = dw_slab_i(P.slab, 2, shot, z, y, x, P.ny, P.nx);
          T const a0 = P.is_mpml ? P.ah[2][j] : P.ah[2][x];
          T const b0 = P.is_mpml ? P.bh[2][j] : P.bh[2][x];
          T const m = a0 * P.ms_n[2][si] + b0 * wx;
          P.ms_n[2][si] = m;
          wx += m;
        }
        T dz = dw::stag_bwd<Acc>(P.s_sh[1], i, sz, P.rd[0]);
        if (P.is_mpml ? in_any : iz) {
          int64_t const si = dw_slab_i(P.slab, 0, shot, z, y, x, P.ny, P.nx);
          T const a0 = P.is_mpml ? P.a[0][j] : P.a[0][z];
          T const b0 = P.is_mpml ? P.b[0][j] : P.b[0][z];
          T const m = a0 * P.ms_sh[4][si] + b0 * dz;
          P.ms_sh[4][si] = m;
          dz += m;
        }
        T dy = dw::stag_bwd<Acc>(P.s_sh[2], i, sy, P.rd[1]);
        if (P.is_mpml ? in_any : iy) {
          int64_t const si = dw_slab_i(P.slab, 1, shot, z, y, x, P.ny, P.nx);
          T const a0 = P.is_mpml ? P.a[1][j] : P.a[1][y];
          T const b0 = P.is_mpml ? P.b[1][j] : P.b[1][y];
          T const m = a0 * P.ms_sh[5][si] + b0 * dy;
          P.ms_sh[5][si] = m;
          dy += m;
        }
        wx += dz + dy;
        if (P.wst[2]) P.wst[2][i] = wx;
        P.v[2][i] += dt * P.buoy[2][((bm >> 2) & 1u) ? i : j] * wx;
      }
    }
  }
}

/* ---- 1d. High-Occupancy Direct 3D Stage S Forward (with strict_int) ----- */
template <int Acc, typename T>
__device__ __forceinline__ void elastic_fwd_s_3d_gpu_impl(
    DwElasticFwdS3DParams<T> P) {
  int64_t const sy = P.nx, sz = P.ny * P.nx;
  uint32_t const mb = P.m_batched_mask;
  T const dt = P.dt;
  int64_t const x_ilo = dw_max2(P.pml_lo[2], P.pml_h_lo[2]);
  int64_t const x_ihi = dw_min2(P.x1_h, dw_min2(P.pml_hi[2], P.pml_h_hi[2]));
  int64_t const y_ilo = dw_max2(P.pml_lo[1], P.pml_h_lo[1]);
  int64_t const y_ihi = dw_min2(P.y1_h, dw_min2(P.pml_hi[1], P.pml_h_hi[1]));
  int64_t const z_ilo = dw_max2(P.pml_lo[0], P.pml_h_lo[0]);
  int64_t const z_ihi = dw_min2(P.z1_h, dw_min2(P.pml_hi[0], P.pml_h_hi[0]));

  int64_t const x = (int64_t)blockIdx.x * blockDim.x + threadIdx.x + P.x0;
  if (x >= P.x1) return;
  int64_t const y_init = (int64_t)blockIdx.y * blockDim.y + threadIdx.y + P.y0;
  int64_t const y_step = (int64_t)gridDim.y * blockDim.y;
  int64_t const z_init = (int64_t)blockIdx.z * blockDim.z + threadIdx.z;
  int64_t const z_step = (int64_t)gridDim.z * blockDim.z;
  int64_t const nz_box = P.z1 - P.z0;
  int64_t const z_lim = nz_box * P.n_shots;
  bool const x_int = (x >= x_ilo && x < x_ihi);

  for (int64_t y = y_init; y < P.y1; y += y_step) {
    bool const xy_int = x_int && (y >= y_ilo && y < y_ihi);
    for (int64_t z_all = z_init; z_all < z_lim; z_all += z_step) {
      int64_t const shot = (P.n_shots == 1) ? 0 : (z_all / nz_box);
      int64_t const z = (z_all - shot * nz_box) + P.z0;
      int64_t const j = z * sz + y * sy + x;
      int64_t const i = shot * P.shot_numel + j;

      if (xy_int && z >= z_ilo && z < z_ihi) {
        T const ez = dw::stag_bwd<Acc>(P.v[0], i, sz, P.rd[0]);
        T const ey = dw::stag_bwd<Acc>(P.v[1], i, sy, P.rd[1]);
        T const ex = dw::stag_bwd<Acc>(P.v[2], i, 1, P.rd[2]);
        elastic_fwd_s_norm_3d_update(P, i, j, mb, dt, ez, ey, ex);
        T const sv0 = dw::stag_fwd<Acc>(P.v[0], i, sy, P.rd[1]) +
                      dw::stag_fwd<Acc>(P.v[1], i, sz, P.rd[0]);
        T const sv1 = dw::stag_fwd<Acc>(P.v[0], i, 1, P.rd[2]) +
                      dw::stag_fwd<Acc>(P.v[2], i, sz, P.rd[0]);
        T const sv2 = dw::stag_fwd<Acc>(P.v[1], i, 1, P.rd[2]) +
                      dw::stag_fwd<Acc>(P.v[2], i, sy, P.rd[1]);
        if (P.st_sh[0]) P.st_sh[0][i] = sv0;
        if (P.st_sh[1]) P.st_sh[1][i] = sv1;
        if (P.st_sh[2]) P.st_sh[2][i] = sv2;
        T sh0 = T(0), sh1 = T(0), sh2 = T(0);
        dw::phys::dw_phys_elastic_shear_fwd(
            dt, P.m_sh[0][((mb >> 4) & 1u) ? i : j], sv0, sh0);
        dw::phys::dw_phys_elastic_shear_fwd(
            dt, P.m_sh[1][((mb >> 5) & 1u) ? i : j], sv1, sh1);
        dw::phys::dw_phys_elastic_shear_fwd(
            dt, P.m_sh[2][((mb >> 6) & 1u) ? i : j], sv2, sh2);
        P.s_sh[0][i] += sh0;
        P.s_sh[1][i] += sh1;
        P.s_sh[2][i] += sh2;
        continue;
      }

      int const iz = (z < P.pml_lo[0] || z >= P.pml_hi[0]);
      int const iy = (y < P.pml_lo[1] || y >= P.pml_hi[1]);
      int const ix = (x < P.pml_lo[2] || x >= P.pml_hi[2]);
      int const in_any = iz || iy || ix;

      int64_t const mc_off = P.mv_collar ? (shot * P.collar.shot_numel) : 0;
      T ez = dw::stag_bwd<Acc>(P.v[0], i, sz, P.rd[0]);
      if (P.is_mpml ? in_any : iz) {
        int64_t const si = dw_slab_i(P.slab, 0, shot, z, y, x, P.ny, P.nx);
        T const a0 = P.is_mpml ? P.a[0][j] : P.a[0][z];
        T const b0 = P.is_mpml ? P.b[0][j] : P.b[0][z];
        T const m = a0 * P.mv_n[0][si] + b0 * ez;
        P.mv_n[0][si] = m;
        if (!P.is_mpml && P.mv_collar)
          P.mv_collar[mc_off + dw_elastic_collar_n_idx(P.collar, 0, z, y, x,
                                                       P.ny, P.nx, P.z0, P.y0,
                                                       P.x0)] = m;
        ez += m;
      }
      T ey = dw::stag_bwd<Acc>(P.v[1], i, sy, P.rd[1]);
      if (P.is_mpml ? in_any : iy) {
        int64_t const si = dw_slab_i(P.slab, 1, shot, z, y, x, P.ny, P.nx);
        T const a0 = P.is_mpml ? P.a[1][j] : P.a[1][y];
        T const b0 = P.is_mpml ? P.b[1][j] : P.b[1][y];
        T const m = a0 * P.mv_n[1][si] + b0 * ey;
        P.mv_n[1][si] = m;
        if (!P.is_mpml && P.mv_collar)
          P.mv_collar[mc_off + dw_elastic_collar_n_idx(P.collar, 1, z, y, x,
                                                       P.ny, P.nx, P.z0, P.y0,
                                                       P.x0)] = m;
        ey += m;
      }
      T ex = dw::stag_bwd<Acc>(P.v[2], i, 1, P.rd[2]);
      if (P.is_mpml ? in_any : ix) {
        int64_t const si = dw_slab_i(P.slab, 2, shot, z, y, x, P.ny, P.nx);
        T const a0 = P.is_mpml ? P.a[2][j] : P.a[2][x];
        T const b0 = P.is_mpml ? P.b[2][j] : P.b[2][x];
        T const m = a0 * P.mv_n[2][si] + b0 * ex;
        P.mv_n[2][si] = m;
        if (!P.is_mpml && P.mv_collar)
          P.mv_collar[mc_off + dw_elastic_collar_n_idx(P.collar, 2, z, y, x,
                                                       P.ny, P.nx, P.z0, P.y0,
                                                       P.x0)] = m;
        ex += m;
      }
      elastic_fwd_s_norm_3d_update(P, i, j, mb, dt, ez, ey, ex);

      int const izh = (z < P.pml_h_lo[0] || z >= P.pml_h_hi[0]);
      int const iyh = (y < P.pml_h_lo[1] || y >= P.pml_h_hi[1]);
      int const ixh = (x < P.pml_h_lo[2] || x >= P.pml_h_hi[2]);

      if (z < P.z1_h && y < P.y1_h) {
        T d12 = dw::stag_fwd<Acc>(P.v[0], i, sy, P.rd[1]);
        if (P.is_mpml ? (iz || iyh || ix) : iyh) {
          int64_t const si = dw_slab_i(P.slab, 1, shot, z, y, x, P.ny, P.nx);
          T const a2 = P.is_mpml ? P.ah[1][j] : P.ah[1][y];
          T const b2 = P.is_mpml ? P.bh[1][j] : P.bh[1][y];
          T const m = a2 * P.mv_sh[0][si] + b2 * d12;
          P.mv_sh[0][si] = m;
          if (!P.is_mpml && P.mv_collar)
            P.mv_collar[mc_off + dw_elastic_collar_sh_idx(P.collar, 0, 1, z, y,
                                                          x, P.ny, P.nx, P.z0,
                                                          P.y0, P.x0)] = m;
          d12 += m;
        }
        T d21 = dw::stag_fwd<Acc>(P.v[1], i, sz, P.rd[0]);
        if (P.is_mpml ? (izh || iy || ix) : izh) {
          int64_t const si = dw_slab_i(P.slab, 0, shot, z, y, x, P.ny, P.nx);
          T const a1 = P.is_mpml ? P.ah[0][j] : P.ah[0][z];
          T const b1 = P.is_mpml ? P.bh[0][j] : P.bh[0][z];
          T const m = a1 * P.mv_sh[1][si] + b1 * d21;
          P.mv_sh[1][si] = m;
          if (!P.is_mpml && P.mv_collar)
            P.mv_collar[mc_off + dw_elastic_collar_sh_idx(P.collar, 1, 0, z, y,
                                                          x, P.ny, P.nx, P.z0,
                                                          P.y0, P.x0)] = m;
          d21 += m;
        }
        T const sv = d12 + d21;
        if (P.st_sh[0]) P.st_sh[0][i] = sv;
        P.s_sh[0][i] += dt * P.m_sh[0][((mb >> 4) & 1u) ? i : j] * sv;
      }
      if (z < P.z1_h && x < P.x1_h) {
        T d12 = dw::stag_fwd<Acc>(P.v[0], i, 1, P.rd[2]);
        if (P.is_mpml ? (iz || iy || ixh) : ixh) {
          int64_t const si = dw_slab_i(P.slab, 2, shot, z, y, x, P.ny, P.nx);
          T const a2 = P.is_mpml ? P.ah[2][j] : P.ah[2][x];
          T const b2 = P.is_mpml ? P.bh[2][j] : P.bh[2][x];
          T const m = a2 * P.mv_sh[2][si] + b2 * d12;
          P.mv_sh[2][si] = m;
          if (!P.is_mpml && P.mv_collar)
            P.mv_collar[mc_off + dw_elastic_collar_sh_idx(P.collar, 2, 2, z, y,
                                                          x, P.ny, P.nx, P.z0,
                                                          P.y0, P.x0)] = m;
          d12 += m;
        }
        T d21 = dw::stag_fwd<Acc>(P.v[2], i, sz, P.rd[0]);
        if (P.is_mpml ? (izh || iy || ix) : izh) {
          int64_t const si = dw_slab_i(P.slab, 0, shot, z, y, x, P.ny, P.nx);
          T const a1 = P.is_mpml ? P.ah[0][j] : P.ah[0][z];
          T const b1 = P.is_mpml ? P.bh[0][j] : P.bh[0][z];
          T const m = a1 * P.mv_sh[3][si] + b1 * d21;
          P.mv_sh[3][si] = m;
          if (!P.is_mpml && P.mv_collar)
            P.mv_collar[mc_off + dw_elastic_collar_sh_idx(P.collar, 3, 0, z, y,
                                                          x, P.ny, P.nx, P.z0,
                                                          P.y0, P.x0)] = m;
          d21 += m;
        }
        T const sv = d12 + d21;
        if (P.st_sh[1]) P.st_sh[1][i] = sv;
        P.s_sh[1][i] += dt * P.m_sh[1][((mb >> 5) & 1u) ? i : j] * sv;
      }
      if (y < P.y1_h && x < P.x1_h) {
        T d12 = dw::stag_fwd<Acc>(P.v[1], i, 1, P.rd[2]);
        if (P.is_mpml ? (iz || iy || ixh) : ixh) {
          int64_t const si = dw_slab_i(P.slab, 2, shot, z, y, x, P.ny, P.nx);
          T const a2 = P.is_mpml ? P.ah[2][j] : P.ah[2][x];
          T const b2 = P.is_mpml ? P.bh[2][j] : P.bh[2][x];
          T const m = a2 * P.mv_sh[4][si] + b2 * d12;
          P.mv_sh[4][si] = m;
          if (!P.is_mpml && P.mv_collar)
            P.mv_collar[mc_off + dw_elastic_collar_sh_idx(P.collar, 4, 2, z, y,
                                                          x, P.ny, P.nx, P.z0,
                                                          P.y0, P.x0)] = m;
          d12 += m;
        }
        T d21 = dw::stag_fwd<Acc>(P.v[2], i, sy, P.rd[1]);
        if (P.is_mpml ? (iz || iyh || ix) : iyh) {
          int64_t const si = dw_slab_i(P.slab, 1, shot, z, y, x, P.ny, P.nx);
          T const a1 = P.is_mpml ? P.ah[1][j] : P.ah[1][y];
          T const b1 = P.is_mpml ? P.bh[1][j] : P.bh[1][y];
          T const m = a1 * P.mv_sh[5][si] + b1 * d21;
          P.mv_sh[5][si] = m;
          if (!P.is_mpml && P.mv_collar)
            P.mv_collar[mc_off + dw_elastic_collar_sh_idx(P.collar, 5, 1, z, y,
                                                          x, P.ny, P.nx, P.z0,
                                                          P.y0, P.x0)] = m;
          d21 += m;
        }
        T const sv = d12 + d21;
        if (P.st_sh[2]) P.st_sh[2][i] = sv;
        P.s_sh[2][i] += dt * P.m_sh[2][((mb >> 6) & 1u) ? i : j] * sv;
      }
    }
  }
}

/* ---- 2. Generic Stage S Forward Normal (Born / PM / Visco / 1D / ops) --- */
template <int Acc, typename T>
__device__ __forceinline__ void elastic_fwd_norm_gpu_impl(
    DwElasticFwdNormParams<T> P) {
  int64_t const sy = P.nx, sz = P.ny * P.nx;
  int64_t const r_lstride = P.n_shots * P.shot_numel;
  uint32_t const mb = P.m_batched_mask;
  T const dt = P.dt, half_dt = T(0.5) * dt, one_third = T(1.0 / 3.0);

  DW_GPU_LOOP_BEGIN(false)
  int64_t const j = z * sz + y * sy + x;
  int64_t const i = shot * P.shot_numel + j;

  int const in_z = (P.ndim >= 3) && (z < P.pml_lo[0] || z >= P.pml_hi[0]);
  int const in_y = (P.ndim >= 2) && (y < P.pml_lo[1] || y >= P.pml_hi[1]);
  int const in_x = (x < P.pml_lo[2] || x >= P.pml_hi[2]);
  int const pz = P.is_mpml ? (in_z || in_y || in_x) : in_z;
  int const py = P.is_mpml ? (in_z || in_y || in_x) : in_y;
  int const px = P.is_mpml ? (in_z || in_y || in_x) : in_x;

  int64_t const mc_off = P.mv_collar ? (shot * P.collar.shot_numel) : 0;
  T ex = dw::stag_bwd<Acc>(P.v[2], i, 1, P.rd[2]);
  if (px) {
    int64_t const si = dw_slab_i(P.slab, 2, shot, z, y, x, P.ny, P.nx);
    T const a0 = P.is_mpml ? P.a[2][j] : P.a[2][x];
    T const b0 = P.is_mpml ? P.b[2][j] : P.b[2][x];
    T const m = a0 * P.mv[2][si] + b0 * ex;
    P.mv[2][si] = m;
    if (!P.is_mpml && P.ndim == 3 && P.mv_collar)
      P.mv_collar[mc_off + dw_elastic_collar_n_idx(P.collar, 2, z, y, x, P.ny,
                                                   P.nx, P.z0, P.y0, P.x0)] = m;
    ex += m;
  }
  T ey = T(0);
  if (P.ndim >= 2) {
    ey = dw::stag_bwd<Acc>(P.v[1], i, sy, P.rd[1]);
    if (py) {
      int64_t const si = dw_slab_i(P.slab, 1, shot, z, y, x, P.ny, P.nx);
      T const a0 = P.is_mpml ? P.a[1][j] : P.a[1][y];
      T const b0 = P.is_mpml ? P.b[1][j] : P.b[1][y];
      T const m = a0 * P.mv[1][si] + b0 * ey;
      P.mv[1][si] = m;
      if (!P.is_mpml && P.ndim == 3 && P.mv_collar)
        P.mv_collar[mc_off + dw_elastic_collar_n_idx(P.collar, 1, z, y, x, P.ny,
                                                     P.nx, P.z0, P.y0, P.x0)] =
            m;
      ey += m;
    }
  }
  T ez = T(0);
  if (P.ndim >= 3) {
    ez = dw::stag_bwd<Acc>(P.v[0], i, sz, P.rd[0]);
    if (pz) {
      int64_t const si = dw_slab_i(P.slab, 0, shot, z, y, x, P.ny, P.nx);
      T const a0 = P.is_mpml ? P.a[0][j] : P.a[0][z];
      T const b0 = P.is_mpml ? P.b[0][j] : P.b[0][z];
      T const m = a0 * P.mv[0][si] + b0 * ez;
      P.mv[0][si] = m;
      if (!P.is_mpml && P.mv_collar)
        P.mv_collar[mc_off + dw_elastic_collar_n_idx(P.collar, 0, z, y, x, P.ny,
                                                     P.nx, P.z0, P.y0, P.x0)] =
            m;
      ez += m;
    }
  }

  if (P.store_e) {
    if (P.ndim == 3 && P.st[0] && !P.st[1] && !P.st[2]) {
      P.st[0][i] = ez + ey + ex;
    } else if (P.ndim == 2 && P.st[1] && !P.st[2]) {
      P.st[1][i] = ey + ex;
    } else {
      if (P.ndim >= 3 && P.st[0]) P.st[0][i] = ez;
      if (P.ndim >= 2 && P.st[1]) P.st[1][i] = ey;
      if (P.st[2]) P.st[2][i] = ex;
    }
  }
  if (P.e_bg_out[2]) {
    if (P.ndim >= 3 && P.e_bg_out[0]) P.e_bg_out[0][i] = ez;
    if (P.ndim >= 2 && P.e_bg_out[1]) P.e_bg_out[1][i] = ey;
    P.e_bg_out[2][i] = ex;
  }

  if (P.rheo_kind == 0) {
    if (P.s[2] && P.m[0] && P.m[1]) {
      T const lam = P.m[0][(mb & 1u) ? i : j];
      T const mu = P.m[1][((mb >> 1) & 1u) ? i : j];
      if (P.ndim == 3) {
        T szz_inc = T(0), syy_inc = T(0), sxx_inc = T(0);
        dw::phys::dw_phys_elastic_iso_norm_3d_fwd(dt, lam, mu, ez, ey, ex,
                                                  szz_inc, syy_inc, sxx_inc);
        P.s[0][i] += szz_inc;
        P.s[1][i] += syy_inc;
        P.s[2][i] += sxx_inc;
      } else if (P.ndim == 2) {
        T syy_inc = T(0), sxx_inc = T(0);
        dw::phys::dw_phys_elastic_iso_norm_2d_fwd(dt, lam, mu, ey, ex, syy_inc,
                                                  sxx_inc);
        P.s[1][i] += syy_inc;
        P.s[2][i] += sxx_inc;
      } else {
        T sxx_inc = T(0);
        dw::phys::dw_phys_elastic_iso_norm_1d_fwd(dt, lam, mu, ex, sxx_inc);
        P.s[2][i] += sxx_inc;
      }
    }
  } else if (P.rheo_kind == 1) {
    T const lam = P.m[0][(mb & 1u) ? i : j];
    T const mu = P.m[1][((mb >> 1) & 1u) ? i : j];
    T const dlam = P.m[2][((mb >> 2) & 1u) ? i : j];
    T const dmu = P.m[3][((mb >> 3) & 1u) ? i : j];
    T const eb_x = P.e_bg_in[2][i];
    if (P.ndim == 3) {
      T szz_inc = T(0), syy_inc = T(0), sxx_inc = T(0);
      dw::phys::dw_phys_elastic_born_norm_3d_fwd(
          dt, lam, mu, dlam, dmu, ez, ey, ex, P.e_bg_in[0][i], P.e_bg_in[1][i],
          eb_x, szz_inc, syy_inc, sxx_inc);
      P.s[0][i] += szz_inc;
      P.s[1][i] += syy_inc;
      P.s[2][i] += sxx_inc;
    } else if (P.ndim == 2) {
      T syy_inc = T(0), sxx_inc = T(0);
      dw::phys::dw_phys_elastic_born_norm_2d_fwd(dt, lam, mu, dlam, dmu, ey, ex,
                                                 P.e_bg_in[1][i], eb_x, syy_inc,
                                                 sxx_inc);
      P.s[1][i] += syy_inc;
      P.s[2][i] += sxx_inc;
    } else {
      P.s[2][i] += dt * ((lam + T(2) * mu) * ex + (dlam + T(2) * dmu) * eb_x);
    }
  } else if (P.rheo_kind == 2) {
    if (P.ndim == 3) {
      P.s[0][i] += dt * (P.m[0][((mb >> 0) & 1u) ? i : j] * ez +
                         P.m[1][((mb >> 1) & 1u) ? i : j] * ey +
                         P.m[2][((mb >> 2) & 1u) ? i : j] * ex);
      P.s[1][i] += dt * (P.m[3][((mb >> 3) & 1u) ? i : j] * ez +
                         P.m[4][((mb >> 4) & 1u) ? i : j] * ey +
                         P.m[5][((mb >> 5) & 1u) ? i : j] * ex);
      P.s[2][i] += dt * (P.m[6][((mb >> 6) & 1u) ? i : j] * ez +
                         P.m[7][((mb >> 7) & 1u) ? i : j] * ey +
                         P.m[8][((mb >> 8) & 1u) ? i : j] * ex);
    } else {
      P.s[1][i] += dt * (P.m[4][((mb >> 4) & 1u) ? i : j] * ey +
                         P.m[5][((mb >> 5) & 1u) ? i : j] * ex);
      P.s[2][i] += dt * (P.m[7][((mb >> 7) & 1u) ? i : j] * ey +
                         P.m[8][((mb >> 8) & 1u) ? i : j] * ex);
    }
  } else if (P.rheo_kind == 3) {
    T const c11 = P.m[0][(mb & 1u) ? i : j];
    T const c13 = P.m[2][((mb >> 2) & 1u) ? i : j];
    T const c33 = P.m[3][((mb >> 3) & 1u) ? i : j];
    if (P.ndim == 3) {
      T const c12 = P.m[1][((mb >> 1) & 1u) ? i : j];
      T szz_inc = T(0), syy_inc = T(0), sxx_inc = T(0);
      dw::phys::dw_phys_elastic_vti_norm_3d_fwd(dt, c11, c12, c13, c33, ez, ey,
                                                ex, szz_inc, syy_inc, sxx_inc);
      P.s[0][i] += szz_inc;
      P.s[1][i] += syy_inc;
      P.s[2][i] += sxx_inc;
    } else {
      T syy_inc = T(0), sxx_inc = T(0);
      dw::phys::dw_phys_elastic_vti_norm_2d_fwd(dt, c11, c13, c33, ey, ex,
                                                syy_inc, sxx_inc);
      P.s[1][i] += syy_inc;
      P.s[2][i] += sxx_inc;
    }
  } else {
    T const m1k = P.m[0][(mb & 1u) ? i : j];
    T const m1s = P.m[3][((mb >> 3) & 1u) ? i : j];
    T const theta = (P.ndim == 3) ? (ez + ey + ex) : (ey + ex);
    int const c2k_bat = (int)((mb >> 1) & 1u), ark_bat = (int)((mb >> 2) & 1u);
    int const c2s_bat = (int)((mb >> 4) & 1u), ars_bat = (int)((mb >> 5) & 1u);
    T rk_sum = T(0);
#pragma unroll 1
    for (int32_t l = 0; l < P.n_mech; ++l) {
      int64_t const ri = (int64_t)l * r_lstride + i;
      if (P.store_r && l < DW_MAX_MECH_C) {
        T* dst = dw_pick8_ptr(l, P.r_st_k);
        if (dst) dst[i] = P.r_k[ri];
      }
      T const c2l = P.m[1][(int64_t)l * (c2k_bat ? r_lstride : P.shot_numel) +
                           (c2k_bat ? i : j)];
      T const arl =
          P.ar_is_1d
              ? P.m[2][l]
              : P.m[2][(int64_t)l * (ark_bat ? r_lstride : P.shot_numel) +
                       (ark_bat ? i : j)];
      dw::phys::dw_phys_gsls_elastic_step_fwd(arl, c2l, theta, P.r_k[ri],
                                              rk_sum);
    }
    T const bulk_inc = dt * m1k * theta + half_dt * rk_sum;
    T const e1 = (P.ndim == 3 ? ez : ey) - one_third * theta;
    T const e2 = (P.ndim == 3 ? ey : ex) - one_third * theta;
    T r1_sum = T(0), r2_sum = T(0);
#pragma unroll 1
    for (int32_t l = 0; l < P.n_mech; ++l) {
      int64_t const ri = (int64_t)l * r_lstride + i;
      if (P.store_r && l < DW_MAX_MECH_C) {
        T* d1p = dw_pick8_ptr(l, P.r_st_d1);
        T* d2p = dw_pick8_ptr(l, P.r_st_d2);
        if (d1p) d1p[i] = P.r_d1[ri];
        if (d2p) d2p[i] = P.r_d2[ri];
      }
      T const c2l = P.m[4][(int64_t)l * (c2s_bat ? r_lstride : P.shot_numel) +
                           (c2s_bat ? i : j)];
      T const arl =
          P.ar_is_1d
              ? P.m[5][l]
              : P.m[5][(int64_t)l * (ars_bat ? r_lstride : P.shot_numel) +
                       (ars_bat ? i : j)];
      dw::phys::dw_phys_gsls_elastic_step_fwd(arl, c2l, e1, P.r_d1[ri], r1_sum);
      dw::phys::dw_phys_gsls_elastic_step_fwd(arl, c2l, e2, P.r_d2[ri], r2_sum);
    }
    if (P.ndim == 3) {
      P.s[0][i] += bulk_inc + dt * m1s * e1 + half_dt * r1_sum;
      P.s[1][i] += bulk_inc + dt * m1s * e2 + half_dt * r2_sum;
      P.s[2][i] +=
          bulk_inc + dt * m1s * (-(e1 + e2)) - half_dt * (r1_sum + r2_sum);
    } else {
      P.s[1][i] += bulk_inc + dt * m1s * e1 + half_dt * r1_sum;
      P.s[2][i] += bulk_inc + dt * m1s * e2 + half_dt * r2_sum;
    }
  }
  DW_GPU_LOOP_END
}

/* ---- 3. Generic Stage S Forward Shear ----------------------------------- */
template <int Acc, typename T>
__device__ __forceinline__ void elastic_fwd_shear_gpu_impl(
    DwElasticFwdShearParams<T> P) {
  int64_t const sy = P.nx, sz = P.ny * P.nx;
  int64_t const r_lstride = P.n_shots * P.shot_numel;
  uint32_t const mb = P.m_batched_mask;
  T const dt = P.dt, half_dt = T(0.5) * dt;
  int64_t const st1 = dw_pick3_i64(P.d1, sz, sy, 1);
  int64_t const st2 = dw_pick3_i64(P.d2, sz, sy, 1);
  int64_t const p1_lo =
      dw_pick3_i64(P.d1, P.pml_h_lo[0], P.pml_h_lo[1], P.pml_h_lo[2]);
  int64_t const p1_hi =
      dw_pick3_i64(P.d1, P.pml_h_hi[0], P.pml_h_hi[1], P.pml_h_hi[2]);
  int64_t const p2_lo =
      dw_pick3_i64(P.d2, P.pml_h_lo[0], P.pml_h_lo[1], P.pml_h_lo[2]);
  int64_t const p2_hi =
      dw_pick3_i64(P.d2, P.pml_h_hi[0], P.pml_h_hi[1], P.pml_h_hi[2]);

  DW_GPU_LOOP_BEGIN(false)
  int64_t const j = z * sz + y * sy + x;
  int64_t const i = shot * P.shot_numel + j;
  int64_t const c1 = dw_pick3_i64(P.d1, z, y, x);
  int64_t const c2 = dw_pick3_i64(P.d2, z, y, x);

  T d12 = dw::stag_fwd<Acc>(P.v1, i, st2, P.rd2);
  int p12 = 0;
  if (P.is_mpml) {
    int const iz =
        (P.ndim >= 3) && (z < (P.d2 == 0 ? P.pml_h_lo[0] : P.pml_lo[0]) ||
                          z >= (P.d2 == 0 ? P.pml_h_hi[0] : P.pml_hi[0]));
    int const iy =
        (P.ndim >= 2) && (y < (P.d2 == 1 ? P.pml_h_lo[1] : P.pml_lo[1]) ||
                          y >= (P.d2 == 1 ? P.pml_h_hi[1] : P.pml_hi[1]));
    int const ix = (x < (P.d2 == 2 ? P.pml_h_lo[2] : P.pml_lo[2]) ||
                    x >= (P.d2 == 2 ? P.pml_h_hi[2] : P.pml_hi[2]));
    p12 = iz || iy || ix;
  } else {
    p12 = (c2 < p2_lo || c2 >= p2_hi);
  }
  if (p12) {
    int64_t const si = dw_slab_i(P.slab, P.d2, shot, z, y, x, P.ny, P.nx);
    T const a2 = P.is_mpml ? P.ah2[j] : P.ah2[c2];
    T const b2 = P.is_mpml ? P.bh2[j] : P.bh2[c2];
    T const m = a2 * P.mv12[si] + b2 * d12;
    P.mv12[si] = m;
    if (!P.is_mpml && P.ndim == 3 && P.mv_collar)
      P.mv_collar[shot * P.collar.shot_numel +
                  dw_elastic_collar_sh_idx(P.collar, P.sh_id12, P.d2, z, y, x,
                                           P.ny, P.nx, P.z0, P.y0, P.x0)] = m;
    d12 += m;
  }

  T d21 = dw::stag_fwd<Acc>(P.v2, i, st1, P.rd1);
  int p21 = 0;
  if (P.is_mpml) {
    int const iz =
        (P.ndim >= 3) && (z < (P.d1 == 0 ? P.pml_h_lo[0] : P.pml_lo[0]) ||
                          z >= (P.d1 == 0 ? P.pml_h_hi[0] : P.pml_hi[0]));
    int const iy =
        (P.ndim >= 2) && (y < (P.d1 == 1 ? P.pml_h_lo[1] : P.pml_lo[1]) ||
                          y >= (P.d1 == 1 ? P.pml_h_hi[1] : P.pml_hi[1]));
    int const ix = (x < (P.d1 == 2 ? P.pml_h_lo[2] : P.pml_lo[2]) ||
                    x >= (P.d1 == 2 ? P.pml_h_hi[2] : P.pml_hi[2]));
    p21 = iz || iy || ix;
  } else {
    p21 = (c1 < p1_lo || c1 >= p1_hi);
  }
  if (p21) {
    int64_t const si = dw_slab_i(P.slab, P.d1, shot, z, y, x, P.ny, P.nx);
    T const a1 = P.is_mpml ? P.ah1[j] : P.ah1[c1];
    T const b1 = P.is_mpml ? P.bh1[j] : P.bh1[c1];
    T const m = a1 * P.mv21[si] + b1 * d21;
    P.mv21[si] = m;
    if (!P.is_mpml && P.ndim == 3 && P.mv_collar)
      P.mv_collar[shot * P.collar.shot_numel +
                  dw_elastic_collar_sh_idx(P.collar, P.sh_id21, P.d1, z, y, x,
                                           P.ny, P.nx, P.z0, P.y0, P.x0)] = m;
    d21 += m;
  }

  T const sv = d12 + d21;
  if (P.s_bg_out) P.s_bg_out[i] = sv;
  if (P.store_s && P.st) P.st[i] = sv;
  if (P.rheo_kind == 0) {
    if (P.s && P.m[0]) {
      T sh_inc = T(0);
      dw::phys::dw_phys_elastic_shear_fwd(dt, P.m[0][(mb & 1u) ? i : j], sv,
                                          sh_inc);
      P.s[i] += sh_inc;
    }
  } else if (P.rheo_kind == 1) {
    T sh_inc = T(0);
    dw::phys::dw_phys_elastic_shear_born_sc_fwd(
        dt, P.m[0][(mb & 1u) ? i : j], P.m[1][((mb >> 1) & 1u) ? i : j], sv,
        P.s_bg_in[i], sh_inc);
    P.s[i] += sh_inc;
  } else {
    T const m0v = P.m[0][(mb & 1u) ? i : j];
    int const c2_bat = (int)((mb >> 1) & 1u), ar_bat = (int)((mb >> 2) & 1u);
    T r_sum = T(0);
#pragma unroll 1
    for (int32_t l = 0; l < P.n_mech; ++l) {
      int64_t const ri = (int64_t)l * r_lstride + i;
      if (P.store_r && l < DW_MAX_MECH_C) {
        T* dst = dw_pick8_ptr(l, P.r_st);
        if (dst) dst[i] = P.r_p[ri];
      }
      T const c2l = P.m[1][(int64_t)l * (c2_bat ? r_lstride : P.shot_numel) +
                           (c2_bat ? i : j)];
      T const arl =
          P.ar_is_1d ? P.m[2][l]
                     : P.m[2][(int64_t)l * (ar_bat ? r_lstride : P.shot_numel) +
                              (ar_bat ? i : j)];
      dw::phys::dw_phys_gsls_elastic_step_fwd(arl, c2l, sv, P.r_p[ri], r_sum);
    }
    P.s[i] += dt * m0v * sv + half_dt * r_sum;
  }
  DW_GPU_LOOP_END
}

/* ---- 4. Unfused Backward Stage S^T & V^T (Born / Visco / PM / BC / ops) - */
template <int Acc, typename T>
__device__ __forceinline__ void elastic_bwd_v_gpu_impl(
    DwElasticBwdVParams<T> P) {
  int64_t const sy = P.nx, sz = P.ny * P.nx;
  int64_t const st_ax = dw_pick3_i64(P.axis, sz, sy, 1);
  DW_GPU_LOOP_BEGIN(false)
  int64_t const i = shot * P.shot_numel + z * sz + y * sy + x;
  T dv = dw::stag_fwd<Acc>(P.q_n, i, st_ax, P.rd_ax);
  if (P.n_sh >= 1)
    dv += dw::stag_bwd<Acc>(P.q_s0, i, dw_pick3_i64(P.o0, sz, sy, 1), P.rd_o0);
  if (P.n_sh >= 2)
    dv += dw::stag_bwd<Acc>(P.q_s1, i, dw_pick3_i64(P.o1, sz, sy, 1), P.rd_o1);
  P.v_adj[i] -= dv;
  DW_GPU_LOOP_END
}

template <int Acc, typename T>
__device__ __forceinline__ void elastic_bwd_v_all_gpu_impl(
    DwElasticBwdVAllParams<T> P) {
  int64_t const sy = P.nx, sz = P.ny * P.nx;
  DW_GPU_LOOP_BEGIN(false)
  int64_t const i = shot * P.shot_numel + z * sz + y * sy + x;
  if (x < P.x1_h) {
    T dv = dw::stag_fwd<Acc>(P.q_n[2], i, 1, P.rd[2]);
    if (P.ndim >= 2) dv += dw::stag_bwd<Acc>(P.q_s0[2], i, sy, P.rd[1]);
    if (P.ndim >= 3) dv += dw::stag_bwd<Acc>(P.q_s1[2], i, sz, P.rd[0]);
    P.v_adj[2][i] -= dv;
  }
  if (P.ndim >= 2 && y < P.y1_h) {
    T dv = dw::stag_fwd<Acc>(P.q_n[1], i, sy, P.rd[1]);
    dv += dw::stag_bwd<Acc>(P.q_s0[1], i, 1, P.rd[2]);
    if (P.ndim >= 3) dv += dw::stag_bwd<Acc>(P.q_s1[1], i, sz, P.rd[0]);
    P.v_adj[1][i] -= dv;
  }
  if (P.ndim >= 3 && z < P.z1_h) {
    T dv = dw::stag_fwd<Acc>(P.q_n[0], i, sz, P.rd[0]);
    dv += dw::stag_bwd<Acc>(P.q_s0[0], i, sy, P.rd[1]);
    dv += dw::stag_bwd<Acc>(P.q_s1[0], i, 1, P.rd[2]);
    P.v_adj[0][i] -= dv;
  }
  DW_GPU_LOOP_END
}

template <int Acc, typename T>
__device__ __forceinline__ void elastic_bwd_sigma_gpu_impl(
    DwElasticBwdSigmaParams<T> P) {
  int64_t const sy = P.nx, sz = P.ny * P.nx;
  int64_t const st0 = dw_pick3_i64(P.d0, sz, sy, 1);
  DW_GPU_LOOP_BEGIN(false)
  int64_t const i = shot * P.shot_numel + z * sz + y * sy + x;
  if (!P.is_shear) {
    P.s_adj[i] -= dw::stag_bwd<Acc>(P.p0, i, st0, P.rd0);
  } else {
    int64_t const st1 = dw_pick3_i64(P.d1, sz, sy, 1);
    P.s_adj[i] -= dw::stag_fwd<Acc>(P.p0, i, st0, P.rd0) +
                  dw::stag_fwd<Acc>(P.p1, i, st1, P.rd1);
  }
  DW_GPU_LOOP_END
}

template <int Acc, typename T>
__device__ __forceinline__ void elastic_bwd_sigma_all_gpu_impl(
    DwElasticBwdSigmaAllParams<T> P) {
  int64_t const sy = P.nx, sz = P.ny * P.nx;
  DW_GPU_LOOP_BEGIN(false)
  int64_t const i = shot * P.shot_numel + z * sz + y * sy + x;
  P.s_n[2][i] -= dw::stag_bwd<Acc>(P.p_n[2], i, 1, P.rd[2]);
  if (P.ndim >= 2) {
    P.s_n[1][i] -= dw::stag_bwd<Acc>(P.p_n[1], i, sy, P.rd[1]);
    if (y < P.y1_h && x < P.x1_h) {
      P.s_sh[2][i] -= dw::stag_fwd<Acc>(P.p12[2], i, 1, P.rd[2]) +
                      dw::stag_fwd<Acc>(P.p21[2], i, sy, P.rd[1]);
    }
  }
  if (P.ndim >= 3) {
    P.s_n[0][i] -= dw::stag_bwd<Acc>(P.p_n[0], i, sz, P.rd[0]);
    if (z < P.z1_h && y < P.y1_h) {
      P.s_sh[0][i] -= dw::stag_fwd<Acc>(P.p12[0], i, sy, P.rd[1]) +
                      dw::stag_fwd<Acc>(P.p21[0], i, sz, P.rd[0]);
    }
    if (z < P.z1_h && x < P.x1_h) {
      P.s_sh[1][i] -= dw::stag_fwd<Acc>(P.p12[1], i, 1, P.rd[2]) +
                      dw::stag_fwd<Acc>(P.p21[1], i, sz, P.rd[0]);
    }
  }
  DW_GPU_LOOP_END
}

/* Shared PML-weighted staggered adjoint stencil helper for 2D/3D fused
 * backward kernels (eliminates 18 repeated stag_{bwd,fwd}_fn lambdas). */
template <int Acc, bool IsFwd, typename T>
__device__ __forceinline__ T el_bwd_pml_stag_gpu(
    const T* __restrict__ dual, const T* __restrict__ mem,
    const T* __restrict__ b_prof, const DwPmlSlab& slab, int ax, int64_t shot,
    int64_t z, int64_t y, int64_t x, int64_t ny, int64_t nx, int64_t i,
    int64_t j, int64_t stride, int64_t c0, int64_t c_lo, int64_t c_hi,
    int64_t pml_lo, int64_t pml_hi, int is_mpml, int other_in_pml,
    bool fast_int, T rd) {
  if (!is_mpml && fast_int) {
    if constexpr (IsFwd)
      return dw::stag_fwd<Acc>(dual, i, stride, rd);
    else
      return dw::stag_bwd<Acc>(dual, i, stride, rd);
  }
  auto term = [&](int d) -> T {
    int64_t const cc = c0 + d;
    if (cc < c_lo || cc >= c_hi) return T(0);
    int64_t const io = i + (int64_t)d * stride;
    T const val = dual[io];
    int const in_ax = (cc < pml_lo || cc >= pml_hi);
    if (is_mpml ? (other_in_pml || in_ax) : in_ax) {
      int64_t const zz = (ax == 0) ? cc : z;
      int64_t const yy = (ax == 1) ? cc : y;
      int64_t const xx = (ax == 2) ? cc : x;
      int64_t const si = dw_slab_i(slab, ax, shot, zz, yy, xx, ny, nx);
      T const b0 = is_mpml ? b_prof[j + (int64_t)d * stride] : b_prof[cc];
      return val + b0 * (val + mem[si]);
    }
    return val;
  };
  if constexpr (IsFwd)
    return dw::stag_fwd_fn<Acc, T>(term, rd);
  else
    return dw::stag_bwd_fn<Acc, T>(term, rd);
}

/* ---- 5a. Fused 2D Backward Stage S^T & V^T (elastic & VTI) -------------- */
template <int Acc, typename T>
__device__ __forceinline__ void elastic_bwd_v_2d_f_gpu_impl(
    DwElasticBwdV3DFusedParams<T> P) {
  constexpr int64_t R = Acc / 2;
  int64_t const sy = P.nx;
  DW_GPU_LOOP_2D_BEGIN
  int64_t const j = y * sy + x;
  int64_t const i = shot * P.shot_numel + j;
  bool const strict_int =
      (x >= dw_max2(P.x0, dw_max2(P.pml_lo[2], P.pml_h_lo[2])) + R &&
       x < dw_min2(P.x1_h, dw_min2(P.pml_hi[2], P.pml_h_hi[2])) - R &&
       y >= dw_max2(P.y0, dw_max2(P.pml_lo[1], P.pml_h_lo[1])) + R &&
       y < dw_min2(P.y1_h, dw_min2(P.pml_hi[1], P.pml_h_hi[1])) - R);
  if (strict_int) {
    P.v_adj[2][i] -= dw::stag_fwd<Acc>(P.q_n[2], i, 1, P.rd[2]) +
                     dw::stag_bwd<Acc>(P.q_sh[2], i, sy, P.rd[1]);
    P.v_adj[1][i] -= dw::stag_fwd<Acc>(P.q_n[1], i, sy, P.rd[1]) +
                     dw::stag_bwd<Acc>(P.q_sh[2], i, 1, P.rd[2]);
    continue;
  }
  int const in_y = (y < P.pml_lo[1] || y >= P.pml_hi[1]);
  int const in_x = (x < P.pml_lo[2] || x >= P.pml_hi[2]);
  if (x < P.x1_h) {
    P.v_adj[2][i] -=
        dw::stag_fwd<Acc>(P.q_n[2], i, 1, P.rd[2]) +
        el_bwd_pml_stag_gpu<Acc, false>(
            P.q_sh[2], P.mv_sh[5], P.bh[1], P.slab, 1, shot, 0, y, x, P.ny,
            P.nx, i, j, sy, y, P.y0, P.y1_h, P.pml_h_lo[1], P.pml_h_hi[1],
            P.is_mpml, in_x, false, P.rd[1]);
  }
  if (y < P.y1_h) {
    P.v_adj[1][i] -= dw::stag_fwd<Acc>(P.q_n[1], i, sy, P.rd[1]) +
                     el_bwd_pml_stag_gpu<Acc, false>(
                         P.q_sh[2], P.mv_sh[4], P.bh[2], P.slab, 2, shot, 0, y,
                         x, P.ny, P.nx, i, j, 1, x, P.x0, P.x1_h, P.pml_h_lo[2],
                         P.pml_h_hi[2], P.is_mpml, in_y, false, P.rd[2]);
  }
  DW_GPU_LOOP_END
}

template <int Acc, typename T>
__device__ __forceinline__ void elastic_bwd_s_2d_f_gpu_impl(
    DwElasticBwdS3DFusedParams<T> P) {
  constexpr int64_t R = Acc / 2;
  int64_t const sy = P.nx;
  DW_GPU_LOOP_2D_BEGIN
  int64_t const j = y * sy + x;
  int64_t const i = shot * P.shot_numel + j;
  bool const strict_int =
      (x >= dw_max2(P.x0, dw_max2(P.pml_lo[2], P.pml_h_lo[2])) + R &&
       x < dw_min2(P.x1_h, dw_min2(P.pml_hi[2], P.pml_h_hi[2])) - R &&
       y >= dw_max2(P.y0, dw_max2(P.pml_lo[1], P.pml_h_lo[1])) + R &&
       y < dw_min2(P.y1_h, dw_min2(P.pml_hi[1], P.pml_h_hi[1])) - R);
  if (strict_int) {
    P.s_n[2][i] -= dw::stag_bwd<Acc>(P.b_w[2], i, 1, P.rd[2]);
    P.s_n[1][i] -= dw::stag_bwd<Acc>(P.b_w[1], i, sy, P.rd[1]);
    P.s_sh[2][i] -= dw::stag_fwd<Acc>(P.b_w[1], i, 1, P.rd[2]) +
                    dw::stag_fwd<Acc>(P.b_w[2], i, sy, P.rd[1]);
    continue;
  }
  int const in_y = (y < P.pml_lo[1] || y >= P.pml_hi[1]);
  int const in_x = (x < P.pml_lo[2] || x >= P.pml_hi[2]);
  P.s_n[2][i] -= el_bwd_pml_stag_gpu<Acc, false>(
      P.b_w[2], P.ms_n[2], P.bh[2], P.slab, 2, shot, 0, y, x, P.ny, P.nx, i, j,
      1, x, P.x0, P.x1_h, P.pml_h_lo[2], P.pml_h_hi[2], P.is_mpml, in_y, false,
      P.rd[2]);
  P.s_n[1][i] -= el_bwd_pml_stag_gpu<Acc, false>(
      P.b_w[1], P.ms_n[1], P.bh[1], P.slab, 1, shot, 0, y, x, P.ny, P.nx, i, j,
      sy, y, P.y0, P.y1_h, P.pml_h_lo[1], P.pml_h_hi[1], P.is_mpml, in_x, false,
      P.rd[1]);
  if (y < P.y1_h && x < P.x1_h) {
    P.s_sh[2][i] -= el_bwd_pml_stag_gpu<Acc, true>(
                        P.b_w[1], P.ms_sh[3], P.b[2], P.slab, 2, shot, 0, y, x,
                        P.ny, P.nx, i, j, 1, x, P.x0, P.x1, P.pml_lo[2],
                        P.pml_hi[2], P.is_mpml, in_y, false, P.rd[2]) +
                    el_bwd_pml_stag_gpu<Acc, true>(
                        P.b_w[2], P.ms_sh[5], P.b[1], P.slab, 1, shot, 0, y, x,
                        P.ny, P.nx, i, j, sy, y, P.y0, P.y1, P.pml_lo[1],
                        P.pml_hi[1], P.is_mpml, in_x, false, P.rd[1]);
  }
  DW_GPU_LOOP_END
}

/* ---- 5b. High-Occupancy Direct 3D Backward Stage S^T (with strict_int) -- */
template <int Acc, typename T>
__device__ __forceinline__ void elastic_bwd_v_3d_f_gpu_impl(
    DwElasticBwdV3DFusedParams<T> P) {
  constexpr int64_t R = Acc / 2;
  int64_t const sy = P.nx, sz = P.ny * P.nx;
  int64_t const z_ilo = dw_max2(P.z0, dw_max2(P.pml_lo[0], P.pml_h_lo[0])) + R;
  int64_t const z_ihi =
      dw_min2(P.z1_h, dw_min2(P.pml_hi[0], P.pml_h_hi[0])) - R;
  int64_t const y_ilo = dw_max2(P.y0, dw_max2(P.pml_lo[1], P.pml_h_lo[1])) + R;
  int64_t const y_ihi =
      dw_min2(P.y1_h, dw_min2(P.pml_hi[1], P.pml_h_hi[1])) - R;
  int64_t const x_ilo = dw_max2(P.x0, dw_max2(P.pml_lo[2], P.pml_h_lo[2])) + R;
  int64_t const x_ihi =
      dw_min2(P.x1_h, dw_min2(P.pml_hi[2], P.pml_h_hi[2])) - R;

  int64_t const x = (int64_t)blockIdx.x * blockDim.x + threadIdx.x + P.x0;
  if (x >= P.x1) return;
  int64_t const y_init = (int64_t)blockIdx.y * blockDim.y + threadIdx.y + P.y0;
  int64_t const y_step = (int64_t)gridDim.y * blockDim.y;
  int64_t const z_init = (int64_t)blockIdx.z * blockDim.z + threadIdx.z;
  int64_t const z_step = (int64_t)gridDim.z * blockDim.z;
  int64_t const nz_box = P.z1 - P.z0;
  int64_t const z_lim = nz_box * P.n_shots;
  bool const x_int = (x >= x_ilo && x < x_ihi);

  for (int64_t y = y_init; y < P.y1; y += y_step) {
    bool const xy_int = x_int && (y >= y_ilo && y < y_ihi);
    for (int64_t z_all = z_init; z_all < z_lim; z_all += z_step) {
      int64_t const shot = (P.n_shots == 1) ? 0 : (z_all / nz_box);
      int64_t const z = (z_all - shot * nz_box) + P.z0;
      int64_t const j = z * sz + y * sy + x;
      int64_t const i = shot * P.shot_numel + j;

      if (xy_int && z >= z_ilo && z < z_ihi) {
        P.v_adj[2][i] -= dw::stag_fwd<Acc>(P.q_n[2], i, 1, P.rd[2]) +
                         dw::stag_bwd<Acc>(P.q_sh[2], i, sy, P.rd[1]) +
                         dw::stag_bwd<Acc>(P.q_sh[1], i, sz, P.rd[0]);
        P.v_adj[1][i] -= dw::stag_fwd<Acc>(P.q_n[1], i, sy, P.rd[1]) +
                         dw::stag_bwd<Acc>(P.q_sh[2], i, 1, P.rd[2]) +
                         dw::stag_bwd<Acc>(P.q_sh[0], i, sz, P.rd[0]);
        P.v_adj[0][i] -= dw::stag_fwd<Acc>(P.q_n[0], i, sz, P.rd[0]) +
                         dw::stag_bwd<Acc>(P.q_sh[0], i, sy, P.rd[1]) +
                         dw::stag_bwd<Acc>(P.q_sh[1], i, 1, P.rd[2]);
        continue;
      }

      bool const y_int = (y >= y_ilo && y < y_ihi);
      bool const z_int = (z >= z_ilo && z < z_ihi);
      int const in_z = (z < P.pml_lo[0] || z >= P.pml_hi[0]);
      int const in_y = (y < P.pml_lo[1] || y >= P.pml_hi[1]);
      int const in_x = (x < P.pml_lo[2] || x >= P.pml_hi[2]);
      if (x < P.x1_h) {
        T dv = dw::stag_fwd<Acc>(P.q_n[2], i, 1, P.rd[2]);
        dv += el_bwd_pml_stag_gpu<Acc, false>(
            P.q_sh[2], P.mv_sh[5], P.bh[1], P.slab, 1, shot, z, y, x, P.ny,
            P.nx, i, j, sy, y, P.y0, P.y1_h, P.pml_h_lo[1], P.pml_h_hi[1],
            P.is_mpml, in_z || in_x, y_int, P.rd[1]);
        dv += el_bwd_pml_stag_gpu<Acc, false>(
            P.q_sh[1], P.mv_sh[3], P.bh[0], P.slab, 0, shot, z, y, x, P.ny,
            P.nx, i, j, sz, z, P.z0, P.z1_h, P.pml_h_lo[0], P.pml_h_hi[0],
            P.is_mpml, in_y || in_x, z_int, P.rd[0]);
        P.v_adj[2][i] -= dv;
      }
      if (y < P.y1_h) {
        T dv = dw::stag_fwd<Acc>(P.q_n[1], i, sy, P.rd[1]);
        dv += el_bwd_pml_stag_gpu<Acc, false>(
            P.q_sh[2], P.mv_sh[4], P.bh[2], P.slab, 2, shot, z, y, x, P.ny,
            P.nx, i, j, 1, x, P.x0, P.x1_h, P.pml_h_lo[2], P.pml_h_hi[2],
            P.is_mpml, in_z || in_y, x_int, P.rd[2]);
        dv += el_bwd_pml_stag_gpu<Acc, false>(
            P.q_sh[0], P.mv_sh[1], P.bh[0], P.slab, 0, shot, z, y, x, P.ny,
            P.nx, i, j, sz, z, P.z0, P.z1_h, P.pml_h_lo[0], P.pml_h_hi[0],
            P.is_mpml, in_y || in_x, z_int, P.rd[0]);
        P.v_adj[1][i] -= dv;
      }
      if (z < P.z1_h) {
        T dv = dw::stag_fwd<Acc>(P.q_n[0], i, sz, P.rd[0]);
        dv += el_bwd_pml_stag_gpu<Acc, false>(
            P.q_sh[0], P.mv_sh[0], P.bh[1], P.slab, 1, shot, z, y, x, P.ny,
            P.nx, i, j, sy, y, P.y0, P.y1_h, P.pml_h_lo[1], P.pml_h_hi[1],
            P.is_mpml, in_z || in_x, y_int, P.rd[1]);
        dv += el_bwd_pml_stag_gpu<Acc, false>(
            P.q_sh[1], P.mv_sh[2], P.bh[2], P.slab, 2, shot, z, y, x, P.ny,
            P.nx, i, j, 1, x, P.x0, P.x1_h, P.pml_h_lo[2], P.pml_h_hi[2],
            P.is_mpml, in_z || in_y, x_int, P.rd[2]);
        P.v_adj[0][i] -= dv;
      }
    }
  }
}

/* ---- 5c. High-Occupancy Direct 3D Backward Stage V^T (with strict_int) -- */
template <int Acc, typename T>
__device__ __forceinline__ void elastic_bwd_s_3d_f_gpu_impl(
    DwElasticBwdS3DFusedParams<T> P) {
  constexpr int64_t R = Acc / 2;
  int64_t const sy = P.nx, sz = P.ny * P.nx;
  int64_t const z_ilo = dw_max2(P.z0, dw_max2(P.pml_lo[0], P.pml_h_lo[0])) + R;
  int64_t const z_ihi =
      dw_min2(P.z1_h, dw_min2(P.pml_hi[0], P.pml_h_hi[0])) - R;
  int64_t const y_ilo = dw_max2(P.y0, dw_max2(P.pml_lo[1], P.pml_h_lo[1])) + R;
  int64_t const y_ihi =
      dw_min2(P.y1_h, dw_min2(P.pml_hi[1], P.pml_h_hi[1])) - R;
  int64_t const x_ilo = dw_max2(P.x0, dw_max2(P.pml_lo[2], P.pml_h_lo[2])) + R;
  int64_t const x_ihi =
      dw_min2(P.x1_h, dw_min2(P.pml_hi[2], P.pml_h_hi[2])) - R;

  int64_t const x = (int64_t)blockIdx.x * blockDim.x + threadIdx.x + P.x0;
  if (x >= P.x1) return;
  int64_t const y_init = (int64_t)blockIdx.y * blockDim.y + threadIdx.y + P.y0;
  int64_t const y_step = (int64_t)gridDim.y * blockDim.y;
  int64_t const z_init = (int64_t)blockIdx.z * blockDim.z + threadIdx.z;
  int64_t const z_step = (int64_t)gridDim.z * blockDim.z;
  int64_t const nz_box = P.z1 - P.z0;
  int64_t const z_lim = nz_box * P.n_shots;
  bool const x_int = (x >= x_ilo && x < x_ihi);

  for (int64_t y = y_init; y < P.y1; y += y_step) {
    bool const xy_int = x_int && (y >= y_ilo && y < y_ihi);
    for (int64_t z_all = z_init; z_all < z_lim; z_all += z_step) {
      int64_t const shot = (P.n_shots == 1) ? 0 : (z_all / nz_box);
      int64_t const z = (z_all - shot * nz_box) + P.z0;
      int64_t const j = z * sz + y * sy + x;
      int64_t const i = shot * P.shot_numel + j;

      if (xy_int && z >= z_ilo && z < z_ihi) {
        P.s_n[2][i] -= dw::stag_bwd<Acc>(P.b_w[2], i, 1, P.rd[2]);
        P.s_n[1][i] -= dw::stag_bwd<Acc>(P.b_w[1], i, sy, P.rd[1]);
        P.s_n[0][i] -= dw::stag_bwd<Acc>(P.b_w[0], i, sz, P.rd[0]);
        P.s_sh[2][i] -= dw::stag_fwd<Acc>(P.b_w[1], i, 1, P.rd[2]) +
                        dw::stag_fwd<Acc>(P.b_w[2], i, sy, P.rd[1]);
        P.s_sh[0][i] -= dw::stag_fwd<Acc>(P.b_w[0], i, sy, P.rd[1]) +
                        dw::stag_fwd<Acc>(P.b_w[1], i, sz, P.rd[0]);
        P.s_sh[1][i] -= dw::stag_fwd<Acc>(P.b_w[0], i, 1, P.rd[2]) +
                        dw::stag_fwd<Acc>(P.b_w[2], i, sz, P.rd[0]);
        continue;
      }

      bool const y_int = (y >= y_ilo && y < y_ihi);
      bool const z_int = (z >= z_ilo && z < z_ihi);
      int const in_z = (z < P.pml_lo[0] || z >= P.pml_hi[0]);
      int const in_y = (y < P.pml_lo[1] || y >= P.pml_hi[1]);
      int const in_x = (x < P.pml_lo[2] || x >= P.pml_hi[2]);
      P.s_n[2][i] -= el_bwd_pml_stag_gpu<Acc, false>(
          P.b_w[2], P.ms_n[2], P.bh[2], P.slab, 2, shot, z, y, x, P.ny, P.nx, i,
          j, 1, x, P.x0, P.x1_h, P.pml_h_lo[2], P.pml_h_hi[2], P.is_mpml,
          in_z || in_y, x_int, P.rd[2]);
      P.s_n[1][i] -= el_bwd_pml_stag_gpu<Acc, false>(
          P.b_w[1], P.ms_n[1], P.bh[1], P.slab, 1, shot, z, y, x, P.ny, P.nx, i,
          j, sy, y, P.y0, P.y1_h, P.pml_h_lo[1], P.pml_h_hi[1], P.is_mpml,
          in_z || in_x, y_int, P.rd[1]);
      P.s_n[0][i] -= el_bwd_pml_stag_gpu<Acc, false>(
          P.b_w[0], P.ms_n[0], P.bh[0], P.slab, 0, shot, z, y, x, P.ny, P.nx, i,
          j, sz, z, P.z0, P.z1_h, P.pml_h_lo[0], P.pml_h_hi[0], P.is_mpml,
          in_y || in_x, z_int, P.rd[0]);
      if (y < P.y1_h && x < P.x1_h) {
        P.s_sh[2][i] -=
            el_bwd_pml_stag_gpu<Acc, true>(
                P.b_w[1], P.ms_sh[3], P.b[2], P.slab, 2, shot, z, y, x, P.ny,
                P.nx, i, j, 1, x, P.x0, P.x1, P.pml_lo[2], P.pml_hi[2],
                P.is_mpml, in_z || in_y, x_int, P.rd[2]) +
            el_bwd_pml_stag_gpu<Acc, true>(
                P.b_w[2], P.ms_sh[5], P.b[1], P.slab, 1, shot, z, y, x, P.ny,
                P.nx, i, j, sy, y, P.y0, P.y1, P.pml_lo[1], P.pml_hi[1],
                P.is_mpml, in_z || in_x, y_int, P.rd[1]);
      }
      if (z < P.z1_h && y < P.y1_h) {
        P.s_sh[0][i] -=
            el_bwd_pml_stag_gpu<Acc, true>(
                P.b_w[0], P.ms_sh[0], P.b[1], P.slab, 1, shot, z, y, x, P.ny,
                P.nx, i, j, sy, y, P.y0, P.y1, P.pml_lo[1], P.pml_hi[1],
                P.is_mpml, in_z || in_x, y_int, P.rd[1]) +
            el_bwd_pml_stag_gpu<Acc, true>(
                P.b_w[1], P.ms_sh[2], P.b[0], P.slab, 0, shot, z, y, x, P.ny,
                P.nx, i, j, sz, z, P.z0, P.z1, P.pml_lo[0], P.pml_hi[0],
                P.is_mpml, in_y || in_x, z_int, P.rd[0]);
      }
      if (z < P.z1_h && x < P.x1_h) {
        P.s_sh[1][i] -=
            el_bwd_pml_stag_gpu<Acc, true>(
                P.b_w[0], P.ms_sh[1], P.b[2], P.slab, 2, shot, z, y, x, P.ny,
                P.nx, i, j, 1, x, P.x0, P.x1, P.pml_lo[2], P.pml_hi[2],
                P.is_mpml, in_z || in_y, x_int, P.rd[2]) +
            el_bwd_pml_stag_gpu<Acc, true>(
                P.b_w[2], P.ms_sh[4], P.b[0], P.slab, 0, shot, z, y, x, P.ny,
                P.nx, i, j, sz, z, P.z0, P.z1, P.pml_lo[0], P.pml_hi[0],
                P.is_mpml, in_y || in_x, z_int, P.rd[0]);
      }
    }
  }
}

/* Shared 3D velocity-carrier strain-rate + packed mv-collar reconstruction
 * helpers (used by both fused prep_s_3d_vc and unfused grad_s_3d_vc). */
template <int Acc, typename T>
__device__ __forceinline__ void el_vc_norm_strain_3d(
    const T* const v_st[3], const T* __restrict__ mc,
    const DwElasticCollarMeta& C, int64_t i, int64_t z, int64_t y, int64_t x,
    int64_t ny, int64_t nx, int64_t z0, int64_t y0, int64_t x0, const T rd[3],
    T& ez, T& ey, T& ex) {
  int64_t const sy = nx, sz = ny * nx;
  ez = dw::stag_bwd<Acc>(v_st[0], i, sz, rd[0]);
  if (mc && (z < C.n_lo_end[0] || z >= C.n_hi_beg[0]))
    ez += mc[dw_elastic_collar_n_idx(C, 0, z, y, x, ny, nx, z0, y0, x0)];
  ey = dw::stag_bwd<Acc>(v_st[1], i, sy, rd[1]);
  if (mc && (y < C.n_lo_end[1] || y >= C.n_hi_beg[1]))
    ey += mc[dw_elastic_collar_n_idx(C, 1, z, y, x, ny, nx, z0, y0, x0)];
  ex = dw::stag_bwd<Acc>(v_st[2], i, 1, rd[2]);
  if (mc && (x < C.n_lo_end[2] || x >= C.n_hi_beg[2]))
    ex += mc[dw_elastic_collar_n_idx(C, 2, z, y, x, ny, nx, z0, y0, x0)];
}

template <int Acc, typename T>
__device__ __forceinline__ T
el_vc_shear_strain_3d(const T* const v_st[3], const T* __restrict__ mc,
                      const DwElasticCollarMeta& C, int64_t i, int64_t z,
                      int64_t y, int64_t x, int64_t ny, int64_t nx, int64_t z0,
                      int64_t y0, int64_t x0, const T rd[3], int p) {
  int64_t const sy = nx, sz = ny * nx;
  if (p == 0) {
    T d12 = dw::stag_fwd<Acc>(v_st[0], i, sy, rd[1]);
    if (mc && (y < C.h_lo_end[1] || y >= C.h_hi_beg[1]))
      d12 += mc[dw_elastic_collar_sh_idx(C, 0, 1, z, y, x, ny, nx, z0, y0, x0)];
    T d21 = dw::stag_fwd<Acc>(v_st[1], i, sz, rd[0]);
    if (mc && (z < C.h_lo_end[0] || z >= C.h_hi_beg[0]))
      d21 += mc[dw_elastic_collar_sh_idx(C, 1, 0, z, y, x, ny, nx, z0, y0, x0)];
    return d12 + d21;
  }
  if (p == 1) {
    T d12 = dw::stag_fwd<Acc>(v_st[0], i, 1, rd[2]);
    if (mc && (x < C.h_lo_end[2] || x >= C.h_hi_beg[2]))
      d12 += mc[dw_elastic_collar_sh_idx(C, 2, 2, z, y, x, ny, nx, z0, y0, x0)];
    T d21 = dw::stag_fwd<Acc>(v_st[2], i, sz, rd[0]);
    if (mc && (z < C.h_lo_end[0] || z >= C.h_hi_beg[0]))
      d21 += mc[dw_elastic_collar_sh_idx(C, 3, 0, z, y, x, ny, nx, z0, y0, x0)];
    return d12 + d21;
  }
  T d12 = dw::stag_fwd<Acc>(v_st[1], i, 1, rd[2]);
  if (mc && (x < C.h_lo_end[2] || x >= C.h_hi_beg[2]))
    d12 += mc[dw_elastic_collar_sh_idx(C, 4, 2, z, y, x, ny, nx, z0, y0, x0)];
  T d21 = dw::stag_fwd<Acc>(v_st[2], i, sy, rd[1]);
  if (mc && (y < C.h_lo_end[1] || y >= C.h_hi_beg[1]))
    d21 += mc[dw_elastic_collar_sh_idx(C, 5, 1, z, y, x, ny, nx, z0, y0, x0)];
  return d12 + d21;
}

/* Shared helper for 3D normal-stress adjoint + model-gradient accumulation
 * (used by both the branch-free interior and PML-collar paths in
 * elastic_bwd_prep_s_3d_vc_gpu_impl). */
template <typename T>
__device__ __forceinline__ void elastic_bwd_norm_3d_adj_grad_gpu(
    const DwElasticBwdV3DFusedParams<T>& P, int64_t i, int64_t j, T svz, T svy,
    T svx, T ez, T ey, T ex, T& qz, T& qy, T& qx) {
  T const dt = P.dt, sr = P.sr;
  uint32_t const mb = P.m_batched_mask, ga = P.gm_active_mask,
                 gps = P.gm_per_shot_mask;
  if (!P.is_vti) {
    T const lam = P.m_n[0][(mb & 1u) ? i : j];
    T const mu = P.m_n[1][((mb >> 1) & 1u) ? i : j];
    dw::phys::dw_phys_elastic_iso_norm_3d_adj(dt, lam, mu, svz, svy, svx, qz,
                                              qy, qx);
    if (ga & 3u) {
      T gl, gm;
      dw::phys::dw_phys_elastic_iso_norm_3d_grad(dt, svz, svy, svx, ez, ey, ex,
                                                 gl, gm);
      if ((ga & 1u) && P.gm_n[0])
        dw_acc_grad(P.gm_n[0], i, j, (int32_t)(gps & 1u), P.n_shots, gl * sr);
      if (((ga >> 1) & 1u) && P.gm_n[1])
        dw_acc_grad(P.gm_n[1], i, j, (int32_t)((gps >> 1) & 1u), P.n_shots,
                    gm * sr);
    }
  } else {
    T const c11 = P.m_n[0][(mb & 1u) ? i : j];
    T const c12 = P.m_n[1][((mb >> 1) & 1u) ? i : j];
    T const c13 = P.m_n[2][((mb >> 2) & 1u) ? i : j];
    T const c33 = P.m_n[3][((mb >> 3) & 1u) ? i : j];
    dw::phys::dw_phys_elastic_vti_norm_3d_adj(dt, c11, c12, c13, c33, svz, svy,
                                              svx, qz, qy, qx);
    if (ga & 15u) {
      T v11, v12, v13, v33;
      dw::phys::dw_phys_elastic_vti_norm_3d_grad(dt, svz, svy, svx, ez, ey, ex,
                                                 v11, v12, v13, v33);
      if ((ga & 1u) && P.gm_n[0])
        dw_acc_grad(P.gm_n[0], i, j, (int32_t)(gps & 1u), P.n_shots, v11 * sr);
      if (((ga >> 1) & 1u) && P.gm_n[1])
        dw_acc_grad(P.gm_n[1], i, j, (int32_t)((gps >> 1) & 1u), P.n_shots,
                    v12 * sr);
      if (((ga >> 2) & 1u) && P.gm_n[2])
        dw_acc_grad(P.gm_n[2], i, j, (int32_t)((gps >> 2) & 1u), P.n_shots,
                    v13 * sr);
      if (((ga >> 3) & 1u) && P.gm_n[3])
        dw_acc_grad(P.gm_n[3], i, j, (int32_t)((gps >> 3) & 1u), P.n_shots,
                    v33 * sr);
    }
  }
}

/* ---- 6a. Fused 3D Backward prep_s + Velocity-Carrier Grad Reconstruction */
template <int Acc, typename T>
__device__ __forceinline__ void elastic_bwd_prep_s_3d_vc_gpu_impl(
    DwElasticBwdPrepS3DVcParams<T> W) {
  const DwElasticBwdV3DFusedParams<T>& P = W.base;
  const DwElasticCollarMeta& C = W.collar;
  int64_t const sy = P.nx, sz = P.ny * P.nx;
  T const dt = P.dt, sr = P.sr;
  uint32_t const mb = P.m_batched_mask, ga = P.gm_active_mask,
                 gps = P.gm_per_shot_mask;
  int64_t const x_ilo = dw_max2(C.n_lo_end[2], C.h_lo_end[2]);
  int64_t const x_ihi = dw_min2(P.x1_h, dw_min2(C.n_hi_beg[2], C.h_hi_beg[2]));
  int64_t const y_ilo = dw_max2(C.n_lo_end[1], C.h_lo_end[1]);
  int64_t const y_ihi = dw_min2(P.y1_h, dw_min2(C.n_hi_beg[1], C.h_hi_beg[1]));
  int64_t const z_ilo = dw_max2(C.n_lo_end[0], C.h_lo_end[0]);
  int64_t const z_ihi = dw_min2(P.z1_h, dw_min2(C.n_hi_beg[0], C.h_hi_beg[0]));

  int64_t const x = (int64_t)blockIdx.x * blockDim.x + threadIdx.x + P.x0;
  if (x >= P.x1) return;
  int64_t const y_init = (int64_t)blockIdx.y * blockDim.y + threadIdx.y + P.y0;
  int64_t const y_step = (int64_t)gridDim.y * blockDim.y;
  int64_t const z_init = (int64_t)blockIdx.z * blockDim.z + threadIdx.z;
  int64_t const z_step = (int64_t)gridDim.z * blockDim.z;
  int64_t const nz_box = P.z1 - P.z0;
  int64_t const z_lim = nz_box * P.n_shots;
  bool const x_int = (x >= x_ilo && x < x_ihi);
  int const ix = (x < P.pml_lo[2] || x >= P.pml_hi[2]);

  for (int64_t y = y_init; y < P.y1; y += y_step) {
    bool const xy_int = x_int && (y >= y_ilo && y < y_ihi);
    int const iy = (y < P.pml_lo[1] || y >= P.pml_hi[1]);
    for (int64_t z_all = z_init; z_all < z_lim; z_all += z_step) {
      int64_t const shot = (P.n_shots == 1) ? 0 : (z_all / nz_box);
      int64_t const z = (z_all - shot * nz_box) + P.z0;
      int64_t const j = z * sz + y * sy + x;
      int64_t const i = shot * P.shot_numel + j;

      T const svz = P.s_n[0][i], svy = P.s_n[1][i], svx = P.s_n[2][i];
      T qz = T(0), qy = T(0), qx = T(0);

      if (xy_int && z >= z_ilo && z < z_ihi) {
        T const ez = dw::stag_bwd<Acc>(W.v_st[0], i, sz, P.rd[0]);
        T const ey = dw::stag_bwd<Acc>(W.v_st[1], i, sy, P.rd[1]);
        T const ex = dw::stag_bwd<Acc>(W.v_st[2], i, 1, P.rd[2]);
        elastic_bwd_norm_3d_adj_grad_gpu(P, i, j, svz, svy, svx, ez, ey, ex, qz,
                                         qy, qx);
        P.q_n[0][i] = qz;
        P.q_n[1][i] = qy;
        P.q_n[2][i] = qx;

        T const sv0 = P.s_sh[0][i];
        P.q_sh[0][i] = dt * P.m_sh[0][((mb >> 4) & 1u) ? i : j] * sv0;
        if (((ga >> 4) & 1u) && P.gm_sh[0]) {
          T const sr0 = dw::stag_fwd<Acc>(W.v_st[0], i, sy, P.rd[1]) +
                        dw::stag_fwd<Acc>(W.v_st[1], i, sz, P.rd[0]);
          dw_acc_grad(P.gm_sh[0], i, j, (int32_t)((gps >> 4) & 1u), P.n_shots,
                      dt * sv0 * sr0 * sr);
        }
        T const sv1 = P.s_sh[1][i];
        P.q_sh[1][i] = dt * P.m_sh[1][((mb >> 5) & 1u) ? i : j] * sv1;
        if (((ga >> 5) & 1u) && P.gm_sh[1]) {
          T const sr1 = dw::stag_fwd<Acc>(W.v_st[0], i, 1, P.rd[2]) +
                        dw::stag_fwd<Acc>(W.v_st[2], i, sz, P.rd[0]);
          dw_acc_grad(P.gm_sh[1], i, j, (int32_t)((gps >> 5) & 1u), P.n_shots,
                      dt * sv1 * sr1 * sr);
        }
        T const sv2 = P.s_sh[2][i];
        P.q_sh[2][i] = dt * P.m_sh[2][((mb >> 6) & 1u) ? i : j] * sv2;
        if (((ga >> 6) & 1u) && P.gm_sh[2]) {
          T const sr2 = dw::stag_fwd<Acc>(W.v_st[1], i, 1, P.rd[2]) +
                        dw::stag_fwd<Acc>(W.v_st[2], i, sy, P.rd[1]);
          dw_acc_grad(P.gm_sh[2], i, j, (int32_t)((gps >> 6) & 1u), P.n_shots,
                      dt * sv2 * sr2 * sr);
        }
        continue;
      }

      const T* __restrict__ mc =
          W.mv_collar ? (W.mv_collar + shot * C.shot_numel) : nullptr;
      T ez = T(0), ey = T(0), ex = T(0);
      if (ga & 15u) {
        el_vc_norm_strain_3d<Acc>(W.v_st, mc, C, i, z, y, x, P.ny, P.nx, P.z0,
                                  P.y0, P.x0, P.rd, ez, ey, ex);
      }
      elastic_bwd_norm_3d_adj_grad_gpu(P, i, j, svz, svy, svx, ez, ey, ex, qz,
                                       qy, qx);

      int const iz = (z < P.pml_lo[0] || z >= P.pml_hi[0]);
      if (iz) {
        int64_t const si = dw_slab_i(P.slab, 0, shot, z, y, x, P.ny, P.nx);
        T const sum = qz + P.mv_n[0][si];
        P.q_n[0][i] = qz + P.b[0][z] * sum;
        P.mv_n[0][si] = P.a[0][z] * sum;
      } else {
        P.q_n[0][i] = qz;
      }
      if (iy) {
        int64_t const si = dw_slab_i(P.slab, 1, shot, z, y, x, P.ny, P.nx);
        T const sum = qy + P.mv_n[1][si];
        P.q_n[1][i] = qy + P.b[1][y] * sum;
        P.mv_n[1][si] = P.a[1][y] * sum;
      } else {
        P.q_n[1][i] = qy;
      }
      if (ix) {
        int64_t const si = dw_slab_i(P.slab, 2, shot, z, y, x, P.ny, P.nx);
        T const sum = qx + P.mv_n[2][si];
        P.q_n[2][i] = qx + P.b[2][x] * sum;
        P.mv_n[2][si] = P.a[2][x] * sum;
      } else {
        P.q_n[2][i] = qx;
      }

      if (z < P.z1_h && y < P.y1_h) {
        T const sv = P.s_sh[0][i];
        P.q_sh[0][i] = dt * P.m_sh[0][((mb >> 4) & 1u) ? i : j] * sv;
        if (((ga >> 4) & 1u) && P.gm_sh[0]) {
          T const sr0 = el_vc_shear_strain_3d<Acc>(
              W.v_st, mc, C, i, z, y, x, P.ny, P.nx, P.z0, P.y0, P.x0, P.rd, 0);
          dw_acc_grad(P.gm_sh[0], i, j, (int32_t)((gps >> 4) & 1u), P.n_shots,
                      dt * sv * sr0 * sr);
        }
      } else {
        P.q_sh[0][i] = T(0);
      }
      if (z < P.z1_h && x < P.x1_h) {
        T const sv = P.s_sh[1][i];
        P.q_sh[1][i] = dt * P.m_sh[1][((mb >> 5) & 1u) ? i : j] * sv;
        if (((ga >> 5) & 1u) && P.gm_sh[1]) {
          T const sr1 = el_vc_shear_strain_3d<Acc>(
              W.v_st, mc, C, i, z, y, x, P.ny, P.nx, P.z0, P.y0, P.x0, P.rd, 1);
          dw_acc_grad(P.gm_sh[1], i, j, (int32_t)((gps >> 5) & 1u), P.n_shots,
                      dt * sv * sr1 * sr);
        }
      } else {
        P.q_sh[1][i] = T(0);
      }
      if (y < P.y1_h && x < P.x1_h) {
        T const sv = P.s_sh[2][i];
        P.q_sh[2][i] = dt * P.m_sh[2][((mb >> 6) & 1u) ? i : j] * sv;
        if (((ga >> 6) & 1u) && P.gm_sh[2]) {
          T const sr2 = el_vc_shear_strain_3d<Acc>(
              W.v_st, mc, C, i, z, y, x, P.ny, P.nx, P.z0, P.y0, P.x0, P.rd, 2);
          dw_acc_grad(P.gm_sh[2], i, j, (int32_t)((gps >> 6) & 1u), P.n_shots,
                      dt * sv * sr2 * sr);
        }
      } else {
        P.q_sh[2][i] = T(0);
      }
    }
  }
}

/* ---- 6b. Unfused 3D Velocity-Carrier Grad Reconstruction (has_bc) ------- */
template <int Acc, typename T>
__device__ __forceinline__ void elastic_bwd_grad_s_3d_vc_gpu_impl(
    DwElasticBwdGradS3DVcParams<T> P) {
  const DwElasticCollarMeta& C = P.collar;
  int64_t const sy = P.nx, sz = P.ny * P.nx;
  T const dt = P.dt, sr = P.sr;
  uint32_t const ga = P.gm_active_mask, gps = P.gm_per_shot_mask;

  int64_t const x = (int64_t)blockIdx.x * blockDim.x + threadIdx.x + P.x0;
  if (x >= P.x1) return;
  int64_t const y_init = (int64_t)blockIdx.y * blockDim.y + threadIdx.y + P.y0;
  int64_t const y_step = (int64_t)gridDim.y * blockDim.y;
  int64_t const z_init = (int64_t)blockIdx.z * blockDim.z + threadIdx.z;
  int64_t const z_step = (int64_t)gridDim.z * blockDim.z;
  int64_t const nz_box = P.z1 - P.z0;
  int64_t const z_lim = nz_box * P.n_shots;

  for (int64_t y = y_init; y < P.y1; y += y_step) {
    for (int64_t z_all = z_init; z_all < z_lim; z_all += z_step) {
      int64_t const shot = (P.n_shots == 1) ? 0 : (z_all / nz_box);
      int64_t const z = (z_all - shot * nz_box) + P.z0;
      int64_t const j = z * sz + y * sy + x;
      int64_t const i = shot * P.shot_numel + j;
      const T* __restrict__ mc =
          P.mv_collar ? (P.mv_collar + shot * C.shot_numel) : nullptr;

      if (ga & 15u) {
        T ez, ey, ex;
        el_vc_norm_strain_3d<Acc>(P.v_st, mc, C, i, z, y, x, P.ny, P.nx, P.z0,
                                  P.y0, P.x0, P.rd, ez, ey, ex);
        T const szv = P.s_n[0][i], syv = P.s_n[1][i], sxv = P.s_n[2][i];
        if (P.mode == 0) {
          T gl, gm;
          dw::phys::dw_phys_elastic_iso_norm_3d_grad(dt, szv, syv, sxv, ez, ey,
                                                     ex, gl, gm);
          if ((ga & 1u) && P.gm_n[0])
            dw_acc_grad(P.gm_n[0], i, j, (int32_t)(gps & 1u), P.n_shots,
                        gl * sr);
          if (((ga >> 1) & 1u) && P.gm_n[1])
            dw_acc_grad(P.gm_n[1], i, j, (int32_t)((gps >> 1) & 1u), P.n_shots,
                        gm * sr);
        } else {
          T v11, v12, v13, v33;
          dw::phys::dw_phys_elastic_vti_norm_3d_grad(dt, szv, syv, sxv, ez, ey,
                                                     ex, v11, v12, v13, v33);
          if ((ga & 1u) && P.gm_n[0])
            dw_acc_grad(P.gm_n[0], i, j, (int32_t)(gps & 1u), P.n_shots,
                        v11 * sr);
          if (((ga >> 1) & 1u) && P.gm_n[1])
            dw_acc_grad(P.gm_n[1], i, j, (int32_t)((gps >> 1) & 1u), P.n_shots,
                        v12 * sr);
          if (((ga >> 2) & 1u) && P.gm_n[2])
            dw_acc_grad(P.gm_n[2], i, j, (int32_t)((gps >> 2) & 1u), P.n_shots,
                        v13 * sr);
          if (((ga >> 3) & 1u) && P.gm_n[3])
            dw_acc_grad(P.gm_n[3], i, j, (int32_t)((gps >> 3) & 1u), P.n_shots,
                        v33 * sr);
        }
      }

      if (z < P.z1_h && y < P.y1_h && ((ga >> 4) & 1u) && P.gm_sh[0]) {
        T const sr0 = el_vc_shear_strain_3d<Acc>(
            P.v_st, mc, C, i, z, y, x, P.ny, P.nx, P.z0, P.y0, P.x0, P.rd, 0);
        dw_acc_grad(P.gm_sh[0], i, j, (int32_t)((gps >> 4) & 1u), P.n_shots,
                    dt * P.s_sh[0][i] * sr0 * sr);
      }
      if (z < P.z1_h && x < P.x1_h && ((ga >> 5) & 1u) && P.gm_sh[1]) {
        T const sr1 = el_vc_shear_strain_3d<Acc>(
            P.v_st, mc, C, i, z, y, x, P.ny, P.nx, P.z0, P.y0, P.x0, P.rd, 1);
        dw_acc_grad(P.gm_sh[1], i, j, (int32_t)((gps >> 5) & 1u), P.n_shots,
                    dt * P.s_sh[1][i] * sr1 * sr);
      }
      if (y < P.y1_h && x < P.x1_h && ((ga >> 6) & 1u) && P.gm_sh[2]) {
        T const sr2 = el_vc_shear_strain_3d<Acc>(
            P.v_st, mc, C, i, z, y, x, P.ny, P.nx, P.z0, P.y0, P.x0, P.rd, 2);
        dw_acc_grad(P.gm_sh[2], i, j, (int32_t)((gps >> 6) & 1u), P.n_shots,
                    dt * P.s_sh[2][i] * sr2 * sr);
      }
    }
  }
}

} /* namespace */

extern "C" {
__global__ __launch_bounds__(DW_LB_3) void DW_FN(dw_elastic_bwd_prep_s_3d_vc)(
    DwElasticBwdPrepS3DVcParams<DwReal> P) {
  elastic_bwd_prep_s_3d_vc_gpu_impl<DW_ACC, DwReal>(P);
}
__global__ __launch_bounds__(DW_LB_STD) void DW_FN(dw_elastic_bwd_grad_s_3d_vc)(
    DwElasticBwdGradS3DVcParams<DwReal> P) {
  elastic_bwd_grad_s_3d_vc_gpu_impl<DW_ACC, DwReal>(P);
}
__global__ __launch_bounds__(DW_LB_4) void DW_FN(dw_elastic_fwd_v_3d)(
    DwElasticFwdV3DParams<DwReal> P) {
  elastic_fwd_v_3d_gpu_impl<DW_ACC, DwReal>(P);
}
__global__ __launch_bounds__(DW_LB_3) void DW_FN(dw_elastic_fwd_s_3d)(
    DwElasticFwdS3DParams<DwReal> P) {
  elastic_fwd_s_3d_gpu_impl<DW_ACC, DwReal>(P);
}
__global__ __launch_bounds__(DW_LB_4) void DW_FN(dw_elastic_bwd_v_3d_f)(
    DwElasticBwdV3DFusedParams<DwReal> P) {
  elastic_bwd_v_3d_f_gpu_impl<DW_ACC, DwReal>(P);
}
__global__ __launch_bounds__(DW_LB_3) void DW_FN(dw_elastic_bwd_s_3d_f)(
    DwElasticBwdS3DFusedParams<DwReal> P) {
  elastic_bwd_s_3d_f_gpu_impl<DW_ACC, DwReal>(P);
}
__global__ __launch_bounds__(DW_LB_4) void DW_FN(dw_elastic_fwd_v_2d)(
    DwElasticFwdV2DParams<DwReal> P) {
  elastic_fwd_v_2d_gpu_impl<DW_ACC, DwReal>(P);
}
__global__ __launch_bounds__(DW_LB_4) void DW_FN(dw_elastic_fwd_s_2d)(
    DwElasticFwdS2DParams<DwReal> P) {
  elastic_fwd_s_2d_gpu_impl<DW_ACC, DwReal>(P);
}
__global__ __launch_bounds__(DW_LB_4) void DW_FN(dw_elastic_bwd_v_2d_f)(
    DwElasticBwdV3DFusedParams<DwReal> P) {
  elastic_bwd_v_2d_f_gpu_impl<DW_ACC, DwReal>(P);
}
__global__ __launch_bounds__(DW_LB_3) void DW_FN(dw_elastic_bwd_s_2d_f)(
    DwElasticBwdS3DFusedParams<DwReal> P) {
  elastic_bwd_s_2d_f_gpu_impl<DW_ACC, DwReal>(P);
}
__global__ __launch_bounds__(DW_LB_STD) void DW_FN(dw_elastic_fwd_v)(
    DwElasticFwdVParams<DwReal> P) {
  elastic_fwd_v_gpu_impl<DW_ACC, DwReal>(P);
}
__global__ __launch_bounds__(DW_LB_STD) void DW_FN(dw_elastic_fwd_norm)(
    DwElasticFwdNormParams<DwReal> P) {
  elastic_fwd_norm_gpu_impl<DW_ACC, DwReal>(P);
}
__global__ __launch_bounds__(DW_LB_STD) void DW_FN(dw_elastic_fwd_shear)(
    DwElasticFwdShearParams<DwReal> P) {
  elastic_fwd_shear_gpu_impl<DW_ACC, DwReal>(P);
}
__global__ __launch_bounds__(DW_LB_STD) void DW_FN(dw_elastic_bwd_v)(
    DwElasticBwdVParams<DwReal> P) {
  elastic_bwd_v_gpu_impl<DW_ACC, DwReal>(P);
}
__global__ __launch_bounds__(DW_LB_STD) void DW_FN(dw_elastic_bwd_v_all)(
    DwElasticBwdVAllParams<DwReal> P) {
  elastic_bwd_v_all_gpu_impl<DW_ACC, DwReal>(P);
}
__global__ __launch_bounds__(DW_LB_STD) void DW_FN(dw_elastic_bwd_sigma)(
    DwElasticBwdSigmaParams<DwReal> P) {
  elastic_bwd_sigma_gpu_impl<DW_ACC, DwReal>(P);
}
__global__ __launch_bounds__(DW_LB_STD) void DW_FN(dw_elastic_bwd_sigma_all)(
    DwElasticBwdSigmaAllParams<DwReal> P) {
  elastic_bwd_sigma_all_gpu_impl<DW_ACC, DwReal>(P);
}
}
