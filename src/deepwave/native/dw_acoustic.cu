/* dw_acoustic.cu — CUDA acoustic / viscoacoustic / acoustic_vti device kernels.
 *
 * Compiled per (DW_DTYPE, DW_ACC):
 *   DW_DTYPE=0 -> acoustic_f32_a{2,4,6,8}.fatbin (SASS + PTX)
 *   DW_DTYPE=1 -> acoustic_f64_a{2,4,6,8}.fatbin (PTX-only)
 *
 * Features:
 *   - Unified 2.5D Z-streaming + XY SMEM 3D kernels for ALL 4 hot 3D stages:
 *     fwd_v_3d (reads p ONCE for vz,vy,vx), fwd_p_3d (acoustic/visco/vti),
 *     bwd_v_3d (reads dbar or -dt*k*p_adj ONCE), bwd_p_3d (streams bbar_z +
 *     XY SMEM bbar_y/bbar_x, zero bbar DRAM).
 *   - Accuracy-independent psi_all lives in dw_constitutive.cu.
 *   - Full grid-stride Y and Z loops across every kernel (safe for ny > 65535).
 */
#ifndef DW_ACC
#error "DW_ACC must be defined to 2, 4, 6, or 8"
#endif
#ifndef DW_DTYPE
#error "DW_DTYPE must be defined to 0 (f32) or 1 (f64)"
#endif

#include <stdint.h>

#include "dw_acoustic.h"
#include "dw_cuda_common.h"
#include "dw_stencils.h"
#include "physics_gen/dw_constitutive_acoustic.h"

#if DW_DTYPE == 0
using DwReal = float;
#define DW_FN(base) base##_f32
#define DW_FN_2D(base) base##_f32_2d
#define DW_LB_STD 256
#define DW_LB_3 256, 3
#define DW_LB_4 256, 4
#else
using DwReal = double;
#define DW_FN(base) base##_f64
#define DW_FN_2D(base) base##_f64_2d
#define DW_LB_STD 128
#define DW_LB_3 128
#define DW_LB_4 128
#endif

namespace {

template <typename T>
__device__ __forceinline__ T acoustic_cpml_slab_step(
    int is_mpml, const DwPmlSlab& slab, int ax, int64_t shot, int64_t z,
    int64_t y, int64_t x, int64_t ny, int64_t nx, int64_t j, int64_t coord,
    const T* __restrict__ a, const T* __restrict__ b, T* __restrict__ mem,
    T deriv) {
  int64_t const si = dw_slab_i(slab, ax, shot, z, y, x, ny, nx);
  T const a0 = is_mpml ? a[j] : a[coord];
  T const b0 = is_mpml ? b[j] : b[coord];
  T const m = a0 * mem[si] + b0 * deriv;
  mem[si] = m;
  return m;
}

template <typename T, bool Only2D, bool Only3D = false, bool AllowBorn = true>
__device__ __forceinline__ void acoustic_fwd_p_rheo_gpu(
    const DwAcousticFwdPParams<T>& P, int64_t i, int64_t j, T ez, T ey, T ex) {
  if (P.rheo_kind == 0) {
    T const div = ez + ey + ex;
    if constexpr (AllowBorn) {
      if (P.div_bg_out) P.div_bg_out[i] = div;
    }
    if (P.store_div && P.store0) P.store0[i] = div;
    if (Only3D || (P.p && P.m0)) {
      T p_inc = T(0);
      dw::phys::dw_phys_acoustic_iso_fwd(P.dt, P.m0[P.m0_batched ? i : j], div,
                                         p_inc);
      P.p[i] += p_inc;
    }
  } else if (AllowBorn && P.rheo_kind == 1) {
    if constexpr (AllowBorn) {
      T const div = ez + ey + ex;
      if (P.store_div && P.store0) P.store0[i] = div;
      T p_inc = T(0);
      dw::phys::dw_phys_acoustic_born_sc_fwd(P.dt, P.m0[P.m0_batched ? i : j],
                                             P.m1[P.m1_batched ? i : j], div,
                                             P.div_bg_in[i], p_inc);
      P.p[i] += p_inc;
    }
  } else if (P.rheo_kind == 2) {
    T const div = ez + ey + ex;
    if (P.store_div && P.store0) P.store0[i] = div;
    int64_t const r_lstride = P.n_shots * P.shot_numel;
    T sum_r = T(0);
#pragma unroll 1
    for (int32_t l = 0; l < P.n_mech; ++l) {
      int64_t const ri = (int64_t)l * r_lstride + i;
      int64_t const c2_idx =
          (int64_t)l * (P.m1_batched ? r_lstride : P.shot_numel) +
          (P.m1_batched ? i : j);
      T const ar_v =
          P.ar_is_1d
              ? P.m2[l]
              : P.m2[(int64_t)l * (P.m2_batched ? r_lstride : P.shot_numel) +
                     (P.m2_batched ? i : j)];
      /* Save r_old BEFORE dw_phys_gsls_acoustic_step_fwd mutates rmem[ri]. */
      if (P.store_r && l < DW_MAX_MECH_C) {
        T* dst = dw_pick8_ptr(l, P.r_stores);
        if (dst) dst[i] = P.rmem[ri];
      }
      dw::phys::dw_phys_gsls_acoustic_step_fwd(ar_v, P.m1[c2_idx], div,
                                               P.rmem[ri], sum_r);
    }
    T p_inc = T(0);
    dw::phys::dw_phys_acoustic_iso_fwd(P.dt, P.m0[P.m0_batched ? i : j], div,
                                       p_inc);
    P.p[i] += p_inc - T(0.5) * P.dt * sum_r;
  } else {
    T const c11 = P.m0[P.m0_batched ? i : j];
    T const c13 = P.m1[P.m1_batched ? i : j];
    T const c33 = P.m2[P.m2_batched ? i : j];
    bool const is_3d = Only3D || (!Only2D && P.ndim == 3);
    T const e_ax = is_3d ? ez : ey;
    T const e_tr = is_3d ? (ey + ex) : ex;
    if (P.store_div) {
      if (is_3d) {
        if (P.store0) P.store0[i] = ez;
        if (P.store1 && !P.store2) {
          P.store1[i] = e_tr;
        } else {
          if (P.store1) P.store1[i] = ey;
          if (P.store2) P.store2[i] = ex;
        }
      } else {
        if (P.store1) P.store1[i] = ey;
        if (P.store2) P.store2[i] = ex;
      }
    }
    T sv_inc = T(0), sh_inc = T(0);
    dw::phys::dw_phys_acoustic_vti_fwd(P.dt, c11, c13, c33, e_ax, e_tr, sv_inc,
                                       sh_inc);
    P.p[i] += sv_inc;
    P.sh[i] += sh_inc;
  }
}

/* ---- 1a. Generic Stage V Forward (Born / ops.staggered_grad / 1D) ------- */
template <int Acc, typename T>
__device__ __forceinline__ void acoustic_fwd_v_gpu_impl(
    DwAcousticFwdVParams<T> P) {
  int64_t const sy = P.nx, sz = P.ny * P.nx;
  int64_t const stride = (P.axis == 0) ? sz : ((P.axis == 1) ? sy : 1);
  DW_GPU_LOOP_BEGIN(false)
  int64_t const j = z * sz + y * sy + x;
  int64_t const i = shot * P.shot_numel + j;

  int const in_z = (P.ndim >= 3) && (z < P.pml_z0 || z >= P.pml_z1);
  int const in_y = (P.ndim >= 2) && (y < P.pml_y0 || y >= P.pml_y1);
  int const in_x = (x < P.pml_x0 || x >= P.pml_x1);
  int const pml_d =
      P.is_mpml ? (in_z || in_y || in_x)
                : ((P.axis == 0) ? in_z : ((P.axis == 1) ? in_y : in_x));

  T dp = dw::stag_fwd<Acc>(P.p, i, stride, P.rd);
  if (pml_d) {
    int64_t const c = (P.axis == 0) ? z : ((P.axis == 1) ? y : x);
    int64_t const si = dw_slab_i(P.slab, P.axis, shot, z, y, x, P.ny, P.nx);
    T const a0 = P.is_mpml ? P.ah[j] : P.ah[c];
    T const b0 = P.is_mpml ? P.bh[j] : P.bh[c];
    T const m = a0 * P.psi[si] + b0 * dp;
    P.psi[si] = m;
    if (P.psi_collar) {
      P.psi_collar[shot * P.collar.shot_numel +
                   dw_acoustic_collar_idx(P.collar, P.axis, z, y, x, P.ny, P.nx,
                                          P.z0, P.y0, P.x0)] = m;
    }
    dp += m;
  }
  if (P.dp_bg_out) P.dp_bg_out[i] = dp;
  if (P.b_store) P.b_store[i] = dp;
  if (P.v && P.buoy) {
    T const s_dt = P.sign_v * P.dt;
    T dv = T(0);
    if (P.dp_bg_in && P.dbuoy) {
      dw::phys::dw_phys_staggered_vel_born_sc_fwd(
          s_dt, P.buoy[P.b_batched ? i : j], P.dbuoy[P.db_batched ? i : j], dp,
          P.dp_bg_in[i], dv);
    } else {
      dw::phys::dw_phys_staggered_vel_fwd(s_dt, P.buoy[P.b_batched ? i : j], dp,
                                          dv);
    }
    P.v[i] += dv;
  }
  DW_GPU_LOOP_END
}

/* ---- 1b. Fused Multi-Axis Stage V Forward (1D/2D/3D direct + strict_int) */
template <int Acc, typename T, bool Only2D>
__device__ __forceinline__ void acoustic_fwd_v_all_gpu_impl(
    DwAcousticFwdVAllParams<T> P) {
  int64_t const sy = P.nx, sz = P.ny * P.nx;
  T const s_dt = P.sign_v * P.dt;
  int64_t const x_ilo = dw_max2(P.pml_lo[2], P.pml_h_lo[2]);
  int64_t const x_ihi = dw_min2(P.x1_h, dw_min2(P.pml_hi[2], P.pml_h_hi[2]));
  int64_t const y_ilo = dw_max2(P.pml_lo[1], P.pml_h_lo[1]);
  int64_t const y_ihi = dw_min2(P.y1_h, dw_min2(P.pml_hi[1], P.pml_h_hi[1]));
  int64_t const z_ilo = dw_max2(P.pml_lo[0], P.pml_h_lo[0]);
  int64_t const z_ihi = dw_min2(P.z1_h, dw_min2(P.pml_hi[0], P.pml_h_hi[0]));

  DW_GPU_LOOP_BEGIN(Only2D)
  int64_t const j = Only2D ? (y * sy + x) : (z * sz + y * sy + x);
  int64_t const i = shot * P.shot_numel + j;

  bool const strict_int =
      (x >= x_ilo && x < x_ihi) &&
      ((!Only2D && P.ndim < 2) || (y >= y_ilo && y < y_ihi)) &&
      (Only2D || P.ndim < 3 || (z >= z_ilo && z < z_ihi));

  if (strict_int) {
    T const dpx = dw::stag_fwd<Acc>(P.p[2], i, 1, P.rd[2]);
    if (P.b_store[2]) P.b_store[2][i] = dpx;
    P.v[2][i] += s_dt * P.buoy[2][((P.b_batched_mask >> 2) & 1u) ? i : j] * dpx;
    if (Only2D || P.ndim >= 2) {
      T const dpy = dw::stag_fwd<Acc>(P.p[1], i, sy, P.rd[1]);
      if (P.b_store[1]) P.b_store[1][i] = dpy;
      P.v[1][i] +=
          s_dt * P.buoy[1][((P.b_batched_mask >> 1) & 1u) ? i : j] * dpy;
    }
    if constexpr (!Only2D) {
      if (P.ndim >= 3) {
        T const dpz = dw::stag_fwd<Acc>(P.p[0], i, sz, P.rd[0]);
        if (P.b_store[0]) P.b_store[0][i] = dpz;
        P.v[0][i] += s_dt * P.buoy[0][(P.b_batched_mask & 1u) ? i : j] * dpz;
      }
    }
    continue;
  }

  int const in_z_i =
      (!Only2D) && (P.ndim >= 3) && (z < P.pml_lo[0] || z >= P.pml_hi[0]);
  int const in_y_i =
      (Only2D || P.ndim >= 2) && (y < P.pml_lo[1] || y >= P.pml_hi[1]);
  int const in_x_i = (x < P.pml_lo[2] || x >= P.pml_hi[2]);

  if (x < P.x1_h) {
    int const in_xh = (x < P.pml_h_lo[2] || x >= P.pml_h_hi[2]);
    int const pml_x = P.is_mpml ? (in_z_i || in_y_i || in_xh) : in_xh;
    T dp = dw::stag_fwd<Acc>(P.p[2], i, 1, P.rd[2]);
    if (pml_x) {
      int64_t const si = dw_slab_i(P.slab, 2, shot, z, y, x, P.ny, P.nx);
      T const a0 = P.is_mpml ? P.ah[2][j] : P.ah[2][x];
      T const b0 = P.is_mpml ? P.bh[2][j] : P.bh[2][x];
      T const m = a0 * P.psi[2][si] + b0 * dp;
      P.psi[2][si] = m;
      if (P.psi_collar) {
        P.psi_collar[shot * P.collar.shot_numel +
                     dw_acoustic_collar_idx(P.collar, 2, z, y, x, P.ny, P.nx,
                                            P.z0, P.y0, P.x0)] = m;
      }
      dp += m;
    }
    if (P.b_store[2]) P.b_store[2][i] = dp;
    int64_t const bi = ((P.b_batched_mask >> 2) & 1u) ? i : j;
    P.v[2][i] += s_dt * P.buoy[2][bi] * dp;
  }
  if ((Only2D || P.ndim >= 2) && y < P.y1_h) {
    int const in_yh = (y < P.pml_h_lo[1] || y >= P.pml_h_hi[1]);
    int const pml_y = P.is_mpml ? (in_z_i || in_yh || in_x_i) : in_yh;
    T dp = dw::stag_fwd<Acc>(P.p[1], i, sy, P.rd[1]);
    if (pml_y) {
      int64_t const si = dw_slab_i(P.slab, 1, shot, z, y, x, P.ny, P.nx);
      T const a0 = P.is_mpml ? P.ah[1][j] : P.ah[1][y];
      T const b0 = P.is_mpml ? P.bh[1][j] : P.bh[1][y];
      T const m = a0 * P.psi[1][si] + b0 * dp;
      P.psi[1][si] = m;
      if (P.psi_collar) {
        P.psi_collar[shot * P.collar.shot_numel +
                     dw_acoustic_collar_idx(P.collar, 1, z, y, x, P.ny, P.nx,
                                            P.z0, P.y0, P.x0)] = m;
      }
      dp += m;
    }
    if (P.b_store[1]) P.b_store[1][i] = dp;
    int64_t const bi = ((P.b_batched_mask >> 1) & 1u) ? i : j;
    P.v[1][i] += s_dt * P.buoy[1][bi] * dp;
  }
  if constexpr (!Only2D) {
    if (P.ndim >= 3 && z < P.z1_h) {
      int const in_zh = (z < P.pml_h_lo[0] || z >= P.pml_h_hi[0]);
      int const pml_z = P.is_mpml ? (in_zh || in_y_i || in_x_i) : in_zh;
      T dp = dw::stag_fwd<Acc>(P.p[0], i, sz, P.rd[0]);
      if (pml_z) {
        int64_t const si = dw_slab_i(P.slab, 0, shot, z, y, x, P.ny, P.nx);
        T const a0 = P.is_mpml ? P.ah[0][j] : P.ah[0][z];
        T const b0 = P.is_mpml ? P.bh[0][j] : P.bh[0][z];
        T const m = a0 * P.psi[0][si] + b0 * dp;
        P.psi[0][si] = m;
        if (P.psi_collar) {
          P.psi_collar[shot * P.collar.shot_numel +
                       dw_acoustic_collar_idx(P.collar, 0, z, y, x, P.ny, P.nx,
                                              P.z0, P.y0, P.x0)] = m;
        }
        dp += m;
      }
      if (P.b_store[0]) P.b_store[0][i] = dp;
      int64_t const bi = (P.b_batched_mask & 1u) ? i : j;
      P.v[0][i] += s_dt * P.buoy[0][bi] * dp;
    }
  }
  DW_GPU_LOOP_END
}

/* ---- 2a. Generic Stage P Forward (1D / 2D / Born / ops.staggered_div) --- */
template <int Acc, typename T, bool Only2D>
__device__ __forceinline__ void acoustic_fwd_p_gpu_impl(
    DwAcousticFwdPParams<T> P) {
  int64_t const sy = P.nx, sz = P.ny * P.nx;
  DW_GPU_LOOP_BEGIN(Only2D)
  int64_t const j = Only2D ? (y * sy + x) : (z * sz + y * sy + x);
  int64_t const i = shot * P.shot_numel + j;

  int const in_z =
      (!Only2D) && (P.ndim >= 3) && (z < P.pml_z0 || z >= P.pml_z1);
  int const in_y = (Only2D || P.ndim >= 2) && (y < P.pml_y0 || y >= P.pml_y1);
  int const in_x = (x < P.pml_x0 || x >= P.pml_x1);
  int const pz = P.is_mpml ? (in_z || in_y || in_x) : in_z;
  int const py = P.is_mpml ? (in_z || in_y || in_x) : in_y;
  int const px = P.is_mpml ? (in_z || in_y || in_x) : in_x;

  T ex = dw::stag_bwd<Acc>(P.vx, i, 1, P.rdx);
  if (px)
    ex += acoustic_cpml_slab_step(P.is_mpml, P.slab, 2, shot, Only2D ? 0 : z, y,
                                  x, P.ny, P.nx, j, x, P.ax, P.bx, P.phi_x, ex);
  T ey = T(0);
  if (Only2D || P.ndim >= 2) {
    ey = dw::stag_bwd<Acc>(P.vy, i, sy, P.rdy);
    if (py)
      ey +=
          acoustic_cpml_slab_step(P.is_mpml, P.slab, 1, shot, Only2D ? 0 : z, y,
                                  x, P.ny, P.nx, j, y, P.ay, P.by, P.phi_y, ey);
  }
  T ez = T(0);
  if constexpr (!Only2D) {
    if (P.ndim >= 3) {
      ez = dw::stag_bwd<Acc>(P.vz, i, sz, P.rdz);
      if (pz)
        ez += acoustic_cpml_slab_step(P.is_mpml, P.slab, 0, shot, z, y, x, P.ny,
                                      P.nx, j, z, P.az, P.bz, P.phi_z, ez);
    }
  }

  acoustic_fwd_p_rheo_gpu<T, Only2D>(P, i, j, ez, ey, ex);
  DW_GPU_LOOP_END
}

/* ---- 2b. 2.5D Z-Streaming + XY SMEM 3D Stage P Forward ------------------ *
 * Covers 3D acoustic (rheo=0), viscoacoustic (rheo=2), and acoustic_vti (3).
 */
template <int Acc, typename T>
__device__ __forceinline__ void acoustic_fwd_p_3d_gpu_impl(
    DwAcousticFwdPParams<T> P) {
  constexpr int R = Acc / 2;
  constexpr int SX = 32 + 2 * R + 1;
  constexpr int SY = 8 + 2 * R;
  __shared__ T s_vy[SY][32];
  __shared__ T s_vx[8][SX];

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

      const T* __restrict__ vz_s = P.vz + sh_off;
      const T* __restrict__ vy_s = P.vy + sh_off;
      const T* __restrict__ vx_s = P.vx + sh_off;

      T zp[2 * R];
      if (in_xy) {
#pragma unroll
        for (int r = 0; r < 2 * R - 1; ++r) {
          zp[r] = vz_s[(zb0 - R + r) * sz + xy_off];
        }
      }

      for (int64_t z = zb0; z < zb1; ++z) {
        int64_t const z_off = z * sz;
        if (in_xy) zp[2 * R - 1] = vz_s[(z + R - 1) * sz + xy_off];

        if (x < P.x1 && y < P.ny) s_vy[ty + R][tx] = vy_s[z_off + xy_off];
        if (ty < R && x < P.x1) {
          s_vy[ty][tx] = vy_s[z_off + (by0 - R + ty) * sy + x];
          int64_t const yhi = by0 + 8 + ty;
          if (yhi < P.ny) s_vy[ty + 8 + R][tx] = vy_s[z_off + yhi * sy + x];
        }

        if (y < P.y1 && x < P.nx) s_vx[ty][tx + R] = vx_s[z_off + xy_off];
        if (tx < R && y < P.y1) {
          s_vx[ty][tx] = vx_s[z_off + y * sy + (bx0 - R + tx)];
          int64_t const xhi = bx0 + 32 + tx;
          if (xhi < P.nx) s_vx[ty][tx + 32 + R] = vx_s[z_off + y * sy + xhi];
        }
        __syncthreads();

        if (in_xy) {
          int64_t const j = z_off + xy_off;
          int64_t const i = sh_off + j;
          T ez = dw::stag_bwd<Acc>(zp, R, 1, P.rdz);
          T ey = dw::stag_bwd<Acc>(&s_vy[0][0], (ty + R) * 32 + tx, 32, P.rdy);
          T ex = dw::stag_bwd<Acc>(&s_vx[ty][0], tx + R, 1, P.rdx);
          if (!(blk_xy_int && z >= P.pml_z0 && z < P.pml_z1)) {
            int const in_z = (z < P.pml_z0 || z >= P.pml_z1);
            int const in_y = (y < P.pml_y0 || y >= P.pml_y1);
            int const in_x = (x < P.pml_x0 || x >= P.pml_x1);
            if (P.is_mpml ? (in_z || in_y || in_x) : in_x)
              ex += acoustic_cpml_slab_step(P.is_mpml, P.slab, 2, shot, z, y, x,
                                            P.ny, P.nx, j, x, P.ax, P.bx,
                                            P.phi_x, ex);
            if (P.is_mpml ? (in_z || in_y || in_x) : in_y)
              ey += acoustic_cpml_slab_step(P.is_mpml, P.slab, 1, shot, z, y, x,
                                            P.ny, P.nx, j, y, P.ay, P.by,
                                            P.phi_y, ey);
            if (P.is_mpml ? (in_z || in_y || in_x) : in_z)
              ez += acoustic_cpml_slab_step(P.is_mpml, P.slab, 0, shot, z, y, x,
                                            P.ny, P.nx, j, z, P.az, P.bz,
                                            P.phi_z, ez);
          }
          acoustic_fwd_p_rheo_gpu<T, false, true, false>(P, i, j, ez, ey, ex);
#pragma unroll
          for (int r = 0; r < 2 * R - 1; ++r) zp[r] = zp[r + 1];
        }
        __syncthreads();
      }
    }
  }
}

/* ---- 3a. Fused Multi-Axis Stage V^T Backward (1D / 2D / 3D + strict_int) */
template <int Acc, typename T, bool Only2D>
__device__ __forceinline__ void acoustic_bwd_v_fused_gpu_impl(
    DwAcousticBwdVFusedParams<T> P) {
  constexpr int64_t R = Acc / 2;
  int64_t const sy = P.nx, sz = P.ny * P.nx;
  T const neg_dt = -P.dt;
  int64_t const x_ilo =
      dw_max2(P.x0 + (R - 1), dw_max2(P.pml_b_lo[2], P.pml_bh_lo[2]));
  int64_t const x_ihi = dw_min2(
      P.x1 - R, dw_min2(P.x1_h, dw_min2(P.pml_b_hi[2], P.pml_bh_hi[2])));
  int64_t const y_ilo =
      dw_max2(P.y0 + (R - 1), dw_max2(P.pml_b_lo[1], P.pml_bh_lo[1]));
  int64_t const y_ihi = dw_min2(
      P.y1 - R, dw_min2(P.y1_h, dw_min2(P.pml_b_hi[1], P.pml_bh_hi[1])));
  int64_t const z_ilo =
      dw_max2(P.z0 + (R - 1), dw_max2(P.pml_b_lo[0], P.pml_bh_lo[0]));
  int64_t const z_ihi = dw_min2(
      P.z1 - R, dw_min2(P.z1_h, dw_min2(P.pml_b_hi[0], P.pml_bh_hi[0])));

  DW_GPU_LOOP_BEGIN(Only2D)
  int64_t const j = Only2D ? (y * sy + x) : (z * sz + y * sy + x);
  int64_t const i = shot * P.shot_numel + j;

  if (P.mode_fused_dbar && P.do_gk && P.grad_k && P.st_div) {
    dw_acc_grad(P.grad_k, i, j, P.gk_per_shot, P.n_shots,
                neg_dt * P.p_adj[i] * P.st_div[i] * P.sr);
  }

  const T* __restrict__ k_s =
      (P.mode_fused_dbar && P.k_mod)
          ? (P.k_batched ? (P.k_mod + shot * P.shot_numel) : P.k_mod)
          : nullptr;
  const T* __restrict__ p_s = (P.mode_fused_dbar && P.p_adj)
                                  ? (P.p_adj + shot * P.shot_numel)
                                  : nullptr;
  bool const fused_dbar =
      (P.mode_fused_dbar != 0) && (k_s != nullptr) && (p_s != nullptr);

  bool const strict_int =
      (x >= x_ilo && x < x_ihi) &&
      ((!Only2D && P.ndim < 2) || (y >= y_ilo && y < y_ihi)) &&
      (Only2D || P.ndim < 3 || (z >= z_ilo && z < z_ihi));

  if (strict_int) {
    if (fused_dbar) {
      P.v_adj[2][i] -= dw::stag_fwd_fn<Acc, T>(
          [&](int d) -> T { return neg_dt * k_s[j + d] * p_s[j + d]; },
          P.rd[2]);
      if (Only2D || P.ndim >= 2) {
        P.v_adj[1][i] -= dw::stag_fwd_fn<Acc, T>(
            [&](int d) -> T {
              int64_t const jo = j + (int64_t)d * sy;
              return neg_dt * k_s[jo] * p_s[jo];
            },
            P.rd[1]);
      }
      if constexpr (!Only2D) {
        if (P.ndim >= 3) {
          P.v_adj[0][i] -= dw::stag_fwd_fn<Acc, T>(
              [&](int d) -> T {
                int64_t const jo = j + (int64_t)d * sz;
                return neg_dt * k_s[jo] * p_s[jo];
              },
              P.rd[0]);
        }
      }
    } else {
      P.v_adj[2][i] -= dw::stag_fwd<Acc>(P.dbar[2], i, 1, P.rd[2]);
      if (Only2D || P.ndim >= 2)
        P.v_adj[1][i] -= dw::stag_fwd<Acc>(P.dbar[1], i, sy, P.rd[1]);
      if constexpr (!Only2D) {
        if (P.ndim >= 3)
          P.v_adj[0][i] -= dw::stag_fwd<Acc>(P.dbar[0], i, sz, P.rd[0]);
      }
    }
    continue;
  }

  int const in_z_i =
      (!Only2D) && (P.ndim >= 3) && (z < P.pml_b_lo[0] || z >= P.pml_b_hi[0]);
  int const in_y_i =
      (Only2D || P.ndim >= 2) && (y < P.pml_b_lo[1] || y >= P.pml_b_hi[1]);
  int const in_x_i = (x < P.pml_b_lo[2] || x >= P.pml_b_hi[2]);

  auto run_axis = [&](int ax, int64_t c, int64_t c_lo, int64_t c_hi,
                      int64_t stride, int pml_d) {
    if (fused_dbar) {
      int const edge = (c < c_lo + (R - 1) || c >= c_hi - R);
      if (!pml_d && !edge) {
        auto term = [&](int d) -> T {
          int64_t const jo = j + (int64_t)d * stride;
          return neg_dt * k_s[jo] * p_s[jo];
        };
        P.v_adj[ax][i] += -dw::stag_fwd_fn<Acc, T>(term, P.rd[ax]);
      } else {
        int64_t const si =
            pml_d ? dw_slab_i(P.slab, ax, shot, z, y, x, P.ny, P.nx) : 0;
        auto term = [&](int d) -> T {
          int64_t const cc = c + (int64_t)d;
          T db = T(0);
          if (cc >= c_lo && cc < c_hi) {
            int64_t const jo = j + (int64_t)d * stride;
            db = neg_dt * k_s[jo] * p_s[jo];
          }
          if (!pml_d) return db;
          T const bd =
              P.is_mpml ? P.b[ax][j + (int64_t)d * stride] : P.b[ax][cc];
          return (T(1) + bd) * db + bd * P.phi[ax][si + (int64_t)d * stride];
        };
        P.v_adj[ax][i] += -dw::stag_fwd_fn<Acc, T>(term, P.rd[ax]);
      }
    } else {
      if (!pml_d) {
        P.v_adj[ax][i] += -dw::stag_fwd<Acc>(P.dbar[ax], i, stride, P.rd[ax]);
      } else {
        int64_t const si = dw_slab_i(P.slab, ax, shot, z, y, x, P.ny, P.nx);
        auto term = [&](int d) -> T {
          int64_t const off = i + (int64_t)d * stride;
          T const bd =
              P.is_mpml ? P.b[ax][j + (int64_t)d * stride] : P.b[ax][c + d];
          return (T(1) + bd) * P.dbar[ax][off] +
                 bd * P.phi[ax][si + (int64_t)d * stride];
        };
        P.v_adj[ax][i] += -dw::stag_fwd_fn<Acc, T>(term, P.rd[ax]);
      }
    }
  };

  if (x < P.x1_h) {
    int const in_xh = (x < P.pml_bh_lo[2] || x >= P.pml_bh_hi[2]);
    int const pml_x = P.is_mpml ? (in_z_i || in_y_i || in_xh) : in_xh;
    run_axis(2, x, P.x0, P.x1, 1, pml_x);
  }
  if ((Only2D || P.ndim >= 2) && y < P.y1_h) {
    int const in_yh = (y < P.pml_bh_lo[1] || y >= P.pml_bh_hi[1]);
    int const pml_y = P.is_mpml ? (in_z_i || in_yh || in_x_i) : in_yh;
    run_axis(1, y, P.y0, P.y1, sy, pml_y);
  }
  if constexpr (!Only2D) {
    if (P.ndim >= 3 && z < P.z1_h) {
      int const in_zh = (z < P.pml_bh_lo[0] || z >= P.pml_bh_hi[0]);
      int const pml_z = P.is_mpml ? (in_zh || in_y_i || in_x_i) : in_zh;
      run_axis(0, z, P.z0, P.z1, sz, pml_z);
    }
  }
  DW_GPU_LOOP_END
}

/* ---- 4a. Fused Multi-Axis Stage P^T Backward (1D / 2D / 3D + strict_int) */
template <int Acc, typename T, bool Only2D>
__device__ __forceinline__ void acoustic_bwd_p_fused_gpu_impl(
    DwAcousticBwdPFusedParams<T> P) {
  constexpr int64_t R = Acc / 2;
  int64_t const sy = P.nx, sz = P.ny * P.nx;
  T const s_dt = P.s_dt;
  int64_t const x_ilo = dw_max2(P.x0 + R, P.pml_b_lo[2]);
  int64_t const x_ihi = dw_min2(P.x1_h - (R - 1), P.pml_b_hi[2]);
  int64_t const y_ilo = dw_max2(P.y0 + R, P.pml_b_lo[1]);
  int64_t const y_ihi = dw_min2(P.y1_h - (R - 1), P.pml_b_hi[1]);
  int64_t const z_ilo = dw_max2(P.z0 + R, P.pml_b_lo[0]);
  int64_t const z_ihi = dw_min2(P.z1_h - (R - 1), P.pml_b_hi[0]);

  DW_GPU_LOOP_BEGIN(Only2D)
  int64_t const j = Only2D ? (y * sy + x) : (z * sz + y * sy + x);
  int64_t const i = shot * P.shot_numel + j;

  bool const strict_int =
      (x >= x_ilo && x < x_ihi) &&
      ((!Only2D && P.ndim < 2) || (y >= y_ilo && y < y_ihi)) &&
      (Only2D || P.ndim < 3 || (z >= z_ilo && z < z_ihi));

  if (strict_int) {
    int64_t const sh_off = shot * P.shot_numel;
    const T* __restrict__ p_st_s = P.p_store ? (P.p_store + sh_off) : nullptr;
    const T* __restrict__ vx_s = P.v_adj[2] + sh_off;
    const T* __restrict__ bx_s =
        ((P.b_batched_mask >> 2) & 1u) ? (P.buoy[2] + sh_off) : P.buoy[2];
    T const tx = -dw::stag_bwd_fn<Acc, T>(
        [&](int d) -> T { return s_dt * bx_s[j + d] * vx_s[j + d]; }, P.rd[2]);
    if (((P.do_gb_mask >> 2) & 1u) && P.grad_b[2] && (P.b_store[2] || p_st_s)) {
      T const dp_v = P.b_store[2] ? P.b_store[2][i]
                                  : dw::stag_fwd<Acc>(p_st_s, j, 1, P.rd[2]);
      dw_acc_grad(P.grad_b[2], i, j, (int32_t)((P.gb_per_shot_mask >> 2) & 1u),
                  P.n_shots, s_dt * vx_s[j] * dp_v * P.sr);
    }
    T ty = T(0);
    if (Only2D || P.ndim >= 2) {
      const T* __restrict__ vy_s = P.v_adj[1] + sh_off;
      const T* __restrict__ by_s =
          ((P.b_batched_mask >> 1) & 1u) ? (P.buoy[1] + sh_off) : P.buoy[1];
      ty = -dw::stag_bwd_fn<Acc, T>(
          [&](int d) -> T {
            int64_t const jo = j + (int64_t)d * sy;
            return s_dt * by_s[jo] * vy_s[jo];
          },
          P.rd[1]);
      if (((P.do_gb_mask >> 1) & 1u) && P.grad_b[1] &&
          (P.b_store[1] || p_st_s)) {
        T const dp_v = P.b_store[1] ? P.b_store[1][i]
                                    : dw::stag_fwd<Acc>(p_st_s, j, sy, P.rd[1]);
        dw_acc_grad(P.grad_b[1], i, j,
                    (int32_t)((P.gb_per_shot_mask >> 1) & 1u), P.n_shots,
                    s_dt * vy_s[j] * dp_v * P.sr);
      }
    }
    T tz = T(0);
    if constexpr (!Only2D) {
      if (P.ndim >= 3) {
        const T* __restrict__ vz_s = P.v_adj[0] + sh_off;
        const T* __restrict__ bz_s =
            (P.b_batched_mask & 1u) ? (P.buoy[0] + sh_off) : P.buoy[0];
        tz = -dw::stag_bwd_fn<Acc, T>(
            [&](int d) -> T {
              int64_t const jo = j + (int64_t)d * sz;
              return s_dt * bz_s[jo] * vz_s[jo];
            },
            P.rd[0]);
        if ((P.do_gb_mask & 1u) && P.grad_b[0] && (P.b_store[0] || p_st_s)) {
          T const dp_v = P.b_store[0]
                             ? P.b_store[0][i]
                             : dw::stag_fwd<Acc>(p_st_s, j, sz, P.rd[0]);
          dw_acc_grad(P.grad_b[0], i, j, (int32_t)(P.gb_per_shot_mask & 1u),
                      P.n_shots, s_dt * vz_s[j] * dp_v * P.sr);
        }
      }
    }
    if (!P.is_vti) {
      P.p_adj[i] += tz + ty + tx;
    } else if (!Only2D && P.ndim == 3) {
      P.p_adj[i] += tz;
      P.sh_adj[i] += ty + tx;
    } else {
      P.p_adj[i] += ty;
      P.sh_adj[i] += tx;
    }
    continue;
  }

  int const in_z =
      (!Only2D) && (P.ndim >= 3) && (z < P.pml_b_lo[0] || z >= P.pml_b_hi[0]);
  int const in_y =
      (Only2D || P.ndim >= 2) && (y < P.pml_b_lo[1] || y >= P.pml_b_hi[1]);
  int const in_x = (x < P.pml_b_lo[2] || x >= P.pml_b_hi[2]);
  int const pz = P.is_mpml ? (in_z || in_y || in_x) : in_z;
  int const py = P.is_mpml ? (in_z || in_y || in_x) : in_y;
  int const px = P.is_mpml ? (in_z || in_y || in_x) : in_x;

  T const p_old = P.p_adj[i];
  T const dbar_fused = (P.mode_fused_dbar && (px || py || pz))
                           ? (-P.dt * P.k_mod[P.k_batched ? i : j] * p_old)
                           : T(0);

  auto run_axis = [&](int ax, int64_t c, int64_t c_lo, int64_t c_hi_h,
                      int64_t stride, int pml_d) -> T {
    const T* __restrict__ v_s = P.v_adj[ax] + shot * P.shot_numel;
    const T* __restrict__ b_s = ((P.b_batched_mask >> ax) & 1u)
                                    ? (P.buoy[ax] + shot * P.shot_numel)
                                    : P.buoy[ax];
    int const edge = (c < c_lo + R || c >= c_hi_h - (R - 1));
    int64_t const si =
        pml_d ? dw_slab_i(P.slab, ax, shot, z, y, x, P.ny, P.nx) : 0;
    T res;
    if (!pml_d && !edge) {
      auto term = [&](int d) -> T {
        int64_t const jo = j + (int64_t)d * stride;
        return s_dt * b_s[jo] * v_s[jo];
      };
      res = -dw::stag_bwd_fn<Acc, T>(term, P.rd[ax]);
    } else {
      auto term = [&](int d) -> T {
        int64_t const cc = c + (int64_t)d;
        T bb = T(0);
        if (cc >= c_lo && cc < c_hi_h) {
          int64_t const jo = j + (int64_t)d * stride;
          bb = s_dt * b_s[jo] * v_s[jo];
        }
        if (!pml_d) return bb;
        T const bd =
            P.is_mpml ? P.bh[ax][j + (int64_t)d * stride] : P.bh[ax][cc];
        return (T(1) + bd) * bb + bd * P.psi[ax][si + (int64_t)d * stride];
      };
      res = -dw::stag_bwd_fn<Acc, T>(term, P.rd[ax]);
    }
    if (pml_d && P.phi[ax]) {
      T const a0 = P.is_mpml ? P.a[ax][j] : P.a[ax][c];
      T const dbv =
          P.mode_fused_dbar ? dbar_fused : (P.dbar[ax] ? P.dbar[ax][i] : T(0));
      P.phi[ax][si] = a0 * (P.phi[ax][si] + dbv);
    }
    if (((P.do_gb_mask >> ax) & 1u) && P.grad_b[ax] &&
        (P.b_store[ax] || P.p_store) && c < c_hi_h) {
      T dp_v;
      if (P.b_store[ax]) {
        dp_v = P.b_store[ax][i];
      } else {
        dp_v = dw::stag_fwd<Acc>(P.p_store, i, stride, P.rd[ax]);
        if (P.psi_collar &&
            (c < P.collar.lo_end[ax] || c >= P.collar.hi_beg[ax])) {
          dp_v +=
              P.psi_collar[shot * P.collar.shot_numel +
                           dw_acoustic_collar_idx(P.collar, ax, z, y, x, P.ny,
                                                  P.nx, P.z0, P.y0, P.x0)];
        }
      }
      dw_acc_grad(P.grad_b[ax], i, j,
                  (int32_t)((P.gb_per_shot_mask >> ax) & 1u), P.n_shots,
                  s_dt * v_s[j] * dp_v * P.sr);
    }
    return res;
  };

  T const tx = run_axis(2, x, P.x0, P.x1_h, 1, px);
  T ty = T(0);
  if (Only2D || P.ndim >= 2) ty = run_axis(1, y, P.y0, P.y1_h, sy, py);
  T tz = T(0);
  if constexpr (!Only2D) {
    if (P.ndim >= 3) tz = run_axis(0, z, P.z0, P.z1_h, sz, pz);
  }

  if (!P.is_vti) {
    P.p_adj[i] = p_old + tz + ty + tx;
  } else if (!Only2D && P.ndim == 3) {
    P.p_adj[i] = p_old + tz;
    P.sh_adj[i] += ty + tx;
  } else {
    P.p_adj[i] = p_old + ty;
    P.sh_adj[i] += tx;
  }
  DW_GPU_LOOP_END
}

/* ---- 5. Unfused Backward (has_bc, Born, ops) ---------------------------- */
template <int Acc, typename T>
__device__ __forceinline__ void acoustic_bwd_v_gpu_impl(
    DwAcousticBwdVParams<T> P) {
  int64_t const sy = P.nx, sz = P.ny * P.nx;
  int64_t const stride = (P.axis == 0) ? sz : ((P.axis == 1) ? sy : 1);
  DW_GPU_LOOP_BEGIN(false)
  int64_t const j = z * sz + y * sy + x;
  int64_t const i = shot * P.shot_numel + j;

  int const in_z = (P.ndim >= 3) && (z < P.pml_z0 || z >= P.pml_z1);
  int const in_y = (P.ndim >= 2) && (y < P.pml_y0 || y >= P.pml_y1);
  int const in_x = (x < P.pml_x0 || x >= P.pml_x1);
  int const pml_d =
      P.is_mpml ? (in_z || in_y || in_x)
                : ((P.axis == 0) ? in_z : ((P.axis == 1) ? in_y : in_x));

  if (!pml_d) {
    P.v_adj[i] += -dw::stag_fwd<Acc>(P.dbar, i, stride, P.rd);
  } else {
    int64_t const c = (P.axis == 0) ? z : ((P.axis == 1) ? y : x);
    int64_t const si = dw_slab_i(P.slab, P.axis, shot, z, y, x, P.ny, P.nx);
    auto term = [&](int d) -> T {
      int64_t const off = i + (int64_t)d * stride;
      T const bd = P.is_mpml ? P.b[j + (int64_t)d * stride] : P.b[c + d];
      return (T(1) + bd) * P.dbar[off] + bd * P.phi[si + (int64_t)d * stride];
    };
    P.v_adj[i] += -dw::stag_fwd_fn<Acc, T>(term, P.rd);
  }
  DW_GPU_LOOP_END
}

template <int Acc, typename T>
__device__ __forceinline__ void acoustic_bwd_p_gpu_impl(
    DwAcousticBwdPParams<T> P) {
  int64_t const sy = P.nx, sz = P.ny * P.nx;
  DW_GPU_LOOP_BEGIN(false)
  int64_t const j = z * sz + y * sy + x;
  int64_t const i = shot * P.shot_numel + j;

  int const in_z = (P.ndim >= 3) && (z < P.pml_z0 || z >= P.pml_z1);
  int const in_y = (P.ndim >= 2) && (y < P.pml_y0 || y >= P.pml_y1);
  int const in_x = (x < P.pml_x0 || x >= P.pml_x1);
  int const pz = P.is_mpml ? (in_z || in_y || in_x) : in_z;
  int const py = P.is_mpml ? (in_z || in_y || in_x) : in_y;
  int const px = P.is_mpml ? (in_z || in_y || in_x) : in_x;

  T tx;
  if (!px) {
    tx = -dw::stag_bwd<Acc>(P.bbar_x, i, 1, P.rdx);
  } else {
    int64_t const si = dw_slab_i(P.slab, 2, shot, z, y, x, P.ny, P.nx);
    auto term = [&](int d) -> T {
      int64_t const off = i + d;
      T const bd = P.is_mpml ? P.bxh[j + d] : P.bxh[x + d];
      return (T(1) + bd) * P.bbar_x[off] + bd * P.psi_x[si + d];
    };
    tx = -dw::stag_bwd_fn<Acc, T>(term, P.rdx);
    if (P.phi_x && P.dbar_x) {
      T const a0 = P.is_mpml ? P.ax[j] : P.ax[x];
      P.phi_x[si] = a0 * (P.phi_x[si] + P.dbar_x[i]);
    }
  }

  T ty = T(0);
  if (P.ndim >= 2) {
    if (!py) {
      ty = -dw::stag_bwd<Acc>(P.bbar_y, i, sy, P.rdy);
    } else {
      int64_t const si = dw_slab_i(P.slab, 1, shot, z, y, x, P.ny, P.nx);
      auto term = [&](int d) -> T {
        int64_t const off = i + (int64_t)d * sy;
        T const bd = P.is_mpml ? P.byh[j + (int64_t)d * sy] : P.byh[y + d];
        return (T(1) + bd) * P.bbar_y[off] + bd * P.psi_y[si + (int64_t)d * sy];
      };
      ty = -dw::stag_bwd_fn<Acc, T>(term, P.rdy);
      if (P.phi_y && P.dbar_y) {
        T const a0 = P.is_mpml ? P.ay[j] : P.ay[y];
        P.phi_y[si] = a0 * (P.phi_y[si] + P.dbar_y[i]);
      }
    }
  }

  T tz = T(0);
  if (P.ndim >= 3) {
    if (!pz) {
      tz = -dw::stag_bwd<Acc>(P.bbar_z, i, sz, P.rdz);
    } else {
      int64_t const si = dw_slab_i(P.slab, 0, shot, z, y, x, P.ny, P.nx);
      auto term = [&](int d) -> T {
        int64_t const off = i + (int64_t)d * sz;
        T const bd = P.is_mpml ? P.bzh[j + (int64_t)d * sz] : P.bzh[z + d];
        return (T(1) + bd) * P.bbar_z[off] + bd * P.psi_z[si + (int64_t)d * sz];
      };
      tz = -dw::stag_bwd_fn<Acc, T>(term, P.rdz);
      if (P.phi_z && P.dbar_z) {
        T const a0 = P.is_mpml ? P.az[j] : P.az[z];
        P.phi_z[si] = a0 * (P.phi_z[si] + P.dbar_z[i]);
      }
    }
  }

  if (!P.is_vti) {
    P.p_adj[i] += tz + ty + tx;
  } else if (P.ndim == 3) {
    P.p_adj[i] += tz;
    P.sh_adj[i] += ty + tx;
  } else {
    P.p_adj[i] += ty;
    P.sh_adj[i] += tx;
  }

  if (P.p_store && P.do_gb_mask) {
    T const s_dt_sr = P.s_dt * P.sr;
    if (((P.do_gb_mask >> 2) & 1u) && P.grad_b[2] && P.v_adj[2] && x < P.x1_h) {
      T dp = dw::stag_fwd<Acc>(P.p_store, i, 1, P.rdx);
      if (P.psi_collar && (x < P.collar.lo_end[2] || x >= P.collar.hi_beg[2])) {
        dp += P.psi_collar[shot * P.collar.shot_numel +
                           dw_acoustic_collar_idx(P.collar, 2, z, y, x, P.ny,
                                                  P.nx, P.z0, P.y0, P.x0)];
      }
      dw_acc_grad(P.grad_b[2], i, j, (int32_t)((P.gb_per_shot_mask >> 2) & 1u),
                  P.n_shots, s_dt_sr * P.v_adj[2][i] * dp);
    }
    if (P.ndim >= 2 && ((P.do_gb_mask >> 1) & 1u) && P.grad_b[1] &&
        P.v_adj[1] && y < P.y1_h) {
      T dp = dw::stag_fwd<Acc>(P.p_store, i, sy, P.rdy);
      if (P.psi_collar && (y < P.collar.lo_end[1] || y >= P.collar.hi_beg[1])) {
        dp += P.psi_collar[shot * P.collar.shot_numel +
                           dw_acoustic_collar_idx(P.collar, 1, z, y, x, P.ny,
                                                  P.nx, P.z0, P.y0, P.x0)];
      }
      dw_acc_grad(P.grad_b[1], i, j, (int32_t)((P.gb_per_shot_mask >> 1) & 1u),
                  P.n_shots, s_dt_sr * P.v_adj[1][i] * dp);
    }
    if (P.ndim >= 3 && (P.do_gb_mask & 1u) && P.grad_b[0] && P.v_adj[0] &&
        z < P.z1_h) {
      T dp = dw::stag_fwd<Acc>(P.p_store, i, sz, P.rdz);
      if (P.psi_collar && (z < P.collar.lo_end[0] || z >= P.collar.hi_beg[0])) {
        dp += P.psi_collar[shot * P.collar.shot_numel +
                           dw_acoustic_collar_idx(P.collar, 0, z, y, x, P.ny,
                                                  P.nx, P.z0, P.y0, P.x0)];
      }
      dw_acc_grad(P.grad_b[0], i, j, (int32_t)(P.gb_per_shot_mask & 1u),
                  P.n_shots, s_dt_sr * P.v_adj[0][i] * dp);
    }
  }
  DW_GPU_LOOP_END
}

/* ---- 6. 2D XY Shared-Memory Fused Backward Kernels ---------------------- */
template <int Acc, typename T>
__device__ __forceinline__ void acoustic_bwd_v_2d_gpu_impl(
    DwAcousticBwdVFusedParams<T> P) {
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
  T const neg_dt = -P.dt;

  for (int64_t by_tile = (int64_t)blockIdx.y; by_tile < ny_tiles;
       by_tile += (int64_t)gridDim.y) {
    int64_t const by0 = by_tile * 8 + P.y0;
    int64_t const y = by0 + ty;
    bool const in_xy = (x < P.x1) && (y < P.y1);
    bool const blk_xy_int =
        (bx0 >= P.pml_b_lo[2]) && (bx0 + 32 <= P.pml_bh_hi[2]) &&
        (by0 >= P.pml_b_lo[1]) && (by0 + 8 <= P.pml_bh_hi[1]) &&
        (bx0 + 32 <= P.x1_h) && (by0 + 8 <= P.y1_h);
    int64_t const j = y * sy + x;

    for (int64_t shot = (int64_t)blockIdx.z; shot < P.n_shots;
         shot += (int64_t)gridDim.z) {
      int64_t const sh_off = shot * P.shot_numel;
      const T* __restrict__ p_s = P.p_adj + sh_off;
      const T* __restrict__ k_s = P.k_batched ? (P.k_mod + sh_off) : P.k_mod;
      const T* __restrict__ st_s = P.st_div ? (P.st_div + sh_off) : nullptr;
      T* __restrict__ vy_s = P.v_adj[1] + sh_off;
      T* __restrict__ vx_s = P.v_adj[2] + sh_off;

      auto db_at = [&](int64_t jj) -> T { return neg_dt * k_s[jj] * p_s[jj]; };
      T pa0 = T(0);
      if (in_xy) {
        pa0 = p_s[j];
        smem[ty + R][tx + R] = neg_dt * k_s[j] * pa0;
      } else {
        smem[ty + R][tx + R] = T(0);
      }
      if (ty < R && x < P.x1) {
        int64_t const ylo = by0 - R + ty;
        smem[ty][tx + R] = (ylo >= P.y0) ? db_at(ylo * sy + x) : T(0);
        int64_t const yhi = by0 + 8 + ty;
        smem[ty + 8 + R][tx + R] = (yhi < P.y1) ? db_at(yhi * sy + x) : T(0);
      }
      if (tx < R && y < P.y1) {
        int64_t const xlo = bx0 - R + tx;
        smem[ty + R][tx] = (xlo >= P.x0) ? db_at(y * sy + xlo) : T(0);
        int64_t const xhi = bx0 + 32 + tx;
        smem[ty + R][tx + 32 + R] = (xhi < P.x1) ? db_at(y * sy + xhi) : T(0);
      }
      __syncthreads();

      if (in_xy) {
        int64_t const i = sh_off + j;
        if (P.do_gk && P.grad_k && st_s) {
          dw_acc_grad(P.grad_k, i, j, P.gk_per_shot, P.n_shots,
                      neg_dt * pa0 * st_s[j] * P.sr);
        }
        if (blk_xy_int) {
          vy_s[j] -= dw::stag_fwd<Acc>(&smem[0][0], (ty + R) * SX + (tx + R),
                                       SX, P.rd[1]);
          vx_s[j] -= dw::stag_fwd<Acc>(&smem[ty + R][0], tx + R, 1, P.rd[2]);
        } else {
          int const in_y_i = (y < P.pml_b_lo[1] || y >= P.pml_b_hi[1]);
          int const in_x_i = (x < P.pml_b_lo[2] || x >= P.pml_b_hi[2]);
          if (x < P.x1_h) {
            int const in_xh = (x < P.pml_bh_lo[2] || x >= P.pml_bh_hi[2]);
            if (P.is_mpml ? (in_y_i || in_xh) : in_xh) {
              int64_t const si =
                  dw_slab_i(P.slab, 2, shot, 0, y, x, P.ny, P.nx);
              vx_s[j] -= dw::stag_fwd_fn<Acc, T>(
                  [&](int d) -> T {
                    T const db = smem[ty + R][tx + R + d];
                    T const bd = P.is_mpml ? P.b[2][j + d] : P.b[2][x + d];
                    return (T(1) + bd) * db + bd * P.phi[2][si + d];
                  },
                  P.rd[2]);
            } else {
              vx_s[j] -=
                  dw::stag_fwd<Acc>(&smem[ty + R][0], tx + R, 1, P.rd[2]);
            }
          }
          if (y < P.y1_h) {
            int const in_yh = (y < P.pml_bh_lo[1] || y >= P.pml_bh_hi[1]);
            if (P.is_mpml ? (in_yh || in_x_i) : in_yh) {
              int64_t const si =
                  dw_slab_i(P.slab, 1, shot, 0, y, x, P.ny, P.nx);
              vy_s[j] -= dw::stag_fwd_fn<Acc, T>(
                  [&](int d) -> T {
                    T const db = smem[ty + R + d][tx + R];
                    int64_t const off = (int64_t)d * sy;
                    T const bd = P.is_mpml ? P.b[1][j + off] : P.b[1][y + d];
                    return (T(1) + bd) * db + bd * P.phi[1][si + off];
                  },
                  P.rd[1]);
            } else {
              vy_s[j] -= dw::stag_fwd<Acc>(
                  &smem[0][0], (ty + R) * SX + (tx + R), SX, P.rd[1]);
            }
          }
        }
      }
      __syncthreads();
    }
  }
}

#if DW_DTYPE == 0
template <int Acc, typename T>
__device__ __forceinline__ void acoustic_bwd_p_2d_gpu_impl(
    DwAcousticBwdPFusedParams<T> P) {
  constexpr int R = Acc / 2;
  constexpr int SX = 32 + 2 * R + 1;
  constexpr int SY = 8 + 2 * R;
  __shared__ T s_by[SY][32];
  __shared__ T s_bx[8][SX];

  int const tx = (int)threadIdx.x;
  int const ty = (int)threadIdx.y;
  int64_t const bx0 = (int64_t)blockIdx.x * 32 + P.x0;
  int64_t const x = bx0 + tx;
  int64_t const sy = P.nx;
  int64_t const ny_tiles = (P.y1 - P.y0 + 7) >> 3;
  T const s_dt = P.s_dt;

  for (int64_t by_tile = (int64_t)blockIdx.y; by_tile < ny_tiles;
       by_tile += (int64_t)gridDim.y) {
    int64_t const by0 = by_tile * 8 + P.y0;
    int64_t const y = by0 + ty;
    bool const in_xy = (x < P.x1) && (y < P.y1);
    bool const blk_xy_int =
        (bx0 >= P.pml_b_lo[2]) && (bx0 + 32 <= P.pml_b_hi[2]) &&
        (by0 >= P.pml_b_lo[1]) && (by0 + 8 <= P.pml_b_hi[1]);
    int64_t const j = y * sy + x;

    for (int64_t shot = (int64_t)blockIdx.z; shot < P.n_shots;
         shot += (int64_t)gridDim.z) {
      int64_t const sh_off = shot * P.shot_numel;
      const T* __restrict__ vy_s = P.v_adj[1] + sh_off;
      const T* __restrict__ vx_s = P.v_adj[2] + sh_off;
      const T* __restrict__ by_s =
          ((P.b_batched_mask >> 1) & 1u) ? (P.buoy[1] + sh_off) : P.buoy[1];
      const T* __restrict__ bx_s =
          ((P.b_batched_mask >> 2) & 1u) ? (P.buoy[2] + sh_off) : P.buoy[2];
      T* __restrict__ p_s = P.p_adj + sh_off;
      T* __restrict__ sh_s = P.sh_adj ? (P.sh_adj + sh_off) : nullptr;

      T vy0 = T(0), vx0 = T(0);
      if (x < P.x1 && y < P.y1_h) {
        T const vv = vy_s[j];
        if (in_xy) vy0 = vv;
        s_by[ty + R][tx] = s_dt * by_s[j] * vv;
      } else {
        s_by[ty + R][tx] = T(0);
      }
      if (ty < R && x < P.x1) {
        int64_t const ylo = by0 - R + ty;
        s_by[ty][tx] = (ylo >= P.y0)
                           ? (s_dt * by_s[ylo * sy + x] * vy_s[ylo * sy + x])
                           : T(0);
        int64_t const yhi = by0 + 8 + ty;
        s_by[ty + 8 + R][tx] =
            (yhi < P.y1_h) ? (s_dt * by_s[yhi * sy + x] * vy_s[yhi * sy + x])
                           : T(0);
      }
      if (y < P.y1 && x < P.x1_h) {
        T const vv = vx_s[j];
        if (in_xy) vx0 = vv;
        s_bx[ty][tx + R] = s_dt * bx_s[j] * vv;
      } else {
        s_bx[ty][tx + R] = T(0);
      }
      if (tx < R && y < P.y1) {
        int64_t const xlo = bx0 - R + tx;
        s_bx[ty][tx] = (xlo >= P.x0)
                           ? (s_dt * bx_s[y * sy + xlo] * vx_s[y * sy + xlo])
                           : T(0);
        int64_t const xhi = bx0 + 32 + tx;
        s_bx[ty][tx + 32 + R] =
            (xhi < P.x1_h) ? (s_dt * bx_s[y * sy + xhi] * vx_s[y * sy + xhi])
                           : T(0);
      }
      __syncthreads();

      if (in_xy) {
        int64_t const i = sh_off + j;
        if (((P.do_gb_mask >> 1) & 1u) && P.grad_b[1] &&
            (P.b_store[1] || P.p_store) && y < P.y1_h) {
          T dp_v;
          if (P.b_store[1]) {
            dp_v = P.b_store[1][i];
          } else {
            dp_v = dw::stag_fwd<Acc>(P.p_store, i, sy, P.rd[1]);
            if (P.psi_collar &&
                (y < P.collar.lo_end[1] || y >= P.collar.hi_beg[1])) {
              dp_v += P.psi_collar[shot * P.collar.shot_numel +
                                   dw_acoustic_collar_idx(P.collar, 1, 0, y, x,
                                                          P.ny, P.nx, 0, P.y0,
                                                          P.x0)];
            }
          }
          dw_acc_grad(P.grad_b[1], i, j,
                      (int32_t)((P.gb_per_shot_mask >> 1) & 1u), P.n_shots,
                      s_dt * vy0 * dp_v * P.sr);
        }
        if (((P.do_gb_mask >> 2) & 1u) && P.grad_b[2] &&
            (P.b_store[2] || P.p_store) && x < P.x1_h) {
          T dp_v;
          if (P.b_store[2]) {
            dp_v = P.b_store[2][i];
          } else {
            dp_v = dw::stag_fwd<Acc>(P.p_store, i, 1, P.rd[2]);
            if (P.psi_collar &&
                (x < P.collar.lo_end[2] || x >= P.collar.hi_beg[2])) {
              dp_v += P.psi_collar[shot * P.collar.shot_numel +
                                   dw_acoustic_collar_idx(P.collar, 2, 0, y, x,
                                                          P.ny, P.nx, 0, P.y0,
                                                          P.x0)];
            }
          }
          dw_acc_grad(P.grad_b[2], i, j,
                      (int32_t)((P.gb_per_shot_mask >> 2) & 1u), P.n_shots,
                      s_dt * vx0 * dp_v * P.sr);
        }
        T tyv, txv;
        if (blk_xy_int) {
          tyv =
              -dw::stag_bwd<Acc>(&s_by[0][0], (ty + R) * 32 + tx, 32, P.rd[1]);
          txv = -dw::stag_bwd<Acc>(&s_bx[ty][0], tx + R, 1, P.rd[2]);
        } else {
          int const in_y = (y < P.pml_b_lo[1] || y >= P.pml_b_hi[1]);
          int const in_x = (x < P.pml_b_lo[2] || x >= P.pml_b_hi[2]);
          int const py = P.is_mpml ? (in_y || in_x) : in_y;
          int const px = P.is_mpml ? (in_y || in_x) : in_x;
          T const p_old = p_s[j];
          T const dbar_f = (P.mode_fused_dbar && (px || py))
                               ? (-P.dt * P.k_mod[P.k_batched ? i : j] * p_old)
                               : T(0);
          if (px) {
            int64_t const si = dw_slab_i(P.slab, 2, shot, 0, y, x, P.ny, P.nx);
            txv = -dw::stag_bwd_fn<Acc, T>(
                [&](int d) -> T {
                  T const bb = s_bx[ty][tx + R + d];
                  T const bd = P.is_mpml ? P.bh[2][j + d] : P.bh[2][x + d];
                  return (T(1) + bd) * bb + bd * P.psi[2][si + d];
                },
                P.rd[2]);
            if (P.phi[2]) {
              T const a0 = P.is_mpml ? P.a[2][j] : P.a[2][x];
              T const dbv = P.mode_fused_dbar
                                ? dbar_f
                                : (P.dbar[2] ? P.dbar[2][i] : T(0));
              P.phi[2][si] = a0 * (P.phi[2][si] + dbv);
            }
          } else {
            txv = -dw::stag_bwd<Acc>(&s_bx[ty][0], tx + R, 1, P.rd[2]);
          }
          if (py) {
            int64_t const si = dw_slab_i(P.slab, 1, shot, 0, y, x, P.ny, P.nx);
            tyv = -dw::stag_bwd_fn<Acc, T>(
                [&](int d) -> T {
                  T const bb = s_by[ty + R + d][tx];
                  int64_t const off = (int64_t)d * sy;
                  T const bd = P.is_mpml ? P.bh[1][j + off] : P.bh[1][y + d];
                  return (T(1) + bd) * bb + bd * P.psi[1][si + off];
                },
                P.rd[1]);
            if (P.phi[1]) {
              T const a0 = P.is_mpml ? P.a[1][j] : P.a[1][y];
              T const dbv = P.mode_fused_dbar
                                ? dbar_f
                                : (P.dbar[1] ? P.dbar[1][i] : T(0));
              P.phi[1][si] = a0 * (P.phi[1][si] + dbv);
            }
          } else {
            tyv = -dw::stag_bwd<Acc>(&s_by[0][0], (ty + R) * 32 + tx, 32,
                                     P.rd[1]);
          }
        }
        if (!P.is_vti) {
          p_s[j] += tyv + txv;
        } else {
          p_s[j] += tyv;
          sh_s[j] += txv;
        }
      }
      __syncthreads();
    }
  }
}
#endif

} /* namespace */

extern "C" {
__global__ __launch_bounds__(256) void DW_FN(dw_acoustic_fwd_p_3d)(
    DwAcousticFwdPParams<DwReal> P) {
  acoustic_fwd_p_3d_gpu_impl<DW_ACC, DwReal>(P);
}
__global__ __launch_bounds__(256) void DW_FN(dw_acoustic_bwd_v_2d)(
    DwAcousticBwdVFusedParams<DwReal> P) {
  acoustic_bwd_v_2d_gpu_impl<DW_ACC, DwReal>(P);
}
#if DW_DTYPE == 0
__global__ __launch_bounds__(DW_LB_3) void DW_FN(dw_acoustic_bwd_p_2d)(
    DwAcousticBwdPFusedParams<DwReal> P) {
  acoustic_bwd_p_2d_gpu_impl<DW_ACC, DwReal>(P);
}
#endif
__global__ __launch_bounds__(DW_LB_STD) void DW_FN(dw_acoustic_fwd_v)(
    DwAcousticFwdVParams<DwReal> P) {
  acoustic_fwd_v_gpu_impl<DW_ACC, DwReal>(P);
}
__global__ __launch_bounds__(DW_LB_4) void DW_FN(dw_acoustic_fwd_v_all)(
    DwAcousticFwdVAllParams<DwReal> P) {
  acoustic_fwd_v_all_gpu_impl<DW_ACC, DwReal, false>(P);
}
__global__ __launch_bounds__(DW_LB_4) void DW_FN_2D(dw_acoustic_fwd_v_all)(
    DwAcousticFwdVAllParams<DwReal> P) {
  acoustic_fwd_v_all_gpu_impl<DW_ACC, DwReal, true>(P);
}
__global__ __launch_bounds__(DW_LB_STD) void DW_FN(dw_acoustic_fwd_p)(
    DwAcousticFwdPParams<DwReal> P) {
  acoustic_fwd_p_gpu_impl<DW_ACC, DwReal, false>(P);
}
__global__ __launch_bounds__(DW_LB_STD) void DW_FN_2D(dw_acoustic_fwd_p)(
    DwAcousticFwdPParams<DwReal> P) {
  acoustic_fwd_p_gpu_impl<DW_ACC, DwReal, true>(P);
}
__global__ __launch_bounds__(DW_LB_STD) void DW_FN(dw_acoustic_bwd_v)(
    DwAcousticBwdVParams<DwReal> P) {
  acoustic_bwd_v_gpu_impl<DW_ACC, DwReal>(P);
}
__global__ __launch_bounds__(DW_LB_STD) void DW_FN(dw_acoustic_bwd_p)(
    DwAcousticBwdPParams<DwReal> P) {
  acoustic_bwd_p_gpu_impl<DW_ACC, DwReal>(P);
}
__global__ __launch_bounds__(DW_LB_3) void DW_FN(dw_acoustic_bwd_v_fused)(
    DwAcousticBwdVFusedParams<DwReal> P) {
  acoustic_bwd_v_fused_gpu_impl<DW_ACC, DwReal, false>(P);
}
__global__ __launch_bounds__(DW_LB_3) void DW_FN_2D(dw_acoustic_bwd_v_fused)(
    DwAcousticBwdVFusedParams<DwReal> P) {
  acoustic_bwd_v_fused_gpu_impl<DW_ACC, DwReal, true>(P);
}
__global__ __launch_bounds__(DW_LB_3) void DW_FN(dw_acoustic_bwd_p_fused)(
    DwAcousticBwdPFusedParams<DwReal> P) {
  acoustic_bwd_p_fused_gpu_impl<DW_ACC, DwReal, false>(P);
}
#if DW_DTYPE == 1
__global__ __launch_bounds__(DW_LB_3) void DW_FN_2D(dw_acoustic_bwd_p_fused)(
    DwAcousticBwdPFusedParams<DwReal> P) {
  acoustic_bwd_p_fused_gpu_impl<DW_ACC, DwReal, true>(P);
}
#endif
}
