/* dw_constitutive.cu — Accuracy-independent CUDA constitutive adjoints,
 * parameter gradients, and PML memory updates across nodal, acoustic, and
 * elastic cores.
 *
 * Compiled TWICE (zero 4x accuracy duplication!):
 *   -DDW_DTYPE=0 -> constitutive_f32.fatbin (SASS + PTX)
 *   -DDW_DTYPE=1 -> constitutive_f64.fatbin (PTX-only)
 */
#ifndef DW_DTYPE
#error "DW_DTYPE must be defined to 0 (f32) or 1 (f64)"
#endif

#include <stdint.h>

#include "dw_constitutive.h"
#include "dw_cuda_common.h"
#include "physics_gen/dw_constitutive_acoustic.h"
#include "physics_gen/dw_constitutive_elastic.h"

#if DW_DTYPE == 0
using DwReal = float;
#define DW_FN(base) base##_f32
#define DW_LB_STD 256
#define DW_LB_HEAVY 128
#else
using DwReal = double;
#define DW_FN(base) base##_f64
#define DW_LB_STD 128
#define DW_LB_HEAVY 128
#endif

namespace {

template <int MaxBlock, typename T>
__device__ __forceinline__ void dw_block_atomic_add_c(T* dst, T val) {
  __shared__ T warp_sums[MaxBlock / 32];
  int const tid = (int)(threadIdx.y * blockDim.x + threadIdx.x);
  int const lane = tid & 31;
  int const warp = tid >> 5;
  int const n_warps = (int)((blockDim.x * blockDim.y + 31) >> 5);
  unsigned const mask = __activemask();
#pragma unroll
  for (unsigned off = 16u; off > 0u; off >>= 1) {
    val += __shfl_down_sync(mask, val, off);
  }
  if (lane == 0) warp_sums[warp] = val;
  __syncthreads();
  if (warp == 0) {
    T acc = (lane < n_warps) ? warp_sums[lane] : T(0);
#pragma unroll
    for (unsigned off = 16u; off > 0u; off >>= 1) {
      acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0 && acc != T(0)) dw_atomic_add(dst, acc);
  }
  __syncthreads();
}

/* Uniform grid-stride Y and Z iteration (all threads in block execute equal
 * iterations so block-wide __syncthreads() in GSLS 1D reductions is always
 * deadlock-free even when ny > 65535!). */
#define CONST_RUN_YZ_STRIDE(IMPL, P)                                        \
  do {                                                                      \
    int64_t const ny_box = ((P).y1 - (P).y0);                               \
    int64_t const y_stride = (int64_t)gridDim.y * blockDim.y;               \
    int64_t const z_lim = ((P).z1 - (P).z0) * (P).n_shots;                  \
    int64_t const z_stride = (int64_t)gridDim.z * blockDim.z;               \
    int64_t const n_y_iters =                                               \
        (y_stride >= ny_box) ? 1 : ((ny_box + y_stride - 1) / y_stride);    \
    int64_t const n_z_iters =                                               \
        (z_stride >= z_lim) ? 1 : ((z_lim + z_stride - 1) / z_stride);      \
    for (int64_t yi = 0; yi < n_y_iters; ++yi) {                            \
      int64_t const y = (P).y0 + yi * y_stride +                            \
                        (int64_t)blockIdx.y * blockDim.y + threadIdx.y;     \
      for (int64_t zi = 0; zi < n_z_iters; ++zi) {                          \
        int64_t const z_all =                                               \
            zi * z_stride + (int64_t)blockIdx.z * blockDim.z + threadIdx.z; \
        IMPL(P, y, z_all);                                                  \
      }                                                                     \
    }                                                                       \
  } while (0)

/* Zero-division grid-stride Y and Z iteration for kernels without block
 * reductions. */
#define CONST_RUN_YZ_FAST(IMPL, P)                                         \
  do {                                                                     \
    int64_t const y_init =                                                 \
        (int64_t)blockIdx.y * blockDim.y + threadIdx.y + (P).y0;           \
    int64_t const y_step = (int64_t)gridDim.y * blockDim.y;                \
    int64_t const z_init = (int64_t)blockIdx.z * blockDim.z + threadIdx.z; \
    int64_t const z_step = (int64_t)gridDim.z * blockDim.z;                \
    int64_t const z_lim = ((P).z1 - (P).z0) * (P).n_shots;                 \
    for (int64_t y = y_init; y < (P).y1; y += y_step) {                    \
      for (int64_t z_all = z_init; z_all < z_lim; z_all += z_step) {       \
        IMPL(P, y, z_all);                                                 \
      }                                                                    \
    }                                                                      \
  } while (0)

/* Shared pointwise PML combine (q = val + b*(val+m), m = a*(val+m)) with
 * optional Born scattered companion, and in-place PML memory decay. */
template <typename T>
__device__ __forceinline__ void pml_combine_pt(
    int active, int is_mpml, int is_born_full, const DwPmlSlab& slab, int ax,
    int64_t shot, int64_t z, int64_t y, int64_t x, int64_t ny, int64_t nx,
    int64_t j, int64_t i, int64_t c, T val, T val_sc, const T* a_p,
    const T* b_p, T* mv, T* q, T* mv_sc, T* q_sc) {
  if (active) {
    int64_t const si = dw_slab_i(slab, ax, shot, z, y, x, ny, nx);
    T const a0 = is_mpml ? a_p[j] : a_p[c];
    T const b0 = is_mpml ? b_p[j] : b_p[c];
    T const t0 = val + mv[si];
    q[i] = val + b0 * t0;
    mv[si] = a0 * t0;
    if (is_born_full) {
      T const ts = val_sc + mv_sc[si];
      q_sc[i] = val_sc + b0 * ts;
      mv_sc[si] = a0 * ts;
    }
  } else {
    q[i] = val;
    if (is_born_full) q_sc[i] = val_sc;
  }
}

template <typename T>
__device__ __forceinline__ void pml_decay_pt(int is_mpml, const DwPmlSlab& slab,
                                             int ax, int64_t shot, int64_t z,
                                             int64_t y, int64_t x, int64_t ny,
                                             int64_t nx, int64_t j, int64_t c,
                                             T val, const T* a_p, T* m) {
  int64_t const si = dw_slab_i(slab, ax, shot, z, y, x, ny, nx);
  m[si] = (is_mpml ? a_p[j] : a_p[c]) * (val + m[si]);
}

__device__ __forceinline__ int pml_axis_active(
    int is_mpml, int ndim, int half_ax, int64_t z, int64_t y, int64_t x,
    const int64_t pml_lo[3], const int64_t pml_hi[3], const int64_t pml_h_lo[3],
    const int64_t pml_h_hi[3]) {
  if (is_mpml) {
    int const iz =
        (ndim >= 3) && (z < (half_ax == 0 ? pml_h_lo[0] : pml_lo[0]) ||
                        z >= (half_ax == 0 ? pml_h_hi[0] : pml_hi[0]));
    int const iy =
        (ndim >= 2) && (y < (half_ax == 1 ? pml_h_lo[1] : pml_lo[1]) ||
                        y >= (half_ax == 1 ? pml_h_hi[1] : pml_hi[1]));
    int const ix = (x < (half_ax == 2 ? pml_h_lo[2] : pml_lo[2]) ||
                    x >= (half_ax == 2 ? pml_h_hi[2] : pml_hi[2]));
    return iz || iy || ix;
  }
  int64_t const c = dw_pick3_i64(half_ax, z, y, x);
  int64_t const lo =
      dw_pick3_i64(half_ax, pml_h_lo[0], pml_h_lo[1], pml_h_lo[2]);
  int64_t const hi =
      dw_pick3_i64(half_ax, pml_h_hi[0], pml_h_hi[1], pml_h_hi[2]);
  return (c < lo || c >= hi);
}

/* ---- 1. Nodal backward prep --------------------------------------------- */
template <typename T>
__device__ __forceinline__ void nodal_bwd_prep_gpu_impl(
    DwNodalBwdPrepParams<T> P, int64_t y, int64_t z_all) {
  int64_t const x = (int64_t)blockIdx.x * blockDim.x + threadIdx.x + P.x0;
  int64_t const nz_box = P.z1 - P.z0;
  int64_t const shot = (P.n_shots == 1) ? 0 : (z_all / nz_box);
  int64_t const z = (z_all - shot * nz_box) + P.z0;
  if (x >= P.x1 || y >= P.y1 || shot >= P.n_shots) return;

  int64_t const j = (z * P.ny + y) * P.nx + x;
  int64_t const i = shot * P.shot_numel + j;
  T const vs = P.v[P.v_batched ? i : j];
  T const u_bg = P.wfc_bg[i];

  if (P.mode == 0) {
    P.q_bg[i] = vs * vs * P.dt2 * u_bg;
    if (P.do_grad_v && P.grad_v)
      dw_acc_grad(P.grad_v, i, j, P.grad_v_per_shot, P.n_shots,
                  u_bg * P.w_store[i] * P.sr);
  } else if (P.mode == 1) {
    P.q_bg[i] = vs * vs * P.dt2 * u_bg;
    if (P.do_grad_sc && P.grad_sc)
      dw_acc_grad(P.grad_sc, i, j, P.grad_sc_per_shot, P.n_shots,
                  T(2) * vs * P.dt2 * u_bg * P.w_store[i] * P.sr);
  } else {
    T const s_val = P.scatter[P.sc_batched ? i : j];
    T const u_sc = P.wfc_sc[i];
    T const v2dt2 = vs * vs * P.dt2;
    T const two_v_dt2 = T(2) * vs * P.dt2;
    P.q_sc[i] = v2dt2 * u_sc;
    P.q_bg[i] = v2dt2 * u_bg + two_v_dt2 * s_val * u_sc;
    if (P.do_grad_v && P.grad_v) {
      T const wsc_val = P.wsc_store ? P.wsc_store[i] : T(0);
      dw_acc_grad(P.grad_v, i, j, P.grad_v_per_shot, P.n_shots,
                  (two_v_dt2 * (u_bg * P.w_store[i] + u_sc * wsc_val) +
                   T(2) * s_val * P.dt2 * u_sc * P.w_store[i]) *
                      P.sr);
    }
    if (P.do_grad_sc && P.grad_sc)
      dw_acc_grad(P.grad_sc, i, j, P.grad_sc_per_shot, P.n_shots,
                  two_v_dt2 * u_sc * P.w_store[i] * P.sr);
  }
}

/* ---- 2. Acoustic backward preps & psi_all ------------------------------- */
template <typename T>
__device__ __forceinline__ void acoustic_bwd_prep_p_gpu_impl(
    DwAcousticBwdPrepPParams<T> P, int64_t y, int64_t z_all) {
  int64_t const x = (int64_t)blockIdx.x * blockDim.x + threadIdx.x + P.x0;
  int64_t const nz_box = P.z1 - P.z0;
  int64_t const shot = z_all / nz_box;
  int64_t const z = (z_all - shot * nz_box) + P.z0;
  bool const valid = (x < P.x1 && y < P.y1 && shot < P.n_shots);
  bool const need_ar_red =
      (P.mode == 3 && P.ar_is_1d && P.do_gm2 && P.gm2 != nullptr);
  if (!need_ar_red && !valid) return;

  int64_t const j = valid ? ((z * P.ny + y) * P.nx + x) : 0;
  int64_t const i = valid ? (shot * P.shot_numel + j) : 0;
  int64_t const r_lstride = P.n_shots * P.shot_numel;
  T const half_dt = T(0.5) * P.dt;

  if (P.mode == 0 || P.mode == 1) {
    T const p = P.p_adj[i];
    T d_adj;
    dw::phys::dw_phys_acoustic_iso_adj(P.dt, P.m0[P.m0_batched ? i : j], p,
                                       d_adj);
    P.dbar0[i] = d_adj;
    T* const gm = (P.mode == 0) ? (P.do_gm0 ? P.gm0 : nullptr)
                                : (P.do_gm1 ? P.gm1 : nullptr);
    int32_t const gm_ps = (P.mode == 0) ? P.gm0_per_shot : P.gm1_per_shot;
    if (gm && P.st0) {
      T g_k;
      dw::phys::dw_phys_acoustic_iso_grad(P.dt, p, P.st0[i], g_k);
      dw_acc_grad(gm, i, j, gm_ps, P.n_shots, g_k * P.sr);
    }
  } else if (P.mode == 2) {
    T const pbg = P.p_adj[i], psc = P.p2_adj[i];
    T const k = P.m0[P.m0_batched ? i : j];
    T const dk = P.m1[P.m1_batched ? i : j];
    T d_bg, d_sc, d_bg_sc;
    dw::phys::dw_phys_acoustic_iso_adj(P.dt, k, pbg, d_bg);
    dw::phys::dw_phys_acoustic_born_sc_adj(P.dt, k, dk, psc, d_sc, d_bg_sc);
    P.dbar1[i] = d_sc;
    P.dbar0[i] = d_bg + d_bg_sc;
    if (P.do_gm0 && P.gm0 && P.st0 && P.st1)
      dw_acc_grad(P.gm0, i, j, P.gm0_per_shot, P.n_shots,
                  -P.dt * (pbg * P.st0[i] + psc * P.st1[i]) * P.sr);
    if (P.do_gm1 && P.gm1 && P.st0)
      dw_acc_grad(P.gm1, i, j, P.gm1_per_shot, P.n_shots,
                  -P.dt * psc * P.st0[i] * P.sr);
  } else if (P.mode == 3) {
    T const pbar = valid ? P.p_adj[i] : T(0);
    T const div_v =
        (valid && (P.do_gm0 || P.do_gm1) && P.st0) ? P.st0[i] : T(0);
    T beff = valid ? (-P.dt * P.m0[P.m0_batched ? i : j] * pbar) : T(0);
    if (valid && P.do_gm0 && P.gm0)
      dw_acc_grad(P.gm0, i, j, P.gm0_per_shot, P.n_shots,
                  -P.dt * pbar * div_v * P.sr);
#pragma unroll 1
    for (int32_t l = 0; l < P.n_mech; ++l) {
      T gv_l = T(0);
      if (valid) {
        int64_t const ri = (int64_t)l * r_lstride + i;
        T const c2l =
            P.m1[(int64_t)l * (P.m1_batched ? r_lstride : P.shot_numel) +
                 (P.m1_batched ? i : j)];
        T const arl =
            P.ar_is_1d
                ? P.m2[l]
                : P.m2[(int64_t)l * (P.m2_batched ? r_lstride : P.shot_numel) +
                       (P.m2_batched ? i : j)];
        T rbar = P.rmem_adj[ri], c2w = T(0), w_out = T(0);
        dw::phys::dw_phys_gsls_acoustic_step_adj(half_dt, arl, c2l, pbar, rbar,
                                                 c2w, w_out);
        P.rmem_adj[ri] = rbar;
        beff -= c2w;
        if (P.do_gm1 && P.gm1) {
          T* gm1_l =
              P.gm1 + (int64_t)l * (P.gm1_per_shot ? r_lstride : P.shot_numel);
          dw_acc_grad(gm1_l, i, j, P.gm1_per_shot, P.n_shots,
                      -w_out * div_v * P.sr);
        }
        if (P.do_gm2 && P.gm2 && l < DW_MAX_MECH_C && P.r_stores[l]) {
          T const gv = w_out * P.r_stores[l][i] * P.sr;
          if (P.ar_is_1d) {
            gv_l = gv;
          } else {
            T* gm2_l = P.gm2 +
                       (int64_t)l * (P.gm2_per_shot ? r_lstride : P.shot_numel);
            dw_acc_grad(gm2_l, i, j, P.gm2_per_shot, P.n_shots, gv);
          }
        }
      }
      if (need_ar_red && l < DW_MAX_MECH_C && P.r_stores[l]) {
        dw_block_atomic_add_c<DW_LB_STD>(P.gm2 + l, gv_l);
      }
    }
    if (valid) P.dbar0[i] = beff;
  } else {
    T const sv = P.p_adj[i], sh = P.p2_adj[i];
    T const c11 = P.m0[P.m0_batched ? i : j];
    T const c13 = P.m1[P.m1_batched ? i : j];
    T const c33 = P.m2[P.m2_batched ? i : j];
    T dv_adj, dh_adj;
    dw::phys::dw_phys_acoustic_vti_adj(P.dt, c11, c13, c33, sv, sh, dv_adj,
                                       dh_adj);
    P.dbar0[i] = dv_adj;
    P.dbar1[i] = dh_adj;
    if (P.do_gm0 || P.do_gm1 || P.do_gm2) {
      T const e_ax =
          (P.ndim == 3) ? (P.st0 ? P.st0[i] : T(0)) : (P.st1 ? P.st1[i] : T(0));
      T const e_tr =
          (P.ndim == 3)
              ? ((P.st1 ? P.st1[i] : T(0)) + (P.st2 ? P.st2[i] : T(0)))
              : (P.st2 ? P.st2[i] : T(0));
      T g11, g13, g33;
      dw::phys::dw_phys_acoustic_vti_grad(P.dt, sv, sh, e_ax, e_tr, g11, g13,
                                          g33);
      if (P.do_gm0 && P.gm0)
        dw_acc_grad(P.gm0, i, j, P.gm0_per_shot, P.n_shots, g11 * P.sr);
      if (P.do_gm1 && P.gm1)
        dw_acc_grad(P.gm1, i, j, P.gm1_per_shot, P.n_shots, g13 * P.sr);
      if (P.do_gm2 && P.gm2)
        dw_acc_grad(P.gm2, i, j, P.gm2_per_shot, P.n_shots, g33 * P.sr);
    }
  }
}

template <typename T>
__device__ __forceinline__ void acoustic_bwd_prep_v_gpu_impl(
    DwAcousticBwdPrepVParams<T> P, int64_t y, int64_t z_all) {
  int64_t const x = (int64_t)blockIdx.x * blockDim.x + threadIdx.x + P.x0;
  int64_t const nz_box = P.z1 - P.z0;
  int64_t const shot = z_all / nz_box;
  int64_t const z = (z_all - shot * nz_box) + P.z0;
  if (x >= P.x1 || y >= P.y1 || shot >= P.n_shots) return;

  int64_t const j = (z * P.ny + y) * P.nx + x;
  int64_t const i = shot * P.shot_numel + j;
  T const b = P.buoy[P.b_batched ? i : j];

  if (P.mode == 0 || P.mode == 1) {
    T const v = P.v_adj[i];
    T dp_adj;
    dw::phys::dw_phys_staggered_vel_adj(P.s_dt, b, v, dp_adj);
    P.bbar[i] = dp_adj;
    T* const g = (P.mode == 0) ? (P.do_gb ? P.grad_b : nullptr)
                               : (P.do_gdb ? P.grad_db : nullptr);
    int32_t const g_ps = (P.mode == 0) ? P.gb_per_shot : P.gdb_per_shot;
    if (g && P.bst)
      dw_acc_grad(g, i, j, g_ps, P.n_shots, P.s_dt * v * P.bst[i] * P.sr);
  } else {
    T const vbg = P.v_adj[i], vs = P.v_sc_adj[i];
    T const db = P.dbuoy[P.db_batched ? i : j];
    T d_bg, d_sc, d_bg_sc;
    dw::phys::dw_phys_staggered_vel_adj(P.s_dt, b, vbg, d_bg);
    dw::phys::dw_phys_staggered_vel_born_sc_adj(P.s_dt, b, db, vs, d_sc,
                                                d_bg_sc);
    P.bbar_sc[i] = d_sc;
    P.bbar[i] = d_bg + d_bg_sc;
    if (P.do_gb && P.grad_b && P.bst && P.bst_sc)
      dw_acc_grad(P.grad_b, i, j, P.gb_per_shot, P.n_shots,
                  P.s_dt * (vbg * P.bst[i] + vs * P.bst_sc[i]) * P.sr);
    if (P.do_gdb && P.grad_db && P.bst)
      dw_acc_grad(P.grad_db, i, j, P.gdb_per_shot, P.n_shots,
                  P.s_dt * vs * P.bst[i] * P.sr);
  }
}

template <typename T>
__device__ __forceinline__ void acoustic_bwd_psi_gpu_impl(
    DwAcousticBwdPsiParams<T> P, int64_t y, int64_t z_all) {
  int64_t const x = (int64_t)blockIdx.x * blockDim.x + threadIdx.x + P.x0;
  int64_t const nz_box = P.z1 - P.z0;
  int64_t const shot = z_all / nz_box;
  int64_t const z = (z_all - shot * nz_box) + P.z0;
  if (x >= P.x1 || y >= P.y1 || shot >= P.n_shots) return;

  int const in_z = (P.ndim >= 3) && (z < P.pml_z0 || z >= P.pml_z1);
  int const in_y = (P.ndim >= 2) && (y < P.pml_y0 || y >= P.pml_y1);
  int const in_x = (x < P.pml_x0 || x >= P.pml_x1);
  int const active =
      P.is_mpml ? (in_z || in_y || in_x)
                : ((P.axis == 0) ? in_z : ((P.axis == 1) ? in_y : in_x));
  if (!active) return;
  int64_t const j = (z * P.ny + y) * P.nx + x;
  int64_t const i = shot * P.shot_numel + j;
  int64_t const si = dw_slab_i(P.slab, P.axis, shot, z, y, x, P.ny, P.nx);
  int64_t const c = (P.axis == 0) ? z : ((P.axis == 1) ? y : x);
  T const a0 = P.is_mpml ? P.ah[j] : P.ah[c];
  P.psi[si] = a0 * (P.psi[si] + P.bbar[i]);
}

template <typename T>
__device__ __forceinline__ void acoustic_bwd_psi_all_gpu_impl(
    DwAcousticBwdPsiAllParams<T> P) {
  int64_t const sy = P.nx, sz = P.ny * P.nx;
  T const s_dt = P.s_dt;
  int64_t const x = (int64_t)blockIdx.x * blockDim.x + threadIdx.x + P.x0;
  if (x >= P.x1) return;
  int64_t const y_init =
      (P.ndim >= 2) ? ((int64_t)blockIdx.y * blockDim.y + threadIdx.y + P.y0)
                    : 0;
  int64_t const y_step = (P.ndim >= 2) ? ((int64_t)gridDim.y * blockDim.y) : 1;
  int64_t const y_lim = (P.ndim >= 2) ? P.y1 : 1;
  int64_t const z_init = (int64_t)blockIdx.z * blockDim.z + threadIdx.z;
  int64_t const z_step = (int64_t)gridDim.z * blockDim.z;
  int64_t const nz_box = (P.ndim == 3) ? (P.z1 - P.z0) : 1;
  int64_t const z_lim = (P.ndim == 3) ? (nz_box * P.n_shots) : P.n_shots;
  int const in_x_i = (x < P.pml_b_lo[2] || x >= P.pml_b_hi[2]);
  int const in_xh = (x < P.pml_bh_lo[2] || x >= P.pml_bh_hi[2]);

  for (int64_t y = y_init; y < y_lim; y += y_step) {
    int const in_y_i =
        (P.ndim >= 2) && (y < P.pml_b_lo[1] || y >= P.pml_b_hi[1]);
    int const in_yh =
        (P.ndim >= 2) && (y < P.pml_bh_lo[1] || y >= P.pml_bh_hi[1]);
    for (int64_t z_all = z_init; z_all < z_lim; z_all += z_step) {
      int64_t z = 0, shot = 0;
      if (P.ndim == 3) {
        shot = (P.n_shots == 1) ? 0 : (z_all / nz_box);
        z = (z_all - shot * nz_box) + P.z0;
      } else {
        shot = z_all;
      }
      int const in_z_i =
          (P.ndim >= 3) && (z < P.pml_b_lo[0] || z >= P.pml_b_hi[0]);
      int const in_zh =
          (P.ndim >= 3) && (z < P.pml_bh_lo[0] || z >= P.pml_bh_hi[0]);
      if (!in_z_i && !in_y_i && !in_x_i && !in_zh && !in_yh && !in_xh) continue;

      int64_t const j = z * sz + y * sy + x;
      int64_t const i = shot * P.shot_numel + j;

      if (x < P.x1_h && (P.is_mpml ? (in_z_i || in_y_i || in_xh) : in_xh)) {
        int64_t const si = dw_slab_i(P.slab, 2, shot, z, y, x, P.ny, P.nx);
        T const a0 = P.is_mpml ? P.ah[2][j] : P.ah[2][x];
        T const bb = s_dt * P.buoy[2][((P.b_batched_mask >> 2) & 1u) ? i : j] *
                     P.v_adj[2][i];
        P.psi[2][si] = a0 * (P.psi[2][si] + bb);
      }
      if (P.ndim >= 2 && y < P.y1_h &&
          (P.is_mpml ? (in_z_i || in_yh || in_x_i) : in_yh)) {
        int64_t const si = dw_slab_i(P.slab, 1, shot, z, y, x, P.ny, P.nx);
        T const a0 = P.is_mpml ? P.ah[1][j] : P.ah[1][y];
        T const bb = s_dt * P.buoy[1][((P.b_batched_mask >> 1) & 1u) ? i : j] *
                     P.v_adj[1][i];
        P.psi[1][si] = a0 * (P.psi[1][si] + bb);
      }
      if (P.ndim >= 3 && z < P.z1_h &&
          (P.is_mpml ? (in_zh || in_y_i || in_x_i) : in_zh)) {
        int64_t const si = dw_slab_i(P.slab, 0, shot, z, y, x, P.ny, P.nx);
        T const a0 = P.is_mpml ? P.ah[0][j] : P.ah[0][z];
        T const bb =
            s_dt * P.buoy[0][(P.b_batched_mask & 1u) ? i : j] * P.v_adj[0][i];
        P.psi[0][si] = a0 * (P.psi[0][si] + bb);
      }
    }
  }
}

/* ---- 3. Elastic backward preps (generic + fused 2D/3D) ------------------ */

/* Shared 1-channel GSLS viscoelastic adjoint loop (used for bulk r_k and shear
 * r_p across both generic and fused 3D backward prep kernels). */
template <typename T>
__device__ __forceinline__ T gsls_bwd_1ch_gpu(
    bool active, int32_t n_mech, int32_t ar_is_1d, int64_t shot_numel,
    int64_t r_lstride, int64_t n_shots, int64_t i, int64_t j, T half_dt, T sr,
    T s_adj, T strain_st, T* __restrict__ r_mem, const T* __restrict__ m_c2,
    const T* __restrict__ m_ar, int c2_bat, int ar_bat, int do_gc2, int do_gar,
    int gc2_ps, int gar_ps, T* __restrict__ g_c2, T* __restrict__ g_ar,
    const T* const r_st[DW_MAX_MECH_C]) {
  T c2_sum = T(0);
  bool const do_gar_1d = (ar_is_1d != 0) && (do_gar != 0);
#pragma unroll 1
  for (int32_t l = 0; l < n_mech; ++l) {
    const T* const rsl =
        (do_gar && l < DW_MAX_MECH_C) ? dw_pick8_ptr(l, r_st) : nullptr;
    T gv_l = T(0);
    if (active) {
      int64_t const ri = (int64_t)l * r_lstride + i;
      T const c2l = m_c2[(int64_t)l * (c2_bat ? r_lstride : shot_numel) +
                         (c2_bat ? i : j)];
      T const arl = ar_is_1d
                        ? m_ar[l]
                        : m_ar[(int64_t)l * (ar_bat ? r_lstride : shot_numel) +
                               (ar_bat ? i : j)];
      T rb = r_mem[ri], w_out = T(0);
      dw::phys::dw_phys_gsls_elastic_step_adj(half_dt, arl, c2l, s_adj, rb,
                                              c2_sum, w_out);
      r_mem[ri] = rb;
      if (do_gc2) {
        T* dst = g_c2 + (int64_t)l * (gc2_ps ? r_lstride : shot_numel);
        dw_acc_grad(dst, i, j, gc2_ps, n_shots, -strain_st * w_out * sr);
      }
      if (rsl) {
        T const gv = rsl[i] * w_out * sr;
        if (ar_is_1d) {
          gv_l = gv;
        } else {
          T* dst = g_ar + (int64_t)l * (gar_ps ? r_lstride : shot_numel);
          dw_acc_grad(dst, i, j, gar_ps, n_shots, gv);
        }
      }
    }
    if (do_gar_1d && rsl) dw_block_atomic_add_c<DW_LB_HEAVY>(g_ar + l, gv_l);
  }
  return c2_sum;
}

/* Shared 2-channel deviatoric GSLS viscoelastic adjoint loop (r_d1, r_d2). */
template <typename T>
__device__ __forceinline__ void gsls_bwd_2ch_gpu(
    bool active, int32_t n_mech, int32_t ar_is_1d, int64_t shot_numel,
    int64_t r_lstride, int64_t n_shots, int64_t i, int64_t j, T half_dt, T sr,
    T s1_eff, T s2_eff, T e1, T e2, T* __restrict__ r_d1, T* __restrict__ r_d2,
    const T* __restrict__ m_c2, const T* __restrict__ m_ar, int c2_bat,
    int ar_bat, int do_gc2, int do_gar, int gc2_ps, int gar_ps,
    T* __restrict__ g_c2, T* __restrict__ g_ar,
    const T* const r_st1[DW_MAX_MECH_C], const T* const r_st2[DW_MAX_MECH_C],
    T& c2_e1, T& c2_e2) {
  c2_e1 = T(0);
  c2_e2 = T(0);
  bool const do_gar_1d = (ar_is_1d != 0) && (do_gar != 0);
#pragma unroll 1
  for (int32_t l = 0; l < n_mech; ++l) {
    const T* const rs1 =
        (do_gar && l < DW_MAX_MECH_C) ? dw_pick8_ptr(l, r_st1) : nullptr;
    const T* const rs2 =
        (do_gar && l < DW_MAX_MECH_C) ? dw_pick8_ptr(l, r_st2) : nullptr;
    T gv_s = T(0);
    if (active) {
      int64_t const ri = (int64_t)l * r_lstride + i;
      T const c2l = m_c2[(int64_t)l * (c2_bat ? r_lstride : shot_numel) +
                         (c2_bat ? i : j)];
      T const arl = ar_is_1d
                        ? m_ar[l]
                        : m_ar[(int64_t)l * (ar_bat ? r_lstride : shot_numel) +
                               (ar_bat ? i : j)];
      T rb1 = r_d1[ri], rb2 = r_d2[ri], w1 = T(0), w2 = T(0);
      dw::phys::dw_phys_gsls_elastic_step_adj(half_dt, arl, c2l, s1_eff, rb1,
                                              c2_e1, w1);
      dw::phys::dw_phys_gsls_elastic_step_adj(half_dt, arl, c2l, s2_eff, rb2,
                                              c2_e2, w2);
      r_d1[ri] = rb1;
      r_d2[ri] = rb2;
      if (do_gc2) {
        T* dst = g_c2 + (int64_t)l * (gc2_ps ? r_lstride : shot_numel);
        dw_acc_grad(dst, i, j, gc2_ps, n_shots, -(e1 * w1 + e2 * w2) * sr);
      }
      if (rs1 && rs2) {
        T const gv = (rs1[i] * w1 + rs2[i] * w2) * sr;
        if (ar_is_1d) {
          gv_s = gv;
        } else {
          T* dst = g_ar + (int64_t)l * (gar_ps ? r_lstride : shot_numel);
          dw_acc_grad(dst, i, j, gar_ps, n_shots, gv);
        }
      }
    }
    if (do_gar_1d && rs1 && rs2)
      dw_block_atomic_add_c<DW_LB_HEAVY>(g_ar + l, gv_s);
  }
}

template <typename T>
__device__ __forceinline__ void elastic_bwd_prep_norm_gpu_impl(
    DwElasticBwdPrepNormParams<T> P, int64_t y, int64_t z_all) {
  int64_t const x = (int64_t)blockIdx.x * blockDim.x + threadIdx.x + P.x0;
  int64_t const nz_box = P.z1 - P.z0;
  int64_t const shot = z_all / nz_box;
  int64_t const z = (z_all - shot * nz_box) + P.z0;
  bool const valid = (x < P.x1 && y < P.y1 && shot < P.n_shots);
  uint32_t const mb = P.m_batched_mask, gps = P.gm_per_shot_mask,
                 ga = P.gm_active_mask;
  bool const do_gark_1d =
      (P.mode == 5 && P.ar_is_1d && ((ga >> 2) & 1u) && P.gm[2] != nullptr);
  bool const do_gars_1d =
      (P.mode == 5 && P.ar_is_1d && ((ga >> 5) & 1u) && P.gm[5] != nullptr);
  bool const need_ar_red = do_gark_1d || do_gars_1d;
  if (!need_ar_red && !valid) return;

  int64_t const j = valid ? ((z * P.ny + y) * P.nx + x) : 0;
  int64_t const i = valid ? (shot * P.shot_numel + j) : 0;
  int64_t const r_lstride = P.n_shots * P.shot_numel;
  T const dt = P.dt, half_dt = T(0.5) * dt, sr = P.sr;
  T const one_third = T(1.0 / 3.0);

  T const szz = (valid && P.ndim >= 3) ? P.s[0][i] : T(0);
  T const syy = (valid && P.ndim >= 2) ? P.s[1][i] : T(0);
  T const sxx = valid ? P.s[2][i] : T(0);
  T db0 = T(0), db1 = T(0), db2 = T(0);
  T db0_sc = T(0), db1_sc = T(0), db2_sc = T(0);

  if (P.mode == 0 || P.mode == 1) {
    T const lam = P.m[0][(mb & 1u) ? i : j];
    T const mu = P.m[1][((mb >> 1) & 1u) ? i : j];
    if (P.ndim == 3)
      dw::phys::dw_phys_elastic_iso_norm_3d_adj(dt, lam, mu, szz, syy, sxx, db0,
                                                db1, db2);
    else if (P.ndim == 2)
      dw::phys::dw_phys_elastic_iso_norm_2d_adj(dt, lam, mu, syy, sxx, db1,
                                                db2);
    else
      dw::phys::dw_phys_elastic_iso_norm_1d_adj(dt, lam, mu, sxx, db2);
    int const g0 = (P.mode == 0) ? 0 : 2;
    int const g1 = (P.mode == 0) ? 1 : 3;
    if (((ga >> g0) & 1u) || ((ga >> g1) & 1u)) {
      T const ez = (P.ndim >= 3 && P.st[0]) ? P.st[0][i] : T(0);
      T const ey = (P.ndim >= 2 && P.st[1]) ? P.st[1][i] : T(0);
      T const ex = P.st[2] ? P.st[2][i] : T(0);
      T glam, gmu;
      dw::phys::dw_phys_elastic_iso_norm_3d_grad(dt, szz, syy, sxx, ez, ey, ex,
                                                 glam, gmu);
      if (((ga >> g0) & 1u) && P.gm[g0])
        dw_acc_grad(P.gm[g0], i, j, (int32_t)((gps >> g0) & 1u), P.n_shots,
                    glam * sr);
      if (((ga >> g1) & 1u) && P.gm[g1])
        dw_acc_grad(P.gm[g1], i, j, (int32_t)((gps >> g1) & 1u), P.n_shots,
                    gmu * sr);
    }
  } else if (P.mode == 2) {
    T const lam = P.m[0][(mb & 1u) ? i : j],
            mu = P.m[1][((mb >> 1) & 1u) ? i : j];
    T const dlam = P.m[2][((mb >> 2) & 1u) ? i : j],
            dmu = P.m[3][((mb >> 3) & 1u) ? i : j];
    T const szz_s = (P.ndim >= 3) ? P.s_sc[0][i] : T(0);
    T const syy_s = (P.ndim >= 2) ? P.s_sc[1][i] : T(0);
    T const sxx_s = P.s_sc[2][i];
    T b0, b1, b2, c0, c1, c2;
    dw::phys::dw_phys_elastic_iso_norm_3d_adj(dt, lam, mu, szz, syy, sxx, b0,
                                              b1, b2);
    dw::phys::dw_phys_elastic_born_norm_3d_adj(dt, lam, mu, dlam, dmu, szz_s,
                                               syy_s, sxx_s, db0_sc, db1_sc,
                                               db2_sc, c0, c1, c2);
    db0 = b0 + c0;
    db1 = b1 + c1;
    db2 = b2 + c2;
    if (ga & 15u) {
      T const eb0 = (P.ndim >= 3 && P.st[0]) ? P.st[0][i] : T(0);
      T const eb1 = (P.ndim >= 2 && P.st[1]) ? P.st[1][i] : T(0);
      T const eb2 = P.st[2] ? P.st[2][i] : T(0);
      T const es0 = (P.ndim >= 3 && P.st_sc[0]) ? P.st_sc[0][i] : T(0);
      T const es1 = (P.ndim >= 2 && P.st_sc[1]) ? P.st_sc[1][i] : T(0);
      T const es2 = P.st_sc[2] ? P.st_sc[2][i] : T(0);
      T const sbg_sum = szz + syy + sxx, ssc_sum = szz_s + syy_s + sxx_s;
      T const ebg_sum = eb0 + eb1 + eb2, esc_sum = es0 + es1 + es2;
      if ((ga & 1u) && P.gm[0])
        dw_acc_grad(P.gm[0], i, j, (int32_t)(gps & 1u), P.n_shots,
                    dt * (sbg_sum * ebg_sum + ssc_sum * esc_sum) * sr);
      if (((ga >> 1) & 1u) && P.gm[1])
        dw_acc_grad(P.gm[1], i, j, (int32_t)((gps >> 1) & 1u), P.n_shots,
                    T(2) * dt *
                        (szz * eb0 + syy * eb1 + sxx * eb2 + szz_s * es0 +
                         syy_s * es1 + sxx_s * es2) *
                        sr);
      if (((ga >> 2) & 1u) && P.gm[2])
        dw_acc_grad(P.gm[2], i, j, (int32_t)((gps >> 2) & 1u), P.n_shots,
                    dt * ssc_sum * ebg_sum * sr);
      if (((ga >> 3) & 1u) && P.gm[3])
        dw_acc_grad(P.gm[3], i, j, (int32_t)((gps >> 3) & 1u), P.n_shots,
                    T(2) * dt * (szz_s * eb0 + syy_s * eb1 + sxx_s * eb2) * sr);
    }
  } else if (P.mode == 3) {
    if (P.ndim == 3) {
      db0 = dt * (P.m[0][((mb >> 0) & 1u) ? i : j] * szz +
                  P.m[3][((mb >> 3) & 1u) ? i : j] * syy +
                  P.m[6][((mb >> 6) & 1u) ? i : j] * sxx);
      db1 = dt * (P.m[1][((mb >> 1) & 1u) ? i : j] * szz +
                  P.m[4][((mb >> 4) & 1u) ? i : j] * syy +
                  P.m[7][((mb >> 7) & 1u) ? i : j] * sxx);
      db2 = dt * (P.m[2][((mb >> 2) & 1u) ? i : j] * szz +
                  P.m[5][((mb >> 5) & 1u) ? i : j] * syy +
                  P.m[8][((mb >> 8) & 1u) ? i : j] * sxx);
      if (ga) {
        T const s_arr[3] = {szz, syy, sxx};
        T const e_arr[3] = {P.st[0] ? P.st[0][i] : T(0),
                            P.st[1] ? P.st[1][i] : T(0),
                            P.st[2] ? P.st[2][i] : T(0)};
#pragma unroll
        for (int r = 0; r < 3; ++r) {
#pragma unroll
          for (int c = 0; c < 3; ++c) {
            int const k = 3 * r + c;
            if (((ga >> k) & 1u) && P.gm[k])
              dw_acc_grad(P.gm[k], i, j, (int32_t)((gps >> k) & 1u), P.n_shots,
                          dt * s_arr[r] * e_arr[c] * sr);
          }
        }
      }
    } else {
      db1 = dt * (P.m[4][((mb >> 4) & 1u) ? i : j] * syy +
                  P.m[7][((mb >> 7) & 1u) ? i : j] * sxx);
      db2 = dt * (P.m[5][((mb >> 5) & 1u) ? i : j] * syy +
                  P.m[8][((mb >> 8) & 1u) ? i : j] * sxx);
      if (ga) {
        T const s_arr[2] = {syy, sxx};
        T const e_arr[2] = {P.st[1] ? P.st[1][i] : T(0),
                            P.st[2] ? P.st[2][i] : T(0)};
#pragma unroll
        for (int r = 0; r < 2; ++r) {
#pragma unroll
          for (int c = 0; c < 2; ++c) {
            int const k = 3 * (r + 1) + (c + 1);
            if (((ga >> k) & 1u) && P.gm[k])
              dw_acc_grad(P.gm[k], i, j, (int32_t)((gps >> k) & 1u), P.n_shots,
                          dt * s_arr[r] * e_arr[c] * sr);
          }
        }
      }
    }
  } else if (P.mode == 4) {
    T const c11 = P.m[0][(mb & 1u) ? i : j],
            c13 = P.m[2][((mb >> 2) & 1u) ? i : j],
            c33 = P.m[3][((mb >> 3) & 1u) ? i : j];
    if (P.ndim == 3) {
      T const c12 = P.m[1][((mb >> 1) & 1u) ? i : j];
      dw::phys::dw_phys_elastic_vti_norm_3d_adj(dt, c11, c12, c13, c33, szz,
                                                syy, sxx, db0, db1, db2);
      if (ga & 15u) {
        T const ez = P.st[0] ? P.st[0][i] : T(0),
                ey = P.st[1] ? P.st[1][i] : T(0),
                ex = P.st[2] ? P.st[2][i] : T(0);
        T v11, v12, v13, v33;
        dw::phys::dw_phys_elastic_vti_norm_3d_grad(dt, szz, syy, sxx, ez, ey,
                                                   ex, v11, v12, v13, v33);
        if ((ga & 1u) && P.gm[0])
          dw_acc_grad(P.gm[0], i, j, (int32_t)((gps >> 0) & 1u), P.n_shots,
                      v11 * sr);
        if ((ga & 2u) && P.gm[1])
          dw_acc_grad(P.gm[1], i, j, (int32_t)((gps >> 1) & 1u), P.n_shots,
                      v12 * sr);
        if ((ga & 4u) && P.gm[2])
          dw_acc_grad(P.gm[2], i, j, (int32_t)((gps >> 2) & 1u), P.n_shots,
                      v13 * sr);
        if ((ga & 8u) && P.gm[3])
          dw_acc_grad(P.gm[3], i, j, (int32_t)((gps >> 3) & 1u), P.n_shots,
                      v33 * sr);
      }
    } else {
      dw::phys::dw_phys_elastic_vti_norm_2d_adj(dt, c11, c13, c33, syy, sxx,
                                                db1, db2);
      if (ga & 15u) {
        T const ey = P.st[1] ? P.st[1][i] : T(0),
                ex = P.st[2] ? P.st[2][i] : T(0);
        T v11, v13, v33;
        dw::phys::dw_phys_elastic_vti_norm_2d_grad(dt, syy, sxx, ey, ex, v11,
                                                   v13, v33);
        if ((ga & 1u) && P.gm[0])
          dw_acc_grad(P.gm[0], i, j, (int32_t)((gps >> 0) & 1u), P.n_shots,
                      v11 * sr);
        if ((ga & 4u) && P.gm[2])
          dw_acc_grad(P.gm[2], i, j, (int32_t)((gps >> 2) & 1u), P.n_shots,
                      v13 * sr);
        if ((ga & 8u) && P.gm[3])
          dw_acc_grad(P.gm[3], i, j, (int32_t)((gps >> 3) & 1u), P.n_shots,
                      v33 * sr);
      }
    }
  } else {
    T const m1_k = valid ? P.m[0][(mb & 1u) ? i : j] : T(0);
    T const m1_2mu = valid ? P.m[3][((mb >> 3) & 1u) ? i : j] : T(0);
    T const gs_sum = (P.ndim == 3) ? (szz + syy + sxx) : (syy + sxx);
    T const ez = (valid && P.ndim == 3 && P.st[0]) ? P.st[0][i] : T(0);
    T const ey = (valid && P.st[1]) ? P.st[1][i] : T(0);
    T const ex = (valid && P.st[2]) ? P.st[2][i] : T(0);
    T const theta = (P.ndim == 3) ? (ez + ey + ex) : (ey + ex);
    if (valid && (ga & 1u) && P.gm[0])
      dw_acc_grad(P.gm[0], i, j, (int32_t)(gps & 1u), P.n_shots,
                  dt * gs_sum * theta * sr);

    T const c2_sum_k = gsls_bwd_1ch_gpu(
        valid, P.n_mech, P.ar_is_1d, P.shot_numel, r_lstride, P.n_shots, i, j,
        half_dt, sr, gs_sum, theta, P.r_k, P.m[1], P.m[2],
        (int)((mb >> 1) & 1u), (int)((mb >> 2) & 1u),
        (int)((ga >> 1) & 1u) && (P.gm[1] != nullptr),
        (int)((ga >> 2) & 1u) && (P.gm[2] != nullptr), (int)((gps >> 1) & 1u),
        (int)((gps >> 2) & 1u), P.gm[1], P.gm[2], P.r_st_k);
    T const d_theta = dt * m1_k * gs_sum - c2_sum_k;

    T const e1 = (P.ndim == 3 ? ez : ey) - one_third * theta;
    T const e2 = (P.ndim == 3 ? ey : ex) - one_third * theta;
    T const s1_eff = (P.ndim == 3) ? (szz - sxx) : syy;
    T const s2_eff = (P.ndim == 3) ? (syy - sxx) : sxx;
    if (valid && ((ga >> 3) & 1u) && P.gm[3])
      dw_acc_grad(P.gm[3], i, j, (int32_t)((gps >> 3) & 1u), P.n_shots,
                  dt * (s1_eff * e1 + s2_eff * e2) * sr);
    T c2_e1 = T(0), c2_e2 = T(0);
    gsls_bwd_2ch_gpu(valid, P.n_mech, P.ar_is_1d, P.shot_numel, r_lstride,
                     P.n_shots, i, j, half_dt, sr, s1_eff, s2_eff, e1, e2,
                     P.r_d1, P.r_d2, P.m[4], P.m[5], (int)((mb >> 4) & 1u),
                     (int)((mb >> 5) & 1u),
                     (int)((ga >> 4) & 1u) && (P.gm[4] != nullptr),
                     (int)((ga >> 5) & 1u) && (P.gm[5] != nullptr),
                     (int)((gps >> 4) & 1u), (int)((gps >> 5) & 1u), P.gm[4],
                     P.gm[5], P.r_st_d1, P.r_st_d2, c2_e1, c2_e2);
    if (!valid) return;
    T const de1 = dt * m1_2mu * s1_eff - c2_e1,
            de2 = dt * m1_2mu * s2_eff - c2_e2;
    T const base = d_theta - one_third * (de1 + de2);
    if (P.ndim == 3) {
      db0 = base + de1;
      db1 = base + de2;
      db2 = base;
    } else {
      db1 = base + de1;
      db2 = base + de2;
    }
  }

  int const in_z = (P.ndim >= 3) && (z < P.pml_lo[0] || z >= P.pml_hi[0]);
  int const in_y = (P.ndim >= 2) && (y < P.pml_lo[1] || y >= P.pml_hi[1]);
  int const in_x = (x < P.pml_lo[2] || x >= P.pml_hi[2]);
  int const in_any = in_z || in_y || in_x;
  int const is_bf = (P.mode == 2);

  if (P.ndim >= 3)
    pml_combine_pt(P.is_mpml ? in_any : in_z, P.is_mpml, is_bf, P.slab, 0, shot,
                   z, y, x, P.ny, P.nx, j, i, z, db0, db0_sc, P.a[0], P.b[0],
                   P.mv[0], P.q[0], P.mv_sc[0], P.q_sc[0]);
  if (P.ndim >= 2)
    pml_combine_pt(P.is_mpml ? in_any : in_y, P.is_mpml, is_bf, P.slab, 1, shot,
                   z, y, x, P.ny, P.nx, j, i, y, db1, db1_sc, P.a[1], P.b[1],
                   P.mv[1], P.q[1], P.mv_sc[1], P.q_sc[1]);
  pml_combine_pt(P.is_mpml ? in_any : in_x, P.is_mpml, is_bf, P.slab, 2, shot,
                 z, y, x, P.ny, P.nx, j, i, x, db2, db2_sc, P.a[2], P.b[2],
                 P.mv[2], P.q[2], P.mv_sc[2], P.q_sc[2]);
}

template <typename T>
__device__ __forceinline__ void elastic_bwd_prep_shear_gpu_impl(
    DwElasticBwdPrepShearParams<T> P, int64_t y, int64_t z_all) {
  int64_t const x = (int64_t)blockIdx.x * blockDim.x + threadIdx.x + P.x0;
  int64_t const nz_box = P.z1 - P.z0;
  int64_t const shot = z_all / nz_box;
  int64_t const z = (z_all - shot * nz_box) + P.z0;
  bool const valid = (x < P.x1 && y < P.y1 && shot < P.n_shots);
  uint32_t const mb = P.m_batched_mask, gps = P.gm_per_shot_mask,
                 ga = P.gm_active_mask;
  bool const do_gar_1d =
      (P.mode == 3 && P.ar_is_1d && ((ga >> 2) & 1u) && P.gm[2] != nullptr);
  if (!do_gar_1d && !valid) return;

  int64_t const j = valid ? ((z * P.ny + y) * P.nx + x) : 0;
  int64_t const i = valid ? (shot * P.shot_numel + j) : 0;
  int64_t const c1 = dw_pick3_i64(P.d1, z, y, x);
  int64_t const c2 = dw_pick3_i64(P.d2, z, y, x);
  bool const in_act = valid && (c1 < P.act_hi1 && c2 < P.act_hi2);
  if (valid && !in_act) {
    P.q12[i] = T(0);
    P.q21[i] = T(0);
    if (P.mode == 2) {
      P.q12_sc[i] = T(0);
      P.q21_sc[i] = T(0);
    }
    if (!do_gar_1d) return;
  }

  int64_t const r_lstride = P.n_shots * P.shot_numel;
  T const dt = P.dt, half_dt = T(0.5) * dt, sr = P.sr;
  T sb = T(0), sb_sc = T(0);

  if (P.mode == 0 || P.mode == 1) {
    T const mu = P.m[0][(mb & 1u) ? i : j];
    T const sv = P.s[i];
    dw::phys::dw_phys_elastic_shear_adj(dt, mu, sv, sb);
    if (P.mode == 0 && (ga & 1u) && P.gm[0] && P.st)
      dw_acc_grad(P.gm[0], i, j, (int32_t)(gps & 1u), P.n_shots,
                  dt * sv * P.st[i] * sr);
    else if (P.mode == 1 && ((ga >> 1) & 1u) && P.gm[1] && P.st)
      dw_acc_grad(P.gm[1], i, j, (int32_t)((gps >> 1) & 1u), P.n_shots,
                  dt * sv * P.st[i] * sr);
  } else if (P.mode == 2) {
    T const mu = P.m[0][(mb & 1u) ? i : j];
    T const dmu = P.m[1][((mb >> 1) & 1u) ? i : j];
    T const sbg = P.s[i], ssc = P.s_sc[i];
    T eb0, eb1;
    dw::phys::dw_phys_elastic_shear_adj(dt, mu, sbg, eb0);
    dw::phys::dw_phys_elastic_shear_born_sc_adj(dt, mu, dmu, ssc, sb_sc, eb1);
    sb = eb0 + eb1;
    if ((ga & 1u) && P.gm[0] && P.st && P.st_sc)
      dw_acc_grad(P.gm[0], i, j, (int32_t)(gps & 1u), P.n_shots,
                  dt * (sbg * P.st[i] + ssc * P.st_sc[i]) * sr);
    if (((ga >> 1) & 1u) && P.gm[1] && P.st)
      dw_acc_grad(P.gm[1], i, j, (int32_t)((gps >> 1) & 1u), P.n_shots,
                  dt * ssc * P.st[i] * sr);
  } else {
    T const m1 = in_act ? P.m[0][(mb & 1u) ? i : j] : T(0);
    T const sv = in_act ? P.s[i] : T(0);
    T const s_st = (in_act && P.st) ? P.st[i] : T(0);
    if (in_act && (ga & 1u) && P.gm[0])
      dw_acc_grad(P.gm[0], i, j, (int32_t)(gps & 1u), P.n_shots,
                  dt * sv * s_st * sr);
    T const c2_sum = gsls_bwd_1ch_gpu(
        in_act, P.n_mech, P.ar_is_1d, P.shot_numel, r_lstride, P.n_shots, i, j,
        half_dt, sr, sv, s_st, P.r_p, P.m[1], P.m[2], (int)((mb >> 1) & 1u),
        (int)((mb >> 2) & 1u), (int)((ga >> 1) & 1u) && (P.gm[1] != nullptr),
        (int)((ga >> 2) & 1u) && (P.gm[2] != nullptr), (int)((gps >> 1) & 1u),
        (int)((gps >> 2) & 1u), P.gm[1], P.gm[2], P.r_st);
    if (!in_act) return;
    sb = dt * m1 * sv - c2_sum;
  }

  int const p12 = pml_axis_active(P.is_mpml, P.ndim, P.d2, z, y, x, P.pml_lo,
                                  P.pml_hi, P.pml_h_lo, P.pml_h_hi);
  int const p21 = pml_axis_active(P.is_mpml, P.ndim, P.d1, z, y, x, P.pml_lo,
                                  P.pml_hi, P.pml_h_lo, P.pml_h_hi);
  int const is_bf = (P.mode == 2);
  pml_combine_pt(p12, P.is_mpml, is_bf, P.slab, P.d2, shot, z, y, x, P.ny, P.nx,
                 j, i, c2, sb, sb_sc, P.ah2, P.bh2, P.mv12, P.q12, P.mv12_sc,
                 P.q12_sc);
  pml_combine_pt(p21, P.is_mpml, is_bf, P.slab, P.d1, shot, z, y, x, P.ny, P.nx,
                 j, i, c1, sb, sb_sc, P.ah1, P.bh1, P.mv21, P.q21, P.mv21_sc,
                 P.q21_sc);
}

template <typename T>
__device__ __forceinline__ void elastic_bwd_prep_v_gpu_impl(
    DwElasticBwdPrepVParams<T> P, int64_t y, int64_t z_all) {
  int64_t const x = (int64_t)blockIdx.x * blockDim.x + threadIdx.x + P.x0;
  int64_t const nz_box = P.z1 - P.z0;
  int64_t const shot = z_all / nz_box;
  int64_t const z = (z_all - shot * nz_box) + P.z0;
  if (x >= P.x1 || y >= P.y1 || shot >= P.n_shots) return;

  int64_t const j = (z * P.ny + y) * P.nx + x;
  int64_t const i = shot * P.shot_numel + j;
  int64_t const c_ax = dw_pick3_i64(P.axis, z, y, x);
  if (c_ax >= P.act_hi_ax) {
    P.p_n[i] = T(0);
    if (P.n_sh >= 1) P.p_s0[i] = T(0);
    if (P.n_sh >= 2) P.p_s1[i] = T(0);
    if (P.mode == 2) {
      P.p_n_sc[i] = T(0);
      if (P.n_sh >= 1) P.p_s0_sc[i] = T(0);
      if (P.n_sh >= 2) P.p_s1_sc[i] = T(0);
    }
    return;
  }

  T const buoy = P.buoy[P.b_batched ? i : j];
  T bb = T(0), bb_sc = T(0);
  if (P.mode == 0 || P.mode == 1) {
    T const va = P.v[i];
    dw::phys::dw_phys_elastic_vel_adj(P.dt, buoy, va, bb);
    T* const g = (P.mode == 0) ? (P.do_gb ? P.gb : nullptr)
                               : (P.do_gdb ? P.gdb : nullptr);
    int32_t const g_ps = (P.mode == 0) ? P.gb_per_shot : P.gdb_per_shot;
    if (g && P.wst)
      dw_acc_grad(g, i, j, g_ps, P.n_shots, P.dt * va * P.wst[i] * P.sr);
  } else {
    T const vbg = P.v[i], vsc = P.v_sc[i];
    T const dbuoy = P.dbuoy[P.db_batched ? i : j];
    T w0, w1;
    dw::phys::dw_phys_elastic_vel_adj(P.dt, buoy, vbg, w0);
    dw::phys::dw_phys_elastic_vel_born_sc_adj(P.dt, buoy, dbuoy, vsc, bb_sc,
                                              w1);
    bb = w0 + w1;
    if (P.do_gb && P.gb && P.wst && P.wst_sc)
      dw_acc_grad(P.gb, i, j, P.gb_per_shot, P.n_shots,
                  P.dt * (vbg * P.wst[i] + vsc * P.wst_sc[i]) * P.sr);
    if (P.do_gdb && P.gdb && P.wst)
      dw_acc_grad(P.gdb, i, j, P.gdb_per_shot, P.n_shots,
                  P.dt * vsc * P.wst[i] * P.sr);
  }

  int const is_bf = (P.mode == 2);
  int const pn = pml_axis_active(P.is_mpml, P.ndim, P.axis, z, y, x, P.pml_lo,
                                 P.pml_hi, P.pml_h_lo, P.pml_h_hi);
  pml_combine_pt(pn, P.is_mpml, is_bf, P.slab, P.axis, shot, z, y, x, P.ny,
                 P.nx, j, i, c_ax, bb, bb_sc, P.ah_ax, P.bh_ax, P.ms_n, P.p_n,
                 P.ms_n_sc, P.p_n_sc);

  int const in_any_int =
      ((P.ndim >= 3) && (z < P.pml_lo[0] || z >= P.pml_hi[0])) ||
      ((P.ndim >= 2) && (y < P.pml_lo[1] || y >= P.pml_hi[1])) ||
      (x < P.pml_lo[2] || x >= P.pml_hi[2]);
  if (P.n_sh >= 1) {
    int64_t const c0 = dw_pick3_i64(P.o0, z, y, x);
    int64_t const p0_lo =
        dw_pick3_i64(P.o0, P.pml_lo[0], P.pml_lo[1], P.pml_lo[2]);
    int64_t const p0_hi =
        dw_pick3_i64(P.o0, P.pml_hi[0], P.pml_hi[1], P.pml_hi[2]);
    pml_combine_pt(P.is_mpml ? in_any_int : (c0 < p0_lo || c0 >= p0_hi),
                   P.is_mpml, is_bf, P.slab, P.o0, shot, z, y, x, P.ny, P.nx, j,
                   i, c0, bb, bb_sc, P.a_o0, P.b_o0, P.ms_s0, P.p_s0,
                   P.ms_s0_sc, P.p_s0_sc);
  }
  if (P.n_sh >= 2) {
    int64_t const c1 = dw_pick3_i64(P.o1, z, y, x);
    int64_t const p1_lo =
        dw_pick3_i64(P.o1, P.pml_lo[0], P.pml_lo[1], P.pml_lo[2]);
    int64_t const p1_hi =
        dw_pick3_i64(P.o1, P.pml_hi[0], P.pml_hi[1], P.pml_hi[2]);
    pml_combine_pt(P.is_mpml ? in_any_int : (c1 < p1_lo || c1 >= p1_hi),
                   P.is_mpml, is_bf, P.slab, P.o1, shot, z, y, x, P.ny, P.nx, j,
                   i, c1, bb, bb_sc, P.a_o1, P.b_o1, P.ms_s1, P.p_s1,
                   P.ms_s1_sc, P.p_s1_sc);
  }
}

/* ---- 4. Fused 2D/3D Elastic Prep & PML Updates (moved out of a{2,4,6,8}) */
template <typename T, bool Only2D>
__device__ __forceinline__ void elastic_bwd_prep_s_fused_gpu_impl(
    DwElasticBwdV3DFusedParams<T> P) {
  int64_t const sy = P.nx, sz = P.ny * P.nx;
  T const dt = P.dt, sr = P.sr;
  uint32_t const mb = P.m_batched_mask, ga = P.gm_active_mask,
                 gps = P.gm_per_shot_mask;
  int64_t const x = (int64_t)blockIdx.x * blockDim.x + threadIdx.x + P.x0;
  if (x >= P.x1) return;
  int64_t const y_init = (int64_t)blockIdx.y * blockDim.y + threadIdx.y + P.y0;
  int64_t const y_step = (int64_t)gridDim.y * blockDim.y;
  int64_t const z_init = (int64_t)blockIdx.z * blockDim.z + threadIdx.z;
  int64_t const z_step = (int64_t)gridDim.z * blockDim.z;
  int64_t const nz_box = Only2D ? 1 : (P.z1 - P.z0);
  int64_t const z_lim = Only2D ? P.n_shots : (nz_box * P.n_shots);
  int const ix = (x < P.pml_lo[2] || x >= P.pml_hi[2]);

  for (int64_t y = y_init; y < P.y1; y += y_step) {
    int const iy = (y < P.pml_lo[1] || y >= P.pml_hi[1]);
    for (int64_t z_all = z_init; z_all < z_lim; z_all += z_step) {
      int64_t const shot =
          Only2D ? z_all : ((P.n_shots == 1) ? 0 : (z_all / nz_box));
      int64_t const z = Only2D ? 0 : ((z_all - shot * nz_box) + P.z0);
      int64_t const j = Only2D ? (y * sy + x) : (z * sz + y * sy + x);
      int64_t const i = shot * P.shot_numel + j;

      T const svz = Only2D ? T(0) : P.s_n[0][i];
      T const svy = P.s_n[1][i];
      T const svx = P.s_n[2][i];
      T qz = T(0), qy = T(0), qx = T(0);

      if (!P.is_vti) {
        T const lam = P.m_n[0][(mb & 1u) ? i : j];
        T const mu = P.m_n[1][((mb >> 1) & 1u) ? i : j];
        if constexpr (!Only2D)
          dw::phys::dw_phys_elastic_iso_norm_3d_adj(dt, lam, mu, svz, svy, svx,
                                                    qz, qy, qx);
        else
          dw::phys::dw_phys_elastic_iso_norm_2d_adj(dt, lam, mu, svy, svx, qy,
                                                    qx);
        if (ga & 3u) {
          T const ez = (!Only2D && P.st_n[0]) ? P.st_n[0][i] : T(0);
          T const ey = P.st_n[1] ? P.st_n[1][i] : T(0);
          T const ex = P.st_n[2] ? P.st_n[2][i] : T(0);
          T gl, gm;
          dw::phys::dw_phys_elastic_iso_norm_3d_grad(dt, svz, svy, svx, ez, ey,
                                                     ex, gl, gm);
          if ((ga & 1u) && P.gm_n[0])
            dw_acc_grad(P.gm_n[0], i, j, (int32_t)(gps & 1u), P.n_shots,
                        gl * sr);
          if (((ga >> 1) & 1u) && P.gm_n[1])
            dw_acc_grad(P.gm_n[1], i, j, (int32_t)((gps >> 1) & 1u), P.n_shots,
                        gm * sr);
        }
      } else {
        T const c11 = P.m_n[0][(mb & 1u) ? i : j];
        T const c12 =
            (!Only2D && P.m_n[1]) ? P.m_n[1][((mb >> 1) & 1u) ? i : j] : T(0);
        T const c13 = P.m_n[2][((mb >> 2) & 1u) ? i : j];
        T const c33 = P.m_n[3][((mb >> 3) & 1u) ? i : j];
        if constexpr (!Only2D)
          dw::phys::dw_phys_elastic_vti_norm_3d_adj(dt, c11, c12, c13, c33, svz,
                                                    svy, svx, qz, qy, qx);
        else
          dw::phys::dw_phys_elastic_vti_norm_2d_adj(dt, c11, c13, c33, svy, svx,
                                                    qy, qx);
        if (ga & 15u) {
          T const ez = (!Only2D && P.st_n[0]) ? P.st_n[0][i] : T(0);
          T const ey = P.st_n[1] ? P.st_n[1][i] : T(0);
          T const ex = P.st_n[2] ? P.st_n[2][i] : T(0);
          if constexpr (!Only2D) {
            T v11, v12, v13, v33;
            dw::phys::dw_phys_elastic_vti_norm_3d_grad(
                dt, svz, svy, svx, ez, ey, ex, v11, v12, v13, v33);
            if ((ga & 1u) && P.gm_n[0])
              dw_acc_grad(P.gm_n[0], i, j, (int32_t)(gps & 1u), P.n_shots,
                          v11 * sr);
            if (((ga >> 1) & 1u) && P.gm_n[1])
              dw_acc_grad(P.gm_n[1], i, j, (int32_t)((gps >> 1) & 1u),
                          P.n_shots, v12 * sr);
            if (((ga >> 2) & 1u) && P.gm_n[2])
              dw_acc_grad(P.gm_n[2], i, j, (int32_t)((gps >> 2) & 1u),
                          P.n_shots, v13 * sr);
            if (((ga >> 3) & 1u) && P.gm_n[3])
              dw_acc_grad(P.gm_n[3], i, j, (int32_t)((gps >> 3) & 1u),
                          P.n_shots, v33 * sr);
          } else {
            T v11, v13, v33;
            dw::phys::dw_phys_elastic_vti_norm_2d_grad(dt, svy, svx, ey, ex,
                                                       v11, v13, v33);
            if ((ga & 1u) && P.gm_n[0])
              dw_acc_grad(P.gm_n[0], i, j, (int32_t)(gps & 1u), P.n_shots,
                          v11 * sr);
            if (((ga >> 2) & 1u) && P.gm_n[2])
              dw_acc_grad(P.gm_n[2], i, j, (int32_t)((gps >> 2) & 1u),
                          P.n_shots, v13 * sr);
            if (((ga >> 3) & 1u) && P.gm_n[3])
              dw_acc_grad(P.gm_n[3], i, j, (int32_t)((gps >> 3) & 1u),
                          P.n_shots, v33 * sr);
          }
        }
      }

      int const iz = (!Only2D) && (z < P.pml_lo[0] || z >= P.pml_hi[0]);
      int const in_any = iz || iy || ix;
      if (!in_any) {
        if constexpr (!Only2D) P.q_n[0][i] = qz;
        P.q_n[1][i] = qy;
        P.q_n[2][i] = qx;
      } else {
        if constexpr (!Only2D)
          pml_combine_pt(P.is_mpml ? in_any : iz, P.is_mpml, 0, P.slab, 0, shot,
                         z, y, x, P.ny, P.nx, j, i, z, qz, T(0), P.a[0], P.b[0],
                         P.mv_n[0], P.q_n[0], (T*)nullptr, (T*)nullptr);
        pml_combine_pt(P.is_mpml ? in_any : iy, P.is_mpml, 0, P.slab, 1, shot,
                       z, y, x, P.ny, P.nx, j, i, y, qy, T(0), P.a[1], P.b[1],
                       P.mv_n[1], P.q_n[1], (T*)nullptr, (T*)nullptr);
        pml_combine_pt(P.is_mpml ? in_any : ix, P.is_mpml, 0, P.slab, 2, shot,
                       z, y, x, P.ny, P.nx, j, i, x, qx, T(0), P.a[2], P.b[2],
                       P.mv_n[2], P.q_n[2], (T*)nullptr, (T*)nullptr);
      }

      if constexpr (!Only2D) {
        if (z < P.z1_h && y < P.y1_h) {
          T const sv = P.s_sh[0][i];
          P.q_sh[0][i] = dt * P.m_sh[0][((mb >> 4) & 1u) ? i : j] * sv;
          if (((ga >> 4) & 1u) && P.gm_sh[0] && P.st_sh[0])
            dw_acc_grad(P.gm_sh[0], i, j, (int32_t)((gps >> 4) & 1u), P.n_shots,
                        dt * sv * P.st_sh[0][i] * sr);
        } else {
          P.q_sh[0][i] = T(0);
        }
        if (z < P.z1_h && x < P.x1_h) {
          T const sv = P.s_sh[1][i];
          P.q_sh[1][i] = dt * P.m_sh[1][((mb >> 5) & 1u) ? i : j] * sv;
          if (((ga >> 5) & 1u) && P.gm_sh[1] && P.st_sh[1])
            dw_acc_grad(P.gm_sh[1], i, j, (int32_t)((gps >> 5) & 1u), P.n_shots,
                        dt * sv * P.st_sh[1][i] * sr);
        } else {
          P.q_sh[1][i] = T(0);
        }
      }
      if (y < P.y1_h && x < P.x1_h) {
        T const sv = P.s_sh[2][i];
        P.q_sh[2][i] = dt * P.m_sh[2][((mb >> 6) & 1u) ? i : j] * sv;
        if (((ga >> 6) & 1u) && P.gm_sh[2] && P.st_sh[2])
          dw_acc_grad(P.gm_sh[2], i, j, (int32_t)((gps >> 6) & 1u), P.n_shots,
                      dt * sv * P.st_sh[2][i] * sr);
      } else {
        P.q_sh[2][i] = T(0);
      }
    }
  }
}

template <typename T, bool Only2D>
__device__ __forceinline__ void elastic_bwd_mv_sh_pml_gpu_impl(
    DwElasticBwdV3DFusedParams<T> P) {
  int64_t const sy = P.nx, sz = P.ny * P.nx;
  int64_t const x = (int64_t)blockIdx.x * blockDim.x + threadIdx.x + P.x0;
  if (x >= P.x1) return;
  int64_t const y_init = (int64_t)blockIdx.y * blockDim.y + threadIdx.y + P.y0;
  int64_t const y_step = (int64_t)gridDim.y * blockDim.y;
  int64_t const z_init = (int64_t)blockIdx.z * blockDim.z + threadIdx.z;
  int64_t const z_step = (int64_t)gridDim.z * blockDim.z;
  int64_t const nz_box = Only2D ? 1 : (P.z1 - P.z0);
  int64_t const z_lim = Only2D ? P.n_shots : (nz_box * P.n_shots);
  int const ix = (x < P.pml_lo[2] || x >= P.pml_hi[2]);
  int const ixh = (x < P.pml_h_lo[2] || x >= P.pml_h_hi[2]);

  for (int64_t y = y_init; y < P.y1; y += y_step) {
    int const iy = (y < P.pml_lo[1] || y >= P.pml_hi[1]);
    int const iyh = (y < P.pml_h_lo[1] || y >= P.pml_h_hi[1]);
    for (int64_t z_all = z_init; z_all < z_lim; z_all += z_step) {
      int64_t const shot =
          Only2D ? z_all : ((P.n_shots == 1) ? 0 : (z_all / nz_box));
      int64_t const z = Only2D ? 0 : ((z_all - shot * nz_box) + P.z0);
      int const iz = (!Only2D) && (z < P.pml_lo[0] || z >= P.pml_hi[0]);
      int const izh = (!Only2D) && (z < P.pml_h_lo[0] || z >= P.pml_h_hi[0]);
      if (!iz && !iy && !ix && !izh && !iyh && !ixh) continue;
      int64_t const j = Only2D ? (y * sy + x) : (z * sz + y * sy + x);
      int64_t const i = shot * P.shot_numel + j;

      if constexpr (!Only2D) {
        if (z < P.z1_h && y < P.y1_h) {
          int const p12 = P.is_mpml ? (iz || iyh || ix) : iyh;
          int const p21 = P.is_mpml ? (izh || iy || ix) : izh;
          if (p12 || p21) {
            T const sb = P.q_sh[0][i];
            if (p12)
              pml_decay_pt(P.is_mpml, P.slab, 1, shot, z, y, x, P.ny, P.nx, j,
                           y, sb, P.ah[1], P.mv_sh[0]);
            if (p21)
              pml_decay_pt(P.is_mpml, P.slab, 0, shot, z, y, x, P.ny, P.nx, j,
                           z, sb, P.ah[0], P.mv_sh[1]);
          }
        }
        if (z < P.z1_h && x < P.x1_h) {
          int const p12 = P.is_mpml ? (iz || iy || ixh) : ixh;
          int const p21 = P.is_mpml ? (izh || iy || ix) : izh;
          if (p12 || p21) {
            T const sb = P.q_sh[1][i];
            if (p12)
              pml_decay_pt(P.is_mpml, P.slab, 2, shot, z, y, x, P.ny, P.nx, j,
                           x, sb, P.ah[2], P.mv_sh[2]);
            if (p21)
              pml_decay_pt(P.is_mpml, P.slab, 0, shot, z, y, x, P.ny, P.nx, j,
                           z, sb, P.ah[0], P.mv_sh[3]);
          }
        }
      }
      if (y < P.y1_h && x < P.x1_h) {
        int const p12 = P.is_mpml ? (iz || iy || ixh) : ixh;
        int const p21 = P.is_mpml ? (iz || iyh || ix) : iyh;
        if (p12 || p21) {
          T const sb = P.q_sh[2][i];
          if (p12)
            pml_decay_pt(P.is_mpml, P.slab, 2, shot, z, y, x, P.ny, P.nx, j, x,
                         sb, P.ah[2], P.mv_sh[4]);
          if (p21)
            pml_decay_pt(P.is_mpml, P.slab, 1, shot, z, y, x, P.ny, P.nx, j, y,
                         sb, P.ah[1], P.mv_sh[5]);
        }
      }
    }
  }
}

template <typename T, bool Only2D>
__device__ __forceinline__ void elastic_bwd_prep_v_fused_gpu_impl(
    DwElasticBwdS3DFusedParams<T> P) {
  int64_t const sy = P.nx, sz = P.ny * P.nx;
  T const dt = P.dt, sr = P.sr;
  uint32_t const bm = P.b_batched_mask, ga = P.gb_active_mask,
                 gps = P.gb_per_shot_mask;
  int64_t const x = (int64_t)blockIdx.x * blockDim.x + threadIdx.x + P.x0;
  if (x >= P.x1) return;
  int64_t const y_init = (int64_t)blockIdx.y * blockDim.y + threadIdx.y + P.y0;
  int64_t const y_step = (int64_t)gridDim.y * blockDim.y;
  int64_t const z_init = (int64_t)blockIdx.z * blockDim.z + threadIdx.z;
  int64_t const z_step = (int64_t)gridDim.z * blockDim.z;
  int64_t const nz_box = Only2D ? 1 : (P.z1 - P.z0);
  int64_t const z_lim = Only2D ? P.n_shots : (nz_box * P.n_shots);

  for (int64_t y = y_init; y < P.y1; y += y_step) {
    for (int64_t z_all = z_init; z_all < z_lim; z_all += z_step) {
      int64_t const shot =
          Only2D ? z_all : ((P.n_shots == 1) ? 0 : (z_all / nz_box));
      int64_t const z = Only2D ? 0 : ((z_all - shot * nz_box) + P.z0);
      int64_t const j = Only2D ? (y * sy + x) : (z * sz + y * sy + x);
      int64_t const i = shot * P.shot_numel + j;

      if constexpr (!Only2D) {
        if (z < P.z1_h) {
          T const vv = P.v_adj[0][i];
          P.b_w[0][i] = dt * P.buoy[0][(bm & 1u) ? i : j] * vv;
          if ((ga & 1u) && P.gbuoy[0] && P.wst[0])
            dw_acc_grad(P.gbuoy[0], i, j, (int32_t)(gps & 1u), P.n_shots,
                        dt * vv * P.wst[0][i] * sr);
        } else {
          P.b_w[0][i] = T(0);
        }
      }
      if (y < P.y1_h) {
        T const vv = P.v_adj[1][i];
        P.b_w[1][i] = dt * P.buoy[1][((bm >> 1) & 1u) ? i : j] * vv;
        if (((ga >> 1) & 1u) && P.gbuoy[1] && P.wst[1])
          dw_acc_grad(P.gbuoy[1], i, j, (int32_t)((gps >> 1) & 1u), P.n_shots,
                      dt * vv * P.wst[1][i] * sr);
      } else {
        P.b_w[1][i] = T(0);
      }
      if (x < P.x1_h) {
        T const vv = P.v_adj[2][i];
        P.b_w[2][i] = dt * P.buoy[2][((bm >> 2) & 1u) ? i : j] * vv;
        if (((ga >> 2) & 1u) && P.gbuoy[2] && P.wst[2])
          dw_acc_grad(P.gbuoy[2], i, j, (int32_t)((gps >> 2) & 1u), P.n_shots,
                      dt * vv * P.wst[2][i] * sr);
      } else {
        P.b_w[2][i] = T(0);
      }
    }
  }
}

template <typename T, bool Only2D>
__device__ __forceinline__ void elastic_bwd_ms_pml_gpu_impl(
    DwElasticBwdS3DFusedParams<T> P) {
  int64_t const sy = P.nx, sz = P.ny * P.nx;
  int64_t const x = (int64_t)blockIdx.x * blockDim.x + threadIdx.x + P.x0;
  if (x >= P.x1) return;
  int64_t const y_init = (int64_t)blockIdx.y * blockDim.y + threadIdx.y + P.y0;
  int64_t const y_step = (int64_t)gridDim.y * blockDim.y;
  int64_t const z_init = (int64_t)blockIdx.z * blockDim.z + threadIdx.z;
  int64_t const z_step = (int64_t)gridDim.z * blockDim.z;
  int64_t const nz_box = Only2D ? 1 : (P.z1 - P.z0);
  int64_t const z_lim = Only2D ? P.n_shots : (nz_box * P.n_shots);
  int const ix = (x < P.pml_lo[2] || x >= P.pml_hi[2]);
  int const ixh = (x < P.pml_h_lo[2] || x >= P.pml_h_hi[2]);

  for (int64_t y = y_init; y < P.y1; y += y_step) {
    int const iy = (y < P.pml_lo[1] || y >= P.pml_hi[1]);
    int const iyh = (y < P.pml_h_lo[1] || y >= P.pml_h_hi[1]);
    for (int64_t z_all = z_init; z_all < z_lim; z_all += z_step) {
      int64_t const shot =
          Only2D ? z_all : ((P.n_shots == 1) ? 0 : (z_all / nz_box));
      int64_t const z = Only2D ? 0 : ((z_all - shot * nz_box) + P.z0);
      int const iz = (!Only2D) && (z < P.pml_lo[0] || z >= P.pml_hi[0]);
      int const izh = (!Only2D) && (z < P.pml_h_lo[0] || z >= P.pml_h_hi[0]);
      if (!iz && !iy && !ix && !izh && !iyh && !ixh) continue;
      int64_t const j = Only2D ? (y * sy + x) : (z * sz + y * sy + x);
      int64_t const i = shot * P.shot_numel + j;
      int const in_any = iz || iy || ix;

      if constexpr (!Only2D) {
        if (z < P.z1_h) {
          int const pn = P.is_mpml ? (izh || iy || ix) : izh;
          int const ps0 = P.is_mpml ? in_any : iy;
          int const ps1 = P.is_mpml ? in_any : ix;
          if (pn || ps0 || ps1) {
            T const bb = P.b_w[0][i];
            if (pn)
              pml_decay_pt(P.is_mpml, P.slab, 0, shot, z, y, x, P.ny, P.nx, j,
                           z, bb, P.ah[0], P.ms_n[0]);
            if (ps0)
              pml_decay_pt(P.is_mpml, P.slab, 1, shot, z, y, x, P.ny, P.nx, j,
                           y, bb, P.a[1], P.ms_sh[0]);
            if (ps1)
              pml_decay_pt(P.is_mpml, P.slab, 2, shot, z, y, x, P.ny, P.nx, j,
                           x, bb, P.a[2], P.ms_sh[1]);
          }
        }
      }
      if (y < P.y1_h) {
        int const pn = P.is_mpml ? (iz || iyh || ix) : iyh;
        int const ps0 = (!Only2D) && (P.is_mpml ? in_any : iz);
        int const ps1 = P.is_mpml ? in_any : ix;
        if (pn || ps0 || ps1) {
          T const bb = P.b_w[1][i];
          if (pn)
            pml_decay_pt(P.is_mpml, P.slab, 1, shot, z, y, x, P.ny, P.nx, j, y,
                         bb, P.ah[1], P.ms_n[1]);
          if (ps0)
            pml_decay_pt(P.is_mpml, P.slab, 0, shot, z, y, x, P.ny, P.nx, j, z,
                         bb, P.a[0], P.ms_sh[2]);
          if (ps1)
            pml_decay_pt(P.is_mpml, P.slab, 2, shot, z, y, x, P.ny, P.nx, j, x,
                         bb, P.a[2], P.ms_sh[3]);
        }
      }
      if (x < P.x1_h) {
        int const pn = P.is_mpml ? (iz || iy || ixh) : ixh;
        int const ps0 = (!Only2D) && (P.is_mpml ? in_any : iz);
        int const ps1 = P.is_mpml ? in_any : iy;
        if (pn || ps0 || ps1) {
          T const bb = P.b_w[2][i];
          if (pn)
            pml_decay_pt(P.is_mpml, P.slab, 2, shot, z, y, x, P.ny, P.nx, j, x,
                         bb, P.ah[2], P.ms_n[2]);
          if (ps0)
            pml_decay_pt(P.is_mpml, P.slab, 0, shot, z, y, x, P.ny, P.nx, j, z,
                         bb, P.a[0], P.ms_sh[4]);
          if (ps1)
            pml_decay_pt(P.is_mpml, P.slab, 1, shot, z, y, x, P.ny, P.nx, j, y,
                         bb, P.a[1], P.ms_sh[5]);
        }
      }
    }
  }
}

/* ---- 5. Fused 3D Viscoelastic Backward prep_s (1 launch for all 6 groups!) */
template <typename T>
__device__ __forceinline__ void elastic_bwd_prep_s_3d_visco_gpu_impl(
    DwElasticBwdPrepS3DViscoParams<T> P, int64_t y, int64_t z_all) {
  int64_t const x = (int64_t)blockIdx.x * blockDim.x + threadIdx.x + P.x0;
  int64_t const nz_box = P.z1 - P.z0;
  int64_t const z_lim = nz_box * P.n_shots;
  int64_t const shot = (P.n_shots == 1) ? 0 : (z_all / nz_box);
  int64_t const z = (z_all - shot * nz_box) + P.z0;
  bool const valid = (x < P.x1 && y < P.y1 && z_all < z_lim);
  uint32_t const mb = P.m_batched_mask, ga = P.gm_active_mask,
                 gps = P.gm_per_shot_mask;
  uint32_t const ar1d_mask =
      P.ar_is_1d
          ? (ga & ((1u << 2) | (1u << 5) | (1u << 8) | (1u << 11) | (1u << 14)))
          : 0u;
  if (!valid && ar1d_mask == 0u) return;

  int64_t const j = valid ? ((z * P.ny + y) * P.nx + x) : 0;
  int64_t const i = valid ? (shot * P.shot_numel + j) : 0;
  int64_t const r_lstride = P.n_shots * P.shot_numel;
  T const dt = P.dt, half_dt = T(0.5) * dt, sr = P.sr;
  T const one_third = T(1.0 / 3.0);

  /* --- Normal stresses + bulk & deviatoric GSLS (scoped for reg reuse) --- */
  {
    T const szz = valid ? P.s_n[0][i] : T(0);
    T const syy = valid ? P.s_n[1][i] : T(0);
    T const sxx = valid ? P.s_n[2][i] : T(0);
    T const m1_k = valid ? P.m_n[0][(mb & 1u) ? i : j] : T(0);
    T const m1_2mu = valid ? P.m_n[3][((mb >> 3) & 1u) ? i : j] : T(0);
    T const gs_sum = szz + syy + sxx;
    T const ez = (valid && P.st_n[0]) ? P.st_n[0][i] : T(0);
    T const ey = (valid && P.st_n[1]) ? P.st_n[1][i] : T(0);
    T const ex = (valid && P.st_n[2]) ? P.st_n[2][i] : T(0);
    T const theta = ez + ey + ex;
    if (valid && (ga & 1u) && P.gm_n[0])
      dw_acc_grad(P.gm_n[0], i, j, (int32_t)(gps & 1u), P.n_shots,
                  dt * gs_sum * theta * sr);

    T const c2_sum_k = gsls_bwd_1ch_gpu(
        valid, P.n_mech, P.ar_is_1d, P.shot_numel, r_lstride, P.n_shots, i, j,
        half_dt, sr, gs_sum, theta, P.r_grp[0], P.m_n[1], P.m_n[2],
        (int)((mb >> 1) & 1u), (int)((mb >> 2) & 1u),
        (int)((ga >> 1) & 1u) && (P.gm_n[1] != nullptr),
        (int)((ga >> 2) & 1u) && (P.gm_n[2] != nullptr), (int)((gps >> 1) & 1u),
        (int)((gps >> 2) & 1u), P.gm_n[1], P.gm_n[2], P.r_st[0]);
    T const d_theta = dt * m1_k * gs_sum - c2_sum_k;

    T const e1 = ez - one_third * theta;
    T const e2 = ey - one_third * theta;
    T const s1_eff = szz - sxx;
    T const s2_eff = syy - sxx;
    if (valid && ((ga >> 3) & 1u) && P.gm_n[3])
      dw_acc_grad(P.gm_n[3], i, j, (int32_t)((gps >> 3) & 1u), P.n_shots,
                  dt * (s1_eff * e1 + s2_eff * e2) * sr);
    T c2_e1 = T(0), c2_e2 = T(0);
    gsls_bwd_2ch_gpu(valid, P.n_mech, P.ar_is_1d, P.shot_numel, r_lstride,
                     P.n_shots, i, j, half_dt, sr, s1_eff, s2_eff, e1, e2,
                     P.r_grp[1], P.r_grp[2], P.m_n[4], P.m_n[5],
                     (int)((mb >> 4) & 1u), (int)((mb >> 5) & 1u),
                     (int)((ga >> 4) & 1u) && (P.gm_n[4] != nullptr),
                     (int)((ga >> 5) & 1u) && (P.gm_n[5] != nullptr),
                     (int)((gps >> 4) & 1u), (int)((gps >> 5) & 1u), P.gm_n[4],
                     P.gm_n[5], P.r_st[1], P.r_st[2], c2_e1, c2_e2);

    if (valid) {
      T const de1 = dt * m1_2mu * s1_eff - c2_e1;
      T const de2 = dt * m1_2mu * s2_eff - c2_e2;
      T const base = d_theta - one_third * (de1 + de2);
      T const qz = base + de1, qy = base + de2, qx = base;

      int const iz = (z < P.pml_lo[0] || z >= P.pml_hi[0]);
      int const iy = (y < P.pml_lo[1] || y >= P.pml_hi[1]);
      int const ix = (x < P.pml_lo[2] || x >= P.pml_hi[2]);
      int const in_any = iz || iy || ix;
      if (!in_any) {
        P.q_n[0][i] = qz;
        P.q_n[1][i] = qy;
        P.q_n[2][i] = qx;
      } else {
        pml_combine_pt(P.is_mpml ? in_any : iz, P.is_mpml, 0, P.slab, 0, shot,
                       z, y, x, P.ny, P.nx, j, i, z, qz, T(0), P.a[0], P.b[0],
                       P.mv_n[0], P.q_n[0], (T*)nullptr, (T*)nullptr);
        pml_combine_pt(P.is_mpml ? in_any : iy, P.is_mpml, 0, P.slab, 1, shot,
                       z, y, x, P.ny, P.nx, j, i, y, qy, T(0), P.a[1], P.b[1],
                       P.mv_n[1], P.q_n[1], (T*)nullptr, (T*)nullptr);
        pml_combine_pt(P.is_mpml ? in_any : ix, P.is_mpml, 0, P.slab, 2, shot,
                       z, y, x, P.ny, P.nx, j, i, x, qx, T(0), P.a[2], P.b[2],
                       P.mv_n[2], P.q_n[2], (T*)nullptr, (T*)nullptr);
      }
    }
  }

  /* --- Shear pairs p=0(zy), 1(zx), 2(yx) (rolled for low reg count!) --- */
#pragma unroll 1
  for (int p = 0; p < 3; ++p) {
    bool const in_act =
        valid && ((p == 0) ? (z < P.z1_h && y < P.y1_h)
                           : ((p == 1) ? (z < P.z1_h && x < P.x1_h)
                                       : (y < P.y1_h && x < P.x1_h)));
    if (valid && !in_act) P.q_sh[p][i] = T(0);
    int const bit0 = 6 + 3 * p;
    int const m1_bat = (int)((mb >> bit0) & 1u);
    int const c2_bat = (int)((mb >> (bit0 + 1)) & 1u);
    int const ar_bat = (int)((mb >> (bit0 + 2)) & 1u);
    int const gc2_ps = (int)((gps >> (bit0 + 1)) & 1u);
    int const gar_ps = (int)((gps >> (bit0 + 2)) & 1u);
    int const do_gc2 =
        (int)((ga >> (bit0 + 1)) & 1u) && (P.gm_sh[3 * p + 1] != nullptr);
    int const do_gar =
        (int)((ga >> (bit0 + 2)) & 1u) && (P.gm_sh[3 * p + 2] != nullptr);
    bool const do_gar_1d = P.ar_is_1d && (do_gar != 0);
    if (!in_act && !do_gar_1d) continue;

    T const m1 = in_act ? P.m_sh[3 * p + 0][m1_bat ? i : j] : T(0);
    T const sv = in_act ? P.s_sh[p][i] : T(0);
    T const s_st = (in_act && P.st_sh[p]) ? P.st_sh[p][i] : T(0);
    if (in_act && ((ga >> bit0) & 1u) && P.gm_sh[3 * p + 0])
      dw_acc_grad(P.gm_sh[3 * p + 0], i, j, (int32_t)((gps >> bit0) & 1u),
                  P.n_shots, dt * sv * s_st * sr);
    T const c2_sum = gsls_bwd_1ch_gpu(
        in_act, P.n_mech, P.ar_is_1d, P.shot_numel, r_lstride, P.n_shots, i, j,
        half_dt, sr, sv, s_st, P.r_grp[3 + p], P.m_sh[3 * p + 1],
        P.m_sh[3 * p + 2], c2_bat, ar_bat, do_gc2, do_gar, gc2_ps, gar_ps,
        P.gm_sh[3 * p + 1], P.gm_sh[3 * p + 2], P.r_st[3 + p]);
    if (in_act) P.q_sh[p][i] = dt * m1 * sv - c2_sum;
  }
}

} /* namespace */

extern "C" {
__global__ __launch_bounds__(DW_LB_HEAVY) void DW_FN(
    dw_elastic_bwd_prep_s_3d_visco)(DwElasticBwdPrepS3DViscoParams<DwReal> P) {
  CONST_RUN_YZ_STRIDE(elastic_bwd_prep_s_3d_visco_gpu_impl<DwReal>, P);
}
__global__ __launch_bounds__(DW_LB_STD) void DW_FN(dw_nodal_bwd_prep)(
    DwNodalBwdPrepParams<DwReal> P) {
  CONST_RUN_YZ_FAST(nodal_bwd_prep_gpu_impl<DwReal>, P);
}
__global__ __launch_bounds__(DW_LB_STD) void DW_FN(dw_acoustic_bwd_prep_p)(
    DwAcousticBwdPrepPParams<DwReal> P) {
  CONST_RUN_YZ_STRIDE(acoustic_bwd_prep_p_gpu_impl<DwReal>, P);
}
__global__ __launch_bounds__(DW_LB_STD) void DW_FN(dw_acoustic_bwd_prep_v)(
    DwAcousticBwdPrepVParams<DwReal> P) {
  CONST_RUN_YZ_FAST(acoustic_bwd_prep_v_gpu_impl<DwReal>, P);
}
__global__ __launch_bounds__(DW_LB_STD) void DW_FN(dw_acoustic_bwd_psi)(
    DwAcousticBwdPsiParams<DwReal> P) {
  CONST_RUN_YZ_FAST(acoustic_bwd_psi_gpu_impl<DwReal>, P);
}
__global__ __launch_bounds__(DW_LB_STD) void DW_FN(dw_acoustic_bwd_psi_all)(
    DwAcousticBwdPsiAllParams<DwReal> P) {
  acoustic_bwd_psi_all_gpu_impl<DwReal>(P);
}
__global__ __launch_bounds__(DW_LB_HEAVY) void DW_FN(dw_elastic_bwd_prep_norm)(
    DwElasticBwdPrepNormParams<DwReal> P) {
  CONST_RUN_YZ_STRIDE(elastic_bwd_prep_norm_gpu_impl<DwReal>, P);
}
__global__ __launch_bounds__(DW_LB_HEAVY) void DW_FN(dw_elastic_bwd_prep_shear)(
    DwElasticBwdPrepShearParams<DwReal> P) {
  CONST_RUN_YZ_STRIDE(elastic_bwd_prep_shear_gpu_impl<DwReal>, P);
}
__global__ __launch_bounds__(DW_LB_HEAVY) void DW_FN(dw_elastic_bwd_prep_v)(
    DwElasticBwdPrepVParams<DwReal> P) {
  CONST_RUN_YZ_FAST(elastic_bwd_prep_v_gpu_impl<DwReal>, P);
}
__global__ __launch_bounds__(DW_LB_STD) void DW_FN(dw_elastic_bwd_prep_s_2d)(
    DwElasticBwdV3DFusedParams<DwReal> P) {
  elastic_bwd_prep_s_fused_gpu_impl<DwReal, true>(P);
}
__global__ __launch_bounds__(DW_LB_STD) void DW_FN(dw_elastic_bwd_prep_s_3d)(
    DwElasticBwdV3DFusedParams<DwReal> P) {
  elastic_bwd_prep_s_fused_gpu_impl<DwReal, false>(P);
}
__global__ __launch_bounds__(DW_LB_STD) void DW_FN(dw_elastic_bwd_mv_sh_2d_pml)(
    DwElasticBwdV3DFusedParams<DwReal> P) {
  elastic_bwd_mv_sh_pml_gpu_impl<DwReal, true>(P);
}
__global__ __launch_bounds__(DW_LB_STD) void DW_FN(dw_elastic_bwd_mv_sh_3d_pml)(
    DwElasticBwdV3DFusedParams<DwReal> P) {
  elastic_bwd_mv_sh_pml_gpu_impl<DwReal, false>(P);
}
__global__ __launch_bounds__(DW_LB_STD) void DW_FN(dw_elastic_bwd_prep_v_2d)(
    DwElasticBwdS3DFusedParams<DwReal> P) {
  elastic_bwd_prep_v_fused_gpu_impl<DwReal, true>(P);
}
__global__ __launch_bounds__(DW_LB_STD) void DW_FN(dw_elastic_bwd_prep_v_3d)(
    DwElasticBwdS3DFusedParams<DwReal> P) {
  elastic_bwd_prep_v_fused_gpu_impl<DwReal, false>(P);
}
__global__ __launch_bounds__(DW_LB_STD) void DW_FN(dw_elastic_bwd_ms_2d_pml)(
    DwElasticBwdS3DFusedParams<DwReal> P) {
  elastic_bwd_ms_pml_gpu_impl<DwReal, true>(P);
}
__global__ __launch_bounds__(DW_LB_STD) void DW_FN(dw_elastic_bwd_ms_3d_pml)(
    DwElasticBwdS3DFusedParams<DwReal> P) {
  elastic_bwd_ms_pml_gpu_impl<DwReal, false>(P);
}
}
