/* dw_acoustic.h — Staggered acoustic / viscoacoustic / acoustic_vti velocity-
 * pressure engine (acoustic, acoustic_born, viscoacoustic [1..L GSLS],
 * acoustic_vti [C-PML + M-PML]).
 *
 * Unifies 1D/2D/3D, C-PML + M-PML (via runtime is_mpml), single & multi-mech
 * GSLS, and factored Born + E^T o C^T.
 */
#ifndef DW_ACOUSTIC_H
#define DW_ACOUSTIC_H

#include <stdint.h>

#include "dw_abi.h"
#include "dw_constitutive.h"
#include "dw_dispatch.h"
#include "dw_stencils.h"

/* Packed 1D half-grid psi PML collar layout (exact match to storage_plan.py) */
struct DwAcousticCollarMeta {
  int64_t lo_end[3];
  int64_t hi_beg[3];
  int64_t lo_cnt[3];
  int64_t slab_len[3];
  int64_t ax_off[3];
  int64_t shot_numel;
};

DW_HOST_DEVICE int64_t dw_acoustic_collar_idx(const DwAcousticCollarMeta& C,
                                              int ax, int64_t z, int64_t y,
                                              int64_t x, int64_t ny, int64_t nx,
                                              int64_t z0, int64_t y0,
                                              int64_t x0) {
  return dw_collar_slab_idx(C.lo_end, C.hi_beg, C.lo_cnt, C.slab_len,
                            C.ax_off[ax], ax, z, y, x, ny, nx, z0, y0, x0);
}

/* Stage V Forward (one axis: 0=z, 1=y, 2=x):
 *   dp = stag_fwd<Acc>(p, i, stride_d, rd)
 *   if (pml_d) { psi[i] = ah*psi[i] + bh*dp; dp += psi[i]; }
 *   if (dp_out) dp_out[i] = dp;
 *   if (b_store) b_store[i] = dp;
 *   v[i] += sign_v * dt * b * dp  (+ sign_v * dt * db * dp_bg_in if Born sc)
 */
template <typename T>
struct DwAcousticFwdVParams {
  const T* p;        /* pressure (or sigma_v / sigma_h for VTI) */
  T* v;              /* velocity along this axis */
  T* psi;            /* PML memory along this axis */
  T* b_store;        /* optional: stores dp for grad_buoyancy */
  T* psi_collar;     /* optional: compact 1D PML psi collar for p-carrier */
  T* dp_bg_out;      /* optional: stores dp_bg for Born sc coupling */
  const T* dp_bg_in; /* optional: reads dp_bg for Born sc pass */
  const T* buoy;     /* buoyancy along this axis */
  const T* dbuoy;    /* optional: Born dbuoyancy along this axis */
  const T* ah;       /* half-grid PML a profile */
  const T* bh;       /* half-grid PML b profile */
  int64_t nz, ny, nx, n_shots, shot_numel;
  int64_t z0, z1, y0, y1, x0, x1;
  int64_t pml_z0, pml_z1, pml_y0, pml_y1, pml_x0, pml_x1;
  DwAcousticCollarMeta collar;
  DwPmlSlab slab;
  T dt, rd, sign_v; /* sign_v = -1 for acoustic/visco/born, +1 for VTI */
  int32_t ndim, axis, is_mpml, b_batched, db_batched;
};

/* Fused multi-axis Stage V Forward (GPU fast path: 1 launch instead of ndim!)
 */
template <typename T>
struct DwAcousticFwdVAllParams {
  const T* p[3];
  T* v[3];
  T* psi[3];
  T* b_store[3];
  T* psi_collar;
  const T* buoy[3];
  const T* ah[3];
  const T* bh[3];
  int64_t nz, ny, nx, n_shots, shot_numel;
  int64_t z0, z1, y0, y1, x0, x1;
  int64_t z1_h, y1_h, x1_h;
  int64_t pml_lo[3], pml_hi[3], pml_h_lo[3], pml_h_hi[3];
  DwAcousticCollarMeta collar;
  DwPmlSlab slab;
  T dt, sign_v, rd[3];
  int32_t ndim, is_mpml;
  uint32_t b_batched_mask;
};

/* Stage P Forward (integer-node divergence + pointwise rheology):
 *   rheo_kind: 0=acoustic/born_bg, 1=born_sc, 2=viscoacoustic (1..L GSLS),
 *   3=acoustic_vti
 */
template <typename T>
struct DwAcousticFwdPParams {
  const T* vz;
  const T* vy;
  const T* vx;
  T* p;    /* pressure (or sigma_v for VTI) */
  T* sh;   /* sigma_h for VTI (NULL otherwise) */
  T* rmem; /* viscoacoustic GSLS [n_mech, n_shots, shot_numel] */
  T* phi_z;
  T* phi_y;
  T* phi_x;
  /* Models */
  const T* m0; /* acoustic/born: k; visco: m1; vti: c11 */
  const T* m1; /* born_sc: dk; visco: c2 [n_mech,...]; vti: c13 */
  const T* m2; /* visco: ar; vti: c33 */
  /* Optional stores & Born coupling */
  T* store0; /* acoustic/visco/born: div; vti: dvz (3D) or NULL */
  T* store1; /* vti: dvy */
  T* store2; /* vti: dvx */
  T* div_bg_out;
  const T* div_bg_in;
  T* r_stores[DW_MAX_MECH_C]; /* viscoacoustic: per-step r_old_store ptrs */
  const T* az;
  const T* bz;
  const T* ay;
  const T* by;
  const T* ax;
  const T* bx;
  int64_t nz, ny, nx, n_shots, shot_numel;
  int64_t z0, z1, y0, y1, x0, x1;
  int64_t pml_z0, pml_z1, pml_y0, pml_y1, pml_x0, pml_x1;
  DwPmlSlab slab;
  T dt, rdz, rdy, rdx;
  int32_t ndim, rheo_kind, is_mpml, n_mech, ar_is_1d;
  int32_t m0_batched, m1_batched, m2_batched;
  int32_t store_div, store_r;
};

/* Stage V^T Backward (pure kinematic, ZERO material params, one axis):
 *   v_adj[i] += (pml_d ? -stag_fwd((1+b)*dbar + b*phi) : -stag_fwd(dbar))
 */
template <typename T>
struct DwAcousticBwdVParams {
  const T* dbar; /* pointwise dual from C_p^T */
  const T* phi;  /* old phi along this axis */
  T* v_adj;
  const T* b; /* integer-node PML b profile along this axis */
  int64_t nz, ny, nx, n_shots, shot_numel;
  int64_t z0, z1, y0, y1, x0, x1;
  int64_t pml_z0, pml_z1, pml_y0, pml_y1, pml_x0, pml_x1;
  DwPmlSlab slab;
  T rd;
  int32_t ndim, axis, is_mpml;
};

/* Stage P^T Backward (pure kinematic, ZERO material params):
 *   is_vti == 0: p_adj += sum_d -stag_bwd((1+bh)*bbar_d + bh*psi_d)
 *   is_vti == 1: sv_adj += -stag_bwd(sym axis); sh_adj += sum_transverse(...)
 *   Also updates phi_d in place (using dbar_z/y/x).
 */
template <typename T>
struct DwAcousticBwdPParams {
  const T* bbar_z;
  const T* bbar_y;
  const T* bbar_x;
  const T* psi_z;
  const T* psi_y;
  const T* psi_x;
  const T* dbar_z;
  const T* dbar_y;
  const T* dbar_x; /* for in-place phi update */
  T* phi_z;
  T* phi_y;
  T* phi_x;
  T* p_adj;  /* p_adj (or sigma_v_adj for VTI) */
  T* sh_adj; /* sigma_h_adj for VTI (NULL otherwise) */
  /* Optional pressure-carrier buoyancy gradient reconstruction */
  const T* p_store;
  const T* psi_collar;
  const T* v_adj[3];
  T* grad_b[3];
  const T* az;
  const T* bzh;
  const T* ay;
  const T* byh;
  const T* ax;
  const T* bxh;
  int64_t nz, ny, nx, n_shots, shot_numel;
  int64_t z0, z1, y0, y1, x0, x1;
  int64_t z1_h, y1_h, x1_h;
  int64_t pml_z0, pml_z1, pml_y0, pml_y1, pml_x0, pml_x1;
  DwAcousticCollarMeta collar;
  DwPmlSlab slab;
  T rdz, rdy, rdx, s_dt, sr;
  uint32_t do_gb_mask, gb_per_shot_mask;
  int32_t ndim, is_vti, is_mpml;
};

/* Fused multi-axis CUDA Stage V^T Backward:
 *   mode_fused_dbar == 1 (acoustic): computes dbar = -dt*k*p_adj on-the-fly
 *                                    (ZERO dbar DRAM!) + accumulates grad_k!
 *   mode_fused_dbar == 0 (visco/vti): reads precomputed dbar[ax] from work.
 */
template <typename T>
struct DwAcousticBwdVFusedParams {
  const T* p_adj;
  const T* k_mod;
  const T* st_div;
  T* grad_k;
  const T* dbar[3];
  const T* phi[3];
  T* v_adj[3];
  const T* b[3];
  int64_t nz, ny, nx, n_shots, shot_numel;
  int64_t z0, z1, y0, y1, x0, x1;
  int64_t z1_h, y1_h, x1_h;
  int64_t pml_b_lo[3], pml_b_hi[3], pml_bh_lo[3], pml_bh_hi[3];
  DwPmlSlab slab;
  T dt, sr, rd[3];
  int32_t ndim, is_mpml, mode_fused_dbar, k_batched, do_gk, gk_per_shot;
};

/* Fused multi-axis CUDA Stage P^T Backward (ZERO bbar DRAM!):
 *   Computes bbar_d = s_dt * buoy_d * v_adj_d on-the-fly, accumulates
 *   grad_buoy_d, updates phi_d in-place, and updates p_adj / sh_adj in 1 pass.
 */
template <typename T>
struct DwAcousticBwdPFusedParams {
  const T* v_adj[3];
  const T* buoy[3];
  const T* b_store[3];
  const T* p_store;
  const T* psi_collar;
  T* grad_b[3];
  const T* psi[3];
  const T* dbar[3];
  T* phi[3];
  const T* k_mod;
  T* p_adj;
  T* sh_adj;
  const T* a[3];
  const T* bh[3];
  int64_t nz, ny, nx, n_shots, shot_numel;
  int64_t z0, z1, y0, y1, x0, x1;
  int64_t z1_h, y1_h, x1_h;
  int64_t pml_b_lo[3], pml_b_hi[3];
  DwAcousticCollarMeta collar;
  DwPmlSlab slab;
  T dt, s_dt, sr, rd[3];
  uint32_t b_batched_mask, do_gb_mask, gb_per_shot_mask;
  int32_t ndim, is_vti, is_mpml, mode_fused_dbar, k_batched;
};

#if defined(__cplusplus) && !defined(__CUDACC__)
extern "C" {
#endif

#ifndef __CUDACC__
DW_DECL_CPU_ACC(dw_acoustic_fwd_v_cpu, DwAcousticFwdVParams)
DW_DECL_CPU_ACC(dw_acoustic_fwd_p_cpu, DwAcousticFwdPParams)
DW_DECL_CPU_ACC(dw_acoustic_bwd_v_cpu, DwAcousticBwdVParams)
DW_DECL_CPU_ACC(dw_acoustic_bwd_p_cpu, DwAcousticBwdPParams)

int dw_acoustic_execute(const DwCall* call);
int dw_acoustic_op_grad(const DwCall* call, int is_adj);
int dw_acoustic_op_div(const DwCall* call, int is_adj);
#endif

#if defined(__cplusplus) && !defined(__CUDACC__)
}
#endif

#endif /* DW_ACOUSTIC_H */
