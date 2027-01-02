/* dw_elastic.h — Staggered symmetric-tensor velocity-stress elastic engine
 * (elastic, elastic_pm, elastic_born, elastic_vti, viscoelastic [1..L GSLS],
 * 1D/2D/3D, C-PML + M-PML unified).
 */
#ifndef DW_ELASTIC_H
#define DW_ELASTIC_H

#include <stdint.h>

#include "dw_abi.h"
#include "dw_constitutive.h"
#include "dw_dispatch.h"
#include "dw_stencils.h"

/* Packed 1D 3D mv PML collar layout (exact match to storage_plan.py).
 * Stores 1 normal integer-grid slab + 2 shear half-grid slabs per axis. */
struct DwElasticCollarMeta {
  int64_t n_lo_end[3], n_hi_beg[3], n_lo_cnt[3], n_slab_len[3];
  int64_t h_lo_end[3], h_hi_beg[3], h_lo_cnt[3], h_slab_len[3];
  int64_t off_n[3];
  int64_t off_sh[6]; /* 0=zy(y), 1=yz(z), 2=zx(x), 3=xz(z), 4=yx(x), 5=xy(y) */
  int64_t shot_numel;
};

DW_HOST_DEVICE int64_t dw_elastic_collar_n_idx(const DwElasticCollarMeta& C,
                                               int ax, int64_t z, int64_t y,
                                               int64_t x, int64_t ny,
                                               int64_t nx, int64_t z0,
                                               int64_t y0, int64_t x0) {
  return dw_collar_slab_idx(C.n_lo_end, C.n_hi_beg, C.n_lo_cnt, C.n_slab_len,
                            C.off_n[ax], ax, z, y, x, ny, nx, z0, y0, x0);
}

DW_HOST_DEVICE int64_t dw_elastic_collar_sh_idx(
    const DwElasticCollarMeta& C, int sh_id, int ax, int64_t z, int64_t y,
    int64_t x, int64_t ny, int64_t nx, int64_t z0, int64_t y0, int64_t x0) {
  return dw_collar_slab_idx(C.h_lo_end, C.h_hi_beg, C.h_lo_cnt, C.h_slab_len,
                            C.off_sh[sh_id], ax, z, y, x, ny, nx, z0, y0, x0);
}

/* Stage V Forward: one velocity component ax (axis = 0(z), 1(y), 2(x)) */
template <typename T>
struct DwElasticFwdVParams {
  const T* s_n;     /* normal stress s_{ax,ax} */
  const T* s_s0;    /* shear stress s_{ax,o0} (if n_sh >= 1) */
  const T* s_s1;    /* shear stress s_{ax,o1} (if n_sh >= 2) */
  T* v;             /* velocity v_{ax} */
  T* ms_n;          /* normal stress-deriv PML memory ms_{ax,ax,ax} */
  T* ms_s0;         /* shear stress-deriv PML memory ms_{ax,o0,o0} */
  T* ms_s1;         /* shear stress-deriv PML memory ms_{ax,o1,o1} */
  T* w_store;       /* optional snapshot of div_sigma */
  T* w_bg_out;      /* Born bg -> sc scratch */
  const T* w_bg_in; /* Born sc reads bg div_sigma */
  const T* buoy;
  const T* dbuoy;
  const T* ah_ax;
  const T* bh_ax;
  const T* a_o0;
  const T* b_o0;
  const T* a_o1;
  const T* b_o1;
  int64_t nz, ny, nx, n_shots, shot_numel;
  int64_t z0, z1, y0, y1, x0, x1;
  int64_t pml_lo[3], pml_hi[3], pml_h_lo[3], pml_h_hi[3];
  DwPmlSlab slab;
  T dt, rd_ax, rd_o0, rd_o1;
  int32_t ndim, axis, o0, o1, n_sh, is_mpml;
  int32_t b_batched, db_batched;
};

/* Fused 2D Stage V Forward (GPU fast path: 1 launch updates vy & vx!) */
template <typename T>
struct DwElasticFwdV2DParams {
  const T* syy;
  const T* sxx;
  const T* syx;
  T* vy;
  T* vx;
  T* ms_yy;
  T* ms_yx;
  T* ms_xx;
  T* ms_xy;
  T* wst_y;
  T* wst_x;
  const T* by;
  const T* bx;
  const T* ay;
  const T* by_p;
  const T* ahy;
  const T* bhy;
  const T* ax;
  const T* bx_p;
  const T* ahx;
  const T* bhx;
  int64_t ny, nx, n_shots, shot_numel;
  int64_t y0, y1, x0, x1, y1_h, x1_h;
  int64_t pml_y0, pml_y1, pml_x0, pml_x1;
  int64_t pml_hy0, pml_hy1, pml_hx0, pml_hx1;
  DwPmlSlab slab;
  T dt, rdy, rdx;
  int32_t is_mpml, by_batched, bx_batched;
};

/* Stage S Forward (Normal stresses: szz, syy, sxx + optional GSLS) */
template <typename T>
struct DwElasticFwdNormParams {
  const T* v[3];       /* vz, vy, vx */
  T* s[3];             /* szz, syy, sxx */
  T* mv[3];            /* mv_zz, mv_yy, mv_xx */
  T* st[3];            /* optional storage snapshots ez, ey, ex */
  T* mv_collar;        /* optional 3D packed mv PML collar for v-carrier */
  T* e_bg_out[3];      /* Born bg -> sc scratch */
  const T* e_bg_in[3]; /* Born sc reads bg ez, ey, ex */
  const T* m[9];       /* rheo-specific normal stiffness / GSLS arrays */
  T* r_k;
  T* r_d1;
  T* r_d2;
  T* r_st_k[DW_MAX_MECH_C];
  T* r_st_d1[DW_MAX_MECH_C];
  T* r_st_d2[DW_MAX_MECH_C];
  const T* a[3];
  const T* b[3];
  int64_t nz, ny, nx, n_shots, shot_numel;
  int64_t z0, z1, y0, y1, x0, x1;
  int64_t pml_lo[3], pml_hi[3];
  DwElasticCollarMeta collar;
  DwPmlSlab slab;
  T dt, rd[3];
  uint32_t m_batched_mask;
  int32_t ndim, rheo_kind, is_mpml, n_mech, ar_is_1d;
  int32_t store_e, store_r;
};

/* Stage S Forward (Shear stress pair (d1, d2) + optional GSLS) */
template <typename T>
struct DwElasticFwdShearParams {
  const T* v1;      /* v_{d1} */
  const T* v2;      /* v_{d2} */
  T* s;             /* sigma_{d1,d2} */
  T* mv12;          /* mv_{d1,d2} (diff along d2) */
  T* mv21;          /* mv_{d2,d1} (diff along d1) */
  T* st;            /* optional storage snapshot of shear strain rate s_12 */
  T* mv_collar;     /* optional 3D packed mv PML collar for v-carrier */
  T* s_bg_out;      /* Born bg -> sc scratch */
  const T* s_bg_in; /* Born sc reads bg s_12 */
  const T* m[3];    /* [0]=mu or m1, [1]=dmu or c2, [2]=ar */
  T* r_p;
  T* r_st[DW_MAX_MECH_C];
  const T* ah1;
  const T* bh1;
  const T* ah2;
  const T* bh2;
  int64_t nz, ny, nx, n_shots, shot_numel;
  int64_t z0, z1, y0, y1, x0, x1;
  int64_t pml_lo[3], pml_hi[3], pml_h_lo[3], pml_h_hi[3];
  DwElasticCollarMeta collar;
  DwPmlSlab slab;
  T dt, rd1, rd2;
  uint32_t m_batched_mask;
  int32_t ndim, d1, d2, sh_id12, sh_id21, rheo_kind, is_mpml, n_mech, ar_is_1d;
  int32_t store_s, store_r;
};

/* Backward Stage S^T (E_eps^T): pure branch-free kinematic stencil */
template <typename T>
struct DwElasticBwdVParams {
  const T* q_n;
  const T* q_s0;
  const T* q_s1;
  T* v_adj;
  int64_t nz, ny, nx, n_shots, shot_numel;
  int64_t z0, z1, y0, y1, x0, x1;
  T rd_ax, rd_o0, rd_o1;
  int32_t ndim, axis, o0, o1, n_sh;
};

/* Backward Stage V^T (E_div^T): pure branch-free kinematic stencil */
template <typename T>
struct DwElasticBwdSigmaParams {
  const T* p0;
  const T* p1;
  T* s_adj;
  int64_t nz, ny, nx, n_shots, shot_numel;
  int64_t z0, z1, y0, y1, x0, x1;
  T rd0, rd1;
  int32_t ndim, d0, d1, is_shear;
};

/* Fused 2D Forward Stress (normal + shear in 1 launch for elastic & VTI) */
template <typename T>
struct DwElasticFwdS2DParams {
  const T* vy;
  const T* vx;
  T* syy;
  T* sxx;
  T* syx;
  T* mv_yy;
  T* mv_xx;
  T* mv_yx;
  T* mv_xy;
  T* st_y;
  T* st_x;
  T* st_yx;
  const T* m0;
  const T* m1;
  const T* m2;
  const T* mu_s;
  const T* ay;
  const T* by;
  const T* ahy;
  const T* bhy;
  const T* ax;
  const T* bx;
  const T* ahx;
  const T* bhx;
  int64_t ny, nx, n_shots, shot_numel;
  int64_t y0, y1, x0, x1, y1_h, x1_h;
  int64_t pml_y0, pml_y1, pml_x0, pml_x1;
  int64_t pml_hy0, pml_hy1, pml_hx0, pml_hx1;
  DwPmlSlab slab;
  T dt, rdy, rdx;
  uint32_t m_batched_mask;
  int32_t is_vti, is_mpml;
};

/* Fused all-component kinematic backward V^T */
template <typename T>
struct DwElasticBwdVAllParams {
  const T* q_n[3];
  const T* q_s0[3];
  const T* q_s1[3];
  T* v_adj[3];
  int64_t nz, ny, nx, n_shots, shot_numel;
  int64_t z0, z1, y0, y1, x0, x1, z1_h, y1_h, x1_h;
  T rd[3];
  int32_t ndim;
};

/* Fused all-component kinematic backward S^T */
template <typename T>
struct DwElasticBwdSigmaAllParams {
  const T* p_n[3];
  const T* p12[3];
  const T* p21[3];
  T* s_n[3];
  T* s_sh[3];
  int64_t nz, ny, nx, n_shots, shot_numel;
  int64_t z0, z1, y0, y1, x0, x1, z1_h, y1_h, x1_h;
  T rd[3];
  int32_t ndim;
};

/* Fused 3D Stage V Forward (axis-sparse 2.5D Z-streaming + XY SMEM!) */
template <typename T>
struct DwElasticFwdV3DParams {
  const T* s_n[3];  /* szz, syy, sxx */
  const T* s_sh[3]; /* szy, szx, syx */
  T* v[3];          /* vz, vy, vx */
  T* ms_n[3];
  T* ms_sh[6];
  T* wst[3];
  const T* buoy[3];
  const T* a[3];
  const T* b[3];
  const T* ah[3];
  const T* bh[3];
  int64_t nz, ny, nx, n_shots, shot_numel;
  int64_t z0, z1, y0, y1, x0, x1;
  int64_t z1_h, y1_h, x1_h;
  int64_t pml_lo[3], pml_hi[3], pml_h_lo[3], pml_h_hi[3];
  DwPmlSlab slab;
  T dt, rd[3];
  uint32_t b_batched_mask;
  int32_t is_mpml;
};

/* Fused 3D Stage S Forward (high-occupancy direct 3D for elastic & VTI) */
template <typename T>
struct DwElasticFwdS3DParams {
  const T* v[3];
  T* s_n[3];
  T* s_sh[3];
  T* mv_n[3];
  T* mv_sh[6];
  T* st_n[3];
  T* st_sh[3];
  T* mv_collar;
  const T* m_n[4];
  const T* m_sh[3];
  const T* a[3];
  const T* b[3];
  const T* ah[3];
  const T* bh[3];
  int64_t nz, ny, nx, n_shots, shot_numel;
  int64_t z0, z1, y0, y1, x0, x1;
  int64_t z1_h, y1_h, x1_h;
  int64_t pml_lo[3], pml_hi[3], pml_h_lo[3], pml_h_hi[3];
  DwElasticCollarMeta collar;
  DwPmlSlab slab;
  T dt, rd[3];
  uint32_t m_batched_mask;
  int32_t is_vti, is_mpml;
};

/* 3D velocity-carrier backward gradient reconstruction (CPU & CUDA unfused) */
template <typename T>
struct DwElasticBwdGradS3DVcParams {
  const T* v_st[3];
  const T* mv_collar;
  const T* s_n[3];
  const T* s_sh[3];
  T* gm_n[4];
  T* gm_sh[3];
  int64_t nz, ny, nx, n_shots, shot_numel;
  int64_t z0, z1, y0, y1, x0, x1;
  int64_t z1_h, y1_h, x1_h;
  DwElasticCollarMeta collar;
  T dt, sr, rd[3];
  uint32_t gm_active_mask;
  uint32_t gm_per_shot_mask;
  int32_t mode; /* 0=elastic, 1=elastic_vti */
};

/* Fused CUDA 3D backward prep_s + velocity-carrier grad reconstruction */
template <typename T>
struct DwElasticBwdPrepS3DVcParams {
  DwElasticBwdV3DFusedParams<T> base;
  const T* v_st[3];
  const T* mv_collar;
  DwElasticCollarMeta collar;
};

#ifndef __CUDACC__
#ifdef __cplusplus
extern "C" {
#endif

DW_DECL_CPU_ACC(dw_elastic_fwd_v_cpu, DwElasticFwdVParams)
DW_DECL_CPU_ACC(dw_elastic_fwd_norm_cpu, DwElasticFwdNormParams)
DW_DECL_CPU_ACC(dw_elastic_fwd_shear_cpu, DwElasticFwdShearParams)
DW_DECL_CPU_ACC(dw_elastic_bwd_v_cpu, DwElasticBwdVParams)
DW_DECL_CPU_ACC(dw_elastic_bwd_sigma_cpu, DwElasticBwdSigmaParams)
DW_DECL_CPU_ACC(dw_elastic_bwd_grad_s_3d_vc_cpu, DwElasticBwdGradS3DVcParams)

int dw_elastic_execute(const DwCall* call);
int dw_elastic_op_stress_div(const DwCall* call, int is_adj);
int dw_elastic_op_strain_rate(const DwCall* call, int is_adj);

#ifdef __cplusplus
}
#endif
#endif /* !__CUDACC__ */

#endif /* DW_ELASTIC_H */
