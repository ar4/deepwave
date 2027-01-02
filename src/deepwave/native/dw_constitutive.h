/* dw_constitutive.h — Accuracy-independent pointwise constitutive adjoints,
 * parameter gradients, and PML memory updates across nodal, acoustic, and
 * elastic cores.
 *
 * Compiled ONCE for CPU (dw_constitutive.cpp) and ONCE per dtype for CUDA
 * (dw_constitutive.cu -> constitutive_f32 [SASS+PTX], constitutive_f64 [PTX]),
 * eliminating 4x accuracy duplication and replacing dw_rheology.{h,cpp,cu}.
 */
#ifndef DW_CONSTITUTIVE_H
#define DW_CONSTITUTIVE_H

#include <stdint.h>

#include "dw_abi.h"
#include "dw_stencils.h"

#define DW_MAX_MECH_C 8

/* ---- Nodal (scalar & scalar_born) backward pointwise dual prep ---------- */
template <typename T>
struct DwNodalBwdPrepParams {
  const T* wfc_bg;
  const T* wfc_sc;
  T* q_bg;
  T* q_sc;
  const T* v;
  const T* scatter;
  const T* w_store;
  const T* wsc_store;
  T* grad_v;
  T* grad_sc;
  int64_t nz, ny, nx, n_shots, shot_numel;
  int64_t z0, z1, y0, y1, x0, x1;
  T dt2, sr;
  int32_t mode; /* 0=scalar, 1=born_bwd_sc, 2=born_full_bwd */
  int32_t v_batched;
  int32_t sc_batched;
  int32_t do_grad_v;
  int32_t do_grad_sc;
  int32_t grad_v_per_shot;
  int32_t grad_sc_per_shot;
};

/* ---- Acoustic family pointwise C_p^T, C_v^T, and psi_adj updates -------- */
template <typename T>
struct DwAcousticBwdPrepPParams {
  const T* p_adj;
  const T* p2_adj;
  T* rmem_adj;
  T* dbar0;
  T* dbar1;
  const T* m0;
  const T* m1;
  const T* m2;
  const T* st0;
  const T* st1;
  const T* st2;
  const T* r_stores[DW_MAX_MECH_C];
  T* gm0;
  T* gm1;
  T* gm2;
  int64_t nz, ny, nx, n_shots, shot_numel;
  int64_t z0, z1, y0, y1, x0, x1;
  T dt, sr;
  int32_t ndim, mode, n_mech, ar_is_1d;
  int32_t m0_batched, m1_batched, m2_batched;
  int32_t do_gm0, do_gm1, do_gm2;
  int32_t gm0_per_shot, gm1_per_shot, gm2_per_shot;
};

template <typename T>
struct DwAcousticBwdPrepVParams {
  const T* v_adj;
  const T* v_sc_adj;
  T* bbar;
  T* bbar_sc;
  const T* buoy;
  const T* dbuoy;
  const T* bst;
  const T* bst_sc;
  T* grad_b;
  T* grad_db;
  int64_t nz, ny, nx, n_shots, shot_numel;
  int64_t z0, z1, y0, y1, x0, x1;
  T s_dt, sr;
  int32_t mode; /* 0=base/vti/visco, 1=born_bwd_sc, 2=born_full_bwd */
  int32_t b_batched, db_batched;
  int32_t do_gb, do_gdb;
  int32_t gb_per_shot, gdb_per_shot;
};

template <typename T>
struct DwAcousticBwdPsiParams {
  T* psi;
  const T* bbar;
  const T* ah;
  int64_t nz, ny, nx, n_shots, shot_numel;
  int64_t z0, z1, y0, y1, x0, x1;
  int64_t pml_z0, pml_z1, pml_y0, pml_y1, pml_x0, pml_x1;
  DwPmlSlab slab;
  int32_t ndim, axis, is_mpml;
};

/* Accuracy-independent fused multi-axis CUDA psi_adj in-place update */
template <typename T>
struct DwAcousticBwdPsiAllParams {
  const T* v_adj[3];
  const T* buoy[3];
  T* psi[3];
  const T* ah[3];
  int64_t nz, ny, nx, n_shots, shot_numel;
  int64_t z0, z1, y0, y1, x0, x1;
  int64_t z1_h, y1_h, x1_h;
  int64_t pml_b_lo[3], pml_b_hi[3], pml_bh_lo[3], pml_bh_hi[3];
  DwPmlSlab slab;
  T s_dt;
  uint32_t b_batched_mask;
  int32_t ndim, is_mpml;
};

/* ---- Elastic family pointwise C_s^T, C_v^T, and PML memory updates ------ */
template <typename T>
struct DwElasticBwdPrepNormParams {
  const T* s[3];
  const T* s_sc[3];
  T* mv[3];
  T* mv_sc[3];
  T* q[3];
  T* q_sc[3];
  const T* st[3];
  const T* st_sc[3];
  const T* m[9];
  T* gm[9];
  T* r_k;
  T* r_d1;
  T* r_d2;
  const T* r_st_k[DW_MAX_MECH_C];
  const T* r_st_d1[DW_MAX_MECH_C];
  const T* r_st_d2[DW_MAX_MECH_C];
  const T* a[3];
  const T* b[3];
  int64_t nz, ny, nx, n_shots, shot_numel;
  int64_t z0, z1, y0, y1, x0, x1;
  int64_t pml_lo[3], pml_hi[3];
  DwPmlSlab slab;
  T dt, sr;
  uint32_t m_batched_mask;
  uint32_t gm_per_shot_mask;
  uint32_t gm_active_mask;
  int32_t ndim, mode, is_mpml, n_mech, ar_is_1d;
};

template <typename T>
struct DwElasticBwdPrepShearParams {
  const T* s;
  const T* s_sc;
  T* mv12;
  T* mv21;
  T* mv12_sc;
  T* mv21_sc;
  T* q12;
  T* q21;
  T* q12_sc;
  T* q21_sc;
  const T* st;
  const T* st_sc;
  const T* m[3];
  T* gm[3];
  T* r_p;
  const T* r_st[DW_MAX_MECH_C];
  const T* ah1;
  const T* bh1;
  const T* ah2;
  const T* bh2;
  int64_t nz, ny, nx, n_shots, shot_numel;
  int64_t z0, z1, y0, y1, x0, x1;
  int64_t act_hi1, act_hi2;
  int64_t pml_lo[3], pml_hi[3], pml_h_lo[3], pml_h_hi[3];
  DwPmlSlab slab;
  T dt, sr;
  uint32_t m_batched_mask;
  uint32_t gm_per_shot_mask;
  uint32_t gm_active_mask;
  int32_t ndim, d1, d2, mode, is_mpml, n_mech, ar_is_1d;
};

template <typename T>
struct DwElasticBwdPrepVParams {
  const T* v;
  const T* v_sc;
  T* ms_n;
  T* ms_s0;
  T* ms_s1;
  T* ms_n_sc;
  T* ms_s0_sc;
  T* ms_s1_sc;
  T* p_n;
  T* p_s0;
  T* p_s1;
  T* p_n_sc;
  T* p_s0_sc;
  T* p_s1_sc;
  const T* buoy;
  const T* dbuoy;
  const T* wst;
  const T* wst_sc;
  T* gb;
  T* gdb;
  const T* ah_ax;
  const T* bh_ax;
  const T* a_o0;
  const T* b_o0;
  const T* a_o1;
  const T* b_o1;
  int64_t nz, ny, nx, n_shots, shot_numel;
  int64_t z0, z1, y0, y1, x0, x1;
  int64_t act_hi_ax;
  int64_t pml_lo[3], pml_hi[3], pml_h_lo[3], pml_h_hi[3];
  DwPmlSlab slab;
  T dt, sr;
  int32_t ndim, axis, o0, o1, n_sh;
  int32_t mode, is_mpml;
  int32_t b_batched, db_batched, do_gb, gb_per_shot, do_gdb, gdb_per_shot;
};

/* Shared structs for fused 2D/3D elastic backward prep & PML kernels
 * (compiled ONCE in dw_constitutive.cu, referenced by dw_elastic.cu!) */
template <typename T>
struct DwElasticBwdV3DFusedParams {
  const T* s_n[3];
  const T* s_sh[3];
  T* q_n[3];
  T* q_sh[3];
  T* v_adj[3];
  T* mv_n[3];
  T* mv_sh[6];
  const T* st_n[3];
  const T* st_sh[3];
  const T* m_n[4];
  const T* m_sh[3];
  T* gm_n[4];
  T* gm_sh[3];
  const T* a[3];
  const T* b[3];
  const T* ah[3];
  const T* bh[3];
  int64_t nz, ny, nx, n_shots, shot_numel;
  int64_t z0, z1, y0, y1, x0, x1;
  int64_t z1_h, y1_h, x1_h;
  int64_t pml_lo[3], pml_hi[3], pml_h_lo[3], pml_h_hi[3];
  DwPmlSlab slab;
  T dt, sr, rd[3];
  uint32_t m_batched_mask, gm_active_mask, gm_per_shot_mask;
  int32_t is_vti, is_mpml;
};

template <typename T>
struct DwElasticBwdS3DFusedParams {
  const T* v_adj[3];
  T* b_w[3];
  T* s_n[3];
  T* s_sh[3];
  T* ms_n[3];
  T* ms_sh[6];
  const T* wst[3];
  const T* buoy[3];
  T* gbuoy[3];
  const T* a[3];
  const T* b[3];
  const T* ah[3];
  const T* bh[3];
  int64_t nz, ny, nx, n_shots, shot_numel;
  int64_t z0, z1, y0, y1, x0, x1;
  int64_t z1_h, y1_h, x1_h;
  int64_t pml_lo[3], pml_hi[3], pml_h_lo[3], pml_h_hi[3];
  DwPmlSlab slab;
  T dt, sr, rd[3];
  uint32_t b_batched_mask, gb_active_mask, gb_per_shot_mask;
  int32_t is_mpml;
};

/* Fused 3D viscoelastic backward prep_s (all 3 normal + 3 shear + 6 GSLS
 * memory groups + mv_n PML in ONE launch; compiled once in dw_constitutive.cu,
 * extended with velocity-carrier reconstruction in dw_elastic.cu).
 * Bit layout of m_batched_mask / gm_active_mask / gm_per_shot_mask matches
 * call->model[0..14]:
 *   0..2 = bulk (m1, c2, ar), 3..5 = dev (m1, c2, ar),
 *   6..8 = sh0(zy), 9..11 = sh1(zx), 12..14 = sh2(yx). */
template <typename T>
struct DwElasticBwdPrepS3DViscoParams {
  const T* s_n[3];
  const T* s_sh[3];
  T* q_n[3];
  T* q_sh[3];
  T* mv_n[3];
  const T* st_n[3];
  const T* st_sh[3];
  const T* m_n[6];
  const T* m_sh[9];
  T* gm_n[6];
  T* gm_sh[9];
  T* r_grp[6];
  const T* r_st[6][DW_MAX_MECH_C];
  const T* a[3];
  const T* b[3];
  int64_t nz, ny, nx, n_shots, shot_numel;
  int64_t z0, z1, y0, y1, x0, x1;
  int64_t z1_h, y1_h, x1_h;
  int64_t pml_lo[3], pml_hi[3];
  DwPmlSlab slab;
  T dt, sr, rd[3];
  uint32_t m_batched_mask, gm_active_mask, gm_per_shot_mask;
  int32_t is_mpml, n_mech, ar_is_1d;
};

#ifndef __CUDACC__
#ifdef __cplusplus
extern "C" {
#endif

int dw_nodal_bwd_prep_f32(int is_cuda, int device_id, void* stream,
                          const DwNodalBwdPrepParams<float>* p,
                          int64_t shot_idx);
int dw_nodal_bwd_prep_f64(int is_cuda, int device_id, void* stream,
                          const DwNodalBwdPrepParams<double>* p,
                          int64_t shot_idx);

int dw_acoustic_bwd_prep_p_f32(int is_cuda, int device_id, void* stream,
                               const DwAcousticBwdPrepPParams<float>* p,
                               int64_t shot_idx);
int dw_acoustic_bwd_prep_p_f64(int is_cuda, int device_id, void* stream,
                               const DwAcousticBwdPrepPParams<double>* p,
                               int64_t shot_idx);

int dw_acoustic_bwd_prep_v_f32(int is_cuda, int device_id, void* stream,
                               const DwAcousticBwdPrepVParams<float>* p,
                               int64_t shot_idx);
int dw_acoustic_bwd_prep_v_f64(int is_cuda, int device_id, void* stream,
                               const DwAcousticBwdPrepVParams<double>* p,
                               int64_t shot_idx);

int dw_acoustic_bwd_psi_f32(int is_cuda, int device_id, void* stream,
                            const DwAcousticBwdPsiParams<float>* p,
                            int64_t shot_idx);
int dw_acoustic_bwd_psi_f64(int is_cuda, int device_id, void* stream,
                            const DwAcousticBwdPsiParams<double>* p,
                            int64_t shot_idx);

int dw_elastic_bwd_prep_norm_f32(int is_cuda, int device_id, void* stream,
                                 const DwElasticBwdPrepNormParams<float>* p,
                                 int64_t shot_idx);
int dw_elastic_bwd_prep_norm_f64(int is_cuda, int device_id, void* stream,
                                 const DwElasticBwdPrepNormParams<double>* p,
                                 int64_t shot_idx);

int dw_elastic_bwd_prep_shear_f32(int is_cuda, int device_id, void* stream,
                                  const DwElasticBwdPrepShearParams<float>* p,
                                  int64_t shot_idx);
int dw_elastic_bwd_prep_shear_f64(int is_cuda, int device_id, void* stream,
                                  const DwElasticBwdPrepShearParams<double>* p,
                                  int64_t shot_idx);

int dw_elastic_bwd_prep_v_f32(int is_cuda, int device_id, void* stream,
                              const DwElasticBwdPrepVParams<float>* p,
                              int64_t shot_idx);
int dw_elastic_bwd_prep_v_f64(int is_cuda, int device_id, void* stream,
                              const DwElasticBwdPrepVParams<double>* p,
                              int64_t shot_idx);

#ifdef __cplusplus
}
#endif
#endif /* !__CUDACC__ */

#endif /* DW_CONSTITUTIVE_H */
