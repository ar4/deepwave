/* dw_nodal.h — Regular 2nd-order nodal wave-equation core (scalar,
 * scalar_born).
 *
 * Shared parameter structs and host dispatch declarations for 1D/2D/3D,
 * accuracy={2,4,6,8}, dtype={f32,f64}, CPU (O(D) L1 row-tiled PML) & CUDA
 * (2.5D Z-streaming + XY shared memory).
 */
#ifndef DW_NODAL_H
#define DW_NODAL_H

#include <stdint.h>

#include "dw_abi.h"
#include "dw_stencils.h"

template <typename T>
struct DwNodalFwdParams {
  const T* wfc;
  T* wfp;
  T* w_store;       /* optional output: 2*v*dt2*w (scalar) or w (born) */
  T* w_bg_out;      /* optional output: raw w_bg for Born sc coupling */
  const T* extra_w; /* optional input: w_bg for Born scattered pass */
  const T* v;
  const T* scatter; /* optional: Born scatter potential */
  const T* psiz;
  T* psizn;
  T* zetaz;
  const T* psiy;
  T* psiyn;
  T* zetay;
  const T* psix;
  T* psixn;
  T* zetax;
  const T* az;
  const T* bz;
  const T* dbz;
  const T* ay;
  const T* by;
  const T* dby;
  const T* ax;
  const T* bx;
  const T* dbx;
  int64_t nz, ny, nx, n_shots, shot_numel;
  int64_t z0, z1, y0, y1, x0, x1;
  int64_t pml_z0, pml_z1, pml_y0, pml_y1, pml_x0, pml_x1;
  DwPmlSlab slab;
  T dt2, rdz, rdy, rdx, rdz2, rdy2, rdx2;
  int32_t ndim;
  int32_t v_batched;
  int32_t sc_batched;
  int32_t store_mode_scale; /* 0=none, 1=store 2*v*dt2*w (scalar), 2=store raw w
                               (born) */
};

template <typename T>
struct DwNodalBwdParams {
  const T* q; /* pointwise dual: v^2*dt2*wfc (+ 2*v*sc*dt2*wfcsc for Born bg) */
  const T* wfc;
  T* wfp;
  const T* psiz;
  T* psizn;
  const T* zetaz;
  T* zetazn;
  const T* psiy;
  T* psiyn;
  const T* zetay;
  T* zetayn;
  const T* psix;
  T* psixn;
  const T* zetax;
  T* zetaxn;
  const T* az;
  const T* bz;
  const T* dbz;
  const T* ay;
  const T* by;
  const T* dby;
  const T* ax;
  const T* bx;
  const T* dbx;
  int64_t nz, ny, nx, n_shots, shot_numel;
  int64_t z0, z1, y0, y1, x0, x1;
  int64_t pml_z0, pml_z1, pml_y0, pml_y1, pml_x0, pml_x1;
  DwPmlSlab slab;
  T rdz, rdy, rdx, rdz2, rdy2, rdx2;
  int32_t ndim;
};

/* Fused scalar_born CUDA forward (1 launch/step, zero w_bg DRAM round-trip!) */
template <typename T>
struct DwNodalBornFwdParams {
  const T* wfc_bg;
  T* wfp_bg;
  const T* wfc_sc;
  T* wfp_sc;
  T* w_store_bg;
  T* w_store_sc;
  const T* v;
  const T* scatter;
  const T* psiz_bg;
  T* psizn_bg;
  T* zetaz_bg;
  const T* psiy_bg;
  T* psiyn_bg;
  T* zetay_bg;
  const T* psix_bg;
  T* psixn_bg;
  T* zetax_bg;
  const T* psiz_sc;
  T* psizn_sc;
  T* zetaz_sc;
  const T* psiy_sc;
  T* psiyn_sc;
  T* zetay_sc;
  const T* psix_sc;
  T* psixn_sc;
  T* zetax_sc;
  const T* az;
  const T* bz;
  const T* dbz;
  const T* ay;
  const T* by;
  const T* dby;
  const T* ax;
  const T* bx;
  const T* dbx;
  int64_t nz, ny, nx, n_shots, shot_numel;
  int64_t z0, z1, y0, y1, x0, x1;
  int64_t pml_z0, pml_z1, pml_y0, pml_y1, pml_x0, pml_x1;
  DwPmlSlab slab;
  T dt2, rdz, rdy, rdx, rdz2, rdy2, rdx2;
  int32_t ndim, v_batched, sc_batched;
};

/* Fused scalar / scalar_born CUDA backward (zero q scratch buffer when
 * !has_bc) */
template <typename T>
struct DwNodalBwdFusedParams {
  const T* wfc;
  T* wfp;
  const T* wfc_sc;
  const T* v;
  const T* scatter;
  const T* w_store;
  const T* wsc_store;
  T* grad_v;
  const T* psiz;
  T* psizn;
  const T* zetaz;
  T* zetazn;
  const T* psiy;
  T* psiyn;
  const T* zetay;
  T* zetayn;
  const T* psix;
  T* psixn;
  const T* zetax;
  T* zetaxn;
  const T* az;
  const T* bz;
  const T* dbz;
  const T* ay;
  const T* by;
  const T* dby;
  const T* ax;
  const T* bx;
  const T* dbx;
  int64_t nz, ny, nx, n_shots, shot_numel;
  int64_t z0, z1, y0, y1, x0, x1;
  int64_t pml_z0, pml_z1, pml_y0, pml_y1, pml_x0, pml_x1;
  DwPmlSlab slab;
  T dt2, sr, rdz, rdy, rdx, rdz2, rdy2, rdx2;
  int32_t ndim, v_batched, sc_batched, do_grad_v, grad_v_per_shot;
};

#ifndef __CUDACC__
#ifdef __cplusplus
extern "C" {
#endif

DW_DECL_CPU_ACC(dw_nodal_fwd_cpu, DwNodalFwdParams)
DW_DECL_CPU_ACC(dw_nodal_bwd_cpu, DwNodalBwdParams)

int dw_nodal_execute(const DwCall* call);
int dw_nodal_op_laplacian(const DwCall* call, int is_adj);

#ifdef __cplusplus
}
#endif
#endif /* !__CUDACC__ */

#endif /* DW_NODAL_H */
