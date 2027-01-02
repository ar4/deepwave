/* dw_nodal_driver.cpp — Nodal wave-equation orchestrator (scalar, scalar_born,
 * 1D/2D/3D, CPU & CUDA, C-PML + free/rigid/periodic BCs).
 */
#include <stdint.h>
#include <string.h>

#include "dw_abi.h"
#include "dw_boundary.h"
#include "dw_constitutive.h"
#include "dw_cuda_driver.h"
#include "dw_dispatch.h"
#include "dw_nodal.h"
#include "dw_storage.h"

namespace {

template <typename T>
int launch_nodal_fwd(const DwCall* call, const DwNodalFwdParams<T>* P,
                     int64_t shot_idx) {
  const DwGrid& G = call->grid;
  if (!G.is_cuda) {
    DW_DISPATCH_CPU_ACC(G, dw_nodal_fwd_cpu, P, shot_idx);
    return 0;
  }

  const char* mod = dw_core_mod_name(DW_CORE_SCALAR, G.dtype, G.accuracy);
  if (G.ndim == 2 && !P->extra_w) {
    const char* fn =
        (sizeof(T) == 4) ? "dw_nodal_fwd_f32_2d" : "dw_nodal_fwd_f64_2d";
    unsigned const by2 = (sizeof(T) == 8) ? 4u : 8u;
    unsigned gx = 0u, gy = 0u, gz = 0u;
    dw_compute_gpu_grid(2, 1, P->y1 - P->y0, P->x1 - P->x0, G.n_shots, 32u, by2,
                        1u, &gx, &gy, &gz);
    DwNodalFwdParams<T> cur = *P;
    return dw_cuda_launch_1(G.device_id, mod, fn, gx, gy, gz, 32u, by2, 1u,
                            G.stream, &cur);
  }
  if (G.ndim == 3) {
    const char* fn =
        (sizeof(T) == 4) ? "dw_nodal_fwd_3d_f32" : "dw_nodal_fwd_3d_f64";
    DwNodalFwdParams<T> cur = *P;
    unsigned gx = 0u, gy = 0u, gz = 0u;
    dw_compute_gpu_grid_25d(P->z1 - P->z0, P->y1 - P->y0, P->x1 - P->x0,
                            G.n_shots, 32, &gx, &gy, &gz);
    return dw_cuda_launch_1(G.device_id, mod, fn, gx, gy, gz, 32u, 8u, 1u,
                            G.stream, &cur);
  }
  const char* fn = (sizeof(T) == 4) ? "dw_nodal_fwd_f32" : "dw_nodal_fwd_f64";
  unsigned const bx = (G.ndim == 1) ? 128u : 32u;
  unsigned const by = (G.ndim == 1) ? 1u : 4u;
  DwNodalFwdParams<T> cur = *P;
  unsigned gx = 0u, gy = 0u, gz = 0u;
  dw_compute_gpu_grid(G.ndim, cur.z1 - cur.z0, cur.y1 - cur.y0, cur.x1 - cur.x0,
                      G.n_shots, bx, by, 1u, &gx, &gy, &gz);
  return dw_cuda_launch_1(G.device_id, mod, fn, gx, gy, gz, bx, by, 1u,
                          G.stream, &cur);
}

template <typename T>
int launch_nodal_bwd(const DwCall* call, const DwNodalBwdParams<T>* P,
                     int64_t shot_idx) {
  const DwGrid& G = call->grid;
  if (!G.is_cuda) {
    DW_DISPATCH_CPU_ACC(G, dw_nodal_bwd_cpu, P, shot_idx);
    return 0;
  }

  const char* mod = dw_core_mod_name(DW_CORE_SCALAR, G.dtype, G.accuracy);
  const char* fn = (sizeof(T) == 4) ? "dw_nodal_bwd_f32" : "dw_nodal_bwd_f64";
  unsigned bx = (G.ndim == 1) ? 128u : 32u;
  unsigned by =
      (G.ndim == 1)
          ? 1u
          : (G.ndim == 2 ? ((G.accuracy == 2 || sizeof(T) == 8) ? 4u : 8u)
                         : 4u);
  unsigned bz =
      (G.ndim == 3) ? ((G.accuracy == 2 || sizeof(T) == 8) ? 1u : 2u) : 1u;
  DwNodalBwdParams<T> cur = *P;
  unsigned gx = 0u, gy = 0u, gz = 0u;
  dw_compute_gpu_grid(G.ndim, cur.z1 - cur.z0, cur.y1 - cur.y0, cur.x1 - cur.x0,
                      G.n_shots, bx, by, bz, &gx, &gy, &gz);
  return dw_cuda_launch_1(G.device_id, mod, fn, gx, gy, gz, bx, by, bz,
                          G.stream, &cur);
}

template <typename T>
struct NodalRunner {
  const DwCall* call;
  const DwGrid& G;
  int64_t P;
  int64_t nz, ny, nx, shot_numel;
  DwPmlSlab slab;
  int64_t z0, z1, y0, y1, x0, x1;
  bool is_born, is_fwd, is_bwd_sc, is_born_full_bwd;
  DwStorageSession sess{};
  bool sess_open = false;
  int64_t n_outer_shots;
  int n_shot_threads;
  DwCpuShotGradScratch<T> cpu_gscr;
  const char* nodal_mod;
  dw_cufunction fn_born_fwd = nullptr;
  dw_cufunction fn_bwd_fused = nullptr;
  dw_cufunction fn_bwd_sc = nullptr;
  dw_cufunction fn_bwd_bg = nullptr;

  explicit NodalRunner(const DwCall* c)
      : call(c),
        G(c->grid),
        P(c->grid.accuracy / 2),
        nz(c->grid.dims[0]),
        ny(c->grid.dims[1]),
        nx(c->grid.dims[2]),
        shot_numel(c->grid.dims[0] * c->grid.dims[1] * c->grid.dims[2]),
        slab(dw_make_slab(c->grid)),
        z0((c->grid.ndim >= 3) ? (c->grid.accuracy / 2) : 0),
        z1((c->grid.ndim >= 3) ? (c->grid.dims[0] - c->grid.accuracy / 2) : 1),
        y0((c->grid.ndim >= 2) ? (c->grid.accuracy / 2) : 0),
        y1((c->grid.ndim >= 2) ? (c->grid.dims[1] - c->grid.accuracy / 2) : 1),
        x0(c->grid.accuracy / 2),
        x1(c->grid.dims[2] - c->grid.accuracy / 2),
        is_born(c->rheology == DW_RHEO_SCALAR_BORN),
        is_fwd(c->direction == DW_FWD),
        is_bwd_sc(c->direction == DW_BWD_SC),
        is_born_full_bwd(is_born && c->direction == DW_BWD),
        n_outer_shots(c->grid.is_cuda ? 1 : c->grid.n_shots),
        n_shot_threads(dw_choose_cpu_shot_threads(c->grid, shot_numel)),
        nodal_mod(dw_core_mod_name(DW_CORE_SCALAR, c->grid.dtype,
                                   c->grid.accuracy)) {}

  int setup() {
    if (dw_storage_open(&sess, call, is_fwd ? 1 : 0) != 0) return -1;
    sess_open = true;

    int rc = 0;
    if (!is_fwd && n_shot_threads > 1) {
      rc = cpu_gscr.init(call, n_shot_threads, [&](int) { return shot_numel; });
      if (rc != 0) return rc;
    }

    if (!is_fwd) {
      rc = dw_negate_buf(G.is_cuda, G.device_id, G.stream, G.dtype,
                         G.n_shots * shot_numel, call->state[1]);
      if (rc != 0) return rc;
      if (is_born_full_bwd) {
        rc = dw_negate_buf(G.is_cuda, G.device_id, G.stream, G.dtype,
                           G.n_shots * shot_numel, call->state[15]);
        if (rc != 0) return rc;
      }
      if (!G.is_cuda || G.has_bc) {
        if (call->n_work > 0 && call->work[0]) {
          rc = dw_zero_buf(G.is_cuda, G.device_id, G.stream, G.dtype,
                           G.n_shots * shot_numel, call->work[0]);
          if (rc != 0) return rc;
        }
        if (is_born_full_bwd && call->n_work > 1 && call->work[1]) {
          rc = dw_zero_buf(G.is_cuda, G.device_id, G.stream, G.dtype,
                           G.n_shots * shot_numel, call->work[1]);
          if (rc != 0) return rc;
        }
      }
    }

    /* Hoist hot CUDA CUfunction handles out of the time loop */
    if (G.is_cuda) {
      if (is_fwd && is_born) {
        const char* fn = (G.ndim == 2)
                             ? ((sizeof(T) == 4) ? "dw_nodal_born_fwd_f32_2d"
                                                 : "dw_nodal_born_fwd_f64_2d")
                             : ((sizeof(T) == 4) ? "dw_nodal_born_fwd_f32"
                                                 : "dw_nodal_born_fwd_f64");
        fn_born_fwd = dw_cuda_get_fn(G.device_id, nodal_mod, fn);
        if (!fn_born_fwd) return -1;
      } else if (!is_fwd && !G.has_bc) {
        if (!is_born) {
          const char* fn = (G.ndim == 2)
                               ? ((sizeof(T) == 4) ? "dw_nodal_bwd_2d_f32"
                                                   : "dw_nodal_bwd_2d_f64")
                               : ((sizeof(T) == 4) ? "dw_nodal_bwd_fused_f32"
                                                   : "dw_nodal_bwd_fused_f64");
          fn_bwd_fused = dw_cuda_get_fn(G.device_id, nodal_mod, fn);
          if (!fn_bwd_fused) return -1;
        } else {
          const char* fn_s =
              (G.ndim == 2)
                  ? ((sizeof(T) == 4) ? "dw_nodal_bwd_sc_fused_f32_2d"
                                      : "dw_nodal_bwd_sc_fused_f64_2d")
                  : ((sizeof(T) == 4) ? "dw_nodal_bwd_sc_fused_f32"
                                      : "dw_nodal_bwd_sc_fused_f64");
          fn_bwd_sc = dw_cuda_get_fn(G.device_id, nodal_mod, fn_s);
          if (!fn_bwd_sc) return -1;
          if (is_born_full_bwd) {
            const char* fn_b =
                (G.ndim == 2)
                    ? ((sizeof(T) == 4) ? "dw_nodal_bwd_bg_fused_f32_2d"
                                        : "dw_nodal_bwd_bg_fused_f64_2d")
                    : ((sizeof(T) == 4) ? "dw_nodal_bwd_bg_fused_f32"
                                        : "dw_nodal_bwd_bg_fused_f64");
            fn_bwd_bg = dw_cuda_get_fn(G.device_id, nodal_mod, fn_b);
            if (!fn_bwd_bg) return -1;
          }
        }
      }
    }
    return 0;
  }

  int run_fwd_step(int64_t sh_iter, int64_t shot_idx, int64_t k) {
    int rc = 0;
    int64_t const t = G.start_t + k;
    int const par = (int)(k & 1);
    int const do_store = ((t % G.step_ratio) == 0);
    int64_t const step_idx = t / G.step_ratio;
    if (do_store) {
      rc = dw_storage_begin_save_step(&sess, step_idx, G.stream);
      if (rc != 0) return rc;
    }

    T* wfc_bg = (T*)call->state[par ? 1 : 0];
    T* wfp_bg = (T*)call->state[par ? 0 : 1];
    T* psiz_bg = (T*)call->state[par ? 3 : 2];
    T* psizn_bg = (T*)call->state[par ? 2 : 3];
    T* zetaz_bg = (T*)call->state[4];
    T* psiy_bg = (T*)call->state[par ? 7 : 6];
    T* psiyn_bg = (T*)call->state[par ? 6 : 7];
    T* zetay_bg = (T*)call->state[8];
    T* psix_bg = (T*)call->state[par ? 11 : 10];
    T* psixn_bg = (T*)call->state[par ? 10 : 11];
    T* zetax_bg = (T*)call->state[12];

    int const raw_slot_bg = is_born ? 2 : 1;
    if (do_store && raw_slot_bg < sess.n_slots &&
        sess.slots[raw_slot_bg].active) {
      void* dst = dw_storage_step_ptr(&sess, raw_slot_bg, step_idx);
      if (dst) {
        size_t const bytes = (size_t)shot_numel * sizeof(T);
        if (!G.is_cuda) {
          memcpy((uint8_t*)dst + (size_t)sh_iter * bytes,
                 wfc_bg + sh_iter * shot_numel, bytes);
        } else {
          rc = dw_cuda_memcpy_dtod_async(dst, wfc_bg, (size_t)G.n_shots * bytes,
                                         G.stream);
          if (rc != 0) return rc;
        }
      }
    }

    if (G.has_bc) {
      rc = dw_bc_apply_all_axes(G.is_cuda, G.device_id, G.stream, G.dtype,
                                G.ndim, G.dims, G.n_shots, shot_idx, P, G.bc,
                                dw::DW_LINE_REG, 0, wfc_bg);
      if (rc != 0) return rc;
    }

    T* w_store_bg = (do_store && sess.n_slots > 0 && sess.slots[0].active)
                        ? (T*)dw_storage_step_ptr(&sess, 0, step_idx)
                        : nullptr;

    if (is_born && G.is_cuda) {
      T* wfc_sc = (T*)call->state[14 + (par ? 1 : 0)];
      T* wfp_sc = (T*)call->state[14 + (par ? 0 : 1)];
      if (do_store && 3 < sess.n_slots && sess.slots[3].active) {
        void* dst = dw_storage_step_ptr(&sess, 3, step_idx);
        if (dst) {
          size_t const bytes = (size_t)shot_numel * sizeof(T);
          rc = dw_cuda_memcpy_dtod_async(dst, wfc_sc, (size_t)G.n_shots * bytes,
                                         G.stream);
          if (rc != 0) return rc;
        }
      }
      if (G.has_bc) {
        rc = dw_bc_apply_all_axes(G.is_cuda, G.device_id, G.stream, G.dtype,
                                  G.ndim, G.dims, G.n_shots, shot_idx, P, G.bc,
                                  dw::DW_LINE_REG, 0, wfc_sc);
        if (rc != 0) return rc;
      }
      T* w_store_sc = (do_store && sess.n_slots > 1 && sess.slots[1].active)
                          ? (T*)dw_storage_step_ptr(&sess, 1, step_idx)
                          : nullptr;
      DwNodalBornFwdParams<T> pb{};
      pb.wfc_bg = wfc_bg;
      pb.wfp_bg = wfp_bg;
      pb.wfc_sc = wfc_sc;
      pb.wfp_sc = wfp_sc;
      pb.w_store_bg = w_store_bg;
      pb.w_store_sc = w_store_sc;
      pb.v = (const T*)call->model[0];
      pb.scatter = (const T*)call->model[1];
      pb.psiz_bg = psiz_bg;
      pb.psizn_bg = psizn_bg;
      pb.zetaz_bg = zetaz_bg;
      pb.psiy_bg = psiy_bg;
      pb.psiyn_bg = psiyn_bg;
      pb.zetay_bg = zetay_bg;
      pb.psix_bg = psix_bg;
      pb.psixn_bg = psixn_bg;
      pb.zetax_bg = zetax_bg;
      pb.psiz_sc = (T*)call->state[14 + (par ? 3 : 2)];
      pb.psizn_sc = (T*)call->state[14 + (par ? 2 : 3)];
      pb.zetaz_sc = (T*)call->state[14 + 4];
      pb.psiy_sc = (T*)call->state[14 + (par ? 7 : 6)];
      pb.psiyn_sc = (T*)call->state[14 + (par ? 6 : 7)];
      pb.zetay_sc = (T*)call->state[14 + 8];
      pb.psix_sc = (T*)call->state[14 + (par ? 11 : 10)];
      pb.psixn_sc = (T*)call->state[14 + (par ? 10 : 11)];
      pb.zetax_sc = (T*)call->state[14 + 12];
      pb.az = (const T*)call->profiles[0];
      pb.bz = (const T*)call->profiles[1];
      pb.dbz = (const T*)call->profiles[2];
      pb.ay = (const T*)call->profiles[3];
      pb.by = (const T*)call->profiles[4];
      pb.dby = (const T*)call->profiles[5];
      pb.ax = (const T*)call->profiles[6];
      pb.bx = (const T*)call->profiles[7];
      pb.dbx = (const T*)call->profiles[8];
      pb.nz = nz;
      pb.ny = ny;
      pb.nx = nx;
      pb.n_shots = G.n_shots;
      pb.shot_numel = shot_numel;
      pb.z0 = z0;
      pb.z1 = z1;
      pb.y0 = y0;
      pb.y1 = y1;
      pb.x0 = x0;
      pb.x1 = x1;
      pb.pml_z0 = G.pml_lo[0];
      pb.pml_z1 = G.pml_hi[0];
      pb.pml_y0 = G.pml_lo[1];
      pb.pml_y1 = G.pml_hi[1];
      pb.pml_x0 = G.pml_lo[2];
      pb.pml_x1 = G.pml_hi[2];
      pb.slab = slab;
      pb.dt2 = (T)(G.dt * G.dt);
      pb.rdz = (T)G.rd[0];
      pb.rdy = (T)G.rd[1];
      pb.rdx = (T)G.rd[2];
      pb.rdz2 = (T)G.rd2[0];
      pb.rdy2 = (T)G.rd2[1];
      pb.rdx2 = (T)G.rd2[2];
      pb.ndim = G.ndim;
      pb.v_batched = (int32_t)((call->model_batched_mask >> 0) & 1u);
      pb.sc_batched = (int32_t)((call->model_batched_mask >> 1) & 1u);
      unsigned const bx = (G.ndim == 1) ? 128u : 32u;
      unsigned const by =
          (G.ndim == 1) ? 1u : (G.ndim == 2 ? (sizeof(T) == 8 ? 4u : 8u) : 4u);
      unsigned const bz =
          (G.ndim == 3) ? ((G.accuracy == 2 || sizeof(T) == 8) ? 1u : 2u) : 1u;
      unsigned gx = 0u, gy = 0u, gz = 0u;
      dw_compute_gpu_grid(G.ndim, z1 - z0, y1 - y0, x1 - x0, G.n_shots, bx, by,
                          bz, &gx, &gy, &gz);
      rc = dw_cuda_launch_fn_1(fn_born_fwd, "dw_nodal_born_fwd", gx, gy, gz, bx,
                               by, bz, G.stream, &pb);
      if (rc != 0) return rc;
    } else {
      DwNodalFwdParams<T> pf{};
      pf.wfc = wfc_bg;
      pf.wfp = wfp_bg;
      pf.w_store = w_store_bg;
      pf.w_bg_out = (is_born && call->n_work > 0) ? (T*)call->work[0] : nullptr;
      pf.extra_w = nullptr;
      pf.v = (const T*)call->model[0];
      pf.scatter = nullptr;
      pf.psiz = psiz_bg;
      pf.psizn = psizn_bg;
      pf.zetaz = zetaz_bg;
      pf.psiy = psiy_bg;
      pf.psiyn = psiyn_bg;
      pf.zetay = zetay_bg;
      pf.psix = psix_bg;
      pf.psixn = psixn_bg;
      pf.zetax = zetax_bg;
      pf.az = (const T*)call->profiles[0];
      pf.bz = (const T*)call->profiles[1];
      pf.dbz = (const T*)call->profiles[2];
      pf.ay = (const T*)call->profiles[3];
      pf.by = (const T*)call->profiles[4];
      pf.dby = (const T*)call->profiles[5];
      pf.ax = (const T*)call->profiles[6];
      pf.bx = (const T*)call->profiles[7];
      pf.dbx = (const T*)call->profiles[8];
      pf.nz = nz;
      pf.ny = ny;
      pf.nx = nx;
      pf.n_shots = G.n_shots;
      pf.shot_numel = shot_numel;
      pf.z0 = z0;
      pf.z1 = z1;
      pf.y0 = y0;
      pf.y1 = y1;
      pf.x0 = x0;
      pf.x1 = x1;
      pf.pml_z0 = G.pml_lo[0];
      pf.pml_z1 = G.pml_hi[0];
      pf.pml_y0 = G.pml_lo[1];
      pf.pml_y1 = G.pml_hi[1];
      pf.pml_x0 = G.pml_lo[2];
      pf.pml_x1 = G.pml_hi[2];
      pf.slab = slab;
      pf.dt2 = (T)(G.dt * G.dt);
      pf.rdz = (T)G.rd[0];
      pf.rdy = (T)G.rd[1];
      pf.rdx = (T)G.rd[2];
      pf.rdz2 = (T)G.rd2[0];
      pf.rdy2 = (T)G.rd2[1];
      pf.rdx2 = (T)G.rd2[2];
      pf.ndim = G.ndim;
      pf.v_batched = (int32_t)((call->model_batched_mask >> 0) & 1u);
      pf.sc_batched = 0;
      pf.store_mode_scale = w_store_bg ? (is_born ? 2 : 1) : 0;

      rc = launch_nodal_fwd(call, &pf, shot_idx);
      if (rc != 0) return rc;

      if (is_born) {
        T* wfc_sc = (T*)call->state[14 + (par ? 1 : 0)];
        T* wfp_sc = (T*)call->state[14 + (par ? 0 : 1)];
        if (do_store && 3 < sess.n_slots && sess.slots[3].active) {
          void* dst = dw_storage_step_ptr(&sess, 3, step_idx);
          if (dst) {
            size_t const bytes = (size_t)shot_numel * sizeof(T);
            memcpy((uint8_t*)dst + (size_t)sh_iter * bytes,
                   wfc_sc + sh_iter * shot_numel, bytes);
          }
        }
        if (G.has_bc) {
          rc = dw_bc_apply_all_axes(G.is_cuda, G.device_id, G.stream, G.dtype,
                                    G.ndim, G.dims, G.n_shots, shot_idx, P,
                                    G.bc, dw::DW_LINE_REG, 0, wfc_sc);
          if (rc != 0) return rc;
        }
        T* w_store_sc = (do_store && sess.n_slots > 1 && sess.slots[1].active)
                            ? (T*)dw_storage_step_ptr(&sess, 1, step_idx)
                            : nullptr;
        DwNodalFwdParams<T> pf_sc = pf;
        pf_sc.wfc = wfc_sc;
        pf_sc.wfp = wfp_sc;
        pf_sc.w_store = w_store_sc;
        pf_sc.w_bg_out = nullptr;
        pf_sc.extra_w = (call->n_work > 0 && call->work)
                            ? (const T*)call->work[0]
                            : nullptr;
        pf_sc.scatter = (const T*)call->model[1];
        pf_sc.psiz = (T*)call->state[14 + (par ? 3 : 2)];
        pf_sc.psizn = (T*)call->state[14 + (par ? 2 : 3)];
        pf_sc.zetaz = (T*)call->state[14 + 4];
        pf_sc.psiy = (T*)call->state[14 + (par ? 7 : 6)];
        pf_sc.psiyn = (T*)call->state[14 + (par ? 6 : 7)];
        pf_sc.zetay = (T*)call->state[14 + 8];
        pf_sc.psix = (T*)call->state[14 + (par ? 11 : 10)];
        pf_sc.psixn = (T*)call->state[14 + (par ? 10 : 11)];
        pf_sc.zetax = (T*)call->state[14 + 12];
        pf_sc.sc_batched = (int32_t)((call->model_batched_mask >> 1) & 1u);
        pf_sc.store_mode_scale = w_store_sc ? 2 : 0;
        rc = launch_nodal_fwd(call, &pf_sc, shot_idx);
        if (rc != 0) return rc;
      }
    }

    if (do_store) {
      rc = dw_storage_save_step(&sess, step_idx, shot_idx, G.stream);
      if (rc != 0) return rc;
    }

    for (int s = 0; s < call->n_sources; ++s) {
      const DwSurveyChannel& ch = call->sources[s];
      void* dst_f =
          (ch.field_idx == 0) ? (void*)wfp_bg : call->state[14 + (par ? 0 : 1)];
      rc = dw_scatter_add(G.is_cuda, G.device_id, G.stream, G.dtype, G.n_shots,
                          shot_idx, shot_numel, ch.n_per_shot, t, ch.locations,
                          ch.amplitudes, ch.scale, dst_f);
      if (rc != 0) return rc;
    }
    for (int r = 0; r < call->n_receivers; ++r) {
      const DwSurveyChannel& ch = call->receivers[r];
      const void* src_f = (ch.field_idx == 0)
                              ? (const void*)wfc_bg
                              : (const void*)call->state[14 + (par ? 1 : 0)];
      rc = dw_gather(G.is_cuda, G.device_id, G.stream, G.dtype, G.n_shots,
                     shot_idx, shot_numel, ch.n_per_shot, t, ch.locations,
                     ch.amplitudes, ch.scale, src_f);
      if (rc != 0) return rc;
    }
    return 0;
  }

  void fill_fused_bwd_base(DwNodalBwdFusedParams<T>& pf, int base_st, int par,
                           const T* w_store_0, int v_bat) const {
    pf.wfc = (T*)call->state[base_st + (par ? 1 : 0)];
    pf.wfp = (T*)call->state[base_st + (par ? 0 : 1)];
    pf.wfc_sc = nullptr;
    pf.v = (const T*)call->model[0];
    pf.scatter = nullptr;
    pf.w_store = w_store_0;
    pf.wsc_store = nullptr;
    pf.grad_v = nullptr;
    pf.psiz = (T*)call->state[base_st + (par ? 3 : 2)];
    pf.psizn = (T*)call->state[base_st + (par ? 2 : 3)];
    pf.zetaz = (T*)call->state[base_st + (par ? 5 : 4)];
    pf.zetazn = (T*)call->state[base_st + (par ? 4 : 5)];
    pf.psiy = (T*)call->state[base_st + (par ? 7 : 6)];
    pf.psiyn = (T*)call->state[base_st + (par ? 6 : 7)];
    pf.zetay = (T*)call->state[base_st + (par ? 9 : 8)];
    pf.zetayn = (T*)call->state[base_st + (par ? 8 : 9)];
    pf.psix = (T*)call->state[base_st + (par ? 11 : 10)];
    pf.psixn = (T*)call->state[base_st + (par ? 10 : 11)];
    pf.zetax = (T*)call->state[base_st + (par ? 13 : 12)];
    pf.zetaxn = (T*)call->state[base_st + (par ? 12 : 13)];
    pf.az = (const T*)call->profiles[0];
    pf.bz = (const T*)call->profiles[1];
    pf.dbz = (const T*)call->profiles[2];
    pf.ay = (const T*)call->profiles[3];
    pf.by = (const T*)call->profiles[4];
    pf.dby = (const T*)call->profiles[5];
    pf.ax = (const T*)call->profiles[6];
    pf.bx = (const T*)call->profiles[7];
    pf.dbx = (const T*)call->profiles[8];
    pf.nz = nz;
    pf.ny = ny;
    pf.nx = nx;
    pf.n_shots = G.n_shots;
    pf.shot_numel = shot_numel;
    pf.z0 = z0;
    pf.z1 = z1;
    pf.y0 = y0;
    pf.y1 = y1;
    pf.x0 = x0;
    pf.x1 = x1;
    pf.pml_z0 = G.pml_b_lo[0];
    pf.pml_z1 = G.pml_b_hi[0];
    pf.pml_y0 = G.pml_b_lo[1];
    pf.pml_y1 = G.pml_b_hi[1];
    pf.pml_x0 = G.pml_b_lo[2];
    pf.pml_x1 = G.pml_b_hi[2];
    pf.slab = slab;
    pf.dt2 = (T)(G.dt * G.dt);
    pf.sr = (T)G.step_ratio;
    pf.rdz = (T)G.rd[0];
    pf.rdy = (T)G.rd[1];
    pf.rdx = (T)G.rd[2];
    pf.rdz2 = (T)G.rd2[0];
    pf.rdy2 = (T)G.rd2[1];
    pf.rdx2 = (T)G.rd2[2];
    pf.ndim = G.ndim;
    pf.v_batched = v_bat;
    pf.sc_batched = 0;
    pf.do_grad_v = 0;
    pf.grad_v_per_shot = 0;
  }

  int run_adj_field(int64_t shot_idx, int base_st, int par,
                    const T* q_ptr) const {
    T* wfc_f = (T*)call->state[base_st + (par ? 1 : 0)];
    T* wfp_f = (T*)call->state[base_st + (par ? 0 : 1)];
    DwNodalBwdParams<T> pb{};
    pb.q = q_ptr;
    pb.wfc = wfc_f;
    pb.wfp = wfp_f;
    pb.psiz = (T*)call->state[base_st + (par ? 3 : 2)];
    pb.psizn = (T*)call->state[base_st + (par ? 2 : 3)];
    pb.zetaz = (T*)call->state[base_st + (par ? 5 : 4)];
    pb.zetazn = (T*)call->state[base_st + (par ? 4 : 5)];
    pb.psiy = (T*)call->state[base_st + (par ? 7 : 6)];
    pb.psiyn = (T*)call->state[base_st + (par ? 6 : 7)];
    pb.zetay = (T*)call->state[base_st + (par ? 9 : 8)];
    pb.zetayn = (T*)call->state[base_st + (par ? 8 : 9)];
    pb.psix = (T*)call->state[base_st + (par ? 11 : 10)];
    pb.psixn = (T*)call->state[base_st + (par ? 10 : 11)];
    pb.zetax = (T*)call->state[base_st + (par ? 13 : 12)];
    pb.zetaxn = (T*)call->state[base_st + (par ? 12 : 13)];
    pb.az = (const T*)call->profiles[0];
    pb.bz = (const T*)call->profiles[1];
    pb.dbz = (const T*)call->profiles[2];
    pb.ay = (const T*)call->profiles[3];
    pb.by = (const T*)call->profiles[4];
    pb.dby = (const T*)call->profiles[5];
    pb.ax = (const T*)call->profiles[6];
    pb.bx = (const T*)call->profiles[7];
    pb.dbx = (const T*)call->profiles[8];
    pb.nz = nz;
    pb.ny = ny;
    pb.nx = nx;
    pb.n_shots = G.n_shots;
    pb.shot_numel = shot_numel;
    pb.z0 = z0;
    pb.z1 = z1;
    pb.y0 = y0;
    pb.y1 = y1;
    pb.x0 = x0;
    pb.x1 = x1;
    pb.pml_z0 = G.pml_b_lo[0];
    pb.pml_z1 = G.pml_b_hi[0];
    pb.pml_y0 = G.pml_b_lo[1];
    pb.pml_y1 = G.pml_b_hi[1];
    pb.pml_x0 = G.pml_b_lo[2];
    pb.pml_x1 = G.pml_b_hi[2];
    pb.slab = slab;
    pb.rdz = (T)G.rd[0];
    pb.rdy = (T)G.rd[1];
    pb.rdx = (T)G.rd[2];
    pb.rdz2 = (T)G.rd2[0];
    pb.rdy2 = (T)G.rd2[1];
    pb.rdx2 = (T)G.rd2[2];
    pb.ndim = G.ndim;

    int r_loc = launch_nodal_bwd(call, &pb, shot_idx);
    if (r_loc != 0) return r_loc;
    if (G.has_bc) {
      for (int ax = 3 - G.ndim; ax < 3; ++ax) {
        int const bl = G.bc[2LL * ax];
        int const bh = G.bc[2LL * ax + 1];
        if (bl != DW_BC_PML || bh != DW_BC_PML) {
          DwGatherPml const gpml{call->profiles[3LL * ax + 1],
                                 call->profiles[3LL * ax + 2],
                                 call->state[base_st + 4 * ax + (par ? 3 : 2)],
                                 call->state[base_st + 4 * ax + (par ? 5 : 4)],
                                 slab.hi_beg[ax],
                                 slab.shift[ax],
                                 slab.len[ax],
                                 slab.shot_numel[ax],
                                 0};
          r_loc = dw_bc_gather_reg_d2(G.is_cuda, G.device_id, G.stream, G.dtype,
                                      G.ndim, G.dims, G.n_shots, shot_idx, P,
                                      ax, bl, bh, G.rd[ax], G.rd2[ax], wfp_f,
                                      q_ptr, &gpml);
          if (r_loc != 0) return r_loc;
        }
      }
      r_loc = dw_bc_apply_all_axes(G.is_cuda, G.device_id, G.stream, G.dtype,
                                   G.ndim, G.dims, G.n_shots, shot_idx, P, G.bc,
                                   dw::DW_LINE_REG, 1, wfp_f);
      if (r_loc != 0) return r_loc;
    }
    return 0;
  }

  int run_bwd_step(int64_t shot_idx, int tid, int64_t k) {
    int rc = 0;
    int64_t const t = G.start_t - 1 - k;
    int const par = (int)(k & 1);
    int const do_grad = ((t % G.step_ratio) == 0);
    int64_t const step_idx = t / G.step_ratio;

    if (do_grad) {
      rc = dw_storage_load_step(&sess, step_idx, shot_idx, G.stream);
      if (rc != 0) return rc;
    }

    T* wfc_0 = (T*)call->state[par ? 1 : 0];
    T* wfp_0 = (T*)call->state[par ? 0 : 1];
    T* wfc_sc =
        is_born_full_bwd ? (T*)call->state[14 + (par ? 1 : 0)] : nullptr;
    T* wfp_sc =
        is_born_full_bwd ? (T*)call->state[14 + (par ? 0 : 1)] : nullptr;

    int const v_bat = (int)((call->model_batched_mask >> 0) & 1u);
    int gv_ps = 0;
    const T* const w_store_0 =
        (do_grad && sess.n_slots > 0 && sess.slots[0].active)
            ? (const T*)dw_storage_step_ptr(&sess, 0, step_idx)
            : nullptr;
    T* const grad_v_0 =
        !is_bwd_sc ? dw_resolve_grad_ptr(call, cpu_gscr, 0, tid, false, &gv_ps)
                   : nullptr;

    if (G.is_cuda && !G.has_bc) {
      if (!is_born) {
        DwNodalBwdFusedParams<T> pf{};
        fill_fused_bwd_base(pf, 0, par, w_store_0, v_bat);
        pf.grad_v = grad_v_0;
        pf.do_grad_v =
            (do_grad && ((call->model_grad_mask >> 0) & 1u) && w_store_0);
        pf.grad_v_per_shot = gv_ps;

        if (G.ndim == 3) {
          unsigned const bz3 = (sizeof(T) == 8) ? 1u : 2u;
          unsigned gx = 0u, gy = 0u, gz = 0u;
          dw_compute_gpu_grid(3, z1 - z0, y1 - y0, x1 - x0, G.n_shots, 32u, 4u,
                              bz3, &gx, &gy, &gz);
          rc = dw_cuda_launch_fn_1(fn_bwd_fused, "dw_nodal_bwd_fused", gx, gy,
                                   gz, 32u, 4u, bz3, G.stream, &pf);
        } else if (G.ndim == 2) {
          unsigned gx = 0u, gy = 0u, gz = 0u;
          dw_compute_gpu_grid(2, 1, y1 - y0, x1 - x0, G.n_shots, 32u, 8u, 1u,
                              &gx, &gy, &gz);
          rc = dw_cuda_launch_fn_1(fn_bwd_fused, "dw_nodal_bwd_2d", gx, gy, gz,
                                   32u, 8u, 1u, G.stream, &pf);
        } else {
          unsigned gx = 0u, gy = 0u, gz = 0u;
          dw_compute_gpu_grid(1, 1, 1, x1 - x0, G.n_shots, 128u, 1u, 1u, &gx,
                              &gy, &gz);
          rc = dw_cuda_launch_fn_1(fn_bwd_fused, "dw_nodal_bwd_fused", gx, gy,
                                   gz, 128u, 1u, 1u, G.stream, &pf);
        }
        if (rc != 0) return rc;
      } else {
        int const sc_bat = (int)((call->model_batched_mask >> 1) & 1u);
        int gsc_ps = 0;
        T* grad_sc_ptr =
            dw_resolve_grad_ptr(call, cpu_gscr, 1, tid, false, &gsc_ps);
        int const do_grad_sc =
            (do_grad && ((call->model_grad_mask >> 1) & 1u) && w_store_0);

        unsigned const bx = (G.ndim == 1) ? 128u : 32u;
        unsigned const by =
            (G.ndim == 1) ? 1u
                          : (G.ndim == 2 ? (sizeof(T) == 8 ? 4u : 8u) : 4u);
        unsigned const bz =
            (G.ndim == 3) ? ((G.accuracy == 2 || sizeof(T) == 8) ? 1u : 2u)
                          : 1u;
        unsigned gx = 0u, gy = 0u, gz = 0u;
        dw_compute_gpu_grid(G.ndim, z1 - z0, y1 - y0, x1 - x0, G.n_shots, bx,
                            by, bz, &gx, &gy, &gz);

        DwNodalBwdFusedParams<T> pf_sc{};
        fill_fused_bwd_base(pf_sc, is_bwd_sc ? 0 : 14, par, w_store_0, v_bat);
        pf_sc.grad_v = grad_sc_ptr;
        pf_sc.do_grad_v = do_grad_sc;
        pf_sc.grad_v_per_shot = gsc_ps;
        rc = dw_cuda_launch_fn_1(fn_bwd_sc, "dw_nodal_bwd_sc_fused", gx, gy, gz,
                                 bx, by, bz, G.stream, &pf_sc);
        if (rc != 0) return rc;

        if (is_born_full_bwd) {
          DwNodalBwdFusedParams<T> pf_bg{};
          fill_fused_bwd_base(pf_bg, 0, par, w_store_0, v_bat);
          pf_bg.wfc_sc = wfc_sc;
          pf_bg.scatter = (const T*)call->model[1];
          pf_bg.sc_batched = sc_bat;
          pf_bg.wsc_store =
              (do_grad && sess.n_slots > 1 && sess.slots[1].active)
                  ? (const T*)dw_storage_step_ptr(&sess, 1, step_idx)
                  : nullptr;
          pf_bg.grad_v = grad_v_0;
          pf_bg.do_grad_v =
              (do_grad && ((call->model_grad_mask >> 0) & 1u) && w_store_0);
          pf_bg.grad_v_per_shot = gv_ps;
          rc = dw_cuda_launch_fn_1(fn_bwd_bg, "dw_nodal_bwd_bg_fused", gx, gy,
                                   gz, bx, by, bz, G.stream, &pf_bg);
          if (rc != 0) return rc;
        }
      }
    } else {
      DwNodalBwdPrepParams<T> pp{};
      pp.wfc_bg = wfc_0;
      pp.wfc_sc = wfc_sc;
      pp.q_bg = (T*)call->work[0];
      pp.q_sc = is_born_full_bwd ? (T*)call->work[1] : nullptr;
      pp.v = (const T*)call->model[0];
      pp.scatter = is_born_full_bwd ? (const T*)call->model[1] : nullptr;
      pp.w_store = w_store_0;
      pp.wsc_store = (do_grad && is_born_full_bwd && sess.n_slots > 1 &&
                      sess.slots[1].active)
                         ? (const T*)dw_storage_step_ptr(&sess, 1, step_idx)
                         : nullptr;
      int const sc_bat = (int)((call->model_batched_mask >> 1) & 1u);
      int gsc_ps = 0;
      pp.grad_v = grad_v_0;
      pp.grad_sc =
          is_born ? dw_resolve_grad_ptr(call, cpu_gscr, 1, tid, false, &gsc_ps)
                  : nullptr;
      pp.nz = nz;
      pp.ny = ny;
      pp.nx = nx;
      pp.n_shots = G.n_shots;
      pp.shot_numel = shot_numel;
      pp.z0 = z0;
      pp.z1 = z1;
      pp.y0 = y0;
      pp.y1 = y1;
      pp.x0 = x0;
      pp.x1 = x1;
      pp.dt2 = (T)(G.dt * G.dt);
      pp.sr = (T)G.step_ratio;
      pp.mode = !is_born ? 0 : (is_bwd_sc ? 1 : 2);
      pp.v_batched = v_bat;
      pp.sc_batched = sc_bat;
      pp.do_grad_v = (do_grad && !is_bwd_sc &&
                      ((call->model_grad_mask >> 0) & 1u) && pp.w_store);
      pp.do_grad_sc = (do_grad && is_born &&
                       ((call->model_grad_mask >> 1) & 1u) && pp.w_store);
      pp.grad_v_per_shot = gv_ps;
      pp.grad_sc_per_shot = gsc_ps;

      if constexpr (sizeof(T) == 4)
        rc = dw_nodal_bwd_prep_f32(G.is_cuda, G.device_id, G.stream, &pp,
                                   shot_idx);
      else
        rc = dw_nodal_bwd_prep_f64(G.is_cuda, G.device_id, G.stream, &pp,
                                   shot_idx);
      if (rc != 0) return rc;

      rc = run_adj_field(shot_idx, 0, par, (const T*)call->work[0]);
      if (rc != 0) return rc;
      if (is_born_full_bwd) {
        rc = run_adj_field(shot_idx, 14, par, (const T*)call->work[1]);
        if (rc != 0) return rc;
      }
    }

    for (int r = 0; r < call->n_receivers; ++r) {
      const DwSurveyChannel& ch = call->receivers[r];
      void* dst_f = (ch.field_idx == 0) ? (void*)wfp_0 : (void*)wfp_sc;
      rc = dw_scatter_add(G.is_cuda, G.device_id, G.stream, G.dtype, G.n_shots,
                          shot_idx, shot_numel, ch.n_per_shot, t, ch.locations,
                          ch.amplitudes, ch.scale, dst_f);
      if (rc != 0) return rc;
    }
    for (int s = 0; s < call->n_sources; ++s) {
      const DwSurveyChannel& ch = call->sources[s];
      const void* src_f =
          (ch.field_idx == 0) ? (const void*)wfc_0 : (const void*)wfc_sc;
      rc = dw_gather(G.is_cuda, G.device_id, G.stream, G.dtype, G.n_shots,
                     shot_idx, shot_numel, ch.n_per_shot, t, ch.locations,
                     ch.amplitudes, ch.scale, src_f);
      if (rc != 0) return rc;
    }
    return 0;
  }

  int run_shot(int64_t sh_iter, int tid) {
    int64_t const shot_idx = G.is_cuda ? -1 : sh_iter;
    int rc = 0;
    if (is_fwd) {
      for (int64_t k = 0; k < G.nt && rc == 0; ++k) {
        rc = run_fwd_step(sh_iter, shot_idx, k);
      }
    } else {
      for (int64_t k = 0; k < G.nt && rc == 0; ++k) {
        rc = run_bwd_step(shot_idx, tid, k);
      }
    }
    return rc;
  }

  int finalize_bwd() {
    cpu_gscr.reduce_into(call);
    int const final_p_idx = (int)(G.nt & 1) ? 0 : 1;
    int rc = dw_negate_buf(G.is_cuda, G.device_id, G.stream, G.dtype,
                           G.n_shots * shot_numel, call->state[final_p_idx]);
    if (rc == 0 && is_born_full_bwd) {
      rc = dw_negate_buf(G.is_cuda, G.device_id, G.stream, G.dtype,
                         G.n_shots * shot_numel, call->state[14 + final_p_idx]);
    }
    if (rc == 0) {
      rc = dw_reduce_bwd_scratch_cuda<T>(call, shot_numel, 0,
                                         [](int) -> int64_t { return 1; });
    }
    return rc;
  }

  int cleanup(int rc) {
    if (!sess_open) return rc;
    sess_open = false;
    int const close_rc = dw_storage_close(&sess, G.stream);
    return (rc != 0) ? rc : close_rc;
  }
};

template <typename T>
int nodal_run_typed(const DwCall* call) {
  return dw_run_typed_driver<NodalRunner<T>>(call);
}

template <typename T>
int nodal_op_laplacian_typed(const DwCall* call, int is_adj) {
  const DwGrid& G = call->grid;
  if (G.ndim < 1 || G.ndim > 3) return -1;
  if (G.n_shots <= 0) return 0;
  int64_t const P = G.accuracy / 2;
  int64_t const nz = G.dims[0], ny = G.dims[1], nx = G.dims[2];
  int64_t const shot_numel = nz * ny * nx;
  DwPmlSlab const slab = dw_make_slab(G);
  int64_t const z0 = (G.ndim >= 3) ? P : 0, z1 = (G.ndim >= 3) ? (nz - P) : 1;
  int64_t const y0 = (G.ndim >= 2) ? P : 0, y1 = (G.ndim >= 2) ? (ny - P) : 1;
  int64_t const x0 = P, x1 = nx - P;
  int64_t const n_outer_shots = G.is_cuda ? 1 : G.n_shots;
  int rc = 0;
  for (int64_t sh_iter = 0; sh_iter < n_outer_shots && rc == 0; ++sh_iter) {
    int64_t const shot_idx = G.is_cuda ? -1 : sh_iter;
    if (!is_adj) {
      DwNodalFwdParams<T> pf{};
      pf.wfc = (const T*)call->state[0];
      pf.wfp = nullptr;
      pf.w_bg_out = (T*)call->state[1];
      pf.v = nullptr;
      pf.psiz = (const T*)call->state[2];
      pf.psizn = (T*)call->state[3];
      pf.zetaz = (T*)call->state[4];
      pf.psiy = (const T*)call->state[6];
      pf.psiyn = (T*)call->state[7];
      pf.zetay = (T*)call->state[8];
      pf.psix = (const T*)call->state[10];
      pf.psixn = (T*)call->state[11];
      pf.zetax = (T*)call->state[12];
      pf.az = (const T*)call->profiles[0];
      pf.bz = (const T*)call->profiles[1];
      pf.dbz = (const T*)call->profiles[2];
      pf.ay = (const T*)call->profiles[3];
      pf.by = (const T*)call->profiles[4];
      pf.dby = (const T*)call->profiles[5];
      pf.ax = (const T*)call->profiles[6];
      pf.bx = (const T*)call->profiles[7];
      pf.dbx = (const T*)call->profiles[8];
      pf.nz = nz;
      pf.ny = ny;
      pf.nx = nx;
      pf.n_shots = G.n_shots;
      pf.shot_numel = shot_numel;
      pf.z0 = z0;
      pf.z1 = z1;
      pf.y0 = y0;
      pf.y1 = y1;
      pf.x0 = x0;
      pf.x1 = x1;
      pf.pml_z0 = G.pml_lo[0];
      pf.pml_z1 = G.pml_hi[0];
      pf.pml_y0 = G.pml_lo[1];
      pf.pml_y1 = G.pml_hi[1];
      pf.pml_x0 = G.pml_lo[2];
      pf.pml_x1 = G.pml_hi[2];
      pf.slab = slab;
      pf.dt2 = T(0);
      pf.rdz = (T)G.rd[0];
      pf.rdy = (T)G.rd[1];
      pf.rdx = (T)G.rd[2];
      pf.rdz2 = (T)G.rd2[0];
      pf.rdy2 = (T)G.rd2[1];
      pf.rdx2 = (T)G.rd2[2];
      pf.ndim = G.ndim;
      rc = launch_nodal_fwd(call, &pf, shot_idx);
    } else {
      DwNodalBwdParams<T> pb{};
      pb.q = (const T*)call->work[0];
      pb.wfc = (const T*)call->work[1];
      pb.wfp = (T*)call->state[1];
      pb.psiz = (const T*)call->state[2];
      pb.psizn = (T*)call->state[3];
      pb.zetaz = (const T*)call->state[4];
      pb.zetazn = (T*)call->state[5];
      pb.psiy = (const T*)call->state[6];
      pb.psiyn = (T*)call->state[7];
      pb.zetay = (const T*)call->state[8];
      pb.zetayn = (T*)call->state[9];
      pb.psix = (const T*)call->state[10];
      pb.psixn = (T*)call->state[11];
      pb.zetax = (const T*)call->state[12];
      pb.zetaxn = (T*)call->state[13];
      pb.az = (const T*)call->profiles[0];
      pb.bz = (const T*)call->profiles[1];
      pb.dbz = (const T*)call->profiles[2];
      pb.ay = (const T*)call->profiles[3];
      pb.by = (const T*)call->profiles[4];
      pb.dby = (const T*)call->profiles[5];
      pb.ax = (const T*)call->profiles[6];
      pb.bx = (const T*)call->profiles[7];
      pb.dbx = (const T*)call->profiles[8];
      pb.nz = nz;
      pb.ny = ny;
      pb.nx = nx;
      pb.n_shots = G.n_shots;
      pb.shot_numel = shot_numel;
      pb.z0 = z0;
      pb.z1 = z1;
      pb.y0 = y0;
      pb.y1 = y1;
      pb.x0 = x0;
      pb.x1 = x1;
      pb.pml_z0 = G.pml_b_lo[0];
      pb.pml_z1 = G.pml_b_hi[0];
      pb.pml_y0 = G.pml_b_lo[1];
      pb.pml_y1 = G.pml_b_hi[1];
      pb.pml_x0 = G.pml_b_lo[2];
      pb.pml_x1 = G.pml_b_hi[2];
      pb.slab = slab;
      pb.rdz = (T)G.rd[0];
      pb.rdy = (T)G.rd[1];
      pb.rdx = (T)G.rd[2];
      pb.rdz2 = (T)G.rd2[0];
      pb.rdy2 = (T)G.rd2[1];
      pb.rdx2 = (T)G.rd2[2];
      pb.ndim = G.ndim;
      rc = launch_nodal_bwd(call, &pb, shot_idx);
    }
  }
  return rc;
}

} /* namespace */

DW_DEFINE_DTYPE_DISPATCH_1(dw_nodal_execute, nodal_run_typed)
DW_DEFINE_DTYPE_DISPATCH_OP(dw_nodal_op_laplacian, nodal_op_laplacian_typed)
