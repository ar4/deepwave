/* dw_acoustic_driver.cpp — Acoustic / viscoacoustic / acoustic_vti /
 * acoustic_born orchestrator (C-PML + M-PML, 1..L GSLS, 2.5D 3D CUDA).
 */
#include <stdint.h>
#include <string.h>

#include "dw_abi.h"
#include "dw_acoustic.h"
#include "dw_boundary.h"
#include "dw_constitutive.h"
#include "dw_cuda_driver.h"
#include "dw_dispatch.h"
#include "dw_storage.h"

namespace {

DW_DEFINE_CORE_LAUNCHER(acoustic_fwd_v, DW_CORE_STAGGERED_SCALAR,
                        DwAcousticFwdVParams, dw_acoustic_fwd_v_cpu,
                        "dw_acoustic_fwd_v_f32", "dw_acoustic_fwd_v_f64")

template <typename T>
int launch_acoustic_fwd_p(const DwCall* call, const DwAcousticFwdPParams<T>* P,
                          int64_t shot_idx) {
  const DwGrid& G = call->grid;
  if (!G.is_cuda) {
    DW_DISPATCH_CPU_ACC(G, dw_acoustic_fwd_p_cpu, P, shot_idx);
    return 0;
  }
  DwAcousticFwdPParams<T> gp = *P;
  const char* mod =
      dw_core_mod_name(DW_CORE_STAGGERED_SCALAR, G.dtype, G.accuracy);

  /* 3D acoustic / viscoacoustic / acoustic_vti: unified 2.5D Z-streaming! */
  if (G.ndim == 3 &&
      (gp.rheo_kind == 0 || gp.rheo_kind == 2 || gp.rheo_kind == 3) &&
      !gp.div_bg_out && gp.p && gp.m0) {
    const char* fn_3d = (sizeof(T) == 4) ? "dw_acoustic_fwd_p_3d_f32"
                                         : "dw_acoustic_fwd_p_3d_f64";
    unsigned gx = 0u, gy = 0u, gz = 0u;
    dw_compute_gpu_grid_25d(gp.z1 - gp.z0, gp.y1 - gp.y0, gp.x1 - gp.x0,
                            G.n_shots, 32, &gx, &gy, &gz);
    return dw_cuda_launch_1(G.device_id, mod, fn_3d, gx, gy, gz, 32u, 8u, 1u,
                            G.stream, &gp);
  }

  unsigned bx = 0u, by = 0u, bz = 0u, gx = 0u, gy = 0u, gz = 0u;
  dw_default_gpu_block(G.ndim, sizeof(T), &bx, &by, &bz);
  dw_compute_gpu_grid(G.ndim, gp.z1 - gp.z0, gp.y1 - gp.y0, gp.x1 - gp.x0,
                      G.n_shots, bx, by, bz, &gx, &gy, &gz);
  const char* fn = (G.ndim == 2)
                       ? ((sizeof(T) == 4) ? "dw_acoustic_fwd_p_f32_2d"
                                           : "dw_acoustic_fwd_p_f64_2d")
                       : ((sizeof(T) == 4) ? "dw_acoustic_fwd_p_f32"
                                           : "dw_acoustic_fwd_p_f64");
  return dw_cuda_launch_1(G.device_id, mod, fn, gx, gy, gz, bx, by, bz,
                          G.stream, &gp);
}

DW_DEFINE_CORE_LAUNCHER(acoustic_bwd_v, DW_CORE_STAGGERED_SCALAR,
                        DwAcousticBwdVParams, dw_acoustic_bwd_v_cpu,
                        "dw_acoustic_bwd_v_f32", "dw_acoustic_bwd_v_f64")
DW_DEFINE_CORE_LAUNCHER(acoustic_bwd_p, DW_CORE_STAGGERED_SCALAR,
                        DwAcousticBwdPParams, dw_acoustic_bwd_p_cpu,
                        "dw_acoustic_bwd_p_f32", "dw_acoustic_bwd_p_f64")

template <typename T>
struct AcousticRunner {
  const DwCall* call;
  const DwGrid& G;
  int64_t P;
  int64_t nz, ny, nx, shot_numel;
  DwPmlSlab slab;
  int64_t r_lstride;
  int ax_start;
  int64_t int_lo[3]{};
  int64_t int_hi[3]{};
  int64_t pml_h_lo[3]{};
  int64_t pml_h_hi[3]{};
  int64_t pml_bh_lo[3]{};
  int64_t pml_bh_hi[3]{};
  bool is_born, is_visco, is_vti, is_fwd, is_bwd_sc, is_born_full_bwd;
  bool use_p_carrier;
  T sign_v;
  DwAcousticCollarMeta p_collar{};
  int b_mod_off;
  DwStorageSession sess{};
  bool sess_open = false;
  int64_t n_outer_shots;
  int n_shot_threads;
  DwCpuShotGradScratch<T> cpu_gscr;
  bool use_cuda_fused_bwd;
  bool use_cuda_fused_dbar;
  const char* ac_mod;
  const char* c_mod;
  dw_cufunction fn_fwd_v_all = nullptr;
  dw_cufunction fn_bwd_v_f = nullptr;
  dw_cufunction fn_bwd_p_f = nullptr;
  dw_cufunction fn_bwd_psi_all = nullptr;

  explicit AcousticRunner(const DwCall* c)
      : call(c),
        G(c->grid),
        P(c->grid.accuracy / 2),
        nz(c->grid.dims[0]),
        ny(c->grid.dims[1]),
        nx(c->grid.dims[2]),
        shot_numel(c->grid.dims[0] * c->grid.dims[1] * c->grid.dims[2]),
        slab(dw_make_slab(c->grid)),
        r_lstride(c->grid.n_shots * shot_numel),
        ax_start(3 - c->grid.ndim),
        int_lo{c->grid.ndim >= 3 ? P : 0, c->grid.ndim >= 2 ? P : 0, P},
        int_hi{c->grid.ndim >= 3 ? (nz - P + 1) : 1,
               c->grid.ndim >= 2 ? (ny - P + 1) : 1, nx - P + 1},
        is_born(c->rheology == DW_RHEO_ACOUSTIC_BORN),
        is_visco(c->rheology == DW_RHEO_VISCOACOUSTIC),
        is_vti(c->rheology == DW_RHEO_ACOUSTIC_VTI),
        is_fwd(c->direction == DW_FWD),
        is_bwd_sc(c->direction == DW_BWD_SC),
        is_born_full_bwd(is_born && c->direction == DW_BWD),
        use_p_carrier(((c->flags & DW_FLAG_PRESSURE_CARRIER) != 0) &&
                      !is_born && !is_vti && !c->grid.is_mpml &&
                      c->grid.ndim >= 2),
        sign_v(is_vti ? T(1.0) : T(-1.0)),
        /* Model slot offsets for buoyancy (z,y,x):
         *   acoustic / acoustic_born: model[1,2,3] = bz,by,bx
         *   viscoacoustic / acoustic_vti: model[3,4,5] = bz,by,bx */
        b_mod_off((is_visco || is_vti) ? 3 : 1),
        n_outer_shots(c->grid.is_cuda ? 1 : c->grid.n_shots),
        n_shot_threads(dw_choose_cpu_shot_threads(c->grid, shot_numel)),
        use_cuda_fused_bwd(c->grid.is_cuda && !is_born && !c->grid.has_bc),
        use_cuda_fused_dbar(use_cuda_fused_bwd && !is_visco && !is_vti),
        ac_mod(dw_core_mod_name(DW_CORE_STAGGERED_SCALAR, c->grid.dtype,
                                c->grid.accuracy)),
        c_mod(dw_const_mod_name(c->grid.dtype)) {
    /* Half-node PML bounds for velocity/psi (high side shifted by -1) */
    dw_compute_pml_half_bounds(G.pml_lo, G.pml_hi, pml_h_lo, pml_h_hi);
    dw_compute_pml_half_bounds(G.pml_b_lo, G.pml_b_hi, pml_bh_lo, pml_bh_hi);
  }

  int setup() {
    if (ax_start < 0 || ax_start > 2) return -1;
    if (use_p_carrier) {
      if (call->storage_compression != DW_COMPRESS_NONE) return -1;
      for (int s = 0; s < call->n_storage; ++s) {
        if (call->storage[s].active &&
            call->storage[s].compress != DW_COMPRESS_NONE)
          return -1;
      }
      int64_t off = 0;
      for (int a = ax_start; a < 3; ++a) {
        dw_compute_collar_axis(pml_h_lo[a], pml_h_hi[a], int_lo[a],
                               G.dims[a] - P, &p_collar.lo_end[a],
                               &p_collar.hi_beg[a], &p_collar.lo_cnt[a],
                               &p_collar.slab_len[a]);
        p_collar.ax_off[a] = off;
        if (p_collar.slab_len[a] > 0) {
          if (a == 0)
            off += p_collar.slab_len[0] * ny * nx;
          else if (a == 1)
            off += nz * p_collar.slab_len[1] * nx;
          else
            off += nz * ny * p_collar.slab_len[2];
        }
      }
      p_collar.shot_numel = off;
    }

    if (is_visco && G.n_mech > DW_MAX_MECH_C) {
      if (is_fwd) {
        for (int l = DW_MAX_MECH_C; l < G.n_mech; ++l) {
          int const sidx = 4 + l;
          if (sidx < call->n_storage && call->storage &&
              call->storage[sidx].active)
            return -1;
        }
      } else if (((call->model_grad_mask >> 2) & 1u) != 0u) {
        return -1;
      }
    }

    if (dw_storage_open(&sess, call, is_fwd ? 1 : 0) != 0) return -1;
    sess_open = true;
    if (use_p_carrier && 2 < sess.n_slots && sess.slots[2].active &&
        sess.slots[2].shot_bytes_uncomp !=
            p_collar.shot_numel * (int64_t)sizeof(T)) {
      return -1;
    }

    int rc = 0;
    if (!is_fwd && n_shot_threads > 1) {
      rc = cpu_gscr.init(call, n_shot_threads, [&](int m) -> int64_t {
        if (is_visco && m == 1) return (int64_t)G.n_mech * shot_numel;
        if (is_visco && m == 2)
          return G.ar_is_1d ? (int64_t)G.n_mech
                            : (int64_t)G.n_mech * shot_numel;
        return shot_numel;
      });
      if (rc != 0) return rc;
    }

    if (!is_fwd && !use_cuda_fused_dbar) {
      int const n_zero = use_cuda_fused_bwd ? (is_vti ? 2 : 1) : call->n_work;
      for (int w = 0; w < n_zero && w < call->n_work; ++w) {
        if (call->work[w]) {
          rc = dw_zero_buf(G.is_cuda, G.device_id, G.stream, G.dtype,
                           G.n_shots * shot_numel, call->work[w]);
          if (rc != 0) return rc;
        }
      }
    }

    /* Hoist hot CUDA CUfunction handles out of the time loop */
    if (G.is_cuda) {
      if (is_fwd && !is_born) {
        fn_fwd_v_all =
            (G.ndim == 2)
                ? dw_cuda_get_fn_typed<T>(G.device_id, ac_mod,
                                          "dw_acoustic_fwd_v_all_f32_2d",
                                          "dw_acoustic_fwd_v_all_f64_2d")
                : dw_cuda_get_fn_typed<T>(G.device_id, ac_mod,
                                          "dw_acoustic_fwd_v_all_f32",
                                          "dw_acoustic_fwd_v_all_f64");
        if (!fn_fwd_v_all) return -1;
      } else if (!is_fwd && use_cuda_fused_bwd) {
        fn_bwd_v_f = (use_cuda_fused_dbar && G.ndim == 2)
                         ? dw_cuda_get_fn_typed<T>(G.device_id, ac_mod,
                                                   "dw_acoustic_bwd_v_2d_f32",
                                                   "dw_acoustic_bwd_v_2d_f64")
                         : (G.ndim == 2 ? dw_cuda_get_fn_typed<T>(
                                              G.device_id, ac_mod,
                                              "dw_acoustic_bwd_v_fused_f32_2d",
                                              "dw_acoustic_bwd_v_fused_f64_2d")
                                        : dw_cuda_get_fn_typed<T>(
                                              G.device_id, ac_mod,
                                              "dw_acoustic_bwd_v_fused_f32",
                                              "dw_acoustic_bwd_v_fused_f64"));
        fn_bwd_p_f =
            (G.ndim == 2)
                ? dw_cuda_get_fn_typed<T>(G.device_id, ac_mod,
                                          "dw_acoustic_bwd_p_2d_f32",
                                          "dw_acoustic_bwd_p_fused_f64_2d")
                : dw_cuda_get_fn_typed<T>(G.device_id, ac_mod,
                                          "dw_acoustic_bwd_p_fused_f32",
                                          "dw_acoustic_bwd_p_fused_f64");
        fn_bwd_psi_all = dw_cuda_get_fn_typed<T>(G.device_id, c_mod,
                                                 "dw_acoustic_bwd_psi_all_f32",
                                                 "dw_acoustic_bwd_psi_all_f64");
        if (!fn_bwd_v_f || !fn_bwd_p_f || !fn_bwd_psi_all) return -1;
      }
    }
    return 0;
  }

  int run_bwd_prep_p(int is_cuda, int64_t shot_idx, int tid, int do_grad,
                     int64_t step_idx) const {
    DwAcousticBwdPrepPParams<T> cpp{};
    cpp.p_adj = (const T*)call->state[0];
    cpp.p2_adj = is_vti
                     ? (const T*)call->state[1]
                     : (is_born_full_bwd ? (const T*)call->state[12] : nullptr);
    cpp.rmem_adj = is_visco ? (T*)call->state[11] : nullptr;
    cpp.dbar0 = (T*)call->work[0];
    cpp.dbar1 = (is_vti || is_born_full_bwd) ? (T*)call->work[1] : nullptr;
    cpp.m0 = (const T*)call->model[0];
    cpp.m1 = is_born
                 ? (const T*)call->model[4]
                 : ((is_visco || is_vti) ? (const T*)call->model[1] : nullptr);
    cpp.m2 = (is_visco || is_vti) ? (const T*)call->model[2] : nullptr;
    cpp.st0 = (do_grad && sess.n_slots > 0 && sess.slots[0].active)
                  ? (const T*)dw_storage_step_ptr(&sess, 0, step_idx)
                  : nullptr;
    cpp.st1 = is_vti ? ((do_grad && sess.n_slots > 1 && sess.slots[1].active)
                            ? (const T*)dw_storage_step_ptr(&sess, 1, step_idx)
                            : nullptr)
                     : ((do_grad && is_born_full_bwd && 4 < sess.n_slots &&
                         sess.slots[4].active)
                            ? (const T*)dw_storage_step_ptr(&sess, 4, step_idx)
                            : nullptr);
    cpp.st2 = (is_vti && do_grad && sess.n_slots > 2 && sess.slots[2].active)
                  ? (const T*)dw_storage_step_ptr(&sess, 2, step_idx)
                  : nullptr;
    if (is_visco && do_grad) {
      for (int l = 0; l < G.n_mech && l < DW_MAX_MECH_C; ++l) {
        int const sidx = 4 + l;
        cpp.r_stores[l] =
            (sidx < sess.n_slots && sess.slots[sidx].active)
                ? (const T*)dw_storage_step_ptr(&sess, sidx, step_idx)
                : nullptr;
      }
    }
    int gm0_ps = 0, gm1_ps = 0, gm2_ps = 0;
    cpp.gm0 = (!is_bwd_sc) ? get_grad_ptr(0, tid, &gm0_ps) : nullptr;
    cpp.gm1 = is_born ? get_grad_ptr(4, tid, &gm1_ps)
                      : ((is_visco || is_vti) ? get_grad_ptr(1, tid, &gm1_ps)
                                              : nullptr);
    cpp.gm2 = (is_visco || is_vti) ? get_grad_ptr(2, tid, &gm2_ps) : nullptr;
    cpp.nz = nz;
    cpp.ny = ny;
    cpp.nx = nx;
    cpp.n_shots = G.n_shots;
    cpp.shot_numel = shot_numel;
    cpp.z0 = int_lo[0];
    cpp.z1 = int_hi[0];
    cpp.y0 = int_lo[1];
    cpp.y1 = int_hi[1];
    cpp.x0 = int_lo[2];
    cpp.x1 = int_hi[2];
    cpp.dt = (T)G.dt;
    cpp.sr = (T)G.step_ratio;
    cpp.ndim = G.ndim;
    cpp.mode =
        is_visco ? 3 : (is_vti ? 4 : (!is_born ? 0 : (is_bwd_sc ? 1 : 2)));
    cpp.n_mech = G.n_mech;
    cpp.ar_is_1d = G.ar_is_1d;
    cpp.m0_batched = (int32_t)((call->model_batched_mask >> 0) & 1u);
    cpp.m1_batched =
        (int32_t)((call->model_batched_mask >> (is_born ? 4 : 1)) & 1u);
    cpp.m2_batched = (int32_t)((call->model_batched_mask >> 2) & 1u);
    cpp.do_gm0 = do_grad && !is_bwd_sc && ((call->model_grad_mask >> 0) & 1u);
    cpp.do_gm1 = do_grad && ((call->model_grad_mask >> (is_born ? 4 : 1)) & 1u);
    cpp.do_gm2 = do_grad && ((call->model_grad_mask >> 2) & 1u);
    cpp.gm0_per_shot = gm0_ps;
    cpp.gm1_per_shot = gm1_ps;
    cpp.gm2_per_shot = gm2_ps;
    if constexpr (sizeof(T) == 4) {
      return dw_acoustic_bwd_prep_p_f32(is_cuda, G.device_id, G.stream, &cpp,
                                        shot_idx);
    } else {
      return dw_acoustic_bwd_prep_p_f64(is_cuda, G.device_id, G.stream, &cpp,
                                        shot_idx);
    }
  }

  int apply_p_bc(int base_st, int64_t shot_idx, int is_adj) const {
    if (!G.has_bc) return 0;
    if (is_vti) {
      int const sym_ax = ax_start;
      if (sym_ax < 0 || sym_ax > 2) return -1;
      int rc_l = dw_bc_apply_axis(
          G.is_cuda, G.device_id, G.stream, G.dtype, G.ndim, G.dims, G.n_shots,
          shot_idx, P, sym_ax, dw::DW_LINE_STAG_P, is_adj, G.bc[2LL * sym_ax],
          G.bc[2LL * sym_ax + 1], call->state[base_st + 0]);
      if (rc_l != 0) return rc_l;
      int const tr_fwd[2] = {2, 1}, tr_adj[2] = {1, 2};
      const int* ord = is_adj ? tr_adj : tr_fwd;
      int const ntr = (G.ndim == 3) ? 2 : 1;
      for (int i = 0; i < ntr; ++i) {
        int const ax = (G.ndim == 3) ? ord[i] : 2;
        rc_l = dw_bc_apply_axis(G.is_cuda, G.device_id, G.stream, G.dtype,
                                G.ndim, G.dims, G.n_shots, shot_idx, P, ax,
                                dw::DW_LINE_STAG_P, is_adj, G.bc[2LL * ax],
                                G.bc[2LL * ax + 1], call->state[base_st + 1]);
        if (rc_l != 0) return rc_l;
      }
      return 0;
    }
    int rc_l = dw_bc_apply_all_axes(G.is_cuda, G.device_id, G.stream, G.dtype,
                                    G.ndim, G.dims, G.n_shots, shot_idx, P,
                                    G.bc, dw::DW_LINE_STAG_P, is_adj,
                                    call->state[base_st + 0]);
    if (rc_l != 0) return rc_l;
    if (is_visco && call->state[base_st + 11]) {
      for (int l = 0; l < G.n_mech; ++l) {
        void* rl = (T*)call->state[base_st + 11] + (int64_t)l * r_lstride;
        rc_l = dw_bc_apply_all_axes(G.is_cuda, G.device_id, G.stream, G.dtype,
                                    G.ndim, G.dims, G.n_shots, shot_idx, P,
                                    G.bc, dw::DW_LINE_STAG_P, is_adj, rl);
        if (rc_l != 0) return rc_l;
      }
    }
    return 0;
  }

  int apply_v_bc(int base_st, int64_t shot_idx, int is_adj) const {
    if (!G.has_bc) return 0;
    if (ax_start < 0 || ax_start > 2) return -1;
    for (int ax = ax_start; ax < 3; ++ax) {
      int const rc_l = dw_bc_apply_axis(
          G.is_cuda, G.device_id, G.stream, G.dtype, G.ndim, G.dims, G.n_shots,
          shot_idx, P, ax, dw::DW_LINE_STAG_V, is_adj, G.bc[2LL * ax],
          G.bc[2LL * ax + 1], call->state[base_st + 2 + ax]);
      if (rc_l != 0) return rc_l;
    }
    return 0;
  }

  T* get_grad_ptr(int midx, int tid, int* per_shot) const {
    return dw_resolve_grad_ptr(call, cpu_gscr, midx, tid,
                               G.is_cuda && is_visco && G.ar_is_1d && midx == 2,
                               per_shot);
  }

  int run_fwd_step(int64_t shot_idx, int64_t k) {
    if (ax_start < 0 || ax_start > 2) return -1;
    int rc = 0;
    int64_t const t = G.start_t + k;
    int const do_store = ((t % G.step_ratio) == 0);
    int64_t const step_idx = t / G.step_ratio;
    if (do_store) {
      rc = dw_storage_begin_save_step(&sess, step_idx, G.stream);
      if (rc != 0) return rc;
    }

    /* 1. Refill pressure/stress guard rings */
    rc = apply_p_bc(0, shot_idx, 0);
    if (rc != 0) return rc;
    if (is_born) {
      rc = apply_p_bc(12, shot_idx, 0);
      if (rc != 0) return rc;
    }

    if (use_p_carrier && do_store && 1 < sess.n_slots && sess.slots[1].active) {
      T* p_dst = (T*)dw_storage_step_ptr(&sess, 1, step_idx);
      if (p_dst) {
        if (G.is_cuda) {
          rc = dw_cuda_memcpy_dtod_async(
              p_dst, call->state[0],
              (size_t)(G.n_shots * shot_numel) * sizeof(T), G.stream);
        } else {
          memcpy(p_dst + shot_idx * shot_numel,
                 (const T*)call->state[0] + shot_idx * shot_numel,
                 (size_t)shot_numel * sizeof(T));
        }
        if (rc != 0) return rc;
      }
    }

    /* 2. Record receivers */
    for (int r = 0; r < call->n_receivers; ++r) {
      const DwSurveyChannel& ch = call->receivers[r];
      rc = dw_gather(G.is_cuda, G.device_id, G.stream, G.dtype, G.n_shots,
                     shot_idx, shot_numel, ch.n_per_shot, t, ch.locations,
                     ch.amplitudes, ch.scale, call->state[ch.field_idx]);
      if (rc != 0) return rc;
    }

    /* 3. Stage V: update velocities */
    int const a0 = ax_start;
    if (a0 < 0 || a0 > 2) return -1;
    int const b_st_base = is_vti ? 3 : 1;
    T* psi_collar_ptr = (use_p_carrier && do_store && p_collar.shot_numel > 0 &&
                         2 < sess.n_slots && sess.slots[2].active)
                            ? (T*)dw_storage_step_ptr(&sess, 2, step_idx)
                            : nullptr;
    if (G.is_cuda && !is_born) {
      DwAcousticFwdVAllParams<T> pva{};
      for (int ax = a0; ax < 3; ++ax) {
        int const p_slot = (is_vti && ax != ax_start) ? 1 : 0;
        int const stor_slot = b_st_base + ax;
        pva.p[ax] = (const T*)call->state[p_slot];
        pva.v[ax] = (T*)call->state[2 + ax];
        pva.psi[ax] = (T*)call->state[8 + ax];
        pva.b_store[ax] =
            (!use_p_carrier && do_store && stor_slot < sess.n_slots &&
             sess.slots[stor_slot].active)
                ? (T*)dw_storage_step_ptr(&sess, stor_slot, step_idx)
                : nullptr;
        pva.buoy[ax] = (const T*)call->model[b_mod_off + ax];
        pva.ah[ax] = (const T*)call->profiles[4LL * ax + 2];
        pva.bh[ax] = (const T*)call->profiles[4LL * ax + 3];
        pva.rd[ax] = (T)G.rd[ax];
        if ((call->model_batched_mask >> (b_mod_off + ax)) & 1u)
          pva.b_batched_mask |= (1u << ax);
      }
      pva.psi_collar = psi_collar_ptr;
      pva.collar = p_collar;
      pva.slab = slab;
      pva.nz = nz;
      pva.ny = ny;
      pva.nx = nx;
      pva.n_shots = G.n_shots;
      pva.shot_numel = shot_numel;
      pva.z0 = int_lo[0];
      pva.z1 = int_hi[0];
      pva.y0 = int_lo[1];
      pva.y1 = int_hi[1];
      pva.x0 = int_lo[2];
      pva.x1 = int_hi[2];
      pva.z1_h = (G.ndim >= 3) ? (nz - P) : 1;
      pva.y1_h = (G.ndim >= 2) ? (ny - P) : 1;
      pva.x1_h = nx - P;
      for (int a = 0; a < 3; ++a) {
        pva.pml_lo[a] = G.pml_lo[a];
        pva.pml_hi[a] = G.pml_hi[a];
        pva.pml_h_lo[a] = pml_h_lo[a];
        pva.pml_h_hi[a] = pml_h_hi[a];
      }
      pva.dt = (T)G.dt;
      pva.sign_v = sign_v;
      pva.ndim = G.ndim;
      pva.is_mpml = G.is_mpml;
      unsigned const bx = (G.ndim == 1) ? 128u : 32u;
      unsigned const by =
          (G.ndim == 1) ? 1u : (G.ndim == 2 ? (sizeof(T) == 8 ? 4u : 8u) : 4u);
      unsigned const bz = (G.ndim == 3) ? (sizeof(T) == 8 ? 1u : 2u) : 1u;
      unsigned gx = 0u, gy = 0u, gz = 0u;
      dw_compute_gpu_grid(G.ndim, pva.z1 - pva.z0, pva.y1 - pva.y0,
                          pva.x1 - pva.x0, G.n_shots, bx, by, bz, &gx, &gy,
                          &gz);
      rc = dw_cuda_launch_fn_1(fn_fwd_v_all, "dw_acoustic_fwd_v_all", gx, gy,
                               gz, bx, by, bz, G.stream, &pva);
      if (rc != 0) return rc;
    } else {
      for (int ax = a0; ax < 3; ++ax) {
        int const p_slot = (is_vti && ax != ax_start) ? 1 : 0;
        int const stor_slot = b_st_base + ax;
        T* bst_ptr = (!use_p_carrier && do_store && stor_slot < sess.n_slots &&
                      sess.slots[stor_slot].active)
                         ? (T*)dw_storage_step_ptr(&sess, stor_slot, step_idx)
                         : nullptr;
        DwAcousticFwdVParams<T> pv{};
        pv.p = (const T*)call->state[p_slot];
        pv.v = (T*)call->state[2 + ax];
        pv.psi = (T*)call->state[8 + ax];
        pv.b_store = bst_ptr;
        pv.psi_collar = psi_collar_ptr;
        pv.collar = p_collar;
        pv.slab = slab;
        pv.dp_bg_out = (is_born && 1 + ax < call->n_work)
                           ? (T*)call->work[1 + ax]
                           : nullptr;
        pv.dp_bg_in = nullptr;
        pv.buoy = (const T*)call->model[b_mod_off + ax];
        pv.dbuoy = nullptr;
        pv.ah = (const T*)call->profiles[4LL * ax + 2];
        pv.bh = (const T*)call->profiles[4LL * ax + 3];
        pv.nz = nz;
        pv.ny = ny;
        pv.nx = nx;
        pv.n_shots = G.n_shots;
        pv.shot_numel = shot_numel;
        pv.z0 = int_lo[0];
        pv.z1 = (ax == 0) ? (nz - P) : int_hi[0];
        pv.y0 = int_lo[1];
        pv.y1 = (ax == 1) ? (ny - P) : int_hi[1];
        pv.x0 = int_lo[2];
        pv.x1 = (ax == 2) ? (nx - P) : int_hi[2];
        pv.pml_z0 = (ax == 0) ? pml_h_lo[0] : G.pml_lo[0];
        pv.pml_z1 = (ax == 0) ? pml_h_hi[0] : G.pml_hi[0];
        pv.pml_y0 = (ax == 1) ? pml_h_lo[1] : G.pml_lo[1];
        pv.pml_y1 = (ax == 1) ? pml_h_hi[1] : G.pml_hi[1];
        pv.pml_x0 = (ax == 2) ? pml_h_lo[2] : G.pml_lo[2];
        pv.pml_x1 = (ax == 2) ? pml_h_hi[2] : G.pml_hi[2];
        pv.dt = (T)G.dt;
        pv.rd = (T)G.rd[ax];
        pv.sign_v = sign_v;
        pv.ndim = G.ndim;
        pv.axis = ax;
        pv.is_mpml = G.is_mpml;
        pv.b_batched =
            (int32_t)((call->model_batched_mask >> (b_mod_off + ax)) & 1u);
        pv.db_batched = 0;
        rc = launch_acoustic_fwd_v(call, &pv, shot_idx);
        if (rc != 0) return rc;

        if (is_born) {
          int const sc_stor = 5 + ax;
          T* bst_sc =
              (do_store && sc_stor < sess.n_slots && sess.slots[sc_stor].active)
                  ? (T*)dw_storage_step_ptr(&sess, sc_stor, step_idx)
                  : nullptr;
          DwAcousticFwdVParams<T> pv_sc = pv;
          pv_sc.p = (const T*)call->state[12 + 0];
          pv_sc.v = (T*)call->state[12 + 2 + ax];
          pv_sc.psi = (T*)call->state[12 + 8 + ax];
          pv_sc.b_store = bst_sc;
          pv_sc.dp_bg_out = nullptr;
          pv_sc.dp_bg_in = (const T*)call->work[1 + ax];
          pv_sc.dbuoy = (const T*)call->model[5 + ax];
          pv_sc.db_batched =
              (int32_t)((call->model_batched_mask >> (5 + ax)) & 1u);
          rc = launch_acoustic_fwd_v(call, &pv_sc, shot_idx);
          if (rc != 0) return rc;
        }
      }
    }

    /* 4. Inject velocity sources (stage_slot == 0) */
    for (int s = 0; s < call->n_sources; ++s) {
      const DwSurveyChannel& ch = call->sources[s];
      if (ch.stage_slot != 0) continue;
      rc = dw_scatter_add(G.is_cuda, G.device_id, G.stream, G.dtype, G.n_shots,
                          shot_idx, shot_numel, ch.n_per_shot, t, ch.locations,
                          ch.amplitudes, ch.scale, call->state[ch.field_idx]);
      if (rc != 0) return rc;
    }

    /* 5. Refill velocity guard rings */
    rc = apply_v_bc(0, shot_idx, 0);
    if (rc != 0) return rc;
    if (is_born) {
      rc = apply_v_bc(12, shot_idx, 0);
      if (rc != 0) return rc;
    }

    /* 6. Stage P: divergence + pointwise rheology */
    DwAcousticFwdPParams<T> pp{};
    int has_r_st = 0;
    if (is_visco && do_store) {
      for (int l = 0; l < G.n_mech && l < DW_MAX_MECH_C; ++l) {
        int const sidx = 4 + l;
        if (sidx < sess.n_slots && sess.slots[sidx].active) {
          pp.r_stores[l] = (T*)dw_storage_step_ptr(&sess, sidx, step_idx);
          if (pp.r_stores[l]) has_r_st = 1;
        }
      }
    }
    pp.vz = (const T*)call->state[2];
    pp.vy = (const T*)call->state[3];
    pp.vx = (const T*)call->state[4];
    pp.p = (T*)call->state[0];
    pp.sh = (T*)call->state[1];
    pp.rmem = (T*)call->state[11];
    pp.phi_z = (T*)call->state[5];
    pp.phi_y = (T*)call->state[6];
    pp.phi_x = (T*)call->state[7];
    pp.m0 = (const T*)call->model[0];
    pp.m1 = (is_visco || is_vti) ? (const T*)call->model[1] : nullptr;
    pp.m2 = (is_visco || is_vti) ? (const T*)call->model[2] : nullptr;
    pp.store0 = (do_store && sess.n_slots > 0 && sess.slots[0].active)
                    ? (T*)dw_storage_step_ptr(&sess, 0, step_idx)
                    : nullptr;
    pp.store1 = (is_vti && do_store && sess.n_slots > 1 && sess.slots[1].active)
                    ? (T*)dw_storage_step_ptr(&sess, 1, step_idx)
                    : nullptr;
    pp.store2 = (is_vti && do_store && sess.n_slots > 2 && sess.slots[2].active)
                    ? (T*)dw_storage_step_ptr(&sess, 2, step_idx)
                    : nullptr;
    pp.div_bg_out = (is_born && call->n_work > 0) ? (T*)call->work[0] : nullptr;
    pp.div_bg_in = nullptr;
    pp.az = (const T*)call->profiles[0];
    pp.bz = (const T*)call->profiles[1];
    pp.ay = (const T*)call->profiles[4];
    pp.by = (const T*)call->profiles[5];
    pp.ax = (const T*)call->profiles[8];
    pp.bx = (const T*)call->profiles[9];
    pp.nz = nz;
    pp.ny = ny;
    pp.nx = nx;
    pp.n_shots = G.n_shots;
    pp.shot_numel = shot_numel;
    pp.z0 = int_lo[0];
    pp.z1 = int_hi[0];
    pp.y0 = int_lo[1];
    pp.y1 = int_hi[1];
    pp.x0 = int_lo[2];
    pp.x1 = int_hi[2];
    pp.pml_z0 = G.pml_lo[0];
    pp.pml_z1 = G.pml_hi[0];
    pp.pml_y0 = G.pml_lo[1];
    pp.pml_y1 = G.pml_hi[1];
    pp.pml_x0 = G.pml_lo[2];
    pp.pml_x1 = G.pml_hi[2];
    pp.slab = slab;
    pp.dt = (T)G.dt;
    pp.rdz = (T)G.rd[0];
    pp.rdy = (T)G.rd[1];
    pp.rdx = (T)G.rd[2];
    pp.ndim = G.ndim;
    pp.rheo_kind = is_visco ? 2 : (is_vti ? 3 : 0);
    pp.is_mpml = G.is_mpml;
    pp.n_mech = G.n_mech;
    pp.ar_is_1d = G.ar_is_1d;
    pp.m0_batched = (int32_t)((call->model_batched_mask >> 0) & 1u);
    pp.m1_batched = (int32_t)((call->model_batched_mask >> 1) & 1u);
    pp.m2_batched = (int32_t)((call->model_batched_mask >> 2) & 1u);
    pp.store_div = (pp.store0 || pp.store1 || pp.store2) ? 1 : 0;
    pp.store_r = has_r_st;
    rc = launch_acoustic_fwd_p(call, &pp, shot_idx);
    if (rc != 0) return rc;

    if (is_born) {
      DwAcousticFwdPParams<T> pp_sc = pp;
      pp_sc.vz = (const T*)call->state[12 + 2];
      pp_sc.vy = (const T*)call->state[12 + 3];
      pp_sc.vx = (const T*)call->state[12 + 4];
      pp_sc.p = (T*)call->state[12 + 0];
      pp_sc.phi_z = (T*)call->state[12 + 5];
      pp_sc.phi_y = (T*)call->state[12 + 6];
      pp_sc.phi_x = (T*)call->state[12 + 7];
      pp_sc.m1 = (const T*)call->model[4];
      pp_sc.m1_batched = (int32_t)((call->model_batched_mask >> 4) & 1u);
      pp_sc.store0 = (do_store && 4 < sess.n_slots && sess.slots[4].active)
                         ? (T*)dw_storage_step_ptr(&sess, 4, step_idx)
                         : nullptr;
      pp_sc.div_bg_out = nullptr;
      pp_sc.div_bg_in = (const T*)call->work[0];
      pp_sc.rheo_kind = 1;
      pp_sc.store_div = pp_sc.store0 ? 1 : 0;
      rc = launch_acoustic_fwd_p(call, &pp_sc, shot_idx);
      if (rc != 0) return rc;
    }

    /* 7. Inject pressure/stress sources (stage_slot == 1) */
    for (int s = 0; s < call->n_sources; ++s) {
      const DwSurveyChannel& ch = call->sources[s];
      if (ch.stage_slot != 1) continue;
      rc = dw_scatter_add(G.is_cuda, G.device_id, G.stream, G.dtype, G.n_shots,
                          shot_idx, shot_numel, ch.n_per_shot, t, ch.locations,
                          ch.amplitudes, ch.scale, call->state[ch.field_idx]);
      if (rc != 0) return rc;
    }

    /* 8. Save storage snapshots */
    if (do_store) {
      rc = dw_storage_save_step(&sess, step_idx, shot_idx, G.stream);
      if (rc != 0) return rc;
    }
    return 0;
  }

  int run_bwd_step_cuda_fused(int64_t shot_idx, int tid, int64_t t, int do_grad,
                              int64_t step_idx) {
    if (ax_start < 0 || ax_start > 2) return -1;
    int rc = 0;
    unsigned const bx = (G.ndim == 1) ? 128u : 32u;
    unsigned const by =
        (G.ndim == 1) ? 1u : (G.ndim == 2 ? (sizeof(T) == 8 ? 4u : 8u) : 4u);
    unsigned const bz = (G.ndim == 3) ? (sizeof(T) == 8 ? 1u : 2u) : 1u;
    unsigned gx = 0u, gy = 0u, gz = 0u;
    dw_compute_gpu_grid(G.ndim, int_hi[0] - int_lo[0], int_hi[1] - int_lo[1],
                        int_hi[2] - int_lo[2], G.n_shots, bx, by, bz, &gx, &gy,
                        &gz);

    if (!use_cuda_fused_dbar) {
      rc = run_bwd_prep_p(1, -1, tid, do_grad, step_idx);
      if (rc != 0) return rc;
    }

    /* Fused Stage V^T (all axes in 1 launch; 2.5D Z-streaming in 3D!) */
    DwAcousticBwdVFusedParams<T> bvf{};
    int gk_ps = 0;
    bvf.p_adj = (const T*)call->state[0];
    bvf.k_mod = (const T*)call->model[0];
    bvf.st_div = (use_cuda_fused_dbar && do_grad && sess.n_slots > 0 &&
                  sess.slots[0].active)
                     ? (const T*)dw_storage_step_ptr(&sess, 0, step_idx)
                     : nullptr;
    bvf.grad_k = use_cuda_fused_dbar ? get_grad_ptr(0, tid, &gk_ps) : nullptr;
    const T* db_sym = (!use_cuda_fused_dbar && call->work && call->n_work > 0)
                          ? (const T*)call->work[0]
                          : nullptr;
    const T* db_tr = (is_vti && call->work && call->n_work > 1)
                         ? (const T*)call->work[1]
                         : db_sym;
    for (int ax = ax_start; ax < 3; ++ax) {
      bvf.dbar[ax] = (ax == ax_start) ? db_sym : db_tr;
      bvf.phi[ax] = (const T*)call->state[5 + ax];
      bvf.v_adj[ax] = (T*)call->state[2 + ax];
      bvf.b[ax] = (const T*)call->profiles[4LL * ax + 1];
      bvf.rd[ax] = (T)G.rd[ax];
    }
    bvf.nz = nz;
    bvf.ny = ny;
    bvf.nx = nx;
    bvf.n_shots = G.n_shots;
    bvf.shot_numel = shot_numel;
    bvf.z0 = int_lo[0];
    bvf.z1 = int_hi[0];
    bvf.y0 = int_lo[1];
    bvf.y1 = int_hi[1];
    bvf.x0 = int_lo[2];
    bvf.x1 = int_hi[2];
    bvf.z1_h = (G.ndim >= 3) ? (nz - P) : 1;
    bvf.y1_h = (G.ndim >= 2) ? (ny - P) : 1;
    bvf.x1_h = nx - P;
    for (int a = 0; a < 3; ++a) {
      bvf.pml_b_lo[a] = G.pml_b_lo[a];
      bvf.pml_b_hi[a] = G.pml_b_hi[a];
      bvf.pml_bh_lo[a] = pml_bh_lo[a];
      bvf.pml_bh_hi[a] = pml_bh_hi[a];
    }
    bvf.dt = (T)G.dt;
    bvf.slab = slab;
    bvf.sr = (T)G.step_ratio;
    bvf.ndim = G.ndim;
    bvf.is_mpml = G.is_mpml;
    bvf.mode_fused_dbar = use_cuda_fused_dbar ? 1 : 0;
    bvf.k_batched = (int32_t)((call->model_batched_mask >> 0) & 1u);
    bvf.do_gk =
        (use_cuda_fused_dbar && do_grad &&
         ((call->model_grad_mask >> 0) & 1u) && bvf.grad_k && bvf.st_div)
            ? 1
            : 0;
    bvf.gk_per_shot = gk_ps;
    if (use_cuda_fused_dbar && G.ndim == 2) {
      unsigned gxi = 0u, gyi = 0u, gzi = 0u;
      dw_compute_gpu_grid(2, 1, bvf.y1 - bvf.y0, bvf.x1 - bvf.x0, G.n_shots,
                          32u, 8u, 1u, &gxi, &gyi, &gzi);
      rc = dw_cuda_launch_fn_1(fn_bwd_v_f, "dw_acoustic_bwd_v", gxi, gyi, gzi,
                               32u, 8u, 1u, G.stream, &bvf);
    } else {
      rc = dw_cuda_launch_fn_1(fn_bwd_v_f, "dw_acoustic_bwd_v", gx, gy, gz, bx,
                               by, bz, G.stream, &bvf);
    }
    if (rc != 0) return rc;

    /* Transpose of velocity sources (stage_slot == 0) */
    for (int s = 0; s < call->n_sources; ++s) {
      const DwSurveyChannel& ch = call->sources[s];
      if (ch.stage_slot != 0) continue;
      rc = dw_gather(G.is_cuda, G.device_id, G.stream, G.dtype, G.n_shots,
                     shot_idx, shot_numel, ch.n_per_shot, t, ch.locations,
                     ch.amplitudes, ch.scale, call->state[ch.field_idx]);
      if (rc != 0) return rc;
    }

    /* Fused Stage P^T + buoy grads + phi update (2.5D in 3D!) */
    int const b_st_base = is_vti ? 3 : 1;
    DwAcousticBwdPFusedParams<T> bpf{};
    if (use_p_carrier && do_grad) {
      bpf.p_store = (1 < sess.n_slots && sess.slots[1].active)
                        ? (const T*)dw_storage_step_ptr(&sess, 1, step_idx)
                        : nullptr;
      bpf.psi_collar =
          (p_collar.shot_numel > 0 && 2 < sess.n_slots && sess.slots[2].active)
              ? (const T*)dw_storage_step_ptr(&sess, 2, step_idx)
              : nullptr;
      bpf.collar = p_collar;
    }
    for (int ax = ax_start; ax < 3; ++ax) {
      bpf.v_adj[ax] = (const T*)call->state[2 + ax];
      bpf.buoy[ax] = (const T*)call->model[b_mod_off + ax];
      int const s_bg = b_st_base + ax;
      bpf.b_store[ax] =
          (!use_p_carrier && do_grad && s_bg < sess.n_slots &&
           sess.slots[s_bg].active)
              ? (const T*)dw_storage_step_ptr(&sess, s_bg, step_idx)
              : nullptr;
      int gb_ps = 0;
      bpf.grad_b[ax] = get_grad_ptr(b_mod_off + ax, tid, &gb_ps);
      if ((call->model_batched_mask >> (b_mod_off + ax)) & 1u)
        bpf.b_batched_mask |= (1u << ax);
      if (do_grad && ((call->model_grad_mask >> (b_mod_off + ax)) & 1u) &&
          bpf.grad_b[ax] && (bpf.b_store[ax] || bpf.p_store))
        bpf.do_gb_mask |= (1u << ax);
      if (gb_ps) bpf.gb_per_shot_mask |= (1u << ax);
      bpf.psi[ax] = (const T*)call->state[8 + ax];
      bpf.dbar[ax] = (ax == ax_start) ? db_sym : db_tr;
      bpf.phi[ax] = (T*)call->state[5 + ax];
      bpf.a[ax] = (const T*)call->profiles[4LL * ax + 0];
      bpf.bh[ax] = (const T*)call->profiles[4LL * ax + 3];
      bpf.rd[ax] = (T)G.rd[ax];
    }
    bpf.k_mod = (const T*)call->model[0];
    bpf.p_adj = (T*)call->state[0];
    bpf.sh_adj = is_vti ? (T*)call->state[1] : nullptr;
    bpf.nz = nz;
    bpf.ny = ny;
    bpf.nx = nx;
    bpf.n_shots = G.n_shots;
    bpf.shot_numel = shot_numel;
    bpf.z0 = int_lo[0];
    bpf.z1 = int_hi[0];
    bpf.y0 = int_lo[1];
    bpf.y1 = int_hi[1];
    bpf.x0 = int_lo[2];
    bpf.x1 = int_hi[2];
    bpf.z1_h = (G.ndim >= 3) ? (nz - P) : 1;
    bpf.y1_h = (G.ndim >= 2) ? (ny - P) : 1;
    bpf.x1_h = nx - P;
    for (int a = 0; a < 3; ++a) {
      bpf.pml_b_lo[a] = G.pml_b_lo[a];
      bpf.pml_b_hi[a] = G.pml_b_hi[a];
    }
    bpf.dt = (T)G.dt;
    bpf.slab = slab;
    bpf.s_dt = sign_v * (T)G.dt;
    bpf.sr = (T)G.step_ratio;
    bpf.ndim = G.ndim;
    bpf.is_vti = is_vti ? 1 : 0;
    bpf.is_mpml = G.is_mpml;
    bpf.mode_fused_dbar = use_cuda_fused_dbar ? 1 : 0;
    bpf.k_batched = (int32_t)((call->model_batched_mask >> 0) & 1u);
    if (G.ndim == 2 && sizeof(T) == 4) {
      unsigned gxi = 0u, gyi = 0u, gzi = 0u;
      dw_compute_gpu_grid(2, 1, bpf.y1 - bpf.y0, bpf.x1 - bpf.x0, G.n_shots,
                          32u, 8u, 1u, &gxi, &gyi, &gzi);
      rc = dw_cuda_launch_fn_1(fn_bwd_p_f, "dw_acoustic_bwd_p", gxi, gyi, gzi,
                               32u, 8u, 1u, G.stream, &bpf);
    } else {
      rc = dw_cuda_launch_fn_1(fn_bwd_p_f, "dw_acoustic_bwd_p", gx, gy, gz, bx,
                               by, bz, G.stream, &bpf);
    }
    if (rc != 0) return rc;

    /* Fused psi_adj update (in constitutive_f{32,64}!) */
    DwAcousticBwdPsiAllParams<T> bps{};
    for (int ax = ax_start; ax < 3; ++ax) {
      bps.v_adj[ax] = (const T*)call->state[2 + ax];
      bps.buoy[ax] = (const T*)call->model[b_mod_off + ax];
      bps.psi[ax] = (T*)call->state[8 + ax];
      bps.ah[ax] = (const T*)call->profiles[4LL * ax + 2];
    }
    bps.nz = nz;
    bps.ny = ny;
    bps.nx = nx;
    bps.n_shots = G.n_shots;
    bps.shot_numel = shot_numel;
    bps.z0 = int_lo[0];
    bps.z1 = int_hi[0];
    bps.y0 = int_lo[1];
    bps.y1 = int_hi[1];
    bps.x0 = int_lo[2];
    bps.x1 = int_hi[2];
    bps.z1_h = (G.ndim >= 3) ? (nz - P) : 1;
    bps.y1_h = (G.ndim >= 2) ? (ny - P) : 1;
    bps.x1_h = nx - P;
    for (int a = 0; a < 3; ++a) {
      bps.pml_b_lo[a] = G.pml_b_lo[a];
      bps.pml_b_hi[a] = G.pml_b_hi[a];
      bps.pml_bh_lo[a] = pml_bh_lo[a];
      bps.pml_bh_hi[a] = pml_bh_hi[a];
    }
    bps.s_dt = sign_v * (T)G.dt;
    bps.slab = slab;
    bps.b_batched_mask = bpf.b_batched_mask;
    bps.ndim = G.ndim;
    bps.is_mpml = G.is_mpml;
    return dw_cuda_launch_fn_1(fn_bwd_psi_all, "dw_acoustic_bwd_psi_all", gx,
                               gy, gz, bx, by, bz, G.stream, &bps);
  }

  int run_bwd_v_set(int64_t shot_idx, int base_st, const T* db_sym,
                    const T* db_tr) const {
    if (ax_start < 0 || ax_start > 2) return -1;
    for (int ax = ax_start; ax < 3; ++ax) {
      const T* db_ax = (ax == ax_start) ? db_sym : db_tr;
      DwAcousticBwdVParams<T> bv{};
      bv.dbar = db_ax;
      bv.phi = (const T*)call->state[base_st + 5 + ax];
      bv.v_adj = (T*)call->state[base_st + 2 + ax];
      bv.b = (const T*)call->profiles[4LL * ax + 1];
      bv.nz = nz;
      bv.ny = ny;
      bv.nx = nx;
      bv.n_shots = G.n_shots;
      bv.shot_numel = shot_numel;
      bv.z0 = int_lo[0];
      bv.z1 = (ax == 0) ? (nz - P) : int_hi[0];
      bv.y0 = int_lo[1];
      bv.y1 = (ax == 1) ? (ny - P) : int_hi[1];
      bv.x0 = int_lo[2];
      bv.x1 = (ax == 2) ? (nx - P) : int_hi[2];
      bv.pml_z0 = (ax == 0) ? pml_bh_lo[0] : G.pml_b_lo[0];
      bv.pml_z1 = (ax == 0) ? pml_bh_hi[0] : G.pml_b_hi[0];
      bv.pml_y0 = (ax == 1) ? pml_bh_lo[1] : G.pml_b_lo[1];
      bv.pml_y1 = (ax == 1) ? pml_bh_hi[1] : G.pml_b_hi[1];
      bv.pml_x0 = (ax == 2) ? pml_bh_lo[2] : G.pml_b_lo[2];
      bv.pml_x1 = (ax == 2) ? pml_bh_hi[2] : G.pml_b_hi[2];
      bv.rd = (T)G.rd[ax];
      bv.slab = slab;
      bv.ndim = G.ndim;
      bv.axis = ax;
      bv.is_mpml = G.is_mpml;
      int rl = launch_acoustic_bwd_v(call, &bv, shot_idx);
      if (rl != 0) return rl;
      if (G.has_bc &&
          (G.bc[2LL * ax] != DW_BC_PML || G.bc[2LL * ax + 1] != DW_BC_PML)) {
        DwGatherPml const gpml{call->profiles[4LL * ax + 1],
                               nullptr,
                               call->state[base_st + 5 + ax],
                               nullptr,
                               slab.hi_beg[ax],
                               slab.shift[ax],
                               slab.len[ax],
                               slab.shot_numel[ax],
                               G.is_mpml};
        rl = dw_bc_gather_stag(G.is_cuda, G.device_id, G.stream, G.dtype,
                               G.ndim, G.dims, G.n_shots, shot_idx, P, ax,
                               int_lo, int_hi, 0, 1, G.bc[2LL * ax],
                               G.bc[2LL * ax + 1], G.rd[ax],
                               call->state[base_st + 2 + ax], db_ax, &gpml);
        if (rl != 0) return rl;
      }
    }
    return apply_v_bc(base_st, shot_idx, 1);
  }

  int run_bwd_p_set(int64_t shot_idx, int tid, int do_grad, int64_t step_idx,
                    int base_st, int bb_off, const T* db_sym, const T* db_tr) {
    if (ax_start < 0 || ax_start > 2) return -1;
    DwAcousticBwdPParams<T> bp{};
    bp.bbar_z = (G.ndim >= 3) ? (const T*)call->work[bb_off + 0] : nullptr;
    bp.bbar_y = (G.ndim >= 2) ? (const T*)call->work[bb_off + 1] : nullptr;
    bp.bbar_x = (const T*)call->work[bb_off + 2];
    bp.psi_z = (const T*)call->state[base_st + 8];
    bp.psi_y = (const T*)call->state[base_st + 9];
    bp.psi_x = (const T*)call->state[base_st + 10];
    bp.dbar_z = (G.ndim >= 3) ? ((ax_start == 0) ? db_sym : db_tr) : nullptr;
    bp.dbar_y = (G.ndim >= 2) ? ((ax_start == 1) ? db_sym : db_tr) : nullptr;
    bp.dbar_x = (ax_start == 2) ? db_sym : db_tr;
    bp.phi_z = (T*)call->state[base_st + 5];
    bp.phi_y = (T*)call->state[base_st + 6];
    bp.phi_x = (T*)call->state[base_st + 7];
    bp.p_adj = (T*)call->state[base_st + 0];
    bp.sh_adj = is_vti ? (T*)call->state[base_st + 1] : nullptr;
    if (use_p_carrier && base_st == 0 && do_grad) {
      bp.p_store = (1 < sess.n_slots && sess.slots[1].active)
                       ? (const T*)dw_storage_step_ptr(&sess, 1, step_idx)
                       : nullptr;
      bp.psi_collar =
          (p_collar.shot_numel > 0 && 2 < sess.n_slots && sess.slots[2].active)
              ? (const T*)dw_storage_step_ptr(&sess, 2, step_idx)
              : nullptr;
      bp.collar = p_collar;
      bp.s_dt = sign_v * (T)G.dt;
      bp.sr = (T)G.step_ratio;
      for (int ax = ax_start; ax < 3; ++ax) {
        bp.v_adj[ax] = (const T*)call->state[2 + ax];
        int gb_ps = 0;
        bp.grad_b[ax] = get_grad_ptr(b_mod_off + ax, tid, &gb_ps);
        if (((call->model_grad_mask >> (b_mod_off + ax)) & 1u) &&
            bp.grad_b[ax] && bp.p_store) {
          bp.do_gb_mask |= (1u << ax);
        }
        if (gb_ps) bp.gb_per_shot_mask |= (1u << ax);
      }
    }
    bp.z1_h = (G.ndim >= 3) ? (nz - P) : 1;
    bp.y1_h = (G.ndim >= 2) ? (ny - P) : 1;
    bp.x1_h = nx - P;
    bp.az = (const T*)call->profiles[0];
    bp.bzh = (const T*)call->profiles[3];
    bp.ay = (const T*)call->profiles[4];
    bp.byh = (const T*)call->profiles[7];
    bp.ax = (const T*)call->profiles[8];
    bp.bxh = (const T*)call->profiles[11];
    bp.nz = nz;
    bp.ny = ny;
    bp.nx = nx;
    bp.n_shots = G.n_shots;
    bp.shot_numel = shot_numel;
    bp.z0 = int_lo[0];
    bp.z1 = int_hi[0];
    bp.y0 = int_lo[1];
    bp.y1 = int_hi[1];
    bp.x0 = int_lo[2];
    bp.x1 = int_hi[2];
    bp.pml_z0 = G.pml_b_lo[0];
    bp.pml_z1 = G.pml_b_hi[0];
    bp.pml_y0 = G.pml_b_lo[1];
    bp.pml_y1 = G.pml_b_hi[1];
    bp.pml_x0 = G.pml_b_lo[2];
    bp.pml_x1 = G.pml_b_hi[2];
    bp.rdz = (T)G.rd[0];
    bp.slab = slab;
    bp.rdy = (T)G.rd[1];
    bp.rdx = (T)G.rd[2];
    bp.ndim = G.ndim;
    bp.is_vti = is_vti ? 1 : 0;
    bp.is_mpml = G.is_mpml;
    int rl = launch_acoustic_bwd_p(call, &bp, shot_idx);
    if (rl != 0) return rl;

    if (G.has_bc) {
      for (int ax = ax_start; ax < 3; ++ax) {
        if (G.bc[2LL * ax] == DW_BC_PML && G.bc[2LL * ax + 1] == DW_BC_PML)
          continue;
        int64_t const vh_hi[3] = {ax == 0 ? (nz - P) : int_hi[0],
                                  ax == 1 ? (ny - P) : int_hi[1],
                                  ax == 2 ? (nx - P) : int_hi[2]};
        int const p_slot = (is_vti && ax != ax_start) ? 1 : 0;
        DwGatherPml const gpml{call->profiles[4LL * ax + 3],
                               nullptr,
                               call->state[base_st + 8 + ax],
                               nullptr,
                               slab.hi_beg[ax],
                               slab.shift[ax],
                               slab.len[ax],
                               slab.shot_numel[ax],
                               G.is_mpml};
        rl = dw_bc_gather_stag(
            G.is_cuda, G.device_id, G.stream, G.dtype, G.ndim, G.dims,
            G.n_shots, shot_idx, P, ax, int_lo, vh_hi, 1, 0, G.bc[2LL * ax],
            G.bc[2LL * ax + 1], G.rd[ax], call->state[base_st + p_slot],
            call->work[bb_off + ax], &gpml);
        if (rl != 0) return rl;
      }
    }

    for (int ax = ax_start; ax < 3; ++ax) {
      DwAcousticBwdPsiParams<T> ps{};
      ps.psi = (T*)call->state[base_st + 8 + ax];
      ps.bbar = (const T*)call->work[bb_off + ax];
      ps.ah = (const T*)call->profiles[4LL * ax + 2];
      ps.nz = nz;
      ps.ny = ny;
      ps.nx = nx;
      ps.n_shots = G.n_shots;
      ps.shot_numel = shot_numel;
      ps.z0 = int_lo[0];
      ps.z1 = (ax == 0) ? (nz - P) : int_hi[0];
      ps.y0 = int_lo[1];
      ps.y1 = (ax == 1) ? (ny - P) : int_hi[1];
      ps.x0 = int_lo[2];
      ps.x1 = (ax == 2) ? (nx - P) : int_hi[2];
      ps.pml_z0 = (ax == 0) ? pml_bh_lo[0] : G.pml_b_lo[0];
      ps.pml_z1 = (ax == 0) ? pml_bh_hi[0] : G.pml_b_hi[0];
      ps.pml_y0 = (ax == 1) ? pml_bh_lo[1] : G.pml_b_lo[1];
      ps.pml_y1 = (ax == 1) ? pml_bh_hi[1] : G.pml_b_hi[1];
      ps.pml_x0 = (ax == 2) ? pml_bh_lo[2] : G.pml_b_lo[2];
      ps.pml_x1 = (ax == 2) ? pml_bh_hi[2] : G.pml_b_hi[2];
      ps.ndim = G.ndim;
      ps.slab = slab;
      ps.axis = ax;
      ps.is_mpml = G.is_mpml;
      if constexpr (sizeof(T) == 4)
        rl = dw_acoustic_bwd_psi_f32(G.is_cuda, G.device_id, G.stream, &ps,
                                     shot_idx);
      else
        rl = dw_acoustic_bwd_psi_f64(G.is_cuda, G.device_id, G.stream, &ps,
                                     shot_idx);
      if (rl != 0) return rl;
    }
    return 0;
  }

  int run_bwd_step_general(int64_t shot_idx, int tid, int64_t t, int do_grad,
                           int64_t step_idx) {
    if (ax_start < 0 || ax_start > 2) return -1;
    int rc = 0;
    /* 3a. Pointwise C_p^T -> dbar (+ GSLS r_adj + stiffness grads) */
    rc = run_bwd_prep_p(G.is_cuda, shot_idx, tid, do_grad, step_idx);
    if (rc != 0) return rc;

    /* 3b. Pure kinematic E_div^T -> v_adj (+ guard gather + B_v^T) */
    if (is_vti) {
      rc = run_bwd_v_set(shot_idx, 0, (const T*)call->work[0],
                         (const T*)call->work[1]);
    } else {
      rc = run_bwd_v_set(shot_idx, 0, (const T*)call->work[0],
                         (const T*)call->work[0]);
      if (rc == 0 && is_born_full_bwd)
        rc = run_bwd_v_set(shot_idx, 12, (const T*)call->work[1],
                           (const T*)call->work[1]);
    }
    if (rc != 0) return rc;

    /* 5. Transpose of velocity sources (stage_slot == 0) */
    for (int s = 0; s < call->n_sources; ++s) {
      const DwSurveyChannel& ch = call->sources[s];
      if (ch.stage_slot != 0) continue;
      rc = dw_gather(G.is_cuda, G.device_id, G.stream, G.dtype, G.n_shots,
                     shot_idx, shot_numel, ch.n_per_shot, t, ch.locations,
                     ch.amplitudes, ch.scale, call->state[ch.field_idx]);
      if (rc != 0) return rc;
    }

    /* 6a. Pointwise C_v^T -> bbar_d (+ buoyancy grads) */
    int const bbar_work_off = (is_vti || is_born_full_bwd) ? 2 : 1;
    int const b_st_base = is_vti ? 3 : 1;
    for (int ax = ax_start; ax < 3; ++ax) {
      DwAcousticBwdPrepVParams<T> cpv{};
      cpv.v_adj = (const T*)call->state[2 + ax];
      cpv.v_sc_adj =
          is_born_full_bwd ? (const T*)call->state[12 + 2 + ax] : nullptr;
      cpv.bbar = (T*)call->work[bbar_work_off + ax];
      cpv.bbar_sc = is_born_full_bwd ? (T*)call->work[5 + ax] : nullptr;
      cpv.buoy = (const T*)call->model[b_mod_off + ax];
      cpv.dbuoy = is_born_full_bwd ? (const T*)call->model[5 + ax] : nullptr;
      int const s_bg = b_st_base + ax;
      int const s_sc = 5 + ax;
      cpv.bst = (!use_p_carrier && do_grad && s_bg < sess.n_slots &&
                 sess.slots[s_bg].active)
                    ? (const T*)dw_storage_step_ptr(&sess, s_bg, step_idx)
                    : nullptr;
      cpv.bst_sc = (do_grad && is_born_full_bwd && s_sc < sess.n_slots &&
                    sess.slots[s_sc].active)
                       ? (const T*)dw_storage_step_ptr(&sess, s_sc, step_idx)
                       : nullptr;
      int gb_ps = 0, gdb_ps = 0;
      cpv.grad_b =
          (!is_bwd_sc) ? get_grad_ptr(b_mod_off + ax, tid, &gb_ps) : nullptr;
      cpv.grad_db = is_born ? get_grad_ptr(5 + ax, tid, &gdb_ps) : nullptr;
      cpv.nz = nz;
      cpv.ny = ny;
      cpv.nx = nx;
      cpv.n_shots = G.n_shots;
      cpv.shot_numel = shot_numel;
      cpv.z0 = int_lo[0];
      cpv.z1 = (ax == 0) ? (nz - P) : int_hi[0];
      cpv.y0 = int_lo[1];
      cpv.y1 = (ax == 1) ? (ny - P) : int_hi[1];
      cpv.x0 = int_lo[2];
      cpv.x1 = (ax == 2) ? (nx - P) : int_hi[2];
      cpv.s_dt = sign_v * (T)G.dt;
      cpv.sr = (T)G.step_ratio;
      cpv.mode = !is_born ? 0 : (is_bwd_sc ? 1 : 2);
      cpv.b_batched =
          (int32_t)((call->model_batched_mask >> (b_mod_off + ax)) & 1u);
      cpv.db_batched =
          is_born ? (int32_t)((call->model_batched_mask >> (5 + ax)) & 1u) : 0;
      cpv.do_gb = !use_p_carrier && do_grad && !is_bwd_sc &&
                  ((call->model_grad_mask >> (b_mod_off + ax)) & 1u);
      cpv.do_gdb =
          do_grad && is_born && ((call->model_grad_mask >> (5 + ax)) & 1u);
      cpv.gb_per_shot = gb_ps;
      cpv.gdb_per_shot = gdb_ps;

      if constexpr (sizeof(T) == 4)
        rc = dw_acoustic_bwd_prep_v_f32(G.is_cuda, G.device_id, G.stream, &cpv,
                                        shot_idx);
      else
        rc = dw_acoustic_bwd_prep_v_f64(G.is_cuda, G.device_id, G.stream, &cpv,
                                        shot_idx);
      if (rc != 0) return rc;
    }

    /* 6b. Pure kinematic E_grad^T -> p_adj (+ phi + guard + psi) */
    if (is_vti) {
      return run_bwd_p_set(shot_idx, tid, do_grad, step_idx, 0, bbar_work_off,
                           (const T*)call->work[0], (const T*)call->work[1]);
    }
    rc = run_bwd_p_set(shot_idx, tid, do_grad, step_idx, 0, bbar_work_off,
                       (const T*)call->work[0], (const T*)call->work[0]);
    if (rc == 0 && is_born_full_bwd) {
      rc = run_bwd_p_set(shot_idx, tid, do_grad, step_idx, 12, 5,
                         (const T*)call->work[1], (const T*)call->work[1]);
    }
    return rc;
  }

  int run_bwd_step(int64_t shot_idx, int tid, int64_t k) {
    int rc = 0;
    int64_t const t = G.start_t - 1 - k;
    int const do_grad = ((t % G.step_ratio) == 0);
    int64_t const step_idx = t / G.step_ratio;

    /* 1. Load storage snapshots */
    if (do_grad) {
      rc = dw_storage_load_step(&sess, step_idx, shot_idx, G.stream);
      if (rc != 0) return rc;
    }

    /* 2. Transpose of pressure/stress sources (stage_slot == 1) */
    for (int s = 0; s < call->n_sources; ++s) {
      const DwSurveyChannel& ch = call->sources[s];
      if (ch.stage_slot != 1) continue;
      rc = dw_gather(G.is_cuda, G.device_id, G.stream, G.dtype, G.n_shots,
                     shot_idx, shot_numel, ch.n_per_shot, t, ch.locations,
                     ch.amplitudes, ch.scale, call->state[ch.field_idx]);
      if (rc != 0) return rc;
    }

    if (use_cuda_fused_bwd) {
      rc = run_bwd_step_cuda_fused(shot_idx, tid, t, do_grad, step_idx);
    } else {
      rc = run_bwd_step_general(shot_idx, tid, t, do_grad, step_idx);
    }
    if (rc != 0) return rc;

    /* 7. Transpose of receivers */
    for (int r = 0; r < call->n_receivers; ++r) {
      const DwSurveyChannel& ch = call->receivers[r];
      rc = dw_scatter_add(G.is_cuda, G.device_id, G.stream, G.dtype, G.n_shots,
                          shot_idx, shot_numel, ch.n_per_shot, t, ch.locations,
                          ch.amplitudes, ch.scale, call->state[ch.field_idx]);
      if (rc != 0) return rc;
    }

    /* 8. Transpose of pre-step pressure/stress guard fill B_p^T */
    rc = apply_p_bc(0, shot_idx, 1);
    if (rc != 0) return rc;
    if (is_born_full_bwd) {
      rc = apply_p_bc(12, shot_idx, 1);
      if (rc != 0) return rc;
    }
    return 0;
  }

  int run_shot(int64_t sh_iter, int tid) {
    int rc = 0;
    int64_t const shot_idx = G.is_cuda ? -1 : sh_iter;
    if (is_fwd) {
      for (int64_t k = 0; k < G.nt && rc == 0; ++k) {
        rc = run_fwd_step(shot_idx, k);
      }
      /* 9. Post-loop boundary consistency fill */
      if (rc == 0 && (call->flags & DW_FLAG_SKIP_POST_BC) == 0) {
        rc = apply_p_bc(0, shot_idx, 0);
        if (rc == 0 && is_vti) rc = apply_v_bc(0, shot_idx, 0);
        if (rc == 0 && is_born) rc = apply_p_bc(12, shot_idx, 0);
      }
      return rc;
    }
    /* ======================== BACKWARD (E^T o C^T) =============== */
    if ((call->flags & DW_FLAG_SKIP_POST_BC) == 0) {
      if (is_vti) {
        rc = apply_v_bc(0, shot_idx, 1);
        if (rc != 0) return rc;
      }
      rc = apply_p_bc(0, shot_idx, 1);
      if (rc != 0) return rc;
      if (is_born_full_bwd) {
        rc = apply_p_bc(12, shot_idx, 1);
        if (rc != 0) return rc;
      }
    }
    for (int64_t k = 0; k < G.nt && rc == 0; ++k) {
      rc = run_bwd_step(shot_idx, tid, k);
    }
    return rc;
  }

  int finalize_bwd() {
    cpu_gscr.reduce_into(call);
    /* Reduce per-shot CUDA grad scratch (skip 1D ar slot which was reduced via
     * block atomicAdd directly into grad_model[2][0..n_mech-1]!) */
    return dw_reduce_bwd_scratch_cuda<T>(
        call, shot_numel, r_lstride, [&](int m) -> int64_t {
          if (is_visco && G.ar_is_1d && m == 2) return 0;
          return (is_visco && (m == 1 || m == 2)) ? G.n_mech : 1;
        });
  }

  int cleanup(int rc) {
    if (!sess_open) return rc;
    sess_open = false;
    int const close_rc = dw_storage_close(&sess, G.stream);
    return (rc != 0) ? rc : close_rc;
  }
};

template <typename T>
int acoustic_run_typed(const DwCall* call) {
  return dw_run_typed_driver<AcousticRunner<T>>(call);
}

template <typename T>
int acoustic_op_grad_typed(const DwCall* call, int is_adj) {
  const DwGrid& G = call->grid;
  if (G.ndim < 1 || G.ndim > 3) return -1;
  if (G.n_shots <= 0) return 0;
  int64_t const P = G.accuracy / 2;
  int64_t const nz = G.dims[0], ny = G.dims[1], nx = G.dims[2];
  int64_t const shot_numel = nz * ny * nx;
  DwPmlSlab const slab = dw_make_slab(G);
  int const ax_start = 3 - G.ndim;
  int64_t const int_lo[3] = {G.ndim >= 3 ? P : 0, G.ndim >= 2 ? P : 0, P};
  int64_t const int_hi[3] = {G.ndim >= 3 ? (nz - P + 1) : 1,
                             G.ndim >= 2 ? (ny - P + 1) : 1, nx - P + 1};
  int64_t pml_h_lo[3], pml_h_hi[3];
  dw_compute_pml_half_bounds(G.pml_lo, G.pml_hi, pml_h_lo, pml_h_hi);
  int64_t const n_outer_shots = G.is_cuda ? 1 : G.n_shots;
  int rc = 0;
  for (int64_t sh_iter = 0; sh_iter < n_outer_shots && rc == 0; ++sh_iter) {
    int64_t const shot_idx = G.is_cuda ? -1 : sh_iter;
    if (!is_adj) {
      for (int ax = ax_start; ax < 3 && rc == 0; ++ax) {
        DwAcousticFwdVParams<T> pv{};
        pv.p = (const T*)call->state[0];
        pv.v = nullptr;
        pv.psi = (T*)call->state[4 + ax];
        pv.dp_bg_out = (T*)call->state[1 + ax];
        pv.buoy = nullptr;
        pv.ah = (const T*)call->profiles[2LL * ax];
        pv.bh = (const T*)call->profiles[2LL * ax + 1];
        pv.nz = nz;
        pv.ny = ny;
        pv.nx = nx;
        pv.n_shots = G.n_shots;
        pv.shot_numel = shot_numel;
        pv.z0 = int_lo[0];
        pv.z1 = int_hi[0] - (ax == 0 ? 1 : 0);
        pv.y0 = int_lo[1];
        pv.y1 = int_hi[1] - (ax == 1 ? 1 : 0);
        pv.x0 = int_lo[2];
        pv.x1 = int_hi[2] - (ax == 2 ? 1 : 0);
        pv.pml_z0 = (ax == 0) ? pml_h_lo[0] : G.pml_lo[0];
        pv.pml_z1 = (ax == 0) ? pml_h_hi[0] : G.pml_hi[0];
        pv.pml_y0 = (ax == 1) ? pml_h_lo[1] : G.pml_lo[1];
        pv.pml_y1 = (ax == 1) ? pml_h_hi[1] : G.pml_hi[1];
        pv.pml_x0 = (ax == 2) ? pml_h_lo[2] : G.pml_lo[2];
        pv.pml_x1 = (ax == 2) ? pml_h_hi[2] : G.pml_hi[2];
        pv.dt = T(0);
        pv.slab = slab;
        pv.rd = (T)G.rd[ax];
        pv.sign_v = T(1);
        pv.ndim = G.ndim;
        pv.axis = ax;
        pv.is_mpml = G.is_mpml;
        rc = launch_acoustic_fwd_v(call, &pv, shot_idx);
      }
    } else {
      DwAcousticBwdPParams<T> bp{};
      bp.bbar_z = (G.ndim >= 3) ? (const T*)call->work[0] : nullptr;
      bp.bbar_y = (G.ndim >= 2) ? (const T*)call->work[1] : nullptr;
      bp.bbar_x = (const T*)call->work[2];
      bp.psi_z = (G.ndim >= 3) ? (const T*)call->state[4] : nullptr;
      bp.psi_y = (G.ndim >= 2) ? (const T*)call->state[5] : nullptr;
      bp.psi_x = (const T*)call->state[6];
      bp.p_adj = (T*)call->state[0];
      bp.bzh = (G.ndim >= 3) ? (const T*)call->profiles[1] : nullptr;
      bp.byh = (G.ndim >= 2) ? (const T*)call->profiles[3] : nullptr;
      bp.bxh = (const T*)call->profiles[5];
      bp.nz = nz;
      bp.ny = ny;
      bp.nx = nx;
      bp.n_shots = G.n_shots;
      bp.shot_numel = shot_numel;
      bp.z0 = int_lo[0];
      bp.z1 = int_hi[0];
      bp.y0 = int_lo[1];
      bp.y1 = int_hi[1];
      bp.x0 = int_lo[2];
      bp.x1 = int_hi[2];
      bp.pml_z0 = G.pml_b_lo[0];
      bp.pml_z1 = G.pml_b_hi[0];
      bp.pml_y0 = G.pml_b_lo[1];
      bp.pml_y1 = G.pml_b_hi[1];
      bp.pml_x0 = G.pml_b_lo[2];
      bp.pml_x1 = G.pml_b_hi[2];
      bp.slab = slab;
      bp.rdz = (T)G.rd[0];
      bp.rdy = (T)G.rd[1];
      bp.rdx = (T)G.rd[2];
      bp.ndim = G.ndim;
      bp.is_vti = 0;
      bp.is_mpml = G.is_mpml;
      rc = launch_acoustic_bwd_p(call, &bp, shot_idx);
    }
  }
  return rc;
}

template <typename T>
int acoustic_op_div_typed(const DwCall* call, int is_adj) {
  const DwGrid& G = call->grid;
  if (G.ndim < 1 || G.ndim > 3) return -1;
  if (G.n_shots <= 0) return 0;
  int64_t const P = G.accuracy / 2;
  int64_t const nz = G.dims[0], ny = G.dims[1], nx = G.dims[2];
  int64_t const shot_numel = nz * ny * nx;
  DwPmlSlab const slab = dw_make_slab(G);
  int const ax_start = 3 - G.ndim;
  int64_t const int_lo[3] = {G.ndim >= 3 ? P : 0, G.ndim >= 2 ? P : 0, P};
  int64_t const int_hi[3] = {G.ndim >= 3 ? (nz - P + 1) : 1,
                             G.ndim >= 2 ? (ny - P + 1) : 1, nx - P + 1};
  int64_t const n_outer_shots = G.is_cuda ? 1 : G.n_shots;
  int rc = 0;
  for (int64_t sh_iter = 0; sh_iter < n_outer_shots && rc == 0; ++sh_iter) {
    int64_t const shot_idx = G.is_cuda ? -1 : sh_iter;
    if (!is_adj) {
      DwAcousticFwdPParams<T> pp{};
      pp.vz = (G.ndim >= 3) ? (const T*)call->state[1] : nullptr;
      pp.vy = (G.ndim >= 2) ? (const T*)call->state[2] : nullptr;
      pp.vx = (const T*)call->state[3];
      pp.p = nullptr;
      pp.m0 = nullptr;
      pp.phi_z = (G.ndim >= 3) ? (T*)call->state[4] : nullptr;
      pp.phi_y = (G.ndim >= 2) ? (T*)call->state[5] : nullptr;
      pp.phi_x = (T*)call->state[6];
      pp.store0 = (T*)call->state[0];
      pp.az = (G.ndim >= 3) ? (const T*)call->profiles[0] : nullptr;
      pp.bz = (G.ndim >= 3) ? (const T*)call->profiles[1] : nullptr;
      pp.ay = (G.ndim >= 2) ? (const T*)call->profiles[2] : nullptr;
      pp.by = (G.ndim >= 2) ? (const T*)call->profiles[3] : nullptr;
      pp.ax = (const T*)call->profiles[4];
      pp.bx = (const T*)call->profiles[5];
      pp.nz = nz;
      pp.ny = ny;
      pp.nx = nx;
      pp.n_shots = G.n_shots;
      pp.shot_numel = shot_numel;
      pp.z0 = int_lo[0];
      pp.z1 = int_hi[0];
      pp.y0 = int_lo[1];
      pp.y1 = int_hi[1];
      pp.x0 = int_lo[2];
      pp.x1 = int_hi[2];
      pp.pml_z0 = G.pml_lo[0];
      pp.pml_z1 = G.pml_hi[0];
      pp.pml_y0 = G.pml_lo[1];
      pp.pml_y1 = G.pml_hi[1];
      pp.pml_x0 = G.pml_lo[2];
      pp.pml_x1 = G.pml_hi[2];
      pp.dt = T(0);
      pp.slab = slab;
      pp.rdz = (T)G.rd[0];
      pp.rdy = (T)G.rd[1];
      pp.rdx = (T)G.rd[2];
      pp.ndim = G.ndim;
      pp.rheo_kind = 0;
      pp.is_mpml = G.is_mpml;
      pp.store_div = 1;
      rc = launch_acoustic_fwd_p(call, &pp, shot_idx);
    } else {
      int64_t pml_bh_lo[3], pml_bh_hi[3];
      dw_compute_pml_half_bounds(G.pml_b_lo, G.pml_b_hi, pml_bh_lo, pml_bh_hi);
      for (int ax = ax_start; ax < 3 && rc == 0; ++ax) {
        DwAcousticBwdVParams<T> bv{};
        bv.dbar = (const T*)call->work[0];
        bv.phi = (const T*)call->state[4 + ax];
        bv.v_adj = (T*)call->state[1 + ax];
        bv.b = (const T*)call->profiles[2LL * ax + 1];
        bv.nz = nz;
        bv.ny = ny;
        bv.nx = nx;
        bv.n_shots = G.n_shots;
        bv.shot_numel = shot_numel;
        bv.z0 = int_lo[0];
        bv.z1 = int_hi[0] - (ax == 0 ? 1 : 0);
        bv.y0 = int_lo[1];
        bv.y1 = int_hi[1] - (ax == 1 ? 1 : 0);
        bv.x0 = int_lo[2];
        bv.x1 = int_hi[2] - (ax == 2 ? 1 : 0);
        bv.pml_z0 = (ax == 0) ? pml_bh_lo[0] : G.pml_b_lo[0];
        bv.pml_z1 = (ax == 0) ? pml_bh_hi[0] : G.pml_b_hi[0];
        bv.pml_y0 = (ax == 1) ? pml_bh_lo[1] : G.pml_b_lo[1];
        bv.pml_y1 = (ax == 1) ? pml_bh_hi[1] : G.pml_b_hi[1];
        bv.pml_x0 = (ax == 2) ? pml_bh_lo[2] : G.pml_b_lo[2];
        bv.pml_x1 = (ax == 2) ? pml_bh_hi[2] : G.pml_b_hi[2];
        bv.slab = slab;
        bv.rd = (T)G.rd[ax];
        bv.ndim = G.ndim;
        bv.axis = ax;
        bv.is_mpml = G.is_mpml;
        rc = launch_acoustic_bwd_v(call, &bv, shot_idx);
      }
    }
  }
  return rc;
}

} /* namespace */

DW_DEFINE_DTYPE_DISPATCH_1(dw_acoustic_execute, acoustic_run_typed)
DW_DEFINE_DTYPE_DISPATCH_OP(dw_acoustic_op_grad, acoustic_op_grad_typed)
DW_DEFINE_DTYPE_DISPATCH_OP(dw_acoustic_op_div, acoustic_op_div_typed)
