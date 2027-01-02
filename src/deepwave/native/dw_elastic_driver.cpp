/* dw_elastic_driver.cpp — Elastic / elastic_pm / elastic_born / elastic_vti /
 * viscoelastic (1..L GSLS) orchestrator (1D/2D/3D, C-PML + M-PML, 2.5D CUDA).
 */
#include <stdint.h>
#include <string.h>

#include "dw_abi.h"
#include "dw_boundary.h"
#include "dw_constitutive.h"
#include "dw_cuda_driver.h"
#include "dw_dispatch.h"
#include "dw_elastic.h"
#include "dw_storage.h"

namespace {

inline bool is_visco_ar_slot(int m) {
  return (m == 2 || m == 5 || m == 8 || m == 11 || m == 14);
}

DW_DEFINE_CORE_LAUNCHER(elastic_fwd_v, DW_CORE_ELASTIC, DwElasticFwdVParams,
                        dw_elastic_fwd_v_cpu, "dw_elastic_fwd_v_f32",
                        "dw_elastic_fwd_v_f64")
DW_DEFINE_CORE_LAUNCHER(elastic_fwd_norm, DW_CORE_ELASTIC,
                        DwElasticFwdNormParams, dw_elastic_fwd_norm_cpu,
                        "dw_elastic_fwd_norm_f32", "dw_elastic_fwd_norm_f64")
DW_DEFINE_CORE_LAUNCHER(elastic_fwd_shear, DW_CORE_ELASTIC,
                        DwElasticFwdShearParams, dw_elastic_fwd_shear_cpu,
                        "dw_elastic_fwd_shear_f32", "dw_elastic_fwd_shear_f64")
DW_DEFINE_CORE_LAUNCHER(elastic_bwd_v, DW_CORE_ELASTIC, DwElasticBwdVParams,
                        dw_elastic_bwd_v_cpu, "dw_elastic_bwd_v_f32",
                        "dw_elastic_bwd_v_f64")
DW_DEFINE_CORE_LAUNCHER(elastic_bwd_sigma, DW_CORE_ELASTIC,
                        DwElasticBwdSigmaParams, dw_elastic_bwd_sigma_cpu,
                        "dw_elastic_bwd_sigma_f32", "dw_elastic_bwd_sigma_f64")
DW_DEFINE_CORE_LAUNCHER(elastic_bwd_grad_s_3d_vc, DW_CORE_ELASTIC,
                        DwElasticBwdGradS3DVcParams,
                        dw_elastic_bwd_grad_s_3d_vc_cpu,
                        "dw_elastic_bwd_grad_s_3d_vc_f32",
                        "dw_elastic_bwd_grad_s_3d_vc_f64")

struct PairInfo {
  int d1, d2;
  int st_s;
  int mv12, mv21;
  int w12, w21;
  int ms12, ms21;
};
constexpr PairInfo kPairs[3] = {
    {0, 1, 6, 12, 14, 3, 5, 21, 23},
    {0, 2, 7, 13, 16, 4, 7, 22, 25},
    {1, 2, 8, 15, 17, 6, 8, 24, 26},
};

void vel_shear_info(int ndim, int ax, int* n_sh, int o[2], int st_s[2],
                    int st_ms[2], int w_s[2]) {
  *n_sh = 0;
  for (int p = 0; p < 3 && *n_sh < 2; ++p) {
    if (ndim < 3 && p < 2) continue;
    if (ndim < 2) continue;
    if (kPairs[p].d1 == ax) {
      o[*n_sh] = kPairs[p].d2;
      st_s[*n_sh] = kPairs[p].st_s;
      st_ms[*n_sh] = kPairs[p].ms12;
      w_s[*n_sh] = kPairs[p].w12;
      (*n_sh)++;
    } else if (kPairs[p].d2 == ax) {
      o[*n_sh] = kPairs[p].d1;
      st_s[*n_sh] = kPairs[p].st_s;
      st_ms[*n_sh] = kPairs[p].ms21;
      w_s[*n_sh] = kPairs[p].w21;
      (*n_sh)++;
    }
  }
}

template <typename T>
struct ElasticRunner {
  const DwCall* call;
  const DwGrid& G;
  int64_t P;
  int64_t nz, ny, nx, shot_numel;
  DwPmlSlab slab;
  int64_t r_lstride;
  int ax_start, p_start;
  int64_t int_lo[3]{};
  int64_t int_hi[3]{};
  int64_t pml_h_lo[3]{};
  int64_t pml_h_hi[3]{};
  bool is_born, is_pm, is_vti, is_visco;
  bool is_fwd, is_bwd_sc, is_born_full_bwd, skip_post_bc;
  bool use_v_carrier;
  DwElasticCollarMeta v_collar{};
  int buoy_off, shear_off;
  DwStorageSession sess{};
  bool sess_open = false;
  int64_t n_outer_shots;
  int n_shot_threads;
  DwCpuShotGradScratch<T> cpu_gscr;
  bool use_cuda_fused_bwd;
  const char* el_mod;
  const char* c_mod;
  dw_cufunction fn_fwd_v_2d = nullptr;
  dw_cufunction fn_fwd_v_3d = nullptr;
  dw_cufunction fn_fwd_s_2d = nullptr;
  dw_cufunction fn_fwd_s_3d = nullptr;
  dw_cufunction fn_bwd_prep_s = nullptr;
  dw_cufunction fn_bwd_prep_s_vc = nullptr;
  dw_cufunction fn_bwd_prep_s_visco = nullptr;
  dw_cufunction fn_bwd_v_f = nullptr;
  dw_cufunction fn_bwd_mv_sh = nullptr;
  dw_cufunction fn_bwd_prep_v = nullptr;
  dw_cufunction fn_bwd_s_f = nullptr;
  dw_cufunction fn_bwd_ms = nullptr;

  explicit ElasticRunner(const DwCall* c)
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
        p_start((c->grid.ndim == 3) ? 0 : ((c->grid.ndim == 2) ? 2 : 3)),
        int_lo{c->grid.ndim >= 3 ? P : 0, c->grid.ndim >= 2 ? P : 0, P},
        int_hi{c->grid.ndim >= 3 ? (nz - P + 1) : 1,
               c->grid.ndim >= 2 ? (ny - P + 1) : 1, nx - P + 1},
        is_born(c->rheology == DW_RHEO_ELASTIC_BORN),
        is_pm(c->rheology == DW_RHEO_ELASTIC_PM),
        is_vti(c->rheology == DW_RHEO_ELASTIC_VTI),
        is_visco(c->rheology == DW_RHEO_VISCOELASTIC),
        is_fwd(c->direction == DW_FWD),
        is_bwd_sc(c->direction == DW_BWD_SC),
        is_born_full_bwd(is_born && c->direction == DW_BWD),
        skip_post_bc((c->flags & DW_FLAG_SKIP_POST_BC) != 0),
        use_v_carrier(((c->flags & DW_FLAG_VELOCITY_CARRIER) != 0) &&
                      c->grid.ndim == 3 && !is_born && !is_pm && !is_visco &&
                      !c->grid.is_mpml),
        buoy_off(is_pm ? 12 : (is_vti ? 7 : (is_visco ? 15 : 5))),
        shear_off(is_pm ? 9 : (is_vti ? 4 : (is_visco ? 6 : 2))),
        n_outer_shots(c->grid.is_cuda ? 1 : c->grid.n_shots),
        n_shot_threads(dw_choose_cpu_shot_threads(c->grid, shot_numel)),
        use_cuda_fused_bwd(
            c->grid.is_cuda &&
            ((c->grid.ndim == 2 && !is_visco) || c->grid.ndim == 3) &&
            !is_born && !is_pm && !c->grid.has_bc),
        el_mod(
            dw_core_mod_name(DW_CORE_ELASTIC, c->grid.dtype, c->grid.accuracy)),
        c_mod(dw_const_mod_name(c->grid.dtype)) {
    dw_compute_pml_half_bounds(G.pml_lo, G.pml_hi, pml_h_lo, pml_h_hi);
  }

  T* r_group_ptr(int grp) const {
    if (!is_visco || call->n_state <= 27 || !call->state[27]) return nullptr;
    return (T*)call->state[27] + (int64_t)grp * (int64_t)G.n_mech * r_lstride;
  }

  int shear_r_grp(int p) const { return (G.ndim == 3) ? (3 + p) : 3; }

  int setup() {
    if (ax_start < 0 || ax_start > 2 || p_start < 0 || p_start > 3) return -1;
    if (is_visco && G.ndim < 2) return -1;
    if (use_v_carrier) {
      if (call->storage_compression != DW_COMPRESS_NONE) return -1;
      for (int s = 0; s < call->n_storage; ++s) {
        if (call->storage[s].active &&
            call->storage[s].compress != DW_COMPRESS_NONE)
          return -1;
      }
      int64_t off = 0;
      for (int a = 0; a < 3; ++a) {
        dw_compute_collar_axis(G.pml_lo[a], G.pml_hi[a], int_lo[a], int_hi[a],
                               &v_collar.n_lo_end[a], &v_collar.n_hi_beg[a],
                               &v_collar.n_lo_cnt[a], &v_collar.n_slab_len[a]);
        v_collar.off_n[a] = off;
        if (v_collar.n_slab_len[a] > 0) {
          if (a == 0)
            off += v_collar.n_slab_len[0] * ny * nx;
          else if (a == 1)
            off += nz * v_collar.n_slab_len[1] * nx;
          else
            off += nz * ny * v_collar.n_slab_len[2];
        }

        dw_compute_collar_axis(pml_h_lo[a], pml_h_hi[a], int_lo[a],
                               G.dims[a] - P, &v_collar.h_lo_end[a],
                               &v_collar.h_hi_beg[a], &v_collar.h_lo_cnt[a],
                               &v_collar.h_slab_len[a]);
      }
      int64_t const s0 = v_collar.h_slab_len[0] * ny * nx;
      int64_t const s1 = nz * v_collar.h_slab_len[1] * nx;
      int64_t const s2 = nz * ny * v_collar.h_slab_len[2];
      v_collar.off_sh[1] = off;
      v_collar.off_sh[3] = off + s0;
      v_collar.off_sh[0] = off + 2 * s0;
      v_collar.off_sh[5] = off + 2 * s0 + s1;
      v_collar.off_sh[2] = off + 2 * s0 + 2 * s1;
      v_collar.off_sh[4] = off + 2 * s0 + 2 * s1 + s2;
      v_collar.shot_numel = off + 2 * s0 + 2 * s1 + 2 * s2;
    }

    if (is_visco && G.n_mech > DW_MAX_MECH_C) {
      if (is_fwd) {
        int const n_grp = (G.ndim == 3) ? 6 : 4;
        for (int grp = 0; grp < n_grp; ++grp) {
          for (int l = DW_MAX_MECH_C; l < G.n_mech; ++l) {
            int const sidx = 9 + grp * G.n_mech + l;
            if (sidx < call->n_storage && call->storage &&
                call->storage[sidx].active)
              return -1;
          }
        }
      } else {
        uint64_t const ar_mask = (1ULL << 2) | (1ULL << 5) | (1ULL << 8) |
                                 (1ULL << 11) | (1ULL << 14);
        if ((call->model_grad_mask & ar_mask) != 0u) return -1;
      }
    }

    if (dw_storage_open(&sess, call, is_fwd ? 1 : 0) != 0) return -1;
    sess_open = true;
    if (use_v_carrier && 3 < sess.n_slots && sess.slots[3].active &&
        sess.slots[3].shot_bytes_uncomp !=
            v_collar.shot_numel * (int64_t)sizeof(T)) {
      return -1;
    }

    int rc = 0;
    if (!is_fwd && n_shot_threads > 1) {
      rc = cpu_gscr.init(call, n_shot_threads, [&](int m) -> int64_t {
        if (is_visco) {
          if (m == 1 || m == 4 || m == 7 || m == 10 || m == 13)
            return (int64_t)G.n_mech * shot_numel;
          if (is_visco_ar_slot(m))
            return G.ar_is_1d ? (int64_t)G.n_mech
                              : (int64_t)G.n_mech * shot_numel;
        }
        return shot_numel;
      });
      if (rc != 0) return rc;
    }

    if (!is_fwd) {
      for (int w = 0; w < call->n_work; ++w) {
        if (use_cuda_fused_bwd) {
          if (G.ndim == 3 && w != 0 && w != 1 && w != 2 && w != 3 && w != 4 &&
              w != 6)
            continue;
          if (G.ndim == 2 && w != 1 && w != 2 && w != 6) continue;
        }
        if (call->work[w]) {
          rc = dw_zero_buf(G.is_cuda, G.device_id, G.stream, G.dtype,
                           G.n_shots * shot_numel, call->work[w]);
          if (rc != 0) return rc;
        }
      }
    }

    /* Hoist hot CUDA CUfunction handle lookups out of the time loop */
    if (G.is_cuda) {
      if (is_fwd && !is_born) {
        if (G.ndim == 2) {
          fn_fwd_v_2d = dw_cuda_get_fn_typed<T>(G.device_id, el_mod,
                                                "dw_elastic_fwd_v_2d_f32",
                                                "dw_elastic_fwd_v_2d_f64");
          if (!fn_fwd_v_2d) return -1;
          if (!is_visco && !is_pm) {
            fn_fwd_s_2d = dw_cuda_get_fn_typed<T>(G.device_id, el_mod,
                                                  "dw_elastic_fwd_s_2d_f32",
                                                  "dw_elastic_fwd_s_2d_f64");
            if (!fn_fwd_s_2d) return -1;
          }
        } else if (G.ndim == 3) {
          fn_fwd_v_3d = dw_cuda_get_fn_typed<T>(G.device_id, el_mod,
                                                "dw_elastic_fwd_v_3d_f32",
                                                "dw_elastic_fwd_v_3d_f64");
          if (!fn_fwd_v_3d) return -1;
          if (!is_visco && !is_pm) {
            fn_fwd_s_3d = dw_cuda_get_fn_typed<T>(G.device_id, el_mod,
                                                  "dw_elastic_fwd_s_3d_f32",
                                                  "dw_elastic_fwd_s_3d_f64");
            if (!fn_fwd_s_3d) return -1;
          }
        }
      } else if (!is_fwd && use_cuda_fused_bwd) {
        bool const is2d = (G.ndim == 2);
        if (is_visco) {
          fn_bwd_prep_s_visco = dw_cuda_get_fn_typed<T>(
              G.device_id, c_mod, "dw_elastic_bwd_prep_s_3d_visco_f32",
              "dw_elastic_bwd_prep_s_3d_visco_f64");
          if (!fn_bwd_prep_s_visco) return -1;
        } else {
          fn_bwd_prep_s =
              is2d ? dw_cuda_get_fn_typed<T>(G.device_id, c_mod,
                                             "dw_elastic_bwd_prep_s_2d_f32",
                                             "dw_elastic_bwd_prep_s_2d_f64")
                   : dw_cuda_get_fn_typed<T>(G.device_id, c_mod,
                                             "dw_elastic_bwd_prep_s_3d_f32",
                                             "dw_elastic_bwd_prep_s_3d_f64");
          if (!fn_bwd_prep_s) return -1;
          if (!is2d && use_v_carrier) {
            fn_bwd_prep_s_vc = dw_cuda_get_fn_typed<T>(
                G.device_id, el_mod, "dw_elastic_bwd_prep_s_3d_vc_f32",
                "dw_elastic_bwd_prep_s_3d_vc_f64");
            if (!fn_bwd_prep_s_vc) return -1;
          }
        }
        fn_bwd_v_f = is2d
                         ? dw_cuda_get_fn_typed<T>(G.device_id, el_mod,
                                                   "dw_elastic_bwd_v_2d_f_f32",
                                                   "dw_elastic_bwd_v_2d_f_f64")
                         : dw_cuda_get_fn_typed<T>(G.device_id, el_mod,
                                                   "dw_elastic_bwd_v_3d_f_f32",
                                                   "dw_elastic_bwd_v_3d_f_f64");
        fn_bwd_mv_sh =
            is2d ? dw_cuda_get_fn_typed<T>(G.device_id, c_mod,
                                           "dw_elastic_bwd_mv_sh_2d_pml_f32",
                                           "dw_elastic_bwd_mv_sh_2d_pml_f64")
                 : dw_cuda_get_fn_typed<T>(G.device_id, c_mod,
                                           "dw_elastic_bwd_mv_sh_3d_pml_f32",
                                           "dw_elastic_bwd_mv_sh_3d_pml_f64");
        fn_bwd_prep_v =
            is2d ? dw_cuda_get_fn_typed<T>(G.device_id, c_mod,
                                           "dw_elastic_bwd_prep_v_2d_f32",
                                           "dw_elastic_bwd_prep_v_2d_f64")
                 : dw_cuda_get_fn_typed<T>(G.device_id, c_mod,
                                           "dw_elastic_bwd_prep_v_3d_f32",
                                           "dw_elastic_bwd_prep_v_3d_f64");
        fn_bwd_s_f = is2d
                         ? dw_cuda_get_fn_typed<T>(G.device_id, el_mod,
                                                   "dw_elastic_bwd_s_2d_f_f32",
                                                   "dw_elastic_bwd_s_2d_f_f64")
                         : dw_cuda_get_fn_typed<T>(G.device_id, el_mod,
                                                   "dw_elastic_bwd_s_3d_f_f32",
                                                   "dw_elastic_bwd_s_3d_f_f64");
        fn_bwd_ms =
            is2d ? dw_cuda_get_fn_typed<T>(G.device_id, c_mod,
                                           "dw_elastic_bwd_ms_2d_pml_f32",
                                           "dw_elastic_bwd_ms_2d_pml_f64")
                 : dw_cuda_get_fn_typed<T>(G.device_id, c_mod,
                                           "dw_elastic_bwd_ms_3d_pml_f32",
                                           "dw_elastic_bwd_ms_3d_pml_f64");
        if (!fn_bwd_v_f || !fn_bwd_mv_sh || !fn_bwd_prep_v || !fn_bwd_s_f ||
            !fn_bwd_ms)
          return -1;
      }
    }
    return 0;
  }

  int apply_s_bc(int base_st, int64_t shot_idx, int is_adj) const {
    if (!G.has_bc) return 0;
    if (base_st + 3 > call->n_state) return -1;
    return dw_bc_apply_elastic_s(G.is_cuda, G.device_id, G.stream, G.dtype,
                                 G.ndim, G.dims, G.n_shots, shot_idx, P, G.bc,
                                 is_adj, call->state + base_st + 3,
                                 call->n_state - (base_st + 3));
  }

  int apply_v_bc(int base_st, int64_t shot_idx, int is_adj) const {
    if (!G.has_bc) return 0;
    if (base_st > call->n_state) return -1;
    return dw_bc_apply_elastic_v(G.is_cuda, G.device_id, G.stream, G.dtype,
                                 G.ndim, G.dims, G.n_shots, shot_idx, P, G.bc,
                                 is_adj, call->state + base_st,
                                 call->n_state - base_st);
  }

  int do_gather(const DwSurveyChannel& ch, int64_t shot_idx, int64_t t) const {
    if (ch.field_idx >= 0) {
      return dw_gather(G.is_cuda, G.device_id, G.stream, G.dtype, G.n_shots,
                       shot_idx, shot_numel, ch.n_per_shot, t, ch.locations,
                       ch.amplitudes, ch.scale, call->state[ch.field_idx]);
    }
    int const base_s = (ch.field_idx == -2) ? 27 : 0;
    void* s0 = call->state[base_s + 3 + ax_start];
    void* s1 = (G.ndim >= 2) ? call->state[base_s + 3 + ax_start + 1] : nullptr;
    void* s2 = (G.ndim >= 3) ? call->state[base_s + 3 + ax_start + 2] : nullptr;
    return dw_gather_trace(G.is_cuda, G.device_id, G.stream, G.dtype, G.ndim,
                           G.n_shots, shot_idx, shot_numel, ch.n_per_shot, t,
                           ch.locations, ch.amplitudes, ch.scale, s0, s1, s2);
  }

  int do_scatter(const DwSurveyChannel& ch, int64_t shot_idx, int64_t t) const {
    if (ch.field_idx >= 0) {
      return dw_scatter_add(G.is_cuda, G.device_id, G.stream, G.dtype,
                            G.n_shots, shot_idx, shot_numel, ch.n_per_shot, t,
                            ch.locations, ch.amplitudes, ch.scale,
                            call->state[ch.field_idx]);
    }
    int const base_s = (ch.field_idx == -2) ? 27 : 0;
    void* s0 = call->state[base_s + 3 + ax_start];
    void* s1 = (G.ndim >= 2) ? call->state[base_s + 3 + ax_start + 1] : nullptr;
    void* s2 = (G.ndim >= 3) ? call->state[base_s + 3 + ax_start + 2] : nullptr;
    return dw_scatter_add_trace(G.is_cuda, G.device_id, G.stream, G.dtype,
                                G.ndim, G.n_shots, shot_idx, shot_numel,
                                ch.n_per_shot, t, ch.locations, ch.amplitudes,
                                ch.scale, s0, s1, s2);
  }

  T* get_grad_ptr(int midx, int tid, int* per_shot) const {
    return dw_resolve_grad_ptr(
        call, cpu_gscr, midx, tid,
        G.is_cuda && is_visco && G.ar_is_1d && is_visco_ar_slot(midx),
        per_shot);
  }

  int run_fwd_stage_v(int64_t shot_idx, int do_store, int64_t step_idx) {
    if (ax_start < 0 || ax_start > 2) return -1;
    if (G.is_cuda && G.ndim == 2 && !is_born) {
      DwElasticFwdV2DParams<T> pv2{};
      pv2.syy = (const T*)call->state[4];
      pv2.sxx = (const T*)call->state[5];
      pv2.syx = (const T*)call->state[8];
      pv2.vy = (T*)call->state[1];
      pv2.vx = (T*)call->state[2];
      pv2.ms_yy = (T*)call->state[19];
      pv2.ms_yx = (T*)call->state[24];
      pv2.ms_xx = (T*)call->state[20];
      pv2.ms_xy = (T*)call->state[26];
      pv2.wst_y = (do_store && 7 < sess.n_slots && sess.slots[7].active)
                      ? (T*)dw_storage_step_ptr(&sess, 7, step_idx)
                      : nullptr;
      pv2.wst_x = (do_store && 8 < sess.n_slots && sess.slots[8].active)
                      ? (T*)dw_storage_step_ptr(&sess, 8, step_idx)
                      : nullptr;
      pv2.by = (const T*)call->model[buoy_off + 1];
      pv2.bx = (const T*)call->model[buoy_off + 2];
      pv2.ay = (const T*)call->profiles[4];
      pv2.by_p = (const T*)call->profiles[5];
      pv2.ahy = (const T*)call->profiles[6];
      pv2.bhy = (const T*)call->profiles[7];
      pv2.ax = (const T*)call->profiles[8];
      pv2.bx_p = (const T*)call->profiles[9];
      pv2.ahx = (const T*)call->profiles[10];
      pv2.bhx = (const T*)call->profiles[11];
      pv2.ny = ny;
      pv2.nx = nx;
      pv2.n_shots = G.n_shots;
      pv2.shot_numel = shot_numel;
      pv2.y0 = int_lo[1];
      pv2.y1 = int_hi[1];
      pv2.x0 = int_lo[2];
      pv2.x1 = int_hi[2];
      pv2.y1_h = ny - P;
      pv2.x1_h = nx - P;
      pv2.pml_y0 = G.pml_lo[1];
      pv2.pml_y1 = G.pml_hi[1];
      pv2.pml_x0 = G.pml_lo[2];
      pv2.pml_x1 = G.pml_hi[2];
      pv2.pml_hy0 = pml_h_lo[1];
      pv2.pml_hy1 = pml_h_hi[1];
      pv2.pml_hx0 = pml_h_lo[2];
      pv2.pml_hx1 = pml_h_hi[2];
      pv2.dt = (T)G.dt;
      pv2.slab = slab;
      pv2.rdy = (T)G.rd[1];
      pv2.rdx = (T)G.rd[2];
      pv2.is_mpml = G.is_mpml;
      pv2.by_batched =
          (int32_t)((call->model_batched_mask >> (buoy_off + 1)) & 1u);
      pv2.bx_batched =
          (int32_t)((call->model_batched_mask >> (buoy_off + 2)) & 1u);
      unsigned const bx = 32u;
      unsigned const by = (sizeof(T) == 8) ? 4u : 8u;
      unsigned gx = 0u, gy = 0u, gz = 0u;
      dw_compute_gpu_grid(2, 1, pv2.y1 - pv2.y0, pv2.x1 - pv2.x0, G.n_shots, bx,
                          by, 1u, &gx, &gy, &gz);
      return dw_cuda_launch_fn_1(fn_fwd_v_2d, "dw_elastic_fwd_v_2d", gx, gy, gz,
                                 bx, by, 1u, G.stream, &pv2);
    }
    if (G.is_cuda && G.ndim == 3 && !is_born) {
      DwElasticFwdV3DParams<T> pv3{};
      for (int a = 0; a < 3; ++a) {
        pv3.s_n[a] = (const T*)call->state[3 + a];
        pv3.s_sh[a] = (const T*)call->state[6 + a];
        pv3.v[a] = (T*)call->state[a];
        pv3.ms_n[a] = (T*)call->state[18 + a];
        int const stor_w = 6 + a;
        pv3.wst[a] =
            (do_store && stor_w < sess.n_slots && sess.slots[stor_w].active)
                ? (T*)dw_storage_step_ptr(&sess, stor_w, step_idx)
                : nullptr;
        pv3.buoy[a] = (const T*)call->model[buoy_off + a];
        if ((call->model_batched_mask >> (buoy_off + a)) & 1u)
          pv3.b_batched_mask |= (1u << a);
        pv3.a[a] = (const T*)call->profiles[4LL * a + 0];
        pv3.b[a] = (const T*)call->profiles[4LL * a + 1];
        pv3.ah[a] = (const T*)call->profiles[4LL * a + 2];
        pv3.bh[a] = (const T*)call->profiles[4LL * a + 3];
        pv3.pml_lo[a] = G.pml_lo[a];
        pv3.pml_hi[a] = G.pml_hi[a];
        pv3.pml_h_lo[a] = pml_h_lo[a];
        pv3.pml_h_hi[a] = pml_h_hi[a];
        pv3.rd[a] = (T)G.rd[a];
      }
      pv3.ms_sh[0] = (T*)call->state[21];
      pv3.ms_sh[1] = (T*)call->state[22];
      pv3.ms_sh[2] = (T*)call->state[23];
      pv3.ms_sh[3] = (T*)call->state[24];
      pv3.ms_sh[4] = (T*)call->state[25];
      pv3.ms_sh[5] = (T*)call->state[26];
      pv3.nz = nz;
      pv3.ny = ny;
      pv3.nx = nx;
      pv3.n_shots = G.n_shots;
      pv3.shot_numel = shot_numel;
      pv3.z0 = int_lo[0];
      pv3.z1 = int_hi[0];
      pv3.y0 = int_lo[1];
      pv3.y1 = int_hi[1];
      pv3.x0 = int_lo[2];
      pv3.x1 = int_hi[2];
      pv3.z1_h = nz - P;
      pv3.y1_h = ny - P;
      pv3.x1_h = nx - P;
      pv3.dt = (T)G.dt;
      pv3.slab = slab;
      pv3.is_mpml = G.is_mpml;
      unsigned const bx = 32u, by = 4u;
      unsigned const bz = (sizeof(T) == 8) ? 1u : 2u;
      unsigned gx = 0u, gy = 0u, gz = 0u;
      dw_compute_gpu_grid(3, pv3.z1 - pv3.z0, pv3.y1 - pv3.y0, pv3.x1 - pv3.x0,
                          G.n_shots, bx, by, bz, &gx, &gy, &gz);
      return dw_cuda_launch_fn_1(fn_fwd_v_3d, "dw_elastic_fwd_v_3d", gx, gy, gz,
                                 bx, by, bz, G.stream, &pv3);
    }

    int rc = 0;
    for (int ax = ax_start; ax < 3; ++ax) {
      int n_sh = 0, o[2] = {0, 0}, st_s[2] = {0, 0}, st_ms[2] = {0, 0},
          w_s[2] = {0, 0};
      vel_shear_info(G.ndim, ax, &n_sh, o, st_s, st_ms, w_s);
      int const stor_w = 6 + ax;
      T* wst = (do_store && stor_w < sess.n_slots && sess.slots[stor_w].active)
                   ? (T*)dw_storage_step_ptr(&sess, stor_w, step_idx)
                   : nullptr;
      DwElasticFwdVParams<T> pv{};
      pv.s_n = (const T*)call->state[3 + ax];
      pv.s_s0 = (n_sh >= 1) ? (const T*)call->state[st_s[0]] : nullptr;
      pv.s_s1 = (n_sh >= 2) ? (const T*)call->state[st_s[1]] : nullptr;
      pv.v = (T*)call->state[ax];
      pv.ms_n = (T*)call->state[18 + ax];
      pv.ms_s0 = (n_sh >= 1) ? (T*)call->state[st_ms[0]] : nullptr;
      pv.ms_s1 = (n_sh >= 2) ? (T*)call->state[st_ms[1]] : nullptr;
      pv.w_store = wst;
      pv.w_bg_out =
          (is_born && 6 + ax < call->n_work) ? (T*)call->work[6 + ax] : nullptr;
      pv.w_bg_in = nullptr;
      pv.buoy = (const T*)call->model[buoy_off + ax];
      pv.dbuoy = nullptr;
      pv.ah_ax = (const T*)call->profiles[4LL * ax + 2];
      pv.bh_ax = (const T*)call->profiles[4LL * ax + 3];
      pv.a_o0 =
          (n_sh >= 1) ? (const T*)call->profiles[4LL * o[0] + 0] : nullptr;
      pv.b_o0 =
          (n_sh >= 1) ? (const T*)call->profiles[4LL * o[0] + 1] : nullptr;
      pv.a_o1 =
          (n_sh >= 2) ? (const T*)call->profiles[4LL * o[1] + 0] : nullptr;
      pv.b_o1 =
          (n_sh >= 2) ? (const T*)call->profiles[4LL * o[1] + 1] : nullptr;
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
      for (int a = 0; a < 3; ++a) {
        pv.pml_lo[a] = G.pml_lo[a];
        pv.pml_hi[a] = G.pml_hi[a];
        pv.pml_h_lo[a] = pml_h_lo[a];
        pv.pml_h_hi[a] = pml_h_hi[a];
      }
      pv.dt = (T)G.dt;
      pv.slab = slab;
      pv.rd_ax = (T)G.rd[ax];
      pv.rd_o0 = (n_sh >= 1) ? (T)G.rd[o[0]] : T(0);
      pv.rd_o1 = (n_sh >= 2) ? (T)G.rd[o[1]] : T(0);
      pv.ndim = G.ndim;
      pv.axis = ax;
      pv.o0 = o[0];
      pv.o1 = o[1];
      pv.n_sh = n_sh;
      pv.is_mpml = G.is_mpml;
      pv.b_batched =
          (int32_t)((call->model_batched_mask >> (buoy_off + ax)) & 1u);
      pv.db_batched = 0;
      rc = launch_elastic_fwd_v(call, &pv, shot_idx);
      if (rc != 0) return rc;

      if (is_born) {
        int const sc_stor_w = 9 + 6 + ax;
        DwElasticFwdVParams<T> pv_sc = pv;
        pv_sc.s_n = (const T*)call->state[27 + 3 + ax];
        pv_sc.s_s0 =
            (n_sh >= 1) ? (const T*)call->state[27 + st_s[0]] : nullptr;
        pv_sc.s_s1 =
            (n_sh >= 2) ? (const T*)call->state[27 + st_s[1]] : nullptr;
        pv_sc.v = (T*)call->state[27 + ax];
        pv_sc.ms_n = (T*)call->state[27 + 18 + ax];
        pv_sc.ms_s0 = (n_sh >= 1) ? (T*)call->state[27 + st_ms[0]] : nullptr;
        pv_sc.ms_s1 = (n_sh >= 2) ? (T*)call->state[27 + st_ms[1]] : nullptr;
        pv_sc.w_store =
            (do_store && sc_stor_w < sess.n_slots &&
             sess.slots[sc_stor_w].active)
                ? (T*)dw_storage_step_ptr(&sess, sc_stor_w, step_idx)
                : nullptr;
        pv_sc.w_bg_out = nullptr;
        pv_sc.w_bg_in = (const T*)call->work[6 + ax];
        pv_sc.dbuoy = (const T*)call->model[8 + 5 + ax];
        pv_sc.db_batched =
            (int32_t)((call->model_batched_mask >> (8 + 5 + ax)) & 1u);
        rc = launch_elastic_fwd_v(call, &pv_sc, shot_idx);
        if (rc != 0) return rc;
      }
    }
    return 0;
  }

  int run_fwd_stage_s(int64_t shot_idx, int do_store, int64_t step_idx,
                      T* mv_collar_fwd) {
    if (p_start < 0 || p_start > 3) return -1;
    if (G.is_cuda && G.ndim == 2 && !is_born && !is_visco && !is_pm) {
      DwElasticFwdS2DParams<T> ps2{};
      ps2.vy = (const T*)call->state[1];
      ps2.vx = (const T*)call->state[2];
      ps2.syy = (T*)call->state[4];
      ps2.sxx = (T*)call->state[5];
      ps2.syx = (T*)call->state[8];
      ps2.mv_yy = (T*)call->state[10];
      ps2.mv_xx = (T*)call->state[11];
      ps2.mv_yx = (T*)call->state[15];
      ps2.mv_xy = (T*)call->state[17];
      ps2.st_y = (do_store && 1 < sess.n_slots && sess.slots[1].active)
                     ? (T*)dw_storage_step_ptr(&sess, 1, step_idx)
                     : nullptr;
      ps2.st_x = (do_store && 2 < sess.n_slots && sess.slots[2].active)
                     ? (T*)dw_storage_step_ptr(&sess, 2, step_idx)
                     : nullptr;
      ps2.st_yx = (do_store && 5 < sess.n_slots && sess.slots[5].active)
                      ? (T*)dw_storage_step_ptr(&sess, 5, step_idx)
                      : nullptr;
      int const mu_idx = shear_off + 2;
      if (!is_vti) {
        ps2.m0 = (const T*)call->model[0];
        ps2.m1 = (const T*)call->model[1];
        ps2.m2 = nullptr;
        ps2.mu_s = (const T*)call->model[mu_idx];
        ps2.m_batched_mask =
            (uint32_t)(((call->model_batched_mask >> 0) & 1u) |
                       (((call->model_batched_mask >> 1) & 1u) << 1) |
                       (((call->model_batched_mask >> mu_idx) & 1u) << 3));
      } else {
        ps2.m0 = (const T*)call->model[0];
        ps2.m1 = (const T*)call->model[2];
        ps2.m2 = (const T*)call->model[3];
        ps2.mu_s = (const T*)call->model[mu_idx];
        ps2.m_batched_mask =
            (uint32_t)(((call->model_batched_mask >> 0) & 1u) |
                       (((call->model_batched_mask >> 2) & 1u) << 1) |
                       (((call->model_batched_mask >> 3) & 1u) << 2) |
                       (((call->model_batched_mask >> mu_idx) & 1u) << 3));
      }
      ps2.ay = (const T*)call->profiles[4];
      ps2.by = (const T*)call->profiles[5];
      ps2.ahy = (const T*)call->profiles[6];
      ps2.bhy = (const T*)call->profiles[7];
      ps2.ax = (const T*)call->profiles[8];
      ps2.bx = (const T*)call->profiles[9];
      ps2.ahx = (const T*)call->profiles[10];
      ps2.bhx = (const T*)call->profiles[11];
      ps2.ny = ny;
      ps2.nx = nx;
      ps2.n_shots = G.n_shots;
      ps2.shot_numel = shot_numel;
      ps2.y0 = int_lo[1];
      ps2.y1 = int_hi[1];
      ps2.x0 = int_lo[2];
      ps2.x1 = int_hi[2];
      ps2.y1_h = ny - P;
      ps2.x1_h = nx - P;
      ps2.pml_y0 = G.pml_lo[1];
      ps2.pml_y1 = G.pml_hi[1];
      ps2.pml_x0 = G.pml_lo[2];
      ps2.pml_x1 = G.pml_hi[2];
      ps2.pml_hy0 = pml_h_lo[1];
      ps2.pml_hy1 = pml_h_hi[1];
      ps2.pml_hx0 = pml_h_lo[2];
      ps2.pml_hx1 = pml_h_hi[2];
      ps2.dt = (T)G.dt;
      ps2.slab = slab;
      ps2.rdy = (T)G.rd[1];
      ps2.rdx = (T)G.rd[2];
      ps2.is_vti = is_vti ? 1 : 0;
      ps2.is_mpml = G.is_mpml;
      unsigned const by2 = (sizeof(T) == 8) ? 4u : 8u;
      unsigned gx = 0u, gy = 0u, gz = 0u;
      dw_compute_gpu_grid(2, 1, ps2.y1 - ps2.y0, ps2.x1 - ps2.x0, G.n_shots,
                          32u, by2, 1u, &gx, &gy, &gz);
      return dw_cuda_launch_fn_1(fn_fwd_s_2d, "dw_elastic_fwd_s_2d", gx, gy, gz,
                                 32u, by2, 1u, G.stream, &ps2);
    }
    if (G.is_cuda && G.ndim == 3 && !is_born && !is_visco && !is_pm) {
      DwElasticFwdS3DParams<T> ps3{};
      for (int a = 0; a < 3; ++a) {
        ps3.v[a] = (const T*)call->state[a];
        ps3.s_n[a] = (T*)call->state[3 + a];
        ps3.s_sh[a] = (T*)call->state[6 + a];
        ps3.mv_n[a] = (T*)call->state[9 + a];
        ps3.st_n[a] = (!use_v_carrier && do_store && a < sess.n_slots &&
                       sess.slots[a].active)
                          ? (T*)dw_storage_step_ptr(&sess, a, step_idx)
                          : nullptr;
        ps3.st_sh[a] = (!use_v_carrier && do_store && (3 + a) < sess.n_slots &&
                        sess.slots[3 + a].active)
                           ? (T*)dw_storage_step_ptr(&sess, 3 + a, step_idx)
                           : nullptr;
        ps3.a[a] = (const T*)call->profiles[4LL * a + 0];
        ps3.b[a] = (const T*)call->profiles[4LL * a + 1];
        ps3.ah[a] = (const T*)call->profiles[4LL * a + 2];
        ps3.bh[a] = (const T*)call->profiles[4LL * a + 3];
        ps3.pml_lo[a] = G.pml_lo[a];
        ps3.pml_hi[a] = G.pml_hi[a];
        ps3.pml_h_lo[a] = pml_h_lo[a];
        ps3.pml_h_hi[a] = pml_h_hi[a];
        ps3.rd[a] = (T)G.rd[a];
      }
      ps3.mv_collar = mv_collar_fwd;
      ps3.collar = v_collar;
      ps3.mv_sh[0] = (T*)call->state[12];
      ps3.mv_sh[1] = (T*)call->state[14];
      ps3.mv_sh[2] = (T*)call->state[13];
      ps3.mv_sh[3] = (T*)call->state[16];
      ps3.mv_sh[4] = (T*)call->state[15];
      ps3.mv_sh[5] = (T*)call->state[17];
      int const n_nm = is_vti ? 4 : 2;
      for (int m = 0; m < n_nm; ++m) {
        ps3.m_n[m] = (const T*)call->model[m];
        if ((call->model_batched_mask >> m) & 1u)
          ps3.m_batched_mask |= (1u << m);
      }
      for (int p = 0; p < 3; ++p) {
        ps3.m_sh[p] = (const T*)call->model[shear_off + p];
        if ((call->model_batched_mask >> (shear_off + p)) & 1u)
          ps3.m_batched_mask |= (1u << (4 + p));
      }
      ps3.nz = nz;
      ps3.ny = ny;
      ps3.nx = nx;
      ps3.n_shots = G.n_shots;
      ps3.shot_numel = shot_numel;
      ps3.z0 = int_lo[0];
      ps3.z1 = int_hi[0];
      ps3.y0 = int_lo[1];
      ps3.y1 = int_hi[1];
      ps3.x0 = int_lo[2];
      ps3.x1 = int_hi[2];
      ps3.z1_h = nz - P;
      ps3.y1_h = ny - P;
      ps3.x1_h = nx - P;
      ps3.dt = (T)G.dt;
      ps3.slab = slab;
      ps3.is_vti = is_vti ? 1 : 0;
      ps3.is_mpml = G.is_mpml;
      unsigned const bx = 32u, by = 4u;
      unsigned const bz = (sizeof(T) == 8) ? 1u : 2u;
      unsigned gx = 0u, gy = 0u, gz = 0u;
      dw_compute_gpu_grid(3, ps3.z1 - ps3.z0, ps3.y1 - ps3.y0, ps3.x1 - ps3.x0,
                          G.n_shots, bx, by, bz, &gx, &gy, &gz);
      return dw_cuda_launch_fn_1(fn_fwd_s_3d, "dw_elastic_fwd_s_3d", gx, gy, gz,
                                 bx, by, bz, G.stream, &ps3);
    }

    int rc = 0;
    {
      DwElasticFwdNormParams<T> pn{};
      for (int a = 0; a < 3; ++a) {
        pn.v[a] = (const T*)call->state[a];
        pn.s[a] = (T*)call->state[3 + a];
        pn.mv[a] = (T*)call->state[9 + a];
        pn.st[a] = (!use_v_carrier && do_store && a < sess.n_slots &&
                    sess.slots[a].active)
                       ? (T*)dw_storage_step_ptr(&sess, a, step_idx)
                       : nullptr;
        pn.e_bg_out[a] =
            (is_born && a < call->n_work) ? (T*)call->work[a] : nullptr;
        pn.a[a] = (const T*)call->profiles[4LL * a + 0];
        pn.b[a] = (const T*)call->profiles[4LL * a + 1];
        pn.pml_lo[a] = G.pml_lo[a];
        pn.pml_hi[a] = G.pml_hi[a];
        pn.rd[a] = (T)G.rd[a];
      }
      pn.mv_collar = mv_collar_fwd;
      pn.collar = v_collar;
      int const n_norm_m = is_pm ? 9 : (is_visco ? 6 : (is_vti ? 4 : 2));
      for (int m = 0; m < n_norm_m; ++m) pn.m[m] = (const T*)call->model[m];
      pn.m_batched_mask =
          (uint32_t)(call->model_batched_mask & ((1u << n_norm_m) - 1u));
      pn.nz = nz;
      pn.ny = ny;
      pn.nx = nx;
      pn.n_shots = G.n_shots;
      pn.shot_numel = shot_numel;
      pn.z0 = int_lo[0];
      pn.z1 = int_hi[0];
      pn.y0 = int_lo[1];
      pn.y1 = int_hi[1];
      pn.x0 = int_lo[2];
      pn.x1 = int_hi[2];
      pn.dt = (T)G.dt;
      pn.slab = slab;
      pn.ndim = G.ndim;
      pn.rheo_kind = is_pm ? 2 : (is_vti ? 3 : (is_visco ? 4 : 0));
      pn.is_mpml = G.is_mpml;
      pn.n_mech = G.n_mech;
      pn.ar_is_1d = G.ar_is_1d;
      pn.store_e = (pn.st[0] || pn.st[1] || pn.st[2]) ? 1 : 0;
      if (is_visco) {
        pn.r_k = r_group_ptr(0);
        pn.r_d1 = r_group_ptr(1);
        pn.r_d2 = r_group_ptr(2);
        if (do_store) {
          for (int l = 0; l < G.n_mech && l < DW_MAX_MECH_C; ++l) {
            int const s_k = 9 + l;
            int const s_1 = 9 + G.n_mech + l;
            int const s_2 = 9 + 2 * G.n_mech + l;
            if (s_k < sess.n_slots && sess.slots[s_k].active) {
              pn.r_st_k[l] = (T*)dw_storage_step_ptr(&sess, s_k, step_idx);
              pn.store_r = 1;
            }
            if (s_1 < sess.n_slots && sess.slots[s_1].active) {
              pn.r_st_d1[l] = (T*)dw_storage_step_ptr(&sess, s_1, step_idx);
              pn.store_r = 1;
            }
            if (s_2 < sess.n_slots && sess.slots[s_2].active) {
              pn.r_st_d2[l] = (T*)dw_storage_step_ptr(&sess, s_2, step_idx);
              pn.store_r = 1;
            }
          }
        }
      }
      rc = launch_elastic_fwd_norm(call, &pn, shot_idx);
      if (rc != 0) return rc;

      if (is_born) {
        DwElasticFwdNormParams<T> pn_sc = pn;
        for (int a = 0; a < 3; ++a) {
          pn_sc.v[a] = (const T*)call->state[27 + a];
          pn_sc.s[a] = (T*)call->state[27 + 3 + a];
          pn_sc.mv[a] = (T*)call->state[27 + 9 + a];
          int const sidx = 9 + a;
          pn_sc.st[a] =
              (do_store && sidx < sess.n_slots && sess.slots[sidx].active)
                  ? (T*)dw_storage_step_ptr(&sess, sidx, step_idx)
                  : nullptr;
          pn_sc.e_bg_out[a] = nullptr;
          pn_sc.e_bg_in[a] = (const T*)call->work[a];
        }
        pn_sc.m[2] = (const T*)call->model[8 + 0];
        pn_sc.m[3] = (const T*)call->model[8 + 1];
        pn_sc.m_batched_mask =
            (uint32_t)((call->model_batched_mask & 3u) |
                       (((call->model_batched_mask >> 8) & 3u) << 2));
        pn_sc.rheo_kind = 1;
        pn_sc.store_e = (pn_sc.st[0] || pn_sc.st[1] || pn_sc.st[2]) ? 1 : 0;
        rc = launch_elastic_fwd_norm(call, &pn_sc, shot_idx);
        if (rc != 0) return rc;
      }
    }

    int const p0 = p_start;
    if (p0 < 0 || p0 > 3) return -1;
    for (int p = p0; p < 3; ++p) {
      int const d1 = kPairs[p].d1, d2 = kPairs[p].d2;
      if (d1 < 0 || d1 > 2 || d2 < 0 || d2 > 2) return -1;
      int const stor_s = 3 + p;
      DwElasticFwdShearParams<T> ps{};
      ps.v1 = (const T*)call->state[d1];
      ps.v2 = (const T*)call->state[d2];
      ps.s = (T*)call->state[kPairs[p].st_s];
      ps.mv12 = (T*)call->state[kPairs[p].mv12];
      ps.mv21 = (T*)call->state[kPairs[p].mv21];
      ps.st = (!use_v_carrier && do_store && stor_s < sess.n_slots &&
               sess.slots[stor_s].active)
                  ? (T*)dw_storage_step_ptr(&sess, stor_s, step_idx)
                  : nullptr;
      ps.mv_collar = mv_collar_fwd;
      ps.collar = v_collar;
      ps.sh_id12 = 2 * p;
      ps.sh_id21 = 2 * p + 1;
      ps.s_bg_out =
          (is_born && 3 + p < call->n_work) ? (T*)call->work[3 + p] : nullptr;
      ps.s_bg_in = nullptr;
      if (is_visco) {
        int const mb_idx = shear_off + 3 * p;
        ps.m[0] = (const T*)call->model[mb_idx];
        ps.m[1] = (const T*)call->model[mb_idx + 1];
        ps.m[2] = (const T*)call->model[mb_idx + 2];
        ps.m_batched_mask =
            (uint32_t)((call->model_batched_mask >> mb_idx) & 7u);
        int const rgrp = shear_r_grp(p);
        ps.r_p = r_group_ptr(rgrp);
        if (do_store) {
          for (int l = 0; l < G.n_mech && l < DW_MAX_MECH_C; ++l) {
            int const sidx = 9 + rgrp * G.n_mech + l;
            if (sidx < sess.n_slots && sess.slots[sidx].active) {
              ps.r_st[l] = (T*)dw_storage_step_ptr(&sess, sidx, step_idx);
              ps.store_r = 1;
            }
          }
        }
        ps.rheo_kind = 2;
      } else {
        int const midx = shear_off + p;
        ps.m[0] = (const T*)call->model[midx];
        ps.m_batched_mask = (uint32_t)((call->model_batched_mask >> midx) & 1u);
        ps.rheo_kind = 0;
      }
      ps.ah1 = (const T*)call->profiles[4LL * d1 + 2];
      ps.bh1 = (const T*)call->profiles[4LL * d1 + 3];
      ps.ah2 = (const T*)call->profiles[4LL * d2 + 2];
      ps.bh2 = (const T*)call->profiles[4LL * d2 + 3];
      ps.nz = nz;
      ps.ny = ny;
      ps.nx = nx;
      ps.n_shots = G.n_shots;
      ps.shot_numel = shot_numel;
      ps.z0 = int_lo[0];
      ps.z1 = (d1 == 0 || d2 == 0) ? (nz - P) : int_hi[0];
      ps.y0 = int_lo[1];
      ps.y1 = (d1 == 1 || d2 == 1) ? (ny - P) : int_hi[1];
      ps.x0 = int_lo[2];
      ps.x1 = (d1 == 2 || d2 == 2) ? (nx - P) : int_hi[2];
      for (int a = 0; a < 3; ++a) {
        ps.pml_lo[a] = G.pml_lo[a];
        ps.pml_hi[a] = G.pml_hi[a];
        ps.pml_h_lo[a] = pml_h_lo[a];
        ps.pml_h_hi[a] = pml_h_hi[a];
      }
      ps.dt = (T)G.dt;
      ps.slab = slab;
      ps.rd1 = (T)G.rd[d1];
      ps.rd2 = (T)G.rd[d2];
      ps.ndim = G.ndim;
      ps.d1 = d1;
      ps.d2 = d2;
      ps.is_mpml = G.is_mpml;
      ps.n_mech = G.n_mech;
      ps.ar_is_1d = G.ar_is_1d;
      ps.store_s = (ps.st != nullptr) ? 1 : 0;
      rc = launch_elastic_fwd_shear(call, &ps, shot_idx);
      if (rc != 0) return rc;

      if (is_born) {
        int const sc_stor_s = 9 + 3 + p;
        DwElasticFwdShearParams<T> ps_sc = ps;
        ps_sc.v1 = (const T*)call->state[27 + d1];
        ps_sc.v2 = (const T*)call->state[27 + d2];
        ps_sc.s = (T*)call->state[27 + kPairs[p].st_s];
        ps_sc.mv12 = (T*)call->state[27 + kPairs[p].mv12];
        ps_sc.mv21 = (T*)call->state[27 + kPairs[p].mv21];
        ps_sc.st = (do_store && sc_stor_s < sess.n_slots &&
                    sess.slots[sc_stor_s].active)
                       ? (T*)dw_storage_step_ptr(&sess, sc_stor_s, step_idx)
                       : nullptr;
        ps_sc.s_bg_out = nullptr;
        ps_sc.s_bg_in = (const T*)call->work[3 + p];
        ps_sc.m[1] = (const T*)call->model[8 + 2 + p];
        ps_sc.m_batched_mask =
            (uint32_t)(((call->model_batched_mask >> (2 + p)) & 1u) |
                       (((call->model_batched_mask >> (8 + 2 + p)) & 1u) << 1));
        ps_sc.rheo_kind = 1;
        ps_sc.store_s = (ps_sc.st != nullptr) ? 1 : 0;
        rc = launch_elastic_fwd_shear(call, &ps_sc, shot_idx);
        if (rc != 0) return rc;
      }
    }
    return 0;
  }

  int run_fwd_step(int64_t shot_idx, int64_t k) {
    int rc = 0;
    int64_t const t = G.start_t + k;
    int const do_store = ((t % G.step_ratio) == 0);
    int64_t const step_idx = t / G.step_ratio;
    if (do_store) {
      rc = dw_storage_begin_save_step(&sess, step_idx, G.stream);
      if (rc != 0) return rc;
    }

    /* 1. Refill stress guard rings */
    rc = apply_s_bc(0, shot_idx, 0);
    if (rc != 0) return rc;
    if (is_born) {
      rc = apply_s_bc(27, shot_idx, 0);
      if (rc != 0) return rc;
    }

    /* 2. Record receivers */
    for (int r = 0; r < call->n_receivers; ++r) {
      rc = do_gather(call->receivers[r], shot_idx, t);
      if (rc != 0) return rc;
    }

    /* 3. Stage V: update velocities */
    rc = run_fwd_stage_v(shot_idx, do_store, step_idx);
    if (rc != 0) return rc;

    /* 4. Inject velocity sources (stage_slot == 0) */
    for (int s = 0; s < call->n_sources; ++s) {
      if (call->sources[s].stage_slot != 0) continue;
      rc = do_scatter(call->sources[s], shot_idx, t);
      if (rc != 0) return rc;
    }

    /* 5. Refill velocity guard rings */
    rc = apply_v_bc(0, shot_idx, 0);
    if (rc != 0) return rc;
    if (is_born) {
      rc = apply_v_bc(27, shot_idx, 0);
      if (rc != 0) return rc;
    }

    if (use_v_carrier && do_store) {
      for (int a = 0; a < 3; ++a) {
        if (a < sess.n_slots && sess.slots[a].active) {
          T* v_dst = (T*)dw_storage_step_ptr(&sess, a, step_idx);
          if (v_dst) {
            if (G.is_cuda) {
              rc = dw_cuda_memcpy_dtod_async(
                  v_dst, call->state[a],
                  (size_t)(G.n_shots * shot_numel) * sizeof(T), G.stream);
              if (rc != 0) return rc;
            } else {
              memcpy(v_dst + shot_idx * shot_numel,
                     (const T*)call->state[a] + shot_idx * shot_numel,
                     (size_t)shot_numel * sizeof(T));
            }
          }
        }
      }
    }

    T* mv_collar_fwd = (use_v_carrier && do_store && v_collar.shot_numel > 0 &&
                        3 < sess.n_slots && sess.slots[3].active)
                           ? (T*)dw_storage_step_ptr(&sess, 3, step_idx)
                           : nullptr;

    /* 6. Stage S */
    rc = run_fwd_stage_s(shot_idx, do_store, step_idx, mv_collar_fwd);
    if (rc != 0) return rc;

    /* 7. Inject stress / pressure-trace sources (stage_slot == 1) */
    for (int s = 0; s < call->n_sources; ++s) {
      if (call->sources[s].stage_slot != 1) continue;
      rc = do_scatter(call->sources[s], shot_idx, t);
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
    if (ax_start < 0 || ax_start > 2 || p_start < 0 || p_start > 3) return -1;
    int rc = 0;
    bool const is2d = (G.ndim == 2);
    unsigned const by = is2d ? ((sizeof(T) == 8) ? 4u : 8u) : 4u;
    unsigned const bz = is2d ? 1u : ((sizeof(T) == 8) ? 1u : 2u);
    unsigned gx = 0u, gy = 0u, gz = 0u;
    dw_compute_gpu_grid(G.ndim, int_hi[0] - int_lo[0], int_hi[1] - int_lo[1],
                        int_hi[2] - int_lo[2], G.n_shots, 32u, by, bz, &gx, &gy,
                        &gz);

    DwElasticBwdV3DFusedParams<T> bv3{};
    for (int a = ax_start; a < 3; ++a) {
      bv3.s_n[a] = (const T*)call->state[3 + a];
      bv3.q_n[a] = (T*)call->work[a];
      bv3.v_adj[a] = (T*)call->state[a];
      bv3.mv_n[a] = (T*)call->state[9 + a];
      bv3.st_n[a] = (!use_v_carrier && do_grad && a < sess.n_slots &&
                     sess.slots[a].active)
                        ? (const T*)dw_storage_step_ptr(&sess, a, step_idx)
                        : nullptr;
      bv3.a[a] = (const T*)call->profiles[4LL * a + 0];
      bv3.b[a] = (const T*)call->profiles[4LL * a + 1];
      bv3.ah[a] = (const T*)call->profiles[4LL * a + 2];
      bv3.bh[a] = (const T*)call->profiles[4LL * a + 3];
      bv3.pml_lo[a] = G.pml_lo[a];
      bv3.pml_hi[a] = G.pml_hi[a];
      bv3.pml_h_lo[a] = pml_h_lo[a];
      bv3.pml_h_hi[a] = pml_h_hi[a];
      bv3.rd[a] = (T)G.rd[a];
    }
    for (int p = p_start; p < 3; ++p) {
      bv3.s_sh[p] = (const T*)call->state[6 + p];
      bv3.q_sh[p] = (T*)call->work[kPairs[p].w12];
      bv3.st_sh[p] = (!use_v_carrier && do_grad && (3 + p) < sess.n_slots &&
                      sess.slots[3 + p].active)
                         ? (const T*)dw_storage_step_ptr(&sess, 3 + p, step_idx)
                         : nullptr;
    }
    bv3.mv_sh[0] = (T*)call->state[12];
    bv3.mv_sh[1] = (T*)call->state[14];
    bv3.mv_sh[2] = (T*)call->state[13];
    bv3.mv_sh[3] = (T*)call->state[16];
    bv3.mv_sh[4] = (T*)call->state[15];
    bv3.mv_sh[5] = (T*)call->state[17];
    bv3.nz = nz;
    bv3.ny = ny;
    bv3.nx = nx;
    bv3.n_shots = G.n_shots;
    bv3.shot_numel = shot_numel;
    bv3.z0 = int_lo[0];
    bv3.z1 = int_hi[0];
    bv3.y0 = int_lo[1];
    bv3.y1 = int_hi[1];
    bv3.x0 = int_lo[2];
    bv3.x1 = int_hi[2];
    bv3.z1_h = (G.ndim >= 3) ? (nz - P) : 1;
    bv3.y1_h = ny - P;
    bv3.x1_h = nx - P;
    bv3.dt = (T)G.dt;
    bv3.slab = slab;
    bv3.sr = (T)G.step_ratio;
    bv3.is_vti = is_vti ? 1 : 0;
    bv3.is_mpml = G.is_mpml;
    if (is_visco) {
      DwElasticBwdPrepS3DViscoParams<T> vp{};
      for (int a = 0; a < 3; ++a) {
        vp.s_n[a] = (const T*)call->state[3 + a];
        vp.s_sh[a] = (const T*)call->state[6 + a];
        vp.q_n[a] = (T*)call->work[a];
        vp.q_sh[a] = (T*)call->work[kPairs[a].w12];
        vp.mv_n[a] = (T*)call->state[9 + a];
        vp.st_n[a] = (!use_v_carrier && do_grad && a < sess.n_slots &&
                      sess.slots[a].active)
                         ? (const T*)dw_storage_step_ptr(&sess, a, step_idx)
                         : nullptr;
        vp.st_sh[a] =
            (!use_v_carrier && do_grad && (3 + a) < sess.n_slots &&
             sess.slots[3 + a].active)
                ? (const T*)dw_storage_step_ptr(&sess, 3 + a, step_idx)
                : nullptr;
        vp.a[a] = (const T*)call->profiles[4LL * a + 0];
        vp.b[a] = (const T*)call->profiles[4LL * a + 1];
        vp.pml_lo[a] = G.pml_lo[a];
        vp.pml_hi[a] = G.pml_hi[a];
        vp.rd[a] = (T)G.rd[a];
      }
      for (int m = 0; m < 6; ++m) {
        vp.m_n[m] = (const T*)call->model[m];
        int ps = 0;
        vp.gm_n[m] = get_grad_ptr(m, tid, &ps);
        if ((call->model_batched_mask >> m) & 1u)
          vp.m_batched_mask |= (1u << m);
        if (do_grad && ((call->model_grad_mask >> m) & 1u) && vp.gm_n[m])
          vp.gm_active_mask |= (1u << m);
        if (ps) vp.gm_per_shot_mask |= (1u << m);
      }
      for (int m = 0; m < 9; ++m) {
        int const midx = 6 + m;
        vp.m_sh[m] = (const T*)call->model[midx];
        int ps = 0;
        vp.gm_sh[m] = get_grad_ptr(midx, tid, &ps);
        if ((call->model_batched_mask >> midx) & 1u)
          vp.m_batched_mask |= (1u << midx);
        if (do_grad && ((call->model_grad_mask >> midx) & 1u) && vp.gm_sh[m])
          vp.gm_active_mask |= (1u << midx);
        if (ps) vp.gm_per_shot_mask |= (1u << midx);
      }
      for (int grp = 0; grp < 6; ++grp) {
        vp.r_grp[grp] = r_group_ptr(grp);
        if (do_grad) {
          for (int l = 0; l < G.n_mech && l < DW_MAX_MECH_C; ++l) {
            int const sidx = 9 + grp * G.n_mech + l;
            if (sidx < sess.n_slots && sess.slots[sidx].active)
              vp.r_st[grp][l] =
                  (const T*)dw_storage_step_ptr(&sess, sidx, step_idx);
          }
        }
      }
      vp.nz = nz;
      vp.ny = ny;
      vp.nx = nx;
      vp.n_shots = G.n_shots;
      vp.shot_numel = shot_numel;
      vp.z0 = int_lo[0];
      vp.z1 = int_hi[0];
      vp.y0 = int_lo[1];
      vp.y1 = int_hi[1];
      vp.x0 = int_lo[2];
      vp.x1 = int_hi[2];
      vp.z1_h = nz - P;
      vp.y1_h = ny - P;
      vp.x1_h = nx - P;
      vp.dt = (T)G.dt;
      vp.slab = slab;
      vp.sr = (T)G.step_ratio;
      vp.is_mpml = G.is_mpml;
      vp.n_mech = G.n_mech;
      vp.ar_is_1d = G.ar_is_1d;
      unsigned gx_v = 0u, gy_v = 0u, gz_v = 0u;
      dw_compute_gpu_grid(3, vp.z1 - vp.z0, vp.y1 - vp.y0, vp.x1 - vp.x0,
                          G.n_shots, 32u, 4u, 1u, &gx_v, &gy_v, &gz_v);
      rc = dw_cuda_launch_fn_1(fn_bwd_prep_s_visco,
                               "dw_elastic_bwd_prep_s_3d_visco", gx_v, gy_v,
                               gz_v, 32u, 4u, 1u, G.stream, &vp);
    } else {
      for (int p = p_start; p < 3; ++p) {
        int const midx = shear_off + p;
        bv3.m_sh[p] = (const T*)call->model[midx];
        int ps = 0;
        bv3.gm_sh[p] = get_grad_ptr(midx, tid, &ps);
        if ((call->model_batched_mask >> midx) & 1u)
          bv3.m_batched_mask |= (1u << (4 + p));
        if (do_grad && ((call->model_grad_mask >> midx) & 1u) && bv3.gm_sh[p])
          bv3.gm_active_mask |= (1u << (4 + p));
        if (ps) bv3.gm_per_shot_mask |= (1u << (4 + p));
      }
      int const n_nm = is_vti ? 4 : 2;
      for (int m = 0; m < n_nm; ++m) {
        bv3.m_n[m] = (const T*)call->model[m];
        int ps = 0;
        bv3.gm_n[m] = get_grad_ptr(m, tid, &ps);
        if ((call->model_batched_mask >> m) & 1u)
          bv3.m_batched_mask |= (1u << m);
        if (do_grad && ((call->model_grad_mask >> m) & 1u) && bv3.gm_n[m])
          bv3.gm_active_mask |= (1u << m);
        if (ps) bv3.gm_per_shot_mask |= (1u << m);
      }
      if (use_v_carrier && do_grad && bv3.gm_active_mask != 0 &&
          2 < sess.n_slots && sess.slots[0].active && sess.slots[1].active &&
          sess.slots[2].active) {
        DwElasticBwdPrepS3DVcParams<T> vc{};
        vc.base = bv3;
        for (int a = 0; a < 3; ++a) {
          vc.v_st[a] = (const T*)dw_storage_step_ptr(&sess, a, step_idx);
        }
        vc.mv_collar = (v_collar.shot_numel > 0 && 3 < sess.n_slots &&
                        sess.slots[3].active)
                           ? (const T*)dw_storage_step_ptr(&sess, 3, step_idx)
                           : nullptr;
        vc.collar = v_collar;
        rc =
            dw_cuda_launch_fn_1(fn_bwd_prep_s_vc, "dw_elastic_bwd_prep_s_3d_vc",
                                gx, gy, gz, 32u, by, bz, G.stream, &vc);
      } else {
        rc = dw_cuda_launch_fn_1(fn_bwd_prep_s, "dw_elastic_bwd_prep_s", gx, gy,
                                 gz, 32u, by, bz, G.stream, &bv3);
      }
    }
    if (rc != 0) return rc;
    rc = dw_cuda_launch_fn_1(fn_bwd_v_f, "dw_elastic_bwd_v_f", gx, gy, gz, 32u,
                             by, bz, G.stream, &bv3);
    if (rc != 0) return rc;
    rc = dw_cuda_launch_fn_1(fn_bwd_mv_sh, "dw_elastic_bwd_mv_sh", gx, gy, gz,
                             32u, by, bz, G.stream, &bv3);
    if (rc != 0) return rc;

    for (int s = 0; s < call->n_sources; ++s) {
      if (call->sources[s].stage_slot != 0) continue;
      rc = do_gather(call->sources[s], shot_idx, t);
      if (rc != 0) return rc;
    }

    DwElasticBwdS3DFusedParams<T> bs3{};
    for (int a = ax_start; a < 3; ++a) {
      bs3.v_adj[a] = (const T*)call->state[a];
      bs3.b_w[a] = (T*)call->work[a];
      bs3.s_n[a] = (T*)call->state[3 + a];
      bs3.ms_n[a] = (T*)call->state[18 + a];
      int const stor_w = 6 + a;
      bs3.wst[a] =
          (do_grad && stor_w < sess.n_slots && sess.slots[stor_w].active)
              ? (const T*)dw_storage_step_ptr(&sess, stor_w, step_idx)
              : nullptr;
      bs3.buoy[a] = (const T*)call->model[buoy_off + a];
      int ps = 0;
      bs3.gbuoy[a] = get_grad_ptr(buoy_off + a, tid, &ps);
      if ((call->model_batched_mask >> (buoy_off + a)) & 1u)
        bs3.b_batched_mask |= (1u << a);
      if (do_grad && ((call->model_grad_mask >> (buoy_off + a)) & 1u) &&
          bs3.gbuoy[a])
        bs3.gb_active_mask |= (1u << a);
      if (ps) bs3.gb_per_shot_mask |= (1u << a);
      bs3.a[a] = (const T*)call->profiles[4LL * a + 0];
      bs3.b[a] = (const T*)call->profiles[4LL * a + 1];
      bs3.ah[a] = (const T*)call->profiles[4LL * a + 2];
      bs3.bh[a] = (const T*)call->profiles[4LL * a + 3];
      bs3.pml_lo[a] = G.pml_lo[a];
      bs3.pml_hi[a] = G.pml_hi[a];
      bs3.pml_h_lo[a] = pml_h_lo[a];
      bs3.pml_h_hi[a] = pml_h_hi[a];
      bs3.rd[a] = (T)G.rd[a];
    }
    for (int p = p_start; p < 3; ++p) bs3.s_sh[p] = (T*)call->state[6 + p];
    bs3.ms_sh[0] = (T*)call->state[21];
    bs3.ms_sh[1] = (T*)call->state[22];
    bs3.ms_sh[2] = (T*)call->state[23];
    bs3.ms_sh[3] = (T*)call->state[24];
    bs3.ms_sh[4] = (T*)call->state[25];
    bs3.ms_sh[5] = (T*)call->state[26];
    bs3.nz = nz;
    bs3.ny = ny;
    bs3.nx = nx;
    bs3.n_shots = G.n_shots;
    bs3.shot_numel = shot_numel;
    bs3.z0 = int_lo[0];
    bs3.z1 = int_hi[0];
    bs3.y0 = int_lo[1];
    bs3.y1 = int_hi[1];
    bs3.x0 = int_lo[2];
    bs3.x1 = int_hi[2];
    bs3.z1_h = (G.ndim >= 3) ? (nz - P) : 1;
    bs3.y1_h = ny - P;
    bs3.x1_h = nx - P;
    bs3.dt = (T)G.dt;
    bs3.slab = slab;
    bs3.sr = (T)G.step_ratio;
    bs3.is_mpml = G.is_mpml;

    rc = dw_cuda_launch_fn_1(fn_bwd_prep_v, "dw_elastic_bwd_prep_v", gx, gy, gz,
                             32u, by, bz, G.stream, &bs3);
    if (rc != 0) return rc;
    rc = dw_cuda_launch_fn_1(fn_bwd_s_f, "dw_elastic_bwd_s_f", gx, gy, gz, 32u,
                             by, bz, G.stream, &bs3);
    if (rc != 0) return rc;
    return dw_cuda_launch_fn_1(fn_bwd_ms, "dw_elastic_bwd_ms", gx, gy, gz, 32u,
                               by, bz, G.stream, &bs3);
  }

  int run_bwd_prep_s_general(int64_t shot_idx, int tid, int do_grad,
                             int64_t step_idx) {
    if (p_start < 0 || p_start > 3) return -1;
    int rc = 0;
    /* 3.0 Velocity-carrier 3D gradient reconstruction (before prep_norm /
     * prep_shear update GSLS r_adj!) */
    if (use_v_carrier && do_grad && 2 < sess.n_slots && sess.slots[0].active &&
        sess.slots[1].active && sess.slots[2].active) {
      DwElasticBwdGradS3DVcParams<T> vc{};
      for (int a = 0; a < 3; ++a) {
        vc.v_st[a] = (const T*)dw_storage_step_ptr(&sess, a, step_idx);
        vc.s_n[a] = (const T*)call->state[3 + a];
        vc.s_sh[a] = (const T*)call->state[6 + a];
        vc.rd[a] = (T)G.rd[a];
      }
      vc.mv_collar =
          (v_collar.shot_numel > 0 && 3 < sess.n_slots && sess.slots[3].active)
              ? (const T*)dw_storage_step_ptr(&sess, 3, step_idx)
              : nullptr;
      vc.collar = v_collar;
      vc.mode = is_vti ? 1 : 0;
      int const n_nm = is_vti ? 4 : 2;
      for (int m = 0; m < n_nm; ++m) {
        int ps = 0;
        vc.gm_n[m] = get_grad_ptr(m, tid, &ps);
        if (((call->model_grad_mask >> m) & 1u) && vc.gm_n[m])
          vc.gm_active_mask |= (1u << m);
        if (ps) vc.gm_per_shot_mask |= (1u << m);
      }
      for (int p = 0; p < 3; ++p) {
        int const midx = shear_off + p;
        int ps = 0;
        vc.gm_sh[p] = get_grad_ptr(midx, tid, &ps);
        if (((call->model_grad_mask >> midx) & 1u) && vc.gm_sh[p])
          vc.gm_active_mask |= (1u << (4 + p));
        if (ps) vc.gm_per_shot_mask |= (1u << (4 + p));
      }
      if (vc.gm_active_mask != 0) {
        vc.nz = nz;
        vc.ny = ny;
        vc.nx = nx;
        vc.n_shots = G.n_shots;
        vc.shot_numel = shot_numel;
        vc.z0 = int_lo[0];
        vc.z1 = int_hi[0];
        vc.y0 = int_lo[1];
        vc.y1 = int_hi[1];
        vc.x0 = int_lo[2];
        vc.x1 = int_hi[2];
        vc.z1_h = nz - P;
        vc.y1_h = ny - P;
        vc.x1_h = nx - P;
        vc.dt = (T)G.dt;
        vc.sr = (T)G.step_ratio;
        rc = launch_elastic_bwd_grad_s_3d_vc(call, &vc, shot_idx);
        if (rc != 0) return rc;
      }
    }

    /* 3a. Pointwise C_s^T Normal */
    {
      DwElasticBwdPrepNormParams<T> pn{};
      for (int a = 0; a < 3; ++a) {
        pn.s[a] = (const T*)call->state[3 + a];
        pn.mv[a] = (T*)call->state[9 + a];
        pn.q[a] = (T*)call->work[a];
        pn.st[a] = (!use_v_carrier && do_grad && a < sess.n_slots &&
                    sess.slots[a].active)
                       ? (const T*)dw_storage_step_ptr(&sess, a, step_idx)
                       : nullptr;
        if (is_born_full_bwd) {
          pn.s_sc[a] = (const T*)call->state[27 + 3 + a];
          pn.mv_sc[a] = (T*)call->state[27 + 9 + a];
          pn.q_sc[a] = (T*)call->work[9 + a];
          pn.st_sc[a] =
              (do_grad && (9 + a) < sess.n_slots && sess.slots[9 + a].active)
                  ? (const T*)dw_storage_step_ptr(&sess, 9 + a, step_idx)
                  : nullptr;
        }
        pn.a[a] = (const T*)call->profiles[4LL * a + 0];
        pn.b[a] = (const T*)call->profiles[4LL * a + 1];
        pn.pml_lo[a] = G.pml_lo[a];
        pn.pml_hi[a] = G.pml_hi[a];
      }
      if (is_born) {
        pn.m[0] = (const T*)call->model[0];
        pn.m[1] = (const T*)call->model[1];
        pn.m[2] = (const T*)call->model[8];
        pn.m[3] = (const T*)call->model[9];
        pn.m_batched_mask =
            (uint32_t)((call->model_batched_mask & 3u) |
                       (((call->model_batched_mask >> 8) & 3u) << 2));
        int ps0 = 0, ps1 = 0, ps2 = 0, ps3 = 0;
        if (!is_bwd_sc) {
          pn.gm[0] = get_grad_ptr(0, tid, &ps0);
          pn.gm[1] = get_grad_ptr(1, tid, &ps1);
        }
        pn.gm[2] = get_grad_ptr(8, tid, &ps2);
        pn.gm[3] = get_grad_ptr(9, tid, &ps3);
        pn.gm_per_shot_mask =
            (uint32_t)(ps0 | (ps1 << 1) | (ps2 << 2) | (ps3 << 3));
        if (do_grad) {
          if (!is_bwd_sc && ((call->model_grad_mask >> 0) & 1u) && pn.gm[0])
            pn.gm_active_mask |= 1u;
          if (!is_bwd_sc && ((call->model_grad_mask >> 1) & 1u) && pn.gm[1])
            pn.gm_active_mask |= 2u;
          if (((call->model_grad_mask >> 8) & 1u) && pn.gm[2])
            pn.gm_active_mask |= 4u;
          if (((call->model_grad_mask >> 9) & 1u) && pn.gm[3])
            pn.gm_active_mask |= 8u;
        }
        pn.mode = is_bwd_sc ? 1 : 2;
      } else {
        int const n_norm_m = is_pm ? 9 : (is_visco ? 6 : (is_vti ? 4 : 2));
        for (int m = 0; m < n_norm_m; ++m) {
          pn.m[m] = (const T*)call->model[m];
          int ps = 0;
          pn.gm[m] = get_grad_ptr(m, tid, &ps);
          if (ps) pn.gm_per_shot_mask |= (1u << m);
          if (do_grad && ((call->model_grad_mask >> m) & 1u) && pn.gm[m])
            pn.gm_active_mask |= (1u << m);
        }
        if (use_v_carrier) {
          pn.gm_active_mask = 0u;
        }
        pn.m_batched_mask =
            (uint32_t)(call->model_batched_mask & ((1u << n_norm_m) - 1u));
        pn.mode = is_pm ? 3 : (is_vti ? 4 : (is_visco ? 5 : 0));
      }
      if (is_visco) {
        pn.r_k = r_group_ptr(0);
        pn.r_d1 = r_group_ptr(1);
        pn.r_d2 = r_group_ptr(2);
        if (do_grad) {
          for (int l = 0; l < G.n_mech && l < DW_MAX_MECH_C; ++l) {
            int const s_k = 9 + l;
            int const s_1 = 9 + G.n_mech + l;
            int const s_2 = 9 + 2 * G.n_mech + l;
            if (s_k < sess.n_slots && sess.slots[s_k].active)
              pn.r_st_k[l] =
                  (const T*)dw_storage_step_ptr(&sess, s_k, step_idx);
            if (s_1 < sess.n_slots && sess.slots[s_1].active)
              pn.r_st_d1[l] =
                  (const T*)dw_storage_step_ptr(&sess, s_1, step_idx);
            if (s_2 < sess.n_slots && sess.slots[s_2].active)
              pn.r_st_d2[l] =
                  (const T*)dw_storage_step_ptr(&sess, s_2, step_idx);
          }
        }
      }
      pn.nz = nz;
      pn.ny = ny;
      pn.nx = nx;
      pn.n_shots = G.n_shots;
      pn.shot_numel = shot_numel;
      pn.z0 = int_lo[0];
      pn.z1 = int_hi[0];
      pn.y0 = int_lo[1];
      pn.y1 = int_hi[1];
      pn.x0 = int_lo[2];
      pn.x1 = int_hi[2];
      pn.dt = (T)G.dt;
      pn.slab = slab;
      pn.sr = (T)G.step_ratio;
      pn.ndim = G.ndim;
      pn.is_mpml = G.is_mpml;
      pn.n_mech = G.n_mech;
      pn.ar_is_1d = G.ar_is_1d;
      if constexpr (sizeof(T) == 4)
        rc = dw_elastic_bwd_prep_norm_f32(G.is_cuda, G.device_id, G.stream, &pn,
                                          shot_idx);
      else
        rc = dw_elastic_bwd_prep_norm_f64(G.is_cuda, G.device_id, G.stream, &pn,
                                          shot_idx);
      if (rc != 0) return rc;
    }

    /* 3b. Pointwise C_s^T Shear */
    for (int p = p_start; p < 3; ++p) {
      int const d1 = kPairs[p].d1, d2 = kPairs[p].d2;
      DwElasticBwdPrepShearParams<T> ps{};
      ps.s = (const T*)call->state[kPairs[p].st_s];
      ps.mv12 = (T*)call->state[kPairs[p].mv12];
      ps.mv21 = (T*)call->state[kPairs[p].mv21];
      ps.q12 = (T*)call->work[kPairs[p].w12];
      ps.q21 = (T*)call->work[kPairs[p].w21];
      ps.st = (!use_v_carrier && do_grad && (3 + p) < sess.n_slots &&
               sess.slots[3 + p].active)
                  ? (const T*)dw_storage_step_ptr(&sess, 3 + p, step_idx)
                  : nullptr;
      if (is_born_full_bwd) {
        ps.s_sc = (const T*)call->state[27 + kPairs[p].st_s];
        ps.mv12_sc = (T*)call->state[27 + kPairs[p].mv12];
        ps.mv21_sc = (T*)call->state[27 + kPairs[p].mv21];
        ps.q12_sc = (T*)call->work[9 + kPairs[p].w12];
        ps.q21_sc = (T*)call->work[9 + kPairs[p].w21];
        int const sidx = 9 + 3 + p;
        ps.st_sc = (do_grad && sidx < sess.n_slots && sess.slots[sidx].active)
                       ? (const T*)dw_storage_step_ptr(&sess, sidx, step_idx)
                       : nullptr;
      }
      if (is_visco) {
        int const mb_idx = shear_off + 3 * p;
        for (int c = 0; c < 3; ++c) {
          ps.m[c] = (const T*)call->model[mb_idx + c];
          int g_ps = 0;
          ps.gm[c] = get_grad_ptr(mb_idx + c, tid, &g_ps);
          if (g_ps) ps.gm_per_shot_mask |= (1u << c);
          if (do_grad && ((call->model_grad_mask >> (mb_idx + c)) & 1u) &&
              ps.gm[c])
            ps.gm_active_mask |= (1u << c);
        }
        ps.m_batched_mask =
            (uint32_t)((call->model_batched_mask >> mb_idx) & 7u);
        int const rgrp = shear_r_grp(p);
        ps.r_p = r_group_ptr(rgrp);
        if (do_grad) {
          for (int l = 0; l < G.n_mech && l < DW_MAX_MECH_C; ++l) {
            int const sidx = 9 + rgrp * G.n_mech + l;
            if (sidx < sess.n_slots && sess.slots[sidx].active)
              ps.r_st[l] = (const T*)dw_storage_step_ptr(&sess, sidx, step_idx);
          }
        }
        ps.mode = 3;
      } else if (is_born) {
        int const m0 = 2 + p, m1 = 8 + 2 + p;
        ps.m[0] = (const T*)call->model[m0];
        ps.m[1] = (const T*)call->model[m1];
        ps.m_batched_mask =
            (uint32_t)(((call->model_batched_mask >> m0) & 1u) |
                       (((call->model_batched_mask >> m1) & 1u) << 1));
        int ps0 = 0, ps1 = 0;
        if (!is_bwd_sc) ps.gm[0] = get_grad_ptr(m0, tid, &ps0);
        ps.gm[1] = get_grad_ptr(m1, tid, &ps1);
        ps.gm_per_shot_mask = (uint32_t)(ps0 | (ps1 << 1));
        if (do_grad) {
          if (!is_bwd_sc && ((call->model_grad_mask >> m0) & 1u) && ps.gm[0])
            ps.gm_active_mask |= 1u;
          if (((call->model_grad_mask >> m1) & 1u) && ps.gm[1])
            ps.gm_active_mask |= 2u;
        }
        ps.mode = is_bwd_sc ? 1 : 2;
      } else {
        int const midx = shear_off + p;
        ps.m[0] = (const T*)call->model[midx];
        ps.m_batched_mask = (uint32_t)((call->model_batched_mask >> midx) & 1u);
        int g_ps = 0;
        ps.gm[0] = get_grad_ptr(midx, tid, &g_ps);
        ps.gm_per_shot_mask = (uint32_t)g_ps;
        if (do_grad && ((call->model_grad_mask >> midx) & 1u) && ps.gm[0] &&
            !use_v_carrier)
          ps.gm_active_mask = 1u;
        ps.mode = 0;
      }
      ps.ah1 = (const T*)call->profiles[4LL * d1 + 2];
      ps.bh1 = (const T*)call->profiles[4LL * d1 + 3];
      ps.ah2 = (const T*)call->profiles[4LL * d2 + 2];
      ps.bh2 = (const T*)call->profiles[4LL * d2 + 3];
      ps.nz = nz;
      ps.ny = ny;
      ps.nx = nx;
      ps.n_shots = G.n_shots;
      ps.shot_numel = shot_numel;
      ps.z0 = int_lo[0];
      ps.z1 = int_hi[0];
      ps.y0 = int_lo[1];
      ps.y1 = int_hi[1];
      ps.x0 = int_lo[2];
      ps.x1 = int_hi[2];
      ps.act_hi1 = G.dims[d1] - P;
      ps.act_hi2 = G.dims[d2] - P;
      for (int a = 0; a < 3; ++a) {
        ps.pml_lo[a] = G.pml_lo[a];
        ps.pml_hi[a] = G.pml_hi[a];
        ps.pml_h_lo[a] = pml_h_lo[a];
        ps.pml_h_hi[a] = pml_h_hi[a];
      }
      ps.dt = (T)G.dt;
      ps.slab = slab;
      ps.sr = (T)G.step_ratio;
      ps.ndim = G.ndim;
      ps.d1 = d1;
      ps.d2 = d2;
      ps.is_mpml = G.is_mpml;
      ps.n_mech = G.n_mech;
      ps.ar_is_1d = G.ar_is_1d;
      if constexpr (sizeof(T) == 4)
        rc = dw_elastic_bwd_prep_shear_f32(G.is_cuda, G.device_id, G.stream,
                                           &ps, shot_idx);
      else
        rc = dw_elastic_bwd_prep_shear_f64(G.is_cuda, G.device_id, G.stream,
                                           &ps, shot_idx);
      if (rc != 0) return rc;
    }
    return 0;
  }

  int run_bwd_stage_st_general(int64_t shot_idx) const {
    if (ax_start < 0 || ax_start > 2) return -1;
    int rc = 0;
    int const n_sets = is_born_full_bwd ? 2 : 1;
    for (int set_i = 0; set_i < n_sets; ++set_i) {
      int const sbase = set_i * 27;
      int const wbase = set_i * 9;
      if (G.is_cuda && !G.has_bc && G.ndim >= 2) {
        DwElasticBwdVAllParams<T> bva{};
        for (int a = 0; a < 3; ++a) {
          bva.q_n[a] = (const T*)call->work[wbase + a];
          bva.v_adj[a] = (T*)call->state[sbase + a];
          bva.rd[a] = (T)G.rd[a];
        }
        bva.q_s0[2] = (const T*)call->work[wbase + 8];
        bva.q_s1[2] = (G.ndim >= 3) ? (const T*)call->work[wbase + 7] : nullptr;
        bva.q_s0[1] = (const T*)call->work[wbase + 6];
        bva.q_s1[1] = (G.ndim >= 3) ? (const T*)call->work[wbase + 5] : nullptr;
        bva.q_s0[0] = (G.ndim >= 3) ? (const T*)call->work[wbase + 3] : nullptr;
        bva.q_s1[0] = (G.ndim >= 3) ? (const T*)call->work[wbase + 4] : nullptr;
        bva.nz = nz;
        bva.ny = ny;
        bva.nx = nx;
        bva.n_shots = G.n_shots;
        bva.shot_numel = shot_numel;
        bva.z0 = int_lo[0];
        bva.z1 = int_hi[0];
        bva.y0 = int_lo[1];
        bva.y1 = int_hi[1];
        bva.x0 = int_lo[2];
        bva.x1 = int_hi[2];
        bva.z1_h = (G.ndim >= 3) ? (nz - P) : 1;
        bva.y1_h = (G.ndim >= 2) ? (ny - P) : 1;
        bva.x1_h = nx - P;
        bva.ndim = G.ndim;
        unsigned const bx = 32u;
        unsigned const by = (G.ndim == 2 && sizeof(T) == 4) ? 8u : 4u;
        unsigned const bz = (G.ndim == 3) ? (sizeof(T) == 8 ? 1u : 2u) : 1u;
        unsigned gx = 0u, gy = 0u, gz = 0u;
        dw_compute_gpu_grid(G.ndim, bva.z1 - bva.z0, bva.y1 - bva.y0,
                            bva.x1 - bva.x0, G.n_shots, bx, by, bz, &gx, &gy,
                            &gz);
        const char* fn = (sizeof(T) == 4) ? "dw_elastic_bwd_v_all_f32"
                                          : "dw_elastic_bwd_v_all_f64";
        rc = dw_cuda_launch_1(G.device_id, el_mod, fn, gx, gy, gz, bx, by, bz,
                              G.stream, &bva);
        if (rc != 0) return rc;
        continue;
      }
      for (int ax = ax_start; ax < 3; ++ax) {
        int n_sh = 0, o[2] = {0, 0}, st_s[2] = {0, 0}, st_ms[2] = {0, 0},
            w_s[2] = {0, 0};
        vel_shear_info(G.ndim, ax, &n_sh, o, st_s, st_ms, w_s);
        DwElasticBwdVParams<T> bv{};
        bv.q_n = (const T*)call->work[wbase + ax];
        bv.q_s0 = (n_sh >= 1) ? (const T*)call->work[wbase + w_s[0]] : nullptr;
        bv.q_s1 = (n_sh >= 2) ? (const T*)call->work[wbase + w_s[1]] : nullptr;
        bv.v_adj = (T*)call->state[sbase + ax];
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
        bv.rd_ax = (T)G.rd[ax];
        bv.rd_o0 = (n_sh >= 1) ? (T)G.rd[o[0]] : T(0);
        bv.rd_o1 = (n_sh >= 2) ? (T)G.rd[o[1]] : T(0);
        bv.ndim = G.ndim;
        bv.axis = ax;
        bv.o0 = o[0];
        bv.o1 = o[1];
        bv.n_sh = n_sh;
        rc = launch_elastic_bwd_v(call, &bv, shot_idx);
        if (rc != 0) return rc;

        if (G.has_bc) {
          if (G.bc[2LL * ax] != DW_BC_PML || G.bc[2LL * ax + 1] != DW_BC_PML) {
            rc = dw_bc_gather_stag(
                G.is_cuda, G.device_id, G.stream, G.dtype, G.ndim, G.dims,
                G.n_shots, shot_idx, P, ax, int_lo, int_hi, 0,
                (G.bc[2LL * ax + 1] == DW_BC_PERIODIC) ? 1 : 0, G.bc[2LL * ax],
                G.bc[2LL * ax + 1], G.rd[ax], call->state[sbase + ax],
                call->work[wbase + ax], nullptr);
            if (rc != 0) return rc;
          }
          for (int m = 0; m < n_sh && m < 2; ++m) {
            int const oa = o[m];
            if (oa < 0 || oa > 2) return -1;
            if (G.bc[2LL * oa] == DW_BC_PML && G.bc[2LL * oa + 1] == DW_BC_PML)
              continue;
            int64_t sh_hi[3] = {int_hi[0], int_hi[1], int_hi[2]};
            sh_hi[ax] = G.dims[ax] - P;
            sh_hi[oa] = G.dims[oa] - P;
            rc = dw_bc_gather_stag(
                G.is_cuda, G.device_id, G.stream, G.dtype, G.ndim, G.dims,
                G.n_shots, shot_idx, P, oa, int_lo, sh_hi, 1, 0, G.bc[2LL * oa],
                G.bc[2LL * oa + 1], G.rd[oa], call->state[sbase + ax],
                call->work[wbase + w_s[m]], nullptr);
            if (rc != 0) return rc;
          }
        }
      }
      rc = apply_v_bc(sbase, shot_idx, 1);
      if (rc != 0) return rc;
    }
    return 0;
  }

  int run_bwd_prep_v_general(int64_t shot_idx, int tid, int do_grad,
                             int64_t step_idx) {
    if (ax_start < 0 || ax_start > 2) return -1;
    int rc = 0;
    for (int ax = ax_start; ax < 3; ++ax) {
      int n_sh = 0, o[2] = {0, 0}, st_s[2] = {0, 0}, st_ms[2] = {0, 0},
          w_s[2] = {0, 0};
      vel_shear_info(G.ndim, ax, &n_sh, o, st_s, st_ms, w_s);
      DwElasticBwdPrepVParams<T> pv{};
      pv.v = (const T*)call->state[ax];
      pv.ms_n = (T*)call->state[18 + ax];
      pv.ms_s0 = (n_sh >= 1) ? (T*)call->state[st_ms[0]] : nullptr;
      pv.ms_s1 = (n_sh >= 2) ? (T*)call->state[st_ms[1]] : nullptr;
      pv.p_n = (T*)call->work[ax];
      pv.p_s0 = (n_sh >= 1) ? (T*)call->work[w_s[0]] : nullptr;
      pv.p_s1 = (n_sh >= 2) ? (T*)call->work[w_s[1]] : nullptr;
      pv.buoy = (const T*)call->model[buoy_off + ax];
      pv.b_batched =
          (int32_t)((call->model_batched_mask >> (buoy_off + ax)) & 1u);
      int const stor_w = 6 + ax;
      pv.wst = (do_grad && stor_w < sess.n_slots && sess.slots[stor_w].active)
                   ? (const T*)dw_storage_step_ptr(&sess, stor_w, step_idx)
                   : nullptr;
      if (is_born) {
        int const db_idx = 8 + 5 + ax;
        pv.dbuoy = (const T*)call->model[db_idx];
        pv.db_batched = (int32_t)((call->model_batched_mask >> db_idx) & 1u);
        int ps_b = 0, ps_db = 0;
        if (!is_bwd_sc) pv.gb = get_grad_ptr(buoy_off + ax, tid, &ps_b);
        pv.gdb = get_grad_ptr(db_idx, tid, &ps_db);
        pv.gb_per_shot = ps_b;
        pv.gdb_per_shot = ps_db;
        pv.do_gb = (do_grad && !is_bwd_sc &&
                    ((call->model_grad_mask >> (buoy_off + ax)) & 1u) && pv.gb)
                       ? 1
                       : 0;
        pv.do_gdb =
            (do_grad && ((call->model_grad_mask >> db_idx) & 1u) && pv.gdb) ? 1
                                                                            : 0;
        if (is_born_full_bwd) {
          pv.v_sc = (const T*)call->state[27 + ax];
          pv.ms_n_sc = (T*)call->state[27 + 18 + ax];
          pv.ms_s0_sc = (n_sh >= 1) ? (T*)call->state[27 + st_ms[0]] : nullptr;
          pv.ms_s1_sc = (n_sh >= 2) ? (T*)call->state[27 + st_ms[1]] : nullptr;
          pv.p_n_sc = (T*)call->work[9 + ax];
          pv.p_s0_sc = (n_sh >= 1) ? (T*)call->work[9 + w_s[0]] : nullptr;
          pv.p_s1_sc = (n_sh >= 2) ? (T*)call->work[9 + w_s[1]] : nullptr;
          int const sc_w = 9 + 6 + ax;
          pv.wst_sc =
              (do_grad && sc_w < sess.n_slots && sess.slots[sc_w].active)
                  ? (const T*)dw_storage_step_ptr(&sess, sc_w, step_idx)
                  : nullptr;
        }
        pv.mode = is_bwd_sc ? 1 : 2;
      } else {
        int ps_b = 0;
        pv.gb = get_grad_ptr(buoy_off + ax, tid, &ps_b);
        pv.gb_per_shot = ps_b;
        pv.do_gb = (do_grad &&
                    ((call->model_grad_mask >> (buoy_off + ax)) & 1u) && pv.gb)
                       ? 1
                       : 0;
        pv.mode = 0;
      }
      pv.ah_ax = (const T*)call->profiles[4LL * ax + 2];
      pv.bh_ax = (const T*)call->profiles[4LL * ax + 3];
      pv.a_o0 =
          (n_sh >= 1) ? (const T*)call->profiles[4LL * o[0] + 0] : nullptr;
      pv.b_o0 =
          (n_sh >= 1) ? (const T*)call->profiles[4LL * o[0] + 1] : nullptr;
      pv.a_o1 =
          (n_sh >= 2) ? (const T*)call->profiles[4LL * o[1] + 0] : nullptr;
      pv.b_o1 =
          (n_sh >= 2) ? (const T*)call->profiles[4LL * o[1] + 1] : nullptr;
      pv.nz = nz;
      pv.ny = ny;
      pv.nx = nx;
      pv.n_shots = G.n_shots;
      pv.shot_numel = shot_numel;
      pv.z0 = int_lo[0];
      pv.z1 = int_hi[0];
      pv.y0 = int_lo[1];
      pv.y1 = int_hi[1];
      pv.x0 = int_lo[2];
      pv.x1 = int_hi[2];
      pv.act_hi_ax = G.dims[ax] - P;
      for (int a = 0; a < 3; ++a) {
        pv.pml_lo[a] = G.pml_lo[a];
        pv.pml_hi[a] = G.pml_hi[a];
        pv.pml_h_lo[a] = pml_h_lo[a];
        pv.pml_h_hi[a] = pml_h_hi[a];
      }
      pv.dt = (T)G.dt;
      pv.slab = slab;
      pv.sr = (T)G.step_ratio;
      pv.ndim = G.ndim;
      pv.axis = ax;
      pv.o0 = o[0];
      pv.o1 = o[1];
      pv.n_sh = n_sh;
      pv.is_mpml = G.is_mpml;
      if constexpr (sizeof(T) == 4)
        rc = dw_elastic_bwd_prep_v_f32(G.is_cuda, G.device_id, G.stream, &pv,
                                       shot_idx);
      else
        rc = dw_elastic_bwd_prep_v_f64(G.is_cuda, G.device_id, G.stream, &pv,
                                       shot_idx);
      if (rc != 0) return rc;
    }
    return 0;
  }

  int run_bwd_stage_vt_general(int64_t shot_idx) const {
    if (ax_start < 0 || ax_start > 2 || p_start < 0 || p_start > 3) return -1;
    int rc = 0;
    int const n_sets = is_born_full_bwd ? 2 : 1;
    for (int set_i = 0; set_i < n_sets; ++set_i) {
      int const sbase = set_i * 27;
      int const wbase = set_i * 9;
      if (G.is_cuda && !G.has_bc && G.ndim >= 2) {
        DwElasticBwdSigmaAllParams<T> bsa{};
        for (int a = 0; a < 3; ++a) {
          bsa.p_n[a] = (const T*)call->work[wbase + a];
          bsa.s_n[a] = (T*)call->state[sbase + 3 + a];
          bsa.rd[a] = (T)G.rd[a];
        }
        for (int p = 0; p < 3; ++p) {
          bsa.p12[p] = (const T*)call->work[wbase + kPairs[p].w12];
          bsa.p21[p] = (const T*)call->work[wbase + kPairs[p].w21];
          bsa.s_sh[p] = (T*)call->state[sbase + kPairs[p].st_s];
        }
        bsa.nz = nz;
        bsa.ny = ny;
        bsa.nx = nx;
        bsa.n_shots = G.n_shots;
        bsa.shot_numel = shot_numel;
        bsa.z0 = int_lo[0];
        bsa.z1 = int_hi[0];
        bsa.y0 = int_lo[1];
        bsa.y1 = int_hi[1];
        bsa.x0 = int_lo[2];
        bsa.x1 = int_hi[2];
        bsa.z1_h = (G.ndim >= 3) ? (nz - P) : 1;
        bsa.y1_h = (G.ndim >= 2) ? (ny - P) : 1;
        bsa.x1_h = nx - P;
        bsa.ndim = G.ndim;
        unsigned const bx = 32u;
        unsigned const by = (G.ndim == 2 && sizeof(T) == 4) ? 8u : 4u;
        unsigned const bz = (G.ndim == 3) ? (sizeof(T) == 8 ? 1u : 2u) : 1u;
        unsigned gx = 0u, gy = 0u, gz = 0u;
        dw_compute_gpu_grid(G.ndim, bsa.z1 - bsa.z0, bsa.y1 - bsa.y0,
                            bsa.x1 - bsa.x0, G.n_shots, bx, by, bz, &gx, &gy,
                            &gz);
        const char* fn = (sizeof(T) == 4) ? "dw_elastic_bwd_sigma_all_f32"
                                          : "dw_elastic_bwd_sigma_all_f64";
        rc = dw_cuda_launch_1(G.device_id, el_mod, fn, gx, gy, gz, bx, by, bz,
                              G.stream, &bsa);
        if (rc != 0) return rc;
        continue;
      }
      for (int ax = ax_start; ax < 3; ++ax) {
        DwElasticBwdSigmaParams<T> bs{};
        bs.p0 = (const T*)call->work[wbase + ax];
        bs.s_adj = (T*)call->state[sbase + 3 + ax];
        bs.nz = nz;
        bs.ny = ny;
        bs.nx = nx;
        bs.n_shots = G.n_shots;
        bs.shot_numel = shot_numel;
        bs.z0 = int_lo[0];
        bs.z1 = int_hi[0];
        bs.y0 = int_lo[1];
        bs.y1 = int_hi[1];
        bs.x0 = int_lo[2];
        bs.x1 = int_hi[2];
        bs.rd0 = (T)G.rd[ax];
        bs.ndim = G.ndim;
        bs.d0 = ax;
        bs.d1 = 0;
        bs.is_shear = 0;
        rc = launch_elastic_bwd_sigma(call, &bs, shot_idx);
        if (rc != 0) return rc;
        if (G.has_bc &&
            (G.bc[2LL * ax] != DW_BC_PML || G.bc[2LL * ax + 1] != DW_BC_PML)) {
          int64_t vh_hi[3] = {int_hi[0], int_hi[1], int_hi[2]};
          vh_hi[ax] = G.dims[ax] - P;
          rc = dw_bc_gather_stag(
              G.is_cuda, G.device_id, G.stream, G.dtype, G.ndim, G.dims,
              G.n_shots, shot_idx, P, ax, int_lo, vh_hi, 1, 0, G.bc[2LL * ax],
              G.bc[2LL * ax + 1], G.rd[ax], call->state[sbase + 3 + ax],
              call->work[wbase + ax], nullptr);
          if (rc != 0) return rc;
        }
      }
      int const p0 = p_start;
      if (p0 < 0 || p0 > 3) return -1;
      for (int p = p0; p < 3; ++p) {
        int const d1 = kPairs[p].d1, d2 = kPairs[p].d2;
        if (d1 < 0 || d1 > 2 || d2 < 0 || d2 > 2) return -1;
        DwElasticBwdSigmaParams<T> bs{};
        bs.p0 = (const T*)call->work[wbase + kPairs[p].w12];
        bs.p1 = (const T*)call->work[wbase + kPairs[p].w21];
        bs.s_adj = (T*)call->state[sbase + kPairs[p].st_s];
        bs.nz = nz;
        bs.ny = ny;
        bs.nx = nx;
        bs.n_shots = G.n_shots;
        bs.shot_numel = shot_numel;
        bs.z0 = int_lo[0];
        bs.z1 = (d1 == 0 || d2 == 0) ? (nz - P) : int_hi[0];
        bs.y0 = int_lo[1];
        bs.y1 = (d1 == 1 || d2 == 1) ? (ny - P) : int_hi[1];
        bs.x0 = int_lo[2];
        bs.x1 = (d1 == 2 || d2 == 2) ? (nx - P) : int_hi[2];
        bs.rd0 = (T)G.rd[d2];
        bs.rd1 = (T)G.rd[d1];
        bs.ndim = G.ndim;
        bs.d0 = d2;
        bs.d1 = d1;
        bs.is_shear = 1;
        rc = launch_elastic_bwd_sigma(call, &bs, shot_idx);
        if (rc != 0) return rc;
        if (G.has_bc) {
          if (G.bc[2LL * d2] != DW_BC_PML || G.bc[2LL * d2 + 1] != DW_BC_PML) {
            int64_t p_hi[3] = {int_hi[0], int_hi[1], int_hi[2]};
            p_hi[d1] = G.dims[d1] - P;
            rc = dw_bc_gather_stag(
                G.is_cuda, G.device_id, G.stream, G.dtype, G.ndim, G.dims,
                G.n_shots, shot_idx, P, d2, int_lo, p_hi, 0,
                (G.bc[2LL * d2 + 1] == DW_BC_PERIODIC) ? 1 : 0, G.bc[2LL * d2],
                G.bc[2LL * d2 + 1], G.rd[d2],
                call->state[sbase + kPairs[p].st_s],
                call->work[wbase + kPairs[p].w12], nullptr);
            if (rc != 0) return rc;
          }
          if (G.bc[2LL * d1] != DW_BC_PML || G.bc[2LL * d1 + 1] != DW_BC_PML) {
            int64_t p_hi[3] = {int_hi[0], int_hi[1], int_hi[2]};
            p_hi[d2] = G.dims[d2] - P;
            rc = dw_bc_gather_stag(
                G.is_cuda, G.device_id, G.stream, G.dtype, G.ndim, G.dims,
                G.n_shots, shot_idx, P, d1, int_lo, p_hi, 0,
                (G.bc[2LL * d1 + 1] == DW_BC_PERIODIC) ? 1 : 0, G.bc[2LL * d1],
                G.bc[2LL * d1 + 1], G.rd[d1],
                call->state[sbase + kPairs[p].st_s],
                call->work[wbase + kPairs[p].w21], nullptr);
            if (rc != 0) return rc;
          }
        }
      }
    }
    return 0;
  }

  int run_bwd_step(int64_t shot_idx, int tid, int64_t k) {
    int rc = 0;
    int64_t const t = G.start_t - 1 - k;
    int const do_grad = ((t % G.step_ratio) == 0);
    int64_t const step_idx = t / G.step_ratio;

    if (do_grad) {
      rc = dw_storage_load_step(&sess, step_idx, shot_idx, G.stream);
      if (rc != 0) return rc;
    }

    for (int s = 0; s < call->n_sources; ++s) {
      if (call->sources[s].stage_slot != 1) continue;
      rc = do_gather(call->sources[s], shot_idx, t);
      if (rc != 0) return rc;
    }

    if (use_cuda_fused_bwd) {
      rc = run_bwd_step_cuda_fused(shot_idx, tid, t, do_grad, step_idx);
      if (rc != 0) return rc;
    } else {
      rc = run_bwd_prep_s_general(shot_idx, tid, do_grad, step_idx);
      if (rc != 0) return rc;
      rc = run_bwd_stage_st_general(shot_idx);
      if (rc != 0) return rc;
      for (int s = 0; s < call->n_sources; ++s) {
        if (call->sources[s].stage_slot != 0) continue;
        rc = do_gather(call->sources[s], shot_idx, t);
        if (rc != 0) return rc;
      }
      rc = run_bwd_prep_v_general(shot_idx, tid, do_grad, step_idx);
      if (rc != 0) return rc;
      rc = run_bwd_stage_vt_general(shot_idx);
      if (rc != 0) return rc;
    }

    for (int r = 0; r < call->n_receivers; ++r) {
      rc = do_scatter(call->receivers[r], shot_idx, t);
      if (rc != 0) return rc;
    }

    int const n_sets_bc = is_born_full_bwd ? 2 : 1;
    for (int set_i = 0; set_i < n_sets_bc; ++set_i) {
      rc = apply_s_bc(set_i * 27, shot_idx, 1);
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
      if (rc == 0 && !skip_post_bc) {
        rc = apply_s_bc(0, shot_idx, 0);
        if (rc == 0) rc = apply_v_bc(0, shot_idx, 0);
        if (rc == 0 && is_born) {
          rc = apply_s_bc(27, shot_idx, 0);
          if (rc == 0) rc = apply_v_bc(27, shot_idx, 0);
        }
      }
      return rc;
    }
    /* ======================== BACKWARD (B^T o E^T o C^T) ========= */
    if (!skip_post_bc) {
      rc = apply_v_bc(0, shot_idx, 1);
      if (rc != 0) return rc;
      rc = apply_s_bc(0, shot_idx, 1);
      if (rc != 0) return rc;
      if (is_born_full_bwd) {
        rc = apply_v_bc(27, shot_idx, 1);
        if (rc != 0) return rc;
        rc = apply_s_bc(27, shot_idx, 1);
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
    /* CUDA multi-shot per-shot scratch reduction (skip 1D ar slots which were
     * reduced directly into grad_model[m][0..n_mech-1] via block atomicAdd!) */
    return dw_reduce_bwd_scratch_cuda<T>(
        call, shot_numel, r_lstride, [&](int m) -> int64_t {
          if (is_visco && G.ar_is_1d && is_visco_ar_slot(m)) return 0;
          bool const is_multi_mech =
              is_visco && (m == 1 || m == 4 || m == 7 || m == 10 || m == 13 ||
                           is_visco_ar_slot(m));
          return is_multi_mech ? G.n_mech : 1;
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
int elastic_run_typed(const DwCall* call) {
  return dw_run_typed_driver<ElasticRunner<T>>(call);
}

template <typename T>
int elastic_op_stress_div_typed(const DwCall* call, int is_adj) {
  const DwGrid& G = call->grid;
  if (G.ndim < 1 || G.ndim > 3) return -1;
  if (G.n_shots <= 0) return 0;
  int64_t const P = G.accuracy / 2;
  int64_t const nz = G.dims[0], ny = G.dims[1], nx = G.dims[2];
  int64_t const shot_numel = nz * ny * nx;
  DwPmlSlab const slab = dw_make_slab(G);
  int const ax_start = 3 - G.ndim;
  int const p_start = (G.ndim == 3) ? 0 : ((G.ndim == 2) ? 2 : 3);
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
        int n_sh = 0, o[2] = {0, 0}, st_s[2] = {0, 0}, st_ms[2] = {0, 0},
            w_s[2] = {0, 0};
        vel_shear_info(G.ndim, ax, &n_sh, o, st_s, st_ms, w_s);
        DwElasticFwdVParams<T> pv{};
        pv.s_n = (const T*)call->state[3 + ax];
        pv.s_s0 = (n_sh >= 1) ? (const T*)call->state[st_s[0]] : nullptr;
        pv.s_s1 = (n_sh >= 2) ? (const T*)call->state[st_s[1]] : nullptr;
        pv.v = nullptr;
        pv.buoy = nullptr;
        pv.w_bg_out = (T*)call->state[ax];
        pv.ms_n = (T*)call->state[18 + ax];
        pv.ms_s0 = (n_sh >= 1) ? (T*)call->state[st_ms[0]] : nullptr;
        pv.ms_s1 = (n_sh >= 2) ? (T*)call->state[st_ms[1]] : nullptr;
        pv.ah_ax = (const T*)call->profiles[4LL * ax + 2];
        pv.bh_ax = (const T*)call->profiles[4LL * ax + 3];
        pv.a_o0 =
            (n_sh >= 1) ? (const T*)call->profiles[4LL * o[0] + 0] : nullptr;
        pv.b_o0 =
            (n_sh >= 1) ? (const T*)call->profiles[4LL * o[0] + 1] : nullptr;
        pv.a_o1 =
            (n_sh >= 2) ? (const T*)call->profiles[4LL * o[1] + 0] : nullptr;
        pv.b_o1 =
            (n_sh >= 2) ? (const T*)call->profiles[4LL * o[1] + 1] : nullptr;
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
        for (int a = 0; a < 3; ++a) {
          pv.pml_lo[a] = G.pml_lo[a];
          pv.pml_hi[a] = G.pml_hi[a];
          pv.pml_h_lo[a] = pml_h_lo[a];
          pv.pml_h_hi[a] = pml_h_hi[a];
        }
        pv.dt = T(0);
        pv.slab = slab;
        pv.rd_ax = (T)G.rd[ax];
        pv.rd_o0 = (n_sh >= 1) ? (T)G.rd[o[0]] : T(0);
        pv.rd_o1 = (n_sh >= 2) ? (T)G.rd[o[1]] : T(0);
        pv.ndim = G.ndim;
        pv.axis = ax;
        pv.o0 = o[0];
        pv.o1 = o[1];
        pv.n_sh = n_sh;
        pv.is_mpml = G.is_mpml;
        rc = launch_elastic_fwd_v(call, &pv, shot_idx);
      }
    } else {
      for (int ax = ax_start; ax < 3 && rc == 0; ++ax) {
        DwElasticBwdSigmaParams<T> bs{};
        bs.p0 = (const T*)call->work[ax];
        bs.s_adj = (T*)call->state[3 + ax];
        bs.nz = nz;
        bs.ny = ny;
        bs.nx = nx;
        bs.n_shots = G.n_shots;
        bs.shot_numel = shot_numel;
        bs.z0 = int_lo[0];
        bs.z1 = int_hi[0];
        bs.y0 = int_lo[1];
        bs.y1 = int_hi[1];
        bs.x0 = int_lo[2];
        bs.x1 = int_hi[2];
        bs.rd0 = (T)G.rd[ax];
        bs.ndim = G.ndim;
        bs.d0 = ax;
        bs.d1 = 0;
        bs.is_shear = 0;
        rc = launch_elastic_bwd_sigma(call, &bs, shot_idx);
      }
      for (int p = p_start; p < 3 && rc == 0; ++p) {
        int const d1 = kPairs[p].d1, d2 = kPairs[p].d2;
        if (d1 < 0 || d1 > 2 || d2 < 0 || d2 > 2) return -1;
        DwElasticBwdSigmaParams<T> bs{};
        bs.p0 = (const T*)call->work[kPairs[p].w12];
        bs.p1 = (const T*)call->work[kPairs[p].w21];
        bs.s_adj = (T*)call->state[kPairs[p].st_s];
        bs.nz = nz;
        bs.ny = ny;
        bs.nx = nx;
        bs.n_shots = G.n_shots;
        bs.shot_numel = shot_numel;
        bs.z0 = int_lo[0];
        bs.z1 = int_hi[0] - ((d1 == 0 || d2 == 0) ? 1 : 0);
        bs.y0 = int_lo[1];
        bs.y1 = int_hi[1] - ((d1 == 1 || d2 == 1) ? 1 : 0);
        bs.x0 = int_lo[2];
        bs.x1 = int_hi[2] - ((d1 == 2 || d2 == 2) ? 1 : 0);
        bs.rd0 = (T)G.rd[d2];
        bs.rd1 = (T)G.rd[d1];
        bs.ndim = G.ndim;
        bs.d0 = d2;
        bs.d1 = d1;
        bs.is_shear = 1;
        rc = launch_elastic_bwd_sigma(call, &bs, shot_idx);
      }
    }
  }
  return rc;
}

template <typename T>
int elastic_op_strain_rate_typed(const DwCall* call, int is_adj) {
  const DwGrid& G = call->grid;
  if (G.ndim < 1 || G.ndim > 3) return -1;
  if (G.n_shots <= 0) return 0;
  int64_t const P = G.accuracy / 2;
  int64_t const nz = G.dims[0], ny = G.dims[1], nx = G.dims[2];
  int64_t const shot_numel = nz * ny * nx;
  DwPmlSlab const slab = dw_make_slab(G);
  int const ax_start = 3 - G.ndim;
  int const p_start = (G.ndim == 3) ? 0 : ((G.ndim == 2) ? 2 : 3);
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
      DwElasticFwdNormParams<T> pn{};
      for (int a = ax_start; a < 3; ++a) {
        pn.v[a] = (const T*)call->state[a];
        pn.s[a] = nullptr;
        pn.mv[a] = (T*)call->state[9 + a];
        pn.e_bg_out[a] = (T*)call->state[3 + a];
        pn.a[a] = (const T*)call->profiles[4LL * a + 0];
        pn.b[a] = (const T*)call->profiles[4LL * a + 1];
      }
      pn.m[0] = nullptr;
      pn.m[1] = nullptr;
      pn.nz = nz;
      pn.ny = ny;
      pn.nx = nx;
      pn.n_shots = G.n_shots;
      pn.shot_numel = shot_numel;
      pn.z0 = int_lo[0];
      pn.z1 = int_hi[0];
      pn.y0 = int_lo[1];
      pn.y1 = int_hi[1];
      pn.x0 = int_lo[2];
      pn.x1 = int_hi[2];
      for (int a = 0; a < 3; ++a) {
        pn.pml_lo[a] = G.pml_lo[a];
        pn.pml_hi[a] = G.pml_hi[a];
        pn.rd[a] = (T)G.rd[a];
      }
      pn.dt = T(0);
      pn.slab = slab;
      pn.ndim = G.ndim;
      pn.rheo_kind = 0;
      pn.is_mpml = G.is_mpml;
      rc = launch_elastic_fwd_norm(call, &pn, shot_idx);
      for (int p = p_start; p < 3 && rc == 0; ++p) {
        int const d1 = kPairs[p].d1, d2 = kPairs[p].d2;
        if (d1 < 0 || d1 > 2 || d2 < 0 || d2 > 2) return -1;
        DwElasticFwdShearParams<T> ps{};
        ps.v1 = (const T*)call->state[d1];
        ps.v2 = (const T*)call->state[d2];
        ps.s = nullptr;
        ps.mv12 = (T*)call->state[kPairs[p].mv12];
        ps.mv21 = (T*)call->state[kPairs[p].mv21];
        ps.s_bg_out = (T*)call->state[kPairs[p].st_s];
        ps.m[0] = nullptr;
        ps.ah1 = (const T*)call->profiles[4LL * d1 + 2];
        ps.bh1 = (const T*)call->profiles[4LL * d1 + 3];
        ps.ah2 = (const T*)call->profiles[4LL * d2 + 2];
        ps.bh2 = (const T*)call->profiles[4LL * d2 + 3];
        ps.nz = nz;
        ps.ny = ny;
        ps.nx = nx;
        ps.n_shots = G.n_shots;
        ps.shot_numel = shot_numel;
        ps.z0 = int_lo[0];
        ps.z1 = int_hi[0] - ((d1 == 0 || d2 == 0) ? 1 : 0);
        ps.y0 = int_lo[1];
        ps.y1 = int_hi[1] - ((d1 == 1 || d2 == 1) ? 1 : 0);
        ps.x0 = int_lo[2];
        ps.x1 = int_hi[2] - ((d1 == 2 || d2 == 2) ? 1 : 0);
        for (int a = 0; a < 3; ++a) {
          ps.pml_lo[a] = G.pml_lo[a];
          ps.pml_hi[a] = G.pml_hi[a];
          ps.pml_h_lo[a] = pml_h_lo[a];
          ps.pml_h_hi[a] = pml_h_hi[a];
        }
        ps.dt = T(0);
        ps.slab = slab;
        ps.rd1 = (T)G.rd[d1];
        ps.rd2 = (T)G.rd[d2];
        ps.ndim = G.ndim;
        ps.d1 = d1;
        ps.d2 = d2;
        ps.rheo_kind = 0;
        ps.is_mpml = G.is_mpml;
        rc = launch_elastic_fwd_shear(call, &ps, shot_idx);
      }
    } else {
      for (int ax = ax_start; ax < 3 && rc == 0; ++ax) {
        int n_sh = 0, o[2] = {0, 0}, st_s[2] = {0, 0}, st_ms[2] = {0, 0},
            w_s[2] = {0, 0};
        vel_shear_info(G.ndim, ax, &n_sh, o, st_s, st_ms, w_s);
        DwElasticBwdVParams<T> bv{};
        bv.q_n = (const T*)call->work[ax];
        bv.q_s0 = (n_sh >= 1) ? (const T*)call->work[w_s[0]] : nullptr;
        bv.q_s1 = (n_sh >= 2) ? (const T*)call->work[w_s[1]] : nullptr;
        bv.v_adj = (T*)call->state[ax];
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
        bv.rd_ax = (T)G.rd[ax];
        bv.rd_o0 = (n_sh >= 1) ? (T)G.rd[o[0]] : T(0);
        bv.rd_o1 = (n_sh >= 2) ? (T)G.rd[o[1]] : T(0);
        bv.ndim = G.ndim;
        bv.axis = ax;
        bv.o0 = o[0];
        bv.o1 = o[1];
        bv.n_sh = n_sh;
        rc = launch_elastic_bwd_v(call, &bv, shot_idx);
      }
    }
  }
  return rc;
}

} /* namespace */

DW_DEFINE_DTYPE_DISPATCH_1(dw_elastic_execute, elastic_run_typed)
DW_DEFINE_DTYPE_DISPATCH_OP(dw_elastic_op_stress_div,
                            elastic_op_stress_div_typed)
DW_DEFINE_DTYPE_DISPATCH_OP(dw_elastic_op_strain_rate,
                            elastic_op_strain_rate_typed)
