/* dw_constitutive.cpp — Row-tiled AVX2/AVX-512 SIMD CPU constitutive adjoints
 * & CUDA constitutive dispatch (compiled ONCE, zero libstdc++).
 *
 * Uses SymPy-proven exact rational adjoint kernels from physics_gen/ with
 * mode, ndim, and X-PML segments hoisted outside every inner `#pragma omp simd`
 * loop for full vector throughput across elastic, VTI, Born, PM, and GSLS
 * viscoelastic/viscoacoustic backward passes.
 */
#include "dw_constitutive.h"

#include "dw_cuda_driver.h"
#include "dw_dispatch.h"
#include "physics_gen/dw_constitutive_acoustic.h"
#include "physics_gen/dw_constitutive_elastic.h"

namespace {

/* ---- 1. Nodal (scalar & scalar_born) backward pointwise prep ------------ */
template <typename T>
DW_HOST_DEVICE void nodal_bwd_prep_rows(const DwNodalBwdPrepParams<T>* P,
                                        int64_t shot_idx, int64_t r_begin,
                                        int64_t r_end) {
  int64_t const ny = P->ny, nx = P->nx;
  int64_t const sy = nx, sz = ny * nx;
  int64_t const shot_off = shot_idx * P->shot_numel;
  int64_t const z0 = P->z0, y0 = P->y0, y1 = P->y1, x0 = P->x0, x1 = P->x1;

  const T* DW_RESTRICT const wfc_bg = P->wfc_bg + shot_off;
  const T* DW_RESTRICT const wfc_sc =
      P->wfc_sc ? (P->wfc_sc + shot_off) : nullptr;
  T* DW_RESTRICT const q_bg = P->q_bg + shot_off;
  T* DW_RESTRICT const q_sc = P->q_sc ? (P->q_sc + shot_off) : nullptr;
  const T* DW_RESTRICT const v = P->v + (P->v_batched ? shot_off : 0);
  const T* DW_RESTRICT const sc =
      P->scatter ? (P->scatter + (P->sc_batched ? shot_off : 0)) : nullptr;
  const T* DW_RESTRICT const ws =
      P->w_store ? (P->w_store + shot_off) : nullptr;
  const T* DW_RESTRICT const wsc =
      P->wsc_store ? (P->wsc_store + shot_off) : nullptr;
  T* DW_RESTRICT const gv =
      P->grad_v ? (P->grad_v + (P->grad_v_per_shot ? shot_off : 0)) : nullptr;
  T* DW_RESTRICT const gsc =
      P->grad_sc ? (P->grad_sc + (P->grad_sc_per_shot ? shot_off : 0))
                 : nullptr;

  T const dt2 = P->dt2, sr = P->sr;
  int32_t const mode = P->mode;
  int32_t const do_gv = P->do_grad_v && gv != nullptr;
  int32_t const do_gsc = P->do_grad_sc && gsc != nullptr;
  int64_t const dy_len = y1 - y0;

  for (int64_t r = r_begin; r < r_end; ++r) {
    int64_t const z = z0 + r / dy_len;
    int64_t const y = y0 + r % dy_len;
    int64_t const row = z * sz + y * sy;

    if (mode == 0) {
      if (do_gv && ws) {
#pragma omp simd
        for (int64_t x = x0; x < x1; ++x) {
          int64_t const i = row + x;
          T const vs = v[i], u = wfc_bg[i];
          q_bg[i] = vs * vs * dt2 * u;
          gv[i] += u * ws[i] * sr;
        }
      } else {
#pragma omp simd
        for (int64_t x = x0; x < x1; ++x) {
          int64_t const i = row + x;
          T const vs = v[i];
          q_bg[i] = vs * vs * dt2 * wfc_bg[i];
        }
      }
    } else if (mode == 1) {
      if (do_gsc && ws) {
#pragma omp simd
        for (int64_t x = x0; x < x1; ++x) {
          int64_t const i = row + x;
          T const vs = v[i], u = wfc_bg[i];
          q_bg[i] = vs * vs * dt2 * u;
          gsc[i] += T(2) * vs * dt2 * u * ws[i] * sr;
        }
      } else {
#pragma omp simd
        for (int64_t x = x0; x < x1; ++x) {
          int64_t const i = row + x;
          T const vs = v[i];
          q_bg[i] = vs * vs * dt2 * wfc_bg[i];
        }
      }
    } else if (sc && wfc_sc && q_sc) {
#pragma omp simd
      for (int64_t x = x0; x < x1; ++x) {
        int64_t const i = row + x;
        T const vs = v[i], s_val = sc[i];
        T const u_bg = wfc_bg[i], u_sc = wfc_sc[i];
        T const v2dt2 = vs * vs * dt2;
        q_sc[i] = v2dt2 * u_sc;
        q_bg[i] = v2dt2 * u_bg + T(2) * vs * dt2 * s_val * u_sc;
      }
      if (do_gv && ws) {
#pragma omp simd
        for (int64_t x = x0; x < x1; ++x) {
          int64_t const i = row + x;
          T const vs = v[i], s_val = sc[i];
          T const u_bg = wfc_bg[i], u_sc = wfc_sc[i];
          T const wsc_val = wsc ? wsc[i] : T(0);
          gv[i] += (T(2) * vs * dt2 * (u_bg * ws[i] + u_sc * wsc_val) +
                    T(2) * s_val * dt2 * u_sc * ws[i]) *
                   sr;
        }
      }
      if (do_gsc && ws) {
#pragma omp simd
        for (int64_t x = x0; x < x1; ++x) {
          int64_t const i = row + x;
          gsc[i] += T(2) * v[i] * dt2 * wfc_sc[i] * ws[i] * sr;
        }
      }
    }
  }
}

/* ---- 2. Acoustic family pointwise C_p^T, C_v^T, psi_adj ----------------- */
template <typename T>
DW_HOST_DEVICE void acoustic_bwd_prep_p_rows(
    const DwAcousticBwdPrepPParams<T>* P, int64_t shot_idx, int64_t r_begin,
    int64_t r_end, T* gar_loc) {
  int64_t const ny = P->ny, nx = P->nx;
  int64_t const sy = nx, sz = ny * nx;
  int64_t const shot_numel = P->shot_numel;
  int64_t const shot_off = shot_idx * shot_numel;
  int64_t const r_lstride = P->n_shots * shot_numel;
  int64_t const z0 = P->z0, y0 = P->y0, y1 = P->y1, x0 = P->x0, x1 = P->x1;
  int64_t const dy_len = y1 - y0;

  const T* DW_RESTRICT const pa = P->p_adj + shot_off;
  const T* DW_RESTRICT const p2 = P->p2_adj ? (P->p2_adj + shot_off) : nullptr;
  T* DW_RESTRICT const rmem = P->rmem_adj ? (P->rmem_adj + shot_off) : nullptr;
  T* DW_RESTRICT const db0 = P->dbar0 + shot_off;
  T* DW_RESTRICT const db1 = P->dbar1 ? (P->dbar1 + shot_off) : nullptr;
  const T* DW_RESTRICT const m0 = P->m0 + (P->m0_batched ? shot_off : 0);
  const T* DW_RESTRICT const m1 =
      P->m1 ? (P->m1 + ((P->m1_batched && P->mode != 3) ? shot_off : 0))
            : nullptr;
  const T* DW_RESTRICT const m2 =
      P->m2 ? (P->m2 + ((P->m2_batched && P->mode != 3) ? shot_off : 0))
            : nullptr;
  const T* DW_RESTRICT const st0 = P->st0 ? (P->st0 + shot_off) : nullptr;
  const T* DW_RESTRICT const st1 = P->st1 ? (P->st1 + shot_off) : nullptr;
  const T* DW_RESTRICT const st2 = P->st2 ? (P->st2 + shot_off) : nullptr;
  T* DW_RESTRICT const gm0 =
      P->gm0 ? (P->gm0 + (P->gm0_per_shot ? shot_off : 0)) : nullptr;
  T* DW_RESTRICT const gm1 =
      P->gm1 ? (P->gm1 + ((P->gm1_per_shot && P->mode != 3) ? shot_off : 0))
             : nullptr;
  T* DW_RESTRICT const gm2 =
      P->gm2 ? (P->gm2 + ((P->gm2_per_shot && P->mode != 3) ? shot_off : 0))
             : nullptr;

  T const dt = P->dt, half_dt = T(0.5) * P->dt, sr = P->sr;
  int32_t const mode = P->mode, ndim = P->ndim, n_mech = P->n_mech,
                ar_1d = P->ar_is_1d;
  int const do0 = P->do_gm0 && gm0 != nullptr;
  int const do1 = P->do_gm1 && gm1 != nullptr;
  int const do2 = P->do_gm2 && gm2 != nullptr;

  alignas(64) T beff_buf[DW_TILE_X];
  for (int64_t r = r_begin; r < r_end; ++r) {
    int64_t const z = z0 + r / dy_len;
    int64_t const y = y0 + r % dy_len;
    int64_t const row = z * sz + y * sy;

    if (mode == 0 || mode == 1) {
      T* DW_RESTRICT const gm =
          (mode == 0) ? (do0 ? gm0 : nullptr) : (do1 ? gm1 : nullptr);
      if (gm && st0) {
#pragma omp simd
        for (int64_t x = x0; x < x1; ++x) {
          int64_t const i = row + x;
          T d_adj, g_k;
          dw::phys::dw_phys_acoustic_iso_adj(dt, m0[i], pa[i], d_adj);
          dw::phys::dw_phys_acoustic_iso_grad(dt, pa[i], st0[i], g_k);
          db0[i] = d_adj;
          gm[i] += g_k * sr;
        }
      } else {
#pragma omp simd
        for (int64_t x = x0; x < x1; ++x) {
          int64_t const i = row + x;
          T d_adj;
          dw::phys::dw_phys_acoustic_iso_adj(dt, m0[i], pa[i], d_adj);
          db0[i] = d_adj;
        }
      }
    } else if (mode == 2 && m1 && p2 && db1) {
#pragma omp simd
      for (int64_t x = x0; x < x1; ++x) {
        int64_t const i = row + x;
        T d_bg, d_sc, d_bg_from_sc;
        dw::phys::dw_phys_acoustic_iso_adj(dt, m0[i], pa[i], d_bg);
        dw::phys::dw_phys_acoustic_born_sc_adj(dt, m0[i], m1[i], p2[i], d_sc,
                                               d_bg_from_sc);
        db1[i] = d_sc;
        db0[i] = d_bg + d_bg_from_sc;
      }
      if (do0 && st0 && st1) {
#pragma omp simd
        for (int64_t x = x0; x < x1; ++x) {
          int64_t const i = row + x;
          gm0[i] -= dt * (pa[i] * st0[i] + p2[i] * st1[i]) * sr;
        }
      }
      if (do1 && st0) {
#pragma omp simd
        for (int64_t x = x0; x < x1; ++x) {
          int64_t const i = row + x;
          gm1[i] -= dt * p2[i] * st0[i] * sr;
        }
      }
    } else if (mode == 3) {
      for (int64_t xb = x0; xb < x1; xb += DW_TILE_X) {
        int64_t const n = (xb + DW_TILE_X < x1) ? DW_TILE_X : (x1 - xb);
        int64_t const r0 = row + xb;
        if (do0 && st0) {
#pragma omp simd
          for (int64_t k = 0; k < n; ++k) {
            int64_t const i = r0 + k;
            T const pbar = pa[i];
            beff_buf[k] = -dt * m0[i] * pbar;
            gm0[i] -= dt * pbar * st0[i] * sr;
          }
        } else {
#pragma omp simd
          for (int64_t k = 0; k < n; ++k) {
            int64_t const i = r0 + k;
            beff_buf[k] = -dt * m0[i] * pa[i];
          }
        }
        for (int32_t l = 0; l < n_mech; ++l) {
          T* DW_RESTRICT const rl = rmem + (int64_t)l * r_lstride + r0;
          const T* DW_RESTRICT const c2l_p =
              m1 + (int64_t)l * (P->m1_batched ? r_lstride : shot_numel) +
              (P->m1_batched ? shot_off : 0) + r0;
          T* DW_RESTRICT const gc2l_p =
              (do1 && st0)
                  ? (gm1 +
                     (int64_t)l * (P->gm1_per_shot ? r_lstride : shot_numel) +
                     (P->gm1_per_shot ? shot_off : 0) + r0)
                  : nullptr;
          const T* DW_RESTRICT const rsl =
              (do2 && l < DW_MAX_MECH_C && P->r_stores[l])
                  ? (P->r_stores[l] + shot_off + r0)
                  : nullptr;
          const T* DW_RESTRICT const arl_p =
              ar_1d ? nullptr
                    : (m2 +
                       (int64_t)l * (P->m2_batched ? r_lstride : shot_numel) +
                       (P->m2_batched ? shot_off : 0) + r0);
          T const ar_sc = ar_1d ? m2[l] : T(0);
          T* DW_RESTRICT const gar_p =
              (rsl && !ar_1d)
                  ? (gm2 +
                     (int64_t)l * (P->gm2_per_shot ? r_lstride : shot_numel) +
                     (P->gm2_per_shot ? shot_off : 0) + r0)
                  : nullptr;
          T gar_sum = T(0);
#pragma omp simd reduction(+ : gar_sum)
          for (int64_t k = 0; k < n; ++k) {
            T r_bar = rl[k], c2w = T(0), w_out = T(0);
            T const arl = ar_1d ? ar_sc : arl_p[k];
            dw::phys::dw_phys_gsls_acoustic_step_adj(
                half_dt, arl, c2l_p[k], pa[r0 + k], r_bar, c2w, w_out);
            rl[k] = r_bar;
            beff_buf[k] -= c2w;
            if (gc2l_p) gc2l_p[k] -= w_out * st0[r0 + k] * sr;
            if (rsl) {
              T const gval = w_out * rsl[k] * sr;
              if (ar_1d)
                gar_sum += gval;
              else
                gar_p[k] += gval;
            }
          }
          if (rsl && ar_1d) gar_loc[l] += gar_sum;
        }
#pragma omp simd
        for (int64_t k = 0; k < n; ++k) db0[r0 + k] = beff_buf[k];
      }
    } else if (m1 && m2 && p2 && db1) {
#pragma omp simd
      for (int64_t x = x0; x < x1; ++x) {
        int64_t const i = row + x;
        T dv_adj, dh_adj;
        dw::phys::dw_phys_acoustic_vti_adj(dt, m0[i], m1[i], m2[i], pa[i],
                                           p2[i], dv_adj, dh_adj);
        db0[i] = dv_adj;
        db1[i] = dh_adj;
      }
      if (do0 || do1 || do2) {
        const T* DW_RESTRICT const e_ax_p = (ndim == 3) ? st0 : st1;
        const T* DW_RESTRICT const e_tr0_p = (ndim == 3) ? st1 : st2;
        const T* DW_RESTRICT const e_tr1_p = (ndim == 3) ? st2 : nullptr;
#pragma omp simd
        for (int64_t x = x0; x < x1; ++x) {
          int64_t const i = row + x;
          T const e_ax = e_ax_p ? e_ax_p[i] : T(0);
          T const e_tr =
              (e_tr0_p ? e_tr0_p[i] : T(0)) + (e_tr1_p ? e_tr1_p[i] : T(0));
          T g11 = T(0), g13 = T(0), g33 = T(0);
          dw::phys::dw_phys_acoustic_vti_grad(dt, pa[i], p2[i], e_ax, e_tr, g11,
                                              g13, g33);
          if (do0 && e_tr0_p) gm0[i] += g11 * sr;
          if (do1 && e_ax_p && e_tr0_p) gm1[i] += g13 * sr;
          if (do2 && e_ax_p) gm2[i] += g33 * sr;
        }
      }
    }
  }
}

template <typename T>
DW_HOST_DEVICE void acoustic_bwd_prep_v_rows(
    const DwAcousticBwdPrepVParams<T>* P, int64_t shot_idx, int64_t r_begin,
    int64_t r_end) {
  int64_t const ny = P->ny, nx = P->nx;
  int64_t const sy = nx, sz = ny * nx;
  int64_t const shot_off = shot_idx * P->shot_numel;
  int64_t const z0 = P->z0, y0 = P->y0, y1 = P->y1, x0 = P->x0, x1 = P->x1;
  int64_t const dy_len = y1 - y0;

  const T* DW_RESTRICT const va = P->v_adj + shot_off;
  const T* DW_RESTRICT const vsc =
      P->v_sc_adj ? (P->v_sc_adj + shot_off) : nullptr;
  T* DW_RESTRICT const bb = P->bbar + shot_off;
  T* DW_RESTRICT const bbsc = P->bbar_sc ? (P->bbar_sc + shot_off) : nullptr;
  const T* DW_RESTRICT const b = P->buoy + (P->b_batched ? shot_off : 0);
  const T* DW_RESTRICT const db =
      P->dbuoy ? (P->dbuoy + (P->db_batched ? shot_off : 0)) : nullptr;
  const T* DW_RESTRICT const bst = P->bst ? (P->bst + shot_off) : nullptr;
  const T* DW_RESTRICT const bstsc =
      P->bst_sc ? (P->bst_sc + shot_off) : nullptr;
  T* DW_RESTRICT const gb =
      P->grad_b ? (P->grad_b + (P->gb_per_shot ? shot_off : 0)) : nullptr;
  T* DW_RESTRICT const gdb =
      P->grad_db ? (P->grad_db + (P->gdb_per_shot ? shot_off : 0)) : nullptr;
  T const s_dt = P->s_dt, sr = P->sr;
  int32_t const mode = P->mode;
  int const do_gb = P->do_gb && gb != nullptr && bst != nullptr;
  int const do_gdb = P->do_gdb && gdb != nullptr && bst != nullptr;

  for (int64_t r = r_begin; r < r_end; ++r) {
    int64_t const z = z0 + r / dy_len;
    int64_t const y = y0 + r % dy_len;
    int64_t const row = z * sz + y * sy;

    if (mode == 0 || mode == 1) {
      T* DW_RESTRICT const g =
          (mode == 0) ? (do_gb ? gb : nullptr) : (do_gdb ? gdb : nullptr);
      if (g) {
#pragma omp simd
        for (int64_t x = x0; x < x1; ++x) {
          int64_t const i = row + x;
          T dp_adj, g_b;
          dw::phys::dw_phys_staggered_vel_adj(s_dt, b[i], va[i], dp_adj);
          dw::phys::dw_phys_staggered_vel_grad(s_dt, va[i], bst[i], g_b);
          bb[i] = dp_adj;
          g[i] += g_b * sr;
        }
      } else {
#pragma omp simd
        for (int64_t x = x0; x < x1; ++x) {
          int64_t const i = row + x;
          T dp_adj;
          dw::phys::dw_phys_staggered_vel_adj(s_dt, b[i], va[i], dp_adj);
          bb[i] = dp_adj;
        }
      }
    } else if (db && vsc && bbsc) {
#pragma omp simd
      for (int64_t x = x0; x < x1; ++x) {
        int64_t const i = row + x;
        T d_bg, d_sc, d_bg_sc;
        dw::phys::dw_phys_staggered_vel_adj(s_dt, b[i], va[i], d_bg);
        dw::phys::dw_phys_staggered_vel_born_sc_adj(s_dt, b[i], db[i], vsc[i],
                                                    d_sc, d_bg_sc);
        bbsc[i] = d_sc;
        bb[i] = d_bg + d_bg_sc;
      }
      if (do_gb && bstsc) {
#pragma omp simd
        for (int64_t x = x0; x < x1; ++x) {
          int64_t const i = row + x;
          gb[i] += s_dt * (va[i] * bst[i] + vsc[i] * bstsc[i]) * sr;
        }
      }
      if (do_gdb) {
#pragma omp simd
        for (int64_t x = x0; x < x1; ++x) {
          int64_t const i = row + x;
          gdb[i] += s_dt * vsc[i] * bst[i] * sr;
        }
      }
    }
  }
}

template <typename T>
DW_HOST_DEVICE void acoustic_bwd_psi_rows(const DwAcousticBwdPsiParams<T>* P,
                                          int64_t shot_idx, int64_t r_begin,
                                          int64_t r_end) {
  int64_t const ny = P->ny, nx = P->nx;
  int64_t const sy = nx, sz = ny * nx;
  int64_t const shot_off = shot_idx * P->shot_numel;
  int64_t const z0 = P->z0, y0 = P->y0, y1 = P->y1, x0 = P->x0, x1 = P->x1;
  int64_t const dy_len = y1 - y0;
  int64_t const pz0 = P->pml_z0, pz1 = P->pml_z1;
  int64_t const py0 = P->pml_y0, py1 = P->pml_y1;
  int64_t const px0 = P->pml_x0, px1 = P->pml_x1;
  int32_t const ndim = P->ndim, axis = P->axis, is_mpml = P->is_mpml;

  T* DW_RESTRICT const psi = P->psi + shot_idx * P->slab.shot_numel[axis];
  const T* DW_RESTRICT const bbar = P->bbar + shot_off;
  const T* DW_RESTRICT const ah = P->ah;
  int64_t const x_lo = (px0 > x0) ? (px0 < x1 ? px0 : x1) : x0;
  int64_t const x_hi = (px1 > x_lo) ? (px1 < x1 ? px1 : x1) : x_lo;

  for (int64_t r = r_begin; r < r_end; ++r) {
    int64_t const z = z0 + r / dy_len;
    int64_t const y = y0 + r % dy_len;
    int64_t const row = z * sz + y * sy;
    int const in_z = (ndim >= 3) && (z < pz0 || z >= pz1);
    int const in_y = (ndim >= 2) && (y < py0 || y >= py1);
    if (!is_mpml && ((axis == 0 && !in_z) || (axis == 1 && !in_y))) continue;
    if (!is_mpml && axis != 2) {
      T const a0 = ah[axis == 0 ? z : y];
      int64_t const row_s = dw_slab_row_base(P->slab, axis, z, y, 0, ny, nx);
#pragma omp simd
      for (int64_t x = x0; x < x1; ++x) {
        int64_t const i = row + x;
        int64_t const si = row_s + x;
        psi[si] = a0 * (psi[si] + bbar[i]);
      }
    } else if (!is_mpml) {
      int64_t const row_lo =
          (x0 < x_lo) ? dw_slab_row_base(P->slab, 2, z, y, x0, ny, nx) : 0;
#pragma omp simd
      for (int64_t x = x0; x < x_lo; ++x) {
        int64_t const i = row + x;
        int64_t const si = row_lo + x;
        psi[si] = ah[x] * (psi[si] + bbar[i]);
      }
      int64_t const row_hi =
          (x_hi < x1) ? dw_slab_row_base(P->slab, 2, z, y, x_hi, ny, nx) : 0;
#pragma omp simd
      for (int64_t x = x_hi; x < x1; ++x) {
        int64_t const i = row + x;
        int64_t const si = row_hi + x;
        psi[si] = ah[x] * (psi[si] + bbar[i]);
      }
    } else if (in_z || in_y) {
#pragma omp simd
      for (int64_t x = x0; x < x1; ++x) {
        int64_t const i = row + x;
        psi[i] = ah[i] * (psi[i] + bbar[i]);
      }
    } else {
#pragma omp simd
      for (int64_t x = x0; x < x_lo; ++x) {
        int64_t const i = row + x;
        psi[i] = ah[i] * (psi[i] + bbar[i]);
      }
#pragma omp simd
      for (int64_t x = x_hi; x < x1; ++x) {
        int64_t const i = row + x;
        psi[i] = ah[i] * (psi[i] + bbar[i]);
      }
    }
  }
}

/* ---- 3. Elastic family L1-tiled AVX2 SIMD C_s^T & C_v^T ----------------- *
 * Every mode, ndim, and X-PML segment is hoisted outside `#pragma omp simd`
 * so GCC/Clang emit pure 8-wide AVX2+FMA / 16-wide AVX-512 instructions!
 */
template <typename T>
DW_HOST_DEVICE void apply_pml_combine_tile(
    T* DW_RESTRICT q_out, T* DW_RESTRICT mem, const T* DW_RESTRICT db,
    const T* DW_RESTRICT a_prof, const T* DW_RESTRICT b_prof, int64_t r0,
    int64_t m0, int64_t xb, int64_t n, int64_t coord_zy, int axis, int is_mpml,
    int pml_active) {
  if (!pml_active) {
#pragma omp simd
    for (int64_t k = 0; k < n; ++k) q_out[r0 + k] = db[k];
  } else if (!is_mpml && axis != 2) {
    T const a0 = a_prof[coord_zy], b0 = b_prof[coord_zy];
#pragma omp simd
    for (int64_t k = 0; k < n; ++k) {
      int64_t const i = r0 + k;
      int64_t const mi = m0 + k;
      T const t0 = db[k] + mem[mi];
      q_out[i] = db[k] + b0 * t0;
      mem[mi] = a0 * t0;
    }
  } else if (!is_mpml) {
#pragma omp simd
    for (int64_t k = 0; k < n; ++k) {
      int64_t const i = r0 + k;
      int64_t const mi = m0 + k;
      T const a0 = a_prof[xb + k], b0 = b_prof[xb + k];
      T const t0 = db[k] + mem[mi];
      q_out[i] = db[k] + b0 * t0;
      mem[mi] = a0 * t0;
    }
  } else {
#pragma omp simd
    for (int64_t k = 0; k < n; ++k) {
      int64_t const i = r0 + k;
      T const a0 = a_prof[i], b0 = b_prof[i];
      T const t0 = db[k] + mem[i];
      q_out[i] = db[k] + b0 * t0;
      mem[i] = a0 * t0;
    }
  }
}

template <typename T>
DW_HOST_DEVICE void elastic_bwd_prep_norm_rows(
    const DwElasticBwdPrepNormParams<T>* P, int64_t shot_idx, int64_t r_begin,
    int64_t r_end, T* gar_k_loc, T* gar_s_loc) {
  int64_t const ny = P->ny, nx = P->nx;
  int64_t const sy = nx, sz = ny * nx;
  int64_t const shot_numel = P->shot_numel;
  int64_t const shot_off = shot_idx * shot_numel;
  int64_t const r_lstride = P->n_shots * shot_numel;
  int64_t const z0 = P->z0, y0 = P->y0, y1 = P->y1, x0 = P->x0, x1 = P->x1;
  int64_t const dy_len = y1 - y0;
  int32_t const ndim = P->ndim, mode = P->mode, is_mpml = P->is_mpml;
  int32_t const n_mech = P->n_mech, ar_1d = P->ar_is_1d;
  int const ax_start = 3 - ndim;
  T const dt = P->dt, half_dt = T(0.5) * dt, sr = P->sr;
  T const one_third = T(1.0 / 3.0);
  uint32_t const mb = P->m_batched_mask, gps = P->gm_per_shot_mask,
                 ga = P->gm_active_mask;

  auto mptr = [&](int k) -> const T* {
    return P->m[k] ? (P->m[k] + (((mb >> k) & 1u) ? shot_off : 0)) : nullptr;
  };
  auto gmptr = [&](int k) -> T* {
    return (((ga >> k) & 1u) && P->gm[k])
               ? (P->gm[k] + (((gps >> k) & 1u) ? shot_off : 0))
               : nullptr;
  };

  const T* DW_RESTRICT const szz = P->s[0] ? (P->s[0] + shot_off) : nullptr;
  const T* DW_RESTRICT const syy = P->s[1] ? (P->s[1] + shot_off) : nullptr;
  const T* DW_RESTRICT const sxx = P->s[2] + shot_off;
  const T* DW_RESTRICT const ezp = P->st[0] ? (P->st[0] + shot_off) : nullptr;
  const T* DW_RESTRICT const eyp = P->st[1] ? (P->st[1] + shot_off) : nullptr;
  const T* DW_RESTRICT const exp_ = P->st[2] ? (P->st[2] + shot_off) : nullptr;
  T* DW_RESTRICT const qz = P->q[0] ? (P->q[0] + shot_off) : nullptr;
  T* DW_RESTRICT const qy = P->q[1] ? (P->q[1] + shot_off) : nullptr;
  T* DW_RESTRICT const qx = P->q[2] + shot_off;
  int64_t const shot_off_z = shot_idx * P->slab.shot_numel[0];
  int64_t const shot_off_y = shot_idx * P->slab.shot_numel[1];
  int64_t const shot_off_x = shot_idx * P->slab.shot_numel[2];
  T* DW_RESTRICT const mvz = P->mv[0] ? (P->mv[0] + shot_off_z) : nullptr;
  T* DW_RESTRICT const mvy = P->mv[1] ? (P->mv[1] + shot_off_y) : nullptr;
  T* DW_RESTRICT const mvx = P->mv[2] + shot_off_x;

  int64_t const px0 = P->pml_lo[2], px1 = P->pml_hi[2];
  DwXSeg const xs = dw_make_xseg(x0, x1, px0, px1);

  alignas(64) T dbz[DW_TILE_X];
  alignas(64) T dby[DW_TILE_X];
  alignas(64) T dbx[DW_TILE_X];
  alignas(64) T dbz_sc[DW_TILE_X];
  alignas(64) T dby_sc[DW_TILE_X];
  alignas(64) T dbx_sc[DW_TILE_X];

  for (int64_t r = r_begin; r < r_end; ++r) {
    int64_t const z = z0 + r / dy_len;
    int64_t const y = y0 + r % dy_len;
    int64_t const row = z * sz + y * sy;
    int const in_z = (ndim >= 3) && (z < P->pml_lo[0] || z >= P->pml_hi[0]);
    int const in_y = (ndim >= 2) && (y < P->pml_lo[1] || y >= P->pml_hi[1]);

    for (int seg = 0; seg < 3; ++seg) {
      int64_t const xs0 = xs.lo[seg], xs1 = xs.hi[seg];
      if (xs0 >= xs1) continue;
      int const in_x = xs.pml[seg];
      int const pz = is_mpml ? (in_z || in_y || in_x) : in_z;
      int const py = is_mpml ? (in_z || in_y || in_x) : in_y;
      int const px = is_mpml ? (in_z || in_y || in_x) : in_x;

      for (int64_t xb = xs0; xb < xs1; xb += DW_TILE_X) {
        int64_t const n = (xb + DW_TILE_X < xs1) ? DW_TILE_X : (xs1 - xb);
        int64_t const r0 = row + xb;

        if (mode == 0 || mode == 1) {
          const T* DW_RESTRICT const lam = mptr(0);
          const T* DW_RESTRICT const mu = mptr(1);
          int const g0 = (mode == 0) ? 0 : 2;
          int const g1 = (mode == 0) ? 1 : 3;
          T* DW_RESTRICT const glam = gmptr(g0);
          T* DW_RESTRICT const gmu = gmptr(g1);
          if (ndim == 3) {
#pragma omp simd
            for (int64_t k = 0; k < n; ++k) {
              int64_t const i = r0 + k;
              dw::phys::dw_phys_elastic_iso_norm_3d_adj(dt, lam[i], mu[i],
                                                        szz[i], syy[i], sxx[i],
                                                        dbz[k], dby[k], dbx[k]);
            }
            if ((glam || gmu) && ezp && eyp && exp_) {
#pragma omp simd
              for (int64_t k = 0; k < n; ++k) {
                int64_t const i = r0 + k;
                T g_lam, gm;
                dw::phys::dw_phys_elastic_iso_norm_3d_grad(
                    dt, szz[i], syy[i], sxx[i], ezp[i], eyp[i], exp_[i], g_lam,
                    gm);
                if (glam) glam[i] += g_lam * sr;
                if (gmu) gmu[i] += gm * sr;
              }
            } else if (glam && !gmu && ezp) {
#pragma omp simd
              for (int64_t k = 0; k < n; ++k) {
                int64_t const i = r0 + k;
                glam[i] += dt * (szz[i] + syy[i] + sxx[i]) * ezp[i] * sr;
              }
            }
          } else if (ndim == 2) {
#pragma omp simd
            for (int64_t k = 0; k < n; ++k) {
              int64_t const i = r0 + k;
              dw::phys::dw_phys_elastic_iso_norm_2d_adj(
                  dt, lam[i], mu[i], syy[i], sxx[i], dby[k], dbx[k]);
            }
            if ((glam || gmu) && eyp && exp_) {
#pragma omp simd
              for (int64_t k = 0; k < n; ++k) {
                int64_t const i = r0 + k;
                T g_lam, gm;
                dw::phys::dw_phys_elastic_iso_norm_2d_grad(
                    dt, syy[i], sxx[i], eyp[i], exp_[i], g_lam, gm);
                if (glam) glam[i] += g_lam * sr;
                if (gmu) gmu[i] += gm * sr;
              }
            } else if (glam && !gmu && eyp) {
#pragma omp simd
              for (int64_t k = 0; k < n; ++k) {
                int64_t const i = r0 + k;
                glam[i] += dt * (syy[i] + sxx[i]) * eyp[i] * sr;
              }
            }
          } else {
#pragma omp simd
            for (int64_t k = 0; k < n; ++k) {
              int64_t const i = r0 + k;
              dw::phys::dw_phys_elastic_iso_norm_1d_adj(dt, lam[i], mu[i],
                                                        sxx[i], dbx[k]);
            }
            if ((glam || gmu) && exp_) {
#pragma omp simd
              for (int64_t k = 0; k < n; ++k) {
                int64_t const i = r0 + k;
                T g_lam, gm;
                dw::phys::dw_phys_elastic_iso_norm_1d_grad(dt, sxx[i], exp_[i],
                                                           g_lam, gm);
                if (glam) glam[i] += g_lam * sr;
                if (gmu) gmu[i] += gm * sr;
              }
            }
          }
        } else if (mode == 2) {
          const T* DW_RESTRICT const lam = mptr(0);
          const T* DW_RESTRICT const mu = mptr(1);
          const T* DW_RESTRICT const dlam = mptr(2);
          const T* DW_RESTRICT const dmu = mptr(3);
          const T* DW_RESTRICT const szz_sc =
              P->s_sc[0] ? (P->s_sc[0] + shot_off) : nullptr;
          const T* DW_RESTRICT const syy_sc =
              P->s_sc[1] ? (P->s_sc[1] + shot_off) : nullptr;
          const T* DW_RESTRICT const sxx_sc = P->s_sc[2] + shot_off;
          T* DW_RESTRICT const g0 = gmptr(0);
          T* DW_RESTRICT const g1 = gmptr(1);
          T* DW_RESTRICT const g2 = gmptr(2);
          T* DW_RESTRICT const g3 = gmptr(3);
          if (ndim == 3) {
#pragma omp simd
            for (int64_t k = 0; k < n; ++k) {
              int64_t const i = r0 + k;
              T bz0, by0, bx0, bz1, by1, bx1;
              dw::phys::dw_phys_elastic_iso_norm_3d_adj(
                  dt, lam[i], mu[i], szz[i], syy[i], sxx[i], bz0, by0, bx0);
              dw::phys::dw_phys_elastic_born_norm_3d_adj(
                  dt, lam[i], mu[i], dlam[i], dmu[i], szz_sc[i], syy_sc[i],
                  sxx_sc[i], dbz_sc[k], dby_sc[k], dbx_sc[k], bz1, by1, bx1);
              dbz[k] = bz0 + bz1;
              dby[k] = by0 + by1;
              dbx[k] = bx0 + bx1;
            }
            if (g0 || g1 || g2 || g3) {
              const T* DW_RESTRICT const ezs =
                  P->st_sc[0] ? (P->st_sc[0] + shot_off) : nullptr;
              const T* DW_RESTRICT const eys =
                  P->st_sc[1] ? (P->st_sc[1] + shot_off) : nullptr;
              const T* DW_RESTRICT const exs =
                  P->st_sc[2] ? (P->st_sc[2] + shot_off) : nullptr;
#pragma omp simd
              for (int64_t k = 0; k < n; ++k) {
                int64_t const i = r0 + k;
                T const sbg = szz[i] + syy[i] + sxx[i];
                T const ssc = szz_sc[i] + syy_sc[i] + sxx_sc[i];
                T const eb0 = ezp ? ezp[i] : T(0);
                T const eb1 = eyp ? eyp[i] : T(0);
                T const eb2 = exp_ ? exp_[i] : T(0);
                T const es0 = ezs ? ezs[i] : T(0);
                T const es1 = eys ? eys[i] : T(0);
                T const es2 = exs ? exs[i] : T(0);
                T const eb = eb0 + eb1 + eb2;
                T const es = es0 + es1 + es2;
                if (g0) g0[i] += dt * (sbg * eb + ssc * es) * sr;
                if (g1)
                  g1[i] +=
                      T(2) * dt *
                      (szz[i] * eb0 + syy[i] * eb1 + sxx[i] * eb2 +
                       szz_sc[i] * es0 + syy_sc[i] * es1 + sxx_sc[i] * es2) *
                      sr;
                if (g2) g2[i] += dt * ssc * eb * sr;
                if (g3)
                  g3[i] +=
                      T(2) * dt *
                      (szz_sc[i] * eb0 + syy_sc[i] * eb1 + sxx_sc[i] * eb2) *
                      sr;
              }
            }
          } else if (ndim == 2) {
#pragma omp simd
            for (int64_t k = 0; k < n; ++k) {
              int64_t const i = r0 + k;
              T by0, bx0, by1, bx1;
              dw::phys::dw_phys_elastic_iso_norm_2d_adj(
                  dt, lam[i], mu[i], syy[i], sxx[i], by0, bx0);
              dw::phys::dw_phys_elastic_born_norm_2d_adj(
                  dt, lam[i], mu[i], dlam[i], dmu[i], syy_sc[i], sxx_sc[i],
                  dby_sc[k], dbx_sc[k], by1, bx1);
              dby[k] = by0 + by1;
              dbx[k] = bx0 + bx1;
            }
            if (g0 || g1 || g2 || g3) {
              const T* DW_RESTRICT const eys =
                  P->st_sc[1] ? (P->st_sc[1] + shot_off) : nullptr;
              const T* DW_RESTRICT const exs =
                  P->st_sc[2] ? (P->st_sc[2] + shot_off) : nullptr;
#pragma omp simd
              for (int64_t k = 0; k < n; ++k) {
                int64_t const i = r0 + k;
                T const sbg = syy[i] + sxx[i];
                T const ssc = syy_sc[i] + sxx_sc[i];
                T const eb1 = eyp ? eyp[i] : T(0);
                T const eb2 = exp_ ? exp_[i] : T(0);
                T const es1 = eys ? eys[i] : T(0);
                T const es2 = exs ? exs[i] : T(0);
                T const eb = eb1 + eb2;
                T const es = es1 + es2;
                if (g0) g0[i] += dt * (sbg * eb + ssc * es) * sr;
                if (g1)
                  g1[i] += T(2) * dt *
                           (syy[i] * eb1 + sxx[i] * eb2 + syy_sc[i] * es1 +
                            sxx_sc[i] * es2) *
                           sr;
                if (g2) g2[i] += dt * ssc * eb * sr;
                if (g3)
                  g3[i] += T(2) * dt * (syy_sc[i] * eb1 + sxx_sc[i] * eb2) * sr;
              }
            }
          } else {
#pragma omp simd
            for (int64_t k = 0; k < n; ++k) {
              int64_t const i = r0 + k;
              T const lm = lam[i] + T(2) * mu[i];
              T const dlm = dlam[i] + T(2) * dmu[i];
              dbx_sc[k] = dt * lm * sxx_sc[i];
              dbx[k] = dt * (lm * sxx[i] + dlm * sxx_sc[i]);
            }
            if ((g0 || g1 || g2 || g3) && exp_) {
              const T* DW_RESTRICT const exs =
                  P->st_sc[2] ? (P->st_sc[2] + shot_off) : nullptr;
#pragma omp simd
              for (int64_t k = 0; k < n; ++k) {
                int64_t const i = r0 + k;
                T const es = exs ? exs[i] : T(0);
                if (g0) g0[i] += dt * (sxx[i] * exp_[i] + sxx_sc[i] * es) * sr;
                if (g1)
                  g1[i] += T(2) * dt * (sxx[i] * exp_[i] + sxx_sc[i] * es) * sr;
                if (g2) g2[i] += dt * sxx_sc[i] * exp_[i] * sr;
                if (g3) g3[i] += T(2) * dt * sxx_sc[i] * exp_[i] * sr;
              }
            }
          }
        } else if (mode == 3) {
          if (ndim == 3) {
            const T* DW_RESTRICT const c00 = mptr(0);
            const T* DW_RESTRICT const c01 = mptr(1);
            const T* DW_RESTRICT const c02 = mptr(2);
            const T* DW_RESTRICT const c10 = mptr(3);
            const T* DW_RESTRICT const c11 = mptr(4);
            const T* DW_RESTRICT const c12 = mptr(5);
            const T* DW_RESTRICT const c20 = mptr(6);
            const T* DW_RESTRICT const c21 = mptr(7);
            const T* DW_RESTRICT const c22 = mptr(8);
            if (!szz || !syy) continue;
#pragma omp simd
            for (int64_t k = 0; k < n; ++k) {
              int64_t const i = r0 + k;
              T const szv = szz[i], syv = syy[i], sxv = sxx[i];
              dbz[k] = dt * (c00[i] * szv + c10[i] * syv + c20[i] * sxv);
              dby[k] = dt * (c01[i] * szv + c11[i] * syv + c21[i] * sxv);
              dbx[k] = dt * (c02[i] * szv + c12[i] * syv + c22[i] * sxv);
            }
          } else {
            const T* DW_RESTRICT const c11 = mptr(4);
            const T* DW_RESTRICT const c12 = mptr(5);
            const T* DW_RESTRICT const c21 = mptr(7);
            const T* DW_RESTRICT const c22 = mptr(8);
            if (!syy) continue;
#pragma omp simd
            for (int64_t k = 0; k < n; ++k) {
              int64_t const i = r0 + k;
              T const syv = syy[i], sxv = sxx[i];
              dby[k] = dt * (c11[i] * syv + c21[i] * sxv);
              dbx[k] = dt * (c12[i] * syv + c22[i] * sxv);
            }
          }
          if (ga) {
            for (int row_i = ax_start; row_i < 3; ++row_i) {
              const T* DW_RESTRICT const si = P->s[row_i] + shot_off;
              for (int col_j = ax_start; col_j < 3; ++col_j) {
                int const idx_c = row_i * 3 + col_j;
                T* DW_RESTRICT const gc = gmptr(idx_c);
                const T* DW_RESTRICT const ej =
                    P->st[col_j] ? (P->st[col_j] + shot_off) : nullptr;
                if (gc && ej) {
#pragma omp simd
                  for (int64_t k = 0; k < n; ++k) {
                    int64_t const i = r0 + k;
                    gc[i] += dt * si[i] * ej[i] * sr;
                  }
                }
              }
            }
          }
        } else if (mode == 4) {
          const T* DW_RESTRICT const c11 = mptr(0);
          const T* DW_RESTRICT const c12 = mptr(1);
          const T* DW_RESTRICT const c13 = mptr(2);
          const T* DW_RESTRICT const c33 = mptr(3);
          T* DW_RESTRICT const g11 = gmptr(0);
          T* DW_RESTRICT const g12 = gmptr(1);
          T* DW_RESTRICT const g13 = gmptr(2);
          T* DW_RESTRICT const g33 = gmptr(3);
          if (ndim == 3) {
#pragma omp simd
            for (int64_t k = 0; k < n; ++k) {
              int64_t const i = r0 + k;
              dw::phys::dw_phys_elastic_vti_norm_3d_adj(
                  dt, c11[i], c12[i], c13[i], c33[i], szz[i], syy[i], sxx[i],
                  dbz[k], dby[k], dbx[k]);
            }
            if ((g11 || g12 || g13 || g33) && ezp && eyp && exp_) {
#pragma omp simd
              for (int64_t k = 0; k < n; ++k) {
                int64_t const i = r0 + k;
                T v11, v12, v13, v33;
                dw::phys::dw_phys_elastic_vti_norm_3d_grad(
                    dt, szz[i], syy[i], sxx[i], ezp[i], eyp[i], exp_[i], v11,
                    v12, v13, v33);
                if (g11) g11[i] += v11 * sr;
                if (g12) g12[i] += v12 * sr;
                if (g13) g13[i] += v13 * sr;
                if (g33) g33[i] += v33 * sr;
              }
            }
          } else {
#pragma omp simd
            for (int64_t k = 0; k < n; ++k) {
              int64_t const i = r0 + k;
              dw::phys::dw_phys_elastic_vti_norm_2d_adj(
                  dt, c11[i], c13[i], c33[i], syy[i], sxx[i], dby[k], dbx[k]);
            }
            if ((g11 || g13 || g33) && eyp && exp_) {
#pragma omp simd
              for (int64_t k = 0; k < n; ++k) {
                int64_t const i = r0 + k;
                T v11, v13, v33;
                dw::phys::dw_phys_elastic_vti_norm_2d_grad(
                    dt, syy[i], sxx[i], eyp[i], exp_[i], v11, v13, v33);
                if (g11) g11[i] += v11 * sr;
                if (g13) g13[i] += v13 * sr;
                if (g33) g33[i] += v33 * sr;
              }
            }
          }
        } else {
          /* mode == 5: viscoelastic 1..L GSLS — fully L1-tiled AVX2 SIMD! */
          const T* DW_RESTRICT const m1k = mptr(0);
          const T* DW_RESTRICT const m1s = mptr(3);
          T* DW_RESTRICT const gm1k = gmptr(0);
          T* DW_RESTRICT const gm1s = gmptr(3);
          int const c2k_bat = (int)((mb >> 1) & 1u),
                    ark_bat = (int)((mb >> 2) & 1u);
          int const gc2k_ps = (int)((gps >> 1) & 1u),
                    gark_ps = (int)((gps >> 2) & 1u);
          int const do_gc2k = (int)((ga >> 1) & 1u) && (P->gm[1] != nullptr);
          int const do_gark = (int)((ga >> 2) & 1u) && (P->gm[2] != nullptr);
          int const c2s_bat = (int)((mb >> 4) & 1u),
                    ars_bat = (int)((mb >> 5) & 1u);
          int const gc2s_ps = (int)((gps >> 4) & 1u),
                    gars_ps = (int)((gps >> 5) & 1u);
          int const do_gc2s = (int)((ga >> 4) & 1u) && (P->gm[4] != nullptr);
          int const do_gars = (int)((ga >> 5) & 1u) && (P->gm[5] != nullptr);

          alignas(64) T gs_buf[DW_TILE_X];
          alignas(64) T th_buf[DW_TILE_X];
          alignas(64) T c2k_buf[DW_TILE_X];
          alignas(64) T sd1_buf[DW_TILE_X];
          alignas(64) T sd2_buf[DW_TILE_X];
          alignas(64) T ed1_buf[DW_TILE_X];
          alignas(64) T ed2_buf[DW_TILE_X];
          alignas(64) T c2s1_buf[DW_TILE_X];
          alignas(64) T c2s2_buf[DW_TILE_X];

          if (ndim == 3) {
            if (!szz || !syy) continue;
#pragma omp simd
            for (int64_t k = 0; k < n; ++k) {
              int64_t const i = r0 + k;
              T const szv = szz[i], syv = syy[i], sxv = sxx[i];
              T const gsum = szv + syv + sxv;
              gs_buf[k] = gsum;
              sd1_buf[k] = szv - sxv;
              sd2_buf[k] = syv - sxv;
              c2k_buf[k] = T(0);
              c2s1_buf[k] = T(0);
              c2s2_buf[k] = T(0);
              T const ez = ezp ? ezp[i] : T(0);
              T const ey = eyp ? eyp[i] : T(0);
              T const ex = exp_ ? exp_[i] : T(0);
              T const th = ez + ey + ex;
              th_buf[k] = th;
              T const e1 = ez - one_third * th;
              T const e2 = ey - one_third * th;
              ed1_buf[k] = e1;
              ed2_buf[k] = e2;
              if (gm1k) gm1k[i] += dt * gsum * th * sr;
              if (gm1s)
                gm1s[i] += dt * (szv * e1 + syv * e2 - sxv * (e1 + e2)) * sr;
            }
          } else {
            if (!syy) continue;
#pragma omp simd
            for (int64_t k = 0; k < n; ++k) {
              int64_t const i = r0 + k;
              T const syv = syy[i], sxv = sxx[i];
              T const gsum = syv + sxv;
              gs_buf[k] = gsum;
              sd1_buf[k] = syv;
              sd2_buf[k] = sxv;
              c2k_buf[k] = T(0);
              c2s1_buf[k] = T(0);
              c2s2_buf[k] = T(0);
              T const ey = eyp ? eyp[i] : T(0);
              T const ex = exp_ ? exp_[i] : T(0);
              T const th = ey + ex;
              th_buf[k] = th;
              T const e1 = ey - one_third * th;
              T const e2 = ex - one_third * th;
              ed1_buf[k] = e1;
              ed2_buf[k] = e2;
              if (gm1k) gm1k[i] += dt * gsum * th * sr;
              if (gm1s) gm1s[i] += dt * (syv * e1 + sxv * e2) * sr;
            }
          }

          /* Bulk relaxation mechanisms (vectorised SIMD over k!) */
          for (int32_t l = 0; l < n_mech; ++l) {
            T* DW_RESTRICT const rkl =
                P->r_k + (int64_t)l * r_lstride + shot_off + r0;
            const T* DW_RESTRICT const c2p =
                P->m[1] + (int64_t)l * (c2k_bat ? r_lstride : shot_numel) +
                (c2k_bat ? shot_off : 0) + r0;
            const T* DW_RESTRICT const arp =
                ar_1d ? nullptr
                      : (P->m[2] +
                         (int64_t)l * (ark_bat ? r_lstride : shot_numel) +
                         (ark_bat ? shot_off : 0) + r0);
            T const ar_sc = ar_1d ? P->m[2][l] : T(0);
            T* DW_RESTRICT const gc2p =
                do_gc2k ? (P->gm[1] +
                           (int64_t)l * (gc2k_ps ? r_lstride : shot_numel) +
                           (gc2k_ps ? shot_off : 0) + r0)
                        : nullptr;
            const T* DW_RESTRICT const rst =
                (do_gark && l < DW_MAX_MECH_C && P->r_st_k[l])
                    ? (P->r_st_k[l] + shot_off + r0)
                    : nullptr;
            T* DW_RESTRICT const garp =
                (rst && !ar_1d)
                    ? (P->gm[2] +
                       (int64_t)l * (gark_ps ? r_lstride : shot_numel) +
                       (gark_ps ? shot_off : 0) + r0)
                    : nullptr;
            T gar_sum = T(0);
#pragma omp simd reduction(+ : gar_sum)
            for (int64_t k = 0; k < n; ++k) {
              T rb = rkl[k], w_out = T(0);
              T const arl = ar_1d ? ar_sc : arp[k];
              dw::phys::dw_phys_gsls_elastic_step_adj(
                  half_dt, arl, c2p[k], gs_buf[k], rb, c2k_buf[k], w_out);
              rkl[k] = rb;
              if (gc2p) gc2p[k] -= th_buf[k] * w_out * sr;
              if (rst) {
                T const gv = rst[k] * w_out * sr;
                if (ar_1d)
                  gar_sum += gv;
                else
                  garp[k] += gv;
              }
            }
            if (rst && ar_1d) gar_k_loc[l] += gar_sum;
          }

          /* Deviatoric relaxation mechanisms (vectorised SIMD over k!) */
          for (int32_t l = 0; l < n_mech; ++l) {
            T* DW_RESTRICT const r1l =
                P->r_d1 + (int64_t)l * r_lstride + shot_off + r0;
            T* DW_RESTRICT const r2l =
                P->r_d2 + (int64_t)l * r_lstride + shot_off + r0;
            const T* DW_RESTRICT const c2p =
                P->m[4] + (int64_t)l * (c2s_bat ? r_lstride : shot_numel) +
                (c2s_bat ? shot_off : 0) + r0;
            const T* DW_RESTRICT const arp =
                ar_1d ? nullptr
                      : (P->m[5] +
                         (int64_t)l * (ars_bat ? r_lstride : shot_numel) +
                         (ars_bat ? shot_off : 0) + r0);
            T const ar_sc = ar_1d ? P->m[5][l] : T(0);
            T* DW_RESTRICT const gc2p =
                do_gc2s ? (P->gm[4] +
                           (int64_t)l * (gc2s_ps ? r_lstride : shot_numel) +
                           (gc2s_ps ? shot_off : 0) + r0)
                        : nullptr;
            const T* DW_RESTRICT const rs1 =
                (do_gars && l < DW_MAX_MECH_C && P->r_st_d1[l] && P->r_st_d2[l])
                    ? (P->r_st_d1[l] + shot_off + r0)
                    : nullptr;
            const T* DW_RESTRICT const rs2 =
                rs1 ? (P->r_st_d2[l] + shot_off + r0) : nullptr;
            T* DW_RESTRICT const garp =
                (rs1 && !ar_1d)
                    ? (P->gm[5] +
                       (int64_t)l * (gars_ps ? r_lstride : shot_numel) +
                       (gars_ps ? shot_off : 0) + r0)
                    : nullptr;
            T gar_sum = T(0);
#pragma omp simd reduction(+ : gar_sum)
            for (int64_t k = 0; k < n; ++k) {
              T rb1 = r1l[k], rb2 = r2l[k], w1 = T(0), w2 = T(0);
              T const ar_val = ar_1d ? ar_sc : arp[k];
              T const c2_val = c2p[k];
              dw::phys::dw_phys_gsls_elastic_step_adj(
                  half_dt, ar_val, c2_val, sd1_buf[k], rb1, c2s1_buf[k], w1);
              dw::phys::dw_phys_gsls_elastic_step_adj(
                  half_dt, ar_val, c2_val, sd2_buf[k], rb2, c2s2_buf[k], w2);
              r1l[k] = rb1;
              r2l[k] = rb2;
              if (gc2p) gc2p[k] -= (ed1_buf[k] * w1 + ed2_buf[k] * w2) * sr;
              if (rs1) {
                T const gv = (rs1[k] * w1 + rs2[k] * w2) * sr;
                if (ar_1d)
                  gar_sum += gv;
                else
                  garp[k] += gv;
              }
            }
            if (rs1 && ar_1d) gar_s_loc[l] += gar_sum;
          }

          if (ndim == 3) {
#pragma omp simd
            for (int64_t k = 0; k < n; ++k) {
              int64_t const i = r0 + k;
              T const d_th = dt * m1k[i] * gs_buf[k] - c2k_buf[k];
              T const de1 = dt * m1s[i] * sd1_buf[k] - c2s1_buf[k];
              T const de2 = dt * m1s[i] * sd2_buf[k] - c2s2_buf[k];
              T const base = d_th - one_third * (de1 + de2);
              dbz[k] = base + de1;
              dby[k] = base + de2;
              dbx[k] = base;
            }
          } else {
#pragma omp simd
            for (int64_t k = 0; k < n; ++k) {
              int64_t const i = r0 + k;
              T const d_th = dt * m1k[i] * gs_buf[k] - c2k_buf[k];
              T const de1 = dt * m1s[i] * sd1_buf[k] - c2s1_buf[k];
              T const de2 = dt * m1s[i] * sd2_buf[k] - c2s2_buf[k];
              T const base = d_th - one_third * (de1 + de2);
              dby[k] = base + de1;
              dbx[k] = base + de2;
            }
          }
        }

        /* Vectorised mv_ii PML combine (branch-free inside SIMD tile!) */
        if (ndim >= 3) {
          int64_t const mz0 =
              dw_slab_row_base(P->slab, 0, z, y, 0, ny, nx) + xb;
          apply_pml_combine_tile(qz, mvz, dbz, P->a[0], P->b[0], r0, mz0, xb, n,
                                 z, 0, is_mpml, pz);
          if (mode == 2)
            apply_pml_combine_tile(P->q_sc[0] + shot_off,
                                   P->mv_sc[0] + shot_off_z, dbz_sc, P->a[0],
                                   P->b[0], r0, mz0, xb, n, z, 0, is_mpml, pz);
        }
        if (ndim >= 2) {
          int64_t const my0 =
              dw_slab_row_base(P->slab, 1, z, y, 0, ny, nx) + xb;
          apply_pml_combine_tile(qy, mvy, dby, P->a[1], P->b[1], r0, my0, xb, n,
                                 y, 1, is_mpml, py);
          if (mode == 2)
            apply_pml_combine_tile(P->q_sc[1] + shot_off,
                                   P->mv_sc[1] + shot_off_y, dby_sc, P->a[1],
                                   P->b[1], r0, my0, xb, n, y, 1, is_mpml, py);
        }
        int64_t const mx0 =
            dw_slab_row_base(P->slab, 2, z, y, xs0, ny, nx) + xb;
        apply_pml_combine_tile(qx, mvx, dbx, P->a[2], P->b[2], r0, mx0, xb, n,
                               0, 2, is_mpml, px);
        if (mode == 2)
          apply_pml_combine_tile(P->q_sc[2] + shot_off,
                                 P->mv_sc[2] + shot_off_x, dbx_sc, P->a[2],
                                 P->b[2], r0, mx0, xb, n, 0, 2, is_mpml, px);
      }
    }
  }
}

template <typename T>
DW_HOST_DEVICE void elastic_bwd_prep_shear_rows(
    const DwElasticBwdPrepShearParams<T>* P, int64_t shot_idx, int64_t r_begin,
    int64_t r_end, T* gar_loc) {
  int64_t const ny = P->ny, nx = P->nx;
  int64_t const sy = nx, sz = ny * nx;
  int64_t const shot_numel = P->shot_numel;
  int64_t const shot_off = shot_idx * shot_numel;
  int64_t const r_lstride = P->n_shots * shot_numel;
  int64_t const z0 = P->z0, y0 = P->y0, y1 = P->y1, x0 = P->x0, x1 = P->x1;
  int64_t const dy_len = y1 - y0;
  int32_t const ndim = P->ndim, d1 = P->d1, d2 = P->d2, mode = P->mode;
  int32_t const is_mpml = P->is_mpml, n_mech = P->n_mech, ar_1d = P->ar_is_1d;
  T const dt = P->dt, half_dt = T(0.5) * dt, sr = P->sr;
  uint32_t const mb = P->m_batched_mask, gps = P->gm_per_shot_mask,
                 ga = P->gm_active_mask;

  int64_t const shot_off_12 = shot_idx * P->slab.shot_numel[d2];
  int64_t const shot_off_21 = shot_idx * P->slab.shot_numel[d1];
  const T* DW_RESTRICT const s = P->s + shot_off;
  const T* DW_RESTRICT const s_sc = P->s_sc ? (P->s_sc + shot_off) : nullptr;
  T* DW_RESTRICT const mv12 = P->mv12 + shot_off_12;
  T* DW_RESTRICT const mv21 = P->mv21 + shot_off_21;
  T* DW_RESTRICT const mv12_sc =
      P->mv12_sc ? (P->mv12_sc + shot_off_12) : nullptr;
  T* DW_RESTRICT const mv21_sc =
      P->mv21_sc ? (P->mv21_sc + shot_off_21) : nullptr;
  T* DW_RESTRICT const q12 = P->q12 + shot_off;
  T* DW_RESTRICT const q21 = P->q21 + shot_off;
  const T* DW_RESTRICT const st = P->st ? (P->st + shot_off) : nullptr;
  const T* DW_RESTRICT const st_sc = P->st_sc ? (P->st_sc + shot_off) : nullptr;
  const T* DW_RESTRICT const m0 = P->m[0] + ((mb & 1u) ? shot_off : 0);
  const T* DW_RESTRICT const m1 =
      (mode == 2 && P->m[1]) ? (P->m[1] + (((mb >> 1) & 1u) ? shot_off : 0))
                             : nullptr;

  int64_t const x_act_hi =
      (d1 == 2) ? P->act_hi1 : ((d2 == 2) ? P->act_hi2 : x1);
  int64_t const x_act = (x_act_hi < x1) ? x_act_hi : x1;
  int64_t const px0 = (d1 == 2 || d2 == 2) ? P->pml_h_lo[2] : P->pml_lo[2];
  int64_t const px1 = (d1 == 2 || d2 == 2) ? P->pml_h_hi[2] : P->pml_hi[2];
  DwXSeg const xs = dw_make_xseg(x0, x_act, px0, px1);

  alignas(64) T sb_buf[DW_TILE_X];
  alignas(64) T sb_sc_buf[DW_TILE_X];

  for (int64_t r = r_begin; r < r_end; ++r) {
    int64_t const z = z0 + r / dy_len;
    int64_t const y = y0 + r % dy_len;
    int64_t const row = z * sz + y * sy;
    int64_t const coords_zy[2] = {z, y};
    int const row_inactive =
        ((d1 == 0 && z >= P->act_hi1) || (d2 == 0 && z >= P->act_hi2) ||
         (d1 == 1 && y >= P->act_hi1) || (d2 == 1 && y >= P->act_hi2));
    if (row_inactive) {
#pragma omp simd
      for (int64_t x = x0; x < x1; ++x) {
        q12[row + x] = T(0);
        q21[row + x] = T(0);
      }
      if (mode == 2) {
        T* DW_RESTRICT const q12s = P->q12_sc + shot_off;
        T* DW_RESTRICT const q21s = P->q21_sc + shot_off;
#pragma omp simd
        for (int64_t x = x0; x < x1; ++x) {
          q12s[row + x] = T(0);
          q21s[row + x] = T(0);
        }
      }
      continue;
    }

    int const iz12 =
        (ndim >= 3) && (z < (d2 == 0 ? P->pml_h_lo[0] : P->pml_lo[0]) ||
                        z >= (d2 == 0 ? P->pml_h_hi[0] : P->pml_hi[0]));
    int const iy12 =
        (ndim >= 2) && (y < (d2 == 1 ? P->pml_h_lo[1] : P->pml_lo[1]) ||
                        y >= (d2 == 1 ? P->pml_h_hi[1] : P->pml_hi[1]));
    int const iz21 =
        (ndim >= 3) && (z < (d1 == 0 ? P->pml_h_lo[0] : P->pml_lo[0]) ||
                        z >= (d1 == 0 ? P->pml_h_hi[0] : P->pml_hi[0]));
    int const iy21 =
        (ndim >= 2) && (y < (d1 == 1 ? P->pml_h_lo[1] : P->pml_lo[1]) ||
                        y >= (d1 == 1 ? P->pml_h_hi[1] : P->pml_hi[1]));

    for (int seg = 0; seg < 3; ++seg) {
      int64_t const xs0 = xs.lo[seg], xs1 = xs.hi[seg];
      if (xs0 >= xs1) continue;
      int const in_x_w = xs.pml[seg];

      for (int64_t xb = xs0; xb < xs1; xb += DW_TILE_X) {
        int64_t const n = (xb + DW_TILE_X < xs1) ? DW_TILE_X : (xs1 - xb);
        int64_t const r0 = row + xb;

        if (mode == 0 || mode == 1) {
          int const gi = (mode == 0) ? 0 : 1;
          T* DW_RESTRICT const gm =
              (((ga >> gi) & 1u) && P->gm[gi] && st)
                  ? (P->gm[gi] + (((gps >> gi) & 1u) ? shot_off : 0))
                  : nullptr;
          if (gm) {
#pragma omp simd
            for (int64_t k = 0; k < n; ++k) {
              int64_t const i = r0 + k;
              T adj_e, g_mu;
              dw::phys::dw_phys_elastic_shear_adj(dt, m0[i], s[i], adj_e);
              dw::phys::dw_phys_elastic_shear_grad(dt, s[i], st[i], g_mu);
              sb_buf[k] = adj_e;
              gm[i] += g_mu * sr;
            }
          } else {
#pragma omp simd
            for (int64_t k = 0; k < n; ++k) {
              int64_t const i = r0 + k;
              T adj_e;
              dw::phys::dw_phys_elastic_shear_adj(dt, m0[i], s[i], adj_e);
              sb_buf[k] = adj_e;
            }
          }
        } else if (mode == 2) {
          T* DW_RESTRICT const g0 =
              ((ga & 1u) && P->gm[0] && st && st_sc)
                  ? (P->gm[0] + ((gps & 1u) ? shot_off : 0))
                  : nullptr;
          T* DW_RESTRICT const g1 =
              (((ga >> 1) & 1u) && P->gm[1] && st)
                  ? (P->gm[1] + (((gps >> 1) & 1u) ? shot_off : 0))
                  : nullptr;
#pragma omp simd
          for (int64_t k = 0; k < n; ++k) {
            int64_t const i = r0 + k;
            T eb0, es, eb1;
            dw::phys::dw_phys_elastic_shear_adj(dt, m0[i], s[i], eb0);
            dw::phys::dw_phys_elastic_shear_born_sc_adj(dt, m0[i], m1[i],
                                                        s_sc[i], es, eb1);
            sb_sc_buf[k] = es;
            sb_buf[k] = eb0 + eb1;
            if (g0) g0[i] += dt * (s[i] * st[i] + s_sc[i] * st_sc[i]) * sr;
            if (g1) g1[i] += dt * s_sc[i] * st[i] * sr;
          }
        } else {
          /* Viscoelastic 1..L GSLS shear — L1-tiled AVX2 SIMD! */
          T* DW_RESTRICT const gm0 =
              ((ga & 1u) && P->gm[0] && st)
                  ? (P->gm[0] + ((gps & 1u) ? shot_off : 0))
                  : nullptr;
          int const c2_bat = (int)((mb >> 1) & 1u),
                    ar_bat = (int)((mb >> 2) & 1u);
          int const gc2_ps = (int)((gps >> 1) & 1u),
                    gar_ps = (int)((gps >> 2) & 1u);
          int const do_gc2 = (int)((ga >> 1) & 1u) && (P->gm[1] != nullptr);
          int const do_gar = (int)((ga >> 2) & 1u) && (P->gm[2] != nullptr);
          alignas(64) T c2_acc[DW_TILE_X];
          if (gm0) {
#pragma omp simd
            for (int64_t k = 0; k < n; ++k) {
              int64_t const i = r0 + k;
              gm0[i] += dt * s[i] * st[i] * sr;
              c2_acc[k] = T(0);
            }
          } else {
#pragma omp simd
            for (int64_t k = 0; k < n; ++k) c2_acc[k] = T(0);
          }
          for (int32_t l = 0; l < n_mech; ++l) {
            T* DW_RESTRICT const rpl =
                P->r_p + (int64_t)l * r_lstride + shot_off + r0;
            const T* DW_RESTRICT const c2p =
                P->m[1] + (int64_t)l * (c2_bat ? r_lstride : shot_numel) +
                (c2_bat ? shot_off : 0) + r0;
            const T* DW_RESTRICT const arp =
                ar_1d ? nullptr
                      : (P->m[2] +
                         (int64_t)l * (ar_bat ? r_lstride : shot_numel) +
                         (ar_bat ? shot_off : 0) + r0);
            T const ar_sc = ar_1d ? P->m[2][l] : T(0);
            T* DW_RESTRICT const gc2p =
                (do_gc2 && st)
                    ? (P->gm[1] +
                       (int64_t)l * (gc2_ps ? r_lstride : shot_numel) +
                       (gc2_ps ? shot_off : 0) + r0)
                    : nullptr;
            const T* DW_RESTRICT const rst =
                (do_gar && l < DW_MAX_MECH_C && P->r_st[l])
                    ? (P->r_st[l] + shot_off + r0)
                    : nullptr;
            T* DW_RESTRICT const garp =
                (rst && !ar_1d)
                    ? (P->gm[2] +
                       (int64_t)l * (gar_ps ? r_lstride : shot_numel) +
                       (gar_ps ? shot_off : 0) + r0)
                    : nullptr;
            T gar_sum = T(0);
#pragma omp simd reduction(+ : gar_sum)
            for (int64_t k = 0; k < n; ++k) {
              T rb = rpl[k], w_out = T(0);
              T const arl = ar_1d ? ar_sc : arp[k];
              dw::phys::dw_phys_gsls_elastic_step_adj(
                  half_dt, arl, c2p[k], s[r0 + k], rb, c2_acc[k], w_out);
              rpl[k] = rb;
              if (gc2p) gc2p[k] -= st[r0 + k] * w_out * sr;
              if (rst) {
                T const gv = rst[k] * w_out * sr;
                if (ar_1d)
                  gar_sum += gv;
                else
                  garp[k] += gv;
              }
            }
            if (rst && ar_1d) gar_loc[l] += gar_sum;
          }
#pragma omp simd
          for (int64_t k = 0; k < n; ++k) {
            int64_t const i = r0 + k;
            sb_buf[k] = dt * m0[i] * s[i] - c2_acc[k];
          }
        }

        /* PML combine for mv12 (d2) and mv21 (d1) */
        int const p12 = is_mpml
                            ? (iz12 || iy12 || in_x_w)
                            : ((d2 == 0) ? iz12 : ((d2 == 1) ? iy12 : in_x_w));
        int const p21 = is_mpml
                            ? (iz21 || iy21 || in_x_w)
                            : ((d1 == 0) ? iz21 : ((d1 == 1) ? iy21 : in_x_w));
        int64_t const m12_0 =
            dw_slab_row_base(P->slab, d2, z, y, xs0, ny, nx) + xb;
        int64_t const m21_0 =
            dw_slab_row_base(P->slab, d1, z, y, xs0, ny, nx) + xb;

        if (!is_mpml && d2 == 2 && p12) {
          /* Exact half-grid check on x when d2 == 2 */
          for (int64_t k = 0; k < n; ++k) {
            int64_t const i = r0 + k, mi = m12_0 + k, x = xb + k;
            if (x < P->pml_h_lo[2] || x >= P->pml_h_hi[2]) {
              T const t12 = sb_buf[k] + mv12[mi];
              q12[i] = sb_buf[k] + P->bh2[x] * t12;
              mv12[mi] = P->ah2[x] * t12;
              if (mode == 2) {
                T const ts = sb_sc_buf[k] + mv12_sc[mi];
                P->q12_sc[shot_off + i] = sb_sc_buf[k] + P->bh2[x] * ts;
                mv12_sc[mi] = P->ah2[x] * ts;
              }
            } else {
              q12[i] = sb_buf[k];
              if (mode == 2) P->q12_sc[shot_off + i] = sb_sc_buf[k];
            }
          }
        } else if (is_mpml && p12 && !(iz12 || iy12)) {
          for (int64_t k = 0; k < n; ++k) {
            int64_t const i = r0 + k, x = xb + k;
            int const ix12 = (x < (d2 == 2 ? P->pml_h_lo[2] : P->pml_lo[2]) ||
                              x >= (d2 == 2 ? P->pml_h_hi[2] : P->pml_hi[2]));
            if (ix12) {
              T const t12 = sb_buf[k] + mv12[i];
              q12[i] = sb_buf[k] + P->bh2[i] * t12;
              mv12[i] = P->ah2[i] * t12;
              if (mode == 2) {
                T const ts = sb_sc_buf[k] + mv12_sc[i];
                P->q12_sc[shot_off + i] = sb_sc_buf[k] + P->bh2[i] * ts;
                mv12_sc[i] = P->ah2[i] * ts;
              }
            } else {
              q12[i] = sb_buf[k];
              if (mode == 2) P->q12_sc[shot_off + i] = sb_sc_buf[k];
            }
          }
        } else {
          apply_pml_combine_tile(q12, mv12, sb_buf, P->ah2, P->bh2, r0, m12_0,
                                 xb, n, d2 < 2 ? coords_zy[d2] : 0, d2, is_mpml,
                                 p12);
          if (mode == 2)
            apply_pml_combine_tile(
                P->q12_sc + shot_off, mv12_sc, sb_sc_buf, P->ah2, P->bh2, r0,
                m12_0, xb, n, d2 < 2 ? coords_zy[d2] : 0, d2, is_mpml, p12);
        }

        if (is_mpml && p21 && !(iz21 || iy21)) {
          for (int64_t k = 0; k < n; ++k) {
            int64_t const i = r0 + k, x = xb + k;
            int const ix21 = (x < (d1 == 2 ? P->pml_h_lo[2] : P->pml_lo[2]) ||
                              x >= (d1 == 2 ? P->pml_h_hi[2] : P->pml_hi[2]));
            if (ix21) {
              T const t21 = sb_buf[k] + mv21[i];
              q21[i] = sb_buf[k] + P->bh1[i] * t21;
              mv21[i] = P->ah1[i] * t21;
              if (mode == 2) {
                T const ts = sb_sc_buf[k] + mv21_sc[i];
                P->q21_sc[shot_off + i] = sb_sc_buf[k] + P->bh1[i] * ts;
                mv21_sc[i] = P->ah1[i] * ts;
              }
            } else {
              q21[i] = sb_buf[k];
              if (mode == 2) P->q21_sc[shot_off + i] = sb_sc_buf[k];
            }
          }
        } else {
          apply_pml_combine_tile(q21, mv21, sb_buf, P->ah1, P->bh1, r0, m21_0,
                                 xb, n, d1 < 2 ? coords_zy[d1] : 0, d1, is_mpml,
                                 p21);
          if (mode == 2)
            apply_pml_combine_tile(
                P->q21_sc + shot_off, mv21_sc, sb_sc_buf, P->ah1, P->bh1, r0,
                m21_0, xb, n, d1 < 2 ? coords_zy[d1] : 0, d1, is_mpml, p21);
        }
      }
    }

    /* Zero inactive trailing X edge [x_act, x1) */
    for (int64_t x = x_act; x < x1; ++x) {
      q12[row + x] = T(0);
      q21[row + x] = T(0);
      if (mode == 2) {
        P->q12_sc[shot_off + row + x] = T(0);
        P->q21_sc[shot_off + row + x] = T(0);
      }
    }
  }
}

template <typename T>
DW_HOST_DEVICE void elastic_bwd_prep_v_rows(const DwElasticBwdPrepVParams<T>* P,
                                            int64_t shot_idx, int64_t r_begin,
                                            int64_t r_end) {
  int64_t const ny = P->ny, nx = P->nx;
  int64_t const sy = nx, sz = ny * nx;
  int64_t const shot_numel = P->shot_numel;
  int64_t const shot_off = shot_idx * shot_numel;
  int64_t const z0 = P->z0, y0 = P->y0, y1 = P->y1, x0 = P->x0, x1 = P->x1;
  int64_t const dy_len = y1 - y0;
  int32_t const ndim = P->ndim, ax = P->axis, o0 = P->o0, o1 = P->o1,
                n_sh = P->n_sh;
  int32_t const mode = P->mode, is_mpml = P->is_mpml;
  T const dt = P->dt, sr = P->sr;

  const T* DW_RESTRICT const v = P->v + shot_off;
  const T* DW_RESTRICT const v_sc = P->v_sc ? (P->v_sc + shot_off) : nullptr;
  const T* DW_RESTRICT const buoy = P->buoy + (P->b_batched ? shot_off : 0);
  const T* DW_RESTRICT const dbuoy =
      P->dbuoy ? (P->dbuoy + (P->db_batched ? shot_off : 0)) : nullptr;
  const T* DW_RESTRICT const wst = P->wst ? (P->wst + shot_off) : nullptr;
  const T* DW_RESTRICT const wst_sc =
      P->wst_sc ? (P->wst_sc + shot_off) : nullptr;
  T* DW_RESTRICT const gb = (P->do_gb && P->gb && wst)
                                ? (P->gb + (P->gb_per_shot ? shot_off : 0))
                                : nullptr;
  T* DW_RESTRICT const gdb = (P->do_gdb && P->gdb && wst)
                                 ? (P->gdb + (P->gdb_per_shot ? shot_off : 0))
                                 : nullptr;
  int64_t const shot_off_ax = shot_idx * P->slab.shot_numel[ax];
  int64_t const shot_off_o0 =
      (n_sh >= 1) ? (shot_idx * P->slab.shot_numel[o0]) : 0;
  int64_t const shot_off_o1 =
      (n_sh >= 2) ? (shot_idx * P->slab.shot_numel[o1]) : 0;
  T* DW_RESTRICT const pn = P->p_n + shot_off;
  T* DW_RESTRICT const ps0 = P->p_s0 ? (P->p_s0 + shot_off) : nullptr;
  T* DW_RESTRICT const ps1 = P->p_s1 ? (P->p_s1 + shot_off) : nullptr;
  T* DW_RESTRICT const msn = P->ms_n + shot_off_ax;
  T* DW_RESTRICT const mss0 = P->ms_s0 ? (P->ms_s0 + shot_off_o0) : nullptr;
  T* DW_RESTRICT const mss1 = P->ms_s1 ? (P->ms_s1 + shot_off_o1) : nullptr;

  int64_t const x_act = (ax == 2 && P->act_hi_ax < x1) ? P->act_hi_ax : x1;
  int64_t const px0 = (ax == 2) ? P->pml_h_lo[2] : P->pml_lo[2];
  int64_t const px1 = (ax == 2) ? P->pml_h_hi[2] : P->pml_hi[2];
  DwXSeg const xs = dw_make_xseg(x0, x_act, px0, px1);

  alignas(64) T bb_buf[DW_TILE_X];
  alignas(64) T bb_sc_buf[DW_TILE_X];

  for (int64_t r = r_begin; r < r_end; ++r) {
    int64_t const z = z0 + r / dy_len;
    int64_t const y = y0 + r % dy_len;
    int64_t const row = z * sz + y * sy;
    int64_t const coords_zy[2] = {z, y};
    int const row_inactive =
        ((ax == 0 && z >= P->act_hi_ax) || (ax == 1 && y >= P->act_hi_ax));
    if (row_inactive) {
#pragma omp simd
      for (int64_t x = x0; x < x1; ++x) {
        pn[row + x] = T(0);
        if (n_sh >= 1 && ps0) ps0[row + x] = T(0);
        if (n_sh >= 2 && ps1) ps1[row + x] = T(0);
      }
      if (mode == 2) {
        T* DW_RESTRICT const pns = P->p_n_sc + shot_off;
        T* DW_RESTRICT const ps0s =
            P->p_s0_sc ? (P->p_s0_sc + shot_off) : nullptr;
        T* DW_RESTRICT const ps1s =
            P->p_s1_sc ? (P->p_s1_sc + shot_off) : nullptr;
#pragma omp simd
        for (int64_t x = x0; x < x1; ++x) {
          pns[row + x] = T(0);
          if (n_sh >= 1 && ps0s) ps0s[row + x] = T(0);
          if (n_sh >= 2 && ps1s) ps1s[row + x] = T(0);
        }
      }
      continue;
    }

    int const in_z_int = (ndim >= 3) && (z < P->pml_lo[0] || z >= P->pml_hi[0]);
    int const in_y_int = (ndim >= 2) && (y < P->pml_lo[1] || y >= P->pml_hi[1]);
    int const in_z_h =
        (ndim >= 3) && (z < (ax == 0 ? P->pml_h_lo[0] : P->pml_lo[0]) ||
                        z >= (ax == 0 ? P->pml_h_hi[0] : P->pml_hi[0]));
    int const in_y_h =
        (ndim >= 2) && (y < (ax == 1 ? P->pml_h_lo[1] : P->pml_lo[1]) ||
                        y >= (ax == 1 ? P->pml_h_hi[1] : P->pml_hi[1]));

    for (int seg = 0; seg < 3; ++seg) {
      int64_t const xs0 = xs.lo[seg], xs1 = xs.hi[seg];
      if (xs0 >= xs1) continue;
      int const in_x_w = xs.pml[seg];
      int const pn_act =
          is_mpml ? (in_z_h || in_y_h || in_x_w)
                  : ((ax == 0) ? in_z_h : ((ax == 1) ? in_y_h : in_x_w));

      for (int64_t xb = xs0; xb < xs1; xb += DW_TILE_X) {
        int64_t const n = (xb + DW_TILE_X < xs1) ? DW_TILE_X : (xs1 - xb);
        int64_t const r0 = row + xb;

        if (mode == 0 || mode == 1) {
          T* DW_RESTRICT const g = (mode == 0) ? gb : gdb;
          if (g) {
#pragma omp simd
            for (int64_t k = 0; k < n; ++k) {
              int64_t const i = r0 + k;
              T adj_w, g_b;
              dw::phys::dw_phys_elastic_vel_adj(dt, buoy[i], v[i], adj_w);
              dw::phys::dw_phys_elastic_vel_grad(dt, v[i], wst[i], g_b);
              bb_buf[k] = adj_w;
              g[i] += g_b * sr;
            }
          } else {
#pragma omp simd
            for (int64_t k = 0; k < n; ++k) {
              int64_t const i = r0 + k;
              T adj_w;
              dw::phys::dw_phys_elastic_vel_adj(dt, buoy[i], v[i], adj_w);
              bb_buf[k] = adj_w;
            }
          }
        } else {
          if (!dbuoy || !v_sc) continue;
#pragma omp simd
          for (int64_t k = 0; k < n; ++k) {
            int64_t const i = r0 + k;
            T wb0, ws, wb1;
            dw::phys::dw_phys_elastic_vel_adj(dt, buoy[i], v[i], wb0);
            dw::phys::dw_phys_elastic_vel_born_sc_adj(dt, buoy[i], dbuoy[i],
                                                      v_sc[i], ws, wb1);
            bb_sc_buf[k] = ws;
            bb_buf[k] = wb0 + wb1;
            if (gb && wst_sc)
              gb[i] += dt * (v[i] * wst[i] + v_sc[i] * wst_sc[i]) * sr;
            if (gdb) gdb[i] += dt * v_sc[i] * wst[i] * sr;
          }
        }

        /* Normal ms_n PML combine */
        int64_t const mn0 =
            dw_slab_row_base(P->slab, ax, z, y, xs0, ny, nx) + xb;
        apply_pml_combine_tile(pn, msn, bb_buf, P->ah_ax, P->bh_ax, r0, mn0, xb,
                               n, ax < 2 ? coords_zy[ax] : 0, ax, is_mpml,
                               pn_act);
        if (mode == 2)
          apply_pml_combine_tile(P->p_n_sc + shot_off, P->ms_n_sc + shot_off_ax,
                                 bb_sc_buf, P->ah_ax, P->bh_ax, r0, mn0, xb, n,
                                 ax < 2 ? coords_zy[ax] : 0, ax, is_mpml,
                                 pn_act);

        /* Shear ms_s0 / ms_s1 PML combine (integer PML along o0, o1) */
        auto do_shear_pml =
            [&](int oa, T* DW_RESTRICT p_dst, T* DW_RESTRICT ms_dst,
                T* DW_RESTRICT p_dst_sc, T* DW_RESTRICT ms_dst_sc,
                const T* DW_RESTRICT a_p, const T* DW_RESTRICT b_p) {
              int64_t const ms0 =
                  dw_slab_row_base(P->slab, oa, z, y, xs0, ny, nx) + xb;
              if (!is_mpml && oa != 2) {
                int const ps_a = (oa == 0) ? in_z_int : in_y_int;
                apply_pml_combine_tile(p_dst, ms_dst, bb_buf, a_p, b_p, r0, ms0,
                                       xb, n, coords_zy[oa], oa, 0, ps_a);
                if (mode == 2)
                  apply_pml_combine_tile(p_dst_sc, ms_dst_sc, bb_sc_buf, a_p,
                                         b_p, r0, ms0, xb, n, coords_zy[oa], oa,
                                         0, ps_a);
              } else if (!is_mpml) {
                if (!in_x_w) {
#pragma omp simd
                  for (int64_t k = 0; k < n; ++k) p_dst[r0 + k] = bb_buf[k];
                  if (mode == 2) {
#pragma omp simd
                    for (int64_t k = 0; k < n; ++k)
                      p_dst_sc[r0 + k] = bb_sc_buf[k];
                  }
                } else {
                  for (int64_t k = 0; k < n; ++k) {
                    int64_t const i = r0 + k, mi = ms0 + k, x = xb + k;
                    if (x < P->pml_lo[2] || x >= P->pml_hi[2]) {
                      T const t0 = bb_buf[k] + ms_dst[mi];
                      p_dst[i] = bb_buf[k] + b_p[x] * t0;
                      ms_dst[mi] = a_p[x] * t0;
                      if (mode == 2) {
                        T const ts = bb_sc_buf[k] + ms_dst_sc[mi];
                        p_dst_sc[i] = bb_sc_buf[k] + b_p[x] * ts;
                        ms_dst_sc[mi] = a_p[x] * ts;
                      }
                    } else {
                      p_dst[i] = bb_buf[k];
                      if (mode == 2) p_dst_sc[i] = bb_sc_buf[k];
                    }
                  }
                }
              } else if (in_z_int || in_y_int) {
                apply_pml_combine_tile(p_dst, ms_dst, bb_buf, a_p, b_p, r0, r0,
                                       xb, n, 0, oa, 1, 1);
                if (mode == 2)
                  apply_pml_combine_tile(p_dst_sc, ms_dst_sc, bb_sc_buf, a_p,
                                         b_p, r0, r0, xb, n, 0, oa, 1, 1);
              } else if (!in_x_w) {
#pragma omp simd
                for (int64_t k = 0; k < n; ++k) p_dst[r0 + k] = bb_buf[k];
                if (mode == 2) {
#pragma omp simd
                  for (int64_t k = 0; k < n; ++k)
                    p_dst_sc[r0 + k] = bb_sc_buf[k];
                }
              } else {
                for (int64_t k = 0; k < n; ++k) {
                  int64_t const i = r0 + k, x = xb + k;
                  if (x < P->pml_lo[2] || x >= P->pml_hi[2]) {
                    T const t0 = bb_buf[k] + ms_dst[i];
                    p_dst[i] = bb_buf[k] + b_p[i] * t0;
                    ms_dst[i] = a_p[i] * t0;
                    if (mode == 2) {
                      T const ts = bb_sc_buf[k] + ms_dst_sc[i];
                      p_dst_sc[i] = bb_sc_buf[k] + b_p[i] * ts;
                      ms_dst_sc[i] = a_p[i] * ts;
                    }
                  } else {
                    p_dst[i] = bb_buf[k];
                    if (mode == 2) p_dst_sc[i] = bb_sc_buf[k];
                  }
                }
              }
            };

        if (n_sh >= 1)
          do_shear_pml(o0, ps0, mss0,
                       mode == 2 ? (P->p_s0_sc + shot_off) : nullptr,
                       mode == 2 ? (P->ms_s0_sc + shot_off_o0) : nullptr,
                       P->a_o0, P->b_o0);
        if (n_sh >= 2)
          do_shear_pml(o1, ps1, mss1,
                       mode == 2 ? (P->p_s1_sc + shot_off) : nullptr,
                       mode == 2 ? (P->ms_s1_sc + shot_off_o1) : nullptr,
                       P->a_o1, P->b_o1);
      }
    }

    for (int64_t x = x_act; x < x1; ++x) {
      pn[row + x] = T(0);
      if (n_sh >= 1) ps0[row + x] = T(0);
      if (n_sh >= 2) ps1[row + x] = T(0);
      if (mode == 2) {
        P->p_n_sc[shot_off + row + x] = T(0);
        if (n_sh >= 1) P->p_s0_sc[shot_off + row + x] = T(0);
        if (n_sh >= 2) P->p_s1_sc[shot_off + row + x] = T(0);
      }
    }
  }
}

/* ---- CUDA box dispatcher helper ---- */
template <typename ParamsT, typename T>
int launch_const_gpu(int device_id, void* stream, const ParamsT* P,
                     const char* fn, unsigned by_max = 8u) {
  int64_t nx_box = P->x1 - P->x0;
  int64_t ny_box = P->y1 - P->y0;
  int64_t nz_box = P->z1 - P->z0;
  if (nx_box <= 0 || ny_box <= 0 || nz_box <= 0) return 0;
  unsigned const by_cap = (sizeof(T) == 8 && by_max > 4u) ? 4u : by_max;
  unsigned bx = 32u, by = (ny_box > 1 ? by_cap : 1u), bz = 1u;
  unsigned gx = 0u, gy = 0u, gz = 0u;
  dw_compute_gpu_grid_box(nz_box, ny_box, nx_box, P->n_shots, bx, by, bz, &gx,
                          &gy, &gz);
  ParamsT copy = *P;
  return dw_cuda_launch_1(device_id,
                          dw_const_mod_name(sizeof(T) == 4 ? DW_F32 : DW_F64),
                          fn, gx, gy, gz, bx, by, bz, stream, &copy);
}

template <typename T, typename Pred>
void reduce_ar_1d(T* dst, const T* loc, int32_t n_mech, Pred&& is_active) {
  for (int32_t l = 0; l < n_mech && l < DW_MAX_MECH_C; ++l) {
    if (is_active(l)) {
#ifdef _OPENMP
#pragma omp atomic
#endif
      dst[l] += loc[l];
    }
  }
}

template <typename T, typename Params, typename MvFn>
int dispatch_const_simple(int is_cuda, int device_id, void* stream,
                          const Params* p, int64_t shot_idx, MvFn mv_fn,
                          const char* gpu_fn, unsigned by_2d = 8u) {
  if (!is_cuda) {
    int64_t const n_rows = (p->z1 - p->z0) * (p->y1 - p->y0);
    dw_parallel_rows<T>(
        n_rows, p->x1 - p->x0, 4096,
        [&](int64_t r0, int64_t r1) { mv_fn(p, shot_idx, r0, r1); });
    return 0;
  }
  return launch_const_gpu<Params, T>(device_id, stream, p, gpu_fn, by_2d);
}

template <typename T, typename MvFn>
int dispatch_acoustic_prep_p(int is_cuda, int device_id, void* stream,
                             const DwAcousticBwdPrepPParams<T>* p,
                             int64_t shot_idx, MvFn mv_fn, const char* gpu_fn) {
  if (!is_cuda) {
    int64_t const n_rows = (p->z1 - p->z0) * (p->y1 - p->y0);
    dw_parallel_rows<T>(
        n_rows, p->x1 - p->x0, 4096, [&](int64_t r0, int64_t r1) {
          T gar_loc[DW_MAX_MECH_C] = {};
          mv_fn(p, shot_idx, r0, r1, gar_loc);
          if (p->mode == 3 && p->ar_is_1d && p->do_gm2 && p->gm2) {
            reduce_ar_1d(p->gm2, gar_loc, p->n_mech,
                         [&](int32_t l) { return p->r_stores[l] != nullptr; });
          }
        });
    return 0;
  }
  return launch_const_gpu<DwAcousticBwdPrepPParams<T>, T>(device_id, stream, p,
                                                          gpu_fn);
}

template <typename T, typename MvFn>
int dispatch_elastic_prep_norm(int is_cuda, int device_id, void* stream,
                               const DwElasticBwdPrepNormParams<T>* p,
                               int64_t shot_idx, MvFn mv_fn,
                               const char* gpu_fn) {
  if (!is_cuda) {
    int64_t const n_rows = (p->z1 - p->z0) * (p->y1 - p->y0);
    dw_parallel_rows<T>(
        n_rows, p->x1 - p->x0, 4096, [&](int64_t r0, int64_t r1) {
          T gar_k[DW_MAX_MECH_C] = {};
          T gar_s[DW_MAX_MECH_C] = {};
          mv_fn(p, shot_idx, r0, r1, gar_k, gar_s);
          if (p->mode == 5 && p->ar_is_1d) {
            if (((p->gm_active_mask >> 2) & 1u) && p->gm[2]) {
              reduce_ar_1d(p->gm[2], gar_k, p->n_mech,
                           [&](int32_t l) { return p->r_st_k[l] != nullptr; });
            }
            if (((p->gm_active_mask >> 5) & 1u) && p->gm[5]) {
              reduce_ar_1d(p->gm[5], gar_s, p->n_mech, [&](int32_t l) {
                return p->r_st_d1[l] != nullptr && p->r_st_d2[l] != nullptr;
              });
            }
          }
        });
    return 0;
  }
  return launch_const_gpu<DwElasticBwdPrepNormParams<T>, T>(device_id, stream,
                                                            p, gpu_fn, 4u);
}

template <typename T, typename MvFn>
int dispatch_elastic_prep_shear(int is_cuda, int device_id, void* stream,
                                const DwElasticBwdPrepShearParams<T>* p,
                                int64_t shot_idx, MvFn mv_fn,
                                const char* gpu_fn) {
  if (!is_cuda) {
    int64_t const n_rows = (p->z1 - p->z0) * (p->y1 - p->y0);
    dw_parallel_rows<T>(
        n_rows, p->x1 - p->x0, 4096, [&](int64_t r0, int64_t r1) {
          T gar_loc[DW_MAX_MECH_C] = {};
          mv_fn(p, shot_idx, r0, r1, gar_loc);
          if (p->mode == 3 && p->ar_is_1d && ((p->gm_active_mask >> 2) & 1u) &&
              p->gm[2]) {
            reduce_ar_1d(p->gm[2], gar_loc, p->n_mech,
                         [&](int32_t l) { return p->r_st[l] != nullptr; });
          }
        });
    return 0;
  }
  return launch_const_gpu<DwElasticBwdPrepShearParams<T>, T>(device_id, stream,
                                                             p, gpu_fn, 4u);
}

} /* namespace */

/* NOLINTBEGIN(bugprone-macro-parentheses) */
#define DW_DEFINE_CONST_SIMPLE(C_BASE, PARAMS_T, ROWS_FN, BY_2D)            \
  namespace {                                                               \
  DW_TARGET_CLONES void DW_CAT(C_BASE, _f32_mv)(const PARAMS_T<float>* p,   \
                                                int64_t sh, int64_t r0,     \
                                                int64_t r1) {               \
    ROWS_FN<float>(p, sh, r0, r1);                                          \
  }                                                                         \
  DW_TARGET_CLONES void DW_CAT(C_BASE, _f64_mv)(const PARAMS_T<double>* p,  \
                                                int64_t sh, int64_t r0,     \
                                                int64_t r1) {               \
    ROWS_FN<double>(p, sh, r0, r1);                                         \
  }                                                                         \
  } /* namespace */                                                         \
  extern "C" {                                                              \
  int DW_CAT(C_BASE, _f32)(int is_cuda, int device_id, void* stream,        \
                           const PARAMS_T<float>* p, int64_t shot_idx) {    \
    return dispatch_const_simple<float>(is_cuda, device_id, stream, p,      \
                                        shot_idx, DW_CAT(C_BASE, _f32_mv),  \
                                        #C_BASE "_f32", (BY_2D));           \
  }                                                                         \
  int DW_CAT(C_BASE, _f64)(int is_cuda, int device_id, void* stream,        \
                           const PARAMS_T<double>* p, int64_t shot_idx) {   \
    return dispatch_const_simple<double>(is_cuda, device_id, stream, p,     \
                                         shot_idx, DW_CAT(C_BASE, _f64_mv), \
                                         #C_BASE "_f64", (BY_2D));          \
  }                                                                         \
  }

#define DW_DEFINE_CONST_AR1(C_BASE, PARAMS_T, ROWS_FN, DISPATCH_FN)            \
  namespace {                                                                  \
  DW_TARGET_CLONES void DW_CAT(C_BASE, _f32_mv)(const PARAMS_T<float>* p,      \
                                                int64_t sh, int64_t r0,        \
                                                int64_t r1, float* gar_loc) {  \
    ROWS_FN<float>(p, sh, r0, r1, gar_loc);                                    \
  }                                                                            \
  DW_TARGET_CLONES void DW_CAT(C_BASE, _f64_mv)(const PARAMS_T<double>* p,     \
                                                int64_t sh, int64_t r0,        \
                                                int64_t r1, double* gar_loc) { \
    ROWS_FN<double>(p, sh, r0, r1, gar_loc);                                   \
  }                                                                            \
  } /* namespace */                                                            \
  extern "C" {                                                                 \
  int DW_CAT(C_BASE, _f32)(int is_cuda, int device_id, void* stream,           \
                           const PARAMS_T<float>* p, int64_t shot_idx) {       \
    return DISPATCH_FN<float>(is_cuda, device_id, stream, p, shot_idx,         \
                              DW_CAT(C_BASE, _f32_mv), #C_BASE "_f32");        \
  }                                                                            \
  int DW_CAT(C_BASE, _f64)(int is_cuda, int device_id, void* stream,           \
                           const PARAMS_T<double>* p, int64_t shot_idx) {      \
    return DISPATCH_FN<double>(is_cuda, device_id, stream, p, shot_idx,        \
                               DW_CAT(C_BASE, _f64_mv), #C_BASE "_f64");       \
  }                                                                            \
  }
/* NOLINTEND(bugprone-macro-parentheses) */

DW_DEFINE_CONST_SIMPLE(dw_nodal_bwd_prep, DwNodalBwdPrepParams,
                       nodal_bwd_prep_rows, 8u)
DW_DEFINE_CONST_AR1(dw_acoustic_bwd_prep_p, DwAcousticBwdPrepPParams,
                    acoustic_bwd_prep_p_rows, dispatch_acoustic_prep_p)
DW_DEFINE_CONST_SIMPLE(dw_acoustic_bwd_prep_v, DwAcousticBwdPrepVParams,
                       acoustic_bwd_prep_v_rows, 8u)
DW_DEFINE_CONST_SIMPLE(dw_acoustic_bwd_psi, DwAcousticBwdPsiParams,
                       acoustic_bwd_psi_rows, 8u)
DW_DEFINE_CONST_AR1(dw_elastic_bwd_prep_shear, DwElasticBwdPrepShearParams,
                    elastic_bwd_prep_shear_rows, dispatch_elastic_prep_shear)
DW_DEFINE_CONST_SIMPLE(dw_elastic_bwd_prep_v, DwElasticBwdPrepVParams,
                       elastic_bwd_prep_v_rows, 4u)

namespace {
DW_TARGET_CLONES void elastic_bwd_prep_norm_f32_mv(
    const DwElasticBwdPrepNormParams<float>* p, int64_t sh, int64_t r0,
    int64_t r1, float* gar_k_loc, float* gar_s_loc) {
  elastic_bwd_prep_norm_rows<float>(p, sh, r0, r1, gar_k_loc, gar_s_loc);
}
DW_TARGET_CLONES void elastic_bwd_prep_norm_f64_mv(
    const DwElasticBwdPrepNormParams<double>* p, int64_t sh, int64_t r0,
    int64_t r1, double* gar_k_loc, double* gar_s_loc) {
  elastic_bwd_prep_norm_rows<double>(p, sh, r0, r1, gar_k_loc, gar_s_loc);
}
} /* namespace */

extern "C" {
int dw_elastic_bwd_prep_norm_f32(int is_cuda, int device_id, void* stream,
                                 const DwElasticBwdPrepNormParams<float>* p,
                                 int64_t shot_idx) {
  return dispatch_elastic_prep_norm<float>(
      is_cuda, device_id, stream, p, shot_idx, elastic_bwd_prep_norm_f32_mv,
      "dw_elastic_bwd_prep_norm_f32");
}
int dw_elastic_bwd_prep_norm_f64(int is_cuda, int device_id, void* stream,
                                 const DwElasticBwdPrepNormParams<double>* p,
                                 int64_t shot_idx) {
  return dispatch_elastic_prep_norm<double>(
      is_cuda, device_id, stream, p, shot_idx, elastic_bwd_prep_norm_f64_mv,
      "dw_elastic_bwd_prep_norm_f64");
}
}
