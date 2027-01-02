/* dw_elastic.cpp — CPU O(D) L1 row-tiled elastic / elastic_vti / elastic_pm /
 * elastic_born / viscoelastic kernels (compiled 4x for DW_ACC=2,4,6,8). */
#ifndef DW_ACC
#error "DW_ACC must be defined to 2, 4, 6, or 8"
#endif

#include "dw_elastic.h"

#include "dw_dispatch.h"
#include "dw_stencils.h"
#include "physics_gen/dw_constitutive_elastic.h"

namespace {

/* Shared shear-stress divergence PML row-tile accumulator (o0 and o1 axes). */
template <int Acc, typename T>
DW_HOST_DEVICE void elastic_fwd_v_shear_axis(
    const DwElasticFwdVParams<T>* P, int32_t o_ax, int64_t st_o, T rd_o,
    const T* DW_RESTRICT ss, T* DW_RESTRICT mss, const T* DW_RESTRICT a_o,
    const T* DW_RESTRICT b_o, int64_t z, int64_t y, int64_t xs0, int64_t xb,
    int64_t r0, int64_t n, int in_z_int, int in_y_int, int in_x_h,
    T* DW_RESTRICT acc_buf) {
  int64_t const ny = P->ny, nx = P->nx;
  int64_t const coords_zy[2] = {z, y};
  if (!P->is_mpml && o_ax != 2) {
    int const ps = (o_ax == 0) ? in_z_int : in_y_int;
    if (!ps) {
#pragma omp simd
      for (int64_t k = 0; k < n; ++k)
        acc_buf[k] += dw::stag_bwd<Acc>(ss, r0 + k, st_o, rd_o);
    } else {
      T const a0 = a_o[coords_zy[o_ax]], b0 = b_o[coords_zy[o_ax]];
      int64_t const m0 = dw_slab_row_base(P->slab, o_ax, z, y, 0, ny, nx) + xb;
#pragma omp simd
      for (int64_t k = 0; k < n; ++k) {
        int64_t const i = r0 + k;
        int64_t const mi = m0 + k;
        T d = dw::stag_bwd<Acc>(ss, i, st_o, rd_o);
        T const m = a0 * mss[mi] + b0 * d;
        mss[mi] = m;
        acc_buf[k] += d + m;
      }
    }
  } else if (!P->is_mpml) {
    if (!in_x_h) {
#pragma omp simd
      for (int64_t k = 0; k < n; ++k)
        acc_buf[k] += dw::stag_bwd<Acc>(ss, r0 + k, 1, rd_o);
    } else {
      int64_t const m0 = dw_slab_row_base(P->slab, 2, z, y, xs0, ny, nx) + xb;
      for (int64_t k = 0; k < n; ++k) {
        int64_t const i = r0 + k, mi = m0 + k, x = xb + k;
        T d = dw::stag_bwd<Acc>(ss, i, 1, rd_o);
        if (x < P->pml_lo[2] || x >= P->pml_hi[2]) {
          T const m = a_o[x] * mss[mi] + b_o[x] * d;
          mss[mi] = m;
          d += m;
        }
        acc_buf[k] += d;
      }
    }
  } else {
    if (!(in_z_int || in_y_int || in_x_h)) {
#pragma omp simd
      for (int64_t k = 0; k < n; ++k)
        acc_buf[k] += dw::stag_bwd<Acc>(ss, r0 + k, st_o, rd_o);
    } else {
      for (int64_t k = 0; k < n; ++k) {
        int64_t const i = r0 + k, x = xb + k;
        T d = dw::stag_bwd<Acc>(ss, i, st_o, rd_o);
        if (in_z_int || in_y_int || x < P->pml_lo[2] || x >= P->pml_hi[2]) {
          T const m = a_o[i] * mss[i] + b_o[i] * d;
          mss[i] = m;
          d += m;
        }
        acc_buf[k] += d;
      }
    }
  }
}

/* ---- 1. Stage V Forward (one velocity component, L1 row-tiled) ---------- */
template <int Acc, typename T>
DW_HOST_DEVICE void elastic_fwd_v_cpu_rows(const DwElasticFwdVParams<T>* P,
                                           int64_t shot_idx, int64_t r_begin,
                                           int64_t r_end) {
  int64_t const ny = P->ny, nx = P->nx;
  int64_t const sy = nx, sz = ny * nx;
  int64_t const strides[3] = {sz, sy, 1};
  int64_t const shot_off = shot_idx * P->shot_numel;
  int32_t const ndim = P->ndim, ax = P->axis, o0 = P->o0, o1 = P->o1;
  int32_t const n_sh = P->n_sh, is_mpml = P->is_mpml;
  int64_t const z0 = P->z0, y0 = P->y0, y1 = P->y1, x0 = P->x0, x1 = P->x1;
  int64_t const st_ax = strides[ax];
  int64_t const st_o0 = (n_sh >= 1) ? strides[o0] : 1;
  int64_t const st_o1 = (n_sh >= 2) ? strides[o1] : 1;

  const T* DW_RESTRICT const sn = P->s_n + shot_off;
  const T* DW_RESTRICT const ss0 = P->s_s0 ? (P->s_s0 + shot_off) : nullptr;
  const T* DW_RESTRICT const ss1 = P->s_s1 ? (P->s_s1 + shot_off) : nullptr;
  T* DW_RESTRICT const v = P->v ? (P->v + shot_off) : nullptr;
  T* DW_RESTRICT const msn = P->ms_n + shot_idx * P->slab.shot_numel[ax];
  T* DW_RESTRICT const mss0 =
      P->ms_s0 ? (P->ms_s0 + shot_idx * P->slab.shot_numel[o0]) : nullptr;
  T* DW_RESTRICT const mss1 =
      P->ms_s1 ? (P->ms_s1 + shot_idx * P->slab.shot_numel[o1]) : nullptr;
  T* DW_RESTRICT const wst = P->w_store ? (P->w_store + shot_off) : nullptr;
  T* DW_RESTRICT const wout = P->w_bg_out ? (P->w_bg_out + shot_off) : nullptr;
  const T* DW_RESTRICT const win =
      P->w_bg_in ? (P->w_bg_in + shot_off) : nullptr;
  const T* DW_RESTRICT const buoy =
      P->buoy ? (P->buoy + (P->b_batched ? shot_off : 0)) : nullptr;
  const T* DW_RESTRICT const dbuoy =
      P->dbuoy ? (P->dbuoy + (P->db_batched ? shot_off : 0)) : nullptr;
  T const dt = P->dt, rd_ax = P->rd_ax, rd_o0 = P->rd_o0, rd_o1 = P->rd_o1;

  int64_t const px0 = (ax == 2) ? P->pml_h_lo[2] : P->pml_lo[2];
  int64_t const px1 = (ax == 2) ? P->pml_h_hi[2] : P->pml_hi[2];
  DwXSeg const xs = dw_make_xseg(x0, x1, px0, px1);

  alignas(64) T acc_buf[DW_TILE_X];

  for (int64_t r = r_begin; r < r_end; ++r) {
    int64_t const dy_len = y1 - y0;
    int64_t const z = z0 + r / dy_len;
    int64_t const y = y0 + r % dy_len;
    int64_t const row = z * sz + y * sy;
    int64_t const coords_zy[2] = {z, y};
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
      int const in_x_h = xs.pml[seg];
      int const pn = is_mpml
                         ? (in_z_h || in_y_h || in_x_h)
                         : ((ax == 0) ? in_z_h : ((ax == 1) ? in_y_h : in_x_h));

      for (int64_t xb = xs0; xb < xs1; xb += DW_TILE_X) {
        int64_t const n = (xb + DW_TILE_X < xs1) ? DW_TILE_X : (xs1 - xb);
        int64_t const r0 = row + xb;

        if (!pn) {
#pragma omp simd
          for (int64_t k = 0; k < n; ++k)
            acc_buf[k] = dw::stag_fwd<Acc>(sn, r0 + k, st_ax, rd_ax);
        } else if (!is_mpml && ax != 2) {
          T const a0 = P->ah_ax[coords_zy[ax]], b0 = P->bh_ax[coords_zy[ax]];
          int64_t const mn0 =
              dw_slab_row_base(P->slab, ax, z, y, 0, ny, nx) + xb;
#pragma omp simd
          for (int64_t k = 0; k < n; ++k) {
            int64_t const i = r0 + k;
            int64_t const mi = mn0 + k;
            T d = dw::stag_fwd<Acc>(sn, i, st_ax, rd_ax);
            T const m = a0 * msn[mi] + b0 * d;
            msn[mi] = m;
            acc_buf[k] = d + m;
          }
        } else {
          int64_t const mn0 =
              dw_slab_row_base(P->slab, ax, z, y, xs0, ny, nx) + xb;
#pragma omp simd
          for (int64_t k = 0; k < n; ++k) {
            int64_t const i = r0 + k;
            int64_t const mi = mn0 + k;
            T d = dw::stag_fwd<Acc>(sn, i, st_ax, rd_ax);
            T const a0 = is_mpml ? P->ah_ax[i] : P->ah_ax[xb + k];
            T const b0 = is_mpml ? P->bh_ax[i] : P->bh_ax[xb + k];
            T const m = a0 * msn[mi] + b0 * d;
            msn[mi] = m;
            acc_buf[k] = d + m;
          }
        }

        if (n_sh >= 1) {
          elastic_fwd_v_shear_axis<Acc>(P, o0, st_o0, rd_o0, ss0, mss0, P->a_o0,
                                        P->b_o0, z, y, xs0, xb, r0, n, in_z_int,
                                        in_y_int, in_x_h, acc_buf);
        }
        if (n_sh >= 2) {
          elastic_fwd_v_shear_axis<Acc>(P, o1, st_o1, rd_o1, ss1, mss1, P->a_o1,
                                        P->b_o1, z, y, xs0, xb, r0, n, in_z_int,
                                        in_y_int, in_x_h, acc_buf);
        }

        if (wout) {
#pragma omp simd
          for (int64_t k = 0; k < n; ++k) wout[r0 + k] = acc_buf[k];
        }
        if (wst) {
#pragma omp simd
          for (int64_t k = 0; k < n; ++k) wst[r0 + k] = acc_buf[k];
        }
        if (v && buoy) {
          if (win && dbuoy) {
#pragma omp simd
            for (int64_t k = 0; k < n; ++k) {
              int64_t const i = r0 + k;
              T dv;
              dw::phys::dw_phys_elastic_vel_born_sc_fwd(dt, buoy[i], dbuoy[i],
                                                        acc_buf[k], win[i], dv);
              v[i] += dv;
            }
          } else {
#pragma omp simd
            for (int64_t k = 0; k < n; ++k) {
              int64_t const i = r0 + k;
              T dv;
              dw::phys::dw_phys_elastic_vel_fwd(dt, buoy[i], acc_buf[k], dv);
              v[i] += dv;
            }
          }
        }
      }
    }
  }
}

/* ---- 2. Stage S Forward (Normal stresses, O(D) L1 row-tiled) ------------ */
template <int Acc, typename T>
DW_HOST_DEVICE void elastic_fwd_norm_cpu_rows(
    const DwElasticFwdNormParams<T>* P, int64_t shot_idx, int64_t r_begin,
    int64_t r_end) {
  int64_t const ny = P->ny, nx = P->nx;
  int64_t const sy = nx, sz = ny * nx;
  int64_t const shot_numel = P->shot_numel;
  int64_t const shot_off = shot_idx * shot_numel;
  int64_t const r_lstride = P->n_shots * shot_numel;
  int32_t const ndim = P->ndim, rheo = P->rheo_kind, is_mpml = P->is_mpml;
  int32_t const n_mech = P->n_mech, ar_1d = P->ar_is_1d;
  int const ax_start = 3 - ndim;
  int64_t const z0 = P->z0, y0 = P->y0, y1 = P->y1, x0 = P->x0, x1 = P->x1;
  uint32_t const mb = P->m_batched_mask;
  T const dt = P->dt, half_dt = T(0.5) * dt, one_third = T(1.0 / 3.0);

  const T* DW_RESTRICT const vz = P->v[0] ? (P->v[0] + shot_off) : nullptr;
  const T* DW_RESTRICT const vy = P->v[1] ? (P->v[1] + shot_off) : nullptr;
  const T* DW_RESTRICT const vx = P->v[2] + shot_off;
  T* DW_RESTRICT const szz = P->s[0] ? (P->s[0] + shot_off) : nullptr;
  T* DW_RESTRICT const syy = P->s[1] ? (P->s[1] + shot_off) : nullptr;
  T* DW_RESTRICT const sxx = P->s[2] ? (P->s[2] + shot_off) : nullptr;
  T* DW_RESTRICT const mvz =
      P->mv[0] ? (P->mv[0] + shot_idx * P->slab.shot_numel[0]) : nullptr;
  T* DW_RESTRICT const mvy =
      P->mv[1] ? (P->mv[1] + shot_idx * P->slab.shot_numel[1]) : nullptr;
  T* DW_RESTRICT const mvx = P->mv[2] + shot_idx * P->slab.shot_numel[2];

  auto mptr = [&](int k) -> const T* {
    return P->m[k] ? (P->m[k] + (((mb >> k) & 1u) ? shot_off : 0)) : nullptr;
  };

  int64_t const px0 = P->pml_lo[2], px1 = P->pml_hi[2];
  DwXSeg const xs = dw_make_xseg(x0, x1, px0, px1);

  alignas(64) T ez_buf[DW_TILE_X];
  alignas(64) T ey_buf[DW_TILE_X];
  alignas(64) T ex_buf[DW_TILE_X];

  for (int64_t r = r_begin; r < r_end; ++r) {
    int64_t const dy_len = y1 - y0;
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

        if (!px) {
#pragma omp simd
          for (int64_t k = 0; k < n; ++k)
            ex_buf[k] = dw::stag_bwd<Acc>(vx, r0 + k, 1, P->rd[2]);
        } else {
          int64_t const rx0 =
              dw_slab_row_base(P->slab, 2, z, y, xs0, ny, nx) + xb;
          T* DW_RESTRICT const mc_x =
              (!is_mpml && ndim == 3 && P->mv_collar)
                  ? (P->mv_collar + shot_idx * P->collar.shot_numel +
                     P->collar.off_n[2] +
                     (z * ny + y) * P->collar.n_slab_len[2])
                  : nullptr;
          int64_t const mc_xoff =
              mc_x ? ((xs0 < P->collar.n_lo_end[2])
                          ? (-x0)
                          : (P->collar.n_lo_cnt[2] - P->collar.n_hi_beg[2]))
                   : 0;
#pragma omp simd
          for (int64_t k = 0; k < n; ++k) {
            int64_t const i = r0 + k;
            int64_t const mi = rx0 + k;
            T d = dw::stag_bwd<Acc>(vx, i, 1, P->rd[2]);
            T const a0 = is_mpml ? P->a[2][i] : P->a[2][xb + k];
            T const b0 = is_mpml ? P->b[2][i] : P->b[2][xb + k];
            T const m = a0 * mvx[mi] + b0 * d;
            mvx[mi] = m;
            if (mc_x) mc_x[xb + k + mc_xoff] = m;
            ex_buf[k] = d + m;
          }
        }

        if (ndim >= 2) {
          if (!py) {
#pragma omp simd
            for (int64_t k = 0; k < n; ++k)
              ey_buf[k] = dw::stag_bwd<Acc>(vy, r0 + k, sy, P->rd[1]);
          } else if (!is_mpml) {
            T const a0 = P->a[1][y], b0 = P->b[1][y];
            int64_t const ry0 =
                dw_slab_row_base(P->slab, 1, z, y, 0, ny, nx) + xb;
            T* DW_RESTRICT const mc_y =
                (ndim == 3 && P->mv_collar)
                    ? (P->mv_collar + shot_idx * P->collar.shot_numel +
                       P->collar.off_n[1] +
                       (z * P->collar.n_slab_len[1] +
                        ((y < P->collar.n_lo_end[1])
                             ? (y - y0)
                             : (P->collar.n_lo_cnt[1] +
                                (y - P->collar.n_hi_beg[1])))) *
                           nx +
                       xb)
                    : nullptr;
#pragma omp simd
            for (int64_t k = 0; k < n; ++k) {
              int64_t const i = r0 + k;
              int64_t const mi = ry0 + k;
              T d = dw::stag_bwd<Acc>(vy, i, sy, P->rd[1]);
              T const m = a0 * mvy[mi] + b0 * d;
              mvy[mi] = m;
              if (mc_y) mc_y[k] = m;
              ey_buf[k] = d + m;
            }
          } else {
#pragma omp simd
            for (int64_t k = 0; k < n; ++k) {
              int64_t const i = r0 + k;
              T d = dw::stag_bwd<Acc>(vy, i, sy, P->rd[1]);
              T const m = P->a[1][i] * mvy[i] + P->b[1][i] * d;
              mvy[i] = m;
              ey_buf[k] = d + m;
            }
          }
        }

        if (ndim >= 3) {
          if (!pz) {
#pragma omp simd
            for (int64_t k = 0; k < n; ++k)
              ez_buf[k] = dw::stag_bwd<Acc>(vz, r0 + k, sz, P->rd[0]);
          } else if (!is_mpml) {
            T const a0 = P->a[0][z], b0 = P->b[0][z];
            int64_t const rz0 =
                dw_slab_row_base(P->slab, 0, z, y, 0, ny, nx) + xb;
            T* DW_RESTRICT const mc_z =
                P->mv_collar ? (P->mv_collar + shot_idx * P->collar.shot_numel +
                                P->collar.off_n[0] +
                                (((z < P->collar.n_lo_end[0])
                                      ? (z - z0)
                                      : (P->collar.n_lo_cnt[0] +
                                         (z - P->collar.n_hi_beg[0]))) *
                                     ny +
                                 y) *
                                    nx +
                                xb)
                             : nullptr;
#pragma omp simd
            for (int64_t k = 0; k < n; ++k) {
              int64_t const i = r0 + k;
              int64_t const mi = rz0 + k;
              T d = dw::stag_bwd<Acc>(vz, i, sz, P->rd[0]);
              T const m = a0 * mvz[mi] + b0 * d;
              mvz[mi] = m;
              if (mc_z) mc_z[k] = m;
              ez_buf[k] = d + m;
            }
          } else {
#pragma omp simd
            for (int64_t k = 0; k < n; ++k) {
              int64_t const i = r0 + k;
              T d = dw::stag_bwd<Acc>(vz, i, sz, P->rd[0]);
              T const m = P->a[0][i] * mvz[i] + P->b[0][i] * d;
              mvz[i] = m;
              ez_buf[k] = d + m;
            }
          }
        }

        if (P->store_e) {
          if (ndim == 3 && P->st[0] && !P->st[1] && !P->st[2]) {
            T* dst = P->st[0] + shot_off;
#pragma omp simd
            for (int64_t k = 0; k < n; ++k)
              dst[r0 + k] = ez_buf[k] + ey_buf[k] + ex_buf[k];
          } else if (ndim == 2 && P->st[1] && !P->st[2]) {
            T* dst = P->st[1] + shot_off;
#pragma omp simd
            for (int64_t k = 0; k < n; ++k) dst[r0 + k] = ey_buf[k] + ex_buf[k];
          } else {
            if (ndim >= 3 && P->st[0]) {
              T* dst = P->st[0] + shot_off;
#pragma omp simd
              for (int64_t k = 0; k < n; ++k) dst[r0 + k] = ez_buf[k];
            }
            if (ndim >= 2 && P->st[1]) {
              T* dst = P->st[1] + shot_off;
#pragma omp simd
              for (int64_t k = 0; k < n; ++k) dst[r0 + k] = ey_buf[k];
            }
            if (P->st[2]) {
              T* dst = P->st[2] + shot_off;
#pragma omp simd
              for (int64_t k = 0; k < n; ++k) dst[r0 + k] = ex_buf[k];
            }
          }
        }
        if (P->e_bg_out[2]) {
          if (ndim >= 3 && P->e_bg_out[0]) {
            T* dst = P->e_bg_out[0] + shot_off;
#pragma omp simd
            for (int64_t k = 0; k < n; ++k) dst[r0 + k] = ez_buf[k];
          }
          if (ndim >= 2 && P->e_bg_out[1]) {
            T* dst = P->e_bg_out[1] + shot_off;
#pragma omp simd
            for (int64_t k = 0; k < n; ++k) dst[r0 + k] = ey_buf[k];
          }
          T* dst = P->e_bg_out[2] + shot_off;
#pragma omp simd
          for (int64_t k = 0; k < n; ++k) dst[r0 + k] = ex_buf[k];
        }

        if (rheo == 0 && sxx && P->m[0] && P->m[1]) {
          const T* DW_RESTRICT const lam = mptr(0);
          const T* DW_RESTRICT const mu = mptr(1);
          if (ndim == 3) {
#pragma omp simd
            for (int64_t k = 0; k < n; ++k) {
              int64_t const i = r0 + k;
              T dsz, dsy, dsx;
              dw::phys::dw_phys_elastic_iso_norm_3d_fwd(
                  dt, lam[i], mu[i], ez_buf[k], ey_buf[k], ex_buf[k], dsz, dsy,
                  dsx);
              szz[i] += dsz;
              syy[i] += dsy;
              sxx[i] += dsx;
            }
          } else if (ndim == 2) {
#pragma omp simd
            for (int64_t k = 0; k < n; ++k) {
              int64_t const i = r0 + k;
              T dsy, dsx;
              dw::phys::dw_phys_elastic_iso_norm_2d_fwd(
                  dt, lam[i], mu[i], ey_buf[k], ex_buf[k], dsy, dsx);
              syy[i] += dsy;
              sxx[i] += dsx;
            }
          } else {
#pragma omp simd
            for (int64_t k = 0; k < n; ++k) {
              int64_t const i = r0 + k;
              T dsx;
              dw::phys::dw_phys_elastic_iso_norm_1d_fwd(dt, lam[i], mu[i],
                                                        ex_buf[k], dsx);
              sxx[i] += dsx;
            }
          }
        } else if (rheo == 0) {
          /* Standalone symmetric_strain_rate_cpml op */
        } else if (rheo == 1) {
          const T* DW_RESTRICT const lam = mptr(0);
          const T* DW_RESTRICT const mu = mptr(1);
          const T* DW_RESTRICT const dlam = mptr(2);
          const T* DW_RESTRICT const dmu = mptr(3);
          const T* DW_RESTRICT const ezb =
              P->e_bg_in[0] ? (P->e_bg_in[0] + shot_off) : nullptr;
          const T* DW_RESTRICT const eyb =
              P->e_bg_in[1] ? (P->e_bg_in[1] + shot_off) : nullptr;
          const T* DW_RESTRICT const exb = P->e_bg_in[2] + shot_off;
          if (ndim == 3) {
#pragma omp simd
            for (int64_t k = 0; k < n; ++k) {
              int64_t const i = r0 + k;
              T dsz, dsy, dsx;
              dw::phys::dw_phys_elastic_born_norm_3d_fwd(
                  dt, lam[i], mu[i], dlam[i], dmu[i], ez_buf[k], ey_buf[k],
                  ex_buf[k], ezb[i], eyb[i], exb[i], dsz, dsy, dsx);
              szz[i] += dsz;
              syy[i] += dsy;
              sxx[i] += dsx;
            }
          } else if (ndim == 2) {
#pragma omp simd
            for (int64_t k = 0; k < n; ++k) {
              int64_t const i = r0 + k;
              T dsy, dsx;
              dw::phys::dw_phys_elastic_born_norm_2d_fwd(
                  dt, lam[i], mu[i], dlam[i], dmu[i], ey_buf[k], ex_buf[k],
                  eyb[i], exb[i], dsy, dsx);
              syy[i] += dsy;
              sxx[i] += dsx;
            }
          } else {
#pragma omp simd
            for (int64_t k = 0; k < n; ++k) {
              int64_t const i = r0 + k;
              sxx[i] += dt * ((lam[i] + T(2) * mu[i]) * ex_buf[k] +
                              (dlam[i] + T(2) * dmu[i]) * exb[i]);
            }
          }
        } else if (rheo == 2) {
          for (int row_i = ax_start; row_i < 3; ++row_i) {
            T* DW_RESTRICT const si = P->s[row_i] + shot_off;
            const T* DW_RESTRICT const cz =
                (ndim >= 3) ? mptr(row_i * 3 + 0) : nullptr;
            const T* DW_RESTRICT const cy =
                (ndim >= 2) ? mptr(row_i * 3 + 1) : nullptr;
            const T* DW_RESTRICT const cx = mptr(row_i * 3 + 2);
#pragma omp simd
            for (int64_t k = 0; k < n; ++k) {
              int64_t const i = r0 + k;
              T inc = cx[i] * ex_buf[k];
              if (ndim >= 2) inc += cy[i] * ey_buf[k];
              if (ndim >= 3) inc += cz[i] * ez_buf[k];
              si[i] += dt * inc;
            }
          }
        } else if (rheo == 3) {
          const T* DW_RESTRICT const c11 = mptr(0);
          const T* DW_RESTRICT const c12 = mptr(1);
          const T* DW_RESTRICT const c13 = mptr(2);
          const T* DW_RESTRICT const c33 = mptr(3);
          if (ndim == 3) {
#pragma omp simd
            for (int64_t k = 0; k < n; ++k) {
              int64_t const i = r0 + k;
              T dsz, dsy, dsx;
              dw::phys::dw_phys_elastic_vti_norm_3d_fwd(
                  dt, c11[i], c12[i], c13[i], c33[i], ez_buf[k], ey_buf[k],
                  ex_buf[k], dsz, dsy, dsx);
              szz[i] += dsz;
              syy[i] += dsy;
              sxx[i] += dsx;
            }
          } else {
#pragma omp simd
            for (int64_t k = 0; k < n; ++k) {
              int64_t const i = r0 + k;
              T dsy, dsx;
              dw::phys::dw_phys_elastic_vti_norm_2d_fwd(
                  dt, c11[i], c13[i], c33[i], ey_buf[k], ex_buf[k], dsy, dsx);
              syy[i] += dsy;
              sxx[i] += dsx;
            }
          }
        } else {
          const T* DW_RESTRICT const m1k = mptr(0);
          const T* DW_RESTRICT const m1s = mptr(3);
          int const c2k_bat = (int)((mb >> 1) & 1u),
                    ark_bat = (int)((mb >> 2) & 1u);
          int const c2s_bat = (int)((mb >> 4) & 1u),
                    ars_bat = (int)((mb >> 5) & 1u);
          alignas(64) T th_buf[DW_TILE_X];
          alignas(64) T rk_buf[DW_TILE_X];
          alignas(64) T e1_buf[DW_TILE_X];
          alignas(64) T e2_buf[DW_TILE_X];
          alignas(64) T r1_buf[DW_TILE_X];
          alignas(64) T r2_buf[DW_TILE_X];
          if (ndim == 3) {
#pragma omp simd
            for (int64_t k = 0; k < n; ++k) {
              T const th = ez_buf[k] + ey_buf[k] + ex_buf[k];
              th_buf[k] = th;
              rk_buf[k] = T(0);
              e1_buf[k] = ez_buf[k] - one_third * th;
              e2_buf[k] = ey_buf[k] - one_third * th;
              r1_buf[k] = T(0);
              r2_buf[k] = T(0);
            }
          } else {
#pragma omp simd
            for (int64_t k = 0; k < n; ++k) {
              T const th = ey_buf[k] + ex_buf[k];
              th_buf[k] = th;
              rk_buf[k] = T(0);
              e1_buf[k] = ey_buf[k] - one_third * th;
              e2_buf[k] = ex_buf[k] - one_third * th;
              r1_buf[k] = T(0);
              r2_buf[k] = T(0);
            }
          }
          for (int32_t l = 0; l < n_mech; ++l) {
            T* DW_RESTRICT const rk_p =
                P->r_k + (int64_t)l * r_lstride + shot_off + r0;
            T* DW_RESTRICT const rst_p =
                (P->store_r && l < DW_MAX_MECH_C && P->r_st_k[l])
                    ? (P->r_st_k[l] + shot_off + r0)
                    : nullptr;
            const T* DW_RESTRICT const c2_p =
                P->m[1] + (int64_t)l * (c2k_bat ? r_lstride : shot_numel) +
                (c2k_bat ? shot_off : 0) + r0;
            const T* DW_RESTRICT const ar_p =
                ar_1d ? nullptr
                      : (P->m[2] +
                         (int64_t)l * (ark_bat ? r_lstride : shot_numel) +
                         (ark_bat ? shot_off : 0) + r0);
            T const ar_sc = ar_1d ? P->m[2][l] : T(0);
#pragma omp simd
            for (int64_t k = 0; k < n; ++k) {
              T r_st = rk_p[k];
              if (rst_p) rst_p[k] = r_st;
              dw::phys::dw_phys_gsls_elastic_step_fwd(
                  ar_1d ? ar_sc : ar_p[k], c2_p[k], th_buf[k], r_st, rk_buf[k]);
              rk_p[k] = r_st;
            }
          }
          for (int32_t l = 0; l < n_mech; ++l) {
            T* DW_RESTRICT const r1_p =
                P->r_d1 + (int64_t)l * r_lstride + shot_off + r0;
            T* DW_RESTRICT const r2_p =
                P->r_d2 + (int64_t)l * r_lstride + shot_off + r0;
            T* DW_RESTRICT const rs1_p =
                (P->store_r && l < DW_MAX_MECH_C && P->r_st_d1[l])
                    ? (P->r_st_d1[l] + shot_off + r0)
                    : nullptr;
            T* DW_RESTRICT const rs2_p =
                (P->store_r && l < DW_MAX_MECH_C && P->r_st_d2[l])
                    ? (P->r_st_d2[l] + shot_off + r0)
                    : nullptr;
            const T* DW_RESTRICT const c2_p =
                P->m[4] + (int64_t)l * (c2s_bat ? r_lstride : shot_numel) +
                (c2s_bat ? shot_off : 0) + r0;
            const T* DW_RESTRICT const ar_p =
                ar_1d ? nullptr
                      : (P->m[5] +
                         (int64_t)l * (ars_bat ? r_lstride : shot_numel) +
                         (ars_bat ? shot_off : 0) + r0);
            T const ar_sc = ar_1d ? P->m[5][l] : T(0);
#pragma omp simd
            for (int64_t k = 0; k < n; ++k) {
              T r1_st = r1_p[k], r2_st = r2_p[k];
              if (rs1_p) rs1_p[k] = r1_st;
              if (rs2_p) rs2_p[k] = r2_st;
              T const arl = ar_1d ? ar_sc : ar_p[k];
              T const c2l = c2_p[k];
              dw::phys::dw_phys_gsls_elastic_step_fwd(arl, c2l, e1_buf[k],
                                                      r1_st, r1_buf[k]);
              dw::phys::dw_phys_gsls_elastic_step_fwd(arl, c2l, e2_buf[k],
                                                      r2_st, r2_buf[k]);
              r1_p[k] = r1_st;
              r2_p[k] = r2_st;
            }
          }
          if (ndim == 3) {
#pragma omp simd
            for (int64_t k = 0; k < n; ++k) {
              int64_t const j = r0 + k;
              T const bulk_inc = dt * m1k[j] * th_buf[k] + half_dt * rk_buf[k];
              T const ms = dt * m1s[j];
              T const e3 = -(e1_buf[k] + e2_buf[k]);
              szz[j] += bulk_inc + ms * e1_buf[k] + half_dt * r1_buf[k];
              syy[j] += bulk_inc + ms * e2_buf[k] + half_dt * r2_buf[k];
              sxx[j] += bulk_inc + ms * e3 - half_dt * (r1_buf[k] + r2_buf[k]);
            }
          } else {
#pragma omp simd
            for (int64_t k = 0; k < n; ++k) {
              int64_t const j = r0 + k;
              T const bulk_inc = dt * m1k[j] * th_buf[k] + half_dt * rk_buf[k];
              T const ms = dt * m1s[j];
              syy[j] += bulk_inc + ms * e1_buf[k] + half_dt * r1_buf[k];
              sxx[j] += bulk_inc + ms * e2_buf[k] + half_dt * r2_buf[k];
            }
          }
        }
      }
    }
  }
}

/* Shared shear strain-rate term (dv1/dx2 or dv2/dx1) with PML + 3D collar. */
template <int Acc, bool Accum, typename T>
DW_HOST_DEVICE void elastic_fwd_shear_term(
    const DwElasticFwdShearParams<T>* P, int64_t shot_idx, int32_t d_ax,
    int32_t sh_id, int64_t st_d, T rd_d, const T* DW_RESTRICT v,
    T* DW_RESTRICT mv, const T* DW_RESTRICT ah, const T* DW_RESTRICT bh,
    int64_t z, int64_t y, int64_t xs0, int64_t xb, int64_t r0, int64_t n,
    int iz, int iy, int in_x_w, T* DW_RESTRICT sr_buf) {
  int64_t const ny = P->ny, nx = P->nx;
  int64_t const coords_zy[2] = {z, y};
  int32_t const is_mpml = P->is_mpml, ndim = P->ndim;
  int const p_fast = is_mpml ? (iz || iy || in_x_w)
                             : ((d_ax == 0) ? iz : ((d_ax == 1) ? iy : in_x_w));
  if (!p_fast) {
#pragma omp simd
    for (int64_t k = 0; k < n; ++k) {
      T const d = dw::stag_fwd<Acc>(v, r0 + k, st_d, rd_d);
      if constexpr (Accum)
        sr_buf[k] += d;
      else
        sr_buf[k] = d;
    }
  } else if (!is_mpml && d_ax != 2) {
    T const a_v = ah[coords_zy[d_ax]], b_v = bh[coords_zy[d_ax]];
    int64_t const m0 = dw_slab_row_base(P->slab, d_ax, z, y, 0, ny, nx) + xb;
    T* DW_RESTRICT const mc =
        (ndim == 3 && P->mv_collar)
            ? (P->mv_collar + shot_idx * P->collar.shot_numel +
               dw_elastic_collar_sh_idx(P->collar, sh_id, d_ax, z, y, xb, ny,
                                        nx, P->z0, P->y0, P->x0))
            : nullptr;
#pragma omp simd
    for (int64_t k = 0; k < n; ++k) {
      int64_t const i = r0 + k;
      int64_t const mi = m0 + k;
      T const d = dw::stag_fwd<Acc>(v, i, st_d, rd_d);
      T const m = a_v * mv[mi] + b_v * d;
      mv[mi] = m;
      if (mc) mc[k] = m;
      if constexpr (Accum)
        sr_buf[k] += d + m;
      else
        sr_buf[k] = d + m;
    }
  } else {
    int64_t const m0 = dw_slab_row_base(P->slab, d_ax, z, y, xs0, ny, nx) + xb;
    for (int64_t k = 0; k < n; ++k) {
      int64_t const i = r0 + k, mi = m0 + k, x = xb + k;
      T d = dw::stag_fwd<Acc>(v, i, st_d, rd_d);
      int const in_x = (x < (d_ax == 2 ? P->pml_h_lo[2] : P->pml_lo[2]) ||
                        x >= (d_ax == 2 ? P->pml_h_hi[2] : P->pml_hi[2]));
      if (is_mpml ? (iz || iy || in_x) : in_x) {
        T const a_v = is_mpml ? ah[i] : ah[x];
        T const b_v = is_mpml ? bh[i] : bh[x];
        T const m = a_v * mv[mi] + b_v * d;
        mv[mi] = m;
        if (!is_mpml && ndim == 3 && P->mv_collar) {
          P->mv_collar[shot_idx * P->collar.shot_numel +
                       dw_elastic_collar_sh_idx(P->collar, sh_id, d_ax, z, y, x,
                                                ny, nx, P->z0, P->y0, P->x0)] =
              m;
        }
        d += m;
      }
      if constexpr (Accum)
        sr_buf[k] += d;
      else
        sr_buf[k] = d;
    }
  }
}

/* ---- 3. Stage S Forward (Shear stress pair (d1,d2), L1 row-tiled) ------- */
template <int Acc, typename T>
DW_HOST_DEVICE void elastic_fwd_shear_cpu_rows(
    const DwElasticFwdShearParams<T>* P, int64_t shot_idx, int64_t r_begin,
    int64_t r_end) {
  int64_t const ny = P->ny, nx = P->nx;
  int64_t const sy = nx, sz = ny * nx;
  int64_t const strides[3] = {sz, sy, 1};
  int64_t const shot_numel = P->shot_numel;
  int64_t const shot_off = shot_idx * shot_numel;
  int64_t const r_lstride = P->n_shots * shot_numel;
  int32_t const ndim = P->ndim, d1 = P->d1, d2 = P->d2, rheo = P->rheo_kind;
  int32_t const n_mech = P->n_mech, ar_1d = P->ar_is_1d;
  int64_t const z0 = P->z0, y0 = P->y0, y1 = P->y1, x0 = P->x0, x1 = P->x1;
  int64_t const st1 = strides[d1], st2 = strides[d2];
  uint32_t const mb = P->m_batched_mask;
  T const dt = P->dt, half_dt = T(0.5) * dt, rd1 = P->rd1, rd2 = P->rd2;

  const T* DW_RESTRICT const v1 = P->v1 + shot_off;
  const T* DW_RESTRICT const v2 = P->v2 + shot_off;
  T* DW_RESTRICT const s = P->s ? (P->s + shot_off) : nullptr;
  T* DW_RESTRICT const mv12 = P->mv12 + shot_idx * P->slab.shot_numel[d2];
  T* DW_RESTRICT const mv21 = P->mv21 + shot_idx * P->slab.shot_numel[d1];
  T* DW_RESTRICT const sst = P->st ? (P->st + shot_off) : nullptr;
  T* DW_RESTRICT const sout = P->s_bg_out ? (P->s_bg_out + shot_off) : nullptr;
  const T* DW_RESTRICT const sin =
      P->s_bg_in ? (P->s_bg_in + shot_off) : nullptr;
  const T* DW_RESTRICT const m0 =
      P->m[0] ? (P->m[0] + ((mb & 1u) ? shot_off : 0)) : nullptr;
  const T* DW_RESTRICT const m1_s =
      (rheo == 1 && P->m[1]) ? (P->m[1] + (((mb >> 1) & 1u) ? shot_off : 0))
                             : nullptr;

  int64_t const px0 = (d1 == 2 || d2 == 2) ? P->pml_h_lo[2] : P->pml_lo[2];
  int64_t const px1 = (d1 == 2 || d2 == 2) ? P->pml_h_hi[2] : P->pml_hi[2];
  DwXSeg const xs = dw_make_xseg(x0, x1, px0, px1);

  alignas(64) T sr_buf[DW_TILE_X];

  for (int64_t r = r_begin; r < r_end; ++r) {
    int64_t const dy_len = y1 - y0;
    int64_t const z = z0 + r / dy_len;
    int64_t const y = y0 + r % dy_len;
    int64_t const row = z * sz + y * sy;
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

        elastic_fwd_shear_term<Acc, false>(
            P, shot_idx, d2, P->sh_id12, st2, rd2, v1, mv12, P->ah2, P->bh2, z,
            y, xs0, xb, r0, n, iz12, iy12, in_x_w, sr_buf);
        elastic_fwd_shear_term<Acc, true>(
            P, shot_idx, d1, P->sh_id21, st1, rd1, v2, mv21, P->ah1, P->bh1, z,
            y, xs0, xb, r0, n, iz21, iy21, in_x_w, sr_buf);

        if (rheo == 0) {
          if (sout) {
#pragma omp simd
            for (int64_t k = 0; k < n; ++k) sout[r0 + k] = sr_buf[k];
          }
          if (P->store_s && sst) {
#pragma omp simd
            for (int64_t k = 0; k < n; ++k) sst[r0 + k] = sr_buf[k];
          }
          if (s && m0) {
#pragma omp simd
            for (int64_t k = 0; k < n; ++k) {
              int64_t const i = r0 + k;
              T ds;
              dw::phys::dw_phys_elastic_shear_fwd(dt, m0[i], sr_buf[k], ds);
              s[i] += ds;
            }
          }
        } else if (rheo == 1) {
          if (P->store_s && sst) {
#pragma omp simd
            for (int64_t k = 0; k < n; ++k) sst[r0 + k] = sr_buf[k];
          }
#pragma omp simd
          for (int64_t k = 0; k < n; ++k) {
            int64_t const i = r0 + k;
            T ds;
            dw::phys::dw_phys_elastic_shear_born_sc_fwd(dt, m0[i], m1_s[i],
                                                        sr_buf[k], sin[i], ds);
            s[i] += ds;
          }
        } else {
          int const c2_bat = (int)((mb >> 1) & 1u),
                    ar_bat = (int)((mb >> 2) & 1u);
          if (P->store_s && sst) {
#pragma omp simd
            for (int64_t k = 0; k < n; ++k) sst[r0 + k] = sr_buf[k];
          }
          alignas(64) T rsum_buf[DW_TILE_X];
#pragma omp simd
          for (int64_t k = 0; k < n; ++k) rsum_buf[k] = T(0);
          for (int32_t l = 0; l < n_mech; ++l) {
            T* DW_RESTRICT const rp =
                P->r_p + (int64_t)l * r_lstride + shot_off + r0;
            T* DW_RESTRICT const rst_p =
                (P->store_r && l < DW_MAX_MECH_C && P->r_st[l])
                    ? (P->r_st[l] + shot_off + r0)
                    : nullptr;
            const T* DW_RESTRICT const c2_p =
                P->m[1] + (int64_t)l * (c2_bat ? r_lstride : shot_numel) +
                (c2_bat ? shot_off : 0) + r0;
            const T* DW_RESTRICT const ar_p =
                ar_1d ? nullptr
                      : (P->m[2] +
                         (int64_t)l * (ar_bat ? r_lstride : shot_numel) +
                         (ar_bat ? shot_off : 0) + r0);
            T const ar_sc = ar_1d ? P->m[2][l] : T(0);
#pragma omp simd
            for (int64_t k = 0; k < n; ++k) {
              T r_st = rp[k];
              if (rst_p) rst_p[k] = r_st;
              dw::phys::dw_phys_gsls_elastic_step_fwd(ar_1d ? ar_sc : ar_p[k],
                                                      c2_p[k], sr_buf[k], r_st,
                                                      rsum_buf[k]);
              rp[k] = r_st;
            }
          }
#pragma omp simd
          for (int64_t k = 0; k < n; ++k) {
            int64_t const j = r0 + k;
            s[j] += dt * m0[j] * sr_buf[k] + half_dt * rsum_buf[k];
          }
        }
      }
    }
  }
}

/* ---- 4. Backward Stage S^T (E_eps^T): pure branch-free SIMD ------------- */
template <int Acc, typename T>
DW_HOST_DEVICE void elastic_bwd_v_cpu_rows(const DwElasticBwdVParams<T>* P,
                                           int64_t shot_idx, int64_t r_begin,
                                           int64_t r_end) {
  int64_t const ny = P->ny, nx = P->nx;
  int64_t const sy = nx, sz = ny * nx;
  int64_t const strides[3] = {sz, sy, 1};
  int64_t const shot_off = shot_idx * P->shot_numel;
  int64_t const z0 = P->z0, y0 = P->y0, y1 = P->y1, x0 = P->x0, x1 = P->x1;
  int32_t const n_sh = P->n_sh;
  int64_t const st_ax = strides[P->axis];
  int64_t const st_o0 = (n_sh >= 1) ? strides[P->o0] : 1;
  int64_t const st_o1 = (n_sh >= 2) ? strides[P->o1] : 1;

  const T* DW_RESTRICT const qn = P->q_n + shot_off;
  const T* DW_RESTRICT const qs0 = P->q_s0 ? (P->q_s0 + shot_off) : nullptr;
  const T* DW_RESTRICT const qs1 = P->q_s1 ? (P->q_s1 + shot_off) : nullptr;
  T* DW_RESTRICT const va = P->v_adj + shot_off;
  T const rd_ax = P->rd_ax, rd_o0 = P->rd_o0, rd_o1 = P->rd_o1;

  for (int64_t r = r_begin; r < r_end; ++r) {
    int64_t const dy_len = y1 - y0;
    int64_t const z = z0 + r / dy_len;
    int64_t const y = y0 + r % dy_len;
    int64_t const row = z * sz + y * sy;
    if (n_sh == 2 && qs0 && qs1) {
#pragma omp simd
      for (int64_t x = x0; x < x1; ++x) {
        int64_t const i = row + x;
        va[i] -= dw::stag_fwd<Acc>(qn, i, st_ax, rd_ax) +
                 dw::stag_bwd<Acc>(qs0, i, st_o0, rd_o0) +
                 dw::stag_bwd<Acc>(qs1, i, st_o1, rd_o1);
      }
    } else if (n_sh == 1 && qs0) {
#pragma omp simd
      for (int64_t x = x0; x < x1; ++x) {
        int64_t const i = row + x;
        va[i] -= dw::stag_fwd<Acc>(qn, i, st_ax, rd_ax) +
                 dw::stag_bwd<Acc>(qs0, i, st_o0, rd_o0);
      }
    } else {
#pragma omp simd
      for (int64_t x = x0; x < x1; ++x) {
        int64_t const i = row + x;
        va[i] -= dw::stag_fwd<Acc>(qn, i, st_ax, rd_ax);
      }
    }
  }
}

/* ---- 5. Backward Stage V^T (E_div^T): pure branch-free SIMD ------------- */
template <int Acc, typename T>
DW_HOST_DEVICE void elastic_bwd_sigma_cpu_rows(
    const DwElasticBwdSigmaParams<T>* P, int64_t shot_idx, int64_t r_begin,
    int64_t r_end) {
  int64_t const ny = P->ny, nx = P->nx;
  int64_t const sy = nx, sz = ny * nx;
  int64_t const strides[3] = {sz, sy, 1};
  int64_t const shot_off = shot_idx * P->shot_numel;
  int64_t const z0 = P->z0, y0 = P->y0, y1 = P->y1, x0 = P->x0, x1 = P->x1;
  int64_t const st0 = strides[P->d0];
  int64_t const st1 = P->is_shear ? strides[P->d1] : 1;

  const T* DW_RESTRICT const p0 = P->p0 + shot_off;
  const T* DW_RESTRICT const p1 = P->p1 ? (P->p1 + shot_off) : nullptr;
  T* DW_RESTRICT const sa = P->s_adj + shot_off;
  T const rd0 = P->rd0, rd1 = P->rd1;

  for (int64_t r = r_begin; r < r_end; ++r) {
    int64_t const dy_len = y1 - y0;
    int64_t const z = z0 + r / dy_len;
    int64_t const y = y0 + r % dy_len;
    int64_t const row = z * sz + y * sy;
    if (!P->is_shear) {
#pragma omp simd
      for (int64_t x = x0; x < x1; ++x) {
        int64_t const i = row + x;
        sa[i] -= dw::stag_bwd<Acc>(p0, i, st0, rd0);
      }
    } else if (p1) {
#pragma omp simd
      for (int64_t x = x0; x < x1; ++x) {
        int64_t const i = row + x;
        sa[i] -= dw::stag_fwd<Acc>(p0, i, st0, rd0) +
                 dw::stag_fwd<Acc>(p1, i, st1, rd1);
      }
    }
  }
}

/* ---- 6. 3D Velocity-Carrier Backward Gradient Reconstruction ------------ */
template <int Acc, typename T>
DW_HOST_DEVICE void elastic_bwd_grad_s_3d_vc_cpu_rows(
    const DwElasticBwdGradS3DVcParams<T>* P, int64_t shot_idx, int64_t r_begin,
    int64_t r_end) {
  int64_t const ny = P->ny, nx = P->nx;
  int64_t const sy = nx, sz = ny * nx;
  int64_t const shot_numel = P->shot_numel;
  int64_t const shot_off = shot_idx * shot_numel;
  int64_t const z0 = P->z0, y0 = P->y0, y1 = P->y1, x0 = P->x0, x1 = P->x1;
  int64_t const dy_len = y1 - y0;
  T const dt = P->dt, sr = P->sr;
  uint32_t const ga = P->gm_active_mask, gps = P->gm_per_shot_mask;
  const DwElasticCollarMeta& C = P->collar;

  const T* DW_RESTRICT const vz = P->v_st[0] + shot_off;
  const T* DW_RESTRICT const vy = P->v_st[1] + shot_off;
  const T* DW_RESTRICT const vx = P->v_st[2] + shot_off;
  const T* DW_RESTRICT const mc =
      P->mv_collar ? (P->mv_collar + shot_idx * C.shot_numel) : nullptr;
  const T* DW_RESTRICT const szz = P->s_n[0] + shot_off;
  const T* DW_RESTRICT const syy = P->s_n[1] + shot_off;
  const T* DW_RESTRICT const sxx = P->s_n[2] + shot_off;
  const T* DW_RESTRICT const szy = P->s_sh[0] + shot_off;
  const T* DW_RESTRICT const szx = P->s_sh[1] + shot_off;
  const T* DW_RESTRICT const syx = P->s_sh[2] + shot_off;

  auto gmn = [&](int k) -> T* {
    return (((ga >> k) & 1u) && P->gm_n[k])
               ? (P->gm_n[k] + (((gps >> k) & 1u) ? shot_off : 0))
               : nullptr;
  };
  auto gmsh = [&](int p) -> T* {
    return (((ga >> (4 + p)) & 1u) && P->gm_sh[p])
               ? (P->gm_sh[p] + (((gps >> (4 + p)) & 1u) ? shot_off : 0))
               : nullptr;
  };

  for (int64_t r = r_begin; r < r_end; ++r) {
    int64_t const z = z0 + r / dy_len;
    int64_t const y = y0 + r % dy_len;
    int64_t const row = z * sz + y * sy;
    int const cz_n = mc && (z < C.n_lo_end[0] || z >= C.n_hi_beg[0]);
    int const cy_n = mc && (y < C.n_lo_end[1] || y >= C.n_hi_beg[1]);
    int const cz_h = mc && (z < C.h_lo_end[0] || z >= C.h_hi_beg[0]);
    int const cy_h = mc && (y < C.h_lo_end[1] || y >= C.h_hi_beg[1]);

    if (ga & 15u) {
      for (int64_t x = x0; x < x1; ++x) {
        int64_t const i = row + x;
        T ez = dw::stag_bwd<Acc>(vz, i, sz, P->rd[0]);
        if (cz_n)
          ez += mc[dw_elastic_collar_n_idx(C, 0, z, y, x, ny, nx, z0, y0, x0)];
        T ey = dw::stag_bwd<Acc>(vy, i, sy, P->rd[1]);
        if (cy_n)
          ey += mc[dw_elastic_collar_n_idx(C, 1, z, y, x, ny, nx, z0, y0, x0)];
        T ex = dw::stag_bwd<Acc>(vx, i, 1, P->rd[2]);
        if (mc && (x < C.n_lo_end[2] || x >= C.n_hi_beg[2]))
          ex += mc[dw_elastic_collar_n_idx(C, 2, z, y, x, ny, nx, z0, y0, x0)];

        T const szv = szz[i], syv = syy[i], sxv = sxx[i];
        if (P->mode == 0) {
          T gl, gm;
          dw::phys::dw_phys_elastic_iso_norm_3d_grad(dt, szv, syv, sxv, ez, ey,
                                                     ex, gl, gm);
          if (T* dst = gmn(0)) dst[i] += gl * sr;
          if (T* dst = gmn(1)) dst[i] += gm * sr;
        } else {
          T v11, v12, v13, v33;
          dw::phys::dw_phys_elastic_vti_norm_3d_grad(dt, szv, syv, sxv, ez, ey,
                                                     ex, v11, v12, v13, v33);
          if (T* dst = gmn(0)) dst[i] += v11 * sr;
          if (T* dst = gmn(1)) dst[i] += v12 * sr;
          if (T* dst = gmn(2)) dst[i] += v13 * sr;
          if (T* dst = gmn(3)) dst[i] += v33 * sr;
        }
      }
    }

    /* Shear pair 0: szy (z < z1_h && y < y1_h) */
    if (z < P->z1_h && y < P->y1_h && ((ga >> 4) & 1u)) {
      T* g_m1 = gmsh(0);
      if (g_m1) {
        for (int64_t x = x0; x < x1; ++x) {
          int64_t const i = row + x;
          T d12 = dw::stag_fwd<Acc>(vz, i, sy, P->rd[1]);
          if (cy_h)
            d12 += mc[dw_elastic_collar_sh_idx(C, 0, 1, z, y, x, ny, nx, z0, y0,
                                               x0)];
          T d21 = dw::stag_fwd<Acc>(vy, i, sz, P->rd[0]);
          if (cz_h)
            d21 += mc[dw_elastic_collar_sh_idx(C, 1, 0, z, y, x, ny, nx, z0, y0,
                                               x0)];
          g_m1[i] += dt * szy[i] * (d12 + d21) * sr;
        }
      }
    }

    /* Shear pair 1: szx (z < z1_h && x < x1_h) */
    if (z < P->z1_h && ((ga >> 5) & 1u)) {
      T* g_m1 = gmsh(1);
      if (g_m1) {
        int64_t const x_end = (x1 < P->x1_h) ? x1 : P->x1_h;
        for (int64_t x = x0; x < x_end; ++x) {
          int64_t const i = row + x;
          T d12 = dw::stag_fwd<Acc>(vz, i, 1, P->rd[2]);
          if (mc && (x < C.h_lo_end[2] || x >= C.h_hi_beg[2]))
            d12 += mc[dw_elastic_collar_sh_idx(C, 2, 2, z, y, x, ny, nx, z0, y0,
                                               x0)];
          T d21 = dw::stag_fwd<Acc>(vx, i, sz, P->rd[0]);
          if (cz_h)
            d21 += mc[dw_elastic_collar_sh_idx(C, 3, 0, z, y, x, ny, nx, z0, y0,
                                               x0)];
          g_m1[i] += dt * szx[i] * (d12 + d21) * sr;
        }
      }
    }

    /* Shear pair 2: syx (y < y1_h && x < x1_h) */
    if (y < P->y1_h && ((ga >> 6) & 1u)) {
      T* g_m1 = gmsh(2);
      if (g_m1) {
        int64_t const x_end = (x1 < P->x1_h) ? x1 : P->x1_h;
        for (int64_t x = x0; x < x_end; ++x) {
          int64_t const i = row + x;
          T d12 = dw::stag_fwd<Acc>(vy, i, 1, P->rd[2]);
          if (mc && (x < C.h_lo_end[2] || x >= C.h_hi_beg[2]))
            d12 += mc[dw_elastic_collar_sh_idx(C, 4, 2, z, y, x, ny, nx, z0, y0,
                                               x0)];
          T d21 = dw::stag_fwd<Acc>(vx, i, sy, P->rd[1]);
          if (cy_h)
            d21 += mc[dw_elastic_collar_sh_idx(C, 5, 1, z, y, x, ny, nx, z0, y0,
                                               x0)];
          g_m1[i] += dt * syx[i] * (d12 + d21) * sr;
        }
      }
    }
  }
}

} /* namespace */

DW_DEFINE_CPU_ROW_KERNEL_ACC(dw_elastic_fwd_v_cpu, DwElasticFwdVParams,
                             elastic_fwd_v_cpu_rows, 2048)
DW_DEFINE_CPU_ROW_KERNEL_ACC(dw_elastic_fwd_norm_cpu, DwElasticFwdNormParams,
                             elastic_fwd_norm_cpu_rows, 2048)
DW_DEFINE_CPU_ROW_KERNEL_ACC(dw_elastic_fwd_shear_cpu, DwElasticFwdShearParams,
                             elastic_fwd_shear_cpu_rows, 2048)
DW_DEFINE_CPU_ROW_KERNEL_ACC(dw_elastic_bwd_v_cpu, DwElasticBwdVParams,
                             elastic_bwd_v_cpu_rows, 2048)
DW_DEFINE_CPU_ROW_KERNEL_ACC(dw_elastic_bwd_sigma_cpu, DwElasticBwdSigmaParams,
                             elastic_bwd_sigma_cpu_rows, 2048)
DW_DEFINE_CPU_ROW_KERNEL_ACC(dw_elastic_bwd_grad_s_3d_vc_cpu,
                             DwElasticBwdGradS3DVcParams,
                             elastic_bwd_grad_s_3d_vc_cpu_rows, 2048)
