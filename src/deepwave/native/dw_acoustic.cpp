/* dw_acoustic.cpp — CPU O(D) L1 row-tiled acoustic / viscoacoustic / VTI
 * kernels (compiled 4x for DW_ACC=2,4,6,8). */
#ifndef DW_ACC
#error "DW_ACC must be defined to 2, 4, 6, or 8"
#endif

#include "dw_acoustic.h"

#include "dw_dispatch.h"
#include "dw_stencils.h"
#include "physics_gen/dw_constitutive_acoustic.h"

namespace {

/* Return row pointer into the packed acoustic psi-collar buffer for a non-X
 * PML axis (axis 0 or 1), or nullptr if `base` is null. */
template <typename PtrT>
DW_HOST_DEVICE PtrT dw_acoustic_collar_row(PtrT base,
                                           const DwAcousticCollarMeta& c,
                                           int axis, int64_t z, int64_t y,
                                           int64_t z0, int64_t y0, int64_t ny,
                                           int64_t nx) {
  if (!base) return nullptr;
  int64_t const coord = (axis == 0) ? z : y;
  int64_t const orig = (axis == 0) ? z0 : y0;
  int64_t const packed = (coord < c.lo_end[axis])
                             ? (coord - orig)
                             : (c.lo_cnt[axis] + (coord - c.hi_beg[axis]));
  int64_t const row_off = (axis == 0) ? ((packed * ny + y) * nx)
                                      : ((z * c.slab_len[1] + packed) * nx);
  return base + c.ax_off[axis] + row_off;
}

/* ---- Stage V Forward (one axis) ----------------------------------------- */
template <int Acc, typename T>
DW_HOST_DEVICE void acoustic_fwd_v_cpu_rows(const DwAcousticFwdVParams<T>* P,
                                            int64_t shot_idx, int64_t r_begin,
                                            int64_t r_end) {
  int64_t const ny = P->ny, nx = P->nx;
  int64_t const sy = nx, sz = ny * nx;
  int64_t const shot_off = shot_idx * P->shot_numel;
  int32_t const ndim = P->ndim, axis = P->axis, is_mpml = P->is_mpml;
  int64_t const z0 = P->z0;
  int64_t const y0 = P->y0, y1 = P->y1;
  int64_t const x0 = P->x0, x1 = P->x1;
  int64_t const pz0 = P->pml_z0, pz1 = P->pml_z1;
  int64_t const py0 = P->pml_y0, py1 = P->pml_y1;
  int64_t const px0 = P->pml_x0, px1 = P->pml_x1;
  int64_t const stride = (axis == 0) ? sz : ((axis == 1) ? sy : 1);

  const T* DW_RESTRICT const p = P->p + shot_off;
  T* DW_RESTRICT const v = P->v ? (P->v + shot_off) : nullptr;
  T* DW_RESTRICT const psi = P->psi + shot_idx * P->slab.shot_numel[axis];
  T* DW_RESTRICT const bst = P->b_store ? (P->b_store + shot_off) : nullptr;
  T* DW_RESTRICT const dp_out =
      P->dp_bg_out ? (P->dp_bg_out + shot_off) : nullptr;
  const T* DW_RESTRICT const dp_in =
      P->dp_bg_in ? (P->dp_bg_in + shot_off) : nullptr;
  const T* DW_RESTRICT const buoy =
      P->buoy ? (P->buoy + (P->b_batched ? shot_off : 0)) : nullptr;
  const T* DW_RESTRICT const dbuoy =
      P->dbuoy ? (P->dbuoy + (P->db_batched ? shot_off : 0)) : nullptr;
  const T* DW_RESTRICT const ah = P->ah;
  const T* DW_RESTRICT const bh = P->bh;
  T const s_dt = P->sign_v * P->dt;
  T const rd = P->rd;
  int const is_unit = (axis == 2);
  int const fast_std = (v != nullptr && buoy != nullptr && !dp_out && !dp_in);

  DwXSeg const xs = dw_make_xseg(x0, x1, px0, px1);

  for (int64_t r = r_begin; r < r_end; ++r) {
    int64_t const dy_len = y1 - y0;
    int64_t const z = z0 + r / dy_len;
    int64_t const y = y0 + r % dy_len;
    int64_t const row = z * sz + y * sy;
    int const in_z = (ndim >= 3) && (z < pz0 || z >= pz1);
    int const in_y = (ndim >= 2) && (y < py0 || y >= py1);
    int64_t const coord_zy = (axis == 0) ? z : y;

    for (int s = 0; s < 3; ++s) {
      int64_t const xs0 = xs.lo[s], xs1 = xs.hi[s];
      if (xs0 >= xs1) continue;
      int const in_x = xs.pml[s];
      int const pml_active =
          is_mpml ? (in_z || in_y || in_x)
                  : ((axis == 0) ? in_z : ((axis == 1) ? in_y : in_x));

      if (!pml_active && fast_std) {
        if (bst) {
          if (is_unit) {
#pragma omp simd
            for (int64_t x = xs0; x < xs1; ++x) {
              int64_t const i = row + x;
              T const dp = dw::stag_fwd<Acc>(p, i, 1, rd);
              bst[i] = dp;
              T dv;
              dw::phys::dw_phys_staggered_vel_fwd(s_dt, buoy[i], dp, dv);
              v[i] += dv;
            }
          } else {
#pragma omp simd
            for (int64_t x = xs0; x < xs1; ++x) {
              int64_t const i = row + x;
              T const dp = dw::stag_fwd<Acc>(p, i, stride, rd);
              bst[i] = dp;
              T dv;
              dw::phys::dw_phys_staggered_vel_fwd(s_dt, buoy[i], dp, dv);
              v[i] += dv;
            }
          }
        } else {
          if (is_unit) {
#pragma omp simd
            for (int64_t x = xs0; x < xs1; ++x) {
              int64_t const i = row + x;
              T dv;
              dw::phys::dw_phys_staggered_vel_fwd(
                  s_dt, buoy[i], dw::stag_fwd<Acc>(p, i, 1, rd), dv);
              v[i] += dv;
            }
          } else {
#pragma omp simd
            for (int64_t x = xs0; x < xs1; ++x) {
              int64_t const i = row + x;
              T dv;
              dw::phys::dw_phys_staggered_vel_fwd(
                  s_dt, buoy[i], dw::stag_fwd<Acc>(p, i, stride, rd), dv);
              v[i] += dv;
            }
          }
        }
      } else if (!pml_active) {
#pragma omp simd
        for (int64_t x = xs0; x < xs1; ++x) {
          int64_t const i = row + x;
          T const dp = is_unit ? dw::stag_fwd<Acc>(p, i, 1, rd)
                               : dw::stag_fwd<Acc>(p, i, stride, rd);
          if (dp_out) dp_out[i] = dp;
          if (bst) bst[i] = dp;
          if (v && buoy) {
            T dv;
            if (dp_in && dbuoy)
              dw::phys::dw_phys_staggered_vel_born_sc_fwd(
                  s_dt, buoy[i], dbuoy[i], dp, dp_in[i], dv);
            else
              dw::phys::dw_phys_staggered_vel_fwd(s_dt, buoy[i], dp, dv);
            v[i] += dv;
          }
        }
      } else if (!is_mpml && axis != 2) {
        T const a0 = ah[coord_zy], b0 = bh[coord_zy];
        int64_t const row_s = dw_slab_row_base(P->slab, axis, z, y, 0, ny, nx);
        T* DW_RESTRICT const pc_row = dw_acoustic_collar_row(
            P->psi_collar ? (P->psi_collar + shot_idx * P->collar.shot_numel)
                          : nullptr,
            P->collar, axis, z, y, z0, y0, ny, nx);
        if (fast_std && bst) {
#pragma omp simd
          for (int64_t x = xs0; x < xs1; ++x) {
            int64_t const i = row + x;
            int64_t const si = row_s + x;
            T dp = dw::stag_fwd<Acc>(p, i, stride, rd);
            T const m = a0 * psi[si] + b0 * dp;
            psi[si] = m;
            dp += m;
            bst[i] = dp;
            T dv;
            dw::phys::dw_phys_staggered_vel_fwd(s_dt, buoy[i], dp, dv);
            v[i] += dv;
          }
        } else if (fast_std && pc_row) {
#pragma omp simd
          for (int64_t x = xs0; x < xs1; ++x) {
            int64_t const i = row + x;
            int64_t const si = row_s + x;
            T dp = dw::stag_fwd<Acc>(p, i, stride, rd);
            T const m = a0 * psi[si] + b0 * dp;
            psi[si] = m;
            pc_row[x] = m;
            T dv;
            dw::phys::dw_phys_staggered_vel_fwd(s_dt, buoy[i], dp + m, dv);
            v[i] += dv;
          }
        } else if (fast_std) {
#pragma omp simd
          for (int64_t x = xs0; x < xs1; ++x) {
            int64_t const i = row + x;
            int64_t const si = row_s + x;
            T dp = dw::stag_fwd<Acc>(p, i, stride, rd);
            T const m = a0 * psi[si] + b0 * dp;
            psi[si] = m;
            T dv;
            dw::phys::dw_phys_staggered_vel_fwd(s_dt, buoy[i], dp + m, dv);
            v[i] += dv;
          }
        } else {
#pragma omp simd
          for (int64_t x = xs0; x < xs1; ++x) {
            int64_t const i = row + x;
            int64_t const si = row_s + x;
            T dp = dw::stag_fwd<Acc>(p, i, stride, rd);
            T const m = a0 * psi[si] + b0 * dp;
            psi[si] = m;
            if (pc_row) pc_row[x] = m;
            dp += m;
            if (dp_out) dp_out[i] = dp;
            if (bst) bst[i] = dp;
            if (v && buoy) {
              T dv;
              if (dp_in && dbuoy)
                dw::phys::dw_phys_staggered_vel_born_sc_fwd(
                    s_dt, buoy[i], dbuoy[i], dp, dp_in[i], dv);
              else
                dw::phys::dw_phys_staggered_vel_fwd(s_dt, buoy[i], dp, dv);
              v[i] += dv;
            }
          }
        }
      } else {
        int64_t const row_s =
            dw_slab_row_base(P->slab, axis, z, y, xs0, ny, nx);
        T* DW_RESTRICT const pc_x =
            (!is_mpml && P->psi_collar)
                ? (P->psi_collar + shot_idx * P->collar.shot_numel +
                   P->collar.ax_off[2] + (z * ny + y) * P->collar.slab_len[2])
                : nullptr;
        int64_t const pc_xoff =
            pc_x ? ((xs0 < P->collar.lo_end[2])
                        ? (-x0)
                        : (P->collar.lo_cnt[2] - P->collar.hi_beg[2]))
                 : 0;
#pragma omp simd
        for (int64_t x = xs0; x < xs1; ++x) {
          int64_t const i = row + x;
          int64_t const si = row_s + x;
          T dp = is_unit ? dw::stag_fwd<Acc>(p, i, 1, rd)
                         : dw::stag_fwd<Acc>(p, i, stride, rd);
          T const a0 = is_mpml ? ah[i] : ah[x];
          T const b0 = is_mpml ? bh[i] : bh[x];
          T const m = a0 * psi[si] + b0 * dp;
          psi[si] = m;
          if (pc_x) pc_x[x + pc_xoff] = m;
          dp += m;
          if (dp_out) dp_out[i] = dp;
          if (bst) bst[i] = dp;
          if (v && buoy) {
            T dv;
            if (dp_in && dbuoy)
              dw::phys::dw_phys_staggered_vel_born_sc_fwd(
                  s_dt, buoy[i], dbuoy[i], dp, dp_in[i], dv);
            else
              dw::phys::dw_phys_staggered_vel_fwd(s_dt, buoy[i], dp, dv);
            v[i] += dv;
          }
        }
      }
    }
  }
}

/* ---- Stage P Forward (O(D) L1 row-tiled divergence + rheology) ---------- */
template <int Acc, typename T>
DW_HOST_DEVICE void acoustic_fwd_p_cpu_rows(const DwAcousticFwdPParams<T>* P,
                                            int64_t shot_idx, int64_t r_begin,
                                            int64_t r_end) {
  int64_t const ny = P->ny, nx = P->nx;
  int64_t const sy = nx, sz = ny * nx;
  int64_t const shot_numel = P->shot_numel;
  int64_t const shot_off = shot_idx * shot_numel;
  int64_t const r_lstride = P->n_shots * shot_numel;
  int32_t const ndim = P->ndim, rheo = P->rheo_kind, is_mpml = P->is_mpml;
  int32_t const n_mech = P->n_mech, ar_is_1d = P->ar_is_1d;
  int64_t const z0 = P->z0;
  int64_t const y0 = P->y0, y1 = P->y1;
  int64_t const x0 = P->x0, x1 = P->x1;
  int64_t const pz0 = P->pml_z0, pz1 = P->pml_z1;
  int64_t const py0 = P->pml_y0, py1 = P->pml_y1;
  int64_t const px0 = P->pml_x0, px1 = P->pml_x1;

  const T* DW_RESTRICT const vz = P->vz ? (P->vz + shot_off) : nullptr;
  const T* DW_RESTRICT const vy = P->vy ? (P->vy + shot_off) : nullptr;
  const T* DW_RESTRICT const vx = P->vx + shot_off;
  T* DW_RESTRICT const p = P->p ? (P->p + shot_off) : nullptr;
  T* DW_RESTRICT const sh = P->sh ? (P->sh + shot_off) : nullptr;
  T* DW_RESTRICT const rmem = P->rmem ? (P->rmem + shot_off) : nullptr;
  T* DW_RESTRICT const phiz =
      P->phi_z ? (P->phi_z + shot_idx * P->slab.shot_numel[0]) : nullptr;
  T* DW_RESTRICT const phiy =
      P->phi_y ? (P->phi_y + shot_idx * P->slab.shot_numel[1]) : nullptr;
  T* DW_RESTRICT const phix = P->phi_x + shot_idx * P->slab.shot_numel[2];

  const T* DW_RESTRICT const m0 =
      P->m0 ? (P->m0 + (P->m0_batched ? shot_off : 0)) : nullptr;
  const T* DW_RESTRICT const m1 =
      P->m1 ? (P->m1 + ((P->m1_batched && rheo != 2) ? shot_off : 0)) : nullptr;
  const T* DW_RESTRICT const m2 =
      P->m2 ? (P->m2 + ((P->m2_batched && rheo != 2) ? shot_off : 0)) : nullptr;

  T* DW_RESTRICT const st0 = P->store0 ? (P->store0 + shot_off) : nullptr;
  T* DW_RESTRICT const st1 = P->store1 ? (P->store1 + shot_off) : nullptr;
  T* DW_RESTRICT const st2 = P->store2 ? (P->store2 + shot_off) : nullptr;
  T* DW_RESTRICT const div_out =
      P->div_bg_out ? (P->div_bg_out + shot_off) : nullptr;
  const T* DW_RESTRICT const div_in =
      P->div_bg_in ? (P->div_bg_in + shot_off) : nullptr;

  const T* DW_RESTRICT const az = P->az;
  const T* DW_RESTRICT const bz = P->bz;
  const T* DW_RESTRICT const ay = P->ay;
  const T* DW_RESTRICT const by = P->by;
  const T* DW_RESTRICT const ax = P->ax;
  const T* DW_RESTRICT const bx = P->bx;
  T const dt = P->dt, half_dt = T(0.5) * P->dt;
  T const rdz = P->rdz, rdy = P->rdy, rdx = P->rdx;
  int32_t const do_sdiv = P->store_div, do_sr = P->store_r;

  DwXSeg const xs = dw_make_xseg(x0, x1, px0, px1);

  alignas(64) T ex_buf[DW_TILE_X];
  alignas(64) T ey_buf[DW_TILE_X];
  alignas(64) T ez_buf[DW_TILE_X];

  for (int64_t r = r_begin; r < r_end; ++r) {
    int64_t const dy_len = y1 - y0;
    int64_t const z = z0 + r / dy_len;
    int64_t const y = y0 + r % dy_len;
    int64_t const row = z * sz + y * sy;
    int const in_z = (ndim >= 3) && (z < pz0 || z >= pz1);
    int const in_y = (ndim >= 2) && (y < py0 || y >= py1);

    for (int s = 0; s < 3; ++s) {
      int64_t const xs0 = xs.lo[s], xs1 = xs.hi[s];
      if (xs0 >= xs1) continue;
      int const in_x = xs.pml[s];
      int const pz = is_mpml ? (in_z || in_y || in_x) : in_z;
      int const py = is_mpml ? (in_z || in_y || in_x) : in_y;
      int const px = is_mpml ? (in_z || in_y || in_x) : in_x;

      for (int64_t xb = xs0; xb < xs1; xb += DW_TILE_X) {
        int64_t const n = (xb + DW_TILE_X < xs1) ? DW_TILE_X : (xs1 - xb);
        int64_t const r0 = row + xb;

        /* X divergence */
        if (!px) {
#pragma omp simd
          for (int64_t k = 0; k < n; ++k)
            ex_buf[k] = dw::stag_bwd<Acc>(vx, r0 + k, 1, rdx);
        } else {
          int64_t const rx0 =
              dw_slab_row_base(P->slab, 2, z, y, xs0, ny, nx) + xb;
#pragma omp simd
          for (int64_t k = 0; k < n; ++k) {
            int64_t const i = r0 + k;
            int64_t const ix = rx0 + k;
            int64_t const x = xb + k;
            T d = dw::stag_bwd<Acc>(vx, i, 1, rdx);
            T const a0 = is_mpml ? ax[i] : ax[x];
            T const b0 = is_mpml ? bx[i] : bx[x];
            T const m = a0 * phix[ix] + b0 * d;
            phix[ix] = m;
            ex_buf[k] = d + m;
          }
        }

        /* Y divergence */
        if (ndim >= 2) {
          if (!py) {
#pragma omp simd
            for (int64_t k = 0; k < n; ++k)
              ey_buf[k] = dw::stag_bwd<Acc>(vy, r0 + k, sy, rdy);
          } else if (!is_mpml) {
            T const a0 = ay[y], b0 = by[y];
            int64_t const ry0 =
                dw_slab_row_base(P->slab, 1, z, y, 0, ny, nx) + xb;
#pragma omp simd
            for (int64_t k = 0; k < n; ++k) {
              int64_t const i = r0 + k;
              int64_t const iy = ry0 + k;
              T d = dw::stag_bwd<Acc>(vy, i, sy, rdy);
              T const m = a0 * phiy[iy] + b0 * d;
              phiy[iy] = m;
              ey_buf[k] = d + m;
            }
          } else {
#pragma omp simd
            for (int64_t k = 0; k < n; ++k) {
              int64_t const i = r0 + k;
              T d = dw::stag_bwd<Acc>(vy, i, sy, rdy);
              T const m = ay[i] * phiy[i] + by[i] * d;
              phiy[i] = m;
              ey_buf[k] = d + m;
            }
          }
        }

        /* Z divergence */
        if (ndim >= 3) {
          if (!pz) {
#pragma omp simd
            for (int64_t k = 0; k < n; ++k)
              ez_buf[k] = dw::stag_bwd<Acc>(vz, r0 + k, sz, rdz);
          } else if (!is_mpml) {
            T const a0 = az[z], b0 = bz[z];
            int64_t const rz0 =
                dw_slab_row_base(P->slab, 0, z, y, 0, ny, nx) + xb;
#pragma omp simd
            for (int64_t k = 0; k < n; ++k) {
              int64_t const i = r0 + k;
              int64_t const iz = rz0 + k;
              T d = dw::stag_bwd<Acc>(vz, i, sz, rdz);
              T const m = a0 * phiz[iz] + b0 * d;
              phiz[iz] = m;
              ez_buf[k] = d + m;
            }
          } else {
#pragma omp simd
            for (int64_t k = 0; k < n; ++k) {
              int64_t const i = r0 + k;
              T d = dw::stag_bwd<Acc>(vz, i, sz, rdz);
              T const m = az[i] * phiz[i] + bz[i] * d;
              phiz[i] = m;
              ez_buf[k] = d + m;
            }
          }
        }

        /* Pointwise constitutive law directly on L1 tile! */
        if (rheo == 0) {
          if (ndim == 3) {
#pragma omp simd
            for (int64_t k = 0; k < n; ++k) ex_buf[k] += ey_buf[k] + ez_buf[k];
          } else if (ndim == 2) {
#pragma omp simd
            for (int64_t k = 0; k < n; ++k) ex_buf[k] += ey_buf[k];
          }
          if (div_out) {
#pragma omp simd
            for (int64_t k = 0; k < n; ++k) div_out[r0 + k] = ex_buf[k];
          }
          if (do_sdiv && st0) {
#pragma omp simd
            for (int64_t k = 0; k < n; ++k) st0[r0 + k] = ex_buf[k];
          }
          if (p && m0) {
#pragma omp simd
            for (int64_t k = 0; k < n; ++k) {
              int64_t const i = r0 + k;
              T dp_inc;
              dw::phys::dw_phys_acoustic_iso_fwd(dt, m0[i], ex_buf[k], dp_inc);
              p[i] += dp_inc;
            }
          }
        } else if (rheo == 1) {
          if (ndim == 3) {
#pragma omp simd
            for (int64_t k = 0; k < n; ++k) ex_buf[k] += ey_buf[k] + ez_buf[k];
          } else if (ndim == 2) {
#pragma omp simd
            for (int64_t k = 0; k < n; ++k) ex_buf[k] += ey_buf[k];
          }
          if (do_sdiv && st0) {
#pragma omp simd
            for (int64_t k = 0; k < n; ++k) st0[r0 + k] = ex_buf[k];
          }
#pragma omp simd
          for (int64_t k = 0; k < n; ++k) {
            int64_t const i = r0 + k;
            T dp_inc;
            dw::phys::dw_phys_acoustic_born_sc_fwd(dt, m0[i], m1[i], ex_buf[k],
                                                   div_in[i], dp_inc);
            p[i] += dp_inc;
          }
        } else if (rheo == 2) {
          alignas(64) T sum_r[DW_TILE_X];
          if (ndim == 3) {
#pragma omp simd
            for (int64_t k = 0; k < n; ++k) {
              ex_buf[k] += ey_buf[k] + ez_buf[k];
              sum_r[k] = T(0);
            }
          } else if (ndim == 2) {
#pragma omp simd
            for (int64_t k = 0; k < n; ++k) {
              ex_buf[k] += ey_buf[k];
              sum_r[k] = T(0);
            }
          } else {
#pragma omp simd
            for (int64_t k = 0; k < n; ++k) sum_r[k] = T(0);
          }
          if (do_sdiv && st0) {
#pragma omp simd
            for (int64_t k = 0; k < n; ++k) st0[r0 + k] = ex_buf[k];
          }
          for (int32_t l = 0; l < n_mech; ++l) {
            T* DW_RESTRICT const rl = rmem + (int64_t)l * r_lstride + r0;
            const T* DW_RESTRICT const c2l =
                m1 + (int64_t)l * (P->m1_batched ? r_lstride : shot_numel) +
                (P->m1_batched ? (shot_off + r0) : r0);
            T* DW_RESTRICT const rstl =
                (do_sr && l < DW_MAX_MECH_C && P->r_stores[l])
                    ? (P->r_stores[l] + shot_off + r0)
                    : nullptr;
            if (ar_is_1d) {
              T const ar_v = m2[l];
              if (rstl) {
#pragma omp simd
                for (int64_t k = 0; k < n; ++k) {
                  T r_st = rl[k];
                  rstl[k] = r_st;
                  dw::phys::dw_phys_gsls_acoustic_step_fwd(
                      ar_v, c2l[k], ex_buf[k], r_st, sum_r[k]);
                  rl[k] = r_st;
                }
              } else {
#pragma omp simd
                for (int64_t k = 0; k < n; ++k) {
                  T r_st = rl[k];
                  dw::phys::dw_phys_gsls_acoustic_step_fwd(
                      ar_v, c2l[k], ex_buf[k], r_st, sum_r[k]);
                  rl[k] = r_st;
                }
              }
            } else {
              const T* DW_RESTRICT const arl =
                  m2 + (int64_t)l * (P->m2_batched ? r_lstride : shot_numel) +
                  (P->m2_batched ? (shot_off + r0) : r0);
              if (rstl) {
#pragma omp simd
                for (int64_t k = 0; k < n; ++k) {
                  T r_st = rl[k];
                  rstl[k] = r_st;
                  dw::phys::dw_phys_gsls_acoustic_step_fwd(
                      arl[k], c2l[k], ex_buf[k], r_st, sum_r[k]);
                  rl[k] = r_st;
                }
              } else {
#pragma omp simd
                for (int64_t k = 0; k < n; ++k) {
                  T r_st = rl[k];
                  dw::phys::dw_phys_gsls_acoustic_step_fwd(
                      arl[k], c2l[k], ex_buf[k], r_st, sum_r[k]);
                  rl[k] = r_st;
                }
              }
            }
          }
#pragma omp simd
          for (int64_t k = 0; k < n; ++k) {
            int64_t const i = r0 + k;
            p[i] -= dt * m0[i] * ex_buf[k] + half_dt * sum_r[k];
          }
        } else {
          if (do_sdiv) {
            if (ndim == 3 && st0) {
#pragma omp simd
              for (int64_t k = 0; k < n; ++k) st0[r0 + k] = ez_buf[k];
            }
            if (ndim == 3 && st1 && !st2) {
#pragma omp simd
              for (int64_t k = 0; k < n; ++k)
                st1[r0 + k] = ey_buf[k] + ex_buf[k];
            } else {
              if (st1) {
#pragma omp simd
                for (int64_t k = 0; k < n; ++k) st1[r0 + k] = ey_buf[k];
              }
              if (st2) {
#pragma omp simd
                for (int64_t k = 0; k < n; ++k) st2[r0 + k] = ex_buf[k];
              }
            }
          }
          if (ndim == 3) {
#pragma omp simd
            for (int64_t k = 0; k < n; ++k) {
              int64_t const i = r0 + k;
              T sv_inc, sh_inc;
              dw::phys::dw_phys_acoustic_vti_fwd(
                  dt, m0[i], m1[i], m2[i], ez_buf[k], ey_buf[k] + ex_buf[k],
                  sv_inc, sh_inc);
              p[i] += sv_inc;
              sh[i] += sh_inc;
            }
          } else {
#pragma omp simd
            for (int64_t k = 0; k < n; ++k) {
              int64_t const i = r0 + k;
              T sv_inc, sh_inc;
              dw::phys::dw_phys_acoustic_vti_fwd(dt, m0[i], m1[i], m2[i],
                                                 ey_buf[k], ex_buf[k], sv_inc,
                                                 sh_inc);
              p[i] += sv_inc;
              sh[i] += sh_inc;
            }
          }
        }
      }
    }
  }
}

/* ---- Stage V^T Backward (pure kinematic, one axis, ZERO models!) -------- */
template <int Acc, typename T>
DW_HOST_DEVICE void acoustic_bwd_v_cpu_rows(const DwAcousticBwdVParams<T>* P,
                                            int64_t shot_idx, int64_t r_begin,
                                            int64_t r_end) {
  int64_t const ny = P->ny, nx = P->nx;
  int64_t const sy = nx, sz = ny * nx;
  int64_t const shot_off = shot_idx * P->shot_numel;
  int32_t const ndim = P->ndim, axis = P->axis, is_mpml = P->is_mpml;
  int64_t const z0 = P->z0;
  int64_t const y0 = P->y0, y1 = P->y1;
  int64_t const x0 = P->x0, x1 = P->x1;
  int64_t const pz0 = P->pml_z0, pz1 = P->pml_z1;
  int64_t const py0 = P->pml_y0, py1 = P->pml_y1;
  int64_t const px0 = P->pml_x0, px1 = P->pml_x1;
  int64_t const stride = (axis == 0) ? sz : ((axis == 1) ? sy : 1);

  const T* DW_RESTRICT const dbar = P->dbar + shot_off;
  const T* DW_RESTRICT const phi = P->phi + shot_idx * P->slab.shot_numel[axis];
  T* DW_RESTRICT const v_adj = P->v_adj + shot_off;
  const T* DW_RESTRICT const b = P->b;
  T const rd = P->rd;

  DwXSeg const xs = dw_make_xseg(x0, x1, px0, px1);

  for (int64_t r = r_begin; r < r_end; ++r) {
    int64_t const dy_len = y1 - y0;
    int64_t const z = z0 + r / dy_len;
    int64_t const y = y0 + r % dy_len;
    int64_t const row = z * sz + y * sy;
    int const in_z = (ndim >= 3) && (z < pz0 || z >= pz1);
    int const in_y = (ndim >= 2) && (y < py0 || y >= py1);
    int64_t const c_ax = (axis == 0) ? z : y;

    for (int s = 0; s < 3; ++s) {
      int64_t const xs0 = xs.lo[s], xs1 = xs.hi[s];
      if (xs0 >= xs1) continue;
      int const in_x = xs.pml[s];
      int const pml_active =
          is_mpml ? (in_z || in_y || in_x)
                  : ((axis == 0) ? in_z : ((axis == 1) ? in_y : in_x));

      if (!pml_active) {
        if (axis == 2) {
#pragma omp simd
          for (int64_t x = xs0; x < xs1; ++x) {
            int64_t const i = row + x;
            v_adj[i] += -dw::stag_fwd<Acc>(dbar, i, 1, rd);
          }
        } else {
#pragma omp simd
          for (int64_t x = xs0; x < xs1; ++x) {
            int64_t const i = row + x;
            v_adj[i] += -dw::stag_fwd<Acc>(dbar, i, stride, rd);
          }
        }
      } else {
        int64_t const row_s =
            dw_slab_row_base(P->slab, axis, z, y, xs0, ny, nx);
#pragma omp simd
        for (int64_t x = xs0; x < xs1; ++x) {
          int64_t const i = row + x;
          int64_t const si = row_s + x;
          auto term = [&](int d) -> T {
            int64_t const off = i + (int64_t)d * stride;
            T const bd = is_mpml ? b[off] : b[(axis == 2 ? x : c_ax) + d];
            return (T(1) + bd) * dbar[off] + bd * phi[si + (int64_t)d * stride];
          };
          v_adj[i] += -dw::stag_fwd_fn<Acc, T>(term, rd);
        }
      }
    }
  }
}

/* ---- Stage P^T Backward (pure kinematic, O(D) L1 row-tiled, ZERO models!) */
template <int Acc, typename T>
DW_HOST_DEVICE void acoustic_bwd_p_cpu_rows(const DwAcousticBwdPParams<T>* P,
                                            int64_t shot_idx, int64_t r_begin,
                                            int64_t r_end) {
  int64_t const ny = P->ny, nx = P->nx;
  int64_t const sy = nx, sz = ny * nx;
  int64_t const shot_off = shot_idx * P->shot_numel;
  int32_t const ndim = P->ndim, is_vti = P->is_vti, is_mpml = P->is_mpml;
  int64_t const z0 = P->z0;
  int64_t const y0 = P->y0, y1 = P->y1;
  int64_t const x0 = P->x0, x1 = P->x1;
  int64_t const pz0 = P->pml_z0, pz1 = P->pml_z1;
  int64_t const py0 = P->pml_y0, py1 = P->pml_y1;
  int64_t const px0 = P->pml_x0, px1 = P->pml_x1;

  const T* DW_RESTRICT const bbarz =
      P->bbar_z ? (P->bbar_z + shot_off) : nullptr;
  const T* DW_RESTRICT const bbary =
      P->bbar_y ? (P->bbar_y + shot_off) : nullptr;
  const T* DW_RESTRICT const bbarx = P->bbar_x + shot_off;
  int64_t const shot_off_z = shot_idx * P->slab.shot_numel[0];
  int64_t const shot_off_y = shot_idx * P->slab.shot_numel[1];
  int64_t const shot_off_x = shot_idx * P->slab.shot_numel[2];
  const T* DW_RESTRICT const psiz =
      P->psi_z ? (P->psi_z + shot_off_z) : nullptr;
  const T* DW_RESTRICT const psiy =
      P->psi_y ? (P->psi_y + shot_off_y) : nullptr;
  const T* DW_RESTRICT const psix = P->psi_x + shot_off_x;
  const T* DW_RESTRICT const dbarz =
      P->dbar_z ? (P->dbar_z + shot_off) : nullptr;
  const T* DW_RESTRICT const dbary =
      P->dbar_y ? (P->dbar_y + shot_off) : nullptr;
  const T* DW_RESTRICT const dbarx =
      P->dbar_x ? (P->dbar_x + shot_off) : nullptr;
  T* DW_RESTRICT const phiz = P->phi_z ? (P->phi_z + shot_off_z) : nullptr;
  T* DW_RESTRICT const phiy = P->phi_y ? (P->phi_y + shot_off_y) : nullptr;
  T* DW_RESTRICT const phix = P->phi_x ? (P->phi_x + shot_off_x) : nullptr;
  T* DW_RESTRICT const padj = P->p_adj + shot_off;
  T* DW_RESTRICT const shadj = P->sh_adj ? (P->sh_adj + shot_off) : nullptr;

  const T* DW_RESTRICT const az = P->az;
  const T* DW_RESTRICT const bzh = P->bzh;
  const T* DW_RESTRICT const ay = P->ay;
  const T* DW_RESTRICT const byh = P->byh;
  const T* DW_RESTRICT const ax = P->ax;
  const T* DW_RESTRICT const bxh = P->bxh;
  T const rdz = P->rdz, rdy = P->rdy, rdx = P->rdx;

  DwXSeg const xs = dw_make_xseg(x0, x1, px0, px1);

  alignas(64) T tx_buf[DW_TILE_X];
  alignas(64) T ty_buf[DW_TILE_X];
  alignas(64) T tz_buf[DW_TILE_X];

  for (int64_t r = r_begin; r < r_end; ++r) {
    int64_t const dy_len = y1 - y0;
    int64_t const z = z0 + r / dy_len;
    int64_t const y = y0 + r % dy_len;
    int64_t const row = z * sz + y * sy;
    int const in_z = (ndim >= 3) && (z < pz0 || z >= pz1);
    int const in_y = (ndim >= 2) && (y < py0 || y >= py1);

    for (int s = 0; s < 3; ++s) {
      int64_t const xs0 = xs.lo[s], xs1 = xs.hi[s];
      if (xs0 >= xs1) continue;
      int const in_x = xs.pml[s];
      int const pz = is_mpml ? (in_z || in_y || in_x) : in_z;
      int const py = is_mpml ? (in_z || in_y || in_x) : in_y;
      int const px = is_mpml ? (in_z || in_y || in_x) : in_x;

      for (int64_t xb = xs0; xb < xs1; xb += DW_TILE_X) {
        int64_t const n = (xb + DW_TILE_X < xs1) ? DW_TILE_X : (xs1 - xb);
        int64_t const r0 = row + xb;

        /* X axis */
        if (!px) {
#pragma omp simd
          for (int64_t k = 0; k < n; ++k)
            tx_buf[k] = -dw::stag_bwd<Acc>(bbarx, r0 + k, 1, rdx);
        } else {
          int64_t const rx0 =
              dw_slab_row_base(P->slab, 2, z, y, xs0, ny, nx) + xb;
#pragma omp simd
          for (int64_t k = 0; k < n; ++k) {
            int64_t const i = r0 + k;
            int64_t const si = rx0 + k;
            int64_t const x = xb + k;
            auto term = [&](int d) -> T {
              int64_t const off = i + d;
              T const bd = is_mpml ? bxh[off] : bxh[x + d];
              return (T(1) + bd) * bbarx[off] + bd * psix[si + d];
            };
            tx_buf[k] = -dw::stag_bwd_fn<Acc, T>(term, rdx);
            if (phix && dbarx) {
              T const a0 = is_mpml ? ax[i] : ax[x];
              phix[si] = a0 * (phix[si] + dbarx[i]);
            }
          }
        }

        /* Y axis */
        if (ndim >= 2) {
          if (!py) {
#pragma omp simd
            for (int64_t k = 0; k < n; ++k)
              ty_buf[k] = -dw::stag_bwd<Acc>(bbary, r0 + k, sy, rdy);
          } else {
            int64_t const ry0 =
                dw_slab_row_base(P->slab, 1, z, y, 0, ny, nx) + xb;
#pragma omp simd
            for (int64_t k = 0; k < n; ++k) {
              int64_t const i = r0 + k;
              int64_t const si = ry0 + k;
              auto term = [&](int d) -> T {
                int64_t const off = i + (int64_t)d * sy;
                T const bd = is_mpml ? byh[off] : byh[y + d];
                return (T(1) + bd) * bbary[off] +
                       bd * psiy[si + (int64_t)d * sy];
              };
              ty_buf[k] = -dw::stag_bwd_fn<Acc, T>(term, rdy);
              if (phiy && dbary) {
                T const a0 = is_mpml ? ay[i] : ay[y];
                phiy[si] = a0 * (phiy[si] + dbary[i]);
              }
            }
          }
        }

        /* Z axis */
        if (ndim >= 3) {
          if (!pz) {
#pragma omp simd
            for (int64_t k = 0; k < n; ++k)
              tz_buf[k] = -dw::stag_bwd<Acc>(bbarz, r0 + k, sz, rdz);
          } else {
            int64_t const rz0 =
                dw_slab_row_base(P->slab, 0, z, y, 0, ny, nx) + xb;
#pragma omp simd
            for (int64_t k = 0; k < n; ++k) {
              int64_t const i = r0 + k;
              int64_t const si = rz0 + k;
              auto term = [&](int d) -> T {
                int64_t const off = i + (int64_t)d * sz;
                T const bd = is_mpml ? bzh[off] : bzh[z + d];
                return (T(1) + bd) * bbarz[off] +
                       bd * psiz[si + (int64_t)d * sz];
              };
              tz_buf[k] = -dw::stag_bwd_fn<Acc, T>(term, rdz);
              if (phiz && dbarz) {
                T const a0 = is_mpml ? az[i] : az[z];
                phiz[si] = a0 * (phiz[si] + dbarz[i]);
              }
            }
          }
        }

        if (!is_vti) {
#pragma omp simd
          for (int64_t k = 0; k < n; ++k) {
            T sum = tx_buf[k];
            if (ndim >= 2) sum += ty_buf[k];
            if (ndim >= 3) sum += tz_buf[k];
            padj[r0 + k] += sum;
          }
        } else if (ndim == 3) {
#pragma omp simd
          for (int64_t k = 0; k < n; ++k) {
            padj[r0 + k] += tz_buf[k];
            shadj[r0 + k] += ty_buf[k] + tx_buf[k];
          }
        } else {
#pragma omp simd
          for (int64_t k = 0; k < n; ++k) {
            padj[r0 + k] += ty_buf[k];
            shadj[r0 + k] += tx_buf[k];
          }
        }

        if (P->p_store && P->do_gb_mask) {
          const T* DW_RESTRICT const p_st = P->p_store + shot_off;
          const T* DW_RESTRICT const pc =
              P->psi_collar ? (P->psi_collar + shot_idx * P->collar.shot_numel)
                            : nullptr;
          T const s_dt_sr = P->s_dt * P->sr;
          if (((P->do_gb_mask >> 2) & 1u) && P->grad_b[2] && P->v_adj[2]) {
            int64_t const nx_lim =
                (xb + n <= P->x1_h) ? n : ((P->x1_h > xb) ? (P->x1_h - xb) : 0);
            if (nx_lim > 0) {
              const T* DW_RESTRICT const va = P->v_adj[2] + shot_off;
              T* DW_RESTRICT const gb =
                  P->grad_b[2] +
                  (((P->gb_per_shot_mask >> 2) & 1u) ? shot_off : 0);
              const T* DW_RESTRICT const pc_x =
                  (pc && P->collar.slab_len[2] > 0)
                      ? (pc + P->collar.ax_off[2] +
                         (z * ny + y) * P->collar.slab_len[2])
                      : nullptr;
              if (!pc_x || (xb >= P->collar.lo_end[2] &&
                            xb + nx_lim <= P->collar.hi_beg[2])) {
#pragma omp simd
                for (int64_t k = 0; k < nx_lim; ++k) {
                  int64_t const i = r0 + k;
                  T const dp = dw::stag_fwd<Acc>(p_st, i, 1, rdx);
                  gb[i] += s_dt_sr * va[i] * dp;
                }
              } else {
                int64_t const k_lo = (P->collar.lo_end[2] > xb)
                                         ? ((P->collar.lo_end[2] - xb < nx_lim)
                                                ? (P->collar.lo_end[2] - xb)
                                                : nx_lim)
                                         : 0;
                int64_t const k_hi = (P->collar.hi_beg[2] > xb + k_lo)
                                         ? ((P->collar.hi_beg[2] - xb < nx_lim)
                                                ? (P->collar.hi_beg[2] - xb)
                                                : nx_lim)
                                         : k_lo;
                if (k_lo > 0) {
                  const T* DW_RESTRICT const pc_lo = pc_x + (xb - x0);
#pragma omp simd
                  for (int64_t k = 0; k < k_lo; ++k) {
                    int64_t const i = r0 + k;
                    T const dp = dw::stag_fwd<Acc>(p_st, i, 1, rdx) + pc_lo[k];
                    gb[i] += s_dt_sr * va[i] * dp;
                  }
                }
                if (k_hi > k_lo) {
#pragma omp simd
                  for (int64_t k = k_lo; k < k_hi; ++k) {
                    int64_t const i = r0 + k;
                    T const dp = dw::stag_fwd<Acc>(p_st, i, 1, rdx);
                    gb[i] += s_dt_sr * va[i] * dp;
                  }
                }
                if (nx_lim > k_hi) {
                  const T* DW_RESTRICT const pc_hi =
                      pc_x + P->collar.lo_cnt[2] +
                      ((xb + k_hi) - P->collar.hi_beg[2]);
                  int64_t const m_hi = nx_lim - k_hi;
#pragma omp simd
                  for (int64_t k = 0; k < m_hi; ++k) {
                    int64_t const i = r0 + k_hi + k;
                    T const dp = dw::stag_fwd<Acc>(p_st, i, 1, rdx) + pc_hi[k];
                    gb[i] += s_dt_sr * va[i] * dp;
                  }
                }
              }
            }
          }
          if (ndim >= 2 && y < P->y1_h && ((P->do_gb_mask >> 1) & 1u) &&
              P->grad_b[1] && P->v_adj[1]) {
            const T* DW_RESTRICT const va = P->v_adj[1] + shot_off;
            T* DW_RESTRICT const gb =
                P->grad_b[1] +
                (((P->gb_per_shot_mask >> 1) & 1u) ? shot_off : 0);
            const T* DW_RESTRICT const pc_y =
                (pc && P->collar.slab_len[1] > 0 &&
                 (y < P->collar.lo_end[1] || y >= P->collar.hi_beg[1]))
                    ? dw_acoustic_collar_row(pc, P->collar, 1, z, y, z0, y0, ny,
                                             nx)
                    : nullptr;
            if (pc_y) {
#pragma omp simd
              for (int64_t k = 0; k < n; ++k) {
                int64_t const i = r0 + k;
                T const dp = dw::stag_fwd<Acc>(p_st, i, sy, rdy) + pc_y[xb + k];
                gb[i] += s_dt_sr * va[i] * dp;
              }
            } else {
#pragma omp simd
              for (int64_t k = 0; k < n; ++k) {
                int64_t const i = r0 + k;
                T const dp = dw::stag_fwd<Acc>(p_st, i, sy, rdy);
                gb[i] += s_dt_sr * va[i] * dp;
              }
            }
          }
          if (ndim >= 3 && z < P->z1_h && (P->do_gb_mask & 1u) &&
              P->grad_b[0] && P->v_adj[0]) {
            const T* DW_RESTRICT const va = P->v_adj[0] + shot_off;
            T* DW_RESTRICT const gb =
                P->grad_b[0] + ((P->gb_per_shot_mask & 1u) ? shot_off : 0);
            const T* DW_RESTRICT const pc_z =
                (pc && P->collar.slab_len[0] > 0 &&
                 (z < P->collar.lo_end[0] || z >= P->collar.hi_beg[0]))
                    ? dw_acoustic_collar_row(pc, P->collar, 0, z, y, z0, y0, ny,
                                             nx)
                    : nullptr;
            if (pc_z) {
#pragma omp simd
              for (int64_t k = 0; k < n; ++k) {
                int64_t const i = r0 + k;
                T const dp = dw::stag_fwd<Acc>(p_st, i, sz, rdz) + pc_z[xb + k];
                gb[i] += s_dt_sr * va[i] * dp;
              }
            } else {
#pragma omp simd
              for (int64_t k = 0; k < n; ++k) {
                int64_t const i = r0 + k;
                T const dp = dw::stag_fwd<Acc>(p_st, i, sz, rdz);
                gb[i] += s_dt_sr * va[i] * dp;
              }
            }
          }
        }
      }
    }
  }
}

} /* namespace */

DW_DEFINE_CPU_ROW_KERNEL_ACC(dw_acoustic_fwd_v_cpu, DwAcousticFwdVParams,
                             acoustic_fwd_v_cpu_rows, 2048)
DW_DEFINE_CPU_ROW_KERNEL_ACC(dw_acoustic_fwd_p_cpu, DwAcousticFwdPParams,
                             acoustic_fwd_p_cpu_rows, 2048)
DW_DEFINE_CPU_ROW_KERNEL_ACC(dw_acoustic_bwd_v_cpu, DwAcousticBwdVParams,
                             acoustic_bwd_v_cpu_rows, 2048)
DW_DEFINE_CPU_ROW_KERNEL_ACC(dw_acoustic_bwd_p_cpu, DwAcousticBwdPParams,
                             acoustic_bwd_p_cpu_rows, 2048)
