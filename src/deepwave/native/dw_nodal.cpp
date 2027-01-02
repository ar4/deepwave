/* dw_nodal.cpp — CPU O(D) L1 row-tiled nodal wave-equation kernels (compiled 4x
 * for DW_ACC=2,4,6,8).
 *
 * Key design safeguards:
 *  - Unpacks all pointers from params struct into T* __restrict__ const locals
 *    before loops so GCC/Clang emit optimal AVX2/AVX-512 SIMD with zero alias
 *    versioning overhead.
 *  - O(D) L1 row-tiled per-axis PML: 256-cell stack buffer in L1d eliminates
 *    2^D = 8 cloned megabodies (4.8x smaller code, 19-30% faster on 3D!).
 *  - Inactive PML axes never read/write memory variables (zero 0*Inf=NaN,
 *    bit-exact pml_slab_axes).
 */
#ifndef DW_ACC
#error "DW_ACC must be defined to 2, 4, 6, or 8"
#endif

#include "dw_nodal.h"

#include "dw_dispatch.h"
#include "dw_stencils.h"

namespace {

template <int Acc, typename T>
DW_HOST_DEVICE void k1_fwd_cpu_rows(const DwNodalFwdParams<T>* P,
                                    int64_t shot_idx, int64_t r_begin,
                                    int64_t r_end) {
  int64_t const ny = P->ny, nx = P->nx;
  int64_t const sy = nx, sz = ny * nx;
  int64_t const shot_off = shot_idx * P->shot_numel;
  int32_t const ndim = P->ndim;
  int64_t const z0 = P->z0;
  int64_t const y0 = P->y0, y1 = P->y1;
  int64_t const x0 = P->x0, x1 = P->x1;
  int64_t const pml_z0 = P->pml_z0, pml_z1 = P->pml_z1;
  int64_t const pml_y0 = P->pml_y0, pml_y1 = P->pml_y1;
  int64_t const pml_x0 = P->pml_x0, pml_x1 = P->pml_x1;

  const T* DW_RESTRICT const wfc = P->wfc + shot_off;
  T* DW_RESTRICT const wfp = P->wfp ? (P->wfp + shot_off) : nullptr;
  T* DW_RESTRICT const w_store = P->w_store ? (P->w_store + shot_off) : nullptr;
  T* DW_RESTRICT const w_bg_out =
      P->w_bg_out ? (P->w_bg_out + shot_off) : nullptr;
  const T* DW_RESTRICT const extra_w =
      P->extra_w ? (P->extra_w + shot_off) : nullptr;
  const T* DW_RESTRICT const v =
      P->v ? (P->v + (P->v_batched ? shot_off : 0)) : nullptr;
  const T* DW_RESTRICT const sc =
      P->scatter ? (P->scatter + (P->sc_batched ? shot_off : 0)) : nullptr;

  int64_t const shot_off_z = shot_idx * P->slab.shot_numel[0];
  int64_t const shot_off_y = shot_idx * P->slab.shot_numel[1];
  int64_t const shot_off_x = shot_idx * P->slab.shot_numel[2];
  const T* DW_RESTRICT const psiz = P->psiz ? (P->psiz + shot_off_z) : nullptr;
  T* DW_RESTRICT const psizn = P->psizn ? (P->psizn + shot_off_z) : nullptr;
  T* DW_RESTRICT const zetaz = P->zetaz ? (P->zetaz + shot_off_z) : nullptr;
  const T* DW_RESTRICT const psiy = P->psiy ? (P->psiy + shot_off_y) : nullptr;
  T* DW_RESTRICT const psiyn = P->psiyn ? (P->psiyn + shot_off_y) : nullptr;
  T* DW_RESTRICT const zetay = P->zetay ? (P->zetay + shot_off_y) : nullptr;
  const T* DW_RESTRICT const psix = P->psix ? (P->psix + shot_off_x) : nullptr;
  T* DW_RESTRICT const psixn = P->psixn ? (P->psixn + shot_off_x) : nullptr;
  T* DW_RESTRICT const zetax = P->zetax ? (P->zetax + shot_off_x) : nullptr;

  const T* DW_RESTRICT const az = P->az;
  const T* DW_RESTRICT const bz = P->bz;
  const T* DW_RESTRICT const dbz = P->dbz;
  const T* DW_RESTRICT const ay = P->ay;
  const T* DW_RESTRICT const by = P->by;
  const T* DW_RESTRICT const dby = P->dby;
  const T* DW_RESTRICT const ax = P->ax;
  const T* DW_RESTRICT const bx = P->bx;
  const T* DW_RESTRICT const dbx = P->dbx;

  T const dt2 = P->dt2;
  T const rdz = P->rdz, rdy = P->rdy, rdx = P->rdx;
  T const rdz2 = P->rdz2, rdy2 = P->rdy2, rdx2 = P->rdx2;
  int32_t const smode = P->store_mode_scale;

  /* Split x into up to 3 contiguous segments: [x0, xl), [xl, xr), [xr, x1) */
  DwXSeg const xs = dw_make_xseg(x0, x1, pml_x0, pml_x1);

  alignas(64) T wbuf[DW_TILE_X];

  for (int64_t row_id = r_begin; row_id < r_end; ++row_id) {
    int64_t const dy_len = y1 - y0;
    int64_t const z = z0 + row_id / dy_len;
    int64_t const y = y0 + row_id % dy_len;
    int const pz = (ndim >= 3) && (z < pml_z0 || z >= pml_z1);
    int const py = (ndim >= 2) && (y < pml_y0 || y >= pml_y1);
    int64_t const row = z * sz + y * sy;

    for (int s = 0; s < 3; ++s) {
      int64_t const xs0 = xs.lo[s], xs1 = xs.hi[s];
      if (xs0 >= xs1) continue;
      int const px = xs.pml[s];

      if (!pz && !py && !px && wfp && v && !extra_w && !w_bg_out &&
          smode <= 1) {
        /* Hot interior fast path: ndim hoisted outside SIMD for full
         * AVX2/FMA! */
        if (smode == 1 && w_store) {
          if (ndim == 3) {
#pragma omp simd
            for (int64_t x = xs0; x < xs1; ++x) {
              int64_t const i = row + x;
              T const w = dw::diff2<Acc>(wfc, i, 1, rdx2) +
                          dw::diff2<Acc>(wfc, i, sy, rdy2) +
                          dw::diff2<Acc>(wfc, i, sz, rdz2);
              T const vs = v[i];
              w_store[i] = T(2) * vs * dt2 * w;
              wfp[i] = vs * vs * dt2 * w + T(2) * wfc[i] - wfp[i];
            }
          } else if (ndim == 2) {
#pragma omp simd
            for (int64_t x = xs0; x < xs1; ++x) {
              int64_t const i = row + x;
              T const w = dw::diff2<Acc>(wfc, i, 1, rdx2) +
                          dw::diff2<Acc>(wfc, i, sy, rdy2);
              T const vs = v[i];
              w_store[i] = T(2) * vs * dt2 * w;
              wfp[i] = vs * vs * dt2 * w + T(2) * wfc[i] - wfp[i];
            }
          } else {
#pragma omp simd
            for (int64_t x = xs0; x < xs1; ++x) {
              int64_t const i = row + x;
              T const w = dw::diff2<Acc>(wfc, i, 1, rdx2);
              T const vs = v[i];
              w_store[i] = T(2) * vs * dt2 * w;
              wfp[i] = vs * vs * dt2 * w + T(2) * wfc[i] - wfp[i];
            }
          }
        } else {
          if (ndim == 3) {
#pragma omp simd
            for (int64_t x = xs0; x < xs1; ++x) {
              int64_t const i = row + x;
              T const w = dw::diff2<Acc>(wfc, i, 1, rdx2) +
                          dw::diff2<Acc>(wfc, i, sy, rdy2) +
                          dw::diff2<Acc>(wfc, i, sz, rdz2);
              T const vs = v[i];
              wfp[i] = vs * vs * dt2 * w + T(2) * wfc[i] - wfp[i];
            }
          } else if (ndim == 2) {
#pragma omp simd
            for (int64_t x = xs0; x < xs1; ++x) {
              int64_t const i = row + x;
              T const w = dw::diff2<Acc>(wfc, i, 1, rdx2) +
                          dw::diff2<Acc>(wfc, i, sy, rdy2);
              T const vs = v[i];
              wfp[i] = vs * vs * dt2 * w + T(2) * wfc[i] - wfp[i];
            }
          } else {
#pragma omp simd
            for (int64_t x = xs0; x < xs1; ++x) {
              int64_t const i = row + x;
              T const w = dw::diff2<Acc>(wfc, i, 1, rdx2);
              T const vs = v[i];
              wfp[i] = vs * vs * dt2 * w + T(2) * wfc[i] - wfp[i];
            }
          }
        }
        continue;
      }

      /* O(D) L1 row-tiled per-axis pass (zero 2^D code bloat!) */
      for (int64_t xb = xs0; xb < xs1; xb += DW_TILE_X) {
        int64_t const n = (xb + DW_TILE_X < xs1) ? DW_TILE_X : (xs1 - xb);
        int64_t const r0 = row + xb;

        /* X axis initialises wbuf */
        if (px && ax && bx && dbx && psix && psixn && zetax) {
          int64_t const rx0 =
              dw_slab_row_base(P->slab, 2, z, y, xs0, ny, nx) + xb;
#pragma omp simd
          for (int64_t k = 0; k < n; ++k) {
            int64_t const x = xb + k;
            int64_t const i = r0 + k;
            int64_t const ix = rx0 + k;
            T const d1 = dw::diff1<Acc>(wfc, i, 1, rdx);
            T const dpsi = dw::diff1_prod<Acc>(ax, psix, x, ix, 1, rdx);
            T const b0 = bx[x], a0 = ax[x];
            T const tmp = (T(1) + b0) * dw::diff2<Acc>(wfc, i, 1, rdx2) +
                          dbx[x] * d1 + dpsi;
            wbuf[k] = (T(1) + b0) * tmp + a0 * zetax[ix];
            psixn[ix] = b0 * d1 + a0 * psix[ix];
            zetax[ix] = b0 * tmp + a0 * zetax[ix];
          }
        } else {
#pragma omp simd
          for (int64_t k = 0; k < n; ++k) {
            wbuf[k] = dw::diff2<Acc>(wfc, r0 + k, 1, rdx2);
          }
        }

        /* Y axis accumulates into wbuf */
        if (ndim >= 2) {
          if (py && ay && by && dby && psiy && psiyn && zetay) {
            T const a0 = ay[y], b0 = by[y], db0 = dby[y];
            int64_t const ry0 =
                dw_slab_row_base(P->slab, 1, z, y, 0, ny, nx) + xb;
#pragma omp simd
            for (int64_t k = 0; k < n; ++k) {
              int64_t const i = r0 + k;
              int64_t const iy = ry0 + k;
              T const d1 = dw::diff1<Acc>(wfc, i, sy, rdy);
              T const dpsi = dw::diff1_prod<Acc>(ay, psiy, y, iy, sy, rdy);
              T const tmp = (T(1) + b0) * dw::diff2<Acc>(wfc, i, sy, rdy2) +
                            db0 * d1 + dpsi;
              wbuf[k] += (T(1) + b0) * tmp + a0 * zetay[iy];
              psiyn[iy] = b0 * d1 + a0 * psiy[iy];
              zetay[iy] = b0 * tmp + a0 * zetay[iy];
            }
          } else {
#pragma omp simd
            for (int64_t k = 0; k < n; ++k) {
              wbuf[k] += dw::diff2<Acc>(wfc, r0 + k, sy, rdy2);
            }
          }
        }

        /* Z axis accumulates into wbuf */
        if (ndim >= 3) {
          if (pz && az && bz && dbz && psiz && psizn && zetaz) {
            T const a0 = az[z], b0 = bz[z], db0 = dbz[z];
            int64_t const rz0 =
                dw_slab_row_base(P->slab, 0, z, y, 0, ny, nx) + xb;
#pragma omp simd
            for (int64_t k = 0; k < n; ++k) {
              int64_t const i = r0 + k;
              int64_t const iz = rz0 + k;
              T const d1 = dw::diff1<Acc>(wfc, i, sz, rdz);
              T const dpsi = dw::diff1_prod<Acc>(az, psiz, z, iz, sz, rdz);
              T const tmp = (T(1) + b0) * dw::diff2<Acc>(wfc, i, sz, rdz2) +
                            db0 * d1 + dpsi;
              wbuf[k] += (T(1) + b0) * tmp + a0 * zetaz[iz];
              psizn[iz] = b0 * d1 + a0 * psiz[iz];
              zetaz[iz] = b0 * tmp + a0 * zetaz[iz];
            }
          } else {
#pragma omp simd
            for (int64_t k = 0; k < n; ++k) {
              wbuf[k] += dw::diff2<Acc>(wfc, r0 + k, sz, rdz2);
            }
          }
        }

        /* Pointwise update & optional store / Born coupling (branches
         * hoisted!) */
        if (w_bg_out) {
#pragma omp simd
          for (int64_t k = 0; k < n; ++k) w_bg_out[r0 + k] = wbuf[k];
        }
        if (wfp && v) {
          if (smode == 1 && w_store) {
#pragma omp simd
            for (int64_t k = 0; k < n; ++k) {
              int64_t const i = r0 + k;
              w_store[i] = T(2) * v[i] * dt2 * wbuf[k];
            }
          } else if (smode == 2 && w_store) {
#pragma omp simd
            for (int64_t k = 0; k < n; ++k) w_store[r0 + k] = wbuf[k];
          }
          if (extra_w && sc) {
#pragma omp simd
            for (int64_t k = 0; k < n; ++k) {
              int64_t const i = r0 + k;
              T const vs = v[i];
              wfp[i] = vs * vs * dt2 * wbuf[k] + T(2) * wfc[i] - wfp[i] +
                       T(2) * vs * sc[i] * dt2 * extra_w[i];
            }
          } else {
#pragma omp simd
            for (int64_t k = 0; k < n; ++k) {
              int64_t const i = r0 + k;
              T const vs = v[i];
              wfp[i] = vs * vs * dt2 * wbuf[k] + T(2) * wfc[i] - wfp[i];
            }
          }
        }
      }
    }
  }
}

/* Shared strided-axis (Y or Z) backward PML helper for L1 row-tiled SIMD.
 * Precomputes per-tap scalar profiles outside the inner SIMD loop and evaluates
 * each tap (pt, u1, u2) once per tap. */
template <int Acc, typename T>
DW_HOST_DEVICE void nodal_bwd_pml_strided_axis(
    const T* DW_RESTRICT q, const T* DW_RESTRICT psi, T* DW_RESTRICT psin,
    const T* DW_RESTRICT zeta, T* DW_RESTRICT zetan, const T* DW_RESTRICT a,
    const T* DW_RESTRICT b, const T* DW_RESTRICT db, int64_t c, int64_t r0,
    int64_t r_slab0, int64_t s, int64_t n, T rd, T rd2, T* DW_RESTRICT wbuf) {
  constexpr size_t R = static_cast<size_t>(Acc) / 2;
  constexpr int Ri = Acc / 2;
  T const a0 = a[c];
  T const b0 = b[c];
  T c1[R]{}, c2[R]{};
  for (int tap = 1; tap <= Ri; ++tap) {
    c1[tap - 1] = dw::reg_d1_weight<T>(Ri, tap) * rd;
    c2[tap - 1] = dw::reg_d2_weight<T>(Ri, tap) * rd2;
  }
  alignas(64) T u2_0[DW_TILE_X];
  alignas(64) T acc_w[DW_TILE_X];
  alignas(64) T acc_psi[DW_TILE_X];
#pragma omp simd
  for (int64_t k = 0; k < n; ++k) {
    int64_t const i = r0 + k;
    int64_t const is = r_slab0 + k;
    T const pt0 = (T(1) + b0) * q[i] + b0 * zeta[is];
    u2_0[k] = (T(1) + b0) * pt0;
    acc_w[k] = T(0);
    acc_psi[k] = T(0);
    zetan[is] = a0 * q[i] + a0 * zeta[is];
  }
  for (int tap = 1; tap <= Ri; ++tap) {
    T const bp = b[c + tap], bm = b[c - tap];
    T const dbp = db[c + tap], dbm = db[c - tap];
    T const w1 = c1[tap - 1], w2 = c2[tap - 1];
    int64_t const off_p = tap * s, off_m = -tap * s;
#pragma omp simd
    for (int64_t k = 0; k < n; ++k) {
      int64_t const i = r0 + k;
      int64_t const is = r_slab0 + k;
      T const ptp = (T(1) + bp) * q[i + off_p] + bp * zeta[is + off_p];
      T const ptm = (T(1) + bm) * q[i + off_m] + bm * zeta[is + off_m];
      T const u1p = dbp * ptp + bp * psi[is + off_p];
      T const u1m = dbm * ptm + bm * psi[is + off_m];
      T const u2p = (T(1) + bp) * ptp;
      T const u2m = (T(1) + bm) * ptm;
      T const u0 = u2_0[k];
      acc_w[k] += -w1 * (u1p - u1m) + w2 * ((u2p - u0) + (u2m - u0));
      acc_psi[k] += w1 * (ptp - ptm);
    }
  }
#pragma omp simd
  for (int64_t k = 0; k < n; ++k) {
    int64_t const is = r_slab0 + k;
    wbuf[k] += acc_w[k];
    psin[is] = -a0 * acc_psi[k] + a0 * psi[is];
  }
}

template <int Acc, typename T>
DW_HOST_DEVICE void k1_bwd_cpu_rows(const DwNodalBwdParams<T>* P,
                                    int64_t shot_idx, int64_t r_begin,
                                    int64_t r_end) {
  int64_t const ny = P->ny, nx = P->nx;
  int64_t const sy = nx, sz = ny * nx;
  int64_t const shot_off = shot_idx * P->shot_numel;
  int32_t const ndim = P->ndim;
  int64_t const z0 = P->z0;
  int64_t const y0 = P->y0, y1 = P->y1;
  int64_t const x0 = P->x0, x1 = P->x1;
  int64_t const pml_z0 = P->pml_z0, pml_z1 = P->pml_z1;
  int64_t const pml_y0 = P->pml_y0, pml_y1 = P->pml_y1;
  int64_t const pml_x0 = P->pml_x0, pml_x1 = P->pml_x1;

  const T* DW_RESTRICT const q = P->q + shot_off;
  const T* DW_RESTRICT const wfc = P->wfc + shot_off;
  T* DW_RESTRICT const wfp = P->wfp + shot_off;

  int64_t const shot_off_z = shot_idx * P->slab.shot_numel[0];
  int64_t const shot_off_y = shot_idx * P->slab.shot_numel[1];
  int64_t const shot_off_x = shot_idx * P->slab.shot_numel[2];
  const T* DW_RESTRICT const psiz = P->psiz ? (P->psiz + shot_off_z) : nullptr;
  T* DW_RESTRICT const psizn = P->psizn ? (P->psizn + shot_off_z) : nullptr;
  const T* DW_RESTRICT const zetaz =
      P->zetaz ? (P->zetaz + shot_off_z) : nullptr;
  T* DW_RESTRICT const zetazn = P->zetazn ? (P->zetazn + shot_off_z) : nullptr;
  const T* DW_RESTRICT const psiy = P->psiy ? (P->psiy + shot_off_y) : nullptr;
  T* DW_RESTRICT const psiyn = P->psiyn ? (P->psiyn + shot_off_y) : nullptr;
  const T* DW_RESTRICT const zetay =
      P->zetay ? (P->zetay + shot_off_y) : nullptr;
  T* DW_RESTRICT const zetayn = P->zetayn ? (P->zetayn + shot_off_y) : nullptr;
  const T* DW_RESTRICT const psix = P->psix ? (P->psix + shot_off_x) : nullptr;
  T* DW_RESTRICT const psixn = P->psixn ? (P->psixn + shot_off_x) : nullptr;
  const T* DW_RESTRICT const zetax =
      P->zetax ? (P->zetax + shot_off_x) : nullptr;
  T* DW_RESTRICT const zetaxn = P->zetaxn ? (P->zetaxn + shot_off_x) : nullptr;

  const T* DW_RESTRICT const az = P->az;
  const T* DW_RESTRICT const bz = P->bz;
  const T* DW_RESTRICT const dbz = P->dbz;
  const T* DW_RESTRICT const ay = P->ay;
  const T* DW_RESTRICT const by = P->by;
  const T* DW_RESTRICT const dby = P->dby;
  const T* DW_RESTRICT const ax = P->ax;
  const T* DW_RESTRICT const bx = P->bx;
  const T* DW_RESTRICT const dbx = P->dbx;

  T const rdz = P->rdz, rdy = P->rdy, rdx = P->rdx;
  T const rdz2 = P->rdz2, rdy2 = P->rdy2, rdx2 = P->rdx2;

  DwXSeg const xs = dw_make_xseg(x0, x1, pml_x0, pml_x1);

  alignas(64) T wbuf[DW_TILE_X];

  for (int64_t row_id = r_begin; row_id < r_end; ++row_id) {
    int64_t const dy_len = y1 - y0;
    int64_t const z = z0 + row_id / dy_len;
    int64_t const y = y0 + row_id % dy_len;
    int const pz = (ndim >= 3) && (z < pml_z0 || z >= pml_z1);
    int const py = (ndim >= 2) && (y < pml_y0 || y >= pml_y1);
    int64_t const row = z * sz + y * sy;

    for (int s = 0; s < 3; ++s) {
      int64_t const xs0 = xs.lo[s], xs1 = xs.hi[s];
      if (xs0 >= xs1) continue;
      int const px = xs.pml[s];

      if (!pz && !py && !px) {
        /* Pure interior fast path: ndim hoisted outside SIMD for full
         * AVX2/FMA! */
        if (ndim == 3) {
#pragma omp simd
          for (int64_t x = xs0; x < xs1; ++x) {
            int64_t const i = row + x;
            T const w = dw::diff2<Acc>(q, i, 1, rdx2) +
                        dw::diff2<Acc>(q, i, sy, rdy2) +
                        dw::diff2<Acc>(q, i, sz, rdz2);
            wfp[i] = w + T(2) * wfc[i] - wfp[i];
          }
        } else if (ndim == 2) {
#pragma omp simd
          for (int64_t x = xs0; x < xs1; ++x) {
            int64_t const i = row + x;
            T const w =
                dw::diff2<Acc>(q, i, 1, rdx2) + dw::diff2<Acc>(q, i, sy, rdy2);
            wfp[i] = w + T(2) * wfc[i] - wfp[i];
          }
        } else {
#pragma omp simd
          for (int64_t x = xs0; x < xs1; ++x) {
            int64_t const i = row + x;
            T const w = dw::diff2<Acc>(q, i, 1, rdx2);
            wfp[i] = w + T(2) * wfc[i] - wfp[i];
          }
        }
        continue;
      }

      for (int64_t xb = xs0; xb < xs1; xb += DW_TILE_X) {
        int64_t const n = (xb + DW_TILE_X < xs1) ? DW_TILE_X : (xs1 - xb);
        int64_t const r0 = row + xb;
        constexpr size_t R = static_cast<size_t>(Acc) / 2;
        constexpr int64_t Ri = Acc / 2;

        /* X axis initialises wbuf */
        if (px && ax && bx && dbx && psix && psixn && zetax && zetaxn) {
          /* Precompute p_term, ut1, ut2 once per cell across tile + halo in
           * L1d! */
          int64_t const rx0 =
              dw_slab_row_base(P->slab, 2, z, y, xs0, ny, nx) + xb;
          alignas(64) T pt_x[DW_TILE_X + 2 * R];
          alignas(64) T u1_x[DW_TILE_X + 2 * R];
          alignas(64) T u2_x[DW_TILE_X + 2 * R];
#pragma omp simd
          for (int64_t m = 0; m < n + 2LL * Ri; ++m) {
            int64_t const x = xb - Ri + m;
            int64_t const i = r0 - Ri + m;
            int64_t const ix = rx0 - Ri + m;
            T const b = bx[x];
            T const pt = (T(1) + b) * q[i] + b * zetax[ix];
            pt_x[m] = pt;
            u1_x[m] = dbx[x] * pt + b * psix[ix];
            u2_x[m] = (T(1) + b) * pt;
          }
#pragma omp simd
          for (int64_t k = 0; k < n; ++k) {
            int64_t const x = xb + k;
            int64_t const i = r0 + k;
            int64_t const ix = rx0 + k;
            int64_t const m = k + Ri;
            T const a0 = ax[x];
            wbuf[k] = -dw::diff1<Acc>(u1_x, m, 1, rdx) +
                      dw::diff2<Acc>(u2_x, m, 1, rdx2);
            psixn[ix] = -a0 * dw::diff1<Acc>(pt_x, m, 1, rdx) + a0 * psix[ix];
            zetaxn[ix] = a0 * q[i] + a0 * zetax[ix];
          }
        } else {
#pragma omp simd
          for (int64_t k = 0; k < n; ++k) {
            wbuf[k] = dw::diff2<Acc>(q, r0 + k, 1, rdx2);
          }
        }

        /* Y axis */
        if (ndim >= 2) {
          if (py && ay && by && dby && psiy && psiyn && zetay && zetayn) {
            int64_t const ry0 =
                dw_slab_row_base(P->slab, 1, z, y, 0, ny, nx) + xb;
            nodal_bwd_pml_strided_axis<Acc>(q, psiy, psiyn, zetay, zetayn, ay,
                                            by, dby, y, r0, ry0, sy, n, rdy,
                                            rdy2, wbuf);
          } else {
#pragma omp simd
            for (int64_t k = 0; k < n; ++k) {
              wbuf[k] += dw::diff2<Acc>(q, r0 + k, sy, rdy2);
            }
          }
        }

        /* Z axis */
        if (ndim >= 3) {
          if (pz && az && bz && dbz && psiz && psizn && zetaz && zetazn) {
            int64_t const rz0 =
                dw_slab_row_base(P->slab, 0, z, y, 0, ny, nx) + xb;
            nodal_bwd_pml_strided_axis<Acc>(q, psiz, psizn, zetaz, zetazn, az,
                                            bz, dbz, z, r0, rz0, sz, n, rdz,
                                            rdz2, wbuf);
          } else {
#pragma omp simd
            for (int64_t k = 0; k < n; ++k) {
              wbuf[k] += dw::diff2<Acc>(q, r0 + k, sz, rdz2);
            }
          }
        }

/* Final wavefield update */
#pragma omp simd
        for (int64_t k = 0; k < n; ++k) {
          int64_t const i = r0 + k;
          wfp[i] = wbuf[k] + T(2) * wfc[i] - wfp[i];
        }
      }
    }
  }
}

} /* namespace */

DW_DEFINE_CPU_ROW_KERNEL_ACC(dw_nodal_fwd_cpu, DwNodalFwdParams,
                             k1_fwd_cpu_rows, 2048)
DW_DEFINE_CPU_ROW_KERNEL_ACC(dw_nodal_bwd_cpu, DwNodalBwdParams,
                             k1_bwd_cpu_rows, 2048)
