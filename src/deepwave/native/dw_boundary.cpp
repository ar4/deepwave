/* dw_boundary.cpp — Layer B CPU implementations & CUDA Driver API dispatch.
 *
 * Compiled ONCE (1 CPU TU, zero accuracy duplication, zero libstdc++ usage).
 */
#include "dw_boundary.h"

#ifdef _OPENMP
#include <omp.h>
#endif
#include <string.h>

#include "dw_cuda_driver.h"

/* --- Layer B CPU implementations ----------------------------------------- */
namespace {

template <typename Fn>
void for_each_axis_line(const int64_t dims[3], const int64_t lo[3],
                        const int64_t hi[3], int axis, int64_t slab_len,
                        Fn&& fn) {
  int64_t const nz = dims[0], ny = dims[1], nx = dims[2];
  int64_t const n0 = (axis == 0) ? (hi[1] - lo[1]) : (hi[0] - lo[0]);
  int64_t const n1 = (axis == 2) ? (hi[1] - lo[1]) : (hi[2] - lo[2]);
  int64_t const nlines = n0 * n1;
  if (nlines <= 0) return;
#ifdef _OPENMP
#pragma omp parallel for default(none) schedule(static) shared(fn) \
    firstprivate(nlines, n1, axis, lo, nz, ny, nx,                 \
                     slab_len) if (nlines >= 256 && !omp_in_parallel())
#endif
  for (int64_t ln = 0; ln < nlines; ++ln) {
    int64_t const i0 = ln / n1;
    int64_t const i1 = ln - i0 * n1;
    if (axis == 2) {
      int64_t const z = lo[0] + i0, y = lo[1] + i1;
      fn((z * ny + y) * nx, nx, 1, (z * ny + y) * slab_len, 1);
    } else if (axis == 1) {
      int64_t const z = lo[0] + i0, x = lo[2] + i1;
      fn(z * ny * nx + x, ny, nx, z * slab_len * nx + x, nx);
    } else {
      int64_t const y = lo[1] + i0, x = lo[2] + i1;
      fn(y * nx + x, nz, ny * nx, y * nx + x, ny * nx);
    }
  }
}

template <typename T>
void bc_apply_axis_cpu(T* f_base, const int64_t dims[3], int64_t n_shots,
                       int64_t shot_idx, int64_t P, int axis, int rule,
                       int is_adj, int bc_lo, int bc_hi) {
  int64_t const nz = dims[0], ny = dims[1], nx = dims[2];
  int64_t const shot_numel = nz * ny * nx;
  int64_t const sh0 = (shot_idx >= 0) ? shot_idx : 0;
  int64_t const sh1 = (shot_idx >= 0) ? (shot_idx + 1) : n_shots;
  int64_t const lo[3] = {0, 0, 0};
  for (int64_t sh = sh0; sh < sh1; ++sh) {
    T* f = f_base + sh * shot_numel;
    for_each_axis_line(
        dims, lo, dims, axis, dims[axis],
        [&](int64_t base, int64_t nax, int64_t stride, int64_t, int64_t) {
          dw::apply_line_rule(rule, is_adj, f, base, nax, stride, P, bc_lo,
                              bc_hi);
        });
  }
}

template <typename T>
void gather_reg_d2_cpu(T* dst_base, const T* q_base, const int64_t dims[3],
                       int64_t n_shots, int64_t shot_idx, int64_t P, int axis,
                       int bc_lo, int bc_hi, T rd, T rd2,
                       const DwGatherPml* pml) {
  int64_t const nz = dims[0], ny = dims[1], nx = dims[2];
  int64_t const shot_numel = nz * ny * nx;
  int64_t const sh0 = (shot_idx >= 0) ? shot_idx : 0;
  int64_t const sh1 = (shot_idx >= 0) ? (shot_idx + 1) : n_shots;
  int64_t const lo[3] = {(nz > 1) ? P : 0, (ny > 1) ? P : 0, P};
  int64_t const hi[3] = {(nz > 1) ? (nz - P) : 1, (ny > 1) ? (ny - P) : 1,
                         nx - P};
  if (hi[0] <= lo[0] || hi[1] <= lo[1] || hi[2] <= lo[2]) return;
  const T* b = pml ? (const T*)pml->b : nullptr;
  const T* db = pml ? (const T*)pml->db : nullptr;
  const T* psi_base = pml ? (const T*)pml->psi : nullptr;
  const T* zeta_base = pml ? (const T*)pml->zeta : nullptr;
  int64_t const nax = dims[axis];
  int64_t const slab_hi_beg = pml ? pml->slab_hi_beg : nax;
  int64_t const slab_shift = pml ? pml->slab_shift : 0;
  int64_t const slab_len = (pml && pml->slab_len > 0) ? pml->slab_len : nax;
  int64_t const slab_shot_numel = pml ? pml->slab_shot_numel : shot_numel;
  for (int64_t sh = sh0; sh < sh1; ++sh) {
    T* dst = dst_base + sh * shot_numel;
    const T* q = q_base + sh * shot_numel;
    const T* psi = psi_base ? (psi_base + sh * slab_shot_numel) : nullptr;
    const T* zeta = zeta_base ? (zeta_base + sh * slab_shot_numel) : nullptr;
    for_each_axis_line(dims, lo, hi, axis, slab_len,
                       [&](int64_t base, int64_t lnax, int64_t stride,
                           int64_t sbase, int64_t sstride) {
                         dw::gather_reg_d2_line(dst, q, b, db, psi, zeta, base,
                                                lnax, stride, sbase, sstride,
                                                slab_hi_beg, slab_shift, P, rd,
                                                rd2, bc_lo, bc_hi);
                       });
  }
}

template <typename T>
void gather_stag_cpu(T* dst_base, const T* dual_base, const int64_t dims[3],
                     int64_t n_shots, int64_t shot_idx, int64_t P, int axis,
                     const int64_t lo[3], const int64_t hi[3], int fwd_is_h1,
                     int include_hi_edge, int bc_lo, int bc_hi, T scale,
                     const DwGatherPml* pml) {
  int64_t const nz = dims[0], ny = dims[1], nx = dims[2];
  int64_t const shot_numel = nz * ny * nx;
  int64_t const sh0 = (shot_idx >= 0) ? shot_idx : 0;
  int64_t const sh1 = (shot_idx >= 0) ? (shot_idx + 1) : n_shots;
  if (hi[0] <= lo[0] || hi[1] <= lo[1] || hi[2] <= lo[2]) return;
  const T* b_prof = pml ? (const T*)pml->b : nullptr;
  const T* mem_base = pml ? (const T*)pml->psi : nullptr;
  int64_t const nax = dims[axis];
  int64_t const slab_hi_beg = pml ? pml->slab_hi_beg : nax;
  int64_t const slab_shift = pml ? pml->slab_shift : 0;
  int64_t const slab_len = (pml && pml->slab_len > 0) ? pml->slab_len : nax;
  int64_t const slab_shot_numel = pml ? pml->slab_shot_numel : shot_numel;
  int const is_mpml = pml ? pml->is_mpml : 0;
  for (int64_t sh = sh0; sh < sh1; ++sh) {
    T* dst = dst_base + sh * shot_numel;
    const T* dual = dual_base + sh * shot_numel;
    const T* mem = mem_base ? (mem_base + sh * slab_shot_numel) : nullptr;
    for_each_axis_line(dims, lo, hi, axis, slab_len,
                       [&](int64_t base, int64_t lnax, int64_t stride,
                           int64_t sbase, int64_t sstride) {
                         dw::gather_stag_line(
                             dst, dual, b_prof, mem, base, lnax, stride, sbase,
                             sstride, slab_hi_beg, slab_shift, P, lo[axis],
                             hi[axis], fwd_is_h1, include_hi_edge, is_mpml,
                             scale, bc_lo, bc_hi);
                       });
  }
}

template <typename T>
void scatter_add_cpu(T* f_base, const int64_t* loc_base, const T* amp_base,
                     int64_t n_shots, int64_t shot_idx, int64_t shot_numel,
                     int64_t n_per_shot, int64_t t_offset, T scale) {
  int64_t const sh0 = (shot_idx >= 0) ? shot_idx : 0;
  int64_t const sh1 = (shot_idx >= 0) ? (shot_idx + 1) : n_shots;
  for (int64_t sh = sh0; sh < sh1; ++sh) {
    T* f = f_base + sh * shot_numel;
    const int64_t* loc = loc_base + sh * n_per_shot;
    const T* amp = amp_base + t_offset * n_shots * n_per_shot + sh * n_per_shot;
    for (int64_t k = 0; k < n_per_shot; ++k) {
      if ((uint64_t)loc[k] < (uint64_t)shot_numel) f[loc[k]] += scale * amp[k];
    }
  }
}

template <typename T>
void gather_cpu(const T* f_base, const int64_t* loc_base, T* amp_base,
                int64_t n_shots, int64_t shot_idx, int64_t shot_numel,
                int64_t n_per_shot, int64_t t_offset, T scale) {
  int64_t const sh0 = (shot_idx >= 0) ? shot_idx : 0;
  int64_t const sh1 = (shot_idx >= 0) ? (shot_idx + 1) : n_shots;
  for (int64_t sh = sh0; sh < sh1; ++sh) {
    const T* f = f_base + sh * shot_numel;
    const int64_t* loc = loc_base + sh * n_per_shot;
    T* amp = amp_base + t_offset * n_shots * n_per_shot + sh * n_per_shot;
    for (int64_t k = 0; k < n_per_shot; ++k) {
      if ((uint64_t)loc[k] < (uint64_t)shot_numel) amp[k] = scale * f[loc[k]];
    }
  }
}

template <typename T>
void scatter_add_trace_cpu(int ndim, T* s0, T* s1, T* s2,
                           const int64_t* loc_base, const T* amp_base,
                           int64_t n_shots, int64_t shot_idx,
                           int64_t shot_numel, int64_t n_per_shot,
                           int64_t t_offset, T scale) {
  int64_t const sh0 = (shot_idx >= 0) ? shot_idx : 0;
  int64_t const sh1 = (shot_idx >= 0) ? (shot_idx + 1) : n_shots;
  for (int64_t sh = sh0; sh < sh1; ++sh) {
    const int64_t* loc = loc_base + sh * n_per_shot;
    const T* amp = amp_base + t_offset * n_shots * n_per_shot + sh * n_per_shot;
    int64_t const off = sh * shot_numel;
    for (int64_t k = 0; k < n_per_shot; ++k) {
      if ((uint64_t)loc[k] < (uint64_t)shot_numel) {
        T v = scale * amp[k];
        if (s0) s0[off + loc[k]] += v;
        if (ndim >= 2 && s1) s1[off + loc[k]] += v;
        if (ndim >= 3 && s2) s2[off + loc[k]] += v;
      }
    }
  }
}

template <typename T>
void gather_trace_cpu(int ndim, const T* s0, const T* s1, const T* s2,
                      const int64_t* loc_base, T* amp_base, int64_t n_shots,
                      int64_t shot_idx, int64_t shot_numel, int64_t n_per_shot,
                      int64_t t_offset, T scale) {
  int64_t const sh0 = (shot_idx >= 0) ? shot_idx : 0;
  int64_t const sh1 = (shot_idx >= 0) ? (shot_idx + 1) : n_shots;
  for (int64_t sh = sh0; sh < sh1; ++sh) {
    const int64_t* loc = loc_base + sh * n_per_shot;
    T* amp = amp_base + t_offset * n_shots * n_per_shot + sh * n_per_shot;
    int64_t const off = sh * shot_numel;
    for (int64_t k = 0; k < n_per_shot; ++k) {
      if ((uint64_t)loc[k] < (uint64_t)shot_numel) {
        T sum = T(0);
        if (s0) sum += s0[off + loc[k]];
        if (ndim >= 2 && s1) sum += s1[off + loc[k]];
        if (ndim >= 3 && s2) sum += s2[off + loc[k]];
        amp[k] = scale * sum;
      }
    }
  }
}

template <typename T>
void negate_cpu(T* p, int64_t numel) {
#ifdef _OPENMP
#pragma omp parallel for default(none) schedule(static) \
    firstprivate(p, numel) if (numel >= 4096 && !omp_in_parallel())
#endif
  for (int64_t i = 0; i < numel; ++i) p[i] = -p[i];
}

template <typename T>
void reduce_shots_cpu(T* grad, const T* grad_shots, int64_t n_shots,
                      int64_t numel) {
#ifdef _OPENMP
#pragma omp parallel for default(none) schedule(static) \
    firstprivate(grad, grad_shots, n_shots,             \
                     numel) if (numel >= 4096 && !omp_in_parallel())
#endif
  for (int64_t i = 0; i < numel; ++i) {
    T acc = grad[i];
    for (int64_t s = 0; s < n_shots; ++s) acc += grad_shots[s * numel + i];
    grad[i] = acc;
  }
}

int launch_boundary_1d(int device_id, void* stream, int dtype,
                       const char* fn_f32, const char* fn_f64, int64_t work,
                       unsigned bx, void* params) {
  unsigned const gx = (unsigned)((work + bx - 1) / bx);
  return dw_cuda_launch_1(device_id,
                          (dtype == DW_F32) ? "boundary_f32" : "boundary_f64",
                          (dtype == DW_F32) ? fn_f32 : fn_f64, gx, 1u, 1u, bx,
                          1u, 1u, stream, params);
}

} /* namespace */

extern "C" {

int dw_bc_apply_axis(int is_cuda, int device_id, void* stream, int dtype,
                     int ndim, const int64_t dims[3], int64_t n_shots,
                     int64_t shot_idx, int64_t fd_pad, int axis, int rule,
                     int is_adj, int bc_lo, int bc_hi, void* field) {
  (void)ndim;
  if (bc_lo == DW_BC_PML && bc_hi == DW_BC_PML) return 0;
  if (!is_cuda) {
    if (dtype == DW_F32)
      bc_apply_axis_cpu<float>((float*)field, dims, n_shots, shot_idx, fd_pad,
                               axis, rule, is_adj, bc_lo, bc_hi);
    else
      bc_apply_axis_cpu<double>((double*)field, dims, n_shots, shot_idx, fd_pad,
                                axis, rule, is_adj, bc_lo, bc_hi);
    return 0;
  }
  int64_t const nz = dims[0], ny = dims[1], nx = dims[2];
  int64_t nlines_per_shot =
      (axis == 2) ? (nz * ny) : ((axis == 1) ? (nz * nx) : (ny * nx));
  int64_t total_lines = nlines_per_shot * n_shots;
  DwBcLineParams p{field,  nz,   ny,   nx,     n_shots, nz * ny * nx,
                   fd_pad, axis, rule, is_adj, bc_lo,   bc_hi};
  return launch_boundary_1d(device_id, stream, dtype, "dw_bc_apply_axis_f32",
                            "dw_bc_apply_axis_f64", total_lines, 128u, &p);
}

int dw_bc_apply_all_axes(int is_cuda, int device_id, void* stream, int dtype,
                         int ndim, const int64_t dims[3], int64_t n_shots,
                         int64_t shot_idx, int64_t fd_pad, const int32_t bc[6],
                         int rule, int is_adj, void* field) {
  /* Forward order: x (2), y (1), z (0). Adjoint order: exact reverse z, y, x!
   */
  int order_fwd[3] = {2, 1, 0};
  int order_adj[3] = {0, 1, 2};
  const int* ord = is_adj ? order_adj : order_fwd;
  for (int k = 0; k < 3; ++k) {
    int ax = ord[k];
    if (ax < 3 - ndim) continue;
    int bc_lo = bc[2LL * ax];
    int bc_hi = bc[2LL * ax + 1];
    if (bc_lo != DW_BC_PML || bc_hi != DW_BC_PML) {
      int rc = dw_bc_apply_axis(is_cuda, device_id, stream, dtype, ndim, dims,
                                n_shots, shot_idx, fd_pad, ax, rule, is_adj,
                                bc_lo, bc_hi, field);
      if (rc != 0) return rc;
    }
  }
  return 0;
}

int dw_bc_apply_elastic_s(int is_cuda, int device_id, void* stream, int dtype,
                          int ndim, const int64_t dims[3], int64_t n_shots,
                          int64_t shot_idx, int64_t fd_pad, const int32_t bc[6],
                          int is_adj, void* const* s_fields, int n_fields) {
  static const int p_d1[3] = {0, 0, 1};
  static const int p_d2[3] = {1, 2, 2};
  int const ax_start = 3 - ndim;
  int const p_start = (ndim == 3) ? 0 : ((ndim == 2) ? 2 : 3);
  if (ax_start < 0 || ax_start > 2 || !s_fields) return -1;
  int rc = 0;
  if (!is_adj) {
    for (int ax = ax_start; ax < 3 && rc == 0; ++ax) {
      if (bc[2LL * ax] == DW_BC_PML && bc[2LL * ax + 1] == DW_BC_PML) continue;
      if (ax >= n_fields || !s_fields[ax]) return -1;
      rc = dw_bc_apply_axis(is_cuda, device_id, stream, dtype, ndim, dims,
                            n_shots, shot_idx, fd_pad, ax, dw::DW_LINE_STAG_P,
                            0, bc[2LL * ax], bc[2LL * ax + 1], s_fields[ax]);
      for (int p = p_start; p < 3 && rc == 0; ++p) {
        if (p_d1[p] == ax || p_d2[p] == ax) {
          if (3 + p >= n_fields || !s_fields[3 + p]) return -1;
          rc = dw_bc_apply_axis(is_cuda, device_id, stream, dtype, ndim, dims,
                                n_shots, shot_idx, fd_pad, ax,
                                dw::DW_LINE_EL_SHEAR, 0, bc[2LL * ax],
                                bc[2LL * ax + 1], s_fields[3 + p]);
        }
      }
    }
  } else {
    for (int ax = 2; ax >= ax_start && rc == 0; --ax) {
      if (bc[2LL * ax] == DW_BC_PML && bc[2LL * ax + 1] == DW_BC_PML) continue;
      for (int p = 2; p >= p_start && rc == 0; --p) {
        if (p_d1[p] == ax || p_d2[p] == ax) {
          if (3 + p >= n_fields || !s_fields[3 + p]) return -1;
          rc = dw_bc_apply_axis(is_cuda, device_id, stream, dtype, ndim, dims,
                                n_shots, shot_idx, fd_pad, ax,
                                dw::DW_LINE_EL_SHEAR, 1, bc[2LL * ax],
                                bc[2LL * ax + 1], s_fields[3 + p]);
        }
      }
      if (rc == 0) {
        if (ax >= n_fields || !s_fields[ax]) return -1;
        rc = dw_bc_apply_axis(is_cuda, device_id, stream, dtype, ndim, dims,
                              n_shots, shot_idx, fd_pad, ax, dw::DW_LINE_STAG_P,
                              1, bc[2LL * ax], bc[2LL * ax + 1], s_fields[ax]);
      }
    }
  }
  return rc;
}

int dw_bc_apply_elastic_v(int is_cuda, int device_id, void* stream, int dtype,
                          int ndim, const int64_t dims[3], int64_t n_shots,
                          int64_t shot_idx, int64_t fd_pad, const int32_t bc[6],
                          int is_adj, void* const* v_fields, int n_fields) {
  int const ax_start = 3 - ndim;
  if (ax_start < 0 || ax_start > 2 || !v_fields) return -1;
  int rc = 0;
  if (!is_adj) {
    for (int ax = ax_start; ax < 3 && rc == 0; ++ax) {
      if (bc[2LL * ax] == DW_BC_PML && bc[2LL * ax + 1] == DW_BC_PML) continue;
      for (int k = ax_start; k < 3 && rc == 0; ++k) {
        if (k >= n_fields || !v_fields[k]) return -1;
        int const rule = (k == ax) ? dw::DW_LINE_EL_V_OFF : dw::DW_LINE_EL_V_ON;
        rc = dw_bc_apply_axis(is_cuda, device_id, stream, dtype, ndim, dims,
                              n_shots, shot_idx, fd_pad, ax, rule, 0,
                              bc[2LL * ax], bc[2LL * ax + 1], v_fields[k]);
      }
    }
  } else {
    for (int ax = 2; ax >= ax_start && rc == 0; --ax) {
      if (bc[2LL * ax] == DW_BC_PML && bc[2LL * ax + 1] == DW_BC_PML) continue;
      for (int k = 2; k >= ax_start && rc == 0; --k) {
        if (k >= n_fields || !v_fields[k]) return -1;
        int const rule = (k == ax) ? dw::DW_LINE_EL_V_OFF : dw::DW_LINE_EL_V_ON;
        rc = dw_bc_apply_axis(is_cuda, device_id, stream, dtype, ndim, dims,
                              n_shots, shot_idx, fd_pad, ax, rule, 1,
                              bc[2LL * ax], bc[2LL * ax + 1], v_fields[k]);
      }
    }
  }
  return rc;
}

int dw_bc_gather_reg_d2(int is_cuda, int device_id, void* stream, int dtype,
                        int ndim, const int64_t dims[3], int64_t n_shots,
                        int64_t shot_idx, int64_t fd_pad, int axis, int bc_lo,
                        int bc_hi, double rd, double rd2, void* dst,
                        const void* q, const DwGatherPml* pml) {
  (void)ndim;
  if (bc_lo == DW_BC_PML && bc_hi == DW_BC_PML) return 0;
  if (!is_cuda) {
    if (dtype == DW_F32)
      gather_reg_d2_cpu<float>((float*)dst, (const float*)q, dims, n_shots,
                               shot_idx, fd_pad, axis, bc_lo, bc_hi, (float)rd,
                               (float)rd2, pml);
    else
      gather_reg_d2_cpu<double>((double*)dst, (const double*)q, dims, n_shots,
                                shot_idx, fd_pad, axis, bc_lo, bc_hi, rd, rd2,
                                pml);
    return 0;
  }
  int64_t const nz = dims[0], ny = dims[1], nx = dims[2];
  int64_t const nax = dims[axis];
  int64_t nlines_per_shot =
      (axis == 2) ? (nz * ny) : ((axis == 1) ? (nz * nx) : (ny * nx));
  int64_t total_lines = nlines_per_shot * n_shots;
  DwGatherRegParams p{dst,
                      q,
                      pml ? pml->b : nullptr,
                      pml ? pml->db : nullptr,
                      pml ? pml->psi : nullptr,
                      pml ? pml->zeta : nullptr,
                      nz,
                      ny,
                      nx,
                      n_shots,
                      nz * ny * nx,
                      fd_pad,
                      pml ? pml->slab_hi_beg : nax,
                      pml ? pml->slab_shift : 0,
                      (pml && pml->slab_len > 0) ? pml->slab_len : nax,
                      pml ? pml->slab_shot_numel : (nz * ny * nx),
                      axis,
                      bc_lo,
                      bc_hi,
                      rd,
                      rd2};
  return launch_boundary_1d(device_id, stream, dtype, "dw_gather_reg_d2_f32",
                            "dw_gather_reg_d2_f64", total_lines, 128u, &p);
}

int dw_bc_gather_stag(int is_cuda, int device_id, void* stream, int dtype,
                      int ndim, const int64_t dims[3], int64_t n_shots,
                      int64_t shot_idx, int64_t fd_pad, int axis,
                      const int64_t box_lo[3], const int64_t box_hi[3],
                      int fwd_is_h1, int include_hi_edge, int bc_lo, int bc_hi,
                      double scale, void* dst, const void* dual,
                      const DwGatherPml* pml) {
  (void)ndim;
  if (bc_lo == DW_BC_PML && bc_hi == DW_BC_PML) return 0;
  if (!is_cuda) {
    if (dtype == DW_F32)
      gather_stag_cpu<float>((float*)dst, (const float*)dual, dims, n_shots,
                             shot_idx, fd_pad, axis, box_lo, box_hi, fwd_is_h1,
                             include_hi_edge, bc_lo, bc_hi, (float)scale, pml);
    else
      gather_stag_cpu<double>((double*)dst, (const double*)dual, dims, n_shots,
                              shot_idx, fd_pad, axis, box_lo, box_hi, fwd_is_h1,
                              include_hi_edge, bc_lo, bc_hi, scale, pml);
    return 0;
  }
  int64_t const nz = dims[0], ny = dims[1], nx = dims[2];
  int64_t const nax = dims[axis];
  int64_t n0 = (axis == 0) ? (box_hi[1] - box_lo[1]) : (box_hi[0] - box_lo[0]);
  int64_t n1 = (axis == 2) ? (box_hi[1] - box_lo[1]) : (box_hi[2] - box_lo[2]);
  if (n0 <= 0 || n1 <= 0) return 0;
  int64_t total_lines = n0 * n1 * n_shots;
  DwGatherStagParams p{dst,
                       dual,
                       pml ? pml->b : nullptr,
                       pml ? pml->psi : nullptr,
                       nz,
                       ny,
                       nx,
                       n_shots,
                       nz * ny * nx,
                       fd_pad,
                       box_lo[0],
                       box_lo[1],
                       box_lo[2],
                       box_hi[0],
                       box_hi[1],
                       box_hi[2],
                       pml ? pml->slab_hi_beg : nax,
                       pml ? pml->slab_shift : 0,
                       (pml && pml->slab_len > 0) ? pml->slab_len : nax,
                       pml ? pml->slab_shot_numel : (nz * ny * nx),
                       axis,
                       fwd_is_h1,
                       include_hi_edge,
                       bc_lo,
                       bc_hi,
                       pml ? pml->is_mpml : 0,
                       scale};
  return launch_boundary_1d(device_id, stream, dtype, "dw_gather_stag_f32",
                            "dw_gather_stag_f64", total_lines, 128u, &p);
}

int dw_scatter_add(int is_cuda, int device_id, void* stream, int dtype,
                   int64_t n_shots, int64_t shot_idx, int64_t shot_numel,
                   int64_t n_per_shot, int64_t t_offset,
                   const int64_t* locations, const void* amplitudes,
                   double scale, void* field) {
  if (!field) return 0;
  return dw_scatter_add_trace(is_cuda, device_id, stream, dtype, 1, n_shots,
                              shot_idx, shot_numel, n_per_shot, t_offset,
                              locations, amplitudes, scale, field, nullptr,
                              nullptr);
}

int dw_gather(int is_cuda, int device_id, void* stream, int dtype,
              int64_t n_shots, int64_t shot_idx, int64_t shot_numel,
              int64_t n_per_shot, int64_t t_offset, const int64_t* locations,
              void* amplitudes, double scale, const void* field) {
  if (!field) return 0;
  return dw_gather_trace(is_cuda, device_id, stream, dtype, 1, n_shots,
                         shot_idx, shot_numel, n_per_shot, t_offset, locations,
                         amplitudes, scale, field, nullptr, nullptr);
}

int dw_scatter_add_trace(int is_cuda, int device_id, void* stream, int dtype,
                         int ndim, int64_t n_shots, int64_t shot_idx,
                         int64_t shot_numel, int64_t n_per_shot,
                         int64_t t_offset, const int64_t* locations,
                         const void* amplitudes, double scale, void* s0,
                         void* s1, void* s2) {
  if (n_per_shot <= 0 || !locations || !amplitudes) return 0;
  if (!is_cuda) {
    if (ndim == 1) {
      if (!s0) return 0;
      if (dtype == DW_F32)
        scatter_add_cpu<float>((float*)s0, locations, (const float*)amplitudes,
                               n_shots, shot_idx, shot_numel, n_per_shot,
                               t_offset, (float)scale);
      else
        scatter_add_cpu<double>((double*)s0, locations,
                                (const double*)amplitudes, n_shots, shot_idx,
                                shot_numel, n_per_shot, t_offset, scale);
    } else if (dtype == DW_F32) {
      scatter_add_trace_cpu<float>(ndim, (float*)s0, (float*)s1, (float*)s2,
                                   locations, (const float*)amplitudes, n_shots,
                                   shot_idx, shot_numel, n_per_shot, t_offset,
                                   (float)scale);
    } else {
      scatter_add_trace_cpu<double>(ndim, (double*)s0, (double*)s1, (double*)s2,
                                    locations, (const double*)amplitudes,
                                    n_shots, shot_idx, shot_numel, n_per_shot,
                                    t_offset, scale);
    }
    return 0;
  }
  DwSurveyParams p{
      s0,      s1,         s2,         locations, const_cast<void*>(amplitudes),
      n_shots, shot_numel, n_per_shot, t_offset,  ndim,
      scale};
  return launch_boundary_1d(device_id, stream, dtype, "dw_scatter_add_f32",
                            "dw_scatter_add_f64", n_shots * n_per_shot, 128u,
                            &p);
}

int dw_gather_trace(int is_cuda, int device_id, void* stream, int dtype,
                    int ndim, int64_t n_shots, int64_t shot_idx,
                    int64_t shot_numel, int64_t n_per_shot, int64_t t_offset,
                    const int64_t* locations, void* amplitudes, double scale,
                    const void* s0, const void* s1, const void* s2) {
  if (n_per_shot <= 0 || !locations || !amplitudes) return 0;
  if (!is_cuda) {
    if (ndim == 1 && s0) {
      if (dtype == DW_F32)
        gather_cpu<float>((const float*)s0, locations, (float*)amplitudes,
                          n_shots, shot_idx, shot_numel, n_per_shot, t_offset,
                          (float)scale);
      else
        gather_cpu<double>((const double*)s0, locations, (double*)amplitudes,
                           n_shots, shot_idx, shot_numel, n_per_shot, t_offset,
                           scale);
    } else if (dtype == DW_F32) {
      gather_trace_cpu<float>(ndim, (const float*)s0, (const float*)s1,
                              (const float*)s2, locations, (float*)amplitudes,
                              n_shots, shot_idx, shot_numel, n_per_shot,
                              t_offset, (float)scale);
    } else {
      gather_trace_cpu<double>(ndim, (const double*)s0, (const double*)s1,
                               (const double*)s2, locations,
                               (double*)amplitudes, n_shots, shot_idx,
                               shot_numel, n_per_shot, t_offset, scale);
    }
    return 0;
  }
  DwSurveyParams p{const_cast<void*>(s0),
                   const_cast<void*>(s1),
                   const_cast<void*>(s2),
                   locations,
                   amplitudes,
                   n_shots,
                   shot_numel,
                   n_per_shot,
                   t_offset,
                   ndim,
                   scale};
  return launch_boundary_1d(device_id, stream, dtype, "dw_gather_f32",
                            "dw_gather_f64", n_shots * n_per_shot, 128u, &p);
}

int dw_negate_buf(int is_cuda, int device_id, void* stream, int dtype,
                  int64_t numel, void* buf) {
  if (numel <= 0 || !buf) return 0;
  if (!is_cuda) {
    if (dtype == DW_F32)
      negate_cpu<float>((float*)buf, numel);
    else
      negate_cpu<double>((double*)buf, numel);
    return 0;
  }
  DwUnaryParams p{buf, numel};
  return launch_boundary_1d(device_id, stream, dtype, "dw_negate_f32",
                            "dw_negate_f64", numel, 256u, &p);
}

int dw_zero_buf(int is_cuda, int device_id, void* stream, int dtype,
                int64_t numel, void* buf) {
  (void)device_id;
  if (numel <= 0 || !buf) return 0;
  size_t bytes =
      (size_t)numel * (dtype == DW_F32 ? sizeof(float) : sizeof(double));
  if (!is_cuda) {
    memset(buf, 0, bytes);
    return 0;
  }
  return dw_cuda_memset_d8_async(buf, 0, bytes, stream);
}

int dw_reduce_shots_grad(int is_cuda, int device_id, void* stream, int dtype,
                         void* grad_dst, const void* grad_shots,
                         int64_t n_shots, int64_t shot_numel) {
  if (!grad_dst || !grad_shots || n_shots <= 0 || shot_numel <= 0) return 0;
  if (!is_cuda) {
    if (dtype == DW_F32)
      reduce_shots_cpu<float>((float*)grad_dst, (const float*)grad_shots,
                              n_shots, shot_numel);
    else
      reduce_shots_cpu<double>((double*)grad_dst, (const double*)grad_shots,
                               n_shots, shot_numel);
    return 0;
  }
  DwReduceShotsParams p{grad_dst, grad_shots, n_shots, shot_numel};
  return launch_boundary_1d(device_id, stream, dtype, "dw_reduce_shots_f32",
                            "dw_reduce_shots_f64", shot_numel, 256u, &p);
}

} /* extern "C" */
