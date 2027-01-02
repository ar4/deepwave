/* dw_stencils.h — Pure DW_HOST_DEVICE finite-difference stencils & PML
 * accessors.
 *
 * Single source of truth for CPU (C++17) and CUDA device kernels.
 * Preserves exact neighbour-minus-centre second-derivative operation order
 * (zero curvature on constant fields) and exact Taylor staggered weights.
 */
#ifndef DW_STENCILS_H
#define DW_STENCILS_H

#include <stdint.h>

#include "dw_dispatch.h"

/* Per-axis compact live C-PML slab geometry.
 * For axis a in {0=z, 1=y, 2=x}, a compacted PML buffer has shape:
 *   ax == 0: [n_shots, len[0], ny, nx]
 *   ax == 1: [n_shots, nz, len[1], nx]
 *   ax == 2: [n_shots, nz, ny, len[2]]
 * Coordinate mapping: c_slab = (c < hi_beg[a]) ? c : (c - shift[a]).
 * Non-compacted identity has shift[a] == 0, hi_beg[a] == dims[a],
 * len[a] == dims[a].
 */
struct DwPmlSlab {
  int64_t hi_beg[3];
  int64_t shift[3];
  int64_t len[3];
  int64_t shot_numel[3];
};

DW_HOST_DEVICE DwPmlSlab dw_make_slab(const DwGrid& G) {
  DwPmlSlab S{};
  int64_t const nz = G.dims[0], ny = G.dims[1], nx = G.dims[2];
  for (int a = 0; a < 3; ++a) {
    int64_t const n = G.dims[a];
    int64_t const sh = G.slab_shift[a];
    if (sh > 0 && G.slab_len[a] > 0) {
      S.hi_beg[a] = G.slab_hi_beg[a];
      S.shift[a] = sh;
      S.len[a] = G.slab_len[a];
    } else {
      S.hi_beg[a] = n;
      S.shift[a] = 0;
      S.len[a] = n;
    }
  }
  S.shot_numel[0] = S.len[0] * ny * nx;
  S.shot_numel[1] = nz * S.len[1] * nx;
  S.shot_numel[2] = nz * ny * S.len[2];
  return S;
}

DW_HOST_DEVICE int64_t dw_slab_c(const DwPmlSlab& S, int ax, int64_t c) {
  return (c < S.hi_beg[ax]) ? c : (c - S.shift[ax]);
}

DW_HOST_DEVICE int64_t dw_slab_i(const DwPmlSlab& S, int ax, int64_t shot,
                                 int64_t z, int64_t y, int64_t x, int64_t ny,
                                 int64_t nx) {
  if (ax == 0) {
    return shot * S.shot_numel[0] + (dw_slab_c(S, 0, z) * ny + y) * nx + x;
  }
  if (ax == 1) {
    return shot * S.shot_numel[1] + (z * S.len[1] + dw_slab_c(S, 1, y)) * nx +
           x;
  }
  return shot * S.shot_numel[2] + (z * ny + y) * S.len[2] + dw_slab_c(S, 2, x);
}

/* Per-shot row base for CPU SIMD loops: for ax == 0/1, `buf[base + x]`
 * indexes cell (z, y, x) with unit stride in x; for ax == 2, `x_sample` lies
 * in a contiguous PML segment (all < hi_beg[2] or all >= hi_beg[2]), so
 * `buf[base + x]` is STILL unit-stride in x. */
DW_HOST_DEVICE int64_t dw_slab_row_base(const DwPmlSlab& S, int ax, int64_t z,
                                        int64_t y, int64_t x_sample, int64_t ny,
                                        int64_t nx) {
  if (ax == 0) {
    return (dw_slab_c(S, 0, z) * ny + y) * nx;
  }
  if (ax == 1) {
    return (z * S.len[1] + dw_slab_c(S, 1, y)) * nx;
  }
  int64_t const row_off = (z * ny + y) * S.len[2];
  return (x_sample < S.hi_beg[2]) ? row_off : (row_off - S.shift[2]);
}

namespace dw {

/* Regular-grid centred 1st derivative: Acc in {2, 4, 6, 8}. */
template <int Acc, typename T>
DW_HOST_DEVICE T diff1(const T* DW_RESTRICT f, int64_t i, int64_t s, T rd) {
  if constexpr (Acc == 2) {
    return (T(0.5) * (f[i + s] - f[i - s])) * rd;
  } else if constexpr (Acc == 4) {
    return (T(8.0 / 12.0) * (f[i + s] - f[i - s]) +
            T(-1.0 / 12.0) * (f[i + 2 * s] - f[i - 2 * s])) *
           rd;
  } else if constexpr (Acc == 6) {
    return (T(3.0 / 4.0) * (f[i + s] - f[i - s]) +
            T(-3.0 / 20.0) * (f[i + 2 * s] - f[i - 2 * s]) +
            T(1.0 / 60.0) * (f[i + 3 * s] - f[i - 3 * s])) *
           rd;
  } else {
    return (T(4.0 / 5.0) * (f[i + s] - f[i - s]) +
            T(-1.0 / 5.0) * (f[i + 2 * s] - f[i - 2 * s]) +
            T(4.0 / 105.0) * (f[i + 3 * s] - f[i - 3 * s]) +
            T(-1.0 / 280.0) * (f[i + 4 * s] - f[i - 4 * s])) *
           rd;
  }
}

/* Regular-grid centred 1st derivative of product a[coord]*f[i] (for scalar
 * PML). */
template <int Acc, typename T>
DW_HOST_DEVICE T diff1_prod(const T* DW_RESTRICT a, const T* DW_RESTRICT f,
                            int64_t c, int64_t i, int64_t s, T rd) {
  if constexpr (Acc == 2) {
    return (T(0.5) * (a[c + 1] * f[i + s] - a[c - 1] * f[i - s])) * rd;
  } else if constexpr (Acc == 4) {
    return (T(8.0 / 12.0) * (a[c + 1] * f[i + s] - a[c - 1] * f[i - s]) +
            T(-1.0 / 12.0) *
                (a[c + 2] * f[i + 2 * s] - a[c - 2] * f[i - 2 * s])) *
           rd;
  } else if constexpr (Acc == 6) {
    return (T(3.0 / 4.0) * (a[c + 1] * f[i + s] - a[c - 1] * f[i - s]) +
            T(-3.0 / 20.0) *
                (a[c + 2] * f[i + 2 * s] - a[c - 2] * f[i - 2 * s]) +
            T(1.0 / 60.0) *
                (a[c + 3] * f[i + 3 * s] - a[c - 3] * f[i - 3 * s])) *
           rd;
  } else {
    return (T(4.0 / 5.0) * (a[c + 1] * f[i + s] - a[c - 1] * f[i - s]) +
            T(-1.0 / 5.0) *
                (a[c + 2] * f[i + 2 * s] - a[c - 2] * f[i - 2 * s]) +
            T(4.0 / 105.0) *
                (a[c + 3] * f[i + 3 * s] - a[c - 3] * f[i - 3 * s]) +
            T(-1.0 / 280.0) *
                (a[c + 4] * f[i + 4 * s] - a[c - 4] * f[i - 4 * s])) *
           rd;
  }
}

/* Regular-grid centred 2nd derivative using neighbour-minus-centre differences
 * so constant fields yield exact 0.0 without rounding cancellation. */
template <int Acc, typename T, typename Fn>
DW_HOST_DEVICE T diff2_fn(Fn&& fn, T f0, T rd2) {
  if constexpr (Acc == 2) {
    return ((fn(1) - f0) + (fn(-1) - f0)) * rd2;
  } else if constexpr (Acc == 4) {
    return (T(4.0 / 3.0) * ((fn(1) - f0) + (fn(-1) - f0)) +
            T(-1.0 / 12.0) * ((fn(2) - f0) + (fn(-2) - f0))) *
           rd2;
  } else if constexpr (Acc == 6) {
    return (T(3.0 / 2.0) * ((fn(1) - f0) + (fn(-1) - f0)) +
            T(-3.0 / 20.0) * ((fn(2) - f0) + (fn(-2) - f0)) +
            T(1.0 / 90.0) * ((fn(3) - f0) + (fn(-3) - f0))) *
           rd2;
  } else {
    return (T(8.0 / 5.0) * ((fn(1) - f0) + (fn(-1) - f0)) +
            T(-1.0 / 5.0) * ((fn(2) - f0) + (fn(-2) - f0)) +
            T(8.0 / 315.0) * ((fn(3) - f0) + (fn(-3) - f0)) +
            T(-1.0 / 560.0) * ((fn(4) - f0) + (fn(-4) - f0))) *
           rd2;
  }
}

template <int Acc, typename T>
DW_HOST_DEVICE T diff2(const T* DW_RESTRICT f, int64_t i, int64_t s, T rd2) {
  return diff2_fn<Acc, T>([&](int k) -> T { return f[i + (int64_t)k * s]; },
                          f[i], rd2);
}

/* Staggered backward difference (DIFF*1): taps (q, -1-q) -> integer node from
 * half-node. */
template <int Acc, typename T>
DW_HOST_DEVICE T stag_bwd(const T* DW_RESTRICT f, int64_t i, int64_t s, T rd) {
  if constexpr (Acc == 2) {
    return (f[i] - f[i - s]) * rd;
  } else if constexpr (Acc == 4) {
    return (T(9.0 / 8.0) * (f[i] - f[i - s]) +
            T(-1.0 / 24.0) * (f[i + s] - f[i - 2 * s])) *
           rd;
  } else if constexpr (Acc == 6) {
    return (T(75.0 / 64.0) * (f[i] - f[i - s]) +
            T(-25.0 / 384.0) * (f[i + s] - f[i - 2 * s]) +
            T(3.0 / 640.0) * (f[i + 2 * s] - f[i - 3 * s])) *
           rd;
  } else {
    return (T(1225.0 / 1024.0) * (f[i] - f[i - s]) +
            T(-245.0 / 3072.0) * (f[i + s] - f[i - 2 * s]) +
            T(49.0 / 5120.0) * (f[i + 2 * s] - f[i - 3 * s]) +
            T(-5.0 / 7168.0) * (f[i + 3 * s] - f[i - 4 * s])) *
           rd;
  }
}

/* Staggered forward difference (DIFF*H1): taps (1+q, -q) -> half-node from
 * integer node. */
template <int Acc, typename T>
DW_HOST_DEVICE T stag_fwd(const T* DW_RESTRICT f, int64_t i, int64_t s, T rd) {
  if constexpr (Acc == 2) {
    return (f[i + s] - f[i]) * rd;
  } else if constexpr (Acc == 4) {
    return (T(9.0 / 8.0) * (f[i + s] - f[i]) +
            T(-1.0 / 24.0) * (f[i + 2 * s] - f[i - s])) *
           rd;
  } else if constexpr (Acc == 6) {
    return (T(75.0 / 64.0) * (f[i + s] - f[i]) +
            T(-25.0 / 384.0) * (f[i + 2 * s] - f[i - s]) +
            T(3.0 / 640.0) * (f[i + 3 * s] - f[i - 2 * s])) *
           rd;
  } else {
    return (T(1225.0 / 1024.0) * (f[i + s] - f[i]) +
            T(-245.0 / 3072.0) * (f[i + 2 * s] - f[i - s]) +
            T(49.0 / 5120.0) * (f[i + 3 * s] - f[i - 2 * s]) +
            T(-5.0 / 7168.0) * (f[i + 4 * s] - f[i - 3 * s])) *
           rd;
  }
}

/* Staggered backward/forward differences of arbitrary callable expr(d)
 * (for adjoint PML terms (1+b)*dual + b*m). */
template <int Acc, typename T, typename Fn>
DW_HOST_DEVICE T stag_bwd_fn(Fn&& fn, T rd) {
  if constexpr (Acc == 2) {
    return (fn(0) - fn(-1)) * rd;
  } else if constexpr (Acc == 4) {
    return (T(9.0 / 8.0) * (fn(0) - fn(-1)) +
            T(-1.0 / 24.0) * (fn(1) - fn(-2))) *
           rd;
  } else if constexpr (Acc == 6) {
    return (T(75.0 / 64.0) * (fn(0) - fn(-1)) +
            T(-25.0 / 384.0) * (fn(1) - fn(-2)) +
            T(3.0 / 640.0) * (fn(2) - fn(-3))) *
           rd;
  } else {
    return (T(1225.0 / 1024.0) * (fn(0) - fn(-1)) +
            T(-245.0 / 3072.0) * (fn(1) - fn(-2)) +
            T(49.0 / 5120.0) * (fn(2) - fn(-3)) +
            T(-5.0 / 7168.0) * (fn(3) - fn(-4))) *
           rd;
  }
}

template <int Acc, typename T, typename Fn>
DW_HOST_DEVICE T stag_fwd_fn(Fn&& fn, T rd) {
  if constexpr (Acc == 2) {
    return (fn(1) - fn(0)) * rd;
  } else if constexpr (Acc == 4) {
    return (T(9.0 / 8.0) * (fn(1) - fn(0)) +
            T(-1.0 / 24.0) * (fn(2) - fn(-1))) *
           rd;
  } else if constexpr (Acc == 6) {
    return (T(75.0 / 64.0) * (fn(1) - fn(0)) +
            T(-25.0 / 384.0) * (fn(2) - fn(-1)) +
            T(3.0 / 640.0) * (fn(3) - fn(-2))) *
           rd;
  } else {
    return (T(1225.0 / 1024.0) * (fn(1) - fn(0)) +
            T(-245.0 / 3072.0) * (fn(2) - fn(-1)) +
            T(49.0 / 5120.0) * (fn(3) - fn(-2)) +
            T(-5.0 / 7168.0) * (fn(4) - fn(-3))) *
           rd;
  }
}

/* Runtime FD weight tables (used in accuracy-independent Layer B guard
 * gathers). */
template <typename T>
DW_HOST_DEVICE T stag_weight(int fd_pad, int q) {
  if (fd_pad == 1) return T(1.0);
  if (fd_pad == 2) return (q == 0) ? T(9.0 / 8.0) : T(-1.0 / 24.0);
  if (fd_pad == 3)
    return (q == 0) ? T(75.0 / 64.0)
                    : ((q == 1) ? T(-25.0 / 384.0) : T(3.0 / 640.0));
  return (q == 0)
             ? T(1225.0 / 1024.0)
             : ((q == 1) ? T(-245.0 / 3072.0)
                         : ((q == 2) ? T(49.0 / 5120.0) : T(-5.0 / 7168.0)));
}

template <typename T>
DW_HOST_DEVICE T reg_d1_weight(int fd_pad, int k) {
  if (fd_pad == 1) return T(0.5);
  if (fd_pad == 2) return (k == 1) ? T(8.0 / 12.0) : T(-1.0 / 12.0);
  if (fd_pad == 3)
    return (k == 1) ? T(3.0 / 4.0)
                    : ((k == 2) ? T(-3.0 / 20.0) : T(1.0 / 60.0));
  return (k == 1) ? T(4.0 / 5.0)
                  : ((k == 2) ? T(-1.0 / 5.0)
                              : ((k == 3) ? T(4.0 / 105.0) : T(-1.0 / 280.0)));
}

template <typename T>
DW_HOST_DEVICE T reg_d2_weight(int fd_pad, int k) {
  if (fd_pad == 1) return T(1.0);
  if (fd_pad == 2) return (k == 1) ? T(4.0 / 3.0) : T(-1.0 / 12.0);
  if (fd_pad == 3)
    return (k == 1) ? T(3.0 / 2.0)
                    : ((k == 2) ? T(-3.0 / 20.0) : T(1.0 / 90.0));
  return (k == 1) ? T(8.0 / 5.0)
                  : ((k == 2) ? T(-1.0 / 5.0)
                              : ((k == 3) ? T(8.0 / 315.0) : T(-1.0 / 560.0)));
}

} /* namespace dw */

#endif /* DW_STENCILS_H */
