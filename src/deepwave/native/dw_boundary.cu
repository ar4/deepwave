/* dw_boundary.cu — Layer B CUDA device kernels (compiled ONCE to
 * boundary.fatbin).
 *
 * Includes: runtime-fd_pad BC fills & exact adjoint folds, generic kinematic
 * guard gathers, sparse source scatter-add / receiver gather, negate,
 * shot-gradient reduction, and coalesced warp-32 NaN/subnormal-safe 8-bit
 * block quantization compress/decompress (1D/2D/3D, f32 & f64).
 */
#include <stdint.h>

#include "dw_boundary.h"
#include "dw_codec.h"
#include "dw_cuda_common.h"

namespace {

template <typename T>
__device__ __forceinline__ void bc_apply_axis_impl(DwBcLineParams P) {
  int64_t nlines = (P.axis == 2)
                       ? (P.nz * P.ny)
                       : ((P.axis == 1) ? (P.nz * P.nx) : (P.ny * P.nx));
  int64_t total = nlines * P.n_shots;
  for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
       idx < total; idx += (int64_t)gridDim.x * blockDim.x) {
    int64_t sh = idx / nlines;
    int64_t line = idx - sh * nlines;
    T* f = (T*)P.field + sh * P.shot_numel;
    int64_t base = 0, nax = 0, stride = 0;
    if (P.axis == 2) {
      base = line * P.nx;
      nax = P.nx;
      stride = 1;
    } else if (P.axis == 1) {
      int64_t z = line / P.nx;
      int64_t x = line - z * P.nx;
      base = z * P.ny * P.nx + x;
      nax = P.ny;
      stride = P.nx;
    } else {
      base = line;
      nax = P.nz;
      stride = P.ny * P.nx;
    }
    dw::apply_line_rule(P.rule, P.is_adj, f, base, nax, stride, P.fd_pad,
                        P.bc_lo, P.bc_hi);
  }
}

template <typename T>
__device__ __forceinline__ void gather_reg_d2_impl(DwGatherRegParams P) {
  int64_t nlines = (P.axis == 2)
                       ? (P.nz * P.ny)
                       : ((P.axis == 1) ? (P.nz * P.nx) : (P.ny * P.nx));
  int64_t total = nlines * P.n_shots;
  int64_t pad = P.fd_pad;
  const T* b = (const T*)P.b;
  const T* db = (const T*)P.db;
  for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
       idx < total; idx += (int64_t)gridDim.x * blockDim.x) {
    int64_t sh = idx / nlines;
    int64_t line = idx - sh * nlines;
    T* dst = (T*)P.dst + sh * P.shot_numel;
    const T* q = (const T*)P.q + sh * P.shot_numel;
    const T* psi = P.psi ? ((const T*)P.psi + sh * P.slab_shot_numel) : nullptr;
    const T* zeta =
        P.zeta ? ((const T*)P.zeta + sh * P.slab_shot_numel) : nullptr;
    int64_t base = 0, nax = 0, stride = 0, slab_base = 0, slab_stride = 0;
    if (P.axis == 2) {
      int64_t z = line / P.ny;
      int64_t y = line - z * P.ny;
      if ((P.nz > 1 && (z < pad || z >= P.nz - pad)) ||
          (P.ny > 1 && (y < pad || y >= P.ny - pad)))
        continue;
      base = line * P.nx;
      nax = P.nx;
      stride = 1;
      slab_base = line * P.slab_len;
      slab_stride = 1;
    } else if (P.axis == 1) {
      int64_t z = line / P.nx;
      int64_t x = line - z * P.nx;
      if ((P.nz > 1 && (z < pad || z >= P.nz - pad)) || x < pad ||
          x >= P.nx - pad)
        continue;
      base = z * P.ny * P.nx + x;
      nax = P.ny;
      stride = P.nx;
      slab_base = z * P.slab_len * P.nx + x;
      slab_stride = P.nx;
    } else {
      int64_t y = line / P.nx;
      int64_t x = line - y * P.nx;
      if (y < pad || y >= P.ny - pad || x < pad || x >= P.nx - pad) continue;
      base = line;
      nax = P.nz;
      stride = P.ny * P.nx;
      slab_base = line;
      slab_stride = P.ny * P.nx;
    }
    dw::gather_reg_d2_line(dst, q, b, db, psi, zeta, base, nax, stride,
                           slab_base, slab_stride, P.slab_hi_beg, P.slab_shift,
                           pad, (T)P.rd, (T)P.rd2, P.bc_lo, P.bc_hi);
  }
}

template <typename T>
__device__ __forceinline__ void gather_stag_impl(DwGatherStagParams P) {
  int64_t n0 = (P.axis == 0) ? (P.hi1 - P.lo1) : (P.hi0 - P.lo0);
  int64_t n1 = (P.axis == 2) ? (P.hi1 - P.lo1) : (P.hi2 - P.lo2);
  int64_t nlines = n0 * n1;
  int64_t total = nlines * P.n_shots;
  const T* b_prof = (const T*)P.b_prof;
  for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
       idx < total; idx += (int64_t)gridDim.x * blockDim.x) {
    int64_t sh = idx / nlines;
    int64_t line = idx - sh * nlines;
    int64_t i0 = line / n1;
    int64_t i1 = line - i0 * n1;
    T* dst = (T*)P.dst + sh * P.shot_numel;
    const T* dual = (const T*)P.dual + sh * P.shot_numel;
    const T* mem = P.mem ? ((const T*)P.mem + sh * P.slab_shot_numel) : nullptr;
    int64_t base = 0, nax = 0, stride = 0, slab_base = 0, slab_stride = 0,
            src_lo = 0, src_hi = 0;
    if (P.axis == 2) {
      int64_t z = P.lo0 + i0, y = P.lo1 + i1;
      base = (z * P.ny + y) * P.nx;
      nax = P.nx;
      stride = 1;
      slab_base = (z * P.ny + y) * P.slab_len;
      slab_stride = 1;
      src_lo = P.lo2;
      src_hi = P.hi2;
    } else if (P.axis == 1) {
      int64_t z = P.lo0 + i0, x = P.lo2 + i1;
      base = z * P.ny * P.nx + x;
      nax = P.ny;
      stride = P.nx;
      slab_base = z * P.slab_len * P.nx + x;
      slab_stride = P.nx;
      src_lo = P.lo1;
      src_hi = P.hi1;
    } else {
      int64_t y = P.lo1 + i0, x = P.lo2 + i1;
      base = y * P.nx + x;
      nax = P.nz;
      stride = P.ny * P.nx;
      slab_base = y * P.nx + x;
      slab_stride = P.ny * P.nx;
      src_lo = P.lo0;
      src_hi = P.hi0;
    }
    dw::gather_stag_line(dst, dual, b_prof, mem, base, nax, stride, slab_base,
                         slab_stride, P.slab_hi_beg, P.slab_shift, P.fd_pad,
                         src_lo, src_hi, P.fwd_is_h1, P.include_hi_edge,
                         P.is_mpml, (T)P.scale, P.bc_lo, P.bc_hi);
  }
}

template <typename T>
__device__ __forceinline__ void scatter_add_impl(DwSurveyParams P) {
  int64_t total = P.n_shots * P.n_per_shot;
  for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
       idx < total; idx += (int64_t)gridDim.x * blockDim.x) {
    int64_t sh = idx / P.n_per_shot;
    int64_t loc = P.locations[idx];
    if ((uint64_t)loc >= (uint64_t)P.shot_numel) continue;
    T v = (T)P.scale * ((const T*)P.amplitudes)[P.t_offset * total + idx];
    int64_t off = sh * P.shot_numel + loc;
    if (P.f0) dw_atomic_add((T*)P.f0 + off, v);
    if (P.n_fields >= 2 && P.f1) dw_atomic_add((T*)P.f1 + off, v);
    if (P.n_fields >= 3 && P.f2) dw_atomic_add((T*)P.f2 + off, v);
  }
}

template <typename T>
__device__ __forceinline__ void gather_impl(const DwSurveyParams& P) {
  int64_t total = P.n_shots * P.n_per_shot;
  for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
       idx < total; idx += (int64_t)gridDim.x * blockDim.x) {
    int64_t sh = idx / P.n_per_shot;
    int64_t loc = P.locations[idx];
    if ((uint64_t)loc >= (uint64_t)P.shot_numel) continue;
    int64_t off = sh * P.shot_numel + loc;
    T sum = T(0);
    if (P.f0) sum += ((const T*)P.f0)[off];
    if (P.n_fields >= 2 && P.f1) sum += ((const T*)P.f1)[off];
    if (P.n_fields >= 3 && P.f2) sum += ((const T*)P.f2)[off];
    ((T*)P.amplitudes)[P.t_offset * total + idx] = (T)P.scale * sum;
  }
}

template <typename T>
__device__ __forceinline__ void negate_impl(DwUnaryParams P) {
  for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < P.numel;
       i += (int64_t)gridDim.x * blockDim.x) {
    ((T*)P.buf)[i] = -((T*)P.buf)[i];
  }
}

template <typename T>
__device__ __forceinline__ void reduce_shots_impl(DwReduceShotsParams P) {
  T* dst = (T*)P.grad_dst;
  const T* src = (const T*)P.grad_shots;
  for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
       i < P.shot_numel; i += (int64_t)gridDim.x * blockDim.x) {
    T acc = dst[i];
    for (int64_t sh = 0; sh < P.n_shots; ++sh)
      acc += src[sh * P.shot_numel + i];
    dst[i] = acc;
  }
}

/* ---- Coalesced Warp-32 8-bit Block Quantization (NaN & Subnormal Safe) -- *
 * Encoding:
 *   code == 0       -> non-finite sentinel (NaN/Inf -> quiet NaN on decomp)
 *   code in [1,255] -> signed q = code - 128 in [-127, 127]
 *
 * Warp-coalesced launch geometry (matched by dw_storage.c):
 *   1D: block=(256, 1, 1), gx=ceil(nx/256), gy=min(n_shots, 65535)
 *       32 contiguous X-blocks of 8 elements per block, zero SMEM!
 *   2D: block=(32, 8, 1),  gx=ceil(nx/32), gy=min(nby, 65535), gz=min(n_shots,
 * 65535) 4 contiguous 8x8 blocks per block, 100% 128B coalesced along X! 3D:
 * block=(32, 8, 1),  gx=ceil(nx/32), gy=min(nby, 65535), gz=min(nbz*n_shots,
 * 65535) 4 contiguous 8x8x8 blocks per block; tz=0..7 held in registers!
 */
/* 8-lane sub-warp max reduction (zero shared memory). */
template <typename T>
__device__ __forceinline__ T subwarp8_max(T v) {
  T o4 = __shfl_xor_sync(0xFFFFFFFFu, v, 4);
  if (o4 > v) v = o4;
  T o2 = __shfl_xor_sync(0xFFFFFFFFu, v, 2);
  if (o2 > v) v = o2;
  T o1 = __shfl_xor_sync(0xFFFFFFFFu, v, 1);
  if (o1 > v) v = o1;
  return v;
}

/* Reduce per-row 8-lane maxima across 8 Y rows in shared memory and write the
 * 4 contiguous block maxima for this (32, 8) CUDA block. */
template <typename T>
__device__ __forceinline__ T block4x8_reduce_write(T smax[4][8], T aval, int tx,
                                                   int ty, int xblk_loc,
                                                   int lane8, int64_t bidx_base,
                                                   int64_t nbx,
                                                   uint8_t* out_shot) {
  aval = subwarp8_max(aval);
  if (lane8 == 0) smax[xblk_loc][ty] = aval;
  __syncthreads();
  if (ty == 0 && tx < 32) {
    T const v = subwarp8_max(smax[xblk_loc][lane8]);
    if (lane8 == 0) {
      smax[xblk_loc][0] = v;
      int64_t const bx_cur = (int64_t)blockIdx.x * 4 + xblk_loc;
      if (bx_cur < nbx) {
        memcpy(out_shot + (size_t)(bidx_base + bx_cur) * sizeof(T), &v,
               sizeof(T));
      }
    }
  }
  __syncthreads();
  return smax[xblk_loc][0];
}

template <typename T>
__device__ __forceinline__ void compress_impl(DwCompressParams P) {
  int64_t const shot_numel = P.nz * P.ny * P.nx;
  size_t const raw_comp_bytes =
      (size_t)P.n_blocks_per_shot * sizeof(T) + (size_t)shot_numel;
  size_t const shot_comp_bytes =
      ((raw_comp_bytes + sizeof(T) - 1) / sizeof(T)) * sizeof(T);

  if (P.ndim == 1) {
    int64_t const x = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t const bx = x >> 3;
    int const lane8 = (int)(threadIdx.x & 7);
    bool const valid = (x < P.nx);
    for (int64_t sh = (int64_t)blockIdx.y; sh < P.n_shots;
         sh += (int64_t)gridDim.y) {
      const T* __restrict__ in_shot = (const T*)P.input + sh * shot_numel;
      T const val = valid ? in_shot[x] : T(0);
      T aval = (valid && isfinite(val)) ? (val < T(0) ? -val : val) : T(0);
      aval = subwarp8_max(aval);

      uint8_t* const out_shot =
          (uint8_t*)P.output + (size_t)sh * shot_comp_bytes;
      uint8_t* const q_out = out_shot + (size_t)P.n_blocks_per_shot * sizeof(T);
      if (lane8 == 0 && bx < P.nbx) {
        memcpy(out_shot + (size_t)bx * sizeof(T), &aval, sizeof(T));
      }
      if (valid) q_out[x] = dw_int8_encode<T>(val, aval);
    }
    return;
  }

  /* 2D & 3D: block = (32, 8, 1) -> 4 contiguous X-blocks of 8 cells each */
  __shared__ T smax[4][8];
  int const tx = (int)threadIdx.x;
  int const ty = (int)threadIdx.y;
  int const xblk_loc = tx >> 3; /* 0..3 */
  int const lane8 = tx & 7;     /* 0..7 */
  int64_t const x = (int64_t)blockIdx.x * 32 + tx;
  bool const x_ok = (x < P.nx);

  int64_t const z_lim = (P.ndim == 3) ? (P.nbz * P.n_shots) : P.n_shots;
  for (int64_t by = (int64_t)blockIdx.y; by < P.nby; by += (int64_t)gridDim.y) {
    int64_t const y = (by << 3) + ty;
    bool const xy_ok = x_ok && (y < P.ny);
    for (int64_t cz = (int64_t)blockIdx.z; cz < z_lim;
         cz += (int64_t)gridDim.z) {
      int64_t sh = 0, bz = 0;
      if (P.ndim == 3) {
        sh = (P.n_shots == 1) ? 0 : (cz / P.nbz);
        bz = cz - sh * P.nbz;
      } else {
        sh = cz;
      }
      const T* __restrict__ in_shot = (const T*)P.input + sh * shot_numel;
      uint8_t* const out_shot =
          (uint8_t*)P.output + (size_t)sh * shot_comp_bytes;
      uint8_t* const q_out = out_shot + (size_t)P.n_blocks_per_shot * sizeof(T);

      if (P.ndim == 2) {
        int64_t const cell = y * P.nx + x;
        T const val = xy_ok ? in_shot[cell] : T(0);
        T const aval =
            (xy_ok && isfinite(val)) ? (val < T(0) ? -val : val) : T(0);
        T const max_abs = block4x8_reduce_write(
            smax, aval, tx, ty, xblk_loc, lane8, by * P.nbx, P.nbx, out_shot);
        if (xy_ok) q_out[cell] = dw_int8_encode<T>(val, max_abs);
        __syncthreads();
      } else {
        /* 3D: load up to 8 Z-slices in registers (100% coalesced X reads!) */
        int64_t const z0 = bz << 3;
        int const nz_loc = (z0 + 8 <= P.nz) ? 8 : (int)(P.nz - z0);
        int64_t const plane = P.ny * P.nx;
        int64_t const xy_off = y * P.nx + x;
        T vals[8];
        T aval = T(0);
#pragma unroll
        for (int tz = 0; tz < 8; ++tz) {
          if (xy_ok && tz < nz_loc) {
            T const v = in_shot[(z0 + tz) * plane + xy_off];
            vals[tz] = v;
            if (isfinite(v)) {
              T const av = v < T(0) ? -v : v;
              if (av > aval) aval = av;
            }
          } else {
            vals[tz] = T(0);
          }
        }
        T const max_abs =
            block4x8_reduce_write(smax, aval, tx, ty, xblk_loc, lane8,
                                  (bz * P.nby + by) * P.nbx, P.nbx, out_shot);
        if (xy_ok) {
#pragma unroll
          for (int tz = 0; tz < 8; ++tz) {
            if (tz < nz_loc) {
              q_out[(z0 + tz) * plane + xy_off] =
                  dw_int8_encode<T>(vals[tz], max_abs);
            }
          }
        }
        __syncthreads();
      }
    }
  }
}

template <typename T>
__device__ __forceinline__ void decompress_impl(const DwCompressParams& P) {
  int64_t const x = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (x >= P.nx) return;
  int64_t const shot_numel = P.nz * P.ny * P.nx;
  size_t const raw_comp_bytes =
      (size_t)P.n_blocks_per_shot * sizeof(T) + (size_t)shot_numel;
  size_t const shot_comp_bytes =
      ((raw_comp_bytes + sizeof(T) - 1) / sizeof(T)) * sizeof(T);

  int64_t const y_init =
      (P.ndim >= 2) ? ((int64_t)blockIdx.y * blockDim.y + threadIdx.y) : 0;
  int64_t const y_step = (P.ndim >= 2) ? ((int64_t)gridDim.y * blockDim.y) : 1;
  int64_t const y_end = (P.ndim >= 2) ? P.ny : 1;

  int64_t iter0 = 0, iter_end = 0, iter_step = 1;
  if (P.ndim == 3) {
    iter0 = (int64_t)blockIdx.z * blockDim.z + threadIdx.z;
    iter_end = P.nz * P.n_shots;
    iter_step = (int64_t)gridDim.z * blockDim.z;
  } else if (P.ndim == 2) {
    iter0 = (int64_t)blockIdx.z;
    iter_end = P.n_shots;
    iter_step = (int64_t)gridDim.z;
  } else {
    iter0 = (int64_t)blockIdx.y;
    iter_end = P.n_shots;
    iter_step = (int64_t)gridDim.y;
  }

  for (int64_t y = y_init; y < y_end; y += y_step) {
    int64_t const by_off = (y >> 3) * P.nbx + (x >> 3);
    for (int64_t it = iter0; it < iter_end; it += iter_step) {
      int64_t z = 0, sh = 0;
      if (P.ndim == 3) {
        if (P.n_shots == 1) {
          sh = 0;
          z = it;
        } else {
          sh = it / P.nz;
          z = it - sh * P.nz;
        }
      } else {
        sh = it;
      }

      int64_t const bidx = (z >> 3) * P.nby * P.nbx + by_off;
      const uint8_t* __restrict__ in_shot =
          (const uint8_t*)P.input + (size_t)sh * shot_comp_bytes;
      T max_abs;
      memcpy(&max_abs, in_shot + (size_t)bidx * sizeof(T), sizeof(T));
      const uint8_t* __restrict__ q_in =
          in_shot + (size_t)P.n_blocks_per_shot * sizeof(T);
      int64_t const cell = (z * P.ny + y) * P.nx + x;
      ((T*)P.output)[sh * shot_numel + cell] =
          dw_int8_decode<T>(q_in[cell], max_abs);
    }
  }
}

/* ---- Portable IEEE-754 RNE bfloat16 snapshot pack/unpack (SM 50..90+) --- */
template <typename T>
__device__ __forceinline__ void bf16_pack_impl(DwBf16Params P) {
  int64_t const n = P.numel;
  int64_t const tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  int64_t const stride = (int64_t)gridDim.x * blockDim.x;
  const T* __restrict__ in = (const T*)P.input;
  uint16_t* __restrict__ out = (uint16_t*)P.output;
  if constexpr (sizeof(T) == 4) {
    int64_t const n4 = n >> 2;
    if ((((uintptr_t)in & 15u) == 0u) && (((uintptr_t)out & 7u) == 0u)) {
      const float4* __restrict__ in4 = (const float4*)in;
      uint2* __restrict__ out4 = (uint2*)out;
      for (int64_t i = tid; i < n4; i += stride) {
        float4 const v = in4[i];
        uint32_t const lo = (uint32_t)dw_f32_to_bf16_rne(v.x) |
                            ((uint32_t)dw_f32_to_bf16_rne(v.y) << 16);
        uint32_t const hi = (uint32_t)dw_f32_to_bf16_rne(v.z) |
                            ((uint32_t)dw_f32_to_bf16_rne(v.w) << 16);
        out4[i] = make_uint2(lo, hi);
      }
      int64_t const tail = n4 << 2;
      for (int64_t i = tail + tid; i < n; i += stride)
        out[i] = dw_f32_to_bf16_rne(in[i]);
      return;
    }
    for (int64_t i = tid; i < n; i += stride)
      out[i] = dw_f32_to_bf16_rne(in[i]);
  } else {
    for (int64_t i = tid; i < n; i += stride)
      out[i] = dw_f64_to_bf16_rne(in[i]);
  }
}

template <typename T>
__device__ __forceinline__ void bf16_unpack_impl(DwBf16Params P) {
  int64_t const n = P.numel;
  int64_t const tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  int64_t const stride = (int64_t)gridDim.x * blockDim.x;
  const uint16_t* __restrict__ in = (const uint16_t*)P.input;
  T* __restrict__ out = (T*)P.output;
  if constexpr (sizeof(T) == 4) {
    int64_t const n4 = n >> 2;
    if ((((uintptr_t)in & 7u) == 0u) && (((uintptr_t)out & 15u) == 0u)) {
      const uint2* __restrict__ in4 = (const uint2*)in;
      float4* __restrict__ out4 = (float4*)out;
      for (int64_t i = tid; i < n4; i += stride) {
        uint2 const b = in4[i];
        out4[i] = make_float4(dw_bf16_to_f32((uint16_t)(b.x & 0xFFFFu)),
                              dw_bf16_to_f32((uint16_t)(b.x >> 16)),
                              dw_bf16_to_f32((uint16_t)(b.y & 0xFFFFu)),
                              dw_bf16_to_f32((uint16_t)(b.y >> 16)));
      }
      int64_t const tail = n4 << 2;
      for (int64_t i = tail + tid; i < n; i += stride)
        out[i] = dw_bf16_to_f32(in[i]);
      return;
    }
    for (int64_t i = tid; i < n; i += stride) out[i] = dw_bf16_to_f32(in[i]);
  } else {
    for (int64_t i = tid; i < n; i += stride) out[i] = dw_bf16_to_f64(in[i]);
  }
}

} /* namespace */

#define DW_DEFINE_BOUNDARY_KERNELS(SUF, T)                                     \
  __global__ void dw_bc_apply_axis_##SUF(DwBcLineParams P) {                   \
    bc_apply_axis_impl<T>(P);                                                  \
  }                                                                            \
  __global__ void dw_gather_reg_d2_##SUF(DwGatherRegParams P) {                \
    gather_reg_d2_impl<T>(P);                                                  \
  }                                                                            \
  __global__ void dw_gather_stag_##SUF(DwGatherStagParams P) {                 \
    gather_stag_impl<T>(P);                                                    \
  }                                                                            \
  __global__ void dw_scatter_add_##SUF(DwSurveyParams P) {                     \
    scatter_add_impl<T>(P);                                                    \
  }                                                                            \
  __global__ void dw_gather_##SUF(DwSurveyParams P) { gather_impl<T>(P); }     \
  __global__ void dw_negate_##SUF(DwUnaryParams P) { negate_impl<T>(P); }      \
  __global__ void dw_reduce_shots_##SUF(DwReduceShotsParams P) {               \
    reduce_shots_impl<T>(P);                                                   \
  }                                                                            \
  __global__ void dw_compress_##SUF(DwCompressParams P) {                      \
    compress_impl<T>(P);                                                       \
  }                                                                            \
  __global__ void dw_decompress_##SUF(DwCompressParams P) {                    \
    decompress_impl<T>(P);                                                     \
  }                                                                            \
  __global__ void dw_bf16_pack_##SUF(DwBf16Params P) { bf16_pack_impl<T>(P); } \
  __global__ void dw_bf16_unpack_##SUF(DwBf16Params P) {                       \
    bf16_unpack_impl<T>(P);                                                    \
  }

extern "C" {
#if !defined(DW_DTYPE) || DW_DTYPE == 0
DW_DEFINE_BOUNDARY_KERNELS(f32, float)
#endif
#if !defined(DW_DTYPE) || DW_DTYPE == 1
DW_DEFINE_BOUNDARY_KERNELS(f64, double)
#endif
}
