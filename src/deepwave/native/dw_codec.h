/* dw_codec.h — Unified C11/C++17/CUDA IEEE-754 RNE BF16 and INT8 block codec.
 *
 * Single source of truth shared between CPU (dw_storage.c) and CUDA
 * (dw_boundary.cu) so CPU and GPU produce consistent rounding, subnormal
 * handling, overflow guards, and NaN preservation.
 */
#ifndef DW_CODEC_H
#define DW_CODEC_H

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#ifdef __CUDACC__
#define DW_CODEC_FN static __device__ __forceinline__
#else
#define DW_CODEC_FN static inline
#endif

/* --- IEEE-754 RNE bfloat16 pack/unpack (bit-identical across CPU & GPU) -- */

DW_CODEC_FN uint16_t dw_f32_to_bf16_rne(float v) {
#ifdef __CUDA_ARCH__
  uint32_t u = __float_as_uint(v);
#else
  uint32_t u = 0;
  memcpy(&u, &v, 4);
#endif
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x0040u);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return (uint16_t)(u >> 16);
}

DW_CODEC_FN float dw_bf16_to_f32(uint16_t b) {
  uint32_t const u = (uint32_t)b << 16;
#ifdef __CUDA_ARCH__
  return __uint_as_float(u);
#else
  float v = 0.0f;
  memcpy(&v, &u, 4);
  return v;
#endif
}

DW_CODEC_FN uint16_t dw_f64_to_bf16_rne(double v) {
#ifdef __CUDA_ARCH__
  uint64_t const u = (uint64_t)__double_as_longlong(v);
#else
  uint64_t u = 0;
  memcpy(&u, &v, 8);
#endif
  uint16_t const sign16 = (uint16_t)((u >> 48) & 0x8000u);
  int const exp64 = (int)((u >> 52) & 0x7FFu);
  uint64_t const frac64 = u & 0x000FFFFFFFFFFFFFULL;
  if (exp64 == 0x7FF) {
    if (frac64 != 0ULL) {
      return (uint16_t)(sign16 | 0x7FC0u |
                        (uint16_t)((frac64 >> 45) & 0x003Fu));
    }
    return (uint16_t)(sign16 | 0x7F80u);
  }
  int const exp_bf16 = exp64 - 896; /* 1023 - 127 */
  if (exp_bf16 >= 255) return (uint16_t)(sign16 | 0x7F80u);
  if (exp_bf16 >= 1) {
    uint64_t const m7 = frac64 >> 45;
    uint64_t const rem = frac64 & ((1ULL << 45) - 1ULL);
    uint64_t const half = 1ULL << 44;
    uint16_t mag = (uint16_t)(((unsigned)exp_bf16 << 7) | (unsigned)m7);
    if (rem > half || (rem == half && (m7 & 1ULL))) mag += 1u;
    return (uint16_t)(sign16 | mag);
  }
  if (exp64 < 889) return sign16; /* |v| < 2^-134 underflows to +/-0 */
  uint64_t const sig = (1ULL << 52) | frac64;
  unsigned const sh = (unsigned)(942 - exp64); /* 46..53 */
  uint64_t const q = sig >> sh;
  uint64_t const rem = sig & ((1ULL << sh) - 1ULL);
  uint64_t const half = 1ULL << (sh - 1u);
  uint16_t mag = (uint16_t)q;
  if (rem > half || (rem == half && (q & 1ULL))) mag += 1u;
  return (uint16_t)(sign16 | mag);
}

DW_CODEC_FN double dw_bf16_to_f64(uint16_t b) {
  uint64_t const sign = ((uint64_t)b >> 15) << 63;
  unsigned const exp = ((unsigned)b >> 7) & 0xFFu;
  unsigned const mant = (unsigned)b & 0x7Fu;
  if (exp == 0xFFu) {
    uint64_t const u = sign | (0x7FFULL << 52) | ((uint64_t)mant << 45);
#ifdef __CUDA_ARCH__
    return __longlong_as_double((long long)u);
#else
    double v = 0.0;
    memcpy(&v, &u, 8);
    return v;
#endif
  }
  if (exp == 0u) {
    if (mant == 0u) {
#ifdef __CUDA_ARCH__
      return __longlong_as_double((long long)sign);
#else
      double v = 0.0;
      memcpy(&v, &sign, 8);
      return v;
#endif
    }
    double const mag = (double)mant * 0x1p-133;
    return sign ? -mag : mag;
  }
  uint64_t const u =
      sign | ((uint64_t)(exp + 896u) << 52) | ((uint64_t)mant << 45);
#ifdef __CUDA_ARCH__
  return __longlong_as_double((long long)u);
#else
  double v = 0.0;
  memcpy(&v, &u, 8);
  return v;
#endif
}

/* --- 8-bit block quantization scalar encode / decode --------------------- */
#define DW_INT8_TINY_F32 1.0e-35f
#define DW_INT8_TINY_F64 1.0e-305
#define DW_INT8_HUGE_F32 (FLT_MAX * 0.125f)
#define DW_INT8_HUGE_F64 (DBL_MAX * 0.125)

DW_CODEC_FN uint8_t dw_int8_encode_f32(float val, float max_abs) {
  if (!isfinite(val)) return (uint8_t)0;
  if (max_abs <= 0.0f) return (uint8_t)128;
  long long qi = 0;
  if (max_abs > DW_INT8_TINY_F32) {
    float const scaled = val * (127.0f / max_abs);
#ifdef __CUDA_ARCH__
    qi = (long long)__float2int_rn(scaled);
#else
    qi = llrint((double)scaled);
#endif
  } else {
    qi = llrint(((double)val / (double)max_abs) * 127.0);
  }
  if (qi > 127) qi = 127;
  if (qi < -127) qi = -127;
  return (uint8_t)((int)qi + 128);
}

DW_CODEC_FN uint8_t dw_int8_encode_f64(double val, double max_abs) {
  if (!isfinite(val)) return (uint8_t)0;
  if (max_abs <= 0.0) return (uint8_t)128;
  long long qi = 0;
  if (max_abs <= DW_INT8_TINY_F64) {
    qi = llrint(((val * 0x1p64) / (max_abs * 0x1p64)) * 127.0);
  } else {
    qi = llrint((val / max_abs) * 127.0);
  }
  if (qi > 127) qi = 127;
  if (qi < -127) qi = -127;
  return (uint8_t)((int)qi + 128);
}

DW_CODEC_FN float dw_int8_decode_f32(uint8_t code, float max_abs) {
  if (code == 0) {
#ifdef __CUDA_ARCH__
    return __int_as_float(0x7fc00000);
#else
    return (float)NAN;
#endif
  }
  int const q = (int)code - 128;
  if (max_abs > DW_INT8_HUGE_F32) {
    return (float)(((double)q / 127.0) * (double)max_abs);
  }
  if (max_abs > DW_INT8_TINY_F32) {
    return (float)q * (max_abs / 127.0f);
  }
  return (float)(((double)q * (double)max_abs) * (1.0 / 127.0));
}

DW_CODEC_FN double dw_int8_decode_f64(uint8_t code, double max_abs) {
  if (code == 0) {
#ifdef __CUDA_ARCH__
    return __longlong_as_double(0x7ff8000000000000ULL);
#else
    return (double)NAN;
#endif
  }
  int const q = (int)code - 128;
  if (max_abs > DW_INT8_HUGE_F64) {
    return ((double)q / 127.0) * max_abs;
  }
  if (max_abs > 0.0 && max_abs <= DW_INT8_TINY_F64) {
    return (((double)q * (max_abs * 0x1p64)) / 127.0) * 0x1p-64;
  }
  return (double)q * (max_abs / 127.0);
}

#ifdef __cplusplus
template <typename T>
DW_CODEC_FN uint8_t dw_int8_encode(T val, T max_abs) {
  if constexpr (sizeof(T) == 4)
    return dw_int8_encode_f32(val, max_abs);
  else
    return dw_int8_encode_f64(val, max_abs);
}

template <typename T>
DW_CODEC_FN T dw_int8_decode(uint8_t code, T max_abs) {
  if constexpr (sizeof(T) == 4)
    return dw_int8_decode_f32(code, max_abs);
  else
    return dw_int8_decode_f64(code, max_abs);
}
#endif

#endif /* DW_CODEC_H */
