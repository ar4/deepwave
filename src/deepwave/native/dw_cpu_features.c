/* dw_cpu_features.c — Baseline-ISA CPU capability probe (never compiled with
 * AVX2).
 *
 * Exports ONLY dw_cpu_features() so libdeepwave_C.so exposes strictly the 6
 * versioned C ABI entry points declared in dw_abi.h.
 */
#include <stdint.h>
#include <string.h>

#include "dw_abi.h"
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <intrin.h>
#endif

static int dw_probe_cpu_support(const char* feature) {
#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || \
    defined(_M_IX86)
#if defined(__GNUC__) || defined(__clang__)
  if (feature == NULL) return -1;
  __builtin_cpu_init();
  if (strcmp(feature, "sse2") == 0)
    return __builtin_cpu_supports("sse2") ? 1 : 0;
  if (strcmp(feature, "avx") == 0) return __builtin_cpu_supports("avx") ? 1 : 0;
  if (strcmp(feature, "avx2") == 0)
    return __builtin_cpu_supports("avx2") ? 1 : 0;
  if (strcmp(feature, "avx512f") == 0)
    return __builtin_cpu_supports("avx512f") ? 1 : 0;
  return -1;
#elif defined(_MSC_VER)
  if (feature == NULL) return -1;
  int info[4];
  __cpuid(info, 0);
  int const max_leaf = info[0];
  if (max_leaf < 1) return -1;
  __cpuid(info, 1);
  int const sse2 = (info[3] & (1 << 26)) != 0;
  int const avx_cpu = (info[2] & (1 << 28)) != 0;
  int const osxsave = (info[2] & (1 << 27)) != 0;
  unsigned __int64 const xcr0 = osxsave ? _xgetbv(0) : 0;
  int const avx = avx_cpu && (xcr0 & 0x6) == 0x6;
  if (strcmp(feature, "sse2") == 0) return sse2;
  if (strcmp(feature, "avx") == 0) return avx;
  if (max_leaf < 7) {
    if (strcmp(feature, "avx2") == 0 || strcmp(feature, "avx512f") == 0)
      return 0;
    return -1;
  }
  __cpuidex(info, 7, 0);
  if (strcmp(feature, "avx2") == 0) return avx && (info[1] & (1 << 5)) != 0;
  if (strcmp(feature, "avx512f") == 0)
    return avx && (xcr0 & 0xe0) == 0xe0 && (info[1] & (1 << 16)) != 0;
  return -1;
#else
  (void)feature;
  return -1;
#endif
#else
  (void)feature;
  return -1;
#endif
}

DW_EXPORT uint32_t dw_cpu_features(void) {
  uint32_t bits = 0;
  if (dw_probe_cpu_support("sse2") == 1) bits |= DW_CPU_SSE2;
  if (dw_probe_cpu_support("avx") == 1) bits |= DW_CPU_AVX;
  if (dw_probe_cpu_support("avx2") == 1) bits |= DW_CPU_AVX2;
  if (dw_probe_cpu_support("avx512f") == 1) bits |= DW_CPU_AVX512F;
#ifdef DW_BASELINE_ISA
  if (strcmp(DW_BASELINE_ISA, "avx2") == 0) bits |= DW_CPU_BASELINE_AVX2;
#endif
#ifdef _OPENMP
  bits |= DW_CPU_OPENMP;
#endif
  return bits;
}
