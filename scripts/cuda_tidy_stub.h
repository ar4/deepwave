/* Minimal CUDA device/runtime stub header for portable clang-tidy analysis of
 * src/deepwave/native/*.cu without requiring a multi-GB CUDA Toolkit install.
 *
 * Used only with Clang CUDA mode (`-x cuda -nocudainc -nocudalib -include ...`)
 * inside scripts/run_clang_tidy.py; never included by NVCC or production
 * builds.
 */
#ifndef DW_CUDA_TIDY_STUB_H
#define DW_CUDA_TIDY_STUB_H

#ifndef __CUDACC__
#define __CUDACC__
#endif

#include <stddef.h>
#include <stdint.h>

#define __global__ __attribute__((global))
#define __device__ __attribute__((device))
#define __host__ __attribute__((host))
#define __shared__ __attribute__((shared))
#define __constant__ __attribute__((constant))
#define __forceinline__ inline __attribute__((always_inline))
#define __launch_bounds__(...) __attribute__((launch_bounds(__VA_ARGS__)))

struct dim3 {
  unsigned x, y, z;
};

struct uint3 {
  unsigned x, y, z;
};

struct float4 {
  float x, y, z, w;
};

struct uint2 {
  unsigned x, y;
};

extern const __device__ struct uint3 threadIdx;
extern const __device__ struct uint3 blockIdx;
extern const __device__ struct dim3 blockDim;
extern const __device__ struct dim3 gridDim;

__device__ __forceinline__ struct float4 make_float4(float x, float y, float z,
                                                     float w) {
  return float4{x, y, z, w};
}

__device__ __forceinline__ struct uint2 make_uint2(unsigned x, unsigned y) {
  return uint2{x, y};
}

__device__ void __syncthreads(void);
__device__ unsigned __activemask(void);
__device__ float __shfl_down_sync(unsigned mask, float val, unsigned delta,
                                  int width = 32);
__device__ double __shfl_down_sync(unsigned mask, double val, unsigned delta,
                                   int width = 32);
__device__ float __shfl_xor_sync(unsigned mask, float val, int lane_mask,
                                 int width = 32);
__device__ double __shfl_xor_sync(unsigned mask, double val, int lane_mask,
                                  int width = 32);
__device__ float atomicAdd(float* address, float val);
__device__ double atomicAdd(double* address, double val);
__device__ unsigned long long atomicCAS(unsigned long long* address,
                                        unsigned long long compare,
                                        unsigned long long val);
__device__ unsigned __float_as_uint(float x);
__device__ float __uint_as_float(unsigned x);
__device__ float __int_as_float(int x);
__device__ long long __double_as_longlong(double x);
__device__ double __longlong_as_double(long long x);
__device__ int __float2int_rn(float x);
__device__ float fabsf(float x);
__device__ double fabs(double x);
__device__ float fmaxf(float x, float y);
__device__ double fmax(double x, double y);
__device__ long long llrint(double x);
__device__ int isfinite(float x);
__device__ int isfinite(double x);
__device__ void* memcpy(void* dst, const void* src, size_t n);
__device__ void* memset(void* dst, int c, size_t n);

#endif /* DW_CUDA_TIDY_STUB_H */
