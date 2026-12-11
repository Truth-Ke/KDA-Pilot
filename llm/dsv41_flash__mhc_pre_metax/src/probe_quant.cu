#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>

extern "C" __global__ void probe_mul_kernel(
    const __nv_bfloat16* rows, int N, float* mul_rn, float* mul_rcpf,
    float* mul_div, float* scale_rn, float* scale_div) {
  int row = blockIdx.x;
  const __nv_bfloat16* p = rows + (int64_t)row * N;
  float amax = 0.f;
  for (int i = threadIdx.x; i < N; i += blockDim.x) amax = fmaxf(amax, fabsf(__bfloat162float(p[i])));
  __shared__ float sm[256];
  sm[threadIdx.x] = amax;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) { if (threadIdx.x < s) sm[threadIdx.x] = fmaxf(sm[threadIdx.x], sm[threadIdx.x + s]); __syncthreads(); }
  if (threadIdx.x == 0) {
    float a = fmaxf(sm[0], 1e-10f);
    mul_rn[row] = __fdiv_rn(127.0f, a);
    mul_rcpf[row] = 127.0f * __builtin_mxc_rcpf(a);
    mul_div[row] = 127.0f / a;
    scale_rn[row] = __fdiv_rn(a, 127.0f);
    scale_div[row] = a / 127.0f;
  }
}
extern "C" void probe_mul_launch(const void* rows, int M, int N, float* mr, float* mc, float* md, float* sr, float* sd, void* stream_handle) {
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_handle);
  probe_mul_kernel<<<M, 256, 0, s>>>(reinterpret_cast<const __nv_bfloat16*>(rows), N, mr, mc, md, sr, sd);
}
