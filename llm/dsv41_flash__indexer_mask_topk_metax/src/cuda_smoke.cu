#include <cuda_runtime.h>

extern "C" __global__ void fill_kernel(float *out, long long n) {
  long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = -1.0f;
}

extern "C" int smoke_fill(float *out, long long n, void *stream) {
  int blocks = (int)((n + 255) / 256);
  fill_kernel<<<blocks, 256, 0, (cudaStream_t)stream>>>(out, n);
  return (int)cudaGetLastError();
}
