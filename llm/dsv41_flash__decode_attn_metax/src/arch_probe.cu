// Gate 0 arch probe: which fatbin does this device actually load?
// A device kernel writes __MACA_ARCH__ (the value for the *device* compile
// pass of the loaded image) to memory; the host prints it.
#include <cstdio>
#include <cuda_runtime.h>
#ifndef __MACA_ARCH__
#define __MACA_ARCH__ (-999)
#endif
__global__ void arch_probe_kernel(int* out) { *out = (int)__MACA_ARCH__; }
int main() {
  int* d = nullptr;
  if (cudaMalloc(&d, sizeof(int)) != cudaSuccess) { printf("malloc_fail\n"); return 1; }
  arch_probe_kernel<<<1, 1>>>(d);
  cudaError_t e = cudaDeviceSynchronize();
  int h = -1;
  cudaMemcpy(&h, d, sizeof(int), cudaMemcpyDeviceToHost);
  printf("RUNTIME_ARCH=%d err=%s\n", h, cudaGetErrorString(e));
  cudaFree(d);
  return 0;
}
