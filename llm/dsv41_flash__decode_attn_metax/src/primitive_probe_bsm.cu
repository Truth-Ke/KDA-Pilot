// Gate 0: is the MACA b128 global->shared builtin (LDGBSM) available on
// xcore1004? Call form from McFlashInfer cp_async.cuh:207.
#include <cstdio>
#include <cuda_runtime.h>
#include <cstdint>

__global__ void bsm_probe(const int* in, int* out) {
  extern __shared__ __align__(16) int smem[];
  typedef __NATIVE_VECTOR__(4, int) VecType;
  VecType* dst_ptr = (VecType*)smem;
  const VecType* src_ptr = (const VecType*)in;
  __builtin_mxc_ldg_b128_bsm(dst_ptr, src_ptr, 0, -1, true, true, false, true);
  __syncthreads();
  out[0] = smem[0];
  out[1] = smem[1];
  out[2] = smem[2];
  out[3] = smem[3];
}

int main() {
  int hin[4] = {11, 22, 33, 44};
  int hout[4] = {0, 0, 0, 0};
  int* din = nullptr;
  int* dout = nullptr;
  cudaMalloc(&din, sizeof(hin));
  cudaMalloc(&dout, sizeof(hout));
  cudaMemcpy(din, hin, sizeof(hin), cudaMemcpyHostToDevice);
  bsm_probe<<<1, 32, 64>>>(din, dout);
  cudaError_t e = cudaDeviceSynchronize();
  cudaMemcpy(hout, dout, sizeof(hout), cudaMemcpyDeviceToHost);
  printf("BSM_OK err=%s out=%d,%d,%d,%d\n", cudaGetErrorString(e),
         hout[0], hout[1], hout[2], hout[3]);
  cudaFree(din);
  cudaFree(dout);
  return 0;
}
