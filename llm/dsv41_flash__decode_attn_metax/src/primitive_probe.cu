// Gate 0 primitive probe for McFlashInfer hardware patterns on this C550.
// Call forms copied from McFlashInfer include/flashinfer/cp_async.cuh:207
// (__builtin_mxc_ldg_b128_bsm) and permuted_smem.cuh:279
// (__builtin_mxc_load_shared_trans_4x16_i64). Smoke only: checks that the
// builtins compile and execute on the device's arch. Not a correctness test
// of the transposed layout.
#include <cstdio>
#include <cuda_runtime.h>
#include <cstdint>

__global__ void primitive_probe(const int* in, int* out) {
  extern __shared__ __align__(16) int smem[];
  typedef __NATIVE_VECTOR__(4, int) VecType;
  VecType* dst_ptr = (VecType*)smem;
  const VecType* src_ptr = (const VecType*)in;
  __builtin_mxc_ldg_b128_bsm(dst_ptr, src_ptr, 0, -1, true, true, false, true);
  __syncthreads();
  uint64_t frag = 0;
  frag = __builtin_mxc_load_shared_trans_4x16_i64((int64_t*)smem);
  *(uint64_t*)out = frag;
}

int main() {
  int hin[4] = {1, 2, 3, 4};
  int* din = nullptr;
  int* dout = nullptr;
  uint64_t hout = 0;
  cudaMalloc(&din, sizeof(hin));
  cudaMalloc(&dout, sizeof(uint64_t));
  cudaMemcpy(din, hin, sizeof(hin), cudaMemcpyHostToDevice);
  primitive_probe<<<1, 32, 64>>>(din, (int*)dout);
  cudaError_t e = cudaDeviceSynchronize();
  cudaMemcpy(&hout, dout, sizeof(hout), cudaMemcpyDeviceToHost);
  printf("PRIMITIVE_OK err=%s out=0x%016llx\n", cudaGetErrorString(e),
         (unsigned long long)hout);
  cudaFree(din);
  cudaFree(dout);
  return 0;
}
