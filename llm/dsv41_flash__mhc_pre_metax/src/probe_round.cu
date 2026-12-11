#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>
extern "C" __global__ void probe_round_kernel(const float* prod, int N,
    int8_t* q_rn, int8_t* q_rf, int8_t* q_ni, int8_t* q_ri) {
  int row = blockIdx.x;
  for (int i = threadIdx.x; i < N; i += blockDim.x) {
    float v = prod[(int64_t)row * N + i];
    int a = __float2int_rn(v);
    int b = (int)roundf(v);
    int c = (int)nearbyintf(v);
    int d = (int)rintf(v);
    a = max(-127, min(127, a)); b = max(-127, min(127, b));
    c = max(-127, min(127, c)); d = max(-127, min(127, d));
    int64_t o = (int64_t)row * N + i;
    q_rn[o] = (int8_t)a; q_rf[o] = (int8_t)b; q_ni[o] = (int8_t)c; q_ri[o] = (int8_t)d;
  }
}
extern "C" void probe_round_launch(const float* prod, int M, int N,
    int8_t* a, int8_t* b, int8_t* c, int8_t* d, void* stream_handle) {
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_handle);
  probe_round_kernel<<<M, 512, 0, s>>>(prod, N, a, b, c, d);
}
