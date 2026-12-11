#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>
extern "C" __global__ void probe_round2_kernel(const float* prod, int N,
    int8_t* q_manual, int8_t* q_floorceil) {
  int row = blockIdx.x;
  for (int i = threadIdx.x; i < N; i += blockDim.x) {
    float v = prod[(int64_t)row * N + i];
    int m = (int)(v >= 0.0f ? (v + 0.5f) : (v - 0.5f));
    int f = (int)(v >= 0.0f ? floorf(v + 0.5f) : ceilf(v - 0.5f));
    m = max(-127, min(127, m)); f = max(-127, min(127, f));
    int64_t o = (int64_t)row * N + i;
    q_manual[o] = (int8_t)m; q_floorceil[o] = (int8_t)f;
  }
}
extern "C" void probe_round2_launch(const float* prod, int M, int N,
    int8_t* a, int8_t* b, void* stream_handle) {
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_handle);
  probe_round2_kernel<<<M, 512, 0, s>>>(prod, N, a, b);
}
