#include <cuda_runtime.h>

extern "C" __global__ void probe_kernel(float* out, float v) {
  if (threadIdx.x == 0 && blockIdx.x == 0) out[0] = v + 1.0f;
}

extern "C" void probe_launch(float* out, float v, void* stream_handle) {
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_handle);
  probe_kernel<<<1, 32, 0, s>>>(out, v);
}
