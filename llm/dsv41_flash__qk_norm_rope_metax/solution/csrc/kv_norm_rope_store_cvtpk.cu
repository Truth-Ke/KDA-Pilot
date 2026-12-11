// Dev probe variant of the fused KV chain: identical to
// csrc/kv_norm_rope_store.cu except that the fp32->bf16 conversions use the
// MACA packed builtin __builtin_mxc_cvt_pk_f32tobf16 (two values per call)
// instead of the scalar round-to-nearest-even bit ops.
//
// Not part of the candidate build (scripts/build.sh does not hash this file);
// used by scripts/probe_cvt_pk.py to test the special-pattern C6 from
// data/special_patterns_brief.md before touching the pinned kernel.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <type_traits>

namespace {

constexpr int kHeadDim = 512;
constexpr int kRopeDim = 64;

typedef __NATIVE_VECTOR__(2, uint16_t) bf16x2_t;

__device__ __forceinline__ float bf16_to_f32(unsigned short u) {
  unsigned int bits = (unsigned int)u << 16;
  return __uint_as_float(bits);
}

__device__ __forceinline__ unsigned short f32_to_bf16(float f) {
  unsigned int bits = __float_as_uint(f);
  unsigned int lsb = (bits >> 16) & 1u;
  bits += 0x7FFFu + lsb;  // round-to-nearest-even
  return (unsigned short)(bits >> 16);
}

union Bf16x8 {
  uint4 u;
  unsigned short h[8];
  bf16x2_t p[4];
};

template <int WARPS>
__global__ void kv_norm_rope_store_cvtpk_kernel(
    const unsigned short* __restrict__ kv,
    const unsigned short* __restrict__ weight,
    float eps,
    const float* __restrict__ cos_sin,
    const int64_t* __restrict__ positions,
    unsigned short* __restrict__ cache,
    const int64_t* __restrict__ loc,
    int M,
    long long kv_stride,
    long long cs_stride,
    long long numel,
    int page_size,
    int write_back) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int row = blockIdx.x * WARPS + warp;
  if (row >= M) return;

  const int64_t pos = positions[row];
  const int64_t l = loc[row];

  union Bf16x8 x0, x1, w0, w1, y0, y1;
  const int64_t base = (int64_t)row * kv_stride;
  x0.u = *reinterpret_cast<const uint4*>(kv + base + 8 * lane);
  x1.u = *reinterpret_cast<const uint4*>(kv + base + 256 + 8 * lane);
  w0.u = *reinterpret_cast<const uint4*>(weight + 8 * lane);
  w1.u = *reinterpret_cast<const uint4*>(weight + 256 + 8 * lane);

  float f0[8], f1[8];
  float ss = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    f0[i] = bf16_to_f32(x0.h[i]);
    f1[i] = bf16_to_f32(x1.h[i]);
    ss += f0[i] * f0[i];
    ss += f1[i] * f1[i];
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    ss += __shfl_xor_sync(0xffffffffffffffffull, ss, off);
  }
  const float inv = rsqrtf(ss / (float)kHeadDim + eps);

  // Packed fp32->bf16: one builtin call per pair (low half = first element).
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    y0.p[i] = __builtin_mxc_cvt_pk_f32tobf16(
        {(f0[2 * i] * inv) * bf16_to_f32(w0.h[2 * i]),
         (f0[2 * i + 1] * inv) * bf16_to_f32(w0.h[2 * i + 1])});
    y1.p[i] = __builtin_mxc_cvt_pk_f32tobf16(
        {(f1[2 * i] * inv) * bf16_to_f32(w1.h[2 * i]),
         (f1[2 * i + 1] * inv) * bf16_to_f32(w1.h[2 * i + 1])});
  }

  if (lane >= 24) {
    const float* cs = cos_sin + pos * cs_stride + 8 * (lane - 24);
    float c[4], s[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      c[i] = cs[2 * i];
      s[i] = cs[2 * i + 1];
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float a = bf16_to_f32(y1.h[2 * i]);
      const float b = bf16_to_f32(y1.h[2 * i + 1]);
      y1.p[i] = __builtin_mxc_cvt_pk_f32tobf16(
          {a * c[i] - b * s[i], a * s[i] + b * c[i]});
    }
  }

  if (write_back) {
    unsigned short* src = const_cast<unsigned short*>(kv) + base;
    *reinterpret_cast<uint4*>(src + 8 * lane) = y0.u;
    *reinterpret_cast<uint4*>(src + 256 + 8 * lane) = y1.u;
  }

  if (l < 0) return;

  const int64_t page = l / page_size;
  const int64_t off = (l % page_size) * kHeadDim;
  unsigned short* dst = cache + page * numel + off;
  *reinterpret_cast<uint4*>(dst + 8 * lane) = y0.u;
  *reinterpret_cast<uint4*>(dst + 256 + 8 * lane) = y1.u;
}

}  // namespace

int64_t kv_norm_rope_store_cvtpk_cxx(torch::Tensor kv, torch::Tensor weight,
                                     double eps, torch::Tensor cos_sin,
                                     torch::Tensor positions, torch::Tensor cache,
                                     torch::Tensor loc, int64_t page_size,
                                     bool write_back, int64_t warps) {
  TORCH_CHECK(kv.is_cuda() && kv.scalar_type() == torch::kBFloat16,
              "kv must be CUDA bf16");
  TORCH_CHECK(kv.stride(-1) == 1, "kv last dim must be contiguous");
  TORCH_CHECK(weight.numel() == kHeadDim, "weight must be 512");
  TORCH_CHECK(cos_sin.scalar_type() == torch::kFloat32 &&
                  cos_sin.size(-1) == kRopeDim,
              "cos_sin must be fp32 [*, 64]");
  TORCH_CHECK(positions.scalar_type() == torch::kInt64 &&
                  loc.scalar_type() == torch::kInt64,
              "positions/loc must be int64");
  const int M = (int)kv.size(0);
  if (M == 0) return 0;
  auto stream = at::cuda::getCurrentCUDAStream();
  const auto* kp = reinterpret_cast<const unsigned short*>(kv.data_ptr());
  const auto* wp = reinterpret_cast<const unsigned short*>(weight.data_ptr());
  auto* cp = reinterpret_cast<unsigned short*>(cache.data_ptr());
  const auto* pp = positions.data_ptr<int64_t>();
  const auto* lp = loc.data_ptr<int64_t>();
  const auto* cs = cos_sin.data_ptr<float>();
  const auto launch = [&](auto tag) {
    constexpr int W = decltype(tag)::value;
    const int blocks = (M + W - 1) / W;
    kv_norm_rope_store_cvtpk_kernel<W><<<blocks, 32 * W, 0, stream>>>(
        kp, wp, (float)eps, cs, pp, cp, lp, M, kv.stride(0),
        cos_sin.stride(0), cache.size(1), (int)page_size, (int)write_back);
  };
  switch (warps) {
    case 2: launch(std::integral_constant<int, 2>{}); break;
    case 8: launch(std::integral_constant<int, 8>{}); break;
    case 16: launch(std::integral_constant<int, 16>{}); break;
    default: launch(std::integral_constant<int, 4>{}); break;
  }
  return M;
}
