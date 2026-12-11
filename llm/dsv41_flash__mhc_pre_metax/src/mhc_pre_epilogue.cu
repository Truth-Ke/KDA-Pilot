// Bitwise INT8 epilogue for the deployed V4.1 mHC pre path (C550, hidden=5120).
//
// Arithmetic contract: reproduces the deployed mcoplib
//   mhc_pre_big_fuse_ext_kernel<1024, 1, 5120, true, true, 0, true, false,
//                               -1, false, false, false, 0>
// for the delayed-pre contract (SavePreMix=true, pre_mix_in/out supplied):
// control-warp split reductions and Sinkhorn order, residual-warp collapse with
// the serial 4-stream FMA chain, BF16 round before the RMS square sum, the
// 64-lane shfl_xor reduction tree and the BF16 norm write.  The epilogue then
// adds the W4A8 INT8 quant of the BF16 norm row with the *deployed separate*
// per_token_quant_int8 arithmetic (BF16-rounded absmax, absmax/127, 127/absmax
// multiply, round-to-nearest-even, clamp to [-127,127]) so the fused output is
// bitwise equal to mhc_pre(none) + per_token_quant_int8.
//
// pack_int8 follows mcoplib per_token_quant_int8_pack: scale = absmax *
// 0.0078740157f, multiplier = 127.0f * __builtin_mxc_rcpf(absmax), RN-even
// round, clamp; the packed row is 5120 int8 bytes + fp32 scale + zero padding
// (5632-byte rows), matching PACKED_INT8_ROW_ELEMENTS=2816 bf16 elements.
//
// Provenance: this is a task-workspace kernel (not a vendor-binary patch),
// derived from the deployed kernel's arithmetic so the fused output can be
// checked bitwise against the deployed path.

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int kHidden = 5120;
constexpr int kHiddenBlock = 1024;
constexpr int kLanes = 64;
constexpr int kChunks = kHiddenBlock / (kLanes * 8);  // 2
constexpr int kBlocks = kHidden / kHiddenBlock;       // 5
constexpr int kCollapsedOffset = 128;
constexpr int kRmsNumel = 4 * kHidden;                // 20480
constexpr int kPackedRowBytes = ((kHidden + 4 + 511) / 512) * 512;  // 5632
constexpr int kQuantChunks = kBlocks * kChunks;       // 10

using bf16 = __nv_bfloat16;
using bf162 = __nv_bfloat162;

__device__ __forceinline__ float row_max4(float v) {
  v = fmaxf(v, __shfl_xor_sync((unsigned long long)-1, v, 2));
  return fmaxf(v, __shfl_xor_sync((unsigned long long)-1, v, 1));
}
__device__ __forceinline__ float row_sum4(float v) {
  v += __shfl_xor_sync((unsigned long long)-1, v, 2);
  return v + __shfl_xor_sync((unsigned long long)-1, v, 1);
}
__device__ __forceinline__ float col_sum4(float v) {
  v += __shfl_xor_sync((unsigned long long)-1, v, 8);
  return v + __shfl_xor_sync((unsigned long long)-1, v, 4);
}

// One program per token; 128 threads (64 control + 64 residual).
// kHasCollapsed selects the fused post+collapse input (reads the pre-collapsed
// H row) or the deployed separate path (reads the 4H residual and collapses).
// Two instantiations keep the separate path's code identical to the validated
// non-fused kernel (no branch/register-allocation regression).
template <bool kHasCollapsed>
__global__ void __launch_bounds__(128) mhc_pre_epilogue_kernel(
    float* __restrict__ post_mix,          // [M, 4]
    float* __restrict__ comb_mix,          // [M, 16]
    bf16* __restrict__ rows,               // [M, kHidden] (BF16 norm output)
    int8_t* __restrict__ xq,               // [M, kHidden] or nullptr
    float* __restrict__ qscale,            // [M] or nullptr
    int8_t* __restrict__ packed,           // [M, kPackedRowBytes] or nullptr
    float* __restrict__ pre_mix_out,       // [M, 4] or nullptr
    const float* __restrict__ part_mix,    // [n_splits, M, 24]
    const float* __restrict__ part_sq,     // [n_splits, M]
    const float* __restrict__ hc_scale,    // [3]
    const float* __restrict__ hc_base,     // [24]
    const bf16* __restrict__ residual,     // [M, 4, kHidden]
    const bf16* __restrict__ collapsed_in, // [M, kHidden] or nullptr
    const float* __restrict__ pre_mix_in,  // [M, 4] or nullptr
    const bf16* __restrict__ norm_weight,  // [kHidden]
    int num_tokens, int n_splits, float rms_eps, float hc_pre_eps,
    float hc_sinkhorn_eps, float hc_post_mult_value, float norm_eps,
    int quant_mode)  // 0 none, 1 int8, 2 pack_int8
{
  extern __shared__ __align__(1024) unsigned char buf[];
  float* sh_rms = reinterpret_cast<float*>(buf);
  float* sh_mix = sh_rms + 8;
  bf16* sh_collapsed = reinterpret_cast<bf16*>(buf + kCollapsedOffset);

  const int tid = threadIdx.x;
  const int token = blockIdx.x;

  // ---- Stage 1: split-K reductions (identical order to the deployed kernel).
  if (tid < 8) {
    float partial = 0.0f;
    for (int s = tid; s < n_splits; s += 8) {
      partial += part_sq[static_cast<int64_t>(s) * num_tokens + token];
    }
    sh_rms[tid] = partial;
  }
  if (tid < 24) {
    float mix_partial = 0.0f;
    const float* mix_base =
        part_mix + static_cast<int64_t>(token) * 24 + tid;
    const int64_t split_stride = static_cast<int64_t>(num_tokens) * 24;
    for (int s = 0; s < n_splits; ++s) {
      mix_partial += mix_base[static_cast<int64_t>(s) * split_stride];
    }
    sh_mix[tid] = mix_partial;
  }
  __syncthreads();
  if (tid == 0) {
    float total = 0.0f;
#pragma unroll
    for (int lane = 0; lane < 8; ++lane) total += sh_rms[lane];
    sh_rms[0] = rsqrtf(total / static_cast<float>(kRmsNumel) + rms_eps);
  }
  __syncthreads();
  const float rms = sh_rms[0];

  if (tid < 64) {
    // ---- Control warp: post mix, next pre mix, Sinkhorn comb.
    if (tid < 4) {
      post_mix[static_cast<int64_t>(token) * 4 + tid] =
          (1.0f / (1.0f + expf(-(((sh_mix[tid + 4] * rms) * hc_scale[1]) +
                                 hc_base[tid + 4])))) *
          hc_post_mult_value;
      if (pre_mix_out != nullptr) {
        pre_mix_out[static_cast<int64_t>(token) * 4 + tid] =
            (1.0f / (1.0f + expf(-(((sh_mix[tid] * rms) * hc_scale[0]) +
                                   hc_base[tid])))) +
            hc_pre_eps;
      }
    }
    float cm = ((sh_mix[(tid & 15) + 8] * rms) * hc_scale[2]) +
               hc_base[(tid & 15) + 8];
    float row_max = -INFINITY;
    row_max = fmaxf(row_max, cm);
    row_max = row_max4(row_max);
    cm = expf(cm - row_max);
    float row_sum = row_sum4(cm);
    cm = cm / row_sum + hc_sinkhorn_eps;
    float col_sum = col_sum4(cm);
    cm = cm / (col_sum + hc_sinkhorn_eps);
#pragma unroll 19
    for (int step = 0; step < 19; ++step) {
      row_sum = row_sum4(cm);
      cm = cm / (row_sum + hc_sinkhorn_eps);
      col_sum = col_sum4(cm);
      cm = cm / (col_sum + hc_sinkhorn_eps);
    }
    if ((tid >> 4) == 0) {
      comb_mix[static_cast<int64_t>(token) * 16 + (tid & 15)] = cm;
    }
  } else {
    // ---- Residual warp: collapse, BF16 round, RMS square sum, norm write.
    const int lane = tid - 64;
    float active_pre[4];
    if (pre_mix_in != nullptr) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        active_pre[j] = pre_mix_in[static_cast<int64_t>(token) * 4 + j];
      }
    } else {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        active_pre[j] =
            (1.0f / (1.0f + expf(-(((sh_mix[j] * rms) * hc_scale[0]) +
                                   hc_base[j])))) +
            hc_pre_eps;
      }
    }
    float sumsq = 0.0f;
    uint4 row_packed[kQuantChunks];

    if constexpr (kHasCollapsed) {
      // Pre-collapsed input: the post+collapse kernel already wrote the
      // BF16-rounded 4-term collapse. Read it, accumulate the same per-lane
      // sumsq order, and stage it for the norm/quant second pass.
#pragma unroll
      for (int b = 0; b < kBlocks; ++b) {
#pragma unroll
        for (int ch = 0; ch < kChunks; ++ch) {
          const int hidden0 =
              b * kHiddenBlock + ch * (kLanes * 8) + lane * 8;
          const uint4 packed_collapsed = *reinterpret_cast<const uint4*>(
              collapsed_in + static_cast<int64_t>(token) * kHidden + hidden0);
          const bf162* vals =
              reinterpret_cast<const bf162*>(&packed_collapsed);
#pragma unroll
          for (int p = 0; p < 4; ++p) {
            const float2 rounded = __bfloat1622float2(vals[p]);
            sumsq += rounded.x * rounded.x + rounded.y * rounded.y;
          }
          *reinterpret_cast<uint4*>(sh_collapsed + hidden0) = packed_collapsed;
        }
      }
    } else {
#pragma unroll
    for (int b = 0; b < kBlocks; ++b) {
#pragma unroll
      for (int ch = 0; ch < kChunks; ++ch) {
        const int hidden0 = b * kHiddenBlock + ch * (kLanes * 8) + lane * 8;
        const int64_t residual_offset =
            static_cast<int64_t>(token) * (4 * kHidden) + hidden0;
        float acc[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[e] = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint4 packed_res = *reinterpret_cast<const uint4*>(
              residual + residual_offset + static_cast<int64_t>(j) * kHidden);
          const bf162* values =
              reinterpret_cast<const bf162*>(&packed_res);
#pragma unroll
          for (int p = 0; p < 4; ++p) {
            const float2 v = __bfloat1622float2(values[p]);
            acc[2 * p] += active_pre[j] * v.x;
            acc[2 * p + 1] += active_pre[j] * v.y;
          }
        }
        uint4 packed_out;
        bf162* values_out = reinterpret_cast<bf162*>(&packed_out);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          values_out[p] =
              __float22bfloat162_rn(make_float2(acc[2 * p], acc[2 * p + 1]));
        }
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          const float2 rounded = __bfloat1622float2(values_out[p]);
          sumsq += rounded.x * rounded.x + rounded.y * rounded.y;
        }
        *reinterpret_cast<uint4*>(sh_collapsed + hidden0) = packed_out;
      }
    }
    }

#pragma unroll
    for (int off = 32; off > 0; off >>= 1) {
      sumsq += __shfl_xor_sync((unsigned long long)-1, sumsq, off);
    }
    const float inv_rms = rsqrtf(sumsq / static_cast<float>(kHidden) + norm_eps);

    float amax = 0.0f;
    int idx = 0;
#pragma unroll
    for (int b = 0; b < kBlocks; ++b) {
#pragma unroll
      for (int ch = 0; ch < kChunks; ++ch) {
        const int hidden0 = b * kHiddenBlock + ch * (kLanes * 8) + lane * 8;
        const uint4 packed_collapsed =
            *reinterpret_cast<const uint4*>(sh_collapsed + hidden0);
        const uint4 packed_weight =
            *reinterpret_cast<const uint4*>(norm_weight + hidden0);
        const bf162* collapsed_values =
            reinterpret_cast<const bf162*>(&packed_collapsed);
        const bf162* weight_values =
            reinterpret_cast<const bf162*>(&packed_weight);
        uint4 packed_norm;
        bf162* norm_values = reinterpret_cast<bf162*>(&packed_norm);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          const float2 collapsed = __bfloat1622float2(collapsed_values[p]);
          const float2 weight = __bfloat1622float2(weight_values[p]);
          norm_values[p] = __float22bfloat162_rn(
              make_float2(collapsed.x * inv_rms * weight.x,
                          collapsed.y * inv_rms * weight.y));
        }
        *reinterpret_cast<uint4*>(
            rows + static_cast<int64_t>(token) * kHidden + hidden0) =
            packed_norm;
        row_packed[idx++] = packed_norm;
        if (quant_mode != 0) {
          const bf162* norm_f = reinterpret_cast<const bf162*>(&packed_norm);
#pragma unroll
          for (int p = 0; p < 4; ++p) {
            const float2 v = __bfloat1622float2(norm_f[p]);
            amax = fmaxf(amax, fabsf(v.x));
            amax = fmaxf(amax, fabsf(v.y));
          }
        }
      }
    }

    if (quant_mode != 0) {
#pragma unroll
      for (int off = 32; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync((unsigned long long)-1, amax, off));
      }
      if (quant_mode == 1) {
        // Deployed separate per_token_quant_int8 arithmetic.
        const float amax_f = fmaxf(amax, 1e-10f);
        // Exact IEEE RN divisions; a plain constant/value expression may be
        // rewritten into a reciprocal approximation by the compiler, which
        // flips ~0.1% of the INT8 values by 1 LSB versus the Triton quant.
        const float scale = __fdiv_rn(amax_f, 127.0f);
        const float mul = __fdiv_rn(127.0f, amax_f);
        if (lane == 0) qscale[token] = scale;
#pragma unroll
        for (int c = 0; c < kQuantChunks; ++c) {
          const bf162* vals = reinterpret_cast<const bf162*>(&row_packed[c]);
          uint64_t packed_int8 = 0;
#pragma unroll
          for (int p = 0; p < 4; ++p) {
            const float2 v = __bfloat1622float2(vals[p]);
            // Triton's tl.extra.cuda.libdevice.round is __nv_roundf
            // (half away from zero); the pack op uses nearbyint (half to
            // even).  The branch form is written out because the compiler
            // lowers (int)roundf to a half-even conversion in this kernel
            // (measured 0.05-0.13% 1-LSB flips); this form matches Triton
            // on the same products exactly.
            const float px = v.x * mul;
            const float py = v.y * mul;
            int q0 = static_cast<int>(px >= 0.0f ? px + 0.5f : px - 0.5f);
            int q1 = static_cast<int>(py >= 0.0f ? py + 0.5f : py - 0.5f);
            q0 = max(-127, min(127, q0));
            q1 = max(-127, min(127, q1));
            packed_int8 |= static_cast<uint64_t>(static_cast<uint8_t>(q0))
                           << (16 * p);
            packed_int8 |= static_cast<uint64_t>(static_cast<uint8_t>(q1))
                           << (16 * p + 8);
          }
          const int hidden0 =
              (c / kChunks) * kHiddenBlock + (c % kChunks) * (kLanes * 8) +
              lane * 8;
          *reinterpret_cast<uint64_t*>(
              xq + static_cast<int64_t>(token) * kHidden + hidden0) =
              packed_int8;
        }
      } else {
        // mcoplib per_token_quant_int8_pack arithmetic + layout.
        const float amax_f = fmaxf(amax, 1e-10f);
        // The deployed pack op multiplies by the double literal 0.0078740157
        // (then narrows), and uses the hardware reciprocal for the scale.
        const float scale =
            static_cast<float>(static_cast<double>(amax_f) * 0.0078740157);
        const float mul = 127.0f * __builtin_mxc_rcpf(amax_f);
        if (lane == 0) qscale[token] = scale;
        int8_t* row = packed + static_cast<int64_t>(token) * kPackedRowBytes;
        if (lane == 0) {
          *reinterpret_cast<float*>(row + kHidden) = scale;
        }
#pragma unroll
        for (int c = 0; c < kQuantChunks; ++c) {
          const bf162* vals = reinterpret_cast<const bf162*>(&row_packed[c]);
          uint64_t packed_int8 = 0;
#pragma unroll
          for (int p = 0; p < 4; ++p) {
            const float2 v = __bfloat1622float2(vals[p]);
            int q0 = __float2int_rn(v.x * mul);
            int q1 = __float2int_rn(v.y * mul);
            q0 = max(-127, min(127, q0));
            q1 = max(-127, min(127, q1));
            packed_int8 |= static_cast<uint64_t>(static_cast<uint8_t>(q0))
                           << (16 * p);
            packed_int8 |= static_cast<uint64_t>(static_cast<uint8_t>(q1))
                           << (16 * p + 8);
          }
          const int hidden0 =
              (c / kChunks) * kHiddenBlock + (c % kChunks) * (kLanes * 8) +
              lane * 8;
          *reinterpret_cast<uint64_t*>(row + hidden0) = packed_int8;
        }
      }
    }
  }
}

constexpr int kSharedBytes = kCollapsedOffset + kHidden * 2 + 16;

}  // namespace

extern "C" void mhc_pre_epilogue_launch(
    float* post_mix, float* comb_mix, void* rows, void* xq, float* qscale,
    void* packed, float* pre_mix_out, const float* part_mix,
    const float* part_sq, const float* hc_scale, const float* hc_base,
    const void* residual, const void* collapsed_in, const float* pre_mix_in,
    const void* norm_weight, int num_tokens, int n_splits, float rms_eps,
    float hc_pre_eps, float hc_sinkhorn_eps, float hc_post_mult_value,
    float norm_eps, int quant_mode, void* stream_handle) {
  if (num_tokens <= 0) return;
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
  if (collapsed_in != nullptr) {
    mhc_pre_epilogue_kernel<true><<<num_tokens, 128, kSharedBytes, stream>>>(
        post_mix, comb_mix, reinterpret_cast<bf16*>(rows),
        reinterpret_cast<int8_t*>(xq), qscale,
        reinterpret_cast<int8_t*>(packed), pre_mix_out, part_mix, part_sq,
        hc_scale, hc_base, reinterpret_cast<const bf16*>(residual),
        reinterpret_cast<const bf16*>(collapsed_in), pre_mix_in,
        reinterpret_cast<const bf16*>(norm_weight), num_tokens, n_splits,
        rms_eps, hc_pre_eps, hc_sinkhorn_eps, hc_post_mult_value, norm_eps,
        quant_mode);
  } else {
    mhc_pre_epilogue_kernel<false><<<num_tokens, 128, kSharedBytes, stream>>>(
        post_mix, comb_mix, reinterpret_cast<bf16*>(rows),
        reinterpret_cast<int8_t*>(xq), qscale,
        reinterpret_cast<int8_t*>(packed), pre_mix_out, part_mix, part_sq,
        hc_scale, hc_base, reinterpret_cast<const bf16*>(residual),
        reinterpret_cast<const bf16*>(collapsed_in), pre_mix_in,
        reinterpret_cast<const bf16*>(norm_weight), num_tokens, n_splits,
        rms_eps, hc_pre_eps, hc_sinkhorn_eps, hc_post_mult_value, norm_eps,
        quant_mode);
  }
}

// ---------------------------------------------------------------------------
// Bitwise mHC post replacement (deployed: mcoplib TileLang
// mhc_post_tilelang_split_hidden).  Per output element:
//   out[o,h] = c[o]*d[h] + sum_{j=0..3} a[j,o]*b[j,h]     (FP32, j ascending)
// then BF16 RN store.  Same accumulation order as the deployed TileLang
// kernel; one CTA per (token, 1024-hidden tile), 128 threads, uint4 vectors.
// ---------------------------------------------------------------------------
namespace {

constexpr int kPostTile = 1024;

__global__ void __launch_bounds__(128) mhc_post_kernel(
    const float* __restrict__ comb,        // [M, 4, 4]
    const bf16* __restrict__ residual,     // [M, 4, kHidden]
    const float* __restrict__ post,        // [M, 4]
    const bf16* __restrict__ x,            // [M, kHidden]
    bf16* __restrict__ out,                // [M, 4, kHidden]
    int num_tokens) {
  const int token = blockIdx.x;
  const int h0 = blockIdx.y * kPostTile;
  __shared__ float sh_a[16];
  __shared__ float sh_c[4];
  if (threadIdx.x < 16) sh_a[threadIdx.x] = comb[token * 16 + threadIdx.x];
  if (threadIdx.x < 4) sh_c[threadIdx.x] = post[token * 4 + threadIdx.x];
  __syncthreads();

  const int off = threadIdx.x * 8;
  if (h0 + off >= kHidden) return;
  const uint4 pd = *reinterpret_cast<const uint4*>(
      x + static_cast<int64_t>(token) * kHidden + h0 + off);
  uint4 pr[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    pr[j] = *reinterpret_cast<const uint4*>(
        residual + static_cast<int64_t>(token) * (4 * kHidden) +
        static_cast<int64_t>(j) * kHidden + h0 + off);
  }
  const bf162* dv = reinterpret_cast<const bf162*>(&pd);
  bf162 rv[4][4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const bf162* p = reinterpret_cast<const bf162*>(&pr[j]);
#pragma unroll
    for (int p4 = 0; p4 < 4; ++p4) rv[j][p4] = p[p4];
  }
#pragma unroll
  for (int o = 0; o < 4; ++o) {
    uint4 po;
    bf162* ov = reinterpret_cast<bf162*>(&po);
    const float c = sh_c[o];
#pragma unroll
    for (int p4 = 0; p4 < 4; ++p4) {
      const float2 d = __bfloat1622float2(dv[p4]);
      const float2 r0 = __bfloat1622float2(rv[0][p4]);
      const float2 r1 = __bfloat1622float2(rv[1][p4]);
      const float2 r2 = __bfloat1622float2(rv[2][p4]);
      const float2 r3 = __bfloat1622float2(rv[3][p4]);
      float x0 = __fmaf_rn(sh_a[0 * 4 + o], r0.x, c * d.x);
      float y0 = __fmaf_rn(sh_a[0 * 4 + o], r0.y, c * d.y);
      x0 = __fmaf_rn(sh_a[1 * 4 + o], r1.x, x0);
      y0 = __fmaf_rn(sh_a[1 * 4 + o], r1.y, y0);
      x0 = __fmaf_rn(sh_a[2 * 4 + o], r2.x, x0);
      y0 = __fmaf_rn(sh_a[2 * 4 + o], r2.y, y0);
      x0 = __fmaf_rn(sh_a[3 * 4 + o], r3.x, x0);
      y0 = __fmaf_rn(sh_a[3 * 4 + o], r3.y, y0);
      ov[p4] = __float22bfloat162_rn(make_float2(x0, y0));
    }
    *reinterpret_cast<uint4*>(
        out + static_cast<int64_t>(token) * (4 * kHidden) +
        static_cast<int64_t>(o) * kHidden + h0 + off) = po;
  }
}

// Fused post + next-collapse: computes the same 4-row post output as
// mhc_post_kernel, then the next pre's 4-term collapse with pre_next and
// writes it as the BF16-rounded value the pre epilogue would have produced.
// Templated over the thread/vector mapping so the launch policy can mirror the
// deployed TileLang split-hidden config for hidden=5120:
//   M <= 56: 128 threads, 4 hidden/thread (uint2), 512-hidden tile
//   M >  56: 64 threads, 8 hidden/thread (uint4), 512-hidden tile
// The per-element arithmetic (j-ascending FP32 FMA chain, BF16 RN, 4-term
// collapse order) is identical in both instantiations.
template <typename VecT, int kPairs, int kThreads>
__global__ void __launch_bounds__(kThreads) mhc_post_collapse_kernel(
    const float* __restrict__ comb,        // [M, 4, 4]
    const bf16* __restrict__ residual,     // [M, 4, kHidden]
    const float* __restrict__ post,        // [M, 4]
    const bf16* __restrict__ x,            // [M, kHidden]
    const float* __restrict__ pre_next,    // [M, 4]
    bf16* __restrict__ out,                // [M, 4, kHidden]
    bf16* __restrict__ collapse,           // [M, kHidden]
    int num_tokens) {
  constexpr int kVec = kPairs * 2;
  constexpr int kTile = kThreads * kVec;
  const int token = blockIdx.x;
  const int h0 = blockIdx.y * kTile;
  __shared__ float sh_a[16];
  __shared__ float sh_c[4];
  __shared__ float sh_pre[4];
  if (threadIdx.x < 16) sh_a[threadIdx.x] = comb[token * 16 + threadIdx.x];
  if (threadIdx.x < 4) {
    sh_c[threadIdx.x] = post[token * 4 + threadIdx.x];
    sh_pre[threadIdx.x] = pre_next[token * 4 + threadIdx.x];
  }
  __syncthreads();

  const int off = threadIdx.x * kVec;
  if (h0 + off >= kHidden) return;
  const VecT pd = *reinterpret_cast<const VecT*>(
      x + static_cast<int64_t>(token) * kHidden + h0 + off);
  VecT pr[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    pr[j] = *reinterpret_cast<const VecT*>(
        residual + static_cast<int64_t>(token) * (4 * kHidden) +
        static_cast<int64_t>(j) * kHidden + h0 + off);
  }
  const bf162* dv = reinterpret_cast<const bf162*>(&pd);
  bf162 rv[4][kPairs];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const bf162* p = reinterpret_cast<const bf162*>(&pr[j]);
#pragma unroll
    for (int p4 = 0; p4 < kPairs; ++p4) rv[j][p4] = p[p4];
  }
  VecT po4[4];
#pragma unroll
  for (int o = 0; o < 4; ++o) {
    VecT po;
    bf162* ov = reinterpret_cast<bf162*>(&po);
    const float c = sh_c[o];
#pragma unroll
    for (int p4 = 0; p4 < kPairs; ++p4) {
      const float2 d = __bfloat1622float2(dv[p4]);
      const float2 r0 = __bfloat1622float2(rv[0][p4]);
      const float2 r1 = __bfloat1622float2(rv[1][p4]);
      const float2 r2 = __bfloat1622float2(rv[2][p4]);
      const float2 r3 = __bfloat1622float2(rv[3][p4]);
      float x0 = __fmaf_rn(sh_a[0 * 4 + o], r0.x, c * d.x);
      float y0 = __fmaf_rn(sh_a[0 * 4 + o], r0.y, c * d.y);
      x0 = __fmaf_rn(sh_a[1 * 4 + o], r1.x, x0);
      y0 = __fmaf_rn(sh_a[1 * 4 + o], r1.y, y0);
      x0 = __fmaf_rn(sh_a[2 * 4 + o], r2.x, x0);
      y0 = __fmaf_rn(sh_a[2 * 4 + o], r2.y, y0);
      x0 = __fmaf_rn(sh_a[3 * 4 + o], r3.x, x0);
      y0 = __fmaf_rn(sh_a[3 * 4 + o], r3.y, y0);
      ov[p4] = __float22bfloat162_rn(make_float2(x0, y0));
    }
    po4[o] = po;
    *reinterpret_cast<VecT*>(
        out + static_cast<int64_t>(token) * (4 * kHidden) +
        static_cast<int64_t>(o) * kHidden + h0 + off) = po;
  }

  // Next pre's collapse, in the deployed 4-term order, from the BF16-rounded
  // post values (the next pre would read exactly these BF16 values).
  const bf162* o0 = reinterpret_cast<const bf162*>(&po4[0]);
  const bf162* o1 = reinterpret_cast<const bf162*>(&po4[1]);
  const bf162* o2 = reinterpret_cast<const bf162*>(&po4[2]);
  const bf162* o3 = reinterpret_cast<const bf162*>(&po4[3]);
  VecT pc;
  bf162* cv = reinterpret_cast<bf162*>(&pc);
#pragma unroll
  for (int p4 = 0; p4 < kPairs; ++p4) {
    const float2 v0 = __bfloat1622float2(o0[p4]);
    const float2 v1 = __bfloat1622float2(o1[p4]);
    const float2 v2 = __bfloat1622float2(o2[p4]);
    const float2 v3 = __bfloat1622float2(o3[p4]);
    float cx = 0.0f;
    float cy = 0.0f;
    cx += sh_pre[0] * v0.x;
    cy += sh_pre[0] * v0.y;
    cx += sh_pre[1] * v1.x;
    cy += sh_pre[1] * v1.y;
    cx += sh_pre[2] * v2.x;
    cy += sh_pre[2] * v2.y;
    cx += sh_pre[3] * v3.x;
    cy += sh_pre[3] * v3.y;
    cv[p4] = __float22bfloat162_rn(make_float2(cx, cy));
  }
  *reinterpret_cast<VecT*>(
      collapse + static_cast<int64_t>(token) * kHidden + h0 + off) = pc;
}

}  // namespace

extern "C" void mhc_post_launch(
    const float* comb, const void* residual, const float* post, const void* x,
    void* out, int num_tokens, void* stream_handle) {
  if (num_tokens <= 0) return;
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
  dim3 grid(num_tokens, kHidden / kPostTile);
  mhc_post_kernel<<<grid, 128, 0, stream>>>(
      comb, reinterpret_cast<const bf16*>(residual), post,
      reinterpret_cast<const bf16*>(x), reinterpret_cast<bf16*>(out),
      num_tokens);
}

extern "C" void mhc_post_collapse_launch(
    const float* comb, const void* residual, const float* post, const void* x,
    const float* pre_next, void* out, void* collapse, int num_tokens,
    void* stream_handle) {
  if (num_tokens <= 0) return;
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
  if (num_tokens <= 60) {
    // Decode shapes (bs<=15): 128 threads, 4 hidden/thread, 512-hidden tile.
    // Matches the deployed TileLang C600U small-M policy and measured best at
    // M=4 (5.6 us vs 9.2 us for the 1024 tile) and M=60 (9.5 us vs 11.8 us).
    constexpr int kThreads = 128;
    constexpr int kVec = 4;
    constexpr int kTile = kThreads * kVec;
    dim3 grid(num_tokens, kHidden / kTile);
    mhc_post_collapse_kernel<uint2, kVec / 2, kThreads>
        <<<grid, kThreads, 0, stream>>>(
            comb, reinterpret_cast<const bf16*>(residual), post,
            reinterpret_cast<const bf16*>(x), pre_next,
            reinterpret_cast<bf16*>(out), reinterpret_cast<bf16*>(collapse),
            num_tokens);
  } else {
    // Prefill/EXTEND shapes: 128 threads, 8 hidden/thread, 1024-hidden tile.
    // Measured best at M=176 (19.3 us vs 22.9 us for the 512 tile) and equal
    // to the 512 tile from M=384 up.
    constexpr int kThreads = 128;
    constexpr int kVec = 8;
    constexpr int kTile = kThreads * kVec;
    dim3 grid(num_tokens, kHidden / kTile);
    mhc_post_collapse_kernel<uint4, kVec / 2, kThreads>
        <<<grid, kThreads, 0, stream>>>(
            comb, reinterpret_cast<const bf16*>(residual), post,
            reinterpret_cast<const bf16*>(x), pre_next,
            reinterpret_cast<bf16*>(out), reinterpret_cast<bf16*>(collapse),
            num_tokens);
  }
}
