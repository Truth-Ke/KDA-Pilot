// Long-lens candidate-block mask for the DSV4.1 indexer (C550, MACA).
//
// Semantics (bit-identical to _mask_candidate_scores_kernel): for every row,
// for every column c < lens[row] whose 8-column candidate block is NOT kept,
// store -inf.  Covered / kept positions are left untouched.  When
// ceil(lens/8) <= topk_blocks the source keeps every existing block, so the
// mask provably writes nothing (coverage guard, exact) - evaluated on the
// device so it survives CUDA-graph replay.
//
// A Triton tl.store with any mask is scalarized by the MACA backend
// (stg.predicator.f32, measured 10-110 GB/s), while unmasked stores become
// 128-bit v4f32 (measured 731 GB/s).  This kernel keeps the 128-bit store and
// moves the predicate into a per-thread branch: two threads per block, each
// writing one float4, so a wave's 64 lanes cover 32 consecutive blocks and
// every 32-byte sector is written by a single instruction.
#include <cuda_runtime.h>

#define BLOCK_COLS 8
#define NEG_INF __int_as_float(0xff800000)

// Kept lanes redirect their -inf store here so every wave store is fully
// active.  All lanes write the same value, so collisions are harmless.
__device__ float4 diag_scratch[4096];


__device__ __forceinline__ void store_block_half(float *rowp, long long col,
                                                 long long length,
                                                 long long b, int half,
                                                 const unsigned char *kp) {
  if (kp[b] == 0) {
    if (col + 4 <= length) {
      *reinterpret_cast<float4 *>(rowp + col) =
          make_float4(NEG_INF, NEG_INF, NEG_INF, NEG_INF);
    } else {
      for (long long c = col; c < length; ++c) rowp[c] = NEG_INF;
    }
  }
}

extern "C" __global__ void __launch_bounds__(256) mask_blocks_half_kernel(
    float *__restrict__ scores,
    const unsigned char *__restrict__ keep,
    const long long *__restrict__ lens,
    long long score_row,
    long long keep_row,
    int topk_blocks) {
  const int row = blockIdx.x;
  const int split = blockIdx.y;
  const long long length = lens[row];
  const long long nblocks = (length + BLOCK_COLS - 1) >> 3;
  // Coverage guard: the candidate set covers all existing blocks -> no writes.
  if (nblocks <= (long long)topk_blocks) return;

  const long long chunks = gridDim.y;
  const long long chunk = (nblocks + chunks - 1) / chunks;
  const long long b0 = (long long)split * chunk;
  const long long b1 = llmin(b0 + chunk, nblocks);
  if (b0 >= b1) return;

  float *rowp = scores + (long long)row * score_row;
  const unsigned char *kp = keep + (long long)row * keep_row;
  const int T = blockDim.x;
  const long long h0 = b0 << 1;
  const long long h1 = b1 << 1;
  for (long long h = h0 + threadIdx.x; h < h1; h += T) {
    const long long b = h >> 1;
    const int half = (int)(h & 1);
    store_block_half(rowp, (b << 3) + ((long long)half << 2), length, b, half,
                     kp);
  }
}

// One thread per block, two float4 stores.  Kept for measurement: a wave
// covers 64 blocks but each store instruction writes half of every sector.
extern "C" __global__ void __launch_bounds__(256) mask_blocks_block_kernel(
    float *__restrict__ scores,
    const unsigned char *__restrict__ keep,
    const long long *__restrict__ lens,
    long long score_row,
    long long keep_row,
    int topk_blocks) {
  const int row = blockIdx.x;
  const int split = blockIdx.y;
  const long long length = lens[row];
  const long long nblocks = (length + BLOCK_COLS - 1) >> 3;
  if (nblocks <= (long long)topk_blocks) return;

  const long long chunks = gridDim.y;
  const long long chunk = (nblocks + chunks - 1) / chunks;
  const long long b0 = (long long)split * chunk;
  const long long b1 = llmin(b0 + chunk, nblocks);
  if (b0 >= b1) return;

  float *rowp = scores + (long long)row * score_row;
  const unsigned char *kp = keep + (long long)row * keep_row;
  const int T = blockDim.x;
  for (long long b = b0 + threadIdx.x; b < b1; b += T) {
    if (kp[b] == 0) {
      const long long col = b << 3;
      if (col + BLOCK_COLS <= length) {
        *reinterpret_cast<float4 *>(rowp + col) =
            make_float4(NEG_INF, NEG_INF, NEG_INF, NEG_INF);
        *reinterpret_cast<float4 *>(rowp + col + 4) =
            make_float4(NEG_INF, NEG_INF, NEG_INF, NEG_INF);
      } else {
        for (long long c = col; c < length; ++c) rowp[c] = NEG_INF;
      }
    }
  }
}

extern "C" int mask_blocks_launch_half(const void *scores, const void *keep,
                                       const void *lens, long long rows,
                                       long long score_row, long long keep_row,
                                       int topk_blocks, int splits,
                                       void *stream) {
  if (rows <= 0 || splits <= 0) return 0;
  dim3 grid((unsigned)rows, (unsigned)splits, 1);
  mask_blocks_half_kernel<<<grid, 256, 0, (cudaStream_t)stream>>>(
      (float *)scores, (const unsigned char *)keep, (const long long *)lens,
      score_row, keep_row, topk_blocks);
  return (int)cudaGetLastError();
}

extern "C" int mask_blocks_launch_block(const void *scores, const void *keep,
                                        const void *lens, long long rows,
                                        long long score_row, long long keep_row,
                                        int topk_blocks, int splits,
                                        void *stream) {
  if (rows <= 0 || splits <= 0) return 0;
  dim3 grid((unsigned)rows, (unsigned)splits, 1);
  mask_blocks_block_kernel<<<grid, 256, 0, (cudaStream_t)stream>>>(
      (float *)scores, (const unsigned char *)keep, (const long long *)lens,
      score_row, keep_row, topk_blocks);
  return (int)cudaGetLastError();
}
// Diagnostic kernel: same loop/store shape, three predicate sources.
// MODE 0: keep-byte branch (semantic).  MODE 1: unconditional store.
// MODE 2: address-derived predicate ((b & 7) != 0), no keep load.
template <int MODE>
__global__ void __launch_bounds__(256) mask_blocks_diag_kernel(
    float *__restrict__ scores,
    const unsigned char *__restrict__ keep,
    const long long *__restrict__ lens,
    long long score_row,
    long long keep_row,
    int topk_blocks) {
  const int row = blockIdx.x;
  const int split = blockIdx.y;
  const long long length = lens[row];
  const long long nblocks = (length + BLOCK_COLS - 1) >> 3;
  if (nblocks <= (long long)topk_blocks) return;

  const long long chunks = gridDim.y;
  const long long chunk = (nblocks + chunks - 1) / chunks;
  const long long b0 = (long long)split * chunk;
  const long long b1 = llmin(b0 + chunk, nblocks);
  if (b0 >= b1) return;

  float *rowp = scores + (long long)row * score_row;
  const unsigned char *kp = keep + (long long)row * keep_row;
  const int T = blockDim.x;
  const long long h0 = b0 << 1;
  const long long h1 = b1 << 1;
  for (long long h = h0 + threadIdx.x; h < h1; h += T) {
    const long long b = h >> 1;
    const int half = (int)(h & 1);
    const long long col = (b << 3) + ((long long)half << 2);
    if (MODE == 4) {
      // Native predicated 128-bit store: no branch, no scalarization.
      if (col + 4 <= length) {
        using V4i = __NATIVE_VECTOR__(4, int32_t);
        V4i neg = {int32_t(0xff800000u), int32_t(0xff800000u),
                   int32_t(0xff800000u), int32_t(0xff800000u)};
        __builtin_mxc_stg_b128_predicator(
            reinterpret_cast<V4i *>(rowp + col), 0, neg, true, false, false,
            (kp[b] == 0), 1, 32 /* MACA_ICMP_EQ */);
      } else if (kp[b] == 0) {
        for (long long c = col; c < length; ++c) rowp[c] = NEG_INF;
      }
      continue;
    }
    if (MODE == 3) {
      // Unconditional store: dropped lanes write the real position, kept
      // lanes are redirected to scratch.  Semantics of the scores buffer are
      // unchanged (kept positions are not touched).
      if (col + 4 <= length) {
        float4 *dst = (kp[b] == 0)
                          ? reinterpret_cast<float4 *>(rowp + col)
                          : &diag_scratch[(h & 4095)];
        *dst = make_float4(NEG_INF, NEG_INF, NEG_INF, NEG_INF);
      } else {
        for (long long c = col; c < length; ++c) rowp[c] = NEG_INF;
      }
      continue;
    }
    if (MODE == 7) {
      // Exact mask via a fully-active store: the value is selected in
      // registers (kept lanes carry their original float4, dropped lanes
      // -inf), so every wave store is unconditional and coalesced.  The
      // conditional part is only the load, which reads are not penalized for.
      const float4 neg = make_float4(NEG_INF, NEG_INF, NEG_INF, NEG_INF);
      if (col + 4 <= length) {
        float4 v = neg;
        if (kp[b] != 0) v = *reinterpret_cast<const float4 *>(rowp + col);
        *reinterpret_cast<float4 *>(rowp + col) = v;
      } else if (kp[b] == 0) {
        for (long long c = col; c < length; ++c) rowp[c] = NEG_INF;
      }
      continue;
    }
    if (MODE >= 5) {
      // Diagnostic predicates with the same 87.5% / 93.75% active rate but
      // different lane-level structure: MODE 5 = runs of 56 of 64 blocks,
      // MODE 6 = one inactive block pair per 32-block wave.
      bool drop5;
      if (MODE == 5) {
        drop5 = ((b & 63) < 56);
      } else {
        drop5 = ((b & 31) != 0);
      }
      if (drop5) {
        if (col + 4 <= length) {
          *reinterpret_cast<float4 *>(rowp + col) =
              make_float4(NEG_INF, NEG_INF, NEG_INF, NEG_INF);
        } else {
          for (long long c = col; c < length; ++c) rowp[c] = NEG_INF;
        }
      }
      continue;
    }
    bool drop;
    if (MODE == 0) {
      drop = (kp[b] == 0);
    } else if (MODE == 1) {
      drop = true;
    } else {
      drop = ((b & 7) != 0);
    }
    if (drop) {
      if (col + 4 <= length) {
        *reinterpret_cast<float4 *>(rowp + col) =
            make_float4(NEG_INF, NEG_INF, NEG_INF, NEG_INF);
      } else {
        for (long long c = col; c < length; ++c) rowp[c] = NEG_INF;
      }
    }
  }
}

extern "C" int mask_blocks_launch_diag(const void *scores, const void *keep,
                                       const void *lens, long long rows,
                                       long long score_row, long long keep_row,
                                       int topk_blocks, int splits,
                                       void *stream, int mode) {
  if (rows <= 0 || splits <= 0) return 0;
  dim3 grid((unsigned)rows, (unsigned)splits, 1);
  if (mode == 1) {
    mask_blocks_diag_kernel<1><<<grid, 256, 0, (cudaStream_t)stream>>>(
        (float *)scores, (const unsigned char *)keep, (const long long *)lens,
        score_row, keep_row, topk_blocks);
  } else if (mode == 2) {
    mask_blocks_diag_kernel<2><<<grid, 256, 0, (cudaStream_t)stream>>>(
        (float *)scores, (const unsigned char *)keep, (const long long *)lens,
        score_row, keep_row, topk_blocks);
  } else if (mode == 7) {
    mask_blocks_diag_kernel<7><<<grid, 256, 0, (cudaStream_t)stream>>>(
        (float *)scores, (const unsigned char *)keep, (const long long *)lens,
        score_row, keep_row, topk_blocks);
  } else if (mode == 5) {
    mask_blocks_diag_kernel<5><<<grid, 256, 0, (cudaStream_t)stream>>>(
        (float *)scores, (const unsigned char *)keep, (const long long *)lens,
        score_row, keep_row, topk_blocks);
  } else if (mode == 6) {
    mask_blocks_diag_kernel<6><<<grid, 256, 0, (cudaStream_t)stream>>>(
        (float *)scores, (const unsigned char *)keep, (const long long *)lens,
        score_row, keep_row, topk_blocks);
  } else if (mode == 4) {
    mask_blocks_diag_kernel<4><<<grid, 256, 0, (cudaStream_t)stream>>>(
        (float *)scores, (const unsigned char *)keep, (const long long *)lens,
        score_row, keep_row, topk_blocks);
  } else if (mode == 3) {
    mask_blocks_diag_kernel<3><<<grid, 256, 0, (cudaStream_t)stream>>>(
        (float *)scores, (const unsigned char *)keep, (const long long *)lens,
        score_row, keep_row, topk_blocks);
  } else {
    mask_blocks_diag_kernel<0><<<grid, 256, 0, (cudaStream_t)stream>>>(
        (float *)scores, (const unsigned char *)keep, (const long long *)lens,
        score_row, keep_row, topk_blocks);
  }
  return (int)cudaGetLastError();
}
