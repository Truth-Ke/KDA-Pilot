#!/usr/bin/env python3
"""Generate the union-KV sparse MLA kernel in the workspace mcFlashMLA copy.

Run from the repo root:
    python3 <this file> [--apply]

It is idempotent: generated headers are rewritten from the current sparse
sources; the edits to shared files are guarded by markers.
"""
import os, re, sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "mctlass-src", "mcFlashMLA"))
if not os.path.isdir(os.path.join(ROOT, "csrc")):
    ROOT = os.getcwd()
K = os.path.join(ROOT, "csrc/flash_kernel")
KD = os.path.join(K, "xcore1000/flash_fwd_sparse_mla_kernel_k64_64x16_8waves_xcore1000.h")
SPARSE_OUTER = os.path.join(K, "flash_sparse_mla_decode_kernel.h")
UNION_INNER = os.path.join(K, "xcore1000/flash_fwd_union_sparse_mla_kernel_k64_64x16_8waves_xcore1000.h")
UNION_OUTER = os.path.join(K, "flash_union_sparse_mla_decode_kernel.h")
LAUNCH = os.path.join(ROOT, "csrc/flash_dispatch/flash_fwd_launch_template.h")
RUNTPL = os.path.join(ROOT, "csrc/flash_dispatch/flash_fwd_run_template.h")
PARAMS = os.path.join(ROOT, "csrc/flash_api/flash_mla.h")
API = os.path.join(ROOT, "csrc/flash_api/flash_api.cpp")
SETUP = os.path.join(ROOT, "setup.py")
INST = os.path.join(ROOT, "csrc/instantiations/xcore1000/flash_fwd_union_sparse_mla_hdimqk576_hdimv512_m64n16_bf16_True_True_split_xcore1000.cu")

MASK_HELPER = r'''
// Union-KV per-row token mask: mask_ptr[u] is one byte per union position,
// bit t set when token t's topk list contains union position u. Rows are
// token-major (row = t*8 + h), so the token of a row is row >> 3.
template <int kBlockM, int kBlockN, int kHeadsPerToken, typename Engine, typename Layout>
__forceinline__ __device__ void apply_union_token_mask(
        Tensor<Engine, Layout> &tensor_, const int col_idx_offset_,
        const uint8_t* mask_ptr, const int union_len,
        const int row_idx_offset, const int warp_row_stride) {
    Tensor tensor = make_tensor(tensor_.data(), flash::convert_layout_acc_rowcol(tensor_.layout()));
    const int col_idx_offset = col_idx_offset_ + ((__lane_id() >> 4) << 2);
    #pragma unroll
    for (int nj = 0; nj < size<1, 1>(tensor); ++nj) {
        const int col_idx_base = col_idx_offset + nj * 16;
        #pragma unroll
        for (int j = 0; j < size<1, 0>(tensor); ++j) {
            const int col_idx = col_idx_base + j;
            const unsigned int mb = (col_idx < union_len)
                ? (unsigned int)__ldg(mask_ptr + col_idx) : 0u;
            #pragma unroll
            for (int mi = 0; mi < size<0, 1>(tensor); ++mi) {
                const int row_idx_base = row_idx_offset + mi * warp_row_stride;
                #pragma unroll
                for (int i = 0; i < size<0, 0>(tensor); ++i) {
                    const int row_idx = row_idx_base + i * 16;
                    const int g = row_idx / kHeadsPerToken;
                    if (g >= 32 || ((mb >> g) & 1u) == 0u) {
                        tensor(make_coord(i, mi), make_coord(j, nj)) = -INFINITY;
                    }
                }
            }
        }
    }
}
'''

def gen_inner():
    s = open(KD).read()
    s = s.replace(
        "compute_attn_1rowblock_splitkv_sparse_mla_k64_64x16_8waves_xcore1000",
        "compute_attn_1rowblock_splitkv_union_sparse_mla_k64_64x16_8waves_xcore1000")
    anchor = "namespace flash {\n\nusing namespace cute;\n"
    assert anchor in s, "flash namespace anchor not found"
    s = s.replace(anchor, anchor + MASK_HELPER, 1)
    old_mask = ("        mask.template apply_sparse_attn_mask<kBlockTopK, false>(acc_s, n_block * kBlockN, indices_smem_ptr, indices_all_valid_per_q);")
    new_mask = (
        "        const uint8_t* union_mask_row =\n"
        "            params.union_mask_ptr + (index_t)bidb * params.union_mask_batch_stride;\n"
        "        apply_union_token_mask<kBlockM, kBlockN, 8>(\n"
        "            acc_s, n_block * kBlockN, union_mask_row, params.topk,\n"
        "            m_block * kBlockM + (tidx / 64) % kAtomLayoutMS * 16 + (tidx & 0xf),\n"
        "            kAtomLayoutMS * 16);")
    assert old_mask in s, "sparse mask call not found"
    s = s.replace(old_mask, new_mask, 1)
    old_valid = "    const bool indices_all_valid_per_q = params.indices_all_valid_per_q_ptr[bidb * params.indices_all_valid_per_q_batch_stride + s_q_idx];"
    new_valid = "    const bool indices_all_valid_per_q = true;  // dead after the union mask replaced the vendor mask"
    assert old_valid in s, "validity load"
    s = s.replace(old_valid, new_valid, 1)
    open(UNION_INNER, "w").write(s)

def gen_outer():
    s = open(SPARSE_OUTER).read()
    s = s.replace("flash_fwd_sparse_mla_kernel_k64_64x16_8waves_xcore1000.h",
                  "flash_fwd_union_sparse_mla_kernel_k64_64x16_8waves_xcore1000.h")
    s = s.replace("compute_attn_1rowblock_splitkv_sparse_mla",
                  "compute_attn_1rowblock_splitkv_union_sparse_mla")
    s = s.replace("        const int seqlen_k = params.cu_seqlens_k[batch_id];",
                  "        const int seqlen_k = params.cu_seqlens_k == nullptr ? params.topk : params.cu_seqlens_k[batch_id];", 1)
    open(UNION_OUTER, "w").write(s)

def add_launch():
    s = open(LAUNCH).read()
    if "flash_fwd_union_sparse_mla_kernel" in s:
        return
    s = s.replace('#include "flash_sparse_mla_decode_kernel.h"',
                  '#include "flash_sparse_mla_decode_kernel.h"\n#include "flash_union_sparse_mla_decode_kernel.h"', 1)
    marker = "template<typename Kernel_traits, bool Is_causal, Arch arch>\nvoid run_flash_splitkv_fwd_sparse_mla"
    insert = r'''
template<typename Kernel_traits, bool Is_causal, bool Is_even_TopK>
__global__ void flash_fwd_splitkv_union_sparse_mla_kernel(const Flash_fwd_mla_params params, const int num_m_block) {
    flash::compute_attn_1rowblock_splitkv_union_sparse_mla<Kernel_traits, Is_causal, Is_even_TopK>(params, num_m_block);
}

template<typename Kernel_traits, bool Is_causal, Arch arch>
void run_flash_splitkv_fwd_union_sparse_mla(Flash_fwd_mla_params &params, cudaStream_t stream) {
    constexpr int max_smem_size = arch == Arch::xcore1000 ? 64 * 1024 : 128 * 1024;
    constexpr int smem_size = std::min(Kernel_traits::kSmemSize, max_smem_size);
    const int num_m_block = cute::ceil_div(params.seqlen_q, Kernel_traits::kBlockM);
    dim3 grid(num_m_block, params.h, params.num_sm_parts);
    static_assert(Kernel_traits::kHeadDim == 576 && Kernel_traits::kHeadDimV == 512);
    const bool is_even_topK = params.topk % Kernel_traits::kBlockN == 0;
    BOOL_SWITCH(is_even_topK, IsEvenTopKConst, [&] {
        auto kernel = &flash_fwd_splitkv_union_sparse_mla_kernel<Kernel_traits, Is_causal, IsEvenTopKConst>;
        if (smem_size >= 32 * 1024) {
            CUDA_CHECK(cudaFuncSetAttribute(
                kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));
        }
        kernel<<<grid, Kernel_traits::kNThreads, smem_size, stream>>>(params, num_m_block);
        CUDA_KERNEL_LAUNCH_CHECK();
    });
    COMBINE_BLOCKM_SWITCH(params.b, params.h, params.seqlen_q, kBlockM, [&] {
        dim3 grid_combine((params.b * params.h * params.seqlen_q + kBlockM - 1) / kBlockM);
        EVENK_SWITCH(true, IsEvenKConst, [&] {
            NUMSPLITS_SWITCH(params.num_sm_parts, kLogMaxSplits, [&] {
                const int kNThreads = kBlockM == 1 ? 64 : (kBlockM == 2 ? 128 : 256);
                flash_fwd_splitkv_mla_combine_kernel<Kernel_traits, kBlockM, kLogMaxSplits, IsEvenKConst><<<grid_combine, kNThreads, 0, stream>>>(params);
                CUDA_KERNEL_LAUNCH_CHECK();
            });
        });
    });
}

'''
    assert marker in s
    s = s.replace(marker, insert + marker, 1)
    open(LAUNCH, "w").write(s)

def add_runtpl():
    s = open(RUNTPL).read()
    if "run_flash_splitkv_fwd_union_sparse_mla_template" in s:
        return
    tmpl = r'''
template<
    int kHeadDim,
    int kBlockM,
    int kBlockN,
    int kNWarps,
    bool Is_Q_in_regs,
    bool Share_Q_K_smem,
    typename elem_type,
    bool Is_splits = false,
    int kHeadDimV = kHeadDim,
    int Num_Stages = 1,
    Arch arch = Arch::xcore1000
>
void run_flash_splitkv_fwd_union_sparse_mla_template(mcFlashAttn::Flash_fwd_mla_params &params, cudaStream_t stream){
    using Kernel_traits = Flash_fwd_kernel_traits<kHeadDim, kBlockM, kBlockN, kNWarps, Is_Q_in_regs, Share_Q_K_smem, elem_type, Is_splits, kHeadDimV, Num_Stages>;
    BOOL_SWITCH(params.is_causal, Is_causal, [&] {
        run_flash_splitkv_fwd_union_sparse_mla<Kernel_traits, Is_causal, arch>(params, stream);
    });
}
'''
    open(RUNTPL, "a").write(tmpl)

def add_params():
    s = open(PARAMS).read()
    if "union_mask_ptr" in s:
        return
    anchor = "    bool* indices_all_valid_per_q_ptr;\n"
    assert anchor in s
    s = s.replace(anchor, anchor +
                  "    const uint8_t *__restrict__ union_mask_ptr;  // [batch, topk] token bitmask per union position\n"
                  "    index_t union_mask_batch_stride;\n", 1)
    open(PARAMS, "w").write(s)

def add_inst():
    src = '''// Union-KV sparse MLA decode instantiation (workspace kernel).
#include "flash_mla.h"
#include "flash_fwd_run_template.h"
#include <mctlass/numeric_types.h>

template void run_flash_splitkv_fwd_union_sparse_mla_template<
                576,
                64,
                16,
                8,
                true,
                true,
                mctlass::bfloat16_t,
                true,
                512,
                2
            >(mcFlashAttn::Flash_fwd_mla_params &params, cudaStream_t stream);

void run_union_sparse_mla_bf16(mcFlashAttn::Flash_fwd_mla_params &params, cudaStream_t stream) {
    run_flash_splitkv_fwd_union_sparse_mla_template<
        576, 64, 16, 8, true, true, mctlass::bfloat16_t, true, 512, 2>(params, stream);
}
'''
    open(INST, "w").write(src)

def add_setup():
    s = open(SETUP).read()
    if "flash_fwd_union_sparse_mla_hdimqk576" in s:
        return
    anchor = '        "csrc/instantiations/xcore1000/flash_fwd_sparse_mla_hdimqk576_hdimv512_m64n16_bf16_True_True_split_xcore1000.cu",\n'
    assert anchor in s
    s = s.replace(anchor, anchor +
                  '        "csrc/instantiations/xcore1000/flash_fwd_union_sparse_mla_hdimqk576_hdimv512_m64n16_bf16_True_True_split_xcore1000.cu",\n', 1)
    open(SETUP, "w").write(s)


def add_api():
    s = open(API).read()
    if "union_sparse_decode" in s:
        return
    fn = r"""
std::vector<at::Tensor> union_sparse_decode(
    at::Tensor &q,                 // [b, s_ori, h_ori, d] bf16 (real heads only)
    const at::Tensor &kcache,      // [blocks, page, 1, d] bf16
    const at::Tensor &union_idx,   // [b, 1, U] int32
    const at::Tensor &union_mask,  // [b, U] uint8 (bit t per union position)
    const int head_size_v,
    const double softmax_scale,
    const int num_splits_target
) {
    auto dprops = flash::mcGetCurrentDeviceProperties();
    const int arch = dprops.major * 100 + dprops.minor;
    const int sm_count = dprops.multiProcessorCount;
    CHECK_DEVICE(q); CHECK_DEVICE(kcache); CHECK_DEVICE(union_idx); CHECK_DEVICE(union_mask);
    TORCH_CHECK(q.dtype() == torch::kBFloat16);
    TORCH_CHECK(kcache.dtype() == torch::kBFloat16);
    TORCH_CHECK(q.stride(-1) == 1 && kcache.stride(-1) == 1);
    TORCH_CHECK(union_idx.dtype() == torch::kInt32 && union_idx.stride(-1) == 1);
    TORCH_CHECK(union_mask.dtype() == torch::kUInt8);
    const int b = q.size(0);
    const int s_ori = q.size(1);
    const int h_ori = q.size(2);
    const int head_size = q.size(3);
    const int h_k = 1;
    const int ngroups = h_ori / h_k;
    const int seqlen_q = s_ori * ngroups;
    const int topk = union_idx.size(-1);
    TORCH_CHECK(head_size == 512 || head_size == 576, "head_size must be 512 or 576");
    TORCH_CHECK(head_size_v == 512);
    TORCH_CHECK(topk % 16 == 0, "union length must be a multiple of 16");
    TORCH_CHECK(union_mask.size(0) == b && union_mask.size(1) == topk);
    TORCH_CHECK(union_idx.size(0) == b);
    TORCH_CHECK(seqlen_q <= 64, "union kernel tile supports at most 64 rows");

    auto q_view = q.view({b, s_ori, h_k, ngroups, head_size}).transpose(2, 3)
                   .reshape({b, seqlen_q, h_k, head_size});
    TORCH_CHECK(q_view.is_contiguous());

    const int kBlockN = 16;
    int n_blocks = (topk + kBlockN - 1) / kBlockN;
    int S = num_splits_target > 0 ? num_splits_target : (sm_count + b - 1) / b;
    if (S < 1) S = 1;
    if (S > n_blocks) S = n_blocks;
    int bps = (n_blocks + S - 1) / S;
    S = (n_blocks + bps - 1) / bps;
    const int num_sm_parts = b * S;

    auto opts_i = q.options().dtype(torch::kInt32);
    auto cpu_i = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCPU);
    auto meta = at::empty({num_sm_parts, TileSchedulerMetaDataSize}, opts_i);
    auto num_splits_t = at::empty({b + 1}, opts_i);
    {
        auto meta_cpu = at::empty({num_sm_parts, TileSchedulerMetaDataSize}, cpu_i);
        auto ns_cpu = at::empty({b + 1}, cpu_i);
        int* m = meta_cpu.data_ptr<int>();
        int* nsp = ns_cpu.data_ptr<int>();
        for (int r = 0; r < b; ++r) {
            nsp[r] = r * S;
            for (int sp = 0; sp < S; ++sp) {
                int p = r * S + sp;
                int bgn = sp * bps;
                int end = std::min(bgn + bps, n_blocks);
                int* e = m + p * TileSchedulerMetaDataSize;
                e[0] = r; e[1] = bgn; e[2] = r; e[3] = end; e[4] = sp;
                for (int z = 5; z < TileSchedulerMetaDataSize; ++z) e[z] = 0;
            }
        }
        nsp[b] = b * S;
        meta.copy_(meta_cpu);
        num_splits_t.copy_(ns_cpu);
    }

    auto opts_f = q.options().dtype(torch::kFloat32);
    auto oaccum = at::empty({b * S, h_k, seqlen_q, head_size_v}, opts_f);
    auto lseaccum = at::empty({b * S, h_k, seqlen_q}, opts_f);
    auto out = at::empty({b, seqlen_q, h_k, head_size_v}, q.options());
    auto lse = at::empty({b, h_k, seqlen_q}, opts_f);

    mcFlashAttn::Flash_fwd_mla_params params = {};
    params.b = b;
    params.seqlen_q = seqlen_q;
    params.seqlen_k = topk;
    params.h = h_k;
    params.h_h_k_ratio = h_ori / h_k;
    params.ngroups = ngroups;
    params.is_causal = false;
    params.is_sparse_attn = true;
    params.topk = topk;
    params.d = head_size;
    params.d_v = head_size_v;
    params.scale_softmax = softmax_scale;
    params.scale_softmax_log2 = float(softmax_scale * M_LOG2E);
    params.q_ptr = q_view.data_ptr();
    params.k_ptr = kcache.data_ptr();
    params.v_ptr = kcache.data_ptr();
    params.o_ptr = out.data_ptr();
    params.oaccum_ptr = oaccum.data_ptr();
    params.softmax_lse_ptr = lse.data_ptr();
    params.softmax_lseaccum_ptr = lseaccum.data_ptr();
    params.q_batch_stride = q_view.stride(0);
    params.k_batch_stride = kcache.stride(0);
    params.v_batch_stride = kcache.stride(0);
    params.o_batch_stride = out.stride(0);
    params.q_row_stride = q_view.stride(-3);
    params.k_row_stride = kcache.stride(-3);
    params.v_row_stride = kcache.stride(-3);
    params.o_row_stride = out.stride(-3);
    params.q_head_stride = q_view.stride(-2);
    params.k_head_stride = kcache.stride(-2);
    params.v_head_stride = kcache.stride(-2);
    params.o_head_stride = out.stride(-2);
    params.indices_ptr = union_idx.data_ptr<int>();
    params.indices_batch_stride = union_idx.stride(0);
    params.indices_row_stride = union_idx.stride(1);
    params.indices_all_valid_per_q_ptr = nullptr;
    params.indices_all_valid_per_q_batch_stride = 0;
    params.indices_all_valid_per_q_row_stride = 0;
    params.union_mask_ptr = union_mask.data_ptr<uint8_t>();
    params.union_mask_batch_stride = union_mask.stride(0);
    params.cu_seqlens_k = nullptr;
    params.is_seqlens_k_cumulative = false;
    params.block_table = nullptr;
    params.page_block_size = kcache.size(1);
    params.tile_scheduler_metadata_ptr = meta.data_ptr<int>();
    params.num_sm_parts = num_sm_parts;
    params.num_splits_ptr = num_splits_t.data_ptr<int>();
    params.unpadded_lse = false;
    params.seqlenq_ngroups_swapped = false;
    params.d_value = head_size_v;
    params.arch = arch;
    params.cp_world_size = 1;
    params.cp_rank = 0;
    params.cp_tot_seqused_k = nullptr;
    params.stream = at::cuda::getCurrentCUDAStream().stream();
    params.is_bf16 = true;

    at::cuda::CUDAGuard device_guard{(char)q.get_device()};
    run_union_sparse_mla_bf16(params, params.stream);
    return {out, lse};
}

"""
    anchor = "std::vector<at::Tensor> sparse_prefill_fwd("
    assert anchor in s
    s = s.replace(anchor, fn + "\n" + anchor, 1)
    s = s.replace('    m.def("sparse_prefill_fwd", &sparse_prefill_fwd);',
                  '    m.def("sparse_prefill_fwd", &sparse_prefill_fwd);\n    m.def("union_sparse_decode", &union_sparse_decode);', 1)
    open(API, "w").write(s)

def add_decl():
    s = open(PARAMS).read()
    if "run_union_sparse_mla_bf16" in s:
        return
    s = s.rstrip() + "\n\nvoid run_union_sparse_mla_bf16(mcFlashAttn::Flash_fwd_mla_params &params, cudaStream_t stream);\n"
    open(PARAMS, "w").write(s)

def main():
    gen_inner(); gen_outer(); add_launch(); add_runtpl(); add_params(); add_decl(); add_inst(); add_setup(); add_api()
    print("union kernel wiring generated under", ROOT)

if __name__ == "__main__":
    main()
