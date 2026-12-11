#!/usr/bin/env python3
"""Remove the two per-call fill kernels from union_sparse_decode (v1.1).

- union inner kernel: the vendor's indices_all_valid_per_q load is dead after
  the union mask replaced the vendor mask -> hardcode true, no tensor needed.
- union outer kernel: make cu_seqlens_k optional (nullptr -> params.topk).
- host op: drop the at::full(lens) / at::zeros(valid) tensors and pass nullptr.
"""
import sys
p_inner = "csrc/flash_kernel/xcore1000/flash_fwd_union_sparse_mla_kernel_k64_64x16_8waves_xcore1000.h"
p_outer = "csrc/flash_kernel/flash_union_sparse_mla_decode_kernel.h"
p_api = "csrc/flash_api/flash_api.cpp"

s = open(p_inner).read()
old = "    const bool indices_all_valid_per_q = params.indices_all_valid_per_q_ptr[bidb * params.indices_all_valid_per_q_batch_stride + s_q_idx];"
new = "    const bool indices_all_valid_per_q = true;  // dead after the union mask replaced the vendor mask"
assert old in s, "inner"
open(p_inner, "w").write(s.replace(old, new, 1))

s = open(p_outer).read()
old = "        const int seqlen_k = params.cu_seqlens_k[batch_id];"
new = "        const int seqlen_k = params.cu_seqlens_k == nullptr ? params.topk : params.cu_seqlens_k[batch_id];"
assert old in s, "outer"
open(p_outer, "w").write(s.replace(old, new, 1))

s = open(p_api).read()
for old, new in [
    ("    auto lens = at::full({b}, topk, opts_i);\n", ""),
    ("    auto valid = at::zeros({b, 1, 1}, q.options().dtype(torch::kBool));\n", ""),
    ("    params.indices_all_valid_per_q_ptr = valid.data_ptr<bool>();\n"
     "    params.indices_all_valid_per_q_batch_stride = valid.stride(0);\n"
     "    params.indices_all_valid_per_q_row_stride = valid.stride(1);\n",
     "    params.indices_all_valid_per_q_ptr = nullptr;\n"
     "    params.indices_all_valid_per_q_batch_stride = 0;\n"
     "    params.indices_all_valid_per_q_row_stride = 0;\n"),
    ("    params.cu_seqlens_k = lens.data_ptr<int>();", "    params.cu_seqlens_k = nullptr;"),
]:
    assert old in s, "api: %r" % old[:60]
    s = s.replace(old, new, 1)
open(p_api, "w").write(s)
print("no-fill patch ok")
