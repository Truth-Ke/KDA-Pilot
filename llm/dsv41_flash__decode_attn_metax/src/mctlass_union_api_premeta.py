#!/usr/bin/env python3
"""Add an optional precomputed-metadata path to union_sparse_decode."""
import sys
p = "csrc/flash_api/flash_api.cpp"
s = open(p).read()
old_sig = """    const int head_size_v,
    const double softmax_scale,
    const int num_splits_target
) {"""
new_sig = """    const int head_size_v,
    const double softmax_scale,
    const int num_splits_target,
    const c10::optional<at::Tensor> &meta_opt,
    const c10::optional<at::Tensor> &ns_opt
) {"""
assert old_sig in s, "sig"
s = s.replace(old_sig, new_sig, 1)
old_gen = """    auto opts_i = q.options().dtype(torch::kInt32);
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
    }"""
new_gen = """    auto opts_i = q.options().dtype(torch::kInt32);
    auto cpu_i = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCPU);
    at::Tensor meta, num_splits_t;
    if (meta_opt.has_value()) {
        meta = meta_opt.value();
        num_splits_t = ns_opt.value();
        TORCH_CHECK(meta.is_cuda() && num_splits_t.is_cuda(), "precomputed metadata must be on CUDA");
        TORCH_CHECK(meta.dtype() == torch::kInt32 && num_splits_t.dtype() == torch::kInt32);
        TORCH_CHECK(meta.size(1) == TileSchedulerMetaDataSize);
        num_sm_parts = meta.size(0);
        TORCH_CHECK(num_sm_parts == b * S, "precomputed meta rows must equal b*S");
    } else {
        meta = at::empty({num_sm_parts, TileSchedulerMetaDataSize}, opts_i);
        num_splits_t = at::empty({b + 1}, opts_i);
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
    }"""
assert old_gen in s, "gen"
s = s.replace(old_gen, new_gen, 1)
old_def = '    m.def("union_sparse_decode", &union_sparse_decode);'
new_def = '''    m.def("union_sparse_decode", &union_sparse_decode,
          py::arg("q"), py::arg("kcache"), py::arg("union_idx"), py::arg("union_mask"),
          py::arg("head_size_v"), py::arg("softmax_scale"), py::arg("num_splits_target"),
          py::arg("meta") = py::none(), py::arg("num_splits") = py::none());'''
old_const = "    const int num_sm_parts = b * S;"
new_const = "    int num_sm_parts = b * S;"
if old_const in s:
    s = s.replace(old_const, new_const, 1)
assert old_def in s, "def"
s = s.replace(old_def, new_def, 1)
open(p, "w").write(s)
print("api precomputed-meta patch ok")
