// C550-PCIe custom allreduce extension for comm-overlap-c550 (workspace only).
//
// Binds the patched vLLM/McFlashInfer kernel in
// vllm_custom_all_reduce_c550.cuh: the vendor header launches no kernel when
// full_nvlink_ == false, so this workspace copy routes the non-NVLink case to
// cross_device_reduce_2stage (pull-based reduce-scatter + all-gather).
//
// STATUS: unbuilt / unvalidated. Build and run only in a coordinator-announced
// dedicated TP8 slot, after the C3b LL-buffer experiment. No vendor binary or
// installed wheel is modified.
//
// Build (example, from the task workspace with the service's MACA env):
//   python3 -c "from torch.utils.cpp_extension import load; \
//     load(name='c550_custom_ar', sources=['src/c6/c550_custom_ar.cu'], \
//          extra_include_paths=['src/c6', '/opt/maca-3.10.0/include'], verbose=True)"
//
// The extension takes raw int64 pointers so it does not depend on torch C++
// headers; Python passes tensor.data_ptr() and the current stream.

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "vllm_custom_all_reduce_c550.cuh"

namespace py = pybind11;

namespace {

void check(cudaError_t err) {
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(err));
  }
}

}  // namespace

int64_t alloc_bytes(int64_t nbytes) {
  void* ptr = nullptr;
  check(cudaMalloc(&ptr, static_cast<size_t>(nbytes)));
  return reinterpret_cast<int64_t>(ptr);
}

void free_bytes(int64_t ptr) {
  check(cudaFree(reinterpret_cast<void*>(ptr)));
}

void zero_bytes(int64_t ptr, int64_t nbytes) {
  check(cudaMemset(reinterpret_cast<void*>(ptr), 0, static_cast<size_t>(nbytes)));
}

void copy_bytes(int64_t dst, int64_t src, int64_t nbytes, int64_t stream) {
  check(cudaMemcpyAsync(reinterpret_cast<void*>(dst),
                        reinterpret_cast<const void*>(src),
                        static_cast<size_t>(nbytes), cudaMemcpyDeviceToDevice,
                        reinterpret_cast<cudaStream_t>(stream)));
}

std::vector<uint8_t> ipc_get_handle(int64_t ptr) {
  cudaIpcMemHandle_t handle;
  check(cudaIpcGetMemHandle(&handle, reinterpret_cast<void*>(ptr)));
  std::vector<uint8_t> out(sizeof(handle));
  std::memcpy(out.data(), &handle, sizeof(handle));
  return out;
}

int64_t ipc_open(const std::vector<uint8_t>& bytes) {
  if (bytes.size() != sizeof(cudaIpcMemHandle_t)) {
    throw std::runtime_error("ipc_open: bad cudaIpcMemHandle_t size");
  }
  cudaIpcMemHandle_t handle;
  std::memcpy(&handle, bytes.data(), sizeof(handle));
  void* ptr = nullptr;
  check(cudaIpcOpenMemHandle(&ptr, handle, cudaIpcMemLazyEnablePeerAccess));
  return reinterpret_cast<int64_t>(ptr);
}

void ipc_close(int64_t ptr) {
  check(cudaIpcCloseMemHandle(reinterpret_cast<void*>(ptr)));
}

int64_t meta_size() { return static_cast<int64_t>(sizeof(vllm::Signal)); }

int64_t init_ar(int64_t rank, const std::vector<int64_t>& signal_ptrs,
                int64_t rank_data_ptr, int64_t rank_data_bytes) {
  const int world_size = static_cast<int>(signal_ptrs.size());
  if (world_size > 8 || world_size % 2 != 0) {
    throw std::runtime_error("world size must be even and <= 8");
  }
  if (rank < 0 || rank >= world_size) {
    throw std::runtime_error("invalid rank");
  }
  vllm::Signal* signals[8];
  for (int i = 0; i < world_size; ++i) {
    signals[i] = reinterpret_cast<vllm::Signal*>(signal_ptrs[i]);
  }
  // full_nvlink = false -> the workspace patch selects cross_device_reduce_2stage.
  auto* ar = new vllm::CustomAllreduce(
      signals, reinterpret_cast<void*>(rank_data_ptr),
      static_cast<size_t>(rank_data_bytes), static_cast<int>(rank), world_size,
      /*full_nvlink=*/false);
  return reinterpret_cast<int64_t>(ar);
}

void register_buffer(int64_t fa, const std::vector<int64_t>& ptrs) {
  auto* ar = reinterpret_cast<vllm::CustomAllreduce*>(fa);
  void* raw[8];
  for (size_t i = 0; i < ptrs.size(); ++i) {
    raw[i] = reinterpret_cast<void*>(ptrs[i]);
  }
  ar->register_buffer(raw);
}

void all_reduce_bf16(int64_t fa, int64_t inp, int64_t out, int64_t numel,
                     int64_t num_ctas, int64_t stream, int64_t mode) {
  auto* ar = reinterpret_cast<vllm::CustomAllreduce*>(fa);
  ar->allreduce<nv_bfloat16>(reinterpret_cast<cudaStream_t>(stream),
                             reinterpret_cast<nv_bfloat16*>(inp),
                             reinterpret_cast<nv_bfloat16*>(out),
                             static_cast<int>(numel), static_cast<int>(num_ctas),
                             /*threads=*/512, static_cast<int>(mode));
}

std::pair<std::vector<uint8_t>, std::vector<int64_t>> get_graph_meta(int64_t fa) {
  auto* ar = reinterpret_cast<vllm::CustomAllreduce*>(fa);
  auto [handles, offsets] = ar->get_graph_buffer_ipc_meta();
  std::vector<uint8_t> bytes(handles.begin(), handles.end());
  return {bytes, offsets};
}

void register_graph_buffers(int64_t fa,
                            const std::vector<std::vector<uint8_t>>& handles,
                            const std::vector<std::vector<int64_t>>& offsets) {
  auto* ar = reinterpret_cast<vllm::CustomAllreduce*>(fa);
  std::vector<std::string> raw;
  raw.reserve(handles.size());
  for (const auto& h : handles) {
    raw.emplace_back(h.begin(), h.end());
  }
  ar->register_graph_buffers(raw, offsets);
}

void dispose(int64_t fa) {
  delete reinterpret_cast<vllm::CustomAllreduce*>(fa);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.doc() = "C550 PCIe custom allreduce (patched workspace kernel)";
  m.def("alloc_bytes", &alloc_bytes);
  m.def("free_bytes", &free_bytes);
  m.def("zero_bytes", &zero_bytes);
  m.def("copy_bytes", &copy_bytes);
  m.def("ipc_get_handle", &ipc_get_handle);
  m.def("ipc_open", &ipc_open);
  m.def("ipc_close", &ipc_close);
  m.def("meta_size", &meta_size);
  m.def("init_ar", &init_ar);
  m.def("register_buffer", &register_buffer);
  m.def("all_reduce_bf16", &all_reduce_bf16, py::arg("fa"), py::arg("inp"),
        py::arg("out"), py::arg("numel"), py::arg("num_ctas"),
        py::arg("stream"), py::arg("mode") = 0);
  m.def("get_graph_meta", &get_graph_meta);
  m.def("register_graph_buffers", &register_graph_buffers);
  m.def("dispose", &dispose);
}
