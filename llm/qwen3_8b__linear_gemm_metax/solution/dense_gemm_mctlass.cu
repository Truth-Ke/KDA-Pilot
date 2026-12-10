// MCTlass Base dense BF16 GEMM for MetaX C500, bound to PyTorch.
//
// Route decision: MCTlassEx was checked first. /opt/maca/include/mctlassEx/
// mctlassEx.h exposes only ContiguousGrouped / GroupGemm / FuseMoe / Scaled
// descriptors -- no plain BF16 dense GEMM API -- so Ex has no exact match for
// this contract and MCTlass Base is used, per the MetaX routing rule.
//
// Specialization: the C500 group-MMA partial specialization is selected only
// for tile 128x128x128, LayoutA=RowMajor, LayoutB=ColumnMajor, half/bfloat16.
// Anything else silently selects the EMPTY primary MacaMmaMultistage, which
// compiles and computes nothing. The static_assert below turns that into a
// compile error instead of a fake pass.
//
// Layout matches torch F.linear exactly: A is (M,K) row-major, weight is
// (N,K) row-major which is logically (K,N) column-major, D is (M,N) row-major.
//
// Shape guards are enforced here because can_implement() unconditionally
// returns kSuccess on this kernel: it checks nothing. N%4 and K%8 are hard
// requirements of the vectorized epilogue/mainloop; violating them produces
// wrong tails or a GPU memory trap, not an error code.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

#include <mctlass/mctlass.h>
#include <mctlass/gemm/device/maca_gemm_grouped.h>
#include <mctlass/layout/matrix.h>
#include <mctlass/util/host_tensor.h>

#include <cstdio>
#include <mutex>
#include <vector>

namespace {

using Element = mctlass::bfloat16_t;

using Gemm = mctlass::gemm::device::MacaGemmGrouped<
    Element, mctlass::layout::RowMajor,
    Element, mctlass::layout::ColumnMajor,
    Element, mctlass::layout::RowMajor,
    float,
    mctlass::arch::OpClassTensorOp,
    mctlass::arch::Sm80,
    mctlass::gemm::GemmShape<128, 128, 128>,
    mctlass::gemm::GemmShape<64, 64, 128>,
    mctlass::gemm::GemmShape<16, 16, 16>,
    mctlass::epilogue::thread::LinearCombination<Element, 4, float, float>,
    mctlass::gemm::threadblock::GemmBatchedIdentityThreadblockSwizzle,
    2, 4, 4>;

// Fails at compile time if the empty primary template was selected.
static_assert(Gemm::GemmKernel::Mma::MacaSpecialTag,
              "selected MacaMmaMultistage is the empty primary template");

using LongIndex = mctlass::layout::RowMajor::Stride::LongIndex;

// One device-side metadata block, refreshed with a single async H2D copy per
// call. The grouped API otherwise wants seven separate small uploads, which
// dominates the cost at decode shapes (M=1).
struct DeviceMeta {
  mctlass::gemm::GemmCoord problem;
  Element* ptrs[4];   // A, B, C, D
  LongIndex ld[4];    // lda, ldb, ldc, ldd
};

// The DEVICE metadata block is safe to reuse: copy and kernel are enqueued on
// the same stream, so call N's copy cannot overtake call N-1's kernel.
//
// The HOST staging block is NOT. Overwriting one shared pinned block before the
// previous async H2D has drained retargets the previous launch. Measured: 9 of
// 10 shapes returned a WRONG result when two calls with different destinations
// were issued back-to-back without a sync. A benchmark that reuses identical
// tensors every iteration hides this; real eager serving does not.
//
// Fix: a ring of pinned blocks, each with its own completion event. Before
// reusing a slot we wait on its event, so a host write can never race an
// in-flight copy. With kMetaSlots slots the wait is already satisfied in
// practice, so this costs nothing measurable.
constexpr int kMetaSlots = 16;

struct Workspace {
  DeviceMeta* d_meta = nullptr;
  DeviceMeta* h_meta[kMetaSlots] = {};   // pinned ring
  mcEvent_t meta_done[kMetaSlots] = {};
  bool meta_used[kMetaSlots] = {};
  int next_slot = 0;
  void* d_workspace = nullptr;
  size_t workspace_bytes = 0;
  int device = -1;
};

Workspace& workspace(int device) {
  static Workspace ws[16];
  Workspace& w = ws[device];
  if (w.d_meta == nullptr) {
    mcMalloc(reinterpret_cast<void**>(&w.d_meta), sizeof(DeviceMeta));
    for (int i = 0; i < kMetaSlots; ++i) {
      mcMallocHost(reinterpret_cast<void**>(&w.h_meta[i]), sizeof(DeviceMeta));
      mcEventCreate(&w.meta_done[i]);
    }
    w.device = device;
  }
  return w;
}

// Fill the pinned metadata block and enqueue the single async H2D copy.
// Split out so probe_h2d() can time this step in isolation.
void fill_meta(Workspace& w, const torch::Tensor& x, const torch::Tensor& weight,
               const torch::Tensor& out, mctlass::gemm::GemmCoord& problem,
               mcStream_t stream) {
  const int K = static_cast<int>(x.size(1));
  const int N = static_cast<int>(weight.size(0));

  const int slot = w.next_slot;
  w.next_slot = (slot + 1) % kMetaSlots;
  // Wait for this slot's previous copy before overwriting it.
  if (w.meta_used[slot]) mcEventSynchronize(w.meta_done[slot]);
  w.meta_used[slot] = true;

  DeviceMeta* h = w.h_meta[slot];
  h->problem = problem;
  h->ptrs[0] = reinterpret_cast<Element*>(x.data_ptr());
  h->ptrs[1] = reinterpret_cast<Element*>(weight.data_ptr());
  h->ptrs[2] = reinterpret_cast<Element*>(out.data_ptr());
  h->ptrs[3] = reinterpret_cast<Element*>(out.data_ptr());
  h->ld[0] = K;
  h->ld[1] = K;
  h->ld[2] = N;
  h->ld[3] = N;
  mcMemcpyAsync(w.d_meta, h, sizeof(DeviceMeta), mcMemcpyHostToDevice, stream);
  mcEventRecord(w.meta_done[slot], stream);
}

// Everything linear_mctlass does per call EXCEPT run(). Shared verbatim by the
// production entry point and by probe_setup(), so the probe measures the real
// path instead of a re-implementation of it.
//
// Cost note (verified against the SDK headers, not assumed):
//   MacaGemmGroupedBase::get_workspace_size() returns 0
//     (/opt/maca/include/mctlass/gemm/device/maca_gemm_grouped_base.h:140)
//   ::precompute() returns kSuccess without touching the device (same file:102)
//   ::initialize() is host-only integer arithmetic for grid_x/grid_y plus a
//     host-side Params struct copy (same file:278-325). It issues NO MACA
//     runtime call: no mcMemcpy, no mcFuncSetAttribute, no kernel launch.
// So the only device-side work enqueued here is our own 80-byte metadata H2D.
void prepare(Workspace& w, const torch::Tensor& x, const torch::Tensor& weight,
             const torch::Tensor& out, Gemm& gemm, mcStream_t stream,
             mctlass::gemm::GemmCoord& problem) {
  fill_meta(w, x, weight, out, problem, stream);

  typename Gemm::EpilogueOutputOp::Params epilogue(1.0f, 0.0f);
  typename Gemm::Arguments args(
      &w.d_meta->problem, /*problem_count=*/1, /*threadblock_count=*/1, epilogue,
      &w.d_meta->ptrs[0], &w.d_meta->ptrs[1],
      &w.d_meta->ptrs[2], &w.d_meta->ptrs[3],
      &w.d_meta->ld[0], &w.d_meta->ld[1], &w.d_meta->ld[2], &w.d_meta->ld[3],
      &problem);

  size_t need = Gemm::get_workspace_size(args);
  if (need > w.workspace_bytes) {
    if (w.d_workspace) mcFree(w.d_workspace);
    mcMalloc(&w.d_workspace, need);
    w.workspace_bytes = need;
  }

  // can_implement() always returns kSuccess here; the real guards are the
  // TORCH_CHECK on mctlass_supported() in the callers.
  TORCH_CHECK(gemm.initialize(args, w.d_workspace, stream) == mctlass::Status::kSuccess,
              "mctlass initialize failed");
}

// Persistent operator for the run()-only probe. initialize() writes params_
// into the object, so run() can be replayed without re-initializing.
struct ProbeState {
  Gemm gemm;
};

ProbeState& probe_state(int device) {
  static ProbeState ps[16];
  return ps[device];
}

}  // namespace

bool mctlass_supported(int64_t M, int64_t N, int64_t K) {
  return N % 4 == 0 && K % 8 == 0 && M > 0;
}

void linear_mctlass(torch::Tensor x, torch::Tensor weight, torch::Tensor out) {
  const int M = static_cast<int>(x.size(0));
  const int K = static_cast<int>(x.size(1));
  const int N = static_cast<int>(weight.size(0));
  TORCH_CHECK(mctlass_supported(M, N, K), "unsupported shape for this specialization");

  Workspace& w = workspace(x.get_device());
  auto stream = at::cuda::getCurrentCUDAStream();
  mctlass::gemm::GemmCoord problem(M, N, K);

  Gemm gemm;
  prepare(w, x, weight, out, gemm, stream, problem);
  TORCH_CHECK(gemm.run(stream) == mctlass::Status::kSuccess, "mctlass run failed");
}

// ---------------------------------------------------------------------------
// Profiling probes. Additive: they do not alter linear_mctlass above. They
// exist to answer one question with data instead of assertion -- is the
// measured slowdown caused by the per-call initialize()/metadata upload, or by
// the kernel itself?
//
//   probe_h2d   : metadata fill + 80-byte async H2D only
//   probe_setup : probe_h2d + Arguments + get_workspace_size + initialize()
//   probe_run   : run() only, on the object probe_setup last initialized
//   probe_full  : probe_setup + probe_run (must match linear_mctlass)
// ---------------------------------------------------------------------------

void probe_h2d(torch::Tensor x, torch::Tensor weight, torch::Tensor out) {
  const int M = static_cast<int>(x.size(0));
  const int K = static_cast<int>(x.size(1));
  const int N = static_cast<int>(weight.size(0));
  TORCH_CHECK(mctlass_supported(M, N, K), "unsupported shape for this specialization");
  Workspace& w = workspace(x.get_device());
  mctlass::gemm::GemmCoord problem(M, N, K);
  fill_meta(w, x, weight, out, problem, at::cuda::getCurrentCUDAStream());
}

void probe_setup(torch::Tensor x, torch::Tensor weight, torch::Tensor out) {
  const int M = static_cast<int>(x.size(0));
  const int K = static_cast<int>(x.size(1));
  const int N = static_cast<int>(weight.size(0));
  TORCH_CHECK(mctlass_supported(M, N, K), "unsupported shape for this specialization");
  Workspace& w = workspace(x.get_device());
  auto stream = at::cuda::getCurrentCUDAStream();
  mctlass::gemm::GemmCoord problem(M, N, K);
  prepare(w, x, weight, out, probe_state(x.get_device()).gemm, stream, problem);
}

void probe_run() {
  auto stream = at::cuda::getCurrentCUDAStream();
  Gemm& gemm = probe_state(at::cuda::current_device()).gemm;
  TORCH_CHECK(gemm.run(stream) == mctlass::Status::kSuccess, "mctlass run failed");
}

void probe_full(torch::Tensor x, torch::Tensor weight, torch::Tensor out) {
  probe_setup(x, weight, out);
  probe_run();
}

// Facts read out of the INSTANTIATED type, not from a comment or a guess.
std::vector<int64_t> probe_kernel_info() {
  using K = Gemm::GemmKernel;
  return {K::ThreadblockShape::kM, K::ThreadblockShape::kN, K::ThreadblockShape::kK,
          K::WarpShape::kM, K::WarpShape::kN, K::WarpShape::kK,
          K::kThreadCount, static_cast<int64_t>(K::Mma::MacaSpecialTag)};
}

// Grid actually launched by MacaGemmGroupedBase::run(), mirrored from
// /opt/maca/include/mctlass/gemm/device/maca_gemm_grouped_base.h:286-287,309,335
// for problem_count == 1:
//   grid_x = ceil(N / kTileN), grid_y = ceil(M / kTileM), grid_z = 1
// This is host arithmetic, NOT a device measurement; it is reported as such.
std::vector<int64_t> probe_grid(int64_t M, int64_t N, int64_t K) {
  const int64_t tM = Gemm::GemmKernel::ThreadblockShape::kM;
  const int64_t tN = Gemm::GemmKernel::ThreadblockShape::kN;
  return {(N + tN - 1) / tN, (M + tM - 1) / tM, 1};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("linear_mctlass", &linear_mctlass, "MCTlass Base dense BF16 linear (C500)");
  m.def("mctlass_supported", &mctlass_supported, "shape guard for this specialization");
  m.def("probe_h2d", &probe_h2d, "metadata fill + async H2D only");
  m.def("probe_setup", &probe_setup, "per-call setup incl. initialize(), no run()");
  m.def("probe_run", &probe_run, "run() only on the last initialized operator");
  m.def("probe_full", &probe_full, "setup + run, must match linear_mctlass");
  m.def("probe_kernel_info", &probe_kernel_info, "tile/warp/threads/special-tag of the instantiated kernel");
  m.def("probe_grid", &probe_grid, "host-side mirror of the launched grid");
}