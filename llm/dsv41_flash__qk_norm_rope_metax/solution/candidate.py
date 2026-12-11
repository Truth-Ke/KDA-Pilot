"""Candidate: fused Q RoPE + KV RMSNorm/RoPE/paged-store for DSV4.1 on C550.

Deployed chain per layer on MACA (verified from the running 0.5.22 tree,
config `deepseek_v41_text` => `q_head_norm = False`, kv-cache dtype bf16,
TP8, decode runs `SGLANG_OPT_USE_MULTI_STREAM_OVERLAP=1`):

  current stream (Q chain, critical path):
    1. `sgl_kernel.rmsnorm` on `q_lora [M, 1280]`
    2. `per_token_quant_int8` on the normed `q_lora` (int8 GEMM input)
    3. `fused_rope_inplace(q[..., -64:], ...)`      (JIT `rope.cuh`,
       warp per (token, head), GPT-J interleaved RoPE, in place)
  stream_kv (overlapped):
    4. `kv.contiguous()`        (kv is a stride-1792 slice of fused wqkv_a)
    5. `fused_norm_rope_inplace(kv, kv_weight, ...)` (JIT `fused_norm_rope.cuh`,
       weighted RMSNorm + RoPE)
    6. `_set_k_bf16_triton_kernel` paged bf16 store

The candidate fuses (3)(4)(5)(6) into one Triton launch (Q rope + KV
norm+rope+store, reading the stride-1792 kv directly) and (1)(2) into a
second one.

Deployed rounding points reproduced exactly: the KV normed row is rounded to
bf16 before the RoPE multiply (the deployed kernel stashes it as bf16), and
the RoPE outputs are fp32 complex multiplies rounded to bf16.

Dispatch is guarded: any shape/dtype/stride outside the verified matrix
returns False and the caller must use the deployed path.
"""

from __future__ import annotations

import os
import sys

import torch
import triton
import triton.language as tl

HEAD_DIM = 512
ROPE_DIM = 64
NUM_HEADS_TP8 = 8
Q_LORA_RANK = 1280

def _env_int(name: str, default=None):
    v = os.environ.get(name)
    if v is None or v.strip() == "":
        return default
    return int(v)


_DEFAULT_NUM_WARPS = _env_int("QK_CAND_NUM_WARPS", 1)
_KV_WARPS_ENV = _env_int("QK_CAND_NUM_WARPS")
_KV_BM_ENV = _env_int("QK_CAND_KV_BM")
_KV_TILE_M_ENV = _env_int("QK_CAND_KV_TILE_M")
_KV_TILE_WARPS_ENV = _env_int("QK_CAND_KV_TILE_WARPS")
_QLORA_WARPS_ENV = _env_int("QK_CAND_QLORA_WARPS")
_QLORA_BM_ENV = _env_int("QK_CAND_QLORA_BM")
_DEFAULT_FUSE_Q = os.environ.get("QK_CAND_FUSE_Q", "1") == "1"
_DEFAULT_WRITE_BACK = os.environ.get("QK_CAND_WRITE_BACK", "0") == "1"
_QLORA_WARPS = _QLORA_WARPS_ENV or 0  # 0 = auto
_KV_BM = _KV_BM_ENV or 0  # 0 = auto
_QLORA_BM = _QLORA_BM_ENV or 0  # 0 = auto
_CONTIG_MIN_M = int(os.environ.get("QK_CAND_CONTIG_MIN_M", "256"))
_KV_TILE_M = _KV_TILE_M_ENV or 0  # 0 = auto (1024)
_KV_TILE_WARPS = _KV_TILE_WARPS_ENV or 0  # 0 = auto
# Explicit shape-guarded dispatch (deliverable per user guidance). The guard
# is a token-count allowlist: "1-60,1024,4096". Empty means "no guard
# configured" (the historical behavior); a deployment sets it to the
# measured-good set from docs/dispatch_table.md. Shapes outside the list fall
# back to the deployed kernels (callers must honor the False return).
_KV_IMPL = os.environ.get("QK_CAND_KV_IMPL", "triton").lower()
# Measured-best native (C++) shapes: m -> block warps (docs/results.md).
# 8368 is the real GSP first-prefill chunk (measured in the Gate 3 window);
# it is dispatched once the run_005 sweep validates it.
_CXX_SHAPES = {4096: 2, 8192: 8, 8368: 8}
_cxx_mod = None
_ALLOWED_M = os.environ.get("QK_CAND_ALLOWED_M", "")
_ALLOWED_M_KV = os.environ.get("QK_CAND_ALLOWED_M_KV", "") or _ALLOWED_M
_ALLOWED_M_QLORA = os.environ.get("QK_CAND_ALLOWED_M_QLORA", "") or _ALLOWED_M
_DEBUG = os.environ.get("QK_CAND_DEBUG", "0") == "1"
_STATS = os.environ.get("QK_CAND_STATS", "0") == "1"
_dbg_done = False
_stats_total = 0
_stats_class = {}
_stats_hit_m = {}


def _debug_note(m: int, impl: str) -> None:
    """One line to stderr when the candidate actually launches (QK_CAND_DEBUG=1).

    Used in the Gate 3 window to prove activation in the served process; it
    has no effect unless the env var is set.
    """
    global _dbg_done
    if _DEBUG and not _dbg_done:
        _dbg_done = True
        print(f"[qk_cand] ACTIVE m={m} impl={impl}", file=sys.stderr, flush=True)


def _stat(m: int, what: str) -> None:
    """Per-call hit/fallback counter (QK_CAND_STATS=1, Gate 3 activation proof).

    Prints the first occurrence of every (what, m) and a compact summary
    every 512 calls; off by default and cheap when off.
    """
    global _stats_total
    if not _STATS:
        return
    _stats_total += 1
    _stats_class[what] = _stats_class.get(what, 0) + 1
    if what.startswith("hit"):
        _stats_hit_m[m] = _stats_hit_m.get(m, 0) + 1
    if _stats_class[what] == 1:
        print(f"[qk_cand] {what} m={m}", file=sys.stderr, flush=True)
    if _stats_total % 512 == 0:
        print(f"[qk_cand] stats total={_stats_total} "
              f"class={dict(sorted(_stats_class.items()))} "
              f"hit_m={dict(sorted(_stats_hit_m.items()))}",
              file=sys.stderr, flush=True)


def _cxx_ready():
    """Lazy-load the env-gated C++ prototype; False disables it."""
    global _cxx_mod
    if _cxx_mod is None:
        try:
            from csrc import kv_cxx
            kv_cxx.load()
            _cxx_mod = kv_cxx
        except Exception as exc:  # noqa: BLE001 - fall back to Triton
            print(f"candidate: cxx KV path unavailable ({type(exc).__name__}: "
                  f"{exc}); using Triton")
            _cxx_mod = False
    return _cxx_mod


def kv_dispatch(m: int) -> tuple[str, int, int]:
    """Measured dispatch: row kernel for decode, 2D tile for prefill sizes."""
    if _KV_TILE_M_ENV is not None:
        tile_m = int(_KV_TILE_M_ENV)
    else:
        tile_m = 1024
    if m >= tile_m and tile_m > 0:
        bm = int(_KV_BM_ENV) if _KV_BM_ENV else 4
        if _KV_TILE_WARPS_ENV:
            warps = int(_KV_TILE_WARPS_ENV)
        else:
            warps = 2 if m < 4096 else 1
        return "tile", bm, warps
    bm = int(_KV_BM_ENV) if _KV_BM_ENV else 1
    warps = int(_KV_WARPS_ENV) if _KV_WARPS_ENV else 1
    return "row", bm, warps


def qlora_dispatch(m: int) -> tuple[str, int, int]:
    """Measured dispatch: serial row kernel at decode, 2D tile at prefill."""
    if _QLORA_BM_ENV:
        bm = int(_QLORA_BM_ENV)
        warps = int(_QLORA_WARPS_ENV) if _QLORA_WARPS_ENV else 4
        return ("tile" if bm > 1 else "row"), bm, warps
    if _QLORA_WARPS_ENV:
        return ("tile" if _QLORA_BM and int(_QLORA_BM) > 1 else "row"), \
            (int(_QLORA_BM) if _QLORA_BM else 1), int(_QLORA_WARPS_ENV)
    if m > 2048:
        return "tile", 8, 4
    if m <= 256:
        return "row", 1, 4
    return "row", 1, 2


def _parse_allowed(expr: str, m: int) -> bool:
    """Token-count allowlist: "8,16", "1-60,1024"; "none" disables."""
    if not expr:
        return True
    if expr.strip().lower() == "none":
        return False
    for part in expr.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            if int(lo) <= m <= int(hi):
                return True
        elif int(part) == m:
            return True
    return False


def _m_allowed(m: int) -> bool:
    return _parse_allowed(_ALLOWED_M, m)


def kv_allowed(m: int) -> bool:
    """Explicit dispatch: is the KV candidate measured-good at this M?"""
    return _parse_allowed(_ALLOWED_M_KV, m)


def qlora_allowed(m: int) -> bool:
    return _parse_allowed(_ALLOWED_M_QLORA, m)


@triton.jit
def _rope_pairs(a, b, cos_ptr, sin_ptr, RD: tl.constexpr):
    """GPT-J interleaved RoPE on pair (a,b) = (x[2j], x[2j+1]) in fp32."""
    de = tl.arange(0, RD // 2) * 2
    c = tl.load(cos_ptr + de)
    s = tl.load(sin_ptr + de + 1)
    out_a = a * c - b * s
    out_b = a * s + b * c
    return out_a, out_b


@triton.jit
def _qk_rope_store_kernel(
    q_ptr,
    kv_ptr,
    kv_weight_ptr,
    cos_ptr,
    pos_ptr,
    swa_cache_ptr,
    swa_loc_ptr,
    M,
    q_m_stride,
    q_h_stride,
    kv_m_stride,
    cos_t_stride,
    swa_numel_per_page,
    q_eps,
    H: tl.constexpr,
    HD: tl.constexpr,
    RD: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    HAS_STORE: tl.constexpr,
    DO_Q: tl.constexpr,
    DO_KV: tl.constexpr,
    WRITE_BACK: tl.constexpr,
    KV_BM: tl.constexpr,
    CONTIG: tl.constexpr,
):
    m = tl.program_id(0)
    h = tl.program_id(1)
    if m >= M:
        return
    de = tl.arange(0, RD // 2) * 2
    pos = tl.load(pos_ptr + m)

    if h < H:
        # Q: RoPE only (q_head_norm=False on V4.1; deployed writes in place).
        if DO_Q:
            tail = q_ptr + m * q_m_stride + h * q_h_stride + (HD - RD)
            a = tl.load(tail + de).to(tl.float32)
            b = tl.load(tail + de + 1).to(tl.float32)
            out_a, out_b = _rope_pairs(
                a, b, cos_ptr + pos * cos_t_stride, cos_ptr + pos * cos_t_stride, RD
            )
            tl.store(tail + de, out_a.to(tl.bfloat16))
            tl.store(tail + de + 1, out_b.to(tl.bfloat16))
    elif DO_KV:
        # KV: weighted RMSNorm + RoPE + in-place write + paged store.
        # KV_BM tokens per program (tiling in the token dimension).
        offs = tl.arange(0, HD)
        for i in tl.static_range(KV_BM):
            mm = m * KV_BM + i
            if mm < M:
                _kv_row(kv_ptr, kv_weight_ptr, cos_ptr, pos_ptr, swa_cache_ptr,
                        swa_loc_ptr, mm, kv_m_stride, cos_t_stride,
                        swa_numel_per_page, q_eps, offs, de, HD, RD,
                        PAGE_SIZE, HAS_STORE, WRITE_BACK, CONTIG)


@triton.jit
def _kv_row(kv_ptr, kv_weight_ptr, cos_ptr, pos_ptr, swa_cache_ptr,
            swa_loc_ptr, mm, kv_m_stride, cos_t_stride, swa_numel_per_page,
            q_eps, offs, de, HD: tl.constexpr, RD: tl.constexpr,
            PAGE_SIZE: tl.constexpr, HAS_STORE: tl.constexpr,
            WRITE_BACK: tl.constexpr, CONTIG: tl.constexpr):
    if True:
        pos = tl.load(pos_ptr + mm)
        in_base = kv_ptr + mm * kv_m_stride
        x = tl.load(in_base + offs).to(tl.float32)
        w = tl.load(kv_weight_ptr + offs).to(tl.float32)
        inv = tl.math.rsqrt(tl.sum(x * x, axis=0) / HD + q_eps)
        yb = (x * inv * w).to(tl.bfloat16)
        if CONTIG:
            # Contiguous 64-wide tail: one vectorized load, split even/odd
            # pairs, join the roped pairs back into one contiguous store.
            # Wins at prefill chunk sizes; decode keeps the stride-2 path.
            d64 = tl.arange(0, RD)
            t = tl.load(in_base + (HD - RD) + d64).to(tl.float32)
            wt = tl.load(kv_weight_ptr + (HD - RD) + d64).to(tl.float32)
            yt = (t * inv * wt).to(tl.bfloat16).to(tl.float32)
            a, b = tl.split(tl.reshape(yt, (RD // 2, 2)))
            cs = tl.load(cos_ptr + pos * cos_t_stride + d64)
            c, s = tl.split(tl.reshape(cs, (RD // 2, 2)))
            out_a = (a * c - b * s).to(tl.bfloat16)
            out_b = (a * s + b * c).to(tl.bfloat16)
            tail = tl.reshape(tl.join(out_a, out_b), (RD,))
            if WRITE_BACK:
                tl.store(in_base + offs, yb)
                tl.debug_barrier()
                tl.store(in_base + (HD - RD) + d64, tail)
            if HAS_STORE:
                loc = tl.load(swa_loc_ptr + mm)
                if loc >= 0:
                    page = loc // PAGE_SIZE
                    off = (loc % PAGE_SIZE) * HD
                    cache_base = swa_cache_ptr + page * swa_numel_per_page + off
                    tl.store(cache_base + offs, yb)
                    tl.debug_barrier()
                    tl.store(cache_base + (HD - RD) + d64, tail)
        else:
            ta = tl.load(in_base + (HD - RD) + de).to(tl.float32)
            tb = tl.load(in_base + (HD - RD) + de + 1).to(tl.float32)
            wa = tl.load(kv_weight_ptr + (HD - RD) + de).to(tl.float32)
            wb = tl.load(kv_weight_ptr + (HD - RD) + de + 1).to(tl.float32)
            a = (ta * inv * wa).to(tl.bfloat16).to(tl.float32)
            b = (tb * inv * wb).to(tl.bfloat16).to(tl.float32)
            out_a, out_b = _rope_pairs(
                a, b, cos_ptr + pos * cos_t_stride, cos_ptr + pos * cos_t_stride, RD
            )
            out_a = out_a.to(tl.bfloat16)
            out_b = out_b.to(tl.bfloat16)
            if WRITE_BACK:
                tl.store(in_base + offs, yb)
                tl.debug_barrier()
                tl.store(in_base + (HD - RD) + de, out_a)
                tl.store(in_base + (HD - RD) + de + 1, out_b)
            if HAS_STORE:
                loc = tl.load(swa_loc_ptr + mm)
                if loc >= 0:
                    page = loc // PAGE_SIZE
                    off = (loc % PAGE_SIZE) * HD
                    cache_base = swa_cache_ptr + page * swa_numel_per_page + off
                    tl.store(cache_base + offs, yb)
                    tl.debug_barrier()
                    tl.store(cache_base + (HD - RD) + de, out_a)
                    tl.store(cache_base + (HD - RD) + de + 1, out_b)


@triton.jit
def _noop_kernel(x_ptr, N):
    """Minimal real launch with the measured grid: one fp32 store per program."""
    pid = tl.program_id(0)
    if pid >= N:
        return
    tl.store(x_ptr + pid, 0.0)


def noop_launch(x: torch.Tensor, grid: int, num_warps: int | None = None) -> None:
    _noop_kernel[(grid,)](x, grid, num_warps=num_warps or _DEFAULT_NUM_WARPS)


@triton.jit
def _rmsnorm_quant_int8_row_kernel(
    x_ptr, w_ptr, xq_ptr, scale_ptr, M, eps,
    N: tl.constexpr, BM: tl.constexpr,
):
    """Serial split-block RMSNorm+quant (best at decode sizes)."""
    base_row = tl.program_id(0) * BM
    o1 = tl.arange(0, 1024)
    o2 = 1024 + tl.arange(0, 256)
    w1 = tl.load(w_ptr + o1).to(tl.float32)
    w2 = tl.load(w_ptr + o2).to(tl.float32)
    for i in tl.static_range(BM):
        row = base_row + i
        if row < M:
            x1 = tl.load(x_ptr + row * N + o1).to(tl.float32)
            x2 = tl.load(x_ptr + row * N + o2).to(tl.float32)
            ss = tl.sum(x1 * x1, axis=0) + tl.sum(x2 * x2, axis=0)
            nf = tl.math.rsqrt(ss / N + eps)
            y1 = (x1 * nf * w1).to(tl.bfloat16).to(tl.float32)
            y2 = (x2 * nf * w2).to(tl.bfloat16).to(tl.float32)
            amax = tl.maximum(
                tl.maximum(tl.max(tl.abs(y1), axis=0), tl.max(tl.abs(y2), axis=0)),
                1e-10)
            q1 = tl.extra.cuda.libdevice.round(y1 * (127.0 / amax)).to(tl.int8)
            q2 = tl.extra.cuda.libdevice.round(y2 * (127.0 / amax)).to(tl.int8)
            tl.store(xq_ptr + row * N + o1, q1)
            tl.store(xq_ptr + row * N + o2, q2)
            tl.store(scale_ptr + row, amax / 127.0)


@triton.jit
def _kv_tile_kernel(
    kv_ptr,
    kv_weight_ptr,
    cos_ptr,
    pos_ptr,
    swa_cache_ptr,
    swa_loc_ptr,
    M,
    kv_m_stride,
    cos_t_stride,
    swa_numel_per_page,
    eps,
    BM: tl.constexpr,
    HD: tl.constexpr,
    RD: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    WRITE_BACK: tl.constexpr,
):
    """2D-tiled KV norm+RoPE+paged store: BM rows per program, weight shared."""
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    rmask = rows < M
    offs = tl.arange(0, HD)
    d64 = tl.arange(0, RD)
    w = tl.load(kv_weight_ptr + offs).to(tl.float32)
    wt = tl.load(kv_weight_ptr + (HD - RD) + d64).to(tl.float32)
    base = rows[:, None] * kv_m_stride
    x = tl.load(kv_ptr + base + offs[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
    ss = tl.sum(x * x, axis=1)
    inv = tl.math.rsqrt(ss / HD + eps)
    yb = (x * inv[:, None] * w[None, :]).to(tl.bfloat16)
    yf = yb.to(tl.float32)
    t = tl.load(kv_ptr + base + (HD - RD) + d64[None, :],
                mask=rmask[:, None], other=0.0).to(tl.float32)
    yt = (t * inv[:, None] * wt[None, :]).to(tl.bfloat16).to(tl.float32)
    yt2 = tl.reshape(yt, (BM, RD // 2, 2))
    a, b = tl.split(yt2)
    pos = tl.load(pos_ptr + rows, mask=rmask, other=0)
    cs = tl.load(cos_ptr + pos[:, None] * cos_t_stride + d64[None, :],
                 mask=rmask[:, None], other=0.0)
    cs2 = tl.reshape(cs, (BM, RD // 2, 2))
    c, sn = tl.split(cs2)
    out_a = (a * c - b * sn).to(tl.bfloat16)
    out_b = (a * sn + b * c).to(tl.bfloat16)
    tail = tl.reshape(tl.join(out_a, out_b), (BM, RD))
    if WRITE_BACK:
        tl.store(kv_ptr + base + offs[None, :], yb, mask=rmask[:, None])
        tl.debug_barrier()
        tl.store(kv_ptr + base + (HD - RD) + d64[None, :], tail, mask=rmask[:, None])
    loc = tl.load(swa_loc_ptr + rows, mask=rmask, other=-1)
    smask = rmask & (loc >= 0)
    page = loc // PAGE_SIZE
    off = (loc % PAGE_SIZE) * HD
    cbase = page[:, None] * swa_numel_per_page + off[:, None]
    # Masked prefix store + roped tail store (no overlap, no barrier, one
    # fewer tail-row write than the full-row+overwrite scheme).
    tl.store(swa_cache_ptr + cbase + offs[None, :], yb,
             mask=smask[:, None] & (offs < (HD - RD))[None, :])
    tl.store(swa_cache_ptr + cbase + (HD - RD) + d64[None, :], tail,
             mask=smask[:, None])


@triton.jit
def _rmsnorm_quant_int8_kernel(
    x_ptr,
    w_ptr,
    xq_ptr,
    scale_ptr,
    M,
    eps,
    N: tl.constexpr,
    BM: tl.constexpr,
):
    """2D-tiled RMSNorm + per-token int8 quant.

    Q_LORA_RANK = 1280 = 1024 + 256: two unmasked power-of-two blocks, so
    every load/store vectorizes. BM rows per program with the weight loaded
    once; axis-1 reductions run per row across the program's warps.
    """
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    rmask = rows < M
    o1 = tl.arange(0, 1024)
    o2 = 1024 + tl.arange(0, 256)
    w1 = tl.load(w_ptr + o1).to(tl.float32)
    w2 = tl.load(w_ptr + o2).to(tl.float32)
    base = rows[:, None] * N
    x1 = tl.load(x_ptr + base + o1[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
    x2 = tl.load(x_ptr + base + o2[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
    ss = tl.sum(x1 * x1, axis=1) + tl.sum(x2 * x2, axis=1)
    nf = tl.math.rsqrt(ss / N + eps)
    y1 = (x1 * nf[:, None] * w1[None, :]).to(tl.bfloat16).to(tl.float32)
    y2 = (x2 * nf[:, None] * w2[None, :]).to(tl.bfloat16).to(tl.float32)
    amax = tl.maximum(
        tl.maximum(tl.max(tl.abs(y1), axis=1), tl.max(tl.abs(y2), axis=1)),
        1e-10)
    q1 = tl.extra.cuda.libdevice.round(y1 * (127.0 / amax)[:, None]).to(tl.int8)
    q2 = tl.extra.cuda.libdevice.round(y2 * (127.0 / amax)[:, None]).to(tl.int8)
    tl.store(xq_ptr + base + o1[None, :], q1, mask=rmask[:, None])
    tl.store(xq_ptr + base + o2[None, :], q2, mask=rmask[:, None])
    tl.store(scale_ptr + rows, amax / 127.0, mask=rmask)


def _check_common(q, kv, kv_weight, cos_sin, positions):
    if not q.is_cuda:
        return False
    if q.dtype != torch.bfloat16 or kv.dtype != torch.bfloat16:
        return False
    if kv_weight.dtype != torch.bfloat16:
        return False
    if q.shape[-1] != HEAD_DIM or kv.shape[-1] != HEAD_DIM:
        return False
    if kv_weight.numel() != HEAD_DIM:
        return False
    if q.stride(-1) != 1 or kv.stride(-1) != 1:
        return False
    if cos_sin.dtype != torch.float32 or cos_sin.shape[-1] != ROPE_DIM:
        return False
    if not cos_sin.is_contiguous():
        return False
    if positions.dtype not in (torch.int64, torch.int32):
        return False
    return True


def fused_qk_rope_store(
    q: torch.Tensor,
    kv: torch.Tensor,
    kv_weight: torch.Tensor,
    eps: float,
    cos_sin: torch.Tensor,
    positions: torch.Tensor,
    swa_cache: torch.Tensor | None = None,
    swa_loc: torch.Tensor | None = None,
    page_size: int = 128,
    num_warps: int | None = None,
    fuse_q: bool | None = None,
    do_q: bool = True,
) -> bool:
    """Fused per-layer Q RoPE + KV norm/RoPE/store. Returns False off-guard.

    ``q`` is ``[M, H, 512]`` bf16 with a contiguous last dim (token/head
    strides free); the RoPE tail is written in place, like the deployed
    `fused_rope_inplace`. ``kv`` is ``[M, 512]`` bf16, may be a strided slice
    (production row stride 1792) and is normalized+rotated in place.
    ``swa_cache``/``swa_loc`` enable the paged bf16 store.
    """
    if not _check_common(q, kv, kv_weight, cos_sin, positions):
        return False
    m = q.shape[0]
    if kv.shape[0] != m or positions.numel() != m or q.shape[1] != NUM_HEADS_TP8:
        return False
    has_store = swa_cache is not None and swa_loc is not None
    if has_store:
        if swa_cache.dtype != torch.bfloat16 or swa_cache.dim() != 2:
            return False
        if swa_loc.numel() != m or swa_loc.dtype not in (torch.int64, torch.int32):
            return False
        if not swa_loc.is_contiguous() or not swa_cache.is_contiguous():
            return False
        if (page_size & (page_size - 1)) != 0:
            return False
        if swa_cache.shape[1] != page_size * HEAD_DIM:
            return False
    if m == 0:
        return True
    if fuse_q is None:
        fuse_q = _DEFAULT_FUSE_Q
    if not fuse_q:
        # Q RoPE as its own launch, then the KV program alone.
        _qk_rope_store_kernel[(m, q.shape[1] + 1)](
            q, kv, kv_weight, cos_sin, positions,
            swa_cache if has_store else q, swa_loc if has_store else positions,
            m, q.stride(0), q.stride(1), kv.stride(0), cos_sin.stride(0),
            swa_cache.shape[1] if has_store else 1, float(eps),
            H=q.shape[1], HD=HEAD_DIM, RD=ROPE_DIM, PAGE_SIZE=page_size,
            HAS_STORE=False, DO_Q=True, DO_KV=False, WRITE_BACK=False, KV_BM=1,
            CONTIG=False, num_warps=num_warps or _DEFAULT_NUM_WARPS,
        )
        _qk_rope_store_kernel[(m, q.shape[1] + 1)](
            q, kv, kv_weight, cos_sin, positions,
            swa_cache if has_store else q, swa_loc if has_store else positions,
            m, q.stride(0), q.stride(1), kv.stride(0), cos_sin.stride(0),
            swa_cache.shape[1] if has_store else 1, float(eps),
            H=q.shape[1], HD=HEAD_DIM, RD=ROPE_DIM, PAGE_SIZE=page_size,
            HAS_STORE=has_store, DO_Q=False, DO_KV=True, WRITE_BACK=write_back, KV_BM=1,
            CONTIG=False, num_warps=num_warps or _DEFAULT_NUM_WARPS,
        )
        return True
    _qk_rope_store_kernel[(m, q.shape[1] + 1)](
        q, kv, kv_weight, cos_sin, positions,
        swa_cache if has_store else q, swa_loc if has_store else positions,
        m, q.stride(0), q.stride(1), kv.stride(0), cos_sin.stride(0),
        swa_cache.shape[1] if has_store else 1, float(eps),
        H=q.shape[1], HD=HEAD_DIM, RD=ROPE_DIM, PAGE_SIZE=page_size,
        HAS_STORE=has_store, DO_Q=do_q, DO_KV=True, WRITE_BACK=True, KV_BM=1,
        CONTIG=False, num_warps=num_warps or _DEFAULT_NUM_WARPS,
    )
    return True


def rmsnorm_quant_int8(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    out_q: torch.Tensor | None = None,
    out_scale: torch.Tensor | None = None,
    num_warps: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Fused RMSNorm + per-token int8 quant, matching the deployed pair.

    Deployed: ``sgl_kernel.rmsnorm`` (bf16 out) then
    ``per_token_quant_int8`` (round(y * 127/absmax), scale=absmax/127,
    absmax clamped at 1e-10). Returns ``(xq, scale)`` or None outside the
    guard; outputs are allocated when not supplied (the deployed pair does).
    """
    if not x.is_cuda or x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        return None
    if x.shape[-1] != Q_LORA_RANK or weight.numel() != Q_LORA_RANK:
        return None
    if not x.is_contiguous():
        return None
    m = x.numel() // Q_LORA_RANK
    if not qlora_allowed(m):
        return None
    if out_q is None:
        out_q = torch.empty_like(x, dtype=torch.int8)
    if out_scale is None:
        out_scale = torch.empty((m,), device=x.device, dtype=torch.float32)
    if m == 0:
        return out_q, out_scale
    mode, bm, warps = qlora_dispatch(m)
    if num_warps is not None:
        warps = num_warps
    kern = _rmsnorm_quant_int8_row_kernel if mode == "row" else _rmsnorm_quant_int8_kernel
    kern[(triton.cdiv(m, bm),)](
        x, weight, out_q, out_scale, m, float(eps),
        N=Q_LORA_RANK, BM=bm, num_warps=warps,
    )
    return out_q, out_scale


def q_rope(
    q: torch.Tensor,
    cos_sin: torch.Tensor,
    positions: torch.Tensor,
    num_warps: int | None = None,
) -> bool:
    """Q RoPE only (same launch shape as the deployed `fused_rope_inplace`).

    Entry point for an env-gated serving integration at the
    `_compute_q_b` call site; returns False off-guard.
    """
    m = q.shape[0]
    if not _m_allowed(m):
        return False
    if not q.is_cuda or q.dtype != torch.bfloat16 or q.shape[-1] != HEAD_DIM:
        return False
    if q.shape[1] != NUM_HEADS_TP8 or q.stride(-1) != 1:
        return False
    if positions.numel() != m or cos_sin.shape[-1] != ROPE_DIM:
        return False
    if m == 0:
        return True
    _qk_rope_store_kernel[(m, q.shape[1] + 1)](
        q, q, q, cos_sin, positions, q, positions,
        m, q.stride(0), q.stride(1), 0, cos_sin.stride(0), 1, 0.0,
        H=q.shape[1], HD=HEAD_DIM, RD=ROPE_DIM, PAGE_SIZE=64,
        HAS_STORE=False, DO_Q=True, DO_KV=False, WRITE_BACK=False, KV_BM=1,
        CONTIG=False, num_warps=num_warps or _DEFAULT_NUM_WARPS,
    )
    return True


def kv_norm_rope_store(
    kv: torch.Tensor,
    kv_weight: torch.Tensor,
    eps: float,
    cos_sin: torch.Tensor,
    positions: torch.Tensor,
    swa_cache: torch.Tensor,
    swa_loc: torch.Tensor,
    page_size: int = 128,
    num_warps: int | None = None,
    write_back: bool | None = None,
) -> bool:
    """KV weighted norm+RoPE+paged store only (no Q work).

    Entry point for an env-gated serving integration at
    `set_swa_key_buffer_radix_fused_norm_rope`'s bf16 branch; returns False
    off-guard so the caller can fall back to the deployed chain.
    """
    m = kv.shape[0]
    if not kv_allowed(m):
        _stat(m, "fallback_guard")
        return False
    if not kv.is_cuda or kv.dtype != torch.bfloat16 or kv.shape[-1] != HEAD_DIM:
        _stat(m, "fallback_dtype")
        return False
    if kv.stride(-1) != 1 or kv_weight.numel() != HEAD_DIM:
        _stat(m, "fallback_layout")
        return False
    if positions.numel() != m or cos_sin.shape[-1] != ROPE_DIM:
        _stat(m, "fallback_positions")
        return False
    if swa_cache.dtype != torch.bfloat16 or swa_cache.shape[1] != page_size * HEAD_DIM:
        _stat(m, "fallback_cache")
        return False
    if swa_loc.numel() != m:
        _stat(m, "fallback_loc")
        return False
    if m == 0:
        return True
    if write_back is None:
        write_back = _DEFAULT_WRITE_BACK
    if (_KV_IMPL in ("auto", "cxx") and m in _CXX_SHAPES
            and positions.dtype == torch.int64
            and swa_loc.dtype in (torch.int32, torch.int64)):
        mod = _cxx_ready()
        if mod is not None and mod is not False:
            mod.kv_norm_rope_store_cxx(
                kv, kv_weight, float(eps), cos_sin, positions, swa_cache,
                swa_loc, int(page_size), bool(write_back),
                int(_CXX_SHAPES[m]))
            _debug_note(m, "cxx")
            _stat(m, "hit_cxx")
            return True
    # H=0 makes every program take the KV branch: grid (M,1), no no-op
    # programs (the old (M, H+1) grid wasted 8 of 9 programs per token).
    kv_mode, kv_bm, kv_warps = kv_dispatch(m)
    if num_warps is not None:
        kv_warps = num_warps
    if kv_mode == "tile":
        bm = kv_bm
        _kv_tile_kernel[(triton.cdiv(m, bm),)](
            kv, kv_weight, cos_sin, positions, swa_cache, swa_loc,
            m, kv.stride(0), cos_sin.stride(0), swa_cache.shape[1],
            float(eps), BM=bm, HD=HEAD_DIM, RD=ROPE_DIM,
            PAGE_SIZE=page_size, WRITE_BACK=write_back,
            num_warps=kv_warps,
        )
        _debug_note(m, "triton-tile")
        _stat(m, "hit_triton")
        return True
    bm = kv_bm
    _qk_rope_store_kernel[(triton.cdiv(m, bm), 1)](
        kv, kv, kv_weight, cos_sin, positions, swa_cache, swa_loc,
        m, 0, 0, kv.stride(0), cos_sin.stride(0), swa_cache.shape[1],
        float(eps), H=0, HD=HEAD_DIM, RD=ROPE_DIM,
        PAGE_SIZE=page_size, HAS_STORE=True, DO_Q=False, DO_KV=True,
        WRITE_BACK=write_back, KV_BM=bm,
        CONTIG=(m >= _CONTIG_MIN_M),
        num_warps=kv_warps,
    )
    _debug_note(m, "triton-row")
    _stat(m, "hit_triton")
    return True


@triton.jit
def _copy_row_floor_kernel(src, cache, loc_ptr, M, stride, numel,
                           PAGE: tl.constexpr, HD: tl.constexpr):
    m = tl.program_id(0)
    if m < M:
        loc = tl.load(loc_ptr + m)
        if loc >= 0:
            offs = tl.arange(0, HD)
            x = tl.load(src + m * stride + offs)
            tl.store(cache + (loc // PAGE) * numel + (loc % PAGE) * HD + offs, x)


@triton.jit
def _copy_tile_floor_kernel(src, cache, loc_ptr, M, stride, numel,
                            BM: tl.constexpr, PAGE: tl.constexpr, HD: tl.constexpr):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    rmask = rows < M
    loc = tl.load(loc_ptr + rows, mask=rmask, other=-1)
    smask = rmask & (loc >= 0)
    offs = tl.arange(0, HD)
    x = tl.load(src + rows[:, None] * stride + offs[None, :],
                mask=smask[:, None], other=0.0)
    cbase = (loc // PAGE)[:, None] * numel + ((loc % PAGE) * HD)[:, None]
    tl.store(cache + cbase + offs[None, :], x, mask=smask[:, None])


def copy_floor_kv(kv, swa_cache, swa_loc, page_size, m) -> bool:
    """Same-traffic minimal kernel (read kv row, paged store) at the same
    grid/warps as the dispatched candidate: the regime launch floor."""
    mode, bm, warps = kv_dispatch(m)
    if m == 0:
        return True
    if mode == "tile":
        _copy_tile_floor_kernel[(triton.cdiv(m, bm),)](
            kv, swa_cache, swa_loc, m, kv.stride(0), swa_cache.shape[1],
            BM=bm, PAGE=page_size, HD=HEAD_DIM, num_warps=warps)
    else:
        _copy_row_floor_kernel[(m,)](
            kv, swa_cache, swa_loc, m, kv.stride(0), swa_cache.shape[1],
            PAGE=page_size, HD=HEAD_DIM, num_warps=warps)
    return True


@triton.jit
def _qlora_row_floor_kernel(x_ptr, xq_ptr, scale_ptr, M, N: tl.constexpr):
    row = tl.program_id(0)
    if row < M:
        o1 = tl.arange(0, 1024)
        o2 = 1024 + tl.arange(0, 256)
        x1 = tl.load(x_ptr + row * N + o1)
        x2 = tl.load(x_ptr + row * N + o2)
        tl.store(xq_ptr + row * N + o1, x1.to(tl.int8))
        tl.store(xq_ptr + row * N + o2, x2.to(tl.int8))
        tl.store(scale_ptr + row, 1.0)


@triton.jit
def _qlora_tile_floor_kernel(x_ptr, xq_ptr, scale_ptr, M, N: tl.constexpr,
                             BM: tl.constexpr):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    rmask = rows < M
    o1 = tl.arange(0, 1024)
    o2 = 1024 + tl.arange(0, 256)
    base = rows[:, None] * N
    x1 = tl.load(x_ptr + base + o1[None, :], mask=rmask[:, None], other=0.0)
    x2 = tl.load(x_ptr + base + o2[None, :], mask=rmask[:, None], other=0.0)
    tl.store(xq_ptr + base + o1[None, :], x1.to(tl.int8), mask=rmask[:, None])
    tl.store(xq_ptr + base + o2[None, :], x2.to(tl.int8), mask=rmask[:, None])
    tl.store(scale_ptr + rows, 1.0, mask=rmask)


def copy_floor_qlora(x, out_q, out_scale, m) -> bool:
    """Same-traffic minimal q-lora kernel at the dispatched grid/warps."""
    mode, bm, warps = qlora_dispatch(m)
    if m == 0:
        return True
    if mode == "tile":
        _qlora_tile_floor_kernel[(triton.cdiv(m, bm),)](
            x, out_q, out_scale, m, N=Q_LORA_RANK, BM=bm, num_warps=warps)
    else:
        _qlora_row_floor_kernel[(m,)](
            x, out_q, out_scale, m, N=Q_LORA_RANK, num_warps=warps)
    return True


def variant_name() -> str:
    return f"fuse_q={int(_DEFAULT_FUSE_Q)},warps={_DEFAULT_NUM_WARPS}"
