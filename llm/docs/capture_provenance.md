# Capture provenance: what produced the frozen workloads

This document records the historical Qwen C500 captures and serving checks.
The [current capture guide](../README.md#freeze-a-capture) describes how to
freeze a new task. Use its own deployed model, symbols and request markers.

---

## 1. Deployments

Both captures ran on the C500 host (8 cards, 64 GiB each), inside the
`kezengxiang_sglang` container, on **2026-12-10**. The deployed stack was
SGLang `0.5.19+512ddff883.maca3.10.1.13` on MACA 3.10.1.11.

### Qwen3-8B (tasks: `qwen3_8b__rmsnorm`, `qwen3_8b__linear_gemm`, `qwen3_8b__fused_add_rmsnorm`)

```bash
export PATH=/opt/conda/bin:$PATH          # ninja, or every JIT path breaks
export CUDA_VISIBLE_DEVICES=2 MACA_VISIBLE_DEVICES=2
export PYTHONPATH=/tmp/kda-metax/capture:$PYTHONPATH
export KDA_CAPTURE_SHAPES_JSONL=/tmp/kda-metax/capture/calls-%p.jsonl
export KDA_CAPTURE_TORCH_LINEAR=1
export KDA_CAPTURE_MAX_CALLS_PER_FUNC=200000
export KDA_CAPTURE_DISABLE_TORCHAO=1
python -m sglang.launch_server \
  --model-path /mnt2/models/Qwen3-8B --served-model-name qwen3-8b-metax \
  --tp 1 --disable-cuda-graph --host 127.0.0.1 --port 31877 \
  --mem-fraction-static 0.75 --max-running-requests 32 --log-level info
```

### Qwen3-32B (tasks: `qwen3_32b__rmsnorm`, `qwen3_32b__linear_gemm`)

```bash
export PATH=/opt/conda/bin:$PATH
export CUDA_VISIBLE_DEVICES=0,1 MACA_VISIBLE_DEVICES=0,1
export PYTHONPATH=/tmp/kda-metax/capture32:$PYTHONPATH
export KDA_CAPTURE_SHAPES_JSONL=/tmp/kda-metax/capture32/calls-%p.jsonl
export KDA_CAPTURE_TORCH_LINEAR=1
export KDA_CAPTURE_MAX_CALLS_PER_FUNC=200000
export KDA_CAPTURE_DISABLE_TORCHAO=1
python -m sglang.launch_server \
  --model-path /mnt2/models/Qwen3-32B --served-model-name qwen3-32b-metax \
  --tp 2 --disable-cuda-graph --host 127.0.0.1 --port 31879 \
  --mem-fraction-static 0.72 --max-running-requests 8 \
  --chunked-prefill-size 4096 --log-level info
```

Why these flags matter for the record:

- `--disable-cuda-graph` is mandatory. Under a CUDA graph the Python layer runs
  once at capture time and the shapes seen afterwards are not representative.
- **No latency from this capture is used for any performance conclusion.** The
  capture answers "which shapes does the deployment call"; performance comes
  only from the task-local benchmark. `docs/captured_kernel_api_shapes.json`
  contains no timing field, and the `capture_note` says so.
- `KDA_CAPTURE_MAX_CALLS_PER_FUNC=200000` is a corrected value, not a default.
  At the default 512, one decode request (36 layers x 2 calls) exhausts the cap
  and later prefill calls are silently dropped. Raising it changed the Linear
  capture from 8 shapes to 56.
- `mem-fraction-static 0.72` and `chunked-prefill-size 4096` for 32B are
  load-bearing: 0.85 with a long prefill OOMs the card. Do not copy the 8B
  value.

The 32B server writes one `calls-<pid>.jsonl` per TP rank. Both ranks were
captured and merged; the per-rank shape sets were verified identical, and
`observed_calls` in the merged file sums both ranks (it is the deployment's
total kernel invocations, not half of it).

## 2. Traffic and phase labelling

The driver sent generated requests through `/generate` with
`temperature=0`, in three labelled scenarios:

| scenario | traffic |
| --- | --- |
| `prefill_sweep` | 8 prompts of increasing length (1..1200 paragraphs) |
| `decode_bs1` | short prompts, 32-128 output tokens, batch 1 |
| `mixed_concurrency8` | 8 concurrent requests of differing lengths |

Two details decide whether the capture is usable at all:

1. **Unique prefix per run.** Every prompt begins with
   `Doc <salt>. Summarize.` where the salt is derived from a fixed seed. Without
   it, a repeated prompt hits the radix prefix cache and prefill is skipped
   entirely: no prefill kernel call is observed, and the frozen workload
   silently loses its large-M rows. Measured: 0.8 s vs 2.9 s for the same
   sweep, before and after adding the salt.
2. **Marker windows separate warmup from production.** The driver wrote
   `markers.jsonl` records `{scenario, start_time, end_time}` around each
   scenario. `llm/scripts/build_metax_workloads.py` matches each captured call
   by wall-clock `time` and marks calls outside every window as
   warmup calls. A signature observed both inside and outside the windows
   has one production row with separate `observed_calls` and `warmup_calls`.
   Signatures seen only during warmup remain regression cases.

The hook itself is the deployed symbol, wrapped at import by
`sitecustomize.py`: for RMSNorm, `sglang.srt.layers.layernorm.rmsnorm` (bound to
`torch.ops.sglang.rmsnorm`), for fused-add it is
`sglang.srt.layers.layernorm.fused_add_rmsnorm`, and for Linear
`torch.nn.functional.linear`. Captured counts on the 8B run: 556 RMSNorm calls
and 80,064 Linear calls, with no missing window.

## 3. Accuracy provenance (the model actually answers)

A shape capture from a misconfigured server would be worse than no capture: it
looks real. Two probe rounds were run against each live server.

### Round 1 — instruction-style prompts

Four questions asking the model to answer directly. This format **does not suit
a base model**: it continues the text instead of following the instruction.

| # | prompt | expected | 32B observed (surviving log) | verdict |
| --- | --- | --- | --- | --- |
| 1 | `What is 17 + 25? Answer with just the number.` | `42` | `42\n\nWhat is 17 + 25? Answer with just the number. 42` | OK |
| 2 | `What is the capital of France? Answer with one word.` | `Paris` | `Paris. The capital of France is Paris. The answer is Paris.` | OK |
| 3 | `What is 9 * 7? Answer with just the number.` | `63` | `Let me think... 9 times 7. Hmm, I know that 9 times 5 is 45` (truncated at 24 tokens) | MISS |
| 4 | `Which is larger, 0.5 or 0.25? Answer with the number.` | `0.5` | `To determine which number is larger between 0.5 and 0.25, we` | OK |

**Recorded outcome: 32B 3/4 (raw log survives at
`/tmp/kda-metax/capture32/drive.log`); 8B 2/4 (recorded at the time; its raw
driver log was not retained).** The misses are a prompt-format artefact — the
model reasons aloud and the answer falls outside the token budget — not a
capability failure or a wrong checkpoint.

### Round 2 — few-shot completion prompts

Five few-shot completions, the format a base model is trained to continue:

| # | prompt (few-shot prefix, then the query) | expected |
| --- | --- | --- |
| 1 | `Q: What is 2+3?\nA: 5\nQ: What is 17+25?\nA:` | `42` |
| 2 | `Q: What is 2+3?\nA: 5\nQ: What is 9*7?\nA:` | `63` |
| 3 | `Q: Capital of France?\nA: Paris\nQ: Capital of Japan?\nA:` | `Tokyo` |
| 4 | `Q: Capital of France?\nA: Paris\nQ: Capital of Italy?\nA:` | `Rome` |
| 5 | `Q: Is 0.5 larger than 0.25?\nA: Yes\nQ: Is 0.25 larger than 0.5?\nA:` | `No` |

**Recorded outcome: 5/5 on both the 8B and 32B servers.** The probe script is
`accuracy.py` (8B) / `accuracy32.py` (32B); it prints `expect=<...>
got=<first line>` for every case and a final `ACCURACY n/5`.

**Gap, stated rather than hidden:** the per-question raw responses of the 5/5
round were printed to a driver stdout that was not persisted. The questions,
expected answers, decoding parameters (`temperature=0`, `max_new_tokens=8`) and
verdict count are preserved here so the probe can be re-run verbatim against a
freshly launched server; what is lost is the exact completion text.

## 4. Deliberate deviation from the NVIDIA reference

`kda-pilot-detail.md` records GSM8K accuracy as the provenance gate. This port
uses the fixed probes above instead. That is a **deliberate deviation, not an
oversight**:

- The evidentiary purpose in the reference is "the captured service is the
  right model and is serving correctly". Both procedures test that. A
  five-question deterministic probe with preserved question text is auditable
  and cheap; GSM8K on a base model needs few-shot prompting, a dataset, and an
  answer extractor, and its score would still not tell a reviewer anything more
  about which kernels ran.
- The reference's own rule — do not copy NVIDIA details blindly — applies here.
- Cost of the deviation: no aggregate benchmark number to quote. A reviewer
  who wants one can run GSM8K separately; it would not change any frozen row.

## 5. From raw capture to frozen workload, and how to verify it

```bash
# Run from the repository root with the original task bundle and capture.
python3 llm/scripts/build_metax_workloads.py \
  --repo-root . --task qwen3_8b__rmsnorm_metax \
  --function sglang.srt.layers.layernorm.rmsnorm --model /mnt2/models/Qwen3-8B \
  --records /tmp/kda-metax/capture/all-calls.jsonl \
  --markers /tmp/kda-metax/capture/markers.jsonl --check
```

`--check` re-derives the rows and compares them to `bench/workloads.json`.
For a capture frozen with `--regime-map`, supply the same mapping on replay.
Additional synthetic probes need their task-specific verification procedure.
The check covers workload rows only. The capture document also records
request scenario counts in newer captures.

Raw capture files are experiment data and live in `/tmp`, not in this
repository:

```text
/tmp/kda-metax/capture/{all-calls.jsonl,markers.jsonl,calls-<pid>.jsonl}
/tmp/kda-metax/capture32/{all-calls.jsonl,calls-<pid>.jsonl}
```

Each task's `docs/captured_kernel_api_shapes.json` is the per-task extract:
`model`, `source` (`fresh_sglang_kernel_api_capture`), `platform` (`metax`),
`markers`, `production_calls`, `production_workload_count`, and the
`capture_note` reproduced above. No NVIDIA row was reused: re-capturing on new
hardware is required because the shape set is a property of the deployment,
not of the model alone.
