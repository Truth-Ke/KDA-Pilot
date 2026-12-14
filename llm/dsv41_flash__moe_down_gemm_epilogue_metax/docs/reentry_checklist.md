# Re-entry checklist — classify a new mctlassEx wheel

Status: CPU-only procedure. This checklist is for a future vendor wheel. Do not
run it against a production service; collect the files read-only, then run
`tools/classify_vendor_surface.py` on the recorded JSON. The classifier never
imports a vendor module or uses the network.

**Never trust a vendor summary.** A Python signature, a header declaration, or
a symbol string is a lead, not proof of a callable C550 per-channel combine.
The classifier returns `UNKNOWN` for missing evidence and never auto-promotes.

## 0. Record the wheel identity first

```bash
python3 -c "import importlib.metadata as m; print(m.version('mctlassEx'))"
sha256sum /opt/maca-3.10.0/lib/libmctlassEx.so
stat -c '%s %y %n' /opt/maca-3.10.0/lib/libmctlassEx.so
```

Record the wheel version, the `libmctlassEx.so` SHA-256, the size, and the
mtime. Compare the hash to the **independent pin** supplied on the classifier
command line (`--expected-wheel-sha256`); the record's own
`expected_wheel_sha256` is advisory and must not be used as the pin. If the
hash differs from the pin, stop: the record is stale.

## 1. API/header presence

```bash
grep -n "mctlassExMaskedGroupGemmCombine\|Combine\|combine\|out_mode\|OUTPUT_MODE" \
  /opt/maca-3.10.0/include/mctlassEx/mctlassEx.h
sed -n '1,220p' /opt/conda/lib/python3.10/site-packages/mctlassEx/FusedMoeGEMM.py
sed -n '1,240p' /opt/conda/lib/python3.10/site-packages/mctlassEx/MaskedGroupedGEMMCombine.py
```

Record whether the header, the Python wrapper, and a combine symbol exist, and
the exact signature/descriptor/enum lines.

## 2. Arch instantiation

```bash
nm -D --defined-only /opt/maca-3.10.0/lib/libmctlassEx.so | grep -i Combine
strings -a /opt/maca-3.10.0/lib/libmctlassEx.so | grep -iE "masked_group_gemm_combine|GemmMaskedGroupedCombine"
strings -a /opt/maca-3.10.0/lib/mctlassEx_xcore1000.mcfb | grep -i combine
```

A C550/xcore1000 pass needs a combine kernel in the xcore1000 fatbin, not only
an arch3/c600u string. Record the exact kernel names.

## 3. Per-channel scale support

```bash
grep -n "is_blockwise\|group_size\|per_channel\|scale_b" \
  /opt/conda/lib/python3.10/site-packages/mctlassEx/MaskedGroupedGEMMCombine.py \
  /opt/conda/lib/python3.10/site-packages/mctlassEx/FusedMoeGEMM.py
```

The deployed model is per-channel int4 B (`group_size=null`). A blockwise-only
wrapper is a fail, not a variant to infer around.

## 4. Routing contract

```bash
grep -n "packed_recv_src_info\|packed_recv_layout_range\|token_ids\|sorted_token_ids\|expert_ids\|num_tokens_post_padded" \
  /opt/conda/lib/python3.10/site-packages/mctlassEx/MaskedGroupedGEMMCombine.py \
  /opt/conda/lib/python3.10/site-packages/mctlassEx/FusedMoeGEMM.py
```

The deployed path uses `moe_align_block_size` with `sorted_token_ids`,
`expert_ids`, and `num_tokens_post_padded`. EP-style `packed_recv_*` plus
symmetric signals is a different contract; a fail unless an explicit adapter
is part of the vendor delivery.

## 5. Python reachability

```bash
grep -rn "MaskedGroupedGEMMCombine\|masked_group_combine\|FusedMoeGEMM" /root/metax_sglang/python/sglang | head
```

Zero references in the deployed SGLang tree means the surface is not wired,
even if the binary exports it.

## 6. ABI/version

```bash
python3 -c "import importlib.metadata as m; print(m.version('mctlassEx'))"
grep -c "" /opt/maca-3.10.0/include/mctlassEx/mctlassEx.h
nm -D --defined-only /opt/conda/lib/python3.10/site-packages/mctlassEx/mctlassExIn*.so | grep -i combine
sha256sum /opt/maca-3.10.0/include/mctlassEx/mctlassEx.h \
  /opt/conda/lib/python3.10/site-packages/mctlassEx/FusedMoeGEMM.py \
  /opt/conda/lib/python3.10/site-packages/mctlassEx/MaskedGroupedGEMMCombine.py
```

Record the dist-info, the header line count, the pybind exports, and the
header/wrapper SHA-256 values. A header or wrapper from a different wheel
than the `.so` is a version-skew fail; the classifier requires the
`--expected-header-sha256`, `--expected-wrapper-sha256`, and
`--expected-fatbin-sha256` pins (in addition to the wheel pin) before it can
return GO. Do not import `mctlassEx` in this CPU-only procedure; use metadata
and `nm`.

## 7. Classify the recorded fixture

Write the six sections into a JSON record. The classifier enforces JSON types
(booleans are JSON booleans, counts are integers and not booleans, hashes are
64-hex strings, kernel/export collections are non-empty string lists), matches
per-token/per-channel layouts on whole tokens (a negated `not_per_channel` or
`not_1d` fails), requires identifier-shaped combine pybind exports (a
`no_combine` name is rejected), and rejects records whose provenance still
contains synthetic/placeholder markers. This is JSON-type and layout/pin
validation, not binary or callable validation: the tool does not import or
execute the wheel. The synthetic fixture
`tools/fixtures/vendor_surface_synthetic_c550.json` is a schema example only;
it is reachable as GO only under the test-only `--allow-test-fixtures` flag,
and a GO under that flag is not evidence. Do not copy its values. Run:

```bash
python3 tools/classify_vendor_surface.py --fixture <record.json> \
  --expected-wheel-sha256 <required 64-hex independent pin> \
  --expected-header-sha256 <required 64-hex pin> \
  --expected-wrapper-sha256 <required 64-hex pin> \
  --expected-fatbin-sha256 <required 64-hex pin> \
  --json-out <result.json>
```

The classifier returns `UNKNOWN` for missing, null, wrong-typed, or empty
required values; `FAIL` for present-but-failing evidence; and `NO_GO` for a
wheel-hash mismatch. The overall verdict is `NO_GO`,
`INSUFFICIENT_EVIDENCE`, `SURFACE_INCOMPLETE`, or `GO_PENDING_REPRO`. A
missing independent pin or a missing, null, or wrong-typed
`repro.standalone_repro_path` is
`INSUFFICIENT_EVIDENCE`; the tool never treats an incomplete record as
success. The exit status is 0 only for `GO_PENDING_REPRO` and 2 for every
other verdict; automation must parse `overall`, not just the exit status.
`GO_PENDING_REPRO` still requires the vendor's standalone repro (the path is
recorded, not verified by this tool) and Gate 2 on a coordinator-assigned
single GPU; the tool never auto-promotes.

## 8. Re-run the Gate 0 hook check on the new wheel

Before accepting the wheel, re-run `tools/verify_gate0_evidence.py` with a
spec updated to the new wheel's hashes. Do not copy the old hashes forward;
record the new ones and the old-to-new delta. A wheel that changes
`libmctlassEx.so` invalidates the old surface evidence.
