# Inkling 2 SYCL GEMM audit and state (historical)

> Historical audit. This records the code and the measurements at the time it
> was written, not the current state. The grouped MMID path was later reverted
> (`0ef509447`), the 2D dp4a path was removed (`9ff3bd974`), and the per-head
> flash-attention patch landed (`3f72fe2bb`). The current state is in the code
> and `README.md`. The sections below are a chronological log; the later
> sections supersede the top.

This note records the state of the SYCL GEMM work on the Inkling 2 loop model,
the measurements behind it, and the uncommitted grouped path. It is written for
continuity across sessions; it is not user-facing documentation.

Last update: 2026-12-10 08:55 CET, branch `boost-alderlake-5` (start of this
audit; see the later sections for the revert and the FA work).

## Repository state

```text
boost-alderlake-5
  4e585ba3d sycl : use dp4a for the IQ2_XXS dot
  dd8028083 sycl : unpack the tiled MMVQ weights once per row
  caf728e70 sycl : cap the tiled MMVQ batch at 16
  3ffa7a797 docs : add the pp2048 numbers
```

Uncommitted, opt-in, not pushed:

```text
 M ggml/src/ggml-sycl/ggml-sycl.cpp   +155
 M ggml/src/ggml-sycl/mmvq.cpp        +164
 M ggml/src/ggml-sycl/mmvq.hpp        +21
```

That is the grouped MMID path (option 3). It builds, but it still crashes in
some configurations. The default path, with `GGML_SYCL_MMID_GROUPED` unset, is
unchanged and works.

Other branches seen in this work: `boost-alderlake-4` at `caf728e70`,
`boost-alderlake-3` at `3ffa7a797`.

## Host and model

- Intel Core i5-1235U, Iris Xe 80 EU (Alder Lake-P, Gen12 Xe-LP), 8 GB DDR4,
  7.5 GiB visible RAM. `platform_profile=performance`.
- GPU clock during runs: about 1.0-1.05 GHz sustained, 1.2 GHz maximum.
- No XMX/DPAS: the runtime reports
  `XMX dequant-GEMM combinations available 0x0`. `fused-gemm.hpp` maps ADL-P
  to `FG_AOT_SG 0` (no XMX). `fattn-dpas.cpp` is gated to BMG/LNL/PTL/WCL.
  On this host `dp4a` is the best packed integer dot.
- Model: `~/models/Inkling-2-Mini-UD-IQ1_S.gguf`, 7.22 GiB, 26.07 B params.
- 24 physical blocks; loop over blocks 6..17 with 3 passes, so 48
  layer-equivalents per ubatch.
- 128 experts, top-8, n_embd 2304, expert ff 1152, 24 heads / 8 KV heads,
  head dim 128, sliding window 1024, relative bias, QK clip.
- Expert gate/up types: IQ1_S (6 blocks), IQ2_XXS (11), IQ2_XS (5),
  IQ2_S (2). Expert down: Q2_0 (23) and NVFP4 (1). Attention: Q8_0,
  Q4_K, Q5_K, Q6_K, IQ3_XXS.
- Streaming ring: 3 slots, depth 2, 1221.70 MiB, direct `O_DIRECT` fill.
  `LLAMA_STREAM_O_DIRECT=0` restores the mmap fill.

## Where the time goes (measured before option 1)

Per-process i915 render-engine busy time from `/proc/<pid>/fdinfo`:

| test | GPU render busy during run |
|---|---:|
| pp128 | 89% |
| pp1024 | 92-95% |

Disk read during the run is 300-800 MB/s, NVMe util below 30%, so the ring is
not the wall. The GPU has work queued almost continuously.

At pp1024 (26.0 s, 39.3 t/s before option 1):

- MMID expert path: 15.3 s (59%), wait 13.3 s, host launch 2.0 s.
- Dense projections, attention, norms/clips/convs, loop controllers: ~10.7 s.

At pp512 (15.5 s): MMID 8.1 s (52%), wait 5.2 s, launch 2.8 s.

Roughly 9 TFLOP of matmul per pp1024 ubatch, so about 340 GFLOPS. The FP32
vector peak at 1.05 GHz is about 1.3 TFLOPS. The GPU is busy but stalled.

The expert path dequantizes each routed expert to F16 and feeds oneDNN. About
10680 `to_fp16` conversions were logged in a pp512 bench process, about 5340
per ubatch, roughly 86 GB of extra F16 write+read traffic per ubatch. The loop
expansion repeats this for blocks 6..17. Caching the F16 weights is not
possible: one layer of F16 weights is about 2.2 GB.

Flash attention is disabled by `resolve_fused_ops` on this model:

```text
W resolve_fused_ops: layer 0 is assigned to device SYCL0 but Flash Attention is assigned to device CPU
W resolve_fused_ops: Flash Attention not supported, set to disabled
```

## Committed changes

### 1. Tiled MMVQ prep-hoist (dd8028083)

`mmvq_tiled_prep<block_iq1_s>` and `<block_q2_0>` unpack the weight sub-block
once per K step and reuse it across the eight activation columns. The tiled
batch limit default moved from 16 to 32, because the crossover moved.

Same-session A/B, `-r 3`, performance profile:

```text
pp128  gate16 16.19   gate32 16.61
pp256  gate16 25.26   gate32 25.63
pp512  gate16 34.62   gate32 34.63
pp1024 gate16 38.52   gate32 40.16
```

The prep is visible on the 1D-heavy path: with the gate forced to 64, the prep
build was +5.4% over the no-prep build at pp512 (34.84 vs 33.04) and +3.3% at
pp1024 (39.63 vs 38.38). Thermal drift is a caveat; compare within a session.

The env knob is `GGML_SYCL_MMVQ_IQ_TILED_MAX_N` (default 32). `0` or a value
below 9 disables the tiled path.

Coherence was checked with a 16-token chat prompt and a 376-token repeated
prompt; both coherent.

### 2. IQ2_XXS dp4a (4e585ba3d)

`vec_dot_iq2_xxs_q8_1` was a scalar `q8[j] * grid[j] * sign` loop while IQ2_XS
and IQ2_S already used dp4a. It now packs the grid bytes with `iq_sign_mask`
and runs two `dp4a` per eight values. This feeds the default generic/1D path
for experts with N <= 16.

Same-session A/B, `-r 3`:

```text
pp128  scalar 16.22 +- 1.55   dp4a 16.43 +- 0.42
pp256  scalar 24.18 +- 0.15   dp4a 25.25 +- 0.08   (+4.4%)
```

Coherence unchanged.

### Resulting default numbers

Final default `-r 3`, same session, with both commits:

```text
pp128  17.77 +- 1.98
pp256  25.81 +- 0.14
pp512  34.46 +- 0.58
pp1024 39.50 +- 0.58
```

These are higher than the README table (measured at `63356604f`): pp128 15.9,
pp256 23.1, pp512 32.3, pp1024 37.7, pp2048 34.8, pp2048 `-ub 2048` 36.0.
The difference is part thermal/session drift, part the two commits. The README
table has not been re-run or updated for these commits.

## Tried and reverted

### Row-tile and lane-group experiments

- Lane-group rewrite of the 1D tiled kernel: pp512 22.6 vs 33.8 t/s. The
  kernel is activation-bandwidth and ILP bound, not idle-lane bound.
- Fixed-width `tmp[8]` loop with a mask instead of runtime `nc`: pp512 29.8 vs
  33.7. Slower.
- IQ2_XXS/XS/S on the tiled path, Q8_0 src1 on the tiled path: regressions.
- 2D `mul_mat_vec_q_2d_tiled` staging fix: 12.34 -> 16.97 t/s at pp512, still
  slower than the library path. The path was also numerically wrong (with F32
  gate_up and with Q8_0 down) and was removed together with
  `GGML_SYCL_MMID_DP4A`.
- Row-tile fused kernel (one workgroup per row tile, full row in SLM, all
  columns): correct, but pp512 30.5 vs 31.3, pp1024 34.9 vs 37.7 for IQ1_S;
  pp128/256 all types 16.3/21.3 vs 17.7/24.9. The first version was 4x slower
  because it split columns into 8-wide tiles and re-read the weight row per
  tile. Reverted.

### Option 2: fused Q2_0 down (reverted)

Q8_0 -> Q8_1 conversion plus the generic Q2_0 MMVQ in 8-column chunks:

```text
pp128  on 14.23   off 16.03
pp256  on 19.25   off 25.37
pp512  on 22.93   off 34.37
pp1024 on 24.37   off 39.38
```

The chunked kernel re-reads the Q2_0 weight row N/8 times; F16 + oneDNN wins.
The whole path was reverted, including the conversion helper in
`quantize.hpp`.

## Uncommitted: option 3, grouped MMID

### Design

One launch for all experts, using the device schedule:

1. `ggml_sycl_build_mmid_schedule` builds `row_mapping` (compact routed row ->
   slot/token), the tile table, and `expert_offsets` on the device.
2. A small readback of `expert_offsets` (`n_as + 1` uint32) builds the active
   expert list, so empty experts are not launched.
3. `pack_q8_1_mapped` quantizes the compact routed rows to Q8_1 through the
   device row map.
4. `ggml_sycl_mul_mat_vec_q_grouped_id` runs one workgroup per (active expert,
   output row). It stages the whole weight row, sweeps the expert's routed rows
   in 8-column chunks, and writes through the row map.
5. Skipped slots (`id == -1`) are zeroed with a small kernel.
6. `ctx.mmid.ids = nullptr` invalidates the host routing cache so the next
   host-fallback MMID re-reads the ids.

The kernel uses the existing `vec_dot` and the new `mmvq_tiled_prep`. It writes
directly through the row map; there is no `src1_contiguous` copy and no
`dst_contiguous` copy for the grouped call.

### Files and knobs

- `ggml/src/ggml-sycl/mmvq.cpp`: `mul_mat_vec_q_grouped_id`,
  `launch_mul_mat_vec_q_grouped_id`, `ggml_sycl_mul_mat_vec_q_grouped_supported`,
  `ggml_sycl_mul_mat_vec_q_grouped_id`.
- `ggml/src/ggml-sycl/mmvq.hpp`: the two declarations.
- `ggml/src/ggml-sycl/ggml-sycl.cpp`: `ggml_sycl_mmid_grouped_enabled`,
  `pack_q8_1_mapped`, `ggml_sycl_mul_mat_id_grouped`, and the dispatch after
  the decode check.
- `GGML_SYCL_MMID_GROUPED=1` enables the path (default off).
- `GGML_SYCL_MMID_GROUPED_TYPE=<type name>` filters to one weight type for A/B.

### Test status

Build passes. The default path (env unset) is unchanged.

| type | `-n 1` | `-n 4` |
|---|---|---|
| IQ2_S | works | works |
| IQ1_S | works | device lost |
| IQ2_XS | works | device lost |
| IQ2_XXS | excluded | excluded |

- IQ2_XXS crashes even with the old scalar IQ2_XXS dot, so the dp4a change is
  not the cause. It was removed from the grouped supported list and dispatch.
- The full grouped run (all supported types) crashes.
- The error is `UR_RESULT_ERROR_DEVICE_LOST`, caught at the
  `ggml_sycl_mul_mat_id` catch (line around 6431). It surfaces at the next MMID
  sync, usually the Q2_0 or NVFP4 down host fallback.
- The earlier all-experts version (before the active list) was 6x slower at
  small N: prompt eval 42.6 s vs 8.6 s for a 16-token prompt, because it
  launched workgroups for empty experts. The active-list version has no valid
  benchmark yet.

### Suspected causes and next steps

1. The `-n 4` crash may be the decode/host-fallback interaction after
   `ctx.mmid.ids = nullptr`, not the grouped kernel. The `-n 1` runs pass.
2. The IQ2_XXS crash is grouped-path specific. The block is 66 bytes; the
   `w_local` row is 9 * 66 = 594 bytes and the accessor is 16 * 66 = 1056.
   The scalar and dp4a dots both crash there, so look at the block staging or
   the Q8_1 indexing for that type.
3. Add a max-abs-diff check against the per-expert path for one layer and one
   type before running the full graph. The existing `GGML_SYCL_MMID_CHECK`
   only covers the XMX grouped path.
4. Re-test each type with the active list and `-n 4` after the check.
5. Only then benchmark. The expected gain is the host launch (2.0-2.8 s at
   pp512/1024), the 8x gate_up activation copy, and the dst copy; the GPU
   compute is the same 1D tile. Roughly 5-18% at pp512, 5-8% at pp1024.

Do not commit the grouped path until it passes the correctness check. It is
opt-in, so the default tree is safe.

## Useful commands

```sh
# default benchmark
source /opt/intel/oneapi/setvars.sh
build-sycl/bin/llama-bench -m ~/models/Inkling-2-Mini-UD-IQ1_S.gguf -p 512 -n 0 -ngl 99 -r 3

# tiled gate A/B
GGML_SYCL_MMVQ_IQ_TILED_MAX_N=16 build-sycl/bin/llama-bench ...
GGML_SYCL_MMVQ_IQ_TILED_MAX_N=64 build-sycl/bin/llama-bench ...

# grouped path
GGML_SYCL_MMID_GROUPED=1 build-sycl/bin/llama-completion -m ~/models/Inkling-2-Mini-UD-IQ1_S.gguf \
  -p "Hi" -n 4 --temp 0 -ngl 99 -c 512 --jinja --no-warmup

# one type only
GGML_SYCL_MMID_GROUPED=1 GGML_SYCL_MMID_GROUPED_TYPE=iq2_s build-sycl/bin/llama-completion ...

# MMID timing
GGML_SYCL_MMID_TIMING=1 build-sycl/bin/llama-bench ... -v
```

## Rules and caveats

- Do not commit or push without explicit human approval for each action.
- If a commit is requested, use `Assisted-by: <assistant name>`, never
  `Co-authored-by:`.
- Do not write PR descriptions, commit messages, or reviewer replies.
- ASCII only: no em dash, no unicode arrows, no `x`/`...` unicode variants.
- The user has been using the machine; benchmarks are noisy and slow. Treat
  single runs as indicative, and compare within a session.
- Thermal drift is real: the same build moved by several percent across
  sessions. The same-session A/B numbers above are the reliable ones.
- The ring fill is not the current wall at pp128-1024. At pp2048 the default
  `-ub 1024` runs two ubatches and streams the model twice; `-ub 2048` streams
  once and was +3.3%.
- The output reserve cap (`n_outputs_max = 8`) is in `llama-bench` and
  `llama-completion` only; the library default stays `0 = n_batch`.

## Update 2026-12-10, grouped path debugging

Two findings, both in the working tree, not committed.

### 1. Grouped device-lost root cause: host memcpy lifetime

`queue::memcpy(dev, host, n)` is asynchronous in this oneAPI runtime even on an
in-order queue (checked with a small standalone test: the device saw the host
buffer after it was scribbled, not the original bytes). The grouped path copied
the local `std::vector<uint32_t> active` to `active_dev` without waiting, so the
vector was destroyed while the copy was still reading it. Garbage expert ids
then caused out-of-bounds reads and `UR_RESULT_ERROR_DEVICE_LOST` at the next
MMID sync, intermittently.

Fix: `sycl::event ev = stream->memcpy(...); ev.wait();` for the active list.
After that, IQ1_S, IQ2_XS, IQ2_S and the full grouped path passed 6/6, 4/4 and
4/4 short runs at `-n 4`.

### 2. Committed tiled MMVQ prep is numerically wrong (dd8028083)

`mmvq_tiled_prep<block_iq1_s>::dot` and `<block_q2_0>::dot` read one Q8_1 block,
but the tiled kernel passes the base of the 8-block group and the lane's `iqs`.
The prep dot ignored `iqs`, so 7 of 8 lanes used activation sub-block 0. The
grouped check (grouped kernel vs the 1D `vec_dot` path on the same packed Q8_1)
showed IQ2_XS/IQ2_S match to float precision, IQ1_S is completely different.

Confirmed against MMQ: 395-token prompt, `--ignore-eos -n 32`, tiled on vs off:
tiled off gives "The user pasted a repeated paragraph and asks to summarize
history of computing in one short sentence. Need answer concise...", tiled on
gives garbage. The earlier "coherence unchanged" check was fooled because a
short `-p "Hi"` run only echoes the chat template.

Fix applied in `mmvq.cpp`:
- `dot()` now takes `iqs`.
- IQ1_S: use `y[iqs].qs` and `y[iqs].ds`.
- Q2_0: use `((const int *) y[0].qs + 4*iqs)` and `y[1].qs + 4*iqs`.
- Both call sites (tiled and grouped) pass `iqs`.

Build passes. Not tested yet.

### Pending tests (after the interruption)

1. Re-run the grouped check: IQ1_S `bad` should drop to the IQ2_XS level.
2. Re-run tiled on vs off with `--ignore-eos -n 32`; outputs should match.
3. Re-run the grouped full path a few times at `-n 4`.
4. Then benchmark pp512/pp1024 grouped on vs off. Note that the pp512 numbers
   from the earlier prep commit were measured with the wrong math, so the prep
   gain has to be re-measured.
5. Remove the debug instrumentation before any commit: `stage()`/`sync_stage`,
   `grouped call`/`grouped stage` prints, `GGML_SYCL_MMID_GROUPED_CHECK` block,
   and the `GGML_SYCL_MMVQ_IQ_TILED_DEBUG` print.

The `GGML_SYCL_MMID_GROUPED_SYNC` stage waits and the debug prints are env-gated
and harmless, but they should still go.

## Benchmark results after the fixes (2026-12-10, later session)

`llama-bench -n 0 -ngl 99 -r 3`, same session. The machine is noisy; treat
differences under ~5% as drift. "oneDNN" = tiled path disabled
(`GGML_SYCL_MMVQ_IQ_TILED_MAX_N=0`), which falls through to the F16 dequant +
oneDNN GEMM (MMQ is disabled on this backend: `ggml_sycl_supports_mmq` is
false).

| pp | oneDNN | tiled g16 | tiled g32 | grouped | grouped all-experts |
|---:|---:|---:|---:|---:|---:|
| 128 | 13.83 | 13.35 | 13.21 | 12.30 | - |
| 256 | 22.00 | 20.82 | 21.02 | - | - |
| 512 | 28.57 | - | 28.88 | 22.25 | 22.74 |
| 1024 | 33.77 | - | - | 25.50 | - |

Conclusions:

- Grouped MMID (option 3) loses at every size, by 3% at pp128 and ~24% at
  pp512/1024. The all-experts variant (no readback, no host sync) only recovers
  ~2%, so the cost is the 1D grouped kernel itself, not the queue sync. Drop it.
- The corrected tiled prep path is roughly tied with oneDNN at pp512 and a few
  percent behind at pp128/256, inside the session drift. The old +5.4% was an
  artifact of the `iqs` bug reading only 1/8 of the q8 blocks.
- Session drift is large: the same config moved from 12.72 to 13.21 at pp128
  between two batches. Compare within a batch only.

## Revert (2026-12-10, after the benchmark session)

Decision: drop option 3 and revert dd8028083.

Working tree now, uncommitted and unstaged:

```text
 M ggml/src/ggml-sycl/ggml-sycl.cpp   (inverse of dd8028083, 6 +/-)
 M ggml/src/ggml-sycl/mmvq.cpp        (inverse of dd8028083, 77 deletions)
?? docs/development/inkling2-sycl-gemm-audit.md
```

What that means:

- The grouped MMID path is gone: `pack_q8_1_mapped`,
  `ggml_sycl_mul_mat_id_grouped`, `mul_mat_vec_q_grouped_id`,
  `launch_mul_mat_vec_q_grouped_id`, the dispatch, the declarations, the
  `GGML_SYCL_MMID_GROUPED*` knobs and all debug instrumentation.
- dd8028083 is reverted: `mmvq_tiled_prep` is removed, the tiled kernel calls
  `vec_dot_q_sycl(xb, yb, iqs)` again, and the tiled batch limit is back to 16.
  This removes the wrong-math path instead of keeping the `iqs` fix.
- 4e585ba3d (IQ2_XXS dp4a) is kept.
- Build passes; a 395-token sanity run with the default path runs and produces
  coherent text.

Open item: the tiled MMVQ path itself (caf728e70, gate 16) is still in the
tree. With the prep bug gone it is roughly tied with the F16 dequant + oneDNN
path at pp512 and a few percent behind at pp128/256 in the noisy session. If
that holds up on a quiet machine, the tiled path may be worth dropping too,
but that is a separate change.

Benchmarks still to redo on a quiet machine: pp128/256/512/1024 with the
reverted default, and a tiled-off comparison, to update the README table.

## Historical table on the reverted build (0ef509447)

Quiet machine, `platform_profile=performance`, `-p <N> -n 0 -ngl 99 -r 3`:

| test | t/s |
|---|---:|
| pp128 | 15.85 +- 1.53 |
| pp256 | 24.12 +- 0.15 |
| pp512 | 32.76 +- 0.61 |
| pp1024 | 37.96 +- 0.37 |
| pp2048 | 35.68 +- 0.21 (second run 35.72 +- 0.24) |
| pp2048 -ub 2048 | 35.40 +- 0.96 (second run 35.70 +- 0.92) |

Tiled path on vs off, same session:

| pp | tiled g16 | tiled off |
|---:|---:|---:|
| 256 | 24.12 | 24.09 |
| 512 | 32.76 | 32.81 |
| 1024 | 37.96 | 38.07 |

So the tiled path is neutral on this model now. The earlier "tiled is behind"
reading was machine noise (the first batch ran under `power-saver` at 10.33
t/s at pp128). The `-ub 2048` row no longer shows the earlier +3%; both runs
are within noise of the default.

At the time, the README table was updated to `0ef509447` with these numbers,
and the streaming doc notes that the +3% does not reproduce.

## Flash attention with the per-head relative-position mask

The model folds its learned relative-position bias into a per-head F16 mask
(`kq_b + kq_mask`), so the graph already creates a real FA op. The SYCL backend
was the only blocker: `ggml_sycl_get_best_fattn_kernel` rejected any mask with
`ne[2] != 1`, and the SYCL TILE/VEC kernels did not apply the per-head mask
offset that the CUDA kernels use.

Patch (3 files, 6 insertions, 5 deletions):

- `fattn-tile.hpp`: `maskh += nb32*(head0 % ne32)`.
- `fattn-vec.hpp`: `maskh += nb32*(head % ne32)`, with a null-mask guard.
- `fattn.cpp`: allow `mask->ne[2] == Q->ne[2]`; gate the GQA fast paths on
  `mask->ne[2] == 1`. oneDNN and DPAS already reject per-head masks; MKL
  supports them but is excluded here by sinks.

The oneDNN/DPAS guards mean per-head masks take TILE at prefill and VEC at
decode. `-fa auto` now enables FA for this model (the probe passes).

Correctness: `llama-perplexity`, 3x long prompt, `-c 512`:

```text
-fa off  PPL = 1.1094 +/- 0.03152
-fa on   PPL = 1.1096 +/- 0.03176
```

Memory, SYCL0 compute buffer:

| context | FA off | FA on | saved |
|---|---:|---:|---:|
| c512 | 184.75 MiB | 155.41 MiB | 29 MiB |
| c1024 | 513.34 MiB | 396.34 MiB | 117 MiB |
| c2048 | 877.24 MiB | 598.34 MiB | 279 MiB |
| c2048 -ub 2048 | 1754.34 MiB | 1196.55 MiB | 558 MiB |
| c4096 | 1601.34 MiB | 1150.34 MiB | 451 MiB |
| c8192 | 2785.34 MiB | 1962.34 MiB | 823 MiB |

Speed:

```text
prefill 964 tokens, -n 1:  -fa off 27.28 t/s   -fa on 22.25 t/s   (-18%, ~23% in ms/token)
decode, 15 tokens:         -fa off 1095.7 ms/token   -fa on 1075.7 ms/token   (+2%)
PPL pass (4 seq x 128):    -fa off 40.70 s   -fa on 37.93 s   (faster)
```

The single-sequence prefill is slower because TILE replaces the oneDNN GEMM
attention; the multi-sequence PPL shape is slightly faster. The default
`-fa auto` now selects FA, so the default prefill drops by about 20-25% while
the compute buffer drops by 29 MiB to 823 MiB depending on context.

### Historical FA on/off table (93865cad3 + per-head FA patch)

`llama-bench -n 0 -ngl 99 -r 3 -fa off,on`, quiet machine:

| test | off t/s | on t/s | off non-recl | on non-recl |
|---|---:|---:|---:|---:|
| pp128 | 16.0 | 15.5 | 1333 MiB | 1328 MiB |
| pp256 | 24.1 | 23.2 | 1382 MiB | 1374 MiB |
| pp512 | 33.1 | 29.7 | 1568 MiB | 1534 MiB |
| pp1024 | 38.2 | 33.3 | 2062 MiB | 1925 MiB |
| pp2048 | 36.2 | 29.1 | 2598 MiB | 2331 MiB |
| pp2048 -ub 2048 | 36.3 | 30.5 | 3586 MiB | 3052 MiB |

The README now carries both tables. `-fa auto` enables FA for this model, so
the default prefill is the FA-on column; `-fa off` restores the oneDNN GEMM
attention.

Question-prompt sanity check: `-p "What is the capital of France? Answer in
one word." -n 48 --ignore-eos --temp 0 --jinja`, FA off vs on produced the
identical 48-token text, ending in "One word: Paris." The 16-token prefix also
matched across two runs per mode. PPL and the question prompt agree, so the
per-head mask indexing is correct.
