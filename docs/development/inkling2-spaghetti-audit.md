# Inkling 2 SYCL spaghetti audit (historical)

> Historical audit. This is a snapshot of the code at the start of the
> despaghettify pass (`3f72fe2bb`). Several findings below are already fixed;
> the status sections at the bottom record what changed. The code and the
> current `README.md` are authoritative; the tables above them are the starting
> point, not a to-do list.

Scope: branch `despaghettify-alderlake-4` (3f72fe2bb) against the origin/master
merge base e50c254a2. The branch is 107 commits and ~13k added lines, so this
audit focuses on the fork's own code: the SYCL backend additions, the MMID
paths, the streaming ring, and the Inkling 2 graph glue. Upstream code that the
fork only touches in passing is listed separately.

Method: diff stat, function length scan, control-flow read of the large
functions, duplicate-predicate search, and the known failures recorded in
`inkling2-sycl-gemm-audit.md`.

## P0: remove or fix now

### 1. The opt-in 2D MMID dp4a path is known wrong and still shipped

- `ggml/src/ggml-sycl/mmvq.cpp:527` kernel, `:651` supported, `:662` id
- `ggml/src/ggml-sycl/ggml-sycl.cpp:6042` eligibility, `:6129` quantize, `:6231` call

`GGML_SYCL_MMID_DP4A=1` enables a 2D tiled MMID kernel that the GEMM audit
already recorded as numerically wrong (with F32 gate_up and with Q8_0 down).
It is off by default, so it is dead weight with a trap. About 180 lines plus
two type switches. Remove it; if a fused dp4a MMID is wanted later, write it
against the current row-map design and test it.

### 2. Temporary profiling globals

- `ggml/src/ggml-sycl/ggml-sycl.cpp:6976` (`TEMPORARY profiling`), `:7126`

A fixed `g_sycl_prof[512]` array, a global counter, an O(n^2) sort, and a
`GGML_SYCL_PROF` env check in the op dispatch. It serializes timing and is
labelled temporary. Move it behind a compile-time debug option or delete it.

### 3. Three type switches for the tiled kernels

- `mmvq.cpp:426` `ncols_supports_type`
- `mmvq.cpp:651` `2d_tiled_supported`
- `mmvq.cpp:704` `ncols_tiled` dispatch
- `mmvq.cpp:2583` `op_mul_mat_vec_q` (tiled block at the top)

The same `{Q2_0, IQ2_XXS, IQ2_XS, IQ2_S, IQ1_S}` list and the same
`{qk, qi, block, vdr, dot, MAX_BLOCKS}` instantiation appear three times. One
table keyed by type, with the max-blocks and dot pointer, would remove the
copy-paste and make a new type a one-line change.

## P1: split or centralize

### 4. `ggml_sycl_mul_mat_id` is a 406-line multi-path function

- `ggml-sycl.cpp:5868`

One function contains the decode fused path, the XMX device schedule, the
Q8_0-to-F32 conversion, the ids cache, the host counting sort, the skipped-row
zero, the dp4a path, the grouped path, the per-expert loop, the timing block,
and the dst copy-back. The `ne12 == 1` branch and the `else` branch share
almost no code. Split into a small dispatcher plus helpers:
`mmid_try_device_sched`, `mmid_prepare_compact`, `mmid_run_dp4a`,
`mmid_run_grouped`, `mmid_run_per_expert`, `mmid_copy_back`.

### 5. MMID eligibility predicates mirror the dispatch

- `ggml-sycl.cpp:5695` `mmvq_eligible`, `:5715` `should_use_mmvq`
- `:5830` `device_sched_eligible`
- `:7244` `needs_sync`, `:7262` `reorders_src0` (`mirrors the paths ...`)

`needs_sync` and `reorders_src0` exist only for graph capture, and their
comments admit they mirror the runtime paths. Every new MMID path has to be
added in two or three places. Replace them with one `mmid_plan(dst)` that
returns the path enum plus `needs_sync`/`reorders` flags, and use it in both
the dispatch and the graph-capture check.

### 6. `ctx.mmid` and pool buffer lifetimes are fragile

- `common.hpp:509` `ggml_sycl_mmid_schedule`
- `ggml-sycl.cpp:5971` ids cache, `:6060` `wait_prev`, `:6269` `prev_event`
- all `ggml_sycl_pool_alloc` uses in the fallback

The schedule owns host vectors, a device tile schedule, a split id, and a
`prev_event` that must be waited before the host refills the vectors. The pool
returns buffers to a free list immediately, so any host write (memcpy) into a
pool buffer has to be ordered by hand. This is exactly the class of bug that
produced the grouped-path `DEVICE_LOST` (a local host vector freed while a
`queue::memcpy` was still reading it). Encapsulate the schedule in a class
with `prepare()`/`wait()` and add an `async_copy_to(pool_alloc &, host, event)`
helper that waits or keeps the host buffer alive.

### 7. Env knob proliferation

- `ggml-sycl.cpp:440-492`: 35 runtime knobs, plus `MMID_DP4A`, `MMID_TIMING`,
  `MMID_CHECK`, `INKLING2_CTRL_OUT`, `LLAMA_STREAM_*`

Many are one-off experiments: `MMID_DP4A` (dead), `MMID_CHECK` (debug),
`INKLING2_CTRL_OUT` (slower, off), `MMVQ_IQ_TILED_MAX_N` (tuning), `PROF`
(temporary). The rest are real features. Group them in a `sycl_config` struct
built once, keep the feature knobs, and drop the experiment knobs. This also
removes the scattered `g_ggml_sycl_*` globals read from deep call sites.

### 8. FA GQA conditions are duplicated

- `fattn.cpp:136` `gqa_opt_applies`
- `fattn-tile.hpp:1169` `use_gqa_opt`

Two copies of nearly the same predicate, with different extra terms
(`Q->ne[1] <= gqa_limit` vs the dispatcher's VEC/TILE choice). The per-head
mask patch had to touch both. Put the predicate in one helper that takes the
tensors and returns the config choice.

## P2: larger, only if worth the churn

### 9. Inkling 2 chain detection is duplicated across backends

- `ggml/src/ggml-sycl/inkling2.cpp:314` `ggml_sycl_inkling2_match`
- `ggml/src/ggml-cpu/inkling2.cpp:83` chain tables
- `ggml/src/ggml-cuda/inkling2.cu:1300` match

Each backend re-implements the pattern match for MIX, RELBIAS, CTRL_NORM,
CTRL_TAIL, CTRL_OUT. The kernels must stay per backend, but the detection
(which nodes, which shapes, which extra buffers) could live in one shared
helper that returns a chain descriptor. This is a bigger change and only pays
off if the chains keep growing.

### 10. FA dispatch is a decision tree

- `fattn.cpp:108-290`

oneDNN, MKL, DPAS, VEC, TILE, each with its own shape/type/env conditions, and
the order matters. It works and is tested, but a new kernel means editing the
middle of a 184-line function. A small list of `{name, predicate, kernel}`
evaluated in order would be easier to read. Lower priority than the MMID work.

## Pre-existing, not fork spaghetti

These are large upstream functions; do not refactor them as part of this
branch unless upstreaming a change:

- `ggml-sycl.cpp:7634` `do_ggml_backend_sycl_device_supports_op` (460 lines)
- `ggml-sycl.cpp:6367` `ggml_sycl_compute_forward` (375 lines)
- `mmvq.cpp:2583` `ggml_sycl_op_mul_mat_vec_q` (462 lines, per-type switch)

The fork's additions to these should be small predicates, not more cases.

## Leave alone

- `src/llama-stream.cpp` is structured (small methods, a clear ring/ticket
  split). The only fragile bit is `max_uses_per_layer = 8` at line 134: a
  graph that revisits a layer more often silently falls back to the host
  weight. Keep it, but document the fallback and log it.
- The per-head FA patch is 6 lines and mirrors the CUDA kernels. No cleanup
  needed.

## Suggested order

1. Remove the 2D dp4a MMID path and the temporary profiler. Low risk, ~200
   lines gone, removes a known-wrong path.
2. Collapse the three tiled-kernel type switches into one table.
3. Add `mmid_plan()` and make `needs_sync`/`reorders_src0` consume it.
4. Split `ggml_sycl_mul_mat_id` into helpers, with the MMID timing A/B and a
   short correctness run after each step.
5. Group the env knobs into a config struct and drop the dead ones.
6. FA GQA helper; then the larger Inkling 2 chain detector only if the chains
   keep growing.

## Status after the first cleanup

Done:

1. The 2D MMID dp4a path is gone: `mul_mat_vec_q_2d_tiled`,
   `launch_mul_mat_vec_q_2d_tiled`, `ggml_sycl_mul_mat_vec_q_2d_tiled_supported`,
   `ggml_sycl_mul_mat_vec_q_2d_tiled_id`, the `GGML_SYCL_MMID_DP4A` env, and the
   `src1_q8` staging in the host fallback. `mmvq.cpp` loses about 190 lines.
2. The per-op profiler is behind `GGML_SYCL_PROF`, a CMake option that defaults
   to OFF. The runtime env still enables it when compiled in.
3. The three tiled-kernel type lists are one macro,
   `GGML_SYCL_MMVQ_NCOLS_TYPES`, used by `ncols_supports_type`, `ncols_tiled`,
   and `ncols_id`.

Regression check: `llama-perplexity` 1.1094 +/- 0.03150, matching the pre-cleanup
1.1094 +/- 0.03152. The France question prompt still returns the same 48-token
text ending in "One word: Paris."

Still open: items 4-10 above (MMID split, plan enum, pool lifetime helper, env
config, FA GQA helper, Inkling 2 chain detector, FA dispatch table).

## Remaining items

| # | item | where | description | gravity | ease | perf impact of fixing |
|---:|---|---|---|---|---|---|
| 1 | MMID multi-path function | `ggml-sycl.cpp:5858` | One ~400-line function: decode fused, XMX schedule, Q8_0 conversion, ids cache, host sort, skipped rows, grouped, per-expert, timing, copy-back | High | Hard | None; enables per-path tuning |
| 2 | Mirrored MMID predicates | `ggml-sycl.cpp:7216`, `:7234` | `needs_sync` and `reorders_src0` duplicate the runtime dispatch for graph capture | High | Medium | None; removes a drift class |
| 3 | MMID state and pool lifetime | `common.hpp:509`, fallback pool allocs | host vectors, `prev_event`, and the pool free list; host memcpy ordering is manual (the grouped `DEVICE_LOST`) | High | Medium | None to small positive (fewer accidental syncs) |
| 4 | Env knob sprawl | `ggml-sycl.cpp:440-492` | 35 runtime knobs plus `g_ggml_sycl_*` globals; several are experiments | Medium | Medium | None; at most faster startup |
| 5 | Inkling 2 chain detection x3 | `sycl/inkling2.cpp:311`, `cpu:83`, `cuda:1300` | the same MIX/RELBIAS/CTRL match is reimplemented per backend | Medium | Hard | None; code size and maintenance |
| 6 | FA dispatch decision tree | `fattn.cpp:108-290` | 184-line ordered tree: oneDNN/MKL/DPAS/VEC/TILE with shape/type/env conditions | Medium | Medium | None directly; could pick better kernels |
| 7 | FA GQA condition dup | `fattn.cpp:136`, `fattn-tile.hpp:1169` | `gqa_opt_applies` vs `use_gqa_opt`, slightly different terms | Low | Easy | None |
| 8 | Stream ticket heuristic | `llama-stream.cpp:134` | `max_uses_per_layer = 8`; a graph that needs more silently falls back to the host weight | Low-Med | Easy | Small positive for >8-use graphs |
| 9 | CTRL_OUT dead path | `sycl/inkling2.cpp:222`, `:305` | port disabled by default, measured slower | Low | Easy | None |
| 10 | Inkling 2 model graph size | `src/models/inkling2.cpp:323` | 161-line `mix` plus inline attention/FFN in `build_arch_graph` | Medium | Medium | None |
| 11 | Upstream giant switches | `ggml-sycl.cpp:7606`, `:6333`; `mmvq.cpp:2381` | `supports_op` 460 lines, `compute_forward` 375, per-type MMVQ switch 462; pre-existing | Medium | Hard / out of scope | None |

Most of the remaining work is maintainability, not speed. The performance wins
left are architectural (the F16 dequant stream, attention, the loop expansion),
not cleanups.

### MMID plan, step 1

`build_mmid_plan()` now holds the route and the two graph-capture flags.
`ggml_sycl_mul_mat_id_needs_sync()` and `mul_mat_id_reorders_src0()` are
one-line wrappers over it, so the mirrored predicates in item 2 are gone.
The dispatcher still uses the same predicates directly; switching it to the
plan is the next step, before splitting the host path.

Regression check: PPL 1.1095 +/- 0.03156 (was 1.1094 +/- 0.03150), France
question unchanged, graphs reused 47.

### MMID plan, step 2

The dispatcher now gates the fused decode path on `plan.route`. The XMX
grouped attempt is `mmid_try_device_sched()` and the whole host fallback is
`mmid_run_host()`, so the top-level `ggml_sycl_mul_mat_id()` is small.

The device-scheduled attempt is still called unconditionally rather than on
`plan.route == device_sched`: the Q8_0-to-F32 conversion changes the
eligibility after the plan is built, and the XMX path cannot be tested on this
host. The helper's own `grouped_ok` check is the real gate.

Next: split `mmid_run_host()` into prepare / run / finish, which is the part
that still owns the schedule vectors, the pool buffers, and the `prev_event`.

## Remaining after the MMID split

| # | item | where | gravity | ease | perf impact of fixing | status |
|---:|---|---|---|---|---|---|
| 1 | `mmid_run_host` still mixes prepare / run / finish | `ggml-sycl.cpp:5979` | High | Medium | None | open; dispatcher is now small |
| 2 | device-sched helper not gated by the plan and untested here | `ggml-sycl.cpp:5909` | Medium | Easy, but no XMX to test | None | open; code moved verbatim |
| 3 | `ctx.mmid` state and pool buffer lifetimes | `common.hpp:509`, `mmid_run_host` | High | Medium | None to small positive | open; now isolated in one helper |
| 4 | Env knob sprawl | `ggml-sycl.cpp:440-492` | Medium | Medium | None | open |
| 5 | Inkling 2 chain detection x3 | `sycl/inkling2.cpp:311`, `cpu:83`, `cuda:1300` | Medium | Hard | None | open |
| 6 | FA dispatch decision tree | `fattn.cpp:108-290` | Medium | Medium | None directly | open |
| 7 | FA GQA condition dup | `fattn.cpp:136`, `fattn-tile.hpp:1169` | Low | Easy | None | open |
| 8 | Stream ticket heuristic | `llama-stream.cpp:134` | Low-Med | Easy | Small positive for >8-use graphs | open |
| 9 | CTRL_OUT dead path | `sycl/inkling2.cpp:222`, `:305` | Low | Easy | None | open |
| 10 | Inkling 2 model graph size | `src/models/inkling2.cpp:323` | Medium | Medium | None | open |
| 11 | Upstream giant switches | `ggml-sycl.cpp:7670`, `:6417`; `mmvq.cpp:2381` | Medium | Hard / out of scope | None | open |

Done: item 2 from the first table (the mirrored graph-capture predicates are
now `build_mmid_plan`), and the top-level part of item 1 (the dispatcher no
longer contains the host body).

### MMID host class, step 3

`mmid_run_host` is now `mmid_host_run` with `prepare()`, `run_grouped()`,
`run_per_expert()`, `check_grouped()`, and `finish()`. The per-call pool
buffers (`src1_contiguous`, `dst_contiguous`, `dev_row_mapping`,
`dev_skipped`) are class members, so they cannot be freed while a kernel still
reads them. The schedule vectors stay in `ctx.mmid` because gate/up and down
share them. The decode fallback is `mmid_run_host_decode`.

Validation: PPL 1.1094 +/- 0.03149, France question unchanged, pp512 FA off
33.03 +/- 0.26 t/s (the first run was 32.24, the second 33.03; the pre-split
run was 33.20, so no meaningful change).

Still related and open: the duplicated skipped-row zero kernel (host
`k_zero_dst_rows` vs the device-sched inline kernel), a generic
`copy_to_device(pool_alloc &, ...)` helper, and gating the device-sched attempt
on the plan once the Q8_0/XMX case is testable.

### MMID skipped-row zero and copy helper

`mmid_zero_skipped_rows()` is now the only zero-skip kernel: it reads ids on
the device and is used by both the device-scheduled path and the host
`prepare()`. `k_zero_dst_rows` and the `dev_skipped` buffer are gone. The host
still checks `skipped_row_dst.empty()` to skip the launch in the common case.

`mmid_copy_to_device()` wraps the `pool_alloc` + `memcpy` pair for
`dev_row_mapping`, so the host-vector lifetime rule is one function.

Validation: PPL 1.1093 +/- 0.03149, France question unchanged, pp512 FA off
33.00 +/- 0.29 t/s (the 32.60 run was noise; the pre-change runs were 33.03
and 33.20).

Left: `skipped_row_dst` is only a boolean now and could be reduced to one, and
the device-sched attempt still is not gated on the plan.

## Remaining after the MMID class

The MMID cluster is down to three minor leftovers:

| # | item | where | gravity | ease | perf impact of fixing |
|---:|---|---|---|---|---|
| 1 | `skipped_row_dst` is only a boolean now | `common.hpp:520`, `mmid_host_run::prepare` | Low | Easy | None |
| 2 | Device-sched attempt not gated on the plan | `ggml-sycl.cpp:5927` | Medium | Easy, but no XMX to test | None |
| 3 | Decode helper repeats the row setup of the class constructor | `mmid_run_host_decode` | Low | Easy | None |

Everything else:

| # | item | where | gravity | ease | perf impact of fixing |
|---:|---|---|---|---|---|
| 4 | Env knob sprawl | `ggml-sycl.cpp:440-492` | Medium | Medium | None |
| 5 | Inkling 2 chain detection x3 | `sycl/inkling2.cpp:311`, `cpu:83`, `cuda:1300` | Medium | Hard | None |
| 6 | FA dispatch decision tree | `fattn.cpp:108-290` | Medium | Medium | None directly |
| 7 | FA GQA condition dup | `fattn.cpp:136`, `fattn-tile.hpp:1169` | Low | Easy | None |
| 8 | Stream ticket heuristic | `llama-stream.cpp:134` | Low-Med | Easy | Small positive for >8-use graphs |
| 9 | CTRL_OUT dead path | `sycl/inkling2.cpp:222`, `:305` | Low | Easy | None |
| 10 | Inkling 2 model graph size | `src/models/inkling2.cpp:323` | Medium | Medium | None |
| 11 | Upstream giant switches | `ggml-sycl.cpp:7750`, `:6497`; `mmvq.cpp:2381` | Medium | Hard / out of scope | None |

Done in this pass: MMID plan (item 2 of the first table), host class split
(items 1 and 3), skipped-row zero dedup, and the host-to-device copy helper.

### Easy cleanup pass

- `skipped_row_dst` is now `bool has_skipped` in the schedule; the vector and
  its mappings are gone.
- `mmid_init_row_tensors()` is shared by the host class and the decode helper.
- The stream ring logs once when a graph runs out of tickets instead of
  silently keeping host weights.
- `fattn_gqa_mask_ok()` is shared by the dispatcher and the tile launcher.
- The disabled `CTRL_OUT` fusion and its env knob are removed.

Validation: PPL 1.1097 +/- 0.03160 under load ~9, France question unchanged,
graphs reused 47. The pp512 FA-off run was 32.03 t/s at load 6.5, so it is not
comparable to the 33.0 runs at lower load.

## Remaining after the easy pass

| # | item | where | gravity | ease | perf impact of fixing |
|---:|---|---|---|---|---|
| 1 | Device-sched attempt not gated on the plan | `ggml-sycl.cpp:5927` | Medium | Easy, but no XMX to test | None |
| 2 | Host class repeats `opt_for_reorder_id` | `ggml-sycl.cpp:6179` | Low | Easy | None |
| 3 | Env knob sprawl | `ggml-sycl.cpp:440-492` | Medium | Medium | None |
| 4 | Inkling 2 chain detection x3 | `sycl/inkling2.cpp:...`, `cpu:83`, `cuda:1300` | Medium | Hard | None |
| 5 | FA dispatch decision tree | `fattn.cpp:108-290` | Medium | Medium | None directly |
| 6 | Inkling 2 model graph size | `src/models/inkling2.cpp:323` | Medium | Medium | None |
| 7 | Upstream giant switches | `ggml-sycl.cpp:7750`, `:6497`; `mmvq.cpp:2381` | Medium | Hard / out of scope | None |

Watch items, not in the table:

- `resolve_fused_ops` (`src/llama-context.cpp:683`) builds a full probe graph and
  compares the fused node's backend with the layer's device. Clever, but hard to
  change and only a startup cost.
- `fused-gemm.cpp` is the XMX grouped GEMM, ~1530 lines. It is not exercised on
  this host and should be left alone.

Done across the MMID pass: plan, host class split, skipped-row zero dedup, copy
helper, and the easy pass (has_skipped, row setup, stream warning, FA GQA
helper, CTRL_OUT removal).
