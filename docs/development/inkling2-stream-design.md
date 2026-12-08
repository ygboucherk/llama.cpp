# Inkling 2 host-weight streaming: generalized design

Status: first implementation landed in `src/llama-stream.cpp` and the expert
ring in `src/llama-moe-cache.cpp`. This document remains the design reference.

Scope:

- all host-resident weights of layers assigned to a GPU, not only MoE experts;
- SYCL first, Vulkan later;
- raw bytes as the bank format; Q8_0 kept only as a reference mode;
- worker pool with `memcpy`/`pread`, no `io_uring`;
- hard cap on unreclaimable memory, `LLAMA_PINNED_BUDGET_MIB` (3 GiB target).

The existing expert-only path is documented in
[inkling2-streaming.md](inkling2-streaming.md). This document describes how to
generalize it and how to measure the result before committing to the code.

## 0. Implementation status

The first version is in:

- `src/llama-stream.cpp`: dense stream cache, shared USM ring, tickets.
- `src/llama-moe-cache.cpp`: expert ring with a configurable depth.
- `src/llama-graph.cpp`: `build_lora_mm` substitution and backend forcing.

Controls:

```text
--stream-weights                    keep the weights in the CPU buffer and stream them for prefill
LLAMA_STREAM_CACHE_MIB=<n>          dense stream bank budget, default 128, 0 disables
LLAMA_STREAM_CACHE_DEPTH=<n>        layers prefetched ahead, default 2
LLAMA_MOE_CACHE_PREFETCH_DEPTH=<n>  expert ring depth, default 2
LLAMA_PINNED_BUDGET_MIB=<n>         total pinned budget, clamps both caches
```

`--stream-weights` is a load-time mode. It forces the weights to the CPU
buffer, keeps the layer assignment from `-ngl`, and disables op offload by
default. `-ot` remains the per-tensor escape hatch.

Behavior and limits:

- The bank is a shared USM ring. `n_slots = min(depth + 1, budget / max_layer_bytes)`.
- Only transformer-layer dense weights are streamed. The output head is
  excluded for now: on the 2-expert slice it alone was 234 MiB per slot, which
  inflated the ring and caused thrash. The output stays on the host until it
  gets a dedicated single-slot buffer.
- A dense matmul is forced to the GPU only when `ggml_backend_supports_op`
  passes for the actual activation shape. Otherwise the original host weight
  is used. This prevents the bank from being filled while the op runs on the
  CPU.
- The dense stream is used only when `n_tokens > 32`, the same prefill
  boundary as the MoE cache. Decode reads the host weights. Applying the ring
  to decode produced no output in a `llama-cli` test; with the gate, the
  output matches the baseline.
- The bank is pinned. Keep `LLAMA_STREAM_CACHE_MIB` small, and set
  `LLAMA_PINNED_BUDGET_MIB` to the real system cap.
- The expert ring uses the same budget logic; with a small bank it falls back
  to fewer slots automatically.

## 0.1 First measurements

Tensor sizes from the full GGUF header, no load:

| item | size |
|---|---:|
| model file | 7.23 GiB |
| expert tensors | 6.08 GiB |
| dense transformer weights, all 24 layers | 696.1 MiB |
| largest dense layer (layer 11) | 37.94 MiB |
| output head | 234.7 MiB |
| token embedding | 234.7 MiB |

With the default 128 MiB budget and depth 2, the dense ring is:

```text
slots = min(3, 128 MiB / 37.94 MiB) = 3
bank  = 3 * 37.94 MiB = 113.83 MiB
```

The output head and token embedding are excluded from the ring. The output
head alone was 234 MiB per slot on the slice; including it inflated the ring
to 469 MiB and caused thrash. The output is still on the host.

Slice (`inkling2-slice2.gguf`, 1.21 GiB, 1.98 B):

| test | baseline, dense on CPU | stream 128 MiB, depth 2 |
|---|---:|---:|
| pp8 | 14.12 t/s | 11.02 t/s |
| pp64 | 45.60 t/s | 39.63 t/s |
| pp128 | 51.54 t/s | 46.27 t/s |
| pp256 | 55.69 t/s | 58.35 t/s |
| pp512 | 58.01 t/s | 56.05 t/s |

Full model (`Inkling-2-Mini-UD-IQ1_S.gguf`, 7.22 GiB, 26.07 B):

| test | baseline, dense on CPU | stream 128 MiB, depth 2 |
|---|---:|---:|
| pp64 | 8.50 t/s | 7.95 t/s |
| pp128 | 11.62 t/s | 15.96 t/s |
| pp256 | 14.96 t/s | 16.62 t/s |
| pp512 | - | 21.98 t/s |
| pp1024 | - | 17.77 t/s |

Conditions: SYCL, `-p N -n 0 -ngl 99 -ot ".*=CPU" -nopo 1 -r 1`. The
equivalent load-time mode is `--stream-weights -nopo 1`. Single repeat. The slice runs used explicit 128 MiB before it became the default;
the default produces the same 110.51 MiB bank on the slice. The full model is
larger than RAM; its mapping is reclaimable page cache and the runs used swap.
The pp1024 run was made while the PC was in use, so it is not a clean number.
The slice pp8 row predates the `n_tokens > 32` gate; pp8 now uses the host
path and should match the baseline.

Findings:

- The output head inflated the ring and caused pinned-memory thrash. It is
  now excluded.
- The streamed matmul was initially not forced to the GPU, so the bank was
  pinned while the CPU did the math. It is now forced only when
  `ggml_backend_supports_op` passes.
- The slice crosses over at pp256; the full model crosses over between pp64
  and pp128 and is clearly faster at pp128 and pp256.
- The bank stays at 113.83 MiB on the full model and 110.51 MiB on the slice.
  Total buffer memory is about 114-119 MiB above baseline. The model mapping
  dominates the total and is not pinned.
- The full model reaches 21.98 t/s at pp512. The pp1024 drop is memory
  pressure and machine load, not a bank-size change.
- Decode is gated to the host path. The ungated ring produced no text for a
  simple prompt; with the gate, the output matches the baseline at 0.8 t/s.
- The looped `inkling2_loop` graph needs one ticket per layer use, not one per
  layer. The old per-layer ticket reused the same host tensor when a block was
  revisited, so the scheduler did not refill the bank after the slot had been
  overwritten.
- The ring is keyed by graph use, not by block. The graph records the layer of
  every streamed use at build time, slot = use % n_slots, and use u + depth is
  prefetched into slot (u + depth) % n_slots. This keeps prefetch for
  `inkling2_loop`; the old block-index schedule assumed `il + depth` was the
  next layer, which a looped graph does not guarantee.
- With the loop fix, the 2 KB PPL is 2539 (stream) vs 2596 (no stream), within
  the slice noise. Before the fix the stream PPL was 200058.
- With use-index prefetch, the 8 KB PPL is 2461 at depth 2, 2279 at depth 1 and
  2415 with streaming disabled; the spread is slice noise. Prefetch stays on
  unconditionally. The slice pp128 timing is neutral, and the full model is the
  target; the schedule is not gated on these numbers.
- The tiled IQ1_S/Q2_0 dense prefill kernel is enabled by
  `GGML_SYCL_MMVQ_IQ_TILED` (default 1) for 9-64 columns. It improved pp64
  from 7.95 to 10.77 t/s on the full model and was neutral to slightly slower
  at pp128, so the gate keeps pp128+ on the dequant path.
- The tiled MMVQ kernels counted the same dot in every lane and summed all 32
  lanes, so Q2_0 and IQ1_S were overcounted 16x and 4x. They now guard
  `lane < qi/vdr`; the Q2_0 and IQ1_S backend tests pass.
- The Q8_0 reference path fuses Q2_0 dequant with Q8_0 quantization (scalar and
  AVX2), removing the F32 intermediate. At pp256 the conditioning fell from
  59.3 s to 50.3 s of CPU-thread time.
- The default expert bank is raw, 2880 MiB, and reserves two whole layers per
  group. All groups reach `n_ring = 2`. The footprint is about 3.42 GiB
  non-reclaimable including compute, and pp256 is 7.38 t/s.
- Flash attention now gathers the K/V rows named by
  `ggml_flash_attn_ext_rows`; `-fa on` works on the looped model. The automatic
  probe still disables FA, and its speedup is not measured.
- Q2_0 and NVFP4 have fused-GEMM A-stages, but the grouped path is F32-only.
  The real model uses Q8_0 expert activations, so the grouped path is skipped;
  the Q2_0/NVFP4 gather bits also select a wrong Q2_0 x Q8_0 path. The default
  mask keeps them off. Q8_0 B support is the next step.
- `GGML_SYCL_MMID_CHECK=1` compares the grouped and per-expert outputs on the
  same bank data and logs the first divergence.

## 1. Why generalize

The current cache only handles `ffn_{gate,up,down,gate_up}_exps` of layers
whose experts are all host-resident. Dense weights, attention weights and the
output head are not streamed: they are either device-resident or computed on
the CPU. That is enough for the current best configuration, but it is not a
general host-weight stream.

The generalized path must answer three questions for every host weight used by
a GPU op:

1. which bank view does the graph use;
2. when is the bank filled;
3. who pays for the memory.

The current code answers these for experts with a slot map and a copy
callback. The generalization keeps that mechanism and makes the tensor set
dynamic.

The chosen path is raw for all streamed weights. The bank type equals the
source type, so the graph sees the same type and only the data pointer
changes. This removes CPU conditioning entirely: the producer is a plain
copy, and the GPU pays the dequant. Both the dense ring and the expert ring use
this path. The expert bank reserves two whole layers per group when the budget
allows, so the prefill ring is depth 2.

## 2. What already exists

Reusable pieces:

- `llama_moe_cache_is_host_weight()` (`src/llama-moe-cache.cpp:494`) is the
  right predicate for a streamable weight.
- `bindings` (`:609`) already maps a host tensor to a bank view.
- `llama_context::sched_copy_experts()` (`src/llama-context.cpp:3150`) is the
  scheduler hook. It is called for host weights that need a copy, before the
  split computes (`ggml/src/ggml-backend.cpp:2135`).
- The slot map trick (`src/llama-moe-cache.cpp:1465`) already forces a host
  tensor to the GPU backend and starts a split, which is what a ticket needs.
- `LLAMA_PINNED_BUDGET_MIB` (`src/llama-context.cpp:610`) and
  `llama_get_memory_breakdown()` (`src/llama-ext.h:117`) are the budget hooks.
- `LLAMA_MOE_CACHE_TIMING` and `GGML_SCHED_TIMING` already report the
  producer/consumer split at a coarse level.

Expert-specific pieces that must be generalized:

- `llama_moe_cache_layer_experts()` (`:301`) only returns expert tensors.
- `build_lookup()` / `build_experts()` (`:1429`, `:1487`) are tied to
  `MUL_MAT_ID`.
- `max_batch` and the `prefill` flag (`:554`, `:589`) separate prefill and
  decode.
- The single `pf_thread` (`:595`) is one layer deep and joined in `copy()`
  (`:1240`).

## 3. Terminology

- `whole`: a weight that is used in full on every token (dense, attention,
  output). The bank holds the full tensor.
- `paged`: an expert weight. The bank holds `n_slots` experts and an LRU
  decides which ones.
- `D`: number of layers prefetched ahead.
- `n_slots = D + 1`: the ring has one slot for the layer in use plus `D`
  slots being filled. A "double buffer" is `D = 1`, `n_slots = 2`.
- `producer`: time to read and condition one layer.
- `consumer`: GPU compute time for one layer.
- `slot`: one layer bank, or one staging buffer for a device bank.

Depth only raises throughput when `producer < consumer`. When
`producer > consumer`, a deeper ring hides latency but the GPU still starves.
This is the first thing the measurement plan decides.

## 4. Design

### 4.1 Registry

At context init, walk `model.layers`. For each layer assigned to a GPU
(`model.dev_layer(il)`), collect the weights that are host-resident and used
by a GPU op. Register each tensor once:

```cpp
struct stream_tensor {
    ggml_tensor * src;   // host weight, in the mmap
    ggml_tensor * bank;  // bank view used by the graph
    int32_t       il;
    bool          whole; // true: full copy, false: paged expert
};
```

The registry replaces `bindings` and keeps the `tensor_refs` count for tensors
shared by more than one layer. Shared tensors must not be evicted while
another layer still uses them; the current `evict_layer()` already checks this
(`src/llama-moe-cache.cpp:1203`).

A layer can have both kinds: dense weights are `whole`, experts are `paged`.
The registry is per device, because each GPU gets its own bank and budget.

### 4.2 Graph substitution

The central hooks are `build_lora_mm()` and `build_lora_mm_id()`
(`src/llama-graph.cpp:1809`, `:1885`). Most dense matmuls go through
`build_lora_mm`; experts go through `build_lora_mm_id`. Add:

```cpp
w = stream ? stream->get(w) : w;
```

at the top of both, and replace the current `cached ? moe_cache->get_experts(w) : w`
with the same helper. Then audit the direct `ggml_mul_mat(ctx0, w, ...)` uses
that do not go through `build_lora_mm` and route them through the helper.

Three mappings must survive the substitution:

- Hadamard: `build_hadamard_input(w, cur)` and
  `llama_verify_hadamard_graph()` key rotations by the original weight. The
  registry must expose `orig(bank) -> src`, as the current verify code does
  for `moe_cache->get_experts()` (`src/llama-context.cpp:37`).
- LoRA: `get_weight(w)` and `w_s` are keyed by the original weight. Keep the
  original `w` for those lookups, and use the bank view only for the matmul.
- Type: with raw banks the bank type is the source type, so the graph sees
  the same type and only the data pointer changes. With Q8_0 the graph sees
  the bank type; the original type is only needed for the source read.

Fusions (`ggml/src/ggml-sycl/inkling2.cpp`, `ggml-cpu/inkling2.cpp`,
`ggml-cuda/inkling2.cu`) can read weights directly. Each fusion that accepts a
streamed tensor must either be disabled for that tensor or taught to read the
bank view. This is the main integration risk.

Source assignment is a separate concern. To stream all weights, the source
tensors must stay in the CPU buffer (the mmap) while the graph uses bank
views on the GPU. Today `-ngl` ties weight placement to op placement, and
`-ot` / `-ncmoe` force individual tensors to the CPU. The stream path
decouples the two: the source is a host weight, the bank view is the device
weight, and the op follows the bank view. `--stream-weights` sets the whole
model to this mode; `-ot` remains the per-tensor escape hatch. The budget must
be computed after this assignment, because the model's device buffers shrink
when the source weights move to the CPU.

### 4.3 Ticket

The scheduler calls the copy callback only for a host weight that needs a
copy (`ggml/src/ggml-backend.cpp:2135`). A dense weight that is replaced by a
device bank view no longer triggers a copy, so it needs a ticket.

A ticket is a small host tensor in the same `WEIGHTS` buffer as the slot maps:

```cpp
ggml_tensor * ticket = ggml_new_tensor_1d(ctx_host, GGML_TYPE_I32, 1);
// consumed by a GPU op, forced to the cache backend
ggml_tensor * t = ggml_get_rows(ctx0, ticket, zero_ids);
ggml_backend_sched_set_tensor_backend(g.sched, t, backend);
ggml_build_forward_expand(g.gf, t);
```

The callback matches `src == ticket` and:

1. waits for slot `il % n_slots` to be ready;
2. starts the fill for layer `il + D` into the free slot;
3. returns true, so the normal copy is skipped.

The ticket value is irrelevant. The op only exists to make the scheduler
request a copy at the start of the layer; the callback intercepts it. The
existing slot map is the same mechanism, so the ticket can reuse its buffer
and its callback.

Place one ticket at the start of each streamed layer, before the first dense
op. For a layer with experts, the slot map is later in the layer and cannot
protect the dense weights, so the start-of-layer ticket is still needed.

Risk: a 1-element host weight may be optimized away or may not be marked as
requiring a copy. Validate with a unit test that the callback fires. Fallback:
use the layer's slot map as the ticket, or make the ticket `[n_expert]`
instead of `[1]`.

### 4.4 Ring and workers

Replace `pf_thread` with a ring of `n_slots = D + 1` slots. Each slot has:

```cpp
struct slot {
    ggml_backend_buffer_ptr buf;          // shared USM or pinned staging
    std::vector<ggml_tensor *> banks;     // one per streamed tensor
    std::atomic<int> state;               // EMPTY, FILLING, READY, IN_USE
};
```

At ticket `il`:

- wait for `slot[il % n_slots]` to be `READY`;
- mark it `IN_USE`;
- the slot of `il - 1` is now free because `n_slots = D + 1` (for the first
  `D` layers it is an empty slot); mark it `EMPTY`;
- start a worker job for `il + D` into that free slot.

Workers read the source tensors and write the bank. With raw banks the read
and the write are one `memcpy`; Q8_0 is the reference mode where the worker
reads, dequantizes, quantizes and writes. The existing `condition_rows()`
(`:345`) and `copy_rows_parallel()` (`:463`) are the starting points. The
worker pool is sized to the number of cores that are not busy with the CPU
fallback.

The scheduler already orders splits with events: the next split's copies wait
for the previous split's compute. The ring relies on that ordering to know
that a slot is no longer read by the GPU. Do not add another synchronization
unless a backend violates that ordering.

### 4.5 Format: raw by default

Raw is the default for every streamed weight. The bank type is the source
type, the worker is a `memcpy`, and the GPU dequantizes as part of the
matmul. There is no CPU conditioning stage, so the producer is limited by
memory and SSD bandwidth, not by dequant/quantize throughput.

The current measurements show why this matters. On the full model at pp64,
Q8_0 conditioning is about 27.5 s while the GPU compute is roughly 12-14 s.
A deeper ring cannot fix that; the producer is the wall. Raw removes the
wall entirely.

The cost moves to the GPU. Raw IQ1_S/Q2_0 prefill needs a backend kernel that
consumes the raw blocks directly. The current SYCL MMVQ kernels cover those
types for decode only (`ne12 == 1`); a prefill path may dequantize to F32
before the GEMM. That cost is already part of the accepted GPU compute
constraint, but it must be measured per tensor class. If a dense raw matmul
falls back to a slow path, that tensor is the first candidate for Q8_0.

Q8_0 remains available as a reference mode, and as a per-bank option for a
paged expert bank. F32 is not a streaming format under a 3 GiB cap.

### 4.6 Budget

The budget must be enforced at allocation time, not by a one-shot clamp.
Define:

```text
B_cap     = LLAMA_PINNED_BUDGET_MIB (3 GiB target)
B_model   = non-host model buffers
B_kv      = non-host KV cache
B_compute = scheduler compute buffers
B_staging = pinned staging rings
B_tickets = slot maps and tickets
B_avail   = B_cap - B_model - B_kv - B_compute - B_staging - B_tickets
n_slots   = clamp(floor(B_avail / slot_bytes), 1, D_max + 1)
D         = n_slots - 1
```

`slot_bytes` is the sum of the streamed tensor bytes of one layer in the
chosen bank format. For raw banks the type is unchanged:

```text
slot_bytes = sum(ggml_nbytes(t))
```

For reference, Q8_0 is:

```text
slot_bytes = sum(ggml_row_size(GGML_TYPE_Q8_0, ne0) * ne1 * ne2)
```

The exact compute size is only known after `sched_reserve()`, and the cache
must exist before `sched_reserve()` because the reserve graph uses it. A hard
cap therefore needs a two-phase reserve:

1. build the cache in measurement mode (`no_alloc = true`);
2. reserve the scheduler and read `backend_buf_exp_size`;
3. compute `B_avail`;
4. allocate the bank with the final size.

Until that exists, the budget is advisory, as the current docs already say.

### 4.7 Page cache

The source is an mmap, so a read is a page fault plus a copy. Two policies:

- `whole` weights are used every token. Keep their pages if the budget
  allows; otherwise re-read them every layer.
- `paged` experts are used once per prefill. Evict them after the bank copy,
  but only if the CPU fallback does not need them.

Replace the blanket `MADV_DONTNEED` (`:1195`) with `MADV_COLD` and let the
kernel decide. Add a counter for major/minor faults so the measurement plan
can see whether the policy helps.

### 4.8 Prefill and decode

Prefill can prefetch whole layers because the router is not needed: every
expert of the layer is streamed. Decode cannot: the selected ids are produced
inside the layer, so layer N+1's miss set is unknown until layer N has run.
Deeper prefetch is a prefill optimization.

For decode:

- keep the paged LRU and the demand upload;
- parallelize the upload, which is the measured 890 ms/token cost;
- do not build a deep ring for the miss set.

Unifying prefill and decode is a later step. The first implementation should
keep the existing split: prefill uses the ring, decode uses the LRU.

## 5. Interfaces

Sketch, not final code:

```cpp
// src/llama-stream.h
struct llama_stream_lookup {
    int32_t       il = -1;
    ggml_tensor * ticket = nullptr;
};

class llama_stream_cache {
public:
    llama_stream_cache(const llama_model & model, bool no_alloc,
            const std::vector<ggml_backend_t> & backends,
            const std::vector<ggml_backend_buffer_type_t> & bufts,
            size_t budget, int depth, bool raw);

    // bank view, or nullptr if w is not streamed
    ggml_tensor * get(const ggml_tensor * w) const;

    // add the start-of-layer ticket and register the callback
    llama_stream_lookup build_lookup(const llm_graph_context & g, int32_t il) const;

    // scheduler copy callback
    bool copy(ggml_backend_t backend, const ggml_tensor * src,
              ggml_tensor * dst, ggml_cgraph * graph);

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const;
};
```

The existing `llama_moe_cache` can be renamed or wrapped. Keeping the name
until the dense path is proven avoids a large rename diff.

## 6. Budget math

Known sizes from `inkling2-sycl.md` and `inkling2-streaming.md`:

| quantity | value |
|---|---:|
| model | 7.22 GiB |
| expert layer, Q8_0 | about 1.08 GiB |
| expert layer, IQ1_S raw | about 0.20-0.27 GiB |
| whole layer, Q8_0 | about 1.6 GiB |
| whole layer, raw | about 0.30 GiB |

With `n_slots = D + 1`:

| stream | format | D | bank |
|---|---|---:|---:|
| all weights | raw | 1 | 0.6 GiB |
| all weights | raw | 2 | 0.9 GiB |
| all weights | raw | 3 | 1.2 GiB |
| experts only | raw | 2 | 0.6-0.8 GiB |
| experts only | Q8_0 | 1 | 2.16 GiB |
| experts only | Q8_0 | 2 | 3.24 GiB |
| all weights | Q8_0 | 2 | 4.8 GiB |

The table already excludes `B_model`, `B_kv`, `B_compute` and `B_staging`.
Raw all weights fits at D = 2 and still leaves room at D = 3. Q8_0 does not
fit for a full layer under a 3 GiB cap; it stays a reference mode and a
per-bank option for a paged expert bank.

The chosen configuration is raw all weights, D = 2. The measurement plan
checks whether D = 3 is worth the extra 0.3 GiB; if the producer is faster
than the GPU, D = 2 is enough.

## 7. Measurement plan

Run this before changing behavior. The goal is the per-layer producer and
consumer times, and the real memory breakdown.

Environment guard:

- check `MemAvailable` and swap before each run;
- do not run while the machine is under pressure (this host was at 1.3 GiB
  available and 6.2 GiB swap during the design);
- use `-r 1` for the first pass, then repeat the best configuration.

Builds:

```sh
source /opt/intel/oneapi/setvars.sh
```

Baseline and current cache:

```sh
# CPU experts, GPU attention
LLAMA_MOE_CACHE_TIMING=1 GGML_SCHED_TIMING=1 \
build-sycl/bin/llama-bench -m ~/models/Inkling-2-Mini-UD-IQ1_S.gguf \
  -p 64 -n 0 -ngl 99 -ncmoe 99 -r 1

# raw prefill cache, D = 2 (three slots)
LLAMA_MOE_CACHE_PREFILL=1 LLAMA_MOE_CACHE_PREFILL_RAW=1 \
LLAMA_MOE_CACHE_TIMING=1 GGML_SCHED_TIMING=1 \
build-sycl/bin/llama-bench -m ~/models/Inkling-2-Mini-UD-IQ1_S.gguf \
  -p 64 -n 0 -ngl 99 -ncmoe 99 --moe-cache-mib 512 -r 1

# raw prefill cache, D = 3 (four slots)
LLAMA_MOE_CACHE_PREFILL=1 LLAMA_MOE_CACHE_PREFILL_RAW=1 \
LLAMA_MOE_CACHE_TIMING=1 GGML_SCHED_TIMING=1 \
build-sycl/bin/llama-bench -m ~/models/Inkling-2-Mini-UD-IQ1_S.gguf \
  -p 64 -n 0 -ngl 99 -ncmoe 99 --moe-cache-mib 768 -r 1

# Q8_0 reference, same D = 2
LLAMA_MOE_CACHE_PREFILL=1 LLAMA_MOE_CACHE_TIMING=1 GGML_SCHED_TIMING=1 \
build-sycl/bin/llama-bench -m ~/models/Inkling-2-Mini-UD-IQ1_S.gguf \
  -p 64 -n 0 -ngl 99 -ncmoe 99 --moe-cache-mib 1024 -r 1
```

The all-weights raw command is the same once the generalized registry exists:
the bank holds the whole layer instead of the expert subset, and `--moe-cache-mib`
is replaced by the budget-derived size. Until then, the expert raw path is the
closest measurement.

Decode, for the demand path:

```sh
LLAMA_MOE_CACHE_TIMING=1 GGML_SCHED_TIMING=1 \
build-sycl/bin/llama-bench -m ~/models/Inkling-2-Mini-UD-IQ1_S.gguf \
  -p 0 -n 32 -ngl 99 -ncmoe 99 --moe-cache-mib 1024 -r 1
```

`LLAMA_MOE_CACHE_TIMING_CSV=<path>` writes one row per layer:
`layer,read_ms,cond_ms,upload_ms,wait_ms`. `llama-bench` also prints a
`llama-bench: memory:` block after the context is created, with model,
context and compute bytes per buffer type.

Record per run:

- `t/s` for prefill and decode;
- `read`, `cond`, `upload`, `join` from `LLAMA_MOE_CACHE_TIMING`;
- the per-layer CSV from `LLAMA_MOE_CACHE_TIMING_CSV`;
- `cpu` and `dev` split time from `GGML_SCHED_TIMING`;
- `llama_get_memory_breakdown()` by buffer type, from the `llama-bench` log;
- peak RSS from `/proc/<pid>/status` or `memguard`;
- `MemAvailable` and swap before and after;
- major/minor faults from `/proc/<pid>/stat`, or
  `perf stat -e minor-faults,major-faults`.

Decision rules:

- raw removes conditioning, so the producer is `read`; if `read > gpu`,
  depth will not raise throughput, and the stream is SSD-bound;
- if `read > gpu`, `D = ceil(read / gpu) + 1` smooths bursts but cannot beat
  the read rate;
- if `gpu > read`, `D = 2` is enough;
- if the bank does not fit, reduce the streamed set first, then D;
- Q8_0 is measured only as a reference; it is not a fallback under the cap.

## 8. Phasing

Phase 0: instrumentation and budget audit. No behavior change.

- add per-layer `read`, `cond`, `wait` counters to the existing timing;
- print `llama_get_memory_breakdown()` from `llama-bench`;
- run the measurement plan;
- accept: a CSV and a summary, no t/s regression.

Phase 1: ring refactor, experts only.

- replace `pf_thread` with the `D + 1` ring;
- raw is the primary format, D = 2 and 3; Q8_0 stays as a reference;
- keep the existing graph path;
- accept: same PPL, raw D = 2 improves prefill, no OOM.

Phase 2: dense registry and ticket.

- add `whole` tensors one class at a time (`attn_q`, then all dense);
- add the start-of-layer ticket;
- keep Hadamard, LoRA and fusions working;
- accept: dense weights stream, PPL matches, fusion tests pass.

Phase 3: non-shared upload.

- add a separate copy queue and events for device banks;
- SYCL first; Vulkan only if a CPU-writable bank is available;
- accept: upload overlaps compute, no regression on shared USM.

Phase 4: hard budget.

- two-phase reserve, budget at allocation time;
- include KV, compute, staging and tickets;
- accept: RSS under the cap for every configuration, and
  `llama_get_memory_breakdown()` matches the process.

## 9. Risks

- Ticket firing: a 1-element host weight may not require a copy. Test it; fall
  back to the slot map or a larger ticket.
- Fusions: a fused op that reads weights directly bypasses the bank view.
  Audit each fusion before enabling the stream for its tensors.
- Hadamard and LoRA: the substitution must keep the original-to-bank mapping.
- Raw dense prefill: a backend that dequantizes raw blocks to F32 before the
  GEMM will make raw dense weights slower than expected. Measure each tensor
  class; keep Q8_0 as a per-bank reference if a dense raw path is too slow.
- Source assignment: `--stream-weights` keeps the source on the host and the
  bank on the device; `-ot` is the per-tensor override.
- Copy queue: SYCL shared USM is the only true zero-copy path today. Vulkan
  needs host import or a staging ring; do not assume parity.
- Decode: the miss set is data-dependent. Do not spend the ring on it.
- Memory pressure: the host is small. A run that fits on an idle machine may
  OOM when a browser is open.

## 10. Non-goals

- GPU expert GEMM optimization. That is a separate workstream.
- Multi-GPU and tensor parallelism. The current cache rejects tensor split.
- Windows and non-Linux page-cache policies.
- Changing the GGUF format or the quantization of the model.

## 11. Open questions

1. Does the ticket mechanism fire reliably for a 1-element host weight, or
   should the first implementation reuse the layer's slot map?
2. Which dense tensor class is the first target: `attn_q`, `attn_output`, or
   the output head?
3. Does the SYCL backend have a raw IQ1_S/Q2_0 prefill path for dense
   `MUL_MAT`, or does it dequantize to F32? The answer decides whether dense
   weights can stay raw.
4. Should the first implementation keep prefill and decode separate, or unify
   them from the start?
