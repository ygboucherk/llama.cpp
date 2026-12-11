# Inkling 2 weight streaming

This note covers the CPU-prefetch / GPU-compute path for Inkling 2 on the
Alder Lake GT2 iGPU (Iris Xe, 80 EU). It describes the current defaults, the
ring behavior, page-cache handling, the Vulkan q8_0 fix, and the measured
results.

## Recommended setup

For this fork on this host (7.22 GiB model, about 7.5 GiB RAM), the recommended
configuration is:

- `-ngl 99` with `--stream-weights` (the default): the model stays in the
  reclaimable mmap and the ring streams whole layers to the GPU for prefill;
- op offload disabled (the default): the token embedding, the output norm, the
  output res query and the output head stay on the CPU instead of being copied
  to the device per graph;
- the default ring depth 2, which is 3 slots and about 1.22 GiB.

That is a memory-first setup: it makes the 7.22 GiB model usable on this host.
It is not the fastest setup for a machine that can hold the whole model in
VRAM. There, load the weights normally (`--no-stream-weights` or
`--stream-weights 0`) and enable op offload (`--op-offload` or `-opo 1`).

## Backend choice

SYCL is the preferred backend for the CPU-prefetch / GPU-compute path:

- it has a CPU-writable shared USM bank (`sycl::malloc_shared`),
- it reports mmap support, so the model can stay mmap-backed,
- it has type-specific q8_0 dequant and expert GEMM paths.

Vulkan works for op offload now, but it has no CPU-writable bank and it is
slower on this iGPU. With op offload disabled, the Vulkan CPU-expert
configuration remains the fastest Vulkan option.

## Defaults

`llama-bench` and the common tools use these defaults:

| Setting | llama-bench | common tools |
|---|---|---|
| `-lm, --load-mode` | `mmap` | `mmap` |
| `--no-host` | enabled | enabled |
| `--stream-weights` | enabled | enabled |
| op offload | disabled (default) | disabled |

For `llama-bench`, op offload is controlled by `--op-offload`:

```text
-opo,  --op-offload <0|1>       (default: 0)
-nopo, --no-op-offload <0|1>    (default: 1)  # alias
```

Use `-opo 1` to enable it. `-nopo` is kept as a compatibility alias. For
`llama-cli` and `llama-server`, use `--op-offload` to enable it. The default is
disabled.

The values can still be overridden per run, for example with `-lm auto`,
`-lm none`, or `--op-offload`. `--no-host` is one-way: there is no CLI flag
to re-enable backend host buffers once the default is enabled.

### Budget

`LLAMA_PINNED_BUDGET_MIB` clamps the whole-layer ring. It subtracts the model's
non-host buffers and a fixed 256 MiB reserve, then limits the ring to what is
left.

It does not account for the KV cache, scheduler compute buffers, the per-thread
fill bounce buffers, host-pinned buffers, or `--mlock` pages. The budget is
therefore advisory, not a hard cap. Use `llama_get_memory_breakdown()` and the
process RSS to check the actual footprint.

## Why mmap and no host buffers

On the Vulkan iGPU, `AUTO` resolves to no mmap when `-ngl > 0` because the
device reports `mmap_support = false` unless `GGML_VK_HOST_IMPORT=1`. Without
mmap, the model is read into normal buffers and the 7.22 GiB model does not fit
on an 8 GiB machine.

CPU tensor overrides (`-ncmoe`, `-ot ...=CPU`) now always use
`ggml_backend_cpu_buffer_type()`. They no longer select a backend host buffer
such as `Vulkan_Host` or `SYCL_Host`. Host buffers pin the weights and can
exhaust RAM even when mmap is enabled. With the plain CPU buffer, the weights
stay in the mmap and can be evicted.

## How the ring works

The stream cache is one whole-layer ring per device. A slot holds one layer's
host-resident weights used by GPU ops: the dense tensors (attention, norms,
short convolutions, clip scales) and the expert tensors (`gate_up`, `down`).

For each layer the cache:

1. reads the layer's tensors from the model file (a direct read, or the mmap
   when direct I/O is not available),
2. writes them into a ring slot,
3. runs the layer from that slot.

The expert matmuls use the real expert ids, because the slot holds all
`n_expert` experts. There is no slot map and no CPU miss part.

Matmul weights and the small per-layer tensors (norm weights, short-conv
kernels, clip scales, res queries, router bias) all read the bank, so those ops
stay on the GPU with the rest of the layer. The SYCL backend implements SiTU and
L2_CLIP for the same reason: without them the MoE activation and the clip chain
forced a CPU segment and a copy of the gate/up tensors per layer.

The ring is used when `n_tokens > 1`. Decode reads the host weights. The ring
is filled by the layer's first streamed op and prefetched `depth` layers ahead.
A graph may use at most 8 streamed uses per layer; beyond that the cache keeps
the host weights and logs a warning once per graph.

The bank is a CPU-writable buffer:

- SYCL shared USM: the CPU writes it directly and the GPU reads it in place;
- a host buffer, when the backend has no shared type.

A device-only bank is not supported: the cache disables itself with a warning.

Relevant controls:

```text
--stream-weights             keep the weights in the CPU buffer and stream them for prefill (default)
--no-stream-weights          load the weights normally
LLAMA_STREAM_CACHE_MIB=<n>   cap on the whole-layer ring, unset = depth only, 0 disables
LLAMA_STREAM_CACHE_DEPTH=<n> layers prefetched ahead, default 2
LLAMA_STREAM_FILL_THREADS=<n> split one layer fill across n threads, default 2
LLAMA_STREAM_O_DIRECT=0      fill from the mmap instead of a direct file read
LLAMA_PINNED_BUDGET_MIB=<n>  total pinned budget, caps the ring
GGML_SYCL_MMVQ_IQ_TILED=1    tiled IQ1_S/Q2_0 dense prefill
GGML_SYCL_MMVQ_IQ_TILED_MAX_N=16  tiled path only up to this many columns
GGML_SYCL_XMX_GATHER_TYPES=<mask>  Q2_0/NVFP4 grouped GEMM opt-in (bits 15/16, default off)
GGML_SYCL_MMID_CHECK=1       compare grouped and per-expert MMID outputs
GGML_SYCL_MMID_SIMT=1        SIMT grouped expert GEMM prototype (slower, see inkling2-sycl.md)
-fa on                       force flash attention (row lists are gathered)
```

`LLAMA_STREAM_FILL_THREADS` splits one layer fill across threads, default 2.
With the mmap fill, the source layer is also read ahead before the copy, which
pulls it into page cache without changing the pinned ring. The direct fill does
not read ahead, because its whole point is to stay out of the page cache.

The ring stores raw host bytes. There is no CPU conditioning and no Q8_0 or F32
bank mode.

The Q2_0/NVFP4 grouped GEMM is F32-activation only. Q8_0 expert activations
(`GGML_PREC_Q8`) are dequantized to F32 first. The dequant is gated on the
grouped support, so it only runs when the grouped path is available. On an XMX
device the down experts can then use the grouped path; on the Iris Xe the XMX
combos are 0x0, so the grouped path is not selected by default and the
per-expert library fallback runs. That fallback now uses the F16 route for the NVFP4 downs (the
dequant is exact); the grouped XMX path still uses F32 activations because its
A-stage takes F32, while the library fallback can use the F16 route. The
Q2_0/NVFP4 gather bits stay off by default; with them on, a wrong
plain Q2_0 x Q8_0 path is selected.

## Prefetch depth

`LLAMA_STREAM_CACHE_DEPTH` is the number of layers prepared ahead of the one the
GPU computes. With the default depth 2, layer `n+2` is copied while the GPU
computes `n`, and layer `n+1` is still in flight from the previous step.

The ring has `depth + 1` slots. `n_slots = min(depth + 1, budget / slot_bytes)`,
where `slot_bytes` is the largest layer's dense + expert bytes. At depth 2 that
is 3 slots. The bank is `n_slots * slot_bytes`, so the meaningful knob is the
depth; `LLAMA_STREAM_CACHE_MIB` and `LLAMA_PINNED_BUDGET_MIB` only cap the slot
count. The cache logs the slot size, the slot count and the bank size.

## Flash attention

The looped model uses `ggml_flash_attn_ext_rows`. The SYCL FA path gathers the
K/V rows named by the row list into contiguous F16 buffers before the dense
kernel. The gather is correct, but FA stays opt-in: the automatic probe still
disables it, so pass `-fa on`. Its speedup over the manual attention path has
not been measured yet.

## Parallel prefetch

The prefill prefetch threads read the layers ahead while the current layer
computes. With depth 2, two layers are in flight: `n+1` from the previous step
and `n+2`, started while the GPU computes `n`. Each thread fills its ring slot
from the layer's host tensors.

## Direct fill

The fill reads the model file directly (`O_DIRECT`) when the model is a
single-shard GGUF loaded from a path, and falls back to `memcpy` from the mmap
otherwise.

The mmap fill goes through the page cache. On this host the model does not fit
in RAM, so every page that enters the cache evicts something else, and the
evicted page is often a dirty anonymous page that must be written to the
swapfile on the same SSD. The fill becomes a read stream mixed with swap
writes. Measured on this host, cold 256 MiB reads:

```text
O_DIRECT                2.4 - 2.9 GB/s
buffered read()         ~1 - 2.5 GB/s
mmap + memcpy           0.4 - 1.3 GB/s
```

The SSD is not the limit. The direct fill is implemented as:

- one `llama_file` opened with direct I/O; the alignment comes from
  `st_blksize` (4096 bytes here),
- each fill thread reads its tensors with `pread` in 4 MiB chunks through an
  aligned bounce buffer, so the unaligned tensor edges are handled by the
  buffer and not by the read,
- the fallback is per tensor: an unknown file offset, a failed allocation, a
  short read, or a read error copies that tensor from the mmap instead.

The fd is shared; `pread` does not use the file offset, so the fill threads do
not race. `MADV_WILLNEED` is skipped in direct mode so the layer is not pulled
back into page cache. Models with more than one shard, and models loaded from a
`FILE *` or a gguf context, keep the mmap fill because their file offset cannot
be resolved.

The startup log reports the mode:

```text
impl: SYCL0_shared, 24 layers, 700 tensors, 3 slots, 2 fill threads, 1221.70 MiB bank, direct fill
```

Direct fill, `-r 3` with `platform_profile=performance` and the 8-row
llama-bench output cap, measured at build `63356604f`: pp128 15.9, pp256 23.1,
pp512 32.3, pp1024 37.7, pp2048 34.8 t/s. Alternating runs with the same cap
measured the mmap fill at pp512 22.1 and pp1024 29.1 t/s, so the direct fill is
+46% and +30% there. The earlier balanced-profile mmap table was pp128 8.28,
pp256 13.29, pp512 20.33, pp1024 26.35. pp128 has the widest spread (+/-2.0 t/s
in this set); pp256 spreads by about +/-1.2 t/s. pp2048 is processed as two
ubatches of 1024 by default, so its per-expert width matches pp1024 and the
larger KV and attention explain the lower rate. With `-ub 2048` it reaches
36.0 t/s at 3594 MiB non-reclaimable, only +3% over the default because the
pass is fill-bound. On build `0ef509447` the two are within noise (35.7 vs
35.7 t/s), so the +3% does not reproduce. The short completion test still
produced coherent text.

These are pre-FA numbers; the README has the current FA off/on tables.

## Output reserve (`n_outputs_max`)

`llama_context_params.n_outputs_max` is the maximum number of output rows a
ubatch may request. 0 means `n_batch`. The context reserves a worst-case graph
at creation, and the output tensor is `[n_vocab, min(n_tokens, n_outputs_max)]`
F32. For this model `n_vocab` is 201024, so one row is 786 KiB. The pp graph is
reserved twice (before and after the tg graph), so the host compute holds about
two matrices:

| tokens | one matrix | two matrices |
|---|---:|---:|
| 128 | 98 MiB | 196 MiB |
| 256 | 196 MiB | 393 MiB |
| 512 | 393 MiB | 785 MiB |
| 1024 | 785 MiB | 1571 MiB |

These rows are reserved, not written. A chat prefill flags only the last token
(`common_batch_get_one`), so the actual graph writes one row and the rest is a
high-water allocation the scheduler keeps for the context lifetime.

`llama-bench` and `llama-completion` set `n_outputs_max = 8`. Effects:

- memory: the reserve drops by almost two matrices; the pp set at
  `platform_profile=performance`, `-r 3` went from 1512/1742/2294/3496 to
  1330/1376/1568/2030 MiB non-reclaimable, and from 8905/9136/9687/10889 to
  8723/8769/8961/9423 MiB total. The small residual is the 8-row reserve
  (about 6 MiB per matrix) plus allocator overhead;
- throughput: no work is removed. The measured pp numbers moved by a few
  percent, which is within the host spread, so treat it as memory relief, not
  a compute speedup;
- capability: 8 rows per ubatch is one output per sequence plus margin. It is
  not enough for logits-all, perplexity or per-token embeddings (n_tokens),
  n_parallel > 8, block speculative (n_parallel * (n_max + 1)), or the
  LFM3-D1 decision set (16). The value is a contract: a batch that requests
  more trips the assert in `output_reserve()`;
- generation length: unaffected. `n_predict` and EOS decide it; a 64-token run
  with the cap at 8 generated 63 tokens;
- KV cache: unaffected; it scales with `n_ctx`, not with the output reserve;
- attention: unaffected. Flash attention changes the attention workspace, not
  the output head or its logits matrix;
- precision: unaffected. The logits stay F32 because the sampler consumes
  `float`; the cap only changes the row count;
- scope: tool-local, not an API default. The library default stays 0 =
  `n_batch` for callers that need many outputs. A server should use
  `n_parallel`, and `n_parallel * (n_max + 1)` for block speculative.

`output_reserve()` also sizes its host logits/embedding buffer from the same
value, and, when backend samplers are configured, the sampler logits, probs and
candidate buffers. At 8 those are a few MiB; at `n_batch` they add another
matrix-sized allocation.

8 rather than 1 leaves a small margin for a single sequence with a
multi-output step, at about 6 MiB per matrix.

## MMID host schedule

The gate/up and down expert matmuls of one layer use the same router ids, so the
SYCL backend reads the ids back and counts the routed rows once per layer use,
not twice. The schedule (ids copy, expert counts and offsets, routed rows and a
skipped flag, grouped tile schedule) lives in `ggml_sycl_mmid_schedule`.
This is the default host path; `GGML_SYCL_MMID_SIMT=1` uses the device-side
schedule instead (see `inkling2-sycl.md`).

The schedule is valid only for the split it was built in: a later split can
reuse the same tensor address, so `matches()` requires the same split uid, ids
tensor and dims. `begin_split()` records the current split at the top of the
graph compute.

The host schedule can be refilled only after the previous MMID's device work is
done, because the grouped GEMM enqueues a copy out of the tile schedule. The
backend waits once per call, before the first host write (the counting sort or
the grouped tile schedule), and records the end of the call with a SYCL barrier
event. Waiting on that event instead of draining the queue keeps the nodes
between two MMIDs running.

## Vulkan q8_0 fix

With op offload enabled, Vulkan previously aborted in the large-batch MMID
path:

```text
Missing CPY op for types: q8_0 f16
ggml_vk_get_cpy_pipeline()
ggml_vk_mul_mat_id_q_f16()
```

The non-contiguous q8_0 source was sent to the generic q8_0 -> f16 copy path,
which did not exist.

The fix adds:

- `pipeline_cpy_quant_f16` to the Vulkan device pipelines,
- generated `cpy_<type>_f16` shaders for q1_0, q2_0, q4_0, q4_1, q5_0, q5_1,
  q8_0, and iq4_nl,
- the q8_0 and related quantized -> f16 dispatch in
  `ggml_vk_get_cpy_pipeline()`,
- an explicit `D_TYPE` cast in `copy_from_quant.comp` so it compiles for
  `float16_t`.

Vulkan op offload now completes. It does not make the experts faster than the
CPU on this iGPU.

There is no dedicated `test-backend-ops` case yet for non-contiguous q8_0
`MUL_MAT_ID` on Vulkan.

## Benchmarks

All numbers below are single-repeat `llama-bench` runs unless noted. The model
is `Inkling-2-Mini-UD-IQ1_S.gguf`, 7.22 GiB, 26.07 B parameters, IQ1_S
1.5625 bpw.

| Configuration | Test | t/s |
|---|---:|---:|
| Vulkan, experts on CPU, op offload disabled | pp512 | 21.69 |
| Vulkan, experts on CPU, op offload disabled | pp1024 | 22.87 |
| Vulkan, op offload enabled | pp512 | 10.73 |
| SYCL, op offload enabled | pp512 | 25.35 |

The Vulkan CPU-expert runs used `-ngl 99 -ncmoe 99`. The SYCL run used the same
flags with `--no-op-offload 0`.

Earlier measurements on the same class of machine, from
`docs/development/inkling2-sycl.md`:

- SYCL cache path prefill: about 1.55-1.63 t/s,
- SYCL cache path decode: about 0.64 t/s,
- CPU-only prefill: about 30 t/s,
- CPU-only decode, warm page cache: about 7.5-8.7 t/s.

The GPU expert path is the limiting factor, not the transfer. Even with all
expert weights resident, the GPU path was 2.2x to 4.7x slower than the CPU on
this iGPU.

The numbers above are from the earlier expert-on-CPU configuration and are
historical. The unified whole-layer ring and its current prefill benchmarks are
in the [README](../../README.md) and
[inkling2-stream-design.md](inkling2-stream-design.md).

## Usage

For prefill on this host, the whole-layer ring is the fastest configuration.
For interactive chat, the CPU path is faster, because the ring is prefill-only
and the mixed GPU/CPU context decodes slowly.

The Vulkan CPU-expert configuration (experts on CPU, attention on GPU):

```sh
build/bin/llama-bench -m ~/models/Inkling-2-Mini-UD-IQ1_S.gguf \
  -p 512 -n 0 -ngl 99 -ncmoe 99 -r 1
```

SYCL whole-layer ring test:

```sh
source /opt/intel/oneapi/setvars.sh

build-sycl/bin/llama-bench -m ~/models/Inkling-2-Mini-UD-IQ1_S.gguf \
  -p 512 -n 0 -ngl 99 -r 1
```

The whole-layer ring is the default. It holds `depth+1` slots, one layer each
(dense + experts), and prefetches `depth` layers ahead. `LLAMA_STREAM_CACHE_MIB`
caps the ring, `LLAMA_STREAM_CACHE_DEPTH` sets the depth (default 2), and
`LLAMA_PINNED_BUDGET_MIB` caps the total.

Whole-layer ring, prefill only:

```sh
build-sycl/bin/llama-bench -m ~/models/Inkling-2-Mini-UD-IQ1_S.gguf \
  -p 128 -n 0 -ngl 99 -r 1
```

`--stream-weights` is a load-time mode and is enabled by default. The ring is
used when `n_tokens > 1`; decode reads the host weights. `llama-bench` takes
`<0|1>`; `llama-cli` and `llama-server` use the bare flag. Use
`--no-stream-weights` in the common tools or `--stream-weights 0` in
`llama-bench` to load the weights normally.

For a chat prompt, pass `--jinja`. The Inkling 2 template uses its own
`<|message_user|>` / `<|message_model|>` tokens, which the built-in template
parser does not support:

```sh
build-sycl/bin/llama-completion -m ~/models/Inkling-2-Mini-UD-IQ1_S.gguf \
  -p "What is the capital of France?" --jinja -st -n 256 \
  -ngl 99 --stream-weights -c 512 -t 10
```

This runs the ring; on this host it answers slowly because decode stays on the
mixed GPU/CPU context. For a fast interactive run use the CPU path:
`-ngl 0 --no-stream-weights -t 10`.

Vulkan op offload test:

```sh
build/bin/llama-bench -m ~/models/Inkling-2-Mini-UD-IQ1_S.gguf \
  -p 512 -n 0 -ngl 99 -ncmoe 99 -r 1
```

Op offload is disabled by default, which keeps the CPU experts and the faster
configuration on Vulkan. Use `--op-offload` only for the GPU expert path.

## Reproducibility

The CPU path is deterministic: two CPU-only runs with the same seed and
settings produced identical tokens. The SYCL path is not bit-reproducible: the
logits differ by small amounts between runs, consistent with floating-point
reductions running in a different order. At `temp > 0` the sampler's inverse-CDF
can then pick a different token even with the same seed. After that the context
differs and the continuations diverge.

Measured on this host: two GPU runs with the same seed diverged with the ring
on and with the ring off. Two CPU-only runs with the same seed matched exactly.
The ring is not the cause.

Consequences:

- greedy (`--temp 0`) is stable while the top token has a margin;
- `temp 1.0` is a sample, not a correctness check; the same seed is not enough
  on the GPU;
- use `--jinja` or `--temp 0` for answer tests, and the CPU path for strict
  token-level reproducibility.

## Remaining work

- Use the ring at decode as well; it is prefill-only today.
- Enforce a full memory budget across the bank, KV cache, compute buffers,
  and the fill bounce buffers.
- The direct fill uses one synchronous `pread` stream per fill thread; the drive
  still has headroom, so a deeper queue (io_uring, or more fill threads) may
  help.
- Improve the GPU expert GEMM for Q8_0/int8. The device-side expert schedule
  exists and the SIMT grouped tile is at parity (32.0 vs 32.4 t/s at pp512, FA
  off); the remaining work is the fused A-stage / dot, not the schedule.
- Add a `test-backend-ops` case for non-contiguous q8_0 `MUL_MAT_ID` on Vulkan.

## Related documentation

- `docs/development/inkling2-stream-design.md`: generalized host-weight
  streaming, the ticket and ring design, and the measurement plan.
- `docs/development/inkling2-sycl.md`: SYCL kernels, fusions, and earlier
  streaming experiments.
- `docs/development/inkling2-traffic.md`: pp1024 GPU traffic and arithmetic
  intensity.
- `docs/backend/SYCL.md`: SYCL build and environment variables.
