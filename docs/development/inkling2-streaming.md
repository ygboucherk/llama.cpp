# Inkling 2 weight streaming

This note covers the CPU-prefetch / GPU-compute path for Inkling 2 on the
Alder Lake GT2 iGPU (Iris Xe, 80 EU). It describes the current defaults, the
MoE cache behavior, page-cache handling, the Vulkan q8_0 fix, and the measured
results.

## Backend choice

SYCL is the preferred backend for the CPU-prefetch / GPU-compute path:

- it has a CPU-writable shared USM bank (`sycl::malloc_shared`),
- it reports mmap support, so the model can stay in the page cache,
- it has type-specific q8_0 dequant and expert GEMM paths.

Vulkan works for op offload now, but it has no CPU-writable bank and it is
slower on this iGPU. The fastest configuration overall is still the experts on
the CPU with attention on the GPU.

## Defaults

`llama-bench` and the common tools now use these defaults:

| Setting | Value |
|---|---|
| `-lm, --load-mode` | `mmap` |
| `--no-host` | enabled |
| op offload | enabled |

For `llama-bench`, op offload is controlled by `--no-op-offload`:

```text
-nopo, --no-op-offload <0|1>    (default: 0)
```

For `llama-cli` and `llama-server`, use `--no-op-offload` to disable it or
`--op-offload` to enable it. The common default is enabled.

The values can still be overridden per run, for example with `-lm auto`,
`-lm none`, or `--no-op-offload`. `--no-host` is one-way: there is no CLI flag
to re-enable backend host buffers once the default is enabled.

### Budget

`LLAMA_PINNED_BUDGET_MIB` clamps the MoE cache size. It subtracts the model's
non-host buffers and a fixed 256 MiB reserve, then limits `--moe-cache-mib` to
what is left.

It does not account for the KV cache, scheduler compute buffers, staging
rings, prefetch buffers, host-pinned buffers, or `--mlock` pages. The budget is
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

## How the cache works

For a host-resident MoE layer, the cache:

1. reads the expert tensor from the mmap,
2. conditions it to Q8_0, F32, or raw bytes,
3. writes it into a GPU-readable bank,
4. runs `MUL_MAT_ID` on the bank,
5. computes any missing experts on the CPU when the bank is partial.

The bank is either:

- SYCL shared USM: the CPU writes it directly and the GPU reads it in place, or
- a device bank uploaded through the pinned staging ring.

The prefill path uses a whole-layer slot map. When the bank can hold every
expert, the map is the identity. When the bank is smaller, experts past
`n_slots` map to the zero slot and the CPU map computes them.

Prefill and decode are still separate modes:

- `LLAMA_MOE_CACHE_PREFILL=1`: large batches use the prefill bank, single-token
  decode bypasses it.
- Without prefill: small batches use the LRU expert cache, large batches
  bypass it.

## Partial prefill and hybrid execution

The prefill path supports a bank smaller than `n_expert`:

- one zero slot is reserved with `n_zero`,
- cached experts are written to slots `0 .. n_cached-1`,
- missing experts map to the zero slot,
- the host `cpu_map` maps cached experts to `-1` and missing experts to
  themselves,
- the CPU part of the graph is forced to the CPU backend so the scheduler does
  not offload those host experts for a large batch.

The CPU part computes exactly the missing experts. The result is the sum of the
GPU cached part and the CPU miss part, with no approximation.

Relevant controls:

```text
--moe-cache-mib <n>          bank size, default 2880, 0 disables
--moe-cache-cpu-share <f>    share of decode misses computed on the CPU
--stream-weights             keep the weights in the CPU buffer and stream them for prefill
LLAMA_MOE_CACHE_PREFILL=0    disable the prefill bank (default on)
LLAMA_MOE_CACHE_PREFILL_RAW=0    select Q8_0 (default raw host bytes)
LLAMA_MOE_CACHE_PREFILL_F32=1    condition to F32
LLAMA_MOE_CACHE_NO_SHARED=1      force a device bank instead of shared USM
LLAMA_MOE_CACHE_PREFETCH_DEPTH=<n>  expert ring depth, default 2
LLAMA_STREAM_CACHE_MIB=<n>       dense stream bank budget, default 128, 0 disables
LLAMA_STREAM_CACHE_DEPTH=<n>     dense layers prefetched ahead, default 2
GGML_SYCL_MMVQ_IQ_TILED=1        tiled IQ1_S/Q2_0 dense prefill, 9-64 columns
GGML_SYCL_XMX_GATHER_TYPES=<mask>  Q2_0/NVFP4 grouped GEMM opt-in (bits 15/16, default off)
GGML_SYCL_MMID_CHECK=1           compare grouped and per-expert MMID outputs
-fa on                           force flash attention (row lists are gathered)
LLAMA_MOE_CACHE_TIMING_CSV=<path>  per-layer timing CSV
```

Raw host bytes are the default prefill bank: for IQ1_S/Q2_0 they are about 4x
smaller than Q8_0 and avoid CPU conditioning. Q8_0 is available with
`LLAMA_MOE_CACHE_PREFILL_RAW=0`. Its Q2_0 conditioning uses a fused Q2_0 to
Q8_0 converter (scalar and AVX2), so it skips the F32 intermediate. F32 is
about 4x larger than Q8_0.

The Q2_0/NVFP4 grouped GEMM is F32-activation only. Q8_0 expert activations
(`GGML_PREC_Q8`) are dequantized to F32 first. The dequant is gated on the
grouped support, so it only runs when the grouped path is available. On an XMX
device the down experts can then use the grouped path; on the Iris Xe the XMX
combos are 0x0, so the grouped path is not selected and the per-expert fallback
runs. The Q2_0/NVFP4 gather bits stay off by default; with them on, a wrong
plain Q2_0 x Q8_0 path is selected.

## Flash attention

The looped model uses `ggml_flash_attn_ext_rows`. The SYCL FA path gathers the
K/V rows named by the row list into contiguous F16 buffers before the dense
kernel. The gather is correct, but FA stays opt-in: the automatic probe still
disables it, so pass `-fa on`. Its speedup over the manual attention path has
not been measured yet.

## Parallel prefetch and page-cache control

The prefill prefetch thread reads and conditions the next layer while the
current layer computes.

- Raw expert copies are split into one task per expert and run on a worker
  pool.
- Q8_0/F32 conditioning uses the existing multithreaded `condition_rows()`
  path.
- `madvise(MADV_WILLNEED)` is called on the next layer's mmap pages.
- After the cached experts are copied into the bank,
  `madvise(MADV_DONTNEED)` is called on those source pages.
- With a partial bank, only cached experts are evicted. Missing experts stay
  in page cache for the CPU part.
- Tensors shared by more than one layer are skipped during eviction.

These hints are active only when:

- the model is actually mmap-backed,
- the tensor is a plain CPU buffer,
- the platform is Linux.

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

The generalized dense stream is separate. Its first measurements, the 113.83
MiB default bank, and the full-model pp64-1024 results are in
[inkling2-stream-design.md](inkling2-stream-design.md#01-first-measurements).

## Usage

Fastest current configuration on this machine: experts on CPU, attention on
GPU.

```sh
build/bin/llama-bench -m ~/models/Inkling-2-Mini-UD-IQ1_S.gguf \
  -p 512 -n 0 -ngl 99 -ncmoe 99 -r 1
```

SYCL streaming cache test:

```sh
source /opt/intel/oneapi/setvars.sh

LLAMA_MOE_CACHE_TIMING=1 \
build-sycl/bin/llama-bench -m ~/models/Inkling-2-Mini-UD-IQ1_S.gguf \
  -p 64 -n 0 -ngl 99 -ncmoe 99 -r 1
```

The 2880 MiB bank and the raw prefill path are now the defaults. The bank
reserves two whole layers per expert group when it fits, so the prefill ring is
depth 2 for every group. `--moe-cache-mib 0` disables the bank;
`LLAMA_MOE_CACHE_PREFILL=0` keeps the paged path only;
`LLAMA_MOE_CACHE_PREFILL_RAW=0` selects Q8_0.

Dense stream, prefill only:

```sh
build-sycl/bin/llama-bench -m ~/models/Inkling-2-Mini-UD-IQ1_S.gguf \
  -p 128 -n 0 -ngl 99 --stream-weights 1 -nopo 1 -r 1
```

`--stream-weights` is a load-time mode and applies to prefill; decode uses
the host weights. `llama-bench` takes `<0|1>`; `llama-cli` and `llama-server`
use the bare flag.

Vulkan op offload test:

```sh
build/bin/llama-bench -m ~/models/Inkling-2-Mini-UD-IQ1_S.gguf \
  -p 512 -n 0 -ngl 99 -ncmoe 99 -r 1
```

Use `--no-op-offload` on Vulkan when you want the CPU experts and the faster
configuration.

## Remaining work

- Unify the prefill and decode cache modes.
- Enforce a full memory budget across the bank, KV cache, compute buffers,
  staging, and prefetch buffers.
- Add deeper page-cache and async I/O control.
- Improve the GPU expert GEMM for Q8_0/int8 and add a device-side expert
  schedule.
- Add a `test-backend-ops` case for non-contiguous q8_0 `MUL_MAT_ID` on Vulkan.

## Related documentation

- `docs/development/inkling2-stream-design.md`: generalized host-weight
  streaming, the ticket and ring design, and the measurement plan.
- `docs/development/inkling2-sycl.md`: SYCL kernels, fusions, and earlier
  streaming experiments.
- `docs/backend/SYCL.md`: SYCL build and environment variables.
