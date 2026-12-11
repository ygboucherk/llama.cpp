# Inkling 2 on the SYCL backend

This note records the SYCL work for Inkling 2 on the Alder Lake GT2 iGPU
(Iris Xe, 80 EU). The fused chains and the SIMT grouped prototype are current;
the earlier per-group MoE cache and the pre-ring measurements are historical.

> Historical sections. "Failed expert MMID experiments" and "Streaming the
> experts from disk" predate the whole-layer ring. The per-group MoE cache and
> its controls (`--moe-cache-mib`, `LLAMA_MOE_CACHE_*`) were removed; the
> current streaming path is `inkling2-streaming.md`. The fused chains and the
> SIMT section are current.

## Fused Inkling 2 chains

`ggml/src/ggml-sycl/inkling2.cpp` implements the GPU side of the glue chains
that the CPU backend fuses in `ggml-cpu/inkling2.cpp` and the CUDA backend
fuses in `ggml-cuda/inkling2.cu`.

Fusions:

- `MIX`: `RMS_NORM CONCAT TRANSPOSE CONT REPEAT MUL_MAT SOFT_MAX MUL_MAT`
- `RELBIAS`: `MUL_MAT [SUB] PERMUTE CONT GET_ROWS RESHAPE PERMUTE CONT [ADD] [CPY]`; the padded bias table is projected and gathered in the kernel, only the gathered bias is written
- `CONV`: `CONCAT [VIEW] CPY SSM_CONV RESHAPE [dynamic taps] ADD SCALE [ADD]`; the history concat is elided, the residual and scale run in the conv, and the conv state is written directly
- `CTRL_TAIL`: `TANH MUL SUB TANH MUL ADD`

The `CTRL_NORM` matcher (`RMS_NORM RMS_NORM CONCAT`) is present but unused: the
controller does two separate down matmuls and the model does not emit this chain.

### Measured effect

The session-to-session spread on this host is about 5-7%, so the speed column
is the weak one; the traffic and PPL columns are the meaningful ones.

| change | traffic | correctness | speed |
|---|---:|---|---|
| relative bias | 44.0 -> 5.1 GB (`-fa off`), 51.5 -> 2.7 (`-fa on`) | PPL `6.0395/6.0406` vs `6.0447/6.0441`; 16-token prefix matches, the 48-token text flips at ~40 | neutral (`31.81` vs `31.96` t/s) |
| short conv, static + dynamic | 16.5 -> 6.7 GB | PPL `4.503` vs `4.519`; 16-token prefix matches, the 48-token text flips at ~40 | dynamic `+2.6%/+2.3%`; static neutral |
| NVFP4 F16 route | ~4 GB | PPL `4.5033` vs `4.5027` | neutral |
| shared F16 activation | ~1-2 GB | same | neutral |

The traffic model behind the numbers is in `inkling2-traffic.md`.

## F16 activation cache and NVFP4 route

The dense projections of a layer read the same activation: `wq`, `attn_rel` and
`wqkv_gate` all read `inputs[0]`, and on a SWA layer `wk`/`wv` read it too. The
SYCL backend keeps a small `ggml_sycl_f16_cache` in the context (4 entries,
LRU), keyed by the tensor and the activation data pointer (the exact `src1`
slice). The first matmul converts the F32 activation to F16 once per split; the
later matmuls with the same slice reuse the buffer. The data pointer is in the
key because one tensor is converted per batch slice and column chunk, and each
slice starts at a different address; the tensor is in the key so a recycled pool
address cannot match a different activation. It is cleared at the start of each
split. A buffer that is too small for a later slice is retired and freed in the
context destructor, after the queue drains, because a queued command may still
read it. It is limited to `dst->op == GGML_OP_MUL_MAT` and `src1->type == F32`,
so the per-expert `MUL_MAT_ID` loop is not cached.

The NVFP4 expert downs ask for BF16 accumulation (`ggml_prec_set_acc`). The F16
route's accumulator is F32, which is more precise, and the NVFP4 -> F16 dequant
is exact, so the F16 route is used for them too. That halves the down temp
traffic versus the F32 SGEMM.

Both changes are correct (the 16-token prefix matches; PPL `4.5033` vs
`4.5027`) and speed-neutral within the session noise.

## SIMT grouped GEMM prototype (kept, env-gated)

`ggml/src/ggml-sycl/fused-gemm.cpp` now has a non-XMX grouped GEMM: a 128x32
SIMT tile that reuses the device schedule, the packed F16 B, the `fg_stage_a`
A-stage and the dst row map. It is enabled with `GGML_SYCL_MMID_SIMT=1` and is
off by default.

The dot uses `half2` FMA (two columns per instruction), accumulates 8 K values
in half2, then widens to F32. It is correct: the 16-token France prefix matches,
and PPL is `4.5126` versus `4.5033` for the per-expert library GEMM.

It is now close to the library GEMM, measured back to back:

| pp512, `-r 1` | SIMT | library GEMM |
|---|---:|---:|
| `-fa off` | 31.5 t/s | 32.0 |
| `-fa on` | 27.5 t/s | 29.6 |

The 128x32 tile was the step that mattered. The evolution:

| variant | `-fa off` |
|---|---:|
| 32x32, F32 dot | 19.5 |
| 32x32, half2 dot | 21.2 |
| 128x32, half2 dot | 31.5 |

The half2 dot alone bought ~8% because the 32x32 tile spent most of each K step
staging A and B and waiting at two work-group barriers. The 128x32 tile
quadruples the compute per barrier and amortizes the staging, which is where
the rest came from.

Double buffering was tried next: stage the next K step into a second local
buffer and remove one barrier. It regressed (pp512 30.4 vs 31.5 t/s on FA off).
The extra local buffer halves the work-groups resident per EU, and the staging
is still serial in the same threads, so the saved barrier does not pay for the
lost occupancy.

The remaining lever is the vectorized B load / prefetch (issue the next B load
into registers or a small staging area without doubling the A buffer). The
FA-on gap (~7%) is larger than the FA-off gap (~1.5%) and needs a separate look.
The prototype is kept as the reference for those, not as a default path.

## Why the F16 build was slower pre-ring

Historical: this was measured with the experts on the GPU (`-ncmoe 99`),
before the whole-layer ring. The current build is `GGML_SYCL_F16=ON`; the
library F16 route is the default, and the NVFP4 downs use it too.

The Alder Lake GT2 iGPU has no XMX matrix engines. In
`ggml-sycl/fused-gemm.hpp` the ADL target is assigned `FG_AOT_SG 0`. As a
result `fg_device_combos()` returns 0 and the XMX dequant-GEMM path is never
used for the quantized expert weights.

Building with `GGML_SYCL_F16=ON` changes the default dynamic precision to F16,
but without XMX the fallback library GEMM only adds conversion work. Measured
at the time:

| build | `pp1024`, `-ngl 99 -ncmoe 99` |
|---|---:|
| `GGML_SYCL_F16=OFF` | 26.44 t/s |
| `GGML_SYCL_F16=ON` | 19.34 t/s |

For that configuration the F16 build was kept off.

`ggml_sycl_supports_mmq()` is also hard-coded to false because of accuracy
issues. The MoE MMVQ kernels that support IQ1_S/IQ2_XXS/Q2_0 are decode paths
only (`ne12 == 1`), so they do not cover prefill.

## Historical pp1024 measurements (per-group cache)

Historical: these numbers are from the earlier per-group MoE cache, not the
current whole-layer ring.

The MMID activation copy fix belongs here too: the contiguous buffer row stride
is `sizeof(float)*ne10`, not the original tensor stride `nb11`. Without that
fix, current-source SYCL aborted on `GGML_ASSERT(nb11 == sizeof(float)*ne10)`.

Measured on `pp1024`, `-fa on`, warmed page cache:

| configuration | t/s |
|---|---:|
| SYCL CPU only, `-ngl 0` | 30.77 |
| GPU attention + CPU MoE, before fusions | 14.80 |
| GPU attention + CPU MoE, with fusions | 26.44 |
| CPU build | ~31.5 |

At the time the GPU path was still slower than the CPU build, but it was usable
when the CPU was busy.

## Failed expert MMID experiments

At `pp1024`, about 8192 routed rows are spread over 128 experts, about 64 rows
per expert. Almost every expert is active. The existing per-expert loop then
runs one small GEMM per expert (`N` about 64), which is a poor shape for the
library GEMM, especially without XMX.

Two opt-in dp4a paths were tried behind `GGML_SYCL_MMID_DP4A`. The env and the
2D path were removed; this section is historical.

### 1. Multi-column MMVQ, 8 routed rows per launch

`ggml_sycl_mul_mat_vec_q_ncols_id()` launches the MMVQ kernel for chunks of 8
routed rows. Each launch reads the weight block again.

Measured: 5.37 t/s.

The path is slower because it behaves like repeated decode GEMV. It reads the
weights once per 8-column chunk and launches many short kernels.

### 2. Tiled weight-row kernel

`ggml_sycl_mul_mat_vec_q_ncols_tiled_id()` copies all K blocks of one weight
row into local memory once, then sweeps all routed rows for that row. This
removes the repeated weight reads.

Measured: 3.37 t/s.

This is still slower because it tiles only the weight side. Each work-group
handles one output row and reads the activation rows for that row. With about
2304 output rows per expert and 128 experts, that is roughly 295k work-groups
per MMID. Activation reads and work-group scheduling dominate.

### 3. 2D tiled kernel (removed)

`ggml_sycl_mul_mat_vec_q_2d_tiled_id()` stages 8 weight rows and 8 routed
activation rows in local memory, computes an 8x8 tile with dp4a, and writes
the result directly to the routed dst rows through the row map. This removes
the `dst_contiguous` scatter and the per-row activation re-read of the
weight-only kernel.

This path was removed. It was never benchmarked and was numerically wrong.
The `src1_contiguous` gather and q8_1 quantization were part of the host
fallback; the fallback now always uses the per-expert library GEMM.

### Measurements after the 2D kernel (historical)

At `pp1024`, `-ngl 8`, the library GEMM path reached 19.44 t/s and the 2D
per-slab dp4a path reached 7.07 t/s. The 2D kernel was not competitive.
The per-slab 16x8 tile cut the local footprint to about 3.4 KiB, but the
activation rows are still re-read for every output-row tile and the work-group
count remains high. A 16x16 column tile was also tried and hung the GPU queue
on this part, likely from register and local-memory pressure; keep the column
tile at 8.

### Best GPU configuration on ADL (historical)

The fastest hybrid found at the time of this note was:

```sh
GGML_SYCL_ENABLE_MKL_FA=0 \
  llama-bench -p 1024 -n 0 -t 10 -fa on -ngl 99 -ncmoe 99
```

Single runs reached 35.21 t/s. A two-repeat run gave 32.39 +/- 3.12 t/s, so
the page-cache spread is large.

These numbers predate the per-head FA work and the MMID cleanups; the README
has the current FA off/on tables.

Disabling MKL FA matters on this part. MKL FA is described as an XMX path and
needs a host sync; on ADL it measured 30.36 t/s versus 35.21 t/s with it off.
Disabling oneDNN FA as well was slower at 28.17 t/s. Enabling SYCL graphs was
slower at 29.64 t/s. The internal threadpool build was slower at 29.87 t/s.

Before the output reserve cap, `pp2048 -ub 2048` was OOM-killed on the 7.5 GiB
host. With the cap it fits; see the README.

### Conclusion

The dp4a MMID paths were removed. The 8-column, weight-only tiled, and 2D
per-slab versions were all slower than the library GEMM on the ADL iGPU.

The 40 t/s target is not reached. The hybrid is now limited by the CPU MoE
experts, while putting the experts on the GPU is slower because the iGPU has
no XMX and the library fallback dequantizes each expert before the GEMM.

## Next steps at the time (historical)

The device-side expert schedule this section asked for now exists
(`ggml_sycl_build_mmid_schedule`) and the SIMT grouped prototype uses it. The
remaining GPU expert work is the fused A-stage / dot, not the schedule. The 2D
dp4a path was removed.

## Streaming the experts from disk

The model is 7.22 GiB and the host has 7.6 GiB of RAM, so the experts have to be
streamed from the NVMe drive. The earlier MoE cache (`--moe-cache-mib`, now
removed) was meant for this: the CPU reads the missing experts from the mmap and
uploads them into a device buffer that the GPU computes from. The numbers below
show that this path is much slower than keeping the experts on the CPU.

Model: 24 blocks used twice, 128 experts, 8 used per token, 1.70 MiB per expert
(gate_up + down), 259.5 MiB of experts per layer, 12.4 GiB of host experts.
One decode token reads about 653 MiB of expert weights.

Drive: 2.6 GB/s sequential, about 2.1 GB/s for random 1 MiB mmap reads on one
thread, about 10 GB/s on four threads.

### Do not fault in the whole mapping

`llama_mmap` used `MAP_POPULATE` whenever prefetching was enabled, so loading
the 7.4 GiB file faulted in all of it. On a 7.6 GiB host that leaves no room
for the device buffers, and it is why `pp1024 -ub 1024` was OOM-killed. The
mapping is now populated only when it fits in `MemAvailable`:

| configuration | load peak RSS | pp1024 -ub 1024 |
|---|---:|---:|
| `MAP_POPULATE` | 5.4 GiB | OOM |
| skip when larger than RAM | 1.5 GiB | 31.5 t/s (CPU), 32.3 t/s (SYCL) |

### Decode

| configuration | t/s |
|---|---:|
| CPU only, cold page cache | 3.3 - 4.7 |
| CPU only, warm page cache | 7.5 - 8.7 |
| SYCL, experts on the CPU (`-ngl 99 -ncmoe 99`) | 1.12 |
| SYCL, MoE cache 512 MiB | 0.64 |
| SYCL, MoE cache 2048 MiB (46% hit rate) | 0.64 |

The MoE cache path spends its time in the upload, not in the GPU:

| part | time per token, 2 GiB cache |
|---|---:|
| wait for the ids and synchronize | 9 ms |
| LRU plan | 0.5 ms |
| upload the missing experts | 890 ms |
| graph compute (attention, router, MMID) | 670 ms |

The upload moves 2138 MiB in 5.8 s, about 0.37 GB/s, because a single thread
does `memcpy` from the mmap pages into the pinned staging buffer. The same
random reads reach 10 GB/s on four threads, so a parallel prefetch could make
the upload about 4x faster. Even then the token would take about 0.9 s, still
slower than the CPU path.

`ggml_backend_sycl_set_tensor_async()` used to pass the mmap pointer straight
to `queue.memcpy()`, bypassing the pinned staging ring. Routing it through the
staging ring improved the cache path from 0.45 to 0.64 t/s.

### Prefill

The SYCL backend has no prefill kernel for the quantized experts: the MMVQ
kernels are decode only (`ne12 == 1`) and `ggml_sycl_supports_mmq()` returns
false, so the library GEMM dequantizes to F32.

On the full model, the MoE stays on the CPU and only attention runs on the GPU:

| configuration | pp512 | pp1024 |
|---|---:|---:|
| CPU only | 29.9 | 31.5 |
| SYCL, experts on the CPU | 28.7 | 32.3 |
| SYCL, 4 blocks of experts forced to the GPU | 29.3 | - |

Moving 4 of 24 blocks to the GPU changes the result by about 2%, so the GPU
GEMM is not faster than the CPU for this quantization.

A slice makes the GPU MoE measurable without the memory pressure: 8 experts,
`loop.count` 2, 1.6 GiB, built with the GGUF slicer in `/tmp/slice_gguf.py`
(fewer experts and fewer passes, all blocks kept). With all weights resident on
the GPU, so no streaming and no copies:

| configuration | ub 64, 88 tokens | ub 256, 176 tokens |
|---|---:|---:|
| CPU only | 54.7 t/s | 67.5 t/s |
| SYCL, all weights on the GPU | 14.7 t/s | 30.3 t/s |
| SYCL, experts on the CPU | 11.7 t/s | 21.1 t/s |

The GPU MoE is 2.2x to 4.7x slower than the CPU even when the weights are
already resident. Streaming them to the GPU can only add time. The prefill
bottleneck is the GPU GEMM, not the weight transfer.

When the scheduler does offload a host expert tensor during prefill, the copy
is small: a 26-token ubatch copied 90 MiB through the staging ring in 124 ms,
about 3% of the 3.6 s prompt eval. A second in-order queue for the uploads,
with a barrier before the compute, was implemented and measured: it gave no
improvement (167 ms/token with it, 137-168 ms/token without), because the copy
and the compute share the same memory bandwidth on the iGPU. It was reverted.

### Prefill through the MoE cache

`LLAMA_MOE_CACHE_PREFILL=1` lets the MoE cache serve large batches as a
streaming buffer instead of bypassing them:

- each layer gets an identity slot map in host memory, expert `e` -> slot `e`,
  so the graph reads the bank without the host looking at the router ids;
- the copy callback uploads the whole layer (`n_expert` experts) into the bank
  with `set_tensor_async`, and copies the identity map;
- there is no `ggml_backend_synchronize` in the callback for this path, so the
  CPU never reads the selected experts back;
- the bank is bounded by `--moe-cache-mib` and the layer must fit in it,
  otherwise the layer falls back to the CPU.

On the slice at ub=64, 88 tokens:

| configuration | t/s | PPL (ub 64) |
|---|---:|---:|
| CPU only | 54.7 | 1.4032 |
| SYCL, all weights on the GPU | 14.7 | - |
| SYCL, experts on the CPU (no cache) | 11.7 | - |
| SYCL, prefill cache | 15.8 | 1.3962 |

The cache uploads 546 MiB for the 88 tokens (68 layer uploads) into a 233 MiB
bank. The perplexity matches the CPU path to 0.5%, which is the usual GPU vs
CPU numeric difference, so the streamed weights are correct.

The scheduler still orders the copy after the previous split with an event
wait, which is required because the bank is single buffered: the upload for
layer N+1 writes the slots layer N is reading. Double buffering the bank would
remove that dependency, but the overlap measured no gain on this iGPU.

### Prefetch

The callback for layer N starts a thread that reads layer N+1 from the mmap
into a host buffer. It runs while layer N computes, and the callback for layer
N+1 joins it and uploads from the buffer. The upload itself is still ordered
after layer N's compute, but the mmap read, which is the slow part, is hidden.

On the slice the mmap is page cached, so the gain is small (13.9-16.2 t/s,
within noise). It matters when the mmap pages come from the SSD, which is the
full model case.

### Direct write into a shared bank

On an iGPU the bank does not have to be device memory. The SYCL backend now
exposes `ggml_backend_sycl_shared_buffer_type`, which allocates with
`sycl::malloc_shared`: the CPU writes it and the device reads it in place. With
`LLAMA_MOE_CACHE_PREFILL=1` the cache uses it for the bank and the prefetch
thread writes the conditioned layer straight into the bank, with no staging
buffer and no `queue.memcpy`.

The bank is double buffered when the budget allows `2*n_expert` slots. Layer N
reads one half while the prefetch thread fills the other with layer N+1. The
slot map is the identity map offset by the half, so the host never reads the
router ids. The two halves plus the scheduler's existing split event give the
ordering: a half is only rewritten after the layer that read it finished.

On the 2-expert slice at ub 256 (88 tokens):

| configuration | ms/token | t/s |
|---|---:|---:|
| CPU only | 8.0 | 124.5 |
| device bank + upload | 29.7 | 33.7 |
| shared bank + direct write | 22.0 | 45.5 |
| shared bank + Q8_0 conditioning | 56.2 | 17.8 |
| shared bank + Q8_0, SIMD quantize | 21.8 | 45.8 |

The direct write is 26% faster than the staging upload. PPL at ub 64: CPU
1.5856, raw shared bank 1.5439, Q8_0 1.5660, so both paths are correct.

`LLAMA_MOE_CACHE_NO_SHARED=1` forces the device bank and the upload path, for
comparison.

The budget is allocated in two passes: a group that cannot hold even one layer
never uses its share, so its share goes to the groups that can. On the full
model only the 25-layer group qualifies, so it gets the whole budget and
reaches `2*n_expert = 256` slots, which enables the double-buffered direct
write. The staged upload then disappears entirely:

| full model, pp64, 2.5 GiB cache | cond | upload | pp64 |
|---|---:|---:|---:|
| one pass, 159 slots, staged upload | 25.6 s | 4.3 s | 1.30 t/s |
| two passes, 256 slots, direct write | 27.5 s | 0.0 s | 1.55-1.63 t/s |

The conditioning is now the only CPU stage, and it is multithreaded (8 workers,
about 4-6 cores busy, memory bound). Before, the single-threaded staging copy
was the thread at 100% that starved the GPU.

On the slice the same change is a slight regression, because the redistributed
budget lets more groups reach the GPU and the GPU path is still slower than the
CPU there. It does not matter for the full model, where only one group
qualifies.

### Fast CPU conditioning

The reference `quantize_row_q8_0_ref` costs about 270 M weights/s, the dequant
about 2700 M/s: the quantize, not the dequant, dominates the conditioning. The
CPU backend exports `ggml_get_type_traits_cpu` as a proc address, and the cache
uses its SIMD `from_float` for Q8_0. That takes the Q8_0 path from 56 to 21
ms/token, so conditioning is now as cheap as the raw copy.

| 2-expert slice, ub 256 | ms/token |
|---|---:|
| raw weights, shared bank | 22.0 |
| Q8_0, reference quantize | 56.2 |
| Q8_0, SIMD quantize | 21.3 |
| F32, no GPU dequant | 22.0 |

`LLAMA_MOE_CACHE_PREFILL_F32=1` conditions to F32 and needs no GPU dequant at
all. It is not faster than Q8_0 or the raw path, so on this slice the GPU
dequant is not the wall: the remaining ~13 ms/token over the CPU (8.0) is the
GPU compute and graph overhead (attention, the per-expert loop, the SiTU round
trip), not the weights. A custom int8 GEMM would save bank memory, but these
measurements do not justify it on time.

PPL at ub 64: CPU 1.5856, raw 1.5439, Q8_0 1.4914, F32 1.5060.

### CPU side Q8_0 conditioning

By default (`LLAMA_MOE_CACHE_PREFILL=1`) each layer is dequantized to Q8_0 on
the CPU before the prefetch and the banks are allocated as Q8_0. This is the
second bullet of the design: the CPU conditions, the GPU only runs the F32 GEMM.
`LLAMA_MOE_CACHE_PREFILL_RAW=1` copies the host bytes unchanged, and
`LLAMA_MOE_CACHE_PREFILL_F32=1` conditions to F32 (no GPU dequant, 4x the
bytes, same speed, so Q8_0 is the default).

It is numerically correct (PPL 1.3963 vs 1.4032 on the CPU at the same ubatch)
and it uses 1 byte per weight: for the full model one layer is about 1.08 GiB
of Q8_0 instead of about 4.1 GiB of F32, so the bank fits the budget.

It is also 3.3x slower: 234 ms/token vs 72 ms/token on the slice. The reference
`to_float` dequant of Q2_0/IQ1_S/IQ2 and `quantize_row_q8_0_ref` are scalar,
and conditioning a layer costs more CPU time than the GPU dequant it removes.
For the full model that is about 37G weights to convert per ubatch, far more
than the 32 s prefill budget at the measured rate.

So the idea is sound but needs a fast CPU dequant+quantize (or a GPU int8 GEMM
that consumes Q8_0 directly) before it can pay off.

### Conclusion

The streaming design works as intended but does not pay off on this part. The
upload is 4x slower than it needs to be because it is single-threaded, and even
a perfect upload leaves the GPU path about 3x slower than the CPU. The limit is
the GPU side: no XMX, no MMQ, and a decode path that is not limited by the
weight bandwidth. The page cache already acts as an expert cache for the CPU
path and does it without a copy.

The next useful steps are a parallel upload and a prefill kernel for Q2_0 and
NVFP4. Until then, `-ngl 99 -ncmoe 99` with the experts on the CPU is the
fastest configuration for both prefill and decode.

## Later update

The current defaults differ from this historical measurement:

- the ring stores raw host bytes only; the Q8_0 bank mode is gone
- the tiled MMVQ kernels were fixed to count each dot once
- Q2_0/NVFP4 fused-GEMM A-stages exist; Q8_0 B is dequantized to F32 before
  the grouped GEMM, gated on grouped support. This Iris Xe has no XMX combo,
  so the fallback remains.
- FA row lists are gathered; use `-fa on`

See `inkling2-streaming.md` for the current controls.
