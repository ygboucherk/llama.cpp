# Inkling 2 pp1024 GPU traffic

This note estimates the GPU read+write traffic of one pp1024 prefill of the
full model, after the relative-bias and short-conv fusions. It is an
analytical model, not hardware counters: each tensor is counted once per op
that reads or writes it, with the fusions that actually fire. It is a snapshot
of the build after `72f33fe5b`.

## Method

- The graph has 48 layer executions: the 24 physical layers, with the loop core
  (layers 6-17) run three times.
- The fusions that fire on SYCL are `MIX`, `RELBIAS`, `CONV` (static and
  dynamic) and `CTRL_TAIL`. The `CTRL_NORM` matcher is unused. A fused kernel
  reads its external sources and writes the final destination; the elided
  intermediates are not counted.
- The shapes: `E=2304`, `H=24`, `KV=8`, `D=128`, `FF=1152`, `TOPK=8`,
  `T=1024`, `n_rel=16`, `n_conv=4`.
- A temporary graph walk (`GGML_SCHED_STATS`) summed the scheduler's per-op
  bytes to check the big terms at the time: `GET_ROWS` 9.6 GB, `CONT` 27 GB,
  `SOFT_MAX` 13.8 GB, `MUL_MAT_ID` 20.6 GB, `GLU` 7.4 GB. The instrumentation
  was removed.

## Traffic

| category | `-fa off` GB | `-fa on` GB | FLOP/byte |
|---|---:|---:|---:|
| MoE expert weights | 13.3 | 13.3 | 214 (with the activations) |
| MoE activations | 15.9 | 15.9 | 214 (with the weights) |
| attention projections | 6.9 | 6.9 | 383 |
| attention core | 26.2 | 4.4 | 24 (141 with FA) |
| relative bias | 5.1 | 2.7 | 8 |
| short convolutions | 6.7 | 6.7 | 0.4 |
| loop control | 11.5 | 11.5 | 8 |
| mix (depth attention) | 5.6 | 5.6 | 0.5 |
| clip / norm | 3.9 | 3.9 | ~0 |
| attention gate | 3.0 | 3.0 | ~0 |
| norms | 3.2 | 3.2 | ~0 |
| router | 0.8 | 0.8 | 37 |
| **total** | **102.1** | **77.9** | **94 / 124** |

The weights are 14.6 GB of the total, about 14%. The MoE is 29.2 GB (13.3
weights + 15.9 activations) and carries 6.26 TFLOP; the glue (relative bias,
short conv, loop control, mix, clip/norm, gate, norms) is 39.0 GB and carries
almost no FLOPs.

## Arithmetic intensity

The pass is 9.64 TFLOP: MoE 6.26, attention projections 2.64, attention core
0.62, loop control 0.09, router 0.03, the rest negligible.

- `-fa off`: 9.64 / 102.1 = **94 FLOP/byte**
- `-fa on`: 9.64 / 77.9 = **124 FLOP/byte**

The machine balance at 3 TFLOPS FP16 and about 30 GB/s is ~100 FLOP/byte, so
the pass sits near the balance on paper. The achieved rates are far below both
rooflines: 9.64 TFLOP / 26.8 s = 360 GFLOPS (12% of the FP16 peak) and
102 GB / 26.8 s = 3.8 GB/s (13% of the DDR bandwidth). The pass is
latency/occupancy/fill bound, not bandwidth bound. That is why the byte
reductions in the fusions were speed-neutral.

## What is not counted

- The library GEMM's per-call F16 dequant temp. The quantized expert weight is
  dequantized to F16 and read back, roughly 86 GB of extra write+read per
  ubatch (see `inkling2-sycl-gemm-audit.md`). The table counts the quantized
  weight read only.
- The CPU ring fill: about 15 GB from disk plus the ring write, on the CPU,
  sharing the same DDR.
- Cache hits: the small tensors are L2/L3 resident; the 100 MB bias table and
  the 96 MB score matrix are not.

## Changes since

- The relative-bias fusion removed 44.0 -> 5.1 GB (`-fa off`) and 51.5 -> 2.7
  (`-fa on`).
- The short-conv fusion removed 16.5 -> 6.7 GB. The first estimate was 25.1 GB
  because it counted the concat as `n_conv * ch * T`; the concat is
  `(T + n_conv - 1) * ch`.
- The NVFP4 F16 route and the shared F16 activation cache remove a few more GB
  (not re-tabulated); the measured speed was neutral within the session noise.
