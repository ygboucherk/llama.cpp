# Inkling 2 on the SYCL backend

This note records the SYCL work for Inkling 2 on the Alder Lake GT2 iGPU
(Iris Xe, 80 EU). It covers the fused glue kernels, why an F16 build is not
faster on this part, and the failed expert MMID experiments.

## Fused Inkling 2 chains

`ggml/src/ggml-sycl/inkling2.cpp` implements the GPU side of the glue chains
that the CPU backend fuses in `ggml-cpu/inkling2.cpp` and the CUDA backend
fuses in `ggml-cuda/inkling2.cu`.

Implemented:

- `MIX`: `RMS_NORM CONCAT TRANSPOSE CONT REPEAT MUL_MAT SOFT_MAX MUL_MAT`
- `RELBIAS`: `SUB PERMUTE CONT GET_ROWS RESHAPE PERMUTE CONT CPY ADD [CPY]`
- `CTRL_NORM`: `RMS_NORM RMS_NORM CONCAT`
- `CTRL_TAIL`: `TANH MUL SUB TANH MUL ADD`

`CTRL_OUT` is ported but disabled by default. The naive per-element dot was
slower than the existing GPU matmuls. It can be enabled with
`GGML_SYCL_INKLING2_CTRL_OUT=1`.

The MMID activation copy was also fixed: the contiguous buffer row stride is
`sizeof(float)*ne10`, not the original tensor stride `nb11`. Without that fix,
current-source SYCL aborted on `GGML_ASSERT(nb11 == sizeof(float)*ne10)`.

Measured on `pp1024`, `-fa 1`, warmed page cache:

| configuration | t/s |
|---|---:|
| SYCL CPU only, `-ngl 0` | 30.77 |
| GPU attention + CPU MoE, before fusions | 14.80 |
| GPU attention + CPU MoE, with fusions | 26.44 |
| CPU build | ~31.5 |

The GPU path is still slower than the CPU build, but it is now usable when the
CPU is busy.

## Why F16 does not help on ADL GT2

The Alder Lake GT2 iGPU has no XMX matrix engines. In
`ggml-sycl/fused-gemm.hpp` the ADL target is assigned `FG_AOT_SG 0`. As a
result `fg_device_combos()` returns 0 and the XMX dequant-GEMM path is never
used for the quantized expert weights.

Building with `GGML_SYCL_F16=ON` changes the default dynamic precision to F16,
but without XMX the fallback library GEMM only adds conversion work. Measured:

| build | `pp1024`, `-ngl 99 -ncmoe 99` |
|---|---:|
| `GGML_SYCL_F16=OFF` | 26.44 t/s |
| `GGML_SYCL_F16=ON` | 19.34 t/s |

The F16 build is kept off.

`ggml_sycl_supports_mmq()` is also hard-coded to false because of accuracy
issues. The MoE MMVQ kernels that support IQ1_S/IQ2_XXS/Q2_0 are decode paths
only (`ne12 == 1`), so they do not cover prefill.

## Failed expert MMID experiments

At `pp1024`, about 8192 routed rows are spread over 128 experts, about 64 rows
per expert. Almost every expert is active. The existing per-expert loop then
runs one small GEMM per expert (`N` about 64), which is a poor shape for the
library GEMM, especially without XMX.

Two opt-in dp4a paths were tried. Both are behind
`GGML_SYCL_MMID_DP4A`, which defaults to 0.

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

### Conclusion

Both dp4a paths are disabled by default:

```sh
GGML_SYCL_MMID_DP4A=0   # default, library GEMM
GGML_SYCL_MMID_DP4A=1   # experimental dp4a path
```

Do not enable them without a new kernel design.

## Next steps

The viable GPU expert kernel needs 2D tiling:

- a work-group handles a tile of output rows, for example 8
- weight rows for the tile stay in local memory
- activation blocks for a tile of routed rows are also staged in local memory
- the tile computes an 8x8 or 16x16 block before moving on

A persistent or grouped kernel with a device-side expert schedule is also
needed so the GPU does not run hundreds of short per-expert launches. The
current host-side per-expert loop cannot keep the GPU busy when almost every
expert is active.
