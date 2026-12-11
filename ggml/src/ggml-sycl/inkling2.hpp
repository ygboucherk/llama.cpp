#pragma once

#include "common.hpp"

// Fusions of the Inkling 2 glue chains. The CPU and CUDA backends have the same
// chains; the SYCL backend otherwise runs them as many small ops and copies.
enum ggml_sycl_inkling2_fusion {
    GGML_SYCL_INKLING2_NONE,
    GGML_SYCL_INKLING2_MIX,       // RMS_NORM CONCAT TRANSPOSE CONT REPEAT MUL_MAT SOFT_MAX MUL_MAT
    GGML_SYCL_INKLING2_RELBIAS,   // MUL_MAT [SUB] PERMUTE CONT GET_ROWS RESHAPE PERMUTE CONT [ADD] [CPY]
    GGML_SYCL_INKLING2_CONV,      // CONCAT CPY SSM_CONV RESHAPE ADD SCALE [ADD]
    GGML_SYCL_INKLING2_CTRL_NORM, // RMS_NORM RMS_NORM CONCAT
    GGML_SYCL_INKLING2_CTRL_TAIL, // TANH MUL SUB TANH MUL ADD
};

struct ggml_sycl_inkling2_args {
    ggml_sycl_inkling2_fusion type = GGML_SYCL_INKLING2_NONE;

    int n_nodes = 0;

    ggml_tensor * dst = nullptr;

    // src[] and node[] are positional; the meaning depends on type:
    //   MIX:       src[0]=p, src[1]=x, src[2]=q
    //              node[0]=norm, node[1]=softmax, node[2]=concat
    //   RELBIAS:   src[0]=tab, src[1]=cur, src[2]=pos, src[3]=mask, src[4]=sub
    //   CONV:      src[0]=past, src[1]=cur, src[2]=w, src[3]=cell, src[4]=residual
    //              node[0]=scale, node[1]=res, node[2]=dyn3
    //   CTRL_NORM: src[0]=a, src[1]=b
    //              node[0]=norm_a, node[1]=norm_b
    //   CTRL_TAIL: src[0]=f, src[1]=g, src[2]=x, src[3]=m
    const ggml_tensor * src[5]  = {};
    const ggml_tensor * node[6] = {};

    // CONV: dst can be written directly; otherwise the kernel writes res and copies
    bool direct = false;
};

bool ggml_sycl_inkling2_match(const ggml_cgraph * cgraph, int i, ggml_sycl_inkling2_args & args);

void ggml_sycl_inkling2_fused(ggml_backend_sycl_context & ctx, const ggml_sycl_inkling2_args & args);
