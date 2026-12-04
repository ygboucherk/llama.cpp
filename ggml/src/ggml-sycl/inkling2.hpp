#pragma once

#include "common.hpp"

// Fusions of the Inkling 2 glue chains. The CPU and CUDA backends have the same
// chains; the SYCL backend otherwise runs them as many small ops and copies.
enum ggml_sycl_inkling2_fusion {
    GGML_SYCL_INKLING2_NONE,
    GGML_SYCL_INKLING2_MIX,       // RMS_NORM CONCAT TRANSPOSE CONT REPEAT MUL_MAT SOFT_MAX MUL_MAT
    GGML_SYCL_INKLING2_RELBIAS,   // SUB PERMUTE CONT GET_ROWS RESHAPE PERMUTE CONT CPY ADD [CPY]
    GGML_SYCL_INKLING2_CTRL_OUT,  // MUL_MAT MUL_MAT TANH MUL SUB TANH MUL ADD
    GGML_SYCL_INKLING2_CTRL_NORM, // RMS_NORM RMS_NORM CONCAT
    GGML_SYCL_INKLING2_CTRL_TAIL, // TANH MUL SUB TANH MUL ADD
};

struct ggml_sycl_inkling2_args {
    ggml_sycl_inkling2_fusion type = GGML_SYCL_INKLING2_NONE;

    int n_nodes = 0;

    ggml_tensor * dst = nullptr;

    const ggml_tensor * src[4]  = {};
    const ggml_tensor * node[6] = {};
};

bool ggml_sycl_inkling2_match(const ggml_cgraph * cgraph, int i, ggml_sycl_inkling2_args & args);

void ggml_sycl_inkling2_fused(ggml_backend_sycl_context & ctx, const ggml_sycl_inkling2_args & args);
