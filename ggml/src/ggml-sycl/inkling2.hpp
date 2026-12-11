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

    // MIX
    const ggml_tensor * mix_p       = nullptr;
    const ggml_tensor * mix_x       = nullptr;
    const ggml_tensor * mix_q       = nullptr;
    const ggml_tensor * mix_norm    = nullptr;
    const ggml_tensor * mix_softmax = nullptr;
    const ggml_tensor * mix_concat  = nullptr;

    // RELBIAS
    const ggml_tensor * rel_tab  = nullptr;
    const ggml_tensor * rel_cur  = nullptr;
    const ggml_tensor * rel_pos  = nullptr;
    const ggml_tensor * rel_mask = nullptr;
    const ggml_tensor * rel_sub  = nullptr;

    // CONV
    const ggml_tensor * conv_past     = nullptr;
    const ggml_tensor * conv_cur      = nullptr;
    const ggml_tensor * conv_w        = nullptr;
    const ggml_tensor * conv_cell     = nullptr;
    const ggml_tensor * conv_residual = nullptr;
    const ggml_tensor * conv_scale    = nullptr;
    const ggml_tensor * conv_res      = nullptr;
    const ggml_tensor * conv_dyn3     = nullptr;
    bool                conv_direct   = false;

    // CTRL_NORM
    const ggml_tensor * cn_a      = nullptr;
    const ggml_tensor * cn_b      = nullptr;
    const ggml_tensor * cn_norm_a = nullptr;
    const ggml_tensor * cn_norm_b = nullptr;

    // CTRL_TAIL
    const ggml_tensor * ct_f = nullptr;
    const ggml_tensor * ct_g = nullptr;
    const ggml_tensor * ct_x = nullptr;
    const ggml_tensor * ct_m = nullptr;
};

bool ggml_sycl_inkling2_match(const ggml_cgraph * cgraph, int i, ggml_sycl_inkling2_args & args);

void ggml_sycl_inkling2_fused(ggml_backend_sycl_context & ctx, const ggml_sycl_inkling2_args & args);
