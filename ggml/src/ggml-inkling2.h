#pragma once

// Shared structural detection for the Inkling 2 glue chains. The op sequence and
// the edges are the same in the SYCL, CPU and CUDA backends, so they live here.
// The shape, type and alias checks stay per backend: the kernels and their limits
// differ, and so do the chain variants (CUDA has its own RELBIAS and clip forms).
//
// The kernels themselves stay per backend.

#include "ggml-impl.h"

namespace ggml_inkling2 {

// MIX: RMS_NORM CONCAT TRANSPOSE CONT REPEAT MUL_MAT SOFT_MAX MUL_MAT
inline bool match_mix_chain(const ggml_cgraph * cgraph, int i) {
    return ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_CONCAT, GGML_OP_TRANSPOSE, GGML_OP_CONT,
                GGML_OP_REPEAT, GGML_OP_MUL_MAT, GGML_OP_SOFT_MAX, GGML_OP_MUL_MAT }, { i + 7 }) &&
           ggml_check_edges(cgraph, i, { {1, 1, 0}, {2, 0, 1}, {3, 0, 2}, {5, 0, 1}, {5, 1, 4}, {6, 0, 5},
                {7, 0, 3}, {7, 1, 6} });
}

// RELBIAS: MUL_MAT [SUB] PERMUTE CONT GET_ROWS RESHAPE PERMUTE CONT
// Returns the gathered bias index and whether the SUB was present.
inline bool match_relbias_proj_chain(const ggml_cgraph * cgraph, int i, int & kq_b_idx, bool & has_sub) {
    static const enum ggml_op chain_sub[8] = { GGML_OP_MUL_MAT, GGML_OP_SUB, GGML_OP_PERMUTE, GGML_OP_CONT,
                                              GGML_OP_GET_ROWS, GGML_OP_RESHAPE, GGML_OP_PERMUTE, GGML_OP_CONT };
    static const enum ggml_op chain_nosub[7] = { GGML_OP_MUL_MAT, GGML_OP_PERMUTE, GGML_OP_CONT,
                                                GGML_OP_GET_ROWS, GGML_OP_RESHAPE, GGML_OP_PERMUTE, GGML_OP_CONT };

    has_sub = i + 1 < cgraph->n_nodes && cgraph->nodes[i + 1]->op == GGML_OP_SUB &&
              cgraph->nodes[i + 1]->src[0] == cgraph->nodes[i];
    const int off = has_sub ? 1 : 0;
    kq_b_idx = i + 6 + off;

    return kq_b_idx < cgraph->n_nodes &&
           ggml_can_fuse_subgraph(cgraph, i, has_sub ? 8 : 7, has_sub ? chain_sub : chain_nosub, &kq_b_idx, 1);
}

// CTRL_NORM: RMS_NORM RMS_NORM CONCAT
inline bool match_ctrl_norm_chain(const ggml_cgraph * cgraph, int i) {
    return ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_RMS_NORM, GGML_OP_CONCAT }, { i + 2 }) &&
           ggml_check_edges(cgraph, i, { {2, 0, 0}, {2, 1, 1} });
}

// CTRL_TAIL: UNARY MUL SUB UNARY MUL ADD
inline bool match_ctrl_tail_chain(const ggml_cgraph * cgraph, int i) {
    return ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_SUB, GGML_OP_UNARY, GGML_OP_MUL,
                GGML_OP_ADD }, { i + 5 }) &&
           ggml_check_edges(cgraph, i, { {1, 0, 0}, {2, 1, 1}, {4, 0, 3}, {5, 0, 2}, {5, 1, 4} });
}

} // namespace ggml_inkling2
