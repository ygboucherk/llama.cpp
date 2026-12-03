#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Amount of wdata to reserve for tiled workspaces
size_t ggml_tiled_wdata_size(int n_tasks, struct ggml_tensor * dst);

// master switch (GGML_CPU_TILED_MM env), shared with the ggml-cpu plan
bool ggml_tiled_matmul_enabled(void);

// per-thread throughput weight for the MUL_MAT_ID row split; smt = the thread's sibling is in the pool
float ggml_tiled_thread_weight(int core_type, bool smt);

// topology helpers for the threadpool SMT placement
int ggml_tiled_cpu_sibling(int cpu);
int ggml_tiled_cpu_n_physical(void);

// tiled K-quant matmul; returns true if the op was computed here,
// false to fall through to the stock path
bool ggml_compute_forward_mul_mat_tiled(const struct ggml_compute_params * params,
                                        struct ggml_tensor * dst);

// MUL_MAT_ID (MoE) path, one expert; returns true if the expert was computed here, per expert
// eligibility (type gate, batch floor) is decided inside. expert_rows points at the expert's
// row of the matrix_rows table of (expert slot, batch row) int32 pairs; scratch is the
// per-thread tiled_ws region reserved in wdata, n_tasks of ggml_tiled_ws_size() bytes
bool ggml_compute_forward_mul_mat_id_tiled(const struct ggml_compute_params * params,
                                           struct ggml_tensor *               dst,
                                           const struct ggml_tensor *         src0,
                                           const struct ggml_tensor *         src1,
                                           int64_t                            cur_a,
                                           int64_t                            cne1,
                                           const int32_t *                    expert_rows,
                                           int *                              chunk_ctr,
                                           char *                             scratch,
                                           float                              escale);

#ifdef __cplusplus
}
#endif
