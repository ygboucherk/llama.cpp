#ifndef GGML_SYCL_FATTN_SPARSE_HPP
#define GGML_SYCL_FATTN_SPARSE_HPP

#include "common.hpp"

// Gather the K/V rows selected by a sparse mask and re-dispatch the dense
// kernels onto them. Returns false if the caller should use the dense path.
bool ggml_sycl_flash_attn_ext_sparse(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

// Gather K/V rows named by a row list into contiguous per-head buffers.
void ggml_sycl_fattn_gather_rows(sycl::queue * stream, const uint8_t * src, uint8_t * dst,
        const int32_t * rows, size_t row_size, size_t src_nb1, size_t src_nb2,
        int64_t n_kv, int64_t n_head);

#endif // GGML_SYCL_FATTN_SPARSE_HPP
