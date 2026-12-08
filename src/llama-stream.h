#pragma once

#include "ggml-backend.h"
#include "llama-stream-use.h"

#include <map>
#include <memory>
#include <vector>

struct llama_model;
struct llm_graph_context;

// streams host-resident dense and expert weights of GPU layers into a device-readable bank
// the source weights stay in the CPU buffer (the mmap), the graph reads the bank
class llama_stream_cache {
public:
    // backends and bufts are the context backends, in the same order as llama_context
    // size is the bank budget in bytes, depth is the number of layers prefetched ahead
    llama_stream_cache(const llama_model & model, bool no_alloc,
            const std::vector<ggml_backend_t> & backends,
            const std::vector<ggml_backend_buffer_type_t> & bufts,
            size_t size, int depth);
    ~llama_stream_cache();

    // bank view of w for this graph, nullptr if w is not streamed
    // reserves the layer use, the slot follows from its index
    ggml_tensor * begin_use(llama_stream_use & use, const ggml_tensor * w, int32_t & use_idx) const;

    // the GPU backend that owns the bank, nullptr if the cache is disabled
    ggml_backend_t backend() const;

    // add the start-of-use ticket of a reserved use, once per layer use
    void commit_use(const llm_graph_context & g, llama_stream_use & use, int32_t use_idx) const;

    // scheduler copy callback
    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, llama_stream_use & use);

    // join in-flight prefetch, the bank contents stay valid
    void reset_prefetch() const;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

using llama_stream_cache_ptr = std::unique_ptr<llama_stream_cache>;
