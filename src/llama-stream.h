#pragma once

#include "ggml-backend.h"

#include <map>
#include <memory>
#include <vector>

struct llama_model;
struct llm_graph_context;

// streams host-resident dense weights of GPU layers into a device-readable bank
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
    ggml_tensor * get(const ggml_tensor * w) const;

    // layer of w, -1 if w is not streamed
    int32_t layer_of(const ggml_tensor * w) const;

    // the GPU backend that owns the bank, nullptr if the cache is disabled
    ggml_backend_t backend() const;

    // add the start-of-use ticket, once per layer use
    void build_ticket(const llm_graph_context & g, int32_t il) const;

    // scheduler copy callback
    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph);

    // clear the per-graph state before the graph is built
    void begin_graph() const;

    // join in-flight prefetch and clear the per-graph state
    void reset_prefetch() const;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

using llama_stream_cache_ptr = std::unique_ptr<llama_stream_cache>;
