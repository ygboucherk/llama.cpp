#pragma once

#include <algorithm>
#include <cstdint>
#include <map>
#include <vector>

struct ggml_tensor;

// per-graph stream state: one entry per layer use
// owned by the graph result, so building another graph cannot reset it
struct llama_stream_use {
    std::vector<int32_t> layer;     // layer of each streamed use, in graph order
    std::vector<bool>    committed; // whether the use got its ticket
    int32_t last_use = -1;          // index of the last reserved use
    bool warned_no_ticket = false;  // the graph ran out of stream tickets

    // bank view -> host weight, for checks that only know the original weight
    std::map<const ggml_tensor *, const ggml_tensor *> view_src;

    void clear() {
        layer.clear();
        std::fill(committed.begin(), committed.end(), false);
        last_use = -1;
        warned_no_ticket = false;
        view_src.clear();
    }
};
