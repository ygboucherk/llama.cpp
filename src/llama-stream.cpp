#include "llama-stream.h"

#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-model.h"

#include "ggml-cpp.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <map>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

// a weight that lives in host memory and can be streamed
static bool stream_is_host_weight(const ggml_tensor * t) {
    return t->buffer != nullptr &&
        ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
        ggml_backend_buffer_is_host(t->buffer);
}

// dense matmul weights are contiguous 2D tensors
static bool stream_is_dense_weight(const ggml_tensor * t) {
    if (t->ne[2] != 1 || t->ne[3] != 1 || t->ne[0] <= 1 || t->ne[1] <= 1) {
        return false;
    }
    if (strstr(t->name, "_exps") != nullptr) {
        return false;
    }
    if (strstr(t->name, "token_embd") != nullptr || strstr(t->name, "tok_embd") != nullptr) {
        return false;
    }
    // the bank tensor is recreated from ne and type, so the rows must be contiguous
    return t->nb[1] == ggml_row_size(t->type, t->ne[0]) && t->nb[2] == t->nb[1]*t->ne[1];
}

// layer of a tensor, n_layer for the output head, -1 if it is not a layer weight
static int32_t stream_layer_of(const ggml_tensor * t, int32_t n_layer) {
    int il = -1;
    if (sscanf(t->name, "blk.%d.", &il) == 1) {
        return il;
    }
    if (strncmp(t->name, "output.", 7) == 0) {
        return n_layer;
    }
    return -1;
}

// a CPU writable bank lets the prefetch write the weights in place
static ggml_backend_buffer_type_t stream_shared_buft(ggml_backend_t backend) {
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    using shared_buft_t = ggml_backend_buffer_type_t (*)(ggml_backend_dev_t);
    auto fn = (shared_buft_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_sycl_shared_buffer_type");
    return fn != nullptr ? fn(dev) : nullptr;
}

}

struct llama_stream_cache::impl {
    struct layer {
        int32_t il = -1;
        std::vector<ggml_tensor *> src;  // host weights
        std::vector<ggml_tensor *> view; // [n_slots * src.size()]
    };

    int32_t n_slots = 1;
    int32_t depth   = 2;
    int32_t n_layer = 0;

    // the loop graph revisits layers out of order, so il + lookahead is not the next layer
    bool prefetch_seq = true;

    ggml_backend_t             backend = nullptr;
    ggml_backend_buffer_type_t buft    = nullptr;
    ggml_backend_buffer_ptr    buf;
    size_t                     buf_size = 0;
    bool                       bank_cpu = false;

    std::vector<layer> layers;
    std::unordered_map<const ggml_tensor *, std::pair<int32_t, int32_t>> tensor_of; // w -> {il, ip}
    mutable std::unordered_map<const ggml_tensor *, int32_t> ticket_of; // ticket -> il
    std::vector<ggml_tensor *> tickets; // host I32 [1], one per layer use

    mutable int32_t last_stream_layer = -1;
    mutable int32_t ticket_next       = 0;
    mutable std::vector<int32_t> slot_layer; // layer currently in each ring slot
    mutable std::map<int32_t, std::thread> pf_threads;
    mutable std::vector<bool> pf_prefetched;
    mutable std::atomic<int64_t> n_tickets{0};
    mutable std::atomic<int64_t> n_fills{0};

    ggml_context_ptr ctx_bank;
    ggml_context_ptr ctx_host;
    ggml_backend_buffer_ptr buf_host;
    size_t buf_host_size = 0;

    impl(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends,
            const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, int depth) :
            depth(std::max(1, depth)), n_layer((int32_t) model.layers.size()) {
        prefetch_seq = model.arch != LLM_ARCH_INKLING2_LOOP;
        if (no_alloc) {
            LLAMA_LOG_WARN("%s: stream cache is disabled with no_alloc\n", __func__);
            return;
        }

        // one GPU for now; the layers of other devices are left alone
        size_t idev = backends.size();
        for (size_t i = 0; i < backends.size(); ++i) {
            const auto type = ggml_backend_dev_type(ggml_backend_get_device(backends[i]));
            if (type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                idev = i;
                break;
            }
        }
        if (idev == backends.size()) {
            LLAMA_LOG_WARN("%s: stream cache requires a GPU backend\n", __func__);
            return;
        }
        backend = backends[idev];
        buft    = bufts[idev];

        // the shared USM bank is CPU writable even though its buft is not marked as host
        ggml_backend_buffer_type_t buft_bank = getenv("LLAMA_STREAM_CACHE_DEVICE_BANK") ? nullptr : stream_shared_buft(backend);
        if (buft_bank != nullptr) {
            buft = buft_bank;
            bank_cpu = true;
        } else {
            buft = bufts[idev];
            bank_cpu = ggml_backend_buft_is_host(buft);
        }

        ggml_backend_dev_t dev = ggml_backend_get_device(backend);

        ggml_init_params params_probe = {
            /*.mem_size   =*/ 2*ggml_tensor_overhead(),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ggml_context * ctx_probe = ggml_init(params_probe);
        if (ctx_probe == nullptr) {
            throw std::runtime_error("failed to create the stream probe context");
        }

        const std::vector<ggml_tensor *> all = model.tensors();
        std::map<int32_t, std::vector<ggml_tensor *>> by_layer;
        for (ggml_tensor * t : all) {
            if (!stream_is_host_weight(t) || !stream_is_dense_weight(t)) {
                continue;
            }
            // the output head is one large tensor, keep it out of the per-layer ring
            const int32_t il = stream_layer_of(t, n_layer);
            if (il < 0 || il >= n_layer) {
                continue;
            }
            if (model.dev_layer(il) != dev) {
                continue;
            }
            // do not allocate a bank for a type that the backend cannot multiply
            ggml_reset(ctx_probe);
            ggml_tensor * act   = ggml_new_tensor_2d(ctx_probe, GGML_TYPE_F32, t->ne[0], 1);
            ggml_tensor * probe = ggml_mul_mat(ctx_probe, t, act);
            if (!ggml_backend_supports_op(backend, probe)) {
                continue;
            }
            by_layer[il].push_back(t);
        }
        ggml_free(ctx_probe);
        if (by_layer.empty()) {
            LLAMA_LOG_INFO("%s: no host dense weights on the GPU, stream cache is disabled\n", __func__);
            return;
        }

        const size_t align = ggml_backend_buft_get_alignment(buft);
        std::map<int32_t, std::vector<size_t>> offsets;
        size_t max_layer_bytes = 0;
        size_t n_tensors = 0;
        for (auto & [il, ts] : by_layer) {
            size_t off = 0;
            for (const ggml_tensor * t : ts) {
                offsets[il].push_back(off);
                off += GGML_PAD(ggml_nbytes(t), align);
            }
            max_layer_bytes = std::max(max_layer_bytes, off);
            n_tensors += ts.size();
        }
        if (max_layer_bytes == 0 || size < max_layer_bytes) {
            LLAMA_LOG_WARN("%s: stream cache budget of %.2f MiB is too small for a %.2f MiB layer\n", __func__,
                    size/1024.0/1024.0, max_layer_bytes/1024.0/1024.0);
            return;
        }

        n_slots = std::min<int32_t>(depth + 1, (int32_t) (size / max_layer_bytes));
        if (n_slots < 1) {
            return;
        }
        if (!bank_cpu) {
            n_slots = 1;
        }
        buf_size = (size_t) n_slots*max_layer_bytes;
        buf.reset(ggml_backend_buft_alloc_buffer(buft, buf_size));
        if (!buf) {
            LLAMA_LOG_WARN("%s: failed to allocate the %.2f MiB bank\n", __func__, buf_size/1024.0/1024.0);
            return;
        }
        ggml_backend_buffer_set_usage(buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_buffer_clear(buf.get(), 0);

        const size_t n_bank_tensors = n_slots*n_tensors + by_layer.size() + 1;
        ggml_init_params params_bank = {
            /*.mem_size   =*/ n_bank_tensors*ggml_tensor_overhead(),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ctx_bank.reset(ggml_init(params_bank));
        if (!ctx_bank) {
            throw std::runtime_error("failed to create the stream bank context");
        }

        layers.resize(n_layer + 1);
        for (auto & [il, ts] : by_layer) {
            layer & l = layers[il];
            l.il = il;
            l.src = ts;
            for (int32_t s = 0; s < n_slots; ++s) {
                for (size_t ip = 0; ip < ts.size(); ++ip) {
                    const ggml_tensor * t = ts[ip];
                    ggml_tensor * v = ggml_new_tensor_3d(ctx_bank.get(), t->type, t->ne[0], t->ne[1], 1);
                    GGML_ASSERT(ggml_nbytes(v) == ggml_nbytes(t));
                    v->data = (char *) ggml_backend_buffer_get_base(buf.get()) + (size_t) s*max_layer_bytes + offsets[il][ip];
                    v->buffer = buf.get();
                    ggml_backend_buffer_init_tensor(buf.get(), v);
                    ggml_format_name(v, "stream.%d.%s.%d", il, t->name, s);
                    l.view.push_back(v);
                }
            }
            for (size_t ip = 0; ip < ts.size(); ++ip) {
                tensor_of[ts[ip]] = { il, (int32_t) ip };
            }
        }

        const size_t align_host = ggml_backend_buft_get_alignment(ggml_backend_cpu_buffer_type());
        buf_host_size = GGML_PAD((size_t) (n_layer + 1)*sizeof(int32_t), align_host);
        buf_host.reset(ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), buf_host_size));
        if (!buf_host) {
            throw std::runtime_error("failed to allocate the stream tickets");
        }
        ggml_backend_buffer_set_usage(buf_host.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        ggml_init_params params_host = {
            /*.mem_size   =*/ (size_t) (n_layer + 1)*ggml_tensor_overhead(),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ctx_host.reset(ggml_init(params_host));
        if (!ctx_host) {
            throw std::runtime_error("failed to create the stream ticket context");
        }
        tickets.reserve(n_layer + 1);
        for (int32_t i = 0; i <= n_layer; ++i) {
            ggml_tensor * t = ggml_new_tensor_1d(ctx_host.get(), GGML_TYPE_I32, 1);
            t->data = (char *) ggml_backend_buffer_get_base(buf_host.get()) + (size_t) i*sizeof(int32_t);
            t->buffer = buf_host.get();
            *(int32_t *) t->data = 0;
            ggml_format_name(t, "stream.ticket.%d", i);
            tickets.push_back(t);
        }

        slot_layer.assign(n_slots, -1);
        pf_prefetched.assign(n_layer + 1, false);

        LLAMA_LOG_INFO("%s: %s, %zu layers, %zu tensors, %d slots, %.2f MiB bank\n", __func__,
                ggml_backend_buft_name(buft), by_layer.size(), n_tensors, n_slots, buf_size/1024.0/1024.0);
    }

    ~impl() {
        reset_prefetch();
        if (getenv("LLAMA_STREAM_CACHE_DEBUG")) {
            fprintf(stderr, "llama_stream_cache: tickets = %lld, fills = %lld\n",
                    (long long) n_tickets.load(), (long long) n_fills.load());
        }
    }

    void fill_layer(int32_t il) const {
        const layer & l = layers[il];
        const int32_t s = il % n_slots;
        for (size_t ip = 0; ip < l.src.size(); ++ip) {
            ggml_tensor * dst = l.view[(size_t) s*l.src.size() + ip];
            if (bank_cpu) {
                memcpy(dst->data, l.src[ip]->data, ggml_nbytes(l.src[ip]));
            } else {
                ggml_backend_tensor_set(dst, l.src[ip]->data, 0, ggml_nbytes(l.src[ip]));
            }
        }
        if (getenv("LLAMA_STREAM_CACHE_DEBUG") && n_fills.load() == 0 && !l.src.empty()) {
            fprintf(stderr, "llama_stream_cache: first fill view %p data %p\n",
                    (void *) l.view[0], l.view[0]->data);
        }
        if (bank_cpu && getenv("LLAMA_STREAM_CACHE_DEBUG")) {
            for (size_t ip = 0; ip < l.src.size(); ++ip) {
                const ggml_tensor * src = l.src[ip];
                const ggml_tensor * dst = l.view[(size_t) s*l.src.size() + ip];
                const size_t n = std::min<size_t>(ggml_nbytes(src), 4096);
                size_t diff = 0;
                for (size_t i = 0; i < n; ++i) {
                    diff += ((const uint8_t *) src->data)[i] != ((const uint8_t *) dst->data)[i];
                }
                const bool meta = src->type == dst->type &&
                    src->ne[0] == dst->ne[0] && src->ne[1] == dst->ne[1] &&
                    src->ne[2] == dst->ne[2] && src->ne[3] == dst->ne[3] &&
                    src->nb[0] == dst->nb[0] && src->nb[1] == dst->nb[1] &&
                    src->nb[2] == dst->nb[2] && src->nb[3] == dst->nb[3];
                if (!meta || diff != 0) {
                    fprintf(stderr, "llama_stream_cache: BAD fill layer %d slot %d tensor %zu meta %d diff %zu/%zu\n",
                            il, s, ip, meta, diff, n);
                }
            }
        }
        n_fills++;
        slot_layer[s] = il;
    }

    void start_prefetch(int32_t il) {
        if (n_slots < 2 || il < 0 || il >= (int32_t) layers.size() || pf_prefetched[il]) {
            return;
        }
        const layer & l = layers[il];
        if (l.src.empty()) {
            return;
        }
        pf_threads[il] = std::thread([this, il] { fill_layer(il); });
        pf_prefetched[il] = true;
    }

    void begin_graph() const {
        reset_prefetch();
        ticket_next = 0;
    }

    void reset_prefetch() const {
        for (auto & [il, th] : pf_threads) {
            if (th.joinable()) {
                th.join();
            }
        }
        pf_threads.clear();
        std::fill(pf_prefetched.begin(), pf_prefetched.end(), false);
        std::fill(slot_layer.begin(), slot_layer.end(), -1);
        last_stream_layer = -1;
    }

    ggml_tensor * get(const ggml_tensor * w) const {
        const auto it = tensor_of.find(w);
        if (it == tensor_of.end()) {
            return nullptr;
        }
        const layer & l = layers[it->second.first];
        const int32_t ip = it->second.second;
        return l.view[(size_t) (l.il % n_slots)*l.src.size() + ip];
    }

    int32_t layer_of(const ggml_tensor * w) const {
        const auto it = tensor_of.find(w);
        return it != tensor_of.end() ? it->second.first : -1;
    }

    void build_ticket(const llm_graph_context & g, int32_t il) const {
        if (il < 0 || il >= (int32_t) layers.size() || il == last_stream_layer) {
            return;
        }
        const layer & l = layers[il];
        if (l.src.empty()) {
            return;
        }
        // one ticket per use: the scheduler copies a host tensor once per graph, so a
        // shared ticket would not refill a layer that a later loop pass revisits
        if (ticket_next >= (int32_t) tickets.size()) {
            LLAMA_LOG_WARN("%s: out of stream tickets\n", __func__);
            return;
        }
        ggml_tensor * ticket = tickets[ticket_next++];
        ticket_of[ticket] = il;
        // the MoE cache uses get_rows for its slot map; the scheduler starts a split
        // and calls the copy callback for the host ticket
        ggml_tensor * out = ggml_get_rows(g.ctx0, ticket, ticket);
        ggml_backend_sched_set_tensor_backend(g.sched, out, backend);
        ggml_build_forward_expand(g.gf, out);
        last_stream_layer = il;
    }

    bool copy(ggml_backend_t backend_, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
        GGML_UNUSED(graph);
        const auto it = ticket_of.find(src);
        if (it == ticket_of.end()) {
            return false;
        }
        GGML_ASSERT(backend_ == backend);
        const int32_t il = it->second;
        n_tickets++;
        if (getenv("LLAMA_STREAM_CACHE_DEBUG") && n_tickets.load() == 1) {
            fprintf(stderr, "llama_stream_cache: first ticket, layer %d\n", il);
        }

        auto th = pf_threads.find(il);
        if (th != pf_threads.end()) {
            th->second.join();
            pf_threads.erase(th);
        }
        if (slot_layer[il % n_slots] != il) {
            fill_layer(il);
        }
        // the fill must be visible to the compute stream before the split runs
        ggml_backend_synchronize(backend_);

        const int32_t lookahead = (!prefetch_seq || getenv("LLAMA_STREAM_CACHE_NO_PREFETCH")) ? 0 : n_slots - 1;
        if (lookahead > 0) {
            if (il == 0) {
                for (int32_t j = 1; j <= lookahead; ++j) {
                    start_prefetch(il + j);
                }
            } else {
                start_prefetch(il + lookahead);
            }
        }

        // the ticket value is irrelevant, but the destination must be defined
        const int32_t zero = 0;
        ggml_backend_tensor_set_async(backend_, dst, &zero, 0, sizeof(zero));
        return true;
    }
};

llama_stream_cache::llama_stream_cache(const llama_model & model, bool no_alloc,
        const std::vector<ggml_backend_t> & backends,
        const std::vector<ggml_backend_buffer_type_t> & bufts,
        size_t size, int depth) :
    pimpl(new impl(model, no_alloc, backends, bufts, size, depth)) {
}

llama_stream_cache::~llama_stream_cache() = default;

ggml_tensor * llama_stream_cache::get(const ggml_tensor * w) const {
    return pimpl->get(w);
}

int32_t llama_stream_cache::layer_of(const ggml_tensor * w) const {
    return pimpl->layer_of(w);
}

ggml_backend_t llama_stream_cache::backend() const {
    return pimpl->buf ? pimpl->backend : nullptr;
}

void llama_stream_cache::build_ticket(const llm_graph_context & g, int32_t il) const {
    pimpl->build_ticket(g, il);
}

bool llama_stream_cache::copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
    return pimpl->copy(backend, src, dst, graph);
}

void llama_stream_cache::begin_graph() const {
    pimpl->begin_graph();
}

void llama_stream_cache::reset_prefetch() const {
    pimpl->reset_prefetch();
}

std::map<ggml_backend_buffer_type_t, size_t> llama_stream_cache::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> res;
    if (pimpl->buf) {
        res[ggml_backend_buffer_get_type(pimpl->buf.get())] += pimpl->buf_size;
    }
    if (pimpl->buf_host) {
        res[ggml_backend_buffer_get_type(pimpl->buf_host.get())] += pimpl->buf_host_size;
    }
    return res;
}
