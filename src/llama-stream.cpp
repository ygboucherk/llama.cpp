#include "llama-stream.h"

#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-mmap.h"
#include "llama-model.h"

#include "ggml-cpp.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <vector>

#ifndef _WIN32
#include <unistd.h>
#endif

namespace {

// a weight that lives in host memory and can be streamed
static bool stream_is_host_weight(const ggml_tensor * t) {
    return t->buffer != nullptr &&
        ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
        ggml_backend_buffer_is_host(t->buffer);
}

// dense weights are contiguous 2D matrices and 1D vectors (norm weights, scales)
static bool stream_is_dense_weight(const ggml_tensor * t) {
    if (t->ne[2] != 1 || t->ne[3] != 1 || t->ne[0] <= 1) {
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

// expert weights are contiguous 3D tensors, [ne0, ne1, n_expert]
static bool stream_is_expert_weight(const ggml_tensor * t) {
    if (t->ne[2] <= 1 || t->ne[3] != 1 || t->ne[0] <= 1 || t->ne[1] <= 1) {
        return false;
    }
    if (strstr(t->name, "_exps") == nullptr) {
        return false;
    }
    return t->nb[1] == ggml_row_size(t->type, t->ne[0]) && t->nb[2] == t->nb[1]*t->ne[1];
}

// layer of a tensor, -1 if it is not a layer weight
static int32_t stream_layer_of(const ggml_tensor * t) {
    int il = -1;
    if (sscanf(t->name, "blk.%d.", &il) == 1) {
        return il;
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
        std::vector<ggml_tensor *> src;  // host weights
        std::vector<ggml_tensor *> view; // [n_slots * src.size()]
        std::vector<size_t>        off;  // file offset of each src tensor, (size_t) -1 if unknown
    };

    int32_t n_slots = 1;
    int32_t n_layer = 0;
    int32_t n_fill_threads = 2; // threads that split one layer fill; env: LLAMA_STREAM_FILL_THREADS

    // the mmap source goes through the page cache, which under memory pressure forces reclaim
    // and swap writes; reading the file directly avoids that. env: LLAMA_STREAM_O_DIRECT=0 disables
    std::unique_ptr<llama_file> file_io;
    size_t                      io_align  = 0;
    bool                        io_direct = false;

    ggml_backend_t             backend = nullptr;
    ggml_backend_buffer_type_t buft    = nullptr;
    ggml_backend_buffer_ptr    buf;
    size_t                     buf_size = 0;
    size_t                     n_tensors = 0;       // streamed tensors, for the log
    size_t                     n_stream_layers = 0; // layers with streamed tensors, for the log

    std::vector<layer> layers;
    std::unordered_map<const ggml_tensor *, std::pair<int32_t, int32_t>> tensor_of; // w -> {il, ip}
    std::vector<ggml_tensor *> tickets; // host I32 [1], one per layer use
    std::unordered_map<const ggml_tensor *, int32_t> ticket_use; // ticket -> use index

    // the ring is keyed by graph use, not by block: a looped graph revisits blocks
    // the per-graph use list lives in llama_stream_use, owned by the graph result
    mutable std::vector<int32_t> slot_layer; // layer currently in each ring slot
    mutable std::map<int32_t, std::thread> pf_threads; // slot -> prefetch thread

    ggml_context_ptr ctx_bank;
    ggml_context_ptr ctx_host;
    ggml_backend_buffer_ptr buf_host;
    size_t buf_host_size = 0;

    impl(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends,
            const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, int depth) :
            n_layer((int32_t) model.layers.size()) {
        if (const char * env = getenv("LLAMA_STREAM_FILL_THREADS")) {
            n_fill_threads = std::max(1, std::min(8, atoi(env)));
        }
        if (no_alloc) {
            LLAMA_LOG_WARN("%s: stream cache is disabled with no_alloc\n", __func__);
            return;
        }
        if (!init_backend(backends, bufts)) {
            return;
        }

        std::map<int32_t, std::vector<ggml_tensor *>> by_layer;
        if (!collect_layers(model, by_layer)) {
            return;
        }
        if (!alloc_bank(model, size, depth, by_layer)) {
            return;
        }
        alloc_tickets();
        init_direct_io(model);

        LLAMA_LOG_INFO("%s: %s, %zu layers, %zu tensors, %d slots, %d fill threads, %.2f MiB bank, %s fill\n", __func__,
                ggml_backend_buft_name(buft), n_stream_layers, n_tensors, n_slots, n_fill_threads, buf_size/1024.0/1024.0,
                io_direct ? "direct" : "mmap");
    }

    bool enabled() const {
        return buf != nullptr;
    }

    // one GPU for now; the layers of other devices are left alone
    bool init_backend(const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts) {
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
            return false;
        }
        backend = backends[idev];
        buft    = bufts[idev];

        // the shared USM bank is CPU writable even though its buft is not marked as host
        ggml_backend_buffer_type_t buft_bank = stream_shared_buft(backend);
        if (buft_bank != nullptr) {
            buft = buft_bank;
        } else if (!ggml_backend_buft_is_host(buft)) {
            LLAMA_LOG_WARN("%s: %s has no CPU writable bank, stream cache is disabled\n", __func__,
                    ggml_backend_buft_name(buft));
            return false;
        }
        return true;
    }

    // probe the streamable weights and group them by layer
    bool collect_layers(const llama_model & model, std::map<int32_t, std::vector<ggml_tensor *>> & by_layer) {
        ggml_backend_dev_t dev = ggml_backend_get_device(backend);

        ggml_init_params params_probe = {
            /*.mem_size   =*/ 5*ggml_tensor_overhead(),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ggml_context * ctx_probe = ggml_init(params_probe);
        if (ctx_probe == nullptr) {
            throw std::runtime_error("failed to create the stream probe context");
        }

        const std::vector<ggml_tensor *> all = model.tensors();
        for (ggml_tensor * t : all) {
            if (!stream_is_host_weight(t)) {
                continue;
            }
            // the ring holds dense and expert weights; experts are the 3D _exps tensors
            const bool expert = stream_is_expert_weight(t);
            if (!expert && !stream_is_dense_weight(t)) {
                continue;
            }
            // the output head is one large tensor, keep it out of the per-layer ring
            const int32_t il = stream_layer_of(t);
            if (il < 0 || il >= n_layer) {
                continue;
            }
            if (model.dev_layer(il) != dev) {
                continue;
            }
            // do not allocate a bank for a type that the backend cannot multiply;
            // vectors are read by elementwise ops, which the scheduler checks per op
            ggml_reset(ctx_probe);
            if (expert) {
                ggml_tensor * act = ggml_new_tensor_3d(ctx_probe, GGML_TYPE_F32, t->ne[0], 1, 1);
                ggml_tensor * ids = ggml_new_tensor_2d(ctx_probe, GGML_TYPE_I32, 1, 1);
                ggml_tensor * probe = ggml_mul_mat_id(ctx_probe, t, act, ids);
                if (!ggml_backend_supports_op(backend, probe)) {
                    continue;
                }
            } else if (t->ne[1] > 1) {
                ggml_tensor * act   = ggml_new_tensor_2d(ctx_probe, GGML_TYPE_F32, t->ne[0], 1);
                ggml_tensor * probe = ggml_mul_mat(ctx_probe, t, act);
                if (!ggml_backend_supports_op(backend, probe)) {
                    continue;
                }
            }
            by_layer[il].push_back(t);
        }
        ggml_free(ctx_probe);
        if (by_layer.empty()) {
            LLAMA_LOG_INFO("%s: no host dense or expert weights on the GPU, stream cache is disabled\n", __func__);
            return false;
        }
        return true;
    }

    // size the ring from the largest layer, then create one view per tensor and slot
    bool alloc_bank(const llama_model & model, size_t size, int depth, const std::map<int32_t, std::vector<ggml_tensor *>> & by_layer) {
        const size_t align = ggml_backend_buft_get_alignment(buft);
        std::map<int32_t, std::vector<size_t>> offsets;
        size_t max_layer_bytes = 0;
        n_tensors = 0;
        n_stream_layers = by_layer.size();
        for (auto & [il, ts] : by_layer) {
            size_t off = 0;
            for (const ggml_tensor * t : ts) {
                offsets[il].push_back(off);
                off += GGML_PAD(ggml_nbytes(t), align);
            }
            // one slot is the largest layer (dense + experts); smaller layers leave the rest unused
            max_layer_bytes = std::max(max_layer_bytes, off);
            n_tensors += ts.size();
        }
        if (max_layer_bytes == 0 || size < max_layer_bytes) {
            LLAMA_LOG_WARN("%s: stream cache budget of %.2f MiB is too small for a %.2f MiB layer\n", __func__,
                    size/1024.0/1024.0, max_layer_bytes/1024.0/1024.0);
            return false;
        }

        const int32_t max_depth = std::max(1, depth);
        n_slots = std::min<int32_t>(max_depth + 1, (int32_t) (size / max_layer_bytes));
        if (n_slots < 1) {
            return false;
        }
        buf_size = (size_t) n_slots*max_layer_bytes;
        buf.reset(ggml_backend_buft_alloc_buffer(buft, buf_size));
        if (!buf) {
            LLAMA_LOG_WARN("%s: failed to allocate the %.2f MiB bank\n", __func__, buf_size/1024.0/1024.0);
            return false;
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

        layers.resize(n_layer);
        for (auto & [il, ts] : by_layer) {
            layer & l = layers[il];
            l.src = ts;
            for (const ggml_tensor * t : ts) {
                l.off.push_back(model.mmap_offset(t));
            }
            for (int32_t s = 0; s < n_slots; ++s) {
                for (size_t ip = 0; ip < ts.size(); ++ip) {
                    const ggml_tensor * t = ts[ip];
                    // dense tensors have ne[2] == 1, experts have ne[2] == n_expert, so one view covers both
                    ggml_tensor * v = ggml_new_tensor_3d(ctx_bank.get(), t->type, t->ne[0], t->ne[1], t->ne[2]);
                    GGML_ASSERT(ggml_nbytes(v) == ggml_nbytes(t));
                    v->data = (char *) ggml_backend_buffer_get_base(buf.get()) + (size_t) s*max_layer_bytes + offsets[il][ip];
                    v->buffer = buf.get();
                    GGML_ASSERT(ggml_backend_buffer_init_tensor(buf.get(), v) == GGML_STATUS_SUCCESS);
                    ggml_format_name(v, "stream.%d.%s.%d", il, t->name, s);
                    l.view.push_back(v);
                }
            }
            for (size_t ip = 0; ip < ts.size(); ++ip) {
                tensor_of[ts[ip]] = { il, (int32_t) ip };
            }
        }

        slot_layer.assign(n_slots, -1);
        return true;
    }

    void alloc_tickets() {
        // one ticket per layer use, with headroom for graphs that revisit a layer
        // if a graph needs more, begin_use() keeps the host weight instead
        const size_t max_tickets = 8*((size_t) n_layer + 1);
        const size_t align_host = ggml_backend_buft_get_alignment(ggml_backend_cpu_buffer_type());
        buf_host_size = GGML_PAD(max_tickets*sizeof(int32_t), align_host);
        buf_host.reset(ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), buf_host_size));
        if (!buf_host) {
            throw std::runtime_error("failed to allocate the stream tickets");
        }
        ggml_backend_buffer_set_usage(buf_host.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        ggml_init_params params_host = {
            /*.mem_size   =*/ max_tickets*ggml_tensor_overhead(),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ctx_host.reset(ggml_init(params_host));
        if (!ctx_host) {
            throw std::runtime_error("failed to create the stream ticket context");
        }
        tickets.reserve(max_tickets);
        ticket_use.reserve(max_tickets);
        for (size_t i = 0; i < max_tickets; ++i) {
            ggml_tensor * t = ggml_new_tensor_1d(ctx_host.get(), GGML_TYPE_I32, 1);
            t->data = (char *) ggml_backend_buffer_get_base(buf_host.get()) + i*sizeof(int32_t);
            t->buffer = buf_host.get();
            *(int32_t *) t->data = 0;
            ggml_format_name(t, "stream.ticket.%zu", i);
            tickets.push_back(t);
            ticket_use[t] = (int32_t) i;
        }
    }

    void init_direct_io(const llama_model & model) {
#ifndef _WIN32
        const char * env_direct = getenv("LLAMA_STREAM_O_DIRECT");
        const bool want_direct = env_direct == nullptr || atoi(env_direct) != 0;
        if (want_direct && !model.fname.empty()) {
            bool mapped = true;
            for (const auto & l : layers) {
                for (size_t off : l.off) {
                    mapped = mapped && off != (size_t) -1;
                }
            }
            if (mapped) {
                try {
                    file_io = std::make_unique<llama_file>(model.fname.c_str(), "rb", true);
                    if (file_io->has_direct_io()) {
                        io_direct = true;
                        io_align  = file_io->read_alignment();
                    } else {
                        file_io.reset();
                    }
                } catch (const std::exception &) {
                    file_io.reset();
                }
            }
        }
#else
        GGML_UNUSED(model);
#endif
    }

    ~impl() {
        reset_prefetch();
    }

    // start kernel readahead of the layer source before the copy
    void prefetch_layer(int32_t il) const {
        if (io_direct) {
            return; // a direct read must not populate the page cache
        }
        const layer & l = layers[il];
        llama_memory_ranges mr;
        mr.reserve(l.src.size());
        for (const ggml_tensor * t : l.src) {
            mr.push_back({ t->data, ggml_nbytes(t) });
        }
        llama_prefetch(std::move(mr));
    }

    // direct read of [off, off+len); the unaligned edges go through the aligned bounce buffer
    bool io_read(size_t off, void * dst, size_t len, char * bounce, size_t bounce_size) const {
#ifndef _WIN32
        const size_t a   = io_align;
        const size_t beg = off & ~(a - 1);
        const size_t end = (off + len + a - 1) & ~(a - 1); // aligned, may pass the end of the file
        const int    fd  = file_io->file_id();
        size_t       have = 0;
        for (size_t done = 0; done < end - beg; ) {
            const size_t  n   = std::min(bounce_size, end - beg - done);
            const ssize_t got = pread(fd, bounce, n, (off_t) (beg + done));
            if (got <= 0) {
                break;
            }
            const size_t sbeg = beg + done;
            const size_t cbeg = std::max(sbeg, off);
            const size_t cend = std::min(sbeg + (size_t) got, off + len);
            if (cbeg < cend) {
                memcpy((char *) dst + (cbeg - off), bounce + (cbeg - sbeg), cend - cbeg);
                have = cend - off;
            }
            if ((size_t) got < n) {
                break;
            }
            done += n;
        }
        return have == len;
#else
        GGML_UNUSED(off);
        GGML_UNUSED(dst);
        GGML_UNUSED(len);
        GGML_UNUSED(bounce);
        GGML_UNUSED(bounce_size);
        return false;
#endif
    }

    void copy_tensor(const layer & l, size_t ip, size_t dst_idx, char * bounce, size_t bounce_size) const {
        ggml_tensor * dst = l.view[dst_idx];
        const ggml_tensor * src = l.src[ip];
        const size_t len = ggml_nbytes(src);
        if (io_direct && bounce != nullptr && l.off[ip] != (size_t) -1) {
            if (io_read(l.off[ip], dst->data, len, bounce, bounce_size)) {
                return;
            }
        }
        memcpy(dst->data, src->data, len);
    }

    // fill the whole slot: dense tensors and all experts of the layer
    void fill_layer(int32_t il, int32_t slot) const {
        const layer & l = layers[il];
        const size_t n = l.src.size();
        auto copy_range = [&](size_t ip0, size_t ip1) {
            char * bounce = nullptr;
            size_t bounce_size = 0;
#ifndef _WIN32
            if (io_direct) {
                bounce_size = std::max<size_t>(io_align, 4u << 20);
                bounce_size = (bounce_size + io_align - 1) & ~(io_align - 1);
                if (posix_memalign((void **) &bounce, io_align, bounce_size) != 0) {
                    bounce = nullptr;
                    bounce_size = 0;
                }
            }
#endif
            for (size_t ip = ip0; ip < ip1; ++ip) {
                copy_tensor(l, ip, (size_t) slot*n + ip, bounce, bounce_size);
            }
            free(bounce);
        };
        const size_t n_workers = std::min<size_t>(n_fill_threads, n);
        if (n_workers <= 1) {
            copy_range(0, n);
        } else {
            std::vector<std::thread> workers;
            workers.reserve(n_workers - 1);
            const size_t chunk = (n + n_workers - 1) / n_workers;
            for (size_t w = 1; w < n_workers; ++w) {
                const size_t ip0 = std::min(n, w*chunk);
                const size_t ip1 = std::min(n, (w+1)*chunk);
                if (ip0 < ip1) {
                    workers.emplace_back(copy_range, ip0, ip1);
                }
            }
            copy_range(0, std::min(n, chunk));
            for (auto & t : workers) {
                t.join();
            }
        }
        slot_layer[slot] = il;
    }

    void start_prefetch(const llama_stream_use & use, int32_t u) {
        if (n_slots < 2 || u < 0 || u >= (int32_t) use.layer.size() || !use.committed[u]) {
            return;
        }
        const int32_t il   = use.layer[u];
        const int32_t slot = u % n_slots;
        // check the thread first: it may be writing slot_layer[slot]
        if (pf_threads.count(slot) != 0 || slot_layer[slot] == il) {
            return;
        }
        prefetch_layer(il);
        pf_threads[slot] = std::thread([this, il, slot] { fill_layer(il, slot); });
    }

    void reset_prefetch() const {
        for (auto & [slot, th] : pf_threads) {
            if (th.joinable()) {
                th.join();
            }
        }
        pf_threads.clear();
    }

    ggml_tensor * begin_use(llama_stream_use & use, const ggml_tensor * w, int32_t & u) const {
        const auto it = tensor_of.find(w);
        if (it == tensor_of.end()) {
            u = -1;
            return nullptr;
        }
        if (use.committed.size() != tickets.size()) {
            use.committed.resize(tickets.size(), false);
            use.layer.reserve(tickets.size());
        }
        const int32_t il = it->second.first;
        // one use per layer per graph: a shared physical layer (loop expansion) must not refill
        const int32_t n_uses = (int32_t) use.layer.size();
        if (use.last_use < 0 || use.layer[use.last_use] != il) {
            if (n_uses >= (int32_t) tickets.size()) {
                // out of tickets: keep the host weight for the rest of this graph
                u = -1;
                return nullptr;
            }
            u = n_uses;
            use.layer.push_back(il);
            use.last_use = u;
        } else {
            u = use.last_use;
        }
        const layer & l = layers[il];
        const int32_t slot = u % n_slots;
        return l.view[(size_t) slot*l.src.size() + it->second.second];
    }

    void commit_use(const llm_graph_context & g, llama_stream_use & use, int32_t u) const {
        // one ticket per use: the scheduler copies a host tensor once per graph, so a
        // shared ticket would not refill a layer that a later loop pass revisits
        if (u < 0 || u >= (int32_t) use.committed.size() || use.committed[u]) {
            return;
        }
        GGML_ASSERT(u < (int32_t) use.layer.size());
        ggml_tensor * ticket = tickets[u];
        use.committed[u] = true;
        // the get_rows forces the scheduler to start a split and call the copy callback for the host ticket
        ggml_tensor * out = ggml_get_rows(g.ctx0, ticket, ticket);
        ggml_backend_sched_set_tensor_backend(g.sched, out, backend);
        ggml_build_forward_expand(g.gf, out);
    }

    // wait for the prefetch that owns this slot, if any
    void join_slot(int32_t slot) {
        auto th = pf_threads.find(slot);
        if (th != pf_threads.end()) {
            th->second.join();
            pf_threads.erase(th);
        }
    }

    // keep the lookahead window full: the first use fills it, later uses add one layer
    void start_window(const llama_stream_use & use, int32_t u) {
        const int32_t lookahead = n_slots - 1;
        if (lookahead <= 0) {
            return;
        }
        if (u == 0) {
            for (int32_t j = 1; j <= lookahead; ++j) {
                start_prefetch(use, u + j);
            }
        } else {
            start_prefetch(use, u + lookahead);
        }
    }

    // scheduler copy callback: fill the use's slot, then keep the lookahead window full
    bool copy(ggml_backend_t backend_, const ggml_tensor * src, ggml_tensor * dst, llama_stream_use & use) {
        const auto it = ticket_use.find(src);
        if (it == ticket_use.end()) {
            return false;
        }
        GGML_ASSERT(backend_ == backend);
        const int32_t u    = it->second;
        const int32_t slot = u % n_slots;
        GGML_ASSERT(u >= 0 && u < (int32_t) use.layer.size());
        GGML_ASSERT(use.committed[u]);

        join_slot(slot);
        if (slot_layer[slot] != use.layer[u]) {
            prefetch_layer(use.layer[u]);
            fill_layer(use.layer[u], slot);
        }
        start_window(use, u);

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

ggml_tensor * llama_stream_cache::begin_use(llama_stream_use & use, const ggml_tensor * w, int32_t & use_idx) const {
    return pimpl->begin_use(use, w, use_idx);
}

ggml_backend_t llama_stream_cache::backend() const {
    return pimpl->enabled() ? pimpl->backend : nullptr;
}

void llama_stream_cache::commit_use(const llm_graph_context & g, llama_stream_use & use, int32_t use_idx) const {
    pimpl->commit_use(g, use, use_idx);
}

bool llama_stream_cache::copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, llama_stream_use & use) {
    return pimpl->copy(backend, src, dst, use);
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
