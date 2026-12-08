#include "llama-moe-cache.h"

#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-model.h"

#include "ggml-cpp.h"
#include "ggml-cpu.h"
#include "ggml-impl.h"
#include "ggml-quants.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

// legacy per-group expert cache; no longer constructed, the stream ring replaces it
namespace {

// ClassLRU: one LRU list per frequency class, over the experts of a group of layers
// slot_map[il][e] is the slot of expert e of layer il, n_slots or later if not cached, the host slot map tensor
// CRF (combined recency and frequency) = uses of an expert, decayed with a half-life of N tokens, retained across evictions
// class = floor(log2(CRF)), at most n_class - 1; each slot is in the LRU list of the class, as of its last use
// victim: an empty slot, or the least recently used slot of each list not in the current plan() with the max age/2^class
struct moe_cache_lru {
    static constexpr int   n_class  = 8; // floor(log2(1/(1 - 2^(-1/crf_half_life)))) = 7, class of CRF_max for half-life of 128
    static constexpr float crf_half_life = 128.0f; // tokens

    int32_t n_expert = 0;
    int32_t n_slots  = 0;
    int32_t empty    = 0; // slot of the experts that are not cached

    // [n_layer] data of the slot maps, the experts at slot n_slots or later are not cached
    // the experts computed on the CPU read zero slots after the cached ones on the device
    std::vector<int32_t *> slot_map;
    std::vector<int32_t>   key_of;   // [n_slots] key of the expert in the slot, -1 if empty

    // one LRU list per class, the head is the least recently used end
    std::vector<int32_t> prev;    // [n_slots] -1 at the ends
    std::vector<int32_t> next;    // [n_slots]
    int32_t head[n_class];
    int32_t tail[n_class];
    std::vector<int8_t>  list_of; // [n_slots] class list of the slot
    int32_t n_filled = 0;         // slots that hold an expert

    std::vector<float>   crf;      // [n_layer*n_expert]
    std::vector<int64_t> last_use; // [n_layer*n_expert] layer clock at the last use, -1 if not used
    std::vector<int64_t> clock;    // [n_layer] tokens seen by the layer (as added by plan() for each ubatch)

    std::vector<uint32_t> seen; // [n_expert] seen[e] == seen_gen if expert e is selected by the current plan()
    uint32_t seen_gen = 0;
    std::vector<int32_t> uniq;  // the distinct selected experts
    std::vector<int32_t> misses;
    std::vector<uint64_t> token_zero; // [n_tokens] zero slots used by each token

    void init(int32_t n_layer, int32_t n_expert, int32_t n_slots) {
        GGML_ASSERT(n_class == (int) std::log2(1.0f/(1.0f - std::exp2(-1.0f/crf_half_life))) + 1);
        this->n_expert = n_expert;
        this->n_slots  = n_slots;
        this->empty    = n_slots;
        slot_map.assign(n_layer, nullptr);
        key_of.assign(n_slots, -1);
        prev.resize(n_slots);
        next.resize(n_slots);
        for (int32_t s = 0; s < n_slots; ++s) {
            prev[s] = s - 1;
            next[s] = s + 1 < n_slots ? s + 1 : -1;
        }
        for (int c = 0; c < n_class; ++c) {
            head[c] = -1;
            tail[c] = -1;
        }
        head[0] = 0;
        tail[0] = n_slots - 1;
        list_of.assign(n_slots, 0);
        crf.assign((size_t) n_layer*n_expert, 0.0f);
        last_use.assign((size_t) n_layer*n_expert, -1);
        clock.assign(n_layer, 0);
        seen.assign(n_expert, 0);
    }

    // move slot s to the most recently used end of list c
    void move(int32_t s, int c) {
        const int from = list_of[s];
        if (from == c && s == tail[from]) {
            return;
        }
        if (prev[s] >= 0) {
            next[prev[s]] = next[s];
        } else {
            head[from] = next[s];
        }
        if (next[s] >= 0) {
            prev[next[s]] = prev[s];
        } else {
            tail[from] = prev[s];
        }

        prev[s] = tail[c];
        next[s] = -1;
        if (tail[c] >= 0) {
            next[tail[c]] = s;
        } else {
            head[c] = s;
        }
        tail[c] = s;
        list_of[s] = c;
    }

    // key = index of an expert of a layer in crf and last_use
    int32_t make_key(int32_t il, int32_t e) const { return il*n_expert + e; }
    int32_t key_layer (int32_t key) const { return key / n_expert; }
    int32_t key_expert(int32_t key) const { return key % n_expert; }

    // for a key after use(): its CRF is >= 1, so log2 is >= 0 and the cast is the floor
    int class_of(int32_t key) const {
        return std::min(n_class - 1, (int) std::log2(crf[key]));
    }

    // the CRF of a key, decayed by the time since its last use
    float decayed_crf(int32_t il, int32_t key) const {
        return crf[key]*std::exp2(-(clock[il] - last_use[key])/crf_half_life);
    }

    // an unused key gets 1 because crf[key] is 0 prior to first use
    void use(int32_t il, int32_t key) {
        crf[key]      = decayed_crf(il, key) + 1.0f;
        last_use[key] = clock[il];
    }

    // the experts selected by this plan() must not be evicted, nor the slots this plan() filled already
    bool is_selected(int32_t il, int32_t key) const {
        if (key < 0) {
            return false; // unused slot
        }
        if (key_layer(key) != il) {
            return false; // seen is per expert index, an expert of another layer can have the same index
        }
        return seen[key_expert(key)] == seen_gen;
    }

    // the least recently used slot of list c that this plan() does not select, -1 if none
    int32_t candidate(int c, int32_t il) const {
        for (int32_t s = head[c]; s >= 0; s = next[s]) {
            if (!is_selected(il, key_of[s])) {
                return s;
            }
        }
        return -1;
    }

    int32_t victim(int32_t il) const {
        int32_t res = -1;
        double res_score = -1.0;
        for (int c = 0; c < n_class; ++c) {
            const int32_t s = candidate(c, il);
            if (s < 0) {
                continue;
            }
            const int32_t key = key_of[s];
            if (key < 0) {
                return s; // unused slot
            }
            const int64_t age   = clock[key_layer(key)] - last_use[key];
            const double  score = std::ldexp((double) age, -c); // age/2^class
            if (score > res_score) {
                res       = s;
                res_score = score;
            }
        }
        if (res < 0) {
            GGML_ABORT("no MoE cache victim");
        }
        return res;
    }

    struct fill {
        int32_t expert;
        int32_t slot;
    };

    // give a slot to each expert selected by ids (n_tokens tokens) in layer il
    // n_cpu(n) of the n misses are left to the CPU and read a zero slot on the device, they are not cached
    // a zero slot is used at most once per token, a miss that does not get one is cached instead
    // returns false if the ids select more distinct experts than there are slots
    template <typename F>
    bool plan(int32_t il, const int32_t * ids, size_t n_ids, int64_t n_tokens, int32_t n_used, int32_t n_zero, F && n_cpu,
            std::vector<fill> & fills, std::vector<fill> & cpu, size_t & n_hit) {
        fills.clear();
        cpu.clear();
        n_hit = 0;

        if (++seen_gen == 0) {
            std::fill(seen.begin(), seen.end(), 0);
            seen_gen = 1;
        }
        uniq.clear();
        for (size_t i = 0; i < n_ids; ++i) {
            GGML_ASSERT(ids[i] >= 0 && ids[i] < n_expert);
            if (seen[ids[i]] != seen_gen) {
                seen[ids[i]] = seen_gen;
                uniq.push_back(ids[i]);
            }
        }
        if (uniq.size() > (size_t) n_slots) {
            return false;
        }

        int32_t * slots = slot_map[il];

        // update the CRF of all selected experts and promote hits before choosing victims for misses
        misses.clear();
        for (int32_t e : uniq) {
            const int32_t key = make_key(il, e);
            use(il, key);
            if (slots[e] < n_slots) {
                move(slots[e], class_of(key));
                n_hit++;
            } else {
                misses.push_back(e);
            }
        }

        // the misses with the lowest CRF are left to the CPU, a miss that keeps being used gains CRF and enters the cache
        // all misses are used at the same clock, so their CRF compare without decay
        const size_t n_c = std::min(n_cpu(misses.size()), misses.size());
        if (n_c > 0) {
            std::sort(misses.begin(), misses.end(), [&](int32_t a, int32_t b) {
                const float crf_a = crf[make_key(il, a)];
                const float crf_b = crf[make_key(il, b)];
                return crf_a != crf_b ? crf_a < crf_b : a < b;
            });
            GGML_ASSERT((size_t) n_tokens*n_used == n_ids);
            token_zero.assign(n_tokens, 0);
            size_t n_keep = n_c;
            for (size_t i = 0; i < n_keep; ) {
                const int32_t e = misses[i];
                uint64_t used = 0;
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == e) {
                            used |= token_zero[it];
                        }
                    }
                }
                int32_t z = 0;
                while (z < 64 && (used >> z & 1)) {
                    z++;
                }
                if (z >= n_zero) {
                    std::swap(misses[i], misses[--n_keep]);
                    continue;
                }
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == e) {
                            token_zero[it] |= 1ull << z;
                        }
                    }
                }
                slots[e] = n_slots + z;
                cpu.push_back({ e, n_slots + z });
                i++;
            }
            misses.erase(misses.begin(), misses.begin() + n_keep);
        }

        // fill the misses in expert order: victim() takes unused slots, and slots filled by one plan(), in list order,
        // so consecutive experts often get consecutive slots and one upload
        std::sort(misses.begin(), misses.end());
        for (int32_t e : misses) {
            const int32_t s = victim(il);
            if (key_of[s] >= 0) {
                slot_map[key_layer(key_of[s])][key_expert(key_of[s])] = empty;
            } else {
                n_filled++;
            }
            const int32_t key = make_key(il, e);
            key_of[s] = key;
            slots[e]  = s;
            move(s, class_of(key));
            fills.push_back({ e, s });
        }
        clock[il] += n_tokens;
        return true;
    }
};

// gate, up, down or gate_up, down
static std::vector<ggml_tensor *> llama_moe_cache_layer_experts(const llama_layer & layer) {
    std::vector<ggml_tensor *> res;
    for (ggml_tensor * t : { layer.ffn_gate_up_exps, layer.ffn_gate_exps, layer.ffn_up_exps, layer.ffn_down_exps }) {
        if (t != nullptr) {
            res.push_back(t);
        }
    }
    return res;
}

static bool llama_moe_cache_same_layout(const std::vector<ggml_tensor *> & a, const std::vector<ggml_tensor *> & b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i]->type != b[i]->type || !ggml_are_same_shape(a[i], b[i]) || a[i]->nb[2] != b[i]->nb[2]) {
            return false;
        }
    }
    return true;
}

// the CPU backend has a SIMD quantize, the reference one in ggml-quants is about 10x slower
// the backend is a plugin, so it is resolved through its proc address
static ggml_from_float_t llama_moe_cache_q8_from_float() {
    static ggml_from_float_t fn = [] {
        ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        if (cpu_dev == nullptr) {
            return (ggml_from_float_t) nullptr;
        }
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(cpu_dev);
        using get_traits_t = const struct ggml_type_traits_cpu * (*)(enum ggml_type);
        auto get_traits = (get_traits_t) ggml_backend_reg_get_proc_address(reg, "ggml_get_type_traits_cpu");
        if (get_traits == nullptr) {
            return (ggml_from_float_t) nullptr;
        }
        const struct ggml_type_traits_cpu * tc = get_traits(GGML_TYPE_Q8_0);
        return tc != nullptr ? tc->from_float : (ggml_from_float_t) nullptr;
    }();
    return fn;
}

// Q2_0 stores (q - 1) * d with q in [0, 3]; Q8_0 needs the max abs per 32-value block.
// The scale cancels in q8 = round(x / (amax/127)), so the values come from an integer table.
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
#define LLAMA_Q2_0_AVX2 1
__attribute__((target("avx2")))
static void quantize_row_q8_0_from_q2_0_avx2(const block_q2_0 * src, block_q8_0 * dst, int64_t k) {
    GGML_ASSERT(k % QK2_0 == 0);

    // expand 8 packed bytes into 32 bytes of 0..3, four values per input byte
    static const std::array<uint32_t, 256> expand = [] {
        std::array<uint32_t, 256> t{};
        for (int b = 0; b < 256; ++b) {
            t[b] = (uint32_t) (b & 3) |
                   ((uint32_t) ((b >> 2) & 3) << 8) |
                   ((uint32_t) ((b >> 4) & 3) << 16) |
                   ((uint32_t) ((b >> 6) & 3) << 24);
        }
        return t;
    }();

    const __m256i abs_lut = _mm256_setr_epi8(
        1, 0, 1, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        1, 0, 1, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    const __m256i lut1 = _mm256_broadcastsi128_si256(
        _mm_setr_epi8(-127, 0, 127, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0));
    const __m256i lut2 = _mm256_broadcastsi128_si256(
        _mm_setr_epi8(-64, 0, 64, 127, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0));

    const int64_t nb = k / QK2_0;
    for (int64_t b = 0; b < nb; ++b) {
        const float d = GGML_FP16_TO_FP32(src[b].d);
        for (int h = 0; h < 2; ++h) {
            const uint8_t * qs = src[b].qs + h*(QK2_0/2/4);
            uint32_t e[8];
            for (int i = 0; i < 8; ++i) {
                e[i] = expand[qs[i]];
            }
            const __m256i qv = _mm256_loadu_si256((const __m256i *) e);
            const __m256i aq = _mm256_shuffle_epi8(abs_lut, qv);

            __m128i m = _mm_max_epu8(_mm256_castsi256_si128(aq), _mm256_extracti128_si256(aq, 1));
            m = _mm_max_epu8(m, _mm_srli_si128(m, 8));
            m = _mm_max_epu8(m, _mm_srli_si128(m, 4));
            m = _mm_max_epu8(m, _mm_srli_si128(m, 2));
            m = _mm_max_epu8(m, _mm_srli_si128(m, 1));
            const int max_abs = _mm_cvtsi128_si32(m) & 0xFF;

            block_q8_0 & out = dst[b*2 + h];
            out.d = GGML_FP32_TO_FP16(max_abs ? max_abs*d/127.0f : 0.0f);

            const __m256i q8 = max_abs == 2 ? _mm256_shuffle_epi8(lut2, qv) :
                               max_abs == 1 ? _mm256_shuffle_epi8(lut1, qv) :
                                              _mm256_setzero_si256();
            _mm256_storeu_si256((__m256i *) out.qs, q8);
        }
    }
}
#else
#define LLAMA_Q2_0_AVX2 0
#endif

static void quantize_row_q8_0_from_q2_0(const block_q2_0 * src, block_q8_0 * dst, int64_t k) {
#if LLAMA_Q2_0_AVX2
    static const bool has_avx2 = ggml_cpu_has_avx2();
    if (has_avx2) {
        quantize_row_q8_0_from_q2_0_avx2(src, dst, k);
        return;
    }
#endif
    GGML_ASSERT(k % QK2_0 == 0);
    const int64_t nb = k / QK2_0;
    for (int64_t b = 0; b < nb; ++b) {
        const float d = GGML_FP16_TO_FP32(src[b].d);
        for (int h = 0; h < 2; ++h) {
            const uint8_t * qs = src[b].qs + h*(QK2_0/2/4);
            int max_abs = 0;
            for (int j = 0; j < QK8_0; ++j) {
                const int q = (qs[j >> 2] >> ((j & 3) << 1)) & 3;
                max_abs = std::max(max_abs, q > 1 ? q - 1 : 1 - q);
            }
            block_q8_0 & out = dst[b*2 + h];
            out.d = GGML_FP32_TO_FP16(max_abs ? max_abs*d/127.0f : 0.0f);
            for (int j = 0; j < QK8_0; ++j) {
                const int q = (qs[j >> 2] >> ((j & 3) << 1)) & 3;
                int q8 = 0;
                if (max_abs == 2) {
                    static const int8_t tab[4] = { -64, 0, 64, 127 };
                    q8 = tab[q];
                } else if (max_abs == 1) {
                    static const int8_t tab[4] = { -127, 0, 127, 0 };
                    q8 = tab[q];
                }
                out.qs[j] = (int8_t) q8;
            }
        }
    }
}

// dequantize an expert tensor to Q8_0, or straight to F32, multithreaded over rows
// the GPU dequant Q8_0 -> F32 is a plain conversion, F32 needs no dequant at all
static void condition_rows(const ggml_tensor * w, char * dst, int n_threads, bool to_f32, int32_t n_experts) {
    const ggml_type_traits * tt    = ggml_get_type_traits(w->type);
    const ggml_type_traits * tt_q8 = ggml_get_type_traits(GGML_TYPE_Q8_0);
    const ggml_from_float_t q8_from_float = to_f32 ? nullptr : llama_moe_cache_q8_from_float();
    GGML_ASSERT(tt->to_float != nullptr && (to_f32 || q8_from_float != nullptr || tt_q8->from_float_ref != nullptr));

    const int64_t ne0 = w->ne[0];
    const int64_t ne1 = w->ne[1];
    const size_t  row = to_f32 ? (size_t) ne0*sizeof(float)
                               : (size_t) ne0/ggml_blck_size(GGML_TYPE_Q8_0)*ggml_type_size(GGML_TYPE_Q8_0);

    auto work = [&](int tid) {
        std::vector<float> f32(ne0);
        for (int64_t e = 0; e < n_experts; ++e) {
            const char * src = (const char *) w->data + e*w->nb[2];
            char *       d   = dst + e*ne1*row;
            for (int64_t r = tid; r < ne1; r += n_threads) {
                if (to_f32) {
                    tt->to_float(src + r*w->nb[1], (float *) (d + r*row), ne0);
                } else if (w->type == GGML_TYPE_Q2_0) {
                    quantize_row_q8_0_from_q2_0((const block_q2_0 *) (src + r*w->nb[1]),
                            (block_q8_0 *) (d + r*row), ne0);
                } else {
                    tt->to_float(src + r*w->nb[1], f32.data(), ne0);
                    if (q8_from_float != nullptr) {
                        q8_from_float(f32.data(), d + r*row, ne0);
                    } else {
                        tt_q8->from_float_ref(f32.data(), d + r*row, ne0);
                    }
                }
            }
        }
    };

    std::vector<std::thread> th;
    for (int t = 1; t < n_threads; ++t) {
        th.emplace_back(work, t);
    }
    work(0);
    for (auto & x : th) {
        x.join();
    }
}

// the CPU part of a hybrid prefill must stay on the CPU, or the scheduler would offload the host experts
static void force_backend(ggml_backend_sched_t sched, ggml_backend_t backend, ggml_tensor * t,
        const std::unordered_set<const ggml_tensor *> & keep,
        std::unordered_set<const ggml_tensor *> & seen) {
    if (t == nullptr || keep.count(t) != 0 || !seen.insert(t).second) {
        return;
    }
    if (t->op != GGML_OP_NONE && backend != nullptr) {
        ggml_backend_sched_set_tensor_backend(sched, t, backend);
    }
    if (t->view_src != nullptr) {
        force_backend(sched, backend, t->view_src, keep, seen);
    }
    for (int i = 0; i < GGML_MAX_SRC; ++i) {
        force_backend(sched, backend, t->src[i], keep, seen);
    }
}

static void collect_tensor_nodes(const ggml_tensor * t, std::unordered_set<const ggml_tensor *> & out) {
    if (t == nullptr || !out.insert(t).second) {
        return;
    }
    if (t->view_src != nullptr) {
        collect_tensor_nodes(t->view_src, out);
    }
    for (int i = 0; i < GGML_MAX_SRC; ++i) {
        collect_tensor_nodes(t->src[i], out);
    }
}

static bool is_cpu_buffer(const ggml_tensor * t) {
    return t->buffer != nullptr && ggml_backend_buffer_get_type(t->buffer) == ggml_backend_cpu_buffer_type();
}

static void madvise_range(const void * ptr, size_t size, int advice) {
#if defined(__linux__)
    if (size == 0) {
        return;
    }
    const long page = sysconf(_SC_PAGESIZE);
    if (page <= 0) {
        return;
    }
    const uintptr_t mask = (uintptr_t) page - 1;
    const uintptr_t first = (uintptr_t) ptr & ~mask;
    const uintptr_t last  = ((uintptr_t) ptr + size + mask) & ~mask;
    if (last > first) {
        madvise((void *) first, last - first, advice);
    }
#else
    GGML_UNUSED(ptr);
    GGML_UNUSED(size);
    GGML_UNUSED(advice);
#endif
}

static void prefetch_tensor(const ggml_tensor * t) {
#if defined(__linux__)
    madvise_range(t->data, ggml_nbytes(t), MADV_WILLNEED);
#else
    GGML_UNUSED(t);
#endif
}

static void evict_tensor(const ggml_tensor * t, int32_t e0, int32_t e1) {
#if defined(__linux__)
    for (int32_t e = e0; e < e1; ++e) {
        madvise_range((const char *) t->data + (size_t) e*t->nb[2], t->nb[2], MADV_DONTNEED);
    }
#else
    GGML_UNUSED(t);
    GGML_UNUSED(e0);
    GGML_UNUSED(e1);
#endif
}

// copy the cached experts of all tensors, one task per expert
static void copy_rows_parallel(const std::vector<ggml_tensor *> & experts, const std::vector<char *> & dsts,
        int32_t n_cached, int n_threads) {
    if (experts.empty() || n_cached <= 0) {
        return;
    }
    const size_t total = experts.size()*(size_t) n_cached;
    const int    nth   = std::min<int>(n_threads, (int) total);
    std::atomic<size_t> next{0};
    auto work = [&]() {
        for (;;) {
            const size_t i = next.fetch_add(1, std::memory_order_relaxed);
            if (i >= total) {
                break;
            }
            const size_t ip = i/(size_t) n_cached;
            const int32_t e = (int32_t) (i%(size_t) n_cached);
            const ggml_tensor * w = experts[ip];
            const size_t n = w->nb[2];
            memcpy(dsts[ip] + (size_t) e*n, (const char *) w->data + (size_t) e*n, n);
        }
    };
    std::vector<std::thread> th;
    for (int t = 1; t < nth; ++t) {
        th.emplace_back(work);
    }
    work();
    for (auto & x : th) {
        x.join();
    }
}

static bool llama_moe_cache_is_host_weight(const ggml_tensor * t) {
    return t->buffer != nullptr &&
        ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
        ggml_backend_buffer_is_host(t->buffer);
}

}

struct llama_moe_cache::impl {
    // a GPU with its own budget and banks, it caches the layers assigned to it
    struct device {
        ggml_backend_t backend;
        ggml_backend_buffer_type_t buft;
        ggml_backend_buffer_type_t buft_bank = nullptr; // CPU writable bank, if the backend has one
        bool bank_cpu = false;
        size_t host_bytes = 0; // host experts of the layers it caches
        double split = 0.0;    // share of the budget

        // banks and their views
        ggml_context_ptr ctx;
        ggml_backend_buffer_ptr buf;
        size_t buf_size = 0;
    };

    // layers of the same device with the same expert tensor layout share the banks and the LRU of a group
    struct group {
        int32_t id;                       // device
        std::vector<ggml_tensor *> ref;   // expert tensors of the first layer
        std::vector<int32_t> layers;
        std::vector<ggml_tensor *> banks; // device storage of all slots, one per expert tensor
        size_t host_bytes = 0;
        int32_t n_slots = 0;
        int32_t n_ring = 1;               // bank layers for the direct ring, 1 if not buffered
        moe_cache_lru lru;
    };

    struct layer {
        int32_t ig = -1;                    // -1 if the layer is not cached
        ggml_tensor * slot_map = nullptr;   // I32 [1, n_expert] in host memory
        ggml_tensor * slot_map_cpu = nullptr; // looked up in place of slot_map by the graphs with a CPU part, if cpu_share > 0, its data is not used
        ggml_tensor * cpu_map  = nullptr;   // I32 [1, n_expert] in host memory, if cpu_share > 0
        ggml_tensor * slot_map_prefill = nullptr; // I32 [1, n_expert] identity map, e -> e, for large batches
        std::vector<int32_t> cpu_experts;   // experts set in cpu_map
        uint32_t cpu_acc = 0;               // fraction of a miss carried over to the next plan, in 1/65536
        std::vector<ggml_tensor *> experts; // host expert tensors, in the order of the banks
    };

    struct binding {
        int32_t il;
        int32_t ip;           // index of the bank
        ggml_tensor * cached; // view of the bank used in place of the host experts
    };

    struct stats {
        size_t hits   = 0;
        size_t misses = 0;
        size_t cpu    = 0; // misses computed on the CPU
        size_t bytes  = 0;
    };

    // a prefill batch uses the prefill path for any size above decode, otherwise the cache bypasses it
    int64_t max_batch = 32;
    static constexpr int     n_threads = 8; // threads for the CPU conditioning of a layer

    // the prefill banks hold Q8_0 so the CPU can condition once and the GPU skips the expensive dequant
    ggml_type bank_type(const ggml_tensor * t) const {
        if (prefill_f32) return GGML_TYPE_F32;
        if (prefill_q8)  return GGML_TYPE_Q8_0;
        return t->type;
    }
    size_t bank_stride(const ggml_tensor * t) const {
        if (prefill_f32) {
            return (size_t) t->ne[0]*t->ne[1]*sizeof(float);
        }
        if (!prefill_q8) {
            return t->nb[2];
        }
        const size_t nb1 = (size_t) t->ne[0]/ggml_blck_size(GGML_TYPE_Q8_0)*ggml_type_size(GGML_TYPE_Q8_0);
        return (size_t) t->ne[1]*nb1;
    }

    int32_t n_expert_used;

    stats stats_small; // up to 8 tokens per ubatch
    stats stats_large;
    stats stats_copy;  // experts copied from the cache for large batches
    stats stats_prefill; // whole layer uploads for large batches
    mutable std::atomic<int64_t> t_read_us{0};
    mutable std::atomic<int64_t> t_cond_us{0};
    mutable std::atomic<int64_t> t_up_us{0};
    mutable std::atomic<int64_t> t_join_us{0};

    // per-layer prefill timing, in microseconds
    mutable std::vector<int64_t> t_read_layer;
    mutable std::vector<int64_t> t_cond_layer;
    mutable std::vector<int64_t> t_up_layer;
    mutable std::vector<int64_t> t_wait_layer;

    // LLAMA_MOE_CACHE_PREFILL: serve large batches from the banks with an identity slot map and a whole layer upload
    // the layer is conditioned to Q8_0 on the CPU by default: 1 byte per weight, the GPU dequant is a plain conversion
    // LLAMA_MOE_CACHE_PREFILL_RAW: copy the host bytes unchanged
    // LLAMA_MOE_CACHE_PREFILL_F32: condition to F32, the GPU needs no dequant, but 4x the bytes
    bool prefill     = false;
    bool prefill_q8  = false;
    bool prefill_f32 = false;
    bool use_mmap    = false;

    // prefill prefetch: layers ahead of the GPU, one thread per layer in flight
    int32_t                        prefetch_depth = 2; // LLAMA_MOE_CACHE_PREFETCH_DEPTH
    std::map<int32_t, std::thread> pf_threads;
    std::vector<bool>              pf_prefetched;
    std::vector<std::vector<char>> pf_bufs;

    // LLAMA_MOE_CACHE_TIMING: time spent in copy(), to find the bottleneck
    bool    timing = false;
    mutable FILE * timing_csv = nullptr; // LLAMA_MOE_CACHE_TIMING_CSV
    int64_t t_sync_us   = 0;
    int64_t t_plan_us   = 0;
    int64_t t_upload_us = 0;

    std::vector<device> devices;
    std::vector<group> groups;
    std::vector<layer> layers;
    ggml_backend_t backend_cpu = nullptr; // the CPU part of a partial prefill runs here
    std::unordered_map<const ggml_tensor *, binding> bindings; // host experts -> cached experts
    std::unordered_map<const ggml_tensor *, std::pair<int32_t, bool>> layer_of; // slot map -> layer, and if the graph that looks it up has a CPU part
    std::unordered_map<const ggml_tensor *, int32_t> prefill_of; // identity slot map -> layer
    std::unordered_map<const ggml_tensor *, int32_t> tensor_refs; // host expert -> number of layers that use it

    std::vector<int32_t> ids;
    std::vector<moe_cache_lru::fill> fills;
    std::vector<moe_cache_lru::fill> cpu;

    float    cpu_share = 0.0f;
    uint32_t cpu_share_q = 0; // cpu_share in 1/65536, integer so that a simulator can reproduce the rounding
    int32_t  n_zero    = 0; // zero slots per group

    // LLAMA_MOE_CACHE_TRACE: the selected experts of each slot lookup, for a simulator of the cache
    FILE * trace = nullptr;

    // slot maps in host memory
    ggml_context_ptr ctx_host;
    ggml_backend_buffer_ptr buf_host;
    size_t buf_host_size = 0;

    // views used by copy_experts
    ggml_context_ptr ctx_views;

    impl(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share) :
            n_expert_used(model.hparams.n_expert_used_max()), layers(model.layers.size()), cpu_share(std::clamp(cpu_share, 0.0f, 1.0f)) {
        timing     = getenv("LLAMA_MOE_CACHE_TIMING") != nullptr;
        // the prefill bank is the default; LLAMA_MOE_CACHE_PREFILL=0 keeps the paged path only
        const auto env_flag = [](const char * name, bool def) {
            const char * v = getenv(name);
            if (v == nullptr) {
                return def;
            }
            return !(v[0] == '0' && v[1] == '\0');
        };
        prefill    = env_flag("LLAMA_MOE_CACHE_PREFILL", true);
        max_batch  = prefill ? 1 : 32;
        // raw host bytes are the default; LLAMA_MOE_CACHE_PREFILL_RAW=0 selects Q8_0
        const bool prefill_raw = prefill && env_flag("LLAMA_MOE_CACHE_PREFILL_RAW", true);
        prefill_f32 = prefill && !prefill_raw && env_flag("LLAMA_MOE_CACHE_PREFILL_F32", false);
        prefill_q8  = prefill && !prefill_raw && !prefill_f32;
        use_mmap    = model.has_mmap();

        if (const char * depth = getenv("LLAMA_MOE_CACHE_PREFETCH_DEPTH"); depth != nullptr) {
            prefetch_depth = std::max(1, atoi(depth));
        }
        pf_prefetched.assign(model.layers.size(), false);
        pf_bufs.resize(prefetch_depth + 1);

        t_read_layer.assign(model.layers.size(), 0);
        t_cond_layer.assign(model.layers.size(), 0);
        t_up_layer.assign(model.layers.size(), 0);
        t_wait_layer.assign(model.layers.size(), 0);
        if (const char * path = getenv("LLAMA_MOE_CACHE_TIMING_CSV"); path != nullptr && *path != '\0') {
            timing_csv = fopen(path, "wb");
            if (timing_csv == nullptr) {
                LLAMA_LOG_WARN("%s: failed to open %s\n", __func__, path);
            } else {
                timing = true;
            }
        }

        for (ggml_backend_t backend : backends) {
            if (ggml_backend_dev_type(ggml_backend_get_device(backend)) == GGML_BACKEND_DEVICE_TYPE_CPU) {
                backend_cpu = backend;
                break;
            }
        }

        for (size_t i = 0; i < backends.size(); ++i) {
            const auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backends[i]));
            if (dev_type == GGML_BACKEND_DEVICE_TYPE_GPU || dev_type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                auto & d = devices.emplace_back();
                d.backend   = backends[i];
                d.buft      = bufts[i];
                d.buft_bank = bufts[i];
                if (prefill && getenv("LLAMA_MOE_CACHE_NO_SHARED") == nullptr) {
                    // a CPU writable bank lets the prefetch write the weights in place, no staging or copy
                    using shared_buft_t = ggml_backend_buffer_type_t (*)(ggml_backend_dev_t);
                    ggml_backend_dev_t dev = ggml_backend_get_device(backends[i]);
                    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
                    auto fn = (shared_buft_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_sycl_shared_buffer_type");
                    ggml_backend_buffer_type_t b = fn ? fn(dev) : nullptr;
                    if (b != nullptr) {
                        d.buft_bank = b;
                        d.bank_cpu  = true;
                    }
                }
            }
        }
        if (devices.empty()) {
            throw std::runtime_error("MoE cache requires a GPU backend");
        }
        if (model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
            throw std::runtime_error("MoE cache does not support tensor parallelism");
        }
        if (model.hparams.n_expert == 0 || n_expert_used == 0) {
            throw std::runtime_error("MoE cache requires a MoE model");
        }

        // only cache layers that keep all of their experts in host memory, on the device the layer is assigned to
        for (size_t il = 0; il < model.layers.size(); ++il) {
            auto experts = llama_moe_cache_layer_experts(model.layers[il]);
            if (experts.empty() || !std::all_of(experts.begin(), experts.end(), llama_moe_cache_is_host_weight)) {
                continue;
            }
            const auto it_dev = std::find_if(devices.begin(), devices.end(), [&](const device & d) { return ggml_backend_get_device(d.backend) == model.dev_layer(il); });
            if (it_dev == devices.end()) {
                continue;
            }
            const int32_t id = (int32_t) (it_dev - devices.begin());
            auto it = std::find_if(groups.begin(), groups.end(), [&](const group & g) { return g.id == id && llama_moe_cache_same_layout(g.ref, experts); });
            if (it == groups.end()) {
                groups.emplace_back();
                it = groups.end() - 1;
                it->id  = id;
                it->ref = experts;
            }
            it->layers.push_back(il);
            for (const ggml_tensor * t : experts) {
                it->host_bytes         += ggml_nbytes(t);
                devices[id].host_bytes += ggml_nbytes(t);
                tensor_refs[t]++;
            }
        }
        if (groups.empty()) {
            LLAMA_LOG_INFO("%s: no layer has all of its experts in host memory, MoE cache is disabled\n", __func__);
            return;
        }

        // with misses on the CPU, the n_zero slots after the cached ones stay zero: the device computes these misses as zero
        // one extra slot at the end, CUDA MMQ can read past the last expert
        // partial prefill keeps one zero slot for the experts that the CPU computes
        n_zero = prefill ? 1 : (cpu_share > 0.0f ? std::min<int32_t>(n_expert_used, 64) : 0);
        auto alloc_size = [&](const group & g, int32_t n_slots) {
            const size_t alignment = ggml_backend_buft_get_alignment(devices[g.id].buft_bank);
            size_t res = 0;
            for (const ggml_tensor * t : g.ref) {
                res += GGML_PAD(bank_stride(t)*(n_slots + n_zero + 1), alignment);
            }
            return res;
        };

        // the budget is split among the devices with host experts like the layers, by the tensor split or by default by free memory
        const float * tensor_split = model.tensor_split();
        const bool split_by_free = tensor_split == nullptr ||
            std::all_of(tensor_split, tensor_split + model.n_devices(), [](float x) { return x == 0.0f; });
        double split_sum = 0.0;
        for (device & d : devices) {
            if (d.host_bytes == 0) {
                continue;
            }
            ggml_backend_dev_t dev = ggml_backend_get_device(d.backend);
            if (split_by_free) {
                size_t free;
                size_t total;
                ggml_backend_dev_memory(dev, &free, &total);
                d.split = (double) free;
            } else {
                const auto it = std::find_if(model.devices.begin(), model.devices.end(), [&](const llama_device & ld) { return ld.dev == dev; });
                GGML_ASSERT(it != model.devices.end());
                d.split = (double) tensor_split[it - model.devices.begin()];
            }
            split_sum += d.split;
        }
        if (split_sum == 0.0) {
            // the devices do not report their free memory
            for (device & d : devices) {
                d.split    = d.host_bytes > 0 ? 1.0 : 0.0;
                split_sum += d.split;
            }
        }

        // within a device the budget is split by the size of the experts, so each group caches the same fraction of its experts
        cpu_share_q = (uint32_t) std::lround(cpu_share*65536.0f);
        if (const char * path = getenv("LLAMA_MOE_CACHE_TRACE"); path != nullptr && *path != '\0') {
            trace = fopen(path, "wb");
            if (trace == nullptr) {
                throw std::runtime_error(std::string("failed to open the MoE cache trace ") + path);
            }
            write_trace_header(split_sum);
        }
        std::vector<size_t> n_tensors(devices.size(), 0);
        size_t n_tensors_host = 0;

        const int32_t min_slots = prefill ? 1 : n_expert_used;
        auto max_slots_of = [&](const group & g) {
            const int32_t n_expert = g.ref[0]->ne[2];
            // prefill needs a few layers so that the CPU can fill one while the GPU reads another
            return prefill ? std::min<int32_t>((prefetch_depth + 1)*n_expert, g.layers.size()*n_expert) : g.layers.size()*n_expert;
        };
        auto grow_slots = [&](group & g, size_t budget) {
            const int32_t max_slots = max_slots_of(g);
            while (g.n_slots < max_slots && alloc_size(g, g.n_slots + 1) <= budget) {
                g.n_slots++;
            }
        };

        // reserve whole layers per group when the budget allows, so every group gets
        // the configured prefetch depth. prefer depth+1 layers (the direct ring writes
        // the bank in place), then fewer layers (the staging ring prefetches into host
        // buffers and uploads one layer at a time)
        const int32_t max_ring_layers = prefetch_depth + 1;
        int32_t ring_layers = 0;
        std::vector<size_t> ring_min(groups.size(), 0);
        size_t ring_need = 0;
        if (prefill) {
            for (int32_t cand = max_ring_layers; cand >= 1 && ring_layers == 0; --cand) {
                size_t need = 0;
                for (const group & g : groups) {
                    need += alloc_size(g, cand * g.ref[0]->ne[2]);
                }
                if (need > size) {
                    continue;
                }
                ring_layers = cand;
                ring_need   = need;
                for (size_t ig = 0; ig < groups.size(); ++ig) {
                    ring_min[ig] = alloc_size(groups[ig], cand * groups[ig].ref[0]->ne[2]);
                }
            }
        }
        const bool ring_fits = prefill && ring_layers > 0;
        if (ring_fits) {
            for (size_t ig = 0; ig < groups.size(); ++ig) {
                groups[ig].n_slots = ring_layers * groups[ig].ref[0]->ne[2];
            }
        }

        // pass 1: give each group its share of the budget
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            const device & d = devices[g.id];
            const size_t budget = ring_fits
                ? ring_min[ig] + (size_t) ((double) (size - ring_need)*d.split/split_sum*g.host_bytes/d.host_bytes)
                : (size_t) ((double) size*d.split/split_sum*g.host_bytes/d.host_bytes);
            grow_slots(g, budget);
            if (g.n_slots < min_slots) {
                g.n_slots = 0;
            }
        }
        // pass 2: a group that cannot hold even one layer never uses its share, give it to the ones that can
        if (prefill && !ring_fits) {
            for (size_t id = 0; id < devices.size(); ++id) {
                size_t host_ok = 0;
                for (const group & g : groups) {
                    if (g.id == (int32_t) id && g.n_slots > 0) {
                        host_ok += g.host_bytes;
                    }
                }
                if (host_ok == 0) {
                    continue;
                }
                for (group & g : groups) {
                    if (g.id != (int32_t) id || g.n_slots == 0) {
                        continue;
                    }
                    const device & d = devices[g.id];
                    grow_slots(g, (size_t) ((double) size*d.split/split_sum*g.host_bytes/host_ok));
                }
            }
        }
        for (group & g : groups) {
            const int32_t n_expert = g.ref[0]->ne[2];
            if (g.n_slots == 0) {
                LLAMA_LOG_WARN("%s: MoE cache budget is too small for %zu layers, they are not cached\n", __func__, g.layers.size());
                continue;
            }
            g.n_ring = prefill ? std::min<int32_t>(prefetch_depth + 1, g.n_slots / n_expert) : 1;
            if (g.n_ring < 1) {
                g.n_ring = 1;
            }
            g.lru.init(model.layers.size(), n_expert, g.n_slots);
            n_tensors[g.id] += g.ref.size()*(1 + g.layers.size());
            n_tensors_host  += g.layers.size()*((n_zero > 0 ? 3 : 1) + (prefill ? 1 : 0)); // slot maps, CPU map and prefill map
        }
        if (n_tensors_host == 0) {
            throw std::runtime_error("MoE cache is too small to hold the experts of one token");
        }

        auto init_ctx = [](size_t n_tensors) {
            ggml_init_params params = {
                /*.mem_size   =*/ n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            ggml_context_ptr res(ggml_init(params));
            if (!res) {
                throw std::runtime_error("failed to create the MoE cache context");
            }
            return res;
        };
        for (size_t id = 0; id < devices.size(); ++id) {
            if (n_tensors[id] > 0) {
                devices[id].ctx = init_ctx(n_tensors[id]);
            }
        }
        ctx_host  = init_ctx(n_tensors_host);
        ctx_views = init_ctx(2);

        ggml_backend_buffer_type_t buft_host = ggml_backend_cpu_buffer_type();
        const size_t alignment_host = ggml_backend_buft_get_alignment(buft_host);

        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            if (g.n_slots == 0) {
                continue;
            }
            ggml_context * ctx = devices[g.id].ctx.get();
            for (const ggml_tensor * t : g.ref) {
                ggml_tensor * bank = ggml_new_tensor_3d(ctx, bank_type(t), t->ne[0], t->ne[1], g.n_slots + n_zero + 1);
                if (!prefill_q8 && !prefill_f32) {
                    GGML_ASSERT(bank->nb[2] == t->nb[2]);
                }
                ggml_format_name(bank, "moe_cache.%zu.%s", ig, t->name);
                g.banks.push_back(bank);
            }
            for (int32_t il : g.layers) {
                layer & l = layers[il];
                l.ig      = (int32_t) ig;
                l.experts = llama_moe_cache_layer_experts(model.layers[il]);
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    ggml_tensor * bank   = g.banks[ip];
                    ggml_tensor * cached = ggml_view_3d(ctx, bank, bank->ne[0], bank->ne[1], g.n_slots + n_zero, bank->nb[1], bank->nb[2], 0);
                    ggml_format_name(cached, "moe_cache.%s", l.experts[ip]->name);
                    bindings[l.experts[ip]] = { il, (int32_t) ip, cached };
                }
                l.slot_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                ggml_format_name(l.slot_map, "moe_cache.slot_map-%d", il);
                layer_of[l.slot_map] = { il, false };
                buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map), alignment_host);
                if (prefill) {
                    l.slot_map_prefill = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.slot_map_prefill, "moe_cache.slot_map_prefill-%d", il);
                    prefill_of[l.slot_map_prefill] = il;
                    buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map_prefill), alignment_host);
                }
                if (n_zero > 0) {
                    l.slot_map_cpu = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.slot_map_cpu, "moe_cache.slot_map_cpu-%d", il);
                    layer_of[l.slot_map_cpu] = { il, true };
                    buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map_cpu), alignment_host);
                    l.cpu_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.cpu_map, "moe_cache.cpu_map-%d", il);
                    buf_host_size += GGML_PAD(ggml_nbytes(l.cpu_map), alignment_host);
                }
            }
            devices[g.id].buf_size += alloc_size(g, g.n_slots);
        }

        // with no_alloc, dummy buffers are attached so the memory use can still be measured, see llama_context::memory_breakdown
        for (device & d : devices) {
            if (!d.ctx) {
                continue;
            }
            d.buf = llama_memory_bufs::alloc_buf(d.ctx.get(), d.buft_bank, no_alloc, "MoE cache");
            if (!no_alloc) {
                ggml_backend_buffer_clear(d.buf.get(), 0);
                d.buf_size = ggml_backend_buffer_get_size(d.buf.get());
            }
        }
        buf_host = llama_memory_bufs::alloc_buf(ctx_host.get(), buft_host, no_alloc, "MoE cache slot maps");
        if (!no_alloc) {
            ggml_backend_buffer_clear(buf_host.get(), 0xff); // the CPU maps are -1
            buf_host_size = ggml_backend_buffer_get_size(buf_host.get());

            for (group & g : groups) {
                for (int32_t il : g.layers) {
                    if (layers[il].slot_map != nullptr) {
                        int32_t * slots = (int32_t *) layers[il].slot_map->data;
                        std::fill(slots, slots + layers[il].slot_map->ne[1], g.lru.empty);
                        g.lru.slot_map[il] = slots;
                    }
                    if (layers[il].slot_map_prefill != nullptr) {
                        int32_t * slots = (int32_t *) layers[il].slot_map_prefill->data;
                        const int32_t n_expert = g.ref[0]->ne[2];
                        const int32_t n_cached = g.n_ring >= 2 ? n_expert : std::min(g.n_slots, n_expert);
                        const int32_t half = g.n_ring >= 2 ? (il % g.n_ring)*n_expert : 0;
                        for (int32_t e = 0; e < n_expert; ++e) {
                            // experts past the bank go to the zero slot, the CPU map computes them
                            slots[e] = e < n_cached ? half + e : half + g.n_slots;
                        }
                    }
                    if (prefill && layers[il].cpu_map != nullptr) {
                        int32_t * cpu_map = (int32_t *) layers[il].cpu_map->data;
                        const int32_t n_expert = g.ref[0]->ne[2];
                        const int32_t n_cached = g.n_ring >= 2 ? n_expert : std::min(g.n_slots, n_expert);
                        for (int32_t e = 0; e < n_expert; ++e) {
                            cpu_map[e] = e < n_cached ? -1 : e;
                        }
                    }
                }
            }
        }

        // as weights, the ops that read the banks run on the device and the slot maps are copied with the copy callback
        for (device & d : devices) {
            if (d.buf) {
                ggml_backend_buffer_set_usage(d.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            }
        }
        ggml_backend_buffer_set_usage(buf_host.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        for (size_t id = 0; id < devices.size(); ++id) {
            const device & d = devices[id];
            if (d.host_bytes == 0) {
                continue;
            }
            LLAMA_LOG_INFO("%s: %10s MoE cache size = %8.2f MiB for %.2f MiB of host experts, %.0f%% of the misses on the CPU\n", __func__,
                ggml_backend_buft_name(d.buft), d.buf_size/1024.0/1024.0, d.host_bytes/1024.0/1024.0, 100.0*cpu_share);
            for (const group & g : groups) {
                if (g.id == (int32_t) id) {
                    LLAMA_LOG_INFO("%s: %2zu layers, %s: %5d slots (%.1f%%, %.1f tokens worth), ring %d %s\n", __func__,
                        g.layers.size(), ggml_type_name(g.ref.back()->type), g.n_slots, 100.0*g.n_slots/(g.layers.size()*g.ref[0]->ne[2]),
                        (double) g.n_slots/(g.layers.size()*n_expert_used), g.n_ring, direct_ring(g) ? "direct" : "staging");
                }
            }
        }
    }

    // the device that caches layer il
    ggml_backend_t backend(int32_t il) const {
        return devices[groups[layers[il].ig].id].backend;
    }

    // trace format, little endian: "MCT1", then u32 n_layer, n_expert_used, n_group
    // per group: u32 device, n_expert, n_layers, the layers (u32), f64 split, split_sum, u64 group host bytes, device host bytes, alignment,
    //            u32 n_tensors, the bytes of one expert of each tensor (u64)
    // then one record per slot lookup: i32 layer, experts per token, n_ids, the ids (i32)
    void write_trace_header(double split_sum) {
        auto u32 = [&](uint32_t v) { fwrite(&v, sizeof(v), 1, trace); };
        auto u64 = [&](uint64_t v) { fwrite(&v, sizeof(v), 1, trace); };
        auto f64 = [&](double   v) { fwrite(&v, sizeof(v), 1, trace); };
        fwrite("MCT1", 1, 4, trace);
        u32(layers.size());
        u32(n_expert_used);
        u32(groups.size());
        for (const group & g : groups) {
            const device & d = devices[g.id];
            u32(g.id);
            u32(g.ref[0]->ne[2]);
            u32(g.layers.size());
            for (int32_t il : g.layers) {
                u32(il);
            }
            f64(d.split);
            f64(split_sum);
            u64(g.host_bytes);
            u64(d.host_bytes);
            u64(ggml_backend_buft_get_alignment(d.buft));
            u32(g.ref.size());
            for (const ggml_tensor * t : g.ref) {
                u64(t->nb[2]);
            }
        }
    }

    void write_trace(int32_t il, int32_t n_used) {
        const int32_t rec[3] = { il, n_used, (int32_t) ids.size() };
        fwrite(rec, sizeof(int32_t), 3, trace);
        fwrite(ids.data(), sizeof(int32_t), ids.size(), trace);
    }

    ~impl() {
        reset_prefetch();
        log_stats();
        if (trace != nullptr) {
            fclose(trace);
        }
    }

    // the slot map of layer il, if its experts can be read from the cache for n_tokens tokens, nullptr otherwise
    // cpu_part: the graph computes the misses in the CPU map of the layer (see get_cpu_map)
    ggml_tensor * get_slot_map(int32_t il, int64_t n_tokens, int64_t n_expert_used, bool cpu_part) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0) {
            return nullptr;
        }
        const layer & l = layers[il];

        // the prefill banks hold Q8_0, the decode path uploads the host type, so it cannot read them
        if (prefill && n_tokens <= max_batch) {
            return nullptr;
        }

        // large batches read the whole layer through the prefill slot map
        // a full bank uses the identity map; a partial bank maps the experts past n_slots to the zero slot
        // and the CPU map computes those experts, so the host never reads the selected experts back
        if (prefill && n_tokens > max_batch && l.slot_map_prefill != nullptr) {
            const int32_t n_slots = groups[l.ig].n_slots;
            if (n_slots >= l.slot_map_prefill->ne[1] || (n_slots > 0 && cpu_part)) {
                return l.slot_map_prefill;
            }
        }

        // large batches use most experts of a layer, so they gain little from the cache and would evict the experts used in generation
        if (n_tokens == 0 || n_tokens > max_batch || std::min(n_tokens*n_expert_used, l.slot_map->ne[1]) > groups[l.ig].n_slots) {
            return nullptr;
        }
        GGML_ASSERT(!cpu_part || l.slot_map_cpu != nullptr);
        return cpu_part ? l.slot_map_cpu : l.slot_map;
    }

    // the experts of layer il computed on the CPU: I32 [1, n_expert] in host memory, e for these experts, -1 for the others
    // nullptr if no misses of layer il are computed on the CPU for ubatches of n_tokens tokens
    ggml_tensor * get_cpu_map(int32_t il, int64_t n_tokens) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].cpu_map == nullptr) {
            return nullptr;
        }
        if (prefill) {
            // a full prefill bank has no CPU misses
            if (groups[layers[il].ig].n_slots >= layers[il].cpu_map->ne[1]) {
                return nullptr;
            }
            // build_experts forces the CPU part to the CPU, so the offload check below does not apply
            return backend_cpu != nullptr ? layers[il].cpu_map : nullptr;
        }
        // the scheduler would run the CPU part on a device that offloads such batches from host weights
        ggml_tensor probe = {};
        probe.op    = GGML_OP_MUL_MAT_ID;
        probe.type  = GGML_TYPE_F32;
        probe.ne[0] = 1;
        probe.ne[1] = n_expert_used;
        probe.ne[2] = n_tokens;
        probe.ne[3] = 1;
        for (const device & d : devices) {
            if (ggml_backend_offload_op(d.backend, &probe)) {
                return nullptr;
            }
        }
        return layers[il].cpu_map;
    }

    ggml_tensor * get_experts(const ggml_tensor * w) const {
        const auto it = bindings.find(w);
        return it != bindings.end() ? it->second.cached : nullptr;
    }

    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
        const auto it = bindings.find(w);
        if (it == bindings.end()) {
            return 0;
        }
        const binding & b = it->second;
        const group & g = groups[layers[b.il].ig];
        if (backend != devices[g.id].backend) {
            return 0;
        }

        // large batches only read the cache, so the experts used in generation stay in it
        const int32_t * slots = g.lru.slot_map[b.il];
        if (slots == nullptr || slots[e] >= g.n_slots) {
            return 0;
        }
        int64_t n = 1;
        while (e + n <= last && slots[e + n] < g.n_slots && slots[e + n] == slots[e] + n) {
            n++;
        }

        ggml_tensor * bank = g.banks[b.ip];
        ggml_reset(ctx_views.get());
        ggml_tensor * src_view = ggml_view_3d(ctx_views.get(), bank, bank->ne[0], bank->ne[1], n, bank->nb[1], bank->nb[2], slots[e]*bank->nb[2]);
        ggml_tensor * dst_view = ggml_view_3d(ctx_views.get(), dst,  dst->ne[0],  dst->ne[1],  n, dst->nb[1],  dst->nb[2],  e*dst->nb[2]);
        ggml_backend_view_init(src_view);
        ggml_backend_view_init(dst_view);
        ggml_backend_tensor_copy_async(backend, backend, src_view, dst_view);

        stats_copy.hits  += n;
        stats_copy.bytes += ggml_nbytes(src_view);

        return n;
    }

    // fill buf with the cached experts of a layer, as Q8_0 if prefill_q8 is set, raw bytes otherwise
    void prepare_layer(int32_t il, const std::vector<ggml_tensor *> & experts, std::vector<char> & buf, int32_t n_cached) const {
        const int64_t t0 = timing ? ggml_time_us() : 0;
        size_t need = 0;
        for (const ggml_tensor * w : experts) {
            need += (size_t) n_cached*bank_stride(w);
        }
        buf.resize(need);
        std::vector<char *> dsts;
        dsts.reserve(experts.size());
        size_t o = 0;
        for (const ggml_tensor * w : experts) {
            dsts.push_back(buf.data() + o);
            o += (size_t) n_cached*bank_stride(w);
        }
        if (prefill_q8 || prefill_f32) {
            for (size_t ip = 0; ip < experts.size(); ++ip) {
                condition_rows(experts[ip], dsts[ip], n_threads, prefill_f32, n_cached);
            }
            if (timing) {
                const int64_t dt = ggml_time_us() - t0;
                t_cond_us += dt;
                t_cond_layer[il] += dt;
            }
        } else {
            copy_rows_parallel(experts, dsts, n_cached, n_threads);
            if (timing) {
                const int64_t dt = ggml_time_us() - t0;
                t_read_us += dt;
                t_read_layer[il] += dt;
            }
        }
    }

    // write the cached experts of a layer into the bank half, the bank must be CPU writable
    void write_layer_direct(int32_t il, const layer & l, int32_t half, int32_t n_cached) const {
        const int64_t t0 = timing ? ggml_time_us() : 0;
        const group & g = groups[l.ig];
        std::vector<char *> dsts;
        dsts.reserve(l.experts.size());
        for (size_t ip = 0; ip < l.experts.size(); ++ip) {
            const ggml_tensor * w = l.experts[ip];
            dsts.push_back((char *) g.banks[ip]->data + (size_t) half * w->ne[2] * bank_stride(w));
        }
        if (prefill_q8 || prefill_f32) {
            for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                condition_rows(l.experts[ip], dsts[ip], n_threads, prefill_f32, n_cached);
            }
            if (timing) {
                const int64_t dt = ggml_time_us() - t0;
                t_cond_us += dt;
                t_cond_layer[il] += dt;
            }
        } else {
            copy_rows_parallel(l.experts, dsts, n_cached, n_threads);
            if (timing) {
                const int64_t dt = ggml_time_us() - t0;
                t_read_us += dt;
                t_read_layer[il] += dt;
            }
        }
    }

    // upload the prepared cached experts into the bank slot
    void upload_layer(int32_t il, ggml_backend_t backend, const layer & l, int32_t ring, int32_t n_cached,
            const std::vector<char> & buf) {
        const int64_t t0 = timing ? ggml_time_us() : 0;
        size_t off = 0;
        for (size_t ip = 0; ip < l.experts.size(); ++ip) {
            const ggml_tensor * w = l.experts[ip];
            ggml_tensor       * bank = groups[l.ig].banks[ip];
            const size_t n = (size_t) n_cached*bank_stride(w);
            ggml_backend_tensor_set_async(backend, bank, buf.data() + off,
                    (size_t) ring * w->ne[2] * bank_stride(w), n);
            stats_prefill.bytes += n;
            off += n;
        }
        if (timing) {
            const int64_t dt = ggml_time_us() - t0;
            t_up_us += dt;
            t_up_layer[il] += dt;
        }
    }

    void prefetch_layer(const layer & l) const {
        if (!use_mmap) {
            return;
        }
        for (const ggml_tensor * w : l.experts) {
            if (is_cpu_buffer(w)) {
                prefetch_tensor(w);
            }
        }
    }

    void evict_layer(const layer & l, int32_t n_cached) const {
        if (!use_mmap) {
            return;
        }
        for (const ggml_tensor * w : l.experts) {
            if (!is_cpu_buffer(w)) {
                continue;
            }
            const auto it = tensor_refs.find(w);
            if (it != tensor_refs.end() && it->second > 1) {
                continue;
            }
            evict_tensor(w, 0, std::min(n_cached, (int32_t) w->ne[2]));
        }
    }

    // the direct ring writes the bank in place, so a prefetched layer must land in a
    // bank slot other than the one being read: it needs depth+1 bank layers. a smaller
    // ring uses the staging buffers, which can prefetch depth layers with one bank
    // layer because only the upload touches the bank
    bool direct_ring(const group & g) const {
        return devices[g.id].bank_cpu && g.n_ring >= prefetch_depth + 1;
    }

    // prepare layer il while the GPU computes an earlier one
    void start_prefetch(int32_t il) {
        if (il < 0 || il >= (int32_t) layers.size() || pf_prefetched[il]) {
            return;
        }
        const layer & l = layers[il];
        if (l.ig < 0 || l.slot_map_prefill == nullptr) {
            return;
        }
        const group & g = groups[l.ig];
        const int32_t n_expert = g.ref[0]->ne[2];
        const bool    direct   = direct_ring(g);
        const int32_t n_cached = g.n_ring >= 2 ? n_expert : std::min(g.n_slots, n_expert);
        prefetch_layer(l);
        if (direct) {
            const int32_t ring = il % g.n_ring;
            pf_threads[il] = std::thread([this, il, ring, n_cached] {
                write_layer_direct(il, layers[il], ring, n_cached);
            });
        } else {
            const size_t slot = (size_t) il % pf_bufs.size();
            pf_threads[il] = std::thread([this, il, n_cached, slot] {
                prepare_layer(il, layers[il].experts, pf_bufs[slot], n_cached);
            });
        }
        pf_prefetched[il] = true;
    }

    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
        const auto itp = prefill_of.find(src);
        if (itp != prefill_of.end()) {
            const int32_t il = itp->second;
            layer & l = layers[il];
            group & g = groups[l.ig];

            GGML_ASSERT(backend == devices[g.id].backend);

            // the prefetch of this layer was started by an earlier one and ran while it computed
            const int64_t t_join0 = timing ? ggml_time_us() : 0;
            auto it_thread = pf_threads.find(il);
            if (it_thread != pf_threads.end()) {
                it_thread->second.join();
                pf_threads.erase(it_thread);
            }
            if (timing) {
                const int64_t dt = ggml_time_us() - t_join0;
                t_join_us += dt;
                t_wait_layer[il] += dt;
            }

            const int32_t n_expert = g.ref[0]->ne[2];
            const int32_t ring     = g.n_ring >= 2 ? il % g.n_ring : 0;
            const bool    direct   = direct_ring(g);
            const int32_t n_cached = g.n_ring >= 2 ? n_expert : std::min(g.n_slots, n_expert);

            if (direct) {
                // the prefetch wrote this slot in place, no copy is needed
                if (!pf_prefetched[il]) {
                    write_layer_direct(il, l, ring, n_cached);
                }
            } else {
                // the buffer holds the cached experts, prepare it here if it was not prefetched
                const size_t slot = (size_t) il % pf_bufs.size();
                if (!pf_prefetched[il]) {
                    prepare_layer(il, l.experts, pf_bufs[slot], n_cached);
                }
                upload_layer(il, backend, l, ring, n_cached, pf_bufs[slot]);
            }
            stats_prefill.misses += l.experts.size();
            evict_layer(l, n_cached);

            // the identity map, e -> e (offset by the bank slot)
            ggml_backend_tensor_set_async(backend, dst, l.slot_map_prefill->data, 0, ggml_nbytes(l.slot_map_prefill));

            // prepare the layers ahead while this one computes
            const int32_t lookahead = prefetch_depth;
            if (il == 0) {
                for (int32_t j = 1; j <= lookahead; ++j) {
                    start_prefetch(il + j);
                }
            } else {
                start_prefetch(il + lookahead);
            }

            return true;
        }

        const auto it = layer_of.find(src);
        if (it == layer_of.end()) {
            return false;
        }
        const int32_t il      = it->second.first;
        const bool    has_cpu = it->second.second;
        layer & l = layers[il];
        group & g = groups[l.ig];

        GGML_ASSERT(backend == devices[g.id].backend);

        const int64_t t0 = timing ? ggml_time_us() : 0;

        // the get_rows that looks up the slots of the selected experts
        const int n_nodes = ggml_graph_n_nodes(graph);
        const ggml_tensor * lookup = nullptr;
        for (int i = 0; i < n_nodes && lookup == nullptr; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node->op == GGML_OP_GET_ROWS && node->src[0] == dst) {
                lookup = node;
            }
        }
        GGML_ASSERT(lookup != nullptr);

        // the selected experts must be computed in an earlier split
        // the scheduler starts a new split at the lookup because it reads a host weight, unless the lookup is the first node of its split
        const ggml_tensor * sel = lookup->src[1];
        for (int i = 0; i < n_nodes; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node == sel || node == sel->view_src) {
                GGML_ABORT("the experts of layer %d are selected in the same split as their MoE cache lookup", il);
            }
        }
        GGML_ASSERT(ggml_is_contiguous(sel));
        GGML_ASSERT(sel->op == GGML_OP_RESHAPE); // of the [n_expert_used, n_tokens] ids, see build_lookup

        const int32_t n_used = (int32_t) sel->src[0]->ne[0];

        ids.resize(ggml_nelements(sel));
        ggml_backend_tensor_get_async(backend, sel, ids.data(), 0, ggml_nbytes(sel));
        ggml_backend_synchronize(backend);
        const int64_t t1 = timing ? ggml_time_us() : 0;

        if (trace != nullptr) {
            write_trace(il, n_used);
        }

        // part of the misses is computed on the CPU once the cache is full, the carry keeps the share right on average
        const uint32_t share_q = has_cpu && g.lru.n_filled == g.lru.n_slots ? cpu_share_q : 0;
        auto n_cpu = [&](size_t n_miss) {
            const uint64_t acc = (uint64_t) n_miss*share_q + l.cpu_acc;
            l.cpu_acc = acc & 0xffff;
            return (size_t) (acc >> 16);
        };
        size_t n_hit = 0;
        if (!g.lru.plan(il, ids.data(), ids.size(), sel->src[0]->ne[1], n_used, n_zero, n_cpu, fills, cpu, n_hit)) {
            GGML_ABORT("the MoE cache is too small for the experts selected in layer %d", il);
        }
        if (has_cpu) {
            int32_t * cpu_map = (int32_t *) l.cpu_map->data;
            for (int32_t e : l.cpu_experts) {
                cpu_map[e] = -1;
            }
            l.cpu_experts.clear();
            for (const auto & f : cpu) {
                cpu_map[f.expert] = f.expert;
                l.cpu_experts.push_back(f.expert);
            }
        }

        const int64_t t2 = timing ? ggml_time_us() : 0;

        // upload the missing experts, consecutive experts going to consecutive slots are uploaded together
        size_t bytes = 0;
        for (size_t ip = 0; ip < l.experts.size(); ++ip) {
            const ggml_tensor * w    = l.experts[ip];
            ggml_tensor       * bank = g.banks[ip];
            const size_t expert_size = w->nb[2];
            for (size_t i = 0; i < fills.size();) {
                size_t n = 1;
                while (i + n < fills.size() && fills[i + n].expert == fills[i].expert + (int32_t) n && fills[i + n].slot == fills[i].slot + (int32_t) n) {
                    n++;
                }
                ggml_backend_tensor_set_async(backend, bank, (const uint8_t *) w->data + fills[i].expert*expert_size, fills[i].slot*expert_size, n*expert_size);
                bytes += n*expert_size;
                i += n;
            }
        }

        if (timing) {
            const int64_t t3 = ggml_time_us();
            t_sync_us   += t1 - t0;
            t_plan_us   += t2 - t1;
            t_upload_us += t3 - t2;
        }

        stats & st = ids.size() <= (size_t) 8*n_expert_used ? stats_small : stats_large;
        st.hits   += n_hit;
        st.misses += fills.size() + cpu.size();
        st.cpu    += cpu.size();
        st.bytes  += bytes;

        // the next copy synchronizes the backend before it changes the slot map again
        ggml_backend_tensor_set_async(backend, dst, l.slot_map->data, 0, ggml_nbytes(l.slot_map));

        return true;
    }

    void reset_prefetch() {
        for (auto & [il, th] : pf_threads) {
            if (th.joinable()) {
                th.join();
            }
        }
        pf_threads.clear();
        std::fill(pf_prefetched.begin(), pf_prefetched.end(), false);
    }

    void log_stats() const {
        auto log = [](const char * name, const stats & st) {
            const size_t n = st.hits + st.misses;
            if (n == 0) {
                return;
            }
            LLAMA_LOG_INFO("llama_moe_cache: %s: hits = %zu, misses = %zu (%zu on the CPU), hit rate = %.2f%%, uploaded = %.2f MiB\n",
                name, st.hits, st.misses, st.cpu, 100.0*st.hits/n, st.bytes/1024.0/1024.0);
        };
        if (timing) {
            LLAMA_LOG_INFO("llama_moe_cache: copy() time: sync = %.2f ms, plan = %.2f ms, upload = %.2f ms\n",
                    t_sync_us/1000.0, t_plan_us/1000.0, t_upload_us/1000.0);
        }
        log("ubatch <= 8", stats_small);
        log("ubatch  > 8", stats_large);
        if (timing && (t_read_us + t_cond_us + t_up_us + t_join_us) > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: prefill time: read = %.2f ms, cond = %.2f ms, upload = %.2f ms, join = %.2f ms\n",
                    (int64_t) t_read_us/1000.0, (int64_t) t_cond_us/1000.0, (int64_t) t_up_us/1000.0, (int64_t) t_join_us/1000.0);
        }
        if (timing) {
            for (size_t il = 0; il < layers.size(); ++il) {
                const int64_t read = t_read_layer[il];
                const int64_t cond = t_cond_layer[il];
                const int64_t up   = t_up_layer[il];
                const int64_t wait = t_wait_layer[il];
                if (read + cond + up + wait == 0) {
                    continue;
                }
                LLAMA_LOG_INFO("llama_moe_cache: layer %3zu: read = %8.2f ms, cond = %8.2f ms, upload = %8.2f ms, wait = %8.2f ms\n",
                        il, read/1000.0, cond/1000.0, up/1000.0, wait/1000.0);
            }
        }
        if (timing_csv != nullptr) {
            fprintf(timing_csv, "layer,read_ms,cond_ms,upload_ms,wait_ms\n");
            for (size_t il = 0; il < layers.size(); ++il) {
                fprintf(timing_csv, "%zu,%.3f,%.3f,%.3f,%.3f\n", il,
                        t_read_layer[il]/1000.0, t_cond_layer[il]/1000.0,
                        t_up_layer[il]/1000.0, t_wait_layer[il]/1000.0);
            }
            fclose(timing_csv);
            timing_csv = nullptr;
        }
        if (stats_prefill.misses > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: prefill: %zu layer uploads, %.2f MiB uploaded\n",
                    stats_prefill.misses, stats_prefill.bytes/1024.0/1024.0);
        }
        if (stats_copy.hits > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: large batches: %zu experts copied from the cache, %.2f MiB\n", stats_copy.hits, stats_copy.bytes/1024.0/1024.0);
        }
    }
};

llama_moe_cache::llama_moe_cache(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share) :
    pimpl(new impl(model, no_alloc, backends, bufts, size, cpu_share)) {
}

llama_moe_cache::~llama_moe_cache() = default;

ggml_tensor * llama_moe_cache::get_experts(const ggml_tensor * w) const {
    return pimpl->get_experts(w);
}

llama_moe_cache_lookup llama_moe_cache::build_lookup(const llm_graph_context & g, const llama_moe_cache_layer & layer, ggml_tensor * selected_experts) const {
    const int32_t il = layer.il;
    ggml_context * ctx0 = g.ctx0;

    // part of the misses may be computed from the host experts, but not with weights before the FFN, LoRAs or rotated experts
    bool cpu_part = !layer.weight_before_ffn && g.loras->empty();
    for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
        cpu_part = cpu_part && !(w != nullptr && g.hdmd != nullptr && g.hdmd->rot.count(w) > 0);
    }

    ggml_tensor * cpu_map  = cpu_part ? pimpl->get_cpu_map(il, selected_experts->ne[1]) : nullptr;
    ggml_tensor * slot_map = pimpl->get_slot_map(il, selected_experts->ne[1], selected_experts->ne[0], cpu_map != nullptr);
    if (slot_map == nullptr) {
        return {};
    }
    for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
        if (w == nullptr) {
            continue;
        }
        ggml_tensor * experts = pimpl->get_experts(w);
        if (experts == nullptr) {
            return {};
        }
        // the device of the cache must compute the matmul, else the scheduler copies the cache to another backend
        ggml_tensor * b = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, experts->ne[0], w == layer.down_exps ? selected_experts->ne[0] : 1, selected_experts->ne[1]);
        if (!ggml_backend_supports_op(pimpl->backend(il), ggml_mul_mat_id(ctx0, experts, b, selected_experts))) {
            return {};
        }
    }

    ggml_tensor * ids = selected_experts;
    if (!ggml_is_contiguous(ids)) {
        ids = ggml_cont(ctx0, ids);
    }
    ids = ggml_reshape_1d(ctx0, ids, ggml_nelements(ids));

    // the slot map is a host weight, so the scheduler starts a new split here and copies it with the copy callback
    // the callback reads the selected experts, uploads the missing ones and updates the slot map
    ggml_tensor * slots = ggml_get_rows(ctx0, slot_map, ids); // [1, n_expert_used*n_tokens]
    if (!ggml_backend_supports_op(pimpl->backend(il), slots)) {
        return {};
    }
    ggml_backend_sched_set_tensor_backend(g.sched, slots, pimpl->backend(il));
    g.cb(slots, "ffn_moe_slots", il);

    // add the lookup now: the transform of a Hadamard-folded expert reads host weights and would start its split first
    ggml_build_forward_expand(g.gf, slots);

    // the misses computed from the host experts, read after the lookup has picked them
    ggml_tensor * cpu_ids = nullptr;
    if (cpu_map != nullptr) {
        cpu_ids = ggml_get_rows(ctx0, cpu_map, ids); // [1, n_expert_used*n_tokens]
        cpu_ids = ggml_reshape_2d(ctx0, cpu_ids, selected_experts->ne[0], selected_experts->ne[1]);
    }

    return { il, ggml_reshape_2d(ctx0, slots, selected_experts->ne[0], selected_experts->ne[1]), cpu_ids };
}

ggml_tensor * llama_moe_cache::build_experts(const llm_graph_context & g, const llama_moe_cache_lookup & lookup,
        ggml_tensor * cur, ggml_tensor * selected_experts, llama_moe_cache_build_experts_t build, void * user_data) const {
    GGML_ASSERT(lookup.slots != nullptr);

    ggml_tensor * experts = build(cur, selected_experts, lookup.slots, true, user_data);
    if (lookup.cpu_ids != nullptr) {
        // the cached experts and the misses computed from the host experts, each reads the others as zero
        // the cached experts come first in the graph, so that they are computed while the misses are
        ggml_build_forward_expand(g.gf, experts);
        std::unordered_set<const ggml_tensor *> keep;
        collect_tensor_nodes(experts, keep);
        ggml_tensor * cpu_experts = build(cur, selected_experts, lookup.cpu_ids, false, user_data);
        // the scheduler would offload the host experts of a large batch to the device
        std::unordered_set<const ggml_tensor *> seen;
        force_backend(g.sched, pimpl->backend_cpu, cpu_experts, keep, seen);
        experts = ggml_add(g.ctx0, experts, cpu_experts);
        g.cb(experts, "ffn_moe_down_merged", lookup.il);
    }

    return experts;
}

bool llama_moe_cache::copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
    return pimpl->copy(backend, src, dst, graph);
}

int64_t llama_moe_cache::copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
    return pimpl->copy_experts(backend, w, dst, e, last);
}

void llama_moe_cache::reset_prefetch() {
    pimpl->reset_prefetch();
}

std::map<ggml_backend_buffer_type_t, size_t> llama_moe_cache::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> res;
    for (const auto & d : pimpl->devices) {
        if (d.buf) {
            res[ggml_backend_buffer_get_type(d.buf.get())] += d.buf_size;
        }
    }
    if (pimpl->buf_host) {
        res[ggml_backend_buffer_get_type(pimpl->buf_host.get())] += pimpl->buf_host_size;
    }
    return res;
}
