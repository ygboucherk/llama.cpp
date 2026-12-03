// Inkling-2 glue-chain fusions for the CPU backend.
//
// These chains are built by src/models/inkling2.cpp and are small compared to the expert
// matmuls, but they move a lot of F32 data. The CUDA backend has the same set of fused
// kernels in ggml-cuda/inkling2.cu; this file implements the ones that are profitable for
// CPU prefill without changing the graph or adding new ggml ops.

#include "ggml-cpu-impl.h"
#include "ggml-impl.h"
#include "ops.h"
#include "vec.h"

#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <type_traits>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

static bool inkling2_overlap(const struct ggml_tensor * a, const struct ggml_tensor * b) {
    if (!a->data || !b->data) {
        return false;
    }
    const char * a0 = (const char *) a->data;
    const char * a1 = a0 + ggml_nbytes(a);
    const char * b0 = (const char *) b->data;
    const char * b1 = b0 + ggml_nbytes(b);
    return a0 < b1 && b0 < a1;
}

#if defined(__AVX2__) && defined(__FMA__)
static inline float inkling2_hsum8(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s  = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

// dot of two short rows (n_rel is 16 in the model), two accumulators keep the chains apart
static inline float inkling2_dot(const float * a, const float * b, int64_t n) {
    int64_t r   = 0;
    float   sum = 0.0f;

    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    for (; r + 15 < n; r += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + r),     _mm256_loadu_ps(b + r),     acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + r + 8), _mm256_loadu_ps(b + r + 8), acc1);
    }
    for (; r + 7 < n; r += 8) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + r), _mm256_loadu_ps(b + r), acc0);
    }
    sum = inkling2_hsum8(_mm256_add_ps(acc0, acc1));

    for (; r < n; ++r) {
        sum += a[r] * b[r];
    }
    return sum;
}
#else
static inline float inkling2_dot(const float * a, const float * b, int64_t n) {
    float sum = 0.0f;
    for (int64_t r = 0; r < n; ++r) {
        sum += a[r] * b[r];
    }
    return sum;
}
#endif

// relative-position bias: table [n_rel, n_table + 1] x r [n_rel, n_head, n_tokens], gathered by
// distance into kq_b [n_kv, n_tokens/n_stream, n_head, n_stream]. The projected table stays in
// the kernel: only the gathered bias is written, its two layout transposes are skipped.
// MUL_MAT [SUB] PERMUTE CONT GET_ROWS RESHAPE PERMUTE CONT [CPY(mask -> F32) ADD [CPY(-> F16)]];
// the SUB is the optional sink row.
static bool inkling2_match_relbias(const struct ggml_cgraph * cgraph, int i, int & n_nodes,
                                   const struct ggml_tensor * & mask) {
    static const enum ggml_op chain_sub[8] = { GGML_OP_MUL_MAT, GGML_OP_SUB, GGML_OP_PERMUTE, GGML_OP_CONT,
                                              GGML_OP_GET_ROWS, GGML_OP_RESHAPE, GGML_OP_PERMUTE, GGML_OP_CONT };
    static const enum ggml_op chain_nosub[7] = { GGML_OP_MUL_MAT, GGML_OP_PERMUTE, GGML_OP_CONT,
                                                GGML_OP_GET_ROWS, GGML_OP_RESHAPE, GGML_OP_PERMUTE, GGML_OP_CONT };

    mask = nullptr;

    const bool has_sub = i + 1 < cgraph->n_nodes && cgraph->nodes[i + 1]->op == GGML_OP_SUB &&
                         cgraph->nodes[i + 1]->src[0] == cgraph->nodes[i];
    const int  off     = has_sub ? 1 : 0;
    const int  kq_b_idx = i + 6 + off;

    if (kq_b_idx >= cgraph->n_nodes ||
        !ggml_can_fuse_subgraph(cgraph, i, has_sub ? 8 : 7, has_sub ? chain_sub : chain_nosub, &kq_b_idx, 1)) {
        return false;
    }

    const struct ggml_tensor * proj  = cgraph->nodes[i + 0];
    const struct ggml_tensor * perm0 = cgraph->nodes[i + 1 + off];
    const struct ggml_tensor * cont0 = cgraph->nodes[i + 2 + off];
    const struct ggml_tensor * rows  = cgraph->nodes[i + 3 + off];
    const struct ggml_tensor * res   = cgraph->nodes[i + 4 + off];
    const struct ggml_tensor * perm1 = cgraph->nodes[i + 5 + off];
    const struct ggml_tensor * kq_b  = cgraph->nodes[kq_b_idx];

    if (ggml_get_op_params_i32(perm0, 0) != 1 || ggml_get_op_params_i32(perm0, 1) != 0 ||
        ggml_get_op_params_i32(perm0, 2) != 2 || ggml_get_op_params_i32(perm0, 3) != 3) {
        return false;
    }
    if (ggml_get_op_params_i32(perm1, 0) != 2 || ggml_get_op_params_i32(perm1, 1) != 0 ||
        ggml_get_op_params_i32(perm1, 2) != 1 || ggml_get_op_params_i32(perm1, 3) != 3) {
        return false;
    }

    const struct ggml_tensor * tab = proj->src[0];
    const struct ggml_tensor * cur = proj->src[1];
    const struct ggml_tensor * pos = rows->src[1];
    const struct ggml_tensor * s   = has_sub ? cgraph->nodes[i + 1]->src[1] : nullptr;

    if (s && (s->type != GGML_TYPE_F32 || !ggml_is_contiguous(s) || s->ne[0] != 1 ||
              s->ne[1] != cur->ne[1] || s->ne[2] != cur->ne[2] || s->ne[3] != 1)) {
        return false;
    }

    // the table is padded with one zero row, the sentinel distance of the mask
    if (tab->op != GGML_OP_PAD || tab->type != GGML_TYPE_F32 || tab->ne[3] != 1 ||
        tab->nb[0] != sizeof(float) || !ggml_is_contiguous(tab) || tab->ne[1] < 2) {
        return false;
    }
    if (cur->type != GGML_TYPE_F32 || cur->ne[0] != tab->ne[0] || cur->ne[2] != proj->ne[2] ||
        cur->ne[3] != 1 || cur->nb[0] != sizeof(float) || cur->ne[0] > 4096) {
        return false;
    }
    if (proj->type != GGML_TYPE_F32 || proj->ne[0] != tab->ne[1] || proj->ne[1] != cur->ne[1] ||
        pos->type != GGML_TYPE_I32 || pos->nb[0] != sizeof(int32_t) || pos->ne[2] != 1 || pos->ne[3] != 1 ||
        kq_b->type != GGML_TYPE_F32 || !ggml_is_contiguous(kq_b) || kq_b->ne[3] < 1 ||
        pos->ne[1] % kq_b->ne[3] != 0 ||
        cont0->ne[0] != cur->ne[1] || cont0->ne[1] != proj->ne[0] || cont0->ne[2] != proj->ne[2] ||
        rows->ne[0] != cur->ne[1] || rows->ne[1] != pos->ne[0] || rows->ne[2] != pos->ne[1] ||
        res->ne[0] != cur->ne[1] || res->ne[1] != pos->ne[0] || res->ne[2] != pos->ne[1]/kq_b->ne[3] ||
        res->ne[3] != kq_b->ne[3] ||
        perm1->ne[0] != res->ne[1] || perm1->ne[1] != res->ne[2] || perm1->ne[2] != res->ne[0] ||
        perm1->ne[3] != res->ne[3] ||
        kq_b->ne[0] != perm1->ne[0] || kq_b->ne[1] != perm1->ne[1] || kq_b->ne[2] != perm1->ne[2] ||
        kq_b->ne[3] != perm1->ne[3]) {
        return false;
    }

    int out_idx = kq_b_idx;

    // the mask cast references itself as src[1] (ggml_cast), so check it here and keep it out of the subgraph
    const int mask_idx = kq_b_idx + 1;
    if (getenv("GGML_CPU_INKLING2_NO_MASK_FUSE") == nullptr && mask_idx + 1 < cgraph->n_nodes) {
        const struct ggml_tensor * mask_f32 = cgraph->nodes[mask_idx];
        const struct ggml_tensor * add      = cgraph->nodes[mask_idx + 1];
        const struct ggml_tensor * m        = mask_f32->op == GGML_OP_CPY ? mask_f32->src[0] : nullptr;
        const bool has_cast = mask_idx + 2 < cgraph->n_nodes &&
            cgraph->nodes[mask_idx + 2]->op == GGML_OP_CPY &&
            cgraph->nodes[mask_idx + 2]->src[0] == add;
        const struct ggml_tensor * out = has_cast ? cgraph->nodes[mask_idx + 2] : add;

        if (mask_f32->op == GGML_OP_CPY && mask_f32->src[1] == mask_f32 &&
            !(mask_f32->flags & GGML_TENSOR_FLAG_OUTPUT) &&
            ggml_node_get_use_count(cgraph, mask_idx) == 2 &&
            add->op == GGML_OP_ADD && add->src[0] == kq_b && add->src[1] == mask_f32 &&
            !(kq_b->flags & GGML_TENSOR_FLAG_OUTPUT) &&
            ggml_node_get_use_count(cgraph, kq_b_idx) == 1 &&
            (!has_cast || (!(add->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                           ggml_node_get_use_count(cgraph, mask_idx + 1) == 1)) &&
            m && (m->type == GGML_TYPE_F16 || m->type == GGML_TYPE_F32) &&
            m->nb[0] == ggml_type_size(m->type) && ggml_is_contiguous(m) &&
            m->ne[0] == kq_b->ne[0] && m->ne[1] == kq_b->ne[1] &&
            m->ne[2] == 1 && m->ne[3] == kq_b->ne[3] &&
            mask_f32->type == GGML_TYPE_F32 && ggml_is_contiguous(mask_f32) &&
            ggml_are_same_shape(mask_f32, m) &&
            add->type == GGML_TYPE_F32 && ggml_are_same_shape(add, kq_b) &&
            (out->type == GGML_TYPE_F16 || out->type == GGML_TYPE_F32) &&
            ggml_is_contiguous(out) && ggml_are_same_shape(out, kq_b) &&
            !inkling2_overlap(out, tab) && !inkling2_overlap(out, cur) &&
            !inkling2_overlap(out, pos) && (!s || !inkling2_overlap(out, s)) &&
            !inkling2_overlap(out, m)) {
            mask    = m;
            out_idx = has_cast ? mask_idx + 2 : mask_idx + 1;
        }
    }

    n_nodes = out_idx - i;

    return true;
}

template <typename mask_t, typename dst_t, bool has_mask>
static void inkling2_relbias_gather_impl(const struct ggml_compute_params * params,
                                         const struct ggml_tensor * tab,
                                         const struct ggml_tensor * cur,
                                         const struct ggml_tensor * pos,
                                         const struct ggml_tensor * sink,
                                         const struct ggml_tensor * mask,
                                         struct ggml_tensor * dst) {
    (void) mask;

    const int64_t n_kv     = pos->ne[0];
    const int64_t n_tok_s  = dst->ne[1];
    const int64_t n_head   = dst->ne[2];
    const int64_t n_stream = dst->ne[3];
    const int64_t n_rel    = tab->ne[0];
    const int64_t n_pairs  = n_stream * n_tok_s * n_head;

    const int64_t dr = (n_pairs + params->nth - 1) / params->nth;
    const int64_t p0 = dr * params->ith;
    const int64_t p1 = MIN(p0 + dr, n_pairs);

    for (int64_t p = p0; p < p1; ++p) {
        const int64_t h = p % n_head;
        const int64_t t = (p / n_head) % n_tok_s;
        const int64_t s = p / (n_head * n_tok_s);
        const int64_t tok = s * n_tok_s + t;

        const int32_t * pos_row = (const int32_t *) ((const char *) pos->data + tok * pos->nb[1]);
        const float   * cur_col = (const float *)   ((const char *) cur->data + h * cur->nb[1] + tok * cur->nb[2]);
        dst_t         * out     = (dst_t *)         ((char *) dst->data + s * dst->nb[3] + t * dst->nb[1] + h * dst->nb[2]);
        // the sink of each head and token is subtracted from every bias of its row
        const float     sink_v  = sink ? *(const float *) ((const char *) sink->data + h * sink->nb[1] + tok * sink->nb[2]) : 0.0f;

        const mask_t * mask_row = nullptr;
        if constexpr (has_mask) {
            mask_row = (const mask_t *) ((const char *) mask->data + s * mask->nb[3] + t * mask->nb[1]);
        }

        auto emit = [&](int64_t kv, float sum) {
            float val = sum - sink_v;
            if constexpr (has_mask) {
                if constexpr (std::is_same_v<mask_t, ggml_fp16_t>) {
                    val += GGML_CPU_FP16_TO_FP32(mask_row[kv]);
                } else {
                    val += mask_row[kv];
                }
            }
            if constexpr (std::is_same_v<dst_t, ggml_fp16_t>) {
                out[kv] = GGML_CPU_FP32_TO_FP16(val);
            } else {
                out[kv] = val;
            }
        };

#if defined(__AVX2__) && defined(__FMA__)
        if (n_rel == 16) {
            // cur_col is fixed for the row, keep it in registers and reduce four table rows together
            const __m256 c0 = _mm256_loadu_ps(cur_col);
            const __m256 c1 = _mm256_loadu_ps(cur_col + 8);
            int64_t kv = 0;
            for (; kv + 4 <= n_kv; kv += 4) {
                const float * t0 = (const float *) ((const char *) tab->data + pos_row[kv + 0] * tab->nb[1]);
                const float * t1 = (const float *) ((const char *) tab->data + pos_row[kv + 1] * tab->nb[1]);
                const float * t2 = (const float *) ((const char *) tab->data + pos_row[kv + 2] * tab->nb[1]);
                const float * t3 = (const float *) ((const char *) tab->data + pos_row[kv + 3] * tab->nb[1]);

                const __m256 r0 = _mm256_fmadd_ps(_mm256_loadu_ps(t0),     c0, _mm256_mul_ps(_mm256_loadu_ps(t0 + 8), c1));
                const __m256 r1 = _mm256_fmadd_ps(_mm256_loadu_ps(t1),     c0, _mm256_mul_ps(_mm256_loadu_ps(t1 + 8), c1));
                const __m256 r2 = _mm256_fmadd_ps(_mm256_loadu_ps(t2),     c0, _mm256_mul_ps(_mm256_loadu_ps(t2 + 8), c1));
                const __m256 r3 = _mm256_fmadd_ps(_mm256_loadu_ps(t3),     c0, _mm256_mul_ps(_mm256_loadu_ps(t3 + 8), c1));

                const __m256 h01 = _mm256_hadd_ps(r0, r1);
                const __m256 h23 = _mm256_hadd_ps(r2, r3);
                const __m256 h   = _mm256_hadd_ps(h01, h23);
                const __m128 sums = _mm_add_ps(_mm256_castps256_ps128(h), _mm256_extractf128_ps(h, 1));

                float s[4];
                _mm_storeu_ps(s, sums);
                emit(kv + 0, s[0]);
                emit(kv + 1, s[1]);
                emit(kv + 2, s[2]);
                emit(kv + 3, s[3]);
            }
            for (; kv < n_kv; ++kv) {
                const float * trow = (const float *) ((const char *) tab->data + pos_row[kv] * tab->nb[1]);
                const __m256 r = _mm256_fmadd_ps(_mm256_loadu_ps(trow), c0, _mm256_mul_ps(_mm256_loadu_ps(trow + 8), c1));
                emit(kv, inkling2_hsum8(r));
            }
            continue;
        }
#endif
        for (int64_t kv = 0; kv < n_kv; ++kv) {
            const float * trow = (const float *) ((const char *) tab->data + pos_row[kv] * tab->nb[1]);
            emit(kv, inkling2_dot(trow, cur_col, n_rel));
        }
    }
}

static void inkling2_relbias_gather(const struct ggml_compute_params * params,
                                    const struct ggml_tensor * tab,
                                    const struct ggml_tensor * cur,
                                    const struct ggml_tensor * pos,
                                    const struct ggml_tensor * sink,
                                    const struct ggml_tensor * mask,
                                    struct ggml_tensor * dst) {
    if (mask) {
        if (mask->type == GGML_TYPE_F16) {
            if (dst->type == GGML_TYPE_F16) {
                inkling2_relbias_gather_impl<ggml_fp16_t, ggml_fp16_t, true>(params, tab, cur, pos, sink, mask, dst);
            } else {
                inkling2_relbias_gather_impl<ggml_fp16_t, float, true>(params, tab, cur, pos, sink, mask, dst);
            }
        } else {
            if (dst->type == GGML_TYPE_F16) {
                inkling2_relbias_gather_impl<float, ggml_fp16_t, true>(params, tab, cur, pos, sink, mask, dst);
            } else {
                inkling2_relbias_gather_impl<float, float, true>(params, tab, cur, pos, sink, mask, dst);
            }
        }
    } else if (dst->type == GGML_TYPE_F16) {
        inkling2_relbias_gather_impl<float, ggml_fp16_t, false>(params, tab, cur, pos, sink, mask, dst);
    } else {
        inkling2_relbias_gather_impl<float, float, false>(params, tab, cur, pos, sink, mask, dst);
    }
}

// short convolution: the stored history, the conv, the residual and the output scale in one pass,
// plus the state store the graph orders right after the concat it elides
// CONCAT CPY SSM_CONV RESHAPE ADD SCALE [ADD]
static constexpr int INKLING2_CONV_MAX_TAPS = 64;

static size_t inkling2_view_offset(const struct ggml_tensor * view) {
    size_t off = 0;
    memcpy(&off, view->op_params, sizeof(off));
    return off;
}

static bool inkling2_match_conv_base(const struct ggml_cgraph * cgraph, int i,
                                     const struct ggml_tensor * & concat,
                                     const struct ggml_tensor * & store,
                                     const struct ggml_tensor * & conv,
                                     const struct ggml_tensor * & res,
                                     const struct ggml_tensor * & past,
                                     const struct ggml_tensor * & cur,
                                     const struct ggml_tensor * & w,
                                     const struct ggml_tensor * & cell) {
    if (i + 3 >= cgraph->n_nodes) {
        return false;
    }

    concat = cgraph->nodes[i + 0];
    store  = cgraph->nodes[i + 1];
    conv   = cgraph->nodes[i + 2];
    res    = cgraph->nodes[i + 3];

    if (concat->op != GGML_OP_CONCAT || store->op != GGML_OP_CPY ||
        conv->op != GGML_OP_SSM_CONV || res->op != GGML_OP_RESHAPE) {
        return false;
    }

    past = concat->src[0];
    cur  = concat->src[1];
    w    = conv->src[1];
    cell = store->src[1];

    if (ggml_get_op_params_i32(concat, 0) != 0 || conv->src[0] != concat || res->view_src != conv ||
        store->src[0]->view_src != concat) {
        return false;
    }
    // the taps of a channel are contiguous in the history and the conv reads channels in groups of 8
    if (past->type != GGML_TYPE_F32 || past->nb[0] != sizeof(float) ||
        cur->type != GGML_TYPE_F32 || cur->nb[1] != sizeof(float) ||
        w->type != GGML_TYPE_F32 || w->nb[0] != sizeof(float) ||
        cell->type != GGML_TYPE_F32 || cell->nb[0] != sizeof(float) ||
        w->ne[0] != past->ne[0] + 1 || w->ne[0] < 2 || w->ne[0] > INKLING2_CONV_MAX_TAPS ||
        past->ne[1] != res->ne[0] || past->ne[2] != cur->ne[2] ||
        w->ne[1] != res->ne[0] || cur->ne[0] < 1 || cur->ne[1] != res->ne[0] ||
        res->ne[1] != cur->ne[0]*cur->ne[2] || cur->ne[3] != 1 ||
        cell->ne[0] != past->ne[0]*past->ne[1] || cell->ne[1] != past->ne[2]) {
        return false;
    }

    return true;
}

static bool inkling2_match_conv(const struct ggml_cgraph * cgraph, int i,
                                const struct ggml_tensor * & residual, int & n_nodes) {
    const struct ggml_tensor * concat;
    const struct ggml_tensor * store;
    const struct ggml_tensor * conv;
    const struct ggml_tensor * res;
    const struct ggml_tensor * past;
    const struct ggml_tensor * cur;
    const struct ggml_tensor * w;
    const struct ggml_tensor * cell;

    if (!inkling2_match_conv_base(cgraph, i, concat, store, conv, res, past, cur, w, cell)) {
        return false;
    }
    if (i + 5 >= cgraph->n_nodes) {
        return false;
    }

    const struct ggml_tensor * add   = cgraph->nodes[i + 4];
    const struct ggml_tensor * scale = cgraph->nodes[i + 5];

    if (add->op != GGML_OP_ADD || add->src[1] != res || add->src[0]->data != cur->data ||
        scale->op != GGML_OP_SCALE || scale->src[0] != add ||
        !ggml_are_same_shape(add->src[0], scale)) {
        return false;
    }

    int out = i + 5;
    residual = nullptr;

    if (i + 6 < cgraph->n_nodes && cgraph->nodes[i + 6]->op == GGML_OP_ADD) {
        const struct ggml_tensor * r = cgraph->nodes[i + 6];
        if (r->src[0] == scale) {
            residual = r->src[1];
            out = i + 6;
        } else if (r->src[1] == scale) {
            residual = r->src[0];
            out = i + 6;
        }
    }

    const struct ggml_tensor * dst = cgraph->nodes[out];
    if (dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst) || !ggml_are_same_shape(dst, res)) {
        return false;
    }
    if (residual && (residual->type != GGML_TYPE_F32 || !ggml_is_contiguous(residual) ||
                     !ggml_are_same_shape(residual, dst))) {
        return false;
    }

    int idxs[7] = { i + 0, i + 1, i + 2, i + 3, i + 4, i + 5, out };
    const enum ggml_op ops[7] = { GGML_OP_CONCAT, GGML_OP_CPY, GGML_OP_SSM_CONV,
                                  GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_SCALE, GGML_OP_ADD };
    const int count = out - i + 1;

    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, count, ops, &out, 1)) {
        return false;
    }

    n_nodes = out - i;
    return true;
}

// dynamic short convolution: the four input-dependent taps of a full-attention K/V layer
// CONCAT CPY SSM_CONV RESHAPE [VIEW TRANSPOSE CONT RESHAPE (RESHAPE dynamic) VIEW MUL RESHAPE ADD]^n ADD SCALE [ADD]
static bool inkling2_match_conv_dynamic(const struct ggml_cgraph * cgraph, int i,
                                        const struct ggml_tensor * & dynamic,
                                        const struct ggml_tensor * & residual, int & n_nodes) {
    const struct ggml_tensor * concat;
    const struct ggml_tensor * store;
    const struct ggml_tensor * conv;
    const struct ggml_tensor * res;
    const struct ggml_tensor * past;
    const struct ggml_tensor * cur;
    const struct ggml_tensor * w;
    const struct ggml_tensor * cell;

    dynamic  = nullptr;
    residual = nullptr;

    if (!inkling2_match_conv_base(cgraph, i, concat, store, conv, res, past, cur, w, cell)) {
        return false;
    }

    const int64_t nc = w->ne[0];
    const int64_t nch = res->ne[0];

    std::vector<int>         idxs;
    std::vector<enum ggml_op> ops;
    idxs.reserve(7 + 8*nc);
    ops.reserve(7 + 8*nc);

    for (int j = 0; j < 4; ++j) {
        idxs.push_back(i + j);
        ops.push_back(cgraph->nodes[i + j]->op);
    }

    int idx = i + 4;
    const struct ggml_tensor * dyn3 = nullptr;
    const struct ggml_tensor * prev = res;

    for (int64_t lag = 0; lag < nc; ++lag) {
        if (idx + (lag == 0 ? 9 : 8) > cgraph->n_nodes) {
            return false;
        }

        const struct ggml_tensor * win = cgraph->nodes[idx];
        if (win->op != GGML_OP_VIEW || win->view_src != concat ||
            inkling2_view_offset(win) != (size_t) (nc - 1 - lag)*concat->nb[0] ||
            win->ne[0] != cur->ne[0] || win->ne[1] != cur->ne[1] || win->ne[2] != cur->ne[2]) {
            return false;
        }
        idxs.push_back(idx++); ops.push_back(GGML_OP_VIEW);

        const struct ggml_tensor * tr = cgraph->nodes[idx];
        if (tr->op != GGML_OP_TRANSPOSE || tr->src[0] != win) {
            return false;
        }
        idxs.push_back(idx++); ops.push_back(GGML_OP_TRANSPOSE);

        const struct ggml_tensor * cont = cgraph->nodes[idx];
        if (cont->op != GGML_OP_CONT || cont->src[0] != tr) {
            return false;
        }
        idxs.push_back(idx++); ops.push_back(GGML_OP_CONT);

        const struct ggml_tensor * win3 = cgraph->nodes[idx];
        if (win3->op != GGML_OP_RESHAPE || win3->src[0] != cont ||
            win3->ne[0]*win3->ne[1]*win3->ne[2] != cur->ne[0]*cur->ne[1]*cur->ne[2]) {
            return false;
        }
        idxs.push_back(idx++); ops.push_back(GGML_OP_RESHAPE);

        if (lag == 0) {
            if (idx >= cgraph->n_nodes || cgraph->nodes[idx]->op != GGML_OP_RESHAPE) {
                return false;
            }
            dyn3 = cgraph->nodes[idx];
            if (dyn3->type != GGML_TYPE_F32 || dyn3->nb[0] != sizeof(float) ||
                dyn3->ne[0] != nc || dyn3->ne[1] < 1 || dyn3->ne[2] != cur->ne[0]*cur->ne[2]) {
                return false;
            }
            const int64_t n_heads = dyn3->ne[1];
            if (nch % n_heads != 0 || (nch / n_heads) % 8 != 0) {
                return false;
            }
            idxs.push_back(idx++); ops.push_back(GGML_OP_RESHAPE);
        }

        const struct ggml_tensor * tap = cgraph->nodes[idx];
        if (tap->op != GGML_OP_VIEW || tap->view_src != dyn3 ||
            inkling2_view_offset(tap) != (size_t) lag*dyn3->nb[0] ||
            tap->ne[0] != 1 || tap->ne[1] != dyn3->ne[1] || tap->ne[2] != dyn3->ne[2]) {
            return false;
        }
        idxs.push_back(idx++); ops.push_back(GGML_OP_VIEW);

        const struct ggml_tensor * mul = cgraph->nodes[idx];
        if (mul->op != GGML_OP_MUL || mul->src[0] != win3 || mul->src[1] != tap) {
            return false;
        }
        idxs.push_back(idx++); ops.push_back(GGML_OP_MUL);

        const struct ggml_tensor * term = cgraph->nodes[idx];
        if (term->op != GGML_OP_RESHAPE || term->src[0] != mul ||
            term->ne[0] != res->ne[0] || term->ne[1] != res->ne[1]) {
            return false;
        }
        idxs.push_back(idx++); ops.push_back(GGML_OP_RESHAPE);

        const struct ggml_tensor * add = cgraph->nodes[idx];
        if (add->op != GGML_OP_ADD || add->src[0] != prev || add->src[1] != term) {
            return false;
        }
        prev = add;
        idxs.push_back(idx++); ops.push_back(GGML_OP_ADD);
    }

    if (idx + 2 > cgraph->n_nodes) {
        return false;
    }

    const struct ggml_tensor * add = cgraph->nodes[idx];
    if (add->op != GGML_OP_ADD || add->src[0]->data != cur->data || add->src[1] != prev ||
        !ggml_are_same_shape(add->src[0], res)) {
        return false;
    }
    idxs.push_back(idx++); ops.push_back(GGML_OP_ADD);

    const struct ggml_tensor * scale = cgraph->nodes[idx];
    if (scale->op != GGML_OP_SCALE || scale->src[0] != add ||
        scale->type != GGML_TYPE_F32 || !ggml_is_contiguous(scale) ||
        !ggml_are_same_shape(scale, res)) {
        return false;
    }
    idxs.push_back(idx++); ops.push_back(GGML_OP_SCALE);

    int out = idx - 1;
    if (idx < cgraph->n_nodes && cgraph->nodes[idx]->op == GGML_OP_ADD) {
        const struct ggml_tensor * r = cgraph->nodes[idx];
        if (r->src[0] == scale) {
            residual = r->src[1];
        } else if (r->src[1] == scale) {
            residual = r->src[0];
        }
        if (residual) {
            out = idx;
            idxs.push_back(idx++); ops.push_back(GGML_OP_ADD);
        }
    }

    const struct ggml_tensor * dst = cgraph->nodes[out];
    if (dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst) || !ggml_are_same_shape(dst, res)) {
        return false;
    }
    if (residual && (residual->type != GGML_TYPE_F32 || !ggml_is_contiguous(residual) ||
                     !ggml_are_same_shape(residual, dst))) {
        return false;
    }

    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs.data(), (int) idxs.size(), ops.data(), &out, 1)) {
        return false;
    }

    dynamic = dyn3;
    n_nodes = out - i;
    return true;
}

template <bool has_dynamic, bool has_residual>
static void inkling2_conv_impl(const struct ggml_compute_params * params,
                               const struct ggml_tensor * past,
                               const struct ggml_tensor * cur,
                               const struct ggml_tensor * w,
                               const struct ggml_tensor * cell,
                               const struct ggml_tensor * dynamic,
                               const struct ggml_tensor * residual,
                               float scale,
                               struct ggml_tensor * dst) {
    const int64_t nc    = w->ne[0];       // taps, the last nc - 1 of them from the history
    const int64_t n_col = past->ne[0];    // stored taps
    const int64_t nch   = dst->ne[0];     // channels
    const int64_t n_tok = cur->ne[0];     // tokens per sequence
    const int64_t n_seq = cur->ne[2];

    const size_t cur_t = cur->nb[0];
    const size_t cur_s = cur->nb[2];
    const size_t dst_t = dst->nb[1];
    const size_t pas_c = past->nb[1];
    const size_t pas_s = past->nb[2];
    const size_t cel_s = cell->nb[1];
    const size_t res_t = has_residual ? residual->nb[1] : 0;

    int64_t d_per_head = 0;
    if constexpr (has_dynamic) {
        d_per_head = nch / dynamic->ne[1];
    }

    // channel groups of 8, one vector of accumulators per group
    const int64_t ng = (nch + 7) / 8;
    const int64_t dr = (ng + params->nth - 1) / params->nth;
    const int64_t g0 = dr * params->ith;
    const int64_t g1 = MIN(g0 + dr, ng);

    for (int64_t g = g0; g < g1; ++g) {
        const int64_t c0 = 8*g;
        const int64_t n8 = MIN(8, nch - c0);

        int64_t head = 0;
        if constexpr (has_dynamic) {
            head = c0 / d_per_head;
        }

        // taps of the 8 channels, column i0 holds tap i0 of channels c0 .. c0+7
        float wtap[INKLING2_CONV_MAX_TAPS][8];
        for (int64_t i0 = 0; i0 < nc; ++i0) {
            for (int64_t j = 0; j < n8; ++j) {
                wtap[i0][j] = *(const float *) ((const char *) w->data + (c0 + j)*w->nb[1] + i0*w->nb[0]);
            }
        }

        for (int64_t s = 0; s < n_seq; ++s) {
            const char * cur_s0 = (const char *) cur->data + s*cur_s;

            // the first taps still read the history
            for (int64_t t = 0; t < MIN(n_tok, n_col); ++t) {
                const int64_t dyn_tok = s*n_tok + t;

                float tap[INKLING2_CONV_MAX_TAPS];
                if constexpr (has_dynamic) {
                    for (int64_t i0 = 0; i0 < nc; ++i0) {
                        tap[i0] = *(const float *) ((const char *) dynamic->data +
                                (nc - 1 - i0)*dynamic->nb[0] + head*dynamic->nb[1] + dyn_tok*dynamic->nb[2]);
                    }
                }

                for (int64_t j = 0; j < n8; ++j) {
                    const int64_t c = c0 + j;
                    float sum = 0.0f;
                    for (int64_t i0 = 0; i0 < nc; ++i0) {
                        const int64_t idx = t + i0;
                        const float   x   = idx < n_col
                            ? *(const float *) ((const char *) past->data + c*pas_c + s*pas_s + idx*sizeof(float))
                            : *(const float *) (cur_s0 + c*sizeof(float) + (idx - n_col)*cur_t);
                        float wv = wtap[i0][j];
                        if constexpr (has_dynamic) {
                            wv += tap[i0];
                        }
                        sum += x * wv;
                    }
                    float res = 0.0f;
                    if constexpr (has_residual) {
                        res = *(const float *) ((const char *) residual->data + c*sizeof(float) + (s*n_tok + t)*res_t);
                    }
                    float * y = (float *) ((char *) dst->data + c*sizeof(float) + (s*n_tok + t)*dst_t);
                    *y = res + scale*(*(const float *) (cur_s0 + c*sizeof(float) + t*cur_t) + sum);
                }
            }

            for (int64_t t = n_col; t < n_tok; ++t) {
                const int64_t dyn_tok = s*n_tok + t;

                float tap[INKLING2_CONV_MAX_TAPS];
                if constexpr (has_dynamic) {
                    for (int64_t i0 = 0; i0 < nc; ++i0) {
                        tap[i0] = *(const float *) ((const char *) dynamic->data +
                                (nc - 1 - i0)*dynamic->nb[0] + head*dynamic->nb[1] + dyn_tok*dynamic->nb[2]);
                    }
                }

                float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
                for (int64_t i0 = 0; i0 < nc; ++i0) {
                    const float * x = (const float *) (cur_s0 + c0*sizeof(float) + (t - n_col + i0)*cur_t);
                    for (int64_t j = 0; j < n8; ++j) {
                        float wv = wtap[i0][j];
                        if constexpr (has_dynamic) {
                            wv += tap[i0];
                        }
                        acc[j] += x[j]*wv;
                    }
                }
                const float * r = (const float *) (cur_s0 + c0*sizeof(float) + t*cur_t);
                float * y = (float *) ((char *) dst->data + c0*sizeof(float) + (s*n_tok + t)*dst_t);
                for (int64_t j = 0; j < n8; ++j) {
                    float res = 0.0f;
                    if constexpr (has_residual) {
                        res = *(const float *) ((const char *) residual->data + (c0 + j)*sizeof(float) + (s*n_tok + t)*res_t);
                    }
                    y[j] = res + scale*(r[j] + acc[j]);
                }
            }

            // the state keeps the last taps of this chunk, written only after they were consumed
            for (int64_t j = 0; j < n8; ++j) {
                const int64_t c = c0 + j;
                for (int64_t k = 0; k < n_col; ++k) {
                    const int64_t idx = n_tok + k;
                    const float   x   = idx < n_col
                        ? *(const float *) ((const char *) past->data + c*pas_c + s*pas_s + idx*sizeof(float))
                        : *(const float *) (cur_s0 + c*sizeof(float) + (idx - n_col)*cur_t);
                    *(float *) ((char *) cell->data + (c*n_col + k)*cell->nb[0] + s*cel_s) = x;
                }
            }
        }
    }
}

static void inkling2_conv(const struct ggml_compute_params * params,
                          const struct ggml_tensor * past,
                          const struct ggml_tensor * cur,
                          const struct ggml_tensor * w,
                          const struct ggml_tensor * cell,
                          const struct ggml_tensor * dynamic,
                          const struct ggml_tensor * residual,
                          float scale,
                          struct ggml_tensor * dst) {
    if (dynamic) {
        if (residual) {
            inkling2_conv_impl<true, true>(params, past, cur, w, cell, dynamic, residual, scale, dst);
        } else {
            inkling2_conv_impl<true, false>(params, past, cur, w, cell, dynamic, nullptr, scale, dst);
        }
    } else {
        if (residual) {
            inkling2_conv_impl<false, true>(params, past, cur, w, cell, nullptr, residual, scale, dst);
        } else {
            inkling2_conv_impl<false, false>(params, past, cur, w, cell, nullptr, nullptr, scale, dst);
        }
    }
}

// depth mix: rms_norm(cur) + cached prefix -> scores -> softmax -> weighted sum
static constexpr int INKLING2_MIX_MAX_STATES  = 5;
static constexpr int INKLING2_MIX_MAX_QUERIES = 4;

static bool inkling2_match_mix(const struct ggml_cgraph * cgraph, int i) {
    const int out = i + 7;
    if (!ggml_can_fuse_subgraph(cgraph, i, {
                GGML_OP_RMS_NORM, GGML_OP_CONCAT, GGML_OP_TRANSPOSE, GGML_OP_CONT,
                GGML_OP_REPEAT, GGML_OP_MUL_MAT, GGML_OP_SOFT_MAX, GGML_OP_MUL_MAT }, { out })) {
        return false;
    }

    const struct ggml_tensor * norm    = cgraph->nodes[i + 0];
    const struct ggml_tensor * concat  = cgraph->nodes[i + 1];
    const struct ggml_tensor * repeat  = cgraph->nodes[i + 4];
    const struct ggml_tensor * softmax = cgraph->nodes[i + 6];
    const struct ggml_tensor * dst     = cgraph->nodes[i + 7];

    const struct ggml_tensor * x = norm->src[0];
    const struct ggml_tensor * p = concat->src[0];
    const struct ggml_tensor * q = repeat->src[0];

    if (ggml_get_op_params_i32(concat, 0) != 1 || softmax->src[1] || softmax->src[2] ||
        ggml_get_op_params_f32(softmax, 1) != 0.0f) {
        return false;
    }
    if (x->type != GGML_TYPE_F32 || x->ne[1] != 1 || x->ne[3] != 1 || x->nb[0] != sizeof(float) ||
        p->type != GGML_TYPE_F32 || p->ne[0] != x->ne[0] || p->ne[2] != x->ne[2] || p->ne[3] != 1 ||
        p->nb[0] != sizeof(float) || q->type != GGML_TYPE_F32 || q->ne[0] != x->ne[0] ||
        q->ne[2] != 1 || q->ne[3] != 1 || q->nb[0] != sizeof(float) ||
        repeat->ne[0] != x->ne[0] || repeat->ne[2] != x->ne[2] ||
        concat->ne[1] < 2 || concat->ne[1] > INKLING2_MIX_MAX_STATES ||
        q->ne[1] < 1 || q->ne[1] > INKLING2_MIX_MAX_QUERIES ||
        dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst) ||
        dst->ne[0] != x->ne[0] || dst->ne[1] != q->ne[1] || dst->ne[2] != x->ne[2] || dst->ne[3] != 1 ||
        x->ne[2] < 32 || x->ne[0] % 8 != 0 || x->ne[0] > INT_MAX) {
        return false;
    }

    return true;
}

#if defined(__AVX2__) && defined(__FMA__)
static inline __m256 inkling2_tanh8(__m256 x) {
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 two = _mm256_set1_ps(2.0f);
    const __m256 e = ggml_v_expf(_mm256_mul_ps(x, _mm256_set1_ps(-2.0f)));
    return _mm256_sub_ps(_mm256_div_ps(two, _mm256_add_ps(one, e)), one);
}

#endif

static void inkling2_mix(const struct ggml_compute_params * params,
                         const struct ggml_tensor * x_t,
                         const struct ggml_tensor * p_t,
                         const struct ggml_tensor * q_t,
                         const struct ggml_tensor * norm_node,
                         const struct ggml_tensor * softmax_node,
                         struct ggml_tensor * dst) {
    const int64_t n      = x_t->ne[0];
    const int64_t n_tok  = x_t->ne[2];
    const int64_t n_st   = p_t->ne[1] + 1; // cached prefix + normalized cur
    const int64_t n_q    = q_t->ne[1];
    const float   eps    = ggml_get_op_params_f32(norm_node, 0);
    const float   scale  = ggml_get_op_params_f32(softmax_node, 0);

    const int64_t dr = (n_tok + params->nth - 1) / params->nth;
    const int64_t t0 = dr * params->ith;
    const int64_t t1 = MIN(t0 + dr, n_tok);

    for (int64_t t = t0; t < t1; ++t) {
        const float * x = (const float *) ((const char *) x_t->data + t * x_t->nb[2]);
        const float * p = (const float *) ((const char *) p_t->data + t * p_t->nb[2]);
        const float * q = (const float *) q_t->data;
        float       * y = (float *)       ((char *) dst->data + t * dst->nb[2]);

        float sum_x2 = 0.0f;
        float dot[INKLING2_MIX_MAX_STATES * INKLING2_MIX_MAX_QUERIES];
        memset(dot, 0, sizeof(dot));

#if defined(__AVX2__) && defined(__FMA__)
        __m256 vsum = _mm256_setzero_ps();
        __m256 vdot[INKLING2_MIX_MAX_STATES][INKLING2_MIX_MAX_QUERIES];
        for (int64_t l = 0; l < n_st; ++l) {
            for (int64_t j = 0; j < n_q; ++j) {
                vdot[l][j] = _mm256_setzero_ps();
            }
        }

        for (int64_t i = 0; i < n; i += 8) {
            const __m256 xv = _mm256_loadu_ps(x + i);
            vsum = _mm256_fmadd_ps(xv, xv, vsum);
            for (int64_t l = 0; l < n_st; ++l) {
                const __m256 v = (l + 1 < n_st) ? _mm256_loadu_ps(p + l * (p_t->nb[1]/sizeof(float)) + i) : xv;
                for (int64_t j = 0; j < n_q; ++j) {
                    const __m256 qv = _mm256_loadu_ps(q + j * (q_t->nb[1]/sizeof(float)) + i);
                    vdot[l][j] = _mm256_fmadd_ps(v, qv, vdot[l][j]);
                }
            }
        }
        sum_x2 = inkling2_hsum8(vsum);
        for (int64_t l = 0; l < n_st; ++l) {
            for (int64_t j = 0; j < n_q; ++j) {
                dot[l * INKLING2_MIX_MAX_QUERIES + j] = inkling2_hsum8(vdot[l][j]);
            }
        }
#else
        for (int64_t i = 0; i < n; ++i) {
            const float xv = x[i];
            sum_x2 += xv * xv;
            for (int64_t l = 0; l < n_st; ++l) {
                const float v = (l + 1 < n_st) ? p[l * (p_t->nb[1]/sizeof(float)) + i] : xv;
                for (int64_t j = 0; j < n_q; ++j) {
                    dot[l * INKLING2_MIX_MAX_QUERIES + j] += v * q[j * (q_t->nb[1]/sizeof(float)) + i];
                }
            }
        }
#endif

        const float x_scale = 1.0f / sqrtf(sum_x2 / n + eps);

        float w[INKLING2_MIX_MAX_QUERIES][INKLING2_MIX_MAX_STATES];
        for (int64_t j = 0; j < n_q; ++j) {
            float logit[INKLING2_MIX_MAX_STATES];
            float mx = -INFINITY;
            for (int64_t l = 0; l < n_st; ++l) {
                const float d = dot[l * INKLING2_MIX_MAX_QUERIES + j];
                logit[l] = scale * (l + 1 < n_st ? d : d * x_scale);
                mx = fmaxf(mx, logit[l]);
            }
            float sum = 0.0f;
            for (int64_t l = 0; l < n_st; ++l) {
                logit[l] = expf(logit[l] - mx);
                sum += logit[l];
            }
            for (int64_t l = 0; l < n_st; ++l) {
                w[j][l] = logit[l] / sum * (l + 1 < n_st ? 1.0f : x_scale);
            }
        }

#if defined(__AVX2__) && defined(__FMA__)
        for (int64_t i = 0; i < n; i += 8) {
            __m256 out[INKLING2_MIX_MAX_QUERIES];
            for (int64_t j = 0; j < n_q; ++j) {
                out[j] = _mm256_setzero_ps();
            }
            for (int64_t l = 0; l < n_st; ++l) {
                const __m256 v = (l + 1 < n_st) ? _mm256_loadu_ps(p + l * (p_t->nb[1]/sizeof(float)) + i) : _mm256_loadu_ps(x + i);
                for (int64_t j = 0; j < n_q; ++j) {
                    out[j] = _mm256_fmadd_ps(v, _mm256_set1_ps(w[j][l]), out[j]);
                }
            }
            for (int64_t j = 0; j < n_q; ++j) {
                _mm256_storeu_ps(y + j * (dst->nb[1]/sizeof(float)) + i, out[j]);
            }
        }
#else
        for (int64_t i = 0; i < n; ++i) {
            for (int64_t j = 0; j < n_q; ++j) {
                float acc = 0.0f;
                for (int64_t l = 0; l < n_st; ++l) {
                    const float v = (l + 1 < n_st) ? p[l * (p_t->nb[1]/sizeof(float)) + i] : x[i];
                    acc += v * w[j][l];
                }
                y[j * (dst->nb[1]/sizeof(float)) + i] = acc;
            }
        }
#endif
    }
}

// expert combine: out = sum_i weighted[:,i,:], where weighted is the down projection after the
// per-expert scale and the router weights, [n_embd, n_expert, n_tokens]. The graph emits one
// contiguous view per expert and n_expert-1 adds; the views are no-ops, so the whole chain is a
// single read of the expert outputs plus one store. Only the adds are folded and the terms are
// summed in the same order as the unfused chain.
//
// MUL VIEW*ne ADD*(ne-1); the output is the final ADD. The router weight mul is folded too, so
// its output is never written: out = sum_i down[:,i,:]*w[:,i,:]
// VIEW*ne ADD*(ne-1); the output is the final ADD. weight_before_ffn applies the weights to the
// expert input, the adds alone are folded.
static constexpr int INKLING2_COMBINE_MAX_EXPERTS = 64;

static bool inkling2_match_combine(const struct ggml_cgraph * cgraph, int i, int & n_nodes,
                                   const struct ggml_tensor * & experts,
                                   const struct ggml_tensor * & weights,
                                   int64_t & n_expert_used,
                                   struct ggml_tensor * & dst) {
    const struct ggml_tensor * node = cgraph->nodes[i];

    const bool with_mul = node->op == GGML_OP_MUL;
    if (!with_mul && node->op != GGML_OP_ADD) {
        return false;
    }
    if (node->src[0] == nullptr || node->src[1] == nullptr) {
        return false;
    }

    weights = nullptr;

    // the [n_embd, n_expert, n_tokens] tensor the views slice
    const struct ggml_tensor * weighted;
    int view0 = 0; // first view node, only used when the mul is folded
    if (with_mul) {
        weighted = node;
        view0    = i + 1;
    } else {
        if (node->src[0]->op != GGML_OP_VIEW || node->src[1]->op != GGML_OP_VIEW) {
            return false;
        }
        weighted = node->src[0]->view_src;
        if (weighted == nullptr || node->src[1]->view_src != weighted) {
            return false;
        }
    }

    const int64_t n_exp = weighted->ne[1];
    if (n_exp < 2 || n_exp > INKLING2_COMBINE_MAX_EXPERTS) {
        return false;
    }
    n_expert_used = n_exp;

    // the source is a contiguous F32 [n_embd, n_expert, n_tokens]
    if (weighted->type != GGML_TYPE_F32 || !ggml_is_contiguous(weighted) ||
        weighted->ne[0] < 1 || weighted->ne[3] != 1) {
        return false;
    }

    const int64_t n_embd = weighted->ne[0];
    const int64_t n_tok  = weighted->ne[2];

    // every operand must be the expert slice at its own index, so the fold sums in index order
    auto is_slice = [&](const struct ggml_tensor * v, int64_t k) {
        return v != nullptr && v->op == GGML_OP_VIEW && v->view_src == weighted &&
            v->type == GGML_TYPE_F32 && v->ne[0] == n_embd && v->ne[1] == n_tok &&
            v->nb[0] == sizeof(float) &&
            (size_t) ((const char *) v->data - (const char *) weighted->data) == (size_t) k * weighted->nb[1];
    };

    // the expert outputs the mul scales, same shape as its output
    experts = with_mul ? node->src[0] : weighted;
    if (with_mul) {
        const struct ggml_tensor * w = node->src[1];
        if (experts->type != GGML_TYPE_F32 || !ggml_is_contiguous(experts) ||
            experts->ne[0] != n_embd || experts->ne[1] != n_exp || experts->ne[2] != n_tok ||
            experts->ne[3] != 1 ||
            w->type != GGML_TYPE_F32 || w->ne[0] != 1 || w->nb[0] != sizeof(float) ||
            w->nb[1] != sizeof(float) || w->ne[1] != n_exp || w->ne[2] != n_tok || w->ne[3] != 1) {
            return false;
        }
        weights = w;
    }

    enum ggml_op ops[2 * INKLING2_COMBINE_MAX_EXPERTS];
    int         idxs[2 * INKLING2_COMBINE_MAX_EXPERTS];
    int count = 0;
    int out   = 0;

    if (with_mul) {
        ops[count]  = GGML_OP_MUL;
        idxs[count] = i;
        count++;

        for (int64_t k = 0; k < n_exp; ++k) {
            if (!is_slice(cgraph->nodes[view0 + k], k)) {
                return false;
            }
            ops[count]  = GGML_OP_VIEW;
            idxs[count] = view0 + k;
            count++;
        }

        // the views are all emitted before the adds
        const int add0 = view0 + (int) n_exp;
        for (int64_t j = 1; j < n_exp; ++j) {
            const struct ggml_tensor * a    = cgraph->nodes[add0 + j - 1];
            const struct ggml_tensor * prev = j == 1 ? cgraph->nodes[view0] : cgraph->nodes[add0 + j - 2];
            if (a->op != GGML_OP_ADD || a->src[0] != prev || !is_slice(a->src[1], j)) {
                return false;
            }
            ops[count]  = GGML_OP_ADD;
            idxs[count] = add0 + j - 1;
            count++;
        }

        out = add0 + (int) n_exp - 2;
    } else {
        if (!is_slice(node->src[0], 0) || !is_slice(node->src[1], 1)) {
            return false;
        }

        // op sequence: ADD*(ne-1); the output is the final ADD
        const int n = (int) (n_exp - 1);
        for (int j = 0; j < n; ++j) {
            ops[j]  = GGML_OP_ADD;
            idxs[j] = i + j;
        }

        for (int j = 1; j < n; ++j) {
            const struct ggml_tensor * a = cgraph->nodes[i + j];
            if (a->src[0] != cgraph->nodes[i + j - 1] || !is_slice(a->src[1], j + 1)) {
                return false;
            }
        }

        count = n;
        out   = i + n - 1;
    }

    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, count, ops, &out, 1)) {
        return false;
    }

    dst = cgraph->nodes[out];
    if (dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst) ||
        dst->ne[0] != n_embd || dst->ne[1] != n_tok) {
        return false;
    }

    // the folded nodes no longer read them, so the allocator may have reused their buffers
    if (inkling2_overlap(dst, experts) || (weights && inkling2_overlap(dst, weights))) {
        return false;
    }

    // nodes to skip: the chain length minus one, as for every other fusion here, so that the
    // node after the chain is still computed
    GGML_ASSERT(count == out - i + 1);
    n_nodes = out - i;
    return true;
}

// has_w applies the router weight of expert k to its term before the add, as the unfused mul does
// before the adds
static void inkling2_combine_impl(const struct ggml_compute_params * params,
                                  const struct ggml_tensor * experts,
                                  const struct ggml_tensor * weights,
                                  const int64_t n_exp,
                                  struct ggml_tensor * dst) {
    const bool has_w = weights != nullptr;

    const int64_t n_embd = experts->ne[0];
    const int64_t n_tok  = experts->ne[2];

    const int64_t dr = (n_tok + params->nth - 1) / params->nth;
    const int64_t t0 = dr * params->ith;
    const int64_t t1 = MIN(t0 + dr, n_tok);

    const float * x = (const float *) experts->data;
    float       * y = (float *) dst->data;

    // `experts` is the input of the folded chain, so it is live here and cannot alias `dst`
    for (int64_t t = t0; t < t1; ++t) {
        const float * xt = x + t * n_embd * n_exp;
        const float * wt = has_w ? (const float *) ((const char *) weights->data + t * weights->nb[2]) : nullptr;
        float       * yt = y + t * n_embd;

        int64_t n = 0;
#if defined(__AVX2__)
        for (; n + 7 < n_embd; n += 8) {
            __m256 acc = _mm256_loadu_ps(xt + n);
            if (has_w) {
                acc = _mm256_mul_ps(acc, _mm256_set1_ps(wt[0]));
            }
            for (int64_t k = 1; k < n_exp; ++k) {
                const __m256 v = _mm256_loadu_ps(xt + n + k * n_embd);
                if (has_w) {
                    acc = _mm256_add_ps(acc, _mm256_mul_ps(v, _mm256_set1_ps(wt[k])));
                } else {
                    acc = _mm256_add_ps(acc, v);
                }
            }
            _mm256_storeu_ps(yt + n, acc);
        }
#endif
        for (; n < n_embd; ++n) {
            float acc = has_w ? xt[n] * wt[0] : xt[n];
            for (int64_t k = 1; k < n_exp; ++k) {
                const float v = xt[n + k * n_embd];
                acc = acc + (has_w ? v * wt[k] : v);
            }
            yt[n] = acc;
        }
    }
}

static void inkling2_combine(const struct ggml_compute_params * params,
                             const struct ggml_tensor * experts,
                             const struct ggml_tensor * weights,
                             const int64_t n_expert_used,
                             struct ggml_tensor * dst) {
    inkling2_combine_impl(params, experts, weights, n_expert_used, dst);
}

// loop controller tail: out = (1 - tanh(forget))*cur + tanh(gain)*message
static bool inkling2_match_ctrl_tail(const struct ggml_cgraph * cgraph, int i) {
    const int out = i + 5;
    if (!ggml_can_fuse_subgraph(cgraph, i, {
                GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_SUB, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD }, { out })) {
        return false;
    }

    const struct ggml_tensor * tanh_f = cgraph->nodes[i + 0];
    const struct ggml_tensor * mul_f  = cgraph->nodes[i + 1];
    const struct ggml_tensor * sub    = cgraph->nodes[i + 2];
    const struct ggml_tensor * tanh_g = cgraph->nodes[i + 3];
    const struct ggml_tensor * mul_g  = cgraph->nodes[i + 4];
    const struct ggml_tensor * add    = cgraph->nodes[i + 5];

    if (ggml_get_unary_op(tanh_f) != GGML_UNARY_OP_TANH || ggml_get_unary_op(tanh_g) != GGML_UNARY_OP_TANH) {
        return false;
    }

    const struct ggml_tensor * cur     = mul_f->src[1];
    const struct ggml_tensor * message = mul_g->src[1];

    if (mul_f->src[0] != tanh_f || sub->src[0] != cur || sub->src[1] != mul_f ||
        mul_g->src[0] != tanh_g || add->src[0] != sub || add->src[1] != mul_g) {
        return false;
    }

    const struct ggml_tensor * gain   = tanh_g->src[0];
    const struct ggml_tensor * forget = tanh_f->src[0];

    if (cur->type != GGML_TYPE_F32 || message->type != GGML_TYPE_F32 ||
        gain->type != GGML_TYPE_F32 || forget->type != GGML_TYPE_F32 ||
        add->type != GGML_TYPE_F32 || !ggml_is_contiguous(add) ||
        !ggml_are_same_shape(cur, message) || !ggml_are_same_shape(cur, gain) ||
        !ggml_are_same_shape(cur, forget) || !ggml_are_same_shape(cur, add) ||
        cur->ne[1] < 32 || cur->ne[0] % 8 != 0 || cur->ne[0] > INT_MAX) {
        return false;
    }

    return true;
}

static void inkling2_ctrl_tail(const struct ggml_compute_params * params,
                               const struct ggml_tensor * gain_t,
                               const struct ggml_tensor * forget_t,
                               const struct ggml_tensor * cur_t,
                               const struct ggml_tensor * msg_t,
                               struct ggml_tensor * dst) {
    const int64_t n  = cur_t->ne[0];
    const int64_t nt = cur_t->ne[1];

    const int64_t dr = (nt + params->nth - 1) / params->nth;
    const int64_t t0 = dr * params->ith;
    const int64_t t1 = MIN(t0 + dr, nt);

    for (int64_t t = t0; t < t1; ++t) {
        const float * g = (const float *) ((const char *) gain_t->data   + t * gain_t->nb[1]);
        const float * f = (const float *) ((const char *) forget_t->data + t * forget_t->nb[1]);
        const float * c = (const float *) ((const char *) cur_t->data    + t * cur_t->nb[1]);
        const float * m = (const float *) ((const char *) msg_t->data    + t * msg_t->nb[1]);
        float       * y = (float *)       ((char *) dst->data            + t * dst->nb[1]);

        int64_t i = 0;
#if defined(__AVX2__) && defined(__FMA__)
        const __m256 one = _mm256_set1_ps(1.0f);
        for (; i + 7 < n; i += 8) {
            const __m256 gv = inkling2_tanh8(_mm256_loadu_ps(g + i));
            const __m256 fv = inkling2_tanh8(_mm256_loadu_ps(f + i));
            const __m256 cv = _mm256_loadu_ps(c + i);
            const __m256 mv = _mm256_loadu_ps(m + i);
            const __m256 r  = _mm256_fmadd_ps(_mm256_sub_ps(one, fv), cv, _mm256_mul_ps(gv, mv));
            _mm256_storeu_ps(y + i, r);
        }
#endif
        for (; i < n; ++i) {
            const float gv = tanhf(g[i]);
            const float fv = tanhf(f[i]);
            y[i] = (1.0f - fv) * c[i] + gv * m[i];
        }
    }
}

// the per-expert scale after the expert GEMM, from build_lora_mm_id's w_s tail:
// MUL_MAT_ID RESHAPE(w_s [n_as]) REPEAT GET_ROWS(ids) MUL. The scale is a per-expert scalar,
// so the fused impl folds it into the GEMM writeback and the unscaled expert output is never
// written.
static bool inkling2_match_mmid_scale(const struct ggml_cgraph * cgraph, int i, int & n_nodes,
                                      const struct ggml_tensor * & mm,
                                      const struct ggml_tensor * & w_s,
                                      struct ggml_tensor * & dst) {
    if (cgraph->nodes[i]->op != GGML_OP_MUL_MAT_ID) {
        return false;
    }
    const struct ggml_tensor * mm_node = cgraph->nodes[i];
    if (i + 4 >= cgraph->n_nodes) {
        return false;
    }

    const struct ggml_tensor * n1 = cgraph->nodes[i + 1]; // RESHAPE(w_s)
    const struct ggml_tensor * n2 = cgraph->nodes[i + 2]; // REPEAT
    const struct ggml_tensor * n3 = cgraph->nodes[i + 3]; // GET_ROWS
    struct ggml_tensor * n4 = cgraph->nodes[i + 4]; // MUL
    if (n1->op != GGML_OP_RESHAPE || n2->op != GGML_OP_REPEAT ||
        n3->op != GGML_OP_GET_ROWS || n4->op != GGML_OP_MUL) {
        return false;
    }
    if (n2->src[0] != n1 || n3->src[0] != n2 || n3->src[1] != mm_node->src[2]) {
        return false;
    }
    if (n4->src[0] != mm_node && n4->src[1] != mm_node) {
        return false;
    }
    const struct ggml_tensor * other = n4->src[0] == mm_node ? n4->src[1] : n4->src[0];
    if (other != n3) {
        return false;
    }

    const struct ggml_tensor * w_s_raw = n1->src[0];
    const int64_t n_as = mm_node->src[0]->ne[2];
    if (w_s_raw->type != GGML_TYPE_F32 || !ggml_is_contiguous(w_s_raw) ||
        w_s_raw->ne[0] != n_as || w_s_raw->ne[1] != 1 || w_s_raw->ne[2] != 1 || w_s_raw->ne[3] != 1 ||
        w_s_raw->data == nullptr) {
        return false;
    }

    dst = n4;
    if (dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst) ||
        dst->ne[0] != mm_node->ne[0] || dst->ne[1] != mm_node->ne[1] ||
        dst->ne[2] != mm_node->ne[2] || dst->ne[3] != 1) {
        return false;
    }

    // the fused GEMM writes dst while reading the routed activations; reject aliasing
    if (inkling2_overlap(dst, mm_node->src[1])) {
        return false;
    }

    const enum ggml_op ops[5] = { GGML_OP_MUL_MAT_ID, GGML_OP_RESHAPE, GGML_OP_REPEAT, GGML_OP_GET_ROWS, GGML_OP_MUL };
    const int idxs[5] = { i, i + 1, i + 2, i + 3, i + 4 };
    int out = i + 4;
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 5, ops, &out, 1)) {
        return false;
    }
    GGML_ASSERT(out == i + 4);

    n_nodes = out - i;
    mm = mm_node;
    w_s = w_s_raw;
    return true;
}

static void inkling2_mmid_scale(const struct ggml_compute_params * params,
                                const struct ggml_tensor * mm,
                                const struct ggml_tensor * w_s,
                                struct ggml_tensor * dst) {
    // per-expert scale folded into the GEMM writeback
    ggml_compute_forward_mul_mat_id_scaled(params, mm, dst, (const float *) w_s->data);
}

extern "C" int ggml_cpu_try_fuse_inkling2(const struct ggml_cgraph * cgraph, int node_n,
                                          const struct ggml_compute_params * params) {
    static const bool enabled = []() {
        const char * env = getenv("GGML_CPU_INKLING2_FUSION");
        return env == nullptr || atoi(env) != 0;
    }();
    if (!enabled || node_n >= cgraph->n_nodes) {
        return 0;
    }

    const struct ggml_tensor * node = cgraph->nodes[node_n];

    if (node->op == GGML_OP_MUL_MAT_ID) {
        static const bool mmid_scale_enabled = []() {
            const char * env = getenv("GGML_CPU_MMID_SCALE_FUSION");
            return env == nullptr || atoi(env) != 0;
        }();
        if (mmid_scale_enabled) {
            int n_nodes = 0;
            const struct ggml_tensor * mm;
            const struct ggml_tensor * w_s;
            struct ggml_tensor * dst;
            if (inkling2_match_mmid_scale(cgraph, node_n, n_nodes, mm, w_s, dst)) {
                inkling2_mmid_scale(params, mm, w_s, dst);
                return n_nodes;
            }
        }
    }

    if (node->op == GGML_OP_MUL || node->op == GGML_OP_ADD) {
        int n_nodes = 0;
        const struct ggml_tensor * experts;
        const struct ggml_tensor * weights;
        int64_t n_expert_used;
        struct ggml_tensor * dst;
        if (inkling2_match_combine(cgraph, node_n, n_nodes, experts, weights, n_expert_used, dst)) {
            inkling2_combine(params, experts, weights, n_expert_used, dst);
            return n_nodes;
        }
    }

    if (node->op == GGML_OP_MUL_MAT) {
        int n_nodes = 0;
        const struct ggml_tensor * mask = nullptr;
        if (inkling2_match_relbias(cgraph, node_n, n_nodes, mask)) {
            const struct ggml_tensor * proj = cgraph->nodes[node_n + 0];
            const bool        has_sub = node_n + 1 < cgraph->n_nodes &&
                                        cgraph->nodes[node_n + 1]->op == GGML_OP_SUB &&
                                        cgraph->nodes[node_n + 1]->src[0] == cgraph->nodes[node_n];
            const struct ggml_tensor * s   = has_sub ? cgraph->nodes[node_n + 1]->src[1] : nullptr;
            const struct ggml_tensor * pos = cgraph->nodes[node_n + 3 + (has_sub ? 1 : 0)]->src[1];
            struct ggml_tensor * dst = cgraph->nodes[node_n + n_nodes];
            inkling2_relbias_gather(params, proj->src[0], proj->src[1], pos, s, mask, dst);
            return n_nodes;
        }
    }

    if (node->op == GGML_OP_RMS_NORM && inkling2_match_mix(cgraph, node_n)) {
        const struct ggml_tensor * norm   = cgraph->nodes[node_n + 0];
        const struct ggml_tensor * concat = cgraph->nodes[node_n + 1];
        const struct ggml_tensor * repeat = cgraph->nodes[node_n + 4];
        const struct ggml_tensor * softmax = cgraph->nodes[node_n + 6];
        struct ggml_tensor * dst = cgraph->nodes[node_n + 7];
        inkling2_mix(params, norm->src[0], concat->src[0], repeat->src[0], norm, softmax, dst);
        return 7;
    }

    if (node->op == GGML_OP_CONCAT) {
        const struct ggml_tensor * dynamic  = nullptr;
        const struct ggml_tensor * residual = nullptr;
        int n_nodes = 0;

        if (inkling2_match_conv(cgraph, node_n, residual, n_nodes) ||
            inkling2_match_conv_dynamic(cgraph, node_n, dynamic, residual, n_nodes)) {
            const struct ggml_tensor * concat = cgraph->nodes[node_n + 0];
            const struct ggml_tensor * store  = cgraph->nodes[node_n + 1];
            const struct ggml_tensor * conv   = cgraph->nodes[node_n + 2];
            const struct ggml_tensor * scale  = residual ? cgraph->nodes[node_n + n_nodes - 1] : cgraph->nodes[node_n + n_nodes];
            struct ggml_tensor * dst = cgraph->nodes[node_n + n_nodes];
            inkling2_conv(params, concat->src[0], concat->src[1], conv->src[1], store->src[1],
                    dynamic, residual, ggml_get_op_params_f32(scale, 0), dst);
            return n_nodes;
        }
    }

    if (node->op == GGML_OP_UNARY && inkling2_match_ctrl_tail(cgraph, node_n)) {
        const struct ggml_tensor * tanh_f = cgraph->nodes[node_n + 0];
        const struct ggml_tensor * mul_f  = cgraph->nodes[node_n + 1];
        const struct ggml_tensor * tanh_g = cgraph->nodes[node_n + 3];
        const struct ggml_tensor * mul_g  = cgraph->nodes[node_n + 4];
        struct ggml_tensor * dst = cgraph->nodes[node_n + 5];
        inkling2_ctrl_tail(params, tanh_g->src[0], tanh_f->src[0], mul_f->src[1], mul_g->src[1], dst);
        return 5;
    }

    return 0;
}
