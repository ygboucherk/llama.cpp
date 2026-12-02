// Inkling-2 glue-chain fusions for the CPU backend.
//
// These chains are built by src/models/inkling2.cpp and are small compared to the expert
// matmuls, but they move a lot of F32 data. The CUDA backend has the same set of fused
// kernels in ggml-cuda/inkling2.cu; this file implements the ones that are profitable for
// CPU prefill without changing the graph or adding new ggml ops.

#include "ggml-cpu-impl.h"
#include "ggml-impl.h"
#include "vec.h"

#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

// relative-position bias: table [n_rel, n_table + 1] x r [n_rel, n_head, n_tokens], gathered by
// distance into kq_b [n_kv, n_tokens/n_stream, n_head, n_stream]. The projected table stays in
// the kernel: only the gathered bias is written, its two layout transposes are skipped.
// MUL_MAT [SUB] PERMUTE CONT GET_ROWS RESHAPE PERMUTE CONT; the SUB is the optional sink row.
static bool inkling2_match_relbias(const struct ggml_cgraph * cgraph, int i, int & n_nodes) {
    static const enum ggml_op chain[8] = { GGML_OP_MUL_MAT, GGML_OP_SUB, GGML_OP_PERMUTE, GGML_OP_CONT,
                                           GGML_OP_GET_ROWS, GGML_OP_RESHAPE, GGML_OP_PERMUTE, GGML_OP_CONT };

    const bool has_sub = i + 1 < cgraph->n_nodes && cgraph->nodes[i + 1]->op == GGML_OP_SUB &&
                         cgraph->nodes[i + 1]->src[0] == cgraph->nodes[i];
    const int  off     = has_sub ? 1 : 0;
    const int  out     = i + 6 + off;

    if (out >= cgraph->n_nodes ||
        !ggml_can_fuse_subgraph(cgraph, i, 7 + off, chain + (has_sub ? 0 : 1), &out, 1)) {
        return false;
    }

    const struct ggml_tensor * proj  = cgraph->nodes[i + 0];
    const struct ggml_tensor * perm0 = cgraph->nodes[i + 1 + off];
    const struct ggml_tensor * cont0 = cgraph->nodes[i + 2 + off];
    const struct ggml_tensor * rows  = cgraph->nodes[i + 3 + off];
    const struct ggml_tensor * res   = cgraph->nodes[i + 4 + off];
    const struct ggml_tensor * perm1 = cgraph->nodes[i + 5 + off];
    const struct ggml_tensor * dst   = cgraph->nodes[i + 6 + off];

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
        dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst) || dst->ne[3] < 1 ||
        pos->ne[1] % dst->ne[3] != 0 ||
        cont0->ne[0] != cur->ne[1] || cont0->ne[1] != proj->ne[0] || cont0->ne[2] != proj->ne[2] ||
        rows->ne[0] != cur->ne[1] || rows->ne[1] != pos->ne[0] || rows->ne[2] != pos->ne[1] ||
        res->ne[0] != cur->ne[1] || res->ne[1] != pos->ne[0] || res->ne[2] != pos->ne[1]/dst->ne[3] ||
        res->ne[3] != dst->ne[3] ||
        perm1->ne[0] != res->ne[2] || perm1->ne[1] != res->ne[0] || perm1->ne[2] != res->ne[1] ||
        perm1->ne[3] != res->ne[3] ||
        dst->ne[0] != perm1->ne[0] || dst->ne[1] != perm1->ne[1] || dst->ne[2] != perm1->ne[2] ||
        dst->ne[3] != perm1->ne[3]) {
        return false;
    }

    n_nodes = 6 + off;

    return true;
}

static void inkling2_relbias_gather(const struct ggml_compute_params * params,
                                    const struct ggml_tensor * tab,
                                    const struct ggml_tensor * cur,
                                    const struct ggml_tensor * pos,
                                    const struct ggml_tensor * sink,
                                    struct ggml_tensor * dst) {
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
        float         * out     = (float *)         ((char *) dst->data + s * dst->nb[3] + t * dst->nb[1] + h * dst->nb[2]);
        // the sink of each head and token is subtracted from every bias of its row
        const float     sink_v  = sink ? *(const float *) ((const char *) sink->data + h * sink->nb[1] + tok * sink->nb[2]) : 0.0f;

        for (int64_t kv = 0; kv < n_kv; ++kv) {
            const float * trow = (const float *) ((const char *) tab->data + pos_row[kv] * tab->nb[1]);
            float sum = 0.0f;
            for (int64_t r = 0; r < n_rel; ++r) {
                sum += trow[r] * cur_col[r];
            }
            out[kv] = sum - sink_v;
        }
    }
}

// short convolution: the stored history, the conv, the residual and the output scale in one pass,
// plus the state store the graph orders right after the concat it elides
// CONCAT CPY SSM_CONV RESHAPE ADD SCALE
static constexpr int INKLING2_CONV_MAX_TAPS = 64;

static bool inkling2_match_conv(const struct ggml_cgraph * cgraph, int i) {
    const int out = i + 5;
    if (!ggml_can_fuse_subgraph(cgraph, i, {
                GGML_OP_CONCAT, GGML_OP_CPY, GGML_OP_SSM_CONV,
                GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_SCALE }, { out })) {
        return false;
    }

    const struct ggml_tensor * concat = cgraph->nodes[i + 0];
    const struct ggml_tensor * store  = cgraph->nodes[i + 1];
    const struct ggml_tensor * conv   = cgraph->nodes[i + 2];
    const struct ggml_tensor * res    = cgraph->nodes[i + 3];
    const struct ggml_tensor * add    = cgraph->nodes[i + 4];
    const struct ggml_tensor * dst    = cgraph->nodes[i + 5];

    const struct ggml_tensor * past = concat->src[0];
    const struct ggml_tensor * cur  = concat->src[1];
    const struct ggml_tensor * w    = conv->src[1];
    const struct ggml_tensor * cell = store->src[1];

    if (ggml_get_op_params_i32(concat, 0) != 0 || conv->src[0] != concat || res->view_src != conv ||
        add->src[1] != res || add->src[0]->data != cur->data ||
        !ggml_are_same_shape(add->src[0], dst) || store->src[0]->view_src != concat) {
        return false;
    }
    // the taps of a channel are contiguous in the history and the conv reads channels in groups of 8
    if (past->type != GGML_TYPE_F32 || past->nb[0] != sizeof(float) ||
        cur->type != GGML_TYPE_F32 || cur->nb[1] != sizeof(float) ||
        w->type != GGML_TYPE_F32 || w->nb[0] != sizeof(float) ||
        cell->type != GGML_TYPE_F32 || cell->nb[0] != sizeof(float) ||
        dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst) ||
        w->ne[0] != past->ne[0] + 1 || w->ne[0] < 2 || w->ne[0] > INKLING2_CONV_MAX_TAPS ||
        past->ne[1] != dst->ne[0] || past->ne[2] != cur->ne[2] ||
        w->ne[1] != dst->ne[0] || cur->ne[0] < 1 || cur->ne[1] != dst->ne[0] ||
        dst->ne[1] != cur->ne[0]*cur->ne[2] || cur->ne[3] != 1 ||
        cell->ne[0] != past->ne[0]*past->ne[1] || cell->ne[1] != past->ne[2]) {
        return false;
    }

    return true;
}

static void inkling2_conv(const struct ggml_compute_params * params,
                          const struct ggml_tensor * past,
                          const struct ggml_tensor * cur,
                          const struct ggml_tensor * w,
                          const struct ggml_tensor * cell,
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

    // channel groups of 8, one vector of accumulators per group
    const int64_t ng = (nch + 7) / 8;
    const int64_t dr = (ng + params->nth - 1) / params->nth;
    const int64_t g0 = dr * params->ith;
    const int64_t g1 = MIN(g0 + dr, ng);

    for (int64_t g = g0; g < g1; ++g) {
        const int64_t c0 = 8*g;
        const int64_t n8 = MIN(8, nch - c0);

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
                for (int64_t j = 0; j < n8; ++j) {
                    const int64_t c = c0 + j;
                    float sum = 0.0f;
                    for (int64_t i0 = 0; i0 < nc; ++i0) {
                        const int64_t idx = t + i0;
                        const float   x   = idx < n_col
                            ? *(const float *) ((const char *) past->data + c*pas_c + s*pas_s + idx*sizeof(float))
                            : *(const float *) (cur_s0 + c*sizeof(float) + (idx - n_col)*cur_t);
                        sum += x * wtap[i0][j];
                    }
                    float * y = (float *) ((char *) dst->data + c*sizeof(float) + (s*n_tok + t)*dst_t);
                    *y = scale*(*(const float *) (cur_s0 + c*sizeof(float) + t*cur_t) + sum);
                }
            }

            for (int64_t t = n_col; t < n_tok; ++t) {
                float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
                for (int64_t i0 = 0; i0 < nc; ++i0) {
                    const float * x = (const float *) (cur_s0 + c0*sizeof(float) + (t - n_col + i0)*cur_t);
                    for (int64_t j = 0; j < n8; ++j) {
                        acc[j] += x[j]*wtap[i0][j];
                    }
                }
                const float * r = (const float *) (cur_s0 + c0*sizeof(float) + t*cur_t);
                float * y = (float *) ((char *) dst->data + c0*sizeof(float) + (s*n_tok + t)*dst_t);
                for (int64_t j = 0; j < n8; ++j) {
                    y[j] = scale*(r[j] + acc[j]);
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

// depth mix: rms_norm(cur) + cached prefix -> scores -> softmax -> weighted sum
static constexpr int INKLING2_MIX_MAX_STATES  = 4;
static constexpr int INKLING2_MIX_MAX_QUERIES = 3;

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

static inline float inkling2_hsum8(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s  = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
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

// expert combine: out = sum_i down[:,i,:] * scale[i,:] * weight[i,:]
// down is the MoE down-projection MUL_MAT_ID output [n_embd, n_expert, n_tokens], the
// per-expert scale and the router weights are both [1, n_expert, n_tokens] and broadcast over
// n_embd. The graph emits two MULs, then a contiguous-view chain and n_expert-1 ADDs; the
// whole chain is a single strided read of `down` plus a reduction over the expert axis.
// MUL MUL VIEW*ne ADD*(ne-1); the output is the final ADD.
static constexpr int INKLING2_COMBINE_MAX_EXPERTS = 64;

static bool inkling2_match_combine(const struct ggml_cgraph * cgraph, int i, int & n_nodes,
                                   const struct ggml_tensor * & down,
                                   const struct ggml_tensor * & scale_s,
                                   const struct ggml_tensor * & weights,
                                   int64_t & n_expert_used,
                                   struct ggml_tensor * & dst) {
    const int max_nodes = 2 + INKLING2_COMBINE_MAX_EXPERTS + (INKLING2_COMBINE_MAX_EXPERTS - 1);
    if (i + 1 >= cgraph->n_nodes) {
        return false;
    }

    const struct ggml_tensor * scaled   = cgraph->nodes[i + 0];
    const struct ggml_tensor * weighted = cgraph->nodes[i + 1];

    if (scaled->op != GGML_OP_MUL || weighted->op != GGML_OP_MUL || weighted->src[0] != scaled) {
        return false;
    }

    down    = scaled->src[0];
    scale_s = scaled->src[1];
    weights = weighted->src[1];

    const int64_t n_exp = down->ne[1];
    if (n_exp < 2 || n_exp > INKLING2_COMBINE_MAX_EXPERTS) {
        return false;
    }
    n_expert_used = n_exp;

    // the down matmul output, both MULs and the weight tensors are F32, laid out as expected
    if (down->op != GGML_OP_MUL_MAT_ID || down->type != GGML_TYPE_F32 || !ggml_is_contiguous(down)) {
        return false;
    }
    if (scaled->type != GGML_TYPE_F32 || scaled->ne[1] != n_exp ||
        weighted->type != GGML_TYPE_F32 || weighted->ne[1] != n_exp ||
        scaled->ne[0] != down->ne[0] || scaled->ne[2] != down->ne[2] ||
        weighted->ne[0] != down->ne[0] || weighted->ne[2] != down->ne[2]) {
        return false;
    }
    if (scale_s->type != GGML_TYPE_F32 || scale_s->ne[0] != 1 || scale_s->ne[1] != n_exp || scale_s->ne[2] != down->ne[2] ||
        weights->type != GGML_TYPE_F32 || weights->ne[0] != 1 || weights->ne[1] != n_exp || weights->ne[2] != down->ne[2]) {
        return false;
    }

    // op sequence: MUL MUL VIEW*ne ADD*(ne-1); output is the final ADD
    enum ggml_op ops[max_nodes];
    int idxs[max_nodes];
    int n = 0;
    ops[n++] = GGML_OP_MUL;
    ops[n++] = GGML_OP_MUL;
    for (int k = 0; k < n_exp; ++k) {
        ops[n++] = GGML_OP_VIEW;
    }
    for (int k = 1; k < n_exp; ++k) {
        ops[n++] = GGML_OP_ADD;
    }
    for (int j = 0; j < n; ++j) {
        idxs[j] = i + j;
    }

    // the views must all be 2D slices of `weighted`, one per expert
    for (int k = 0; k < n_exp; ++k) {
        const struct ggml_tensor * v = cgraph->nodes[i + 2 + k];
        if (v->op != GGML_OP_VIEW || v->view_src != weighted ||
            v->ne[0] != down->ne[0] || v->ne[1] != down->ne[2] || v->nb[0] != sizeof(float)) {
            return false;
        }
    }

    const int out = i + 2 * n_exp; // final ADD index
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, n, ops, &out, 1)) {
        return false;
    }

    dst = cgraph->nodes[out];
    if (dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst) ||
        dst->ne[0] != down->ne[0] || dst->ne[1] != down->ne[2]) {
        return false;
    }

    n_nodes = n;
    return true;
}

static void inkling2_combine(const struct ggml_compute_params * params,
                             const struct ggml_tensor * down,
                             const struct ggml_tensor * scale_s,
                             const struct ggml_tensor * weights,
                             const int64_t n_expert_used,
                             struct ggml_tensor * dst) {
    const int64_t n_embd = down->ne[0];
    const int64_t n_tok  = down->ne[2];
    const int64_t n_exp  = n_expert_used;

    const int64_t dr = (n_tok + params->nth - 1) / params->nth;
    const int64_t t0 = dr * params->ith;
    const int64_t t1 = MIN(t0 + dr, n_tok);

    const float * d = (const float *) down->data;
    const float * s = (const float *) scale_s->data;
    const float * w = (const float *) weights->data;
    float       * y = (float *) dst->data;

    for (int64_t t = t0; t < t1; ++t) {
        const float * dt = d + t * n_embd * n_exp;
        const float * st = s + t * n_exp;
        const float * wt = w + t * n_exp;
        float       * yt = y + t * n_embd;

        int64_t n = 0;
#if defined(__AVX2__) && defined(__FMA__)
        for (; n + 7 < n_embd; n += 8) {
            __m256 acc = _mm256_setzero_ps();
            for (int64_t k = 0; k < n_exp; ++k) {
                const float sw = st[k] * wt[k];
                const __m256 p = _mm256_loadu_ps(dt + n + k * n_embd);
                acc = _mm256_fmadd_ps(p, _mm256_set1_ps(sw), acc);
            }
            _mm256_storeu_ps(yt + n, acc);
        }
#endif
        for (; n < n_embd; ++n) {
            float acc = 0.0f;
            for (int64_t k = 0; k < n_exp; ++k) {
                acc += dt[n + k * n_embd] * st[k] * wt[k];
            }
            yt[n] = acc;
        }
    }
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

    if (node->op == GGML_OP_MUL) {
        int n_nodes = 0;
        const struct ggml_tensor * down;
        const struct ggml_tensor * scale_s;
        const struct ggml_tensor * weights;
        int64_t n_expert_used;
        struct ggml_tensor * dst;
        if (inkling2_match_combine(cgraph, node_n, n_nodes, down, scale_s, weights, n_expert_used, dst)) {
            inkling2_combine(params, down, scale_s, weights, n_expert_used, dst);
            return n_nodes;
        }
    }

    if (node->op == GGML_OP_MUL_MAT) {
        int n_nodes = 0;
        if (inkling2_match_relbias(cgraph, node_n, n_nodes)) {
            const struct ggml_tensor * proj = cgraph->nodes[node_n + 0];
            const bool        has_sub = n_nodes == 7;
            const struct ggml_tensor * s   = has_sub ? cgraph->nodes[node_n + 1]->src[1] : nullptr;
            const struct ggml_tensor * pos = cgraph->nodes[node_n + 3 + (has_sub ? 1 : 0)]->src[1];
            struct ggml_tensor * dst = cgraph->nodes[node_n + n_nodes];
            inkling2_relbias_gather(params, proj->src[0], proj->src[1], pos, s, dst);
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

    if (node->op == GGML_OP_CONCAT && inkling2_match_conv(cgraph, node_n)) {
        const struct ggml_tensor * concat = cgraph->nodes[node_n + 0];
        const struct ggml_tensor * store  = cgraph->nodes[node_n + 1];
        const struct ggml_tensor * conv   = cgraph->nodes[node_n + 2];
        struct ggml_tensor * dst = cgraph->nodes[node_n + 5];
        inkling2_conv(params, concat->src[0], concat->src[1], conv->src[1], store->src[1],
                ggml_get_op_params_f32(dst, 0), dst);
        return 5;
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
