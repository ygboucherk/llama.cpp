#include "inkling2.hpp"

#include "ggml-impl.h"

#include <algorithm>

static bool inkling2_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * a0 = (const char *) a->data;
    const char * a1 = a0 + ggml_nbytes(a);
    const char * b0 = (const char *) b->data;
    const char * b1 = b0 + ggml_nbytes(b);
    return a0 < b1 && b0 < a1;
}

static bool inkling2_same_or_disjoint(const ggml_tensor * dst, const ggml_tensor * src) {
    if (!inkling2_overlap(dst, src)) {
        return true;
    }
    return dst->data == src->data && ggml_are_same_shape(dst, src) && ggml_are_same_stride(dst, src);
}

static bool inkling2_is_f32_rows(const ggml_tensor * t) {
    return t->type == GGML_TYPE_F32 && t->nb[0] == sizeof(float);
}

static bool inkling2_outside(const ggml_cgraph * cgraph, int i, int n, std::initializer_list<const ggml_tensor *> tensors) {
    for (const ggml_tensor * t : tensors) {
        if (t == nullptr) {
            continue;
        }
        for (int k = i; k < i + n && k < cgraph->n_nodes; ++k) {
            if (cgraph->nodes[k] == t) {
                return false;
            }
        }
    }
    return true;
}

static bool inkling2_permute_axes(const ggml_tensor * t, int a0, int a1, int a2, int a3) {
    return t->op == GGML_OP_PERMUTE && ggml_get_op_params_i32(t, 0) == a0 && ggml_get_op_params_i32(t, 1) == a1 &&
           ggml_get_op_params_i32(t, 2) == a2 && ggml_get_op_params_i32(t, 3) == a3;
}

static bool inkling2_match_mix(const ggml_cgraph * cgraph, int i, ggml_sycl_inkling2_args & args) {
    if (!ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_CONCAT, GGML_OP_TRANSPOSE, GGML_OP_CONT,
                GGML_OP_REPEAT, GGML_OP_MUL_MAT, GGML_OP_SOFT_MAX, GGML_OP_MUL_MAT }, { i + 7 }) ||
            !ggml_check_edges(cgraph, i, { {1, 1, 0}, {2, 0, 1}, {3, 0, 2}, {5, 0, 1}, {5, 1, 4}, {6, 0, 5}, {7, 0, 3},
                {7, 1, 6} })) {
        return false;
    }

    const ggml_tensor * norm    = cgraph->nodes[i + 0];
    const ggml_tensor * concat  = cgraph->nodes[i + 1];
    const ggml_tensor * repeat  = cgraph->nodes[i + 4];
    const ggml_tensor * softmax = cgraph->nodes[i + 6];
    ggml_tensor       * dst     = cgraph->nodes[i + 7];

    const ggml_tensor * x = norm->src[0];
    const ggml_tensor * p = concat->src[0];
    const ggml_tensor * q = repeat->src[0];

    const int64_t n     = x->ne[0];
    const int64_t n_tok = x->ne[2];
    const int64_t n_st  = concat->ne[1];
    const int64_t n_q   = repeat->ne[1];

    if (ggml_get_op_params_i32(concat, 0) != 1 || softmax->src[1] || softmax->src[2] ||
        ggml_get_op_params_f32(softmax, 1) != 0.0f) {
        return false;
    }
    if (!inkling2_is_f32_rows(x) || x->ne[1] != 1 || x->ne[3] != 1 || !inkling2_is_f32_rows(p) || p->ne[0] != n ||
        p->ne[2] != n_tok || p->ne[3] != 1 || n_st > 8 || !inkling2_is_f32_rows(q) || q->ne[0] != n ||
        q->ne[1] != n_q || q->ne[2] != 1 || q->ne[3] != 1 || n_q > 4 || repeat->ne[2] != n_tok ||
        dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst) || dst->ne[0] != n || dst->ne[1] != n_q ||
        dst->ne[2] != n_tok || n > INT_MAX) {
        return false;
    }
    if (inkling2_overlap(dst, x) || inkling2_overlap(dst, p) || inkling2_overlap(dst, q)) {
        return false;
    }
    if (!inkling2_outside(cgraph, i, 8, { x, p, q })) {
        return false;
    }

    args.type    = GGML_SYCL_INKLING2_MIX;
    args.n_nodes = 8;
    args.dst     = dst;
    args.src[0]  = p;
    args.src[1]  = x;
    args.src[2]  = q;
    args.node[0] = norm;
    args.node[1] = softmax;
    args.node[2] = concat;
    return true;
}

static bool inkling2_match_relbias(const ggml_cgraph * cgraph, int i, ggml_sycl_inkling2_args & args) {
    static const ggml_op ops[10] = { GGML_OP_SUB, GGML_OP_PERMUTE, GGML_OP_CONT, GGML_OP_GET_ROWS, GGML_OP_RESHAPE,
        GGML_OP_PERMUTE, GGML_OP_CONT, GGML_OP_CPY, GGML_OP_ADD, GGML_OP_CPY };

    if (i + 9 > cgraph->n_nodes) {
        return false;
    }
    const bool cast_out = i + 9 < cgraph->n_nodes && cgraph->nodes[i + 9]->op == GGML_OP_CPY &&
                          cgraph->nodes[i + 9]->src[0] == cgraph->nodes[i + 8];
    const int n_nodes = cast_out ? 10 : 9;

    const ggml_tensor * mask_f32 = cgraph->nodes[i + 7];
    if (mask_f32->op != GGML_OP_CPY || mask_f32->src[1] != mask_f32 || mask_f32->flags & GGML_TENSOR_FLAG_OUTPUT ||
        ggml_node_get_use_count(cgraph, i + 7) != 2) {
        return false;
    }

    int idxs[9];
    ggml_op sub_ops[9];
    int n_sub = 0;
    for (int k = 0; k < n_nodes; ++k) {
        if (k == 7) {
            continue;
        }
        idxs[n_sub] = i + k;
        sub_ops[n_sub] = ops[k];
        ++n_sub;
    }
    const int out = i + n_nodes - 1;
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, n_sub, sub_ops, &out, 1) ||
        !ggml_check_edges(cgraph, i, { {1, 0, 0}, {2, 0, 1}, {3, 0, 2}, {4, 0, 3}, {5, 0, 4}, {6, 0, 5}, {8, 0, 6},
            {8, 1, 7} })) {
        return false;
    }

    const ggml_tensor * sub  = cgraph->nodes[i + 0];
    const ggml_tensor * tabT = cgraph->nodes[i + 2];
    const ggml_tensor * rows = cgraph->nodes[i + 3];
    const ggml_tensor * kq_b = cgraph->nodes[i + 6];
    ggml_tensor       * dst  = cgraph->nodes[i + n_nodes - 1];

    const ggml_tensor * tab  = sub->src[0];
    const ggml_tensor * s    = sub->src[1];
    const ggml_tensor * pos  = rows->src[1];
    const ggml_tensor * mask = mask_f32->src[0];

    const int64_t n_rows = tab->ne[0];
    const int64_t n_head = tab->ne[1];
    const int64_t n_tok  = tab->ne[2];
    const int64_t n_kv   = pos->ne[0];

    const ggml_tensor * rows_r = cgraph->nodes[i + 4];
    if (!inkling2_permute_axes(cgraph->nodes[i + 1], 1, 0, 2, 3) ||
        !inkling2_permute_axes(cgraph->nodes[i + 5], 2, 0, 1, 3) ||
        rows_r->ne[0] != n_head || rows_r->ne[1] != n_kv || rows_r->ne[2] != n_tok || rows_r->ne[3] != 1 ||
        mask_f32->type != GGML_TYPE_F32 || !inkling2_outside(cgraph, i, n_nodes, { tab, s, pos, mask })) {
        return false;
    }

    if (!inkling2_is_f32_rows(tab) || tab->ne[3] != 1 ||
        s->type != GGML_TYPE_F32 || !ggml_is_contiguous(s) || s->ne[0] != 1 || s->ne[1] != n_head ||
        s->ne[2] != n_tok || s->ne[3] != 1 || tabT->ne[0] != n_head || tabT->ne[1] != n_rows ||
        tabT->ne[2] != n_tok || pos->type != GGML_TYPE_I32 || pos->nb[0] != sizeof(int32_t) ||
        pos->ne[1] != n_tok || pos->ne[2] != 1 || kq_b->ne[0] != n_kv || kq_b->ne[1] != n_tok ||
        kq_b->ne[2] != n_head || kq_b->ne[3] != 1 ||
        (mask->type != GGML_TYPE_F16 && mask->type != GGML_TYPE_F32) ||
        mask->nb[0] != ggml_type_size(mask->type) || mask->ne[0] != n_kv || mask->ne[1] != n_tok ||
        mask->ne[2] != 1 || mask->ne[3] != 1 ||
        (dst->type != GGML_TYPE_F16 && dst->type != GGML_TYPE_F32) || !ggml_is_contiguous(dst) ||
        !ggml_are_same_shape(dst, kq_b) || n_kv > INT_MAX || n_rows > INT_MAX || n_tok > 65535 || n_head > 65535) {
        return false;
    }
    if (inkling2_overlap(dst, pos) || inkling2_overlap(dst, mask)) {
        return false;
    }

    args.type    = GGML_SYCL_INKLING2_RELBIAS;
    args.n_nodes = n_nodes;
    args.dst     = dst;
    args.src[0]  = tab;
    args.src[1]  = s;
    args.src[2]  = pos;
    args.src[3]  = mask;
    return true;
}


static bool inkling2_match_ctrl_out(const ggml_cgraph * cgraph, int i, ggml_sycl_inkling2_args & args) {
    if (!ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_SUB,
                GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD }, { i + 7 }) ||
            !ggml_check_edges(cgraph, i, { {2, 0, 0}, {3, 0, 2}, {4, 1, 3}, {5, 0, 1}, {6, 0, 5}, {7, 0, 4}, {7, 1, 6} })) {
        return false;
    }

    const ggml_tensor * f = cgraph->nodes[i + 0]->src[0];
    const ggml_tensor * h = cgraph->nodes[i + 0]->src[1];
    const ggml_tensor * g = cgraph->nodes[i + 1]->src[0];
    const ggml_tensor * x = cgraph->nodes[i + 3]->src[1];
    const ggml_tensor * m = cgraph->nodes[i + 6]->src[1];
    ggml_tensor       * dst = cgraph->nodes[i + 7];

    if (ggml_get_unary_op(cgraph->nodes[i + 2]) != GGML_UNARY_OP_TANH ||
        ggml_get_unary_op(cgraph->nodes[i + 5]) != GGML_UNARY_OP_TANH ||
        cgraph->nodes[i + 1]->src[1] != h || cgraph->nodes[i + 4]->src[0] != x ||
        !inkling2_outside(cgraph, i, 8, { h, f, g, x, m })) {
        return false;
    }

    const int64_t n_h = h->ne[0];
    const int64_t n   = dst->ne[0];

    if (h->type != GGML_TYPE_F32 || !ggml_is_contiguous(h) || h->ne[1] != dst->ne[1] ||
        !inkling2_is_f32_rows(f) || !inkling2_is_f32_rows(g) || f->ne[0] != n_h || g->ne[0] != n_h ||
        f->ne[1] != n || g->ne[1] != n || f->ne[2] != 1 || g->ne[2] != 1 ||
        !inkling2_is_f32_rows(x) || !inkling2_is_f32_rows(m) || !ggml_are_same_shape(x, dst) ||
        !ggml_are_same_shape(m, dst) || dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst) ||
        dst->ne[2] != 1 || dst->ne[3] != 1) {
        return false;
    }
    if (inkling2_overlap(dst, h) || inkling2_overlap(dst, f) || inkling2_overlap(dst, g) ||
        !inkling2_same_or_disjoint(dst, x) || !inkling2_same_or_disjoint(dst, m)) {
        return false;
    }

    args.type    = GGML_SYCL_INKLING2_CTRL_OUT;
    args.n_nodes = 8;
    args.dst     = dst;
    args.src[0]  = f;
    args.src[1]  = g;
    args.src[2]  = h;
    args.src[3]  = x;
    args.node[0] = m;
    return true;
}

static bool inkling2_match_ctrl_norm(const ggml_cgraph * cgraph, int i, ggml_sycl_inkling2_args & args) {
    if (!ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_RMS_NORM, GGML_OP_CONCAT }, { i + 2 }) ||
        !ggml_check_edges(cgraph, i, { {2, 0, 0}, {2, 1, 1} })) {
        return false;
    }

    const ggml_tensor * a = cgraph->nodes[i + 0]->src[0];
    const ggml_tensor * b = cgraph->nodes[i + 1]->src[0];
    ggml_tensor       * dst = cgraph->nodes[i + 2];
    const int64_t       n = a->ne[0];

    if (ggml_get_op_params_i32(dst, 0) != 0 || !inkling2_is_f32_rows(a) || !inkling2_is_f32_rows(b) ||
        !ggml_are_same_shape(a, b) || a->ne[2] != 1 || a->ne[3] != 1 || dst->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(dst) || dst->ne[0] != 2*n || dst->ne[1] != a->ne[1] || a->ne[1] > INT_MAX) {
        return false;
    }
    if (inkling2_overlap(dst, a) || inkling2_overlap(dst, b) || !inkling2_outside(cgraph, i, 3, { a, b })) {
        return false;
    }

    args.type    = GGML_SYCL_INKLING2_CTRL_NORM;
    args.n_nodes = 3;
    args.dst     = dst;
    args.src[0]  = a;
    args.src[1]  = b;
    args.node[0] = cgraph->nodes[i + 0];
    args.node[1] = cgraph->nodes[i + 1];
    return true;
}

static bool inkling2_match_ctrl_tail(const ggml_cgraph * cgraph, int i, ggml_sycl_inkling2_args & args) {
    if (!ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_SUB, GGML_OP_UNARY, GGML_OP_MUL,
                GGML_OP_ADD }, { i + 5 }) ||
        !ggml_check_edges(cgraph, i, { {1, 0, 0}, {2, 1, 1}, {4, 0, 3}, {5, 0, 2}, {5, 1, 4} })) {
        return false;
    }

    const ggml_tensor * f = cgraph->nodes[i + 0]->src[0];
    const ggml_tensor * g = cgraph->nodes[i + 3]->src[0];
    const ggml_tensor * x = cgraph->nodes[i + 1]->src[1];
    const ggml_tensor * m = cgraph->nodes[i + 4]->src[1];
    ggml_tensor       * dst = cgraph->nodes[i + 5];

    if (ggml_get_unary_op(cgraph->nodes[i + 0]) != GGML_UNARY_OP_TANH ||
        ggml_get_unary_op(cgraph->nodes[i + 3]) != GGML_UNARY_OP_TANH ||
        cgraph->nodes[i + 2]->src[0] != x || !inkling2_outside(cgraph, i, 6, { f, g, x, m })) {
        return false;
    }
    if (!inkling2_is_f32_rows(f) || !inkling2_is_f32_rows(g) || !inkling2_is_f32_rows(x) || !inkling2_is_f32_rows(m) ||
        !ggml_are_same_shape(f, dst) || !ggml_are_same_shape(g, dst) || !ggml_are_same_shape(x, dst) ||
        !ggml_are_same_shape(m, dst) || dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst) ||
        dst->ne[2] != 1 || dst->ne[3] != 1) {
        return false;
    }
    if (!inkling2_same_or_disjoint(dst, f) || !inkling2_same_or_disjoint(dst, g) ||
        !inkling2_same_or_disjoint(dst, x) || !inkling2_same_or_disjoint(dst, m)) {
        return false;
    }

    args.type    = GGML_SYCL_INKLING2_CTRL_TAIL;
    args.n_nodes = 6;
    args.dst     = dst;
    args.src[0]  = f;
    args.src[1]  = g;
    args.src[2]  = x;
    args.src[3]  = m;
    return true;
}

static bool inkling2_ctrl_out_enabled(void) {
    static int enabled = -1;
    if (enabled < 0) {
        const char * env = getenv("GGML_SYCL_INKLING2_CTRL_OUT");
        enabled = env != NULL && atoi(env) != 0;
    }
    return enabled != 0;
}

bool ggml_sycl_inkling2_match(const ggml_cgraph * cgraph, int i, ggml_sycl_inkling2_args & args) {
    args = {};

    switch (cgraph->nodes[i]->op) {
        case GGML_OP_RMS_NORM:
            return inkling2_match_mix(cgraph, i, args) || inkling2_match_ctrl_norm(cgraph, i, args);
        case GGML_OP_SUB:
            return inkling2_match_relbias(cgraph, i, args);
        case GGML_OP_UNARY:
            return inkling2_match_ctrl_tail(cgraph, i, args);
        case GGML_OP_MUL_MAT:
            return inkling2_ctrl_out_enabled() && inkling2_match_ctrl_out(cgraph, i, args);
        default:
            return false;
    }
}

template <int MAX_STATES, int NQ>
static void inkling2_mix_kernel(sycl::queue * q, const float * p_ptr, const float * x_ptr, const float * q_ptr,
                                float * dst_ptr, int n, int n_states, int64_t p_s1, int64_t p_s2, int64_t x_s2,
                                int64_t q_s1, float eps, float scale, int n_tok) {
    constexpr int NK = 1 + MAX_STATES*NQ;
    constexpr int WG = 256;

    q->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> partial(sycl::range<1>(WG*NK), cgh);
        sycl::local_accessor<float, 1> weights(sycl::range<1>(MAX_STATES*NQ), cgh);

        cgh.parallel_for(sycl::nd_range<1>(sycl::range<1>(n_tok*WG), sycl::range<1>(WG)),
            [=](sycl::nd_item<1> item) {
                const int t   = item.get_group(0);
                const int tid = item.get_local_id(0);

                const float * p = p_ptr + t*p_s2;
                const float * x = x_ptr + t*x_s2;
                float       * y = dst_ptr + (int64_t) t*NQ*n;

                const int n_p = n_states - 1;

                float acc[NK];
                for (int k = 0; k < NK; ++k) {
                    acc[k] = 0.0f;
                }

                for (int i = tid; i < n; i += WG) {
                    float qv[NQ];
                    for (int j = 0; j < NQ; ++j) {
                        qv[j] = q_ptr[j*q_s1 + i];
                    }
                    const float xv = x[i];
                    acc[0] += xv*xv;
                    for (int l = 0; l < MAX_STATES; ++l) {
                        if (l < n_states) {
                            const float v = l < n_p ? p[l*p_s1 + i] : xv;
                            for (int j = 0; j < NQ; ++j) {
                                acc[1 + l*NQ + j] += v*qv[j];
                            }
                        }
                    }
                }

                for (int k = 0; k < NK; ++k) {
                    partial[tid*NK + k] = acc[k];
                }
                item.barrier(sycl::access::fence_space::local_space);

                if (tid < NK) {
                    float s = 0.0f;
                    for (int w = 0; w < WG; ++w) {
                        s += partial[w*NK + tid];
                    }
                    partial[tid] = s;
                }
                item.barrier(sycl::access::fence_space::local_space);

                if (tid < NQ) {
                    const int j = tid;
                    const float sum_x2 = partial[0];
                    const float x_scale = 1.0f/sycl::sqrt(sum_x2/n + eps);

                    float logit[MAX_STATES];
                    float max_logit = -INFINITY;
                    for (int l = 0; l < MAX_STATES; ++l) {
                        if (l < n_states) {
                            const float d = partial[1 + l*NQ + j];
                            logit[l] = scale*(l < n_p ? d : d*x_scale);
                            max_logit = sycl::fmax(max_logit, logit[l]);
                        }
                    }
                    float sum = 0.0f;
                    for (int l = 0; l < MAX_STATES; ++l) {
                        if (l < n_states) {
                            logit[l] = sycl::exp(logit[l] - max_logit);
                            sum += logit[l];
                        }
                    }
                    for (int l = 0; l < MAX_STATES; ++l) {
                        if (l < n_states) {
                            weights[j*MAX_STATES + l] = logit[l]/sum*(l < n_p ? 1.0f : x_scale);
                        }
                    }
                }
                item.barrier(sycl::access::fence_space::local_space);

                for (int i = tid; i < n; i += WG) {
                    float out[NQ];
                    for (int j = 0; j < NQ; ++j) {
                        out[j] = 0.0f;
                    }
                    for (int l = 0; l < MAX_STATES; ++l) {
                        if (l < n_states) {
                            const float v = l < n_p ? p[l*p_s1 + i] : x[i];
                            for (int j = 0; j < NQ; ++j) {
                                out[j] += v*weights[j*MAX_STATES + l];
                            }
                        }
                    }
                    for (int j = 0; j < NQ; ++j) {
                        y[j*n + i] = out[j];
                    }
                }
            });
    });
}

template <typename T_mask, typename T_dst>
static void inkling2_relbias_kernel(sycl::queue * q, const float * tab_ptr, const float * s_ptr,
                                    const int32_t * pos_ptr, const T_mask * mask_ptr, T_dst * dst_ptr,
                                    int n_kv, int n_rows, int n_tok, int n_head,
                                    int64_t tab_s1, int64_t tab_s2, int64_t pos_s1, int64_t mask_s1) {
    q->parallel_for(sycl::range<3>(n_kv, n_tok, n_head), [=](sycl::item<3> item) {
        const int kv = item[0];
        const int t  = item[1];
        const int h  = item[2];

        const int d = std::min(std::max(pos_ptr[t*pos_s1 + kv], 0), n_rows - 1);
        const float m = static_cast<float>(mask_ptr[t*mask_s1 + kv]);
        const float b = tab_ptr[t*tab_s2 + h*tab_s1 + d] - s_ptr[t*n_head + h];
        dst_ptr[((int64_t) h*n_tok + t)*n_kv + kv] = static_cast<T_dst>(b + m);
    });
}


static void inkling2_ctrl_out_kernel(sycl::queue * q, const float * f, const float * g, const float * h,
                                     const float * x, const float * m, float * dst,
                                     int n, int n_h, int n_tok,
                                     int64_t f_s1, int64_t g_s1, int64_t x_s1, int64_t m_s1) {
    q->parallel_for(sycl::range<2>(n, n_tok), [=](sycl::item<2> item) {
        const int r = item[0];
        const int t = item[1];

        float df = 0.0f;
        float dg = 0.0f;
        for (int c = 0; c < n_h; ++c) {
            const float hv = h[t*n_h + c];
            df += f[r*f_s1 + c]*hv;
            dg += g[r*g_s1 + c]*hv;
        }
        const float xv = x[t*x_s1 + r];
        const float mv = m[t*m_s1 + r];
        const float kept  = xv - sycl::tanh(df)*xv;
        const float added = sycl::tanh(dg)*mv;
        dst[t*n + r] = kept + added;
    });
}

static void inkling2_ctrl_norm_kernel(sycl::queue * q, const float * a, const float * b, float * dst,
                                      int n, int n_tok, int64_t a_s1, int64_t b_s1, int64_t dst_s1,
                                      float eps_a, float eps_b) {
    constexpr int WG = 256;
    q->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> partial(sycl::range<1>(2*WG), cgh);
        cgh.parallel_for(sycl::nd_range<1>(sycl::range<1>(n_tok*WG), sycl::range<1>(WG)),
            [=](sycl::nd_item<1> item) {
                const int t   = item.get_group(0);
                const int tid = item.get_local_id(0);
                const float * ap = a + t*a_s1;
                const float * bp = b + t*b_s1;
                float * y = dst + t*dst_s1;

                float sa = 0.0f;
                float sb = 0.0f;
                for (int i = tid; i < n; i += WG) {
                    sa += ap[i]*ap[i];
                    sb += bp[i]*bp[i];
                }
                partial[tid] = sa;
                partial[WG + tid] = sb;
                item.barrier(sycl::access::fence_space::local_space);

                if (tid < 2) {
                    float s = 0.0f;
                    for (int w = 0; w < WG; ++w) {
                        s += partial[tid*WG + w];
                    }
                    partial[tid] = s;
                }
                item.barrier(sycl::access::fence_space::local_space);

                const float scale_a = 1.0f/sycl::sqrt(partial[0]/n + eps_a);
                const float scale_b = 1.0f/sycl::sqrt(partial[1]/n + eps_b);
                for (int i = tid; i < n; i += WG) {
                    y[i]     = ap[i]*scale_a;
                    y[n + i] = bp[i]*scale_b;
                }
            });
    });
}

static void inkling2_ctrl_tail_kernel(sycl::queue * q, const float * f, const float * g, const float * x,
                                      const float * m, float * dst, int n, int64_t n_el,
                                      int64_t f_s1, int64_t g_s1, int64_t x_s1, int64_t m_s1) {
    constexpr int WG = 256;
    q->parallel_for(sycl::nd_range<1>(sycl::range<1>(((n_el + WG - 1)/WG)*WG), sycl::range<1>(WG)),
        [=](sycl::nd_item<1> item) {
            const int64_t i = (int64_t) item.get_global_id(0);
            if (i >= n_el) {
                return;
            }
            const int64_t r = i % n;
            const int64_t t = i / n;
            const float xv = x[t*x_s1 + r];
            const float mv = m[t*m_s1 + r];
            const float kept  = xv - sycl::tanh(f[t*f_s1 + r])*xv;
            const float added = sycl::tanh(g[t*g_s1 + r])*mv;
            dst[i] = kept + added;
        });
}

void ggml_sycl_inkling2_fused(ggml_backend_sycl_context & ctx, const ggml_sycl_inkling2_args & args) {
    sycl::queue * q = ctx.stream();

    switch (args.type) {
        case GGML_SYCL_INKLING2_MIX: {
            const ggml_tensor * p = args.src[0];
            const ggml_tensor * x = args.src[1];
            const ggml_tensor * q_t = args.src[2];

            const int n        = (int) x->ne[0];
            const int n_tok    = (int) x->ne[2];
            const int n_states = (int) args.node[2]->ne[1];
            const int n_q      = (int) q_t->ne[1];
            const int64_t p_s1 = p->nb[1]/sizeof(float);
            const int64_t p_s2 = p->nb[2]/sizeof(float);
            const int64_t x_s2 = x->nb[2]/sizeof(float);
            const int64_t q_s1 = q_t->nb[1]/sizeof(float);
            const float eps    = ggml_get_op_params_f32(args.node[0], 0);
            const float scale  = ggml_get_op_params_f32(args.node[1], 0);

            const float * pd = (const float *) p->data;
            const float * xd = (const float *) x->data;
            const float * qd = (const float *) q_t->data;
            float       * yd = (float *) args.dst->data;

            switch (n_q) {
                case 1: inkling2_mix_kernel<8, 1>(q, pd, xd, qd, yd, n, n_states, p_s1, p_s2, x_s2, q_s1, eps, scale, n_tok); break;
                case 2: inkling2_mix_kernel<8, 2>(q, pd, xd, qd, yd, n, n_states, p_s1, p_s2, x_s2, q_s1, eps, scale, n_tok); break;
                case 3: inkling2_mix_kernel<8, 3>(q, pd, xd, qd, yd, n, n_states, p_s1, p_s2, x_s2, q_s1, eps, scale, n_tok); break;
                case 4: inkling2_mix_kernel<8, 4>(q, pd, xd, qd, yd, n, n_states, p_s1, p_s2, x_s2, q_s1, eps, scale, n_tok); break;
                default: GGML_ABORT("fatal error");
            }
        } break;

        case GGML_SYCL_INKLING2_CTRL_OUT: {
            const ggml_tensor * f = args.src[0];
            const ggml_tensor * g = args.src[1];
            const ggml_tensor * h = args.src[2];
            const ggml_tensor * x = args.src[3];
            const ggml_tensor * m = args.node[0];

            inkling2_ctrl_out_kernel(q, (const float *) f->data, (const float *) g->data, (const float *) h->data,
                (const float *) x->data, (const float *) m->data, (float *) args.dst->data,
                (int) args.dst->ne[0], (int) h->ne[0], (int) args.dst->ne[1],
                f->nb[1]/sizeof(float), g->nb[1]/sizeof(float), x->nb[1]/sizeof(float), m->nb[1]/sizeof(float));
        } break;

        case GGML_SYCL_INKLING2_CTRL_NORM: {
            const ggml_tensor * a = args.src[0];
            const ggml_tensor * b = args.src[1];
            inkling2_ctrl_norm_kernel(q, (const float *) a->data, (const float *) b->data, (float *) args.dst->data,
                (int) a->ne[0], (int) a->ne[1], a->nb[1]/sizeof(float), b->nb[1]/sizeof(float),
                args.dst->nb[1]/sizeof(float), ggml_get_op_params_f32(args.node[0], 0),
                ggml_get_op_params_f32(args.node[1], 0));
        } break;

        case GGML_SYCL_INKLING2_CTRL_TAIL: {
            const ggml_tensor * f = args.src[0];
            const ggml_tensor * g = args.src[1];
            const ggml_tensor * x = args.src[2];
            const ggml_tensor * m = args.src[3];
            inkling2_ctrl_tail_kernel(q, (const float *) f->data, (const float *) g->data, (const float *) x->data,
                (const float *) m->data, (float *) args.dst->data, (int) args.dst->ne[0], ggml_nelements(args.dst),
                f->nb[1]/sizeof(float), g->nb[1]/sizeof(float), x->nb[1]/sizeof(float), m->nb[1]/sizeof(float));
        } break;

        case GGML_SYCL_INKLING2_RELBIAS: {
            const ggml_tensor * tab  = args.src[0];
            const ggml_tensor * s    = args.src[1];
            const ggml_tensor * pos  = args.src[2];
            const ggml_tensor * mask = args.src[3];

            const int n_rows = (int) tab->ne[0];
            const int n_head = (int) tab->ne[1];
            const int n_tok  = (int) tab->ne[2];
            const int n_kv   = (int) pos->ne[0];

            const int64_t tab_s1  = tab->nb[1]/sizeof(float);
            const int64_t tab_s2  = tab->nb[2]/sizeof(float);
            const int64_t pos_s1  = pos->nb[1]/sizeof(int32_t);
            const int64_t mask_s1 = mask->nb[1]/ggml_type_size(mask->type);

            const float   * td = (const float *) tab->data;
            const float   * sd = (const float *) s->data;
            const int32_t * pd = (const int32_t *) pos->data;

            if (mask->type == GGML_TYPE_F16) {
                if (args.dst->type == GGML_TYPE_F16) {
                    inkling2_relbias_kernel<sycl::half, sycl::half>(q, td, sd, pd, (const sycl::half *) mask->data,
                        (sycl::half *) args.dst->data, n_kv, n_rows, n_tok, n_head, tab_s1, tab_s2, pos_s1, mask_s1);
                } else {
                    inkling2_relbias_kernel<sycl::half, float>(q, td, sd, pd, (const sycl::half *) mask->data,
                        (float *) args.dst->data, n_kv, n_rows, n_tok, n_head, tab_s1, tab_s2, pos_s1, mask_s1);
                }
            } else {
                if (args.dst->type == GGML_TYPE_F16) {
                    inkling2_relbias_kernel<float, sycl::half>(q, td, sd, pd, (const float *) mask->data,
                        (sycl::half *) args.dst->data, n_kv, n_rows, n_tok, n_head, tab_s1, tab_s2, pos_s1, mask_s1);
                } else {
                    inkling2_relbias_kernel<float, float>(q, td, sd, pd, (const float *) mask->data,
                        (float *) args.dst->data, n_kv, n_rows, n_tok, n_head, tab_s1, tab_s2, pos_s1, mask_s1);
                }
            }
        } break;

        default: GGML_ABORT("fatal error");
    }
}
