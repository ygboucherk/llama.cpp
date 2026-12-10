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
    // MUL_MAT [SUB] PERMUTE CONT GET_ROWS RESHAPE PERMUTE CONT [CPY mask->F32] ADD [CPY -> F16]
    static const ggml_op chain_sub[8] = { GGML_OP_MUL_MAT, GGML_OP_SUB, GGML_OP_PERMUTE, GGML_OP_CONT,
                                          GGML_OP_GET_ROWS, GGML_OP_RESHAPE, GGML_OP_PERMUTE, GGML_OP_CONT };
    static const ggml_op chain_nosub[7] = { GGML_OP_MUL_MAT, GGML_OP_PERMUTE, GGML_OP_CONT,
                                            GGML_OP_GET_ROWS, GGML_OP_RESHAPE, GGML_OP_PERMUTE, GGML_OP_CONT };

    const bool has_sub = i + 1 < cgraph->n_nodes && cgraph->nodes[i + 1]->op == GGML_OP_SUB &&
                         cgraph->nodes[i + 1]->src[0] == cgraph->nodes[i];
    const int off = has_sub ? 1 : 0;
    const int kq_b_idx = i + 6 + off;

    if (kq_b_idx >= cgraph->n_nodes ||
        !ggml_can_fuse_subgraph(cgraph, i, has_sub ? 8 : 7, has_sub ? chain_sub : chain_nosub, &kq_b_idx, 1)) {
        return false;
    }

    const ggml_tensor * proj  = cgraph->nodes[i + 0];
    const ggml_tensor * perm0 = cgraph->nodes[i + 1 + off];
    const ggml_tensor * cont0 = cgraph->nodes[i + 2 + off];
    const ggml_tensor * rows  = cgraph->nodes[i + 3 + off];
    const ggml_tensor * res   = cgraph->nodes[i + 4 + off];
    const ggml_tensor * perm1 = cgraph->nodes[i + 5 + off];
    const ggml_tensor * kq_b  = cgraph->nodes[kq_b_idx];

    if (!inkling2_permute_axes(perm0, 1, 0, 2, 3) || !inkling2_permute_axes(perm1, 2, 0, 1, 3)) {
        return false;
    }

    const ggml_tensor * tab = proj->src[0];
    const ggml_tensor * cur = proj->src[1];
    const ggml_tensor * pos = rows->src[1];
    const ggml_tensor * s   = has_sub ? cgraph->nodes[i + 1]->src[1] : nullptr;

    if (s && (s->type != GGML_TYPE_F32 || !ggml_is_contiguous(s) || s->ne[0] != 1 ||
              s->ne[1] != cur->ne[1] || s->ne[2] != cur->ne[2] || s->ne[3] != 1)) {
        return false;
    }

    // the padded bias table stays in the kernel, only the gathered bias is written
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
        kq_b->type != GGML_TYPE_F32 || !ggml_is_contiguous(kq_b) || kq_b->ne[3] != 1 ||
        pos->ne[1] != kq_b->ne[1] ||
        cont0->ne[0] != cur->ne[1] || cont0->ne[1] != proj->ne[0] || cont0->ne[2] != proj->ne[2] ||
        rows->ne[0] != cur->ne[1] || rows->ne[1] != pos->ne[0] || rows->ne[2] != pos->ne[1] ||
        res->ne[0] != cur->ne[1] || res->ne[1] != pos->ne[0] || res->ne[2] != pos->ne[1] || res->ne[3] != 1 ||
        perm1->ne[0] != res->ne[1] || perm1->ne[1] != res->ne[2] || perm1->ne[2] != res->ne[0] ||
        perm1->ne[3] != res->ne[3] ||
        kq_b->ne[0] != perm1->ne[0] || kq_b->ne[1] != perm1->ne[1] || kq_b->ne[2] != perm1->ne[2] ||
        kq_b->ne[3] != perm1->ne[3] ||
        kq_b->ne[0] != pos->ne[0] || kq_b->ne[2] != cur->ne[1] ||
        pos->ne[0] > INT_MAX || tab->ne[1] > INT_MAX || cur->ne[2] > 65535 || cur->ne[1] > 65535) {
        return false;
    }

    // the mask is optional: the chain may end at the gathered bias, or continue with the
    // mask add (F32 mask) or a F16->F32 cast, the add, and a F32->F16 cast
    const ggml_tensor * mask = nullptr;
    int out_idx = kq_b_idx;

    const int add_idx0 = kq_b_idx + 1;
    if (add_idx0 < cgraph->n_nodes) {
        const ggml_tensor * n1 = cgraph->nodes[add_idx0];
        const ggml_tensor * mask32 = nullptr;
        const ggml_tensor * add = nullptr;
        int add_idx = -1;

        if (n1->op == GGML_OP_ADD) {
            add = n1;
            add_idx = add_idx0;
            mask32 = add->src[1];
        } else if (n1->op == GGML_OP_CPY && n1->src[1] == n1 && !(n1->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                   ggml_node_get_use_count(cgraph, add_idx0) == 2 &&
                   add_idx0 + 1 < cgraph->n_nodes && cgraph->nodes[add_idx0 + 1]->op == GGML_OP_ADD) {
            mask32 = n1;
            add = cgraph->nodes[add_idx0 + 1];
            add_idx = add_idx0 + 1;
        }

        if (add && mask32 && add->src[0] == kq_b && add->src[1] == mask32 &&
            !(kq_b->flags & GGML_TENSOR_FLAG_OUTPUT) && ggml_node_get_use_count(cgraph, kq_b_idx) == 1) {
            const bool has_cast = add_idx + 1 < cgraph->n_nodes && cgraph->nodes[add_idx + 1]->op == GGML_OP_CPY &&
                                  cgraph->nodes[add_idx + 1]->src[0] == add;
            const ggml_tensor * out = has_cast ? cgraph->nodes[add_idx + 1] : add;
            const ggml_tensor * m   = mask32->op == GGML_OP_CPY ? mask32->src[0] : mask32;

            if (m && (m->type == GGML_TYPE_F16 || m->type == GGML_TYPE_F32) &&
                m->nb[0] == ggml_type_size(m->type) && ggml_is_contiguous(m) &&
                m->ne[0] == kq_b->ne[0] && m->ne[1] == kq_b->ne[1] && m->ne[2] == 1 && m->ne[3] == 1 &&
                mask32->type == GGML_TYPE_F32 && ggml_is_contiguous(mask32) &&
                ggml_are_same_shape(mask32, m) &&
                add->type == GGML_TYPE_F32 && ggml_are_same_shape(add, kq_b) &&
                (out->type == GGML_TYPE_F16 || out->type == GGML_TYPE_F32) && ggml_is_contiguous(out) &&
                ggml_are_same_shape(out, kq_b) &&
                (!has_cast || (!(add->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                               ggml_node_get_use_count(cgraph, add_idx) == 1)) &&
                !inkling2_overlap(out, tab) && !inkling2_overlap(out, cur) &&
                !inkling2_overlap(out, pos) && (!s || !inkling2_overlap(out, s)) &&
                !inkling2_overlap(out, m)) {
                mask    = m;
                out_idx = has_cast ? add_idx + 1 : add_idx;
            }
        }
    }

    args.type    = GGML_SYCL_INKLING2_RELBIAS;
    args.n_nodes = out_idx - i + 1;
    args.dst     = cgraph->nodes[out_idx];
    args.src[0]  = tab;
    args.src[1]  = cur;
    args.src[2]  = pos;
    args.src[3]  = mask;
    args.src[4]  = s;
    return true;
}



static size_t inkling2_view_offset(const ggml_tensor * view) {
    size_t off = 0;
    memcpy(&off, view->op_params, sizeof(off));
    return off;
}

static bool inkling2_match_conv(const ggml_cgraph * cgraph, int i, ggml_sycl_inkling2_args & args) {
    // CONCAT [VIEW] CPY SSM_CONV RESHAPE (ADD SCALE | taps... ADD SCALE) [ADD]
    if (i + 5 >= cgraph->n_nodes || cgraph->nodes[i]->op != GGML_OP_CONCAT) {
        return false;
    }

    int j = i + 1;
    int last_idx = -1;
    while (j < cgraph->n_nodes && cgraph->nodes[j]->op == GGML_OP_VIEW) {
        if (cgraph->nodes[j]->view_src == cgraph->nodes[i]) {
            last_idx = j;
        }
        ++j;
    }
    if (last_idx < 0 || j + 4 >= cgraph->n_nodes) {
        return false;
    }

    const ggml_tensor * concat = cgraph->nodes[i];
    const ggml_tensor * store  = cgraph->nodes[j];
    const ggml_tensor * conv   = cgraph->nodes[j + 1];
    const ggml_tensor * res    = cgraph->nodes[j + 2];

    if (store->op != GGML_OP_CPY || conv->op != GGML_OP_SSM_CONV || res->op != GGML_OP_RESHAPE) {
        return false;
    }

    const ggml_tensor * past = concat->src[0];
    const ggml_tensor * cur  = concat->src[1];
    const ggml_tensor * w    = conv->src[1];
    const ggml_tensor * last = store->src[0];
    const ggml_tensor * cell = store->src[1];

    if (ggml_get_op_params_i32(concat, 0) != 0 || conv->src[0] != concat || res->view_src != conv ||
        last != cgraph->nodes[last_idx] || last->view_src != concat) {
        return false;
    }
    if (past->type != GGML_TYPE_F32 || past->nb[0] != sizeof(float) ||
        cur->type != GGML_TYPE_F32 || cur->nb[1] != sizeof(float) ||
        w->type != GGML_TYPE_F32 || w->nb[0] != sizeof(float) ||
        cell->type != GGML_TYPE_F32 || cell->nb[0] != sizeof(float) ||
        w->ne[0] != past->ne[0] + 1 || w->ne[0] < 2 || w->ne[0] > 64 ||
        past->ne[1] != res->ne[0] || past->ne[2] != cur->ne[2] ||
        w->ne[1] != res->ne[0] || cur->ne[0] < 1 || cur->ne[1] != res->ne[0] ||
        res->ne[1] != cur->ne[0]*cur->ne[2] || cur->ne[3] != 1 ||
        cell->ne[0] != past->ne[0]*past->ne[1] || cell->ne[1] != past->ne[2]) {
        return false;
    }

    const ggml_tensor * residual = nullptr;
    const ggml_tensor * dyn3     = nullptr;
    int out = -1;
    int scale_idx = -1;
    int64_t concat_uses = 2;

    if (cgraph->nodes[j + 3]->op == GGML_OP_ADD) {
        const ggml_tensor * add   = cgraph->nodes[j + 3];
        const ggml_tensor * scale = cgraph->nodes[j + 4];

        if (scale->op != GGML_OP_SCALE || add->src[1] != res || add->src[0]->data != cur->data ||
            scale->src[0] != add || !ggml_are_same_shape(add->src[0], scale)) {
            return false;
        }
        out = j + 4;
        scale_idx = j + 4;
        if (j + 5 < cgraph->n_nodes && cgraph->nodes[j + 5]->op == GGML_OP_ADD) {
            const ggml_tensor * r = cgraph->nodes[j + 5];
            if (r->src[0] == scale) {
                residual = r->src[1];
                out = j + 5;
            } else if (r->src[1] == scale) {
                residual = r->src[0];
                out = j + 5;
            }
        }
    } else if (cgraph->nodes[j + 3]->op == GGML_OP_VIEW) {
        const int64_t nc  = w->ne[0];
        const int64_t nch = res->ne[0];
        int idx = j + 3;
        const ggml_tensor * prev = res;

        for (int64_t lag = 0; lag < nc; ++lag) {
            if (idx + (lag == 0 ? 9 : 8) > cgraph->n_nodes) {
                return false;
            }

            const ggml_tensor * win = cgraph->nodes[idx];
            if (win->op != GGML_OP_VIEW || win->view_src != concat ||
                inkling2_view_offset(win) != (size_t) (nc - 1 - lag)*concat->nb[0] ||
                win->ne[0] != cur->ne[0] || win->ne[1] != cur->ne[1] || win->ne[2] != cur->ne[2]) {
                return false;
            }
            ++idx;

            const ggml_tensor * tr = cgraph->nodes[idx];
            if (tr->op != GGML_OP_TRANSPOSE || tr->src[0] != win) {
                return false;
            }
            ++idx;

            const ggml_tensor * cont = cgraph->nodes[idx];
            if (cont->op != GGML_OP_CONT || cont->src[0] != tr) {
                return false;
            }
            ++idx;

            const ggml_tensor * win3 = cgraph->nodes[idx];
            if (win3->op != GGML_OP_RESHAPE || win3->src[0] != cont ||
                win3->ne[0]*win3->ne[1]*win3->ne[2] != cur->ne[0]*cur->ne[1]*cur->ne[2]) {
                return false;
            }
            ++idx;

            if (lag == 0) {
                dyn3 = cgraph->nodes[idx];
                if (dyn3->op != GGML_OP_RESHAPE || dyn3->type != GGML_TYPE_F32 ||
                    dyn3->nb[0] != sizeof(float) || dyn3->ne[0] != nc || dyn3->ne[1] < 1 ||
                    dyn3->ne[2] != cur->ne[0]*cur->ne[2] || nch % dyn3->ne[1] != 0) {
                    return false;
                }
                ++idx;
            }

            const ggml_tensor * tap = cgraph->nodes[idx];
            if (tap->op != GGML_OP_VIEW || tap->view_src != dyn3->view_src ||
                inkling2_view_offset(tap) != dyn3->view_offs + (size_t) lag*dyn3->nb[0] ||
                tap->ne[0] != 1 || tap->ne[1] != dyn3->ne[1] || tap->ne[2] != dyn3->ne[2]) {
                return false;
            }
            ++idx;

            const ggml_tensor * mul = cgraph->nodes[idx];
            if (mul->op != GGML_OP_MUL || mul->src[0] != win3 || mul->src[1] != tap) {
                return false;
            }
            ++idx;

            const ggml_tensor * term = cgraph->nodes[idx];
            if (term->op != GGML_OP_RESHAPE || term->src[0] != mul ||
                term->ne[0] != res->ne[0] || term->ne[1] != res->ne[1]) {
                return false;
            }
            ++idx;

            const ggml_tensor * add = cgraph->nodes[idx];
            if (add->op != GGML_OP_ADD || add->src[0] != prev || add->src[1] != term) {
                return false;
            }
            prev = add;
            ++idx;
        }

        if (idx + 2 > cgraph->n_nodes) {
            return false;
        }
        const ggml_tensor * add2 = cgraph->nodes[idx];
        if (add2->op != GGML_OP_ADD || add2->src[0]->data != cur->data || add2->src[1] != prev ||
            !ggml_are_same_shape(add2->src[0], res)) {
            return false;
        }
        ++idx;

        const ggml_tensor * scale = cgraph->nodes[idx];
        if (scale->op != GGML_OP_SCALE || scale->src[0] != add2 || scale->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(scale) || !ggml_are_same_shape(scale, res)) {
            return false;
        }
        scale_idx = idx;
        out = idx;
        ++idx;

        if (idx < cgraph->n_nodes && cgraph->nodes[idx]->op == GGML_OP_ADD) {
            const ggml_tensor * r = cgraph->nodes[idx];
            if (r->src[0] == scale) {
                residual = r->src[1];
                out = idx;
            } else if (r->src[1] == scale) {
                residual = r->src[0];
                out = idx;
            }
        }
        concat_uses = 2 + nc;
    } else {
        return false;
    }

    ggml_tensor * dst = cgraph->nodes[out];
    if (dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst) || !ggml_are_same_shape(dst, res)) {
        return false;
    }
    if (residual && (residual->type != GGML_TYPE_F32 || !ggml_is_contiguous(residual) ||
                     !ggml_are_same_shape(residual, dst))) {
        return false;
    }

    // the state store CPY is a view of the recurrent state, so ggml_can_fuse_subgraph_ext()
    // rejects it; check the chain uses by hand instead
    if (ggml_node_get_use_count(cgraph, i) != concat_uses ||
        ggml_node_get_use_count(cgraph, last_idx) != 1 ||
        ggml_node_get_use_count(cgraph, j) != 0 ||
        ggml_node_get_use_count(cgraph, j + 1) != 1 ||
        ggml_node_get_use_count(cgraph, j + 2) != 1 ||
        (residual && ggml_node_get_use_count(cgraph, scale_idx) != 1)) {
        return false;
    }
    if ((concat->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || (conv->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
        (res->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
        (concat->flags & GGML_TENSOR_FLAG_OUTPUT) || (conv->flags & GGML_TENSOR_FLAG_OUTPUT) ||
        (res->flags & GGML_TENSOR_FLAG_OUTPUT) ||
        (out != scale_idx && (cgraph->nodes[scale_idx]->flags & GGML_TENSOR_FLAG_OUTPUT))) {
        return false;
    }
    // dst may reuse the conv input (the scale writes after the residual add), so the dispatch
    // writes to res and copies when dst and cur overlap; res must not alias the conv inputs
    if (inkling2_overlap(dst, past) || inkling2_overlap(dst, w) ||
        (residual && !inkling2_same_or_disjoint(dst, residual)) ||
        inkling2_overlap(cell, cur) || inkling2_overlap(cell, past) || inkling2_overlap(cell, dst) ||
        inkling2_overlap(res, past) || inkling2_overlap(res, cur) || inkling2_overlap(res, w) ||
        (residual && inkling2_overlap(res, residual)) ||
        (dyn3 && (inkling2_overlap(res, dyn3) || inkling2_overlap(past, dyn3) ||
                  inkling2_overlap(cell, dyn3)))) {
        return false;
    }

    args.type    = GGML_SYCL_INKLING2_CONV;
    args.n_nodes = out - i + 1;
    args.dst     = dst;
    args.src[0]  = past;
    args.src[1]  = cur;
    args.src[2]  = w;
    args.src[3]  = cell;
    args.src[4]  = residual;
    args.node[0] = cgraph->nodes[scale_idx];
    args.node[1] = res;
    args.node[2] = dyn3;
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

bool ggml_sycl_inkling2_match(const ggml_cgraph * cgraph, int i, ggml_sycl_inkling2_args & args) {
    args = {};

    switch (cgraph->nodes[i]->op) {
        case GGML_OP_RMS_NORM:
            return inkling2_match_mix(cgraph, i, args) || inkling2_match_ctrl_norm(cgraph, i, args);
        case GGML_OP_MUL_MAT:
            return inkling2_match_relbias(cgraph, i, args);
        case GGML_OP_CONCAT:
            return inkling2_match_conv(cgraph, i, args);
        case GGML_OP_UNARY:
            return inkling2_match_ctrl_tail(cgraph, i, args);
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

template <typename T_mask, typename T_dst, bool has_mask, bool has_sink>
static void inkling2_relbias_kernel(sycl::queue * q, const float * tab_ptr, const float * cur_ptr,
                                    const float * sink_ptr, const int32_t * pos_ptr, const T_mask * mask_ptr,
                                    T_dst * dst_ptr, int n_kv, int n_rows, int n_tok, int n_head, int n_rel,
                                    int64_t tab_s1, int64_t cur_s1, int64_t cur_s2, int64_t pos_s1,
                                    int64_t sink_s1, int64_t sink_s2, int64_t mask_s1) {
    q->parallel_for(sycl::range<3>(n_kv, n_tok, n_head), [=](sycl::item<3> item) {
        const int kv = item[0];
        const int t  = item[1];
        const int h  = item[2];

        const int d = std::min(std::max(pos_ptr[t*pos_s1 + kv], 0), n_rows - 1);
        const float * row = tab_ptr + (int64_t) d*tab_s1;
        const float * col = cur_ptr + (int64_t) h*cur_s1 + (int64_t) t*cur_s2;

        float b = 0.0f;
        for (int r = 0; r < n_rel; ++r) {
            b += row[r]*col[r];
        }
        if constexpr (has_sink) {
            b -= sink_ptr[(int64_t) h*sink_s1 + (int64_t) t*sink_s2];
        }
        if constexpr (has_mask) {
            b += static_cast<float>(mask_ptr[t*mask_s1 + kv]);
        }
        dst_ptr[((int64_t) h*n_tok + t)*n_kv + kv] = static_cast<T_dst>(b);
    });
}



template <bool has_residual, int NC, bool has_dynamic>
static void inkling2_conv_kernel(sycl::queue * q, const float * past, const float * cur, const float * w,
                                 const float * residual, const float * dynamic, int d_per_head,
                                 int64_t dyn_s1, int64_t dyn_s2, float * dst, int n_col, int nc, int nch,
                                 int n_tok, int n_seq, int64_t past_c, int64_t past_s, int64_t cur_t,
                                 int64_t cur_s, int64_t w_c, int64_t res_t, int64_t dst_t, float scale) {
    const size_t total = (size_t) nch * n_tok * n_seq;
    const size_t wg = 256;
    const size_t ng = (total + wg - 1) / wg;

    q->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<1>(sycl::range<1>(ng*wg), sycl::range<1>(wg)), [=](sycl::nd_item<1> item) {
            const size_t idx = item.get_global_id(0);
            if (idx >= total) {
                return;
            }
            const int c = idx % nch;
            const int t = (idx / nch) % n_tok;
            const int s = idx / ((size_t) nch * n_tok);

            const int tok = s*n_tok + t;
            const float * dt = nullptr;
            if constexpr (has_dynamic) {
                const int head = c / d_per_head;
                dt = dynamic + (int64_t) tok*dyn_s2 + (int64_t) head*dyn_s1;
            }

            float sum = 0.0f;
            if constexpr (NC > 0) {
                #pragma unroll
                for (int i0 = 0; i0 < NC; ++i0) {
                    const int ti = t + i0;
                    const float x = ti < n_col
                        ? past[(int64_t) s*past_s + (int64_t) c*past_c + ti]
                        : cur[(int64_t) s*cur_s + (int64_t) (ti - n_col)*cur_t + c];
                    float wv = w[(int64_t) c*w_c + i0];
                    if constexpr (has_dynamic) {
                        wv += dt[NC - 1 - i0];
                    }
                    sum += x*wv;
                }
            } else {
                for (int i0 = 0; i0 < nc; ++i0) {
                    const int ti = t + i0;
                    const float x = ti < n_col
                        ? past[(int64_t) s*past_s + (int64_t) c*past_c + ti]
                        : cur[(int64_t) s*cur_s + (int64_t) (ti - n_col)*cur_t + c];
                    float wv = w[(int64_t) c*w_c + i0];
                    if constexpr (has_dynamic) {
                        wv += dt[nc - 1 - i0];
                    }
                    sum += x*wv;
                }
            }

            const float x0 = cur[(int64_t) s*cur_s + (int64_t) t*cur_t + c];
            const float a = x0 + sum;
            const float b = a*scale;
            float y = b;
            if constexpr (has_residual) {
                y = residual[(int64_t) (s*n_tok + t)*res_t + c] + b;
            }
            dst[(int64_t) (s*n_tok + t)*dst_t + c] = y;
        });
    });
}

static void inkling2_conv_state_kernel(sycl::queue * q, const float * past, const float * cur, float * cell,
                                       int n_col, int nch, int n_tok, int n_seq, int64_t past_c, int64_t past_s,
                                       int64_t cur_t, int64_t cur_s, int64_t cell_s) {
    const size_t total = (size_t) nch * n_col * n_seq;
    const size_t wg = 256;
    const size_t ng = (total + wg - 1) / wg;

    q->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<1>(sycl::range<1>(ng*wg), sycl::range<1>(wg)), [=](sycl::nd_item<1> item) {
            const size_t idx = item.get_global_id(0);
            if (idx >= total) {
                return;
            }
            const int c = idx % nch;
            const int k = (idx / nch) % n_col;
            const int s = idx / ((size_t) nch * n_col);

            const int ti = n_tok + k;
            const float x = ti < n_col
                ? past[(int64_t) s*past_s + (int64_t) c*past_c + ti]
                : cur[(int64_t) s*cur_s + (int64_t) (ti - n_col)*cur_t + c];
            cell[(int64_t) (c*n_col + k) + (int64_t) s*cell_s] = x;
        });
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
            const ggml_tensor * cur  = args.src[1];
            const ggml_tensor * pos  = args.src[2];
            const ggml_tensor * mask = args.src[3];
            const ggml_tensor * sink = args.src[4];

            const int n_rel  = (int) tab->ne[0];
            const int n_rows = (int) tab->ne[1];
            const int n_head = (int) cur->ne[1];
            const int n_tok  = (int) cur->ne[2];
            const int n_kv   = (int) pos->ne[0];

            const int64_t tab_s1  = tab->nb[1]/sizeof(float);
            const int64_t cur_s1  = cur->nb[1]/sizeof(float);
            const int64_t cur_s2  = cur->nb[2]/sizeof(float);
            const int64_t pos_s1  = pos->nb[1]/sizeof(int32_t);
            const int64_t mask_s1 = mask ? mask->nb[1]/ggml_type_size(mask->type) : 0;
            const int64_t sink_s1 = sink ? sink->nb[1]/sizeof(float) : 0;
            const int64_t sink_s2 = sink ? sink->nb[2]/sizeof(float) : 0;

            const float   * td = (const float *) tab->data;
            const float   * cd = (const float *) cur->data;
            const float   * sd = sink ? (const float *) sink->data : nullptr;
            const int32_t * pd = (const int32_t *) pos->data;
            const void    * md = mask ? mask->data : nullptr;

#define INKLING2_RELBIAS_LAUNCH(TM, TD, HM, HS) \
            inkling2_relbias_kernel<TM, TD, HM, HS>(q, td, cd, sd, pd, (const TM *) md, (TD *) args.dst->data, \
                n_kv, n_rows, n_tok, n_head, n_rel, tab_s1, cur_s1, cur_s2, pos_s1, sink_s1, sink_s2, mask_s1)

            if (mask && mask->type == GGML_TYPE_F16) {
                if (args.dst->type == GGML_TYPE_F16) {
                    if (sink) { INKLING2_RELBIAS_LAUNCH(sycl::half, sycl::half, true,  true); }
                    else      { INKLING2_RELBIAS_LAUNCH(sycl::half, sycl::half, true,  false); }
                } else {
                    if (sink) { INKLING2_RELBIAS_LAUNCH(sycl::half, float,       true,  true); }
                    else      { INKLING2_RELBIAS_LAUNCH(sycl::half, float,       true,  false); }
                }
            } else if (mask) {
                if (args.dst->type == GGML_TYPE_F16) {
                    if (sink) { INKLING2_RELBIAS_LAUNCH(float, sycl::half, true,  true); }
                    else      { INKLING2_RELBIAS_LAUNCH(float, sycl::half, true,  false); }
                } else {
                    if (sink) { INKLING2_RELBIAS_LAUNCH(float, float,       true,  true); }
                    else      { INKLING2_RELBIAS_LAUNCH(float, float,       true,  false); }
                }
            } else {
                if (args.dst->type == GGML_TYPE_F16) {
                    if (sink) { INKLING2_RELBIAS_LAUNCH(float, sycl::half, false, true); }
                    else      { INKLING2_RELBIAS_LAUNCH(float, sycl::half, false, false); }
                } else {
                    if (sink) { INKLING2_RELBIAS_LAUNCH(float, float,       false, true); }
                    else      { INKLING2_RELBIAS_LAUNCH(float, float,       false, false); }
                }
            }
#undef INKLING2_RELBIAS_LAUNCH
        } break;

        case GGML_SYCL_INKLING2_CONV: {
            const ggml_tensor * past     = args.src[0];
            const ggml_tensor * cur      = args.src[1];
            const ggml_tensor * w        = args.src[2];
            const ggml_tensor * cell     = args.src[3];
            const ggml_tensor * residual = args.src[4];

            const int n_col = (int) past->ne[0];
            const int nc    = (int) w->ne[0];
            const int nch   = (int) w->ne[1];
            const int n_tok = (int) cur->ne[0];
            const int n_seq = (int) cur->ne[2];
            const float scale = ggml_get_op_params_f32(args.node[0], 0);

            const int64_t past_c = past->nb[1]/sizeof(float);
            const int64_t past_s = past->nb[2]/sizeof(float);
            const int64_t cur_t  = cur->nb[0]/sizeof(float);
            const int64_t cur_s  = cur->nb[2]/sizeof(float);
            const int64_t w_c    = w->nb[1]/sizeof(float);
            const int64_t res_t  = residual ? residual->nb[1]/sizeof(float) : 0;
            const int64_t dst_t  = args.dst->nb[1]/sizeof(float);
            const int64_t cell_s = cell->nb[1]/sizeof(float);

            const ggml_tensor * res = args.node[1];
            const ggml_tensor * dyn = args.node[2];

            const float * pd = (const float *) past->data;
            const float * cd = (const float *) cur->data;
            const float * wd = (const float *) w->data;
            const float * rd = residual ? (const float *) residual->data : nullptr;
            const float * yd = dyn ? (const float *) dyn->data : nullptr;
            float       * ed = (float *) cell->data;

            const int d_per_head = dyn ? nch / (int) dyn->ne[1] : 1;
            const int64_t dyn_s1 = dyn ? dyn->nb[1]/sizeof(float) : 0;
            const int64_t dyn_s2 = dyn ? dyn->nb[2]/sizeof(float) : 0;

            const bool direct = !inkling2_overlap(args.dst, cur) && !inkling2_overlap(args.dst, past) &&
                                !inkling2_overlap(args.dst, w) && (!dyn || !inkling2_overlap(args.dst, dyn)) &&
                                (!residual || inkling2_same_or_disjoint(args.dst, residual));
            float * dd = (float *) (direct ? args.dst->data : res->data);

#define INKLING2_CONV_LAUNCH(HR, NC, HD) \
            inkling2_conv_kernel<HR, NC, HD>(q, pd, cd, wd, rd, yd, d_per_head, dyn_s1, dyn_s2, dd, \
                n_col, nc, nch, n_tok, n_seq, past_c, past_s, cur_t, cur_s, w_c, res_t, dst_t, scale)

            if (dyn) {
                if (residual) {
                    if (nc == 4) { INKLING2_CONV_LAUNCH(true,  4, true); } else { INKLING2_CONV_LAUNCH(true,  0, true); }
                } else {
                    if (nc == 4) { INKLING2_CONV_LAUNCH(false, 4, true); } else { INKLING2_CONV_LAUNCH(false, 0, true); }
                }
            } else {
                if (residual) {
                    if (nc == 4) { INKLING2_CONV_LAUNCH(true,  4, false); } else { INKLING2_CONV_LAUNCH(true,  0, false); }
                } else {
                    if (nc == 4) { INKLING2_CONV_LAUNCH(false, 4, false); } else { INKLING2_CONV_LAUNCH(false, 0, false); }
                }
            }
#undef INKLING2_CONV_LAUNCH
            inkling2_conv_state_kernel(q, pd, cd, ed, n_col, nch, n_tok, n_seq,
                past_c, past_s, cur_t, cur_s, cell_s);

            if (!direct && args.dst->data != res->data) {
                q->memcpy(args.dst->data, res->data, ggml_nbytes(args.dst));
            }
        } break;

        default: GGML_ABORT("fatal error");
    }
}
