/* ffn.c — the position-wise feed-forward layer of a Transformer. Every
 * layer works on [B, T, D].
 *
 * ffn           z = x·W1 + b1, a = act(z) (gelu or relu), y = a·W2 + b2,
 *               applied to every position on its own. */
#include "internal.h"
#include "transformer_parts.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* =================================================================== ffn */

/* ffn_layer is in transformer_parts.h (the block reads it) */

static nmz_status ffn_setup(nmz_layer *l, int in_rank, const int64_t *in_shape, int *out_rank, int64_t *out_shape) {
    ffn_layer *f = l->self;
    int64_t s2[2];
    nmz_status s;
    if ((s = need_rank2(in_rank, "ffn")) != NMZ_OK) return s;
    f->D = in_shape[1];
    f->F = f->F_req ? f->F_req : nmz__mul64(4, f->D);
    if (f->F < 0) /* (the default hidden size, 4 x features, past int64_t) */
        return nmz__fail(NMZ_ERR_ARG, "ffn: 4 x %" PRId64 " features is too many to count (give the hidden size)",
                         f->D);
    s2[0] = f->D;
    s2[1] = f->F;
    if ((s = nmz_tensor_init(&f->W1, 2, s2)) != NMZ_OK || (s = nmz__tensor_shape_only(&f->dW1, 2, s2)) != NMZ_OK) return s;
    s2[0] = f->F;
    s2[1] = f->D;
    if ((s = nmz_tensor_init(&f->W2, 2, s2)) != NMZ_OK || (s = nmz__tensor_shape_only(&f->dW2, 2, s2)) != NMZ_OK) return s;
    if ((s = nmz_tensor_init(&f->b1, 1, &f->F)) != NMZ_OK || (s = nmz__tensor_shape_only(&f->db1, 1, &f->F)) != NMZ_OK ||
        (s = nmz_tensor_init(&f->b2, 1, &f->D)) != NMZ_OK || (s = nmz__tensor_shape_only(&f->db2, 1, &f->D)) != NMZ_OK)
        return s;
    *out_rank = 2;
    out_shape[0] = in_shape[0];
    out_shape[1] = f->D;
    return NMZ_OK;
}

static nmz_status ffn_init(nmz_layer *l, nmz_rng *rng, const nmz_layer *next) {
    ffn_layer *f = l->self;
    (void)next;
    /* He before relu, Glorot otherwise; W2 feeds the residual sum: Glorot */
    uniform(&f->W1, f->act == NMZ_ACT_RELU ? sqrt(6.0 / (double)f->D) : sqrt(6.0 / (double)(f->D + f->F)), rng);
    uniform(&f->W2, sqrt(6.0 / (double)(f->D + f->F)), rng);
    nmz_tensor_zero(&f->b1);
    nmz_tensor_zero(&f->b2);
    return NMZ_OK;
}

static nmz_status ffn_forward(nmz_layer *l, const nmz_tensor *x, nmz_tensor *y, const nmz_ctx *ctx) {
    ffn_layer *f = l->self;
    const nmz_backend *be = ctx->backend;
    const int64_t B = x->shape[0], T = x->shape[1], rows = B * T;
    int64_t shape[3];
    const float *px, *pW1, *pb1, *pW2, *pb2;
    float *pz, *pa, *py;
    nmz_status s;
    shape[0] = B;
    shape[1] = T;
    shape[2] = f->F;
    if ((s = nmz_tensor_reshape(&f->z, 3, shape)) != NMZ_OK || (s = nmz_tensor_reshape(&f->a, 3, shape)) != NMZ_OK)
        return s;
    px = nmz__r(be, x);
    pW1 = nmz__r(be, &f->W1);
    pb1 = nmz__r(be, &f->b1);
    pW2 = nmz__r(be, &f->W2);
    pb2 = nmz__r(be, &f->b2);
    pz = nmz__w(be, &f->z);
    pa = nmz__w(be, &f->a);
    py = nmz__w(be, y);
    if (!px || !pW1 || !pb1 || !pW2 || !pb2 || !pz || !pa || !py) return nmz__op_failed();
    if ((s = be->gemm(be, 0, rows, f->F, f->D, px, f->D, pW1, f->F, pz, f->F)) != NMZ_OK ||
        (s = be->add_bias(be, (size_t)rows, f->F, pz, pb1)) != NMZ_OK ||
        (s = be->act_forward(be, f->act, 0.0f, (size_t)f->z.size, pz, pa)) != NMZ_OK ||
        (s = be->gemm(be, 0, rows, f->D, f->F, pa, f->F, pW2, f->D, py, f->D)) != NMZ_OK ||
        (s = be->add_bias(be, (size_t)rows, f->D, py, pb2)) != NMZ_OK)
        return s;
    if (NMZ_TRACING(ctx)) {
        nmz_trace_item it[6] = {{"x", x}, {"W1", &f->W1}, {"z", &f->z}, {"a", &f->a}, {"W2", &f->W2}, {"y", y}};
        nmz_trace_emit(ctx, NMZ_TRACE_FORWARD, "ffn", NULL, 0, NULL, 6, it);
    }
    return NMZ_OK;
}

static nmz_status ffn_backward(nmz_layer *l, const nmz_tensor *x, const nmz_tensor *y, const nmz_tensor *dy,
                               nmz_tensor *dx, const nmz_ctx *ctx) {
    ffn_layer *f = l->self;
    const nmz_backend *be = ctx->backend;
    const int64_t rows = x->shape[0] * x->shape[1];
    const float *px, *pdy, *pa, *pz, *pW1, *pW2;
    float *pdW1, *pdb1, *pdW2, *pdb2, *pdz, *pdx = NULL;
    nmz_status s;
    (void)y;
    if (f->z.size != rows * f->F) return nmz__fail(NMZ_ERR_STATE, "ffn: backward without a matching forward");
    if ((s = nmz__transient(ctx, &f->dz, f->z.rank, f->z.shape, NMZ__WS_FFN_DZ)) != NMZ_OK) return s; /* 212 */
    px = nmz__r(be, x);
    pdy = nmz__r(be, dy);
    pa = nmz__r(be, &f->a);
    pz = nmz__r(be, &f->z);
    pW1 = nmz__r(be, &f->W1);
    pW2 = nmz__r(be, &f->W2);
    pdW1 = nmz__u(be, &f->dW1);
    pdb1 = nmz__u(be, &f->db1);
    pdW2 = nmz__u(be, &f->dW2);
    pdb2 = nmz__u(be, &f->db2);
    pdz = nmz__w(be, &f->dz);
    if (dx) pdx = nmz__w(be, dx);
    if (!px || !pdy || !pa || !pz || !pW1 || !pW2 || !pdW1 || !pdb1 || !pdW2 || !pdb2 || !pdz || (dx && !pdx))
        return nmz__op_failed();
    if ((s = be->gemm(be, NMZ_MM_TRANS_A | NMZ_MM_ACCUMULATE, f->F, f->D, rows, pa, f->F, pdy, f->D, pdW2, f->D)) !=
            NMZ_OK ||
        (s = be->colsum_add(be, (size_t)rows, f->D, pdy, pdb2)) != NMZ_OK)
        return s;
    if ((s = be->gemm(be, NMZ_MM_TRANS_B, rows, f->F, f->D, pdy, f->D, pW2, f->D, pdz, f->F)) != NMZ_OK) return s;
    if (NMZ_TRACING(ctx)) { /* dz holds ∂L/∂a for a moment */
        nmz_trace_item it[2] = {{"dL/dy", dy}, {"dL/da", &f->dz}};
        nmz_trace_emit(ctx, NMZ_TRACE_BACKWARD, "ffn", NULL, 0, NULL, 2, it);
        if (!(pdz = nmz__u(be, &f->dz))) return nmz__op_failed(); /* the trace may have moved it to the host */
    }
    if ((s = be->act_backward(be, f->act, 0.0f, (size_t)f->dz.size, pz, pdz, pdz, NULL)) != NMZ_OK) return s;
    if ((s = be->gemm(be, NMZ_MM_TRANS_A | NMZ_MM_ACCUMULATE, f->D, f->F, rows, px, f->D, pdz, f->F, pdW1, f->F)) !=
            NMZ_OK ||
        (s = be->colsum_add(be, (size_t)rows, f->F, pdz, pdb1)) != NMZ_OK)
        return s;
    if (dx && (s = be->gemm(be, NMZ_MM_TRANS_B, rows, f->D, f->F, pdz, f->F, pW1, f->F, pdx, f->D)) != NMZ_OK) return s;
    if (NMZ_TRACING(ctx)) {
        nmz_trace_item it[2] = {{"dL/dz", &f->dz}, {"dL/dx", dx}};
        nmz_trace_emit(ctx, NMZ_TRACE_BACKWARD, "ffn", NULL, 0, NULL, dx ? 2 : 1, it);
    }
    return NMZ_OK;
}

static int ffn_param_count(const nmz_layer *l) {
    (void)l;
    return 4;
}

static nmz_param ffn_param(nmz_layer *l, int i) {
    ffn_layer *f = l->self;
    nmz_param none = {NULL, NULL, NULL};
    switch (i) {
    case 0: return mkparam("W1", &f->W1, &f->dW1);
    case 1: return mkparam("b1", &f->b1, &f->db1);
    case 2: return mkparam("W2", &f->W2, &f->dW2);
    case 3: return mkparam("b2", &f->b2, &f->db2);
    default: return none;
    }
}

nmz_act nmz__ffn_act(const nmz_layer *l) { return l && l->ops == &nmz__ffn_ops ? ((const ffn_layer *)l->self)->act : NMZ_ACT_LINEAR; }

static nmz_status ffn_save(const nmz_layer *l, nmz_writer *w) {
    const ffn_layer *f = l->self;
    nmz_write_size(w, f->F_req);
    return nmz_write_u32(w, (uint32_t)f->act);
}

static nmz_status ffn_load(nmz_layer **out, nmz_reader *r) {
    int64_t F = 0;
    uint32_t act = 0;
    nmz_read_size(r, &F);
    if (nmz_read_u32(r, &act) != NMZ_OK) return r->err;
    if (act >= NMZ_ACT_COUNT || act == NMZ_ACT_SOFTMAX) return nmz__fail(NMZ_ERR_FORMAT, "corrupt ffn config");
    *out = nmz_layer_ffn(F, (nmz_act)act);
    return *out ? NMZ_OK : NMZ_ERR_NOMEM;
}

static void ffn_describe(const nmz_layer *l, char *buf, size_t n) {
    const ffn_layer *f = l->self;
    snprintf(buf, n, "ffn %" PRId64 "->%" PRId64 "->%" PRId64 " (%s)", f->D, f->F, f->D, nmz_act_name(f->act));
}

static void ffn_destroy(nmz_layer *l) {
    ffn_layer *f = l->self;
    nmz_tensor *all[] = {&f->W1, &f->b1, &f->W2, &f->b2, &f->dW1, &f->db1, &f->dW2, &f->db2, &f->z, &f->a, &f->dz};
    size_t i;
    if (!f) return;
    for (i = 0; i < sizeof all / sizeof all[0]; i++) nmz_tensor_free(all[i]);
    free(f);
}

static int ffn_buffers(nmz_layer *l, nmz_tensor **out, int max) {
    ffn_layer *f = l->self;
    nmz_tensor *all[] = {&f->z, &f->a, &f->dz};
    return nmz__list(out, max, (int)(sizeof all / sizeof all[0]), all);
}

static void ffn_memory(nmz_layer *l, int64_t rows, int64_t T, int training, nmz_memory_plan *p) {
    ffn_layer *f = l->self;
    const int64_t r = plan_mul(rows, T), D = f->D, F = f->F;
    const size_t rf = nmz__mul_sat((size_t)r, (size_t)F);
    int64_t shape[3];
    shape[0] = rows;
    shape[1] = T;
    shape[2] = F;
    nmz_plan_tensor(p, &f->z, 3, shape);
    nmz_plan_tensor(p, &f->a, 3, shape);
    nmz_plan_gemm(p, 0, r, F, D, D, F, F);
    nmz_plan_gemm(p, 0, r, D, F, F, D, D);
    if (nmz__plan_traced(p)) {
        nmz__plan_item it[6];
        it[0] = nmz__plan_io(p, "x", NMZ__IO_X);
        it[1] = nmz__plan_param("W1", &f->W1);
        it[2] = nmz__plan_it("z", &f->z, rf);
        it[3] = nmz__plan_it("a", &f->a, rf);
        it[4] = nmz__plan_param("W2", &f->W2);
        it[5] = nmz__plan_io(p, "y", NMZ__IO_Y);
        nmz__plan_event(p, NMZ_TRACE_FORWARD, "ffn", "", 0, 6, it);
    }
    if (!training) return;
    nmz__plan_transient(p, &f->dz, 3, shape, NMZ__WS_FFN_DZ);
    nmz_plan_gemm(p, NMZ_MM_TRANS_A | NMZ_MM_ACCUMULATE, F, D, r, F, D, D);
    nmz_plan_gemm(p, NMZ_MM_TRANS_B, r, F, D, D, D, F);
    nmz_plan_gemm(p, NMZ_MM_TRANS_A | NMZ_MM_ACCUMULATE, D, F, r, D, F, F);
    nmz_plan_gemm(p, NMZ_MM_TRANS_B, r, D, F, F, F, D);
    if (nmz__plan_traced(p)) { /* ∂L/∂a, then ∂L/∂z in the same buffer */
        nmz__plan_item it[2];
        it[0] = nmz__plan_io(p, "dL/dy", NMZ__IO_DY);
        it[1] = nmz__plan_it("dL/da", &f->dz, rf);
        nmz__plan_event(p, NMZ_TRACE_BACKWARD, "ffn", "", 0, 2, it);
        it[0] = nmz__plan_it("dL/dz", &f->dz, rf);
        it[1] = nmz__plan_io(p, "dL/dx", NMZ__IO_DX);
        nmz__plan_event(p, NMZ_TRACE_BACKWARD, "ffn", "", 0, nmz__plan_has_dx(p) ? 2 : 1, it);
    }
}

const nmz_layer_ops nmz__ffn_ops = {"ffn",           ffn_setup, ffn_init, ffn_forward, ffn_backward,
                                    ffn_param_count, ffn_param, ffn_save, ffn_load,    ffn_describe,
                                    ffn_destroy,     NULL,      NMZ_LAYER_BACKEND, NULL,
                                    ffn_buffers,     ffn_memory};

nmz_layer *nmz_layer_ffn(int64_t hidden, nmz_act act) {
    ffn_layer *f;
    nmz_layer *l;
    if (hidden < 0 || (int)act < 0 || act >= NMZ_ACT_COUNT || act == NMZ_ACT_SOFTMAX) {
        nmz__fail(NMZ_ERR_ARG, "ffn needs a hidden size >= 0 (0 = 4 x features) and an element-wise activation");
        return NULL;
    }
    f = calloc(1, sizeof *f);
    if (!f) {
        nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        return NULL;
    }
    f->F_req = f->F = hidden;
    f->act = act;
    l = nmz_layer_alloc(&nmz__ffn_ops, f);
    if (!l) free(f);
    return l;
}
