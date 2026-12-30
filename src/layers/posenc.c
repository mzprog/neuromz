/* posenc.c — position encoding, a building block of a decoder-only
 * Transformer (with layernorm.c, ffn.c, transformer.c and attention.c).
 * Every layer works on [B, T, D].
 *
 * posenc        y_t = x_t + P[offset + t]
 *               learned: P [max_len, D] is a parameter (starts ~N(0, 0.02²));
 *               sinusoidal: P[t][2i] = sin(t/10000^(2i/D)),
 *                           P[t][2i+1] = cos(t/10000^(2i/D)), fixed.
 *               ∂L/∂x = ∂L/∂y;  ∂L/∂P[offset+t] += Σ_b ∂L/∂y_t.
 *               Without it attention has no idea of order: a weighted sum
 *               does not care where a value came from. */
#include "internal.h"
#include "transformer_parts.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ================================================================ posenc */

/* pos_layer is in transformer_parts.h (the tied output reads its length) */

const char *nmz_posenc_name(nmz_posenc k) {
    return k == NMZ_POS_LEARNED ? "learned" : k == NMZ_POS_SINUSOIDAL ? "sinusoidal" : "?";
}

static nmz_status pos_setup(nmz_layer *l, int in_rank, const int64_t *in_shape, int *out_rank, int64_t *out_shape) {
    pos_layer *p = l->self;
    int64_t s2[2], t, i;
    nmz_status s;
    if ((s = need_rank2(in_rank, "posenc")) != NMZ_OK) return s;
    p->D = in_shape[1];
    s2[0] = p->max_len;
    s2[1] = p->D;
    if ((s = nmz_tensor_init(&p->P, 2, s2)) != NMZ_OK) return s;
    if (p->kind == NMZ_POS_LEARNED && (s = nmz__tensor_shape_only(&p->dP, 2, s2)) != NMZ_OK) return s;
    if (p->kind == NMZ_POS_SINUSOIDAL) {
        float *P = nmz__hw(&p->P);
        for (t = 0; P && t < p->max_len; t++) /* (measuring: nothing to write) */
            for (i = 0; i < p->D; i++) {
                double freq = pow(10000.0, -(double)(i - i % 2) / (double)p->D); /* 1/10000^(2k/D), columns 2k, 2k+1 */
                P[t * p->D + i] = (float)(i % 2 ? cos((double)t * freq) : sin((double)t * freq));
            }
    }
    *out_rank = 2;
    out_shape[0] = in_shape[0];
    out_shape[1] = p->D;
    return NMZ_OK;
}

static nmz_status pos_init(nmz_layer *l, nmz_rng *rng, const nmz_layer *next) {
    pos_layer *p = l->self;
    int64_t i;
    (void)next;
    if (p->kind == NMZ_POS_LEARNED) { /* small: positions start as a hint, tokens dominate (GPT-2 uses 0.01–0.02) */
        float *P = nmz__hw(&p->P);
        for (i = 0; i < p->P.size; i++) P[i] = (float)(0.02 * nmz_rng_normal(rng));
    }
    return NMZ_OK;
}

/* The CPU kernels (the reference loops). */
nmz_status nmz__cpu_posenc_forward(const nmz_backend *be, int64_t B, int64_t T, int64_t D, const int64_t *off,
                                   const float *x, const float *P, float *y) {
    int64_t b, t, k;
    (void)be;
    for (b = 0; b < B; b++)
        for (t = 0; t < T; t++) {
            const float *xt = x + (b * T + t) * D, *pt = P + (off[b] + t) * D;
            float *yt = y + (b * T + t) * D;
            for (k = 0; k < D; k++) yt[k] = xt[k] + pt[k];
        }
    return NMZ_OK;
}

nmz_status nmz__cpu_posenc_backward(const nmz_backend *be, int64_t B, int64_t T, int64_t D, const int64_t *off,
                                    const float *dy, float *dP) {
    int64_t b, t, k;
    (void)be;
    for (b = 0; b < B; b++)
        for (t = 0; t < T; t++) {
            const float *g = dy + (b * T + t) * D;
            float *dp = dP + (off[b] + t) * D;
            for (k = 0; k < D; k++) dp[k] += g[k];
        }
    return NMZ_OK;
}

static nmz_status pos_forward(nmz_layer *l, const nmz_tensor *x, nmz_tensor *y, const nmz_ctx *ctx) {
    pos_layer *p = l->self;
    const nmz_backend *be = ctx->backend;
    const int64_t B = x->shape[0], T = x->shape[1], D = p->D;
    int64_t b, shape[2];
    const float *px, *pP;
    float *py;
    nmz_status s;
    if (B > p->n_off) {
        int64_t *o = realloc(p->off, nmz__mul_sat((size_t)B, sizeof *o));
        if (!o) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        p->off = o;
        p->n_off = B;
    }
    {
        const int64_t *st = ctx->carry && p->state.size == 2 * B ? NMZ__CPOS(nmz__hr(&p->state)) : NULL;
        for (b = 0; b < B; b++) {
            p->off[b] = st ? st[b] : 0;
            if (p->off[b] + T > p->max_len)
                return nmz__fail(NMZ_ERR_SHAPE, "%" PRId64 " positions do not fit the context window of %" PRId64
                                                " (posenc max_len)", p->off[b] + T, p->max_len);
        }
    }
    px = nmz__r(be, x);
    pP = nmz__r(be, &p->P);
    py = nmz__w(be, y);
    if (!px || !pP || !py) return nmz__op_failed();
    if ((s = be->posenc_forward(be, B, T, D, p->off, px, pP, py)) != NMZ_OK) return s;
    if (ctx->carry) {
        int64_t *st;
        shape[0] = B;
        shape[1] = 1;
        if ((s = nmz__pos_reshape(&p->state, 2, shape)) != NMZ_OK) return s;
        if (!(st = NMZ__POS(nmz__hw(&p->state)))) return nmz__op_failed();
        for (b = 0; b < B; b++) st[b] = p->off[b] + T;
    }
    if (NMZ_TRACING(ctx)) {
        shape[0] = T;
        shape[1] = D;
        if ((s = nmz_tensor_reshape(&p->tmp, 2, shape)) != NMZ_OK) return s;
        memcpy(nmz__hw(&p->tmp), nmz__hr(&p->P) + p->off[0] * D, (size_t)(T * D) * sizeof(float));
        {
            nmz_trace_scalar sc[2] = {{"offset", (double)p->off[0]}, {"max_len", (double)p->max_len}};
            nmz_trace_item it[3] = {{"x", x}, {"P", &p->tmp}, {"y", y}};
            nmz_trace_emit(ctx, NMZ_TRACE_FORWARD, "posenc", nmz_posenc_name(p->kind), 2, sc, 3, it);
        }
    }
    return NMZ_OK;
}

static nmz_status pos_backward(nmz_layer *l, const nmz_tensor *x, const nmz_tensor *y, const nmz_tensor *dy,
                               nmz_tensor *dx, const nmz_ctx *ctx) {
    pos_layer *p = l->self;
    const nmz_backend *be = ctx->backend;
    const int64_t B = x->shape[0], T = x->shape[1], D = p->D;
    nmz_status s;
    (void)y;
    if (dx && (s = copy_all(be, dy, dx)) != NMZ_OK) return s;
    if (p->kind == NMZ_POS_LEARNED) {
        const float *pdy = nmz__r(be, dy);
        float *pdP = nmz__u(be, &p->dP);
        if (!pdy || !pdP) return nmz__op_failed();
        if ((s = be->posenc_backward(be, B, T, D, p->off, pdy, pdP)) != NMZ_OK) return s;
    }
    if (NMZ_TRACING(ctx)) {
        nmz_trace_item it[3] = {{"dL/dy", dy}, {"dL/dP", &p->dP}, {"dL/dx", dx}};
        if (p->kind == NMZ_POS_LEARNED)
            nmz_trace_emit(ctx, NMZ_TRACE_BACKWARD, "posenc", nmz_posenc_name(p->kind), 0, NULL, dx ? 3 : 2, it);
        else {
            it[1] = it[2];
            nmz_trace_emit(ctx, NMZ_TRACE_BACKWARD, "posenc", nmz_posenc_name(p->kind), 0, NULL, dx ? 2 : 1, it);
        }
    }
    return NMZ_OK;
}

static int pos_param_count(const nmz_layer *l) { return ((const pos_layer *)l->self)->kind == NMZ_POS_LEARNED; }

static nmz_param pos_param(nmz_layer *l, int i) {
    pos_layer *p = l->self;
    nmz_param none = {NULL, NULL, NULL};
    return i == 0 && p->kind == NMZ_POS_LEARNED ? mkparam("P", &p->P, &p->dP) : none;
}

static nmz_status pos_save(const nmz_layer *l, nmz_writer *w) {
    const pos_layer *p = l->self;
    nmz_write_u32(w, (uint32_t)p->kind);
    return nmz_write_size(w, p->max_len);
}

static nmz_status pos_load(nmz_layer **out, nmz_reader *r) {
    uint32_t kind = 0;
    int64_t len = 0;
    nmz_read_u32(r, &kind);
    if (nmz_read_size(r, &len) != NMZ_OK) return r->err;
    if (kind >= NMZ_POS_COUNT || len == 0) return nmz__fail(NMZ_ERR_FORMAT, "corrupt posenc config");
    *out = nmz_layer_posenc((nmz_posenc)kind, len);
    return *out ? NMZ_OK : NMZ_ERR_NOMEM;
}

static void pos_describe(const nmz_layer *l, char *buf, size_t n) {
    const pos_layer *p = l->self;
    snprintf(buf, n, "posenc %s (context %" PRId64 ", %" PRId64 " features)", nmz_posenc_name(p->kind), p->max_len,
             p->D);
}

static nmz_tensor *pos_state(nmz_layer *l) { return &((pos_layer *)l->self)->state; }

static void pos_destroy(nmz_layer *l) {
    pos_layer *p = l->self;
    if (!p) return;
    nmz_tensor_free(&p->P);
    nmz_tensor_free(&p->dP);
    nmz_tensor_free(&p->state);
    nmz_tensor_free(&p->tmp);
    free(p->off);
    free(p);
}

static int pos_buffers(nmz_layer *l, nmz_tensor **out, int max) {
    pos_layer *p = l->self;
    nmz_tensor *all[] = {&p->state, &p->tmp};
    return nmz__list(out, max, (int)(sizeof all / sizeof all[0]), all);
}

/* carried: the offsets; traced, the positions' rows of the table (on the host, read there) and the events */
static void pos_memory(nmz_layer *l, int64_t rows, int64_t T, int training, nmz_memory_plan *p) {
    pos_layer *q = l->self;
    const char *name = nmz_posenc_name(q->kind);
    const size_t td = nmz__mul_sat((size_t)T, (size_t)q->D); /* (T: up to the context, or the caller's rows) */
    nmz__plan_item it[3];
    int64_t shape[2];
    int n = 0;
    shape[0] = rows;
    shape[1] = 2; /* (positions: two floats each) */
    if (nmz__plan_carry(p)) nmz_plan_tensor(p, &q->state, 2, shape);
    if (!nmz__plan_traced(p)) return;
    nmz__plan_host(p, &q->P, (size_t)q->P.size);
    nmz__plan_host(p, &q->tmp, td);
    it[0] = nmz__plan_io(p, "x", NMZ__IO_X);
    it[1] = nmz__plan_it("P", &q->tmp, td);
    it[2] = nmz__plan_io(p, "y", NMZ__IO_Y);
    nmz__plan_event(p, NMZ_TRACE_FORWARD, "posenc", name, 0, 3, it);
    if (!training) return;
    it[n++] = nmz__plan_io(p, "dL/dy", NMZ__IO_DY);
    if (q->kind == NMZ_POS_LEARNED) it[n++] = nmz__plan_it("dL/dP", &q->dP, (size_t)q->P.size);
    if (nmz__plan_has_dx(p)) it[n++] = nmz__plan_io(p, "dL/dx", NMZ__IO_DX);
    nmz__plan_event(p, NMZ_TRACE_BACKWARD, "posenc", name, 0, n, it);
}

const nmz_layer_ops nmz__posenc_ops = {"posenc",        pos_setup, pos_init,     pos_forward, pos_backward,
                                       pos_param_count, pos_param, pos_save,     pos_load,    pos_describe,
                                       pos_destroy,     pos_state, NMZ_LAYER_NO_DECAY | NMZ_LAYER_BACKEND, NULL,
                                       pos_buffers,     pos_memory};

/* the positions it numbers (a text branch's length) */
int64_t nmz__posenc_length(const nmz_layer *l) {
    return l && l->ops == &nmz__posenc_ops ? ((const pos_layer *)l->self)->max_len : 0;
}

nmz_layer *nmz_layer_posenc(nmz_posenc kind, int64_t max_len) {
    pos_layer *p;
    nmz_layer *l;
    if ((int)kind < 0 || kind >= NMZ_POS_COUNT || max_len < 1) {
        nmz__fail(NMZ_ERR_ARG, "posenc needs a kind (learned/sinusoidal) and a context length of 1 or more");
        return NULL;
    }
    p = calloc(1, sizeof *p);
    if (!p) {
        nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        return NULL;
    }
    p->kind = kind;
    p->max_len = max_len;
    l = nmz_layer_alloc(&nmz__posenc_ops, p);
    if (!l) free(p);
    return l;
}
