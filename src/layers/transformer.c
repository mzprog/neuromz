/* transformer.c — the pre-LN Transformer block and the tied output (the
 * other building blocks: posenc.c, layernorm.c, ffn.c, attention.c).
 * Every layer works on [B, T, D].
 *
 * block         pre-LayerNorm Transformer block, one composite layer that
 *               owns four sub-layers and calls them through their ops:
 *                   h = x + dropout(attention(LN1(x)))
 *                   y = h + dropout(ffn(LN2(h)))
 *               backward: ∂L/∂h = ∂L/∂y + (back through ffn and LN2)
 *                         ∂L/∂x = ∂L/∂h + (back through attention and LN1)
 *               The "+ ∂L/∂y" and "+ ∂L/∂h" terms are the residual path:
 *               the gradient reaches every block unchanged, whatever the
 *               sub-layers do. That is why the blocks are pre-LN: post-LN
 *               would put a normalisation on that path at every block.
 *
 * tied_output   z = x·Eᵀ + b where E is the embedding matrix [V, D]: the
 *               same parameter turns characters into vectors at the bottom
 *               and vectors into character scores at the top.
 *               ∂L/∂E += ∂L/∂zᵀ·x (added to the embedding's own gradient),
 *               ∂L/∂x = ∂L/∂z·E. */
#include "internal.h"
#include "transformer_parts.h"

#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ================================================================= block */

enum { SUB_LN1, SUB_ATTN, SUB_LN2, SUB_FFN, N_SUB };
static const char *const k_role[N_SUB] = {"ln1", "attn", "ln2", "ffn"};
static const char *const k_block_names[12] = {"ln1.g",     "ln1.b", "attn.W_qkv", "attn.b_qkv", "attn.W_o", "attn.b_o",
                                              "ln2.g",     "ln2.b", "ffn.W1",     "ffn.b1",     "ffn.W2",   "ffn.b2"};

typedef struct block_layer {
    nmz_layer *sub[N_SUB];
    float rate; /* residual dropout */
    nmz_tensor a1, o1, r1, h, a2, o2, r2, m1, m2; /* [B, T, D] each */
    nmz_tensor d_o, d_a, d_h, d_x;
} block_layer;

/* Sub-layer trace events reach the net's callback with `detail` = their
 * role in the block ("ln1", "attn", "ln2", "ffn"). */
typedef struct relay {
    nmz_trace_fn fn;
    void *user;
    const char *role;
} relay;

static void relay_fn(const nmz_trace_event *ev, void *user) {
    const relay *r = user;
    nmz_trace_event e = *ev;
    e.detail = r->role;
    r->fn(&e, r->user);
}

static nmz_ctx sub_ctx(const nmz_ctx *ctx, relay *r, int k) {
    nmz_ctx c = *ctx;
    if (ctx->trace) {
        r->fn = ctx->trace;
        r->user = ctx->trace_user;
        r->role = k_role[k];
        c.trace = relay_fn;
        c.trace_user = r;
    }
    return c;
}

static nmz_status sub_setup(nmz_layer *sub, int rank, const int64_t *shape) {
    sub->in_rank = rank;
    memcpy(sub->in_shape, shape, sizeof *shape * (size_t)rank);
    return sub->ops->setup(sub, rank, shape, &sub->out_rank, sub->out_shape);
}

static nmz_status block_setup(nmz_layer *l, int in_rank, const int64_t *in_shape, int *out_rank, int64_t *out_shape) {
    block_layer *k = l->self;
    int i;
    nmz_status s;
    if ((s = need_rank2(in_rank, "block")) != NMZ_OK) return s;
    for (i = 0; i < N_SUB; i++)
        if ((s = sub_setup(k->sub[i], in_rank, in_shape)) != NMZ_OK) return s;
    *out_rank = 2;
    out_shape[0] = in_shape[0];
    out_shape[1] = in_shape[1];
    return NMZ_OK;
}

static nmz_status block_init(nmz_layer *l, nmz_rng *rng, const nmz_layer *next) {
    block_layer *k = l->self;
    int i;
    nmz_status s;
    for (i = 0; i < N_SUB; i++)
        if ((s = k->sub[i]->ops->init_params(k->sub[i], rng, i + 1 < N_SUB ? k->sub[i + 1] : next)) != NMZ_OK) return s;
    return NMZ_OK;
}

/* r = o ⊙ mask (training with dropout) or o */
static nmz_status residual_dropout(const nmz_tensor *o, nmz_tensor *mask, nmz_tensor *r, float rate,
                                   const nmz_ctx *ctx) {
    const nmz_backend *be = ctx->backend;
    nmz_status s;
    if (ctx->training && rate > 0.0f) {
        const float *po = nmz__r(be, o);
        float *pm = nmz__w(be, mask), *pr = nmz__w(be, r);
        if (!po || !pm || !pr) return nmz__op_failed();
        if ((s = be->dropout_mask(be, (size_t)o->size, rate, ctx->rng, pm)) != NMZ_OK) return s;
        return be->mul(be, (size_t)o->size, po, pm, pr);
    }
    if ((s = copy_all(be, o, r)) != NMZ_OK) return s;
    mask->size = 0; /* marks "no mask" for backward */
    return NMZ_OK;
}

/* out = a + b in the backend's memory */
static nmz_status add_t(const nmz_backend *be, const nmz_tensor *a, const nmz_tensor *b, nmz_tensor *out) {
    const float *pa = nmz__r(be, a), *pb = nmz__r(be, b);
    float *po = out == a || out == b ? nmz__u(be, out) : nmz__w(be, out);
    if (!pa || !pb || !po) return nmz__op_failed();
    return be->add(be, (size_t)a->size, pa, pb, po);
}

/* out = a ⊙ mask, or a when there is no mask */
static nmz_status masked(const nmz_backend *be, const nmz_tensor *a, const nmz_tensor *mask, nmz_tensor *out) {
    const float *pa, *pm;
    float *po;
    if (!mask->size) return copy_all(be, a, out);
    pa = nmz__r(be, a);
    pm = nmz__r(be, mask);
    po = nmz__w(be, out);
    if (!pa || !pm || !po) return nmz__op_failed();
    return be->mul(be, (size_t)a->size, pa, pm, po);
}

static nmz_status block_forward(nmz_layer *l, const nmz_tensor *x, nmz_tensor *y, const nmz_ctx *ctx) {
    block_layer *k = l->self;
    /* without dropout (rate 0, or not training) the residual adds the sub-layers' outputs as they are: no
     * copies r1, r2 to keep and no masks (the same numbers: a copy is exact) */
    const int drop = ctx->training && k->rate > 0.0f;
    nmz_tensor *bufs[] = {&k->a1, &k->o1, &k->h, &k->a2, &k->o2, &k->r1, &k->r2, &k->m1, &k->m2};
    relay rl;
    nmz_ctx c;
    size_t i;
    nmz_status s;
    for (i = 0; i < (drop ? 9u : 5u); i++) /* the last four only with dropout */
        if ((s = shape_like(bufs[i], x)) != NMZ_OK) return s;
    c = sub_ctx(ctx, &rl, SUB_LN1);
    if ((s = k->sub[SUB_LN1]->ops->forward(k->sub[SUB_LN1], x, &k->a1, &c)) != NMZ_OK) return s;
    c = sub_ctx(ctx, &rl, SUB_ATTN);
    if ((s = k->sub[SUB_ATTN]->ops->forward(k->sub[SUB_ATTN], &k->a1, &k->o1, &c)) != NMZ_OK) return s;
    if (drop && (s = residual_dropout(&k->o1, &k->m1, &k->r1, k->rate, ctx)) != NMZ_OK) return s;
    if (!drop) { /* an empty m1 marks "no mask" for backward */
        nmz_tensor_free(&k->m1);
        nmz_tensor_free(&k->r1);
    }
    if ((s = add_t(ctx->backend, x, drop ? &k->r1 : &k->o1, &k->h)) != NMZ_OK) return s;
    c = sub_ctx(ctx, &rl, SUB_LN2);
    if ((s = k->sub[SUB_LN2]->ops->forward(k->sub[SUB_LN2], &k->h, &k->a2, &c)) != NMZ_OK) return s;
    c = sub_ctx(ctx, &rl, SUB_FFN);
    if ((s = k->sub[SUB_FFN]->ops->forward(k->sub[SUB_FFN], &k->a2, &k->o2, &c)) != NMZ_OK) return s;
    if (drop && (s = residual_dropout(&k->o2, &k->m2, &k->r2, k->rate, ctx)) != NMZ_OK) return s;
    if (!drop) {
        nmz_tensor_free(&k->m2);
        nmz_tensor_free(&k->r2);
    }
    if ((s = add_t(ctx->backend, &k->h, drop ? &k->r2 : &k->o2, y)) != NMZ_OK) return s;
    if (NMZ_TRACING(ctx)) {
        nmz_trace_scalar sc[1] = {{"dropout", k->rate}};
        nmz_trace_item it[5] = {{"x", x}, {"attn_out", drop ? &k->r1 : &k->o1}, {"h", &k->h},
                                {"ffn_out", drop ? &k->r2 : &k->o2}, {"y", y}};
        nmz_trace_emit(ctx, NMZ_TRACE_FORWARD, "block", NULL, 1, sc, 5, it);
    }
    return NMZ_OK;
}

static nmz_status block_backward(nmz_layer *l, const nmz_tensor *x, const nmz_tensor *y, const nmz_tensor *dy,
                                 nmz_tensor *dx, const nmz_ctx *ctx) {
    block_layer *k = l->self;
    const nmz_backend *be = ctx->backend;
    /* without masks (no dropout in the forward) the gradients reach the sub-layers as they are: no copy d_o */
    const int masks = k->m1.size || k->m2.size;
    /* backward-only: on a device, the shared workspace (bufs[i] in slot NMZ__WS_BLOCK_DA + i) */
    nmz_tensor *bufs[] = {&k->d_a, &k->d_h, &k->d_x, &k->d_o};
    const nmz_tensor *g;
    relay rl;
    nmz_ctx c;
    size_t i;
    nmz_status s;
    (void)y;
    if (k->h.size != x->size) return nmz__fail(NMZ_ERR_STATE, "block: backward without a matching forward");
    for (i = 0; i < (masks ? 4u : 3u); i++)
        if ((s = nmz__transient(ctx, bufs[i], x->rank, x->shape, NMZ__WS_BLOCK_DA + (int)i)) != NMZ_OK) return s;
    if (!masks) nmz_tensor_free(&k->d_o);
    /* y = h + drop(ffn(LN2(h))) */
    g = dy;
    if (k->m2.size) {
        if ((s = masked(be, dy, &k->m2, &k->d_o)) != NMZ_OK) return s;
        g = &k->d_o;
    }
    c = sub_ctx(ctx, &rl, SUB_FFN);
    if ((s = k->sub[SUB_FFN]->ops->backward(k->sub[SUB_FFN], &k->a2, &k->o2, g, &k->d_a, &c)) != NMZ_OK) return s;
    c = sub_ctx(ctx, &rl, SUB_LN2);
    if ((s = k->sub[SUB_LN2]->ops->backward(k->sub[SUB_LN2], &k->h, &k->a2, &k->d_a, &k->d_h, &c)) != NMZ_OK) return s;
    if ((s = add_t(be, &k->d_h, dy, &k->d_h)) != NMZ_OK) return s; /* + the residual path */
    /* h = x + drop(attention(LN1(x))) */
    g = &k->d_h;
    if (k->m1.size) {
        if ((s = masked(be, &k->d_h, &k->m1, &k->d_o)) != NMZ_OK) return s;
        g = &k->d_o;
    }
    c = sub_ctx(ctx, &rl, SUB_ATTN);
    if ((s = k->sub[SUB_ATTN]->ops->backward(k->sub[SUB_ATTN], &k->a1, &k->o1, g, &k->d_a, &c)) != NMZ_OK) return s;
    c = sub_ctx(ctx, &rl, SUB_LN1);
    if ((s = k->sub[SUB_LN1]->ops->backward(k->sub[SUB_LN1], x, &k->a1, &k->d_a, &k->d_x, &c)) != NMZ_OK) return s;
    if (dx && (s = add_t(be, &k->d_h, &k->d_x, dx)) != NMZ_OK) return s;
    if (NMZ_TRACING(ctx)) {
        nmz_trace_item it[3] = {{"dL/dy", dy}, {"dL/dh", &k->d_h}, {"dL/dx", dx}};
        nmz_trace_emit(ctx, NMZ_TRACE_BACKWARD, "block", NULL, 0, NULL, dx ? 3 : 2, it);
    }
    return NMZ_OK;
}

static int block_param_count(const nmz_layer *l) {
    (void)l;
    return 12;
}

static nmz_param block_param(nmz_layer *l, int i) {
    block_layer *k = l->self;
    nmz_param none = {NULL, NULL, NULL}, p;
    int j = i, s;
    if (i < 0 || i >= 12) return none;
    for (s = 0; s < N_SUB; s++) {
        int n = k->sub[s]->ops->param_count(k->sub[s]);
        if (j < n) {
            p = k->sub[s]->ops->param(k->sub[s], j);
            p.name = k_block_names[i];
            return p;
        }
        j -= n;
    }
    return none;
}

/* heads, head size, ffn size, activation, dropout [, attention mode: written when it is not causal] */
static nmz_status block_save(const nmz_layer *l, nmz_writer *w) {
    const block_layer *k = l->self;
    const ffn_layer *f = k->sub[SUB_FFN]->self;
    int heads = 0;
    int64_t hd_req = 0;
    nmz__attention_dims(k->sub[SUB_ATTN], &heads, NULL, &hd_req);
    nmz_write_u32(w, (uint32_t)heads); /* (a count of heads: an int) */
    nmz_write_size(w, hd_req);
    nmz_write_size(w, f->F_req);
    nmz_write_u32(w, (uint32_t)f->act);
    nmz_write_f32(w, k->rate);
    return nmz__write_attn_mode(w, nmz__attention_mode(k->sub[SUB_ATTN]));
}

static nmz_status block_load(nmz_layer **out, nmz_reader *r) {
    uint32_t heads = 0, act = 0;
    int64_t hd = 0, F = 0;
    float rate = 0;
    int mode = 0;
    nmz_read_u32(r, &heads);
    nmz_read_size(r, &hd);
    nmz_read_size(r, &F);
    nmz_read_u32(r, &act);
    if (nmz_read_f32(r, &rate) != NMZ_OK || nmz__read_attn_mode(r, &mode) != NMZ_OK) return r->err;
    if (heads == 0 || heads > INT_MAX || act >= NMZ_ACT_COUNT || act == NMZ_ACT_SOFTMAX ||
        !(rate >= 0.0f && rate < 1.0f))
        return nmz__fail(NMZ_ERR_FORMAT, "corrupt block config");
    *out = nmz_layer_block((int)heads, hd, F, (nmz_act)act, rate); /* (heads: checked just above) */
    if (*out) nmz__attention_set_mode(((block_layer *)(*out)->self)->sub[SUB_ATTN], mode);
    return *out ? NMZ_OK : NMZ_ERR_NOMEM;
}

/* "block 64 (4 heads x 16, ffn 256 gelu)"; a mode other than causal after the width, as `new` writes it: "block 64
 * attn=full (...)" */
static void block_describe(const nmz_layer *l, char *buf, size_t n) {
    const block_layer *k = l->self;
    const ffn_layer *f = k->sub[SUB_FFN]->self;
    const int mode = nmz__attention_mode(k->sub[SUB_ATTN]);
    char drop[48] = "", attn[32] = "";
    int heads = 0;
    int64_t hd = 0;
    nmz__attention_dims(k->sub[SUB_ATTN], &heads, &hd, NULL);
    if (k->rate > 0.0f) snprintf(drop, sizeof drop, ", dropout %g", (double)k->rate);
    if (mode != NMZ_ATTN_CAUSAL) snprintf(attn, sizeof attn, " attn=%s", nmz_attn_mode_name((nmz_attn_mode)mode));
    snprintf(buf, n, "block %" PRId64 "%s (%d heads x %" PRId64 ", ffn %" PRId64 " %s%s)", f->D, attn, heads, hd, f->F,
             nmz_act_name(f->act), drop);
}

static nmz_tensor *block_state(nmz_layer *l) {
    block_layer *k = l->self;
    return k->sub[SUB_ATTN]->ops->state(k->sub[SUB_ATTN]);
}

static void block_destroy(nmz_layer *l) {
    block_layer *k = l->self;
    nmz_tensor *bufs[] = {&k->a1, &k->o1, &k->r1,  &k->h,   &k->a2,  &k->o2, &k->r2,
                          &k->m1, &k->m2, &k->d_o, &k->d_a, &k->d_h, &k->d_x};
    size_t i;
    if (!k) return;
    for (i = 0; i < N_SUB; i++) nmz_layer_free(k->sub[i]);
    for (i = 0; i < sizeof bufs / sizeof bufs[0]; i++) nmz_tensor_free(bufs[i]);
    free(k);
}

/* its own residual buffers, then those of its four parts */
static int block_buffers(nmz_layer *l, nmz_tensor **out, int max) {
    block_layer *k = l->self;
    nmz_tensor *all[] = {&k->a1, &k->o1, &k->r1, &k->h,   &k->a2,  &k->o2, &k->r2,
                         &k->m1, &k->m2, &k->d_o, &k->d_a, &k->d_h, &k->d_x};
    int n = nmz__list(out, max, (int)(sizeof all / sizeof all[0]), all), i;
    for (i = 0; i < N_SUB; i++) {
        nmz_layer *s = k->sub[i];
        if (s->ops->buffers) n += s->ops->buffers(s, out + (n < max ? n : max), n < max ? max - n : 0);
    }
    return n;
}

/* its residual buffers (with dropout the copies and masks; the backward's on a device in the shared slots), then
 * what its four parts need, each part's input, output and their gradients as block_forward and block_backward pass
 * them; traced, its own events */
static void block_memory(nmz_layer *l, int64_t rows, int64_t T, int training, nmz_memory_plan *p) {
    block_layer *k = l->self;
    const int drop = training && k->rate > 0.0f;
    const nmz_tensor *bufs[] = {&k->a1, &k->o1, &k->h, &k->a2, &k->o2, &k->r1, &k->r2, &k->m1, &k->m2};
    nmz_tensor *dbufs[] = {&k->d_a, &k->d_h, &k->d_x, &k->d_o};
    const nmz_tensor *io[4], *g;
    const nmz_tensor *part[N_SUB][4]; /* x, y, dy, dx */
    size_t n[4], m;
    nmz__plan_item it[5];
    int64_t shape[NMZ_MAX_RANK + 1];
    int i;
    shape[0] = rows;
    for (i = 0; i < l->in_rank; i++) shape[i + 1] = l->in_shape[i] == NMZ_ANY_LENGTH ? T : l->in_shape[i];
    for (i = 0; i < (drop ? 9 : 5); i++) nmz_plan_tensor(p, bufs[i], l->in_rank + 1, shape);
    for (i = 0; training && i < (drop ? 4 : 3); i++)
        nmz__plan_transient(p, dbufs[i], l->in_rank + 1, shape, NMZ__WS_BLOCK_DA + i);
    nmz__plan_get_io(p, io, n);
    m = n[NMZ__IO_X]; /* every buffer is shaped as x */
    g = drop ? &k->d_o : io[NMZ__IO_DY];
    part[SUB_LN1][0] = io[NMZ__IO_X], part[SUB_LN1][1] = &k->a1, part[SUB_LN1][2] = &k->d_a, part[SUB_LN1][3] = &k->d_x;
    part[SUB_ATTN][0] = &k->a1, part[SUB_ATTN][1] = &k->o1, part[SUB_ATTN][2] = drop ? &k->d_o : &k->d_h;
    part[SUB_ATTN][3] = &k->d_a;
    part[SUB_LN2][0] = &k->h, part[SUB_LN2][1] = &k->a2, part[SUB_LN2][2] = &k->d_a, part[SUB_LN2][3] = &k->d_h;
    part[SUB_FFN][0] = &k->a2, part[SUB_FFN][1] = &k->o2, part[SUB_FFN][2] = g, part[SUB_FFN][3] = &k->d_a;
    for (i = 0; i < N_SUB; i++) {
        nmz__plan_set_io(p, part[i][0], m, part[i][1], m, training ? part[i][2] : NULL, training ? part[i][3] : NULL);
        if (k->sub[i]->ops->memory) k->sub[i]->ops->memory(k->sub[i], rows, T, training, p);
    }
    nmz__plan_put_io(p, io, n);
    if (!nmz__plan_traced(p)) return;
    it[0] = nmz__plan_io(p, "x", NMZ__IO_X);
    it[1] = nmz__plan_it("attn_out", drop ? &k->r1 : &k->o1, m);
    it[2] = nmz__plan_it("h", &k->h, m);
    it[3] = nmz__plan_it("ffn_out", drop ? &k->r2 : &k->o2, m);
    it[4] = nmz__plan_io(p, "y", NMZ__IO_Y);
    nmz__plan_event(p, NMZ_TRACE_FORWARD, "block", "", 0, 5, it);
    if (!training) return;
    it[0] = nmz__plan_io(p, "dL/dy", NMZ__IO_DY);
    it[1] = nmz__plan_it("dL/dh", &k->d_h, m);
    it[2] = nmz__plan_io(p, "dL/dx", NMZ__IO_DX);
    nmz__plan_event(p, NMZ_TRACE_BACKWARD, "block", "", 0, nmz__plan_has_dx(p) ? 3 : 2, it);
}

const nmz_layer_ops nmz__block_ops = {"block",           block_setup, block_init, block_forward, block_backward,
                                      block_param_count, block_param, block_save, block_load,    block_describe,
                                      block_destroy,     block_state, NMZ_LAYER_BACKEND, NULL,
                                      block_buffers,     block_memory};

nmz_layer *nmz_layer_block(int heads, int64_t head_dim, int64_t ff_hidden, nmz_act act, float dropout) {
    block_layer *k;
    nmz_layer *l;
    int i;
    if (!(dropout >= 0.0f && dropout < 1.0f)) {
        nmz__fail(NMZ_ERR_ARG, "block dropout must be in [0, 1)");
        return NULL;
    }
    k = calloc(1, sizeof *k);
    if (!k) {
        nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        return NULL;
    }
    k->rate = dropout;
    k->sub[SUB_LN1] = nmz_layer_layernorm();
    k->sub[SUB_ATTN] = nmz_layer_attention(heads, head_dim);
    k->sub[SUB_LN2] = nmz_layer_layernorm();
    k->sub[SUB_FFN] = nmz_layer_ffn(ff_hidden, act);
    for (i = 0; i < N_SUB; i++)
        if (!k->sub[i]) { /* the factory set the error */
            for (i = 0; i < N_SUB; i++) nmz_layer_free(k->sub[i]);
            free(k);
            return NULL;
        }
    l = nmz_layer_alloc(&nmz__block_ops, k);
    if (!l) {
        for (i = 0; i < N_SUB; i++) nmz_layer_free(k->sub[i]);
        free(k);
    }
    return l;
}

nmz_layer *nmz__block_sub(const nmz_layer *l, int i) {
    return l && l->ops == &nmz__block_ops && i >= 0 && i < N_SUB ? ((const block_layer *)l->self)->sub[i] : NULL;
}

/* a block made as l is (heads, head size, ffn, activation, dropout, attention mode), its weights initialised as usual but for the two
 * that write into the residual stream (attention's W_o, b_o and the ffn's W2, b2): zero, so it passes its input
 * through unchanged until training moves them */
nmz_layer *nmz__block_identity(const nmz_layer *l, nmz_rng *rng, const nmz_layer *next) {
    const block_layer *k = l->self;
    const ffn_layer *f = k->sub[SUB_FFN]->self;
    static const int zero[] = {4, 5, 10, 11};
    int heads = 0, i;
    int64_t hd_req = 0;
    nmz_layer *b;
    nmz__attention_dims(k->sub[SUB_ATTN], &heads, NULL, &hd_req);
    if (!(b = nmz_layer_block(heads, hd_req, f->F_req, f->act, k->rate))) return NULL;
    nmz__attention_set_mode(((block_layer *)b->self)->sub[SUB_ATTN], nmz__attention_mode(k->sub[SUB_ATTN]));
    b->in_rank = l->in_rank;
    memcpy(b->in_shape, l->in_shape, sizeof b->in_shape);
    if (b->ops->setup(b, l->in_rank, l->in_shape, &b->out_rank, b->out_shape) != NMZ_OK || block_init(b, rng, next) != NMZ_OK) {
        nmz_layer_free(b);
        return NULL;
    }
    for (i = 0; i < 4; i++) {
        nmz_tensor *t = block_param(b, zero[i]).value;
        memset(nmz__hw(t), 0, (size_t)t->size * sizeof(float));
    }
    return b;
}

/* the memory one more block like l takes (its parameters and their gradients): shaped, not allocated */
size_t nmz__block_measure(const nmz_layer *l) {
    const block_layer *k = l->self;
    const ffn_layer *f = k->sub[SUB_FFN]->self;
    int heads = 0, out_rank = 0;
    int64_t hd_req = 0, out_shape[NMZ_MAX_RANK];
    nmz_layer *b;
    size_t bytes;
    nmz__attention_dims(k->sub[SUB_ATTN], &heads, NULL, &hd_req);
    nmz__measure_begin();
    if ((b = nmz_layer_block(heads, hd_req, f->F_req, f->act, k->rate)) != NULL &&
        b->ops->setup(b, l->in_rank, l->in_shape, &out_rank, out_shape) != NMZ_OK) {
        nmz_layer_free(b);
        b = NULL;
    }
    bytes = nmz__measure_end();
    if (!b) return SIZE_MAX; /* (it cannot be made: refused as too large) */
    nmz_layer_free(b);
    return bytes;
}

/* ========================================================== tied output */

typedef struct tied_layer {
    int64_t V, D; /* V: up to NMZ_MAX_VOCAB */
    int no_bias; /* GPT-2's LM head: z = x·Eᵀ, no b (and no parameter) */
    nmz_tensor b, db;
    nmz_tensor *E, *dE; /* the embedding's W and its gradient (not owned) */
    int emb_index;
} tied_layer;

static nmz_status tied_setup(nmz_layer *l, int in_rank, const int64_t *in_shape, int *out_rank, int64_t *out_shape) {
    tied_layer *t = l->self;
    nmz_status s;
    if ((s = need_rank2(in_rank, "tied output")) != NMZ_OK) return s;
    t->D = in_shape[1];
    if ((s = nmz_tensor_init(&t->b, 1, &t->V)) != NMZ_OK || (s = nmz__tensor_shape_only(&t->db, 1, &t->V)) != NMZ_OK) return s;
    *out_rank = 2;
    out_shape[0] = in_shape[0];
    out_shape[1] = t->V;
    return NMZ_OK;
}

static nmz_status tied_bind(nmz_layer *l, nmz_layer *const *layers, int n_layers, int self_index) {
    tied_layer *t = l->self;
    int i;
    (void)n_layers;
    for (i = self_index - 1; i >= 0; i--)
        if (nmz__layer_embedding(layers[i])) {
            const nmz_layer *e = nmz__layer_embedding(layers[i]);
            nmz_tensor *W = nmz__param(e, 0).value;
            if (!W || W->rank != 2 || W->shape[0] != t->V || W->shape[1] != t->D)
                return nmz__fail(NMZ_ERR_SHAPE,
                                 "tied output: the embedding is %" PRId64 "x%" PRId64 ", the output needs %" PRId64
                                 "x%" PRId64 " (vocabulary x features)",
                                 W ? W->shape[0] : (int64_t)0, W ? W->shape[1] : (int64_t)0, t->V, t->D);
            t->E = W;
            t->dE = nmz__param(e, 0).grad;
            t->emb_index = i;
            return NMZ_OK;
        }
    return nmz__fail(NMZ_ERR_STATE, "tied output: no embedding layer before it to share weights with");
}

static nmz_status tied_init(nmz_layer *l, nmz_rng *rng, const nmz_layer *next) {
    (void)rng;
    (void)next;
    nmz_tensor_zero(&((tied_layer *)l->self)->b);
    return NMZ_OK;
}

static nmz_status tied_forward(nmz_layer *l, const nmz_tensor *x, nmz_tensor *y, const nmz_ctx *ctx) {
    tied_layer *t = l->self;
    const nmz_backend *be = ctx->backend;
    const int64_t rows = x->shape[0] * x->shape[1];
    const float *px, *pE, *pb;
    float *py;
    nmz_status s;
    if (!t->E) return nmz__fail(NMZ_ERR_STATE, "tied output is not bound to an embedding (build the net first)");
    px = nmz__r(be, x);
    pE = nmz__r(be, t->E);
    pb = t->no_bias ? NULL : nmz__r(be, &t->b); /* GPT-2's head has none: no device copy of an unused tensor */
    py = nmz__w(be, y);
    if (!px || !pE || (!t->no_bias && !pb) || !py) return nmz__op_failed();
    if ((s = be->gemm(be, NMZ_MM_TRANS_B, rows, t->V, t->D, px, t->D, pE, t->D, py, t->V)) != NMZ_OK ||
        (!t->no_bias && (s = be->add_bias(be, (size_t)rows, t->V, py, pb)) != NMZ_OK))
        return s;
    if (NMZ_TRACING(ctx)) {
        nmz_trace_scalar sc[1] = {{"embedding_layer", t->emb_index}};
        nmz_trace_item it[4] = {{"x", x}, {"W", t->E}, {"b", &t->b}, {"z", y}};
        nmz_trace_emit(ctx, NMZ_TRACE_FORWARD, "tied_output", NULL, 1, sc, 4, it);
    }
    return NMZ_OK;
}

static nmz_status tied_backward(nmz_layer *l, const nmz_tensor *x, const nmz_tensor *y, const nmz_tensor *dy,
                                nmz_tensor *dx, const nmz_ctx *ctx) {
    tied_layer *t = l->self;
    const nmz_backend *be = ctx->backend;
    const int64_t rows = x->shape[0] * x->shape[1];
    const float *px, *pdy, *pE;
    float *pdE, *pdb, *pdx = NULL;
    nmz_status s;
    (void)y;
    if (!t->E) return nmz__fail(NMZ_ERR_STATE, "tied output is not bound to an embedding");
    px = nmz__r(be, x);
    pdy = nmz__r(be, dy);
    pE = nmz__r(be, t->E);
    pdE = nmz__u(be, t->dE);
    pdb = t->no_bias ? NULL : nmz__u(be, &t->db); /* none without a bias, as in the forward pass */
    if (dx) pdx = nmz__w(be, dx);
    if (!px || !pdy || !pE || !pdE || (!t->no_bias && !pdb) || (dx && !pdx)) return nmz__op_failed();
    /* ∂L/∂E += ∂L/∂zᵀ·x: ADDED to what the embedding itself contributes */
    if ((s = be->gemm(be, NMZ_MM_TRANS_A | NMZ_MM_ACCUMULATE, t->V, t->D, rows, pdy, t->V, px, t->D, pdE, t->D)) !=
            NMZ_OK ||
        (!t->no_bias && (s = be->colsum_add(be, (size_t)rows, t->V, pdy, pdb)) != NMZ_OK))
        return s;
    if (dx && (s = be->gemm(be, 0, rows, t->D, t->V, pdy, t->V, pE, t->D, pdx, t->D)) != NMZ_OK) return s;
    if (NMZ_TRACING(ctx)) {
        nmz_trace_item it[3] = {{"dL/dz", dy}, {"dL/dW", t->dE}, {"dL/dx", dx}};
        nmz_trace_emit(ctx, NMZ_TRACE_BACKWARD, "tied_output", NULL, 0, NULL, dx ? 3 : 2, it);
    }
    return NMZ_OK;
}

static int tied_param_count(const nmz_layer *l) { return ((const tied_layer *)l->self)->no_bias ? 0 : 1; }

static nmz_param tied_param(nmz_layer *l, int i) {
    tied_layer *t = l->self;
    nmz_param none = {NULL, NULL, NULL};
    return i == 0 && !t->no_bias ? mkparam("b", &t->b, &t->db) : none;
}

const nmz_tensor *nmz__tied_table(const nmz_layer *l) {
    return l && l->ops == &nmz__tied_output_ops ? ((const tied_layer *)l->self)->E : NULL;
}

/* the vocabulary size; its top bit says "no bias" (files of models with a
 * bias are unchanged) */
static nmz_status tied_save(const nmz_layer *l, nmz_writer *w) {
    const tied_layer *t = l->self;
    return nmz_write_u32(w, (uint32_t)t->V | (t->no_bias ? 0x80000000u : 0u)); /* (V <= NMZ_MAX_VOCAB, 2^24) */
}

static nmz_status tied_load(nmz_layer **out, nmz_reader *r) {
    uint32_t V = 0, nb;
    if (nmz_read_u32(r, &V) != NMZ_OK) return r->err;
    nb = V >> 31;
    V &= 0x7FFFFFFFu;
    if (V == 0 || V > NMZ_MAX_VOCAB) return nmz__fail(NMZ_ERR_FORMAT, "corrupt tied_output config");
    *out = nb ? nmz_layer_tied_output_nobias(V) : nmz_layer_tied_output(V);
    return *out ? NMZ_OK : NMZ_ERR_NOMEM;
}

static void tied_describe(const nmz_layer *l, char *buf, size_t n) {
    const tied_layer *t = l->self;
    snprintf(buf, n, "tied output %" PRId64 "->%" PRId64 " (z = x*E^T%s, E = the embedding)", t->D, t->V,
             t->no_bias ? ", no bias" : " + b");
}

static void tied_destroy(nmz_layer *l) {
    tied_layer *t = l->self;
    if (!t) return;
    nmz_tensor_free(&t->b);
    nmz_tensor_free(&t->db);
    free(t);
}

static void tied_memory(nmz_layer *l, int64_t rows, int64_t T, int training, nmz_memory_plan *p) { /* its products */
    tied_layer *t = l->self;
    const int64_t r = plan_mul(rows, T);
    const int traced = nmz__plan_traced(p) && t->E;
    nmz__plan_item it[4];
    nmz_plan_gemm(p, NMZ_MM_TRANS_B, r, t->V, t->D, t->D, t->D, t->V);
    if (traced) {
        it[0] = nmz__plan_io(p, "x", NMZ__IO_X);
        it[1] = nmz__plan_param("W", t->E);
        it[2] = nmz__plan_param("b", &t->b);
        it[3] = nmz__plan_io(p, "z", NMZ__IO_Y);
        nmz__plan_event(p, NMZ_TRACE_FORWARD, "tied_output", "", 0, 4, it);
    }
    if (!training) return;
    nmz_plan_gemm(p, NMZ_MM_TRANS_A | NMZ_MM_ACCUMULATE, t->V, t->D, r, t->V, t->D, t->D);
    nmz_plan_gemm(p, 0, r, t->D, t->V, t->V, t->D, t->D);
    if (traced) {
        it[0] = nmz__plan_io(p, "dL/dz", NMZ__IO_DY);
        it[1] = nmz__plan_it("dL/dW", t->dE, (size_t)t->E->size);
        it[2] = nmz__plan_io(p, "dL/dx", NMZ__IO_DX);
        nmz__plan_event(p, NMZ_TRACE_BACKWARD, "tied_output", "", 0, nmz__plan_has_dx(p) ? 3 : 2, it);
    }
}

const nmz_layer_ops nmz__tied_output_ops = {"tied_output",    tied_setup, tied_init, tied_forward, tied_backward,
                                            tied_param_count, tied_param, tied_save, tied_load,    tied_describe,
                                            tied_destroy,     NULL,       NMZ_LAYER_BACKEND, tied_bind, NULL,
                                            tied_memory};

nmz_layer *nmz_layer_tied_output(int64_t vocab) {
    tied_layer *t;
    nmz_layer *l;
    if (vocab < 1 || vocab > NMZ_MAX_VOCAB) {
        nmz__fail(NMZ_ERR_ARG, "tied output needs the vocabulary size (1..%d)", NMZ_MAX_VOCAB);
        return NULL;
    }
    t = calloc(1, sizeof *t);
    if (!t) {
        nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        return NULL;
    }
    t->V = vocab;
    t->emb_index = -1;
    l = nmz_layer_alloc(&nmz__tied_output_ops, t);
    if (!l) free(t);
    return l;
}

nmz_layer *nmz_layer_tied_output_nobias(int64_t vocab) {
    nmz_layer *l = nmz_layer_tied_output(vocab);
    if (l) ((tied_layer *)l->self)->no_bias = 1;
    return l;
}

/* ================================================================ queries */

int nmz_layer_has_attention(const nmz_layer *l) {
    if (l && l->ops == &nmz__residual_ops) return nmz_layer_has_attention(nmz__residual_stateful(l));
    return l && (l->ops == &nmz__attention_ops || l->ops == &nmz__block_ops || l->ops == &nmz__rope_attention_ops);
}

/* the attention inside l (an attention layer, a block, a res(...)'s block), or NULL */
static nmz_layer *attention_of(const nmz_layer *l) {
    if (l && l->ops == &nmz__residual_ops) return attention_of(nmz__residual_stateful(l));
    if (l && l->ops == &nmz__block_ops) return ((const block_layer *)l->self)->sub[SUB_ATTN];
    return l && l->ops == &nmz__attention_ops ? (nmz_layer *)l : NULL;
}

nmz_status nmz_layer_set_attention_mode(nmz_layer *l, nmz_attn_mode m) {
    nmz_layer *a = attention_of(l);
    if (!a || (l->ops != &nmz__attention_ops && l->ops != &nmz__block_ops))
        return nmz__fail(NMZ_ERR_ARG, "an attention mode is set on an attention layer or a block");
    if ((int)m < 0 || m >= NMZ_ATTN_MODES) return nmz__fail(NMZ_ERR_ARG, "attention mode %d: causal, full or prefix", (int)m);
    nmz__attention_set_mode(a, m);
    return NMZ_OK;
}

int nmz_layer_attention_mode(const nmz_layer *l) {
    const nmz_layer *a = attention_of(l);
    if (a) return nmz__attention_mode(a);
    return l && l->ops == &nmz__rope_attention_ops ? NMZ_ATTN_CAUSAL : -1;
}

int nmz__attention_heads(const nmz_layer *l) {
    int heads = 0;
    if (l && l->ops == &nmz__residual_ops) return nmz__attention_heads(nmz__residual_stateful(l));
    if (l && l->ops == &nmz__attention_ops) nmz__attention_dims(l, &heads, NULL, NULL);
    else if (l && l->ops == &nmz__block_ops) nmz__attention_dims(((const block_layer *)l->self)->sub[SUB_ATTN], &heads, NULL, NULL);
    else if (l && l->ops == &nmz__rope_attention_ops) heads = nmz__rope_heads(l);
    return heads;
}

static int has_block(const nmz_layer *l) {
    int i;
    if (l->ops == &nmz__block_ops) return 1;
    for (i = 0; i < nmz_layer_residual_count(l); i++)
        if (has_block(nmz_layer_residual_part(l, i))) return 1;
    return 0;
}

int nmz__net_has_blocks(const nmz_net *net) {
    int i;
    for (i = 0; net && i < net->n_layers; i++)
        if (has_block(net->layers[i])) return 1;
    return 0;
}

int64_t nmz_net_context_length(const nmz_net *net) {
    int64_t best = 0;
    int i;
    if (!net) return 0;
    for (i = 0; i < net->n_layers; i++) {
        const nmz_layer *l = net->layers[i];
        int64_t m = 0;
        if (l->ops == &nmz__residual_ops) l = nmz__residual_stateful(l);
        if (l && l->ops == &nmz__join_ops) l = nmz__join_text_layer(l, &nmz__posenc_ops); /* its text's positions */
        if (l && l->ops == &nmz__posenc_ops) m = ((const pos_layer *)l->self)->max_len;
        else if (l && l->ops == &nmz__rope_attention_ops) m = nmz__rope_max_len(l); /* rotary attention's maximum length */
        if (m > 0 && (best == 0 || m < best)) best = m;
    }
    return best;
}

/* gradcheck: the side of 0 of every relu input inside an ffn (also inside a
 * block), so a ±ε step across a kink is recognised */
size_t nmz__kink_signature(const nmz_layer *l, float *out) {
    const ffn_layer *f;
    int64_t e;
    if (l && l->ops == &nmz__block_ops) return nmz__kink_signature(((const block_layer *)l->self)->sub[SUB_FFN], out);
    if (!l || l->ops != &nmz__ffn_ops) return 0;
    f = l->self;
    if (f->act != NMZ_ACT_RELU && f->act != NMZ_ACT_LEAKY_RELU) return 0;
    if (out) {
        const float *z = nmz__hr(&f->z);
        for (e = 0; e < f->z.size; e++) out[e] = z[e] > 0.0f ? 1.0f : 0.0f;
    }
    return (size_t)f->z.size;
}

int nmz__tied_embedding(const nmz_layer *l) {
    return l && l->ops == &nmz__tied_output_ops ? ((const tied_layer *)l->self)->emb_index : -1;
}
