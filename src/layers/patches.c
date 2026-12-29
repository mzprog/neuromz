/* patches.c — an image cut into squares, each one row: the first part of a
 * patch layer (`new 1x28x28 64:patch:k=7 ...`: patches, then a dense layer on
 * every square and learned positions, as a text model's embed).
 *
 *   x [C, H, W] → y [P, C·k·k],  P = (H/k)·(W/k), squares in reading order
 *   y[p][(c·k + i)·k + j] = x[c][py·k + i][px·k + j],  p = py·(W/k) + px
 *
 * H and W are multiples of k, so every pixel is in exactly one square and the
 * backward is the same permutation read the other way. Both directions are
 * the backend's own ops (im2col with stride k, then a transpose; a transpose,
 * then col2im), so the layer runs on every backend. */
#include "internal.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct patches_layer {
    int64_t k, C, H, W, P, F;
    nmz_tensor col; /* [F, B·P]: the squares as im2col's columns */
} patches_layer;

static int no_params(const nmz_layer *l) {
    (void)l;
    return 0;
}

static nmz_param no_param(nmz_layer *l, int i) {
    nmz_param p = {NULL, NULL, NULL};
    (void)l;
    (void)i;
    return p;
}

static nmz_status no_init(nmz_layer *l, nmz_rng *rng, const nmz_layer *next) {
    (void)l;
    (void)rng;
    (void)next;
    return NMZ_OK;
}

static nmz_status p_setup(nmz_layer *l, int in_rank, const int64_t *in_shape, int *out_rank, int64_t *out_shape) {
    patches_layer *t = l->self;
    if (in_rank != 3)
        return nmz__fail(NMZ_ERR_SHAPE, "patch needs an image [channels, height, width] (an input like 3x32x32), got "
                                        "rank %d", in_rank);
    t->C = in_shape[0];
    t->H = in_shape[1];
    t->W = in_shape[2];
    if (t->H % t->k || t->W % t->k)
        return nmz__fail(NMZ_ERR_SHAPE,
                         "patch k=%" PRId64 ": the image is %" PRId64 "x%" PRId64 ", not a multiple of %" PRId64, t->k,
                         t->H, t->W, t->k);
    /* (k divides H and W, so k <= H, W: P and F are at most the image's C·H·W values, a shape that fits) */
    t->P = (t->H / t->k) * (t->W / t->k);
    t->F = t->C * t->k * t->k;
    *out_rank = 2;
    out_shape[0] = t->P;
    out_shape[1] = t->F;
    return NMZ_OK;
}

static nmz_conv_shape shape_of(const patches_layer *t, int64_t B) {
    nmz_conv_shape s;
    s.B = B;
    s.C = t->C;
    s.H = t->H;
    s.W = t->W;
    s.F = t->F;
    s.kh = s.kw = s.stride = t->k;
    s.pad = 0;
    s.OH = t->H / t->k;
    s.OW = t->W / t->k;
    return s;
}

static float *col_for(patches_layer *t, const nmz_backend *be, int64_t B, nmz_status *s) {
    int64_t cs[2];
    cs[0] = t->F;
    cs[1] = B * t->P;
    if ((*s = nmz_tensor_reshape(&t->col, 2, cs)) != NMZ_OK) return NULL;
    return nmz__w(be, &t->col);
}

static void p_emit(const nmz_ctx *ctx, const patches_layer *t, nmz_trace_phase ph, int n, const nmz_trace_item *it) {
    nmz_trace_scalar sc[1] = {{"k", (double)t->k}};
    nmz_trace_emit(ctx, ph, "patches", "", 1, sc, n, it);
}

/* col = im2col(x) [F, B·P]; y [B·P, F] = colᵀ */
static nmz_status p_forward(nmz_layer *l, const nmz_tensor *x, nmz_tensor *y, const nmz_ctx *ctx) {
    patches_layer *t = l->self;
    const nmz_backend *be = ctx->backend;
    const int64_t B = x->shape[0];
    nmz_conv_shape sh = shape_of(t, B);
    const float *px = nmz__r(be, x);
    float *py = nmz__w(be, y), *pc;
    nmz_status s;
    if (!px || !py) return nmz__op_failed();
    if (!(pc = col_for(t, be, B, &s))) return s == NMZ_OK ? nmz__op_failed() : s;
    if ((s = be->im2col(be, &sh, px, pc)) != NMZ_OK || (s = be->transpose3(be, t->F, B * t->P, 1, pc, py)) != NMZ_OK)
        return s;
    if (NMZ_TRACING(ctx)) {
        nmz_trace_item it[2] = {{"x", x}, {"y", y}};
        p_emit(ctx, t, NMZ_TRACE_FORWARD, 2, it);
    }
    return NMZ_OK;
}

/* dcol [F, B·P] = dyᵀ; dx = col2im(dcol) (each pixel in one square: a permutation) */
static nmz_status p_backward(nmz_layer *l, const nmz_tensor *x, const nmz_tensor *y, const nmz_tensor *dy,
                             nmz_tensor *dx, const nmz_ctx *ctx) {
    patches_layer *t = l->self;
    const nmz_backend *be = ctx->backend;
    const int64_t B = x->shape[0];
    nmz_conv_shape sh = shape_of(t, B);
    const float *pdy;
    float *pdx, *pc;
    nmz_status s;
    (void)y;
    if (!dx) return NMZ_OK;
    pdy = nmz__r(be, dy);
    pdx = nmz__w(be, dx);
    if (!pdy || !pdx) return nmz__op_failed();
    if (!(pc = col_for(t, be, B, &s))) return s == NMZ_OK ? nmz__op_failed() : s;
    if ((s = be->transpose3(be, B * t->P, t->F, 1, pdy, pc)) != NMZ_OK || (s = be->col2im(be, &sh, pc, pdx)) != NMZ_OK)
        return s;
    if (NMZ_TRACING(ctx)) {
        nmz_trace_item it[2] = {{"dL/dy", dy}, {"dL/dx", dx}};
        p_emit(ctx, t, NMZ_TRACE_BACKWARD, 2, it);
    }
    return NMZ_OK;
}

static nmz_status p_save(const nmz_layer *l, nmz_writer *w) {
    const patches_layer *t = l->self;
    return nmz_write_size(w, t->k);
}

static nmz_status p_load(nmz_layer **out, nmz_reader *r) {
    int64_t k = 0;
    nmz_read_size(r, &k);
    if (r->err) return r->err;
    if (k == 0) return nmz__fail(NMZ_ERR_FORMAT, "corrupt patches layer config");
    *out = nmz_layer_patches(k);
    return *out ? NMZ_OK : NMZ_ERR_NOMEM;
}

static void p_describe(const nmz_layer *l, char *buf, size_t n) {
    const patches_layer *t = l->self;
    if (t->P)
        snprintf(buf, n, "patches %" PRId64 "x%" PRId64 "x%" PRId64 "->%" PRId64 "x%" PRId64 " (%" PRId64
                 " squares of %" PRId64 "x%" PRId64 ")", t->C, t->H, t->W, t->P, t->F, t->P, t->k, t->k);
    else
        snprintf(buf, n, "patches (squares of %" PRId64 "x%" PRId64 ")", t->k, t->k);
}

static void p_destroy(nmz_layer *l) {
    patches_layer *t = l->self;
    if (!t) return;
    nmz_tensor_free(&t->col);
    free(t);
}

static int p_buffers(nmz_layer *l, nmz_tensor **out, int max) {
    patches_layer *t = l->self;
    nmz_tensor *all[] = {&t->col};
    return nmz__list(out, max, 1, all);
}

static void p_memory(nmz_layer *l, int64_t rows, int64_t T, int training, nmz_memory_plan *p) {
    patches_layer *t = l->self;
    int64_t cs[2];
    (void)T;
    (void)training;
    cs[0] = t->F;
    cs[1] = nmz__mul64(rows, t->P) < 0 ? INT64_MAX : rows * t->P; /* (past int64_t: the plan saturates) */
    nmz_plan_tensor(p, &t->col, 2, cs);
    if (nmz__plan_traced(p)) {
        nmz__plan_item it[2];
        it[0] = nmz__plan_io(p, "x", NMZ__IO_X);
        it[1] = nmz__plan_io(p, "y", NMZ__IO_Y);
        nmz__plan_event(p, NMZ_TRACE_FORWARD, "patches", "", 0, 2, it);
        if (!training || !nmz__plan_has_dx(p)) return;
        it[0] = nmz__plan_io(p, "dL/dy", NMZ__IO_DY);
        it[1] = nmz__plan_io(p, "dL/dx", NMZ__IO_DX);
        nmz__plan_event(p, NMZ_TRACE_BACKWARD, "patches", "", 0, 2, it);
    }
}

const nmz_layer_ops nmz__patches_ops = {"patches", p_setup,  no_init,    p_forward, p_backward, no_params,
                                        no_param,  p_save,   p_load,     p_describe, p_destroy, NULL,
                                        NMZ_LAYER_BACKEND | NMZ_LAYER_PREFIX, NULL, p_buffers, p_memory};

nmz_layer *nmz_layer_patches(int64_t k) {
    patches_layer *t;
    nmz_layer *l;
    if (k < 1) {
        nmz__fail(NMZ_ERR_ARG, "patch k=%" PRId64 ": the squares' side is 1 or more", k);
        return NULL;
    }
    if (!(t = calloc(1, sizeof *t))) {
        nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        return NULL;
    }
    t->k = k;
    l = nmz_layer_alloc(&nmz__patches_ops, t);
    if (!l) free(t);
    return l;
}
