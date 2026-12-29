/* unpatch.c — a join's image positions laid back out as an image: the last part of `C:unpatch:k=K` (a dense layer
 * to C·k·k values on every position, then this layer), the inverse of the patches layer.
 *
 *   x [L, C·k·k] → y [C, H, W]:  the P = (H/k)·(W/k) positions from `first` on, square p at (py·k, px·k),
 *   y[c][py·k + i][px·k + j] = x[first + p][(c·k + i)·k + j],  p = py·(W/k) + px
 *
 * The other positions (a text's, a timestep's) are dropped and get no gradient. `at` places the squares in the
 * sequence: at >= 0 counts from its start, at < 0 from its end (first = L + at), so a text of any length before
 * the image moves nothing. Both directions are the backend's own ops (a strided copy, a transpose, col2im; and
 * im2col, a transpose, a copy back), so the layer runs on every backend. */
#include "internal.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct unpatch_layer {
    int64_t k, C, H, W, at, P, F;
    nmz_tensor rows; /* [B·P, F]: the image's positions */
    nmz_tensor col;  /* [F, B·P]: them as col2im's columns */
} unpatch_layer;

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

static nmz_status u_setup(nmz_layer *l, int in_rank, const int64_t *in_shape, int *out_rank, int64_t *out_shape) {
    unpatch_layer *t = l->self;
    if (in_rank != 2)
        return nmz__fail(NMZ_ERR_SHAPE, "unpatch reads a sequence of positions [L, %" PRId64 "], got rank %d", t->F,
                         in_rank);
    if (in_shape[1] != t->F)
        return nmz__fail(NMZ_ERR_SHAPE, "unpatch k=%" PRId64 " of %" PRId64 " channel(s) reads %" PRId64
                                        " values a position, got %" PRId64, t->k, t->C, t->F, in_shape[1]);
    /* (at + P: at below INT64_MAX - P, else it is past every sequence anyway; -at: at > INT64_MIN, the factory's) */
    if (in_shape[0] != NMZ_ANY_LENGTH &&
        (t->at >= 0 ? (t->at > INT64_MAX - t->P ? INT64_MAX : t->at + t->P) : -t->at) > in_shape[0])
        return nmz__fail(NMZ_ERR_SHAPE, "unpatch: the sequence has %" PRId64 " positions, not the image's %" PRId64
                                        " squares", in_shape[0], t->P);
    *out_rank = 3;
    out_shape[0] = t->C;
    out_shape[1] = t->H;
    out_shape[2] = t->W;
    return NMZ_OK;
}

static nmz_conv_shape shape_of(const unpatch_layer *t, int64_t B) {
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

/* the image's first position in a sequence of L, or −1 when it does not hold the squares */
static int64_t first_of(const unpatch_layer *t, int64_t L) {
    int64_t f = t->at >= 0 ? t->at : L + t->at;
    return f >= 0 && f <= L - t->P ? f : -1;
}

/* the two buffers for B rows */
static nmz_status buffers_for(unpatch_layer *t, const nmz_backend *be, int64_t B, float **rows, float **col) {
    int64_t rs[2], cs[2];
    nmz_status s;
    rs[0] = B * t->P;
    rs[1] = t->F;
    cs[0] = t->F;
    cs[1] = B * t->P;
    if ((s = nmz_tensor_reshape(&t->rows, 2, rs)) != NMZ_OK || (s = nmz_tensor_reshape(&t->col, 2, cs)) != NMZ_OK) return s;
    *rows = nmz__w(be, &t->rows);
    *col = nmz__w(be, &t->col);
    return *rows && *col ? NMZ_OK : nmz__op_failed();
}

static void u_emit(const nmz_ctx *ctx, const unpatch_layer *t, nmz_trace_phase ph, int n, const nmz_trace_item *it) {
    nmz_trace_scalar sc[2] = {{"k", (double)t->k}, {"squares", (double)t->P}};
    nmz_trace_emit(ctx, ph, "unpatch", "", 2, sc, n, it);
}

/* rows [B·P, F] = x's squares; col [F, B·P] = rowsᵀ; y = col2im(col) (each pixel in one square) */
static nmz_status u_forward(nmz_layer *l, const nmz_tensor *x, nmz_tensor *y, const nmz_ctx *ctx) {
    unpatch_layer *t = l->self;
    const nmz_backend *be = ctx->backend;
    const int64_t B = x->shape[0], L = x->shape[1], first = first_of(t, L);
    nmz_conv_shape sh = shape_of(t, B);
    const float *px = nmz__r(be, x);
    float *py = nmz__w(be, y), *pr, *pc;
    nmz_status s;
    if (first < 0)
        return nmz__fail(NMZ_ERR_SHAPE, "unpatch: %" PRId64 " positions do not hold the image's %" PRId64 " squares", L,
                         t->P);
    if (!px || !py) return nmz__op_failed();
    if ((s = buffers_for(t, be, B, &pr, &pc)) != NMZ_OK ||
        (s = be->copy(be, (size_t)B, (size_t)(t->P * t->F), px + first * t->F, (size_t)(L * t->F), pr,
                      (size_t)(t->P * t->F))) != NMZ_OK ||
        (s = be->transpose3(be, B * t->P, t->F, 1, pr, pc)) != NMZ_OK || (s = be->col2im(be, &sh, pc, py)) != NMZ_OK)
        return s;
    if (NMZ_TRACING(ctx)) {
        nmz_trace_item it[2] = {{"x", x}, {"y", y}};
        u_emit(ctx, t, NMZ_TRACE_FORWARD, 2, it);
    }
    return NMZ_OK;
}

/* col = im2col(dy); rows = colᵀ; dx: zeros, the squares' rows at their positions */
static nmz_status u_backward(nmz_layer *l, const nmz_tensor *x, const nmz_tensor *y, const nmz_tensor *dy,
                             nmz_tensor *dx, const nmz_ctx *ctx) {
    unpatch_layer *t = l->self;
    const nmz_backend *be = ctx->backend;
    const int64_t B = x->shape[0], L = x->shape[1], first = first_of(t, L);
    nmz_conv_shape sh = shape_of(t, B);
    const float *pdy;
    float *pdx, *pr, *pc;
    nmz_status s;
    (void)y;
    if (!dx) return NMZ_OK;
    pdy = nmz__r(be, dy);
    pdx = nmz__w(be, dx);
    if (!pdy || !pdx) return nmz__op_failed();
    if ((s = buffers_for(t, be, B, &pr, &pc)) != NMZ_OK || (s = be->im2col(be, &sh, pdy, pc)) != NMZ_OK ||
        (s = be->transpose3(be, t->F, B * t->P, 1, pc, pr)) != NMZ_OK ||
        (s = be->fill(be, (size_t)dx->size, 0.0f, pdx)) != NMZ_OK ||
        (s = be->copy(be, (size_t)B, (size_t)(t->P * t->F), pr, (size_t)(t->P * t->F), pdx + first * t->F,
                      (size_t)(L * t->F))) != NMZ_OK)
        return s;
    if (NMZ_TRACING(ctx)) {
        nmz_trace_item it[2] = {{"dL/dy", dy}, {"dL/dx", dx}};
        u_emit(ctx, t, NMZ_TRACE_BACKWARD, 2, it);
    }
    return NMZ_OK;
}

/* config: sizes k, C, H, W, then the signed at (format 3: u32 each, at an i32; format 4: u64, i64) */
static nmz_status u_save(const nmz_layer *l, nmz_writer *w) {
    const unpatch_layer *t = l->self;
    nmz_write_size(w, t->k);
    nmz_write_size(w, t->C);
    nmz_write_size(w, t->H);
    nmz_write_size(w, t->W);
    return nmz_write_size_signed(w, t->at);
}

static nmz_status u_load(nmz_layer **out, nmz_reader *r) {
    int64_t k = 0, c = 0, h = 0, w = 0, at = 0;
    nmz_read_size(r, &k);
    nmz_read_size(r, &c);
    nmz_read_size(r, &h);
    nmz_read_size(r, &w);
    nmz_read_size_signed(r, &at);
    if (r->err) return r->err;
    if (k == 0 || c == 0 || at == INT64_MIN) return nmz__fail(NMZ_ERR_FORMAT, "corrupt unpatch layer config");
    *out = nmz_layer_unpatch(k, c, h, w, at);
    return *out ? NMZ_OK : nmz__last_status() ? nmz__last_status() : NMZ_ERR_FORMAT;
}

static void u_describe(const nmz_layer *l, char *buf, size_t n) {
    const unpatch_layer *t = l->self;
    snprintf(buf, n, "unpatch %" PRId64 " squares of %" PRId64 "x%" PRId64 "->%" PRId64 "x%" PRId64 "x%" PRId64, t->P,
             t->k, t->k, t->C, t->H, t->W);
}

static void u_destroy(nmz_layer *l) {
    unpatch_layer *t = l->self;
    if (!t) return;
    nmz_tensor_free(&t->rows);
    nmz_tensor_free(&t->col);
    free(t);
}

static int u_buffers(nmz_layer *l, nmz_tensor **out, int max) {
    unpatch_layer *t = l->self;
    nmz_tensor *all[] = {&t->rows, &t->col};
    return nmz__list(out, max, 2, all);
}

static void u_memory(nmz_layer *l, int64_t rows, int64_t T, int training, nmz_memory_plan *p) {
    unpatch_layer *t = l->self;
    int64_t rs[2], cs[2];
    (void)T;
    rs[0] = nmz__mul64(rows, t->P) < 0 ? INT64_MAX : rows * t->P; /* (past int64_t: the plan saturates) */
    rs[1] = t->F;
    cs[0] = t->F;
    cs[1] = rs[0];
    nmz_plan_tensor(p, &t->rows, 2, rs);
    nmz_plan_tensor(p, &t->col, 2, cs);
    if (nmz__plan_traced(p)) {
        nmz__plan_item it[2];
        it[0] = nmz__plan_io(p, "x", NMZ__IO_X);
        it[1] = nmz__plan_io(p, "y", NMZ__IO_Y);
        nmz__plan_event(p, NMZ_TRACE_FORWARD, "unpatch", "", 0, 2, it);
        if (!training || !nmz__plan_has_dx(p)) return;
        it[0] = nmz__plan_io(p, "dL/dy", NMZ__IO_DY);
        it[1] = nmz__plan_io(p, "dL/dx", NMZ__IO_DX);
        nmz__plan_event(p, NMZ_TRACE_BACKWARD, "unpatch", "", 0, 2, it);
    }
}

const nmz_layer_ops nmz__unpatch_ops = {"unpatch",  u_setup, no_init,  u_forward,  u_backward, no_params,
                                        no_param,   u_save,  u_load,   u_describe, u_destroy,  NULL,
                                        NMZ_LAYER_BACKEND, NULL, u_buffers, u_memory};

nmz_layer *nmz_layer_unpatch(int64_t k, int64_t C, int64_t H, int64_t W, int64_t at) {
    unpatch_layer *t;
    nmz_layer *l;
    if (k < 1 || C < 1 || H < 1 || W < 1 || at == INT64_MIN) { /* (INT64_MIN: -at would not fit) */
        nmz__fail(NMZ_ERR_ARG, "unpatch k=%" PRId64 ": an image of 1 or more channels, rows and columns, and squares "
                               "of 1 or more", k);
        return NULL;
    }
    if (H % k || W % k) {
        nmz__fail(NMZ_ERR_ARG, "unpatch k=%" PRId64 ": the image is %" PRId64 "x%" PRId64 ", not a multiple of %"
                  PRId64, k, H, W, k);
        return NULL;
    }
    if (nmz__mul64(C, nmz__mul64(H, W)) < 0) { /* (its values' count bounds C·k·k and the squares, k <= H, W) */
        nmz__fail(NMZ_ERR_ARG, "unpatch: an image of %" PRId64 "x%" PRId64 "x%" PRId64 " is more values than a 64-bit "
                               "count holds", C, H, W);
        return NULL;
    }
    if (!(t = calloc(1, sizeof *t))) {
        nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        return NULL;
    }
    t->k = k;
    t->C = C;
    t->H = H;
    t->W = W;
    t->at = at;
    t->P = (H / k) * (W / k);
    t->F = C * k * k;
    l = nmz_layer_alloc(&nmz__unpatch_ops, t);
    if (!l) free(t);
    return l;
}
