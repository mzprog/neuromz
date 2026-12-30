/* pool2d.c — pooling with any window and stride, max or average.
 * On a device with the pool2d ops
 * it runs there, with the host's numbers bit for bit; otherwise the loops
 * below run on the host, the data brought there for each call.
 *
 *   x [C, H, W] → y [C, OH, OW],  OH = (H − kh)/sh + 1,  OW = (W − kw)/sw + 1
 *   max:  y = the largest value of the kh × kw window (ties: the first in
 *         row-major order, as in maxpool2d); its flat index iy·W + ix is
 *         recorded ("argmax", an int64_t). backward: the whole gradient goes to the
 *         winner; overlapping windows add up.
 *   avg:  y = (1/(kh·kw)) Σ window. backward: every input of the window
 *         gets ∂L/∂y / (kh·kw); overlapping windows add up.
 *
 * `pool:K` (square max pooling with a square stride) still builds the
 * older maxpool2d layer, so earlier specs and model files are unchanged. */
#include "internal.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct pool2d_layer {
    nmz_pool kind;
    int64_t kh, kw, sh, sw;
    int64_t C, H, W, OH, OW;
    nmz_tensor argmax; /* max: [B, C, OH, OW] positions (nmz__pos_reshape): the flat index in the input plane */
    nmz_tensor view;   /* traced: the argmax as floats, the event's item */
} pool2d_layer;

const char *nmz_pool_name(nmz_pool k) { return k == NMZ_POOL_MAX ? "max" : k == NMZ_POOL_AVG ? "avg" : "?"; }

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

static nmz_status p2_setup(nmz_layer *l, int in_rank, const int64_t *in_shape, int *out_rank, int64_t *out_shape) {
    pool2d_layer *p = l->self;
    if (in_rank != 3)
        return nmz__fail(NMZ_ERR_SHAPE,
                         "pool2d needs [channels, height, width] input (got rank %d); create the net with an image "
                         "shape like 1x28x28",
                         in_rank);
    p->C = in_shape[0];
    p->H = in_shape[1];
    p->W = in_shape[2];
    if (p->H < p->kh || p->W < p->kw)
        return nmz__fail(NMZ_ERR_SHAPE,
                         "%s pool window %" PRId64 "x%" PRId64 " is larger than the input %" PRId64 "x%" PRId64,
                         nmz_pool_name(p->kind), p->kh, p->kw, p->H, p->W);
    p->OH = (p->H - p->kh) / p->sh + 1;
    p->OW = (p->W - p->kw) / p->sw + 1;
    *out_rank = 3;
    out_shape[0] = p->C;
    out_shape[1] = p->OH;
    out_shape[2] = p->OW;
    return NMZ_OK;
}

static void p2_emit(const nmz_ctx *ctx, const pool2d_layer *p, nmz_trace_phase ph, int n, const nmz_trace_item *it) {
    nmz_trace_scalar sc[4] = {
        {"kh", (double)p->kh}, {"kw", (double)p->kw}, {"stride_h", (double)p->sh}, {"stride_w", (double)p->sw}};
    nmz_trace_emit(ctx, ph, "pool2d", nmz_pool_name(p->kind), 4, sc, n, it);
}

static nmz_status p2_forward(nmz_layer *l, const nmz_tensor *x, nmz_tensor *y, const nmz_ctx *ctx) {
    pool2d_layer *p = l->self;
    const int64_t planes = x->shape[0] * p->C;
    const int max = p->kind == NMZ_POOL_MAX;
    const size_t in_plane = (size_t)p->H * (size_t)p->W, out_plane = (size_t)p->OH * (size_t)p->OW;
    const double inv = 1.0 / ((double)p->kh * (double)p->kw);
    const float *px;
    float *py;
    int64_t *pa = NULL, bc, oy, ox, ky, kx;
    nmz_status s;
    if (max && (s = nmz__pos_reshape(&p->argmax, y->rank, y->shape)) != NMZ_OK) return s;
    if (!ctx->backend->host_memory && NMZ_FUSED(ctx->backend, pool2d_forward)) { /* a device kernel */
        const nmz_backend *be = ctx->backend;
        const float *dxp = nmz__r(be, x);
        float *dyp = nmz__w(be, y), *dap = max ? nmz__w(be, &p->argmax) : NULL;
        if (!dxp || !dyp || (max && !dap)) return nmz__op_failed();
        s = be->pool2d_forward(be, planes, p->H, p->W, p->kh, p->kw, p->sh, p->sw, p->OH, p->OW, !max, dxp, dyp,
                               max ? NMZ__POS(dap) : NULL);
        if (s != NMZ_ERR_UNSUPPORTED) {
            if (s == NMZ_OK && NMZ_TRACING(ctx)) {
                nmz_trace_item it[3] = {{"x", x}, {"y", y}, {"argmax", &p->view}};
                if (max && (s = nmz__pos_view(&p->argmax, &p->view, y->rank, y->shape)) != NMZ_OK) return s;
                p2_emit(ctx, p, NMZ_TRACE_FORWARD, max ? 3 : 2, it);
            }
            return s;
        }
    }
    if (max && !(pa = NMZ__POS(nmz__hw(&p->argmax)))) return nmz__op_failed();
    px = nmz__hr(x);
    py = nmz__hw(y);
    for (bc = 0; bc < planes; bc++) {
        const float *xp = px + (size_t)bc * in_plane;
        float *yp = py + (size_t)bc * out_plane;
        int64_t *ap = max ? pa + (size_t)bc * out_plane : NULL;
        for (oy = 0; oy < p->OH; oy++)
            for (ox = 0; ox < p->OW; ox++) {
                const int64_t y0 = oy * p->sh, x0 = ox * p->sw;
                if (max) {
                    int64_t best = y0 * p->W + x0;
                    for (ky = 0; ky < p->kh; ky++)
                        for (kx = 0; kx < p->kw; kx++) {
                            int64_t idx = (y0 + ky) * p->W + x0 + kx;
                            if (xp[idx] > xp[best]) best = idx;
                        }
                    yp[oy * p->OW + ox] = xp[best];
                    ap[oy * p->OW + ox] = best;
                } else {
                    double sum = 0.0;
                    for (ky = 0; ky < p->kh; ky++)
                        for (kx = 0; kx < p->kw; kx++) sum += xp[(y0 + ky) * p->W + x0 + kx];
                    yp[oy * p->OW + ox] = (float)(sum * inv);
                }
            }
    }
    if (NMZ_TRACING(ctx)) {
        nmz_trace_item it[3] = {{"x", x}, {"y", y}, {"argmax", &p->view}};
        if (max && (s = nmz__pos_view(&p->argmax, &p->view, y->rank, y->shape)) != NMZ_OK) return s;
        p2_emit(ctx, p, NMZ_TRACE_FORWARD, max ? 3 : 2, it);
    }
    return NMZ_OK;
}

static nmz_status p2_backward(nmz_layer *l, const nmz_tensor *x, const nmz_tensor *y, const nmz_tensor *dy,
                              nmz_tensor *dx, const nmz_ctx *ctx) {
    pool2d_layer *p = l->self;
    const int64_t planes = x->shape[0] * p->C;
    const int max = p->kind == NMZ_POOL_MAX;
    const size_t in_plane = (size_t)p->H * (size_t)p->W, out_plane = (size_t)p->OH * (size_t)p->OW;
    const float inv = (float)(1.0 / ((double)p->kh * (double)p->kw));
    const float *pdy;
    const int64_t *pa = NULL;
    float *pdx;
    int64_t bc, oy, ox, ky, kx;
    nmz_status s;
    (void)y;
    if (!dx) return NMZ_OK;
    if (max && p->argmax.size != 2 * dy->size) return nmz__fail(NMZ_ERR_STATE, "pool2d: backward without a matching forward");
    if (!ctx->backend->host_memory && NMZ_FUSED(ctx->backend, pool2d_backward)) { /* a device kernel */
        const nmz_backend *be = ctx->backend;
        const float *dgp = nmz__r(be, dy), *dap = max ? nmz__r(be, &p->argmax) : NULL;
        float *ddx = nmz__w(be, dx);
        if (!dgp || !ddx || (max && !dap)) return nmz__op_failed();
        s = be->pool2d_backward(be, planes, p->H, p->W, p->kh, p->kw, p->sh, p->sw, p->OH, p->OW, !max, dgp,
                                max ? NMZ__CPOS(dap) : NULL, ddx);
        if (s != NMZ_ERR_UNSUPPORTED) {
            if (s == NMZ_OK && NMZ_TRACING(ctx)) {
                nmz_trace_item it[3] = {{"dL/dy", dy}, {"dL/dx", dx}, {"argmax", &p->view}};
                if (max && (s = nmz__pos_view(&p->argmax, &p->view, dy->rank, dy->shape)) != NMZ_OK) return s;
                p2_emit(ctx, p, NMZ_TRACE_BACKWARD, max ? 3 : 2, it);
            }
            return s;
        }
    }
    pdy = nmz__hr(dy);
    if (max && !(pa = NMZ__CPOS(nmz__hr(&p->argmax)))) return nmz__op_failed();
    pdx = nmz__hw(dx);
    memset(pdx, 0, (size_t)dx->size * sizeof(float));
    for (bc = 0; bc < planes; bc++) {
        const float *gp = pdy + (size_t)bc * out_plane;
        float *dp = pdx + (size_t)bc * in_plane;
        if (max) {
            const int64_t *ap = pa + (size_t)bc * out_plane;
            size_t o;
            for (o = 0; o < out_plane; o++) dp[(size_t)ap[o]] += gp[o];
            continue;
        }
        for (oy = 0; oy < p->OH; oy++)
            for (ox = 0; ox < p->OW; ox++) {
                const float g = gp[oy * p->OW + ox] * inv;
                for (ky = 0; ky < p->kh; ky++)
                    for (kx = 0; kx < p->kw; kx++) dp[(oy * p->sh + ky) * p->W + ox * p->sw + kx] += g;
            }
    }
    if (NMZ_TRACING(ctx)) {
        nmz_trace_item it[3] = {{"dL/dy", dy}, {"dL/dx", dx}, {"argmax", &p->view}};
        if (max && (s = nmz__pos_view(&p->argmax, &p->view, dy->rank, dy->shape)) != NMZ_OK) return s;
        p2_emit(ctx, p, NMZ_TRACE_BACKWARD, max ? 3 : 2, it);
    }
    return NMZ_OK;
}

/* config: u32 kind (0 max, 1 avg), sizes kh, kw, sh, sw (u32 in format 3) */
static nmz_status p2_save(const nmz_layer *l, nmz_writer *w) {
    const pool2d_layer *p = l->self;
    nmz_write_u32(w, (uint32_t)p->kind);
    nmz_write_size(w, p->kh);
    nmz_write_size(w, p->kw);
    nmz_write_size(w, p->sh);
    return nmz_write_size(w, p->sw);
}

static nmz_status p2_load(nmz_layer **out, nmz_reader *r) {
    uint32_t kind = 0;
    int64_t kh = 0, kw = 0, sh = 0, sw = 0;
    nmz_read_u32(r, &kind);
    nmz_read_size(r, &kh);
    nmz_read_size(r, &kw);
    nmz_read_size(r, &sh);
    if (nmz_read_size(r, &sw) != NMZ_OK) return r->err;
    if (kind >= NMZ_POOL_COUNT || kh == 0 || kw == 0 || sh == 0 || sw == 0)
        return nmz__fail(NMZ_ERR_FORMAT, "corrupt pool2d config");
    *out = nmz_layer_pool2d((nmz_pool)kind, kh, kw, sh, sw);
    return *out ? NMZ_OK : NMZ_ERR_NOMEM;
}

static void p2_describe(const nmz_layer *l, char *buf, size_t n) {
    const pool2d_layer *p = l->self;
    snprintf(buf, n,
             "pool2d %s %" PRId64 "x%" PRId64 "x%" PRId64 "->%" PRId64 "x%" PRId64 "x%" PRId64 " (%" PRId64 "x%" PRId64
             ", stride %" PRId64 "x%" PRId64 ")",
             nmz_pool_name(p->kind), p->C, p->H, p->W, p->C, p->OH, p->OW, p->kh, p->kw, p->sh, p->sw);
}

static void p2_destroy(nmz_layer *l) {
    pool2d_layer *p = l->self;
    if (p) {
        nmz_tensor_free(&p->argmax);
        nmz_tensor_free(&p->view);
    }
    free(p);
}

static int p2_buffers(nmz_layer *l, nmz_tensor **out, int max) {
    pool2d_layer *p = l->self;
    nmz_tensor *all[] = {&p->argmax, &p->view};
    return nmz__list(out, max, (int)(sizeof all / sizeof all[0]), all);
}

/* max: the argmax (two floats a position); traced, its floats on the host and the events */
static void p2_memory(nmz_layer *l, int64_t rows, int64_t T, int training, nmz_memory_plan *p) {
    pool2d_layer *q = l->self;
    const int max = q->kind == NMZ_POOL_MAX;
    const size_t n = nmz__plan_floats(rows, l->out_rank, l->out_shape, T);
    nmz__plan_item it[3];
    if (max) nmz__plan_floats_of(p, &q->argmax, nmz__mul_sat(2, n));
    if (!nmz__plan_traced(p)) return;
    if (max) {
        nmz__plan_host(p, &q->argmax, nmz__mul_sat(2, n));
        nmz__plan_host(p, &q->view, n);
    }
    it[0] = nmz__plan_io(p, "x", NMZ__IO_X);
    it[1] = nmz__plan_io(p, "y", NMZ__IO_Y);
    it[2] = nmz__plan_it("argmax", &q->view, n);
    nmz__plan_event(p, NMZ_TRACE_FORWARD, "pool2d", nmz_pool_name(q->kind), 0, max ? 3 : 2, it);
    if (!training || !nmz__plan_has_dx(p)) return;
    it[0] = nmz__plan_io(p, "dL/dy", NMZ__IO_DY);
    it[1] = nmz__plan_io(p, "dL/dx", NMZ__IO_DX);
    nmz__plan_event(p, NMZ_TRACE_BACKWARD, "pool2d", nmz_pool_name(q->kind), 0, max ? 3 : 2, it);
}

const nmz_layer_ops nmz__pool2d_ops = {"pool2d",   p2_setup, no_init,     p2_forward, p2_backward, no_params,
                                       no_param,   p2_save,  p2_load,     p2_describe, p2_destroy, NULL,
                                       NMZ_LAYER_BACKEND, NULL,  p2_buffers, p2_memory};

const nmz_tensor *nmz__pool2d_argmax(const nmz_layer *l) {
    const pool2d_layer *p = l && l->ops == &nmz__pool2d_ops ? l->self : NULL;
    return p && p->kind == NMZ_POOL_MAX ? &p->argmax : NULL;
}

nmz_layer *nmz_layer_pool2d(nmz_pool kind, int64_t kh, int64_t kw, int64_t sh, int64_t sw) {
    pool2d_layer *p;
    nmz_layer *l;
    if ((int)kind < 0 || kind >= NMZ_POOL_COUNT) {
        nmz__fail(NMZ_ERR_ARG, "pool2d: unknown kind %d (max or avg)", (int)kind);
        return NULL;
    }
    if (sh == 0) sh = kh;
    if (sw == 0) sw = kw;
    if (kh <= 0 || kw <= 0 || sh <= 0 || sw <= 0) {
        nmz__fail(NMZ_ERR_ARG,
                  "pool2d needs a window and strides of 1 or more (got %" PRId64 "x%" PRId64 ", stride %" PRId64
                  "x%" PRId64 ")",
                  kh, kw, sh, sw);
        return NULL;
    }
    p = calloc(1, sizeof *p);
    if (!p) {
        nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        return NULL;
    }
    p->kind = kind;
    p->kh = kh;
    p->kw = kw;
    p->sh = sh;
    p->sw = sw;
    l = nmz_layer_alloc(&nmz__pool2d_ops, p);
    if (!l) free(p);
    return l;
}
