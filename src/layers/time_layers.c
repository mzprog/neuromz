/* time_layers.c — one vector per sequence, for a dense head after a
 * recurrent layer or a Transformer block. On a device
 * with the steps ops it runs there, bit for bit the host's
 * numbers; otherwise the loops below run on the host.
 *
 *   last_step   x [T, H] → y [H],  y = x_{T−1}
 *               backward: ∂L/∂x_{T−1} = ∂L/∂y, every other step gets 0
 *   time_mean   x [T, H] → y [H],  y = (1/T) Σ_t x_t
 *               backward: ∂L/∂x_t = ∂L/∂y / T for every t
 *
 * Both compute from the actual T of the batch, so they also work after a
 * layer whose time dimension is NMZ_ANY_LENGTH. */
#include "internal.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct time_layer {
    int mean; /* 0 last_step, 1 time_mean */
    int64_t H;
} time_layer;

static const char *t_type(const time_layer *t) { return t->mean ? "time_mean" : "last_step"; }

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

static nmz_status t_setup(nmz_layer *l, int in_rank, const int64_t *in_shape, int *out_rank, int64_t *out_shape) {
    time_layer *t = l->self;
    if (in_rank != 2)
        return nmz__fail(NMZ_ERR_SHAPE,
                         "%s needs [steps, features] per sample (after rnn, lstm, gru or a Transformer block), got "
                         "rank %d",
                         t->mean ? "mean" : "last", in_rank);
    t->H = in_shape[1];
    *out_rank = 1;
    out_shape[0] = t->H;
    return NMZ_OK;
}

static void t_emit(const nmz_ctx *ctx, const time_layer *t, nmz_trace_phase ph, int64_t T, int n,
                   const nmz_trace_item *it) {
    nmz_trace_scalar sc[1] = {{"steps", (double)T}};
    nmz_trace_emit(ctx, ph, t_type(t), "", 1, sc, n, it);
}

static nmz_status t_forward(nmz_layer *l, const nmz_tensor *x, nmz_tensor *y, const nmz_ctx *ctx) {
    time_layer *t = l->self;
    const int64_t B = x->shape[0], T = x->shape[1], H = t->H;
    const float *px;
    float *py;
    int64_t b, s, h;
    int done = 0;
    if (T < 1) return nmz__fail(NMZ_ERR_SHAPE, "%s: the sequence has no steps", t->mean ? "mean" : "last");
    if (!ctx->backend->host_memory && NMZ_FUSED(ctx->backend, steps_forward)) { /* a device kernel */
        const nmz_backend *be = ctx->backend;
        const float *dxp = nmz__r(be, x);
        float *dyp = nmz__w(be, y);
        nmz_status st;
        if (!dxp || !dyp) return nmz__op_failed();
        st = be->steps_forward(be, B, T, H, t->mean, dxp, dyp);
        if (st != NMZ_OK && st != NMZ_ERR_UNSUPPORTED) return st;
        done = st == NMZ_OK;
    }
    px = done ? NULL : nmz__hr(x);
    py = done ? NULL : nmz__hw(y);
    for (b = 0; !done && b < B; b++) {
        const float *xb = px + (size_t)b * T * H;
        float *yb = py + (size_t)b * H;
        if (!t->mean) {
            memcpy(yb, xb + (size_t)(T - 1) * H, (size_t)H * sizeof(float));
            continue;
        }
        for (h = 0; h < H; h++) {
            double sum = 0.0;
            for (s = 0; s < T; s++) sum += xb[(size_t)s * H + h];
            yb[h] = (float)(sum / (double)T);
        }
    }
    if (NMZ_TRACING(ctx)) {
        nmz_trace_item it[2] = {{"x", x}, {"y", y}};
        t_emit(ctx, t, NMZ_TRACE_FORWARD, T, 2, it);
    }
    return NMZ_OK;
}

static nmz_status t_backward(nmz_layer *l, const nmz_tensor *x, const nmz_tensor *y, const nmz_tensor *dy,
                             nmz_tensor *dx, const nmz_ctx *ctx) {
    time_layer *t = l->self;
    const int64_t B = x->shape[0], T = x->shape[1], H = t->H;
    const float *pdy;
    float *pdx;
    int64_t b, s, h;
    int done = 0;
    (void)y;
    if (!dx) return NMZ_OK;
    if (!ctx->backend->host_memory && NMZ_FUSED(ctx->backend, steps_backward)) { /* a device kernel */
        const nmz_backend *be = ctx->backend;
        const float *dgp = nmz__r(be, dy);
        float *ddx = nmz__w(be, dx);
        nmz_status st;
        if (!dgp || !ddx) return nmz__op_failed();
        st = be->steps_backward(be, B, T, H, t->mean, dgp, ddx);
        if (st != NMZ_OK && st != NMZ_ERR_UNSUPPORTED) return st;
        done = st == NMZ_OK;
    }
    pdy = done ? NULL : nmz__hr(dy);
    pdx = done ? NULL : nmz__hw(dx);
    if (!done && !t->mean) memset(pdx, 0, (size_t)dx->size * sizeof(float));
    for (b = 0; !done && b < B; b++) {
        const float *gb = pdy + (size_t)b * H;
        float *db = pdx + (size_t)b * T * H;
        if (!t->mean) {
            memcpy(db + (size_t)(T - 1) * H, gb, (size_t)H * sizeof(float));
            continue;
        }
        for (s = 0; s < T; s++)
            for (h = 0; h < H; h++) db[(size_t)s * H + h] = gb[h] / (float)T;
    }
    if (NMZ_TRACING(ctx)) {
        nmz_trace_item it[2] = {{"dL/dy", dy}, {"dL/dx", dx}};
        t_emit(ctx, t, NMZ_TRACE_BACKWARD, T, 2, it);
    }
    return NMZ_OK;
}

static nmz_status t_save(const nmz_layer *l, nmz_writer *w) {
    (void)l;
    (void)w;
    return NMZ_OK;
}

static nmz_status last_load(nmz_layer **out, nmz_reader *r) {
    (void)r;
    *out = nmz_layer_last_step();
    return *out ? NMZ_OK : NMZ_ERR_NOMEM;
}

static nmz_status mean_load(nmz_layer **out, nmz_reader *r) {
    (void)r;
    *out = nmz_layer_time_mean();
    return *out ? NMZ_OK : NMZ_ERR_NOMEM;
}

static void t_describe(const nmz_layer *l, char *buf, size_t n) {
    const time_layer *t = l->self;
    if (l->in_rank == 2 && l->in_shape[0] != NMZ_ANY_LENGTH)
        snprintf(buf, n, "%s %" PRId64 "x%" PRId64 "->%" PRId64 " (%s)", t_type(t), l->in_shape[0], t->H, t->H,
                 t->mean ? "mean over the steps" : "the last step");
    else
        snprintf(buf, n, "%s Tx%" PRId64 "->%" PRId64 " (%s)", t_type(t), t->H, t->H,
                 t->mean ? "mean over the steps" : "the last step");
}

static void t_destroy(nmz_layer *l) { free(l->self); }

/* a device without the steps' kernels: the host path (its input, output and their gradients there); traced, the
 * events */
static void t_memory(nmz_layer *l, int64_t rows, int64_t T, int training, nmz_memory_plan *p) {
    const time_layer *t = l->self;
    const nmz_backend *be = nmz__plan_backend(p);
    nmz__plan_item it[2];
    int k;
    (void)rows, (void)T;
    if (be && !be->host_memory && !(NMZ_FUSED(be, steps_forward) && (!training || NMZ_FUSED(be, steps_backward))))
        for (k = 0; k < 4; k++) {
            it[0] = nmz__plan_io(p, "", k);
            nmz__plan_host(p, it[0].t, it[0].n);
        }
    if (!nmz__plan_traced(p)) return;
    it[0] = nmz__plan_io(p, "x", NMZ__IO_X);
    it[1] = nmz__plan_io(p, "y", NMZ__IO_Y);
    nmz__plan_event(p, NMZ_TRACE_FORWARD, t_type(t), "", 0, 2, it);
    if (!training || !nmz__plan_has_dx(p)) return;
    it[0] = nmz__plan_io(p, "dL/dy", NMZ__IO_DY);
    it[1] = nmz__plan_io(p, "dL/dx", NMZ__IO_DX);
    nmz__plan_event(p, NMZ_TRACE_BACKWARD, t_type(t), "", 0, 2, it);
}

const nmz_layer_ops nmz__last_step_ops = {"last_step", t_setup, no_init,   t_forward,  t_backward, no_params,
                                          no_param,    t_save,  last_load, t_describe, t_destroy,  NULL,
                                          NMZ_LAYER_BACKEND, NULL, NULL, t_memory};
const nmz_layer_ops nmz__time_mean_ops = {"time_mean", t_setup, no_init,   t_forward,  t_backward, no_params,
                                          no_param,    t_save,  mean_load, t_describe, t_destroy,  NULL,
                                          NMZ_LAYER_BACKEND, NULL, NULL, t_memory};

static nmz_layer *make(int mean) {
    time_layer *t = calloc(1, sizeof *t);
    nmz_layer *l;
    if (!t) {
        nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        return NULL;
    }
    t->mean = mean;
    l = nmz_layer_alloc(mean ? &nmz__time_mean_ops : &nmz__last_step_ops, t);
    if (!l) free(t);
    return l;
}

nmz_layer *nmz_layer_last_step(void) { return make(0); }
nmz_layer *nmz_layer_time_mean(void) { return make(1); }
