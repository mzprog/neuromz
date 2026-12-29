/* layernorm.c — layer normalisation, a building block of a decoder-only
 * Transformer. Every layer works on [B, T, D].
 *
 * layernorm     per row of D numbers: μ = mean, σ² = mean((x − μ)²),
 *               x̂ = (x − μ)/√(σ² + ε),  y = g ⊙ x̂ + b
 *               backward: ∂L/∂x̂ = ∂L/∂y ⊙ g,  ∂L/∂g += Σ ∂L/∂y ⊙ x̂,
 *               ∂L/∂b += Σ ∂L/∂y,
 *               ∂L/∂x = (∂L/∂x̂ − mean(∂L/∂x̂) − x̂ ⊙ mean(∂L/∂x̂ ⊙ x̂)) / √(σ² + ε) */
#include "internal.h"
#include "transformer_parts.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ============================================================= layernorm */

typedef struct ln_layer {
    int64_t D;
    float eps;
    nmz_tensor g, b, dg, db;
    nmz_tensor xhat, mean, rstd; /* of the last forward: [B,T,D], [B,T], [B,T] */
    nmz_tensor dxhat;
} ln_layer;

static nmz_status ln_setup(nmz_layer *l, int in_rank, const int64_t *in_shape, int *out_rank, int64_t *out_shape) {
    ln_layer *n = l->self;
    int i;
    nmz_status s;
    if (in_rank < 1) return nmz__fail(NMZ_ERR_SHAPE, "layernorm needs at least one dimension");
    n->D = in_shape[in_rank - 1];
    if ((s = nmz_tensor_init(&n->g, 1, &n->D)) != NMZ_OK || (s = nmz_tensor_init(&n->b, 1, &n->D)) != NMZ_OK ||
        (s = nmz__tensor_shape_only(&n->dg, 1, &n->D)) != NMZ_OK || (s = nmz__tensor_shape_only(&n->db, 1, &n->D)) != NMZ_OK)
        return s;
    *out_rank = in_rank;
    for (i = 0; i < in_rank; i++) out_shape[i] = in_shape[i];
    return NMZ_OK;
}

static nmz_status ln_init(nmz_layer *l, nmz_rng *rng, const nmz_layer *next) {
    ln_layer *n = l->self;
    int64_t i;
    (void)rng;
    (void)next;
    {
        float *g = nmz__hw(&n->g);
        for (i = 0; i < n->g.size; i++) g[i] = 1.0f; /* starts as a pure normalisation */
    }
    nmz_tensor_zero(&n->b);
    return NMZ_OK;
}

/* The CPU kernels: the reference loops (statistics in double). */
nmz_status nmz__cpu_layernorm_forward(const nmz_backend *be, size_t rows, int64_t D, float eps, const float *x,
                                      const float *g, const float *b, float *y, float *xhat, float *mean,
                                      float *rstd) {
    size_t r;
    int64_t k;
    (void)be;
    for (r = 0; r < rows; r++) {
        const float *xr = x + r * (size_t)D;
        float *xh = xhat + r * (size_t)D, *yr = y + r * (size_t)D;
        double mu = 0.0, var = 0.0, rs;
        for (k = 0; k < D; k++) mu += xr[k];
        mu /= (double)D;
        for (k = 0; k < D; k++) var += ((double)xr[k] - mu) * ((double)xr[k] - mu);
        var /= (double)D;
        rs = 1.0 / sqrt(var + eps);
        mean[r] = (float)mu;
        rstd[r] = (float)rs;
        for (k = 0; k < D; k++) {
            xh[k] = (float)(((double)xr[k] - mu) * rs);
            yr[k] = g[k] * xh[k] + b[k];
        }
    }
    return NMZ_OK;
}

nmz_status nmz__cpu_layernorm_backward(const nmz_backend *be, size_t rows, int64_t D, const float *dy,
                                       const float *xhat, const float *rstd, const float *gain, float *dx, float *dg,
                                       float *db, float *dxhat) {
    double stack[1024], *acc = D <= 512 ? stack : malloc(nmz__mul_sat(2 * sizeof *acc, (size_t)D)), *ag, *ab;
    size_t r;
    int64_t k;
    (void)be;
    if (!acc) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    ag = acc;
    ab = acc + D;
    for (k = 0; k < 2 * D; k++) acc[k] = 0.0;
    for (r = 0; r < rows; r++) {
        const float *g = dy + r * (size_t)D, *xh = xhat + r * (size_t)D;
        double m1 = 0.0, m2 = 0.0, rs = rstd[r];
        for (k = 0; k < D; k++) {
            double dxh = (double)g[k] * gain[k];
            ag[k] += (double)g[k] * xh[k];
            ab[k] += g[k];
            m1 += dxh;
            m2 += dxh * xh[k];
            if (dxhat) dxhat[r * (size_t)D + (size_t)k] = (float)dxh;
        }
        m1 /= (double)D;
        m2 /= (double)D;
        if (dx) {
            float *o = dx + r * (size_t)D;
            for (k = 0; k < D; k++) o[k] = (float)(rs * ((double)g[k] * gain[k] - m1 - xh[k] * m2));
        }
    }
    for (k = 0; k < D; k++) {
        dg[k] += (float)ag[k];
        db[k] += (float)ab[k];
    }
    if (acc != stack) free(acc);
    return NMZ_OK;
}

static nmz_status ln_forward(nmz_layer *l, const nmz_tensor *x, nmz_tensor *y, const nmz_ctx *ctx) {
    ln_layer *n = l->self;
    const nmz_backend *be = ctx->backend;
    const int64_t D = n->D;
    size_t rows = (size_t)(x->size / D);
    int64_t shape[NMZ_MAX_RANK];
    const float *px, *pg, *pb;
    float *py, *pxh, *pm, *pr;
    nmz_status s;
    if ((s = shape_like(&n->xhat, x)) != NMZ_OK) return s;
    memcpy(shape, x->shape, sizeof shape);
    if ((s = nmz_tensor_reshape(&n->mean, x->rank - 1, shape)) != NMZ_OK ||
        (s = nmz_tensor_reshape(&n->rstd, x->rank - 1, shape)) != NMZ_OK)
        return s;
    px = nmz__r(be, x);
    pg = nmz__r(be, &n->g);
    pb = nmz__r(be, &n->b);
    py = nmz__w(be, y);
    pxh = nmz__w(be, &n->xhat);
    pm = nmz__w(be, &n->mean);
    pr = nmz__w(be, &n->rstd);
    if (!px || !pg || !pb || !py || !pxh || !pm || !pr) return nmz__op_failed();
    if ((s = be->layernorm_forward(be, rows, D, n->eps, px, pg, pb, py, pxh, pm, pr)) != NMZ_OK) return s;
    if (NMZ_TRACING(ctx)) {
        nmz_trace_scalar sc[1] = {{"epsilon", n->eps}};
        nmz_trace_item it[7] = {{"x", x}, {"mean", &n->mean}, {"rstd", &n->rstd}, {"x_hat", &n->xhat},
                                {"g", &n->g}, {"b", &n->b}, {"y", y}};
        nmz_trace_emit(ctx, NMZ_TRACE_FORWARD, "layernorm", NULL, 1, sc, 7, it);
    }
    return NMZ_OK;
}

static nmz_status ln_backward(nmz_layer *l, const nmz_tensor *x, const nmz_tensor *y, const nmz_tensor *dy,
                              nmz_tensor *dx, const nmz_ctx *ctx) {
    ln_layer *n = l->self;
    const nmz_backend *be = ctx->backend;
    const int64_t D = n->D;
    size_t rows = (size_t)(x->size / D);
    int tracing = NMZ_TRACING(ctx);
    const float *pdy, *pxh, *pr, *pg;
    float *pdx = NULL, *pdg, *pdb, *pdxh = NULL;
    nmz_status s;
    (void)y;
    if (n->xhat.size != x->size) return nmz__fail(NMZ_ERR_STATE, "layernorm: backward without a matching forward");
    if (tracing) {
        if ((s = shape_like(&n->dxhat, x)) != NMZ_OK) return s;
        if (!(pdxh = nmz__w(be, &n->dxhat))) return nmz__op_failed();
    }
    pdy = nmz__r(be, dy);
    pxh = nmz__r(be, &n->xhat);
    pr = nmz__r(be, &n->rstd);
    pg = nmz__r(be, &n->g);
    pdg = nmz__u(be, &n->dg);
    pdb = nmz__u(be, &n->db);
    if (dx) pdx = nmz__w(be, dx);
    if (!pdy || !pxh || !pr || !pg || !pdg || !pdb || (dx && !pdx)) return nmz__op_failed();
    if ((s = be->layernorm_backward(be, rows, D, pdy, pxh, pr, pg, pdx, pdg, pdb, pdxh)) != NMZ_OK) return s;
    if (tracing) {
        nmz_trace_item it[5] = {{"dL/dy", dy}, {"dL/dx_hat", &n->dxhat}, {"dL/dg", &n->dg}, {"dL/db", &n->db},
                                {"dL/dx", dx}};
        nmz_trace_emit(ctx, NMZ_TRACE_BACKWARD, "layernorm", NULL, 0, NULL, dx ? 5 : 4, it);
    }
    return NMZ_OK;
}

static int ln_param_count(const nmz_layer *l) {
    (void)l;
    return 2;
}

static nmz_param ln_param(nmz_layer *l, int i) {
    ln_layer *n = l->self;
    nmz_param none = {NULL, NULL, NULL};
    return i == 0 ? mkparam("g", &n->g, &n->dg) : i == 1 ? mkparam("b", &n->b, &n->db) : none;
}

static nmz_status ln_save(const nmz_layer *l, nmz_writer *w) { return nmz_write_f32(w, ((const ln_layer *)l->self)->eps); }

static nmz_status ln_load(nmz_layer **out, nmz_reader *r) {
    float eps = 0;
    if (nmz_read_f32(r, &eps) != NMZ_OK) return r->err;
    if (!(eps > 0.0f && eps < 1.0f)) return nmz__fail(NMZ_ERR_FORMAT, "corrupt layernorm config");
    *out = nmz_layer_layernorm();
    if (!*out) return NMZ_ERR_NOMEM;
    ((ln_layer *)(*out)->self)->eps = eps;
    return NMZ_OK;
}

static void ln_describe(const nmz_layer *l, char *buf, size_t n) {
    snprintf(buf, n, "layernorm %" PRId64 " (gain + bias)", ((const ln_layer *)l->self)->D);
}

static void ln_destroy(nmz_layer *l) {
    ln_layer *n = l->self;
    if (!n) return;
    nmz_tensor_free(&n->g);
    nmz_tensor_free(&n->b);
    nmz_tensor_free(&n->dg);
    nmz_tensor_free(&n->db);
    nmz_tensor_free(&n->xhat);
    nmz_tensor_free(&n->mean);
    nmz_tensor_free(&n->rstd);
    nmz_tensor_free(&n->dxhat);
    free(n);
}

static int ln_buffers(nmz_layer *l, nmz_tensor **out, int max) {
    ln_layer *n = l->self;
    nmz_tensor *all[] = {&n->xhat, &n->mean, &n->rstd, &n->dxhat};
    return nmz__list(out, max, (int)(sizeof all / sizeof all[0]), all);
}

/* x̂, each row's mean, 1/σ; traced, ∂L/∂x̂ and the events */
static void ln_memory(nmz_layer *l, int64_t rows, int64_t T, int training, nmz_memory_plan *p) {
    ln_layer *n = l->self;
    const size_t nx = nmz__plan_floats(rows, l->in_rank, l->in_shape, T), nr = nx / (size_t)n->D;
    nmz__plan_item it[7];
    nmz__plan_batch(p, &n->xhat, rows, l->in_rank, l->in_shape, T);
    nmz__plan_batch(p, &n->mean, rows, l->in_rank - 1, l->in_shape, T);
    nmz__plan_batch(p, &n->rstd, rows, l->in_rank - 1, l->in_shape, T);
    if (!nmz__plan_traced(p)) return;
    it[0] = nmz__plan_io(p, "x", NMZ__IO_X);
    it[1] = nmz__plan_it("mean", &n->mean, nr);
    it[2] = nmz__plan_it("rstd", &n->rstd, nr);
    it[3] = nmz__plan_it("x_hat", &n->xhat, nx);
    it[4] = nmz__plan_param("g", &n->g);
    it[5] = nmz__plan_param("b", &n->b);
    it[6] = nmz__plan_io(p, "y", NMZ__IO_Y);
    nmz__plan_event(p, NMZ_TRACE_FORWARD, "layernorm", "", 0, 7, it);
    if (!training) return;
    nmz__plan_floats_of(p, &n->dxhat, nx);
    it[0] = nmz__plan_io(p, "dL/dy", NMZ__IO_DY);
    it[1] = nmz__plan_it("dL/dx_hat", &n->dxhat, nx);
    it[2] = nmz__plan_it("dL/dg", &n->dg, (size_t)n->g.size);
    it[3] = nmz__plan_it("dL/db", &n->db, (size_t)n->b.size);
    it[4] = nmz__plan_io(p, "dL/dx", NMZ__IO_DX);
    nmz__plan_event(p, NMZ_TRACE_BACKWARD, "layernorm", "", 0, nmz__plan_has_dx(p) ? 5 : 4, it);
}

const nmz_layer_ops nmz__layernorm_ops = {"layernorm",    ln_setup, ln_init, ln_forward, ln_backward,
                                          ln_param_count, ln_param, ln_save, ln_load,    ln_describe,
                                          ln_destroy,     NULL,     NMZ_LAYER_BACKEND, NULL,
                                          ln_buffers,     ln_memory};

nmz_layer *nmz_layer_layernorm(void) {
    ln_layer *n = calloc(1, sizeof *n);
    nmz_layer *l;
    if (!n) {
        nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        return NULL;
    }
    n->eps = NMZ_LAYERNORM_EPS;
    l = nmz_layer_alloc(&nmz__layernorm_ops, n);
    if (!l) free(n);
    return l;
}
