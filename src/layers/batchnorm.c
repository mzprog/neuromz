/* batchnorm.c — batch normalisation (Ioffe & Szegedy 2015).
 * On a device with the batchnorm ops it
 * runs there (the sums in another order: within float rounding of the host);
 * otherwise the loops below run on the host.
 *
 * One feature f is normalised over every value that belongs to it in the
 * batch: for [F] inputs the B values x[b, f]; for [C, H, W] the B·H·W
 * values of channel c (a convolution's filter is one feature everywhere);
 * for [T, F] the B·T values x[b, t, f]. With N of them:
 *
 *   training:   μ = (1/N) Σ x        σ² = (1/N) Σ (x − μ)²      (the batch's)
 *               running_mean ← (1 − m)·running_mean + m·μ
 *               running_var  ← (1 − m)·running_var  + m·σ²·N/(N − 1)
 *   evaluation: μ, σ² = running_mean, running_var
 *   x̂ = (x − μ)/√(σ² + ε)            y = γ ⊙ x̂ + β
 *
 * backward, training (μ and σ² depend on every x of the feature):
 *   ∂L/∂x̂ = ∂L/∂y ⊙ γ
 *   ∂L/∂x  = (1/√(σ² + ε)) · (∂L/∂x̂ − mean(∂L/∂x̂) − x̂ ⊙ mean(∂L/∂x̂ ⊙ x̂))
 * backward, evaluation (μ and σ² are constants):  ∂L/∂x = ∂L/∂x̂ / √(σ² + ε)
 * both:  ∂L/∂γ += Σ ∂L/∂y ⊙ x̂,   ∂L/∂β += Σ ∂L/∂y.
 *
 * A training batch with N = 1 has no variance (x̂ would be 0 for every
 * input): such a batch is normalised with the running statistics, as in
 * evaluation, and they are not updated. The running statistics live in the
 * layer's configuration bytes (they are not trained by gradients). */
#include "internal.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct bn_layer {
    float momentum, eps;
    int64_t F;        /* features                                              */
    int rank;         /* per-sample input rank: 1 [F], 2 [T, F], 3 [C, H, W]   */
    int loaded;       /* running statistics came from a file (F is fixed)      */
    int batch_stats;  /* the last forward used the batch's statistics          */
    nmz_tensor gamma, beta, dgamma, dbeta;           /* [F]                         */
    nmz_tensor rmean, rvar;                          /* [F] running statistics      */
    nmz_tensor mean, var, rstd;                      /* [F] of the last forward     */
    nmz_tensor xhat, dxhat;                          /* like x                      */
} bn_layer;

/* x[(o·F + f)·inner + s]: o over the batch (and steps), s over H·W */
static void bn_dims(const bn_layer *n, const nmz_tensor *x, size_t *outer, size_t *inner) {
    if (n->rank == 3) {
        *inner = (size_t)x->shape[2] * (size_t)x->shape[3];
        *outer = (size_t)x->shape[0];
    } else {
        *inner = 1;
        *outer = (size_t)(x->size / n->F);
    }
}

static nmz_status bn_setup(nmz_layer *l, int in_rank, const int64_t *in_shape, int *out_rank, int64_t *out_shape) {
    bn_layer *n = l->self;
    int64_t i, F;
    nmz_status s;
    if (in_rank < 1 || in_rank > 3)
        return nmz__fail(NMZ_ERR_SHAPE, "batchnorm needs [features], [steps, features] or [channels, height, width] "
                                        "per sample (got rank %d)",
                         in_rank);
    F = in_rank == 3 ? in_shape[0] : in_shape[in_rank - 1];
    if (F < 1) return nmz__fail(NMZ_ERR_SHAPE, "batchnorm: the feature dimension must be fixed and positive");
    if (n->loaded && n->F != F)
        return nmz__fail(NMZ_ERR_FORMAT,
                         "batchnorm: the stored running statistics are for %" PRId64
                         " features, the input has %" PRId64,
                         n->F, F);
    n->rank = in_rank;
    if ((s = nmz_tensor_init(&n->gamma, 1, &F)) != NMZ_OK || (s = nmz_tensor_init(&n->beta, 1, &F)) != NMZ_OK ||
        (s = nmz__tensor_shape_only(&n->dgamma, 1, &F)) != NMZ_OK || (s = nmz__tensor_shape_only(&n->dbeta, 1, &F)) != NMZ_OK ||
        (s = nmz_tensor_init(&n->mean, 1, &F)) != NMZ_OK || (s = nmz_tensor_init(&n->var, 1, &F)) != NMZ_OK ||
        (s = nmz_tensor_init(&n->rstd, 1, &F)) != NMZ_OK)
        return s;
    if (!n->loaded) {
        float *v;
        if ((s = nmz_tensor_init(&n->rmean, 1, &F)) != NMZ_OK || (s = nmz_tensor_init(&n->rvar, 1, &F)) != NMZ_OK)
            return s;
        v = nmz__hw(&n->rvar);
        for (i = 0; v && i < F; i++) v[i] = 1.0f; /* (measuring: nothing to write) */
        n->F = F;
    }
    {
        float *g = nmz__hw(&n->gamma);
        for (i = 0; g && i < F; i++) g[i] = 1.0f; /* a file's values replace these */
    }
    *out_rank = in_rank;
    memcpy(out_shape, in_shape, sizeof(int64_t) * (size_t)in_rank);
    return NMZ_OK;
}

static nmz_status bn_init(nmz_layer *l, nmz_rng *rng, const nmz_layer *next) {
    bn_layer *n = l->self;
    float *g = nmz__hw(&n->gamma), *rv = nmz__hw(&n->rvar);
    int64_t i;
    (void)rng;
    (void)next;
    nmz_tensor_zero(&n->beta);
    nmz_tensor_zero(&n->rmean);
    for (i = 0; i < n->F; i++) g[i] = rv[i] = 1.0f; /* starts as a pure normalisation */
    return NMZ_OK;
}

static nmz_status bn_forward(nmz_layer *l, const nmz_tensor *x, nmz_tensor *y, const nmz_ctx *ctx) {
    bn_layer *n = l->self;
    const int64_t F = n->F;
    size_t outer, inner, N, o, k;
    const float *px, *g, *b;
    float *py, *pxh, *pm, *pv, *pr, *rm, *rv;
    int64_t f;
    int done = 0;
    nmz_status s;
    bn_dims(n, x, &outer, &inner);
    N = outer * inner;
    if ((s = nmz_tensor_reshape(&n->xhat, x->rank, x->shape)) != NMZ_OK) return s;
    n->batch_stats = ctx->training && N > 1;
    if (!ctx->backend->host_memory && NMZ_FUSED(ctx->backend, batchnorm_forward)) { /* a device kernel */
        const nmz_backend *be = ctx->backend;
        const float *dxp = nmz__r(be, x), *dg = nmz__r(be, &n->gamma), *dbt = nmz__r(be, &n->beta);
        float *dyp = nmz__w(be, y), *dxh = nmz__w(be, &n->xhat), *dm = nmz__w(be, &n->mean), *dv = nmz__w(be, &n->var),
              *dr = nmz__w(be, &n->rstd), *drm = nmz__u(be, &n->rmean), *drv = nmz__u(be, &n->rvar);
        if (!dxp || !dg || !dbt || !dyp || !dxh || !dm || !dv || !dr || !drm || !drv) return nmz__op_failed();
        s = be->batchnorm_forward(be, outer, F, inner, n->batch_stats, (double)n->momentum, (double)n->eps, dxp, dg, dbt,
                                  dyp, dxh, dm, dv, dr, drm, drv);
        if (s != NMZ_OK && s != NMZ_ERR_UNSUPPORTED) return s;
        done = s == NMZ_OK;
    }
    px = done ? NULL : nmz__hr(x);
    g = done ? NULL : nmz__hr(&n->gamma);
    b = done ? NULL : nmz__hr(&n->beta);
    py = done ? NULL : nmz__hw(y);
    pxh = done ? NULL : nmz__hw(&n->xhat);
    pm = done ? NULL : nmz__hw(&n->mean);
    pv = done ? NULL : nmz__hw(&n->var);
    pr = done ? NULL : nmz__hw(&n->rstd);
    rm = done ? NULL : nmz__hu(&n->rmean);
    rv = done ? NULL : nmz__hu(&n->rvar);
    for (f = 0; !done && f < F; f++) {
        double mu, var, rs;
        if (n->batch_stats) {
            double sum = 0.0, sq = 0.0;
            for (o = 0; o < outer; o++)
                for (k = 0; k < inner; k++) sum += px[(o * (size_t)F + (size_t)f) * inner + k];
            mu = sum / (double)N;
            for (o = 0; o < outer; o++)
                for (k = 0; k < inner; k++) {
                    double d = (double)px[(o * (size_t)F + (size_t)f) * inner + k] - mu;
                    sq += d * d;
                }
            var = sq / (double)N;
            rm[f] = (float)((1.0 - n->momentum) * rm[f] + (double)n->momentum * mu);
            rv[f] = (float)((1.0 - n->momentum) * rv[f] + (double)n->momentum * (sq / (double)(N - 1)));
        } else {
            mu = rm[f];
            var = rv[f];
        }
        rs = 1.0 / sqrt(var + n->eps);
        pm[f] = (float)mu;
        pv[f] = (float)var;
        pr[f] = (float)rs;
        for (o = 0; o < outer; o++)
            for (k = 0; k < inner; k++) {
                size_t e = (o * (size_t)F + (size_t)f) * inner + k;
                pxh[e] = (float)(((double)px[e] - mu) * rs);
                py[e] = g[f] * pxh[e] + b[f];
            }
    }
    if (NMZ_TRACING(ctx)) {
        nmz_trace_scalar sc[4] = {{"momentum", n->momentum}, {"epsilon", n->eps}, {"batch_stats", n->batch_stats},
                                  {"count", (double)N}};
        nmz_trace_item it[9] = {{"x", x},          {"mean", &n->mean},   {"var", &n->var},
                                {"x_hat", &n->xhat}, {"gamma", &n->gamma}, {"beta", &n->beta},
                                {"y", y},          {"running_mean", &n->rmean}, {"running_var", &n->rvar}};
        nmz_trace_emit(ctx, NMZ_TRACE_FORWARD, "batchnorm", n->batch_stats ? "batch" : "running", 4, sc, 9, it);
    }
    return NMZ_OK;
}

static nmz_status bn_backward(nmz_layer *l, const nmz_tensor *x, const nmz_tensor *y, const nmz_tensor *dy,
                              nmz_tensor *dx, const nmz_ctx *ctx) {
    bn_layer *n = l->self;
    const int64_t F = n->F;
    const int tracing = NMZ_TRACING(ctx);
    size_t outer, inner, N, o, k;
    const float *pdy, *pxh, *pr, *g;
    float *pdx = NULL, *pdg, *pdb, *pdxh = NULL;
    int64_t f;
    int done = 0;
    nmz_status s;
    (void)y;
    if (n->xhat.size != x->size) return nmz__fail(NMZ_ERR_STATE, "batchnorm: backward without a matching forward");
    bn_dims(n, x, &outer, &inner);
    N = outer * inner;
    if (tracing && (s = nmz_tensor_reshape(&n->dxhat, x->rank, x->shape)) != NMZ_OK) return s;
    if (!ctx->backend->host_memory && NMZ_FUSED(ctx->backend, batchnorm_backward)) { /* a device kernel */
        const nmz_backend *be = ctx->backend;
        const float *dgy = nmz__r(be, dy), *dxh = nmz__r(be, &n->xhat), *dr = nmz__r(be, &n->rstd),
                    *dg = nmz__r(be, &n->gamma);
        float *ddg = nmz__u(be, &n->dgamma), *ddb = nmz__u(be, &n->dbeta), *ddx = dx ? nmz__w(be, dx) : NULL,
              *ddxh = tracing ? nmz__w(be, &n->dxhat) : NULL;
        if (!dgy || !dxh || !dr || !dg || !ddg || !ddb || (dx && !ddx) || (tracing && !ddxh)) return nmz__op_failed();
        s = be->batchnorm_backward(be, outer, F, inner, n->batch_stats, dgy, dxh, dr, dg, ddg, ddb, ddx, ddxh);
        if (s != NMZ_OK && s != NMZ_ERR_UNSUPPORTED) return s;
        done = s == NMZ_OK;
    }
    if (tracing && !done) pdxh = nmz__hw(&n->dxhat);
    pdy = done ? NULL : nmz__hr(dy);
    pxh = done ? NULL : nmz__hr(&n->xhat);
    pr = done ? NULL : nmz__hr(&n->rstd);
    g = done ? NULL : nmz__hr(&n->gamma);
    pdg = done ? NULL : nmz__hu(&n->dgamma);
    pdb = done ? NULL : nmz__hu(&n->dbeta);
    if (dx && !done) pdx = nmz__hw(dx);
    for (f = 0; !done && f < F; f++) {
        double sdy = 0.0, sdyx = 0.0, m1, m2, rs = pr[f];
        for (o = 0; o < outer; o++)
            for (k = 0; k < inner; k++) {
                size_t e = (o * (size_t)F + (size_t)f) * inner + k;
                sdy += pdy[e];
                sdyx += (double)pdy[e] * pxh[e];
                if (pdxh) pdxh[e] = pdy[e] * g[f];
            }
        pdg[f] += (float)sdyx;
        pdb[f] += (float)sdy;
        if (!pdx) continue;
        /* mean(∂L/∂x̂) and mean(∂L/∂x̂ ⊙ x̂); 0 when μ and σ² were constants */
        m1 = n->batch_stats ? (double)g[f] * sdy / (double)N : 0.0;
        m2 = n->batch_stats ? (double)g[f] * sdyx / (double)N : 0.0;
        for (o = 0; o < outer; o++)
            for (k = 0; k < inner; k++) {
                size_t e = (o * (size_t)F + (size_t)f) * inner + k;
                pdx[e] = (float)(rs * ((double)pdy[e] * g[f] - m1 - pxh[e] * m2));
            }
    }
    if (tracing) {
        nmz_trace_scalar sc[1] = {{"batch_stats", n->batch_stats}};
        nmz_trace_item it[5] = {{"dL/dy", dy}, {"dL/dx_hat", &n->dxhat}, {"dL/dgamma", &n->dgamma},
                                {"dL/dbeta", &n->dbeta}, {"dL/dx", dx}};
        nmz_trace_emit(ctx, NMZ_TRACE_BACKWARD, "batchnorm", n->batch_stats ? "batch" : "running", 1, sc, dx ? 5 : 4,
                       it);
    }
    return NMZ_OK;
}

static int bn_param_count(const nmz_layer *l) {
    (void)l;
    return 2;
}

static nmz_param bn_param(nmz_layer *l, int i) {
    bn_layer *n = l->self;
    nmz_param p = {NULL, NULL, NULL};
    if (i == 0) {
        p.name = "gamma";
        p.value = &n->gamma;
        p.grad = &n->dgamma;
    } else if (i == 1) {
        p.name = "beta";
        p.value = &n->beta;
        p.grad = &n->dbeta;
    }
    return p;
}

/* config: f32 momentum, f32 eps, size F (u32 in format 3), F × f32 running mean, F × f32 running var */
static nmz_status bn_save(const nmz_layer *l, nmz_writer *w) {
    const bn_layer *n = l->self;
    const float *rm = n->rmean.size == n->F ? nmz__hr(&n->rmean) : NULL,
                *rv = n->rvar.size == n->F ? nmz__hr(&n->rvar) : NULL;
    int64_t f;
    nmz_write_f32(w, n->momentum);
    nmz_write_f32(w, n->eps);
    nmz_write_size(w, rm && rv ? n->F : 0);
    for (f = 0; rm && rv && f < n->F; f++) nmz_write_f32(w, rm[f]);
    for (f = 0; rm && rv && f < n->F; f++) nmz_write_f32(w, rv[f]);
    return w->err;
}

static nmz_status bn_load(nmz_layer **out, nmz_reader *r) {
    float m = 0, eps = 0;
    int64_t F = 0, f;
    bn_layer *n;
    nmz_read_f32(r, &m);
    nmz_read_f32(r, &eps);
    if (nmz_read_size(r, &F) != NMZ_OK) return r->err;
    if (!(m > 0.0f && m <= 1.0f) || !(eps > 0.0f && eps < 1.0f))
        return nmz__fail(NMZ_ERR_FORMAT, "corrupt batchnorm config");
    *out = nmz_layer_batchnorm(m, eps);
    if (!*out) return NMZ_ERR_NOMEM;
    n = (*out)->self;
    if (F > 0) {
        float *rm, *rv;
        nmz_status s;
        if ((s = nmz_tensor_init(&n->rmean, 1, &F)) != NMZ_OK || (s = nmz_tensor_init(&n->rvar, 1, &F)) != NMZ_OK) {
            nmz_layer_free(*out);
            *out = NULL;
            return s;
        }
        rm = nmz__hw(&n->rmean);
        rv = nmz__hw(&n->rvar);
        for (f = 0; f < F; f++) { /* (measuring: no arrays, the values are passed over) */
            float v = 0;
            nmz_read_f32(r, &v);
            if (rm) rm[f] = v;
        }
        for (f = 0; f < F; f++) {
            float v = 0;
            nmz_read_f32(r, &v);
            if (rm) rv[f] = v;
        }
        for (f = 0; rm && f < F && r->err == NMZ_OK; f++)
            if (!isfinite(rm[f]) || !(rv[f] >= 0.0f) || !isfinite(rv[f])) {
                nmz_layer_free(*out);
                *out = NULL;
                return nmz__fail(NMZ_ERR_FORMAT, "corrupt batchnorm running statistics");
            }
        n->F = F;
        n->loaded = 1;
    }
    if (r->err != NMZ_OK) {
        nmz_layer_free(*out);
        *out = NULL;
        return r->err;
    }
    return NMZ_OK;
}

static void bn_describe(const nmz_layer *l, char *buf, size_t n) {
    const bn_layer *b = l->self;
    const char *over = b->rank == 3 ? "per channel" : b->rank == 2 ? "per feature over steps" : "per feature";
    snprintf(buf, n, "batchnorm %" PRId64 " %s (momentum %g, eps %g)", b->F, over, (double)b->momentum, (double)b->eps);
}

static void bn_destroy(nmz_layer *l) {
    bn_layer *n = l->self;
    nmz_tensor *all[] = {&n->gamma, &n->beta, &n->dgamma, &n->dbeta, &n->rmean, &n->rvar,
                         &n->mean,  &n->var,  &n->rstd,   &n->xhat,  &n->dxhat};
    size_t i;
    if (!n) return;
    for (i = 0; i < sizeof all / sizeof all[0]; i++) nmz_tensor_free(all[i]);
    free(n);
}

static int bn_buffers(nmz_layer *l, nmz_tensor **out, int max) {
    bn_layer *n = l->self;
    nmz_tensor *all[] = {&n->mean, &n->var, &n->rstd, &n->xhat, &n->dxhat};
    return nmz__list(out, max, (int)(sizeof all / sizeof all[0]), all);
}

/* x̂; traced, ∂L/∂x̂ and the events */
static void bn_memory(nmz_layer *l, int64_t rows, int64_t T, int training, nmz_memory_plan *p) {
    bn_layer *n = l->self;
    const size_t nx = nmz__plan_floats(rows, l->in_rank, l->in_shape, T), F = (size_t)n->F;
    nmz__plan_item it[9];
    nmz__plan_batch(p, &n->xhat, rows, l->in_rank, l->in_shape, T);
    if (!nmz__plan_traced(p)) return;
    it[0] = nmz__plan_io(p, "x", NMZ__IO_X);
    it[1] = nmz__plan_it("mean", &n->mean, F);
    it[2] = nmz__plan_it("var", &n->var, F);
    it[3] = nmz__plan_it("x_hat", &n->xhat, nx);
    it[4] = nmz__plan_param("gamma", &n->gamma);
    it[5] = nmz__plan_param("beta", &n->beta);
    it[6] = nmz__plan_io(p, "y", NMZ__IO_Y);
    it[7] = nmz__plan_it("running_mean", &n->rmean, F);
    it[8] = nmz__plan_it("running_var", &n->rvar, F);
    nmz__plan_event(p, NMZ_TRACE_FORWARD, "batchnorm", "", 0, 9, it);
    if (!training) return;
    nmz__plan_floats_of(p, &n->dxhat, nx);
    it[0] = nmz__plan_io(p, "dL/dy", NMZ__IO_DY);
    it[1] = nmz__plan_it("dL/dx_hat", &n->dxhat, nx);
    it[2] = nmz__plan_it("dL/dgamma", &n->dgamma, F);
    it[3] = nmz__plan_it("dL/dbeta", &n->dbeta, F);
    it[4] = nmz__plan_io(p, "dL/dx", NMZ__IO_DX);
    nmz__plan_event(p, NMZ_TRACE_BACKWARD, "batchnorm", "", 0, nmz__plan_has_dx(p) ? 5 : 4, it);
}

const nmz_layer_ops nmz__batchnorm_ops = {"batchnorm",    bn_setup, bn_init, bn_forward, bn_backward,
                                          bn_param_count, bn_param, bn_save, bn_load,    bn_describe,
                                          bn_destroy,     NULL,     NMZ_LAYER_BACKEND, NULL, bn_buffers, bn_memory};

nmz_layer *nmz_layer_batchnorm(float momentum, float eps) {
    bn_layer *n;
    nmz_layer *l;
    if (momentum == 0.0f) momentum = NMZ_BATCHNORM_MOMENTUM;
    if (eps == 0.0f) eps = NMZ_BATCHNORM_EPS;
    if (!(momentum > 0.0f && momentum <= 1.0f)) {
        nmz__fail(NMZ_ERR_ARG, "batchnorm momentum must be in (0, 1] (got %g; 0.1 is usual)", (double)momentum);
        return NULL;
    }
    if (!(eps > 0.0f && eps < 1.0f)) {
        nmz__fail(NMZ_ERR_ARG, "batchnorm eps must be in (0, 1) (got %g; 1e-5 is usual)", (double)eps);
        return NULL;
    }
    n = calloc(1, sizeof *n);
    if (!n) {
        nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        return NULL;
    }
    n->momentum = momentum;
    n->eps = eps;
    l = nmz_layer_alloc(&nmz__batchnorm_ops, n);
    if (!l) free(n);
    return l;
}

int64_t nmz_layer_batchnorm_stats(const nmz_layer *l, const float **mean, const float **var) {
    const bn_layer *n;
    if (!l || l->ops != &nmz__batchnorm_ops) return -1;
    n = l->self;
    if (mean) *mean = n->rmean.size ? nmz__hr(&n->rmean) : NULL;
    if (var) *var = n->rvar.size ? nmz__hr(&n->rvar) : NULL;
    return n->rmean.size ? n->F : 0;
}

/* gradcheck: the running statistics a training-mode check changes (it puts
 * them back afterwards) */
int nmz__batchnorm_running(nmz_layer *l, nmz_tensor **out, int max) {
    bn_layer *n;
    int k = 0;
    if (!l || l->ops != &nmz__batchnorm_ops) return 0;
    n = l->self;
    if (k < max) out[k] = &n->rmean;
    k++;
    if (k < max) out[k] = &n->rvar;
    k++;
    return k;
}

/* the running statistics a layer keeps outside its parameters (batchnorm,
 * and the batchnorms inside res(...)): early stopping keeps them with the
 * best weights. Returns how many tensors were found (at most max stored). */
int nmz__layer_stat_tensors(nmz_layer *l, nmz_tensor **out, int max) {
    int n = 0, i;
    if (!l) return 0;
    if (l->ops == &nmz__batchnorm_ops) {
        bn_layer *b = l->self;
        if (n < max) out[n] = &b->rmean;
        n++;
        if (n < max) out[n] = &b->rvar;
        n++;
        return n;
    }
    for (i = 0; i < nmz_layer_residual_count(l); i++)
        n += nmz__layer_stat_tensors(nmz_layer_residual_part(l, i), out + (n < max ? n : max), n < max ? max - n : 0);
    return n;
}
