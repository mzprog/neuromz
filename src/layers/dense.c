/* dense.c — fully connected layer.
 *
 *   forward:   z_j = Σ_i x_i · W_ij + b_j          (W is [inputs, units])
 *   backward:  δ_j = ∂L/∂z_j  (given)
 *              ∂L/∂W_ij += Σ_rows x_i · δ_j
 *              ∂L/∂b_j  += Σ_rows δ_j
 *              ∂L/∂x_i   = Σ_j W_ij · δ_j
 *
 * Dense acts on the last dimension; all leading dimensions are rows, so the
 * same layer works on [B, F] now and on [B, T, F] sequences later. */
#include "internal.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct dense_layer {
    int64_t units;
    int64_t n_in;
    nmz_init init;     /* as requested (may be AUTO) */
    nmz_init resolved; /* what was actually used     */
    nmz_tensor W, b, dW, db;
} dense_layer;

static nmz_status dense_setup(nmz_layer *l, int in_rank, const int64_t *in_shape, int *out_rank,
                              int64_t *out_shape) {
    dense_layer *d = l->self;
    int64_t wshape[2];
    int i;
    nmz_status s;
    if (in_rank < 1) return nmz__fail(NMZ_ERR_SHAPE, "dense needs at least rank-1 input");
    d->n_in = in_shape[in_rank - 1];
    wshape[0] = d->n_in;
    wshape[1] = d->units;
    if ((s = nmz_tensor_init(&d->W, 2, wshape)) != NMZ_OK) return s;
    if ((s = nmz__tensor_shape_only(&d->dW, 2, wshape)) != NMZ_OK) return s;
    if ((s = nmz_tensor_init(&d->b, 1, &d->units)) != NMZ_OK) return s;
    if ((s = nmz__tensor_shape_only(&d->db, 1, &d->units)) != NMZ_OK) return s;
    *out_rank = in_rank;
    for (i = 0; i < in_rank - 1; i++) out_shape[i] = in_shape[i];
    out_shape[in_rank - 1] = d->units;
    return NMZ_OK;
}

static nmz_status dense_init(nmz_layer *l, nmz_rng *rng, const nmz_layer *next) {
    dense_layer *d = l->self;
    double limit;
    int64_t i;
    nmz_init init = d->init;
    if (init == NMZ_INIT_AUTO) {
        int k = next ? nmz_layer_activation_kind(next) : -1;
        init = (k == NMZ_ACT_RELU || k == NMZ_ACT_LEAKY_RELU) ? NMZ_INIT_HE : NMZ_INIT_XAVIER;
    }
    d->resolved = init;
    if (init == NMZ_INIT_HE)
        limit = sqrt(6.0 / (double)d->n_in); /* Var = 2/fan_in */
    else
        limit = sqrt(6.0 / (double)(d->n_in + d->units)); /* Var = 2/(fan_in+fan_out) */
    {
        float *w = nmz__hw(&d->W);
        for (i = 0; i < d->W.size; i++) w[i] = (float)((2.0 * nmz_rng_uniform(rng) - 1.0) * limit);
    }
    nmz_tensor_zero(&d->b);
    return NMZ_OK;
}

/* The CPU kernels: the reference loops. The forward sums each row in double;
 * the weight gradient adds row by row in float. */
nmz_status nmz__cpu_dense_forward(const nmz_backend *be, size_t rows, int64_t n_in, int64_t units, const float *x,
                                  const float *W, const float *b, float *y) {
    double stack[1024], *acc = units <= 1024 ? stack : malloc((size_t)units * sizeof *acc);
    size_t r;
    int64_t i, j, n = n_in, u = units;
    (void)be;
    if (!acc) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    for (r = 0; r < rows; r++) {
        const float *xr = x + r * (size_t)n;
        float *yr = y + r * (size_t)u;
        for (j = 0; j < u; j++) acc[j] = b[j];
        for (i = 0; i < n; i++) {
            const float *wi = W + (size_t)i * u;
            double xi = xr[i];
            for (j = 0; j < u; j++) acc[j] += xi * wi[j];
        }
        for (j = 0; j < u; j++) yr[j] = (float)acc[j];
    }
    if (acc != stack) free(acc);
    return NMZ_OK;
}

nmz_status nmz__cpu_dense_backward(const nmz_backend *be, size_t rows, int64_t n_in, int64_t units, const float *x,
                                   const float *W, const float *dy, float *dW, float *db, float *dx) {
    size_t r;
    int64_t i, j, n = n_in, u = units;
    (void)be;
    for (r = 0; r < rows; r++) {
        const float *xr = x + r * (size_t)n;
        const float *gr = dy + r * (size_t)u;
        for (j = 0; j < u; j++) db[j] += gr[j];
        for (i = 0; i < n; i++) {
            float *dwi = dW + (size_t)i * u;
            float xi = xr[i];
            for (j = 0; j < u; j++) dwi[j] += xi * gr[j];
        }
        if (dx) {
            float *dxr = dx + r * (size_t)n;
            for (i = 0; i < n; i++) {
                const float *wi = W + (size_t)i * u;
                double s = 0.0;
                for (j = 0; j < u; j++) s += (double)wi[j] * gr[j];
                dxr[i] = (float)s;
            }
        }
    }
    return NMZ_OK;
}

/* the fast kernels' fusion: z = x·W + b and a = act(z) in one GEMM epilogue; the net then skips
 * the activation layer's own forward (its backward reads z, as always) */
int nmz__dense_act_fused(nmz_layer *l, const nmz_layer *act, const nmz_tensor *x, nmz_tensor *z, nmz_tensor *a,
                         nmz_status *s) {
    dense_layer *d = l->self;
    *s = nmz__fast_dense(nmz_tensor_rows(x), d->n_in, d->units, nmz__hr(x), nmz__hr(&d->W), nmz__hr(&d->b), nmz__hw(z),
                         nmz__activation_layer_act(act), nmz__activation_layer_alpha(act), nmz__hw(a));
    return 1;
}

static nmz_status dense_forward(nmz_layer *l, const nmz_tensor *x, nmz_tensor *y,
                                const nmz_ctx *ctx) {
    dense_layer *d = l->self;
    const nmz_backend *be = ctx->backend;
    int64_t rows = nmz_tensor_rows(x);
    int64_t n = d->n_in, u = d->units;
    const float *px = nmz__r(be, x), *pW = nmz__r(be, &d->W), *pb = nmz__r(be, &d->b);
    float *py = nmz__w(be, y);
    nmz_status s;
    if (!px || !pW || !pb || !py) return nmz__op_failed();
    if (NMZ_FUSED(be, dense_forward))
        s = be->dense_forward(be, (size_t)rows, n, u, px, pW, pb, py);
    else if ((s = be->gemm(be, 0, rows, u, n, px, n, pW, u, py, u)) == NMZ_OK) /* z = x·W + b */
        s = be->add_bias(be, (size_t)rows, u, py, pb);
    if (s != NMZ_OK) return s;
    if (NMZ_TRACING(ctx)) {
        nmz_trace_item it[4] = {{"x", x}, {"W", &d->W}, {"b", &d->b}, {"z", y}};
        nmz_trace_emit(ctx, NMZ_TRACE_FORWARD, "dense", "", 0, NULL, 4, it);
    }
    return NMZ_OK;
}

static nmz_status dense_backward(nmz_layer *l, const nmz_tensor *x, const nmz_tensor *y,
                                 const nmz_tensor *dy, nmz_tensor *dx, const nmz_ctx *ctx) {
    dense_layer *d = l->self;
    const nmz_backend *be = ctx->backend;
    int64_t rows = nmz_tensor_rows(x);
    int64_t n = d->n_in, u = d->units;
    int i;
    const float *px = nmz__r(be, x), *pW = nmz__r(be, &d->W), *pdy = nmz__r(be, dy);
    float *pdW = nmz__u(be, &d->dW), *pdb = nmz__u(be, &d->db), *pdx = dx ? nmz__w(be, dx) : NULL;
    nmz_status s;
    (void)y;
    if (!px || !pW || !pdy || !pdW || !pdb || (dx && !pdx)) return nmz__op_failed();
    if (NMZ_FUSED(be, dense_backward)) {
        s = be->dense_backward(be, (size_t)rows, n, u, px, pW, pdy, pdW, pdb, pdx);
    } else { /* dW += xᵀ·δ, db += Σ δ, dx = δ·Wᵀ */
        s = be->gemm(be, NMZ_MM_TRANS_A | NMZ_MM_ACCUMULATE, n, u, rows, px, n, pdy, u, pdW, u);
        if (s == NMZ_OK) s = be->colsum_add(be, (size_t)rows, u, pdy, pdb);
        if (s == NMZ_OK && dx) s = be->gemm(be, NMZ_MM_TRANS_B, rows, n, u, pdy, u, pW, u, pdx, n);
    }
    if (s != NMZ_OK) return s;
    if (NMZ_TRACING(ctx)) {
        nmz_trace_item it[5] = {{"dL/dz", dy}, {"x", x}, {"W", &d->W}, {"dL/dW", &d->dW},
                                {"dL/db", &d->db}};
        int n_items = 5;
        nmz_trace_item all[6];
        for (i = 0; i < n_items; i++) all[i] = it[i];
        if (dx) {
            all[n_items].name = "dL/dx";
            all[n_items].t = dx;
            n_items++;
        }
        nmz_trace_emit(ctx, NMZ_TRACE_BACKWARD, "dense", "", 0, NULL, n_items, all);
    }
    return NMZ_OK;
}

static int dense_param_count(const nmz_layer *l) {
    (void)l;
    return 2;
}

static nmz_param dense_param(nmz_layer *l, int i) {
    dense_layer *d = l->self;
    nmz_param p = {NULL, NULL, NULL};
    if (i == 0) {
        p.name = "W";
        p.value = &d->W;
        p.grad = &d->dW;
    } else if (i == 1) {
        p.name = "b";
        p.value = &d->b;
        p.grad = &d->db;
    }
    return p;
}

static nmz_status dense_save(const nmz_layer *l, nmz_writer *w) {
    const dense_layer *d = l->self;
    nmz_write_size(w, d->units);
    nmz_write_u32(w, (uint32_t)d->init);
    return nmz_write_u32(w, (uint32_t)d->resolved);
}

static nmz_status dense_load(nmz_layer **out, nmz_reader *r) {
    uint32_t init = 0, resolved = 0;
    int64_t units = 0;
    nmz_read_size(r, &units);
    nmz_read_u32(r, &init);
    if (nmz_read_u32(r, &resolved) != NMZ_OK) return r->err;
    if (units == 0 || init >= NMZ_INIT_COUNT || resolved >= NMZ_INIT_COUNT)
        return nmz__fail(NMZ_ERR_FORMAT, "corrupt dense layer config");
    *out = nmz_layer_dense(units, (nmz_init)init);
    if (!*out) return NMZ_ERR_NOMEM;
    ((dense_layer *)(*out)->self)->resolved = (nmz_init)resolved;
    return NMZ_OK;
}

static void dense_describe(const nmz_layer *l, char *buf, size_t n) {
    const dense_layer *d = l->self;
    const char *init = nmz_init_name(d->resolved);
    if (d->init == NMZ_INIT_AUTO) init = d->resolved == NMZ_INIT_AUTO ? "auto" : init;
    snprintf(buf, n, "dense %" PRId64 "->%" PRId64 " (%s init)", d->n_in, d->units, init);
}

static void dense_destroy(nmz_layer *l) {
    dense_layer *d = l->self;
    if (!d) return;
    nmz_tensor_free(&d->W);
    nmz_tensor_free(&d->b);
    nmz_tensor_free(&d->dW);
    nmz_tensor_free(&d->db);
    free(d);
}

/* its products: the forward's (fused or a GEMM), the backward's two */
static void dense_memory(nmz_layer *l, int64_t rows, int64_t T, int training, nmz_memory_plan *p) {
    dense_layer *d = l->self;
    const nmz_backend *be = nmz__plan_backend(p);
    int64_t n = d->n_in, u = d->units, r = nmz__plan_rows(l, rows, T);
    if (NMZ_FUSED(be, dense_forward)) {
        int64_t a[3];
        a[0] = r;
        a[1] = n;
        a[2] = u;
        nmz__plan_scratch(p, NMZ_SCRATCH_DENSE_FORWARD, a);
    } else {
        nmz_plan_gemm(p, 0, r, u, n, n, u, u);
    }
    if (training && !NMZ_FUSED(be, dense_backward)) {
        nmz_plan_gemm(p, NMZ_MM_TRANS_A | NMZ_MM_ACCUMULATE, n, u, r, n, u, u);
        nmz_plan_gemm(p, NMZ_MM_TRANS_B, r, n, u, u, u, n);
    }
    if (nmz__plan_traced(p)) {
        nmz__plan_item it[6];
        it[0] = nmz__plan_io(p, "x", NMZ__IO_X);
        it[1] = nmz__plan_param("W", &d->W);
        it[2] = nmz__plan_param("b", &d->b);
        it[3] = nmz__plan_io(p, "z", NMZ__IO_Y);
        nmz__plan_event(p, NMZ_TRACE_FORWARD, "dense", "", 0, 4, it);
        if (!training) return;
        it[0] = nmz__plan_io(p, "dL/dz", NMZ__IO_DY);
        it[1] = nmz__plan_io(p, "x", NMZ__IO_X);
        it[2] = nmz__plan_param("W", &d->W);
        it[3] = nmz__plan_it("dL/dW", &d->dW, (size_t)d->W.size);
        it[4] = nmz__plan_it("dL/db", &d->db, (size_t)d->b.size);
        it[5] = nmz__plan_io(p, "dL/dx", NMZ__IO_DX);
        nmz__plan_event(p, NMZ_TRACE_BACKWARD, "dense", "", 0, nmz__plan_has_dx(p) ? 6 : 5, it);
    }
}

const nmz_layer_ops nmz__dense_ops = {
    "dense", dense_setup, dense_init, dense_forward, dense_backward, dense_param_count,
    dense_param, dense_save, dense_load, dense_describe, dense_destroy, NULL, NMZ_LAYER_BACKEND, NULL, NULL,
    dense_memory};

int nmz_layer_dense_init(const nmz_layer *l) {
    if (!l || l->ops != &nmz__dense_ops) return -1;
    return (int)((const dense_layer *)l->self)->resolved;
}

int nmz_layer_init_used(const nmz_layer *l) {
    if (l && l->ops == &nmz__conv2d_ops) return nmz__conv2d_init_used(l);
    if (l && (l->ops == &nmz__embedding_ops || nmz_layer_is_recurrent(l))) return nmz__recurrent_init_used(l);
    return nmz_layer_dense_init(l);
}

nmz_layer *nmz_layer_dense(int64_t units, nmz_init init) {
    dense_layer *d;
    nmz_layer *l;
    if (units <= 0) {
        nmz__fail(NMZ_ERR_ARG, "dense layer needs a positive number of units (got %" PRId64 ")", units);
        return NULL;
    }
    if ((int)init < 0 || init >= NMZ_INIT_COUNT) {
        nmz__fail(NMZ_ERR_ARG, "invalid init %d", (int)init);
        return NULL;
    }
    if (init == NMZ_INIT_ORTHOGONAL) {
        nmz__fail(NMZ_ERR_ARG, "orthogonal init is for recurrent layers (rnn, lstm, gru), not dense");
        return NULL;
    }
    d = calloc(1, sizeof *d);
    if (!d) {
        nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        return NULL;
    }
    d->units = units;
    d->init = init;
    d->resolved = init;
    l = nmz_layer_alloc(&nmz__dense_ops, d);
    if (!l) free(d);
    return l;
}
