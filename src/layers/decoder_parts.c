/* decoder_parts.c — three layers that decoder language models of the last
 * years are built from, for imported models first
 * and usable like any layer. Every one works on [B, T, D]
 * and runs on the host, or on a device whose backend has the decoder layers'
 * ops (backend ABI 6: CUDA): the same math, the projections by the device's
 * matrix products and the attention core shared with the Transformer's.
 *
 * rmsnorm         y = g ⊙ x / √(mean(x²) + ε)   (no centring, no bias)
 *                 backward, r = 1/√(mean(x²)+ε), u = g ⊙ ∂L/∂y:
 *                   ∂L/∂g += ∂L/∂y ⊙ x·r
 *                   ∂L/∂x  = r·u − r³·x·(u·x)/D
 *
 * rope_attention  causal self-attention with rotary positions and shared
 *                 key/value heads:
 *                   q = x·Wq [H·d], k = x·Wk [K·d], v = x·Wv [K·d]
 *                   q, k rotated by their position p: in each head, pairs
 *                   (i, i + d/2) turn by p·θ^(−2i/d) (the "rotate half"
 *                   layout of Hugging Face's checkpoints)
 *                   query head h reads key/value head h / (H/K)
 *                   s_tj = q_t·k_j/√d (j ≤ t), softmax, c_t = Σ a_tj v_j
 *                   y = [c (every head)]·Wo
 *                 The rotation is linear and orthogonal: backward turns
 *                 ∂L/∂q and ∂L/∂k back by −p·θ^(−2i/d). The KV cache (carry)
 *                 keeps the rotated keys and the values of every position
 *                 seen, [B, Tc, 2·K·d], so a new position's rotation is its
 *                 place after the cache (generation). A pass extends it in
 *                 place and its queries read it there (no copy per step): the
 *                 core is the Transformer's (nmz_attn_dims) on the CPU and on
 *                 a device, each key | value head read in place for its H/K
 *                 query heads.
 *
 * glu_ffn         y = (act(x·Wg) ⊙ (x·Wu))·Wd, act = silu (SwiGLU) or
 *                 gelu_tanh (GeGLU); silu(z) = z·σ(z), silu′ = σ(1 + z(1−σ))
 *
 * Their parameters are [in, out] like every NeuroMZ weight (a checkpoint's
 * [out, in] Linear weights are transposed when imported). */
#include "internal.h"
#include "transformer_parts.h"

#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* the CPU backend in use (a device's pass on the host: the reference) */
static const nmz_backend *host_be(const nmz_ctx *ctx) {
    return ctx->backend && ctx->backend->host_memory ? ctx->backend : &nmz__cpu_backend;
}

/* C [M×N] (+)= A·B on the host through the CPU backend in use */
static nmz_status mm(const nmz_ctx *ctx, unsigned flags, int64_t M, int64_t N, int64_t K, const float *A, int64_t lda,
                     const float *B, int64_t ldb, float *C, int64_t ldc) {
    const nmz_backend *be = host_be(ctx);
    return be->gemm(be, flags, M, N, K, A, lda, B, ldb, C, ldc);
}

static void glorot(nmz_tensor *W, int64_t fan_in, int64_t fan_out, nmz_rng *rng) {
    uniform(W, sqrt(6.0 / (double)(fan_in + fan_out)), rng);
}

/* The device path (backend ABI 6): a backend whose memory is its own and that has the decoder layers' ops, and no
 * trace (a trace reads the host path's values). A layer remembers which path its forward took, and its backward
 * takes the same one. */
static const nmz_backend *dec_device(const nmz_ctx *ctx) {
    const nmz_backend *be = ctx->backend;
    if (!be || be->host_memory || NMZ_TRACING(ctx) || !be->rmsnorm_forward || !be->rmsnorm_backward ||
        !be->rope_rotate || !be->glu_forward || !be->glu_backward || !be->attention_forward || !be->attention_backward)
        return NULL;
    return be;
}

/* the same choices for a memory plan: the device the parts compute on (an untraced pass), else NULL */
static const nmz_backend *plan_device(nmz_memory_plan *p) {
    const nmz_backend *be = nmz__plan_backend(p);
    if (!be || be->host_memory || nmz__plan_traced(p) || !be->rmsnorm_forward || !be->rmsnorm_backward ||
        !be->rope_rotate || !be->glu_forward || !be->glu_backward || !be->attention_forward || !be->attention_backward)
        return NULL;
    return be;
}

/* a part planned on the host path in a device's pass: its tensors there (the backend put back, else NULL) */
static const nmz_backend *plan_host_path(nmz_memory_plan *p, const nmz_layer *l, int training) {
    const nmz_backend *be = nmz__plan_backend(p);
    return be && !be->host_memory && !plan_device(p) ? nmz__plan_on_host(p, l, training) : NULL;
}

static void plan_end(nmz_memory_plan *p, const nmz_backend *put_back) {
    if (put_back) nmz__plan_compute_on(p, put_back);
}

/* C [M×N] (+)= op(A)·op(B) in the device's memory */
static nmz_status dmm(const nmz_backend *be, unsigned flags, int64_t M, int64_t N, int64_t K, const float *A,
                      int64_t lda, const float *B, int64_t ldb, float *C, int64_t ldc) {
    if (!A || !B || !C) return nmz__op_failed();
    return be->gemm(be, flags, M, N, K, A, lda, B, ldb, C, ldc);
}

/* ================================================================ rmsnorm */

typedef struct rms_layer {
    int64_t D;
    double eps;
    nmz_tensor g, dg;
    nmz_tensor r;  /* [rows]: 1/√(mean(x²)+ε) of the last forward */
    nmz_tensor xn; /* x·r, kept by the device path for the backward */
    int dev;       /* the last forward ran on the device */
} rms_layer;

static nmz_status rms_setup(nmz_layer *l, int in_rank, const int64_t *in_shape, int *out_rank, int64_t *out_shape) {
    rms_layer *k = l->self;
    nmz_status s;
    if (in_rank < 1) return nmz__fail(NMZ_ERR_SHAPE, "rmsnorm needs features to normalise");
    k->D = in_shape[in_rank - 1];
    if ((s = nmz_tensor_init(&k->g, 1, &k->D)) != NMZ_OK || (s = nmz__tensor_shape_only(&k->dg, 1, &k->D)) != NMZ_OK) return s;
    *out_rank = in_rank;
    memcpy(out_shape, in_shape, sizeof *in_shape * (size_t)in_rank);
    return NMZ_OK;
}

static nmz_status rms_init(nmz_layer *l, nmz_rng *rng, const nmz_layer *next) {
    rms_layer *k = l->self;
    float *g = nmz__hw(&k->g);
    int64_t i;
    (void)rng;
    (void)next;
    for (i = 0; i < k->D; i++) g[i] = 1.0f;
    return NMZ_OK;
}

static nmz_status rms_forward(nmz_layer *l, const nmz_tensor *x, nmz_tensor *y, const nmz_ctx *ctx) {
    rms_layer *k = l->self;
    const int64_t D = k->D;
    const size_t rows = (size_t)(x->size / D);
    int64_t shape[1];
    const float *px, *g;
    float *py, *pr;
    int64_t i;
    nmz_status s;
    const nmz_backend *be;
    shape[0] = (int64_t)rows;
    if ((s = nmz_tensor_reshape(&k->r, 1, shape)) != NMZ_OK) return s;
    if ((be = dec_device(ctx)) != NULL) {
        const float *dx, *dg;
        float *dy, *dxn, *dr;
        if ((s = shape_like(&k->xn, x)) != NMZ_OK) return s;
        dx = nmz__r(be, x);
        dg = nmz__r(be, &k->g);
        dy = nmz__w(be, y);
        dxn = nmz__w(be, &k->xn);
        dr = nmz__w(be, &k->r);
        if (!dx || !dg || !dy || !dxn || !dr) return nmz__op_failed();
        k->dev = 1;
        return be->rmsnorm_forward(be, rows, D, k->eps, dx, dg, dy, dxn, dr);
    }
    k->dev = 0;
    px = nmz__hr(x);
    g = nmz__hr(&k->g);
    py = nmz__hw(y);
    pr = nmz__hw(&k->r);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nmz_threads()) if (rows > 64)
#endif
    for (i = 0; i < (int64_t)rows; i++) {
        const float *xr = px + i * D;
        float *yr = py + i * D;
        double ss = 0.0;
        float r;
        int64_t j;
        for (j = 0; j < D; j++) ss += (double)xr[j] * xr[j];
        r = (float)(1.0 / sqrt(ss / (double)D + k->eps));
        pr[i] = r;
        for (j = 0; j < D; j++) yr[j] = g[j] * (xr[j] * r);
    }
    if (NMZ_TRACING(ctx)) {
        nmz_trace_item it[3] = {{"x", x}, {"g", &k->g}, {"y", y}};
        nmz_trace_emit(ctx, NMZ_TRACE_FORWARD, "rmsnorm", NULL, 0, NULL, 3, it);
    }
    return NMZ_OK;
}

static nmz_status rms_backward(nmz_layer *l, const nmz_tensor *x, const nmz_tensor *y, const nmz_tensor *dy,
                               nmz_tensor *dx, const nmz_ctx *ctx) {
    rms_layer *k = l->self;
    const int64_t D = k->D;
    const int64_t rows = x->size / D;
    const float *px, *pdy, *g, *pr;
    float *dg, *pdx;
    int64_t i;
    (void)y;
    if (k->r.size != rows) return nmz__fail(NMZ_ERR_STATE, "rmsnorm: backward without a matching forward");
    if (k->dev) {
        const nmz_backend *be = ctx->backend;
        const float *ddy = nmz__r(be, dy), *dxn = nmz__r(be, &k->xn), *dr = nmz__r(be, &k->r), *dgn = nmz__r(be, &k->g);
        float *ddg = nmz__u(be, &k->dg), *ddx = dx ? nmz__w(be, dx) : NULL;
        if (!be->rmsnorm_backward || !ddy || !dxn || !dr || !dgn || !ddg || (dx && !ddx)) return nmz__op_failed();
        return be->rmsnorm_backward(be, (size_t)rows, D, ddy, dxn, dr, dgn, ddx, ddg);
    }
    px = nmz__hr(x);
    pdy = nmz__hr(dy);
    g = nmz__hr(&k->g);
    pr = nmz__hr(&k->r);
    dg = nmz__hu(&k->dg);
    pdx = dx ? nmz__hw(dx) : NULL;
    for (i = 0; i < rows; i++) {
        const float *xr = px + i * D, *d = pdy + i * D;
        const double r = pr[i];
        double ux = 0.0;
        int64_t j;
        for (j = 0; j < D; j++) {
            dg[j] += (float)(d[j] * xr[j] * r);
            ux += (double)g[j] * d[j] * xr[j];
        }
        if (pdx) {
            float *o = pdx + i * D;
            const double c = r * r * r * ux / (double)D;
            for (j = 0; j < D; j++) o[j] = (float)(r * g[j] * d[j] - c * xr[j]);
        }
    }
    return NMZ_OK;
}

static int rms_param_count(const nmz_layer *l) {
    (void)l;
    return 1;
}

static nmz_param rms_param(nmz_layer *l, int i) {
    rms_layer *k = l->self;
    nmz_param none = {NULL, NULL, NULL};
    return i == 0 ? mkparam("g", &k->g, &k->dg) : none;
}

double nmz__rmsnorm_eps(const nmz_layer *l) { return l && l->ops == &nmz__rmsnorm_ops ? ((const rms_layer *)l->self)->eps : 0.0; }

static nmz_status rms_save(const nmz_layer *l, nmz_writer *w) {
    const rms_layer *k = l->self;
    return nmz_write_f64(w, k->eps);
}

static nmz_status rms_load(nmz_layer **out, nmz_reader *r) {
    double eps = 0;
    if (nmz_read_f64(r, &eps) != NMZ_OK) return r->err;
    if (!(eps > 0 && eps < 1)) return nmz__fail(NMZ_ERR_FORMAT, "corrupt rmsnorm config");
    *out = nmz_layer_rmsnorm(eps);
    return *out ? NMZ_OK : NMZ_ERR_NOMEM;
}

static void rms_describe(const nmz_layer *l, char *buf, size_t n) {
    const rms_layer *k = l->self;
    snprintf(buf, n, "rmsnorm %" PRId64 " (eps %g)", k->D, k->eps);
}

static void rms_destroy(nmz_layer *l) {
    rms_layer *k = l->self;
    if (!k) return;
    nmz_tensor_free(&k->g);
    nmz_tensor_free(&k->dg);
    nmz_tensor_free(&k->r);
    nmz_tensor_free(&k->xn);
    free(k);
}

static int rms_buffers(nmz_layer *l, nmz_tensor **out, int max) {
    rms_layer *k = l->self;
    nmz_tensor *all[] = {&k->r, &k->xn};
    return nmz__list(out, max, 2, all);
}

/* 1/rms per row; x·r */
static void rms_memory(nmz_layer *l, int64_t rows, int64_t T, int training, nmz_memory_plan *p) {
    rms_layer *k = l->self;
    const nmz_backend *back = plan_host_path(p, l, training);
    int64_t n = nmz__plan_rows(l, rows, T);
    nmz_plan_tensor(p, &k->r, 1, &n);
    if (plan_device(p)) nmz__plan_batch(p, &k->xn, rows, l->in_rank, l->in_shape, T);
    if (nmz__plan_traced(p)) {
        nmz__plan_item it[3];
        it[0] = nmz__plan_io(p, "x", NMZ__IO_X);
        it[1] = nmz__plan_param("g", &k->g);
        it[2] = nmz__plan_io(p, "y", NMZ__IO_Y);
        nmz__plan_event(p, NMZ_TRACE_FORWARD, "rmsnorm", "", 0, 3, it);
    }
    plan_end(p, back);
}

const nmz_layer_ops nmz__rmsnorm_ops = {"rmsnorm",       rms_setup, rms_init, rms_forward, rms_backward,
                                        rms_param_count, rms_param, rms_save, rms_load,    rms_describe,
                                        rms_destroy,     NULL,      0,        NULL,        rms_buffers, rms_memory};

nmz_layer *nmz_layer_rmsnorm(double eps) {
    rms_layer *k;
    nmz_layer *l;
    if (!(eps > 0 && eps < 1)) {
        nmz__fail(NMZ_ERR_ARG, "rmsnorm needs 0 < eps < 1");
        return NULL;
    }
    if (!(k = calloc(1, sizeof *k))) {
        nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        return NULL;
    }
    k->eps = eps;
    l = nmz_layer_alloc(&nmz__rmsnorm_ops, k);
    if (!l) free(k);
    return l;
}

/* ========================================================= rope attention */

typedef struct rope_layer {
    int H, K;            /* heads, key/value heads */
    int64_t d, D, max_len;
    int bias;
    double theta;
    nmz_tensor Wq, Wk, Wv, Wo, bq, bk, bv, dWq, dWk, dWv, dWo, dbq, dbk, dbv;
    nmz_tensor q;     /* [B, T, H·d] rotated queries of the last forward          */
    nmz_tensor kv;    /* [B, Tk, 2·K·d]: rotated keys | values (the cache's spare) */
    nmz_tensor P;     /* [B, H, T, Tk]: attention weights                         */
    nmz_tensor cv;    /* [B, T, H·d]: contexts                                    */
    nmz_tensor state; /* the KV cache when carrying                               */
    nmz_tensor kn, vn, dq, dkv, dcv; /* work */
    float *cs;        /* cos | sin of each position's angles: [positions][d/2] each */
    int64_t cs_n;     /* positions in the table                                    */
    int64_t past;
    int cached; /* the last forward read its keys | values from the cache (state) itself, not kv */
    nmz_tensor cst; /* the device path's cos | sin table in the device's memory */
    nmz_tensor dP;  /* ∂L/∂scores [B, H, T, Tk], for a backend without its own buffer for them (no workspace op) */
    nmz_tensor tk, tv, ts; /* a traced pass's keys and values [B, Tk, K·d] and scores [B, H, T, Tk] (its views') */
    int dev;       /* the last forward ran on the device */
} rope_layer;

/* the tensor that holds the last forward's keys | values */
static nmz_tensor *rope_keys(rope_layer *a) { return a->cached ? &a->state : &a->kv; }

/* the attention core's dimensions: the queries [B, T, H·d] and the keys | values [B, Tk, 2·K·d] as they are */
static nmz_attn_dims rope_dims(const rope_layer *a, int64_t B, int64_t T, int64_t Tp) {
    const int64_t HD = a->H * a->d, KD = a->K * a->d;
    const nmz_attn_dims g = {B, a->H, a->H / a->K, T, Tp + T, Tp, a->d, (size_t)HD, (size_t)(2 * KD), (size_t)KD,
                             (size_t)HD, 0}; /* causal */
    return g;
}

static nmz_status rope_setup(nmz_layer *l, int in_rank, const int64_t *in_shape, int *out_rank, int64_t *out_shape) {
    rope_layer *a = l->self;
    int64_t s2[2], HD, KD;
    nmz_status s;
    if ((s = need_rank2(in_rank, "rope_attention")) != NMZ_OK) return s;
    a->D = in_shape[1];
    if (a->d == 0) {
        if (a->D % a->H)
            return nmz__fail(NMZ_ERR_SHAPE, "rope_attention: %" PRId64 " features do not split into %d heads", a->D,
                             a->H);
        a->d = a->D / a->H;
    }
    if (a->d % 2)
        return nmz__fail(NMZ_ERR_SHAPE, "rope_attention: the head size %" PRId64 " is odd (the rotation turns pairs)",
                         a->d);
    if (nmz__mul64(2, nmz__mul64(a->H, a->d)) < 0) /* (the keys and values side by side: 2 x kv heads x head size) */
        return nmz__fail(NMZ_ERR_ARG, "rope_attention: %d heads x %" PRId64 " is too many to count", a->H, a->d);
    HD = a->H * a->d;
    KD = a->K * a->d;
    s2[0] = a->D;
    s2[1] = HD;
    if ((s = nmz_tensor_init(&a->Wq, 2, s2)) != NMZ_OK || (s = nmz__tensor_shape_only(&a->dWq, 2, s2)) != NMZ_OK) return s;
    s2[1] = KD;
    if ((s = nmz_tensor_init(&a->Wk, 2, s2)) != NMZ_OK || (s = nmz__tensor_shape_only(&a->dWk, 2, s2)) != NMZ_OK ||
        (s = nmz_tensor_init(&a->Wv, 2, s2)) != NMZ_OK || (s = nmz__tensor_shape_only(&a->dWv, 2, s2)) != NMZ_OK)
        return s;
    s2[0] = HD;
    s2[1] = a->D;
    if ((s = nmz_tensor_init(&a->Wo, 2, s2)) != NMZ_OK || (s = nmz__tensor_shape_only(&a->dWo, 2, s2)) != NMZ_OK) return s;
    if (a->bias && ((s = nmz_tensor_init(&a->bq, 1, &HD)) != NMZ_OK || (s = nmz__tensor_shape_only(&a->dbq, 1, &HD)) != NMZ_OK ||
                    (s = nmz_tensor_init(&a->bk, 1, &KD)) != NMZ_OK || (s = nmz__tensor_shape_only(&a->dbk, 1, &KD)) != NMZ_OK ||
                    (s = nmz_tensor_init(&a->bv, 1, &KD)) != NMZ_OK || (s = nmz__tensor_shape_only(&a->dbv, 1, &KD)) != NMZ_OK))
        return s;
    *out_rank = 2;
    out_shape[0] = in_shape[0];
    out_shape[1] = a->D;
    return NMZ_OK;
}

static nmz_status rope_init(nmz_layer *l, nmz_rng *rng, const nmz_layer *next) {
    rope_layer *a = l->self;
    (void)next;
    glorot(&a->Wq, a->D, a->H * a->d, rng);
    glorot(&a->Wk, a->D, a->K * a->d, rng);
    glorot(&a->Wv, a->D, a->K * a->d, rng);
    glorot(&a->Wo, a->H * a->d, a->D, rng);
    if (a->bias) {
        nmz_tensor_zero(&a->bq);
        nmz_tensor_zero(&a->bk);
        nmz_tensor_zero(&a->bv);
    }
    return NMZ_OK;
}

/* the cos | sin table up to position n (exclusive), grown on demand. The angles follow Hugging Face's
 * float32 arithmetic: inv_i = 1/θ^(2i/d), angle = p·inv_i, both rounded to float, then cos and sin */
static nmz_status rope_table(rope_layer *a, int64_t n) {
    const int64_t h = a->d / 2;
    float *t;
    int64_t p, i;
    if (n <= a->cs_n) return NMZ_OK;
    if (n < 2 * a->cs_n) n = 2 * a->cs_n;
    if (!(t = realloc(a->cs, nmz__mul_sat(nmz__mul_sat((size_t)n, (size_t)h), 2 * sizeof *t))))
        return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    a->cs = t;
    for (p = 0; p < n; p++)
        for (i = 0; i < h; i++) {
            const float inv = 1.0f / powf((float)a->theta, (float)(2 * i) / (float)a->d);
            const float ang = (float)p * inv;
            t[(p * h + i) * 2] = (float)cos((double)ang);
            t[(p * h + i) * 2 + 1] = (float)sin((double)ang);
        }
    a->cs_n = n;
    return NMZ_OK;
}

/* the cos | sin table in the device's memory (a copy of the host's, refreshed when the host's grew) */
static const float *rope_table_dev(rope_layer *a, const nmz_backend *be) {
    const int64_t n = a->cs_n * (a->d / 2) * 2; /* (the host's table, allocated) */
    int64_t shape[1];
    if (a->cst.size != n) {
        float *t;
        shape[0] = n;
        if (nmz_tensor_reshape(&a->cst, 1, shape) != NMZ_OK || !(t = nmz__hw(&a->cst))) return NULL;
        memcpy(t, a->cs, (size_t)n * sizeof *t);
    }
    return nmz__r(be, &a->cst);
}

/* new positions' rows [B, T, w] (stride w) into rows of a [B, Tk, ld] buffer at position Tp, or back (to_new) */
static nmz_status rope_rows(const nmz_backend *be, int64_t B, int64_t T, int64_t Tk, int64_t Tp, int64_t w,
                            float *rows, float *buf, int64_t ld, int to_new) {
    nmz_status s;
    int64_t b;
    if (Tp == 0) /* the buffer holds just the new positions: one strided copy */
        return to_new ? be->copy(be, (size_t)(B * T), (size_t)w, buf, (size_t)ld, rows, (size_t)w)
                      : be->copy(be, (size_t)(B * T), (size_t)w, rows, (size_t)w, buf, (size_t)ld);
    for (b = 0; b < B; b++) {
        float *r = rows + b * T * w, *q = buf + (b * Tk + Tp) * ld;
        if ((s = to_new ? be->copy(be, (size_t)T, (size_t)w, q, (size_t)ld, r, (size_t)w)
                        : be->copy(be, (size_t)T, (size_t)w, r, (size_t)w, q, (size_t)ld)) != NMZ_OK)
            return s;
    }
    return NMZ_OK;
}

/* the forward on a device: the projections by the device's products, the turn, the cache, the attention core (the
 * Transformer's) on the queries and the cache as they are, the output projection */
static nmz_status rope_forward_dev(rope_layer *a, const nmz_backend *be, const nmz_tensor *x, nmz_tensor *y,
                                   const nmz_ctx *ctx, int64_t Tp) {
    const int64_t B = x->shape[0], T = x->shape[1], D = a->D, d = a->d, HD = a->H * d, KD = a->K * d;
    const int H = a->H, K = a->K;
    const int64_t Tk = Tp + T, rows = B * T;
    const nmz_attn_dims g = rope_dims(a, B, T, Tp);
    int64_t shape[4];
    const float *px, *pcs;
    float *pq, *pk, *pv, *pkv, *pP, *pcv;
    nmz_status s;
    shape[0] = B;
    shape[1] = T;
    shape[2] = HD;
    if ((s = nmz_tensor_reshape(&a->q, 3, shape)) != NMZ_OK || (s = nmz_tensor_reshape(&a->cv, 3, shape)) != NMZ_OK)
        return s;
    shape[2] = KD;
    if ((s = nmz_tensor_reshape(&a->kn, 3, shape)) != NMZ_OK || (s = nmz_tensor_reshape(&a->vn, 3, shape)) != NMZ_OK)
        return s;
    shape[1] = Tk; /* carrying, these grow by a position each step */
    shape[2] = 2 * KD;
    if ((s = ctx->carry ? nmz__tensor_extend(&a->state, &a->kv, B, T, 2 * KD, be) /* kv: its spare */
                        : nmz_tensor_reshape(&a->kv, 3, shape)) != NMZ_OK)
        return s;
    shape[1] = H;
    shape[2] = T;
    shape[3] = Tk;
    if ((s = nmz__tensor_reshape_growing(&a->P, 4, shape, ctx->carry, be)) != NMZ_OK) return s;
    if (!(pcs = rope_table_dev(a, be))) return nmz__op_failed();
    px = nmz__r(be, x);
    pq = nmz__w(be, &a->q);
    pk = nmz__w(be, &a->kn);
    pv = nmz__w(be, &a->vn);
    pkv = ctx->carry ? nmz__u(be, &a->state) : nmz__w(be, &a->kv); /* the cache, or written whole */
    pP = nmz__w(be, &a->P);
    pcv = nmz__w(be, &a->cv);
    if (!px || !pq || !pk || !pv || !pkv || !pP || !pcv) return nmz__op_failed();
    if ((s = dmm(be, 0, rows, HD, D, px, D, nmz__r(be, &a->Wq), HD, pq, HD)) != NMZ_OK ||
        (s = dmm(be, 0, rows, KD, D, px, D, nmz__r(be, &a->Wk), KD, pk, KD)) != NMZ_OK ||
        (s = dmm(be, 0, rows, KD, D, px, D, nmz__r(be, &a->Wv), KD, pv, KD)) != NMZ_OK)
        return s;
    if (a->bias) {
        const float *bq = nmz__r(be, &a->bq), *bk = nmz__r(be, &a->bk), *bv = nmz__r(be, &a->bv);
        if (!bq || !bk || !bv) return nmz__op_failed();
        if ((s = be->add_bias(be, (size_t)rows, HD, pq, bq)) != NMZ_OK ||
            (s = be->add_bias(be, (size_t)rows, KD, pk, bk)) != NMZ_OK ||
            (s = be->add_bias(be, (size_t)rows, KD, pv, bv)) != NMZ_OK)
            return s;
    }
    if ((s = be->rope_rotate(be, B, T, H, d, Tp, pcs, pq, (size_t)HD, 1)) != NMZ_OK ||
        (s = be->rope_rotate(be, B, T, K, d, Tp, pcs, pk, (size_t)KD, 1)) != NMZ_OK)
        return s;
    /* the new positions after the cached ones: [B, Tk, keys | values] */
    if ((s = rope_rows(be, B, T, Tk, Tp, KD, pk, pkv, 2 * KD, 0)) != NMZ_OK ||
        (s = rope_rows(be, B, T, Tk, Tp, KD, pv, pkv + KD, 2 * KD, 0)) != NMZ_OK)
        return s;
    if ((s = be->attention_forward(be, &g, pq, pkv, pP, NULL, pcv)) != NMZ_OK) return s;
    if ((s = dmm(be, 0, rows, D, HD, pcv, HD, nmz__r(be, &a->Wo), D, nmz__w(be, y), D)) != NMZ_OK) return s;
    a->dev = 1;
    return NMZ_OK;
}

static nmz_status rope_backward_dev(rope_layer *a, const nmz_backend *be, const nmz_tensor *x, const nmz_tensor *dy,
                                    nmz_tensor *dx) {
    const int64_t B = x->shape[0], T = x->shape[1], D = a->D, d = a->d, HD = a->H * d, KD = a->K * d;
    const int H = a->H, K = a->K;
    const int64_t Tp = a->past, Tk = Tp + T, rows = B * T;
    const nmz_attn_dims g = rope_dims(a, B, T, Tp);
    int64_t shape[3];
    const float *px, *pdy, *pcs, *pq, *pkv, *pP, *pcv;
    float *pdq, *pdcv, *pdkv, *pdk, *pdv, *pdP = NULL;
    nmz_status s;
    shape[0] = B;
    shape[1] = T;
    shape[2] = HD;
    if ((s = nmz_tensor_reshape(&a->dq, 3, shape)) != NMZ_OK || (s = nmz_tensor_reshape(&a->dcv, 3, shape)) != NMZ_OK)
        return s;
    shape[1] = Tk;
    shape[2] = 2 * KD;
    if ((s = nmz_tensor_reshape(&a->dkv, 3, shape)) != NMZ_OK) return s;
    if (!(pcs = rope_table_dev(a, be))) return nmz__op_failed();
    px = nmz__r(be, x);
    pdy = nmz__r(be, dy);
    pq = nmz__r(be, &a->q);
    pkv = nmz__r(be, rope_keys(a));
    pP = nmz__r(be, &a->P);
    pcv = nmz__r(be, &a->cv);
    pdq = nmz__w(be, &a->dq);
    pdcv = nmz__w(be, &a->dcv);
    pdkv = nmz__w(be, &a->dkv);
    pdk = nmz__w(be, &a->kn); /* the new positions' ∂L/∂k, ∂L/∂v (the forward's buffers) */
    pdv = nmz__w(be, &a->vn);
    if (!px || !pdy || !pq || !pkv || !pP || !pcv || !pdq || !pdcv || !pdkv || !pdk || !pdv) return nmz__op_failed();
    /* ∂L/∂Wo += cᵀ·∂L/∂y, ∂L/∂c = ∂L/∂y·Woᵀ */
    if ((s = dmm(be, NMZ_MM_TRANS_A | NMZ_MM_ACCUMULATE, HD, D, rows, pcv, HD, pdy, D, nmz__u(be, &a->dWo), D)) != NMZ_OK ||
        (s = dmm(be, NMZ_MM_TRANS_B, rows, HD, D, pdy, D, nmz__r(be, &a->Wo), D, pdcv, HD)) != NMZ_OK)
        return s;
    if ((s = be->fill(be, (size_t)a->dq.size, 0.0f, pdq)) != NMZ_OK ||
        (s = be->fill(be, (size_t)a->dkv.size, 0.0f, pdkv)) != NMZ_OK)
        return s;
    if (!be->workspace) { /* dP == NULL is the score gradients' own buffer only for a backend with a workspace */
        int64_t s4[4];
        s4[0] = B;
        s4[1] = H;
        s4[2] = T;
        s4[3] = Tk;
        if ((s = nmz_tensor_reshape(&a->dP, 4, s4)) != NMZ_OK) return s;
        if (!(pdP = nmz__w(be, &a->dP))) return nmz__op_failed();
    }
    if ((s = be->attention_backward(be, &g, pq, pkv, pP, pdcv, pdP, pdq, pdkv)) != NMZ_OK) return s;
    /* back through the turns; then the projections (only the new positions have an input) */
    if ((s = rope_rows(be, B, T, Tk, Tp, KD, pdk, pdkv, 2 * KD, 1)) != NMZ_OK ||
        (s = rope_rows(be, B, T, Tk, Tp, KD, pdv, pdkv + KD, 2 * KD, 1)) != NMZ_OK)
        return s;
    if ((s = be->rope_rotate(be, B, T, H, d, Tp, pcs, pdq, (size_t)HD, -1)) != NMZ_OK ||
        (s = be->rope_rotate(be, B, T, K, d, Tp, pcs, pdk, (size_t)KD, -1)) != NMZ_OK)
        return s;
    if ((s = dmm(be, NMZ_MM_TRANS_A | NMZ_MM_ACCUMULATE, D, HD, rows, px, D, pdq, HD, nmz__u(be, &a->dWq), HD)) != NMZ_OK ||
        (s = dmm(be, NMZ_MM_TRANS_A | NMZ_MM_ACCUMULATE, D, KD, rows, px, D, pdk, KD, nmz__u(be, &a->dWk), KD)) != NMZ_OK ||
        (s = dmm(be, NMZ_MM_TRANS_A | NMZ_MM_ACCUMULATE, D, KD, rows, px, D, pdv, KD, nmz__u(be, &a->dWv), KD)) != NMZ_OK)
        return s;
    if (a->bias) {
        float *dbq = nmz__u(be, &a->dbq), *dbk = nmz__u(be, &a->dbk), *dbv = nmz__u(be, &a->dbv);
        if (!dbq || !dbk || !dbv) return nmz__op_failed();
        if ((s = be->colsum_add(be, (size_t)rows, HD, pdq, dbq)) != NMZ_OK ||
            (s = be->colsum_add(be, (size_t)rows, KD, pdk, dbk)) != NMZ_OK ||
            (s = be->colsum_add(be, (size_t)rows, KD, pdv, dbv)) != NMZ_OK)
            return s;
    }
    if (dx) {
        float *pdx = nmz__w(be, dx);
        if ((s = dmm(be, NMZ_MM_TRANS_B, rows, D, HD, pdq, HD, nmz__r(be, &a->Wq), HD, pdx, D)) != NMZ_OK ||
            (s = dmm(be, NMZ_MM_TRANS_B | NMZ_MM_ACCUMULATE, rows, D, KD, pdk, KD, nmz__r(be, &a->Wk), KD, pdx, D)) != NMZ_OK ||
            (s = dmm(be, NMZ_MM_TRANS_B | NMZ_MM_ACCUMULATE, rows, D, KD, pdv, KD, nmz__r(be, &a->Wv), KD, pdx, D)) != NMZ_OK)
            return s;
    }
    return NMZ_OK;
}

/* turn n heads of d values at position p (sign −1: back) */
static void rotate(const rope_layer *a, float *v, int64_t n, int64_t p, int sign) {
    const int64_t h = a->d / 2;
    const float *t = a->cs + p * h * 2;
    int64_t e, i;
    for (e = 0; e < n; e++, v += a->d)
        for (i = 0; i < h; i++) {
            const float c = t[2 * i], s = sign * t[2 * i + 1], x1 = v[i], x2 = v[i + h];
            v[i] = x1 * c - x2 * s;
            v[i + h] = x2 * c + x1 * s;
        }
}

static nmz_status rope_forward(nmz_layer *l, const nmz_tensor *x, nmz_tensor *y, const nmz_ctx *ctx) {
    rope_layer *a = l->self;
    const int64_t B = x->shape[0], T = x->shape[1], D = a->D, d = a->d, HD = a->H * d, KD = a->K * d;
    const int H = a->H, K = a->K;
    int64_t Tp = 0, Tk, shape[4], b;
    float *pq, *pkv, *pP, *pcv, *pk, *pv;
    const float *px;
    const nmz_backend *dbe;
    nmz_status s;
    if (ctx->carry && ctx->training)
        return nmz__fail(NMZ_ERR_UNSUPPORTED, "attention layers do not carry state in training; train with carry_state = 0");
    if (ctx->carry && a->state.size > 0 && a->state.rank == 3 && a->state.shape[0] == B) Tp = a->state.shape[1];
    Tk = Tp + T;
    a->past = Tp;
    a->cached = ctx->carry;
    if ((s = rope_table(a, Tk)) != NMZ_OK) return s;
    if ((dbe = dec_device(ctx)) != NULL) return rope_forward_dev(a, dbe, x, y, ctx, Tp);
    a->dev = 0;
    px = nmz__hr(x);
    shape[0] = B;
    shape[1] = T;
    shape[2] = HD;
    if ((s = nmz_tensor_reshape(&a->q, 3, shape)) != NMZ_OK || (s = nmz_tensor_reshape(&a->cv, 3, shape)) != NMZ_OK) return s;
    shape[2] = KD;
    if ((s = nmz_tensor_reshape(&a->kn, 3, shape)) != NMZ_OK || (s = nmz_tensor_reshape(&a->vn, 3, shape)) != NMZ_OK) return s;
    shape[1] = Tk; /* carrying, these grow by a position each step */
    shape[2] = 2 * KD;
    if ((s = ctx->carry ? nmz__tensor_extend(&a->state, &a->kv, B, T, 2 * KD, &nmz__cpu_backend) /* kv: its spare */
                        : nmz_tensor_reshape(&a->kv, 3, shape)) != NMZ_OK)
        return s;
    shape[1] = H;
    shape[2] = T;
    shape[3] = Tk;
    if ((s = nmz__tensor_reshape_growing(&a->P, 4, shape, ctx->carry, NULL)) != NMZ_OK) return s;
    pq = nmz__hw(&a->q);
    pk = nmz__hw(&a->kn);
    pv = nmz__hw(&a->vn);
    pkv = ctx->carry ? nmz__hu(&a->state) : nmz__hw(&a->kv);
    pP = nmz__hw(&a->P);
    pcv = nmz__hw(&a->cv);
    if ((s = mm(ctx, 0, B * T, HD, D, px, D, nmz__hr(&a->Wq), HD, pq, HD)) != NMZ_OK ||
        (s = mm(ctx, 0, B * T, KD, D, px, D, nmz__hr(&a->Wk), KD, pk, KD)) != NMZ_OK ||
        (s = mm(ctx, 0, B * T, KD, D, px, D, nmz__hr(&a->Wv), KD, pv, KD)) != NMZ_OK)
        return s;
    if (a->bias) {
        const float *bq = nmz__hr(&a->bq), *bk = nmz__hr(&a->bk), *bv = nmz__hr(&a->bv);
        int64_t r, c;
        for (r = 0; r < B * T; r++) {
            for (c = 0; c < HD; c++) pq[r * HD + c] += bq[c];
            for (c = 0; c < KD; c++) {
                pk[r * KD + c] += bk[c];
                pv[r * KD + c] += bv[c];
            }
        }
    }
    for (b = 0; b < B; b++) { /* the new positions after the cached ones */
        int64_t t;
        for (t = 0; t < T; t++) {
            float *qr = pq + (b * T + t) * HD, *kr = pk + (b * T + t) * KD;
            float *dst = pkv + (b * Tk + Tp + t) * 2 * KD;
            rotate(a, qr, H, Tp + t, 1);
            rotate(a, kr, K, Tp + t, 1);
            memcpy(dst, kr, (size_t)KD * sizeof(float));
            memcpy(dst + KD, pv + (b * T + t) * KD, (size_t)KD * sizeof(float));
        }
    }
    if (NMZ_TRACING(ctx)) { /* the scores too, for the views; the core writes the visible ones, the future stays 0 */
        shape[0] = B;
        shape[1] = H;
        shape[2] = T;
        shape[3] = Tk;
        if ((s = nmz_tensor_reshape(&a->ts, 4, shape)) != NMZ_OK) return s;
        nmz_tensor_zero(&a->ts);
    }
    {
        const nmz_attn_dims g = rope_dims(a, B, T, Tp);
        const nmz_backend *hb = host_be(ctx);
        if ((s = hb->attention_forward(hb, &g, pq, pkv, pP, NMZ_TRACING(ctx) ? nmz__hw(&a->ts) : NULL, pcv)) != NMZ_OK)
            return s;
    }
    if ((s = mm(ctx, 0, B * T, D, HD, pcv, HD, nmz__hr(&a->Wo), D, nmz__hw(y), D)) != NMZ_OK) return s;
    if (NMZ_TRACING(ctx)) { /* the rotated keys and the values apart, as the views read them */
        float *tk, *tv;
        int64_t j;
        shape[0] = B;
        shape[1] = Tk;
        shape[2] = KD;
        if ((s = nmz_tensor_reshape(&a->tk, 3, shape)) != NMZ_OK || (s = nmz_tensor_reshape(&a->tv, 3, shape)) != NMZ_OK)
            return s;
        tk = nmz__hw(&a->tk);
        tv = nmz__hw(&a->tv);
        for (b = 0; b < B; b++)
            for (j = 0; j < Tk; j++) {
                memcpy(tk + (b * Tk + j) * KD, pkv + (b * Tk + j) * 2 * KD, (size_t)KD * sizeof(float));
                memcpy(tv + (b * Tk + j) * KD, pkv + (b * Tk + j) * 2 * KD + KD, (size_t)KD * sizeof(float));
            }
        {
            nmz_trace_scalar sc[4] = {{"heads", H}, {"kv_heads", K}, {"head_dim", (double)d}, {"past", (double)Tp}};
            nmz_trace_item it[8] = {{"x", x},           {"q", &a->q},       {"k", &a->tk},       {"v", &a->tv},
                                    {"scores", &a->ts}, {"weights", &a->P}, {"context", &a->cv}, {"y", y}};
            nmz_trace_emit(ctx, NMZ_TRACE_FORWARD, "rope_attention", NULL, 4, sc, 8, it);
        }
    }
    return NMZ_OK;
}

static nmz_status rope_backward(nmz_layer *l, const nmz_tensor *x, const nmz_tensor *y, const nmz_tensor *dy,
                                nmz_tensor *dx, const nmz_ctx *ctx) {
    rope_layer *a = l->self;
    const int64_t B = x->shape[0], T = x->shape[1], D = a->D, d = a->d, HD = a->H * d, KD = a->K * d;
    const int H = a->H, K = a->K;
    const int64_t Tp = a->past, Tk = Tp + T;
    const float *px, *pq, *pkv, *pP, *pcv;
    float *pdq, *pdkv, *pdcv;
    int64_t shape[3], b;
    nmz_status s;
    (void)y;
    if (a->P.rank != 4 || a->P.shape[0] != B || a->P.shape[2] != T || a->P.shape[3] != Tk)
        return nmz__fail(NMZ_ERR_STATE, "rope_attention: backward without a matching forward");
    if (a->dev) return rope_backward_dev(a, ctx->backend, x, dy, dx);
    px = nmz__hr(x);
    shape[0] = B;
    shape[1] = T;
    shape[2] = HD;
    if ((s = nmz_tensor_reshape(&a->dq, 3, shape)) != NMZ_OK || (s = nmz_tensor_reshape(&a->dcv, 3, shape)) != NMZ_OK) return s;
    shape[1] = Tk;
    shape[2] = 2 * KD;
    if ((s = nmz_tensor_reshape(&a->dkv, 3, shape)) != NMZ_OK) return s;
    pq = nmz__hr(&a->q);
    pkv = nmz__hr(rope_keys(a));
    pP = nmz__hr(&a->P);
    pcv = nmz__hr(&a->cv);
    pdq = nmz__hw(&a->dq);
    pdkv = nmz__hw(&a->dkv);
    pdcv = nmz__hw(&a->dcv);
    memset(pdq, 0, (size_t)a->dq.size * sizeof(float));
    memset(pdkv, 0, (size_t)a->dkv.size * sizeof(float));
    /* ∂L/∂Wo += cᵀ·∂L/∂y, ∂L/∂c = ∂L/∂y·Woᵀ */
    if ((s = mm(ctx, NMZ_MM_TRANS_A | NMZ_MM_ACCUMULATE, HD, D, B * T, pcv, HD, nmz__hr(dy), D, nmz__hu(&a->dWo), D)) != NMZ_OK ||
        (s = mm(ctx, NMZ_MM_TRANS_B, B * T, HD, D, nmz__hr(dy), D, nmz__hr(&a->Wo), D, pdcv, HD)) != NMZ_OK)
        return s;
    { /* the attention core's gradients (the scores' gradient a row at a time: this layer keeps none on the host) */
        const nmz_attn_dims g = rope_dims(a, B, T, Tp);
        const nmz_backend *hb = host_be(ctx);
        if ((s = hb->attention_backward(hb, &g, pq, pkv, pP, pdcv, NULL, pdq, pdkv)) != NMZ_OK) return s;
    }
    /* back through the rotations; then the projections (only the new positions have an input) */
    for (b = 0; b < B; b++) {
        int64_t t;
        for (t = 0; t < T; t++) {
            rotate(a, pdq + (b * T + t) * HD, H, Tp + t, -1);
            rotate(a, pdkv + (b * Tk + Tp + t) * 2 * KD, K, Tp + t, -1);
        }
    }
    {
        float *dk = nmz__hw(&a->kn), *dv = nmz__hw(&a->vn); /* the new positions' ∂L/∂k, ∂L/∂v */
        for (b = 0; b < B; b++) {
            int64_t t;
            for (t = 0; t < T; t++) {
                const float *src = pdkv + (b * Tk + Tp + t) * 2 * KD;
                memcpy(dk + (b * T + t) * KD, src, (size_t)KD * sizeof(float));
                memcpy(dv + (b * T + t) * KD, src + KD, (size_t)KD * sizeof(float));
            }
        }
        if ((s = mm(ctx, NMZ_MM_TRANS_A | NMZ_MM_ACCUMULATE, D, HD, B * T, px, D, pdq, HD, nmz__hu(&a->dWq), HD)) != NMZ_OK ||
            (s = mm(ctx, NMZ_MM_TRANS_A | NMZ_MM_ACCUMULATE, D, KD, B * T, px, D, dk, KD, nmz__hu(&a->dWk), KD)) != NMZ_OK ||
            (s = mm(ctx, NMZ_MM_TRANS_A | NMZ_MM_ACCUMULATE, D, KD, B * T, px, D, dv, KD, nmz__hu(&a->dWv), KD)) != NMZ_OK)
            return s;
        if (a->bias) {
            float *dbq = nmz__hu(&a->dbq), *dbk = nmz__hu(&a->dbk), *dbv = nmz__hu(&a->dbv);
            int64_t r, c;
            for (r = 0; r < B * T; r++) {
                for (c = 0; c < HD; c++) dbq[c] += pdq[r * HD + c];
                for (c = 0; c < KD; c++) {
                    dbk[c] += dk[r * KD + c];
                    dbv[c] += dv[r * KD + c];
                }
            }
        }
        if (dx) {
            float *pdx = nmz__hw(dx);
            if ((s = mm(ctx, NMZ_MM_TRANS_B, B * T, D, HD, pdq, HD, nmz__hr(&a->Wq), HD, pdx, D)) != NMZ_OK ||
                (s = mm(ctx, NMZ_MM_TRANS_B | NMZ_MM_ACCUMULATE, B * T, D, KD, dk, KD, nmz__hr(&a->Wk), KD, pdx, D)) != NMZ_OK ||
                (s = mm(ctx, NMZ_MM_TRANS_B | NMZ_MM_ACCUMULATE, B * T, D, KD, dv, KD, nmz__hr(&a->Wv), KD, pdx, D)) != NMZ_OK)
                return s;
        }
    }
    return NMZ_OK;
}

static int rope_param_count(const nmz_layer *l) { return ((const rope_layer *)l->self)->bias ? 7 : 4; }

static nmz_param rope_param(nmz_layer *l, int i) {
    rope_layer *a = l->self;
    nmz_param none = {NULL, NULL, NULL};
    switch (i) {
    case 0: return mkparam("Wq", &a->Wq, &a->dWq);
    case 1: return mkparam("Wk", &a->Wk, &a->dWk);
    case 2: return mkparam("Wv", &a->Wv, &a->dWv);
    case 3: return mkparam("Wo", &a->Wo, &a->dWo);
    case 4: return a->bias ? mkparam("bq", &a->bq, &a->dbq) : none;
    case 5: return a->bias ? mkparam("bk", &a->bk, &a->dbk) : none;
    case 6: return a->bias ? mkparam("bv", &a->bv, &a->dbv) : none;
    default: return none;
    }
}

static nmz_status rope_save(const nmz_layer *l, nmz_writer *w) {
    const rope_layer *a = l->self;
    nmz_write_u32(w, (uint32_t)a->H); /* (counts of heads: ints) */
    nmz_write_u32(w, (uint32_t)a->K);
    nmz_write_size(w, a->d);
    nmz_write_size(w, a->max_len);
    nmz_write_u32(w, (uint32_t)a->bias);
    return nmz_write_f64(w, a->theta);
}

static nmz_status rope_load(nmz_layer **out, nmz_reader *r) {
    uint32_t H = 0, K = 0, bias = 0;
    int64_t d = 0, max_len = 0;
    double theta = 0;
    nmz_read_u32(r, &H);
    nmz_read_u32(r, &K);
    nmz_read_size(r, &d);
    nmz_read_size(r, &max_len);
    nmz_read_u32(r, &bias);
    if (nmz_read_f64(r, &theta) != NMZ_OK) return r->err;
    if (H < 1 || H > INT_MAX || K < 1 || K > H || H % K || bias > 1 || !(theta > 1))
        return nmz__fail(NMZ_ERR_FORMAT, "corrupt rope_attention config");
    *out = nmz_layer_rope_attention((int)H, (int)K, d, theta, max_len, (int)bias); /* (H, K, bias: checked above) */
    return *out ? NMZ_OK : NMZ_ERR_NOMEM;
}

static void rope_describe(const nmz_layer *l, char *buf, size_t n) {
    const rope_layer *a = l->self;
    if (a->K == a->H)
        snprintf(buf, n, "attention %d heads x %" PRId64 ", rotary positions (theta %g)", a->H, a->d, a->theta);
    else
        snprintf(buf, n, "attention %d heads x %" PRId64 " (%d key/value heads), rotary positions (theta %g)", a->H,
                 a->d, a->K, a->theta);
}

static nmz_tensor *rope_state(nmz_layer *l) { return &((rope_layer *)l->self)->state; }

static void rope_destroy(nmz_layer *l) {
    rope_layer *a = l->self;
    nmz_tensor *all[] = {&a->Wq,  &a->Wk,  &a->Wv,  &a->Wo,    &a->bq, &a->bk, &a->bv, &a->dWq, &a->dWk, &a->dWv,
                         &a->dWo, &a->dbq, &a->dbk, &a->dbv,   &a->q,  &a->kv, &a->P,  &a->cv,  &a->state, &a->kn,
                         &a->vn,  &a->dq,  &a->dkv, &a->dcv, &a->cst, &a->dP, &a->tk, &a->tv, &a->ts};
    size_t i;
    if (!a) return;
    for (i = 0; i < sizeof all / sizeof all[0]; i++) nmz_tensor_free(all[i]);
    free(a->cs);
    free(a);
}

static int rope_buffers(nmz_layer *l, nmz_tensor **out, int max) {
    rope_layer *a = l->self;
    nmz_tensor *all[] = {&a->q,  &a->kv, &a->P,   &a->cv,  &a->state, &a->kn,  &a->vn,
                         &a->dq, &a->dkv, &a->dcv, &a->cst, &a->dP,    &a->tk,  &a->tv, &a->ts};
    return nmz__list(out, max, (int)(sizeof all / sizeof all[0]), all);
}

/* as the host path (rope_forward, rope_backward) or the device's (rope_forward_dev, rope_backward_dev) shape them;
 * training carries no state */
static void rope_memory(nmz_layer *l, int64_t rows, int64_t T, int training, nmz_memory_plan *p) {
    rope_layer *a = l->self;
    const nmz_backend *back = plan_host_path(p, l, training), *dev = plan_device(p);
    const int64_t B = rows, BT = plan_mul(B, T), D = a->D, HD = a->H * a->d, KD = a->K * a->d;
    const int H = a->H, K = a->K;
    const size_t nP = nmz__mul_sat(nmz__mul_sat((size_t)BT, (size_t)H), (size_t)T); /* B·H·T·T */
    int64_t s3[3], s4[4];
    s3[0] = s4[0] = B;
    s3[1] = s4[2] = s4[3] = T;
    s4[1] = H;
    s3[2] = HD;
    nmz_plan_tensor(p, &a->q, 3, s3);
    nmz_plan_tensor(p, &a->cv, 3, s3);
    if (training) {
        nmz_plan_tensor(p, &a->dq, 3, s3);
        nmz_plan_tensor(p, &a->dcv, 3, s3);
    }
    s3[2] = KD;
    nmz_plan_tensor(p, &a->kn, 3, s3);
    nmz_plan_tensor(p, &a->vn, 3, s3);
    s3[2] = 2 * KD;
    nmz_plan_tensor(p, &a->kv, 3, s3);
    if (training) nmz_plan_tensor(p, &a->dkv, 3, s3);
    nmz_plan_tensor(p, &a->P, 4, s4);
    nmz__plan_attention(p, B, H, H / K, T, a->d, training);
    if (dev && training) { /* the scores' gradients: the backend's own buffer, else the layer's */
        if (dev->workspace) nmz__plan_device_buffer(p, nP);
        else nmz_plan_tensor(p, &a->dP, 4, s4);
    }
    nmz_plan_gemm(p, 0, BT, HD, D, D, HD, HD);
    nmz_plan_gemm(p, 0, BT, KD, D, D, KD, KD);
    nmz_plan_gemm(p, 0, BT, D, HD, HD, D, D);
    if (nmz__plan_traced(p)) { /* the scores, the rotated keys and the values apart (the host path) */
        const size_t nk = nmz__mul_sat((size_t)BT, (size_t)KD), nq = nmz__mul_sat((size_t)BT, (size_t)HD);
        nmz__plan_item it[8];
        s3[2] = KD;
        nmz_plan_tensor(p, &a->ts, 4, s4);
        nmz_plan_tensor(p, &a->tk, 3, s3);
        nmz_plan_tensor(p, &a->tv, 3, s3);
        it[0] = nmz__plan_io(p, "x", NMZ__IO_X);
        it[1] = nmz__plan_it("q", &a->q, nq);
        it[2] = nmz__plan_it("k", &a->tk, nk);
        it[3] = nmz__plan_it("v", &a->tv, nk);
        it[4] = nmz__plan_it("scores", &a->ts, nP);
        it[5] = nmz__plan_it("weights", &a->P, nP);
        it[6] = nmz__plan_it("context", &a->cv, nq);
        it[7] = nmz__plan_io(p, "y", NMZ__IO_Y);
        nmz__plan_event(p, NMZ_TRACE_FORWARD, "rope_attention", "", 0, 8, it);
    }
    if (training) {
        nmz_plan_gemm(p, NMZ_MM_TRANS_A | NMZ_MM_ACCUMULATE, HD, D, BT, HD, D, D);
        nmz_plan_gemm(p, NMZ_MM_TRANS_B, BT, HD, D, D, D, HD);
        nmz_plan_gemm(p, NMZ_MM_TRANS_A | NMZ_MM_ACCUMULATE, D, HD, BT, D, HD, HD);
        nmz_plan_gemm(p, NMZ_MM_TRANS_A | NMZ_MM_ACCUMULATE, D, KD, BT, D, KD, KD);
        nmz_plan_gemm(p, NMZ_MM_TRANS_B, BT, D, HD, HD, HD, D);
        nmz_plan_gemm(p, NMZ_MM_TRANS_B | NMZ_MM_ACCUMULATE, BT, D, KD, KD, KD, D);
    }
    plan_end(p, back);
}

const nmz_layer_ops nmz__rope_attention_ops = {"rope_attention", rope_setup, rope_init, rope_forward, rope_backward,
                                               rope_param_count, rope_param, rope_save, rope_load,    rope_describe,
                                               rope_destroy,     rope_state, 0,         NULL,         rope_buffers,
                                               rope_memory};

nmz_layer *nmz_layer_rope_attention(int heads, int kv_heads, int64_t head_dim, double theta, int64_t max_len,
                                    int bias) {
    rope_layer *a;
    nmz_layer *l;
    if (heads < 1 || kv_heads < 1 || kv_heads > heads || heads % kv_heads || head_dim < 0 || head_dim % 2 ||
        !(theta > 1) || max_len < 0 || (bias != 0 && bias != 1)) {
        nmz__fail(NMZ_ERR_ARG, "rope_attention needs heads >= 1 that key/value heads divide, an even head size (0 = "
                               "features / heads), theta > 1 and a context length >= 0");
        return NULL;
    }
    if (!(a = calloc(1, sizeof *a))) {
        nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        return NULL;
    }
    a->H = heads;
    a->K = kv_heads;
    a->d = head_dim;
    a->theta = theta;
    a->max_len = max_len;
    a->bias = bias;
    l = nmz_layer_alloc(&nmz__rope_attention_ops, a);
    if (!l) free(a);
    return l;
}

int64_t nmz__rope_max_len(const nmz_layer *l) {
    return l && l->ops == &nmz__rope_attention_ops ? ((const rope_layer *)l->self)->max_len : 0;
}

int nmz__rope_heads(const nmz_layer *l) {
    return l && l->ops == &nmz__rope_attention_ops ? ((const rope_layer *)l->self)->H : 0;
}

/* ================================================================ glu ffn */

typedef struct glu_layer {
    int64_t D, F;
    nmz_act act; /* NMZ_ACT_SIGMOID stands for silu here (z·σ(z)); or NMZ_ACT_GELU_TANH */
    nmz_tensor Wg, Wu, Wd, dWg, dWu, dWd;
    nmz_tensor g, u, a, dg, du; /* [B, T, F] */
    int dev;                    /* the last forward ran on the device */
} glu_layer;

static double silu(double z) { return z / (1.0 + exp(-z)); }

static double gelu_t(double z) { return 0.5 * z * (1.0 + tanh(0.7978845608028654 * (z + 0.044715 * z * z * z))); }

static double act_f(const glu_layer *k, double z) { return k->act == NMZ_ACT_GELU_TANH ? gelu_t(z) : silu(z); }

static double act_d(const glu_layer *k, double z) {
    if (k->act == NMZ_ACT_GELU_TANH) {
        const double c = 0.7978845608028654, u = c * (z + 0.044715 * z * z * z), t = tanh(u);
        return 0.5 * (1.0 + t) + 0.5 * z * (1.0 - t * t) * c * (1.0 + 3.0 * 0.044715 * z * z);
    } else {
        const double s = 1.0 / (1.0 + exp(-z));
        return s * (1.0 + z * (1.0 - s));
    }
}

static nmz_status glu_setup(nmz_layer *l, int in_rank, const int64_t *in_shape, int *out_rank, int64_t *out_shape) {
    glu_layer *k = l->self;
    int64_t s2[2];
    nmz_status s;
    if ((s = need_rank2(in_rank, "glu_ffn")) != NMZ_OK) return s;
    k->D = in_shape[1];
    if (!k->F && nmz__mul64(4, k->D) < 0) /* (the default hidden size, 4 x features, past int64_t) */
        return nmz__fail(NMZ_ERR_ARG, "glu_ffn: 4 x %" PRId64 " features is too many to count (give the hidden size)",
                         k->D);
    if (!k->F) k->F = 4 * k->D;
    s2[0] = k->D;
    s2[1] = k->F;
    if ((s = nmz_tensor_init(&k->Wg, 2, s2)) != NMZ_OK || (s = nmz__tensor_shape_only(&k->dWg, 2, s2)) != NMZ_OK ||
        (s = nmz_tensor_init(&k->Wu, 2, s2)) != NMZ_OK || (s = nmz__tensor_shape_only(&k->dWu, 2, s2)) != NMZ_OK)
        return s;
    s2[0] = k->F;
    s2[1] = k->D;
    if ((s = nmz_tensor_init(&k->Wd, 2, s2)) != NMZ_OK || (s = nmz__tensor_shape_only(&k->dWd, 2, s2)) != NMZ_OK) return s;
    *out_rank = 2;
    out_shape[0] = in_shape[0];
    out_shape[1] = k->D;
    return NMZ_OK;
}

static nmz_status glu_init(nmz_layer *l, nmz_rng *rng, const nmz_layer *next) {
    glu_layer *k = l->self;
    (void)next;
    glorot(&k->Wg, k->D, k->F, rng);
    glorot(&k->Wu, k->D, k->F, rng);
    glorot(&k->Wd, k->F, k->D, rng);
    return NMZ_OK;
}

static nmz_status glu_forward(nmz_layer *l, const nmz_tensor *x, nmz_tensor *y, const nmz_ctx *ctx) {
    glu_layer *k = l->self;
    const int64_t B = x->shape[0], T = x->shape[1], rows = B * T, D = k->D, F = k->F;
    int64_t shape[3];
    float *pg, *pu, *pa;
    int64_t i;
    nmz_status s;
    const nmz_backend *be;
    shape[0] = B;
    shape[1] = T;
    shape[2] = F;
    if ((s = nmz_tensor_reshape(&k->g, 3, shape)) != NMZ_OK || (s = nmz_tensor_reshape(&k->u, 3, shape)) != NMZ_OK ||
        (s = nmz_tensor_reshape(&k->a, 3, shape)) != NMZ_OK)
        return s;
    if ((be = dec_device(ctx)) != NULL) {
        const float *dx = nmz__r(be, x);
        float *dg = nmz__w(be, &k->g), *du = nmz__w(be, &k->u), *da = nmz__w(be, &k->a);
        if (!dx || !dg || !du || !da) return nmz__op_failed();
        if ((s = dmm(be, 0, rows, F, D, dx, D, nmz__r(be, &k->Wg), F, dg, F)) != NMZ_OK ||
            (s = dmm(be, 0, rows, F, D, dx, D, nmz__r(be, &k->Wu), F, du, F)) != NMZ_OK ||
            (s = be->glu_forward(be, k->act, (size_t)k->a.size, dg, du, da)) != NMZ_OK)
            return s;
        k->dev = 1;
        return dmm(be, 0, rows, D, F, da, F, nmz__r(be, &k->Wd), D, nmz__w(be, y), D);
    }
    k->dev = 0;
    pg = nmz__hw(&k->g);
    pu = nmz__hw(&k->u);
    pa = nmz__hw(&k->a);
    if ((s = mm(ctx, 0, rows, F, D, nmz__hr(x), D, nmz__hr(&k->Wg), F, pg, F)) != NMZ_OK ||
        (s = mm(ctx, 0, rows, F, D, nmz__hr(x), D, nmz__hr(&k->Wu), F, pu, F)) != NMZ_OK)
        return s;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nmz_threads()) if (k->a.size > 65536)
#endif
    for (i = 0; i < k->a.size; i++) pa[i] = (float)act_f(k, pg[i]) * pu[i];
    if ((s = mm(ctx, 0, rows, D, F, pa, F, nmz__hr(&k->Wd), D, nmz__hw(y), D)) != NMZ_OK) return s;
    if (NMZ_TRACING(ctx)) {
        nmz_trace_item it[5] = {{"x", x}, {"gate", &k->g}, {"up", &k->u}, {"a", &k->a}, {"y", y}};
        nmz_trace_emit(ctx, NMZ_TRACE_FORWARD, "glu_ffn", NULL, 0, NULL, 5, it);
    }
    return NMZ_OK;
}

static nmz_status glu_backward(nmz_layer *l, const nmz_tensor *x, const nmz_tensor *y, const nmz_tensor *dy,
                               nmz_tensor *dx, const nmz_ctx *ctx) {
    glu_layer *k = l->self;
    const int64_t rows = x->shape[0] * x->shape[1], D = k->D, F = k->F;
    const float *pg, *pu, *pa;
    float *pdg, *pdu;
    int64_t i;
    nmz_status s;
    (void)y;
    if (k->a.size != rows * F) return nmz__fail(NMZ_ERR_STATE, "glu_ffn: backward without a matching forward");
    if ((s = shape_like(&k->dg, &k->g)) != NMZ_OK || (s = shape_like(&k->du, &k->g)) != NMZ_OK) return s;
    if (k->dev) {
        const nmz_backend *be = ctx->backend;
        const float *bx = nmz__r(be, x), *bdy = nmz__r(be, dy), *bg = nmz__r(be, &k->g), *bu = nmz__r(be, &k->u),
                    *ba = nmz__r(be, &k->a);
        float *bdg = nmz__w(be, &k->dg), *bdu = nmz__w(be, &k->du);
        if (!be->glu_backward || !bx || !bdy || !bg || !bu || !ba || !bdg || !bdu) return nmz__op_failed();
        /* ∂L/∂Wd += aᵀ·∂L/∂y; ∂L/∂a = ∂L/∂y·Wdᵀ (into dg, which the product's backward overwrites) */
        if ((s = dmm(be, NMZ_MM_TRANS_A | NMZ_MM_ACCUMULATE, F, D, rows, ba, F, bdy, D, nmz__u(be, &k->dWd), D)) != NMZ_OK ||
            (s = dmm(be, NMZ_MM_TRANS_B, rows, F, D, bdy, D, nmz__r(be, &k->Wd), D, bdg, F)) != NMZ_OK ||
            (s = be->glu_backward(be, k->act, (size_t)k->a.size, bg, bu, bdg, bdg, bdu)) != NMZ_OK ||
            (s = dmm(be, NMZ_MM_TRANS_A | NMZ_MM_ACCUMULATE, D, F, rows, bx, D, bdg, F, nmz__u(be, &k->dWg), F)) != NMZ_OK ||
            (s = dmm(be, NMZ_MM_TRANS_A | NMZ_MM_ACCUMULATE, D, F, rows, bx, D, bdu, F, nmz__u(be, &k->dWu), F)) != NMZ_OK)
            return s;
        if (dx) {
            float *bdx = nmz__w(be, dx);
            if ((s = dmm(be, NMZ_MM_TRANS_B, rows, D, F, bdg, F, nmz__r(be, &k->Wg), F, bdx, D)) != NMZ_OK ||
                (s = dmm(be, NMZ_MM_TRANS_B | NMZ_MM_ACCUMULATE, rows, D, F, bdu, F, nmz__r(be, &k->Wu), F, bdx, D)) != NMZ_OK)
                return s;
        }
        return NMZ_OK;
    }
    pg = nmz__hr(&k->g);
    pu = nmz__hr(&k->u);
    pa = nmz__hr(&k->a);
    pdg = nmz__hw(&k->dg);
    pdu = nmz__hw(&k->du);
    /* ∂L/∂Wd += aᵀ·∂L/∂y; ∂L/∂a = ∂L/∂y·Wdᵀ (into dg for a moment) */
    if ((s = mm(ctx, NMZ_MM_TRANS_A | NMZ_MM_ACCUMULATE, F, D, rows, pa, F, nmz__hr(dy), D, nmz__hu(&k->dWd), D)) != NMZ_OK ||
        (s = mm(ctx, NMZ_MM_TRANS_B, rows, F, D, nmz__hr(dy), D, nmz__hr(&k->Wd), D, pdg, F)) != NMZ_OK)
        return s;
    for (i = 0; i < k->a.size; i++) {
        const double da = pdg[i];
        pdu[i] = (float)(da * act_f(k, pg[i]));
        pdg[i] = (float)(da * pu[i] * act_d(k, pg[i]));
    }
    if ((s = mm(ctx, NMZ_MM_TRANS_A | NMZ_MM_ACCUMULATE, D, F, rows, nmz__hr(x), D, pdg, F, nmz__hu(&k->dWg), F)) != NMZ_OK ||
        (s = mm(ctx, NMZ_MM_TRANS_A | NMZ_MM_ACCUMULATE, D, F, rows, nmz__hr(x), D, pdu, F, nmz__hu(&k->dWu), F)) != NMZ_OK)
        return s;
    if (dx) {
        float *pdx = nmz__hw(dx);
        if ((s = mm(ctx, NMZ_MM_TRANS_B, rows, D, F, pdg, F, nmz__hr(&k->Wg), F, pdx, D)) != NMZ_OK ||
            (s = mm(ctx, NMZ_MM_TRANS_B | NMZ_MM_ACCUMULATE, rows, D, F, pdu, F, nmz__hr(&k->Wu), F, pdx, D)) != NMZ_OK)
            return s;
    }
    return NMZ_OK;
}

static int glu_param_count(const nmz_layer *l) {
    (void)l;
    return 3;
}

static nmz_param glu_param(nmz_layer *l, int i) {
    glu_layer *k = l->self;
    nmz_param none = {NULL, NULL, NULL};
    switch (i) {
    case 0: return mkparam("W_gate", &k->Wg, &k->dWg);
    case 1: return mkparam("W_up", &k->Wu, &k->dWu);
    case 2: return mkparam("W_down", &k->Wd, &k->dWd);
    default: return none;
    }
}

int nmz__glu_act(const nmz_layer *l) { return l && l->ops == &nmz__glu_ffn_ops ? (int)((const glu_layer *)l->self)->act : -1; }

static nmz_status glu_save(const nmz_layer *l, nmz_writer *w) {
    const glu_layer *k = l->self;
    nmz_write_size(w, k->F);
    return nmz_write_u32(w, (uint32_t)k->act);
}

static nmz_status glu_load(nmz_layer **out, nmz_reader *r) {
    int64_t F = 0;
    uint32_t act = 0;
    nmz_read_size(r, &F);
    if (nmz_read_u32(r, &act) != NMZ_OK) return r->err;
    if (act != NMZ_ACT_SIGMOID && act != NMZ_ACT_GELU_TANH) return nmz__fail(NMZ_ERR_FORMAT, "corrupt glu_ffn config");
    *out = nmz_layer_glu_ffn(F, act == NMZ_ACT_GELU_TANH);
    return *out ? NMZ_OK : NMZ_ERR_NOMEM;
}

static void glu_describe(const nmz_layer *l, char *buf, size_t n) {
    const glu_layer *k = l->self;
    snprintf(buf, n, "gated ffn %" PRId64 "->%" PRId64 "->%" PRId64 " (%s)", k->D, k->F, k->D,
             k->act == NMZ_ACT_GELU_TANH ? "gelu_tanh" : "silu");
}

static void glu_destroy(nmz_layer *l) {
    glu_layer *k = l->self;
    nmz_tensor *all[] = {&k->Wg, &k->Wu, &k->Wd, &k->dWg, &k->dWu, &k->dWd, &k->g, &k->u, &k->a, &k->dg, &k->du};
    size_t i;
    if (!k) return;
    for (i = 0; i < sizeof all / sizeof all[0]; i++) nmz_tensor_free(all[i]);
    free(k);
}

static int glu_buffers(nmz_layer *l, nmz_tensor **out, int max) {
    glu_layer *k = l->self;
    nmz_tensor *all[] = {&k->g, &k->u, &k->a, &k->dg, &k->du};
    return nmz__list(out, max, (int)(sizeof all / sizeof all[0]), all);
}

static void glu_memory(nmz_layer *l, int64_t rows, int64_t T, int training, nmz_memory_plan *p) {
    glu_layer *k = l->self;
    const nmz_backend *back = plan_host_path(p, l, training);
    const int64_t BT = plan_mul(rows, T), D = k->D, F = k->F;
    int64_t shape[3];
    shape[0] = rows;
    shape[1] = T;
    shape[2] = F;
    nmz_plan_tensor(p, &k->g, 3, shape);
    nmz_plan_tensor(p, &k->u, 3, shape);
    nmz_plan_tensor(p, &k->a, 3, shape);
    nmz_plan_gemm(p, 0, BT, F, D, D, F, F);
    nmz_plan_gemm(p, 0, BT, D, F, F, D, D);
    if (nmz__plan_traced(p)) {
        const size_t n = nmz__mul_sat((size_t)BT, (size_t)F);
        nmz__plan_item it[5];
        it[0] = nmz__plan_io(p, "x", NMZ__IO_X);
        it[1] = nmz__plan_it("gate", &k->g, n);
        it[2] = nmz__plan_it("up", &k->u, n);
        it[3] = nmz__plan_it("a", &k->a, n);
        it[4] = nmz__plan_io(p, "y", NMZ__IO_Y);
        nmz__plan_event(p, NMZ_TRACE_FORWARD, "glu_ffn", "", 0, 5, it);
    }
    if (training) {
        nmz_plan_tensor(p, &k->dg, 3, shape);
        nmz_plan_tensor(p, &k->du, 3, shape);
        nmz_plan_gemm(p, NMZ_MM_TRANS_A | NMZ_MM_ACCUMULATE, F, D, BT, F, D, D);
        nmz_plan_gemm(p, NMZ_MM_TRANS_B, BT, F, D, D, D, F);
        nmz_plan_gemm(p, NMZ_MM_TRANS_A | NMZ_MM_ACCUMULATE, D, F, BT, D, F, F);
        nmz_plan_gemm(p, NMZ_MM_TRANS_B, BT, D, F, F, F, D);
        nmz_plan_gemm(p, NMZ_MM_TRANS_B | NMZ_MM_ACCUMULATE, BT, D, F, F, F, D);
    }
    plan_end(p, back);
}

const nmz_layer_ops nmz__glu_ffn_ops = {"glu_ffn",       glu_setup, glu_init, glu_forward, glu_backward,
                                        glu_param_count, glu_param, glu_save, glu_load,    glu_describe,
                                        glu_destroy,     NULL,      0,        NULL,        glu_buffers, glu_memory};

nmz_layer *nmz_layer_glu_ffn(int64_t hidden, int gelu) {
    glu_layer *k;
    nmz_layer *l;
    if (hidden < 0) {
        nmz__fail(NMZ_ERR_ARG, "glu_ffn needs a hidden size >= 0 (0 = 4 x features)");
        return NULL;
    }
    if (!(k = calloc(1, sizeof *k))) {
        nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        return NULL;
    }
    k->F = hidden;
    k->act = gelu ? NMZ_ACT_GELU_TANH : NMZ_ACT_SIGMOID;
    l = nmz_layer_alloc(&nmz__glu_ffn_ops, k);
    if (!l) free(k);
    return l;
}
