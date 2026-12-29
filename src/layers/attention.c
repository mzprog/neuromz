/* attention.c — multi-head self-attention. x [B, T, D] → y [B, T, D].
 *
 * H heads of d = head_dim numbers, E = H·d. The projections sit side by
 * side in one matrix (as the LSTM gates do):
 *     [q | k | v] = x·W_qkv + b_qkv               W_qkv [D, 3E], b_qkv [3E]
 * For every head h and every query position t, over the keys j it sees (j ∈ V_t):
 *     s_tj = q_t·k_j / √d                         raw scores
 *     a_tj = exp(s_tj) / Σ_{i∈V_t} exp(s_ti)      attention weights (softmax)
 *     c_t  = Σ_{j∈V_t} a_tj · v_j                 context: a weighted sum of values
 * The mode (`W:attn=` in `new`) says which keys a position sees, as the first Tf positions seeing one another
 * (V_t = 0 … max(t, Tf − 1), nmz_attn_dims):
 *     causal   Tf = 0: itself and the positions before it (the default; a text model may not look at the
 *              characters it is to predict)
 *     full     Tf = T: every position (an image's squares, in no order)
 *     prefix   Tf = the sequence's prefix (ctx->prefix: an image's squares, before a text): the prefix sees all of
 *              itself, every later position the prefix and the positions before it
 * The heads' contexts are put side by side and projected back:
 *     y_t  = [c_t(head 1) | … | c_t(head H)]·W_o + b_o     W_o [E, D], b_o [D]
 *
 * Backward (per head, ⊙ element-wise, everything for j ∈ V_t only):
 *     ∂L/∂c = ∂L/∂y·W_oᵀ                 ∂L/∂W_o += cᵀ·∂L/∂y
 *     ∂L/∂a_tj = ∂L/∂c_t · v_j            ∂L/∂v_j += Σ_t a_tj · ∂L/∂c_t
 *     ∂L/∂s_tj = a_tj (∂L/∂a_tj − Σ_i a_ti ∂L/∂a_ti)    (softmax Jacobian)
 *     ∂L/∂q_t = Σ_j ∂L/∂s_tj · k_j / √d   ∂L/∂k_j += Σ_t ∂L/∂s_tj · q_t / √d
 *     ∂L/∂W_qkv += xᵀ·∂L/∂[q|k|v]        ∂L/∂x = ∂L/∂[q|k|v]·W_qkvᵀ
 * A masked pair (j ∉ V_t) has a_tj = 0 and gets no gradient, so the output at
 * position t — and a loss on it — never depends on x_j for j ∉ V_t (tested).
 *
 * KV cache (generation): with carry on, the keys and values of every
 * position seen so far are the layer's state [B, Tc, 2E] (k | v per
 * position). A forward pass over T new positions appends to it in place
 * (nmz__tensor_extend: no copy per step) and lets the new queries attend to
 * all Tc + T positions, read from the cache itself. Each query's scores, softmax
 * and weighted sum are computed by the same code with the same operation
 * order as without the cache, so the result is bit-identical (tested).
 * The gradient into cached keys/values is dropped, like the
 * carried state of a recurrent layer; training never carries a cache.
 * A full layer cannot run in pieces (the cached positions would need to see the new ones), and a prefix layer only
 * once its whole prefix is in the first piece: both are refused with a carry otherwise. */
#include "internal.h"
#include "transformer_parts.h"

#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct attn_layer {
    int heads;
    int64_t hd, hd_req, E, D;
    int mode;         /* nmz_attn_mode                                             */
    int64_t seen;     /* the last forward's Tf: its first Tf positions saw one another */
    nmz_tensor Wqkv, bqkv, Wo, bo, dWqkv, dbqkv, dWo, dbo;
    nmz_tensor qkv;   /* [B, T, 3E] of the last forward                          */
    nmz_tensor kv;    /* [B, Tk, 2E]: keys | values (no cache; the cache's spare)  */
    nmz_tensor P;     /* [B, H, T, Tk]: attention weights (0 where masked)         */
    nmz_tensor S;     /* [B, H, T, Tk]: raw scores (tracing only)                  */
    nmz_tensor cv;    /* [B, T, E]: contexts, heads side by side                   */
    nmz_tensor state; /* the KV cache [B, Tc, 2E] when carrying, or empty          */
    int64_t past;     /* cached positions the last forward attended to (Tc)        */
    nmz_tensor dcv, dqkv, dkv, dP;
    nmz_tensor tmp[6];
    int inplace;      /* the fast CPU kernels, no cache: keys | values read in qkv */
    int cached;       /* the last forward read them from the cache (state) itself  */
} attn_layer;

/* the tensor that holds the last forward's keys | values */
static nmz_tensor *keys_of(attn_layer *a) { return a->cached ? &a->state : &a->kv; }

/* columns col0 … col0+n−1 of a [B, R, C] tensor into [B, R, n] */
static nmz_status cols3(const nmz_tensor *src, int64_t col0, int64_t n, nmz_tensor *dst) {
    int64_t shape[3], b, r, B = src->shape[0], R = src->shape[1], C = src->shape[2];
    const float *sp = nmz__hr(src);
    float *dp;
    nmz_status s;
    shape[0] = B;
    shape[1] = R;
    shape[2] = n;
    if ((s = nmz_tensor_reshape(dst, 3, shape)) != NMZ_OK) return s;
    dp = nmz__hw(dst);
    for (b = 0; b < B; b++)
        for (r = 0; r < R; r++)
            memcpy(dp + (b * R + r) * n, sp + (b * R + r) * C + col0, (size_t)n * sizeof(float));
    return NMZ_OK;
}

static nmz_status attn_setup(nmz_layer *l, int in_rank, const int64_t *in_shape, int *out_rank, int64_t *out_shape) {
    attn_layer *a = l->self;
    int64_t s2[2], n;
    nmz_status s;
    if (in_rank != 2)
        return nmz__fail(NMZ_ERR_SHAPE, "attention needs [steps, features] per sample (e.g. after an embedding), got rank %d",
                         in_rank);
    a->D = in_shape[1];
    if (a->hd_req == 0) {
        if (a->D % a->heads)
            return nmz__fail(NMZ_ERR_SHAPE,
                             "attention: %" PRId64 " features do not split into %d heads (give head_dim)", a->D,
                             a->heads);
        a->hd = a->D / a->heads;
    } else {
        a->hd = a->hd_req;
    }
    if (a->hd < 1 || nmz__mul64(3, nmz__mul64(a->heads, a->hd)) < 0) /* (q, k and v: 3 x heads x head_dim) */
        return nmz__fail(NMZ_ERR_ARG, "attention: 3 x heads x head_dim (%d x %" PRId64 ") is too many to count",
                         a->heads, a->hd);
    a->E = a->heads * a->hd;
    s2[0] = a->D;
    s2[1] = 3 * a->E;
    if ((s = nmz_tensor_init(&a->Wqkv, 2, s2)) != NMZ_OK || (s = nmz__tensor_shape_only(&a->dWqkv, 2, s2)) != NMZ_OK) return s;
    n = 3 * a->E;
    if ((s = nmz_tensor_init(&a->bqkv, 1, &n)) != NMZ_OK || (s = nmz__tensor_shape_only(&a->dbqkv, 1, &n)) != NMZ_OK) return s;
    s2[0] = a->E;
    s2[1] = a->D;
    if ((s = nmz_tensor_init(&a->Wo, 2, s2)) != NMZ_OK || (s = nmz__tensor_shape_only(&a->dWo, 2, s2)) != NMZ_OK) return s;
    if ((s = nmz_tensor_init(&a->bo, 1, &a->D)) != NMZ_OK || (s = nmz__tensor_shape_only(&a->dbo, 1, &a->D)) != NMZ_OK) return s;
    *out_rank = 2;
    out_shape[0] = in_shape[0];
    out_shape[1] = a->D;
    return NMZ_OK;
}

static void glorot(nmz_tensor *W, int64_t fan_in, int64_t fan_out, nmz_rng *rng) {
    double limit = sqrt(6.0 / (double)(fan_in + fan_out));
    float *w = nmz__hw(W);
    int64_t i;
    for (i = 0; i < W->size; i++) w[i] = (float)((2.0 * nmz_rng_uniform(rng) - 1.0) * limit);
}

static nmz_status attn_init(nmz_layer *l, nmz_rng *rng, const nmz_layer *next) {
    attn_layer *a = l->self;
    (void)next;
    glorot(&a->Wqkv, a->D, a->E, rng); /* each of q, k, v is a D → E projection */
    glorot(&a->Wo, a->E, a->D, rng);
    nmz_tensor_zero(&a->bqkv);
    nmz_tensor_zero(&a->bo);
    return NMZ_OK;
}

/* ------------------------------------------------- the CPU kernels
 * The core for row b's key | value head kh and its G query heads (nmz_attn_dims, neuromz_backend.h): scores, softmax,
 * weighted sum — the reference loops, the dot products in double. */
static void attend(const nmz_attn_dims *g, const float *Q, const float *KV, float *P, float *S, float *C, int64_t b,
                   int64_t kh) {
    const int64_t H = g->H, G = g->G, T = g->T, Tk = g->Tk, d = g->d, h0 = kh * G;
    const double scale = 1.0 / sqrt((double)d);
    const float *keys = KV + (size_t)(b * Tk) * g->kvs + (size_t)(kh * d), *vals = keys + g->vo;
    const int64_t ps = T * Tk; /* from one head's weights to the next's */
    int64_t t, i, j, k;
    for (t = 0; t < T; t++) {
        const int64_t last = nmz_attn_last(g, t); /* keys 0 … last are visible */
        const int64_t at = ((b * H + h0) * T + t) * Tk;
        const float *q = Q + (size_t)(b * T + t) * g->qs + h0 * d;
        float *p0 = P + at, *c = C + (size_t)(b * T + t) * g->cs + h0 * d;
        for (j = 0; j <= last; j++) {
            const float *kj = keys + (size_t)j * g->kvs;
            for (i = 0; i < G; i++) p0[i * ps + j] = (float)(nmz__dot(q + i * d, kj, d) * scale);
        }
        for (i = 0; i < G; i++) {
            float *p = p0 + i * ps;
            double mx = -HUGE_VAL, sum = 0.0;
            for (j = 0; j <= last; j++)
                if (p[j] > mx) mx = p[j];
            if (S) memcpy(S + at + i * ps, p, (size_t)(last + 1) * sizeof(float));
            for (j = 0; j <= last; j++) {
                double e = exp((double)p[j] - mx);
                sum += e;
                p[j] = (float)e;
            }
            for (j = 0; j <= last; j++) p[j] = (float)(p[j] / sum);
            for (j = last + 1; j < Tk; j++) p[j] = 0.0f; /* masked */
            for (k = 0; k < d; k++) c[i * d + k] = 0.0f;
        }
        for (j = 0; j <= last; j++) {
            const float *v = vals + (size_t)j * g->kvs;
            for (i = 0; i < G; i++) {
                const float pj = p0[i * ps + j];
                float *ci = c + i * d;
                for (k = 0; k < d; k++) ci[k] += pj * v[k];
            }
        }
    }
}

void nmz__ref_attend(const nmz_attn_dims *g, const float *q, const float *kv, float *P, float *S, float *ctx) {
    const int64_t K = g->H / g->G;
    int64_t task;
#ifdef _OPENMP
    const int team = nmz__attn_team(g);
#pragma omp parallel for schedule(static) num_threads(team) if (team > 1)
#endif
    for (task = 0; task < g->B * K; task++) attend(g, q, kv, P, S, ctx, task / K, task % K);
}

nmz_status nmz__cpu_attention_forward(const nmz_backend *be, const nmz_attn_dims *g, const float *q, const float *kv,
                                      float *P, float *S, float *ctx) {
    (void)be;
    nmz__ref_attend(g, q, kv, P, S, ctx);
    return NMZ_OK;
}

/* backward of the core for row b's key | value head kh and its G query heads, one head after another (the key |
 * value gradients sum theirs in head order): a score row's ∂L/∂weights in gr (Tk, double), its ∂L/∂scores rounded
 * once into the queries' and keys' gradients and into DP when there is one (a trace's) */
static void attend_back(const nmz_attn_dims *g, const float *Q, const float *KV, const float *P, const float *DC,
                        float *DP, float *DQ, float *DKV, int64_t b, int64_t kh, double *gr) {
    const int64_t H = g->H, G = g->G, T = g->T, Tk = g->Tk, d = g->d;
    const double scale = 1.0 / sqrt((double)d);
    const size_t at_kv = (size_t)(b * Tk) * g->kvs + (size_t)(kh * d);
    const float *keys = KV + at_kv, *vals = keys + g->vo;
    float *dkeys = DKV + at_kv, *dvals = dkeys + g->vo;
    int64_t h, t, j, k;
    for (h = kh * G; h < (kh + 1) * G; h++)
        for (t = 0; t < T; t++) {
            const int64_t last = nmz_attn_last(g, t);
            const int64_t at = ((b * H + h) * T + t) * Tk;
            const float *q = Q + (size_t)(b * T + t) * g->qs + h * d, *p = P + at;
            const float *dc = DC + (size_t)(b * T + t) * g->cs + h * d;
            float *dp = DP ? DP + at : NULL, *dq = DQ + (size_t)(b * T + t) * g->qs + h * d;
            double dot = 0.0;
            for (j = 0; j <= last; j++) {
                const float *v = vals + (size_t)j * g->kvs;
                float *dv = dvals + (size_t)j * g->kvs;
                const float pj = p[j];
                const double gj = nmz__dot(dc, v, d); /* ∂L/∂a_tj */
                dot += pj * gj;
                gr[j] = gj;
                for (k = 0; k < d; k++) dv[k] += pj * dc[k];
            }
            for (j = 0; j <= last; j++) {
                const float *kj = keys + (size_t)j * g->kvs;
                float *dk = dkeys + (size_t)j * g->kvs;
                const double ds = p[j] * (gr[j] - dot); /* ∂L/∂s_tj */
                const float gs = (float)(ds * scale);
                if (dp) dp[j] = (float)ds;
                for (k = 0; k < d; k++) {
                    dq[k] += gs * kj[k];
                    dk[k] += gs * q[k];
                }
            }
            for (j = last + 1; dp && j < Tk; j++) dp[j] = 0.0f;
        }
}

nmz_status nmz__ref_attend_back(const nmz_attn_dims *g, const float *q, const float *kv, const float *P,
                                const float *dctx, float *dP, float *dq, float *dkv) {
    const int64_t K = g->H / g->G;
    /* a task's score row (B·K·Tk: no more than the weights' B·H·T·Tk, a tensor that exists) */
    double *rows = malloc((size_t)(g->B * K * (g->Tk > 0 ? g->Tk : 1)) * sizeof *rows);
    int64_t task;
    if (!rows) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nmz_threads()) \
    if (g->B * K > 1 && (double)g->G * (double)g->T * (double)g->Tk * (double)g->d > 2e4)
#endif
    for (task = 0; task < g->B * K; task++)
        attend_back(g, q, kv, P, dctx, dP, dq, dkv, task / K, task % K, rows + task * g->Tk);
    free(rows);
    return NMZ_OK;
}

nmz_status nmz__cpu_attention_backward(const nmz_backend *be, const nmz_attn_dims *g, const float *q, const float *kv,
                                       const float *P, const float *dctx, float *dP, float *dq, float *dkv) {
    (void)be;
    return nmz__ref_attend_back(g, q, kv, P, dctx, dP, dq, dkv);
}

/* rows of keys | values: kv[b, Tp + t] = qkv[b, t] columns E … 3E (and back
 * for the gradient, to_kv = 0) */
static nmz_status kv_rows(const nmz_backend *be, int64_t B, int64_t T, int64_t Tk, int64_t Tp, int64_t E, float *qkv,
                          float *kv, int to_kv) {
    const size_t e2 = (size_t)(2 * E), e3 = (size_t)(3 * E);
    int64_t b;
    nmz_status s = NMZ_OK;
    if (Tp == 0) /* all rows line up: one strided copy */
        return to_kv ? be->copy(be, (size_t)(B * T), e2, qkv + E, e3, kv, e2)
                     : be->copy(be, (size_t)(B * T), e2, kv, e2, qkv + E, e3);
    for (b = 0; b < B && s == NMZ_OK; b++) {
        float *q = qkv + b * T * 3 * E + E, *k = kv + (b * Tk + Tp) * 2 * E;
        s = to_kv ? be->copy(be, (size_t)T, e2, q, e3, k, e2) : be->copy(be, (size_t)T, e2, k, e2, q, e3);
    }
    return s;
}

/* the core's dimensions: the keys | values in the projection's rows (in place: rows of 3E) or in kv (rows of 2E) */
static nmz_attn_dims attn_dims(const attn_layer *a, int64_t B, int64_t T, int64_t Tp) {
    const int64_t E = a->E;
    const nmz_attn_dims g = {B,         a->heads,  1,         T,         Tp + T, Tp, a->hd, (size_t)3 * E,
                             (size_t)((a->inplace ? 3 : 2) * E), (size_t)E, (size_t)E, a->seen};
    return g;
}

/* the positions that see one another among Tk (nmz_attn_dims.Tf): none (causal), all (full), or the prefix */
static int64_t seen_first(const attn_layer *a, const nmz_ctx *ctx, int64_t Tk) {
    if (a->mode == NMZ_ATTN_FULL) return Tk;
    if (a->mode == NMZ_ATTN_PREFIX) return ctx->prefix < Tk ? ctx->prefix : Tk;
    return 0;
}

static nmz_status attn_forward(nmz_layer *l, const nmz_tensor *x, nmz_tensor *y, const nmz_ctx *ctx) {
    attn_layer *a = l->self;
    const nmz_backend *be = ctx->backend;
    const int64_t B = x->shape[0], T = x->shape[1], D = a->D, E = a->E;
    const int H = a->heads;
    int64_t Tp = 0, Tk, shape[4];
    const int tracing = NMZ_TRACING(ctx);
    nmz_attn_dims g;
    const float *px, *pWqkv, *pbqkv, *pWo, *pbo;
    float *pqkv, *pkv, *pP, *pS = NULL, *pcv, *py;
    nmz_status s;
    if (ctx->carry && ctx->training)
        return nmz__fail(NMZ_ERR_UNSUPPORTED, "attention layers do not carry state in training (the cache would hold "
                                              "keys with no gradient path); train with carry_state = 0");
    if (ctx->carry && a->state.size > 0 && a->state.rank == 3 && a->state.shape[0] == B) Tp = a->state.shape[1];
    Tk = Tp + T;
    if (ctx->carry && a->mode == NMZ_ATTN_FULL)
        return nmz__fail(NMZ_ERR_UNSUPPORTED, "an attn=full block lets every position see the later ones, so the model "
                                              "cannot run one position at a time (generate)");
    if (ctx->carry && a->mode == NMZ_ATTN_PREFIX && Tp < ctx->prefix && (Tp > 0 || Tk < ctx->prefix))
        return nmz__fail(NMZ_ERR_UNSUPPORTED, "an attn=prefix block needs its whole prefix (%" PRId64
                                              " positions) in its first pass", ctx->prefix);
    a->past = Tp;
    a->seen = seen_first(a, ctx, Tk);
    /* Without a cache the core reads the keys and values where the projection put them (columns E…3E of qkv,
     * row stride 3E) instead of a copy in kv: one copy fewer each way, and no kv, dkv tensors. */
    a->inplace = Tp == 0 && !ctx->carry && !tracing;
    a->cached = ctx->carry;
    shape[0] = B;
    shape[1] = T;
    shape[2] = 3 * E;
    if ((s = nmz_tensor_reshape(&a->qkv, 3, shape)) != NMZ_OK) return s;
    shape[1] = Tk;
    shape[2] = 2 * E;
    if (a->inplace) {
        nmz_tensor_free(&a->kv);
        nmz_tensor_free(&a->dkv);
    } else if ((s = ctx->carry ? nmz__tensor_extend(&a->state, &a->kv, B, T, 2 * E, be) /* kv: its spare */
                               : nmz_tensor_reshape(&a->kv, 3, shape)) != NMZ_OK) {
        return s;
    }
    shape[0] = B;
    shape[1] = H;
    shape[2] = T;
    shape[3] = Tk;
    if ((s = nmz__tensor_reshape_growing(&a->P, 4, shape, ctx->carry, be)) != NMZ_OK) return s;
    if (tracing) {
        if ((s = nmz_tensor_reshape(&a->S, 4, shape)) != NMZ_OK || (s = nmz__zero_on(be, &a->S)) != NMZ_OK) return s;
        if (!(pS = nmz__u(be, &a->S))) return nmz__op_failed();
    }
    shape[1] = T;
    shape[2] = E;
    if ((s = nmz_tensor_reshape(&a->cv, 3, shape)) != NMZ_OK) return s;
    px = nmz__r(be, x);
    pWqkv = nmz__r(be, &a->Wqkv);
    pbqkv = nmz__r(be, &a->bqkv);
    pWo = nmz__r(be, &a->Wo);
    pbo = nmz__r(be, &a->bo);
    pqkv = nmz__w(be, &a->qkv);
    pkv = a->inplace ? pqkv + E : ctx->carry ? nmz__u(be, &a->state) : nmz__w(be, &a->kv);
    pP = nmz__w(be, &a->P);
    pcv = nmz__w(be, &a->cv);
    py = nmz__w(be, y);
    if (!px || !pWqkv || !pbqkv || !pWo || !pbo || !pqkv || !pkv || !pP || !pcv || !py) return nmz__op_failed();
    g = attn_dims(a, B, T, Tp);
    if (a->inplace && be == &nmz__cpu_fast_backend) { /* the fast path: the bias in the GEMM, the core on qkv as it is */
        if ((s = nmz__fast_dense(B * T, D, 3 * E, px, pWqkv, pbqkv, pqkv, NMZ_ACT_LINEAR, 0.0f, NULL)) != NMZ_OK)
            return s;
        nmz__fast_attend(&g, pqkv, pkv, pP, pcv);
        return nmz__fast_dense(B * T, E, D, pcv, pWo, pbo, py, NMZ_ACT_LINEAR, 0.0f, NULL);
    }
    /* [q | k | v] = x·W_qkv + b_qkv */
    if ((s = be->gemm(be, 0, B * T, 3 * E, D, px, D, pWqkv, 3 * E, pqkv, 3 * E)) != NMZ_OK ||
        (s = be->add_bias(be, (size_t)(B * T), 3 * E, pqkv, pbqkv)) != NMZ_OK)
        return s;
    if (!a->inplace && (s = kv_rows(be, B, T, Tk, Tp, E, pqkv, pkv, 1)) != NMZ_OK) return s; /* the new positions */
    if ((s = be->attention_forward(be, &g, pqkv, pkv, pP, pS, pcv)) != NMZ_OK) return s;
    if ((s = be->gemm(be, 0, B * T, D, E, pcv, E, pWo, D, py, D)) != NMZ_OK ||
        (s = be->add_bias(be, (size_t)(B * T), D, py, pbo)) != NMZ_OK)
        return s;
    if (tracing) {
        nmz_tensor *tp = a->tmp;
        if ((s = cols3(&a->qkv, 0, E, &tp[0])) != NMZ_OK || (s = cols3(keys_of(a), 0, E, &tp[1])) != NMZ_OK ||
            (s = cols3(keys_of(a), E, E, &tp[2])) != NMZ_OK)
            return s;
        {
            nmz_trace_scalar sc[4] = {
                {"heads", H}, {"head_dim", (double)a->hd}, {"past", (double)Tp}, {"prefix", (double)a->seen}};
            nmz_trace_item it[10] = {{"x", x},           {"W_qkv", &a->Wqkv}, {"q", &tp[0]},      {"k", &tp[1]},
                                     {"v", &tp[2]},      {"scores", &a->S},   {"weights", &a->P}, {"context", &a->cv},
                                     {"W_o", &a->Wo},    {"y", y}};
            nmz_trace_emit(ctx, NMZ_TRACE_FORWARD, "attention", NULL, 4, sc, 10, it);
        }
    }
    return NMZ_OK;
}

static nmz_status attn_backward(nmz_layer *l, const nmz_tensor *x, const nmz_tensor *y, const nmz_tensor *dy,
                                nmz_tensor *dx, const nmz_ctx *ctx) {
    attn_layer *a = l->self;
    const nmz_backend *be = ctx->backend;
    const int64_t B = x->shape[0], T = x->shape[1], D = a->D, E = a->E, Tp = a->past, Tk = Tp + T;
    const float *px, *pdy, *pcv, *pWo, *pqkv, *pkv, *pP, *pWqkv;
    float *pdWo, *pdbo, *pdcv, *pdkv, *pdqkv, *pdP, *pdWqkv, *pdbqkv, *pdx = NULL;
    nmz_attn_dims g;
    /* a device with a workspace, untraced: no dP of the layer's own, the backend's one buffer for every layer */
    const int shared_dp = !be->host_memory && be->workspace && !NMZ_TRACING(ctx);
    nmz_status s;
    (void)y;
    if (a->P.rank != 4 || a->P.shape[0] != B || a->P.shape[2] != T || a->P.shape[3] != Tk)
        return nmz__fail(NMZ_ERR_STATE, "attention: backward without a matching forward");
    if (shared_dp) nmz_tensor_free(&a->dP);
    /* backward-only: on a device, the shared workspace */
    if ((s = nmz__transient(ctx, &a->dcv, 3, a->cv.shape, NMZ__WS_ATTN_DCV)) != NMZ_OK ||
        (!a->inplace && (s = nmz__transient(ctx, &a->dkv, 3, keys_of(a)->shape, NMZ__WS_ATTN_DKV)) != NMZ_OK) ||
        (s = nmz__transient(ctx, &a->dqkv, 3, a->qkv.shape, NMZ__WS_ATTN_DQKV)) != NMZ_OK ||
        (!shared_dp && (s = nmz_tensor_reshape(&a->dP, 4, a->P.shape)) != NMZ_OK))
        return s;
    px = nmz__r(be, x);
    pdy = nmz__r(be, dy);
    pcv = nmz__r(be, &a->cv);
    pWo = nmz__r(be, &a->Wo);
    pqkv = nmz__r(be, &a->qkv);
    pkv = a->inplace ? pqkv + E : nmz__r(be, keys_of(a));
    pP = nmz__r(be, &a->P);
    pWqkv = nmz__r(be, &a->Wqkv);
    pdWo = nmz__u(be, &a->dWo);
    pdbo = nmz__u(be, &a->dbo);
    pdcv = nmz__w(be, &a->dcv);
    pdqkv = nmz__w(be, &a->dqkv);
    pdkv = a->inplace ? pdqkv + E : nmz__w(be, &a->dkv);
    pdP = shared_dp ? NULL : nmz__w(be, &a->dP);
    pdWqkv = nmz__u(be, &a->dWqkv);
    pdbqkv = nmz__u(be, &a->dbqkv);
    if (dx) pdx = nmz__w(be, dx);
    if (!px || !pdy || !pcv || !pWo || !pqkv || !pkv || !pP || !pWqkv || !pdWo || !pdbo || !pdcv || !pdkv || !pdqkv ||
        (!pdP && !shared_dp) || !pdWqkv || !pdbqkv || (dx && !pdx))
        return nmz__op_failed();
    /* output projection */
    if ((s = be->gemm(be, NMZ_MM_TRANS_A | NMZ_MM_ACCUMULATE, E, D, B * T, pcv, E, pdy, D, pdWo, D)) != NMZ_OK ||
        (s = be->colsum_add(be, (size_t)(B * T), D, pdy, pdbo)) != NMZ_OK)
        return s;
    if ((s = be->gemm(be, NMZ_MM_TRANS_B, B * T, E, D, pdy, D, pWo, D, pdcv, E)) != NMZ_OK) return s;
    /* the heads; in place, the keys' and values' gradients go straight into dqkv's columns */
    g = attn_dims(a, B, T, Tp);
    if ((s = be->fill(be, (size_t)a->dqkv.size, 0.0f, pdqkv)) != NMZ_OK ||
        (!a->inplace && (s = be->fill(be, (size_t)a->dkv.size, 0.0f, pdkv)) != NMZ_OK) ||
        (s = be->attention_backward(be, &g, pqkv, pkv, pP, pdcv, pdP, pdqkv, pdkv)) != NMZ_OK)
        return s;
    /* the new positions' keys | values (cached ones get no gradient) */
    if (!a->inplace && (s = kv_rows(be, B, T, Tk, Tp, E, pdqkv, pdkv, 0)) != NMZ_OK) return s;
    /* input projection */
    if ((s = be->gemm(be, NMZ_MM_TRANS_A | NMZ_MM_ACCUMULATE, D, 3 * E, B * T, px, D, pdqkv, 3 * E, pdWqkv, 3 * E)) !=
            NMZ_OK ||
        (s = be->colsum_add(be, (size_t)(B * T), 3 * E, pdqkv, pdbqkv)) != NMZ_OK)
        return s;
    if (dx && (s = be->gemm(be, NMZ_MM_TRANS_B, B * T, D, 3 * E, pdqkv, 3 * E, pWqkv, 3 * E, pdx, D)) != NMZ_OK) return s;
    if (NMZ_TRACING(ctx)) {
        nmz_tensor *tp = a->tmp;
        if ((s = cols3(&a->dqkv, 0, E, &tp[3])) != NMZ_OK || (s = cols3(&a->dkv, 0, E, &tp[4])) != NMZ_OK ||
            (s = cols3(&a->dkv, E, E, &tp[5])) != NMZ_OK)
            return s;
        {
            nmz_trace_item it[7] = {{"dL/dy", dy},       {"dL/dcontext", &a->dcv}, {"dL/dscores", &a->dP},
                                    {"dL/dq", &tp[3]},   {"dL/dk", &tp[4]},        {"dL/dv", &tp[5]},
                                    {"dL/dx", dx}};
            nmz_trace_emit(ctx, NMZ_TRACE_BACKWARD, "attention", NULL, 0, NULL, dx ? 7 : 6, it);
        }
    }
    return NMZ_OK;
}

static int attn_param_count(const nmz_layer *l) {
    (void)l;
    return 4;
}

static nmz_param attn_param(nmz_layer *l, int i) {
    attn_layer *a = l->self;
    nmz_param p = {NULL, NULL, NULL};
    switch (i) {
    case 0: p.name = "W_qkv", p.value = &a->Wqkv, p.grad = &a->dWqkv; break;
    case 1: p.name = "b_qkv", p.value = &a->bqkv, p.grad = &a->dbqkv; break;
    case 2: p.name = "W_o", p.value = &a->Wo, p.grad = &a->dWo; break;
    case 3: p.name = "b_o", p.value = &a->bo, p.grad = &a->dbo; break;
    default: break;
    }
    return p;
}

/* heads, head size [, mode: written when it is not causal, so a causal layer's config is as before] */
static nmz_status attn_save(const nmz_layer *l, nmz_writer *w) {
    const attn_layer *a = l->self;
    nmz_write_u32(w, (uint32_t)a->heads); /* (a count of heads: an int) */
    nmz_write_size(w, a->hd_req);
    return nmz__write_attn_mode(w, a->mode);
}

static nmz_status attn_load(nmz_layer **out, nmz_reader *r) {
    uint32_t heads = 0;
    int64_t hd = 0;
    int mode = 0;
    nmz_read_u32(r, &heads);
    if (nmz_read_size(r, &hd) != NMZ_OK || nmz__read_attn_mode(r, &mode) != NMZ_OK) return r->err;
    if (heads == 0 || heads > INT_MAX) return nmz__fail(NMZ_ERR_FORMAT, "corrupt attention config");
    *out = nmz_layer_attention((int)heads, hd); /* (heads: checked just above) */
    if (*out) ((attn_layer *)(*out)->self)->mode = mode;
    return *out ? NMZ_OK : NMZ_ERR_NOMEM;
}

static void attn_describe(const nmz_layer *l, char *buf, size_t n) {
    const attn_layer *a = l->self;
    snprintf(buf, n, "attention %" PRId64 "->%" PRId64 " (%d heads x %" PRId64 ", %s)", a->D, a->D, a->heads, a->hd,
             nmz_attn_mode_name((nmz_attn_mode)a->mode));
}

static nmz_tensor *attn_state(nmz_layer *l) { return &((attn_layer *)l->self)->state; }

static void attn_destroy(nmz_layer *l) {
    attn_layer *a = l->self;
    nmz_tensor *all[] = {&a->Wqkv, &a->bqkv, &a->Wo, &a->bo, &a->dWqkv, &a->dbqkv, &a->dWo, &a->dbo, &a->qkv,
                         &a->kv,   &a->P,    &a->S,  &a->cv, &a->state, &a->dcv,   &a->dqkv,  &a->dkv, &a->dP};
    size_t i;
    if (!a) return;
    for (i = 0; i < sizeof all / sizeof all[0]; i++) nmz_tensor_free(all[i]);
    for (i = 0; i < 6; i++) nmz_tensor_free(&a->tmp[i]);
    free(a);
}

/* as attn_forward and attn_backward shape them (no carried state: training carries none); traced, the scores, the
 * queries', keys' and values' copies on the host (and their gradients'), and the events */
static void attn_memory(nmz_layer *l, int64_t rows, int64_t T, int training, nmz_memory_plan *p) {
    attn_layer *a = l->self;
    const nmz_backend *be = nmz__plan_backend(p);
    const int64_t B = rows, D = a->D, E = a->E, BT = plan_mul(B, T);
    const int H = a->heads, carry = nmz__plan_carry(p);
    const int traced = nmz__plan_traced(p), inplace = !carry && !traced, fast = inplace && be == &nmz__cpu_fast_backend;
    const size_t n3 = nmz__mul_sat((size_t)BT, (size_t)E);
    const size_t nP = nmz__mul_sat(nmz__mul_sat((size_t)BT, (size_t)H), (size_t)T);
    int64_t qkv[3], kv[3], P[4], cv[3];
    qkv[0] = kv[0] = cv[0] = P[0] = B;
    qkv[1] = kv[1] = cv[1] = P[2] = P[3] = T;
    qkv[2] = 3 * E;
    kv[2] = 2 * E;
    cv[2] = E;
    P[1] = H;
    nmz_plan_tensor(p, &a->qkv, 3, qkv);
    if (!inplace) nmz_plan_tensor(p, &a->kv, 3, kv);
    nmz_plan_tensor(p, &a->P, 4, P);
    nmz_plan_tensor(p, &a->cv, 3, cv);
    nmz__plan_attention(p, B, H, 1, T, E / H, training);
    if (fast) {
        int64_t d[3];
        d[0] = BT, d[1] = D, d[2] = 3 * E;
        nmz__plan_scratch(p, NMZ_SCRATCH_DENSE_FORWARD, d);
        d[1] = E, d[2] = D;
        nmz__plan_scratch(p, NMZ_SCRATCH_DENSE_FORWARD, d);
    } else {
        nmz_plan_gemm(p, 0, BT, 3 * E, D, D, 3 * E, 3 * E);
        nmz_plan_gemm(p, 0, BT, D, E, E, D, D);
    }
    if (traced) {
        nmz__plan_item it[10];
        int i;
        nmz_plan_tensor(p, &a->S, 4, P);
        nmz__plan_host(p, &a->qkv, nmz__mul_sat(3, n3)); /* q, k, v copied out of qkv and kv on the host */
        nmz__plan_host(p, &a->kv, nmz__mul_sat(2, n3));
        for (i = 0; i < 3; i++) nmz__plan_host(p, &a->tmp[i], n3);
        it[0] = nmz__plan_io(p, "x", NMZ__IO_X);
        it[1] = nmz__plan_param("W_qkv", &a->Wqkv);
        it[2] = nmz__plan_it("q", &a->tmp[0], n3);
        it[3] = nmz__plan_it("k", &a->tmp[1], n3);
        it[4] = nmz__plan_it("v", &a->tmp[2], n3);
        it[5] = nmz__plan_it("scores", &a->S, nP);
        it[6] = nmz__plan_it("weights", &a->P, nP);
        it[7] = nmz__plan_it("context", &a->cv, n3);
        it[8] = nmz__plan_param("W_o", &a->Wo);
        it[9] = nmz__plan_io(p, "y", NMZ__IO_Y);
        nmz__plan_event(p, NMZ_TRACE_FORWARD, "attention", "", 0, 10, it);
    }
    if (!training) return;
    nmz__plan_transient(p, &a->dcv, 3, cv, NMZ__WS_ATTN_DCV);
    if (!inplace) nmz__plan_transient(p, &a->dkv, 3, kv, NMZ__WS_ATTN_DKV);
    nmz__plan_transient(p, &a->dqkv, 3, qkv, NMZ__WS_ATTN_DQKV);
    if (!be->host_memory && be->workspace && !traced) /* the scores' gradients in the device backend's one buffer */
        nmz__plan_device_buffer(p, nP);
    else
        nmz_plan_tensor(p, &a->dP, 4, P);
    if (traced) {
        nmz__plan_item it[7];
        int i;
        nmz__plan_host(p, &a->dqkv, nmz__mul_sat(3, n3));
        nmz__plan_host(p, &a->dkv, nmz__mul_sat(2, n3));
        for (i = 3; i < 6; i++) nmz__plan_host(p, &a->tmp[i], n3);
        it[0] = nmz__plan_io(p, "dL/dy", NMZ__IO_DY);
        it[1] = nmz__plan_it("dL/dcontext", &a->dcv, n3);
        it[2] = nmz__plan_it("dL/dscores", &a->dP, nP);
        it[3] = nmz__plan_it("dL/dq", &a->tmp[3], n3);
        it[4] = nmz__plan_it("dL/dk", &a->tmp[4], n3);
        it[5] = nmz__plan_it("dL/dv", &a->tmp[5], n3);
        it[6] = nmz__plan_io(p, "dL/dx", NMZ__IO_DX);
        nmz__plan_event(p, NMZ_TRACE_BACKWARD, "attention", "", 0, nmz__plan_has_dx(p) ? 7 : 6, it);
    }
    nmz_plan_gemm(p, NMZ_MM_TRANS_A | NMZ_MM_ACCUMULATE, E, D, BT, E, D, D);
    nmz_plan_gemm(p, NMZ_MM_TRANS_B, BT, E, D, D, D, E);
    nmz_plan_gemm(p, NMZ_MM_TRANS_A | NMZ_MM_ACCUMULATE, D, 3 * E, BT, D, 3 * E, 3 * E);
    nmz_plan_gemm(p, NMZ_MM_TRANS_B, BT, D, 3 * E, 3 * E, 3 * E, D);
}

static int attn_buffers(nmz_layer *l, nmz_tensor **out, int max) {
    attn_layer *a = l->self;
    nmz_tensor *all[] = {&a->qkv, &a->kv, &a->P, &a->S, &a->cv, &a->state, &a->dcv, &a->dqkv, &a->dkv, &a->dP, &a->tmp[0], &a->tmp[1], &a->tmp[2], &a->tmp[3], &a->tmp[4], &a->tmp[5]};
    return nmz__list(out, max, (int)(sizeof all / sizeof all[0]), all);
}

const nmz_layer_ops nmz__attention_ops = {"attention",  attn_setup, attn_init,     attn_forward, attn_backward,
                                          attn_param_count, attn_param, attn_save, attn_load,    attn_describe,
                                          attn_destroy, attn_state, NMZ_LAYER_BACKEND, NULL, attn_buffers,
                                          attn_memory};

nmz_layer *nmz_layer_attention(int heads, int64_t head_dim) {
    attn_layer *a;
    nmz_layer *l;
    if (heads < 1 || head_dim < 0) {
        nmz__fail(NMZ_ERR_ARG, "attention needs 1 or more heads and a head size >= 0 (0 = features / heads)");
        return NULL;
    }
    a = calloc(1, sizeof *a);
    if (!a) {
        nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        return NULL;
    }
    a->heads = heads;
    a->hd_req = a->hd = head_dim;
    l = nmz_layer_alloc(&nmz__attention_ops, a);
    if (!l) free(a);
    return l;
}

/* a mode in a layer's config: nothing for causal (the configs written before there were modes), else a u32 */
nmz_status nmz__write_attn_mode(nmz_writer *w, int mode) { return mode ? nmz_write_u32(w, (uint32_t)mode) : w->err; }

nmz_status nmz__read_attn_mode(nmz_reader *r, int *mode) {
    uint32_t m = 0;
    *mode = NMZ_ATTN_CAUSAL;
    if (nmz__config_left(r) == 0) return r->err;
    if (nmz_read_u32(r, &m) != NMZ_OK) return r->err;
    if (m == NMZ_ATTN_CAUSAL || m >= NMZ_ATTN_MODES) return r->err = nmz__fail(NMZ_ERR_FORMAT, "corrupt attention mode %u", m);
    *mode = (int)m;
    return NMZ_OK;
}

const char *nmz_attn_mode_name(nmz_attn_mode m) {
    static const char *const names[NMZ_ATTN_MODES] = {"causal", "full", "prefix"};
    return (int)m >= 0 && m < NMZ_ATTN_MODES ? names[m] : "?";
}

nmz_status nmz_attn_mode_parse(const char *s, nmz_attn_mode *out) {
    int m;
    for (m = 0; s && m < NMZ_ATTN_MODES; m++)
        if (!strcmp(s, nmz_attn_mode_name((nmz_attn_mode)m))) {
            *out = (nmz_attn_mode)m;
            return NMZ_OK;
        }
    return nmz__fail(NMZ_ERR_ARG, "attn is causal, full or prefix, not '%s'", s ? s : "");
}

int nmz__attention_mode(const nmz_layer *l) { return ((const attn_layer *)l->self)->mode; }

void nmz__attention_set_mode(nmz_layer *l, int mode) { ((attn_layer *)l->self)->mode = mode; }

void nmz__attention_dims(const nmz_layer *l, int *heads, int64_t *head_dim, int64_t *head_dim_req) {
    const attn_layer *a = l->self;
    if (heads) *heads = a->heads;
    if (head_dim) *head_dim = a->hd;
    if (head_dim_req) *head_dim_req = a->hd_req;
}
