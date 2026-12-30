/* conv2d.c — 2-D convolution (strictly: cross-correlation, as in every DL
 * library), naive loops, zero padding.
 *
 * Per sample: x [C, H, W] → z [F, OH, OW], weights W [F, C, KH, KW], bias b [F]
 *   OH = (H + 2·pad − KH) / stride + 1         (integer division)
 *
 *   forward:   z[f,oy,ox] = b[f] + Σ_{c,ky,kx} x[c, oy·s+ky−p, ox·s+kx−p] · W[f,c,ky,kx]
 *   backward:  δ = ∂L/∂z (given)
 *              ∂L/∂W[f,c,ky,kx] += Σ_{oy,ox} δ[f,oy,ox] · x[c, oy·s+ky−p, ox·s+kx−p]
 *              ∂L/∂b[f]         += Σ_{oy,ox} δ[f,oy,ox]
 *              ∂L/∂x[c,iy,ix]    = Σ over every (f,oy,ox,ky,kx) that read x[c,iy,ix]: δ·W
 * Positions that fall into the zero padding contribute nothing. */
#include "internal.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct conv_layer {
    nmz_conv_algo algo;
    int64_t filters, kh, kw, stride, pad;
    int same; /* pad was requested as "same" */
    nmz_init init, resolved;
    int64_t C, H, W, OH, OW;
    nmz_tensor Wt, b, dW, db;
    /* the reference kernel's work buffers, made when a pass first runs on a path that takes them (work_ready):
     * acc the dW accumulator (one batch, doubles: two floats each, as many as W), col the im2col of one sample
     * [C·KH·KW, OH·OW], dcol its gradient */
    nmz_tensor wacc, wcol, wdcol;
    nmz_tensor gcol, gz, gdcol; /* generic path: [K, B·P], [F, B·P], [K, B·P] */
} conv_layer;

typedef char conv_double_floats[sizeof(double) % sizeof(float) == 0 ? 1 : -1]; /* (acc: doubles in floats) */
#define DOUBLE_FLOATS ((int64_t)(sizeof(double) / sizeof(float)))

enum { WORK_ACC = 1, WORK_COL = 2, WORK_DCOL = 4 };

/* the work buffers the fused op of a pass (backward: with dx or not) takes on be (2.3.0): the reference loops' im2col
 * path the columns (and backward the sums and, with dx, the columns' gradient), their naive loops backward the sums;
 * the fast kernels' im2col path none (their own pool), their naive loops the reference's; a device none (they are
 * host memory); another host backend all that neuromz_backend.h gives the op. None for the generic ops. */
static unsigned work_needs(const nmz_backend *be, int naive, int backward, int dx) {
    if (!be || !(backward ? NMZ_FUSED(be, conv_backward) : NMZ_FUSED(be, conv_forward)) || !be->host_memory) return 0;
    if (be == &nmz__cpu_backend || be == &nmz__cpu_fast_backend) {
        if (naive) return backward ? WORK_ACC : 0;
        if (be == &nmz__cpu_fast_backend) return 0;
        return backward ? WORK_ACC | WORK_COL | (dx ? WORK_DCOL : 0) : WORK_COL;
    }
    return backward ? WORK_ACC | WORK_COL | WORK_DCOL : WORK_COL;
}

/* the work buffers' shapes: acc [F·C·kh·kw doubles], col and dcol [C·kh·kw, OH·OW] */
static void work_shapes(const conv_layer *c, int64_t *acc, int64_t *cols) {
    *acc = c->Wt.size * DOUBLE_FLOATS; /* (W's floats fit: so do its doubles' floats, half of an int64_t's) */
    cols[0] = c->C * c->kh * c->kw;
    cols[1] = c->OH * c->OW;
}

/* the work buffers `need` takes, made (counted in the library's memory, refused past its limit); the others the
 * passes on be take neither forward nor backward given back */
static nmz_status work_ready(conv_layer *c, const nmz_backend *be, unsigned need) {
    const int naive = c->algo == NMZ_CONV_NAIVE;
    const unsigned keep = need | work_needs(be, naive, 0, 0) | work_needs(be, naive, 1, 1);
    nmz_tensor *t[3];
    int64_t acc, cols[2];
    int i;
    t[0] = &c->wacc, t[1] = &c->wcol, t[2] = &c->wdcol;
    work_shapes(c, &acc, cols);
    for (i = 0; i < 3; i++) {
        const unsigned bit = 1u << i;
        nmz_status s;
        if (!(keep & bit)) {
            if (t[i]->data) nmz_tensor_free(t[i]);
            continue;
        }
        if (!(need & bit) || t[i]->data) continue;
        s = i ? nmz_tensor_reshape(t[i], 2, cols) : nmz_tensor_reshape(t[i], 1, &acc);
        if (s != NMZ_OK)
            return nmz__fail(s, "out of memory for conv2d's work buffers (%s: %s)", i == 0 ? "the weights' sums"
                                                                                : i == 1 ? "a sample's columns"
                                                                                         : "their gradient",
                             nmz_last_error());
    }
    return NMZ_OK;
}

static double *work_acc(conv_layer *c) { return c->wacc.data ? (double *)(void *)c->wacc.data : NULL; }

/* a product of sizes in a memory plan: saturating, so that a plan past int64_t asks for more than any memory */
static int64_t plan_mul(int64_t a, int64_t b) {
    int64_t v = nmz__mul64(a, b);
    return v < 0 ? INT64_MAX : v;
}

static nmz_status conv_setup(nmz_layer *l, int in_rank, const int64_t *in_shape, int *out_rank,
                             int64_t *out_shape) {
    conv_layer *c = l->self;
    int64_t ws[4], pad2, ph, pw;
    nmz_status s;
    if (in_rank != 3)
        return nmz__fail(NMZ_ERR_SHAPE, "conv2d needs [channels, height, width] input (got rank %d); "
                                        "create the net with an input shape like 1x28x28", in_rank);
    c->C = in_shape[0];
    c->H = in_shape[1];
    c->W = in_shape[2];
    if (c->same) {
        if (c->stride != 1 || c->kh % 2 == 0 || c->kw % 2 == 0)
            return nmz__fail(NMZ_ERR_ARG, "pad=same needs stride 1 and an odd kernel size");
        c->pad = c->kh / 2;
        if (c->kw / 2 != c->pad) return nmz__fail(NMZ_ERR_ARG, "pad=same needs a square kernel");
    }
    pad2 = nmz__mul64(2, c->pad); /* (a pad from a file may be any size: the padded input must fit int64_t) */
    ph = pad2 < 0 ? -1 : nmz__add64(c->H, pad2);
    pw = pad2 < 0 ? -1 : nmz__add64(c->W, pad2);
    if (ph < 0 || pw < 0)
        return nmz__fail(NMZ_ERR_ARG, "conv2d: the input %" PRId64 "x%" PRId64 " padded by %" PRId64 " is too large",
                         c->H, c->W, c->pad);
    if (ph < c->kh || pw < c->kw)
        return nmz__fail(NMZ_ERR_SHAPE,
                         "conv2d kernel %" PRId64 "x%" PRId64 " is larger than the padded input %" PRId64 "x%" PRId64,
                         c->kh, c->kw, ph, pw);
    c->OH = (ph - c->kh) / c->stride + 1;
    c->OW = (pw - c->kw) / c->stride + 1;
    if (nmz__mul64(c->OH, c->OW) < 0) /* (the positions of a map: their product is computed everywhere) */
        return nmz__fail(NMZ_ERR_ARG, "conv2d: an output map of %" PRId64 "x%" PRId64 " is too large", c->OH, c->OW);
    ws[0] = c->filters;
    ws[1] = c->C;
    ws[2] = c->kh;
    ws[3] = c->kw;
    if ((s = nmz_tensor_init(&c->Wt, 4, ws)) != NMZ_OK) return s;
    if ((s = nmz__tensor_shape_only(&c->dW, 4, ws)) != NMZ_OK) return s;
    if ((s = nmz_tensor_init(&c->b, 1, &c->filters)) != NMZ_OK) return s;
    if ((s = nmz__tensor_shape_only(&c->db, 1, &c->filters)) != NMZ_OK) return s;
    nmz_tensor_free(&c->wacc); /* (a new shape: made again as a pass needs them) */
    nmz_tensor_free(&c->wcol);
    nmz_tensor_free(&c->wdcol);
    *out_rank = 3;
    out_shape[0] = c->filters;
    out_shape[1] = c->OH;
    out_shape[2] = c->OW;
    return NMZ_OK;
}

/* He unless a tanh/sigmoid activation follows (then Glorot). */
static nmz_status conv_init(nmz_layer *l, nmz_rng *rng, const nmz_layer *next) {
    conv_layer *c = l->self;
    nmz_init init = c->init;
    double fan_in = (double)c->C * (double)c->kh * (double)c->kw,
           fan_out = (double)c->filters * (double)c->kh * (double)c->kw, limit;
    int64_t i;
    if (init == NMZ_INIT_AUTO) {
        int k = next ? nmz_layer_activation_kind(next) : -1;
        init = (k == NMZ_ACT_TANH || k == NMZ_ACT_SIGMOID) ? NMZ_INIT_XAVIER : NMZ_INIT_HE;
    }
    c->resolved = init;
    limit = init == NMZ_INIT_HE ? sqrt(6.0 / fan_in) : sqrt(6.0 / (fan_in + fan_out));
    {
        float *w = nmz__hw(&c->Wt);
        for (i = 0; i < c->Wt.size; i++) w[i] = (float)((2.0 * nmz_rng_uniform(rng) - 1.0) * limit);
    }
    nmz_tensor_zero(&c->b);
    return NMZ_OK;
}

static void emit(const nmz_ctx *ctx, conv_layer *c, nmz_trace_phase ph, int n, const nmz_trace_item *it) {
    nmz_trace_scalar sc[2];
    sc[0].name = "stride";
    sc[0].value = (double)c->stride;
    sc[1].name = "pad";
    sc[1].value = (double)c->pad;
    nmz_trace_emit(ctx, ph, "conv2d", "", 2, sc, n, it);
}

/* ------------------------------------------------------------- im2col
 * The same math as the loops below, rearranged: every receptive field is
 * copied into one column of `col` ([C·KH·KW rows, OH·OW columns]), so the
 * convolution becomes a matrix product z[f,:] = b[f] + W[f,:]·col whose
 * inner loop runs over contiguous memory. Backward: dW += dz·colᵀ,
 * dcol = Wᵀ·dz, then dcol is scattered back ("col2im") into dx.
 *
 * These are the CPU kernels (the reference loops, one sample at a time). A
 * backend without them gets the generic path further down: one im2col for
 * the whole batch and one matrix product per pass. */

/* With OpenMP the work of one sample is shared among
 * threads, never the sum behind one number: every element is still computed
 * by one thread, in the order of the loops of one thread. `big` decides
 * whether a loop is worth the threads (as in matmul.c). */
#define CONV_PAR_MIN 4e4

static void im2col(const nmz_conv_shape *c, const float *xs, float *col) {
    const int64_t K = c->C * c->kh * c->kw;
    const size_t P = (size_t)c->OH * (size_t)c->OW;
    int64_t k;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nmz_threads()) if ((double)K * (double)P > CONV_PAR_MIN)
#endif
    for (k = 0; k < K; k++) { /* row k = (channel, ky, kx) */
        const int64_t ch = k / (c->kh * c->kw), ky = (k / c->kw) % c->kh, kx = k % c->kw;
        float *row = col + (size_t)k * P;
        const float *xc = xs + (size_t)ch * (size_t)c->H * (size_t)c->W;
        int64_t oy, ox;
        for (oy = 0; oy < c->OH; oy++) {
            int64_t iy = oy * c->stride + ky - c->pad;
            for (ox = 0; ox < c->OW; ox++) {
                int64_t ix = ox * c->stride + kx - c->pad;
                row[oy * c->OW + ox] = (iy < 0 || iy >= c->H || ix < 0 || ix >= c->W) ? 0.0f : xc[iy * c->W + ix];
            }
        }
    }
}

static void col2im_add(const nmz_conv_shape *c, const float *dcol, float *dxs) {
    const size_t P = (size_t)c->OH * (size_t)c->OW;
    int64_t ch;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nmz_threads()) \
    if (c->C > 1 && (double)c->C * (double)c->kh * (double)c->kw * (double)P > CONV_PAR_MIN)
#endif
    for (ch = 0; ch < c->C; ch++) { /* a channel's pixels get only its own rows of dcol */
        size_t k = (size_t)ch * (size_t)c->kh * (size_t)c->kw;
        float *dxc = dxs + (size_t)ch * (size_t)c->H * (size_t)c->W;
        int64_t ky, kx, oy, ox;
        for (ky = 0; ky < c->kh; ky++)
            for (kx = 0; kx < c->kw; kx++, k++) {
                const float *row = dcol + k * P;
                for (oy = 0; oy < c->OH; oy++) {
                    int64_t iy = oy * c->stride + ky - c->pad;
                    if (iy < 0 || iy >= c->H) continue;
                    for (ox = 0; ox < c->OW; ox++) {
                        int64_t ix = ox * c->stride + kx - c->pad;
                        if (ix >= 0 && ix < c->W) dxc[iy * c->W + ix] += row[oy * c->OW + ox];
                    }
                }
            }
    }
}

static void forward_im2col(const nmz_conv_shape *c, const float *x, const float *Wt, const float *bias, float *y,
                           float *col) {
    int64_t B = c->B, bi, f;
    const size_t K = (size_t)c->C * (size_t)c->kh * (size_t)c->kw, P = (size_t)c->OH * (size_t)c->OW;
    const size_t in_sample = (size_t)c->C * (size_t)c->H * (size_t)c->W;
    for (bi = 0; bi < B; bi++) {
        im2col(c, x + (size_t)bi * in_sample, col);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nmz_threads()) \
    if (c->F > 1 && (double)c->F * (double)K * (double)P > CONV_PAR_MIN)
#endif
        for (f = 0; f < c->F; f++) {
            const float *wf = Wt + (size_t)f * K;
            float *yf = y + ((size_t)bi * (size_t)c->F + (size_t)f) * P;
            size_t k, p;
            for (p = 0; p < P; p++) yf[p] = bias[f];
            for (k = 0; k < K; k++) {
                const float w = wf[k], *ck = col + k * P;
                for (p = 0; p < P; p++) yf[p] += w * ck[p];
            }
        }
    }
}

static void backward_im2col(const nmz_conv_shape *c, const float *x, const float *Wt, const float *dy, float *db,
                            float *dx, double *acc, float *col, float *dcol) {
    int64_t B = c->B, bi, f, kk;
    const size_t K = (size_t)c->C * (size_t)c->kh * (size_t)c->kw, P = (size_t)c->OH * (size_t)c->OW;
    const size_t in_sample = (size_t)c->C * (size_t)c->H * (size_t)c->W;
    for (bi = 0; bi < B; bi++) {
        const float *gs = dy + (size_t)bi * (size_t)c->F * P;
        im2col(c, x + (size_t)bi * in_sample, col);
        /* db and dW: filter f belongs to one thread */
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nmz_threads()) \
    if (c->F > 1 && (double)c->F * (double)K * (double)P > CONV_PAR_MIN)
#endif
        for (f = 0; f < c->F; f++) {
            const float *gf = gs + (size_t)f * P;
            double bsum = 0.0;
            size_t k, p;
            for (p = 0; p < P; p++) bsum += gf[p];
            db[f] += (float)bsum;
            for (k = 0; k < K; k++) {
                const float *ck = col + k * P;
                float part[8] = {0, 0, 0, 0, 0, 0, 0, 0}, s;
                int j;
                /* 8 independent partial sums: a dot product the compiler can vectorise
                 * without reordering a single running sum */
                for (p = 0; p + 8 <= P; p += 8)
                    for (j = 0; j < 8; j++) part[j] += gf[p + (size_t)j] * ck[p + (size_t)j];
                s = ((part[0] + part[1]) + (part[2] + part[3])) + ((part[4] + part[5]) + (part[6] + part[7]));
                for (; p < P; p++) s += gf[p] * ck[p];
                acc[(size_t)f * K + k] += s; /* per-sample sums are short; the batch total is double */
            }
        }
        if (!dx) continue;
        /* dcol = Wᵀ·dz: row k belongs to one thread, each element sums the filters in order from 0 */
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nmz_threads()) \
    if ((double)c->F * (double)K * (double)P > CONV_PAR_MIN)
#endif
        for (kk = 0; kk < (int64_t)K; kk++) {
            float *dk = dcol + (size_t)kk * P;
            size_t p;
            int64_t g;
            for (p = 0; p < P; p++) dk[p] = 0.0f;
            for (g = 0; g < c->F; g++) {
                const float w = Wt[(size_t)g * K + (size_t)kk], *gf = gs + (size_t)g * P;
                for (p = 0; p < P; p++) dk[p] += w * gf[p];
            }
        }
        col2im_add(c, dcol, dx + (size_t)bi * in_sample);
    }
}

nmz_status nmz__cpu_conv_forward(const nmz_backend *be, const nmz_conv_shape *c, int naive, const float *x,
                                 const float *Wt, const float *bias, float *y, float *col) {
    int64_t B = c->B, bi, f, oy, ox, ch, ky, kx;
    const size_t in_plane = (size_t)c->H * (size_t)c->W, in_sample = in_plane * (size_t)c->C;
    const size_t out_plane = (size_t)c->OH * (size_t)c->OW, out_sample = out_plane * (size_t)c->F;
    const size_t k_plane = (size_t)c->kh * (size_t)c->kw, k_filter = k_plane * (size_t)c->C;
    (void)be;
    if (!naive) {
        forward_im2col(c, x, Wt, bias, y, col);
        return NMZ_OK;
    }
    for (bi = 0; bi < B; bi++) {
        const float *xs = x + (size_t)bi * in_sample;
        float *ys = y + (size_t)bi * out_sample;
        for (f = 0; f < c->F; f++) {
            const float *wf = Wt + (size_t)f * k_filter;
            for (oy = 0; oy < c->OH; oy++)
                for (ox = 0; ox < c->OW; ox++) {
                    double acc = bias[f];
                    int64_t y0 = oy * c->stride - c->pad, x0 = ox * c->stride - c->pad;
                    for (ch = 0; ch < c->C; ch++) {
                        const float *xc = xs + (size_t)ch * in_plane, *wc = wf + (size_t)ch * k_plane;
                        for (ky = 0; ky < c->kh; ky++) {
                            int64_t iy = y0 + ky;
                            if (iy < 0 || iy >= c->H) continue;
                            for (kx = 0; kx < c->kw; kx++) {
                                int64_t ix = x0 + kx;
                                if (ix < 0 || ix >= c->W) continue;
                                acc += (double)xc[iy * c->W + ix] * wc[ky * c->kw + kx];
                            }
                        }
                    }
                    ys[(size_t)f * out_plane + (size_t)(oy * c->OW + ox)] = (float)acc;
                }
        }
    }
    return NMZ_OK;
}

nmz_status nmz__cpu_conv_backward(const nmz_backend *be, const nmz_conv_shape *c, int naive, const float *x,
                                  const float *Wt, const float *dy, float *dW, float *db, float *dx, double *acc,
                                  float *col, float *dcol) {
    int64_t B = c->B, bi, f, oy, ox, ch, ky, kx;
    const size_t in_plane = (size_t)c->H * (size_t)c->W, in_sample = in_plane * (size_t)c->C;
    const size_t out_plane = (size_t)c->OH * (size_t)c->OW, out_sample = out_plane * (size_t)c->F;
    const size_t k_plane = (size_t)c->kh * (size_t)c->kw, k_filter = k_plane * (size_t)c->C,
                 wsize = k_filter * (size_t)c->F;
    size_t i;
    (void)be;
    memset(acc, 0, wsize * sizeof *acc);
    if (dx) memset(dx, 0, in_sample * (size_t)B * sizeof(float));
    if (!naive) {
        backward_im2col(c, x, Wt, dy, db, dx, acc, col, dcol);
        B = 0; /* skip the naive loop below */
    }
    for (bi = 0; bi < B; bi++) {
        const float *xs = x + (size_t)bi * in_sample;
        const float *gs = dy + (size_t)bi * out_sample;
        float *dxs = dx ? dx + (size_t)bi * in_sample : NULL;
        for (f = 0; f < c->F; f++) {
            const float *wf = Wt + (size_t)f * k_filter;
            double *af = acc + (size_t)f * k_filter, bsum = 0.0;
            for (oy = 0; oy < c->OH; oy++)
                for (ox = 0; ox < c->OW; ox++) {
                    double g = gs[(size_t)f * out_plane + (size_t)(oy * c->OW + ox)];
                    int64_t y0 = oy * c->stride - c->pad, x0 = ox * c->stride - c->pad;
                    bsum += g;
                    if (g == 0.0) continue; /* e.g. behind a relu or a pool loser */
                    for (ch = 0; ch < c->C; ch++) {
                        const float *xc = xs + (size_t)ch * in_plane, *wc = wf + (size_t)ch * k_plane;
                        double *ac = af + (size_t)ch * k_plane;
                        float *dxc = dxs ? dxs + (size_t)ch * in_plane : NULL;
                        for (ky = 0; ky < c->kh; ky++) {
                            int64_t iy = y0 + ky;
                            if (iy < 0 || iy >= c->H) continue;
                            for (kx = 0; kx < c->kw; kx++) {
                                int64_t ix = x0 + kx;
                                if (ix < 0 || ix >= c->W) continue;
                                ac[ky * c->kw + kx] += g * xc[iy * c->W + ix];
                                if (dxc) dxc[iy * c->W + ix] += (float)(g * wc[ky * c->kw + kx]);
                            }
                        }
                    }
                }
            db[f] += (float)bsum;
        }
    }
    for (i = 0; i < wsize; i++) dW[i] += (float)acc[i];
    return NMZ_OK;
}

static nmz_conv_shape conv_shape(const conv_layer *c, int64_t B) {
    nmz_conv_shape s;
    s.B = B;
    s.C = c->C;
    s.H = c->H;
    s.W = c->W;
    s.F = c->filters;
    s.kh = c->kh;
    s.kw = c->kw;
    s.stride = c->stride;
    s.pad = c->pad;
    s.OH = c->OH;
    s.OW = c->OW;
    return s;
}

/* generic: col [K, B·P] = im2col(x); z [F, B·P] = W·col; y = z as [B, F, P] + b */
static nmz_status conv_forward(nmz_layer *l, const nmz_tensor *x, nmz_tensor *y, const nmz_ctx *ctx) {
    conv_layer *c = l->self;
    const nmz_backend *be = ctx->backend;
    nmz_conv_shape sh = conv_shape(c, x->shape[0]);
    const float *px = nmz__r(be, x), *pW = nmz__r(be, &c->Wt), *pb = nmz__r(be, &c->b);
    float *py = nmz__w(be, y);
    nmz_status s;
    if (!px || !pW || !pb || !py) return nmz__op_failed();
    if ((s = work_ready(c, be, work_needs(be, c->algo == NMZ_CONV_NAIVE, 0, 0))) != NMZ_OK) return s;
    /* a device may decline (the CUDA backend without cuDNN as its driver): the generic ops then */
    s = NMZ_FUSED(be, conv_forward) ? be->conv_forward(be, &sh, c->algo == NMZ_CONV_NAIVE, px, pW, pb, py, c->wcol.data)
                                    : NMZ_ERR_UNSUPPORTED;
    if (s == NMZ_ERR_UNSUPPORTED) {
        int64_t K = c->C * c->kh * c->kw, N = sh.B * c->OH * c->OW, cs[2], zs[2]; /* (y [B, F, OH, OW] fits) */
        float *pcol, *pz;
        cs[0] = K;
        cs[1] = N;
        zs[0] = c->filters;
        zs[1] = N;
        if ((s = nmz_tensor_reshape(&c->gcol, 2, cs)) != NMZ_OK || (s = nmz_tensor_reshape(&c->gz, 2, zs)) != NMZ_OK)
            return s;
        pcol = nmz__w(be, &c->gcol);
        pz = nmz__w(be, &c->gz);
        if (!pcol || !pz) return nmz__op_failed();
        if ((s = be->im2col(be, &sh, px, pcol)) == NMZ_OK &&
            (s = be->gemm(be, 0, c->filters, N, K, pW, K, pcol, N, pz, N)) == NMZ_OK &&
            (s = be->transpose3(be, c->filters, sh.B, c->OH * c->OW, pz, py)) == NMZ_OK)
            s = be->add_bias3(be, sh.B, c->filters, c->OH * c->OW, py, pb);
    }
    if (s != NMZ_OK) return s;
    if (NMZ_TRACING(ctx)) {
        nmz_trace_item it[4] = {{"x", x}, {"W", &c->Wt}, {"b", &c->b}, {"z", y}};
        emit(ctx, c, NMZ_TRACE_FORWARD, 4, it);
    }
    return NMZ_OK;
}

/* generic: dz [F, B·P] = dy as [F, B, P]; db += row sums; dW += dz·colᵀ;
 * dcol = Wᵀ·dz; dx = col2im(dcol) */
static nmz_status conv_backward(nmz_layer *l, const nmz_tensor *x, const nmz_tensor *y, const nmz_tensor *dy,
                                nmz_tensor *dx, const nmz_ctx *ctx) {
    conv_layer *c = l->self;
    const nmz_backend *be = ctx->backend;
    nmz_conv_shape sh = conv_shape(c, x->shape[0]);
    const float *px = nmz__r(be, x), *pW = nmz__r(be, &c->Wt), *pdy = nmz__r(be, dy);
    float *pdW = nmz__u(be, &c->dW), *pdb = nmz__u(be, &c->db), *pdx = dx ? nmz__w(be, dx) : NULL;
    nmz_status s;
    (void)y;
    if (!px || !pW || !pdy || !pdW || !pdb || (dx && !pdx)) return nmz__op_failed();
    if ((s = work_ready(c, be, work_needs(be, c->algo == NMZ_CONV_NAIVE, 1, dx != NULL))) != NMZ_OK) return s;
    s = NMZ_FUSED(be, conv_backward) ? be->conv_backward(be, &sh, c->algo == NMZ_CONV_NAIVE, px, pW, pdy, pdW, pdb, pdx,
                                                         work_acc(c), c->wcol.data, c->wdcol.data)
                                     : NMZ_ERR_UNSUPPORTED;
    if (s == NMZ_ERR_UNSUPPORTED) {
        int64_t K = c->C * c->kh * c->kw, P = c->OH * c->OW, N = sh.B * P, cs[2], zs[2];
        float *pcol, *pz, *pdc = NULL;
        cs[0] = K;
        cs[1] = N;
        zs[0] = c->filters;
        zs[1] = N;
        if ((s = nmz_tensor_reshape(&c->gcol, 2, cs)) != NMZ_OK || (s = nmz_tensor_reshape(&c->gz, 2, zs)) != NMZ_OK ||
            (dx && (s = nmz_tensor_reshape(&c->gdcol, 2, cs)) != NMZ_OK))
            return s;
        pcol = nmz__w(be, &c->gcol);
        pz = nmz__w(be, &c->gz);
        if (dx) pdc = nmz__w(be, &c->gdcol);
        if (!pcol || !pz || (dx && !pdc)) return nmz__op_failed();
        s = be->im2col(be, &sh, px, pcol);
        if (s == NMZ_OK) s = be->transpose3(be, sh.B, c->filters, P, pdy, pz);
        if (s == NMZ_OK) s = be->rowsum_add(be, c->filters, (size_t)N, pz, pdb);
        if (s == NMZ_OK) s = be->gemm(be, NMZ_MM_TRANS_B | NMZ_MM_ACCUMULATE, c->filters, K, N, pz, N, pcol, N, pdW, K);
        if (s == NMZ_OK && dx) s = be->gemm(be, NMZ_MM_TRANS_A, K, N, c->filters, pW, K, pz, N, pdc, N);
        if (s == NMZ_OK && dx) s = be->col2im(be, &sh, pdc, pdx);
    }
    if (s != NMZ_OK) return s;
    if (NMZ_TRACING(ctx)) {
        nmz_trace_item it[6] = {{"dL/dz", dy}, {"x", x}, {"W", &c->Wt}, {"dL/dW", &c->dW}, {"dL/db", &c->db},
                                {"dL/dx", dx}};
        emit(ctx, c, NMZ_TRACE_BACKWARD, dx ? 6 : 5, it);
    }
    return NMZ_OK;
}

static int conv_param_count(const nmz_layer *l) {
    (void)l;
    return 2;
}

static nmz_param conv_param(nmz_layer *l, int i) {
    conv_layer *c = l->self;
    nmz_param p = {NULL, NULL, NULL};
    if (i == 0) {
        p.name = "W";
        p.value = &c->Wt;
        p.grad = &c->dW;
    } else if (i == 1) {
        p.name = "b";
        p.value = &c->b;
        p.grad = &c->db;
    }
    return p;
}

static nmz_status conv_save(const nmz_layer *l, nmz_writer *w) {
    const conv_layer *c = l->self;
    nmz_write_size(w, c->filters);
    nmz_write_size(w, c->kh);
    nmz_write_size(w, c->kw);
    nmz_write_size(w, c->stride);
    nmz_write_size(w, c->pad); /* (never NMZ_PAD_SAME: the flag below says it) */
    nmz_write_u32(w, (uint32_t)c->same);
    nmz_write_u32(w, (uint32_t)c->init);
    return nmz_write_u32(w, (uint32_t)c->resolved);
}

static nmz_status conv_load(nmz_layer **out, nmz_reader *r) {
    int64_t v[5];
    uint32_t e[3];
    int i;
    for (i = 0; i < 5; i++) nmz_read_size(r, &v[i]);
    for (i = 0; i < 3; i++) nmz_read_u32(r, &e[i]);
    if (r->err) return r->err;
    if (v[0] == 0 || v[1] == 0 || v[2] == 0 || v[3] == 0 || e[0] > 1 || e[1] >= NMZ_INIT_COUNT ||
        e[2] >= NMZ_INIT_COUNT)
        return nmz__fail(NMZ_ERR_FORMAT, "corrupt conv2d layer config");
    *out = nmz_layer_conv2d(v[0], v[1], v[2], v[3], e[0] ? NMZ_PAD_SAME : v[4], (nmz_init)e[1]);
    if (!*out) return NMZ_ERR_NOMEM;
    ((conv_layer *)(*out)->self)->resolved = (nmz_init)e[2];
    return NMZ_OK;
}

static void conv_describe(const nmz_layer *l, char *buf, size_t n) {
    const conv_layer *c = l->self;
    snprintf(buf, n,
             "conv2d %" PRId64 "x%" PRId64 "x%" PRId64 "->%" PRId64 "x%" PRId64 "x%" PRId64 " (%" PRId64
             " filters %" PRId64 "x%" PRId64 ", stride %" PRId64 ", pad %" PRId64 ", %s init)",
             c->C, c->H, c->W, c->filters, c->OH, c->OW, c->filters, c->kh, c->kw, c->stride, c->pad,
             nmz_init_name(c->resolved));
}

static void conv_destroy(nmz_layer *l) {
    conv_layer *c = l->self;
    if (!c) return;
    nmz_tensor_free(&c->Wt);
    nmz_tensor_free(&c->b);
    nmz_tensor_free(&c->dW);
    nmz_tensor_free(&c->db);
    nmz_tensor_free(&c->wacc);
    nmz_tensor_free(&c->wcol);
    nmz_tensor_free(&c->wdcol);
    nmz_tensor_free(&c->gcol);
    nmz_tensor_free(&c->gz);
    nmz_tensor_free(&c->gdcol);
    free(c);
}

static int conv_buffers(nmz_layer *l, nmz_tensor **out, int max) {
    conv_layer *c = l->self;
    nmz_tensor *all[] = {&c->gcol, &c->gz, &c->gdcol, &c->wacc, &c->wcol, &c->wdcol};
    return nmz__list(out, max, (int)(sizeof all / sizeof all[0]), all);
}

/* the fused ops' work space, or the generic ops' columns and products */
static void conv_memory(nmz_layer *l, int64_t rows, int64_t T, int training, nmz_memory_plan *p) {
    conv_layer *c = l->self;
    const nmz_backend *be = nmz__plan_backend(p);
    nmz_conv_shape sh = conv_shape(c, rows);
    int64_t K = c->C * c->kh * c->kw, N = plan_mul(rows, c->OH * c->OW), cs[2], zs[2], a[13];
    int pass;
    (void)T;
    a[0] = sh.B, a[1] = sh.C, a[2] = sh.H, a[3] = sh.W, a[4] = sh.F, a[5] = sh.kh, a[6] = sh.kw, a[7] = sh.stride;
    a[8] = sh.pad, a[9] = sh.OH, a[10] = sh.OW, a[11] = c->algo == NMZ_CONV_NAIVE, a[12] = 1;
    cs[0] = K;
    cs[1] = N;
    zs[0] = c->filters;
    zs[1] = N;
    for (pass = 0; pass < (training ? 2 : 1); pass++) { /* the forward, then the backward */
        const unsigned work = work_needs(be, a[11] != 0, pass, nmz__plan_has_dx(p));
        if (work) { /* the reference kernel's buffers, kept by the layer */
            int64_t acc, ws[2];
            work_shapes(c, &acc, ws);
            if (work & WORK_ACC) nmz_plan_tensor(p, &c->wacc, 1, &acc);
            if (work & WORK_COL) nmz_plan_tensor(p, &c->wcol, 2, ws);
            if (work & WORK_DCOL) nmz_plan_tensor(p, &c->wdcol, 2, ws);
        }
        if ((pass ? NMZ_FUSED(be, conv_backward) : NMZ_FUSED(be, conv_forward)) &&
            nmz__plan_scratch(p, pass ? NMZ_SCRATCH_CONV_BACKWARD : NMZ_SCRATCH_CONV_FORWARD, a))
            continue; /* (a backend may decline it: the generic ops then) */
        nmz_plan_tensor(p, &c->gcol, 2, cs);
        nmz_plan_tensor(p, &c->gz, 2, zs);
        if (!pass) {
            nmz_plan_gemm(p, 0, c->filters, N, K, K, N, N);
        } else {
            nmz_plan_tensor(p, &c->gdcol, 2, cs);
            nmz_plan_gemm(p, NMZ_MM_TRANS_B | NMZ_MM_ACCUMULATE, c->filters, K, N, N, N, K);
            nmz_plan_gemm(p, NMZ_MM_TRANS_A, K, N, c->filters, K, N, N);
        }
    }
    if (nmz__plan_traced(p)) {
        nmz__plan_item it[6];
        it[0] = nmz__plan_io(p, "x", NMZ__IO_X);
        it[1] = nmz__plan_param("W", &c->Wt);
        it[2] = nmz__plan_param("b", &c->b);
        it[3] = nmz__plan_io(p, "z", NMZ__IO_Y);
        nmz__plan_event(p, NMZ_TRACE_FORWARD, "conv2d", "", 0, 4, it);
        if (!training) return;
        it[0] = nmz__plan_io(p, "dL/dz", NMZ__IO_DY);
        it[1] = nmz__plan_io(p, "x", NMZ__IO_X);
        it[2] = nmz__plan_param("W", &c->Wt);
        it[3] = nmz__plan_it("dL/dW", &c->dW, (size_t)c->Wt.size);
        it[4] = nmz__plan_it("dL/db", &c->db, (size_t)c->b.size);
        it[5] = nmz__plan_io(p, "dL/dx", NMZ__IO_DX);
        nmz__plan_event(p, NMZ_TRACE_BACKWARD, "conv2d", "", 0, nmz__plan_has_dx(p) ? 6 : 5, it);
    }
}

const nmz_layer_ops nmz__conv2d_ops = {"conv2d",        conv_setup,   conv_init,     conv_forward,
                                       conv_backward,   conv_param_count, conv_param, conv_save,
                                       conv_load,       conv_describe, conv_destroy, NULL, NMZ_LAYER_BACKEND, NULL,
                                       conv_buffers,    conv_memory};

nmz_status nmz_layer_conv2d_set_algo(nmz_layer *l, nmz_conv_algo algo) {
    if (!l || l->ops != &nmz__conv2d_ops) return nmz__fail(NMZ_ERR_ARG, "not a conv2d layer");
    if ((int)algo < 0 || algo > NMZ_CONV_NAIVE) return nmz__fail(NMZ_ERR_ARG, "invalid conv algorithm");
    ((conv_layer *)l->self)->algo = algo;
    return NMZ_OK;
}

int nmz__conv2d_init_used(const nmz_layer *l) { return (int)((const conv_layer *)l->self)->resolved; }

nmz_layer *nmz_layer_conv2d(int64_t filters, int64_t kh, int64_t kw, int64_t stride, int64_t pad, nmz_init init) {
    conv_layer *c;
    nmz_layer *l;
    if (filters <= 0 || kh <= 0 || kw <= 0 || stride <= 0 || (pad < 0 && pad != NMZ_PAD_SAME)) {
        nmz__fail(NMZ_ERR_ARG, "conv2d needs filters > 0, kernel > 0, stride > 0 and pad >= 0 (or same)");
        return NULL;
    }
    if ((int)init < 0 || init >= NMZ_INIT_COUNT || init == NMZ_INIT_ORTHOGONAL) {
        nmz__fail(NMZ_ERR_ARG, "invalid init %d for conv2d (orthogonal is for recurrent layers)", (int)init);
        return NULL;
    }
    c = calloc(1, sizeof *c);
    if (!c) {
        nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        return NULL;
    }
    c->filters = filters;
    c->kh = kh;
    c->kw = kw;
    c->stride = stride;
    c->same = pad == NMZ_PAD_SAME;
    c->pad = c->same ? 0 : pad;
    c->init = c->resolved = init;
    l = nmz_layer_alloc(&nmz__conv2d_ops, c);
    if (!l) free(c);
    return l;
}
