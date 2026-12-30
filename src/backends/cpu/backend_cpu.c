/* backend_cpu.c — the CPU backend, the reference every other backend is
 * compared with.
 *
 * Its ops are the reference loops (the library's CPU code from before the
 * backends), moved here or left next to their layer (the
 * layer kernels nmz__cpu_*), so a net on the CPU computes bit for bit what
 * that code computed. Two tables share them:
 *
 *   "cpu"          the ops plus the fused layer kernels (dense, conv2d,
 *                  rnn, lstm, gru): the reference arithmetic, the default;
 *   "cpu-generic"  the same ops without fused kernels, so the layers
 *                  compose their math from gemm and the cell ops exactly
 *                  as on a GPU. It runs the device code path on the CPU,
 *                  where CI can test it, and shows how the work is split.
 *
 * The ops that only the generic path uses (im2col in batch layout, the
 * recurrent cell steps, strided gemm, the training-loop gathers) are new
 * and written as plainly as the old ones. */
#include "internal.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

/* ------------------------------------------------------------- lifecycle */

static nmz_status cpu_init(const nmz_backend *be) {
    (void)be;
    return NMZ_OK;
}

static void cpu_info(const nmz_backend *be, nmz_device_info *out) {
    /* the device's text until the library keeps it (an int's digits: it always fits) */
    static NMZ_THREAD_LOCAL char text[sizeof "host CPU (-2147483648 threads, generic kernels)"];
    out->threads = nmz_threads();
    snprintf(text, sizeof text, "host CPU (%d thread%s%s)", out->threads, out->threads == 1 ? "" : "s",
             be == &nmz__cpu_generic_backend ? ", generic kernels" : "");
    out->device = text;
}

static nmz_status cpu_sync(const nmz_backend *be) {
    (void)be;
    return NMZ_OK;
}

/* ------------------------------------------------------ element-wise ops */

static nmz_status cpu_fill(const nmz_backend *be, size_t n, float v, float *x) {
    size_t i;
    (void)be;
    for (i = 0; i < n; i++) x[i] = v;
    return NMZ_OK;
}

static nmz_status cpu_copy(const nmz_backend *be, size_t rows, size_t cols, const float *src, size_t lds, float *dst,
                           size_t ldd) {
    size_t r;
    (void)be;
    if (rows == 1 || (lds == cols && ldd == cols)) {
        if (rows && cols) memmove(dst, src, rows * cols * sizeof(float));
        return NMZ_OK;
    }
    for (r = 0; r < rows; r++) memmove(dst + r * ldd, src + r * lds, cols * sizeof(float));
    return NMZ_OK;
}

static nmz_status cpu_add(const nmz_backend *be, size_t n, const float *a, const float *b, float *out) {
    size_t i;
    (void)be;
    for (i = 0; i < n; i++) out[i] = a[i] + b[i];
    return NMZ_OK;
}

static nmz_status cpu_mul(const nmz_backend *be, size_t n, const float *a, const float *b, float *out) {
    size_t i;
    (void)be;
    for (i = 0; i < n; i++) out[i] = a[i] * b[i];
    return NMZ_OK;
}

/* ------------------------------------------------------------ products */

/* contiguous operands go to nmz_matmul (blocked, the reference products);
 * strided ones to the same sums as three loops — nmz_matmul is
 * bit-identical to those, so both give the same bits */
static nmz_status cpu_gemm(const nmz_backend *be, unsigned flags, int64_t M, int64_t N, int64_t K, const float *A,
                           int64_t lda, const float *B, int64_t ldb, float *C, int64_t ldc) {
    int ta = (flags & NMZ_MM_TRANS_A) != 0, tb = (flags & NMZ_MM_TRANS_B) != 0;
    int64_t i, j, k;
    (void)be;
    if (lda == (ta ? M : K) && ldb == (tb ? K : N) && ldc == N) return nmz_matmul(M, N, K, A, B, C, flags);
    if (ta && tb) return nmz__fail(NMZ_ERR_UNSUPPORTED, "gemm: A and B cannot both be transposed");
    for (i = 0; i < M; i++)
        for (j = 0; j < N; j++) {
            float c = (flags & NMZ_MM_ACCUMULATE) ? C[(size_t)i * ldc + j] : 0.0f;
            for (k = 0; k < K; k++) {
                float a = ta ? A[(size_t)k * lda + i] : A[(size_t)i * lda + k];
                float b = tb ? B[(size_t)j * ldb + k] : B[(size_t)k * ldb + j];
                c += a * b;
            }
            C[(size_t)i * ldc + j] = c;
        }
    return NMZ_OK;
}

/* the reference add_rows (attention.c) */
static nmz_status cpu_add_bias(const nmz_backend *be, size_t rows, int64_t cols, float *Y, const float *bias) {
    size_t r;
    int64_t j;
    (void)be;
    for (r = 0; r < rows; r++) {
        float *y = Y + r * (size_t)cols;
        for (j = 0; j < cols; j++) y[j] += bias[j];
    }
    return NMZ_OK;
}

static nmz_status cpu_add_bias3(const nmz_backend *be, int64_t A, int64_t B, int64_t C, float *y, const float *bias) {
    int64_t a, b, c;
    (void)be;
    for (a = 0; a < A; a++)
        for (b = 0; b < B; b++) {
            float *row = y + ((size_t)a * B + b) * C;
            for (c = 0; c < C; c++) row[c] += bias[b];
        }
    return NMZ_OK;
}

/* the reference colsum_add (attention.c): sums in double */
static nmz_status cpu_colsum_add(const nmz_backend *be, size_t rows, int64_t cols, const float *A, float *out) {
    double stack[256], *acc = cols <= 256 ? stack : calloc((size_t)cols, sizeof *acc);
    size_t r;
    int64_t j;
    (void)be;
    if (!acc) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    if (acc == stack)
        for (j = 0; j < cols; j++) acc[j] = 0.0;
    for (r = 0; r < rows; r++) {
        const float *ar = A + r * (size_t)cols;
        for (j = 0; j < cols; j++) acc[j] += ar[j];
    }
    for (j = 0; j < cols; j++) out[j] += (float)acc[j];
    if (acc != stack) free(acc);
    return NMZ_OK;
}

static nmz_status cpu_rowsum_add(const nmz_backend *be, int64_t rows, size_t cols, const float *A, float *out) {
    int64_t r;
    size_t c;
    (void)be;
    for (r = 0; r < rows; r++) {
        const float *ar = A + (size_t)r * cols;
        double s = 0.0;
        for (c = 0; c < cols; c++) s += ar[c];
        out[r] += (float)s;
    }
    return NMZ_OK;
}

static nmz_status cpu_transpose3(const nmz_backend *be, int64_t A, int64_t B, int64_t C, const float *in, float *out) {
    int64_t a, b;
    (void)be;
    for (a = 0; a < A; a++)
        for (b = 0; b < B; b++)
            memcpy(out + ((size_t)b * A + a) * C, in + ((size_t)a * B + b) * C, (size_t)C * sizeof(float));
    return NMZ_OK;
}

/* ------------------------------------------------- convolution (generic) */

static nmz_status cpu_im2col(const nmz_backend *be, const nmz_conv_shape *s, const float *x, float *col) {
    const size_t P = (size_t)s->OH * s->OW, N = (size_t)s->B * P;
    int64_t ch, ky, kx, b, oy, ox;
    size_t k = 0;
    (void)be;
    for (ch = 0; ch < s->C; ch++)
        for (ky = 0; ky < s->kh; ky++)
            for (kx = 0; kx < s->kw; kx++, k++) {
                float *row = col + k * N;
                for (b = 0; b < s->B; b++) {
                    const float *xc = x + ((size_t)b * s->C + ch) * s->H * s->W;
                    float *rb = row + (size_t)b * P;
                    for (oy = 0; oy < s->OH; oy++) {
                        const int64_t iy = oy * s->stride + ky - s->pad;
                        for (ox = 0; ox < s->OW; ox++) {
                            const int64_t ix = ox * s->stride + kx - s->pad;
                            rb[oy * s->OW + ox] = (iy < 0 || iy >= s->H || ix < 0 || ix >= s->W) ? 0.0f : xc[iy * s->W + ix];
                        }
                    }
                }
            }
    return NMZ_OK;
}

static nmz_status cpu_col2im(const nmz_backend *be, const nmz_conv_shape *s, const float *col, float *dx) {
    const size_t P = (size_t)s->OH * s->OW, N = (size_t)s->B * P;
    int64_t ch, ky, kx, b, oy, ox;
    size_t k = 0;
    (void)be;
    memset(dx, 0, (size_t)s->B * s->C * s->H * s->W * sizeof(float));
    for (ch = 0; ch < s->C; ch++)
        for (ky = 0; ky < s->kh; ky++)
            for (kx = 0; kx < s->kw; kx++, k++) {
                const float *row = col + k * N;
                for (b = 0; b < s->B; b++) {
                    float *dxc = dx + ((size_t)b * s->C + ch) * s->H * s->W;
                    const float *rb = row + (size_t)b * P;
                    for (oy = 0; oy < s->OH; oy++) {
                        const int64_t iy = oy * s->stride + ky - s->pad;
                        if (iy < 0 || iy >= s->H) continue;
                        for (ox = 0; ox < s->OW; ox++) {
                            const int64_t ix = ox * s->stride + kx - s->pad;
                            if (ix >= 0 && ix < s->W) dxc[iy * s->W + ix] += rb[oy * s->OW + ox];
                        }
                    }
                }
            }
    return NMZ_OK;
}

/* ---------------------------------------------------------------- dropout */

/* the reference masks: one draw of the net's PCG32 per element */
static nmz_status cpu_dropout_mask(const nmz_backend *be, size_t n, float rate, nmz_rng *rng, float *mask) {
    const float keep = 1.0f / (1.0f - rate);
    size_t i;
    (void)be;
    for (i = 0; i < n; i++) mask[i] = nmz_rng_uniform(rng) < rate ? 0.0f : keep;
    return NMZ_OK;
}

/* ------------------------------------------------- recurrent cells (generic) */

static float sigm(double a) { return (float)(1.0 / (1.0 + exp(-a))); }
#define AT(r, b, j) ((r).p[(size_t)(b) * (r).ld + (j)])
#define REC(field, b, j, H)                                                                                          \
    if (rec && rec->field) rec->field[((size_t)(b) * rec->T + t) * (H) + (j)]

static nmz_status cpu_rnn_cell_forward(const nmz_backend *be, int64_t B, int64_t H, nmz_rows z, nmz_rows h) {
    int64_t b, j;
    (void)be;
    for (b = 0; b < B; b++)
        for (j = 0; j < H; j++) AT(h, b, j) = (float)tanh(AT(z, b, j));
    return NMZ_OK;
}

static nmz_status cpu_rnn_cell_backward(const nmz_backend *be, int64_t B, int64_t H, nmz_rows h, nmz_rows dy,
                                        nmz_rows dh_next, nmz_rows dz, const nmz_seq_record *rec, int64_t t) {
    int64_t b, j;
    (void)be;
    for (b = 0; b < B; b++)
        for (j = 0; j < H; j++) {
            float hv = AT(h, b, j), dn = AT(dh_next, b, j), dh = AT(dy, b, j) + dn;
            AT(dz, b, j) = dh * (1.0f - hv * hv);
            REC(dh_next, b, j, H) = dn;
            REC(dh, b, j, H) = dh;
        }
    return NMZ_OK;
}

static nmz_status cpu_lstm_cell_forward(const nmz_backend *be, int64_t B, int64_t H, nmz_rows a, nmz_rows c_prev,
                                        nmz_rows c, nmz_rows h) {
    int64_t b, j;
    (void)be;
    for (b = 0; b < B; b++)
        for (j = 0; j < H; j++) {
            float ig = sigm(AT(a, b, j)), fg = sigm(AT(a, b, H + j));
            float gg = (float)tanh(AT(a, b, 2 * H + j)), og = sigm(AT(a, b, 3 * H + j));
            float cv = fg * AT(c_prev, b, j) + ig * gg;
            AT(a, b, j) = ig;
            AT(a, b, H + j) = fg;
            AT(a, b, 2 * H + j) = gg;
            AT(a, b, 3 * H + j) = og;
            AT(c, b, j) = cv;
            AT(h, b, j) = og * tanhf(cv);
        }
    return NMZ_OK;
}

static nmz_status cpu_lstm_cell_backward(const nmz_backend *be, int64_t B, int64_t H, nmz_rows gates, nmz_rows c,
                                         nmz_rows c_prev, nmz_rows dy, nmz_rows dh_next, nmz_rows dc_next,
                                         nmz_rows da, const nmz_seq_record *rec, int64_t t) {
    int64_t b, j;
    (void)be;
    for (b = 0; b < B; b++)
        for (j = 0; j < H; j++) {
            float ig = AT(gates, b, j), fg = AT(gates, b, H + j), gg = AT(gates, b, 2 * H + j),
                  og = AT(gates, b, 3 * H + j);
            float tc = tanhf(AT(c, b, j)), dhn = AT(dh_next, b, j), dcn = AT(dc_next, b, j);
            float dh = AT(dy, b, j) + dhn;
            float dc = dcn + dh * og * (1.0f - tc * tc);
            AT(da, b, j) = dc * gg * ig * (1.0f - ig);
            AT(da, b, H + j) = dc * AT(c_prev, b, j) * fg * (1.0f - fg);
            AT(da, b, 2 * H + j) = dc * ig * (1.0f - gg * gg);
            AT(da, b, 3 * H + j) = dh * tc * og * (1.0f - og);
            REC(dh_next, b, j, H) = dhn;
            REC(dh, b, j, H) = dh;
            REC(dc_next, b, j, H) = dcn;
            REC(dc, b, j, H) = dc;
            REC(dc_prev, b, j, H) = dc * fg;
            AT(dc_next, b, j) = dc * fg;
        }
    return NMZ_OK;
}

static nmz_status cpu_gru_cell_forward1(const nmz_backend *be, int64_t B, int64_t H, nmz_rows a, nmz_rows h_prev,
                                        nmz_rows rh) {
    int64_t b, j;
    (void)be;
    for (b = 0; b < B; b++)
        for (j = 0; j < H; j++) {
            float r;
            AT(a, b, j) = sigm(AT(a, b, j));
            r = AT(a, b, H + j) = sigm(AT(a, b, H + j));
            AT(rh, b, j) = r * AT(h_prev, b, j);
        }
    return NMZ_OK;
}

static nmz_status cpu_gru_cell_forward2(const nmz_backend *be, int64_t B, int64_t H, nmz_rows a, nmz_rows h_prev,
                                        nmz_rows h) {
    int64_t b, j;
    (void)be;
    for (b = 0; b < B; b++)
        for (j = 0; j < H; j++) {
            float z = AT(a, b, j), n = (float)tanh(AT(a, b, 2 * H + j));
            AT(a, b, 2 * H + j) = n;
            AT(h, b, j) = z * AT(h_prev, b, j) + (1.0f - z) * n;
        }
    return NMZ_OK;
}

static nmz_status cpu_gru_cell_backward1(const nmz_backend *be, int64_t B, int64_t H, nmz_rows gates, nmz_rows h_prev,
                                         nmz_rows dy, nmz_rows dh_next, nmz_rows da, nmz_rows direct, nmz_rows rh,
                                         const nmz_seq_record *rec, int64_t t) {
    int64_t b, j;
    (void)be;
    for (b = 0; b < B; b++)
        for (j = 0; j < H; j++) {
            float z = AT(gates, b, j), r = AT(gates, b, H + j), n = AT(gates, b, 2 * H + j);
            float hp = AT(h_prev, b, j), dn = AT(dh_next, b, j), dh = AT(dy, b, j) + dn;
            AT(da, b, j) = dh * (hp - n) * z * (1.0f - z);
            AT(da, b, 2 * H + j) = dh * (1.0f - z) * (1.0f - n * n);
            AT(direct, b, j) = dh * z;
            AT(rh, b, j) = r * hp;
            REC(dh_next, b, j, H) = dn;
            REC(dh, b, j, H) = dh;
            REC(direct, b, j, H) = dh * z;
        }
    return NMZ_OK;
}

static nmz_status cpu_gru_cell_backward2(const nmz_backend *be, int64_t B, int64_t H, nmz_rows gates, nmz_rows h_prev,
                                         nmz_rows drh, nmz_rows direct, nmz_rows da, nmz_rows dh_next) {
    int64_t b, j;
    (void)be;
    for (b = 0; b < B; b++)
        for (j = 0; j < H; j++) {
            float r = AT(gates, b, H + j), d = AT(drh, b, j);
            AT(da, b, H + j) = d * AT(h_prev, b, j) * r * (1.0f - r);
            AT(dh_next, b, j) = AT(direct, b, j) + d * r;
        }
    return NMZ_OK;
}

/* ------------------------------------------------------------- optimizers
 * the reference update loops of net.c */

static nmz_status cpu_sgd_velocity(const nmz_backend *be, size_t n, float lr, float mu, int fresh, const float *g,
                                   const float *v_prev, float *v_out) {
    size_t e;
    (void)be;
    for (e = 0; e < n; e++) v_out[e] = (fresh ? 0.0f : mu * v_prev[e]) - lr * g[e];
    return NMZ_OK;
}

static nmz_status cpu_adam_update(const nmz_backend *be, size_t n, double lr, double b1, double b2, double eps,
                                  double bc1, double bc2, double decay, float *w, const float *g, float *m, float *v) {
    size_t e;
    (void)be;
    for (e = 0; e < n; e++) {
        double gi = g[e];
        double mi = b1 * m[e] + (1.0 - b1) * gi, vi = b2 * v[e] + (1.0 - b2) * gi * gi;
        m[e] = (float)mi;
        v[e] = (float)vi;
        w[e] += (float)(-lr * ((mi / bc1) / (sqrt(vi / bc2) + eps) + decay * w[e]));
    }
    return NMZ_OK;
}

static nmz_status cpu_adam_preview(const nmz_backend *be, size_t n, double lr, double b1, double b2, double eps,
                                   double bc1, double bc2, double decay, int fresh, const float *w, const float *g,
                                   const float *m, const float *v, float *m_out, float *v_out, float *mhat_out,
                                   float *vhat_out, float *delta) {
    size_t e;
    (void)be;
    for (e = 0; e < n; e++) {
        double gi = g[e], m0 = fresh ? 0.0 : m[e], v0 = fresh ? 0.0 : v[e];
        double mi = b1 * m0 + (1.0 - b1) * gi, vi = b2 * v0 + (1.0 - b2) * gi * gi;
        double mhat = mi / bc1, vhat = vi / bc2;
        m_out[e] = (float)mi;
        v_out[e] = (float)vi;
        mhat_out[e] = (float)mhat;
        vhat_out[e] = (float)vhat;
        delta[e] = (float)(-lr * (mhat / (sqrt(vhat) + eps) + decay * w[e]));
    }
    return NMZ_OK;
}

/* the reference clipping loops: one double accumulator over every tensor */
static nmz_status cpu_sumsq(const nmz_backend *be, int k, float *const *x, const size_t *n, double *out) {
    double sq = 0.0;
    int i;
    size_t e;
    (void)be;
    for (i = 0; i < k; i++)
        for (e = 0; e < n[i]; e++) sq += (double)x[i][e] * x[i][e];
    *out = sq;
    return NMZ_OK;
}

static nmz_status cpu_scale(const nmz_backend *be, int k, float *const *x, const size_t *n, double f) {
    int i;
    size_t e;
    (void)be;
    for (i = 0; i < k; i++)
        for (e = 0; e < n[i]; e++) x[i][e] = (float)(x[i][e] * f);
    return NMZ_OK;
}

/* ------------------------------------------------------- the training loop */

/* the reference nmz__norm_apply / nmz__norm_scale_grad (normalize.c) */
static nmz_status cpu_norm_apply(const nmz_backend *be, size_t n, size_t per, size_t div, int64_t groups,
                                 const float *offset, const float *scale, float *x, int grad) {
    size_t e;
    (void)be;
    if (per == 0) return NMZ_OK;
    for (e = 0; e < n; e++) {
        const size_t g = (e % per) / div % (size_t)groups;
        if (grad)
            x[e] *= scale[g];
        else
            x[e] = (x[e] - offset[g]) * scale[g];
    }
    return NMZ_OK;
}

static nmz_status cpu_gather_rows(const nmz_backend *be, int64_t rows, size_t width, const int64_t *idx,
                                  const float *src, float *dst) {
    int64_t r;
    (void)be;
    for (r = 0; r < rows; r++) memcpy(dst + (size_t)r * width, src + (size_t)idx[r] * width, width * sizeof(float));
    return NMZ_OK;
}

static nmz_status cpu_onehot(const nmz_backend *be, size_t n, int64_t V, const float *ids, float *out) {
    size_t i;
    (void)be;
    memset(out, 0, n * (size_t)V * sizeof(float));
    for (i = 0; i < n; i++) {
        float id = ids[i];
        if (!(id >= 0.0f && id < (float)V))
            return nmz__fail(NMZ_ERR_FORMAT, "target id %g out of range 0..%" PRId64, (double)id, V - 1);
        out[i * (size_t)V + (size_t)id] = 1.0f;
    }
    return NMZ_OK;
}

static int64_t argmax_row(const float *v, int64_t n) {
    int64_t i, best = 0;
    for (i = 1; i < n; i++)
        if (v[i] > v[best]) best = i;
    return best;
}

static nmz_status cpu_count_correct(const nmz_backend *be, int mode, size_t rows, int64_t cols, const float *y,
                                    const float *t, double *out) {
    size_t r;
    int64_t correct = 0, k;
    (void)be;
    for (r = 0; r < rows; r++) {
        const float *yr = y + r * (size_t)cols, *tr = t + r * (size_t)cols;
        if (mode == 1) {
            correct += argmax_row(yr, cols) == argmax_row(tr, cols);
        } else if (mode == 2) {
            int ok = 1;
            for (k = 0; k < cols; k++) ok &= (yr[k] >= 0.5f) == (tr[k] >= 0.5f);
            correct += ok;
        }
    }
    *out = (double)correct;
    return NMZ_OK;
}

/* the reference's work space: nmz_matmul's copies, for a product on whole matrices (cpu_gemm), freed after it */
static int cpu_scratch(const nmz_backend *be, int op, const int64_t *a, size_t *blocks, int max) {
    size_t b[2];
    int n, i;
    (void)be;
    if (op != NMZ_SCRATCH_GEMM) return 0; /* its layer kernels take none */
    if (a[4] != (a[0] & NMZ_MM_TRANS_A ? a[1] : a[3]) || a[5] != (a[0] & NMZ_MM_TRANS_B ? a[3] : a[2]) ||
        a[6] != a[2])
        return 0; /* strided: the loops of cpu_gemm */
    n = nmz__matmul_scratch((unsigned)a[0], a[1], a[2], a[3], b);
    for (i = 0; i < n && i < max; i++) blocks[i] = b[i];
    return n;
}

/* ------------------------------------------------------------- the tables */

/* the ops a table may replace: the reference's here, the fast table's below */
#define OP_GEMM cpu_gemm
#define OP_SCRATCH cpu_scratch
#define OP_ACT_FORWARD nmz__cpu_act_forward
#define OP_ACT_BACKWARD nmz__cpu_act_backward
#define OP_SOFTMAX_FORWARD nmz__cpu_softmax_forward
#define OP_IM2COL cpu_im2col
#define OP_MAXPOOL_FORWARD nmz__cpu_maxpool_forward
#define OP_LAYERNORM_FORWARD nmz__cpu_layernorm_forward
#define OP_LAYERNORM_BACKWARD nmz__cpu_layernorm_backward
#define OP_ATTENTION_FORWARD nmz__cpu_attention_forward
#define OP_ATTENTION_BACKWARD nmz__cpu_attention_backward
#define OP_LSTM_CELL_FORWARD cpu_lstm_cell_forward
#define OP_LSTM_CELL_BACKWARD cpu_lstm_cell_backward
#define OP_ADAM_UPDATE cpu_adam_update
#define OP_NORM_APPLY cpu_norm_apply
#define OP_GRU_F1 cpu_gru_cell_forward1
#define OP_GRU_F2 cpu_gru_cell_forward2
#define OP_GRU_B1 cpu_gru_cell_backward1
#define OP_GRU_B2 cpu_gru_cell_backward2
#define OP_SGD_VELOCITY cpu_sgd_velocity
#define OP_LOSS_VALUE nmz__cpu_loss_value
#define OP_LOSS_GRAD nmz__cpu_loss_grad
/* ---- the decoder layers' ops (backend ABI 6). The CPU itself keeps the layers' host code (host_memory); these
 * serve a device that borrows this table, such as the test suite's fake device, so that the device path's
 * plumbing is tested where there is no GPU. The same math as the layers' host code. */
static nmz_status cpu_rms_forward(const nmz_backend *be, size_t rows, int64_t D, double eps, const float *x,
                                  const float *g, float *y, float *xn, float *r) {
    size_t i;
    (void)be;
    for (i = 0; i < rows; i++) {
        const float *xr = x + i * D;
        double ss = 0.0;
        float rf;
        int64_t j;
        for (j = 0; j < D; j++) ss += (double)xr[j] * xr[j];
        rf = (float)(1.0 / sqrt(ss / D + eps));
        r[i] = rf;
        for (j = 0; j < D; j++) {
            xn[i * D + j] = xr[j] * rf;
            y[i * D + j] = g[j] * xn[i * D + j];
        }
    }
    return NMZ_OK;
}

static nmz_status cpu_rms_backward(const nmz_backend *be, size_t rows, int64_t D, const float *dy, const float *xn,
                                   const float *r, const float *g, float *dx, float *dg) {
    double *acc = calloc((size_t)D + 1, sizeof *acc);
    size_t i;
    int64_t j;
    (void)be;
    if (!acc) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    for (i = 0; i < rows; i++) {
        const float *d = dy + i * D, *h = xn + i * D;
        double m = 0.0;
        for (j = 0; j < D; j++) {
            acc[j] += (double)d[j] * h[j];
            m += (double)g[j] * d[j] * h[j];
        }
        if (dx) {
            const float mf = (float)(m / D);
            for (j = 0; j < D; j++) dx[i * D + j] = r[i] * (g[j] * d[j] - h[j] * mf);
        }
    }
    for (j = 0; j < D; j++) dg[j] += (float)acc[j];
    free(acc);
    return NMZ_OK;
}

static nmz_status cpu_rope_rotate(const nmz_backend *be, int64_t B, int64_t T, int64_t n, int64_t d, int64_t p0,
                                  const float *cs, float *x, size_t ld, int sign) {
    const int64_t h = d / 2;
    int64_t b, t, e, i;
    (void)be;
    for (b = 0; b < B; b++)
        for (t = 0; t < T; t++) {
            const float *c = cs + (size_t)(p0 + t) * h * 2;
            float *v = x + ((size_t)b * T + t) * ld;
            for (e = 0; e < n; e++, v += d)
                for (i = 0; i < h; i++) {
                    const float co = c[2 * i], si = sign * c[2 * i + 1], x1 = v[i], x2 = v[i + h];
                    v[i] = x1 * co - x2 * si;
                    v[i + h] = x2 * co + x1 * si;
                }
        }
    return NMZ_OK;
}

static double cpu_glu_act(int gelu, double z) {
    if (gelu) return 0.5 * z * (1.0 + tanh(0.7978845608028654 * (z + 0.044715 * z * z * z)));
    return z / (1.0 + exp(-z));
}

static double cpu_glu_dact(int gelu, double z) {
    if (gelu) {
        const double c = 0.7978845608028654, t = tanh(c * (z + 0.044715 * z * z * z));
        return 0.5 * (1.0 + t) + 0.5 * z * (1.0 - t * t) * c * (1.0 + 3.0 * 0.044715 * z * z);
    } else {
        const double s = 1.0 / (1.0 + exp(-z));
        return s * (1.0 + z * (1.0 - s));
    }
}

static nmz_status cpu_glu_forward(const nmz_backend *be, nmz_act act, size_t n, const float *g, const float *u, float *a) {
    const int gelu = act == NMZ_ACT_GELU_TANH;
    size_t i;
    (void)be;
    for (i = 0; i < n; i++) a[i] = (float)cpu_glu_act(gelu, g[i]) * u[i];
    return NMZ_OK;
}

static nmz_status cpu_glu_backward(const nmz_backend *be, nmz_act act, size_t n, const float *g, const float *u,
                                   const float *da, float *dg, float *du) {
    const int gelu = act == NMZ_ACT_GELU_TANH;
    size_t i;
    (void)be;
    for (i = 0; i < n; i++) {
        const double d = da[i], z = g[i];
        du[i] = (float)(d * cpu_glu_act(gelu, z));
        dg[i] = (float)(d * u[i] * cpu_glu_dact(gelu, z));
    }
    return NMZ_OK;
}

#define CPU_OPS                                                                                                      \
    .abi = NMZ_BACKEND_ABI, .host_memory = 1, .impl = NULL, .init = cpu_init, .info = cpu_info, .alloc = NULL,         \
    .release = NULL, .upload = NULL, .download = NULL, .sync = cpu_sync, .fill = cpu_fill, .copy = cpu_copy,           \
    .add = cpu_add, .mul = cpu_mul, .gemm = OP_GEMM, .add_bias = cpu_add_bias, .add_bias3 = cpu_add_bias3,            \
    .colsum_add = cpu_colsum_add, .rowsum_add = cpu_rowsum_add, .transpose3 = cpu_transpose3,                          \
    .act_forward = OP_ACT_FORWARD, .act_backward = OP_ACT_BACKWARD,                                        \
    .softmax_forward = OP_SOFTMAX_FORWARD, .softmax_backward = nmz__cpu_softmax_backward,                        \
    .loss_value = OP_LOSS_VALUE, .loss_grad = OP_LOSS_GRAD, .im2col = OP_IM2COL, .col2im = cpu_col2im,                \
    .maxpool_forward = OP_MAXPOOL_FORWARD, .maxpool_backward = nmz__cpu_maxpool_backward,                        \
    .dropout_mask = cpu_dropout_mask, .embed_forward = nmz__cpu_embed_forward,                                         \
    .embed_backward = nmz__cpu_embed_backward, .posenc_forward = nmz__cpu_posenc_forward,                              \
    .posenc_backward = nmz__cpu_posenc_backward, .layernorm_forward = OP_LAYERNORM_FORWARD,                      \
    .layernorm_backward = OP_LAYERNORM_BACKWARD, .attention_forward = OP_ATTENTION_FORWARD,                \
    .attention_backward = OP_ATTENTION_BACKWARD, .rnn_cell_forward = cpu_rnn_cell_forward,                       \
    .rnn_cell_backward = cpu_rnn_cell_backward, .lstm_cell_forward = OP_LSTM_CELL_FORWARD,                            \
    .lstm_cell_backward = OP_LSTM_CELL_BACKWARD, .gru_cell_forward1 = OP_GRU_F1,                                      \
    .gru_cell_forward2 = OP_GRU_F2, .gru_cell_backward1 = OP_GRU_B1,                                                   \
    .gru_cell_backward2 = OP_GRU_B2, .sgd_velocity = OP_SGD_VELOCITY, .adam_update = OP_ADAM_UPDATE,                  \
    .adam_preview = cpu_adam_preview, .sumsq = cpu_sumsq, .scale = cpu_scale, .norm_apply = OP_NORM_APPLY,           \
    .gather_rows = cpu_gather_rows, .onehot = cpu_onehot, .count_correct = cpu_count_correct,                    \
    .rmsnorm_forward = cpu_rms_forward, .rmsnorm_backward = cpu_rms_backward, .rope_rotate = cpu_rope_rotate,    \
    .glu_forward = cpu_glu_forward, .glu_backward = cpu_glu_backward, .scratch = OP_SCRATCH

const nmz_backend nmz__cpu_backend = {
    CPU_OPS,
    .name = "cpu",
    .summary = "the CPU (reference loops, optional OpenMP)",
    .dense_forward = nmz__cpu_dense_forward,
    .dense_backward = nmz__cpu_dense_backward,
    .conv_forward = nmz__cpu_conv_forward,
    .conv_backward = nmz__cpu_conv_backward,
    .rnn_forward = nmz__cpu_rnn_forward,
    .rnn_backward = nmz__cpu_rnn_backward,
    .lstm_forward = nmz__cpu_lstm_forward,
    .lstm_backward = nmz__cpu_lstm_backward,
    .gru_forward = nmz__cpu_gru_forward,
    .gru_backward = nmz__cpu_gru_backward,
};

/* ------------------------------------------------- the fast kernels */

/* The fast table: the generic compositions (like a GPU's: gemm, then the
 * element-wise steps), with the packed, threaded GEMM of cpu_fast.c and the
 * vectorised kernels of cpu_fast_ops.h. An op asked for what only a trace
 * needs (the recorded steps, f'(z), the raw scores) gives it with the
 * reference loop: a traced pass runs on the reference anyway. */
static nmz_status fast_gemm(const nmz_backend *be, unsigned flags, int64_t M, int64_t N, int64_t K, const float *A,
                            int64_t lda, const float *B, int64_t ldb, float *C, int64_t ldc) {
    (void)be;
    return nmz__fast_gemm(flags, M, N, K, A, lda, B, ldb, C, ldc);
}

static nmz_status fast_act_forward(const nmz_backend *be, nmz_act act, float alpha, size_t n, const float *z, float *a) {
    (void)be;
    nmz__fast_ops()->act_forward(act, alpha, n, z, a);
    return NMZ_OK;
}

static nmz_status fast_act_backward(const nmz_backend *be, nmz_act act, float alpha, size_t n, const float *z,
                                    const float *dy, float *dz, float *fprime) {
    if (fprime) return nmz__cpu_act_backward(be, act, alpha, n, z, dy, dz, fprime);
    nmz__fast_ops()->act_backward(act, alpha, n, z, dy, dz);
    return NMZ_OK;
}

static nmz_status fast_softmax_forward(const nmz_backend *be, size_t rows, int64_t cols, const float *z, float *p) {
    (void)be;
    nmz__fast_ops()->softmax(rows, cols, z, p);
    return NMZ_OK;
}

/* stride 1 (the common case): each output row of a kernel offset is a contiguous run of the input, with zeros
 * where it falls into the padding — a copy instead of a test per value */
static nmz_status fast_im2col(const nmz_backend *be, const nmz_conv_shape *s, const float *x, float *col) {
    const size_t P = (size_t)s->OH * s->OW, N = (size_t)s->B * P;
    int64_t ch, ky, kx, b, oy;
    size_t k = 0;
    if (s->stride != 1) return cpu_im2col(be, s, x, col);
    for (ch = 0; ch < s->C; ch++)
        for (ky = 0; ky < s->kh; ky++)
            for (kx = 0; kx < s->kw; kx++, k++) {
                const int64_t off = kx - s->pad, lo = off < 0 ? -off : 0, hi0 = s->W - off;
                const int64_t hi = hi0 < s->OW ? hi0 : s->OW;
                float *row = col + k * N;
                for (b = 0; b < s->B; b++) {
                    const float *xc = x + ((size_t)b * s->C + ch) * s->H * s->W;
                    float *rb = row + (size_t)b * P;
                    for (oy = 0; oy < s->OH; oy++) {
                        const int64_t iy = oy + ky - s->pad;
                        float *o = rb + (size_t)oy * s->OW;
                        if (iy < 0 || iy >= s->H || hi <= lo) {
                            memset(o, 0, (size_t)s->OW * sizeof *o);
                            continue;
                        }
                        if (lo > 0) memset(o, 0, (size_t)lo * sizeof *o);
                        memcpy(o + lo, xc + (size_t)iy * s->W + lo + off, (size_t)(hi - lo) * sizeof *o);
                        if (hi < s->OW) memset(o + hi, 0, (size_t)(s->OW - hi) * sizeof *o);
                    }
                }
            }
    return NMZ_OK;
}

/* 2 × 2 windows, stride 2 (the usual pooling): the four values compared in the reference's order (the first
 * maximum wins), without the generic window loops */
static nmz_status fast_maxpool_forward(const nmz_backend *be, int64_t planes, int64_t H, int64_t W, int64_t size,
                                       int64_t stride, int64_t OH, int64_t OW, const float *x, float *y,
                                       int64_t *argmax) {
    int64_t bc, oy, ox;
    if (size != 2 || stride != 2) return nmz__cpu_maxpool_forward(be, planes, H, W, size, stride, OH, OW, x, y, argmax);
    for (bc = 0; bc < planes; bc++) {
        const float *xp = x + (size_t)bc * H * W;
        float *yp = y + (size_t)bc * OH * OW;
        int64_t *ap = argmax + (size_t)bc * OH * OW;
        for (oy = 0; oy < OH; oy++) {
            const float *r0 = xp + (size_t)(2 * oy) * W, *r1 = r0 + W;
            for (ox = 0; ox < OW; ox++) {
                int64_t i0 = 2 * ox, best = i0;
                float m = r0[i0];
                if (r0[i0 + 1] > m) m = r0[i0 + 1], best = i0 + 1;
                if (r1[i0] > m) m = r1[i0], best = W + i0;
                if (r1[i0 + 1] > m) m = r1[i0 + 1], best = W + i0 + 1;
                yp[oy * OW + ox] = m;
                ap[oy * OW + ox] = (2 * oy) * W + best;
            }
        }
    }
    return NMZ_OK;
}

static nmz_status fast_layernorm_forward(const nmz_backend *be, size_t rows, int64_t D, float eps, const float *x,
                                         const float *g, const float *b, float *y, float *xhat, float *mean,
                                         float *rstd) {
    (void)be;
    nmz__fast_ops()->layernorm_forward(rows, D, eps, x, g, b, y, xhat, mean, rstd);
    return NMZ_OK;
}

static nmz_status fast_layernorm_backward(const nmz_backend *be, size_t rows, int64_t D, const float *dy,
                                          const float *xhat, const float *rstd, const float *gain, float *dx, float *dg,
                                          float *db, float *dxhat) {
    float stack[2048], *acc = stack; /* the gain's and the bias's sums: on the stack up to 1,024 features, else taken */
    const size_t bytes = 2 * (size_t)D * sizeof *acc; /* (D floats are a row of x: they fit) */
    int64_t k;
    if (dxhat) return nmz__cpu_layernorm_backward(be, rows, D, dy, xhat, rstd, gain, dx, dg, db, dxhat);
    if (2 * D > 2048) {
        if (nmz__mem_take(bytes)) return nmz__fail(NMZ_ERR_NOMEM, "out of memory for LayerNorm's sums (%" PRId64 " features)", D);
        if (!(acc = malloc(bytes))) {
            nmz__mem_give(bytes);
            return nmz__fail(NMZ_ERR_NOMEM, "out of memory for LayerNorm's sums (%" PRId64 " features)", D);
        }
    }
    for (k = 0; k < 2 * D; k++) acc[k] = 0.0f;
    nmz__fast_ops()->layernorm_backward(rows, D, dy, xhat, rstd, gain, dx, acc, acc + D);
    for (k = 0; k < D; k++) {
        dg[k] += acc[k];
        db[k] += acc[D + k];
    }
    if (acc != stack) {
        free(acc);
        nmz__mem_give(bytes);
    }
    return NMZ_OK;
}

void nmz__fast_attend(const nmz_attn_dims *g, const float *q, const float *kv, float *P, float *ctx) {
    const nmz_fast_ops *op = nmz__fast_ops();
    const int64_t K = g->H / g->G;
    int64_t task;
#ifdef _OPENMP
    const int team = nmz__attn_team(g);
#pragma omp parallel for schedule(static) num_threads(team) if (team > 1)
#endif
    for (task = 0; task < g->B * K; task++) op->attend(g, q, kv, P, ctx, task / K, task % K);
}

nmz_status nmz__fast_attend_back(const nmz_attn_dims *g, const float *q, const float *kv, const float *P,
                                 const float *dctx, float *dP, float *dq, float *dkv) {
    const nmz_fast_ops *op = nmz__fast_ops();
    const int64_t K = g->H / g->G;
    float *rows = dP ? NULL : malloc((size_t)g->B * (size_t)K * (size_t)(g->Tk > 0 ? g->Tk : 1) * sizeof *rows);
    int64_t task;
    if (!dP && !rows) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nmz_threads())     if (g->B * K > 1 && (double)g->B * g->H * g->T * g->Tk * g->d > 1e6)
#endif
    for (task = 0; task < g->B * K; task++)
        op->attend_back(g, q, kv, P, dctx, dP, dq, dkv, task / K, task % K, rows ? rows + (size_t)task * g->Tk : NULL);
    free(rows);
    return NMZ_OK;
}

static nmz_status fast_attention_forward(const nmz_backend *be, const nmz_attn_dims *g, const float *q, const float *kv,
                                         float *P, float *S, float *ctx) {
    if (S) return nmz__cpu_attention_forward(be, g, q, kv, P, S, ctx);
    nmz__fast_attend(g, q, kv, P, ctx);
    return NMZ_OK;
}

static nmz_status fast_attention_backward(const nmz_backend *be, const nmz_attn_dims *g, const float *q,
                                          const float *kv, const float *P, const float *dctx, float *dP, float *dq,
                                          float *dkv) {
    (void)be;
    return nmz__fast_attend_back(g, q, kv, P, dctx, dP, dq, dkv);
}

static nmz_status fast_lstm_cell_forward(const nmz_backend *be, int64_t B, int64_t H, nmz_rows a, nmz_rows c_prev,
                                         nmz_rows c, nmz_rows h) {
    (void)be;
    nmz__fast_ops()->lstm_forward(B, H, a, c_prev, c, h);
    return NMZ_OK;
}

static nmz_status fast_lstm_cell_backward(const nmz_backend *be, int64_t B, int64_t H, nmz_rows gates, nmz_rows c,
                                          nmz_rows c_prev, nmz_rows dy, nmz_rows dh_next, nmz_rows dc_next,
                                          nmz_rows da, const nmz_seq_record *rec, int64_t t) {
    if (rec) return cpu_lstm_cell_backward(be, B, H, gates, c, c_prev, dy, dh_next, dc_next, da, rec, t);
    nmz__fast_ops()->lstm_backward(B, H, gates, c, c_prev, dy, dh_next, dc_next, da);
    return NMZ_OK;
}

static nmz_status fast_adam_update(const nmz_backend *be, size_t n, double lr, double b1, double b2, double eps,
                                   double bc1, double bc2, double decay, float *w, const float *g, float *m, float *v) {
    (void)be;
    nmz__fast_ops()->adam(n, (float)lr, (float)b1, (float)b2, (float)eps, (float)bc1, (float)bc2, (float)decay, w, g, m,
                          v);
    return NMZ_OK;
}

static nmz_status fast_norm_apply(const nmz_backend *be, size_t n, size_t per, size_t div, int64_t groups,
                                  const float *offset, const float *scale, float *x, int grad) {
    (void)be;
    if (per == 0) return NMZ_OK;
    if (div == 0 || n % per) return cpu_norm_apply(be, n, per, div, groups, offset, scale, x, grad);
    nmz__fast_ops()->norm_apply(n, per, div, groups, offset, scale, x, grad);
    return NMZ_OK;
}

/* the GRU's gates, SGD's velocity and the losses on the fast kernels (a traced step, and the losses
 * without a fast form, on the reference) */
static nmz_status fast_gru_f1(const nmz_backend *be, int64_t B, int64_t H, nmz_rows a, nmz_rows h_prev, nmz_rows rh) {
    (void)be;
    nmz__fast_ops()->gru_forward1(B, H, a, h_prev, rh);
    return NMZ_OK;
}

static nmz_status fast_gru_f2(const nmz_backend *be, int64_t B, int64_t H, nmz_rows a, nmz_rows h_prev, nmz_rows h) {
    (void)be;
    nmz__fast_ops()->gru_forward2(B, H, a, h_prev, h);
    return NMZ_OK;
}

static nmz_status fast_gru_b1(const nmz_backend *be, int64_t B, int64_t H, nmz_rows gates, nmz_rows h_prev, nmz_rows dy,
                              nmz_rows dh_next, nmz_rows da, nmz_rows direct, nmz_rows rh, const nmz_seq_record *rec,
                              int64_t t) {
    if (rec) return cpu_gru_cell_backward1(be, B, H, gates, h_prev, dy, dh_next, da, direct, rh, rec, t);
    nmz__fast_ops()->gru_backward1(B, H, gates, h_prev, dy, dh_next, da, direct, rh);
    return NMZ_OK;
}

static nmz_status fast_gru_b2(const nmz_backend *be, int64_t B, int64_t H, nmz_rows gates, nmz_rows h_prev,
                              nmz_rows drh, nmz_rows direct, nmz_rows da, nmz_rows dh_next) {
    (void)be;
    nmz__fast_ops()->gru_backward2(B, H, gates, h_prev, drh, direct, da, dh_next);
    return NMZ_OK;
}

static nmz_status fast_sgd_velocity(const nmz_backend *be, size_t n, float lr, float mu, int fresh, const float *g,
                                    const float *v_prev, float *v_out) {
    (void)be;
    nmz__fast_ops()->sgd_velocity(n, lr, mu, fresh, g, v_prev, v_out);
    return NMZ_OK;
}

static nmz_status fast_loss_value(const nmz_backend *be, nmz_loss kind, size_t rows, int64_t cols, const float *y,
                                  const float *t, const float *z, double *out) {
    if (kind != NMZ_LOSS_MSE && kind != NMZ_LOSS_CROSS_ENTROPY) return nmz__cpu_loss_value(be, kind, rows, cols, y, t, z, out);
    *out = nmz__fast_ops()->loss_value(kind == NMZ_LOSS_CROSS_ENTROPY, rows, cols, y, t, z);
    return NMZ_OK;
}

static nmz_status fast_loss_grad(const nmz_backend *be, nmz_loss kind, size_t rows, int64_t cols, const float *y,
                                 const float *t, float *g) {
    if (kind != NMZ_LOSS_MSE && kind != NMZ_LOSS_CROSS_ENTROPY) return nmz__cpu_loss_grad(be, kind, rows, cols, y, t, g);
    nmz__fast_ops()->loss_grad(kind == NMZ_LOSS_CROSS_ENTROPY, rows, cols, y, t, g);
    return NMZ_OK;
}

/* ------------------------------------- threads across the batch
 * The CNN's and the LSTM's work outside the large products ran on one thread:
 * im2col, col2im, the bias, the per-step recurrent products and gates. Here
 * the batch is cut into a fixed partition that does not depend on the thread
 * count, the parts run on the threads, and anything summed over the parts
 * (the convolution's weight gradient) is added part after part, in order:
 * the same bits at any thread count. The products inside a part run on the
 * part's thread (a nested region has one). */

#define CONV_GROUP 4 /* samples per part of a convolution's batch: their weight gradient is summed in one buffer */
#define LSTM_CHUNK 8 /* rows per part of an LSTM's batch (never fewer than the GEMM's 6-row tile, see below) */

/* the calling thread's place in its team (0 outside one): its share of an op's work space */
static int thread_index(void) {
#ifdef _OPENMP
    return omp_get_thread_num();
#else
    return 0;
#endif
}

/* the threads for `parts` parts of `work` multiply-adds each (small parts: one thread) */
static int batch_team(int64_t parts, double work) {
    int team = 1;
#ifdef _OPENMP
    team = nmz_threads();
    if (team > parts) team = (int)parts; /* (fewer parts than threads: an int) */
    if (work * parts < 2e5) team = 1;
#endif
    (void)work;
    (void)parts;
    return team < 1 ? 1 : team;
}

/* y_s = W · im2col(x_s) + b for every sample s, the samples on the threads (each with its own columns) */
static nmz_status fast_conv_forward(const nmz_backend *be, const nmz_conv_shape *c, int naive, const float *x,
                                    const float *Wt, const float *bias, float *y, float *col) {
    const int64_t K = c->C * c->kh * c->kw, P = c->OH * c->OW, F = c->F, B = c->B;
    const size_t in_sample = (size_t)c->C * c->H * c->W, out_sample = (size_t)F * P;
    const int team = batch_team(B, (double)F * K * P);
    const size_t each = (size_t)K * P + nmz__fast_gemm_scratch(0, F, P, K); /* a thread's columns, its product's */
    float *all = NULL;
    void *h;
    int fail = 0;
    if (naive) return nmz__cpu_conv_forward(be, c, naive, x, Wt, bias, y, col); /* the naive loops, as asked */
    if (!(h = nmz__fast_scratch_take((size_t)team * each, &all)))
        return nmz__fail(NMZ_ERR_NOMEM, "out of memory for the convolution's columns");
#ifdef _OPENMP
#pragma omp parallel num_threads(team) if (team > 1)
#endif
    {
        float *cb = all + (size_t)thread_index() * each;
        int64_t s;
        nmz_conv_shape one = *c;
        one.B = 1;
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (s = 0; s < B; s++) {
            float *ys = y + (size_t)s * out_sample;
            int64_t f, p;
            fast_im2col(be, &one, x + (size_t)s * in_sample, cb);
            if (nmz__fast_gemm_in(0, F, P, K, Wt, K, cb, P, ys, P, cb + (size_t)K * P) != NMZ_OK) fail = 1;
            for (f = 0; f < F; f++)
                for (p = 0; p < P; p++) ys[(size_t)f * P + p] += bias[f];
        }
    }
    nmz__fast_scratch_give(h);
    return fail ? nmz__fail(NMZ_ERR_NOMEM, "out of memory for the convolution's products") : NMZ_OK;
}

/* per group of CONV_GROUP samples: db_g, dW_g (= Σ dz_s·col_sᵀ) and dx_s = col2im(Wᵀ·dz_s); then dW and db add
 * the groups in order */
static nmz_status fast_conv_backward(const nmz_backend *be, const nmz_conv_shape *c, int naive, const float *x,
                                     const float *Wt, const float *dy, float *dW, float *db, float *dx, double *acc,
                                     float *col, float *dcol) {
    const int64_t K = c->C * c->kh * c->kw, P = c->OH * c->OW, F = c->F, B = c->B;
    const int64_t groups = (B + CONV_GROUP - 1) / CONV_GROUP;
    const size_t in_sample = (size_t)c->C * c->H * c->W, out_sample = (size_t)F * P, wsz = (size_t)F * K;
    const int team = batch_team(groups, (double)F * K * P * CONV_GROUP);
    const size_t g1 = nmz__fast_gemm_scratch(NMZ_MM_TRANS_B | NMZ_MM_ACCUMULATE, F, K, P),
                 g2 = dx ? nmz__fast_gemm_scratch(NMZ_MM_TRANS_A, K, P, F) : 0;
    /* the groups' parts, then per thread its columns, their gradient (with dx) and a product's at a time */
    const size_t parts = (size_t)groups * (wsz + (size_t)F), each = (size_t)K * P * (dx ? 2 : 1) + (g1 > g2 ? g1 : g2);
    float *part = NULL;
    void *hp;
    int fail = 0;
    int64_t g;
    size_t i;
    if (naive) return nmz__cpu_conv_backward(be, c, naive, x, Wt, dy, dW, db, dx, acc, col, dcol);
    if (!(hp = nmz__fast_scratch_take(parts + (size_t)team * each, &part)))
        return nmz__fail(NMZ_ERR_NOMEM, "out of memory for the convolution's gradients");
#ifdef _OPENMP
#pragma omp parallel num_threads(team) if (team > 1)
#endif
    {
        float *cb = part + parts + (size_t)thread_index() * each, *dc = dx ? cb + (size_t)K * P : NULL;
        float *gw = cb + (size_t)K * P * (dx ? 2 : 1);
        int64_t gi;
        nmz_conv_shape one = *c;
        one.B = 1;
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (gi = 0; gi < groups; gi++) {
            float *dWg = part + (size_t)gi * (wsz + (size_t)F), *dbg = dWg + wsz;
            int64_t s, s1 = (gi + 1) * CONV_GROUP < B ? (gi + 1) * CONV_GROUP : B, f;
            memset(dWg, 0, (wsz + (size_t)F) * sizeof *dWg);
            for (s = gi * CONV_GROUP; s < s1; s++) {
                const float *dz = dy + (size_t)s * out_sample;
                fast_im2col(be, &one, x + (size_t)s * in_sample, cb);
                for (f = 0; f < F; f++) {
                    float sum = 0.0f;
                    int64_t p;
                    for (p = 0; p < P; p++) sum += dz[(size_t)f * P + p];
                    dbg[f] += sum;
                }
                if (nmz__fast_gemm_in(NMZ_MM_TRANS_B | NMZ_MM_ACCUMULATE, F, K, P, dz, P, cb, P, dWg, K, gw) != NMZ_OK)
                    fail = 1;
                if (dx) {
                    if (nmz__fast_gemm_in(NMZ_MM_TRANS_A, K, P, F, Wt, K, dz, P, dc, P, gw) != NMZ_OK) fail = 1;
                    cpu_col2im(be, &one, dc, dx + (size_t)s * in_sample);
                }
            }
        }
    }
    if (!fail)
        for (g = 0; g < groups; g++) { /* the groups in order: the same sums at any thread count */
            const float *dWg = part + (size_t)g * (wsz + (size_t)F), *dbg = dWg + wsz;
            for (i = 0; i < wsz; i++) dW[i] += dWg[i];
            for (i = 0; i < (size_t)F; i++) db[i] += dbg[i];
        }
    nmz__fast_scratch_give(hp);
    return fail ? nmz__fail(NMZ_ERR_NOMEM, "out of memory for the convolution's products") : NMZ_OK;
}

/* the LSTM's rows in parts of LSTM_CHUNK (the last part takes a remainder of fewer than 6 rows with it, so a
 * part never falls below the GEMM's tile height and takes another path): part k is rows [lo(k), lo(k + 1)) */
static int64_t lstm_parts(int64_t B) {
    int64_t n = B / LSTM_CHUNK;
    if (n == 0) return 1;
    if (B - n * LSTM_CHUNK >= 6) n++;
    return n;
}
static int64_t lstm_lo(int64_t B, int64_t n, int64_t k) { return k == n ? B : k * LSTM_CHUNK; }

/* the packing a part's product M = its rows takes, at most over the parts (the last may have more rows) */
static size_t lstm_step_scratch(int64_t B, int64_t parts, unsigned flags, int64_t N, int64_t K) {
    size_t a = nmz__fast_gemm_scratch(flags, parts > 1 ? LSTM_CHUNK : B, N, K),
           b = nmz__fast_gemm_scratch(flags, B - (parts - 1) * LSTM_CHUNK, N, K);
    return a > b ? a : b;
}

/* every part of the batch through all the steps on its own thread: rows never meet in an LSTM's forward pass */
static nmz_status fast_lstm_forward(const nmz_backend *be, int64_t B, int64_t T, int64_t D, int64_t H, const float *x,
                                    const float *h0, const float *c0, const float *Wx, const float *Wh, const float *b,
                                    float *y, float *gates, float *c) {
    const int64_t G = 4 * H, parts = lstm_parts(B);
    const int team = batch_team(parts, (double)LSTM_CHUNK * T * G * H);
    const size_t step = lstm_step_scratch(B, parts, NMZ_MM_ACCUMULATE, G, H); /* a thread's product at a time */
    float *all = NULL;
    void *h = NULL;
    int fail = 0;
    int64_t k;
    nmz_status s = nmz__fast_gemm(0, B * T, G, D, x, D, Wx, G, gates, G); /* a = x·W_x for all steps */
    if (s != NMZ_OK) return s;
    if ((s = cpu_add_bias(be, (size_t)B * T, G, gates, b)) != NMZ_OK) return s;
    if (step && !(h = nmz__fast_scratch_take((size_t)team * step, &all)))
        return nmz__fail(NMZ_ERR_NOMEM, "out of memory for the LSTM's products");
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(team) if (team > 1)
#endif
    for (k = 0; k < parts; k++) {
        const int64_t r0 = lstm_lo(B, parts, k), r1 = lstm_lo(B, parts, k + 1), m = r1 - r0;
        int64_t t;
        for (t = 0; t < T; t++) {
            nmz_rows a, cp, ct, ht;
            const float *prev = t ? y + ((size_t)r0 * T + (size_t)(t - 1)) * H : h0 + (size_t)r0 * H;
            a.p = gates + ((size_t)r0 * T + (size_t)t) * G;
            a.ld = T * G;
            cp.p = t ? c + ((size_t)r0 * T + (size_t)(t - 1)) * H : (float *)c0 + (size_t)r0 * H;
            cp.ld = t ? T * H : H;
            ct.p = c + ((size_t)r0 * T + (size_t)t) * H;
            ct.ld = T * H;
            ht.p = y + ((size_t)r0 * T + (size_t)t) * H;
            ht.ld = T * H;
            if (nmz__fast_gemm_in(NMZ_MM_ACCUMULATE, m, G, H, prev, t ? T * H : H, Wh, G, a.p, T * G,
                                  all ? all + (size_t)thread_index() * step : NULL) != NMZ_OK)
                fail = 1;
            nmz__fast_ops()->lstm_forward(m, H, a, cp, ct, ht);
        }
    }
    nmz__fast_scratch_give(h);
    return fail ? nmz__fail(NMZ_ERR_NOMEM, "out of memory for the LSTM's products") : NMZ_OK;
}

/* the packing of the backward's last products (the weights' gradients, ∂L/∂x), one at a time */
static size_t lstm_backward_tail(int64_t B, int64_t T, int64_t D, int64_t H, int dx) {
    const int64_t G = 4 * H;
    size_t a = nmz__fast_gemm_scratch(NMZ_MM_TRANS_A | NMZ_MM_ACCUMULATE, D, G, B * T),
           b = nmz__fast_gemm_scratch(NMZ_MM_TRANS_A | NMZ_MM_ACCUMULATE, H, G, B * T),
           c = dx ? nmz__fast_gemm_scratch(NMZ_MM_TRANS_B, B * T, D, G) : 0;
    if (b > a) a = b;
    return c > a ? c : a;
}

/* the same parts backwards through the steps (∂L/∂a and ∂L/∂h_{t−1} per row), then the weight gradients over all
 * rows and steps at once */
static nmz_status fast_lstm_backward(const nmz_backend *be, int64_t B, int64_t T, int64_t D, int64_t H, const float *x,
                                     const float *y, const float *h0, const float *c0, const float *gates,
                                     const float *c, const float *Wx, const float *Wh, const float *dy, float *dWx,
                                     float *dWh, float *db, float *dx, float *dh_next, float *dc_next,
                                     const nmz_seq_record *rec) {
    const int64_t G = 4 * H, parts = lstm_parts(B);
    const int team = batch_team(parts, (double)LSTM_CHUNK * T * G * H);
    const size_t fixed = (size_t)B * T * G + (size_t)B * T * H + (size_t)G * H, step = lstm_step_scratch(B, parts, 0, H, G);
    size_t last = lstm_backward_tail(B, T, D, H, dx != NULL);
    float *da = NULL, *prev, *WhT, *work;
    void *h;
    int fail = 0;
    int64_t k, i, j;
    nmz_status s;
    if (rec) return NMZ_ERR_UNSUPPORTED; /* a traced step: the generic ops record it */
    if ((size_t)team * step > last) last = (size_t)team * step; /* the steps' products, then the weights' */
    if (!(h = nmz__fast_scratch_take(fixed + last, &da))) return nmz__fail(NMZ_ERR_NOMEM, "out of memory for the LSTM's gradients");
    prev = da + (size_t)B * T * G;
    WhT = prev + (size_t)B * T * H;
    work = WhT + (size_t)G * H;
    /* W_hᵀ once: every step's ∂L/∂h_{t−1} = ∂L/∂a·W_hᵀ is then a product with B as it is, which the GEMM reads in
     * place (a transposed B is packed on every call: per part and per step, that cost more than the product) */
    for (i = 0; i < H; i++)
        for (j = 0; j < G; j++) WhT[(size_t)j * H + i] = Wh[(size_t)i * G + j];
    memset(dh_next, 0, (size_t)B * H * sizeof *dh_next);
    memset(dc_next, 0, (size_t)B * H * sizeof *dc_next);
    (void)team;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(team) if (team > 1)
#endif
    for (k = 0; k < parts; k++) {
        const int64_t r0 = lstm_lo(B, parts, k), r1 = lstm_lo(B, parts, k + 1), m = r1 - r0;
        int64_t t;
        for (t = T - 1; t >= 0; t--) {
            nmz_rows g, cc, cp, d, hn, cn, a;
            g.p = (float *)gates + ((size_t)r0 * T + (size_t)t) * G;
            g.ld = T * G;
            cc.p = (float *)c + ((size_t)r0 * T + (size_t)t) * H;
            cc.ld = T * H;
            cp.p = t ? (float *)c + ((size_t)r0 * T + (size_t)(t - 1)) * H : (float *)c0 + (size_t)r0 * H;
            cp.ld = t ? T * H : H;
            d.p = (float *)dy + ((size_t)r0 * T + (size_t)t) * H;
            d.ld = T * H;
            hn.p = dh_next + (size_t)r0 * H;
            hn.ld = H;
            cn.p = dc_next + (size_t)r0 * H;
            cn.ld = H;
            a.p = da + ((size_t)r0 * T + (size_t)t) * G;
            a.ld = T * G;
            nmz__fast_ops()->lstm_backward(m, H, g, cc, cp, d, hn, cn, a);
            if (nmz__fast_gemm_in(0, m, H, G, a.p, T * G, WhT, H, hn.p, H, work + (size_t)thread_index() * step) != NMZ_OK)
                fail = 1; /* ∂L/∂h_{t−1} */
        }
    }
    s = fail ? nmz__fail(NMZ_ERR_NOMEM, "out of memory for the LSTM's products") : NMZ_OK;
    if (s == NMZ_OK) s = nmz__fast_gemm_in(NMZ_MM_TRANS_A | NMZ_MM_ACCUMULATE, D, G, B * T, x, D, da, G, dWx, G, work);
    if (s == NMZ_OK) s = nmz__rec_prev(be, B, T, H, h0, y, prev);
    if (s == NMZ_OK) s = nmz__fast_gemm_in(NMZ_MM_TRANS_A | NMZ_MM_ACCUMULATE, H, G, B * T, prev, H, da, G, dWh, G, work);
    if (s == NMZ_OK) s = cpu_colsum_add(be, (size_t)B * T, G, da, db);
    if (s == NMZ_OK && dx) s = nmz__fast_gemm_in(NMZ_MM_TRANS_B, B * T, D, G, da, G, Wx, G, dx, D, work);
    nmz__fast_scratch_give(h);
    return s;
}

#undef OP_GEMM
#undef OP_SCRATCH
#undef OP_ACT_FORWARD
#undef OP_ACT_BACKWARD
#undef OP_SOFTMAX_FORWARD
#undef OP_IM2COL
#undef OP_MAXPOOL_FORWARD
#undef OP_LAYERNORM_FORWARD
#undef OP_LAYERNORM_BACKWARD
#undef OP_ATTENTION_FORWARD
#undef OP_ATTENTION_BACKWARD
#undef OP_LSTM_CELL_FORWARD
#undef OP_LSTM_CELL_BACKWARD
#undef OP_ADAM_UPDATE
#undef OP_NORM_APPLY
#undef OP_GRU_F1
#undef OP_GRU_F2
#undef OP_GRU_B1
#undef OP_GRU_B2
#undef OP_SGD_VELOCITY
#undef OP_LOSS_VALUE
#undef OP_LOSS_GRAD
#define OP_GEMM fast_gemm
#define OP_SCRATCH fast_scratch
#define OP_ACT_FORWARD fast_act_forward
#define OP_ACT_BACKWARD fast_act_backward
#define OP_SOFTMAX_FORWARD fast_softmax_forward
#define OP_IM2COL fast_im2col
#define OP_MAXPOOL_FORWARD fast_maxpool_forward
#define OP_LAYERNORM_FORWARD fast_layernorm_forward
#define OP_LAYERNORM_BACKWARD fast_layernorm_backward
#define OP_ATTENTION_FORWARD fast_attention_forward
#define OP_ATTENTION_BACKWARD fast_attention_backward
#define OP_LSTM_CELL_FORWARD fast_lstm_cell_forward
#define OP_LSTM_CELL_BACKWARD fast_lstm_cell_backward
#define OP_ADAM_UPDATE fast_adam_update
#define OP_NORM_APPLY fast_norm_apply
#define OP_GRU_F1 fast_gru_f1
#define OP_GRU_F2 fast_gru_f2
#define OP_GRU_B1 fast_gru_b1
#define OP_GRU_B2 fast_gru_b2
#define OP_SGD_VELOCITY fast_sgd_velocity
#define OP_LOSS_VALUE fast_loss_value
#define OP_LOSS_GRAD fast_loss_grad
static nmz_status fast_dense_forward(const nmz_backend *be, size_t rows, int64_t n_in, int64_t units, const float *x,
                                     const float *W, const float *b, float *y) {
    (void)be;
    /* the bias in the epilogue */
    return nmz__fast_dense((int64_t)rows, n_in, units, x, W, b, y, NMZ_ACT_LINEAR, 0.0f, NULL);
}

/* the fast kernels' work space, as they take it from the pool (cpu_fast.c): every op all of it at once, one block */
static int fast_scratch(const nmz_backend *be, int op, const int64_t *a, size_t *blocks, int max) {
    size_t n = 0;
    (void)be;
    if (max < 1) return 0;
    if (op == NMZ_SCRATCH_GEMM) {
        n = nmz__fast_gemm_scratch((unsigned)a[0], a[1], a[2], a[3]);
    } else if (op == NMZ_SCRATCH_DENSE_FORWARD) {
        n = nmz__fast_gemm_scratch(0, a[0], a[2], a[1]);
    } else if ((op == NMZ_SCRATCH_CONV_FORWARD || op == NMZ_SCRATCH_CONV_BACKWARD) && !a[11]) { /* (naive: none) */
        const int64_t B = a[0], F = a[4], K = a[1] * a[5] * a[6], P = a[9] * a[10];
        if (op == NMZ_SCRATCH_CONV_FORWARD) { /* per thread: the columns, a product's packing */
            n = (size_t)batch_team(B, (double)F * K * P) * ((size_t)K * P + nmz__fast_gemm_scratch(0, F, P, K));
        } else { /* the groups' parts; per thread the columns, their gradient, a product's packing at a time */
            const int64_t groups = (B + CONV_GROUP - 1) / CONV_GROUP;
            const int dx = a[12] != 0;
            size_t g1 = nmz__fast_gemm_scratch(NMZ_MM_TRANS_B | NMZ_MM_ACCUMULATE, F, K, P),
                   g2 = dx ? nmz__fast_gemm_scratch(NMZ_MM_TRANS_A, K, P, F) : 0;
            n = (size_t)groups * ((size_t)F * K + (size_t)F) +
                (size_t)batch_team(groups, (double)F * K * P * CONV_GROUP) *
                    ((size_t)K * P * (dx ? 2 : 1) + (g1 > g2 ? g1 : g2));
        }
    } else if (op == NMZ_SCRATCH_LSTM_FORWARD || op == NMZ_SCRATCH_LSTM_BACKWARD) {
        const int64_t B = a[0], T = a[1], D = a[2], H = a[3], G = 4 * H, parts = lstm_parts(B);
        const int team = batch_team(parts, (double)LSTM_CHUNK * T * G * H);
        if (op == NMZ_SCRATCH_LSTM_FORWARD) { /* a = x·W_x (the pool's own), then per thread a step's product */
            size_t first = nmz__fast_gemm_scratch(0, B * T, G, D);
            n = (size_t)team * lstm_step_scratch(B, parts, NMZ_MM_ACCUMULATE, G, H);
            if (first > n) n = first;
        } else { /* ∂L/∂a, the previous states, W_hᵀ; then the steps' products or the weights' */
            size_t steps = (size_t)team * lstm_step_scratch(B, parts, 0, H, G), tail = lstm_backward_tail(B, T, D, H, a[4] != 0);
            n = (size_t)B * T * G + (size_t)B * T * H + (size_t)G * H + (steps > tail ? steps : tail);
        }
    }
    if (!n) return 0;
    blocks[0] = n;
    return 1;
}

const nmz_backend nmz__cpu_fast_backend = {
    CPU_OPS,
    .scratch_kept = 1, /* the pool (cpu_fast.c) */
    .dense_forward = fast_dense_forward,
    .conv_forward = fast_conv_forward,   /* the batch on the threads */
    .conv_backward = fast_conv_backward,
    .lstm_forward = fast_lstm_forward,
    .lstm_backward = fast_lstm_backward,
    .name = "cpu", /* the same device: which kernels it runs is the cpu_kernels setting, not another backend */
    .summary = "the CPU with the fast kernels (packed GEMM, AVX2/FMA when present, threads)",
};
#undef OP_GEMM
#undef OP_SCRATCH
#undef OP_ACT_FORWARD
#undef OP_ACT_BACKWARD
#undef OP_SOFTMAX_FORWARD
#undef OP_IM2COL
#undef OP_MAXPOOL_FORWARD
#undef OP_LAYERNORM_FORWARD
#undef OP_LAYERNORM_BACKWARD
#undef OP_ATTENTION_FORWARD
#undef OP_ATTENTION_BACKWARD
#undef OP_LSTM_CELL_FORWARD
#undef OP_LSTM_CELL_BACKWARD
#undef OP_ADAM_UPDATE
#undef OP_NORM_APPLY
#undef OP_GRU_F1
#undef OP_GRU_F2
#undef OP_GRU_B1
#undef OP_GRU_B2
#undef OP_SGD_VELOCITY
#undef OP_LOSS_VALUE
#undef OP_LOSS_GRAD
#define OP_GEMM cpu_gemm
#define OP_SCRATCH cpu_scratch
#define OP_ACT_FORWARD nmz__cpu_act_forward
#define OP_ACT_BACKWARD nmz__cpu_act_backward
#define OP_SOFTMAX_FORWARD nmz__cpu_softmax_forward
#define OP_IM2COL cpu_im2col
#define OP_MAXPOOL_FORWARD nmz__cpu_maxpool_forward
#define OP_LAYERNORM_FORWARD nmz__cpu_layernorm_forward
#define OP_LAYERNORM_BACKWARD nmz__cpu_layernorm_backward
#define OP_ATTENTION_FORWARD nmz__cpu_attention_forward
#define OP_ATTENTION_BACKWARD nmz__cpu_attention_backward
#define OP_LSTM_CELL_FORWARD cpu_lstm_cell_forward
#define OP_LSTM_CELL_BACKWARD cpu_lstm_cell_backward
#define OP_ADAM_UPDATE cpu_adam_update
#define OP_NORM_APPLY cpu_norm_apply
#define OP_GRU_F1 cpu_gru_cell_forward1
#define OP_GRU_F2 cpu_gru_cell_forward2
#define OP_GRU_B1 cpu_gru_cell_backward1
#define OP_GRU_B2 cpu_gru_cell_backward2
#define OP_SGD_VELOCITY cpu_sgd_velocity
#define OP_LOSS_VALUE nmz__cpu_loss_value
#define OP_LOSS_GRAD nmz__cpu_loss_grad

const nmz_backend nmz__cpu_generic_backend = {
    CPU_OPS,
    .name = "cpu-generic",
    .summary = "the CPU running the generic compositions a GPU runs (for testing)",
};
