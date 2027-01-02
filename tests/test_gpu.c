/* test_gpu.c — the CUDA backend against the CPU.
 *
 * Op level: every required op of the table, CPU vs CUDA, on random inputs
 * and many shapes (odd sizes, strides, flags), within the tolerances below.
 * Layer level: every layer type forward + backward on both, the gradient
 * checks of every layer type on the GPU, traces, the KV cache, moving
 * models between devices, determinism, running out of memory.
 * --parity: training on both devices reaches the same quality (XOR, Iris,
 * the MNIST CNN, the names RNN, the Alice LSTM, a small Transformer).
 *
 * Tolerances (largest |gpu − cpu| / largest |cpu| of a result):
 *   0      data movement, element-wise +, ×, one-hot, gathers, im2col,
 *          max-pool winners, normalisation, counts (the same float ops)
 *   1e-6   reductions summed in double on both sides (column/row sums,
 *          squared norms), the optimizers (SGD and
 *          Adam: in float on the GPU, in double on the reference CPU)
 *   2e-6   transcendental functions (expf/tanhf/erff in float on the GPU,
 *          the double versions rounded on the CPU), softmax, losses,
 *          LayerNorm, recurrent cells, col2im (another summation order)
 *   1e-5   matrix products and attention (cuBLAS sums in its own order;
 *          the CPU's attention dot products are double)
 *   1e-4   whole layers and models: all of the above compounded */
#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200112L /* setenv (set_env), not in ISO C */
#endif
#include "test.h"
#include "internal.h" /* where a tensor's newest copy is (gen_session_on_device) */
#include "memory_cases.h"
#include "neuromz_backend.h"
#include "neuromz_layer.h"

#include <stdlib.h>
#include <string.h>
#include <time.h>

static const nmz_backend *cpu, *gpu;

static int backends(void) {
    if (cpu && gpu) return 1;
    nmz_backend_select("cpu");
    cpu = nmz_backend_current();
    if (nmz_backend_select("cuda") != NMZ_OK) return 0;
    gpu = nmz_backend_current();
    nmz_backend_select("cpu");
    return 1;
}

static float *hrand(size_t n, nmz_rng *r, double lo, double hi) {
    float *p = malloc((n ? n : 1) * sizeof *p);
    size_t i;
    for (i = 0; i < n; i++) p[i] = (float)(lo + (hi - lo) * nmz_rng_uniform(r));
    return p;
}

static float *hcopy(const float *h, size_t n) {
    float *p = malloc((n ? n : 1) * sizeof *p);
    if (n) memcpy(p, h, n * sizeof *p);
    return p;
}

static float *dup_to_gpu(const float *h, size_t n) {
    float *d = gpu->alloc(gpu, (n ? n : 1) * sizeof(float));
    if (d && n && h) gpu->upload(gpu, d, h, n * sizeof(float));
    return d;
}

static void from_gpu(float *h, const float *d, size_t n) {
    if (n) gpu->download(gpu, h, d, n * sizeof(float));
}

/* largest |a − b| relative to the largest |a| */
static double rel(const float *a, const float *b, size_t n) {
    double worst = 0, scale = 1e-30;
    size_t i;
    for (i = 0; i < n; i++) {
        double d = fabs((double)a[i] - b[i]);
        if (fabs(a[i]) > scale) scale = fabs(a[i]);
        if (!(d <= worst)) worst = d; /* NaN counts */
    }
    return worst / scale;
}

static double g_worst[16];
static const char *g_class[16];
static void note_worst(int cls, const char *name, double e) {
    if (e > g_worst[cls]) g_worst[cls] = e, g_class[cls] = name;
}

#define SAME(name, cpu_buf, gpu_dev, n, tol, cls)                                                                      \
    do {                                                                                                               \
        size_t n_ = (n); /* once, and not as a condition (GCC: -Wint-in-bool-context) */                               \
        float *h_ = malloc((n_ > 0 ? n_ : 1) * sizeof(float));                                                         \
        double e_;                                                                                                     \
        from_gpu(h_, gpu_dev, n_);                                                                                     \
        e_ = rel(cpu_buf, h_, n_);                                                                                     \
        note_worst(cls, name, e_);                                                                                     \
        CHECK_MSG(e_ <= (tol), "%s: relative difference %.3g > %.1g (n = %zu)", name, e_, (double)(tol), n_);          \
        free(h_);                                                                                                      \
    } while (0)

static void report_worst(void) {
    int i;
    for (i = 0; i < 16; i++)
        if (g_class[i]) test_note("worst %-36s %.2e", g_class[i], g_worst[i]), g_class[i] = NULL, g_worst[i] = 0;
}

/* ------------------------------------------------------- element-wise */

static void test_ops_elementwise(void) {
    static const size_t sizes[] = {1, 7, 31, 1000, 4097, 100003};
    nmz_rng r;
    size_t si;
    if (!backends()) return;
    nmz_rng_seed(&r, 1, 1);
    for (si = 0; si < sizeof sizes / sizeof sizes[0]; si++) {
        size_t n = sizes[si];
        float *a = hrand(n, &r, -2, 2), *b = hrand(n, &r, -2, 2), *o = malloc(n * sizeof *o);
        float *da = dup_to_gpu(a, n), *db = dup_to_gpu(b, n), *dout = dup_to_gpu(NULL, n);
        CHECK(cpu->fill(cpu, n, 1.5f, o) == NMZ_OK && gpu->fill(gpu, n, 1.5f, dout) == NMZ_OK);
        SAME("fill", o, dout, n, 0, 0);
        CHECK(cpu->fill(cpu, n, 0.0f, o) == NMZ_OK && gpu->fill(gpu, n, 0.0f, dout) == NMZ_OK);
        SAME("fill 0", o, dout, n, 0, 0);
        CHECK(cpu->add(cpu, n, a, b, o) == NMZ_OK && gpu->add(gpu, n, da, db, dout) == NMZ_OK);
        SAME("add", o, dout, n, 0, 0);
        CHECK(cpu->mul(cpu, n, a, b, o) == NMZ_OK && gpu->mul(gpu, n, da, db, dout) == NMZ_OK);
        SAME("mul", o, dout, n, 0, 0);
        CHECK(cpu->copy(cpu, 1, n, a, n, o, n) == NMZ_OK && gpu->copy(gpu, 1, n, da, n, dout, n) == NMZ_OK);
        SAME("copy", o, dout, n, 0, 0);
        free(a), free(b), free(o);
        gpu->release(gpu, da), gpu->release(gpu, db), gpu->release(gpu, dout);
    }
    { /* a strided block: 7 rows of 13 out of rows of 20, into rows of 17 */
        float *s = hrand(7 * 20, &r, -1, 1), *o = hrand(7 * 17, &r, -1, 1), *ds = dup_to_gpu(s, 140),
              *dout = dup_to_gpu(o, 119);
        CHECK(cpu->copy(cpu, 7, 13, s, 20, o, 17) == NMZ_OK && gpu->copy(gpu, 7, 13, ds, 20, dout, 17) == NMZ_OK);
        SAME("copy (strided)", o, dout, 119, 0, 0);
        free(s), free(o);
        gpu->release(gpu, ds), gpu->release(gpu, dout);
    }
    report_worst();
}

/* ------------------------------------------------------------- gemm */

static void test_ops_gemm(void) {
    static const int shapes[][3] = {{1, 1, 1},     {3, 5, 7},     {33, 65, 17},  {128, 64, 513}, {257, 3, 129},
                                    {2, 600, 3},   {64, 256, 1},  {1, 300, 200}, {1000, 31, 64}, {17, 17, 0}};
    static const unsigned flags[] = {0, NMZ_MM_TRANS_A, NMZ_MM_TRANS_B, NMZ_MM_ACCUMULATE,
                                     NMZ_MM_TRANS_A | NMZ_MM_ACCUMULATE, NMZ_MM_TRANS_B | NMZ_MM_ACCUMULATE};
    nmz_rng r;
    size_t si, fi;
    int pad, cases = 0;
    if (!backends()) return;
    nmz_rng_seed(&r, 2, 1);
    for (si = 0; si < sizeof shapes / sizeof shapes[0]; si++)
        for (fi = 0; fi < sizeof flags / sizeof flags[0]; fi++)
            for (pad = 0; pad < 2; pad++) { /* pad: every operand inside wider rows */
                const int M = shapes[si][0], N = shapes[si][1], K = shapes[si][2];
                const unsigned f = flags[fi];
                const int ta = (f & NMZ_MM_TRANS_A) != 0, tb = (f & NMZ_MM_TRANS_B) != 0;
                int lda = (ta ? M : K) + 3 * pad, ldb = (tb ? K : N) + 2 * pad, ldc = N + 5 * pad;
                size_t na = (size_t)(ta ? K : M) * lda + 1, nb = (size_t)(tb ? N : K) * ldb + 1, nc = (size_t)M * ldc;
                float *A = hrand(na, &r, -1, 1), *B = hrand(nb, &r, -1, 1), *C = hrand(nc, &r, -1, 1);
                float *dA = dup_to_gpu(A, na), *dB = dup_to_gpu(B, nb), *dC = dup_to_gpu(C, nc);
                char name[64];
                snprintf(name, sizeof name, "gemm %dx%dx%d f%u%s", M, N, K, f, pad ? " strided" : "");
                CHECK_OK(cpu->gemm(cpu, f, M, N, K, A, lda, B, ldb, C, ldc));
                CHECK_OK(gpu->gemm(gpu, f, M, N, K, dA, lda, dB, ldb, dC, ldc));
                SAME(name, C, dC, nc, 1e-5, 1);
                cases++;
                free(A), free(B), free(C);
                gpu->release(gpu, dA), gpu->release(gpu, dB), gpu->release(gpu, dC);
            }
    test_note("%d products (10 shapes x 6 flag sets x contiguous/strided)", cases);
    report_worst();
}

/* ------------------------------------------------- bias and reductions */

static void test_ops_reductions(void) {
    static const int shapes[][2] = {{1, 1}, {7, 3}, {300, 65}, {3000, 17}, {5, 1000}, {2049, 256}};
    nmz_rng r;
    size_t si;
    if (!backends()) return;
    nmz_rng_seed(&r, 3, 1);
    for (si = 0; si < sizeof shapes / sizeof shapes[0]; si++) {
        int rows = shapes[si][0], cols = shapes[si][1];
        size_t n = (size_t)rows * cols;
        float *a = hrand(n, &r, -1, 1), *bias = hrand((size_t)cols, &r, -1, 1), *o = hcopy(a, n);
        float *cs = hrand((size_t)cols, &r, -1, 1), *rs = hrand((size_t)rows, &r, -1, 1), *t = malloc(n * sizeof *t);
        float *da = dup_to_gpu(a, n), *dbias = dup_to_gpu(bias, (size_t)cols), *dout = dup_to_gpu(a, n);
        float *dcs = dup_to_gpu(cs, (size_t)cols), *drs = dup_to_gpu(rs, (size_t)rows), *dt = dup_to_gpu(NULL, n);
        CHECK_OK(cpu->add_bias(cpu, (size_t)rows, cols, o, bias));
        CHECK_OK(gpu->add_bias(gpu, (size_t)rows, cols, dout, dbias));
        SAME("add_bias", o, dout, n, 0, 0);
        CHECK_OK(cpu->colsum_add(cpu, (size_t)rows, cols, a, cs));
        CHECK_OK(gpu->colsum_add(gpu, (size_t)rows, cols, da, dcs));
        SAME("colsum_add", cs, dcs, (size_t)cols, 1e-6, 2);
        CHECK_OK(cpu->rowsum_add(cpu, rows, (size_t)cols, a, rs));
        CHECK_OK(gpu->rowsum_add(gpu, rows, (size_t)cols, da, drs));
        SAME("rowsum_add", rs, drs, (size_t)rows, 1e-6, 2);
        if (rows % 3 == 0 || rows == 7) { /* [A, B, C] views of the same numbers */
            int A = rows == 7 ? 7 : 3, B = rows / A, C = cols;
            float *bb = hrand((size_t)B, &r, -1, 1), *dbb = dup_to_gpu(bb, (size_t)B);
            CHECK_OK(cpu->transpose3(cpu, A, B, C, a, t));
            CHECK_OK(gpu->transpose3(gpu, A, B, C, da, dt));
            SAME("transpose3", t, dt, n, 0, 0);
            CHECK_OK(cpu->add_bias3(cpu, A, B, C, t, bb));
            CHECK_OK(gpu->add_bias3(gpu, A, B, C, dt, dbb));
            SAME("add_bias3", t, dt, n, 0, 0);
            free(bb);
            gpu->release(gpu, dbb);
        }
        free(a), free(bias), free(o), free(cs), free(rs), free(t);
        gpu->release(gpu, da), gpu->release(gpu, dbias), gpu->release(gpu, dout), gpu->release(gpu, dcs);
        gpu->release(gpu, drs), gpu->release(gpu, dt);
    }
    { /* the clipping norm over several tensors, then the scale */
        size_t sz[3] = {1, 1000, 77777};
        float *h[3], *d[3];
        double sc = 0, sg = -1;
        int i;
        for (i = 0; i < 3; i++) h[i] = hrand(sz[i], &r, -3, 3), d[i] = dup_to_gpu(h[i], sz[i]);
        CHECK_OK(cpu->sumsq(cpu, 3, h, sz, &sc));
        CHECK_OK(gpu->sumsq(gpu, 3, d, sz, &sg));
        CHECK_OK(gpu->sync(gpu));
        CHECK_MSG(fabs(sc - sg) <= 1e-12 * sc, "sumsq %.17g vs %.17g", sc, sg);
        CHECK_OK(cpu->scale(cpu, 3, h, sz, 0.37));
        CHECK_OK(gpu->scale(gpu, 3, d, sz, 0.37));
        for (i = 0; i < 3; i++) {
            SAME("scale", h[i], d[i], sz[i], 0, 0);
            free(h[i]);
            gpu->release(gpu, d[i]);
        }
    }
    report_worst();
}

/* ------------------------------------- activations, softmax, losses */

static void test_ops_activations(void) {
    static const size_t sizes[] = {1, 31, 1000, 4097};
    nmz_rng r;
    size_t si;
    int a;
    if (!backends()) return;
    nmz_rng_seed(&r, 4, 1);
    for (a = 0; a < NMZ_ACT_COUNT; a++) {
        if (a == NMZ_ACT_SOFTMAX) continue;
        for (si = 0; si < sizeof sizes / sizeof sizes[0]; si++) {
            size_t n = sizes[si];
            float *z = hrand(n, &r, -6, 6), *dy = hrand(n, &r, -1, 1), *y = malloc(n * 4), *dz = malloc(n * 4),
                  *fp = malloc(n * 4);
            float *dz_ = dup_to_gpu(z, n), *ddy = dup_to_gpu(dy, n), *dyo = dup_to_gpu(NULL, n),
                  *ddz = dup_to_gpu(NULL, n), *dfp = dup_to_gpu(NULL, n);
            char name[64];
            z[0] = 0.0f; /* the kink of relu and leaky relu */
            gpu->upload(gpu, dz_, z, n * 4);
            CHECK_OK(cpu->act_forward(cpu, (nmz_act)a, 0.05f, n, z, y));
            CHECK_OK(gpu->act_forward(gpu, (nmz_act)a, 0.05f, n, dz_, dyo));
            snprintf(name, sizeof name, "%s forward", nmz_act_name((nmz_act)a));
            SAME(name, y, dyo, n, 2e-6, 3);
            CHECK_OK(cpu->act_backward(cpu, (nmz_act)a, 0.05f, n, z, dy, dz, fp));
            CHECK_OK(gpu->act_backward(gpu, (nmz_act)a, 0.05f, n, dz_, ddy, ddz, dfp));
            snprintf(name, sizeof name, "%s backward", nmz_act_name((nmz_act)a));
            SAME(name, dz, ddz, n, 2e-6, 3);
            SAME(name, fp, dfp, n, 2e-6, 3);
            free(z), free(dy), free(y), free(dz), free(fp);
            gpu->release(gpu, dz_), gpu->release(gpu, ddy), gpu->release(gpu, dyo), gpu->release(gpu, ddz);
            gpu->release(gpu, dfp);
        }
    }
    {
        static const int shapes[][2] = {{1, 1}, {3, 7}, {64, 65}, {5, 1000}, {333, 2}};
        for (si = 0; si < sizeof shapes / sizeof shapes[0]; si++) {
            size_t rows = (size_t)shapes[si][0], n;
            int cols = shapes[si][1], k;
            float *z, *p, *dy, *dz, *t, *gr, *dz_, *dp, *ddy, *ddz, *dt, *dgr;
            double lc = 0, lg = 0;
            n = rows * cols;
            z = hrand(n, &r, -5, 5), dy = hrand(n, &r, -1, 1), p = malloc(n * 4), dz = malloc(n * 4), gr = malloc(n * 4);
            t = calloc(n, 4);
            for (k = 0; k < (int)rows; k++) t[(size_t)k * cols + nmz_rng_below(&r, (uint32_t)cols)] = 1.0f;
            dz_ = dup_to_gpu(z, n), ddy = dup_to_gpu(dy, n), dp = dup_to_gpu(NULL, n), ddz = dup_to_gpu(NULL, n);
            dt = dup_to_gpu(t, n), dgr = dup_to_gpu(NULL, n);
            CHECK_OK(cpu->softmax_forward(cpu, rows, cols, z, p));
            CHECK_OK(gpu->softmax_forward(gpu, rows, cols, dz_, dp));
            SAME("softmax", p, dp, n, 2e-6, 3);
            CHECK_OK(cpu->softmax_backward(cpu, rows, cols, p, dy, dz));
            CHECK_OK(gpu->softmax_backward(gpu, rows, cols, dp, ddy, ddz));
            SAME("softmax backward", dz, ddz, n, 2e-6, 3);
            CHECK_OK(cpu->loss_value(cpu, NMZ_LOSS_CROSS_ENTROPY, rows, cols, p, t, z, &lc));
            CHECK_OK(gpu->loss_value(gpu, NMZ_LOSS_CROSS_ENTROPY, rows, cols, dp, dt, dz_, &lg));
            CHECK_OK(gpu->sync(gpu));
            CHECK_MSG(fabs(lc - lg) <= 2e-6 * fabs(lc) + 1e-12, "cross-entropy (logits) %.9g vs %.9g", lc, lg);
            CHECK_OK(cpu->loss_value(cpu, NMZ_LOSS_CROSS_ENTROPY, rows, cols, p, t, NULL, &lc));
            CHECK_OK(gpu->loss_value(gpu, NMZ_LOSS_CROSS_ENTROPY, rows, cols, dp, dt, NULL, &lg));
            CHECK_OK(gpu->sync(gpu));
            CHECK_MSG(fabs(lc - lg) <= 2e-6 * fabs(lc) + 1e-12, "cross-entropy (probabilities) %.9g vs %.9g", lc, lg);
            CHECK_OK(cpu->loss_value(cpu, NMZ_LOSS_MSE, rows, cols, z, dy, NULL, &lc));
            CHECK_OK(gpu->loss_value(gpu, NMZ_LOSS_MSE, rows, cols, dz_, ddy, NULL, &lg));
            CHECK_OK(gpu->sync(gpu));
            CHECK_MSG(fabs(lc - lg) <= 1e-9 * fabs(lc), "mse %.12g vs %.12g", lc, lg);
            CHECK_OK(cpu->loss_grad(cpu, NMZ_LOSS_CROSS_ENTROPY, rows, cols, p, t, gr));
            CHECK_OK(gpu->loss_grad(gpu, NMZ_LOSS_CROSS_ENTROPY, rows, cols, dp, dt, dgr));
            SAME("cross-entropy gradient", gr, dgr, n, 2e-6, 3);
            CHECK_OK(cpu->loss_grad(cpu, NMZ_LOSS_MSE, rows, cols, z, dy, gr));
            CHECK_OK(gpu->loss_grad(gpu, NMZ_LOSS_MSE, rows, cols, dz_, ddy, dgr));
            SAME("mse gradient", gr, dgr, n, 0, 0);
            { /* accuracy counts: argmax (with ties) and thresholds */
                double cc = 0, cg = 0;
                if (rows > 2) z[cols] = z[cols + (cols > 1)] = 9.0f; /* a tie in row 1: the first index wins */
                gpu->upload(gpu, dz_, z, n * 4);
                CHECK_OK(cpu->count_correct(cpu, 1, rows, cols, z, t, &cc));
                CHECK_OK(gpu->count_correct(gpu, 1, rows, cols, dz_, dt, &cg));
                CHECK_OK(gpu->sync(gpu));
                CHECK_MSG(cc == cg, "count_correct (argmax) %g vs %g", cc, cg);
                CHECK_OK(cpu->count_correct(cpu, 2, rows, cols, p, t, &cc));
                CHECK_OK(gpu->count_correct(gpu, 2, rows, cols, dp, dt, &cg));
                CHECK_OK(gpu->sync(gpu));
                CHECK_MSG(cc == cg, "count_correct (threshold) %g vs %g", cc, cg);
            }
            free(z), free(p), free(dy), free(dz), free(t), free(gr);
            gpu->release(gpu, dz_), gpu->release(gpu, dp), gpu->release(gpu, ddy), gpu->release(gpu, ddz);
            gpu->release(gpu, dt), gpu->release(gpu, dgr);
        }
    }
    report_worst();
}

/* ------------------------------------------------ convolution, pooling */

static void test_ops_conv_pool(void) {
    static const int convs[][9] = {/* B C H W kh kw stride pad */
                                   {2, 3, 7, 6, 3, 3, 1, 1, 0}, {3, 2, 9, 8, 2, 3, 2, 1, 0}, {1, 1, 28, 28, 3, 3, 1, 0, 0},
                                   {4, 5, 5, 5, 5, 5, 1, 2, 0}, {2, 8, 13, 13, 3, 3, 1, 0, 0}, {1, 2, 4, 9, 1, 1, 3, 0, 0}};
    static const int pools[][5] = {/* planes H W size stride */
                                   {6, 7, 6, 2, 1}, {3, 8, 8, 2, 2}, {2, 9, 7, 3, 2}, {16, 26, 26, 2, 2}, {1, 5, 5, 5, 1}};
    nmz_rng r;
    size_t i;
    if (!backends()) return;
    nmz_rng_seed(&r, 5, 1);
    for (i = 0; i < sizeof convs / sizeof convs[0]; i++) {
        nmz_conv_shape s;
        size_t nx, nc;
        float *x, *col, *dx, *dxd, *dcol;
        s.B = convs[i][0], s.C = convs[i][1], s.H = convs[i][2], s.W = convs[i][3], s.kh = convs[i][4];
        s.kw = convs[i][5], s.stride = convs[i][6], s.pad = convs[i][7], s.F = 1;
        s.OH = (s.H + 2 * s.pad - s.kh) / s.stride + 1;
        s.OW = (s.W + 2 * s.pad - s.kw) / s.stride + 1;
        nx = (size_t)s.B * s.C * s.H * s.W;
        nc = (size_t)s.C * s.kh * s.kw * s.B * s.OH * s.OW;
        x = hrand(nx, &r, -1, 1), col = malloc(nc * 4), dx = malloc(nx * 4);
        dxd = dup_to_gpu(x, nx), dcol = dup_to_gpu(NULL, nc);
        CHECK_OK(cpu->im2col(cpu, &s, x, col));
        CHECK_OK(gpu->im2col(gpu, &s, dxd, dcol));
        SAME("im2col", col, dcol, nc, 0, 0);
        free(col);
        col = hrand(nc, &r, -1, 1);
        gpu->upload(gpu, dcol, col, nc * 4);
        CHECK_OK(cpu->col2im(cpu, &s, col, dx));
        CHECK_OK(gpu->col2im(gpu, &s, dcol, dxd));
        SAME("col2im", dx, dxd, nx, 2e-6, 3);
        free(x), free(col), free(dx);
        gpu->release(gpu, dxd), gpu->release(gpu, dcol);
    }
    for (i = 0; i < sizeof pools / sizeof pools[0]; i++) {
        int P = pools[i][0], H = pools[i][1], W = pools[i][2], k = pools[i][3], st = pools[i][4];
        int OH = (H - k) / st + 1, OW = (W - k) / st + 1;
        size_t nx = (size_t)P * H * W, ny = (size_t)P * OH * OW;
        float *x = hrand(nx, &r, -1, 1), *y = malloc(ny * 4), *dy = hrand(ny, &r, -1, 1), *dx = malloc(nx * 4);
        int64_t *am = malloc(ny * 8), *gam = malloc(ny * 8), *dam = gpu->alloc(gpu, ny * 8); /* the winners' positions */
        float *dxx = dup_to_gpu(x, nx), *dyy = dup_to_gpu(NULL, ny), *ddy = dup_to_gpu(dy, ny),
              *ddx = dup_to_gpu(NULL, nx);
        CHECK_OK(cpu->maxpool_forward(cpu, P, H, W, k, st, OH, OW, x, y, am));
        CHECK_OK(gpu->maxpool_forward(gpu, P, H, W, k, st, OH, OW, dxx, dyy, dam));
        SAME("maxpool", y, dyy, ny, 0, 0);
        gpu->download(gpu, gam, dam, ny * 8);
        CHECK_MSG(!memcmp(am, gam, ny * 8), "maxpool winners: other positions");
        CHECK_OK(cpu->maxpool_backward(cpu, P, H, W, k, st, OH, OW, dy, am, dx));
        CHECK_OK(gpu->maxpool_backward(gpu, P, H, W, k, st, OH, OW, ddy, dam, ddx));
        SAME("maxpool backward", dx, ddx, nx, 2e-6, 3);
        free(x), free(y), free(am), free(gam), free(dy), free(dx);
        gpu->release(gpu, dxx), gpu->release(gpu, dyy), gpu->release(gpu, dam), gpu->release(gpu, ddy);
        gpu->release(gpu, ddx);
    }
    report_worst();
}

/* ------------------------------------ dropout, embeddings, positions */

static void test_ops_lookups(void) {
    nmz_rng r, r1, r2;
    if (!backends()) return;
    nmz_rng_seed(&r, 6, 1);
    { /* dropout: the GPU draws its own masks — check what a mask must be */
        size_t n = 200001, i, zeros = 0, bad = 0;
        float *m = malloc(n * 4), *m2 = malloc(n * 4), *dm = dup_to_gpu(NULL, n);
        const float keep = 1.0f / (1.0f - 0.3f);
        nmz_rng_seed(&r1, 9, 9);
        r2 = r1;
        CHECK_OK(gpu->dropout_mask(gpu, n, 0.3f, &r1, dm));
        from_gpu(m, dm, n);
        CHECK_OK(gpu->dropout_mask(gpu, n, 0.3f, &r2, dm));
        from_gpu(m2, dm, n);
        for (i = 0; i < n; i++) {
            zeros += m[i] == 0.0f;
            bad += m[i] != 0.0f && m[i] != keep;
        }
        CHECK_MSG(fabs((double)zeros / n - 0.3) < 0.005, "dropout: %.4f of the mask is 0", (double)zeros / n);
        CHECK(bad == 0);
        CHECK(memcmp(m, m2, n * 4) == 0); /* the same PRNG state, the same mask */
        CHECK(r1.state == r2.state);      /* and the net's PRNG moved on */
        CHECK_OK(gpu->dropout_mask(gpu, n, 0.3f, &r1, dm));
        from_gpu(m2, dm, n);
        CHECK(memcmp(m, m2, n * 4) != 0);
        test_note("dropout: %.4f zeros at rate 0.3, values 0 or 1/(1-p)", (double)zeros / n);
        free(m), free(m2);
        gpu->release(gpu, dm);
    }
    {
        static const int cases[][3] = {{17, 5, 40}, {65, 32, 4096}, {5000, 8, 4000}}; /* V D n; the last adds atomically */
        size_t ci;
        for (ci = 0; ci < sizeof cases / sizeof cases[0]; ci++) {
            int V = cases[ci][0], D = cases[ci][1];
            size_t n = (size_t)cases[ci][2], i;
            float *ids = malloc(n * 4), *W = hrand((size_t)V * D, &r, -1, 1), *y = malloc(n * D * 4),
                  *dy = hrand(n * D, &r, -1, 1), *dW = hrand((size_t)V * D, &r, -1, 1);
            float *dids, *dWd, *dyd, *ddy, *ddW;
            for (i = 0; i < n; i++) ids[i] = (float)nmz_rng_below(&r, (uint32_t)(i % 3 ? V : 3)); /* repeats */
            dids = dup_to_gpu(ids, n), dWd = dup_to_gpu(W, (size_t)V * D), dyd = dup_to_gpu(NULL, n * D);
            ddy = dup_to_gpu(dy, n * D), ddW = dup_to_gpu(dW, (size_t)V * D);
            CHECK_OK(cpu->embed_forward(cpu, n, V, D, ids, W, y));
            CHECK_OK(gpu->embed_forward(gpu, n, V, D, dids, dWd, dyd));
            SAME("embedding", y, dyd, n * D, 0, 0);
            CHECK_OK(cpu->embed_backward(cpu, n, V, D, ids, dy, dW));
            CHECK_OK(gpu->embed_backward(gpu, n, V, D, dids, ddy, ddW));
            SAME(V > 1000 ? "embedding backward (atomic)" : "embedding backward", dW, ddW, (size_t)V * D, 2e-6, 3);
            free(ids), free(W), free(y), free(dy), free(dW);
            gpu->release(gpu, dids), gpu->release(gpu, dWd), gpu->release(gpu, dyd), gpu->release(gpu, ddy);
            gpu->release(gpu, ddW);
        }
    }
    {
        int k;
        int64_t offs[2][3] = {{3, 3, 3}, {0, 2, 5}};
        for (k = 0; k < 2; k++) {
            const int B = 3, T = 4, D = 6, L = 12;
            size_t n = (size_t)B * T * D;
            float *x = hrand(n, &r, -1, 1), *P = hrand((size_t)L * D, &r, -1, 1), *y = malloc(n * 4),
                  *dP = hrand((size_t)L * D, &r, -1, 1);
            float *dx = dup_to_gpu(x, n), *dPP = dup_to_gpu(P, (size_t)L * D), *dy = dup_to_gpu(NULL, n),
                  *ddP = dup_to_gpu(dP, (size_t)L * D);
            CHECK_OK(cpu->posenc_forward(cpu, B, T, D, offs[k], x, P, y));
            CHECK_OK(gpu->posenc_forward(gpu, B, T, D, offs[k], dx, dPP, dy));
            SAME("position encoding", y, dy, n, 0, 0);
            CHECK_OK(cpu->posenc_backward(cpu, B, T, D, offs[k], x, dP));
            CHECK_OK(gpu->posenc_backward(gpu, B, T, D, offs[k], dx, ddP));
            SAME(k ? "position encoding backward (offsets)" : "position encoding backward", dP, ddP, (size_t)L * D, 2e-6,
                 3);
            free(x), free(P), free(y), free(dP);
            gpu->release(gpu, dx), gpu->release(gpu, dPP), gpu->release(gpu, dy), gpu->release(gpu, ddP);
        }
    }
    report_worst();
}

/* --------------------------------------------- LayerNorm, attention */

static void test_ops_layernorm_attention(void) {
    static const int lns[][2] = {{1, 5}, {7, 64}, {300, 129}, {64, 1}, {9, 512}};
    /* G: query heads per key | value head; in place: the keys | values in the queries' rows ([q | k | v]); the
     * gradients start from values of their own, which the backward adds to */
    /* Tf: the first Tf positions see one another (0 causal, Tk full, else a prefix) */
    static const int attns[][8] = {/* B H T Tp d G in-place Tf */
                                   {2, 3, 5, 0, 4, 1, 0, 0}, {2, 3, 5, 3, 4, 1, 0, 0}, {1, 2, 1, 7, 16, 1, 0, 0},
                                   {1, 2, 70, 0, 16, 1, 0, 0}, {3, 4, 33, 0, 8, 1, 0, 0}, {2, 1, 40, 25, 64, 1, 0, 0},
                                   {5, 2, 20, 4, 8, 1, 0, 0}, {2, 3, 5, 0, 4, 1, 1, 0}, {3, 4, 20, 0, 8, 1, 1, 0},
                                   {1, 9, 1, 300, 64, 3, 0, 0}, {2, 6, 1, 600, 16, 3, 0, 0}, {1, 4, 3, 5, 8, 4, 0, 0},
                                   {1, 16, 1, 40, 8, 16, 0, 0}, {1, 20, 2, 290, 8, 10, 0, 0}, {8, 8, 10, 4, 8, 2, 0, 0},
                                   {3, 4, 33, 0, 8, 2, 0, 0}, {1, 6, 17, 3, 8, 3, 0, 0}, {2, 4, 20, 0, 8, 2, 1, 0},
                                   {2, 6, 5, 0, 4, 3, 1, 0}, {2, 9, 40, 0, 64, 3, 0, 0}, {2, 9, 24, 8, 64, 3, 0, 0},
                                   {1, 9, 33, 0, 64, 3, 1, 0}, {2, 3, 5, 0, 4, 1, 0, 5}, {2, 3, 5, 0, 4, 1, 0, 3},
                                   {2, 3, 5, 0, 4, 1, 1, 2}, {8, 8, 10, 4, 8, 2, 0, 14}, {8, 8, 10, 4, 8, 2, 0, 6},
                                   {3, 4, 33, 0, 8, 1, 0, 33}, {3, 4, 33, 0, 8, 1, 0, 12}, {3, 4, 33, 0, 8, 2, 0, 33},
                                   {1, 6, 17, 3, 8, 3, 0, 9}, {3, 4, 20, 0, 8, 1, 1, 20}, {2, 4, 20, 0, 8, 2, 1, 7}};
    nmz_rng r;
    size_t i;
    if (!backends()) return;
    nmz_rng_seed(&r, 7, 1);
    for (i = 0; i < sizeof lns / sizeof lns[0]; i++) {
        size_t rows = (size_t)lns[i][0], D = (size_t)lns[i][1], n = rows * D;
        float *x = hrand(n, &r, -3, 3), *gn = hrand(D, &r, 0.5, 1.5), *b = hrand(D, &r, -1, 1), *y = malloc(n * 4),
              *xh = malloc(n * 4), *mu = malloc(rows * 4), *rs = malloc(rows * 4), *dy = hrand(n, &r, -1, 1),
              *dx = malloc(n * 4), *dg = hrand(D, &r, -1, 1), *db = hrand(D, &r, -1, 1), *dxh = malloc(n * 4);
        float *dX = dup_to_gpu(x, n), *dG = dup_to_gpu(gn, D), *dB = dup_to_gpu(b, D), *dY = dup_to_gpu(NULL, n),
              *dXH = dup_to_gpu(NULL, n), *dMU = dup_to_gpu(NULL, rows), *dRS = dup_to_gpu(NULL, rows),
              *dDY = dup_to_gpu(dy, n), *dDX = dup_to_gpu(NULL, n), *dDG = dup_to_gpu(dg, D), *dDB = dup_to_gpu(db, D),
              *dDXH = dup_to_gpu(NULL, n);
        CHECK_OK(cpu->layernorm_forward(cpu, rows, (int64_t)D, 1e-5f, x, gn, b, y, xh, mu, rs));
        CHECK_OK(gpu->layernorm_forward(gpu, rows, (int64_t)D, 1e-5f, dX, dG, dB, dY, dXH, dMU, dRS));
        SAME("layernorm", y, dY, n, 2e-6, 3);
        SAME("layernorm x_hat", xh, dXH, n, 2e-6, 3);
        SAME("layernorm mean", mu, dMU, rows, 2e-6, 3);
        SAME("layernorm rstd", rs, dRS, rows, 2e-6, 3);
        CHECK_OK(cpu->layernorm_backward(cpu, rows, (int64_t)D, dy, xh, rs, gn, dx, dg, db, dxh));
        CHECK_OK(gpu->layernorm_backward(gpu, rows, (int64_t)D, dDY, dXH, dRS, dG, dDX, dDG, dDB, dDXH));
        SAME("layernorm backward dx", dx, dDX, n, 2e-6, 3);
        SAME("layernorm backward dg", dg, dDG, D, 2e-6, 3);
        SAME("layernorm backward db", db, dDB, D, 2e-6, 3);
        SAME("layernorm backward dx_hat", dxh, dDXH, n, 2e-6, 3);
        free(x), free(gn), free(b), free(y), free(xh), free(mu), free(rs), free(dy), free(dx), free(dg), free(db);
        free(dxh);
        gpu->release(gpu, dX), gpu->release(gpu, dG), gpu->release(gpu, dB), gpu->release(gpu, dY);
        gpu->release(gpu, dXH), gpu->release(gpu, dMU), gpu->release(gpu, dRS), gpu->release(gpu, dDY);
        gpu->release(gpu, dDX), gpu->release(gpu, dDG), gpu->release(gpu, dDB), gpu->release(gpu, dDXH);
    }
    for (i = 0; i < sizeof attns / sizeof attns[0]; i++) {
        const int B = attns[i][0], H = attns[i][1], T = attns[i][2], Tp = attns[i][3], d = attns[i][4], G = attns[i][5],
                  in_place = attns[i][6], Tf = attns[i][7], E = H * d, KD = H / G * d, Tk = Tp + T, qs = E + 2 * KD;
        const nmz_attn_dims g = {B, H, G, T, Tk, Tp, d, (size_t)qs, (size_t)(in_place ? qs : 2 * KD), (size_t)KD,
                                 (size_t)E, Tf};
        size_t nq = (size_t)B * T * qs, nkv = in_place ? 0 : (size_t)B * Tk * 2 * KD, nP = (size_t)B * H * T * Tk,
               nc = (size_t)B * T * E;
        float *q = hrand(nq, &r, -1, 1), *kv0 = nkv ? hrand(nkv, &r, -1, 1) : NULL, *P = malloc(nP * 4),
              *S = calloc(nP, 4), *cv = malloc(nc * 4), *dc = hrand(nc, &r, -1, 1), *dP = malloc(nP * 4),
              *dq = hrand(nq, &r, -1, 1), *dkv0 = nkv ? hrand(nkv, &r, -1, 1) : NULL;
        float *gq = dup_to_gpu(q, nq), *gkv0 = nkv ? dup_to_gpu(kv0, nkv) : NULL, *gP = dup_to_gpu(NULL, nP),
              *gS = dup_to_gpu(S, nP), *gcv = dup_to_gpu(NULL, nc), *gdc = dup_to_gpu(dc, nc),
              *gdP = dup_to_gpu(NULL, nP), *gdq = dup_to_gpu(dq, nq), *gdkv0 = nkv ? dup_to_gpu(dkv0, nkv) : NULL;
        const float *kv = in_place ? q + E : kv0, *gkv = in_place ? gq + E : gkv0;
        float *dkv = in_place ? dq + E : dkv0, *gdkv = in_place ? gdq + E : gdkv0;
        char name[96];
        snprintf(name, sizeof name, "attention B%d H%d G%d T%d Tp%d d%d Tf%d%s", B, H, G, T, Tp, d, Tf,
                 in_place ? " in place" : "");
        CHECK_OK(cpu->attention_forward(cpu, &g, q, kv, P, S, cv));
        CHECK_OK(gpu->attention_forward(gpu, &g, gq, gkv, gP, gS, gcv));
        SAME(name, P, gP, nP, 1e-5, 4);
        SAME(name, S, gS, nP, 1e-5, 4);
        SAME(name, cv, gcv, nc, 1e-5, 4);
        CHECK_OK(cpu->attention_backward(cpu, &g, q, kv, P, dc, dP, dq, dkv));
        CHECK_OK(gpu->attention_backward(gpu, &g, gq, gkv, gP, gdc, gdP, gdq, gdkv));
        snprintf(name, sizeof name, "attention backward B%d H%d G%d T%d Tp%d d%d Tf%d%s", B, H, G, T, Tp, d, Tf,
                 in_place ? " in place" : "");
        SAME(name, dP, gdP, nP, 1e-5, 4);
        SAME(name, dq, gdq, nq, 1e-5, 4); /* in place: the keys' and values' gradients too */
        if (nkv) SAME(name, dkv0, gdkv0, nkv, 1e-5, 4);
        free(q), free(kv0), free(P), free(S), free(cv), free(dc), free(dP), free(dq), free(dkv0);
        gpu->release(gpu, gq), gpu->release(gpu, gP), gpu->release(gpu, gS), gpu->release(gpu, gcv);
        gpu->release(gpu, gdc), gpu->release(gpu, gdP), gpu->release(gpu, gdq);
        if (nkv) gpu->release(gpu, gkv0), gpu->release(gpu, gdkv0);
    }
    report_worst();
}

/* -------------------------------------------------- recurrent cells */

typedef struct pair {
    float *h, *d;
    size_t n;
} pair;

static pair mk(size_t n, nmz_rng *r, double lo, double hi) {
    pair p;
    p.n = n;
    p.h = hrand(n, r, lo, hi);
    p.d = dup_to_gpu(p.h, n);
    return p;
}
static void drop(pair *p) {
    free(p->h);
    gpu->release(gpu, p->d);
}
static nmz_rows rh(pair p, size_t off, int ld) {
    nmz_rows x;
    x.p = p.h + off;
    x.ld = ld;
    return x;
}
static nmz_rows rd(pair p, size_t off, int ld) {
    nmz_rows x;
    x.p = p.d + off;
    x.ld = ld;
    return x;
}

static void test_ops_cells(void) {
    const int B = 3, H = 5, T = 4, t = 2;
    nmz_rng r;
    int G;
    if (!backends()) return;
    nmz_rng_seed(&r, 8, 1);
    for (G = 1; G <= 4; G++) { /* 1 = rnn, 3 = gru, 4 = lstm (2: skipped) */
        const int GH = G * H;
        pair a, prev, c, cp, h, dy, dn, dc, da, rec_buf[5], dir, rhh, drh;
        nmz_seq_record rc, rg;
        int k;
        if (G == 2) continue;
        a = mk((size_t)B * T * GH, &r, -2, 2);
        prev = mk((size_t)B * H, &r, -1, 1);
        c = mk((size_t)B * T * H, &r, -1, 1);
        cp = mk((size_t)B * H, &r, -1, 1);
        h = mk((size_t)B * T * H, &r, -1, 1);
        dy = mk((size_t)B * T * H, &r, -1, 1);
        dn = mk((size_t)B * H, &r, -1, 1);
        dc = mk((size_t)B * H, &r, -1, 1);
        da = mk((size_t)B * T * GH, &r, -1, 1);
        dir = mk((size_t)B * H, &r, -1, 1);
        rhh = mk((size_t)B * T * H, &r, -1, 1);
        drh = mk((size_t)B * H, &r, -1, 1);
        for (k = 0; k < 5; k++) rec_buf[k] = mk((size_t)B * T * H, &r, 0, 0);
        memset(&rc, 0, sizeof rc);
        memset(&rg, 0, sizeof rg);
        rc.T = rg.T = T;
        rc.dh_next = rec_buf[0].h, rc.dh = rec_buf[1].h, rc.dc_next = rec_buf[2].h, rc.dc = rec_buf[3].h;
        rc.dc_prev = rec_buf[4].h;
        rg.dh_next = rec_buf[0].d, rg.dh = rec_buf[1].d, rg.dc_next = rec_buf[2].d, rg.dc = rec_buf[3].d;
        rg.dc_prev = rec_buf[4].d;
        if (G == 3) rc.dc_next = rg.dc_next = NULL, rc.direct = rec_buf[2].h, rg.direct = rec_buf[2].d;
#define AH(p) rh(p, (size_t)t * GH, T * GH)
#define AD(p) rd(p, (size_t)t * GH, T * GH)
#define SH(p) rh(p, (size_t)t * H, T * H)
#define SD(p) rd(p, (size_t)t * H, T * H)
#define FH(p) rh(p, 0, H)
#define FD(p) rd(p, 0, H)
        if (G == 1) {
            CHECK_OK(cpu->rnn_cell_forward(cpu, B, H, AH(a), SH(h)));
            CHECK_OK(gpu->rnn_cell_forward(gpu, B, H, AD(a), SD(h)));
            SAME("rnn cell", h.h, h.d, h.n, 2e-6, 3);
            CHECK_OK(cpu->rnn_cell_backward(cpu, B, H, SH(h), SH(dy), FH(dn), AH(da), &rc, t));
            CHECK_OK(gpu->rnn_cell_backward(gpu, B, H, SD(h), SD(dy), FD(dn), AD(da), &rg, t));
            SAME("rnn cell backward", da.h, da.d, da.n, 2e-6, 3);
        } else if (G == 4) {
            CHECK_OK(cpu->lstm_cell_forward(cpu, B, H, AH(a), FH(cp), SH(c), SH(h)));
            CHECK_OK(gpu->lstm_cell_forward(gpu, B, H, AD(a), FD(cp), SD(c), SD(h)));
            SAME("lstm cell gates", a.h, a.d, a.n, 2e-6, 3);
            SAME("lstm cell c", c.h, c.d, c.n, 2e-6, 3);
            SAME("lstm cell h", h.h, h.d, h.n, 2e-6, 3);
            CHECK_OK(cpu->lstm_cell_backward(cpu, B, H, AH(a), SH(c), FH(cp), SH(dy), FH(dn), FH(dc), AH(da), &rc, t));
            CHECK_OK(gpu->lstm_cell_backward(gpu, B, H, AD(a), SD(c), FD(cp), SD(dy), FD(dn), FD(dc), AD(da), &rg, t));
            SAME("lstm cell backward da", da.h, da.d, da.n, 2e-6, 3);
            SAME("lstm cell backward dc", dc.h, dc.d, dc.n, 2e-6, 3);
        } else {
            CHECK_OK(cpu->gru_cell_forward1(cpu, B, H, AH(a), FH(prev), FH(drh)));
            CHECK_OK(gpu->gru_cell_forward1(gpu, B, H, AD(a), FD(prev), FD(drh)));
            SAME("gru cell (z, r)", a.h, a.d, a.n, 2e-6, 3);
            SAME("gru cell r*h", drh.h, drh.d, drh.n, 2e-6, 3);
            CHECK_OK(cpu->gru_cell_forward2(cpu, B, H, AH(a), FH(prev), SH(h)));
            CHECK_OK(gpu->gru_cell_forward2(gpu, B, H, AD(a), FD(prev), SD(h)));
            SAME("gru cell h", h.h, h.d, h.n, 2e-6, 3);
            CHECK_OK(cpu->gru_cell_backward1(cpu, B, H, AH(a), FH(prev), SH(dy), FH(dn), AH(da), FH(dir), SH(rhh), &rc, t));
            CHECK_OK(gpu->gru_cell_backward1(gpu, B, H, AD(a), FD(prev), SD(dy), FD(dn), AD(da), FD(dir), SD(rhh), &rg, t));
            SAME("gru cell backward 1", da.h, da.d, da.n, 2e-6, 3);
            SAME("gru cell backward direct", dir.h, dir.d, dir.n, 2e-6, 3);
            SAME("gru cell backward r*h", rhh.h, rhh.d, rhh.n, 2e-6, 3);
            CHECK_OK(cpu->gru_cell_backward2(cpu, B, H, AH(a), FH(prev), FH(drh), FH(dir), AH(da), FH(dn)));
            CHECK_OK(gpu->gru_cell_backward2(gpu, B, H, AD(a), FD(prev), FD(drh), FD(dir), AD(da), FD(dn)));
            SAME("gru cell backward 2", da.h, da.d, da.n, 2e-6, 3);
            SAME("gru cell backward dh", dn.h, dn.d, dn.n, 2e-6, 3);
        }
        for (k = 0; k < 5; k++) SAME("cell trace record", rec_buf[k].h, rec_buf[k].d, rec_buf[k].n, 2e-6, 3);
        drop(&a), drop(&prev), drop(&c), drop(&cp), drop(&h), drop(&dy), drop(&dn), drop(&dc), drop(&da), drop(&dir);
        drop(&rhh), drop(&drh);
        for (k = 0; k < 5; k++) drop(&rec_buf[k]);
    }
    report_worst();
}

/* ------------------------------------ optimizers, the training loop */

static void test_ops_optim_loop(void) {
    nmz_rng r;
    size_t n = 1001;
    int fresh;
    if (!backends()) return;
    nmz_rng_seed(&r, 9, 1);
    for (fresh = 0; fresh < 2; fresh++) {
        pair g = mk(n, &r, -1, 1), v = mk(n, &r, -1, 1), w = mk(n, &r, -1, 1), m = mk(n, &r, -1, 1),
             vv = mk(n, &r, 0, 1), o[5];
        int k;
        for (k = 0; k < 5; k++) o[k] = mk(n, &r, 0, 0);
        CHECK_OK(cpu->sgd_velocity(cpu, n, 0.1f, 0.9f, fresh, g.h, v.h, o[0].h));
        CHECK_OK(gpu->sgd_velocity(gpu, n, 0.1f, 0.9f, fresh, g.d, v.d, o[0].d));
        SAME("sgd velocity", o[0].h, o[0].d, n, 0, 0);
        CHECK_OK(cpu->adam_preview(cpu, n, 0.01, 0.9, 0.999, 1e-8, 0.19, 0.002, 0.1, fresh, w.h, g.h, m.h, vv.h, o[0].h,
                                   o[1].h, o[2].h, o[3].h, o[4].h));
        CHECK_OK(gpu->adam_preview(gpu, n, 0.01, 0.9, 0.999, 1e-8, 0.19, 0.002, 0.1, fresh, w.d, g.d, m.d, vv.d, o[0].d,
                                   o[1].d, o[2].d, o[3].d, o[4].d));
        for (k = 0; k < 5; k++) SAME("adam preview", o[k].h, o[k].d, n, 1e-6, 2);
        CHECK_OK(cpu->adam_update(cpu, n, 0.01, 0.9, 0.999, 1e-8, 0.19, 0.002, 0.1, w.h, g.h, m.h, vv.h));
        CHECK_OK(gpu->adam_update(gpu, n, 0.01, 0.9, 0.999, 1e-8, 0.19, 0.002, 0.1, w.d, g.d, m.d, vv.d));
        SAME("adam w", w.h, w.d, n, 1e-6, 2);
        SAME("adam m", m.h, m.d, n, 1e-6, 2);
        SAME("adam v", vv.h, vv.d, n, 1e-6, 2);
        drop(&g), drop(&v), drop(&w), drop(&m), drop(&vv);
        for (k = 0; k < 5; k++) drop(&o[k]);
    }
    { /* normalisation: per channel ([3, 4, 5] samples) and per feature */
        float off[3] = {0.5f, -1.0f, 2.0f}, sc[3] = {2.0f, 0.25f, 1.5f};
        pair x = mk(2 * 60, &r, -3, 3), po = {off, dup_to_gpu(off, 3), 3}, ps = {sc, dup_to_gpu(sc, 3), 3};
        CHECK_OK(cpu->norm_apply(cpu, 120, 60, 20, 3, off, sc, x.h, 0));
        CHECK_OK(gpu->norm_apply(gpu, 120, 60, 20, 3, po.d, ps.d, x.d, 0));
        SAME("normalize (channels)", x.h, x.d, 120, 0, 0);
        CHECK_OK(cpu->norm_apply(cpu, 120, 3, 1, 3, off, sc, x.h, 1));
        CHECK_OK(gpu->norm_apply(gpu, 120, 3, 1, 3, po.d, ps.d, x.d, 1));
        SAME("normalize gradient (features)", x.h, x.d, 120, 0, 0);
        drop(&x);
        gpu->release(gpu, po.d), gpu->release(gpu, ps.d);
    }
    { /* gathers and one-hot targets */
        const int rows = 37, V = 11;
        const size_t width = 13, ns = 50;
        pair src = mk(ns * width, &r, -1, 1), dst = mk((size_t)rows * width, &r, 0, 0);
        pair ids = mk(ns, &r, 0, 0), oh = mk(ns * V, &r, 0, 0);
        int64_t idx[37], *didx = gpu->alloc(gpu, sizeof idx); /* the rows, as integers (backend ABI 17) */
        int i;
        for (i = 0; i < rows; i++) idx[i] = (int64_t)nmz_rng_below(&r, (uint32_t)ns);
        for (i = 0; i < (int)ns; i++) ids.h[i] = (float)nmz_rng_below(&r, (uint32_t)V);
        gpu->upload(gpu, didx, idx, sizeof idx);
        gpu->upload(gpu, ids.d, ids.h, ns * 4);
        CHECK_OK(cpu->gather_rows(cpu, rows, width, idx, src.h, dst.h));
        CHECK_OK(gpu->gather_rows(gpu, rows, width, didx, src.d, dst.d));
        SAME("gather_rows", dst.h, dst.d, dst.n, 0, 0);
        CHECK_OK(cpu->onehot(cpu, ns, V, ids.h, oh.h));
        CHECK_OK(gpu->onehot(gpu, ns, V, ids.d, oh.d));
        SAME("onehot", oh.h, oh.d, oh.n, 0, 0);
        drop(&src), drop(&dst), drop(&ids), drop(&oh);
        gpu->release(gpu, didx);
    }
    report_worst();
}

/* ------------------------------------------------- layers and models */

/* Z_WIDE (not in the loops over the zoo: too many parameters for a full
 * gradient check): recurrent layers wider than the CUDA sequence kernels
 * take (lstm H > 256, gru H > 512, rnn H > 1024), which the layers then
 * compose step by step on the GPU */
enum { Z_DENSE, Z_ACTS, Z_CONV, Z_RNN, Z_LSTM, Z_GRU, Z_GPT, Z_PARTS, Z_LLAMA, Z_LLAMA2, Z_CNN_BIG, Z_COUNT,
       Z_WIDE = Z_COUNT };
static const char *const k_zoo[Z_COUNT] = {"dense+softmax/ce",   "activations/mse",
                                           "conv+pool+dropout",  "embed+rnn (carry)",
                                           "lstm+dropout+lstm",  "gru (carry)",
                                           "transformer (tied)", "sinusoid+ln+attention+ffn",
                                           "rmsnorm+rope gqa+swiglu", "rope 2 heads+bias+geglu",
                                           "mnist-like cnn"};

/* a decoder block of the Llama family: RMSNorm, rotary attention (H heads, K key/value heads, biases or not), RMSNorm,
 * gated feed-forward (SwiGLU or GeGLU), each in a residual; then the final RMSNorm */
static void add_llama_block(nmz_net *net, int H, int K, int bias, int gelu) {
    nmz_layer *att[2], *ffn[2];
    att[0] = nmz_layer_rmsnorm(1e-5);
    att[1] = nmz_layer_rope_attention(H, K, 0, 10000.0, 16, bias);
    nmz_net_add(net, nmz_layer_residual(2, att));
    ffn[0] = nmz_layer_rmsnorm(1e-5);
    ffn[1] = nmz_layer_glu_ffn(12, gelu);
    nmz_net_add(net, nmz_layer_residual(2, ffn));
    nmz_net_add(net, nmz_layer_rmsnorm(1e-6));
}

typedef struct model {
    nmz_net *net;
    nmz_tensor x, t;
    int carry;
} model;

static void fill_r(nmz_tensor *t, nmz_rng *r, double lo, double hi) {
    int64_t i;
    for (i = 0; i < t->size; i++) t->data[i] = (float)(lo + (hi - lo) * nmz_rng_uniform(r));
}

static int make(int k, model *m) {
    nmz_rng r;
    int i, j, V = 11;
    int64_t shape[4];
    memset(m, 0, sizeof *m);
    nmz_rng_seed(&r, 77 + (uint64_t)k, 3);
    switch (k) {
    case Z_DENSE:
        shape[0] = 5;
        if (nmz_net_create(&m->net, 1, shape, 5) != NMZ_OK) return 0;
        nmz_net_add_dense(m->net, 7, NMZ_ACT_TANH, NMZ_INIT_AUTO);
        nmz_net_add_dense(m->net, 3, NMZ_ACT_SOFTMAX, NMZ_INIT_AUTO);
        nmz_net_set_loss(m->net, NMZ_LOSS_CROSS_ENTROPY);
        nmz_net_set_normalization(m->net, NMZ_NORM_ZSCORE);
        break;
    case Z_ACTS:
        shape[0] = 4;
        if (nmz_net_create(&m->net, 1, shape, 6) != NMZ_OK) return 0;
        nmz_net_add_dense(m->net, 6, NMZ_ACT_SIGMOID, NMZ_INIT_AUTO);
        nmz_net_add_dense(m->net, 6, NMZ_ACT_LEAKY_RELU, NMZ_INIT_AUTO);
        nmz_net_add_dense(m->net, 6, NMZ_ACT_GELU, NMZ_INIT_AUTO);
        nmz_net_add_dense(m->net, 5, NMZ_ACT_RELU, NMZ_INIT_AUTO);
        nmz_net_add_dense(m->net, 3, NMZ_ACT_LINEAR, NMZ_INIT_AUTO);
        nmz_net_add(m->net, nmz_layer_activation(NMZ_ACT_SOFTMAX, 0));
        break;
    case Z_CONV:
    case Z_CNN_BIG:
        if (k == Z_CONV)
            shape[0] = 2, shape[1] = 7, shape[2] = 6;
        else
            shape[0] = 1, shape[1] = 28, shape[2] = 28;
        if (nmz_net_create(&m->net, 3, shape, 7) != NMZ_OK) return 0;
        if (k == Z_CONV) {
            nmz_net_add(m->net, nmz_layer_conv2d(3, 3, 3, 1, NMZ_PAD_SAME, NMZ_INIT_AUTO));
            nmz_net_add(m->net, nmz_layer_activation(NMZ_ACT_TANH, 0));
            nmz_net_add(m->net, nmz_layer_maxpool2d(2, 1));
            nmz_net_add(m->net, nmz_layer_conv2d(4, 2, 3, 2, 1, NMZ_INIT_XAVIER));
            nmz_net_add(m->net, nmz_layer_activation(NMZ_ACT_SIGMOID, 0));
        } else {
            nmz_net_add(m->net, nmz_layer_conv2d(8, 3, 3, 1, 0, NMZ_INIT_AUTO));
            nmz_net_add(m->net, nmz_layer_activation(NMZ_ACT_TANH, 0));
            nmz_net_add(m->net, nmz_layer_maxpool2d(2, 0));
            nmz_net_add(m->net, nmz_layer_conv2d(16, 3, 3, 1, 0, NMZ_INIT_AUTO));
            nmz_net_add(m->net, nmz_layer_activation(NMZ_ACT_TANH, 0));
            nmz_net_add(m->net, nmz_layer_maxpool2d(2, 0));
        }
        nmz_net_add(m->net, nmz_layer_flatten());
        nmz_net_add(m->net, nmz_layer_dropout(0.3f));
        nmz_net_add_dense(m->net, 3, NMZ_ACT_SOFTMAX, NMZ_INIT_AUTO);
        nmz_net_set_loss(m->net, NMZ_LOSS_CROSS_ENTROPY);
        break;
    default:
        shape[0] = NMZ_ANY_LENGTH;
        if (nmz_net_create(&m->net, 1, shape, 8 + (uint64_t)k) != NMZ_OK) return 0;
        nmz_net_add(m->net, nmz_layer_embedding(V, k == Z_LLAMA || k == Z_LLAMA2 ? 8 : 6, NMZ_INIT_AUTO));
        if (k == Z_RNN) {
            nmz_net_add(m->net, nmz_layer_rnn(7, NMZ_INIT_AUTO));
            m->carry = 1;
        } else if (k == Z_WIDE) {
            nmz_net_add(m->net, nmz_layer_lstm(260, NMZ_INIT_AUTO, 1.0f));
            nmz_net_add(m->net, nmz_layer_gru(520, NMZ_INIT_AUTO));
            nmz_net_add(m->net, nmz_layer_rnn(1030, NMZ_INIT_AUTO));
            m->carry = 1;
        } else if (k == Z_LSTM) {
            nmz_net_add(m->net, nmz_layer_lstm(5, NMZ_INIT_AUTO, 1.0f));
            nmz_net_add(m->net, nmz_layer_dropout(0.25f));
            nmz_net_add(m->net, nmz_layer_lstm(4, NMZ_INIT_XAVIER, 0.5f));
        } else if (k == Z_GRU) {
            nmz_net_add(m->net, nmz_layer_gru(6, NMZ_INIT_AUTO));
            m->carry = 1;
        } else if (k == Z_LLAMA) {
            add_llama_block(m->net, 4, 2, 0, 0); /* 4 heads of 2 sharing 2 key/value heads; SwiGLU */
        } else if (k == Z_LLAMA2) {
            add_llama_block(m->net, 2, 2, 1, 1); /* 2 heads of 4 with q/k/v biases; GeGLU */
        } else if (k == Z_GPT) {
            nmz_net_add(m->net, nmz_layer_posenc(NMZ_POS_LEARNED, 16));
            nmz_net_add(m->net, nmz_layer_block(2, 0, 12, NMZ_ACT_GELU, 0.2f));
            nmz_net_add(m->net, nmz_layer_layernorm());
            nmz_net_add(m->net, nmz_layer_tied_output(V));
        } else {
            nmz_net_add(m->net, nmz_layer_posenc(NMZ_POS_SINUSOIDAL, 16));
            nmz_net_add(m->net, nmz_layer_layernorm());
            nmz_net_add(m->net, nmz_layer_attention(2, 3));
            nmz_net_add(m->net, nmz_layer_ffn(10, NMZ_ACT_RELU));
            nmz_net_add(m->net, nmz_layer_dense(V, NMZ_INIT_AUTO));
        }
        if (k != Z_GPT && k != Z_PARTS) nmz_net_add(m->net, nmz_layer_dense(V, NMZ_INIT_AUTO));
        nmz_net_add(m->net, nmz_layer_activation(NMZ_ACT_SOFTMAX, 0));
        nmz_net_set_loss(m->net, NMZ_LOSS_CROSS_ENTROPY);
        break;
    }
    if (nmz_net_build(m->net) != NMZ_OK) return 0;
    for (i = 0; k != Z_WIDE && i < nmz_net_layer_count(m->net); i++) { /* wide: tanh would saturate */
        nmz_layer *l = nmz_net_layer(m->net, i);
        for (j = 0; j < nmz_layer_param_count(l); j++) {
            nmz_tensor *v = nmz_layer_param_value(l, j);
            int64_t e;
            for (e = 0; e < v->size; e++) v->data[e] += (float)(0.3 * (2.0 * nmz_rng_uniform(&r) - 1.0));
        }
    }
    if (k >= Z_RNN && k != Z_CNN_BIG) {
        int64_t s3[3] = {3, 6, V};
        int64_t e;
        shape[0] = 3, shape[1] = 6;
        nmz_tensor_init(&m->x, 2, shape);
        nmz_tensor_init(&m->t, 3, s3);
        for (e = 0; e < m->x.size; e++) m->x.data[e] = (float)nmz_rng_below(&r, (uint32_t)V);
        for (e = 0; e < 18; e++) m->t.data[e * V + nmz_rng_below(&r, (uint32_t)V)] = 1.0f;
    } else {
        const nmz_layer *l0 = nmz_net_layer(m->net, 0);
        const int64_t out = nmz_net_output_size(m->net);
        int64_t s2[2];
        int64_t rr;
        shape[0] = 4;
        for (i = 0; i < l0->in_rank; i++) shape[i + 1] = l0->in_shape[i];
        nmz_tensor_init(&m->x, l0->in_rank + 1, shape);
        fill_r(&m->x, &r, -1.0, 2.0);
        s2[0] = 4;
        s2[1] = out;
        nmz_tensor_init(&m->t, 2, s2);
        for (rr = 0; rr < 4; rr++) m->t.data[rr * out + nmz_rng_below(&r, (uint32_t)out)] = 1.0f;
        if (k == Z_DENSE) {
            nmz_dataset *ds = NULL;
            nmz_dataset_create(&ds, 4, 5, 3, m->x.data, m->t.data);
            nmz_net_fit_normalization(m->net, ds);
            nmz_dataset_free(ds);
        }
    }
    return 1;
}

static void unmake(model *m) {
    nmz_net_free(m->net);
    nmz_tensor_free(&m->x);
    nmz_tensor_free(&m->t);
}

typedef struct result {
    double loss;
    float *v;
    size_t n;
} result;

static void push(result *r, const nmz_tensor *t) {
    if (!t || !t->size) return;
    r->v = realloc(r->v, (r->n + t->size) * sizeof *r->v);
    memcpy(r->v + r->n, t->data, t->size * sizeof(float));
    r->n += t->size;
}

/* evaluation mode (dropout off: the GPU draws other masks) */
static int run_pass(int k, const char *backend, result *out) {
    model m;
    const nmz_tensor *y;
    int i, j;
    memset(out, 0, sizeof *out);
    if (nmz_backend_select(backend) != NMZ_OK || !make(k, &m)) return 0;
    if (m.carry) {
        nmz_net_set_carry(m.net, 1);
        if (nmz_net_forward(m.net, &m.x, NULL) != NMZ_OK) return 0;
    }
    if (nmz_net_forward_mode(m.net, &m.x, 0, &y) != NMZ_OK) return 0;
    push(out, y);
    if (nmz_net_backward(m.net, &m.t, &out->loss) != NMZ_OK) return 0;
    for (i = 0; i < nmz_net_layer_count(m.net); i++)
        for (j = 0; j < nmz_layer_param_count(nmz_net_layer(m.net, i)); j++)
            push(out, nmz_layer_param_grad(nmz_net_layer(m.net, i), j));
    push(out, nmz_net_input_grad(m.net));
    unmake(&m);
    nmz_backend_select("cpu");
    return 1;
}

static void test_layers_match_cpu(void) {
    int k;
    for (k = 0; k < Z_COUNT; k++) {
        result a, b;
        double d;
        CHECK_MSG(run_pass(k, "cpu", &a), "%s on the CPU", k_zoo[k]);
        CHECK_MSG(run_pass(k, "cuda", &b), "%s on the GPU: %s", k_zoo[k], nmz_last_error());
        d = rel(a.v, b.v, a.n < b.n ? a.n : b.n);
        CHECK_MSG(a.n == b.n && d < 1e-4 && fabs(a.loss - b.loss) < 1e-5 * (1 + fabs(a.loss)),
                  "%s: GPU vs CPU relative difference %.3g, loss %.9g vs %.9g", k_zoo[k], d, a.loss, b.loss);
        test_note("%-28s %6zu numbers, max rel diff %.1e", k_zoo[k], a.n, d);
        free(a.v);
        free(b.v);
    }
    { /* recurrent layers too wide for the sequence kernels: composed on the GPU */
        result a, b;
        double d;
        CHECK_MSG(run_pass(Z_WIDE, "cpu", &a), "wide recurrent layers on the CPU");
        CHECK_MSG(run_pass(Z_WIDE, "cuda", &b), "wide recurrent layers on the GPU: %s", nmz_last_error());
        d = rel(a.v, b.v, a.n < b.n ? a.n : b.n);
        CHECK_MSG(a.n == b.n && d < 1e-4 && fabs(a.loss - b.loss) < 1e-5 * (1 + fabs(a.loss)),
                  "wide lstm/gru/rnn: GPU vs CPU relative difference %.3g, loss %.9g vs %.9g", d, a.loss, b.loss);
        test_note("%-28s %6zu numbers, max rel diff %.1e", "wide lstm/gru/rnn (composed)", a.n, d);
        free(a.v);
        free(b.v);
    }
}

/* the decoder layers' KV cache: a prefix of 4 positions with the cache on, then one position at a time, gives the
 * outputs of one forward over the whole sequence (on each device), and the GPU's are the CPU's within the models'
 * tolerance; both decoder nets of the zoo (shared key/value heads and SwiGLU; biases and GeGLU) */
static void test_decoder_cache_gpu(void) {
    int variant;
    if (!backends()) return;
    for (variant = 0; variant < 2; variant++) {
        const int k = variant ? Z_LLAMA2 : Z_LLAMA, V = 11, n = 3 * 2 * 11;
        float last[2][2][3 * 2 * 11]; /* [device][one forward | the cache][row, positions 4 and 5, V] */
        double d_cpu, d_gpu, d_dev;
        int dev;
        memset(last, 0, sizeof last);
        for (dev = 0; dev < 2; dev++) {
            const int from[3] = {0, 4, 5}, len[3] = {4, 1, 1};
            model m;
            const nmz_tensor *y = NULL;
            int b, t, step;
            int64_t shape[2];
            nmz_backend_select(dev ? "cuda" : "cpu");
            if (!make(k, &m)) {
                CHECK_MSG(0, "%s: %s", k_zoo[k], nmz_last_error());
                continue;
            }
            CHECK_OK(nmz_net_forward_mode(m.net, &m.x, 0, &y));
            for (b = 0; y && b < 3; b++)
                for (t = 4; t < 6; t++)
                    memcpy(&last[dev][0][(b * 2 + t - 4) * V], y->data + ((size_t)b * 6 + t) * V, V * sizeof(float));
            nmz_net_set_carry(m.net, 1);
            nmz_net_reset_state(m.net);
            for (step = 0; step < 3; step++) {
                nmz_tensor part;
                shape[0] = 3;
                shape[1] = len[step];
                nmz_tensor_init(&part, 2, shape);
                for (b = 0; b < 3; b++)
                    for (t = 0; t < len[step]; t++) part.data[b * len[step] + t] = m.x.data[b * 6 + from[step] + t];
                y = NULL;
                CHECK_OK(nmz_net_forward_mode(m.net, &part, 0, &y));
                for (b = 0; y && step > 0 && b < 3; b++)
                    memcpy(&last[dev][1][(b * 2 + from[step] - 4) * V], y->data + (size_t)b * V, V * sizeof(float));
                nmz_tensor_free(&part);
            }
            unmake(&m);
        }
        nmz_backend_select("cpu");
        d_cpu = rel(last[0][0], last[0][1], (size_t)n);
        d_gpu = rel(last[1][0], last[1][1], (size_t)n);
        d_dev = rel(last[0][1], last[1][1], (size_t)n);
        CHECK_MSG(d_cpu < 1e-5 && d_gpu < 1e-5 && d_dev < 1e-4,
                  "%s: the cache against one forward %.3g (CPU), %.3g (GPU); GPU vs CPU %.3g", k_zoo[k], d_cpu, d_gpu,
                  d_dev);
        test_note("%-28s cache vs one forward: CPU %.1e, GPU %.1e; GPU vs CPU %.1e", k_zoo[k], d_cpu, d_gpu, d_dev);
    }
}

static void test_gradcheck_gpu(void) {
    int k, training;
    for (k = 0; k < Z_COUNT; k++)
        for (training = 0; training < 2; training++) {
            model m;
            nmz_gradcheck_result res;
            memset(&res, 0, sizeof res);
            nmz_backend_select("cuda");
            if (!make(k, &m)) {
                CHECK_MSG(0, "%s: %s", k_zoo[k], nmz_last_error());
                continue;
            }
            if (m.carry) {
                nmz_net_set_carry(m.net, 1);
                CHECK_OK(nmz_net_forward(m.net, &m.x, NULL));
            }
            CHECK_OK(nmz_net_gradcheck_mode(m.net, &m.x, &m.t, 1e-3, 3e-4, 3e-2, training, &res));
            CHECK_MSG(res.failures == 0 && res.checked > 0,
                      "%s (%s): %zu/%zu mismatches; worst layer %d %s[%zu]: %.6g vs %.6g", k_zoo[k],
                      training ? "training" : "evaluation", res.failures, res.checked, res.worst_layer, res.worst_param,
                      res.worst_index, res.worst_analytic, res.worst_numeric);
            if (training)
                test_note("%-28s %5zu grads, max |err| %.2e%s", k_zoo[k], res.checked, res.max_abs_err,
                          res.kinks ? " (kinks skipped)" : "");
            unmake(&m);
        }
    nmz_backend_select("cpu");
}

/* traced numbers on the GPU: the same events, the numbers within float rounding */
static void test_trace_gpu(void) {
    int k;
    for (k = 0; k < Z_COUNT; k++) {
        nmz_trace_recorder *rec[2] = {NULL, NULL};
        int pass;
        for (pass = 0; pass < 2; pass++) {
            model m;
            nmz_train_opts o = nmz_train_defaults();
            nmz_trace_recorder_create(&rec[pass]);
            nmz_backend_select(pass ? "cuda" : "cpu");
            if (!make(k, &m)) break;
            o.optimizer = NMZ_OPT_ADAM;
            nmz_net_set_trace(m.net, nmz_trace_recorder_fn, rec[pass]);
            CHECK_OK(nmz_net_forward_mode(m.net, &m.x, 0, NULL));
            CHECK_OK(nmz_net_backward(m.net, &m.t, NULL));
            CHECK_OK(nmz_net_clip_gradients(m.net, 0.5, NULL, NULL));
            CHECK_OK(nmz_net_optimizer_step(m.net, &o, 0.01f));
            unmake(&m);
        }
        {
            size_t i, n = nmz_trace_recorder_count(rec[0]), bad = 0;
            double worst = 0;
            CHECK_MSG(n > 0 && n == nmz_trace_recorder_count(rec[1]), "%s: %zu events on the CPU, %zu on the GPU",
                      k_zoo[k], n, nmz_trace_recorder_count(rec[1]));
            for (i = 0; i < n && n == nmz_trace_recorder_count(rec[1]); i++) {
                const nmz_trace_event *a = nmz_trace_recorder_get(rec[0], i), *b = nmz_trace_recorder_get(rec[1], i);
                int j;
                bad += a->n_items != b->n_items || strcmp(a->layer_type, b->layer_type) || a->time_step != b->time_step;
                for (j = 0; j < a->n_items && j < b->n_items; j++) {
                    const nmz_tensor *x = a->items[j].t, *y = b->items[j].t;
                    double d;
                    if (!x || !y || x->size != y->size || strcmp(a->items[j].name, b->items[j].name)) {
                        bad++;
                        continue;
                    }
                    /* Adam's Δ = m̂/(√v̂ + ε) is ±η wherever the gradient is
                     * rounding noise (the key bias of attention: exactly 0 in
                     * theory, ~1e-9 in practice), whatever its sign: skipped */
                    if (a->phase == NMZ_TRACE_UPDATE && !strcmp(a->items[j].name, "delta")) continue;
                    d = rel(x->data, y->data, x->size);
                    if (d > 1e-4)
                        test_note("event %zu (%s %s/%s, t %" PRId64
                                  "): item %s differs by %.3g", i, nmz_trace_phase_name(a->phase),
                                  a->layer_type, a->detail, a->time_step, a->items[j].name, d);
                    if (d > worst) worst = d;
                }
            }
            CHECK_MSG(bad == 0 && worst < 1e-4, "%s: traces differ (%zu structural, max rel %.3g)", k_zoo[k], bad, worst);
        }
        nmz_trace_recorder_free(rec[0]);
        nmz_trace_recorder_free(rec[1]);
    }
    nmz_backend_select("cpu");
}

static unsigned long long file_hash(const char *path) {
    FILE *f = fopen(path, "rb");
    unsigned long long h = 14695981039346656037ull;
    int c;
    if (!f) return 0;
    while ((c = fgetc(f)) != EOF) h = (h ^ (unsigned char)c) * 1099511628211ull;
    fclose(f);
    return h;
}

/* a small text model trained on the GPU: twice the same bits; saved there,
 * loaded on the CPU it predicts the same; trained further on the CPU */
static nmz_dataset *names(int n) {
    nmz_dataset *ds = NULL;
    nmz_text_opts to = nmz_text_defaults();
    to.items = 1;
    to.seq_len = 16;
    if (nmz_dataset_load_text(&ds, "examples/names_en.txt", &to) != NMZ_OK) return NULL;
    if (n) nmz_dataset_truncate(ds, n);
    return ds;
}

/* the names as one running text (windows of 16), its first n windows: the limit cuts off the last, padded piece,
 * so nothing is masked and its one-hot rows live on the GPU too (a masked set's are gathered on the host, batch by
 * batch: test_masked_sets_gpu) */
static nmz_dataset *names_running(int n) {
    nmz_dataset *ds = NULL;
    nmz_text_opts to = nmz_text_defaults();
    to.seq_len = 16;
    if (nmz_dataset_load_text(&ds, "examples/names_en.txt", &to) != NMZ_OK) return NULL;
    if (n) nmz_dataset_truncate(ds, n);
    return ds;
}

static nmz_net *text_net(const nmz_dataset *ds, int kind) {
    nmz_net *net = NULL;
    int V = ds->vocab->size;
    int64_t shape[1] = {NMZ_ANY_LENGTH};
    nmz_net_create(&net, 1, shape, 21);
    nmz_net_set_vocab(net, ds->vocab);
    nmz_net_add(net, nmz_layer_embedding(V, 16, NMZ_INIT_AUTO));
    if (kind == 0) {
        nmz_net_add(net, nmz_layer_lstm(24, NMZ_INIT_AUTO, 1.0f));
        nmz_net_add(net, nmz_layer_dropout(0.1f));
        nmz_net_add(net, nmz_layer_gru(16, NMZ_INIT_AUTO));
        nmz_net_add_dense(net, V, NMZ_ACT_SOFTMAX, NMZ_INIT_AUTO);
    } else { /* 1: a transformer; 2: the same without dropout */
        const float rate = kind == 2 ? 0.0f : 0.1f;
        nmz_net_add(net, nmz_layer_posenc(NMZ_POS_LEARNED, 16));
        nmz_net_add(net, nmz_layer_block(4, 0, 0, NMZ_ACT_GELU, rate));
        nmz_net_add(net, nmz_layer_block(4, 0, 0, NMZ_ACT_RELU, rate));
        nmz_net_add(net, nmz_layer_layernorm());
        nmz_net_add(net, nmz_layer_tied_output(V));
        nmz_net_add(net, nmz_layer_activation(NMZ_ACT_SOFTMAX, 0));
    }
    nmz_net_set_loss(net, NMZ_LOSS_CROSS_ENTROPY);
    return net;
}

static nmz_train_opts text_opts(int kind) {
    nmz_train_opts o = nmz_train_defaults();
    o.optimizer = kind ? NMZ_OPT_ADAMW : NMZ_OPT_ADAM;
    o.weight_decay = 0.1f;
    o.learning_rate = 0.01f;
    o.batch_size = 16;
    o.max_epochs = 3;
    o.target_loss = 0;
    o.clip_norm = 1.0f;
    o.val_fraction = 0.2f;
    if (kind) o.schedule = NMZ_SCHED_WARMUP_COSINE, o.warmup_steps = 10;
    return o;
}

static void test_determinism_and_files(void) {
    nmz_dataset *ds = names(600);
    int kind;
    if (!ds) {
        CHECK_MSG(0, "examples/names_en.txt: %s", nmz_last_error());
        return;
    }
    for (kind = 0; kind < 2; kind++) {
        unsigned long long h[2] = {0, 0};
        nmz_train_result r[2];
        int pass;
        for (pass = 0; pass < 2; pass++) {
            nmz_net *net;
            nmz_train_opts o = text_opts(kind);
            nmz_backend_select("cuda");
            net = text_net(ds, kind);
            CHECK_OK(nmz_net_train(net, ds, &o, &r[pass]));
            CHECK_OK(nmz_net_save(net, test_path("gpu_model.nmz")));
            h[pass] = file_hash(test_path("gpu_model.nmz"));
            nmz_net_free(net);
        }
        CHECK_MSG(h[0] && h[0] == h[1], "%s: two GPU runs differ (val %.9g vs %.9g)", kind ? "transformer" : "lstm+gru",
                  r[0].val_loss, r[1].val_loss);
        { /* the file from the GPU, on the CPU: the same predictions */
            nmz_net *net = NULL;
            const nmz_tensor *y;
            float *a;
            size_t n;
            int i;
            int64_t shape[2] = {2, 10};
            nmz_tensor x = NMZ_TENSOR_EMPTY;
            nmz_tensor_init(&x, 2, shape);
            for (i = 0; i < 20; i++) x.data[i] = ds->x[i];
            nmz_backend_select("cpu");
            CHECK_OK(nmz_net_load(&net, test_path("gpu_model.nmz")));
            CHECK_OK(nmz_net_forward(net, &x, &y));
            n = y->size;
            a = hcopy(y->data, n);
            nmz_backend_select("cuda");
            CHECK_OK(nmz_net_forward(net, &x, &y));
            CHECK_MSG(rel(a, y->data, n) < 1e-5, "%s: CPU and GPU predictions of a loaded model differ by %.3g",
                      kind ? "transformer" : "lstm+gru", rel(a, y->data, n));
            { /* and training continues on the CPU, from the GPU's optimizer state */
                nmz_train_opts o = text_opts(kind);
                nmz_train_result tr;
                o.max_epochs = 1;
                nmz_backend_select("cpu");
                CHECK_OK(nmz_net_train(net, ds, &o, &tr));
                CHECK(tr.val_loss < r[0].val_loss + 0.05);
            }
            free(a);
            nmz_tensor_free(&x);
            nmz_net_free(net);
        }
    }
    nmz_dataset_free(ds);
    nmz_backend_select("cpu");
}

/* generation on the GPU: the KV cache gives the window's logits again */
static void test_kv_cache_gpu(void) {
    nmz_net *net = NULL;
    nmz_tensor x = NMZ_TENSOR_EMPTY, x1 = NMZ_TENSOR_EMPTY;
    const nmz_tensor *y;
    int V = 12, i;
    int64_t shape[1] = {NMZ_ANY_LENGTH}, s2[2];
    float *full, *step;
    nmz_rng r;
    nmz_backend_select("cuda");
    nmz_rng_seed(&r, 4, 4);
    nmz_net_create(&net, 1, shape, 5);
    nmz_net_add(net, nmz_layer_embedding(V, 16, NMZ_INIT_AUTO));
    nmz_net_add(net, nmz_layer_posenc(NMZ_POS_LEARNED, 20));
    nmz_net_add(net, nmz_layer_block(4, 0, 0, NMZ_ACT_GELU, 0));
    nmz_net_add(net, nmz_layer_block(2, 0, 0, NMZ_ACT_GELU, 0));
    nmz_net_add(net, nmz_layer_tied_output(V));
    nmz_net_add(net, nmz_layer_activation(NMZ_ACT_SOFTMAX, 0));
    s2[0] = 3, s2[1] = 9;
    nmz_tensor_init(&x, 2, s2);
    for (i = 0; i < 27; i++) x.data[i] = (float)nmz_rng_below(&r, (uint32_t)V);
    CHECK_OK(nmz_net_forward(net, &x, &y)); /* the whole window */
    full = hcopy(y->data, y->size);
    nmz_net_set_carry(net, 1); /* 8 positions, then the 9th from the cache */
    s2[1] = 8;
    {
        nmz_tensor x8 = NMZ_TENSOR_EMPTY;
        nmz_tensor_init(&x8, 2, s2);
        for (i = 0; i < 3; i++) memcpy(x8.data + i * 8, x.data + i * 9, 8 * sizeof(float));
        CHECK_OK(nmz_net_forward(net, &x8, NULL));
        nmz_tensor_free(&x8);
    }
    s2[1] = 1;
    nmz_tensor_init(&x1, 2, s2);
    for (i = 0; i < 3; i++) x1.data[i] = x.data[i * 9 + 8];
    CHECK_OK(nmz_net_forward(net, &x1, &y));
    step = hcopy(y->data, y->size);
    for (i = 0; i < 3; i++) {
        double d = rel(full + ((size_t)i * 9 + 8) * V, step + (size_t)i * V, (size_t)V);
        CHECK_MSG(d < 1e-5, "row %d: cached and recomputed probabilities differ by %.3g", i, d);
    }
    free(full);
    free(step);
    nmz_tensor_free(&x);
    nmz_tensor_free(&x1);
    nmz_net_free(net);
    nmz_backend_select("cpu");
}

static void test_info_and_oom(void) {
    nmz_device_info di;
    nmz_net *net = NULL, *back = NULL;
    nmz_dataset *ds = NULL;
    nmz_train_opts o = nmz_train_defaults();
    nmz_train_result r;
    int i;
    int64_t shape[1] = {1024};
    float *x, *y, y1[10];
    double sum = 0;
    void *big;
    nmz_status s;
    if (!backends()) return;
    CHECK_OK(nmz_backend_select("auto"));
    CHECK_OK(nmz_backend_info(&di));
    CHECK(strcmp(di.backend, "cuda") == 0 && di.device[0] && di.cc_major >= 7 && di.mem_total > ((size_t)1 << 30));
    test_note("%s: %s, compute %d.%d, %.0f MiB, %.0f MiB free, %.1f MiB held by the library", di.backend, di.device,
              di.cc_major, di.cc_minor, di.mem_total / 1048576.0, di.mem_free / 1048576.0, di.mem_used / 1048576.0);
    big = gpu->alloc(gpu, (size_t)64 << 30); /* 64 GB */
    CHECK(big == NULL);
    CHECK(strstr(nmz_last_error(), "smaller batch") != NULL);
    test_note("%s", nmz_last_error());
    /* the device's own free memory counts as well: with a cap above it, an
     * allocation that would leave less than 64 MiB free fails instead of WDDM paging */
    CHECK_OK(nmz_backend_memory_limit(di.mem_total * 2));
    CHECK_OK(nmz_backend_info(&di));
    big = gpu->alloc(gpu, di.mem_free - ((size_t)32 << 20));
    CHECK(big == NULL);
    CHECK(strstr(nmz_last_error(), "stay free") != NULL && strstr(nmz_last_error(), "smaller batch") != NULL);
    test_note("%s", nmz_last_error());
    if (big) gpu->release(gpu, big);
    CHECK_OK(nmz_backend_memory_limit(0));
    CHECK_OK(nmz_backend_info(&di));
    /* fill the device but for 48 MiB, then train with a batch that needs more */
    x = malloc(sizeof(float) * 4096 * 1024);
    y = calloc(4096 * 10, sizeof(float));
    for (i = 0; i < 4096 * 1024; i++) x[i] = (float)(i % 13) * 0.1f;
    for (i = 0; i < 4096; i++) y[i * 10 + i % 10] = 1.0f;
    CHECK_OK(nmz_dataset_create(&ds, 4096, 1024, 10, x, y));
    CHECK_OK(nmz_net_create(&net, 1, shape, 1));
    CHECK_OK(nmz_net_add_dense(net, 4096, NMZ_ACT_RELU, NMZ_INIT_AUTO));
    CHECK_OK(nmz_net_add_dense(net, 10, NMZ_ACT_SOFTMAX, NMZ_INIT_AUTO));
    CHECK_OK(nmz_net_set_loss(net, NMZ_LOSS_CROSS_ENTROPY));
    o.optimizer = NMZ_OPT_ADAM;
    o.learning_rate = 0.001f;
    o.max_epochs = 1;
    o.batch_size = 4096;
    /* the library may use what is free (WDDM would page beyond it); 48 MiB more
     * than it holds now is less than a batch of 4096 needs */
    test_note("memory limit %.0f MiB (free when CUDA started)", di.mem_limit / 1048576.0);
    CHECK(di.mem_limit > 0 && di.mem_limit <= di.mem_total);
    CHECK_OK(nmz_net_save(net, test_path("gpu_cap.nmz")));
    CHECK_OK(nmz_backend_memory_limit(di.mem_used + ((size_t)48 << 20)));
    s = nmz_net_train(net, ds, &o, &r);
    CHECK_STATUS(s, NMZ_ERR_NOMEM);
    CHECK(strstr(nmz_last_error(), "smaller batch") != NULL);
    test_note("training with a batch of 4096: %s", nmz_last_error());
    /* what the host holds is checked against the host's memory, not the GPU's: under a cap below its weights the
     * model's file loads (its weights, 17 MB, are host memory), and predicting on the GPU, where they go, is refused
     * until there is room */
    CHECK_OK(nmz_backend_memory_limit(di.mem_used + ((size_t)4 << 20)));
    s = nmz_net_load(&back, test_path("gpu_cap.nmz"));
    CHECK_MSG(s == NMZ_OK, "loading a 17 MB model under a 4 MiB GPU cap: %s", nmz_last_error());
    if (back) {
        CHECK_STATUS(nmz_net_predict(back, x, y1), NMZ_ERR_NOMEM);
        CHECK(strstr(nmz_last_error(), "the model on the GPU") != NULL);
        test_note("predicting under a 4 MiB cap: %s", nmz_last_error());
        CHECK_OK(nmz_backend_memory_limit(0));
        CHECK_OK(nmz_net_predict(back, x, y1));
        for (i = 0; i < 10; i++) sum += y1[i];
        CHECK_MSG(fabs(sum - 1.0) < 1e-4, "the softmax's outputs sum to %g", sum);
    }
    nmz_net_free(back);
    CHECK_OK(nmz_backend_memory_limit(0));
    CHECK_OK(nmz_net_train(net, ds, &o, &r)); /* room again: the same net trains */
    nmz_net_free(net);
    nmz_dataset_free(ds);
    free(x);
    free(y);
    CHECK_OK(nmz_backend_info(&di));
    test_note("afterwards: %.1f MiB held by the library (at most %.1f MiB)", di.mem_used / 1048576.0,
              di.mem_peak / 1048576.0);
    nmz_backend_select("cpu");
}

/* several nets on the GPU from several threads at once (each thread has
 * its own stream): the same files as one after another; a CPU job beside
 * them is not disturbed either */
typedef struct gpu_job {
    int kind;
    const char *backend;
    char path[600];
    nmz_status status;
    char err[300];
} gpu_job;

static void gpu_job_run(void *arg) {
    gpu_job *j = (gpu_job *)arg;
    nmz_dataset *ds = NULL;
    nmz_net *net = NULL;
    nmz_train_opts o = text_opts(j->kind);
    nmz_train_result r;
    o.max_epochs = 2;
    if ((j->status = nmz_backend_select_thread(j->backend)) == NMZ_OK) {
        ds = names(600);
        net = ds ? text_net(ds, j->kind) : NULL;
        j->status = net ? nmz_net_train(net, ds, &o, &r) : NMZ_ERR_NOMEM;
        if (j->status == NMZ_OK) j->status = nmz_net_save(net, j->path);
    }
    if (j->status != NMZ_OK) snprintf(j->err, sizeof j->err, "%s", nmz_last_error());
    nmz_net_free(net);
    nmz_dataset_free(ds);
    nmz_backend_select_thread(NULL);
}

static void test_concurrent_gpu(void) {
    enum { N = 4 };
    static const int kinds[N] = {0, 1, 1, 0};
    static const char *const devs[N] = {"cuda", "cuda", "cuda", "cpu"};
    gpu_job seq[N], par[N];
    void *args[N];
    int i;
    memset(seq, 0, sizeof seq);
    memset(par, 0, sizeof par);
    for (i = 0; i < N; i++) {
        char name[64];
        seq[i].kind = par[i].kind = kinds[i];
        seq[i].backend = par[i].backend = devs[i];
        snprintf(name, sizeof name, "gpu_seq%d.nmz", i);
        snprintf(seq[i].path, sizeof seq[i].path, "%s", test_path(name));
        snprintf(name, sizeof name, "gpu_par%d.nmz", i);
        snprintf(par[i].path, sizeof par[i].path, "%s", test_path(name));
        args[i] = &par[i];
    }
    for (i = 0; i < N; i++) gpu_job_run(&seq[i]);
    CHECK(test_run_threads(N, gpu_job_run, args));
    for (i = 0; i < N; i++) {
        CHECK_MSG(seq[i].status == NMZ_OK && par[i].status == NMZ_OK, "job %d on %s: %s %s", i, devs[i], seq[i].err,
                  par[i].err);
        CHECK_MSG(file_hash(seq[i].path) && file_hash(seq[i].path) == file_hash(par[i].path),
                  "job %d (%s on %s): trained in parallel, the file differs", i, kinds[i] ? "transformer" : "lstm+gru",
                  devs[i]);
    }
    test_note("3 GPU jobs and 1 CPU job in 4 threads at once: every file identical to the sequential run");
}

/* ------ the time-series and convolution layers and the forecasting losses on the GPU */

enum { TS_CNN, TS_SEQ_LAST, TS_SEQ_MEAN, TS_HEADS, TS_GAUSS, TS_POOL_ONLY, TS_STEPS_ONLY, TS_LAST_ONLY, TS_COUNT };
static const char *const k_ts[TS_COUNT] = {"conv+bn+res(conv,bn)+pool2d", "lstm+bn+last/mse", "proj+mean/huber",
                                           "dense/heads(mse,bce,ce,huber,gauss)", "dense/gauss",
                                           "pool2d max 2x3 + avg 2x1 (alone)", "mean (alone)", "last (alone)"};
static size_t g_ts_ny; /* the outputs' count of the last ts_pass: the first numbers of its result */

static int ts_make(int k, nmz_net **out, nmz_tensor *x, nmz_tensor *t) {
    nmz_net *net = NULL;
    nmz_rng r;
    int B = 4, i, j;
    int64_t shape[3];
    int64_t e;
    *out = NULL;
    nmz_rng_seed(&r, 500 + (uint64_t)k, 9);
    switch (k) {
    case TS_CNN:
    case TS_POOL_ONLY:
        shape[0] = 2, shape[1] = 8, shape[2] = 9;
        if (nmz_net_create(&net, 3, shape, 41) != NMZ_OK) return 0;
        if (k == TS_CNN) {
            nmz_layer *parts[3];
            nmz_net_add(net, nmz_layer_conv2d(4, 3, 3, 1, NMZ_PAD_SAME, NMZ_INIT_AUTO));
            nmz_net_add(net, nmz_layer_batchnorm(0.1f, 1e-5f));
            parts[0] = nmz_layer_conv2d(4, 3, 3, 1, NMZ_PAD_SAME, NMZ_INIT_AUTO);
            parts[1] = nmz_layer_batchnorm(0.2f, 1e-5f);
            parts[2] = nmz_layer_activation(NMZ_ACT_TANH, 0);
            nmz_net_add(net, nmz_layer_residual(3, parts));
        }
        nmz_net_add(net, nmz_layer_pool2d(NMZ_POOL_MAX, 2, 3, 1, 2)); /* overlapping rows: 7 x 4 */
        nmz_net_add(net, nmz_layer_pool2d(NMZ_POOL_AVG, 2, 1, 2, 1)); /* 3 x 4 */
        if (k == TS_CNN) {
            nmz_net_add(net, nmz_layer_flatten());
            nmz_net_add_dense(net, 3, NMZ_ACT_SOFTMAX, NMZ_INIT_AUTO);
            nmz_net_set_loss(net, NMZ_LOSS_CROSS_ENTROPY);
        } else {
            nmz_net_set_loss(net, NMZ_LOSS_MSE);
        }
        break;
    case TS_SEQ_LAST:
    case TS_SEQ_MEAN:
    case TS_STEPS_ONLY:
    case TS_LAST_ONLY:
        shape[0] = 6, shape[1] = 3;
        if (nmz_net_create(&net, 2, shape, 42 + (uint64_t)k) != NMZ_OK) return 0;
        if (k == TS_SEQ_LAST) {
            nmz_net_add(net, nmz_layer_lstm(5, NMZ_INIT_AUTO, 1.0f));
            nmz_net_add(net, nmz_layer_batchnorm(0.1f, 1e-5f));
            nmz_net_add(net, nmz_layer_last_step());
            nmz_net_add_dense(net, 2, NMZ_ACT_LINEAR, NMZ_INIT_AUTO);
            nmz_net_set_loss(net, NMZ_LOSS_MSE);
        } else if (k == TS_SEQ_MEAN) {
            nmz_net_add_dense(net, 8, NMZ_ACT_TANH, NMZ_INIT_AUTO); /* proj:8 */
            nmz_net_add(net, nmz_layer_time_mean());
            nmz_net_add_dense(net, 3, NMZ_ACT_LINEAR, NMZ_INIT_AUTO);
            nmz_net_set_loss(net, NMZ_LOSS_HUBER);
        } else { /* alone: last, or mean */
            nmz_net_add(net, k == TS_LAST_ONLY ? nmz_layer_last_step() : nmz_layer_time_mean());
            nmz_net_set_loss(net, NMZ_LOSS_MSE);
        }
        break;
    default: /* heads, gauss */
        shape[0] = 6;
        if (nmz_net_create(&net, 1, shape, 47 + (uint64_t)k) != NMZ_OK) return 0;
        nmz_net_add_dense(net, 8, NMZ_ACT_TANH, NMZ_INIT_AUTO);
        nmz_net_add_dense(net, k == TS_HEADS ? 9 : 4, NMZ_ACT_LINEAR, NMZ_INIT_AUTO);
        if (nmz_net_set_loss_spec(net, k == TS_HEADS ? "mse:0-1,bce:2:w=0.5,ce:3-5,huber:6:delta=0.5,gauss:7-8" : "gauss") !=
            NMZ_OK)
            return 0;
        break;
    }
    if (nmz_net_build(net) != NMZ_OK) return 0;
    for (i = 0; i < nmz_net_layer_count(net); i++) { /* away from the initial values, the same on both devices */
        nmz_layer *l = nmz_net_layer(net, i);
        for (j = 0; j < nmz_layer_param_count(l); j++) {
            nmz_tensor *v = nmz_layer_param_value(l, j);
            for (e = 0; e < v->size; e++) v->data[e] += (float)(0.2 * (2.0 * nmz_rng_uniform(&r) - 1.0));
        }
    }
    {
        const nmz_layer *l0 = nmz_net_layer(net, 0);
        int64_t tc = nmz_net_target_size(net);
        int64_t s2[2];
        shape[0] = B;
        for (i = 0; i < l0->in_rank; i++) shape[i + 1] = l0->in_shape[i];
        nmz_tensor_init(x, l0->in_rank + 1, shape);
        fill_r(x, &r, -1.5, 1.5);
        if (k >= TS_POOL_ONLY) {
            const nmz_layer *ll = nmz_net_layer(net, nmz_net_layer_count(net) - 1);
            int64_t ts3[4];
            ts3[0] = B;
            for (i = 0; i < ll->out_rank; i++) ts3[i + 1] = ll->out_shape[i];
            nmz_tensor_init(t, ll->out_rank + 1, ts3);
            fill_r(t, &r, -1.0, 1.0);
        } else {
            s2[0] = B;
            s2[1] = tc;
            nmz_tensor_init(t, 2, s2);
            fill_r(t, &r, -1.0, 1.0);
            for (i = 0; i < B; i++) {
                float *tr = t->data + (size_t)i * tc;
                if (k == TS_CNN) {
                    memset(tr, 0, sizeof(float) * (size_t)tc);
                    tr[i % tc] = 1.0f;
                } else if (k == TS_HEADS) { /* 0-1 mse, 2 bce, 3-5 ce (one-hot), 6 huber, 7 gauss mean */
                    tr[2] = (float)(i % 2);
                    tr[3] = tr[4] = tr[5] = 0.0f;
                    tr[3 + i % 3] = 1.0f;
                }
            }
        }
    }
    *out = net;
    return 1;
}

/* y, every parameter gradient, the input gradient, the running statistics of the outer batchnorms */
static int ts_pass(int k, const char *backend, int training, result *out) {
    nmz_net *net;
    nmz_tensor x = NMZ_TENSOR_EMPTY, t = NMZ_TENSOR_EMPTY;
    const nmz_tensor *y;
    int i, j, ok = 0;
    memset(out, 0, sizeof *out);
    if (nmz_backend_select(backend) != NMZ_OK || !ts_make(k, &net, &x, &t)) return 0;
    if (nmz_net_forward_mode(net, &x, training, &y) == NMZ_OK) {
        push(out, y);
        g_ts_ny = y->size;
        if (nmz_net_backward(net, &t, &out->loss) == NMZ_OK) {
            for (i = 0; i < nmz_net_layer_count(net); i++) {
                const float *rm = NULL, *rv = NULL;
                int64_t F = nmz_layer_batchnorm_stats(nmz_net_layer(net, i), &rm, &rv);
                for (j = 0; j < nmz_layer_param_count(nmz_net_layer(net, i)); j++)
                    push(out, nmz_layer_param_grad(nmz_net_layer(net, i), j));
                if (F > 0) {
                    out->v = realloc(out->v, (out->n + 2 * (size_t)F) * sizeof *out->v);
                    memcpy(out->v + out->n, rm, sizeof(float) * (size_t)F);
                    memcpy(out->v + out->n + F, rv, sizeof(float) * (size_t)F);
                    out->n += 2 * (size_t)F;
                }
            }
            push(out, nmz_net_input_grad(net));
            ok = 1;
        }
    }
    nmz_net_free(net);
    nmz_tensor_free(&x);
    nmz_tensor_free(&t);
    nmz_backend_select("cpu");
    return ok;
}

static void test_ts_layers_gpu(void) {
    int k, training;
    for (k = 0; k < TS_COUNT; k++)
        for (training = 1; training >= 0; training--) {
            result a, b;
            double d;
            size_t ny;
            int same_y;
            CHECK_MSG(ts_pass(k, "cpu", training, &a), "%s on the CPU: %s", k_ts[k], nmz_last_error());
            ny = g_ts_ny;
            CHECK_MSG(ts_pass(k, "cuda", training, &b), "%s on the GPU: %s", k_ts[k], nmz_last_error());
            d = rel(a.v, b.v, a.n < b.n ? a.n : b.n);
            same_y = a.n == b.n && ny <= a.n && !memcmp(a.v, b.v, ny * sizeof(float));
            /* the layers alone repeat the host's loops: their outputs bit for bit (the gradient
             * reaching them comes from the GPU's loss kernel, so within rounding) */
            CHECK_MSG(a.n == b.n && a.n > 0 && (k >= TS_POOL_ONLY ? same_y && d < 1e-6 : d < 1e-4) &&
                          fabs(a.loss - b.loss) < 1e-5 * (1 + fabs(a.loss)),
                      "%s (%s): GPU vs CPU relative difference %.3g, outputs %s, loss %.9g vs %.9g", k_ts[k],
                      training ? "training" : "evaluation", d, same_y ? "identical" : "differ", a.loss, b.loss);
            test_note("%-36s %-10s %5zu numbers, max rel diff %.1e%s", k_ts[k], training ? "training" : "evaluation", a.n,
                      d, k >= TS_POOL_ONLY && same_y ? ", outputs bit-identical" : "");
            free(a.v);
            free(b.v);
        }
    for (k = 0; k < TS_POOL_ONLY; k++) /* gradient checks on the GPU, both modes */
        for (training = 0; training < 2; training++) {
            nmz_net *net;
            nmz_tensor x = NMZ_TENSOR_EMPTY, t = NMZ_TENSOR_EMPTY;
            nmz_gradcheck_result res;
            memset(&res, 0, sizeof res);
            nmz_backend_select("cuda");
            if (!ts_make(k, &net, &x, &t)) {
                CHECK_MSG(0, "%s: %s", k_ts[k], nmz_last_error());
                continue;
            }
            /* the step: 1e-3, but 3e-3 through an LSTM into batch statistics, where a float32
             * forward pass on the GPU rounds differently enough to move a 0.003 gradient by 1e-4
             * (the analytic gradients equal the CPU's to 5e-7, the comparison above) */
            CHECK_OK(nmz_net_gradcheck_mode(net, &x, &t, k == TS_SEQ_LAST && training ? 3e-3 : 1e-3, 3e-4, 3e-2, training, &res));
            CHECK_MSG(res.failures == 0 && res.checked > 0, "%s (%s): %zu/%zu mismatches; worst layer %d %s[%zu]: %.6g vs %.6g",
                      k_ts[k], training ? "training" : "evaluation", res.failures, res.checked, res.worst_layer,
                      res.worst_param, res.worst_index, res.worst_analytic, res.worst_numeric);
            test_note("gradcheck %-26s %-10s %5zu grads, max |err| %.2e%s", k_ts[k], training ? "training" : "evaluation",
                      res.checked, res.max_abs_err, res.kinks ? " (kinks skipped)" : "");
            nmz_net_free(net);
            nmz_tensor_free(&x);
            nmz_tensor_free(&t);
        }
    nmz_backend_select("cpu");
}

/* ------ text to image on the GPU: unpatch and the image's mse, the diffusion rows' training and DDIM */

static void quiet_print(const char *text, void *user) {
    (void)text;
    (void)user;
}

/* [6, 8] -> dense 8 -> unpatch k=2 of a 2x4x4 image from position 1; mse (an image's). y, the gradients, dx */
static int unpatch_pass(const char *backend, result *out) {
    nmz_net *net = NULL;
    nmz_tensor x = NMZ_TENSOR_EMPTY, t = NMZ_TENSOR_EMPTY;
    const nmz_tensor *y;
    int i, j, ok = 0;
    int64_t shape[2] = {6, 8}, xs[3] = {3, 6, 8}, ts[4] = {3, 2, 4, 4};
    nmz_rng r;
    memset(out, 0, sizeof *out);
    nmz_rng_seed(&r, 77, 1);
    if (nmz_backend_select(backend) != NMZ_OK || nmz_net_create(&net, 2, shape, 5) != NMZ_OK) return 0;
    nmz_net_add(net, nmz_layer_dense(8, NMZ_INIT_AUTO));
    nmz_net_add(net, nmz_layer_unpatch(2, 2, 4, 4, 1));
    nmz_net_set_loss(net, NMZ_LOSS_MSE);
    nmz_tensor_init(&x, 3, xs);
    nmz_tensor_init(&t, 4, ts);
    fill_r(&x, &r, -1.0, 1.0);
    fill_r(&t, &r, -1.0, 1.0);
    if (nmz_net_build(net) == NMZ_OK && nmz_net_forward_mode(net, &x, 1, &y) == NMZ_OK) {
        push(out, y);
        if (nmz_net_backward(net, &t, &out->loss) == NMZ_OK) {
            for (i = 0; i < nmz_net_layer_count(net); i++)
                for (j = 0; j < nmz_layer_param_count(nmz_net_layer(net, i)); j++) push(out, nmz_layer_param_grad(nmz_net_layer(net, i), j));
            push(out, nmz_net_input_grad(net));
            ok = 1;
        }
    }
    nmz_net_free(net);
    nmz_tensor_free(&x);
    nmz_tensor_free(&t);
    nmz_backend_select("cpu");
    return ok;
}

/* 8 captioned 1x4x4 images (left or right half lit) and their CSV */
static void write_lr_images(const char *csv) {
    FILE *f = fopen(csv, "w");
    int k, i;
    if (!f) return;
    fprintf(f, "image,text\n");
    for (k = 0; k < 8; k++) {
        float px[16];
        char name[32];
        for (i = 0; i < 16; i++) px[i] = (k % 2 ? i % 4 >= 2 : i % 4 < 2) ? 0.9f : 0.1f;
        snprintf(name, sizeof name, "gd%d.png", k);
        nmz_image_save(test_path(name), px, 1, 4, 4);
        fprintf(f, "%s,%s\n", name, k % 2 ? "right" : "left");
    }
    fclose(f);
}

/* the diffusion model of `new` on backend: its data's mse before and after 3 epochs, then DDIM's images */
static int diffusion_run(const char *backend, const char *csv, double *l0, double *l1, float *img) {
    char *argv[] = {"join(", "text", "8", "8:embed", "+", "image", "1x4x4", "8:patch:k=2", ")", "8:attn=full",
                    "1:unpatch:k=2", "1:out", "--diffusion", "--seed", "3"};
    nmz_model_env env;
    nmz_net *net = NULL;
    nmz_dataset *ds = NULL;
    nmz_train_opts to;
    nmz_train_result res;
    nmz_diffuse_opts o = nmz_diffuse_defaults();
    int ok = 0;
    memset(&env, 0, sizeof env);
    env.print = quiet_print;
    if (nmz_backend_select(backend) != NMZ_OK || nmz_model_new((int)(sizeof argv / sizeof argv[0]), argv, &env, &net) != NMZ_OK)
        return 0;
    if (nmz_dataset_load_diffusion(&ds, csv, net, NULL, 4) == NMZ_OK && nmz_net_evaluate(net, ds, l0, NULL) == NMZ_OK) {
        to = *nmz_net_train_config(net);
        to.max_epochs = 3;
        to.batch_size = 4;
        to.val_fraction = 0.0f;
        to.shuffle = 0;
        o.steps = 10;
        o.seed = 9;
        ok = nmz_net_train_val(net, ds, NULL, &to, &res) == NMZ_OK && nmz_net_evaluate(net, ds, l1, NULL) == NMZ_OK &&
             nmz_net_diffuse(net, "left", 2, &o, img) == NMZ_OK;
    }
    nmz_dataset_free(ds);
    nmz_net_free(net);
    nmz_backend_select("cpu");
    return ok;
}

static void test_diffusion_gpu(void) {
    result a, b;
    char csv[512];
    double c0 = 0, c1 = 0, g0 = 0, g1 = 0, d;
    float ci[32], gi[32];
    int k;
    CHECK_MSG(unpatch_pass("cpu", &a), "unpatch on the CPU: %s", nmz_last_error());
    CHECK_MSG(unpatch_pass("cuda", &b), "unpatch on the GPU: %s", nmz_last_error());
    d = rel(a.v, b.v, a.n < b.n ? a.n : b.n);
    CHECK_MSG(a.n == b.n && a.n > 0 && d < 1e-4 && fabs(a.loss - b.loss) < 1e-5 * (1 + fabs(a.loss)),
              "dense+unpatch/mse: GPU vs CPU relative difference %.3g, loss %.9g vs %.9g", d, a.loss, b.loss);
    test_note("dense+unpatch/mse (an image's)   %5zu numbers, max rel diff %.1e", a.n, d);
    free(a.v);
    free(b.v);
    snprintf(csv, sizeof csv, "%s", test_path("gpu_diff.csv"));
    write_lr_images(csv);
    CHECK_MSG(diffusion_run("cpu", csv, &c0, &c1, ci), "diffusion on the CPU: %s", nmz_last_error());
    CHECK_MSG(diffusion_run("cuda", csv, &g0, &g1, gi), "diffusion on the GPU: %s", nmz_last_error());
    /* the same draws on both: the losses within rounding; DDIM's images (10 steps) close */
    CHECK_MSG(fabs(c0 - g0) < 1e-4 * (1 + c0) && fabs(c1 - g1) < 1e-3 * (1 + c1) && c1 < c0,
              "the noise's mse: CPU %.6g -> %.6g, GPU %.6g -> %.6g", c0, c1, g0, g1);
    for (k = 0, d = 0; k < 32; k++)
        if (fabs((double)ci[k] - gi[k]) > d) d = fabs((double)ci[k] - gi[k]);
    CHECK_MSG(d < 1e-2, "DDIM's images: GPU vs CPU differ by up to %.3g", d);
    test_note("diffusion: mse CPU %.4f -> %.4f, GPU %.4f -> %.4f; DDIM images max diff %.1e", c0, c1, g0, g1, d);
    for (k = 0; k < 8; k++) {
        char name[32];
        snprintf(name, sizeof name, "gd%d.png", k);
        remove(test_path(name));
    }
    remove(csv);
}

/* what a thread keeps on the GPU (its stream, cuBLAS handle and buffers) is
 * given back when the thread ends: a server runs a thread per request, and a
 * few MiB left behind per thread filled the card until Windows paged it to
 * the host and every kernel crawled. 500 short-lived threads, 4 at a time,
 * each one prediction on its own net: the device's free memory stays flat. */
typedef struct short_thread {
    int seed;
    nmz_status status;
    char err[300];
} short_thread;

static void short_thread_run(void *arg) {
    short_thread *t = (short_thread *)arg;
    nmz_net *net = NULL;
    int i;
    int64_t shape[1] = {16};
    float x[16], y[4];
    for (i = 0; i < 16; i++) x[i] = 0.1f * (float)(i - t->seed % 7);
    t->status = nmz_backend_select_thread("cuda");
    if (t->status == NMZ_OK) t->status = nmz_net_create(&net, 1, shape, (uint64_t)t->seed);
    if (t->status == NMZ_OK) t->status = nmz_net_add_dense(net, 32, NMZ_ACT_TANH, NMZ_INIT_AUTO);
    if (t->status == NMZ_OK) t->status = nmz_net_add_dense(net, 4, NMZ_ACT_LINEAR, NMZ_INIT_AUTO);
    if (t->status == NMZ_OK) t->status = nmz_net_build(net);
    if (t->status == NMZ_OK) t->status = nmz_net_predict(net, x, y);
    if (t->status != NMZ_OK) snprintf(t->err, sizeof t->err, "%s", nmz_last_error());
    nmz_net_free(net);
    nmz_backend_select_thread(NULL);
}

static void test_thread_state_released(void) {
    enum { WAVE = 4, WAVES = 125 };
    short_thread t[WAVE];
    void *args[WAVE];
    nmz_device_info d0, d1;
    double grew;
    int w, i, bad = 0;
    if (!backends()) return;
    for (i = 0; i < WAVE; i++) args[i] = &t[i];
    /* the first wave starts the device and whatever the driver keeps once */
    for (w = 0; w < 2; w++) {
        memset(t, 0, sizeof t);
        for (i = 0; i < WAVE; i++) t[i].seed = w * WAVE + i + 1;
        CHECK(test_run_threads(WAVE, short_thread_run, args));
    }
    CHECK_OK(nmz_backend_query("cuda", &d0));
    for (w = 0; w < WAVES; w++) {
        memset(t, 0, sizeof t);
        for (i = 0; i < WAVE; i++) t[i].seed = 100 + w * WAVE + i;
        CHECK(test_run_threads(WAVE, short_thread_run, args));
        for (i = 0; i < WAVE; i++)
            if (t[i].status != NMZ_OK && bad++ < 3) CHECK_MSG(0, "thread %d of wave %d: %s", i, w, t[i].err);
    }
    CHECK_OK(nmz_backend_query("cuda", &d1));
    grew = ((double)d0.mem_free - (double)d1.mem_free) / 1048576.0;
    test_note("%d short-lived threads: the device's free memory %.0f -> %.0f MiB (%+.1f MiB, %.3f MiB a thread)",
              WAVE * WAVES, d0.mem_free / 1048576.0, d1.mem_free / 1048576.0, -grew, grew / (WAVE * WAVES));
    /* other programs share the card: 64 MiB of slack, where the leak was 4 GB */
    CHECK_MSG(grew < 64.0, "%.1f MiB of device memory were not given back by %d threads", grew, WAVE * WAVES);
}

/* before a check refuses for the GPU's memory, what nothing uses goes and it looks again: the per-thread states of
 * threads that ended (a server's requests leave theirs, with their buffers), then what the program keeps idle there
 * (nmz_memory_set_reclaim: a server's cached models). A state that a thread holds stays. */
typedef struct gpu_cache {
    int device, calls;
    size_t need, available;
    void *p;
} gpu_cache;

static void gpu_cache_free(int device, size_t need, size_t available, void *user) {
    gpu_cache *c = (gpu_cache *)user;
    c->device = device;
    c->calls++;
    c->need = need;
    c->available = available;
    if (c->p) gpu->release(gpu, c->p);
    c->p = NULL;
}

static void test_reclaim_gpu(void) {
    const size_t MiB = (size_t)1 << 20;
    short_thread t;
    void *args[1];
    gpu_cache c;
    nmz_device_info d1, d2, d3;
    if (!backends()) return;
    memset(&c, 0, sizeof c);
    args[0] = &t;
    /* this thread holds a state; another one computes and ends: its state (cuBLAS's workspace of 4 MiB with the
     * rest) stays for the next thread, held by none */
    memset(&t, 0, sizeof t);
    t.seed = 3;
    short_thread_run(&t);
    CHECK_MSG(t.status == NMZ_OK, "%s", t.err);
    memset(&t, 0, sizeof t);
    t.seed = 5;
    CHECK(test_run_threads(1, short_thread_run, args));
    CHECK_MSG(t.status == NMZ_OK, "%s", t.err);
    CHECK_OK(nmz_backend_select("cuda"));
    CHECK_OK(nmz_backend_query("cuda", &d1));
    CHECK_MSG(d1.thread_states > d1.thread_states_busy && d1.thread_states_busy >= 1, "%d states, %d held",
              d1.thread_states, d1.thread_states_busy);
    /* 8 MiB available under the cap: a pass of 10 MiB fits once the idle states went */
    CHECK_OK(nmz_backend_memory_limit(d1.mem_used + 8 * MiB));
    CHECK_MSG(nmz__memory_check(10 * MiB, "a test's pass") == NMZ_OK, "%s", nmz_last_error());
    CHECK_OK(nmz_backend_query("cuda", &d2));
    test_note("the idle states gave back %.1f MiB (%d of %d states)", (d1.mem_used - d2.mem_used) / (double)MiB,
              d1.thread_states - d2.thread_states, d1.thread_states);
    CHECK(d2.thread_states == d2.thread_states_busy && d2.thread_states_busy == d1.thread_states_busy);
    CHECK(d2.mem_used + 2 * MiB <= d1.mem_used);
    /* the program's cache: given back only when a pass would be refused without it */
    CHECK_OK(nmz_backend_memory_limit(0));
    CHECK((c.p = gpu->alloc(gpu, 16 * MiB)) != NULL);
    CHECK_OK(nmz_backend_query("cuda", &d3));
    CHECK_OK(nmz_backend_memory_limit(d3.mem_used + 8 * MiB));
    nmz_memory_set_reclaim(gpu_cache_free, &c);
    CHECK_OK(nmz__memory_check(4 * MiB, "a test's pass"));
    CHECK(c.calls == 0 && c.p);
    CHECK_MSG(nmz__memory_check(16 * MiB, "a test's pass") == NMZ_OK, "%s", nmz_last_error());
    CHECK(c.calls == 1 && c.device == 1 && c.need == 16 * MiB && c.available < c.need && !c.p);
    CHECK_STATUS(nmz__memory_check(d3.mem_total, "a test's pass"), NMZ_ERR_NOMEM); /* nothing more to give back */
    CHECK(c.calls == 2 && strstr(nmz_last_error(), "the GPU's memory") != NULL);
    nmz_memory_set_reclaim(NULL, NULL);
    if (c.p) gpu->release(gpu, c.p);
    CHECK_OK(nmz_backend_memory_limit(0));
    nmz_backend_select("cpu");
}

/* ------------------------------------------------- cuDNN */

/* convolution shapes for the cuDNN driver: kernels 1, 2×3, 3, 5; strides 1, 2; padding 0, 1, 2, "same";
 * odd and non-square inputs; batches 1 to 6 */
typedef struct cshape {
    int B, C, H, W, F, kh, kw, S, P;
} cshape;
static const cshape k_cshapes[] = {{4, 1, 28, 28, 8, 3, 3, 1, 0}, {3, 2, 7, 6, 3, 3, 3, 1, NMZ_PAD_SAME},
                                   {2, 3, 9, 11, 5, 2, 3, 1, 0},  {5, 4, 13, 13, 6, 5, 5, 2, 2},
                                   {2, 8, 6, 6, 4, 1, 1, 1, 0},   {1, 3, 17, 15, 7, 3, 3, 2, 1},
                                   {6, 16, 8, 8, 16, 3, 3, 1, 1}};
#define N_CSHAPES ((int)(sizeof k_cshapes / sizeof k_cshapes[0]))

/* conv → tanh → conv 1×1 → flatten → dense 3 → softmax/CE on random inputs (the second convolution
 * makes the first's input gradient count) */
static int cmake(const cshape *s, model *m) {
    nmz_rng r;
    int i;
    int64_t shape[3];
    memset(m, 0, sizeof *m);
    nmz_rng_seed(&r, 91 + (uint64_t)s->C * 7 + (uint64_t)s->H, 5);
    shape[0] = s->C, shape[1] = s->H, shape[2] = s->W;
    if (nmz_net_create(&m->net, 3, shape, 13) != NMZ_OK) return 0;
    nmz_net_add(m->net, nmz_layer_conv2d(s->F, s->kh, s->kw, s->S, s->P, NMZ_INIT_AUTO));
    nmz_net_add(m->net, nmz_layer_activation(NMZ_ACT_TANH, 0));
    nmz_net_add(m->net, nmz_layer_conv2d(2, 1, 1, 1, 0, NMZ_INIT_AUTO));
    nmz_net_add(m->net, nmz_layer_flatten());
    nmz_net_add_dense(m->net, 3, NMZ_ACT_SOFTMAX, NMZ_INIT_AUTO);
    nmz_net_set_loss(m->net, NMZ_LOSS_CROSS_ENTROPY);
    {
        int64_t xs[4] = {s->B, s->C, s->H, s->W}, ts[2] = {s->B, 3};
        if (nmz_tensor_init(&m->x, 4, xs) != NMZ_OK || nmz_tensor_init(&m->t, 2, ts) != NMZ_OK) return 0;
    }
    fill_r(&m->x, &r, -1.0, 1.0);
    for (i = 0; i < s->B; i++) m->t.data[i * 3 + i % 3] = 1.0f;
    return 1;
}

/* forward (evaluation) + backward of the shape's net on backend with GPU driver d: outputs, every gradient */
static int cpass(const cshape *s, const char *backend, int d, result *out) {
    model m;
    const nmz_tensor *y;
    int i, j;
    memset(out, 0, sizeof *out);
    if (nmz_backend_select(backend) != NMZ_OK || nmz_gpu_driver_set_thread(d) != NMZ_OK || !cmake(s, &m)) return 0;
    if (nmz_net_forward_mode(m.net, &m.x, 0, &y) != NMZ_OK) return 0;
    push(out, y);
    if (nmz_net_backward(m.net, &m.t, &out->loss) != NMZ_OK) return 0;
    for (i = 0; i < nmz_net_layer_count(m.net); i++)
        for (j = 0; j < nmz_layer_param_count(nmz_net_layer(m.net, i)); j++)
            push(out, nmz_layer_param_grad(nmz_net_layer(m.net, i), j));
    push(out, nmz_net_input_grad(m.net));
    unmake(&m);
    nmz_gpu_driver_set_thread(-1);
    nmz_backend_select("cpu");
    return 1;
}

/* cuDNN here? (a test notes and skips without it: the driver is optional) */
static int cudnn_here(void) {
    nmz_device_info di;
    memset(&di, 0, sizeof di);
    nmz_backend_select("cuda");
    nmz_backend_info(&di);
    nmz_backend_select("cpu");
    if (!di.cudnn[0]) test_note("cuDNN is not available (%s): skipped", di.cudnn_reason);
    else test_note("cuDNN %s", di.cudnn);
    return di.cudnn[0] != 0;
}

static unsigned long long cudnn_calls(void) {
    nmz_device_info di;
    memset(&di, 0, sizeof di);
    nmz_backend_select("cuda");
    nmz_backend_info(&di);
    nmz_backend_select("cpu");
    return di.cudnn_convs;
}

/* the cuDNN driver against the CPU's reference and the native GPU code: the same tolerance as every
 * GPU layer (1e-4 of the largest value, the loss 1e-5), and cuDNN did compute them */
static void test_cudnn_convs(void) {
    int k;
    if (!cudnn_here()) return;
    for (k = 0; k < N_CSHAPES; k++) {
        const cshape *s = &k_cshapes[k];
        result a, b, c;
        double dc, dn;
        unsigned long long before = cudnn_calls();
        CHECK_MSG(cpass(s, "cpu", NMZ_GPU_NATIVE, &a), "shape %d on the CPU", k);
        CHECK_MSG(cpass(s, "cuda", NMZ_GPU_NATIVE, &b), "shape %d on the GPU (native): %s", k, nmz_last_error());
        CHECK_MSG(cpass(s, "cuda", NMZ_GPU_CUDNN, &c), "shape %d on the GPU (cuDNN): %s", k, nmz_last_error());
        dc = rel(a.v, c.v, a.n < c.n ? a.n : c.n);
        dn = rel(b.v, c.v, b.n < c.n ? b.n : c.n);
        CHECK_MSG(a.n == c.n && dc < 1e-4 && fabs(a.loss - c.loss) < 1e-5 * (1 + fabs(a.loss)),
                  "shape %d: cuDNN vs CPU relative difference %.3g, loss %.9g vs %.9g", k, dc, a.loss, c.loss);
        CHECK_MSG(cudnn_calls() >= before + 4, "shape %d: cuDNN computed %llu convolution calls (expected 4)", k,
                  cudnn_calls() - before);
        test_note("%dx%dx%dx%d -> %d %dx%d s%d p%-2d %6zu numbers: cuDNN vs CPU %.1e, vs native GPU %.1e", s->B, s->C, s->H,
                  s->W, s->F, s->kh, s->kw, s->S, s->P, a.n, dc, dn);
        free(a.v), free(b.v), free(c.v);
    }
}

/* the gradient checks with cuDNN computing the convolutions, evaluation and training mode */
static void test_cudnn_gradcheck(void) {
    int k, training;
    if (!cudnn_here()) return;
    for (k = 0; k < N_CSHAPES; k++)
        for (training = 0; training < 2; training++) {
            const cshape *s = &k_cshapes[k];
            model m;
            nmz_gradcheck_result res;
            memset(&res, 0, sizeof res);
            nmz_backend_select("cuda");
            nmz_gpu_driver_set_thread(NMZ_GPU_CUDNN);
            if (!cmake(s, &m)) {
                CHECK_MSG(0, "shape %d: %s", k, nmz_last_error());
                continue;
            }
            CHECK_OK(nmz_net_gradcheck_mode(m.net, &m.x, &m.t, 1e-3, 3e-4, 3e-2, training, &res));
            CHECK_MSG(res.failures == 0 && res.checked > 0, "shape %d (%s): %zu/%zu mismatches; worst layer %d %s[%zu]",
                      k, training ? "training" : "evaluation", res.failures, res.checked, res.worst_layer,
                      res.worst_param, res.worst_index);
            if (training) test_note("shape %d: %5zu grads, max |err| %.2e", k, res.checked, res.max_abs_err);
            unmake(&m);
            nmz_gpu_driver_set_thread(-1);
        }
    nmz_backend_select("cpu");
}

/* two runs of 6 Adam steps with cuDNN: the same weights bit for bit (its deterministic algorithms) */
static void test_cudnn_deterministic(void) {
    const cshape s = {32, 3, 16, 16, 16, 3, 3, 1, 1};
    float *w[2] = {NULL, NULL};
    size_t n[2] = {0, 0};
    int run;
    if (!cudnn_here()) return;
    for (run = 0; run < 2; run++) {
        model m;
        nmz_dataset *ds = NULL;
        nmz_train_opts o = nmz_train_defaults();
        nmz_train_result r;
        int i, j;
        nmz_backend_select("cuda");
        nmz_gpu_driver_set_thread(NMZ_GPU_CUDNN);
        CHECK(cmake(&s, &m));
        CHECK_OK(nmz_dataset_create(&ds, s.B, s.C * s.H * s.W, 3, m.x.data, m.t.data));
        if (ds) {
            ds->sample_rank = 3;
            ds->sample_shape[0] = s.C, ds->sample_shape[1] = s.H, ds->sample_shape[2] = s.W;
        }
        o.optimizer = NMZ_OPT_ADAM;
        o.learning_rate = 0.01f;
        o.batch_size = 8;
        o.max_epochs = 2;
        o.target_loss = 0;
        o.val_fraction = 0;
        o.patience = 0;
        CHECK_OK(nmz_net_train(m.net, ds, &o, &r));
        for (i = 0; i < nmz_net_layer_count(m.net); i++)
            for (j = 0; j < nmz_layer_param_count(nmz_net_layer(m.net, i)); j++) {
                const nmz_tensor *p = nmz_layer_param_value(nmz_net_layer(m.net, i), j);
                w[run] = realloc(w[run], (n[run] + p->size) * sizeof(float));
                memcpy(w[run] + n[run], p->data, p->size * sizeof(float));
                n[run] += p->size;
            }
        nmz_dataset_free(ds);
        unmake(&m);
        nmz_gpu_driver_set_thread(-1);
    }
    CHECK_MSG(n[0] == n[1] && n[0] > 0 && !memcmp(w[0], w[1], n[0] * sizeof(float)),
              "two cuDNN runs give the same %zu weights bit for bit", n[0]);
    test_note("%zu weights after 8 Adam steps: identical in both runs", n[0]);
    free(w[0]), free(w[1]);
    nmz_backend_select("cpu");
}

/* ------------------------------------- graphs of a step */

enum { G_MLP_ADAM, G_MLP_SGD, G_CNN_BN, G_LSTM, G_BLOCK, G_DROPOUT, G_COUNT };
static const char *const k_gname[G_COUNT] = {"mlp (adam)", "mlp (sgd + momentum, step schedule)", "cnn + batchnorm",
                                              "lstm + last (adamw)", "transformer block", "dropout (no graphs)"};

/* the samples gmake makes (56: 7 full batches of 8 per epoch, then none partial) */
static int g_rows = 56;

/* a net of kind k and its data (g_rows samples) */
static int gmake(int k, nmz_net **net, nmz_dataset **ds, nmz_train_opts *o) {
    nmz_rng r;
    int n = g_rows, nin, nout, i;
    int64_t shape[3];
    float *x, *y;
    nmz_rng_seed(&r, 300 + (uint64_t)k, 9);
    *o = nmz_train_defaults();
    o->optimizer = NMZ_OPT_ADAM;
    o->learning_rate = 0.01f;
    o->batch_size = 8;
    o->max_epochs = 3;
    o->target_loss = 0;
    o->val_fraction = 0;
    o->patience = 0;
    switch (k) {
    case G_MLP_ADAM:
    case G_MLP_SGD:
    case G_DROPOUT:
        shape[0] = 10;
        if (nmz_net_create(net, 1, shape, 4) != NMZ_OK) return 0;
        nmz_net_add_dense(*net, 16, NMZ_ACT_TANH, NMZ_INIT_AUTO);
        if (k == G_DROPOUT) nmz_net_add(*net, nmz_layer_dropout(0.2f));
        nmz_net_add_dense(*net, 3, NMZ_ACT_SOFTMAX, NMZ_INIT_AUTO);
        nmz_net_set_loss(*net, NMZ_LOSS_CROSS_ENTROPY);
        if (k == G_MLP_SGD) {
            o->optimizer = NMZ_OPT_SGD;
            o->momentum = 0.9f;
            o->learning_rate = 0.05f;
        }
        nin = 10, nout = 3;
        break;
    case G_CNN_BN:
        shape[0] = 2, shape[1] = 8, shape[2] = 8;
        if (nmz_net_create(net, 3, shape, 4) != NMZ_OK) return 0;
        nmz_net_add(*net, nmz_layer_conv2d(4, 3, 3, 1, 1, NMZ_INIT_AUTO));
        nmz_net_add(*net, nmz_layer_batchnorm(0.1f, 1e-5f));
        nmz_net_add(*net, nmz_layer_activation(NMZ_ACT_RELU, 0));
        nmz_net_add(*net, nmz_layer_maxpool2d(2, 2));
        nmz_net_add(*net, nmz_layer_flatten());
        nmz_net_add_dense(*net, 3, NMZ_ACT_SOFTMAX, NMZ_INIT_AUTO);
        nmz_net_set_loss(*net, NMZ_LOSS_CROSS_ENTROPY);
        nin = 2 * 8 * 8, nout = 3;
        break;
    case G_LSTM:
        shape[0] = 6, shape[1] = 4;
        if (nmz_net_create(net, 2, shape, 4) != NMZ_OK) return 0;
        nmz_net_add(*net, nmz_layer_lstm(8, NMZ_INIT_AUTO, 1.0f));
        nmz_net_add(*net, nmz_layer_last_step());
        nmz_net_add_dense(*net, 2, NMZ_ACT_LINEAR, NMZ_INIT_AUTO);
        nmz_net_set_loss(*net, NMZ_LOSS_MSE);
        o->optimizer = NMZ_OPT_ADAMW;
        o->weight_decay = 0.01f;
        nin = 24, nout = 2;
        break;
    default: /* a Transformer block over 6 steps of 8 */
        shape[0] = 6, shape[1] = 8;
        if (nmz_net_create(net, 2, shape, 4) != NMZ_OK) return 0;
        nmz_net_add(*net, nmz_layer_block(2, 4, 16, NMZ_ACT_GELU, 0.0f));
        nmz_net_add(*net, nmz_layer_time_mean());
        nmz_net_add_dense(*net, 2, NMZ_ACT_LINEAR, NMZ_INIT_AUTO);
        nmz_net_set_loss(*net, NMZ_LOSS_MSE);
        nin = 48, nout = 2;
        break;
    }
    x = malloc((size_t)n * nin * sizeof *x);
    y = calloc((size_t)n * nout, sizeof *y);
    if (!x || !y) return 0;
    for (i = 0; i < n * nin; i++) x[i] = (float)(2.0 * nmz_rng_uniform(&r) - 1.0);
    for (i = 0; i < n; i++) {
        if (nout == 3) y[i * 3 + i % 3] = 1.0f;
        else y[i * 2] = x[i * nin], y[i * 2 + 1] = -x[i * nin + 1];
    }
    if (nmz_dataset_create(ds, n, nin, nout, x, y) != NMZ_OK) return 0;
    free(x), free(y);
    if (k == G_CNN_BN) {
        (*ds)->sample_rank = 3;
        (*ds)->sample_shape[0] = 2, (*ds)->sample_shape[1] = 8, (*ds)->sample_shape[2] = 8;
    } else if (k == G_LSTM || k == G_BLOCK) {
        (*ds)->sample_rank = 2;
        (*ds)->sample_shape[0] = 6, (*ds)->sample_shape[1] = nin / 6;
    }
    return 1;
}

static unsigned long long graph_runs(void) {
    nmz_device_info di;
    memset(&di, 0, sizeof di);
    nmz_backend_select("cuda");
    nmz_backend_info(&di);
    return di.graph_runs;
}

/* every weight (and the batchnorm statistics, the net's step) after 3 epochs, graphs off and on: the same
 * bits; the graphs ran (2 per batch after the first of each epoch); dropout trains without them */
static void test_graphs_bit_identical(void) {
    int k;
    for (k = 0; k < G_COUNT; k++) {
        float *w[2] = {NULL, NULL};
        size_t n[2] = {0, 0};
        int64_t step[2] = {0, 0};
        double loss[2] = {0, 0};
        unsigned long long runs[2] = {0, 0};
        int g;
        for (g = 0; g < 2; g++) {
            nmz_net *net = NULL;
            nmz_dataset *ds = NULL;
            nmz_train_opts o;
            nmz_train_result r;
            unsigned long long before;
            int i, j;
            nmz_cuda_graphs_set(g);
            nmz_backend_select("cuda");
            if (!gmake(k, &net, &ds, &o)) {
                CHECK_MSG(0, "%s: %s", k_gname[k], nmz_last_error());
                break;
            }
            if (k == G_MLP_SGD) {
                o.schedule = NMZ_SCHED_STEP;
                o.step_size = 1;
                o.gamma = 0.5f;
            }
            before = graph_runs();
            nmz_backend_select("cuda");
            CHECK_OK(nmz_net_train(net, ds, &o, &r));
            runs[g] = graph_runs() - before;
            loss[g] = r.loss;
            step[g] = nmz_net_step(net);
            for (i = 0; i < nmz_net_layer_count(net); i++)
                for (j = 0; j < nmz_layer_param_count(nmz_net_layer(net, i)); j++) {
                    const nmz_tensor *p = nmz_layer_param_value(nmz_net_layer(net, i), j);
                    w[g] = realloc(w[g], (n[g] + p->size) * sizeof(float));
                    memcpy(w[g] + n[g], p->data, p->size * sizeof(float));
                    n[g] += p->size;
                }
            nmz_net_free(net);
            nmz_dataset_free(ds);
        }
        CHECK_MSG(n[0] == n[1] && n[0] > 0 && !memcmp(w[0], w[1], n[0] * sizeof(float)) && step[0] == step[1] &&
                      loss[0] == loss[1],
                  "%s: graphs on and off give the same %zu weights bit for bit (loss %.9g vs %.9g, step %" PRId64
                  " vs %" PRId64 ")",
                  k_gname[k], n[0], loss[0], loss[1], step[0], step[1]);
        if (k == G_DROPOUT)
            CHECK_MSG(runs[1] == 0, "%s: no graph ran (%llu)", k_gname[k], runs[1]);
        else /* 7 full batches, 3 epochs: the first of each runs op by op, the other 6 as 2 graphs each */
            CHECK_MSG(runs[0] == 0 && runs[1] == 36, "%s: %llu graph runs with graphs on (expected 36), %llu off",
                      k_gname[k], runs[1], runs[0]);
        test_note("%-36s %5zu weights identical; %llu graph runs", k_gname[k], n[0], runs[1]);
        free(w[0]), free(w[1]);
    }
    nmz_cuda_graphs_set(1);
    nmz_backend_select("cpu");
}

static void set_env(const char *name, const char *value) {
#ifdef _WIN32
    char buf[64];
    snprintf(buf, sizeof buf, "%s=%s", name, value);
    _putenv(buf);
#else
    setenv(name, value, 1);
#endif
}

/* the weights of a net, one after the other (malloc'd; *n of them) */
static float *all_weights(nmz_net *net, size_t *n) {
    float *w = NULL;
    int i, j;
    *n = 0;
    for (i = 0; i < nmz_net_layer_count(net); i++)
        for (j = 0; j < nmz_layer_param_count(nmz_net_layer(net, i)); j++) {
            const nmz_tensor *p = nmz_layer_param_value(nmz_net_layer(net, i), j);
            float *m = realloc(w, (*n + p->size) * sizeof(float));
            if (!m) {
                free(w);
                *n = 0;
                return NULL;
            }
            w = m;
            memcpy(w + *n, p->data, p->size * sizeof(float));
            *n += p->size;
        }
    return w;
}

/* the passes over a set as graphs (the re-evaluation of every epoch, nmz_net_evaluate) give the same bits as op
 * by op: 20 chunks of 256 rows, the first op by op, a group of 8 recorded, the group again, the rest op by op;
 * with an accuracy (cross-entropy) and without (MSE) */
static void test_pass_graphs_identical(void) {
    static const int kinds[] = {G_MLP_ADAM, G_CNN_BN, G_LSTM};
    int i;
    g_rows = 20 * 256;
    for (i = 0; i < 3; i++) {
        int k = kinds[i], g;
        double res[2][4];
        float *w[2] = {NULL, NULL};
        size_t n[2] = {0, 0};
        unsigned long long runs[2] = {0, 0};
        memset(res, 0, sizeof res);
        for (g = 0; g < 2; g++) {
            nmz_net *net = NULL;
            nmz_dataset *ds = NULL;
            nmz_train_opts o;
            nmz_train_result r;
            unsigned long long before;
            nmz_cuda_graphs_set(g);
            nmz_backend_select("cuda");
            if (!gmake(k, &net, &ds, &o)) {
                CHECK_MSG(0, "%s: %s", k_gname[k], nmz_last_error());
                nmz_net_free(net);
                nmz_dataset_free(ds);
                break;
            }
            o.batch_size = 64;
            o.max_epochs = 2;
            before = graph_runs();
            nmz_backend_select("cuda");
            CHECK_OK(nmz_net_train(net, ds, &o, &r));
            res[g][0] = r.loss, res[g][1] = r.accuracy;
            CHECK_OK(nmz_net_evaluate(net, ds, &res[g][2], &res[g][3]));
            runs[g] = graph_runs() - before;
            w[g] = all_weights(net, &n[g]);
            nmz_net_free(net);
            nmz_dataset_free(ds);
        }
        CHECK_MSG(n[0] == n[1] && n[0] > 0 && w[0] && w[1] && !memcmp(w[0], w[1], n[0] * sizeof(float)),
                  "%s: the same %zu weights with the passes' graphs on and off", k_gname[k], n[0]);
        CHECK_MSG(!memcmp(res[0], res[1], sizeof res[0]),
                  "%s: the same losses and accuracies, graphs off and on (re-evaluation %.17g vs %.17g, %.17g vs "
                  "%.17g; nmz_net_evaluate %.17g vs %.17g, %.17g vs %.17g)",
                  k_gname[k], res[0][0], res[1][0], res[0][1], res[1][1], res[0][2], res[1][2], res[0][3], res[1][3]);
        /* the steps': 79 full batches after the first of each epoch, 2 graphs each; the passes': 2 or more each */
        CHECK_MSG(runs[0] == 0 && runs[1] >= 2 * 79 * 2 + 2 * 2,
                  "%s: %llu graph runs with graphs on (expected the steps' 316 and the passes'), %llu off", k_gname[k],
                  runs[1], runs[0]);
        test_note("%-36s re-evaluation %.9g (accuracy %.4g): the same bits; %llu graph runs", k_gname[k], res[1][0],
                  res[1][1], runs[1]);
        free(w[0]), free(w[1]);
    }
    g_rows = 56;
    nmz_cuda_graphs_set(1);
    nmz_backend_select("cpu");
}

/* a loss that is not finite (an infinite target in the 5th batch) ends the run at once, with the same message and
 * the same net (weights, running statistics, optimizer state, step: the saved file's bytes) whether every step
 * waits (graphs off; graphs on with NMZ_STEP_QUEUE=0) or the steps are queued; that batch is no step (the net's step
 * 4); for Adam, SGD with momentum and batch normalization */
static void test_step_queue_nonfinite(void) {
    static const int kinds[] = {G_MLP_ADAM, G_MLP_SGD, G_CNN_BN};
    int i;
    for (i = 0; i < 3; i++) {
        int k = kinds[i], m;
        unsigned long long h[3] = {0, 0, 0};
        char msg[3][200];
        int64_t step[3] = {0, 0, 0};
        nmz_status st[3] = {NMZ_OK, NMZ_OK, NMZ_OK};
        for (m = 0; m < 3; m++) { /* 0: graphs off; 1: graphs on, every step waits; 2: queued */
            nmz_net *net = NULL;
            nmz_dataset *ds = NULL;
            nmz_train_opts o;
            nmz_train_result r;
            char name[40];
            msg[m][0] = 0;
            nmz_cuda_graphs_set(m > 0);
            set_env("NMZ_STEP_QUEUE", m == 1 ? "0" : "1");
            nmz_backend_select("cuda");
            if (!gmake(k, &net, &ds, &o)) {
                CHECK_MSG(0, "%s: %s", k_gname[k], nmz_last_error());
                nmz_net_free(net);
                nmz_dataset_free(ds);
                break;
            }
            o.shuffle = 0;
            ds->y[(size_t)(4 * 8 + 3) * ds->n_outputs] = INFINITY; /* a target of the 5th batch */
            st[m] = nmz_net_train(net, ds, &o, &r);
            snprintf(msg[m], sizeof msg[m], "%s", nmz_last_error());
            step[m] = nmz_net_step(net);
            snprintf(name, sizeof name, "gpu_nonfinite_%d.nmz", m);
            CHECK_OK(nmz_net_save(net, test_path(name)));
            h[m] = file_hash(test_path(name));
            nmz_net_free(net);
            nmz_dataset_free(ds);
        }
        CHECK_MSG(st[0] == NMZ_ERR_NUMERIC && st[1] == st[0] && st[2] == st[0], "%s: NMZ_ERR_NUMERIC each time (%d %d %d)",
                  k_gname[k], (int)st[0], (int)st[1], (int)st[2]);
        CHECK_MSG(!strcmp(msg[0], msg[1]) && !strcmp(msg[0], msg[2]), "%s: the same message: \"%s\" | \"%s\" | \"%s\"",
                  k_gname[k], msg[0], msg[1], msg[2]);
        CHECK_MSG(step[0] == 4 && step[1] == 4 && step[2] == 4, "%s: the net's step 4 each time (%" PRId64
                                                                " %" PRId64 " %" PRId64 ")",
                  k_gname[k], step[0], step[1], step[2]);
        CHECK_MSG(h[0] && h[1] == h[0] && h[2] == h[0], "%s: the same saved net, byte for byte (%llx %llx %llx)",
                  k_gname[k], h[0], h[1], h[2]);
        test_note("%-36s stopped at the 5th batch: \"%s\"", k_gname[k], msg[2]);
    }
    set_env("NMZ_STEP_QUEUE", "1");
    nmz_cuda_graphs_set(1);
    nmz_backend_select("cpu");
}

typedef struct batch_log {
    int n, stop_epoch;
    int64_t stop_batch;
    int epoch[32];
    int64_t batch[32];
    double loss[32];
    float lr[32];
} batch_log;

static int log_batch(const nmz_batch_info *bi, void *user) {
    batch_log *l = user;
    if (l->n < 32) {
        l->epoch[l->n] = bi->epoch, l->batch[l->n] = bi->batch;
        l->loss[l->n] = bi->loss, l->lr[l->n] = bi->learning_rate;
        l->n++;
    }
    return bi->epoch == l->stop_epoch && bi->batch == l->stop_batch;
}

static int same_batches(const batch_log *a, const batch_log *b, int n) {
    return !memcmp(a->epoch, b->epoch, n * sizeof *a->epoch) && !memcmp(a->batch, b->batch, n * sizeof *a->batch) &&
           !memcmp(a->loss, b->loss, n * sizeof(double)) && !memcmp(a->lr, b->lr, n * sizeof(float));
}

/* the batch callbacks with the steps queued: the same calls, in order, with the same losses and learning rates;
 * one that asks to stop ends the run after the step queued behind it, which has run (the net as when the steps
 * wait and the stop comes one batch later) */
static void test_step_queue_callbacks(void) {
    batch_log L[4];
    unsigned long long h[4] = {0, 0, 0, 0};
    int64_t step[4] = {0, 0, 0, 0};
    int m;
    memset(L, 0, sizeof L);
    for (m = 0; m < 4; m++) { /* 0, 1: graphs off, queued; 2: queued, stop at epoch 2's 4th batch; 3: off, at its 5th */
        nmz_net *net = NULL;
        nmz_dataset *ds = NULL;
        nmz_train_opts o;
        nmz_train_result r;
        char name[40];
        nmz_cuda_graphs_set(m == 1 || m == 2);
        nmz_backend_select("cuda");
        if (!gmake(G_MLP_SGD, &net, &ds, &o)) {
            CHECK_MSG(0, "%s", nmz_last_error());
            nmz_net_free(net);
            nmz_dataset_free(ds);
            break;
        }
        o.schedule = NMZ_SCHED_STEP;
        o.step_size = 1;
        o.gamma = 0.5f;
        o.on_batch = log_batch;
        o.user = &L[m];
        L[m].stop_epoch = m >= 2 ? 2 : 0;
        L[m].stop_batch = m == 2 ? 4 : 5;
        CHECK_OK(nmz_net_train(net, ds, &o, &r));
        step[m] = nmz_net_step(net);
        snprintf(name, sizeof name, "gpu_callbacks_%d.nmz", m);
        CHECK_OK(nmz_net_save(net, test_path(name)));
        h[m] = file_hash(test_path(name));
        nmz_net_free(net);
        nmz_dataset_free(ds);
    }
    CHECK_MSG(L[0].n == 21 && L[1].n == 21 && same_batches(&L[0], &L[1], 21) && h[0] && h[1] == h[0],
              "21 callbacks each, the same in the same order (%d, %d), the same net", L[0].n, L[1].n);
    CHECK_MSG(L[2].n == 11 && same_batches(&L[0], &L[2], 11) && step[2] == 12,
              "queued, a stop at epoch 2's 4th batch: 11 callbacks (%d), 12 steps (%" PRId64 ")", L[2].n, step[2]);
    CHECK_MSG(L[3].n == 12 && step[3] == 12 && h[2] && h[3] == h[2],
              "the net as when the steps wait and the stop comes at the 5th batch (%d callbacks, %" PRId64
              " steps)", L[3].n,
              step[3]);
    nmz_cuda_graphs_set(1);
    nmz_backend_select("cpu");
}

/* the most device memory the library held at the end of a batch */
static int most_used(const nmz_batch_info *bi, void *user) {
    nmz_device_info di;
    (void)bi;
    memset(&di, 0, sizeof di);
    nmz_backend_info(&di);
    if (di.mem_used > *(size_t *)user) *(size_t *)user = di.mem_used;
    return 0;
}

/* class ids as the cross-entropy targets give the same bits as the one-hot rows (training
 * and evaluation, graphs on and off, with and without dropout), with less memory held while training; the
 * backward buffers in the shared workspace keep the stacked blocks' numbers. A running text without padding:
 * both kinds of targets live on the GPU */
static void test_class_ids_and_workspace(void) {
    nmz_dataset *ds = names_running(600);
    int kind;
    if (!ds) {
        CHECK_MSG(0, "examples/names_en.txt: %s", nmz_last_error());
        return;
    }
    for (kind = 0; kind < 4; kind++) { /* bit 0: dropout off; bit 1: graphs off */
        float *w[2] = {NULL, NULL};
        size_t n[2] = {0, 0};
        nmz_train_result r[2];
        size_t used[2] = {0, 0};
        int ids;
        nmz_cuda_graphs_set(!(kind & 2));
        for (ids = 0; ids < 2; ids++) {
            nmz_net *net;
            nmz_train_opts o = text_opts(1);
            int i, j;
            set_env("NMZ_CE_IDS", ids ? "1" : "0");
            nmz_backend_select("cuda");
            net = text_net(ds, kind & 1 ? 2 : 1); /* 2: the blocks without dropout (no masks, no copies) */
            o.on_batch = most_used;
            o.user = &used[ids];
            CHECK_OK(nmz_net_train(net, ds, &o, &r[ids]));
            for (i = 0; i < nmz_net_layer_count(net); i++)
                for (j = 0; j < nmz_layer_param_count(nmz_net_layer(net, i)); j++) {
                    const nmz_tensor *p = nmz_layer_param_value(nmz_net_layer(net, i), j);
                    w[ids] = realloc(w[ids], (n[ids] + p->size) * sizeof(float));
                    memcpy(w[ids] + n[ids], p->data, p->size * sizeof(float));
                    n[ids] += p->size;
                }
            nmz_net_free(net);
        }
        CHECK_MSG(n[0] == n[1] && n[0] > 0 && !memcmp(w[0], w[1], n[0] * sizeof(float)) && r[0].loss == r[1].loss &&
                      r[0].val_loss == r[1].val_loss && r[0].accuracy == r[1].accuracy &&
                      r[0].val_accuracy == r[1].val_accuracy,
                  "kind %d: class ids and one-hot rows give the same %zu weights bit for bit (val loss %.9g vs %.9g, "
                  "accuracy %.9g vs %.9g)",
                  kind, n[0], r[0].val_loss, r[1].val_loss, r[0].accuracy, r[1].accuracy);
        CHECK_MSG(used[1] < used[0], "kind %d: class ids hold less device memory while training (%zu vs %zu bytes)",
                  kind, used[1], used[0]);
        test_note("%s, graphs %s: %zu weights identical; %zu bytes held while training (one-hot %zu)",
                  kind & 1 ? "no dropout " : "dropout 0.1", kind & 2 ? "off" : "on ", n[0], used[1], used[0]);
        free(w[0]), free(w[1]);
    }
    set_env("NMZ_CE_IDS", "1");
    nmz_cuda_graphs_set(1);
    nmz_backend_select("cpu");
    nmz_dataset_free(ds);
}


/* sets with padded positions live on the GPU with class ids, their mask with them: one item per line (padded to
 * the longest), CSV rows (input,output: only the output counted) and a running text whose last piece is padded.
 * On the GPU an evaluation's loss and accuracy and the first batch's loss are the CPU's, and a few epochs end
 * where the CPU's end, within the models' tolerance; graphs on and off give the same weights bit for bit; the
 * one-hot rows gathered on the host (NMZ_CE_IDS=0) give the same numbers within rounding. The running text has
 * 300 characters, so its one-hot batches would outweigh the set itself: with class ids the GPU holds less */
static nmz_dataset *masked_set(int kind) {
    nmz_dataset *ds = NULL;
    nmz_text_opts to = nmz_text_defaults();
    const char *p = test_path(kind == 1 ? "gpu_masked.csv" : "gpu_masked.txt");
    FILE *f;
    int i;
    to.seq_len = 16;
    if (kind == 0) { /* one name per line */
        to.items = 1;
        if (nmz_dataset_load_text(&ds, "examples/names_en.txt", &to) != NMZ_OK) return NULL;
        nmz_dataset_truncate(ds, 600);
        return ds;
    }
    if (!(f = fopen(p, "wb"))) return NULL;
    if (kind == 1) { /* CSV rows: a sum and its value */
        fputs("input,output\n", f);
        for (i = 0; i < 400; i++) fprintf(f, "%d+%d,%d\n", i % 23, i % 17, i % 23 + i % 17);
    } else { /* a running text of 3,001 characters (300 of them, U+0400 …): 187 windows of 16 and a last piece of
              * 8, padded */
        for (i = 0; i < 3001; i++) {
            unsigned c = 0x400u + (unsigned)((i * 7 + i / 22) % 300);
            fputc((int)(0xC0u | (c >> 6)), f);
            fputc((int)(0x80u | (c & 0x3Fu)), f);
        }
    }
    fclose(f);
    if (kind == 1 ? nmz_dataset_load_text_csv(&ds, p, &to) != NMZ_OK : nmz_dataset_load_text(&ds, p, &to) != NMZ_OK)
        return NULL;
    return ds;
}

typedef struct batches_seen {
    double first;   /* the first batch's loss */
    size_t used;    /* the most device memory held at the end of a batch */
} batches_seen;

static int on_batch_seen(const nmz_batch_info *bi, void *user) {
    batches_seen *b = (batches_seen *)user;
    if (bi->epoch == 1 && bi->batch == 1) b->first = bi->loss; /* before any step */
    return most_used(bi, &b->used);
}

static void test_masked_sets_gpu(void) {
    static const char *what[3] = {"items", "CSV rows", "running text"};
    static const char *how[4] = {"CPU", "GPU", "GPU, graphs off", "GPU, one-hot rows"};
    int kind;
    for (kind = 0; kind < 3; kind++) {
        nmz_dataset *ds = masked_set(kind);
        double L[4], A[4];
        batches_seen seen[4];
        nmz_train_result r[4];
        float *w[4] = {NULL, NULL, NULL, NULL};
        size_t n[4] = {0, 0, 0, 0};
        int run;
        if (!ds) {
            CHECK_MSG(0, "%s: %s", what[kind], nmz_last_error());
            continue;
        }
        CHECK_MSG(ds->masked == 1 && ds->y_index == 1, "%s: masked %d", what[kind], ds->masked);
        for (run = 0; run < 4; run++) { /* the CPU; the GPU; graphs off; one-hot rows (gathered on the host) */
            nmz_net *net;
            nmz_train_opts o = text_opts(1);
            nmz_backend_select(run ? "cuda" : "cpu");
            nmz_cuda_graphs_set(run != 2);
            set_env("NMZ_CE_IDS", run == 3 ? "0" : "1");
            net = text_net(ds, 2); /* no dropout: the runs draw nothing */
            o.clip_norm = 0.0f;    /* (a step with clipping is not a graph) */
            o.val_fraction = kind == 2 ? 0.0f : 0.2f; /* the running text's padded piece trains */
            o.on_batch = on_batch_seen;
            o.user = &seen[run];
            seen[run].first = NAN;
            seen[run].used = 0;
            CHECK_OK(nmz_net_evaluate(net, ds, &L[run], &A[run]));
            CHECK_OK(nmz_net_train(net, ds, &o, &r[run]));
            w[run] = all_weights(net, &n[run]);
            nmz_net_free(net);
        }
        for (run = 1; run < 4; run++) {
            const double tl = 1e-5 * (1 + fabs(L[0])), te = 2e-3 * (1 + fabs(r[0].loss));
            CHECK_MSG(fabs(L[run] - L[0]) <= tl && fabs(A[run] - A[0]) <= 0.005 &&
                          fabs(seen[run].first - seen[0].first) <= tl,
                      "%s, %s: evaluation %.9g / %.5f, first batch %.9g; the CPU's %.9g / %.5f, %.9g", what[kind],
                      how[run], L[run], A[run], seen[run].first, L[0], A[0], seen[0].first);
            CHECK_MSG(fabs(r[run].loss - r[0].loss) <= te &&
                          (kind == 2 || fabs(r[run].val_loss - r[0].val_loss) <= 2e-3 * (1 + fabs(r[0].val_loss))),
                      "%s, %s: after %d epochs loss %.6f, val %.6f; the CPU's %.6f, %.6f", what[kind], how[run],
                      r[run].epochs, r[run].loss, r[run].val_loss, r[0].loss, r[0].val_loss);
        }
        CHECK_MSG(n[1] == n[2] && n[1] > 0 && !memcmp(w[1], w[2], n[1] * sizeof(float)) && r[1].loss == r[2].loss &&
                      (kind == 2 || r[1].val_loss == r[2].val_loss) && r[1].accuracy == r[2].accuracy,
                  "%s: graphs on and off give the same %zu weights bit for bit (loss %.9g vs %.9g)", what[kind], n[1],
                  r[1].loss, r[2].loss);
        if (kind == 2)
            CHECK_MSG(seen[1].used < seen[3].used, "%s: class ids hold less device memory (%zu vs %zu bytes)",
                      what[kind], seen[1].used, seen[3].used);
        test_note("%-12s %4" PRId64
                  " sequences: loss %.4f -> %.4f (CPU), %.4f (GPU), %.4f (one-hot); weights %.2g apart; "
                  "%zu bytes held (one-hot %zu)",
                  what[kind], ds->n_samples, L[0], r[0].loss, r[1].loss, r[3].loss,
                  n[0] == n[1] ? rel(w[0], w[1], n[0]) : NAN, seen[1].used, seen[3].used);
        for (run = 0; run < 4; run++) free(w[run]);
        nmz_dataset_free(ds);
    }
    set_env("NMZ_CE_IDS", "1");
    nmz_cuda_graphs_set(1);
    nmz_backend_select("cpu");
}


/* a lazy dataset's windows cut on the GPU (window_rows) are the floats the host cuts, so training
 * on them gives the weights of the same windows made at once, bit for bit, and of the windows cut on the host
 * (NMZ_LAZY_DEVICE=0); with graphs and without; every scaling (min-max with a range and a scale-only column,
 * z-score with a column of window ends, last with a stride, none), a float64 column, two series. And the
 * training on the CPU gives the same weights within the models' tolerance, 1e-4 */
static nmz_net *lazy_gpu_net(int window, int ni) {
    nmz_net *n = NULL;
    int64_t shape[2];
    nmz_train_opts *o;
    shape[0] = window;
    shape[1] = ni;
    if (nmz_net_create(&n, 2, shape, 9) != NMZ_OK) return NULL;
    nmz_net_add(n, nmz_layer_flatten());
    nmz_net_add_dense(n, 6, NMZ_ACT_TANH, NMZ_INIT_AUTO);
    nmz_net_add_dense(n, 1, NMZ_ACT_LINEAR, NMZ_INIT_AUTO);
    nmz_net_set_loss(n, NMZ_LOSS_MSE);
    o = nmz_net_train_config(n);
    o->max_epochs = 3;
    o->batch_size = 7;
    o->learning_rate = 0.01f;
    o->shuffle = 1;
    o->val_fraction = 0.2f;
    o->target_loss = 0.0;
    return n;
}

static void test_lazy_windows_gpu(void) {
    FILE *f;
    nmz_table *t = NULL;
    int r, cfg;
    if (!backends()) return;
    if (!(f = fopen(test_path("t_lazy_gpu.csv"), "w"))) return;
    fprintf(f, "sym,price,f1,f2,atr,end,y\n");
    for (r = 0; r < 400; r++) { /* two series; price needs float64 (2650.123...) */
        double p = 2650.0 + 0.123 * r + ((r * 37) % 11) * 0.5;
        fprintf(f, "%s,%.3f,%g,%g,%g,%d,%g\n", r < 230 ? "A" : "B", p, (double)((r * 13) % 17) - 8.0, sin(r * 0.1),
                0.5 + (r % 5) * 0.25, r % 3 != 1, cos(r * 0.07) * 3.0 + p * 0.001);
    }
    fclose(f);
    CHECK_OK(nmz_table_load(&t, test_path("t_lazy_gpu.csv"), NULL));
    if (!t) return;
    for (cfg = 0; cfg < 4; cfg++) {
        nmz_select sel = nmz_select_defaults();
        nmz_window_opts w = nmz_window_defaults();
        nmz_dataset *a = NULL, *b = NULL;
        float *wt[6] = {NULL, NULL, NULL, NULL, NULL, NULL};
        size_t n[6] = {0, 0, 0, 0, 0, 0};
        nmz_train_result res[6];
        int run, same = 1;
        double cpu_rel = 1.0;
        sel.inputs = "price,f1,f2,atr";
        sel.targets = "y";
        w.window = 12;
        w.series = "sym";
        if (cfg == 0) {
            w.scale = NMZ_WSCALE_MINMAX;
            w.has_range = 1;
            w.range_lo = -1.0;
            w.range_hi = 1.0;
            w.scale_columns = "price";
            w.scale_only = "atr";
        } else if (cfg == 1) {
            w.scale = NMZ_WSCALE_ZSCORE;
            w.scale_columns = "price,f1";
            w.rows = "end";
        } else if (cfg == 2) {
            w.scale = NMZ_WSCALE_LAST;
            w.scale_ref = "price";
            w.scale_columns = "price";
            w.stride = 3;
        }
        CHECK_OK(nmz_table_windows(t, &sel, &w, &a));
        w.lazy = 1;
        CHECK_OK(nmz_table_windows(t, &sel, &w, &b));
        if (!a || !b) {
            nmz_dataset_free(a);
            nmz_dataset_free(b);
            continue;
        }
        /* 0: made at once; 1: lazy, cut on the GPU; 2: lazy, cut on the host; 3: lazy, cut on the GPU, no graphs;
         * 4: lazy, on the CPU; 5: lazy, cut on the GPU, its scales kept beforehand (nmz_dataset_window_scales) */
        for (run = 0; run < 6; run++) {
            nmz_net *net;
            int i, j;
            if (run == 5) {
                size_t bytes = nmz_dataset_bytes(b), bytes_a = nmz_dataset_bytes(a);
                CHECK_OK(nmz_dataset_window_scales(b));
                CHECK_OK(nmz_dataset_window_scales(b)); /* kept already: nothing */
                CHECK_OK(nmz_dataset_window_scales(a)); /* not lazy: nothing */
                CHECK_MSG(nmz_dataset_bytes(b) == bytes + 16 * (size_t)b->n_samples && nmz_dataset_bytes(a) == bytes_a,
                          "the kept scales are counted: %zu -> %zu bytes for %" PRId64
                          " windows", bytes, nmz_dataset_bytes(b),
                          b->n_samples);
            }
            set_env("NMZ_LAZY_DEVICE", run == 2 ? "0" : "1");
            nmz_cuda_graphs_set(run != 3);
            nmz_backend_select(run == 4 ? "cpu" : "cuda");
            if (!(net = lazy_gpu_net(12, 4))) break;
            CHECK_OK(nmz_net_train(net, run ? b : a, NULL, &res[run]));
            for (i = 0; i < nmz_net_layer_count(net); i++)
                for (j = 0; j < nmz_layer_param_count(nmz_net_layer(net, i)); j++) {
                    const nmz_tensor *p = nmz_layer_param_value(nmz_net_layer(net, i), j);
                    wt[run] = realloc(wt[run], (n[run] + p->size) * sizeof(float));
                    memcpy(wt[run] + n[run], p->data, p->size * sizeof(float));
                    n[run] += p->size;
                }
            nmz_net_free(net);
        }
        /* the weights of all four; the losses too where the set is resident (cut on the GPU): the host's cut
         * evaluates in chunks of 256 rows, not of the batch, so its losses are summed in another order */
        for (run = 1; run < 6; run++)
            if (run != 4 && !(n[run] == n[0] && n[0] > 0 && wt[run] && !memcmp(wt[0], wt[run], n[0] * sizeof(float)) &&
                  (run == 2 || (res[run].loss == res[0].loss && res[run].val_loss == res[0].val_loss))))
                same = 0;
        CHECK_MSG(same,
                  "configuration %d: the windows cut on the GPU train other weights (val loss %.9g / %.9g / %.9g / %.9g / %.9g)",
                  cfg, res[0].val_loss, res[1].val_loss, res[2].val_loss, res[3].val_loss, res[5].val_loss);
        if (n[4] == n[1] && wt[4] && wt[1]) cpu_rel = rel(wt[4], wt[1], n[1]);
        CHECK_MSG(cpu_rel <= 1e-4, "configuration %d: the CPU's weights differ by %.3g of the largest", cfg, cpu_rel);
        test_note("configuration %d: %zu weights identical (made at once, cut on the GPU, on the host, no graphs, scales "
                  "kept); the CPU's within %.2g", cfg, n[0], cpu_rel);
        for (run = 0; run < 6; run++) free(wt[run]);
        nmz_dataset_free(a);
        nmz_dataset_free(b);
    }
    set_env("NMZ_LAZY_DEVICE", "1");
    nmz_cuda_graphs_set(1);
    nmz_backend_select("cpu");
    nmz_table_free(t);
}

/* nmz_net_predict_dataset on the GPU: a lazy dataset's windows cut on the device, the same windows made at once
 * (uploaded once), and the windows cut on the host (NMZ_LAZY_DEVICE=0) give the outputs of nmz_net_predict_batch
 * on the host-cut inputs, bit for bit (the same chunks of 256 rows); the CPU's within 1e-5. Three blocks of
 * 16,384 rows and a last chunk shorter than 256; a float64 column, z-scored windows, two series. */
static double pd_now(void) {
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return (double)ts.tv_sec + ts.tv_nsec * 1e-9;
}

static void test_predict_dataset_gpu(void) {
    FILE *f;
    nmz_table *t = NULL;
    nmz_select sel = nmz_select_defaults();
    nmz_window_opts w = nmz_window_defaults();
    nmz_dataset *a = NULL, *b = NULL;
    nmz_net *net = NULL;
    float *x = NULL, *y[5] = {NULL, NULL, NULL, NULL, NULL};
    double t_batch = 0, t_dev = 0, cpu_rel = 1.0;
    unsigned long long runs = 0;
    int r, k, same = 1;
    int64_t n = 0, done = 0;
    if (!backends()) return;
    if (!(f = fopen(test_path("t_pred_gpu.csv"), "w"))) return;
    fprintf(f, "sym,price,f1,f2,atr,y\n");
    for (r = 0; r < 40100; r++) { /* two series; price needs float64 (2650.123...) */
        double p = 2650.0 + 0.123 * (r % 997) + ((r * 37) % 11) * 0.5;
        fprintf(f, "%s,%.3f,%g,%g,%g,%g\n", r < 23000 ? "A" : "B", p, (double)((r * 13) % 17) - 8.0, sin(r * 0.1),
                0.5 + (r % 5) * 0.25, cos(r * 0.07) * 3.0 + p * 0.001);
    }
    fclose(f);
    CHECK_OK(nmz_table_load(&t, test_path("t_pred_gpu.csv"), NULL));
    if (!t) return;
    sel.inputs = "price,f1,f2,atr";
    sel.targets = "y";
    w.window = 12;
    w.series = "sym";
    w.scale = NMZ_WSCALE_ZSCORE;
    w.scale_columns = "price,f1";
    CHECK_OK(nmz_table_windows(t, &sel, &w, &a));
    w.lazy = 1;
    CHECK_OK(nmz_table_windows(t, &sel, &w, &b));
    nmz_backend_select("cuda");
    net = lazy_gpu_net(12, 4);
    if (!a || !b || !net) goto out;
    n = b->n_samples;
    CHECK(n > 3 * 16384 / 2 && n % 256 != 0 && a->n_samples == n);
    x = malloc((size_t)n * b->n_inputs * sizeof *x);
    for (k = 0; k < 5; k++) y[k] = malloc((size_t)n * sizeof(float));
    if (!x || !y[0] || !y[1] || !y[2] || !y[3] || !y[4]) goto out;
    /* 0: the host's cut, nmz_net_predict_batch; 1: cut on the GPU; 2: made at once, uploaded once; 3: cut on the
     * host (NMZ_LAZY_DEVICE=0); 4: on the CPU */
    for (k = 0; k < 2; k++) { /* the second pass is the one timed (the first starts the device) */
        double t0 = pd_now();
        CHECK_OK(nmz_dataset_inputs(b, NULL, 0, n, x));
        CHECK_OK(nmz_net_predict_batch(net, x, n, y[0]));
        t_batch = pd_now() - t0;
        runs = graph_runs();
        nmz_backend_select("cuda");
        t0 = pd_now();
        CHECK_OK(nmz_net_predict_dataset(net, b, y[1], NULL, NULL, &done));
        t_dev = pd_now() - t0;
        runs = graph_runs() - runs;
    }
    CHECK(done == n);
    CHECK_MSG(runs == 1, "the second block of 16384 windows as a graph (%llu graph runs)", runs);
    nmz_cuda_graphs_set(0); /* every block op by op: the same outputs */
    CHECK_OK(nmz_net_predict_dataset(net, b, y[3], NULL, NULL, NULL));
    nmz_cuda_graphs_set(1);
    CHECK_MSG(!memcmp(y[1], y[3], (size_t)n * sizeof(float)), "the outputs with the graphs and without are the same");
    CHECK_OK(nmz_net_predict_dataset(net, a, y[2], NULL, NULL, NULL));
    set_env("NMZ_LAZY_DEVICE", "0");
    CHECK_OK(nmz_net_predict_dataset(net, b, y[3], NULL, NULL, NULL));
    set_env("NMZ_LAZY_DEVICE", "1");
    for (k = 1; k < 4; k++) same &= !memcmp(y[0], y[k], (size_t)n * sizeof(float));
    CHECK_MSG(same, "the outputs differ from nmz_net_predict_batch's (%" PRId64 " windows)", n);
    nmz_backend_select("cpu");
    nmz_net_free(net);
    net = lazy_gpu_net(12, 4); /* the same weights (seed 9), on the CPU */
    if (net) {
        CHECK_OK(nmz_net_predict_dataset(net, b, y[4], NULL, NULL, NULL));
        cpu_rel = rel(y[4], y[0], (size_t)n);
    }
    CHECK_MSG(cpu_rel <= 1e-5, "the CPU's outputs differ by %.3g of the largest", cpu_rel);
    test_note("%" PRId64
              " windows: the host's cut and nmz_net_predict_batch %.3f s, nmz_net_predict_dataset (cut on the GPU) "
              "%.3f s, the same outputs; the CPU's within %.2g", n, t_batch, t_dev, cpu_rel);
out:
    set_env("NMZ_LAZY_DEVICE", "1");
    nmz_backend_select("cpu");
    nmz_net_free(net);
    free(x);
    for (k = 0; k < 5; k++) free(y[k]);
    nmz_dataset_free(a);
    nmz_dataset_free(b);
    nmz_table_free(t);
}

/* a sample whose output has several rows (a dense layer on [5, 3] gives [5, 4]): on the GPU, nmz_net_predict_dataset
 * (computed on the device) gives every row's numbers, those of nmz_net_predict_batch; the CPU's within 1e-5 */
static void test_predict_rows_gpu(void) {
    enum { N = 300, IN = 15, OUT = 20 };
    char *argv[] = {"5x3", "4:softmax", "--loss", "ce", "--normalize", "none", "--seed", "3"};
    nmz_model_env env;
    nmz_net *net = NULL;
    nmz_dataset *d = NULL;
    float *x = malloc(N * IN * sizeof *x), *t = calloc(N * OUT, sizeof *t), *y[3];
    double cpu_rel = 1.0;
    int i, k;
    for (k = 0; k < 3; k++) y[k] = malloc(N * OUT * sizeof(float));
    memset(&env, 0, sizeof env);
    if (!backends() || !x || !t || !y[0] || !y[1] || !y[2]) goto out;
    for (i = 0; i < N * IN; i++) x[i] = (float)((i * 7) % 11) / 11.0f - 0.5f;
    CHECK_OK(nmz_dataset_create(&d, N, IN, OUT, x, t));
    for (k = 0; k < 2 && d; k++) { /* 0: the GPU, 1: the CPU (the same weights: seed 3) */
        nmz_backend_select(k ? "cpu" : "cuda");
        CHECK_OK(nmz_model_new(8, argv, &env, &net));
        if (!net) break;
        CHECK_OK(nmz_net_predict_dataset(net, d, y[k], NULL, NULL, NULL));
        if (!k) CHECK_OK(nmz_net_predict_batch(net, x, N, y[2]));
        nmz_net_free(net);
        net = NULL;
    }
    CHECK_MSG(d && !memcmp(y[0], y[2], N * OUT * sizeof(float)), "on the GPU, the dataset's outputs are the batch's");
    if (d) cpu_rel = rel(y[1], y[0], N * OUT);
    CHECK_MSG(cpu_rel <= 1e-5, "the CPU's outputs differ by %.3g of the largest", cpu_rel);
out:
    nmz_backend_select("cpu");
    nmz_dataset_free(d);
    free(x);
    free(t);
    for (k = 0; k < 3; k++) free(y[k]);
}

/* a generation session (a chat) on the GPU: its KV caches stay on the device between calls, a call takes from
 * them what the CPU's session takes, and the text is the CPU's (greedy, so float rounding cannot change a token) */
static void test_gen_session_gpu(void) {
    nmz_dataset *ds;
    char *text[2][2];
    int64_t cached[2][2], reused[2][2];
    int dev, k, i;
    if (!backends() || !(ds = names_running(600))) return;
    memset(text, 0, sizeof text);
    memset(cached, 0, sizeof cached);
    memset(reused, 0, sizeof reused);
    for (dev = 0; dev < 2; dev++) {
        nmz_net *net;
        nmz_gen_session *ss = NULL;
        nmz_gen_opts g = nmz_gen_defaults();
        char prime[64] = "an";
        nmz_backend_select(dev ? "cuda" : "cpu");
        net = text_net(ds, 2);
        CHECK_OK(nmz_gen_session_new(net, &ss));
        g.length = 4;
        g.top_k = 1;
        g.seed = 3;
        for (k = 0; ss && k < 2; k++) {
            size_t n = strlen(prime);
            g.prime = prime;
            CHECK_OK(nmz_gen_session_generate(ss, &g, &text[dev][k], NULL));
            reused[dev][k] = nmz_gen_session_reused(ss);
            cached[dev][k] = nmz_gen_session_cached(ss);
            for (i = 0; dev && i < nmz_net_layer_count(net); i++) { /* between the calls, every cache is on the device */
                nmz_layer *l = nmz_net_layer(net, i);
                const nmz_tensor *st = nmz_layer_has_attention(l) && l->ops->state ? l->ops->state(l) : NULL;
                if (nmz_layer_has_attention(l))
                    CHECK_MSG(st && st->size && st->dev && st->dev->be == gpu && st->dev->ptr && st->dev->where != NMZ__HOST,
                              "layer %d: the attention cache is not on the device after call %d", i, k + 1);
            }
            snprintf(prime + n, sizeof prime - n, "%s\nb", text[dev][k] ? text[dev][k] : ""); /* the next turn */
        }
        nmz_gen_session_free(ss);
        nmz_net_free(net);
    }
    nmz_backend_select("cpu");
    for (k = 0; k < 2; k++) {
        CHECK_MSG(text[0][k] && text[1][k] && !strcmp(text[0][k], text[1][k]), "call %d: the GPU's text differs", k + 1);
        CHECK_MSG(reused[0][k] == reused[1][k] && cached[0][k] == cached[1][k],
                  "call %d: reused %" PRId64 " / %" PRId64 ", cached %" PRId64 " / %" PRId64
                  " (CPU / GPU)", k + 1, reused[0][k], reused[1][k], cached[0][k],
                  cached[1][k]);
        free(text[0][k]);
        free(text[1][k]);
    }
    CHECK_MSG(reused[1][1] == cached[1][0] && cached[1][0] > 0, "the second call took %" PRId64 " of the %" PRId64
                                                                " cached positions",
              reused[1][1], cached[1][0]);
    test_note("two calls: cached %" PRId64 ", then %" PRId64 " reused and %" PRId64
              " cached, on both devices", cached[1][0], reused[1][1],
              cached[1][1]);
    nmz_dataset_free(ds);
}

/* round 6b: the next units after a sequence (step-by-step generation) on the GPU are the CPU's: a recurrent model
 * (the state through two feed blocks) and a Transformer (a sequence past its context of 16 positions) */
static void test_next_units_gpu(void) {
    nmz_dataset *ds;
    int kind;
    if (!backends() || !(ds = names_running(600))) return;
    for (kind = 0; kind < 3; kind += 2) {
        nmz_next_unit *u[2] = {NULL, NULL};
        int64_t m[2] = {0, 0}, n = kind ? 40 : 700, k;
        int dev, *ids = malloc((size_t)n * sizeof *ids), same = 1;
        double worst = 0;
        if (!ids) break;
        for (k = 0; k < n; k++) ids[k] = (int)((k * 7 + 3) % ds->vocab->size);
        for (dev = 0; dev < 2; dev++) {
            nmz_net *net;
            nmz_backend_select(dev ? "cuda" : "cpu");
            net = text_net(ds, kind);
            CHECK_OK(nmz_net_next_units(net, ids, n, 8, &u[dev], &m[dev]));
            nmz_net_free(net);
        }
        nmz_backend_select("cpu");
        CHECK(m[0] == 8 && m[1] == 8);
        for (k = 0; u[0] && u[1] && k < m[0] && k < m[1]; k++) {
            double e = fabs(u[0][k].p - u[1][k].p);
            if (e > worst) worst = e;
            same &= u[0][k].id == u[1][k].id || e < 1e-6; /* (two nearly equal ones may change places) */
        }
        CHECK_MSG(same && worst < 1e-4, "%s: the GPU's list differs (worst %g)", kind ? "transformer" : "recurrent", worst);
        test_note("next units, %s over %" PRId64 " positions: worst difference %g", kind ? "transformer" : "recurrent", n,
                  worst);
        free(u[0]);
        free(u[1]);
        free(ids);
    }
    nmz_dataset_free(ds);
}

/* (round 6d) embeddings on the GPU: a recurrent and a Transformer model's mean and last over a text longer than a
 * window, and a batch, are the CPU's (up to rounding) */
static void test_embed_gpu(void) {
    nmz_dataset *ds;
    int kind;
    if (!backends() || !(ds = names_running(600))) return;
    for (kind = 0; kind < 3; kind += 2) {
        const int64_t n = kind ? 90 : 700;
        int dev, *ids = malloc((size_t)n * sizeof *ids), p;
        int64_t k, D = 0;
        float *v[2][3] = {{NULL, NULL, NULL}, {NULL, NULL, NULL}};
        double worst = 0;
        if (!ids) break;
        for (k = 0; k < n; k++) ids[k] = (int)((k * 7 + 3) % ds->vocab->size);
        for (dev = 0; dev < 2; dev++) {
            nmz_net *net;
            const int *bi[2];
            int64_t bn[2];
            nmz_backend_select(dev ? "cuda" : "cpu");
            net = text_net(ds, kind);
            D = nmz_net_embed_dim(net);
            CHECK(D > 0);
            for (p = 0; p < 3; p++) v[dev][p] = calloc((size_t)(D > 0 ? D : 1) * 2, sizeof(float));
            if (D > 0 && v[dev][0] && v[dev][1] && v[dev][2]) {
                CHECK_OK(nmz_net_embed(net, ids, n, NMZ_EMBED_MEAN, v[dev][0]));
                CHECK_OK(nmz_net_embed(net, ids, n, NMZ_EMBED_LAST, v[dev][1]));
                bi[0] = ids;
                bn[0] = 9;
                bi[1] = ids + 3;
                bn[1] = 20;
                CHECK_OK(nmz_net_embed_batch(net, bi, bn, 2, NMZ_EMBED_MEAN, v[dev][2]));
            }
            nmz_net_free(net);
        }
        nmz_backend_select("cpu");
        for (p = 0; p < 3; p++)
            for (k = 0; v[0][p] && v[1][p] && k < (p == 2 ? 2 * D : D); k++) {
                const double e = fabs((double)v[0][p][k] - (double)v[1][p][k]);
                if (e > worst) worst = e;
            }
        CHECK_MSG(worst < 1e-4, "%s: the GPU's embedding differs (worst %g)", kind ? "transformer" : "recurrent", worst);
        test_note("embeddings, %s over %" PRId64 " positions: worst difference %g", kind ? "transformer" : "recurrent", n, worst);
        for (dev = 0; dev < 2; dev++)
            for (p = 0; p < 3; p++) free(v[dev][p]);
        free(ids);
    }
    nmz_dataset_free(ds);
}

/* a KV cache grown a position at a time for 300 steps (generation), in a Transformer block and in a decoder block
 * (RoPE, shared key/value heads): every step's output on the GPU is the CPU's, and the GPU's one forward pass over
 * the whole sequence. Through the cache's growth (room for half as much again whenever it is outgrown) and the
 * attention of few rows over many keys (blocks of 256 keys, from the second chunk on combined by the last) */
static void test_long_cache_gpu(void) {
    enum { STEPS = 300, ROWS = 2, V = 11 };
    int variant;
    if (!backends()) return;
    for (variant = 0; variant < 2; variant++) {
        float *out[2] = {NULL, NULL}, *full = NULL;
        nmz_tensor x = NMZ_TENSOR_EMPTY;
        nmz_rng r;
        int dev, t, b;
        int64_t shape[2];
        int64_t i;
        nmz_rng_seed(&r, 9, 9);
        shape[0] = ROWS;
        shape[1] = STEPS;
        nmz_tensor_init(&x, 2, shape);
        for (i = 0; i < x.size; i++) x.data[i] = (float)nmz_rng_below(&r, V);
        for (dev = 0; dev < 2; dev++) {
            nmz_net *net = NULL;
            const nmz_tensor *y = NULL;
            int64_t in_shape[1] = {NMZ_ANY_LENGTH};
            nmz_backend_select(dev ? "cuda" : "cpu");
            out[dev] = calloc((size_t)ROWS * STEPS * V, sizeof(float));
            nmz_net_create(&net, 1, in_shape, 31);
            nmz_net_add(net, nmz_layer_embedding(V, 8, NMZ_INIT_AUTO));
            if (variant == 0) {
                nmz_net_add(net, nmz_layer_posenc(NMZ_POS_LEARNED, STEPS));
                nmz_net_add(net, nmz_layer_block(2, 0, 0, NMZ_ACT_GELU, 0.0f));
                nmz_net_add(net, nmz_layer_layernorm());
                nmz_net_add(net, nmz_layer_tied_output(V));
            } else {
                add_llama_block(net, 4, 2, 0, 0);
                nmz_net_add(net, nmz_layer_dense(V, NMZ_INIT_AUTO));
            }
            nmz_net_add(net, nmz_layer_activation(NMZ_ACT_SOFTMAX, 0));
            if (dev) { /* the whole sequence at once */
                CHECK_OK(nmz_net_forward_mode(net, &x, 0, &y));
                full = y ? hcopy(y->data, y->size) : NULL;
            }
            nmz_net_set_carry(net, 1);
            for (t = 0; out[dev] && t < STEPS; t++) {
                nmz_tensor xt = NMZ_TENSOR_EMPTY;
                shape[1] = 1;
                nmz_tensor_init(&xt, 2, shape);
                for (b = 0; b < ROWS; b++) xt.data[b] = x.data[b * STEPS + t];
                y = NULL;
                CHECK_OK(nmz_net_forward_mode(net, &xt, 0, &y));
                for (b = 0; y && b < ROWS; b++)
                    memcpy(out[dev] + ((size_t)b * STEPS + t) * V, y->data + (size_t)b * V, V * sizeof(float));
                nmz_tensor_free(&xt);
            }
            shape[1] = STEPS;
            nmz_net_free(net);
        }
        nmz_backend_select("cpu");
        if (out[0] && out[1] && full) {
            const size_t n = (size_t)ROWS * STEPS * V;
            const double d_dev = rel(out[0], out[1], n), d_full = rel(full, out[1], n);
            CHECK_MSG(d_dev < 1e-4 && d_full < 1e-4, "%s: the GPU's cache against the CPU's %.3g, against one pass %.3g",
                      variant ? "decoder" : "Transformer", d_dev, d_full);
            test_note("%-11s %d steps of the cache: GPU vs CPU %.1e, vs one pass %.1e", variant ? "decoder" : "Transformer",
                      STEPS, d_dev, d_full);
        } else {
            CHECK_MSG(0, "out of memory");
        }
        free(out[0]);
        free(out[1]);
        free(full);
        nmz_tensor_free(&x);
    }
}

/* the decoder of decoder/long_generation (test_long_decoder: 6 query heads over 2 key | value heads) generates 992
 * characters on the GPU, its cache growing to 1000 positions: the text is the CPU's, and the shortest step of the
 * last 32 tokens may take 1.6 times the shortest of the first 32, the least slowed of up to three runs counting, as
 * on the CPU. The query heads read their key | value head in the cache itself, so what grows with the text is that
 * read alone (a small part of a step at 1000 positions: the time catches a step that reallocates). The device
 * memory the generations hold beyond the model (its weights put there by a short generation first) is the cache
 * with its spare as they grow and the steps' small buffers: at most 3 times the cache at the end (2.06 on the
 * development machine). A step that copies each shared head out for its query heads holds that copy too, three
 * times the cache more (6 query heads over 2): 6.10 times with 216f03e, whose steps are too small here for the
 * copy to show in their time */
static void test_long_generation_gpu(void) {
    const double limit = 1.6, mem_limit = 3.0;
    const size_t cache = (size_t)4 * (TEST_LONG_GPU_LEN + 8) * 2 * 2 * 32 * sizeof(float); /* blocks, positions, K|V */
    char *text[2] = {NULL, NULL};
    double start = 0.0, end = 0.0, ratio = HUGE_VAL;
    size_t held = 0, grown = 0;
    int dev, runs = 0;
    if (!backends()) return;
    for (dev = 0; dev < 2; dev++) {
        nmz_net *net;
        nmz_backend_select(dev ? "cuda" : "cpu");
        net = test_long_decoder();
        CHECK_MSG(net != NULL, "the decoder: %s", nmz_last_error());
        if (!net) continue;
        if (dev) {
            nmz_gen_opts w = test_long_opts(8);
            char *warm = NULL;
            CHECK_OK(nmz_net_generate(net, &w, &warm, NULL)); /* the weights on the device */
            free(warm);
            nmz_backend_thread_peak_reset();
            held = nmz_backend_thread_peak();
            ratio = test_long_timing(net, TEST_LONG_GPU_LEN, limit, &text[1], &start, &end, &runs);
            grown = nmz_backend_thread_peak() - held;
        } else {
            nmz_gen_opts g = test_long_opts(TEST_LONG_GPU_LEN);
            CHECK_OK(nmz_net_generate(net, &g, &text[0], NULL));
        }
        nmz_net_free(net);
    }
    nmz_backend_select("cpu");
    CHECK_MSG(text[0] && text[1] && !strcmp(text[0], text[1]), "the GPU's text is the CPU's");
    if (ratio < HUGE_VAL) {
        CHECK_MSG(ratio <= limit, "a token at the end takes %.3f ms, at the start %.3f ms (%d runs)", end * 1e3,
                  start * 1e3, runs);
        test_note("%d positions: %.3f ms a token at the start, %.3f ms at the end (%.2fx, %d run%s)", TEST_LONG_GPU_LEN + 8,
                  start * 1e3, end * 1e3, ratio, runs, runs > 1 ? "s" : "");
    }
    CHECK_MSG(grown > 0 && (double)grown <= mem_limit * (double)cache,
              "the generations held %zu bytes on the device beyond the model, %.2f times the cache's %zu", grown,
              (double)grown / (double)cache, cache);
    test_note("%zu bytes on the device beyond the model: %.2f times the cache at the end", grown,
              (double)grown / (double)cache);
    free(text[0]);
    free(text[1]);
}

/* decoder/long_prompt on the GPU: a prompt of 600 characters goes into the cache in blocks of 512 and 88 positions
 * (the second a long block whose 6 query heads are stacked over their 2 key | value heads, against 600 keys), and
 * the text is the CPU's in one pass over the whole window at every step */
static void test_long_prompt_gpu(void) {
    nmz_gen_opts g = test_prompt_opts();
    char *text[2] = {NULL, NULL};
    int dev;
    if (!backends()) return;
    CHECK(g.prime != NULL);
    for (dev = 0; dev < 2; dev++) {
        nmz_net *net;
        nmz_backend_select(dev ? "cuda" : "cpu");
        net = test_long_decoder();
        CHECK_MSG(net != NULL, "the decoder: %s", nmz_last_error());
        if (!net) continue;
        g.no_cache = !dev;
        CHECK_OK(nmz_net_generate(net, &g, &text[dev], NULL));
        nmz_net_free(net);
    }
    nmz_backend_select("cpu");
    CHECK_MSG(text[0] && text[1] && !strcmp(text[0], text[1]), "the GPU's '%s' in blocks, the CPU's '%s' in one pass",
              text[1] ? text[1] : "", text[0] ? text[0] : "");
    free((char *)g.prime);
    free(text[0]);
    free(text[1]);
}

/* what training needs on the device, worked out before it runs, against the device memory the run held at most
 * (its tensors and the backend's workspaces, beyond the data set kept there): within 5% for every family */
static void test_train_memory_gpu(void) {
    int i;
    if (!backends()) return;
    CHECK_OK(nmz_backend_select("cuda"));
    for (i = 0; i < mem_case_count(); i++) {
        mem_case c;
        size_t est = 0, real = 0, data;
        double off;
        if (mem_case_make(i, &c)) {
            CHECK_MSG(0, "case %d: %s", i, nmz_last_error());
            mem_case_free(&c);
            continue;
        }
        CHECK_OK(mem_case_train(&c, 1, &est, &real));
        data = mem_case_data(&c);
        real = real > data ? real - data : 0;
        off = real ? 100.0 * ((double)est - (double)real) / (double)real : 0.0;
        test_note("%-16s on the GPU: real %10.3f MiB, estimate %10.3f MiB, %+6.2f%%", c.label, (double)real / 1048576.0,
                  (double)est / 1048576.0, off);
        CHECK_MSG(real > 0 && off <= 5.0 && off >= -5.0, "%s: real %zu bytes, estimate %zu (%+.2f%%)", c.label, real,
                  est, off);
        mem_case_free(&c);
    }
    nmz_backend_select("cpu");
}

/* the passes behind the views on the device, each on a model that has run nothing yet (its weights go to the
 * device in the pass): what the pass's check estimates against the device memory it held at most, within 5%; the
 * host's share (a trace's copies) as on the CPU */
static void test_pass_memory_gpu(void) {
    int i, p;
    if (!backends()) return;
    CHECK_OK(nmz_backend_select("cuda"));
    for (i = 0; i < mem_pass_case_count(); i++)
        for (p = 0; p < MEM_PASSES; p++) {
            mem_case c;
            size_t est[2], real[2];
            double off, off_host;
            if (mem_pass_case_make(i, &c)) {
                CHECK_MSG(0, "case %d: %s", i, nmz_last_error());
                mem_case_free(&c);
                break;
            }
            if (!mem_case_has_pass(&c, (mem_pass)p)) {
                mem_case_free(&c);
                continue;
            }
            CHECK_MSG(mem_case_pass(&c, (mem_pass)p, 1, est, real) == NMZ_OK, "%s %s: %s", c.label,
                      mem_pass_name((mem_pass)p), nmz_last_error());
            off = real[1] ? 100.0 * ((double)est[1] - (double)real[1]) / (double)real[1] : 0.0;
            off_host = real[0] ? 100.0 * ((double)est[0] - (double)real[0]) / (double)real[0] : 0.0;
            test_note("%-18s %-9s on the GPU: real %10.3f MiB, estimate %10.3f MiB, %+7.2f%%; host real %9.3f MiB, "
                      "estimate %9.3f MiB, %+7.2f%%",
                      c.label, mem_pass_name((mem_pass)p), (double)real[1] / 1048576.0, (double)est[1] / 1048576.0,
                      off, (double)real[0] / 1048576.0, (double)est[0] / 1048576.0, off_host);
            CHECK_MSG(real[1] > 0 && off <= 5.0 && off >= -5.0, "%s %s: real %zu bytes, estimate %zu (%+.2f%%)",
                      c.label, mem_pass_name((mem_pass)p), real[1], est[1], off);
            mem_case_free(&c);
        }
    nmz_backend_select("cpu");
}

/* round 6c: the explorer's values of every stage on the GPU equal the CPU's (a Transformer, recurrent layers, a
 * convolution), and its weights slices (the same model loaded on each) */
static float *explore_all(nmz_net *net, const int *ids, int64_t n, const nmz_tensor *x, int64_t pos, int64_t *total) {
    const int S = nmz_net_stage_count(net);
    nmz_stage_ask *asks = calloc((size_t)(S > 0 ? S : 1), sizeof *asks);
    int64_t sum = 0, at = 0;
    float *v;
    int s;
    nmz_stage st;
    for (s = 0; s < S; s++)
        if (nmz_net_stage(net, s, &st) == NMZ_OK) sum += 3 * st.units;
    v = calloc((size_t)(sum > 0 ? sum : 1), sizeof *v);
    for (s = 0; s < S && v && asks; s++) {
        if (nmz_net_stage(net, s, &st) != NMZ_OK) continue;
        asks[s].stage = s;
        asks[s].count = st.units;
        asks[s].input = v + at;
        asks[s].z = v + at + st.units;
        asks[s].a = v + at + 2 * st.units;
        at += 3 * st.units;
    }
    if (!v || !asks || nmz_net_stage_values(net, ids, n, x, pos, asks, S) != NMZ_OK) {
        CHECK_MSG(0, "stage values: %s", nmz_last_error());
        free(v);
        v = NULL;
    }
    free(asks);
    *total = sum;
    return v;
}

static void explore_case(int argc, char **argv, const int *ids, int64_t n, const nmz_tensor *x, int64_t pos) {
    nmz_model_env env;
    nmz_net *a = NULL, *b = NULL;
    const char *path = test_path("t_gpu_explore.nmz");
    float *va = NULL, *vb = NULL;
    int64_t na = 0, nb = 0, k;
    double worst = 0;
    memset(&env, 0, sizeof env);
    env.print = quiet_print;
    nmz_backend_select("cpu");
    CHECK_OK(nmz_model_new(argc, argv, &env, &a));
    if (a) CHECK_OK(nmz_net_save(a, path));
    CHECK_OK(nmz_backend_select("cuda"));
    CHECK_OK(nmz_net_load(&b, path));
    if (a && b) {
        va = explore_all(a, ids, n, x, pos, &na);
        vb = explore_all(b, ids, n, x, pos, &nb);
        CHECK(na == nb && na > 0);
        for (k = 0; va && vb && k < na; k++) {
            const double d = fabs((double)va[k] - (double)vb[k]) / (1.0 + fabs((double)va[k]));
            if (d > worst) worst = d;
        }
        CHECK_MSG(va && vb && worst < 1e-3, "%s: the GPU's values differ from the CPU's by %g", argv[1], worst);
        { /* a weights slice of every stage: the same values */
            int s, bad = 0;
            for (s = 0; s < nmz_net_stage_count(a); s++) {
                nmz_stage st;
                float w1[64], w2[64], b1[8], b2[8];
                int64_t c, ic;
                if (nmz_net_stage(a, s, &st) != NMZ_OK) continue;
                c = st.units < 8 ? st.units : 8;
                ic = st.links == NMZ_LINKS_ONE_TO_ONE ? c : st.inputs < 8 / (st.kernel > 1 ? st.kernel : 1) ? st.inputs : 1;
                CHECK_OK(nmz_net_stage_weights(a, s, 0, c, 0, ic, w1, b1));
                CHECK_OK(nmz_net_stage_weights(b, s, 0, c, 0, ic, w2, b2));
                bad += st.links != NMZ_LINKS_NONE && memcmp(w1, w2, (size_t)(st.links == NMZ_LINKS_ONE_TO_ONE ? c : c * ic * st.kernel) * sizeof *w1);
                bad += memcmp(b1, b2, (size_t)c * sizeof *b1) != 0;
            }
            CHECK(bad == 0);
        }
    }
    free(va);
    free(vb);
    nmz_net_free(a);
    nmz_net_free(b);
    nmz_backend_select("cpu");
    remove(path);
}

static void test_explore_gpu(void) {
    static const int ids[9] = {40, 69, 76, 76, 79, 0, 87, 79, 82};
    char *t[] = {"text", "8", "16:embed", "16:heads=2", "16:heads=2", "96:out", "--vocab", "ascii", "--seed", "3"};
    char *r[] = {"text", "8", "6:embed", "5:lstm", "4:gru", "3:rnn", "96:out", "--vocab", "ascii", "--seed", "4"};
    char *c[] = {"1x8x8", "3:conv:k=3:relu", "3:pool:k=2", "4:softmax", "--seed", "2", "--normalize", "none"};
    nmz_tensor x = NMZ_TENSOR_EMPTY;
    int64_t sh[4] = {1, 1, 8, 8};
    int j;
    explore_case(10, t, ids, 9, NULL, 7);
    explore_case(10, t, ids, 9, NULL, -1);
    explore_case(11, r, ids, 9, NULL, 4);
    CHECK_OK(nmz_tensor_init(&x, 4, sh));
    for (j = 0; j < 64; j++) x.data[j] = (float)((j * 13 % 17) - 8) / 8.0f;
    explore_case(8, c, NULL, 0, &x, 20);
    nmz_tensor_free(&x);
}

const test_case gpu_tests[] = {{"gpu/ops_elementwise", test_ops_elementwise},
                               {"gpu/explore", test_explore_gpu},
                               {"gpu/ops_gemm", test_ops_gemm},
                               {"gpu/ops_reductions", test_ops_reductions},
                               {"gpu/ops_activations_losses", test_ops_activations},
                               {"gpu/ops_conv_pool", test_ops_conv_pool},
                               {"gpu/ops_dropout_embed_posenc", test_ops_lookups},
                               {"gpu/ops_layernorm_attention", test_ops_layernorm_attention},
                               {"gpu/ops_recurrent_cells", test_ops_cells},
                               {"gpu/ops_optimizers_loop", test_ops_optim_loop},
                               {"gpu/layers_match_cpu", test_layers_match_cpu},
                               {"gpu/gradcheck_every_layer", test_gradcheck_gpu},
                               {"gpu/trace", test_trace_gpu},
                               {"gpu/determinism_and_files", test_determinism_and_files},
                               {"gpu/kv_cache", test_kv_cache_gpu},
                               {"gpu/info_and_out_of_memory", test_info_and_oom},
                               {"gpu/train_memory", test_train_memory_gpu},
                               {"gpu/pass_memory", test_pass_memory_gpu},
                               {"gpu/concurrent_threads", test_concurrent_gpu},
                               {"gpu/thread_state_released", test_thread_state_released},
                               {"gpu/reclaim_before_refusal", test_reclaim_gpu},
                               {"gpu/ts_layers_and_losses", test_ts_layers_gpu},
                               {"gpu/diffusion", test_diffusion_gpu},
                               {"gpu/cudnn_convs_match_cpu", test_cudnn_convs},
                               {"gpu/cudnn_gradcheck", test_cudnn_gradcheck},
                               {"gpu/cudnn_deterministic", test_cudnn_deterministic},
                               {"gpu/graphs_bit_identical", test_graphs_bit_identical},
                               {"gpu/pass_graphs_bit_identical", test_pass_graphs_identical},
                               {"gpu/step_queue_nonfinite_stop", test_step_queue_nonfinite},
                               {"gpu/step_queue_callbacks", test_step_queue_callbacks},
                               {"gpu/class_ids_and_workspace", test_class_ids_and_workspace},
                               {"gpu/masked_sets_on_device", test_masked_sets_gpu},
                               {"gpu/lazy_windows_cut_on_device", test_lazy_windows_gpu},
                               {"gpu/predict_dataset_on_device", test_predict_dataset_gpu},
                               {"gpu/predict_rows_on_device", test_predict_rows_gpu},
                               {"gpu/decoder_kv_cache", test_decoder_cache_gpu},
                               {"gpu/gen_session_on_device", test_gen_session_gpu},
                               {"gpu/next_units", test_next_units_gpu},
                               {"gpu/embed", test_embed_gpu},
                               {"gpu/long_kv_cache", test_long_cache_gpu},
                               {"gpu/long_generation", test_long_generation_gpu},
                               {"gpu/long_prompt", test_long_prompt_gpu},
                               {NULL, NULL}};

/* --------------------------------------------------------------- parity */

static double now(void) {
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return (double)ts.tv_sec + ts.tv_nsec * 1e-9;
}

typedef nmz_status (*build_fn)(nmz_net **net, const nmz_dataset *ds);

/* train the same net on both devices; returns the two results */
static int both(const char *what, build_fn build, const nmz_dataset *ds, const nmz_dataset *test,
                const nmz_train_opts *o, double out[2][2]) {
    int d;
    for (d = 0; d < 2; d++) {
        nmz_net *net = NULL;
        nmz_train_result r;
        double t0 = now(), loss = 0, acc = 0;
        nmz_backend_select(d ? "cuda" : "cpu");
        if (build(&net, ds) != NMZ_OK || nmz_net_train(net, ds, o, &r) != NMZ_OK) {
            CHECK_MSG(0, "%s on %s: %s", what, d ? "the GPU" : "the CPU", nmz_last_error());
            nmz_net_free(net);
            return 0;
        }
        if (test)
            CHECK_OK(nmz_net_evaluate(net, test, &loss, &acc));
        else
            loss = o->val_fraction > 0 ? r.val_loss : r.loss, acc = o->val_fraction > 0 ? r.val_accuracy : r.accuracy;
        out[d][0] = loss;
        out[d][1] = acc;
        test_note("%-5s %-14s %3d epochs %7.2f s   loss %.4f   accuracy %.2f%%", d ? "GPU" : "CPU", what, r.epochs,
                  now() - t0, loss, 100.0 * acc);
        nmz_net_free(net);
    }
    nmz_backend_select("cpu");
    return 1;
}

static nmz_status b_xor(nmz_net **net, const nmz_dataset *ds) {
    int64_t sizes[3] = {2, 4, 1};
    (void)ds;
    return nmz_net_create_quick(net, 3, sizes, 42, NULL);
}

static void test_parity_xor(void) {
    nmz_dataset *ds = NULL;
    nmz_csv_opts co = nmz_csv_defaults();
    nmz_quick q;
    int64_t sizes[3] = {2, 4, 1};
    double v[2][2];
    CHECK_OK(nmz_dataset_load_csv(&ds, "examples/xor.csv", &co));
    CHECK_OK(nmz_quick_defaults(3, sizes, &q));
    if (ds && both("xor (quick)", b_xor, ds, NULL, &q.train, v))
        CHECK_MSG(v[0][0] <= q.train.target_loss && v[1][0] <= q.train.target_loss && v[1][1] == 1.0,
                  "XOR: loss %.5f (CPU) %.5f (GPU)", v[0][0], v[1][0]);
    nmz_dataset_free(ds);
}

static nmz_status b_iris(nmz_net **net, const nmz_dataset *ds) {
    int64_t shape[1] = {4};
    nmz_status s;
    (void)ds;
    if ((s = nmz_net_create(net, 1, shape, 7)) != NMZ_OK) return s;
    nmz_net_add_dense(*net, 16, NMZ_ACT_RELU, NMZ_INIT_AUTO);
    nmz_net_add_dense(*net, 3, NMZ_ACT_SOFTMAX, NMZ_INIT_AUTO);
    nmz_net_set_loss(*net, NMZ_LOSS_CROSS_ENTROPY);
    return nmz_net_set_normalization(*net, NMZ_NORM_ZSCORE);
}

static void test_parity_iris(void) {
    nmz_dataset *tr = NULL, *te = NULL;
    nmz_csv_opts co = nmz_csv_defaults();
    nmz_train_opts o = nmz_train_defaults();
    double v[2][2];
    CHECK_OK(nmz_dataset_load_csv(&tr, "examples/iris_train.csv", &co));
    CHECK_OK(nmz_dataset_load_csv(&te, "examples/iris_test.csv", &co));
    o.optimizer = NMZ_OPT_ADAM;
    o.learning_rate = 0.01f;
    o.max_epochs = 100;
    o.batch_size = 16;
    o.target_loss = 0;
    if (tr && te && both("iris", b_iris, tr, te, &o, v))
        CHECK_MSG(fabs(v[0][1] - v[1][1]) <= 0.034 && v[1][1] >= 0.9 && fabs(v[0][0] - v[1][0]) < 0.05,
                  "Iris test accuracy %.3f (CPU) vs %.3f (GPU), loss %.4f vs %.4f", v[0][1], v[1][1], v[0][0], v[1][0]);
    nmz_dataset_free(tr);
    nmz_dataset_free(te);
}

static nmz_status b_cnn(nmz_net **net, const nmz_dataset *ds) {
    int64_t shape[3] = {1, 28, 28};
    nmz_status s;
    (void)ds;
    if ((s = nmz_net_create(net, 3, shape, 1)) != NMZ_OK) return s;
    nmz_net_add(*net, nmz_layer_conv2d(8, 3, 3, 1, 0, NMZ_INIT_AUTO));
    nmz_net_add(*net, nmz_layer_activation(NMZ_ACT_RELU, 0));
    nmz_net_add(*net, nmz_layer_maxpool2d(2, 2));
    nmz_net_add(*net, nmz_layer_conv2d(16, 3, 3, 1, 0, NMZ_INIT_AUTO));
    nmz_net_add(*net, nmz_layer_activation(NMZ_ACT_RELU, 0));
    nmz_net_add(*net, nmz_layer_maxpool2d(2, 2));
    nmz_net_add(*net, nmz_layer_flatten());
    nmz_net_add_dense(*net, 64, NMZ_ACT_RELU, NMZ_INIT_AUTO);
    nmz_net_add_dense(*net, 10, NMZ_ACT_SOFTMAX, NMZ_INIT_AUTO);
    nmz_net_set_loss(*net, NMZ_LOSS_CROSS_ENTROPY);
    return nmz_net_set_normalization(*net, NMZ_NORM_ZSCORE);
}

static void test_parity_mnist(void) {
    nmz_dataset *tr = NULL, *te = NULL;
    nmz_train_opts o = nmz_train_defaults();
    double v[2][2];
    FILE *f = fopen("data/train-images-idx3-ubyte", "rb");
    if (!f) {
        test_note("MNIST not downloaded (cmake --build build --target data): skipped");
        return;
    }
    fclose(f);
    CHECK_OK(nmz_dataset_load_idx(&tr, "data/train-images-idx3-ubyte", "data/train-labels-idx1-ubyte", 20000));
    CHECK_OK(nmz_dataset_load_idx(&te, "data/t10k-images-idx3-ubyte", "data/t10k-labels-idx1-ubyte", 0));
    o.optimizer = NMZ_OPT_ADAM;
    o.learning_rate = 0.001f;
    o.batch_size = 32;
    o.max_epochs = 1;
    o.target_loss = 0;
    if (tr && te && both("mnist cnn", b_cnn, tr, te, &o, v))
        CHECK_MSG(v[1][1] >= 0.95 && fabs(v[0][1] - v[1][1]) <= 0.01,
                  "MNIST test accuracy %.4f (CPU) vs %.4f (GPU)", v[0][1], v[1][1]);
    nmz_dataset_free(tr);
    nmz_dataset_free(te);
}

/* the same with cuDNN computing the convolutions */
static void test_parity_mnist_cudnn(void) {
    if (!cudnn_here()) return;
    nmz_gpu_driver_set_thread(NMZ_GPU_CUDNN);
    test_parity_mnist();
    nmz_gpu_driver_set_thread(-1);
}

static int g_text_kind;
static nmz_status b_text(nmz_net **net, const nmz_dataset *ds) {
    int V = ds->vocab->size, b;
    int64_t shape[1] = {NMZ_ANY_LENGTH};
    nmz_status s;
    if ((s = nmz_net_create(net, 1, shape, 42)) != NMZ_OK) return s;
    nmz_net_set_vocab(*net, ds->vocab);
    if (g_text_kind == 0) { /* a names RNN: embed 16, rnn 128 */
        nmz_net_add(*net, nmz_layer_embedding(V, 16, NMZ_INIT_AUTO));
        nmz_net_add(*net, nmz_layer_rnn(128, NMZ_INIT_XAVIER));
        nmz_net_add_dense(*net, V, NMZ_ACT_SOFTMAX, NMZ_INIT_AUTO);
    } else if (g_text_kind == 1) { /* a character LSTM: embed 32, lstm 64 */
        nmz_net_add(*net, nmz_layer_embedding(V, 32, NMZ_INIT_AUTO));
        nmz_net_add(*net, nmz_layer_lstm(64, NMZ_INIT_AUTO, 1.0f));
        nmz_net_add_dense(*net, V, NMZ_ACT_SOFTMAX, NMZ_INIT_AUTO);
    } else { /* char-gpt */
        nmz_net_add(*net, nmz_layer_embedding(V, 32, NMZ_INIT_AUTO));
        nmz_net_add(*net, nmz_layer_posenc(NMZ_POS_LEARNED, 128));
        for (b = 0; b < 2; b++) nmz_net_add(*net, nmz_layer_block(4, 0, 0, NMZ_ACT_GELU, 0));
        nmz_net_add(*net, nmz_layer_layernorm());
        nmz_net_add(*net, nmz_layer_tied_output(V));
        nmz_net_add(*net, nmz_layer_activation(NMZ_ACT_SOFTMAX, 0));
    }
    return nmz_net_set_loss(*net, NMZ_LOSS_CROSS_ENTROPY);
}

static void parity_text(int kind) {
    static const char *names_[3] = {"names rnn", "alice lstm", "alice gpt"};
    nmz_dataset *ds = NULL;
    nmz_text_opts to = nmz_text_defaults();
    nmz_train_opts o = nmz_train_defaults();
    double v[2][2], tol = kind == 0 ? 0.05 : 0.04;
    const char *file = kind == 0 ? "examples/names_en.txt" : "data/alice.txt";
    FILE *f = fopen(file, "rb");
    if (!f) {
        test_note("%s not found (cmake --build build --target data-text): skipped", file);
        return;
    }
    fclose(f);
    g_text_kind = kind;
    to.items = kind == 0;
    to.seq_len = kind == 0 ? 16 : kind == 1 ? 64 : 128;
    CHECK_OK(nmz_dataset_load_text(&ds, file, &to));
    o.optimizer = kind == 2 ? NMZ_OPT_ADAMW : NMZ_OPT_ADAM;
    o.weight_decay = 0.1f;
    o.learning_rate = kind == 0 ? 0.003f : 0.01f;
    o.batch_size = kind == 0 ? 32 : kind == 1 ? 16 : 8;
    o.max_epochs = kind == 0 ? 8 : 3;
    o.target_loss = 0;
    o.val_fraction = 0.1f;
    o.clip_norm = kind == 2 ? 1.0f : 5.0f;
    o.carry_state = kind == 1;
    o.shuffle = kind != 1;
    if (kind == 2) o.schedule = NMZ_SCHED_WARMUP_COSINE, o.warmup_steps = 20, o.min_lr = 0.001f;
    if (ds && both(names_[kind], b_text, ds, NULL, &o, v))
        CHECK_MSG(fabs(v[0][0] - v[1][0]) <= tol, "%s: validation loss %.4f (CPU) vs %.4f (GPU)", names_[kind], v[0][0],
                  v[1][0]);
    nmz_dataset_free(ds);
}

static void test_parity_names(void) { parity_text(0); }
static void test_parity_alice_lstm(void) { parity_text(1); }
static void test_parity_alice_gpt(void) { parity_text(2); }

const test_case gpu_parity_tests[] = {{"parity/xor", test_parity_xor},
                                      {"parity/iris", test_parity_iris},
                                      {"parity/mnist_cnn", test_parity_mnist},
                                      {"parity/mnist_cnn_cudnn", test_parity_mnist_cudnn},
                                      {"parity/names_rnn", test_parity_names},
                                      {"parity/alice_lstm", test_parity_alice_lstm},
                                      {"parity/alice_transformer", test_parity_alice_gpt},
                                      {NULL, NULL}};
