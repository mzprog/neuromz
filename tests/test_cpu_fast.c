/* test_cpu_fast.c — the fast CPU kernels against the reference:
 * their tolerances, their determinism, and the selection
 * (tracing and gradient checks stay on the reference). */
#include "test.h"
#include "../src/internal.h"

#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

static unsigned g_seed = 99;
static float r01(void) {
    g_seed = g_seed * 1103515245u + 12345u;
    return (float)((g_seed >> 8) & 0xffffff) / 16777216.0f - 0.5f;
}

/* the largest |a − b| over max |b| */
static double rel_diff(const float *a, const float *b, size_t n) {
    double worst = 0.0, scale = 0.0;
    size_t i;
    for (i = 0; i < n; i++) scale = fmax(scale, fabs(b[i]));
    for (i = 0; i < n; i++) worst = fmax(worst, fabs((double)a[i] - b[i]));
    return scale > 0 ? worst / scale : worst;
}

/* the documented tolerance of a product: 1e-5 of the largest output for K ≤ 4096 */
#define GEMM_TOL 1e-5

static void test_fast_gemm_matches(void) {
    static const int shapes[][3] = {{1, 1, 1},     {5, 7, 3},    {6, 16, 1},    {7, 17, 300},  {13, 33, 257},
                                    {64, 64, 64},   {100, 3, 513}, {3, 100, 40},  {130, 1030, 70}, {200, 50, 600},
                                    /* fewer rows than the tile (one row of C at a time): whole and partial chunks of
                                     * columns, K not a multiple of 8, and one large enough to be split over threads */
                                    {1, 64, 7},     {1, 203, 1030}, {2, 130, 17},  {4, 67, 9},     {5, 1000, 300},
                                    {1, 5003, 768}};
    size_t k;
    int f;
    for (k = 0; k < sizeof shapes / sizeof shapes[0]; k++)
        for (f = 0; f < 6; f++) {
            const int M = shapes[k][0], N = shapes[k][1], K = shapes[k][2];
            const unsigned flags = (unsigned)((f % 3 == 1 ? NMZ_MM_TRANS_B : f % 3 == 2 ? NMZ_MM_TRANS_A : 0) |
                                              (f >= 3 ? NMZ_MM_ACCUMULATE : 0));
            float *A = malloc((size_t)M * K * sizeof *A), *B = malloc((size_t)K * N * sizeof *B);
            float *C0 = malloc((size_t)M * N * sizeof *C0), *C1 = malloc((size_t)M * N * sizeof *C1);
            size_t i;
            double d;
            for (i = 0; i < (size_t)M * K; i++) A[i] = r01();
            for (i = 0; i < (size_t)K * N; i++) B[i] = r01();
            for (i = 0; i < (size_t)M * N; i++) C0[i] = C1[i] = r01(); /* kept by ACCUMULATE */
            CHECK_OK(nmz_matmul_naive(M, N, K, A, B, C0, flags));
            CHECK_OK(nmz_matmul_fast(M, N, K, A, B, C1, flags));
            d = rel_diff(C1, C0, (size_t)M * N);
            if (d > GEMM_TOL) CHECK_MSG(0, "%dx%dx%d flags %u: relative difference %.2e > %.0e", M, N, K, flags, d, GEMM_TOL);
            free(A), free(B), free(C0), free(C1);
        }
}

/* strided operands (the generic layers' slices): the same as contiguous ones */
static void test_fast_gemm_strides(void) {
    const int M = 9, N = 20, K = 31, lda = 40, ldb = 25, ldc = 33;
    float *A = calloc((size_t)M * lda, sizeof *A), *B = calloc((size_t)K * ldb, sizeof *B);
    float *Ac = malloc((size_t)M * K * sizeof *Ac), *Bc = malloc((size_t)K * N * sizeof *Bc);
    float *C = calloc((size_t)M * ldc, sizeof *C), *Cc = malloc((size_t)M * N * sizeof *Cc);
    int i, j;
    for (i = 0; i < M; i++)
        for (j = 0; j < K; j++) A[i * lda + j] = Ac[i * K + j] = r01();
    for (i = 0; i < K; i++)
        for (j = 0; j < N; j++) B[i * ldb + j] = Bc[i * N + j] = r01();
    CHECK_OK(nmz__fast_gemm(0, M, N, K, A, lda, B, ldb, C, ldc));
    CHECK_OK(nmz_matmul_fast(M, N, K, Ac, Bc, Cc, 0));
    for (i = 0; i < M; i++)
        for (j = 0; j < N; j++)
            if (C[i * ldc + j] != Cc[i * N + j]) {
                CHECK_MSG(0, "strided C[%d][%d] %.9g, contiguous %.9g", i, j, (double)C[i * ldc + j], (double)Cc[i * N + j]);
                i = M;
                break;
            }
    free(A), free(B), free(Ac), free(Bc), free(C), free(Cc);
}

/* deterministic: the same bits again, and at any thread count (the tiles, and the few-row products, B either way) */
static void test_fast_gemm_deterministic(void) {
    static const int shapes[][4] = {{300, 700, 900, 0}, {1, 5003, 768, 0}, {1, 5003, 768, NMZ_MM_TRANS_B},
                                    {3, 2000, 999, NMZ_MM_TRANS_B}};
    size_t q;
    for (q = 0; q < sizeof shapes / sizeof shapes[0]; q++) {
        const int M = shapes[q][0], N = shapes[q][1], K = shapes[q][2];
        const unsigned fl = (unsigned)shapes[q][3];
        float *A = malloc((size_t)M * K * sizeof *A), *B = malloc((size_t)K * N * sizeof *B);
        float *C0 = malloc((size_t)M * N * sizeof *C0), *C1 = malloc((size_t)M * N * sizeof *C1);
        size_t i;
        for (i = 0; i < (size_t)M * K; i++) A[i] = r01();
        for (i = 0; i < (size_t)K * N; i++) B[i] = r01();
        CHECK_OK(nmz_matmul_fast(M, N, K, A, B, C0, fl));
        CHECK_OK(nmz_matmul_fast(M, N, K, A, B, C1, fl));
        CHECK(!memcmp(C0, C1, (size_t)M * N * sizeof *C0));
#ifdef _OPENMP
        {
            int t0 = omp_get_max_threads();
            omp_set_num_threads(1);
            CHECK_OK(nmz_matmul_fast(M, N, K, A, B, C1, fl));
            omp_set_num_threads(t0 > 1 ? t0 : 3);
            CHECK(!memcmp(C0, C1, (size_t)M * N * sizeof *C0)); /* 1 thread == many */
            CHECK_OK(nmz_matmul_fast(M, N, K, A, B, C1, fl));
            omp_set_num_threads(t0);
            CHECK(!memcmp(C0, C1, (size_t)M * N * sizeof *C0));
        }
#endif
        free(A), free(B), free(C0), free(C1);
    }
}

/* a net of each kind: the fast forward within tolerance of the reference, one training step too */
static void compare_net(const char *what, int argc, char **argv, int n_in, int rank, int s0, int s1, int s2) {
    nmz_net *a = NULL, *b = NULL;
    nmz_model_env env;
    nmz_tensor x = NMZ_TENSOR_EMPTY, t = NMZ_TENSOR_EMPTY;
    const nmz_tensor *ya, *yb;
    int64_t n_out, i, B = 8;
    int64_t shape[4];
    float *ra = NULL;
    double d;
    memset(&env, 0, sizeof env);
    CHECK_OK(nmz_model_new(argc, argv, &env, &a));
    CHECK_OK(nmz_model_new(argc, argv, &env, &b));
    if (!a || !b) return;
    shape[0] = B, shape[1] = s0, shape[2] = s1, shape[3] = s2;
    CHECK_OK(nmz_tensor_init(&x, rank + 1, shape));
    for (i = 0; i < B * n_in; i++) x.data[i] = r01() + 0.5f;
    n_out = nmz_net_output_size(a);
    shape[1] = n_out;
    CHECK_OK(nmz_tensor_init(&t, 2, shape));
    for (i = 0; i < B * n_out; i++) t.data[i] = 0.0f;
    for (i = 0; i < B; i++) t.data[i * n_out + i % n_out] = 1.0f;
    CHECK_OK(nmz_cpu_kernels_set_thread(NMZ_CPU_REFERENCE));
    CHECK_OK(nmz_net_forward(a, &x, &ya));
    ra = malloc(ya->size * sizeof *ra);
    memcpy(ra, nmz__hr(ya), ya->size * sizeof *ra);
    CHECK_OK(nmz_cpu_kernels_set_thread(NMZ_CPU_FAST));
    CHECK_OK(nmz_net_forward(b, &x, &yb));
    d = rel_diff(nmz__hr(yb), ra, ya->size);
    if (d > 1e-5) CHECK_MSG(0, "%s: forward differs by %.2e (tolerance 1e-5)", what, d);
    { /* one step of SGD on each: the weights stay within 1e-5 too */
        double la = 0, lb = 0;
        size_t p, worst_n = 0;
        double worst = 0;
        int li;
        CHECK_OK(nmz_cpu_kernels_set_thread(NMZ_CPU_REFERENCE));
        CHECK_OK(nmz_net_backward(a, &t, &la));
        CHECK_OK(nmz_net_update(a, 0.1f, 0.0f));
        CHECK_OK(nmz_cpu_kernels_set_thread(NMZ_CPU_FAST));
        CHECK_OK(nmz_net_backward(b, &t, &lb));
        CHECK_OK(nmz_net_update(b, 0.1f, 0.0f));
        if (fabs(la - lb) > 1e-5 * (1.0 + fabs(la))) CHECK_MSG(0, "%s: loss %.9g reference, %.9g fast", what, la, lb);
        for (li = 0; li < nmz_net_layer_count(a); li++) {
            nmz_layer *la_ = nmz_net_layer(a, li), *lb_ = nmz_net_layer(b, li);
            int q;
            for (q = 0; q < nmz_layer_param_count(la_); q++) {
                const nmz_tensor *wa = nmz_layer_param_value(la_, q), *wb = nmz_layer_param_value(lb_, q);
                double dd = rel_diff(nmz__hr(wb), nmz__hr(wa), wa->size);
                if (dd > worst) worst = dd, worst_n = (size_t)li;
            }
        }
        (void)p;
        if (worst > 1e-5) CHECK_MSG(0, "%s: weights after a step differ by %.2e (layer %lu; tolerance 1e-5)", what, worst,
                                    (unsigned long)worst_n);
    }
    CHECK_OK(nmz_cpu_kernels_set_thread(-1));
    free(ra);
    nmz_tensor_free(&x);
    nmz_tensor_free(&t);
    nmz_net_free(a);
    nmz_net_free(b);
}

static void test_fast_nets(void) {
    char *mlp[] = {"20", "32:relu", "16:tanh", "4:softmax", "--loss", "ce", "--normalize", "none", "--seed", "3"};
    char *cnn[] = {"1x12x12", "4:conv:k=3:relu", "4:pool:k=2", "6:conv:k=3:relu:pad=same", "8:relu", "3:softmax", "--loss", "ce",
                   "--normalize", "none", "--seed", "4"};
    char *lstm[] = {"7x5", "12:lstm", "8:gru", "8:last", "2:linear", "--loss", "mse", "--normalize", "none", "--seed", "5"};
    char *gpt[] = {"8x6", "16:proj", "16:heads=2:ff=32:gelu", "16:mean", "3:linear", "--loss", "mse", "--normalize", "none",
                   "--seed", "6"};
    compare_net("mlp", 10, mlp, 20, 1, 20, 1, 1);
    compare_net("cnn", 12, cnn, 144, 3, 1, 12, 12);
    compare_net("lstm+gru", 11, lstm, 35, 2, 7, 5, 1);
    compare_net("transformer", 11, gpt, 48, 2, 8, 6, 1);
}

/* the selection: the process-wide and the thread's choice; tracing and gradcheck stay on the reference */
static int g_events;
static void count_ev(const nmz_trace_event *ev, void *u) {
    (void)ev;
    (void)u;
    g_events++;
}

static void test_fast_selection(void) {
    nmz_cpu_kernels k;
    CHECK(nmz_cpu_kernels_get() == NMZ_CPU_REFERENCE); /* the library's default */
    CHECK_OK(nmz_cpu_kernels_parse("fast", &k));
    CHECK(k == NMZ_CPU_FAST && !strcmp(nmz_cpu_kernels_name(k), "fast"));
    CHECK_STATUS(nmz_cpu_kernels_parse("quick", &k), NMZ_ERR_ARG);
    CHECK_OK(nmz_cpu_kernels_set(NMZ_CPU_FAST));
    CHECK(nmz_cpu_kernels_get() == NMZ_CPU_FAST);
    CHECK_OK(nmz_cpu_kernels_set_thread(NMZ_CPU_REFERENCE)); /* this thread's choice wins */
    CHECK(nmz_cpu_kernels_get() == NMZ_CPU_REFERENCE);
    CHECK_OK(nmz_cpu_kernels_set_thread(-1));
    CHECK(nmz_cpu_kernels_get() == NMZ_CPU_FAST);
    CHECK(!strcmp(nmz_cpu_fast_isa(), "avx2+fma") || !strcmp(nmz_cpu_fast_isa(), "portable C"));
    { /* a gradient check with the fast kernels selected: the reference's numbers, so it passes */
        char *args[] = {"4", "6:tanh", "2:linear", "--loss", "mse", "--normalize", "none", "--seed", "2"};
        nmz_model_env env;
        nmz_net *net = NULL;
        nmz_tensor x = NMZ_TENSOR_EMPTY, t = NMZ_TENSOR_EMPTY, x1 = NMZ_TENSOR_EMPTY;
        nmz_gradcheck_result gr;
        int i;
        int64_t shape[2] = {3, 4};
        const nmz_tensor *y;
        float ref[6], fast[6];
        memset(&env, 0, sizeof env);
        CHECK_OK(nmz_model_new(9, args, &env, &net));
        CHECK_OK(nmz_tensor_init(&x, 2, shape));
        shape[1] = 2;
        CHECK_OK(nmz_tensor_init(&t, 2, shape));
        for (i = 0; i < 12; i++) x.data[i] = r01();
        for (i = 0; i < 6; i++) t.data[i] = r01();
        CHECK_OK(nmz_net_gradcheck(net, &x, &t, 1e-3, 1e-4, 2e-2, &gr));
        CHECK(gr.failures == 0);
        /* a traced forward pass computes the reference's numbers */
        CHECK_OK(nmz_cpu_kernels_set_thread(NMZ_CPU_REFERENCE));
        CHECK_OK(nmz_net_forward(net, &x, &y));
        memcpy(ref, nmz__hr(y), sizeof ref);
        CHECK_OK(nmz_cpu_kernels_set_thread(-1));
        nmz_net_set_trace(net, count_ev, NULL);
        CHECK_OK(nmz_net_forward(net, &x, &y));
        memcpy(fast, nmz__hr(y), sizeof fast);
        nmz_net_set_trace(net, NULL, NULL);
        CHECK(g_events > 0 && !memcmp(ref, fast, sizeof ref));
        (void)x1;
        nmz_tensor_free(&x);
        nmz_tensor_free(&t);
        nmz_net_free(net);
    }
    CHECK_OK(nmz_cpu_kernels_set(NMZ_CPU_REFERENCE));
}

/* nmz_threads_set: the count the library's parallel regions use, set in the program (a
 * server's configuration); the same numbers at any count, with the fast kernels and the reference */
static void test_threads_set(void) {
    const int M = 200, N = 300, K = 400, t0 = nmz_threads();
    float *A = malloc((size_t)M * K * sizeof *A), *B = malloc((size_t)K * N * sizeof *B);
    float *C[2], *R[2];
    size_t i;
    int k;
    for (k = 0; k < 2; k++) {
        C[k] = malloc((size_t)M * N * sizeof *C[k]);
        R[k] = malloc((size_t)M * N * sizeof *R[k]);
    }
    for (i = 0; i < (size_t)M * K; i++) A[i] = r01();
    for (i = 0; i < (size_t)K * N; i++) B[i] = r01();
    CHECK_STATUS(nmz_threads_set(-1), NMZ_ERR_ARG);
    CHECK_STATUS(nmz_threads_set(4097), NMZ_ERR_ARG);
    for (k = 0; k < 2; k++) {
        const int n = k == 0 ? 1 : 3;
        CHECK_OK(nmz_threads_set(n));
#ifdef _OPENMP
        CHECK(nmz_threads() == n);
#else
        CHECK(nmz_threads() == 1); /* no OpenMP: one thread whatever is set */
#endif
        CHECK_OK(nmz_matmul_fast(M, N, K, A, B, C[k], 0));
        CHECK_OK(nmz_matmul(M, N, K, A, B, R[k], 0));
    }
    CHECK(!memcmp(C[0], C[1], (size_t)M * N * sizeof *C[0])); /* the fast kernels: 1 thread == 3 */
    CHECK(!memcmp(R[0], R[1], (size_t)M * N * sizeof *R[0])); /* the reference too */
    CHECK_OK(nmz_threads_set(0));
    CHECK(nmz_threads() == t0); /* OpenMP's own default again */
    free(A), free(B);
    for (k = 0; k < 2; k++) free(C[k]), free(R[k]);
}

/* the AVX2 kernels (intrinsics) and the portable ones (eight-float structs) do the same float
 * operations in the same order: the same bits, for every kernel, at every length (the vector body and the
 * scalar tail), on values that reach the clamps and the polynomials' switch points */
static void fill_vals(float *v, size_t n, int k) {
    size_t i;
    for (i = 0; i < n; i++) {
        float x = (r01() - 0.5f) * 8.0f;
        if (i % 11 == 3) x = (float)k * 13.0f - 100.0f; /* far out: exp's clamps, tanh's and erf's tails */
        if (i % 13 == 5) x = 0.6249f + 0.0002f * (float)(i % 3); /* tanh's switch at 0.625 */
        if (i % 17 == 7) x = 0.0f;
        v[i] = x;
    }
}

static void test_fast_ops_avx2_equals_c(void) {
    const nmz_fast_ops *c = &nmz__fast_ops_table_c, *a = &nmz__fast_ops_table_avx2;
    static const nmz_act acts[] = {NMZ_ACT_SIGMOID, NMZ_ACT_TANH, NMZ_ACT_RELU, NMZ_ACT_LEAKY_RELU, NMZ_ACT_GELU,
                                   NMZ_ACT_GELU_TANH};
    enum { MAXN = 41 * 4 * 3 };
    float x[MAXN], y[MAXN], z[MAXN], w[MAXN], o1[MAXN], o2[MAXN], p1[MAXN], p2[MAXN], q1[MAXN], q2[MAXN];
    float r1[MAXN], r2[MAXN];
    int n, k, same = 1, kernels = 0;
    if (strcmp(nmz_cpu_fast_isa(), "avx2+fma")) {
        printf("(no AVX2 here: skipped) ");
        return;
    }
#define SAME(p, q, m) (same &= !memcmp((p), (q), (size_t)(m) * sizeof(float)))
    for (n = 1; n <= 41; n++) {
        fill_vals(x, MAXN, n);
        fill_vals(y, MAXN, n + 1);
        for (k = 0; k < (int)(sizeof acts / sizeof acts[0]); k++) {
            c->act_forward(acts[k], 0.01f, (size_t)n, x, o1);
            a->act_forward(acts[k], 0.01f, (size_t)n, x, o2);
            SAME(o1, o2, n);
            c->act_backward(acts[k], 0.01f, (size_t)n, x, y, o1);
            a->act_backward(acts[k], 0.01f, (size_t)n, x, y, o2);
            SAME(o1, o2, n);
        }
        { /* LSTM: 2 rows of H = n cells */
            nmz_rows ga, gb, cp, cc1, cc2, h1, h2, d, hn, cn1, cn2, da1, da2;
            const int H = n, G = 4 * n;
            memcpy(p1, x, sizeof(float) * (size_t)(2 * G));
            memcpy(p2, x, sizeof(float) * (size_t)(2 * G));
            ga.p = p1, ga.ld = G;
            gb.p = p2, gb.ld = G;
            cp.p = y, cp.ld = H;
            cc1.p = q1, cc1.ld = H;
            cc2.p = q2, cc2.ld = H;
            h1.p = r1, h1.ld = H;
            h2.p = r2, h2.ld = H;
            c->lstm_forward(2, H, ga, cp, cc1, h1);
            a->lstm_forward(2, H, gb, cp, cc2, h2);
            SAME(p1, p2, 2 * G);
            SAME(q1, q2, 2 * H);
            SAME(r1, r2, 2 * H);
            d.p = y + 5, d.ld = H;
            hn.p = x + 3, hn.ld = H;
            memcpy(o1, x + 7, sizeof(float) * (size_t)(2 * H));
            memcpy(o2, x + 7, sizeof(float) * (size_t)(2 * H));
            cn1.p = o1, cn1.ld = H;
            cn2.p = o2, cn2.ld = H;
            da1.p = z, da1.ld = G;
            da2.p = w, da2.ld = G;
            c->lstm_backward(2, H, ga, cc1, cp, d, hn, cn1, da1);
            a->lstm_backward(2, H, ga, cc1, cp, d, hn, cn2, da2);
            SAME(z, w, 2 * G);
            SAME(o1, o2, 2 * H);
        }
        { /* GRU: 2 rows, 3H gates */
            nmz_rows ga, gb, hp, rh1, rh2, h1, h2, d, hn, da1, da2, dr1, dr2, drh, dn1, dn2;
            const int H = n, G = 3 * n;
            memcpy(p1, x, sizeof(float) * (size_t)(2 * G));
            memcpy(p2, x, sizeof(float) * (size_t)(2 * G));
            ga.p = p1, ga.ld = G;
            gb.p = p2, gb.ld = G;
            hp.p = y, hp.ld = H;
            rh1.p = q1, rh1.ld = H;
            rh2.p = q2, rh2.ld = H;
            c->gru_forward1(2, H, ga, hp, rh1);
            a->gru_forward1(2, H, gb, hp, rh2);
            h1.p = r1, h1.ld = H;
            h2.p = r2, h2.ld = H;
            c->gru_forward2(2, H, ga, hp, h1);
            a->gru_forward2(2, H, gb, hp, h2);
            SAME(p1, p2, 2 * G);
            SAME(q1, q2, 2 * H);
            SAME(r1, r2, 2 * H);
            d.p = y + 3, d.ld = H;
            hn.p = x + 5, hn.ld = H;
            da1.p = z, da1.ld = G;
            da2.p = w, da2.ld = G;
            dr1.p = o1, dr1.ld = H;
            dr2.p = o2, dr2.ld = H;
            c->gru_backward1(2, H, ga, hp, d, hn, da1, dr1, rh1);
            a->gru_backward1(2, H, ga, hp, d, hn, da2, dr2, rh2);
            SAME(z, w, 2 * G);
            SAME(o1, o2, 2 * H);
            SAME(q1, q2, 2 * H);
            drh.p = x + 9, drh.ld = H;
            dn1.p = r1, dn1.ld = H;
            dn2.p = r2, dn2.ld = H;
            c->gru_backward2(2, H, ga, hp, drh, dr1, da1, dn1);
            a->gru_backward2(2, H, ga, hp, drh, dr1, da2, dn2);
            SAME(z, w, 2 * G);
            SAME(r1, r2, 2 * H);
        }
        { /* LayerNorm, 3 rows of D = n */
            float m1[3], m2[3], s1[3], s2[3];
            c->layernorm_forward(3, n, 1e-5f, x, y, y + 7, o1, p1, m1, s1);
            a->layernorm_forward(3, n, 1e-5f, x, y, y + 7, o2, p2, m2, s2);
            SAME(o1, o2, 3 * n);
            SAME(p1, p2, 3 * n);
            SAME(m1, m2, 3);
            SAME(s1, s2, 3);
            memset(q1, 0, sizeof(float) * (size_t)(2 * n));
            memset(q2, 0, sizeof(float) * (size_t)(2 * n));
            c->layernorm_backward(3, n, y, p1, s1, x, r1, q1, q1 + n);
            a->layernorm_backward(3, n, y, p1, s1, x, r2, q2, q2 + n);
            SAME(r1, r2, 3 * n);
            SAME(q1, q2, 2 * n);
        }
        { /* attention: one batch row, 2 heads of d = n, T = 5 */
            const int Hh = 2, T = 5, E = Hh * n;
            static float qkv[5 * 3 * 2 * 41], P1[2 * 5 * 5], P2[2 * 5 * 5], c1[5 * 2 * 41], c2[5 * 2 * 41];
            static float dq1[5 * 3 * 2 * 41], dq2[5 * 3 * 2 * 41], dP1[2 * 5 * 5], dP2[2 * 5 * 5];
            const nmz_attn_dims g = {1, Hh, 1, T, T, 0, n, (size_t)3 * E, (size_t)3 * E, (size_t)E, (size_t)E, 0};
            const nmz_attn_dims gq = {1, Hh, Hh, T, T, 0, n, (size_t)3 * E, (size_t)3 * E, (size_t)E, (size_t)E, 0};
            int hh;
            fill_vals(qkv, (size_t)(T * 3 * E), n + 2);
            memset(dq1, 0, sizeof dq1);
            memset(dq2, 0, sizeof dq2);
            c->attend(&gq, qkv, qkv + E, P1, c1, 0, 0); /* grouped: both query heads read key | value head 0 */
            a->attend(&gq, qkv, qkv + E, P2, c2, 0, 0);
            SAME(P1, P2, Hh * T * T);
            SAME(c1, c2, T * E);
            for (hh = 0; hh < Hh; hh++) {
                c->attend(&g, qkv, qkv + E, P1, c1, 0, hh);
                a->attend(&g, qkv, qkv + E, P2, c2, 0, hh);
            }
            SAME(P1, P2, Hh * T * T);
            SAME(c1, c2, T * E);
            for (hh = 0; hh < Hh; hh++) {
                c->attend_back(&g, qkv, qkv + E, P1, c1, dP1, dq1, dq1 + E, 0, hh, NULL);
                a->attend_back(&g, qkv, qkv + E, P1, c1, dP2, dq2, dq2 + E, 0, hh, NULL);
            }
            SAME(dP1, dP2, Hh * T * T);
            SAME(dq1, dq2, T * 3 * E);
            memset(dq1, 0, sizeof dq1);
            memset(dq2, 0, sizeof dq2);
            c->attend_back(&gq, qkv, qkv + E, P1, c1, dP1, dq1, dq1 + E, 0, 0, NULL); /* grouped: both heads' into head 0's */
            a->attend_back(&gq, qkv, qkv + E, P1, c1, dP2, dq2, dq2 + E, 0, 0, NULL);
            SAME(dP1, dP2, Hh * T * T);
            SAME(dq1, dq2, T * 3 * E);
            { /* no dP: a row at a time, the same gradients */
                static float dq3[5 * 3 * 2 * 41], row[5];
                memset(dq3, 0, sizeof dq3);
                a->attend_back(&gq, qkv, qkv + E, P1, c1, NULL, dq3, dq3 + E, 0, 0, row);
                SAME(dq2, dq3, T * 3 * E);
            }
        }
        { /* Adam, SGD, the normalization, softmax, the losses */
            double l1, l2;
            memcpy(o1, x, sizeof(float) * (size_t)n);
            memcpy(o2, x, sizeof(float) * (size_t)n);
            memcpy(p1, y, sizeof(float) * (size_t)n);
            memcpy(p2, y, sizeof(float) * (size_t)n);
            for (k = 0; k < n; k++) q1[k] = q2[k] = y[k] * y[k];
            c->adam((size_t)n, 1e-3f, 0.9f, 0.999f, 1e-8f, 0.1f, 0.001f, 0.01f, o1, x + 3, p1, q1);
            a->adam((size_t)n, 1e-3f, 0.9f, 0.999f, 1e-8f, 0.1f, 0.001f, 0.01f, o2, x + 3, p2, q2);
            SAME(o1, o2, n);
            SAME(p1, p2, n);
            SAME(q1, q2, n);
            for (k = 0; k < 2; k++) {
                c->sgd_velocity((size_t)n, 0.1f, 0.9f, k, x, y, o1);
                a->sgd_velocity((size_t)n, 0.1f, 0.9f, k, x, y, o2);
                SAME(o1, o2, n);
            }
            {
                float off[2] = {0.5f, -1.0f}, sc[2] = {2.0f, 0.25f};
                memcpy(o1, x, sizeof(float) * (size_t)(4 * n));
                memcpy(o2, x, sizeof(float) * (size_t)(4 * n));
                c->norm_apply((size_t)(4 * n), (size_t)(2 * n), (size_t)n, 2, off, sc, o1, 0);
                a->norm_apply((size_t)(4 * n), (size_t)(2 * n), (size_t)n, 2, off, sc, o2, 0);
                SAME(o1, o2, 4 * n);
            }
            c->softmax(3, n, x, o1);
            a->softmax(3, n, x, o2);
            SAME(o1, o2, 3 * n);
            for (k = 0; k < 2; k++) {
                l1 = c->loss_value(k, 3, n, o1, y, k ? x : NULL);
                l2 = a->loss_value(k, 3, n, o1, y, k ? x : NULL);
                same &= l1 == l2;
                c->loss_grad(k, 3, n, o1, y, p1);
                a->loss_grad(k, 3, n, o1, y, p2);
                SAME(p1, p2, 3 * n);
            }
        }
    }
#undef SAME
    kernels = 18;
    CHECK_MSG(same, "the AVX2 and the portable kernels differ%s", "");
    printf("(%d kernels, lengths 1..41: the same bits) ", kernels);
}

/* the convolution's and the LSTM's batch on the threads, in a fixed partition: a forward pass and a
 * training step give the same bits at 1 and at 3 threads (29 rows: groups of 4 with a remainder, LSTM parts of
 * 8, 8 and 13) */
static void step_at(int threads, int argc, char **argv, int n_in, int rank, int s0, int s1, int s2, float **out,
                    size_t *n_out_vals, float **wts, size_t *n_w) {
    nmz_net *net = NULL;
    nmz_model_env env;
    nmz_tensor x = NMZ_TENSOR_EMPTY, t = NMZ_TENSOR_EMPTY;
    const nmz_tensor *y;
    int64_t n_out, i, B = 29;
    int k, q;
    int64_t shape[4];
    double loss = 0;
    size_t at = 0;
    unsigned saved = g_seed;
    memset(&env, 0, sizeof env);
    g_seed = 1234;
    CHECK_OK(nmz_threads_set(threads));
    CHECK_OK(nmz_model_new(argc, argv, &env, &net));
    if (!net) return;
    shape[0] = B, shape[1] = s0, shape[2] = s1, shape[3] = s2;
    CHECK_OK(nmz_tensor_init(&x, rank + 1, shape));
    for (i = 0; i < B * n_in; i++) x.data[i] = r01() + 0.5f;
    n_out = nmz_net_output_size(net);
    shape[1] = n_out;
    CHECK_OK(nmz_tensor_init(&t, 2, shape));
    for (i = 0; i < B * n_out; i++) t.data[i] = i % 3 == 0 ? 1.0f : 0.0f;
    CHECK_OK(nmz_cpu_kernels_set_thread(NMZ_CPU_FAST));
    CHECK_OK(nmz_net_forward(net, &x, &y));
    *n_out_vals = y->size;
    *out = malloc(y->size * sizeof **out);
    memcpy(*out, nmz__hr(y), y->size * sizeof **out);
    CHECK_OK(nmz_net_backward(net, &t, &loss));
    CHECK_OK(nmz_net_update(net, 0.05f, 0.9f));
    *n_w = 0;
    for (k = 0; k < nmz_net_layer_count(net); k++)
        for (q = 0; q < nmz_layer_param_count(nmz_net_layer(net, k)); q++)
            *n_w += nmz_layer_param_value(nmz_net_layer(net, k), q)->size;
    *wts = malloc(*n_w * sizeof **wts);
    for (k = 0; k < nmz_net_layer_count(net); k++)
        for (q = 0; q < nmz_layer_param_count(nmz_net_layer(net, k)); q++) {
            const nmz_tensor *w = nmz_layer_param_value(nmz_net_layer(net, k), q);
            memcpy(*wts + at, nmz__hr(w), w->size * sizeof **wts);
            at += w->size;
        }
    CHECK_OK(nmz_cpu_kernels_set_thread(-1));
    CHECK_OK(nmz_threads_set(0));
    nmz_tensor_free(&x);
    nmz_tensor_free(&t);
    nmz_net_free(net);
    g_seed = saved;
}

static void test_fast_batch_threads(void) {
    char *cnn[] = {"1x12x12", "6:conv:k=3:relu", "6:pool:k=2", "8:conv:k=3:relu:pad=same", "10:relu", "3:softmax", "--loss", "ce",
                   "--normalize", "none", "--seed", "4"};
    char *lstm[] = {"9x5", "16:lstm", "16:last", "3:linear", "--loss", "mse", "--normalize", "none", "--seed", "5"};
    int c;
    for (c = 0; c < 2; c++) {
        float *o1 = NULL, *o3 = NULL, *w1 = NULL, *w3 = NULL;
        size_t n1 = 0, n3 = 0, m1 = 0, m3 = 0;
        if (c == 0) {
            step_at(1, 12, cnn, 144, 3, 1, 12, 12, &o1, &n1, &w1, &m1);
            step_at(3, 12, cnn, 144, 3, 1, 12, 12, &o3, &n3, &w3, &m3);
        } else {
            step_at(1, 10, lstm, 45, 2, 9, 5, 1, &o1, &n1, &w1, &m1);
            step_at(3, 10, lstm, 45, 2, 9, 5, 1, &o3, &n3, &w3, &m3);
        }
        CHECK_MSG(o1 && o3 && n1 == n3 && !memcmp(o1, o3, n1 * sizeof *o1), "%s: the forward pass differs at 3 threads",
                  c ? "lstm" : "cnn");
        CHECK_MSG(w1 && w3 && m1 == m3 && !memcmp(w1, w3, m1 * sizeof *w1), "%s: the weights after a step differ at 3 threads",
                  c ? "lstm" : "cnn");
        free(o1), free(o3), free(w1), free(w3);
    }
}

const test_case cpu_fast_tests[] = {
    {"fast_gemm_matches", test_fast_gemm_matches},
    {"fast_gemm_strides", test_fast_gemm_strides},
    {"fast_gemm_deterministic", test_fast_gemm_deterministic},
    {"fast_nets", test_fast_nets},
    {"fast_selection", test_fast_selection},
    {"threads_set", test_threads_set},
    {"fast_ops_avx2_equals_c", test_fast_ops_avx2_equals_c},
    {"fast_batch_threads", test_fast_batch_threads},
    {NULL, NULL},
};
