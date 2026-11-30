/* test_cpu_fast.c — the fast CPU kernels against the reference (DESIGN
 * decision 208): their tolerances, their determinism, and the selection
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

/* the documented tolerance of a product (decision 208): 1e-5 of the largest output for K ≤ 4096 */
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
    int shape[4], n_out, i, B = 8;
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
        CHECK_OK(nmz_cpu_kernels_set_thread(NMZ_CPU_REFERENCE));
        CHECK_OK(nmz_net_backward(a, &t, &la));
        CHECK_OK(nmz_net_update(a, 0.1f, 0.0f));
        CHECK_OK(nmz_cpu_kernels_set_thread(NMZ_CPU_FAST));
        CHECK_OK(nmz_net_backward(b, &t, &lb));
        CHECK_OK(nmz_net_update(b, 0.1f, 0.0f));
        if (fabs(la - lb) > 1e-5 * (1.0 + fabs(la))) CHECK_MSG(0, "%s: loss %.9g reference, %.9g fast", what, la, lb);
        for (i = 0; i < nmz_net_layer_count(a); i++) {
            nmz_layer *la_ = nmz_net_layer(a, i), *lb_ = nmz_net_layer(b, i);
            int q;
            for (q = 0; q < nmz_layer_param_count(la_); q++) {
                const nmz_tensor *wa = nmz_layer_param_value(la_, q), *wb = nmz_layer_param_value(lb_, q);
                double dd = rel_diff(nmz__hr(wb), nmz__hr(wa), wa->size);
                if (dd > worst) worst = dd, worst_n = (size_t)i;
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
    char *cnn[] = {"1x12x12", "conv:4:3:relu", "pool:2", "conv:6:3:relu:pad=same", "8:relu", "3:softmax", "--loss", "ce",
                   "--normalize", "none", "--seed", "4"};
    char *lstm[] = {"7x5", "lstm:12", "gru:8", "last", "2:linear", "--loss", "mse", "--normalize", "none", "--seed", "5"};
    char *gpt[] = {"8x6", "proj:16", "pos:learned:8", "block:heads=2:ff=32:gelu", "ln", "tmean", "3:linear", "--loss", "mse",
                   "--normalize", "none", "--seed", "6"};
    compare_net("mlp", 10, mlp, 20, 1, 20, 1, 1);
    compare_net("cnn", 12, cnn, 144, 3, 1, 12, 12);
    compare_net("lstm+gru", 11, lstm, 35, 2, 7, 5, 1);
    compare_net("transformer", 13, gpt, 48, 2, 8, 6, 1);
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
        int shape[2] = {3, 4}, i;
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

/* nmz_threads_set (decision 214): the count the library's parallel regions use, set in the program (a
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

const test_case cpu_fast_tests[] = {
    {"fast_gemm_matches", test_fast_gemm_matches},
    {"fast_gemm_strides", test_fast_gemm_strides},
    {"fast_gemm_deterministic", test_fast_gemm_deterministic},
    {"fast_nets", test_fast_nets},
    {"fast_selection", test_fast_selection},
    {"threads_set", test_threads_set},
    {NULL, NULL},
};
