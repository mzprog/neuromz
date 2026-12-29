/* bench_cpu.c — CPU benchmarks of the library.
 *
 *   bench_cpu gemm [--kernels fast|reference] [--reps N]
 *       GFLOP/s of C = A·B (and A·Bᵀ, Aᵀ·B) at several sizes. The fast
 *       product is checked against the reference: the largest relative
 *       error is printed beside its speed.
 *   bench_cpu MODEL [--kernels fast|reference] [--epochs N]
 *       MODEL = mlp | cnn | lstm | transformer: an epoch of synthetic data,
 *       the same models as bench/torch_bench.py (sizes in docs/BENCHMARKS.md):
 *         mlp          784 → 256 relu → 128 relu → 10 softmax, 12 800 samples, batch 64
 *         cnn          1x28x28 conv 8 3x3 relu → pool 2 → conv 16 3x3 relu → pool 2 → 64 relu → 10, 3 200, batch 32
 *         lstm         32 steps x 16 features → lstm 64 → last → 1, 3 200, batch 32
 *         transformer  32 x 16 → proj 64 → learned positions → 2 blocks (4 heads, ff 256, gelu) → ln → last → 1
 *       All train with Adam (lr 1e-3) from the weights of seed 42 (a run's
 *       losses are the same every time). Two times: the updates of an epoch
 *       (first batch to last, as PyTorch's loop does them), and the whole
 *       epoch as the library runs it (with its evaluation of the training
 *       set); the first epoch is a warm-up, the best of the others counts.
 *       Peak memory: the process's maximum resident set (one model per run;
 *       on Windows its peak working set).
 * Kernels: the fast ones, as the program uses, unless --kernels reference
 * (the library's default). Threads: OMP_NUM_THREADS (a build with
 * NMZ_OPENMP). The last line of each run is machine-readable: RESULT ... */
#include "neuromz.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#if defined(__unix__) || defined(__APPLE__)
#include <sys/resource.h>
#elif defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <psapi.h> /* GetProcessMemoryInfo: K32GetProcessMemoryInfo in kernel32 (PSAPI_VERSION 2) */
#endif

static double now(void) {
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return (double)ts.tv_sec + ts.tv_nsec * 1e-9;
}

static double peak_mib(void) {
#if defined(__unix__) || defined(__APPLE__)
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
#if defined(__APPLE__)
    return ru.ru_maxrss / 1048576.0;
#else
    return ru.ru_maxrss / 1024.0;
#endif
#elif defined(_WIN32)
    PROCESS_MEMORY_COUNTERS c; /* the peak working set: Windows' maximum resident set */
    if (!GetProcessMemoryInfo(GetCurrentProcess(), &c, sizeof c)) return 0.0;
    return (double)c.PeakWorkingSetSize / 1048576.0;
#else
    return 0.0;
#endif
}

#define TRY(expr)                                                                                                      \
    do {                                                                                                               \
        if ((expr) != NMZ_OK) {                                                                                        \
            fprintf(stderr, "error: %s: %s\n", #expr, nmz_last_error());                                               \
            exit(1);                                                                                                   \
        }                                                                                                              \
    } while (0)

static unsigned g_s = 12345u;
static float rnd(void) { /* a small LCG: the same data in every run */
    g_s = g_s * 1103515245u + 12345u;
    return (float)((g_s >> 8) & 0xffffff) / 16777216.0f;
}

/* --------------------------------------------------------------- GEMM */

static void gemm_bench(int reps) {
    static const int sizes[][3] = {{64, 64, 64},    {128, 128, 128}, {256, 256, 256}, {512, 512, 512}, {1024, 1024, 1024},
                                   {64, 256, 784},  {64, 784, 256},  {1024, 256, 64}, {2048, 64, 64},  {32, 4096, 4096}};
    static const unsigned fl[] = {0, NMZ_MM_TRANS_B, NMZ_MM_TRANS_A};
    static const char *const fn[] = {"A·B", "A·Bt", "At·B"};
    size_t k;
    int f;
    printf("%-18s %-5s %10s %10s %10s  %s\n", "M x N x K", "op", "reference", "fast", "speed-up", "max rel. diff");
    for (k = 0; k < sizeof sizes / sizeof sizes[0]; k++)
        for (f = 0; f < 3; f++) {
            int M = sizes[k][0], N = sizes[k][1], K = sizes[k][2], r, n = reps;
            size_t i;
            float *A = malloc((size_t)M * K * sizeof *A), *B = malloc((size_t)K * N * sizeof *B);
            float *C0 = malloc((size_t)M * N * sizeof *C0), *C1 = malloc((size_t)M * N * sizeof *C1);
            double t0, tr, tf, fl2 = 2.0 * M * N * K, worst = 0.0, scale = 0.0;
            if (f && k != 2 && k != 5 && k != 6) { /* the transposed forms at a few sizes */
                free(A), free(B), free(C0), free(C1);
                continue;
            }
            for (i = 0; i < (size_t)M * K; i++) A[i] = rnd() - 0.5f;
            for (i = 0; i < (size_t)K * N; i++) B[i] = rnd() - 0.5f;
            if (fl2 * n > 4e10) n = (int)(4e10 / fl2) + 1;
            TRY(nmz_matmul(M, N, K, A, B, C0, fl[f]));
            t0 = now();
            for (r = 0; r < n; r++) TRY(nmz_matmul(M, N, K, A, B, C0, fl[f]));
            tr = (now() - t0) / n;
            TRY(nmz_matmul_fast(M, N, K, A, B, C1, fl[f]));
            t0 = now();
            for (r = 0; r < n; r++) TRY(nmz_matmul_fast(M, N, K, A, B, C1, fl[f]));
            tf = (now() - t0) / n;
            for (i = 0; i < (size_t)M * N; i++) scale = fmax(scale, fabs(C0[i]));
            for (i = 0; i < (size_t)M * N; i++) worst = fmax(worst, fabs((double)C0[i] - C1[i]) / (scale > 0 ? scale : 1));
            printf("%5d x %4d x %4d %-5s %8.1f   %8.1f   %8.2fx  %.2e\n", M, N, K, fn[f], fl2 / tr / 1e9, fl2 / tf / 1e9,
                   tr / tf, worst);
            printf("RESULT gemm %d %d %d %s %.3f %.3f %.3e\n", M, N, K, fn[f], fl2 / tr / 1e9, fl2 / tf / 1e9, worst);
            free(A), free(B), free(C0), free(C1);
        }
}

/* -------------------------------------------------------------- models */

typedef struct timer {
    double first, last;
    int batches;
} timer;

static int on_batch(const nmz_batch_info *b, void *u) {
    timer *t = (timer *)u;
    double n = now();
    if (b->batch == 1) {
        t->first = n;
        t->batches = 0;
    }
    t->last = n;
    t->batches++;
    return 0;
}

/* the largest |a − b| over max |b| */
static double rel(const float *a, const float *b, size_t n) {
    double w = 0.0, sc = 0.0;
    size_t i;
    for (i = 0; i < n; i++) sc = fmax(sc, fabs(b[i]));
    for (i = 0; i < n; i++) w = fmax(w, fabs((double)a[i] - b[i]));
    return sc > 0 ? w / sc : w;
}

int main(int argc, char **argv) {
    const char *model = argc > 1 ? argv[1] : "gemm", *kern = "fast"; /* the program's CPU kernels */
    int agree = 0;
    int epochs = 3, reps = 5, i, n, in, out, batch, e, classes = 0;
    nmz_net *net = NULL;
    nmz_dataset *ds = NULL;
    nmz_model_env env;
    nmz_train_opts o;
    nmz_train_result res = {0}; /* printed after the loop: MSVC cannot see that it runs (C4701) */
    nmz_cpu_kernels k;
    char *margs[24];
    int nargs = 0;
    timer t;
    double best_up = 1e30, best_ep = 1e30;
    float *x, *y;
    for (i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--kernels") && i + 1 < argc) kern = argv[++i];
        else if (!strcmp(argv[i], "--epochs") && i + 1 < argc) epochs = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--reps") && i + 1 < argc) reps = atoi(argv[++i]);
    }
    if (!strcmp(model, "agree") && argc > 2) { /* bench_cpu agree MODEL: the fast kernels against the reference */
        agree = 1;
        model = argv[2];
        epochs = 3;
    }
    TRY(nmz_cpu_kernels_parse(kern, &k));
    TRY(nmz_cpu_kernels_set(k));
    if (!strcmp(model, "gemm")) {
        printf("GEMM GFLOP/s, threads %d, fast kernels: %s\n", nmz_threads(), nmz_cpu_fast_isa());
        gemm_bench(reps);
        return 0;
    }
#define ARGS(...)                                                                                                      \
    do {                                                                                                               \
        char *a_[] = {__VA_ARGS__};                                                                                    \
        nargs = (int)(sizeof a_ / sizeof a_[0]);                                                                       \
        memcpy(margs, a_, sizeof a_);                                                                                  \
    } while (0)
    if (!strcmp(model, "mlp")) {
        ARGS("784", "256:relu", "128:relu", "10:softmax", "--loss", "ce");
        n = 12800, in = 784, out = 10, batch = 64, classes = 1;
    } else if (!strcmp(model, "cnn")) {
        ARGS("1x28x28", "8:conv:k=3:relu", "8:pool:k=2", "16:conv:k=3:relu", "16:pool:k=2", "64:relu", "10:softmax", "--loss", "ce");
        n = 3200, in = 784, out = 10, batch = 32, classes = 1;
    } else if (!strcmp(model, "lstm")) {
        ARGS("32x16", "64:lstm", "64:last", "1:linear", "--loss", "mse");
        n = 3200, in = 512, out = 1, batch = 32;
    } else if (!strcmp(model, "transformer")) {
        ARGS("32x16", "64:proj", "64:heads=4:ff=256:gelu", "64:heads=4:ff=256:gelu", "64:last", "1:linear", "--loss",
             "mse");
        n = 3200, in = 512, out = 1, batch = 32;
    } else {
        fprintf(stderr, "usage: bench_cpu gemm|mlp|cnn|lstm|transformer [--kernels fast|reference] [--epochs N]\n");
        return 2;
    }
    margs[nargs++] = "--seed"; /* the weights of 2.0, which gave such models seed 42; without it each run differs */
    margs[nargs++] = "42";
    memset(&env, 0, sizeof env);
    TRY(nmz_model_new(nargs, margs, &env, &net));
    /* the data built in place (nmz_dataset_create would copy it: twice the peak memory) */
    if (!(ds = calloc(1, sizeof *ds)) || !(x = malloc((size_t)n * in * sizeof *x)) || !(y = calloc((size_t)n * out, sizeof *y))) {
        fprintf(stderr, "out of memory\n");
        return 1;
    }
    for (i = 0; i < n * in; i++) x[i] = rnd();
    for (i = 0; i < n; i++) {
        if (classes) y[(size_t)i * out + (int)(rnd() * out) % out] = 1.0f;
        else y[i] = rnd() - 0.5f;
    }
    ds->x = x;
    ds->y = y;
    ds->n_samples = n;
    ds->n_inputs = in;
    ds->n_outputs = out;
    ds->sample_rank = 1;
    ds->sample_shape[0] = in;
    if (!strcmp(model, "cnn")) { /* images [1, 28, 28] */
        ds->sample_rank = 3;
        ds->sample_shape[0] = 1;
        ds->sample_shape[1] = 28;
        ds->sample_shape[2] = 28;
    } else if (in == 512) { /* a sequence [32, 16] */
        ds->sample_rank = 2;
        ds->sample_shape[0] = 32;
        ds->sample_shape[1] = 16;
    }
    if (agree) { /* the same net twice: forward and 1 and 3 epochs, the reference against the fast kernels */
        nmz_net *f = NULL;
        nmz_tensor xb = NMZ_TENSOR_EMPTY;
        const nmz_tensor *yr, *yf;
        int64_t shp[4];
        int r, ep;
        double lr_[2] = {0, 0}, lf_[2] = {0, 0}, fwd;
        float *keep;
        TRY(nmz_model_new(nargs, margs, &env, &f));
        shp[0] = 64;
        for (r = 0; r < ds->sample_rank; r++) shp[r + 1] = ds->sample_shape[r];
        TRY(nmz_tensor_init(&xb, ds->sample_rank + 1, shp));
        memcpy(xb.data, ds->x, (size_t)64 * in * sizeof(float));
        if (nmz_net_normalization(net, NULL, NULL, NULL, NULL) != NMZ_NORM_NONE) { /* fitted first, as training would */
            TRY(nmz_net_fit_normalization(net, ds));
            TRY(nmz_net_fit_normalization(f, ds));
        }
        TRY(nmz_cpu_kernels_set(NMZ_CPU_REFERENCE));
        TRY(nmz_net_forward(net, &xb, &yr));
        keep = malloc(yr->size * sizeof *keep);
        memcpy(keep, yr->data, yr->size * sizeof *keep);
        TRY(nmz_cpu_kernels_set(NMZ_CPU_FAST));
        TRY(nmz_net_forward(f, &xb, &yf));
        fwd = rel(yf->data, keep, yr->size);
        o = *nmz_net_train_config(net);
        o.optimizer = NMZ_OPT_ADAM, o.learning_rate = 1e-3f, o.batch_size = batch, o.max_epochs = 1, o.target_loss = 0;
        o.val_fraction = 0, o.patience = 0;
        for (ep = 1; ep <= 3; ep++) {
            TRY(nmz_cpu_kernels_set(NMZ_CPU_REFERENCE));
            TRY(nmz_net_train(net, ds, &o, &res));
            if (ep == 1 || ep == 3) lr_[ep == 3] = res.loss;
            TRY(nmz_cpu_kernels_set(NMZ_CPU_FAST));
            TRY(nmz_net_train(f, ds, &o, &res));
            if (ep == 1 || ep == 3) lf_[ep == 3] = res.loss;
        }
        printf("%s (%s, threads %d): forward max rel. diff %.2e; loss after 1 epoch %.9g ref, %.9g fast (rel. %.2e); "
               "after 3 epochs %.9g ref, %.9g fast (rel. %.2e)\n",
               model, nmz_cpu_fast_isa(), nmz_threads(), fwd, lr_[0], lf_[0], fabs(lr_[0] - lf_[0]) / fabs(lr_[0]), lr_[1],
               lf_[1], fabs(lr_[1] - lf_[1]) / fabs(lr_[1]));
        printf("RESULT agree %s %s %d %.3e %.3e %.3e\n", model, nmz_cpu_fast_isa(), nmz_threads(), fwd,
               fabs(lr_[0] - lf_[0]) / fabs(lr_[0]), fabs(lr_[1] - lf_[1]) / fabs(lr_[1]));
        free(keep);
        nmz_tensor_free(&xb);
        nmz_net_free(f);
        nmz_net_free(net);
        nmz_dataset_free(ds);
        return 0;
    }
    o = *nmz_net_train_config(net);
    o.optimizer = NMZ_OPT_ADAM;
    o.learning_rate = 1e-3f;
    o.batch_size = batch;
    o.max_epochs = 1;
    o.target_loss = 0;
    o.val_fraction = 0;
    o.patience = 0;
    o.on_batch = on_batch;
    o.user = &t;
    for (e = 0; e < epochs; e++) {
        double t0 = now(), ep;
        TRY(nmz_net_train(net, ds, &o, &res));
        ep = now() - t0;
        if (e == 0 && epochs > 1) continue; /* warm-up */
        if (ep < best_ep) best_ep = ep;
        if (t.batches > 1) {
            double up = (t.last - t.first) * (double)t.batches / (t.batches - 1); /* first to last, scaled to all */
            if (up < best_up) best_up = up;
        }
    }
    printf("%s, kernels %s (%s), threads %d: %lu params, updates %.3f s/epoch, whole epoch %.3f s, loss %.6g, peak %.1f MiB\n",
           model, kern, k == NMZ_CPU_FAST ? nmz_cpu_fast_isa() : "reference loops", nmz_threads(),
           (unsigned long)nmz_net_param_count(net), best_up, best_ep, res.loss, peak_mib());
    printf("RESULT %s %s %d %lu %.4f %.4f %.6g %.1f\n", model, kern, nmz_threads(), (unsigned long)nmz_net_param_count(net), best_up, best_ep,
           res.loss, peak_mib());
    nmz_net_free(net);
    nmz_dataset_free(ds);
    return 0;
}
