/* bench_gpu.c — training steps on the GPU, timed per step, for the GPU
 * driver guide (DESIGN decisions 210-212) and the CUDA graphs of small nets:
 *
 *   bench_gpu conv B C H W F K [S P] one convolution block: conv F×K×K
 *                                    (stride S, padding P) → relu → global
 *                                    average pool → dense 10 → softmax/CE
 *   bench_gpu mlp B IN H1 H2 OUT     an MLP (relu, relu, linear/MSE)
 *   options: --steps N (timed, after 5 untimed), --driver native|cudnn,
 *            --graphs on|off, --lr X
 *
 * A step is one mini-batch: forward, backward, Adam. The time is the median
 * of the timed steps' intervals (from one on_batch callback to the next:
 * each callback reads the batch's loss, so every step has synchronised).
 * The last line is machine-readable:
 *   RESULT kind driver graphs shape ms_per_step peak_MiB loss */
#include "neuromz.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now(void) {
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return (double)ts.tv_sec + ts.tv_nsec * 1e-9;
}

#define TRY(expr)                                                                                                    \
    do {                                                                                                             \
        if ((expr) != NMZ_OK) {                                                                                      \
            fprintf(stderr, "%s failed: %s\n", #expr, nmz_last_error());                                             \
            exit(1);                                                                                                 \
        }                                                                                                            \
    } while (0)

typedef struct timing {
    double last, *dt;
    int n, cap, skip;
    double loss;
} timing;

static int on_batch(const nmz_batch_info *info, void *ud) {
    timing *t = ud;
    double x = now();
    if (t->last > 0 && t->skip <= 0 && t->n < t->cap) t->dt[t->n++] = x - t->last;
    if (t->skip > 0) t->skip--;
    t->last = x;
    t->loss = info->loss;
    return 0;
}

static int cmp_d(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

int main(int argc, char **argv) {
    const char *kind = argc > 1 ? argv[1] : "", *driver = "native", *graphs = NULL;
    int steps = 50, i, nums[12], nn = 0, B, in_rank, in_shape[3], n_in, n_out, classes = 0;
    double lr = 1e-3;
    nmz_net *net = NULL;
    nmz_dataset *ds = NULL;
    nmz_train_opts o;
    nmz_train_result res;
    nmz_device_info di;
    timing t;
    float *x, *y;
    char shape[96];
    for (i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--steps") && i + 1 < argc) steps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--driver") && i + 1 < argc) driver = argv[++i];
        else if (!strcmp(argv[i], "--graphs") && i + 1 < argc) graphs = argv[++i];
        else if (!strcmp(argv[i], "--lr") && i + 1 < argc) lr = atof(argv[++i]);
        else if (nn < 12) nums[nn++] = atoi(argv[i]);
    }
    if (!strcmp(kind, "conv") && nn >= 6) {
        int C = nums[1], H = nums[2], W = nums[3], F = nums[4], K = nums[5], S = nn > 6 ? nums[6] : 1,
            P = nn > 7 ? nums[7] : K / 2, OH, OW;
        B = nums[0];
        in_rank = 3;
        in_shape[0] = C;
        in_shape[1] = H;
        in_shape[2] = W;
        OH = (H + 2 * P - K) / S + 1;
        OW = (W + 2 * P - K) / S + 1;
        TRY(nmz_net_create(&net, 3, in_shape, 7));
        TRY(nmz_net_add(net, nmz_layer_conv2d(F, K, K, S, P, NMZ_INIT_AUTO)));
        TRY(nmz_net_add(net, nmz_layer_activation(NMZ_ACT_RELU, 0)));
        TRY(nmz_net_add(net, nmz_layer_pool2d(NMZ_POOL_AVG, OH, OW, OH, OW)));
        TRY(nmz_net_add(net, nmz_layer_flatten()));
        TRY(nmz_net_add_dense(net, 10, NMZ_ACT_SOFTMAX, NMZ_INIT_AUTO));
        TRY(nmz_net_set_loss(net, NMZ_LOSS_CROSS_ENTROPY));
        n_in = C * H * W;
        n_out = 10;
        classes = 1;
        snprintf(shape, sizeof shape, "%dx%dx%dx%d->%dk%ds%dp%d", B, C, H, W, F, K, S, P);
    } else if (!strcmp(kind, "mlp") && nn >= 5) {
        B = nums[0];
        in_rank = 1;
        in_shape[0] = nums[1];
        TRY(nmz_net_create(&net, 1, in_shape, 7));
        TRY(nmz_net_add_dense(net, nums[2], NMZ_ACT_RELU, NMZ_INIT_AUTO));
        TRY(nmz_net_add_dense(net, nums[3], NMZ_ACT_RELU, NMZ_INIT_AUTO));
        TRY(nmz_net_add_dense(net, nums[4], NMZ_ACT_LINEAR, NMZ_INIT_AUTO));
        TRY(nmz_net_set_loss(net, NMZ_LOSS_MSE));
        n_in = nums[1];
        n_out = nums[4];
        snprintf(shape, sizeof shape, "%dx%d-%d-%d-%d", B, nums[1], nums[2], nums[3], nums[4]);
    } else {
        fprintf(stderr, "usage: bench_gpu conv B C H W F K [S P] | mlp B IN H1 H2 OUT  [--steps N] [--driver "
                        "native|cudnn] [--graphs on|off]\n");
        return 2;
    }
#ifdef NMZ_HAVE_GPU_DRIVER
    {
        nmz_gpu_driver d;
        if (nmz_gpu_driver_parse(driver, &d) != NMZ_OK) {
            fprintf(stderr, "--driver: %s\n", nmz_last_error());
            return 2;
        }
        TRY(nmz_gpu_driver_set(d));
    }
#else
    if (strcmp(driver, "native")) {
        fprintf(stderr, "this library has no GPU driver choice (native only)\n");
        return 2;
    }
#endif
#ifdef NMZ_HAVE_CUDA_GRAPHS
    if (graphs) TRY(nmz_cuda_graphs_set(!strcmp(graphs, "on")));
#else
    if (graphs && strcmp(graphs, "off")) {
        fprintf(stderr, "this library has no CUDA graphs\n");
        return 2;
    }
#endif
    TRY(nmz_backend_select("cuda"));
    /* data: (5 + steps) batches of random inputs, targets one class per sample (or values) */
    {
        size_t rows = (size_t)B * (size_t)(steps + 5), k;
        uint64_t s = 88172645463325252ull;
        x = malloc(rows * (size_t)n_in * sizeof *x);
        y = calloc(rows * (size_t)n_out, sizeof *y);
        if (!x || !y) return 1;
        for (k = 0; k < rows * (size_t)n_in; k++) {
            s ^= s << 13, s ^= s >> 7, s ^= s << 17;
            x[k] = (float)((double)(s >> 11) / 9007199254740992.0 * 2.0 - 1.0);
        }
        for (k = 0; k < rows; k++) {
            if (classes) y[k * (size_t)n_out + k % (size_t)n_out] = 1.0f;
            else {
                int j;
                for (j = 0; j < n_out; j++) y[k * (size_t)n_out + j] = x[k * (size_t)n_in + (size_t)j % (size_t)n_in];
            }
        }
        TRY(nmz_dataset_create(&ds, (int)rows, n_in, n_out, x, y));
        if (in_rank == 3) {
            ds->sample_rank = 3;
            memcpy(ds->sample_shape, in_shape, 3 * sizeof *in_shape);
        }
        free(x);
        free(y);
    }
    o = nmz_train_defaults();
    o.optimizer = NMZ_OPT_ADAM;
    o.learning_rate = (float)lr;
    o.batch_size = B;
    o.max_epochs = 1;
    o.target_loss = 0;
    o.val_fraction = 0;
    o.patience = 0;
    o.shuffle = 0;
    o.on_batch = on_batch;
    memset(&t, 0, sizeof t);
    t.cap = steps;
    t.skip = 5;
    t.dt = calloc((size_t)steps + 1, sizeof *t.dt);
    o.user = &t;
    TRY(nmz_net_train(net, ds, &o, &res));
    qsort(t.dt, (size_t)t.n, sizeof *t.dt, cmp_d);
    memset(&di, 0, sizeof di);
    nmz_backend_info(&di);
    printf("%s %s, driver %s, graphs %s: %d steps timed, %.3f ms/step (median), peak %.1f MiB, loss %.6g\n", kind, shape,
           driver, graphs ? graphs : "default", t.n, t.n ? t.dt[t.n / 2] * 1e3 : -1.0, di.mem_peak / 1048576.0, t.loss);
    printf("RESULT %s %s %s %s %.4f %.1f %.6g\n", kind, driver, graphs ? graphs : "default", shape,
           t.n ? t.dt[t.n / 2] * 1e3 : -1.0, di.mem_peak / 1048576.0, t.loss);
    nmz_net_free(net);
    nmz_dataset_free(ds);
    free(t.dt);
    return 0;
}
