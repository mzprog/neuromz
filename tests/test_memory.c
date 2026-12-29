/* test_memory.c — what training needs in memory, worked out before it runs
 * (nmz_net_train_memory: every layer's buffers and products, the engine's
 * activations, the backend's work space), against the most the library's
 * allocator held while it ran: within 5% for every family, small and large
 * (the small ones alone under the sanitizers), with the reference and the
 * fast CPU kernels. NMZ_MEMORY_TABLE=1 prints the table. */
#include "test.h"

#include "memory_cases.h"
#include "neuromz_layer.h"
#include "internal.h"

#include <stdlib.h>
#include <string.h>

static void test_estimate(void) {
    const int kernels[2] = {NMZ_CPU_REFERENCE, NMZ_CPU_FAST};
    const int table = getenv("NMZ_MEMORY_TABLE") != NULL;
    int k, i;
    for (k = 0; k < 2; k++) {
        CHECK_OK(nmz_cpu_kernels_set_thread(kernels[k]));
        for (i = 0; i < mem_case_count(); i++) {
            mem_case c;
            size_t est = 0, real = 0;
            double off;
            if (mem_case_make(i, &c)) {
                CHECK_MSG(0, "case %d: %s", i, nmz_last_error());
                mem_case_free(&c);
                continue;
            }
            CHECK_OK(mem_case_train(&c, 0, &est, &real));
            off = real ? 100.0 * ((double)est - (double)real) / (double)real : 0.0;
            if (table)
                printf("  %-9s %-16s real %10.3f MiB  estimate %10.3f MiB  %+6.2f%%\n",
                       nmz_cpu_kernels_name((nmz_cpu_kernels)kernels[k]), c.label, (double)real / 1048576.0,
                       (double)est / 1048576.0, off);
            CHECK_MSG(real > 0 && off <= 5.0 && off >= -5.0, "%s (%s kernels): real %zu bytes, estimate %zu (%+.2f%%)",
                      c.label, nmz_cpu_kernels_name((nmz_cpu_kernels)kernels[k]), real, est, off);
            mem_case_free(&c);
        }
    }
    CHECK_OK(nmz_cpu_kernels_set_thread(-1));
}

/* the passes behind the views (show attention, show gates, compare, trace, step, gradcheck), each on a model that
 * has run nothing yet: what the pass's check estimates against the most the library's allocator held while it ran,
 * within 5% for every family of the training cases and SmolLM's and GPT-2's shapes (the small cases alone under the
 * sanitizers), with both CPU kernels */
static void test_passes(void) {
    const int kernels[2] = {NMZ_CPU_REFERENCE, NMZ_CPU_FAST};
    const int table = getenv("NMZ_MEMORY_TABLE") != NULL;
    int k, i, p;
    for (k = 0; k < 2; k++) {
        CHECK_OK(nmz_cpu_kernels_set_thread(kernels[k]));
        for (i = 0; i < mem_pass_case_count(); i++)
            for (p = 0; p < MEM_PASSES; p++) {
                mem_case c;
                size_t est[2], real[2];
                double off;
                if (mem_pass_case_make(i, &c)) {
                    CHECK_MSG(0, "case %d: %s", i, nmz_last_error());
                    mem_case_free(&c);
                    break;
                }
                if (!mem_case_has_pass(&c, (mem_pass)p)) {
                    mem_case_free(&c);
                    continue;
                }
                CHECK_MSG(mem_case_pass(&c, (mem_pass)p, 0, est, real) == NMZ_OK, "%s %s: %s", c.label,
                          mem_pass_name((mem_pass)p), nmz_last_error());
                off = real[0] ? 100.0 * ((double)est[0] - (double)real[0]) / (double)real[0] : 0.0;
                if (table)
                    printf("  %-9s %-18s %-9s real %10.3f MiB  estimate %10.3f MiB  %+7.2f%%\n",
                           nmz_cpu_kernels_name((nmz_cpu_kernels)kernels[k]), c.label, mem_pass_name((mem_pass)p),
                           (double)real[0] / 1048576.0, (double)est[0] / 1048576.0, off);
                CHECK_MSG(real[0] > 0 && off <= 5.0 && off >= -5.0, "%s %s (%s kernels): real %zu bytes, estimate %zu "
                          "(%+.2f%%)", c.label, mem_pass_name((mem_pass)p),
                          nmz_cpu_kernels_name((nmz_cpu_kernels)kernels[k]), real[0], est[0], off);
                mem_case_free(&c);
            }
    }
    CHECK_OK(nmz_cpu_kernels_set_thread(-1));
}

/* the weights of every parameter, in order, into w (n at most); returns how many */
static size_t weights(nmz_net *net, float *w, size_t n) {
    size_t k = 0;
    int64_t j;
    int i, p;
    for (i = 0; i < nmz_net_layer_count(net); i++) {
        nmz_layer *l = nmz_net_layer(net, i);
        for (p = 0; p < nmz_layer_param_count(l); p++) {
            const nmz_tensor *v = nmz_layer_param_value(l, p);
            for (j = 0; j < v->size && k < n; j++) w[k++] = v->data[j];
        }
    }
    return k;
}

/* a step that runs out of memory, in its forward or in its backward, is no step: a clear out-of-memory error,
 * the weights, the step count and the optimizer's state as they were; with the memory back, the same step runs */
static void test_out_of_memory_step(void) {
    enum { B = 64, SMALL = 8, IN = 32, OUT = 4, MAXW = 4096 };
    static float before[MAXW], after[MAXW];
    int k, where;
    int64_t xs[2] = {B, IN}, ts[2] = {B, OUT};
    nmz_tensor x = NMZ_TENSOR_EMPTY, t = NMZ_TENSOR_EMPTY, x1 = NMZ_TENSOR_EMPTY, t1 = NMZ_TENSOR_EMPTY;
    nmz_train_opts o;
    CHECK_OK(nmz_tensor_init(&x, 2, xs));
    CHECK_OK(nmz_tensor_init(&t, 2, ts));
    for (k = 0; k < B * IN; k++) x.data[k] = (float)((k * 37) % 17) / 17.0f;
    for (k = 0; k < B; k++) t.data[k * OUT + k % OUT] = 1.0f;
    xs[0] = ts[0] = SMALL;
    CHECK_OK(nmz_tensor_init(&x1, 2, xs));
    CHECK_OK(nmz_tensor_init(&t1, 2, ts));
    if (!x.data || !t.data || !x1.data || !t1.data) return;
    memcpy(x1.data, x.data, x1.size * sizeof(float));
    memcpy(t1.data, t.data, t1.size * sizeof(float));
    for (where = 0; where < 2; where++) { /* 0: the forward's activations do not fit, 1: the backward's gradients */
        nmz_net *net = NULL;
        nmz_trace_pass pass;
        int64_t t0, opt_t0, opt_t;
        size_t n;
        int64_t shape[1] = {IN};
        CHECK_OK(nmz_net_create(&net, 1, shape, 3));
        if (!net) break;
        CHECK_OK(nmz_net_add_dense(net, 48, NMZ_ACT_RELU, NMZ_INIT_AUTO));
        CHECK_OK(nmz_net_add_dense(net, OUT, NMZ_ACT_SOFTMAX, NMZ_INIT_AUTO));
        CHECK_OK(nmz_net_set_loss(net, NMZ_LOSS_CROSS_ENTROPY));
        CHECK_OK(nmz_net_build(net));
        o = *nmz_net_train_config(net);
        o.optimizer = NMZ_OPT_ADAM;
        CHECK_OK(nmz_net_trace_pass(net, &x1, &t1, &o, 1, 0, -1, &pass)); /* a step of a small batch first */
        nmz_trace_pass_free(&pass);
        if (where == 1) CHECK_OK(nmz_net_forward_mode(net, &x, 1, NULL)); /* the large batch's forward is made */
        n = weights(net, before, MAXW);
        t0 = nmz_net_step(net);
        nmz_net_optimizer_state(net, &opt_t0);
        nmz_memory_limit(nmz_memory_used() + 64); /* nothing more fits */
        CHECK_STATUS(nmz_net_trace_pass(net, &x, &t, &o, 1, 0, -1, &pass), NMZ_ERR_NOMEM);
        /* a step of this size: refused by its check first; after a pass of this size passed it, by the allocation */
        CHECK_MSG(where == 0 ? strstr(nmz_last_error(), "a training step (") && strstr(nmz_last_error(), "is available")
                             : strstr(nmz_last_error(), "out of memory") != NULL,
                  "%s", nmz_last_error());
        nmz_memory_limit(0);
        nmz_net_optimizer_state(net, &opt_t);
        CHECK(nmz_net_step(net) == t0 && opt_t == opt_t0 && weights(net, after, MAXW) == n &&
              !memcmp(before, after, n * sizeof *before));
        CHECK_OK(nmz_net_trace_pass(net, &x, &t, &o, 1, 0, -1, &pass)); /* room again: the same step runs */
        nmz_trace_pass_free(&pass);
        nmz_net_optimizer_state(net, &opt_t);
        CHECK(nmz_net_step(net) == t0 + 1 && opt_t == opt_t0 + 1 && weights(net, after, MAXW) == n &&
              memcmp(before, after, n * sizeof *before) != 0);
        nmz_net_free(net);
    }
    nmz_tensor_free(&x);
    nmz_tensor_free(&t);
    nmz_tensor_free(&x1);
    nmz_tensor_free(&t1);
}

/* before a check refuses for memory, the program's reclaim (nmz_memory_set_reclaim) gives back what it keeps idle
 * (a server's cached models) and the check looks again: the pass runs. With nothing left to give back, a pass is
 * refused as before; a pass that fits does not call it */
typedef struct idle_cache {
    int device, calls;
    nmz_tensor t;
} idle_cache;

static void idle_cache_free(int device, size_t need, size_t available, void *user) {
    idle_cache *c = (idle_cache *)user;
    c->device = device;
    c->calls++;
    CHECK_MSG(need > available, "called for %zu bytes with %zu available", need, available);
    nmz_tensor_free(&c->t);
}

static void test_reclaim(void) {
    enum { B = 64, B2 = 256, IN = 32, CACHE = 16 << 20 }; /* the cache: 64 MiB */
    int k;
    int64_t xs[2] = {B, IN}, xs2[2] = {B2, IN}, cs[1] = {CACHE}, shape[1] = {IN};
    nmz_tensor x = NMZ_TENSOR_EMPTY, x2 = NMZ_TENSOR_EMPTY;
    nmz_net *net = NULL;
    idle_cache c = {0, 0, NMZ_TENSOR_EMPTY};
    CHECK_OK(nmz_tensor_init(&x, 2, xs));
    CHECK_OK(nmz_tensor_init(&x2, 2, xs2));
    CHECK_OK(nmz_net_create(&net, 1, shape, 5));
    if (net && x.data && x2.data) {
        for (k = 0; k < B * IN; k++) x.data[k] = (float)(k % 13) / 13.0f;
        for (k = 0; k < B2 * IN; k++) x2.data[k] = (float)(k % 11) / 11.0f;
        CHECK_OK(nmz_net_add_dense(net, 48, NMZ_ACT_RELU, NMZ_INIT_AUTO));
        CHECK_OK(nmz_net_add_dense(net, 4, NMZ_ACT_SOFTMAX, NMZ_INIT_AUTO));
        CHECK_OK(nmz_net_set_loss(net, NMZ_LOSS_CROSS_ENTROPY));
        CHECK_OK(nmz_net_build(net));
        CHECK_OK(nmz_tensor_init(&c.t, 1, cs)); /* what the program keeps idle */
        nmz_memory_set_reclaim(idle_cache_free, &c);
        nmz_memory_limit(nmz_memory_used() + 64); /* nothing fits but what the program gives back */
        CHECK_MSG(nmz_net_forward_mode(net, &x, 1, NULL) == NMZ_OK, "%s", nmz_last_error());
        CHECK(c.calls == 1 && c.device == 0 && !c.t.data);
        nmz_memory_limit(nmz_memory_used() + 64); /* nothing left to give back: refused as before */
        CHECK_STATUS(nmz_net_forward_mode(net, &x2, 1, NULL), NMZ_ERR_NOMEM);
        CHECK(c.calls == 2 && strstr(nmz_last_error(), "a training step (") && strstr(nmz_last_error(), "is available"));
        nmz_memory_limit(0);
        CHECK_OK(nmz_net_forward_mode(net, &x2, 1, NULL)); /* it fits: no call */
        CHECK(c.calls == 2);
    }
    nmz_memory_set_reclaim(NULL, NULL);
    nmz_memory_limit(0);
    nmz_tensor_free(&c.t);
    nmz_net_free(net);
    nmz_tensor_free(&x);
    nmz_tensor_free(&x2);
}

/* an evaluation without a batch: passes of the default rows halved until one fits the memory there is, the loss
 * the same as with a small batch written; a batch written is kept, and refused when it does not fit */
static void test_evaluate_fits(void) {
    enum { N = 300, IN = 64, W = 512, OUT = 4 };
    static float x[N * IN], y[N * OUT];
    int64_t k;
    int64_t shape[1] = {IN};
    nmz_net *net = NULL;
    nmz_dataset *ds = NULL;
    nmz__pass ps;
    size_t dev, need256, need16;
    double ref, loss, acc;
    for (k = 0; k < N * IN; k++) x[k] = (float)((k * 29) % 23) / 23.0f - 0.5f;
    for (k = 0; k < N; k++) y[k * OUT + k % OUT] = 1.0f;
    CHECK_OK(nmz_dataset_create(&ds, N, IN, OUT, x, y));
    CHECK_OK(nmz_net_create(&net, 1, shape, 4));
    if (!net || !ds) goto out;
    CHECK_OK(nmz_net_add_dense(net, W, NMZ_ACT_RELU, NMZ_INIT_AUTO));
    CHECK_OK(nmz_net_add_dense(net, W, NMZ_ACT_RELU, NMZ_INIT_AUTO));
    CHECK_OK(nmz_net_add_dense(net, OUT, NMZ_ACT_SOFTMAX, NMZ_INIT_AUTO));
    CHECK_OK(nmz_net_set_loss(net, NMZ_LOSS_CROSS_ENTROPY));
    CHECK_OK(nmz_net_build(net));
    nmz_net_train_config(net)->batch_size = 256; /* (the fast kernels' passes are no larger) */
    CHECK_OK(nmz_net_evaluate_batch(net, ds, 16, &ref, &acc, NULL, NULL));
    memset(&ps, 0, sizeof ps);
    ps.steps = 1;
    ps.rows = 256;
    nmz__view_need(net, &ps, 1, &dev, &need256);
    ps.rows = 16;
    nmz__view_need(net, &ps, 1, &dev, &need16);
    CHECK(need16 < need256 && nmz_net_fitting_rows(net, 256, 1) == 256);
    nmz_memory_limit(nmz_memory_used() + (need16 + need256) / 2); /* 256 rows a pass do not fit */
    k = nmz_net_fitting_rows(net, 256, 1);
    CHECK_MSG(k >= 16 && k < 256, "%" PRId64 " rows", k);
    CHECK_STATUS(nmz_net_evaluate_batch(net, ds, 256, &loss, &acc, NULL, NULL), NMZ_ERR_NOMEM);
    CHECK_MSG(nmz_net_evaluate_batch(net, ds, 0, &loss, &acc, NULL, NULL) == NMZ_OK, "%s", nmz_last_error());
    CHECK_NEAR(loss, ref, 1e-6 * ref);
    nmz_memory_limit(0);
out:
    nmz_net_free(net);
    nmz_dataset_free(ds);
}

const test_case memory_tests[] = {{"memory/evaluate_fits", test_evaluate_fits},{"memory/estimate", test_estimate},
                                  {"memory/passes", test_passes},
                                  {"memory/out_of_memory_step", test_out_of_memory_step},
                                  {"memory/reclaim_before_refusal", test_reclaim},
                                  {NULL, NULL}};
