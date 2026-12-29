/* test_one_epoch.c — a run of one epoch (since 2.3.0): its loss and accuracy are measured as it trains, with no
 * second pass over the training data, and no copy of the best epoch's weights is made (they are the run's). The
 * weights and the validation are the ones the pass and the copy gave (NMZ_EPOCH_PASS=1 makes them as before); a run
 * of more epochs is as before. */
#define _POSIX_C_SOURCE 200112L /* setenv, unsetenv (set_env), not in ISO C */
#include "internal.h"
#include "memory_cases.h"
#include "test.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void set_env(const char *name, const char *value) {
#ifdef _WIN32
    char buf[64];
    snprintf(buf, sizeof buf, "%s=%s", name, value ? value : ""); /* (empty: removed) */
    _putenv(buf);
#else
    if (value) setenv(name, value, 1);
    else unsetenv(name);
#endif
}

/* three classes of four inputs (class = the largest of x0 + x1, x2, x3), one-hot targets */
static nmz_dataset *class_data(int n, unsigned seed) {
    nmz_dataset *d = NULL;
    float *x = malloc((size_t)n * 4 * sizeof *x), *y = calloc((size_t)n * 3, sizeof *y);
    nmz_rng r;
    int i, k;
    if (!x || !y) {
        free(x);
        free(y);
        return NULL;
    }
    nmz_rng_seed(&r, seed, 7);
    for (i = 0; i < n; i++) {
        float s[3];
        for (k = 0; k < 4; k++) x[4 * i + k] = (float)nmz_rng_uniform(&r) * 2.0f - 1.0f;
        s[0] = x[4 * i] + x[4 * i + 1];
        s[1] = x[4 * i + 2];
        s[2] = x[4 * i + 3];
        y[3 * i + (s[0] >= s[1] && s[0] >= s[2] ? 0 : s[1] >= s[2] ? 1 : 2)] = 1.0f;
    }
    nmz_dataset_create(&d, n, 4, 3, x, y);
    free(x);
    free(y);
    return d;
}

static nmz_net *class_net(int hidden) {
    nmz_net *net = NULL;
    const int64_t in = 4;
    if (nmz_net_create(&net, 1, &in, 5) != NMZ_OK) return NULL;
    if (nmz_net_add_dense(net, hidden, NMZ_ACT_RELU, NMZ_INIT_HE) != NMZ_OK ||
        nmz_net_add_dense(net, 3, NMZ_ACT_SOFTMAX, NMZ_INIT_XAVIER) != NMZ_OK ||
        nmz_net_set_loss(net, NMZ_LOSS_CROSS_ENTROPY) != NMZ_OK || nmz_net_build(net) != NMZ_OK) {
        nmz_net_free(net);
        return NULL;
    }
    return net;
}

/* what a run's callbacks saw: the measuring passes that ended, the mini-batches' losses */
typedef struct seen {
    int evaluating, validating, batches;
    double loss_sum;
} seen;

static int seen_phase(const nmz_phase_info *p, void *user) {
    seen *sn = (seen *)user;
    if (p->done == p->total) {
        if (p->phase == NMZ_PHASE_EVALUATING) sn->evaluating++;
        if (p->phase == NMZ_PHASE_VALIDATING) sn->validating++;
    }
    return 0;
}

static int seen_batch(const nmz_batch_info *b, void *user) {
    seen *sn = (seen *)user;
    sn->batches++;
    sn->loss_sum += b->loss;
    return 0;
}

/* one run of `epochs` on train, validated on val; forced: NMZ_EPOCH_PASS=1 (the pass and the copy, as before);
 * *extra: the library's host memory at its peak beyond what it held before */
static nmz_status run(nmz_net *net, nmz_train_opts o, const nmz_dataset *train, const nmz_dataset *val, int epochs,
                      int forced, nmz_train_result *r, seen *sn, size_t *extra) {
    size_t before;
    nmz_status s;
    memset(sn, 0, sizeof *sn);
    o.max_epochs = epochs;
    o.target_loss = 0;
    o.on_phase = seen_phase;
    o.on_batch = seen_batch;
    o.user = sn;
    set_env("NMZ_EPOCH_PASS", forced ? "1" : NULL);
    before = nmz_memory_used();
    nmz_memory_peak_reset();
    s = nmz_net_train_val(net, train, val, &o, r);
    if (extra) *extra = nmz_memory_peak() - before;
    set_env("NMZ_EPOCH_PASS", NULL);
    return s;
}

/* two files with the same bytes */
static int same_file(const char *a, const char *b) {
    FILE *fa = fopen(a, "rb"), *fb = fopen(b, "rb");
    int same = fa && fb, ca, cb;
    while (same) {
        ca = fgetc(fa);
        cb = fgetc(fb);
        if (ca != cb) same = 0;
        if (ca == EOF || cb == EOF) break;
    }
    if (fa) fclose(fa);
    if (fb) fclose(fb);
    return same;
}

static nmz_train_opts class_opts(void) {
    nmz_train_opts o = nmz_train_defaults();
    o.batch_size = 16; /* 96 samples: six mini-batches of 16 */
    o.learning_rate = 0.05f;
    return o;
}

/* one epoch: the same weights (the saved file's bytes) and validation as the pass gave, the loss the mean of the
 * mini-batches' (all of 16), no pass over the training data, and the copy's memory not taken */
static void test_one_epoch_measured(void) {
    nmz_dataset *train = class_data(96, 1), *val = class_data(32, 2);
    nmz_net *a = class_net(64), *b = class_net(64);
    nmz_train_result ra, rb;
    seen sa, sb;
    size_t ea = 0, eb = 0, copy = 0;
    const char *pa = test_path("t_one_epoch_a.nmz"), *pb = test_path("t_one_epoch_b.nmz");
    CHECK(train && val && a && b);
    if (!train || !val || !a || !b) goto done;
    copy = (nmz_net_param_count(a) + 1) * sizeof(float);
    CHECK_OK(run(a, class_opts(), train, val, 1, 1, &ra, &sa, &ea));
    CHECK_OK(run(b, class_opts(), train, val, 1, 0, &rb, &sb, &eb));
    CHECK(ra.measured_in_training == 0 && rb.measured_in_training == 1);
    CHECK_MSG(sa.evaluating == 1 && sa.validating == 1 && sb.evaluating == 0 && sb.validating == 1,
              "passes: %d + %d as before, %d + %d now", sa.evaluating, sa.validating, sb.evaluating, sb.validating);
    CHECK(ra.epochs == 1 && rb.epochs == 1 && ra.best_epoch == 1 && rb.best_epoch == 1);
    CHECK_MSG(ra.val_loss == rb.val_loss && ra.val_accuracy == rb.val_accuracy, "val %.17g %.17g, %.17g %.17g",
              ra.val_loss, rb.val_loss, ra.val_accuracy, rb.val_accuracy);
    CHECK_MSG(sb.batches == 6 && fabs(rb.loss - sb.loss_sum / 6) <= 1e-12 * fabs(rb.loss), "loss %.17g, batches %.17g",
              rb.loss, sb.loss_sum / (sb.batches ? sb.batches : 1));
    CHECK(rb.accuracy >= 0.0 && rb.accuracy <= 1.0 && isnan(rb.psnr));
    CHECK_OK(nmz_net_save(a, pa));
    CHECK_OK(nmz_net_save(b, pb));
    CHECK(same_file(pa, pb));
    CHECK_MSG(ea >= eb + copy, "the peak: %zu bytes with the copy and the pass, %zu now (the copy %zu)", ea, eb, copy);
    remove(pa);
    remove(pb);
done:
    nmz_net_free(a);
    nmz_net_free(b);
    nmz_dataset_free(train);
    nmz_dataset_free(val);
}

/* weights that hardly move in the epoch: as it trained, its loss and accuracy are the pass's */
static void test_one_epoch_like_the_pass(void) {
    nmz_dataset *train = class_data(96, 3), *val = class_data(32, 4);
    nmz_net *a = class_net(32), *b = class_net(32);
    nmz_train_opts o = class_opts();
    nmz_train_result ra, rb;
    seen sa, sb;
    CHECK(train && val && a && b);
    if (!train || !val || !a || !b) goto done;
    o.optimizer = NMZ_OPT_SGD;
    o.momentum = 0.0f;
    o.learning_rate = 1e-9f;
    CHECK_OK(run(a, o, train, val, 1, 1, &ra, &sa, NULL));
    CHECK_OK(run(b, o, train, val, 1, 0, &rb, &sb, NULL));
    CHECK_MSG(fabs(ra.loss - rb.loss) <= 1e-6 * fabs(ra.loss) && ra.accuracy == rb.accuracy,
              "the pass: loss %.9g accuracy %.6g; as it trained: %.9g %.6g", ra.loss, ra.accuracy, rb.loss,
              rb.accuracy);
done:
    nmz_net_free(a);
    nmz_net_free(b);
    nmz_dataset_free(train);
    nmz_dataset_free(val);
}

/* the memory check counts the copy only when it is made: a limit with room for the run without it, not with it */
static void test_one_epoch_memory_check(void) {
    nmz_dataset *train = class_data(96, 5), *val = class_data(32, 6);
    nmz_net *a = class_net(4096), *b = class_net(4096);
    nmz_train_opts o = class_opts();
    nmz_train_result ra, rb;
    seen sa, sb;
    size_t need0, need1, copy;
    CHECK(train && val && a && b);
    if (!train || !val || !a || !b) goto done;
    o.max_epochs = 1;
    copy = (nmz_net_param_count(a) + 1) * sizeof(float);
    need0 = nmz__train_need(a, &o, train, 96, 0, 1, 0); /* (a validation set: its pass) */
    need1 = nmz__train_need(a, &o, train, 96, 1, 1, 0);
    CHECK_MSG(need1 - need0 == copy, "the copy counted: %zu bytes, %zu its size", need1 - need0, copy);
    nmz_memory_limit(nmz_memory_used() + need0 + copy / 2);
    CHECK_STATUS(run(a, o, train, val, 1, 1, &ra, &sa, NULL), NMZ_ERR_NOMEM);
    CHECK_OK(run(b, o, train, val, 1, 0, &rb, &sb, NULL));
    nmz_memory_limit(0);
    CHECK(rb.measured_in_training == 1 && rb.best_epoch == 1);
done:
    nmz_memory_limit(0);
    nmz_net_free(a);
    nmz_net_free(b);
    nmz_dataset_free(train);
    nmz_dataset_free(val);
}

/* three epochs: as before (the pass after each, the copy; the same weights and results either way) */
static void test_more_epochs_as_before(void) {
    nmz_dataset *train = class_data(96, 7), *val = class_data(32, 8);
    nmz_net *a = class_net(64), *b = class_net(64), *c = class_net(64);
    nmz_train_result ra, rb, rc;
    seen sa, sb, sc;
    size_t eb = 0, ec = 0;
    const char *pa = test_path("t_epochs_a.nmz"), *pb = test_path("t_epochs_b.nmz");
    CHECK(train && val && a && b && c);
    if (!train || !val || !a || !b || !c) goto done;
    CHECK_OK(run(a, class_opts(), train, val, 3, 1, &ra, &sa, NULL));
    CHECK_OK(run(b, class_opts(), train, val, 3, 0, &rb, &sb, &eb));
    CHECK_OK(run(c, class_opts(), train, val, 1, 0, &rc, &sc, &ec));
    CHECK(rb.measured_in_training == 0 && sb.evaluating == 3 && sb.validating == 3);
    CHECK(ra.loss == rb.loss && ra.accuracy == rb.accuracy && ra.val_loss == rb.val_loss &&
          ra.val_accuracy == rb.val_accuracy && ra.best_epoch == rb.best_epoch && ra.epochs == 3 && rb.epochs == 3);
    CHECK_OK(nmz_net_save(a, pa));
    CHECK_OK(nmz_net_save(b, pb));
    CHECK(same_file(pa, pb));
    CHECK_MSG(eb >= ec + (nmz_net_param_count(b) + 1) * sizeof(float), "the peak: %zu bytes (3 epochs), %zu (one)", eb,
              ec);
    remove(pa);
    remove(pb);
done:
    nmz_net_free(a);
    nmz_net_free(b);
    nmz_net_free(c);
    nmz_dataset_free(train);
    nmz_dataset_free(val);
}

static void quiet(const char *line, void *user) {
    (void)line;
    (void)user;
}

/* a text model of one epoch (names, each its own padded sequence: masked targets): the same weights and validation
 * as the pass gave, its loss and accuracy as it trained */
static void test_one_epoch_text(void) {
    char *argv[] = {"text", "16", "16:embed", "16", "53:out", "--vocab", "examples/names_en.txt", "--seed", "3"};
    nmz_model_env env;
    nmz_net *a = NULL, *b = NULL;
    nmz_dataset *ds = NULL;
    nmz_train_result ra, rb;
    nmz_text_opts t = nmz_text_defaults();
    nmz_train_opts o;
    seen sa, sb;
    const char *pa = test_path("t_one_epoch_ta.nmz"), *pb = test_path("t_one_epoch_tb.nmz");
    memset(&env, 0, sizeof env);
    env.print = quiet;
    CHECK_OK(nmz_model_new(9, argv, &env, &a));
    CHECK_OK(nmz_model_new(9, argv, &env, &b));
    if (!a || !b) goto done;
    o = *nmz_net_train_config(a);
    t.vocab = nmz_net_vocab(a);
    t.seq_len = o.seq_len;
    CHECK_OK(nmz_dataset_load_text(&ds, "examples/names_en.txt", &t));
    if (!ds) goto done;
    CHECK(ds->masked);
    o.batch_size = 32;
    CHECK_OK(run(a, o, ds, ds, 1, 1, &ra, &sa, NULL));
    CHECK_OK(run(b, o, ds, ds, 1, 0, &rb, &sb, NULL));
    CHECK(ra.measured_in_training == 0 && rb.measured_in_training == 1 && sb.evaluating == 0 && sb.validating == 1);
    CHECK_MSG(ra.val_loss == rb.val_loss && ra.val_accuracy == rb.val_accuracy, "val %.17g %.17g", ra.val_loss,
              rb.val_loss);
    CHECK_MSG(isfinite(rb.loss) && rb.accuracy > 0.0 && rb.accuracy < 1.0 && fabs(rb.loss - ra.loss) < 0.5 * ra.loss,
              "as it trained: loss %.6g accuracy %.4g; the pass: %.6g %.4g", rb.loss, rb.accuracy, ra.loss, ra.accuracy);
    CHECK_OK(nmz_net_save(a, pa));
    CHECK_OK(nmz_net_save(b, pb));
    CHECK(same_file(pa, pb));
    remove(pa);
    remove(pb);
done:
    nmz_net_free(a);
    nmz_net_free(b);
    nmz_dataset_free(ds);
}

/* what training needs, worked out before it runs, against the most the library's allocator held: a run of one epoch
 * with no validation makes no pass after its training, and the estimate counts none (memory/estimate checks every
 * case so); with the pass forced (NMZ_EPOCH_PASS=1) the estimate counts it, and is exact again: the small cases with
 * the reference kernels, which free their copies (the pass's chunks are the larger) */
static void test_one_epoch_estimate(void) {
    int i, mode;
    CHECK_OK(nmz_cpu_kernels_set_thread(NMZ_CPU_REFERENCE));
    for (mode = 0; mode < 2; mode++) {
        set_env("NMZ_EPOCH_PASS", mode ? "1" : NULL);
        for (i = 0; i < mem_case_count(); i++) {
            mem_case c;
            size_t est = 0, real = 0;
            if (mem_case_make(i, &c) || !strstr(c.label, "small")) {
                mem_case_free(&c);
                continue;
            }
            CHECK_MSG(nmz__train_measures(c.net, &c.o, (const nmz_dataset *const *)&c.ds, 1) == !mode,
                      "%s: measured as it trains %d", c.label, !mode);
            CHECK_OK(mem_case_train(&c, 0, &est, &real));
            CHECK_MSG(real > 0 && est == real, "%s, %s: real %zu bytes, estimate %zu", c.label,
                      mode ? "the pass forced" : "no pass", real, est);
            mem_case_free(&c);
        }
    }
    set_env("NMZ_EPOCH_PASS", NULL);
    CHECK_OK(nmz_cpu_kernels_set_thread(-1));
}

const test_case one_epoch_tests[] = {
    {"one_epoch/measured_as_it_trains", test_one_epoch_measured},
    {"one_epoch/like_the_pass", test_one_epoch_like_the_pass},
    {"one_epoch/memory_check", test_one_epoch_memory_check},
    {"one_epoch/more_epochs_as_before", test_more_epochs_as_before},
    {"one_epoch/text", test_one_epoch_text},
    {"one_epoch/estimate", test_one_epoch_estimate},
    {NULL, NULL}};
