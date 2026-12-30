/* test_parts.c — several data sets in one run, the steps schedule,
 * normalization groups and fits over parts. */
#include "test.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* src/internal.h: the running statistics early stopping keeps (declared at file
 * scope: a declaration inside a function is MSVC's C4210 under /WX) */
int nmz__layer_stat_tensors(nmz_layer *l, nmz_tensor **out, int max);

/* rows of a noisy linear target: y = 0.5 x0 - 0.25 x1 + 0.1 */
static nmz_dataset *make_ds(int n, unsigned seed, float shift) {
    nmz_dataset *d = NULL;
    float *x = malloc((size_t)n * 2 * sizeof *x), *y = malloc((size_t)n * sizeof *y);
    nmz_rng r;
    int i;
    if (!x || !y) {
        free(x);
        free(y);
        return NULL;
    }
    nmz_rng_seed(&r, seed, 3);
    for (i = 0; i < n; i++) {
        x[2 * i] = (float)nmz_rng_uniform(&r) * 4.0f - 2.0f + shift;
        x[2 * i + 1] = (float)nmz_rng_uniform(&r) * 4.0f - 2.0f;
        y[i] = 0.5f * x[2 * i] - 0.25f * x[2 * i + 1] + 0.1f + (float)(nmz_rng_uniform(&r) - 0.5) * 0.05f;
    }
    nmz_dataset_create(&d, n, 2, 1, x, y);
    free(x);
    free(y);
    return d;
}

static nmz_net *make_net(void) {
    nmz_net *net = NULL;
    int64_t sizes[3] = {2, 6, 1};
    nmz_net_create_quick(&net, 3, sizes, 11, NULL);
    return net;
}

static nmz_dataset *concat(const nmz_dataset *a, const nmz_dataset *b) {
    nmz_dataset *d = NULL;
    int64_t n = a->n_samples + b->n_samples;
    float *x = malloc((size_t)n * 2 * sizeof *x), *y = malloc((size_t)n * sizeof *y);
    if (!x || !y) {
        free(x);
        free(y);
        return NULL;
    }
    memcpy(x, a->x, (size_t)a->n_samples * 2 * sizeof *x);
    memcpy(x + (size_t)a->n_samples * 2, b->x, (size_t)b->n_samples * 2 * sizeof *x);
    memcpy(y, a->y, (size_t)a->n_samples * sizeof *y);
    memcpy(y + a->n_samples, b->y, (size_t)b->n_samples * sizeof *y);
    nmz_dataset_create(&d, n, 2, 1, x, y);
    free(x);
    free(y);
    return d;
}

/* every parameter equal, bit for bit */
static int same_params(nmz_net *a, nmz_net *b) {
    int l, j;
    for (l = 0; l < nmz_net_layer_count(a); l++) {
        nmz_layer *la = nmz_net_layer(a, l), *lb = nmz_net_layer(b, l);
        for (j = 0; j < nmz_layer_param_count(la); j++) {
            const nmz_tensor *ta = nmz_layer_param_value(la, j), *tb = nmz_layer_param_value(lb, j);
            if (ta->size != tb->size || memcmp(ta->data, tb->data, ta->size * sizeof(float))) return 0;
        }
    }
    return 1;
}

static void test_parts_like_concat(void) {
    /* parts whose sizes are multiples of the batch, in order, unshuffled:
     * the same updates as one data set of both */
    nmz_dataset *a = make_ds(64, 1, 0.0f), *b = make_ds(32, 2, 0.5f), *c = a && b ? concat(a, b) : NULL;
    nmz_net *n1 = make_net(), *n2 = make_net();
    nmz_train_opts o = nmz_train_defaults();
    nmz_train_result r1, r2;
    const nmz_dataset *parts[2];
    if (!a || !b || !c || !n1 || !n2) {
        CHECK(0);
        goto out;
    }
    parts[0] = a;
    parts[1] = b;
    o.batch_size = 16;
    o.shuffle = 0;
    o.max_epochs = 5;
    o.learning_rate = 0.05f;
    o.target_loss = 0;
    CHECK_OK(nmz_net_train_parts(n1, parts, 2, NULL, &o, NULL, &r1));
    CHECK_OK(nmz_net_train(n2, c, &o, &r2));
    CHECK(same_params(n1, n2));
    CHECK_NEAR(r1.loss, r2.loss, 1e-6 * (1.0 + fabs(r2.loss))); /* summed in another order */
    CHECK(r1.epochs == 5);
out:
    nmz_net_free(n1);
    nmz_net_free(n2);
    nmz_dataset_free(a);
    nmz_dataset_free(b);
    nmz_dataset_free(c);
}

static void test_parts_one_is_train_val(void) {
    nmz_dataset *a = make_ds(80, 3, 0.0f), *v = make_ds(20, 4, 0.0f);
    nmz_net *n1 = make_net(), *n2 = make_net();
    nmz_train_opts o = nmz_train_defaults();
    nmz_train_result r1, r2;
    const nmz_dataset *parts[1];
    parts[0] = a;
    o.max_epochs = 6;
    o.learning_rate = 0.05f;
    o.target_loss = 0;
    o.patience = 2;
    CHECK_OK(nmz_net_train_parts(n1, parts, 1, v, &o, NULL, &r1));
    CHECK_OK(nmz_net_train_val(n2, a, v, &o, &r2));
    CHECK(same_params(n1, n2) && r1.loss == r2.loss && r1.val_loss == r2.val_loss && r1.best_epoch == r2.best_epoch);
    nmz_net_free(n1);
    nmz_net_free(n2);
    nmz_dataset_free(a);
    nmz_dataset_free(v);
}

static void test_parts_shuffle_and_stop(void) {
    nmz_dataset *p[4];
    nmz_dataset *v = make_ds(40, 9, 0.0f);
    const nmz_dataset *parts[4];
    nmz_net *n1 = make_net(), *n2 = make_net(), *n3 = make_net();
    nmz_parts_opts po;
    nmz_train_opts o = nmz_train_defaults();
    nmz_train_result r1, r2, r3;
    int k;
    for (k = 0; k < 4; k++) {
        p[k] = make_ds(30 + 10 * k, 20u + (unsigned)k, 0.25f * (float)k);
        parts[k] = p[k];
    }
    o.max_epochs = 8;
    o.learning_rate = 0.05f;
    o.target_loss = 0;
    o.patience = 3;
    memset(&po, 0, sizeof po);
    po.shuffle_parts = 1;
    po.seed = 7;
    CHECK_OK(nmz_net_train_parts(n1, parts, 4, v, &o, &po, &r1));
    CHECK_OK(nmz_net_train_parts(n2, parts, 4, v, &o, &po, &r2)); /* the same seed: the same run */
    CHECK(same_params(n1, n2) && r1.val_loss == r2.val_loss);
    po.seed = 8; /* another order */
    CHECK_OK(nmz_net_train_parts(n3, parts, 4, v, &o, &po, &r3));
    CHECK(!same_params(n1, n3));
    CHECK(r1.epochs >= 1 && r1.epochs <= 8 && isfinite(r1.val_loss));
    CHECK(r1.early_stopped == (r1.epochs < 8)); /* patience ended it, or the epoch limit did */
    if (r1.best_epoch > 0) CHECK(r1.best_epoch <= r1.epochs);
    /* a validation split from each part */
    o.val_fraction = 0.25f;
    CHECK_OK(nmz_net_train_parts(n3, parts, 4, NULL, &o, &po, &r3));
    CHECK(isfinite(r3.val_loss));
    /* parts that do not fit the net */
    {
        nmz_dataset *bad = NULL;
        float x[3] = {1, 2, 3}, y[1] = {0};
        const nmz_dataset *pp[2];
        nmz_dataset_create(&bad, 1, 3, 1, x, y);
        pp[0] = p[0];
        pp[1] = bad;
        CHECK_STATUS(nmz_net_train_parts(n3, pp, 2, NULL, NULL, NULL, &r3), NMZ_ERR_SHAPE);
        CHECK(strstr(nmz_last_error(), "part 2 of 2") != NULL);
        nmz_dataset_free(bad);
    }
    for (k = 0; k < 4; k++) nmz_dataset_free(p[k]);
    nmz_dataset_free(v);
    nmz_net_free(n1);
    nmz_net_free(n2);
    nmz_net_free(n3);
}


/* shuffle_from keeps the listed order before that epoch */
static void test_parts_shuffle_from(void) {
    nmz_dataset *p[4];
    const nmz_dataset *parts[4];
    nmz_net *a = make_net(), *b = make_net(), *c = make_net(), *e = make_net(), *f = make_net();
    nmz_parts_opts po, plain;
    nmz_train_opts o = nmz_train_defaults();
    nmz_train_result r;
    int k;
    for (k = 0; k < 4; k++) {
        p[k] = make_ds(30 + 10 * k, 40u + (unsigned)k, 0.25f * (float)k);
        parts[k] = p[k];
    }
    o.max_epochs = 1;
    o.learning_rate = 0.05f;
    o.target_loss = 0;
    memset(&po, 0, sizeof po);
    memset(&plain, 0, sizeof plain);
    po.shuffle_parts = 1;
    po.seed = 7;
    po.shuffle_from = 2;
    CHECK_OK(nmz_net_train_parts(a, parts, 4, NULL, &o, &po, &r));    /* epoch 1: the listed order */
    CHECK_OK(nmz_net_train_parts(b, parts, 4, NULL, &o, &plain, &r)); /* no shuffling at all */
    CHECK(same_params(a, b));
    o.max_epochs = 3;
    po.shuffle_from = 1; /* 1 is every epoch, as 0 */
    CHECK_OK(nmz_net_train_parts(c, parts, 4, NULL, &o, &po, &r));
    po.shuffle_from = 0;
    CHECK_OK(nmz_net_train_parts(e, parts, 4, NULL, &o, &po, &r));
    CHECK(same_params(c, e));
    po.shuffle_from = 2;
    CHECK_OK(nmz_net_train_parts(f, parts, 4, NULL, &o, &po, &r)); /* differs once it shuffles */
    CHECK(!same_params(f, e));
    nmz_net_free(f);
    for (k = 0; k < 4; k++) nmz_dataset_free(p[k]);
    nmz_net_free(a);
    nmz_net_free(b);
    nmz_net_free(c);
    nmz_net_free(e);
}

/* on_epoch: each epoch's learning rate, in order (user: float[40]) */
static int record_lr(const nmz_epoch_info *info, void *user) {
    if (info->epoch >= 1 && info->epoch <= 40) ((float *)user)[info->epoch - 1] = info->learning_rate;
    return 0;
}

static void test_lr_steps(void) {
    nmz_train_opts o = nmz_train_defaults();
    nmz_net *n = make_net(), *m = NULL;
    nmz_dataset *a = make_ds(32, 5, 0.0f);
    CHECK_OK(nmz_lr_steps_parse("1e-3x3,3e-4x2,1e-4", &o));
    CHECK(o.schedule == NMZ_SCHED_STEPS && o.n_lr_steps == 3 && o.learning_rate == 1e-3f);
    CHECK(nmz_schedule_lr(&o, 1) == 1e-3f && nmz_schedule_lr(&o, 3) == 1e-3f);
    CHECK(nmz_schedule_lr(&o, 4) == 3e-4f && nmz_schedule_lr(&o, 5) == 3e-4f);
    CHECK(nmz_schedule_lr(&o, 6) == 1e-4f && nmz_schedule_lr(&o, 99) == 1e-4f);
    CHECK_OK(nmz_lr_steps_parse("0.1x2,0.01x1", &o));
    CHECK(nmz_schedule_lr(&o, 4) == 0.01f); /* after the last run: its rate */
    CHECK_STATUS(nmz_lr_steps_parse("0.1,0.01x1", &o), NMZ_ERR_ARG);
    CHECK_STATUS(nmz_lr_steps_parse("0.1x0", &o), NMZ_ERR_ARG);
    CHECK_STATUS(nmz_lr_steps_parse("-1x2", &o), NMZ_ERR_ARG);
    CHECK_STATUS(nmz_lr_steps_parse("", &o), NMZ_ERR_ARG);
    CHECK(!strcmp(nmz_schedule_name(NMZ_SCHED_STEPS), "steps"));
    /* stored with the model */
    CHECK_OK(nmz_lr_steps_parse("0.05x2,0.01", &o));
    o.max_epochs = 3;
    o.target_loss = 0;
    if (n && a) {
        nmz_train_result r;
        CHECK_OK(nmz_net_train(n, a, &o, &r));
        CHECK_OK(nmz_net_set_train_config(n, &o)); /* (the net's copy of the steps) */
        CHECK_OK(nmz_net_save(n, test_path("t_steps.nmz")));
        CHECK_OK(nmz_net_load(&m, test_path("t_steps.nmz")));
        if (m) {
            const nmz_train_opts *c = nmz_net_train_config(m);
            CHECK(c->schedule == NMZ_SCHED_STEPS && c->n_lr_steps == 2 && c->lr_steps[1] == 0.01f &&
                  c->lr_step_epochs[0] == 2 && c->lr_step_epochs[1] == 0);
        }
    }
    /* past the old 16 steps (2.3.0): a run of 40 epochs on 20 steps of 2 epochs each takes each one in turn */
    if (n && a) {
        char text[400];
        float seen[40];
        nmz_train_result r;
        size_t w = 0;
        int i, wrong = 0;
        for (i = 0; i < 20; i++) w += (size_t)snprintf(text + w, sizeof text - w, "%s%gx2", i ? "," : "", 0.001 * (20 - i));
        CHECK_OK(nmz_lr_steps_parse(text, &o));
        CHECK(o.n_lr_steps == 20);
        o.max_epochs = 40;
        o.on_epoch = record_lr;
        o.user = seen;
        memset(seen, 0, sizeof seen);
        CHECK_OK(nmz_net_train(n, a, &o, &r));
        for (i = 0; i < 40; i++) wrong += seen[i] != (float)(0.001 * (20 - i / 2));
        CHECK_MSG(wrong == 0 && r.epochs == 40, "%d epochs at another rate (%d run)", wrong, r.epochs);
    }
    nmz_train_opts_free(&o); /* (the steps parsed into o) */
    nmz_net_free(n);
    nmz_net_free(m);
    nmz_dataset_free(a);
}

static void test_norm_groups_and_parts(void) {
    nmz_dataset *a = make_ds(50, 31, 0.0f), *b = make_ds(30, 32, 3.0f), *c = a && b ? concat(a, b) : NULL;
    nmz_net *n1 = make_net(), *n2 = make_net(), *n3 = NULL;
    const nmz_dataset *parts[2];
    int f = 0;
    int64_t g1 = 0, g2 = 0;
    const float *o1, *s1, *o2, *s2;
    if (!a || !b || !c || !n1 || !n2) {
        CHECK(0);
        goto out;
    }
    parts[0] = a;
    parts[1] = b;
    CHECK_OK(nmz_net_set_normalization(n1, NMZ_NORM_ZSCORE));
    CHECK_OK(nmz_net_set_normalization(n2, NMZ_NORM_ZSCORE));
    CHECK_OK(nmz_net_fit_normalization_parts(n1, parts, NULL, 2));
    CHECK_OK(nmz_net_fit_normalization(n2, c));
    nmz_net_normalization(n1, &f, &g1, &o1, &s1);
    nmz_net_normalization(n2, NULL, &g2, &o2, &s2);
    CHECK(f && g1 == 2 && g2 == 2 && !memcmp(o1, o2, 2 * sizeof *o1) && !memcmp(s1, s2, 2 * sizeof *s1));
    /* per feature on a [T, F] input: one group per value */
    {
        nmz_net *sq = NULL;
        int i;
        int64_t shape[2] = {3, 2};
        nmz_dataset *d = NULL;
        float x[4 * 6], y[4] = {0, 1, 0, 1};
        for (i = 0; i < 24; i++) x[i] = (float)(i % 6) * 10.0f + (float)(i / 6);
        CHECK_OK(nmz_net_create(&sq, 2, shape, 1));
        if (sq) {
            nmz_net_add(sq, nmz_layer_flatten());
            nmz_net_add_dense(sq, 1, NMZ_ACT_LINEAR, NMZ_INIT_AUTO);
            CHECK_OK(nmz_net_set_normalization(sq, NMZ_NORM_MINMAX));
            CHECK(nmz_net_normalization_groups(sq) == NMZ_NORM_GROUPS_CHANNEL);
            nmz_dataset_create(&d, 4, 6, 1, x, y);
            CHECK_OK(nmz_net_fit_normalization(sq, d));
            nmz_net_normalization(sq, NULL, &g1, &o1, NULL);
            CHECK(g1 == 2); /* channel: the last dimension, F = 2 */
            CHECK_OK(nmz_net_set_normalization_groups(sq, NMZ_NORM_GROUPS_FEATURE));
            nmz_net_normalization(sq, &f, NULL, NULL, NULL);
            CHECK(!f); /* changing the groups drops the fit */
            CHECK_OK(nmz_net_fit_normalization(sq, d));
            nmz_net_normalization(sq, NULL, &g1, &o1, &s1);
            CHECK(g1 == 6 && o1[0] == 0.0f && o1[5] == 50.0f && s1[5] == 1.0f / 3.0f);
            CHECK_OK(nmz_net_save(sq, test_path("t_groups.nmz")));
            CHECK_OK(nmz_net_load(&n3, test_path("t_groups.nmz")));
            if (n3) {
                nmz_net_normalization(n3, NULL, &g2, &o2, NULL);
                CHECK(nmz_net_normalization_groups(n3) == NMZ_NORM_GROUPS_FEATURE && g2 == 6 && o2[5] == 50.0f);
            }
            nmz_net_free(n3);
            n3 = NULL;
            /* unfitted, the mode is kept too */
            CHECK_OK(nmz_net_set_normalization_groups(sq, NMZ_NORM_GROUPS_CHANNEL));
            CHECK_OK(nmz_net_set_normalization_groups(sq, NMZ_NORM_GROUPS_FEATURE));
            CHECK_OK(nmz_net_save(sq, test_path("t_groups2.nmz")));
            CHECK_OK(nmz_net_load(&n3, test_path("t_groups2.nmz")));
            if (n3) CHECK(nmz_net_normalization_groups(n3) == NMZ_NORM_GROUPS_FEATURE);
        }
        nmz_dataset_free(d);
        nmz_net_free(sq);
    }
    /* a run over parts fits on all of them, and says on how many rows */
    {
        nmz_train_result r;
        nmz_train_opts o = nmz_train_defaults();
        nmz_net *n4 = make_net();
        o.max_epochs = 1;
        CHECK_OK(nmz_net_set_normalization(n4, NMZ_NORM_ZSCORE));
        CHECK_OK(nmz_net_train_parts(n4, parts, 2, NULL, &o, NULL, &r));
        CHECK(r.norm_fit_rows == 80);
        CHECK_OK(nmz_net_train_parts(n4, parts, 2, NULL, &o, NULL, &r));
        CHECK(r.norm_fit_rows == 0); /* fitted already */
        nmz_net_free(n4);
    }
out:
    nmz_net_free(n1);
    nmz_net_free(n2);
    nmz_net_free(n3);
    nmz_dataset_free(a);
    nmz_dataset_free(b);
    nmz_dataset_free(c);
}

/* early stopping keeps the best epoch's batchnorm running statistics with its weights */
static nmz_net *bn_net(void) {
    nmz_net *net = NULL;
    int64_t in = 2;
    if (nmz_net_create(&net, 1, &in, 5) != NMZ_OK) return NULL;
    nmz_net_add(net, nmz_layer_dense(8, NMZ_INIT_AUTO));
    nmz_net_add(net, nmz_layer_batchnorm(0.1f, 1e-5f));
    nmz_net_add(net, nmz_layer_activation(NMZ_ACT_RELU, 0));
    nmz_net_add(net, nmz_layer_dense(1, NMZ_INIT_AUTO));
    nmz_net_set_loss(net, NMZ_LOSS_MSE);
    return net;
}

static void test_patience_keeps_bn_stats(void) {
    nmz_dataset *a = make_ds(64, 41, 0.0f), *v = make_ds(12, 42, 1.5f);
    unsigned seed;
    int found = 0;
    for (seed = 0; seed < 20 && !found; seed++) {
        nmz_net *n1 = bn_net(), *n2 = bn_net();
        nmz_train_opts o = nmz_train_defaults();
        nmz_train_result r1, r2;
        nmz_dataset *vv = make_ds(12, 100u + seed, 1.5f);
        o.max_epochs = 30;
        o.learning_rate = 0.2f;
        o.batch_size = 8;
        o.target_loss = 0;
        o.patience = 2;
        if (!n1 || !n2 || !vv) {
            nmz_net_free(n1);
            nmz_net_free(n2);
            nmz_dataset_free(vv);
            break;
        }
        CHECK_OK(nmz_net_train_val(n1, a, vv, &o, &r1));
        if (r1.best_epoch > 0 && r1.best_epoch < r1.epochs) { /* stopped early: compare with a run of best_epoch epochs */
            found = 1;
            o.patience = 0;
            o.max_epochs = r1.best_epoch;
            CHECK_OK(nmz_net_train_val(n2, a, vv, &o, &r2));
            CHECK(same_params(n1, n2));
            {
                nmz_tensor *t1[4], *t2[4];
                int k1 = 0, k2 = 0;
                k1 =nmz__layer_stat_tensors(nmz_net_layer(n1, 1), t1, 4);
                k2 = nmz__layer_stat_tensors(nmz_net_layer(n2, 1), t2, 4);
                CHECK(k1 == 2 && k2 == 2);
                if (k1 == 2 && k2 == 2)
                    CHECK(!memcmp(t1[0]->data, t2[0]->data, t1[0]->size * sizeof(float)) &&
                          !memcmp(t1[1]->data, t2[1]->data, t1[1]->size * sizeof(float)));
            }
        }
        nmz_net_free(n1);
        nmz_net_free(n2);
        nmz_dataset_free(vv);
    }
    CHECK_MSG(found, "no run stopped early: the test checked nothing");
    nmz_dataset_free(a);
    nmz_dataset_free(v);
}

/* 2.2.0: with a validation set the best epoch's weights are kept, patience or not. A run of b epochs (b the best of a
 * longer run) is the longer run's first b epochs, whose best is b too: both end with the same weights and losses */
static void test_best_epoch_kept(void) {
    nmz_dataset *a = make_ds(120, 5, 0.0f);
    nmz_train_opts o = nmz_train_defaults();
    nmz_train_result r1, r2;
    int seed, earlier = 0;
    o.target_loss = 0;
    o.patience = 0;
    for (seed = 0; seed < 6; seed++) { /* larger steps, which overshoot: runs whose best epoch is before their last */
        nmz_net *n1 = make_net(), *n2 = make_net();
        nmz_dataset *v = make_ds(40, 6u + (unsigned)seed, 0.3f);
        o.learning_rate = 0.1f + 0.15f * (float)seed;
        o.max_epochs = 12;
        CHECK_OK(nmz_net_train_val(n1, a, v, &o, &r1));
        CHECK(r1.best_epoch >= 1 && r1.best_epoch <= r1.epochs && r1.epochs == 12 && !r1.early_stopped);
        earlier += r1.best_epoch < r1.epochs;
        o.max_epochs = r1.best_epoch;
        CHECK_OK(nmz_net_train_val(n2, a, v, &o, &r2));
        CHECK(r2.best_epoch == r1.best_epoch && same_params(n1, n2) && r1.val_loss == r2.val_loss && r1.loss == r2.loss);
        nmz_net_free(n1);
        nmz_net_free(n2);
        nmz_dataset_free(v);
    }
    test_note("best epoch before the last in %d of 6 runs", earlier);
    CHECK(earlier > 0);
    nmz_dataset_free(a);
}

/* a run stopped within an epoch (on_batch) keeps the best epoch's weights too, not the stopped batch's */
typedef struct {
    int epoch;
    int64_t batch;
} stop_at;

static int stop_at_batch(const nmz_batch_info *info, void *user) {
    const stop_at *s = (const stop_at *)user;
    return info->epoch == s->epoch && info->batch == s->batch;
}

static void test_best_epoch_mid_stop(void) {
    nmz_dataset *a = make_ds(120, 5, 0.0f), *v = make_ds(40, 6, 0.6f);
    nmz_net *n1 = make_net(), *n2 = make_net();
    nmz_train_opts o = nmz_train_defaults();
    nmz_train_result r1, r2;
    stop_at s;
    o.learning_rate = 0.2f;
    o.target_loss = 0;
    o.patience = 0;
    o.batch_size = 16;
    o.max_epochs = 10;
    s.epoch = 4;
    s.batch = 3;
    o.on_batch = stop_at_batch;
    o.user = &s;
    CHECK_OK(nmz_net_train_val(n1, a, v, &o, &r1));
    CHECK(r1.stopped && r1.epochs == 3 && r1.best_epoch >= 1 && r1.best_epoch <= 3);
    o.on_batch = NULL;
    o.max_epochs = 3; /* the epochs before the stop: the same best epoch, the same weights */
    CHECK_OK(nmz_net_train_val(n2, a, v, &o, &r2));
    CHECK(r2.best_epoch == r1.best_epoch && same_params(n1, n2) && r1.val_loss == r2.val_loss);
    nmz_net_free(n1);
    nmz_net_free(n2);
    nmz_dataset_free(a);
    nmz_dataset_free(v);
}

/* on_phase: after each epoch's mini-batches the pass over the training data, then the validation set's, each from 0
 * to all its samples */
typedef struct {
    int calls, evaluating, validating, bad;
    long long last_done;
    nmz_train_phase last;
} phases;

static int count_phase(const nmz_phase_info *p, void *user) {
    phases *ph = (phases *)user;
    long long want = p->phase == NMZ_PHASE_VALIDATING ? 40 : 120;
    ph->calls++;
    if (p->total != want || p->done < 0 || p->done > p->total || p->epoch < 1) ph->bad++;
    if (p->phase == ph->last && p->done < ph->last_done) ph->bad++; /* within a pass: forward only */
    if (p->done == p->total) {
        if (p->phase == NMZ_PHASE_EVALUATING) ph->evaluating++;
        if (p->phase == NMZ_PHASE_VALIDATING) ph->validating++;
    }
    ph->last = p->phase;
    ph->last_done = p->done;
    return 0;
}

static void test_on_phase(void) {
    nmz_dataset *a = make_ds(120, 5, 0.0f), *v = make_ds(40, 6, 0.0f);
    nmz_net *net = make_net();
    nmz_train_opts o = nmz_train_defaults();
    nmz_train_result r;
    phases ph;
    memset(&ph, 0, sizeof ph);
    ph.last = NMZ_PHASE_TRAINING;
    o.max_epochs = 3;
    o.target_loss = 0;
    o.on_phase = count_phase;
    o.user = &ph;
    CHECK_OK(nmz_net_train_val(net, a, v, &o, &r));
    CHECK_MSG(ph.bad == 0 && ph.evaluating == 3 && ph.validating == 3,
              "%d calls: %d evaluating and %d validating passes ended, %d wrong", ph.calls, ph.evaluating, ph.validating,
              ph.bad);
    nmz_net_free(net);
    nmz_dataset_free(a);
    nmz_dataset_free(v);
}

/* plain SGD over the samples in order (no shuffle, no validation): runs that take the same steps end alike */
static nmz_train_opts sgd_opts(void) {
    nmz_train_opts o = nmz_train_defaults();
    o.optimizer = NMZ_OPT_SGD;
    o.momentum = 0.0f;
    o.shuffle = 0;
    o.val_fraction = 0.0f;
    o.target_loss = 0;
    o.patience = 0;
    o.learning_rate = 0.05f;
    return o;
}

/* the largest difference between two nets' parameters */
static double param_diff(nmz_net *a, nmz_net *b) {
    double m = 0.0;
    int l, j;
    int64_t i;
    for (l = 0; l < nmz_net_layer_count(a); l++) {
        nmz_layer *la = nmz_net_layer(a, l), *lb = nmz_net_layer(b, l);
        for (j = 0; j < nmz_layer_param_count(la); j++) {
            const nmz_tensor *ta = nmz_layer_param_value(la, j), *tb = nmz_layer_param_value(lb, j);
            for (i = 0; i < ta->size && i < tb->size; i++) {
                double d = fabs((double)ta->data[i] - (double)tb->data[i]);
                if (d > m) m = d;
            }
        }
    }
    return m;
}

typedef struct {
    float lr[256];
    int n;
} lr_log;

static int log_lr(const nmz_batch_info *info, void *user) {
    lr_log *g = (lr_log *)user;
    if (g->n < 256) g->lr[g->n++] = info->learning_rate;
    return 0;
}

/* --accumulate N: N mini-batches are one update with their mean gradient: plain SGD on 4 x 8 rows takes the steps
 * of 32-row batches (to rounding); the schedule counts updates, so the 4 mini-batches of an update share its rate */
static void test_accumulate(void) {
    nmz_dataset *a = make_ds(64, 5, 0.0f);
    nmz_net *n1 = make_net(), *n2 = make_net();
    nmz_train_opts o = sgd_opts();
    nmz_train_result r1, r2;
    lr_log g;
    int k;
    memset(&g, 0, sizeof g);
    o.max_epochs = 6;
    o.batch_size = 32;
    CHECK_OK(nmz_net_train(n1, a, &o, &r1));
    o.batch_size = 8;
    o.accumulate = 4;
    CHECK_OK(nmz_net_train(n2, a, &o, &r2));
    CHECK_MSG(param_diff(n1, n2) < 1e-5 && fabs(r1.loss - r2.loss) < 1e-5, "accumulated 4 x 8 vs 32: parameters differ "
              "by %g, losses %g and %g", param_diff(n1, n2), r1.loss, r2.loss);
    o.schedule = NMZ_SCHED_WARMUP_COSINE;
    o.warmup_steps = 0;
    o.warmup_fraction = 0.25f;
    o.on_batch = log_lr;
    o.user = &g;
    CHECK_OK(nmz_net_train(n2, a, &o, &r2));
    CHECK(g.n == 6 * 8);
    for (k = 0; k + 1 < g.n; k++) /* 4 mini-batches an update: one rate */
        if ((k + 1) % 4) CHECK_MSG(g.lr[k] == g.lr[k + 1], "mini-batch %d: rate %g, next %g", k + 1, (double)g.lr[k],
                                   (double)g.lr[k + 1]);
    CHECK(g.lr[0] < g.lr[4] && g.lr[4] < g.lr[8]); /* the warmup: a step an update (3 of the 12) */
    o.accumulate = -1;
    CHECK_STATUS(nmz_net_train(n2, a, &o, &r2), NMZ_ERR_ARG);
    nmz_net_free(n1);
    nmz_net_free(n2);
    nmz_dataset_free(a);
}

/* a plan's stages share one schedule: two runs of 2 epochs, each half of it (schedule_from, schedule_span), take the
 * rates of one run of 4 epochs, its warmup once at the start, and end with its weights */
static void test_schedule_share(void) {
    nmz_dataset *a = make_ds(64, 5, 0.0f);
    nmz_net *n1 = make_net(), *n2 = make_net();
    nmz_train_opts o = sgd_opts();
    nmz_train_result r;
    lr_log g1, g2;
    int k, bad = 0;
    memset(&g1, 0, sizeof g1);
    memset(&g2, 0, sizeof g2);
    o.batch_size = 8; /* 8 updates an epoch */
    o.schedule = NMZ_SCHED_WARMUP_COSINE;
    o.warmup_steps = 0;
    o.warmup_fraction = 0.25f; /* 8 of the 32 updates */
    o.min_lr_fraction = 0.1f;
    o.on_batch = log_lr;
    o.user = &g1;
    o.max_epochs = 4;
    CHECK_OK(nmz_net_train(n1, a, &o, &r));
    o.user = &g2;
    o.max_epochs = 2;
    o.schedule_from = 0.0f;
    o.schedule_span = 0.5f;
    CHECK_OK(nmz_net_train(n2, a, &o, &r));
    o.schedule_from = 0.5f;
    CHECK_OK(nmz_net_train(n2, a, &o, &r));
    CHECK(g1.n == 32 && g2.n == 32);
    for (k = 0; k < 32; k++) bad += fabsf(g1.lr[k] - g2.lr[k]) > 1e-7f * g1.lr[k];
    CHECK_MSG(!bad, "%d of 32 rates differ (update 17: %g and %g)", bad, (double)g1.lr[16], (double)g2.lr[16]);
    CHECK(g1.lr[0] < g1.lr[7] && g2.lr[16] > g2.lr[31] && g2.lr[16] < g2.lr[8]); /* warmup once, then the decay */
    CHECK(param_diff(n1, n2) < 1e-6);
    o.schedule_from = 0.7f; /* past the end */
    CHECK_STATUS(nmz_net_train(n2, a, &o, &r), NMZ_ERR_ARG);
    CHECK(nmz_train_schedule_updates(&o, 8) == 32); /* 16 updates, half of it */
    nmz_net_free(n1);
    nmz_net_free(n2);
    nmz_dataset_free(a);
}

/* a run resumed from where another stopped (its weights, resume_epoch, resume_batch) ends as the run that did not
 * stop: the same steps at the same rates (the samples in order here) */
static void test_resume(void) {
    nmz_dataset *a = make_ds(64, 5, 0.0f);
    nmz_net *n1 = make_net(), *n2 = make_net();
    nmz_train_opts o = sgd_opts();
    nmz_train_result r1, r2;
    stop_at s;
    o.batch_size = 8;
    o.schedule = NMZ_SCHED_WARMUP_COSINE;
    o.warmup_steps = 0;
    o.warmup_fraction = 0.2f;
    o.max_epochs = 3;
    CHECK_OK(nmz_net_train(n1, a, &o, &r1));
    s.epoch = 2; /* stopped after batch 3 of epoch 2 */
    s.batch = 3;
    o.on_batch = stop_at_batch;
    o.user = &s;
    CHECK_OK(nmz_net_train(n2, a, &o, &r2));
    CHECK(r2.stopped);
    o.on_batch = NULL;
    o.resume_epoch = 2;
    o.resume_batch = 3;
    CHECK_OK(nmz_net_train(n2, a, &o, &r2));
    CHECK_MSG(same_params(n1, n2) && r1.loss == r2.loss && r2.epochs == 3, "resumed: loss %g vs %g, %d epochs",
              r2.loss, r1.loss, r2.epochs);
    o.resume_epoch = 4; /* past the run */
    CHECK_STATUS(nmz_net_train(n2, a, &o, &r2), NMZ_ERR_ARG);
    nmz_net_free(n1);
    nmz_net_free(n2);
    nmz_dataset_free(a);
}

/* a refused --lr-steps leaves the options as they were: before, the steps read up to the bad one were written */
static void test_lr_steps_refused(void) {
    nmz_train_opts o = nmz_train_defaults(), before;
    CHECK_OK(nmz_lr_steps_parse("0.3x4,0.2", &o));
    before = o;
    CHECK_STATUS(nmz_lr_steps_parse("0.1x2,0.05x3,bad", &o), NMZ_ERR_ARG);
    CHECK(!memcmp(&o, &before, sizeof o));
    CHECK_STATUS(nmz_lr_steps_parse("0.1x2,0.05,0.01", &o), NMZ_ERR_ARG); /* only the last may leave out xN */
    CHECK(strstr(nmz_last_error(), "only the last item may leave it out") && !memcmp(&o, &before, sizeof o));
    CHECK_STATUS(nmz_lr_steps_parse("0.1x2,0.05x0", &o), NMZ_ERR_ARG);
    CHECK(!memcmp(&o, &before, sizeof o));
    nmz_train_opts_free(&o); /* (o's steps; before shares them) */
}

static void quiet_line(const char *text, void *user) {
    (void)text;
    (void)user;
}

/* `new ... --lr-steps 0.05x1,0.01` (the last step to the end, as documented) makes a model that trains with them:
 * before, `new` kept the schedule but not its steps, and training refused "the steps schedule needs 1..16 steps" */
static void test_lr_steps_new(void) {
    char a0[] = "2", a1[] = "4:relu", a2[] = "1:linear", a3[] = "--lr-steps", a4[] = "0.05x1,0.01", a5[] = "--seed", a6[] = "3";
    char *argv[7];
    nmz_model_env env;
    nmz_net *net = NULL;
    nmz_dataset *d = make_ds(16, 5, 0.0f);
    argv[0] = a0, argv[1] = a1, argv[2] = a2, argv[3] = a3, argv[4] = a4, argv[5] = a5, argv[6] = a6;
    memset(&env, 0, sizeof env);
    env.print = quiet_line;
    CHECK_OK(nmz_model_new(7, argv, &env, &net));
    if (net && d) {
        nmz_train_opts o = *nmz_net_train_config(net);
        nmz_train_result r;
        CHECK(o.schedule == NMZ_SCHED_STEPS && o.n_lr_steps == 2 && o.lr_steps[0] == 0.05f && o.lr_steps[1] == 0.01f &&
              o.lr_step_epochs[0] == 1 && o.lr_step_epochs[1] == 0);
        o.max_epochs = 2;
        o.target_loss = 0;
        CHECK_OK(nmz_net_train(net, d, &o, &r));
    }
    nmz_net_free(net);
    nmz_dataset_free(d);
}

static int epoch_lr(const nmz_epoch_info *info, void *user) {
    float *lr = user;
    if (info->epoch >= 1 && info->epoch <= 3) lr[info->epoch - 1] = info->learning_rate;
    return 0;
}

/* a run that is a tiny share of a plan (its epochs over the share past an int): the plan's cosine barely moves in
 * the run's epochs. Before, (int)lround(max_epochs / span) wrapped (3e9 epochs: negative), so the plan had 3 epochs
 * and the rate fell to the end in them */
static void test_schedule_tiny_share(void) {
    nmz_dataset *a = make_ds(16, 5, 0.0f);
    nmz_net *n = make_net();
    nmz_train_opts o = sgd_opts();
    nmz_train_result r;
    float lr[3] = {0, 0, 0};
    o.batch_size = 16;
    o.max_epochs = 3;
    o.schedule = NMZ_SCHED_COSINE;
    o.min_lr = 0.0f;
    o.schedule_from = 0.0f;
    o.schedule_span = 1e-9f;
    o.on_epoch = epoch_lr;
    o.user = lr;
    if (n && a) {
        CHECK_OK(nmz_net_train(n, a, &o, &r));
        CHECK_MSG(lr[0] > 0.0499f && lr[2] > 0.0499f, "rates %g %g %g", (double)lr[0], (double)lr[1], (double)lr[2]);
    }
    nmz_net_free(n);
    nmz_dataset_free(a);
}

/* clipped_batches counts in 64 bits, like every count (an int before 2.3.0) */
static void test_clipped_batches_64(void) {
    nmz_epoch_info e;
    CHECK(sizeof e.clipped_batches == sizeof(int64_t));
    e.clipped_batches = (int64_t)INT32_MAX + 2;
    CHECK(e.clipped_batches > INT32_MAX);
}

const test_case parts_tests[] = {
    {"accumulate", test_accumulate},
    {"schedule_share", test_schedule_share},
    {"resume", test_resume},
    {"best_epoch_kept", test_best_epoch_kept},
    {"best_epoch_mid_stop", test_best_epoch_mid_stop},
    {"on_phase", test_on_phase},
    {"patience_keeps_bn_stats", test_patience_keeps_bn_stats},
    {"parts_like_concat", test_parts_like_concat},
    {"parts_one_is_train_val", test_parts_one_is_train_val},
    {"parts_shuffle_and_stop", test_parts_shuffle_and_stop},
    {"parts_shuffle_from", test_parts_shuffle_from},
    {"lr_steps", test_lr_steps},
    {"lr_steps_refused", test_lr_steps_refused},
    {"lr_steps_new", test_lr_steps_new},
    {"schedule_tiny_share", test_schedule_tiny_share},
    {"clipped_batches_64", test_clipped_batches_64},
    {"norm_groups_and_parts", test_norm_groups_and_parts},
    {NULL, NULL},
};
