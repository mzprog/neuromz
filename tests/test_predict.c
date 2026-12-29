/* test_predict.c — batch prediction and permutation importance. */
#include "test.h"

#include <stdlib.h>
#include <string.h>

/* y = 2 x0 (x1 and x2 are noise the target ignores) */
static nmz_dataset *make_ds(int n, unsigned seed) {
    nmz_dataset *d = NULL;
    float *x = malloc((size_t)n * 3 * sizeof *x), *y = malloc((size_t)n * sizeof *y);
    nmz_rng r;
    int i;
    if (!x || !y) {
        free(x);
        free(y);
        return NULL;
    }
    nmz_rng_seed(&r, seed, 1);
    for (i = 0; i < n; i++) {
        x[3 * i] = (float)nmz_rng_uniform(&r) * 2.0f - 1.0f;
        x[3 * i + 1] = (float)nmz_rng_uniform(&r) * 2.0f - 1.0f;
        x[3 * i + 2] = (float)nmz_rng_uniform(&r) * 2.0f - 1.0f;
        y[i] = 2.0f * x[3 * i];
    }
    nmz_dataset_create(&d, n, 3, 1, x, y);
    free(x);
    free(y);
    return d;
}

static void test_predict_batch(void) {
    nmz_net *net = NULL;
    int i;
    int64_t sizes[3] = {3, 8, 1};
    nmz_dataset *d = make_ds(600, 5);
    float *yb, y1;
    CHECK_OK(nmz_net_create_quick(&net, 3, sizes, 3, NULL));
    if (!net || !d) return;
    yb = malloc(600 * sizeof *yb);
    CHECK_OK(nmz_net_predict_batch(net, d->x, 600, yb));
    for (i = 0; i < 600; i++) { /* the same numbers as one row at a time */
        CHECK_OK(nmz_net_predict(net, d->x + 3 * i, &y1));
        if (yb[i] != y1) {
            CHECK_MSG(0, "row %d: %.9g batched, %.9g alone", i, (double)yb[i], (double)y1);
            break;
        }
    }
    CHECK_OK(nmz_net_predict_batch(net, d->x, 0, yb)); /* nothing to do */
    free(yb);
    nmz_net_free(net);
    nmz_dataset_free(d);
}

/* a sample whose output has several rows (a dense layer on [5, 3] gives [5, 4]): every row's numbers, the same as
 * one sample at a time, over two chunks; and nmz_net_predict_dataset's the same */
static void test_predict_batch_rows(void) {
    enum { N = 300, IN = 15, OUT = 20 };
    char *argv[] = {"5x3", "4:softmax", "--loss", "ce", "--normalize", "none", "--seed", "3"};
    nmz_model_env env;
    nmz_net *net = NULL;
    nmz_dataset *d = NULL;
    float *x = malloc(N * IN * sizeof *x), *t = calloc(N * OUT, sizeof *t), *yb = malloc(N * OUT * sizeof *yb);
    float *yd = malloc(N * OUT * sizeof *yd), y1[OUT];
    int i, bad = -1;
    memset(&env, 0, sizeof env);
    CHECK_OK(nmz_model_new(8, argv, &env, &net));
    if (!net || !x || !t || !yb || !yd) goto out;
    CHECK(nmz_net_output_size(net) == OUT);
    for (i = 0; i < N * IN; i++) x[i] = (float)((i * 7) % 11) / 11.0f - 0.5f;
    CHECK_OK(nmz_net_predict_batch(net, x, N, yb));
    for (i = 0; i < N && bad < 0; i++) {
        CHECK_OK(nmz_net_predict(net, x + (size_t)i * IN, y1));
        if (memcmp(yb + (size_t)i * OUT, y1, sizeof y1)) bad = i;
    }
    CHECK_MSG(bad < 0, "sample %d: the batch's outputs differ from one sample's", bad);
    CHECK_OK(nmz_dataset_create(&d, N, IN, OUT, x, t));
    if (d) CHECK_OK(nmz_net_predict_dataset(net, d, yd, NULL, NULL, NULL));
    CHECK(d && !memcmp(yb, yd, N * OUT * sizeof *yb));
out:
    nmz_dataset_free(d);
    nmz_net_free(net);
    free(x);
    free(t);
    free(yb);
    free(yd);
}

/* on_rows: the rows done, each call's; stops at the first call when *user's stop is set */
typedef struct rows_seen {
    int calls;
    int64_t last, total;
    int stop;
} rows_seen;

static int on_rows_seen(int64_t done, int64_t total, void *user) {
    rows_seen *r = user;
    r->calls++;
    r->last = done;
    r->total = total;
    return r->stop;
}

/* nmz_net_predict_dataset: the numbers nmz_net_predict_batch gives for the dataset's inputs, a plain dataset and a
 * lazy one (windows cut from a series); progress every 16,384 rows; a stop after the first block keeps its rows */
static void test_predict_dataset(void) {
    enum { N = 40000 };
    nmz_net *net = NULL;
    int i;
    int64_t sizes[3] = {3, 8, 1}, done = -1;
    nmz_dataset *d = make_ds(N, 7);
    float *ya = malloc(N * sizeof *ya), *yb = malloc(N * sizeof *yb);
    rows_seen seen = {0, 0, 0, 0};
    CHECK_OK(nmz_net_create_quick(&net, 3, sizes, 3, NULL));
    if (!net || !d || !ya || !yb) goto out;
    CHECK_OK(nmz_net_predict_batch(net, d->x, N, ya));
    CHECK_OK(nmz_net_predict_dataset(net, d, yb, on_rows_seen, &seen, &done));
    CHECK(!memcmp(ya, yb, N * sizeof *ya));
    CHECK_MSG(seen.calls == 3 && seen.last == N && seen.total == N && done == N, "%d calls, last %" PRId64
                                                                                 " of %" PRId64 ", done %" PRId64,
              seen.calls, seen.last, seen.total, done);
    seen.calls = 0;
    seen.stop = 1;
    for (i = 0; i < N; i++) yb[i] = -1.0f;
    CHECK_OK(nmz_net_predict_dataset(net, d, yb, on_rows_seen, &seen, &done));
    CHECK_MSG(seen.calls == 1 && done == 16384 && !memcmp(ya, yb, 16384 * sizeof *ya) && yb[16384] == -1.0f,
              "stopped: %d calls, done %" PRId64, seen.calls, done);
    CHECK_OK(nmz_net_predict_dataset(net, d, yb, NULL, NULL, NULL)); /* no callback, no count */
    CHECK(!memcmp(ya, yb, N * sizeof *ya));
    { /* a lazy dataset: windows of 4 rows of x0 and x2 from a series, z-scored per window */
        nmz_net *wn = NULL;
        nmz_dataset *lz = NULL;
        nmz_table *t = NULL;
        nmz_select sel = nmz_select_defaults();
        nmz_window_opts w = nmz_window_defaults();
        int64_t n, shape[2] = {4, 2};
        float *x = NULL, *wa = NULL, *wb = NULL;
        FILE *f = fopen(test_path("t_pred_lazy.csv"), "w");
        if (f) {
            fprintf(f, "a,b,y\n");
            for (i = 0; i < 20000; i++) fprintf(f, "%.4f,%g,%g\n", d->x[3 * i], (double)(i % 7), (double)d->y[i]);
            fclose(f);
        }
        CHECK_OK(nmz_table_load(&t, test_path("t_pred_lazy.csv"), NULL));
        sel.inputs = "a,b";
        sel.targets = "y";
        w.window = 4;
        w.scale = NMZ_WSCALE_ZSCORE;
        w.lazy = 1;
        if (t) CHECK_OK(nmz_table_windows(t, &sel, &w, &lz));
        CHECK_OK(nmz_net_create(&wn, 2, shape, 4));
        if (wn) {
            nmz_net_add(wn, nmz_layer_flatten());
            nmz_net_add_dense(wn, 5, NMZ_ACT_TANH, NMZ_INIT_AUTO);
            nmz_net_add_dense(wn, 1, NMZ_ACT_SIGMOID, NMZ_INIT_AUTO);
            nmz_net_set_loss(wn, NMZ_LOSS_MSE);
        }
        if (lz && wn && nmz_dataset_is_lazy(lz)) {
            n = lz->n_samples;
            x = malloc((size_t)n * lz->n_inputs * sizeof *x);
            wa = malloc((size_t)n * sizeof *wa);
            wb = malloc((size_t)n * sizeof *wb);
            if (x && wa && wb) {
                CHECK_OK(nmz_dataset_inputs(lz, NULL, 0, n, x));
                CHECK_OK(nmz_net_predict_batch(wn, x, n, wa));
                CHECK_OK(nmz_net_predict_dataset(wn, lz, wb, NULL, NULL, &done));
                CHECK_MSG(done == n && !memcmp(wa, wb, (size_t)n * sizeof *wa), "lazy: done %" PRId64
                                                                                " of %" PRId64, done, n);
                CHECK(wb[0] > 0.0f && wb[0] < 1.0f); /* the sigmoid's outputs */
            }
        } else {
            CHECK_MSG(0, "no lazy dataset: %s", nmz_last_error());
        }
        free(x);
        free(wa);
        free(wb);
        nmz_dataset_free(lz);
        nmz_table_free(t);
        nmz_net_free(wn);
    }
out:
    free(ya);
    free(yb);
    nmz_net_free(net);
    nmz_dataset_free(d);
}

static void test_importance(void) {
    nmz_net *net = NULL;
    int *go = NULL, ng = 0, g;
    int64_t sizes[3] = {3, 8, 1};
    char **names = NULL;
    nmz_dataset *d = make_ds(400, 6);
    nmz_train_opts o = nmz_train_defaults();
    nmz_importance_opts io = nmz_importance_defaults();
    nmz_importance *imp = NULL;
    CHECK_OK(nmz_net_create_quick(&net, 3, sizes, 3, NULL));
    if (!net || !d) return;
    o.max_epochs = 200;
    o.learning_rate = 0.1f;
    o.target_loss = 1e-4;
    CHECK_OK(nmz_net_train(net, d, &o, NULL));
    CHECK_OK(nmz_importance_groups(d, NULL, &go, &names, &ng));
    CHECK(ng == 3 && !strcmp(names[0], "x0"));
    io.repeats = 4;
    CHECK_OK(nmz_net_importance(net, d, go, names, ng, &io, &imp));
    if (imp) {
        CHECK(imp->delta[0] > 0.1 && imp->delta[0] - imp->ci[0] > 0.0); /* x0 matters */
        CHECK(fabs(imp->delta[1]) < 0.05 && fabs(imp->delta[2]) < 0.05); /* the noise does not */
        CHECK(isfinite(imp->weight[0]) && isfinite(imp->scale_ratio) && imp->scale_ratio < 1.5);
        CHECK(imp->size[0] == 1 && imp->samples == 400 && imp->repeats == 4);
    }
    nmz_importance_free(imp);
    imp = NULL;
    /* the same seed, the same numbers */
    {
        nmz_importance *a = NULL, *b = NULL;
        CHECK_OK(nmz_net_importance(net, d, go, names, ng, &io, &a));
        CHECK_OK(nmz_net_importance(net, d, go, names, ng, &io, &b));
        if (a && b) CHECK(a->delta[0] == b->delta[0] && a->ci[2] == b->ci[2]);
        nmz_importance_free(a);
        nmz_importance_free(b);
    }
    for (g = 0; g < ng; g++) free(names[g]);
    free(names);
    free(go);
    /* explicit groups */
    CHECK_OK(nmz_importance_groups(d, "signal=0;noise=1-2", &go, &names, &ng));
    if (go) CHECK(ng == 2 && go[0] == 0 && go[1] == 1 && go[2] == 1 && !strcmp(names[1], "noise"));
    for (g = 0; g < ng; g++) free(names[g]);
    free(names);
    free(go);
    go = NULL;
    names = NULL;
    CHECK_STATUS(nmz_importance_groups(d, "a=0-7", &go, &names, &ng), NMZ_ERR_ARG);
    CHECK_STATUS(nmz_importance_groups(d, "nonsense", &go, &names, &ng), NMZ_ERR_ARG);
    CHECK_STATUS(nmz_importance_groups(d, "ages", &go, &names, &ng), NMZ_ERR_ARG); /* not windows */
    nmz_net_free(net);
    nmz_dataset_free(d);
}


/* pass counter for the progress callback */
static int g_passes, g_passes_total;
static int count_pass(int done, int total, void *user) {
    (void)user;
    g_passes = done;
    g_passes_total = total;
    return 0;
}

/* overlapping groups, each permuted on its own; a seed per
 * repeat; each target's own term (two targets: y0 = 2 x0, y1 = x1) */
static int g_stop_at;
static int stop_at(int done, int total, void *user) {
    (void)total;
    (void)user;
    return done >= g_stop_at;
}
static int g_groups;
static void count_group(const nmz_importance *imp, int g, void *user) { /* each group final when it is told */
    (void)user;
    CHECK(g == g_groups && !isnan(imp->delta[g]) && imp->names[g]);
    g_groups++;
}

static void test_importance_set(void) {
    nmz_net *net = NULL;
    char *args[] = {"3", "8:tanh", "2:linear", "--loss", "mse:0,mse:1:w=0.5", "--seed", "3"};
    nmz_model_env env;
    int i, g;
    nmz_dataset *d = NULL;
    float *x = malloc(300 * 3 * sizeof *x), *y = malloc(300 * 2 * sizeof *y);
    nmz_rng r;
    nmz_train_opts o = nmz_train_defaults();
    nmz_importance_opts io = nmz_importance_defaults();
    nmz_importance *imp = NULL, *alone = NULL;
    nmz_importance_set *set = NULL;
    double base = 0.0;
    if (!x || !y) return;
    nmz_rng_seed(&r, 9, 1);
    for (i = 0; i < 300; i++) {
        int k;
        for (k = 0; k < 3; k++) x[3 * i + k] = (float)nmz_rng_uniform(&r) * 2.0f - 1.0f;
        y[2 * i] = 2.0f * x[3 * i];
        y[2 * i + 1] = x[3 * i + 1];
    }
    nmz_dataset_create(&d, 300, 3, 2, x, y);
    free(x);
    free(y);
    memset(&env, 0, sizeof env);
    CHECK_OK(nmz_model_new(7, args, &env, &net)); /* two heads, the second weighted 0.5 */
    if (!net || !d) return;
    o.max_epochs = 300;
    o.learning_rate = 0.05f;
    o.optimizer = NMZ_OPT_SGD;
    o.target_loss = 0;
    CHECK_OK(nmz_net_train(net, d, &o, NULL));
    /* a overlaps b (input 0 in both), and one group per line with a comment */
    CHECK_OK(nmz_importance_set_parse(d, "a=0\n# a comment\n\nb = 0, 1\nc=2", &set));
    if (!set) return;
    CHECK(set->n_groups == 3 && set->start[1] - set->start[0] == 1 && set->start[2] - set->start[1] == 2);
    CHECK(set->members[set->start[1]] == 0 && set->members[set->start[1] + 1] == 1 && !strcmp(set->names[1], "b"));
    io.repeats = 3;
    io.seed = 42;
    io.on_pass = count_pass;
    CHECK_OK(nmz_net_importance_set(net, d, set, &io, &imp));
    CHECK(g_passes == 1 + 3 * 3 && g_passes_total == 10);
    if (imp) {
        CHECK(imp->size[0] == 1 && imp->size[1] == 2 && imp->n_targets == 2);
        CHECK(imp->seeds[0] == 42 && imp->seeds[2] == 44);
        CHECK(imp->delta[0] > 0.1 && imp->delta[1] > imp->delta[0]); /* b holds a's input and another */
        CHECK(fabs(imp->delta[2]) < 0.05);
        /* a (x0) matters for target 0 only; the terms add up to the loss */
        CHECK(imp->target_delta[0] > 0.1 && fabs(imp->target_delta[1]) < 0.02);
        CHECK(imp->target_delta[2 * 1 + 1] > 0.05); /* b: x1 moves target 1 */
        for (g = 0; g < 3; g++) {
            double sum = imp->target_delta[2 * g] + imp->target_delta[2 * g + 1], rep = 0.0;
            CHECK_NEAR(sum, imp->delta[g], 1e-9);
            for (i = 0; i < 3; i++) rep += imp->repeat_delta[g * 3 + i];
            CHECK_NEAR(rep / 3.0, imp->delta[g], 1e-12);
        }
        CHECK_NEAR(imp->target_base[0] + imp->target_base[1], imp->base_loss, 1e-12);
        CHECK_OK(nmz_net_evaluate(net, d, &base, NULL));
        CHECK_NEAR(imp->base_loss, base, 1e-6 * (1.0 + base));
    }
    /* repeat 2 alone (seed 44, one repeat) gives repeat 2's numbers */
    io.repeats = 1;
    io.seed = 44;
    io.on_pass = NULL;
    CHECK_OK(nmz_net_importance_set(net, d, set, &io, &alone));
    if (imp && alone)
        for (g = 0; g < 3; g++) CHECK(alone->delta[g] == imp->repeat_delta[g * 3 + 2]);
    nmz_importance_free(alone);
    alone = NULL;
    /* a group at a time: stopped after 2 whole groups (and a repeat of the third), those two, final, flagged */
    io.repeats = 3;
    io.seed = 42;
    io.on_pass = stop_at;
    io.on_group = count_group;
    g_groups = 0;
    g_stop_at = 1 + 3 * 2 + 1;
    CHECK_OK(nmz_net_importance_set(net, d, set, &io, &alone));
    CHECK(g_groups == 2);
    if (imp && alone) {
        CHECK(alone->stopped == 1 && alone->n_groups == 2 && alone->repeats == 3 && !strcmp(alone->names[1], "b"));
        for (g = 0; g < 2; g++) {
            CHECK(alone->delta[g] == imp->delta[g] && alone->ci[g] == imp->ci[g]);
            CHECK(alone->target_ci[2 * g] == imp->target_ci[2 * g]);
        }
        CHECK(!isnan(imp->target_ci[0]) && imp->target_ci[0] >= 0.0);
    }
    nmz_importance_free(alone);
    alone = NULL;
    io.on_group = NULL;
    g_stop_at = 3; /* before a whole group: an error */
    CHECK(nmz_net_importance_set(net, d, set, &io, &alone) != NMZ_OK && !alone);
    /* sample: 50 of the 300 rows, at random, the same draw for the same seed */
    io.on_pass = NULL;
    io.repeats = 1;
    io.sample = 50;
    CHECK_OK(nmz_net_importance_set(net, d, set, &io, &alone));
    if (alone) CHECK(alone->samples == 50 && fabs(alone->delta[0]) > 0.05);
    nmz_importance_free(imp);
    nmz_importance_free(alone);
    nmz_importance_set_free(set);
    set = NULL;
    /* an empty group is an error; an overlap is one for the one-group-per-input form */
    CHECK_STATUS(nmz_importance_set_parse(d, "a=0;b=", &set), NMZ_ERR_ARG);
    {
        int *go = NULL, ng = 0;
        char **names = NULL;
        CHECK_STATUS(nmz_importance_groups(d, "a=0;b=0-1", &go, &names, &ng), NMZ_ERR_ARG);
        CHECK(strstr(nmz_last_error(), "groups 'a' and 'b'") != NULL);
    }
    /* the generated specs become sets too */
    CHECK_OK(nmz_importance_set_parse(d, "inputs", &set));
    if (set) CHECK(set->n_groups == 3 && set->start[3] == 3 && set->members[2] == 2);
    nmz_importance_set_free(set);
    nmz_net_free(net);
    nmz_dataset_free(d);
}

static void test_importance_groups_windows(void) {
    /* [T=4, F=2] samples named open, close */
    nmz_dataset *d = NULL;
    float x[2 * 8] = {0}, y[2] = {0};
    int *go = NULL, ng = 0, g;
    char **names = NULL;
    nmz_dataset_create(&d, 2, 8, 1, x, y);
    if (!d) return;
    d->sample_rank = 2;
    d->sample_shape[0] = 4;
    d->sample_shape[1] = 2;
    d->input_names = calloc(2, sizeof *d->input_names);
    d->n_input_names = 2;
    d->input_names[0] = malloc(5);
    d->input_names[1] = malloc(6);
    memcpy(d->input_names[0], "open", 5);
    memcpy(d->input_names[1], "close", 6);
    CHECK_OK(nmz_importance_groups(d, "features", &go, &names, &ng));
    if (go) CHECK(ng == 2 && go[0] == 0 && go[1] == 1 && go[6] == 0 && !strcmp(names[1], "close"));
    for (g = 0; g < ng; g++) free(names[g]);
    free(names);
    free(go);
    CHECK_OK(nmz_importance_groups(d, "ages:2", &go, &names, &ng));
    if (go) CHECK(ng == 2 && go[7] == 0 && go[4] == 0 && go[3] == 1 && go[0] == 1 && !strcmp(names[0], "ages 0-1"));
    for (g = 0; g < ng; g++) free(names[g]);
    free(names);
    free(go);
    CHECK_OK(nmz_importance_groups(d, "inputs", &go, &names, &ng));
    if (go) CHECK(ng == 8 && !strcmp(names[7], "close@0") && !strcmp(names[0], "open@3"));
    for (g = 0; g < ng; g++) free(names[g]);
    free(names);
    free(go);
    CHECK_OK(nmz_importance_groups(d, "o=open;c=close", &go, &names, &ng));
    if (go) CHECK(ng == 2 && go[2] == 0 && go[5] == 1);
    for (g = 0; g < ng; g++) free(names[g]);
    free(names);
    free(go);
    nmz_dataset_free(d);
}

const test_case predict_tests[] = {
    {"predict_batch", test_predict_batch},
    {"predict_batch_rows", test_predict_batch_rows},
    {"predict_dataset", test_predict_dataset},
    {"importance", test_importance},
    {"importance_set", test_importance_set},
    {"importance_groups_windows", test_importance_groups_windows},
    {NULL, NULL},
};
