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
    int sizes[3] = {3, 8, 1}, i;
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

static void test_importance(void) {
    nmz_net *net = NULL;
    int sizes[3] = {3, 8, 1}, *go = NULL, ng = 0, g;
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
    {"importance", test_importance},
    {"importance_groups_windows", test_importance_groups_windows},
    {NULL, NULL},
};
