/* test_ts_layers.c — layers for time series and convolutions:
 * pool2d (non-square, strides, average), batchnorm (training and
 * evaluation, per feature / channel / step), res(...) (a composite layer),
 * last_step and time_mean, patches (an image's squares), and the recurrent and Transformer layers on
 * numeric sequences. Hand-computed values, gradient checks, trace events,
 * save/load, errors. */
#include "test.h"
#include "neuromz_layer.h"
#include "internal.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static void fill(nmz_tensor *t, nmz_rng *r, double lo, double hi) {
    int64_t i;
    for (i = 0; i < t->size; i++) t->data[i] = (float)(lo + (hi - lo) * nmz_rng_uniform(r));
}

/* distinct values (spacing 0.05, shuffled): no max-pool near-ties */
static void fill_distinct(nmz_tensor *t, nmz_rng *r) {
    int64_t i;
    for (i = 0; i < t->size; i++) t->data[i] = (float)(0.05 * (double)i - 0.025 * (double)t->size);
    for (i = t->size - 1; i > 0; i--) {
        size_t j = nmz_rng_below(r, (uint32_t)i + 1);
        float tmp = t->data[i];
        t->data[i] = t->data[j];
        t->data[j] = tmp;
    }
}

static nmz_net *mknet(int rank, int a, int b, int c, uint64_t seed) {
    nmz_net *net = NULL;
    int64_t shape[3];
    shape[0] = a;
    shape[1] = b;
    shape[2] = c;
    CHECK_OK(nmz_net_create(&net, rank, shape, seed));
    return net;
}

static void input_for(const nmz_net *net0, int batch, nmz_tensor *x) {
    nmz_net *net = (nmz_net *)net0;
    nmz_layer *l0 = nmz_net_layer(net, 0);
    int i;
    int64_t shape[NMZ_MAX_RANK];
    shape[0] = batch;
    for (i = 0; i < l0->in_rank; i++) shape[i + 1] = l0->in_shape[i];
    CHECK_OK(nmz_tensor_init(x, l0->in_rank + 1, shape));
}

/* Gradcheck a net on a random batch (biases and betas made non-zero). */
static void check(const char *label, nmz_net *net, int batch, int distinct_input, int training, uint64_t seed) {
    nmz_tensor x = NMZ_TENSOR_EMPTY, t = NMZ_TENSOR_EMPTY;
    nmz_gradcheck_result res;
    const nmz_tensor *y;
    nmz_rng r;
    int64_t k;
    int i, j;
    memset(&res, 0, sizeof res);
    nmz_rng_seed(&r, seed, 9);
    CHECK_OK(nmz_net_build(net));
    for (i = 0; i < nmz_net_layer_count(net); i++) {
        nmz_layer *l = nmz_net_layer(net, i);
        for (j = 0; j < nmz_layer_param_count(l); j++) {
            const char *nm = nmz_layer_param_name(l, j);
            size_t len = strlen(nm);
            if ((len >= 1 && nm[len - 1] == 'b' && (len == 1 || nm[len - 2] == '.')) || strstr(nm, "beta"))
                fill(nmz_layer_param_value(l, j), &r, -0.3, 0.3);
            if (strstr(nm, "gamma")) fill(nmz_layer_param_value(l, j), &r, 0.5, 1.5);
        }
    }
    input_for(net, batch, &x);
    if (distinct_input)
        fill_distinct(&x, &r);
    else
        fill(&x, &r, -1.0, 1.0);
    CHECK_OK(nmz_net_forward(net, &x, &y));
    CHECK_OK(nmz_tensor_init(&t, y->rank, y->shape));
    fill(&t, &r, 0.0, 1.0);
    for (k = 0; k < t.size; k++) { /* every target at least 0.05 from its output: an l1 loss has no derivative where */
        double e = (double)y->data[k] - t.data[k]; /* they meet, and a ±eps step across it is no gradient */
        if (fabs(e) < 0.05) t.data[k] = (float)(y->data[k] + (e < 0 ? 0.05 : -0.05));
    }
    CHECK_OK(nmz_net_gradcheck_mode(net, &x, &t, 1e-3, 0, 0, training, &res));
    CHECK_MSG(res.failures == 0 && res.checked > 0,
              "%s: %zu/%zu mismatches; worst layer %d %s[%zu]: analytic %.6g numeric %.6g", label, res.failures,
              res.checked, res.worst_layer, res.worst_param, res.worst_index, res.worst_analytic, res.worst_numeric);
    test_note("%-46s %5zu grads, max |err| %.2e", label, res.checked, res.max_abs_err);
    nmz_tensor_free(&x);
    nmz_tensor_free(&t);
}

static void head(nmz_net *net, int outputs) { /* flatten → dense (linear) */
    CHECK_OK(nmz_net_add(net, nmz_layer_flatten()));
    CHECK_OK(nmz_net_add(net, nmz_layer_dense(outputs, NMZ_INIT_XAVIER)));
}

/* save to a file, load it back: the same outputs, and the same bytes again */
static void roundtrip(nmz_net *net, int batch, const char *file) {
    nmz_net *back = NULL;
    nmz_tensor x = NMZ_TENSOR_EMPTY;
    const nmz_tensor *y;
    float *y1;
    int64_t i;
    nmz_rng r;
    FILE *f1, *f2;
    char again[256];
    nmz_rng_seed(&r, 5, 5);
    input_for(net, batch, &x);
    fill(&x, &r, -1, 1);
    CHECK_OK(nmz_net_forward(net, &x, &y));
    y1 = malloc(y->size * sizeof *y1);
    memcpy(y1, y->data, y->size * sizeof *y1);
    CHECK_OK(nmz_net_save(net, test_path(file)));
    CHECK_OK(nmz_net_load(&back, test_path(file)));
    if (back) {
        CHECK_OK(nmz_net_forward(back, &x, &y));
        for (i = 0; i < y->size; i++) CHECK(y->data[i] == y1[i]);
        snprintf(again, sizeof again, "%s", test_path("again.nmz"));
        CHECK_OK(nmz_net_save(back, again));
        f1 = fopen(test_path(file), "rb");
        f2 = fopen(again, "rb");
        CHECK(f1 && f2);
        if (f1 && f2) {
            int a, b;
            do {
                a = fgetc(f1);
                b = fgetc(f2);
            } while (a == b && a != EOF);
            CHECK_MSG(a == b, "%s: the saved file changes after a load", file);
        }
        if (f1) fclose(f1);
        if (f2) fclose(f2);
    }
    nmz_net_free(back);
    nmz_tensor_free(&x);
    free(y1);
}

/* ================================================================ pool2d */

static void test_pool2d_by_hand(void) {
    static const float v[16] = {1, 9, 2, 3, 4, 0, 8, 7, 5, 5, 6, 1, 2, 3, 0, 6};
    nmz_net *net = mknet(3, 1, 4, 4, 1);
    nmz_tensor x = NMZ_TENSOR_EMPTY, t = NMZ_TENSOR_EMPTY;
    const nmz_tensor *y;
    const float *dx;
    int64_t xs[4] = {1, 1, 4, 4}, ts[4] = {1, 1, 2, 2};
    char d[128];
    /* average 2x2, stride 2 */
    CHECK_OK(nmz_net_add(net, nmz_layer_pool2d(NMZ_POOL_AVG, 2, 2, 0, 0)));
    CHECK_OK(nmz_tensor_init(&x, 4, xs));
    memcpy(x.data, v, sizeof v);
    CHECK_OK(nmz_net_forward(net, &x, &y));
    CHECK(y->data[0] == 3.5f && y->data[1] == 5.0f && y->data[2] == 3.75f && y->data[3] == 3.25f);
    CHECK_OK(nmz_tensor_init(&t, 4, ts));
    CHECK_OK(nmz_net_backward(net, &t, NULL));
    dx = nmz_net_input_grad(net)->data;
    /* rows = 2: δ = y/2, shared by the 4 inputs of each window */
    CHECK_NEAR(dx[0], 3.5 / 2 / 4, 1e-7);
    CHECK_NEAR(dx[5], 3.5 / 2 / 4, 1e-7);
    CHECK_NEAR(dx[15], 3.25 / 2 / 4, 1e-7);
    nmz_layer_describe(nmz_net_layer(net, 0), d, sizeof d);
    CHECK(!strcmp(d, "pool2d avg 1x4x4->1x2x2 (2x2, stride 2x2)"));
    nmz_net_free(net);
    nmz_tensor_free(&t);

    /* max 1x3 window, stride 2x1: [4,4] -> [2,2] */
    net = mknet(3, 1, 4, 4, 1);
    CHECK_OK(nmz_net_add(net, nmz_layer_pool2d(NMZ_POOL_MAX, 1, 3, 2, 1)));
    CHECK(nmz_net_layer(net, 0)->out_shape[1] == 2 && nmz_net_layer(net, 0)->out_shape[2] == 2);
    CHECK_OK(nmz_net_forward(net, &x, &y));
    /* rows 0 and 2: max(1,9,2)=9, max(9,2,3)=9, max(5,5,6)=6, max(5,6,1)=6 */
    CHECK(y->data[0] == 9 && y->data[1] == 9 && y->data[2] == 6 && y->data[3] == 6);
    CHECK_OK(nmz_tensor_init(&t, 4, ts));
    CHECK_OK(nmz_net_backward(net, &t, NULL));
    dx = nmz_net_input_grad(net)->data;
    CHECK(dx[1] == 9.0f && dx[10] == 6.0f && dx[0] == 0.0f && dx[2] == 0.0f); /* two windows share the winner */
    nmz_net_free(net);
    nmz_tensor_free(&x);
    nmz_tensor_free(&t);
}

static void test_gradcheck_pool2d(void) {
    struct {
        const char *label;
        nmz_pool kind;
        int c, h, w, kh, kw, sh, sw;
    } cases[] = {
        {"pool2d max 2x3 s2x3 on 2x4x6", NMZ_POOL_MAX, 2, 4, 6, 2, 3, 0, 0},
        {"pool2d max 3x2 s1x2 (overlapping rows)", NMZ_POOL_MAX, 1, 5, 4, 3, 2, 1, 2},
        {"pool2d max 2x2 s1 (overlapping)", NMZ_POOL_MAX, 1, 4, 4, 2, 2, 1, 1},
        {"pool2d avg 2x2 s2 on 2x4x4", NMZ_POOL_AVG, 2, 4, 4, 2, 2, 0, 0},
        {"pool2d avg 3x3 s2 (overlapping)", NMZ_POOL_AVG, 1, 5, 5, 3, 3, 2, 2},
        {"pool2d avg 1x4 s1x2 (edge cut)", NMZ_POOL_AVG, 2, 3, 7, 1, 4, 1, 2},
    };
    size_t i;
    for (i = 0; i < sizeof cases / sizeof cases[0]; i++) {
        nmz_net *net = mknet(3, cases[i].c, cases[i].h, cases[i].w, 30 + i);
        CHECK_OK(nmz_net_add(net, nmz_layer_pool2d(cases[i].kind, cases[i].kh, cases[i].kw, cases[i].sh, cases[i].sw)));
        head(net, 3);
        check(cases[i].label, net, 2, 1, 1, 300 + i);
        nmz_net_free(net);
    }
    { /* a CNN with average pooling, relu kinks avoided by tanh */
        nmz_net *net = mknet(3, 1, 6, 6, 4);
        CHECK_OK(nmz_net_add(net, nmz_layer_conv2d(2, 3, 3, 1, 1, NMZ_INIT_AUTO)));
        CHECK_OK(nmz_net_add(net, nmz_layer_activation(NMZ_ACT_TANH, 0)));
        CHECK_OK(nmz_net_add(net, nmz_layer_pool2d(NMZ_POOL_AVG, 2, 3, 2, 3)));
        head(net, 2);
        check("conv-tanh-avgpool 2x3-dense", net, 2, 0, 1, 39);
        nmz_net_free(net);
    }
}

static void test_pool2d_errors_and_file(void) {
    nmz_net *net = mknet(3, 1, 4, 4, 1);
    CHECK(nmz_layer_pool2d(NMZ_POOL_MAX, 0, 2, 0, 0) == NULL && strstr(nmz_last_error(), "pool2d"));
    CHECK(nmz_layer_pool2d((nmz_pool)7, 2, 2, 0, 0) == NULL && strstr(nmz_last_error(), "max or avg"));
    CHECK_STATUS(nmz_net_add(net, nmz_layer_pool2d(NMZ_POOL_AVG, 5, 2, 0, 0)), NMZ_ERR_SHAPE);
    CHECK(strstr(nmz_last_error(), "larger than the input 4x4") != NULL);
    nmz_net_free(net);
    net = mknet(1, 16, 0, 0, 1);
    CHECK_STATUS(nmz_net_add(net, nmz_layer_pool2d(NMZ_POOL_MAX, 2, 2, 0, 0)), NMZ_ERR_SHAPE);
    CHECK(strstr(nmz_last_error(), "[channels, height, width]") != NULL);
    nmz_net_free(net);
    net = mknet(3, 2, 6, 6, 3);
    CHECK_OK(nmz_net_add(net, nmz_layer_pool2d(NMZ_POOL_AVG, 2, 3, 1, 2)));
    CHECK_OK(nmz_net_add(net, nmz_layer_pool2d(NMZ_POOL_MAX, 2, 1, 0, 0)));
    head(net, 2);
    CHECK_OK(nmz_net_build(net));
    roundtrip(net, 2, "pool2d.nmz");
    nmz_net_free(net);
}

/* ============================================================= batchnorm */

static void test_batchnorm_by_hand(void) {
    nmz_net *net = mknet(1, 2, 0, 0, 1);
    nmz_tensor x = NMZ_TENSOR_EMPTY;
    const nmz_tensor *y;
    const float *rm, *rv;
    int64_t xs[2] = {4, 2};
    static const float v[8] = {1, 10, 2, 20, 3, 30, 6, 40};
    CHECK_OK(nmz_net_add(net, nmz_layer_batchnorm(0.5f, 0)));
    CHECK_OK(nmz_net_build(net));
    CHECK(nmz_layer_batchnorm_stats(nmz_net_layer(net, 0), &rm, &rv) == 2 && rm[0] == 0 && rv[1] == 1);
    CHECK_OK(nmz_tensor_init(&x, 2, xs));
    memcpy(x.data, v, sizeof v);
    /* training: feature 0 has mean 3, variance (4+1+0+9)/4 = 3.5 */
    CHECK_OK(nmz_net_forward_mode(net, &x, 1, &y));
    CHECK_NEAR(y->data[0], (1 - 3) / sqrt(3.5 + 1e-5), 1e-5);
    CHECK_NEAR(y->data[6], (6 - 3) / sqrt(3.5 + 1e-5), 1e-5);
    CHECK_NEAR(y->data[1], (10 - 25) / sqrt(125 + 1e-5), 1e-5);
    /* running ← 0.5·running + 0.5·batch, variance unbiased: 3.5·4/3 */
    CHECK_NEAR(rm[0], 1.5, 1e-6);
    CHECK_NEAR(rv[0], 0.5 + 0.5 * 3.5 * 4 / 3, 1e-5);
    CHECK_NEAR(rm[1], 12.5, 1e-5);
    /* evaluation uses the running statistics */
    CHECK_OK(nmz_net_forward_mode(net, &x, 0, &y));
    CHECK_NEAR(y->data[0], (1 - 1.5) / sqrt(0.5 + 0.5 * 3.5 * 4 / 3 + 1e-5), 1e-5);
    CHECK_NEAR(rm[0], 1.5, 1e-6); /* and leaves them alone */
    nmz_tensor_free(&x);
    /* a training batch of one value per feature: running statistics, not updated */
    xs[0] = 1;
    CHECK_OK(nmz_tensor_init(&x, 2, xs));
    x.data[0] = 7;
    x.data[1] = 8;
    CHECK_OK(nmz_net_forward_mode(net, &x, 1, &y));
    CHECK_NEAR(y->data[0], (7 - 1.5) / sqrt(0.5 + 0.5 * 3.5 * 4 / 3 + 1e-5), 1e-5);
    CHECK_NEAR(rm[0], 1.5, 1e-6);
    nmz_tensor_free(&x);
    nmz_net_free(net);

    /* per channel on [C, H, W]: the statistics are over B·H·W values */
    net = mknet(3, 2, 1, 2, 1);
    CHECK_OK(nmz_net_add(net, nmz_layer_batchnorm(1.0f, 0)));
    CHECK_OK(nmz_net_build(net));
    {
        int64_t s4[4] = {2, 2, 1, 2};
        static const float w[8] = {1, 2, 100, 100, 3, 6, 100, 300}; /* channel 0: 1 2 3 6; channel 1: 100 100 100 300 */
        CHECK_OK(nmz_tensor_init(&x, 4, s4));
        memcpy(x.data, w, sizeof w);
        CHECK_OK(nmz_net_forward_mode(net, &x, 1, &y));
        nmz_layer_batchnorm_stats(nmz_net_layer(net, 0), &rm, &rv);
        CHECK_NEAR(rm[0], 3, 1e-6);
        CHECK_NEAR(rm[1], 150, 1e-4);
        CHECK_NEAR(rv[0], 14.0 / 3, 1e-5);
        CHECK_NEAR(y->data[5], (6 - 3) / sqrt(3.5 + 1e-5), 1e-5);
        nmz_tensor_free(&x);
    }
    {
        char d[128];
        nmz_layer_describe(nmz_net_layer(net, 0), d, sizeof d);
        CHECK(!strcmp(d, "batchnorm 2 per channel (momentum 1, eps 1e-05)"));
    }
    nmz_net_free(net);
    CHECK(nmz_layer_batchnorm(1.5f, 0) == NULL && strstr(nmz_last_error(), "momentum must be in (0, 1]"));
    CHECK(nmz_layer_batchnorm(0.1f, -1) == NULL && strstr(nmz_last_error(), "eps must be in (0, 1)"));
}

static void test_gradcheck_batchnorm(void) {
    int mode;
    for (mode = 1; mode >= 0; mode--) {
        char label[96];
        nmz_net *net = mknet(1, 5, 0, 0, 3);
        CHECK_OK(nmz_net_add_dense(net, 4, NMZ_ACT_TANH, NMZ_INIT_AUTO));
        CHECK_OK(nmz_net_add(net, nmz_layer_batchnorm(0, 0)));
        CHECK_OK(nmz_net_add_dense(net, 3, NMZ_ACT_LINEAR, NMZ_INIT_AUTO));
        CHECK_OK(nmz_net_build(net));
        if (!mode) { /* evaluation: non-trivial running statistics first */
            nmz_tensor x = NMZ_TENSOR_EMPTY;
            nmz_rng r;
            int k;
            nmz_rng_seed(&r, 4, 4);
            input_for(net, 6, &x);
            for (k = 0; k < 5; k++) {
                fill(&x, &r, -2, 2);
                CHECK_OK(nmz_net_forward_mode(net, &x, 1, NULL));
            }
            nmz_tensor_free(&x);
        }
        snprintf(label, sizeof label, "batchnorm [F], %s", mode ? "training, batch 4" : "evaluation");
        check(label, net, 4, 0, mode, 41 + mode);
        nmz_net_free(net);

        net = mknet(3, 2, 3, 3, 5);
        /* (a conv bias right before batchnorm has a gradient of exactly 0 in
         * training: the batch mean removes it; tanh in between avoids that) */
        CHECK_OK(nmz_net_add(net, nmz_layer_conv2d(3, 2, 2, 1, 0, NMZ_INIT_AUTO)));
        CHECK_OK(nmz_net_add(net, nmz_layer_activation(NMZ_ACT_TANH, 0)));
        CHECK_OK(nmz_net_add(net, nmz_layer_batchnorm(0, 0)));
        head(net, 2);
        snprintf(label, sizeof label, "conv-tanh-batchnorm [C,H,W], %s", mode ? "training, batch 2" : "evaluation");
        check(label, net, 2, 0, mode, 43 + mode);
        nmz_net_free(net);

        net = mknet(2, 4, 3, 0, 6);
        CHECK_OK(nmz_net_add(net, nmz_layer_batchnorm(0, 0)));
        CHECK_OK(nmz_net_add(net, nmz_layer_lstm(4, NMZ_INIT_AUTO, 1.0f)));
        CHECK_OK(nmz_net_add(net, nmz_layer_last_step()));
        CHECK_OK(nmz_net_add(net, nmz_layer_dense(2, NMZ_INIT_AUTO)));
        snprintf(label, sizeof label, "batchnorm [T,F] -> lstm -> last, %s", mode ? "training, batch 2" : "evaluation");
        check(label, net, 2, 0, mode, 45 + mode);
        nmz_net_free(net);
    }
    { /* training batch of 1 on [F]: the running-statistics path */
        nmz_net *net = mknet(1, 3, 0, 0, 7);
        CHECK_OK(nmz_net_add(net, nmz_layer_batchnorm(0, 0)));
        CHECK_OK(nmz_net_add_dense(net, 2, NMZ_ACT_SIGMOID, NMZ_INIT_AUTO));
        check("batchnorm, training batch of 1", net, 1, 0, 1, 47);
        nmz_net_free(net);
    }
}

static void test_batchnorm_file_and_gradcheck_state(void) {
    nmz_net *net = mknet(1, 3, 0, 0, 8);
    nmz_tensor x = NMZ_TENSOR_EMPTY, t = NMZ_TENSOR_EMPTY;
    nmz_gradcheck_result res;
    const float *rm, *rv;
    float before[6];
    nmz_rng r;
    int k;
    CHECK_OK(nmz_net_add(net, nmz_layer_batchnorm(0.25f, 1e-3f)));
    CHECK_OK(nmz_net_add_dense(net, 2, NMZ_ACT_LINEAR, NMZ_INIT_AUTO));
    CHECK_OK(nmz_net_build(net));
    nmz_rng_seed(&r, 1, 1);
    input_for(net, 5, &x);
    for (k = 0; k < 3; k++) {
        fill(&x, &r, -3, 3);
        CHECK_OK(nmz_net_forward_mode(net, &x, 1, NULL));
    }
    nmz_layer_batchnorm_stats(nmz_net_layer(net, 0), &rm, &rv);
    for (k = 0; k < 3; k++) {
        before[k] = rm[k];
        before[k + 3] = rv[k];
    }
    CHECK(rm[0] != 0 && rv[0] != 1);
    /* a training-mode gradient check leaves the running statistics as they were */
    {
        int64_t ts[2] = {5, 2};
        CHECK_OK(nmz_tensor_init(&t, 2, ts));
    }
    CHECK_OK(nmz_net_gradcheck_mode(net, &x, &t, 1e-3, 0, 0, 1, &res));
    CHECK(res.failures == 0);
    for (k = 0; k < 3; k++) CHECK(rm[k] == before[k] && rv[k] == before[k + 3]);
    /* the running statistics are saved (eval output equal after a load) */
    roundtrip(net, 3, "batchnorm.nmz");
    {
        nmz_net *back = NULL;
        const float *bm = NULL, *bv = NULL; /* set when the stats call returns 3 (MSVC C4701/C4703 cannot see that) */
        CHECK_OK(nmz_net_load(&back, test_path("batchnorm.nmz")));
        CHECK(back && nmz_layer_batchnorm_stats(nmz_net_layer(back, 0), &bm, &bv) == 3);
        for (k = 0; back && k < 3; k++) CHECK(bm[k] == before[k] && bv[k] == before[k + 3]);
        CHECK(back && nmz_layer_param_count(nmz_net_layer(back, 0)) == 2 &&
              !strcmp(nmz_layer_param_name(nmz_net_layer(back, 0), 0), "gamma"));
        nmz_net_free(back);
    }
    /* reinit puts them back to 0 and 1 */
    CHECK_OK(nmz_net_reinit(net, 3));
    CHECK(rm[0] == 0.0f && rv[2] == 1.0f);
    nmz_tensor_free(&x);
    nmz_tensor_free(&t);
    nmz_net_free(net);
}

/* ================================================================== res */

static void test_res_by_hand_and_errors(void) {
    nmz_net *net = mknet(1, 3, 0, 0, 1);
    nmz_layer *parts[3];
    nmz_tensor x = NMZ_TENSOR_EMPTY;
    const nmz_tensor *y;
    nmz_layer *res;
    int i;
    int64_t xs[2] = {1, 3};
    char d[160];
    parts[0] = nmz_layer_dense(3, NMZ_INIT_XAVIER);
    CHECK_OK(nmz_net_add(net, nmz_layer_residual(1, parts)));
    CHECK_OK(nmz_net_build(net));
    res = nmz_net_layer(net, 0);
    CHECK(nmz_layer_param_count(res) == 2 && !strcmp(nmz_layer_param_name(res, 0), "f0.W") &&
          !strcmp(nmz_layer_param_name(res, 1), "f0.b"));
    CHECK(nmz_layer_residual_count(res) == 1 && !strcmp(nmz_layer_type(nmz_layer_residual_part(res, 0)), "dense"));
    nmz_tensor_zero(nmz_layer_param_value(res, 0));
    for (i = 0; i < 3; i++) nmz_layer_param_value(res, 1)->data[i] = 0.5f * (float)i;
    CHECK_OK(nmz_tensor_init(&x, 2, xs));
    x.data[0] = 1;
    x.data[1] = 2;
    x.data[2] = 3;
    CHECK_OK(nmz_net_forward(net, &x, &y));
    CHECK(y->data[0] == 1.0f && y->data[1] == 2.5f && y->data[2] == 4.0f); /* x + (0·x + b) */
    nmz_layer_describe(res, d, sizeof d);
    CHECK(!strcmp(d, "res 3 (y = x + f(x), f = dense)"));
    nmz_tensor_free(&x);
    nmz_net_free(net);

    /* f must keep the shape */
    net = mknet(1, 4, 0, 0, 1);
    parts[0] = nmz_layer_dense(8, NMZ_INIT_AUTO);
    parts[1] = nmz_layer_activation(NMZ_ACT_RELU, 0);
    CHECK_STATUS(nmz_net_add(net, nmz_layer_residual(2, parts)), NMZ_ERR_SHAPE);
    CHECK(strstr(nmz_last_error(), "res( ... ) turns the input 4 into 8") != NULL);
    /* a part's own error names the part */
    parts[0] = nmz_layer_dense(4, NMZ_INIT_AUTO);
    parts[1] = nmz_layer_maxpool2d(2, 0);
    CHECK_STATUS(nmz_net_add(net, nmz_layer_residual(2, parts)), NMZ_ERR_SHAPE);
    CHECK(strstr(nmz_last_error(), "res part 1 (maxpool2d):") != NULL);
    /* a NULL part, an embedding, two stateful parts */
    parts[0] = nmz_layer_dense(4, NMZ_INIT_AUTO);
    parts[1] = NULL;
    CHECK(nmz_layer_residual(2, parts) == NULL && strstr(nmz_last_error(), "part 1 is NULL"));
    parts[0] = nmz_layer_embedding(10, 4, NMZ_INIT_AUTO);
    CHECK(nmz_layer_residual(1, parts) == NULL && strstr(nmz_last_error(), "embedding layer cannot be inside res"));
    parts[0] = nmz_layer_rnn(4, NMZ_INIT_AUTO);
    parts[1] = nmz_layer_lstm(4, NMZ_INIT_AUTO, 1);
    CHECK(nmz_layer_residual(2, parts) == NULL && strstr(nmz_last_error(), "both carry state"));
    CHECK(nmz_layer_residual(0, parts) == NULL && strstr(nmz_last_error(), "at least 1 layer"));
    nmz_net_free(net);
}

static void test_gradcheck_res(void) {
    nmz_layer *p[4], *inner[2];
    nmz_net *net = mknet(1, 4, 0, 0, 2);
    p[0] = nmz_layer_dense(6, NMZ_INIT_AUTO);
    p[1] = nmz_layer_activation(NMZ_ACT_TANH, 0);
    p[2] = nmz_layer_dense(4, NMZ_INIT_AUTO);
    CHECK_OK(nmz_net_add(net, nmz_layer_residual(3, p)));
    CHECK_OK(nmz_net_add_dense(net, 2, NMZ_ACT_LINEAR, NMZ_INIT_AUTO));
    check("res(dense, tanh, dense) on [4]", net, 3, 0, 1, 51);
    nmz_net_free(net);

    /* relu inside: the kink detector sees it (input away from kinks) */
    net = mknet(1, 4, 0, 0, 3);
    p[0] = nmz_layer_dense(4, NMZ_INIT_AUTO);
    p[1] = nmz_layer_activation(NMZ_ACT_RELU, 0);
    p[2] = nmz_layer_dense(4, NMZ_INIT_AUTO);
    CHECK_OK(nmz_net_add(net, nmz_layer_residual(3, p)));
    CHECK_OK(nmz_net_add_dense(net, 2, NMZ_ACT_LINEAR, NMZ_INIT_AUTO));
    check("res(dense, relu, dense)", net, 2, 0, 1, 52);
    nmz_net_free(net);

    /* a residual conv block on [2,4,4] (tanh before batchnorm: a conv bias
     * right before it has a gradient of exactly 0, see above) */
    net = mknet(3, 2, 4, 4, 4);
    p[0] = nmz_layer_conv2d(2, 3, 3, 1, NMZ_PAD_SAME, NMZ_INIT_AUTO);
    p[1] = nmz_layer_activation(NMZ_ACT_TANH, 0);
    p[2] = nmz_layer_batchnorm(0, 0);
    p[3] = nmz_layer_conv2d(2, 3, 3, 1, NMZ_PAD_SAME, NMZ_INIT_AUTO);
    CHECK_OK(nmz_net_add(net, nmz_layer_residual(4, p)));
    CHECK_OK(nmz_net_add(net, nmz_layer_pool2d(NMZ_POOL_AVG, 2, 2, 0, 0)));
    head(net, 2);
    check("res(conv, tanh, bn, conv) -> avgpool", net, 2, 0, 1, 53);
    check("res(conv, tanh, bn, conv), evaluation", net, 2, 0, 0, 54);
    nmz_net_free(net);

    /* nested: res(res(dense, tanh), dense) */
    net = mknet(1, 3, 0, 0, 5);
    inner[0] = nmz_layer_dense(3, NMZ_INIT_AUTO);
    inner[1] = nmz_layer_activation(NMZ_ACT_TANH, 0);
    p[0] = nmz_layer_residual(2, inner);
    p[1] = nmz_layer_dense(3, NMZ_INIT_AUTO);
    CHECK_OK(nmz_net_add(net, nmz_layer_residual(2, p)));
    CHECK_OK(nmz_net_add_dense(net, 2, NMZ_ACT_SIGMOID, NMZ_INIT_AUTO));
    check("res(res(dense, tanh), dense)", net, 2, 0, 1, 55);
    CHECK(!strcmp(nmz_layer_param_name(nmz_net_layer(net, 0), 0), "f0.f0.W"));
    nmz_net_free(net);

    /* a residual LSTM on a numeric sequence */
    net = mknet(2, 5, 3, 0, 6);
    p[0] = nmz_layer_lstm(3, NMZ_INIT_AUTO, 1.0f);
    CHECK_OK(nmz_net_add(net, nmz_layer_residual(1, p)));
    CHECK_OK(nmz_net_add(net, nmz_layer_time_mean()));
    CHECK_OK(nmz_net_add(net, nmz_layer_dense(2, NMZ_INIT_AUTO)));
    check("res(lstm) on 5x3 -> tmean", net, 2, 0, 1, 56);
    nmz_net_free(net);
}

static void test_res_trace_and_file(void) {
    nmz_layer *p[3], *inner[2];
    nmz_net *net = mknet(1, 3, 0, 0, 7);
    nmz_trace_recorder *rec = NULL;
    nmz_tensor x = NMZ_TENSOR_EMPTY, t = NMZ_TENSOR_EMPTY;
    size_t i;
    int saw_part = 0, saw_act = 0, saw_res_f = 0, saw_res_b = 0, saw_nested = 0, saw_update = 0;
    inner[0] = nmz_layer_dense(3, NMZ_INIT_AUTO);
    inner[1] = nmz_layer_activation(NMZ_ACT_RELU, 0);
    p[0] = nmz_layer_dense(3, NMZ_INIT_AUTO);
    p[1] = nmz_layer_activation(NMZ_ACT_TANH, 0);
    p[2] = nmz_layer_residual(2, inner);
    CHECK_OK(nmz_net_add(net, nmz_layer_residual(3, p)));
    CHECK_OK(nmz_net_add(net, nmz_layer_batchnorm(0, 0)));
    CHECK_OK(nmz_net_add_dense(net, 2, NMZ_ACT_LINEAR, NMZ_INIT_AUTO));
    CHECK_OK(nmz_net_build(net));
    CHECK_OK(nmz_trace_recorder_create(&rec));
    nmz_net_set_trace(net, nmz_trace_recorder_fn, rec);
    input_for(net, 2, &x);
    {
        nmz_rng r;
        nmz_rng_seed(&r, 3, 3);
        fill(&x, &r, -1, 1);
    }
    {
        int64_t ts[2] = {2, 2};
        CHECK_OK(nmz_tensor_init(&t, 2, ts));
    }
    CHECK_OK(nmz_net_forward_mode(net, &x, 1, NULL));
    CHECK_OK(nmz_net_backward(net, &t, NULL));
    CHECK_OK(nmz_net_update(net, 0.1f, 0));
    for (i = 0; i < nmz_trace_recorder_count(rec); i++) {
        const nmz_trace_event *ev = nmz_trace_recorder_get(rec, i);
        if (ev->layer == 0 && !strcmp(ev->layer_type, "dense") && !strcmp(ev->detail, "f0")) saw_part++;
        if (ev->layer == 0 && !strcmp(ev->layer_type, "activation") && !strcmp(ev->detail, "f1.tanh")) saw_act++;
        if (ev->layer == 0 && !strcmp(ev->layer_type, "activation") && !strcmp(ev->detail, "f2.f1.relu")) saw_nested++;
        if (!strcmp(ev->layer_type, "residual") && ev->phase == NMZ_TRACE_FORWARD &&
            (!strcmp(ev->detail, "") || !strcmp(ev->detail, "f2")) && nmz_trace_find(ev, "f(x)") &&
            nmz_trace_find(ev, "y"))
            saw_res_f++;
        if (!strcmp(ev->layer_type, "residual") && ev->phase == NMZ_TRACE_BACKWARD && nmz_trace_find(ev, "dL/dx_f"))
            saw_res_b++;
        if (ev->phase == NMZ_TRACE_UPDATE && !strcmp(ev->layer_type, "residual") && !strcmp(ev->detail, "f2.f0.W"))
            saw_update++;
        if (!strcmp(ev->layer_type, "batchnorm") && ev->phase == NMZ_TRACE_FORWARD)
            CHECK(nmz_trace_find(ev, "running_mean") && nmz_trace_find(ev, "x_hat") && !strcmp(ev->detail, "batch"));
    }
    CHECK(saw_part == 2 && saw_act == 2 && saw_nested == 2); /* forward and backward each */
    CHECK_MSG(saw_res_f == 2 && saw_res_b == 2 && saw_update == 1, "%d %d %d", saw_res_f, saw_res_b, saw_update);
    nmz_net_set_trace(net, NULL, NULL);
    nmz_trace_recorder_free(rec);
    roundtrip(net, 2, "res.nmz");
    nmz_tensor_free(&x);
    nmz_tensor_free(&t);
    nmz_net_free(net);
}

/* ============================================== numeric sequence input */

static void test_last_and_tmean_by_hand(void) {
    nmz_net *net = mknet(2, 3, 2, 0, 1);
    nmz_tensor x = NMZ_TENSOR_EMPTY, t = NMZ_TENSOR_EMPTY;
    const nmz_tensor *y;
    const float *dx;
    int i;
    int64_t xs[3] = {1, 3, 2}, ts[2] = {1, 2};
    char d[96];
    CHECK_OK(nmz_net_add(net, nmz_layer_last_step()));
    CHECK_OK(nmz_tensor_init(&x, 3, xs));
    for (i = 0; i < 6; i++) x.data[i] = (float)(i + 1); /* steps (1,2) (3,4) (5,6) */
    CHECK_OK(nmz_net_forward(net, &x, &y));
    CHECK(y->rank == 2 && y->shape[1] == 2 && y->data[0] == 5 && y->data[1] == 6);
    CHECK_OK(nmz_tensor_init(&t, 2, ts));
    CHECK_OK(nmz_net_backward(net, &t, NULL));
    dx = nmz_net_input_grad(net)->data;
    CHECK(dx[0] == 0 && dx[3] == 0 && dx[4] == 5 && dx[5] == 6); /* rows = 1: δ = y */
    nmz_layer_describe(nmz_net_layer(net, 0), d, sizeof d);
    CHECK(!strcmp(d, "last_step 3x2->2 (the last step)"));
    nmz_net_free(net);
    net = mknet(2, 3, 2, 0, 1);
    CHECK_OK(nmz_net_add(net, nmz_layer_time_mean()));
    CHECK_OK(nmz_net_forward(net, &x, &y));
    CHECK(y->data[0] == 3 && y->data[1] == 4);
    CHECK_OK(nmz_net_backward(net, &t, NULL));
    dx = nmz_net_input_grad(net)->data;
    CHECK_NEAR(dx[0], 1.0, 1e-7);
    CHECK_NEAR(dx[5], 4.0 / 3, 1e-6);
    nmz_net_free(net);
    net = mknet(1, 4, 0, 0, 1);
    CHECK_STATUS(nmz_net_add(net, nmz_layer_last_step()), NMZ_ERR_SHAPE);
    CHECK(strstr(nmz_last_error(), "last needs [steps, features]") != NULL);
    nmz_net_free(net);
    nmz_tensor_free(&x);
    nmz_tensor_free(&t);
}

static void test_gradcheck_numeric_sequences(void) {
    int pool;
    for (pool = 0; pool < 2; pool++) {
        const char *how = pool ? "tmean" : "last";
        char label[96];
        nmz_net *net;
        int kind;
        for (kind = 0; kind < 3; kind++) {
            static const char *const names[3] = {"rnn", "lstm", "gru"};
            net = mknet(2, 6, 3, 0, 60 + kind);
            CHECK_OK(nmz_net_add(net, kind == 0   ? nmz_layer_rnn(4, NMZ_INIT_AUTO)
                                      : kind == 1 ? nmz_layer_lstm(4, NMZ_INIT_AUTO, 1.0f)
                                                  : nmz_layer_gru(4, NMZ_INIT_AUTO)));
            CHECK_OK(nmz_net_add(net, pool ? nmz_layer_time_mean() : nmz_layer_last_step()));
            CHECK_OK(nmz_net_add_dense(net, 2, NMZ_ACT_LINEAR, NMZ_INIT_AUTO));
            snprintf(label, sizeof label, "%s on 6x3 floats -> %s -> dense", names[kind], how);
            check(label, net, 2, 0, 1, 600 + kind);
            CHECK(!nmz_net_is_sequence(net) && nmz_net_input_size(net) == 18 && nmz_net_output_size(net) == 2);
            nmz_net_free(net);
        }
        /* a Transformer on numbers: proj (dense on the last dim) -> pos -> block */
        net = mknet(2, 5, 3, 0, 70);
        CHECK_OK(nmz_net_add(net, nmz_layer_dense(8, NMZ_INIT_AUTO)));
        CHECK_OK(nmz_net_add(net, nmz_layer_posenc(NMZ_POS_LEARNED, 8)));
        CHECK_OK(nmz_net_add(net, nmz_layer_block(2, 0, 16, NMZ_ACT_GELU, 0)));
        CHECK_OK(nmz_net_add(net, pool ? nmz_layer_time_mean() : nmz_layer_last_step()));
        CHECK_OK(nmz_net_add_dense(net, 2, NMZ_ACT_LINEAR, NMZ_INIT_AUTO));
        CHECK(nmz_net_layer(net, 0)->out_rank == 2 && nmz_net_layer(net, 0)->out_shape[0] == 5 &&
              nmz_net_layer(net, 0)->out_shape[1] == 8);
        snprintf(label, sizeof label, "proj-pos-block on 5x3 floats -> %s", how);
        check(label, net, 2, 0, 1, 700 + pool);
        nmz_net_free(net);
    }
    { /* the context window must hold the steps */
        nmz_net *net = mknet(2, 9, 3, 0, 1);
        nmz_tensor x = NMZ_TENSOR_EMPTY;
        CHECK_OK(nmz_net_add(net, nmz_layer_dense(4, NMZ_INIT_AUTO)));
        CHECK_OK(nmz_net_add(net, nmz_layer_posenc(NMZ_POS_SINUSOIDAL, 8)));
        input_for(net, 1, &x);
        CHECK_STATUS(nmz_net_forward(net, &x, NULL), NMZ_ERR_SHAPE);
        CHECK(strstr(nmz_last_error(), "9 positions do not fit the context window of 8") != NULL);
        nmz_tensor_free(&x);
        nmz_net_free(net);
    }
}

/* a numeric-sequence forecaster learns something and saves/loads */
static void test_forecaster_trains(void) {
    nmz_net *net = mknet(2, 8, 1, 0, 9);
    nmz_dataset *ds = NULL;
    nmz_train_opts o = nmz_train_defaults();
    nmz_train_result res;
    float *x, *y;
    int i, k, n = 64;
    double first = 0, last = 0;
    x = malloc((size_t)n * 8 * sizeof *x);
    y = malloc((size_t)n * sizeof *y);
    for (i = 0; i < n; i++) { /* a sine wave: predict the next value */
        for (k = 0; k < 8; k++) x[i * 8 + k] = (float)sin(0.4 * (i + k));
        y[i] = (float)sin(0.4 * (i + 8));
    }
    CHECK_OK(nmz_net_add(net, nmz_layer_gru(8, NMZ_INIT_AUTO)));
    CHECK_OK(nmz_net_add(net, nmz_layer_last_step()));
    CHECK_OK(nmz_net_add(net, nmz_layer_dense(1, NMZ_INIT_AUTO)));
    CHECK_OK(nmz_net_build(net));
    CHECK_OK(nmz_dataset_create(&ds, n, 8, 1, x, y));
    o.optimizer = NMZ_OPT_ADAM;
    o.learning_rate = 0.01f;
    o.batch_size = 16;
    o.target_loss = 0;
    o.max_epochs = 1;
    CHECK_OK(nmz_net_train(net, ds, &o, &res));
    first = res.loss;
    o.max_epochs = 60;
    CHECK_OK(nmz_net_train(net, ds, &o, &res));
    last = res.loss;
    CHECK_MSG(last < first * 0.2, "loss %g -> %g", first, last);
    test_note("gru forecaster on a sine wave: loss %.4f -> %.4f", first, last);
    roundtrip(net, 4, "forecaster.nmz");
    nmz_dataset_free(ds);
    free(x);
    free(y);
    nmz_net_free(net);
}

/* ============================================ the grammar (nmz_model_new) */

static void quiet(const char *line, void *user) {
    (void)line;
    ++*(int *)user;
}

/* build `new ARGS... --seed 1` from one string (split at spaces); NULL on failure. The seed: the same weights every
 * run (without it a new model's seed comes from the clock) */
static nmz_net *model(const char *args, int *lines) {
    char buf[512], *argv[34], *p;
    int argc = 0;
    nmz_model_env env;
    nmz_net *net = NULL;
    snprintf(buf, sizeof buf, "%s", args);
    for (p = strtok(buf, " "); p && argc < 32; p = strtok(NULL, " ")) argv[argc++] = p;
    argv[argc++] = "--seed";
    argv[argc++] = "1";
    memset(&env, 0, sizeof env);
    env.print = quiet;
    env.user = lines;
    *lines = 0;
    if (nmz_model_new(argc, argv, &env, &net) != NMZ_OK) return NULL;
    return net;
}

static const char *type_at(nmz_net *net, int i) { return nmz_layer_type(nmz_net_layer(net, i)); }

/* ================================================================ patches */

/* y[p][(c·k + i)·k + j] = x[c][py·k + i][px·k + j]; the backward puts every value back */
static void test_patches_by_hand(void) {
    nmz_net *net = mknet(3, 2, 4, 6, 1);
    nmz_tensor x = NMZ_TENSOR_EMPTY, t = NMZ_TENSOR_EMPTY;
    const nmz_tensor *y;
    const float *dx;
    int b, c, r, q, bad = 0;
    int64_t i, xs[4] = {2, 2, 4, 6};
    char d[96];
    CHECK_OK(nmz_net_add(net, nmz_layer_patches(2)));
    CHECK_OK(nmz_tensor_init(&x, 4, xs));
    for (i = 0; i < x.size; i++) x.data[i] = (float)i;
    CHECK_OK(nmz_net_forward(net, &x, &y));
    CHECK(y->rank == 3 && y->shape[0] == 2 && y->shape[1] == 6 && y->shape[2] == 8);
    for (b = 0; b < 2; b++)
        for (c = 0; c < 2; c++)
            for (r = 0; r < 4; r++)
                for (q = 0; q < 6; q++) {
                    int p = (r / 2) * 3 + q / 2, f = (c * 2 + r % 2) * 2 + q % 2;
                    bad += y->data[(b * 6 + p) * 8 + f] != x.data[((b * 2 + c) * 4 + r) * 6 + q];
                }
    CHECK(bad == 0);
    CHECK_OK(nmz_tensor_init(&t, 3, y->shape));
    for (i = 0; i < t.size; i++) t.data[i] = y->data[i] + 2.0f; /* MSE: dy = (y − t)·2/size */
    CHECK_OK(nmz_net_set_loss(net, NMZ_LOSS_MSE));
    CHECK_OK(nmz_net_forward(net, &x, &y));
    CHECK_OK(nmz_net_backward(net, &t, NULL));
    dx = nmz_net_input_grad(net)->data;
    for (i = 0, bad = 0; i < x.size; i++) bad += dx[i] != dx[0];
    CHECK(bad == 0 && dx[0] < 0);
    nmz_layer_describe(nmz_net_layer(net, 0), d, sizeof d);
    CHECK(!strcmp(d, "patches 2x4x6->6x8 (6 squares of 2x2)"));
    nmz_net_free(net);
    nmz_tensor_free(&x);
    nmz_tensor_free(&t);
}

/* conv before the squares: its gradients come back through the patches' backward */
static void test_gradcheck_patches(void) {
    nmz_net *net = mknet(3, 2, 4, 6, 7);
    CHECK_OK(nmz_net_add(net, nmz_layer_conv2d(3, 3, 3, 1, 1, NMZ_INIT_AUTO)));
    CHECK_OK(nmz_net_add(net, nmz_layer_activation(NMZ_ACT_TANH, 0)));
    CHECK_OK(nmz_net_add(net, nmz_layer_patches(2)));
    CHECK_OK(nmz_net_add(net, nmz_layer_dense(5, NMZ_INIT_XAVIER)));
    CHECK_OK(nmz_net_add(net, nmz_layer_time_mean()));
    CHECK_OK(nmz_net_add(net, nmz_layer_dense(3, NMZ_INIT_XAVIER)));
    check("conv-tanh-patches 2x2-dense-mean-dense", net, 2, 0, 1, 71);
    nmz_net_free(net);
}

static void test_patches_errors_and_file(void) {
    nmz_net *net = mknet(3, 1, 8, 6, 1);
    CHECK(nmz_layer_patches(0) == NULL && strstr(nmz_last_error(), "patch k=0") != NULL);
    CHECK_STATUS(nmz_net_add(net, nmz_layer_patches(4)), NMZ_ERR_SHAPE);
    CHECK(strstr(nmz_last_error(), "the image is 8x6, not a multiple of 4") != NULL);
    nmz_net_free(net);
    net = mknet(2, 4, 4, 0, 1);
    CHECK_STATUS(nmz_net_add(net, nmz_layer_patches(2)), NMZ_ERR_SHAPE);
    CHECK(strstr(nmz_last_error(), "patch needs an image") != NULL);
    nmz_net_free(net);
    net = mknet(3, 3, 4, 4, 2);
    CHECK_OK(nmz_net_add(net, nmz_layer_patches(2)));
    CHECK_OK(nmz_net_add(net, nmz_layer_dense(4, NMZ_INIT_XAVIER)));
    head(net, 2);
    CHECK_OK(nmz_net_build(net));
    roundtrip(net, 2, "patches.nmz");
    nmz_net_free(net);
}

static void test_grammar(void) {
    int lines;
    nmz_net *net;
    char d[160];
    /* a square max pool with a square stride is maxpool2d; the other forms are pool2d */
    net = model("1x8x8 1:pool:k=2 3", &lines);
    CHECK(net && !strcmp(type_at(net, 0), "maxpool2d") && nmz_net_param_count(net) == 51);
    nmz_net_free(net);
    net = model("1x8x8 1:pool:k=3:stride=2 1:pool:k=1:max 3", &lines);
    CHECK(net && !strcmp(type_at(net, 0), "maxpool2d") && !strcmp(type_at(net, 1), "maxpool2d"));
    nmz_net_free(net);
    net = model("1x12x12 1:pool:k=2x3 1:pool:k=2:avg 1:pool:k=1x2:stride=1 1:pool:k=1:stride=1x1:avg 3", &lines);
    CHECK(net && !strcmp(type_at(net, 0), "pool2d") && !strcmp(type_at(net, 1), "pool2d") &&
          !strcmp(type_at(net, 2), "pool2d") && !strcmp(type_at(net, 3), "pool2d"));
    if (net) {
        nmz_layer_describe(nmz_net_layer(net, 0), d, sizeof d);
        CHECK(!strcmp(d, "pool2d max 1x12x12->1x6x4 (2x3, stride 2x3)"));
        nmz_layer_describe(nmz_net_layer(net, 2), d, sizeof d);
        CHECK(!strcmp(d, "pool2d max 1x3x2->1x3x1 (1x2, stride 1x1)"));
    }
    nmz_net_free(net);
    net = model("1x6x6 1:pool:k=2:stride=1x2 3", &lines);
    CHECK(net && !strcmp(type_at(net, 0), "pool2d") && nmz_net_layer(net, 0)->out_shape[1] == 5 &&
          nmz_net_layer(net, 0)->out_shape[2] == 3);
    nmz_net_free(net);
    /* batchnorm */
    net = model("4 4:bn 4:bn:momentum=0.25:eps=0.001 3", &lines);
    CHECK(net && !strcmp(type_at(net, 0), "batchnorm") && !strcmp(type_at(net, 1), "batchnorm"));
    if (net) {
        nmz_layer_describe(nmz_net_layer(net, 1), d, sizeof d);
        CHECK(!strcmp(d, "batchnorm 4 per feature (momentum 0.25, eps 0.001)"));
    }
    nmz_net_free(net);
    /* res: a dense part relu by default, the last part linear */
    net = model("16 res( 16:tanh 16 ) res( 16 res( 16 ) 16 ) 3:softmax", &lines);
    CHECK(net && !strcmp(type_at(net, 0), "residual") && nmz_layer_residual_count(nmz_net_layer(net, 0)) == 3 &&
          nmz_layer_residual_count(nmz_net_layer(net, 1)) == 4);
    if (net) {
        nmz_layer *r = nmz_net_layer(net, 1);
        CHECK(nmz_layer_activation_kind(nmz_layer_residual_part(r, 1)) == NMZ_ACT_RELU);
        CHECK(!strcmp(nmz_layer_type(nmz_layer_residual_part(r, 3)), "dense")); /* no activation after the last */
        CHECK(nmz_layer_residual_count(nmz_layer_residual_part(r, 2)) == 1);
    }
    nmz_net_free(net);
    /* time series: STEPSxFEATURES, every layer a number */
    net = model("500x4 64:lstm 64:last 1", &lines);
    CHECK(net && !nmz_net_is_sequence(net) && nmz_net_input_size(net) == 2000 && nmz_net_output_size(net) == 1);
    if (net) {
        nmz_layer *l0 = nmz_net_layer(net, 0);
        CHECK(l0->in_rank == 2 && l0->in_shape[0] == 500 && l0->in_shape[1] == 4);
        CHECK(nmz_net_layer_count(net) == 3 && !strcmp(type_at(net, 1), "last_step")); /* linear output */
        CHECK(nmz_net_train_config(net)->optimizer == NMZ_OPT_ADAM && nmz_net_train_config(net)->clip_norm == 5.0f);
    }
    nmz_net_free(net);
    net = model("64x4 32:proj 32:heads=2 32:last 3:linear", &lines); /* positions learned by default */
    CHECK(net && nmz_net_layer_count(net) == 5 && !strcmp(type_at(net, 0), "dense") &&
          !strcmp(type_at(net, 1), "posenc") && !strcmp(type_at(net, 2), "block") &&
          !strcmp(type_at(net, 3), "last_step") && nmz_net_output_size(net) == 3);
    if (net) {
        nmz_layer_describe(nmz_net_layer(net, 2), d, sizeof d);
        CHECK(strstr(d, "2 heads") != NULL);
    }
    nmz_net_free(net);
    net = model("64x4 32:proj:pos=none 32 32 32:mean 1", &lines); /* no positions; one head below 128 */
    CHECK(net && nmz_net_layer_count(net) == 5 && !strcmp(type_at(net, 1), "block") &&
          !strcmp(type_at(net, 3), "time_mean"));
    if (net) {
        nmz_layer_describe(nmz_net_layer(net, 1), d, sizeof d);
        CHECK(strstr(d, "(1 heads x 32") != NULL);
    }
    nmz_net_free(net);
    { /* neither heads= nor head_dim=: one head per 64 of the width, the most that split it evenly; heads=H alone: H of
       * width/H; head_dim=K alone: width/K of K; both: as written */
        static const struct {
            const char *spec, *heads;
        } hc[] = {{"64x4 64:proj 64 64:last 1", "(1 heads x 64"},
                  {"64x4 100:proj 100 100:last 1", "(1 heads x 100"},
                  {"64x4 160:proj 160 160:last 1", "(2 heads x 80"},
                  {"64x4 256:proj 256 256:last 1", "(4 heads x 64"},
                  {"64x4 384:proj 384 384:last 1", "(6 heads x 64"},
                  {"64x4 256:proj 256:heads=1 256:last 1", "(1 heads x 256"},
                  {"64x4 256:proj 256:head_dim=32 256:last 1", "(8 heads x 32"},
                  {"64x4 256:proj 256:head_dim=256 256:last 1", "(1 heads x 256"},
                  {"64x4 256:proj 256:heads=2:head_dim=32 256:last 1", "(2 heads x 32"}};
        size_t c;
        for (c = 0; c < sizeof hc / sizeof hc[0]; c++) {
            net = model(hc[c].spec, &lines);
            d[0] = '\0';
            if (net) nmz_layer_describe(nmz_net_layer(net, 2), d, sizeof d);
            CHECK_MSG(strstr(d, hc[c].heads) != NULL, "%s: %s, not %s", hc[c].spec, d, hc[c].heads);
            nmz_net_free(net);
        }
    }
    net = model("64x4 32:proj:pos=sin:tanh 32 32:last 1", &lines);
    CHECK(net && !strcmp(type_at(net, 1), "activation") && !strcmp(type_at(net, 2), "posenc"));
    nmz_net_free(net);
    net = model("30x2 8:gru 8:rnn 8:mean 4 2:softmax", &lines);
    CHECK(net && !strcmp(type_at(net, 2), "time_mean") && nmz_net_loss_kind(net) == NMZ_LOSS_CROSS_ENTROPY);
    nmz_net_free(net);
    net = model("16x3 8:lstm res( 8:lstm ) 8:dropout:rate=0.1 8:last 4:relu 4:dropout:rate=0.2 1", &lines);
    CHECK(net && !strcmp(type_at(net, 1), "residual") && !strcmp(type_at(net, 2), "dropout") &&
          !strcmp(type_at(net, 3), "last_step"));
    nmz_net_free(net);
    net = model("16x3 8:proj 8 res( 8:heads=2 ) 8:last 1", &lines);
    CHECK(net && !strcmp(type_at(net, 3), "residual"));
    nmz_net_free(net);
    net = model("64x4 256:proj res( 256:head_dim=16 ) 256:last 1", &lines); /* a block in res(...): the same rule */
    d[0] = '\0';
    if (net) nmz_layer_describe(nmz_layer_residual_part(nmz_net_layer(net, 2), 0), d, sizeof d);
    CHECK_MSG(strstr(d, "(16 heads x 16") != NULL, "res(256:head_dim=16): %s", d);
    nmz_net_free(net);
    /* an image's squares: patches, the proj, learned positions, blocks, the mean over the squares by default */
    net = model("1x8x8 16:patch:k=4 16 16 4:softmax", &lines);
    CHECK(net && nmz_net_layer_count(net) == 8 && !strcmp(type_at(net, 0), "patches") &&
          !strcmp(type_at(net, 1), "dense") && !strcmp(type_at(net, 2), "posenc") && !strcmp(type_at(net, 3), "block") &&
          !strcmp(type_at(net, 5), "time_mean") && nmz_net_param_count(net) == 6964 &&
          nmz_net_train_config(net)->optimizer == NMZ_OPT_ADAM);
    if (net) {
        nmz_layer_describe(nmz_net_layer(net, 2), d, sizeof d);
        CHECK(strstr(d, "learned (context 4,") != NULL);
    }
    nmz_net_free(net);
    net = model("3x32x32 64:patch:k=16:pos=sin 64 64:mean 32:relu 10", &lines); /* written pooling, a dense head */
    CHECK(net && nmz_net_layer(net, 0)->out_shape[0] == 4 && nmz_net_layer(net, 0)->out_shape[1] == 768 &&
          !strcmp(type_at(net, 4), "time_mean") && nmz_net_output_size(net) == 10);
    nmz_net_free(net);
    net = model("28x28 32:patch:k=7 16:lstm 10", &lines); /* HxW: one channel; the mean at the lstm's width */
    CHECK(net && !strcmp(type_at(net, 0), "patches") && !strcmp(type_at(net, 3), "time_mean") &&
          nmz_net_layer(net, 3)->out_shape[0] == 16);
    nmz_net_free(net);
    /* HxW without a sequence layer is still a one-channel image */
    net = model("8x8 2:conv:k=3 4", &lines);
    CHECK(net && nmz_net_layer(net, 0)->in_rank == 3 && nmz_net_layer(net, 0)->in_shape[0] == 1);
    nmz_net_free(net);
    net = model("8x8 1:bn 4", &lines);
    CHECK(net && nmz_net_layer(net, 0)->in_rank == 3);
    nmz_net_free(net);
}

/* the conv layers' output shapes of a model, in order: "CxHxW CxHxW ..." */
static void conv_shapes(nmz_net *net, char *out, size_t n) {
    int i;
    out[0] = '\0';
    for (i = 0; net && i < nmz_net_layer_count(net); i++) {
        const nmz_layer *l = nmz_net_layer(net, i);
        if (strcmp(nmz_layer_type(l), "conv2d")) continue;
        snprintf(out + strlen(out), n - strlen(out), "%s%" PRId64 "x%" PRId64
                                                     "x%" PRId64, out[0] ? " " : "", l->out_shape[0], l->out_shape[1],
                 l->out_shape[2]);
    }
}

/* conv's padding (same by default for stride 1 and an odd square kernel, zeros around the image), res( ... ) written
 * as its parts, an image output C:out with the l1 loss */
static void test_image_models(void) {
    nmz_net *net;
    char d[256];
    int lines;
    int64_t c = 0, h = 0, w = 0;
    net = model("3x9x7 4:conv:k=3 2:conv:k=5 4:conv:k=3:pad=0 4:conv:k=2 4:conv:k=3x1 4:conv:k=1 2:conv:k=3:stride=2 3",
                &lines);
    conv_shapes(net, d, sizeof d);
    CHECK_MSG(!strcmp(d, "4x9x7 2x9x7 4x7x5 4x6x4 4x4x4 4x4x4 2x1x1"), "%s (%s)", d, net ? "" : nmz_last_error());
    nmz_net_free(net);
    net = model("1x6x6 2:conv:k=3:pad=same 2:conv:k=3:pad=1 2:conv:k=3:pad=0 3", &lines);
    conv_shapes(net, d, sizeof d);
    CHECK_MSG(!strcmp(d, "2x6x6 2x6x6 2x4x4"), "%s", d);
    nmz_net_free(net);
    { /* the padding is zeros: a 3x3 sum of ones on a 3x3 image of ones counts 4 at a corner, 6 at an edge, 9 inside */
        nmz_tensor x = NMZ_TENSOR_EMPTY;
        const nmz_tensor *y;
        int i;
        int64_t xs[4] = {1, 1, 3, 3};
        net = mknet(3, 1, 3, 3, 1);
        CHECK_OK(nmz_net_add(net, nmz_layer_conv2d(1, 3, 3, 1, NMZ_PAD_SAME, NMZ_INIT_AUTO)));
        CHECK_OK(nmz_net_build(net));
        for (i = 0; i < 9; i++) nmz_layer_param_value(nmz_net_layer(net, 0), 0)->data[i] = 1.0f;
        nmz_tensor_zero(nmz_layer_param_value(nmz_net_layer(net, 0), 1));
        CHECK_OK(nmz_tensor_init(&x, 4, xs));
        for (i = 0; i < 9; i++) x.data[i] = 1.0f;
        CHECK_OK(nmz_net_forward(net, &x, &y));
        CHECK(y->data[0] == 4.0f && y->data[1] == 6.0f && y->data[4] == 9.0f && y->data[8] == 4.0f);
        nmz_tensor_free(&x);
        nmz_net_free(net);
    }
    /* res( ... ): the parts in series, the shape kept; a conv part relu by default, the last one linear */
    net = model("3x8x8 res( 8:conv:k=3 8:conv:k=3 3:conv:k=3 ) 3:out", &lines);
    CHECK_MSG(net != NULL, "%s", nmz_last_error());
    if (net) {
        nmz_layer *r = nmz_net_layer(net, 0);
        CHECK(nmz_net_layer_count(net) == 1 && !strcmp(nmz_layer_type(r), "residual") &&
              nmz_layer_residual_count(r) == 5 && !strcmp(nmz_layer_type(nmz_layer_residual_part(r, 4)), "conv2d"));
        CHECK(nmz_net_image_output(net, &c, &h, &w) && c == 3 && h == 8 && w == 8);
        CHECK(nmz_net_loss_kind(net) == NMZ_LOSS_L1 && nmz_net_output_size(net) == 192);
        CHECK(nmz_net_normalization(net, NULL, NULL, NULL, NULL) == NMZ_NORM_NONE);
    }
    nmz_net_free(net);
    net = model("3x8x8 res( 8:conv:k=3 3:conv:k=3:linear ) 3:out --loss l1", &lines); /* written as the defaults */
    CHECK_MSG(net && nmz_layer_residual_count(nmz_net_layer(net, 0)) == 3, "%s", nmz_last_error());
    nmz_net_free(net);
    net = model("12 res( 12:relu 12 ) res( 12 res( 12:tanh ) 12 ) 3", &lines); /* dense, nested */
    CHECK_MSG(net && nmz_layer_residual_count(nmz_net_layer(net, 1)) == 4 && !nmz_net_image_output(net, NULL, NULL, NULL),
              "%s", nmz_last_error());
    nmz_net_free(net);
    /* numeric gradients: res( conv conv ) as written, and an image output with its l1 loss */
    net = model("1x5x5 res( 3:conv:k=3:tanh 1:conv:k=3 ) 2 --normalize none", &lines);
    if (net) check("res( 3:conv:k=3:tanh 1:conv:k=3 ) -> 2", net, 2, 0, 1, 57);
    nmz_net_free(net);
    net = model("2x4x4 res( 3:conv:k=3:tanh 2:conv:k=3 ) 2:out", &lines);
    if (net) check("res( ... ) 2:out, l1", net, 2, 0, 1, 58);
    nmz_net_free(net);
}

static void test_grammar_errors(void) {
    static const struct {
        const char *args, *msg;
    } cases[] = {
        {"1x4x4 1:pool 2", "pool needs its window size, e.g. 8:pool:k=2"},
        {"1x8x8 1:pool:k=3:foo 3", "pool takes k=K|KxL, stride=S|SxT, and max or avg"},
        {"1x8x8 1:pool:k=2:stride=0x1 3", "stride must be a positive integer, or SxT"},
        {"1x8x8 4:pool:k=2 3", "4:pool: the layer keeps the channels it receives, 1 (from the input 1x8x8); write 1:pool"},
        {"1x8x8 4:conv:k=3 4:pool:k=2 2:bn 3", "2:bn: the layer keeps the channels it receives, 4 (from 4:conv); write 4:bn"},
        {"1x8x8 4:conv 3", "conv needs its kernel size, e.g. 8:conv:k=3"},
        {"1x8x8 4:conv:k=0 3", "k needs the kernel size"},
        {"1x8x8 4:conv:k=3:frob 3", "conv takes k=K|KxL, stride=S, pad=P|same"},
        {"4 4:bn:momentum=2 3", "batchnorm momentum must be in (0, 1]"},
        {"4 4:bn:foo 3", "bn takes momentum=M and eps=E"},
        {"4 4:dropout 3", "dropout needs its rate, e.g. 64:dropout:rate=0.25"},
        {"4 4:dropout:rate=1 3", "dropout's rate must be in [0, 1)"},
        {"4 8:dropout:rate=0.1 3", "8:dropout: the layer keeps the width it receives, 4 (from the input 4); write 4:dropout"},
        {"4 4:frob 3", "'frob' in '4:frob' is not an activation or init of a dense layer"},
        {"4 relu 3", "'relu' is not a layer: every layer is written NUMBER:type:option=value"},
        {"16 res( 16:relu 8 ) 3", "res( ... ): f ends with a width of 8 (from the dense layer 8), but y = x + f(x) needs the 16"},
        {"1x8x8 res( 4:conv:k=3 1:conv:k=3:stride=2 ) 3", "res( ... ) turns the input 1x8x8 into 1x3x3, but y = x + f(x)"},
        {"16 res( 16 3", "res( ... ) is not closed"},
        {"16 res( 16 ) ) 3", "')' is not a layer"},
        {"16 res( ) 3", "needs its layers between the parentheses"},
        {"16 res() 3", "needs its layers between the parentheses"},
        {"16 res( 17:frob ) 3", "'frob' in '17:frob' is not an activation"},
        {"16 res( 4:embed ) 3", "'embed' in '4:embed' is not an activation or init"},
        {"64x4 256:proj 256:head_dim=48 256:last 1", "'256:head_dim=48': head_dim=48 does not divide the width 256"},
        {"64x4 256:proj res( 256:head_dim=48 ) 256:last 1", "'256:head_dim=48': head_dim=48 does not divide"},
        {"64x4 256:proj 256:heads=3 256:last 1", "3 heads do not split the width 256 evenly"},
        /* older forms: the whole command in the current form */
        {"1x28x28 conv:8:3:relu pool:2 flatten dropout:0.25 dense:10:softmax",
         "\n       new 1x28x28 8:conv:k=3:pad=0:relu 8:pool:k=2 8:dropout:rate=0.25 10:softmax\n"},
        {"3x32x32 conv:8:3x5:stride=2 avgpool:2x1:stride=1 maxpool:2 bn batchnorm:epsilon=1e-4 10",
         "new 3x32x32 8:conv:k=3x5:stride=2 8:pool:k=2x1:avg:stride=1 8:pool:k=2 8:bn 8:bn:eps=1e-4 10\n"},
        {"16 res(16:relu,res(16),16) 3", "new 16 res( 16:relu res( 16 ) 16 ) 3\n"},
        {"16 16:res(16:relu,8) 3", "new 16 res( 16:relu 8 ) 3\n"},
        {"1x8x8 1:res(4:conv:k=3,1:conv:k=3) 3", "new 1x8x8 res( 4:conv:k=3 1:conv:k=3 ) 3\n"},
        {"16 res(lstm:16) 3", "'res(lstm:16)' is an older form of a sequence layer"},
        {"16 last 1", "'last' is an older form of a sequence layer: a time-series model takes STEPSxFEATURES"},
        {"16 proj:4 1", "'proj:4' is an older form"},
        {"4 rnn:8 3", "'rnn:8' is an older form"},
        {"4 block 2", "'block' is an older form"},
        {"64x4 proj:32 pos:learned:64 block:heads=2 last 3:linear", "\n       new 64x4 32:proj 32:heads=2 32:last 3:linear\n"},
        {"64x4 proj:8 pos:sin:64 block ln ffn tmean 1", "new 64x4 8:proj:pos=sin 8:heads=4 8:mean 1\n"},
        {"64x4 lstm:8 res(lstm:8,gru:8) dropout:0.1 last 1", "new 64x4 8:lstm res( 8:lstm 8:gru ) 8:dropout:rate=0.1 8:last 1\n"},
        {"64x4 proj:8 lstm:8 last 1", "new 64x4 8:proj 8:lstm 8:last 1\n"},
        {"64x4 8:lstm res( 8:lstm 8:gru ) 8:last 1", "both carry state"},
        {"64x4 4:last:x 1", "last and mean take no options"},
        {"64x4 4:embed 4:lstm 4:last 1", "'4:embed' is not a layer of a time-series model"},
        {"64x4 4:lstm 4:last frob", "'frob' is not a layer"},
        {"64x4 32 32:last 1", "Transformer blocks need N:proj first"},
        {"64x4 8:lstm 8:proj 8:last 1", "N:proj is the first layer"},
        {"64x4 8:proj:pos=sin 8:lstm 8:last 1", "positions are for Transformer blocks"},
        {"64x4 8:proj:pos=far 8 8:last 1", "pos=learned (a learned vector per step"},
        {"64x4 8:proj:pos=sinusoidal 8 8:last 1", "pos=learned (a learned vector per step"},
        {"64x4 8:lstm 1", "turns its steps into one vector before the dense head"},
        {"64x4 8:lstm 16:last 1", "16:last: the layer keeps the width it receives, 8 (from 8:lstm); write 8:last"},
        {"64x4 16:proj 8 8:last 1", "8 (a Transformer block): the layer keeps the width it receives, 16 (from 16:proj); write 16"},
        {"64x4 8:proj 8:heads=3 8:last 1", "3 heads do not split the width 8"},
        {"64x4 8:proj 8:frob 8:last 1", "'frob' in '8:frob' is not an option of a Transformer block"},
        {"64x4 8:lstm 8:last 8:lstm 1", "'8:lstm' after the pooling"},
        {"64x4 8:lstm 8:last 2:conv:k=3 1", "the head of a time-series model is dense layers"},
        {"64x4 8:lstm 8:last 4 8:dropout:rate=0.1 1", "8:dropout: the layer keeps the width it receives, 4 (from the dense layer 4)"},
        {"64x4 8:proj 8 res( 4:lstm 8 ) 8:last 1", "8 (a Transformer block): the layer keeps the width it receives, 4 (from 4:lstm)"},
        {"1x64x4 8:lstm 8:last 1", "takes its input as STEPSxFEATURES"},
        {"3x32x30 64:patch:k=16 64 10", "'64:patch:k=16': the image is 32x30, not a multiple of k=16"},
        {"1x28x28 64:patch 64 10", "patch needs k=K, the side of its squares"},
        {"1x28x28 64:patch:k=7:frob 64 10", "'64:patch:k=7:frob': patch takes k=K, pos=, an activation"},
        {"1x28x28 64:patch:k=7:pos=sin 64:lstm 10", "'64:patch:k=7:pos=sin': positions are for Transformer blocks"},
        {"1x28x28 64:patch:k=7 32 10", "32 (a Transformer block): the layer keeps the width it receives, 64 (from 64:patch)"},
        {"64 8:patch:k=2 10", "N:patch cuts an image: an input like 1x28x28"},
        {"1x28x28 8:conv:k=3 64:patch:k=7 64 10", "N:patch is the first layer of an image model"},
        {"1x28x28 64:patch:k=7", "an output layer follows the patches"},
        {"1x28x28 64:patch:k=7 64 64 10:conv:k=3", "the head of a time-series model is dense layers"},
        {"1x28x28 64:patch:k=7 64:attn=sideways 10", "attn is causal, full or prefix (e.g. 64:attn=full), in '64:attn=sideways'"},
        {"1x28x28 64:patch:k=7 64:attn 10", "'attn' in '64:attn' is not an option of a Transformer block"},
        /* an image output, C:out */
        {"1x8x8 4:conv:k=3 2:out", "'2:out': the image reaching it has 4 channels (from 4:conv); write 4:out"},
        {"8 4 2:out", "'2:out': an image output follows image layers"},
        {"1x8x8 4:conv:k=3 4 2:out", "an image output follows image layers"},
        {"1x8x8 4:conv:k=3 4:out --loss huber", "--loss: an image output trains with l1 or mse"},
        {"1x8x8 4:conv:k=3 4:out --normalize zscore", "--normalize: an image output's model reads and writes pixels"},
        {"8 4 2 --loss l1", "--loss l1 is for an image output"},
    };
    size_t i;
    int lines;
    for (i = 0; i < sizeof cases / sizeof cases[0]; i++) {
        nmz_net *net = model(cases[i].args, &lines);
        CHECK_MSG(net == NULL && strstr(nmz_last_error(), cases[i].msg) != NULL, "new %s: got '%s'", cases[i].args,
                  net ? "(a net)" : nmz_last_error());
        nmz_net_free(net);
    }
}

/* the attention modes in an image model: the patch layer's squares are the prefix (all of the sequence), so a prefix
 * block sees as a full one does; --explain says what each block's attention sees; the trace's "prefix" is the
 * positions that saw one another */
static void keep_lines(const char *line, void *user) {
    char *all = user;
    size_t n = strlen(all);
    snprintf(all + n, 8192 - n, "%s\n", line);
}

static void attn_prefix_of(const nmz_trace_event *ev, void *user) {
    int i, *got = user;
    if (strcmp(ev->layer_type, "attention")) return;
    for (i = 0; i < ev->n_scalars; i++)
        if (!strcmp(ev->scalars[i].name, "prefix")) got[got[0] + 1] = (int)ev->scalars[i].value, got[0]++;
}

static void test_patches_attention_modes(void) {
    static char all[8192];
    char *argv[16], buf[160];
    int argc = 0, got[8] = {0}, i;
    int64_t xs[4] = {1, 1, 4, 4};
    nmz_model_env env;
    nmz_net *net = NULL;
    nmz_tensor x = NMZ_TENSOR_EMPTY;
    char *p;
    snprintf(buf, sizeof buf, "1x4x4 8:patch:k=2 8:attn=full 8:attn=prefix 8 2:softmax --seed 3 --normalize none");
    for (p = strtok(buf, " "); p && argc < 16; p = strtok(NULL, " ")) argv[argc++] = p;
    memset(&env, 0, sizeof env);
    all[0] = '\0';
    env.print = keep_lines;
    env.user = all;
    CHECK_OK(nmz_model_new(argc, argv, &env, &net));
    if (!net) return;
    { /* the three blocks' attention lines: full and prefix as written, causal by default */
        const char *want[3][2] = {{"full ", "[yours]"}, {"prefix ", "[yours]"}, {"causal ", "[default]"}};
        const char *at = all;
        int k;
        for (k = 0; k < 3; k++) {
            const char *eol;
            at = strstr(at, "    attention ");
            CHECK_MSG(at != NULL, "attention line %d missing:\n%s", k + 1, all);
            if (!at) break;
            eol = strchr(at, '\n');
            CHECK_MSG(strstr(at, want[k][0]) && strstr(at, want[k][0]) < eol && strstr(at, want[k][1]) < eol,
                      "attention line %d: %.*s", k + 1, (int)(eol - at), at);
            at = eol;
        }
        CHECK(strstr(all, "the 4 squares (the prefix) see one another") != NULL);
    }
    CHECK(net->prefix == 4);
    for (i = 0; i < nmz_net_layer_count(net); i++) {
        char d[160];
        nmz_layer_describe(nmz_net_layer(net, i), d, sizeof d);
        if (strstr(d, "block")) test_note("%s", d);
    }
    CHECK_OK(nmz_tensor_init(&x, 4, xs));
    for (i = 0; i < 16; i++) x.data[i] = (float)(i % 5) / 5.0f;
    nmz_net_set_trace(net, attn_prefix_of, got);
    CHECK_OK(nmz_net_forward(net, &x, NULL));
    nmz_net_set_trace(net, NULL, NULL);
    CHECK_MSG(got[0] == 3 && got[1] == 4 && got[2] == 4 && got[3] == 0, "%d events: prefix %d %d %d", got[0], got[1],
              got[2], got[3]);
    nmz_tensor_free(&x);
    nmz_net_free(net);
}

const test_case ts_layer_tests[] = {
    {"tslayers/pool2d_by_hand", test_pool2d_by_hand},
    {"tslayers/gradcheck_pool2d", test_gradcheck_pool2d},
    {"tslayers/pool2d_errors_and_file", test_pool2d_errors_and_file},
    {"tslayers/batchnorm_by_hand", test_batchnorm_by_hand},
    {"tslayers/gradcheck_batchnorm", test_gradcheck_batchnorm},
    {"tslayers/batchnorm_file_gradcheck_state", test_batchnorm_file_and_gradcheck_state},
    {"tslayers/res_by_hand_and_errors", test_res_by_hand_and_errors},
    {"tslayers/gradcheck_res", test_gradcheck_res},
    {"tslayers/res_trace_and_file", test_res_trace_and_file},
    {"tslayers/last_and_tmean_by_hand", test_last_and_tmean_by_hand},
    {"tslayers/gradcheck_numeric_sequences", test_gradcheck_numeric_sequences},
    {"tslayers/forecaster_trains", test_forecaster_trains},
    {"tslayers/patches_by_hand", test_patches_by_hand},
    {"tslayers/gradcheck_patches", test_gradcheck_patches},
    {"tslayers/patches_errors_and_file", test_patches_errors_and_file},
    {"tslayers/patches_attention_modes", test_patches_attention_modes},
    {"tslayers/grammar", test_grammar},
    {"tslayers/grammar_errors", test_grammar_errors},
    {"tslayers/image_models", test_image_models},
    {NULL, NULL}};
