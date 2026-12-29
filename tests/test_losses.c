/* test_losses.c — the losses for forecasting:
 * Huber, the Gaussian NLL and per-output heads. Values against numbers
 * computed by hand, gradient checks for every kind and a mixed model,
 * training that lowers the loss, save/load round trips, predictions with
 * their links, per-head metrics, and the errors. */
#include "test.h"
#include "neuromz_layer.h"

#include <stdlib.h>
#include <string.h>

#define MIXED "mse:0-3,bce:4:w=0.5,ce:5-7,huber:8:delta=0.3,gauss:9-10"

/* input n -> dense n with W = I, b = 0: the outputs are the inputs, so a
 * loss can be fed exact numbers */
static nmz_net *identity_net(int64_t n, const char *spec) {
    nmz_net *net = NULL;
    nmz_tensor *W, *b;
    int64_t i;
    CHECK_OK(nmz_net_create(&net, 1, &n, 1));
    CHECK_OK(nmz_net_add(net, nmz_layer_dense(n, NMZ_INIT_XAVIER)));
    CHECK_OK(nmz_net_set_loss_spec(net, spec));
    CHECK_OK(nmz_net_build(net));
    W = nmz_layer_param_value(nmz_net_layer(net, 0), 0);
    b = nmz_layer_param_value(nmz_net_layer(net, 0), 1);
    for (i = 0; i < W->size; i++) W->data[i] = i % (n + 1) == 0 ? 1.0f : 0.0f;
    nmz_tensor_zero(b);
    return net;
}

static void tensor2(nmz_tensor *t, int rows, int cols, const float *v) {
    int64_t shape[2];
    shape[0] = rows;
    shape[1] = cols;
    CHECK_OK(nmz_tensor_init(t, 2, shape));
    memcpy(t->data, v, (size_t)rows * cols * sizeof(float));
}

/* the loss and ∂L/∂y of outputs y (rows × n) against targets t (rows × tc) */
static double loss_and_grad(nmz_net *net, int rows, int n, int tc, const float *y, const float *t, float *g) {
    nmz_tensor x = NMZ_TENSOR_EMPTY, tt = NMZ_TENSOR_EMPTY;
    const nmz_tensor *out, *dy;
    double L = NAN, L2 = NAN;
    tensor2(&x, rows, n, y);
    tensor2(&tt, rows, tc, t);
    CHECK_OK(nmz_net_forward(net, &x, &out));
    CHECK_OK(nmz_net_compute_loss(net, &tt, &L2));
    CHECK_OK(nmz_net_backward(net, &tt, &L));
    CHECK(L == L2);
    dy = nmz_net_activation_grad(net, 0);
    if (g && dy) memcpy(g, dy->data, (size_t)rows * n * sizeof(float));
    nmz_tensor_free(&x);
    nmz_tensor_free(&tt);
    return L;
}

static void test_values_by_hand(void) {
    float g[8];
    double L;
    nmz_net *net;
    { /* huber δ = 1: h(0.5) = 0.125, h(3) = 2.5, h(-2) = 1.5, h(0.2) = 0.02 */
        const float y[4] = {0.5f, 3.0f, -2.0f, 0.2f}, t[4] = {0, 0, 0, 0};
        net = identity_net(2, "huber");
        L = loss_and_grad(net, 2, 2, 2, y, t, g);
        CHECK_NEAR(L, (2.625 + 1.52) / 2, 1e-7);
        CHECK_NEAR(g[0], 0.25, 1e-7); /* clamp(e, -1, 1) / rows */
        CHECK_NEAR(g[1], 0.5, 1e-7);
        CHECK_NEAR(g[2], -0.5, 1e-7);
        CHECK_NEAR(g[3], 0.1, 1e-7);
        nmz_net_free(net);
        net = identity_net(2, "huber:delta=2"); /* h(3) = 2·(3 − 1) = 4, h(-2) = 2 */
        L = loss_and_grad(net, 2, 2, 2, y, t, g);
        CHECK_NEAR(L, (0.125 + 4 + 2 + 0.02) / 2, 1e-7);
        CHECK_NEAR(g[1], 1.0, 1e-7);
        nmz_net_free(net);
    }
    { /* l1: a row's mean |e|, the rows' mean; its gradient sign(e) / outputs / rows (0 at e = 0) */
        const float y[4] = {0.5f, -0.25f, 0.125f, 0.5f}, t[4] = {0, 0, 0.5f, 0.5f};
        net = identity_net(2, "l1");
        CHECK(nmz_net_loss_kind(net) == NMZ_LOSS_L1 && nmz_net_target_size(net) == 2);
        L = loss_and_grad(net, 2, 2, 2, y, t, g);
        CHECK_NEAR(L, ((0.5 + 0.25) / 2 + 0.375 / 2) / 2, 1e-7);
        CHECK_NEAR(g[0], 0.25, 1e-7);
        CHECK_NEAR(g[1], -0.25, 1e-7);
        CHECK_NEAR(g[2], -0.25, 1e-7);
        CHECK_NEAR(g[3], 0.0, 1e-7);
        nmz_net_free(net);
    }
    { /* gauss, K = 1: (μ, s) = (1, 0), t = 2 → ½(0 + 1) ; (0, ln 4), t = 3 → ½(ln 4 + 9/4) */
        const float y[4] = {1.0f, 0.0f, 0.0f, (float)log(4.0)}, t[2] = {2.0f, 3.0f};
        double s2 = (double)(float)log(4.0);
        net = identity_net(2, "gauss");
        CHECK(nmz_net_target_size(net) == 1);
        L = loss_and_grad(net, 2, 2, 1, y, t, g);
        CHECK_NEAR(L, (0.5 + 0.5 * (s2 + 9.0 * exp(-s2))) / 2, 1e-6);
        CHECK_NEAR(g[0], -0.5, 1e-7);                        /* (μ − t)e^-s / rows */
        CHECK_NEAR(g[1], 0.0, 1e-7);                         /* ½(1 − e²e^-s) / rows */
        CHECK_NEAR(g[2], -3.0 * exp(-s2) / 2, 1e-6);
        CHECK_NEAR(g[3], 0.5 * (1.0 - 9.0 * exp(-s2)) / 2, 1e-6);
        nmz_net_free(net);
    }
    { /* gauss clamps s: 40 → 15, -40 → -15 (value and gradient at the clamp) */
        const float y[4] = {0.0f, 40.0f, 0.0f, -40.0f}, t[2] = {1.0f, 0.001f};
        net = identity_net(2, "gaussian_nll");
        L = loss_and_grad(net, 2, 2, 1, y, t, g);
        CHECK_NEAR(L, (0.5 * (15 + exp(-15.0)) + 0.5 * (-15 + 1e-6 * exp(15.0))) / 2, 1e-5);
        CHECK(g[1] > 0 && g[3] < 0); /* still pulled back into the range (straight through) */
        CHECK(isfinite(L));
        nmz_net_free(net);
    }
    { /* bce: z = 0, t = 1 → log 2; z = 2, t = 0 → 2 + log(1 + e^-2); z = -3, t = 0 → log(1 + e^-3);
       * z = 80, t = 1 → ~0 (stable) */
        const float y[4] = {0.0f, 2.0f, -3.0f, 80.0f}, t[4] = {1, 0, 0, 1};
        net = identity_net(1, "bce");
        L = loss_and_grad(net, 4, 1, 1, y, t, g);
        CHECK_NEAR(L, (log(2.0) + 2 + log1p(exp(-2.0)) + log1p(exp(-3.0)) + log1p(exp(-80.0))) / 4, 1e-7);
        CHECK_NEAR(g[0], -0.5 / 4, 1e-7);
        CHECK_NEAR(g[1], (1 / (1 + exp(-2.0))) / 4, 1e-7);
        CHECK(fabs(g[3]) < 1e-9);
        nmz_net_free(net);
    }
    { /* ce head over 3 logits (1, 2, 3), class 3: lse = 3 + log(e^-2 + e^-1 + 1) */
        const float y[3] = {1, 2, 3}, t[3] = {0, 0, 1};
        double lse = 3 + log(exp(-2.0) + exp(-1.0) + 1), p0 = exp(1 - lse);
        net = identity_net(3, "ce:0-2");
        L = loss_and_grad(net, 1, 3, 3, y, t, g);
        CHECK_NEAR(L, lse - 3, 1e-7);
        CHECK_NEAR(g[0], p0, 1e-7);
        CHECK_NEAR(g[2], exp(3 - lse) - 1, 1e-7);
        nmz_net_free(net);
    }
    { /* weighted heads: L = L_mse + 0.5·L_bce; y = (1, 0), t = (3, 1): ½·4 + 0.5·log 2 */
        const float y[2] = {1, 0}, t[2] = {3, 1};
        net = identity_net(2, "mse:0,bce:1:w=0.5");
        L = loss_and_grad(net, 1, 2, 2, y, t, g);
        CHECK_NEAR(L, 2 + 0.5 * log(2.0), 1e-7);
        CHECK_NEAR(g[0], -2, 1e-7);
        CHECK_NEAR(g[1], 0.5 * -0.5, 1e-7);
        nmz_net_free(net);
    }
}

/* random inputs and targets of the right kind for each head */
static void fill_targets(nmz_net *net, nmz_tensor *t, nmz_rng *r) {
    int h, n = nmz_net_loss_head_count(net);
    int64_t k, tc = t->shape[t->rank - 1], rows = nmz_tensor_rows(t), i;
    for (i = 0; i < rows; i++) {
        float *tr = t->data + i * tc;
        for (h = 0; h < n; h++) {
            nmz_loss_head hd;
            nmz_net_loss_head(net, h, &hd);
            for (k = 0; k < hd.target_count; k++) {
                float *v = tr + hd.target_first + k;
                if (hd.kind == NMZ_HEAD_BCE)
                    *v = (float)nmz_rng_below(r, 2);
                else if (hd.kind == NMZ_HEAD_CE)
                    *v = 0.0f;
                else
                    *v = (float)(2.0 * nmz_rng_uniform(r) - 1.0);
            }
            if (hd.kind == NMZ_HEAD_CE)
                tr[hd.target_first + (int64_t)nmz_rng_below(r, (uint32_t)hd.target_count)] = 1.0f;
        }
    }
}

static size_t gradcheck_spec(const char *spec, int n_out) {
    nmz_net *net = NULL;
    nmz_tensor x = NMZ_TENSOR_EMPTY, t = NMZ_TENSOR_EMPTY;
    nmz_gradcheck_result res;
    nmz_rng r;
    int64_t in = 3, xs[2] = {5, 3}, ts[2];
    int64_t i;
    memset(&res, 0, sizeof res);
    nmz_rng_seed(&r, 17, 5);
    CHECK_OK(nmz_net_create(&net, 1, &in, 23));
    CHECK_OK(nmz_net_add_dense(net, 6, NMZ_ACT_TANH, NMZ_INIT_AUTO));
    CHECK_OK(nmz_net_add_dense(net, n_out, NMZ_ACT_LINEAR, NMZ_INIT_AUTO));
    CHECK_OK(nmz_net_set_loss_spec(net, spec));
    CHECK_OK(nmz_net_build(net));
    for (i = 0; i < nmz_layer_param_value(nmz_net_layer(net, 0), 1)->size; i++)
        nmz_layer_param_value(nmz_net_layer(net, 0), 1)->data[i] = (float)(nmz_rng_uniform(&r) - 0.5);
    CHECK_OK(nmz_tensor_init(&x, 2, xs));
    for (i = 0; i < x.size; i++) x.data[i] = (float)(3.0 * nmz_rng_uniform(&r) - 1.5);
    ts[0] = 5;
    ts[1] = nmz_net_target_size(net);
    CHECK_OK(nmz_tensor_init(&t, 2, ts));
    fill_targets(net, &t, &r);
    CHECK_OK(nmz_net_gradcheck(net, &x, &t, 1e-3, 0, 0, &res));
    CHECK_MSG(res.failures == 0 && res.checked > 0, "%s: %zu/%zu mismatches; worst layer %d %s[%zu]: %.6g vs %.6g", spec,
              res.failures, res.checked, res.worst_layer, res.worst_param, res.worst_index, res.worst_analytic,
              res.worst_numeric);
    test_note("%-58s %4zu grads, max |err| %.2e", spec, res.checked, res.max_abs_err);
    nmz_tensor_free(&x);
    nmz_tensor_free(&t);
    nmz_net_free(net);
    return res.failures;
}

static void test_gradcheck_each_loss(void) {
    gradcheck_spec("huber", 2);
    gradcheck_spec("l1", 3);
    gradcheck_spec("huber:delta=0.3", 3);
    gradcheck_spec("gauss", 4);
    gradcheck_spec("bce", 2);
    gradcheck_spec("ce:0-3", 4);
    gradcheck_spec("mse:0-1", 2);
    gradcheck_spec("gauss:0-1,gauss:2-5:w=3", 6);
}

static void test_gradcheck_mixed_heads(void) { gradcheck_spec(MIXED, 11); }

/* huber with a δ no error reaches is MSE, and an mse head over every output
 * is MSE: training is bit-identical (the same sums in the same order) */
static void test_huber_large_delta_is_mse(void) {
    static const float xs[8] = {0, 0, 0, 1, 1, 0, 1, 1}, ys[8] = {0, 1, 1, 0, 1, 0, 0, 1};
    const char *specs[3] = {"mse", "huber:delta=1e30", "mse:0-1"};
    nmz_dataset *ds = NULL;
    nmz_net *nets[3];
    nmz_train_opts o = nmz_train_defaults();
    int k;
    int64_t in = 2;
    size_t i;
    CHECK_OK(nmz_dataset_create(&ds, 4, 2, 2, xs, ys));
    o.max_epochs = 30;
    o.batch_size = 2;
    o.learning_rate = 0.3f;
    o.target_loss = 0;
    for (k = 0; k < 3; k++) {
        nets[k] = NULL;
        CHECK_OK(nmz_net_create(&nets[k], 1, &in, 5));
        CHECK_OK(nmz_net_add_dense(nets[k], 4, NMZ_ACT_TANH, NMZ_INIT_AUTO));
        CHECK_OK(nmz_net_add_dense(nets[k], 2, NMZ_ACT_LINEAR, NMZ_INIT_AUTO));
        CHECK_OK(nmz_net_set_loss_spec(nets[k], specs[k]));
        CHECK_OK(nmz_net_train(nets[k], ds, &o, NULL));
    }
    for (k = 1; k < 3; k++) {
        int same = 1, l;
        for (l = 0; l < nmz_net_layer_count(nets[0]); l++) {
            nmz_layer *a = nmz_net_layer(nets[0], l), *b = nmz_net_layer(nets[k], l);
            for (i = 0; (int)i < nmz_layer_param_count(a); i++)
                same &= !memcmp(nmz_layer_param_value(a, (int)i)->data, nmz_layer_param_value(b, (int)i)->data,
                                nmz_layer_param_value(a, (int)i)->size * sizeof(float));
        }
        CHECK_MSG(same, "%s trains differently from mse", specs[k]);
    }
    for (k = 0; k < 3; k++) nmz_net_free(nets[k]);
    nmz_dataset_free(ds);
}

typedef struct first_last {
    double first, last;
    int epochs;
} first_last;

static int on_epoch(const nmz_epoch_info *e, void *user) {
    first_last *fl = (first_last *)user;
    if (e->epoch == 1) fl->first = e->loss;
    fl->last = e->loss;
    fl->epochs = e->epoch;
    return 0;
}

/* a small regression set: t = 2·x0 − x1 (+ outliers), noise σ = 0.05 + 0.5·x0
 * for gauss, a yes/no (x0 > x1) and a class (which third x0 falls in) */
static nmz_dataset *forecast_data(int n, int kind) {
    nmz_dataset *ds = NULL;
    nmz_rng r;
    int i, tc = kind == 0 ? 1 : kind == 1 ? 1 : 6;
    float *x = malloc(sizeof(float) * (size_t)n * 2), *y = malloc(sizeof(float) * (size_t)n * tc);
    nmz_rng_seed(&r, 99, 1);
    for (i = 0; i < n && x && y; i++) {
        double x0 = nmz_rng_uniform(&r), x1 = nmz_rng_uniform(&r), noise = nmz_rng_normal(&r);
        float *yr = y + (size_t)i * tc;
        x[2 * i] = (float)x0;
        x[2 * i + 1] = (float)x1;
        if (kind == 0) { /* huber: 5% wild outliers */
            yr[0] = (float)(2 * x0 - x1 + 0.05 * noise + (i % 20 == 0 ? 25.0 : 0.0));
        } else if (kind == 1) { /* gauss: heteroscedastic */
            yr[0] = (float)(2 * x0 - x1 + (0.05 + 0.5 * x0) * noise);
        } else { /* mixed: mse, bce, ce (3), gauss (1 target) */
            int c = x0 < 1.0 / 3 ? 0 : x0 < 2.0 / 3 ? 1 : 2;
            yr[0] = (float)(x0 + x1);
            yr[1] = x0 > x1 ? 1.0f : 0.0f;
            yr[2] = c == 0;
            yr[3] = c == 1;
            yr[4] = c == 2;
            yr[5] = (float)(2 * x0 - x1 + (0.05 + 0.5 * x0) * noise);
        }
    }
    if (x && y) CHECK_OK(nmz_dataset_create(&ds, n, 2, tc, x, y));
    free(x);
    free(y);
    return ds;
}

static nmz_net *forecast_net(const char *spec, int n_out) {
    nmz_net *net = NULL;
    int64_t in = 2;
    CHECK_OK(nmz_net_create(&net, 1, &in, 3));
    CHECK_OK(nmz_net_add_dense(net, 16, NMZ_ACT_TANH, NMZ_INIT_AUTO));
    CHECK_OK(nmz_net_add_dense(net, n_out, NMZ_ACT_LINEAR, NMZ_INIT_AUTO));
    CHECK_OK(nmz_net_set_loss_spec(net, spec));
    CHECK_OK(nmz_net_build(net));
    return net;
}

static void train_net(nmz_net *net, const nmz_dataset *ds, int epochs, first_last *fl, nmz_train_result *res) {
    nmz_train_opts o = nmz_train_defaults();
    o.optimizer = NMZ_OPT_ADAM;
    o.learning_rate = 0.01f;
    o.batch_size = 16;
    o.max_epochs = epochs;
    o.target_loss = 0;
    o.on_epoch = on_epoch;
    o.user = fl;
    memset(fl, 0, sizeof *fl);
    CHECK_OK(nmz_net_train(net, ds, &o, res));
}

static void test_training_lowers_the_loss(void) {
    first_last fl;
    nmz_train_result res;
    nmz_dataset *ds;
    nmz_net *net;
    float in[2], out[4];
    double hl[5], ha[5], L, acc;
    /* huber */
    ds = forecast_data(200, 0);
    net = forecast_net("huber", 1);
    train_net(net, ds, 60, &fl, &res);
    /* the outliers (5% at +25) keep about 0.05·24 of linear loss: the rest is fitted */
    CHECK_MSG(fl.last < fl.first - 0.2 && fl.last < 1.3, "huber: %g -> %g", fl.first, fl.last);
    CHECK(isnan(res.accuracy));
    in[0] = 0.5f; /* the outliers barely move the fit: 2·0.5 − 0.25 = 0.75 */
    in[1] = 0.25f;
    CHECK_OK(nmz_net_predict(net, in, out));
    CHECK_MSG(fabs(out[0] - 0.75) < 0.2, "huber fit at (0.5, 0.25): %g", out[0]);
    nmz_net_free(net);
    nmz_dataset_free(ds);
    /* gauss: the mean and a σ that grows with x0 */
    ds = forecast_data(400, 1);
    net = forecast_net("gauss", 2);
    CHECK(nmz_net_target_size(net) == 1);
    train_net(net, ds, 600, &fl, &res);
    CHECK_MSG(fl.last < fl.first - 0.5, "gauss: %g -> %g", fl.first, fl.last);
    CHECK(isnan(res.accuracy));
    {
        float lo[2], hi[2];
        in[0] = 0.1f;
        in[1] = 0.5f;
        CHECK_OK(nmz_net_predict(net, in, lo));
        in[0] = 0.9f;
        CHECK_OK(nmz_net_predict(net, in, hi));
        CHECK_MSG(hi[1] > 1.5 * lo[1], "sigma at x0 = 0.1: %g, at 0.9: %g", lo[1], hi[1]);
        CHECK_MSG(fabs(lo[0] - (0.2 - 0.5)) < 0.25 && fabs(hi[0] - (1.8 - 0.5)) < 0.4, "means %g %g", lo[0], hi[0]);
        test_note("gauss: loss %.3f -> %.3f; sigma %.3f (x0 = 0.1, true 0.10), %.3f (x0 = 0.9, true 0.50)", fl.first,
                  fl.last, lo[1], hi[1]);
    }
    nmz_net_free(net);
    nmz_dataset_free(ds);
    /* mixed heads: regression beside a calibrated yes/no and three classes */
    ds = forecast_data(300, 2);
    net = forecast_net("mse:0,bce:1:w=0.5,ce:2-4,gauss:5-6", 7);
    CHECK(nmz_net_target_size(net) == 6);
    train_net(net, ds, 150, &fl, &res);
    CHECK_MSG(fl.last < 0.5 * fl.first, "heads: %g -> %g", fl.first, fl.last);
    CHECK_OK(nmz_net_evaluate_heads(net, ds, &L, &acc, hl, ha));
    CHECK_NEAR(L, hl[0] + 0.5 * hl[1] + hl[2] + hl[3], 1e-9);
    CHECK_NEAR(L, res.loss, 1e-12);
    CHECK(isnan(ha[0]) && isnan(ha[3]) && ha[1] > 0.85 && ha[2] > 0.85);
    CHECK_NEAR(acc, (ha[1] + ha[2]) / 2, 1e-12);
    CHECK_NEAR(acc, res.accuracy, 1e-12);
    test_note("heads: loss %.3f -> %.3f; mse %.4f, bce %.3f (%.1f%%), ce %.3f (%.1f%%), gauss %.3f", fl.first, fl.last,
              hl[0], hl[1], 100 * ha[1], hl[2], 100 * ha[2], hl[3]);
    nmz_net_free(net);
    nmz_dataset_free(ds);
}

static void test_predict_links(void) {
    nmz_net *net = identity_net(11, MIXED);
    float x[11] = {1, 2, 3, 4, 0.5f, 1, 2, 3, 7, 5, (float)log(9.0)}, y[11], raw[11], batch[22];
    double lse = 3 + log(exp(-2.0) + exp(-1.0) + 1);
    int k;
    CHECK(nmz_net_target_size(net) == 10 && nmz_net_output_size(net) == 11);
    CHECK_OK(nmz_net_predict_raw(net, x, raw));
    CHECK_OK(nmz_net_predict(net, x, y));
    for (k = 0; k < 11; k++) CHECK_NEAR(raw[k], x[k], 1e-6);
    for (k = 0; k < 4; k++) CHECK_NEAR(y[k], x[k], 1e-6);  /* mse: the value */
    CHECK_NEAR(y[4], 1 / (1 + exp(-0.5)), 1e-6);            /* bce: the probability */
    CHECK_NEAR(y[5], exp(1 - lse), 1e-6);                   /* ce: softmax over 5-7 */
    CHECK_NEAR(y[5] + y[6] + y[7], 1, 1e-6);
    CHECK_NEAR(y[8], 7, 1e-6);                              /* huber: the value */
    CHECK_NEAR(y[9], 5, 1e-6);                              /* gauss: the mean ... */
    CHECK_NEAR(y[10], 3, 1e-5);                             /* ... and σ = e^(s/2) */
    memcpy(batch, raw, sizeof raw);
    memcpy(batch + 11, raw, sizeof raw);
    CHECK_OK(nmz_net_output_links(net, 2, batch, batch)); /* in place, two rows */
    CHECK(!memcmp(batch, y, sizeof y) && !memcmp(batch + 11, y, sizeof y));
    nmz_net_free(net);
    { /* mse and cross_entropy: predict is what it always was */
        nmz_net *q = NULL;
        int64_t in = 2;
        float a[3], b[3], xi[2] = {0.3f, -0.2f};
        CHECK_OK(nmz_net_create(&q, 1, &in, 4));
        CHECK_OK(nmz_net_add_dense(q, 3, NMZ_ACT_SOFTMAX, NMZ_INIT_AUTO));
        CHECK_OK(nmz_net_set_loss(q, NMZ_LOSS_CROSS_ENTROPY));
        CHECK_OK(nmz_net_predict(q, xi, a));
        CHECK_OK(nmz_net_predict_raw(q, xi, b));
        CHECK(!memcmp(a, b, sizeof a));
        CHECK(nmz_net_target_size(q) == 3 && nmz_net_loss_head_count(q) == 0);
        nmz_net_free(q);
    }
}

static void test_heads_metrics_by_hand(void) {
    /* identity net, mse:0, bce:1, ce:2-3; two rows */
    static const float x[8] = {1, 2, 1, 0, /* bce z = 2 → yes; ce argmax 0 */
                               0, -1, 0, 3}; /* bce z = -1 → no; ce argmax 1 */
    static const float t[8] = {0, 1, 1, 0,   /* right, right */
                               2, 1, 1, 0};  /* bce wrong, ce wrong */
    nmz_net *net = identity_net(4, "mse:0,bce:1,ce:2-3");
    nmz_dataset *ds = NULL;
    double L, acc, hl[3], ha[3];
    CHECK_OK(nmz_dataset_create(&ds, 2, 4, 4, x, t));
    CHECK_OK(nmz_net_evaluate_heads(net, ds, &L, &acc, hl, ha));
    CHECK_NEAR(hl[0], (0.5 + 2) / 2, 1e-9);
    CHECK_NEAR(hl[1], ((2 - 2 + log1p(exp(-2.0))) + (1 + log1p(exp(-1.0)))) / 2, 1e-7);
    CHECK_NEAR(hl[2], (log1p(exp(-1.0)) + (3 + log1p(exp(-3.0)))) / 2, 1e-6);
    CHECK_NEAR(L, hl[0] + hl[1] + hl[2], 1e-12);
    CHECK(isnan(ha[0]) && ha[1] == 0.5 && ha[2] == 0.5 && acc == 0.5);
    nmz_dataset_free(ds);
    nmz_net_free(net);
    /* regression only: accuracy NaN, also with 0/1 targets (unlike mse) */
    net = identity_net(2, "huber");
    CHECK_OK(nmz_dataset_create(&ds, 2, 2, 2, t, t));
    CHECK_OK(nmz_net_evaluate_heads(net, ds, &L, &acc, hl, ha));
    CHECK(isnan(acc) && isnan(ha[0]) && L == 0.0);
    nmz_dataset_free(ds);
    nmz_net_free(net);
}

/* a bce head with several outputs: each output decides; the accuracy is the mean of the decisions, and
 * nmz_net_output_accuracy gives each output's */
static void test_bce_accuracy_per_output(void) {
    static const float x[6] = {2, -1, 3,   /* p >= 0.5: yes no yes */
                               -2, 1, -3}; /*            no yes no */
    static const float t[6] = {1, 0, 0,    /* right right wrong */
                               0, 0, 0};   /* right wrong right */
    nmz_net *net = identity_net(3, "bce");
    nmz_dataset *ds = NULL;
    double L, acc, hl[1], ha[1], per[3];
    CHECK_OK(nmz_dataset_create(&ds, 2, 3, 3, x, t));
    CHECK_OK(nmz_net_evaluate_heads(net, ds, &L, &acc, hl, ha));
    CHECK_MSG(fabs(acc - 4.0 / 6.0) < 1e-12 && fabs(ha[0] - 4.0 / 6.0) < 1e-12, "accuracy %g (4 of 6 decisions)", acc);
    CHECK(nmz_net_output_accuracy(net, ds, per, 3) == 3);
    CHECK_MSG(per[0] == 1.0 && per[1] == 0.5 && per[2] == 0.5, "per output %g %g %g", per[0], per[1], per[2]);
    nmz_dataset_free(ds);
    nmz_net_free(net);
}

/* AUC per output (0.75 by hand; one class: NaN; all tied: 0.5) */
static void test_bce_auc_per_output(void) {
    static const float x[12] = {0.1f, 5, 1, 0.4f, 6, 1, 0.35f, 7, 1, 0.8f, 8, 1};
    static const float t[12] = {0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 0, 1};
    nmz_net *net = identity_net(3, "bce");
    nmz_dataset *ds = NULL;
    double auc[3];
    CHECK_OK(nmz_dataset_create(&ds, 4, 3, 3, x, t));
    CHECK(nmz_net_output_auc(net, ds, auc, 3) == 3);
    CHECK_MSG(fabs(auc[0] - 0.75) < 1e-12 && isnan(auc[1]) && fabs(auc[2] - 0.5) < 1e-12, "auc %g %g %g", auc[0], auc[1],
              auc[2]);
    nmz_dataset_free(ds);
    nmz_net_free(net);
}

/* each epoch's validation accuracy per bce output: their mean is the epoch's val_accuracy */
static int g_epochs_seen, g_epoch_bad;
static int check_epoch_outputs(const nmz_epoch_info *info, void *user) {
    double m = 0.0;
    int k;
    (void)user;
    g_epochs_seen++;
    if (!info->val_output_accuracy || info->n_val_auc != 2) {
        g_epoch_bad++;
        return 0;
    }
    for (k = 0; k < 2; k++) m += info->val_output_accuracy[k] / 2.0;
    if (fabs(m - info->val_accuracy) > 1e-6) g_epoch_bad++;
    return 0;
}

static void test_bce_val_accuracy_per_output(void) {
    char *args[] = {"3", "4:relu", "2:linear", "--loss", "bce", "--seed", "2"};
    nmz_model_env env;
    nmz_net *net = NULL;
    nmz_dataset *tr = NULL, *va = NULL;
    nmz_train_opts o = nmz_train_defaults();
    float x[60 * 3], y[60 * 2];
    nmz_rng r;
    int i;
    nmz_rng_seed(&r, 4, 1);
    for (i = 0; i < 60; i++) {
        x[3 * i] = (float)nmz_rng_uniform(&r) * 2 - 1;
        x[3 * i + 1] = (float)nmz_rng_uniform(&r) * 2 - 1;
        x[3 * i + 2] = (float)nmz_rng_uniform(&r);
        y[2 * i] = x[3 * i] > 0;
        y[2 * i + 1] = x[3 * i + 1] + x[3 * i] > 0.3f;
    }
    memset(&env, 0, sizeof env);
    CHECK_OK(nmz_model_new(7, args, &env, &net));
    CHECK_OK(nmz_dataset_create(&tr, 40, 3, 2, x, y));
    CHECK_OK(nmz_dataset_create(&va, 20, 3, 2, x + 40 * 3, y + 40 * 2));
    if (!net || !tr || !va) goto out;
    o.max_epochs = 4;
    o.output_metrics = 1;
    o.on_epoch = check_epoch_outputs;
    g_epochs_seen = g_epoch_bad = 0;
    CHECK_OK(nmz_net_train_val(net, tr, va, &o, NULL));
    CHECK_MSG(g_epochs_seen > 0 && g_epoch_bad == 0, "%d of %d epochs without their mean", g_epoch_bad, g_epochs_seen);
out:
    nmz_dataset_free(tr);
    nmz_dataset_free(va);
    nmz_net_free(net);
}

/* one dead relu unit of two, a constant output, the largest pre-activation */
static void test_net_health(void) {
    static const float x[6] = {1, 2, 2, 3, 3, 1}, t[3] = {0, 1, 0};
    int64_t n_in = 2;
    nmz_net *net = NULL;
    nmz_dataset *ds = NULL;
    nmz_health h;
    nmz_tensor *W;
    CHECK_OK(nmz_net_create(&net, 1, &n_in, 1));
    CHECK_OK(nmz_net_add(net, nmz_layer_dense(2, NMZ_INIT_XAVIER)));
    CHECK_OK(nmz_net_add(net, nmz_layer_activation(NMZ_ACT_RELU, 0)));
    CHECK_OK(nmz_net_add(net, nmz_layer_dense(1, NMZ_INIT_XAVIER)));
    CHECK_OK(nmz_net_set_loss_spec(net, "mse"));
    CHECK_OK(nmz_net_build(net));
    W = nmz_layer_param_value(nmz_net_layer(net, 0), 0); /* z0 = x0, z1 = -x1 */
    W->data[0] = 1;
    W->data[1] = 0;
    W->data[2] = 0;
    W->data[3] = -1;
    nmz_tensor_zero(nmz_layer_param_value(nmz_net_layer(net, 0), 1));
    nmz_tensor_zero(nmz_layer_param_value(nmz_net_layer(net, 2), 0)); /* the output: 0 for every row */
    nmz_tensor_zero(nmz_layer_param_value(nmz_net_layer(net, 2), 1));
    CHECK_OK(nmz_dataset_create(&ds, 3, 2, 1, x, t));
    CHECK_OK(nmz_net_health(net, ds, 256, &h));
    CHECK_MSG(h.relu_units == 2 && h.dead_units == 1 && h.dead_layer == 1, "dead %" PRId64 " of %" PRId64
                                                                           " (layer %d)", h.dead_units,
              h.relu_units, h.dead_layer);
    CHECK_MSG(h.outputs == 1 && h.const_outputs == 1, "constant outputs %" PRId64
                                                      " of %" PRId64, h.const_outputs, h.outputs);
    CHECK_MSG(fabs(h.max_preact - 3.0) < 1e-6 && h.preact_layer == 0, "max pre-activation %g (layer %d)", h.max_preact,
              h.preact_layer);
    nmz_net_free(net);
    net = NULL;
    { /* relu then leaky_relu, every unit's input <= 0 for every row: the 2 relu units are dead, the 3 leaky_relu
       * units are not counted (they still pass alpha * z) */
        int k;
        CHECK_OK(nmz_net_create(&net, 1, &n_in, 1));
        CHECK_OK(nmz_net_add(net, nmz_layer_dense(2, NMZ_INIT_XAVIER)));
        CHECK_OK(nmz_net_add(net, nmz_layer_activation(NMZ_ACT_RELU, 0)));
        CHECK_OK(nmz_net_add(net, nmz_layer_dense(3, NMZ_INIT_XAVIER)));
        CHECK_OK(nmz_net_add(net, nmz_layer_activation(NMZ_ACT_LEAKY_RELU, 0.05f)));
        CHECK_OK(nmz_net_add(net, nmz_layer_dense(1, NMZ_INIT_XAVIER)));
        CHECK_OK(nmz_net_set_loss_spec(net, "mse"));
        CHECK_OK(nmz_net_build(net));
        for (k = 0; k < 4; k++) nmz_layer_param_value(nmz_net_layer(net, 0), 0)->data[k] = 0;
        for (k = 0; k < 2; k++) nmz_layer_param_value(nmz_net_layer(net, 0), 1)->data[k] = -1; /* z = -1 */
        for (k = 0; k < 6; k++) nmz_layer_param_value(nmz_net_layer(net, 2), 0)->data[k] = 0;
        for (k = 0; k < 3; k++) nmz_layer_param_value(nmz_net_layer(net, 2), 1)->data[k] = -1; /* z = -1 */
        CHECK_OK(nmz_net_health(net, ds, 256, &h));
        CHECK_MSG(h.relu_units == 2 && h.dead_units == 2 && h.dead_layer == 1, "dead %" PRId64 " of %" PRId64
                                                                               " (layer %d)", h.dead_units,
                  h.relu_units, h.dead_layer);
        nmz_net_free(net);
        net = NULL;
    }
    { /* leaky_relu only: no relu unit to count */
        CHECK_OK(nmz_net_create(&net, 1, &n_in, 1));
        CHECK_OK(nmz_net_add(net, nmz_layer_dense(2, NMZ_INIT_XAVIER)));
        CHECK_OK(nmz_net_add(net, nmz_layer_activation(NMZ_ACT_LEAKY_RELU, 0.05f)));
        CHECK_OK(nmz_net_add(net, nmz_layer_dense(1, NMZ_INIT_XAVIER)));
        CHECK_OK(nmz_net_set_loss_spec(net, "mse"));
        CHECK_OK(nmz_net_build(net));
        nmz_tensor_zero(nmz_layer_param_value(nmz_net_layer(net, 0), 0));
        nmz_layer_param_value(nmz_net_layer(net, 0), 1)->data[0] = -1;
        nmz_layer_param_value(nmz_net_layer(net, 0), 1)->data[1] = -1;
        CHECK_OK(nmz_net_health(net, ds, 256, &h));
        CHECK_MSG(h.relu_units == 0 && h.dead_units == 0 && h.dead_layer == -1, "dead %" PRId64 " of %" PRId64
                                                                                " (layer %d)", h.dead_units,
                  h.relu_units, h.dead_layer);
    }
    nmz_dataset_free(ds);
    nmz_net_free(net);
}

/* two data sets joined in order; another shape refused */
static void test_dataset_concat(void) {
    static const float x1[4] = {1, 2, 3, 4}, y1[2] = {0, 1}, x2[2] = {5, 6}, y2[1] = {1}, x3[3] = {1, 2, 3}, y3[1] = {0};
    nmz_dataset *a = NULL, *b = NULL, *c = NULL, *d = NULL;
    const nmz_dataset *ab[2], *ac[2];
    CHECK_OK(nmz_dataset_create(&a, 2, 2, 1, x1, y1));
    CHECK_OK(nmz_dataset_create(&b, 1, 2, 1, x2, y2));
    CHECK_OK(nmz_dataset_create(&c, 1, 3, 1, x3, y3));
    ab[0] = a;
    ab[1] = b;
    CHECK_OK(nmz_dataset_concat(&d, ab, 2));
    CHECK(d && d->n_samples == 3 && d->x[4] == 5 && d->x[5] == 6 && d->y[2] == 1 && d->y[0] == 0);
    ac[0] = a;
    ac[1] = c;
    nmz_dataset_free(d);
    d = NULL;
    CHECK(nmz_dataset_concat(&d, ac, 2) != NMZ_OK && !d);
    nmz_dataset_free(a);
    nmz_dataset_free(b);
    nmz_dataset_free(c);
}

static int files_equal(const char *a, const char *b) {
    FILE *fa = fopen(a, "rb"), *fb = fopen(b, "rb");
    int ca, cb, same = fa && fb;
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

static void test_save_load_round_trip(void) {
    const char *specs[5] = {"huber:delta=0.25", "gauss", "mse:0,bce:1:w=0.5,ce:2-4,gauss:5-6", "bce", "l1"};
    const int outs[5] = {1, 2, 7, 3, 1};
    int k;
    for (k = 0; k < 5; k++) {
        nmz_net *net = forecast_net(specs[k], outs[k]), *back = NULL;
        nmz_dataset *ds = forecast_data(64, k == 0 || k == 4 ? 0 : k == 1 ? 1 : 2);
        float x[2] = {0.3f, 0.6f}, a[7], b[7], ra[7], rb[7];
        char s1[256], s2[256];
        first_last fl;
        nmz_train_result res;
        if (k == 3) { /* bce over 3 outputs: three 0/1 targets from the mixed set */
            nmz_dataset *d3 = NULL;
            int i;
            float *y = malloc(sizeof(float) * 64 * 3);
            for (i = 0; i < 64 * 3 && y; i++) y[i] = ds->y[(i / 3) * 6 + 1 + i % 3];
            if (y) CHECK_OK(nmz_dataset_create(&d3, 64, 2, 3, ds->x, y));
            free(y);
            nmz_dataset_free(ds);
            ds = d3;
        }
        train_net(net, ds, 3, &fl, &res);
        CHECK_OK(nmz_net_save(net, test_path("loss_rt.nmz")));
        CHECK_OK(nmz_net_load(&back, test_path("loss_rt.nmz")));
        if (back) {
            nmz_net_loss_spec(net, s1, sizeof s1);
            nmz_net_loss_spec(back, s2, sizeof s2);
            CHECK_MSG(!strcmp(s1, s2), "%s vs %s", s1, s2);
            CHECK(nmz_net_loss_kind(back) == nmz_net_loss_kind(net));
            CHECK(nmz_net_target_size(back) == nmz_net_target_size(net));
            CHECK_OK(nmz_net_predict(net, x, a));
            CHECK_OK(nmz_net_predict(back, x, b));
            CHECK_OK(nmz_net_predict_raw(net, x, ra));
            CHECK_OK(nmz_net_predict_raw(back, x, rb));
            CHECK(!memcmp(a, b, sizeof(float) * outs[k]) && !memcmp(ra, rb, sizeof(float) * outs[k]));
            CHECK_OK(nmz_net_save(back, test_path("loss_rt2.nmz")));
            CHECK_MSG(files_equal(test_path("loss_rt.nmz"), test_path("loss_rt2.nmz")), "%s: saved again, other bytes",
                      specs[k]);
            { /* training goes on identically after the reload */
                first_last f1, f2;
                train_net(net, ds, 2, &f1, &res);
                train_net(back, ds, 2, &f2, &res);
                CHECK(f1.last == f2.last);
            }
        }
        nmz_net_free(back);
        nmz_net_free(net);
        nmz_dataset_free(ds);
    }
}

static int read_file(const char *path, unsigned char *buf, int cap) {
    FILE *f = fopen(path, "rb");
    int n = 0;
    if (!f) return -1;
    n = (int)fread(buf, 1, (size_t)cap, f);
    fclose(f);
    return n;
}

static int write_file(const char *path, const unsigned char *buf, int n) {
    FILE *f = fopen(path, "wb");
    int ok = f && fwrite(buf, 1, (size_t)n, f) == (size_t)n;
    if (f) fclose(f);
    return ok;
}

/* the loss id in the header: what an older reader meets */
static void test_file_loss_ids(void) {
    static unsigned char buf[65536];
    nmz_net *net = forecast_net("gauss", 2), *back = NULL;
    int n, off = 8 + 4 + 4 + 4 + 4; /* magic, version, flags, input rank 1, its size */
    uint32_t id;
    CHECK_OK(nmz_net_save(net, test_path("loss_id.nmz")));
    n = read_file(test_path("loss_id.nmz"), buf, (int)sizeof buf);
    CHECK(n > off + 4);
    if (n > off + 4) {
        id = (uint32_t)buf[off] | (uint32_t)buf[off + 1] << 8;
        CHECK(id == NMZ_LOSS_GAUSSIAN_NLL); /* the kind is in the header; an older reader stops at it */
        buf[off] = 9;                       /* a kind this reader does not know either */
        CHECK(write_file(test_path("loss_id_bad.nmz"), buf, n));
        CHECK_STATUS(nmz_net_load(&back, test_path("loss_id_bad.nmz")), NMZ_ERR_FORMAT);
        CHECK(strstr(nmz_last_error(), "unknown loss id 9") != NULL);
        nmz_net_free(back);
        back = NULL;
    }
    nmz_net_free(net);
    /* an mse model has no "loss" section (older models stay byte-identical) */
    net = forecast_net("mse", 1);
    CHECK_OK(nmz_net_save(net, test_path("loss_mse.nmz")));
    n = read_file(test_path("loss_mse.nmz"), buf, (int)sizeof buf);
    {
        int i, found = 0;
        for (i = 0; i + 8 <= n; i++) found |= !memcmp(buf + i, "\4\0\0\0loss", 8);
        CHECK(n > 0 && !found);
    }
    nmz_net_free(net);
}

static void test_errors(void) {
    nmz_net *net = NULL;
    nmz_loss kind;
    nmz_loss_head h[64];
    int n = -1, k;
    int64_t in = 2;
    static const char *const bad[] = {"", "foo", "mse:", "mse:3-1", "mse:0-", "mse:x", "bce:0:w=0", "bce:0:w=-1",
                                      "mse:0:delta=1", "huber:0:delta=0", "huber:w=2", "mse:0,bce", "mse:0,,bce:1",
                                      "ce:0-1:foo=2", "gauss:w=2"};
    char buf[128];
    for (k = 0; k < (int)(sizeof bad / sizeof bad[0]); k++)
        CHECK_MSG(nmz_loss_spec_parse(bad[k], &kind, h, 64, &n) == NMZ_ERR_ARG, "'%s' parsed", bad[k]);
    CHECK_OK(nmz_loss_spec_parse(MIXED, &kind, h, 64, &n));
    CHECK(kind == NMZ_LOSS_HEADS && n == 5 && h[1].kind == NMZ_HEAD_BCE && h[1].weight == 0.5f && h[3].delta == 0.3f &&
          h[4].first == 9 && h[4].count == 2);
    CHECK_OK(nmz_loss_spec_parse("ce", &kind, NULL, 0, &n));
    CHECK(kind == NMZ_LOSS_CROSS_ENTROPY && n == 0);
    CHECK_OK(nmz_loss_spec_parse("gaussian_nll", &kind, NULL, 0, &n));
    CHECK(kind == NMZ_LOSS_GAUSSIAN_NLL && n == 1);

    CHECK_OK(nmz_net_create(&net, 1, &in, 1));
    CHECK_OK(nmz_net_add_dense(net, 4, NMZ_ACT_TANH, NMZ_INIT_AUTO));
    CHECK_OK(nmz_net_add_dense(net, 5, NMZ_ACT_LINEAR, NMZ_INIT_AUTO));
    CHECK_OK(nmz_net_set_loss_spec(net, "mse:0-1,bce:2-4")); /* checked at build */
    CHECK_OK(nmz_net_build(net));
    /* on a built net a bad loss is refused and the old one stays */
    CHECK_STATUS(nmz_net_set_loss_spec(net, "mse:0-2,bce:2-4"), NMZ_ERR_ARG); /* overlap */
    CHECK(strstr(nmz_last_error(), "output 2 is in head 1") != NULL);
    CHECK_STATUS(nmz_net_set_loss_spec(net, "mse:0-1,bce:3-4"), NMZ_ERR_ARG); /* gap */
    CHECK(strstr(nmz_last_error(), "output 2") && strstr(nmz_last_error(), "no head"));
    CHECK_STATUS(nmz_net_set_loss_spec(net, "mse:0-1,bce:2-5"), NMZ_ERR_SHAPE); /* past the end */
    CHECK_STATUS(nmz_net_set_loss_spec(net, "gauss"), NMZ_ERR_SHAPE);           /* 5 outputs: odd */
    CHECK(strstr(nmz_last_error(), "odd width 5") != NULL);
    CHECK_STATUS(nmz_net_set_loss_spec(net, "mse:0-1,gauss:2-4"), NMZ_ERR_SHAPE);
    CHECK_STATUS(nmz_net_set_loss_spec(net, "mse:0-3,ce:4"), NMZ_ERR_ARG); /* a ce head of one output */
    CHECK_STATUS(nmz_net_set_loss(net, NMZ_LOSS_HEADS), NMZ_ERR_ARG);
    nmz_net_loss_spec(net, buf, sizeof buf);
    CHECK_MSG(!strcmp(buf, "mse:0-1,bce:2-4"), "kept: %s", buf);
    CHECK(nmz_net_loss_kind(net) == NMZ_LOSS_HEADS && nmz_net_loss_head_count(net) == 2);
    { /* wrong target width: compute_loss and training */
        nmz_tensor x = NMZ_TENSOR_EMPTY, t = NMZ_TENSOR_EMPTY;
        const nmz_tensor *y;
        int64_t xs[2] = {3, 2}, ts[2] = {3, 4};
        double L;
        nmz_dataset *ds = NULL;
        float zeros[3 * 6] = {0};
        CHECK_OK(nmz_tensor_init(&x, 2, xs));
        CHECK_OK(nmz_tensor_init(&t, 2, ts));
        CHECK_OK(nmz_net_forward(net, &x, &y));
        CHECK_STATUS(nmz_net_compute_loss(net, &t, &L), NMZ_ERR_SHAPE);
        CHECK_STATUS(nmz_net_backward(net, &t, &L), NMZ_ERR_SHAPE);
        CHECK_OK(nmz_net_set_loss_spec(net, "mse:0,gauss:1-4")); /* 3 targets now */
        CHECK(nmz_net_target_size(net) == 3);
        CHECK_OK(nmz_dataset_create(&ds, 3, 2, 5, zeros, zeros)); /* 5 targets: the outputs' count */
        CHECK_STATUS(nmz_net_train(net, ds, NULL, NULL), NMZ_ERR_SHAPE);
        CHECK(strstr(nmz_last_error(), "reads 3") != NULL);
        CHECK_STATUS(nmz_net_evaluate(net, ds, &L, NULL), NMZ_ERR_SHAPE);
        nmz_dataset_free(ds);
        ds = NULL;
        CHECK_OK(nmz_dataset_create(&ds, 3, 2, 3, zeros, zeros));
        CHECK_OK(nmz_net_evaluate(net, ds, &L, NULL));
        nmz_dataset_free(ds);
        nmz_tensor_free(&x);
        nmz_tensor_free(&t);
    }
    nmz_net_free(net);
    /* softmax at the end: the heads read raw outputs */
    net = NULL;
    CHECK_OK(nmz_net_create(&net, 1, &in, 1));
    CHECK_OK(nmz_net_add_dense(net, 4, NMZ_ACT_SOFTMAX, NMZ_INIT_AUTO));
    CHECK_OK(nmz_net_set_loss_spec(net, "gauss"));
    CHECK_STATUS(nmz_net_build(net), NMZ_ERR_ARG);
    CHECK(strstr(nmz_last_error(), "linear output") != NULL);
    nmz_net_free(net);
    /* programmatic heads */
    net = NULL;
    CHECK_OK(nmz_net_create(&net, 1, &in, 1));
    CHECK_OK(nmz_net_add(net, nmz_layer_dense(3, NMZ_INIT_AUTO)));
    memset(h, 0, sizeof h);
    h[0].kind = NMZ_HEAD_HUBER;
    h[0].first = 0;
    h[0].count = 1;
    h[0].weight = 2;
    h[1].kind = NMZ_HEAD_GAUSS;
    h[1].first = 1;
    h[1].count = 2;
    h[1].weight = 1;
    CHECK_OK(nmz_net_set_loss_heads(net, 2, h));
    CHECK_OK(nmz_net_build(net));
    nmz_net_loss_spec(net, buf, sizeof buf);
    CHECK_MSG(!strcmp(buf, "huber:0:w=2,gauss:1-2"), "%s", buf);
    CHECK_OK(nmz_net_loss_head(net, 1, &h[2]));
    CHECK(h[2].target_first == 1 && h[2].target_count == 1 && nmz_net_target_size(net) == 2);
    CHECK_STATUS(nmz_net_loss_head(net, 2, &h[2]), NMZ_ERR_ARG);
    CHECK_OK(nmz_net_set_loss(net, NMZ_LOSS_MSE)); /* back to mse: no heads */
    CHECK(nmz_net_loss_head_count(net) == 0 && nmz_net_target_size(net) == 3);
    nmz_net_free(net);
}

typedef struct seen {
    int heads, targets, linear;
} seen;

static void collect(const char *line, void *user) {
    seen *s = (seen *)user;
    if (strstr(line, "head 5: gauss") && strstr(line, "9-10")) s->heads++;
    if (strstr(line, "targets") && strstr(line, "10 per row")) s->targets++;
    if (strstr(line, "output 8->11") && strstr(line, "linear")) s->linear++;
}

static void test_model_new(void) {
    char *args[] = {"3", "8:tanh", "11", "--loss", MIXED, "--seed", "5"};
    char *bad[] = {"3", "8:tanh", "11:softmax", "--loss", "gauss"};
    char *odd[] = {"3", "8:tanh", "3", "--loss", "gauss"};
    nmz_model_env env;
    seen s;
    nmz_net *net = NULL;
    memset(&env, 0, sizeof env);
    memset(&s, 0, sizeof s);
    env.print = collect;
    env.user = &s;
    CHECK_OK(nmz_model_new(7, args, &env, &net));
    CHECK(net && nmz_net_loss_kind(net) == NMZ_LOSS_HEADS && nmz_net_target_size(net) == 10);
    CHECK(s.heads == 1 && s.targets == 1 && s.linear == 1);
    CHECK(net && nmz_net_train_config(net)->optimizer == NMZ_OPT_ADAM && nmz_net_train_config(net)->target_loss == 0);
    nmz_net_free(net);
    net = NULL;
    CHECK_STATUS(nmz_model_new(5, bad, &env, &net), NMZ_ERR_ARG);
    CHECK(!net && strstr(nmz_last_error(), "linear output"));
    CHECK(nmz_model_new(5, odd, &env, &net) != NMZ_OK);
    CHECK(!net && strstr(nmz_last_error(), "odd width 3"));
}

/* l1 has a kink where a residual is 0: a step of ±eps that turns a residual's sign is counted at the kink, not as a
 * failure; away from it, and for the other losses, nothing changes */
static void test_gradcheck_l1_kink(void) {
    nmz_tensor x = NMZ_TENSOR_EMPTY, t = NMZ_TENSOR_EMPTY;
    nmz_gradcheck_result r;
    int64_t xs[2] = {1, 2};
    const char *specs[2] = {"l1", "mse"};
    int k;
    CHECK_OK(nmz_tensor_init(&x, 2, xs));
    CHECK_OK(nmz_tensor_init(&t, 2, xs));
    x.data[0] = 0.3f;
    x.data[1] = -0.2f;
    for (k = 0; k < 2; k++) {
        nmz_net *net = identity_net(2, specs[k]);
        t.data[0] = 0.3f - 1e-4f; /* residual 1e-4: inside the ±eps step of the bias */
        t.data[1] = 0.5f;
        CHECK_OK(nmz_net_gradcheck(net, &x, &t, 1e-3, 0, 0, &r));
        if (k == 0) CHECK_MSG(r.kinks > 0 && r.failures == 0, "l1: kinks %zu failures %zu", r.kinks, r.failures);
        else CHECK_MSG(r.kinks == 0 && r.failures == 0, "mse: kinks %zu failures %zu", r.kinks, r.failures);
        t.data[0] = -0.4f; /* every residual far from 0: no kink */
        CHECK_OK(nmz_net_gradcheck(net, &x, &t, 1e-3, 0, 0, &r));
        CHECK_MSG(r.kinks == 0 && r.failures == 0 && r.checked == 8, "%s far: kinks %zu failures %zu checked %zu",
                  specs[k], r.kinks, r.failures, r.checked);
        nmz_net_free(net);
    }
    nmz_tensor_free(&x);
    nmz_tensor_free(&t);
}

const test_case loss_tests[] = {{"loss/values_by_hand", test_values_by_hand},
                                {"loss/bce_accuracy_per_output", test_bce_accuracy_per_output},
                                {"loss/bce_auc_per_output", test_bce_auc_per_output},
                                {"loss/bce_val_accuracy_per_output", test_bce_val_accuracy_per_output},
                                {"loss/net_health", test_net_health},
                                {"loss/dataset_concat", test_dataset_concat},
                                {"loss/gradcheck_each_loss", test_gradcheck_each_loss},
                                {"loss/gradcheck_mixed_heads", test_gradcheck_mixed_heads},
                                {"loss/gradcheck_l1_kink", test_gradcheck_l1_kink},
                                {"loss/huber_large_delta_is_mse", test_huber_large_delta_is_mse},
                                {"loss/training_lowers_the_loss", test_training_lowers_the_loss},
                                {"loss/predict_links", test_predict_links},
                                {"loss/heads_metrics_by_hand", test_heads_metrics_by_hand},
                                {"loss/save_load_round_trip", test_save_load_round_trip},
                                {"loss/file_loss_ids", test_file_loss_ids},
                                {"loss/errors", test_errors},
                                {"loss/model_new", test_model_new},
                                {NULL, NULL}};
