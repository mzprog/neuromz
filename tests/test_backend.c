/* test_backend.c — the backend layer, without a GPU.
 *
 *   - selection and information (auto falls back to the CPU here);
 *   - every layer type on "cpu" (the reference kernels) against
 *     "cpu-generic" (the compositions a GPU runs): outputs, every
 *     parameter gradient and the input gradient agree to float rounding;
 *   - a fake device registered through the public API: the CPU's ops, but
 *     data in separate "device" memory with explicit copies. It must give
 *     exactly the bits of cpu-generic (same arithmetic, so any stale copy
 *     or missed transfer shows), pass the gradient checks of every layer
 *     type, train (data resident on the device), generate (KV cache = no
 *     cache), trace, move between backends, run a host-only third-party
 *     layer, and fail cleanly when its memory runs out. */
#include "test.h"
#include "neuromz_backend.h"
#include "neuromz_layer.h"
#include "backends/cuda/reasons.h"

#include <stdarg.h>
#include <stdlib.h>
#include <string.h>

/* ----------------------------------------------------------- fake device */

static nmz_backend g_fake;
static size_t g_fake_used, g_fake_cap, g_fake_moves; /* bytes, bytes (0 = no limit), transfers */

static void *fake_alloc(const nmz_backend *be, size_t bytes) {
    size_t *p;
    (void)be;
    if (g_fake_cap && g_fake_used + bytes > g_fake_cap) {
        nmz_backend_error(NMZ_ERR_NOMEM, "fake device: out of memory (%zu bytes in use, %zu more needed): try a smaller "
                                         "batch size", g_fake_used, bytes);
        return NULL;
    }
    p = malloc(bytes + sizeof(size_t) * 2);
    if (!p) return NULL;
    p[0] = bytes;
    g_fake_used += bytes;
    memset(p + 2, 0xff, bytes); /* NaN: reading memory nobody wrote shows up */
    return p + 2;
}

static void fake_release(const nmz_backend *be, void *q) {
    size_t *p = (size_t *)q - 2;
    (void)be;
    g_fake_used -= p[0];
    free(p);
}

static nmz_status fake_move(const nmz_backend *be, void *dst, const void *src, size_t bytes) {
    (void)be;
    memcpy(dst, src, bytes);
    g_fake_moves++;
    return NMZ_OK;
}

/* a lazy dataset's windows cut "on the device" (backend ABI 5): the op as the CUDA kernel does it */
static nmz_status fake_window_rows(const nmz_backend *be, const nmz_window_src *w, int64_t rows, const int64_t *idx,
                                   int64_t first, float *out) {
    int64_t i, r, j;
    (void)be;
    for (i = 0; i < rows; i++) {
        int64_t k = idx ? idx[i] : first + i;
        for (r = 0; r < w->window; r++)
            for (j = 0; j < w->inputs; j++) {
                int64_t p = (int64_t)w->starts[k] + r, c = w->in[j];
                double x = c >= 0 ? (double)w->f[c + p] : w->d[-1 - c + p];
                if (w->scaled && w->mode[j] == 1) x = w->add != 0.0 ? (x - w->off[k]) * w->mul[k] + w->add : (x - w->off[k]) * w->mul[k];
                else if (w->mode[j] == 2) x = x * w->mul[k];
                out[((size_t)i * w->window + r) * w->inputs + j] = (float)x;
            }
    }
    return NMZ_OK;
}

static void fake_info(const nmz_backend *be, nmz_device_info *out) {
    (void)be;
    out->device = "fake device";
    out->mem_used = g_fake_used;
}

static int use_fake(void) {
    static int registered = 0;
    if (!registered) {
        if (nmz_backend_select("cpu-generic") != NMZ_OK) return 0;
        g_fake = *nmz_backend_current();
        g_fake.name = "fake-device";
        g_fake.summary = "test";
        g_fake.host_memory = 0;
        g_fake.alloc = fake_alloc;
        g_fake.release = fake_release;
        g_fake.upload = fake_move;
        g_fake.download = fake_move;
        g_fake.info = fake_info;
        g_fake.window_rows = fake_window_rows;
        if (nmz_backend_register(&g_fake) != NMZ_OK) return 0;
        registered = 1;
    }
    return nmz_backend_select("fake-device") == NMZ_OK;
}

/* -------------------------------------------------------------- the zoo */

enum { Z_DENSE, Z_ACTS, Z_CONV, Z_RNN, Z_LSTM, Z_GRU, Z_GPT, Z_PARTS, Z_COUNT };
static const char *const k_zoo[Z_COUNT] = {"dense+softmax/ce", "activations/mse", "conv+pool+dropout", "embed+rnn (carry)",
                                           "lstm+dropout+lstm", "gru (carry)", "transformer (tied)",
                                           "sinusoid+ln+attention+ffn"};

typedef struct model {
    nmz_net *net;
    nmz_tensor x, t;
    int carry; /* warm the carried state up before the measured pass */
} model;

static void fill_r(nmz_tensor *t, nmz_rng *r, double lo, double hi) {
    int64_t i;
    for (i = 0; i < t->size; i++) t->data[i] = (float)(lo + (hi - lo) * nmz_rng_uniform(r));
}

/* the same net, weights and batch on whatever backend is selected */
static int make(int k, model *m) {
    nmz_rng r;
    int i, j, V = 11;
    int64_t shape[4];
    memset(m, 0, sizeof *m);
    nmz_rng_seed(&r, 77 + (uint64_t)k, 3);
    switch (k) {
    case Z_DENSE:
        shape[0] = 5;
        if (nmz_net_create(&m->net, 1, shape, 5) != NMZ_OK) return 0;
        nmz_net_add_dense(m->net, 7, NMZ_ACT_TANH, NMZ_INIT_AUTO);
        nmz_net_add_dense(m->net, 3, NMZ_ACT_SOFTMAX, NMZ_INIT_AUTO);
        nmz_net_set_loss(m->net, NMZ_LOSS_CROSS_ENTROPY);
        nmz_net_set_normalization(m->net, NMZ_NORM_ZSCORE);
        break;
    case Z_ACTS:
        shape[0] = 4;
        if (nmz_net_create(&m->net, 1, shape, 6) != NMZ_OK) return 0;
        nmz_net_add_dense(m->net, 6, NMZ_ACT_SIGMOID, NMZ_INIT_AUTO);
        nmz_net_add_dense(m->net, 6, NMZ_ACT_LEAKY_RELU, NMZ_INIT_AUTO);
        nmz_net_add_dense(m->net, 6, NMZ_ACT_GELU, NMZ_INIT_AUTO);
        nmz_net_add_dense(m->net, 5, NMZ_ACT_RELU, NMZ_INIT_AUTO);
        nmz_net_add_dense(m->net, 3, NMZ_ACT_LINEAR, NMZ_INIT_AUTO);
        nmz_net_add(m->net, nmz_layer_activation(NMZ_ACT_SOFTMAX, 0)); /* softmax + MSE: the Jacobian path */
        break;
    case Z_CONV:
        shape[0] = 2, shape[1] = 7, shape[2] = 6;
        if (nmz_net_create(&m->net, 3, shape, 7) != NMZ_OK) return 0;
        nmz_net_add(m->net, nmz_layer_conv2d(3, 3, 3, 1, NMZ_PAD_SAME, NMZ_INIT_AUTO));
        nmz_net_add(m->net, nmz_layer_activation(NMZ_ACT_TANH, 0));
        nmz_net_add(m->net, nmz_layer_maxpool2d(2, 1));
        nmz_net_add(m->net, nmz_layer_conv2d(4, 2, 3, 2, 1, NMZ_INIT_XAVIER));
        nmz_net_add(m->net, nmz_layer_activation(NMZ_ACT_SIGMOID, 0));
        nmz_net_add(m->net, nmz_layer_flatten());
        nmz_net_add(m->net, nmz_layer_dropout(0.3f));
        nmz_net_add_dense(m->net, 3, NMZ_ACT_SOFTMAX, NMZ_INIT_AUTO);
        nmz_net_set_loss(m->net, NMZ_LOSS_CROSS_ENTROPY);
        break;
    default: /* text models: ids [B, T] → per-step distributions */
        shape[0] = NMZ_ANY_LENGTH;
        if (nmz_net_create(&m->net, 1, shape, 8 + (uint64_t)k) != NMZ_OK) return 0;
        nmz_net_add(m->net, nmz_layer_embedding(V, 6, NMZ_INIT_AUTO));
        if (k == Z_RNN) {
            nmz_net_add(m->net, nmz_layer_rnn(7, NMZ_INIT_AUTO));
            m->carry = 1;
        } else if (k == Z_LSTM) {
            nmz_net_add(m->net, nmz_layer_lstm(5, NMZ_INIT_AUTO, 1.0f));
            nmz_net_add(m->net, nmz_layer_dropout(0.25f));
            nmz_net_add(m->net, nmz_layer_lstm(4, NMZ_INIT_XAVIER, 0.5f));
        } else if (k == Z_GRU) {
            nmz_net_add(m->net, nmz_layer_gru(6, NMZ_INIT_AUTO));
            m->carry = 1;
        } else if (k == Z_GPT) {
            nmz_net_add(m->net, nmz_layer_posenc(NMZ_POS_LEARNED, 16));
            nmz_net_add(m->net, nmz_layer_block(2, 0, 12, NMZ_ACT_GELU, 0.2f));
            nmz_net_add(m->net, nmz_layer_layernorm());
            nmz_net_add(m->net, nmz_layer_tied_output(V));
        } else {
            nmz_net_add(m->net, nmz_layer_posenc(NMZ_POS_SINUSOIDAL, 16));
            nmz_net_add(m->net, nmz_layer_layernorm());
            nmz_net_add(m->net, nmz_layer_attention(2, 3));
            nmz_net_add(m->net, nmz_layer_ffn(10, NMZ_ACT_RELU));
            nmz_net_add(m->net, nmz_layer_dense(V, NMZ_INIT_AUTO));
        }
        if (k != Z_GPT && k != Z_PARTS) nmz_net_add(m->net, nmz_layer_dense(V, NMZ_INIT_AUTO));
        nmz_net_add(m->net, nmz_layer_activation(NMZ_ACT_SOFTMAX, 0));
        nmz_net_set_loss(m->net, NMZ_LOSS_CROSS_ENTROPY);
        break;
    }
    if (nmz_net_build(m->net) != NMZ_OK) return 0;
    for (i = 0; i < nmz_net_layer_count(m->net); i++) { /* no trivially 0 or 1 parameter */
        nmz_layer *l = nmz_net_layer(m->net, i);
        for (j = 0; j < nmz_layer_param_count(l); j++) {
            nmz_tensor *v = nmz_layer_param_value(l, j);
            int64_t e;
            for (e = 0; e < v->size; e++) v->data[e] += (float)(0.3 * (2.0 * nmz_rng_uniform(&r) - 1.0));
        }
    }
    if (k >= Z_RNN) {
        int64_t s3[3] = {3, 6, V};
        int64_t e;
        shape[0] = 3, shape[1] = 6;
        nmz_tensor_init(&m->x, 2, shape);
        nmz_tensor_init(&m->t, 3, s3);
        for (e = 0; e < m->x.size; e++) m->x.data[e] = (float)nmz_rng_below(&r, (uint32_t)V);
        for (e = 0; e < 18; e++) m->t.data[e * V + nmz_rng_below(&r, (uint32_t)V)] = 1.0f;
    } else {
        const nmz_layer *l0 = nmz_net_layer(m->net, 0);
        const int64_t out = nmz_net_output_size(m->net);
        int64_t s2[2];
        int64_t rr;
        shape[0] = 4;
        for (i = 0; i < l0->in_rank; i++) shape[i + 1] = l0->in_shape[i];
        nmz_tensor_init(&m->x, l0->in_rank + 1, shape);
        fill_r(&m->x, &r, -1.0, 2.0);
        s2[0] = 4;
        s2[1] = out;
        nmz_tensor_init(&m->t, 2, s2);
        for (rr = 0; rr < 4; rr++) m->t.data[rr * out + nmz_rng_below(&r, (uint32_t)out)] = 1.0f;
        if (k == Z_DENSE) { /* a fitted normalization */
            nmz_dataset *ds = NULL;
            nmz_dataset_create(&ds, 4, 5, 3, m->x.data, m->t.data);
            nmz_net_fit_normalization(m->net, ds);
            nmz_dataset_free(ds);
        }
    }
    return 1;
}

static void unmake(model *m) {
    nmz_net_free(m->net);
    nmz_tensor_free(&m->x);
    nmz_tensor_free(&m->t);
}

/* one training-mode pass: loss, output, every gradient, the input gradient */
typedef struct result {
    double loss;
    float *v;
    size_t n;
} result;

static void push(result *r, const nmz_tensor *t) {
    if (!t || !t->size) return;
    r->v = realloc(r->v, (r->n + t->size) * sizeof *r->v);
    memcpy(r->v + r->n, t->data, t->size * sizeof(float));
    r->n += t->size;
}

static int run_pass(int k, const char *backend, result *out) {
    model m;
    const nmz_tensor *y;
    int i, j;
    memset(out, 0, sizeof *out);
    if (nmz_backend_select(backend) != NMZ_OK || !make(k, &m)) return 0;
    if (m.carry) { /* a carried state h0 ≠ 0 */
        nmz_net_set_carry(m.net, 1);
        if (nmz_net_forward(m.net, &m.x, NULL) != NMZ_OK) return 0;
    }
    if (nmz_net_forward_mode(m.net, &m.x, 1, &y) != NMZ_OK) return 0;
    push(out, y);
    if (nmz_net_backward(m.net, &m.t, &out->loss) != NMZ_OK) return 0;
    for (i = 0; i < nmz_net_layer_count(m.net); i++)
        for (j = 0; j < nmz_layer_param_count(nmz_net_layer(m.net, i)); j++)
            push(out, nmz_layer_param_grad(nmz_net_layer(m.net, i), j));
    push(out, nmz_net_input_grad(m.net));
    unmake(&m);
    nmz_backend_select("cpu");
    return 1;
}

/* largest difference relative to the largest value of the pass */
static double rel_diff(const result *a, const result *b) {
    double worst = 0, scale = 1e-6;
    size_t i;
    if (a->n != b->n) return 1e9;
    for (i = 0; i < a->n; i++) {
        double d = (double)a->v[i] - b->v[i];
        if (fabs(a->v[i]) > scale) scale = fabs(a->v[i]);
        if (!(fabs(d) <= worst)) worst = fabs(d);
    }
    return worst / scale;
}

/* ------------------------------------------------- the decoder layers on a device (backend ABI 6) */

/* embedding, res(rmsnorm, rope_attention H heads over K key/value heads), res(rmsnorm, glu_ffn), rmsnorm, dense,
 * softmax over 11 tokens */
static nmz_net *dec_net(int H, int K, int bias, int gelu) {
    nmz_net *net = NULL;
    nmz_layer *att[2], *ffn[2];
    int64_t shape[1] = {NMZ_ANY_LENGTH};
    if (nmz_net_create(&net, 1, shape, 31) != NMZ_OK) return NULL;
    nmz_net_add(net, nmz_layer_embedding(11, 8, NMZ_INIT_AUTO));
    att[0] = nmz_layer_rmsnorm(1e-5);
    att[1] = nmz_layer_rope_attention(H, K, 0, 10000.0, 16, bias);
    nmz_net_add(net, nmz_layer_residual(2, att));
    ffn[0] = nmz_layer_rmsnorm(1e-5);
    ffn[1] = nmz_layer_glu_ffn(12, gelu);
    nmz_net_add(net, nmz_layer_residual(2, ffn));
    nmz_net_add(net, nmz_layer_rmsnorm(1e-6));
    nmz_net_add(net, nmz_layer_dense(11, NMZ_INIT_AUTO));
    nmz_net_add(net, nmz_layer_activation(NMZ_ACT_SOFTMAX, 0));
    nmz_net_set_loss(net, NMZ_LOSS_CROSS_ENTROPY);
    if (nmz_net_build(net) != NMZ_OK) {
        nmz_net_free(net);
        return NULL;
    }
    return net;
}

/* one training pass of the decoder on a backend: the output, every parameter's gradient, the input's; *moves: the
 * transfers of a second pass (the weights are in the device's memory by then) */
static int dec_pass(const char *backend, int variant, result *out, size_t *moves) {
    nmz_net *net;
    nmz_tensor x, t;
    nmz_rng r;
    const nmz_tensor *y;
    int i, j;
    int64_t shape[3];
    size_t m0;
    int64_t e;
    memset(out, 0, sizeof *out);
    if (nmz_backend_select(backend) != NMZ_OK) return 0;
    if (!(net = variant ? dec_net(2, 2, 1, 1) : dec_net(4, 2, 0, 0))) return 0;
    nmz_rng_seed(&r, 5, 9);
    shape[0] = 3, shape[1] = 6, shape[2] = 11;
    nmz_tensor_init(&x, 2, shape);
    nmz_tensor_init(&t, 3, shape);
    for (e = 0; e < x.size; e++) x.data[e] = (float)nmz_rng_below(&r, 11);
    for (e = 0; e < 18; e++) t.data[e * 11 + nmz_rng_below(&r, 11)] = 1.0f;
    if (nmz_net_forward_mode(net, &x, 1, &y) != NMZ_OK) return 0;
    push(out, y);
    if (nmz_net_backward(net, &t, &out->loss) != NMZ_OK) return 0;
    for (i = 0; i < nmz_net_layer_count(net); i++)
        for (j = 0; j < nmz_layer_param_count(nmz_net_layer(net, i)); j++)
            push(out, nmz_layer_param_grad(nmz_net_layer(net, i), j));
    push(out, nmz_net_input_grad(net));
    m0 = g_fake_moves;
    if (nmz_net_forward_mode(net, &x, 1, &y) != NMZ_OK || nmz_net_backward(net, &t, NULL) != NMZ_OK) return 0;
    if (moves) *moves = g_fake_moves - m0;
    nmz_tensor_free(&x);
    nmz_tensor_free(&t);
    nmz_net_free(net);
    nmz_backend_select("cpu");
    return 1;
}

/* the decoder layers' device path on the fake device (its decoder ops are the CPU table's): a decoder with shared
 * key/value heads and SwiGLU, and one with q/k/v biases and GeGLU, give the CPU's pass within float rounding (the
 * attention core sums in another order), as their host code on that device does; and the device path keeps the
 * layers' tensors in the device's memory (far fewer transfers than the host code) */
static void test_fake_device_decoder(void) {
    int variant;
    if (!use_fake()) return;
    for (variant = 0; variant < 2; variant++) {
        result a, b, c;
        size_t mb = 0, mc = 0;
        nmz_status (*saved)(const nmz_backend *, size_t, int64_t, double, const float *, const float *, float *,
                            float *, float *) = g_fake.rmsnorm_forward;
        CHECK_MSG(dec_pass("cpu", variant, &a, NULL), "decoder %d on the CPU: %s", variant, nmz_last_error());
        CHECK_MSG(dec_pass("fake-device", variant, &b, &mb), "decoder %d on the fake device: %s", variant,
                  nmz_last_error());
        g_fake.rmsnorm_forward = NULL; /* without the decoder ops: the layers' host code on the device */
        CHECK_MSG(dec_pass("fake-device", variant, &c, &mc), "decoder %d on the fake device, host code: %s", variant,
                  nmz_last_error());
        g_fake.rmsnorm_forward = saved;
        CHECK_MSG(rel_diff(&a, &b) < 1e-5 && fabs(a.loss - b.loss) < 1e-6 * (1 + fabs(a.loss)),
                  "decoder %d: the device path differs from the CPU (rel %.3g, loss %.9g vs %.9g)", variant,
                  rel_diff(&a, &b), a.loss, b.loss);
        CHECK_MSG(rel_diff(&a, &c) < 1e-5, "decoder %d: the host code on the device differs from the CPU (rel %.3g)",
                  variant, rel_diff(&a, &c));
        CHECK_MSG(mb * 2 < mc, "decoder %d: a pass moved %zu times on the device path, %zu with the host code", variant,
                  mb, mc);
        test_note("decoder %d: %zu numbers, device path rel %.1e; a pass's transfers %zu (host code %zu)", variant, a.n,
                  rel_diff(&a, &b), mb, mc);
        free(a.v), free(b.v), free(c.v);
    }
}

/* ----------------------------------------------------------------- tests */

static void test_select(void) {
    nmz_device_info di;
    int i, have_cuda = 0;
    CHECK(nmz_backend_count() >= 2);
    CHECK(strcmp(nmz_backend_name(0), "cpu") == 0);
    for (i = 0; i < nmz_backend_count(); i++) have_cuda |= strcmp(nmz_backend_name(i), "cuda") == 0;
    CHECK(nmz_backend_name(nmz_backend_count()) == NULL);
    CHECK_OK(nmz_backend_info(&di));
    CHECK(strcmp(di.backend, "cpu") == 0 && di.threads >= 1 && di.mem_total == 0);
    CHECK_STATUS(nmz_backend_select("tpu"), NMZ_ERR_ARG);
    CHECK_STATUS(nmz_backend_select(NULL), NMZ_ERR_ARG);
    CHECK_OK(nmz_backend_select("auto"));
    CHECK_OK(nmz_backend_info(&di));
    CHECK(strncmp(di.note, "auto:", 5) == 0);
    test_note("auto -> %s: %s", di.backend, di.note);
    if (!have_cuda) {
        CHECK(strcmp(di.backend, "cpu") == 0);
        CHECK_STATUS(nmz_backend_select("cuda"), NMZ_ERR_UNSUPPORTED);
        CHECK(strstr(nmz_last_error(), "NMZ_CUDA") != NULL);
        CHECK_STATUS(nmz_backend_query("cuda", &di), NMZ_ERR_UNSUPPORTED);
    } else if (strcmp(di.backend, "cpu") == 0) { /* a CUDA build without a usable GPU */
        CHECK_STATUS(nmz_backend_select("cuda"), NMZ_ERR_UNSUPPORTED);
        CHECK(nmz_last_error()[0] != '\0');
    }
    CHECK_OK(nmz_backend_query("cpu-generic", &di));
    CHECK_OK(nmz_backend_select("cpu"));
    CHECK_OK(nmz_backend_info(&di));
    CHECK(strcmp(di.note, "requested") == 0);
}

/* the fused CPU kernels and the generic compositions compute the same math */
static void test_generic_matches_cpu(void) {
    int k;
    for (k = 0; k < Z_COUNT; k++) {
        result a, b;
        double d;
        CHECK_MSG(run_pass(k, "cpu", &a), "%s on cpu", k_zoo[k]);
        CHECK_MSG(run_pass(k, "cpu-generic", &b), "%s on cpu-generic", k_zoo[k]);
        d = rel_diff(&a, &b);
        CHECK_MSG(d < 2e-5 && fabs(a.loss - b.loss) < 1e-5, "%s: max relative difference %.3g, loss %.9g vs %.9g",
                  k_zoo[k], d, a.loss, b.loss);
        test_note("%-28s %6zu numbers, max rel diff %.1e", k_zoo[k], a.n, d);
        free(a.v);
        free(b.v);
    }
    nmz_backend_select("cpu");
}

/* the device path moves data correctly: exactly cpu-generic's bits */
static void test_fake_device_bits(void) {
    int k;
    if (!use_fake()) {
        CHECK_MSG(0, "fake device: %s", nmz_last_error());
        return;
    }
    for (k = 0; k < Z_COUNT; k++) {
        result a, b;
        CHECK_MSG(run_pass(k, "cpu-generic", &a), "%s on cpu-generic", k_zoo[k]);
        CHECK_MSG(run_pass(k, "fake-device", &b), "%s on the fake device: %s", k_zoo[k], nmz_last_error());
        CHECK_MSG(a.n == b.n && memcmp(a.v, b.v, a.n * sizeof(float)) == 0 && a.loss == b.loss,
                  "%s: the device run differs from cpu-generic (rel %.3g)", k_zoo[k], rel_diff(&a, &b));
        free(a.v);
        free(b.v);
    }
    nmz_backend_select("cpu");
}

static void test_fake_device_gradcheck(void) {
    int k;
    if (!use_fake()) return;
    for (k = 0; k < Z_COUNT; k++) {
        model m;
        nmz_gradcheck_result res;
        memset(&res, 0, sizeof res);
        if (!make(k, &m)) {
            CHECK_MSG(0, "%s: %s", k_zoo[k], nmz_last_error());
            continue;
        }
        if (m.carry) {
            nmz_net_set_carry(m.net, 1);
            CHECK_OK(nmz_net_forward(m.net, &m.x, NULL));
        }
        CHECK_OK(nmz_net_gradcheck_mode(m.net, &m.x, &m.t, 1e-3, 2e-4, 3e-2, 1, &res));
        CHECK_MSG(res.failures == 0 && res.checked > 0, "%s: %zu/%zu mismatches; worst layer %d %s[%zu]: %.6g vs %.6g",
                  k_zoo[k], res.failures, res.checked, res.worst_layer, res.worst_param, res.worst_index,
                  res.worst_analytic, res.worst_numeric);
        test_note("%-28s %5zu grads, max |err| %.2e", k_zoo[k], res.checked, res.max_abs_err);
        unmake(&m);
    }
    nmz_backend_select("cpu");
}

/* training with the data on the device: the same bits as cpu-generic,
 * the same file; then the net moves to cpu-generic and continues */
static unsigned long long file_hash(const char *path) {
    FILE *f = fopen(path, "rb");
    unsigned long long h = 14695981039346656037ull;
    int c;
    if (!f) return 0;
    while ((c = fgetc(f)) != EOF) h = (h ^ (unsigned char)c) * 1099511628211ull;
    fclose(f);
    return h;
}

static unsigned long long train_text(const char *b1, const char *b2, int kind, double *loss) {
    nmz_dataset *ds = NULL;
    nmz_text_opts to = nmz_text_defaults();
    nmz_train_opts o = nmz_train_defaults();
    nmz_train_result r;
    nmz_net *net = NULL;
    int V;
    int64_t shape[1] = {NMZ_ANY_LENGTH};
    unsigned long long h = 0;
    to.items = 1;
    to.seq_len = 12;
    if (nmz_dataset_load_text(&ds, "examples/names_en.txt", &to) != NMZ_OK) return 0;
    nmz_dataset_truncate(ds, 96);
    V = ds->vocab->size;
    nmz_backend_select(b1);
    nmz_net_create(&net, 1, shape, 21);
    nmz_net_set_vocab(net, ds->vocab);
    nmz_net_add(net, nmz_layer_embedding(V, 10, NMZ_INIT_AUTO));
    if (kind == 0) {
        nmz_net_add(net, nmz_layer_lstm(12, NMZ_INIT_AUTO, 1.0f));
        nmz_net_add(net, nmz_layer_dropout(0.1f));
        nmz_net_add(net, nmz_layer_gru(10, NMZ_INIT_AUTO));
        nmz_net_add_dense(net, V, NMZ_ACT_SOFTMAX, NMZ_INIT_AUTO);
        o.carry_state = 1;
        o.shuffle = 0;
        o.clip_norm = 5;
    } else {
        nmz_net_add(net, nmz_layer_posenc(NMZ_POS_LEARNED, 12));
        nmz_net_add(net, nmz_layer_block(2, 0, 0, NMZ_ACT_GELU, 0.1f));
        nmz_net_add(net, nmz_layer_layernorm());
        nmz_net_add(net, nmz_layer_tied_output(V));
        nmz_net_add(net, nmz_layer_activation(NMZ_ACT_SOFTMAX, 0));
        o.optimizer = NMZ_OPT_ADAMW;
        o.weight_decay = 0.1f;
        o.schedule = NMZ_SCHED_WARMUP_COSINE;
        o.warmup_steps = 4;
        o.clip_norm = 1;
        o.val_fraction = 0.25f;
        o.patience = 2;
    }
    nmz_net_set_loss(net, NMZ_LOSS_CROSS_ENTROPY);
    o.optimizer = kind ? o.optimizer : NMZ_OPT_ADAM;
    o.learning_rate = 0.01f;
    o.batch_size = 8;
    o.max_epochs = 2;
    o.target_loss = 0;
    if (nmz_net_train(net, ds, &o, &r) == NMZ_OK) {
        nmz_backend_select(b2); /* the same net continues elsewhere */
        if (nmz_net_train(net, ds, &o, &r) == NMZ_OK && nmz_net_save(net, test_path("backend_train.nmz")) == NMZ_OK) {
            h = file_hash(test_path("backend_train.nmz"));
            *loss = r.loss;
        }
    }
    if (!h) test_note("train on %s/%s: %s", b1, b2, nmz_last_error());
    nmz_net_free(net);
    nmz_dataset_free(ds);
    nmz_backend_select("cpu");
    return h;
}

static void test_fake_device_training(void) {
    int kind;
    if (!use_fake()) return;
    for (kind = 0; kind < 2; kind++) {
        double l1 = 0, l2 = 0, l3 = 0;
        unsigned long long a = train_text("cpu-generic", "cpu-generic", kind, &l1);
        unsigned long long b = train_text("fake-device", "fake-device", kind, &l2);
        unsigned long long c = train_text("fake-device", "cpu-generic", kind, &l3);
        CHECK_MSG(a && a == b, "%s: device training differs from cpu-generic (loss %.9g vs %.9g)",
                  kind ? "transformer" : "lstm+gru", l1, l2);
        CHECK_MSG(a && a == c, "%s: moving from the device to the host mid-way changed the result",
                  kind ? "transformer" : "lstm+gru");
    }
    {
        nmz_device_info di;
        use_fake();
        CHECK_OK(nmz_backend_info(&di));
        CHECK(strcmp(di.backend, "fake-device") == 0);
        test_note("fake device: %zu bytes still held, %zu transfers", di.mem_used, g_fake_moves);
        nmz_backend_select("cpu");
    }
}

/* generation: KV cache = recomputation, and the same text as cpu-generic */
static void test_fake_device_generate(void) {
    char *a[3] = {0}, *b[3] = {0}, *c[3] = {0};
    nmz_net *net = NULL;
    nmz_gen_opts g = nmz_gen_defaults();
    int i;
    if (!use_fake()) return;
    nmz_backend_select("cpu");
    CHECK_OK(nmz_net_load(&net, "tests/data/v3_names_en.nmz"));
    if (!net) return;
    g.length = 30;
    g.seed = 3;
    g.temperature = 0.9f;
    CHECK_OK(nmz_backend_select("cpu-generic"));
    CHECK_OK(nmz_net_generate_batch(net, &g, 3, a, NULL));
    use_fake();
    CHECK_OK(nmz_net_generate_batch(net, &g, 3, b, NULL));
    for (i = 0; i < 3; i++) CHECK_MSG(a[i] && b[i] && strcmp(a[i], b[i]) == 0, "row %d: '%s' vs '%s'", i, a[i], b[i]);
    nmz_net_free(net);
    net = NULL;
    for (i = 0; i < 3; i++) free(a[i]), free(b[i]), a[i] = b[i] = NULL;
    { /* a small Transformer: the cache, a sliding window, rows that finish */
        int V = 12, j;
        int64_t shape[1] = {NMZ_ANY_LENGTH};
        uint32_t cps[12];
        uint64_t counts[12];
        nmz_vocab *v = NULL;
        for (j = 0; j < V; j++) cps[j] = j ? (uint32_t)('a' + j) : '\n', counts[j] = (uint64_t)(j + 1);
        nmz_backend_select("cpu");
        nmz_vocab_create(&v, V, cps, counts, 1);
        nmz_net_create(&net, 1, shape, 4);
        nmz_net_set_vocab(net, v);
        nmz_net_add(net, nmz_layer_embedding(V, 8, NMZ_INIT_AUTO));
        nmz_net_add(net, nmz_layer_posenc(NMZ_POS_LEARNED, 9));
        nmz_net_add(net, nmz_layer_block(2, 0, 0, NMZ_ACT_GELU, 0));
        nmz_net_add(net, nmz_layer_tied_output(V));
        nmz_net_add(net, nmz_layer_activation(NMZ_ACT_SOFTMAX, 0));
        nmz_vocab_free(v);
        g.length = 25;
        g.stop_at_end = 1;
        g.prime = "bcd";
        use_fake();
        CHECK_OK(nmz_net_generate_batch(net, &g, 3, a, NULL));
        g.no_cache = 1;
        CHECK_OK(nmz_net_generate_batch(net, &g, 3, b, NULL));
        g.no_cache = 0;
        CHECK_OK(nmz_backend_select("cpu-generic"));
        CHECK_OK(nmz_net_generate_batch(net, &g, 3, c, NULL));
        for (i = 0; i < 3; i++) {
            CHECK_MSG(a[i] && b[i] && strcmp(a[i], b[i]) == 0, "cache vs no cache, row %d: '%s' vs '%s'", i, a[i], b[i]);
            CHECK_MSG(a[i] && c[i] && strcmp(a[i], c[i]) == 0, "device vs host, row %d: '%s' vs '%s'", i, a[i], c[i]);
            free(a[i]), free(b[i]), free(c[i]);
        }
        nmz_net_free(net);
    }
    nmz_backend_select("cpu");
}

/* a net kept between uses: its device memory given back and its size on the host */
static void test_release_device(void) {
    char *a = NULL, *b = NULL, *c = NULL;
    nmz_net *net = NULL;
    nmz_gen_opts g = nmz_gen_defaults();
    size_t before, held;
    if (!use_fake()) return;
    nmz_backend_select("cpu");
    CHECK_OK(nmz_net_load(&net, "tests/data/v3_names_en.nmz"));
    if (!net) return;
    before = nmz_net_host_bytes(net);
    CHECK_MSG(before >= nmz_net_param_count(net) * sizeof(float), "%zu bytes for %" PRId64 " parameters", before,
              nmz_net_param_count(net));
    CHECK_OK(nmz_net_release_device(net)); /* on the host: nothing to give back */
    g.length = 30;
    g.seed = 5;
    g.temperature = 0.9f;
    CHECK_OK(nmz_backend_select("cpu-generic")); /* the fake device's arithmetic */
    CHECK_OK(nmz_net_generate(net, &g, &a, NULL));
    CHECK(nmz_net_host_bytes(net) >= before); /* activations now */
    held = g_fake_used;
    use_fake();
    CHECK_OK(nmz_net_generate(net, &g, &b, NULL));
    CHECK(g_fake_used > held);
    CHECK_OK(nmz_net_release_device(net));
    CHECK_MSG(g_fake_used == held, "the device holds %zu bytes after the release (%zu before the net used it)",
              g_fake_used, held);
    CHECK_OK(nmz_net_generate(net, &g, &c, NULL)); /* on the device again: uploaded afresh */
    CHECK(a && b && c && strcmp(a, b) == 0 && strcmp(b, c) == 0);
    CHECK_OK(nmz_net_release_device(net));
    { /* inference only (a read model holds no gradients or optimizer state: nothing more goes), the text stays */
        char *d = NULL;
        size_t full = nmz_net_host_bytes(net);
        nmz_tensor x = NMZ_TENSOR_EMPTY, t = NMZ_TENSOR_EMPTY;
        int64_t sh[2] = {1, 3};
        const nmz_tensor *y;
        CHECK_OK(nmz_backend_select("cpu-generic"));
        CHECK_OK(nmz_net_drop_training_state(net));
        CHECK_MSG(nmz_net_host_bytes(net) <= full, "%zu bytes after the drop, %zu before", nmz_net_host_bytes(net), full);
        CHECK_OK(nmz_net_generate(net, &g, &d, NULL));
        CHECK(a && d && strcmp(a, d) == 0);
        use_fake();
        free(d);
        d = NULL;
        CHECK_OK(nmz_net_generate(net, &g, &d, NULL));
        CHECK(a && d && strcmp(a, d) == 0);
        CHECK_OK(nmz_net_release_device(net));
        CHECK_MSG(g_fake_used == held, "the device holds %zu bytes", g_fake_used);
        free(d);
        nmz_backend_select("cpu");
        nmz_tensor_init(&x, 2, sh);
        nmz_tensor_init(&t, 2, sh);
        CHECK_OK(nmz_net_forward(net, &x, &y));
        CHECK_STATUS(nmz_net_backward(net, &t, NULL), NMZ_ERR_STATE);
        CHECK(strstr(nmz_last_error(), "nmz_net_drop_training_state") != NULL);
        CHECK_STATUS(nmz_net_update(net, 0.1f, 0.0f), NMZ_ERR_STATE);
        nmz_tensor_free(&x);
        nmz_tensor_free(&t);
    }
    nmz_backend_select("cpu");
    nmz_net_free(net);
    free(a);
    free(b);
    free(c);
}

/* lazy windows on a device: cut there from the series (window_rows), or on the host and uploaded
 * per batch (without the op), where windows made at once live on the device (resident); the same
 * weights, bit for bit, and the cut on the device moves far less */
static void test_lazy_windows_device(void) {
    FILE *f = fopen(test_path("t_lazy_dev.csv"), "w");
    nmz_table *t = NULL;
    nmz_select sel = nmz_select_defaults();
    nmz_window_opts w = nmz_window_defaults();
    nmz_dataset *a = NULL, *b = NULL;
    nmz_net *nets[4] = {NULL, NULL, NULL, NULL};
    size_t held[4] = {0, 0, 0, 0}, moves[4] = {0, 0, 0, 0};
    int r, k;
    if (!f) return;
    fprintf(f, "a,b,y\n");
    for (r = 0; r < 300; r++) fprintf(f, "%g,%g,%g\n", (double)((r * 13) % 17), (double)((r * 5) % 7) - 3.0, (double)(r % 2));
    fclose(f);
    CHECK_OK(nmz_table_load(&t, test_path("t_lazy_dev.csv"), NULL));
    if (!t || !use_fake()) {
        nmz_table_free(t);
        return;
    }
    sel.inputs = "a,b";
    sel.targets = "y";
    w.window = 10;
    w.scale = NMZ_WSCALE_ZSCORE;
    CHECK_OK(nmz_table_windows(t, &sel, &w, &a));
    w.lazy = 1;
    CHECK_OK(nmz_table_windows(t, &sel, &w, &b));
    /* 0 made at once, 1 lazy cut on the device, 2 lazy cut on the host, 3 lazy cut on the device with the scales
     * kept beforehand (nmz_dataset_window_scales) */
    for (k = 0; k < 4 && a && b; k++) {
        int64_t shape[2] = {10, 2};
        nmz_train_opts *o;
        size_t before = g_fake_used, m0;
        nmz_backend_select("cpu");
        if (k == 3) {
            size_t bytes = nmz_dataset_bytes(b);
            CHECK_OK(nmz_dataset_window_scales(b));
            CHECK(nmz_dataset_bytes(b) == bytes + 16 * (size_t)b->n_samples);
        }
        if (nmz_net_create(&nets[k], 2, shape, 4) != NMZ_OK) break;
        nmz_net_add(nets[k], nmz_layer_flatten());
        nmz_net_add_dense(nets[k], 5, NMZ_ACT_TANH, NMZ_INIT_AUTO);
        nmz_net_add_dense(nets[k], 1, NMZ_ACT_SIGMOID, NMZ_INIT_AUTO);
        nmz_net_set_loss(nets[k], NMZ_LOSS_MSE);
        o = nmz_net_train_config(nets[k]);
        o->max_epochs = 2;
        o->batch_size = 16;
        o->shuffle = 1;
        o->target_loss = 0.0;
        use_fake();
        g_fake.window_rows = k == 2 ? NULL : fake_window_rows;
        nmz_backend_thread_peak_reset();
        m0 = g_fake_moves;
        CHECK_OK(nmz_net_train(nets[k], k ? b : a, NULL, NULL));
        moves[k] = g_fake_moves - m0;
        held[k] = nmz_backend_thread_peak() > before ? nmz_backend_thread_peak() : 0;
        nmz_net_release_device(nets[k]);
    }
    g_fake.window_rows = fake_window_rows;
    if (nets[0] && nets[1] && nets[2] && nets[3]) {
        int i, j, n;
        for (n = 1; n < 4; n++)
            for (i = 0; i < nmz_net_layer_count(nets[0]); i++)
                for (j = 0; j < nmz_layer_param_count(nmz_net_layer(nets[0], i)); j++) {
                    const nmz_tensor *pa = nmz_layer_param_value(nmz_net_layer(nets[0], i), j),
                                     *pb = nmz_layer_param_value(nmz_net_layer(nets[n], i), j);
                    CHECK_MSG(!memcmp(pa->data, pb->data, pa->size * sizeof(float)), "run %d: other weights", n);
                }
        /* the cut on the device: the series once and the order per epoch, as a resident set moves; on the host,
         * every batch's inputs */
        CHECK_MSG(moves[1] <= moves[0] + 8 && moves[2] > moves[1] + 30,
                  "transfers: made at once %zu, cut on the device %zu, on the host %zu", moves[0], moves[1], moves[2]);
        (void)held; /* (the memory saving is measured on a long series by bench/bench_windows.c; this one is 23 KB) */
    }
    nmz_backend_select("cpu");
    nmz_net_free(nets[0]);
    nmz_net_free(nets[1]);
    nmz_net_free(nets[2]);
    nmz_net_free(nets[3]);
    nmz_dataset_free(a);
    nmz_dataset_free(b);
    nmz_table_free(t);
}

/* device memory per thread: this thread's allocations, now and at most since its reset; the
 * fake device's own count agrees; a reset starts from what is held now */
static void test_thread_peak(void) {
    nmz_net *net = NULL;
    nmz_gen_opts g = nmz_gen_defaults();
    char *a = NULL;
    size_t base, fake0, peak;
    if (!use_fake()) return;
    base = nmz_backend_thread_used();
    fake0 = g_fake_used;
    nmz_backend_thread_peak_reset();
    CHECK(nmz_backend_thread_peak() == base);
    nmz_backend_select("cpu");
    CHECK_OK(nmz_net_load(&net, "tests/data/v3_names_en.nmz"));
    if (!net) return;
    use_fake();
    g.length = 20;
    g.seed = 3;
    CHECK_OK(nmz_net_generate(net, &g, &a, NULL));
    CHECK_MSG(nmz_backend_thread_used() - base == g_fake_used - fake0, "this thread holds %zu bytes, the device %zu more",
              nmz_backend_thread_used() - base, g_fake_used - fake0);
    peak = nmz_backend_thread_peak();
    CHECK_MSG(peak - base >= nmz_net_param_count(net) * sizeof(float) && peak >= nmz_backend_thread_used(),
              "peak %zu bytes for %" PRId64 " parameters", peak - base, nmz_net_param_count(net));
    CHECK_OK(nmz_net_release_device(net));
    CHECK(nmz_backend_thread_used() == base && nmz_backend_thread_peak() == peak); /* the peak stays until a reset */
    nmz_backend_thread_peak_reset();
    CHECK(nmz_backend_thread_peak() == base);
    nmz_backend_select("cpu");
    nmz_net_free(net);
    free(a);
}

/* nmz_net_release_device leaves nothing on the device. Two things stayed: the tied output
 * without a bias (GPT-2's head) read its unused bias on the device at every forward pass, and predict's
 * input buffer; on CUDA either kept the context alive through every idle release of a server whose model
 * cache held such a net. */
static void test_release_device_everything(void) {
    nmz_net *net = NULL;
    nmz_gen_opts g = nmz_gen_defaults();
    char *a = NULL, *b = NULL;
    size_t held;
    int V = 12, j;
    int64_t shape[1] = {NMZ_ANY_LENGTH};
    uint32_t cps[12];
    uint64_t counts[12];
    nmz_vocab *v = NULL;
    if (!use_fake()) return;
    held = g_fake_used;
    nmz_backend_select("cpu");
    for (j = 0; j < V; j++) cps[j] = j ? (uint32_t)('a' + j) : '\n', counts[j] = (uint64_t)(j + 1);
    nmz_vocab_create(&v, V, cps, counts, 1);
    nmz_net_create(&net, 1, shape, 4);
    nmz_net_set_vocab(net, v);
    nmz_vocab_free(v);
    nmz_net_add(net, nmz_layer_embedding(V, 8, NMZ_INIT_AUTO));
    nmz_net_add(net, nmz_layer_posenc(NMZ_POS_LEARNED, 9));
    nmz_net_add(net, nmz_layer_block(2, 0, 0, NMZ_ACT_GELU, 0));
    nmz_net_add(net, nmz_layer_tied_output_nobias(V)); /* GPT-2's head */
    nmz_net_add(net, nmz_layer_activation(NMZ_ACT_SOFTMAX, 0));
    g.length = 12;
    g.seed = 4;
    g.prime = "bcd";
    CHECK_OK(nmz_backend_select("cpu-generic"));
    CHECK_OK(nmz_net_generate(net, &g, &a, NULL));
    use_fake();
    CHECK_OK(nmz_net_generate(net, &g, &b, NULL));
    CHECK(g_fake_used > held);
    CHECK_OK(nmz_net_release_device(net));
    CHECK_MSG(g_fake_used == held, "a head without a bias: the device holds %zu bytes after the release (%zu before)",
              g_fake_used, held);
    CHECK(a && b && strcmp(a, b) == 0);
    nmz_backend_select("cpu");
    nmz_net_free(net);
    net = NULL;
    { /* predict: one sample through the net's own input buffer */
        int64_t in[1] = {4};
        float x[4] = {0.1f, -0.2f, 0.3f, 0.05f}, y1[3] = {0}, y2[3] = {0};
        nmz_net_create(&net, 1, in, 7);
        nmz_net_add(net, nmz_layer_dense(8, NMZ_INIT_AUTO));
        nmz_net_add(net, nmz_layer_activation(NMZ_ACT_TANH, 0));
        nmz_net_add(net, nmz_layer_dense(3, NMZ_INIT_AUTO));
        CHECK_OK(nmz_net_build(net));
        CHECK_OK(nmz_backend_select("cpu-generic"));
        CHECK_OK(nmz_net_predict(net, x, y1));
        use_fake();
        CHECK_OK(nmz_net_predict(net, x, y2));
        CHECK(g_fake_used > held);
        CHECK_OK(nmz_net_release_device(net));
        CHECK_MSG(g_fake_used == held, "predict: the device holds %zu bytes after the release (%zu before)", g_fake_used,
                  held);
        CHECK(memcmp(y1, y2, sizeof y1) == 0);
        nmz_backend_select("cpu");
        nmz_net_free(net);
    }
    free(a);
    free(b);
}

/* traced numbers on the device = traced numbers on the host */
static void trace_hash(const nmz_trace_event *ev, void *user) {
    unsigned long long *h = user;
    int i;
    for (i = 0; i < ev->n_items; i++) {
        const nmz_tensor *t = ev->items[i].t;
        int64_t e;
        for (e = 0; t && e < t->size; e++) {
            unsigned u;
            memcpy(&u, &t->data[e], sizeof u);
            *h = (*h ^ u) * 1099511628211ull;
        }
    }
}

static void test_fake_device_trace(void) {
    int k;
    if (!use_fake()) return;
    for (k = 0; k < Z_COUNT; k++) {
        unsigned long long h[2] = {14695981039346656037ull, 14695981039346656037ull};
        int pass;
        for (pass = 0; pass < 2; pass++) {
            model m;
            nmz_train_opts o = nmz_train_defaults();
            nmz_backend_select(pass ? "fake-device" : "cpu-generic");
            if (!make(k, &m)) break;
            o.optimizer = NMZ_OPT_ADAM;
            nmz_net_set_trace(m.net, trace_hash, &h[pass]);
            CHECK_OK(nmz_net_forward_mode(m.net, &m.x, 1, NULL));
            CHECK_OK(nmz_net_backward(m.net, &m.t, NULL));
            CHECK_OK(nmz_net_clip_gradients(m.net, 0.5, NULL, NULL));
            CHECK_OK(nmz_net_optimizer_preview(m.net, &o, 0.01f));
            CHECK_OK(nmz_net_optimizer_step(m.net, &o, 0.01f));
            CHECK_OK(nmz_net_forward(m.net, &m.x, NULL));
            unmake(&m);
        }
        CHECK_MSG(h[0] == h[1], "%s: traced values differ between the host and the device", k_zoo[k]);
    }
    nmz_backend_select("cpu");
}

/* a layer written for v2.0 (it reads ->data, no NMZ_LAYER_BACKEND):
 * y = x · s, one parameter s per feature */
typedef struct scale_layer {
    int64_t n;
    nmz_tensor s, ds;
} scale_layer;

static nmz_status sc_setup(nmz_layer *l, int in_rank, const int64_t *in_shape, int *out_rank, int64_t *out_shape) {
    scale_layer *c = l->self;
    int i;
    c->n = in_shape[in_rank - 1];
    *out_rank = in_rank;
    for (i = 0; i < in_rank; i++) out_shape[i] = in_shape[i];
    if (nmz_tensor_init(&c->s, 1, &c->n) != NMZ_OK) return NMZ_ERR_NOMEM;
    return nmz_tensor_init(&c->ds, 1, &c->n);
}
static nmz_status sc_init(nmz_layer *l, nmz_rng *rng, const nmz_layer *next) {
    scale_layer *c = l->self;
    int64_t i;
    (void)next;
    for (i = 0; i < c->n; i++) c->s.data[i] = (float)(0.5 + nmz_rng_uniform(rng));
    return NMZ_OK;
}
static nmz_status sc_forward(nmz_layer *l, const nmz_tensor *x, nmz_tensor *y, const nmz_ctx *ctx) {
    scale_layer *c = l->self;
    int64_t e;
    (void)ctx;
    for (e = 0; e < x->size; e++) y->data[e] = x->data[e] * c->s.data[e % c->n];
    return NMZ_OK;
}
static nmz_status sc_backward(nmz_layer *l, const nmz_tensor *x, const nmz_tensor *y, const nmz_tensor *dy,
                              nmz_tensor *dx, const nmz_ctx *ctx) {
    scale_layer *c = l->self;
    int64_t e;
    (void)y;
    (void)ctx;
    for (e = 0; e < x->size; e++) {
        c->ds.data[e % c->n] += dy->data[e] * x->data[e];
        if (dx) dx->data[e] = dy->data[e] * c->s.data[e % c->n];
    }
    return NMZ_OK;
}
static int sc_count(const nmz_layer *l) {
    (void)l;
    return 1;
}
static nmz_param sc_param(nmz_layer *l, int i) {
    scale_layer *c = l->self;
    nmz_param p = {"s", &c->s, &c->ds};
    (void)i;
    return p;
}
static nmz_status sc_save(const nmz_layer *l, nmz_writer *w) {
    (void)l;
    (void)w;
    return NMZ_OK;
}
static void sc_describe(const nmz_layer *l, char *buf, size_t n) {
    (void)l;
    snprintf(buf, n, "scale");
}
static void sc_destroy(nmz_layer *l) {
    scale_layer *c = l->self;
    nmz_tensor_free(&c->s);
    nmz_tensor_free(&c->ds);
    free(c);
}
static const nmz_layer_ops k_scale_ops = {"scale", sc_setup, sc_init, sc_forward, sc_backward, sc_count, sc_param,
                                          sc_save, NULL, sc_describe, sc_destroy, NULL, 0, NULL, NULL, NULL};

static void test_host_layer_on_device(void) {
    int pass;
    double loss[2] = {0, 0};
    float w[2] = {0, 0};
    if (!use_fake()) return;
    for (pass = 0; pass < 2; pass++) {
        nmz_net *net = NULL;
        nmz_dataset *ds = NULL;
        nmz_train_opts o = nmz_train_defaults();
        nmz_train_result r;
        int64_t shape[1] = {2};
        static const float x[8] = {0, 0, 0, 1, 1, 0, 1, 1}, y[4] = {0, 1, 1, 0};
        nmz_layer *l = nmz_layer_alloc(&k_scale_ops, calloc(1, sizeof(scale_layer)));
        nmz_backend_select(pass ? "fake-device" : "cpu-generic");
        CHECK_OK(nmz_net_create(&net, 1, shape, 3));
        CHECK_OK(nmz_net_add_dense(net, 4, NMZ_ACT_TANH, NMZ_INIT_AUTO));
        CHECK_OK(nmz_net_add(net, l));
        CHECK_OK(nmz_net_add_dense(net, 1, NMZ_ACT_SIGMOID, NMZ_INIT_AUTO));
        CHECK_OK(nmz_dataset_create(&ds, 4, 2, 1, x, y));
        o.max_epochs = 50;
        o.learning_rate = 0.5f;
        o.batch_size = 2;
        CHECK_OK(nmz_net_train(net, ds, &o, &r));
        loss[pass] = r.loss;
        w[pass] = nmz_layer_param_value(nmz_net_layer(net, 2), 0)->data[3];
        nmz_net_free(net);
        nmz_dataset_free(ds);
    }
    CHECK_MSG(loss[0] == loss[1] && w[0] == w[1], "host layer: %.9g vs %.9g", loss[0], loss[1]);
    nmz_backend_select("cpu");
}

/* out of device memory: a clean error that says what to do, and the
 * device still works afterwards */
static void test_fake_device_oom(void) {
    nmz_net *net = NULL;
    nmz_dataset *ds = NULL;
    nmz_train_opts o = nmz_train_defaults();
    nmz_train_result r;
    int i;
    int64_t shape[1] = {64};
    float *x = malloc(sizeof(float) * 64 * 512), *y = calloc(512 * 4, sizeof(float));
    nmz_status s;
    if (!use_fake() || !x || !y) {
        free(x), free(y);
        return;
    }
    for (i = 0; i < 64 * 512; i++) x[i] = (float)(i % 7) - 3.0f;
    for (i = 0; i < 512; i++) y[i * 4 + i % 4] = 1.0f;
    CHECK_OK(nmz_dataset_create(&ds, 512, 64, 4, x, y));
    CHECK_OK(nmz_net_create(&net, 1, shape, 2));
    CHECK_OK(nmz_net_add_dense(net, 512, NMZ_ACT_RELU, NMZ_INIT_AUTO));
    CHECK_OK(nmz_net_add_dense(net, 4, NMZ_ACT_SOFTMAX, NMZ_INIT_AUTO));
    CHECK_OK(nmz_net_set_loss(net, NMZ_LOSS_CROSS_ENTROPY));
    o.max_epochs = 1;
    o.batch_size = 512;
    o.optimizer = NMZ_OPT_ADAM;
    o.learning_rate = 0.001f;
    g_fake_cap = g_fake_used + 3000000; /* small batches fit, a batch of 512 does not */
    s = nmz_net_train(net, ds, &o, &r);
    CHECK_STATUS(s, NMZ_ERR_NOMEM);
    CHECK(strstr(nmz_last_error(), "batch") != NULL);
    test_note("out of memory: %s", nmz_last_error());
    o.batch_size = 16; /* smaller batches fit */
    CHECK_OK(nmz_net_train(net, ds, &o, &r));
    g_fake_cap = 0;
    nmz_net_free(net);
    nmz_dataset_free(ds);
    free(x);
    free(y);
    nmz_backend_select("cpu");
}

/* the CUDA backend's module (src/internal.h's loader): a module of another ABI is refused with
 * both numbers; a file that is no module cannot be loaded; with no module next to the program "cuda" says
 * what is missing and how to add it; a CUDA build's module (next to the tests) loads. */
const nmz_backend *nmz__cuda_module_open(const char *file, char *why, size_t n);

static void test_cuda_module(void) {
    char why[512];
    const char *fake = getenv("NMZ_TEST_FAKE_MODULE");
    nmz_device_info di;
    nmz_status s;
    if (fake && fake[0]) {
        CHECK(nmz__cuda_module_open(fake, why, sizeof why) == NULL);
        CHECK_MSG(strstr(why, "module ABI") != NULL && strstr(why, "this program needs") != NULL, "%s", why);
        test_note("a module of another ABI: %s", why);
    } else {
        test_note("NMZ_TEST_FAKE_MODULE is not set: the module of another ABI is not tried");
    }
    CHECK(nmz__cuda_module_open("CMakeLists.txt", why, sizeof why) == NULL); /* a text file */
    CHECK_MSG(strstr(why, "cannot be loaded") != NULL, "%s", why);
    s = nmz_backend_query("cuda", &di);
    if (s != NMZ_OK && (strstr(di.note, "no CUDA module") || nmz__cuda_cpu_package(di.note))) {
        /* no module; where NVIDIA's driver is, the package to download first */
        CHECK_MSG(strstr(di.note, nmz_cuda_module_file()) != NULL &&
                      (strstr(di.note, "NeuroMZ CUDA package") != NULL || strstr(di.note, "-cuda.") != NULL),
                  "%s", di.note);
        test_note("no module next to the tests: %s", di.note);
    } else {
        CHECK(strstr(di.note, "module ABI") == NULL); /* the real module, of this ABI */
        test_note("the module: %s", s == NMZ_OK ? di.device : di.note);
    }
}

/* the texts of the module's init when the GPU cannot be used (reasons.c), and which of them are
 * a machine without a GPU ("auto" notes them short) */
static void test_cuda_reasons(void) {
    char *w;
    w = nmz__cuda_why_driver(0, 13050);
    CHECK(w != NULL);
    if (!w) return;
    CHECK_MSG(!strncmp(w, NMZ_CUDA_WHY_NO_DRIVER, strlen(NMZ_CUDA_WHY_NO_DRIVER)) && strstr(w, "CUDA 13 or later") &&
                  nmz__cuda_no_gpu_here(w), "%s", w);
    test_note("no driver: %s", w);
    free(w);
    w = nmz__cuda_why_driver(12080, 13050); /* a CUDA 12.8 driver, this program's CUDA 13.5 */
    CHECK_MSG(w && strstr(w, "supports CUDA 12.8") && strstr(w, "a driver for CUDA 13 or later") &&
                  strstr(w, "update the driver") && !strstr(w, "13.5") && !nmz__cuda_no_gpu_here(w), "%s", w ? w : "");
    test_note("a driver older than CUDA 13: %s", w ? w : "");
    free(w);
    w = nmz__cuda_why_old_gpu("Tesla P100-PCIE-16GB", 6, 0, 75);
    CHECK_MSG(w && strstr(w, "Tesla P100") && strstr(w, "6.0") && strstr(w, "7.5 and newer") && strstr(w, "the CPU") &&
                  !strstr(w, "NMZ_CUDA_ARCHITECTURES") && !nmz__cuda_no_gpu_here(w), "%s", w ? w : "");
    test_note("a GPU older than the code: %s", w ? w : "");
    free(w);
    w = nmz__cuda_why_kernels("GPU X", 13, 0, 1, "unsupported toolchain", 13000, 13050);
    CHECK_MSG(w && strstr(w, "supports CUDA 13.0") && strstr(w, "13.5") && strstr(w, "update the driver"), "%s",
              w ? w : "");
    test_note("PTX the driver cannot compile: %s", w ? w : "");
    free(w);
    w = nmz__cuda_why_kernels("GPU X", 8, 6, 0, "no kernel image", 13000, 13050);
    CHECK_MSG(w && strstr(w, "has no code") && strstr(w, "86"), "%s", w ? w : "");
    free(w);
    w = nmz__cuda_why_kernels("GPU X", 8, 6, 2, "unspecified launch failure", 13000, 13050);
    CHECK_MSG(w && strstr(w, "cannot run") && strstr(w, "unspecified launch failure"), "%s", w ? w : "");
    free(w);
    { /* a GPU's name of any length, whole (2.3.0: the reason was cut at 1,024 bytes, the name at 127) */
        char name[600];
        memset(name, 'G', sizeof name - 1);
        name[sizeof name - 1] = '\0';
        w = nmz__cuda_why_kernels(name, 8, 6, 1, "a long reason of the driver's", 13000, 13050);
        CHECK(w && strstr(w, name) && strstr(w, "update the driver"));
        free(w);
    }
    w = nmz__cuda_why_cpu_package("2.2.0");
    CHECK(w != NULL);
    if (!w) return;
#if defined(_WIN32)
    CHECK_MSG(strstr(w, "download neuromz-2.2.0-windows-x64-cuda.zip to use the GPU") != NULL, "%s", w);
#else
    CHECK_MSG(strstr(w, "download neuromz-2.2.0-linux-x64-cuda.tar.gz to use the GPU") != NULL, "%s", w);
#endif
    CHECK(nmz__cuda_cpu_package(w) && !nmz__cuda_no_gpu_here(w) && !nmz__cuda_cpu_package(NMZ_CUDA_WHY_NO_MODULE ": x"));
    free(w);
    CHECK(nmz__cuda_no_gpu_here(NMZ_CUDA_WHY_NO_MODULE ": x") && nmz__cuda_no_gpu_here(NMZ_CUDA_WHY_NO_DEVICE) &&
          !nmz__cuda_no_gpu_here("cuBLAS (x) is neither ...") && !nmz__cuda_no_gpu_here(NULL));
}

/* a data set of more than 2^24 rows lives on the device for the run, its rows gathered there by integer indices
 * (2.3 before: the indices were floats, so such a set stayed on the host, each batch copied) */
typedef struct resident_seen {
    size_t need, most;
    int batches;
} resident_seen;

static int resident_batch(const nmz_batch_info *info, void *user) {
    resident_seen *r = user;
    (void)info;
    if (g_fake_used > r->most) r->most = g_fake_used;
    r->batches++;
    return 0;
}

static void test_fake_device_rows_2p24(void) {
    const int64_t n = ((int64_t)1 << 24) + 3;
    float *x = malloc((size_t)n * sizeof *x), *y = malloc((size_t)n * sizeof *y);
    nmz_dataset *d = NULL;
    nmz_net *net = NULL;
    int64_t one = 1, i;
    resident_seen seen = {0, 0, 0};
    if (!x || !y) {
        free(x);
        free(y);
        return;
    }
    for (i = 0; i < n; i++) {
        x[i] = (float)(i % 13) / 13.0f;
        y[i] = 0.5f * x[i];
    }
    CHECK_OK(nmz_dataset_create(&d, n, 1, 1, x, y));
    free(x);
    free(y);
    if (!d || !use_fake()) {
        nmz_dataset_free(d);
        nmz_backend_select("cpu");
        return;
    }
    if (nmz_net_create(&net, 1, &one, 3) == NMZ_OK) {
        nmz_train_opts *o;
        nmz_net_add_dense(net, 1, NMZ_ACT_LINEAR, NMZ_INIT_AUTO);
        nmz_net_set_loss(net, NMZ_LOSS_MSE);
        o = nmz_net_train_config(net);
        o->max_epochs = 1;
        o->batch_size = (int64_t)1 << 22;
        o->shuffle = 1;
        o->target_loss = 0.0;
        o->val_fraction = 0.0f;
        o->on_batch = resident_batch;
        o->user = &seen;
        seen.need = (size_t)n * (sizeof(float) + sizeof(float) + sizeof(int64_t)); /* inputs, targets, the order */
        CHECK_OK(nmz_net_train(net, d, o, NULL));
        CHECK_MSG(seen.batches == 5 && seen.most >= seen.need, "%d batches, %zu bytes on the device at most, %zu for the set",
                  seen.batches, seen.most, seen.need);
        nmz_net_release_device(net);
    }
    nmz_net_free(net);
    nmz_dataset_free(d);
    nmz_backend_select("cpu");
}

const test_case backend_tests[] = {{"backend/select_and_info", test_select},
                                   {"backend/cuda_module", test_cuda_module},
                                   {"backend/cuda_reasons", test_cuda_reasons},
                                   {"backend/generic_matches_cpu", test_generic_matches_cpu},
                                   {"backend/fake_device_bits", test_fake_device_bits},
                                   {"backend/fake_device_gradcheck", test_fake_device_gradcheck},
                                   {"backend/fake_device_training", test_fake_device_training},
                                   {"backend/fake_device_generate", test_fake_device_generate},
                                   {"backend/release_device", test_release_device},
                                   {"backend/thread_peak", test_thread_peak},
                                   {"backend/lazy_windows_device", test_lazy_windows_device},
                                   {"backend/release_device_everything", test_release_device_everything},
                                   {"backend/fake_device_trace", test_fake_device_trace},
                                   {"backend/host_layer_on_device", test_host_layer_on_device},
                                   {"backend/fake_device_oom", test_fake_device_oom},
                                   {"backend/fake_device_decoder", test_fake_device_decoder},
                                   {"backend/fake_device_rows_2p24", test_fake_device_rows_2p24},
                                   {NULL, NULL}};
