/* test_explore.c — round 6c: the network explorer's library part. The stages of every layer kind (their names,
 * links, units and sources), weights slices equal to the parameter tensors (and at the edges), the values of one
 * pass equal to what a forward pass gives (a dense + relu net, a Transformer block's parts, recurrent layers, a
 * convolution, a decoder's rmsnorm, rope attention and glu ffn), the refusals in sentences, the file reader equal
 * to the loaded net, and the zero byte in the item lookups and a prime. */
#include "internal.h"
#include "test.h"

#include <stdlib.h>
#include <string.h>

const char *test_path(const char *name);

static void quiet(const char *line, void *user) { (void)line, (void)user; }

static nmz_net *model(int argc, char **argv) {
    nmz_model_env env;
    nmz_net *net = NULL;
    memset(&env, 0, sizeof env);
    env.print = quiet;
    if (nmz_model_new(argc, argv, &env, &net) != NMZ_OK) {
        fprintf(stderr, "  new: %s\n", nmz_last_error());
        return NULL;
    }
    return net;
}

static nmz_stage stage(const nmz_net *net, int s) {
    nmz_stage st;
    memset(&st, 0, sizeof st);
    CHECK_OK(nmz_net_stage(net, s, &st));
    return st;
}

static int find(const nmz_net *net, const char *name) {
    const int s = nmz_net_stage_find(net, name);
    CHECK_MSG(s >= 0, "no stage '%s'", name);
    return s;
}

/* every unit's Input, Z and A of stage s at pos (malloc'd, 3 × units: input | z | a) */
static float *values(nmz_net *net, const int *ids, int64_t n, const nmz_tensor *x, int64_t pos, int s) {
    const nmz_stage st = stage(net, s);
    float *v = calloc((size_t)(3 * st.units), sizeof *v);
    nmz_stage_ask a;
    if (!v) return NULL;
    a.stage = s;
    a.from = 0;
    a.count = st.units;
    a.input = v;
    a.z = v + st.units;
    a.a = v + 2 * st.units;
    CHECK_OK(nmz_net_stage_values(net, ids, n, x, pos, &a, 1));
    return v;
}

/* the whole weights and biases of stage s (malloc'd) */
static float *weights(nmz_net *net, int s, float **bias) {
    const nmz_stage st = stage(net, s);
    const int64_t in = st.links == NMZ_LINKS_ONE_TO_ONE ? 1 : st.inputs;
    float *w = calloc((size_t)(st.units * in * (st.kernel ? st.kernel : 1)) + 1, sizeof *w);
    *bias = calloc((size_t)st.units + 1, sizeof **bias);
    CHECK_OK(nmz_net_stage_weights(net, s, 0, st.units, st.links == NMZ_LINKS_ONE_TO_ONE ? 0 : 0,
                                   st.links == NMZ_LINKS_ONE_TO_ONE ? st.units : st.inputs, w, *bias));
    return w;
}

/* the net's activation i of a forward pass over x from a fresh state (the values' pass leaves none behind: its
 * buffers are the explorer's) */
static const nmz_tensor *act(nmz_net *net, const nmz_tensor *x, int i) {
    static const nmz_tensor none = NMZ_TENSOR_EMPTY;
    const nmz_tensor *t;
    nmz_net_reset_state(net);
    if (nmz_net_forward(net, x, NULL) != NMZ_OK || !(t = nmz_net_activation(net, i))) {
        CHECK_MSG(0, "forward: %s", nmz_last_error());
        return &none;
    }
    return t;
}

/* a row of it at position p (a sequence [1, T, F]) */
static const float *act_row(nmz_net *net, const nmz_tensor *x, int i, int64_t p) {
    const nmz_tensor *t = act(net, x, i);
    return t->rank == 3 ? t->data + (size_t)(p * t->shape[2]) : t->data;
}

static double worst_diff(const float *a, const float *b, int64_t n) {
    double w = 0;
    int64_t i;
    for (i = 0; i < n; i++) {
        const double d = fabs((double)a[i] - (double)b[i]) / (1.0 + fabs((double)b[i]));
        if (d > w || d != d) w = d != d ? 1e9 : d;
    }
    return w;
}

/* out[j] = Σ_i in[i]·w[j][i] + b[j] */
static void affine(const float *in, const float *w, const float *b, int64_t units, int64_t inputs, float *out) {
    int64_t i, j;
    for (j = 0; j < units; j++) {
        double s = b ? b[j] : 0.0;
        for (i = 0; i < inputs; i++) s += (double)in[i] * w[j * inputs + i];
        out[j] = (float)s;
    }
}

static double sigm(double z) { return 1.0 / (1.0 + exp(-z)); }

/* ------------------------------------------------------------------------------------------------ the stages */

static void check_list(const nmz_net *net, const char *what) {
    const int n = nmz_net_stage_count(net);
    int i, k;
    CHECK_MSG(n > 0, "%s: no stages", what);
    for (i = 0; i < n; i++) {
        const nmz_stage s = stage(net, i);
        CHECK_MSG(s.units > 0 && s.inputs > 0, "%s: stage %d '%s' has %" PRId64 " units of %" PRId64, what, i, s.name,
                  s.units, s.inputs);
        CHECK_MSG(s.source >= -1 && s.source < n && s.source != i, "%s: stage %d's source %d", what, i, s.source);
        CHECK((s.links == NMZ_LINKS_NONE) == (s.kernel == 0));
        CHECK(nmz_net_stage_find(net, s.name) == i);
        for (k = 0; k < i; k++) CHECK_MSG(strcmp(stage(net, k).name, s.name) != 0, "%s: two stages '%s'", what, s.name);
    }
    CHECK_STATUS(nmz_net_stage(net, n, NULL), NMZ_ERR_ARG);
    {
        nmz_stage st;
        CHECK_STATUS(nmz_net_stage(net, n, &st), NMZ_ERR_ARG);
        CHECK(strstr(nmz_last_error(), "there is no stage") != NULL);
        CHECK_STATUS(nmz_net_stage(net, -1, &st), NMZ_ERR_ARG);
    }
}

static void test_stage_lists(void) {
    char *a[] = {"text", "8", "16:embed", "16:heads=2", "96:out", "--vocab", "ascii", "--seed", "3"};
    static const char *const block[] = {"block 1 \xC2\xB7 ln1", "block 1 \xC2\xB7 attention q", "block 1 \xC2\xB7 attention k",
                                        "block 1 \xC2\xB7 attention v", "block 1 \xC2\xB7 attention context",
                                        "block 1 \xC2\xB7 attention output", "block 1 \xC2\xB7 attention + input",
                                        "block 1 \xC2\xB7 ln2", "block 1 \xC2\xB7 ffn hidden", "block 1 \xC2\xB7 ffn output",
                                        "block 1 \xC2\xB7 output"};
    nmz_net *net = model(9, a);
    int i, s;
    if (!net) return;
    check_list(net, "transformer");
    s = find(net, "layer 1 \xC2\xB7 embedding");
    CHECK(stage(net, s).links == NMZ_LINKS_TABLE && stage(net, s).inputs == 96 && stage(net, s).units == 16 &&
          stage(net, s).source == -1);
    for (i = 0; i < 11; i++) CHECK(nmz_net_stage_find(net, block[i]) == s + 2 + i);
    s = find(net, "block 1 \xC2\xB7 ffn hidden");
    CHECK(stage(net, s).units == 64 && stage(net, s).inputs == 16 && stage(net, s).activation == NMZ_ACT_GELU &&
          !strcmp(stage(net, s).act_name, "gelu") && stage(net, s).has_bias);
    s = find(net, "block 1 \xC2\xB7 attention context");
    CHECK(stage(net, s).links == NMZ_LINKS_NONE && stage(net, s).source == find(net, "block 1 \xC2\xB7 attention v"));
    s = find(net, "block 1 \xC2\xB7 ln1");
    CHECK(stage(net, s).links == NMZ_LINKS_ONE_TO_ONE && stage(net, s).kernel == 1 && stage(net, s).has_bias);
    s = find(net, "layer 5 \xC2\xB7 tied output + softmax");
    CHECK(stage(net, s).units == 96 && stage(net, s).activation == NMZ_ACT_SOFTMAX && stage(net, s).layer == 4);
    CHECK(nmz_net_stage_count(net) == 15);
    nmz_net_free(net);
    {
        char *b[] = {"1x8x8", "4:conv:k=3:relu", "4:pool:k=2", "10:softmax", "--seed", "2"};
        if ((net = model(6, b)) != NULL) {
            check_list(net, "conv");
            s = find(net, "layer 1 \xC2\xB7 conv2d + relu");
            CHECK(stage(net, s).links == NMZ_LINKS_KERNEL && stage(net, s).kernel == 9 && stage(net, s).units == 4 &&
                  stage(net, s).inputs == 1);
            CHECK(stage(net, find(net, "layer 3 \xC2\xB7 max pool")).source == s);
            find(net, "layer 4 \xC2\xB7 flatten");
            nmz_net_free(net);
        }
    }
    {
        char *b[] = {"text", "16", "8:embed", "16:lstm", "12:gru", "10:rnn", "96:out", "--vocab", "ascii"};
        if ((net = model(9, b)) != NULL) {
            check_list(net, "recurrent");
            s = find(net, "layer 2 \xC2\xB7 lstm gates");
            CHECK(stage(net, s).units == 64 && stage(net, s).inputs == 8 && !strcmp(stage(net, s).act_name, "gates"));
            CHECK(stage(net, find(net, "layer 2 \xC2\xB7 lstm")).source == s);
            CHECK(stage(net, find(net, "layer 2 \xC2\xB7 lstm recurrent")).source == find(net, "layer 2 \xC2\xB7 lstm"));
            CHECK(stage(net, find(net, "layer 3 \xC2\xB7 gru gates")).source == find(net, "layer 2 \xC2\xB7 lstm"));
            CHECK(stage(net, find(net, "layer 4 \xC2\xB7 rnn")).activation == NMZ_ACT_TANH);
            find(net, "layer 4 \xC2\xB7 rnn recurrent");
            nmz_net_free(net);
        }
    }
    {
        char *b[] = {"join( image 1x4x4 8:patch:k=2 + text 6 8:embed )", "8:attn=prefix", "96:out"};
        if ((net = model(3, b)) != NULL) {
            check_list(net, "join");
            find(net, "layer 1 \xC2\xB7 join");
            CHECK(stage(net, find(net, "layer 1 \xC2\xB7 branch 1 \xC2\xB7 part 1 \xC2\xB7 patches")).source == -1);
            nmz_net_free(net);
        }
    }
    { /* the layers a spec does not make: dropout, batchnorm, last_step, time_mean, residual parts */
        int64_t in[2] = {NMZ_ANY_LENGTH, 3};
        nmz_layer *parts[2];
        CHECK_OK(nmz_net_create(&net, 2, in, 5));
        parts[0] = nmz_layer_dense(3, NMZ_INIT_AUTO);
        parts[1] = nmz_layer_activation(NMZ_ACT_TANH, 0);
        CHECK_OK(nmz_net_add(net, nmz_layer_dense(6, NMZ_INIT_AUTO)));
        CHECK_OK(nmz_net_add(net, nmz_layer_batchnorm(0.1f, 1e-5f)));
        CHECK_OK(nmz_net_add(net, nmz_layer_dropout(0.2f)));
        CHECK_OK(nmz_net_add(net, nmz_layer_activation(NMZ_ACT_RELU, 0)));
        CHECK_OK(nmz_net_add(net, nmz_layer_dense(3, NMZ_INIT_AUTO)));
        CHECK_OK(nmz_net_add(net, nmz_layer_residual(2, parts)));
        CHECK_OK(nmz_net_add(net, nmz_layer_time_mean()));
        CHECK_OK(nmz_net_add(net, nmz_layer_dense(2, NMZ_INIT_AUTO)));
        check_list(net, "misc");
        CHECK(stage(net, find(net, "layer 2 \xC2\xB7 batchnorm")).links == NMZ_LINKS_ONE_TO_ONE);
        find(net, "layer 3 \xC2\xB7 dropout");
        CHECK(stage(net, find(net, "layer 4 \xC2\xB7 relu")).activation == NMZ_ACT_RELU); /* after a batchnorm: its own */
        s = find(net, "layer 6 \xC2\xB7 part 1 \xC2\xB7 dense + tanh");
        CHECK(stage(net, s).source == find(net, "layer 5 \xC2\xB7 dense"));
        CHECK(stage(net, find(net, "layer 6 \xC2\xB7 residual add")).source == s);
        find(net, "layer 7 \xC2\xB7 time mean");
        nmz_net_free(net);
    }
}

/* ---------------------------------------------------------------------------------------------- the weights */

static void test_weights_equal_params(void) {
    char *a[] = {"text", "8", "16:embed", "16:heads=2", "96:out", "--vocab", "ascii", "--seed", "3"};
    nmz_net *net = model(9, a);
    float *w, *b;
    int s, i, j;
    if (!net) return;
    { /* the embedding: line t→j is W[t][j] */
        const nmz_tensor *W = nmz_layer_param_value(nmz_net_layer(net, 0), 0);
        s = find(net, "layer 1 \xC2\xB7 embedding");
        w = weights(net, s, &b);
        for (j = 0, i = 0; j < 16; j++) {
            int t;
            for (t = 0; t < 96; t++) i += w[j * 96 + t] != W->data[t * 16 + j];
        }
        CHECK(i == 0);
        free(w);
        free(b);
    }
    { /* attention k: W_qkv's middle columns and b_qkv's */
        nmz_layer *blk = nmz_net_layer(net, 2);
        const nmz_tensor *W = nmz_layer_param_value(blk, 2), *B = nmz_layer_param_value(blk, 3);
        int bad = 0;
        CHECK(!strcmp(nmz_layer_param_name(blk, 2), "attn.W_qkv"));
        s = find(net, "block 1 \xC2\xB7 attention k");
        w = weights(net, s, &b);
        for (j = 0; j < 16; j++) {
            for (i = 0; i < 16; i++) bad += w[j * 16 + i] != W->data[i * 48 + 16 + j];
            bad += b[j] != B->data[16 + j];
        }
        CHECK(bad == 0);
        free(w);
        free(b);
        /* ffn output: W2 [64, 16] */
        W = nmz_layer_param_value(blk, 10);
        B = nmz_layer_param_value(blk, 11);
        s = find(net, "block 1 \xC2\xB7 ffn output");
        w = weights(net, s, &b);
        for (j = 0, bad = 0; j < 16; j++) {
            for (i = 0; i < 64; i++) bad += w[j * 64 + i] != W->data[i * 16 + j];
            bad += b[j] != B->data[j];
        }
        CHECK(bad == 0);
        free(w);
        free(b);
        /* ln2: its gains and biases */
        W = nmz_layer_param_value(blk, 6);
        B = nmz_layer_param_value(blk, 7);
        s = find(net, "block 1 \xC2\xB7 ln2");
        w = weights(net, s, &b);
        CHECK(!memcmp(w, W->data, 16 * sizeof *w) && !memcmp(b, B->data, 16 * sizeof *b));
        free(w);
        free(b);
    }
    { /* the tied output: line i→j is E[j][i] */
        const nmz_tensor *E = nmz_layer_param_value(nmz_net_layer(net, 0), 0);
        int bad = 0;
        s = find(net, "layer 5 \xC2\xB7 tied output + softmax");
        w = weights(net, s, &b);
        for (j = 0; j < 96; j++)
            for (i = 0; i < 16; i++) bad += w[j * 16 + i] != E->data[j * 16 + i];
        CHECK(bad == 0);
        free(w);
        free(b);
    }
    { /* the edges: the last unit and source unit, empty slices, one past the end refused */
        float one = 0, bias = 7;
        const nmz_tensor *W = nmz_layer_param_value(nmz_net_layer(net, 2), 8); /* ffn.W1 [16, 64] */
        s = find(net, "block 1 \xC2\xB7 ffn hidden");
        CHECK_OK(nmz_net_stage_weights(net, s, 63, 1, 15, 1, &one, &bias));
        CHECK(one == W->data[15 * 64 + 63]);
        CHECK(bias == nmz_layer_param_value(nmz_net_layer(net, 2), 9)->data[63]);
        CHECK_OK(nmz_net_stage_weights(net, s, 64, 0, 16, 0, &one, NULL));
        CHECK_OK(nmz_net_stage_weights(net, s, 0, 0, 0, 0, NULL, NULL));
        CHECK_STATUS(nmz_net_stage_weights(net, s, 63, 2, 0, 1, NULL, NULL), NMZ_ERR_ARG);
        CHECK(strstr(nmz_last_error(), "outside stage 'block 1 \xC2\xB7 ffn hidden', which has 64 units") != NULL);
        CHECK_STATUS(nmz_net_stage_weights(net, s, 0, 1, 16, 1, NULL, NULL), NMZ_ERR_ARG);
        CHECK(strstr(nmz_last_error(), "16 source units") != NULL);
        CHECK_STATUS(nmz_net_stage_weights(net, s, -1, 1, 0, 1, NULL, NULL), NMZ_ERR_ARG);
        CHECK_STATUS(nmz_net_stage_weights(net, s, 0, -1, 0, 1, NULL, NULL), NMZ_ERR_ARG);
        CHECK_STATUS(nmz_net_stage_weights(net, 99, 0, 1, 0, 1, NULL, NULL), NMZ_ERR_ARG);
        s = find(net, "block 1 \xC2\xB7 ln1"); /* one to one: the same units only */
        CHECK_STATUS(nmz_net_stage_weights(net, s, 2, 3, 0, 3, NULL, NULL), NMZ_ERR_ARG);
        CHECK_OK(nmz_net_stage_weights(net, s, 13, 3, 13, 3, NULL, NULL));
        s = find(net, "block 1 \xC2\xB7 output"); /* no weights: the biases are zeros */
        bias = 5;
        CHECK_OK(nmz_net_stage_weights(net, s, 3, 1, 0, 16, &one, &bias));
        CHECK(bias == 0.0f);
    }
    nmz_net_free(net);
    { /* a convolution's kernels: W [F, C, KH, KW] */
        char *c[] = {"2x6x6", "3:conv:k=3:relu", "4", "--seed", "2"};
        nmz_net *cn = model(5, c);
        if (cn) {
            const nmz_tensor *W = nmz_layer_param_value(nmz_net_layer(cn, 0), 0);
            float k[2 * 2 * 9];
            int bad = 0;
            s = find(cn, "layer 1 \xC2\xB7 conv2d + relu");
            CHECK(stage(cn, s).kernel == 9 && stage(cn, s).inputs == 2);
            CHECK_OK(nmz_net_stage_weights(cn, s, 1, 2, 0, 2, k, NULL)); /* filters 1, 2 of both channels */
            for (j = 0; j < 2; j++)
                for (i = 0; i < 18; i++) bad += k[j * 18 + i] != W->data[(1 + j) * 18 + i];
            CHECK(bad == 0);
            CHECK_OK(nmz_net_stage_weights(cn, s, 2, 1, 1, 1, k, NULL)); /* filter 2, channel 1 */
            CHECK(!memcmp(k, W->data + 2 * 18 + 9, 9 * sizeof *k));
            nmz_net_free(cn);
        }
    }
    { /* the recurrent weights: W_h [H, 4H] */
        char *r[] = {"text", "8", "6:embed", "5:lstm", "96:out", "--vocab", "ascii"};
        nmz_net *rn = model(7, r);
        if (rn) {
            const nmz_tensor *Wh = nmz_layer_param_value(nmz_net_layer(rn, 1), 1);
            int bad = 0;
            s = find(rn, "layer 2 \xC2\xB7 lstm recurrent");
            w = weights(rn, s, &b);
            CHECK(stage(rn, s).units == 20 && stage(rn, s).inputs == 5 && !stage(rn, s).has_bias);
            for (j = 0; j < 20; j++)
                for (i = 0; i < 5; i++) bad += w[j * 5 + i] != Wh->data[i * 20 + j];
            CHECK(bad == 0);
            free(w);
            free(b);
            nmz_net_free(rn);
        }
    }
}

/* ----------------------------------------------------------------------------------------------- the values */

static void test_values_dense_relu(void) {
    int64_t in[1] = {4}, sh[2] = {1, 4};
    nmz_net *net = NULL;
    nmz_tensor x = NMZ_TENSOR_EMPTY;
    float *v, *w, *b, ref[5];
    int j;
    CHECK_OK(nmz_net_create(&net, 1, in, 11));
    CHECK_OK(nmz_net_add_dense(net, 5, NMZ_ACT_RELU, NMZ_INIT_AUTO));
    CHECK_OK(nmz_net_add_dense(net, 3, NMZ_ACT_SOFTMAX, NMZ_INIT_AUTO));
    CHECK_OK(nmz_net_build(net));
    CHECK(nmz_net_stage_count(net) == 2);
    CHECK_OK(nmz_tensor_init(&x, 2, sh));
    x.data[0] = 0.5f, x.data[1] = -1.25f, x.data[2] = 2.0f, x.data[3] = 0.75f;
    { /* a bias that makes some units negative, so relu cuts them */
        nmz_tensor *B = nmz_layer_param_value(nmz_net_layer(net, 0), 1);
        for (j = 0; j < 5; j++) B->data[j] = j % 2 ? -3.0f : 0.5f;
    }
    v = values(net, NULL, 0, &x, -1, 0);
    w = weights(net, 0, &b);
    affine(x.data, w, b, 5, 4, ref);
    CHECK(worst_diff(v + 5, ref, 5) < 1e-5);                          /* Z = x·W + b */
    CHECK(worst_diff(v + 5, act(net, &x, 0)->data, 5) < 1e-5); /* ... as the forward pass's */
    CHECK(worst_diff(v + 10, act(net, &x, 1)->data, 5) < 1e-6); /* A = relu(Z) */
    for (j = 0; j < 5; j++) {
        CHECK_NEAR(v[j], v[5 + j] - b[j], 1e-6); /* Input = Σ w·x */
        CHECK(v[10 + j] == (v[5 + j] > 0 ? v[5 + j] : 0.0f));
    }
    free(v);
    free(w);
    free(b);
    v = values(net, NULL, 0, &x, 0, 1);
    CHECK(worst_diff(v + 3, act(net, &x, 2)->data, 3) < 1e-5);
    CHECK(worst_diff(v + 6, act(net, &x, 3)->data, 3) < 1e-5); /* the softmax's output */
    free(v);
    { /* a slice of units, only its A */
        float a2[2] = {9, 9};
        nmz_stage_ask ask = {0, 3, 2, NULL, NULL, a2};
        CHECK_OK(nmz_net_stage_values(net, NULL, 0, &x, 0, &ask, 1));
        CHECK_NEAR(a2[0], act(net, &x, 1)->data[3], 1e-6);
        CHECK_NEAR(a2[1], act(net, &x, 1)->data[4], 1e-6);
        ask.count = 3; /* one past the end */
        CHECK_STATUS(nmz_net_stage_values(net, NULL, 0, &x, 0, &ask, 1), NMZ_ERR_ARG);
        CHECK(strstr(nmz_last_error(), "unit 3 to 5 is outside stage 'layer 1 \xC2\xB7 dense + relu', which has 5 units") != NULL);
        ask.count = 2;
        ask.stage = 2;
        CHECK_STATUS(nmz_net_stage_values(net, NULL, 0, &x, 0, &ask, 1), NMZ_ERR_ARG);
        CHECK(strstr(nmz_last_error(), "there is no stage 2") != NULL);
        CHECK_STATUS(nmz_net_stage_values(net, NULL, 0, NULL, 0, &ask, 1), NMZ_ERR_ARG);
    }
    nmz_tensor_free(&x);
    nmz_net_free(net);
}

static const int k_ids[7] = {40, 69, 76, 76, 79, 0, 87}; /* (ids of the ascii vocabulary) */

static void test_values_transformer(void) {
    char *a[] = {"text", "8", "16:embed", "16:heads=2", "96:out", "--vocab", "ascii", "--seed", "3"};
    nmz_net *net = model(9, a);
    nmz_tensor x = NMZ_TENSOR_EMPTY;
    int64_t sh[2] = {1, 7}, p;
    float *ln1, *q, *ctx, *out, *add1, *ln2, *hid, *fo, *bo, *w, *b, ref[96];
    int j;
    if (!net) return;
    CHECK_OK(nmz_tensor_init(&x, 2, sh));
    for (j = 0; j < 7; j++) x.data[j] = (float)k_ids[j];
    CHECK_OK(nmz_net_forward(net, &x, NULL));
    for (p = 0; p < 7; p += 3) {
        const int s0 = find(net, "block 1 \xC2\xB7 ln1");
        float *e = values(net, k_ids, 7, NULL, p, 0), *pe = values(net, k_ids, 7, NULL, p, 1);
        CHECK(worst_diff(e + 32, act_row(net, &x, 0, p), 16) < 1e-6);   /* the embedding's row */
        CHECK(worst_diff(pe, act_row(net, &x, 0, p), 16) < 1e-6);       /* posenc: Input = x */
        CHECK(worst_diff(pe + 32, act_row(net, &x, 1, p), 16) < 1e-6);  /* A = x + P[t] */
        ln1 = values(net, k_ids, 7, NULL, p, s0);
        w = weights(net, s0, &b);
        for (j = 0; j < 16; j++) CHECK_NEAR(ln1[j] * w[j] + b[j], ln1[16 + j], 1e-5); /* Z = g·x̂ + b */
        free(w), free(b);
        q = values(net, k_ids, 7, NULL, p, s0 + 1);
        w = weights(net, s0 + 1, &b);
        affine(ln1 + 16, w, b, 16, 16, ref);
        CHECK(worst_diff(q + 16, ref, 16) < 1e-5); /* q = ln1·W_q + b_q */
        for (j = 0; j < 16; j++) CHECK_NEAR(q[j], q[16 + j] - b[j], 1e-5);
        free(w), free(b);
        ctx = values(net, k_ids, 7, NULL, p, s0 + 4);
        out = values(net, k_ids, 7, NULL, p, s0 + 5);
        w = weights(net, s0 + 5, &b);
        affine(ctx + 16, w, b, 16, 16, ref);
        CHECK(worst_diff(out + 16, ref, 16) < 1e-5); /* output = context·W_o + b_o */
        free(w), free(b);
        add1 = values(net, k_ids, 7, NULL, p, s0 + 6);
        CHECK(worst_diff(add1, out + 16, 16) < 1e-6); /* Input = the attention's output */
        for (j = 0; j < 16; j++) CHECK_NEAR(add1[16 + j], act_row(net, &x, 1, p)[j] + out[16 + j], 1e-5);
        ln2 = values(net, k_ids, 7, NULL, p, s0 + 7);
        hid = values(net, k_ids, 7, NULL, p, s0 + 8);
        w = weights(net, s0 + 8, &b);
        affine(ln2 + 16, w, b, 64, 16, ref);
        CHECK(worst_diff(hid + 64, ref, 64) < 1e-5);
        for (j = 0; j < 64; j++) {
            const double z = hid[64 + j];
            CHECK_NEAR(hid[128 + j], 0.5 * z * (1.0 + erf(z / sqrt(2.0))), 1e-5); /* A = gelu(Z) */
        }
        free(w), free(b);
        fo = values(net, k_ids, 7, NULL, p, s0 + 9);
        w = weights(net, s0 + 9, &b);
        affine(hid + 128, w, b, 16, 64, ref);
        CHECK(worst_diff(fo + 16, ref, 16) < 1e-5);
        free(w), free(b);
        bo = values(net, k_ids, 7, NULL, p, s0 + 10);
        for (j = 0; j < 16; j++) CHECK_NEAR(bo[16 + j], add1[16 + j] + fo[16 + j], 1e-5);
        CHECK(worst_diff(bo + 32, act_row(net, &x, 2, p), 16) < 1e-4); /* the block's output, as the forward pass's */
        { /* the head: as the forward pass's logits and probabilities */
            float *head = values(net, k_ids, 7, NULL, p, s0 + 12);
            CHECK(worst_diff(head + 96, act_row(net, &x, 4, p), 96) < 1e-4);
            CHECK(worst_diff(head + 192, act_row(net, &x, 5, p), 96) < 1e-4);
            free(head);
        }
        free(e), free(pe), free(ln1), free(q), free(ctx), free(out), free(add1), free(ln2), free(hid), free(fo), free(bo);
    }
    { /* several asks in one pass, -1 the last position */
        float z1[4], a2[4];
        nmz_stage_ask asks[2] = {{3, 2, 4, NULL, z1, NULL}, {12, 0, 4, NULL, NULL, a2}};
        CHECK_OK(nmz_net_stage_values(net, k_ids, 7, NULL, -1, asks, 2));
        CHECK(worst_diff(a2, act_row(net, &x, 2, 6), 4) < 1e-4);
        /* refusals: past the text, below -1, an id outside the vocabulary, no text */
        CHECK_STATUS(nmz_net_stage_values(net, k_ids, 7, NULL, 7, asks, 2), NMZ_ERR_ARG);
        CHECK(strstr(nmz_last_error(), "position 7 is outside the text, which has 7 characters") != NULL);
        CHECK_STATUS(nmz_net_stage_values(net, k_ids, 7, NULL, -2, asks, 2), NMZ_ERR_ARG);
        {
            int bad[2] = {3, 96};
            CHECK_STATUS(nmz_net_stage_values(net, bad, 2, NULL, 0, asks, 2), NMZ_ERR_ARG);
            CHECK(strstr(nmz_last_error(), "character 96 (at position 1)") != NULL);
        }
        CHECK_STATUS(nmz_net_stage_values(net, k_ids, 0, NULL, 0, asks, 2), NMZ_ERR_ARG);
    }
    { /* a text longer than the window (8): the last 8 are read; a position before them is refused */
        int ids[12], k;
        float z[16], zr[16];
        nmz_tensor xw = NMZ_TENSOR_EMPTY;
        int64_t s2[2] = {1, 8};
        nmz_stage_ask ask = {12, 0, 16, NULL, z, NULL};
        for (k = 0; k < 12; k++) ids[k] = (k * 7 + 3) % 96;
        CHECK_STATUS(nmz_net_stage_values(net, ids, 12, NULL, 3, &ask, 1), NMZ_ERR_ARG);
        CHECK(strstr(nmz_last_error(), "position 3 is before the model's window: it reads the last 8 of the text's 12 characters (positions 4 to 11)") != NULL);
        CHECK_OK(nmz_net_stage_values(net, ids, 12, NULL, 6, &ask, 1));
        CHECK_OK(nmz_tensor_init(&xw, 2, s2));
        for (k = 0; k < 8; k++) xw.data[k] = (float)ids[4 + k];
        memcpy(zr, act_row(net, &xw, 2, 2), sizeof zr);
        CHECK(worst_diff(z, zr, 16) < 1e-4);
        nmz_tensor_free(&xw);
    }
    nmz_tensor_free(&x);
    nmz_net_free(net);
}

static void test_values_recurrent(void) {
    char *a[] = {"text", "16", "6:embed", "5:lstm", "4:gru", "3:rnn", "96:out", "--vocab", "ascii", "--seed", "9"};
    nmz_net *net = model(11, a);
    nmz_tensor x = NMZ_TENSOR_EMPTY;
    int64_t sh[2] = {1, 7}, p;
    int j;
    if (!net) return;
    CHECK_OK(nmz_tensor_init(&x, 2, sh));
    for (j = 0; j < 7; j++) x.data[j] = (float)k_ids[j];
    CHECK_OK(nmz_net_forward(net, &x, NULL));
    for (p = 0; p < 7; p += 2) {
        const int g = find(net, "layer 2 \xC2\xB7 lstm gates");
        float *gv = values(net, k_ids, 7, NULL, p, g), *hv = values(net, k_ids, 7, NULL, p, g + 1),
              *rv = values(net, k_ids, 7, NULL, p, g + 2), *emb = values(net, k_ids, 7, NULL, p, 0), *w, *b, ref[20];
        float *hprev = p ? values(net, k_ids, 7, NULL, p - 1, g + 1) : NULL;
        w = weights(net, g, &b);
        affine(emb + 12, w, NULL, 20, 6, ref);
        CHECK(worst_diff(gv, ref, 20) < 1e-5); /* Input = x_t·W_x */
        for (j = 0; j < 20; j++) {
            CHECK_NEAR(gv[20 + j], gv[j] + rv[j] + b[j], 1e-5); /* Z = Input + h_{t−1}·W_h + b */
            CHECK_NEAR(gv[40 + j], j >= 10 && j < 15 ? tanh(gv[20 + j]) : sigm(gv[20 + j]), 1e-5);
        }
        free(w), free(b);
        w = weights(net, g + 2, &b);
        if (hprev) {
            affine(hprev + 10, w, NULL, 20, 5, ref);
            CHECK(worst_diff(rv, ref, 20) < 1e-5);
        } else {
            for (j = 0; j < 20; j++) CHECK(rv[j] == 0.0f);
        }
        free(w), free(b);
        CHECK(worst_diff(hv + 10, act_row(net, &x, 1, p), 5) < 1e-5); /* A = h_t, as the forward pass's */
        for (j = 0; j < 5; j++) {
            CHECK_NEAR(hv[10 + j], gv[40 + 15 + j] * tanh(hv[5 + j]), 1e-5);      /* h = o·tanh(c) */
            CHECK_NEAR(hv[5 + j], gv[40 + 5 + j] * hv[j] + gv[40 + j] * gv[40 + 10 + j], 1e-5); /* c = f·c' + i·g */
        }
        free(gv), free(hv), free(rv), free(emb), free(hprev);
    }
    for (p = 0; p < 7; p += 3) { /* the gru: h = z·h' + (1 − z)·h~; the rnn: A = tanh(Z) */
        const int g = find(net, "layer 3 \xC2\xB7 gru gates"), r = find(net, "layer 4 \xC2\xB7 rnn");
        float *gv = values(net, k_ids, 7, NULL, p, g), *hv = values(net, k_ids, 7, NULL, p, g + 1),
              *rv = values(net, k_ids, 7, NULL, p, g + 2), *w, *b, *rn = values(net, k_ids, 7, NULL, p, r);
        w = weights(net, g, &b);
        for (j = 0; j < 12; j++) {
            CHECK_NEAR(gv[12 + j], gv[j] + rv[j] + b[j], 1e-5);
            CHECK_NEAR(gv[24 + j], j >= 8 ? tanh(gv[12 + j]) : sigm(gv[12 + j]), 1e-5);
        }
        for (j = 0; j < 4; j++) CHECK_NEAR(hv[4 + j], gv[24 + j] * hv[j] + (1 - gv[24 + j]) * gv[24 + 8 + j], 1e-5);
        CHECK(worst_diff(hv + 8, act_row(net, &x, 2, p), 4) < 1e-5);
        for (j = 0; j < 3; j++) CHECK_NEAR(rn[6 + j], tanh(rn[3 + j]), 1e-5);
        CHECK(worst_diff(rn + 6, act_row(net, &x, 3, p), 3) < 1e-5);
        free(w), free(b), free(gv), free(hv), free(rv), free(rn);
    }
    nmz_tensor_free(&x);
    nmz_net_free(net);
}

static void test_values_conv(void) {
    char *c[] = {"1x6x6", "3:conv:k=3:relu", "3:pool:k=2", "4:softmax", "--seed", "4", "--normalize", "none"};
    nmz_net *net = model(8, c);
    nmz_tensor x = NMZ_TENSOR_EMPTY;
    int64_t sh[4] = {1, 1, 6, 6}, p;
    int j;
    if (!net) return;
    CHECK_OK(nmz_tensor_init(&x, 4, sh));
    for (j = 0; j < 36; j++) x.data[j] = (float)((j * 37 % 11) - 5) / 5.0f;
    CHECK_OK(nmz_net_forward(net, &x, NULL));
    {
        const int64_t HW = act(net, &x, 0)->shape[2] * act(net, &x, 0)->shape[3], PW = act(net, &x, 2)->shape[2] * act(net, &x, 2)->shape[3];
        for (p = 0; p < HW; p += 5) { /* the map's pixels */
            float *cv = values(net, NULL, 0, &x, p, 0), *pv = values(net, NULL, 0, &x, p % PW, 1);
            const nmz_tensor *z = act(net, &x, 0), *a = act(net, &x, 1), *pl = act(net, &x, 2);
            for (j = 0; j < 3; j++) {
                CHECK_NEAR(cv[3 + j], z->data[j * HW + p], 1e-5);
                CHECK_NEAR(cv[6 + j], a->data[j * HW + p], 1e-6);
                CHECK_NEAR(pv[6 + j], pl->data[j * PW + p % PW], 1e-6);
            }
            free(cv), free(pv);
        }
        {
            float *head = values(net, NULL, 0, &x, 0, 3), *any = values(net, NULL, 0, &x, 7, 3);
            CHECK(worst_diff(head + 8, act(net, &x, 5)->data, 4) < 1e-5);
            CHECK(!memcmp(head, any, 12 * sizeof *head)); /* a vector: its one position whatever pos */
            free(head), free(any);
        }
        {
            float z[3];
            char want[160];
            nmz_stage_ask ask = {0, 0, 3, NULL, z, NULL};
            CHECK_STATUS(nmz_net_stage_values(net, NULL, 0, &x, HW, &ask, 1), NMZ_ERR_ARG);
            snprintf(want, sizeof want, "position %" PRId64 " is outside stage 'layer 1 \xC2\xB7 conv2d + relu', which has %" PRId64 " positions", HW, HW);
            CHECK(strstr(nmz_last_error(), want) != NULL);
        }
    }
    nmz_tensor_free(&x);
    nmz_net_free(net);
}

static void test_values_decoder(void) {
    const int V = 20;
    int64_t shape[1] = {NMZ_ANY_LENGTH}, sh[2] = {1, 6};
    nmz_net *net = NULL;
    nmz_layer *a[2], *f[2];
    nmz_tensor x = NMZ_TENSOR_EMPTY;
    int ids[6] = {1, 5, 7, 2, 19, 3}, j, s;
    float *rms, *gate, *up, *hid, *down, *w, *b, ref[24];
    CHECK_OK(nmz_net_create(&net, 1, shape, 3));
    a[0] = nmz_layer_rmsnorm(1e-5);
    a[1] = nmz_layer_rope_attention(4, 2, 4, 10000.0, 64, 0);
    f[0] = nmz_layer_rmsnorm(1e-5);
    f[1] = nmz_layer_glu_ffn(24, 0);
    CHECK_OK(nmz_net_add(net, nmz_layer_embedding(V, 16, NMZ_INIT_AUTO)));
    CHECK_OK(nmz_net_add(net, nmz_layer_residual(2, a)));
    CHECK_OK(nmz_net_add(net, nmz_layer_residual(2, f)));
    CHECK_OK(nmz_net_add(net, nmz_layer_rmsnorm(1e-5)));
    CHECK_OK(nmz_net_add(net, nmz_layer_tied_output_nobias(V)));
    CHECK_OK(nmz_net_add(net, nmz_layer_activation(NMZ_ACT_SOFTMAX, 0)));
    CHECK_OK(nmz_net_build(net));
    check_list(net, "decoder");
    CHECK_OK(nmz_tensor_init(&x, 2, sh));
    for (j = 0; j < 6; j++) x.data[j] = (float)ids[j];
    CHECK_OK(nmz_net_forward(net, &x, NULL));
    s = find(net, "layer 3 \xC2\xB7 part 1 \xC2\xB7 rmsnorm");
    rms = values(net, NULL, 0, &x, 4, s);
    w = weights(net, s, &b);
    for (j = 0; j < 16; j++) CHECK_NEAR(rms[j] * w[j], rms[16 + j], 1e-5);
    free(w), free(b);
    gate = values(net, NULL, 0, &x, 4, s + 1);
    up = values(net, NULL, 0, &x, 4, s + 2);
    hid = values(net, NULL, 0, &x, 4, s + 3);
    down = values(net, NULL, 0, &x, 4, s + 4);
    CHECK(!strcmp(stage(net, s + 1).act_name, "silu") && stage(net, s + 1).activation == -1);
    w = weights(net, s + 1, &b);
    affine(rms + 16, w, NULL, 24, 16, ref);
    CHECK(worst_diff(gate + 24, ref, 24) < 1e-5);
    for (j = 0; j < 24; j++) {
        CHECK_NEAR(gate[48 + j], gate[24 + j] * sigm(gate[24 + j]), 1e-5);
        CHECK_NEAR(hid[48 + j], gate[48 + j] * up[48 + j], 1e-5);
    }
    free(w), free(b);
    w = weights(net, s + 4, &b);
    affine(hid + 48, w, NULL, 16, 24, ref);
    CHECK(worst_diff(down + 16, ref, 16) < 1e-5);
    free(w), free(b);
    {
        float *add = values(net, NULL, 0, &x, 4, s + 5), *q = values(net, NULL, 0, &x, 4, find(net, "layer 2 \xC2\xB7 part 2 \xC2\xB7 attention q"));
        CHECK(!strcmp(stage(net, s + 5).name, "layer 3 \xC2\xB7 residual add"));
        CHECK(worst_diff(add, down + 16, 16) < 1e-6);
        CHECK(worst_diff(add + 32, act_row(net, &x, 2, 4), 16) < 1e-4);
        CHECK(stage(net, find(net, "layer 2 \xC2\xB7 part 2 \xC2\xB7 attention k")).units == 8); /* 2 kv heads of 4 */
        { /* rope attention's q: Input = the rmsnorm's output · W_q (before the rotation) */
            const int r1 = find(net, "layer 2 \xC2\xB7 part 1 \xC2\xB7 rmsnorm");
            float *n1 = values(net, NULL, 0, &x, 4, r1);
            w = weights(net, find(net, "layer 2 \xC2\xB7 part 2 \xC2\xB7 attention q"), &b);
            affine(n1 + 32, w, NULL, 16, 16, ref);
            CHECK(worst_diff(q, ref, 16) < 1e-5);
            CHECK(worst_diff(q + 16, q, 16) > 1e-4); /* (Z: rotated at position 4) */
            free(w), free(b), free(n1);
        }
        free(add), free(q);
    }
    free(rms), free(gate), free(up), free(hid), free(down);
    nmz_tensor_free(&x);
    nmz_net_free(net);
}

static void test_values_join(void) {
    char *b[] = {"join( image 1x4x4 8:patch:k=2 + text 6 8:embed )", "8:attn=prefix", "96:out", "--seed", "2"};
    nmz_net *net = model(5, b);
    nmz_tensor x = NMZ_TENSOR_EMPTY;
    int64_t sh[2] = {1, 16 + 3};
    int j, s;
    if (!net) return;
    CHECK_OK(nmz_tensor_init(&x, 2, sh));
    for (j = 0; j < 16; j++) x.data[j] = (float)j / 16.0f;
    x.data[16] = 3, x.data[17] = 40, x.data[18] = 50;
    CHECK_OK(nmz_net_forward(net, &x, NULL));
    s = find(net, "layer 1 \xC2\xB7 join");
    {
        float *v = values(net, NULL, 0, &x, 5, s);
        CHECK(worst_diff(v + 16, act_row(net, &x, 0, 5), 8) < 1e-5);
        free(v);
        /* a text model's ids alone are refused: it needs the image */
        CHECK_STATUS(nmz_net_stage_values(net, k_ids, 3, NULL, 0, NULL, 0), NMZ_ERR_STATE);
    }
    nmz_tensor_free(&x);
    nmz_net_free(net);
}

/* batchnorm, dropout, a standalone activation, a residual with a folded activation inside, time_mean */
static void test_values_misc(void) {
    int64_t in[2] = {NMZ_ANY_LENGTH, 3}, sh[3] = {1, 5, 3}, p;
    nmz_layer *parts[2];
    nmz_net *net = NULL;
    nmz_tensor x = NMZ_TENSOR_EMPTY;
    int j;
    CHECK_OK(nmz_net_create(&net, 2, in, 5));
    parts[0] = nmz_layer_dense(3, NMZ_INIT_AUTO);
    parts[1] = nmz_layer_activation(NMZ_ACT_TANH, 0);
    CHECK_OK(nmz_net_add(net, nmz_layer_dense(6, NMZ_INIT_AUTO)));
    CHECK_OK(nmz_net_add(net, nmz_layer_batchnorm(0.1f, 1e-5f)));
    CHECK_OK(nmz_net_add(net, nmz_layer_dropout(0.2f)));
    CHECK_OK(nmz_net_add(net, nmz_layer_activation(NMZ_ACT_RELU, 0)));
    CHECK_OK(nmz_net_add(net, nmz_layer_dense(3, NMZ_INIT_AUTO)));
    CHECK_OK(nmz_net_add(net, nmz_layer_residual(2, parts)));
    CHECK_OK(nmz_net_add(net, nmz_layer_time_mean()));
    CHECK_OK(nmz_net_add(net, nmz_layer_dense(2, NMZ_INIT_AUTO)));
    CHECK_OK(nmz_net_build(net));
    CHECK(nmz_net_stage_count(net) == 9);
    CHECK_OK(nmz_tensor_init(&x, 3, sh));
    for (j = 0; j < 15; j++) x.data[j] = (float)((j * 5 % 7) - 3) / 2.0f;
    for (p = 0; p < 5; p += 2) {
        float *bn = values(net, NULL, 0, &x, p, 1), *dr = values(net, NULL, 0, &x, p, 2), *re = values(net, NULL, 0, &x, p, 3),
              *f = values(net, NULL, 0, &x, p, 5), *ad = values(net, NULL, 0, &x, p, 6);
        CHECK(worst_diff(bn + 12, act_row(net, &x, 1, p), 6) < 1e-5);
        CHECK(worst_diff(dr, dr + 6, 6) < 1e-6 && worst_diff(dr + 12, act_row(net, &x, 2, p), 6) < 1e-6);
        CHECK(worst_diff(re + 12, act_row(net, &x, 3, p), 6) < 1e-6);
        for (j = 0; j < 3; j++) CHECK_NEAR(f[6 + j], tanh(f[3 + j]), 1e-5);
        CHECK(worst_diff(ad, f + 6, 3) < 1e-6);
        CHECK(worst_diff(ad + 3, act_row(net, &x, 5, p), 3) < 1e-5);
        for (j = 0; j < 3; j++) CHECK_NEAR(ad[3 + j], act_row(net, &x, 4, p)[j] + f[6 + j], 1e-5);
        free(bn), free(dr), free(re), free(f), free(ad);
    }
    {
        float *tm = values(net, NULL, 0, &x, 3, 7), *out = values(net, NULL, 0, &x, 3, 8);
        CHECK(worst_diff(tm + 6, act(net, &x, 6)->data, 3) < 1e-5);
        CHECK(worst_diff(out + 2, act(net, &x, 7)->data, 2) < 1e-5);
        free(tm), free(out);
    }
    nmz_tensor_free(&x);
    nmz_net_free(net);
}

/* ------------------------------------------------------------------------------------------ the file reader */

static void file_equals_net(nmz_net *net, const char *path) {
    nmz_model_file *f = NULL;
    const nmz_net *fs;
    int s, bad = 0;
    CHECK_OK(nmz_model_file_open(path, &f));
    if (!f) return;
    fs = nmz_model_file_net(f);
    CHECK(nmz_net_stage_count(fs) == nmz_net_stage_count(net));
    for (s = 0; s < nmz_net_stage_count(net); s++) {
        const nmz_stage a = stage(net, s), b = stage(fs, s);
        const int one = a.links == NMZ_LINKS_ONE_TO_ONE;
        const int64_t in = one ? 1 : a.inputs, nw = a.units * in * (a.kernel ? a.kernel : 1) + 1;
        float *w1 = calloc((size_t)nw, sizeof *w1), *w2 = calloc((size_t)nw, sizeof *w2),
              *b1 = calloc((size_t)a.units, sizeof *b1), *b2 = calloc((size_t)a.units, sizeof *b2);
        CHECK(!strcmp(a.name, b.name) && a.units == b.units && a.inputs == b.inputs && a.links == b.links);
        CHECK_OK(nmz_net_stage_weights(net, s, 0, a.units, 0, one ? a.units : a.inputs, w1, b1));
        CHECK_OK(nmz_model_file_stage_weights(f, s, 0, a.units, 0, one ? a.units : a.inputs, w2, b2));
        bad += memcmp(w1, w2, (size_t)nw * sizeof *w1) != 0 || memcmp(b1, b2, (size_t)a.units * sizeof *b1) != 0;
        if (a.units > 2 && !one && a.inputs > 2) { /* a slice inside */
            const int64_t k = a.kernel ? a.kernel : 1;
            CHECK_OK(nmz_net_stage_weights(net, s, 1, a.units - 2, 1, a.inputs - 2, w1, b1));
            CHECK_OK(nmz_model_file_stage_weights(f, s, 1, a.units - 2, 1, a.inputs - 2, w2, b2));
            bad += memcmp(w1, w2, (size_t)((a.units - 2) * (a.inputs - 2) * k) * sizeof *w1) != 0;
        }
        free(w1), free(w2), free(b1), free(b2);
    }
    CHECK_MSG(bad == 0, "%d stages differ", bad);
    { /* its net describes, but does not compute */
        float z;
        nmz_stage_ask ask = {0, 0, 1, NULL, &z, NULL};
        CHECK_STATUS(nmz_net_stage_weights(nmz_model_file_net(f), 0, 0, 1, 0, 1, &z, NULL), NMZ_ERR_STATE);
        CHECK_STATUS(nmz_net_stage_values(nmz_model_file_net(f), k_ids, 3, NULL, 0, &ask, 1), NMZ_ERR_STATE);
        CHECK_STATUS(nmz_model_file_stage_weights(f, 999, 0, 1, 0, 1, &z, NULL), NMZ_ERR_ARG);
    }
    nmz_model_file_close(f);
}

static void test_file_reader(void) {
    char *a[] = {"text", "8", "16:embed", "16:heads=2", "96:out", "--vocab", "ascii", "--seed", "3"};
    char *c[] = {"2x8x8", "3:conv:k=3:relu", "3:pool:k=2", "5", "--seed", "2", "--normalize", "none"};
    char *r[] = {"text", "8", "6:embed", "5:lstm", "4:gru", "3:rnn", "96:out", "--vocab", "ascii"};
    nmz_net *net = model(9, a);
    const char *p = test_path("t_explore.nmz"), *ps = test_path("t_explore_s.nmz"), *pw = test_path("t_explore_w.nmz");
    nmz_model_file *f = NULL;
    if (!net) return;
    CHECK_OK(nmz_net_save(net, p));
    file_equals_net(net, p);
    nmz__test_wide_formats(1); /* format 4: 64-bit sizes, the values where they are */
    CHECK_OK(nmz_net_save(net, pw));
    nmz__test_wide_formats(0);
    file_equals_net(net, pw);
    CHECK_OK(nmz_net_save_ex(net, ps, NMZ_SAVE_STRUCTURE));
    CHECK_STATUS(nmz_model_file_open(ps, &f), NMZ_ERR_STATE);
    CHECK(!f && strstr(nmz_last_error(), "without its parameters") != NULL);
    CHECK(nmz_model_file_open(test_path("t_explore_none.nmz"), &f) != NMZ_OK && !f);
    nmz_net_free(net);
    net = model(8, c);
    if (net) {
        file_equals_net(net, (nmz_net_save(net, p), p));
        nmz_net_free(net);
    }
    net = model(9, r);
    if (net) {
        nmz_net *back = NULL;
        CHECK_OK(nmz_net_save(net, p));
        CHECK_OK(nmz_net_load(&back, p));
        if (back) file_equals_net(back, p);
        nmz_net_free(back);
        nmz_net_free(net);
    }
    { /* a file cut short: refused when opened */
        FILE *in = fopen(p, "rb"), *out = fopen(ps, "wb");
        char buf[256];
        size_t k = in ? fread(buf, 1, sizeof buf, in) : 0;
        if (out) fwrite(buf, 1, k, out);
        if (in) fclose(in);
        if (out) fclose(out);
        CHECK(nmz_model_file_open(ps, &f) != NMZ_OK && !f);
    }
    remove(p);
    remove(ps);
    remove(pw);
}

/* -------------------------------------------------------------------------------------- the zero byte, round 6c */

static void test_zero_bytes(void) {
    const char *items[3] = {"a\0b", "plain", "x\0"};
    const size_t lens[3] = {3, 5, 2};
    char *a[] = {"text", "8", "4:embed", "4", "96:out", "--vocab", "ascii", "--seed", "1"};
    nmz_net *net = model(9, a), *back = NULL;
    if (!net) return;
    CHECK_OK(nmz_net_set_data_source_n(net, "d.txt", items, lens, 3));
    CHECK(nmz_net_item_count(net) == 3);
    CHECK(nmz_net_knows_item_n(net, "a\0b", 3) == 1);
    CHECK(nmz_net_knows_item_n(net, "a", 1) == 0); /* not cut at the zero byte */
    CHECK(nmz_net_knows_item(net, "a") == 0);
    CHECK(nmz_net_knows_item_n(net, "x\0", 2) == 1);
    CHECK(nmz_net_knows_item_n(net, "x", 1) == 0);
    CHECK(nmz_net_knows_item(net, "plain") == 1); /* without a zero byte: the hash it always had */
    CHECK_OK(nmz_net_save(net, test_path("t_explore_items.nmz")));
    CHECK_OK(nmz_net_load(&back, test_path("t_explore_items.nmz")));
    if (back) {
        CHECK(nmz_net_knows_item_n(back, "a\0b", 3) == 1 && nmz_net_knows_item_n(back, "a", 1) == 0);
        nmz_net_free(back);
    }
    remove(test_path("t_explore_items.nmz"));
    { /* the old call, then the new lookup: the same hashes */
        const char *old[1] = {"hello"};
        CHECK_OK(nmz_net_set_data_source(net, NULL, old, 1));
        CHECK(nmz_net_knows_item_n(net, "hello", 5) == 1 && nmz_net_knows_item_n(net, "hello", 4) == 0);
        CHECK_OK(nmz_net_set_data_source_n(net, NULL, old, NULL, 1)); /* lens NULL: strlen */
        CHECK(nmz_net_knows_item(net, "hello") == 1);
        CHECK(nmz_net_knows_item_n(net, NULL, 0) == 0);
    }
    { /* a prime with a zero byte is read whole (the ascii vocabulary has no U+0000: refused, saying so) */
        nmz_gen_opts o = nmz_gen_defaults();
        char *out = NULL;
        o.prime = "ab\0c";
        o.prime_n = 4;
        o.length = 3;
        CHECK_STATUS(nmz_net_generate(net, &o, &out, NULL), NMZ_ERR_ARG);
        CHECK(strstr(nmz_last_error(), "U+0000") != NULL);
        free(out);
        out = NULL;
        o.prime_n = 0; /* strlen: "ab" */
        CHECK_OK(nmz_net_generate(net, &o, &out, NULL));
        free(out);
    }
    nmz_net_free(net);
    { /* a BPE token of one zero byte */
        nmz_bpe *bp = NULL;
        const char *text = "aaaa bbbb aaaa";
        if (nmz_bpe_train(&bp, text, strlen(text), 260, NULL, 0) == NMZ_OK && bp) {
            CHECK(nmz_bpe_find_n(bp, "\0", 1) == 0);
            CHECK(nmz_bpe_find_n(bp, "a", 1) == 'a');
            CHECK(nmz_bpe_find_n(bp, "\0a", 2) == -1);
            CHECK(nmz_bpe_find(bp, "a") == 'a');
            nmz_bpe_free(bp);
        }
    }
}

const test_case explore_tests[] = {
    {"explore_stage_lists", test_stage_lists},
    {"explore_weights_equal_params", test_weights_equal_params},
    {"explore_values_dense_relu", test_values_dense_relu},
    {"explore_values_transformer", test_values_transformer},
    {"explore_values_recurrent", test_values_recurrent},
    {"explore_values_conv", test_values_conv},
    {"explore_values_decoder", test_values_decoder},
    {"explore_values_join", test_values_join},
    {"explore_values_misc", test_values_misc},
    {"explore_file_reader", test_file_reader},
    {"explore_zero_bytes", test_zero_bytes},
    {NULL, NULL},
};
