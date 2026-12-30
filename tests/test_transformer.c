/* test_transformer.c — the decoder-only Transformer. The blocked
 * matrix product against the naive one, LayerNorm / positions / attention
 * by hand, numerical gradient checks of every building block and of a whole
 * multi-block model, the causal mask, weight tying, the KV cache against
 * full recomputation, AdamW and warm-up against hand-computed steps,
 * save/load, an older library's model file (v3_names_en.nmz); the attention
 * modes (causal, full, prefix). */
#include "test.h"
#include "../src/internal.h" /* the attention core; a net's prefix */
#include "neuromz_layer.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static void fill(nmz_tensor *t, nmz_rng *r, double lo, double hi) {
    int64_t i;
    for (i = 0; i < t->size; i++) t->data[i] = (float)(lo + (hi - lo) * nmz_rng_uniform(r));
}

static void fill_ids(nmz_tensor *t, nmz_rng *r, int V) {
    int64_t i;
    for (i = 0; i < t->size; i++) t->data[i] = (float)nmz_rng_below(r, (uint32_t)V);
}

static void onehot_targets(nmz_tensor *t, nmz_rng *r, int from) {
    int64_t B = t->shape[0], T = t->shape[1], V = t->shape[2], b, s;
    nmz_tensor_zero(t);
    for (b = 0; b < B; b++)
        for (s = from; s < T; s++) t->data[((size_t)b * T + s) * V + nmz_rng_below(r, (uint32_t)V)] = 1.0f;
}

static void report(const char *label, const nmz_gradcheck_result *res) {
    CHECK_MSG(res->failures == 0 && res->checked > 0,
              "%s: %zu/%zu mismatches; worst layer %d %s[%zu]: analytic %.6g numeric %.6g", label, res->failures,
              res->checked, res->worst_layer, res->worst_param, res->worst_index, res->worst_analytic,
              res->worst_numeric);
    test_note("%-44s %5zu grads, max |err| %.2e%s", label, res->checked, res->max_abs_err,
              res->kinks ? " (relu kinks skipped)" : "");
}

/* every parameter of every layer (LayerNorm gains, biases, …) to random
 * values, so no gradient is trivially 0 or 1 */
static void randomize_params(nmz_net *net, nmz_rng *r, double scale) {
    int i, j;
    for (i = 0; i < nmz_net_layer_count(net); i++) {
        nmz_layer *l = nmz_net_layer(net, i);
        for (j = 0; j < nmz_layer_param_count(l); j++) {
            nmz_tensor *v = nmz_layer_param_value(l, j);
            int64_t e;
            for (e = 0; e < v->size; e++) v->data[e] += (float)(scale * (2.0 * nmz_rng_uniform(r) - 1.0));
        }
    }
}

/* ------------------------------------------------------------- matmul */

static void test_matmul(void) {
    /* the last ones are a few rows (generation: shared by columns, Bᵀ read in place) */
    static const int sizes[][3] = {{1, 1, 1},     {3, 5, 7},       {33, 300, 129}, {70, 257, 300}, {128, 64, 513},
                                   {2, 600, 3},   {1, 1000, 77},   {1, 2304, 768}, {4, 513, 300},  {8, 300, 129},
                                   {9, 300, 129}, {1, 7, 1}};
    static const unsigned flags[] = {0, NMZ_MM_TRANS_A, NMZ_MM_TRANS_B, NMZ_MM_ACCUMULATE,
                                     NMZ_MM_TRANS_A | NMZ_MM_ACCUMULATE, NMZ_MM_TRANS_B | NMZ_MM_ACCUMULATE};
    size_t si, fi;
    nmz_rng r;
    int identical = 0, cases = 0;
    double worst = 0;
    nmz_rng_seed(&r, 5, 1);
    for (si = 0; si < sizeof sizes / sizeof sizes[0]; si++)
        for (fi = 0; fi < sizeof flags / sizeof flags[0]; fi++) {
            const int M = sizes[si][0], N = sizes[si][1], K = sizes[si][2];
            float *A = malloc((size_t)M * K * sizeof *A), *B = malloc((size_t)K * N * sizeof *B);
            float *C1 = malloc((size_t)M * N * sizeof *C1), *C2 = malloc((size_t)M * N * sizeof *C2);
            size_t e;
            int i, j, k;
            CHECK(A && B && C1 && C2);
            if (!A || !B || !C1 || !C2) {
                free(A), free(B), free(C1), free(C2);
                return;
            }
            for (e = 0; e < (size_t)M * K; e++) A[e] = (float)(2 * nmz_rng_uniform(&r) - 1);
            for (e = 0; e < (size_t)K * N; e++) B[e] = (float)(2 * nmz_rng_uniform(&r) - 1);
            for (e = 0; e < (size_t)M * N; e++) C1[e] = C2[e] = (float)(2 * nmz_rng_uniform(&r) - 1);
            CHECK_OK(nmz_matmul(M, N, K, A, B, C1, flags[fi]));
            CHECK_OK(nmz_matmul_naive(M, N, K, A, B, C2, flags[fi]));
            cases++;
            identical += memcmp(C1, C2, (size_t)M * N * sizeof *C1) == 0;
            CHECK_MSG(memcmp(C1, C2, (size_t)M * N * sizeof *C1) == 0, "%dx%dx%d flags %u: blocked != naive", M, N, K,
                      flags[fi]);
            /* and both are the product (double reference, on a few entries) */
            for (i = 0; i < M; i += M > 8 ? M / 7 : 1)
                for (j = 0; j < N; j += N > 8 ? N / 7 : 1) {
                    double ref = 0;
                    if (flags[fi] & NMZ_MM_ACCUMULATE) continue;
                    for (k = 0; k < K; k++) {
                        double a = (flags[fi] & NMZ_MM_TRANS_A) ? A[(size_t)k * M + i] : A[(size_t)i * K + k];
                        double b = (flags[fi] & NMZ_MM_TRANS_B) ? B[(size_t)j * K + k] : B[(size_t)k * N + j];
                        ref += a * b;
                    }
                    if (fabs(ref - C1[(size_t)i * N + j]) > worst) worst = fabs(ref - C1[(size_t)i * N + j]);
                }
            free(A), free(B), free(C1), free(C2);
        }
    CHECK(worst < 1e-4);
    test_note("%d/%d shapes x flags bit-identical to the naive loops; max |float - double| %.1e; %d thread(s)",
              identical, cases, worst, nmz_threads());
    {
        float a = 1, b = 1, c = 0;
        CHECK_STATUS(nmz_matmul(1, 1, 1, &a, &b, &c, NMZ_MM_TRANS_A | NMZ_MM_TRANS_B), NMZ_ERR_UNSUPPORTED);
        CHECK_STATUS(nmz_matmul(-1, 1, 1, &a, &b, &c, 0), NMZ_ERR_ARG);
    }
}

/* ------------------------------------------------------------ by hand */

static nmz_net *fixed_net(int T, int D, uint64_t seed) {
    nmz_net *net = NULL;
    int64_t in[2];
    in[0] = T;
    in[1] = D;
    return nmz_net_create(&net, 2, in, seed) == NMZ_OK ? net : NULL;
}

static void test_layernorm_by_hand(void) {
    nmz_net *net = fixed_net(1, 4, 1);
    nmz_tensor x = NMZ_TENSOR_EMPTY;
    const nmz_tensor *y;
    int k;
    int64_t xs[3] = {1, 1, 4};
    double rs = 1.0 / sqrt(1.25 + 1e-5);
    CHECK(net != NULL);
    if (!net) return;
    CHECK_OK(nmz_net_add(net, nmz_layer_layernorm()));
    CHECK_OK(nmz_net_build(net));
    CHECK_OK(nmz_tensor_init(&x, 3, xs));
    for (k = 0; k < 4; k++) x.data[k] = (float)(k + 1); /* mean 2.5, variance 1.25 */
    CHECK_OK(nmz_net_forward(net, &x, &y));
    for (k = 0; k < 4; k++) CHECK_NEAR(y->data[k], (k + 1 - 2.5) * rs, 1e-6);
    /* gain and bias */
    nmz_layer_param_value(nmz_net_layer(net, 0), 0)->data[1] = 2.0f;
    nmz_layer_param_value(nmz_net_layer(net, 0), 1)->data[1] = 0.5f;
    CHECK_OK(nmz_net_forward(net, &x, &y));
    CHECK_NEAR(y->data[1], 2.0 * (2 - 2.5) * rs + 0.5, 1e-6);
    nmz_tensor_free(&x);
    nmz_net_free(net);
}

static void test_posenc_by_hand(void) {
    nmz_net *net = fixed_net(5, 6, 1);
    nmz_tensor x = NMZ_TENSOR_EMPTY;
    const nmz_tensor *y;
    int t;
    int64_t xs[3] = {1, 5, 6};
    CHECK(net != NULL);
    if (!net) return;
    CHECK_OK(nmz_net_add(net, nmz_layer_posenc(NMZ_POS_SINUSOIDAL, 8)));
    CHECK(nmz_net_param_count(net) == 0);
    CHECK(nmz_net_context_length(net) == 8);
    CHECK_OK(nmz_tensor_init(&x, 3, xs)); /* zeros: y = P */
    CHECK_OK(nmz_net_forward(net, &x, &y));
    for (t = 0; t < 5; t++) {
        CHECK_NEAR(y->data[t * 6 + 0], sin(t), 1e-6);
        CHECK_NEAR(y->data[t * 6 + 1], cos(t), 1e-6);
        CHECK_NEAR(y->data[t * 6 + 2], sin(t / pow(10000.0, 2.0 / 6)), 1e-6);
        CHECK_NEAR(y->data[t * 6 + 5], cos(t / pow(10000.0, 4.0 / 6)), 1e-6);
    }
    nmz_tensor_free(&x);
    nmz_net_free(net);
    /* too many positions for the window */
    net = fixed_net(5, 6, 1);
    if (!net) return;
    CHECK_STATUS(nmz_net_add(net, nmz_layer_posenc(NMZ_POS_LEARNED, 4)), NMZ_OK);
    CHECK_OK(nmz_tensor_init(&x, 3, xs));
    CHECK_STATUS(nmz_net_forward(net, &x, &y), NMZ_ERR_SHAPE);
    nmz_tensor_free(&x);
    nmz_net_free(net);
}

/* one head, q = k = v = x (identity projections): the weights are a softmax
 * of x_t·x_j/√2 over j ≤ t, and y_t = Σ_j a_tj x_j */
static void test_attention_by_hand(void) {
    static const double xs3[3][2] = {{1, 0}, {0, 1}, {1, 1}};
    nmz_net *net = fixed_net(3, 2, 1);
    nmz_tensor x = NMZ_TENSOR_EMPTY;
    const nmz_tensor *y;
    nmz_layer *l;
    int t, j, k;
    int64_t shape[3] = {1, 3, 2};
    CHECK(net != NULL);
    if (!net) return;
    CHECK_OK(nmz_net_add(net, nmz_layer_attention(1, 0)));
    CHECK_OK(nmz_net_build(net));
    l = nmz_net_layer(net, 0);
    {
        nmz_tensor *Wqkv = nmz_layer_param_value(l, 0), *Wo = nmz_layer_param_value(l, 2);
        CHECK(Wqkv->shape[0] == 2 && Wqkv->shape[1] == 6 && Wo->shape[0] == 2 && Wo->shape[1] == 2);
        nmz_tensor_zero(Wqkv);
        nmz_tensor_zero(Wo);
        for (k = 0; k < 2; k++) {
            Wqkv->data[k * 6 + k] = Wqkv->data[k * 6 + 2 + k] = Wqkv->data[k * 6 + 4 + k] = 1.0f;
            Wo->data[k * 2 + k] = 1.0f;
        }
    }
    CHECK_OK(nmz_tensor_init(&x, 3, shape));
    for (t = 0; t < 3; t++)
        for (k = 0; k < 2; k++) x.data[t * 2 + k] = (float)xs3[t][k];
    CHECK_OK(nmz_net_forward(net, &x, &y));
    for (t = 0; t < 3; t++) {
        double s[3], mx = -1e9, sum = 0, out[2] = {0, 0};
        for (j = 0; j <= t; j++) {
            s[j] = (xs3[t][0] * xs3[j][0] + xs3[t][1] * xs3[j][1]) / sqrt(2.0);
            if (s[j] > mx) mx = s[j];
        }
        for (j = 0; j <= t; j++) sum += exp(s[j] - mx);
        for (j = 0; j <= t; j++)
            for (k = 0; k < 2; k++) out[k] += exp(s[j] - mx) / sum * xs3[j][k];
        for (k = 0; k < 2; k++) CHECK_NEAR(y->data[t * 2 + k], out[k], 1e-6);
    }
    nmz_tensor_free(&x);
    nmz_net_free(net);
}

/* ---------------------------------------------------------- gradchecks */

typedef enum { L_LN, L_POS_LEARNED, L_POS_SIN, L_ATTN, L_ATTN_HD, L_FFN_GELU, L_FFN_RELU, L_BLOCK, L_BLOCK_DROP, L_FFN_GELU_TANH,
               L_BLOCK_GELU_TANH } lkind;

static nmz_layer *make_layer(lkind k) {
    switch (k) {
    case L_LN: return nmz_layer_layernorm();
    case L_POS_LEARNED: return nmz_layer_posenc(NMZ_POS_LEARNED, 8);
    case L_POS_SIN: return nmz_layer_posenc(NMZ_POS_SINUSOIDAL, 8);
    case L_ATTN: return nmz_layer_attention(2, 0);
    case L_ATTN_HD: return nmz_layer_attention(3, 3); /* E = 9 ≠ D = 4 */
    case L_FFN_GELU: return nmz_layer_ffn(10, NMZ_ACT_GELU);
    case L_FFN_RELU: return nmz_layer_ffn(10, NMZ_ACT_RELU);
    case L_BLOCK: return nmz_layer_block(2, 0, 12, NMZ_ACT_GELU, 0.0f);
    case L_BLOCK_DROP: return nmz_layer_block(2, 3, 12, NMZ_ACT_GELU, 0.25f);
    case L_FFN_GELU_TANH: return nmz_layer_ffn(10, NMZ_ACT_GELU_TANH);
    case L_BLOCK_GELU_TANH: return nmz_layer_block(2, 0, 12, NMZ_ACT_GELU_TANH, 0.0f);
    }
    return NULL;
}

static void block_case(const char *label, lkind k, int training, uint64_t seed) {
    nmz_net *net = fixed_net(5, 4, seed);
    nmz_tensor x = NMZ_TENSOR_EMPTY, t = NMZ_TENSOR_EMPTY;
    nmz_gradcheck_result res;
    int64_t xs[3] = {2, 5, 4}, ts[3] = {2, 5, 3};
    nmz_rng r;
    CHECK(net != NULL);
    if (!net) return;
    nmz_rng_seed(&r, seed, 3);
    CHECK_OK(nmz_net_add(net, make_layer(k)));
    CHECK_OK(nmz_net_add(net, nmz_layer_dense(3, NMZ_INIT_AUTO))); /* a fixed readout so every output matters */
    CHECK_OK(nmz_net_build(net));
    randomize_params(net, &r, 0.3);
    CHECK_OK(nmz_tensor_init(&x, 3, xs));
    CHECK_OK(nmz_tensor_init(&t, 3, ts));
    fill(&x, &r, -1, 1);
    fill(&t, &r, -1, 1);
    /* atol 3e-4: the forward sums in float, so L carries noise of ~1e-7 and
     * the difference quotient ~1e-4 — visible on gradients that are exactly
     * 0, such as the key bias (adding a constant to every score of a row
     * does not change its softmax) */
    CHECK_OK(nmz_net_gradcheck_mode(net, &x, &t, 1e-3, 3e-4, 0, training, &res));
    report(label, &res);
    nmz_tensor_free(&x);
    nmz_tensor_free(&t);
    nmz_net_free(net);
}

static void test_gradcheck_blocks(void) {
    block_case("layernorm (gain, bias, input)", L_LN, 0, 1);
    block_case("posenc learned", L_POS_LEARNED, 0, 2);
    block_case("posenc sinusoidal (input only)", L_POS_SIN, 0, 3);
    block_case("attention, 2 heads of 2", L_ATTN, 0, 4);
    block_case("attention, 3 heads of 3 (E != D)", L_ATTN_HD, 0, 5);
    block_case("ffn gelu", L_FFN_GELU, 0, 6);
    block_case("ffn relu", L_FFN_RELU, 0, 7);
    block_case("block (pre-LN, residuals)", L_BLOCK, 0, 8);
    block_case("block, dropout 0.25, evaluation mode", L_BLOCK_DROP, 0, 9);
    block_case("block, dropout 0.25, training mode", L_BLOCK_DROP, 1, 10);
    block_case("ffn gelu_tanh (GPT-2's)", L_FFN_GELU_TANH, 0, 11);
    block_case("block with gelu_tanh", L_BLOCK_GELU_TANH, 0, 12);
}

/* GPT-2's activation: the formula, its derivative, and how close it is to the exact GELU */
static void test_gelu_tanh(void) {
    static const float zs[] = {-6.0f, -3.0f, -1.0f, -0.25f, 0.0f, 0.5f, 1.0f, 2.0f, 5.0f};
    size_t i;
    for (i = 0; i < sizeof zs / sizeof zs[0]; i++) {
        double z = zs[i], u = 0.7978845608028654 * (z + 0.044715 * z * z * z), want = 0.5 * z * (1.0 + tanh(u));
        double h = 1e-3, num = (nmz_act_apply(NMZ_ACT_GELU_TANH, (float)(z + h), 0) - nmz_act_apply(NMZ_ACT_GELU_TANH, (float)(z - h), 0)) / (2 * h);
        CHECK(fabs(nmz_act_apply(NMZ_ACT_GELU_TANH, (float)z, 0) - want) < 1e-6);
        CHECK(fabs(nmz_act_derivative(NMZ_ACT_GELU_TANH, (float)z, 0) - num) < 2e-3);
        CHECK(fabs(nmz_act_apply(NMZ_ACT_GELU_TANH, (float)z, 0) - nmz_act_apply(NMZ_ACT_GELU, (float)z, 0)) < 1e-3);
    }
    {
        nmz_act a = NMZ_ACT_LINEAR;
        CHECK_OK(nmz_act_parse("gelu_tanh", &a));
        CHECK(a == NMZ_ACT_GELU_TANH && !strcmp(nmz_act_name(NMZ_ACT_GELU_TANH), "gelu_tanh"));
    }
}

/* embed → posenc → block → block → layernorm → output (tied or dense) → softmax */
static nmz_net *gpt_net(int V, int D, int ctx, int tied, nmz_posenc pk, int heads, uint64_t seed) { /* tied 2: no bias */
    nmz_net *net = NULL;
    int64_t in = NMZ_ANY_LENGTH;
    if (nmz_net_create(&net, 1, &in, seed) != NMZ_OK) return NULL;
    nmz_net_add(net, nmz_layer_embedding(V, D, NMZ_INIT_AUTO));
    nmz_net_add(net, nmz_layer_posenc(pk, ctx));
    nmz_net_add(net, nmz_layer_block(heads, 0, 2 * D, NMZ_ACT_GELU, 0.0f));
    nmz_net_add(net, nmz_layer_block(heads, 0, 2 * D, NMZ_ACT_RELU, 0.0f));
    nmz_net_add(net, nmz_layer_layernorm());
    if (tied == 2)
        nmz_net_add(net, nmz_layer_tied_output_nobias(V));
    else if (tied)
        nmz_net_add(net, nmz_layer_tied_output(V));
    else
        nmz_net_add(net, nmz_layer_dense(V, NMZ_INIT_AUTO));
    nmz_net_add(net, nmz_layer_activation(NMZ_ACT_SOFTMAX, 0));
    nmz_net_set_loss(net, NMZ_LOSS_CROSS_ENTROPY);
    if (nmz_net_build(net) != NMZ_OK) {
        nmz_net_free(net);
        return NULL;
    }
    return net;
}

static void gpt_case(const char *label, int tied, nmz_posenc pk, int last_only) {
    const int V = 7, B = 2, T = 6;
    nmz_net *net = gpt_net(V, 8, 16, tied, pk, 2, 31);
    nmz_tensor x = NMZ_TENSOR_EMPTY, t = NMZ_TENSOR_EMPTY;
    nmz_gradcheck_result res;
    int64_t xs[2] = {B, T}, ts[3] = {B, T, V};
    nmz_rng r;
    CHECK(net != NULL);
    if (!net) return;
    nmz_rng_seed(&r, 32, (uint64_t)tied);
    randomize_params(net, &r, 0.2);
    CHECK_OK(nmz_tensor_init(&x, 2, xs));
    CHECK_OK(nmz_tensor_init(&t, 3, ts));
    fill_ids(&x, &r, V);
    onehot_targets(&t, &r, last_only ? T - 1 : 0);
    CHECK_OK(nmz_net_gradcheck_mode(net, &x, &t, 1e-3, 0, 0, 0, &res));
    report(label, &res);
    nmz_tensor_free(&x);
    nmz_tensor_free(&t);
    nmz_net_free(net);
}

static void test_gradcheck_gpt(void) {
    gpt_case("2 blocks, learned pos, tied output, CE", 1, NMZ_POS_LEARNED, 0);
    gpt_case("2 blocks, sinusoidal, dense output, CE", 0, NMZ_POS_SINUSOIDAL, 0);
    gpt_case("2 blocks, tied, loss at the last step only", 1, NMZ_POS_LEARNED, 1);
    gpt_case("2 blocks, tied without bias (GPT-2's head)", 2, NMZ_POS_LEARNED, 0);
}

/* the head without bias: no parameter, z = x*E^T exactly, and it survives a file */
static void test_tied_nobias(void) {
    nmz_net *a = gpt_net(7, 8, 16, 2, NMZ_POS_LEARNED, 2, 5), *b = NULL;
    const char *p = test_path("tied-nobias.nmz");
    char path[1024];
    nmz_tensor x = NMZ_TENSOR_EMPTY;
    const nmz_tensor *ya, *yb;
    int i;
    int64_t xs[2] = {1, 4};
    if (!a) return;
    snprintf(path, sizeof path, "%s", p);
    CHECK(nmz_layer_param_count(nmz_net_layer(a, 5)) == 0);
    CHECK_OK(nmz_tensor_init(&x, 2, xs));
    for (i = 0; i < 4; i++) x.data[i] = (float)(i % 7);
    CHECK_OK(nmz_net_save(a, path));
    CHECK_OK(nmz_net_load(&b, path));
    if (b) {
        int64_t k;
        int same = 1;
        CHECK(nmz_layer_param_count(nmz_net_layer(b, 5)) == 0);
        CHECK_OK(nmz_net_forward(a, &x, &ya));
        CHECK_OK(nmz_net_forward(b, &x, &yb));
        for (k = 0; k < ya->size; k++) same &= ya->data[k] == yb->data[k];
        CHECK(same);
        nmz_net_free(b);
    }
    nmz_tensor_free(&x);
    nmz_net_free(a);
    remove(path);
}

/* the output at t (and so a loss there) never depends on x_j, j > t */
static void test_causal_mask(void) {
    int variant;
    for (variant = 0; variant < 2; variant++) {
        const int T = 6, D = 4, tq = 2;
        nmz_net *net = fixed_net(T, D, 41);
        nmz_tensor x = NMZ_TENSOR_EMPTY, y0 = NMZ_TENSOR_EMPTY, tg = NMZ_TENSOR_EMPTY;
        const nmz_tensor *y, *dx;
        int t, k, same = 1, zero = 1, nonzero = 0;
        int64_t xs[3] = {1, 6, 4};
        nmz_rng r;
        double L;
        CHECK(net != NULL);
        if (!net) return;
        nmz_rng_seed(&r, 42, (uint64_t)variant);
        CHECK_OK(nmz_net_add(net, variant ? nmz_layer_block(2, 0, 8, NMZ_ACT_GELU, 0) : nmz_layer_attention(2, 0)));
        CHECK_OK(nmz_net_build(net));
        randomize_params(net, &r, 0.3);
        CHECK_OK(nmz_tensor_init(&x, 3, xs));
        fill(&x, &r, -1, 1);
        CHECK_OK(nmz_net_forward(net, &x, &y));
        CHECK_OK(nmz_tensor_copy(&y0, y));
        for (t = tq + 1; t < T; t++) /* change the future */
            for (k = 0; k < D; k++) x.data[t * D + k] += 5.0f;
        CHECK_OK(nmz_net_forward(net, &x, &y));
        for (t = 0; t <= tq; t++)
            for (k = 0; k < D; k++) same &= y->data[t * D + k] == y0.data[t * D + k];
        CHECK_MSG(same, "outputs up to position %d changed when later inputs changed", tq);
        /* a loss on position tq only: target = output everywhere else */
        CHECK_OK(nmz_tensor_copy(&tg, y));
        for (k = 0; k < D; k++) tg.data[tq * D + k] += 1.0f;
        CHECK_OK(nmz_net_backward(net, &tg, &L));
        dx = nmz_net_input_grad(net);
        CHECK(dx != NULL);
        if (dx) {
            for (t = 0; t < T; t++)
                for (k = 0; k < D; k++) {
                    if (t > tq) zero &= dx->data[t * D + k] == 0.0f;
                    else nonzero += dx->data[t * D + k] != 0.0f;
                }
        }
        CHECK_MSG(zero, "gradient reached a future position");
        CHECK(nonzero == (tq + 1) * D);
        test_note("%s: output at t=%d unchanged by x_3..x_5, dL/dx_j = 0 exactly for j > %d", variant ? "block" : "attention",
                  tq, tq);
        nmz_tensor_free(&x);
        nmz_tensor_free(&y0);
        nmz_tensor_free(&tg);
        nmz_net_free(net);
    }
}

static void test_weight_tying(void) {
    const int V = 5, D = 4;
    nmz_net *tied = gpt_net(V, D, 8, 1, NMZ_POS_LEARNED, 2, 51), *untied = gpt_net(V, D, 8, 0, NMZ_POS_LEARNED, 2, 51);
    nmz_tensor x = NMZ_TENSOR_EMPTY, t = NMZ_TENSOR_EMPTY;
    int n;
    int64_t xs[2] = {1, 4}, ts[3] = {1, 4, 5};
    nmz_rng r;
    CHECK(tied && untied);
    if (!tied || !untied) {
        nmz_net_free(tied);
        nmz_net_free(untied);
        return;
    }
    n = nmz_net_layer_count(tied);
    /* one matrix fewer: the output uses the embedding's E */
    CHECK(nmz_net_param_count(untied) - nmz_net_param_count(tied) == (int64_t)V * D);
    CHECK(!strcmp(nmz_layer_type(nmz_net_layer(tied, n - 2)), "tied_output"));
    CHECK(nmz_layer_param_count(nmz_net_layer(tied, n - 2)) == 1);
    /* the shared gradient = the input use + the output use: zero the input
     * use by feeding a token that is not in the batch, its row of dE still
     * gets the output-side gradient */
    nmz_rng_seed(&r, 52, 0);
    CHECK_OK(nmz_tensor_init(&x, 2, xs));
    CHECK_OK(nmz_tensor_init(&t, 3, ts));
    x.data[0] = 0, x.data[1] = 1, x.data[2] = 2, x.data[3] = 1; /* tokens 3 and 4 never appear */
    onehot_targets(&t, &r, 0);
    CHECK_OK(nmz_net_forward(tied, &x, NULL));
    CHECK_OK(nmz_net_backward(tied, &t, NULL));
    {
        const nmz_tensor *dE = nmz_layer_param_grad(nmz_net_layer(tied, 0), 0);
        double row4 = 0;
        int k;
        for (k = 0; k < D; k++) row4 += fabs(dE->data[4 * D + k]);
        CHECK_MSG(row4 > 0, "the output side did not add into the embedding gradient");
    }
    /* save/load keeps the tie */
    CHECK_OK(nmz_net_save(tied, test_path("tied.nmz")));
    {
        nmz_net *back = NULL;
        const nmz_tensor *y1, *y2;
        nmz_tensor keep = NMZ_TENSOR_EMPTY;
        CHECK_OK(nmz_net_load(&back, test_path("tied.nmz")));
        if (back) {
            CHECK_OK(nmz_net_forward(tied, &x, &y1));
            CHECK_OK(nmz_tensor_copy(&keep, y1));
            CHECK_OK(nmz_net_forward(back, &x, &y2));
            CHECK(memcmp(keep.data, y2->data, keep.size * sizeof(float)) == 0);
            /* changing E after loading changes the output: it is really shared */
            nmz_layer_param_value(nmz_net_layer(back, 0), 0)->data[0] += 1.0f;
            CHECK_OK(nmz_net_forward(back, &x, &y2));
            CHECK(memcmp(keep.data, y2->data, keep.size * sizeof(float)) != 0);
            nmz_net_free(back);
        }
        nmz_tensor_free(&keep);
    }
    {   /* no embedding before it: a clear error at build */
        nmz_net *bad = fixed_net(3, 4, 1);
        if (bad) {
            CHECK_OK(nmz_net_add(bad, nmz_layer_tied_output(5)));
            CHECK_STATUS(nmz_net_build(bad), NMZ_ERR_STATE);
            nmz_net_free(bad);
        }
    }
    nmz_tensor_free(&x);
    nmz_tensor_free(&t);
    nmz_net_free(tied);
    nmz_net_free(untied);
}

/* -------------------------------------------------------- generation */

static nmz_net *gpt_with_vocab(const char *text, int items, int ctx, nmz_vocab **vout) {
    uint32_t *cp = NULL;
    size_t n = 0, bad = 0;
    nmz_vocab *v = NULL;
    nmz_net *net;
    nmz_rng r;
    if (nmz_utf8_decode(text, strlen(text), &cp, &n, &bad) != NMZ_OK) return NULL;
    nmz_vocab_build(&v, cp, n);
    free(cp);
    if (!v) return NULL;
    v->items = items;
    net = gpt_net(v->size, 8, ctx, 1, NMZ_POS_LEARNED, 2, 61);
    if (net) {
        nmz_rng_seed(&r, 62, 0);
        randomize_params(net, &r, 0.5); /* sharper, more varied predictions than a fresh init */
        nmz_net_set_vocab(net, v);
    }
    *vout = v;
    return net;
}

static void test_kv_cache(void) {
    nmz_vocab *v = NULL;
    nmz_net *net = gpt_with_vocab("the cat sat on the mat. a bat ate a rat.\n", 0, 16, &v);
    int cfg, r, slides = 0;
    CHECK(net != NULL);
    if (!net) {
        nmz_vocab_free(v);
        return;
    }
    for (cfg = 0; cfg < 4; cfg++) {
        nmz_gen_opts g = nmz_gen_defaults();
        char *c[3] = {NULL}, *f[3] = {NULL};
        g.seed = 70 + (uint64_t)cfg;
        g.temperature = 0.9f;
        g.length = cfg == 0 ? 10 : 45;                      /* 0: stays inside the window */
        g.context = cfg == 2 ? 8 : 0;                        /* 2: a smaller window than the model's 16 */
        g.prime = cfg == 3 ? "the cat sat on the mat. a b" : "th"; /* 3: a prime longer than the window */
        g.top_k = cfg == 1 ? 4 : 0;
        CHECK_OK(nmz_net_generate_batch(net, &g, 3, c, NULL));
        g.no_cache = 1;
        CHECK_OK(nmz_net_generate_batch(net, &g, 3, f, NULL));
        for (r = 0; r < 3; r++) {
            CHECK_MSG(c[r] && f[r] && !strcmp(c[r], f[r]), "config %d row %d: cache '%s' vs recompute '%s'", cfg, r,
                      c[r] ? c[r] : "", f[r] ? f[r] : "");
            free(c[r]);
            free(f[r]);
        }
        if (cfg) slides++;
    }
    {   /* items: rows finish at different steps and leave the batch (their cache rows too) */
        nmz_gen_opts g = nmz_gen_defaults();
        char *c[4] = {NULL}, *f[4] = {NULL};
        v->items = 1;
        nmz_net_set_vocab(net, v);
        g.stop_at_end = 1;
        g.length = 30;
        g.seed = 80;
        CHECK_OK(nmz_net_generate_batch(net, &g, 4, c, NULL));
        g.no_cache = 1;
        CHECK_OK(nmz_net_generate_batch(net, &g, 4, f, NULL));
        for (r = 0; r < 4; r++) {
            CHECK_MSG(c[r] && f[r] && !strcmp(c[r], f[r]), "items row %d: '%s' vs '%s'", r, c[r] ? c[r] : "",
                      f[r] ? f[r] : "");
            free(c[r]);
            free(f[r]);
        }
    }
    {   /* a batch row equals the single run with its seed */
        nmz_gen_opts g = nmz_gen_defaults();
        char *b[3] = {NULL}, *one = NULL;
        v->items = 0;
        nmz_net_set_vocab(net, v);
        g.length = 40;
        g.seed = 90;
        CHECK_OK(nmz_net_generate_batch(net, &g, 3, b, NULL));
        g.seed = 92;
        CHECK_OK(nmz_net_generate(net, &g, &one, NULL));
        CHECK(b[2] && one && !strcmp(b[2], one));
        for (r = 0; r < 3; r++) free(b[r]);
        free(one);
        g.context = 17;
        CHECK_STATUS(nmz_net_generate(net, &g, &one, NULL), NMZ_ERR_ARG); /* longer than the model's window */
    }
    test_note("KV cache == recompute: 4 configs x 3 rows (window 16 and 8, slides, long prime), items, batch rows");
    (void)slides;
    nmz_vocab_free(v);
    nmz_net_free(net);
}

/* ------------------------------------------------------------- AdamW */

static void test_adamw_by_hand(void) {
    int mode;
    for (mode = 0; mode < 2; mode++) { /* 0: matrices only (default), 1: decay_all */
        nmz_net *net = NULL;
        int i;
        int64_t in = 3;
        nmz_tensor x = NMZ_TENSOR_EMPTY, t = NMZ_TENSOR_EMPTY, w0 = NMZ_TENSOR_EMPTY, b0 = NMZ_TENSOR_EMPTY;
        int64_t xs[2] = {2, 3}, ts[2] = {2, 2};
        nmz_train_opts o = nmz_train_defaults();
        nmz_layer *l;
        nmz_rng r;
        const double lr = 0.1, wd = 0.5, eps = 1e-8;
        CHECK_OK(nmz_net_create(&net, 1, &in, 3));
        CHECK_OK(nmz_net_add(net, nmz_layer_dense(2, NMZ_INIT_AUTO)));
        CHECK_OK(nmz_net_build(net));
        l = nmz_net_layer(net, 0);
        nmz_rng_seed(&r, 7, 0);
        CHECK_OK(nmz_tensor_init(&x, 2, xs));
        CHECK_OK(nmz_tensor_init(&t, 2, ts));
        fill(&x, &r, -1, 1);
        fill(&t, &r, -1, 1);
        fill(nmz_layer_param_value(l, 1), &r, -1, 1);
        CHECK_OK(nmz_tensor_copy(&w0, nmz_layer_param_value(l, 0)));
        CHECK_OK(nmz_tensor_copy(&b0, nmz_layer_param_value(l, 1)));
        o.optimizer = NMZ_OPT_ADAMW;
        o.weight_decay = (float)wd;
        o.decay_all = mode;
        CHECK(nmz_layer_param_decays(l, 0, 0) == 1 && nmz_layer_param_decays(l, 1, 0) == 0);
        CHECK_OK(nmz_net_forward(net, &x, NULL));
        CHECK_OK(nmz_net_backward(net, &t, NULL));
        CHECK_OK(nmz_net_optimizer_step(net, &o, (float)lr));
        for (i = 0; i < 2; i++) {
            const nmz_tensor *v0 = i ? &b0 : &w0, *v1 = nmz_layer_param_value(l, i), *g = nmz_layer_param_grad(l, i);
            int64_t e;
            int decays = i == 0 || mode;
            for (e = 0; e < v0->size; e++) {
                /* step 1: m̂ = g, v̂ = g² (bias correction undoes the 1−β) */
                double gi = g->data[e], m = (1 - 0.9) * gi, vv = (1 - 0.999) * gi * gi;
                double mhat = m / (1 - 0.9), vhat = vv / (1 - 0.999);
                double want = v0->data[e] - lr * (mhat / (sqrt(vhat) + eps) + (decays ? wd * v0->data[e] : 0.0));
                CHECK_NEAR(v1->data[e], want, 2e-6);
            }
        }
        nmz_tensor_free(&x);
        nmz_tensor_free(&t);
        nmz_tensor_free(&w0);
        nmz_tensor_free(&b0);
        nmz_net_free(net);
    }
    {   /* embeddings and position tables are not decayed by default; an unused
         * embedding row (zero gradient) stays put, with decay_all it shrinks */
        int all;
        for (all = 0; all < 2; all++) {
            nmz_net *net = gpt_net(5, 4, 8, 1, NMZ_POS_LEARNED, 1, 71);
            nmz_tensor x = NMZ_TENSOR_EMPTY, t = NMZ_TENSOR_EMPTY;
            int64_t xs[2] = {1, 3}, ts[3] = {1, 3, 5};
            nmz_train_opts o = nmz_train_defaults();
            float before;
            nmz_rng r;
            CHECK(net != NULL);
            if (!net) return;
            CHECK(nmz_layer_param_decays(nmz_net_layer(net, 0), 0, 0) == 0); /* embedding */
            CHECK(nmz_layer_param_decays(nmz_net_layer(net, 1), 0, 0) == 0); /* posenc P   */
            CHECK(nmz_layer_param_decays(nmz_net_layer(net, 2), 0, 0) == 0); /* ln1.g      */
            CHECK(nmz_layer_param_decays(nmz_net_layer(net, 2), 2, 0) == 1); /* attn.W_qkv */
            CHECK(nmz_layer_param_decays(nmz_net_layer(net, 2), 3, 0) == 0); /* attn.b_qkv */
            nmz_rng_seed(&r, 72, 0);
            CHECK_OK(nmz_tensor_init(&x, 2, xs));
            CHECK_OK(nmz_tensor_init(&t, 3, ts));
            x.data[0] = 0, x.data[1] = 1, x.data[2] = 2;
            onehot_targets(&t, &r, 0);
            o.optimizer = NMZ_OPT_ADAMW;
            o.weight_decay = 0.5f;
            o.decay_all = all;
            /* untie: the tied output would give row 4 a gradient; look at the posenc row 7 instead */
            before = nmz_layer_param_value(nmz_net_layer(net, 1), 0)->data[7 * 4];
            CHECK_OK(nmz_net_forward(net, &x, NULL));
            CHECK_OK(nmz_net_backward(net, &t, NULL));
            CHECK_OK(nmz_net_optimizer_step(net, &o, 0.1f));
            {
                float after = nmz_layer_param_value(nmz_net_layer(net, 1), 0)->data[7 * 4];
                if (all)
                    CHECK_NEAR(after, before * (1 - 0.1 * 0.5), 1e-7);
                else
                    CHECK(after == before);
            }
            nmz_tensor_free(&x);
            nmz_tensor_free(&t);
            nmz_net_free(net);
        }
    }
}

static int collect_lr(const nmz_batch_info *bi, void *user) {
    float *lrs = user;
    lrs[(bi->epoch - 1) * bi->n_batches + bi->batch - 1] = bi->learning_rate;
    return 0;
}

static void test_warmup_cosine(void) {
    nmz_train_opts o = nmz_train_defaults();
    const double pi = 3.14159265358979323846;
    o.schedule = NMZ_SCHED_WARMUP_COSINE;
    o.learning_rate = 1.0f;
    o.min_lr = 0.1f;
    o.warmup_steps = 4;
    CHECK_NEAR(nmz_schedule_lr_step(&o, 1, 12, 3), 0.25, 1e-7);
    CHECK_NEAR(nmz_schedule_lr_step(&o, 3, 12, 3), 0.75, 1e-7);
    CHECK_NEAR(nmz_schedule_lr_step(&o, 4, 12, 3), 1.0, 1e-7);
    CHECK_NEAR(nmz_schedule_lr_step(&o, 5, 12, 3), 1.0, 1e-7); /* the cosine starts at η */
    CHECK_NEAR(nmz_schedule_lr_step(&o, 9, 12, 3), 0.1 + 0.45 * (1 + cos(pi / 2)), 1e-6);
    CHECK_NEAR(nmz_schedule_lr_step(&o, 12, 12, 3), 0.1 + 0.45 * (1 + cos(7 * pi / 8)), 1e-6); /* > η_min: no step is wasted */
    o.schedule = NMZ_SCHED_STEP; /* other schedules: per epoch, the epoch of the batch */
    o.step_size = 1;
    o.gamma = 0.5f;
    CHECK_NEAR(nmz_schedule_lr_step(&o, 4, 12, 3), 0.5, 1e-7);
    {   /* in training: one rate per batch, reported to on_batch */
        nmz_net *net = NULL;
        nmz_dataset *ds = NULL;
        int b;
        int64_t in = 2;
        float x[16], y[8], lrs[8];
        nmz_train_result res;
        for (b = 0; b < 8; b++) x[2 * b] = (float)b, x[2 * b + 1] = 1.0f, y[b] = 0.1f * b;
        CHECK_OK(nmz_net_create(&net, 1, &in, 5));
        CHECK_OK(nmz_net_add(net, nmz_layer_dense(1, NMZ_INIT_AUTO)));
        CHECK_OK(nmz_dataset_create(&ds, 8, 2, 1, x, y));
        o = nmz_train_defaults();
        o.optimizer = NMZ_OPT_ADAMW;
        o.weight_decay = 0.01f;
        o.schedule = NMZ_SCHED_WARMUP_COSINE;
        o.warmup_steps = 3;
        o.learning_rate = 0.01f;
        o.batch_size = 2; /* 4 batches per epoch, 2 epochs = 8 steps */
        o.max_epochs = 2;
        o.target_loss = 0;
        o.on_batch = collect_lr;
        o.user = lrs;
        CHECK_OK(nmz_net_train(net, ds, &o, &res));
        for (b = 0; b < 8; b++) CHECK_NEAR(lrs[b], nmz_schedule_lr_step(&o, b + 1, 8, 4), 1e-9);
        CHECK_NEAR(lrs[0], 0.01 / 3, 1e-9);
        CHECK_NEAR(lrs[2], 0.01, 1e-9);
        CHECK(lrs[7] > 0 && lrs[7] < 0.001);
        test_note("warm-up 3 + cosine, 8 batches: %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f", lrs[0], lrs[1], lrs[2],
                  lrs[3], lrs[4], lrs[5], lrs[6], lrs[7]);
        /* the settings are saved with the model */
        *nmz_net_train_config(net) = o;
        CHECK_OK(nmz_net_save(net, test_path("adamw.nmz")));
        {
            nmz_net *back = NULL;
            CHECK_OK(nmz_net_load(&back, test_path("adamw.nmz")));
            if (back) {
                const nmz_train_opts *bo = nmz_net_train_config(back);
                int64_t t1 = 0, t2 = 0;
                CHECK(bo->optimizer == NMZ_OPT_ADAMW && bo->schedule == NMZ_SCHED_WARMUP_COSINE);
                CHECK(bo->warmup_steps == 3 && bo->weight_decay == 0.01f && bo->decay_all == 0);
                CHECK(nmz_net_optimizer_state(back, &t1) == NMZ_OPT_ADAMW);
                nmz_net_optimizer_state(net, &t2);
                CHECK(t1 == 8 && t2 == 8);
                nmz_net_free(back);
            }
        }
        nmz_dataset_free(ds);
        nmz_net_free(net);
    }
}

/* the end rate and the warm-up as shares of the run: parsed (a percentage; a plain number is absolute and clears
 * it), worked out from the run's updates, followed by training, saved with the model and shown as settings */
static void test_schedule_of_the_run(void) {
    nmz_train_opts o = nmz_train_defaults();
    unsigned mask = 0;
    int i = 0;
    char d[600], v[32];
    char *a1[] = {"--warmup", "5%"}, *a2[] = {"--min-lr", "10%"}, *a3[] = {"--warmup", "40"},
         *a4[] = {"--min-lr", "0.0002"}, *bad[][2] = {{"--warmup", "0%"}, {"--warmup", "150%"}, {"--min-lr", "x%"}};
    CHECK(nmz_train_option(2, a1, &i, &o, &mask) == 1 && o.warmup_fraction == 0.05f && (mask & NMZ_SET_WARMUP));
    i = 0;
    CHECK(nmz_train_option(2, a2, &i, &o, &mask) == 1 && o.min_lr_fraction == 0.1f && (mask & NMZ_SET_SCHEDULE));
    o.schedule = NMZ_SCHED_WARMUP_COSINE;
    nmz_train_describe(&o, d, sizeof d);
    CHECK_MSG(strstr(d, "warm-up 5% of the updates then cosine to 10% of the rate (per batch)") != NULL, "%s", d);
    for (i = 0; i < 3; i++) {
        int at = 0;
        nmz_train_opts b = o;
        CHECK_MSG(nmz_train_option(2, bad[i], &at, &b, &mask) == -1, "%s %s", bad[i][0], bad[i][1]);
    }
    {
        nmz_train_opts r = o;
        r.learning_rate = 0.003f;
        nmz_train_resolve(&r, 7220); /* 361 batches x 20 epochs */
        CHECK_NEAR(r.min_lr, 0.0003, 1e-9);
        CHECK(r.warmup_steps == 361 && r.min_lr_fraction == 0.0f && r.warmup_fraction == 0.0f);
        nmz_train_describe(&r, d, sizeof d);
        CHECK_MSG(strstr(d, "warm-up 361 batches then cosine to 0.0003 (per batch)") != NULL, "%s", d);
        r = o;
        nmz_train_resolve(&r, 100);
        CHECK(r.warmup_steps == 10); /* at least 10 */
        r = o;
        nmz_train_resolve(&r, 6);
        CHECK(r.warmup_steps == 6); /* at most the run */
    }
    i = 0;
    CHECK(nmz_train_option(2, a3, &i, &o, &mask) == 1 && o.warmup_steps == 40 && o.warmup_fraction == 0.0f);
    i = 0;
    CHECK(nmz_train_option(2, a4, &i, &o, &mask) == 1 && o.min_lr == 0.0002f && o.min_lr_fraction == 0.0f);
    { /* the batches of an epoch as training counts them */
        nmz_dataset *ds = NULL;
        const nmz_dataset *parts[2];
        float x[16] = {0}, y[8] = {0};
        CHECK_OK(nmz_dataset_create(&ds, 8, 2, 1, x, y));
        parts[0] = parts[1] = ds;
        o = nmz_train_defaults();
        o.batch_size = 3;
        CHECK(nmz_train_batches(&o, parts, 1, NULL) == 3);
        CHECK(nmz_train_batches(&o, parts, 2, NULL) == 6);
        o.val_fraction = 0.25f; /* 6 of 8 train */
        CHECK(nmz_train_batches(&o, parts, 1, NULL) == 2);
        CHECK(nmz_train_batches(&o, parts, 1, ds) == 3); /* a separate validation set: all of them train */
        o.val_fraction = 0.0f;
        o.carry_state = 1; /* 6 of 8: what fills a batch */
        CHECK(nmz_train_batches(&o, parts, 1, NULL) == 2);
        nmz_dataset_free(ds);
    }
    { /* in training: 20 batches x 2 epochs, the warm-up half of them, the end a half of the rate */
        nmz_net *net = NULL, *back = NULL;
        nmz_dataset *ds = NULL;
        int b;
        int64_t in = 2;
        float x[80], y[40], lrs[40];
        nmz_train_result res;
        nmz_train_opts r;
        for (b = 0; b < 40; b++) x[2 * b] = (float)(b % 8), x[2 * b + 1] = 1.0f, y[b] = 0.1f * (float)(b % 8);
        CHECK_OK(nmz_net_create(&net, 1, &in, 5));
        CHECK_OK(nmz_net_add(net, nmz_layer_dense(1, NMZ_INIT_AUTO)));
        CHECK_OK(nmz_dataset_create(&ds, 40, 2, 1, x, y));
        o = nmz_train_defaults();
        o.optimizer = NMZ_OPT_ADAMW;
        o.schedule = NMZ_SCHED_WARMUP_COSINE;
        o.learning_rate = 0.01f;
        o.min_lr = 0.009f;       /* stale absolute values: the fractions win */
        o.warmup_steps = 3;
        o.min_lr_fraction = 0.5f;
        o.warmup_fraction = 0.5f;
        o.batch_size = 2;
        o.max_epochs = 2;
        o.target_loss = 0;
        o.on_batch = collect_lr;
        o.user = lrs;
        CHECK_OK(nmz_net_train(net, ds, &o, &res));
        r = o;
        nmz_train_resolve(&r, 40);
        CHECK(r.warmup_steps == 20 && r.min_lr == 0.005f);
        for (b = 0; b < 40; b++) CHECK_NEAR(lrs[b], nmz_schedule_lr_step(&r, b + 1, 40, 20), 1e-9);
        CHECK_NEAR(lrs[0], 0.01 / 20, 1e-9);
        CHECK_NEAR(lrs[19], 0.01, 1e-9);
        CHECK(lrs[39] > 0.005 && lrs[39] < 0.0051);
        /* saved with the model (section train_rel), shown and set as percentages */
        o.on_batch = NULL;
        o.user = NULL;
        *nmz_net_train_config(net) = o;
        CHECK_OK(nmz_net_save(net, test_path("rel.nmz")));
        CHECK_OK(nmz_net_load(&back, test_path("rel.nmz")));
        if (back) {
            const nmz_train_opts *bo = nmz_net_train_config(back);
            CHECK(bo->min_lr_fraction == 0.5f && bo->warmup_fraction == 0.5f && bo->warmup_steps == 3);
            CHECK_OK(nmz_net_train_setting(back, nmz_train_setting_index("warmup"), v, sizeof v));
            CHECK_MSG(!strcmp(v, "50%"), "warmup %s", v);
            CHECK_OK(nmz_net_train_setting(back, nmz_train_setting_index("min-lr"), v, sizeof v));
            CHECK_MSG(!strcmp(v, "50%"), "min-lr %s", v);
            CHECK_OK(nmz_net_set_train_setting(back, "warmup", "200"));
            CHECK_OK(nmz_net_set_train_setting(back, "min-lr", "5%"));
            CHECK(bo->warmup_steps == 200 && bo->warmup_fraction == 0.0f && bo->min_lr_fraction == 0.05f);
            nmz_net_free(back);
        }
        nmz_dataset_free(ds);
        nmz_net_free(net);
    }
    { /* a value the caller sets wins over the stored share: a program written for 2.0 copies the stored configuration
       * and sets warmup_steps or min_lr alone */
        nmz_net *net = NULL;
        nmz_dataset *ds = NULL;
        int b;
        int64_t in = 2;
        float x[80], y[40], lrs[40];
        nmz_train_result res;
        nmz_train_opts p, r;
        for (b = 0; b < 40; b++) x[2 * b] = (float)(b % 8), x[2 * b + 1] = 1.0f, y[b] = 0.1f * (float)(b % 8);
        CHECK_OK(nmz_net_create(&net, 1, &in, 5));
        CHECK_OK(nmz_net_add(net, nmz_layer_dense(1, NMZ_INIT_AUTO)));
        CHECK_OK(nmz_dataset_create(&ds, 40, 2, 1, x, y));
        o = nmz_train_defaults();
        o.optimizer = NMZ_OPT_ADAMW;
        o.schedule = NMZ_SCHED_WARMUP_COSINE;
        o.learning_rate = 0.01f;
        o.min_lr = 0.009f;
        o.warmup_steps = 3;
        o.min_lr_fraction = 0.5f; /* stored: half the updates, half the rate */
        o.warmup_fraction = 0.5f;
        o.batch_size = 2;
        o.max_epochs = 2;
        o.target_loss = 0;
        *nmz_net_train_config(net) = o;
        p = *nmz_net_train_config(net); /* as stored: the shares */
        p.on_batch = collect_lr;
        p.user = lrs;
        CHECK_OK(nmz_net_train(net, ds, &p, &res));
        CHECK_NEAR(lrs[0], 0.01 / 20, 1e-9);
        CHECK(lrs[39] > 0.005 && lrs[39] < 0.0051);
        p.warmup_steps = 4; /* both set by the caller: both win */
        p.min_lr = 0.002f;
        CHECK_OK(nmz_net_train(net, ds, &p, &res));
        r = p;
        r.min_lr_fraction = r.warmup_fraction = 0.0f;
        for (b = 0; b < 40; b++) CHECK_NEAR(lrs[b], nmz_schedule_lr_step(&r, b + 1, 40, 20), 1e-9);
        CHECK_NEAR(lrs[0], 0.01 / 4, 1e-9);
        CHECK_NEAR(lrs[3], 0.01, 1e-9);
        CHECK(lrs[39] > 0.002 && lrs[39] < 0.0021);
        p = *nmz_net_train_config(net); /* the warm-up alone: the end rate stays a share */
        p.warmup_steps = 4;
        p.on_batch = collect_lr;
        p.user = lrs;
        CHECK_OK(nmz_net_train(net, ds, &p, &res));
        CHECK_NEAR(lrs[0], 0.01 / 4, 1e-9);
        CHECK(lrs[39] > 0.005 && lrs[39] < 0.0051);
        CHECK(nmz_net_train_config(net)->warmup_fraction == 0.5f && nmz_net_train_config(net)->warmup_steps == 3);
        nmz_dataset_free(ds);
        nmz_net_free(net);
    }
    { /* a file written before the shares were stored (2.0.0's text Transformer: warm-up 10, end rate 0.0001) takes
       * a new model's shares; saving writes them */
        nmz_net *old = NULL, *back = NULL;
        CHECK_OK(nmz_net_load(&old, "tests/data/v3_2.0.0_text_transformer.nmz"));
        if (old) {
            const nmz_train_opts *t = nmz_net_train_config(old);
            CHECK(t->schedule == NMZ_SCHED_WARMUP_COSINE && t->min_lr_fraction == 0.1f && t->warmup_fraction == 0.05f);
            CHECK_OK(nmz_net_save(old, test_path("rel_old.nmz")));
            CHECK_OK(nmz_net_load(&back, test_path("rel_old.nmz")));
            if (back) {
                t = nmz_net_train_config(back);
                CHECK(t->min_lr_fraction == 0.1f && t->warmup_fraction == 0.05f);
                nmz_net_free(back);
            }
            /* absolute values chosen: the section keeps 0 and 0, so a new model's shares are not taken again */
            CHECK_OK(nmz_net_set_train_setting(old, "warmup", "10"));
            CHECK_OK(nmz_net_set_train_setting(old, "min-lr", "0.0001"));
            CHECK_OK(nmz_net_save(old, test_path("rel_old.nmz")));
            CHECK_OK(nmz_net_load(&back, test_path("rel_old.nmz")));
            if (back) {
                t = nmz_net_train_config(back);
                CHECK(t->min_lr_fraction == 0.0f && t->warmup_fraction == 0.0f && t->warmup_steps == 10);
                nmz_net_free(back);
            }
            nmz_net_free(old);
        }
        CHECK_OK(nmz_net_load(&old, "tests/data/v3_names_en.nmz")); /* a recurrent text model: none */
        if (old) {
            const nmz_train_opts *t = nmz_net_train_config(old);
            CHECK(t->min_lr_fraction == 0.0f && t->warmup_fraction == 0.0f);
            nmz_net_free(old);
        }
    }
}

/* --------------------------------------------------------- save/load */

static void test_gpt_save_load(void) {
    nmz_vocab *v = NULL;
    nmz_net *net = gpt_with_vocab("abcabcabd\n", 0, 12, &v), *back = NULL;
    nmz_tensor x = NMZ_TENSOR_EMPTY, keep = NMZ_TENSOR_EMPTY;
    const nmz_tensor *y;
    int i;
    int64_t xs[2] = {2, 5};
    nmz_rng r;
    CHECK(net != NULL);
    if (!net) {
        nmz_vocab_free(v);
        return;
    }
    nmz_rng_seed(&r, 3, 3);
    CHECK_OK(nmz_tensor_init(&x, 2, xs));
    fill_ids(&x, &r, v->size);
    CHECK_OK(nmz_net_forward(net, &x, &y));
    CHECK_OK(nmz_tensor_copy(&keep, y));
    CHECK_OK(nmz_net_save(net, test_path("gpt.nmz")));
    CHECK_OK(nmz_net_load(&back, test_path("gpt.nmz")));
    if (back) {
        CHECK(nmz_net_layer_count(back) == nmz_net_layer_count(net));
        CHECK(nmz_net_param_count(back) == nmz_net_param_count(net));
        CHECK(nmz_net_context_length(back) == 12);
        for (i = 0; i < nmz_net_layer_count(net); i++) {
            char d1[128], d2[128];
            nmz_layer_describe(nmz_net_layer(net, i), d1, sizeof d1);
            nmz_layer_describe(nmz_net_layer(back, i), d2, sizeof d2);
            CHECK_MSG(!strcmp(d1, d2), "layer %d: '%s' vs '%s'", i, d1, d2);
        }
        CHECK_OK(nmz_net_forward(back, &x, &y));
        CHECK(memcmp(keep.data, y->data, keep.size * sizeof(float)) == 0);
        nmz_net_free(back);
    }
    {
        char d[128];
        nmz_layer_describe(nmz_net_layer(net, 2), d, sizeof d);
        test_note("%s", d);
    }
    nmz_tensor_free(&x);
    nmz_tensor_free(&keep);
    nmz_vocab_free(v);
    nmz_net_free(net);
}

/* nmz_net_grow: new blocks after the last pass their input through, so the outputs are the same; the old weights
 * keep their Adam state (a step moves them as it moves the ungrown net's); saved and read back, the same */
static void adam_step(nmz_net *net, const nmz_tensor *x, const nmz_tensor *t) {
    nmz_train_opts o = nmz_train_defaults();
    o.optimizer = NMZ_OPT_ADAM;
    CHECK_OK(nmz_net_forward(net, x, NULL));
    CHECK_OK(nmz_net_backward(net, t, NULL));
    CHECK_OK(nmz_net_optimizer_step(net, &o, 0.01f));
}

static void same_params(nmz_net *a, int from_a, nmz_net *b, int from_b, int layers, const char *what) {
    int i, j;
    for (i = 0; i < layers; i++)
        for (j = 0; j < nmz_layer_param_count(nmz_net_layer(a, from_a + i)); j++) {
            const nmz_tensor *p = nmz_layer_param_value(nmz_net_layer(a, from_a + i), j);
            const nmz_tensor *q = nmz_layer_param_value(nmz_net_layer(b, from_b + i), j);
            CHECK_MSG(p->size == q->size && !memcmp(p->data, q->data, p->size * sizeof(float)), "%s: layer %d param %d",
                      what, from_a + i, j);
        }
}

static void test_grow(void) {
    nmz_vocab *v = NULL;
    nmz_net *net = gpt_with_vocab("abcabcabd\n", 0, 12, &v), *ref = NULL, *back = NULL, *dense = NULL;
    nmz_tensor x = NMZ_TENSOR_EMPTY, t = NMZ_TENSOR_EMPTY, keep = NMZ_TENSOR_EMPTY;
    const nmz_tensor *y;
    int n0, k;
    int64_t xs[2] = {2, 6}, ts[3], in = 3;
    int64_t blk = 0, p0;
    char line[200], d0[128], d[128];
    nmz_rng r;
    CHECK(net != NULL);
    if (!net) {
        nmz_vocab_free(v);
        return;
    }
    ts[0] = 2, ts[1] = 6, ts[2] = v->size;
    nmz_rng_seed(&r, 5, 5);
    CHECK_OK(nmz_tensor_init(&x, 2, xs));
    CHECK_OK(nmz_tensor_init(&t, 3, ts));
    fill_ids(&x, &r, v->size);
    onehot_targets(&t, &r, 0);
    adam_step(net, &x, &t);
    adam_step(net, &x, &t); /* an Adam state */
    CHECK_OK(nmz_net_save(net, test_path("grow0.nmz")));
    CHECK_OK(nmz_net_load(&ref, test_path("grow0.nmz")));
    CHECK_OK(nmz_net_forward(net, &x, &y));
    CHECK_OK(nmz_tensor_copy(&keep, y));
    n0 = nmz_net_layer_count(net);
    p0 = nmz_net_param_count(net);
    nmz_layer_describe(nmz_net_layer(net, 3), d0, sizeof d0);
    for (k = 0; k < nmz_layer_param_count(nmz_net_layer(net, 3)); k++) blk += nmz_layer_param_value(nmz_net_layer(net, 3), k)->size;
    CHECK(nmz_net_grow(net, 0) == NMZ_ERR_ARG);
    CHECK_OK(nmz_net_grow(net, 3));
    CHECK(nmz_net_layer_count(net) == n0 + 3);
    CHECK(nmz_net_param_count(net) == p0 + 3 * blk);
    for (k = 4; k < 7; k++) {
        nmz_layer_describe(nmz_net_layer(net, k), d, sizeof d);
        CHECK_MSG(!strcmp(d, d0), "block %d: '%s', not '%s'", k, d, d0);
    }
    nmz_net_text_line(net, line, sizeof line);
    CHECK_MSG(strstr(line, "block 8 x5") != NULL, "%s", line);
    CHECK_OK(nmz_net_forward(net, &x, &y));
    CHECK(y->size == keep.size && !memcmp(y->data, keep.data, keep.size * sizeof(float)));
    /* the same step: the old weights move as the ungrown net's (their state kept), the new blocks start to learn */
    adam_step(net, &x, &t);
    adam_step(ref, &x, &t);
    same_params(net, 0, ref, 0, 4, "below");
    same_params(net, 7, ref, 4, n0 - 4, "above");
    CHECK(nmz_layer_param_value(nmz_net_layer(net, 5), 4)->data[0] != 0.0f); /* attn.W_o moved */
    CHECK_OK(nmz_net_save(net, test_path("grow1.nmz")));
    CHECK(nmz_net_param_bytes(net) == nmz_net_param_count(net) * sizeof(float));
    { /* a structure alone grows as the net does, and tells what its values would take */
        nmz_net *shape = NULL;
        CHECK_OK(nmz_net_load_structure(&shape, test_path("grow1.nmz")));
        if (shape) {
            CHECK_OK(nmz_net_grow(shape, 2));
            CHECK(nmz_net_param_count(shape) == p0 + 5 * blk);
            CHECK(nmz_net_param_bytes(shape) == (p0 + 5 * blk) * sizeof(float));
            nmz_net_free(shape);
        }
    }
    CHECK_OK(nmz_net_load(&back, test_path("grow1.nmz")));
    if (back) {
        CHECK(nmz_net_layer_count(back) == n0 + 3);
        adam_step(back, &x, &t);
        adam_step(net, &x, &t);
        same_params(net, 0, back, 0, n0 + 3, "read back");
    }
    /* no fixed bound on the blocks (once 100,000 layers, 1000 a grow): more than 1000 at once; the memory they take
     * is checked before any is made: far too many are refused with what they need, and the net stays as it was */
    k = nmz_net_layer_count(net);
    CHECK_OK(nmz_net_grow(net, 1001));
    CHECK(nmz_net_layer_count(net) == k + 1001);
    CHECK_OK(nmz_net_forward(net, &x, &y));
    CHECK(y->size == keep.size);
    k = nmz_net_layer_count(net);
    p0 = nmz_net_param_count(net);
    CHECK(nmz_net_grow(net, 2000000000) == NMZ_ERR_NOMEM);
    CHECK_MSG(strstr(nmz_last_error(), "the blocks to add needs") != NULL, "%s", nmz_last_error());
    CHECK(nmz_net_layer_count(net) == k && nmz_net_param_count(net) == p0);
    CHECK(nmz_net_grow(net, 2147483647) == NMZ_ERR_ARG); /* (more layers than an int counts) */
    CHECK_OK(nmz_net_forward(net, &x, &y));
    CHECK_OK(nmz_net_create(&dense, 1, &in, 1));
    CHECK_OK(nmz_net_add(dense, nmz_layer_dense(2, NMZ_INIT_AUTO)));
    CHECK(nmz_net_grow(dense, 1) == NMZ_ERR_ARG);
    CHECK(strstr(nmz_last_error(), "no Transformer blocks") != NULL);
    nmz_net_free(dense);
    nmz_net_free(back);
    nmz_net_free(ref);
    nmz_net_free(net);
    nmz_tensor_free(&x);
    nmz_tensor_free(&t);
    nmz_tensor_free(&keep);
    nmz_vocab_free(v);
}

/* a model written by an older library (commit 348bcaf): embed, lstm,
 * dropout, gru, dense — Adam state included */
static void test_format3_text_file_loads(void) {
    static const char *const want[4] = {"tgLalret\n", "rCcMlaaashdlJade\n", "WLasrSmd\n", "eFkiHbni\n"};
    nmz_net *net = NULL;
    nmz_gen_opts g = nmz_gen_defaults();
    int s;
    CHECK_OK(nmz_net_load(&net, "tests/data/v3_names_en.nmz"));
    if (!net) return;
    CHECK(nmz_net_layer_count(net) == 6);
    CHECK(!strcmp(nmz_layer_type(nmz_net_layer(net, 1)), "lstm") && !strcmp(nmz_layer_type(nmz_net_layer(net, 3)), "gru"));
    CHECK(nmz_net_optimizer_state(net, NULL) == NMZ_OPT_ADAM);
    CHECK(nmz_net_train_config(net)->weight_decay == 0.0f && nmz_net_train_config(net)->warmup_steps == 0);
    CHECK(nmz_net_context_length(net) == 0);
    g.stop_at_end = 1;
    g.length = 64;
    for (s = 0; s < 4; s++) {
        char *out = NULL;
        g.seed = (uint64_t)(3 + s);
        CHECK_OK(nmz_net_generate(net, &g, &out, NULL));
        CHECK_MSG(out && !strcmp(out, want[s]), "seed %d: '%s'", 3 + s, out ? out : "");
        free(out);
    }
    {
        char *out = NULL;
        g = nmz_gen_defaults();
        g.seed = 9;
        g.length = 30;
        g.prime = "Ma";
        g.temperature = 0.8f;
        g.top_k = 5;
        CHECK_OK(nmz_net_generate(net, &g, &out, NULL));
        CHECK(out && !strcmp(out, "n\n\neaa\neni\n\naaa\naaa\neae\nin\naei"));
        free(out);
    }
    nmz_net_free(net);
}

/* the attention trace event: weights sum to 1 over visible keys, 0 beyond */
static void test_attention_trace(void) {
    nmz_vocab *v = NULL;
    nmz_net *net = gpt_with_vocab("abcd\n", 0, 8, &v);
    nmz_trace_recorder *rec = NULL;
    nmz_tensor x = NMZ_TENSOR_EMPTY;
    int found = 0, n_ln = 0, n_block = 0;
    int64_t xs[2] = {1, 5};
    size_t i;
    CHECK(net != NULL);
    if (!net) {
        nmz_vocab_free(v);
        return;
    }
    CHECK_OK(nmz_trace_recorder_create(&rec));
    CHECK_OK(nmz_tensor_init(&x, 2, xs));
    for (i = 0; i < 5; i++) x.data[i] = (float)(i % 4);
    nmz_net_set_trace(net, nmz_trace_recorder_fn, rec);
    CHECK_OK(nmz_net_forward(net, &x, NULL));
    nmz_net_set_trace(net, NULL, NULL);
    for (i = 0; i < nmz_trace_recorder_count(rec); i++) {
        const nmz_trace_event *ev = nmz_trace_recorder_get(rec, i);
        if (!strcmp(ev->layer_type, "layernorm") && ev->detail && !strncmp(ev->detail, "ln", 2)) n_ln++;
        if (!strcmp(ev->layer_type, "block")) n_block++;
        if (!strcmp(ev->layer_type, "attention")) {
            const nmz_tensor *w = nmz_trace_find(ev, "weights"), *sc = nmz_trace_find(ev, "scores");
            int t, j, ok = 1;
            CHECK(ev->detail && !strcmp(ev->detail, "attn"));
            CHECK(w && sc && w->rank == 4 && w->shape[1] == 2 && w->shape[2] == 5 && w->shape[3] == 5);
            if (!w || w->rank != 4) continue;
            for (t = 0; t < 5; t++) {
                double sum = 0;
                for (j = 0; j < 5; j++) {
                    float a = w->data[t * 5 + j];
                    if (j > t) ok &= a == 0.0f;
                    sum += a;
                }
                ok &= fabs(sum - 1.0) < 1e-6;
            }
            CHECK(ok);
            found++;
        }
    }
    CHECK(found == 2 && n_block == 2 && n_ln == 4);
    nmz_tensor_free(&x);
    nmz_trace_recorder_free(rec);
    nmz_vocab_free(v);
    nmz_net_free(net);
}

/* ------------------------------------------------ generation */

int nmz__sample_token(const float *z, int V, const nmz_gen_opts *o, const unsigned char *seen, nmz_rng *rng,
                      double *probs); /* generate.c (internal) */

/* top-p and the repetition penalty against distributions computed by hand */
static void test_gen_sampler_by_hand(void) {
    const double p0[5] = {0.15, 0.5, 0.05, 0.2, 0.1}; /* sorted: 1 (.5), 3 (.2), 0 (.15), 4 (.1), 2 (.05) */
    float z[5];
    double probs[5], want[5], cnt[5] = {0};
    nmz_gen_opts o = nmz_gen_defaults();
    nmz_rng r;
    unsigned char seen[5] = {0, 1, 0, 0, 0};
    int k, n;
    for (k = 0; k < 5; k++) z[k] = (float)log(p0[k]);
    /* top-p 0.8: .5 + .2 = .7 < .8, + .15 = .85: tokens 1, 3, 0 kept, renormalised over .85 */
    o.top_p = 0.8f;
    nmz_rng_seed(&r, 5, 0);
    nmz__sample_token(z, 5, &o, NULL, &r, probs);
    for (k = 0; k < 5; k++) want[k] = (k == 1 || k == 3 || k == 0) ? p0[k] / 0.85 : 0.0;
    for (k = 0; k < 5; k++) CHECK(fabs(probs[k] - want[k]) < 1e-6);
    /* and drawn as often as that, over 200,000 draws (within 4.5 standard deviations) */
    for (n = 0; n < 200000; n++) cnt[nmz__sample_token(z, 5, &o, NULL, &r, probs)] += 1.0;
    for (k = 0; k < 5; k++) CHECK(fabs(cnt[k] / 200000.0 - want[k]) < 4.5 * sqrt(want[k] * (1 - want[k]) / 200000.0) + 1e-9);
    /* top-p exactly at a boundary (.7): the token that reaches it is the last one kept */
    o.top_p = 0.7f;
    nmz__sample_token(z, 5, &o, NULL, &r, probs);
    CHECK(probs[1] > 0 && probs[3] > 0 && probs[0] == 0.0 && fabs(probs[1] - 0.5 / 0.7) < 1e-6);
    /* top-k 3 then top-p 0.9: of .5, .2, .15 (sum .85), 90% is .765: all three */
    o.top_k = 3;
    o.top_p = 0.9f;
    nmz__sample_token(z, 5, &o, NULL, &r, probs);
    CHECK(probs[4] == 0.0 && probs[2] == 0.0 && fabs(probs[0] - 0.15 / 0.85) < 1e-6);
    /* the penalty: token 1 (logit log .5 < 0) is multiplied by 2: exp(2 log .5) = .25 before normalising */
    o.top_k = 0;
    o.top_p = 0.0f;
    o.repetition_penalty = 2.0f;
    nmz__sample_token(z, 5, &o, seen, &r, probs);
    {
        double t = 0.15 + 0.25 + 0.05 + 0.2 + 0.1;
        CHECK(fabs(probs[1] - 0.25 / t) < 1e-6 && fabs(probs[3] - 0.2 / t) < 1e-6);
    }
    /* a positive logit is divided: z = 2 → 1 */
    {
        float z2[3] = {2.0f, 0.0f, 1.0f};
        unsigned char s2[3] = {1, 0, 0};
        double t = exp(1.0) + 1.0 + exp(1.0);
        nmz__sample_token(z2, 3, &o, s2, &r, probs);
        CHECK(fabs(probs[0] - exp(1.0) / t) < 1e-9 && fabs(probs[1] - 1.0 / t) < 1e-9);
    }
}

typedef struct capture {
    char buf[4096];
    size_t n;
    int pieces;
} capture;

static int on_piece(void *user, const char *p, size_t n) {
    capture *c = user;
    if (c->n + n < sizeof c->buf) {
        memcpy(c->buf + c->n, p, n);
        c->n += n;
        c->buf[c->n] = '\0';
    }
    c->pieces++;
    return 0;
}

/* stop texts: the output ends before the first of them; streaming gives the same text in pieces, never a
 * stop text; the same seed gives the same text */
static void test_gen_stops_stream(void) {
    nmz_vocab *v = NULL;
    nmz_net *net = gpt_with_vocab("the cat sat on the mat. a bat ate a rat.\n", 0, 64, &v);
    nmz_gen_opts g = nmz_gen_defaults();
    char *full = NULL, *cut = NULL, *again = NULL, a[3] = "", b[4] = "";
    const char *stops[2];
    size_t first, at;
    capture c;
    CHECK(net != NULL);
    if (!net) {
        nmz_vocab_free(v);
        return;
    }
    g.prime = "the ";
    g.length = 60;
    g.seed = 9;
    g.top_p = 0.9f;
    g.repetition_penalty = 1.3f;
    CHECK_OK(nmz_net_generate(net, &g, &full, NULL));
    CHECK_OK(nmz_net_generate(net, &g, &again, NULL));
    CHECK(full && again && !strcmp(full, again)); /* the seed decides */
    if (full && strlen(full) > 20) { /* two texts from its middle: the earlier one ends the output */
        memcpy(a, full + 12, 2);
        memcpy(b, full + 6, 3);
        stops[0] = a;
        stops[1] = b;
        g.stops = stops;
        g.n_stops = 2;
        memset(&c, 0, sizeof c);
        g.on_text = on_piece;
        g.user = &c;
        CHECK_OK(nmz_net_generate(net, &g, &cut, NULL));
        first = strlen(full);
        if ((at = (size_t)(strstr(full, a) ? strstr(full, a) - full : (ptrdiff_t)first)) < first) first = at;
        if ((at = (size_t)(strstr(full, b) ? strstr(full, b) - full : (ptrdiff_t)first)) < first) first = at;
        CHECK(cut && strlen(cut) == first && !strncmp(cut, full, first));
        CHECK(cut && !strcmp(c.buf, cut) && c.pieces >= 1);   /* streamed: the same text */
        CHECK(!strstr(c.buf, a) && !strstr(c.buf, b));      /* never a stop text */
    }
    free(full);
    free(again);
    free(cut);
    nmz_net_free(net);
    nmz_vocab_free(v);
}

/* the penalty steers away from what the text already holds: over 50 short texts of a 30-character
 * vocabulary, more of the characters drawn are new to their text */
static void test_gen_penalty_effect(void) {
    nmz_vocab *v = NULL;
    nmz_net *net = gpt_with_vocab("abcdefghijklmnopqrstuvwxyz .,\n", 0, 64, &v);
    int pen, r, fresh[2] = {0, 0};
    if (!net) {
        nmz_vocab_free(v);
        return;
    }
    for (pen = 0; pen < 2; pen++)
        for (r = 0; r < 50; r++) {
            nmz_gen_opts g = nmz_gen_defaults();
            char *out = NULL;
            int seenc[256] = {0};
            size_t i;
            g.prime = "a";
            g.length = 12;
            g.seed = 100 + (uint64_t)r;
            g.repetition_penalty = pen ? 5.0f : 1.0f;
            seenc['a'] = 1;
            CHECK_OK(nmz_net_generate(net, &g, &out, NULL));
            for (i = 0; out && out[i]; i++) fresh[pen] += !seenc[(unsigned char)out[i]]++;
            free(out);
        }
    printf("(characters new to their text: %d of 600 -> %d with penalty 5) ", fresh[0], fresh[1]);
    CHECK(fresh[1] > fresh[0]);
    { /* the penalty's range (2.3.0): past 2.2's 100 taken; below 1 (but 0), or not finite, refused */
        nmz_gen_opts g = nmz_gen_defaults();
        char *out = NULL;
        g.prime = "a";
        g.length = 4;
        g.repetition_penalty = 1000.0f;
        CHECK_OK(nmz_net_generate(net, &g, &out, NULL));
        free(out);
        out = NULL;
        g.repetition_penalty = 0.5f;
        CHECK(nmz_net_generate(net, &g, &out, NULL) != NMZ_OK && strstr(nmz_last_error(), "1 or more"));
        g.repetition_penalty = INFINITY;
        CHECK(nmz_net_generate(net, &g, &out, NULL) != NMZ_OK);
        free(out);
    }
    nmz_net_free(net);
    nmz_vocab_free(v);
}

/* sessions: the cache kept between calls; with the reference kernels the text equals a fresh run's */
static void test_gen_session(void) {
    nmz_vocab *v = NULL, *v2 = NULL;
    nmz_net *net = gpt_with_vocab("the cat sat on the mat. a bat ate a rat.\n", 0, 64, &v);
    nmz_net *twin = gpt_with_vocab("the cat sat on the mat. a bat ate a rat.\n", 0, 64, &v2); /* the same weights */
    nmz_gen_session *ss = NULL;
    nmz_gen_opts g = nmz_gen_defaults();
    char *o1 = NULL, *o2 = NULL, *f2 = NULL, *o3 = NULL, *f3 = NULL, *o4 = NULL, prime2[256], prime3[256];
    if (!net || !twin) {
        nmz_net_free(net);
        nmz_net_free(twin);
        nmz_vocab_free(v);
        nmz_vocab_free(v2);
        return;
    }
    CHECK_OK(nmz_gen_session_new(net, &ss));
    if (!ss) return;
    g.length = 12;
    g.seed = 3;
    g.prime = "the cat ";
    CHECK_OK(nmz_gen_session_generate(ss, &g, &o1, NULL));
    CHECK(nmz_gen_session_reused(ss) == 0 && nmz_gen_session_cached(ss) == 8 + 12 - 1); /* the last token is not fed */
    /* the next prime extends the text: only the new part is fed */
    snprintf(prime2, sizeof prime2, "the cat %s on the ", o1 ? o1 : "");
    g.prime = prime2;
    g.seed = 4;
    CHECK_OK(nmz_gen_session_generate(ss, &g, &o2, NULL));
    CHECK(nmz_gen_session_reused(ss) == 8 + 12 - 1);
    CHECK_OK(nmz_net_generate(twin, &g, &f2, NULL)); /* from scratch, on the twin: the session's net stays its own */
    CHECK(o2 && f2 && !strcmp(o2, f2)); /* the reference kernels: the same text as from scratch */
    /* a prime that leaves the text halfway: the cache is cut back to the common part */
    snprintf(prime3, sizeof prime3, "the cat %.4s on a rat", o1 ? o1 : "");
    g.prime = prime3;
    CHECK_OK(nmz_gen_session_generate(ss, &g, &o3, NULL));
    CHECK(nmz_gen_session_reused(ss) > 8 && nmz_gen_session_reused(ss) < (int)strlen(prime3));
    CHECK_OK(nmz_net_generate(twin, &g, &f3, NULL));
    CHECK(o3 && f3 && !strcmp(o3, f3));
    /* after training (the weights changed), nothing is reused */
    { /* one step of training on a few tokens */
        nmz_tensor x = NMZ_TENSOR_EMPTY, t = NMZ_TENSOR_EMPTY;
        const nmz_tensor *y = NULL;
        int k;
        int64_t xs[2] = {1, 4}, ts[3] = {1, 4, v->size};
        double loss = 0;
        nmz_tensor_init(&x, 2, xs);
        nmz_tensor_init(&t, 3, ts);
        for (k = 0; k < 4; k++) {
            x.data[k] = (float)(k % v->size);
            t.data[(size_t)k * v->size + (size_t)((k + 1) % v->size)] = 1.0f;
        }
        nmz_gen_session_reset(ss); /* the net is used for something else: the session lets its state go */
        CHECK_OK(nmz_net_forward(net, &x, &y));
        CHECK_OK(nmz_net_backward(net, &t, &loss));
        CHECK_OK(nmz_net_update(net, 0.1f, 0.0f));
        nmz_tensor_free(&x);
        nmz_tensor_free(&t);
        CHECK_OK(nmz_gen_session_generate(ss, &g, &o4, NULL));
        CHECK(nmz_gen_session_reused(ss) == 0);
    }
    nmz_gen_session_free(ss);
    free(o1);
    free(o2);
    free(f2);
    free(o3);
    free(f3);
    free(o4);
    nmz_net_free(net);
    nmz_net_free(twin);
    nmz_vocab_free(v);
    nmz_vocab_free(v2);
}

/* ------------------------------------------------------- attention modes */

/* the core over the first Tf positions seeing one another: query t's weights are > 0 exactly on keys
 * 0 … max(Tp + t, Tf − 1) and sum to 1 (causal Tf 0, full Tf Tk, a prefix between, with and without cached
 * positions); the fast core and the backward equal the reference's */
static void test_attention_modes_core(void) {
    static const int cases[][2] = {{0, 0}, {0, 3}, {0, 6}, {2, 4}, {2, 8}, {3, 2}}; /* Tp, Tf */
    const int B = 2, H = 2, T = 6, d = 4, E = H * d;
    size_t c;
    nmz_rng r;
    nmz_rng_seed(&r, 81, 1);
    for (c = 0; c < sizeof cases / sizeof cases[0]; c++) {
        const int Tp = cases[c][0], Tf = cases[c][1], Tk = Tp + T;
        const nmz_attn_dims g = {B, H, 1, T, Tk, Tp, d, (size_t)E, (size_t)2 * E, (size_t)E, (size_t)E, Tf};
        const size_t nq = (size_t)B * T * E, nkv = (size_t)B * Tk * 2 * E, nP = (size_t)B * H * T * Tk;
        float *q = malloc(nq * 4), *kv = malloc(nkv * 4), *P1 = malloc(nP * 4), *P2 = malloc(nP * 4);
        float *c1 = malloc(nq * 4), *c2 = malloc(nq * 4), *dc = malloc(nq * 4), *dP1 = malloc(nP * 4);
        float *dP2 = malloc(nP * 4), *dq1 = calloc(nq, 4), *dq2 = calloc(nq, 4), *dkv1 = calloc(nkv, 4);
        float *dkv2 = calloc(nkv, 4);
        double worst = 0;
        int b, h, t, j, mask = 1, sums = 1;
        size_t i;
        CHECK(q && kv && P1 && P2 && c1 && c2 && dc && dP1 && dP2 && dq1 && dq2 && dkv1 && dkv2);
        if (!(q && kv && P1 && P2 && c1 && c2 && dc && dP1 && dP2 && dq1 && dq2 && dkv1 && dkv2)) return;
        for (i = 0; i < nq; i++) q[i] = (float)(2 * nmz_rng_uniform(&r) - 1), dc[i] = (float)(2 * nmz_rng_uniform(&r) - 1);
        for (i = 0; i < nkv; i++) kv[i] = (float)(2 * nmz_rng_uniform(&r) - 1);
        nmz__ref_attend(&g, q, kv, P1, NULL, c1);
        nmz__fast_attend(&g, q, kv, P2, c2);
        for (b = 0; b < B; b++)
            for (h = 0; h < H; h++)
                for (t = 0; t < T; t++) {
                    const float *p = P1 + (((size_t)b * H + h) * T + t) * Tk;
                    const int last = Tp + t > Tf - 1 ? Tp + t : Tf - 1;
                    double sum = 0;
                    for (j = 0; j < Tk; j++) {
                        mask &= (p[j] > 0.0f) == (j <= last);
                        sum += p[j];
                    }
                    sums &= fabs(sum - 1.0) < 1e-6;
                }
        CHECK_MSG(mask, "Tp %d Tf %d: weights not > 0 exactly on keys 0 ... max(Tp + t, Tf - 1)", Tp, Tf);
        CHECK_MSG(sums, "Tp %d Tf %d: a row of weights does not sum to 1", Tp, Tf);
        for (i = 0; i < nP; i++) worst = fmax(worst, fabs(P1[i] - P2[i]));
        for (i = 0; i < nq; i++) worst = fmax(worst, fabs(c1[i] - c2[i]));
        CHECK_OK(nmz__ref_attend_back(&g, q, kv, P1, dc, dP1, dq1, dkv1));
        CHECK_OK(nmz__fast_attend_back(&g, q, kv, P1, dc, dP2, dq2, dkv2));
        for (i = 0; i < nP; i++) worst = fmax(worst, fabs(dP1[i] - dP2[i]));
        for (i = 0; i < nq; i++) worst = fmax(worst, fabs(dq1[i] - dq2[i]));
        for (i = 0; i < nkv; i++) worst = fmax(worst, fabs(dkv1[i] - dkv2[i]));
        CHECK_MSG(worst < 2e-5, "Tp %d Tf %d: the fast core differs from the reference by %g", Tp, Tf, worst);
        test_note("Tp %d Tf %d: masks and sums right, fast core within %.1e of the reference", Tp, Tf, worst);
        free(q), free(kv), free(P1), free(P2), free(c1), free(c2), free(dc), free(dP1), free(dP2), free(dq1);
        free(dq2), free(dkv1), free(dkv2);
    }
}

/* y and dL/dx of a net whose loss is on position tq only (target = output elsewhere): which inputs reach it */
static void reach(nmz_net *net, const nmz_tensor *x, int tq, int T, int D, int *seen) {
    nmz_tensor tg = NMZ_TENSOR_EMPTY;
    const nmz_tensor *y, *dx;
    double L;
    int t, k;
    CHECK_OK(nmz_net_forward(net, x, &y));
    CHECK_OK(nmz_tensor_copy(&tg, y));
    for (k = 0; k < D; k++) tg.data[tq * D + k] += 1.0f;
    CHECK_OK(nmz_net_backward(net, &tg, &L));
    dx = nmz_net_input_grad(net);
    CHECK(dx != NULL);
    for (t = 0; t < T; t++) {
        seen[t] = 0;
        for (k = 0; dx && k < D; k++) seen[t] |= dx->data[t * D + k] != 0.0f;
    }
    nmz_tensor_free(&tg);
}

/* which positions each one sees, by the gradient of a loss on it: full, every position; prefix (3 positions), a
 * prefix position the whole prefix and nothing after it, a later position the prefix and those before it; a prefix
 * mode in a net with no prefix is causal. An attention layer and a block alike; the outputs a perturbation leaves
 * alone are bit for bit the same. */
static void test_attention_modes_reach(void) {
    static const struct {
        nmz_attn_mode m;
        int prefix, tq;
        const char *want; /* 1: the loss at tq reaches x_t */
    } cases[] = {{NMZ_ATTN_FULL, 0, 0, "111111"},   {NMZ_ATTN_FULL, 0, 4, "111111"},  {NMZ_ATTN_PREFIX, 3, 0, "111000"},
                 {NMZ_ATTN_PREFIX, 3, 1, "111000"}, {NMZ_ATTN_PREFIX, 3, 4, "111110"}, {NMZ_ATTN_PREFIX, 0, 2, "111000"},
                 {NMZ_ATTN_PREFIX, 0, 4, "111110"}, {NMZ_ATTN_CAUSAL, 3, 1, "110000"}};
    const int T = 6, D = 4;
    size_t c;
    int variant;
    for (variant = 0; variant < 2; variant++)
        for (c = 0; c < sizeof cases / sizeof cases[0]; c++) {
            nmz_net *net = fixed_net(T, D, 90 + c);
            nmz_layer *l = variant ? nmz_layer_block(2, 0, 8, NMZ_ACT_GELU, 0) : nmz_layer_attention(2, 0);
            nmz_tensor x = NMZ_TENSOR_EMPTY, y0 = NMZ_TENSOR_EMPTY;
            const nmz_tensor *y;
            int seen[6], t, k, ok = 1, same = 1;
            int64_t xs[3] = {1, 6, 4};
            char got[8];
            nmz_rng r;
            CHECK(net != NULL && l != NULL);
            if (!net || !l) return;
            CHECK_OK(nmz_layer_set_attention_mode(l, cases[c].m));
            CHECK(nmz_layer_attention_mode(l) == (int)cases[c].m);
            CHECK_OK(nmz_net_add(net, l));
            CHECK_OK(nmz_net_build(net));
            net->prefix = cases[c].prefix; /* as a layer flagged NMZ_LAYER_PREFIX makes it */
            nmz_rng_seed(&r, 91, (uint64_t)c);
            randomize_params(net, &r, 0.3);
            CHECK_OK(nmz_tensor_init(&x, 3, xs));
            fill(&x, &r, -1, 1);
            reach(net, &x, cases[c].tq, T, D, seen);
            for (t = 0; t < T; t++) got[t] = (char)('0' + seen[t]);
            got[T] = '\0';
            CHECK_MSG(!strcmp(got, cases[c].want), "%s %s prefix %d: the loss at %d reaches %s, not %s",
                      variant ? "block" : "attention", nmz_attn_mode_name(cases[c].m), cases[c].prefix, cases[c].tq,
                      got, cases[c].want);
            /* a change at the last input leaves the outputs of the positions that do not see it as they were */
            CHECK_OK(nmz_net_forward(net, &x, &y));
            CHECK_OK(nmz_tensor_copy(&y0, y));
            for (k = 0; k < D; k++) x.data[(T - 1) * D + k] += k % 2 ? 3.0f : -2.0f; /* not a shift LayerNorm removes */
            CHECK_OK(nmz_net_forward(net, &x, &y));
            for (t = 0; t < T - 1; t++) {
                same = 1;
                for (k = 0; k < D; k++) same &= y->data[t * D + k] == y0.data[t * D + k];
                ok &= same != (cases[c].m == NMZ_ATTN_FULL);
            }
            CHECK_MSG(ok, "%s %s: outputs before the last position %s", variant ? "block" : "attention",
                      nmz_attn_mode_name(cases[c].m), cases[c].m == NMZ_ATTN_FULL ? "did not change" : "changed");
            nmz_tensor_free(&x);
            nmz_tensor_free(&y0);
            nmz_net_free(net);
        }
    test_note("full: every position; prefix of 3: 0-2 see 0-2, 4 sees 0-4; no prefix: causal");
}

/* numerical gradients of an attention layer and a block in each mode (a prefix of 2 of 5 positions) */
static void test_attention_modes_gradcheck(void) {
    static const nmz_attn_mode ms[] = {NMZ_ATTN_FULL, NMZ_ATTN_PREFIX};
    size_t m;
    int variant;
    for (m = 0; m < 2; m++)
        for (variant = 0; variant < 2; variant++) {
            nmz_net *net = fixed_net(5, 4, 70 + m);
            nmz_layer *l = variant ? nmz_layer_block(2, 0, 12, NMZ_ACT_GELU, 0.0f) : nmz_layer_attention(2, 0);
            nmz_tensor x = NMZ_TENSOR_EMPTY, t = NMZ_TENSOR_EMPTY;
            nmz_gradcheck_result res;
            int64_t xs[3] = {2, 5, 4}, ts[3] = {2, 5, 3};
            char label[64];
            nmz_rng r;
            CHECK(net != NULL && l != NULL);
            if (!net || !l) return;
            nmz_rng_seed(&r, 72 + m, (uint64_t)variant);
            CHECK_OK(nmz_layer_set_attention_mode(l, ms[m]));
            CHECK_OK(nmz_net_add(net, l));
            CHECK_OK(nmz_net_add(net, nmz_layer_dense(3, NMZ_INIT_AUTO)));
            CHECK_OK(nmz_net_build(net));
            net->prefix = 2;
            randomize_params(net, &r, 0.3);
            CHECK_OK(nmz_tensor_init(&x, 3, xs));
            CHECK_OK(nmz_tensor_init(&t, 3, ts));
            fill(&x, &r, -1, 1);
            fill(&t, &r, -1, 1);
            CHECK_OK(nmz_net_gradcheck_mode(net, &x, &t, 1e-3, 3e-4, 0, 0, &res));
            snprintf(label, sizeof label, "%s, attn=%s", variant ? "block" : "attention", nmz_attn_mode_name(ms[m]));
            report(label, &res);
            nmz_tensor_free(&x);
            nmz_tensor_free(&t);
            nmz_net_free(net);
        }
}

/* the mode is saved with the model and shown in its description; a causal block's config is what it was (no mode
 * written); a model of full blocks cannot run one position at a time (generate), a prefix one with no prefix
 * generates as the causal one does; grow adds blocks of the last one's mode */
static void test_attention_modes_model(void) {
    static const nmz_attn_mode ms[] = {NMZ_ATTN_CAUSAL, NMZ_ATTN_FULL, NMZ_ATTN_PREFIX};
    nmz_vocab *v = NULL;
    nmz_tensor x = NMZ_TENSOR_EMPTY;
    int i;
    int64_t xs[2] = {2, 6};
    char *causal_text = NULL;
    size_t m;
    nmz_rng r;
    nmz_rng_seed(&r, 84, 0);
    CHECK_OK(nmz_tensor_init(&x, 2, xs));
    for (m = 0; m < 3; m++) {
        nmz_net *net = gpt_with_vocab("abcabcabd\n", 0, 12, &v), *back = NULL;
        nmz_gen_opts o = nmz_gen_defaults();
        const nmz_tensor *y;
        nmz_tensor keep = NMZ_TENSOR_EMPTY;
        char d[160], line[200], *text = NULL;
        size_t n = 0;
        nmz_status s;
        CHECK(net != NULL);
        if (!net) break;
        for (i = 0; i < nmz_net_layer_count(net); i++)
            if (nmz_layer_attention_mode(nmz_net_layer(net, i)) >= 0)
                CHECK_OK(nmz_layer_set_attention_mode(nmz_net_layer(net, i), ms[m]));
        fill_ids(&x, &r, v->size);
        CHECK_OK(nmz_net_forward(net, &x, &y));
        CHECK_OK(nmz_tensor_copy(&keep, y));
        CHECK_OK(nmz_net_save(net, test_path("modes.nmz")));
        CHECK_OK(nmz_net_load(&back, test_path("modes.nmz")));
        if (back) {
            CHECK(nmz_layer_attention_mode(nmz_net_layer(back, 2)) == (int)ms[m]);
            CHECK_OK(nmz_net_forward(back, &x, &y));
            CHECK(y->size == keep.size && !memcmp(y->data, keep.data, keep.size * sizeof(float)));
        }
        nmz_layer_describe(nmz_net_layer(net, 2), d, sizeof d);
        nmz_net_text_line(net, line, sizeof line);
        if (ms[m] == NMZ_ATTN_CAUSAL) {
            CHECK_MSG(!strstr(d, "attn=") && strstr(line, "-> block 8 -> block 8 ->"), "%s / %s", d, line);
        } else {
            char want[32];
            snprintf(want, sizeof want, "block 8 attn=%s (", nmz_attn_mode_name(ms[m]));
            CHECK_MSG(!strncmp(d, want, strlen(want)), "'%s', not '%s...'", d, want);
            snprintf(want, sizeof want, "-> block 8 attn=%s ->", nmz_attn_mode_name(ms[m]));
            CHECK_MSG(strstr(line, want) != NULL, "%s", line);
        }
        o.length = 30;
        o.seed = 5;
        s = nmz_net_generate(net, &o, &text, &n);
        if (ms[m] == NMZ_ATTN_FULL) {
            CHECK(s == NMZ_ERR_STATE && strstr(nmz_last_error(), "attn=full"));
            test_note("full: generate refused: %s", nmz_last_error());
            CHECK_OK(nmz_net_grow(net, 1));
            nmz_layer_describe(nmz_net_layer(net, 4), d, sizeof d);
            CHECK_MSG(strstr(d, "attn=full") != NULL, "grown: %s", d);
        } else {
            CHECK_OK(s);
            if (ms[m] == NMZ_ATTN_CAUSAL) causal_text = text, text = NULL;
            else CHECK_MSG(causal_text && text && !strcmp(text, causal_text), "prefix (none) wrote '%s', causal '%s'",
                           text ? text : "", causal_text ? causal_text : "");
        }
        free(text);
        nmz_tensor_free(&keep);
        nmz_net_free(back);
        nmz_net_free(net);
        nmz_vocab_free(v);
        v = NULL;
    }
    free(causal_text);
    nmz_tensor_free(&x);
}

const test_case transformer_tests[] = {{"tf/gelu_tanh", test_gelu_tanh},
                                       {"tf/tied_output_without_bias", test_tied_nobias},{"tf/matmul_blocked_equals_naive", test_matmul},
                                       {"tf/layernorm_by_hand", test_layernorm_by_hand},
                                       {"tf/posenc_by_hand", test_posenc_by_hand},
                                       {"tf/attention_by_hand", test_attention_by_hand},
                                       {"tf/gradcheck_building_blocks", test_gradcheck_blocks},
                                       {"tf/gradcheck_whole_model", test_gradcheck_gpt},
                                       {"tf/causal_mask", test_causal_mask},
                                       {"tf/weight_tying", test_weight_tying},
                                       {"tf/kv_cache_equals_recompute", test_kv_cache},
                                       {"tf/adamw_by_hand", test_adamw_by_hand},
                                       {"tf/warmup_cosine", test_warmup_cosine},
                                       {"tf/schedule_of_the_run", test_schedule_of_the_run},
                                       {"tf/save_load", test_gpt_save_load},
                                       {"tf/grow", test_grow},
                                       {"tf/format3_text_file_loads", test_format3_text_file_loads},
                                       {"tf/attention_trace", test_attention_trace},
                                       {"tf/gen_sampler_by_hand", test_gen_sampler_by_hand},
                                       {"tf/gen_stops_stream", test_gen_stops_stream},
                                       {"tf/gen_penalty_effect", test_gen_penalty_effect},
                                       {"tf/gen_session", test_gen_session},
                                       {"tf/attention_modes_core", test_attention_modes_core},
                                       {"tf/attention_modes_reach", test_attention_modes_reach},
                                       {"tf/attention_modes_gradcheck", test_attention_modes_gradcheck},
                                       {"tf/attention_modes_model", test_attention_modes_model},
                                       {NULL, NULL}};
