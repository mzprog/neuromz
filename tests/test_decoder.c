/* test_decoder.c — the decoder layers and the import of a
 * decoder made elsewhere: gradients of rmsnorm,
 * rope_attention and glu_ffn; the KV cache gives what a whole pass gives;
 * a long generation on the CPU keeps its speed and its text;
 * a model file keeps the layers; a tiny decoder written by this test as a
 * safetensors checkpoint and as a GGUF file (q and k rows in llama.cpp's
 * order, F16 and BF16 tensors, the tokenizer in its metadata) becomes the
 * same net, and so do the fixtures made by tests/data/decoder/
 * make_fixtures.py (torch.save, ONNX initializers, and an ONNX export whose
 * Linear weights were folded into nameless MatMul constants); a quantised GGUF
 * tensor, a pickle that names os.system and a Keras file are refused. */
#include "test.h"
#include "../src/internal.h" /* the attention core */
#include "io/weights.h" /* the import registry's reader and its dequantisation */

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static void report(const char *label, const nmz_gradcheck_result *res) {
    CHECK_MSG(res->failures == 0 && res->checked > 0,
              "%s: %zu/%zu mismatches; worst layer %d %s[%zu]: analytic %.6g numeric %.6g", label, res->failures,
              res->checked, res->worst_layer, res->worst_param, res->worst_index, res->worst_analytic,
              res->worst_numeric);
    test_note("%-44s %5zu grads, max |err| %.2e", label, res->checked, res->max_abs_err);
}

static void fill(nmz_tensor *t, nmz_rng *r, double lo, double hi) {
    int64_t i;
    for (i = 0; i < t->size; i++) t->data[i] = (float)(lo + (hi - lo) * nmz_rng_uniform(r));
}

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

static nmz_net *net_over(int T, int D) {
    nmz_net *net = NULL;
    int64_t in[2];
    in[0] = T;
    in[1] = D;
    return nmz_net_create(&net, 2, in, 7) == NMZ_OK ? net : NULL;
}

/* ------------------------------------------------------------ gradients */

static void grad_case(const char *label, nmz_layer *l, nmz_layer *l2) {
    nmz_net *net = net_over(5, 4);
    nmz_tensor x = NMZ_TENSOR_EMPTY, t = NMZ_TENSOR_EMPTY;
    nmz_gradcheck_result res;
    int64_t xs[3] = {2, 5, 4}, ts[3] = {2, 5, 3};
    nmz_rng r;
    CHECK(net && l);
    if (!net || !l) return;
    nmz_rng_seed(&r, 3, 3);
    CHECK_OK(nmz_net_add(net, l));
    if (l2) CHECK_OK(nmz_net_add(net, l2));
    CHECK_OK(nmz_net_add(net, nmz_layer_dense(3, NMZ_INIT_AUTO)));
    CHECK_OK(nmz_net_build(net));
    randomize_params(net, &r, 0.3);
    CHECK_OK(nmz_tensor_init(&x, 3, xs));
    CHECK_OK(nmz_tensor_init(&t, 3, ts));
    fill(&x, &r, -1, 1);
    fill(&t, &r, -1, 1);
    CHECK_OK(nmz_net_gradcheck_mode(net, &x, &t, 1e-3, 3e-4, 0, 0, &res));
    report(label, &res);
    nmz_tensor_free(&x);
    nmz_tensor_free(&t);
    nmz_net_free(net);
}

static void test_gradients(void) {
    nmz_layer *parts[2];
    grad_case("rmsnorm", nmz_layer_rmsnorm(1e-5), NULL);
    grad_case("rope_attention 2 heads, 1 key/value head", nmz_layer_rope_attention(2, 1, 2, 10000.0, 0, 0), NULL);
    grad_case("rope_attention 4 heads x 2, biases", nmz_layer_rope_attention(4, 2, 2, 500.0, 16, 1), NULL);
    grad_case("glu_ffn silu", nmz_layer_glu_ffn(6, 0), NULL);
    grad_case("glu_ffn gelu_tanh", nmz_layer_glu_ffn(6, 1), NULL);
    parts[0] = nmz_layer_rmsnorm(1e-6);
    parts[1] = nmz_layer_rope_attention(2, 2, 0, 10000.0, 0, 0);
    grad_case("res(rmsnorm, rope_attention), glu_ffn", nmz_layer_residual(2, parts), nmz_layer_glu_ffn(0, 0));
}

static void test_rmsnorm_by_hand(void) {
    nmz_net *net = net_over(1, 4);
    nmz_tensor x = NMZ_TENSOR_EMPTY;
    const nmz_tensor *y;
    int k;
    int64_t xs[3] = {1, 1, 4};
    double r = 1.0 / sqrt(7.5 + 1e-5); /* mean of 1, 4, 9, 16 */
    if (!net) return;
    CHECK_OK(nmz_net_add(net, nmz_layer_rmsnorm(1e-5)));
    CHECK_OK(nmz_net_build(net));
    CHECK_OK(nmz_tensor_init(&x, 3, xs));
    for (k = 0; k < 4; k++) x.data[k] = (float)(k + 1);
    CHECK_OK(nmz_net_forward(net, &x, &y));
    for (k = 0; k < 4; k++) CHECK_NEAR(y->data[k], (k + 1) * r, 1e-6);
    nmz_tensor_free(&x);
    nmz_net_free(net);
}

/* ---------------------------------------- the KV cache and the model file */

/* a small token decoder: embedding, res(rmsnorm, rope_attention), res(rmsnorm, glu_ffn), rmsnorm, tied output */
static nmz_net *tiny_decoder(int V, uint64_t seed) {
    nmz_net *net = NULL;
    nmz_layer *a[2], *f[2];
    int64_t shape[1] = {NMZ_ANY_LENGTH};
    if (nmz_net_create(&net, 1, shape, seed) != NMZ_OK) return NULL;
    a[0] = nmz_layer_rmsnorm(1e-5);
    a[1] = nmz_layer_rope_attention(4, 2, 4, 10000.0, 64, 0);
    f[0] = nmz_layer_rmsnorm(1e-5);
    f[1] = nmz_layer_glu_ffn(24, 0);
    if (nmz_net_add(net, nmz_layer_embedding(V, 16, NMZ_INIT_AUTO)) != NMZ_OK || nmz_net_add(net, nmz_layer_residual(2, a)) != NMZ_OK ||
        nmz_net_add(net, nmz_layer_residual(2, f)) != NMZ_OK || nmz_net_add(net, nmz_layer_rmsnorm(1e-5)) != NMZ_OK ||
        nmz_net_add(net, nmz_layer_tied_output_nobias(V)) != NMZ_OK ||
        nmz_net_add(net, nmz_layer_activation(NMZ_ACT_SOFTMAX, 0)) != NMZ_OK ||
        nmz_net_set_loss(net, NMZ_LOSS_CROSS_ENTROPY) != NMZ_OK || nmz_net_build(net) != NMZ_OK) {
        nmz_net_free(net);
        return NULL;
    }
    return net;
}

static void test_cache_and_file(void) {
    nmz_net *net = tiny_decoder(20, 5), *back = NULL;
    nmz_tensor x = NMZ_TENSOR_EMPTY, one = NMZ_TENSOR_EMPTY;
    const nmz_tensor *y;
    float whole[7 * 20], *step = malloc(7 * 20 * sizeof *step);
    int t, k, same = 1;
    int64_t xs[2] = {1, 7}, os[2] = {1, 1};
    const char *path = test_path("decoder.nmz");
    nmz_rng r;
    CHECK(net != NULL && step != NULL);
    if (!net || !step) return;
    nmz_rng_seed(&r, 9, 1);
    randomize_params(net, &r, 0.2);
    CHECK(nmz_layer_has_attention(nmz_net_layer(net, 1)) && nmz_net_context_length(net) == 64);
    CHECK_OK(nmz_tensor_init(&x, 2, xs));
    for (k = 0; k < 7; k++) x.data[k] = (float)((k * 7 + 3) % 20);
    CHECK_OK(nmz_net_forward(net, &x, &y));
    memcpy(whole, y->data, sizeof whole);
    /* the same tokens one at a time, the keys and values carried: the same outputs */
    CHECK_OK(nmz_tensor_init(&one, 2, os));
    nmz_net_reset_state(net);
    nmz_net_set_carry(net, 1);
    for (t = 0; t < 7; t++) {
        one.data[0] = x.data[t];
        CHECK_OK(nmz_net_forward(net, &one, &y));
        memcpy(step + t * 20, y->data, 20 * sizeof *step);
    }
    nmz_net_set_carry(net, 0);
    nmz_net_reset_state(net);
    for (k = 0; k < 7 * 20; k++) same &= fabs(step[k] - whole[k]) <= 1e-6;
    CHECK_MSG(same, "the KV cache gives what a whole pass gives");
    /* a model file keeps the layers and their numbers */
    CHECK_OK(nmz_net_save(net, path));
    CHECK_OK(nmz_net_load(&back, path));
    if (back) {
        CHECK_OK(nmz_net_forward(back, &x, &y));
        CHECK(memcmp(y->data, whole, sizeof whole) == 0);
        nmz_net_free(back);
    }
    remove(path);
    free(step);
    nmz_tensor_free(&x);
    nmz_tensor_free(&one);
    nmz_net_free(net);
}

/* --------------------------------------------------------- the imports */

enum { V = 270, D = 8, H = 2, K = 1, HD = 4, F = 12, NT = 11 };
static const char *const k_hf[NT] = {"model.embed_tokens.weight",
                                     "model.layers.0.input_layernorm.weight",
                                     "model.layers.0.self_attn.q_proj.weight",
                                     "model.layers.0.self_attn.k_proj.weight",
                                     "model.layers.0.self_attn.v_proj.weight",
                                     "model.layers.0.self_attn.o_proj.weight",
                                     "model.layers.0.post_attention_layernorm.weight",
                                     "model.layers.0.mlp.gate_proj.weight",
                                     "model.layers.0.mlp.up_proj.weight",
                                     "model.layers.0.mlp.down_proj.weight",
                                     "model.norm.weight"};
static const char *const k_gg[NT] = {"token_embd.weight", "blk.0.attn_norm.weight", "blk.0.attn_q.weight", "blk.0.attn_k.weight",
                                     "blk.0.attn_v.weight", "blk.0.attn_output.weight", "blk.0.ffn_norm.weight",
                                     "blk.0.ffn_gate.weight", "blk.0.ffn_up.weight", "blk.0.ffn_down.weight", "output_norm.weight"};
static const int k_shape[NT][2] = {{V, D}, {D, 0}, {H * HD, D}, {K * HD, D}, {K * HD, D}, {D, H * HD},
                                   {D, 0},  {F, D}, {F, D},      {D, F},      {D, 0}};

/* make_fixtures.py's formula: multiples of 1/64, exact in F16 and BF16 */
static float val(int ti, int i) {
    float v = (float)(((i * 7 + ti * 13) % 17 - 8) / 64.0);
    return k_shape[ti][1] ? v : v + 1.0f;
}

static int count_of(int ti) { return k_shape[ti][0] * (k_shape[ti][1] ? k_shape[ti][1] : 1); }

static void put32(FILE *f, uint32_t v) {
    unsigned char b[4] = {(unsigned char)v, (unsigned char)(v >> 8), (unsigned char)(v >> 16), (unsigned char)(v >> 24)};
    fwrite(b, 1, 4, f);
}
static void put64(FILE *f, uint64_t v) {
    put32(f, (uint32_t)v);
    put32(f, (uint32_t)(v >> 32));
}
static void putf(FILE *f, float v) {
    uint32_t u;
    memcpy(&u, &v, 4);
    put32(f, u);
}
static void putstr(FILE *f, const char *s) {
    put64(f, strlen(s));
    fwrite(s, 1, strlen(s), f);
}
static uint16_t to_f16(float v) { /* exact for the formula's values (|v| <= 2, multiples of 1/64) */
    uint32_t u;
    int e;
    uint32_t m;
    memcpy(&u, &v, 4);
    if ((u & 0x7FFFFFFF) == 0) return (uint16_t)(u >> 16);
    e = (int)((u >> 23) & 0xFF) - 127 + 15;
    m = (u >> 13) & 0x3FF;
    return (uint16_t)(((u >> 16) & 0x8000) | (uint32_t)e << 10 | m);
}

/* GPT-2's byte-to-character map, as a GGUF tokenizer writes its tokens */
static void byte_chars(char out[256][4]) {
    int b, n = 0;
    for (b = 0; b < 256; b++) {
        int printable = (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF);
        unsigned cp = printable ? (unsigned)b : 256u + (unsigned)n++;
        if (cp < 0x80) {
            out[b][0] = (char)cp;
            out[b][1] = '\0';
        } else {
            out[b][0] = (char)(0xC0 | (cp >> 6));
            out[b][1] = (char)(0x80 | (cp & 0x3F));
            out[b][2] = '\0';
        }
    }
}

/* the test directory: config.json, vocab.json, merges.txt and model.safetensors; 0 = not made */
static int write_checkpoint(const char *d, nmz_bpe **bpe) {
    static const char corpus[] =
        "the cat sat on the mat. the dog sat on the log. a cat and a dog ran to the hat and the hog. "
        "then the cat sat on the dog and the dog sat on the log, and the hat sat on the mat.";
    char p[1200], m[1200];
    FILE *f;
    int ti, i;
    size_t off = 0;
    char hdr[8192];
    size_t at = 0;
    if (!test_mkdir(d)) return 0;
    if (nmz_bpe_train(bpe, corpus, sizeof corpus - 1, V, NULL, 0) != NMZ_OK || nmz_bpe_size(*bpe) != V) return 0;
    snprintf(p, sizeof p, "%s/vocab.json", d);
    snprintf(m, sizeof m, "%s/merges.txt", d);
    if (nmz_bpe_save_gpt2(*bpe, p, m) != NMZ_OK) return 0;
    snprintf(p, sizeof p, "%s/config.json", d);
    if (!(f = fopen(p, "wb"))) return 0;
    fprintf(f, "{\"architectures\": [\"LlamaForCausalLM\"], \"model_type\": \"llama\", \"hidden_act\": \"silu\",\n"
               " \"hidden_size\": %d, \"intermediate_size\": %d, \"max_position_embeddings\": 32, \"num_attention_heads\": %d,\n"
               " \"num_hidden_layers\": 1, \"num_key_value_heads\": %d, \"rms_norm_eps\": 1e-05, \"rope_scaling\": null,\n"
               " \"rope_theta\": 10000.0, \"tie_word_embeddings\": true, \"vocab_size\": %d}\n",
            D, F, H, K, V);
    fclose(f);
    at += (size_t)snprintf(hdr + at, sizeof hdr - at, "{");
    for (ti = 0; ti < NT; ti++) {
        at += (size_t)snprintf(hdr + at, sizeof hdr - at, "%s\"%s\": {\"dtype\": \"F32\", \"shape\": [%d%s", ti ? ", " : "", k_hf[ti],
                               k_shape[ti][0], k_shape[ti][1] ? ", " : "");
        if (k_shape[ti][1]) at += (size_t)snprintf(hdr + at, sizeof hdr - at, "%d", k_shape[ti][1]);
        at += (size_t)snprintf(hdr + at, sizeof hdr - at, "], \"data_offsets\": [%zu, %zu]}", off, off + 4 * (size_t)count_of(ti));
        off += 4 * (size_t)count_of(ti);
    }
    at += (size_t)snprintf(hdr + at, sizeof hdr - at, "}");
    while (at % 8) hdr[at++] = ' ';
    snprintf(p, sizeof p, "%s/model.safetensors", d);
    if (!(f = fopen(p, "wb"))) return 0;
    put64(f, at);
    fwrite(hdr, 1, at, f);
    for (ti = 0; ti < NT; ti++)
        for (i = 0; i < count_of(ti); i++) putf(f, val(ti, i));
    fclose(f);
    return 1;
}

/* the same decoder as a GGUF file: q, k rows in llama.cpp's order, matrices F16 (up: BF16), the tokenizer's lists.
 * quant: one tensor typed Q8_0 instead */
static int write_gguf(const char *path, const char *dir, int quant) {
    char bc[256][4], m[1200], line[512], *merges[2048];
    int n_merges = 0, ti, i;
    long pos;
    FILE *f, *mf;
    nmz_bpe *b = NULL;
    char p[1200];
    snprintf(p, sizeof p, "%s/vocab.json", dir);
    snprintf(m, sizeof m, "%s/merges.txt", dir);
    if (nmz_bpe_load_gpt2(&b, p, m) != NMZ_OK) return 0;
    byte_chars(bc);
    if (!(mf = fopen(m, "rb"))) return 0;
    while (fgets(line, sizeof line, mf) && n_merges < 2048) {
        size_t L = strlen(line);
        while (L && (line[L - 1] == '\n' || line[L - 1] == '\r')) line[--L] = '\0';
        if (!L || !strncmp(line, "#version", 8)) continue;
        merges[n_merges] = malloc(L + 1);
        memcpy(merges[n_merges++], line, L + 1);
    }
    fclose(mf);
    if (!(f = fopen(path, "wb"))) return 0;
    fwrite("GGUF", 1, 4, f);
    put32(f, 3);
    put64(f, NT);
    put64(f, 12);
#define KV_U32(KEY, V)                                                                                                 \
    do {                                                                                                               \
        putstr(f, KEY);                                                                                                \
        put32(f, 4);                                                                                                   \
        put32(f, (uint32_t)(V));                                                                                       \
    } while (0)
    putstr(f, "general.architecture");
    put32(f, 8);
    putstr(f, "llama");
    KV_U32("llama.block_count", 1);
    KV_U32("llama.context_length", 32);
    KV_U32("llama.embedding_length", D);
    KV_U32("llama.feed_forward_length", F);
    KV_U32("llama.attention.head_count", H);
    KV_U32("llama.attention.head_count_kv", K);
    putstr(f, "llama.rope.freq_base");
    put32(f, 6);
    putf(f, 10000.0f);
    putstr(f, "llama.attention.layer_norm_rms_epsilon");
    put32(f, 6);
    putf(f, 1e-5f);
    putstr(f, "tokenizer.ggml.model");
    put32(f, 8);
    putstr(f, "gpt2");
    putstr(f, "tokenizer.ggml.tokens");
    put32(f, 9);
    put32(f, 8);
    put64(f, V);
    for (i = 0; i < V; i++) {
        size_t len = 0, k;
        const unsigned char *t = nmz_bpe_token(b, i, &len);
        char s[512] = "";
        for (k = 0; t && k < len && strlen(s) + 4 < sizeof s; k++) strcat(s, bc[t[k]]);
        putstr(f, s);
    }
    putstr(f, "tokenizer.ggml.merges");
    put32(f, 9);
    put32(f, 8);
    put64(f, (uint64_t)n_merges);
    for (i = 0; i < n_merges; i++) putstr(f, merges[i]);
    /* tensor infos: dims innermost first; data offsets aligned to 32 */
    {
        uint64_t off = 0;
        for (ti = 0; ti < NT; ti++) {
            int type = k_shape[ti][1] ? (ti == 8 ? 30 : 1) : 0;
            uint64_t bytes;
            if (quant && ti == 0) type = 8;
            putstr(f, k_gg[ti]);
            put32(f, k_shape[ti][1] ? 2 : 1);
            if (k_shape[ti][1]) put64(f, (uint64_t)k_shape[ti][1]);
            put64(f, (uint64_t)k_shape[ti][0]);
            put32(f, (uint32_t)type);
            put64(f, off);
            bytes = (uint64_t)count_of(ti) * (type == 0 ? 4 : 2);
            off = (off + bytes + 31) / 32 * 32;
        }
    }
    pos = ftell(f);
    while (pos % 32) fputc(0, f), pos++;
    for (ti = 0; ti < NT; ti++) {
        const int out = k_shape[ti][0], in = k_shape[ti][1], heads = ti == 2 ? H : ti == 3 ? K : 0;
        long start = ftell(f);
        for (i = 0; i < count_of(ti); i++) {
            int from = i;
            if (heads) { /* GGUF row h·d + 2j + t holds Hugging Face's row h·d + t·d/2 + j */
                const int r = i / in, c = i % in, d = out / heads, h = r / d, rest = r % d, j = rest / 2, t = rest % 2;
                from = (h * d + t * (d / 2) + j) * in + c;
            }
            if (!in) putf(f, val(ti, from));
            else if (ti == 8) { /* BF16: the float's high half */
                float v = val(ti, from);
                uint32_t u;
                memcpy(&u, &v, 4);
                fputc((int)((u >> 16) & 0xFF), f);
                fputc((int)(u >> 24), f);
            } else {
                uint16_t h16 = to_f16(val(ti, from));
                fputc(h16 & 0xFF, f);
                fputc(h16 >> 8, f);
            }
        }
        pos = ftell(f);
        (void)start;
        while (pos % 32) fputc(0, f), pos++;
    }
    fclose(f);
    for (i = 0; i < n_merges; i++) free(merges[i]);
    nmz_bpe_free(b);
    return 1;
}

/* every parameter of a and b equal, and their outputs on the same tokens */
static int same_net(nmz_net *a, nmz_net *b) {
    int i, j, ok = nmz_net_layer_count(a) == nmz_net_layer_count(b);
    nmz_tensor x = NMZ_TENSOR_EMPTY;
    const nmz_tensor *y;
    float *ya;
    int64_t xs[2] = {1, 6};
    for (i = 0; ok && i < nmz_net_layer_count(a); i++)
        for (j = 0; ok && j < nmz_layer_param_count(nmz_net_layer(a, i)); j++) {
            const nmz_tensor *pa = nmz_layer_param_value(nmz_net_layer(a, i), j), *pb = nmz_layer_param_value(nmz_net_layer(b, i), j);
            ok = pa && pb && pa->size == pb->size && !memcmp(pa->data, pb->data, pa->size * sizeof(float));
        }
    if (!ok || nmz_tensor_init(&x, 2, xs) != NMZ_OK) return 0;
    for (i = 0; i < 6; i++) x.data[i] = (float)(i * 37 % V);
    if (nmz_net_forward(a, &x, &y) != NMZ_OK || !(ya = malloc(y->size * sizeof *ya))) return 0;
    memcpy(ya, y->data, y->size * sizeof *ya);
    ok = nmz_net_forward(b, &x, &y) == NMZ_OK && !memcmp(ya, y->data, y->size * sizeof *ya);
    free(ya);
    nmz_tensor_free(&x);
    return ok;
}

static int copy_file(const char *from, const char *to) {
    FILE *a = fopen(from, "rb"), *b = a ? fopen(to, "wb") : NULL;
    char buf[8192];
    size_t n;
    if (!a || !b) {
        if (a) fclose(a);
        return 0;
    }
    while ((n = fread(buf, 1, sizeof buf, a)) > 0) fwrite(buf, 1, n, b);
    fclose(a);
    fclose(b);
    return 1;
}

static void test_import(void) {
    char d[1024], p[1200], g[1200], q[1200];
    nmz_bpe *bpe = NULL;
    nmz_net *st = NULL, *gg = NULL, *other = NULL;
    const char *known[8];
    int ti;
    snprintf(d, sizeof d, "%s", test_path("decoder-tiny"));
    CHECK(write_checkpoint(d, &bpe));
    nmz_bpe_free(bpe);
    CHECK_OK(nmz_import(&st, d, NULL, NULL));
    if (!st) return;
    /* the weights where they belong: q transposed into [in, out] */
    {
        nmz_layer *at = nmz_layer_residual_part(nmz_net_layer(st, 1), 1);
        const nmz_tensor *wq = nmz_layer_param_value(at, 0);
        CHECK(wq && wq->shape[0] == D && wq->shape[1] == H * HD);
        CHECK(wq && wq->data[3 * (H * HD) + 5] == val(2, 5 * D + 3)); /* [in 3, out 5] = q_proj[5, 3] */
        CHECK(nmz_net_context_length(st) == 32 && nmz_net_tokenizer(st) != NULL);
    }
    { /* it generates */
        nmz_gen_opts o = nmz_gen_defaults();
        char *out = NULL;
        o.prime = "the cat";
        o.length = 4;
        o.top_k = 1;
        CHECK_OK(nmz_net_generate(st, &o, &out, NULL));
        free(out);
    }
    /* GGUF: the same net */
    snprintf(g, sizeof g, "%s/tiny.gguf", d);
    CHECK(write_gguf(g, d, 0));
    CHECK_OK(nmz_import(&gg, g, NULL, NULL));
    CHECK_MSG(gg && same_net(st, gg), "the GGUF file gives the safetensors checkpoint's net");
    nmz_net_free(gg);
    gg = NULL;
    snprintf(q, sizeof q, "%s/tiny-q8.gguf", d);
    CHECK(write_gguf(q, d, 1));
    CHECK_STATUS(nmz_import(&gg, q, NULL, NULL), NMZ_ERR_UNSUPPORTED);
    CHECK(gg == NULL && strstr(nmz_last_error(), "Q8_0") != NULL);
    remove(g);
    remove(q);
    /* the Python-made fixtures: torch.save and ONNX initializers */
    {
        static const char *const fx[3][2] = {{"tests/data/decoder/tiny.bin", "pytorch_model.bin"},
                                             {"tests/data/decoder/tiny.onnx", "model.onnx"},
                                             {"tests/data/decoder/tiny-folded.onnx", "model.onnx"}};
        int k;
        snprintf(p, sizeof p, "%s/model.safetensors", d);
        rename(p, test_path("decoder-tiny.safetensors"));
        for (k = 0; k < 3; k++) {
            snprintf(p, sizeof p, "%s/%s", d, fx[k][1]);
            CHECK(copy_file(fx[k][0], p));
            other = NULL;
            CHECK_OK(nmz_import(&other, d, NULL, NULL));
            CHECK_MSG(other && same_net(st, other), "%s gives the safetensors checkpoint's net", fx[k][0]);
            nmz_net_free(other);
            remove(p);
        }
        /* the values in a separate data file beside the model (make_external.py; as exports of 2 GB or more
         * are), by a path with backslashes too on Windows; without that file, refused, naming it */
        snprintf(p, sizeof p, "%s/model.onnx", d);
        snprintf(g, sizeof g, "%s/tiny-external.onnx.data", d);
        CHECK(copy_file("tests/data/decoder/tiny-external.onnx", p));
        CHECK(copy_file("tests/data/decoder/tiny-external.onnx.data", g));
        other = NULL;
        CHECK_OK(nmz_import(&other, d, NULL, NULL));
        CHECK_MSG(other && same_net(st, other), "tiny-external.onnx and its data file give the safetensors checkpoint's net");
        nmz_net_free(other);
#if defined(_WIN32)
        {
            char bs[1200];
            size_t i;
            snprintf(bs, sizeof bs, "%s", p);
            for (i = 0; bs[i]; i++)
                if (bs[i] == '/') bs[i] = '\\';
            other = NULL;
            CHECK_OK(nmz_import(&other, bs, NULL, NULL));
            CHECK_MSG(other && same_net(st, other), "%s (backslashes) gives the same net", bs);
            nmz_net_free(other);
        }
#endif
        remove(g);
        other = NULL;
        CHECK_STATUS(nmz_import(&other, d, NULL, NULL), NMZ_ERR_IO);
        CHECK_MSG(other == NULL && strstr(nmz_last_error(), "tiny-external.onnx.data, which cannot be opened"), "%s",
                  nmz_last_error());
        remove(p);
        snprintf(p, sizeof p, "%s/model.safetensors", d);
        rename(test_path("decoder-tiny.safetensors"), p);
    }
    /* what is refused, by name */
    snprintf(p, sizeof p, "%s/evil.bin", d);
    CHECK(copy_file("tests/data/decoder/evil.bin", p));
    other = NULL;
    CHECK_STATUS(nmz_import(&other, p, NULL, NULL), NMZ_ERR_UNSUPPORTED);
    CHECK(other == NULL && strstr(nmz_last_error(), "system") && strstr(nmz_last_error(), "runs no code"));
    remove(p);
    snprintf(p, sizeof p, "%s/model.h5", d);
    {
        FILE *f = fopen(p, "wb");
        if (f) {
            fwrite("\x89HDF\r\n\x1a\n\0\0\0\0", 1, 12, f);
            fclose(f);
        }
    }
    CHECK_STATUS(nmz_import(&other, p, NULL, NULL), NMZ_ERR_UNSUPPORTED);
    CHECK(strstr(nmz_last_error(), "Keras") && strstr(nmz_last_error(), "HDF5"));
    remove(p);
    CHECK(nmz_import_formats(known, 8) == 4);
    CHECK(nmz_import_architectures(known, 8) == 2);
    /* a tensor the structure does not use is refused, naming it; weights of no known layout too */
    {
        static const char *const extra = "model.layers.0.self_attn.q_norm.weight";
        snprintf(p, sizeof p, "%s/model.safetensors", d);
        {
            FILE *sf = fopen(p, "rb");
            long sz;
            unsigned char *all = NULL;
            uint64_t hl = 0;
            int k;
            if (sf && fseek(sf, 0, SEEK_END) == 0 && (sz = ftell(sf)) > 8 && (all = malloc((size_t)sz)) && fseek(sf, 0, SEEK_SET) == 0 &&
                fread(all, 1, (size_t)sz, sf) == (size_t)sz) {
                char hdr[16384];
                size_t at;
                FILE *of;
                for (k = 7; k >= 0; k--) hl = hl << 8 | all[k];
                /* the same header with one more tensor: the first 4 bytes of the data again, under a name this structure lacks */
                memcpy(hdr, all + 8, (size_t)hl);
                at = (size_t)hl;
                while (at && hdr[at - 1] == ' ') at--;
                at--; /* the closing brace */
                at += (size_t)snprintf(hdr + at, sizeof hdr - at, ", \"%s\": {\"dtype\": \"F32\", \"shape\": [1], \"data_offsets\": [0, 4]}}",
                                       extra);
                while (at % 8) hdr[at++] = ' ';
                snprintf(g, sizeof g, "%s/extra.safetensors", test_path(""));
                if ((of = fopen(g, "wb")) != NULL) {
                    for (k = 0; k < 8; k++) fputc((int)(((uint64_t)at >> (8 * k)) & 0xFF), of);
                    fwrite(hdr, 1, at, of);
                    fwrite(all + 8 + hl, 1, (size_t)sz - 8 - (size_t)hl, of);
                    fclose(of);
                }
            }
            if (sf) fclose(sf);
            free(all);
        }
        {
            char moved[1300];
            snprintf(moved, sizeof moved, "%.1200s.real", p);
            rename(p, moved);
            rename(g, p);
            other = NULL;
            CHECK_STATUS(nmz_import(&other, d, NULL, NULL), NMZ_ERR_UNSUPPORTED);
            CHECK(other == NULL && strstr(nmz_last_error(), "q_norm") != NULL);
            remove(p);
            rename(moved, p);
        }
    }
    nmz_net_free(st);
    {
        static const char *const files[] = {"config.json", "model.safetensors", "vocab.json", "merges.txt"};
        for (ti = 0; ti < 4; ti++) {
            snprintf(p, sizeof p, "%s/%s", d, files[ti]);
            remove(p);
        }
    }
}

/* the digit rule cuts numbers before BPE, is kept in the model file, and is read from the model's files */
static int pieces_of(const nmz_bpe *b, const char *text, char out[][16], int max) {
    int *ids = NULL, n = 0;
    size_t k, ni = 0;
    if (nmz_bpe_encode(b, text, strlen(text), 0, &ids, &ni) != NMZ_OK) return -1;
    for (k = 0; k < ni && n < max; k++) {
        size_t len = 0;
        const unsigned char *t = nmz_bpe_token(b, ids[k], &len);
        snprintf(out[n++], 16, "%.*s", (int)len, (const char *)t);
    }
    free(ids);
    return n;
}

static int any_token(char p[][16], int n, const char *want) {
    int i;
    for (i = 0; i < n; i++)
        if (!strcmp(p[i], want)) return 1;
    return 0;
}

/* what a rule promises: the tokens give the text back, no token has a space before a digit, and none has a
 * run of more than `most` digits */
static int keeps_rule(char p[][16], int n, const char *text, int most) {
    char all[256] = "";
    int i;
    for (i = 0; i < n; i++) {
        const char *t = p[i];
        int run = 0, k;
        strcat(all, t);
        for (k = 0; t[k]; k++) {
            if (t[k] >= '0' && t[k] <= '9') {
                if (k > 0 && t[k - 1] == ' ') return 0;
                if (++run > most) return 0;
            } else {
                run = 0;
            }
        }
    }
    return !strcmp(all, text);
}

static void test_digits(void) {
    static const char corpus[] = "12345 12345 12345 123 123 45 45 1234 1234 2345 2345 a 12345 b 12345 c 123456 123456 "
                                 "x 12 34 56 12 34 56 1 2 3 4 5 1 2 3 4 5 the 12345 and 12345 a12345 a12345 a12345";
    static const char text[] = "a 12345 and  678901234";
    nmz_bpe *b = NULL;
    char p[64][16];
    int n;
    nmz_net *net;
    CHECK_OK(nmz_bpe_train(&b, corpus, sizeof corpus - 1, 300, NULL, 0));
    if (!b) return;
    CHECK(nmz_bpe_digits(b) == NMZ_BPE_DIGITS_GROUPED);
    n = pieces_of(b, "a 12345", p, 64); /* the default: " 12345" one piece, merged as BPE learned it */
    CHECK(n > 0 && any_token(p, n, " 12345"));
    CHECK_OK(nmz_bpe_set_digits(b, 1));
    n = pieces_of(b, text, p, 64);
    CHECK_MSG(n > 0 && keeps_rule(p, n, text, 1), "one by one: %d tokens", n);
    CHECK_OK(nmz_bpe_set_digits(b, 3));
    n = pieces_of(b, text, p, 64);
    CHECK_MSG(n > 0 && keeps_rule(p, n, text, 3), "groups of 3: %d tokens", n);
    CHECK_OK(nmz_bpe_set_digits(b, NMZ_BPE_DIGITS_RUNS));
    n = pieces_of(b, "a12345", p, 64);
    CHECK_MSG(n > 0 && keeps_rule(p, n, "a12345", 100) && any_token(p, n, "12345"), "whole runs: %d tokens", n);
    CHECK_STATUS(nmz_bpe_set_digits(b, 256), NMZ_ERR_ARG);
    /* kept in the model file */
    CHECK_OK(nmz_bpe_set_digits(b, 3));
    if ((net = tiny_decoder(nmz_bpe_size(b), 1)) != NULL) {
        nmz_net *back = NULL;
        const char *path = test_path("digits.nmz");
        CHECK_OK(nmz_net_set_tokenizer(net, b));
        CHECK_OK(nmz_net_save(net, path));
        CHECK_OK(nmz_net_load(&back, path));
        CHECK(back && nmz_bpe_digits(nmz_net_tokenizer(back)) == 3);
        nmz_net_free(back);
        remove(path);
        nmz_net_free(net);
    }
    nmz_bpe_free(b);
}

/* import: tokenizer.json's pre_tokenizer says the rule; without one, the vocabulary shows it */
static void test_digits_import(void) {
    char d[1024], p[1200];
    nmz_bpe *bpe = NULL;
    nmz_net *net = NULL;
    FILE *f;
    snprintf(d, sizeof d, "%s", test_path("decoder-digits"));
    CHECK(write_checkpoint(d, &bpe));
    nmz_bpe_free(bpe);
    CHECK_OK(nmz_import(&net, d, NULL, NULL)); /* no tokenizer.json, and no token joins digits: one by one */
    CHECK(net && nmz_bpe_digits(nmz_net_tokenizer(net)) == 1);
    nmz_net_free(net);
    net = NULL;
    snprintf(p, sizeof p, "%s/tokenizer.json", d);
    if ((f = fopen(p, "wb")) != NULL) {
        fputs("{\"version\": \"1.0\", \"normalizer\": null, \"pre_tokenizer\": {\"type\": \"Sequence\", \"pretokenizers\": "
              "[{\"type\": \"Digits\", \"individual_digits\": true}, {\"type\": \"ByteLevel\", \"add_prefix_space\": false}]}, "
              "\"post_processor\": null}", f);
        fclose(f);
    }
    CHECK_OK(nmz_import(&net, d, NULL, NULL));
    CHECK(net && nmz_bpe_digits(nmz_net_tokenizer(net)) == 1);
    nmz_net_free(net);
    net = NULL;
    if ((f = fopen(p, "wb")) != NULL) {
        fputs("{\"pre_tokenizer\": {\"type\": \"Sequence\", \"pretokenizers\": [{\"type\": \"Split\", \"pattern\": {\"Regex\": "
              "\"(?i:'s|'t)|\\\\p{N}{1,3}| ?[^\\\\s\\\\p{L}\\\\p{N}]+\"}}, {\"type\": \"ByteLevel\", \"use_regex\": false}]}}", f);
        fclose(f);
    }
    CHECK_OK(nmz_import(&net, d, NULL, NULL));
    CHECK(net && nmz_bpe_digits(nmz_net_tokenizer(net)) == 3);
    nmz_net_free(net);
    remove(p);
    {
        static const char *const files[] = {"config.json", "model.safetensors", "vocab.json", "merges.txt"};
        int k;
        for (k = 0; k < 4; k++) {
            snprintf(p, sizeof p, "%s/%s", d, files[k]);
            remove(p);
        }
    }
}

/* every block type read from tests/data/dequant/quant.gguf (random blocks) gives the values of the
 * gguf Python package's reference dequantisation (tests/data/dequant/quant.expected), bit for bit; IQ3_S is refused
 * by name */
static void test_dequant(void) {
    static const char *const types[] = {"Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "Q2_K", "Q3_K",
                                        "Q4_K", "Q5_K", "Q6_K", "Q8_K", "IQ4_NL", "IQ4_XS"};
    nmz__weights *w = NULL;
    float *want = malloc(13 * 1024 * sizeof *want), got[1024];
    FILE *f = fopen("tests/data/dequant/quant.expected", "rb");
    int k, i;
    CHECK(want && f && fread(want, sizeof *want, 13 * 1024, f) == 13 * 1024);
    if (f) fclose(f);
    CHECK_OK(nmz__weights_open(&w, "tests/data/dequant/quant.gguf", "GGUF"));
    if (!w || !want) {
        free(want);
        nmz__weights_close(w);
        return;
    }
    for (k = 0; k < 13; k++) {
        int t = nmz__weights_find(w, types[k]), same = 1;
        CHECK_MSG(t >= 0, "no tensor %s", types[k]);
        if (t < 0) continue;
        CHECK_OK(nmz__weights_read_f32(w, t, got, 1024));
        for (i = 0; i < 1024; i++) same &= memcmp(&got[i], &want[k * 1024 + i], sizeof got[i]) == 0;
        CHECK_MSG(same, "%s: the values differ from the reference", types[k]);
    }
    CHECK(strstr(w->dequantised, "Q4_K") && strstr(w->dequantised, "IQ4_XS") && !strstr(w->dequantised, "IQ3_S"));
    k = nmz__weights_find(w, "IQ3_S");
    CHECK_STATUS(nmz__weights_read_f32(w, k, got, 1024), NMZ_ERR_UNSUPPORTED);
    CHECK(strstr(nmz_last_error(), "IQ3_S") != NULL);
    nmz__weights_close(w);
    free(want);
}

/* ------------------------------------- a long generation on the CPU */

/* The decoder of test_long_decoder (6 query heads over 2 key | value heads) generates 200 characters after its prime,
 * its cache growing to 208 positions. The text equals the whole pass's (no_cache) with the reference kernels (over 48
 * characters under the sanitizers, where the whole pass at every token takes minutes), and a batch row's (where the
 * cache's rows move apart) with the fast kernels. The cache is extended in place and the core reads each key and value
 * once per key | value head, so what grows with the text is that read alone. The shortest step of the last 32 tokens
 * may take 1.6 times the shortest of the first 32 (a busy machine only adds time), and of up to three runs the least
 * slowed counts (a busy moment slows one run, the code every run). On the development machine: 1.19 to 1.41 times in 30
 * runs, and 1.70 to 2.22 times in 10 runs (all failing) with the earlier 2.1.0 development code, which copied the cache
 * at every token. */
static void test_long_generation(void) {
    const double limit = 1.6;
    nmz_net *net = test_long_decoder();
    CHECK_MSG(net != NULL, "the decoder: %s", nmz_last_error());
    if (net) {
        nmz_gen_opts g = test_long_opts(TEST_LONG_LEN), w = test_long_opts(TEST_SANITIZED ? 48 : TEST_LONG_LEN);
        char *cached = NULL, *whole = NULL, *rows[2] = {NULL, NULL}, *fast = NULL;
        double start = 0.0, end = 0.0, ratio;
        int runs = 0;
        /* the reference kernels: the cache gives the whole pass's text */
        nmz_cpu_kernels_set_thread(NMZ_CPU_REFERENCE);
        CHECK_OK(nmz_net_generate(net, &w, &cached, NULL));
        w.no_cache = 1;
        CHECK_OK(nmz_net_generate(net, &w, &whole, NULL));
        CHECK_MSG(cached && whole && strlen(cached) == (size_t)w.length && !strcmp(cached, whole),
                  "%" PRId64 " positions: the cache's text is the whole pass's", w.length + 8);
        /* the fast kernels, timed: one row, then a batch of two (rows that move apart) gives it again */
        nmz_cpu_kernels_set_thread(NMZ_CPU_FAST);
        ratio = test_long_timing(net, TEST_LONG_LEN, limit, &fast, &start, &end, &runs);
        CHECK_OK(nmz_net_generate_batch(net, &g, 2, rows, NULL));
        nmz_cpu_kernels_set_thread(-1);
        CHECK_MSG(fast && rows[0] && rows[1] && !strcmp(fast, rows[0]) && !strcmp(fast, rows[1]),
                  "the fast kernels: one row's text is a batch row's");
        if (ratio < HUGE_VAL) {
            CHECK_MSG(ratio <= limit, "a token at the end takes %.3f ms, at the start %.3f ms (%d runs)", end * 1e3,
                      start * 1e3, runs);
            test_note("%d positions: %.3f ms a token at the start, %.3f ms at the end (%.2fx, %d run%s)",
                      TEST_LONG_LEN + 8, start * 1e3, end * 1e3, ratio, runs, runs > 1 ? "s" : "");
        }
        free(cached);
        free(whole);
        free(rows[0]);
        free(rows[1]);
        free(fast);
    }
    nmz_net_free(net);
}

/* ------------------------------------- the attention core's gradients */

/* the decoder's own loop for its attention gradients on the CPU before 2.1.0 moved them to the shared core: a score
 * row's ∂L/∂weights in double, ∂L/∂s/√d rounded once, heads in order */
static void former_decoder_loop(const nmz_attn_dims *g, const float *pq, const float *pkv, const float *pP,
                                const float *pdcv, float *pdq, float *pdkv) {
    const int64_t B = g->B, NH = g->H, G = g->G, T = g->T, Tk = g->Tk, Tp = g->Tp, d = g->d, QD = NH * d,
                  KD = NH / G * d;
    const double scale = 1.0 / sqrt((double)d);
    int64_t bb, h, t, j, e;
    for (bb = 0; bb < B; bb++)
        for (h = 0; h < NH; h++) {
            const int64_t kh = h / G;
            for (t = 0; t < T; t++) {
                const int64_t last = Tp + t;
                const float *q = pq + ((size_t)bb * T + t) * QD + (size_t)h * d;
                const float *p = pP + (((size_t)bb * NH + h) * T + t) * Tk;
                const float *dc = pdcv + ((size_t)bb * T + t) * QD + (size_t)h * d;
                float *dq = pdq + ((size_t)bb * T + t) * QD + (size_t)h * d;
                double dot = 0.0, gr[64];
                for (j = 0; j <= last; j++) {
                    const float *v = pkv + ((size_t)bb * Tk + j) * 2 * KD + KD + (size_t)kh * d;
                    float *dv = pdkv + ((size_t)bb * Tk + j) * 2 * KD + KD + (size_t)kh * d;
                    gr[j] = nmz__dot(dc, v, d);
                    dot += p[j] * gr[j];
                    for (e = 0; e < d; e++) dv[e] += p[j] * dc[e];
                }
                for (j = 0; j <= last; j++) {
                    const float *kj = pkv + ((size_t)bb * Tk + j) * 2 * KD + (size_t)kh * d;
                    float *dk = pdkv + ((size_t)bb * Tk + j) * 2 * KD + (size_t)kh * d;
                    const float gg = (float)(p[j] * (gr[j] - dot) * scale);
                    for (e = 0; e < d; e++) {
                        dq[e] += gg * kj[e];
                        dk[e] += gg * q[e];
                    }
                }
            }
        }
}

static double worst_rel(const float *a, const float *b, size_t n) {
    double big = 0.0, worst = 0.0;
    size_t i;
    for (i = 0; i < n; i++) big = fabs(a[i]) > big ? fabs(a[i]) : big;
    for (i = 0; i < n; i++) worst = fabs(a[i] - b[i]) > worst ? fabs(a[i] - b[i]) : worst;
    return big > 0.0 ? worst / big : worst;
}

/* The decoder's attention gradients on the CPU come from the shared core with no scores' gradient kept (dP NULL): the
 * decoder's former loop's bits, with 6 query heads over 2 key | value heads and 4 cached positions. With dP the core
 * gives the same gradients; the fast core gives them within 1e-5 of the largest. */
static void test_attention_core(void) {
    enum { B = 2, NH = 6, NK = 2, T = 5, Tp = 4, d = 8, Tk = Tp + T, QD = NH * d, KD = NK * d };
    const nmz_attn_dims g = {B, NH, NH / NK, T, Tk, Tp, d, (size_t)QD, (size_t)2 * KD, (size_t)KD, (size_t)QD, 0};
    static float q[B * T * QD], kv[B * Tk * 2 * KD], P[B * NH * T * Tk], ctx[B * T * QD], dc[B * T * QD],
        dP[B * NH * T * Tk], dq[4][B * T * QD], dkv[4][B * Tk * 2 * KD];
    nmz_rng r;
    size_t i;
    nmz_rng_seed(&r, 5, 0);
    for (i = 0; i < sizeof q / sizeof *q; i++) q[i] = (float)(2.0 * nmz_rng_uniform(&r) - 1.0);
    for (i = 0; i < sizeof kv / sizeof *kv; i++) kv[i] = (float)(2.0 * nmz_rng_uniform(&r) - 1.0);
    for (i = 0; i < sizeof dc / sizeof *dc; i++) dc[i] = (float)(2.0 * nmz_rng_uniform(&r) - 1.0);
    nmz__ref_attend(&g, q, kv, P, NULL, ctx); /* the weights */
    memset(dq, 0, sizeof dq);
    memset(dkv, 0, sizeof dkv);
    former_decoder_loop(&g, q, kv, P, dc, dq[0], dkv[0]);
    CHECK_OK(nmz__ref_attend_back(&g, q, kv, P, dc, NULL, dq[1], dkv[1]));
    CHECK_OK(nmz__ref_attend_back(&g, q, kv, P, dc, dP, dq[2], dkv[2]));
    CHECK_OK(nmz__fast_attend_back(&g, q, kv, P, dc, NULL, dq[3], dkv[3]));
    CHECK_MSG(!memcmp(dq[0], dq[1], sizeof dq[0]) && !memcmp(dkv[0], dkv[1], sizeof dkv[0]),
              "the core without dP: the decoder's former loop, bit for bit");
    CHECK_MSG(!memcmp(dq[1], dq[2], sizeof dq[1]) && !memcmp(dkv[1], dkv[2], sizeof dkv[1]),
              "the core with dP: the same gradients");
    CHECK_MSG(worst_rel(dq[0], dq[3], sizeof dq[0] / sizeof(float)) <= 1e-5 &&
                  worst_rel(dkv[0], dkv[3], sizeof dkv[0] / sizeof(float)) <= 1e-5,
              "the fast core: within 1e-5 (%.2e, %.2e)", worst_rel(dq[0], dq[3], sizeof dq[0] / sizeof(float)),
              worst_rel(dkv[0], dkv[3], sizeof dkv[0] / sizeof(float)));
}

/* A prompt longer than a block of the cache's (600 characters: blocks of 512 and 88 positions, the second against the
 * first's keys and values) gives the text of one pass over the whole window at every step (no_cache), bit for bit
 * with the reference kernels. */
static void test_long_prompt(void) {
    nmz_net *net = test_long_decoder();
    CHECK_MSG(net != NULL, "the decoder: %s", nmz_last_error());
    if (net) {
        nmz_gen_opts g = test_prompt_opts();
        char *blocks = NULL, *whole = NULL;
        CHECK(g.prime != NULL);
        nmz_cpu_kernels_set_thread(NMZ_CPU_REFERENCE);
        CHECK_OK(nmz_net_generate(net, &g, &blocks, NULL));
        g.no_cache = 1;
        CHECK_OK(nmz_net_generate(net, &g, &whole, NULL));
        nmz_cpu_kernels_set_thread(-1);
        CHECK_MSG(blocks && whole && strlen(blocks) == TEST_PROMPT_GEN && !strcmp(blocks, whole),
                  "a prompt of %d characters: '%s' in blocks, '%s' in one pass", TEST_PROMPT_LEN, blocks ? blocks : "",
                  whole ? whole : "");
        free((char *)g.prime);
        free(blocks);
        free(whole);
    }
    nmz_net_free(net);
}

/* a traced pass of rotary attention with shared key | value heads (4 query heads, 2 key | value heads) records what
 * the views read: its keys and values apart, its scores, head_dim and kv_heads; each score is the rotated query's
 * dot product with its group's rotated key over sqrt(d), and the weights are the scores' softmax */
static void test_rope_trace(void) {
    nmz_net *net = tiny_decoder(20, 5);
    nmz_trace_recorder *rec = NULL, *pre = NULL;
    nmz_tensor x = NMZ_TENSOR_EMPTY, x8 = NMZ_TENSOR_EMPTY;
    const nmz_trace_event *ev = NULL;
    const nmz_tensor *q, *k, *v, *s, *w;
    double heads = 0, kv_heads = 0, d = 0, err_s = 0, err_w = 0;
    int i, h, t, j, future = 0;
    int64_t xs[2] = {1, 7}, x8s[2] = {1, 8};
    size_t e;
    nmz_rng r;
    CHECK(net != NULL);
    if (!net) return;
    nmz_rng_seed(&r, 9, 1);
    randomize_params(net, &r, 0.2);
    CHECK_OK(nmz_trace_recorder_create(&rec));
    CHECK_OK(nmz_trace_recorder_create(&pre));
    CHECK_OK(nmz_tensor_init(&x, 2, xs));
    CHECK_OK(nmz_tensor_init(&x8, 2, x8s));
    for (i = 0; i < 8; i++) x8.data[i] = (float)((i * 3 + 1) % 20);
    for (i = 0; i < 7; i++) x.data[i] = (float)((i * 7 + 3) % 20);
    /* a longer traced pass first: its scores lie where this pass's future is, unless the layer clears them */
    nmz_net_set_trace(net, nmz_trace_recorder_fn, pre);
    CHECK_OK(nmz_net_forward(net, &x8, NULL));
    nmz_net_set_trace(net, nmz_trace_recorder_fn, rec);
    CHECK_OK(nmz_net_forward(net, &x, NULL));
    nmz_net_set_trace(net, NULL, NULL);
    for (e = 0; e < nmz_trace_recorder_count(rec) && !ev; e++)
        if (!strcmp(nmz_trace_recorder_get(rec, e)->layer_type, "rope_attention") &&
            nmz_trace_recorder_get(rec, e)->phase == NMZ_TRACE_FORWARD)
            ev = nmz_trace_recorder_get(rec, e);
    CHECK(ev != NULL);
    if (ev) {
        q = nmz_trace_find(ev, "q");
        k = nmz_trace_find(ev, "k");
        v = nmz_trace_find(ev, "v");
        s = nmz_trace_find(ev, "scores");
        w = nmz_trace_find(ev, "weights");
        CHECK(nmz_trace_scalar_get(ev, "heads", &heads) && nmz_trace_scalar_get(ev, "kv_heads", &kv_heads) &&
              nmz_trace_scalar_get(ev, "head_dim", &d) && heads == 4 && kv_heads == 2 && d == 4);
        CHECK(q && k && v && s && w && k->rank == 3 && k->shape[1] == 7 && k->shape[2] == 8 && v->shape[2] == 8 &&
              s->rank == 4 && s->shape[1] == 4 && s->shape[2] == 7 && s->shape[3] == 7);
        for (h = 0; q && k && s && w && h < 4; h++)
            for (t = 0; t < 7; t++) {
                const float *sr = s->data + ((size_t)h * 7 + t) * 7, *wr = w->data + ((size_t)h * 7 + t) * 7;
                double mx = -HUGE_VAL, sum = 0;
                for (j = 0; j <= t; j++) {
                    double dot = 0;
                    int c;
                    for (c = 0; c < 4; c++) dot += (double)q->data[(size_t)t * 16 + h * 4 + c] * k->data[(size_t)j * 8 + (h / 2) * 4 + c];
                    err_s = fmax(err_s, fabs(dot / 2.0 - sr[j]));
                    mx = fmax(mx, sr[j]);
                }
                for (j = 0; j <= t; j++) sum += exp(sr[j] - mx);
                for (j = 0; j <= t; j++) err_w = fmax(err_w, fabs(exp(sr[j] - mx) / sum - wr[j]));
                for (j = t + 1; j < 7; j++) future += sr[j] != 0.0f; /* masked: 0, as the weights */
            }
        CHECK(err_s < 1e-5 && err_w < 1e-6);
        CHECK_MSG(future == 0, "%d future scores are not 0", future);
    }
    nmz_tensor_free(&x);
    nmz_tensor_free(&x8);
    nmz_trace_recorder_free(pre);
    nmz_trace_recorder_free(rec);
    nmz_net_free(net);
}

/* 2.2.0: nmz_gen_window says when a generation goes past the window (the prime's tokens and the length together), and
 * on_step stops one at its next step, each text as made so far */
static int stop_after_5(void *user) { return ++*(int *)user > 5; }

static void test_gen_window_and_stop(void) {
    nmz_net *net = test_long_decoder();
    CHECK_MSG(net != NULL, "the decoder: %s", nmz_last_error());
    if (net) {
        nmz_gen_opts g = nmz_gen_defaults();
        char *out = NULL, *outs[2] = {NULL, NULL};
        size_t n = 0, ns[2] = {0, 0};
        int steps = 0;
        g.prime = "the cat";
        g.length = 1024 - 7;
        CHECK(nmz_gen_window(net, &g) == 0); /* 7 + 1017 = 1024: it fits */
        g.length++;
        CHECK(nmz_gen_window(net, &g) == 1024);
        g.context = 100;
        CHECK(nmz_gen_window(net, &g) == 100);
        g.context = 0;
        g.length = 50;
        g.on_step = stop_after_5;
        g.user = &steps;
        CHECK_OK(nmz_net_generate(net, &g, &out, &n));
        CHECK_MSG(out && n == 5 && steps == 6, "stopped after %zu characters (%d calls)", n, steps);
        steps = 0;
        CHECK_OK(nmz_net_generate_batch(net, &g, 2, outs, ns));
        CHECK(ns[0] == 5 && ns[1] == 5);
        free(out);
        free(outs[0]);
        free(outs[1]);
        nmz_net_free(net);
    }
}

const test_case decoder_tests[] = {
    {"decoder/gen_window_and_stop", test_gen_window_and_stop},
    {"decoder/rope_trace", test_rope_trace},
    {"decoder/gradients", test_gradients},
    {"decoder/rmsnorm_by_hand", test_rmsnorm_by_hand},
    {"decoder/cache_and_file", test_cache_and_file},
    {"decoder/long_generation", test_long_generation},
    {"decoder/long_prompt", test_long_prompt},
    {"decoder/attention_core", test_attention_core},
    {"decoder/import", test_import},
    {"decoder/digits", test_digits},
    {"decoder/digits_import", test_digits_import},
    {"decoder/dequant", test_dequant},
    {NULL, NULL},
};
