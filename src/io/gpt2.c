/* gpt2.c — import a Hugging Face GPT-2 checkpoint:
 * config.json, model.safetensors, vocab.json and merges.txt in one directory
 * (openai-community/gpt2 and its larger siblings) become a NeuroMZ net with
 * the same arithmetic:
 *
 *   wte [V, D]                        embedding W (and, tied, the output)
 *   wpe [P, D]                        learned positions, P of them
 *   h.i.ln_1 / ln_2 (weight, bias)    the block's ln1 / ln2 (g, b), ε = 1e-5
 *   h.i.attn.c_attn (weight [D, 3D])  attn.W_qkv: GPT-2's Conv1D stores
 *                                     [in, out] (y = x·W, the transpose of
 *                                     torch.nn.Linear's [out, in]); NeuroMZ
 *                                     stores dense weights [in, out] too, so
 *                                     it is copied as it is; the fused
 *                                     [q | k | v] columns, head h at
 *                                     columns h·d … h·d + d − 1 of each part,
 *                                     are NeuroMZ's layout as well
 *   h.i.attn.c_proj                   attn.W_o, b_o
 *   h.i.mlp.c_fc / c_proj             ffn.W1, b1 / ffn.W2, b2
 *   activation "gelu_new"             gelu_tanh; "gelu" = gelu
 *   ln_f                              the final ln
 *   the LM head (tied, no bias)       vocab:tied:nobias
 *
 * h.i.attn.bias (the causal mask buffer) is not a weight and is skipped; a
 * "transformer." prefix on the names is accepted. */
#include "internal.h"
#include "weights.h"

#include <errno.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* the number after "key": in a small JSON file (or the string, quoted) */
static int json_number(const char *js, const char *key, double *v) {
    char pat[64];
    const char *p;
    snprintf(pat, sizeof pat, "\"%s\"", key);
    if (!(p = strstr(js, pat))) return 0;
    p += strlen(pat);
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n' || *p == ':') p++;
    if (!((*p >= '0' && *p <= '9') || *p == '-' || *p == '.')) return 0;
    *v = strtod(p, NULL);
    return 1;
}

static int json_string(const char *js, const char *key, char *out, size_t n) {
    char pat[64];
    const char *p, *q;
    snprintf(pat, sizeof pat, "\"%s\"", key);
    if (!(p = strstr(js, pat))) return 0;
    p += strlen(pat);
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n' || *p == ':') p++;
    if (*p != '"' || !(q = strchr(p + 1, '"')) || (size_t)(q - p - 1) >= n) return 0;
    memcpy(out, p + 1, (size_t)(q - p - 1));
    out[q - p - 1] = '\0';
    return 1;
}

static void tell(nmz_line_fn print, void *user, const char *fmt, ...)
#if defined(__GNUC__)
    __attribute__((format(printf, 3, 4)))
#endif
    ;
static void tell(nmz_line_fn print, void *user, const char *fmt, ...) {
    char line[512];
    va_list ap;
    if (!print) return;
    va_start(ap, fmt);
    vsnprintf(line, sizeof line, fmt, ap);
    va_end(ap);
    print(line, user);
}

/* copy tensor `name` (with or without "transformer.") into param `t` */
static nmz_status fill(const nmz__weights *st, const char *name, nmz_tensor *t) {
    char full[160];
    int i = nmz__weights_find(st, name), rank = 0, k;
    int64_t shape[8];
    if (i < 0) {
        snprintf(full, sizeof full, "transformer.%s", name);
        i = nmz__weights_find(st, full);
    }
    if (i < 0) return nmz__fail(NMZ_ERR_FORMAT, "the checkpoint has no tensor '%s'", name);
    nmz__weights_info(st, i, &rank, shape, NULL);
    if (rank != t->rank) return nmz__fail(NMZ_ERR_SHAPE, "'%s' has rank %d, the NeuroMZ parameter %d", name, rank, t->rank);
    for (k = 0; k < rank; k++)
        if (shape[k] != t->shape[k])
            return nmz__fail(NMZ_ERR_SHAPE, "'%s' has dimension %d = %lld, the NeuroMZ parameter %d", name, k,
                             (long long)shape[k], t->shape[k]);
    return nmz__weights_read_f32(st, i, nmz__hw(t), t->size);
}

nmz_status nmz_import_gpt2(nmz_net **out, const char *dir, nmz_line_fn print, void *user) {
    char path[1100];
    if (!out || !dir) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    snprintf(path, sizeof path, "%.1000s/model.safetensors", dir);
    return nmz__import_gpt2(out, dir, path, print, user);
}

static nmz_status build(nmz_net **out, const char *dir, const nmz__weights *st, const char *weights, nmz_line_fn print, void *user);

/* the GPT-2 architecture of the import registry (import.c): config.json in dir, the
 * weights in a safetensors file */
nmz_status nmz__import_gpt2(nmz_net **out, const char *dir, const char *weights, nmz_line_fn print, void *user) {
    nmz__weights *w = NULL;
    nmz_status s;
    if (!out || !dir) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    *out = NULL;
    if ((s = nmz__weights_open(&w, weights, "safetensors")) != NMZ_OK) return s;
    s = build(out, dir, w, weights, print, user);
    nmz__weights_close(w);
    return s;
}

/* GPT-2's layout of tensors (the fused attention of block 0), with or without "transformer." */
int nmz__probe_gpt2(const nmz__import_src *src) {
    return !src->gguf && (nmz__weights_find(src->w, "h.0.attn.c_attn.weight") >= 0 ||
                          nmz__weights_find(src->w, "transformer.h.0.attn.c_attn.weight") >= 0);
}

/* the same from any weights file the registry reads (PyTorch .bin, ONNX initializers ...) */
nmz_status nmz__import_gpt2_src(nmz_net **out, const nmz__import_src *src, nmz_line_fn print, void *user) {
    if (src->gguf) return nmz__fail(NMZ_ERR_UNSUPPORTED, "GPT-2 from a GGUF file is not read; import its safetensors checkpoint");
    return build(out, src->dir, src->w, src->weights, print, user);
}

static nmz_status build(nmz_net **out, const char *dir, const nmz__weights *st, const char *weights, nmz_line_fn print, void *user) {
    char path[1100], vj[1100], mt[1100], act_name[32] = "", *cfg = NULL;
    double v;
    int L = 0, H = 0, D = 0, P = 0, V = 0, i, pass, shape[1] = {NMZ_ANY_LENGTH};
    double eps = 1e-5;
    nmz_act act = NMZ_ACT_GELU_TANH;
    nmz_net *net = NULL;
    nmz_bpe *bpe = NULL;
    nmz_status s;
    FILE *f;
    long n;
    if (!out || !dir) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    *out = NULL;
    /* config.json */
    snprintf(path, sizeof path, "%.1000s/config.json", dir);
    if (!(f = nmz__fopen(path, "rb"))) return nmz__open_fail(path, errno);
    fseek(f, 0, SEEK_END);
    n = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (n <= 0 || n > 1000000 || !(cfg = malloc((size_t)n + 1)) || fread(cfg, 1, (size_t)n, f) != (size_t)n) {
        fclose(f);
        free(cfg);
        return nmz__fail(NMZ_ERR_FORMAT, "%s: cannot read config.json", dir);
    }
    fclose(f);
    cfg[n] = '\0';
    if (json_number(cfg, "n_layer", &v)) L = (int)v;
    if (json_number(cfg, "n_head", &v)) H = (int)v;
    if (json_number(cfg, "n_embd", &v)) D = (int)v;
    if (json_number(cfg, "n_positions", &v) || json_number(cfg, "n_ctx", &v)) P = (int)v;
    if (json_number(cfg, "vocab_size", &v)) V = (int)v;
    if (json_number(cfg, "layer_norm_epsilon", &v)) eps = v;
    json_string(cfg, "activation_function", act_name, sizeof act_name);
    free(cfg);
    if (L < 1 || L > 1000 || H < 1 || D < 1 || D % H || P < 1 || P > 1000000 || V < 257 || V > NMZ_MAX_VOCAB)
        return nmz__fail(NMZ_ERR_FORMAT, "%s/config.json: not a GPT-2 configuration (n_layer %d, n_head %d, n_embd %d, n_positions %d, "
                                         "vocab_size %d)", dir, L, H, D, P, V);
    if (fabs(eps - NMZ_LAYERNORM_EPS) > 1e-12)
        return nmz__fail(NMZ_ERR_UNSUPPORTED, "layer_norm_epsilon %g: NeuroMZ's LayerNorm uses %g", eps, (double)NMZ_LAYERNORM_EPS);
    if (!strcmp(act_name, "gelu")) act = NMZ_ACT_GELU;
    else if (act_name[0] && strcmp(act_name, "gelu_new") && strcmp(act_name, "gelu_pytorch_tanh"))
        return nmz__fail(NMZ_ERR_UNSUPPORTED, "activation_function '%s' (gelu_new, gelu_pytorch_tanh and gelu are known)", act_name);
    tell(print, user, "configuration: %d layers, %d heads, width %d, context %d, vocabulary %d, %s", L, H, D, P, V,
         nmz_act_name(act));
    /* the net: measured first (its layers shaped, nothing allocated), then built when it fits */
    for (pass = 0; pass < 2; pass++) {
        if (!pass) nmz__measure_begin();
        if ((s = nmz_net_create(&net, 1, shape, 1)) != NMZ_OK) goto done;
        if ((s = nmz_net_add(net, nmz_layer_embedding(V, D, NMZ_INIT_AUTO))) != NMZ_OK ||
            (s = nmz_net_add(net, nmz_layer_posenc(NMZ_POS_LEARNED, P))) != NMZ_OK)
            goto done;
        for (i = 0; i < L; i++)
            if ((s = nmz_net_add(net, nmz_layer_block(H, D / H, 4 * D, act, 0.0f))) != NMZ_OK) goto done;
        if ((s = nmz_net_add(net, nmz_layer_layernorm())) != NMZ_OK ||
            (s = nmz_net_add(net, nmz_layer_tied_output_nobias(V))) != NMZ_OK ||
            (s = nmz_net_add(net, nmz_layer_activation(NMZ_ACT_SOFTMAX, 0))) != NMZ_OK)
            goto done;
        if (!pass) {
            size_t need;
            nmz__net_finish_build(net); /* (the optimizer's two moments of every parameter: made with the net) */
            need = nmz__measure_end();
            nmz_net_free(net);
            net = NULL;
            if ((s = nmz__host_memory_check(need, "the model (its weights, their gradients and the optimizer's state)")) != NMZ_OK) goto done;
        }
    }
    if ((s = nmz_net_set_loss(net, NMZ_LOSS_CROSS_ENTROPY)) != NMZ_OK || (s = nmz_net_build(net)) != NMZ_OK) goto done;
    tell(print, user, "built: %zu parameters", nmz_net_param_count(net));
    /* the weights */
    snprintf(path, sizeof path, "%.1000s", weights);
    if ((s = fill(st, "wte.weight", nmz_layer_param_value(nmz_net_layer(net, 0), 0))) != NMZ_OK ||
        (s = fill(st, "wpe.weight", nmz_layer_param_value(nmz_net_layer(net, 1), 0))) != NMZ_OK)
        goto done;
    for (i = 0; i < L; i++) {
        static const char *const k_from[12] = {"ln_1.weight",      "ln_1.bias",     "attn.c_attn.weight", "attn.c_attn.bias",
                                               "attn.c_proj.weight", "attn.c_proj.bias", "ln_2.weight",     "ln_2.bias",
                                               "mlp.c_fc.weight",  "mlp.c_fc.bias", "mlp.c_proj.weight", "mlp.c_proj.bias"};
        nmz_layer *blk = nmz_net_layer(net, 2 + i);
        int k;
        if (nmz_layer_param_count(blk) != 12) {
            s = nmz__fail(NMZ_ERR_STATE, "a block has %d parameters, the importer expects 12", nmz_layer_param_count(blk));
            goto done;
        }
        for (k = 0; k < 12; k++) {
            char name[96];
            snprintf(name, sizeof name, "h.%d.%s", i, k_from[k]);
            if ((s = fill(st, name, nmz_layer_param_value(blk, k))) != NMZ_OK) goto done;
        }
    }
    if ((s = fill(st, "ln_f.weight", nmz_layer_param_value(nmz_net_layer(net, 2 + L), 0))) != NMZ_OK ||
        (s = fill(st, "ln_f.bias", nmz_layer_param_value(nmz_net_layer(net, 2 + L), 1))) != NMZ_OK)
        goto done;
    tell(print, user, "weights: %d tensors from %s", 2 + 12 * L + 2, path);
    /* the tokenizer */
    snprintf(vj, sizeof vj, "%.1000s/vocab.json", dir);
    snprintf(mt, sizeof mt, "%.1000s/merges.txt", dir);
    if ((s = nmz_bpe_load_gpt2(&bpe, vj, mt)) != NMZ_OK) goto done;
    if (nmz_bpe_size(bpe) != V) {
        s = nmz__fail(NMZ_ERR_FORMAT, "vocab.json has %d tokens, the model %d", nmz_bpe_size(bpe), V);
        goto done;
    }
    nmz__import_digits(dir, bpe, print, user); /* from tokenizer.json, or the vocabulary */
    if ((s = nmz_net_set_tokenizer(net, bpe)) != NMZ_OK) goto done;
    tell(print, user, "tokenizer: byte-level BPE, %d tokens, %d merges, %d special", nmz_bpe_size(bpe), nmz_bpe_merge_count(bpe),
         nmz_bpe_special_count(bpe));
    { /* fine-tuning defaults (GPT-2 style); every one can be changed with set or train options */
        nmz_train_opts *o = nmz_net_train_config(net);
        o->optimizer = NMZ_OPT_ADAMW;
        o->learning_rate = 5e-5f;
        o->weight_decay = 0.01f;
        o->beta1 = 0.9f;
        o->beta2 = 0.999f;
        o->epsilon = 1e-8f;
        o->batch_size = 4;
        o->max_epochs = 1;
        o->seq_len = P < 256 ? P : 256;
        o->schedule = NMZ_SCHED_WARMUP_COSINE;
        o->warmup_steps = 100;
        o->min_lr = 0.0f;
        o->clip_norm = 1.0f;
        o->target_loss = 0.0;
        o->shuffle = 1;
        o->val_fraction = 0.05f;
    }
    *out = net;
    net = NULL;
done:
    nmz__measure_end(); /* (a refusal while measuring) */
    nmz_bpe_free(bpe);
    nmz_net_free(net);
    return s;
}
