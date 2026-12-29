/* llama.c — the import registry's decoder with RMSNorm, rotary attention with
 * shared key/value heads and a gated feed-forward: a
 * Hugging Face checkpoint (config.json "model_type": "llama", its weights in
 * safetensors, PyTorch .bin or ONNX, vocab.json and merges.txt) or a GGUF
 * file ("general.architecture": "llama", the tokenizer in its metadata)
 * becomes a NeuroMZ net with the same arithmetic:
 *
 *   embed_tokens [V, D]            token_embd       embedding (and, tied, the output)
 *   per layer i:
 *     input_layernorm              attn_norm        res(rmsnorm, rope_attention)
 *     self_attn.q/k/v/o_proj       attn_q/k/v/output
 *     post_attention_layernorm     ffn_norm         res(rmsnorm, glu_ffn)
 *     mlp.gate/up/down_proj        ffn_gate/up/down
 *   norm                           output_norm      rmsnorm
 *   lm_head (absent: tied)         output           vocab:tied:nobias, or a dense layer
 *
 * A Linear weight is [out, in]; NeuroMZ's are [in, out]: transposed while
 * read. llama.cpp's converter reorders the rows of q and k inside each head
 * (its rotation turns neighbouring values, Hugging Face's turns i and
 * i + d/2): GGUF's q and k rows are put back in Hugging Face's order. */
#include "internal.h"
#include "weights.h"

#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void tell(nmz_line_fn print, void *user, const char *fmt, ...)
#if defined(__GNUC__)
    __attribute__((format(printf, 3, 4)))
#endif
    ;
static void tell(nmz_line_fn print, void *user, const char *fmt, ...) {
    char *line;
    va_list ap;
    if (!print) return;
    va_start(ap, fmt);
    line = nmz__vaprintf(fmt, ap);
    va_end(ap);
    print(line ? line : "(out of memory for this line)", user);
    free(line);
}

/* config.json: the value after "key": (a number, true/false, null, or a string) */
#define cfg_value nmz__json_value
#define cfg_num nmz__json_number

/* 1 true, 0 false, -1 absent or null */
static int cfg_bool(const char *js, const char *key) {
    const char *p = cfg_value(js, key);
    if (!p) return -1;
    if (!strncmp(p, "true", 4)) return 1;
    if (!strncmp(p, "false", 5)) return 0;
    return -1;
}

/* GGUF's key of a setting: general.architecture's prefix + "." + gkey (malloc'd; NULL: no memory) */
static char *gguf_key(const nmz__import_src *src, const char *gkey) { return nmz__aprintf("%s.%s", src->gguf_arch, gkey); }

/* a setting: config.json's key, or GGUF's "llama." + gkey (-1: no memory for the key) */
static int setting(const nmz__import_src *src, const char *key, const char *gkey, double *v) {
    if (src->gguf) {
        char *k = gguf_key(src, gkey);
        int r = k ? nmz__weights_meta_num(src->w, k, v) : -1;
        free(k);
        return r;
    }
    return cfg_num(src->cfg, key, v);
}

/* a setting as an int of at least lo into *out: 1 set, 0 absent; -1 (and *bad) not one, or no memory */
static int int_setting(const nmz__import_src *src, const char *key, const char *gkey, int lo, int *out, int *bad) {
    double v;
    int r = setting(src, key, gkey, &v);
    if (r < 0 || (r && !nmz__json_int(v, lo, out))) return *bad = 1, -1;
    return r;
}

/* the same for a size (int64_t) */
static int size_setting(const nmz__import_src *src, const char *key, const char *gkey, int64_t lo, int64_t *out, int *bad) {
    double v;
    int r = setting(src, key, gkey, &v);
    if (r < 0 || (r && !nmz__json_size(v, lo, out))) return *bad = 1, -1;
    return r;
}

typedef struct names {
    int gguf;
    char buf[160]; /* the longest role below, "model.layers.", an int and a dot: bounded by this file's names */
} names;

/* the tensor of a role in layer i (-1: not in a layer) in the file's naming */
static const char *tname(names *n, const char *hf, const char *gg, int i) {
    if (i < 0) snprintf(n->buf, sizeof n->buf, "%s", n->gguf ? gg : hf);
    else if (n->gguf) snprintf(n->buf, sizeof n->buf, "blk.%d.%s", i, gg);
    else snprintf(n->buf, sizeof n->buf, "model.layers.%d.%s", i, hf);
    return n->buf;
}

/* tensor `name` into param t: vectors as they are, [out, in] matrices transposed into [in, out]. heads > 0: a
 * GGUF q or k whose rows are put back in Hugging Face's order first (heads of t->shape[1]/heads rows) */
static nmz_status fill(const nmz__weights *w, const char *name, nmz_tensor *t, int transpose, int heads) {
    int i = nmz__weights_find(w, name), rank = 0;
    int64_t shape[W_RANK], r, c;
    float *tmp, *dst = nmz__hw(t);
    nmz_status s;
    if (i < 0) return nmz__fail(NMZ_ERR_FORMAT, "the checkpoint has no tensor '%s'", name);
    if ((s = nmz__weights_info(w, i, &rank, shape, NULL)) != NMZ_OK) return s;
    if (!transpose) {
        if (rank != t->rank || (int64_t)t->size != (rank == 1 ? shape[0] : shape[0] * shape[1]) ||
            (rank == 2 && (shape[0] != t->shape[0] || shape[1] != t->shape[1])) || (rank == 1 && shape[0] != t->shape[0]))
            return nmz__fail(NMZ_ERR_SHAPE, "'%s' has %d dimension(s) (%" PRId64 " ...), the NeuroMZ parameter %" PRId64 " values", name,
                             rank, shape[0], t->size);
        return nmz__weights_read_f32(w, i, dst, (size_t)t->size);
    }
    if (rank != 2 || t->rank != 2 || shape[0] != t->shape[1] || shape[1] != t->shape[0])
        return nmz__fail(NMZ_ERR_SHAPE, "'%s' is [%" PRId64 ", %" PRId64 "], the NeuroMZ parameter [%" PRId64 ", %" PRId64 "] transposed",
                         name, shape[0], rank > 1 ? shape[1] : (int64_t)0, t->shape[0], t->shape[1]);
    if (!(tmp = malloc((size_t)t->size * sizeof *tmp))) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    if ((s = nmz__weights_read_f32(w, i, tmp, (size_t)t->size)) != NMZ_OK) {
        free(tmp);
        return s;
    }
    {
        const int64_t out = shape[0], in = shape[1], d = heads > 0 ? out / heads : 0;
        for (r = 0; r < out; r++) {
            int64_t from = r;
            if (heads > 0) { /* Hugging Face row h·d + t·d/2 + j is GGUF's row h·d + 2j + t */
                const int64_t h = r / d, rest = r % d, tt = rest / (d / 2), j = rest % (d / 2);
                from = h * d + 2 * j + tt;
            }
            for (c = 0; c < in; c++) dst[(size_t)c * out + r] = tmp[(size_t)from * in + c];
        }
    }
    free(tmp);
    return NMZ_OK;
}

/* the layout of these tensors in block 0: the attention's q projection, the gated feed-forward's
 * gate, and a norm with a gain and no bias (RMSNorm) */
int nmz__probe_llama(const nmz__import_src *src) {
    const nmz__weights *w = src->w;
    if (src->gguf)
        return nmz__weights_find(w, "blk.0.attn_q.weight") >= 0 && nmz__weights_find(w, "blk.0.ffn_gate.weight") >= 0 &&
               nmz__weights_find(w, "blk.0.attn_norm.weight") >= 0 && nmz__weights_find(w, "blk.0.attn_norm.bias") < 0;
    return nmz__weights_find(w, "model.layers.0.self_attn.q_proj.weight") >= 0 &&
           nmz__weights_find(w, "model.layers.0.mlp.gate_proj.weight") >= 0 &&
           nmz__weights_find(w, "model.layers.0.input_layernorm.weight") >= 0 &&
           nmz__weights_find(w, "model.layers.0.input_layernorm.bias") < 0;
}

/* the tokenizer: GGUF's lists, or vocab.json + merges.txt beside the weights */
static nmz_status tokenizer(const nmz__import_src *src, int V, nmz_bpe **out, nmz_line_fn print, void *user) {
    nmz_status s;
    if (src->gguf) {
        /* a byte-level BPE is what its lists are (tokens in the byte map, merges of them), whatever
         * name tokenizer.ggml.model gives it; lists of another kind of tokenizer do not map and are refused */
        char *const *tok, *const *mer;
        int64_t nt = nmz__weights_meta_strs(src->w, "tokenizer.ggml.tokens", &tok);
        int64_t nm = nmz__weights_meta_strs(src->w, "tokenizer.ggml.merges", &mer);
        if (nt < 0 || nm < 0)
            return nmz__fail(NMZ_ERR_UNSUPPORTED, "the file's tokenizer has no merges (tokenizer.ggml.merges): not a byte-level "
                                                  "BPE, the kind NeuroMZ reads");
        if (nt > INT_MAX || nm > INT_MAX) /* (the tokenizer counts in int) */
            return nmz__fail(NMZ_ERR_FORMAT, "the tokenizer's lists are longer than an int counts");
        if ((s = nmz__bpe_from_lists(out, tok, (int)nt, mer, (int)nm, "the GGUF tokenizer")) != NMZ_OK) return s;
    } else {
        char *vj = nmz__aprintf("%s/vocab.json", src->dir), *mt = nmz__aprintf("%s/merges.txt", src->dir);
        if (!vj || !mt) s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        else if (!nmz__is_file(vj) || !nmz__is_file(mt))
            s = nmz__fail(NMZ_ERR_FORMAT, "%s: no vocab.json and merges.txt (a byte-level BPE tokenizer) beside the weights", src->dir);
        else s = nmz_bpe_load_gpt2(out, vj, mt);
        free(vj);
        free(mt);
        if (s != NMZ_OK) return s;
    }
    if (nmz_bpe_size(*out) != V) {
        s = nmz__fail(NMZ_ERR_FORMAT, "the tokenizer has %d tokens, the model %d", nmz_bpe_size(*out), V);
        nmz_bpe_free(*out);
        *out = NULL;
        return s;
    }
    tell(print, user, "tokenizer: byte-level BPE, %d tokens, %d merges, %d special", nmz_bpe_size(*out), nmz_bpe_merge_count(*out),
         nmz_bpe_special_count(*out));
    nmz__import_digits(src->gguf ? NULL : src->dir, *out, print, user); /* how the tokenizer cuts numbers */
    return NMZ_OK;
}

/* a tensor this structure builds from (layer roles in either naming), or a buffer that is not a
 * weight (an old checkpoint's rotary table; a tied model's copy of its embedding as lm_head) */
static int used(const char *name, int L, int gguf, int tied, int bias) {
    static const char *const hf[12] = {"input_layernorm.weight", "self_attn.q_proj.weight", "self_attn.k_proj.weight",
                                       "self_attn.v_proj.weight", "self_attn.o_proj.weight", "post_attention_layernorm.weight",
                                       "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight",
                                       "self_attn.q_proj.bias", "self_attn.k_proj.bias", "self_attn.v_proj.bias"};
    static const char *const gg[12] = {"attn_norm.weight", "attn_q.weight", "attn_k.weight", "attn_v.weight",
                                       "attn_output.weight", "ffn_norm.weight", "ffn_gate.weight", "ffn_up.weight",
                                       "ffn_down.weight", "attn_q.bias", "attn_k.bias", "attn_v.bias"};
    const char *rest;
    char *end;
    int64_t i;
    int r;
    size_t n = strlen(name);
    if (!strcmp(name, gguf ? "token_embd.weight" : "model.embed_tokens.weight") ||
        !strcmp(name, gguf ? "output_norm.weight" : "model.norm.weight"))
        return 1;
    if (!strcmp(name, gguf ? "output.weight" : "lm_head.weight")) return 1; /* untied: read; tied: a copy, left */
    if (n > 19 && !strcmp(name + n - 19, "rotary_emb.inv_freq")) return 1;
    if (strncmp(name, gguf ? "blk." : "model.layers.", gguf ? 4 : 13)) return 0;
    i = strtoll(name + (gguf ? 4 : 13), &end, 10);
    if (end == name + (gguf ? 4 : 13) || *end != '.' || i < 0 || i >= L) return 0;
    rest = end + 1;
    for (r = 0; r < (bias ? 12 : 9); r++)
        if (!strcmp(rest, gguf ? gg[r] : hf[r])) return 1;
    (void)tied;
    return 0;
}

nmz_status nmz__import_llama(nmz_net **out, const nmz__import_src *src, nmz_line_fn print, void *user) {
    const nmz__weights *w = src->w;
    double v;
    int L = 0, H = 0, K = 0, V = 0, i, pass, tied, bias = 0;
    int64_t D = 0, F = 0, P = 0, hd = 0, shape[1] = {NMZ_ANY_LENGTH};
    double eps = 1e-6, theta = 10000.0;
    char *act_cfg = NULL;
    const char *act = "silu";
    int bad = 0, gelu;
    names nm;
    nmz_net *net = NULL;
    nmz_bpe *bpe = NULL;
    nmz_status s;
    if (!out || !src || !w) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    *out = NULL;
    nm.gguf = src->gguf;
    /* the settings */
    int_setting(src, "num_hidden_layers", "block_count", 1, &L, &bad);
    size_setting(src, "hidden_size", "embedding_length", 1, &D, &bad);
    int_setting(src, "num_attention_heads", "attention.head_count", 1, &H, &bad);
    K = H;
    int_setting(src, "num_key_value_heads", "attention.head_count_kv", 1, &K, &bad);
    size_setting(src, "intermediate_size", "feed_forward_length", 1, &F, &bad);
    size_setting(src, "max_position_embeddings", "context_length", 0, &P, &bad);
    if (setting(src, "rms_norm_eps", "attention.layer_norm_rms_epsilon", &v) > 0) eps = v;
    if (setting(src, "rope_theta", "rope.freq_base", &v) > 0) theta = v;
    size_setting(src, "head_dim", "rope.dimension_count", 1, &hd, &bad);
    if (src->gguf) {
        char *const *tok;
        int64_t nt = nmz__weights_meta_strs(w, "tokenizer.ggml.tokens", &tok);
        char *k;
        const char *sc;
        int r;
        V = nt > 0 && nt <= INT_MAX ? (int)nt : 0;
        int_setting(src, "vocab_size", "vocab_size", 1, &V, &bad);
        if (!(k = gguf_key(src, "rope.scaling.type"))) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        sc = nmz__weights_meta_str(w, k);
        free(k);
        if (sc != NULL && strcmp(sc, "none"))
            return nmz__fail(NMZ_ERR_UNSUPPORTED, "rope scaling '%s': NeuroMZ's rotary positions are not scaled", sc);
        tied = nmz__weights_find(w, "output.weight") < 0;
        bias = nmz__weights_find(w, "blk.0.attn_q.bias") >= 0;
        if (!(k = gguf_key(src, "attention.sliding_window"))) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        r = nmz__weights_meta_num(w, k, &v);
        free(k);
        if (r && v > 0 && (P <= 0 || v < (double)P))
            return nmz__fail(NMZ_ERR_UNSUPPORTED, "an attention window of %g positions: NeuroMZ's attention sees every earlier "
                                                  "position", v);
    } else {
        const char *rs = cfg_value(src->cfg, "rope_scaling");
        if (cfg_num(src->cfg, "vocab_size", &v) && !nmz__json_int(v, 1, &V)) bad = 1;
        if (rs && *rs != 'n')
            return nmz__fail(NMZ_ERR_UNSUPPORTED, "%s/config.json: rope_scaling is set; NeuroMZ's rotary positions are not scaled",
                             src->dir);
        if (nmz__json_string(src->cfg, "hidden_act", &act_cfg) < 0) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        if (act_cfg) act = act_cfg;
        tied = cfg_bool(src->cfg, "tie_word_embeddings");
        if (tied < 0) tied = nmz__weights_find(w, "lm_head.weight") < 0; /* not said: tied when there is no lm_head */
        bias = nmz__weights_find(w, "model.layers.0.self_attn.q_proj.bias") >= 0; /* the weights say it */
        if (cfg_num(src->cfg, "sliding_window", &v) && v > 0 && (P <= 0 || v < (double)P) && cfg_bool(src->cfg, "use_sliding_window") != 0) {
            free(act_cfg);
            return nmz__fail(NMZ_ERR_UNSUPPORTED, "%s/config.json: an attention window of %g positions (sliding_window): "
                                                  "NeuroMZ's attention sees every earlier position", src->dir, v);
        }
        if (cfg_bool(src->cfg, "mlp_bias") == 1) {
            free(act_cfg);
            return nmz__fail(NMZ_ERR_UNSUPPORTED, "%s/config.json: mlp_bias: NeuroMZ's gated feed-forward has no biases", src->dir);
        }
    }
    if (!hd && H > 0) hd = D / H;
    /* the weights hold 9 tensors a layer and 2 more (no fixed count of layers: a count past the tensors is no
     * configuration) */
    if (bad || L < 1 || D < 1 || H < 1 || K < 1 || H % K || hd < 2 || hd % 2 || F < 1 || V < 257 || V > NMZ_MAX_VOCAB ||
        P < 0 || !(eps > 0 && eps < 1) || !(theta > 1) || (int64_t)L > ((int64_t)nmz__weights_count(w) - 2) / 9) {
        free(act_cfg);
        return nmz__fail(NMZ_ERR_FORMAT, "not a configuration NeuroMZ can build (layers %d, width %" PRId64 ", heads %d, key/value heads %d, "
                                         "head size %" PRId64 ", feed-forward %" PRId64 ", vocabulary %d; the weights have %d tensors)", L, D, H, K,
                         hd, F, V, nmz__weights_count(w));
    }
    if (strcmp(act, "silu") && strcmp(act, "swish") && strcmp(act, "gelu_pytorch_tanh") && strcmp(act, "gelu_new")) {
        nmz_status st = nmz__fail(NMZ_ERR_UNSUPPORTED, "hidden_act '%s' (silu and gelu_pytorch_tanh are known)", act);
        free(act_cfg);
        return st;
    }
    gelu = act[0] == 'g';
    free(act_cfg);
    act = gelu ? "gelu" : "silu";
    tell(print, user, "configuration: %d layers, %d heads (%d key/value) x %" PRId64 ", width %" PRId64 ", feed-forward %" PRId64
                      ", context %" PRId64 ", "
                      "vocabulary %d, rope theta %g, %s output",
         L, H, K, hd, D, F, P, V, theta, tied ? "tied" : "separate");
    /* the net: measured first (its layers shaped, nothing allocated), then built when it fits */
    for (pass = 0; pass < 2; pass++) {
        if (!pass) nmz__measure_begin();
        if ((s = nmz_net_create(&net, 1, shape, 1)) != NMZ_OK) goto done;
        if ((s = nmz_net_add(net, nmz_layer_embedding(V, D, NMZ_INIT_AUTO))) != NMZ_OK) goto done;
        for (i = 0; i < L; i++) {
            nmz_layer *a[2], *f[2];
            a[0] = nmz_layer_rmsnorm(eps);
            a[1] = nmz_layer_rope_attention(H, K, hd, theta, P, bias);
            f[0] = nmz_layer_rmsnorm(eps);
            f[1] = nmz_layer_glu_ffn(F, gelu);
            if (!a[0] || !a[1] || !f[0] || !f[1]) {
                nmz_layer_free(a[0]);
                nmz_layer_free(a[1]);
                nmz_layer_free(f[0]);
                nmz_layer_free(f[1]);
                s = NMZ_ERR_NOMEM;
                goto done;
            }
            if ((s = nmz_net_add(net, nmz_layer_residual(2, a))) != NMZ_OK || (s = nmz_net_add(net, nmz_layer_residual(2, f))) != NMZ_OK)
                goto done;
        }
        if ((s = nmz_net_add(net, nmz_layer_rmsnorm(eps))) != NMZ_OK ||
            (s = nmz_net_add(net, tied ? nmz_layer_tied_output_nobias(V) : nmz_layer_dense(V, NMZ_INIT_AUTO))) != NMZ_OK ||
            (s = nmz_net_add(net, nmz_layer_activation(NMZ_ACT_SOFTMAX, 0))) != NMZ_OK)
            goto done;
        if (!pass) {
            size_t need;
            nmz__net_finish_build(net); /* (training's state shaped, not allocated) */
            need = nmz__measure_end();
            nmz_net_free(net);
            net = NULL;
            if ((s = nmz__host_memory_check(need, "the model (its weights)")) != NMZ_OK) goto done;
        }
    }
    if ((s = nmz_net_set_loss(net, NMZ_LOSS_CROSS_ENTROPY)) != NMZ_OK || (s = nmz_net_build(net)) != NMZ_OK) goto done;
    tell(print, user, "built: %" PRId64 " parameters", nmz_net_param_count(net));
    /* the weights */
    if ((s = fill(w, tname(&nm, "model.embed_tokens.weight", "token_embd.weight", -1), nmz_layer_param_value(nmz_net_layer(net, 0), 0), 0,
                  0)) != NMZ_OK)
        goto done;
    for (i = 0; i < L; i++) {
        nmz_layer *ra = nmz_net_layer(net, 1 + 2 * i), *rf = nmz_net_layer(net, 2 + 2 * i);
        nmz_layer *ln1 = nmz_layer_residual_part(ra, 0), *at = nmz_layer_residual_part(ra, 1);
        nmz_layer *ln2 = nmz_layer_residual_part(rf, 0), *ff = nmz_layer_residual_part(rf, 1);
        const int qh = nm.gguf ? H : 0, kh = nm.gguf ? K : 0;
        if ((s = fill(w, tname(&nm, "input_layernorm.weight", "attn_norm.weight", i), nmz_layer_param_value(ln1, 0), 0, 0)) != NMZ_OK ||
            (s = fill(w, tname(&nm, "self_attn.q_proj.weight", "attn_q.weight", i), nmz_layer_param_value(at, 0), 1, qh)) != NMZ_OK ||
            (s = fill(w, tname(&nm, "self_attn.k_proj.weight", "attn_k.weight", i), nmz_layer_param_value(at, 1), 1, kh)) != NMZ_OK ||
            (s = fill(w, tname(&nm, "self_attn.v_proj.weight", "attn_v.weight", i), nmz_layer_param_value(at, 2), 1, 0)) != NMZ_OK ||
            (s = fill(w, tname(&nm, "self_attn.o_proj.weight", "attn_output.weight", i), nmz_layer_param_value(at, 3), 1, 0)) != NMZ_OK ||
            (s = fill(w, tname(&nm, "post_attention_layernorm.weight", "ffn_norm.weight", i), nmz_layer_param_value(ln2, 0), 0, 0)) !=
                NMZ_OK ||
            (s = fill(w, tname(&nm, "mlp.gate_proj.weight", "ffn_gate.weight", i), nmz_layer_param_value(ff, 0), 1, 0)) != NMZ_OK ||
            (s = fill(w, tname(&nm, "mlp.up_proj.weight", "ffn_up.weight", i), nmz_layer_param_value(ff, 1), 1, 0)) != NMZ_OK ||
            (s = fill(w, tname(&nm, "mlp.down_proj.weight", "ffn_down.weight", i), nmz_layer_param_value(ff, 2), 1, 0)) != NMZ_OK)
            goto done;
        if (bias && ((s = fill(w, tname(&nm, "self_attn.q_proj.bias", "attn_q.bias", i), nmz_layer_param_value(at, 4), 0, 0)) != NMZ_OK ||
                     (s = fill(w, tname(&nm, "self_attn.k_proj.bias", "attn_k.bias", i), nmz_layer_param_value(at, 5), 0, 0)) != NMZ_OK ||
                     (s = fill(w, tname(&nm, "self_attn.v_proj.bias", "attn_v.bias", i), nmz_layer_param_value(at, 6), 0, 0)) != NMZ_OK))
            goto done;
        if (bias && nm.gguf) { /* the bias of q and k follows its rows: put back in Hugging Face's order too */
            int which;
            for (which = 0; which < 2; which++) {
                nmz_tensor *t = nmz_layer_param_value(at, 4 + which);
                const int heads = which ? K : H;
                const int64_t n = t->size, d = n / heads;
                float *b = nmz__hw(t), *c = malloc((size_t)n * sizeof *c);
                int64_t r;
                if (!c) {
                    s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
                    goto done;
                }
                for (r = 0; r < n; r++) {
                    const int64_t h = r / d, rest = r % d, tt = rest / (d / 2), j = rest % (d / 2);
                    c[r] = b[h * d + 2 * j + tt];
                }
                memcpy(b, c, (size_t)n * sizeof *c);
                free(c);
            }
        }
    }
    if ((s = fill(w, tname(&nm, "model.norm.weight", "output_norm.weight", -1), nmz_layer_param_value(nmz_net_layer(net, 1 + 2 * L), 0),
                  0, 0)) != NMZ_OK)
        goto done;
    if (!tied) {
        nmz_layer *o = nmz_net_layer(net, 2 + 2 * L);
        if ((s = fill(w, tname(&nm, "lm_head.weight", "output.weight", -1), nmz_layer_param_value(o, 0), 1, 0)) != NMZ_OK) goto done;
        nmz_tensor_zero(nmz_layer_param_value(o, 1));
    }
    if (strcmp(src->format, "ONNX")) { /* every tensor is one it uses (an ONNX graph's constants are initializers too) */
        int n = nmz__weights_count(w), t;
        for (t = 0; t < n; t++)
            if (!used(nmz__weights_name(w, t), L, nm.gguf, tied, bias)) {
                s = nmz__fail(NMZ_ERR_UNSUPPORTED, "the weights have a tensor this structure does not use: '%s' (NeuroMZ would "
                                                   "leave it out and compute something else)", nmz__weights_name(w, t));
                goto done;
            }
    }
    tell(print, user, "weights: %d tensors from %s", 2 + 9 * L + (tied ? 0 : 1) + (bias ? 3 * L : 0), src->weights);
    if ((s = tokenizer(src, V, &bpe, print, user)) != NMZ_OK || (s = nmz_net_set_tokenizer(net, bpe)) != NMZ_OK) goto done;
    { /* fine-tuning defaults, as for GPT-2 (gpt2.c); every one can be changed with set or train options */
        nmz_train_opts *o = nmz_net_train_config(net);
        o->optimizer = NMZ_OPT_ADAMW;
        o->learning_rate = 5e-5f;
        o->weight_decay = 0.01f;
        o->beta1 = 0.9f;
        o->beta2 = 0.999f;
        o->epsilon = 1e-8f;
        o->batch_size = 4;
        o->max_epochs = 1;
        o->seq_len = P > 0 && P < 256 ? P : 256;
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
