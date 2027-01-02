/* explore.c — the network explorer (round 6c): a net seen as stages, the groups of neurons a view draws as
 * columns (neuromz.h, NMZ_HAVE_EXPLORE, says what a stage, its links and its Input, Z and A are).
 *
 * The stages are made once per net (and again when its layers change) by walking its layers, a composite layer's
 * parts too (a Transformer block, res(...), a join's branches), and kept with the net. Each stage knows where its
 * weights are (a parameter tensor and the strides of its unit, source unit and kernel number in it) and which trace
 * event of a pass gives its values (the layer's index, the event's type and the path the composite layers' relays
 * write into its detail: "attn", "f1", "b0.2"...).
 *
 * Weights: a slice read from the tensor (a loaded net) or from the model file at the values' offsets (the file
 * reader: nothing but the slice's bytes is read).
 * Values: one traced forward pass in evaluation mode whose callback takes, from each event, only the asked units at
 * the asked position (what a layer computes inside, a block's parts, a recurrent layer's pre-activations, comes from
 * the items the layer emits and, where it emits no such item, from its input and weights for the asked units). */
#include "internal.h"

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ------------------------------------------------------------------------------------------------ the stages */

enum { /* what gives a stage's values */
    K_GENERIC,    /* a layer this file does not know: its output (the "y" item when it has one) */
    K_DENSE,      /* dense, conv2d, tied output: Z = "z", Input = Z − b, A = Z or the folded activation's "a" */
    K_ACT,        /* a standalone activation: Input = Z = "z", A = "a" */
    K_COPY,       /* Input = Z = A = "y" (pooling, flatten, last_step, time_mean, patches, unpatch, join) */
    K_COPY_XY,    /* Input = "x", Z = A = "y" (dropout, posenc) */
    K_NORM,       /* layernorm, batchnorm: Input = "x_hat", Z = A = "y" */
    K_RMS,        /* rmsnorm: Input = x / rms(x), Z = A = "y" */
    K_EMBED,      /* Input = Z = A = "e" */
    K_QKV,        /* attention q | k | v (part): Z = the item, Input = Z − b */
    K_CONTEXT,    /* attention's context: Input = Z = A = "context" */
    K_ATTN_OUT,   /* attention's output: Z = "y", Input = Z − b_o */
    K_ROPE_QKV,   /* rope attention q | k | v: Input = x·W (before the rotation), Z = the item */
    K_ROPE_OUT,   /* Input = Z = A = "y" */
    K_FFN_HIDDEN, /* Z = "z", A = "a", Input = Z − b1 */
    K_FFN_OUT,    /* Z = "y", Input = Z − b2 */
    K_GLU_GATE,   /* Input = Z = "gate", A = act(Z) */
    K_GLU_ITEM,   /* Input = Z = A = the item (up, a, y) */
    K_ADD,        /* Input = the branch's output item, Z = A = the sum item */
    K_RNN,        /* Input = x_t·W_xh, Z = Input + h_{t−1}·W_hh + b, A = h_t */
    K_GATES,      /* lstm | gru gates: Input = x_t·W_x, Z = Input + the recurrent part + b, A = the gate */
    K_REC,        /* the recurrent weights' stage: Input = Z = A = their part of the step */
    K_LSTM_OUT,   /* Input = c_{t−1}, Z = c_t, A = h_t */
    K_GRU_OUT     /* Input = h_{t−1}, Z = A = h_t */
};

typedef struct xstage {
    nmz_stage pub;
    char *name;
    int kind;
    const nmz_layer *l; /* the layer (a part of a composite) whose event gives the values */
    const char *ev_type; /* that event's type */
    char *path;          /* its detail's prefix ("" at the net's level) */
    int exact;           /* the detail must be the path itself (a composite's own event) */
    const char *item, *item2; /* the items read (kind-dependent) */
    int part;            /* q | k | v; a gated layer: lstm 1, gru 2 */
    /* weights: (j, i, k) at W[woff + j·sj + i·si + k·sk]; ONE_TO_ONE: W[woff + j·sj] */
    const nmz_tensor *W;
    int64_t woff, sj, si, sk;
    const nmz_tensor *B; /* its bias, B[boff + j] (NULL: none) */
    int64_t boff;
    /* a dense | conv | tied output followed by an activation: that layer's event gives A */
    const char *fold_path; /* (the activation layer's path; NULL: no fold) */
    const nmz_layer *fold;
    int fold_layer;        /* its net layer */
} xstage;

struct nmz__stages {
    int n, cap;
    xstage *s;
    /* what they were made from: the layers and their parameters' sizes (made again when either changes) */
    int n_layers;
    const nmz_layer **layers;
    int64_t params;
    int blocks; /* (while made: the blocks met at the net's level) */
};

static void xstage_free(xstage *x) {
    free(x->name);
    free(x->path);
    free((char *)x->fold_path);
}

void nmz__stages_free(struct nmz__stages *t) {
    int i;
    if (!t) return;
    for (i = 0; i < t->n; i++) xstage_free(&t->s[i]);
    free(t->s);
    free((void *)t->layers);
    free(t);
}

/* a per-sample shape's units: a map's channels [C, H, W], else its last dimension */
static int64_t feat(int rank, const int64_t *shape) {
    if (rank <= 0) return 1;
    return rank == 3 ? shape[0] : shape[rank - 1];
}

static int64_t params_of(const nmz_net *net) {
    int64_t n = 0;
    int i, j;
    for (i = 0; i < net->n_layers; i++)
        for (j = 0; j < nmz_layer_param_count(net->layers[i]); j++) n += nmz__param(net->layers[i], j).value->size;
    return n;
}

static char *join_path(const char *path, const char *part) {
    return path[0] ? nmz__aprintf("%s.%s", path, part) : nmz__strdup(part);
}

/* a new stage (zeroed but for what is given), or NULL without memory */
static xstage *add(struct nmz__stages *t, const char *prefix, const char *what, const nmz_layer *l, const char *type,
                   const char *path, int kind, int top, int source) {
    xstage *x;
    if (t->n == t->cap) {
        int nc = t->cap ? 2 * t->cap : 32;
        xstage *q = realloc(t->s, (size_t)nc * sizeof *q);
        if (!q) return NULL;
        t->s = q;
        t->cap = nc;
    }
    x = &t->s[t->n];
    memset(x, 0, sizeof *x);
    x->name = nmz__aprintf("%s \xC2\xB7 %s", prefix, what);
    x->path = nmz__strdup(path);
    if (!x->name || !x->path) {
        xstage_free(x);
        return NULL;
    }
    t->n++;
    x->kind = kind;
    x->l = l;
    x->ev_type = type;
    x->pub.name = x->name;
    x->pub.layer = top;
    x->pub.source = source;
    x->pub.units = feat(l->out_rank, l->out_shape);
    x->pub.inputs = feat(l->in_rank, l->in_shape);
    x->pub.links = NMZ_LINKS_NONE;
    x->pub.kernel = 0;
    x->pub.has_values = 1;
    x->pub.activation = -1;
    x->item = "y";
    return x;
}

/* its weights: DENSE of (sj, si) in W from woff, bias B from boff */
static void dense_w(xstage *x, const nmz_tensor *W, int64_t woff, int64_t sj, int64_t si, const nmz_tensor *B,
                    int64_t boff) {
    x->pub.links = NMZ_LINKS_DENSE;
    x->pub.kernel = 1;
    x->W = W;
    x->woff = woff;
    x->sj = sj;
    x->si = si;
    x->B = B;
    x->boff = boff;
    x->pub.has_bias = B != NULL;
}

static void one_w(xstage *x, const nmz_tensor *g, const nmz_tensor *b) {
    x->pub.links = NMZ_LINKS_ONE_TO_ONE;
    x->pub.kernel = 1;
    x->W = g;
    x->sj = 1;
    x->B = b;
    x->pub.has_bias = b != NULL;
}

static void set_act(xstage *x, int act) {
    x->pub.activation = act;
    x->pub.act_name = act >= 0 ? nmz_act_name((nmz_act)act) : NULL;
}

static const nmz_tensor *pv(const nmz_layer *l, int i) { return nmz__param(l, i).value; }

static int is_weighted_fold(const nmz_layer *l) {
    return l->ops == &nmz__dense_ops || l->ops == &nmz__conv2d_ops || l->ops == &nmz__tied_output_ops;
}

static nmz_status oom(void) { return nmz__fail(NMZ_ERR_NOMEM, "out of memory for the network's stages"); }

static nmz_status chain(struct nmz__stages *t, nmz_layer *const *ls, int n, int top, const char *path, const char *name,
                        int src, int *out, int join);

/* the stages of one layer l at `path` (its event's detail prefix) named `prefix` (a part: its composite's name and
 * its place) and `word` (NULL: its kind's), reading stage src; `next` the layer after it in its chain (an
 * activation to fold, or NULL); *out the stage its output is; *used 2 when it folded next */
static nmz_status layer_stages(struct nmz__stages *t, const nmz_layer *l, const nmz_layer *next, int top,
                               const char *path, const char *prefix, const char *word, int src, int *out, int *used) {
    const nmz_layer_ops *ops = l->ops;
    xstage *x;
    char *p = NULL;
    int i;
    *used = 1;
    if (is_weighted_fold(l)) {
        const int fold = next && next->ops == &nmz__activation_ops;
        const char *kw = word ? word : ops == &nmz__dense_ops ? "dense" : ops == &nmz__conv2d_ops ? "conv2d" : "tied output";
        char *what = fold ? nmz__aprintf("%s + %s", kw, nmz_act_name(nmz__activation_layer_act(next)))
                          : nmz__strdup(kw);
        if (!what) return oom();
        x = add(t, prefix, what, l, ops->type, path, K_DENSE, top, src);
        free(what);
        if (!x) return oom();
        x->item = "z";
        if (ops == &nmz__dense_ops) {
            const nmz_tensor *W = pv(l, 0);
            dense_w(x, W, 0, 1, W->shape[1], pv(l, 1), 0);
        } else if (ops == &nmz__conv2d_ops) { /* W [F, C, KH, KW] */
            const nmz_tensor *W = pv(l, 0);
            const int64_t kk = W->shape[2] * W->shape[3];
            dense_w(x, W, 0, W->shape[1] * kk, kk, pv(l, 1), 0);
            x->pub.links = NMZ_LINKS_KERNEL;
            x->pub.kernel = kk;
            x->sk = 1;
        } else { /* z = x·Eᵀ + b, E [V, D] */
            const nmz_tensor *E = nmz__tied_table(l);
            if (!E) return nmz__fail(NMZ_ERR_STATE, "the tied output is not bound to its embedding (build the net first)");
            dense_w(x, E, 0, E->shape[1], 1, nmz_layer_param_count(l) > 0 ? pv(l, 0) : NULL, 0);
        }
        if (fold) {
            x->fold = next;
            set_act(x, (int)nmz__activation_layer_act(next));
            *used = 2;
        }
        *out = t->n - 1;
        return NMZ_OK;
    }
    if (ops == &nmz__activation_ops) {
        if (!(x = add(t, prefix, word ? word : nmz_act_name(nmz__activation_layer_act(l)), l, ops->type, path, K_ACT, top, src)))
            return oom();
        set_act(x, (int)nmz__activation_layer_act(l));
        x->item = "a";
        *out = t->n - 1;
        return NMZ_OK;
    }
    if (ops == &nmz__embedding_ops) { /* W [V, D]: line t→j is W[t][j] */
        const nmz_tensor *W = pv(l, 0);
        if (!(x = add(t, prefix, word ? word : "embedding", l, ops->type, path, K_EMBED, top, src))) return oom();
        dense_w(x, W, 0, 1, W->shape[1], NULL, 0);
        x->pub.links = NMZ_LINKS_TABLE;
        x->pub.inputs = W->shape[0];
        x->item = "e";
        *out = t->n - 1;
        return NMZ_OK;
    }
    if (ops == &nmz__layernorm_ops || ops == &nmz__batchnorm_ops || ops == &nmz__rmsnorm_ops) {
        const int rms = ops == &nmz__rmsnorm_ops;
        if (!(x = add(t, prefix, word ? word : ops->type, l, ops->type, path, rms ? K_RMS : K_NORM, top, src))) return oom();
        one_w(x, pv(l, 0), rms ? NULL : pv(l, 1));
        x->item2 = "x_hat";
        *out = t->n - 1;
        return NMZ_OK;
    }
    if (ops == &nmz__attention_ops || ops == &nmz__rope_attention_ops) {
        static const char *const part[3] = {"attention q", "attention k", "attention v"};
        static const char *const items[3] = {"q", "k", "v"};
        const int rope = ops == &nmz__rope_attention_ops;
        const int first = t->n;
        int m;
        for (m = 0; m < 3; m++) {
            if (!(x = add(t, prefix, part[m], l, ops->type, path, rope ? K_ROPE_QKV : K_QKV, top, src))) return oom();
            x->item = items[m];
            x->part = m;
            if (rope) { /* Wq [D, H·d], Wk, Wv [D, K·d]; biases bq, bk, bv when it has them */
                const nmz_tensor *W = pv(l, m);
                dense_w(x, W, 0, 1, W->shape[1], nmz_layer_param_count(l) > 4 ? pv(l, 4 + m) : NULL, 0);
                x->pub.units = W->shape[1];
            } else { /* W_qkv [D, 3E], b_qkv [3E] */
                const nmz_tensor *W = pv(l, 0);
                const int64_t E = W->shape[1] / 3;
                dense_w(x, W, m * E, 1, W->shape[1], pv(l, 1), m * E);
                x->pub.units = E;
            }
        }
        if (!(x = add(t, prefix, "attention context", l, ops->type, path, K_CONTEXT, top, first + 2))) return oom();
        x->item = "context";
        x->pub.units = t->s[first].pub.units; /* H·d */
        x->pub.inputs = t->s[first + 2].pub.units;
        if (!(x = add(t, prefix, "attention output", l, ops->type, path, rope ? K_ROPE_OUT : K_ATTN_OUT, top, first + 3)))
            return oom();
        {
            const nmz_tensor *Wo = pv(l, rope ? 3 : 2);
            dense_w(x, Wo, 0, 1, Wo->shape[1], rope ? NULL : pv(l, 3), 0);
            x->pub.inputs = Wo->shape[0];
        }
        *out = t->n - 1;
        return NMZ_OK;
    }
    if (ops == &nmz__ffn_ops) {
        const nmz_tensor *W1 = pv(l, 0), *W2 = pv(l, 2);
        if (!(x = add(t, prefix, "ffn hidden", l, ops->type, path, K_FFN_HIDDEN, top, src))) return oom();
        dense_w(x, W1, 0, 1, W1->shape[1], pv(l, 1), 0);
        x->pub.units = W1->shape[1];
        x->item = "z";
        set_act(x, (int)nmz__ffn_act(l));
        if (!(x = add(t, prefix, "ffn output", l, ops->type, path, K_FFN_OUT, top, t->n - 1))) return oom();
        dense_w(x, W2, 0, 1, W2->shape[1], pv(l, 3), 0);
        x->pub.inputs = W2->shape[0];
        *out = t->n - 1;
        return NMZ_OK;
    }
    if (ops == &nmz__glu_ffn_ops) { /* W_gate, W_up [D, F], W_down [F, D], no biases */
        const nmz_tensor *Wg = pv(l, 0), *Wu = pv(l, 1), *Wd = pv(l, 2);
        const int act = nmz__glu_act(l);
        if (!(x = add(t, prefix, "ffn gate", l, ops->type, path, K_GLU_GATE, top, src))) return oom();
        dense_w(x, Wg, 0, 1, Wg->shape[1], NULL, 0);
        x->pub.units = Wg->shape[1];
        x->item = "gate";
        if (act == NMZ_ACT_GELU_TANH) set_act(x, act);
        else x->pub.act_name = "silu"; /* (NMZ_ACT_SIGMOID stands for silu there: none of nmz_act) */
        if (!(x = add(t, prefix, "ffn up", l, ops->type, path, K_GLU_ITEM, top, src))) return oom();
        dense_w(x, Wu, 0, 1, Wu->shape[1], NULL, 0);
        x->pub.units = Wu->shape[1];
        x->item = "up";
        if (!(x = add(t, prefix, "ffn hidden", l, ops->type, path, K_GLU_ITEM, top, t->n - 1))) return oom();
        x->pub.units = x->pub.inputs = Wu->shape[1];
        x->item = "a";
        if (!(x = add(t, prefix, "ffn output", l, ops->type, path, K_GLU_ITEM, top, t->n - 1))) return oom();
        dense_w(x, Wd, 0, 1, Wd->shape[1], NULL, 0);
        x->pub.inputs = Wd->shape[0];
        *out = t->n - 1;
        return NMZ_OK;
    }
    if (ops == &nmz__rnn_ops || ops == &nmz__lstm_ops || ops == &nmz__gru_ops) {
        /* W_x [D, G], W_h [H, G], b [G] (rnn: G = H): the input's stage, the output, the recurrent weights */
        const nmz_tensor *Wx = pv(l, 0), *Wh = pv(l, 1), *b = pv(l, 2);
        const int rnn = ops == &nmz__rnn_ops, lstm = ops == &nmz__lstm_ops;
        const int64_t G = Wx->shape[1];
        int in_stage, out_stage;
        char *w1 = nmz__aprintf("%s%s", ops->type, rnn ? "" : " gates"), *w2 = nmz__aprintf("%s recurrent", ops->type);
        if (!w1 || !w2) {
            free(w1);
            free(w2);
            return oom();
        }
        x = add(t, prefix, w1, l, ops->type, path, rnn ? K_RNN : K_GATES, top, src);
        free(w1);
        if (!x) {
            free(w2);
            return oom();
        }
        dense_w(x, Wx, 0, 1, G, b, 0);
        x->pub.units = G;
        x->part = rnn ? 0 : lstm ? 1 : 2;
        x->item = "h";
        if (rnn) set_act(x, NMZ_ACT_TANH);
        else x->pub.act_name = "gates";
        in_stage = out_stage = t->n - 1;
        if (!rnn) {
            if (!(x = add(t, prefix, ops->type, l, ops->type, path, lstm ? K_LSTM_OUT : K_GRU_OUT, top, in_stage))) {
                free(w2);
                return oom();
            }
            x->pub.inputs = G;
            x->item = "h";
            out_stage = t->n - 1;
        }
        x = add(t, prefix, w2, l, ops->type, path, K_REC, top, out_stage);
        free(w2);
        if (!x) return oom();
        dense_w(x, Wh, 0, 1, G, NULL, 0);
        x->pub.units = G;
        x->pub.inputs = Wh->shape[0];
        x->part = rnn ? 0 : lstm ? 1 : 2;
        x->item = "h";
        *out = out_stage;
        return NMZ_OK;
    }
    if (ops == &nmz__block_ops) { /* h = x + attention(ln1(x)); y = h + ffn(ln2(h)) */
        static const char *const role[4] = {"ln1", "attn", "ln2", "ffn"};
        int cur = src, u, k;
        nmz_status s;
        for (k = 0; k < 4; k++) {
            const nmz_layer *sub = nmz__block_sub(l, k);
            if (!(p = join_path(path, role[k]))) return oom();
            if (k == 2) { /* the first add, before ln2 */
                if (!(x = add(t, prefix, "attention + input", l, "block", path, K_ADD, top, cur))) {
                    free(p);
                    return oom();
                }
                x->exact = 1;
                x->item = "attn_out";
                x->item2 = "h";
                cur = t->n - 1;
            }
            s = layer_stages(t, sub, NULL, top, p, prefix, k == 0 || k == 2 ? role[k] : NULL, cur, &cur, &u);
            free(p);
            if (s != NMZ_OK) return s;
        }
        if (!(x = add(t, prefix, "output", l, "block", path, K_ADD, top, cur))) return oom();
        x->exact = 1;
        x->item = "ffn_out";
        x->item2 = "y";
        *out = t->n - 1;
        return NMZ_OK;
    }
    if (ops == &nmz__residual_ops) {
        const int n = nmz_layer_residual_count(l);
        nmz_layer **parts = malloc((size_t)(n > 0 ? n : 1) * sizeof *parts);
        int cur = src;
        nmz_status s;
        if (!parts) return oom();
        for (i = 0; i < n; i++) parts[i] = nmz_layer_residual_part(l, i);
        s = chain(t, parts, n, top, path, prefix, src, &cur, 0);
        free(parts);
        if (s != NMZ_OK) return s;
        if (!(x = add(t, prefix, "residual add", l, ops->type, path, K_ADD, top, cur))) return oom();
        x->exact = 1;
        x->item = "f(x)";
        x->item2 = "y";
        *out = t->n - 1;
        return NMZ_OK;
    }
    if (ops == &nmz__join_ops) {
        const int nb = nmz_layer_join_count(l);
        int b, cur = -1;
        for (b = 0; b < nb; b++) {
            const nmz_join_branch *br = nmz_layer_join_branch(l, b);
            char *bp = nmz__aprintf("%s%sb%d", path, path[0] ? "." : "", b), *bn = nmz__aprintf("%s \xC2\xB7 branch %d", prefix, b + 1);
            nmz_status s = bp && bn ? chain(t, br->layers, br->n_layers, top, bp, bn, -1, &cur, 1) : oom();
            free(bp);
            free(bn);
            if (s != NMZ_OK) return s;
        }
        if (!(x = add(t, prefix, "join", l, ops->type, path, K_COPY, top, cur))) return oom();
        x->exact = 1;
        x->pub.inputs = x->pub.units; /* (its input is the net's: the branches' outputs side by side are its units) */
        *out = t->n - 1;
        return NMZ_OK;
    }
    /* the layers without weights, and any other */
    {
        int kind = K_COPY;
        const char *what = word ? word : ops->type;
        if (ops == &nmz__dropout_ops || ops == &nmz__posenc_ops) kind = K_COPY_XY;
        else if (ops == &nmz__last_step_ops) what = "last step";
        else if (ops == &nmz__time_mean_ops) what = "time mean";
        else if (ops == &nmz__maxpool2d_ops) what = "max pool";
        else if (ops == &nmz__pool2d_ops) what = "pool";
        else if (ops != &nmz__flatten_ops && ops != &nmz__patches_ops && ops != &nmz__unpatch_ops) kind = K_GENERIC;
        if (!(x = add(t, prefix, what, l, ops->type, path, kind, top, src))) return oom();
        if (kind == K_GENERIC) x->pub.has_values = 0; /* (a layer of a program's own: what its events hold is its own) */
        /* its weights are none the explorer knows: it shows none (a program's own layer may have some) */
        *out = t->n - 1;
        return NMZ_OK;
    }
}

/* a chain of layers (a residual's parts: part k at "<path>.f<k>"; a join's branch at path "<...>b<i>": part k at
 * "<path>.<k>"), as the composite layers' relays write their parts' details */
static nmz_status chain(struct nmz__stages *t, nmz_layer *const *ls, int n, int top, const char *path, const char *name,
                        int src, int *out, int join) {
    int k = 0, cur = src;
    while (k < n) {
        char *p = join ? nmz__aprintf("%s.%d", path, k) : nmz__aprintf("%s%sf%d", path, path[0] ? "." : "", k);
        char *nm = nmz__aprintf("%s \xC2\xB7 part %d", name, k + 1);
        int used = 1;
        nmz_status s = p && nm ? layer_stages(t, ls[k], k + 1 < n ? ls[k + 1] : NULL, top, p, nm, NULL, cur, &cur, &used)
                               : oom();
        if (s == NMZ_OK && used == 2) { /* the folded activation's path: its own place in the chain */
            char *fp = join ? nmz__aprintf("%s.%d", path, k + 1) : nmz__aprintf("%s%sf%d", path, path[0] ? "." : "", k + 1);
            if (!fp) s = oom();
            else {
                t->s[cur].fold_path = fp;
                t->s[cur].fold_layer = top;
            }
        }
        free(p);
        free(nm);
        if (s != NMZ_OK) return s;
        k += used;
    }
    *out = cur;
    return NMZ_OK;
}

static nmz_status build_stages(const nmz_net *net, struct nmz__stages **out) {
    struct nmz__stages *t = calloc(1, sizeof *t);
    int i = 0, cur = -1, used = 1;
    nmz_status s = NMZ_OK;
    if (!t) return oom();
    t->n_layers = net->n_layers;
    t->params = params_of(net);
    if (net->n_layers && !(t->layers = malloc((size_t)net->n_layers * sizeof *t->layers))) {
        free(t);
        return oom();
    }
    for (i = 0; i < net->n_layers; i++) t->layers[i] = net->layers[i];
    for (i = 0; i < net->n_layers && s == NMZ_OK; i += used) {
        const nmz_layer *l = net->layers[i];
        char *prefix = l->ops == &nmz__block_ops ? nmz__aprintf("block %d", ++t->blocks) : nmz__aprintf("layer %d", i + 1);
        s = prefix ? layer_stages(t, l, i + 1 < net->n_layers ? net->layers[i + 1] : NULL, i, "", prefix, NULL, cur, &cur,
                                  &used)
                   : oom();
        if (s == NMZ_OK && used == 2) { /* (the next layer, at the net's level) */
            t->s[cur].fold_layer = i + 1;
            if (!(t->s[cur].fold_path = nmz__strdup(""))) s = oom();
        }
        free(prefix);
    }
    if (s != NMZ_OK) {
        nmz__stages_free(t);
        return s;
    }
    *out = t;
    return NMZ_OK;
}

static int stages_current(const nmz_net *net, const struct nmz__stages *t) {
    int i;
    if (!t || t->n_layers != net->n_layers) return 0;
    for (i = 0; i < net->n_layers; i++)
        if (t->layers[i] != net->layers[i]) return 0;
    return t->params == params_of(net);
}

/* the net's stages, made when first asked for or when its layers changed (NULL: no memory, or a net that cannot
 * be built; the message says so) */
static const struct nmz__stages *stages_of(const nmz_net *cnet) {
    nmz_net *net = (nmz_net *)cnet; /* (kept with it: the net's own cache) */
    const struct nmz__stages *t;
    if (!net || net->n_layers < 1) return NULL;
    if (!net->built && nmz_net_build(net) != NMZ_OK) return NULL;
    nmz__lock(); /* (a server's requests may ask one net at once) */
    if (!stages_current(net, net->stages)) {
        struct nmz__stages *nt = NULL;
        if (build_stages(net, &nt) == NMZ_OK) {
            nmz__stages_free(net->stages);
            net->stages = nt;
        } else {
            nmz__stages_free(net->stages);
            net->stages = NULL;
        }
    }
    t = net->stages;
    nmz__unlock();
    return t;
}

int nmz_net_stage_count(const nmz_net *net) {
    const struct nmz__stages *t = stages_of(net);
    return t ? t->n : 0;
}

static nmz_status no_stage(const nmz_net *net, int s) {
    const int n = nmz_net_stage_count(net);
    if (n == 0) return nmz__fail(NMZ_ERR_ARG, "the network has no stages to show");
    return nmz__fail(NMZ_ERR_ARG, "there is no stage %d: the network's stages are 0 to %d", s, n - 1);
}

nmz_status nmz_net_stage(const nmz_net *net, int s, nmz_stage *out) {
    const struct nmz__stages *t = stages_of(net);
    if (!out) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    if (!t || s < 0 || s >= t->n) return no_stage(net, s);
    *out = t->s[s].pub;
    return NMZ_OK;
}

int nmz_net_stage_find(const nmz_net *net, const char *name) {
    const struct nmz__stages *t = stages_of(net);
    int i;
    if (!t || !name) return -1;
    for (i = 0; i < t->n; i++)
        if (!strcmp(t->s[i].name, name)) return i;
    return -1;
}

/* --------------------------------------------------------------------------------------------- the weights */

/* where the values of a tensor come from: a loaded net's memory, or a model file at its offsets */
typedef struct wsrc {
    FILE *f;                   /* NULL: the tensors' own values */
    const nmz_net *net;        /* the file's structure */
    const int64_t *offs;       /* each parameter's offset, in the file's order */
} wsrc;

/* the file offset of tensor T's values (-1: not a parameter of the net) */
static int64_t offset_of(const wsrc *src, const nmz_tensor *T) {
    int64_t k = 0;
    int i, j;
    for (i = 0; i < src->net->n_layers; i++)
        for (j = 0; j < nmz_layer_param_count(src->net->layers[i]); j++, k++)
            if (nmz__param(src->net->layers[i], j).value == T) return src->offs[k];
    return -1;
}

/* n floats of T from element e, into out (a file: its bytes at their place, little-endian) */
static nmz_status read_run(const wsrc *src, const nmz_tensor *T, int64_t base, int64_t e, int64_t n, float *out) {
    if (n <= 0) return NMZ_OK;
    if (!src->f) {
        const float *d = nmz__hr((nmz_tensor *)T); /* (a device's newest values brought to the host) */
        if (!d) return nmz__op_failed();
        memcpy(out, d + e, (size_t)n * sizeof *out);
        return NMZ_OK;
    }
    {
        unsigned char *b = (unsigned char *)out; /* the bytes land in out, then turn into floats in place */
        int64_t k;
        if (nmz__fseek64(src->f, base + 4 * e, SEEK_SET) != 0 || fread(b, 4, (size_t)n, src->f) != (size_t)n)
            return nmz__fail(NMZ_ERR_IO, "the model file ended before the weights it says it holds (it changed since it was opened?)");
        for (k = 0; k < n; k++) {
            const unsigned char *q = b + 4 * k;
            const uint32_t u = (uint32_t)q[0] | (uint32_t)q[1] << 8 | (uint32_t)q[2] << 16 | (uint32_t)q[3] << 24;
            memcpy(&out[k], &u, 4);
        }
        return NMZ_OK;
    }
}

static nmz_status range_fail(const xstage *x, const char *what, int64_t from, int64_t count, int64_t n, const char *of) {
    if (from < 0 || count < 0) return nmz__fail(NMZ_ERR_ARG, "%s %" PRId64 " to %" PRId64 " is no range: a count and a first %s are 0 or more",
                                                 what, from, from + count, what);
    return nmz__fail(NMZ_ERR_ARG, "%s %" PRId64 " to %" PRId64 " is outside stage '%s', which has %" PRId64 " %s (0 to %" PRId64 ")",
                     what, from, from + count - 1, x->name, n, of, n - 1);
}

static int in_range(int64_t from, int64_t count, int64_t n) { return from >= 0 && count >= 0 && from <= n && count <= n - from; }

static nmz_status slice(const struct nmz__stages *t, const wsrc *src, int s, int64_t from, int64_t count,
                        int64_t in_from, int64_t in_count, float *w, float *bias) {
    const xstage *x;
    int64_t j, i, base = 0, bbase = 0;
    nmz_status st;
    if (s < 0 || s >= t->n) return no_stage(src->net, s);
    x = &t->s[s];
    if (!in_range(from, count, x->pub.units)) return range_fail(x, "unit", from, count, x->pub.units, "units");
    if (x->pub.links == NMZ_LINKS_ONE_TO_ONE) {
        if (in_from != from || in_count != count)
            return nmz__fail(NMZ_ERR_ARG, "stage '%s' links each unit to the same source unit alone: its source range "
                                          "is its units' (%" PRId64 " to %" PRId64 ")", x->name, from, from + count - 1);
    } else if (!in_range(in_from, in_count, x->pub.inputs)) {
        return range_fail(x, x->pub.links == NMZ_LINKS_TABLE ? "token" : "source unit", in_from, in_count, x->pub.inputs,
                          x->pub.links == NMZ_LINKS_TABLE ? "vocabulary entries" : "source units");
    }
    if (src->f && x->W && (base = offset_of(src, x->W)) < 0)
        return nmz__fail(NMZ_ERR_STATE, "stage '%s''s weights are not in the model file", x->name);
    if (src->f && x->B && (bbase = offset_of(src, x->B)) < 0)
        return nmz__fail(NMZ_ERR_STATE, "stage '%s''s biases are not in the model file", x->name);
    if (bias) {
        if (x->B) {
            if ((st = read_run(src, x->B, bbase, x->boff + from, count, bias)) != NMZ_OK) return st;
        } else {
            for (j = 0; j < count; j++) bias[j] = 0.0f;
        }
    }
    if (!w || !x->W || x->pub.links == NMZ_LINKS_NONE || count == 0) return NMZ_OK;
    if (x->pub.links == NMZ_LINKS_ONE_TO_ONE) return read_run(src, x->W, base, x->woff + from * x->sj, count, w);
    if (x->pub.kernel > 1) { /* a filter's kernels for the source channels, one run a filter: [C, KH, KW] */
        const int64_t K = x->pub.kernel;
        for (j = 0; j < count; j++)
            if ((st = read_run(src, x->W, base, x->woff + (from + j) * x->sj + in_from * x->si, in_count * K,
                               w + (size_t)(j * in_count * K))) != NMZ_OK)
                return st;
        return NMZ_OK;
    }
    if (x->si == 1) { /* a unit's weights side by side: one run a unit */
        for (j = 0; j < count; j++)
            if ((st = read_run(src, x->W, base, x->woff + (from + j) * x->sj + in_from, in_count, w + (size_t)(j * in_count))) !=
                NMZ_OK)
                return st;
        return NMZ_OK;
    }
    /* [inputs, units]: a source unit's weights to the units side by side, one run a source unit, turned */
    {
        float *run = count > 0 ? malloc((size_t)count * sizeof *run) : NULL;
        if (!run) return nmz__fail(NMZ_ERR_NOMEM, "out of memory for a row of %" PRId64 " weights", count);
        for (i = 0; i < in_count; i++) {
            if ((st = read_run(src, x->W, base, x->woff + (in_from + i) * x->si + from * x->sj, count, run)) != NMZ_OK) {
                free(run);
                return st;
            }
            for (j = 0; j < count; j++) w[(size_t)(j * in_count + i)] = run[j];
        }
        free(run);
        return NMZ_OK;
    }
}

nmz_status nmz_net_stage_weights(nmz_net *net, int s, int64_t from, int64_t count, int64_t in_from, int64_t in_count,
                                 float *w, float *bias) {
    const struct nmz__stages *t;
    wsrc src;
    if (!net) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    if (net->structure_only)
        return nmz__fail(NMZ_ERR_STATE, "this net is a model's structure without its parameters: read its weights "
                                        "from the model file (nmz_model_file_stage_weights)");
    if (!(t = stages_of(net))) return no_stage(net, s);
    memset(&src, 0, sizeof src);
    src.net = net;
    return slice(t, &src, s, from, count, in_from, in_count, w, bias);
}

/* ------------------------------------------------------------------------------------------ the file reader */

struct nmz_model_file {
    char *path;
    FILE *f;
    nmz_net *net;
    int64_t *offs, n_offs;
};

nmz_status nmz_model_file_open(const char *path, nmz_model_file **out) {
    nmz_model_file *m;
    nmz_status s;
    if (out) *out = NULL;
    if (!path || !out) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    if (!(m = calloc(1, sizeof *m)) || !(m->path = nmz__strdup(path))) {
        free(m);
        return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    }
    if ((s = nmz__load_offsets(path, &m->net, &m->offs, &m->n_offs)) != NMZ_OK) {
        nmz_model_file_close(m);
        return s;
    }
    if (!(m->f = nmz__fopen(path, "rb"))) {
        s = nmz__open_fail(path, errno);
        nmz_model_file_close(m);
        return s;
    }
    *out = m;
    return NMZ_OK;
}

nmz_net *nmz_model_file_net(const nmz_model_file *f) { return f ? f->net : NULL; }

nmz_status nmz_model_file_stage_weights(nmz_model_file *f, int s, int64_t from, int64_t count, int64_t in_from,
                                        int64_t in_count, float *w, float *bias) {
    const struct nmz__stages *t;
    wsrc src;
    if (!f) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    if (!(t = stages_of(f->net))) return no_stage(f->net, s);
    src.f = f->f;
    src.net = f->net;
    src.offs = f->offs;
    return slice(t, &src, s, from, count, in_from, in_count, w, bias);
}

void nmz_model_file_close(nmz_model_file *f) {
    if (!f) return;
    if (f->f) fclose(f->f);
    nmz_net_free(f->net);
    free(f->offs);
    free(f->path);
    free(f);
}

/* ---------------------------------------------------------------------------------------------- the values */

typedef struct vstate {
    const struct nmz__stages *t;
    nmz_stage_ask *asks;
    int n;
    int64_t pos;  /* the position in the pass (-1: each stage's last) */
    int text;     /* positions are the text's: a stage of the sequence has them all */
    unsigned char *got; /* per ask: 1 its Input and Z, 2 its A, 3 both */
    int64_t *at;        /* per ask: the position read (NULL: not asked) */
    nmz_status err;
    char *why;    /* the first failure's sentence */
} vstate;

static void vfail(vstate *v, nmz_status s, char *msg) {
    if (v->err == NMZ_OK) {
        v->err = msg ? s : NMZ_ERR_NOMEM;
        v->why = msg;
    } else {
        free(msg);
    }
}

static const nmz_tensor *item(const nmz_trace_event *ev, const char *name) { return nmz_trace_find(ev, name); }

/* positions and units of an item [1, ...]: a vector [1, F] has one, a sequence [1, T, F] T, a map [1, C, H, W] H·W */
static int64_t positions(const nmz_tensor *t) {
    if (t->rank == 3) return t->shape[1];
    if (t->rank == 4) return t->shape[2] * t->shape[3];
    return 1;
}

static int64_t units_of(const nmz_tensor *t) {
    if (t->rank == 4) return t->shape[1];
    return t->rank >= 2 ? t->shape[t->rank - 1] : t->size;
}

/* the host values of an item (NULL: it could not be read, the message set) */
static const float *hostv(const nmz_tensor *t) { return nmz__hr((nmz_tensor *)t); }

static float at(const nmz_tensor *t, const float *d, int64_t p, int64_t j) {
    if (t->rank == 4) return d[(size_t)(j * t->shape[2] * t->shape[3] + p)];
    if (t->rank == 3) return d[(size_t)(p * t->shape[2] + j)];
    return d[(size_t)j];
}

/* the ask's position in item t, or -1 (the failure recorded) */
static int64_t pos_in(vstate *v, const xstage *x, const nmz_tensor *t) {
    const int64_t P = positions(t);
    if (P == 1) return 0; /* a vector: its one position, whatever pos */
    if (v->pos < 0) return P - 1;
    if (v->pos >= P) {
        vfail(v, NMZ_ERR_ARG,
              nmz__aprintf("position %" PRId64 " is outside stage '%s', which has %" PRId64 " positions (0 to %" PRId64 ")",
                           v->pos, x->name, P, P - 1));
        return -1;
    }
    return v->pos;
}

/* the ask's units of item t at position p into out (NULL: skip) */
static int take(vstate *v, const xstage *x, const nmz_tensor *t, const nmz_stage_ask *a, int64_t p, int64_t col0, float *out) {
    const float *d;
    int64_t j;
    if (!out) return 1;
    if (!t || units_of(t) < col0 + a->from + a->count) {
        vfail(v, NMZ_ERR_STATE, nmz__aprintf("the pass gave stage '%s' no values of the shape it has", x->name));
        return 0;
    }
    if (!(d = hostv(t))) {
        vfail(v, nmz__last_status(), nmz__strdup(nmz_last_error()));
        return 0;
    }
    for (j = 0; j < a->count; j++) out[j] = at(t, d, p, col0 + a->from + j);
    return 1;
}

static int match(int layer, const char *path, int exact, const nmz_trace_event *ev, const nmz_layer_ops *type) {
    const char *d = ev->detail ? ev->detail : "";
    const size_t n = strlen(path);
    if (ev->layer != layer || strcmp(ev->layer_type, type->type) != 0) return 0;
    if (exact) return !strcmp(d, path);
    return n == 0 || !strcmp(d, path) || (!strncmp(d, path, n) && d[n] == '.');
}

/* Σ_i v[i]·W[(i)·si + j·sj + woff] over the i of a row of width n, in double */
static double dot_col(const float *v, int64_t n, const float *W, int64_t woff, int64_t si, int64_t jj) {
    double s = 0.0;
    int64_t i;
    for (i = 0; i < n; i++) s += (double)v[i] * (double)W[(size_t)(woff + i * si + jj)];
    return s;
}

/* a recurrent layer's step p: h_{t−1} (NULL: zeros) from its output h (and h0 when p = 0) */
static const float *prev_row(const float *hd, const nmz_tensor *h0, int64_t p, int64_t H) {
    if (p > 0) return hd + (size_t)((p - 1) * H);
    if (h0 && h0->size >= H) return hostv(h0);
    return NULL;
}

static void recurrent(vstate *v, const xstage *x, const nmz_trace_event *ev, const nmz_stage_ask *a, int64_t p) {
    const nmz_layer *l = x->l;
    const nmz_tensor *Wx = pv(l, 0), *Wh = pv(l, 1), *b = pv(l, 2), *X = item(ev, "x"), *Hh = item(ev, "h"),
                     *h0 = item(ev, "h0"), *gates = item(ev, "gates");
    const int64_t D = Wx->shape[0], G = Wx->shape[1], H = Wh->shape[0];
    const float *wx = hostv(Wx), *wh = hostv(Wh), *bd = hostv(b), *xd = X ? hostv(X) : NULL, *hd = Hh ? hostv(Hh) : NULL,
                *gd = gates ? hostv(gates) : NULL, *hp;
    float *zero = NULL;
    int64_t j;
    if (!wx || !wh || !bd || !xd || !hd || (x->part && !gd)) {
        vfail(v, NMZ_ERR_STATE, nmz__aprintf("the pass gave stage '%s' no values", x->name));
        return;
    }
    hp = prev_row(hd, h0, p, H);
    if (!hp) {
        if (!(zero = calloc((size_t)H, sizeof *zero))) {
            vfail(v, NMZ_ERR_NOMEM, NULL);
            return;
        }
        hp = zero;
    }
    for (j = 0; j < a->count; j++) {
        const int64_t u = a->from + j;
        double in = x->kind == K_REC ? 0.0 : dot_col(xd + (size_t)(p * D), D, wx, 0, G, u), rec = 0.0, z;
        if (x->part == 2 && u >= 2 * H) { /* a GRU's candidate: the reset gate scales h_{t−1} first */
            int64_t i;
            for (i = 0; i < H; i++) rec += (double)gd[(size_t)(p * G + H + i)] * hp[i] * (double)wh[(size_t)(i * G + u)];
        } else {
            rec = dot_col(hp, H, wh, 0, G, u);
        }
        z = in + rec + (double)bd[u];
        if (x->kind == K_REC) {
            if (a->input) a->input[j] = (float)rec;
            if (a->z) a->z[j] = (float)rec;
            if (a->a) a->a[j] = (float)rec;
        } else {
            if (a->input) a->input[j] = (float)in;
            if (a->z) a->z[j] = (float)z;
            if (a->a) a->a[j] = x->part ? gd[(size_t)(p * G + u)] : hd[(size_t)(p * H + u)];
        }
    }
    free(zero);
}

static float glu_act(int act, double z) {
    if (act == NMZ_ACT_GELU_TANH) return (float)(0.5 * z * (1.0 + tanh(0.7978845608028654 * (z + 0.044715 * z * z * z))));
    return (float)(z / (1.0 + exp(-z))); /* silu */
}

/* one ask from the event of its stage */
static void values_of(vstate *v, const xstage *x, const nmz_trace_event *ev, nmz_stage_ask *a, unsigned char *got) {
    const nmz_tensor *y = item(ev, x->item);
    int64_t p, j;
    if (!y) {
        vfail(v, NMZ_ERR_STATE, nmz__aprintf("the pass gave stage '%s' no values", x->name));
        return;
    }
    if ((p = pos_in(v, x, y)) < 0) return;
    if (v->at) v->at[a - v->asks] = p; /* (a text's: moved to its own positions after the pass) */
    switch (x->kind) {
    case K_DENSE: case K_QKV: case K_ATTN_OUT: case K_FFN_HIDDEN: case K_FFN_OUT: {
        const float *bd = x->B ? hostv(x->B) : NULL;
        if (!take(v, x, y, a, p, 0, a->z)) return;
        if (a->input) {
            if (!take(v, x, y, a, p, 0, a->input)) return;
            if (bd)
                for (j = 0; j < a->count; j++) a->input[j] = (float)((double)a->input[j] - (double)bd[x->boff + a->from + j]);
        }
        if (x->kind == K_FFN_HIDDEN) {
            if (!take(v, x, item(ev, "a"), a, p, 0, a->a)) return;
        } else if (!x->fold && !take(v, x, y, a, p, 0, a->a)) {
            return;
        }
        *got |= x->fold ? 1 : 3;
        return;
    }
    case K_ACT:
        if (!take(v, x, item(ev, "z"), a, p, 0, a->input) || !take(v, x, item(ev, "z"), a, p, 0, a->z) ||
            !take(v, x, item(ev, "a"), a, p, 0, a->a))
            return;
        break;
    case K_COPY_XY:
        if (!take(v, x, item(ev, "x"), a, p, 0, a->input) || !take(v, x, y, a, p, 0, a->z) || !take(v, x, y, a, p, 0, a->a))
            return;
        break;
    case K_NORM:
        if (!take(v, x, item(ev, "x_hat"), a, p, 0, a->input) || !take(v, x, y, a, p, 0, a->z) ||
            !take(v, x, y, a, p, 0, a->a))
            return;
        break;
    case K_RMS: {
        const nmz_tensor *X = item(ev, "x");
        const float *xd = X ? hostv(X) : NULL;
        if (a->input) {
            const int64_t D = X ? units_of(X) : 0;
            double ss = 0.0, r;
            if (!xd || !D) {
                vfail(v, NMZ_ERR_STATE, nmz__aprintf("the pass gave stage '%s' no input", x->name));
                return;
            }
            for (j = 0; j < D; j++) ss += (double)at(X, xd, p, j) * (double)at(X, xd, p, j);
            r = 1.0 / sqrt(ss / (double)D + nmz__rmsnorm_eps(x->l));
            for (j = 0; j < a->count; j++) a->input[j] = (float)((double)at(X, xd, p, a->from + j) * r);
        }
        if (!take(v, x, y, a, p, 0, a->z) || !take(v, x, y, a, p, 0, a->a)) return;
        break;
    }
    case K_ROPE_QKV: {
        const nmz_tensor *X = item(ev, "x");
        const float *xd = X ? hostv(X) : NULL, *wd = hostv(x->W);
        if (a->input) {
            const int64_t D = X ? units_of(X) : 0;
            if (!xd || !wd) {
                vfail(v, NMZ_ERR_STATE, nmz__aprintf("the pass gave stage '%s' no input", x->name));
                return;
            }
            for (j = 0; j < a->count; j++) {
                double s = 0.0;
                int64_t i;
                for (i = 0; i < D; i++) s += (double)at(X, xd, p, i) * (double)wd[(size_t)(i * x->si + a->from + j)];
                a->input[j] = (float)s;
            }
        }
        if (!take(v, x, y, a, p, 0, a->z) || !take(v, x, y, a, p, 0, a->a)) return;
        break;
    }
    case K_GLU_GATE:
        if (!take(v, x, y, a, p, 0, a->input) || !take(v, x, y, a, p, 0, a->z)) return;
        if (a->a) {
            const float *d = hostv(y);
            if (!d) {
                vfail(v, nmz__last_status(), nmz__strdup(nmz_last_error()));
                return;
            }
            for (j = 0; j < a->count; j++) a->a[j] = glu_act(nmz__glu_act(x->l), (double)at(y, d, p, a->from + j));
        }
        break;
    case K_ADD:
        if (!take(v, x, y, a, p, 0, a->input) || !take(v, x, item(ev, x->item2), a, p, 0, a->z) ||
            !take(v, x, item(ev, x->item2), a, p, 0, a->a))
            return;
        break;
    case K_RNN: case K_GATES: case K_REC:
        recurrent(v, x, ev, a, p);
        break;
    case K_LSTM_OUT: {
        const nmz_tensor *c = item(ev, "c"), *c0 = item(ev, "c0"), *h = item(ev, "h");
        if (a->input) {
            const float *cd = c ? hostv(c) : NULL;
            const int64_t H = c ? units_of(c) : 0;
            const float *cp = cd ? prev_row(cd, c0, p, H) : NULL;
            if (!cd) {
                vfail(v, NMZ_ERR_STATE, nmz__aprintf("the pass gave stage '%s' no cell state", x->name));
                return;
            }
            for (j = 0; j < a->count; j++) a->input[j] = cp ? cp[a->from + j] : 0.0f;
        }
        if (!take(v, x, c, a, p, 0, a->z) || !take(v, x, h, a, p, 0, a->a)) return;
        break;
    }
    case K_GRU_OUT: {
        const nmz_tensor *h = item(ev, "h"), *h0 = item(ev, "h0");
        if (a->input) {
            const float *hd = h ? hostv(h) : NULL;
            const float *hp = hd ? prev_row(hd, h0, p, units_of(h)) : NULL;
            if (!hd) {
                vfail(v, NMZ_ERR_STATE, nmz__aprintf("the pass gave stage '%s' no values", x->name));
                return;
            }
            for (j = 0; j < a->count; j++) a->input[j] = hp ? hp[a->from + j] : 0.0f;
        }
        if (!take(v, x, h, a, p, 0, a->z) || !take(v, x, h, a, p, 0, a->a)) return;
        break;
    }
    default: /* K_COPY, K_EMBED, K_CONTEXT, K_ROPE_OUT, K_GLU_ITEM */
        if (!take(v, x, y, a, p, 0, a->input) || !take(v, x, y, a, p, 0, a->z) || !take(v, x, y, a, p, 0, a->a)) return;
        break;
    }
    *got = 3;
}

static void values_fn(const nmz_trace_event *ev, void *user) {
    vstate *v = user;
    int k;
    if (ev->phase != NMZ_TRACE_FORWARD || ev->time_step >= 0 || v->err != NMZ_OK) return;
    for (k = 0; k < v->n; k++) {
        nmz_stage_ask *a = &v->asks[k];
        const xstage *x = &v->t->s[a->stage];
        if (!(v->got[k] & 1) && match(x->pub.layer, x->path, x->exact, ev, x->l->ops)) {
            values_of(v, x, ev, a, &v->got[k]);
        } else if (x->fold && !(v->got[k] & 2) && (v->got[k] & 1) && match(x->fold_layer, x->fold_path, 0, ev, x->fold->ops)) {
            const nmz_tensor *av = item(ev, "a");
            const int64_t p = av ? pos_in(v, x, av) : -1;
            if (p >= 0 && take(v, x, av, a, p, 0, a->a)) v->got[k] |= 2;
        }
        if (v->err != NMZ_OK) return;
    }
}

static int is_text_model(const nmz_net *net) {
    return (net->vocab || net->bpe) && net->n_layers >= 1 && (net->layers[0]->ops->flags & NMZ_LAYER_DISCRETE_INPUT);
}

static const char VALUES_WHAT[] = "the pass the explorer's values come from (the model's activations and the layers' "
                                  "buffers of one input)";

nmz_status nmz_net_stage_values(nmz_net *net, const int *ids, int64_t n, const nmz_tensor *x, int64_t pos,
                                nmz_stage_ask *asks, int n_asks) {
    return nmz_net_stage_values_at(net, ids, n, x, pos, asks, n_asks, NULL);
}

nmz_status nmz_net_stage_values_at(nmz_net *net, const int *ids, int64_t n, const nmz_tensor *x, int64_t pos,
                                   nmz_stage_ask *asks, int n_asks, int64_t *at) {
    const struct nmz__stages *t;
    nmz_tensor xt = NMZ_TENSOR_EMPTY;
    const nmz_tensor *in = x;
    nmz__pass ps;
    vstate v;
    nmz_trace_fn saved;
    void *saved_user;
    int saved_carry, k, checked = 0;
    int64_t from = 0;
    nmz_status s;
    if (!net || (n_asks > 0 && !asks) || n_asks < 0) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    if (net->structure_only)
        return nmz__fail(NMZ_ERR_STATE, "this net is a model's structure without its parameters: its values need the "
                                        "whole model loaded");
    if (!(t = stages_of(net))) return no_stage(net, 0);
    for (k = 0; k < n_asks; k++) {
        const nmz_stage_ask *a = &asks[k];
        if (a->stage < 0 || a->stage >= t->n) return no_stage(net, a->stage);
        if (!in_range(a->from, a->count, t->s[a->stage].pub.units))
            return range_fail(&t->s[a->stage], "unit", a->from, a->count, t->s[a->stage].pub.units, "units");
        if (!t->s[a->stage].pub.has_values)
            return nmz__fail(NMZ_ERR_ARG, "stage '%s' is a layer the explorer cannot read values of",
                             t->s[a->stage].name);
    }
    if (ids) { /* a text model's units, its last context window */
        const int VS = net->bpe ? nmz_bpe_size(net->bpe) : net->vocab ? net->vocab->size : 0;
        int64_t L = 0, i;
        if (!is_text_model(net)) return nmz__fail(NMZ_ERR_STATE, "the model reads no text: give its input values");
        if (net->layers[0]->ops == &nmz__join_ops)
            return nmz__fail(NMZ_ERR_STATE, "the model reads an image with its text: give its whole input row");
        if (n < 1) return nmz__fail(NMZ_ERR_ARG, "the text is empty: the values need at least one %s", net->bpe ? "token" : "character");
        for (i = 0; i < n; i++)
            if (ids[i] < 0 || ids[i] >= VS)
                return nmz__fail(NMZ_ERR_ARG, "%s %d (at position %" PRId64 ") is not in the model's %s (ids 0 to %d)",
                                 net->bpe ? "token" : "character", ids[i], i, net->bpe ? "tokenizer" : "vocabulary", VS - 1);
        if (pos < -1 || pos >= n)
            return nmz__fail(NMZ_ERR_ARG, "position %" PRId64 " is outside the text, which has %" PRId64 " %s (0 to %" PRId64 ", or -1 for the last)",
                             pos, n, net->bpe ? "tokens" : "characters", n - 1);
        if (pos < 0) pos = n - 1;
        for (k = 0; k < net->n_layers; k++)
            if (nmz_layer_has_attention(net->layers[k])) L = nmz_net_context_length(net);
        from = L > 0 && n > L ? n - L : 0;
        if (pos < from)
            return nmz__fail(NMZ_ERR_ARG, "position %" PRId64 " is before the model's window: it reads the last %" PRId64
                                          " of the text's %" PRId64 " %s (positions %" PRId64 " to %" PRId64 ")",
                             pos, L, n, net->bpe ? "tokens" : "characters", from, n - 1);
        {
            int64_t shape[2];
            shape[0] = 1;
            shape[1] = n - from;
            if ((s = nmz_tensor_init(&xt, 2, shape)) != NMZ_OK) return s;
            for (i = from; i < n; i++) xt.data[i - from] = (float)ids[i];
        }
        in = &xt;
        pos -= from;
    } else {
        if (!x) return nmz__fail(NMZ_ERR_ARG, "the values need the model's input: a text's ids or the input values");
        if (x->rank < 1 || x->shape[0] != 1)
            return nmz__fail(NMZ_ERR_ARG, "the values are of one input: give one sample (a batch of 1)");
        if (pos < -1) return nmz__fail(NMZ_ERR_ARG, "position %" PRId64 " is no position (0 or more, or -1 for the last)", pos);
    }
    memset(&v, 0, sizeof v);
    v.t = t;
    v.asks = asks;
    v.n = n_asks;
    v.pos = pos;
    v.text = ids != NULL;
    v.at = at;
    if (n_asks > 0 && !(v.got = calloc((size_t)n_asks, 1))) {
        nmz_tensor_free(&xt);
        return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    }
    saved = net->trace;
    saved_user = net->trace_user;
    saved_carry = net->carry;
    net->carry = 0;
    nmz_net_reset_state(net);
    nmz_net_set_trace(net, values_fn, &v);
    if ((s = nmz_net_build(net)) == NMZ_OK) { /* the pass's memory, checked before it allocates */
        memset(&ps, 0, sizeof ps);
        ps.rows = 1;
        ps.steps = nmz__net_steps(net, in);
        ps.optimizer = -1;
        ps.traced = 1;
        s = nmz__view_check(net, &ps, 1, VALUES_WHAT);
        checked = s == NMZ_OK;
    }
    if (s == NMZ_OK) s = nmz_net_forward_mode(net, in, 0, NULL);
    if (checked) nmz__view_done(net);
    net->trace = saved;
    net->trace_user = saved_user;
    nmz_net_reset_state(net);
    net->carry = saved_carry;
    net->have_forward = net->have_grads = 0;
    nmz_tensor_free(&xt);
    if (s == NMZ_OK && v.err != NMZ_OK) s = v.why ? nmz__fail(v.err, "%s", v.why) : nmz__fail(v.err, "out of memory");
    for (k = 0; s == NMZ_OK && k < n_asks; k++)
        if (v.got[k] != 3) s = nmz__fail(NMZ_ERR_STATE, "the pass gave stage '%s' no values", t->s[asks[k].stage].name);
        else if (ids && at) at[k] += from; /* the text's position, not the window's */
    free(v.why);
    free(v.got);
    return s;
}
