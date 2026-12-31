/* review.c — round 6a: a text model's tokenizer looked at and reviewed before training: how it cuts a text
 * (`tokenize`), a unit found from what a user typed, whether the model has been trained, removing tokens from a
 * tokenizer `new --bpe` built (bpe.c learns it again), and a model's kind in one word. */
#include "model_internal.h"

#include <stdio.h>

/* ------------------------------------------------------------------ tokenize */

typedef struct span_vec {
    nmz_unit_span *v;
    int64_t n, cap;
} span_vec;

static int span_push(span_vec *s, int id, int64_t at, int64_t len) {
    if (s->n == s->cap) {
        int64_t cap = s->cap ? s->cap * 2 : 64;
        nmz_unit_span *v = realloc(s->v, (size_t)cap * sizeof *v);
        if (!v) return 0;
        s->v = v;
        s->cap = cap;
    }
    s->v[s->n].id = id;
    s->v[s->n].at = at;
    s->v[s->n].len = len;
    s->n++;
    return 1;
}

/* a character model: one span per character, read as nmz_vocab_encode reads the text */
static nmz_status tokenize_chars(const nmz_vocab *v, const unsigned char *s, size_t n, unsigned flags, span_vec *out) {
    size_t i = 0;
    int kept = 0;
    while (i < n) {
        uint32_t cp, c[1];
        size_t len = nmz__utf8_one(s + i, n - i, &cp), m;
        int64_t at = (int64_t)i;
        if (!len) { /* an invalid byte: U+FFFD, one byte */
            cp = NMZ_REPLACEMENT_CHAR;
            len = 1;
        }
        i += len;
        if (cp == 0xFEFF && !kept) continue; /* a leading BOM */
        if (cp == '\r') {
            if (i < n && s[i] == '\n') { /* CR LF: one line break */
                i++;
                len++;
            }
            cp = '\n';
        }
        c[0] = cp;
        m = nmz_text_normalize(c, 1, v->normalize);
        kept = 1;
        if (!m) continue; /* the normalisation removes it */
        {
            int id = nmz_vocab_index(v, c[0]);
            if (id < 0 && !(flags & NMZ_TOKENIZE_UNKNOWN)) {
                char u[5] = {0};
                nmz_utf8_encode(c[0], u);
                return nmz__fail(NMZ_ERR_ARG, "'%s' (U+%04X) is not in the model's vocabulary", u, (unsigned)c[0]);
            }
            if (!span_push(out, id, at, (int64_t)(i - (size_t)at))) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        }
    }
    return NMZ_OK;
}

nmz_status nmz_net_tokenize(const nmz_net *net, const char *text, size_t n, unsigned flags, nmz_unit_span **spans,
                            int64_t *count) {
    const nmz_vocab *v = net ? nmz_net_vocab(net) : NULL;
    const nmz_bpe *b = net && !v ? nmz_net_tokenizer(net) : NULL;
    const unsigned char *s = (const unsigned char *)(text ? text : "");
    span_vec out;
    nmz_status st = NMZ_OK;
    if (spans) *spans = NULL;
    if (count) *count = 0;
    if (!spans || !count || (!text && n)) return nmz__fail(NMZ_ERR_ARG, "nmz_net_tokenize: a text and the outputs are needed");
    if (!v && !b) return nmz__fail(NMZ_ERR_ARG, "The model is not a text model: it has no characters or tokens to cut a text into.");
    memset(&out, 0, sizeof out);
    if (v) {
        st = tokenize_chars(v, s, n, flags, &out);
    } else {
        int *ids = NULL;
        size_t m = 0, k, pos = 0;
        if ((st = nmz_bpe_encode(b, (const char *)s, n, (flags & NMZ_TOKENIZE_SPECIAL) != 0, &ids, &m)) == NMZ_OK) {
            for (k = 0; k < m && st == NMZ_OK; k++) {
                size_t tl = 0;
                const unsigned char *t = nmz_bpe_token(b, ids[k], &tl);
                /* a byte the tokenizer has no token for was dropped: pass over it */
                while (pos < n && !(pos + tl <= n && !memcmp(s + pos, t, tl))) pos++;
                if (!span_push(&out, ids[k], (int64_t)pos, (int64_t)tl)) st = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
                pos += tl;
            }
            free(ids);
        }
    }
    if (st != NMZ_OK) {
        free(out.v);
        return st;
    }
    if (!out.v && !(out.v = malloc(sizeof *out.v))) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    *spans = out.v;
    *count = out.n;
    return NMZ_OK;
}

int nmz_net_unit_find(const nmz_net *net, const char *text) {
    const nmz_vocab *v = net ? nmz_net_vocab(net) : NULL;
    const nmz_bpe *b = net && !v ? nmz_net_tokenizer(net) : NULL;
    int i, a, V = nmz_net_unit_count(net);
    size_t tn;
    if (!text || !V) return -1;
    tn = strlen(text);
    if (b) {
        int id = nmz_bpe_find(b, text);
        if (id >= 0) return id;
    } else if (v) {
        uint32_t cp;
        size_t len = nmz__utf8_one((const unsigned char *)text, tn, &cp);
        if (len && len == tn && nmz_vocab_index(v, cp) >= 0) return nmz_vocab_index(v, cp);
    }
    for (a = 0; a < 2; a++) /* as the views label it: Unicode, then ASCII */
        for (i = 0; i < V; i++) {
            size_t need = nmz_net_unit_label_size(net, i, a);
            char small[64], *buf = need <= sizeof small ? small : malloc(need);
            int same;
            if (!buf) return -1;
            nmz_net_unit_label(net, i, a, buf, need);
            same = !strcmp(buf, text);
            if (buf != small) free(buf);
            if (same) return i;
        }
    return -1;
}

int nmz_net_trained(const nmz_net *net) {
    if (!net) return 0;
    return net->step > 0 || net->opt_kind >= 0 || net->opt_file != NULL || net->resumed.valid;
}

/* ------------------------------------------------------------------ vocab remove */

/* everything checked; the ids that go and the source text's file (*path malloc'd) */
static nmz_status remove_check(const nmz_net *net, const int *ids, int n, const nmz_model_env *env, int **going,
                               int *n_going, char **path) {
    const nmz_bpe *b = net ? nmz_net_tokenizer(net) : NULL;
    nmz_bpe_recipe rc;
    nmz_status s;
    *going = NULL;
    *n_going = 0;
    *path = NULL;
    if (!net) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    if (!b) {
        if (nmz_net_vocab(net))
            return nmz__fail(NMZ_ERR_ARG, "The model reads characters, not tokens: it has no tokenizer to remove tokens from.");
        return nmz__fail(NMZ_ERR_ARG, "The model is not a text model: it has no tokenizer to remove tokens from.");
    }
    if (nmz_net_trained(net)) {
        if (net->step > 0)
            return nmz__fail(NMZ_ERR_STATE, "The model has been trained (%" PRId64 " step%s), so its tokenizer can no longer "
                             "change: the trained weights belong to these tokens. Build a new model to change the "
                             "vocabulary.", net->step, net->step == 1 ? "" : "s");
        return nmz__fail(NMZ_ERR_STATE, "The model keeps training state (an optimizer's state or a checkpoint), so its "
                         "tokenizer can no longer change. Build a new model to change the vocabulary.");
    }
    if (!nmz_bpe_get_recipe(b, &rc))
        return nmz__fail(NMZ_ERR_STATE, "This tokenizer keeps no record of the text it was learned from (it was not built "
                         "by `new --bpe` in this version), so the places of removed tokens could not be filled: nothing "
                         "was removed.");
    if ((s = nmz__bpe_going(b, ids, n, going, n_going)) != NMZ_OK) return s;
    {
        char *what = nmz__aprintf("The text the tokenizer was learned from, %s, is not available any more, so the places "
                                  "of removed tokens could not be filled: nothing was removed.", rc.data);
        int r = nmz__model_data_file(env, rc.data, path, what ? what : "the text the tokenizer was learned from is not available");
        free(what);
        if (r) {
            s = nmz__last_status();
            goto fail;
        }
    }
    if ((s = nmz__bpe_source_check(b, *path)) != NMZ_OK) goto fail;
    return NMZ_OK;
fail:
    free(*going);
    free(*path);
    *going = NULL;
    *n_going = 0;
    *path = NULL;
    return s;
}

nmz_status nmz_net_vocab_remove_check(const nmz_net *net, const int *ids, int n, const nmz_model_env *env, int **going,
                                      int *n_going) {
    int *g = NULL, ng = 0;
    char *path = NULL;
    nmz_status s;
    if (going) *going = NULL;
    if (n_going) *n_going = 0;
    if ((s = remove_check(net, ids, n, env, &g, &ng, &path)) != NMZ_OK) return s;
    free(path);
    if (going) *going = g;
    else free(g);
    if (n_going) *n_going = ng;
    return NMZ_OK;
}

nmz_status nmz_net_vocab_remove(nmz_net *net, const int *ids, int n, const nmz_model_env *env, int **added, int *n_added) {
    int *g = NULL, ng = 0;
    char *path = NULL;
    nmz_bpe *nb = NULL;
    const nmz_bpe *old;
    nmz_status s;
    if (added) *added = NULL;
    if (n_added) *n_added = 0;
    if ((s = remove_check(net, ids, n, env, &g, &ng, &path)) != NMZ_OK) return s;
    old = nmz_net_tokenizer(net);
    s = nmz__bpe_refill(old, path, g, ng, &nb);
    free(path);
    if (s != NMZ_OK) {
        free(g);
        return s;
    }
    /* the new tokens are in the places of those that went: the same ids */
    if (n_added) *n_added = ng;
    if (added) *added = g;
    else free(g);
    nmz_bpe_free(net->bpe);
    net->bpe = nb;
    return NMZ_OK;
}

/* ------------------------------------------------------------------ kind */

const char *nmz_net_kind_name(const nmz_net *net) {
    int i;
    nmz_loss loss;
    if (!net) return "";
    if (net->diffusion) return "diffusion";
    if (net->vocab || net->bpe) return nmz_net_image_input(net, NULL, NULL, NULL, NULL) ? "image-text" : "text";
    if (nmz_net_image_output(net, NULL, NULL, NULL)) return "image";
    for (i = 0; i < net->n_layers; i++) {
        const char *t = net->layers[i] && net->layers[i]->ops ? net->layers[i]->ops->type : "";
        if (!strcmp(t, "lstm") || !strcmp(t, "gru") || !strcmp(t, "rnn") || !strcmp(t, "last_step") ||
            !strcmp(t, "time_mean"))
            return "series";
    }
    loss = nmz_net_loss_kind(net);
    if (loss == NMZ_LOSS_CROSS_ENTROPY) return "classifier";
    if (loss == NMZ_LOSS_HEADS)
        for (i = 0; i < net->n_heads; i++)
            if (nmz__head_classifies(net, i)) return "classifier";
    return "regression";
}
