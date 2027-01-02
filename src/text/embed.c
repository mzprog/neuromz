/* embed.c — a text model's embeddings of texts, and texts cut into chunks for them (2.3.0, round 6d;
 * NMZ_HAVE_COLLECTIONS).
 *
 * The embedding of a text is the model's final hidden state per token: the input of its output layer (the last
 * dense or tied output layer), after the final norm when the net has one; D values per token (a Transformer's
 * d_model, an LSTM's hidden size). The logits are not an embedding. NMZ_EMBED_MEAN takes the mean over every
 * token of the text, NMZ_EMBED_LAST the last token's; the result is scaled to length 1 (a zero vector stays zero).
 *
 * A text longer than the model's window (nmz_net_context_length; a Transformer with none: its training sequence
 * length) is read window by window, the windows side by side (each position read once, from a state of its own):
 * the mean is over every token, `last` the last window's last token. A recurrent model has no window: its state is
 * carried through the whole text. Inside a window the positions go in blocks of EMBED_BLOCK with the state carried
 * (the KV cache: attention's memory grows with the block times the window, not the window's square), as generate
 * feeds a prime; a model whose positions see the later ones (attn=full) reads each window in one pass.
 *
 * Batches: texts that fit one window go through together, padded on the right; a padding position comes after
 * every real one of its row, so a causal model's real positions never see it (a model that sees later positions,
 * attn=full, reads its texts one at a time). The mean counts each row's own tokens only. A batch that does not fit
 * in memory (the pass's check) is halved until it does.
 *
 * Chunks: a text cut into pieces of about `chunk` tokens of the model, `overlap` tokens shared by neighbours; the
 * cut falls on a sentence or line end in the chunk's last quarter when there is one, else on a word boundary there,
 * else where the tokens end, never inside a UTF-8 character. Chunks never start with white space. */
#include "internal.h"

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define EMBED_BLOCK 512 /* positions a pass feeds at most (generate's GEN_BLOCK) */

static const char EMBED_WHAT[] = "the pass an embedding comes from (the model's activations of the texts)";

const char *nmz_embed_pool_name(nmz_embed_pool p) { return p == NMZ_EMBED_LAST ? "last" : "mean"; }

nmz_status nmz_embed_pool_parse(const char *s, nmz_embed_pool *out) {
    if (!s || !out) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    if (!strcmp(s, "mean")) *out = NMZ_EMBED_MEAN;
    else if (!strcmp(s, "last")) *out = NMZ_EMBED_LAST;
    else return nmz__fail(NMZ_ERR_ARG, "'%s' is no pooling: mean (the mean over the text's tokens) or last (its last token's)", s);
    return NMZ_OK;
}

/* a text model the embedding can be read from: -1 (the reason set), else the index of its output layer */
static int out_layer(const nmz_net *net, int say) {
    int i;
    if (!net) return say ? (nmz__fail(NMZ_ERR_ARG, "NULL argument"), -1) : -1;
    if ((!net->vocab && !net->bpe) || net->n_layers < 2 || !(net->layers[0]->ops->flags & NMZ_LAYER_DISCRETE_INPUT) ||
        !nmz_net_is_sequence(net)) {
        if (say) nmz__fail(NMZ_ERR_STATE, "an embedding needs a text model (embedding input and a vocabulary or tokenizer)");
        return -1;
    }
    if (net->layers[0]->ops == &nmz__join_ops) {
        if (say) nmz__fail(NMZ_ERR_STATE, "the model reads an image with its text: it makes no embedding of a text alone");
        return -1;
    }
    if (net->diffusion || nmz_net_image_output(net, NULL, NULL, NULL)) {
        if (say) nmz__fail(NMZ_ERR_STATE, "the model writes an image: it makes no embedding of a text");
        return -1;
    }
    for (i = net->n_layers - 1; i >= 1; i--)
        if (net->layers[i]->ops == &nmz__dense_ops || net->layers[i]->ops == &nmz__tied_output_ops) return i;
    if (say) nmz__fail(NMZ_ERR_STATE, "the model has no output layer with a hidden state before it: it makes no embedding");
    return -1;
}

int64_t nmz_net_embed_dim(const nmz_net *net) {
    const nmz_layer *l;
    int oi = out_layer(net, 0);
    if (oi < 0) return -1;
    l = net->layers[oi];
    if (l->in_rank < 1 || l->in_shape[l->in_rank - 1] <= 0) return -1;
    return l->in_shape[l->in_rank - 1];
}

/* the window a text is read in (positions; INT64_MAX: none) and whether the model's attention sees later positions */
static int64_t window_of(const nmz_net *net, int *attn, int *full) {
    int64_t L = 0;
    int k;
    *attn = *full = 0;
    for (k = 0; k < net->n_layers; k++) {
        *attn |= nmz_layer_has_attention(net->layers[k]);
        *full |= nmz_layer_attention_mode(net->layers[k]) != NMZ_ATTN_CAUSAL && nmz_layer_has_attention(net->layers[k]);
    }
    if (!*attn) return INT64_MAX;
    L = nmz_net_context_length(net);
    if (L <= 0) L = net->train.seq_len;
    return L > 0 ? L : INT64_MAX;
}

static void unit_length(float *v, int64_t D) {
    double s = 0.0;
    int64_t j;
    for (j = 0; j < D; j++) s += (double)v[j] * (double)v[j];
    if (s > 0.0) {
        const double r = 1.0 / sqrt(s);
        for (j = 0; j < D; j++) v[j] = (float)((double)v[j] * r);
    }
}

typedef struct embed_run {
    nmz_net *net;
    int oi, full;
    int64_t D, W; /* the window */
    nmz_embed_pool pool;
    nmz_tensor x;
    double *acc; /* [rows × D] */
} embed_run;

/* one pass over positions [at, at + T) of `rows` rows (row k: ids[k], n[k] of them; past its end a padding id) into
 * the rows' sums (mean) or last values (last) */
static nmz_status pass(embed_run *r, const int *const *ids, const int64_t *n, int64_t rows, int64_t at, int64_t T) {
    int64_t k, t, j, shape[2];
    const nmz_tensor *h;
    const float *hv;
    nmz__pass ps;
    nmz_status s;
    shape[0] = rows;
    shape[1] = T;
    if ((s = nmz_tensor_reshape(&r->x, 2, shape)) != NMZ_OK) return s;
    for (k = 0; k < rows; k++) {
        const int pad = n[k] > 0 ? ids[k][n[k] - 1] : 0;
        for (t = 0; t < T; t++) r->x.data[k * T + t] = (float)(at + t < n[k] ? ids[k][at + t] : pad);
    }
    memset(&ps, 0, sizeof ps);
    ps.rows = rows;
    ps.steps = T;
    ps.optimizer = -1;
    if ((s = nmz__view_check(r->net, &ps, 1, EMBED_WHAT)) != NMZ_OK) return s;
    s = nmz__net_forward(r->net, &r->x, 0, NULL);
    nmz__view_done(r->net);
    if (s != NMZ_OK) return s;
    h = &r->net->acts[r->oi];
    if (h->rank != 3 || h->shape[0] != rows || h->shape[1] != T || h->shape[2] != r->D)
        return nmz__fail(NMZ_ERR_STATE, "the layers before the model's output do not give %" PRId64 " values per token: it makes no embedding", r->D);
    if (!(hv = nmz__hr((nmz_tensor *)h))) return nmz__last_status();
    for (k = 0; k < rows; k++) {
        double *a = r->acc + k * r->D;
        for (t = 0; t < T && at + t < n[k]; t++) {
            const float *v = hv + ((size_t)k * (size_t)T + (size_t)t) * (size_t)r->D;
            if (r->pool == NMZ_EMBED_MEAN)
                for (j = 0; j < r->D; j++) a[j] += v[j];
            else if (at + t == n[k] - 1)
                for (j = 0; j < r->D; j++) a[j] = v[j];
        }
    }
    return NMZ_OK;
}

/* rows texts [positions 0, len) at once: window by window (a state of their own), each in blocks with the state
 * carried */
static nmz_status embed_rows(embed_run *r, const int *const *ids, const int64_t *n, int64_t rows) {
    int64_t len = 0, w, at, k;
    nmz_status s = NMZ_OK;
    for (k = 0; k < rows; k++)
        if (n[k] > len) len = n[k];
    memset(r->acc, 0, (size_t)rows * (size_t)r->D * sizeof *r->acc);
    for (w = 0; w < len && s == NMZ_OK; w += r->W) {
        const int64_t wend = r->W == INT64_MAX || len - w < r->W ? len : w + r->W;
        const int64_t block = r->full ? INT64_MAX : EMBED_BLOCK;
        if (r->W != INT64_MAX || w == 0) nmz_net_reset_state(r->net); /* a window reads from a state of its own */
        r->net->carry = !r->full;
        for (at = w; at < wend && s == NMZ_OK; at += block) {
            const int64_t T = wend - at < block ? wend - at : block;
            s = pass(r, ids, n, rows, at, T);
        }
        if (r->W == INT64_MAX) break;
    }
    nmz_net_reset_state(r->net);
    return s;
}

static int by_length(const void *a, const void *b) {
    const int64_t x = ((const int64_t *)a)[1], y = ((const int64_t *)b)[1];
    return x < y ? -1 : x > y;
}

nmz_status nmz_net_embed_batch(nmz_net *net, const int *const *ids, const int64_t *n, int64_t count, nmz_embed_pool pool,
                               float *out) {
    embed_run r;
    nmz_trace_fn saved;
    void *saved_user;
    int saved_carry, attn, VS;
    int64_t i, j, k, *order = NULL, rows, done;
    const int **bids = NULL;
    int64_t *bn = NULL;
    nmz_status s = NMZ_OK;
    if (!net || (count > 0 && (!ids || !n || !out)) || count < 0) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    if (pool != NMZ_EMBED_MEAN && pool != NMZ_EMBED_LAST) return nmz__fail(NMZ_ERR_ARG, "no such pooling (%d)", (int)pool);
    memset(&r, 0, sizeof r);
    if ((r.oi = out_layer(net, 1)) < 0) return nmz__last_status();
    if (net->structure_only)
        return nmz__fail(NMZ_ERR_STATE, "this net is a model's structure without its parameters: an embedding needs the "
                                        "whole model loaded");
    if ((s = nmz_net_build(net)) != NMZ_OK) return s;
    if ((r.D = nmz_net_embed_dim(net)) <= 0) return nmz__fail(NMZ_ERR_STATE, "the model's output layer reads no hidden state");
    VS = net->bpe ? nmz_bpe_size(net->bpe) : net->vocab->size;
    for (i = 0; i < count; i++) {
        if (n[i] < 1 || !ids[i])
            return nmz__fail(NMZ_ERR_ARG, "text %" PRId64 " is empty: an embedding needs at least one %s", i + 1,
                             net->bpe ? "token" : "character");
        for (j = 0; j < n[i]; j++)
            if (ids[i][j] < 0 || ids[i][j] >= VS)
                return nmz__fail(NMZ_ERR_ARG, "%s %d (at position %" PRId64 ") is not in the model's %s (ids 0 to %d)",
                                 net->bpe ? "token" : "character", ids[i][j], j, net->bpe ? "tokenizer" : "vocabulary", VS - 1);
    }
    if (count == 0) return NMZ_OK;
    r.net = net;
    r.pool = pool;
    r.W = window_of(net, &attn, &r.full);
    if (!(order = malloc((size_t)count * 2 * sizeof *order)) || !(bids = malloc((size_t)count * sizeof *bids)) ||
        !(bn = malloc((size_t)count * sizeof *bn)) ||
        !(r.acc = malloc((size_t)count * (size_t)r.D * sizeof *r.acc))) {
        free(order);
        free(bids);
        free(bn);
        free(r.acc);
        return nmz__fail(NMZ_ERR_NOMEM, "out of memory for %" PRId64 " embeddings", count);
    }
    for (i = 0; i < count; i++) {
        order[2 * i] = i;
        order[2 * i + 1] = n[i];
    }
    qsort(order, (size_t)count, 2 * sizeof *order, by_length); /* rows of like lengths together: less padding */
    saved = net->trace;
    saved_user = net->trace_user;
    saved_carry = net->carry;
    net->trace = NULL;
    /* texts that fit a window go in batches (a model that sees later positions: one at a time); longer ones alone */
    for (done = 0; done < count && s == NMZ_OK; done += rows) {
        int64_t want = count - done;
        if (r.full || order[2 * done + 1] > (r.W == INT64_MAX ? INT64_MAX : r.W)) want = 1;
        else
            for (k = done; k < count; k++)
                if (order[2 * k + 1] > r.W) {
                    want = k - done;
                    break;
                }
        if (want < 1) want = 1;
        for (;;) {
            rows = want;
            for (k = 0; k < rows; k++) {
                bids[k] = ids[order[2 * (done + k)]];
                bn[k] = n[order[2 * (done + k)]];
            }
            s = embed_rows(&r, bids, bn, rows);
            if (s == NMZ_ERR_NOMEM && want > 1) { /* the pass's check: half as many rows */
                want = (want + 1) / 2;
                s = NMZ_OK;
                continue;
            }
            break;
        }
        for (k = 0; s == NMZ_OK && k < rows; k++) {
            const int64_t o = order[2 * (done + k)];
            const double div = pool == NMZ_EMBED_MEAN ? (double)n[o] : 1.0;
            float *v = out + o * r.D;
            for (j = 0; j < r.D; j++) v[j] = (float)(r.acc[k * r.D + j] / div);
            unit_length(v, r.D);
        }
    }
    nmz_net_reset_state(net);
    net->carry = saved_carry;
    net->trace = saved;
    net->trace_user = saved_user;
    net->have_forward = net->have_grads = 0;
    nmz_tensor_free(&r.x);
    free(order);
    free(bids);
    free(bn);
    free(r.acc);
    return s;
}

nmz_status nmz_net_embed(nmz_net *net, const int *ids, int64_t n, nmz_embed_pool pool, float *out) {
    if (!net || !out || (n > 0 && !ids)) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    if (n < 1) return out_layer(net, 1) < 0 ? nmz__last_status() : nmz__fail(NMZ_ERR_ARG, "the text is empty: an embedding needs at least one %s", net->bpe ? "token" : "character");
    return nmz_net_embed_batch(net, &ids, &n, 1, pool, out);
}

/* a text's units as the embedding reads them: the tokenizer's (special tokens' text as plain text), a character outside
 * a character vocabulary left out */
static nmz_status text_ids(const nmz_net *net, const char *text, size_t len, int **ids, int64_t *n) {
    nmz_unit_span *sp = NULL;
    int64_t count = 0, i, m = 0;
    nmz_status s;
    *ids = NULL;
    *n = 0;
    if ((s = nmz_net_tokenize(net, text, len, NMZ_TOKENIZE_UNKNOWN, &sp, &count)) != NMZ_OK) return s;
    if (!(*ids = malloc((size_t)(count > 0 ? count : 1) * sizeof **ids))) {
        free(sp);
        return nmz__fail(NMZ_ERR_NOMEM, "out of memory for a text's %" PRId64 " units", count);
    }
    for (i = 0; i < count; i++)
        if (sp[i].id >= 0) (*ids)[m++] = sp[i].id;
    free(sp);
    *n = m;
    return NMZ_OK;
}

nmz_status nmz_net_embed_text(nmz_net *net, const char *text, size_t len, nmz_embed_pool pool, float *out,
                              int64_t *tokens) {
    int *ids = NULL;
    int64_t n = 0;
    nmz_status s;
    if (tokens) *tokens = 0;
    if (!net || !out || (len > 0 && !text)) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    if (out_layer(net, 1) < 0) return nmz__last_status();
    if ((s = text_ids(net, text ? text : "", len, &ids, &n)) != NMZ_OK) return s;
    if (n < 1) {
        free(ids);
        return nmz__fail(NMZ_ERR_ARG, len ? "the text has no %s the model knows: an embedding needs at least one"
                                          : "the text is empty: an embedding needs at least one %s",
                         net->bpe ? "token" : "character");
    }
    s = nmz_net_embed_batch(net, (const int *const *)&ids, &n, 1, pool, out);
    if (s == NMZ_OK && tokens) *tokens = n;
    free(ids);
    return s;
}

nmz_status nmz_net_embed_texts(nmz_net *net, const char *const *texts, const size_t *lens, int64_t count,
                               nmz_embed_pool pool, float *out, int64_t *tokens) {
    int **ids = NULL, **keep = NULL;
    int64_t *n = NULL, *kn = NULL, k, m = 0, D;
    float *vec = NULL;
    nmz_status s = NMZ_OK;
    if (!net || !out || count < 0 || (count > 0 && (!texts || !lens))) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    if (count == 0) return NMZ_OK;
    if (out_layer(net, 1) < 0) return nmz__last_status();
    D = nmz_net_embed_dim(net);
    for (k = 0; k < count; k++)
        if (lens[k] > 0 && !texts[k]) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    if (!(ids = calloc((size_t)count, sizeof *ids)) || !(n = calloc((size_t)count, sizeof *n)) ||
        !(keep = calloc((size_t)count, sizeof *keep)) || !(kn = calloc((size_t)count, sizeof *kn))) {
        s = nmz__fail(NMZ_ERR_NOMEM, "out of memory for %" PRId64 " texts", count);
        goto out;
    }
    for (k = 0; k < count && s == NMZ_OK; k++) {
        s = text_ids(net, texts[k] ? texts[k] : "", lens[k], &ids[k], &n[k]);
        if (s == NMZ_OK && n[k] > 0) keep[m] = ids[k], kn[m++] = n[k];
    }
    if (s != NMZ_OK) goto out;
    if (m > 0 && (uint64_t)m > SIZE_MAX / sizeof *vec / (uint64_t)D) {
        s = nmz__fail(NMZ_ERR_NOMEM, "out of memory for %" PRId64 " vectors", m);
        goto out;
    }
    if (m > 0 && !(vec = malloc((size_t)m * (size_t)D * sizeof *vec))) {
        s = nmz__fail(NMZ_ERR_NOMEM, "out of memory for %" PRId64 " vectors of %" PRId64 " values", m, D);
        goto out;
    }
    if (m > 0 && (s = nmz_net_embed_batch(net, (const int *const *)keep, kn, m, pool, vec)) != NMZ_OK) goto out;
    for (k = 0, m = 0; k < count; k++) { /* each text's vector in its place; one with no unit: zeros */
        if (n[k] > 0) memcpy(out + k * D, vec + (m++) * D, (size_t)D * sizeof *out);
        else memset(out + k * D, 0, (size_t)D * sizeof *out);
        if (tokens) tokens[k] = n[k];
    }
out:
    for (k = 0; ids && k < count; k++) free(ids[k]);
    free(ids);
    free(n);
    free(keep);
    free(kn);
    free(vec);
    return s;
}

/* FNV-1a, 64 bits */
static uint64_t fnv(uint64_t h, const void *p, size_t n) {
    const unsigned char *b = p;
    size_t i;
    for (i = 0; i < n; i++) {
        h ^= b[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static uint64_t fnv_i64(uint64_t h, int64_t v) {
    unsigned char b[8];
    int i;
    for (i = 0; i < 8; i++) b[i] = (unsigned char)((uint64_t)v >> (8 * i));
    return fnv(h, b, 8);
}

nmz_status nmz_net_embed_fingerprint(const nmz_net *net, char *out, size_t n) {
    uint64_t h = 1469598103934665603ULL;
    int i, d, units;
    char *buf = NULL;
    size_t cap = 0;
    if (!net || !out) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    if (n < 17) return nmz__fail(NMZ_ERR_ARG, "a fingerprint needs 17 bytes (got %zu)", n);
    if (out_layer(net, 1) < 0) return nmz__last_status();
    h = fnv(h, "nmz-embed-1", 11);
    h = fnv_i64(h, nmz_net_embed_dim(net));
    h = fnv_i64(h, net->n_layers);
    for (i = 0; i < net->n_layers; i++) {
        const nmz_layer *l = net->layers[i];
        const char *t = nmz_layer_type(l);
        h = fnv(h, t, strlen(t) + 1);
        h = fnv_i64(h, l->out_rank);
        for (d = 0; d < l->out_rank; d++) h = fnv_i64(h, l->out_shape[d]);
    }
    units = nmz_net_unit_count(net);
    h = fnv_i64(h, units);
    for (i = 0; i < units; i++) {
        const size_t m = nmz_net_unit_bytes(net, i, NULL, 0);
        if (m > cap) {
            char *nb = realloc(buf, m);
            if (!nb) {
                free(buf);
                return nmz__fail(NMZ_ERR_NOMEM, "out of memory for the model's units");
            }
            buf = nb;
            cap = m;
        }
        nmz_net_unit_bytes(net, i, buf, m);
        h = fnv_i64(h, (int64_t)m);
        h = fnv(h, buf, m);
    }
    free(buf);
    snprintf(out, n, "%016llx", (unsigned long long)h);
    return NMZ_OK;
}

/* ------------------------------------------------------------------------------------------------ chunks */

static int is_space(unsigned char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v'; }
static int is_cont(unsigned char c) { return (c & 0xC0) == 0x80; }

/* a cut after text[p - 1] that ends a sentence or a line: 2; after white space (a word boundary): 1; else 0 */
static int cut_kind(const unsigned char *t, size_t p, size_t len) {
    if (p == 0) return 0;
    if (t[p - 1] == '\n') return 2;
    if (p >= 3 && t[p - 3] == 0xE3 && t[p - 2] == 0x80 && t[p - 1] == 0x82) return 2; /* 。 */
    if (p >= 3 && t[p - 3] == 0xEF && t[p - 2] == 0xBC && (t[p - 1] == 0x81 || t[p - 1] == 0x9F)) return 2; /* ！？ */
    if (is_space(t[p - 1])) {
        size_t q = p - 1;
        while (q > 0 && is_space(t[q - 1]) && t[q - 1] != '\n') q--;
        while (q > 0 && (t[q - 1] == '"' || t[q - 1] == '\'' || t[q - 1] == ')')) q--; /* ." .' .) */
        if (q > 0 && (t[q - 1] == '.' || t[q - 1] == '!' || t[q - 1] == '?')) return 2;
        return 1;
    }
    (void)len;
    return 0;
}

nmz_status nmz_net_chunk_next(const nmz_net *net, const char *text, size_t len, size_t at, int64_t chunk, int64_t overlap,
                              int final, nmz_chunk *out) {
    const unsigned char *t = (const unsigned char *)text;
    nmz_unit_span *sp = NULL;
    int64_t count = 0, L, q, e, idx;
    int attn = 0, k;
    size_t W, have, hard, lo, p, best1 = 0, best2 = 0, next;
    nmz_status s;
    if (!net || !out || (len > 0 && !text)) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    memset(out, 0, sizeof *out);
    if ((!net->vocab && !net->bpe)) return nmz__fail(NMZ_ERR_STATE, "chunks are cut in a text model's units: this model has no vocabulary or tokenizer");
    if (chunk < 1) return nmz__fail(NMZ_ERR_ARG, "a chunk is 1 %s or more (got %" PRId64 ")", net->bpe ? "token" : "character", chunk);
    if (overlap < 0 || overlap >= chunk)
        return nmz__fail(NMZ_ERR_ARG, "the overlap is 0 or more and less than the chunk (%" PRId64 " and %" PRId64 ")", overlap, chunk);
    if (at > len) return nmz__fail(NMZ_ERR_ARG, "the chunk's start (%zu) is past the text's end (%zu)", at, len);
    for (k = 0; k < net->n_layers; k++) attn |= nmz_layer_has_attention(net->layers[k]);
    L = attn ? nmz_net_context_length(net) : 0;
    if (L > 0 && chunk > L) chunk = L; /* never longer than the model reads at once */
    if (overlap >= chunk) overlap = chunk - 1;
    while (at < len && is_space(t[at])) at++; /* a chunk starts with its first word */
    if (at == len) {
        if (!final) {
            out->more = 1;
            return NMZ_OK;
        }
        out->start = out->end = out->next = len; /* no chunk left */
        return NMZ_OK;
    }
    have = len - at;
    W = (size_t)chunk * 8 + 64 < have ? (size_t)chunk * 8 + 64 : have;
    for (;;) {
        size_t w = W;
        while (at + w < len && w > 0 && is_cont(t[at + w])) w--; /* the slice ends on a character's first byte */
        if (w == 0) w = W;
        free(sp);
        sp = NULL;
        if ((s = nmz_net_tokenize(net, text + at, w, NMZ_TOKENIZE_UNKNOWN, &sp, &count)) != NMZ_OK) return s;
        if (count > chunk) break;
        if (at + w >= len) { /* the rest is one chunk, when nothing follows */
            free(sp);
            if (!final) {
                out->more = 1;
                return NMZ_OK;
            }
            out->start = at;
            out->end = out->next = len;
            return NMZ_OK;
        }
        if (W >= have) break; /* (not reached: at + W >= len above) */
        W = W > have / 2 ? have : W * 2;
    }
    /* the first `chunk` units end at hard; the last quarter starts at lo */
    hard = (size_t)(sp[chunk - 1].at + sp[chunk - 1].len);
    q = chunk - chunk / 4;
    lo = q >= 1 ? (size_t)(sp[q - 1].at + sp[q - 1].len) : 0;
    for (p = hard; p > lo; p--) { /* the last cut of each kind in (lo, hard] */
        const int kind = cut_kind(t + at, p, have);
        if (kind == 2) {
            best2 = p;
            break;
        }
        if (kind == 1 && !best1) best1 = p;
    }
    p = best2 ? best2 : best1 ? best1 : hard;
    while (p > 1 && at + p < len && is_cont(t[at + p])) p--; /* never inside a character */
    if (p == 0) p = hard;
    while (at + p < len && is_cont(t[at + p])) p++;
    /* the next chunk: `overlap` units before the cut, moved on to a word's start when one is there */
    for (e = 0; e < count && (size_t)sp[e].at < p; e++) {
    }
    idx = e - overlap;
    if (idx < 1) idx = 1;
    if (idx > e) idx = e;
    next = overlap > 0 && idx < count ? (size_t)sp[idx].at : p;
    if (next < p) {
        size_t r;
        for (r = next; r < p; r++)
            if (r > 0 && is_space(t[at + r - 1]) && !is_space(t[at + r])) break;
        if (r < p) next = r;
    }
    while (at + next < len && next < p && is_cont(t[at + next])) next++;
    if (next == 0) next = p;
    free(sp);
    out->start = at;
    out->end = at + p;
    out->next = at + next;
    return NMZ_OK;
}

nmz_status nmz_net_chunk_text(const nmz_net *net, const char *text, size_t len, int64_t chunk, int64_t overlap,
                              nmz_chunk_fn fn, void *user) {
    size_t at = 0, counted = 0;
    int64_t line = 1;
    nmz_status s;
    if (!net || !fn || (len > 0 && !text)) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    while (at < len) {
        nmz_chunk c;
        size_t i;
        if ((s = nmz_net_chunk_next(net, text, len, at, chunk, overlap, 1, &c)) != NMZ_OK) return s;
        if (c.start == c.end) break;
        for (i = counted; i < c.start; i++) line += text[i] == '\n';
        counted = c.start;
        if (fn(user, c.start, c.end, line)) break;
        if (c.next <= at) return nmz__fail(NMZ_ERR_STATE, "internal error: the chunks do not move on at byte %zu", at);
        at = c.next;
    }
    return NMZ_OK;
}
