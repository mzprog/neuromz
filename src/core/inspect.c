/* inspect.c — what a character model does over a text: the ids of a text under the model's vocabulary, the
 * activity of its gates (LSTM, GRU) and the patterns of its attention heads. A program computes them where
 * the model is (the command-line program for its own models, a server for its models) and prints the numbers;
 * the same code on both sides gives the same numbers. */
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "internal.h"

/* --------------------------------------------------------------- encoding */

nmz_status nmz_vocab_encode(const nmz_vocab *v, const char *text, size_t n, int **ids, int *n_ids, uint32_t *bad) {
    uint32_t *cp = NULL;
    size_t m = 0, i, j = 0;
    nmz_status s;
    if (ids) *ids = NULL;
    if (n_ids) *n_ids = 0;
    if (bad) *bad = 0;
    if (!v || (!text && n) || !ids || !n_ids) return nmz__fail(NMZ_ERR_ARG, "nmz_vocab_encode: bad arguments");
    if ((s = nmz_utf8_decode(text ? text : "", n, &cp, &m, NULL)) != NMZ_OK) return s;
    for (i = 0; i < m; i++) { /* as the text loader reads a file: a leading BOM goes, CRLF and a lone CR are LF */
        if (cp[i] == 0xFEFF && j == 0) continue;
        if (cp[i] == '\r') {
            if (i + 1 < m && cp[i + 1] == '\n') continue;
            cp[i] = '\n';
        }
        cp[j++] = cp[i];
    }
    m = nmz_text_normalize(cp, j, v->normalize);
    if (m > 0x7fffffff) {
        free(cp);
        return nmz__fail(NMZ_ERR_ARG, "the text is too long");
    }
    if (!(*ids = malloc((m ? m : 1) * sizeof **ids))) {
        free(cp);
        return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    }
    for (i = 0; i < m; i++) {
        int id = nmz_vocab_index(v, cp[i]);
        if (id < 0) {
            char u[5] = {0};
            if (bad) *bad = cp[i];
            nmz_utf8_encode(cp[i], u);
            free(cp);
            free(*ids);
            *ids = NULL;
            return nmz__fail(NMZ_ERR_ARG, "'%s' (U+%04X) is not in the model's vocabulary", u, (unsigned)cp[i]);
        }
        (*ids)[i] = id;
    }
    free(cp);
    *n_ids = (int)m;
    return NMZ_OK;
}

/* the trace callback in force before a computation here, put back after it */
typedef struct saved_trace {
    nmz_trace_fn fn;
    void *user;
    int carry;
} saved_trace;

static void save_trace(nmz_net *net, saved_trace *s) {
    s->fn = net->trace;
    s->user = net->trace_user;
    s->carry = net->carry;
}

static void restore_trace(nmz_net *net, const saved_trace *s) {
    nmz_net_set_trace(net, s->fn, s->user);
    nmz_net_set_carry(net, s->carry);
}

/* ------------------------------------------------------------------ gates */

#define GATE_CHUNK 256 /* positions per forward pass; the state runs through the chunks */

typedef struct gate_ctx {
    nmz_gate_stats *s;
} gate_ctx;

/* gate block k of a layer in the "gates" tensor: lstm i f g o -> 0 1 2 3; gru z r h~ -> 0 1 2 */
static void gate_trace(const nmz_trace_event *ev, void *user) {
    nmz_gate_stats *gs = ((gate_ctx *)user)->s;
    const nmz_tensor *g;
    nmz_gate_layer *a = NULL;
    int i, T, G, t, k, j;
    if (ev->phase != NMZ_TRACE_FORWARD || ev->time_step != -1) return;
    if (strcmp(ev->layer_type, "lstm") && strcmp(ev->layer_type, "gru")) return;
    g = nmz_trace_find(ev, "gates");
    if (!g || g->rank != 3) return;
    for (i = 0; i < gs->n; i++)
        if (gs->layers[i].layer == ev->layer) a = &gs->layers[i];
    if (!a) return;
    T = g->shape[1];
    G = g->shape[2];
    for (t = 0; t < T; t++)
        for (k = 0; k < (a->lstm ? 4 : 3); k++) {
            if (k == 2) continue; /* g (lstm) and h~ (gru) are candidates, not gates */
            for (j = 0; j < a->units; j++) {
                double v = g->data[(size_t)t * G + (size_t)k * a->units + j];
                int bin = v < 0.1 ? 0 : v < 0.5 ? 1 : v < 0.9 ? 2 : 3;
                a->unit_sum[(size_t)k * a->units + j] += v;
                a->hist[k][bin]++;
            }
        }
    a->steps += T;
}

void nmz_gate_stats_free(nmz_gate_stats *s) {
    int i;
    if (!s) return;
    for (i = 0; i < s->n; i++) free(s->layers[i].unit_sum);
    free(s->layers);
    memset(s, 0, sizeof *s);
}

nmz_status nmz_net_gate_stats(nmz_net *net, const int *ids, int n, nmz_gate_stats *out) {
    nmz_tensor x = NMZ_TENSOR_EMPTY;
    saved_trace sv;
    gate_ctx ctx;
    nmz_status s = NMZ_OK;
    int i, pos, count = 0;
    if (!out) return nmz__fail(NMZ_ERR_ARG, "nmz_net_gate_stats: bad arguments");
    memset(out, 0, sizeof *out);
    if (!net || !ids || n < 1) return nmz__fail(NMZ_ERR_ARG, "nmz_net_gate_stats: bad arguments (an empty text?)");
    if (!nmz_net_vocab(net) || !nmz_net_is_sequence(net))
        return nmz__fail(NMZ_ERR_ARG, "gate statistics need a text model with LSTM or GRU layers");
    for (i = 0; i < net->n_layers; i++) {
        const char *ty = nmz_layer_type(net->layers[i]);
        count += !strcmp(ty, "lstm") || !strcmp(ty, "gru");
    }
    if (!count) return nmz__fail(NMZ_ERR_ARG, "this model has no gated layer (lstm or gru); a vanilla rnn has no gates");
    if (!(out->layers = calloc((size_t)count, sizeof *out->layers))) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    for (i = 0; i < net->n_layers; i++) {
        nmz_layer *l = net->layers[i];
        nmz_gate_layer *a;
        if (strcmp(nmz_layer_type(l), "lstm") && strcmp(nmz_layer_type(l), "gru")) continue;
        a = &out->layers[out->n++];
        a->layer = i;
        a->lstm = !strcmp(nmz_layer_type(l), "lstm");
        a->units = nmz_layer_output_size(l);
        if (!(a->unit_sum = calloc((size_t)4 * (size_t)a->units, sizeof *a->unit_sum))) {
            nmz_gate_stats_free(out);
            return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        }
    }
    ctx.s = out;
    save_trace(net, &sv);
    nmz_net_reset_state(net);
    nmz_net_set_carry(net, 1); /* one stream: the state runs through the chunks */
    nmz_net_set_trace(net, gate_trace, &ctx);
    for (pos = 0; pos < n && s == NMZ_OK; pos += GATE_CHUNK) {
        int len = n - pos < GATE_CHUNK ? n - pos : GATE_CHUNK, shape[2], k;
        shape[0] = 1;
        shape[1] = len;
        if ((s = nmz_tensor_reshape(&x, 2, shape)) != NMZ_OK) break;
        for (k = 0; k < len; k++) x.data[k] = (float)ids[pos + k];
        s = nmz_net_forward_mode(net, &x, 0, NULL);
    }
    restore_trace(net, &sv);
    nmz_net_reset_state(net);
    nmz_tensor_free(&x);
    if (s != NMZ_OK) nmz_gate_stats_free(out);
    return s;
}

/* -------------------------------------------------------------- attention */

static uint32_t cp_of(const nmz_vocab *v, int id) { return v && id >= 0 && id < v->size ? v->codepoints[id] : '?'; }

/* a separator: white space, ASCII punctuation (an apostrophe is part of a word), Arabic punctuation, guillemets */
static int is_sep(uint32_t cp) {
    return cp == ' ' || cp == '\n' || cp == '\t' ||
           (cp < 0x80 && cp > 0x20 &&
            !((cp >= '0' && cp <= '9') || (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z') || cp == '\'')) ||
           cp == 0x060C || cp == 0x061B || cp == 0x061F || cp == 0x06D4 || cp == 0xAB || cp == 0xBB;
}

/* key position j belongs to pattern p of query t */
static int in_pattern(int p, const int *ids, int t, int j, int word, int sep) {
    switch (p) {
    case NMZ_ATTN_SELF: return j == t;
    case NMZ_ATTN_PREV: return j == t - 1;
    case NMZ_ATTN_PREV2: return j == t - 2;
    case NMZ_ATTN_SAME: return j < t && ids[j] == ids[t];
    case NMZ_ATTN_AFTER: return j > 0 && j <= t && ids[j - 1] == ids[t] && j - 1 < t;
    case NMZ_ATTN_WORD: return j == word && word >= 0;
    case NMZ_ATTN_SEP: return j == sep && sep >= 0;
    case NMZ_ATTN_FIRST: return j == 0;
    case NMZ_ATTN_FAR: return j < t - 16;
    default: return 0;
    }
}

typedef struct attn_ctx {
    nmz_attn_stats *s;
    const nmz_vocab *v;
    const int *ids; /* the current window */
    int want_layer, want_head, grabbed;
    nmz_status err;
} attn_ctx;

static nmz_attn_layer *attn_layer(nmz_attn_stats *s, int layer, int heads) {
    nmz_attn_layer *a;
    int i;
    for (i = 0; i < s->n; i++)
        if (s->layers[i].layer == layer) return &s->layers[i];
    if (!(a = realloc(s->layers, (size_t)(s->n + 1) * sizeof *a))) return NULL;
    s->layers = a;
    a = &s->layers[s->n++];
    memset(a, 0, sizeof *a);
    a->layer = layer;
    a->heads = heads;
    a->mass = calloc((size_t)heads * NMZ_ATTN_PATTERNS, sizeof *a->mass);
    a->base = calloc((size_t)heads * NMZ_ATTN_PATTERNS, sizeof *a->base);
    a->entropy = calloc((size_t)heads, sizeof *a->entropy);
    a->top = calloc((size_t)heads, sizeof *a->top);
    return a->mass && a->base && a->entropy && a->top ? a : NULL;
}

nmz_status nmz_attn_stats_add(nmz_attn_stats *s, const nmz_trace_event *ev, const int *ids, const nmz_vocab *v) {
    const nmz_tensor *w;
    nmz_attn_layer *a;
    int H, T, Tk, b, h, t, j, p;
    if (!s || !ev || !ids || !v) return nmz__fail(NMZ_ERR_ARG, "nmz_attn_stats_add: bad arguments");
    if (ev->phase != NMZ_TRACE_FORWARD || strcmp(ev->layer_type, "attention")) return NMZ_OK;
    w = nmz_trace_find(ev, "weights");
    if (!w || w->rank != 4) return NMZ_OK;
    H = w->shape[1];
    T = w->shape[2];
    Tk = w->shape[3];
    if (Tk != T) return NMZ_OK; /* a cached pass: its positions are not the window's */
    if (!(a = attn_layer(s, ev->layer, H))) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    for (b = 0; b < w->shape[0]; b++) {
        const int *id = ids + (size_t)b * T;
        int word = -1, sep = -1;
        for (t = 0; t < T; t++) {
            uint32_t ch = cp_of(v, id[t]);
            if (t > 0 && is_sep(cp_of(v, id[t - 1]))) sep = t - 1;
            if (is_sep(ch)) word = -1;                                /* a separator is not part of a word */
            else if (t == 0 || is_sep(cp_of(v, id[t - 1]))) word = t; /* a new word starts here */
            if (t < 2) continue; /* positions 0 and 1 have almost no choice: not counted */
            for (h = 0; h < H; h++) {
                const float *row = w->data + (((size_t)b * H + h) * T + t) * Tk;
                double e = 0, mx = 0;
                for (j = 0; j <= t; j++) {
                    if (row[j] > 0) e -= row[j] * log(row[j]);
                    if (row[j] > mx) mx = row[j];
                    for (p = 0; p < NMZ_ATTN_PATTERNS; p++)
                        if (in_pattern(p, id, t, j, word, sep)) {
                            a->mass[h * NMZ_ATTN_PATTERNS + p] += row[j];
                            a->base[h * NMZ_ATTN_PATTERNS + p] += 1.0 / (t + 1); /* what uniform attention gives */
                        }
                }
                a->entropy[h] += e;
                a->top[h] += mx;
            }
            a->queries++;
        }
    }
    return NMZ_OK;
}

/* one attention event over the window's ids: its patterns, and the heatmap of the first window */
static void attn_trace(const nmz_trace_event *ev, void *user) {
    attn_ctx *c = user;
    const nmz_tensor *w;
    int H, T;
    if (c->err != NMZ_OK || ev->phase != NMZ_TRACE_FORWARD || strcmp(ev->layer_type, "attention")) return;
    w = nmz_trace_find(ev, "weights");
    if (!w || w->rank != 4 || w->shape[3] != w->shape[2]) return;
    H = w->shape[1];
    T = w->shape[2];
    if (!c->grabbed && ev->layer == c->want_layer) { /* the first window of the chosen layer and head */
        c->grabbed = 1;
        c->s->heads = H;
        c->s->T = T;
        if (c->want_head < H) {
            if (!(c->s->weights = malloc((size_t)T * (size_t)T * sizeof *c->s->weights))) {
                c->err = NMZ_ERR_NOMEM;
                return;
            }
            memcpy(c->s->weights, w->data + (size_t)c->want_head * T * T, (size_t)T * (size_t)T * sizeof(float));
        }
    }
    if (nmz_attn_stats_add(c->s, ev, c->ids, c->v) != NMZ_OK) c->err = NMZ_ERR_NOMEM;
}

void nmz_attn_stats_free(nmz_attn_stats *s) {
    int i;
    if (!s) return;
    for (i = 0; i < s->n; i++) {
        free(s->layers[i].mass);
        free(s->layers[i].base);
        free(s->layers[i].entropy);
        free(s->layers[i].top);
    }
    free(s->layers);
    free(s->weights);
    memset(s, 0, sizeof *s);
}

nmz_status nmz_net_attention_stats(nmz_net *net, const int *ids, int n, int layer, int head, nmz_attn_stats *out) {
    nmz_tensor x = NMZ_TENSOR_EMPTY;
    saved_trace sv;
    attn_ctx c;
    nmz_status s = NMZ_OK;
    int s0, ctx;
    if (!out) return nmz__fail(NMZ_ERR_ARG, "nmz_net_attention_stats: bad arguments");
    memset(out, 0, sizeof *out);
    if (!net || !ids || n < 3) return nmz__fail(NMZ_ERR_ARG, "the text needs at least 3 characters");
    if (!nmz_net_vocab(net) || layer < 0 || layer >= net->n_layers || !nmz_layer_has_attention(net->layers[layer]) ||
        head < 0)
        return nmz__fail(NMZ_ERR_ARG, "attention statistics need a text model and one of its attention layers");
    memset(&c, 0, sizeof c);
    c.s = out;
    c.v = nmz_net_vocab(net);
    c.want_layer = layer;
    c.want_head = head;
    ctx = nmz_net_context_length(net);
    out->window = ctx > 0 ? ctx : 256;
    save_trace(net, &sv);
    nmz_net_set_carry(net, 0);
    nmz_net_set_trace(net, attn_trace, &c);
    for (s0 = 0; s0 < n && s == NMZ_OK && c.err == NMZ_OK; s0 += out->window) { /* windows, each from position 0 */
        int len = n - s0 < out->window ? n - s0 : out->window, shape[2], i;
        if (len < 3) break;
        shape[0] = 1;
        shape[1] = len;
        if ((s = nmz_tensor_reshape(&x, 2, shape)) != NMZ_OK) break;
        for (i = 0; i < len; i++) x.data[i] = (float)ids[s0 + i];
        c.ids = ids + s0;
        s = nmz_net_forward(net, &x, NULL);
    }
    restore_trace(net, &sv);
    nmz_tensor_free(&x);
    if (s == NMZ_OK && c.err != NMZ_OK) s = nmz__fail(c.err, "out of memory");
    if (s != NMZ_OK) nmz_attn_stats_free(out);
    return s;
}
