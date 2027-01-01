/* inspect.c — what a text model does over a text: the ids of a text in the model's units (characters or BPE tokens)
 * and how its views show them, the activity of its gates (LSTM, GRU) and the patterns of its attention heads. A program computes them where
 * the model is (the command-line program for its own models, a server for its models) and prints the numbers;
 * the same code on both sides gives the same numbers. */
#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "internal.h"

/* --------------------------------------------------------------- encoding */

nmz_status nmz_vocab_encode(const nmz_vocab *v, const char *text, size_t n, int **ids, int64_t *n_ids, uint32_t *bad) {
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
    if (!(*ids = malloc((m ? m : 1) * sizeof **ids))) {
        free(cp);
        return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    }
    for (i = 0; i < m; i++) {
        int id = nmz_vocab_index(v, cp[i]);
        if (id < 0) {
            char u[5] = {0};
            const uint32_t c = cp[i];
            if (bad) *bad = c;
            nmz_utf8_encode(c, u);
            free(cp);
            free(*ids);
            *ids = NULL;
            return nmz__fail(NMZ_ERR_ARG, "'%s' (U+%04X) is not in the model's vocabulary", u, (unsigned)c);
        }
        (*ids)[i] = id;
    }
    free(cp);
    *n_ids = (int64_t)m;
    return NMZ_OK;
}

/* ------------------------------------------------------------------ units */

nmz__units nmz__net_units(const nmz_net *net) {
    nmz__units u;
    u.v = net ? nmz_net_vocab(net) : NULL;
    u.bpe = net && !u.v ? nmz_net_tokenizer(net) : NULL;
    return u;
}

int nmz__units_count(const nmz__units *u) { return u->v ? u->v->size : u->bpe ? nmz_bpe_size(u->bpe) : 0; }

const char *nmz__units_noun(const nmz__units *u, int plural) {
    return u->bpe ? (plural ? "tokens" : "token") : (plural ? "characters" : "character");
}

const char *nmz__char_label(uint32_t cp, int ascii, char *buf, size_t n) {
    if (cp == '\n')
        snprintf(buf, n, "%s", ascii ? "\\n" : "\xe2\x8f\x8e"); /* ⏎ */
    else if (cp == ' ')
        snprintf(buf, n, "%s", ascii ? "' '" : "\xe2\x90\xa3"); /* ␣ */
    else if (cp == '\t')
        snprintf(buf, n, "\\t");
    else if (cp < 0x20 || cp == 0x7f || (cp >= 0x80 && ascii))
        snprintf(buf, n, "U+%04X", (unsigned)cp);
    else {
        char u[5] = {0};
        nmz_utf8_encode(cp, u);
        snprintf(buf, n, "%s", u);
    }
    return buf;
}

/* the piece of a token's label for its bytes at i (one character, or a byte that is no whole character) into piece;
 * how many bytes it takes */
static size_t token_piece(const unsigned char *b, size_t len, size_t i, int ascii, char piece[8]) {
    uint32_t cp = 0;
    size_t k = nmz__utf8_one(b + i, len - i, &cp);
    if (!k) snprintf(piece, 8, "\\x%02X", (unsigned)b[i]), k = 1;
    else if (cp == ' ') snprintf(piece, 8, "%s", ascii ? "_" : "\xe2\x90\xa3");
    else if (cp == '\n') snprintf(piece, 8, "%s", ascii ? "\\n" : "\xe2\x8f\x8e");
    else if (cp == '\t') snprintf(piece, 8, "\\t");
    else if (cp < 0x20 || cp == 0x7f) snprintf(piece, 8, "\\x%02X", (unsigned)cp);
    else if (cp >= 0x80 && ascii) snprintf(piece, 8, ".");
    else memcpy(piece, b + i, k), piece[k] = '\0';
    return k;
}

const char *nmz__unit_label(const nmz__units *u, int id, int ascii, char *buf, size_t n) {
    const unsigned char *b = NULL;
    size_t len = 0, i = 0, w = 0;
    if (!n) return buf;
    buf[0] = '\0';
    if (u->v && id >= 0 && id < u->v->size) return nmz__char_label(u->v->codepoints[id], ascii, buf, n);
    if (u->bpe) b = nmz_bpe_token(u->bpe, id, &len);
    if (!b) {
        snprintf(buf, n, "#%d", id);
        return buf;
    }
    while (i < len) {
        char piece[8];
        size_t m;
        i += token_piece(b, len, i, ascii, piece);
        if (w + (m = strlen(piece)) >= n) break; /* the buffer is full: cut there */
        memcpy(buf + w, piece, m + 1);
        w += m;
    }
    return buf;
}

size_t nmz__unit_label_size(const nmz__units *u, int id, int ascii) {
    const unsigned char *b = NULL;
    size_t len = 0, i = 0, w = 1;
    char piece[16];
    if (u->v && id >= 0 && id < u->v->size) return strlen(nmz__char_label(u->v->codepoints[id], ascii, piece, sizeof piece)) + 1;
    if (u->bpe) b = nmz_bpe_token(u->bpe, id, &len);
    if (!b) return (size_t)snprintf(piece, sizeof piece, "#%d", id) + 1; /* (an int: at most 12 bytes) */
    while (i < len) {
        i += token_piece(b, len, i, ascii, piece);
        w += strlen(piece);
    }
    return w;
}

/* a separator: white space, ASCII punctuation (an apostrophe is part of a word), Arabic punctuation, guillemets */
static int is_sep(uint32_t cp) {
    return cp == ' ' || cp == '\n' || cp == '\t' ||
           (cp < 0x80 && cp > 0x20 &&
            !((cp >= '0' && cp <= '9') || (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z') || cp == '\'')) ||
           cp == 0x060C || cp == 0x061B || cp == 0x061F || cp == 0x06D4 || cp == 0xAB || cp == 0xBB;
}

/* each code point of token id (a byte that is no whole character: 0xFFFFFFFF) until fn says stop */
static int token_all(const nmz__units *u, int id, int (*fn)(uint32_t cp)) {
    size_t len = 0, i = 0;
    const unsigned char *b = nmz_bpe_token(u->bpe, id, &len);
    if (!b || !len) return 0;
    while (i < len) {
        uint32_t cp = 0xFFFFFFFFu;
        size_t k = nmz__utf8_one(b + i, len - i, &cp);
        if (!fn(cp)) return 0;
        i += k ? k : 1;
    }
    return 1;
}

int nmz__unit_is_sep(const nmz__units *u, int id) {
    if (u->v) return id >= 0 && id < u->v->size && is_sep(u->v->codepoints[id]);
    return u->bpe && token_all(u, id, is_sep);
}

int nmz__unit_starts_word(const nmz__units *u, int id) {
    size_t len = 0;
    const unsigned char *b = u->bpe ? nmz_bpe_token(u->bpe, id, &len) : NULL;
    return b && len > 1 && (b[0] == ' ' || b[0] == '\n' || b[0] == '\t') && !nmz__unit_is_sep(u, id);
}

nmz_status nmz_net_encode(const nmz_net *net, const char *text, size_t n, int **ids, int64_t *n_ids, uint32_t *bad) {
    nmz__units u = nmz__net_units(net);
    size_t m = 0;
    nmz_status s;
    if (ids) *ids = NULL;
    if (n_ids) *n_ids = 0;
    if (bad) *bad = 0;
    if (u.v) return nmz_vocab_encode(u.v, text, n, ids, n_ids, bad);
    if (!u.bpe || (!text && n) || !ids || !n_ids)
        return nmz__fail(NMZ_ERR_ARG, "nmz_net_encode: a text model and a text are needed");
    if ((s = nmz_bpe_encode(u.bpe, text ? text : "", n, 0, ids, &m)) != NMZ_OK) return s;
    *n_ids = (int64_t)m;
    return NMZ_OK;
}

const char *nmz_net_unit_label(const nmz_net *net, int id, int ascii, char *buf, size_t n) {
    nmz__units u = nmz__net_units(net);
    return buf && n ? nmz__unit_label(&u, id, ascii, buf, n) : buf;
}

size_t nmz_net_unit_label_size(const nmz_net *net, int id, int ascii) {
    nmz__units u = nmz__net_units(net);
    return nmz__unit_label_size(&u, id, ascii);
}

size_t nmz_net_unit_bytes(const nmz_net *net, int id, void *buf, size_t n) {
    nmz__units u = nmz__net_units(net);
    const unsigned char *b = NULL;
    char c[5] = {0};
    size_t len = 0;
    if (u.v && id >= 0 && id < u.v->size) {
        len = (size_t)nmz_utf8_encode(u.v->codepoints[id], c);
        b = (const unsigned char *)c;
    } else if (u.bpe) {
        b = nmz_bpe_token(u.bpe, id, &len);
    }
    if (!b) return 0;
    if (buf && n) memcpy(buf, b, len < n ? len : n);
    return len;
}

int nmz_net_end_unit(const nmz_net *net) {
    nmz__units u = nmz__net_units(net);
    if (u.bpe) return nmz_bpe_special_count(u.bpe) > 0 ? nmz_bpe_special_id(u.bpe, 0) : nmz_bpe_find(u.bpe, "\n");
    return u.v ? nmz_vocab_index(u.v, '\n') : -1;
}

const char *nmz_net_unit_name(const nmz_net *net, int plural) {
    nmz__units u = nmz__net_units(net);
    return nmz__units_count(&u) ? nmz__units_noun(&u, plural) : "";
}

int nmz_net_unit_count(const nmz_net *net) {
    nmz__units u = nmz__net_units(net);
    return nmz__units_count(&u);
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

/* a statistics view's passes, checked before the first: forward passes of `steps` positions of one stream, traced
 * (the view reads its events as they come), its input on the host; the state carried from pass to pass (carry) */
static nmz_status view_check(nmz_net *net, int64_t steps, int carry) {
    nmz__pass ps;
    nmz_status s;
    if ((s = nmz_net_build(net)) != NMZ_OK) return s;
    memset(&ps, 0, sizeof ps);
    ps.rows = 1;
    ps.steps = steps;
    ps.optimizer = -1;
    ps.carry = carry;
    ps.traced = 1;
    ps.host = (size_t)steps * sizeof(float);
    return nmz__view_check(net, &ps, 1, "a view's passes (the model's activations and the layers' buffers)");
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
    int i, k;
    int64_t T, G, t, j;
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
                double v = g->data[t * G + k * a->units + j];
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

nmz_status nmz_net_gate_stats(nmz_net *net, const int *ids, int64_t n, nmz_gate_stats *out) {
    nmz_tensor x = NMZ_TENSOR_EMPTY;
    saved_trace sv;
    gate_ctx ctx;
    nmz_status s = NMZ_OK;
    int i, count = 0;
    int64_t pos;
    if (!out) return nmz__fail(NMZ_ERR_ARG, "nmz_net_gate_stats: bad arguments");
    memset(out, 0, sizeof *out);
    if (!net || !ids || n < 1) return nmz__fail(NMZ_ERR_ARG, "nmz_net_gate_stats: bad arguments (an empty text?)");
    if (!nmz_net_unit_name(net, 0)[0] || !nmz_net_is_sequence(net))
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
    if ((s = view_check(net, n < GATE_CHUNK ? n : GATE_CHUNK, 1)) != NMZ_OK) {
        nmz_gate_stats_free(out);
        return s;
    }
    save_trace(net, &sv);
    nmz_net_reset_state(net);
    nmz_net_set_carry(net, 1); /* one stream: the state runs through the chunks */
    nmz_net_set_trace(net, gate_trace, &ctx);
    for (pos = 0; pos < n && s == NMZ_OK; pos += GATE_CHUNK) {
        int64_t len = n - pos < GATE_CHUNK ? n - pos : GATE_CHUNK, shape[2], k;
        shape[0] = 1;
        shape[1] = len;
        if ((s = nmz_tensor_reshape(&x, 2, shape)) != NMZ_OK) break;
        for (k = 0; k < len; k++) x.data[k] = (float)ids[pos + k];
        s = nmz_net_forward_mode(net, &x, 0, NULL);
    }
    restore_trace(net, &sv);
    nmz__view_done(net);
    nmz_net_reset_state(net);
    nmz_tensor_free(&x);
    if (s != NMZ_OK) nmz_gate_stats_free(out);
    return s;
}

/* -------------------------------------------------------------- attention */

/* key position j belongs to pattern p of query t */
static int in_pattern(int p, const int *ids, int64_t t, int64_t j, int64_t word, int64_t sep) {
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
    nmz__units u;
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
    nmz__units u;
    u.v = v;
    u.bpe = NULL;
    if (!v) return nmz__fail(NMZ_ERR_ARG, "nmz_attn_stats_add: bad arguments");
    return nmz__attn_stats_add_units(s, ev, ids, &u);
}

/* a word starts at a unit that is no separator after a separator (or at the start), or at a token that begins with
 * white space; the last separator before the query, and the current word's start, are patterns of their own */
int nmz__is_attention_event(const nmz_trace_event *ev) {
    return ev && ev->phase == NMZ_TRACE_FORWARD &&
           (!strcmp(ev->layer_type, "attention") || !strcmp(ev->layer_type, "rope_attention"));
}

/* the positions of an attention event that saw one another (its "prefix": an attn=full or attn=prefix layer's) */
static int64_t event_prefix(const nmz_trace_event *ev) {
    int i;
    for (i = 0; i < ev->n_scalars; i++)
        if (!strcmp(ev->scalars[i].name, "prefix")) return (int64_t)ev->scalars[i].value;
    return 0;
}

nmz_status nmz__attn_stats_add_units(nmz_attn_stats *s, const nmz_trace_event *ev, const int *ids, const nmz__units *u) {
    const nmz_tensor *w;
    nmz_attn_layer *a;
    int64_t T, Tk, Tf, b, t, j;
    int H, h, p;
    if (!s || !ev || !ids || !nmz__units_count(u)) return nmz__fail(NMZ_ERR_ARG, "nmz_attn_stats_add: bad arguments");
    if (!nmz__is_attention_event(ev)) return NMZ_OK;
    w = nmz_trace_find(ev, "weights");
    if (!w || w->rank != 4) return NMZ_OK;
    if (w->shape[1] > INT_MAX) return NMZ_OK; /* (a layer's heads are an int) */
    H = (int)w->shape[1];
    T = w->shape[2];
    Tk = w->shape[3];
    if (Tk != T) return NMZ_OK; /* a cached pass: its positions are not the window's */
    if (!(a = attn_layer(s, ev->layer, H))) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    Tf = event_prefix(ev);
    for (b = 0; b < w->shape[0]; b++) {
        const int *id = ids + b * T;
        int64_t word = -1, sep = -1;
        for (t = 0; t < T; t++) {
            const int prev_sep = t > 0 && nmz__unit_is_sep(u, id[t - 1]);
            if (prev_sep) sep = t - 1;
            if (nmz__unit_is_sep(u, id[t])) word = -1; /* a separator is not part of a word */
            else if (t == 0 || prev_sep || nmz__unit_starts_word(u, id[t])) word = t; /* a new word starts here */
            if (t < 2) continue; /* positions 0 and 1 have almost no choice: not counted */
            for (h = 0; h < H; h++) {
                const float *row = w->data + ((b * H + h) * T + t) * Tk;
                const int64_t seen = t + 1 > Tf ? t + 1 : Tf; /* the keys it saw: 0 … max(t, Tf − 1) */
                double e = 0, mx = 0;
                for (j = 0; j < seen; j++) {
                    if (row[j] > 0) e -= row[j] * log(row[j]);
                    if (row[j] > mx) mx = row[j];
                    for (p = 0; p < NMZ_ATTN_PATTERNS; p++)
                        if (in_pattern(p, id, t, j, word, sep)) {
                            a->mass[h * NMZ_ATTN_PATTERNS + p] += row[j];
                            a->base[h * NMZ_ATTN_PATTERNS + p] += 1.0 / (double)seen; /* what uniform attention gives */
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
    int H;
    int64_t T;
    if (c->err != NMZ_OK || !nmz__is_attention_event(ev)) return;
    w = nmz_trace_find(ev, "weights");
    if (!w || w->rank != 4 || w->shape[3] != w->shape[2] || w->shape[1] > INT_MAX) return; /* (heads: an int) */
    H = (int)w->shape[1];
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
            memcpy(c->s->weights, w->data + (size_t)c->want_head * (size_t)T * (size_t)T,
                   (size_t)T * (size_t)T * sizeof(float));
        }
    }
    if (nmz__attn_stats_add_units(c->s, ev, c->ids, &c->u) != NMZ_OK) c->err = NMZ_ERR_NOMEM;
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

nmz_status nmz_net_attention_stats(nmz_net *net, const int *ids, int64_t n, int layer, int head, nmz_attn_stats *out) {
    nmz_tensor x = NMZ_TENSOR_EMPTY;
    saved_trace sv;
    attn_ctx c;
    nmz_status s = NMZ_OK;
    int64_t s0, ctx;
    if (!out) return nmz__fail(NMZ_ERR_ARG, "nmz_net_attention_stats: bad arguments");
    memset(out, 0, sizeof *out);
    memset(&c, 0, sizeof c);
    c.u = nmz__net_units(net);
    if (!net || !nmz__units_count(&c.u) || layer < 0 || layer >= net->n_layers ||
        !nmz_layer_has_attention(net->layers[layer]) || head < 0)
        return nmz__fail(NMZ_ERR_ARG, "attention statistics need a text model and one of its attention layers");
    if (!ids || n < 3) return nmz__fail(NMZ_ERR_ARG, "the text needs at least 3 %s", nmz__units_noun(&c.u, 1));
    c.s = out;
    c.want_layer = layer;
    c.want_head = head;
    ctx = nmz_net_context_length(net);
    out->window = ctx > 0 ? ctx : 256;
    if ((s = view_check(net, n < out->window ? n : out->window, 0)) != NMZ_OK) {
        nmz_attn_stats_free(out);
        return s;
    }
    save_trace(net, &sv);
    nmz_net_set_carry(net, 0);
    nmz_net_set_trace(net, attn_trace, &c);
    for (s0 = 0; s0 < n && s == NMZ_OK && c.err == NMZ_OK; s0 += out->window) { /* windows, each from position 0 */
        int64_t len = n - s0 < out->window ? n - s0 : out->window, shape[2], i;
        if (len < 3) break;
        shape[0] = 1;
        shape[1] = len;
        if ((s = nmz_tensor_reshape(&x, 2, shape)) != NMZ_OK) break;
        for (i = 0; i < len; i++) x.data[i] = (float)ids[s0 + i];
        c.ids = ids + s0;
        s = nmz_net_forward(net, &x, NULL);
    }
    restore_trace(net, &sv);
    nmz__view_done(net);
    nmz_tensor_free(&x);
    if (s == NMZ_OK && c.err != NMZ_OK) s = nmz__fail(c.err, "out of memory");
    if (s != NMZ_OK) nmz_attn_stats_free(out);
    return s;
}
