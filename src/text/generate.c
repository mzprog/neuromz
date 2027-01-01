/* generate.c — sample text from a character-level model.
 *
 * The prime is fed as a sequence (from a zero state), then the model runs
 * one step at a time with its hidden state carried over: each step turns the
 * logits z of the last time step into probabilities
 *     p_k = exp(z_k / τ) / Σ_j exp(z_j / τ)          (τ = temperature)
 * keeps only the top-k (if set), renormalises, and samples the next
 * character with its own PCG32 (seeded by the caller, so a seed gives the
 * same text every time and generation never disturbs the training PRNG).
 *
 * Batches: nmz_net_generate_batch runs `count` independent rows at once
 * (one forward pass per step for all of them). Row r draws from its own
 * PCG32 seeded with seed + r, and every layer computes each row on its own,
 * so row r is exactly what nmz_net_generate with seed + r produces — the
 * output does not depend on the batch size. A row that has finished (end
 * of item, or length reached) leaves the batch: its row of every layer's
 * carried state is removed, so no work is spent on padding.
 *
 * Transformers (nets with attention): the "carried state" is the KV cache
 * of every attention layer plus the position counter of the position
 * encoding, so the same loop feeds one new character per step and each
 * step costs one row of work per layer instead of the whole context. The
 * model can only see `context` positions (its posenc max_len). When the
 * text grows past that, the window slides: the newest context/2 characters
 * are kept, the cache is dropped and they are re-encoded from position 0
 * (one full pass), then single steps continue — positions are absolute, so
 * a cached key cannot simply be shifted to a new position. With no_cache
 * the whole window is recomputed at every step instead; the window rule is
 * the same, so the text is bit-identical (tested).
 *
 * A long prime (or window) goes in blocks of GEN_BLOCK positions, each
 * against the state the ones before it left (the cache, a recurrent state):
 * a pass's attention weights then grow with the block times the window,
 * not with the window's square (a 2048-token prompt of SmolLM-135M needed
 * 8 GiB of activations in one pass). With no_cache every pass is one
 * whole window: the reference the blocks are tested against. */
#include "internal.h"

#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* the prime's bytes: prime_n of them, or its strlen when prime_n is 0 (round 6c: a prime may hold a zero byte) */
static size_t prime_len(const nmz_gen_opts *o) { return !o->prime ? 0 : o->prime_n ? o->prime_n : strlen(o->prime); }

nmz_gen_opts nmz_gen_defaults(void) {
    nmz_gen_opts o;
    o.prime = NULL;
    o.prime_n = 0;
    o.length = 200;
    o.temperature = 1.0f;
    o.top_k = 0;
    o.seed = 1;
    o.stop_at_end = 0;
    o.context = 0;
    o.no_cache = 0;
    o.stop = NULL;
    o.top_p = 0.0f;
    o.stops = NULL;
    o.n_stops = 0;
    o.repetition_penalty = 1.0f;
    o.on_text = NULL;
    o.user = NULL;
    o.on_step = NULL;
    o.image = NULL;
    return o;
}

nmz_status nmz_net_generate_check(const nmz_net *net) {
    int i;
    if (!net) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    if ((!net->vocab && !net->bpe) || !nmz_net_is_sequence(net) || net->n_layers < 1 ||
        !(net->layers[0]->ops->flags & NMZ_LAYER_DISCRETE_INPUT))
        return nmz__fail(NMZ_ERR_STATE, "generation needs a text model (embedding input and a vocabulary or tokenizer)");
    if (net->diffusion || nmz_net_image_output(net, NULL, NULL, NULL))
        return nmz__fail(NMZ_ERR_STATE, "the model writes an image (nmz_net_diffuse), not text");
    if (net->layers[0]->ops == &nmz__join_ops && !nmz_net_image_input(net, NULL, NULL, NULL, NULL))
        return nmz__fail(NMZ_ERR_STATE, "generation writes the text after an image: join( image ... + text ... )");
    for (i = 0; i < net->n_layers; i++)
        if (nmz_layer_attention_mode(net->layers[i]) == NMZ_ATTN_FULL)
            return nmz__fail(NMZ_ERR_STATE, "the model has attn=full blocks: each position sees the later ones, so "
                                                  "it cannot write text one position at a time");
    return NMZ_OK;
}

int64_t nmz_gen_window(const nmz_net *net, const nmz_gen_opts *opts) {
    int i, attn = 0, *ids = NULL;
    int64_t L, need, np = 1; /* no prime: one token (the end of a text) starts it */
    if (!net || !opts || nmz_net_image_input(net, NULL, NULL, NULL, NULL)) return 0; /* (a text after an image: never) */
    for (i = 0; i < net->n_layers; i++) attn |= nmz_layer_has_attention(net->layers[i]);
    L = opts->context > 0 ? opts->context : nmz_net_context_length(net);
    if (!attn || L <= 0) return 0;
    if (prime_len(opts) && nmz_net_encode(net, opts->prime, prime_len(opts), &ids, &np, NULL) != NMZ_OK)
        np = 1; /* a prime the model refuses: generation says so */
    free(ids);
    need = nmz__add64(np > 0 ? np : 1, opts->length > 0 ? opts->length : 0); /* (-1: past int64_t) */
    return need < 0 || need > L ? L : 0;
}

/* logits of the last time step of row r of the last forward (softmax
 * input if the net ends in softmax, else the outputs themselves) */
static const float *last_logits(const nmz_net *net, int64_t r, int64_t *V) {
    const nmz_tensor *z = nmz__net_fused_ce_possible(net) ? &net->acts[net->n_layers - 1] : &net->acts[net->n_layers];
    int64_t T = z->shape[1];
    *V = z->shape[2];
    return nmz__hr(z) + ((size_t)r * (size_t)T + (size_t)(T - 1)) * (size_t)*V; /* from the device, if there */
}

int nmz__sample_next(const float *z, int V, double temperature, int top_k, nmz_rng *rng, double *probs) {
    double mx = -HUGE_VAL, sum = 0.0, u, acc = 0.0;
    int k;
    for (k = 0; k < V; k++)
        if (z[k] > mx) mx = z[k];
    for (k = 0; k < V; k++) sum += probs[k] = exp(((double)z[k] - mx) / temperature);
    if (top_k > 0 && top_k < V) {
        /* threshold = the top_k-th largest probability (ties at it are kept) */
        double *sorted = malloc((size_t)V * sizeof *sorted), thr;
        int i, j;
        if (!sorted) /* (never a sample of another kind instead) */
            return nmz__fail(NMZ_ERR_NOMEM, "out of memory for top-k sampling (%d probabilities)", V), -1;
        {
            memcpy(sorted, probs, (size_t)V * sizeof *sorted);
            for (i = 0; i < top_k; i++) { /* partial selection sort, V is small */
                int best = i;
                for (j = i + 1; j < V; j++)
                    if (sorted[j] > sorted[best]) best = j;
                thr = sorted[best];
                sorted[best] = sorted[i];
                sorted[i] = thr;
            }
            thr = sorted[top_k - 1];
            free(sorted);
            sum = 0.0;
            for (k = 0; k < V; k++) {
                if (probs[k] < thr) probs[k] = 0.0;
                sum += probs[k];
            }
        }
    }
    for (k = 0; k < V; k++) probs[k] /= sum;
    u = nmz_rng_uniform(rng);
    for (k = 0; k < V; k++) {
        acc += probs[k];
        if (u < acc) return k;
    }
    for (k = V - 1; k > 0 && probs[k] == 0.0; k--) {
    }
    return k; /* rounding: the last character with non-zero probability */
}

/* Keep only the streams keep[0..n) (old row numbers, ascending) in every
 * layer's carried state. A state tensor holds one row per stream ([B, ...]),
 * so this works for any recurrent layer without knowing it. */
static void compact_states(nmz_net *net, int B, const int *keep, int n) {
    int i, k;
    for (i = 0; i < net->n_layers; i++) {
        nmz_layer *l = net->layers[i];
        nmz_tensor *st = l->ops->state ? l->ops->state(l) : NULL;
        size_t per;
        int64_t shape[NMZ_MAX_RANK];
        float *d;
        if (!st || st->size == 0 || st->rank < 1 || st->shape[0] != B) continue;
        per = st->size / (size_t)B;
        d = nmz__hu(st); /* on the host (a device copy follows when next needed) */
        for (k = 0; k < n; k++)
            if (keep[k] != k) memmove(d + (size_t)k * per, d + (size_t)keep[k] * per, per * sizeof(float));
        memcpy(shape, st->shape, sizeof shape);
        shape[0] = n;
        nmz_tensor_reshape(st, st->rank, shape); /* smaller: keeps the data */
    }
}

/* one growing UTF-8 output per row */
typedef struct gen_row {
    char *buf;
    size_t len, cap, made;
    size_t emitted; /* bytes already streamed (on_text) */
    int done;
    nmz_rng rng;
} gen_row;

static nmz_status row_append_bytes(gen_row *g, const void *p, size_t nb) {
    if (g->len + nb + 1 > g->cap) {
        size_t cap = g->cap ? g->cap * 2 : 64;
        char *q;
        while (cap < g->len + nb + 1) cap *= 2;
        if (!(q = realloc(g->buf, cap))) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        g->buf = q;
        g->cap = cap;
    }
    if (nb) memcpy(g->buf + g->len, p, nb);
    g->len += nb;
    g->buf[g->len] = '\0';
    g->made++;
    return NMZ_OK;
}

static nmz_status row_append(gen_row *g, uint32_t cp) {
    char u[5];
    int nb = nmz_utf8_encode(cp, u);
    return row_append_bytes(g, u, (size_t)nb);
}

/* ------------------------------------------- sampling: top-p and the penalty */

typedef struct gen_pair {
    double p;
    int k;
} gen_pair;

/* most likely first; equal probabilities: the lower token id first (a fixed order) */
static int pair_cmp(const void *a, const void *b) {
    const gen_pair *x = a, *y = b;
    if (x->p > y->p) return -1;
    if (x->p < y->p) return 1;
    return (x->k > y->k) - (x->k < y->k);
}

/* The next token. With neither top-p nor the penalty this is nmz__sample_next, unchanged (the same bits).
 * Otherwise:
 *   penalty (CTRL, Keskar et al. 2019): z_k / r if z_k > 0, z_k · r if not, for every token already in the
 *   text (seen[k]); then p_k = exp((z_k − max) / τ), top-k as before; then top-p (Holtzman et al. 2020): the
 *   most likely tokens, in that order, until their mass reaches top_p of the total (the token that crosses
 *   it is kept); the rest are 0; then normalised and sampled with one uniform draw over the ids in order. */
static int sample_token(const float *z, int V, const nmz_gen_opts *o, const unsigned char *seen, nmz_rng *rng,
                        double *probs, gen_pair *pairs) {
    const int nucleus = o->top_p > 0.0f && o->top_p < 1.0f, penal = seen && o->repetition_penalty > 1.0f;
    double mx = -HUGE_VAL, sum = 0.0, u, acc = 0.0;
    int k;
    if (!nucleus && !penal) return nmz__sample_next(z, V, o->temperature, o->top_k, rng, probs);
    for (k = 0; k < V; k++) {
        double zk = z[k];
        if (penal && seen[k]) zk = zk > 0.0 ? zk / (double)o->repetition_penalty : zk * (double)o->repetition_penalty;
        probs[k] = zk;
        if (zk > mx) mx = zk;
    }
    for (k = 0; k < V; k++) sum += probs[k] = exp((probs[k] - mx) / (double)o->temperature);
    if (o->top_k > 0 && o->top_k < V) { /* the top_k-th largest probability: ties at it are kept */
        double thr;
        for (k = 0; k < V; k++) {
            pairs[k].p = probs[k];
            pairs[k].k = k;
        }
        qsort(pairs, (size_t)V, sizeof *pairs, pair_cmp);
        thr = pairs[o->top_k - 1].p;
        sum = 0.0;
        for (k = 0; k < V; k++) {
            if (probs[k] < thr) probs[k] = 0.0;
            sum += probs[k];
        }
    }
    if (nucleus) {
        double want = (double)o->top_p * sum, mass = 0.0;
        int n = 0, i;
        for (k = 0; k < V; k++)
            if (probs[k] > 0.0) {
                pairs[n].p = probs[k];
                pairs[n++].k = k;
            }
        qsort(pairs, (size_t)n, sizeof *pairs, pair_cmp);
        for (i = 0; i < n && mass < want; i++) mass += pairs[i].p;
        for (; i < n; i++) probs[pairs[i].k] = 0.0; /* outside the nucleus */
        sum = 0.0;
        for (k = 0; k < V; k++) sum += probs[k];
    }
    for (k = 0; k < V; k++) probs[k] /= sum;
    u = nmz_rng_uniform(rng);
    for (k = 0; k < V; k++) {
        acc += probs[k];
        if (u < acc) return k;
    }
    for (k = V - 1; k > 0 && probs[k] == 0.0; k--) {
    }
    return k;
}

int nmz__sample_token(const float *z, int V, const nmz_gen_opts *o, const unsigned char *seen, nmz_rng *rng,
                      double *probs) { /* for tests: the same as the generator's, with its own scratch */
    gen_pair *pairs = malloc((size_t)V * sizeof *pairs);
    int k;
    if (!pairs) return nmz__fail(NMZ_ERR_NOMEM, "out of memory for sampling (%d probabilities)", V), -1;
    k = sample_token(z, V, o, seen, rng, probs, pairs);
    free(pairs);
    return k;
}

/* ------------------------------------------------------- stop texts and streaming */

/* the stop texts: opts->stop and opts->stops[0..n_stops) (empty ones ignored), as many as there are */
typedef struct stops {
    const char **s;
    size_t *len;
    int n;
} stops;

/* the earliest stop text that the newest `added` bytes complete: cut there, 1 = found */
static int row_stop(gen_row *g, const stops *st, size_t added) {
    size_t best = (size_t)-1, i;
    int j;
    for (j = 0; j < st->n; j++) {
        size_t sl = st->len[j], from;
        if (g->len < sl) continue;
        from = g->len >= sl + added ? g->len - sl - added + 1 : 0;
        for (i = from; i + sl <= g->len && i < best; i++)
            if (!memcmp(g->buf + i, st->s[j], sl)) {
                best = i;
                break;
            }
    }
    if (best == (size_t)-1) return 0;
    g->len = best;
    g->buf[best] = '\0';
    return 1;
}

/* how many bytes at the end could still begin a stop text: they wait before being streamed */
static size_t stop_holdback(const gen_row *g, const stops *st) {
    size_t hold = 0, l;
    int j;
    for (j = 0; j < st->n; j++)
        for (l = st->len[j] - 1 < g->len ? st->len[j] - 1 : g->len; l > hold; l--)
            if (!memcmp(g->buf + g->len - l, st->s[j], l)) {
                hold = l;
                break;
            }
    return hold;
}

/* the bytes now final to on_text (all of them when the row is done); non-zero: the caller stops */
static int stream_out(gen_row *g, const nmz_gen_opts *o, const stops *st) {
    size_t upto;
    if (!o->on_text) return 0;
    upto = g->done ? g->len : g->len - stop_holdback(g, st);
    if (upto > g->emitted) {
        int r = o->on_text(o->user, g->buf + g->emitted, upto - g->emitted);
        g->emitted = upto;
        return r;
    }
    return 0;
}

/* ----------------------------------------------- sessions: the KV cache kept */

struct nmz_gen_session {
    nmz_net *net;
    int *ids; /* the tokens whose keys and values are in the cache, from position 0 */
    int64_t n, cap, reused;
    int valid;
    int64_t step, opt_t; /* the net's counters when the cache was left: weights changed since = no reuse */
};

/* 1: every carried state of the net is a KV cache of n positions (attention) or a position counter at n,
 * with at least one KV cache: such a cache can be cut back to any prefix */
/* positions in one pass while the prime or a window goes in */
#define GEN_BLOCK 512

/* positions from … to − 1 of rows ids + map[k]·stride (map NULL: row k) into the net, in blocks of at most block
 * positions, each carrying the state of the one before; x holds the last block, whose outputs are the net's. From
 * position 0, the npre values pre (a join's image) go first in every row */
static nmz_status feed(nmz_net *net, nmz_tensor *x, int rows, const int *map, const int *ids, size_t stride, int64_t from,
                       int64_t to, int64_t block, const float *pre, int64_t npre) {
    nmz_status s = NMZ_OK;
    int64_t at, n, j, shape[2];
    int k;
    for (at = from; at < to && s == NMZ_OK; at += n) {
        int64_t p = at == 0 ? npre : 0;
        n = to - at < block ? to - at : block;
        shape[0] = rows;
        shape[1] = p + n;
        if ((s = nmz_tensor_reshape(x, 2, shape)) != NMZ_OK) return s;
        for (k = 0; k < rows; k++) {
            const int *row = ids + (size_t)(map ? map[k] : k) * stride + (size_t)at;
            float *xr = x->data + (size_t)k * (size_t)(p + n);
            if (p) memcpy(xr, pre, (size_t)p * sizeof *xr);
            for (j = 0; j < n; j++) xr[p + j] = (float)row[j];
        }
        s = nmz__net_forward(net, x, 0, NULL);
    }
    return s;
}

static int cache_is(nmz_net *net, int64_t n) {
    int i, kv = 0;
    for (i = 0; i < net->n_layers; i++) {
        nmz_layer *l = net->layers[i];
        nmz_tensor *st = l->ops->state ? l->ops->state(l) : NULL;
        if (!st) continue;
        if (nmz_layer_has_attention(l)) {
            if (st->rank != 3 || st->shape[0] != 1 || st->shape[1] != n) return 0;
            kv = 1;
        } else if (l->ops == &nmz__posenc_ops) {
            if (st->size != 2 || NMZ__CPOS(nmz__hr(st))[0] != n) return 0; /* (a position: two floats) */
        } else if (st->size) {
            return 0; /* a recurrent layer's state cannot be cut back */
        }
    }
    return kv;
}

/* every KV cache cut to its first m positions, every position counter set to m */
static void cache_cut(nmz_net *net, int64_t m) {
    int i;
    for (i = 0; i < net->n_layers; i++) {
        nmz_layer *l = net->layers[i];
        nmz_tensor *st = l->ops->state ? l->ops->state(l) : NULL;
        if (!st || !st->size) continue;
        if (nmz_layer_has_attention(l)) {
            int64_t shape[3];
            shape[0] = 1;
            shape[1] = m;
            shape[2] = st->shape[2];
            nmz_tensor_reshape(st, 3, shape); /* smaller: the first m positions stay where they are */
        } else if (l->ops == &nmz__posenc_ops) {
            NMZ__POS(nmz__hu(st))[0] = m;
        }
    }
}

nmz_status nmz_gen_session_new(nmz_net *net, nmz_gen_session **out) {
    nmz_gen_session *g;
    if (!net || !out) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    if (!(g = calloc(1, sizeof *g))) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    g->net = net;
    *out = g;
    return NMZ_OK;
}

void nmz_gen_session_reset(nmz_gen_session *g) {
    if (!g) return;
    if (g->valid) nmz_net_reset_state(g->net);
    g->valid = 0;
    g->n = 0;
}

int64_t nmz_gen_session_reused(const nmz_gen_session *g) { return g ? g->reused : 0; }

int64_t nmz_gen_session_cached(const nmz_gen_session *g) { return g && g->valid ? g->n : 0; }

void nmz_gen_session_free(nmz_gen_session *g) {
    if (!g) return;
    nmz_gen_session_reset(g);
    free(g->ids);
    free(g);
}

static nmz_status gen_run(nmz_net *net, const nmz_gen_opts *opts, int count, char **outs, size_t *n_chars,
                          size_t *n_bytes, nmz_gen_session *ss);

nmz_status nmz_gen_session_generate(nmz_gen_session *g, const nmz_gen_opts *opts, char **out, size_t *n_chars) {
    return nmz_gen_session_generate_n(g, opts, out, n_chars, NULL);
}

nmz_status nmz_gen_session_generate_n(nmz_gen_session *g, const nmz_gen_opts *opts, char **out, size_t *n_chars,
                                      size_t *n_bytes) {
    if (n_bytes) *n_bytes = 0;
    if (!g || !out) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    return gen_run(g->net, opts, 1, out, n_chars, n_bytes, g);
}

/* ---------------------------------------------------------------- the generator */

nmz_status nmz_net_generate_batch(nmz_net *net, const nmz_gen_opts *opts, int count, char **outs, size_t *n_chars) {
    return gen_run(net, opts, count, outs, n_chars, NULL, NULL);
}

nmz_status nmz_net_generate_batch_n(nmz_net *net, const nmz_gen_opts *opts, int count, char **outs, size_t *n_chars,
                                    size_t *n_bytes) {
    return gen_run(net, opts, count, outs, n_chars, n_bytes, NULL);
}

static nmz_status gen_run(nmz_net *net, const nmz_gen_opts *opts, int count, char **outs, size_t *n_chars,
                          size_t *n_bytes, nmz_gen_session *ss) {
    nmz_gen_opts o = opts ? *opts : nmz_gen_defaults();
    const nmz_vocab *v;
    const nmz_bpe *bp;
    nmz_tensor x = NMZ_TENSOR_EMPTY;
    nmz_trace_fn saved = NULL;
    uint32_t *pcp = NULL;
    size_t np = 0, bad = 0, i;
    int *ids = NULL, *act = NULL, *keep = NULL, id, end_id, r, n_act, k, VS;
    int attn = 0, full = 0, slid = 0, keep_cache = 0;
    int64_t V, L = 0, K = 0, wlen = 0, reuse = 0, block, npx = 0, ic, ih, iw;
    int *win = NULL; /* Transformers: the last ≤ L ids of every row (row r at win + r·(L+1)) */
    double *probs = NULL;
    gen_pair *pairs = NULL;
    unsigned char *seen = NULL; /* the repetition penalty: the tokens in each row's text (row r at seen + r·VS) */
    gen_row *rows = NULL;
    stops st = {NULL, NULL, 0};
    nmz_status s;
    if (!net || !outs) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    if (count < 1) return nmz__fail(NMZ_ERR_ARG, "count must be >= 1");
    for (r = 0; r < count; r++) outs[r] = NULL;
    if (n_chars)
        for (r = 0; r < count; r++) n_chars[r] = 0;
    if (n_bytes)
        for (r = 0; r < count; r++) n_bytes[r] = 0;
    if (ss) ss->reused = 0;
    v = net->vocab;
    bp = net->bpe;
    if ((s = nmz_net_generate_check(net)) != NMZ_OK) return s;
    VS = bp ? nmz_bpe_size(bp) : v->size;
    if (o.length < 0) return nmz__fail(NMZ_ERR_ARG, "length must be >= 0");
    if (!(o.temperature > 0.0f) || !isfinite(o.temperature)) return nmz__fail(NMZ_ERR_ARG, "temperature must be > 0");
    if (o.top_k < 0) return nmz__fail(NMZ_ERR_ARG, "top-k must be >= 0");
    if (!(o.top_p >= 0.0f && o.top_p <= 1.0f)) return nmz__fail(NMZ_ERR_ARG, "top-p must be in 0..1 (0 or 1: off)");
    if (!(o.repetition_penalty == 0.0f || (o.repetition_penalty >= 1.0f && isfinite(o.repetition_penalty))))
        return nmz__fail(NMZ_ERR_ARG, "the repetition penalty must be 1 or more (1: off)"); /* (no top: 2.3.0; 100 before) */
    if (o.n_stops < 0 || (o.n_stops && !o.stops)) return nmz__fail(NMZ_ERR_ARG, "n_stops must be >= 0, with stops set");
    if (o.on_text && count != 1) return nmz__fail(NMZ_ERR_ARG, "streaming (on_text) is for one text at a time");
    if ((s = nmz_net_build(net)) != NMZ_OK) return s;
    if (nmz_net_image_input(net, &ic, &ih, &iw, NULL) != !!o.image)
        return nmz__fail(NMZ_ERR_ARG, o.image ? "the model reads no image (it is not a join( image ... + text ... ))"
                                              : "the model writes text about an image: give one (generate --image FILE)");
    if (o.image) { /* the text after it starts at a text's start, ends at its end */
        npx = ic * ih * iw;
        o.stop_at_end = 1;
    }
    for (i = 0; i < (size_t)net->n_layers; i++) attn |= nmz_layer_has_attention(net->layers[i]);
    if (o.context < 0) return nmz__fail(NMZ_ERR_ARG, "context must be >= 0");
    if (attn) {
        int64_t model = nmz_net_context_length(net);
        if (o.context > 0 && model > 0 && o.context > model)
            return nmz__fail(NMZ_ERR_ARG, "context %" PRId64 " is longer than the model's context window (%" PRId64 " positions)", o.context,
                             model);
        L = o.context > 0 ? o.context : model;
    }
    if (bp) { /* BPE: the prime's tokens; the end of a text is the first special token */
        size_t nt = 0;
        int *pt = NULL;
        end_id = nmz_bpe_special_count(bp) > 0 ? nmz_bpe_special_id(bp, 0) : -1;
        if (prime_len(&o) && (s = nmz_bpe_encode(bp, o.prime, prime_len(&o), 1, &pt, &nt)) != NMZ_OK) return s;
        if (nt == 0 || (npx && end_id >= 0 && pt[0] != end_id)) { /* (after an image: a text's start first) */
            int *q = malloc((nt + 1) * sizeof *q);
            if (!q) {
                free(pt);
                return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
            }
            q[0] = end_id >= 0 ? end_id : nmz_bpe_find(bp, "\n");
            if (nt) memcpy(q + 1, pt, nt * sizeof *q);
            free(pt);
            pt = q;
            nt++;
        }
        np = nt;
        ids = np <= SIZE_MAX / sizeof *ids / (size_t)count ? malloc(np * (size_t)count * sizeof *ids) : NULL;
        if (!ids) {
            free(pt);
            return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        }
        memcpy(ids, pt, np * sizeof *ids);
        free(pt);
        goto primed;
    }
    end_id = nmz_vocab_index(v, '\n');
    /* prime → ids (normalised like the training text, e.g. tashkeel stripped) */
    if (prime_len(&o)) {
        if ((s = nmz_utf8_decode(o.prime, prime_len(&o), &pcp, &np, &bad)) != NMZ_OK) return s;
        np = nmz_text_normalize(pcp, np, v->normalize);
        if (npx && np && pcp[0] != '\n') { /* after an image: a text's start first */
            uint32_t *q = realloc(pcp, (np + 1) * sizeof *q);
            if (!q) {
                free(pcp);
                return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
            }
            pcp = q;
            memmove(pcp + 1, pcp, np * sizeof *pcp);
            pcp[0] = '\n';
            np++;
        }
    }
    if (np == 0) {
        /* default: the end-of-item / newline token, else the most frequent character */
        int best = 0;
        for (id = 1; id < v->size; id++)
            if (v->counts[id] > v->counts[best]) best = id;
        free(pcp);
        pcp = malloc(sizeof *pcp);
        if (!pcp) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        pcp[0] = end_id >= 0 ? '\n' : v->codepoints[best];
        np = 1;
    }
    ids = np <= SIZE_MAX / sizeof *ids / (size_t)count ? malloc(np * (size_t)count * sizeof *ids) : NULL;
primed:
    st.s = malloc(((size_t)o.n_stops + 1) * sizeof *st.s);
    st.len = malloc(((size_t)o.n_stops + 1) * sizeof *st.len);
    if (st.s && st.len) {
        if (o.stop && *o.stop) st.s[st.n++] = o.stop;
        for (k = 0; k < o.n_stops; k++)
            if (o.stops[k] && *o.stops[k]) st.s[st.n++] = o.stops[k];
        for (k = 0; k < st.n; k++) st.len[k] = strlen(st.s[k]);
    }
    probs = malloc((size_t)VS * sizeof *probs);
    pairs = malloc((size_t)VS * sizeof *pairs);
    rows = calloc((size_t)count, sizeof *rows);
    act = malloc((size_t)count * sizeof *act);
    keep = malloc((size_t)count * sizeof *keep);
    if (o.repetition_penalty > 1.0f) seen = calloc((size_t)count * (size_t)VS, 1);
    if (!ids || !st.s || !st.len || !probs || !pairs || !rows || !act || !keep || (o.repetition_penalty > 1.0f && !seen)) {
        s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        goto done;
    }
    for (i = 0; !bp && i < np; i++) {
        ids[i] = nmz_vocab_index(v, pcp[i]);
        if (ids[i] < 0) {
            char u[5];
            nmz_utf8_encode(pcp[i], u);
            s = nmz__fail(NMZ_ERR_ARG, "the prime contains '%s' (U+%04X), which is not in the model's vocabulary", u,
                          (unsigned)pcp[i]);
            goto done;
        }
    }
    for (r = 1; r < count; r++) memcpy(ids + (size_t)r * np, ids, np * sizeof *ids); /* every row: same prime */
    if (seen)
        for (r = 0; r < count; r++)
            for (i = 0; i < np; i++) seen[(size_t)r * (size_t)VS + (size_t)ids[i]] = 1; /* the prime is part of the text */
    if (npx && L > 0) { /* after an image: the text ends at the model's text length at the latest (as it trained) */
        if (np >= (size_t)L) {
            s = nmz__fail(NMZ_ERR_ARG, "the text (%zu positions with its start) fills the model's text length (%" PRId64 ")", np, L);
            goto done;
        }
        if ((size_t)o.length > (size_t)L - np) o.length = (int64_t)((size_t)L - np);
    }
    if (attn) {
        /* no window of its own: the whole text (past int64_t's positions, which no memory holds, the text slides) */
        if (L == 0) {
            int64_t all = nmz__add64((int64_t)np, o.length);
            L = all >= 0 && all < INT64_MAX ? all : INT64_MAX - 1;
        }
        K = L / 2 > 0 ? L / 2 : 1;
        win = (size_t)L + 1 <= SIZE_MAX / sizeof *win / (size_t)count
                  ? malloc((size_t)count * ((size_t)L + 1) * sizeof *win)
                  : NULL;
        if (!win) {
            s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
            goto done;
        }
        /* the prime fills the window; a prime longer than L keeps its newest K characters */
        wlen = np > (size_t)L ? K : (int64_t)np;
        slid = np > (size_t)L;
        for (r = 0; r < count; r++)
            memcpy(win + (size_t)r * (size_t)(L + 1), ids + np - (size_t)wlen, (size_t)wlen * sizeof *win);
    }
    for (r = 0; r < count; r++) { /* row r = what a single run with seed + r would give */
        nmz_rng_seed(&rows[r].rng, o.seed + (uint64_t)r, 0x67656eULL /* "gen" */);
        if ((s = row_append(&rows[r], 0)) != NMZ_OK) goto done; /* allocate, "" */
        rows[r].len = rows[r].made = 0;
        rows[r].buf[0] = '\0';
    }
    /* a session: the longest prefix of this window that the cache already holds is not fed again */
    if (ss && attn && !slid && !o.no_cache && ss->valid && ss->step == net->step && ss->opt_t == net->opt_t &&
        cache_is(net, ss->n)) {
        int64_t m = 0;
        while (m < ss->n && m < wlen && ss->ids[m] == win[m]) m++;
        if (m >= wlen) m = wlen - 1; /* at least one token goes in: its logits pick the next */
        if (m > 0) {
            cache_cut(net, m);
            reuse = m;
            ss->reused = m;
        }
    }
    if (ss) ss->valid = 0; /* until this run ends well */
    saved = net->trace;
    net->trace = NULL;
    if (!reuse) nmz_net_reset_state(net);
    net->carry = 1;
    block = o.no_cache ? INT64_MAX : GEN_BLOCK;
    s = attn ? feed(net, &x, count, NULL, win, (size_t)L + 1, reuse, wlen, block, o.image, npx)
             : feed(net, &x, count, NULL, ids, np, 0, (int64_t)np, block, o.image, npx);
    if (s != NMZ_OK) goto done;
    /* act[k] = the output row of batch row k; finished rows leave the batch */
    n_act = o.length > 0 ? count : 0;
    for (r = 0; r < n_act; r++) act[r] = r;
    while (n_act > 0) {
        int n_keep = 0, cancel = 0;
        if (o.on_step && o.on_step(o.user)) break; /* stopped: each text as it is */
        for (k = 0; k < n_act; k++) {
            gen_row *g = &rows[act[k]];
            const float *z = last_logits(net, k, &V);
            if (V != VS) {
                s = nmz__fail(NMZ_ERR_STATE, "the model has %" PRId64 " outputs but the %s has %d", V, bp ? "tokenizer" : "vocabulary", VS);
                goto done;
            }
            id = sample_token(z, VS, &o, seen ? seen + (size_t)act[k] * (size_t)VS : NULL, &g->rng, probs, pairs);
            if (id < 0) { /* (no memory: the error says so) */
                s = NMZ_ERR_NOMEM;
                goto done;
            }
            if (seen) seen[(size_t)act[k] * (size_t)VS + (size_t)id] = 1;
            if (bp) {
                size_t tl = 0;
                const unsigned char *tb = nmz_bpe_token(bp, id, &tl);
                if (o.stop_at_end && id == end_id) { /* the end of the text: not part of it */
                    g->made++;
                    g->done = 1;
                    cancel |= stream_out(g, &o, &st);
                    continue;
                }
                if ((s = row_append_bytes(g, tb, tl)) != NMZ_OK) goto done;
                if (row_stop(g, &st, tl)) {
                    g->done = 1;
                    cancel |= stream_out(g, &o, &st);
                    continue;
                }
            } else {
                if (npx && id == end_id) { /* after an image: the end of its text, not part of it (as BPE's) */
                    g->made++;
                    g->done = 1;
                    cancel |= stream_out(g, &o, &st);
                    continue;
                }
                if ((s = row_append(g, v->codepoints[id])) != NMZ_OK) goto done;
                if (row_stop(g, &st, 4)) {
                    g->done = 1;
                    cancel |= stream_out(g, &o, &st);
                    continue;
                }
            }
            if (g->made >= (size_t)o.length || (o.stop_at_end && id == end_id)) {
                g->done = 1;
                cancel |= stream_out(g, &o, &st);
                continue;
            }
            if (stream_out(g, &o, &st)) { /* the caller has seen enough */
                g->done = 1;
                cancel = 1;
                continue;
            }
            keep[n_keep] = k;
            x.data[n_keep++] = (float)id; /* the next input of this row (n_keep <= k: safe in place) */
            if (attn) win[(size_t)act[k] * (size_t)(L + 1) + (size_t)wlen] = id;
        }
        (void)cancel;
        if (n_keep == 0) break;
        if (attn) { /* every active row has the same window length */
            wlen++;
            full = o.no_cache;
            if (wlen > L) { /* slide: keep the newest K characters, re-encode them from position 0 */
                for (k = 0; k < n_keep; k++) {
                    int *w = win + (size_t)act[keep[k]] * (size_t)(L + 1);
                    memmove(w, w + wlen - K, (size_t)K * sizeof *w);
                }
                wlen = K;
                full = 1;
                slid = 1;
            }
        }
        if (n_keep < n_act) { /* drop finished rows: no wasted work on them */
            compact_states(net, n_act, keep, n_keep);
            for (k = 0; k < n_keep; k++) act[k] = act[keep[k]];
        }
        n_act = n_keep;
        if (attn && full) { /* the whole window from position 0 (no cache, or after a slide) */
            nmz_net_reset_state(net);
            if ((s = feed(net, &x, n_act, act, win, (size_t)L + 1, 0, wlen, block, o.image, npx)) != NMZ_OK) goto done;
        } else {
            int64_t shape[2];
            shape[0] = n_act;
            shape[1] = 1;
            if ((s = nmz_tensor_reshape(&x, 2, shape)) != NMZ_OK) goto done;
            if ((s = nmz__net_forward(net, &x, 0, NULL)) != NMZ_OK) goto done;
        }
    }
    s = NMZ_OK;
    /* a session keeps the cache of what was fed: the window from position 0 (none after a slide, or with
     * no_cache, where the cache does not hold the text from its start) */
    if (ss && attn && !slid && !o.no_cache && cache_is(net, wlen)) {
        if (wlen > ss->cap) {
            int *q = realloc(ss->ids, (size_t)wlen * sizeof *q);
            if (q) {
                ss->ids = q;
                ss->cap = wlen;
            }
        }
        if (wlen <= ss->cap) {
            memcpy(ss->ids, win, (size_t)wlen * sizeof *win);
            ss->n = wlen;
            ss->valid = 1;
            ss->step = net->step;
            ss->opt_t = net->opt_t;
            keep_cache = 1;
        }
    }
done:
    net->carry = 0;
    if (!keep_cache) nmz_net_reset_state(net);
    if (saved) net->trace = saved;
    net->have_forward = net->have_grads = 0;
    nmz_tensor_free(&x);
    free(pcp);
    free(ids);
    free(act);
    free(keep);
    free(win);
    free(probs);
    free(pairs);
    free(seen);
    free(st.s);
    free(st.len);
    if (rows) {
        for (r = 0; r < count; r++) {
            if (s == NMZ_OK) {
                outs[r] = rows[r].buf;
                if (n_chars) n_chars[r] = rows[r].made;
                if (n_bytes) n_bytes[r] = rows[r].len; /* (round 6b) a byte-level token may be a 0x00 byte */
            } else {
                free(rows[r].buf);
            }
        }
        free(rows);
    }
    return s;
}

nmz_status nmz_net_generate(nmz_net *net, const nmz_gen_opts *opts, char **out, size_t *n_chars) {
    return nmz_net_generate_n(net, opts, out, n_chars, NULL);
}

nmz_status nmz_net_generate_n(nmz_net *net, const nmz_gen_opts *opts, char **out, size_t *n_chars, size_t *n_bytes) {
    if (n_bytes) *n_bytes = 0;
    if (!out) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    return nmz_net_generate_batch_n(net, opts, 1, out, n_chars, n_bytes);
}

/* --------------------------------------------- the next units, one choice at a time (round 6b) */

/* the likeliest first; equal ones: the smaller id first */
static int next_unit_cmp(const void *a, const void *b) {
    const nmz_next_unit *x = (const nmz_next_unit *)a, *y = (const nmz_next_unit *)b;
    if (x->p != y->p) return x->p > y->p ? -1 : 1;
    return (x->id > y->id) - (x->id < y->id);
}

nmz_status nmz_net_next_units(nmz_net *net, const int *ids, int64_t n, int64_t top, nmz_next_unit **out,
                              int64_t *n_out) {
    nmz_tensor x = NMZ_TENSOR_EMPTY;
    nmz_trace_fn saved;
    void *saved_user;
    nmz_next_unit *all = NULL;
    const float *z;
    int64_t V, L = 0, from, i, m;
    int VS, attn = 0, full = 0, saved_carry, k;
    double mx = -HUGE_VAL, sum = 0.0;
    nmz_status s;
    if (out) *out = NULL;
    if (n_out) *n_out = 0;
    if (!net || !out || !n_out || (!ids && n > 0)) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    if (net->n_layers >= 1 && net->layers[0]->ops == &nmz__join_ops)
        return nmz__fail(NMZ_ERR_STATE, "the model writes text about an image: its next units need the image");
    if ((!net->vocab && !net->bpe) || !nmz_net_is_sequence(net) || net->n_layers < 1 ||
        !(net->layers[0]->ops->flags & NMZ_LAYER_DISCRETE_INPUT))
        return nmz__fail(NMZ_ERR_STATE, "the next units need a text model (embedding input and a vocabulary or tokenizer)");
    if (net->diffusion || nmz_net_image_output(net, NULL, NULL, NULL))
        return nmz__fail(NMZ_ERR_STATE, "the model writes an image (nmz_net_diffuse), not text");
    VS = net->bpe ? nmz_bpe_size(net->bpe) : net->vocab->size;
    if (n < 1) return nmz__fail(NMZ_ERR_ARG, "the sequence is empty: the next units follow at least one %s", net->bpe ? "token" : "character");
    if (top < 1) return nmz__fail(NMZ_ERR_ARG, "top must be 1 or more (got %" PRId64 ")", top);
    for (i = 0; i < n; i++)
        if (ids[i] < 0 || ids[i] >= VS)
            return nmz__fail(NMZ_ERR_ARG, "%s %d (at position %" PRId64 ") is not in the model's %s (ids 0 to %d)",
                             net->bpe ? "token" : "character", ids[i], i, net->bpe ? "tokenizer" : "vocabulary", VS - 1);
    if ((s = nmz_net_build(net)) != NMZ_OK) return s;
    for (k = 0; k < net->n_layers; k++) {
        attn |= nmz_layer_has_attention(net->layers[k]);
        full |= nmz_layer_attention_mode(net->layers[k]) == NMZ_ATTN_FULL;
    }
    if (attn) L = nmz_net_context_length(net);
    from = L > 0 && n > L ? n - L : 0; /* the last window the model reads at once, from position 0 */
    saved = net->trace;
    saved_user = net->trace_user;
    saved_carry = net->carry;
    net->trace = NULL;
    nmz_net_reset_state(net);
    /* as generate feeds a prime: blocks carrying the state (the KV cache, a recurrent state); a model whose
     * positions see the later ones (attn=full) reads its window in one pass */
    net->carry = !full;
    s = feed(net, &x, 1, NULL, ids, (size_t)n, from, n, full ? INT64_MAX : GEN_BLOCK, NULL, 0);
    if (s != NMZ_OK) goto done;
    z = last_logits(net, 0, &V);
    if (V != VS) {
        s = nmz__fail(NMZ_ERR_STATE, "the model has %" PRId64 " outputs but the %s has %d", V,
                      net->bpe ? "tokenizer" : "vocabulary", VS);
        goto done;
    }
    if (!(all = malloc((size_t)VS * sizeof *all))) {
        s = nmz__fail(NMZ_ERR_NOMEM, "out of memory for the %d next units", VS);
        goto done;
    }
    /* the probabilities at temperature 1 (generate's softmax), in double */
    for (k = 0; k < VS; k++)
        if (z[k] > mx) mx = z[k];
    for (k = 0; k < VS; k++) sum += all[k].p = exp((double)z[k] - mx);
    for (k = 0; k < VS; k++) {
        all[k].p /= sum;
        all[k].id = k;
    }
    qsort(all, (size_t)VS, sizeof *all, next_unit_cmp);
    m = top < VS ? top : VS;
    if (m < VS) {
        nmz_next_unit *q = realloc(all, (size_t)m * sizeof *q);
        if (q) all = q; /* (a smaller block: kept as it was when realloc fails) */
    }
    *out = all;
    *n_out = m;
    all = NULL;
done:
    free(all);
    nmz_net_reset_state(net);
    net->carry = saved_carry;
    net->trace = saved;
    net->trace_user = saved_user;
    net->have_forward = net->have_grads = 0;
    nmz_tensor_free(&x);
    return s;
}
