/* join.c — several inputs made one sequence: `new join( image 3x64x64 512:patch:k=8 + text 1024 512:embed ) ...`.
 *
 * Every branch is a chain of layers from its own input to a sequence [L, D]; all end at the same width D. A sample
 * is the branches' inputs one after the other in one row (an image's C·H·W values, then the text's ids); the join
 * runs each branch on its part and writes their sequences one after the other, in the order the branches are
 * written:
 *
 *   x = [x_0 | x_1 | ...]  →  y = [f_0(x_0) ; f_1(x_1) ; ...]   [L_0 + L_1 + ..., D]
 *
 * One branch reads a text (an any-length input, its ids); the others have fixed inputs and lengths. The positions
 * before the text are the sequence's prefix (NMZ_LAYER_PREFIX, nmz__layer_prefix): an attn=prefix block after the
 * join lets them see one another.
 *
 * Generating (ctx->carry) the text grows one position at a time: a row's first pass holds its whole input, later
 * passes only the text's next ids. The join's state is its text branch's (the positions it has numbered), so the
 * engine resets and compacts it like any other; an empty state means a row starts again with its other inputs.
 * The fixed branches never carry anything: they run whole, once per row.
 *
 * Parameters are named "b<i>.<j>.<name>" (branch i, part j); trace events of a part reach the net's callback with
 * `detail` = "b<i>.<j>[.<theirs>]". The copies in and out are the backend's, so the join runs where its parts run. */
#include "internal.h"

#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>


typedef struct branch {
    nmz_join_branch spec; /* its input shape and its parts */
    nmz_tensor in, dout;  /* its part of x, of dy */
    nmz_tensor *buf;      /* buf[j] = part j's output */
    nmz_tensor *dbuf;     /* dbuf[j] = ∂L/∂(part j's input) (none for part 0) */
    int64_t in_size, steps; /* a fixed branch: the values it reads per sample, the positions it outputs; 0: text */
    int64_t prefix;         /* its own parts' prefix (an image's squares) */
    int stateful;         /* the part that carries state, or −1 */
} branch;

typedef struct join_layer {
    int n, text;               /* branches; the one that reads the text */
    branch *b;
    int64_t D, prefix;             /* the width; the positions before the text */
    int64_t fixed_in, fixed_steps; /* the fixed branches' values per sample and positions */
    int cont;                  /* the last forward continued its rows' texts (only the text branch ran) */
    char **names;
    int n_names;
    nmz_tensor none;
} join_layer;

static int param_total(const join_layer *j) {
    int i, k, n = 0;
    for (i = 0; i < j->n; i++)
        for (k = 0; k < j->b[i].spec.n_layers; k++) n += j->b[i].spec.layers[k]->ops->param_count(j->b[i].spec.layers[k]);
    return n;
}

static void free_names(join_layer *j) {
    int i;
    for (i = 0; j->names && i < j->n_names; i++) free(j->names[i]);
    free(j->names);
    j->names = NULL;
    j->n_names = 0;
}

static nmz_status build_names(join_layer *j) {
    int total = param_total(j), i, k, p, at = 0;
    free_names(j);
    if (!total) return NMZ_OK;
    if (!(j->names = calloc((size_t)total, sizeof *j->names))) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    j->n_names = total;
    for (i = 0; i < j->n; i++)
        for (k = 0; k < j->b[i].spec.n_layers; k++) {
            nmz_layer *s = j->b[i].spec.layers[k];
            for (p = 0; p < s->ops->param_count(s); p++, at++) {
                const char *nm = s->ops->param(s, p).name;
                size_t len = strlen(nm ? nm : "") + 24;
                if (!(j->names[at] = malloc(len))) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
                snprintf(j->names[at], len, "b%d.%d.%s", i, k, nm ? nm : "");
            }
        }
    return NMZ_OK;
}

static int join_param_count(const nmz_layer *l) { return param_total(l->self); }

static nmz_param join_param(nmz_layer *l, int i) {
    join_layer *j = l->self;
    nmz_param none = {NULL, NULL, NULL}, p;
    int b, k, left = i;
    if (i < 0 || (j->n_names != param_total(j) && build_names(j) != NMZ_OK)) return none;
    for (b = 0; b < j->n; b++)
        for (k = 0; k < j->b[b].spec.n_layers; k++) {
            nmz_layer *s = j->b[b].spec.layers[k];
            int n = s->ops->param_count(s);
            if (left < n) {
                p = s->ops->param(s, left);
                p.name = j->names[i];
                return p;
            }
            left -= n;
        }
    return none;
}

/* the part a parameter belongs to (AdamW's decay is the part's), or NULL */
const nmz_layer *nmz__join_param_part(const nmz_layer *l, int i, int *index) {
    const join_layer *j = l->self;
    int b, k, left = i;
    for (b = 0; b < j->n; b++)
        for (k = 0; k < j->b[b].spec.n_layers; k++) {
            const nmz_layer *s = j->b[b].spec.layers[k];
            int n = s->ops->param_count(s);
            if (left < n) {
                *index = left;
                return s;
            }
            left -= n;
        }
    return NULL;
}

/* ------------------------------------------------------------- shapes */

static void width_list(const join_layer *j, nmz__sb *w) {
    int i;
    for (i = 0; i < j->n; i++) {
        const nmz_layer *last = j->b[i].spec.layers[j->b[i].spec.n_layers - 1];
        nmz__sb_add(w, "%s%s %" PRId64, i ? ", " : "", j->b[i].in_size ? "image" : "text",
                    last->out_rank == 2 ? last->out_shape[1] : (int64_t)0);
    }
}

static nmz_status join_setup(nmz_layer *l, int in_rank, const int64_t *in_shape, int *out_rank, int64_t *out_shape) {
    join_layer *j = l->self;
    int i, k;
    if (in_rank != 1 || in_shape[0] != NMZ_ANY_LENGTH)
        return nmz__fail(NMZ_ERR_SHAPE, "join reads its inputs one after the other in one row: the net's input is a "
                                        "sequence (any length)");
    j->fixed_in = j->fixed_steps = j->prefix = 0;
    for (i = 0; i < j->n; i++) {
        branch *b = &j->b[i];
        int rank = b->spec.rank;
        int64_t shape[NMZ_MAX_RANK];
        memcpy(shape, b->spec.shape, sizeof shape);
        b->prefix = 0;
        for (k = 0; k < b->spec.n_layers; k++) {
            nmz_layer *s = b->spec.layers[k];
            s->in_rank = rank;
            memcpy(s->in_shape, shape, sizeof *shape * (size_t)rank);
            if (s->ops->setup(s, rank, shape, &s->out_rank, s->out_shape) != NMZ_OK) {
                nmz_status st = nmz__last_status();
                return nmz__fail(st != NMZ_OK ? st : NMZ_ERR_SHAPE, "join branch %d, part %d (%s): %s", i + 1, k + 1,
                                 s->ops->type, nmz_last_error());
            }
            if (s->ops->flags & NMZ_LAYER_PREFIX) b->prefix = nmz__layer_prefix(s);
            rank = s->out_rank;
            memcpy(shape, s->out_shape, sizeof *shape * (size_t)rank);
        }
        if (rank != 2 || (i == j->text) != (shape[0] == NMZ_ANY_LENGTH))
            return nmz__fail(NMZ_ERR_SHAPE, "join branch %d does not end with a sequence of positions [L, width]", i + 1);
        if (i && shape[1] != j->D) {
            nmz__sb w = {NULL, 0, 0, 0};
            nmz_status st;
            width_list(j, &w);
            st = nmz__fail(NMZ_ERR_SHAPE, "join: the branches end at different widths (%s): each must end at the "
                                          "width of the layers after the join", w.oom ? "..." : nmz__sb_str(&w));
            nmz__sb_free(&w);
            return st;
        }
        j->D = shape[1];
        b->in_size = b->steps = 0;
        if (i != j->text) {
            int64_t sz = 0;
            if (nmz__shape_size(b->spec.rank, b->spec.shape, &sz) != NMZ_OK) return nmz__last_status();
            if (nmz__add64(sz, j->fixed_in) < 0 || nmz__add64(shape[0], j->fixed_steps) < 0)
                return nmz__fail(NMZ_ERR_SHAPE, "join: the images' values or positions are too many to count");
            b->in_size = sz;
            b->steps = shape[0];
            j->fixed_in += b->in_size;
            j->fixed_steps += b->steps;
            if (i < j->text) j->prefix += b->steps;
        }
    }
    *out_rank = 2;
    out_shape[0] = NMZ_ANY_LENGTH;
    out_shape[1] = j->D;
    return build_names(j);
}

static nmz_status join_init(nmz_layer *l, nmz_rng *rng, const nmz_layer *next) {
    join_layer *j = l->self;
    int i, k;
    nmz_status s;
    for (i = 0; i < j->n; i++)
        for (k = 0; k < j->b[i].spec.n_layers; k++) {
            nmz_layer *p = j->b[i].spec.layers[k];
            const nmz_layer *nx = k + 1 < j->b[i].spec.n_layers ? j->b[i].spec.layers[k + 1] : next;
            if ((s = p->ops->init_params(p, rng, nx)) != NMZ_OK) return s;
        }
    return NMZ_OK;
}

/* the text branch's carried state: a row's pass continues its text when it holds the row (generation) */
static nmz_tensor *text_state(const join_layer *j) {
    const branch *t = &j->b[j->text];
    return t->stateful >= 0 ? t->spec.layers[t->stateful]->ops->state(t->spec.layers[t->stateful]) : NULL;
}

static int continues(const join_layer *j, int64_t B, int carry) {
    const nmz_tensor *st = carry ? text_state(j) : NULL;
    return st && st->size && st->rank >= 1 && st->shape[0] == B;
}

int64_t nmz__join_out_steps(const nmz_layer *l, int64_t B, int64_t steps, int carry) {
    const join_layer *j = l->self;
    return continues(j, B, carry) ? steps : j->fixed_steps + steps - j->fixed_in;
}

int64_t nmz__join_in_steps(const nmz_layer *l, int64_t steps) {
    const join_layer *j = l->self;
    return j->fixed_in + steps - j->fixed_steps;
}

int64_t nmz__join_prefix(const nmz_layer *l) { return ((const join_layer *)l->self)->prefix; }

/* ------------------------------------------------------------- passes */

typedef struct relay {
    nmz_trace_fn fn;
    void *user;
    int b, k;
} relay;

static void relay_fn(const nmz_trace_event *ev, void *user) {
    const relay *rl = user;
    nmz_trace_event e = *ev;
    char small[96], *big = NULL;
    int n = ev->detail && ev->detail[0] ? snprintf(small, sizeof small, "b%d.%d.%s", rl->b, rl->k, ev->detail)
                                        : snprintf(small, sizeof small, "b%d.%d", rl->b, rl->k);
    if (n >= (int)sizeof small) big = nmz__aprintf("b%d.%d.%s", rl->b, rl->k, ev->detail); /* whole */
    e.detail = big ? big : small;
    rl->fn(&e, rl->user);
    free(big);
}

/* part k of branch i's context: a fixed branch runs whole (nothing carried), with its own prefix */
static nmz_ctx part_ctx(const join_layer *j, const nmz_ctx *ctx, relay *rl, int i, int k) {
    nmz_ctx c = *ctx;
    c.carry = i == j->text ? ctx->carry : 0;
    c.prefix = j->b[i].prefix;
    if (ctx->trace) {
        rl->fn = ctx->trace;
        rl->user = ctx->trace_user;
        rl->b = i;
        rl->k = k;
        c.trace = relay_fn;
        c.trace_user = rl;
    }
    return c;
}

/* [B, part's shape] with the text's length T where it has NMZ_ANY_LENGTH */
static nmz_status shape_as(nmz_tensor *t, int64_t B, int64_t T, int rank, const int64_t *s) {
    int64_t shape[NMZ_MAX_RANK];
    int i;
    if (rank + 1 > NMZ_MAX_RANK) return nmz__fail(NMZ_ERR_SHAPE, "rank too large");
    shape[0] = B;
    for (i = 0; i < rank; i++) shape[i + 1] = s[i] == NMZ_ANY_LENGTH ? T : s[i];
    return nmz_tensor_reshape(t, rank + 1, shape);
}

/* rows x cols floats from src (row stride lds) to dst (ldd), on the pass's backend */
static nmz_status copy_block(const nmz_ctx *ctx, int64_t rows, size_t cols, const nmz_tensor *src, size_t so,
                             size_t lds, nmz_tensor *dst, size_t dof, size_t ldd) {
    const float *ps = nmz__r(ctx->backend, src);
    float *pd = nmz__w(ctx->backend, dst);
    if (!ps || !pd) return nmz__op_failed();
    return ctx->backend->copy(ctx->backend, (size_t)rows, cols, ps + so, lds, pd + dof, ldd);
}

/* the branches that run in this pass: all, or the text alone when its rows continue */
static int runs(const join_layer *j, int i, int cont) { return !cont || i == j->text; }

static nmz_status join_forward(nmz_layer *l, const nmz_tensor *x, nmz_tensor *y, const nmz_ctx *ctx) {
    join_layer *j = l->self;
    const int64_t B = x->shape[0], W = x->rank > 1 ? x->shape[1] : 1;
    const int cont = continues(j, B, ctx->carry);
    int64_t T, L, in_at = 0, pos = 0;
    int i, k;
    relay rl;
    nmz_status s;
    T = cont ? W : W - j->fixed_in;
    if (T < 1)
        return nmz__fail(NMZ_ERR_SHAPE, "join: a row holds %" PRId64 " values, its images %" PRId64 ", and the text "
                                        "needs at least one position", W, j->fixed_in);
    L = cont ? T : j->fixed_steps + T;
    j->cont = cont;
    if (y->rank != 3 || y->shape[1] != L || y->shape[2] != j->D)
        return nmz__fail(NMZ_ERR_SHAPE, "join: the output is not [B, %" PRId64 ", %" PRId64 "]", L, j->D);
    for (i = 0; i < j->n; i++) {
        branch *b = &j->b[i];
        const int64_t n = i == j->text ? T : b->in_size, steps = i == j->text ? T : b->steps;
        const nmz_tensor *in = &b->in;
        if (!runs(j, i, cont)) continue;
        if ((s = shape_as(&b->in, B, T, b->spec.rank, b->spec.shape)) != NMZ_OK ||
            (s = copy_block(ctx, B, (size_t)n, x, (size_t)in_at, (size_t)W, &b->in, 0, (size_t)n)) != NMZ_OK)
            return s;
        in_at += n;
        for (k = 0; k < b->spec.n_layers; k++) {
            nmz_layer *p = b->spec.layers[k];
            nmz_ctx c = part_ctx(j, ctx, &rl, i, k);
            if ((s = shape_as(&b->buf[k], B, T, p->out_rank, p->out_shape)) != NMZ_OK ||
                (s = p->ops->forward(p, in, &b->buf[k], &c)) != NMZ_OK)
                return s;
            in = &b->buf[k];
        }
        if ((s = copy_block(ctx, B, (size_t)(steps * j->D), in, 0, (size_t)(steps * j->D), y, (size_t)(pos * j->D),
                            (size_t)(L * j->D))) != NMZ_OK)
            return s;
        pos += steps;
    }
    if (NMZ_TRACING(ctx)) {
        nmz_trace_scalar sc[2] = {{"prefix", cont ? 0.0 : (double)j->prefix}, {"branches", j->n}};
        nmz_trace_item it[2] = {{"x", x}, {"y", y}};
        nmz_trace_emit(ctx, NMZ_TRACE_FORWARD, "join", "", 2, sc, 2, it);
    }
    return NMZ_OK;
}

static nmz_status join_backward(nmz_layer *l, const nmz_tensor *x, const nmz_tensor *y, const nmz_tensor *dy,
                                nmz_tensor *dx, const nmz_ctx *ctx) {
    join_layer *j = l->self;
    const int64_t B = x->shape[0], L = y->shape[1];
    const int cont = j->cont;
    int64_t pos = 0;
    int i, k;
    relay rl;
    nmz_status s;
    for (i = 0; i < j->n; i++) {
        branch *b = &j->b[i];
        const int64_t steps = i == j->text ? b->buf[b->spec.n_layers - 1].shape[1] : b->steps;
        if (!runs(j, i, cont)) continue;
        if ((s = nmz_tensor_reshape(&b->dout, 3, b->buf[b->spec.n_layers - 1].shape)) != NMZ_OK ||
            (s = copy_block(ctx, B, (size_t)(steps * j->D), dy, (size_t)(pos * j->D), (size_t)(L * j->D), &b->dout, 0,
                            (size_t)(steps * j->D))) != NMZ_OK)
            return s;
        pos += steps;
        for (k = b->spec.n_layers - 1; k >= 0; k--) {
            nmz_layer *p = b->spec.layers[k];
            const nmz_tensor *in = k ? &b->buf[k - 1] : &b->in, *dout = k == b->spec.n_layers - 1 ? &b->dout : &b->dbuf[k + 1];
            nmz_ctx c = part_ctx(j, ctx, &rl, i, k);
            if (k && (s = nmz_tensor_reshape(&b->dbuf[k], in->rank, in->shape)) != NMZ_OK) return s;
            if ((s = p->ops->backward(p, in, &b->buf[k], dout, k ? &b->dbuf[k] : NULL, &c)) != NMZ_OK) return s;
        }
    }
    if (dx) { /* the inputs (pixels, ids) get no gradient */
        float *pd = nmz__w(ctx->backend, dx);
        if (!pd) return nmz__op_failed();
        if ((s = ctx->backend->fill(ctx->backend, (size_t)dx->size, 0.0f, pd)) != NMZ_OK) return s;
    }
    if (NMZ_TRACING(ctx)) {
        nmz_trace_item it[1] = {{"dL/dy", dy}};
        nmz_trace_emit(ctx, NMZ_TRACE_BACKWARD, "join", "", 0, NULL, 1, it);
    }
    return NMZ_OK;
}

/* ------------------------------------------------------- the rest */

/* config: u32 branches, u32 the text branch; per branch u32 rank, rank × size shape, u32 parts, each part's config
 * (nmz__save_layer_config); the parts' parameters are the layer's own */
static nmz_status join_save(const nmz_layer *l, nmz_writer *w) {
    const join_layer *j = l->self;
    int i, k;
    nmz_status s = nmz_write_u32(w, (uint32_t)j->n);
    for (i = 0; i < j->n && s == NMZ_OK; i++) {
        const nmz_join_branch *b = &j->b[i].spec;
        s = nmz_write_u32(w, (uint32_t)b->rank);
        for (k = 0; k < b->rank && s == NMZ_OK; k++) s = nmz_write_size(w, b->shape[k]);
        if (s == NMZ_OK) s = nmz_write_u32(w, (uint32_t)b->n_layers);
        for (k = 0; k < b->n_layers && s == NMZ_OK; k++) s = nmz__save_layer_config(w, b->layers[k]);
    }
    return s;
}

/* room for one more of n items of `size` bytes at *list (*cap of them; grown as the file is read: a corrupt count
 * ends with the file, not in a huge allocation) */
static int grow_list(void **list, uint32_t *cap, uint32_t have, uint32_t n, size_t size) {
    uint32_t more;
    void *g;
    if (have < *cap) return 1;
    more = *cap ? (*cap > n - *cap ? n - *cap : *cap) : (n < 8 ? n : 8);
    if ((size_t)*cap + more > SIZE_MAX / size || !(g = realloc(*list, ((size_t)*cap + more) * size))) return 0;
    memset((char *)g + (size_t)*cap * size, 0, (size_t)more * size);
    *list = g;
    *cap += more;
    return 1;
}

static nmz_status join_load(nmz_layer **out, nmz_reader *rd) {
    nmz_join_branch *b = NULL;
    uint32_t n = 0, i, k, v, nb = 0, cap = 0;
    nmz_status s = NMZ_OK;
    if (nmz_read_u32(rd, &n) != NMZ_OK) return rd->err;
    if (n < 2 || n > INT_MAX) return nmz__fail(NMZ_ERR_FORMAT, "corrupt join config (%u branches)", n);
    for (i = 0; i < n && s == NMZ_OK; i++) {
        uint32_t pcap = 0;
        if (!grow_list((void **)&b, &cap, i, n, sizeof *b)) {
            s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
            break;
        }
        nb = i + 1;
        if ((s = nmz_read_u32(rd, &v)) != NMZ_OK || v < 1 || v > 3) {
            s = s ? s : nmz__fail(NMZ_ERR_FORMAT, "corrupt join config (a branch's input of rank %u)", v);
            break;
        }
        b[i].rank = (int)v;
        for (k = 0; k < v && s == NMZ_OK; k++) { /* (NMZ_ANY_LENGTH, 0, is a text's) */
            int64_t d = 0;
            s = nmz_read_size(rd, &d);
            b[i].shape[k] = d;
        }
        if (s == NMZ_OK && ((s = nmz_read_u32(rd, &v)) != NMZ_OK || v < 1 || v > INT_MAX))
            s = s ? s : nmz__fail(NMZ_ERR_FORMAT, "corrupt join config (%u parts)", v);
        for (k = 0; s == NMZ_OK && k < v; k++) {
            if (!grow_list((void **)&b[i].layers, &pcap, k, v, sizeof *b[i].layers)) {
                s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
                break;
            }
            if ((s = nmz__load_layer_config(rd, &b[i].layers[k])) == NMZ_OK) b[i].n_layers++;
        }
    }
    if (s != NMZ_OK) {
        for (i = 0; i < nb; i++) {
            for (k = 0; k < (uint32_t)b[i].n_layers; k++) nmz_layer_free(b[i].layers[k]);
            free(b[i].layers);
        }
        free(b);
        return s;
    }
    *out = nmz_layer_join((int)n, b); /* (it copies the lists and takes the layers) */
    for (i = 0; i < nb; i++) free(b[i].layers);
    free(b);
    return *out ? NMZ_OK : nmz__last_status() ? nmz__last_status() : NMZ_ERR_FORMAT;
}

static void shape_text(char *b, size_t n, const nmz_join_branch *s) {
    if (s->shape[0] == NMZ_ANY_LENGTH) snprintf(b, n, "text");
    else if (s->rank == 3)
        snprintf(b, n, "image %" PRId64 "x%" PRId64 "x%" PRId64, s->shape[0], s->shape[1], s->shape[2]);
    else if (s->rank == 2 && s->shape[0] == 1 && s->shape[1] == NMZ_TIMESTEP_FEATURES) snprintf(b, n, "timestep");
    else snprintf(b, n, "%" PRId64, s->shape[0]);
}

static void join_describe(const nmz_layer *l, char *buf, size_t n) {
    const join_layer *j = l->self;
    char s[sizeof "image " + 3 * 21]; /* (three numbers of at most 20 characters: 48 bytes cut large ones) */
    int i, w = snprintf(buf, n, "join(");
    for (i = 0; i < j->n && w >= 0 && (size_t)w < n; i++) {
        shape_text(s, sizeof s, &j->b[i].spec);
        w += snprintf(buf + w, n - (size_t)w, "%s%s", i ? " + " : "", s);
    }
    if (w >= 0 && (size_t)w < n) w += snprintf(buf + w, n - (size_t)w, ") -> Tx%" PRId64, j->D);
    if (j->prefix && w >= 0 && (size_t)w < n) /* (the image's, first) */
        snprintf(buf + w, n - (size_t)w, ", prefix %" PRId64, j->prefix);
}

static nmz_tensor *join_state(nmz_layer *l) {
    join_layer *j = l->self;
    nmz_tensor *st = text_state(j);
    return st ? st : &j->none;
}

static void join_free(join_layer *j) {
    int i, k;
    if (!j) return;
    for (i = 0; i < j->n; i++) {
        branch *b = &j->b[i];
        for (k = 0; k < b->spec.n_layers; k++) {
            nmz_layer_free(b->spec.layers[k]);
            if (b->buf) nmz_tensor_free(&b->buf[k]);
            if (b->dbuf) nmz_tensor_free(&b->dbuf[k]);
        }
        nmz_tensor_free(&b->in);
        nmz_tensor_free(&b->dout);
        free(b->spec.layers);
        free(b->buf);
        free(b->dbuf);
    }
    free(j->b);
    free_names(j);
    nmz_tensor_free(&j->none);
    free(j);
}

static void join_destroy(nmz_layer *l) { join_free(l->self); }

static int join_buffers(nmz_layer *l, nmz_tensor **out, int max) {
    join_layer *j = l->self;
    int n = 0, i, k;
#define PUT(t)                                                                                                            \
    do {                                                                                                                  \
        if (n < max) out[n] = (t);                                                                                        \
        n++;                                                                                                              \
    } while (0)
    for (i = 0; i < j->n; i++) {
        branch *b = &j->b[i];
        PUT(&b->in);
        PUT(&b->dout);
        for (k = 0; k < b->spec.n_layers; k++) {
            PUT(&b->buf[k]);
            PUT(&b->dbuf[k]);
        }
    }
#undef PUT
    for (i = 0; i < j->n; i++)
        for (k = 0; k < j->b[i].spec.n_layers; k++) {
            nmz_layer *s = j->b[i].spec.layers[k];
            if (s->ops->buffers) n += s->ops->buffers(s, out + (n < max ? n : max), n < max ? max - n : 0);
        }
    return n;
}

/* every branch as its pass shapes it: its input's copy, its parts (their outputs, the gradients of their inputs and
 * what they need themselves), the copy of its part of dy; the text at its T − the fixed branches' positions */
static void join_memory(nmz_layer *l, int64_t rows, int64_t T, int training, nmz_memory_plan *p) {
    join_layer *j = l->self;
    const nmz_tensor *io[4];
    size_t n[4];
    const int64_t Tt = T - j->fixed_steps > 0 ? T - j->fixed_steps : 1;
    int i, k;
    nmz__plan_get_io(p, io, n);
    for (i = 0; i < j->n; i++) {
        branch *b = &j->b[i];
        size_t prev = nmz__plan_floats(rows, b->spec.rank, b->spec.shape, Tt);
        nmz__plan_batch(p, &b->in, rows, b->spec.rank, b->spec.shape, Tt);
        for (k = 0; k < b->spec.n_layers; k++) {
            nmz_layer *s = b->spec.layers[k];
            size_t out = nmz__plan_floats(rows, s->out_rank, s->out_shape, Tt);
            nmz__plan_batch(p, &b->buf[k], rows, s->out_rank, s->out_shape, Tt);
            if (training && k) nmz__plan_batch(p, &b->dbuf[k], rows, s->in_rank, s->in_shape, Tt);
            nmz__plan_set_io(p, k ? &b->buf[k - 1] : &b->in, prev, &b->buf[k], out,
                             !training ? NULL : k == b->spec.n_layers - 1 ? &b->dout : &b->dbuf[k + 1],
                             training && k ? &b->dbuf[k] : NULL);
            if (s->ops->memory)
                s->ops->memory(s, rows, s->in_rank > 1 || s->in_shape[0] == NMZ_ANY_LENGTH ? Tt : 1, training, p);
            prev = out;
        }
        if (training) nmz__plan_floats_of(p, &b->dout, prev);
    }
    nmz__plan_put_io(p, io, n);
    if (!nmz__plan_traced(p)) return;
    {
        nmz__plan_item it[2];
        it[0] = nmz__plan_io(p, "x", NMZ__IO_X);
        it[1] = nmz__plan_io(p, "y", NMZ__IO_Y);
        nmz__plan_event(p, NMZ_TRACE_FORWARD, "join", "", 0, 2, it);
        if (!training) return;
        it[0] = nmz__plan_io(p, "dL/dy", NMZ__IO_DY);
        nmz__plan_event(p, NMZ_TRACE_BACKWARD, "join", "", 0, 1, it);
    }
}

const nmz_layer_ops nmz__join_ops = {"join",       join_setup,   join_init,  join_forward,
                                     join_backward, join_param_count, join_param, join_save,
                                     join_load,    join_describe, join_destroy, join_state,
                                     NMZ_LAYER_BACKEND | NMZ_LAYER_PREFIX | NMZ_LAYER_DISCRETE_INPUT,
                                     NULL,         join_buffers, join_memory};

nmz_layer *nmz_layer_join(int n, const nmz_join_branch *branches) {
    join_layer *j;
    nmz_layer *l = NULL;
    int i, k, text = -1;
    if (n < 2 || !branches) {
        nmz__fail(NMZ_ERR_ARG, "join takes at least 2 branches (got %d)", n);
        goto fail;
    }
    for (i = 0; i < n; i++) {
        const nmz_join_branch *b = &branches[i];
        if (b->n_layers < 1 || !b->layers || b->rank < 1 || b->rank > 3) {
            nmz__fail(NMZ_ERR_ARG, "join branch %d: an input of rank 1 to 3 and at least 1 layer", i + 1);
            goto fail;
        }
        for (k = 0; k < b->n_layers; k++)
            if (!b->layers[k] || b->layers[k]->ops->bind) {
                nmz__fail(NMZ_ERR_ARG, "join branch %d: part %d is %s", i + 1, k + 1,
                          b->layers[k] ? "a layer that uses another's weights" : "NULL");
                goto fail;
            }
        if (b->shape[0] == NMZ_ANY_LENGTH) {
            if (text >= 0 || b->rank != 1) {
                nmz__fail(NMZ_ERR_ARG, "join reads one text (one branch of any length), after or between its images");
                goto fail;
            }
            text = i;
        }
    }
    if (text < 0) {
        nmz__fail(NMZ_ERR_ARG, "join needs a text branch: the positions after its images");
        goto fail;
    }
    if (!(j = calloc(1, sizeof *j)) || !(j->b = calloc((size_t)n, sizeof *j->b))) {
        free(j);
        nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        goto fail;
    }
    j->n = n;
    j->text = text;
    for (i = 0; i < n; i++) { /* the parts are the join's from here on */
        branch *b = &j->b[i];
        b->spec = branches[i];
        b->stateful = -1;
        b->buf = calloc((size_t)b->spec.n_layers, sizeof *b->buf);
        b->dbuf = calloc((size_t)b->spec.n_layers, sizeof *b->dbuf);
        b->spec.layers = malloc((size_t)b->spec.n_layers * sizeof *b->spec.layers);
        if (b->spec.layers) memcpy(b->spec.layers, branches[i].layers, (size_t)b->spec.n_layers * sizeof *b->spec.layers);
        else b->spec.n_layers = 0;
        for (k = 0; k < b->spec.n_layers; k++)
            if (i == text && b->spec.layers[k]->ops->state) b->stateful = k;
    }
    for (i = 0; i < n; i++)
        if (!j->b[i].spec.layers || !j->b[i].buf || !j->b[i].dbuf) break;
    if (i < n || !(l = nmz_layer_alloc(&nmz__join_ops, j))) {
        for (i = 0; i < n; i++) /* (the parts of a branch whose array failed are freed with it) */
            if (!j->b[i].spec.layers)
                for (k = 0; k < branches[i].n_layers; k++) nmz_layer_free(branches[i].layers[k]);
        join_free(j);
        nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        return NULL;
    }
    return l;
fail:
    for (i = 0; branches && i < n; i++)
        for (k = 0; branches[i].layers && k < branches[i].n_layers; k++) nmz_layer_free(branches[i].layers[k]);
    return NULL;
}

int nmz_layer_join_count(const nmz_layer *l) { return l && l->ops == &nmz__join_ops ? ((const join_layer *)l->self)->n : 0; }

const nmz_join_branch *nmz_layer_join_branch(const nmz_layer *l, int i) {
    const join_layer *j = l && l->ops == &nmz__join_ops ? l->self : NULL;
    return j && i >= 0 && i < j->n ? &j->b[i].spec : NULL;
}

/* the text branch's layer of these ops (its embedding, its positions), or NULL */
nmz_layer *nmz__join_text_layer(const nmz_layer *l, const nmz_layer_ops *ops) {
    const join_layer *j = l && l->ops == &nmz__join_ops ? l->self : NULL;
    int k;
    for (k = 0; j && k < j->b[j->text].spec.n_layers; k++)
        if (j->b[j->text].spec.layers[k]->ops == ops) return j->b[j->text].spec.layers[k];
    return NULL;
}

/* the ids of every row's text are the vocabulary's (a device kernel cannot report a bad one) */
nmz_status nmz__join_check_ids(const nmz_layer *l, const float *x, size_t rows, size_t width) {
    const join_layer *j = l->self;
    const nmz_layer *e = nmz__join_text_layer(l, &nmz__embedding_ops);
    size_t r, at = 0;
    int i;
    nmz_status s;
    if (!e || width < (size_t)j->fixed_in) return NMZ_OK;
    for (i = 0; i < j->text; i++) at += (size_t)j->b[i].in_size;
    for (r = 0; r < rows; r++)
        if ((s = nmz__check_ids(e, x + r * width + at, width - (size_t)j->fixed_in)) != NMZ_OK) return s;
    return NMZ_OK;
}

/* gradcheck's switch pattern inside the branches (as res(...)'s) */
size_t nmz__join_kinks(const nmz_layer *l, float *out) {
    const join_layer *j = l->self;
    size_t n = 0;
    int i, k;
    for (i = 0; i < j->n; i++)
        for (k = 0; k < j->b[i].spec.n_layers; k++)
            n += nmz__layer_kinks(j->b[i].spec.layers[k], k ? &j->b[i].buf[k - 1] : &j->b[i].in, out ? out + n : NULL);
    return n;
}

/* ---------------------------------------------- what the engine asks of any layer */

int64_t nmz__layer_out_steps(const nmz_layer *l, int64_t B, int64_t steps, int carry) {
    return l->ops == &nmz__join_ops ? nmz__join_out_steps(l, B, steps, carry) : steps;
}

int64_t nmz__layer_in_steps(const nmz_layer *l, int64_t steps) {
    return l->ops == &nmz__join_ops ? nmz__join_in_steps(l, steps) : steps;
}

int64_t nmz__layer_prefix(const nmz_layer *l) {
    return l->ops == &nmz__join_ops ? nmz__join_prefix(l) : l->out_shape[0];
}

nmz_status nmz__input_check_ids(const nmz_layer *first, const float *x, size_t rows, size_t width) {
    if (first->ops == &nmz__join_ops) return nmz__join_check_ids(first, x, rows, width);
    return nmz__check_ids(first, x, rows * width);
}

nmz_layer *nmz__layer_embedding(nmz_layer *l) {
    if (l && l->ops == &nmz__embedding_ops) return l;
    return nmz__join_text_layer(l, &nmz__embedding_ops);
}

int nmz_net_image_input(const nmz_net *net, int64_t *c, int64_t *h, int64_t *w, int64_t *prefix) {
    const nmz_layer *l = net && net->n_layers ? net->layers[0] : NULL;
    int i;
    for (i = 0; i < nmz_layer_join_count(l); i++) {
        const nmz_join_branch *b = nmz_layer_join_branch(l, i);
        if (b->rank != 3) continue;
        if (c) *c = b->shape[0];
        if (h) *h = b->shape[1];
        if (w) *w = b->shape[2];
        if (prefix) *prefix = nmz__join_prefix(l);
        return 1;
    }
    return 0;
}
