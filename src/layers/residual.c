/* residual.c — the residual connection as a composite layer, built like
 * the Transformer block (transformer.c): it owns its
 * parts, calls them through their ops tables with its own buffers, and
 * exposes their parameters under prefixed names.
 *
 *   y = x + f(x),   f = part_{n−1} ∘ … ∘ part_0
 *   backward: ∂L/∂x = ∂L/∂y + (∂L/∂y sent back through the parts)
 *
 * The "+ ∂L/∂y" term is the shortcut: the gradient reaches x unchanged,
 * whatever f does, which is what lets deep stacks train. f must give back
 * the shape of x.
 *
 * Parameters are named "f<i>.<name>" (part i's own name). Trace events of
 * a part reach the net's callback with `detail` = "f<i>" (or "f<i>.<its
 * own detail>", e.g. "f1.relu"); the layer adds its own event with x, f(x)
 * and y. Its own arithmetic is the backend's add, so on a device it and its
 * parts compute there; a part without device kernels moves
 * its own data to the host. */
#include "internal.h"

#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* res(...) inside res(...): every pass recurses once per level on the C stack (a thread's may be 512 KiB), so a
 * nesting deeper than this is refused cleanly where it is built or read, never a crashed stack. Not a size of the
 * model: any number of parts, any number of res layers side by side */
#define RES_MAX_DEPTH 256

typedef struct res_layer {
    int n;
    nmz_layer **sub;
    nmz_tensor *buf;  /* buf[i] = output of part i; buf[n−1] = f(x) */
    nmz_tensor *dbuf; /* dbuf[i] = ∂L/∂(input of part i); dbuf[0] = ∂L/∂x through f */
    char **names;     /* "f<i>.<name>" per parameter */
    int n_names;
    int stateful;     /* the part that carries state, or −1 */
    nmz_tensor none;  /* the (empty) state when no part carries one */
    const nmz_tensor *last_x; /* input of the last forward (gradcheck's kink detector) */
    int *dev;         /* res_memory's: part i computes on the device */
    int depth;        /* 1, or 1 + its deepest res part's */
} res_layer;

static void shape_text(char *b, size_t n, int rank, const int64_t *s) {
    int i, w = 0;
    b[0] = '\0';
    for (i = 0; i < rank && w >= 0 && (size_t)w < n; i++) {
        if (s[i] == NMZ_ANY_LENGTH)
            w += snprintf(b + w, n - (size_t)w, i ? "xT" : "T");
        else
            w += snprintf(b + w, n - (size_t)w, i ? "x%" PRId64 : "%" PRId64, s[i]);
    }
}

static void free_names(res_layer *r) {
    int i;
    for (i = 0; r->names && i < r->n_names; i++) free(r->names[i]);
    free(r->names);
    r->names = NULL;
    r->n_names = 0;
}

static int res_param_count(const nmz_layer *l) {
    const res_layer *r = l->self;
    int i, n = 0;
    for (i = 0; i < r->n; i++) n += r->sub[i]->ops->param_count(r->sub[i]);
    return n;
}

static nmz_status build_names(nmz_layer *l) {
    res_layer *r = l->self;
    int total = res_param_count(l), i, j, k = 0;
    free_names(r);
    if (total == 0) return NMZ_OK;
    if (!(r->names = calloc((size_t)total, sizeof *r->names))) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    r->n_names = total;
    for (i = 0; i < r->n; i++)
        for (j = 0; j < r->sub[i]->ops->param_count(r->sub[i]); j++, k++) {
            nmz_param p = r->sub[i]->ops->param(r->sub[i], j);
            size_t len = strlen(p.name ? p.name : "") + 16;
            if (!(r->names[k] = malloc(len))) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
            snprintf(r->names[k], len, "f%d.%s", i, p.name ? p.name : "");
        }
    return NMZ_OK;
}

/* the parts' events reach the net's callback with detail "f<i>[.<theirs>]" */
typedef struct relay {
    nmz_trace_fn fn;
    void *user;
    int part;
} relay;

static void relay_fn(const nmz_trace_event *ev, void *user) {
    const relay *rl = user;
    nmz_trace_event e = *ev;
    char small[96], *big = NULL;
    int n = ev->detail && ev->detail[0] ? snprintf(small, sizeof small, "f%d.%s", rl->part, ev->detail)
                                        : snprintf(small, sizeof small, "f%d", rl->part);
    if (n >= (int)sizeof small) big = nmz__aprintf("f%d.%s", rl->part, ev->detail); /* whole */
    e.detail = big ? big : small;
    rl->fn(&e, rl->user);
    free(big);
}

static nmz_ctx part_ctx(const nmz_ctx *ctx, relay *rl, int i) {
    nmz_ctx c = *ctx;
    if (ctx->trace) {
        rl->fn = ctx->trace;
        rl->user = ctx->trace_user;
        rl->part = i;
        c.trace = relay_fn;
        c.trace_user = rl;
    }
    return c;
}

/* "res part 2 (dense): <the part's message>" */
static nmz_status part_fail(int i, const nmz_layer *sub) {
    nmz_status s = nmz__last_status();
    return nmz__fail(s != NMZ_OK ? s : NMZ_ERR_SHAPE, "res part %d (%s): %s", i, sub->ops->type, nmz_last_error());
}

static nmz_status res_setup(nmz_layer *l, int in_rank, const int64_t *in_shape, int *out_rank, int64_t *out_shape) {
    res_layer *r = l->self;
    int i, rank = in_rank;
    int64_t shape[NMZ_MAX_RANK];
    memcpy(shape, in_shape, sizeof(int64_t) * (size_t)in_rank);
    for (i = 0; i < r->n; i++) {
        nmz_layer *s = r->sub[i];
        s->in_rank = rank;
        memcpy(s->in_shape, shape, sizeof(int64_t) * (size_t)rank);
        if (s->ops->setup(s, rank, shape, &s->out_rank, s->out_shape) != NMZ_OK) return part_fail(i, s);
        rank = s->out_rank;
        memcpy(shape, s->out_shape, sizeof(int64_t) * (size_t)rank);
    }
    if (!nmz__shape_equal(in_rank, in_shape, rank, shape)) {
        char a[NMZ_MAX_RANK * 21], b[NMZ_MAX_RANK * 21]; /* (rank numbers of at most 20 characters) */
        shape_text(a, sizeof a, in_rank, in_shape);
        shape_text(b, sizeof b, rank, shape);
        return nmz__fail(NMZ_ERR_SHAPE,
                         "res( ... ) turns the input %s into %s, but y = x + f(x) needs f(x) shaped like x (its last "
                         "layer must give %s)",
                         a, b, a);
    }
    *out_rank = in_rank;
    memcpy(out_shape, in_shape, sizeof(int64_t) * (size_t)in_rank);
    return build_names(l);
}

static nmz_status res_init(nmz_layer *l, nmz_rng *rng, const nmz_layer *next) {
    res_layer *r = l->self;
    int i;
    nmz_status s;
    for (i = 0; i < r->n; i++)
        if ((s = r->sub[i]->ops->init_params(r->sub[i], rng, i + 1 < r->n ? r->sub[i + 1] : next)) != NMZ_OK) return s;
    return NMZ_OK;
}

/* [B, part's shape], the time dimension of x where the part has NMZ_ANY_LENGTH */
static nmz_status shape_out(nmz_tensor *t, const nmz_tensor *x, const nmz_layer *s) {
    int64_t shape[NMZ_MAX_RANK];
    int i;
    if (s->out_rank + 1 > NMZ_MAX_RANK) return nmz__fail(NMZ_ERR_SHAPE, "rank too large");
    shape[0] = x->shape[0];
    for (i = 0; i < s->out_rank; i++)
        shape[i + 1] = s->out_shape[i] == NMZ_ANY_LENGTH ? (x->rank > 1 ? x->shape[1] : 1) : s->out_shape[i];
    return nmz_tensor_reshape(t, s->out_rank + 1, shape);
}

static nmz_status res_forward(nmz_layer *l, const nmz_tensor *x, nmz_tensor *y, const nmz_ctx *ctx) {
    res_layer *r = l->self;
    const nmz_tensor *in = x;
    const float *px, *pf;
    float *py;
    relay rl;
    int i;
    nmz_status s;
    for (i = 0; i < r->n; i++) {
        nmz_layer *sub = r->sub[i];
        nmz_ctx c = part_ctx(ctx, &rl, i);
        if ((s = shape_out(&r->buf[i], x, sub)) != NMZ_OK) return s;
        if ((s = sub->ops->forward(sub, in, &r->buf[i], &c)) != NMZ_OK) return s;
        in = &r->buf[i];
    }
    if (r->buf[r->n - 1].size != x->size) return nmz__fail(NMZ_ERR_SHAPE, "res: f(x) does not have the shape of x");
    px = nmz__r(ctx->backend, x); /* y = x + f(x) where the parts computed */
    pf = nmz__r(ctx->backend, &r->buf[r->n - 1]);
    py = nmz__w(ctx->backend, y);
    if (!px || !pf || !py) return nmz__op_failed();
    if ((s = ctx->backend->add(ctx->backend, (size_t)x->size, px, pf, py)) != NMZ_OK) return s;
    r->last_x = x;
    if (NMZ_TRACING(ctx)) {
        nmz_trace_scalar sc[1] = {{"parts", r->n}};
        nmz_trace_item it[3] = {{"x", x}, {"f(x)", &r->buf[r->n - 1]}, {"y", y}};
        nmz_trace_emit(ctx, NMZ_TRACE_FORWARD, "residual", "", 1, sc, 3, it);
    }
    return NMZ_OK;
}

static nmz_status res_backward(nmz_layer *l, const nmz_tensor *x, const nmz_tensor *y, const nmz_tensor *dy,
                               nmz_tensor *dx, const nmz_ctx *ctx) {
    res_layer *r = l->self;
    relay rl;
    int i;
    nmz_status s;
    (void)y;
    if (r->buf[r->n - 1].size != x->size) return nmz__fail(NMZ_ERR_STATE, "res: backward without a matching forward");
    for (i = r->n - 1; i >= 0; i--) {
        nmz_layer *sub = r->sub[i];
        const nmz_tensor *in = i ? &r->buf[i - 1] : x, *dout = i == r->n - 1 ? dy : &r->dbuf[i + 1];
        nmz_ctx c = part_ctx(ctx, &rl, i);
        if ((s = nmz_tensor_reshape(&r->dbuf[i], in->rank, in->shape)) != NMZ_OK) return s;
        if ((s = sub->ops->backward(sub, in, &r->buf[i], dout, &r->dbuf[i], &c)) != NMZ_OK) return s;
    }
    if (dx) { /* the shortcut + the path through f */
        const float *pdy = nmz__r(ctx->backend, dy), *pdf = nmz__r(ctx->backend, &r->dbuf[0]);
        float *pdx = nmz__w(ctx->backend, dx);
        if (!pdy || !pdf || !pdx) return nmz__op_failed();
        if ((s = ctx->backend->add(ctx->backend, (size_t)dx->size, pdy, pdf, pdx)) != NMZ_OK) return s;
    }
    if (NMZ_TRACING(ctx)) {
        nmz_trace_item it[3] = {{"dL/dy", dy}, {"dL/dx_f", &r->dbuf[0]}, {"dL/dx", dx}};
        nmz_trace_emit(ctx, NMZ_TRACE_BACKWARD, "residual", "", 0, NULL, dx ? 3 : 2, it);
    }
    return NMZ_OK;
}

static nmz_param res_param(nmz_layer *l, int i) {
    res_layer *r = l->self;
    nmz_param none = {NULL, NULL, NULL}, p;
    int j = i, k;
    if (i < 0) return none;
    if (r->n_names != res_param_count(l) && build_names(l) != NMZ_OK) return none;
    for (k = 0; k < r->n; k++) {
        int n = r->sub[k]->ops->param_count(r->sub[k]);
        if (j < n) {
            p = r->sub[k]->ops->param(r->sub[k], j);
            p.name = r->names[i];
            return p;
        }
        j -= n;
    }
    return none;
}

/* config: u32 n, then per part: string type, u32 config length, config
 * (nmz__save_layer_config); the parts' parameters are the layer's own */
static nmz_status res_save(const nmz_layer *l, nmz_writer *w) {
    const res_layer *r = l->self;
    int i;
    nmz_status s = nmz_write_u32(w, (uint32_t)r->n);
    for (i = 0; i < r->n && s == NMZ_OK; i++) s = nmz__save_layer_config(w, r->sub[i]);
    return s;
}

static NMZ_THREAD_LOCAL int g_load_depth = 0;

static nmz_status res_load(nmz_layer **out, nmz_reader *rd) {
    uint32_t n = 0, i, cap = 0;
    nmz_layer **parts = NULL;
    nmz_status s = NMZ_OK;
    if (nmz_read_u32(rd, &n) != NMZ_OK) return rd->err;
    if (n == 0 || n > INT_MAX) return nmz__fail(NMZ_ERR_FORMAT, "corrupt res config (%u parts)", n);
    if (g_load_depth >= RES_MAX_DEPTH)
        return nmz__fail(NMZ_ERR_FORMAT, "corrupt res config (nested more than %d deep)", RES_MAX_DEPTH);
    g_load_depth++;
    for (i = 0; i < n; i++) {
        if (i == cap) { /* grown as the parts are read: a corrupt count ends with the file */
            uint32_t more = cap ? (cap > n - cap ? n - cap : cap) : (n < 16 ? n : 16);
            nmz_layer **g = (size_t)cap + more > SIZE_MAX / sizeof *g ? NULL : realloc(parts, ((size_t)cap + more) * sizeof *g);
            if (!g) {
                s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
                while (i--) nmz_layer_free(parts[i]);
                break;
            }
            parts = g;
            cap += more;
        }
        if ((s = nmz__load_layer_config(rd, &parts[i])) != NMZ_OK) {
            while (i--) nmz_layer_free(parts[i]);
            break;
        }
    }
    g_load_depth--;
    if (s != NMZ_OK) {
        free(parts);
        return s;
    }
    *out = nmz_layer_residual((int)n, parts);
    free(parts);
    return *out ? NMZ_OK : nmz__last_status() ? nmz__last_status() : NMZ_ERR_FORMAT;
}

static void res_describe(const nmz_layer *l, char *buf, size_t n) {
    const res_layer *r = l->self;
    char shape[NMZ_MAX_RANK * 21]; /* (rank numbers of at most 20 characters: 48 bytes cut a large one) */
    int i, w;
    shape_text(shape, sizeof shape, l->in_rank, l->in_shape);
    w = snprintf(buf, n, "res %s (y = x + f(x), f =", shape);
    for (i = 0; i < r->n && w >= 0 && (size_t)w < n; i++)
        w += snprintf(buf + w, n - (size_t)w, "%s %s", i ? "," : "", r->sub[i]->ops->type);
    if (w >= 0 && (size_t)w < n) snprintf(buf + w, n - (size_t)w, ")");
}

static nmz_tensor *res_state(nmz_layer *l) {
    res_layer *r = l->self;
    if (r->stateful >= 0) return r->sub[r->stateful]->ops->state(r->sub[r->stateful]);
    return &r->none;
}

static void res_destroy(nmz_layer *l) {
    res_layer *r = l->self;
    int i;
    if (!r) return;
    for (i = 0; i < r->n; i++) {
        nmz_layer_free(r->sub[i]);
        if (r->buf) nmz_tensor_free(&r->buf[i]);
        if (r->dbuf) nmz_tensor_free(&r->dbuf[i]);
    }
    free(r->sub);
    free(r->buf);
    free(r->dbuf);
    free(r->dev);
    free_names(r);
    nmz_tensor_free(&r->none);
    free(r);
}

/* its own buffers, then those of its parts */
static int res_buffers(nmz_layer *l, nmz_tensor **out, int max) {
    res_layer *r = l->self;
    int n = 0, i;
    for (i = 0; i < r->n; i++) {
        if (n < max) out[n] = &r->buf[i];
        n++;
        if (n < max) out[n] = &r->dbuf[i];
        n++;
    }
    for (i = 0; i < r->n; i++) {
        nmz_layer *s = r->sub[i];
        if (s->ops->buffers) n += s->ops->buffers(s, out + (n < max ? n : max), n < max ? max - n : 0);
    }
    return n;
}

/* the parts' outputs (and their gradients), then what the parts need themselves, each part's input, output and their
 * gradients its buffers (as res_forward and res_backward pass them); traced, its own events */
static void res_memory(nmz_layer *l, int64_t rows, int64_t T, int training, nmz_memory_plan *p) {
    res_layer *r = l->self;
    const nmz_tensor *io[4];
    size_t n[4], prev = 0;
    nmz__plan_item it[3];
    int i, *dev = r->dev;
    nmz__plan_get_io(p, io, n);
    for (i = 0; i < r->n; i++) {
        nmz_layer *sub = r->sub[i];
        const size_t out = nmz__plan_floats(rows, sub->out_rank, sub->out_shape, T),
                     in = i ? prev : n[NMZ__IO_X];
        nmz__plan_set_io(p, i ? &r->buf[i - 1] : io[NMZ__IO_X], in, &r->buf[i], out,
                         !training ? NULL : i == r->n - 1 ? io[NMZ__IO_DY] : &r->dbuf[i + 1],
                         training ? &r->dbuf[i] : NULL);
        nmz__plan_hosted(p);
        if (sub->ops->memory) sub->ops->memory(sub, rows, T, training, p);
        dev[i] = !nmz__plan_hosted(p);
        prev = out;
    }
    /* the parts' outputs and their inputs' gradients where they are written and read: a part computing on the host
     * of a device's net (a traced decoder's) keeps them there; the sum's own on the net's backend */
    for (i = 0; i < r->n; i++) {
        const nmz_layer *sub = r->sub[i];
        if (dev[i] || i + 1 == r->n || dev[i + 1])
            nmz__plan_batch(p, &r->buf[i], rows, sub->out_rank, sub->out_shape, T);
        if (training && (dev[i] || i == 0 || dev[i - 1]))
            nmz__plan_batch(p, &r->dbuf[i], rows, sub->in_rank, sub->in_shape, T);
    }
    nmz__plan_put_io(p, io, n);
    if (!nmz__plan_traced(p)) return;
    it[0] = nmz__plan_io(p, "x", NMZ__IO_X);
    it[1] = nmz__plan_it("f(x)", &r->buf[r->n - 1], n[NMZ__IO_X]);
    it[2] = nmz__plan_io(p, "y", NMZ__IO_Y);
    nmz__plan_event(p, NMZ_TRACE_FORWARD, "residual", "", 0, 3, it);
    if (!training) return;
    it[0] = nmz__plan_io(p, "dL/dy", NMZ__IO_DY);
    it[1] = nmz__plan_it("dL/dx_f", &r->dbuf[0], n[NMZ__IO_X]);
    it[2] = nmz__plan_io(p, "dL/dx", NMZ__IO_DX);
    nmz__plan_event(p, NMZ_TRACE_BACKWARD, "residual", "", 0, nmz__plan_has_dx(p) ? 3 : 2, it);
}

const nmz_layer_ops nmz__residual_ops = {"residual",      res_setup, res_init, res_forward,  res_backward,
                                         res_param_count, res_param, res_save, res_load,     res_describe,
                                         res_destroy,     res_state, NMZ_LAYER_BACKEND, NULL,  res_buffers, res_memory};

nmz_layer *nmz_layer_residual(int n, nmz_layer *const *layers) {
    res_layer *r = NULL;
    nmz_layer *l = NULL;
    int i, stateful = -1, depth = 1;
    if (n < 1 || !layers) {
        nmz__fail(NMZ_ERR_ARG, "res needs at least 1 layer for f (got %d)", n);
        goto fail;
    }
    for (i = 0; i < n; i++) {
        const nmz_layer *s = layers[i];
        if (!s) {
            nmz__fail(NMZ_ERR_ARG, "res part %d is NULL (did its factory fail?)", i);
            goto fail;
        }
        if (s->ops == &nmz__residual_ops && ((const res_layer *)s->self)->depth + 1 > depth)
            depth = ((const res_layer *)s->self)->depth + 1;
        if (depth > RES_MAX_DEPTH) {
            nmz__fail(NMZ_ERR_ARG, "res( ... ) nested more than %d deep (each level is a recursion of every pass)",
                      RES_MAX_DEPTH);
            goto fail;
        }
        if (s->ops->flags & NMZ_LAYER_DISCRETE_INPUT || s->ops->bind) {
            nmz__fail(NMZ_ERR_ARG, "res part %d: a %s layer cannot be inside res (y = x + f(x) adds f to its input)", i,
                      s->ops->type);
            goto fail;
        }
        if (s->ops->state) {
            if (stateful >= 0) {
                nmz__fail(NMZ_ERR_ARG,
                          "res: parts %d (%s) and %d (%s) both carry state between batches; at most one part of a res "
                          "may (put the others in their own res)",
                          stateful, layers[stateful]->ops->type, i, s->ops->type);
                goto fail;
            }
            stateful = i;
        }
    }
    if (!(r = calloc(1, sizeof *r)) || !(r->sub = calloc((size_t)n, sizeof *r->sub)) ||
        !(r->buf = calloc((size_t)n, sizeof *r->buf)) || !(r->dbuf = calloc((size_t)n, sizeof *r->dbuf)) ||
        !(r->dev = calloc((size_t)n, sizeof *r->dev))) {
        nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        goto fail;
    }
    r->n = n;
    r->stateful = stateful;
    r->depth = depth;
    for (i = 0; i < n; i++) r->sub[i] = layers[i];
    if (!(l = nmz_layer_alloc(&nmz__residual_ops, r))) {
        r->n = 0; /* the parts are freed below */
        goto fail;
    }
    return l;
fail:
    if (r) {
        free(r->sub);
        free(r->buf);
        free(r->dbuf);
        free(r->dev);
        free(r);
    }
    for (i = 0; layers && i < n; i++) nmz_layer_free(layers[i]);
    return NULL;
}

int nmz_layer_residual_count(const nmz_layer *l) {
    return l && l->ops == &nmz__residual_ops ? ((const res_layer *)l->self)->n : 0;
}

nmz_layer *nmz_layer_residual_part(const nmz_layer *l, int i) {
    const res_layer *r = l && l->ops == &nmz__residual_ops ? l->self : NULL;
    return r && i >= 0 && i < r->n ? r->sub[i] : NULL;
}

/* gradcheck's switch pattern of one layer whose input is
 * `in`: relu sides, max-pool winners, and the same inside res and block */
size_t nmz__layer_kinks(const nmz_layer *l, const nmz_tensor *in, float *out) {
    size_t n = 0;
    int64_t e;
    int k = nmz_layer_activation_kind(l), i;
    const nmz_tensor *am = NULL;
    if (k == NMZ_ACT_RELU || k == NMZ_ACT_LEAKY_RELU) {
        const float *z = in && out ? nmz__hr(in) : NULL;
        if (!in) return 0;
        for (e = 0; e < in->size; e++)
            if (out) out[e] = z[e] > 0.0f ? 1.0f : 0.0f;
        return (size_t)in->size;
    }
    if (l->ops == &nmz__maxpool2d_ops) am = nmz__maxpool_argmax(l);
    if (l->ops == &nmz__pool2d_ops) am = nmz__pool2d_argmax(l);
    if (am) { /* (its positions' bytes, as they are) */
        if (out && am->size) memcpy(out, nmz__hr(am), (size_t)am->size * sizeof(float));
        return (size_t)am->size;
    }
    if (l->ops == &nmz__join_ops) return nmz__join_kinks(l, out);
    if (l->ops == &nmz__residual_ops) {
        const res_layer *r = l->self;
        for (i = 0; i < r->n; i++)
            n += nmz__layer_kinks(r->sub[i], i ? &r->buf[i - 1] : r->last_x, out ? out + n : NULL);
        return n;
    }
    return nmz__kink_signature(l, out);
}

/* gradcheck: the batchnorm running statistics inside (they change in a
 * training-mode check and are put back afterwards) */
int nmz__running_stats(nmz_layer *l, nmz_tensor **out, int max) {
    int n = 0, i;
    if (l->ops == &nmz__batchnorm_ops) return nmz__batchnorm_running(l, out, max);
    if (l->ops != &nmz__residual_ops) return 0;
    for (i = 0; i < ((res_layer *)l->self)->n; i++)
        n += nmz__running_stats(((res_layer *)l->self)->sub[i], out + (n < max ? n : max), n < max ? max - n : 0);
    return n;
}

/* the part that carries state (an attention inside res(...) holds the KV cache), or NULL */
const nmz_layer *nmz__residual_stateful(const nmz_layer *l) {
    const res_layer *r;
    if (!l || l->ops != &nmz__residual_ops) return NULL;
    r = l->self;
    return r->stateful >= 0 ? r->sub[r->stateful] : NULL;
}
