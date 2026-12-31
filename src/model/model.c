/* model.c — models described in words: the
 * layer grammar and the explained defaults of `neuromz new`,
 * moved here from the command-line program so that every program that
 * builds a model from a description (the program, neuromz-server) builds
 * the same model and explains it with the same lines.
 *
 * The layer grammar is in spec.c, the training options in train_opts.c.
 * Presets are the program's: files of these arguments.
 *
 * The library never prints: every line of the explanation goes to the
 * caller's callback, every error to nmz_last_error (the program prints it
 * after "error: ", which gives the same output as before the move). */
#include "model_internal.h"

#include <errno.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* ------------------------------------------------------------- helpers */

static int parse_u64(const char *s, uint64_t *out) {
    char *end;
    unsigned long long v;
    if (!s || !*s || *s == '-') return 0;
    errno = 0;
    v = strtoull(s, &end, 10);
    if (*end || errno) return 0;
    *out = (uint64_t)v;
    return 1;
}

static int is_option(const char *s) { return s[0] == '-' && s[1] == '-'; }

static const char *act_reason(nmz_act a) {
    switch (a) {
    case NMZ_ACT_LINEAR: return "no squashing: outputs any real number (regression)";
    case NMZ_ACT_SIGMOID: return "squashes into (0,1)";
    case NMZ_ACT_TANH: return "squashes into (-1,1), zero-centred";
    case NMZ_ACT_RELU: return "max(0,z): cheap and does not saturate for z > 0 (units can die)";
    case NMZ_ACT_LEAKY_RELU: return "like relu with a small slope for z < 0, so units cannot die";
    case NMZ_ACT_SOFTMAX: return "probabilities over classes that sum to 1";
    case NMZ_ACT_GELU: return "x*Phi(x): a smooth relu (lets small negative values through), used in Transformers";
    case NMZ_ACT_GELU_TANH: return "GPT-2's tanh approximation of x*Phi(x) (within 0.001 of it)";
    case NMZ_ACT_COUNT: break;
    }
    return "";
}

static const char *init_reason(int init) {
    if (init == NMZ_INIT_HE) return "He: Var(W) = 2/fan_in, makes up for relu zeroing half of the signal";
    if (init == NMZ_INIT_ORTHOGONAL)
        return "recurrent W_h orthogonal (all singular values 1: repeated steps neither shrink nor blow up h), "
               "input W_x Glorot";
    return "Glorot/Xavier: Var(W) = 2/(fan_in+fan_out), keeps tanh/sigmoid layers in their useful range";
}

static void say(const nmz_model_env *env, const char *fmt, ...)
#if defined(__GNUC__)
    __attribute__((format(printf, 2, 3)))
#endif
    ;
static void say(const nmz_model_env *env, const char *fmt, ...) {
    char *line;
    va_list ap;
    size_t n;
    if (!env || !env->print) return;
    va_start(ap, fmt);
    line = nmz__vaprintf(fmt, ap); /* whole */
    va_end(ap);
    if (!line) {
        env->print("(out of memory: a line of the explanation is not shown)", env->user);
        return;
    }
    n = strlen(line);
    if (n && line[n - 1] == '\n') line[n - 1] = '\0';
    env->print(line, env->user);
    free(line);
}

/* a seed of its own for every new model without --seed: the clock, the time, an address and a counter,
 * mixed (splitmix64); printed by `new --explain`, so a model can be made again */
uint64_t nmz_random_seed(void) {
    static uint64_t calls; /* (a counter: 64 bits everywhere) */
    int local = 0;
    uint64_t z = (uint64_t)time(NULL) * 0x9E3779B97F4A7C15ull ^ (uint64_t)clock() << 20 ^ (uint64_t)(size_t)&local ^
                 (uint64_t)++calls * 0xD1B54A32D192ED03ull;
    z += 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return (z ^ (z >> 31)) % 1000000000000ull; /* short enough to type back */
}

/* ----------------------------------------------------------- explaining */

/* a stored text on one line: a newline as \n, a backslash as \\ ("none" for NULL) */
static char *shown_text(const char *s) { /* whole, malloc'd (NULL: no memory) */
    size_t w = 0, n;
    char *buf;
    if (!s) return nmz__strdup("none");
    n = strlen(s);
    if (n > (SIZE_MAX - 1) / 2 || !(buf = malloc(2 * n + 1))) return NULL;
    for (; *s; s++) {
        if (*s == '\n' || *s == '\\') {
            buf[w++] = '\\';
            buf[w++] = *s == '\n' ? 'n' : '\\';
        } else {
            buf[w++] = *s;
        }
    }
    buf[w] = '\0';
    return buf;
}

void nmz_model_format(char *buf, size_t n, const char *what, const char *value, const char *tag, const char *why) {
    if (buf && n) snprintf(buf, n, "  %-24s %-15s %-9s %s", what, value, tag, why ? why : "");
}

static void explain(const nmz_model_env *env, const char *what, const char *value, const char *tag, const char *why) {
    if (env && env->print) say(env, "  %-24s %-15s %-9s %s", what, value, tag, why ? why : ""); /* (nmz_model_format's) */
}

static const char *tag_of(int set) { return set ? "[yours]" : "[default]"; }

/* "the input " and the input as written, whole, in *from (n bytes; a longer one malloc'd in *big, freed by the caller):
 * 1, or 0 with the error set (2.3.0: cut at 64 bytes before, as an input written with leading zeros could be) */
static int input_from(char **from, size_t *n, char **big, const char *input) {
    size_t need = strlen("the input ") + strlen(input) + 1;
    if (need > *n) {
        char *b = malloc(need);
        if (!b) {
            nmz__fail(NMZ_ERR_NOMEM, "out of memory");
            return 0;
        }
        free(*big);
        *big = *from = b;
        *n = need;
    }
    snprintf(*from, *n, "the input %s", input);
    return 1;
}

/* a layer's shape as text: at most NMZ_MAX_RANK numbers of 20 digits, an 'x' before each but the first */
#define SHAPE_TEXT (NMZ_MAX_RANK * 21)

static void shape_str(char *b, size_t n, const nmz_layer *l, int out) {
    int r = out ? l->out_rank : l->in_rank, i, w = 0;
    const int64_t *s = out ? l->out_shape : l->in_shape;
    for (i = 0; i < r && w >= 0 && (size_t)w < n; i++) {
        if (s[i] == NMZ_ANY_LENGTH) /* the time dimension of a sequence net */
            w += snprintf(b + w, n - (size_t)w, i ? "xT" : "T");
        else
            w += snprintf(b + w, n - (size_t)w, i ? "x%" PRId64 : "%" PRId64, s[i]);
    }
}

/* ----------------------------------------------------------- vocabulary */

/* a CSV of input,output rows: its name ends in .csv, or its first line names the columns input
 * and output (a server keeps a dataset as NAME.data) */
static int csv_rows_file(const char *path) {
    nmz__sb first = {NULL, 0, 0, 0};
    size_t pl = strlen(path), n;
    int in = 0, out = 0;
    char *p, *f, *line, chunk[4096];
    FILE *fp;
    if (pl > 4 && (!strcmp(path + pl - 4, ".csv") || !strcmp(path + pl - 4, ".CSV"))) return 1;
    if (!(fp = nmz__fopen(path, "rb"))) return 0;
    while ((n = fread(chunk, 1, sizeof chunk, fp)) > 0) { /* the first line, whole */
        size_t k = 0;
        while (k < n && chunk[k] != '\r' && chunk[k] != '\n') k++;
        if (nmz__sb_addn(&first, chunk, k) != 0 || k < n) break;
    }
    fclose(fp);
    if (first.oom || !first.s) {
        nmz__sb_free(&first);
        return 0;
    }
    line = first.s;
    for (f = line; f; f = p) {
        char *e;
        p = strchr(f, ',');
        if (p) *p++ = '\0';
        while (*f == ' ' || *f == '"' || (unsigned char)*f == 0xEF || (unsigned char)*f == 0xBB || (unsigned char)*f == 0xBF) f++;
        e = f + strlen(f);
        while (e > f && (e[-1] == ' ' || e[-1] == '"')) *--e = '\0';
        in |= !strcmp(f, "input");
        out |= !strcmp(f, "output");
    }
    nmz__sb_free(&first);
    return in && out;
}

/* Build the vocabulary from a text file. items < 0: auto-detect "one item
 * per line" (>= 20 lines, 90% of them <= 40 characters, none > 80). */
static int text_vocab(const char *path, int items, unsigned tnorm, nmz_vocab **out, int *items_used, size_t *n_chars,
                      size_t *bad, size_t *removed) {
    nmz_text_opts to = nmz_text_defaults();
    nmz_dataset *ds = NULL;
    to.seq_len = 1;
    to.items = items > 0;
    to.normalize = tnorm;
    /* a CSV of input,output rows: the vocabulary of its fields, running text (no items) */
    if (items <= 0 && csv_rows_file(path) && nmz_dataset_load_text_csv(&ds, path, &to) == NMZ_OK) {
        *items_used = 0;
        *n_chars = ds->n_tokens;
        *bad = ds->invalid_utf8;
        *removed = ds->n_removed;
        if (nmz_vocab_copy(out, ds->vocab) != NMZ_OK) {
            nmz_dataset_free(ds);
            return lib_fail("vocabulary");
        }
        (*out)->items = 0;
        nmz_dataset_free(ds);
        return 0;
    }
    if (nmz_dataset_load_text(&ds, path, &to) != NMZ_OK) return lib_fail("cannot read the text for the vocabulary");
    if (items < 0) {
        int nl = nmz_vocab_index(ds->vocab, '\n');
        int64_t lines = 0, short_lines = 0, longest = 0, len = 0, i;
        for (i = 0; i <= ds->n_samples; i++) { /* seq_len 1: x[i] is character i (y holds the last) */
            int id = i < ds->n_samples ? (int)ds->x[i] : (int)ds->y[i - 1];
            if (id == nl) {
                if (len > 0) {
                    lines++;
                    short_lines += len <= 40;
                    if (len > longest) longest = len;
                }
                len = 0;
            } else {
                len++;
            }
        }
        if (len > 0) {
            lines++;
            short_lines += len <= 40;
            if (len > longest) longest = len;
        }
        items = lines >= 20 && short_lines * 10 >= lines * 9 && longest <= 80;
        if (items) {
            nmz_dataset_free(ds);
            ds = NULL;
            to.items = 1;
            if (nmz_dataset_load_text(&ds, path, &to) != NMZ_OK) return lib_fail("cannot read the text");
        }
    }
    *items_used = items > 0;
    *n_chars = ds->n_tokens;
    *bad = ds->invalid_utf8;
    *removed = ds->n_removed;
    if (nmz_vocab_copy(out, ds->vocab) != NMZ_OK) {
        nmz_dataset_free(ds);
        return lib_fail("vocabulary");
    }
    (*out)->items = *items_used;
    nmz_dataset_free(ds);
    return 0;
}

/* ------------------------------------------- losses for forecasting:
 * huber, gaussian_nll and heads read the raw outputs */

/* the output layer for these losses: linear unless you chose, and no text
 * model; the heads are checked against the output's size before anything
 * is built or explained */
static int forecast_loss_layers(int is_text, lspec *out, const char *spec) {
    nmz_net *probe = NULL;
    int64_t one = 1;
    int bad;
    if (is_text)
        return fail1("a text model predicts the next character with cross-entropy; huber, gauss and heads are for "
                     "tables of numbers%s", NULL);
    if (out->act_set && out->act == NMZ_ACT_SOFTMAX)
        return fail1("huber, gauss and heads read the raw outputs: end with a linear output (e.g. 3 instead of "
                     "3:softmax; a ce head has its own softmax)%s", NULL);
    if (!out->act_set) out->act = NMZ_ACT_LINEAR;
    bad = nmz_net_create(&probe, 1, &one, 0) != NMZ_OK || nmz_net_add(probe, nmz_layer_dense(out->n, NMZ_INIT_AUTO)) != NMZ_OK ||
          (out->act != NMZ_ACT_LINEAR && nmz_net_add(probe, nmz_layer_activation(out->act, 0.01f)) != NMZ_OK) ||
          nmz_net_set_loss_spec(probe, spec) != NMZ_OK || nmz__loss_check(probe) != NMZ_OK ||
          nmz__loss_check_links(probe) != NMZ_OK; /* no sigmoid before a bce or ce head */
    nmz_net_free(probe);
    return bad ? lib_fail("--loss") : 0;
}

/* the loss lines of `new` for huber, gaussian_nll and heads */
static void explain_forecast_loss(const nmz_model_env *env, const nmz_net *net) {
    char why[300], what[64], val[64]; /* (numbers in fixed words: they fit) */
    int i, n = nmz_net_loss_head_count(net), k = nmz_net_loss_spec(net, NULL, 0);
    char *spec = k > 0 ? malloc((size_t)k + 1) : NULL; /* the spec, whole (one line names every head) */
    nmz_loss kind = nmz_net_loss_kind(net);
    nmz_loss_head h;
    if (spec) nmz_net_loss_spec(net, spec, (size_t)k + 1);
    if (kind == NMZ_LOSS_HUBER) {
        nmz_net_loss_head(net, 0, &h);
        snprintf(why, sizeof why, "1/2 e^2 while |y-t| <= %g, then %g*(|e| - %g): a far-off target pulls with at most %g",
                 (double)h.delta, (double)h.delta, 0.5 * h.delta, (double)h.delta);
        explain(env, "loss", spec ? spec : nmz_loss_name(kind), "[yours]", why);
        free(spec);
        return;
    }
    if (kind == NMZ_LOSS_GAUSSIAN_NLL) {
        nmz_net_loss_head(net, 0, &h);
        snprintf(why, sizeof why, "%" PRId64 " mean(s), then %" PRId64 " log-variance(s) s; L = 1/2 (s + (t-mu)^2 e^-s) per target "
                                  "(without 1/2 log 2pi)",
                 h.count / 2, h.count / 2);
        explain(env, "loss", spec ? spec : nmz_loss_name(kind), "[yours]", why);
        free(spec);
        snprintf(val, sizeof val, "[%g, %g]", (double)NMZ_GAUSS_LOGVAR_MIN, (double)NMZ_GAUSS_LOGVAR_MAX);
        explain(env, "  log-variance s", val, "[default]",
                "clamped for stability; predict gives the means and sigma = e^(s/2)");
        snprintf(val, sizeof val, "%" PRId64 " per row", nmz_net_target_size(net));
        explain(env, "  targets", val, "[auto]", "one per mean: the data has half as many target columns as outputs");
        return;
    }
    free(spec); /* (each head on its own line) */
    snprintf(val, sizeof val, "%d head%s", n, n == 1 ? "" : "s");
    explain(env, "loss", val, "[yours]", "L = sum over heads of w * (the head's mean over rows); every output in one head");
    for (i = 0; i < n; i++) {
        int64_t a, b;
        nmz_net_loss_head(net, i, &h);
        a = h.first;
        b = h.first + h.count - 1;
        snprintf(what, sizeof what, "  head %d: %s", i + 1, nmz_head_kind_name(h.kind));
        if (a == b)
            snprintf(val, sizeof val, "%" PRId64, a);
        else
            snprintf(val, sizeof val, "%" PRId64 "-%" PRId64, a, b);
        if (h.weight != 1.0f) snprintf(val + strlen(val), sizeof val - strlen(val), " w=%g", (double)h.weight);
        switch (h.kind) {
        case NMZ_HEAD_MSE: snprintf(why, sizeof why, "1/2 (y-t)^2 per output"); break;
        case NMZ_HEAD_HUBER:
            snprintf(why, sizeof why, "1/2 e^2 while |e| <= %g, linear beyond (an outlier pulls with at most %g)",
                     (double)h.delta, (double)h.delta);
            break;
        case NMZ_HEAD_BCE:
            snprintf(why, sizeof why, "yes/no from a logit: p = sigmoid(z) inside, -t log p - (1-t) log(1-p); predict gives p");
            break;
        case NMZ_HEAD_CE:
            snprintf(why, sizeof why, "one of %" PRId64 " classes: softmax inside, -sum t log p, gradient p - t; predict gives p",
                     h.count);
            break;
        default:
            snprintf(why, sizeof why, "%" PRId64 " mean(s), then %" PRId64 " log-variance(s) for %" PRId64 " target(s); predict gives mean and sigma",
                     h.count / 2, h.count / 2, h.count / 2);
            break;
        }
        explain(env, what, val, "[yours]", why);
    }
    snprintf(val, sizeof val, "%" PRId64 " per row", nmz_net_target_size(net));
    explain(env, "  targets", val, "[auto]",
            "in the order of the outputs; a gauss head reads one per mean, a ce head one-hot rows");
}

/* ------ building and explaining the layers for time series and convolutions */

#define IS_SEQ_LAYER(k) \
    (IS_RECURRENT(k) || IS_TF(k) || (k) == LS_PROJ || (k) == LS_LAST || (k) == LS_TMEAN || (k) == LS_PATCH)

/* what a list of specs holds, the parts of res(...) included */
typedef struct spec_scan {
    int conv, seq, rnn, tf, attn;
} spec_scan;

static void scan_specs(const lspec *sp, int n, spec_scan *f) {
    int i;
    for (i = 0; i < n; i++) {
        f->conv |= sp[i].kind == LS_CONV || sp[i].kind == LS_POOL || sp[i].kind == LS_PATCH; /* an image's */
        f->seq |= IS_SEQ_LAYER(sp[i].kind);
        f->rnn |= IS_RECURRENT(sp[i].kind);
        f->tf |= IS_TF(sp[i].kind);
        f->attn |= sp[i].kind == LS_BLOCK;
        if (sp[i].kind == LS_RES) scan_specs(sp[i].sub, sp[i].n_sub, f);
    }
}

/* STEPSxFEATURES is a numeric sequence [T, F] when the net has a sequence
 * layer and no conv/pool layer; otherwise HxW stays a 1-channel image.
 * parse_input read it as [1, T, F]. */
static int numeric_sequence(const char *input, const lspec *specs, int n, int *rank, int64_t *shape) {
    spec_scan f;
    const char *x = strchr(input, 'x');
    memset(&f, 0, sizeof f);
    scan_specs(specs, n, &f);
    if (!x || strchr(x + 1, 'x') || *rank != 3 || !f.seq || f.conv) return 0;
    *rank = 2;
    shape[0] = shape[1];
    shape[1] = shape[2];
    return 1;
}

/* the default activations of the parts of res(...): a dense or conv part relu, the last part of f linear (f(x) may
 * need negative values) */
static void res_part_defaults(lspec *sp, int n, int inside) {
    int i;
    for (i = 0; i < n; i++) {
        lspec *p = &sp[i];
        if (inside && !p->act_set && (p->kind == LS_DENSE || p->kind == LS_CONV))
            p->act = i == n - 1 ? NMZ_ACT_LINEAR : NMZ_ACT_RELU;
        if (p->kind == LS_RES) res_part_defaults(p->sub, p->n_sub, 1);
    }
}

static int pool_is_2d(const lspec *sp) {
    return sp->pool_avg || sp->kh != sp->kw || (sp->sh && sp->sh != sp->sw);
}

/* a square max pool with a square stride is the maxpool2d layer */
/* what a block's attention mode does, for --explain, in a net whose layers so far make a prefix of `prefix`
 * positions (an image's squares, NMZ_LAYER_PREFIX) */
static void attn_why(nmz_attn_mode m, int64_t prefix, char *b, size_t n) {
    if (m == NMZ_ATTN_FULL)
        snprintf(b, n, "each position sees every position (an image's squares); such a model cannot generate text");
    else if (m == NMZ_ATTN_PREFIX && prefix)
        snprintf(b, n, "the %" PRId64 " squares (the prefix) see one another; a position after them sees them and the positions "
                       "before it", prefix);
    else if (m == NMZ_ATTN_PREFIX)
        snprintf(b, n, "a prefix (an image's squares) sees all of itself, later positions what comes before them; "
                       "this model has no prefix: causal");
    else
        snprintf(b, n, "each position sees itself and the positions before it (what a model that writes text needs)");
}

/* the positions the net's layers so far make its prefix (nmz__net_finish_build sets net->prefix the same way) */
static int64_t prefix_so_far(const nmz_net *net) {
    int i;
    int64_t p = 0;
    for (i = 0; i < nmz_net_layer_count(net); i++) {
        const nmz_layer *l = nmz_net_layer((nmz_net *)net, i);
        if (l->ops->flags & NMZ_LAYER_PREFIX) p = nmz__layer_prefix(l);
    }
    return p;
}

/* a Transformer block as written: its sizes, activation, dropout and attention mode */
static nmz_layer *make_block(const lspec *sp) {
    nmz_layer *l = nmz_layer_block(sp->heads, sp->head_dim, sp->ff, sp->act, sp->rate);
    if (l && nmz_layer_set_attention_mode(l, sp->attn) != NMZ_OK) {
        nmz_layer_free(l);
        return NULL;
    }
    return l;
}

static nmz_layer *make_pool(const lspec *sp) {
    if (!pool_is_2d(sp)) return nmz_layer_maxpool2d(sp->kh, sp->stride);
    return nmz_layer_pool2d(sp->pool_avg ? NMZ_POOL_AVG : NMZ_POOL_MAX, sp->kh, sp->kw, sp->sh, sp->sw);
}

static nmz_layer *make_ext_layer(const lspec *sp, int V);
static nmz_layer *make_join(const lspec *sp, int V);

/* one part of res(...): the layer, and its activation after it (or NULL) */
static nmz_layer *make_part(const lspec *sp, int V, nmz_layer **act) {
    nmz_layer *l = NULL;
    *act = NULL;
    switch (sp->kind) {
    case LS_DENSE: l = nmz_layer_dense(sp->n, sp->init); break;
    case LS_CONV: l = nmz_layer_conv2d(sp->n, sp->kh, sp->kw, sp->stride, sp->pad, sp->init); break;
    case LS_POOL: l = make_pool(sp); break;
    case LS_DROPOUT: l = nmz_layer_dropout(sp->rate); break;
    case LS_RNN: l = nmz_layer_rnn(sp->n, sp->init); break;
    case LS_LSTM: l = nmz_layer_lstm(sp->n, sp->init, sp->fb_set ? sp->forget_bias : NMZ_LSTM_FORGET_BIAS); break;
    case LS_GRU: l = nmz_layer_gru(sp->n, sp->init); break;
    case LS_POS: l = nmz_layer_posenc(sp->posk, sp->n); break;
    case LS_BLOCK: l = make_block(sp); break;
    default: l = make_ext_layer(sp, V); break;
    }
    if (l && (sp->kind == LS_DENSE || sp->kind == LS_CONV || sp->kind == LS_PROJ) && sp->act != NMZ_ACT_LINEAR &&
        !(*act = nmz_layer_activation(sp->act, sp->alpha))) {
        nmz_layer_free(l);
        return NULL;
    }
    return l;
}

/* join( A + B ): every branch's layers (an image's squares first, then their dense; a text's embedding) */
static nmz_layer *make_join(const lspec *sp, int V) {
    nmz_join_branch *b = sp->n_sub > 0 ? calloc((size_t)sp->n_sub, sizeof *b) : NULL;
    nmz_layer ***parts = sp->n_sub > 0 ? calloc((size_t)sp->n_sub, sizeof *parts) : NULL, *j = NULL;
    int i, k;
    if (!b || !parts) {
        nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        goto fail;
    }
    for (i = 0; i < sp->n_sub; i++) {
        const lspec *br = &sp->sub[i];
        b[i].rank = br->in_rank;
        memcpy(b[i].shape, br->in_shape, sizeof br->in_shape);
        /* each part: its layer, an image's squares before it, an activation after it */
        if (br->n_sub < 0 || (size_t)br->n_sub > (SIZE_MAX / sizeof **parts - 1) / 3 ||
            !(parts[i] = malloc((3 * (size_t)br->n_sub + 1) * sizeof **parts))) {
            nmz__fail(NMZ_ERR_NOMEM, "out of memory");
            goto fail;
        }
        b[i].layers = parts[i];
        for (k = 0; k < br->n_sub; k++) {
            const lspec *p = &br->sub[k];
            nmz_layer *act = NULL, *l;
            if (p->kind == LS_PATCH && !(parts[i][b[i].n_layers++] = nmz_layer_patches(p->kh))) goto fail;
            if (!(l = p->kind == LS_EMBED ? nmz_layer_embedding(V, p->n, p->init) : make_part(p, V, &act))) goto fail;
            parts[i][b[i].n_layers++] = l;
            if (!act && p->kind == LS_PATCH && p->act != NMZ_ACT_LINEAR && !(act = nmz_layer_activation(p->act, p->alpha)))
                goto fail;
            if (act) parts[i][b[i].n_layers++] = act;
        }
    }
    j = nmz_layer_join(sp->n_sub, b); /* (it takes the layers, or frees them) */
    for (i = 0; i < sp->n_sub; i++) free(parts[i]);
    free(parts);
    free(b);
    return j;
fail:
    for (i = 0; b && parts && i < sp->n_sub; i++) {
        for (k = 0; parts[i] && k < b[i].n_layers; k++) nmz_layer_free(parts[i][k]);
        free(parts[i]);
    }
    free(parts);
    free(b);
    return NULL;
}

/* the layers for time series and convolutions (pool: make_pool) */
static nmz_layer *make_ext_layer(const lspec *sp, int V) {
    switch (sp->kind) {
    case LS_BN: return nmz_layer_batchnorm(sp->momentum, sp->eps);
    case LS_PROJ:
    case LS_PATCH: return nmz_layer_dense(sp->n, sp->init);
    case LS_LAST: return nmz_layer_last_step();
    case LS_TMEAN: return nmz_layer_time_mean();
    case LS_POOL: return make_pool(sp);
    case LS_JOIN: return make_join(sp, V);
    case LS_RES: {
        nmz_layer **parts, *r;
        int i, k = 0;
        /* each part: its layer and an activation after it */
        if (sp->n_sub < 0 || (size_t)sp->n_sub > (SIZE_MAX / sizeof *parts - 1) / 2 ||
            !(parts = malloc((2 * (size_t)sp->n_sub + 1) * sizeof *parts))) {
            nmz__fail(NMZ_ERR_NOMEM, "out of memory");
            return NULL;
        }
        for (i = 0; i < sp->n_sub; i++) {
            nmz_layer *act = NULL, *l = make_part(&sp->sub[i], V, &act);
            if (!l) {
                while (k--) nmz_layer_free(parts[k]);
                free(parts);
                return NULL;
            }
            parts[k++] = l;
            if (act) parts[k++] = act;
        }
        r = nmz_layer_residual(k, parts);
        free(parts);
        return r;
    }
    default: break;
    }
    fail1("unknown layer spec%s", NULL);
    return NULL;
}

/* the explanation line of a new layer: what, value, why */
static void explain_ext(const lspec *sp, const nmz_layer *l, const char *in, const char *outs, char *what, size_t wn,
                        char *val, size_t vn, const char **why) {
    switch (sp->kind) {
    case LS_POOL:
        snprintf(what, wn, "%s %s->%s", sp->pool_avg ? "avgpool" : "maxpool", in, outs);
        if (sp->sh && (sp->sh != sp->kh || sp->sw != sp->kw))
            snprintf(val, vn, "%" PRId64 "x%" PRId64 " s%" PRId64 "x%" PRId64, sp->kh, sp->kw, sp->sh, sp->sw);
        else
            snprintf(val, vn, "%" PRId64 "x%" PRId64, sp->kh, sp->kw);
        if (!*why)
            *why = sp->pool_avg ? "keeps the mean of each window: smooths, and every input gets its share of the "
                                  "gradient"
                                : "keeps the largest value of each window; the gradient goes to the winner";
        break;
    case LS_BN:
        snprintf(what, wn, "batchnorm %s", in);
        snprintf(val, vn, "m %g eps %g", sp->momentum ? (double)sp->momentum : (double)NMZ_BATCHNORM_MOMENTUM,
                 sp->eps ? (double)sp->eps : (double)NMZ_BATCHNORM_EPS);
        if (!*why)
            *why = l->in_rank == 3 ? "each channel -> mean 0, variance 1 over the batch and every position, then a "
                                     "learned gain and bias; evaluation uses running averages"
                   : l->in_rank == 2 ? "each feature -> mean 0, variance 1 over the batch and every step, then a "
                                       "learned gain and bias; evaluation uses running averages"
                                     : "each feature -> mean 0, variance 1 over the batch, then a learned gain and "
                                       "bias; evaluation uses running averages";
        break;
    case LS_JOIN:
        snprintf(what, wn, "join ->%s", outs);
        snprintf(val, vn, "%d branches", nmz_layer_join_count(l));
        if (!*why) *why = "the branches' positions one after the other, as written: what comes before the text is the prefix";
        break;
    case LS_RES:
        snprintf(what, wn, "res %s->%s", in, outs);
        snprintf(val, vn, "%d part%s", nmz_layer_residual_count(l), nmz_layer_residual_count(l) == 1 ? "" : "s");
        if (!*why) *why = "y = x + f(x): the shortcut carries x, and the gradient, past f unchanged";
        break;
    case LS_PROJ:
        snprintf(what, wn, "proj %s->%s", in, outs);
        snprintf(val, vn, "%s", nmz_act_name(sp->act));
        if (!*why) *why = "a dense layer applied to every step on its own: each step's features -> a vector of the model's width";
        break;
    case LS_PATCH:
        snprintf(what, wn, "patch %s->%s", in, outs);
        snprintf(val, vn, "%s", nmz_act_name(sp->act));
        if (!*why) *why = "a dense layer applied to every square on its own: its pixels -> a vector of the model's width";
        break;
    case LS_UNPATCH:
        snprintf(what, wn, "unpatch %s->%s", in, outs);
        snprintf(val, vn, "%" PRId64 "x%" PRId64, sp->kh, sp->kh);
        if (!*why) *why = "the image's positions laid back out as squares of the image; the other positions are dropped";
        break;
    case LS_LAST:
        snprintf(what, wn, "last %s->%s", in, outs);
        val[0] = '\0';
        if (!*why) *why = "keeps the last step's vector: after a recurrent layer it has seen the whole sequence";
        break;
    case LS_TMEAN:
        snprintf(what, wn, "mean %s->%s", in, outs);
        val[0] = '\0';
        if (!*why) *why = "the mean of the steps' (an image's squares') vectors: each counts the same";
        break;
    default:
        snprintf(what, wn, "%s", nmz_layer_type(l));
        val[0] = '\0';
        break;
    }
}

/* one line per part of a res(...) (recursively), after its own line */
static void explain_res_parts(const nmz_model_env *env, const nmz_layer *l, int depth) {
    int i;
    for (i = 0; i < nmz_layer_residual_count(l); i++) {
        const nmz_layer *p = nmz_layer_residual_part(l, i);
        char *what = nmz__aprintf("%*sf%d", 2 * depth, "", i), *d = nmz__layer_describe_dup(p);
        explain(env, what ? what : "f", nmz_layer_type(p), "[part]", d ? d : "(no memory for its description)");
        free(what);
        free(d);
        if (nmz_layer_residual_count(p)) explain_res_parts(env, p, depth + 1);
    }
}

/* one line per branch of a join and per part of it, after its own line; a block's attention */
static void explain_join_parts(const nmz_model_env *env, const nmz_layer *l) {
    int i, k;
    for (i = 0; i < nmz_layer_join_count(l); i++) {
        const nmz_join_branch *b = nmz_layer_join_branch(l, i);
        char what[64], d[200];
        int64_t prefix = 0;
        int ts = b->rank == 2; /* a diffusion model's timestep */
        if (b->rank == 3)
            snprintf(d, sizeof d, "image %" PRId64 "x%" PRId64 "x%" PRId64 " (channels x height x width)", b->shape[0], b->shape[1],
                     b->shape[2]);
        else if (ts) snprintf(d, sizeof d, "the noise's step t: its sinusoidal embedding (%" PRId64 " values), one position", b->shape[1]);
        else snprintf(d, sizeof d, "text (its ids)");
        snprintf(what, sizeof what, "  branch %d", i + 1);
        explain(env, what, b->rank == 3 ? "image" : ts ? "timestep" : "text", ts ? "[auto]" : "[yours]", d);
        for (k = 0; k < b->n_layers; k++) {
            const nmz_layer *p = b->layers[k];
            char *pd = nmz__layer_describe_dup(p);
            snprintf(what, sizeof what, "    %s", nmz_layer_type(p));
            explain(env, what, "", "[part]", pd ? pd : "(no memory for its description)");
            free(pd);
            if (p->ops->flags & NMZ_LAYER_PREFIX) prefix = nmz__layer_prefix(p);
            if (nmz_layer_attention_mode(p) >= 0) {
                attn_why((nmz_attn_mode)nmz_layer_attention_mode(p), prefix, d, sizeof d);
                explain(env, "      attention", nmz_attn_mode_name((nmz_attn_mode)nmz_layer_attention_mode(p)),
                        nmz_layer_attention_mode(p) == NMZ_ATTN_CAUSAL ? "[default]" : "[yours]", d);
            }
        }
    }
}

/* the inits used inside res(...), after the net is built */
static void explain_res_inits(const nmz_model_env *env, const nmz_layer *l, const char *prefix,
                              const char *(*reason)(int)) {
    int i;
    for (i = 0; i < nmz_layer_residual_count(l); i++) {
        const nmz_layer *p = nmz_layer_residual_part(l, i);
        char *what = nmz__aprintf("%s.f%d", prefix, i); /* (whole, however deep) */
        int init = nmz_layer_init_used(p);
        if (!what) continue;
        if (nmz_layer_residual_count(p)) explain_res_inits(env, p, what, reason);
        if (init >= 0) {
            char *w2 = nmz__aprintf("%s (%s)", what, nmz_layer_type(p));
            explain(env, w2 ? w2 : what, nmz_init_name((nmz_init)init), "[auto]", reason(init));
            free(w2);
        }
        free(what);
    }
}

/* the training settings of a numeric-sequence net that the text block
 * explains for text models */
static void explain_seq_settings(const nmz_model_env *env, const nmz_train_opts *o, unsigned mask) {
    char buf[32];
    snprintf(buf, sizeof buf, "%g", (double)o->clip_norm);
    explain(env, "clip norm", buf, (mask & NMZ_SET_CLIP) ? "[yours]" : "[default]",
            o->clip_norm > 0 ? "if the gradient's global L2 norm exceeds this, scale it down (exploding gradients)"
                             : "no gradient clipping");
}

/* ------------------------------------------------------------------ new */

/* --data NAME's file, whole (*path malloc'd): env->data_path's, or NAME itself. The callback writes into buffers of
 * the sizes it is given (cutting, like snprintf), so it is asked again with twice the room while its path or its
 * message fills its buffer. 0, or 1 with the error set (`what`: what is not available) */
int nmz__model_data_file(const nmz_model_env *env, const char *name, char **path, const char *what) {
    size_t n = 1024 + strlen(name);
    *path = NULL;
    if (!env || !env->data_path) {
        if (!(*path = nmz__strdup(name))) return nmz__fail(NMZ_ERR_NOMEM, "out of memory"), 1;
        return 0;
    }
    for (;;) {
        char *p = malloc(n), *err = malloc(n);
        int r;
        if (!p || !err) {
            free(p);
            free(err);
            return nmz__fail(NMZ_ERR_NOMEM, "out of memory"), 1;
        }
        snprintf(p, n, "%s", name);
        err[0] = '\0';
        r = env->data_path(name, p, n, err, n, env->user);
        if ((r ? strlen(err) : strlen(p)) + 1 >= n && n <= SIZE_MAX / 2) { /* it may have been cut: more room */
            free(p);
            free(err);
            n *= 2;
            continue;
        }
        if (r) {
            nmz__fail(NMZ_ERR_IO, "%s", err[0] ? err : what);
            free(p);
            free(err);
            return 1;
        }
        free(err);
        *path = p;
        return 0;
    }
}

/* a diffusion model's layer after the join: every position sees every other (the timestep is the last one), so
 * blocks attend fully and no recurrent layer reads them in order. 1, or 0 with the error set */
static int sees_every_position(const lspec *sp) {
    int k;
    if (IS_RECURRENT(sp->kind))
        return fail1("a diffusion model's positions are read together, not in order: use blocks (D:attn=full)%s", ""), 0;
    if (sp->kind == LS_BLOCK && sp->attn != NMZ_ATTN_FULL)
        return fail1("a diffusion model's blocks see every position (the image, the text and the timestep): write "
                     "D:attn=full%s", ""), 0;
    for (k = 0; k < sp->n_sub; k++)
        if (!sees_every_position(&sp->sub[k])) return 0;
    return 1;
}

/* join( ... ) LAYER... C:unpatch:k=K C:out: the image the join reads, laid back out (specs[tl->out_index] gets its
 * shape in in_shape and its first position in pad: from the end when the text comes before it). A diffusion model
 * (the only kind that writes an image after a join) gets the timestep as a third branch: its embedding's values,
 * a dense layer to the width. 1, or 0 with the error set */
static int join_image_out(lspec *specs, const text_layout *tl, int diffusion) {
    lspec *jn = &specs[0], *up = &specs[tl->out_index], *img = NULL, *ts;
    int b, k, text_first = 0;
    int64_t kp = 0, P, C, H, W;
    for (b = 0; b < jn->n_sub; b++) {
        if (jn->sub[b].in_rank == 3) img = &jn->sub[b];
        else text_first = !img;
    }
    for (k = 0; img && k < img->n_sub; k++)
        if (img->sub[k].kind == LS_PATCH) kp = img->sub[k].kh;
    if (!img || !kp) return fail1("C:unpatch:k=K lays out the join's image: join( text ... + image CxHxW D:patch:k=K )%s", ""), 0;
    C = img->in_shape[0];
    H = img->in_shape[1];
    W = img->in_shape[2];
    P = (H / kp) * (W / kp);
    if (H % up->kh || W % up->kh || nmz__mul64(H / up->kh, W / up->kh) != P) {
        nmz__fail(NMZ_ERR_ARG, "'%" PRId64 ":unpatch:k=%" PRId64 "': the join's image %" PRId64 "x%" PRId64 "x%" PRId64 " is %" PRId64
                  " squares of %" PRId64 "x%" PRId64 "; unpatch lays out as many (k=%" PRId64 ")", up->n, up->kh, C, H, W, P, kp, kp, kp);
        return 0;
    }
    if (!diffusion) {
        fail1("C:unpatch:k=K C:out: a model that writes an image after a join is a diffusion model: add --diffusion%s", "");
        return 0;
    }
    for (k = 1; k < tl->out_index; k++)
        if (!sees_every_position(&specs[k])) return 0;
    if (up->n != C) {
        nmz__fail(NMZ_ERR_ARG, "'%" PRId64 ":out': a diffusion model writes an image of the join's image's shape, %" PRId64 "x%" PRId64
                  "x%" PRId64 ": write %" PRId64 ":unpatch:k=%" PRId64 " %" PRId64 ":out", up->n, C, H, W, C, up->kh, C);
        return 0;
    }
    { /* room for one more branch */
        lspec *g = (size_t)jn->n_sub + 1 <= SIZE_MAX / sizeof *g ? realloc(jn->sub, ((size_t)jn->n_sub + 1) * sizeof *g) : NULL;
        if (!g) return nmz__fail(NMZ_ERR_NOMEM, "out of memory"), 0;
        jn->sub = g;
        ts = &jn->sub[jn->n_sub];
        memset(ts, 0, sizeof *ts);
        if (!(ts->sub = calloc(1, sizeof *ts->sub))) return nmz__fail(NMZ_ERR_NOMEM, "out of memory"), 0;
    }
    ts->kind = LS_BRANCH; /* the timestep: its sinusoidal embedding, a dense layer to the width (linear) */
    ts->in_rank = 2;
    ts->in_shape[0] = 1;
    ts->in_shape[1] = NMZ_TIMESTEP_FEATURES;
    ts->n = jn->n;
    ts->n_sub = 1;
    ts->sub[0].kind = LS_PROJ;
    ts->sub[0].n = jn->n;
    ts->sub[0].act = NMZ_ACT_LINEAR;
    ts->sub[0].act_set = 1;
    jn->n_sub++;
    up->in_shape[0] = C;
    up->in_shape[1] = H;
    up->in_shape[2] = W;
    up->pad = text_first ? -(P + 1) : 0; /* (the timestep after the image) */
    return 1;
}

nmz_status nmz_model_new(int argc, char *const *argv, const nmz_model_env *env, nmz_net **result) {
    lspec *specs = NULL;
    int n_specs = 0, i, rank = 0, loss_set = 0, rc = 1, has_conv = 0, last_dense = -1, pass;
    int64_t shape[NMZ_MAX_RANK], *dense_sizes = NULL;
    int norm_set = 0, seed_set = 0, n_dense = 0;
    int diffusion = 0; /* --diffusion: text to image */
    uint64_t seed = 0;
    unsigned mask = 0;
    nmz_loss loss = NMZ_LOSS_MSE;
    const char *loss_spec = NULL; /* huber, gaussian_nll, heads: the spec */
    nmz_norm norm = NMZ_NORM_NONE;
    nmz_quick q, qt;
    nmz_train_opts o, user;
    nmz_net *net = NULL;
    const char *input_text = NULL;
    char buf[160], what[200];
    const nmz_layer *prev;
    int is_text = 0, items = -1, items_set = 0, has_rnn = 0, V = 0, items_used = 0, has_tf = 0, n_blocks = 0;
    int64_t ctx_len = 0;
    int vocab_ascii = 0; /* --vocab ascii: printable ASCII and newline, fixed */
    int has_attn = 0, tied = 0, is_join = 0, gen_auto = 0;
    float min_share = 0.0f, warm_share = 0.0f; /* the schedule's shares of the run (nmz__schedule_shares) */
    int is_seq = 0, seq_linear = 0; /* a numeric sequence STEPSxFEATURES; its linear output */
    const char *data = NULL;
    nmz_vocab *vocab = NULL;
    nmz_bpe *bpe = NULL;
    int bpe_size = 0;
    nmz_bpe_rules bpe_rules = nmz_bpe_rules_defaults(); /* --digits --max-repeat --symbols-apart (round 6a) */
    int bpe_rules_set = 0, n_require = 0, n_req_file = 0;
    const char *req_path = NULL;  /* --required FILE */
    const char **require = NULL;  /* --require TOKEN, each */
    char **req_file = NULL;       /* the tokens --required FILE lists */
    char *req_file_path = NULL;
    const char *tok_path = NULL;
    size_t n_chars = 0, n_bad = 0, n_removed = 0, bpe_bytes = 0;
    unsigned tnorm = 0;
    char *data_file = NULL; /* --data's file (nmz__model_data_file) */
    char *from_big = NULL;  /* where the first width comes from, when the input as written is longer than its buffer */
    char **pos_args = NULL; /* the layers as written (parsed once the input is known) */
    char **keep = NULL;     /* each res( ... ) made one argument */
    int n_pos = 0, n_keep = 0;
    int64_t img_out = 0; /* C of an image output, C:out */
    text_layout tl;
    int64_t gen_length = 0;
    int gen_set = 0, data_flag = 0;
    double gen_temp = 0;
    const char *gen_end = NULL, *chat_user = NULL, *chat_agent = NULL;
    memset(&tl, 0, sizeof tl);

    if (!result) return nmz__fail(NMZ_ERR_ARG, "nmz_model_new: result is NULL");
    *result = NULL;
    memset(&user, 0, sizeof user); /* (freed at out, whatever happens before it is filled) */
    nmz__fail(NMZ_ERR_ARG, "%s", ""); /* the error of this call, if any, starts empty */

    specs = calloc((size_t)argc + 16, sizeof *specs);
    dense_sizes = calloc((size_t)argc + 16, sizeof *dense_sizes);
    pos_args = calloc((size_t)argc + 20, sizeof *pos_args);
    keep = calloc((size_t)argc + 1, sizeof *keep);
    require = calloc((size_t)argc + 1, sizeof *require);
    if (!specs || !dense_sizes || !pos_args || !keep || !require) {
        fail1("out of memory%s", NULL);
        goto out;
    }
    memset(&user, 0, sizeof user);
    user = nmz_train_defaults();
    for (i = 0; i < argc; i++) {
        const char *a = argv[i];
        if (is_option(a)) {
            int r = nmz_train_option(argc, argv, &i, &user, &mask);
            const char *v;
            if (r < 0) goto out;
            if (r) continue;
            if (!strcmp(a, "--data")) { /* not needed to create a model (refused after the layers, so an
                                                * old command hears its new form first) */
                if (!opt_value(argc, argv, &i)) goto out;
                data_flag = 1;
            } else if (!strcmp(a, "--length")) { /* generation settings stored with the model */
                int64_t gl;
                if (!(v = opt_value(argc, argv, &i))) goto out;
                if (!parse_int(v, 1, INT64_MAX, &gl)) {
                    fail1("--length needs the number of characters (tokens) to generate, a positive integer, got '%s'", v);
                    goto out;
                }
                gen_length = gl;
                gen_set = 1;
            } else if (!strcmp(a, "--temperature")) {
                if (!(v = opt_value(argc, argv, &i))) goto out;
                /* (any finite float above 0, as generation takes: 2.3.0; above 1000 was refused before) */
                if (!parse_double(v, &gen_temp) || !(gen_temp > 0) || !isfinite((float)gen_temp)) {
                    fail1("--temperature must be > 0 (0.7 is the default; < 1 safer, > 1 wilder), got '%s'", v);
                    goto out;
                }
                gen_set = 1;
            } else if (!strcmp(a, "--end")) {
                if (!(gen_end = opt_value(argc, argv, &i))) goto out;
                if (!*gen_end) {
                    fail1("--end needs a text: generation stops when the model writes it (e.g. --end \"_done_\")%s", "");
                    goto out;
                }
                gen_set = 1;
            } else if (!strcmp(a, "--chat-user") || !strcmp(a, "--chat-agent")) { /* chat's turn format */
                if (!(v = opt_value(argc, argv, &i))) goto out;
                if (!*v) {
                    fail1("%s needs a text, e.g. --chat-user \"User said:\\n\" --chat-agent \"Agent said:\\n\"", a);
                    goto out;
                }
                if (a[7] == 'u') chat_user = v;
                else chat_agent = v;
                gen_set = 1;
            } else if (!strcmp(a, "--bpe")) { /* a byte-level BPE tokenizer of N tokens, trained on --data */
                if (!(v = opt_value(argc, argv, &i))) goto out;
                int64_t bs = 0;
                if (!parse_int(v, 257, NMZ_MAX_VOCAB, &bs)) { /* (token ids are floats: 2^24 at most) */
                    nmz__fail(NMZ_ERR_ARG, "--bpe N: a byte-level tokenizer has 257 .. %d tokens (256 bytes, merges, "
                              "<|endoftext|>), got '%s'", NMZ_MAX_VOCAB, v);
                    goto out;
                }
                bpe_size = (int)bs;
            } else if (!strcmp(a, "--digits")) { /* how a tokenizer --bpe learns cuts numbers */
                int64_t d = 0;
                if (!(v = opt_value(argc, argv, &i))) goto out;
                if (!strcmp(v, "grouped")) bpe_rules.digits = NMZ_BPE_DIGITS_GROUPED;
                else if (!strcmp(v, "runs")) bpe_rules.digits = NMZ_BPE_DIGITS_RUNS;
                else if (parse_int(v, 1, NMZ_BPE_DIGITS_RUNS - 1, &d)) bpe_rules.digits = (int)d;
                else {
                    nmz__fail(NMZ_ERR_ARG, "--digits takes grouped (a number with the space before it, as GPT-2 cuts it), "
                              "runs (each run of digits alone) or N, the most digits a token holds (1 to %d; 1: each "
                              "digit alone), got '%s'", NMZ_BPE_DIGITS_RUNS - 1, v);
                    goto out;
                }
                bpe_rules_set = 1;
            } else if (!strcmp(a, "--max-repeat")) { /* the longest run of one symbol a token may hold */
                int64_t m = 0;
                if (!(v = opt_value(argc, argv, &i))) goto out;
                if (!parse_int(v, 0, INT_MAX, &m)) {
                    fail1("--max-repeat N: the longest run of one repeated symbol (such as ..... or -----) a token may "
                          "hold, 0 for any length, got '%s'", v);
                    goto out;
                }
                bpe_rules.max_repeat = (int)m;
                bpe_rules_set = 1;
            } else if (!strcmp(a, "--symbols-apart") || !strcmp(a, "--no-symbols-apart")) {
                bpe_rules.symbols_apart = a[2] == 's';
                bpe_rules_set = 1;
            } else if (!strcmp(a, "--required")) { /* a file of tokens the vocabulary must hold */
                if (!(req_path = opt_value(argc, argv, &i))) goto out;
                if (!*req_path) {
                    fail1("--required needs a FILE: one token per line that the vocabulary must hold%s", "");
                    goto out;
                }
            } else if (!strcmp(a, "--require")) { /* one token the vocabulary must hold, as it is */
                if (!(v = opt_value(argc, argv, &i))) goto out;
                if (!*v) {
                    fail1("--require needs a TOKEN that the vocabulary must hold%s", "");
                    goto out;
                }
                require[n_require++] = v;
            } else if (!strcmp(a, "--tokenizer")) { /* GPT-2's vocab.json + merges.txt (a directory), or a model's */
                if (!(tok_path = opt_value(argc, argv, &i))) goto out;
            } else if (!strcmp(a, "--strip-diacritics")) {
                tnorm |= NMZ_TEXT_STRIP_DIACRITICS;
            } else if (!strcmp(a, "--unify-alef")) {
                tnorm |= NMZ_TEXT_UNIFY_ALEF;
            } else if (!strcmp(a, "--vocab")) { /* a fixed vocabulary */
                if (!(v = opt_value(argc, argv, &i))) goto out;
                if (!*v) {
                    fail1("--vocab needs `ascii` (printable ASCII and newline) or a FILE whose characters make the "
                          "vocabulary%s", "");
                    goto out;
                }
                vocab_ascii = !strcmp(v, "ascii");
                data = vocab_ascii ? NULL : v; /* --vocab FILE builds it from the file */
            } else if (!strcmp(a, "--diffusion")) {
                diffusion = 1;
            } else if (!strcmp(a, "--items") || !strcmp(a, "--no-items")) {
                items = !strcmp(a, "--items");
                items_set = 1;
            } else if (!strcmp(a, "--loss")) {
                if (!(v = opt_value(argc, argv, &i))) goto out;
                if (nmz_loss_spec_parse(v, &loss, NULL, 0, NULL) != NMZ_OK) {
                    lib_fail("--loss");
                    goto out;
                }
                loss_spec = v;
                loss_set = 1;
            } else if (!strcmp(a, "--normalize")) {
                if (!(v = opt_value(argc, argv, &i))) goto out;
                if (nmz_norm_parse(v, &norm) != NMZ_OK) {
                    lib_fail("--normalize");
                    goto out;
                }
                norm_set = 1;
            } else if (!strcmp(a, "--seed")) {
                if (!(v = opt_value(argc, argv, &i))) goto out;
                if (!parse_u64(v, &seed)) {
                    fail1("--seed needs a non-negative integer, got '%s'", v);
                    goto out;
                }
                seed_set = 1;
            } else {
                fail1("unknown option '%s' for new (see `help new`)", a);
                goto out;
            }
        } else if (!input_text) {
            input_text = a;
        } else {
            pos_args[n_pos++] = (char *)a;
        }
    }
    if (env && env->ready && env->ready(env->user)) { /* e.g. the program's --device: it reports its own error */
        nmz__fail(NMZ_ERR_STATE, "%s", "");
        goto out;
    }
    if (!nmz__model_group_res(pos_args, &n_pos, keep, &n_keep)) goto out;
    if (nmz__model_old_form(input_text, pos_args, n_pos)) goto out; /* said in the current form */
    {
        int64_t w = 0; /* the width reaching the first layer (a text model's: embed's) */
        int map = 0, check = 1;
        char from0[64] = "embed", *from = from0; /* (64: the labels written into it, a number and a word) */
        size_t from_n = sizeof from0;
        if (nmz__model_is_join(input_text)) { /* join( image ... + text LEN D:embed ) LAYER... V:out */
            memmove(pos_args + 1, pos_args, (size_t)n_pos * sizeof *pos_args);
            pos_args[0] = (char *)input_text;
            if (!nmz__model_parse_join(pos_args, n_pos + 1, specs, &n_specs, &tl)) goto out;
            memmove(pos_args, pos_args + 1, (size_t)n_pos * sizeof *pos_args);
            w = specs[0].n; /* every branch's width */
            snprintf(from, from_n, "the join");
            if (tl.image_out && !join_image_out(specs, &tl, diffusion)) goto out;
            img_out = tl.image_out;
        } else if (input_text && !strcmp(input_text, "text")) { /* new text LEN D:embed LAYER... V:out */
            if (!nmz__model_parse_text(pos_args, n_pos, specs, &n_specs, &tl)) goto out;
            if (tl.image_out) {
                fail1("C:unpatch:k=K lays a join's image positions back out as an image: join( text LEN D:embed + image "
                      "CxHxW D:patch:k=K ) LAYER... C:unpatch:k=K C:out%s", "");
                goto out;
            }
        } else if (input_text && nmz__model_is_patches(pos_args, n_pos)) { /* CxHxW N:patch:k=K ... OUT */
            int r = 0;
            int64_t sh[NMZ_MAX_RANK];
            if (!nmz__model_parse_input(input_text, &r, sh) || r != 3) {
                fail1("N:patch cuts an image: an input like 1x28x28 or 3x32x32 (channels x height x width), got '%s'",
                      input_text);
                goto out;
            }
            if (!nmz__model_parse_patches(pos_args, n_pos, sh[0], sh[1], sh[2], specs, &n_specs, 0)) goto out;
            if (!input_from(&from, &from_n, &from_big, input_text)) goto out;
        } else if (input_text && nmz__model_is_series(pos_args, n_pos)) { /* STEPSxFEATURES N:proj ... N:last HEAD */
            int64_t steps = 0, feats = 0;
            if (sscanf(input_text, "%" SCNd64 "x%" SCNd64, &steps, &feats) != 2 || strchr(strchr(input_text, 'x') + 1, 'x')) {
                fail1("a time-series model takes its input as STEPSxFEATURES (e.g. new 64x4 32:lstm 32:last 1), got '%s'",
                      input_text);
                goto out;
            }
            if (!nmz__model_parse_series(pos_args, n_pos, steps, feats, specs, &n_specs, 0)) goto out;
            w = feats;
            snprintf(from, from_n, "the input's features");
        } else {
            int r = 0;
            int64_t sh[NMZ_MAX_RANK];
            const char *last = n_pos ? pos_args[n_pos - 1] : "";
            size_t nd = strspn(last, "0123456789");
            if (nd && !strcmp(last + nd, ":out")) img_out = (int64_t)strtoll(last, NULL, 10); /* C:out: the image the last layer gives */
            for (i = 0; i < n_pos - (img_out > 0); i++) {
                if (!nmz__model_parse_layer(pos_args[i], &specs[n_specs])) goto out;
                n_specs++;
            }
            check = input_text && nmz__model_parse_input(input_text, &r, sh); /* else said below */
            if (check) {
                w = sh[0]; /* N, or the channels of an image */
                map = r == 3;
                if (!input_from(&from, &from_n, &from_big, input_text)) goto out;
            }
        }
        if (check && !nmz__model_check_widths(specs, n_specs, &w, &map, from, from_n)) goto out;
        if (img_out && !tl.image_out && (!map || w != img_out)) {
            if (!map)
                nmz__fail(NMZ_ERR_ARG, "'%s': an image output follows image layers (conv, pool, bn, res( ... )), not %s",
                          pos_args[n_pos - 1], from);
            else
                nmz__fail(NMZ_ERR_ARG, "'%s': the image reaching it has %" PRId64 " channels (from %s); write %" PRId64 ":out",
                          pos_args[n_pos - 1], w, from, w);
            goto out;
        }
    }
    if (diffusion && !tl.image_out) {
        fail1("--diffusion: a diffusion model reads a text and an image and writes the image: join( text LEN D:embed + "
              "image CxHxW D:patch:k=K ) LAYER... C:unpatch:k=K C:out --diffusion%s", "");
        goto out;
    }
    if (data_flag) {
        fail1("--data is not needed by new: a text model's vocabulary is printable ASCII and newline by default "
              "(--vocab ascii), or the characters of a file (--vocab FILE; with --bpe N, the text the tokenizer "
              "learns from)%s",
              "");
        goto out;
    }
    if (!input_text || n_specs == 0) {
        fail1("usage: new INPUT LAYER... [options]   e.g. `new 2 4 1`, `new 1x28x28 8:conv:k=3 8:pool:k=2 10:softmax`, "
                 "or `new --preset mnist-cnn` (see `help new`)%s", NULL);
        goto out;
    }
    is_join = nmz__model_is_join(input_text);
    is_text = !strcmp(input_text, "text") || is_join; /* a join writes text */
    if (is_join && norm_set && norm != NMZ_NORM_NONE) {
        fail1("--normalize: a join model reads its images as values 0..1 and its text as ids, as they are%s", "");
        goto out;
    }
    if (gen_set && !is_text) {
        fail1("--length, --temperature, --end, --chat-user and --chat-agent are a text model's generation settings%s", "");
        goto out;
    }
    if ((bpe_rules_set || req_path || n_require) && (!is_text || !bpe_size)) {
        fail1("--digits, --max-repeat, --symbols-apart, --no-symbols-apart, --required and --require are rules for a "
              "tokenizer that new learns: give --bpe N --vocab FILE with them%s", "");
        goto out;
    }
    if (is_text) {
        rank = 1;
        shape[0] = NMZ_ANY_LENGTH;
        if (!data && !tok_path && !bpe_size) vocab_ascii = 1; /* printable ASCII and newline by default */
        if (tok_path || bpe_size) { /* byte-level BPE instead of characters */
            if (tok_path && bpe_size) {
                fail1("give --bpe N (train a tokenizer on --vocab FILE) or --tokenizer PATH (use one), not both%s", NULL);
                goto out;
            }
            if (tok_path && (data || vocab_ascii)) {
                fail1("--tokenizer PATH brings its own vocabulary: leave --vocab out%s", NULL);
                goto out;
            }
            if (bpe_size && !data) {
                fail1("--bpe N learns the tokenizer from a text: --vocab FILE%s", NULL);
                goto out;
            }
            if (items_set && items) {
                fail1("--items: a BPE model reads running text (separate items with <|endoftext|>)%s", NULL);
                goto out;
            }
            if (tok_path) {
                if (nmz__load_tokenizer(tok_path, &bpe) != NMZ_OK) goto out;
            } else {
                static const char *const specials[1] = {"<|endoftext|>"};
                nmz_bpe_build_opts bo = nmz_bpe_build_defaults();
                const char **req_all;
                int k;
                if (nmz__model_data_file(env, data, &data_file, "the data set for the tokenizer is not available")) goto out;
                if (req_path) {
                    if (nmz__model_data_file(env, req_path, &req_file_path, "the file of required tokens is not available"))
                        goto out;
                    if (nmz_bpe_required_read(req_file_path, &req_file, &n_req_file) != NMZ_OK) goto out;
                }
                if (!(req_all = malloc(((size_t)n_req_file + (size_t)n_require + 1) * sizeof *req_all))) {
                    fail1("out of memory%s", "");
                    goto out;
                }
                for (k = 0; k < n_req_file; k++) req_all[k] = req_file[k];
                for (k = 0; k < n_require; k++) req_all[n_req_file + k] = require[k];
                bo.vocab_size = bpe_size;
                bo.rules = bpe_rules;
                bo.specials = specials;
                bo.n_specials = 1;
                bo.required = req_all;
                bo.n_required = n_req_file + n_require;
                k = nmz_bpe_build_file(&bpe, data_file, data, &bo, &bpe_bytes) != NMZ_OK;
                free(req_all);
                if (k) goto out;
            }
            V = nmz_bpe_size(bpe);
            items_used = 0;
            rank = 1;
            shape[0] = NMZ_ANY_LENGTH;
            goto text_ready;
        }
        if (vocab_ascii) { /* newline and U+0020..U+007E, whatever the data; a character outside it is refused at
                            * training with its position */
            uint32_t cps[96];
            uint64_t counts[96];
            int k;
            cps[0] = '\n';
            for (k = 0; k < 95; k++) cps[k + 1] = (uint32_t)(0x20 + k);
            for (k = 0; k < 96; k++) counts[k] = 1;
            items_used = items_set ? items > 0 : 0;
            if (nmz_vocab_create(&vocab, 96, cps, counts, items_used) != NMZ_OK) goto out;
            V = vocab->size;
            goto text_ready;
        }
        if (nmz__model_data_file(env, data, &data_file, "the data set for the vocabulary is not available")) goto out;
        if (text_vocab(data_file, items, tnorm, &vocab, &items_used, &n_chars, &n_bad, &n_removed)) {
            if (!strncmp(data, "data/", 5)) /* the books the program's data-text target downloads */
                nmz__fail(nmz__last_status(),
                          "%s\n       (%s comes with `cmake --build build --target data-text`, or pass another --vocab FILE)",
                          nmz_last_error(), data);
            goto out;
        }
        V = vocab->size;
    text_ready:
        if (tl.out_n && tl.out_n != V) { /* the output's number is the vocabulary's size */
            if (bpe)
                nmz__fail(NMZ_ERR_ARG, "%" PRId64 ":out: the tokenizer has %d tokens; write %d:out", tl.out_n, V, V);
            else if (vocab_ascii)
                nmz__fail(NMZ_ERR_ARG, "%" PRId64 ":out: the vocabulary has %d characters (printable ASCII and newline, --vocab "
                          "ascii); write %d:out", tl.out_n, V, V);
            else
                nmz__fail(NMZ_ERR_ARG, "%" PRId64 ":out: the vocabulary has %d characters (those of %s); write %d:out", tl.out_n, V,
                          data, V);
            goto out;
        }
    } else if (!nmz__model_parse_input(input_text, &rank, shape)) {
        fail1("the input must be a size like 784, a shape like 1x28x28, or `text`, got '%s'", input_text);
        goto out;
    }
    if (tnorm && !is_text) {
        fail1("--strip-diacritics/--unify-alef apply to text models only%s", NULL);
        goto out;
    }
    if (!is_text) is_seq = numeric_sequence(input_text, specs, n_specs, &rank, shape);
    for (i = 0; i < n_specs; i++) {
        if (IS_TF(specs[i].kind)) {
            has_tf = 1;
            has_attn |= specs[i].kind == LS_BLOCK;
            n_blocks += specs[i].kind == LS_BLOCK;
            if (specs[i].kind == LS_POS && (ctx_len == 0 || specs[i].n < ctx_len)) ctx_len = specs[i].n;
        }
        has_rnn |= IS_RECURRENT(specs[i].kind);
        tied |= specs[i].tied;
        if (specs[i].kind == LS_DENSE && specs[i].n == VOCAB_UNITS) { /* a text model's output */
            specs[i].n = V;
            specs[i].act = NMZ_ACT_SOFTMAX;
        }
    }
    res_part_defaults(specs, n_specs, 0);
    { /* what the parts of res(...) hold counts like the layers outside it */
        spec_scan f;
        memset(&f, 0, sizeof f);
        scan_specs(specs, n_specs, &f);
        has_rnn |= f.rnn && (is_text || is_seq);
        if (f.conv) has_conv = 1;
        if (is_text) {
            has_tf |= f.tf;
            has_attn |= f.attn;
        }
    }
    if (is_text && !tl.blocks) has_tf = has_attn = 0; /* the output's LayerNorm alone is not a Transformer */
    if (is_join) { /* the blocks of the branches count; the text's length is the context */
        int b, k;
        for (b = 0; b < specs[0].n_sub; b++)
            for (k = 0; k < specs[0].sub[b].n_sub; k++) n_blocks += specs[0].sub[b].sub[k].kind == LS_BLOCK;
        has_tf = has_attn = n_blocks > 0;
        ctx_len = tl.length;
    }
    for (i = 0; i < n_specs; i++) {
        if (specs[i].kind == LS_CONV || specs[i].kind == LS_POOL) has_conv = 1;
        if (specs[i].kind == LS_DENSE) {
            last_dense = i;
            dense_sizes[++n_dense] = specs[i].n;
        }
    }
    if (!img_out && last_dense != n_specs - 1) {
        fail1("the last layer must be a dense layer (the output), e.g. 10:softmax%s", NULL);
        goto out;
    }
    if (has_conv && rank != 3) {
        fail1("conv/pool layers need an image input shape like 1x28x28 (got '%s')", input_text);
        goto out;
    }

    /* defaults */
    dense_sizes[0] = 1;
    for (i = 0; i < rank; i++) { /* (past int64_t: refused when the net is made) */
        int64_t p = nmz__mul64(dense_sizes[0], shape[i] ? shape[i] : V);
        dense_sizes[0] = p < 0 ? INT64_MAX : p;
    }
    if (img_out) dense_sizes[++n_dense] = dense_sizes[0]; /* (the defaults' "output": an image's values) */
    if (nmz_quick_defaults(n_dense + 1, dense_sizes, &q) != NMZ_OK) {
        lib_fail("new");
        goto out;
    }
    for (i = 0; i < n_specs; i++) {
        if (specs[i].act_set) continue;
        if (i == last_dense && is_seq && q.output_act == NMZ_ACT_SIGMOID) seq_linear = 1; /* a forecast */
        if (specs[i].kind == LS_CONV) specs[i].act = NMZ_ACT_RELU;
        if (specs[i].kind == LS_DENSE)
            specs[i].act = i == last_dense ? (seq_linear ? NMZ_ACT_LINEAR : q.output_act)
                                           : (has_conv || has_rnn || is_seq ? NMZ_ACT_RELU : q.hidden_act);
    }
    if (img_out ? loss_set && loss != NMZ_LOSS_L1 && loss != NMZ_LOSS_MSE : loss == NMZ_LOSS_L1) {
        fail1(img_out ? "--loss: an image output trains with l1 or mse (the mean absolute or squared error of its "
                        "values)%s"
                      : "--loss l1 is for an image output, e.g. new 3x64x64 res( 64:conv:k=3 3:conv:k=3 ) 3:out%s",
              "");
        goto out;
    }
    if (img_out) {
        if (!loss_set) loss = diffusion ? NMZ_LOSS_MSE : NMZ_LOSS_L1; /* (a diffusion model predicts the noise) */
        loss_spec = loss == NMZ_LOSS_L1 ? "l1" : "mse";
        loss = loss == NMZ_LOSS_L1 ? NMZ_LOSS_L1 : NMZ_LOSS_IMAGE_MSE;
        if (norm_set && norm != NMZ_NORM_NONE) {
            fail1("--normalize: an image output's model reads and writes pixels 0..1 as they are%s", "");
            goto out;
        }
    } else {
        if (!loss_set) loss = specs[last_dense].act == NMZ_ACT_SOFTMAX ? NMZ_LOSS_CROSS_ENTROPY : NMZ_LOSS_MSE;
        if (NMZ__HOST_LOSS(loss) && forecast_loss_layers(is_text, &specs[last_dense], loss_spec)) goto out;
    }
    nmz_quick_train_defaults(loss, &qt);
    o = qt.train;
    if (has_conv) {
        o.optimizer = NMZ_OPT_ADAM;
        o.learning_rate = 0.001f;
        o.max_epochs = 10;
        if (!norm_set && !img_out) norm = NMZ_NORM_ZSCORE;
    } else if (is_text) {
        o.optimizer = NMZ_OPT_ADAM;
        o.learning_rate = 0.003f;
        o.max_epochs = 30;
        o.target_loss = 0;
    } else if (is_seq) { /* numeric sequences */
        o.optimizer = NMZ_OPT_ADAM;
        o.learning_rate = 0.001f;
        o.max_epochs = 50;
        o.clip_norm = has_rnn ? 5.0f : 1.0f;
    }
    if (is_text) { /* recurrent defaults: clipping, validation, early stopping */
        o.seq_len = tl.length; /* the text length written first (a Transformer's context) */
        o.carry_state = !items_used;
        o.val_fraction = 0.1f;
        o.clip_norm = has_rnn ? 5.0f : 0.0f;
        o.patience = 3;
        o.shuffle = !o.carry_state;
    }
    if (is_text && has_tf) { /* Transformer defaults */
        o.optimizer = NMZ_OPT_ADAMW;
        o.learning_rate = 0.001f;
        o.max_epochs = 20;
        o.schedule = NMZ_SCHED_WARMUP_COSINE;
        o.batch_size = 32;
        if (ctx_len) o.seq_len = ctx_len;
        o.carry_state = 0; /* attention sees its whole window; nothing to carry between batches */
        o.shuffle = 1;
        o.clip_norm = 1.0f;
        o.weight_decay = 0.1f;
        o.decay_all = 0;
    }
    if (is_join) { /* each row an image and its text: nothing carries from one to the next */
        if ((mask & NMZ_SET_CARRY) && user.carry_state) {
            fail1("--carry: a join model reads each image with its own text; nothing carries between rows%s", "");
            goto out;
        }
        o.carry_state = 0;
        o.shuffle = 1;
        if (!gen_length && !img_out) gen_length = tl.length - 1, gen_set = gen_auto = 1; /* a caption stops at its end, at the latest here */
    }
    if ((mask & NMZ_SET_CARRY) && user.carry_state && has_attn) {
        fail1("--carry does not apply to attention: a Transformer sees its whole context window in every sequence "
                 "(the KV cache is only used when generating)%s", NULL);
        goto out;
    }
    if (mask & NMZ_SET_VAL) o.val_fraction = user.val_fraction;
    if (mask & NMZ_SET_CLIP) o.clip_norm = user.clip_norm;
    if (mask & NMZ_SET_CARRY) {
        o.carry_state = user.carry_state;
        if (!(mask & NMZ_SET_SHUFFLE)) o.shuffle = !o.carry_state;
    }
    if (mask & NMZ_SET_PATIENCE) o.patience = user.patience;
    if (mask & NMZ_SET_SEQLEN) o.seq_len = user.seq_len;
    if (mask & NMZ_SET_LR) o.learning_rate = user.learning_rate;
    if (mask & NMZ_SET_MOMENTUM) o.momentum = user.momentum;
    if (mask & NMZ_SET_BATCH) o.batch_size = user.batch_size;
    if (mask & NMZ_SET_EPOCHS) o.max_epochs = user.max_epochs;
    if (mask & NMZ_SET_TARGET) o.target_loss = user.target_loss;
    if (mask & NMZ_SET_SHUFFLE) o.shuffle = user.shuffle;
    if (mask & NMZ_SET_OPTIMIZER) {
        o.optimizer = user.optimizer;
        if (!(mask & NMZ_SET_LR))
            o.learning_rate = o.optimizer == NMZ_OPT_SGD ? qt.train.learning_rate : 0.001f;
        /* AdamW chosen by hand: decay 0.01, the usual default */
        if (o.optimizer == NMZ_OPT_ADAMW && o.weight_decay == 0.0f && !(mask & NMZ_SET_DECAY)) o.weight_decay = 0.01f;
    }
    if (mask & NMZ_SET_BETAS) {
        o.beta1 = user.beta1;
        o.beta2 = user.beta2;
        o.epsilon = user.epsilon;
    }
    if (mask & NMZ_SET_SCHEDULE) {
        o.schedule = user.schedule;
        o.step_size = user.step_size;
        o.gamma = user.gamma;
        o.min_lr = user.min_lr;
        o.min_lr_fraction = user.min_lr_fraction;
        o.n_lr_steps = user.n_lr_steps; /* --lr-steps: its steps too */
        o.lr_steps = user.lr_steps;
        o.lr_step_epochs = user.lr_step_epochs;
    }
    if (mask & NMZ_SET_DECAY) {
        o.weight_decay = user.weight_decay;
        o.decay_all = user.decay_all;
    }
    nmz__schedule_shares(o.schedule, is_text, has_tf, &min_share, &warm_share);
    if (min_share > 0.0f && !(mask & NMZ_SET_SCHEDULE)) { /* a share of the rate each run uses */
        o.min_lr_fraction = min_share;
        o.min_lr = o.learning_rate * min_share; /* the same for a reader before 2.1.0, which takes min_lr */
    }
    if (ctx_len && o.seq_len > ctx_len) {
        nmz__fail(NMZ_ERR_ARG, "sequence length %" PRId64 " is longer than the model's text length %" PRId64 " (the number after `text`)",
                  o.seq_len, ctx_len);
        goto out;
    }
    if (mask & NMZ_SET_WARMUP) {
        o.warmup_steps = user.warmup_steps;
        o.warmup_fraction = user.warmup_fraction;
    } else if (warm_share > 0.0f) {
        /* a share of each run's updates (at least 10); for a reader before 2.1.0, which takes warmup_steps, the
         * same estimated from the text's size (items are one sequence each) */
        o.warmup_fraction = warm_share;
        int nl = vocab && items_used ? nmz_vocab_index(vocab, '\n') : -1;
        double seqs = (nl >= 0 ? (double)vocab->counts[nl] : (double)n_chars / (o.seq_len > 0 ? o.seq_len : 64)) *
                      (1.0 - o.val_fraction);
        double total = ceil(seqs / o.batch_size) * o.max_epochs;
        o.warmup_steps = (int64_t)(total * warm_share > 10 ? total * warm_share : 10);
    }

    /* build, explaining as we go */
    if (!seed_set) seed = nmz_random_seed(); /* new weights each time unless --seed N */
    /* first measured: the layers shaped, nothing allocated and nothing said, so a model that does not fit in
     * memory (or an absurd description) is refused with what it needs before anything is allocated; then built */
    for (pass = 0; pass < 2; pass++) {
        const nmz_model_env *ev = pass ? env : NULL;
        if (!pass) nmz__measure_begin();
        if (nmz_net_create(&net, rank, shape, seed) != NMZ_OK) {
            lib_fail("new");
            goto out;
        }
        if (is_join)
            say(ev, "Input join   per sample: each branch's input in a row, the text's %s as ids 0..%d\n",
                bpe ? "BPE tokens" : "characters", V - 1);
        else if (is_text)
            say(ev, "Input text   %s as ids 0..%d\n", bpe ? "byte-level BPE tokens" : "characters (Unicode code points)", V - 1);
        else if (rank == 3)
            say(ev, "Input %s   %" PRId64 " channel(s) of %" PRId64 "x%" PRId64 " per sample\n", input_text, shape[0], shape[1], shape[2]);
        else if (is_seq)
            say(ev, "Input %s   %" PRId64 " steps of %" PRId64 " number%s per sample (a numeric sequence, not token ids)\n", input_text,
                shape[0], shape[1], shape[1] == 1 ? "" : "s");
        else
            say(ev, "Input %s   %" PRId64 " value(s) per sample\n", input_text, shape[0]);
        for (i = 0; i < n_specs; i++) {
            lspec *sp = &specs[i];
            nmz_layer *l = NULL;
            int is_out = i == last_dense, before = nmz_net_layer_count(net);
            prev = before ? nmz_net_layer(net, before - 1) : NULL;
            if (sp->kind == LS_DENSE && prev && prev->out_rank > 1 && !is_text) {
                if (nmz_net_add(net, nmz_layer_flatten()) != NMZ_OK) goto libfail;
                prev = nmz_net_layer(net, nmz_net_layer_count(net) - 1);
                shape_str(buf, sizeof buf, prev, 0);
                snprintf(what, sizeof what, "flatten %s->%" PRId64, buf, prev->out_shape[0]);
                explain(ev, what, "", "[auto]", "dense layers need a flat vector: the maps are laid out in one row");
            }
            if (sp->kind == LS_UNPATCH) { /* every position to C·k·k values first */
                if (nmz_net_add(net, nmz_layer_dense(sp->n * sp->kh * sp->kh, sp->init)) != NMZ_OK) goto libfail;
                prev = nmz_net_layer(net, nmz_net_layer_count(net) - 1);
                shape_str(buf, sizeof buf, prev, 0);
                snprintf(what, sizeof what, "dense %s->Tx%" PRId64, buf, prev->out_shape[1]);
                explain(ev, what, "linear", "[auto]", "unpatch's: every position to the values of one square (C*k*k)");
            }
            if (sp->kind == LS_PATCH) { /* the image's squares first, each one row */
                char pval[48], pwhy[160]; /* (numbers in fixed words: they fit) */
                if (nmz_net_add(net, nmz_layer_patches(sp->kh)) != NMZ_OK) goto libfail;
                prev = nmz_net_layer(net, nmz_net_layer_count(net) - 1);
                shape_str(buf, sizeof buf, prev, 0);
                snprintf(what, sizeof what, "patches %s->%" PRId64 "x%" PRId64, buf, prev->out_shape[0], prev->out_shape[1]);
                snprintf(pval, sizeof pval, "%" PRId64 "x%" PRId64, sp->kh, sp->kh);
                snprintf(pwhy, sizeof pwhy, "the image cut into %" PRId64 " squares of %" PRId64 "x%" PRId64 ", each laid out in one row",
                         prev->out_shape[0], sp->kh, sp->kh);
                explain(ev, what, pval, "[yours]", pwhy);
            }
            switch (sp->kind) {
            case LS_DENSE:
                l = sp->tied == 2 ? nmz_layer_tied_output_nobias(sp->n)
                    : sp->tied    ? nmz_layer_tied_output(sp->n)
                                  : nmz_layer_dense(sp->n, sp->init);
                break;
            case LS_POS: l = nmz_layer_posenc(sp->posk, sp->n); break;
            case LS_BLOCK: l = make_block(sp); break;
            case LS_LN: l = nmz_layer_layernorm(); break;
            case LS_CONV: l = nmz_layer_conv2d(sp->n, sp->kh, sp->kw, sp->stride, sp->pad, sp->init); break;
            case LS_POOL: l = make_pool(sp); break;
            case LS_DROPOUT: l = nmz_layer_dropout(sp->rate); break;
            case LS_EMBED: l = nmz_layer_embedding(V, sp->n, sp->init); break;
            case LS_RNN: l = nmz_layer_rnn(sp->n, sp->init); break;
            case LS_LSTM: l = nmz_layer_lstm(sp->n, sp->init, sp->fb_set ? sp->forget_bias : NMZ_LSTM_FORGET_BIAS); break;
            case LS_GRU: l = nmz_layer_gru(sp->n, sp->init); break;
            case LS_UNPATCH: l = nmz_layer_unpatch(sp->kh, sp->n, sp->in_shape[1], sp->in_shape[2], sp->pad); break;
            default: /* pool2d, batchnorm, res(...), proj, last, tmean */
                if (!(l = make_ext_layer(sp, V))) {
                    lib_fail("new"); /* the factory's own message (res: which part, and why) */
                    goto out;
                }
                break;
            }
            if (nmz_net_add(net, l) != NMZ_OK) goto libfail;
            l = nmz_net_layer(net, nmz_net_layer_count(net) - 1);
            if (sp->kind != LS_DROPOUT && sp->kind != LS_POOL && sp->kind != LS_EMBED &&
                !IS_RECURRENT(sp->kind) && !IS_TF(sp->kind) && sp->act != NMZ_ACT_LINEAR &&
                nmz_net_add(net, nmz_layer_activation(sp->act, sp->alpha)) != NMZ_OK)
                goto libfail;
            {
                char in[SHAPE_TEXT], outs[SHAPE_TEXT], val[96], bwhy[256], uw[200]; /* (numbers in fixed words: they fit) */
                const char *why = NULL;
                shape_str(in, sizeof in, l, 0);
                shape_str(outs, sizeof outs, l, 1);
                switch (sp->kind) {
                case LS_DENSE:
                    snprintf(what, sizeof what, "%s %s->%s", is_out ? "output" : "dense", in, outs);
                    snprintf(val, sizeof val, "%s%s", sp->tied ? "tied " : "", nmz_act_name(sp->act));
                    if (!why && sp->tied)
                        why = sp->tied == 2 ? "z = h*E^T (no bias, GPT-2's head) reuses the embedding matrix E: one table in and out"
                              : bpe         ? "z = h*E^T + b reuses the embedding matrix E: one table for tokens in and out"
                                            : "z = h*E^T + b reuses the embedding matrix E: one table for characters in and out";
                    if (!why && is_out && is_text && tl.out_auto_untied) {
                        snprintf(uw, sizeof uw, "a table of its own: the width that reaches it (%" PRId64 ") is not embed's (%" PRId64 "), so "
                                 "embed's table cannot be read backwards", tl.out_auto_untied, tl.width);
                        why = uw;
                    }
                    if (!why && is_out && is_text && sp->act == NMZ_ACT_SOFTMAX)
                        why = bpe ? "applied at every time step: probabilities for the next token"
                                  : "applied at every time step: probabilities for the next character";
                    if (!why && is_out && !sp->act_set && NMZ__HOST_LOSS(loss))
                        why = "linear: the loss reads the raw outputs (its sigmoid, softmax and variances are inside it)";
                    if (!why) why = sp->act_set ? act_reason(sp->act)
                                                : (is_out ? (seq_linear ? "linear: a forecast can be any real number "
                                                                          "(give :sigmoid for 0/1 targets)"
                                                                        : q.why_output_act)
                                                          : (has_conv  ? "relu, like the conv layers (He init)"
                                                             : is_seq    ? "relu: the usual hidden layer of a dense head"
                                                                         : q.why_hidden_act));
                    break;
                case LS_CONV:
                    snprintf(what, sizeof what, "conv %s->%s", in, outs);
                    snprintf(val, sizeof val, "%" PRId64 "x %" PRId64 "x%" PRId64 " %s", sp->n, sp->kh, sp->kw, nmz_act_name(sp->act));
                    if (!why) why = sp->act_set ? act_reason(sp->act)
                                                : "relu after a convolution is the standard choice; pairs with He init";
                    break;
                case LS_POOL:
                    if (pool_is_2d(sp)) {
                        explain_ext(sp, l, in, outs, what, sizeof what, val, sizeof val, &why);
                        break;
                    }
                    snprintf(what, sizeof what, "maxpool %s->%s", in, outs);
                    snprintf(val, sizeof val, "%" PRId64 "x%" PRId64, sp->kh, sp->kw);
                    if (!why) why = "keeps the largest value of each window; halves the map for a 2x2 window";
                    break;
                case LS_DROPOUT:
                    snprintf(what, sizeof what, "dropout");
                    snprintf(val, sizeof val, "%g", (double)sp->rate);
                    if (!why) why = "randomly zero this fraction during training: discourages co-adapted units";
                    break;
                case LS_EMBED:
                    snprintf(what, sizeof what, "embed %d %s->%" PRId64, V, bpe ? "tokens" : "chars", sp->n);
                    val[0] = '\0';
                    if (!why)
                        why = bpe ? "a learned vector per token (row id of a V x D table)"
                                  : "a learned vector per character (row id of a V x D table)";
                    break;
                case LS_RNN:
                    snprintf(what, sizeof what, "rnn %s->%s", in, outs);
                    snprintf(val, sizeof val, "tanh");
                    if (!why) why = "h_t = tanh(x_t W_xh + h_{t-1} W_hh + b): the time loop and BPTT run inside the layer";
                    break;
                case LS_LSTM:
                    snprintf(what, sizeof what, "lstm %s->%s", in, outs);
                    snprintf(val, sizeof val, "i f g o");
                    if (!why)
                        why = "c_t = f*c_{t-1} + i*g, h_t = o*tanh(c_t): gates decide what to forget, write and show";
                    break;
                case LS_GRU:
                    snprintf(what, sizeof what, "gru %s->%s", in, outs);
                    snprintf(val, sizeof val, "z r h~");
                    if (!why) why = "h_t = z*h_{t-1} + (1-z)*h~: an update gate mixes the old state and a candidate";
                    break;
                case LS_POS:
                    snprintf(what, sizeof what, "pos %s->%s", in, outs);
                    snprintf(val, sizeof val, "%s %" PRId64, sp->posk == NMZ_POS_LEARNED ? "learned" : "sin", sp->n);
                    if (!why)
                        why = sp->posk == NMZ_POS_LEARNED
                                  ? "a learned vector per position 0..CTX-1 is added: attention alone cannot tell order"
                                  : "fixed sin/cos waves of many frequencies are added: attention alone cannot tell order";
                    break;
                case LS_BLOCK: {
                    int64_t hd = 0;
                    int heads = 0;
                    char d[160];
                    nmz__attention_dims(nmz__block_sub(l, 1), &heads, &hd, NULL); /* the resolved head size */
                    snprintf(what, sizeof what, "block %s->%s", in, outs);
                    snprintf(val, sizeof val, "%d heads x %" PRId64, heads, hd);
                    if (sp->heads_set == (NMZ__HEADS_SET | NMZ__HEAD_DIM_SET))
                        snprintf(d, sizeof d, "heads and head_dim as written: attention %" PRId64 " wide, projected back to %" PRId64,
                                 heads * hd, l->in_shape[1]);
                    else if (sp->heads_set == NMZ__HEADS_SET)
                        snprintf(d, sizeof d, "heads=%d: width / heads = %" PRId64 " numbers each", heads, hd);
                    else if (sp->heads_set == NMZ__HEAD_DIM_SET)
                        snprintf(d, sizeof d, "head_dim=%" PRId64 ": width / head_dim = %d heads", hd, heads);
                    else
                        snprintf(d, sizeof d, "one head per 64 of the width (heads=H or head_dim=K chooses)");
                    snprintf(bwhy, sizeof bwhy, "%s; pre-LN with residuals: h = x + attn(LN(x)), y = h + ffn(LN(h))", d);
                    if (!why) why = bwhy;
                    break;
                }
                case LS_LN:
                    snprintf(what, sizeof what, "layernorm %s", in);
                    val[0] = '\0';
                    if (!why && is_text && i == tl.ln_index)
                        why = "part of the output: each position's vector -> mean 0, variance 1, then a learned gain and "
                              "bias, before the scores (GPT-2's final LayerNorm)";
                    if (!why) why = "each position's vector -> mean 0, variance 1, then a learned gain and bias";
                    break;
                default: explain_ext(sp, l, in, outs, what, sizeof what, val, sizeof val, &why); break;
                }
                explain(ev, what, val, tag_of(sp->kind == LS_BLOCK ? sp->heads_set : sp->kind == LS_JOIN || sp->act_set), why);
                if (sp->kind == LS_RES) explain_res_parts(ev, l, 1);
                if (sp->kind == LS_JOIN) explain_join_parts(ev, l);
                if (sp->kind == LS_BLOCK) {
                    char fwhy[200];
                    int64_t pc = 0;
                    int p;
                    for (p = 0; p < nmz_layer_param_count(l); p++) pc += nmz_layer_param_value(l, p)->size;
                    snprintf(val, sizeof val, "%" PRId64 " %s", sp->ff ? sp->ff : 4 * l->in_shape[1], nmz_act_name(sp->act));
                    snprintf(fwhy, sizeof fwhy, "%s; %" PRId64 " weights in this block%s",
                             sp->act == NMZ_ACT_GELU ? "feed-forward x*Phi(x) (a smooth relu); hidden size 4D by default"
                                                     : "feed-forward with relu; hidden size 4D by default",
                             pc, sp->rate > 0 ? "; dropout on both residual branches" : "");
                    explain(ev, "  feed-forward", val, sp->ff || sp->act_set ? "[yours]" : "[default]", fwhy);
                    attn_why(sp->attn, prefix_so_far(net), fwhy, sizeof fwhy);
                    explain(ev, "  attention", nmz_attn_mode_name(sp->attn), tag_of(sp->attn_set), fwhy);
                }
                if (sp->kind == LS_LSTM) {
                    double fb = sp->fb_set ? sp->forget_bias : NMZ_LSTM_FORGET_BIAS;
                    char fwhy[160];
                    snprintf(val, sizeof val, "%g", fb);
                    snprintf(fwhy, sizeof fwhy, "f = sigmoid(... + bias) starts near sigmoid(%g) = %.2f: %s", fb,
                             1.0 / (1.0 + exp(-fb)),
                             fb > 0 ? "the cell keeps most of c at first (it can learn to forget)"
                                    : "the cell forgets half or more of c at every step at first");
                    explain(ev, "  forget-gate bias", val, sp->fb_set ? "[yours]" : "[default]", fwhy);
                }
            }
        }
        if (!pass) {
            size_t need;
            nmz__net_finish_build(net); /* (training's state shaped, not allocated) */
            need = nmz__measure_end();
            nmz_net_free(net);
            net = NULL;
            if (nmz__host_memory_check(need, "the model (its weights)") != NMZ_OK) {
                lib_fail("new");
                goto out;
            }
        }
    }
    if ((NMZ__HOST_LOSS(loss) ? nmz_net_set_loss_spec(net, loss_spec) : nmz_net_set_loss(net, loss)) != NMZ_OK ||
        nmz_net_set_normalization(net, norm) != NMZ_OK ||
        nmz_net_build(net) != NMZ_OK)
        goto libfail;
    if (nmz__net_set_train(net, &o) != NMZ_OK) goto libfail; /* (the net's copy of the steps: user's are freed at out) */
    if (vocab && nmz_net_set_vocab(net, vocab) != NMZ_OK) goto libfail;
    if (diffusion) {
        nmz_diffusion dd = nmz_diffusion_defaults();
        if (nmz_net_set_diffusion(net, &dd) != NMZ_OK) goto libfail;
    }
    if (gen_set && (nmz_net_set_gen_length(net, gen_length) != NMZ_OK ||
                    nmz_net_set_gen_temperature(net, (float)gen_temp) != NMZ_OK || nmz_net_set_gen_end(net, gen_end) != NMZ_OK ||
                    nmz_net_set_chat_user(net, chat_user) != NMZ_OK || nmz_net_set_chat_agent(net, chat_agent) != NMZ_OK))
        goto libfail;
    if (bpe && nmz_net_set_tokenizer(net, bpe) != NMZ_OK) goto libfail;
    {
        /* report the inits that were actually used */
        int li;
        for (li = 0; li < nmz_net_layer_count(net); li++) {
            nmz_layer *l = nmz_net_layer(net, li);
            int init = nmz_layer_init_used(l);
            if (init < 0) continue;
            snprintf(what, sizeof what, "  init layer %d (%s)", li, nmz_layer_type(l));
            explain(env, what, nmz_init_name((nmz_init)init), "[auto]", init_reason(init));
        }
        for (li = 0; li < nmz_net_layer_count(net); li++) /* the parts of res(...) */
            if (nmz_layer_residual_count(nmz_net_layer(net, li))) {
                snprintf(what, sizeof what, "  init %d", li);
                explain_res_inits(env, nmz_net_layer(net, li), what, init_reason);
            }
    }
    if (has_tf)
        explain(env, "  init (transformer)", "glorot", "[auto]",
                "q/k/v/output and feed-forward matrices Glorot uniform (He before relu); LayerNorm g = 1, b = 0; "
                "learned positions N(0, 0.02^2)");
    if (img_out) {
        int64_t c = 0, h = 0, w = 0;
        nmz_net_image_output(net, &c, &h, &w);
        snprintf(buf, sizeof buf, "image %" PRId64 "x%" PRId64 "x%" PRId64, c, h, w);
        explain(env, "out", buf, "[yours]", "the image the last layer gives (C:out has no weights)");
    }
    if (diffusion) {
        nmz_diffusion dd = nmz_diffusion_defaults();
        snprintf(buf, sizeof buf, "%d steps, cosine", dd.timesteps);
        explain(env, "diffusion", buf, "[yours]", "the model sees x_t = sqrt(a_t)*x0 + sqrt(1-a_t)*e at a random step "
                "t and predicts the noise e; generate runs DDIM from pure noise");
        snprintf(buf, sizeof buf, "%g", (double)dd.text_drop);
        explain(env, "  text dropped", buf, "[auto]", "the share of training rows that read an empty text: the model also "
                "learns images without one (classifier-free guidance)");
    }
    if (img_out && loss == NMZ_LOSS_L1)
        explain(env, "loss", "l1", tag_of(loss_set), "the mean |y-t| of the output's pixels (0..1): sharper images "
                                                    "than squared error");
    else if (img_out)
        explain(env, "loss", "mse", tag_of(loss_set), diffusion ? "the mean (y-t)^2 of the output's values: the "
                "predicted noise against the noise added" : "the mean (y-t)^2 of the output's pixels (0..1)");
    else if (NMZ__HOST_LOSS(loss))
        explain_forecast_loss(env, net);
    else
        explain(env, "loss", nmz_loss_name(loss), tag_of(loss_set),
                loss_set ? (loss == NMZ_LOSS_MSE ? "L = 1/2 sum (y-t)^2, averaged over the batch"
                                                 : "L = -sum t*log(p), fused with softmax: delta = p - t")
                         : loss == q.loss && !seq_linear ? q.why_loss
                         : (loss == NMZ_LOSS_CROSS_ENTROPY ? "softmax output: cross-entropy, gradient p - t"
                                                           : "the output is not softmax, so squared error"));
    explain(env, "normalize", nmz_norm_name(norm), tag_of(norm_set),
            norm == NMZ_NORM_ZSCORE ? "inputs -> mean 0, std 1 (fitted at the first train, stored in the model)"
                             : norm == NMZ_NORM_MINMAX ? "inputs -> [0, 1] (fitted at the first train, stored in the model)"
                                                       : "inputs are used as they are");
    explain(env, "optimizer", nmz_optimizer_name(o.optimizer), tag_of(mask & NMZ_SET_OPTIMIZER),
            o.optimizer == NMZ_OPT_ADAMW
                ? "AdamW: Adam plus weight decay that is not mixed into the adaptive step (decoupled)"
            : o.optimizer == NMZ_OPT_ADAM
                ? (has_conv ? "Adam: per-weight step sizes, robust for conv nets"
                   : is_text ? "Adam: per-weight step sizes; robust for embedding + recurrent weights"
                   : is_seq  ? "Adam: per-weight step sizes; robust for recurrent and attention weights on sequences"
                             : "Adam: per-weight step sizes from running gradient averages")
                : "gradient descent with momentum: the textbook method");
    snprintf(buf, sizeof buf, "%g", (double)o.learning_rate);
    explain(env, "learning rate", buf, tag_of(mask & NMZ_SET_LR),
            (mask & NMZ_SET_LR) ? "your step size: each update moves the weights by the rate times the gradient"
            : has_tf && is_text ? "0.001: the usual peak rate for small Transformers (reached after the warm-up)"
            : o.optimizer == NMZ_OPT_ADAM
                ? (is_text && o.learning_rate > 0.0015f ? "a bit above Adam's usual 0.001: fine for a small RNN with clipping"
                                                       : "0.001 is Adam's standard step size")
                : qt.why_learning_rate);
    if (o.optimizer == NMZ_OPT_ADAMW) {
        snprintf(buf, sizeof buf, "%g", (double)o.weight_decay);
        explain(env, "weight decay", buf, tag_of(mask & NMZ_SET_DECAY),
                o.decay_all ? "w <- w - lr*lambda*w for every parameter (--decay-all)"
                            : "w <- w - lr*lambda*w for weight matrices only; not biases, LayerNorm, embeddings, positions");
    }
    if (o.optimizer == NMZ_OPT_SGD) {
        snprintf(buf, sizeof buf, "%g", (double)o.momentum);
        explain(env, "momentum", buf, tag_of(mask & NMZ_SET_MOMENTUM),
                (mask & NMZ_SET_MOMENTUM) ? "your share of the previous step kept in each update (0 = plain gradient descent)"
                                          : qt.why_momentum);
    } else {
        snprintf(buf, sizeof buf, "%g/%g/%g", (double)o.beta1, (double)o.beta2, (double)o.epsilon);
        explain(env, "beta1/beta2/eps", buf, tag_of(mask & NMZ_SET_BETAS),
                "averaging rates of the gradient (m) and squared gradient (v), and a guard against /0");
    }
    snprintf(buf, sizeof buf, "%s", nmz_schedule_name(o.schedule));
    explain(env, "schedule", buf, tag_of(mask & NMZ_SET_SCHEDULE),
            o.schedule == NMZ_SCHED_COSINE ? "cosine decay of the learning rate over the epochs"
            : o.schedule == NMZ_SCHED_WARMUP_COSINE
                ? "per batch: rise linearly to the rate, then a cosine down to the end rate (Transformers need the "
                  "warm-up)"
            : o.schedule == NMZ_SCHED_STEP   ? "multiply the learning rate by gamma every step-size epochs"
                                             : "the same learning rate in every epoch");
    if (o.schedule == NMZ_SCHED_COSINE || o.schedule == NMZ_SCHED_WARMUP_COSINE) {
        if (o.min_lr_fraction > 0.0f) snprintf(buf, sizeof buf, "%g%% of rate", 100.0 * o.min_lr_fraction);
        else snprintf(buf, sizeof buf, "%g", (double)o.min_lr);
        explain(env, "  end rate", buf, tag_of(mask & NMZ_SET_SCHEDULE),
                o.min_lr_fraction > 0.0f ? "of the rate each run uses: train --lr X ends at that share of X"
                                         : "the rate the cosine ends at, whatever the run's rate (--min-lr 10% follows it)");
    }
    if (o.schedule == NMZ_SCHED_WARMUP_COSINE) {
        if (o.warmup_fraction > 0.0f) snprintf(buf, sizeof buf, "%g%% of updates", 100.0 * o.warmup_fraction);
        else snprintf(buf, sizeof buf, "%" PRId64 " batches", o.warmup_steps);
        explain(env, "  warm-up", buf, tag_of(mask & NMZ_SET_WARMUP),
                o.warmup_fraction > 0.0f
                    ? "of each run's updates (epochs x batches; at least 10): early Adam steps are noisy, and big "
                      "early updates can stall attention"
                    : "early Adam steps are noisy, and big early updates can stall attention (--warmup 5% follows the "
                      "run's length)");
    }
    snprintf(buf, sizeof buf, "%" PRId64, o.batch_size);
    snprintf(what, sizeof what, "mini-batches of %" PRId64 " (the whole set when it is smaller): one update per batch", o.batch_size);
    explain(env, "batch size", buf, tag_of(mask & NMZ_SET_BATCH),
            (mask & NMZ_SET_BATCH) ? what : qt.why_batch);
    snprintf(buf, sizeof buf, "%d", o.max_epochs);
    snprintf(what, sizeof what, "at most %d passes over the data", o.max_epochs);
    explain(env, "max epochs", buf, tag_of(mask & NMZ_SET_EPOCHS),
            (mask & NMZ_SET_EPOCHS) ? what
            : has_conv ? "at most 10 passes; use --limit while experimenting"
            : is_text  ? (has_tf ? "at most 20 passes; early stopping usually ends sooner"
                                 : "at most 30 passes; early stopping usually ends sooner")
            : is_seq   ? "at most 50 passes over the sequences (or until the target loss)"
                       : qt.why_epochs);
    snprintf(buf, sizeof buf, "%g", o.target_loss);
    if (o.target_loss <= 0)
        snprintf(what, sizeof what, "0 = no loss target: training runs its epochs (or early stopping ends it sooner)");
    else
        snprintf(what, sizeof what, "stop when the average %s <= %g",
                 NMZ__HOST_LOSS(loss) ? "loss" : loss == NMZ_LOSS_MSE ? "1/2*error^2" : "cross-entropy", o.target_loss);
    explain(env, "target loss", buf, tag_of(mask & NMZ_SET_TARGET),
            (mask & NMZ_SET_TARGET) ? what
            : is_text && !(mask & NMZ_SET_TARGET) ? "0 = no loss target; the validation loss decides (patience)"
            : img_out                             ? "0 = no loss target: training runs its epochs"
                                                  : qt.why_target_loss);
    explain(env, "shuffle", o.shuffle ? "on" : "off", tag_of(mask & NMZ_SET_SHUFFLE),
            o.shuffle ? "visit samples in a new random order every epoch"
                      : "visit samples in their order every epoch");
    if (is_seq) explain_seq_settings(env, &o, mask);
    if (is_text) {
        if (bpe) {
            snprintf(buf, sizeof buf, "BPE, %d tokens", V);
            /* (the file's path whole: 2.3.0; cut to 200 bytes with the words before) */
            char *t = tok_path ? nmz__aprintf("byte-level BPE from %s: 256 bytes + %d merges + %d special; stored in the model",
                                              tok_path, nmz_bpe_merge_count(bpe), nmz_bpe_special_count(bpe))
                               : nmz__aprintf("byte-level BPE learned from %s (%zu bytes): 256 bytes + %d merges + "
                                              "%d special (<|endoftext|> first); stored in the model",
                                              data, bpe_bytes, nmz_bpe_merge_count(bpe), nmz_bpe_special_count(bpe));
            explain(env, "tokenizer", buf, tok_path ? "[yours]" : "[data]", t ? t : "(no memory for its description)");
            free(t);
            if (!tok_path) { /* the rules it was learned under (round 6a) */
                int k, n_req = 0, n_sp = 0;
                char dg[32];
                if (bpe_rules.digits == NMZ_BPE_DIGITS_GROUPED) snprintf(dg, sizeof dg, "grouped");
                else if (bpe_rules.digits == NMZ_BPE_DIGITS_RUNS) snprintf(dg, sizeof dg, "runs");
                else snprintf(dg, sizeof dg, "%d", bpe_rules.digits);
                snprintf(buf, sizeof buf, "digits %s", dg);
                t = nmz__aprintf("numbers %s; a run of one symbol at most %s%s in a token; symbols %s letters and digits "
                                 "(--digits, --max-repeat, --symbols-apart)",
                                 bpe_rules.digits == NMZ_BPE_DIGITS_GROUPED ? "cut as GPT-2 cuts them (with the space before)"
                                 : bpe_rules.digits == NMZ_BPE_DIGITS_RUNS  ? "as whole runs of digits"
                                 : bpe_rules.digits == 1                    ? "digit by digit"
                                                                            : "in groups of digits",
                                 bpe_rules.max_repeat ? "" : "any length",
                                 bpe_rules.max_repeat ? (snprintf(what, sizeof what, "%d", bpe_rules.max_repeat), what) : "",
                                 bpe_rules.symbols_apart ? "kept apart from" : "may join");
                explain(env, "tokenizer rules", buf, tag_of(bpe_rules_set), t ? t : "(no memory for its description)");
                free(t);
                for (k = 0; k < nmz_bpe_size(bpe); k++)
                    if (nmz_bpe_is_required(bpe, k)) {
                        n_req++;
                        n_sp += nmz_bpe_is_special(bpe, k);
                    }
                if (n_req_file + n_require) {
                    snprintf(buf, sizeof buf, "%d token%s", n_req, n_req == 1 ? "" : "s");
                    t = nmz__aprintf("%d given%s%s: %d made by merges, %d special (matched whole: the pre-tokenizer "
                                     "would cut them); a word also with the space before it",
                                     n_req_file + n_require, req_path ? " in " : "", req_path ? req_path : "",
                                     n_req - n_sp, n_sp);
                    explain(env, "required tokens", buf, "[yours]", t ? t : "(no memory for its description)");
                    free(t);
                }
            }
        } else if (vocab_ascii) {
            snprintf(buf, sizeof buf, "%d chars", V);
            explain(env, "vocabulary", buf, "[yours]",
                    "printable ASCII (space to ~) and newline, fixed: any ASCII text trains it; another character is "
                    "refused with its position");
        } else {
            snprintf(buf, sizeof buf, "%d chars", V);
            char *t = nmz__aprintf("from %s: %zu characters%s; stored in the model, so `generate` needs only the model", data,
                                   n_chars, n_bad ? " (some invalid UTF-8 read as U+FFFD)" : ""); /* (the path whole) */
            explain(env, "vocabulary", buf, "[data]", t ? t : "(no memory for its description)");
            free(t);
        }
        if (tnorm || n_removed) {
            snprintf(buf, sizeof buf, "%s%s", tnorm & NMZ_TEXT_STRIP_DIACRITICS ? "strip-marks" : "",
                     tnorm == NMZ_TEXT_NORMALIZE_ALL ? "+alef" : tnorm == NMZ_TEXT_UNIFY_ALEF ? "unify-alef" : "");
            snprintf(what, sizeof what, "%s%s: %zu characters removed; applied to every text the model reads",
                     tnorm & NMZ_TEXT_STRIP_DIACRITICS ? "tashkeel and tatweel removed" : "",
                     tnorm == NMZ_TEXT_NORMALIZE_ALL ? ", alef forms -> bare alef"
                     : tnorm == NMZ_TEXT_UNIFY_ALEF  ? "alef forms -> bare alef"
                                                     : "",
                     n_removed);
            explain(env, "text normalization", buf, "[yours]", what);
        }
        if (diffusion)
            explain(env, "rows", "text,image", "[auto]",
                    "a CSV of text and image columns: every read of a row draws its step t and noise e; the text is "
                    "padded with its end to the text length");
        else if (is_join)
            explain(env, "rows", "image,text", "[auto]",
                    bpe ? "a CSV of image and text columns: each text starts and ends with <|endoftext|>, where "
                          "generate --image stops; the loss is on the text"
                        : "a CSV of image and text columns: each text starts and ends with a newline, where generate "
                          "--image stops; the loss is on the text");
        else
        explain(env, "items", items_used ? "one per line" : "running text", items_set ? "[yours]" : "[auto]",
                items_used ? "newline = end of an item: `generate --count N` makes N separate items"
                           : "the text is one long stream");
        snprintf(buf, sizeof buf, "%" PRId64, o.seq_len);
        if (is_join)
            explain(env, "text length", buf, "[yours]",
                    diffusion ? "the longest text, with its start and end: the text's positions"
                              : "the longest text, with its start and end: the positions after the image's");
        else
        explain(env, "sequence length", buf, tag_of(mask & NMZ_SET_SEQLEN),
                has_attn ? (bpe ? "tokens per training sequence = the context window: every position is a prediction"
                                  : "characters per training sequence = the context window: every position is a prediction")
                           : "characters per training sequence = steps of backpropagation through time");
        explain(env, "carry state", o.carry_state ? "on" : "off", tag_of(mask & NMZ_SET_CARRY),
                has_attn ? "attention sees the whole window of each sequence; sequences are shuffled"
                : o.carry_state ? "batch k+1 continues batch k: the state (h; and c in an LSTM) is carried over "
                                  "(truncated BPTT), no shuffling"
                                : "every sequence starts from a zero state; sequences are shuffled");
        snprintf(buf, sizeof buf, "%g%%", 100.0 * o.val_fraction);
        explain(env, "validation", buf, tag_of(mask & NMZ_SET_VAL),
                is_join ? "that share of the rows, taken at random, is held out: train and validation loss are "
                          "reported every epoch"
                : items_used ? "that share of the lines, taken at random, is held out: train and validation loss are "
                             "reported every epoch"
                           : "the last part of the text is held out: train and validation loss are reported every epoch");
        snprintf(buf, sizeof buf, "%g", (double)o.clip_norm);
        explain(env, "clip norm", buf, tag_of(mask & NMZ_SET_CLIP),
                o.clip_norm > 0 ? "if the gradient's global L2 norm exceeds this, scale it down (exploding gradients)"
                                : "no gradient clipping");
        snprintf(buf, sizeof buf, "%d", o.patience);
        explain(env, "patience", buf, tag_of(mask & NMZ_SET_PATIENCE),
                o.patience > 0 ? "stop when the validation loss has not improved for this many epochs; keep the best"
                               : "no early stopping");
    }
    if (is_text && !diffusion) { /* stored with the model; generate's options override them for one run */
        if (gen_length) snprintf(buf, sizeof buf, "%" PRId64, gen_length);
        else snprintf(buf, sizeof buf, "none");
        explain(env, "output length", buf, gen_auto ? "[auto]" : gen_length ? "[yours]" : "[default]",
                gen_auto ? "the text's length after its start: a text written after an image stops at its end, at the latest here"
                : gen_length ? (bpe ? "tokens per generate (stored; `set length N` changes it)"
                                  : "characters per generate (stored; `set length N` changes it)")
                           : "none: give generate --length N, or `set length N` to store one");
        snprintf(buf, sizeof buf, "%g", gen_temp > 0 ? gen_temp : (double)NMZ_GEN_TEMPERATURE);
        explain(env, "temperature", buf, gen_temp > 0 ? "[yours]" : "[default]",
                "generation samples from p^(1/T): < 1 safer and more repetitive, > 1 wilder");
        explain(env, "end", gen_end ? gen_end : is_join ? "the text's" : "none",
                gen_end ? "[yours]" : is_join ? "[auto]" : "[default]",
                is_join && !gen_end ? "generate --image stops where the model writes a text's end (as the training "
                                      "texts end)"
                : gen_end ? "generation stops when the model writes this text (not printed)"
                        : "generation stops after the length (`set end TEXT` stores an end text)");
        {
            char *t = shown_text(chat_user);
            explain(env, "chat user", t ? t : "(no memory to show it)", chat_user ? "[yours]" : "[default]",
                    chat_user ? "chat writes this before each of your lines" : "none: chat needs it (`set chat-user TEXT`)");
            free(t);
            t = shown_text(chat_agent);
            explain(env, "chat agent", t ? t : "(no memory to show it)", chat_agent ? "[yours]" : "[default]",
                    chat_agent ? "chat writes this before the model's answer" : "none: chat needs it (`set chat-agent TEXT`)");
            free(t);
        }
    }
    snprintf(buf, sizeof buf, "%llu", (unsigned long long)seed);
    explain(env, "seed", buf, seed_set ? "[yours]" : "[random]",
            seed_set ? "same seed => same initial weights and same shuffling, every run"
                     : "new initial weights each time; --seed with this number makes the same model again");
    if (env && env->after_settings) env->after_settings(env->user); /* e.g. the program's device line */
    if (has_tf && !ctx_len)
        say(env, "note: no position encoding (pos:learned:N or pos:sin:N): attention cannot tell where a %s is\n",
            is_seq ? "step" : "character");
    if (has_tf) {
        int li, heads = 0;
        int64_t hd = 0;
        for (li = 0; li < nmz_net_layer_count(net) && !heads; li++) {
            const nmz_layer *bl = nmz_net_layer(net, li);
            if (bl->ops == &nmz__block_ops) nmz__attention_dims(nmz__block_sub(bl, 1), &heads, &hd, NULL);
        }
        say(env, "Transformer: context %" PRId64 " %s, %d block(s) x %d heads of %" PRId64 ", %" PRId64 " parameters%s\n", ctx_len,
            has_conv ? "squares" : is_seq ? "steps" : bpe ? "tokens" : "characters", n_blocks, heads, hd, nmz_net_param_count(net),
            tied ? " (the output shares the embedding)" : "");
    }
    say(env, "Created a network with %" PRId64 " parameters.\n", nmz_net_param_count(net));
    *result = net;
    net = NULL;
    rc = 0;
    goto out;
libfail:
    lib_fail("new");
out:
    nmz__measure_end(); /* (a refusal while measuring) */
    nmz_net_free(net);
    nmz_vocab_free(vocab);
    nmz_bpe_free(bpe);
    for (i = 0; specs && i < n_specs; i++) nmz__model_free_spec_parts(&specs[i]); /* res(...) parts */
    free(specs);
    free(dense_sizes);
    free(pos_args);
    free(data_file);
    free(req_file_path);
    nmz_bpe_required_free(req_file, n_req_file);
    free(require);
    free(from_big);
    nmz_train_opts_free(&user); /* (the steps --lr-steps allocated; o shares them, the net has its copy) */
    for (i = 0; i < n_keep; i++) free(keep[i]);
    free(keep);
    if (rc == 0) return NMZ_OK;
    return nmz__last_status() != NMZ_OK ? nmz__last_status() : NMZ_ERR_ARG;
}
