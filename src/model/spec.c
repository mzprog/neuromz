/* spec.c — the layer grammar of `neuromz new`; model.c builds and explains the net from what it parses.
 * Every layer is written NUMBER:type:option=value; only options have defaults.
 *
 *   input:   N  |  CxHxW  |  HxW (= 1xHxW)  |  STEPSxFEATURES (a time series)  |  text LENGTH
 *   dense:   N[:ACT][:INIT]                                        N = its units
 *   conv:    F:conv:k=K|KxL[:stride=S][:pad=P|same][:ACT][:INIT]     F = its filters (the channels it outputs); pad
 *            same (zeros around, the size kept) when stride 1 and an odd square kernel, else 0, unless written
 *   pool:    C:pool:k=K|KxL[:stride=S|SxT][:avg|:max]              C = the channels it receives (and keeps)
 *   bn:      W:bn[:momentum=M][:eps=E]                             W = the width (channels) it receives
 *   dropout: W:dropout:rate=R
 *   res:     res( LAYER LAYER ... )        y = x + f(x), f = the layers in order (words, as in join); x's width
 *   text:    new text LEN D:embed[:pos=learned|sin][:INIT] LAYER... V:out[:untied|:nobias]
 *            (nmz__model_parse_text): LAYER = W[:heads=H][:head_dim=K][:ff=F][:gelu|gelu_tanh|relu]
 *            [:dropout=R][:attn=causal|full|prefix] (a block), W:rnn|lstm|gru[:INIT][:forget_bias=F], W:dropout:rate=R
 *   series:  new STEPSxFEATURES [D:proj[:pos=learned|sin|none][:ACT][:INIT]] LAYER... W:last|W:mean HEAD...
 *            (nmz__model_parse_series): LAYER as in text models, and res( ... ) of them; HEAD = dense layers,
 *            dropout, bn, res
 *   patch:   new CxHxW D:patch:k=K[:pos=learned|sin|none][:INIT] LAYER... [W:last|W:mean HEAD...] OUT
 *            (nmz__model_parse_patches): the image's KxK squares as a series of P = (H/K)(W/K) steps
 * A flatten is inserted automatically before a dense layer that follows conv/pool layers. The last layer must be
 * dense (the output). nmz__model_check_widths compares every number written with the width that reaches the layer;
 * the older forms (conv:8:3, pool:2, dropout:0.1, embed:64, ...) are refused by spec_old.c with the current form. */
#include "model_internal.h"

#include <errno.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* -------------------------------------------------------------- parsing */

int nmz__model_parse_input(const char *s, int *rank, int64_t *shape) {
    int64_t a, b, c;
    char *copy = nmz__strdup(s), *p1, *p2;
    int ok = 0;
    if (!copy) return 0;
    p1 = strchr(copy, 'x');
    if (p1) *p1++ = '\0';
    p2 = p1 ? strchr(p1, 'x') : NULL;
    if (p2) *p2++ = '\0';
    if (!parse_int(copy, 1, INT64_MAX, &a)) goto out;
    if (!p1) {
        *rank = 1;
        shape[0] = a;
    } else if (!parse_int(p1, 1, INT64_MAX, &b)) {
        goto out;
    } else if (!p2) {
        *rank = 3; /* HxW = 1 channel */
        shape[0] = 1;
        shape[1] = a;
        shape[2] = b;
    } else if (!parse_int(p2, 1, INT64_MAX, &c)) {
        goto out;
    } else {
        *rank = 3;
        shape[0] = a;
        shape[1] = b;
        shape[2] = c;
    }
    ok = 1;
out:
    free(copy);
    return ok;
}


void nmz__model_free_spec_parts(lspec *sp) {
    int i;
    if (!sp || !sp->sub) return;
    for (i = 0; i < sp->n_sub; i++) nmz__model_free_spec_parts(&sp->sub[i]);
    free(sp->sub);
    sp->sub = NULL;
    sp->n_sub = 0;
}

static void free_parts(lspec *parts, int n) {
    int i;
    for (i = 0; i < n; i++) nmz__model_free_spec_parts(&parts[i]);
    free(parts);
}

/* split "a:b:c" into *tok (as many parts as there are); one allocation holds the parts and their list: it is
 * returned (free it; NULL: no memory) */
static char *split_colons(const char *s, char ***tok, int *nt) {
    size_t len = strlen(s), parts = 1, i;
    char *block, *copy;
    char **t;
    *nt = 0;
    for (i = 0; i < len; i++) parts += s[i] == ':';
    if (parts > (size_t)INT_MAX || parts > (SIZE_MAX - len - 1) / sizeof *t) return NULL;
    if (!(block = malloc(parts * sizeof *t + len + 1))) return NULL;
    t = (char **)(void *)block;
    copy = block + parts * sizeof *t;
    memcpy(copy, s, len + 1);
    t[(*nt)++] = copy;
    for (i = 0; copy[i]; i++)
        if (copy[i] == ':') {
            copy[i] = '\0';
            t[(*nt)++] = copy + i + 1;
        }
    *tok = t;
    return block;
}

/* K or KxL */
static int parse_kernel(const char *s, int64_t *kh, int64_t *kw) {
    int64_t a, b;
    char *buf = nmz__strdup(s), *x;
    int ok = 0;
    if (!buf) return 0;
    x = strchr(buf, 'x');
    if (x) *x++ = '\0';
    if (parse_int(buf, 1, INT64_MAX, &a)) {
        b = a;
        if (!x || parse_int(x, 1, INT64_MAX, &b)) {
            *kh = a;
            *kw = b;
            ok = 1;
        }
    }
    free(buf);
    return ok;
}

/* the number a layer starts with, and where its type begins (at ':' or the end); 0 when it starts otherwise */
static int lead_number(const char *s, int64_t *n, const char **rest) {
    size_t nd = strspn(s, "0123456789");
    char *end;
    long long v;
    if (!nd || (s[nd] && s[nd] != ':')) return 0;
    errno = 0;
    v = strtoll(s, &end, 10);
    if (end != s + nd || errno || v < 1) return 0;
    *n = v;
    *rest = s + nd;
    return 1;
}

static int not_a_layer(const char *s) {
    size_t nd = strspn(s, "0123456789");
    if (nd && (!s[nd] || s[nd] == ':')) {
        nmz__fail(NMZ_ERR_ARG, "'%s': a layer's number is a positive integer (units, filters or a width)", s);
        return 0;
    }
    nmz__fail(NMZ_ERR_ARG, "'%s' is not a layer: every layer is written NUMBER:type:option=value, e.g. 64:relu, "
                           "8:conv:k=3, 8:pool:k=2, 64:bn, 64:dropout:rate=0.1, res( 16:relu 16 ) (see `help new`)",
              s);
    return 0;
}

typedef int (*part_parser)(const char *s, lspec *sp);

/* res( PART PART ... ) (s starts at "res(", nmz__model_group_res made it one argument): the parts split at the
 * spaces outside a part's own parentheses; its width (n) is the one it receives, set by nmz__model_check_widths */
static int parse_res(const char *s, lspec *sp, part_parser parse_part) {
    size_t len = strlen(s), i, start = 4;
    int depth = 0, n = 0, cap = 0;
    lspec *parts = NULL;
    memset(sp, 0, sizeof *sp);
    for (i = 3; i < len; i++) { /* "res(" ... ")" with balanced parentheses, nothing after */
        if (s[i] == '(') depth++;
        if (s[i] == ')' && (--depth < 0 || (depth == 0 && i != len - 1))) break;
    }
    if (i != len || depth != 0)
        return fail1("res( ... ): unbalanced parentheses or text after the closing one in '%s'", s), 0;
    for (i = 4, depth = 0; i < len; i++) {
        char c = s[i], *part;
        size_t m;
        if (c == '(') depth++;
        if (c == ')' && i != len - 1) depth--;
        if (!((c == ' ' && depth == 0) || i == len - 1)) continue;
        m = i - start;
        if (m == 0) { /* spaces */
            start = i + 1;
            continue;
        }
        if (n == cap) {
            int nc = cap ? (cap > INT_MAX / 2 ? INT_MAX : 2 * cap) : 4;
            lspec *p2 = nc > cap && (size_t)nc <= SIZE_MAX / sizeof *p2 ? realloc(parts, (size_t)nc * sizeof *p2) : NULL;
            if (!p2) {
                free_parts(parts, n);
                return nmz__fail(NMZ_ERR_NOMEM, "out of memory"), 0;
            }
            parts = p2;
            cap = nc;
        }
        if (!(part = malloc(m + 1))) {
            free_parts(parts, n);
            return nmz__fail(NMZ_ERR_NOMEM, "out of memory"), 0;
        }
        memcpy(part, s + start, m);
        part[m] = '\0';
        if (!parse_part(part, &parts[n])) {
            nmz_status st = nmz__last_status();
            free(part);
            free_parts(parts, n);
            nmz__fail(st, "in %s: %s", s, nmz_last_error());
            return 0;
        }
        free(part);
        n++;
        start = i + 1;
    }
    if (!n) return fail1("res( ... ) needs its layers between the parentheses, e.g. res( 16:relu 16 )%s", ""), 0;
    sp->kind = LS_RES;
    sp->sub = parts;
    sp->n_sub = n;
    return 1;
}

int nmz__model_group_res(char **args, int *na, char **keep, int *n_keep) {
    int i, j, k = 0;
    for (i = 0; i < *na; i++) {
        int depth = 0, d = 0, closed = 0;
        size_t total = 1;
        char *w;
        if (strncmp(args[i], "res(", 4)) {
            args[k++] = args[i];
            continue;
        }
        for (j = i; j < *na; j++) { /* the words up to the one that closes res( */
            const char *c;
            for (c = args[j]; *c; c++) depth += (*c == '(') - (*c == ')');
            total += strlen(args[j]) + 1;
            if (depth <= 0) {
                closed = 1;
                break;
            }
        }
        if (!closed || depth < 0)
            return fail1(closed ? "res( ... ): unbalanced parentheses in '%s'"
                                : "res( ... ) is not closed: write its layers between the parentheses, e.g. res( 16:relu "
                                  "16 )%s",
                         closed ? args[j] : ""),
                   0;
        if (!(w = malloc(total + 2))) return fail1("out of memory%s", NULL), 0;
        for (*w = '\0', d = i; d <= j; d++) strcat(strcat(w, d > i ? " " : ""), args[d]);
        keep[(*n_keep)++] = w;
        args[k++] = w;
        i = j;
    }
    *na = k;
    return 1;
}

/* ACT[=ALPHA]: 1 parsed, 0 error, -1 not an activation */
static int parse_act(const char *name, const char *eq, lspec *sp, const char *whole, int softmax_ok) {
    nmz_act a;
    double d;
    if (nmz_act_parse(name, &a) != NMZ_OK || (!softmax_ok && a == NMZ_ACT_SOFTMAX)) return -1;
    sp->act = a;
    sp->act_set = 1;
    if (eq) {
        if (a != NMZ_ACT_LEAKY_RELU || !parse_double(eq, &d) || d <= 0 || d >= 1)
            return fail1("only leaky_relu takes a parameter, in (0,1): '%s'", whole), 0;
        sp->alpha = (float)d;
    }
    return 1;
}

/* INIT: 1 parsed, -1 not an init (orthogonal only where orth_ok) */
static int parse_init(const char *name, const char *eq, lspec *sp, int orth_ok) {
    nmz_init in;
    if (eq || nmz_init_parse(name, &in) != NMZ_OK || (!orth_ok && in == NMZ_INIT_ORTHOGONAL)) return -1;
    sp->init = in;
    sp->init_set = in != NMZ_INIT_AUTO;
    return 1;
}

/* NAME=N, a positive integer up to hi: 1 parsed, 0 error */
static int option_int(const char *v, int64_t hi, int64_t *out, const char *what, const char *whole) {
    if (!parse_int(v, 1, hi, out)) {
        nmz__fail(NMZ_ERR_ARG, "%s needs a positive integer in '%s'", what, whole);
        return 0;
    }
    return 1;
}

/* one option of a layer (after its number and type): ACT[=ALPHA], INIT, or NAME=VALUE. 1 ok, 0 error */
static int parse_modifier_in(char *buf, const char *tok, lspec *sp, const char *whole);

static int parse_modifier(const char *tok, lspec *sp, const char *whole) {
    char *buf = nmz__strdup(tok);
    int r;
    if (!buf) return nmz__fail(NMZ_ERR_NOMEM, "out of memory"), 0;
    r = parse_modifier_in(buf, tok, sp, whole);
    free(buf);
    return r;
}

/* parse_modifier's work on buf, a copy of tok it may write in */
static int parse_modifier_in(char *buf, const char *tok, lspec *sp, const char *whole) {
    char *eq;
    double d;
    int64_t n;
    int r;
    eq = strchr(buf, '=');
    if (eq) *eq++ = '\0';
    switch (sp->kind) {
    case LS_DENSE:
        if ((r = parse_act(buf, eq, sp, whole, 1)) >= 0) return r;
        if (parse_init(buf, eq, sp, 1) > 0) return 1;
        nmz__fail(NMZ_ERR_ARG, "'%s' in '%s' is not an activation or init of a dense layer\n"
                               "       (activations: linear sigmoid tanh relu leaky_relu softmax; inits: auto xavier he;"
                               "\n       layer types: N:conv N:pool N:bn N:dropout res( ... ); see `help new`)",
                  tok, whole);
        return 0;
    case LS_CONV:
        if (eq && !strcmp(buf, "k")) {
            if (!parse_kernel(eq, &sp->kh, &sp->kw))
                return fail1("k needs the kernel size, K or KxL (e.g. k=3 or k=3x5), in '%s'", whole), 0;
            return 1;
        }
        if (eq && !strcmp(buf, "stride")) return option_int(eq, INT64_MAX, &sp->stride, "stride", whole);
        if (eq && !strcmp(buf, "pad")) {
            sp->pad_set = 1;
            if (!strcmp(eq, "same")) sp->pad = NMZ_PAD_SAME;
            else if (parse_int(eq, 0, INT64_MAX, &n)) sp->pad = n;
            else return fail1("pad must be a number >= 0 or 'same' in '%s'", whole), 0;
            return 1;
        }
        if ((r = parse_act(buf, eq, sp, whole, 1)) >= 0) return r;
        if (parse_init(buf, eq, sp, 0) > 0) return 1;
        return fail1("'%s': conv takes k=K|KxL, stride=S, pad=P|same, an activation and an init (auto xavier he), "
                     "e.g. 8:conv:k=3:pad=same:relu",
                     whole),
               0;
    case LS_POOL:
        if (eq && !strcmp(buf, "k")) {
            if (!parse_kernel(eq, &sp->kh, &sp->kw))
                return fail1("k needs the window size, K or KxL (e.g. k=2 or k=2x1), in '%s'", whole), 0;
            return 1;
        }
        if (eq && !strcmp(buf, "stride")) {
            int64_t sh = 0, sw = 0;
            if (!parse_kernel(eq, &sh, &sw))
                return fail1("stride must be a positive integer, or SxT for rows x columns, in '%s'", whole), 0;
            sp->sh = sh;
            sp->sw = sw;
            return 1;
        }
        if (!eq && (!strcmp(buf, "avg") || !strcmp(buf, "max"))) {
            sp->pool_avg = buf[0] == 'a';
            return 1;
        }
        return fail1("'%s': pool takes k=K|KxL, stride=S|SxT, and max or avg (e.g. 8:pool:k=2x2:stride=1x2:avg)",
                     whole),
               0;
    case LS_BN:
        if (eq && !strcmp(buf, "momentum")) {
            if (!parse_double(eq, &d) || !(d > 0 && d <= 1))
                return fail1("batchnorm momentum must be in (0, 1] (0.1 is usual): '%s'", whole), 0;
            sp->momentum = (float)d;
            sp->act_set = 1; /* the tag says [yours] */
            return 1;
        }
        if (eq && !strcmp(buf, "eps")) {
            if (!parse_double(eq, &d) || !(d > 0 && d < 1))
                return fail1("batchnorm eps must be in (0, 1) (1e-5 is usual): '%s'", whole), 0;
            sp->eps = (float)d;
            sp->act_set = 1;
            return 1;
        }
        return fail1("'%s': bn takes momentum=M and eps=E (e.g. 64:bn:momentum=0.1:eps=1e-5)", whole), 0;
    case LS_DROPOUT:
        if (eq && !strcmp(buf, "rate")) {
            if (!parse_double(eq, &d) || d < 0 || d >= 1)
                return fail1("dropout's rate must be in [0, 1) (e.g. 64:dropout:rate=0.25): '%s'", whole), 0;
            sp->rate = (float)d;
            sp->act_set = 1; /* written (the tag says [yours]) */
            return 1;
        }
        return fail1("'%s': dropout takes rate=R, the fraction zeroed during training (e.g. 64:dropout:rate=0.25)",
                     whole),
               0;
    case LS_PROJ:
        if ((r = parse_act(buf, eq, sp, whole, 0)) >= 0) return r;
        if (parse_init(buf, eq, sp, 0) > 0) return 1;
        return fail1("'%s': proj takes pos=, an activation (linear tanh relu ...) and an init (auto xavier he)", whole),
               0;
    case LS_BLOCK:
        if (eq && !strcmp(buf, "heads")) { /* (a count of heads: an int) */
            if (!option_int(eq, INT_MAX, &n, "heads", whole)) return 0;
            sp->heads = (int)n;
            return 1;
        }
        if (eq && !strcmp(buf, "head_dim")) return option_int(eq, INT64_MAX, &sp->head_dim, "head_dim", whole);
        if (eq && !strcmp(buf, "ff")) return option_int(eq, INT64_MAX, &sp->ff, "ff", whole);
        if (eq && !strcmp(buf, "attn")) {
            if (nmz_attn_mode_parse(eq, &sp->attn) != NMZ_OK)
                return fail1("attn is causal, full or prefix (e.g. 64:attn=full), in '%s'", whole), 0;
            sp->attn_set = 1;
            return 1;
        }
        if (eq && !strcmp(buf, "dropout")) {
            if (!parse_double(eq, &d) || d < 0 || d >= 1) return fail1("dropout needs a rate in [0, 1) in '%s'", whole), 0;
            sp->rate = (float)d;
            return 1;
        }
        if (!eq && (!strcmp(buf, "gelu") || !strcmp(buf, "gelu_tanh") || !strcmp(buf, "relu")))
            return parse_act(buf, eq, sp, whole, 0);
        nmz__fail(NMZ_ERR_ARG, "'%s' in '%s' is not an option of a Transformer block (heads=H, ff=F, head_dim=K, "
                               "dropout=R, attn=MODE, gelu|gelu_tanh|relu); a recurrent layer is WIDTH:rnn, WIDTH:lstm or "
                               "WIDTH:gru",
                  tok, whole);
        return 0;
    case LS_EMBED:
        if (parse_init(buf, eq, sp, 0) > 0) return 1;
        return fail1("'%s': embed takes pos=learned|sin and an init (auto xavier he)", whole), 0;
    case LS_RNN:
    case LS_LSTM:
    case LS_GRU:
        if (sp->kind == LS_LSTM && eq && !strcmp(buf, "forget_bias")) {
            if (!parse_double(eq, &d) || d < -100 || d > 100)
                return fail1("forget_bias needs a number (e.g. 64:lstm:forget_bias=1), got '%s'", whole), 0;
            sp->forget_bias = (float)d;
            sp->fb_set = 1;
            return 1;
        }
        if (parse_init(buf, eq, sp, 1) > 0) return 1;
        nmz__fail(NMZ_ERR_ARG, "'%s': %s takes an init (auto orthogonal xavier he)%s", whole,
                  sp->kind == LS_LSTM ? "lstm" : sp->kind == LS_GRU ? "gru" : "rnn",
                  sp->kind == LS_LSTM ? " and forget_bias=F" : sp->kind == LS_RNN ? " (rnn always uses tanh)" : "");
        return 0;
    default: break;
    }
    return fail1("'%s': last and mean take no options", whole), 0;
}

/* the options after the number and the type (tok[first..nt)), and what a layer cannot go without */
static int parse_options(char **tok, int nt, int first, lspec *sp, const char *whole) {
    int i;
    for (i = first; i < nt; i++)
        if (*tok[i] && !parse_modifier(tok[i], sp, whole)) return 0;
    if ((sp->kind == LS_CONV || sp->kind == LS_POOL) && !sp->kh)
        return fail1(sp->kind == LS_CONV ? "'%s': conv needs its kernel size, e.g. 8:conv:k=3 (or k=3x5)"
                                         : "'%s': pool needs its window size, e.g. 8:pool:k=2 (or k=2x1)",
                     whole),
               0;
    if (sp->kind == LS_DROPOUT && !sp->act_set)
        return fail1("'%s': dropout needs its rate, e.g. 64:dropout:rate=0.25", whole), 0;
    if (sp->kind == LS_CONV && !sp->pad_set) /* the image's size kept where zeros around can keep it */
        sp->pad = sp->stride == 1 && sp->kh == sp->kw && sp->kh % 2 ? NMZ_PAD_SAME : 0;
    return 1;
}

/* one layer of a numeric or image model, and of a time-series model's head:
 * N[:ACT][:INIT] (dense), N:conv, N:pool, N:bn, N:dropout, res( ... ) */
int nmz__model_parse_layer(const char *s, lspec *sp) {
    char *copy, **tok;
    const char *rest;
    int nt, ok = 0;
    int64_t n;
    memset(sp, 0, sizeof *sp);
    if (!strncmp(s, "res(", 4)) return parse_res(s, sp, nmz__model_parse_layer); /* the parts have their own ':' */
    if (!lead_number(s, &n, &rest)) return not_a_layer(s);
    if (!(copy = split_colons(s, &tok, &nt))) return nmz__fail(NMZ_ERR_NOMEM, "out of memory"), 0;
    sp->n = n;
    sp->kind = LS_DENSE;
    if (nt >= 2 && !strcmp(tok[1], "conv")) {
        sp->kind = LS_CONV;
        sp->stride = 1;
    } else if (nt >= 2 && !strcmp(tok[1], "pool")) {
        sp->kind = LS_POOL;
    } else if (nt >= 2 && !strcmp(tok[1], "bn")) {
        sp->kind = LS_BN;
    } else if (nt >= 2 && !strcmp(tok[1], "dropout")) {
        sp->kind = LS_DROPOUT;
    }
    ok = parse_options(tok, nt, sp->kind == LS_DENSE ? 1 : 2, sp, s);
    if (ok && sp->kind == LS_POOL) sp->stride = sp->sh == sp->sw ? sp->sh : 0; /* 0: the window's */
    free(copy);
    return ok;
}

/* ------------------------------------------------------------ text models */

/* W:rnn|lstm|gru[:INIT][:forget_bias=F] (tok split at ':', n = W): 1 parsed, 0 error, -1 not a recurrent layer */
static int parse_recurrent(char **tok, int nt, int64_t n, const char *a, lspec *sp) {
    if (nt < 2 || (strcmp(tok[1], "rnn") && strcmp(tok[1], "lstm") && strcmp(tok[1], "gru"))) return -1;
    sp->kind = !strcmp(tok[1], "rnn") ? LS_RNN : !strcmp(tok[1], "lstm") ? LS_LSTM : LS_GRU;
    sp->n = n;
    return parse_options(tok, nt, 2, sp, a);
}

/* a block's heads with neither heads=H nor head_dim=K: one per 64 of its width W, the most up to W/64 that split W evenly (each head
 * then has W/heads numbers, 64 or more): 256 -> 4, 384 -> 6, 160 -> 2 of 80, 100 -> 1; below 128 one head */
static int default_heads(int64_t width) {
    int64_t h = width / 64;
    if (h < 1) return 1;
    if (h > INT_MAX) h = INT_MAX; /* (a count of heads is an int) */
    while (width % h) h--;
    return (int)h;
}

/* a pre-LN Transformer block W[:heads=H][:head_dim=K][:ff=F][:dropout=R][:attn=MODE][:gelu|gelu_tanh|relu]; it keeps the width it
 * receives (nmz__model_check_widths). Its heads: H of K as written; heads=H alone, H of W/H; head_dim=K alone, W/K of
 * K; neither, default_heads(W) of W/heads. 1 parsed, 0 error */
static int parse_block(char **tok, int nt, int64_t n, const char *a, lspec *sp) {
    sp->kind = LS_BLOCK;
    sp->n = n;
    sp->heads = 0; /* heads=H, else from head_dim=K or the width */
    sp->act = NMZ_ACT_GELU;
    if (!parse_options(tok, nt, 1, sp, a)) return 0;
    sp->heads_set = (sp->heads ? NMZ__HEADS_SET : 0) | (sp->head_dim ? NMZ__HEAD_DIM_SET : 0);
    if (sp->heads_set == NMZ__HEAD_DIM_SET) {
        if (sp->n % sp->head_dim) {
            nmz__fail(NMZ_ERR_ARG, "'%s': head_dim=%" PRId64 " does not divide the width %" PRId64 " (the heads are width / head_dim; "
                                   "heads=H with it sets both)", a, sp->head_dim, sp->n);
            return 0;
        }
        if (sp->n / sp->head_dim > INT_MAX) { /* (a count of heads is an int) */
            nmz__fail(NMZ_ERR_ARG, "'%s': head_dim=%" PRId64 " makes %" PRId64 " heads, more than an int counts", a, sp->head_dim,
                      sp->n / sp->head_dim);
            return 0;
        }
        sp->heads = (int)(sp->n / sp->head_dim);
    }
    if (!sp->heads) sp->heads = default_heads(sp->n);
    if (!sp->head_dim && sp->n % sp->heads) {
        nmz__fail(NMZ_ERR_ARG, "'%s': %d heads do not split the width %" PRId64 " evenly (heads must divide it)", a, sp->heads,
                  sp->n);
        return 0;
    }
    return 1;
}

int nmz__model_parse_text(char *const *args, int na, lspec *specs, int *n_specs,
                          text_layout *tl) {
    char **tok = NULL, *copy = NULL;
    const char *rest;
    int nt, k, i, ns = 0, ok = 0, n_layers = 0, have_out = 0, nobias = 0;
    int64_t n, cur;
    lspec embed, out, unpatch;
    lspec *layers = NULL;
    memset(tl, 0, sizeof *tl);
    memset(&embed, 0, sizeof embed);
    memset(&out, 0, sizeof out);
    memset(&unpatch, 0, sizeof unpatch);
    if (na < 1 || !parse_int(args[0], 1, INT64_MAX, &n)) {
        return fail1("a text model needs its maximum text length first, e.g. new text 320 64:embed 64 64 96:out%s", ""), 0;
    }
    tl->length = n;
    if (na < 2 || !lead_number(args[1], &n, &rest) || strncmp(rest, ":embed", 6) || (rest[6] && rest[6] != ':'))
        return fail1("a text model needs D:embed after its length, D the model's width, e.g. new text 320 64:embed 64 "
                     "64 96:out%s",
                     ""),
               0;
    if (!(copy = split_colons(args[1], &tok, &nt))) return nmz__fail(NMZ_ERR_NOMEM, "out of memory"), 0;
    embed.kind = LS_EMBED;
    embed.n = n;
    tl->pos_kind = NMZ_POS_LEARNED;
    for (k = 2; k < nt; k++) {
        if (!strncmp(tok[k], "pos=", 4)) {
            if (!strcmp(tok[k] + 4, "learned")) tl->pos_kind = NMZ_POS_LEARNED;
            else if (!strcmp(tok[k] + 4, "sin")) tl->pos_kind = NMZ_POS_SINUSOIDAL;
            else {
                fail1("'%s': pos=learned (a learned vector per position, the default) or pos=sin (fixed waves)", args[1]);
                goto out;
            }
            tl->pos_set = 1;
        } else if (*tok[k] && !parse_modifier(tok[k], &embed, args[1])) {
            goto out;
        }
    }
    free(copy);
    copy = NULL;
    tl->width = embed.n;
    cur = embed.n;
    if (!(layers = calloc((size_t)na + 1, sizeof *layers))) {
        fail1("out of memory%s", NULL);
        goto out;
    }
    for (i = 2; i < na; i++) {
        const char *a = args[i];
        lspec *sp = &layers[n_layers];
        if (have_out) {
            fail1("'%s' after the output: N:out is the last layer", a);
            goto out;
        }
        if (!strncmp(a, "res(", 4) || !lead_number(a, &n, &rest)) {
            if (strncmp(a, "res(", 4)) not_a_layer(a);
            else fail1("'%s' is not a layer of a text model: WIDTH (a Transformer block), WIDTH:rnn|lstm|gru, "
                       "WIDTH:dropout:rate=R, N:out (see `help new text`)", a);
            goto out;
        }
        if (!strncmp(rest, ":dropout", 8) && (rest[8] == ':' || !rest[8])) {
            if (!nmz__model_parse_layer(a, sp)) goto out;
            n_layers++;
            continue;
        }
        if (!(copy = split_colons(a, &tok, &nt))) {
            nmz__fail(NMZ_ERR_NOMEM, "out of memory");
            goto out;
        }
        if (unpatch.kind && (nt < 2 || strcmp(tok[1], "out"))) {
            fail1("'%s' after unpatch: C:out, the image, follows it", a);
            goto out;
        }
        if (nt >= 2 && !strcmp(tok[1], "unpatch")) { /* C:unpatch:k=K: the image's positions as the image */
            int64_t kk = 0;
            for (k = 2; k < nt; k++)
                if (strncmp(tok[k], "k=", 2) || !parse_int(tok[k] + 2, 1, INT64_MAX, &kk)) {
                    fail1("'%s': unpatch takes k=K, the side of the squares it lays out (as the image's patch:k=K)", a);
                    goto out;
                }
            if (!kk || n < 1) {
                fail1("'%s': write C:unpatch:k=K, C the image's channels and K its squares' side (e.g. 3:unpatch:k=4)", a);
                goto out;
            }
            if (nmz__mul64(nmz__mul64(kk, kk), n) < 0) { /* (each position to C*k*k values) */
                fail1("'%s': C*k*k, the values of one square, is more than a 64-bit integer counts", a);
                goto out;
            }
            unpatch.kind = LS_UNPATCH;
            unpatch.n = n;
            unpatch.kh = unpatch.kw = kk;
            unpatch.act = NMZ_ACT_LINEAR;
            free(copy);
            copy = NULL;
            continue;
        }
        if (unpatch.kind) { /* C:out: the image unpatch lays out, no weights and no options */
            if (nt > 2 || !parse_int(tok[0], 1, INT64_MAX, &n) || n != unpatch.n) {
                fail1(nt > 2 ? "'%s': an image output has no options" : "'%s': unpatch lays out an image of the channels it "
                                                                        "names: write them in C:out as in C:unpatch", a);
                goto out;
            }
            tl->image_out = n;
            have_out = 1;
        } else if (nt >= 2 && !strcmp(tok[1], "out") && parse_int(tok[0], 1, INT64_MAX, &n)) {
            int first = 2;
            tl->out_n = n;
            out.kind = LS_DENSE;
            out.n = VOCAB_UNITS;
            out.tied = 1;
            for (k = first; k < nt; k++) {
                if (!strcmp(tok[k], "untied")) out.tied = 0;
                else if (!strcmp(tok[k], "nobias")) nobias = 1; /* GPT-2's head: z = x*E^T */
                else if (*tok[k]) {
                    fail1("'%s': the output's options are untied (a table of its own instead of embed's) and nobias "
                          "(embed's table without a bias, GPT-2's head)", a);
                    goto out;
                }
            }
            if (nobias && !out.tied) {
                fail1("'%s': nobias is for an output that reuses embed's table (leave untied out)", a);
                goto out;
            }
            if (nobias && cur != embed.n) {
                fail1("'%s': nobias reuses embed's table, which needs the width that reaches the output to be embed's", a);
                goto out;
            }
            if (nobias) out.tied = 2;
            if (out.tied && cur != embed.n) { /* the embed table cannot be read backwards at another width */
                out.tied = 0;
                tl->out_auto_untied = cur;
            }
            have_out = 1;
        } else if ((nt >= 2 && (!strcmp(tok[1], "conv") || !strcmp(tok[1], "pool") ||
                                              !strcmp(tok[1], "bn") || !strcmp(tok[1], "embed") ||
                                              !strcmp(tok[1], "proj") || !strcmp(tok[1], "last") ||
                                              !strcmp(tok[1], "mean")))) {
            fail1("'%s' is not a layer of a text model: WIDTH (a Transformer block), WIDTH:rnn|lstm|gru, "
                  "WIDTH:dropout:rate=R, N:out (see `help new text`)",
                  a);
            goto out;
        } else {
            int r = parse_recurrent(tok, nt, n, a, sp);
            if (r == 0) goto out;
            if (r < 0 && !parse_block(tok, nt, n, a, sp)) goto out;
            if (r > 0) {
                cur = sp->n;
                tl->recurrent++;
            } else {
                tl->blocks++;
            }
            n_layers++;
        }
        free(copy);
        copy = NULL;
    }
    if (unpatch.kind && !have_out) {
        fail1("C:unpatch:k=K is followed by the image it lays out, C:out (e.g. 3:unpatch:k=4 3:out)%s", "");
        goto out;
    }
    if (!have_out) {
        fail1("a text model ends with its output layer, N:out: one score per character of the vocabulary (96:out for "
              "--vocab ascii), e.g. new text 320 64:embed 64 64 96:out%s",
              "");
        goto out;
    }
    if (tl->pos_set && !tl->blocks) {
        fail1("'%s': positions are for Transformer blocks; recurrent layers read the characters in order (leave pos= out)",
              args[1]);
        goto out;
    }
    /* embed, its positions (Transformers), the layers, the output's LayerNorm and the output */
    specs[ns++] = embed;
    if (tl->blocks) {
        lspec *p = &specs[ns++];
        memset(p, 0, sizeof *p);
        p->kind = LS_POS;
        p->posk = (nmz_posenc)tl->pos_kind;
        p->n = tl->length;
    }
    for (k = 0; k < n_layers; k++) specs[ns++] = layers[k];
    memset(&specs[ns], 0, sizeof specs[ns]);
    specs[ns].kind = LS_LN;
    tl->ln_index = ns++;
    specs[ns] = unpatch.kind ? unpatch : out;
    tl->out_index = ns++;
    *n_specs = ns;
    ok = 1;
out:
    free(copy);
    free(layers);
    return ok;
}

/* ------------------------------------------------------- time series */

/* N:WORD with WORD one of the series layers: the layers make a time-series model */
static int series_word(const char *a, const char *word) {
    const char *c = strchr(a, ':');
    size_t n = strlen(word);
    if (!c || c == a || strspn(a, "0123456789") != (size_t)(c - a)) return 0;
    return !strncmp(c + 1, word, n) && (c[1 + n] == '\0' || c[1 + n] == ':');
}

int nmz__model_is_series(char *const *args, int na) {
    int i;
    for (i = 0; i < na; i++)
        if (series_word(args[i], "proj") || series_word(args[i], "lstm") || series_word(args[i], "gru") ||
            series_word(args[i], "rnn") || series_word(args[i], "last") || series_word(args[i], "mean"))
            return 1;
    return 0;
}

/* a part of a time-series model's res( ... ): W (a block), W:rnn|lstm|gru, W:dropout:rate=R, res( ... ) */
static int parse_series_part(const char *s, lspec *sp) {
    char *copy, **tok;
    const char *rest;
    int nt, ok = 0, r;
    int64_t n;
    memset(sp, 0, sizeof *sp);
    if (!strncmp(s, "res(", 4)) return parse_res(s, sp, parse_series_part);
    if (!lead_number(s, &n, &rest)) return not_a_layer(s);
    if (!strncmp(rest, ":dropout", 8)) return nmz__model_parse_layer(s, sp);
    if (!(copy = split_colons(s, &tok, &nt))) return nmz__fail(NMZ_ERR_NOMEM, "out of memory"), 0;
    r = parse_recurrent(tok, nt, n, s, sp);
    ok = r > 0 || (r < 0 && parse_block(tok, nt, n, s, sp));
    free(copy);
    return ok;
}

int nmz__model_parse_series(char *const *args, int na, int64_t steps, int64_t features, lspec *specs, int *n_specs,
                            int seq_out) {
    char **tok = NULL, *copy = NULL;
    const char *rest;
    int i, k, nt, ns = 0, ok = 0, pooled = 0, blocks = 0, n_layers = 0, pos_set = 0;
    int pos_kind = -1; /* -1 none, else nmz_posenc */
    int64_t n;
    lspec proj, *layers = calloc((size_t)na + 1, sizeof *layers);
    const char *proj_arg = NULL;
    (void)features;
    memset(&proj, 0, sizeof proj);
    if (!layers) return fail1("out of memory%s", NULL), 0;
    for (i = 0; i < na && !series_word(args[i], "last") && !series_word(args[i], "mean"); i++) {
    }
    if (i == na && !seq_out) {
        fail1("a time-series model turns its steps into one vector before the dense head: N:last (the last step) or "
              "N:mean (the mean over the steps), e.g. new 64x4 32:lstm 32:last 1%s",
              "");
        goto out;
    }
    if (i < na && seq_out) {
        fail1("'%s': a join's branch ends with its positions (the layers after the join read them all)", args[i]);
        goto out;
    }
    for (i = 0; i < na; i++) {
        const char *a = args[i];
        lspec *sp = &layers[n_layers];
        if (pooled) { /* the dense head */
            if (nmz__model_is_series(args + i, 1)) {
                fail1("'%s' after the pooling: the steps are one vector there, and the rest of the model is its dense "
                      "head (e.g. 16:relu 1:linear)",
                      a);
                goto out;
            }
            if (!nmz__model_parse_layer(a, sp)) goto out;
            n_layers++; /* freed below on an error */
            if (sp->kind != LS_DENSE && sp->kind != LS_DROPOUT && sp->kind != LS_BN && sp->kind != LS_RES) {
                fail1("'%s' after the pooling: the head of a time-series model is dense layers (e.g. 16:relu "
                      "1:linear), with N:dropout, N:bn or res( ... ) between them",
                      a);
                goto out;
            }
            continue;
        }
        if (!strncmp(a, "res(", 4)) {
            if (!parse_res(a, sp, parse_series_part)) goto out;
            n_layers++;
            for (k = 0; k < sp->n_sub; k++) blocks += sp->sub[k].kind == LS_BLOCK;
            continue;
        }
        if (!lead_number(a, &n, &rest)) {
            not_a_layer(a);
            goto out;
        }
        if (!strncmp(rest, ":dropout", 8) && (rest[8] == ':' || !rest[8])) {
            if (!nmz__model_parse_layer(a, sp)) goto out;
            n_layers++;
            continue;
        }
        if (!(copy = split_colons(a, &tok, &nt))) {
            nmz__fail(NMZ_ERR_NOMEM, "out of memory");
            goto out;
        }
        if (nt >= 2 && !strcmp(tok[1], "proj")) {
            if (i != 0) {
                fail1("'%s': N:proj is the first layer of a time-series model (it maps each step's features to the "
                      "model's width)",
                      a);
                goto out;
            }
            proj.kind = LS_PROJ;
            proj.n = n;
            proj_arg = a;
            for (k = 2; k < nt; k++) {
                if (!strncmp(tok[k], "pos=", 4)) {
                    const char *v = tok[k] + 4;
                    if (!strcmp(v, "learned")) pos_kind = NMZ_POS_LEARNED;
                    else if (!strcmp(v, "sin")) pos_kind = NMZ_POS_SINUSOIDAL;
                    else if (!strcmp(v, "none")) pos_kind = -1;
                    else {
                        fail1("'%s': pos=learned (a learned vector per step, the default with blocks), pos=sin (fixed "
                              "waves) or pos=none",
                              a);
                        goto out;
                    }
                    pos_set = 1;
                } else if (*tok[k] && !parse_modifier(tok[k], &proj, a)) {
                    goto out;
                }
            }
        } else if (nt >= 2 && (!strcmp(tok[1], "last") || !strcmp(tok[1], "mean"))) {
            sp->kind = tok[1][0] == 'l' ? LS_LAST : LS_TMEAN;
            sp->n = n;
            if (!parse_options(tok, nt, 2, sp, a)) goto out;
            pooled = 1;
            n_layers++;
        } else {
            int r = parse_recurrent(tok, nt, n, a, sp);
            if (r == 0) goto out;
            if (r < 0) {
                if (nt >= 2 && (!strcmp(tok[1], "conv") || !strcmp(tok[1], "pool") || !strcmp(tok[1], "bn") ||
                                !strcmp(tok[1], "embed") || !strcmp(tok[1], "out"))) {
                    fail1("'%s' is not a layer of a time-series model: N:proj, N (a Transformer block), "
                          "N:lstm|gru|rnn, N:dropout, res( ... ), then N:last or N:mean and the dense head "
                          "(see `help new series`)",
                          a);
                    goto out;
                }
                if (proj.kind != LS_PROJ) {
                    fail1("'%s': Transformer blocks need N:proj first, the model's width and its positions (e.g. new "
                          "64x4 32:proj 32 32:last 1); recurrent layers read the features directly",
                          a);
                    goto out;
                }
                if (!parse_block(tok, nt, n, a, sp)) goto out;
                blocks++;
            }
            n_layers++;
        }
        free(copy);
        copy = NULL;
    }
    if (!pos_set && (blocks || seq_out)) pos_kind = NMZ_POS_LEARNED; /* (a branch's positions: the join's blocks') */
    if (pos_kind >= 0 && !blocks && !seq_out) {
        fail1("'%s': positions are for Transformer blocks; recurrent layers read the steps in order (leave pos= out)",
              proj_arg);
        goto out;
    }
    if (proj.kind == LS_PROJ) specs[ns++] = proj;
    if (pos_kind >= 0) {
        lspec *p = &specs[ns++];
        memset(p, 0, sizeof *p);
        p->kind = LS_POS;
        p->posk = (nmz_posenc)pos_kind;
        p->n = steps;
    }
    for (k = 0; k < n_layers; k++) specs[ns++] = layers[k];
    n_layers = 0; /* now the caller's */
    *n_specs = ns;
    ok = 1;
out:
    free(copy);
    for (k = 0; k < n_layers; k++) nmz__model_free_spec_parts(&layers[k]);
    free(layers);
    return ok;
}

int nmz__model_is_patches(char *const *args, int na) {
    int i;
    for (i = 0; i < na; i++)
        if (series_word(args[i], "patch")) return 1;
    return 0;
}

/* the series parser's error about the proj, said of the patch the user wrote */
static void patch_error(const char *proj, const char *patch) {
    char *msg = nmz__strdup(nmz_last_error()), *out, *again;
    const char *at;
    size_t pl = strlen(proj);
    if (!msg) return;
    if (!(at = strstr(msg, proj)) || at == msg || at[-1] != '\'' || at[pl] != '\'' || (size_t)(at - msg) > INT_MAX) {
        free(msg);
        return;
    }
    out = nmz__aprintf("%.*s%s%s", (int)(at - msg), msg, patch, at + pl);
    free(msg);
    if (!out) return;
    if ((at = strstr(out, "proj takes pos=")) != NULL && (size_t)(at - out) <= INT_MAX &&
        (again = nmz__aprintf("%.*spatch takes k=K, pos=%s", (int)(at - out), out, at + strlen("proj takes pos="))) != NULL) {
        free(out);
        out = again;
    }
    nmz__fail(NMZ_ERR_ARG, "%s", out);
    free(out);
}

/* N:patch:k=K[:OPTIONS] becomes N:proj[:OPTIONS] of a series of the squares, and the output gets the mean over the
 * squares before it unless N:mean or N:last is written; then the proj is the patch (the patches layer before it) */
int nmz__model_parse_patches(char *const *args, int na, int64_t C, int64_t H, int64_t W, lspec *specs, int *n_specs,
                             int seq_out) {
    char **tok = NULL, *copy = NULL, **a2 = NULL, *proj;
    nmz__sb pj = {NULL, 0, 0, 0}; /* N:proj and the patch's options, whole */
    int i, nt, n2 = 0, pooled = 0, ok = 0;
    int64_t n, k = 0, w;
    const char *rest;
    for (i = 1; i < na; i++) {
        if (series_word(args[i], "patch"))
            return fail1("'%s': N:patch is the first layer of an image model (the image's squares, each a vector)",
                         args[i]),
                   0;
        pooled |= series_word(args[i], "mean") || series_word(args[i], "last");
    }
    if (!lead_number(args[0], &n, &rest)) return not_a_layer(args[0]);
    if (!(copy = split_colons(args[0], &tok, &nt))) return nmz__fail(NMZ_ERR_NOMEM, "out of memory"), 0;
    nmz__sb_add(&pj, "%" PRId64 ":proj", n);
    for (i = 2; i < nt; i++) {
        int64_t v;
        if (!strncmp(tok[i], "k=", 2)) {
            if (!parse_int(tok[i] + 2, 1, INT64_MAX, &v)) break;
            k = v;
        } else {
            nmz__sb_add(&pj, ":%s", tok[i]);
        }
    }
    proj = pj.s;
    if (pj.oom || !proj) {
        nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        goto out;
    }
    if (i < nt || !k) {
        fail1("'%s': patch needs k=K, the side of its squares (e.g. 64:patch:k=7 for 28x28 images)", args[0]);
        goto out;
    }
    if (H % k || W % k) {
        nmz__fail(NMZ_ERR_ARG, "'%s': the image is %" PRId64 "x%" PRId64 ", not a multiple of k=%" PRId64, args[0], H, W, k);
        goto out;
    }
    if (na < 2 && !seq_out) {
        fail1("'%s': an output layer follows the patches (e.g. 64:patch:k=7 64 64 10)", args[0]);
        goto out;
    }
    if (!(a2 = calloc((size_t)na + 1, sizeof *a2))) {
        fail1("out of memory%s", NULL);
        goto out;
    }
    a2[n2++] = proj;
    for (i = 1; i < na - !seq_out; i++) a2[n2++] = args[i];
    if (!pooled && !seq_out) a2[n2++] = "1:mean"; /* (its width set below) */
    if (!seq_out) a2[n2++] = args[na - 1];
    if (nmz__mul64(H / k, W / k) < 0 || nmz__mul64(nmz__mul64(k, k), C > 0 ? C : 1) < 0) { /* (the squares, their values) */
        nmz__fail(NMZ_ERR_ARG, "'%s': the image's squares or their values are more than a 64-bit integer counts", args[0]);
        goto out;
    }
    if (!nmz__model_parse_series(a2, n2, (H / k) * (W / k), C * k * k, specs, n_specs, seq_out)) {
        patch_error(proj, args[0]);
        goto out;
    }
    for (i = 0, w = n; i < *n_specs; i++) { /* the patch, and the mean at the width that reaches it */
        lspec *s = &specs[i];
        if (s->kind == LS_PROJ) {
            s->kind = LS_PATCH;
            s->kh = s->kw = k;
        } else if (IS_RECURRENT(s->kind)) {
            w = s->n;
        } else if (s->kind == LS_TMEAN && !pooled) {
            s->n = w;
        }
    }
    ok = 1;
out:
    free(a2);
    nmz__sb_free(&pj);
    free(copy);
    return ok;
}

/* ----------------------------------------------------------- widths */

static const char *type_word(ls_kind k) {
    switch (k) {
    case LS_CONV: return "conv";
    case LS_POOL: return "pool";
    case LS_BN: return "bn";
    case LS_DROPOUT: return "dropout";
    case LS_RES: return "res( ... )";
    case LS_EMBED: return "embed";
    case LS_PROJ: return "proj";
    case LS_RNN: return "rnn";
    case LS_LSTM: return "lstm";
    case LS_GRU: return "gru";
    case LS_LAST: return "last";
    case LS_TMEAN: return "mean";
    case LS_PATCH: return "patch";
    case LS_UNPATCH: return "unpatch";
    default: return "";
    }
}

/* a layer as it is written, with the number n: "8:conv", "64", "res( ... )" */
static void layer_label(char *b, size_t bn, const lspec *sp, int64_t n) {
    const char *t = type_word(sp->kind);
    if (sp->kind == LS_RES) snprintf(b, bn, "%s", t);
    else snprintf(b, bn, "%" PRId64 "%s%s", n, *t ? ":" : "", t);
}

int nmz__model_check_widths(lspec *sp, int n, int64_t *w, int *map, char *from, size_t fn) {
    int i;
    for (i = 0; i < n; i++) {
        lspec *s = &sp[i];
        char have[48], want[48];
        if ((s->kind == LS_DENSE && s->n != VOCAB_UNITS) || s->kind == LS_EMBED || s->kind == LS_PROJ || s->kind == LS_PATCH ||
            IS_RECURRENT(s->kind) || s->kind == LS_CONV) { /* these set the width */
            *w = s->n;
            *map = s->kind == LS_CONV;
            if (s->kind == LS_DENSE) snprintf(from, fn, "the dense layer %" PRId64, s->n);
            else layer_label(from, fn, s, s->n);
            continue;
        }
        if (s->kind != LS_BLOCK && s->kind != LS_LAST && s->kind != LS_TMEAN && s->kind != LS_POOL &&
            s->kind != LS_BN && s->kind != LS_DROPOUT && s->kind != LS_RES)
            continue; /* positions, LayerNorm, the text output */
        if (s->kind == LS_RES) s->n = *w; /* y = x + f(x): the width it receives */
        layer_label(have, sizeof have, s, s->n);
        layer_label(want, sizeof want, s, *w);
        if (s->n != *w) {
            nmz__fail(NMZ_ERR_ARG, "%s%s: the layer keeps the %s it receives, %" PRId64 " (from %s); write %s", have,
                      s->kind == LS_BLOCK ? " (a Transformer block)" : "", *map ? "channels" : "width", *w, from, want);
            return 0;
        }
        if (s->kind == LS_RES) { /* f, from the width res receives; y = x + f(x) needs it back */
            int64_t fw = *w;
            int fmap = *map;
            char ffrom[64];
            snprintf(ffrom, sizeof ffrom, "%s", from);
            if (!nmz__model_check_widths(s->sub, s->n_sub, &fw, &fmap, ffrom, sizeof ffrom)) return 0;
            if (fw != *w) {
                nmz__fail(NMZ_ERR_ARG, "%s: f ends with a width of %" PRId64 " (from %s), but y = x + f(x) needs the %" PRId64 " it "
                                       "receives: its last layer must give %" PRId64,
                          have, fw, ffrom, *w, *w);
                return 0;
            }
        }
    }
    return 1;
}

/* ------------------------------------------------------------- join */

int nmz__model_is_join(const char *input) { return input && !strncmp(input, "join(", 5); }

/* one branch, its words w[0..n): image CxHxW D:patch:k=K LAYER..., or text LEN D:embed. Its layers into b->sub;
 * a text branch's LEN and embed in *text_len and *embed (the output after the join needs them). 1, or 0 */
static int parse_branch(char **w, int n, lspec *b, const char **text_len, const char **embed) {
    int64_t v;
    memset(b, 0, sizeof *b);
    b->kind = LS_BRANCH;
    if (n >= 3 && !strcmp(w[0], "image")) {
        int r = 0;
        int64_t sh[NMZ_MAX_RANK];
        const char *x1 = strchr(w[1], 'x');
        if (!x1 || !strchr(x1 + 1, 'x') || !nmz__model_parse_input(w[1], &r, sh) || r != 3) /* (1x...: grey) */
            return fail1("join: an image branch is image CxHxW (channels x height x width, e.g. 3x64x64), got '%s'", w[1]),
                   0;
        if (!series_word(w[2], "patch"))
            return fail1("'%s': an image branch starts with D:patch:k=K (its squares, each a vector of the width D)", w[2]),
                   0;
        if (!(b->sub = calloc((size_t)n + 4, sizeof *b->sub))) return fail1("out of memory%s", NULL), 0;
        b->in_rank = 3;
        memcpy(b->in_shape, sh, sizeof b->in_shape);
        return nmz__model_parse_patches(w + 2, n - 2, sh[0], sh[1], sh[2], b->sub, &b->n_sub, 1);
    }
    if (n >= 1 && !strcmp(w[0], "text")) {
        if (n != 3 || !parse_int(w[1], 1, INT64_MAX, &v))
            return fail1(n > 3 ? "'%s': a text branch is text LEN D:embed; the layers that read the image and the text "
                                 "come after the join"
                               : "join: a text branch is text LEN D:embed, LEN its longest text (e.g. text 1024 "
                                 "512:embed)%s",
                         n > 3 ? w[3] : ""),
                   0;
        b->in_rank = 1;
        b->in_shape[0] = NMZ_ANY_LENGTH;
        *text_len = w[1];
        *embed = w[2];
        return 1;
    }
    return fail1("'%s': a join's branch starts with image CxHxW or text LEN, e.g. join( image 3x64x64 512:patch:k=8 + "
                 "text 1024 512:embed )",
                 n ? w[0] : "+"),
           0;
}

/* the width a branch's layers end at (the width every block keeps, checked first) */
static int branch_width(const lspec *b, int64_t *w) {
    int map = 0;
    char from[64] = "the image";
    *w = b->in_shape[0];
    return nmz__model_check_widths(b->sub, b->n_sub, w, &map, from, sizeof from);
}

int nmz__model_parse_join(char *const *args, int na, lspec *specs, int *n_specs, text_layout *tl) {
    char **w = NULL, *all = NULL, *c, **keep = NULL;
    const char *text_len = NULL, *embed = NULL;
    int nw = 0, i, close = -1, level = 0, nb = 0, start = 0, ok = 0, ns = 0, room = 0;
    int64_t D = 0, width;
    lspec *b = NULL, *tx = NULL; /* the branches (nb; room for one per "+" and one) */
    char **targs = NULL;
    nmz__sb widths = {NULL, 0, 0, 0}; /* "image 512, text 512": the branches' widths, for the error */
    size_t total = 1;
    for (i = 0; i < na; i++) total += strlen(args[i]) + 1;
    if (!(all = malloc(total)) || !(w = calloc(total / 2 + 2, sizeof *w))) goto nomem;
    /* the words, also several in one argument (join( ... ) quoted in a shell); "join(" and ")" may touch the
     * words next to them; the parentheses of res( ... ) inside are its own */
    for (*all = '\0', i = 0; i < na; i++) strcat(strcat(all, i ? " " : ""), i ? args[i] : args[0] + 5);
    for (c = all; *c;) {
        char *word;
        int depth = 0;
        size_t len;
        while (*c == ' ' || *c == '\t' || *c == '\n') c++;
        if (!*c) break;
        for (word = c; *c && *c != ' ' && *c != '\t' && *c != '\n'; c++) depth += (*c == '(') - (*c == ')');
        if (*c) *c++ = '\0';
        len = strlen(word);
        if (close < 0 && level + depth < 0) { /* the join's ")" */
            word[len - 1] = '\0';
            if (len > 1) w[nw++] = word;
            close = nw;
            continue;
        }
        if (close < 0) level += depth;
        w[nw++] = word;
    }
    if (close >= 0) { /* each res( ... ) of the branches one word */
        int nb_words = close, n_keep = 0;
        if (!(keep = calloc((size_t)nw + 1, sizeof *keep))) goto nomem;
        if (!nmz__model_group_res(w, &nb_words, keep, &n_keep)) goto out;
        memmove(w + nb_words, w + close, (size_t)(nw - close) * sizeof *w);
        nw -= close - nb_words;
        close = nb_words;
    }
    if (close < 0) {
        fail1("join( ... ) is not closed: write its branches between the parentheses, e.g. join( image 3x64x64 "
              "512:patch:k=8 + text 1024 512:embed ) 512:attn=prefix 96:out%s", "");
        goto out;
    }
    for (i = 0; i <= close; i++) room += i == close || !strcmp(w[i], "+");
    if (!(b = calloc((size_t)room, sizeof *b))) goto nomem;
    for (i = 0; i <= close; i++) { /* the branches, split at "+" */
        if (i < close && strcmp(w[i], "+")) continue;
        if (!parse_branch(w + start, i - start, &b[nb], &text_len, &embed)) goto out;
        nb++;
        start = i + 1;
    }
    if (nb != 2 || b[0].in_rank == b[1].in_rank) { /* (the layer takes more; the data has these two) */
        fail1("join reads an image and a text: join( image CxHxW D:patch:k=K ... + text LEN D:embed )%s", "");
        goto out;
    }
    /* the layers after the join as a text model's after its embed: LEN D:embed LAYER... V:out */
    if (!(targs = calloc((size_t)(nw - close) + 3, sizeof *targs)) || !(tx = calloc((size_t)(nw - close) + 8, sizeof *tx)))
        goto nomem;
    targs[0] = (char *)text_len;
    targs[1] = (char *)embed;
    for (i = close; i < nw; i++) targs[2 + i - close] = w[i];
    if (!nmz__model_parse_text(targs, 2 + nw - close, tx, &ns, tl)) goto out;
    if (b[0].in_rank == 1 && !tl->image_out) { /* (a text written after the image it is about) */
        fail1("join reads an image, then its text, when the model writes text: join( image CxHxW D:patch:k=K ... + text "
              "LEN D:embed ) (one that writes an image, C:unpatch:k=K C:out, reads them in either order)%s", "");
        goto out;
    }
    D = tl->width;
    for (i = 0; i < nb; i++) { /* every branch ends at the text's width */
        if (b[i].in_rank == 1) {
            int p = tx[1].kind == LS_POS; /* the text branch: embed and its positions (always: the join's blocks') */
            if (!(b[i].sub = calloc(2, sizeof *b[i].sub))) goto nomem;
            b[i].sub[0] = tx[0];
            if (p) b[i].sub[1] = tx[1];
            else b[i].sub[1].kind = LS_POS, b[i].sub[1].posk = (nmz_posenc)tl->pos_kind, b[i].sub[1].n = tl->length;
            b[i].n_sub = 2;
            memmove(tx, tx + 1 + p, (size_t)(ns - 1 - p) * sizeof *tx);
            ns -= 1 + p;
            tl->ln_index -= 1 + p;
            tl->out_index -= 1 + p;
            width = D;
        } else if (!branch_width(&b[i], &width)) {
            goto out;
        }
        nmz__sb_add(&widths, "%s%s %" PRId64, i ? ", " : "", b[i].in_rank == 1 ? "text" : "image", width);
        b[i].n = width;
    }
    for (i = 0; i < nb; i++)
        if (b[i].n != D) {
            nmz__fail(NMZ_ERR_ARG, "join: the branches end at different widths (%s): each must end at the width of "
                                   "the layers after the join", widths.oom ? "?" : nmz__sb_str(&widths));
            goto out;
        }
    memset(&specs[0], 0, sizeof specs[0]);
    specs[0].kind = LS_JOIN;
    specs[0].n = D;
    specs[0].sub = b;
    specs[0].n_sub = nb;
    b = NULL;
    for (i = 0; i < ns; i++) specs[1 + i] = tx[i];
    *n_specs = ns + 1;
    tl->ln_index++;
    tl->out_index++;
    ok = 1;
    goto out;
nomem:
    fail1("out of memory%s", NULL);
out:
    if (b)
        for (i = 0; i < room; i++) nmz__model_free_spec_parts(&b[i]);
    free(b);
    free(tx);
    free(targs);
    nmz__sb_free(&widths);
    free(w);
    free(all);
    for (i = 0; keep && keep[i]; i++) free(keep[i]);
    free(keep);
    return ok;
}
