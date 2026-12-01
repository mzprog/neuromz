/* spec.c — the layer grammar of `neuromz new`; model.c builds and
 * explains the net from what it parses (decision 219).
 *
 *   input:   N  |  CxHxW  |  HxW (= 1xHxW)
 *   dense:   N[:ACT][:INIT]            or dense:N[:ACT][:INIT]
 *   conv:    conv:FILTERS:K[:ACT][:INIT][:stride=S][:pad=P|same]   K = 3 or 3x5
 *   pool:    pool:K[:stride=S]          (also maxpool:K)
 *   other:   flatten | dropout:RATE
 *   text:    input `text` (+ --data FILE for the vocabulary), embed:D[:INIT],
 *            rnn:H[:INIT], lstm:H[:INIT][:forget_bias=F], gru:H[:INIT]
 *            (INIT: auto = orthogonal, orthogonal, xavier, he), and
 *            `vocab[:ACT]` = a dense output with one unit per character
 *            (applied at every time step); recurrent layers can be stacked,
 *            with dropout:RATE between them
 *   transformer (text input):
 *            pos:learned:CTX | pos:sin:CTX      position encoding, context CTX
 *            block[:heads=H][:head_dim=K][:ff=F][:gelu|gelu_tanh|relu][:dropout=R]
 *                                               pre-LN Transformer block
 *            attn[:heads=H][:head_dim=K]  ffn[:F][:gelu|gelu_tanh|relu]  ln
 *                                               the block's parts on their own
 *            vocab:tied                         output = embedding matrix, transposed
 *   time series and convolutions (decisions 181-189, parse_layer_ext):
 *            input STEPSxFEATURES (e.g. 500x4) = a numeric sequence [T, F]
 *            when the net has a sequence layer (rnn, lstm, gru, proj, pos,
 *            block, attn, ffn, ln, last, tmean) and no conv/pool layer
 *            pool:KxL | maxpool:KxL | avgpool:K[xL] | pool:K[xL]:avg|max,
 *            [:stride=S|SxT]          (pool:K[:stride=S] is maxpool2d, as before)
 *            bn | batchnorm[:momentum=M][:eps=E]
 *            res(SPEC,SPEC,...)       y = x + f(x), f = the specs in order
 *            proj:D[:ACT][:INIT]      a dense layer on the last dimension
 *            last | tmean             [T, H] -> [H]: the last step, the mean
 * A flatten is inserted automatically before a dense layer that follows
 * conv/pool layers. The last layer must be dense (the output). */
#include "model_internal.h"

#include <errno.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* -------------------------------------------------------------- parsing */

int nmz__model_parse_input(const char *s, int *rank, int *shape) {
    long a, b, c;
    char *copy = nmz__strdup(s), *p1, *p2;
    int ok = 0;
    if (!copy) return 0;
    p1 = strchr(copy, 'x');
    if (p1) *p1++ = '\0';
    p2 = p1 ? strchr(p1, 'x') : NULL;
    if (p2) *p2++ = '\0';
    if (!parse_int(copy, 1, 1000000, &a)) goto out;
    if (!p1) {
        *rank = 1;
        shape[0] = (int)a;
    } else if (!parse_int(p1, 1, 100000, &b)) {
        goto out;
    } else if (!p2) {
        *rank = 3; /* HxW = 1 channel */
        shape[0] = 1;
        shape[1] = (int)a;
        shape[2] = (int)b;
    } else if (!parse_int(p2, 1, 100000, &c)) {
        goto out;
    } else {
        *rank = 3;
        shape[0] = (int)a;
        shape[1] = (int)b;
        shape[2] = (int)c;
    }
    ok = 1;
out:
    free(copy);
    return ok;
}

/* ------------------------------ layers for time series and convolutions
 * (decisions 181-189): pool with any window, stride and kind; batchnorm;
 * res(SPEC,...); proj:D; last; tmean. Their own functions, so the grammar
 * of the older layers above and below is untouched. */


void nmz__model_free_spec_parts(lspec *sp) {
    int i;
    if (!sp || !sp->sub) return;
    for (i = 0; i < sp->n_sub; i++) nmz__model_free_spec_parts(&sp->sub[i]);
    free(sp->sub);
    sp->sub = NULL;
    sp->n_sub = 0;
}

/* 1 parsed, 0 error (message set), -1 not one of these layers */
static int parse_layer_ext(char **tok, int nt, const char *s, lspec *sp, int *first) {
    long n;
    if (!strcmp(tok[0], "pool") || !strcmp(tok[0], "maxpool") || !strcmp(tok[0], "avgpool")) {
        long a = 0, b = 0; /* set by parse_int when ok (MSVC C4701 cannot see that) */
        char buf[32], *x;
        int ok = nt >= 2 && strlen(tok[1]) < sizeof buf;
        if (ok) {
            strcpy(buf, tok[1]);
            x = strchr(buf, 'x');
            if (x) *x++ = '\0';
            ok = parse_int(buf, 1, 1000, &a) && (!x || parse_int(x, 1, 1000, &b));
            if (ok && !x) b = a;
        }
        if (!ok)
            return fail1("pool needs a window size: pool:K (e.g. pool:2) or pool:KxL (e.g. pool:2x1), got '%s'", s), 0;
        sp->kind = LS_POOL;
        sp->n = (int)a;
        sp->kh = (int)a;
        sp->kw = (int)b;
        sp->pool_avg = tok[0][0] == 'a';
        *first = 2;
        return 1;
    }
    if (!strcmp(tok[0], "bn") || !strcmp(tok[0], "batchnorm")) {
        sp->kind = LS_BN;
        *first = 1;
        return 1;
    }
    if (!strcmp(tok[0], "last") || !strcmp(tok[0], "tmean")) {
        sp->kind = tok[0][0] == 'l' ? LS_LAST : LS_TMEAN;
        *first = 1;
        return 1;
    }
    if (!strcmp(tok[0], "proj")) {
        if (nt < 2 || !parse_int(tok[1], 1, 1000000, &n))
            return fail1("proj needs a size: proj:D (a dense layer on every step, e.g. proj:32), got '%s'", s), 0;
        sp->kind = LS_PROJ;
        sp->n = (int)n;
        *first = 2;
        return 1;
    }
    return -1;
}

/* the modifiers of the layers above: 1 ok, 0 error, -1 not theirs */
static int parse_modifier_ext(const char *tok, lspec *sp, const char *whole) {
    char buf[64], *eq;
    double d;
    long a = 0, b = 0; /* set by parse_int when ok (MSVC C4701 cannot see that) */
    if (sp->kind != LS_POOL && sp->kind != LS_BN && sp->kind != LS_PROJ && sp->kind != LS_LAST && sp->kind != LS_TMEAN)
        return -1;
    strcpy(buf, tok); /* the caller checked the length */
    eq = strchr(buf, '=');
    if (eq) *eq++ = '\0';
    if (sp->kind == LS_POOL) {
        if (eq && !strcmp(buf, "stride")) {
            char *x = strchr(eq, 'x');
            if (x) *x++ = '\0';
            if (!parse_int(eq, 1, 1000, &a) || (x && !parse_int(x, 1, 1000, &b)))
                return fail1("stride must be a positive integer, or SxT for rows x columns, in '%s'", whole), 0;
            if (!x) b = a;
            sp->sh = (int)a;
            sp->sw = (int)b;
            sp->stride = a == b ? (int)a : 0;
            return 1;
        }
        if (!eq && (!strcmp(buf, "avg") || !strcmp(buf, "max"))) {
            sp->pool_avg = buf[0] == 'a';
            return 1;
        }
        return fail1("'%s': pool takes stride=S or stride=SxT, and max or avg (e.g. pool:2x2:stride=1x2:avg)", whole), 0;
    }
    if (sp->kind == LS_BN) {
        if (eq && !strcmp(buf, "momentum")) {
            if (!parse_double(eq, &d) || !(d > 0 && d <= 1))
                return fail1("batchnorm momentum must be in (0, 1] (0.1 is usual): '%s'", whole), 0;
            sp->momentum = (float)d;
            sp->act_set = 1; /* the tag says [yours] */
            return 1;
        }
        if (eq && (!strcmp(buf, "eps") || !strcmp(buf, "epsilon"))) {
            if (!parse_double(eq, &d) || !(d > 0 && d < 1))
                return fail1("batchnorm eps must be in (0, 1) (1e-5 is usual): '%s'", whole), 0;
            sp->eps = (float)d;
            sp->act_set = 1;
            return 1;
        }
        return fail1("'%s': batchnorm takes momentum=M and eps=E (e.g. bn:momentum=0.1:eps=1e-5)", whole), 0;
    }
    if (sp->kind == LS_PROJ) {
        nmz_act act;
        nmz_init in;
        if (nmz_act_parse(buf, &act) == NMZ_OK && act != NMZ_ACT_SOFTMAX) {
            sp->act = act;
            sp->act_set = 1;
            if (eq) {
                if (act != NMZ_ACT_LEAKY_RELU || !parse_double(eq, &d) || d <= 0 || d >= 1)
                    return fail1("only leaky_relu takes a parameter, in (0,1): '%s'", whole), 0;
                sp->alpha = (float)d;
            }
            return 1;
        }
        if (!eq && nmz_init_parse(buf, &in) == NMZ_OK && in != NMZ_INIT_ORTHOGONAL) {
            sp->init = in;
            sp->init_set = in != NMZ_INIT_AUTO;
            return 1;
        }
        return fail1("'%s': proj takes an activation (linear tanh relu ...) and an init (auto xavier he)", whole), 0;
    }
    return fail1("'%s': last and tmean take no options", whole), 0;
}

static void free_parts(lspec *parts, int n) {
    int i;
    for (i = 0; i < n; i++) nmz__model_free_spec_parts(&parts[i]);
    free(parts);
}

/* res(SPEC,SPEC,...): the parts split at the commas outside parentheses */
static int parse_res(const char *s, lspec *sp) {
    size_t len = strlen(s), i, start = 4;
    int depth = 0, n = 0, cap = 0;
    lspec *parts = NULL;
    memset(sp, 0, sizeof *sp);
    for (i = 3; i < len; i++) { /* "res(" ... ")" with balanced parentheses, nothing after */
        if (s[i] == '(') depth++;
        if (s[i] == ')' && (--depth < 0 || (depth == 0 && i != len - 1))) break;
    }
    if (i != len || depth != 0 || len < 6)
        return fail1(len < 6 && depth == 0 ? "res(...) needs its layers between the parentheses, e.g. res(16:relu,16), "
                                             "got '%s'"
                                           : "res(...): unbalanced parentheses or text after the closing one in '%s'",
                     s),
               0;
    for (i = 4, depth = 0; i < len; i++) {
        char c = s[i];
        if (c == '(') depth++;
        if (c == ')' && i != len - 1) depth--;
        if ((c == ',' && depth == 0) || i == len - 1) {
            char part[512];
            size_t m = i - start;
            if (m == 0 || m >= sizeof part) {
                free_parts(parts, n);
                return fail1(m ? "res(...): a part is too long in '%s'"
                               : "res(...): an empty part in '%s' (separate the parts with single commas)",
                             s),
                       0;
            }
            if (n == 64) {
                free_parts(parts, n);
                return fail1("res(...) takes at most 64 parts: '%s'", s), 0;
            }
            if (n == cap) {
                lspec *p2 = realloc(parts, (size_t)(cap = cap ? 2 * cap : 4) * sizeof *p2);
                if (!p2) {
                    free_parts(parts, n);
                    return fail1("out of memory%s", NULL), 0;
                }
                parts = p2;
            }
            memcpy(part, s + start, m);
            part[m] = '\0';
            if (!nmz__model_parse_layer(part, &parts[n])) {
                char msg[600];
                nmz_status st = nmz__last_status();
                snprintf(msg, sizeof msg, "%s", nmz_last_error());
                free_parts(parts, n);
                nmz__fail(st, "in %s: %s", s, msg);
                return 0;
            }
            n++;
            start = i + 1;
        }
    }
    sp->kind = LS_RES;
    sp->sub = parts;
    sp->n_sub = n;
    return 1;
}

/* act[=alpha] | init | key=value modifiers after the fixed fields */
static int parse_modifier(const char *tok, lspec *sp, const char *whole) {
    char buf[64], *eq;
    double d;
    long n;
    if (strlen(tok) >= sizeof buf) return fail1("layer spec part too long: '%s'", tok), 0;
    {
        int r = parse_modifier_ext(tok, sp, whole);
        if (r >= 0) return r;
    }
    strcpy(buf, tok);
    eq = strchr(buf, '=');
    if (eq) *eq++ = '\0';
    if (!strcmp(buf, "stride") && eq) {
        if (sp->kind != LS_CONV && sp->kind != LS_POOL) return fail1("stride= only applies to conv/pool: '%s'", whole), 0;
        if (!parse_int(eq, 1, 1000, &n)) return fail1("stride must be a positive integer in '%s'", whole), 0;
        sp->stride = (int)n;
        return 1;
    }
    if (!strcmp(buf, "pad") && eq) {
        if (sp->kind != LS_CONV) return fail1("pad= only applies to conv layers: '%s'", whole), 0;
        if (!strcmp(eq, "same")) sp->pad = NMZ_PAD_SAME;
        else if (parse_int(eq, 0, 1000, &n)) sp->pad = (int)n;
        else return fail1("pad must be a number >= 0 or 'same' in '%s'", whole), 0;
        return 1;
    }
    if (IS_TF(sp->kind)) {
        nmz_act a;
        if (eq && (sp->kind == LS_BLOCK || sp->kind == LS_ATTN) && !strcmp(buf, "heads")) {
            if (!parse_int(eq, 1, 1024, &n)) return fail1("heads needs a positive integer in '%s'", whole), 0;
            sp->heads = (int)n;
            return 1;
        }
        if (eq && (sp->kind == LS_BLOCK || sp->kind == LS_ATTN) && (!strcmp(buf, "head_dim") || !strcmp(buf, "hd"))) {
            if (!parse_int(eq, 1, 100000, &n)) return fail1("head_dim needs a positive integer in '%s'", whole), 0;
            sp->head_dim = (int)n;
            return 1;
        }
        if (eq && sp->kind == LS_BLOCK && !strcmp(buf, "ff")) {
            if (!parse_int(eq, 1, 1000000, &n)) return fail1("ff needs a positive integer in '%s'", whole), 0;
            sp->ff = (int)n;
            return 1;
        }
        if (eq && sp->kind == LS_BLOCK && !strcmp(buf, "dropout")) {
            if (!parse_double(eq, &d) || d < 0 || d >= 1) return fail1("dropout needs a rate in [0, 1) in '%s'", whole), 0;
            sp->rate = (float)d;
            return 1;
        }
        if (!eq && (sp->kind == LS_BLOCK || sp->kind == LS_FFN) && nmz_act_parse(buf, &a) == NMZ_OK &&
            (a == NMZ_ACT_GELU || a == NMZ_ACT_GELU_TANH || a == NMZ_ACT_RELU)) {
            sp->act = a;
            sp->act_set = 1;
            return 1;
        }
        return fail1("'%s': see `help new` (block:heads=H:head_dim=K:ff=F:gelu|gelu_tanh|relu:dropout=R, attn:heads=H, "
                        "ffn:F:gelu|gelu_tanh|relu, pos:learned|sin:CTX, ln)", whole), 0;
    }
    if (sp->kind == LS_DENSE && sp->n == VOCAB_UNITS && !eq && !strcmp(buf, "tied")) {
        sp->tied = 1;
        return 1;
    }
    if (sp->kind == LS_DENSE && sp->tied && !eq && !strcmp(buf, "nobias")) { /* GPT-2's head: z = x*E^T */
        sp->tied = 2;
        return 1;
    }
    if (sp->kind == LS_EMBED || IS_RECURRENT(sp->kind)) {
        nmz_init in;
        if (sp->kind == LS_RNN && !strcmp(buf, "tanh") && !eq) return 1; /* the only RNN activation */
        if (sp->kind == LS_LSTM && eq && (!strcmp(buf, "forget_bias") || !strcmp(buf, "forget-bias"))) {
            if (!parse_double(eq, &d) || d < -100 || d > 100)
                return fail1("forget_bias needs a number (e.g. lstm:64:forget_bias=1), got '%s'", whole), 0;
            sp->forget_bias = (float)d;
            sp->fb_set = 1;
            return 1;
        }
        if (!eq && nmz_init_parse(buf, &in) == NMZ_OK) {
            if (sp->kind == LS_EMBED && in == NMZ_INIT_ORTHOGONAL)
                return fail1("'%s': orthogonal init is for recurrent layers (embed: auto xavier he)", whole), 0;
            sp->init = in;
            sp->init_set = in != NMZ_INIT_AUTO;
            return 1;
        }
        if (sp->kind == LS_EMBED) return fail1("'%s': embed takes only an init (auto xavier he)", whole), 0;
        nmz__fail(NMZ_ERR_ARG, "'%s': %s takes an init (auto orthogonal xavier he)%s", whole,
                  sp->kind == LS_LSTM ? "lstm" : sp->kind == LS_GRU ? "gru" : "rnn",
                  sp->kind == LS_LSTM ? " and forget_bias=F" : sp->kind == LS_RNN ? "; rnn always uses tanh" : "");
        return 0;
    }
    if (sp->kind == LS_DENSE || sp->kind == LS_CONV) {
        nmz_act a;
        nmz_init in;
        if (nmz_act_parse(buf, &a) == NMZ_OK) {
            sp->act = a;
            sp->act_set = 1;
            if (eq) {
                if (a != NMZ_ACT_LEAKY_RELU || !parse_double(eq, &d) || d <= 0 || d >= 1)
                    return fail1("only leaky_relu takes a parameter, in (0,1): '%s'", whole), 0;
                sp->alpha = (float)d;
            }
            return 1;
        }
        if (!eq && nmz_init_parse(buf, &in) == NMZ_OK) {
            sp->init = in;
            sp->init_set = in != NMZ_INIT_AUTO;
            return 1;
        }
        if (sp->kind == LS_CONV && sp->act_set)
            return fail1("unknown init or option in '%s' (inits: auto xavier he; options: stride= pad=)", whole), 0;
        nmz__fail(NMZ_ERR_ARG, "'%s' in '%s' is not an activation, init or option\n"
                               "       (activations: linear sigmoid tanh relu leaky_relu softmax; inits: auto xavier he)",
                  tok, whole);
        return 0;
    }
    return fail1("unexpected '%s' (see `help new`)", whole), 0;
}

static int parse_kernel(const char *s, int *kh, int *kw) {
    long a, b;
    char buf[32], *x;
    if (strlen(s) >= sizeof buf) return 0;
    strcpy(buf, s);
    x = strchr(buf, 'x');
    if (x) *x++ = '\0';
    if (!parse_int(buf, 1, 1000, &a)) return 0;
    b = a;
    if (x && !parse_int(x, 1, 1000, &b)) return 0;
    *kh = (int)a;
    *kw = (int)b;
    return 1;
}

/* embed:D[:init], rnn|lstm|gru:H[:init][:forget_bias=F], vocab[:act][:init] */
static int parse_text_layer(char **tok, int nt, const char *s, lspec *sp, int *first) {
    long n;
    if (!strcmp(tok[0], "embed") || !strcmp(tok[0], "embedding")) {
        if (nt < 2 || !parse_int(tok[1], 1, 100000, &n))
            return fail1("embed needs a vector size: embed:32, got '%s'", s), 0;
        sp->kind = LS_EMBED;
        sp->n = (int)n;
        *first = 2;
        return 1;
    }
    if (!strcmp(tok[0], "rnn") || !strcmp(tok[0], "lstm") || !strcmp(tok[0], "gru")) {
        if (nt < 2 || !parse_int(tok[1], 1, 100000, &n))
            return nmz__fail(NMZ_ERR_ARG, "%s needs a number of hidden units: %s:64, got '%s'", tok[0], tok[0], s), 0;
        sp->kind = !strcmp(tok[0], "rnn") ? LS_RNN : !strcmp(tok[0], "lstm") ? LS_LSTM : LS_GRU;
        sp->n = (int)n;
        *first = 2;
        return 1;
    }
    if (!strcmp(tok[0], "vocab")) {
        sp->kind = LS_DENSE;
        sp->n = VOCAB_UNITS;
        *first = 1;
        return 1;
    }
    if (!strcmp(tok[0], "pos")) {
        if (nt < 3 || !parse_int(tok[2], 1, 100000, &n) ||
            (strcmp(tok[1], "learned") && strcmp(tok[1], "sin") && strcmp(tok[1], "sinusoidal")))
            return fail1("pos needs a kind and a context length: pos:learned:128 or pos:sin:128, got '%s'", s), 0;
        sp->kind = LS_POS;
        sp->posk = strcmp(tok[1], "learned") ? NMZ_POS_SINUSOIDAL : NMZ_POS_LEARNED;
        sp->n = (int)n;
        *first = 3;
        return 1;
    }
    if (!strcmp(tok[0], "block") || !strcmp(tok[0], "attn") || !strcmp(tok[0], "attention")) {
        sp->kind = tok[0][0] == 'b' ? LS_BLOCK : LS_ATTN;
        sp->heads = 4;
        sp->act = NMZ_ACT_GELU;
        *first = 1;
        return 1;
    }
    if (!strcmp(tok[0], "ffn")) {
        sp->kind = LS_FFN;
        sp->act = NMZ_ACT_GELU;
        *first = 1;
        if (nt >= 2 && parse_int(tok[1], 1, 1000000, &n)) {
            sp->ff = (int)n;
            *first = 2;
        }
        return 1;
    }
    if (!strcmp(tok[0], "ln") || !strcmp(tok[0], "layernorm")) {
        sp->kind = LS_LN;
        *first = 1;
        return 1;
    }
    return -1;
}

int nmz__model_parse_layer(const char *s, lspec *sp) {
    char *copy = nmz__strdup(s), *tok[16];
    int nt = 0, i, first = 1, ok = 0;
    long n;
    double d;
    memset(sp, 0, sizeof *sp);
    sp->stride = 0;
    if (!strncmp(s, "res(", 4)) { /* before the split at ':': the parts have their own */
        free(copy);
        return parse_res(s, sp);
    }
    if (!copy) return fail1("out of memory%s", NULL), 0;
    tok[nt++] = copy;
    for (i = 0; copy[i] && nt < 16; i++)
        if (copy[i] == ':') {
            copy[i] = '\0';
            tok[nt++] = copy + i + 1;
        }
    {
        int r = parse_layer_ext(tok, nt, s, sp, &first);
        if (r < 0) r = parse_text_layer(tok, nt, s, sp, &first);
        if (r == 0) goto out;
        if (r == 1) goto modifiers;
    }
    if (parse_int(tok[0], 1, 1000000, &n)) { /* N[:act][:init] */
        sp->kind = LS_DENSE;
        sp->n = (int)n;
    } else if (!strcmp(tok[0], "dense")) {
        if (nt < 2 || !parse_int(tok[1], 1, 1000000, &n)) {
            fail1("dense needs a size: dense:N, got '%s'", s);
            goto out;
        }
        sp->kind = LS_DENSE;
        sp->n = (int)n;
        first = 2;
    } else if (!strcmp(tok[0], "conv")) {
        if (nt < 3 || !parse_int(tok[1], 1, 100000, &n) || !parse_kernel(tok[2], &sp->kh, &sp->kw)) {
            fail1("conv needs filters and a kernel size: conv:FILTERS:K (e.g. conv:8:3 or conv:8:3x5), got '%s'", s);
            goto out;
        }
        sp->kind = LS_CONV;
        sp->n = (int)n;
        sp->stride = 1;
        first = 3;
    } else if (!strcmp(tok[0], "flatten")) { /* (pool, maxpool, avgpool: parse_layer_ext) */
        sp->kind = LS_FLATTEN;
    } else if (!strcmp(tok[0], "dropout")) {
        if (nt < 2 || !parse_double(tok[1], &d) || d < 0 || d >= 1) {
            fail1("dropout needs a rate in [0, 1): dropout:0.25, got '%s'", s);
            goto out;
        }
        sp->kind = LS_DROPOUT;
        sp->rate = (float)d;
        first = 2;
    } else {
        nmz__fail(NMZ_ERR_ARG, "layer spec must be a positive integer size (e.g. 64:relu) or start with dense:, conv:, pool:, "
                               "flatten, dropout:, embed:, rnn:, lstm:, gru:, pos:, block, attn, ffn, ln or vocab — got '%s'"
                               " (also: avgpool:, bn, res(...), proj:, last, tmean)", s);
        goto out;
    }
modifiers:
    for (i = first; i < nt; i++) {
        if (!*tok[i]) continue;
        if (!parse_modifier(tok[i], sp, s)) goto out;
    }
    ok = 1;
out:
    free(copy);
    return ok;
}
