/* spec.c — the layer grammar of `neuromz new`; model.c builds and
 * explains the net from what it parses. Every layer is written number first.
 *
 *   input:   N  |  CxHxW  |  HxW (= 1xHxW)  |  STEPSxFEATURES (a time series)
 *   dense:   N[:ACT][:INIT]            or dense:N[:ACT][:INIT]
 *   conv:    conv:FILTERS:K[:ACT][:INIT][:stride=S][:pad=P|same]   K = 3 or 3x5
 *   pool:    pool:K[:stride=S] (maxpool2d), pool:KxL | maxpool:KxL | avgpool:K[xL] |
 *            pool:K[xL]:avg|max [:stride=S|SxT]
 *   other:   flatten | dropout:RATE | bn | batchnorm[:momentum=M][:eps=E]
 *            res(SPEC,SPEC,...)       y = x + f(x), f = the specs in order
 *   text:    new text LEN embed:D[:pos=learned|sin][:INIT] LAYER... V:out[:untied|:nobias]
 *            (nmz__model_parse_text): LAYER = W[:heads=H][:ff=F][:head_dim=K]
 *            [:gelu|gelu_tanh|relu][:dropout=R] (a block), W:rnn|lstm|gru[:INIT]
 *            [:forget_bias=F], dropout:R
 *   series:  new STEPSxFEATURES [D:proj[:pos=learned|sin|none][:ACT][:INIT]] LAYER...
 *            W:last|W:mean HEAD... (nmz__model_parse_series): LAYER as in text models, and
 *            res(...) of them; HEAD = dense layers, dropout, bn, res(...)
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

/* ------------------------------ layers for time series and convolutions:
 * pool with any window, stride and kind; batchnorm;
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
    return fail1("'%s': last and mean take no options", whole), 0;
}

static void free_parts(lspec *parts, int n) {
    int i;
    for (i = 0; i < n; i++) nmz__model_free_spec_parts(&parts[i]);
    free(parts);
}

/* res(SPEC,SPEC,...): the parts split at the commas outside parentheses */
typedef int (*part_parser)(const char *s, lspec *sp);

static int parse_res(const char *s, lspec *sp, part_parser parse_part) {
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
            if (!parse_part(part, &parts[n])) {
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
        if (eq && sp->kind == LS_BLOCK && !strcmp(buf, "heads")) {
            if (!parse_int(eq, 1, 1024, &n)) return fail1("heads needs a positive integer in '%s'", whole), 0;
            sp->heads = (int)n;
            return 1;
        }
        if (eq && sp->kind == LS_BLOCK && (!strcmp(buf, "head_dim") || !strcmp(buf, "hd"))) {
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
        if (!eq && sp->kind == LS_BLOCK && nmz_act_parse(buf, &a) == NMZ_OK &&
            (a == NMZ_ACT_GELU || a == NMZ_ACT_GELU_TANH || a == NMZ_ACT_RELU)) {
            sp->act = a;
            sp->act_set = 1;
            return 1;
        }
        return fail1("'%s': a Transformer block takes heads=H, ff=F, head_dim=K, dropout=R and gelu|gelu_tanh|relu "
                     "(e.g. 32:heads=4:ff=128)", whole), 0;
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

/* the layers of numeric sequences: rnn|lstm|gru:H[:init][:forget_bias=F], pos:KIND:CTX, block,
 * attn, ffn[:F], ln (text models have their own grammar: nmz__model_parse_text) */
int nmz__model_parse_layer(const char *s, lspec *sp) {
    char *copy = nmz__strdup(s), *tok[16];
    int nt = 0, i, first = 1, ok = 0;
    long n;
    double d;
    memset(sp, 0, sizeof *sp);
    sp->stride = 0;
    if (!strncmp(s, "res(", 4)) { /* before the split at ':': the parts have their own */
        free(copy);
        return parse_res(s, sp, nmz__model_parse_layer);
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
                               "maxpool:, avgpool:, flatten, dropout:, bn or res( — got '%s'", s);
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

/* ------------------------------------------------------------ text models */

/* the old text grammar's words, refused with the new spelling */
static int old_text_word(const char *t) {
    static const char *const w[] = {"pos", "block", "attn", "attention", "ffn", "ln", "layernorm", "vocab",
                                    "rnn", "lstm", "gru", "embed", "embedding", "dense", "proj", "last", "tmean"};
    size_t i, n = strcspn(t, ":");
    for (i = 0; i < sizeof w / sizeof w[0]; i++)
        if (strlen(w[i]) == n && !strncmp(t, w[i], n)) return 1;
    return 0;
}

/* the old text grammar (embed:64 pos:learned:1024 block:heads=4 ln vocab:tied): refused with
 * the whole command written in the current form. Returns 1 (the error set) when args are the old form, else 0. */
static int old_text_form(char *const *args, int na) {
    char out[1200], part[200];
    int i, old = 0, width = 0, embed_w = 0, len = 0, sin = 0, n = 0;
    size_t w = 0;
    const char *embed_opts = "";
    for (i = 0; i < na; i++) /* an embed out of place alone is a missing length, said as such */
        if (old_text_word(args[i]) && strncmp(args[i], "embed", 5)) old = 1;
    if (!old) return 0;
    for (i = 0; i < na; i++) { /* the context and the position kind */
        long c;
        char kind[16];
        if (!strncmp(args[i], "pos:", 4) && sscanf(args[i], "pos:%15[a-z]:%ld", kind, &c) == 2) {
            len = (int)c;
            sin = strcmp(kind, "learned") != 0;
        }
    }
    if (!len && na > 0) {
        long l0;
        if (parse_int(args[0], 1, 1000000, &l0)) len = (int)l0; /* written first already */
    }
    w += (size_t)snprintf(out + w, sizeof out - w, "new text %d", len ? len : 64);
    for (i = 0; i < na && w < sizeof out - 200; i++) {
        const char *a = args[i], *colon = strchr(a, ':');
        long v;
        part[0] = '\0';
        if (!strncmp(a, "embed:", 6) || !strncmp(a, "embedding:", 10)) {
            embed_w = width = atoi(colon + 1);
            embed_opts = strchr(colon + 1, ':') ? strchr(colon + 1, ':') : "";
            snprintf(part, sizeof part, "embed:%d%s%s", embed_w, sin ? ":pos=sin" : "", embed_opts);
        } else if (!strncmp(a, "rnn:", 4) || !strncmp(a, "lstm:", 5) || !strncmp(a, "gru:", 4)) {
            int k = (int)(colon - a);
            v = atol(colon + 1);
            width = (int)v;
            snprintf(part, sizeof part, "%ld:%.*s%s", v, k, a, strchr(colon + 1, ':') ? strchr(colon + 1, ':') : "");
        } else if (!strncmp(a, "block", 5) || !strncmp(a, "attn", 4)) {
            const char *opts = colon ? colon : "";
            snprintf(part, sizeof part, "%d%s%s", width, strstr(opts, "heads=") ? "" : ":heads=4", opts);
        } else if (!strncmp(a, "vocab", 5)) {
            int tied = strstr(a, "tied") != NULL;
            snprintf(part, sizeof part, "SIZE:out%s", strstr(a, "nobias") ? ":nobias" : tied || width != embed_w ? "" : ":untied");
        } else if (!strncmp(a, "dropout:", 8)) {
            snprintf(part, sizeof part, "%s", a);
        } else if (parse_int(a, 1, 1000000, &v) && i == 0) {
            continue; /* a length already written */
        } else if (strncmp(a, "pos:", 4) && strcmp(a, "ln") && strcmp(a, "layernorm") && strncmp(a, "ffn", 3)) {
            snprintf(part, sizeof part, "%s", a); /* already the new form (64, 64:heads=2, 96:out) */
        } /* pos, ln, ffn: inside embed, the output and the block now */
        if (part[0]) w += (size_t)snprintf(out + w, sizeof out - w, " %s", part), n++;
    }
    nmz__fail(NMZ_ERR_ARG,
              "this is the old text syntax; a text model is now written with every layer as a number:\n"
              "       %s\n"
              "       (SIZE: the vocabulary's size, 96 for --vocab ascii, the default; --data FILE is now --vocab FILE;"
              " see `help new`)",
              out);
    (void)n;
    return 1;
}

/* split "a:b:c" (at most 16 parts) into tok; the copy is returned (free it) */
static char *split_colons(const char *s, char **tok, int *nt) {
    char *copy = nmz__strdup(s);
    int i;
    *nt = 0;
    if (!copy) return NULL;
    tok[(*nt)++] = copy;
    for (i = 0; copy[i] && *nt < 16; i++)
        if (copy[i] == ':') {
            copy[i] = '\0';
            tok[(*nt)++] = copy + i + 1;
        }
    return copy;
}

/* W:rnn|lstm|gru[:INIT][:forget_bias=F] (tok split at ':', n = W): 1 parsed, 0 error, -1 not a recurrent layer */
static int parse_recurrent(char **tok, int nt, long n, const char *a, lspec *sp) {
    int k;
    if (nt < 2 || (strcmp(tok[1], "rnn") && strcmp(tok[1], "lstm") && strcmp(tok[1], "gru"))) return -1;
    sp->kind = !strcmp(tok[1], "rnn") ? LS_RNN : !strcmp(tok[1], "lstm") ? LS_LSTM : LS_GRU;
    sp->n = (int)n;
    for (k = 2; k < nt; k++)
        if (*tok[k] && !parse_modifier(tok[k], sp, a)) return 0;
    return 1;
}

/* a pre-LN Transformer block W[:heads=H][:ff=F][:head_dim=K][:dropout=R][:gelu|gelu_tanh|relu], one head by
 * default; it keeps the width it receives (cur, from `from`). 1 parsed, 0 error */
static int parse_block(char **tok, int nt, long n, const char *a, int cur, const char *from, lspec *sp) {
    int k;
    sp->kind = LS_BLOCK;
    sp->n = (int)n;
    sp->heads = 1;
    sp->act = NMZ_ACT_GELU;
    for (k = 1; k < nt; k++) {
        const char *o = tok[k];
        if (!*o) continue;
        if (strncmp(o, "heads=", 6) && strncmp(o, "ff=", 3) && strncmp(o, "head_dim=", 9) && strncmp(o, "dropout=", 8) &&
            strcmp(o, "gelu") && strcmp(o, "gelu_tanh") && strcmp(o, "relu")) {
            nmz__fail(NMZ_ERR_ARG, "'%s' in '%s' is not an option of a Transformer block (heads=H, ff=F, head_dim=K, "
                                   "dropout=R, gelu|gelu_tanh|relu); a recurrent layer is WIDTH:rnn, WIDTH:lstm "
                                   "or WIDTH:gru",
                      o, a);
            return 0;
        }
        if (!parse_modifier(o, sp, a)) return 0;
    }
    if (sp->n != cur) {
        nmz__fail(NMZ_ERR_ARG, "block %d: a Transformer block keeps the width it receives (%d, from %s); write %d, or "
                               "change %s",
                  sp->n, cur, from, cur, from);
        return 0;
    }
    if (!sp->head_dim && sp->n % sp->heads) {
        nmz__fail(NMZ_ERR_ARG, "'%s': %d heads do not split the width %d evenly (heads must divide it)", a, sp->heads,
                  sp->n);
        return 0;
    }
    return 1;
}

int nmz__model_parse_text(char *const *args, const char *const *whys, int na, int from_preset, lspec *specs, int *n_specs,
                          text_layout *tl) {
    char *tok[16], *copy = NULL;
    int nt, k, i, cur, ns = 0, ok = 0, n_layers = 0, have_out = 0, nobias = 0;
    long n;
    lspec embed, out;
    lspec *layers = NULL;
    memset(tl, 0, sizeof *tl);
    memset(&embed, 0, sizeof embed);
    memset(&out, 0, sizeof out);
    if (!from_preset && old_text_form(args, na)) return 0;
    if (na < 1 || !parse_int(args[0], 1, 1000000, &n)) {
        return fail1("a text model needs its maximum text length first, e.g. new text 320 embed:64 64 64 96:out%s", ""), 0;
    }
    tl->length = (int)n;
    if (na < 2 || (strncmp(args[1], "embed:", 6) && strncmp(args[1], "embedding:", 10)))
        return fail1("a text model needs embed:N after its length, e.g. new text 320 embed:64 64 64 96:out%s", ""), 0;
    if (!(copy = split_colons(args[1], tok, &nt))) return fail1("out of memory%s", NULL), 0;
    if (nt < 2 || !parse_int(tok[1], 1, 100000, &n)) {
        fail1("embed needs the model's width: embed:64, got '%s'", args[1]);
        goto out;
    }
    embed.kind = LS_EMBED;
    embed.n = (int)n;
    embed.why = whys ? whys[1] : NULL;
    tl->pos_kind = NMZ_POS_LEARNED;
    for (k = 2; k < nt; k++) {
        if (!strncmp(tok[k], "pos=", 4)) {
            if (!strcmp(tok[k] + 4, "learned")) tl->pos_kind = NMZ_POS_LEARNED;
            else if (!strcmp(tok[k] + 4, "sin") || !strcmp(tok[k] + 4, "sinusoidal")) tl->pos_kind = NMZ_POS_SINUSOIDAL;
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
        if (!strncmp(a, "dropout:", 8)) {
            if (!nmz__model_parse_layer(a, sp)) goto out;
            sp->why = whys ? whys[i] : NULL;
            n_layers++;
            continue;
        }
        if (!(copy = split_colons(a, tok, &nt))) {
            fail1("out of memory%s", NULL);
            goto out;
        }
        if ((from_preset && !strcmp(tok[0], "out")) || (nt >= 2 && !strcmp(tok[1], "out") && parse_int(tok[0], 1, 100000000, &n))) {
            int first = !strcmp(tok[0], "out") ? 1 : 2;
            tl->out_n = first == 1 ? 0 : (int)n;
            out.kind = LS_DENSE;
            out.n = VOCAB_UNITS;
            out.tied = 1;
            out.why = whys ? whys[i] : NULL;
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
        } else if (!parse_int(tok[0], 1, 100000, &n)) {
            fail1("'%s' is not a layer of a text model: WIDTH (a Transformer block), WIDTH:rnn|lstm|gru, dropout:R, "
                      "N:out (see `help new`)",
                      a);
            goto out;
        } else {
            int r = parse_recurrent(tok, nt, n, a, sp);
            if (r == 0) goto out;
            if (r < 0 && !parse_block(tok, nt, n, a, cur, cur == embed.n && !tl->recurrent ? "embed" : "the layer before it",
                                      sp))
                goto out;
            sp->why = whys ? whys[i] : NULL;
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
    if (!have_out) {
        fail1("a text model ends with its output layer, N:out: one score per character of the vocabulary (96:out for "
              "--vocab ascii), e.g. new text 320 embed:64 64 64 96:out%s",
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
        p->why = whys ? whys[0] : NULL;
    }
    for (k = 0; k < n_layers; k++) specs[ns++] = layers[k];
    memset(&specs[ns], 0, sizeof specs[ns]);
    specs[ns].kind = LS_LN;
    tl->ln_index = ns++;
    specs[ns] = out;
    tl->out_index = ns++;
    *n_specs = ns;
    ok = 1;
out:
    free(copy);
    free(layers);
    return ok;
}

/* ------------------------------------------------------- time series */

/* the words of the old time-series grammar (proj:32 pos:learned:64 block last), refused with the new form */
static int old_series_word(const char *t) {
    static const char *const w[] = {"rnn", "lstm", "gru", "pos", "block", "attn", "attention", "ffn",
                                    "ln", "layernorm", "proj", "last", "tmean"};
    size_t i, n = strcspn(t, ":");
    for (i = 0; i < sizeof w / sizeof w[0]; i++)
        if (strlen(w[i]) == n && !strncmp(t, w[i], n)) return 1;
    return 0;
}

/* an argument holds an old word, at its start or as a part of res(...) */
static int has_old_series_word(const char *a) {
    const char *p = a;
    if (old_series_word(a)) return 1;
    if (strncmp(a, "res(", 4)) return 0;
    for (p = a + 4; *p; p++)
        if ((p[-1] == '(' || p[-1] == ',') && old_series_word(p)) return 1;
    return 0;
}

/* one old argument in the new form (W: the width that reaches it); "" when it is now part of another layer */
static void old_series_arg(const char *a, int *width, const char *pos_opt, int has_block, char *out, size_t n) {
    const char *colon = strchr(a, ':'), *rest = colon ? strchr(colon + 1, ':') : NULL;
    out[0] = '\0';
    if (!strncmp(a, "proj:", 5)) {
        *width = atoi(colon + 1);
        snprintf(out, n, "%d:proj%s%s", *width, has_block ? pos_opt : "", rest ? rest : "");
    } else if (!strncmp(a, "rnn:", 4) || !strncmp(a, "lstm:", 5) || !strncmp(a, "gru:", 4)) {
        *width = atoi(colon + 1);
        snprintf(out, n, "%d:%.*s%s", *width, (int)(colon - a), a, rest ? rest : "");
    } else if (!strncmp(a, "block", 5) || !strncmp(a, "attn", 4)) {
        const char *opts = colon ? colon : "";
        snprintf(out, n, "%d%s%s", *width, strstr(opts, "heads=") ? "" : ":heads=4", opts);
    } else if (!strcmp(a, "last") || !strcmp(a, "tmean")) {
        snprintf(out, n, "%d:%s", *width, a[0] == 'l' ? "last" : "mean");
    } else if (!strncmp(a, "res(", 4)) { /* the parts, one by one */
        char part[200], conv[200];
        size_t w = (size_t)snprintf(out, n, "res(");
        const char *p = a + 4;
        while (*p && *p != ')' && w < n) {
            size_t m = strcspn(p, ",)");
            snprintf(part, sizeof part, "%.*s", (int)m, p);
            old_series_arg(part, width, pos_opt, has_block, conv, sizeof conv);
            if (conv[0]) w += (size_t)snprintf(out + w, n - w, "%s%s", out[w - 1] == '(' ? "" : ",", conv);
            p += m + (p[m] == ',');
        }
        if (w < n) snprintf(out + w, n - w, ")");
    } else if (strncmp(a, "pos:", 4) && strcmp(a, "ln") && strcmp(a, "layernorm") && strncmp(a, "ffn", 3)) {
        snprintf(out, n, "%s", a); /* dense layers, dropout: as they were */
    } /* pos, ln, ffn: in proj and in the blocks now */
}

int nmz__model_old_series(const char *input, char *const *args, int na) {
    char out[1200], part[300], pos_opt[32] = "";
    int i, old = 0, has_block = 0, has_proj = 0, width = 0, steps = 0, feats = 0;
    size_t w = 0;
    for (i = 0; i < na; i++) {
        old |= has_old_series_word(args[i]);
        has_block |= !strncmp(args[i], "block", 5) || !strncmp(args[i], "attn", 4) || strstr(args[i], "(block") ||
                     strstr(args[i], ",block");
        has_proj |= !strncmp(args[i], "proj:", 5);
        if (!strncmp(args[i], "pos:sin", 7)) snprintf(pos_opt, sizeof pos_opt, ":pos=sin");
    }
    if (!old) return 0;
    if (!input || sscanf(input, "%dx%d", &steps, &feats) != 2 || strchr(strchr(input, 'x') + 1, 'x')) {
        for (i = 0; i < na; i++)
            if (has_old_series_word(args[i])) {
                nmz__fail(NMZ_ERR_ARG, "'%s' is the old form of a sequence layer: a time-series model takes "
                                       "STEPSxFEATURES and writes every layer as a number, e.g. new 64x4 32:lstm 32:last "
                                       "1 (see `help new`)",
                          args[i]);
                break;
            }
        return 1;
    }
    width = feats;
    w += (size_t)snprintf(out + w, sizeof out - w, "new %s", input);
    if (has_block && !has_proj) /* blocks need a projection first now */
        w += (size_t)snprintf(out + w, sizeof out - w, " %d:proj%s", feats, pos_opt);
    for (i = 0; i < na && w < sizeof out - 300; i++) {
        old_series_arg(args[i], &width, pos_opt, has_block, part, sizeof part);
        if (part[0]) w += (size_t)snprintf(out + w, sizeof out - w, " %s", part);
    }
    nmz__fail(NMZ_ERR_ARG,
              "this is the old time-series syntax; a time-series model is now written with every layer as a number:\n"
              "       %s\n"
              "       (see `help new`)",
              out);
    return 1;
}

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

/* a part of res(...) in a series model: W (a block), W:rnn|lstm|gru, dropout:R; widths are checked by the caller */
static int parse_series_part(const char *s, lspec *sp) {
    char *tok[16], *copy;
    int nt, ok = 0;
    long n;
    memset(sp, 0, sizeof *sp);
    if (!strncmp(s, "dropout:", 8)) return nmz__model_parse_layer(s, sp);
    if (!(copy = split_colons(s, tok, &nt))) return fail1("out of memory%s", NULL), 0;
    if (!parse_int(tok[0], 1, 100000, &n)) {
        nmz__fail(NMZ_ERR_ARG, "'%s' is not a part of a time-series model's res(...): W (a Transformer block), "
                               "W:rnn|lstm|gru or dropout:R",
                  s);
    } else {
        int r = parse_recurrent(tok, nt, n, s, sp);
        ok = r > 0 || (r < 0 && parse_block(tok, nt, n, s, (int)n, "res", sp));
    }
    free(copy);
    return ok;
}

int nmz__model_parse_series(char *const *args, int na, int steps, int features, lspec *specs, int *n_specs) {
    char *tok[16], *copy = NULL;
    int i, k, nt, ns = 0, ok = 0, cur = features, pooled = 0, blocks = 0, n_layers = 0, pos_set = 0;
    int pos_kind = -1; /* -1 none, else nmz_posenc */
    long n;
    lspec proj, *layers = calloc((size_t)na + 1, sizeof *layers);
    const char *from = "the input's features", *proj_arg = NULL;
    memset(&proj, 0, sizeof proj);
    if (!layers) return fail1("out of memory%s", NULL), 0;
    for (i = 0; i < na && !series_word(args[i], "last") && !series_word(args[i], "mean"); i++) {
    }
    if (i == na) {
        fail1("a time-series model turns its steps into one vector before the dense head: N:last (the last step) or "
              "N:mean (the mean over the steps), e.g. new 64x4 32:lstm 32:last 1%s",
              "");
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
            if (sp->kind != LS_DENSE && sp->kind != LS_DROPOUT && sp->kind != LS_BN && sp->kind != LS_RES) {
                n_layers++; /* freed below */
                fail1("'%s' after the pooling: the head of a time-series model is dense layers (e.g. 16:relu "
                      "1:linear), with dropout:R, bn or res(...) between them",
                      a);
                goto out;
            }
            n_layers++;
            continue;
        }
        if (!strncmp(a, "dropout:", 8)) {
            if (!nmz__model_parse_layer(a, sp)) goto out;
            n_layers++;
            continue;
        }
        if (!strncmp(a, "res(", 4)) {
            int w = cur;
            if (!parse_res(a, sp, parse_series_part)) goto out;
            for (k = 0; k < sp->n_sub; k++) { /* blocks keep the width f has there */
                if (sp->sub[k].kind == LS_BLOCK && sp->sub[k].n != w) {
                    nmz__fail(NMZ_ERR_ARG, "%s: the block %d receives the width %d; write %d", a, sp->sub[k].n, w, w);
                    n_layers++;
                    goto out;
                }
                if (IS_RECURRENT(sp->sub[k].kind)) w = sp->sub[k].n;
                blocks += sp->sub[k].kind == LS_BLOCK;
            }
            n_layers++;
            continue;
        }
        if (!(copy = split_colons(a, tok, &nt))) {
            fail1("out of memory%s", NULL);
            goto out;
        }
        if (!parse_int(tok[0], 1, 100000, &n)) {
            fail1("'%s' is not a layer of a time-series model: N:proj, N (a Transformer block), N:lstm|gru|rnn, "
                  "dropout:R, res(...), then N:last or N:mean and the dense head (see `help new`)",
                  a);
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
            proj.n = (int)n;
            proj_arg = a;
            for (k = 2; k < nt; k++) {
                if (!strncmp(tok[k], "pos=", 4)) {
                    const char *v = tok[k] + 4;
                    if (!strcmp(v, "learned")) pos_kind = NMZ_POS_LEARNED;
                    else if (!strcmp(v, "sin") || !strcmp(v, "sinusoidal")) pos_kind = NMZ_POS_SINUSOIDAL;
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
            cur = proj.n;
            from = "proj";
        } else if (nt >= 2 && (!strcmp(tok[1], "last") || !strcmp(tok[1], "mean"))) {
            sp->kind = tok[1][0] == 'l' ? LS_LAST : LS_TMEAN;
            for (k = 2; k < nt; k++)
                if (*tok[k]) {
                    fail1("'%s': last and mean take no options", a);
                    goto out;
                }
            if (n != cur) {
                nmz__fail(NMZ_ERR_ARG, "%ld:%s: the pooling keeps the width it receives (%d, from %s); write %d:%s", n,
                          tok[1], cur, from, cur, tok[1]);
                goto out;
            }
            sp->n = (int)n;
            pooled = 1;
            n_layers++;
        } else {
            int r = parse_recurrent(tok, nt, n, a, sp);
            if (r == 0) goto out;
            if (r < 0) {
                if (proj.kind != LS_PROJ) {
                    fail1("'%s': Transformer blocks need N:proj first, the model's width and its positions (e.g. new "
                          "64x4 32:proj 32 32:last 1); recurrent layers read the features directly",
                          a);
                    goto out;
                }
                if (!parse_block(tok, nt, n, a, cur, from, sp)) goto out;
                blocks++;
            } else {
                cur = sp->n;
                from = "the layer before it";
            }
            n_layers++;
        }
        free(copy);
        copy = NULL;
    }
    if (!pos_set && blocks) pos_kind = NMZ_POS_LEARNED;
    if (pos_kind >= 0 && !blocks) {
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
