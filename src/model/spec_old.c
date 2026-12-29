/* spec_old.c — the older ways of writing layers (conv:8:3, pool:2, dropout:0.1, bn, res(A,B), W:res(A,B), flatten, dense:N,
 * embed:64, proj:32, lstm:64, block, last, vocab, ...). They are refused with the whole command written in the
 * current form, every layer NUMBER:type:option=value. Nothing here builds a layer: the parsers in spec.c know only
 * the current form. */
#include "model_internal.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char *const k_old_words[] = {"dense", "conv",  "pool",     "maxpool", "avgpool",   "flatten", "dropout",
                                          "bn",    "batchnorm", "res",  "embed",   "embedding", "pos",     "block",
                                          "attn",  "attention", "ffn",  "ln",      "layernorm", "vocab",   "rnn",
                                          "lstm",  "gru",   "proj",     "last",    "tmean"};

/* the length of the word an argument starts with (up to ':' or '(') when it is one of the older layer words, else 0 */
static size_t old_word(const char *a) {
    size_t i, n = strcspn(a, ":(,)");
    for (i = 0; i < sizeof k_old_words / sizeof k_old_words[0]; i++)
        if (strlen(k_old_words[i]) == n && !strncmp(a, k_old_words[i], n)) return n;
    return 0;
}

static int word_is(const char *a, const char *w) {
    size_t n = strlen(w);
    return !strncmp(a, w, n) && (a[n] == '\0' || a[n] == ':' || a[n] == '(');
}

/* res(A,B) or W:res(A,B): its parts separated by commas (res( A B ) separates them by spaces) */
static int old_res(const char *a) {
    size_t nd = strspn(a, "0123456789");
    int depth = 0;
    if (nd && !strncmp(a + nd, ":res(", 5)) return 1;
    if (strncmp(a, "res(", 4)) return 0;
    for (a += 3; *a; a++) {
        depth += (*a == '(') - (*a == ')');
        if (*a == ',' && depth == 1) return 1;
    }
    return 0;
}

/* an argument in an older form: by its first word, or a part of its res(...) */
static int is_old(const char *a) {
    const char *p = strchr(a, '(');
    if (old_res(a) || (old_word(a) && strncmp(a, "res(", 4))) return 1;
    if (!p) return 0;
    for (p++; *p; p++)
        if ((p[-1] == '(' || p[-1] == ',') && old_word(p)) return 1;
    return 0;
}

/* what follows the k-th ':' of a (its options), or "" */
static const char *after_fields(const char *a, int k) {
    while (k-- > 0) {
        a = strchr(a, ':');
        if (!a) return "";
        a++;
    }
    return a[-1] == ':' ? a - 1 : "";
}

/* the field after the first ':' up to the next one, as a number; `none` when it is not written (`gru` for the
 * width that reaches it) */
static int64_t field_int(const char *a, int64_t none) {
    const char *c = strchr(a, ':');
    return c && strtoll(c + 1, NULL, 10) > 0 ? (int64_t)strtoll(c + 1, NULL, 10) : none;
}

typedef struct tr_state {
    int64_t w;           /* the width that reaches the argument */
    int64_t embed_w;     /* a text model's embedding width */
    int blocks;          /* the model has Transformer blocks (a series proj gets the positions) */
    const char *pos_opt; /* ":pos=sin" when the older form asked for fixed positions, else "" */
} tr_state;

static void new_form(const char *a, tr_state *t, nmz__sb *out);

/* res(PART,...) or N:res(PART,...): res( PART ... ), the parts one by one from the width that reaches res (added to
 * out, whole; its oom set when there is no memory) */
static void res_new_form(const char *a, tr_state *t, nmz__sb *out) {
    int64_t keep = t->w;
    const char *p = strchr(a, '(') + 1;
    nmz__sb_add(out, "res(");
    while (*p) {
        int depth = 0;
        size_t m = 0;
        char *part;
        while (p[m] && !(depth == 0 && (p[m] == ',' || p[m] == ')'))) { /* a part, with its own parentheses */
            if (p[m] == '(') depth++;
            if (p[m] == ')') depth--;
            m++;
        }
        if (!(part = malloc(m + 1))) {
            out->oom = 1;
            break;
        }
        memcpy(part, p, m);
        part[m] = '\0';
        {
            nmz__sb conv = {NULL, 0, 0, 0};
            new_form(part, t, &conv);
            if (conv.oom) out->oom = 1;
            else if (conv.len) nmz__sb_add(out, " %s", conv.s);
            nmz__sb_free(&conv);
        }
        free(part);
        if (p[m] != ',') break;
        p += m + 1;
    }
    nmz__sb_add(out, " )");
    t->w = keep; /* y = x + f(x) keeps the width */
}

/* one argument in the current form, added to out (nothing when it is now part of another layer or automatic) */
static void new_form(const char *a, tr_state *t, nmz__sb *out) {
    if (strspn(a, "0123456789") && (a[strspn(a, "0123456789")] == ':' || !a[strspn(a, "0123456789")])) {
        const char *type = a + strspn(a, "0123456789");
        if (!strncmp(type, ":res(", 5)) {
            t->w = (int64_t)strtoll(a, NULL, 10);
            res_new_form(a, t, out);
            return;
        }
        if (strncmp(type, ":out", 4)) t->w = (int64_t)strtoll(a, NULL, 10); /* every other layer sets the width or keeps it */
        nmz__sb_add(out, "%s", a);
        return;
    }
    if (word_is(a, "dense")) {
        t->w = field_int(a, t->w);
        nmz__sb_add(out, "%" PRId64 "%s", t->w, after_fields(a, 2));
    } else if (word_is(a, "conv")) {
        const char *k = strchr(a, ':') ? strchr(strchr(a, ':') + 1, ':') : NULL;
        int kl = k ? (int)strcspn(k + 1, ":") : 1;
        const char *st = strstr(after_fields(a, 3), "stride="), *opts = after_fields(a, 3);
        t->w = field_int(a, t->w);
        /* no padding then: written, where a conv now pads by default (stride 1, an odd K x K) */
        nmz__sb_add(out, "%" PRId64 ":conv:k=%.*s%s%s", t->w, kl, k ? k + 1 : "K",
                 k && !strstr(opts, "pad=") && (!st || atoi(st + 7) == 1) && !memchr(k + 1, 'x', (size_t)kl) &&
                         atoi(k + 1) % 2
                     ? ":pad=0"
                     : "",
                 opts);
    } else if (word_is(a, "pool") || word_is(a, "maxpool") || word_is(a, "avgpool")) {
        const char *k = strchr(a, ':');
        nmz__sb_add(out, "%" PRId64 ":pool:k=%.*s%s%s", t->w, k ? (int)strcspn(k + 1, ":") : 1, k ? k + 1 : "K",
                 a[0] == 'a' ? ":avg" : "", after_fields(a, 2));
    } else if (word_is(a, "flatten")) {
        /* inserted automatically before a dense layer */
    } else if (word_is(a, "dropout")) {
        const char *r = strchr(a, ':') ? strchr(a, ':') + 1 : "R";
        nmz__sb_add(out, "%" PRId64 ":dropout:rate=%.*s", t->w, (int)strcspn(r, ":"), r);
    } else if (word_is(a, "bn") || word_is(a, "batchnorm")) {
        const char *o = after_fields(a, 1), *e = strstr(o, "epsilon=");
        if (e)
            nmz__sb_add(out, "%" PRId64 ":bn%.*seps=%s", t->w, (int)(e - o), o, e + 8);
        else
            nmz__sb_add(out, "%" PRId64 ":bn%s", t->w, o);
    } else if (word_is(a, "res")) {
        res_new_form(a, t, out);
    } else if (word_is(a, "embed") || word_is(a, "embedding")) {
        t->w = t->embed_w = field_int(a, t->w);
        nmz__sb_add(out, "%" PRId64 ":embed%s%s", t->w, t->pos_opt, after_fields(a, 2));
    } else if (word_is(a, "rnn") || word_is(a, "lstm") || word_is(a, "gru")) {
        t->w = field_int(a, t->w);
        nmz__sb_add(out, "%" PRId64 ":%.*s%s", t->w, (int)strcspn(a, ":"), a, after_fields(a, 2));
    } else if (word_is(a, "block") || word_is(a, "attn") || word_is(a, "attention")) {
        const char *o = after_fields(a, 1);
        nmz__sb_add(out, "%" PRId64 "%s%s", t->w, strstr(o, "heads=") ? "" : ":heads=4", o);
    } else if (word_is(a, "proj")) {
        t->w = field_int(a, t->w);
        nmz__sb_add(out, "%" PRId64 ":proj%s%s", t->w, t->blocks ? t->pos_opt : "", after_fields(a, 2));
    } else if (word_is(a, "last") || word_is(a, "tmean")) {
        nmz__sb_add(out, "%" PRId64 ":%s", t->w, a[0] == 'l' ? "last" : "mean");
    } else if (word_is(a, "vocab")) {
        nmz__sb_add(out, "SIZE:out%s", strstr(a, "nobias")                         ? ":nobias"
                                        : strstr(a, "tied") || t->w != t->embed_w ? ""
                                                                                   : ":untied");
    } else if (!word_is(a, "pos") && !word_is(a, "ln") && !word_is(a, "layernorm") && strncmp(a, "ffn", 3)) {
        nmz__sb_add(out, "%s", a); /* not a layer word: as written (its own error comes later) */
    } /* pos, ln, ffn: inside embed or proj, the blocks and the output now */
}

/* a word of an older sequence layer at a */
static int seq_word(const char *a) {
    static const char *const w[] = {"proj", "rnn", "lstm", "gru", "last", "tmean", "block", "attn", "attention", "pos"};
    size_t i;
    for (i = 0; i < sizeof w / sizeof w[0]; i++)
        if (word_is(a, w[i])) return 1;
    return 0;
}

/* an argument names an older sequence layer, itself or in its res(...) */
static int seq_arg(const char *a) {
    const char *p = strchr(a, '(');
    if (seq_word(a)) return 1;
    if (!p) return 0;
    for (p++; *p; p++)
        if ((p[-1] == '(' || p[-1] == ',') && seq_word(p)) return 1;
    return 0;
}

int nmz__model_old_form(const char *input, char *const *args, int na) {
    nmz__sb out = {NULL, 0, 0, 0}; /* the command in the current form, whole */
    int i, old = 0, text = input && !strcmp(input, "text"), series = 0, has_proj = 0, first = 0;
    int64_t steps = 0, feats = 0;
    tr_state t;
    memset(&t, 0, sizeof t);
    t.pos_opt = "";
    for (i = 0; i < na; i++) {
        old |= is_old(args[i]);
        series |= seq_arg(args[i]) || nmz__model_is_series(args + i, 1);
        t.blocks |= word_is(args[i], "block") || word_is(args[i], "attn") || word_is(args[i], "attention") ||
                    strstr(args[i], "(block") || strstr(args[i], ",block");
        has_proj |= word_is(args[i], "proj");
        if (!strncmp(args[i], "pos:sin", 7)) t.pos_opt = ":pos=sin";
    }
    if (!old) return 0;
    if (text) {
        int64_t len = 0;
        for (i = 0; i < na; i++) { /* the context from pos:KIND:LEN, or the length written first */
            const char *c = !strncmp(args[i], "pos:", 4) ? strchr(args[i] + 4, ':') : NULL;
            if (c) len = (int64_t)strtoll(c + 1, NULL, 10);
        }
        if (na > 0 && strspn(args[0], "0123456789") == strlen(args[0]) && *args[0]) {
            if (!len) len = (int64_t)strtoll(args[0], NULL, 10);
            first = 1; /* already written */
        }
        nmz__sb_add(&out, "new text %" PRId64, len ? len : 64);
    } else if (series) {
        if (!input || sscanf(input, "%" SCNd64 "x%" SCNd64, &steps, &feats) != 2 || strchr(strchr(input, 'x') + 1, 'x')) {
            for (i = 0; i < na && !is_old(args[i]); i++) {
            }
            nmz__fail(NMZ_ERR_ARG, "'%s' is an older form of a sequence layer: a time-series model takes "
                                   "STEPSxFEATURES and writes every layer as a number, e.g. new 64x4 32:lstm 32:last "
                                   "1 (see `help new series`)",
                      i < na ? args[i] : args[0]);
            return 1;
        }
        t.w = feats;
        nmz__sb_add(&out, "new %s", input);
        if (t.blocks && !has_proj) /* blocks need a projection first */
            nmz__sb_add(&out, " %" PRId64 ":proj%s", feats, t.pos_opt);
    } else {
        int rank = 0;
        int64_t shape[NMZ_MAX_RANK];
        if (input && nmz__model_parse_input(input, &rank, shape)) t.w = shape[0]; /* N, or the channels */
        nmz__sb_add(&out, "new %s", input ? input : "INPUT");
    }
    for (i = first; i < na; i++) {
        nmz__sb part = {NULL, 0, 0, 0};
        new_form(args[i], &t, &part);
        if (part.oom) out.oom = 1;
        else if (part.len) nmz__sb_add(&out, " %s", part.s);
        nmz__sb_free(&part);
    }
    if (out.oom) { /* (the command is not kept: what to do is still said) */
        nmz__sb_free(&out);
        nmz__fail(NMZ_ERR_ARG, "this is an older way of writing layers; every layer is now NUMBER:type:option=value "
                               "(see `help new`)");
        return 1;
    }
    nmz__fail(NMZ_ERR_ARG,
              "this is an older way of writing layers; every layer is now NUMBER:type:option=value:\n"
              "       %s\n"
              "       (%ssee `help new %s`)",
              nmz__sb_str(&out),
              strstr(nmz__sb_str(&out), "SIZE:out") ? "SIZE: the vocabulary's size, 96 for --vocab ascii, the default; "
                                        "--data FILE is now --vocab FILE; "
                                      : "",
              text ? "text" : series ? "series" : input && strchr(input, 'x') ? "image" : "numbers");
    nmz__sb_free(&out);
    return 1;
}
