/* model_internal.h — private to the model sources (model.c, spec.c,
 * presets.c, train_opts.c): the parsed layer spec, the
 * preset, and the helpers they share. */
#ifndef NMZ_MODEL_INTERNAL_H
#define NMZ_MODEL_INTERNAL_H

#include "internal.h"

#include <errno.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

static inline int parse_int(const char *s, long lo, long hi, long *out) {
    char *end;
    long v;
    if (!s || !*s) return 0;
    errno = 0;
    v = strtol(s, &end, 10);
    if (*end || errno || v < lo || v > hi) return 0;
    *out = v;
    return 1;
}

static inline int parse_double(const char *s, double *out) {
    char *end;
    double v;
    if (!s || !*s) return 0;
    errno = 0;
    v = strtod(s, &end);
    if (*end || errno == ERANGE || !isfinite(v)) return 0;
    *out = v;
    return 1;
}

/* record "fmt" with one string argument as the error; returns 1 (as the
 * program's cli_fail did, so `return -fail1(...)` reads the same) */
static inline int fail1(const char *fmt, const char *arg) {
    char msg[600];
    snprintf(msg, sizeof msg, fmt, arg ? arg : "");
    nmz__fail(NMZ_ERR_ARG, "%s", msg);
    return 1;
}

/* "WHAT: <the library's message>" */
static inline int lib_fail(const char *what) {
    char msg[512];
    nmz_status s = nmz__last_status();
    snprintf(msg, sizeof msg, "%s", nmz_last_error());
    nmz__fail(s, "%s: %s", what, msg);
    return 1;
}

static inline const char *opt_value(int argc, char *const *argv, int *i) {
    if (*i + 1 >= argc) {
        fail1("option %s needs a value", argv[*i]);
        return NULL;
    }
    return argv[++*i];
}

typedef enum {
    LS_DENSE, LS_CONV, LS_POOL, LS_FLATTEN, LS_DROPOUT, LS_EMBED, LS_RNN, LS_LSTM, LS_GRU,
    LS_POS, LS_BLOCK, LS_LN,
    LS_BN, LS_RES, LS_PROJ, LS_LAST, LS_TMEAN /* time series and convolutions */
} ls_kind;
#define IS_RECURRENT(k) ((k) == LS_RNN || (k) == LS_LSTM || (k) == LS_GRU)
#define IS_TF(k) ((k) >= LS_POS && (k) <= LS_LN)
#define VOCAB_UNITS (-1) /* dense size = vocabulary size */

typedef struct lspec {
    ls_kind kind;
    int n; /* units, filters or pool size */
    int kh, kw, stride, pad;
    float rate, alpha, forget_bias;
    int fb_set;
    nmz_act act;
    int act_set;
    nmz_init init;
    int init_set;
    int heads, head_dim, ff, tied; /* transformer: block/attn/ffn sizes; vocab:tied */
    nmz_posenc posk;
    const char *why; /* preset explanation */
    /* pool2d, batchnorm, res(...) */
    int pool_avg, sh, sw; /* average pooling; strides (0 = the window) */
    float momentum, eps;  /* batchnorm (0 = the defaults) */
    int n_sub;            /* res: the parts of f */
    struct lspec *sub;
} lspec;

typedef struct preset {
    const char *name, *summary, *input, *why_input;
    const char *layers[16][2]; /* spec, why */
    nmz_norm norm;
    const char *why_norm;
    nmz_optimizer opt;
    float lr;
    const char *why_opt, *why_lr;
    int batch;
    const char *why_batch;
    int epochs;
    const char *why_epochs;
    nmz_schedule sched;
    const char *why_sched;
    double target;
    const char *why_target;
    /* text presets */
    const char *data;     /* the default --vocab FILE (text presets) */
    int items, seq_len, carry, patience;
    float val, clip;
    const char *why_seq;
} preset;

/* spec.c: the layer grammar */
int nmz__model_parse_input(const char *s, int *rank, int *shape);
int nmz__model_parse_layer(const char *s, lspec *sp);
void nmz__model_free_spec_parts(lspec *sp);
/* time series (STEPSxFEATURES): N:proj, blocks, N:rnn|lstm|gru, N:last|N:mean, then the dense head */
int nmz__model_is_series(char *const *args, int na);
int nmz__model_old_series(const char *input, char *const *args, int na); /* 1: the old form (the error set) */
int nmz__model_parse_series(char *const *args, int na, int steps, int features, lspec *specs, int *n_specs);
/* new text LEN embed:D[:pos=learned|sin] LAYER... V:out[:untied], into specs (room for na + 2):
 * embed, pos (when there are blocks), the layers, a LayerNorm and the output (n = VOCAB_UNITS; out_n holds the
 * number written, 0 in a preset). whys (may be NULL): each argument's explanation (presets). Returns 1, or 0 with
 * the error set. */
typedef struct text_layout {
    int length, width, out_n, out_index, ln_index;
    int out_auto_untied; /* the width that reached the output when it could not reuse embed's table (0: none) */
    int blocks, recurrent, pos_kind, pos_set;
} text_layout;
int nmz__model_parse_text(char *const *args, const char *const *whys, int na, int from_preset, lspec *specs, int *n_specs,
                          text_layout *tl);
/* presets.c */
const preset *nmz__model_find_preset(const char *name);

#endif
