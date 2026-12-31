/* model_internal.h — private to the model sources (model.c, spec.c,
 * train_opts.c): the parsed layer spec and the helpers they share. */
#ifndef NMZ_MODEL_INTERNAL_H
#define NMZ_MODEL_INTERNAL_H

#include "internal.h"

#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* --data NAME's file, whole (*path malloc'd): env->data_path's, or NAME itself. 0, or 1 with the error set (`what`:
 * what is not available) (model.c) */
int nmz__model_data_file(const nmz_model_env *env, const char *name, char **path, const char *what);

/* a whole number lo..hi (int64_t: `long` is 32 bits on Windows) */
static inline int parse_int(const char *s, int64_t lo, int64_t hi, int64_t *out) {
    char *end;
    int64_t v;
    if (!s || !*s) return 0;
    errno = 0;
    v = strtoll(s, &end, 10);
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
#if defined(__GNUC__)
__attribute__((format(printf, 1, 0)))
#endif
static inline int fail1(const char *fmt, const char *arg) {
    nmz__fail(NMZ_ERR_ARG, fmt, arg ? arg : "");
    return 1;
}

/* "WHAT: <the library's message>" (whole: nmz__fail formats the new text before the old one goes) */
static inline int lib_fail(const char *what) {
    nmz__fail(nmz__last_status(), "%s: %s", what, nmz_last_error());
    return 1;
}

static inline const char *opt_value(int argc, char *const *argv, int *i) {
    if (*i + 1 >= argc) {
        fail1("option %s needs a value", argv[*i]);
        return NULL;
    }
    return argv[++*i];
}

#define NMZ__HEADS_SET 1    /* a block's heads=H */
#define NMZ__HEAD_DIM_SET 2 /* a block's head_dim=K */

typedef enum {
    LS_DENSE, LS_CONV, LS_POOL, LS_DROPOUT, LS_EMBED, LS_RNN, LS_LSTM, LS_GRU,
    LS_POS, LS_BLOCK, LS_LN,
    LS_BN, LS_RES, LS_PROJ, LS_LAST, LS_TMEAN, /* time series and convolutions */
    LS_PATCH, /* an image's squares, each to a vector (a proj after the patches layer; kh = k) */
    LS_UNPATCH, /* a join's image positions as the image, C x H x W (a dense layer to C·k·k, then unpatch; n = C,
                   kh = k) */
    LS_JOIN,  /* join( A + B ): its branches in sub */
    LS_BRANCH /* one branch of a join: its input (in_rank, in_shape) and its layers in sub */
} ls_kind;
#define IS_RECURRENT(k) ((k) == LS_RNN || (k) == LS_LSTM || (k) == LS_GRU)
#define IS_TF(k) ((k) >= LS_POS && (k) <= LS_LN)
#define VOCAB_UNITS (-1) /* dense size = vocabulary size */

typedef struct lspec {
    ls_kind kind;
    int64_t n; /* the number written: units, filters, or the width (channels) the layer receives */
    int64_t kh, kw, stride, pad;
    int pad_set; /* conv: pad= written (else same for stride 1 and an odd square kernel, 0 otherwise) */
    float rate, alpha, forget_bias;
    int fb_set;
    nmz_act act;
    int act_set;
    nmz_init init;
    int init_set;
    int heads;                     /* transformer: a block's heads */
    int64_t head_dim, ff;          /* its sizes */
    int tied;                      /* vocab:tied */
    int heads_set;                 /* a block's NMZ__HEADS_SET | NMZ__HEAD_DIM_SET: what was written (0: the width's) */
    nmz_attn_mode attn;            /* a block's attention mode (attn=causal|full|prefix) */
    int attn_set;                  /* attn= was written */
    nmz_posenc posk;
    /* pool2d, batchnorm, res(...) */
    int pool_avg;         /* average pooling */
    int64_t sh, sw;       /* strides (0 = the window) */
    float momentum, eps;  /* batchnorm (0 = the defaults) */
    int n_sub;            /* res: the parts of f; join: its branches; a branch: its layers */
    struct lspec *sub;
    int in_rank;
    int64_t in_shape[3]; /* a join's branch: its input (an image CxHxW, or a text of any length) */
} lspec;


/* spec.c: the layer grammar, every layer NUMBER:type:option=value */
int nmz__model_parse_input(const char *s, int *rank, int64_t *shape);
int nmz__model_parse_layer(const char *s, lspec *sp);
void nmz__model_free_spec_parts(lspec *sp);
/* the number of every layer that keeps its width (blocks, pool, bn, dropout, last, mean) against the width that
 * reaches it, and res( ... )'s width set to it; *w and *map (1: a channel count) start with the input's and *from
 * names what set it. 1, or 0 with the error set */
int nmz__model_check_widths(lspec *sp, int n, int64_t *w, int *map, char *from, size_t fn);
/* the words of each res( ... ) made one argument "res( A B ... )", args[0..*na) in place (a word's own parentheses
 * and words touching "res(" or ")" allowed); the joined arguments are added to keep[*n_keep] (free them; room for
 * na). 1, or 0 with the error set (not closed) */
int nmz__model_group_res(char **args, int *na, char **keep, int *n_keep);
/* spec_old.c: an older way of writing layers is refused with the command in the current form: 1 (the error set) */
int nmz__model_old_form(const char *input, char *const *args, int na);
/* time series (STEPSxFEATURES): N:proj, blocks, N:rnn|lstm|gru, N:last|N:mean, then the dense head */
int nmz__model_is_series(char *const *args, int na);
int nmz__model_parse_series(char *const *args, int na, int64_t steps, int64_t features, lspec *specs, int *n_specs,
                            int seq_out);
/* an image cut into squares (CxHxW N:patch:k=K LAYER... [N:mean|N:last HEAD...] OUT): as a series of its squares,
 * N:patch for N:proj; without N:mean or N:last, the mean over the squares before the output. specs: room for na + 2 */
int nmz__model_is_patches(char *const *args, int na);
int nmz__model_parse_patches(char *const *args, int na, int64_t C, int64_t H, int64_t W, lspec *specs, int *n_specs,
                             int seq_out);
/* seq_out (a join's branch): the layers end with the sequence (no N:last or N:mean, no head), with positions */
/* new text LEN D:embed[:pos=learned|sin] LAYER... V:out[:untied], into specs (room for na + 2):
 * embed, pos (when there are blocks), the layers, a LayerNorm and the output (n = VOCAB_UNITS; out_n holds the
 * number written). Returns 1, or 0 with
 * the error set. */
typedef struct text_layout {
    int64_t length, width, out_n;
    int out_index, ln_index;
    int64_t out_auto_untied; /* the width that reached the output when it could not reuse embed's table (0: none) */
    int blocks, recurrent, pos_kind, pos_set;
    int64_t image_out; /* C of C:unpatch:k=K C:out (an image instead of the text's scores), 0: none */
} text_layout;
int nmz__model_parse_text(char *const *args, int na, lspec *specs, int *n_specs,
                          text_layout *tl);
/* join( image CxHxW D:patch:k=K LAYER... + text LEN D:embed ) LAYER... V:out (the args from "join(" on): specs (room
 * for na + 4) = the join (its branches in sub), the layers after it, a LayerNorm and the output; tl as for a text
 * model (its length and width the text branch's). 1, or 0 with the error set */
int nmz__model_is_join(const char *input);
int nmz__model_parse_join(char *const *args, int na, lspec *specs, int *n_specs, text_layout *tl);

#endif
