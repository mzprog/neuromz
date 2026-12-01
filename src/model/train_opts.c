/* train_opts.c — the training options of `neuromz new` and `train`
 * (nmz_train_option) and their description (nmz_train_describe). */
#include "model_internal.h"

#include <errno.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* ---------------------------------------------------- training options */

/* returns 1 if consumed, 0 if not a training option, -1 on a bad value */
int nmz_train_option(int argc, char *const *argv, int *i, nmz_train_opts *o, unsigned *mask) {
    const char *a = argv[*i], *v;
    double d;
    long n;
    static const char *const valued[] = {"--lr",    "--momentum",  "--batch", "--epochs", "--target-loss",
                                         "--optimizer", "--beta1", "--beta2", "--eps",    "--schedule",
                                         "--step-size", "--gamma", "--min-lr", NULL};
    int k;
    if (!strcmp(a, "--shuffle") || !strcmp(a, "--no-shuffle")) {
        o->shuffle = !strcmp(a, "--shuffle");
        *mask |= NMZ_SET_SHUFFLE;
        return 1;
    }
    if (!strcmp(a, "--decay-all")) {
        o->decay_all = 1;
        *mask |= NMZ_SET_DECAY;
        return 1;
    }
    if (!strcmp(a, "--weight-decay") || !strcmp(a, "--warmup")) {
        if (!(v = opt_value(argc, argv, i))) return -1;
        if (!strcmp(a, "--weight-decay")) {
            if (!parse_double(v, &d) || d < 0 || d >= 10)
                return -fail1("--weight-decay needs a number in [0, 10) (AdamW's lambda), got '%s'", v);
            o->weight_decay = (float)d;
            *mask |= NMZ_SET_DECAY;
        } else {
            if (!parse_int(v, 0, 100000000L, &n)) return -fail1("--warmup needs a number of batches >= 0, got '%s'", v);
            o->warmup_steps = (int)n;
            *mask |= NMZ_SET_WARMUP;
        }
        return 1;
    }
    if (!strcmp(a, "--lr-steps")) { /* decision 199: RATExEPOCHS,... */
        if (!(v = opt_value(argc, argv, i))) return -1;
        if (nmz_lr_steps_parse(v, o) != NMZ_OK) return -1;
        *mask |= NMZ_SET_LR | NMZ_SET_SCHEDULE;
        return 1;
    }
    if (!strcmp(a, "--carry") || !strcmp(a, "--no-carry")) {
        o->carry_state = !strcmp(a, "--carry");
        *mask |= NMZ_SET_CARRY;
        return 1;
    }
    if (!strcmp(a, "--val") || !strcmp(a, "--clip") || !strcmp(a, "--patience") || !strcmp(a, "--seq-len")) {
        if (!(v = opt_value(argc, argv, i))) return -1;
        if (!strcmp(a, "--val")) {
            if (!parse_double(v, &d) || d < 0 || d >= 1) return -fail1("--val is a fraction in [0, 1), got '%s'", v);
            o->val_fraction = (float)d;
            *mask |= NMZ_SET_VAL;
        } else if (!strcmp(a, "--clip")) {
            if (!parse_double(v, &d) || d < 0) return -fail1("--clip needs a norm >= 0 (0 = off), got '%s'", v);
            o->clip_norm = (float)d;
            *mask |= NMZ_SET_CLIP;
        } else if (!strcmp(a, "--patience")) {
            if (!parse_int(v, 0, 100000, &n)) return -fail1("--patience needs an integer >= 0, got '%s'", v);
            o->patience = (int)n;
            *mask |= NMZ_SET_PATIENCE;
        } else {
            if (!parse_int(v, 1, 100000, &n)) return -fail1("--seq-len needs a positive integer, got '%s'", v);
            o->seq_len = (int)n;
            *mask |= NMZ_SET_SEQLEN;
        }
        return 1;
    }
    for (k = 0; valued[k] && strcmp(a, valued[k]); k++) {
    }
    if (!valued[k]) return 0;
    if (!(v = opt_value(argc, argv, i))) return -1;
    switch (k) {
    case 0:
        if (!parse_double(v, &d) || d <= 0) return -fail1("--lr needs a positive number, got '%s'", v);
        o->learning_rate = (float)d;
        *mask |= NMZ_SET_LR;
        break;
    case 1:
        if (!parse_double(v, &d) || d < 0 || d >= 1) return -fail1("--momentum must be in [0, 1), got '%s'", v);
        o->momentum = (float)d;
        *mask |= NMZ_SET_MOMENTUM;
        break;
    case 2:
        if (!parse_int(v, 1, 1000000000L, &n)) return -fail1("--batch needs a positive integer, got '%s'", v);
        o->batch_size = (int)n;
        *mask |= NMZ_SET_BATCH;
        break;
    case 3:
        if (!parse_int(v, 1, 1000000000L, &n)) return -fail1("--epochs needs a positive integer, got '%s'", v);
        o->max_epochs = (int)n;
        *mask |= NMZ_SET_EPOCHS;
        break;
    case 4:
        if (!parse_double(v, &d) || d < 0) return -fail1("--target-loss needs a number >= 0, got '%s'", v);
        o->target_loss = d;
        *mask |= NMZ_SET_TARGET;
        break;
    case 5:
        if (nmz_optimizer_parse(v, &o->optimizer) != NMZ_OK) return -lib_fail("--optimizer");
        *mask |= NMZ_SET_OPTIMIZER;
        break;
    case 6:
    case 7:
        if (!parse_double(v, &d) || d < 0 || d >= 1) return -fail1("Adam betas must be in [0, 1), got '%s'", v);
        if (k == 6) o->beta1 = (float)d;
        else o->beta2 = (float)d;
        *mask |= NMZ_SET_BETAS;
        break;
    case 8:
        if (!parse_double(v, &d) || d <= 0) return -fail1("--eps needs a positive number, got '%s'", v);
        o->epsilon = (float)d;
        *mask |= NMZ_SET_BETAS;
        break;
    case 9:
        if (nmz_schedule_parse(v, &o->schedule) != NMZ_OK) return -lib_fail("--schedule");
        *mask |= NMZ_SET_SCHEDULE;
        break;
    case 10:
        if (!parse_int(v, 1, 1000000000L, &n)) return -fail1("--step-size needs a positive integer, got '%s'", v);
        o->step_size = (int)n;
        *mask |= NMZ_SET_SCHEDULE;
        break;
    case 11:
        if (!parse_double(v, &d) || d <= 0 || d > 1) return -fail1("--gamma must be in (0, 1], got '%s'", v);
        o->gamma = (float)d;
        *mask |= NMZ_SET_SCHEDULE;
        break;
    default:
        if (!parse_double(v, &d) || d < 0) return -fail1("--min-lr needs a number >= 0, got '%s'", v);
        o->min_lr = (float)d;
        *mask |= NMZ_SET_SCHEDULE;
        break;
    }
    return 1;
}


/* append to buf (as printf would print) */
static void put(char *buf, size_t n, size_t *w, const char *fmt, ...)
#if defined(__GNUC__)
    __attribute__((format(printf, 4, 5)))
#endif
    ;
static void put(char *buf, size_t n, size_t *w, const char *fmt, ...) {
    va_list ap;
    int k;
    if (*w >= n) return;
    va_start(ap, fmt);
    k = vsnprintf(buf + *w, n - *w, fmt, ap);
    va_end(ap);
    if (k > 0) *w = *w + (size_t)k < n ? *w + (size_t)k : n;
}

void nmz_train_describe(const nmz_train_opts *o, char *buf, size_t n) {
    size_t w = 0;
    if (!buf || !n) return;
    buf[0] = '\0';
    if (!o) return;
    if (o->optimizer == NMZ_OPT_ADAM || o->optimizer == NMZ_OPT_ADAMW)
        put(buf, n, &w, "%s lr %g (beta1 %g, beta2 %g, eps %g)", nmz_optimizer_name(o->optimizer), (double)o->learning_rate,
               (double)o->beta1, (double)o->beta2, (double)o->epsilon);
    else /* SGD: momentum is the only optimizer setting that applies */
        put(buf, n, &w, "sgd lr %g, momentum %g", (double)o->learning_rate, (double)o->momentum);
    if (o->optimizer == NMZ_OPT_ADAMW)
        put(buf, n, &w, ", weight decay %g (%s)", (double)o->weight_decay, o->decay_all ? "all parameters" : "weight matrices");
    if (o->schedule == NMZ_SCHED_STEP)
        put(buf, n, &w, ", step schedule (x%g every %d epochs)", (double)o->gamma, o->step_size);
    else if (o->schedule == NMZ_SCHED_COSINE)
        put(buf, n, &w, ", cosine schedule to %g", (double)o->min_lr);
    else if (o->schedule == NMZ_SCHED_STEPS) {
        int k2;
        put(buf, n, &w, ", rate steps");
        for (k2 = 0; k2 < o->n_lr_steps && k2 < NMZ_MAX_LR_STEPS; k2++)
            if (o->lr_step_epochs[k2] > 0) put(buf, n, &w, "%s%g x%d", k2 ? ", " : " ", (double)o->lr_steps[k2], o->lr_step_epochs[k2]);
            else put(buf, n, &w, "%s%g", k2 ? ", " : " ", (double)o->lr_steps[k2]);
    }
    else if (o->schedule == NMZ_SCHED_WARMUP_COSINE)
        put(buf, n, &w, ", warm-up %d batches then cosine to %g (per batch)", o->warmup_steps, (double)o->min_lr);
    put(buf, n, &w, ", batch %d, max epochs %d, target loss %g, shuffle %s", o->batch_size, o->max_epochs, o->target_loss,
           o->shuffle ? "on" : "off");
    if (o->val_fraction > 0) put(buf, n, &w, ", validation %g%%", 100.0 * o->val_fraction);
    if (o->patience > 0) put(buf, n, &w, ", patience %d", o->patience);
    if (o->clip_norm > 0) put(buf, n, &w, ", clip %g", (double)o->clip_norm);
    if (o->seq_len > 0) put(buf, n, &w, ", seq len %d%s", o->seq_len, o->carry_state ? " (state carried)" : "");
}
