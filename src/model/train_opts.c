/* train_opts.c — the training options of `neuromz new` and `train`
 * (nmz_train_option) and their description (nmz_train_describe). */
#include "model_internal.h"

#include <errno.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* ---------------------------------------------------- training options */

/* "P%" (0 < P <= 100) as a fraction: 1, 0 when v is not a percentage, -1 when it is a bad one */
static int percent(const char *v, float *frac) {
    size_t n = strlen(v);
    char *num; /* (the number at any length: 2.3.0; one of 64 bytes or more was refused before) */
    double d;
    int ok;
    if (!n || v[n - 1] != '%') return 0;
    if (!(num = malloc(n))) return -1;
    memcpy(num, v, n - 1);
    num[n - 1] = '\0';
    ok = parse_double(num, &d) && d > 0.0 && d <= 100.0;
    free(num);
    if (!ok) return -1;
    *frac = (float)(d / 100.0);
    return 1;
}

/* returns 1 if consumed, 0 if not a training option, -1 on a bad value */
int nmz_train_option(int argc, char *const *argv, int *i, nmz_train_opts *o, unsigned *mask) {
    const char *a = argv[*i], *v;
    double d = 0.0;
    int64_t n = 0;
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
        } else { /* batches, or a share of the run's updates */
            float f = 0.0f;
            int pc = percent(v, &f);
            if (pc < 0 || (!pc && !parse_int(v, 0, INT64_MAX, &n)))
                return -fail1("--warmup needs a number of batches >= 0 or a share of the run's updates (5%%), got "
                              "'%s'", v);
            if (pc) o->warmup_fraction = f;
            else {
                o->warmup_steps = n;
                o->warmup_fraction = 0.0f;
            }
            *mask |= NMZ_SET_WARMUP;
        }
        return 1;
    }
    if (!strcmp(a, "--lr-steps")) { /* RATExEPOCHS,... */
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
    if (!strcmp(a, "--accumulate")) { /* mini-batches an update */
        if (!(v = opt_value(argc, argv, i))) return -1;
        if (!parse_int(v, 1, INT_MAX, &n))
            return -fail1("--accumulate needs the mini-batches of an update, 1 or more, got '%s'", v);
        o->accumulate = (int)n;
        *mask |= NMZ_SET_ACCUMULATE;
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
            if (!parse_int(v, 0, INT_MAX, &n)) return -fail1("--patience needs an integer >= 0, got '%s'", v);
            o->patience = (int)n;
            *mask |= NMZ_SET_PATIENCE;
        } else {
            if (!parse_int(v, 1, INT64_MAX, &n)) return -fail1("--seq-len needs a positive integer, got '%s'", v);
            o->seq_len = n;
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
        if (!parse_int(v, 1, INT64_MAX, &n)) return -fail1("--batch needs a positive integer, got '%s'", v);
        o->batch_size = n;
        *mask |= NMZ_SET_BATCH;
        break;
    case 3:
        if (!parse_int(v, 1, INT_MAX, &n)) return -fail1("--epochs needs a positive integer, got '%s'", v);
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
        if (!parse_int(v, 1, INT_MAX, &n)) return -fail1("--step-size needs a positive integer, got '%s'", v);
        o->step_size = (int)n;
        *mask |= NMZ_SET_SCHEDULE;
        break;
    case 11:
        if (!parse_double(v, &d) || d <= 0 || d > 1) return -fail1("--gamma must be in (0, 1], got '%s'", v);
        o->gamma = (float)d;
        *mask |= NMZ_SET_SCHEDULE;
        break;
    default: { /* a rate, or a share of the run's rate */
        float f = 0.0f;
        int pc = percent(v, &f);
        if (pc < 0 || (!pc && (!parse_double(v, &d) || d < 0)))
            return -fail1("--min-lr needs a rate >= 0 or a share of the run's rate (10%%), got '%s'", v);
        if (pc) o->min_lr_fraction = f;
        else {
            o->min_lr = (float)d;
            o->min_lr_fraction = 0.0f;
        }
        *mask |= NMZ_SET_SCHEDULE;
        break;
    }
    }
    return 1;
}


/* append to buf (as printf would print): what fits, and *w counts the whole text's length (snprintf's way) */
static void put(char *buf, size_t n, size_t *w, const char *fmt, ...)
#if defined(__GNUC__)
    __attribute__((format(printf, 4, 5)))
#endif
    ;
static void put(char *buf, size_t n, size_t *w, const char *fmt, ...) {
    va_list ap;
    int k;
    va_start(ap, fmt);
    k = vsnprintf(*w < n ? buf + *w : NULL, *w < n ? n - *w : 0, fmt, ap); /* (past the buffer: only counted) */
    va_end(ap);
    if (k > 0) *w += (size_t)k;
}

size_t nmz_train_describe(const nmz_train_opts *o, char *buf, size_t n) {
    size_t w = 0;
    if (!buf) n = 0;
    if (n) buf[0] = '\0';
    if (!o) return 0;
    if (o->optimizer == NMZ_OPT_ADAM || o->optimizer == NMZ_OPT_ADAMW)
        put(buf, n, &w, "%s lr %g (beta1 %g, beta2 %g, eps %g)", nmz_optimizer_name(o->optimizer), (double)o->learning_rate,
               (double)o->beta1, (double)o->beta2, (double)o->epsilon);
    else /* SGD: momentum is the only optimizer setting that applies */
        put(buf, n, &w, "sgd lr %g, momentum %g", (double)o->learning_rate, (double)o->momentum);
    if (o->optimizer == NMZ_OPT_ADAMW)
        put(buf, n, &w, ", weight decay %g (%s)", (double)o->weight_decay, o->decay_all ? "all parameters" : "weight matrices");
    if (o->schedule == NMZ_SCHED_STEP)
        put(buf, n, &w, ", step schedule (x%g every %d epochs)", (double)o->gamma, o->step_size);
    else if (o->schedule == NMZ_SCHED_COSINE && o->min_lr_fraction > 0.0f)
        put(buf, n, &w, ", cosine schedule to %g%% of the rate", 100.0 * o->min_lr_fraction);
    else if (o->schedule == NMZ_SCHED_COSINE)
        put(buf, n, &w, ", cosine schedule to %g", (double)o->min_lr);
    else if (o->schedule == NMZ_SCHED_STEPS) {
        int64_t k2;
        put(buf, n, &w, ", rate steps");
        for (k2 = 0; o->lr_steps && o->lr_step_epochs && k2 < o->n_lr_steps; k2++)
            if (o->lr_step_epochs[k2] > 0) put(buf, n, &w, "%s%g x%d", k2 ? ", " : " ", (double)o->lr_steps[k2], o->lr_step_epochs[k2]);
            else put(buf, n, &w, "%s%g", k2 ? ", " : " ", (double)o->lr_steps[k2]);
    }
    else if (o->schedule == NMZ_SCHED_WARMUP_COSINE) {
        if (o->warmup_fraction > 0.0f) put(buf, n, &w, ", warm-up %g%% of the updates", 100.0 * o->warmup_fraction);
        else put(buf, n, &w, ", warm-up %" PRId64 " batches", o->warmup_steps);
        if (o->min_lr_fraction > 0.0f)
            put(buf, n, &w, " then cosine to %g%% of the rate (per batch)", 100.0 * o->min_lr_fraction);
        else put(buf, n, &w, " then cosine to %g (per batch)", (double)o->min_lr);
    }
    if (o->accumulate > 1)
        put(buf, n, &w, ", batch %" PRId64 " x %d accumulated = %" PRId64 " an update", o->batch_size, o->accumulate,
            nmz__mul64(o->batch_size, o->accumulate));
    else put(buf, n, &w, ", batch %" PRId64, o->batch_size);
    put(buf, n, &w, ", max epochs %d, target loss %g, shuffle %s", o->max_epochs, o->target_loss, o->shuffle ? "on" : "off");
    if (o->val_fraction > 0) put(buf, n, &w, ", validation %g%%", 100.0 * o->val_fraction);
    if (o->patience > 0) put(buf, n, &w, ", patience %d", o->patience);
    if (o->clip_norm > 0) put(buf, n, &w, ", clip %g", (double)o->clip_norm);
    if (o->seq_len > 0) put(buf, n, &w, ", seq len %" PRId64 "%s", o->seq_len, o->carry_state ? " (state carried)" : "");
    return w;
}
