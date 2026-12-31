/* normalize.c — input normalization fitted on training data, learning-rate
 * schedules, and the names of optimizers/schedules/normalizations.
 *
 * Normalization is part of the net (not a layer): it has no trainable
 * parameters, it is fitted once from data, saved with the model, and applied
 * automatically by forward/predict, so raw inputs can always be fed in.
 * Groups: one per channel for [C,H,W] samples, one per feature otherwise. */
#include "internal.h"

#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static const char *const k_norm_names[NMZ_NORM_COUNT] = {"none", "minmax", "zscore"};
static const char *const k_opt_names[NMZ_OPT_COUNT] = {"sgd", "adam", "adamw"};
static const char *const k_sched_names[NMZ_SCHED_COUNT] = {"constant", "step", "cosine", "warmup-cosine", "steps"};

static nmz_status parse_name(const char *s, const char *const *names, int n, int *out, const char *what) {
    int i;
    if (!s || !out) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    for (i = 0; i < n; i++)
        if (!strcmp(s, names[i])) {
            *out = i;
            return NMZ_OK;
        }
    return nmz__fail(NMZ_ERR_ARG, "unknown %s '%s'", what, s);
}

const char *nmz_norm_name(nmz_norm n) { return (int)n >= 0 && n < NMZ_NORM_COUNT ? k_norm_names[n] : "?"; }
const char *nmz_optimizer_name(nmz_optimizer o) { return (int)o >= 0 && o < NMZ_OPT_COUNT ? k_opt_names[o] : "?"; }
const char *nmz_schedule_name(nmz_schedule s) { return (int)s >= 0 && s < NMZ_SCHED_COUNT ? k_sched_names[s] : "?"; }

nmz_status nmz_norm_parse(const char *s, nmz_norm *out) {
    int v = 0;
    nmz_status st;
    if (s && (!strcmp(s, "z-score") || !strcmp(s, "standard"))) s = "zscore";
    if (s && !strcmp(s, "min-max")) s = "minmax";
    st = parse_name(s, k_norm_names, NMZ_NORM_COUNT, &v, "normalization (expected none, minmax or zscore)");
    if (st == NMZ_OK) *out = (nmz_norm)v;
    return st;
}

nmz_status nmz_optimizer_parse(const char *s, nmz_optimizer *out) {
    int v = 0;
    nmz_status st = parse_name(s, k_opt_names, NMZ_OPT_COUNT, &v, "optimizer (expected sgd, adam or adamw)");
    if (st == NMZ_OK) *out = (nmz_optimizer)v;
    return st;
}

nmz_status nmz_schedule_parse(const char *s, nmz_schedule *out) {
    int v = 0;
    nmz_status st = parse_name(s, k_sched_names, NMZ_SCHED_COUNT, &v, "schedule (expected constant, step, cosine, warmup-cosine or steps)");
    if (st == NMZ_OK) *out = (nmz_schedule)v;
    return st;
}

float nmz_schedule_lr(const nmz_train_opts *o, int epoch) {
    double lr;
    if (!o) return 0.0f;
    lr = o->learning_rate;
    if (epoch < 1) epoch = 1;
    switch (o->schedule) {
    case NMZ_SCHED_STEP:
        lr *= pow((double)o->gamma, (double)((epoch - 1) / (o->step_size > 0 ? o->step_size : 1)));
        break;
    case NMZ_SCHED_COSINE: {
        const double pi = 3.14159265358979323846;
        double frac = o->max_epochs > 0 ? (double)(epoch - 1) / o->max_epochs : 0.0;
        if (frac > 1.0) frac = 1.0;
        lr = o->min_lr + 0.5 * (lr - o->min_lr) * (1.0 + cos(pi * frac));
        break;
    }
    case NMZ_SCHED_STEPS: {
        int64_t i;
        int e = epoch;
        if (o->n_lr_steps < 1 || !o->lr_steps || !o->lr_step_epochs) break;
        lr = o->lr_steps[o->n_lr_steps - 1]; /* after the last run: its rate */
        for (i = 0; i < o->n_lr_steps; i++) {
            if (o->lr_step_epochs[i] <= 0 || e <= o->lr_step_epochs[i]) {
                lr = o->lr_steps[i];
                break;
            }
            e -= o->lr_step_epochs[i];
        }
        break;
    }
    case NMZ_SCHED_WARMUP_COSINE: /* per batch: see nmz_schedule_lr_step */
    case NMZ_SCHED_CONSTANT:
    case NMZ_SCHED_COUNT: break;
    }
    return (float)lr;
}

/* ------------------------------------------------------- the steps' memory
 * NMZ_SCHED_STEPS's rates and epochs (2.3.0: any number of them; at most NMZ_MAX_LR_STEPS, 16, in arrays of
 * nmz_train_opts before), in one block: who owns it, then the rates and the epochs. Options own the blocks
 * nmz_lr_steps_set and nmz_train_opts_copy make for them (nmz_train_opts_free gives them back); a net owns one, the
 * list of its configuration's steps (nmz__net_set_train), replaced when its steps change and freed with the net.
 * Options a program writes into the configuration (through nmz_net_train_config) stay the program's: the net reads
 * their lists and never frees them. */
struct nmz__steps {
    const nmz_net *net; /* NULL: options' own; else the net whose list it is */
    int64_t n;
    /* float rates[n]; int epochs[n] */
};
typedef char nmz__steps_align[sizeof(struct nmz__steps) % sizeof(float) == 0 ? 1 : -1];

static float *steps_rates(struct nmz__steps *b) { return (float *)(void *)(b + 1); }
static int *steps_epochs(struct nmz__steps *b) { return (int *)(void *)(steps_rates(b) + b->n); }

static struct nmz__steps *steps_new(int64_t n, const float *rates, const int *epochs, const nmz_net *net) {
    const size_t each = sizeof(float) + sizeof(int);
    struct nmz__steps *b;
    if (n < 1 || (uint64_t)n > (SIZE_MAX - sizeof *b) / each || !(b = malloc(sizeof *b + (size_t)n * each))) {
        nmz__fail(NMZ_ERR_NOMEM, "out of memory for %" PRId64 " steps of the learning rate", n);
        return NULL;
    }
    b->net = net;
    b->n = n;
    memcpy(steps_rates(b), rates, (size_t)n * sizeof *rates);
    memcpy(steps_epochs(b), epochs, (size_t)n * sizeof *epochs);
    return b;
}

/* o's lists pointed at b's */
static void steps_point(nmz_train_opts *o, struct nmz__steps *b) {
    o->lr_steps = b ? steps_rates(b) : NULL;
    o->lr_step_epochs = b ? steps_epochs(b) : NULL;
    o->n_lr_steps = b ? b->n : 0;
    o->lr_steps_own = b;
}

static int has_steps(const nmz_train_opts *o) { return o->n_lr_steps >= 1 && o->lr_steps && o->lr_step_epochs; }

void nmz_train_opts_free(nmz_train_opts *o) {
    struct nmz__steps *b;
    if (!o) return;
    b = o->lr_steps_own;
    if (b && !b->net) free(b); /* (the options' own; a net's stays the net's) */
    steps_point(o, NULL);
}

nmz_status nmz_train_opts_copy(nmz_train_opts *dst, const nmz_train_opts *src) {
    struct nmz__steps *b = NULL;
    if (!dst || !src || dst == src) return nmz__fail(NMZ_ERR_ARG, "nmz_train_opts_copy: two different options, not NULL");
    if (has_steps(src) && !(b = steps_new(src->n_lr_steps, src->lr_steps, src->lr_step_epochs, NULL)))
        return nmz__last_status(); /* (dst as it was) */
    *dst = *src;
    steps_point(dst, b); /* (its own lists, or none) */
    return NMZ_OK;
}

nmz_status nmz_lr_steps_set(nmz_train_opts *o, int64_t n, const float *rates, const int *epochs) {
    struct nmz__steps *b;
    int64_t i;
    if (!o || !rates || !epochs) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    if (n < 1) return nmz__fail(NMZ_ERR_ARG, "the steps schedule needs at least one step (got %" PRId64 ")", n);
    for (i = 0; i < n; i++)
        if (!(rates[i] > 0.0f) || !isfinite(rates[i]) || epochs[i] < 0)
            return nmz__fail(NMZ_ERR_ARG, "step %" PRId64 " of the steps schedule: the rate must be > 0 and the epochs >= 0",
                             i + 1);
    if (!(b = steps_new(n, rates, epochs, NULL))) return nmz__last_status(); /* (copied before the old is given back) */
    nmz_train_opts_free(o);
    steps_point(o, b);
    o->schedule = NMZ_SCHED_STEPS;
    o->learning_rate = steps_rates(b)[0];
    return NMZ_OK;
}

nmz_status nmz__net_set_train(nmz_net *net, const nmz_train_opts *o) {
    nmz_train_opts c = *o;
    struct nmz__steps *old = net->lr_list, *b = NULL;
    if (has_steps(o)) {
        if (old && o->lr_steps_own == old) b = old; /* (its own list again) */
        else if (old && old->n == o->n_lr_steps && !memcmp(steps_rates(old), o->lr_steps, (size_t)old->n * sizeof(float)) &&
                 !memcmp(steps_epochs(old), o->lr_step_epochs, (size_t)old->n * sizeof(int)))
            b = old; /* (the same steps: its list stays) */
        else if (!(b = steps_new(o->n_lr_steps, o->lr_steps, o->lr_step_epochs, net)))
            return nmz__last_status(); /* (copied before the old is freed, which o may read) */
    }
    steps_point(&c, b);
    c.val_part_rows = NULL; /* (a run's own, never kept: round 6a) */
    c.n_val_parts = 0;
    net->train = c;
    net->lr_list = b;
    if (old && old != b) free(old); /* (one list at a time) */
    return NMZ_OK;
}

void nmz__net_lr_free(nmz_net *net) {
    struct nmz__steps *own = net->train.lr_steps_own;
    if (own && own->net == net) steps_point(&net->train, NULL); /* (else a program's, written into it: theirs) */
    free(net->lr_list);
    net->lr_list = NULL;
}

int nmz__steps_of(const nmz_train_opts *o, const nmz_net *net) {
    const struct nmz__steps *b = o->lr_steps_own;
    return b && b->net == net;
}

int64_t nmz__net_lr_lists(const nmz_net *net) { return net->lr_list ? 1 : 0; }

nmz_status nmz_net_set_train_config(nmz_net *net, const nmz_train_opts *o) {
    if (!net || !o) return nmz__fail(NMZ_ERR_ARG, "net or options are NULL");
    return nmz__net_set_train(net, o);
}

nmz_status nmz_lr_steps_parse(const char *s, nmz_train_opts *o) {
    const char *p = s;
    float *rates = NULL; /* (o changes only when the whole text is read: a refused one leaves it as it was) */
    int *epochs = NULL;
    int64_t n = 0, cap = 0;
    nmz_status st;
    if (!s || !o) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    while (*p) {
        const char *e = strchr(p, ','), *x;
        size_t len = e ? (size_t)(e - p) : strlen(p);
        char *item, *end;
        double lr;
        long long ep = 0;
        if (len == 0) {
            st = nmz__fail(NMZ_ERR_ARG, "--lr-steps: an empty item in '%s'", s);
            goto done;
        }
        if (n == cap) { /* (as many as the text has: 2.3.0, at most 16 before) */
            int64_t more = cap ? 2 * cap : 16;
            float *r = (uint64_t)more <= SIZE_MAX / sizeof *r ? realloc(rates, (size_t)more * sizeof *r) : NULL;
            int *ep2;
            if (r) rates = r;
            ep2 = r && (uint64_t)more <= SIZE_MAX / sizeof *ep2 ? realloc(epochs, (size_t)more * sizeof *ep2) : NULL;
            if (!r || !ep2) {
                st = nmz__fail(NMZ_ERR_NOMEM, "out of memory for the steps of --lr-steps");
                goto done;
            }
            epochs = ep2;
            cap = more;
        }
        if (!(item = malloc(len + 1))) {
            st = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
            goto done;
        }
        memcpy(item, p, len);
        item[len] = '\0';
        x = strrchr(item, 'x');
        if (x) {
            errno = 0;
            ep = strtoll(x + 1, &end, 10);
            if (end == x + 1 || *end || errno || ep < 1 || ep > INT_MAX) {
                st = nmz__fail(NMZ_ERR_ARG, "--lr-steps: '%s': the epochs after x must be a whole number >= 1", item);
                free(item);
                goto done;
            }
            item[x - item] = '\0';
        } else if (e) {
            st = nmz__fail(NMZ_ERR_ARG, "--lr-steps: '%s' needs xEPOCHS (only the last item may leave it out)", item);
            free(item);
            goto done;
        }
        lr = strtod(item, &end);
        if (end == item || *end || !(lr > 0.0) || !isfinite(lr) || lr > 1e6) {
            st = nmz__fail(NMZ_ERR_ARG, "--lr-steps: '%s' is not a learning rate > 0", item);
            free(item);
            goto done;
        }
        free(item);
        rates[n] = (float)lr;
        epochs[n] = (int)ep;
        n++;
        p = e ? e + 1 : p + len;
    }
    st = n < 1 ? nmz__fail(NMZ_ERR_ARG, "--lr-steps: no steps in '%s'", s) : nmz_lr_steps_set(o, n, rates, epochs);
done:
    free(rates);
    free(epochs);
    return st;
}

/* Warm-up + cosine, per batch: the first W updates ramp
 * linearly up to η (Adam's second-moment estimates are still noisy, and a
 * Transformer's early updates through LayerNorm and attention can be large),
 * then a cosine from η towards η_min: batch W+1 uses η, batch S uses a rate
 * one step above η_min (with η_min = 0 the last update is not wasted). */
float nmz_schedule_lr_step(const nmz_train_opts *o, int64_t step, int64_t total, int64_t per_epoch) {
    const double pi = 3.14159265358979323846;
    double lr, frac;
    int64_t W;
    if (!o) return 0.0f;
    if (o->schedule != NMZ_SCHED_WARMUP_COSINE) { /* (the epoch, an int: clamped) */
        const int64_t ep = per_epoch > 0 ? (step - 1) / per_epoch : 0;
        return nmz_schedule_lr(o, ep < INT_MAX ? (int)ep + 1 : INT_MAX);
    }
    lr = o->learning_rate;
    W = o->warmup_steps > 0 ? o->warmup_steps : 0;
    if (step < 1) step = 1;
    if (W > 0 && step <= W) return (float)(lr * (double)step / (double)W);
    frac = total > W ? (double)(step - W - 1) / (double)(total - W) : 1.0;
    if (frac > 1.0) frac = 1.0;
    return (float)(o->min_lr + 0.5 * (lr - o->min_lr) * (1.0 + cos(pi * frac)));
}

/* ------------------------------------------------------------ normalization */

static size_t sample_size(const nmz_net *net);

int64_t nmz__norm_channel_count(const nmz_net *net) {
    if (net->in_rank == 3) return net->in_shape[0];
    return net->in_shape[net->in_rank - 1];
}

int64_t nmz__norm_group_count(const nmz_net *net) {
    if (net->norm_per_element) return (int64_t)sample_size(net);
    return nmz__norm_channel_count(net);
}

int64_t nmz__norm_group_of(const nmz_net *net, int64_t e) {
    if (net->norm_per_element) return e;
    if (net->in_rank == 3) return e / (net->in_shape[1] * net->in_shape[2]);
    return e % net->in_shape[net->in_rank - 1];
}

nmz_status nmz_net_set_normalization_groups(nmz_net *net, nmz_norm_groups g) {
    if (!net) return nmz__fail(NMZ_ERR_ARG, "net is NULL");
    if (g != NMZ_NORM_GROUPS_CHANNEL && g != NMZ_NORM_GROUPS_FEATURE)
        return nmz__fail(NMZ_ERR_ARG, "normalization groups are channel or feature");
    if ((g == NMZ_NORM_GROUPS_FEATURE) != (net->norm_per_element != 0)) {
        nmz__norm_free(net);
        net->norm_per_element = g == NMZ_NORM_GROUPS_FEATURE;
        net->have_forward = net->have_grads = 0;
    }
    return NMZ_OK;
}

nmz_norm_groups nmz_net_normalization_groups(const nmz_net *net) {
    return net && net->norm_per_element ? NMZ_NORM_GROUPS_FEATURE : NMZ_NORM_GROUPS_CHANNEL;
}

void nmz__norm_free(nmz_net *net) {
    free(net->norm_offset);
    free(net->norm_scale);
    net->norm_offset = net->norm_scale = NULL;
    net->norm_groups = 0;
    net->norm_fitted = 0;
    net->norm_ver++; /* a device copy of the values is out of date */
}

nmz_status nmz__norm_alloc(nmz_net *net, int64_t groups) {
    nmz__norm_free(net);
    net->norm_offset = calloc((size_t)groups, sizeof(float));
    net->norm_scale = malloc((size_t)groups * sizeof(float));
    if (!net->norm_offset || !net->norm_scale) {
        nmz__norm_free(net);
        return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    }
    net->norm_groups = groups;
    net->norm_ver++;
    return NMZ_OK;
}

static size_t sample_size(const nmz_net *net) {
    size_t n = 1;
    int i;
    for (i = 0; i < net->in_rank; i++) n *= (size_t)net->in_shape[i];
    return n;
}

nmz_status nmz_net_set_normalization(nmz_net *net, nmz_norm kind) {
    if (!net) return nmz__fail(NMZ_ERR_ARG, "net is NULL");
    if ((int)kind < 0 || kind >= NMZ_NORM_COUNT) return nmz__fail(NMZ_ERR_ARG, "invalid normalization");
    if (kind != net->norm) nmz__norm_free(net);
    net->norm = kind;
    net->have_forward = net->have_grads = 0;
    return NMZ_OK;
}

nmz_status nmz_net_fit_normalization(nmz_net *net, const nmz_dataset *ds) {
    return nmz_net_fit_normalization_parts(net, &ds, NULL, 1);
}

nmz_status nmz_net_fit_normalization_parts(nmz_net *net, const nmz_dataset *const *parts, const int64_t *counts,
                                           int n) {
    int64_t groups, g;
    int k;
    size_t per, i, e;
    double *sum = NULL, *sq = NULL, *mn = NULL, *mx = NULL, *cnt = NULL;
    nmz_status s;
    if (!net || !parts || n < 1) return nmz__fail(NMZ_ERR_ARG, "net or dataset is NULL/empty");
    for (k = 0; k < n; k++) {
        const nmz_dataset *ds = parts[k];
        if (!ds || (!ds->x && !ds->lazy) || ds->n_samples < 1 || (counts && (counts[k] < 1 || counts[k] > ds->n_samples)))
            return nmz__fail(NMZ_ERR_ARG, "net or dataset is NULL/empty");
        if (ds->n_inputs != nmz_net_input_size(net))
            return nmz__fail(NMZ_ERR_SHAPE, "dataset has %" PRId64 " inputs, the network expects %" PRId64,
                             ds->n_inputs, nmz_net_input_size(net));
    }
    if (net->norm == NMZ_NORM_NONE) return NMZ_OK;
    groups = nmz__norm_group_count(net);
    per = sample_size(net);
    sum = calloc((size_t)groups, sizeof *sum);
    sq = calloc((size_t)groups, sizeof *sq);
    mn = malloc((size_t)groups * sizeof *mn);
    mx = malloc((size_t)groups * sizeof *mx);
    cnt = calloc((size_t)groups, sizeof *cnt);
    if (!sum || !sq || !mn || !mx || !cnt) {
        s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        goto out;
    }
    for (g = 0; g < groups; g++) {
        mn[g] = HUGE_VAL;
        mx[g] = -HUGE_VAL;
    }
    for (k = 0; k < n; k++) { /* the parts in turn: one part sums exactly as before */
        const nmz_dataset *ds = parts[k];
        size_t rows = counts ? (size_t)counts[k] : (size_t)ds->n_samples, chunk = 256, c0 = (size_t)-1;
        float *buf = NULL;
        if (ds->lazy && !(buf = malloc(chunk * per * sizeof *buf + 1))) { /* lazy windows, a chunk at a time */
            s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
            goto out;
        }
        for (i = 0; i < rows; i++)
            for (e = 0; e < per; e++) {
                double v;
                if (buf) {
                    if (e == 0 && i / chunk != c0) {
                        size_t m = rows - (i / chunk) * chunk < chunk ? rows - (i / chunk) * chunk : chunk;
                        c0 = i / chunk;
                        if ((s = nmz__dataset_rows(ds, NULL, (int64_t)(c0 * chunk), (int64_t)m, buf)) != NMZ_OK) {
                            free(buf);
                            goto out;
                        }
                    }
                    v = buf[(i % chunk) * per + e];
                } else {
                    v = ds->x[i * per + e];
                }
                g = nmz__norm_group_of(net, (int64_t)e);
                sum[g] += v;
                sq[g] += v * v;
                cnt[g] += 1.0;
                if (v < mn[g]) mn[g] = v;
                if (v > mx[g]) mx[g] = v;
            }
        free(buf);
    }
    if ((s = nmz__norm_alloc(net, groups)) != NMZ_OK) goto out;
    for (g = 0; g < groups; g++) {
        if (net->norm == NMZ_NORM_MINMAX) {
            double range = mx[g] - mn[g];
            net->norm_offset[g] = (float)mn[g];
            net->norm_scale[g] = range > 1e-12 ? (float)(1.0 / range) : 1.0f;
        } else {
            double mean = sum[g] / cnt[g], var = sq[g] / cnt[g] - mean * mean;
            net->norm_offset[g] = (float)mean;
            net->norm_scale[g] = var > 1e-24 ? (float)(1.0 / sqrt(var)) : 1.0f;
        }
    }
    net->norm_fitted = 1;
    net->norm_ver++;
    net->have_forward = net->have_grads = 0;
    s = NMZ_OK;
out:
    free(sum);
    free(sq);
    free(mn);
    free(mx);
    free(cnt);
    return s;
}

nmz_norm nmz_net_normalization(const nmz_net *net, int *fitted, int64_t *groups, const float **offset,
                               const float **scale) {
    if (fitted) *fitted = net ? net->norm_fitted : 0;
    if (groups) *groups = net ? net->norm_groups : 0;
    if (offset) *offset = net && net->norm_fitted ? net->norm_offset : NULL;
    if (scale) *scale = net && net->norm_fitted ? net->norm_scale : NULL;
    return net ? net->norm : NMZ_NORM_NONE;
}
