/* predict.c — the outputs of many samples, and permutation importance.
 *
 * Batch prediction runs the net in evaluation mode over chunks of rows,
 * with the loss's output links,
 * (the evaluation's chunk size), so a file of a million rows is a few
 * thousand forward passes instead of a million.
 *
 * Permutation importance (Breiman 2001; Fisher, Rudin & Dominici 2019):
 * a group of inputs matters as much as the loss grows when its values are
 * shuffled between the samples, which keeps their distribution and breaks
 * their link to the target. The group's columns are shuffled together, so
 * a group's own structure (a feature over a window, a candle's OHLC) is
 * kept. Each group is permuted `repeats` times; the interval is the mean
 * ± t(0.975, repeats − 1) · sd / √repeats. */
#include "internal.h"

#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

nmz_status nmz_net_predict_batch(nmz_net *net, const float *x, int64_t n, float *y) {
    nmz_tensor in = NMZ_TENSOR_EMPTY;
    int64_t shape[NMZ_MAX_RANK + 1], start, chunk = 256, n_in, n_out;
    int i;
    nmz_status s = NMZ_OK;
    if (!net || !x || !y || n < 0) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    if ((s = nmz_net_build(net)) != NMZ_OK) return s;
    if (nmz_net_is_sequence(net))
        return nmz__fail(NMZ_ERR_UNSUPPORTED, "batch prediction takes fixed-size samples; a text model generates");
    n_in = nmz_net_input_size(net);
    n_out = nmz_net_output_size(net);
    for (start = 0; start < n && s == NMZ_OK; start += chunk) {
        int64_t b = n - start < chunk ? n - start : chunk;
        const nmz_tensor *out;
        shape[0] = b;
        for (i = 0; i < net->in_rank; i++) shape[i + 1] = net->in_shape[i];
        if ((s = nmz_tensor_reshape(&in, net->in_rank + 1, shape)) != NMZ_OK) break;
        memcpy(nmz__hw(&in), x + (size_t)(start * n_in), (size_t)(b * n_in) * sizeof(float));
        if ((s = nmz_net_forward(net, &in, &out)) != NMZ_OK) break;
        /* the predictions: the loss's links (probabilities, standard deviations) on every row of the output, as
         * nmz_net_predict (a sample's output may have several: a dense layer on [H, W] gives [H, units]) */
        if ((s = nmz_net_output_links(net, (size_t)(out->size / nmz__net_out_cols(net)), nmz__hr(out),
                                      y + (size_t)(start * n_out))) != NMZ_OK)
            break;
    }
    nmz_tensor_free(&in);
    return s;
}

/* ------------------------------------------------------------ importance */

nmz_importance_opts nmz_importance_defaults(void) {
    nmz_importance_opts o;
    o.repeats = 5;
    o.seed = 1;
    o.limit = 0;
    o.on_pass = NULL;
    o.user = NULL;
    o.sample = 0;
    o.on_group = NULL;
    return o;
}

void nmz_importance_free(nmz_importance *imp) {
    int g;
    if (!imp) return;
    for (g = 0; imp->names && g < imp->n_groups; g++) free(imp->names[g]);
    free(imp->names);
    free(imp->size);
    free(imp->delta);
    free(imp->ci);
    free(imp->weight);
    free(imp->seeds);
    free(imp->repeat_delta);
    free(imp->target_base);
    free(imp->target_delta);
    free(imp->target_ci);
    free(imp);
}

/* [T, F] samples: T and F; flat: T = 1, F = inputs */
static void sample_tf(const nmz_dataset *ds, int64_t *T, int64_t *F) {
    if (ds->sample_rank == 2 && ds->sample_shape[0] * ds->sample_shape[1] == ds->n_inputs) {
        *T = ds->sample_shape[0];
        *F = ds->sample_shape[1];
    } else {
        *T = 1;
        *F = ds->n_inputs;
    }
}

static const char *feature_name(const nmz_dataset *ds, int64_t f, char *buf, size_t n) {
    if (ds->input_names && f < ds->n_input_names) return ds->input_names[f];
    snprintf(buf, n, "x%" PRId64, f);
    return buf;
}

/* a name added to the list, which takes it (malloc'd; NULL: there was no memory for it) */
static nmz_status add_own(char ***names, int *n, int *cap, char *own) {
    if (own && *n == *cap) {
        int nc = *cap ? (*cap > INT_MAX / 2 ? INT_MAX : *cap * 2) : 16;
        char **q = nc > *cap && (size_t)nc <= SIZE_MAX / sizeof *q ? realloc(*names, (size_t)nc * sizeof *q) : NULL;
        if (!q) {
            free(own);
            own = NULL;
        } else {
            *names = q;
            *cap = nc;
        }
    }
    if (!own) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    (*names)[(*n)++] = own;
    return NMZ_OK;
}

static nmz_status add_name(char ***names, int *n, int *cap, const char *s) { return add_own(names, n, cap, nmz__strdup(s)); }

static int64_t find_feature(const nmz_dataset *ds, int64_t F, const char *s, size_t len) {
    int64_t f;
    char buf[24];
    for (f = 0; f < F; f++) {
        const char *nm = feature_name(ds, f, buf, sizeof buf);
        if (strlen(nm) == len && !memcmp(nm, s, len)) return f;
    }
    return -1;
}

/* "NAME=COLS;NAME=COLS" (also one group per line): every group's inputs,
 * sorted and without repeats, as start[g] .. start[g + 1] in members; an
 * input may be in several groups; a group without inputs is an error */
static nmz_status parse_named(const nmz_dataset *ds, const char *spec, int64_t T, int64_t F, char ***names_out,
                              int *n_out, int64_t **start_out, int64_t **members_out) {
    const char *p = spec;
    char **nm = NULL, *buf = NULL; /* (the group's name, in nm) */
    int n = 0, cap = 0, *mark = NULL;
    int64_t *start = NULL, *mem = NULL, n_mem = 0, cap_mem = 0, e;
    nmz_status s = NMZ_OK;
    if (!(mark = calloc((size_t)ds->n_inputs + 1, sizeof *mark)) || !(start = malloc(sizeof *start))) {
        free(mark);
        return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    }
    start[0] = 0;
    while (*p && s == NMZ_OK) {
        const char *semi = p, *eq, *q, *end;
        size_t len;
        int64_t first = n_mem, cnt, *ns;
        while (*semi && *semi != ';' && *semi != '\n') semi++;
        len = (size_t)(semi - p);
        end = p + len;
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\r')) p++; /* blank lines and spaces around a group */
        while (end > p && (end[-1] == ' ' || end[-1] == '\t' || end[-1] == '\r')) end--;
        if (p == end || *p == '#') { /* nothing, or a comment line */
            p = *semi ? semi + 1 : semi;
            continue;
        }
        len = (size_t)(end - p);
        eq = memchr(p, '=', len);
        if (!eq || eq == p) {
            s = nmz__fail(NMZ_ERR_ARG, "--groups: '%.*s' is not NAME=COLUMNS (groups are separated by ';' or lines)",
                          len > INT_MAX ? INT_MAX : (int)len, p);
            break;
        }
        {
            const char *ne = eq;
            char *own;
            while (ne > p && (ne[-1] == ' ' || ne[-1] == '\t')) ne--;
            if ((own = malloc((size_t)(ne - p) + 1)) != NULL) {
                memcpy(own, p, (size_t)(ne - p));
                own[ne - p] = '\0';
            }
            if ((s = add_own(&nm, &n, &cap, own)) != NMZ_OK) break;
            buf = nm[n - 1];
        }
        for (q = eq + 1; q < end && s == NMZ_OK;) {
            const char *c = memchr(q, ',', (size_t)(end - q));
            size_t il = c ? (size_t)(c - q) : (size_t)(end - q);
            char *item, *x;
            int64_t a, b, f, t;
            while (il && (*q == ' ' || *q == '\t')) q++, il--;
            while (il && (q[il - 1] == ' ' || q[il - 1] == '\t')) il--;
            if (!il) {
                s = nmz__fail(NMZ_ERR_ARG, "--groups: an empty item in group '%s'", buf);
                break;
            }
            if (!(item = malloc(il + 1))) {
                s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
                break;
            }
            memcpy(item, q, il);
            item[il] = '\0';
            a = strtoll(item, &x, 10);
            if (x != item && *x == '\0') {
                b = a;
            } else if (x != item && *x == '-' && (b = strtoll(x + 1, &x, 10), *x == '\0')) {
                /* A-B */
            } else if ((f = find_feature(ds, F, item, il)) >= 0) { /* a feature: every time step */
                a = 1;
                b = 0;
                for (t = 0; t < T; t++) mark[t * F + f] = n;
            } else {
                s = nmz__fail(NMZ_ERR_ARG, "--groups: no input named '%s'", item);
                free(item);
                break;
            }
            if (b >= a && (a < 0 || b >= ds->n_inputs)) {
                s = nmz__fail(NMZ_ERR_ARG, "--groups: inputs %s are out of range (0..%" PRId64 ")", item,
                              ds->n_inputs - 1);
                free(item);
                break;
            }
            free(item);
            for (; a <= b; a++) mark[a] = n; /* group n - 1 + 1: marks are 1-based */
            q = c ? c + 1 : end;
        }
        if (s != NMZ_OK) break;
        for (e = 0, cnt = 0; e < ds->n_inputs; e++) cnt += mark[e] == n;
        if (!cnt) {
            s = nmz__fail(NMZ_ERR_ARG, "--groups: group '%s' has no inputs", buf);
            break;
        }
        if (n_mem + cnt > cap_mem) {
            int64_t nc = cap_mem ? cap_mem : 1024, *nmm;
            while (nc < n_mem + cnt) nc *= 2;
            if (!(nmm = realloc(mem, (size_t)nc * sizeof *nmm))) {
                s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
                break;
            }
            mem = nmm;
            cap_mem = nc;
        }
        for (e = 0; e < ds->n_inputs; e++)
            if (mark[e] == n) mem[n_mem++] = e;
        if (!(ns = realloc(start, (size_t)(n + 1) * sizeof *ns))) {
            s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
            break;
        }
        start = ns;
        start[n - 1] = first;
        start[n] = n_mem;
        p = *semi ? semi + 1 : semi;
    }
    if (s == NMZ_OK && n == 0) s = nmz__fail(NMZ_ERR_ARG, "--groups: no groups");
    free(mark);
    if (s != NMZ_OK) {
        for (e = 0; e < (int64_t)n; e++) free(nm[e]);
        free(nm);
        free(start);
        free(mem);
        return s;
    }
    *names_out = nm;
    *n_out = n;
    *start_out = start;
    *members_out = mem ? mem : malloc(1);
    return *members_out ? NMZ_OK : nmz__fail(NMZ_ERR_NOMEM, "out of memory");
}

nmz_status nmz_importance_groups(const nmz_dataset *ds, const char *spec, int **group_of, char ***names,
                                 int *n_groups) {
    int64_t T, F, e;
    int n = 0, cap = 0, *go; /* (a group's number is an int: past INT_MAX groups add_own fails, before any is used) */
    char **nm = NULL, fb[24];
    nmz_status s = NMZ_OK;
    if (!ds || !group_of || !names || !n_groups) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    sample_tf(ds, &T, &F);
    go = malloc((size_t)ds->n_inputs * sizeof *go + 1);
    if (!go) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    if (!spec || !*spec || !strcmp(spec, "inputs")) {
        for (e = 0; e < ds->n_inputs && s == NMZ_OK; e++) {
            int64_t t = e / F, f = e % F;
            go[e] = (int)e; /* (e < INT_MAX here: add_own fails at that many groups) */
            if (T > 1)
                s = add_own(&nm, &n, &cap, nmz__aprintf("%s@%" PRId64, feature_name(ds, f, fb, sizeof fb), T - 1 - t));
            else s = add_name(&nm, &n, &cap, feature_name(ds, f, fb, sizeof fb));
        }
    } else if (!strcmp(spec, "features")) {
        for (e = 0; e < ds->n_inputs; e++) go[e] = (int)(e % F); /* (F groups: more than an int fail below) */
        for (e = 0; e < F && s == NMZ_OK; e++) s = add_name(&nm, &n, &cap, feature_name(ds, e, fb, sizeof fb));
    } else if (!strncmp(spec, "ages", 4) && (spec[4] == '\0' || spec[4] == ':')) {
        int64_t per = 1;
        if (spec[4] == ':') {
            char *end;
            long long v = strtoll(spec + 5, &end, 10);
            if (end == spec + 5 || *end || v < 1 || v > T) {
                free(go);
                return nmz__fail(NMZ_ERR_ARG, "ages:N needs 1 <= N <= %" PRId64 " (the window)", T);
            }
            per = (int64_t)v;
        }
        if (T < 2) {
            free(go);
            return nmz__fail(NMZ_ERR_ARG, "ages groups need [time, features] samples (windows)");
        }
        for (e = 0; e < ds->n_inputs; e++) go[e] = (int)((T - 1 - e / F) / per); /* (T / per groups: as above) */
        for (e = 0; e * per < T && s == NMZ_OK; e++) {
            int64_t hi = (e + 1) * per - 1 < T - 1 ? (e + 1) * per - 1 : T - 1;
            if (per == 1) s = add_own(&nm, &n, &cap, nmz__aprintf("age %" PRId64, e));
            else s = add_own(&nm, &n, &cap, nmz__aprintf("ages %" PRId64 "-%" PRId64, e * per, hi));
        }
    } else { /* NAME=COLS;NAME=COLS: an input in one group only here (nmz_importance_set_parse allows overlaps) */
        int64_t *gs = NULL, *gm = NULL, k;
        int g;
        free(go);
        go = NULL;
        if ((s = parse_named(ds, spec, T, F, &nm, &n, &gs, &gm)) != NMZ_OK) return s;
        if (!(go = malloc((size_t)ds->n_inputs * sizeof *go + 1))) s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        for (e = 0; go && e < ds->n_inputs; e++) go[e] = -1;
        for (g = 0; go && g < n && s == NMZ_OK; g++)
            for (k = gs[g]; k < gs[g + 1]; k++) {
                if (go[gm[k]] >= 0) {
                    s = nmz__fail(NMZ_ERR_ARG,
                                  "--groups: input %" PRId64 " is in groups '%s' and '%s' (here an input is in one "
                                  "group; nmz_importance_set_parse permutes overlapping groups each on its own)", gm[k],
                                  nm[go[gm[k]]], nm[g]);
                    break;
                }
                go[gm[k]] = g;
            }
        free(gs);
        free(gm);
        if (s != NMZ_OK) {
            for (e = 0; e < (int64_t)n; e++) free(nm[e]);
            free(nm);
            free(go);
            return s;
        }
    }
    if (s == NMZ_OK && n == 0) s = nmz__fail(NMZ_ERR_ARG, "--groups: no groups");
    if (s != NMZ_OK) {
        for (e = 0; e < (int64_t)n; e++) free(nm[e]);
        free(nm);
        free(go);
        return s;
    }
    *group_of = go;
    *names = nm;
    *n_groups = n;
    return NMZ_OK;
}

/* t(0.975, df) for small df, then the normal's 1.96 */
static double t975(int df) {
    static const double t[] = {0, 12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
                               2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
                               2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042};
    if (df < 1) return NAN;
    return df <= 30 ? t[df] : 1.96;
}

/* the first layer's weights for input value e: their squared norm, or -1 */
static int first_weights(nmz_net *net, const nmz_dataset *ds, double *w2) {
    nmz_layer *l = NULL;
    int64_t T, F;
    int i;
    sample_tf(ds, &T, &F);
    for (i = 0; i < nmz_net_layer_count(net); i++) { /* past shape-only layers */
        l = nmz_net_layer(net, i);
        if (strcmp(nmz_layer_type(l), "flatten")) break;
    }
    if (!l) return 0;
    for (i = 0; i < nmz_layer_param_count(l); i++) {
        const char *nm = nmz_layer_param_name(l, i);
        const nmz_tensor *W = nmz_layer_param_value(l, i);
        const float *d = W ? nmz__hr(W) : NULL;
        size_t e, k;
        if (!d) continue;
        if ((!strcmp(nm, "W") && W->rank == 2 && W->shape[0] == ds->n_inputs) || /* dense on every input */
            (!strcmp(nm, "W_x") && W->rank == 2 && W->shape[0] == F)) {          /* recurrent: per feature */
            const int64_t rows = W->shape[0];
            const size_t cols = (size_t)W->shape[1];
            for (e = 0; e < (size_t)ds->n_inputs; e++) {
                size_t r = rows == ds->n_inputs ? e : e % (size_t)F;
                double sum = 0.0;
                for (k = 0; k < cols; k++) sum += (double)d[r * cols + k] * d[r * cols + k];
                w2[e] = sum;
            }
            return 1;
        }
        if (!strcmp(nm, "W") && W->rank == 4 && ds->sample_rank == 3 && W->shape[1] == ds->sample_shape[0]) {
            /* conv2d [F, C, kh, kw]: an input value's channel */
            const int64_t C = W->shape[1], per = W->shape[2] * W->shape[3];
            int64_t f, c;
            size_t plane = (size_t)ds->sample_shape[1] * (size_t)ds->sample_shape[2];
            double *cw = calloc((size_t)C, sizeof *cw);
            if (!cw) return 0;
            for (f = 0; f < W->shape[0]; f++)
                for (c = 0; c < C; c++)
                    for (k = 0; k < (size_t)per; k++) {
                        double v = d[(size_t)(f * C + c) * (size_t)per + k];
                        cw[c] += v * v;
                    }
            for (e = 0; e < (size_t)ds->n_inputs; e++) w2[e] = cw[e / plane];
            free(cw);
            return 1;
        }
    }
    return 0;
}

/* the smallest and largest standard deviation of the inputs as the first layer sees them: every input's sums
 * over the rows in order, a chunk of rows at a time (a lazy dataset's windows cut now) */
static nmz_status input_spread(const nmz_net *net, const nmz_dataset *ds, int64_t n_in, nmz_norm kind, int fitted,
                               const float *sc, double *lo, double *hi) {
    double *mm = calloc((size_t)n_in, sizeof *mm), *vv = calloc((size_t)n_in, sizeof *vv);
    float *rows = malloc((size_t)256 * (size_t)n_in * sizeof *rows + 1);
    int64_t at, rr, i;
    int pass;
    nmz_status s = NMZ_OK;
    if (!mm || !vv || !rows) {
        free(mm);
        free(vv);
        free(rows);
        return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    }
    for (pass = 0; pass < 2 && s == NMZ_OK; pass++)
        for (at = 0; at < ds->n_samples && s == NMZ_OK; at += 256) {
            int64_t b = ds->n_samples - at < 256 ? ds->n_samples - at : 256;
            if ((s = nmz__dataset_rows(ds, NULL, at, b, rows)) != NMZ_OK) break;
            for (rr = 0; rr < b; rr++)
                for (i = 0; i < n_in; i++) {
                    double xv = rows[(size_t)(rr * n_in + i)];
                    if (pass == 0) mm[i] += xv;
                    else vv[i] += (xv - mm[i]) * (xv - mm[i]);
                }
            if (pass == 0 && at + b >= ds->n_samples)
                for (i = 0; i < n_in; i++) mm[i] /= (double)ds->n_samples;
        }
    for (i = 0; i < n_in && s == NMZ_OK; i++) {
        double f = 1.0, v;
        if (kind != NMZ_NORM_NONE && fitted && sc) f = sc[nmz__norm_group_of(net, i)];
        v = sqrt(vv[i] / (double)ds->n_samples) * fabs(f);
        if (v > 0.0 && v < *lo) *lo = v;
        if (v > *hi) *hi = v;
    }
    free(mm);
    free(vv);
    free(rows);
    return s;
}

nmz_status nmz_net_importance(nmz_net *net, const nmz_dataset *dsp, const int *group_of, char *const *names,
                              int n_groups, const nmz_importance_opts *op, nmz_importance **out) {
    nmz_importance_opts o = op ? *op : nmz_importance_defaults();
    nmz_importance *imp = NULL;
    nmz_dataset ds;
    float *x = NULL, *saved = NULL;
    double *w2 = NULL, *sum = NULL, *sq = NULL;
    nmz__wsrc view;
    int lazy;
    int64_t *perm = NULL, *cols = NULL, i, k, n_in;
    int g, r;
    nmz_rng rng;
    nmz_status s = NMZ_OK;
    if (!net || !dsp || !group_of || !out || n_groups < 1) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    *out = NULL;
    if (o.repeats < 1) return nmz__fail(NMZ_ERR_ARG, "repeats must be >= 1");
    ds = *dsp;
    if (o.limit > 0 && o.limit < ds.n_samples) ds.n_samples = o.limit;
    if (ds.n_samples < 2) return nmz__fail(NMZ_ERR_ARG, "permutation importance needs at least 2 samples");
    if (ds.time_steps > 0) return nmz__fail(NMZ_ERR_UNSUPPORTED, "permutation importance is for numeric inputs, not text");
    n_in = ds.n_inputs;
    imp = calloc(1, sizeof *imp);
    lazy = ds.lazy != NULL; /* lazy windows: no copy of the inputs; the permutation is the view's */
    x = malloc(lazy ? 1 : (size_t)ds.n_samples * (size_t)n_in * sizeof *x + 1);
    saved = malloc(lazy ? (size_t)n_in + 1 : (size_t)ds.n_samples * (size_t)n_in * sizeof *saved + 1);
    w2 = malloc((size_t)n_in * sizeof *w2 + 1);
    perm = malloc((size_t)ds.n_samples * sizeof *perm);
    cols = malloc((size_t)n_in * sizeof *cols + 1);
    sum = calloc((size_t)n_groups, sizeof *sum);
    sq = calloc((size_t)n_groups, sizeof *sq);
    if (!imp || !x || !saved || !w2 || !perm || !cols || !sum || !sq) {
        s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        goto done;
    }
    imp->n_groups = n_groups;
    imp->repeats = o.repeats;
    imp->samples = ds.n_samples;
    imp->names = calloc((size_t)n_groups, sizeof *imp->names);
    imp->size = calloc((size_t)n_groups, sizeof *imp->size);
    imp->delta = malloc((size_t)n_groups * sizeof *imp->delta);
    imp->ci = malloc((size_t)n_groups * sizeof *imp->ci);
    imp->weight = malloc((size_t)n_groups * sizeof *imp->weight);
    if (!imp->names || !imp->size || !imp->delta || !imp->ci || !imp->weight) {
        s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        goto done;
    }
    for (g = 0; g < n_groups; g++) {
        char nb[24];
        snprintf(nb, sizeof nb, "group %d", g + 1);
        if (!(imp->names[g] = nmz__strdup(names && names[g] ? names[g] : nb))) {
            s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
            goto done;
        }
    }
    for (i = 0; i < n_in; i++)
        if (group_of[i] >= n_groups) {
            s = nmz__fail(NMZ_ERR_ARG, "input %" PRId64 " is in group %d of %d", i, group_of[i], n_groups);
            goto done;
        } else if (group_of[i] >= 0) {
            imp->size[group_of[i]]++;
        }
    if (lazy) { /* the series' own view: perm and pmask set for each pass (saved holds the mask) */
        view = *(const nmz__wsrc *)dsp->lazy;
        view.owned = 0;
        view.perm = NULL;
        view.pmask = (const unsigned char *)saved;
        memset(saved, 0, (size_t)n_in);
        ds.lazy = &view;
    } else {
        memcpy(x, dsp->x, (size_t)ds.n_samples * (size_t)n_in * sizeof *x);
        ds.x = x;
    }
    if ((s = nmz_net_evaluate(net, &ds, &imp->base_loss, NULL)) != NMZ_OK) goto done;
    nmz_rng_seed(&rng, o.seed, 0x1a2bu);
    for (g = 0; g < n_groups; g++) {
        int64_t nc = 0;
        for (i = 0; i < n_in; i++)
            if (group_of[i] == g) cols[nc++] = i;
        if (!nc) {
            imp->delta[g] = imp->ci[g] = NAN;
            continue;
        }
        for (r = 0; r < o.repeats; r++) {
            double L = 0.0;
            for (i = 0; i < ds.n_samples; i++) perm[i] = i;
            for (i = ds.n_samples - 1; i > 0; i--) {
                int64_t j = nmz__rng_index(&rng, i + 1), t = perm[i];
                perm[i] = perm[j];
                perm[j] = t;
            }
            if (lazy) { /* the same values: row i's group columns from row perm[i] */
                for (k = 0; k < nc; k++) ((unsigned char *)saved)[cols[k]] = 1;
                view.perm = perm;
                s = nmz_net_evaluate(net, &ds, &L, NULL);
                view.perm = NULL;
                for (k = 0; k < nc; k++) ((unsigned char *)saved)[cols[k]] = 0;
            } else {
                for (i = 0; i < ds.n_samples; i++) /* the group's columns, in the new row order */
                    for (k = 0; k < nc; k++) saved[i * nc + k] = x[perm[i] * n_in + cols[k]];
                for (i = 0; i < ds.n_samples; i++)
                    for (k = 0; k < nc; k++) {
                        float t = x[i * n_in + cols[k]];
                        x[i * n_in + cols[k]] = saved[i * nc + k];
                        saved[i * nc + k] = t; /* the original, to put back */
                    }
                s = nmz_net_evaluate(net, &ds, &L, NULL);
                for (i = 0; i < ds.n_samples; i++)
                    for (k = 0; k < nc; k++) x[i * n_in + cols[k]] = saved[i * nc + k];
            }
            if (s != NMZ_OK) goto done;
            sum[g] += L - imp->base_loss;
            sq[g] += (L - imp->base_loss) * (L - imp->base_loss);
        }
        imp->delta[g] = sum[g] / o.repeats;
        if (o.repeats > 1) {
            double var = (sq[g] - sum[g] * sum[g] / o.repeats) / (o.repeats - 1);
            imp->ci[g] = t975(o.repeats - 1) * sqrt(var > 0.0 ? var : 0.0) / sqrt((double)o.repeats);
        } else {
            imp->ci[g] = NAN;
        }
    }
    /* the first layer's weights, and how comparable the inputs' scales are */
    {
        int known = first_weights(net, &ds, w2), fitted = 0;
        int64_t ng = 0;
        const float *off = NULL, *sc = NULL;
        double lo = HUGE_VAL, hi = 0.0;
        nmz_norm kind = nmz_net_normalization(net, &fitted, &ng, &off, &sc);
        for (g = 0; g < n_groups; g++) {
            double t = 0.0;
            int64_t c = 0;
            for (i = 0; known && i < n_in; i++)
                if (group_of[i] == g) {
                    t += w2[i];
                    c++;
                }
            imp->weight[g] = known && c ? sqrt(t / (double)c) : NAN;
        }
        if ((s = input_spread(net, &ds, n_in, kind, fitted, sc, &lo, &hi)) != NMZ_OK) goto done;
        imp->scale_ratio = lo < HUGE_VAL && lo > 0.0 ? hi / lo : NAN;
    }
done:
    if (s == NMZ_OK) *out = imp;
    else nmz_importance_free(imp);
    free(x);
    free(saved);
    free(w2);
    free(perm);
    free(cols);
    free(sum);
    free(sq);
    return s;
}

/* ------------------------------------------- importance sets */

void nmz_importance_set_free(nmz_importance_set *set) {
    int g;
    if (!set) return;
    for (g = 0; set->names && g < set->n_groups; g++) free(set->names[g]);
    free(set->names);
    free(set->start);
    free(set->members);
    free(set);
}

nmz_status nmz_importance_set_parse(const nmz_dataset *ds, const char *spec, nmz_importance_set **out) {
    nmz_importance_set *set;
    int64_t T, F, e;
    int *go = NULL, n = 0, g;
    char **nm = NULL;
    const char *p = spec;
    nmz_status s;
    if (!ds || !out) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    *out = NULL;
    if (!(set = calloc(1, sizeof *set))) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    sample_tf(ds, &T, &F);
    while (p && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) p++;
    if (p && *p && strcmp(p, "inputs") && strcmp(p, "features") && !(!strncmp(p, "ages", 4) && (p[4] == '\0' || p[4] == ':'))) {
        s = parse_named(ds, p, T, F, &set->names, &set->n_groups, &set->start, &set->members);
        if (s != NMZ_OK) {
            free(set);
            return s;
        }
        *out = set;
        return NMZ_OK;
    }
    if ((s = nmz_importance_groups(ds, p, &go, &nm, &n)) != NMZ_OK) {
        free(set);
        return s;
    }
    set->n_groups = n;
    set->names = nm;
    set->start = calloc((size_t)n + 1, sizeof *set->start);
    set->members = malloc((size_t)ds->n_inputs * sizeof *set->members + 1);
    if (!set->start || !set->members) {
        free(go);
        nmz_importance_set_free(set);
        return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    }
    for (e = 0; e < ds->n_inputs; e++)
        if (go[e] >= 0) set->start[go[e] + 1]++;
    for (g = 0; g < n; g++) set->start[g + 1] += set->start[g];
    {
        int64_t *at = malloc((size_t)n * sizeof *at + 1);
        if (!at) {
            free(go);
            nmz_importance_set_free(set);
            return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        }
        for (g = 0; g < n; g++) at[g] = set->start[g];
        for (e = 0; e < ds->n_inputs; e++)
            if (go[e] >= 0) set->members[at[go[e]]++] = e;
        free(at);
    }
    free(go);
    for (g = 0; g < n; g++)
        if (set->start[g + 1] == set->start[g]) {
            s = nmz__fail(NMZ_ERR_ARG, "--groups: group '%s' has no inputs", set->names[g]);
            nmz_importance_set_free(set);
            return s;
        }
    *out = set;
    return NMZ_OK;
}

/* each target's own loss term over rows of raw outputs y [rows × out cols]
 * and targets t [rows × target cols], added to acc (its head's weight
 * included, so the terms add up to the loss) */
static void target_terms(const nmz_net *net, size_t rows, const float *y, const float *t, double *acc) {
    int64_t cols = nmz__net_out_cols(net), tcols = nmz__net_target_cols(net), k;
    int h;
    size_t r;
    if (!NMZ__HOST_LOSS(net->loss)) {
        for (r = 0; r < rows; r++) {
            const float *yr = y + r * (size_t)cols, *tr = t + r * (size_t)tcols;
            if (net->loss == NMZ_LOSS_CROSS_ENTROPY) {
                for (k = 0; k < cols; k++)
                    if (tr[k] != 0.0f) acc[k] -= tr[k] * log(fmax((double)yr[k], 1e-300));
            } else {
                for (k = 0; k < cols; k++) {
                    double e = (double)yr[k] - tr[k];
                    acc[k] += 0.5 * e * e;
                }
            }
        }
        return;
    }
    for (h = 0; h < net->n_heads; h++) {
        const nmz_loss_head *hd = &net->heads[h];
        double w = hd->weight;
        int64_t c = hd->count;
        for (r = 0; r < rows; r++) {
            const float *yr = y + r * (size_t)cols + hd->first, *tr = t + r * (size_t)tcols + hd->target_first;
            double *a = acc + hd->target_first;
            switch (hd->kind) {
            case NMZ_HEAD_MSE:
                for (k = 0; k < c; k++) {
                    double e = (double)yr[k] - tr[k];
                    a[k] += w * 0.5 * e * e;
                }
                break;
            case NMZ_HEAD_HUBER:
                for (k = 0; k < c; k++) {
                    double e = (double)yr[k] - tr[k], ab = fabs(e), d = hd->delta;
                    a[k] += w * (ab <= d ? 0.5 * e * e : d * (ab - 0.5 * d));
                }
                break;
            case NMZ_HEAD_BCE:
                for (k = 0; k < c; k++) {
                    double z = yr[k];
                    a[k] += w * ((z > 0 ? z : 0.0) - z * tr[k] + log1p(exp(-fabs(z))));
                }
                break;
            case NMZ_HEAD_CE: {
                double mx = yr[0], sum = 0.0, lse;
                for (k = 1; k < c; k++)
                    if (yr[k] > mx) mx = yr[k];
                for (k = 0; k < c; k++) sum += exp((double)yr[k] - mx);
                lse = mx + log(sum);
                for (k = 0; k < c; k++)
                    if (tr[k] != 0.0f) a[k] -= w * tr[k] * ((double)yr[k] - lse);
                break;
            }
            case NMZ_HEAD_GAUSS: {
                int64_t K = c / 2;
                for (k = 0; k < K; k++) {
                    double sv = yr[K + k], iv, e = (double)tr[k] - yr[k];
                    sv = sv < NMZ_GAUSS_LOGVAR_MIN ? NMZ_GAUSS_LOGVAR_MIN : sv > NMZ_GAUSS_LOGVAR_MAX ? NMZ_GAUSS_LOGVAR_MAX : sv;
                    iv = exp(-sv);
                    a[k] += w * 0.5 * (sv + e * e * iv);
                }
                break;
            }
            default:
                break;
            }
        }
    }
}

/* the loss over ds (rows of x), each target's term in terms[tcols]; *total their sum */
static nmz_status loss_terms(nmz_net *net, const nmz_dataset *ds, const float *x, double *terms, int64_t tcols,
                             double *total) {
    nmz_tensor in = NMZ_TENSOR_EMPTY;
    int64_t shape[NMZ_MAX_RANK + 1], k, start, chunk = 256, n_in = ds->n_inputs, n = ds->n_samples;
    int i;
    nmz_status s = NMZ_OK;
    for (k = 0; k < tcols; k++) terms[k] = 0.0;
    for (start = 0; start < n && s == NMZ_OK; start += chunk) {
        int64_t b = n - start < chunk ? n - start : chunk;
        const nmz_tensor *out;
        shape[0] = b;
        for (i = 0; i < net->in_rank; i++) shape[i + 1] = net->in_shape[i];
        if ((s = nmz_tensor_reshape(&in, net->in_rank + 1, shape)) != NMZ_OK) break;
        if (x) memcpy(nmz__hw(&in), x + (size_t)(start * n_in), (size_t)(b * n_in) * sizeof(float));
        else if ((s = nmz__dataset_rows(ds, NULL, start, b, nmz__hw(&in))) != NMZ_OK) break; /* lazy */
        if ((s = nmz_net_forward(net, &in, &out)) != NMZ_OK) break;
        target_terms(net, (size_t)b, nmz__hr(out), ds->y + (size_t)(start * tcols), terms);
    }
    nmz_tensor_free(&in);
    *total = 0.0;
    for (k = 0; k < tcols; k++) {
        terms[k] /= (double)n;
        *total += terms[k];
    }
    return s;
}

nmz_status nmz_net_importance_set(nmz_net *net, const nmz_dataset *dsp, const nmz_importance_set *set,
                                  const nmz_importance_opts *op, nmz_importance **out) {
    nmz_importance_opts o = op ? *op : nmz_importance_defaults();
    nmz_importance *imp = NULL;
    nmz_dataset ds;
    float *x = NULL, *saved = NULL, *xsub = NULL, *ysub = NULL;
    double *w2 = NULL, *terms = NULL, *rt = NULL, *tsq = NULL;
    nmz__wsrc view;
    int lazy;
    int64_t *perm = NULL, i, k, n_in, tcols;
    int g, r, n_groups, done = 0, total_passes, finished = 0;
    nmz_status s = NMZ_OK;
    if (!net || !dsp || !set || !out || set->n_groups < 1) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    *out = NULL;
    if (o.repeats < 1) return nmz__fail(NMZ_ERR_ARG, "repeats must be >= 1");
    if ((s = nmz_net_build(net)) != NMZ_OK) return s;
    ds = *dsp;
    if (o.limit > 0 && o.limit < ds.n_samples) ds.n_samples = o.limit;
    if (ds.n_samples < 2) return nmz__fail(NMZ_ERR_ARG, "permutation importance needs at least 2 samples");
    if (ds.time_steps > 0 || nmz_net_is_sequence(net))
        return nmz__fail(NMZ_ERR_UNSUPPORTED, "permutation importance is for numeric inputs, not text");
    tcols = nmz__net_target_cols(net);
    if (!ds.y || ds.n_outputs != tcols || ds.n_inputs != nmz_net_input_size(net))
        return nmz__fail(NMZ_ERR_ARG,
                         "the data has %" PRId64 " inputs and %" PRId64 " targets; the model takes %" PRId64
                         " and reads %" PRId64,
                         ds.n_inputs, ds.n_outputs, nmz_net_input_size(net), tcols);
    n_in = ds.n_inputs;
    n_groups = set->n_groups;
    for (g = 0; g < n_groups; g++)
        for (k = set->start[g]; k < set->start[g + 1]; k++)
            if (set->members[k] < 0 || set->members[k] >= n_in)
                return nmz__fail(NMZ_ERR_ARG, "group %d names input %" PRId64 " of %" PRId64, g + 1, set->members[k],
                                 n_in);
    if (n_groups > 0 && o.repeats > (INT_MAX - 1) / n_groups) /* (the passes are counted in an int: on_pass) */
        return nmz__fail(NMZ_ERR_ARG, "%d groups x %d repeats: too many passes to count", n_groups, o.repeats);
    total_passes = 1 + n_groups * o.repeats;
    imp = calloc(1, sizeof *imp);
    if (o.sample > 0 && o.sample < ds.n_samples) { /* rows drawn at random, read into a copy */
        int64_t *idx = malloc((size_t)ds.n_samples * sizeof *idx), j;
        nmz_rng rs;
        if (!idx || !(xsub = malloc((size_t)o.sample * (size_t)n_in * sizeof *xsub + 1)) ||
            !(ysub = malloc((size_t)o.sample * (size_t)tcols * sizeof *ysub + 1))) {
            free(idx);
            s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
            goto done;
        }
        nmz_rng_seed(&rs, o.seed, 0x5a3bu);
        for (i = 0; i < ds.n_samples; i++) idx[i] = i;
        for (i = 0; i < o.sample; i++) { /* a partial Fisher-Yates: the first `sample` are the draw */
            j = i + nmz__rng_index(&rs, ds.n_samples - i);
            k = idx[i];
            idx[i] = idx[j];
            idx[j] = k;
        }
        for (i = 0; i < o.sample; i++) /* in file order: the draw, read front to back */
            for (j = i; j > 0 && idx[j - 1] > idx[j]; j--) {
                k = idx[j];
                idx[j] = idx[j - 1];
                idx[j - 1] = k;
            }
        s = nmz__dataset_rows(&ds, idx, 0, o.sample, xsub);
        for (i = 0; s == NMZ_OK && i < o.sample; i++)
            memcpy(ysub + (size_t)(i * tcols), ds.y + (size_t)(idx[i] * tcols), (size_t)tcols * sizeof *ysub);
        free(idx);
        if (s != NMZ_OK) goto done;
        ds.x = xsub;
        ds.y = ysub;
        ds.lazy = NULL;
        ds.n_samples = o.sample;
    }
    lazy = ds.lazy != NULL; /* lazy windows: no copy of the inputs; the permutation is the view's */
    x = malloc(lazy ? 1 : (size_t)ds.n_samples * (size_t)n_in * sizeof *x + 1);
    saved = malloc(lazy ? (size_t)n_in + 1 : (size_t)ds.n_samples * (size_t)n_in * sizeof *saved + 1);
    w2 = malloc((size_t)n_in * sizeof *w2 + 1);
    perm = malloc((size_t)ds.n_samples * sizeof *perm);
    terms = malloc((size_t)tcols * sizeof *terms + 1);
    rt = calloc((size_t)tcols + 1, sizeof *rt);  /* the group's term increases over its repeats */
    tsq = calloc((size_t)tcols + 1, sizeof *tsq); /* their squares */
    if (!imp || !x || !saved || !w2 || !perm || !terms || !rt || !tsq) {
        s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        goto done;
    }
    imp->n_groups = n_groups;
    imp->repeats = o.repeats;
    imp->samples = ds.n_samples;
    imp->n_targets = tcols;
    imp->names = calloc((size_t)n_groups, sizeof *imp->names);
    imp->size = calloc((size_t)n_groups, sizeof *imp->size);
    imp->delta = calloc((size_t)n_groups, sizeof *imp->delta);
    imp->ci = malloc((size_t)n_groups * sizeof *imp->ci);
    imp->weight = malloc((size_t)n_groups * sizeof *imp->weight);
    imp->seeds = malloc((size_t)o.repeats * sizeof *imp->seeds);
    imp->repeat_delta = calloc((size_t)n_groups * (size_t)o.repeats, sizeof *imp->repeat_delta);
    imp->target_base = calloc((size_t)tcols + 1, sizeof *imp->target_base);
    imp->target_delta = calloc((size_t)n_groups * (size_t)tcols + 1, sizeof *imp->target_delta);
    imp->target_ci = malloc((size_t)n_groups * (size_t)tcols * sizeof *imp->target_ci + 1);
    if (!imp->names || !imp->size || !imp->delta || !imp->ci || !imp->weight || !imp->seeds || !imp->repeat_delta ||
        !imp->target_base || !imp->target_delta || !imp->target_ci) {
        s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        goto done;
    }
    for (g = 0; g < n_groups; g++) {
        char nb[24];
        snprintf(nb, sizeof nb, "group %d", g + 1);
        if (!(imp->names[g] = nmz__strdup(set->names && set->names[g] ? set->names[g] : nb))) {
            s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
            goto done;
        }
        imp->size[g] = set->start[g + 1] - set->start[g];
    }
    if (lazy) { /* the series' own view: perm and pmask set for each pass (saved holds the mask) */
        view = *(const nmz__wsrc *)dsp->lazy;
        view.owned = 0;
        view.perm = NULL;
        view.pmask = (const unsigned char *)saved;
        memset(saved, 0, (size_t)n_in);
        ds.lazy = &view;
    } else {
        /* the rows (a sample's copy, or the data's) */
        memcpy(x, ds.x, (size_t)ds.n_samples * (size_t)n_in * sizeof *x);
        ds.x = x;
    }
    if ((s = loss_terms(net, &ds, lazy ? NULL : x, imp->target_base, tcols, &imp->base_loss)) != NMZ_OK) goto done;
    if (o.on_pass && o.on_pass(++done, total_passes, o.user)) {
        s = nmz__fail(NMZ_ERR_ARG, "stopped");
        goto done;
    }
    for (r = 0; r < o.repeats; r++) imp->seeds[r] = o.seed + (uint64_t)r; /* one row order per repeat, every group's */
    { /* the first layer's weights, and how comparable the inputs' scales are (as nmz_net_importance) */
        int known = first_weights(net, &ds, w2), fitted = 0;
        int64_t ng = 0;
        const float *off = NULL, *sc = NULL;
        double lo = HUGE_VAL, hi = 0.0;
        nmz_norm kind = nmz_net_normalization(net, &fitted, &ng, &off, &sc);
        for (g = 0; g < n_groups; g++) {
            double t = 0.0;
            int64_t c = set->start[g + 1] - set->start[g];
            for (k = set->start[g]; known && k < set->start[g + 1]; k++) t += w2[set->members[k]];
            imp->weight[g] = known && c ? sqrt(t / (double)c) : NAN;
        }
        if ((s = input_spread(net, &ds, n_in, kind, fitted, sc, &lo, &hi)) != NMZ_OK) goto done;
        imp->scale_ratio = lo < HUGE_VAL && lo > 0.0 ? hi / lo : NAN;
    }
    for (g = 0; g < n_groups && !imp->stopped; g++) { /* a group at a time, all its repeats: then it is final */
        const int64_t *cols = set->members + set->start[g];
        int64_t nc = set->start[g + 1] - set->start[g];
        double sum = 0.0, sq = 0.0;
        memset(rt, 0, (size_t)tcols * sizeof *rt);
        memset(tsq, 0, (size_t)tcols * sizeof *tsq);
        for (r = 0; r < o.repeats; r++) {
            nmz_rng rng;
            double L = 0.0, d;
            nmz_rng_seed(&rng, imp->seeds[r], 0x1a2bu); /* repeat r's row order, the same for every group */
            for (i = 0; i < ds.n_samples; i++) perm[i] = i;
            for (i = ds.n_samples - 1; i > 0; i--) {
                int64_t j = nmz__rng_index(&rng, i + 1), t = perm[i];
                perm[i] = perm[j];
                perm[j] = t;
            }
            if (lazy) { /* the same values: row i's group columns from row perm[i] */
                for (k = 0; k < nc; k++) ((unsigned char *)saved)[cols[k]] = 1;
                view.perm = perm;
                s = loss_terms(net, &ds, NULL, terms, tcols, &L);
                view.perm = NULL;
                for (k = 0; k < nc; k++) ((unsigned char *)saved)[cols[k]] = 0;
            } else {
                for (i = 0; i < ds.n_samples; i++) /* the group's columns, in the new row order */
                    for (k = 0; k < nc; k++) saved[i * nc + k] = x[perm[i] * n_in + cols[k]];
                for (i = 0; i < ds.n_samples; i++)
                    for (k = 0; k < nc; k++) {
                        float t = x[i * n_in + cols[k]];
                        x[i * n_in + cols[k]] = saved[i * nc + k];
                        saved[i * nc + k] = t; /* the original, to put back */
                    }
                s = loss_terms(net, &ds, x, terms, tcols, &L);
                for (i = 0; i < ds.n_samples; i++)
                    for (k = 0; k < nc; k++) x[i * n_in + cols[k]] = saved[i * nc + k];
            }
            if (s != NMZ_OK) goto done;
            d = L - imp->base_loss;
            imp->repeat_delta[(size_t)g * (size_t)o.repeats + (size_t)r] = d;
            sum += d;
            sq += d * d;
            for (k = 0; k < tcols; k++) {
                double t = terms[k] - imp->target_base[k];
                rt[k] += t;
                tsq[k] += t * t;
            }
            if (o.on_pass && o.on_pass(++done, total_passes, o.user) && done < total_passes) {
                imp->stopped = 1;
                if (r + 1 < o.repeats) break; /* mid-group: this group does not count */
            }
        }
        if (r < o.repeats) break;
        imp->delta[g] = sum / o.repeats;
        imp->ci[g] = o.repeats > 1 ? t975(o.repeats - 1) * sqrt(fmax((sq - sum * sum / o.repeats) / (o.repeats - 1), 0.0)) /
                                         sqrt((double)o.repeats)
                                   : NAN;
        for (k = 0; k < tcols; k++) {
            imp->target_delta[(size_t)g * (size_t)tcols + (size_t)k] = rt[k] / o.repeats;
            imp->target_ci[(size_t)g * (size_t)tcols + (size_t)k] =
                o.repeats > 1 ? t975(o.repeats - 1) * sqrt(fmax((tsq[k] - rt[k] * rt[k] / o.repeats) / (o.repeats - 1), 0.0)) /
                                    sqrt((double)o.repeats)
                              : NAN;
        }
        finished = g + 1;
        if (o.on_group) o.on_group(imp, g, o.user);
    }
    if (imp->stopped && finished < 1) {
        s = nmz__fail(NMZ_ERR_ARG, "stopped before a whole group");
        goto done;
    }
    for (g = finished; g < n_groups; g++) { /* stopped: the groups finished before it */
        free(imp->names[g]);
        imp->names[g] = NULL;
    }
    imp->n_groups = finished;
done:
    if (s == NMZ_OK) *out = imp;
    else nmz_importance_free(imp);
    free(x);
    free(saved);
    free(w2);
    free(perm);
    free(terms);
    free(rt);
    free(tsq);
    free(xsub); /* a sample's rows */
    free(ysub);
    return s;
}
