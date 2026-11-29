/* predict.c — the outputs of many samples, and permutation importance.
 *
 * Batch prediction runs the net in evaluation mode over chunks of rows,
 * with the loss's output links (decision 193),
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

#include <math.h>
#include <stdlib.h>
#include <string.h>

nmz_status nmz_net_predict_batch(nmz_net *net, const float *x, int n, float *y) {
    nmz_tensor in = NMZ_TENSOR_EMPTY;
    int shape[NMZ_MAX_RANK + 1], i, start, chunk = 256, n_in, n_out;
    nmz_status s = NMZ_OK;
    if (!net || !x || !y || n < 0) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    if ((s = nmz_net_build(net)) != NMZ_OK) return s;
    if (nmz_net_is_sequence(net))
        return nmz__fail(NMZ_ERR_UNSUPPORTED, "batch prediction takes fixed-size samples; a text model generates");
    n_in = nmz_net_input_size(net);
    n_out = nmz_net_output_size(net);
    for (start = 0; start < n && s == NMZ_OK; start += chunk) {
        int b = n - start < chunk ? n - start : chunk;
        const nmz_tensor *out;
        shape[0] = b;
        for (i = 0; i < net->in_rank; i++) shape[i + 1] = net->in_shape[i];
        if ((s = nmz_tensor_reshape(&in, net->in_rank + 1, shape)) != NMZ_OK) break;
        memcpy(nmz__hw(&in), x + (size_t)start * n_in, (size_t)b * n_in * sizeof(float));
        if ((s = nmz_net_forward(net, &in, &out)) != NMZ_OK) break;
        /* the predictions: the loss's links (probabilities, standard deviations), as nmz_net_predict */
        if ((s = nmz_net_output_links(net, (size_t)b, nmz__hr(out), y + (size_t)start * n_out)) != NMZ_OK) break;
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
    free(imp);
}

/* [T, F] samples: T and F; flat: T = 1, F = inputs */
static void sample_tf(const nmz_dataset *ds, int *T, int *F) {
    if (ds->sample_rank == 2 && ds->sample_shape[0] * ds->sample_shape[1] == ds->n_inputs) {
        *T = ds->sample_shape[0];
        *F = ds->sample_shape[1];
    } else {
        *T = 1;
        *F = ds->n_inputs;
    }
}

static const char *feature_name(const nmz_dataset *ds, int f, char *buf, size_t n) {
    if (ds->input_names && f < ds->n_input_names) return ds->input_names[f];
    snprintf(buf, n, "x%d", f);
    return buf;
}

static nmz_status add_name(char ***names, int *n, int *cap, const char *s) {
    if (*n == *cap) {
        char **q = realloc(*names, (size_t)(*cap = *cap ? *cap * 2 : 16) * sizeof *q);
        if (!q) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        *names = q;
    }
    if (!((*names)[*n] = nmz__strdup(s))) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    (*n)++;
    return NMZ_OK;
}

static int find_feature(const nmz_dataset *ds, int F, const char *s, size_t len) {
    int f;
    char buf[24];
    for (f = 0; f < F; f++) {
        const char *nm = feature_name(ds, f, buf, sizeof buf);
        if (strlen(nm) == len && !memcmp(nm, s, len)) return f;
    }
    return -1;
}

nmz_status nmz_importance_groups(const nmz_dataset *ds, const char *spec, int **group_of, char ***names,
                                 int *n_groups) {
    int T, F, e, n = 0, cap = 0, *go;
    char **nm = NULL, buf[64], fb[24];
    nmz_status s = NMZ_OK;
    if (!ds || !group_of || !names || !n_groups) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    sample_tf(ds, &T, &F);
    go = malloc((size_t)ds->n_inputs * sizeof *go + 1);
    if (!go) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    if (!spec || !*spec || !strcmp(spec, "inputs")) {
        for (e = 0; e < ds->n_inputs && s == NMZ_OK; e++) {
            int t = e / F, f = e % F;
            go[e] = e;
            if (T > 1) snprintf(buf, sizeof buf, "%s@%d", feature_name(ds, f, fb, sizeof fb), T - 1 - t);
            else snprintf(buf, sizeof buf, "%s", feature_name(ds, f, fb, sizeof fb));
            s = add_name(&nm, &n, &cap, buf);
        }
    } else if (!strcmp(spec, "features")) {
        for (e = 0; e < ds->n_inputs; e++) go[e] = e % F;
        for (e = 0; e < F && s == NMZ_OK; e++) s = add_name(&nm, &n, &cap, feature_name(ds, e, fb, sizeof fb));
    } else if (!strncmp(spec, "ages", 4) && (spec[4] == '\0' || spec[4] == ':')) {
        int per = 1;
        if (spec[4] == ':') {
            char *end;
            long v = strtol(spec + 5, &end, 10);
            if (end == spec + 5 || *end || v < 1 || v > T) {
                free(go);
                return nmz__fail(NMZ_ERR_ARG, "ages:N needs 1 <= N <= %d (the window)", T);
            }
            per = (int)v;
        }
        if (T < 2) {
            free(go);
            return nmz__fail(NMZ_ERR_ARG, "ages groups need [time, features] samples (windows)");
        }
        for (e = 0; e < ds->n_inputs; e++) go[e] = (T - 1 - e / F) / per;
        for (e = 0; e * per < T && s == NMZ_OK; e++) {
            int hi = (e + 1) * per - 1 < T - 1 ? (e + 1) * per - 1 : T - 1;
            if (per == 1) snprintf(buf, sizeof buf, "age %d", e);
            else snprintf(buf, sizeof buf, "ages %d-%d", e * per, hi);
            s = add_name(&nm, &n, &cap, buf);
        }
    } else { /* NAME=COLS;NAME=COLS */
        const char *p = spec;
        for (e = 0; e < ds->n_inputs; e++) go[e] = -1;
        while (*p && s == NMZ_OK) {
            const char *semi = strchr(p, ';'), *eq = strchr(p, '=');
            size_t len = semi ? (size_t)(semi - p) : strlen(p);
            const char *q, *end = p + len;
            if (!eq || eq >= end || eq == p) {
                s = nmz__fail(NMZ_ERR_ARG, "--groups: '%.*s' is not NAME=COLUMNS (groups are separated by ';')", (int)len, p);
                break;
            }
            snprintf(buf, sizeof buf, "%.*s", (int)(eq - p) < 63 ? (int)(eq - p) : 63, p);
            if ((s = add_name(&nm, &n, &cap, buf)) != NMZ_OK) break;
            for (q = eq + 1; q < end && s == NMZ_OK;) {
                const char *c = memchr(q, ',', (size_t)(end - q));
                size_t il = c ? (size_t)(c - q) : (size_t)(end - q);
                char item[64], *x;
                long a, b;
                int f;
                if (!il || il >= sizeof item) {
                    s = nmz__fail(NMZ_ERR_ARG, "--groups: an empty or too long item in group '%s'", buf);
                    break;
                }
                memcpy(item, q, il);
                item[il] = '\0';
                a = strtol(item, &x, 10);
                if (x != item && *x == '\0') {
                    b = a;
                } else if (x != item && *x == '-' && (b = strtol(x + 1, &x, 10), *x == '\0')) {
                    /* A-B */
                } else if ((f = find_feature(ds, F, item, il)) >= 0) { /* a feature: every time step */
                    int t;
                    for (t = 0; t < T; t++) go[t * F + f] = n - 1;
                    q += il + (c ? 1 : 0);
                    continue;
                } else {
                    s = nmz__fail(NMZ_ERR_ARG, "--groups: no input named '%s'", item);
                    break;
                }
                if (a < 0 || b < a || b >= ds->n_inputs) {
                    s = nmz__fail(NMZ_ERR_ARG, "--groups: inputs %s are out of range (0..%d)", item, ds->n_inputs - 1);
                    break;
                }
                for (; a <= b; a++) go[a] = n - 1;
                q += il + (c ? 1 : 0);
            }
            p = semi ? semi + 1 : end;
        }
    }
    if (s == NMZ_OK && n == 0) s = nmz__fail(NMZ_ERR_ARG, "--groups: no groups");
    if (s != NMZ_OK) {
        for (e = 0; e < n; e++) free(nm[e]);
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
    int i, T, F;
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
            int rows = W->shape[0], cols = W->shape[1];
            for (e = 0; e < (size_t)ds->n_inputs; e++) {
                size_t r = rows == ds->n_inputs ? e : e % (size_t)F;
                double sum = 0.0;
                for (k = 0; k < (size_t)cols; k++) sum += (double)d[r * cols + k] * d[r * cols + k];
                w2[e] = sum;
            }
            return 1;
        }
        if (!strcmp(nm, "W") && W->rank == 4 && ds->sample_rank == 3 && W->shape[1] == ds->sample_shape[0]) {
            /* conv2d [F, C, kh, kw]: an input value's channel */
            int C = W->shape[1], per = W->shape[2] * W->shape[3], f, c;
            size_t plane = (size_t)ds->sample_shape[1] * ds->sample_shape[2];
            double *cw = calloc((size_t)C, sizeof *cw);
            if (!cw) return 0;
            for (f = 0; f < W->shape[0]; f++)
                for (c = 0; c < C; c++)
                    for (k = 0; k < (size_t)per; k++) {
                        double v = d[((size_t)f * C + c) * per + k];
                        cw[c] += v * v;
                    }
            for (e = 0; e < (size_t)ds->n_inputs; e++) w2[e] = cw[e / plane];
            free(cw);
            return 1;
        }
    }
    return 0;
}

nmz_status nmz_net_importance(nmz_net *net, const nmz_dataset *dsp, const int *group_of, char *const *names,
                              int n_groups, const nmz_importance_opts *op, nmz_importance **out) {
    nmz_importance_opts o = op ? *op : nmz_importance_defaults();
    nmz_importance *imp = NULL;
    nmz_dataset ds;
    float *x = NULL, *saved = NULL;
    double *w2 = NULL, *sum = NULL, *sq = NULL;
    int *perm = NULL, *cols = NULL, g, r, i, k, n_in;
    nmz_rng rng;
    nmz_status s = NMZ_OK;
    if (!net || !dsp || !group_of || !out || n_groups < 1) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    *out = NULL;
    if (o.repeats < 1 || o.repeats > 1000) return nmz__fail(NMZ_ERR_ARG, "repeats must be 1..1000");
    ds = *dsp;
    if (o.limit > 0 && o.limit < ds.n_samples) ds.n_samples = o.limit;
    if (ds.n_samples < 2) return nmz__fail(NMZ_ERR_ARG, "permutation importance needs at least 2 samples");
    if (ds.time_steps > 0) return nmz__fail(NMZ_ERR_UNSUPPORTED, "permutation importance is for numeric inputs, not text");
    n_in = ds.n_inputs;
    imp = calloc(1, sizeof *imp);
    x = malloc((size_t)ds.n_samples * n_in * sizeof *x + 1);
    saved = malloc((size_t)ds.n_samples * n_in * sizeof *saved + 1);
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
            s = nmz__fail(NMZ_ERR_ARG, "input %d is in group %d of %d", i, group_of[i], n_groups);
            goto done;
        } else if (group_of[i] >= 0) {
            imp->size[group_of[i]]++;
        }
    memcpy(x, dsp->x, (size_t)ds.n_samples * n_in * sizeof *x);
    ds.x = x;
    if ((s = nmz_net_evaluate(net, &ds, &imp->base_loss, NULL)) != NMZ_OK) goto done;
    nmz_rng_seed(&rng, o.seed, 0x1a2bu);
    for (g = 0; g < n_groups; g++) {
        int nc = 0;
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
                int j = (int)nmz_rng_below(&rng, (uint32_t)i + 1u), t = perm[i];
                perm[i] = perm[j];
                perm[j] = t;
            }
            for (i = 0; i < ds.n_samples; i++) /* the group's columns, in the new row order */
                for (k = 0; k < nc; k++) saved[(size_t)i * nc + k] = x[(size_t)perm[i] * n_in + cols[k]];
            for (i = 0; i < ds.n_samples; i++)
                for (k = 0; k < nc; k++) {
                    float t = x[(size_t)i * n_in + cols[k]];
                    x[(size_t)i * n_in + cols[k]] = saved[(size_t)i * nc + k];
                    saved[(size_t)i * nc + k] = t; /* the original, to put back */
                }
            s = nmz_net_evaluate(net, &ds, &L, NULL);
            for (i = 0; i < ds.n_samples; i++)
                for (k = 0; k < nc; k++) x[(size_t)i * n_in + cols[k]] = saved[(size_t)i * nc + k];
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
        int known = first_weights(net, &ds, w2), fitted = 0, ng = 0;
        const float *off = NULL, *sc = NULL;
        double lo = HUGE_VAL, hi = 0.0;
        nmz_norm kind = nmz_net_normalization(net, &fitted, &ng, &off, &sc);
        for (g = 0; g < n_groups; g++) {
            double t = 0.0;
            int c = 0;
            for (i = 0; known && i < n_in; i++)
                if (group_of[i] == g) {
                    t += w2[i];
                    c++;
                }
            imp->weight[g] = known && c ? sqrt(t / c) : NAN;
        }
        for (i = 0; i < n_in; i++) { /* the standard deviation of each input as the first layer sees it */
            double m = 0.0, v = 0.0, f = 1.0;
            int rr;
            if (kind != NMZ_NORM_NONE && fitted && sc) f = sc[nmz__norm_group_of(net, (size_t)i)];
            for (rr = 0; rr < ds.n_samples; rr++) m += x[(size_t)rr * n_in + i];
            m /= ds.n_samples;
            for (rr = 0; rr < ds.n_samples; rr++) v += (x[(size_t)rr * n_in + i] - m) * (x[(size_t)rr * n_in + i] - m);
            v = sqrt(v / ds.n_samples) * fabs(f);
            if (v > 0.0 && v < lo) lo = v;
            if (v > hi) hi = v;
        }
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
