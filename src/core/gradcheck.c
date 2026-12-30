/* gradcheck.c — numerical gradient check.
 *
 * For every parameter w (and every input x) compare the backprop gradient
 * with the central difference
 *
 *     ∂L/∂w ≈ (L(w + ε) − L(w − ε)) / 2ε
 *
 * which has O(ε²) truncation error. If backprop is right the two agree to
 * float precision. The loss is computed in float32, so the quotient also
 * carries rounding of about |L|·2⁻²³/ε, which a LayerNorm amplifies (it
 * divides by a spread that can be small): a scalar that fails at ε is
 * measured again at 10ε, where that rounding is ten times smaller and the
 * truncation still small, and passes if it agrees there. A wrong derivative
 * fails at both. This is how the engine's own derivatives are tested, and
 * it is public so students can check layers they write themselves.
 * A loss can have kinks of its own: an l1 head's |y − t| has no derivative
 * where a residual is 0, so a scalar whose ±ε step turns a residual's sign
 * is counted at the kink too. */
#include "internal.h"

#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* The "switch pattern" of a forward pass: which side of 0 every relu /
 * leaky-relu input is on (also inside a Transformer's feed-forward layer),
 * and every max-pool winner. If a perturbation
 * changes it, the loss is not differentiable between the two points. */
static size_t signature(const nmz_net *net, float *out) {
    size_t n = 0;
    int64_t e;
    int i;
    for (i = 0; i < net->n_layers; i++) {
        const nmz_layer *l = net->layers[i];
        int k = nmz_layer_activation_kind(l);
        if (k == NMZ_ACT_RELU || k == NMZ_ACT_LEAKY_RELU) {
            const float *z = out ? nmz__hr(&net->acts[i]) : NULL;
            for (e = 0; e < net->acts[i].size; e++, n++)
                if (out) out[n] = z[e] > 0.0f ? 1.0f : 0.0f;
        } else if (l->ops == &nmz__maxpool2d_ops) {
            const nmz_tensor *am = nmz__maxpool_argmax(l); /* (its positions' bytes, as they are) */
            if (out && am->size) memcpy(out + n, nmz__hr(am), (size_t)am->size * sizeof(float));
            n += (size_t)am->size;
        }
        else if (l->ops == &nmz__pool2d_ops || l->ops == &nmz__residual_ops) {
            n += nmz__layer_kinks(l, &net->acts[i], out ? out + n : NULL);
        }
        else {
            n += nmz__kink_signature(l, out ? out + n : NULL);
        }
    }
    return n;
}

static int same_signature(const nmz_net *net, const float *base, float *tmp, size_t n) {
    if (n == 0) return 1;
    signature(net, tmp);
    return memcmp(base, tmp, n * sizeof(float)) == 0;
}

/* The loss's switch pattern: the side of 0 of every residual y − t of an l1 head (its kink); the count, written
 * to out when out is given */
static size_t loss_signature(const nmz_net *net, const nmz_tensor *t, float *out) {
    const float *y = out ? nmz__hr(&net->acts[net->n_layers]) : NULL, *tv = out ? nmz__hr(t) : NULL;
    size_t n = 0;
    int64_t rows, r, cols, tcols, k;
    int h;
    if (!NMZ__HOST_LOSS(net->loss)) return 0;
    cols = nmz__net_out_cols(net);
    tcols = nmz__net_target_cols(net);
    rows = cols > 0 ? net->acts[net->n_layers].size / cols : 0;
    for (h = 0; h < net->n_heads; h++) {
        const nmz_loss_head *hd = &net->heads[h];
        if (hd->kind != NMZ_HEAD_L1) continue;
        for (r = 0; r < rows; r++)
            for (k = 0; k < hd->count; k++, n++)
                if (out) {
                    double e = (double)y[r * cols + hd->first + k] - tv[r * tcols + hd->target_first + k];
                    out[n] = e > 0 ? 1.0f : e < 0 ? -1.0f : 0.0f;
                }
    }
    return n;
}

/* Every forward pass starts from the same PRNG state, so stochastic layers
 * (dropout) make identical choices and L is a deterministic function of w. */
/* Carried recurrent state (truncated BPTT) is an input of the forward pass:
 * every pass must start from the same one. */
static nmz_status restore_states(nmz_net *net, const nmz_tensor *saved) {
    int i;
    nmz_status s;
    for (i = 0; saved && i < net->n_layers; i++) {
        nmz_layer *l = net->layers[i];
        if (!l->ops->state) continue;
        if (saved[i].size == 0 || !saved[i].data)
            nmz_tensor_free(l->ops->state(l));
        else if ((s = nmz_tensor_copy(l->ops->state(l), &saved[i])) != NMZ_OK)
            return s;
    }
    return NMZ_OK;
}

typedef struct sigbuf {
    float *base, *tmp;
    size_t n;
    float *lbase, *ltmp; /* the loss's pattern (loss_signature) */
    size_t ln;
    int crossed; /* set when a forward's switch pattern differs from base */
    const nmz_tensor *states; /* carried states to restore before each pass */
} sigbuf;

static nmz_status loss_at(nmz_net *net, const nmz_tensor *x, const nmz_tensor *t, int training,
                          const nmz_rng *rng0, sigbuf *sb, double *L) {
    nmz_status s;
    net->rng = *rng0;
    if ((s = restore_states(net, sb->states)) != NMZ_OK) return s;
    s = nmz__net_forward(net, x, training, NULL);
    if (s != NMZ_OK) return s;
    if (!same_signature(net, sb->base, sb->tmp, sb->n)) sb->crossed = 1;
    if (sb->ln && (loss_signature(net, t, sb->ltmp), memcmp(sb->lbase, sb->ltmp, sb->ln * sizeof(float)))) sb->crossed = 1;
    return nmz_net_compute_loss(net, t, L);
}

static int agrees(double a, double n, double atol, double rtol) {
    return fabs(a - n) <= atol + rtol * fmax(fabs(a), fabs(n));
}

/* (L(v + h) - L(v - h)) / 2h for the scalar e of `v` (a parameter, set in every copy, or the input itself);
 * *kink: the switch pattern changed within ±h (no derivative there) */
static nmz_status quotient(nmz_net *net, const nmz_tensor *x, const nmz_tensor *t, int training, const nmz_rng *rng0,
                           sigbuf *sb, nmz_tensor *v, int is_input, int64_t e, double h, double *dq, int *kink) {
    float orig = is_input ? v->data[e] : nmz__hr(v)[e];
    double lp = 0, lm = 0;
    nmz_status s;
    sb->crossed = 0;
    if (is_input) v->data[e] = (float)(orig + h);
    else if ((s = nmz__tensor_set(v, e, (float)(orig + h))) != NMZ_OK) return s;
    s = loss_at(net, x, t, training, rng0, sb, &lp);
    if (s == NMZ_OK) {
        if (is_input) v->data[e] = (float)(orig - h);
        else s = nmz__tensor_set(v, e, (float)(orig - h));
    }
    if (s == NMZ_OK) s = loss_at(net, x, t, training, rng0, sb, &lm);
    if (is_input) v->data[e] = orig;
    else if (s == NMZ_OK) s = nmz__tensor_set(v, e, orig);
    *dq = (lp - lm) / (2.0 * h);
    *kink = sb->crossed;
    return s;
}

/* Track errors; "worst" = largest error relative to its tolerance. */
static void compare(nmz_gradcheck_result *r, double *worst_ratio, double a, double n, int layer,
                    const char *name, size_t index, double atol, double rtol) {
    double abs_err = fabs(a - n), denom = fabs(a) + fabs(n);
    double rel = abs_err / (denom > 1e-8 ? denom : 1e-8);
    double ratio = abs_err / (atol + rtol * fmax(fabs(a), fabs(n)));
    r->checked++;
    if (ratio > 1.0) r->failures++;
    if (abs_err > r->max_abs_err) r->max_abs_err = abs_err;
    if (rel > r->max_rel_err) r->max_rel_err = rel;
    if (r->checked == 1 || ratio > *worst_ratio) {
        *worst_ratio = ratio;
        r->worst_layer = layer;
        strncpy(r->worst_param, name, sizeof r->worst_param - 1);
        r->worst_param[sizeof r->worst_param - 1] = '\0';
        r->worst_index = index;
        r->worst_analytic = a;
        r->worst_numeric = n;
    }
}

nmz_status nmz_net_gradcheck(nmz_net *net, const nmz_tensor *x, const nmz_tensor *t, double eps,
                             double atol, double rtol, nmz_gradcheck_result *result) {
    return nmz_net_gradcheck_mode(net, x, t, eps, atol, rtol, 1, result);
}

nmz_status nmz_net_gradcheck_mode(nmz_net *net, const nmz_tensor *x, const nmz_tensor *t, double eps,
                                  double atol, double rtol, int training, nmz_gradcheck_result *result) {
    nmz_gradcheck_result r;
    nmz_trace_fn saved_fn;
    nmz_tensor xp = NMZ_TENSOR_EMPTY, grads = NMZ_TENSOR_EMPTY;
    nmz_status s;
    int64_t total = 0, off, e;
    int64_t saved_step;
    double worst = 0.0;
    nmz_rng rng0;
    sigbuf sb = {NULL, NULL, 0, NULL, NULL, 0, 0, NULL};
    nmz_tensor *states = NULL;
    nmz_tensor **stats = NULL, *saved_stats = NULL; /* batchnorm running statistics, n_stats of them */
    int n_stats = 0;
    int li;
    int k;
    if (!net || !x || !t || !result) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    if (eps <= 0) eps = 1e-3;
    if (atol <= 0) atol = 1e-4;
    if (rtol <= 0) rtol = 2e-2;
    if ((s = nmz_net_build(net)) != NMZ_OK) return s;
    nmz__reference_begin(); /* gradient checks compare against the reference kernels */
    { /* its memory checked first (on those kernels): a training pass's, the copies of the gradients it compares
       * against and of the input */
        nmz__pass ps;
        memset(&ps, 0, sizeof ps);
        ps.rows = x->rank > 0 ? x->shape[0] : 1;
        ps.steps = nmz__net_steps(net, x);
        ps.backward = 1;
        ps.optimizer = -1;
        ps.host = nmz__mul_sat(nmz__add_sat((size_t)nmz_net_param_count(net), nmz__mul_sat((size_t)x->size, 2)),
                               sizeof(float));
        if ((s = nmz__view_check(net, &ps, 1, "a gradient check (a training pass, and the copies of its gradients and "
                                              "input it compares against)")) != NMZ_OK) {
            nmz__reference_end();
            return s;
        }
    }
    memset(&r, 0, sizeof r);
    saved_fn = net->trace;
    saved_step = net->step;
    rng0 = net->rng;
    net->trace = NULL;

    /* analytic gradients, copied out (they are overwritten by later passes) */
    states = calloc((size_t)net->n_layers, sizeof *states);
    if (!states) {
        s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        goto out;
    }
    for (li = 0; li < net->n_layers; li++) {
        nmz_layer *l = net->layers[li];
        if (l->ops->state && l->ops->state(l)->size && (s = nmz_tensor_copy(&states[li], l->ops->state(l))) != NMZ_OK)
            goto out;
    }
    sb.states = states;
    {
        nmz_tensor *none[1];
        int n_all = 0, m;
        for (li = 0; li < net->n_layers; li++) { /* how many */
            m = nmz__running_stats(net->layers[li], none, 0);
            if (m > INT_MAX - n_all) {
                s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
                goto out;
            }
            n_all += m;
        }
        if (n_all > 0) {
            stats = (size_t)n_all <= SIZE_MAX / sizeof *stats ? malloc((size_t)n_all * sizeof *stats) : NULL;
            saved_stats = calloc((size_t)n_all, sizeof *saved_stats);
            if (!stats || !saved_stats) {
                s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
                goto out;
            }
            for (li = 0, m = 0; li < net->n_layers && m < n_all; li++)
                m += nmz__running_stats(net->layers[li], stats + m, n_all - m);
            n_stats = m < n_all ? m : n_all;
        }
    }
    for (k = 0; k < n_stats; k++)
        if ((s = nmz_tensor_copy(&saved_stats[k], stats[k])) != NMZ_OK) goto out;
    net->rng = rng0;
    if ((s = restore_states(net, states)) != NMZ_OK) goto out;
    if ((s = nmz__net_forward(net, x, training, NULL)) != NMZ_OK) goto out;
    sb.n = signature(net, NULL); /* switch pattern at the unperturbed point */
    if (sb.n) {
        sb.base = malloc(sb.n * sizeof(float));
        sb.tmp = malloc(sb.n * sizeof(float));
        if (!sb.base || !sb.tmp) {
            s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
            goto out;
        }
        signature(net, sb.base);
    }
    sb.ln = loss_signature(net, t, NULL); /* the loss's, at the same point */
    if (sb.ln) {
        sb.lbase = malloc(sb.ln * sizeof(float));
        sb.ltmp = malloc(sb.ln * sizeof(float));
        if (!sb.lbase || !sb.ltmp) {
            s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
            goto out;
        }
        loss_signature(net, t, sb.lbase);
    }
    net->training = training;
    s = nmz_net_backward(net, t, NULL);
    net->training = 0;
    if (s != NMZ_OK) goto out;
    for (k = 0; k < net->n_params; k++)
        total += nmz__param(net->layers[net->param_refs[k].layer], net->param_refs[k].index).grad->size;
    total += net->dacts[0].size;
    if ((s = nmz_tensor_init(&grads, 1, &total)) != NMZ_OK) goto out;
    for (k = 0, off = 0; k < net->n_params; k++) {
        const nmz_tensor *g = nmz__param(net->layers[net->param_refs[k].layer], net->param_refs[k].index).grad;
        memcpy(grads.data + off, nmz__hr(g), (size_t)g->size * sizeof(float));
        off += g->size;
    }
    memcpy(grads.data + off, nmz__hr(&net->dacts[0]), (size_t)net->dacts[0].size * sizeof(float));

    /* parameters */
    for (k = 0, off = 0; k < net->n_params; k++) {
        nmz_layer *l = net->layers[net->param_refs[k].layer];
        int pi = net->param_refs[k].index;
        nmz_tensor *w = nmz__param(l, pi).value;
        for (e = 0; e < w->size; e++) { /* nmz__tensor_set changes the number in every copy (a device's too) */
            double dq = 0, dq10 = 0;
            int kink = 0, kink10 = 0;
            if ((s = quotient(net, x, t, training, &rng0, &sb, w, 0, e, eps, &dq, &kink)) != NMZ_OK) goto out;
            if (kink) {
                r.kinks++;
                continue;
            }
            if (!agrees(grads.data[off + e], dq, atol, rtol)) { /* rounding, or a wrong derivative: 10 eps tells */
                if ((s = quotient(net, x, t, training, &rng0, &sb, w, 0, e, 10 * eps, &dq10, &kink10)) != NMZ_OK) goto out;
                if (!kink10 && agrees(grads.data[off + e], dq10, atol, rtol)) dq = dq10;
            }
            compare(&r, &worst, grads.data[off + e], dq, net->param_refs[k].layer, nmz_layer_param_name(l, pi),
                    (size_t)e, atol, rtol);
        }
        off += w->size;
    }
    /* input (not for token ids: they have no gradient) */
    if ((s = nmz_tensor_copy(&xp, x)) != NMZ_OK) goto out;
    for (e = 0; e < xp.size && !(net->layers[0]->ops->flags & NMZ_LAYER_DISCRETE_INPUT); e++) {
        double dq = 0, dq10 = 0;
        int kink = 0, kink10 = 0;
        if ((s = quotient(net, &xp, t, training, &rng0, &sb, &xp, 1, e, eps, &dq, &kink)) != NMZ_OK) goto out;
        if (kink) {
            r.kinks++;
            continue;
        }
        if (!agrees(grads.data[off + e], dq, atol, rtol)) {
            if ((s = quotient(net, &xp, t, training, &rng0, &sb, &xp, 1, e, 10 * eps, &dq10, &kink10)) != NMZ_OK) goto out;
            if (!kink10 && agrees(grads.data[off + e], dq10, atol, rtol)) dq = dq10;
        }
        compare(&r, &worst, grads.data[off + e], dq, -1, "x", (size_t)e, atol, rtol);
    }
    s = NMZ_OK;
out:
    net->trace = saved_fn;
    net->step = saved_step;
    net->rng = rng0; /* the check consumes no randomness */
    net->have_forward = net->have_grads = 0;
    for (k = 0; k < n_stats; k++) { /* the check changes no running statistics */
        if (saved_stats[k].size == stats[k]->size && saved_stats[k].data)
            memcpy(nmz__hw(stats[k]), saved_stats[k].data, (size_t)saved_stats[k].size * sizeof(float));
        nmz_tensor_free(&saved_stats[k]);
    }
    free(stats);
    free(saved_stats);
    nmz_tensor_free(&xp);
    nmz_tensor_free(&grads);
    free(sb.base);
    free(sb.tmp);
    free(sb.lbase);
    free(sb.ltmp);
    if (states) {
        restore_states(net, states); /* leave the carried state as it was */
        for (li = 0; li < net->n_layers; li++) nmz_tensor_free(&states[li]);
        free(states);
    }
    *result = r;
    nmz__reference_end();
    nmz__view_done(net);
    return s;
}
