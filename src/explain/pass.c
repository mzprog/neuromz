/* pass.c — the passes a trace, a step and a comparison explain, made the same way by a program and a server:
 * one sample forward and backward with every event recorded, or what its view prints (and the update previewed,
 * or applied by a step); for a text model first a pass of the last step's loss alone, to see how far its gradient
 * reaches back (what the views read of it recorded: keep.c). */
#include "explain.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

void nmz_trace_pass_free(nmz_trace_pass *p) {
    if (!p) return;
    nmz_trace_recorder_free(p->rec);
    nmz_survival_free(&p->sv);
    free(p->grad_e);
    memset(p, 0, sizeof *p);
}

/* the n-th (from 1) recurrent layer's index, -1 when there is none */
static int recurrent_layer(const nmz_net *net, int n) {
    int i;
    for (i = 0; i < nmz_net_layer_count(net); i++)
        if (nmz_layer_is_recurrent(nmz_net_layer((nmz_net *)net, i)) && --n == 0) return i;
    return -1;
}

static int has_attention(const nmz_net *net) {
    int i;
    for (i = 0; i < nmz_net_layer_count(net); i++)
        if (nmz_layer_has_attention(nmz_net_layer((nmz_net *)net, i))) return 1;
    return 0;
}

/* a text model's first pass: the loss of the last step alone, followed back through time (a view, not a step); what
 * the survival and |dL/dx_t| read of it recorded */
static nmz_status view_pass(nmz_net *net, const nmz_tensor *x, const nmz_tensor *t, int layer, nmz_trace_pass *out) {
    nmz_tensor tl = NMZ_TENSOR_EMPTY;
    nmz_trace_recorder *rec = NULL;
    nmz__view_keep keep = nmz__view_keep_make(net, NMZ__VIEW_PASS, NULL, NULL);
    nmz_status s;
    int T = x->shape[1], V = t->shape[2], k;
    size_t i;
    keep.layer = layer;
    if ((s = nmz_trace_recorder_create(&rec)) != NMZ_OK ||
        (s = nmz__trace_recorder_filter(rec, nmz__view_keep_fn, &keep, sizeof keep)) != NMZ_OK ||
        (s = nmz_tensor_copy(&tl, t)) != NMZ_OK)
        goto out;
    for (k = 0; k < T - 1; k++) memset(tl.data + (size_t)k * V, 0, (size_t)V * sizeof(float)); /* the last step's */
    nmz_net_set_trace(net, nmz_trace_recorder_fn, rec);
    s = nmz_net_forward_mode(net, x, 0, NULL);
    if (s == NMZ_OK) s = nmz_net_backward_view(net, &tl, NULL);
    nmz_net_set_trace(net, NULL, NULL);
    if (s == NMZ_OK && (s = nmz_trace_recorder_status(rec)) != NMZ_OK)
        s = nmz__fail(s, "out of memory while recording the trace");
    if (s != NMZ_OK) goto out;
    if (nmz_survival_collect(rec, layer, T, &out->sv)) nmz_survival_free(&out->sv); /* no recurrent layer: no view */
    if (has_attention(net) && (out->grad_e = calloc((size_t)T, sizeof *out->grad_e)) != NULL) /* |dL/dx_t| */
        for (i = 0; i < nmz_trace_recorder_count(rec); i++) {
            const nmz_trace_event *ev = nmz_trace_recorder_get(rec, i);
            const nmz_tensor *de = nmz_trace_find(ev, "dL/de");
            int d;
            if (ev->phase != NMZ_TRACE_BACKWARD || strcmp(ev->layer_type, "embedding") || !de || de->rank != 3) continue;
            for (k = 0; k < T; k++) {
                double sq = 0;
                for (d = 0; d < de->shape[2]; d++) {
                    double v = de->data[(size_t)k * de->shape[2] + d];
                    sq += v * v;
                }
                out->grad_e[k] = sqrt(sq);
            }
        }
out:
    nmz_trace_recorder_free(rec);
    nmz_tensor_free(&tl);
    return s;
}

/* the pass, every event recorded (view NULL) or what the view prints */
static nmz_status trace_pass(nmz_net *net, const nmz_tensor *x, const nmz_tensor *t, const nmz_train_opts *o, int apply,
                             unsigned flags, int layer, const nmz__view_keep *view, nmz_trace_pass *out) {
    nmz_status s;
    int seq;
    seq = nmz_net_is_sequence(net) && nmz_net_unit_name(net, 0)[0] && x->rank == 2 && t->rank == 3;
    /* a recorded pass: its memory and the trace's (of each weight's update, the rows the view shows), checked before
     * either allocates */
    if ((flags & (NMZ_PASS_RECORD | NMZ_PASS_VIEWS)) &&
        ((s = nmz_net_build(net)) != NMZ_OK ||
         (s = nmz__trace_check(net, x->rank > 0 ? x->shape[0] : 1,
                               nmz_net_is_sequence(net) && x->rank > 1 ? x->shape[1] : 1, (int)o->optimizer,
                               view && !view->full ? (size_t)NMZ__UPDATE_ROWS : SIZE_MAX)) != NMZ_OK))
        return s;
    if ((s = nmz_trace_recorder_create(&out->rec)) != NMZ_OK ||
        (view && (s = nmz__trace_recorder_filter(out->rec, nmz__view_keep_fn, view, sizeof *view)) != NMZ_OK))
        goto fail;
    if (seq) out->T = x->shape[1];
    if (seq && (flags & NMZ_PASS_VIEWS) && (s = view_pass(net, x, t, layer, out)) != NMZ_OK) goto fail;
    /* the pass itself: a trace is an evaluation pass and the update previewed (nothing changes); a step trains */
    if (flags & NMZ_PASS_RECORD) nmz_net_set_trace(net, nmz_trace_recorder_fn, out->rec);
    s = nmz_net_forward_mode(net, x, apply, NULL);
    if (s == NMZ_OK) s = nmz_net_backward(net, t, &out->loss);
    if (s == NMZ_OK && o->clip_norm > 0) s = nmz_net_clip_gradients(net, o->clip_norm, NULL, NULL);
    if (s == NMZ_OK)
        s = apply ? nmz_net_optimizer_step(net, o, o->learning_rate) : nmz_net_optimizer_preview(net, o, o->learning_rate);
    nmz_net_set_trace(net, NULL, NULL);
    if (s == NMZ_OK && (s = nmz_trace_recorder_status(out->rec)) != NMZ_OK)
        s = nmz__fail(s, "out of memory while recording the trace");
    if (s == NMZ_OK) return NMZ_OK;
fail:
    nmz_trace_pass_free(out);
    return s;
}

nmz_status nmz_net_trace_pass(nmz_net *net, const nmz_tensor *x, const nmz_tensor *t, const nmz_train_opts *o, int apply,
                              unsigned flags, int layer, nmz_trace_pass *out) {
    if (!out) return nmz__fail(NMZ_ERR_ARG, "nmz_net_trace_pass: bad arguments");
    memset(out, 0, sizeof *out);
    if (!net || !x || !t || !o) return nmz__fail(NMZ_ERR_ARG, "nmz_net_trace_pass: bad arguments");
    return trace_pass(net, x, t, o, apply, flags, layer, NULL, out);
}

nmz_status nmz_net_trace_view(nmz_net *net, const nmz_tensor *x, const nmz_tensor *t, const nmz_train_opts *o, int apply,
                              const nmz_explain_opts *eo, const nmz_explain_seq *seq, nmz_trace_pass *out) {
    nmz__view_keep view;
    if (!out) return nmz__fail(NMZ_ERR_ARG, "nmz_net_trace_view: bad arguments");
    memset(out, 0, sizeof *out);
    if (!net || !x || !t || !o || !eo) return nmz__fail(NMZ_ERR_ARG, "nmz_net_trace_view: bad arguments");
    view = nmz__view_keep_make(net, -1, eo, seq);
    return trace_pass(net, x, t, o, apply, NMZ_PASS_RECORD | NMZ_PASS_VIEWS, view.layer, &view, out);
}

nmz_status nmz_net_survival(nmz_net *net, const int *ids, int T, int layer_n, nmz_survival *sv, double *loss) {
    const nmz__units u = nmz__net_units(net);
    const int V = nmz__units_count(&u);
    nmz_trace_recorder *rec = NULL;
    nmz_tensor x = NMZ_TENSOR_EMPTY, t = NMZ_TENSOR_EMPTY;
    int xs[2], ts[3], k, layer, ctx;
    nmz_status s;
    if (sv) memset(sv, 0, sizeof *sv);
    if (!net || !ids || !sv || !loss || T < 2 || !V || !nmz_net_is_sequence(net))
        return nmz__fail(NMZ_ERR_ARG, "a comparison needs a text model and a text of at least 3 %s", nmz__units_noun(&u, 1));
    layer = recurrent_layer(net, layer_n);
    ctx = nmz_net_context_length(net);
    if (layer < 0 && !has_attention(net)) return nmz__fail(NMZ_ERR_ARG, "the model has no recurrent layer number %d", layer_n);
    if (ctx > 0 && T > ctx) return nmz__fail(NMZ_ERR_ARG, "the text has %d steps but the model sees at most %d positions", T, ctx);
    xs[0] = ts[0] = 1;
    xs[1] = ts[1] = T;
    ts[2] = V;
    if ((s = nmz_tensor_init(&x, 2, xs)) != NMZ_OK || (s = nmz_tensor_init(&t, 3, ts)) != NMZ_OK ||
        (s = nmz_trace_recorder_create(&rec)) != NMZ_OK)
        goto out;
    for (k = 0; k < T; k++) x.data[k] = (float)ids[k];
    t.data[(size_t)(T - 1) * V + ids[T]] = 1.0f; /* the loss of the LAST prediction only */
    nmz_net_reset_state(net);
    nmz_net_set_trace(net, nmz_trace_recorder_fn, rec);
    s = nmz_net_forward_mode(net, &x, 0, NULL);
    if (s == NMZ_OK) s = nmz_net_backward(net, &t, loss);
    nmz_net_set_trace(net, NULL, NULL);
    if (s != NMZ_OK) goto out;
    *loss *= T; /* the mean over T rows, of which only the last has a target */
    if (nmz_trace_recorder_status(rec) != NMZ_OK || nmz_survival_collect(rec, layer, T, sv))
        s = nmz__fail(NMZ_ERR_NOMEM, "out of memory while recording the trace");
out:
    nmz_trace_recorder_free(rec);
    nmz_tensor_free(&x);
    nmz_tensor_free(&t);
    if (s != NMZ_OK) nmz_survival_free(sv);
    return s;
}
