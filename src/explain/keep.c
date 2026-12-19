/* keep.c — a pass recorded for its view alone (nmz_net_trace_view): what each view reads of the recorded pass, so
 * that the recorder keeps that and nothing else. Of the forward and backward pass, the items the view's printers find
 * (attn.c, seq.c, trace.c and conv.c); of each weight's update, the rows its table shows (nmz__update_rows_select).
 * A weight's update has the weight, its gradient and the optimizer's terms (seven copies with Adam): most of what a
 * large model's trace held. The views' pass of a text model (its gradient followed back) keeps what the survival and
 * |dL/dx_t| read. The printed view is the one a whole recording gives. */
#include "explain.h"

#include <string.h>

/* sets keep[i] for the items of ev named in names (NULL-terminated) */
static void want(const nmz_trace_event *ev, unsigned char *keep, const char *const *names) {
    int i, j;
    for (i = 0; i < ev->n_items; i++)
        for (j = 0; names[j]; j++)
            if (ev->items[i].name && !strcmp(ev->items[i].name, names[j])) keep[i] = 1;
}

static int is_type(const nmz_trace_event *ev, const char *type) { return !strcmp(ev->layer_type, type); }

/* the forward summary of a recurrent layer (its steps are events of their own) */
static int recurrent_summary(const nmz_trace_event *ev) {
    return ev->phase == NMZ_TRACE_FORWARD && ev->time_step == -1 && seq_is_recurrent_type(ev->layer_type);
}

/* the recurrent layer a view follows: the first one met when none was chosen */
static int chosen_recurrent(nmz__view_keep *s, const nmz_trace_event *ev) {
    if (s->layer < 0 && s->recurrent < 0 && recurrent_summary(ev)) s->recurrent = ev->layer;
    return ev->layer == (s->layer >= 0 ? s->layer : s->recurrent);
}

/* print_attn_trace: the input and its embedding, the positions, the prediction and the loss; the chosen attention
 * layer whole and every other one's weights (what each head attends to); each block's residual stream */
static int keep_attn(nmz__view_keep *s, const nmz_trace_event *ev, unsigned char *keep) {
    static const char *const emb[] = {"ids", "e", NULL}, *const pos[] = {"P", NULL}, *const soft[] = {"a", NULL},
                             *const loss[] = {"t", NULL},
                             *const attn[] = {"q", "k", "v", "scores", "weights", "context", NULL},
                             *const weights[] = {"weights", NULL},
                             *const block[] = {"x", "attn_out", "h", "ffn_out", "y", NULL};
    if (ev->phase == NMZ_TRACE_LOSS) return want(ev, keep, loss), 1;
    if (ev->phase != NMZ_TRACE_FORWARD) return 0;
    if (nmz__is_attention_event(ev)) { /* (numbered as attn.c numbers them: by layer, from 1) */
        if (ev->layer != s->attn_layer) {
            s->attn_layer = ev->layer;
            s->attn_seen++;
        }
        want(ev, keep, s->attn_seen == s->attn_n ? attn : weights);
        return 1;
    }
    if (is_type(ev, "embedding")) return want(ev, keep, emb), 1;
    if (is_type(ev, "posenc")) return want(ev, keep, pos), 1;
    if (is_type(ev, "activation") && !strcmp(ev->detail, "softmax")) return want(ev, keep, soft), 1;
    if (is_type(ev, "block")) return want(ev, keep, block), 1;
    return 0;
}

/* print_seq_trace: the input and its embedding, the prediction and the loss; the chosen recurrent layer whole, its
 * steps forward and backward (every other recurrent layer's summary without its values: the view names the layer it
 * shows when it is not the first) */
static int keep_seq(nmz__view_keep *s, const nmz_trace_event *ev, unsigned char *keep) {
    static const char *const emb[] = {"ids", "e", NULL}, *const soft[] = {"a", NULL}, *const loss[] = {"t", NULL};
    if (ev->phase == NMZ_TRACE_LOSS) return want(ev, keep, loss), 1;
    if (ev->phase == NMZ_TRACE_FORWARD && is_type(ev, "embedding")) return want(ev, keep, emb), 1;
    if (ev->phase == NMZ_TRACE_FORWARD && is_type(ev, "activation") && !strcmp(ev->detail, "softmax"))
        return want(ev, keep, soft), 1;
    if (recurrent_summary(ev)) {
        if (chosen_recurrent(s, ev)) memset(keep, 1, (size_t)ev->n_items);
        return 1;
    }
    if (ev->time_step >= 0 && (ev->phase == NMZ_TRACE_FORWARD || ev->phase == NMZ_TRACE_BACKWARD) &&
        seq_is_recurrent_type(ev->layer_type) && chosen_recurrent(s, ev)) {
        memset(keep, 1, (size_t)ev->n_items);
        return 1;
    }
    return 0;
}

/* the views' pass (nmz_survival_collect, |dL/dx_t|): the gradient at the embedding's output; the chosen recurrent
 * layer's gates and its steps' gradients; an attention layer's place */
static int keep_pass(nmz__view_keep *s, const nmz_trace_event *ev, unsigned char *keep) {
    static const char *const de[] = {"dL/de", NULL}, *const gates[] = {"gates", NULL},
                             *const dh[] = {"dL/dh", "dL/dc", NULL};
    if (ev->phase == NMZ_TRACE_BACKWARD && is_type(ev, "embedding")) return want(ev, keep, de), 1;
    if (nmz__is_attention_event(ev)) return 1;
    if (recurrent_summary(ev)) {
        if (!chosen_recurrent(s, ev)) return 0;
        want(ev, keep, gates);
        return 1;
    }
    if (ev->phase == NMZ_TRACE_BACKWARD && ev->time_step >= 0 && chosen_recurrent(s, ev)) {
        want(ev, keep, dh);
        return 1;
    }
    return 0;
}

int nmz__view_keep_fn(void *state, const nmz_trace_event *ev, unsigned char *keep, nmz__trace_rows *rows) {
    nmz__view_keep *s = state;
    if (ev->phase == NMZ_TRACE_UPDATE && s->kind != NMZ__VIEW_PASS) {
        const nmz_tensor *w = nmz_trace_find(ev, "value"), *d = nmz_trace_find(ev, "delta");
        if (!w || !d) return 1; /* gradient clipping: its numbers alone */
        memset(keep, 1, (size_t)ev->n_items);
        if (s->full) return 1; /* --full: every row, the items whole */
        if (nmz__update_rows_select(w, d, 0, rows) != NMZ_OK) return -1;
        rows->gathered = 1;
        return 1;
    }
    switch (s->kind) {
    case NMZ__VIEW_ATTN: return keep_attn(s, ev, keep);
    case NMZ__VIEW_SEQ: return keep_seq(s, ev, keep);
    case NMZ__VIEW_PASS: return keep_pass(s, ev, keep);
    default: memset(keep, 1, (size_t)ev->n_items); return 1; /* every event is printed */
    }
}

int nmz__view_kind(const nmz_net *net) {
    const nmz__units u = nmz__net_units(net);
    int i;
    if (!nmz_net_is_sequence(net) || !nmz__units_count(&u)) return NMZ__VIEW_ALL;
    if (nmz_net_image_input(net, NULL, NULL, NULL, NULL)) return NMZ__VIEW_ALL; /* (its input is not the text alone) */
    for (i = 0; i < nmz_net_layer_count(net); i++)
        if (nmz_layer_has_attention(nmz_net_layer((nmz_net *)net, i))) return NMZ__VIEW_ATTN;
    return NMZ__VIEW_SEQ;
}

nmz__view_keep nmz__view_keep_make(const nmz_net *net, int kind, const nmz_explain_opts *o, const nmz_explain_seq *seq) {
    nmz__view_keep s;
    memset(&s, 0, sizeof s);
    s.kind = kind < 0 ? nmz__view_kind(net) : kind;
    s.full = o && o->full;
    s.attn_n = seq && seq->attn_n > 0 ? seq->attn_n : 1;
    s.layer = seq ? seq->layer : -1;
    s.recurrent = -1;
    s.attn_layer = -1;
    return s;
}
