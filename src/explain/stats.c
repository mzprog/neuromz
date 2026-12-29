/* stats.c — the views of a text model's statistics over a text (the library's nmz_net_gate_stats and
 * nmz_net_attention_stats, computed by a program or a server): what `show gates` and `show attention` print. */
#include "explain.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static void print_gate_block(const nmz_gate_layer *a, const nmz_net *net) {
    static const char *const lnames[4] = {"i  input gate ", "f  forget gate", "", "o  output gate"};
    static const char *const gnames[3] = {"z  update gate", "r  reset gate ", ""};
    int64_t H = a->units, j, open = 0, closed = 0, top[5];
    int k, keep = a->lstm ? 1 : 0, nt = 0;
    int64_t total = a->steps * H;
    char *desc = NULL;
    size_t dn = 160;
    for (;;) { /* the description whole: a buffer it fills may have cut it, so twice the room */
        char *d = realloc(desc, dn);
        if (!d) {
            if (nmz__ex()) nmz__ex()->oom = 1;
            break;
        }
        desc = d;
        desc[0] = '\0';
        nmz_layer_describe(nmz_net_layer((nmz_net *)net, a->layer), desc, dn);
        if (strlen(desc) < dn - 1 || dn > SIZE_MAX / 2) break;
        dn *= 2;
    }
    ex_printf("\nlayer %d: %s\n", a->layer, desc ? desc : "?");
    free(desc);
    ex_printf("  %-16s %7s   %8s %8s %8s %8s    (share of all %" PRId64 " values)\n", "gate", "mean", "< 0.1", "0.1-0.5",
           "0.5-0.9", "> 0.9", total);
    for (k = 0; k < (a->lstm ? 4 : 3); k++) {
        double sum = 0;
        if (k == 2) continue;
        for (j = 0; j < H; j++) sum += a->unit_sum[(size_t)k * H + j];
        ex_printf("  %-16s %7.3f   %7.1f%% %7.1f%% %7.1f%% %7.1f%%\n", a->lstm ? lnames[k] : gnames[k], sum / (double)total,
               100.0 * a->hist[k][0] / total, 100.0 * a->hist[k][1] / total, 100.0 * a->hist[k][2] / total,
               100.0 * a->hist[k][3] / total);
    }
    /* per-unit mean of the keep gate (f, or z) */
    {
        int64_t bins[10] = {0}, mx = 1;
        double *m = malloc((size_t)H * sizeof *m);
        if (!m) return;
        for (j = 0; j < H; j++) {
            int b;
            m[j] = a->unit_sum[(size_t)keep * H + j] / (double)a->steps;
            b = (int)(m[j] * 10);
            if (b > 9) b = 9;
            if (b < 0) b = 0;
            if (++bins[b] > mx) mx = bins[b];
            open += m[j] > 0.9;
            closed += m[j] < 0.1;
        }
        ex_printf("\n  mean %s per %s (%" PRId64 " %ss): how much of its state each one keeps per step\n",
               a->lstm ? "forget gate f" : "update gate z", a->lstm ? "cell" : "unit", H, a->lstm ? "cell" : "unit");
        for (k = 0; k < 10; k++) {
            int n = (int)(40.0 * bins[k] / mx + 0.5), q;
            ex_printf("    %.1f-%.1f %4" PRId64 " ", k / 10.0, (k + 1) / 10.0, bins[k]);
            for (q = 0; q < n; q++) ex_fputs(sym("█", "#"));
            if (k == 0 && bins[k]) ex_printf("  <- reset at almost every step");
            if (k == 9 && bins[k]) ex_printf("  <- long memory");
            ex_printf("\n");
        }
        ex_printf("  mostly open (mean > 0.9): %" PRId64 " of %" PRId64 "; mostly closed (mean < 0.1): %" PRId64 " of %" PRId64 "\n", open, H,
                  closed, H);
        /* the five most open */
        for (k = 0; k < 5 && k < H; k++) {
            int64_t best = -1;
            for (j = 0; j < H; j++) {
                int used = 0, q;
                for (q = 0; q < nt; q++) used |= top[q] == j;
                if (!used && (best < 0 || m[j] > m[best])) best = j;
            }
            top[nt++] = best;
        }
        ex_printf("  longest memory (a state that is only multiplied by %s halves after ln 0.5 / ln %s steps):\n",
               a->lstm ? "f" : "z", a->lstm ? "f" : "z");
        for (k = 0; k < nt; k++) {
            double f = m[top[k]], half = f > 0 && f < 1 ? log(0.5) / log(f) : INFINITY;
            ex_printf("    %s %4" PRId64 "   mean %s = %.3f   half-life ~ %s%.1f steps\n", a->lstm ? "cell" : "unit", top[k] + 1,
                   a->lstm ? "f" : "z", f, isinf(half) ? ">" : "", isinf(half) ? 1e6 : half);
        }
        free(m);
    }
}

nmz_status nmz_explain_gates(const nmz_gate_stats *gs, const nmz_net *net, const nmz_explain_opts *o, nmz_line_fn print,
                             void *user) {
    nmz__ex_view v;
    int i;
    if (!gs || !net) return nmz__fail(NMZ_ERR_ARG, "nmz_explain_gates: bad arguments");
    nmz__ex_begin(&v, o, print, user);
    for (i = 0; i < gs->n; i++) print_gate_block(&gs->layers[i], net);
    return nmz__ex_end(&v);
}

nmz_status nmz_explain_attention(const nmz_attn_stats *as, const int *ids, int layer_n, int head_n, const nmz_net *net,
                                 const nmz_explain_opts *o, nmz_line_fn print, void *user) {
    nmz__ex_view v;
    nmz_tensor w = NMZ_TENSOR_EMPTY;
    nmz__units u = nmz__net_units(net);
    int64_t shape[4], T;
    if (!as || !ids || !net || !as->weights || as->T < 1)
        return nmz__fail(NMZ_ERR_ARG, "nmz_explain_attention: bad arguments (no weights for the heatmap?)");
    T = as->T;
    shape[0] = shape[1] = 1;
    shape[2] = shape[3] = T;
    if (nmz_tensor_init(&w, 4, shape) != NMZ_OK) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    memcpy(w.data, as->weights, (size_t)T * (size_t)T * sizeof *w.data);
    nmz__ex_begin(&v, o, print, user);
    ex_printf("\nHEATMAP   layer %d, head %d, the first window\n", layer_n, head_n);
    attn_heatmap(&w, 0, 0, ids, &u, 0, !v.o.full && T > 64 ? 64 : T);
    if (!v.o.full && T > 64) ex_printf("  (the first 64 of %" PRId64 " positions; --full shows all)\n", T);
    ex_printf("\nWHAT EACH HEAD ATTENDS TO   measured over the whole text\n");
    attn_stats_print(as, net);
    nmz_tensor_free(&w);
    return nmz__ex_end(&v);
}
