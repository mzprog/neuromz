/* attn.c — what a Transformer's attention does, with real numbers.
 *
 *   trace --text "..." on a model with attention prints:
 *     1. the input, every character's embedding e_t and position vector p_t
 *     2. ONE QUERY POSITION, one layer, one head: the query q, every earlier
 *        key k_j, the raw score q·k_j/√d, which later positions the mask
 *        blocks, the softmax weights as bars labelled with the characters,
 *        why the winner wins (the largest terms of q·k), and the weighted sum
 *        of the values
 *     3. the same position in every head of that layer
 *     4. a heatmap of query × key positions with the characters on both axes
 *     5. what every head mostly attends to — inferred from the measured
 *        weights (previous character, itself, start of the word, …)
 *     6. the residual stream at that position: how much each block's
 *        attention and feed-forward change it
 *     7. the next-character prediction, the direct gradient path, the update
 *   `show attention` prints 4 and 5 for any text.
 *
 * A model that reads BPE tokens shows them where a character model shows its characters: a token's text in prose
 * and tables (cut to 10 columns, a space as '␣'), its first character where a heatmap axis gives one column to a
 * position.
 *
 * Arabic on the heatmap axes: one character per column. Terminals that apply
 * the bidirectional algorithm would reverse a run of Arabic letters and join
 * them into one word, so every Arabic letter is followed by ZWNJ (U+200C: do
 * not join) and LRM (U+200E: left-to-right), and lines start with LRM — both
 * are zero-width. Combining marks (harakat) get a dotted circle, so they take
 * one column. --ascii prints '.' for every non-ASCII character instead. */
#include "explain.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static const char *nm(double v) {
    static NMZ_THREAD_LOCAL char pool[64][32];
    static NMZ_THREAD_LOCAL int k = 0;
    char *b = pool[k++ % 64];
    return fmt_num(b, sizeof pool[0], v);
}

static const char *n3(double v) {
    static NMZ_THREAD_LOCAL char pool[64][24];
    static NMZ_THREAD_LOCAL int k = 0;
    char *b = pool[k++ % 64];
    if (v != 0 && (fabs(v) < 1e-3 || fabs(v) >= 1e4))
        snprintf(b, sizeof pool[0], "%.2e", v);
    else
        snprintf(b, sizeof pool[0], "%.3f", v);
    return b;
}

static void section(const char *title) {
    ex_printf("\n");
    print_rule();
    ex_printf("%s\n", title);
}

/* ------------------------------------------------------------ characters */

static int is_arabic(uint32_t cp) {
    return (cp >= 0x0600 && cp <= 0x06FF) || (cp >= 0x0750 && cp <= 0x077F) || (cp >= 0x08A0 && cp <= 0x08FF) ||
           (cp >= 0xFB50 && cp <= 0xFDFF) || (cp >= 0xFE70 && cp <= 0xFEFF);
}

static int is_mark(uint32_t cp) {
    return (cp >= 0x0300 && cp <= 0x036F) || (cp >= 0x064B && cp <= 0x065F) || cp == 0x0670 ||
           (cp >= 0x06D6 && cp <= 0x06ED);
}

/* the character a unit shows in one column: a character; a token's first one after its leading white space (most
 * words' tokens begin with a space), its first one when it is all white space ('.' for a byte that is no whole
 * character) */
static uint32_t cp_of(const nmz__units *un, int id) {
    size_t len = 0, i = 0;
    const unsigned char *b;
    uint32_t cp = 0x7f;
    if (un->v) return id >= 0 && id < un->v->size ? un->v->codepoints[id] : '?';
    b = un->bpe ? nmz_bpe_token(un->bpe, id, &len) : NULL;
    if (!b) return 0x7f;
    while (i < len && (b[i] == ' ' || b[i] == '\t' || b[i] == '\n' || b[i] == '\r')) i++;
    if (i == len) i = 0;
    return nmz__utf8_one(b + i, len - i, &cp) ? cp : 0x7f;
}

/* the columns of a unit's cell in a table: a character's one, a token's text up to 10 */
static int attn_cell(const nmz__units *un) { return un->bpe ? 10 : 1; }

static const char *noun(const nmz__units *un) { return nmz__units_noun(un, 0); }

/* exactly one display column */
void attn_put_char(const nmz__units *un, int id) {
    uint32_t cp = cp_of(un, id);
    char u[5];
    if (print_is_ascii()) {
        ex_putchar(cp == ' ' ? '_' : cp == '\n' ? '~' : cp > 0x20 && cp < 0x7f ? (int)cp : '.');
        return;
    }
    if (cp == ' ') ex_fputs("␣");
    else if (cp == '\n') ex_fputs("⏎");
    else if (cp < 0x20 || cp == 0x7f) ex_putchar('.');
    else if (is_mark(cp)) {
        nmz_utf8_encode(cp, u);
        ex_printf("◌%s\xe2\x80\x8e", u);
    } else if (is_arabic(cp)) {
        nmz_utf8_encode(cp, u);
        ex_printf("%s\xe2\x80\x8c\xe2\x80\x8e", u); /* ZWNJ + LRM: no joining, no reordering */
    } else {
        nmz_utf8_encode(cp, u);
        ex_fputs(u);
    }
}

void attn_line_start(void) {
    if (!print_is_ascii()) ex_fputs("\xe2\x80\x8e"); /* LRM: the line is left-to-right */
}

/* a unit whole: a character in its column (Arabic kept LTR-safe), a token's text */
static void put_unit(const nmz__units *un, int id) {
    if (!un->bpe) attn_put_char(un, id);
    else ex_fputs(nmz__ex_label(un, id));
}

/* a unit in a cell of w columns, padded: a token longer than that is cut, its last column an ellipsis */
static void put_cell(const nmz__units *un, int id, int w) {
    const char *s;
    int c = 1;
    size_t i = 0;
    if (!un->bpe) {
        attn_put_char(un, id);
    } else if ((c = ex_cols(s = nmz__ex_label(un, id))) <= w) {
        ex_fputs(s);
    } else {
        for (c = 0; s[i] && c < w - 1; c++) /* the first w - 1 characters, then the ellipsis */
            for (i++; ((unsigned char)s[i] & 0xC0) == 0x80; i++) {}
        ex_printf("%.*s%s", (int)i, s, sym("…", "~"));
        c = w;
    }
    for (; c < w; c++) ex_putchar(' ');
}

/* a unit in quotes for prose, e.g. 'e' or '␣the' */
static void put_quoted(const nmz__units *un, int id) {
    ex_putchar('\'');
    put_unit(un, id);
    ex_putchar('\'');
}

/* ------------------------------------------------------- finding events */

/* the n-th (1-based) layer with an attention event; *idx gets its net index */
static const nmz_trace_event *attn_event(const nmz_trace_recorder *rec, int n, int *count) {
    size_t i;
    int seen = -1, k = 0;
    const nmz_trace_event *hit = NULL;
    for (i = 0; i < nmz_trace_recorder_count(rec); i++) {
        const nmz_trace_event *ev = nmz_trace_recorder_get(rec, i);
        if (!nmz__is_attention_event(ev)) continue;
        if (ev->layer != seen) {
            seen = ev->layer;
            k++;
            if (k == n) hit = ev;
        }
    }
    if (count) *count = k;
    return hit;
}

static const nmz_trace_event *find_ev(const nmz_trace_recorder *rec, nmz_trace_phase ph, const char *type, int nth) {
    size_t i;
    for (i = 0; i < nmz_trace_recorder_count(rec); i++) {
        const nmz_trace_event *ev = nmz_trace_recorder_get(rec, i);
        if (ev->phase == ph && !strcmp(ev->layer_type, type) && nth-- == 0) return ev;
    }
    return NULL;
}

static double norm(const float *v, int64_t n) {
    double s = 0;
    int64_t i;
    for (i = 0; i < n; i++) s += (double)v[i] * v[i];
    return sqrt(s);
}

static void vec(const float *v, int64_t n, int show) {
    int64_t i;
    ex_printf("[");
    for (i = 0; i < n && i < show; i++) ex_printf("%s%s", i ? ", " : "", n3(v[i]));
    ex_printf(n > show ? ", ...]" : "]");
}

static void wbar(double w, int width) {
    int n = (int)(w * width + 0.5), i;
    for (i = 0; i < n; i++) ex_fputs(sym("█", "#"));
    if (n == 0 && w > 0.005) ex_fputs(sym("▏", "|"));
}

/* ------------------------------------------------------------- patterns */

/* the library's kinds of key position (nmz_net_attention_stats), in its order: the words before and after the
 * unit's name ("character", "token"), or the whole name (no unit) */
static const char *const k_pat[NMZ_ATTN_PATTERNS][2] = {{"itself", NULL},
                                                        {"the previous ", ""},
                                                        {"the ", " two back"},
                                                        {"earlier copies of the same ", ""},
                                                        {"the ", " after an earlier copy (what came next last time)"},
                                                        {"the start of the current word", NULL},
                                                        {"the last space or punctuation", NULL},
                                                        {"the first position of the window", NULL},
                                                        {"far back (more than 16 positions)", NULL}};

static const char *pattern(int p, const nmz__units *un) {
    static NMZ_THREAD_LOCAL char pool[2][96];
    static NMZ_THREAD_LOCAL int k = 0;
    char *b = pool[k++ % 2];
    if (!k_pat[p][1]) return k_pat[p][0];
    snprintf(b, sizeof pool[0], "%s%s%s", k_pat[p][0], noun(un), k_pat[p][1]);
    return b;
}

/* the pattern with the largest excess over uniform attention */
static int best_pattern(const nmz_attn_layer *a, int h, int skip, double *mass, double *base) {
    int p, best = -1;
    double be = -1;
    for (p = 0; p < NMZ_ATTN_PATTERNS; p++) {
        double m = a->mass[h * NMZ_ATTN_PATTERNS + p] / a->queries, u = a->base[h * NMZ_ATTN_PATTERNS + p] / a->queries;
        if (p == skip) continue;
        if (m - u > be) {
            be = m - u;
            best = p;
            *mass = m;
            *base = u;
        }
    }
    return best;
}

void attn_stats_print(const nmz_attn_stats *ap, const nmz_net *net) {
    const nmz__units un = nmz__net_units(net);
    int i, h;
    if (!ap || ap->n == 0) return;
    if (cli_explain()) /* the legend: --explain */
    ex_printf("  For every head: the share of its attention on each kind of earlier position, averaged over the\n"
           "  queries of this text, against what uniform attention would give. The label is the kind with the\n"
           "  largest excess; \"span\" = e^entropy, the number of positions it effectively looks at.\n\n");
    for (i = 0; i < ap->n; i++) {
        const nmz_attn_layer *a = &ap->layers[i];
        int nth = 0, k;
        for (k = 0; k <= a->layer && k < nmz_net_layer_count(net); k++)
            nth += nmz_layer_has_attention(nmz_net_layer((nmz_net *)net, k));
        if (a->queries == 0) continue;
        for (h = 0; h < a->heads; h++) {
            double m1 = 0, u1 = 0, m2 = 0, u2 = 0;
            int p1 = best_pattern(a, h, -1, &m1, &u1), p2 = best_pattern(a, h, p1, &m2, &u2);
            double span = exp(a->entropy[h] / a->queries), top = a->top[h] / a->queries;
            ex_printf("  layer %d head %d  ", nth, h + 1);
            if (m1 - u1 < 0.1)
                ex_printf("spread out: no single kind of position stands out (best: %s %.0f%%, uniform %.0f%%)", pattern(p1, &un),
                       100 * m1, 100 * u1);
            else
                ex_printf("%s: %.0f%% (uniform %.0f%%)", pattern(p1, &un), 100 * m1, 100 * u1);
            if (m1 - u1 >= 0.1 && p2 >= 0 && m2 - u2 >= 0.05) ex_printf(";  then %s %.0f%%", pattern(p2, &un), 100 * m2);
            ex_printf("\n                  span %.1f positions, top weight %.2f on average\n", span, top);
        }
    }
}

/* ------------------------------------------------------------- heatmap */

/* weights [H, T, Tk] of one row b; head h; positions [from, to) on both axes. A key right of the diagonal is shown
 * when the query saw it (attn=full or a prefix: its weight is not 0), else left blank (a causal layer's: the future) */
void attn_heatmap(const nmz_tensor *w, int64_t b, int h, const int *ids, const nmz__units *un, int64_t from, int64_t to) {
    const int64_t H = w->shape[1], T = w->shape[2], Tk = w->shape[3];
    const int cw = attn_cell(un);
    int64_t t, j;
    int ahead = 0;
    double mx = 1e-12;
    for (t = from; t < to; t++)
        for (j = from; j < to; j++) {
            double a = w->data[(((size_t)b * H + h) * T + t) * Tk + j];
            if (a > mx) mx = a;
            if (j > t && a > 0) ahead = 1;
        }
    if (cli_explain())
        ex_printf("  rows = query positions (the %s being read), columns = key positions it may look at;\n"
               "  '%c' = 0 ... '%c' = %s (the largest weight shown); %s\n%s\n",
               noun(un), heat_char(0, 0, 1), heat_char(1, 0, 1), n3(mx),
               ahead ? "a blank cell is a key the query does not see" : "right of the diagonal is masked (the future)",
               un->bpe ? "  a row names its token; a column is headed by its token's first character after a leading space\n"
                       : "");
    else
        ex_printf("  rows: queries, columns: keys%s; '%c' = 0 ... '%c' = %s\n\n",
                  un->bpe ? " (headed by each token's first letter)" : "", heat_char(0, 0, 1), heat_char(1, 0, 1), n3(mx));
    if (to - from > 10) { /* a ruler: tens and units of the key position */
        attn_line_start();
        ex_printf("  %*s ", 7 + cw, "");
        for (j = from; j < to; j++) ex_putchar(j % 10 == 0 ? (char)('0' + (j / 10) % 10) : ' ');
        ex_printf("\n");
    }
    attn_line_start();
    ex_printf("  %*s ", 7 + cw, "");
    for (j = from; j < to; j++) attn_put_char(un, ids[j]);
    ex_printf("\n");
    for (t = from; t < to; t++) {
        attn_line_start();
        ex_printf("  %4" PRId64 " ", t);
        put_cell(un, ids[t], cw);
        ex_printf("   ");
        for (j = from; j < to; j++) {
            const float a = w->data[(((size_t)b * H + h) * T + t) * Tk + j];
            ex_putchar(j > t && !(a > 0) ? ' ' : heat_char(a, 0, mx));
        }
        ex_printf("\n");
    }
}

/* ----------------------------------------------------------- the trace */

static NMZ_THREAD_LOCAL int g_rows = 24;

static void one_position(const nmz_trace_event *ev, const nmz__units *un, const int *ids, int64_t p, int h, int full) {
    const nmz_tensor *q = nmz_trace_find(ev, "q"), *k = nmz_trace_find(ev, "k"), *vv = nmz_trace_find(ev, "v");
    const nmz_tensor *sc = nmz_trace_find(ev, "scores"), *w = nmz_trace_find(ev, "weights"),
                     *cx = nmz_trace_find(ev, "context");
    double dd = 0, hh = 0, kk = 0, pf = 0;
    int H, K, kh;
    int64_t d, T, Tk, E, KE, j, shown = 0, *order = NULL, n, best = 0, i;
    const float *qp, *wr, *sr;
    nmz_trace_scalar_get(ev, "head_dim", &dd);
    nmz_trace_scalar_get(ev, "heads", &hh);
    nmz_trace_scalar_get(ev, "kv_heads", &kk);
    nmz_trace_scalar_get(ev, "prefix", &pf); /* the positions that saw one another (attn=full, a prefix) */
    H = (int)hh;
    K = kk >= 1 ? (int)kk : H; /* shared key | value heads: query head h reads key | value head h / (H / K) */
    kh = h / (H / K);
    d = (int64_t)dd;
    T = w->shape[2];
    Tk = w->shape[3];
    E = H * d;
    KE = K * d;
    qp = q->data + (size_t)p * E + (size_t)h * d;
    wr = w->data + ((size_t)h * T + p) * Tk;
    sr = sc->data + ((size_t)h * T + p) * Tk;
    n = p + 1 > (int64_t)pf ? p + 1 : (int64_t)pf; /* the keys it saw: 0 … n − 1 */
    for (j = 1; j < n; j++)
        if (wr[j] > wr[best]) best = j;
    ex_printf("  query position %" PRId64 " = ", p);
    put_quoted(un, ids[p]);
    ex_printf(" (the model has read up to here and predicts the next %s)\n", noun(un));
    if (!strcmp(ev->layer_type, "rope_attention"))
        ex_printf("  q = x%sW_q, k = x%sW_k, each rotated by its position (RoPE)%s; head %d of %d reads key | value head "
                  "%d of %d\n  (%" PRId64 " numbers per head):  q = ",
                  sym("·", "*"), sym("·", "*"), cli_explain() ? ", so q·k sees how far apart two positions are" : "", h + 1, H,
                  kh + 1, K, d);
    else
        ex_printf("  q = x%sW_q + b_q   (%" PRId64 " numbers per head; head %d's part):  q = ", sym("·", "*"), d, h + 1);
    vec(qp, d, 8);
    ex_printf("\n\n  for every position j <= %" PRId64 ":  score s_j = q%sk_j / %s%" PRId64 " = q%sk_j / %s,  weight a_j = e^s_j / %s e^s_i\n\n",
           n - 1, sym("·", "."), sym("√", "sqrt "), d, sym("·", "."), n3(sqrt((double)d)), sym("Σ", "sum"));
    ex_printf("     j  %-*s  k_j (first 3)                     score s_j   weight a_j\n", attn_cell(un) > 4 ? attn_cell(un) : 4,
              un->bpe ? "token" : "char");
    order = malloc((size_t)n * sizeof *order);
    if (!order) return;
    for (j = 0; j < n; j++) order[j] = j;
    if (!full && n > g_rows) { /* keep the g_rows heaviest, in position order */
        for (i = 0; i < g_rows; i++) {
            int64_t m = i, t2;
            for (j = i + 1; j < n; j++)
                if (wr[order[j]] > wr[order[m]]) m = j;
            t2 = order[i], order[i] = order[m], order[m] = t2;
        }
        for (i = 1; i < g_rows; i++) { /* insertion sort by position */
            int64_t key = order[i];
            for (j = i - 1; j >= 0 && order[j] > key; j--) order[j + 1] = order[j];
            order[j + 1] = key;
        }
        shown = g_rows;
    } else {
        shown = n;
    }
    for (i = 0; i < shown; i++) {
        const float *kj;
        char kb[64];
        j = order[i];
        kj = k->data + (size_t)j * KE + (size_t)kh * d;
        snprintf(kb, sizeof kb, "[%s, %s, %s%s]", n3(kj[0]), d > 1 ? n3(kj[1]) : "", d > 2 ? n3(kj[2]) : "",
                 d > 3 ? ", ..." : "");
        attn_line_start();
        ex_printf("  %4" PRId64 "  ", j);
        put_cell(un, ids[j], attn_cell(un) > 4 ? attn_cell(un) : 4);
        ex_printf("  %-32s %9s   %8s  ", kb, n3(sr[j]), n3(wr[j]));
        wbar(wr[j], 30);
        ex_printf(j == best ? "  <- largest\n" : "\n");
    }
    if (shown < n) ex_printf("  (%" PRId64 " smaller weights not shown; --full lists all %" PRId64 " positions)\n", n - shown, n);
    if (n < T) {
        ex_printf("  %4" PRId64 "..%-4" PRId64 " masked: ", n, T - 1);
        for (j = n; j < T && j < n + 20; j++) put_unit(un, ids[j]);
        ex_printf("%s -> score -%s, weight 0 (a position may not look at the future)\n", T > n + 20 ? "..." : "",
               sym("∞", "inf"));
    }
    free(order);
    { /* why the winner wins: the largest terms of q·k */
        const float *kb = k->data + (size_t)best * KE + (size_t)kh * d;
        int64_t top[3] = {-1, -1, -1}, m;
        int r;
        ex_printf("\n  why ");
        put_quoted(un, ids[best]);
        ex_printf(" at %" PRId64 ": q%sk = %s q_d%sk_d = %s; the largest terms:", best, sym("·", "."), sym("Σ", "sum"),
               sym("·", "*"), n3(sr[best] * sqrt((double)d)));
        for (r = 0; r < 3 && r < d; r++) {
            int64_t bm = -1;
            for (m = 0; m < d; m++) {
                if (m == top[0] || m == top[1]) continue;
                if (bm < 0 || fabs((double)qp[m] * kb[m]) > fabs((double)qp[bm] * kb[bm])) bm = m;
            }
            top[r] = bm;
            ex_printf("%s d=%" PRId64 ": %s%s%s = %s", r ? "," : "", bm + 1, n3(qp[bm]), sym("·", "*"), n3(kb[bm]),
                   n3((double)qp[bm] * kb[bm]));
        }
        ex_printf("\n");
    }
    { /* the weighted sum */
        const float *c = cx->data + (size_t)p * E + (size_t)h * d;
        int64_t top[3] = {-1, -1, -1}, m;
        int r;
        ex_printf("\n  context c = %s_j a_j%sv_j  (the values, mixed by the weights) = ", sym("Σ", "sum"), sym("·", "*"));
        vec(c, d, 8);
        ex_printf("\n  the largest contributions a_j%sv_j:\n", sym("·", "*"));
        for (r = 0; r < 3 && r <= p; r++) {
            int64_t bm = -1;
            for (m = 0; m <= p; m++) {
                if (m == top[0] || m == top[1]) continue;
                if (bm < 0 || wr[m] > wr[bm]) bm = m;
            }
            top[r] = bm;
            {
                const float *vj = vv->data + (size_t)bm * KE + (size_t)kh * d;
                float tmp[8];
                int64_t q2;
                for (q2 = 0; q2 < d && q2 < 8; q2++) tmp[q2] = wr[bm] * vj[q2];
                attn_line_start();
                ex_printf("    %s %s%s v_%" PRId64 " = ", n3(wr[bm]), sym("·", "*"), "", bm);
                vec(tmp, d < 8 ? d : 8, 4);
                ex_printf("   (");
                put_unit(un, ids[bm]);
                ex_printf(")\n");
            }
        }
    }
}

static void all_heads(const nmz_trace_event *ev, const nmz__units *un, const int *ids, int64_t p) {
    const nmz_tensor *w = nmz_trace_find(ev, "weights");
    int64_t H = w->shape[1], T = w->shape[2], Tk = w->shape[3], h, j;
    int r;
    for (h = 0; h < H; h++) {
        const float *wr = w->data + ((size_t)h * T + p) * Tk;
        int64_t top[3] = {-1, -1, -1};
        attn_line_start();
        ex_printf("  head %" PRId64 ":", h + 1);
        for (r = 0; r < 3 && r <= p; r++) {
            int64_t bm = -1;
            for (j = 0; j <= p; j++) {
                if (j == top[0] || j == top[1]) continue;
                if (bm < 0 || wr[j] > wr[bm]) bm = j;
            }
            top[r] = bm;
            ex_printf("   ");
            put_quoted(un, ids[bm]);
            ex_printf("@%" PRId64 " %s", bm, n3(wr[bm]));
        }
        ex_printf("\n");
    }
}

static void residual(const nmz_trace_recorder *rec, int64_t p) {
    int k;
    const nmz_trace_event *b;
    ex_printf("  each block adds to the vector it receives (the residual stream): h = x + attn, y = h + ffn\n\n");
    ex_printf("  %-8s %8s %10s %8s %10s %8s %10s %12s\n", "block", "|x|", "+|attn|", "|h|", "+|ffn|", "|y|",
           "cos(x,y)", "attn share");
    for (k = 0; (b = find_ev(rec, NMZ_TRACE_FORWARD, "block", k)) != NULL; k++) {
        const nmz_tensor *x = nmz_trace_find(b, "x"), *ao = nmz_trace_find(b, "attn_out"), *hh = nmz_trace_find(b, "h"),
                         *fo = nmz_trace_find(b, "ffn_out"), *y = nmz_trace_find(b, "y");
        int64_t D = x->shape[2], i;
        const float *xv = x->data + (size_t)p * D, *yv = y->data + (size_t)p * D;
        double na = norm(ao->data + (size_t)p * D, D), nf = norm(fo->data + (size_t)p * D, D), dot = 0;
        for (i = 0; i < D; i++) dot += (double)xv[i] * yv[i];
        ex_printf("  %-8d %8s %10s %8s %10s %8s %10s %11.0f%%\n", k + 1, n3(norm(xv, D)), n3(na),
               n3(norm(hh->data + (size_t)p * D, D)), n3(nf), n3(norm(yv, D)), n3(dot / (norm(xv, D) * norm(yv, D) + 1e-30)),
               100.0 * na / (na + nf + 1e-30));
    }
    ex_printf("  (|.| = length of the vector; cos(x,y) near 1 = the block only nudged its direction)\n");
}

void print_attn_trace(const nmz_trace_recorder *rec, const nmz__units *un, const print_opts *o, int64_t pos, int attn_n,
                      int head, const double *grad_e, const nmz_net *net) {
    const nmz_trace_event *emb = find_ev(rec, NMZ_TRACE_FORWARD, "embedding", 0);
    const nmz_trace_event *pe = find_ev(rec, NMZ_TRACE_FORWARD, "posenc", 0);
    const nmz_trace_event *loss = find_ev(rec, NMZ_TRACE_LOSS, "loss", 0), *ev, *soft = NULL;
    const nmz_tensor *idt, *e, *P = NULL, *tg = NULL, *pr = NULL;
    int64_t T, D, t, p;
    int k, *ids, *tgt, n_attn = 0, H, h, nv = nmz__units_count(un), cw = attn_cell(un);
    double L = NAN, hh = 0;
    char title[200];
    if (!emb) {
        ex_printf("(no embedding layer: nothing to show)\n");
        return;
    }
    g_rows = o->full ? 1 << 30 : 24;
    idt = nmz_trace_find(emb, "ids");
    e = nmz_trace_find(emb, "e");
    T = idt->shape[1];
    D = e->shape[2];
    ids = malloc((size_t)T * sizeof *ids);
    tgt = malloc((size_t)T * sizeof *tgt);
    if (!ids || !tgt) {
        free(ids);
        free(tgt);
        return;
    }
    for (t = 0; t < T; t++) ids[t] = (int)idt->data[t];
    if (pe) P = nmz_trace_find(pe, "P");
    for (k = 0; (ev = find_ev(rec, NMZ_TRACE_FORWARD, "activation", k)) != NULL; k++)
        if (ev->detail && !strcmp(ev->detail, "softmax")) soft = ev;
    if (soft) pr = nmz_trace_find(soft, "a");
    if (loss) {
        tg = nmz_trace_find(loss, "t");
        nmz_trace_scalar_get(loss, "L", &L);
    }
    for (t = 0; t < T; t++) {
        tgt[t] = -1;
        if (tg)
            for (k = 0; k < nv; k++)
                if (tg->data[(size_t)t * nv + k] > 0.5f) tgt[t] = k;
    }
    ev = attn_event(rec, attn_n > 0 ? attn_n : 1, &n_attn);
    if (!ev) {
        ex_printf("(no attention layer number %d; the model has %d)\n", attn_n, n_attn);
        free(ids);
        free(tgt);
        return;
    }
    nmz_trace_scalar_get(ev, "heads", &hh);
    H = (int)hh;
    p = pos >= 0 && pos < T ? pos : T - 1;
    if (head >= 0 && head < H) {
        h = head;
    } else { /* the most decisive head at that position */
        const nmz_tensor *w = nmz_trace_find(ev, "weights");
        double bm = -1;
        int64_t j;
        h = 0;
        for (k = 0; k < H; k++)
            for (j = 0; j <= p; j++)
                if (w->data[((size_t)k * T + p) * w->shape[3] + j] > bm) bm = w->data[((size_t)k * T + p) * w->shape[3] + j], h = k;
    }

    ex_printf("\n");
    for (k = 0; k < (tg ? 2 : 1); k++) { /* the input, and under it the target: a position's two units in one column */
        attn_line_start();
        ex_printf(k ? "target:" : "input :");
        for (t = 0; t < T; t++) {
            int wi = un->bpe ? ex_cols(nmz__ex_label(un, ids[t])) : 1, /* (a character: one column) */
                wt = tgt[t] < 0 ? 0 : un->bpe ? ex_cols(nmz__ex_label(un, tgt[t])) : 1,
                pad = (wi > wt ? wi : wt) - (k ? wt : wi);
            ex_putchar(' ');
            if (k == 0) put_unit(un, ids[t]);
            else if (tgt[t] >= 0) put_unit(un, tgt[t]);
            for (; pad > 0; pad--) ex_putchar(' ');
        }
        ex_printf("\n");
    }
    ex_printf("(the target is the input shifted by one %s: every position predicts the next one, at once)\n", noun(un));

    snprintf(title, sizeof title, "EMBEDDING + POSITION   x_t = e_t + p_t: what the %s is, plus where it is", noun(un));
    section(title);
    ex_printf("  e_t = W_emb[id_t] (%" PRId64 " numbers)%s\n", D,
           pe ? (strcmp(pe->detail, "learned") ? ";  p_t = sinusoidal position code (fixed)" : ";  p_t = learned row t of P")
           : !strcmp(ev->layer_type, "rope_attention") ? ";  p_t = 0: positions enter attention as rotations (RoPE)"
                                                        : ";  (no position encoding)");
    for (t = 0; t < T && t < (o->full ? T : 12); t++) {
        attn_line_start();
        ex_printf("  t=%-3" PRId64 " ", t);
        put_cell(un, ids[t], cw);
        ex_printf("  e = ");
        vec(e->data + (size_t)t * D, D, 4);
        if (P) {
            ex_printf("   p = ");
            vec(P->data + (size_t)t * D, D, 4);
        }
        ex_printf("\n");
    }
    if (!o->full && T > 12) ex_printf("  %s %" PRId64 " more positions (use --full)\n", sym("…", "..."), T - 12);

    snprintf(title, sizeof title, "ATTENTION AT ONE POSITION   layer %d of %d, head %d of %d (--layer, --head, --pos)",
             attn_n > 0 ? attn_n : 1, n_attn, h + 1, H);
    section(title);
    one_position(ev, un, ids, p, h, o->full);

    snprintf(title, sizeof title, "ALL HEADS OF LAYER %d AT POSITION %" PRId64 "   the three positions each head weighs most",
             attn_n > 0 ? attn_n : 1, p);
    section(title);
    all_heads(ev, un, ids, p);

    snprintf(title, sizeof title, "ATTENTION HEATMAP   layer %d, head %d", attn_n > 0 ? attn_n : 1, h + 1);
    section(title);
    {
        int64_t from = !o->full && T > 64 ? T - 64 : 0;
        attn_heatmap(nmz_trace_find(ev, "weights"), 0, h, ids, un, from, T);
        if (from) ex_printf("  (the last 64 positions; --full shows all %" PRId64 ")\n", T);
    }

    section("WHAT EACH HEAD ATTENDS TO   inferred from the weights on this text (`show attention --data FILE`\n"
            "for a longer text)");
    {
        nmz_attn_stats ap;
        size_t i;
        memset(&ap, 0, sizeof ap);
        for (i = 0; i < nmz_trace_recorder_count(rec); i++)
            if (nmz__attn_stats_add_units(&ap, nmz_trace_recorder_get(rec, i), ids, un) != NMZ_OK) break;
        attn_stats_print(&ap, net);
        nmz_attn_stats_free(&ap);
    }

    snprintf(title, sizeof title, "THE RESIDUAL STREAM AT POSITION %" PRId64, p);
    section(title);
    residual(rec, p);

    if (pr) {
        const int V = (int)pr->shape[2]; /* the vocabulary: at most NMZ_MAX_VOCAB */
        int idx[5], r, j;
        const float *row = pr->data + (size_t)p * V;
        section("THE PREDICTION   softmax of the output at that position");
        for (r = 0; r < 5 && r < V; r++) {
            idx[r] = -1;
            for (j = 0; j < V; j++) {
                int used = 0, q;
                for (q = 0; q < r; q++) used |= idx[q] == j;
                if (!used && (idx[r] < 0 || row[j] > row[idx[r]])) idx[r] = j;
            }
            attn_line_start();
            ex_printf("  ");
            put_quoted(un, idx[r]);
            ex_printf("  %s  ", n3(row[idx[r]]));
            wbar(row[idx[r]], 30);
            if (tgt[p] == idx[r]) ex_printf("   <- the actual next %s", noun(un));
            ex_printf("\n");
        }
        if (tgt[p] >= 0 && tgt[p] != idx[0] && tgt[p] != idx[1] && tgt[p] != idx[2] && tgt[p] != idx[3] &&
            tgt[p] != idx[4]) {
            int rank = 1;
            for (j = 0; j < V; j++) rank += row[j] > row[tgt[p]];
            attn_line_start();
            ex_printf("  the actual next %s ", noun(un));
            put_quoted(un, tgt[p]);
            ex_printf(": p = %s (rank %d of %d)\n", n3(row[tgt[p]]), rank, V);
        }
        if (!isnan(L))
            ex_printf("  L = mean over the %" PRId64 " positions of -log p(target) = %s   (perplexity %s)\n", T, nm(L), nm(exp(L)));
    }

    if (grad_e) {
        double ref = grad_e[T - 1] > 0 ? grad_e[T - 1] : 1;
        const nmz_tensor *w1 = nmz_trace_find(attn_event(rec, 1, NULL), "weights");
        section("THE GRADIENT PATH   the loss of the LAST prediction alone, at each position's input vector x_t");
        if (cli_explain())
        ex_printf("  |dL/dx_t| relative to the last position. Attention connects the last position to every earlier\n"
               "  one in one step, so the gradient does not have to pass through the positions in between (an RNN\n"
               "  multiplies it by W_hh and tanh' once per step). How much arrives follows the attention weights.\n\n");
        ex_printf("  %5s  %-*s %10s   %s\n", "back", cw > 4 ? cw : 4, un->bpe ? "token" : "char", "|dL/dx_t|",
                  "layer-1 weight of the last position (mean over heads)");
        int64_t bk;
        for (bk = 0; bk < T; bk++) {
            int64_t tt = T - 1 - bk, hq;
            double a = 0;
            if (!o->full && bk > 12 && bk != T - 1 && bk % 8) continue;
            if (w1)
                for (hq = 0; hq < w1->shape[1]; hq++)
                    a += w1->data[((size_t)hq * T + (T - 1)) * w1->shape[3] + tt] / w1->shape[1];
            attn_line_start();
            ex_printf("  %5" PRId64 "  ", bk);
            put_cell(un, ids[tt], cw > 4 ? cw : 4);
            ex_printf(" %10s   %s  ", n3(grad_e[tt] / ref), n3(a));
            wbar(a, 30);
            ex_printf("\n");
        }
        if (!o->full && T > 14) ex_printf("  (every 8th step after 12; --full prints all)\n");
    }
    free(ids);
    free(tgt);
}
