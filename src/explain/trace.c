/* trace.c — a recorded pass as readable formulas and tables (nmz_explain_trace).
 *
 * Every number the engine computed for one sample is printed next to the
 * formula that produced it, e.g.
 *     z_1 = b_1 + Σ_i x_i·W_i1 = 0.000 + 1.000·0.512 + 0.000·(-0.231) = 0.5120
 * Tensors are [1, n] (one sample) when called from `trace` / `step`. */
#include "explain.h"

#include <limits.h>
#include <math.h>
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>

const char *sym(const char *utf8, const char *ascii) { return print_is_ascii() ? ascii : utf8; }

#define S_SUM sym("Σ", "sum")
#define S_DOT sym("·", "*")
#define S_D sym("∂", "d")
#define S_DELTA sym("δ", "delta")
#define S_ETA sym("η", "lr")
#define S_MU sym("μ", "mu")
#define S_HALF sym("½", "1/2")
#define S_SIG sym("σ", "sigmoid")
#define S_LARROW sym("←", "<-")
#define S_RARROW sym("→", "->")
#define S_MINUS sym("−", "-")
#define S_SQ sym("²", "^2")
#define S_ALPHA sym("α", "alpha")
#define S_DOTS sym("…", "...")
#define S_UPD sym("Δ", "delta") /* a weight update (δ is a backprop error) */

const char *fmt_num(char *buf, size_t n, double v) {
    double a = fabs(v);
    if (v == 0.0 || (a >= 1e-4 && a < 1e5))
        snprintf(buf, n, "%.4f", v);
    else
        snprintf(buf, n, "%.3e", v);
    return buf;
}

/* Rotating pool so several numbers can be formatted in one printf. */
static const char *num(double v) {
    static NMZ_THREAD_LOCAL char pool[24][32];
    static NMZ_THREAD_LOCAL int k = 0;
    char *b = pool[k++ % 24];
    return fmt_num(b, sizeof pool[0], v);
}

/* number wrapped in parentheses when negative (for products) */
static const char *pnum(double v) {
    static NMZ_THREAD_LOCAL char pool[24][40];
    static NMZ_THREAD_LOCAL int k = 0;
    char *b = pool[k++ % 24];
    if (v < 0)
        snprintf(b, sizeof pool[0], "(%s)", num(v));
    else
        snprintf(b, sizeof pool[0], "%s", num(v));
    return b;
}

/* ---------------------------------------------------------- string builder */

/* a line built piece by piece (internal.h's nmz__sb): whole, or the view says it ran out of memory */
typedef nmz__sb sb;
#define sb_add nmz__sb_add
static const char *sb_str(sb *b) {
    if (b->oom && nmz__ex()) nmz__ex()->oom = 1;
    return nmz__sb_str(b);
}
#define sb_free nmz__sb_free

/* ------------------------------------------------------------------ helpers */

/* printf pads by bytes; pad UTF-8 text by characters instead */
static int display_width(const char *s) {
    int n = 0;
    for (; *s; s++)
        if (((unsigned char)*s & 0xC0) != 0x80) n++;
    return n;
}

static void rpad(const char *s, int w) {
    int k = w - display_width(s);
    while (k-- > 0) ex_putchar(' ');
    ex_fputs(s);
}

void print_rule(void) {
    ex_puts(print_is_ascii() ? "------------------------------------------------------------------------"
                 : "────────────────────────────────────────────────────────────────────────");
}

static int64_t width(const nmz_tensor *t) { return t ? nmz_tensor_cols(t) : 0; }
static float at(const nmz_tensor *t, int64_t i) { return t->data[i]; }

/* returns 1 if the row limit was hit (caller prints the ellipsis line) */
static int over_limit(int64_t i, int64_t n, const print_opts *o) {
    if (o->max_rows > 0 && i >= o->max_rows && n > o->max_rows) {
        ex_printf("    %s %" PRId64 " more row(s) not shown (use --full)\n", S_DOTS, n - o->max_rows);
        return 1;
    }
    return 0;
}

static void title(const nmz_trace_event *ev, const char *what) {
    ex_printf("\n[layer %d] %s\n", ev->layer, what);
}

void print_matrix(const char *name, const nmz_tensor *t, int64_t max_rows) { print_matrix_cols(name, t, max_rows, 12); }

/* max_cols 0: every column, in blocks of 12 (show weights --full) */
void print_matrix_cols(const char *name, const nmz_tensor *t, int64_t max_rows, int64_t max_cols) {
    int64_t rows, cols, i, j, j0, block = 12;
    if (!t) return;
    cols = nmz_tensor_cols(t);
    rows = nmz_tensor_rows(t);
    if (name) ex_printf("  %s  (%" PRId64 " x %" PRId64 ")\n", name, rows, cols);
    for (j0 = 0; j0 < cols; j0 += block) {
        int64_t j1 = j0 + block < cols ? j0 + block : cols;
        int more = max_cols > 0 && cols > max_cols;
        if (max_cols > 0 && j0 >= max_cols) break;
        if (max_cols == 0 && cols > block) ex_printf("  columns j=%" PRId64 "..%" PRId64 " of %" PRId64 "\n", j0 + 1, j1, cols);
        ex_printf("  %6s", "");
        for (j = j0; j < j1; j++) {
            char h[24];
            snprintf(h, sizeof h, "j=%" PRId64, j + 1);
            ex_printf(" %10s", h);
        }
        if (more) ex_printf("  %s (%" PRId64 " more columns: --full shows them, --csv FILE writes them)", S_DOTS, cols - max_cols);
        ex_printf("\n");
        for (i = 0; i < rows; i++) {
            if (max_rows > 0 && i >= max_rows) {
                ex_printf("    %s %" PRId64 " more row(s)\n", S_DOTS, rows - max_rows);
                break;
            }
            ex_printf("  i=%-4" PRId64, i + 1);
            for (j = j0; j < j1; j++) ex_printf(" %10s", num(t->data[(size_t)i * cols + j]));
            if (more) ex_printf("  %s", S_DOTS);
            ex_printf("\n");
        }
    }
}

/* ------------------------------------------------------------- forward */

static void dense_forward(const nmz_trace_event *ev, const print_opts *o) {
    const nmz_tensor *x = nmz_trace_find(ev, "x"), *W = nmz_trace_find(ev, "W"), *b = nmz_trace_find(ev, "b"),
                     *z = nmz_trace_find(ev, "z");
    int64_t n = width(x), u = width(z), i, j;
    char what[96];
    snprintf(what, sizeof what, "dense %" PRId64 " %s %" PRId64 "   (forward)", n, S_RARROW, u);
    title(ev, what);
    ex_printf("  z_j = b_j + %s_i x_i%sW_ij        x = this layer's input, W_ij = weight from input i to unit j\n",
           S_SUM, S_DOT);
    for (j = 0; j < u; j++) {
        sb line = {0};
        if (over_limit(j, u, o)) break;
        sb_add(&line, "  z_%" PRId64 " = %s", j + 1, num(at(b, j)));
        for (i = 0; i < n; i++) {
            if (o->max_terms > 0 && i >= o->max_terms && n > o->max_terms + 1) {
                double rest = 0;
                int64_t k;
                for (k = i; k < n; k++) rest += (double)at(x, k) * W->data[(size_t)k * u + j];
                sb_add(&line, " + [%" PRId64 " more terms = %s]", n - i, num(rest));
                break;
            }
            sb_add(&line, " + %s%s%s", pnum(at(x, i)), S_DOT, pnum(W->data[(size_t)i * u + j]));
        }
        sb_add(&line, " = %s", num(at(z, j)));
        ex_puts(sb_str(&line));
        sb_free(&line);
    }
}

static const char *act_formula(const char *act) {
    if (!strcmp(act, "sigmoid")) return print_is_ascii() ? "a = sigmoid(z) = 1/(1+e^-z)" : "a = σ(z) = 1/(1+e^−z)";
    if (!strcmp(act, "tanh")) return "a = tanh(z)";
    if (!strcmp(act, "relu")) return "a = max(0, z)";
    if (!strcmp(act, "leaky_relu")) return print_is_ascii() ? "a = z if z > 0 else alpha*z" : "a = z if z > 0 else α·z";
    if (!strcmp(act, "linear")) return "a = z";
    if (!strcmp(act, "gelu")) return print_is_ascii() ? "a = z*Phi(z) = z*(1+erf(z/sqrt2))/2" : "a = z·Φ(z) = z·(1+erf(z/√2))/2";
    return "a = f(z)";
}

static void act_forward(const nmz_trace_event *ev, const print_opts *o) {
    const nmz_tensor *z = nmz_trace_find(ev, "z"), *a = nmz_trace_find(ev, "a");
    int64_t n = width(z), j;
    char what[96];
    snprintf(what, sizeof what, "activation %s   (forward)", ev->detail);
    title(ev, what);
    if (!strcmp(ev->detail, "softmax")) {
        double mx = at(z, 0), sum = 0;
        for (j = 1; j < n; j++)
            if (at(z, j) > mx) mx = at(z, j);
        for (j = 0; j < n; j++) sum += exp((double)at(z, j) - mx);
        ex_printf("  a_k = e^(z_k) / %s_j e^(z_j)   (computed as e^(z_k %s m) with m = max z = %s, for stability)\n",
               S_SUM, S_MINUS, num(mx));
        ex_printf("  %s_j e^(z_j %s m) = %s\n", S_SUM, S_MINUS, num(sum));
        for (j = 0; j < n; j++) {
            if (over_limit(j, n, o)) break;
            ex_printf("  a_%" PRId64 " = e^(%s %s %s) / %s = %s / %s = %s\n", j + 1, num(at(z, j)), S_MINUS, num(mx), num(sum),
                   num(exp((double)at(z, j) - mx)), num(sum), num(at(a, j)));
        }
        return;
    }
    ex_printf("  %s\n", act_formula(ev->detail));
    for (j = 0; j < n; j++) {
        if (over_limit(j, n, o)) break;
        ex_printf("  a_%" PRId64 " = %s(%s) = %s\n", j + 1, !strcmp(ev->detail, "sigmoid") ? S_SIG : ev->detail,
               num(at(z, j)), num(at(a, j)));
    }
}

/* ------------------------------------------------------------------ loss */

/* the heads of a loss spec ("bce", "mse:0-1,bce:2", "huber", "gauss"), each with its output and target columns, for
 * n outputs: 0 = not a heads loss */
/* room for every head a loss spec can name (each takes a character at least): free it; NULL without memory (the
 * view reports it) or without a spec */
static nmz_loss_head *heads_new(const char *spec) {
    nmz_loss_head *h;
    size_t n = spec ? strlen(spec) + 1 : 0;
    if (!n) return NULL;
    if (n > (size_t)INT_MAX || !(h = malloc(n * sizeof *h))) {
        if (nmz__ex()) nmz__ex()->oom = 1;
        return NULL;
    }
    return h;
}

static int heads_of(const char *spec, int64_t n, nmz_loss_head *h) {
    nmz_loss kind;
    int nh = 0, i;
    int64_t tc = 0;
    if (!spec || !h || !strcmp(spec, "mse") || !strcmp(spec, "cross_entropy")) return 0;
    if (nmz_loss_spec_parse(spec, &kind, h, (int)(strlen(spec) + 1), &nh) != NMZ_OK || nh < 1) return 0;
    for (i = 0; i < nh; i++) {
        if (h[i].count == 0) {
            h[i].first = 0;
            h[i].count = n;
        }
        h[i].target_first = tc;
        h[i].target_count = h[i].kind == NMZ_HEAD_GAUSS ? h[i].count / 2 : h[i].count;
        tc += h[i].target_count;
    }
    return nh;
}

static double sigm(double z) { return z >= 0 ? 1.0 / (1.0 + exp(-z)) : exp(z) / (1.0 + exp(z)); }

/* a heads loss, head by head, on the raw outputs (bce reads logits, it is not a softmax) */
static void heads_loss_event(const nmz_trace_event *ev, const nmz_loss_head *h, int nh, const print_opts *o) {
    const nmz_tensor *y = nmz_trace_find(ev, "y"), *t = nmz_trace_find(ev, "t");
    int i;
    int64_t k;
    double L = NAN;
    nmz_trace_scalar_get(ev, "L", &L);
    ex_printf("\nLOSS  (%s)   on the raw outputs y (logits for bce and ce); L = %s_h w_h%s%s_h\n", ev->detail, S_SUM, S_DOT,
           sym("ℓ", "l"));
    for (i = 0; i < nh; i++) {
        const nmz_loss_head *hd = &h[i];
        double l = 0;
        int64_t shown = 0;
        if (hd->count == 1)
            ex_printf("  head %d: %s, output %" PRId64 ", w = %g\n", i + 1, nmz_head_kind_name(hd->kind), hd->first + 1,
                   hd->weight > 0 ? (double)hd->weight : 1.0);
        else
            ex_printf("  head %d: %s, outputs %" PRId64 "-%" PRId64 ", w = %g\n", i + 1, nmz_head_kind_name(hd->kind), hd->first + 1,
                   hd->first + hd->count, hd->weight > 0 ? (double)hd->weight : 1.0);
        if (hd->kind == NMZ_HEAD_BCE) {
            ex_printf("    %s = %s_k max(z,0) %s z%st + log(1 + e^%s|z|)      (= %st%slog p %s (1%st)%slog(1%sp), p = %s(z))\n",
                   sym("ℓ", "l"), S_SUM, S_MINUS, S_DOT, S_MINUS, S_MINUS, S_DOT, S_MINUS, S_MINUS, S_DOT, S_MINUS, S_SIG);
            for (k = 0; k < hd->count; k++) {
                double z = at(y, hd->first + k), tt = at(t, hd->target_first + k);
                double lk = (z > 0 ? z : 0) - z * tt + log1p(exp(-fabs(z)));
                l += lk;
                if (o->max_rows > 0 && shown++ >= o->max_rows) continue;
                ex_printf("    output %" PRId64 ": z = %s, t = %s, p = %s(z) = %s, %s = %s\n", hd->first + k + 1, num(z), num(tt),
                       S_SIG, num(sigm(z)), sym("ℓ", "l"), num(lk));
            }
        } else if (hd->kind == NMZ_HEAD_CE) {
            double mx = -HUGE_VAL, sum = 0;
            for (k = 0; k < hd->count; k++)
                if (at(y, hd->first + k) > mx) mx = at(y, hd->first + k);
            for (k = 0; k < hd->count; k++) sum += exp(at(y, hd->first + k) - mx);
            ex_printf("    %s = %s%s_k t_k%slog p_k,  p = softmax(z) over the head\n", sym("ℓ", "l"), S_MINUS, S_SUM, S_DOT);
            for (k = 0; k < hd->count; k++) {
                double z = at(y, hd->first + k), tt = at(t, hd->target_first + k), p = exp(z - mx) / sum;
                l -= tt * log(p > 1e-300 ? p : 1e-300);
                if (o->max_rows > 0 && shown++ >= o->max_rows) continue;
                ex_printf("    output %" PRId64 ": z = %s, p = %s, t = %s\n", hd->first + k + 1, num(z), num(p), num(tt));
            }
        } else if (hd->kind == NMZ_HEAD_GAUSS) {
            int64_t K = hd->count / 2;
            ex_printf("    %s = %s_k %s(s_k + (t_k %s %s_k)%s e^%ss_k)    %s = outputs %" PRId64 "-%" PRId64 ", s = log %s%s = outputs %" PRId64 "-%" PRId64 "\n",
                   sym("ℓ", "l"), S_SUM, S_HALF, S_MINUS, sym("μ", "mu"), S_SQ, S_MINUS, sym("μ", "mu"), hd->first + 1,
                   hd->first + K, sym("σ", "sigma"), S_SQ, hd->first + K + 1, hd->first + hd->count);
            for (k = 0; k < K; k++) {
                double mu = at(y, hd->first + k), sv = at(y, hd->first + K + k), tt = at(t, hd->target_first + k);
                double lk = 0.5 * (sv + (tt - mu) * (tt - mu) * exp(-sv));
                l += lk;
                if (o->max_rows > 0 && shown++ >= o->max_rows) continue;
                ex_printf("    target %" PRId64 ": %s = %s, s = %s, t = %s, %s = %s\n", k + 1, sym("μ", "mu"), num(mu), num(sv), num(tt),
                       sym("ℓ", "l"), num(lk));
            }
        } else { /* mse, huber */
            double d = hd->kind == NMZ_HEAD_HUBER ? (hd->delta > 0 ? hd->delta : 1.0) : HUGE_VAL;
            if (hd->kind == NMZ_HEAD_HUBER)
                ex_printf("    %s = %s_k h(y_k %s t_k),  h(e) = %se%s for |e| %s %g, %g(|e| %s %s%s%g) beyond\n", sym("ℓ", "l"), S_SUM,
                       S_MINUS, S_HALF, S_SQ, sym("≤", "<="), d, d, S_MINUS, S_HALF, S_DOT, d);
            else
                ex_printf("    %s = %s_k %s(y_k %s t_k)%s\n", sym("ℓ", "l"), S_SUM, S_HALF, S_MINUS, S_SQ);
            for (k = 0; k < hd->count; k++) {
                double yy = at(y, hd->first + k), tt = at(t, hd->target_first + k), e = yy - tt;
                double lk = fabs(e) <= d ? 0.5 * e * e : d * (fabs(e) - 0.5 * d);
                l += lk;
                if (o->max_rows > 0 && shown++ >= o->max_rows) continue;
                ex_printf("    output %" PRId64 ": y = %s, t = %s, %s = %s\n", hd->first + k + 1, num(yy), num(tt), sym("ℓ", "l"), num(lk));
            }
        }
        if (o->max_rows > 0 && shown > o->max_rows) ex_printf("    %s %" PRId64 " more\n", S_DOTS, shown - o->max_rows);
        ex_printf("    %s_%d = %s\n", sym("ℓ", "l"), i + 1, num(l));
    }
    ex_printf("  L = %s   (the mean over the batch's rows)\n", num(L));
}

static void loss_event(const nmz_trace_event *ev, const print_opts *o) {
    const nmz_tensor *y = nmz_trace_find(ev, "y"), *t = nmz_trace_find(ev, "t");
    int64_t n = width(y), k;
    double L = NAN, sum = 0;
    nmz_loss_head *h = heads_new(ev->detail);
    int nh = heads_of(ev->detail, n, h);
    if (nh > 0) {
        heads_loss_event(ev, h, nh, o);
        free(h);
        return;
    }
    free(h);
    nmz_trace_scalar_get(ev, "L", &L);
    ex_printf("\nLOSS  (%s)\n", ev->detail);
    if (!strcmp(ev->detail, "mse")) {
        ex_printf("  L = %s %s_k (y_k %s t_k)%s       y = network output, t = target\n", S_HALF, S_SUM, S_MINUS, S_SQ);
        for (k = 0; k < n; k++) {
            double e = (double)at(y, k) - at(t, k);
            sum += e * e;
            if (o->max_rows > 0 && k >= o->max_rows) continue;
            ex_printf("  (y_%" PRId64 " %s t_%" PRId64 ")%s = (%s %s %s)%s = %s\n", k + 1, S_MINUS, k + 1, S_SQ, num(at(y, k)), S_MINUS,
                   num(at(t, k)), S_SQ, num(e * e));
        }
        if (o->max_rows > 0 && n > o->max_rows) ex_printf("    %s %" PRId64 " more\n", S_DOTS, n - o->max_rows);
        ex_printf("  L = %s %s %s = %s\n", S_HALF, S_DOT, num(sum), num(L));
    } else {
        ex_printf("  L = %s%s_k t_k%slog(p_k)       p = softmax output, t = target (one-hot)\n", S_MINUS, S_SUM,
               S_DOT);
        for (k = 0; k < n; k++) {
            if (at(t, k) == 0.0f) continue;
            ex_printf("  %st_%" PRId64 "%slog(p_%" PRId64 ") = %s%s%slog(%s) = %s\n", S_MINUS, k + 1, S_DOT, k + 1, S_MINUS, num(at(t, k)),
                   S_DOT, num(at(y, k)), num(-(double)at(t, k) * log(fmax((double)at(y, k), 1e-300))));
        }
        ex_printf("  L = %s\n", num(L));
    }
}

/* -------------------------------------------------------------- backward */

static void loss_backward(const nmz_trace_event *ev, const print_opts *o) {
    int64_t k, n;
    if (!strcmp(ev->detail, "softmax+cross_entropy")) {
        const nmz_tensor *p = nmz_trace_find(ev, "p"), *t = nmz_trace_find(ev, "t"), *d = nmz_trace_find(ev, "dL/dz");
        n = width(p);
        ex_printf("\n[loss] softmax + cross-entropy, combined   (backward)\n");
        ex_printf("  %s_k = %sL/%sz_k = p_k %s t_k        (the softmax layer's own backward step is folded in here)\n",
               S_DELTA, S_D, S_D, S_MINUS);
        for (k = 0; k < n; k++) {
            if (over_limit(k, n, o)) break;
            ex_printf("  %s_%" PRId64 " = %s %s %s = %s\n", S_DELTA, k + 1, num(at(p, k)), S_MINUS, num(at(t, k)), num(at(d, k)));
        }
    } else {
        const nmz_tensor *y = nmz_trace_find(ev, "y"), *t = nmz_trace_find(ev, "t"), *g = nmz_trace_find(ev, "dL/dy");
        nmz_loss_head *h = heads_new(ev->detail);
        int nh, i;
        n = width(y);
        if ((nh = heads_of(ev->detail, n, h)) > 0) { /* each head's own derivative */
            ex_printf("\n[loss] %s   (backward)   %sL/%sy = w_h%s%s%s/%sy, B = batch size = 1\n", ev->detail, S_D, S_D, S_DOT,
                   S_D, sym("ℓ", "l"), S_D);
            for (i = 0; i < nh; i++) {
                const nmz_loss_head *hd = &h[i];
                double w = hd->weight > 0 ? hd->weight : 1.0;
                int64_t K = hd->kind == NMZ_HEAD_GAUSS ? hd->count / 2 : hd->count;
                if (hd->kind == NMZ_HEAD_BCE) ex_printf("  head %d (bce): %sL/%sz_k = w%s(%s(z_k) %s t_k)\n", i + 1, S_D, S_D, S_DOT, S_SIG, S_MINUS);
                else if (hd->kind == NMZ_HEAD_CE) ex_printf("  head %d (ce): %sL/%sz_k = w%s(p_k %s t_k)\n", i + 1, S_D, S_D, S_DOT, S_MINUS);
                else if (hd->kind == NMZ_HEAD_GAUSS)
                    ex_printf("  head %d (gauss): %sL/%s%s_k = w%s(%s_k %s t_k)%se^%ss_k,  %sL/%ss_k = w%s%s(1 %s (t_k %s %s_k)%s e^%ss_k)\n", i + 1,
                           S_D, S_D, sym("μ", "mu"), S_DOT, sym("μ", "mu"), S_MINUS, S_DOT, S_MINUS, S_D, S_D, S_DOT, S_HALF,
                           S_MINUS, S_MINUS, sym("μ", "mu"), S_SQ, S_MINUS);
                else if (hd->kind == NMZ_HEAD_HUBER) ex_printf("  head %d (huber): %sL/%sy_k = w%sclamp(y_k %s t_k, %s%s, %s)\n", i + 1, S_D, S_D, S_DOT, S_MINUS, S_MINUS, S_DELTA, S_DELTA);
                else ex_printf("  head %d (mse): %sL/%sy_k = w%s(y_k %s t_k)\n", i + 1, S_D, S_D, S_DOT, S_MINUS);
                for (k = 0; k < hd->count; k++) {
                    int64_t c = hd->first + k;
                    double z = at(y, c), tt = at(t, hd->target_first + (k < K ? k : k - K));
                    if (over_limit(k, hd->count, o)) break;
                    if (hd->kind == NMZ_HEAD_BCE)
                        ex_printf("    %sL/%sz_%" PRId64 " = %g%s(%s %s %s) = %s\n", S_D, S_D, c + 1, w, S_DOT, num(sigm(z)), S_MINUS, num(tt),
                               num(at(g, c)));
                    else if (hd->kind == NMZ_HEAD_MSE)
                        ex_printf("    %sL/%sy_%" PRId64 " = %g%s(%s %s %s) = %s\n", S_D, S_D, c + 1, w, S_DOT, num(z), S_MINUS, num(tt),
                               num(at(g, c)));
                    else
                        ex_printf("    %sL/%sy_%" PRId64 " = %s\n", S_D, S_D, c + 1, num(at(g, c)));
                }
            }
            free(h);
            return;
        }
        free(h);
        ex_printf("\n[loss] %s   (backward)\n", ev->detail);
        ex_printf("  %sL/%sy_k = (y_k %s t_k) / B        B = batch size = 1\n", S_D, S_D, S_MINUS);
        for (k = 0; k < n; k++) {
            if (over_limit(k, n, o)) break;
            ex_printf("  %sL/%sy_%" PRId64 " = %s %s %s = %s\n", S_D, S_D, k + 1, num(at(y, k)), S_MINUS, num(at(t, k)),
                   num(at(g, k)));
        }
    }
}

static void act_backward(const nmz_trace_event *ev, const nmz_trace_event *fwd, const print_opts *o) {
    const nmz_tensor *g = nmz_trace_find(ev, "dL/da"), *fp = nmz_trace_find(ev, "f'(z)"),
                     *d = nmz_trace_find(ev, "dL/dz");
    const nmz_tensor *z = fwd ? nmz_trace_find(fwd, "z") : NULL, *a = fwd ? nmz_trace_find(fwd, "a") : NULL;
    int64_t n = width(g), j;
    char what[96];
    snprintf(what, sizeof what, "activation %s   (backward)", ev->detail);
    title(ev, what);
    if (!strcmp(ev->detail, "softmax")) {
        double dot = 0;
        for (j = 0; j < n && a; j++) dot += (double)at(g, j) * at(a, j);
        ex_printf("  %sL/%sz_k = a_k %s (%sL/%sa_k %s %s_j %sL/%sa_j%sa_j)      %s_j %sL/%sa_j%sa_j = %s\n", S_D, S_D,
               S_DOT, S_D, S_D, S_MINUS, S_SUM, S_D, S_D, S_DOT, S_SUM, S_D, S_D, S_DOT, num(dot));
        for (j = 0; j < n; j++) {
            if (over_limit(j, n, o)) break;
            ex_printf("  %s_%" PRId64 " = %s %s (%s %s %s) = %s\n", S_DELTA, j + 1, a ? num(at(a, j)) : "?", S_DOT, num(at(g, j)),
                   S_MINUS, num(dot), num(at(d, j)));
        }
        return;
    }
    ex_printf("  %s_j = %sL/%sa_j %s f'(z_j)        ", S_DELTA, S_D, S_D, S_DOT);
    if (!strcmp(ev->detail, "sigmoid")) ex_printf("f'(z) = %s(z)%s(1 %s %s(z)) = a%s(1 %s a)\n", S_SIG, S_DOT, S_MINUS, S_SIG, S_DOT, S_MINUS);
    else if (!strcmp(ev->detail, "tanh")) ex_printf("f'(z) = 1 %s tanh%s(z) = 1 %s a%s\n", S_MINUS, S_SQ, S_MINUS, S_SQ);
    else if (!strcmp(ev->detail, "relu")) ex_printf("f'(z) = 1 if z > 0 else 0\n");
    else if (!strcmp(ev->detail, "leaky_relu")) ex_printf("f'(z) = 1 if z > 0 else %s\n", S_ALPHA);
    else ex_printf("f'(z) = 1\n");
    for (j = 0; j < n; j++) {
        if (over_limit(j, n, o)) break;
        if (a && !strcmp(ev->detail, "sigmoid"))
            ex_printf("  f'(z_%" PRId64 ") = %s%s(1 %s %s) = %s\n", j + 1, num(at(a, j)), S_DOT, S_MINUS, num(at(a, j)), num(at(fp, j)));
        else if (a && !strcmp(ev->detail, "tanh"))
            ex_printf("  f'(z_%" PRId64 ") = 1 %s %s%s = %s\n", j + 1, S_MINUS, pnum(at(a, j)), S_SQ, num(at(fp, j)));
        else if (z)
            ex_printf("  f'(z_%" PRId64 ") = f'(%s) = %s\n", j + 1, num(at(z, j)), num(at(fp, j)));
        ex_printf("  %s_%" PRId64 " = %s %s %s = %s\n", S_DELTA, j + 1, num(at(g, j)), S_DOT, pnum(at(fp, j)), num(at(d, j)));
    }
}

static void dense_backward(const nmz_trace_event *ev, const print_opts *o) {
    const nmz_tensor *d = nmz_trace_find(ev, "dL/dz"), *x = nmz_trace_find(ev, "x"), *W = nmz_trace_find(ev, "W"),
                     *dW = nmz_trace_find(ev, "dL/dW"), *db = nmz_trace_find(ev, "dL/db"),
                     *dx = nmz_trace_find(ev, "dL/dx");
    int64_t n = width(x), u = width(d), i, j;
    char what[96];
    snprintf(what, sizeof what, "dense %" PRId64 " %s %" PRId64 "   (backward)", n, S_RARROW, u);
    title(ev, what);
    ex_printf("  %s = %sL/%sz (from the layer above):", S_DELTA, S_D, S_D);
    for (j = 0; j < u && j < 16; j++) ex_printf(" %s", num(at(d, j)));
    ex_printf(u > 16 ? " %s\n" : "\n", S_DOTS);
    ex_printf("  %sL/%sW_ij = x_i %s %s_j", S_D, S_D, S_DOT, S_DELTA);
    if (n > 0 && u > 0)
        ex_printf("        e.g. %sL/%sW_11 = %s %s %s = %s", S_D, S_D, num(at(x, 0)), S_DOT, pnum(at(d, 0)), num(dW->data[0]));
    ex_printf("\n");
    print_matrix(NULL, dW, o->max_rows);
    ex_printf("  %sL/%sb_j = %s_j:", S_D, S_D, S_DELTA);
    for (j = 0; j < u && j < 16; j++) ex_printf(" %s", num(at(db, j)));
    ex_printf(u > 16 ? " %s\n" : "\n", S_DOTS);
    if (dx) {
        ex_printf("  %sL/%sx_i = %s_j W_ij %s %s_j        (passed down: it is %sL/%sa of the layer below%s)\n", S_D, S_D,
               S_SUM, S_DOT, S_DELTA, S_D, S_D, ev->layer == 0 ? "; here: of the input" : "");
        for (i = 0; i < n; i++) {
            sb line = {0};
            if (over_limit(i, n, o)) break;
            sb_add(&line, "  %sL/%sx_%" PRId64 " =", S_D, S_D, i + 1);
            for (j = 0; j < u; j++) {
                if (o->max_terms > 0 && j >= o->max_terms && u > o->max_terms + 1) {
                    sb_add(&line, " + [%" PRId64 " more terms]", u - j);
                    break;
                }
                sb_add(&line, "%s%s%s%s", j ? " + " : " ", pnum(W->data[(size_t)i * u + j]), S_DOT, pnum(at(d, j)));
            }
            sb_add(&line, " = %s", num(at(dx, i)));
            ex_puts(sb_str(&line));
            sb_free(&line);
        }
    }
}

/* ---------------------------------------------------------------- update */

/* ------------------------------------------------- weight-update tables
 * A matrix has hundreds of weights; by default the table shows the
 * UPDATE_TOP that moved most (largest |Δ| first) after a one-line summary
 * of the whole matrix; --full lists every weight in index order. */
#define UPDATE_TOP NMZ__UPDATE_ROWS

/* row a before row b: the larger |Δ|, of two equal ones the first */
static int before_abs_delta(const float *d, size_t a, size_t b) {
    double x = fabs(d[a]), y = fabs(d[b]);
    if (x != y) return !(x < y);
    return a < b;
}

/* The rows a weight's update table shows (a trace recorded for its view keeps these alone): every one when all or
 * there are UPDATE_TOP or fewer, else the UPDATE_TOP largest |Δ| in that order (one pass, UPDATE_TOP kept sorted);
 * and over all of them Σ|Δ|, the largest |Δ| and where it first is. */
nmz_status nmz__update_rows_select(const nmz_tensor *w, const nmz_tensor *delta, int all, nmz__trace_rows *out) {
    const size_t n = delta->size;
    const float *d = delta->data;
    size_t e, k;
    memset(out, 0, sizeof *out);
    out->n = n;
    out->rank = w->rank;
    memcpy(out->shape, w->shape, sizeof out->shape);
    out->k = all || n <= UPDATE_TOP ? n : UPDATE_TOP;
    if (!(out->idx = malloc((out->k ? out->k : 1) * sizeof *out->idx))) return NMZ_ERR_NOMEM;
    for (e = 0, k = 0; e < n; e++) {
        out->sum_abs += fabs(d[e]);
        if (fabs(d[e]) > fabs(d[out->top])) out->top = e;
        if (out->k == n) {
            out->idx[e] = e;
        } else if (k < out->k || before_abs_delta(d, e, out->idx[k - 1])) { /* among the largest so far */
            size_t j = k < out->k ? k++ : k - 1;
            for (; j > 0 && before_abs_delta(d, e, out->idx[j - 1]); j--) out->idx[j] = out->idx[j - 1];
            out->idx[j] = e;
        }
    }
    out->max_abs = n ? fabs(d[out->top]) : 0.0;
    return NMZ_OK;
}

/* the rows of an update event: its recorder's (the items hold those alone), else chosen now; NULL: out of memory */
const nmz__trace_rows *nmz__ex_update_rows(const nmz_trace_event *ev, const nmz__trace_rows *kept, const print_opts *o,
                                           nmz__trace_rows *own) {
    if (kept) return kept;
    return nmz__update_rows_select(nmz_trace_find(ev, "value"), nmz_trace_find(ev, "delta"), o->full, own) == NMZ_OK
               ? own
               : NULL;
}

/* an item's value at row r of the table */
double nmz__ex_row_value(const nmz_tensor *t, const nmz__trace_rows *rs, size_t r) {
    return t->data[rs->gathered ? r : rs->idx[r]];
}

/* the line over a weight's update table: its values, their mean and largest |Δ|, and which rows follow */
void update_summary(const nmz__trace_rows *rs) {
    char idx[NMZ_MAX_RANK * 21]; /* (rank numbers of at most 20 characters) */
    if (rs->n == 0) return;
    fmt_index_shape(idx, sizeof idx, rs->rank, rs->shape, rs->top);
    ex_printf("  %zu value%s: mean |%s| = %s, max |%s| = %s at [%s]", rs->n, rs->n == 1 ? "" : "s", S_UPD,
              num(rs->sum_abs / (double)rs->n), S_UPD, num(rs->max_abs), idx);
    if (rs->k == rs->n)
        ex_printf("\n");
    else
        ex_printf("; the %d largest |%s| (--full: all %zu)\n", UPDATE_TOP, S_UPD, rs->n);
}

void print_sgd_update(const nmz_trace_event *ev, const nmz__trace_rows *kept, const print_opts *o) {
    const nmz_tensor *w = nmz_trace_find(ev, "value"), *g = nmz_trace_find(ev, "grad"),
                     *v0 = nmz_trace_find(ev, "velocity_prev"), *dl = nmz_trace_find(ev, "delta");
    nmz__trace_rows own;
    const nmz__trace_rows *rs = nmz__ex_update_rows(ev, kept, o, &own);
    size_t r;
    if (!rs) return;
    ex_printf("\n[layer %d] %s %s  (%zu value%s)\n", ev->layer, ev->layer_type, ev->detail, rs->n,
              rs->n == 1 ? "" : "s");
    update_summary(rs);
    ex_printf("  ");
    rpad(rs->rank == 2 ? "i,j" : rs->rank == 4 ? "f,c,ky,kx" : "j", 10);
    rpad("w old", 13);
    rpad(print_is_ascii() ? "dL/dw" : "∂L/∂w", 13);
    rpad("v old", 13);
    rpad(print_is_ascii() ? "v new=delta" : "v new = Δ", 13);
    rpad("w new", 13);
    ex_printf("\n");
    for (r = 0; r < rs->k; r++) {
        char idx[NMZ_MAX_RANK * 21]; /* (rank numbers of at most 20 characters) */
        const float we = (float)nmz__ex_row_value(w, rs, r), de = (float)nmz__ex_row_value(dl, rs, r);
        fmt_index_shape(idx, sizeof idx, rs->rank, rs->shape, rs->idx[r]);
        ex_printf("  %10s %12s %12s %12s %12s %12s\n", idx, num(we), num(nmz__ex_row_value(g, rs, r)),
                  num(nmz__ex_row_value(v0, rs, r)), num(de), num((double)we + de));
    }
    if (rs == &own) nmz__trace_rows_free(&own);
}

/* -------------------------------------------------------------- dispatch */

/* Prints a whole recorded pass. `fwd` lookups pair each backward event with
 * the forward event of the same layer (for z and a values). */
void print_trace_all(const nmz_trace_recorder *rec, const print_opts *o, int applied) {
    size_t i, n = nmz_trace_recorder_count(rec);
    nmz_trace_phase last = (nmz_trace_phase)-1;
    pr_focus_reset();
    for (i = 0; i < n; i++) {
        const nmz_trace_event *ev = nmz_trace_recorder_get(rec, i);
        if (ev->phase != last && ev->phase != NMZ_TRACE_LOSS) {
            ex_printf("\n");
            print_rule();
            if (ev->phase == NMZ_TRACE_FORWARD) ex_puts("FORWARD PASS   input -> output");
            if (ev->phase == NMZ_TRACE_BACKWARD) ex_puts("BACKWARD PASS   output -> input: every gradient is computed first");
            if (ev->phase == NMZ_TRACE_UPDATE) {
                double lr = 0, mu = 0;
                nmz_trace_scalar_get(ev, "lr", &lr);
                if (nmz_trace_find(ev, "m")) {
                    ex_printf("WEIGHT UPDATE%s\n", applied ? "" : " (preview only: not applied; use `step`)");
                    pr_adam_header(ev);
                } else {
                    nmz_trace_scalar_get(ev, "momentum", &mu);
                    ex_printf("WEIGHT UPDATE%s   %s = %g, %s = %g\n",
                           applied ? "" : " (preview only: not applied; use `step`)", S_ETA, lr, S_MU, mu);
                    ex_printf("  v %s %s%sv %s %s%s%sL/%sw        w %s w + v\n", S_LARROW, S_MU, S_DOT, S_MINUS, S_ETA,
                           S_DOT, S_D, S_D, S_LARROW);
                }
            }
            print_rule();
        }
        last = ev->phase;
        switch (ev->phase) {
        case NMZ_TRACE_FORWARD:
            if (!strcmp(ev->layer_type, "dense")) dense_forward(ev, o);
            else if (!strcmp(ev->layer_type, "activation")) {
                if (is_map(nmz_trace_find(ev, "z"))) pr_act_map_forward(ev, o);
                else act_forward(ev, o);
            } else if (!strcmp(ev->layer_type, "normalize")) pr_normalize(ev, o);
            else if (!strcmp(ev->layer_type, "conv2d")) pr_conv_forward(ev, o);
            else if (!strcmp(ev->layer_type, "maxpool2d")) pr_pool_forward(ev, o);
            else if (!strcmp(ev->layer_type, "flatten")) pr_flatten(ev, 0);
            else if (!strcmp(ev->layer_type, "dropout")) pr_dropout(ev, 0);
            else ex_printf("\n[layer %d] %s (forward)\n", ev->layer, ev->layer_type);
            break;
        case NMZ_TRACE_LOSS: loss_event(ev, o); break;
        case NMZ_TRACE_BACKWARD:
            if (ev->layer < 0) loss_backward(ev, o);
            else if (!strcmp(ev->layer_type, "dense")) dense_backward(ev, o);
            else if (!strcmp(ev->layer_type, "conv2d")) pr_conv_backward(ev, o);
            else if (!strcmp(ev->layer_type, "maxpool2d")) pr_pool_backward(ev, o);
            else if (!strcmp(ev->layer_type, "flatten")) pr_flatten(ev, 1);
            else if (!strcmp(ev->layer_type, "dropout")) pr_dropout(ev, 1);
            else if (!strcmp(ev->layer_type, "activation") && is_map(nmz_trace_find(ev, "dL/da"))) pr_act_map_backward(ev, o);
            else if (!strcmp(ev->layer_type, "activation")) {
                const nmz_trace_event *fwd = NULL;
                size_t k;
                for (k = 0; k < i; k++) {
                    const nmz_trace_event *f = nmz_trace_recorder_get(rec, k);
                    if (f->phase == NMZ_TRACE_FORWARD && f->layer == ev->layer) fwd = f;
                }
                act_backward(ev, fwd, o);
            }
            break;
        case NMZ_TRACE_UPDATE:
            if (nmz_trace_find(ev, "m")) pr_adam_update(ev, nmz__trace_recorder_rows(rec, i), o);
            else if (!strcmp(ev->layer_type, "clip")) {
                double gn = 0, mx = 0, sc = 1;
                nmz_trace_scalar_get(ev, "norm", &gn);
                nmz_trace_scalar_get(ev, "max_norm", &mx);
                nmz_trace_scalar_get(ev, "scale", &sc);
                ex_printf("\n[clip] global gradient norm %s %s %s  ->  %s\n", num(gn), sc < 1 ? ">" : "<=", num(mx),
                       sc < 1 ? "every gradient scaled down" : "unchanged");
            } else print_sgd_update(ev, nmz__trace_recorder_rows(rec, i), o);
            break;
        }
    }
}
