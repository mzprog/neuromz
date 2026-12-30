/* conv.c — the trace views for image layers (conv2d, maxpool2d,
 * flatten, dropout, normalize, activations on feature maps), the Adam
 * update table, and ASCII heatmaps.
 *
 * Feature maps are [1, C, H, W] (one sample). For each spatial layer one
 * output position is "in focus": --at C,Y,X (1-based, clamped to the layer's
 * map), otherwise channel 1 where its output is largest. */
#include "explain.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define D sym("∂", "d")
#define DOT sym("·", "*")
#define SUM sym("Σ", "sum")
#define DELTA sym("δ", "delta")
#define ARROW sym("→", "->")

static const char *n4(double v) { /* rotating number pool, as in print.c */
    static NMZ_THREAD_LOCAL char pool[32][32];
    static NMZ_THREAD_LOCAL int k = 0;
    char *b = pool[k++ % 32];
    return fmt_num(b, sizeof pool[0], v);
}

/* compact 7-char number for matrices */
static const char *c7(double v) {
    static NMZ_THREAD_LOCAL char pool[64][16];
    static NMZ_THREAD_LOCAL int k = 0;
    char *b = pool[k++ % 64];
    double a = fabs(v);
    if (v == 0.0)
        snprintf(b, sizeof pool[0], "0");
    else if (a >= 0.001 && a < 1000)
        snprintf(b, sizeof pool[0], "%.3f", v);
    else
        snprintf(b, sizeof pool[0], "%.1e", v);
    return b;
}

static const nmz_tensor *item(const nmz_trace_event *ev, const char *name) { return nmz_trace_find(ev, name); }

static int64_t scalar_i(const nmz_trace_event *ev, const char *name, int64_t dflt) {
    double v;
    return nmz_trace_scalar_get(ev, name, &v) ? (int64_t)v : dflt;
}

/* The focus position of a layer: --at (clamped), else the position of the
 * largest value of channel 1 in the forward output ("where the filter fires").
 * Remembered per layer, so the backward pass shows the same position. */
void pr_focus_reset(void) {
    nmz__ex_view *v = nmz__ex();
    if (v && v->focus) memset(v->focus, 0, v->focus_n * 4 * sizeof *v->focus);
}

/* layer's entry in the view's focus (known, c, y, x), grown to hold it: NULL without memory (then nothing is
 * remembered, and the view reports NMZ_ERR_NOMEM) */
static int64_t *focus_of(int layer) {
    nmz__ex_view *v = nmz__ex();
    if (!v || layer < 0) return NULL;
    if ((size_t)layer >= v->focus_n) {
        size_t n = (size_t)layer + 1 > 2 * v->focus_n ? (size_t)layer + 1 : 2 * v->focus_n;
        int64_t *f = n <= SIZE_MAX / (4 * sizeof *f) ? realloc(v->focus, n * 4 * sizeof *f) : NULL;
        if (!f) {
            v->oom = 1;
            return NULL;
        }
        memset(f + v->focus_n * 4, 0, (n - v->focus_n) * 4 * sizeof *f);
        v->focus = f;
        v->focus_n = n;
    }
    return v->focus + (size_t)layer * 4;
}

static void focus_layer(int layer, const print_opts *o, const nmz_tensor *t, int64_t *c, int64_t *y, int64_t *x) {
    int64_t C = t->shape[1], H = t->shape[2], W = t->shape[3], i, best = 0, *f;
    if (o->at_set) {
        *c = o->at_c < C ? o->at_c : C - 1;
        *y = o->at_y < H ? o->at_y : H - 1;
        *x = o->at_x < W ? o->at_x : W - 1;
        return;
    }
    f = focus_of(layer);
    if (f && f[0]) {
        *c = f[1];
        *y = f[2];
        *x = f[3];
        return;
    }
    for (i = 1; i < H * W; i++)
        if (t->data[i] > t->data[best]) best = i;
    *c = 0;
    *y = best / W;
    *x = best % W;
    if (f) {
        f[0] = 1;
        f[1] = *c;
        f[2] = *y;
        f[3] = *x;
    }
}

#define focus(o, t, c, y, x) focus_layer(ev->layer, o, t, c, y, x)

static float at4(const nmz_tensor *t, int64_t c, int64_t y, int64_t x) {
    return t->data[((size_t)c * t->shape[2] + (size_t)y) * t->shape[3] + (size_t)x];
}

/* ------------------------------------------------------------- heatmaps */

static const char *ramp(void) { return " .:-=+*#%@"; }

char heat_char(double v, double lo, double hi) {
    const char *r = ramp();
    int n = (int)strlen(r), k;
    if (!(hi > lo)) return r[n / 2];
    k = (int)((v - lo) / (hi - lo) * (n - 1) + 0.5);
    if (k < 0) k = 0;
    if (k > n - 1) k = n - 1;
    return r[k];
}

void print_heatmap(const float *v, int64_t h, int64_t w, int64_t stride_row, const char *indent, int cell) {
    double lo = v[0], hi = v[0];
    int64_t y, x;
    int k;
    for (y = 0; y < h; y++)
        for (x = 0; x < w; x++) {
            double a = v[y * stride_row + x];
            if (a < lo) lo = a;
            if (a > hi) hi = a;
        }
    for (y = 0; y < h; y++) {
        ex_fputs(indent);
        for (x = 0; x < w; x++) {
            char ch = heat_char(v[y * stride_row + x], lo, hi);
            for (k = 0; k < cell; k++) ex_putchar(ch);
        }
        ex_putchar('\n');
    }
}

/* ---------------------------------------------------------- normalize */

void pr_normalize(const nmz_trace_event *ev, const print_opts *o) {
    const nmz_tensor *x = item(ev, "x"), *xn = item(ev, "x_norm"), *off = item(ev, "offset"), *sc = item(ev, "scale");
    int64_t g, n = (int64_t)off->size;
    size_t e = 0;
    ex_printf("\n[input] normalize (%s)   (forward)\n", ev->detail);
    ex_printf("  x' = (x %s offset_g) %s scale_g        fitted on the training data, one group per %s\n", sym("−", "-"),
           DOT, x->rank == 4 ? "channel" : "feature");
    for (g = 0; g < n && (o->max_rows <= 0 || g < o->max_rows); g++)
        ex_printf("  group %" PRId64 ": offset %s, scale %s%s\n", g + 1, n4(off->data[g]), n4(sc->data[g]),
               !strcmp(ev->detail, "zscore") ? "   (mean, 1/std)" : "   (min, 1/(max-min))");
    if (n > o->max_rows && o->max_rows > 0) ex_printf("    %s %" PRId64 " more groups\n", sym("…", "..."), n - o->max_rows);
    if (x->rank == 4) {
        int64_t c, y, xx;
        focus(o, x, &c, &y, &xx);
        e = ((size_t)c * x->shape[2] + (size_t)y) * x->shape[3] + (size_t)xx;
        ex_printf("  e.g. pixel [c=%" PRId64 ",y=%" PRId64 ",x=%" PRId64 "]: (%s %s %s) %s %s = %s\n", c + 1, y + 1, xx + 1, n4(x->data[e]),
               sym("−", "-"), n4(off->data[c]), DOT, n4(sc->data[c]), n4(xn->data[e]));
    } else {
        ex_printf("  e.g. x_1: (%s %s %s) %s %s = %s\n", n4(x->data[0]), sym("−", "-"), n4(off->data[0]), DOT,
               n4(sc->data[0]), n4(xn->data[0]));
    }
}

/* ------------------------------------------------------------- conv2d */

static void conv_geom(const nmz_trace_event *ev, int64_t *stride, int64_t *pad) {
    *stride = scalar_i(ev, "stride", 1);
    *pad = scalar_i(ev, "pad", 0);
}

/* print up to three KH×KW matrices side by side */
static void side_by_side(const char *t1, const float *a, const char *t2, const float *b, const char *t3,
                         const float *c, int64_t kh, int64_t kw) {
    int64_t y, x;
    int colw = (int)(kw * 9); /* a printf width */
    ex_printf("    %-*s   %-*s   %s\n", colw, t1, colw, t2, t3 ? t3 : "");
    for (y = 0; y < kh; y++) {
        ex_printf("    ");
        for (x = 0; x < kw; x++) ex_printf("%9s", c7(a[y * kw + x]));
        ex_printf("   ");
        for (x = 0; x < kw; x++) ex_printf("%9s", c7(b[y * kw + x]));
        if (c) {
            ex_printf("   ");
            for (x = 0; x < kw; x++) ex_printf("%9s", c7(c[y * kw + x]));
        }
        ex_printf("\n");
    }
}

/* the input patch of channel ch for output (oy,ox), zeros in the padding */
static void patch(const nmz_tensor *x, int64_t ch, int64_t oy, int64_t ox, int64_t kh, int64_t kw, int64_t s, int64_t p, float *out) {
    int64_t ky, kx, H = x->shape[2], W = x->shape[3];
    for (ky = 0; ky < kh; ky++)
        for (kx = 0; kx < kw; kx++) {
            int64_t iy = oy * s + ky - p, ix = ox * s + kx - p;
            out[ky * kw + kx] = (iy < 0 || iy >= H || ix < 0 || ix >= W) ? 0.0f : at4(x, ch, iy, ix);
        }
}

void pr_conv_forward(const nmz_trace_event *ev, const print_opts *o) {
    const nmz_tensor *x = item(ev, "x"), *W = item(ev, "W"), *b = item(ev, "b"), *z = item(ev, "z");
    int64_t s, p, f, oy, ox, ch, k, C = x->shape[1], F = W->shape[0], kh = W->shape[2], kw = W->shape[3];
    int64_t show = o->full ? C : (C < 3 ? C : 3);
    float *pt = calloc((size_t)kh * kw, sizeof(float)), *pr = calloc((size_t)kh * kw, sizeof(float));
    double total = 0.0;
    conv_geom(ev, &s, &p);
    focus(o, z, &f, &oy, &ox);
    ex_printf("\n[layer %d] conv2d %" PRId64 "x%" PRId64 "x%" PRId64 " %s %" PRId64 "x%" PRId64 "x%" PRId64 "   (forward)   %" PRId64 " filters %" PRId64 "x%" PRId64 ", stride %" PRId64 ", pad %" PRId64 "\n",
              ev->layer,
           C, x->shape[2], x->shape[3], ARROW, F, z->shape[2], z->shape[3], F, kh, kw, s, p);
    ex_printf("  z[f,y,x] = b[f] + %s_c %s_ky %s_kx x[c, y%ss+ky%sp, x%ss+kx%sp] %s W[f,c,ky,kx]\n", SUM, SUM, SUM, DOT,
           sym("−", "-"), DOT, sym("−", "-"), DOT);
    ex_printf("  in focus: filter %" PRId64 ", output position y=%" PRId64 ", x=%" PRId64 "%s  (choose another with --at F,Y,X)\n", f + 1, oy + 1,
           ox + 1, o->at_set ? "" : ", where this filter responds most");
    if (!pt || !pr) goto out;
    for (ch = 0; ch < C; ch++) {
        const float *wk = W->data + ((size_t)f * C + (size_t)ch) * kh * kw;
        double sub = 0.0;
        patch(x, ch, oy, ox, kh, kw, s, p, pt);
        for (k = 0; k < kh * kw; k++) {
            pr[k] = pt[k] * wk[k];
            sub += (double)pt[k] * wk[k];
        }
        total += sub;
        if (ch < show) {
            ex_printf("  channel %" PRId64 ": rows %" PRId64 "..%" PRId64 ", cols %" PRId64 "..%" PRId64 " of the input%s\n", ch + 1, oy * s - p + 1,
                   oy * s - p + kh, ox * s - p + 1, ox * s - p + kw, p ? " (outside = zero padding)" : "");
            side_by_side("input patch x", pt, "kernel W", wk, sym("x · W (element-wise)", "x * W (element-wise)"), pr, kh, kw);
            ex_printf("    %s of the products = %s\n", SUM, n4(sub));
        }
    }
    if (C > show) ex_printf("  %s %" PRId64 " more channel(s) not shown (use --full)\n", sym("…", "..."), C - show);
    ex_printf("  z = %s (all %" PRId64 " channel%s) + b = %s + %s = %s\n", n4(total), C, C == 1 ? "" : "s", n4(total),
           n4(b->data[f]), n4(at4(z, f, oy, ox)));
out:
    free(pt);
    free(pr);
}

void pr_conv_backward(const nmz_trace_event *ev, const print_opts *o) {
    const nmz_tensor *g = item(ev, "dL/dz"), *x = item(ev, "x"), *W = item(ev, "W"), *dW = item(ev, "dL/dW"),
                     *db = item(ev, "dL/db"), *dx = item(ev, "dL/dx");
    int64_t s, p, f, oy, ox, k, C = x->shape[1], kh = W->shape[2], kw = W->shape[3];
    float *pt = calloc((size_t)kh * kw, sizeof(float)), *pr = calloc((size_t)kh * kw, sizeof(float));
    double d;
    conv_geom(ev, &s, &p);
    focus(o, g, &f, &oy, &ox);
    d = at4(g, f, oy, ox);
    ex_printf("\n[layer %d] conv2d   (backward)   in focus: filter %" PRId64 ", y=%" PRId64 ", x=%" PRId64 ", %s = %sL/%sz = %s\n", ev->layer, f + 1,
           oy + 1, ox + 1, DELTA, D, D, n4(d));
    if (!pt || !pr) goto out;
    patch(x, 0, oy, ox, kh, kw, s, p, pt);
    for (k = 0; k < kh * kw; k++) pr[k] = (float)(d * pt[k]);
    ex_printf("  this position's share of %sL/%sW[f] is %s %s patch (channel 1 shown):\n", D, D, DELTA, DOT);
    side_by_side("input patch x", pt, sym("δ · x", "delta * x"), pr, NULL, NULL, kh, kw);
    for (k = 0; k < kh * kw; k++) pr[k] = (float)(d * W->data[(size_t)f * C * kh * kw + k]);
    ex_printf("  and it sends %s %s W[f] back to the same patch of the input (%sL/%sx, channel 1):\n", DELTA, DOT, D, D);
    side_by_side("kernel W", W->data + (size_t)f * C * kh * kw, sym("δ · W", "delta * W"), pr, NULL, NULL, kh, kw);
    ex_printf("  summed over all %" PRId64 " output positions:\n", g->shape[2] * g->shape[3]);
    ex_printf("    %sL/%sb[%" PRId64 "] = %s %s = %s\n", D, D, f + 1, SUM, DELTA, n4(db->data[f]));
    ex_printf("    %sL/%sW[%" PRId64 "] (channel 1):\n", D, D, f + 1);
    {
        int64_t y, xx;
        for (y = 0; y < kh; y++) {
            ex_printf("    ");
            for (xx = 0; xx < kw; xx++) ex_printf("%9s", c7(dW->data[(size_t)f * C * kh * kw + (size_t)y * kw + xx]));
            ex_printf("\n");
        }
    }
    if (dx) {
        int64_t nz = 0, e;
        for (e = 0; e < dx->size; e++) nz += dx->data[e] != 0.0f;
        ex_printf("    %sL/%sx: %" PRId64 " of %" PRId64 " input values received a gradient%s\n", D, D, nz, dx->size,
               ev->layer == 0 ? " (the input image: nothing to update there)" : "");
    }
out:
    free(pt);
    free(pr);
}

/* ------------------------------------------------------------ maxpool2d */

void pr_pool_forward(const nmz_trace_event *ev, const print_opts *o) {
    const nmz_tensor *x = item(ev, "x"), *y = item(ev, "y"), *am = item(ev, "argmax");
    int64_t size = scalar_i(ev, "size", 2), s = scalar_i(ev, "stride", 2), c, oy, ox, ky, kx, W = x->shape[3];
    int64_t win;
    focus(o, y, &c, &oy, &ox);
    win = (int64_t)at4(am, c, oy, ox);
    ex_printf("\n[layer %d] maxpool2d %" PRId64 "x%" PRId64 "x%" PRId64 " %s %" PRId64 "x%" PRId64 "x%" PRId64 "   (forward)   window %" PRId64 "x%" PRId64 ", stride %" PRId64 "\n", ev->layer,
           x->shape[1], x->shape[2], W, ARROW, y->shape[1], y->shape[2], y->shape[3], size, size, s);
    ex_printf("  y = max of the window; the winner's position is remembered for the backward pass\n");
    ex_printf("  in focus: channel %" PRId64 ", output y=%" PRId64 ", x=%" PRId64 "  -> input rows %" PRId64 "..%" PRId64 ", cols %" PRId64 "..%" PRId64 "\n", c + 1, oy + 1, ox + 1,
           oy * s + 1, oy * s + size, ox * s + 1, ox * s + size);
    for (ky = 0; ky < size; ky++) {
        ex_printf("    ");
        for (kx = 0; kx < size; kx++) {
            int64_t iy = oy * s + ky, ix = ox * s + kx;
            int is_win = iy * W + ix == win;
            ex_printf(is_win ? " [%8s]" : "  %8s ", c7(at4(x, c, iy, ix)));
        }
        ex_printf("\n");
    }
    ex_printf("  winner [ ] at row %" PRId64 ", col %" PRId64 "  ->  y = %s\n", win / W + 1, win % W + 1, n4(at4(y, c, oy, ox)));
}

void pr_pool_backward(const nmz_trace_event *ev, const print_opts *o) {
    const nmz_tensor *g = item(ev, "dL/dy"), *am = item(ev, "argmax"), *dx = item(ev, "dL/dx");
    int64_t c, oy, ox, win, W;
    focus(o, g, &c, &oy, &ox);
    W = dx ? dx->shape[3] : 1;
    win = (int64_t)at4(am, c, oy, ox);
    ex_printf("\n[layer %d] maxpool2d   (backward)\n", ev->layer);
    ex_printf("  the gradient goes only to the winner; the other window values get 0\n");
    ex_printf("  in focus: channel %" PRId64 ", y=%" PRId64 ", x=%" PRId64 ": %sL/%sy = %s  ->  %sL/%sx[row %" PRId64 ", col %" PRId64 "] += %s\n", c + 1, oy + 1,
           ox + 1, D, D, n4(at4(g, c, oy, ox)), D, D, win / W + 1, win % W + 1, n4(at4(g, c, oy, ox)));
    if (dx) {
        int64_t e, nz = 0;
        for (e = 0; e < dx->size; e++) nz += dx->data[e] != 0.0f;
        ex_printf("  %" PRId64 " of %" PRId64 " inputs receive a gradient (one per window)\n", nz, dx->size);
    }
}

/* ------------------------------------------------------ flatten, dropout */

void pr_flatten(const nmz_trace_event *ev, int backward) {
    const nmz_tensor *a = item(ev, backward ? "dL/dx" : "x"), *b = item(ev, backward ? "dL/dy" : "y");
    if (!backward && a->rank == 4)
        ex_printf("\n[layer %d] flatten %" PRId64 "x%" PRId64 "x%" PRId64 " %s %" PRId64 "   (forward)   the same numbers in one row: index = c%s%" PRId64 " + y%s%" PRId64 " + x\n",
               ev->layer, a->shape[1], a->shape[2], a->shape[3], ARROW, b->shape[1], DOT,
               a->shape[2] * a->shape[3], DOT, a->shape[3]);
    else if (!backward)
        ex_printf("\n[layer %d] flatten   (forward)   %" PRId64 " values, unchanged\n", ev->layer, a->size);
    else
        ex_printf("\n[layer %d] flatten   (backward)   gradients reshaped back to the feature-map shape\n", ev->layer);
}

void pr_dropout(const nmz_trace_event *ev, int backward) {
    double rate = 0, training = 0;
    const nmz_tensor *m = item(ev, "mask");
    nmz_trace_scalar_get(ev, "rate", &rate);
    nmz_trace_scalar_get(ev, "training", &training);
    ex_printf("\n[layer %d] dropout (rate %g)   (%s)\n", ev->layer, rate, backward ? "backward" : "forward");
    if (!training) {
        ex_printf("  evaluation mode: values pass through unchanged (trace runs in evaluation mode; `step` trains)\n");
        return;
    }
    if (m) {
        int64_t e, kept = 0;
        for (e = 0; e < m->size; e++) kept += m->data[e] != 0.0f;
        if (!backward)
            ex_printf("  training: each value kept with probability %g and scaled by 1/(1-p) = %s; %" PRId64 " of %" PRId64 " kept\n",
                   1 - rate, n4(1.0 / (1.0 - rate)), kept, m->size);
        else
            ex_printf("  %sL/%sx = %sL/%sy %s mask (dropped values get no gradient)\n", D, D, D, D, DOT);
    }
}

/* ----------------------------------------------- activations on maps */

int is_map(const nmz_tensor *t) { return t && t->rank == 4; }

void pr_act_map_forward(const nmz_trace_event *ev, const print_opts *o) {
    const nmz_tensor *z = item(ev, "z"), *a = item(ev, "a");
    int64_t c, y, x;
    int64_t e, zero = 0;
    focus(o, z, &c, &y, &x);
    for (e = 0; e < a->size; e++) zero += a->data[e] == 0.0f;
    ex_printf("\n[layer %d] activation %s   (forward)   applied to all %" PRId64 " values of the %" PRId64 "x%" PRId64 "x%" PRId64 " maps\n", ev->layer,
           ev->detail, z->size, z->shape[1], z->shape[2], z->shape[3]);
    ex_printf("  in focus [c=%" PRId64 ",y=%" PRId64 ",x=%" PRId64 "]: a = %s(%s) = %s", c + 1, y + 1, x + 1, ev->detail, n4(at4(z, c, y, x)),
           n4(at4(a, c, y, x)));
    if (!strcmp(ev->detail, "relu")) ex_printf("      (%" PRId64 " of %" PRId64 " values are 0 after relu)", zero, a->size);
    ex_printf("\n");
}

void pr_act_map_backward(const nmz_trace_event *ev, const print_opts *o) {
    const nmz_tensor *g = item(ev, "dL/da"), *fp = item(ev, "f'(z)"), *d = item(ev, "dL/dz");
    int64_t c, y, x;
    focus(o, g, &c, &y, &x);
    ex_printf("\n[layer %d] activation %s   (backward)   %s = %sL/%sa %s f'(z), element-wise\n", ev->layer, ev->detail,
           DELTA, D, D, DOT);
    if (fp)
        ex_printf("  in focus [c=%" PRId64 ",y=%" PRId64 ",x=%" PRId64 "]: %s %s %s = %s\n", c + 1, y + 1, x + 1, n4(at4(g, c, y, x)), DOT,
               n4(at4(fp, c, y, x)), n4(at4(d, c, y, x)));
}

/* ------------------------------------------------------------ Adam table */

void fmt_index_shape(char *buf, size_t n, int rank, const int64_t *shape, size_t e) {
    int d, w = 0;
    size_t rest = e, idx[NMZ_MAX_RANK];
    for (d = rank - 1; d >= 0; d--) {
        idx[d] = rest % (size_t)shape[d];
        rest /= (size_t)shape[d];
    }
    buf[0] = '\0';
    for (d = 0; d < rank && w >= 0 && (size_t)w < n; d++)
        w += snprintf(buf + w, n - (size_t)w, d ? ",%zu" : "%zu", idx[d] + 1);
}

void fmt_index(char *buf, size_t n, const nmz_tensor *t, size_t e) { fmt_index_shape(buf, n, t->rank, t->shape, e); }

void pr_adam_header(const nmz_trace_event *ev) {
    double lr = 0, b1 = 0, b2 = 0, eps = 0, t = 0;
    nmz_trace_scalar_get(ev, "lr", &lr);
    nmz_trace_scalar_get(ev, "beta1", &b1);
    nmz_trace_scalar_get(ev, "beta2", &b2);
    nmz_trace_scalar_get(ev, "epsilon", &eps);
    nmz_trace_scalar_get(ev, "t", &t);
    ex_printf("  Adam step t = %g   %s = %g, %s1 = %g, %s2 = %g, %s = %g\n", t, sym("η", "lr"), lr, sym("β", "beta"), b1,
           sym("β", "beta"), b2, sym("ε", "eps"), eps);
    ex_printf("  m %s %s1%sm + (1%s%s1)%sg      v %s %s2%sv + (1%s%s2)%sg%s\n", sym("←", "<-"), sym("β", "beta"), DOT,
           sym("−", "-"), sym("β", "beta"), DOT, sym("←", "<-"), sym("β", "beta"), DOT, sym("−", "-"), sym("β", "beta"),
           DOT, sym("²", "^2"));
    ex_printf("  m%s = m/(1%s%s1^t)   v%s = v/(1%s%s2^t)   %s = %s%s%sm%s/(%sv%s + %s)\n", sym("̂", "_hat"), sym("−", "-"),
           sym("β", "beta"), sym("̂", "_hat"), sym("−", "-"), sym("β", "beta"), sym("Δ", "delta"), sym("−", "-"),
           sym("η", "lr"), DOT, sym("̂", "_hat"), sym("√", "sqrt "), sym("̂", "_hat"), sym("ε", "eps"));
    if (nmz_trace_scalar_get(ev, "weight_decay", &t))
        ex_printf("  AdamW: %s = %s%s%s(m%s/(%sv%s + %s) + %s%sw)   (%s = this parameter's weight decay: 0 for biases,\n"
               "  LayerNorm, embeddings and positions)\n",
               sym("Δ", "delta"), sym("−", "-"), sym("η", "lr"), DOT, sym("̂", "_hat"), sym("√", "sqrt "),
               sym("̂", "_hat"), sym("ε", "eps"), sym("λ", "lambda"), DOT, sym("λ", "lambda"));
}

void pr_adam_update(const nmz_trace_event *ev, const nmz__trace_rows *kept, const print_opts *o) {
    const nmz_tensor *w = item(ev, "value"), *g = item(ev, "grad"), *m = item(ev, "m"), *v = item(ev, "v"),
                     *mh = item(ev, "m_hat"), *vh = item(ev, "v_hat"), *dl = item(ev, "delta");
    nmz__trace_rows own;
    const nmz__trace_rows *rs = nmz__ex_update_rows(ev, kept, o, &own);
    size_t r;
    double wd = 0;
    if (!rs) return;
    ex_printf("\n[layer %d] %s %s  (%zu value%s)", ev->layer, ev->layer_type, ev->detail, rs->n, rs->n == 1 ? "" : "s");
    if (nmz_trace_scalar_get(ev, "weight_decay", &wd)) ex_printf("   %s = %g", sym("λ", "lambda"), wd);
    ex_printf("\n");
    update_summary(rs);
    ex_printf("  %10s %10s %10s %10s %10s %10s %10s %10s %10s\n", "index", "w old", "grad", "m", "v", "m_hat", "v_hat",
           "delta", "w new");
    for (r = 0; r < rs->k; r++) {
        char idx[NMZ_MAX_RANK * 21]; /* (rank numbers of at most 20 characters) */
        const float we = (float)nmz__ex_row_value(w, rs, r), de = (float)nmz__ex_row_value(dl, rs, r);
        fmt_index_shape(idx, sizeof idx, rs->rank, rs->shape, rs->idx[r]);
        ex_printf("  %10s %10s %10s %10s %10s %10s %10s %10s %10s\n", idx, c7(we), c7(nmz__ex_row_value(g, rs, r)),
                  c7(nmz__ex_row_value(m, rs, r)), c7(nmz__ex_row_value(v, rs, r)), c7(nmz__ex_row_value(mh, rs, r)),
                  c7(nmz__ex_row_value(vh, rs, r)), c7(de), c7((double)we + de));
    }
    if (rs == &own) nmz__trace_rows_free(&own);
}
