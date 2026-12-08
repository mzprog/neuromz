/* view.c — the explain views' output: whole lines to the caller's line function, written by the calling
 * thread's view (a server explains several passes at once); and the views a program calls. */
#include "explain.h"

#include <stdlib.h>
#include <string.h>

static NMZ_THREAD_LOCAL nmz__ex_view *t_view;

nmz__ex_view *nmz__ex(void) { return t_view; }

nmz_explain_opts nmz_explain_defaults(void) {
    nmz_explain_opts o;
    memset(&o, 0, sizeof o);
    o.max_rows = 12;
    o.max_terms = 6;
    return o;
}

void nmz__ex_begin(nmz__ex_view *v, const nmz_explain_opts *o, nmz_line_fn print, void *user) {
    memset(v, 0, sizeof *v);
    v->o = o ? *o : nmz_explain_defaults();
    if (v->o.full) v->o.max_rows = v->o.max_terms = 0;
    v->print = print;
    v->user = user;
    t_view = v;
}

/* the line so far to the caller, without its newline */
static void flush_line(nmz__ex_view *v) {
    if (v->print) v->print(v->line ? v->line : "", v->user);
    v->len = 0;
    if (v->line) v->line[0] = '\0';
}

static void add(nmz__ex_view *v, const char *s, size_t n) {
    size_t i, from = 0;
    for (i = 0; i <= n; i++) {
        if (i < n && s[i] != '\n') continue;
        if (i > from) { /* the bytes before the newline (or the end) */
            size_t k = i - from;
            if (v->len + k + 1 > v->cap) {
                size_t cap = (v->len + k + 1) * 2;
                char *p = realloc(v->line, cap);
                if (!p) {
                    v->oom = 1;
                    return;
                }
                v->line = p;
                v->cap = cap;
            }
            memcpy(v->line + v->len, s + from, k);
            v->len += k;
            v->line[v->len] = '\0';
        }
        if (i < n) flush_line(v);
        from = i + 1;
    }
}

nmz_status nmz__ex_end(nmz__ex_view *v) {
    int oom = v->oom;
    if (v->len) flush_line(v);
    free(v->line);
    t_view = NULL;
    return oom ? nmz__fail(NMZ_ERR_NOMEM, "out of memory writing the view") : NMZ_OK;
}

void nmz__ex_printf(const char *fmt, ...) {
    char small[1024], *big = NULL;
    va_list ap;
    int n;
    if (!t_view) return;
    va_start(ap, fmt);
    n = vsnprintf(small, sizeof small, fmt, ap);
    va_end(ap);
    if (n < 0) return;
    if ((size_t)n >= sizeof small && (big = malloc((size_t)n + 1)) != NULL) {
        va_start(ap, fmt);
        vsnprintf(big, (size_t)n + 1, fmt, ap);
        va_end(ap);
    }
    add(t_view, big ? big : small, big ? (size_t)n : strlen(small));
    free(big);
}

void nmz__ex_putchar(int c) {
    char ch = (char)c;
    if (t_view) add(t_view, &ch, 1);
}

void nmz__ex_fputs(const char *s) {
    if (t_view && s) add(t_view, s, strlen(s));
}

void nmz__ex_puts(const char *s) {
    nmz__ex_fputs(s);
    nmz__ex_putchar('\n');
}

/* a character as people read it in a view: the newline and the space shown, control characters by number */
const char *nmz__ex_char_label(uint32_t cp, char *buf, size_t n) {
    if (cp == '\n')
        snprintf(buf, n, "%s", print_is_ascii() ? "\\n" : "⏎");
    else if (cp == ' ')
        snprintf(buf, n, "%s", print_is_ascii() ? "' '" : "␣");
    else if (cp == '\t')
        snprintf(buf, n, "\\t");
    else if (cp < 0x20 || cp == 0x7f || (cp >= 0x80 && print_is_ascii()))
        snprintf(buf, n, "U+%04X", (unsigned)cp);
    else {
        char u[5] = {0};
        nmz_utf8_encode(cp, u);
        snprintf(buf, n, "%s", u);
    }
    return buf;
}

/* ------------------------------------------------------------------ the views */

static int has_attention(const nmz_net *net) {
    int i;
    for (i = 0; i < nmz_net_layer_count(net); i++)
        if (nmz_layer_has_attention(nmz_net_layer((nmz_net *)net, i))) return 1;
    return 0;
}

nmz_status nmz_explain_trace(const nmz_trace_recorder *rec, const nmz_net *net, const nmz_explain_opts *o, int applied,
                             const nmz_explain_seq *seq, nmz_line_fn print, void *user) {
    nmz__ex_view v;
    nmz_explain_seq none;
    const nmz_vocab *vocab;
    if (!rec || !net) return nmz__fail(NMZ_ERR_ARG, "nmz_explain_trace: bad arguments");
    if (!seq) {
        memset(&none, 0, sizeof none);
        none.unit = none.layer = none.pos = none.head = -1;
        none.attn_n = 1;
        seq = &none;
    }
    vocab = nmz_net_vocab(net);
    nmz__ex_begin(&v, o, print, user);
    if (nmz_net_is_sequence(net) && vocab && has_attention(net)) {
        print_attn_trace(rec, vocab, &v.o, seq->pos, seq->attn_n, seq->head, seq->grad_e, net);
        print_update_section(rec, &v.o, applied);
    } else if (nmz_net_is_sequence(net) && vocab) {
        print_seq_trace(rec, vocab, &v.o, applied, seq->unit, seq->layer, seq->sv);
    } else {
        print_trace_all(rec, &v.o, applied);
    }
    return nmz__ex_end(&v);
}

nmz_status nmz_explain_matrix(const char *title, const nmz_tensor *t, int max_rows, int max_cols, const nmz_explain_opts *o,
                              nmz_line_fn print, void *user) {
    nmz__ex_view v;
    if (!t) return nmz__fail(NMZ_ERR_ARG, "nmz_explain_matrix: no tensor");
    nmz__ex_begin(&v, o, print, user);
    print_matrix_cols(title, t, max_rows, max_cols);
    return nmz__ex_end(&v);
}

char nmz_explain_heat(double v, double lo, double hi) { return heat_char(v, lo, hi); }
