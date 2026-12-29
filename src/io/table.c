/* table.c — tables: a data file's columns as float32 (and float64 where
 * kept), parsed once.
 *
 * A table is what a CSV or .nmzd file holds: rows × cols floats, the column
 * names, and for a column of class labels the class names (its values are
 * class ids). Datasets are made from it by choosing columns
 * (nmz_table_dataset) or by cutting windows from a series
 * (nmz_table_windows); the table itself never changes, so a server can
 * keep one in memory and share it between requests.
 *
 * A CSV's first row is kept both ways (its texts, and its numbers where it
 * has them) until a dataset is made: nmz_dataset_load_csv decides whether
 * it is a header by looking at the input columns only, and which columns
 * are inputs is known only then. Deciding it the same way here makes a
 * dataset from a table equal to the one read directly.
 *
 * Float64 columns: a column may also hold its values in
 * double precision (v64[c]): a CSV's numeric column whose values float32
 * cannot hold exactly (prices such as 2650.123), or a .nmzd column stored
 * as float64. Datasets take (float) of that value, the same float32 a CSV
 * always gave; windows are scaled from it in double, so nothing is lost
 * before the scaling.
 *
 * Reading a CSV is in csv.c, reading and writing .nmzd in nmzd.c. */
#include "table_internal.h"

#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

nmz_table_opts nmz_table_defaults(void) {
    nmz_table_opts o;
    o.delimiter = ',';
    o.header = -1;
    return o;
}

nmz_select nmz_select_defaults(void) {
    nmz_select s;
    memset(&s, 0, sizeof s);
    s.n_targets = 1;
    s.header = -1;
    return s;
}

nmz_window_opts nmz_window_defaults(void) {
    nmz_window_opts w;
    memset(&w, 0, sizeof w);
    w.window = 1;
    w.stride = 1;
    return w;
}

static const char *const k_wscale_names[] = {"none", "minmax", "zscore", "last"};

const char *nmz_wscale_name(nmz_wscale s) {
    return (int)s >= 0 && s < NMZ_WSCALE_COUNT ? k_wscale_names[s] : "?";
}

nmz_status nmz_wscale_parse(const char *s, nmz_wscale *out) {
    int i;
    if (!s || !out) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    for (i = 0; i < NMZ_WSCALE_COUNT; i++)
        if (!strcmp(s, k_wscale_names[i])) {
            *out = (nmz_wscale)i;
            return NMZ_OK;
        }
    if (!strcmp(s, "relative") || !strcmp(s, "rel-last")) {
        *out = NMZ_WSCALE_LAST;
        return NMZ_OK;
    }
    return nmz__fail(NMZ_ERR_ARG, "unknown window scaling '%s' (none, minmax, zscore, last)", s);
}

void nmz_table_free(nmz_table *t) {
    int64_t c;
    if (!t) return;
    for (c = 0; t->classes && c < t->cols; c++) free_strs(t->classes[c], t->nclass ? t->nclass[c] : 0);
    for (c = 0; t->v64 && c < t->cols; c++) free(t->v64[c]);
    free(t->v64);
    free(t->classes);
    free(t->nclass);
    free_strs(t->names, t->cols);
    free_strs(t->row0, t->cols);
    free_strs(t->bad_text, t->cols);
    free(t->bad_line);
    free(t->empty_line);
    free(t->digits);
    free(t->line);
    free(t->v);
    free(t->path);
    free(t);
}

int64_t nmz_table_rows(const nmz_table *t) { return t ? t->rows : 0; }
int64_t nmz_table_cols(const nmz_table *t) { return t ? t->cols : 0; }
int nmz_table_header_known(const nmz_table *t) { return t && !t->undecided; }

const char *nmz_table_col_name(const nmz_table *t, int64_t col) {
    if (!t || col < 0 || col >= t->cols) return NULL;
    if (t->names) return t->names[col];
    return t->row0 ? t->row0[col] : NULL; /* undecided: the first row, if it is a header */
}

int nmz_table_col_classes(const nmz_table *t, int64_t col) {
    return t && col >= 0 && col < t->cols && t->nclass ? t->nclass[col] : 0;
}

const char *nmz_table_class_name(const nmz_table *t, int64_t col, int k) {
    if (!t || col < 0 || col >= t->cols || !t->nclass || k < 0 || k >= t->nclass[col]) return NULL;
    return t->classes[col][k];
}

size_t nmz_table_bytes(const nmz_table *t) {
    size_t b;
    int64_t c;
    int k;
    if (!t) return 0;
    b = sizeof *t + (size_t)t->rows * (size_t)t->cols * sizeof(float) + (t->line ? (size_t)t->rows * sizeof *t->line : 0);
    for (c = 0; c < t->cols; c++) {
        b += 64;
        if (t->v64 && t->v64[c]) b += (size_t)t->rows * sizeof(double);
        if (t->names && t->names[c]) b += strlen(t->names[c]);
        if (t->row0 && t->row0[c]) b += strlen(t->row0[c]);
        for (k = 0; t->nclass && k < t->nclass[c]; k++) b += strlen(t->classes[c][k]) + 16;
    }
    return b;
}

/* the per-column arrays, all zero */
nmz_status nmz__table_alloc(nmz_table **out, int64_t rows, int64_t cols, const char *path) {
    nmz_table *t = calloc(1, sizeof *t);
    if (!t) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    t->rows = rows;
    t->cols = cols;
    t->v = malloc(nmz__add_sat(nmz__mul_sat(nmz__mul_sat((size_t)rows, (size_t)cols), sizeof(float)), 1));
    t->nclass = calloc((size_t)cols, sizeof *t->nclass);
    t->v64 = calloc((size_t)cols, sizeof *t->v64);
    t->classes = calloc((size_t)cols, sizeof *t->classes);
    t->bad_line = calloc((size_t)cols, sizeof *t->bad_line);
    t->bad_text = calloc((size_t)cols, sizeof *t->bad_text);
    t->empty_line = calloc((size_t)cols, sizeof *t->empty_line);
    t->digits = calloc((size_t)cols, 1);
    t->path = nmz__strdup(path ? path : "");
    if (!t->v || !t->nclass || !t->v64 || !t->classes || !t->bad_line || !t->bad_text || !t->empty_line || !t->digits ||
        !t->path) {
        nmz_table_free(t);
        return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    }
    *out = t;
    return NMZ_OK;
}

nmz_status nmz_table_create(nmz_table **out, int64_t rows, int64_t cols, const float *values, const char *const *names) {
    nmz_table *t = NULL;
    nmz_status s;
    int64_t c;
    if (!out || rows < 1 || cols < 1 || !values) return nmz__fail(NMZ_ERR_ARG, "a table needs rows, columns and values");
    *out = NULL;
    if ((s = nmz__table_alloc(&t, rows, cols, "")) != NMZ_OK) return s;
    memcpy(t->v, values, (size_t)rows * (size_t)cols * sizeof(float));
    if (!(t->names = calloc((size_t)cols, sizeof *t->names))) {
        nmz_table_free(t);
        return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    }
    for (c = 0; c < cols; c++) {
        char nm[24];
        snprintf(nm, sizeof nm, "c%" PRId64, c);
        if (!(t->names[c] = nmz__strdup(names && names[c] ? names[c] : nm))) {
            nmz_table_free(t);
            return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        }
    }
    *out = t;
    return NMZ_OK;
}

/* the class order with row 0 as data: shared with the .nmzd writer */
nmz_status nmz__table_remap_with_row0(const nmz_table *t, int64_t c, int *map, char ***names, int *n_out) {
    int nc = t->nclass[c], k, j, at = class_of(t->classes[c], nc, t->row0[c]);
    char **nm = calloc((size_t)nc + 1u, sizeof *nm);
    int *seen;
    size_t i;
    if (!nm) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    seen = calloc((size_t)nc + 1u, sizeof *seen);
    if (!seen) {
        free(nm);
        return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    }
    k = 0;
    if (at < 0) { /* a new class first */
        nm[k++] = t->row0[c];
    } else {
        map[at] = k;
        nm[k++] = t->classes[c][at];
        seen[at] = 1;
    }
    for (i = 1; i < (size_t)t->rows && k < nc + (at < 0); i++) { /* then first appearance in the other rows */
        int id = (int)t->v[i * (size_t)t->cols + (size_t)c];
        if (seen[id]) continue;
        seen[id] = 1;
        map[id] = k;
        nm[k++] = t->classes[c][id];
    }
    for (j = 0; j < nc; j++)
        if (!seen[j]) { /* (every class appears; kept for safety) */
            map[j] = k;
            nm[k++] = t->classes[c][j];
        }
    free(seen);
    *names = nm; /* pointers into the table */
    *n_out = k;
    return NMZ_OK;
}

/* ------------------------------------------------------- selecting */

/* the header decision and the names for one selection */
typedef struct view {
    const nmz_table *t;
    int header; /* row 0 is a header (undecided tables) */
    int r0;     /* the first data row */
    const char *name;
} view;

static const char *col_name(const view *v, int64_t c, char *buf, size_t n) {
    if (v->t->names) return v->t->names[c];
    if (v->header) return v->t->row0[c];
    snprintf(buf, n, "c%" PRId64, c);
    return buf;
}

static int64_t line_of(const view *v, int64_t r) { return v->t->line ? v->t->line[r] : r + 1; }

/* s[0..n) as a whole number 0..INT64_MAX (any length: leading zeros too) */
static int is_int(const char *s, size_t n, int64_t *out) {
    int64_t x = 0;
    size_t i;
    if (n == 0) return 0;
    for (i = 0; i < n; i++) {
        if (s[i] < '0' || s[i] > '9') return 0;
        if (x > (INT64_MAX - (s[i] - '0')) / 10) return 0;
        x = x * 10 + (s[i] - '0');
    }
    *out = x;
    return 1;
}

static int64_t find_name(const view *v, const char *s, size_t n) {
    int64_t c;
    char buf[24];
    for (c = 0; c < v->t->cols; c++) {
        const char *nm = col_name(v, c, buf, sizeof buf);
        if (strlen(nm) == n && !memcmp(nm, s, n)) return c;
    }
    return -1;
}

/* 1 if the spec names a column (rather than only indices) */
static int spec_has_names(const char *spec) {
    const char *p = spec;
    while (p && *p) {
        const char *e = strchr(p, ',');
        size_t n = e ? (size_t)(e - p) : strlen(p);
        size_t i;
        for (i = 0; i < n; i++)
            if (!((p[i] >= '0' && p[i] <= '9') || p[i] == '-' || p[i] == ' ')) return 1;
        p = e ? e + 1 : NULL;
    }
    return 0;
}

static nmz_status parse_spec(const view *v, const char *spec, int64_t *cols, int64_t max, int64_t *n_out) {
    const char *p = spec;
    int64_t n = 0;
    if (!spec || !*spec) return nmz__fail(NMZ_ERR_ARG, "an empty column list");
    while (*p) {
        const char *e = strchr(p, ','), *dots, *dash;
        size_t len = e ? (size_t)(e - p) : strlen(p);
        int64_t a = -1, b = -1, c, x, y;
        size_t j;
        while (len && *p == ' ') p++, len--;
        while (len && p[len - 1] == ' ') len--;
        if (!len) return nmz__fail(NMZ_ERR_ARG, "an empty item in the column list '%s'", spec);
        dots = NULL;
        for (j = 0; j + 1 < len; j++)
            if (p[j] == '.' && p[j + 1] == '.') {
                dots = p + j;
                break;
            }
        dash = memchr(p, '-', len);
        if (dots) { /* NAME..NAME */
            a = find_name(v, p, (size_t)(dots - p));
            b = find_name(v, dots + 2, len - (size_t)(dots - p) - 2);
            if (a < 0 || b < 0)
                return nmz__fail(NMZ_ERR_ARG, "no column named '%.*s'", (int)(a < 0 ? (size_t)(dots - p) : len - (size_t)(dots - p) - 2),
                                 a < 0 ? p : dots + 2);
        } else if (is_int(p, len, &x)) {
            a = b = x;
        } else if (dash && is_int(p, (size_t)(dash - p), &x) && is_int(dash + 1, len - (size_t)(dash - p) - 1, &y)) {
            a = x;
            b = y;
        } else {
            a = b = find_name(v, p, len);
            if (a < 0) {
                if (!v->header && !v->t->names)
                    return nmz__fail(NMZ_ERR_ARG, "no column named '%.*s' (the file has no header: name columns by index, "
                                                  "0-based, or c0, c1, ...)", (int)len, p);
                return nmz__fail(NMZ_ERR_ARG, "no column named '%.*s'", (int)len, p);
            }
        }
        if (a < 0 || b < 0 || a >= v->t->cols || b >= v->t->cols)
            return nmz__fail(NMZ_ERR_ARG, "column %.*s is out of range (the file has %" PRId64 " columns: 0..%" PRId64 ")", (int)len, p,
                             v->t->cols, v->t->cols - 1);
        if (b < a) return nmz__fail(NMZ_ERR_ARG, "the range %.*s runs backwards", (int)len, p);
        for (c = a; c <= b; c++) {
            if (n == max) return nmz__fail(NMZ_ERR_ARG, "too many columns in '%s'", spec);
            cols[n++] = c;
        }
        p = e ? e + 1 : p + len;
    }
    *n_out = n;
    return NMZ_OK;
}

/* the header rule for spec selections: a selected numeric column whose
 * first field is no number, or a first row of no numbers at all */
static int auto_header(const nmz_table *t, const int64_t *cols, int64_t n) {
    int64_t c;
    int all = 1, any = 0;
    for (c = 0; c < t->cols; c++) all &= !row0_number(t, c);
    for (c = 0; c < n; c++) any |= !t->nclass[cols[c]] && !row0_number(t, cols[c]);
    return all || any;
}

nmz_status nmz_table_columns(const nmz_table *t, int header, const char *spec, int64_t *cols, int64_t max, int64_t *n) {
    view v;
    if (!t || !spec || !cols || !n) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    v.t = t;
    v.header = t->undecided && (header == 1 || (header == -1 && spec_has_names(spec)));
    v.r0 = v.header;
    v.name = t->path;
    return parse_spec(&v, spec, cols, max, n);
}

/* a label column's class ids and names for the rows [r0, rows) */
typedef struct labels {
    char **names; /* pointers into the table */
    int n;
    int *map;     /* old id -> id, or NULL (unchanged) */
    int row0_id;  /* row 0's id when it is data */
} labels;

static void labels_free(labels *l) {
    if (l->map) free(l->names); /* the remapped list is ours */
    free(l->map);
    memset(l, 0, sizeof *l);
}

static nmz_status labels_get(const view *v, int64_t c, labels *l) {
    memset(l, 0, sizeof *l);
    l->row0_id = -1;
    if (v->t->undecided && !v->header) { /* row 0 is data */
        l->map = calloc((size_t)v->t->nclass[c] + 1u, sizeof *l->map);
        if (!l->map) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        if (nmz__table_remap_with_row0(v->t, c, l->map, &l->names, &l->n) != NMZ_OK) {
            free(l->map);
            l->map = NULL;
            return NMZ_ERR_NOMEM;
        }
        l->row0_id = class_of(l->names, l->n, v->t->row0[c]);
        return NMZ_OK;
    }
    l->names = v->t->classes[c];
    l->n = v->t->nclass[c];
    return NMZ_OK;
}

static int label_id(const view *v, const labels *l, int64_t c, int64_t r) {
    const float id = v->t->v[(size_t)r * (size_t)v->t->cols + (size_t)c];
    if (r == 0 && v->t->undecided) return l->row0_id;
    return l->map ? l->map[(int)id] : (int)id;
}

/* the value at row r of a numeric column */
static float num_at(const view *v, int64_t c, int64_t r) { return v->t->v[(size_t)r * (size_t)v->t->cols + (size_t)c]; }
/* the value in double precision: a float64 column's own, else the float32 one */
static double num64_at(const view *v, int64_t c, int64_t r) {
    return v->t->v64[c] ? v->t->v64[c][r] : (double)v->t->v[(size_t)r * (size_t)v->t->cols + (size_t)c];
}

/* the earliest field of these columns that is no number: its line and text */
static int first_bad(const view *v, const int64_t *cols, int64_t n, int64_t *line, const char **text, int64_t *col) {
    int64_t k;
    int best = 0;
    for (k = 0; k < n; k++) {
        int64_t c = cols[k], ln = 0;
        const char *tx = NULL;
        if (v->t->undecided && !v->header && !row0_value(v->t, c)) {
            ln = line_of(v, 0);
            tx = v->t->row0[c];
        } else if (v->t->nclass[c] && !v->t->bad_line[c]) { /* a .nmzd label column: no line to name */
            ln = INT64_MAX;
            tx = v->t->classes[c][0];
        } else if (v->t->nclass[c] || v->t->bad_line[c]) {
            ln = v->t->bad_line[c];
            tx = v->t->bad_text[c] ? v->t->bad_text[c] : "";
        }
        if (ln && (!best || ln < *line)) {
            best = 1;
            *line = ln;
            *text = tx;
            *col = c;
        }
    }
    return best;
}

/* "FILE:LINE: column N: 'x' is not a number" (a CSV), or for a .nmzd's
 * label column, which has no line, that the column holds labels */
static nmz_status bad_field(const view *v, const char *what, int64_t line, int64_t col, const char *text) {
    char buf[24];
    if (line == INT64_MAX)
        return nmz__fail(NMZ_ERR_FORMAT, "%s: %s %" PRId64 " ('%s') holds class labels ('%s', ...), not numbers", v->name, what,
                         col + 1, col_name(v, col, buf, sizeof buf), text);
    return nmz__fail(NMZ_ERR_FORMAT, "%s:%" PRId64 ": %s %" PRId64 ": '%s' is not a number", v->name, line, what, col + 1, text);
}

/* the dataset's input names: the chosen columns' */
static nmz_status set_input_names(const view *v, const int64_t *ic, int64_t ni, nmz_dataset *ds) {
    int64_t k;
    char buf[24];
    ds->input_names = calloc((size_t)ni, sizeof *ds->input_names);
    if (!ds->input_names) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    ds->n_input_names = ni;
    for (k = 0; k < ni; k++)
        if (!(ds->input_names[k] = nmz__strdup(col_name(v, ic[k], buf, sizeof buf)))) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    return NMZ_OK;
}

/* fill a dataset's targets from the chosen columns (one-hot for one label column) */
static nmz_status make_targets(const view *v, const int64_t *tc, int64_t nt, int one_hot, nmz_dataset *ds, const int64_t *rows,
                               int64_t n_rows) {
    int64_t k, r;
    if (one_hot) {
        labels l;
        nmz_status s = labels_get(v, tc[0], &l);
        if (s != NMZ_OK) return s;
        if (l.n < 2) {
            labels_free(&l);
            return nmz__fail(NMZ_ERR_FORMAT, "%s: the label column has only one class", v->name);
        }
        if (v->t->undecided && !v->header && !v->t->row0[tc[0]][0]) { /* row 0 comes first */
            labels_free(&l);
            return nmz__fail(NMZ_ERR_FORMAT, "%s:%" PRId64 ": empty class label", v->name, line_of(v, 0));
        }
        if (v->t->empty_line[tc[0]]) {
            int64_t ln = v->t->empty_line[tc[0]];
            labels_free(&l);
            return nmz__fail(NMZ_ERR_FORMAT, "%s:%" PRId64 ": empty class label", v->name, ln);
        }
        ds->n_outputs = ds->n_classes = l.n;
        ds->class_names = calloc((size_t)l.n, sizeof *ds->class_names);
        ds->y = calloc((size_t)ds->n_samples * (size_t)l.n, sizeof(float));
        if (!ds->class_names || !ds->y) {
            labels_free(&l);
            return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        }
        for (k = 0; k < l.n; k++)
            if (!(ds->class_names[k] = nmz__strdup(l.names[k]))) {
                labels_free(&l);
                return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
            }
        for (r = 0; r < n_rows; r++) ds->y[(size_t)r * (size_t)l.n + (size_t)label_id(v, &l, tc[0], rows[r])] = 1.0f;
        labels_free(&l);
        return NMZ_OK;
    }
    ds->n_outputs = nt;
    ds->y = malloc(nmz__add_sat(nmz__mul_sat(nmz__mul_sat((size_t)ds->n_samples, (size_t)nt), sizeof(float)), 1));
    if (!ds->y) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    for (r = 0; r < n_rows; r++)
        for (k = 0; k < nt; k++) ds->y[(size_t)r * (size_t)nt + (size_t)k] = num_at(v, tc[k], rows[r]);
    return NMZ_OK;
}

static nmz_status view_make(const nmz_table *t, const nmz_select *sel, view *v) {
    v->t = t;
    v->name = sel->name ? sel->name : t->path;
    v->header = 0;
    if (t->undecided) {
        if (sel->header == 1 || sel->header == 0) {
            v->header = sel->header;
        } else if (!sel->inputs && !sel->targets) { /* nmz_dataset_load_csv's rule: an input field of row 1 */
            int64_t c, n_in = sel->n_inputs > 0 ? sel->n_inputs : t->cols - (sel->n_targets > 0 ? sel->n_targets : 1);
            for (c = 0; c < n_in && c < t->cols; c++)
                if (!row0_number(t, c)) v->header = 1;
        } else if (spec_has_names(sel->inputs) || spec_has_names(sel->targets)) {
            v->header = 1; /* names come from the header */
        } else {
            v->header = -1; /* decided with the columns: see nmz_table_dataset */
        }
    }
    v->r0 = t->undecided && v->header == 1;
    return NMZ_OK;
}

/* the inputs and targets of a spec selection */
static nmz_status spec_columns(view *v, const nmz_select *sel, int64_t **ic, int64_t *ni, int64_t **tc, int64_t *nt) {
    int64_t *in = NULL, *tg = NULL, n_in = 0, n_tg = 0, c, k;
    nmz_status s;
    char *used;
    if (!sel->inputs && !sel->targets) return nmz__fail(NMZ_ERR_ARG, "choose the columns: inputs and targets");
    in = malloc((size_t)v->t->cols * sizeof *in);
    tg = malloc((size_t)v->t->cols * sizeof *tg);
    used = calloc((size_t)v->t->cols, 1);
    if (!in || !tg || !used) {
        s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        goto fail;
    }
    if (v->header == -1) v->header = 0; /* indices only: decided below from the columns */
    if (sel->inputs && (s = parse_spec(v, sel->inputs, in, v->t->cols, &n_in)) != NMZ_OK) goto fail;
    if (sel->targets && (s = parse_spec(v, sel->targets, tg, v->t->cols, &n_tg)) != NMZ_OK) goto fail;
    for (k = 0; k < n_in; k++) {
        if (used[in[k]]) {
            s = nmz__fail(NMZ_ERR_ARG, "column %" PRId64 " is chosen twice as an input", in[k]);
            goto fail;
        }
        used[in[k]] = 1;
    }
    for (k = 0; k < n_tg; k++) {
        if (used[tg[k]] == 2) {
            s = nmz__fail(NMZ_ERR_ARG, "column %" PRId64 " is chosen twice as a target", tg[k]);
            goto fail;
        }
        if (used[tg[k]] == 1) {
            s = nmz__fail(NMZ_ERR_ARG, "column %" PRId64 " is both an input and a target", tg[k]);
            goto fail;
        }
        used[tg[k]] = 2;
    }
    if (!sel->targets)
        for (c = 0; c < v->t->cols; c++)
            if (!used[c]) tg[n_tg++] = c;
    if (!sel->inputs)
        for (c = 0; c < v->t->cols; c++)
            if (!used[c]) in[n_in++] = c;
    if (n_in < 1 || (n_tg < 1 && !sel->inputs_only)) {
        s = nmz__fail(NMZ_ERR_ARG, "%s: %" PRId64 " input and %" PRId64 " target column(s): at least one of each is needed", v->name, n_in,
                      n_tg);
        goto fail;
    }
    if (v->t->undecided && sel->header == -1 && !spec_has_names(sel->inputs) && !spec_has_names(sel->targets)) {
        int64_t *all = malloc((size_t)(n_in + n_tg) * sizeof *all);
        if (!all) {
            s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
            goto fail;
        }
        memcpy(all, in, (size_t)n_in * sizeof *all);
        memcpy(all + n_in, tg, (size_t)n_tg * sizeof *all);
        v->header = auto_header(v->t, all, n_in + n_tg);
        free(all);
        v->r0 = v->header;
    }
    free(used);
    *ic = in;
    *ni = n_in;
    *tc = tg;
    *nt = n_tg;
    return NMZ_OK;
fail:
    free(in);
    free(tg);
    free(used);
    return s;
}

nmz_status nmz_table_dataset(const nmz_table *t, const nmz_select *selp, nmz_dataset **out) {
    nmz_select sel = selp ? *selp : nmz_select_defaults();
    view v;
    int64_t *ic = NULL, *tc = NULL, ni = 0, nt = 0, *rows = NULL, n, r, k, line, col;
    int one_hot = 0;
    const char *text;
    nmz_dataset *ds = NULL;
    nmz_status s;
    if (!t || !out) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    *out = NULL;
    view_make(t, &sel, &v);
    if (!sel.inputs && !sel.targets) { /* the legacy split, with its messages */
        int64_t n_targets = sel.n_targets, n_in;
        if (sel.inputs_only && sel.n_inputs == t->cols) { /* inputs only: prediction */
            n_targets = 0;
        } else if (sel.n_inputs > 0) {
            if (sel.n_inputs >= t->cols)
                return nmz__fail(NMZ_ERR_FORMAT, "%s:%" PRId64 ": %" PRId64 " column(s), but %" PRId64 " input column(s) plus at least one target are "
                                                 "needed", v.name, line_of(&v, 0), t->cols, sel.n_inputs);
            n_targets = t->cols - sel.n_inputs;
        }
        if (n_targets != 0 && (n_targets < 1 || n_targets >= t->cols))
            return nmz__fail(NMZ_ERR_FORMAT, "%s:%" PRId64 ": %" PRId64 " column(s) cannot hold %" PRId64 " target column(s) plus at least one input",
                             v.name, line_of(&v, 0), t->cols, n_targets);
        n_in = t->cols - n_targets;
        ic = malloc((size_t)t->cols * sizeof *ic);
        tc = malloc((size_t)t->cols * sizeof *tc);
        if (!ic || !tc) {
            s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
            goto done;
        }
        for (k = 0; k < n_in; k++) ic[k] = k;
        for (k = 0; k < n_targets; k++) tc[k] = n_in + k;
        ni = n_in;
        nt = n_targets;
    } else if ((s = spec_columns(&v, &sel, &ic, &ni, &tc, &nt)) != NMZ_OK) {
        return s;
    }
    n = t->rows - v.r0;
    if (n < 1) {
        s = nmz__fail(NMZ_ERR_FORMAT, "%s: only a header, no data rows", v.name);
        goto done;
    }
    if (t->broken_line) {
        s = nmz__fail(NMZ_ERR_FORMAT, "%s:%" PRId64 ": expected %" PRId64 " columns, found %" PRId64, v.name, t->broken_line, t->cols,
                      t->broken_n);
        goto done;
    }
    if (first_bad(&v, ic, ni, &line, &text, &col)) { /* inputs are numbers */
        s = bad_field(&v, "column", line, col, text);
        goto done;
    }
    if (nt == 0) {
        /* inputs only */
    } else if (nt == 1 && (t->nclass[tc[0]] || (t->undecided && !v.header && !row0_value(t, tc[0])))) {
        if (!t->nclass[tc[0]]) { /* a first-row label in a column of numbers: not a class list */
            s = nmz__fail(NMZ_ERR_FORMAT, "%s:%" PRId64 ": target column %" PRId64 ": '%s' is not a number", v.name, line_of(&v, 0),
                          tc[0] + 1, t->row0[tc[0]]);
            goto done;
        }
        one_hot = 1;
    } else if (first_bad(&v, tc, nt, &line, &text, &col)) {
        s = bad_field(&v, "target column", line, col, text);
        goto done;
    }
    rows = malloc((size_t)n * sizeof *rows);
    ds = calloc(1, sizeof *ds);
    if (!rows || !ds) {
        s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        goto done;
    }
    for (r = 0; r < n; r++) rows[r] = v.r0 + r;
    ds->n_samples = n;
    ds->n_inputs = ni;
    if ((s = nmz__dataset_memory_check((size_t)n, (size_t)ni, (size_t)(nt > 0 ? nt : 1))) != NMZ_OK) goto done;
    ds->x = malloc(nmz__add_sat(nmz__mul_sat(nmz__mul_sat((size_t)n, (size_t)ni), sizeof(float)), 1));
    if (!ds->x) {
        s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        goto done;
    }
    for (r = 0; r < n; r++)
        for (k = 0; k < ni; k++) ds->x[(size_t)r * (size_t)ni + (size_t)k] = num_at(&v, ic[k], rows[r]);
    s = make_targets(&v, tc, nt, one_hot, ds, rows, n);
    if (s == NMZ_OK) s = set_input_names(&v, ic, ni, ds); /* the header's names, or c0, c1, ... */
done:
    if (s == NMZ_OK) *out = ds;
    else nmz_dataset_free(ds);
    free(rows);
    free(ic);
    free(tc);
    return s;
}

/* ------------------------------------------------------------ windows */

/* the value that names a row's series: a number, or a label's class (row 0
 * of an undecided table holds no id: its label's id, or -1 if it is new) */
static float series_key(const view *v, int64_t c, int64_t r) {
    if (r == 0 && v->t->undecided && v->t->nclass[c]) return (float)class_of(v->t->classes[c], v->t->nclass[c], v->t->row0[c]);
    return num_at(v, c, r);
}

/* --- a set of windows' series: its values, a window's scale, a window's inputs */
size_t nmz__wsrc_bytes(const nmz__wsrc *x) {
    size_t b = 0;
    int64_t k;
    if (!x) return 0;
    for (k = 0; k < x->ncol; k++) b += (size_t)x->rows * (x->cd[k] ? sizeof(double) : sizeof(float));
    if (x->scales) b += 2 * (size_t)x->n_win * sizeof(double);
    return b + (size_t)x->n_win * sizeof *x->starts + sizeof *x;
}

void nmz__wsrc_free(nmz__wsrc *x) {
    int64_t k;
    if (!x || !x->owned) return;
    for (k = 0; x->cf && k < x->ncol; k++) {
        free(x->cf[k]);
        free(x->cd[k]);
    }
    free(x->cf);
    free(x->cd);
    free(x->ic);
    free(x->in_mode);
    free(x->starts);
    free(x->scales);
    free(x);
}

/* x' = (x - off) * mul for the window starting at row p (as nmz_table_windows always computed it) */
void nmz__wsrc_scale(const nmz__wsrc *w, int64_t p, double *offp, double *mulp) {
    double off = 0.0, mul = 1.0;
    int64_t r, j;
    if (w->scale == NMZ_WSCALE_MINMAX || w->scale == NMZ_WSCALE_ZSCORE) {
        double lo = HUGE_VAL, hi = -HUGE_VAL, sum = 0.0, sq = 0.0;
        int64_t cnt = 0;
        for (r = p; r < p + w->window; r++)
            for (j = 0; j < w->ns; j++) {
                double x = nmz__wsrc_val(w, w->sc[j], r);
                if (x < lo) lo = x;
                if (x > hi) hi = x;
                sum += x;
                cnt++;
            }
        if (w->scale == NMZ_WSCALE_MINMAX && w->has_range) { /* [min, max] -> [range_lo, range_hi] */
            off = lo;
            mul = hi > lo ? (w->range_hi - w->range_lo) / (hi - lo) : 0.0;
        } else if (w->scale == NMZ_WSCALE_MINMAX) {
            off = lo;
            mul = hi > lo ? 1.0 / (hi - lo) : 0.0;
        } else {
            double mean = sum / (double)cnt, sd;
            for (r = p; r < p + w->window; r++)
                for (j = 0; j < w->ns; j++) {
                    double d = nmz__wsrc_val(w, w->sc[j], r) - mean;
                    sq += d * d;
                }
            sd = sqrt(sq / (double)cnt);
            off = mean;
            mul = sd > 0.0 ? 1.0 / sd : 0.0;
        }
    } else if (w->scale == NMZ_WSCALE_LAST) { /* x / ref - 1 = (x - ref) * (1 / ref); ref checked when made */
        double rv = nmz__wsrc_val(w, w->ref, p + w->window - 1);
        off = rv;
        mul = 1.0 / rv;
    }
    *offp = off;
    *mulp = mul;
}

/* window k's inputs, [window, ni] row-major */
void nmz__wsrc_fill(const nmz__wsrc *w, int64_t k, float *xs) {
    int64_t p = w->starts[k], r, j;
    double off, mul;
    nmz__wsrc_scale(w, p, &off, &mul);
    for (r = 0; r < w->window; r++)
        for (j = 0; j < w->ni; j++) {
            double x = nmz__wsrc_val(w, w->ic[j], p + r);
            if (w->scale != NMZ_WSCALE_NONE && w->in_mode[j] == 1) x = w->add ? (x - off) * mul + w->add : (x - off) * mul;
            else if (w->in_mode[j] == 2) x = x * mul; /* scale only */
            xs[(size_t)r * (size_t)w->ni + (size_t)j] = (float)x;
        }
}

/* the series of a set of windows: the columns they read, copied once from the table in the
 * precision it holds them (a float64 column as double, else float: nmz__wsrc_val gives num64_at's double) */
static nmz_status wsrc_make(const view *v, const int64_t *ic, int64_t ni, const int64_t *sc, int64_t ns, const int64_t *so,
                            int64_t nso, int64_t ref, const nmz_window_opts *w, int64_t *starts, int64_t n_win,
                            nmz__wsrc **out) {
    const nmz_table *t = v->t;
    nmz__wsrc *x = calloc(1, sizeof *x);
    int64_t *map = malloc((size_t)t->cols * sizeof *map), c, k, r;
    if (!x || !map) goto oom;
    for (c = 0; c < t->cols; c++) map[c] = -1;
    x->rows = t->rows;
    x->window = w->window;
    x->ni = ni;
    x->ns = ns;
    x->scale = w->scale;
    x->has_range = w->has_range;
    x->range_lo = w->range_lo;
    x->range_hi = w->range_hi;
    x->add = w->scale == NMZ_WSCALE_MINMAX && w->has_range ? w->range_lo : 0.0;
    x->starts = starts;
    x->n_win = n_win;
    x->owned = 1;
    if (!(x->ic = malloc(((size_t)ni + (size_t)ns + 1) * sizeof *x->ic)) || !(x->in_mode = calloc((size_t)ni + 1, 1)) ||
        !(x->cf = calloc((size_t)t->cols, sizeof *x->cf)) || !(x->cd = calloc((size_t)t->cols, sizeof *x->cd)))
        goto oom;
    x->sc = x->ic + ni;
    /* the needed columns, in a fixed order: inputs, scale columns, the reference */
#define NEED(col)                                                                                                      \
    do {                                                                                                               \
        if (map[col] < 0) map[col] = x->ncol++;                                                                        \
    } while (0)
    for (k = 0; k < ni; k++) NEED(ic[k]);
    for (k = 0; k < ns; k++) NEED(sc[k]);
    if (ref >= 0) NEED(ref);
#undef NEED
    for (k = 0; k < ni; k++) x->ic[k] = map[ic[k]];
    for (k = 0; k < ns; k++) x->sc[k] = map[sc[k]];
    x->ref = ref >= 0 ? map[ref] : -1;
    for (k = 0; k < ni; k++) { /* 1 = a scale column, 2 = scale only (as before: is_sc of the input's column) */
        int64_t j;
        for (j = 0; j < ns; j++)
            if (sc[j] == ic[k]) x->in_mode[k] = 1;
        for (j = 0; j < nso; j++)
            if (so[j] == ic[k]) x->in_mode[k] = 2;
    }
    for (c = 0; c < t->cols; c++) {
        int64_t m = map[c];
        if (m < 0) continue;
        if (t->v64[c]) {
            if (!(x->cd[m] = malloc((size_t)t->rows * sizeof(double) + 1))) goto oom;
            for (r = 0; r < t->rows; r++) x->cd[m][r] = num64_at(v, c, r);
        } else {
            if (!(x->cf[m] = malloc((size_t)t->rows * sizeof(float) + 1))) goto oom;
            for (r = 0; r < t->rows; r++) x->cf[m][r] = t->v[(size_t)r * (size_t)t->cols + (size_t)c];
        }
    }
    free(map);
    *out = x;
    return NMZ_OK;
oom:
    free(map);
    if (x) x->starts = NULL; /* the caller's still */
    nmz__wsrc_free(x);
    return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
}

nmz_status nmz_table_windows(const nmz_table *t, const nmz_select *selp, const nmz_window_opts *wp, nmz_dataset **out) {
    nmz_select sel = selp ? *selp : nmz_select_defaults();
    nmz_window_opts w = wp ? *wp : nmz_window_defaults();
    view v;
    int64_t *ic = NULL, *tc = NULL, *sc = NULL, ni = 0, nt = 0, ns = 0, ref = -1, series = -1, line, col, span;
    int64_t *starts = NULL, n_win = 0, cap = 0, r, k, j, *so = NULL, nso = 0, mark = -1;
    int one_hot = 0, *tmode = NULL;
    const char *text;
    char text_buf[64];
    nmz_dataset *ds = NULL;
    nmz__wsrc *src = NULL;
    nmz_status s;
    if (!t || !out) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    *out = NULL;
    if (w.window < 1) return nmz__fail(NMZ_ERR_ARG, "the window must be at least 1 row");
    if (w.stride < 1) return nmz__fail(NMZ_ERR_ARG, "the stride must be >= 1");
    if (w.horizon < 0) return nmz__fail(NMZ_ERR_ARG, "the horizon must be >= 0");
    if ((int)w.scale < 0 || w.scale >= NMZ_WSCALE_COUNT) return nmz__fail(NMZ_ERR_ARG, "invalid window scaling");
    if (w.scale_targets < 0 || w.scale_targets > 2) return nmz__fail(NMZ_ERR_ARG, "scale_targets is 0, 1 or 2");
    if (!sel.inputs && !sel.targets) return nmz__fail(NMZ_ERR_ARG, "windows need their columns: inputs and targets");
    if (w.has_range && (w.scale != NMZ_WSCALE_MINMAX || !(w.range_hi > w.range_lo) || !isfinite(w.range_lo) ||
                        !isfinite(w.range_hi)))
        return nmz__fail(NMZ_ERR_ARG, "a scale range is for minmax, as LO,HI with LO < HI (e.g. minmax:-1,1)");
    if (w.rows && w.stride != 1) return nmz__fail(NMZ_ERR_ARG, "with a column of window ends (rows), the stride is 1");
    if ((w.scale_only || w.target_modes) && w.scale == NMZ_WSCALE_NONE)
        return nmz__fail(NMZ_ERR_ARG, "%s needs a window scaling (minmax, zscore or last)",
                         w.scale_only ? "a scale-only column set" : "a scaling mode per target");
    view_make(t, &sel, &v);
    if ((s = spec_columns(&v, &sel, &ic, &ni, &tc, &nt)) != NMZ_OK) return s;
    if (t->broken_line) {
        s = nmz__fail(NMZ_ERR_FORMAT, "%s:%" PRId64 ": expected %" PRId64 " columns, found %" PRId64, v.name, t->broken_line, t->cols,
                      t->broken_n);
        goto done;
    }
    sc = malloc((size_t)t->cols * sizeof *sc);
    if (!sc) {
        s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        goto done;
    }
    if (w.scale != NMZ_WSCALE_NONE) {
        if (w.scale_columns) {
            if ((s = parse_spec(&v, w.scale_columns, sc, t->cols, &ns)) != NMZ_OK) goto done;
        } else {
            memcpy(sc, ic, (size_t)ni * sizeof *sc);
            ns = ni;
        }
        if (w.scale == NMZ_WSCALE_LAST) {
            if (w.scale_ref) {
                int64_t one;
                if ((s = parse_spec(&v, w.scale_ref, &ref, 1, &one)) != NMZ_OK) goto done;
            } else {
                ref = sc[ns - 1];
            }
        }
    }
    if (w.series) {
        int64_t one;
        if ((s = parse_spec(&v, w.series, &series, 1, &one)) != NMZ_OK) goto done;
    }
    if (w.rows) {
        int64_t one;
        if ((s = parse_spec(&v, w.rows, &mark, 1, &one)) != NMZ_OK) goto done;
        if (first_bad(&v, &mark, 1, &line, &text, &col)) {
            s = bad_field(&v, "window-end column", line, col, text);
            goto done;
        }
    }
    if (w.scale_only) {
        if (!(so = malloc((size_t)t->cols * sizeof *so))) {
            s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
            goto done;
        }
        if ((s = parse_spec(&v, w.scale_only, so, t->cols, &nso)) != NMZ_OK) goto done;
        for (k = 0; k < nso; k++) {
            int in_inputs = 0;
            for (j = 0; j < ni; j++) in_inputs |= ic[j] == so[k];
            for (j = 0; j < ns; j++)
                if (sc[j] == so[k]) {
                    s = nmz__fail(NMZ_ERR_ARG, "column %s is both a scale column and a scale-only column",
                                  col_name(&v, so[k], text_buf, sizeof text_buf));
                    goto done;
                }
            if (!in_inputs) {
                s = nmz__fail(NMZ_ERR_ARG, "scale-only column %s is not an input column",
                              col_name(&v, so[k], text_buf, sizeof text_buf));
                goto done;
            }
        }
    }
    /* a mode per target column (no count is fixed) */
    if (!(tmode = malloc((size_t)(nt > 0 ? nt : 1) * sizeof *tmode))) {
        s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        goto done;
    }
    for (k = 0; k < (nt > 0 ? nt : 1); k++) tmode[k] = w.scale != NMZ_WSCALE_NONE ? w.scale_targets : 0;
    if (w.target_modes) { /* one per target, or one for all */
        const char *p = w.target_modes;
        int64_t n = 0;
        int all;
        while (*p) {
            const char *c = strchr(p, ',');
            size_t len = c ? (size_t)(c - p) : strlen(p);
            int m = len == 4 && !strncmp(p, "none", 4) ? 0 : len == 4 && !strncmp(p, "same", 4) ? 1
                  : len == 4 && !strncmp(p, "diff", 4) ? 2 : -1;
            if (m < 0) {
                s = nmz__fail(NMZ_ERR_ARG, "target scaling '%.*s': each is none, same or diff", (int)len, p);
                goto done;
            }
            if (n < nt || n == 0) tmode[n] = m;
            n++; /* (more than the targets: refused below) */
            p = c ? c + 1 : p + len;
        }
        all = n == 1;
        if (!all && n != nt) {
            s = nmz__fail(NMZ_ERR_ARG, "%" PRId64 " target scaling modes for %" PRId64 " target columns (give one, or one per target)", n,
                          nt);
            goto done;
        }
        for (k = 1; all && k < nt; k++) tmode[k] = tmode[0];
    }
    if (first_bad(&v, ic, ni, &line, &text, &col)) {
        s = bad_field(&v, "column", line, col, text);
        goto done;
    }
    if (ns && first_bad(&v, sc, ns, &line, &text, &col)) {
        s = bad_field(&v, "scale column", line, col, text);
        goto done;
    }
    if (ref >= 0 && first_bad(&v, &ref, 1, &line, &text, &col)) {
        s = bad_field(&v, "reference column", line, col, text);
        goto done;
    }
    if (nt == 1 && t->nclass[tc[0]]) {
        one_hot = 1;
        if (w.scale_targets || tmode[0]) {
            s = nmz__fail(NMZ_ERR_ARG, "the target is a column of class labels: it cannot be scaled");
            goto done;
        }
    } else if (first_bad(&v, tc, nt, &line, &text, &col)) {
        s = bad_field(&v, "target column", line, col, text);
        goto done;
    }
    /* the windows: within each run of the series column's value; a window and its horizon span rows [p, p + span] */
    span = nmz__add64(w.window - 1, w.horizon);
    if (span < 0) span = INT64_MAX; /* (more rows than any series has) */
    for (r = v.r0; r < t->rows;) {
        int64_t end = r + 1, p;
        if (series >= 0) {
            float a = series_key(&v, series, r);
            while (end < t->rows) {
                float b = series_key(&v, series, end);
                if (!(b == a || (isnan(a) && isnan(b)))) break;
                end++;
            }
        } else {
            end = t->rows;
        }
        for (p = r; span < end - p; p = w.stride < end - p ? p + w.stride : end) {
            if (mark >= 0) { /* only the rows the column marks end a window */
                double m = num_at(&v, mark, p + w.window - 1);
                if (m == 0.0 || isnan(m)) continue;
            }
            if (n_win == cap) {
                int64_t *q = realloc(starts, (size_t)(cap = cap ? cap * 2 : 1024) * sizeof *q);
                if (!q) {
                    s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
                    goto done;
                }
                starts = q;
            }
            starts[n_win++] = p;
        }
        r = end;
    }
    if (n_win < 1) {
        s = nmz__fail(NMZ_ERR_FORMAT, "%s: no window of %" PRId64 " row(s)%s fits (%" PRId64 " data rows%s)", v.name, w.window,
                      w.horizon ? " plus the horizon" : "", t->rows - v.r0, series >= 0 ? ", within each series" : "");
        goto done;
    }
    /* the series the windows are cut from: the input, scale, reference and scale-only columns,
     * one copy, in the precision the table holds them; every window is computed from it by nmz__wsrc_fill,
     * all at once here, or each when a batch needs it (a lazy dataset) */
    if ((s = wsrc_make(&v, ic, ni, sc, ns, so, nso, ref, &w, starts, n_win, &src)) != NMZ_OK) goto done;
    starts = NULL; /* the source's now */
    {
        double win_bytes = (double)n_win * ((double)w.window * ni + (one_hot ? t->nclass[tc[0]] : nt)) * 4.0;
        double lazy_bytes = (double)nmz__wsrc_bytes(src) + (double)n_win * (one_hot ? t->nclass[tc[0]] : nt) * 4.0;
        double bytes = w.lazy ? lazy_bytes : win_bytes;
        char what[200];
        if (bytes > (double)SIZE_MAX / 2) {
            s = nmz__fail(NMZ_ERR_ARG, "%" PRId64 " windows of %" PRId64 " x %" PRId64 " values are too many", n_win, w.window, ni);
            goto done;
        }
        if (w.lazy)
            snprintf(what, sizeof what, "the series of %" PRId64 " rows x %" PRId64 " column(s) and the targets of %" PRId64 " windows", t->rows,
                     src->ncol, n_win);
        else
            snprintf(what, sizeof what, "%" PRId64 " windows of %" PRId64 " x %" PRId64 " values", n_win, w.window, ni);
        if ((s = nmz__host_memory_check((size_t)bytes, what)) != NMZ_OK) goto done;
    }
    if (w.scale == NMZ_WSCALE_LAST) /* every window's reference, checked now (the first bad one, in order) */
        for (k = 0; k < n_win; k++) {
            int64_t er = src->starts[k] + w.window - 1;
            double rv = nmz__wsrc_val(src, src->ref, er);
            if (rv == 0.0 || !isfinite(rv)) {
                s = nmz__fail(NMZ_ERR_NUMERIC, "%s:%" PRId64 ": the reference value of the window ending here is %g", v.name,
                              line_of(&v, er), rv);
                goto done;
            }
        }
    ds = calloc(1, sizeof *ds);
    if (!ds) {
        s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        goto done;
    }
    ds->n_samples = n_win;
    ds->n_inputs = w.window * ni;
    ds->sample_rank = 2;
    ds->sample_shape[0] = w.window;
    ds->sample_shape[1] = ni;
    if ((s = set_input_names(&v, ic, ni, ds)) != NMZ_OK) goto done;
    if (!w.lazy && !(ds->x = malloc((size_t)n_win * (size_t)ds->n_inputs * sizeof(float) + 1))) {
        s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        goto done;
    }
    {
        int64_t *trow = malloc((size_t)n_win * sizeof *trow);
        int scaled = 0;
        if (!trow) {
            s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
            goto done;
        }
        for (k = 0; k < n_win; k++) trow[k] = src->starts[k] + w.window - 1 + w.horizon;
        s = make_targets(&v, tc, nt, one_hot, ds, trow, n_win);
        free(trow);
        if (s != NMZ_OK) goto done;
        for (j = 0; j < nt && w.scale != NMZ_WSCALE_NONE && !one_hot; j++) scaled |= tmode[j];
        for (k = 0; k < n_win; k++) {
            double off = 0.0, mul = 1.0;
            if (!w.lazy) nmz__wsrc_fill(src, k, ds->x + (size_t)k * ds->n_inputs);
            if (scaled) { /* from the targets' values in double precision too, with the window's own scale */
                float *ys = ds->y + (size_t)k * (size_t)nt;
                const int64_t tr = src->starts[k] + w.window - 1 + w.horizon;
                nmz__wsrc_scale(src, src->starts[k], &off, &mul);
                for (j = 0; j < nt; j++) {
                    int m = tmode[j];
                    double y = num64_at(&v, tc[j], tr);
                    if (m == 1) ys[j] = (float)(src->add ? (y - off) * mul + src->add : (y - off) * mul);
                    else if (m == 2) ys[j] = (float)(y * mul);
                }
            }
        }
    }
    if (w.lazy) {
        ds->lazy = src;
        src = NULL;
    }
done:
    if (s == NMZ_OK) *out = ds;
    else nmz_dataset_free(ds);
    nmz__wsrc_free(src);
    free(starts);
    free(ic);
    free(tc);
    free(sc);
    free(so);
    free(tmode);
    return s;
}
