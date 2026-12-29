/* csv.c — a CSV file as a table (table.c): the first row kept both ways
 * until a dataset decides whether it is a header; float64 where float32
 * cannot hold a value exactly. */
#include "table_internal.h"

#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* 1 when float32 does not hold d exactly (a NaN does not count) */
/* the significant digits a number is written with: "0.001250" 3, "1234.5678" 8, "1e-5" 1, "1200" 4 */
static int sig_digits(const char *f) {
    int n = 0, zeros = 0, started = 0, after_point = 0;
    for (; *f && *f != 'e' && *f != 'E'; f++) {
        if (*f == '.') {
            after_point = 1;
            n += zeros; /* 1200.5: the zeros before the point are digits */
            zeros = 0;
            continue;
        }
        if (*f < '0' || *f > '9') continue;
        if (*f == '0' && !started) continue; /* leading zeros */
        started = 1;
        if (*f == '0') {
            zeros++; /* counted only when a digit follows, or before the point */
            continue;
        }
        n += zeros + 1;
        zeros = 0;
    }
    if (!after_point) n += zeros; /* 1200: its zeros say its size */
    return n > 255 ? 255 : n; /* kept in a byte: more than any float holds (float64 keeps 17); it is compared with 7 */
}

/* a cell with no number in it: empty, or nan (any case) */
static int missing_cell(const char *f) {
    while (*f == ' ' || *f == '\t') f++;
    if (!*f) return 1;
    if (*f == '-' || *f == '+') f++;
    return (f[0] == 'n' || f[0] == 'N') && (f[1] == 'a' || f[1] == 'A') && (f[2] == 'n' || f[2] == 'N') && !f[3];
}

static int f32_inexact(double d) { return d == d && (double)(float)d != d; }

/* column c keeps double precision from row i on: rows before i were exact in float32, so their doubles are
 * their floats */
static int keep_f64(nmz_table *t, int64_t c, int64_t i) {
    int64_t r;
    if (t->v64[c]) return 0;
    if (!(t->v64[c] = malloc((size_t)t->rows * sizeof(double) + 1))) return -1;
    for (r = 0; r < i; r++) t->v64[c][r] = (double)t->v[(size_t)r * (size_t)t->cols + (size_t)c];
    return 0;
}

/* ------------------------------------------------------------------ CSV */

nmz_status nmz__table_load_csv(nmz_table **out, const char *path, const nmz_table_opts *o) {
    char *buf = NULL;
    nmz__csv_row *rows = NULL;
    int64_t n_rows = 0, cols, i, c, first, start;
    int cap;
    nmz_table *t = NULL;
    nmz_status s;
    if (o->delimiter == '\0' || o->delimiter == '\n' || o->delimiter == '"')
        return nmz__fail(NMZ_ERR_ARG, "invalid CSV delimiter");
    if ((s = nmz__csv_read_all(path, &buf)) != NMZ_OK) return s;
    if ((s = nmz__csv_split(buf, o->delimiter, &rows, &n_rows)) != NMZ_OK) goto done;
    if (n_rows == 0) {
        s = nmz__fail(NMZ_ERR_FORMAT, "%s: no data rows", path);
        goto done;
    }
    cols = rows[0].n;
    first = o->header == 1;             /* a known header: dropped now */
    start = o->header == -1 ? 1 : first; /* rows that decide the label columns */
    if (first >= n_rows) {
        s = nmz__fail(NMZ_ERR_FORMAT, "%s: only a header, no data rows", path);
        goto done;
    }
    if ((s = nmz__table_alloc(&t, n_rows - first, cols, path)) != NMZ_OK) goto done;
    for (i = first; i < n_rows; i++)
        if (rows[i].n != cols) { /* kept for the message; the row is read as empty fields */
            static char empty[] = "";
            char **f = malloc((size_t)cols * sizeof *f);
            if (!f) {
                s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
                goto done;
            }
            if (!t->broken_line) {
                t->broken_line = rows[i].line;
                t->broken_n = rows[i].n;
            }
            for (c = 0; c < cols; c++) f[c] = c < rows[i].n ? rows[i].f[c] : empty;
            free(rows[i].f);
            rows[i].f = f;
            rows[i].n = cols;
        }
    t->undecided = o->header == -1;
    t->line = malloc((size_t)t->rows * sizeof *t->line);
    if (!t->line) {
        s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        goto done;
    }
    for (i = first; i < n_rows; i++) t->line[i - first] = rows[i].line;
    if (t->undecided || first) { /* the first row's texts: a header's names, or kept until decided */
        char **txt = calloc((size_t)cols, sizeof *txt);
        if (!txt) {
            s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
            goto done;
        }
        for (c = 0; c < cols; c++)
            if (!(txt[c] = nmz__strdup(rows[0].f[c]))) {
                free_strs(txt, cols);
                s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
                goto done;
            }
        if (first) t->names = txt;
        else t->row0 = txt;
    } else { /* no header: c0, c1, ... */
        t->names = calloc((size_t)cols, sizeof *t->names);
        if (!t->names) {
            s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
            goto done;
        }
        for (c = 0; c < cols; c++) {
            char nm[24];
            snprintf(nm, sizeof nm, "c%" PRId64, c);
            if (!(t->names[c] = nmz__strdup(nm))) {
                s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
                goto done;
            }
        }
    }
    /* one row-major pass: every field parsed once; a column with a field that
     * is no number (from `start` on) holds labels, read again below */
    if (t->undecided) /* row 0: its numbers, or NaN (first: the rows below may copy it into a float64 column) */
        for (c = 0; c < cols; c++) {
            double d;
            t->v[c] = nmz__csv_number_d(rows[0].f[c], &d) ? (float)d : NAN;
            if (t->v[c] == t->v[c] && sig_digits(rows[0].f[c]) > t->digits[c]) t->digits[c] = (unsigned char)sig_digits(rows[0].f[c]);
            if (t->v[c] == t->v[c] && f32_inexact(d)) {
                if (keep_f64(t, c, 0)) {
                    s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
                    goto done;
                }
                t->v64[c][0] = d;
            }
        }
    for (i = start; i < n_rows; i++) {
        const int64_t ri = i - first;
        float *row = t->v + (size_t)ri * (size_t)cols;
        for (c = 0; c < cols; c++) {
            double d;
            if (missing_cell(rows[i].f[c])) { /* an empty or nan cell is a missing number, not a label */
                row[c] = NAN;
                if (t->v64[c]) t->v64[c][ri] = NAN;
                continue;
            }
            if (!nmz__csv_number_d(rows[i].f[c], &d)) {
                row[c] = NAN;
                if (!t->bad_line[c]) {
                    t->bad_line[c] = rows[i].line;
                    if (!(t->bad_text[c] = nmz__strdup(rows[i].f[c]))) {
                        s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
                        goto done;
                    }
                }
                continue;
            }
            row[c] = (float)d;
            {
                int dg = sig_digits(rows[i].f[c]);
                if (dg > t->digits[c]) t->digits[c] = (unsigned char)dg;
            }
            if (!t->v64[c] && f32_inexact(d) && keep_f64(t, c, ri)) {
                s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
                goto done;
            }
            if (t->v64[c]) t->v64[c][ri] = d;
        }
    }
    for (c = 0; c < cols; c++) {
        if (t->bad_line[c] && t->v64[c]) { /* a label column: no float64 values */
            free(t->v64[c]);
            t->v64[c] = NULL;
        }
        if (!t->bad_line[c]) continue; /* numbers */
        cap = 16; /* the column's classes grow as labels come (no count is fixed) */
        t->classes[c] = calloc((size_t)cap, sizeof(char *));
        if (!t->classes[c]) {
            s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
            goto done;
        }
        if (t->undecided) t->v[c] = NAN; /* row 0 of a label column: decided when a dataset is made */
        for (i = start; i < n_rows; i++) {
            const char *lab = rows[i].f[c];
            int k = class_of(t->classes[c], t->nclass[c], lab);
            if (k < 0) {
                if (t->nclass[c] == cap) {
                    int nc = cap > INT_MAX / 2 ? INT_MAX : cap * 2;
                    char **names = nc > cap ? realloc(t->classes[c], (size_t)nc * sizeof *names) : NULL;
                    if (!names) {
                        s = nmz__fail(NMZ_ERR_NOMEM, "out of memory (%d classes in column %" PRId64 ")", t->nclass[c], c + 1);
                        goto done;
                    }
                    memset(names + cap, 0, (size_t)(nc - cap) * sizeof *names);
                    t->classes[c] = names;
                    cap = nc;
                }
                if (!*lab && !t->empty_line[c]) t->empty_line[c] = rows[i].line;
                if (!(t->classes[c][t->nclass[c]] = nmz__strdup(lab))) {
                    s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
                    goto done;
                }
                k = t->nclass[c]++;
            }
            t->v[(size_t)(i - first) * (size_t)cols + (size_t)c] = (float)k;
        }
    }
    s = NMZ_OK;
done:
    if (s == NMZ_OK) *out = t;
    else nmz_table_free(t);
    nmz__csv_free_rows(rows, n_rows);
    free(buf);
    return s;
}
