/* table.c — tables: a data file's columns as float32 (and float64 where
 * kept, decision 215), parsed once.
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
 * Float64 columns (decision 215): a column may also hold its values in
 * double precision (v64[c]): a CSV's numeric column whose values float32
 * cannot hold exactly (prices such as 2650.123), or a .nmzd column stored
 * as float64. Datasets take (float) of that value, the same float32 a CSV
 * always gave; windows are scaled from it in double, so nothing is lost
 * before the scaling.
 *
 * .nmzd (DESIGN §7.1), little-endian:
 *   magic 89 4E 4D 5A 44 0D 0A 1A, u32 version (1, or 2 with float64
 *   columns), u32 flags (bit 0: the first data row is a CSV's undecided
 *   first row), u64 rows, u32 cols, u32 dtype (1 = float32; 3 = per column,
 *   version 2); per column: string name, [version 2: u32 dtype, 1 = f32 or
 *   2 = f64], u32 class count C, C × string; u32 section count, sections
 *   (string tag, u32 length, bytes); the values row-major, each column in
 *   its width; u32 CRC-32 of every byte before. Strings are u32 length +
 *   bytes (at most 4096). A file without float64 columns is version 1, so
 *   older readers keep reading it. */
#include "internal.h"

#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NMZ_TABLE_MAX_CLASSES 10000 /* as nmz_dataset_load_csv */
#define NMZ_TABLE_MAX_COLS 1000000
#define NMZ_TABLE_MAX_STR 4096
#define NMZ_TABLE_MAX_SECTIONS 64

static const unsigned char k_nmzd_magic[8] = {0x89, 'N', 'M', 'Z', 'D', '\r', '\n', 0x1a};

struct nmz_table {
    int rows, cols;   /* rows include an undecided first row */
    float *v;         /* rows × cols; label columns hold class ids; NaN where row 0 is no number */
    double **v64;     /* cols: the column's values in double precision (rows), or NULL (decision 215) */
    int undecided;    /* row 0 is a CSV's first row, maybe a header */
    char **names;     /* cols: the names, when decided (else computed per selection) */
    char **row0;      /* undecided: row 0's texts */
    int *nclass;      /* cols: classes (0 = a numeric column) */
    char ***classes;  /* cols × nclass names, in the order of their ids */
    int *bad_line;    /* cols: the first field that is no number (rows >= 1 when undecided), 0 = none */
    char **bad_text;  /* its text */
    int *empty_line;  /* label columns: the first empty label, 0 = none */
    int *line;        /* rows: CSV line numbers, or NULL */
    int broken_line;  /* a CSV row with another number of fields (its line), 0 = none: */
    int broken_n;     /* reported when a dataset is made, after the checks the loader makes first */
    char *path;
};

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

static void free_strs(char **v, int n) {
    int i;
    if (!v) return;
    for (i = 0; i < n; i++) free(v[i]);
    free(v);
}

void nmz_table_free(nmz_table *t) {
    int c;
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
    free(t->line);
    free(t->v);
    free(t->path);
    free(t);
}

int nmz_table_rows(const nmz_table *t) { return t ? t->rows : 0; }
int nmz_table_cols(const nmz_table *t) { return t ? t->cols : 0; }
int nmz_table_header_known(const nmz_table *t) { return t && !t->undecided; }

const char *nmz_table_col_name(const nmz_table *t, int col) {
    if (!t || col < 0 || col >= t->cols) return NULL;
    if (t->names) return t->names[col];
    return t->row0 ? t->row0[col] : NULL; /* undecided: the first row, if it is a header */
}

int nmz_table_col_classes(const nmz_table *t, int col) {
    return t && col >= 0 && col < t->cols && t->nclass ? t->nclass[col] : 0;
}

const char *nmz_table_class_name(const nmz_table *t, int col, int k) {
    if (!t || col < 0 || col >= t->cols || !t->nclass || k < 0 || k >= t->nclass[col]) return NULL;
    return t->classes[col][k];
}

size_t nmz_table_bytes(const nmz_table *t) {
    size_t b;
    int c, k;
    if (!t) return 0;
    b = sizeof *t + (size_t)t->rows * (size_t)t->cols * sizeof(float) + (t->line ? (size_t)t->rows * sizeof(int) : 0);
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
static nmz_status table_alloc(nmz_table **out, int rows, int cols, const char *path) {
    nmz_table *t = calloc(1, sizeof *t);
    if (!t) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    t->rows = rows;
    t->cols = cols;
    t->v = malloc((size_t)rows * (size_t)cols * sizeof(float) + 1);
    t->nclass = calloc((size_t)cols, sizeof *t->nclass);
    t->v64 = calloc((size_t)cols, sizeof *t->v64);
    t->classes = calloc((size_t)cols, sizeof *t->classes);
    t->bad_line = calloc((size_t)cols, sizeof *t->bad_line);
    t->bad_text = calloc((size_t)cols, sizeof *t->bad_text);
    t->empty_line = calloc((size_t)cols, sizeof *t->empty_line);
    t->path = nmz__strdup(path ? path : "");
    if (!t->v || !t->nclass || !t->v64 || !t->classes || !t->bad_line || !t->bad_text || !t->empty_line || !t->path) {
        nmz_table_free(t);
        return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    }
    *out = t;
    return NMZ_OK;
}

static int class_of(char **names, int n, const char *s) {
    int i;
    for (i = 0; i < n; i++)
        if (!strcmp(names[i], s)) return i;
    return -1;
}

/* 1 when float32 does not hold d exactly (a NaN does not count) */
static int f32_inexact(double d) { return d == d && (double)(float)d != d; }

/* column c keeps double precision from row i on: rows before i were exact in float32, so their doubles are
 * their floats (decision 215) */
static int keep_f64(nmz_table *t, int c, int i) {
    int r;
    if (t->v64[c]) return 0;
    if (!(t->v64[c] = malloc((size_t)t->rows * sizeof(double) + 1))) return -1;
    for (r = 0; r < i; r++) t->v64[c][r] = (double)t->v[(size_t)r * t->cols + c];
    return 0;
}

/* ------------------------------------------------------------------ CSV */

static nmz_status load_csv(nmz_table **out, const char *path, const nmz_table_opts *o) {
    char *buf = NULL;
    nmz__csv_row *rows = NULL;
    int n_rows = 0, cols, i, c, first, start;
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
    if ((s = table_alloc(&t, n_rows - first, cols, path)) != NMZ_OK) goto done;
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
            snprintf(nm, sizeof nm, "c%d", c);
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
            if (t->v[c] == t->v[c] && f32_inexact(d)) {
                if (keep_f64(t, c, 0)) {
                    s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
                    goto done;
                }
                t->v64[c][0] = d;
            }
        }
    for (i = start; i < n_rows; i++) {
        const int ri = i - first;
        float *row = t->v + (size_t)ri * cols;
        for (c = 0; c < cols; c++) {
            double d;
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
        t->classes[c] = calloc(NMZ_TABLE_MAX_CLASSES, sizeof(char *));
        if (!t->classes[c]) {
            s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
            goto done;
        }
        if (t->undecided) t->v[c] = NAN; /* row 0 of a label column: decided when a dataset is made */
        for (i = start; i < n_rows; i++) {
            const char *lab = rows[i].f[c];
            int k = class_of(t->classes[c], t->nclass[c], lab);
            if (k < 0) {
                if (t->nclass[c] == NMZ_TABLE_MAX_CLASSES) {
                    s = nmz__fail(NMZ_ERR_FORMAT, "%s: more than %d classes in column %d", path, NMZ_TABLE_MAX_CLASSES,
                                  c + 1);
                    goto done;
                }
                if (!*lab && !t->empty_line[c]) t->empty_line[c] = rows[i].line;
                if (!(t->classes[c][t->nclass[c]] = nmz__strdup(lab))) {
                    s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
                    goto done;
                }
                k = t->nclass[c]++;
            }
            t->v[(size_t)(i - first) * cols + c] = (float)k;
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

/* ----------------------------------------------------------------- .nmzd */

typedef struct mreader {
    const unsigned char *p, *end;
    int bad;
} mreader;

static uint32_t rd_u32(mreader *r) {
    uint32_t v;
    if (r->end - r->p < 4) {
        r->bad = 1;
        return 0;
    }
    v = (uint32_t)r->p[0] | (uint32_t)r->p[1] << 8 | (uint32_t)r->p[2] << 16 | (uint32_t)r->p[3] << 24;
    r->p += 4;
    return v;
}

static uint64_t rd_u64(mreader *r) {
    uint64_t lo = rd_u32(r), hi = rd_u32(r);
    return lo | hi << 32;
}

/* a string (NUL-terminated copy), or NULL with r->bad set */
static char *rd_str(mreader *r) {
    uint32_t n = rd_u32(r);
    char *s;
    if (r->bad || n > NMZ_TABLE_MAX_STR || (size_t)(r->end - r->p) < n) {
        r->bad = 1;
        return NULL;
    }
    if (memchr(r->p, 0, n)) { /* a name is text */
        r->bad = 1;
        return NULL;
    }
    s = malloc(n + 1u);
    if (!s) {
        r->bad = 2;
        return NULL;
    }
    memcpy(s, r->p, n);
    s[n] = '\0';
    r->p += n;
    return s;
}

static float le_f32(const unsigned char *p) {
    uint32_t u = (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24;
    float f;
    memcpy(&f, &u, sizeof f);
    return f;
}

static double le_f64(const unsigned char *p) {
    uint64_t u = 0;
    double d;
    int k;
    for (k = 7; k >= 0; k--) u = u << 8 | p[k];
    memcpy(&d, &u, sizeof d);
    return d;
}

#define NMZD_DTYPE_F32 1u
#define NMZD_DTYPE_F64 2u
#define NMZD_DTYPE_PER_COLUMN 3u /* version 2: a dtype per column */

#define NMZD_FLAG_UNDECIDED 1u

/* the sections of the server's cache: the CSV's first row and line numbers */
static int read_section(mreader *r, nmz_table *t, const char *tag, uint32_t len) {
    mreader q;
    int c;
    q.p = r->p;
    q.end = r->p + len;
    q.bad = 0;
    if (!strcmp(tag, "row0") && t->undecided && !t->row0) {
        t->row0 = calloc((size_t)t->cols, sizeof *t->row0);
        if (!t->row0) return 2;
        for (c = 0; c < t->cols && !q.bad; c++) t->row0[c] = rd_str(&q);
    } else if (!strcmp(tag, "csv_lines") && !t->line) {
        int i;
        if ((uint64_t)len != (uint64_t)t->rows * 4u) return 1;
        t->line = malloc((size_t)t->rows * sizeof *t->line + 1);
        if (!t->line) return 2;
        for (i = 0; i < t->rows; i++) t->line[i] = (int)(rd_u32(&q) & 0x7fffffffu);
    } else if (!strcmp(tag, "csv_bad")) {
        for (c = 0; c < t->cols && !q.bad; c++) {
            t->bad_line[c] = (int)(rd_u32(&q) & 0x7fffffffu);
            t->empty_line[c] = (int)(rd_u32(&q) & 0x7fffffffu);
            free(t->bad_text[c]);
            t->bad_text[c] = rd_str(&q);
        }
    }
    r->p += len;
    return q.bad;
}

nmz_status nmz_table_load_nmzd_mem(nmz_table **out, const void *data, size_t n) {
    mreader r;
    const unsigned char *d = data;
    uint32_t version, flags, cols, dtype, crc, n_sec, i;
    uint64_t rows, body, row_bytes = 0;
    unsigned char *f64 = NULL; /* version 2: 1 for a float64 column */
    nmz_table *t = NULL;
    nmz_status s;
    int c;
    if (!out || !data) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    *out = NULL;
    if (n < 40 || memcmp(d, k_nmzd_magic, 8)) return nmz__fail(NMZ_ERR_FORMAT, "not a .nmzd dataset (no NMZD magic)");
    crc = (uint32_t)d[n - 4] | (uint32_t)d[n - 3] << 8 | (uint32_t)d[n - 2] << 16 | (uint32_t)d[n - 1] << 24;
    if (nmz__crc32(0, d, n - 4) != crc) return nmz__fail(NMZ_ERR_FORMAT, ".nmzd: the CRC does not match (a damaged file)");
    r.p = d + 8;
    r.end = d + n - 4;
    r.bad = 0;
    version = rd_u32(&r);
    flags = rd_u32(&r);
    rows = rd_u64(&r);
    cols = rd_u32(&r);
    dtype = rd_u32(&r);
    if (version != 1 && version != 2)
        return nmz__fail(NMZ_ERR_FORMAT, ".nmzd version %u (this library reads 1 and 2)", (unsigned)version);
    if (flags & ~NMZD_FLAG_UNDECIDED) return nmz__fail(NMZ_ERR_FORMAT, ".nmzd: unknown flags 0x%x", (unsigned)flags);
    if (version == 1 && dtype != NMZD_DTYPE_F32)
        return nmz__fail(NMZ_ERR_FORMAT, ".nmzd: dtype %u (version 1 has only 1, float32)", (unsigned)dtype);
    if (version == 2 && dtype != NMZD_DTYPE_PER_COLUMN)
        return nmz__fail(NMZ_ERR_FORMAT, ".nmzd: dtype %u (version 2 has 3, one per column)", (unsigned)dtype);
    if (cols < 1 || cols > NMZ_TABLE_MAX_COLS || rows < 1 || rows > (uint64_t)INT_MAX)
        return nmz__fail(NMZ_ERR_FORMAT, ".nmzd: %llu rows of %u columns is out of range", (unsigned long long)rows,
                         (unsigned)cols);
    if (rows * (uint64_t)cols > ((uint64_t)SIZE_MAX / 8u) || rows * (uint64_t)cols * 4u > (uint64_t)n)
        return nmz__fail(NMZ_ERR_FORMAT, ".nmzd: %llu x %u values do not fit in %lu bytes", (unsigned long long)rows,
                         (unsigned)cols, (unsigned long)n);
    if ((s = table_alloc(&t, (int)rows, (int)cols, "")) != NMZ_OK) return s;
    t->undecided = (flags & NMZD_FLAG_UNDECIDED) != 0;
    t->names = calloc(cols, sizeof *t->names);
    f64 = calloc(cols, 1);
    if (!t->names || !f64) {
        s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        goto fail;
    }
    for (c = 0; c < (int)cols && !r.bad; c++) {
        uint32_t nc, k;
        t->names[c] = rd_str(&r);
        if (version == 2) {
            uint32_t dt = rd_u32(&r);
            if (dt != NMZD_DTYPE_F32 && dt != NMZD_DTYPE_F64) r.bad = 1;
            f64[c] = dt == NMZD_DTYPE_F64;
        }
        nc = rd_u32(&r);
        if (r.bad) break;
        if (nc > NMZ_TABLE_MAX_CLASSES || (nc && f64[c])) { /* labels are class ids: float32 */
            r.bad = 1;
            break;
        }
        row_bytes += f64[c] ? 8u : 4u;
        if (nc) {
            t->classes[c] = calloc(NMZ_TABLE_MAX_CLASSES, sizeof(char *));
            if (!t->classes[c]) {
                r.bad = 2;
                break;
            }
            for (k = 0; k < nc && !r.bad; k++) {
                t->classes[c][k] = rd_str(&r);
                if (t->classes[c][k]) t->nclass[c] = (int)k + 1;
            }
        }
    }
    n_sec = rd_u32(&r);
    if (n_sec > NMZ_TABLE_MAX_SECTIONS) r.bad = 1;
    for (i = 0; i < n_sec && !r.bad; i++) {
        char *tag = rd_str(&r);
        uint32_t len = rd_u32(&r);
        if (!tag || r.bad || (size_t)(r.end - r.p) < len) {
            free(tag);
            r.bad = r.bad ? r.bad : 1;
            break;
        }
        r.bad = read_section(&r, t, tag, len);
        free(tag);
    }
    if (r.bad) {
        s = r.bad == 2 ? nmz__fail(NMZ_ERR_NOMEM, "out of memory")
                       : nmz__fail(NMZ_ERR_FORMAT, ".nmzd: the header is damaged or truncated");
        goto fail;
    }
    if (t->undecided && !t->row0) {
        s = nmz__fail(NMZ_ERR_FORMAT, ".nmzd: an undecided first row without its texts");
        goto fail;
    }
    if (t->undecided) { /* the names are the first row's, if it is a header: decided later */
        free_strs(t->names, t->cols);
        t->names = NULL;
    }
    if (row_bytes && rows > (uint64_t)n / row_bytes) {
        s = nmz__fail(NMZ_ERR_FORMAT, ".nmzd: %llu rows of %llu bytes do not fit in %lu bytes", (unsigned long long)rows,
                      (unsigned long long)row_bytes, (unsigned long)n);
        goto fail;
    }
    body = rows * row_bytes;
    if ((uint64_t)(r.end - r.p) != body) {
        s = nmz__fail(NMZ_ERR_FORMAT, ".nmzd: %lu bytes of values, %llu expected", (unsigned long)(r.end - r.p),
                      (unsigned long long)body);
        goto fail;
    }
    for (c = 0; c < (int)cols; c++)
        if (f64[c] && !(t->v64[c] = malloc((size_t)rows * sizeof(double) + 1))) {
            s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
            goto fail;
        }
    if (version == 1) {
        size_t k, nv = (size_t)rows * cols;
        for (k = 0; k < nv; k++) t->v[k] = le_f32(r.p + 4 * k);
    } else { /* each column in its width; a float64 column keeps its double, and its float32 is (float) of it */
        const unsigned char *p = r.p;
        size_t i2;
        for (i2 = 0; i2 < (size_t)rows; i2++)
            for (c = 0; c < (int)cols; c++) {
                if (f64[c]) {
                    double dv = le_f64(p);
                    if (dv != dv ? 0 : !(fabs(dv) <= 3.0e38)) { /* as a CSV's numbers: finite, within float32 */
                        s = nmz__fail(NMZ_ERR_FORMAT, ".nmzd: row %lu of column %d is %g, outside float32's range",
                                      (unsigned long)i2 + 1, c + 1, dv);
                        goto fail;
                    }
                    t->v64[c][i2] = dv;
                    t->v[i2 * cols + (size_t)c] = (float)dv;
                    p += 8;
                } else {
                    t->v[i2 * cols + (size_t)c] = le_f32(p);
                    p += 4;
                }
            }
    }
    for (c = 0; c < (int)cols; c++) { /* a label column holds class ids */
        int i2;
        if (!t->nclass[c]) continue;
        for (i2 = t->undecided ? 1 : 0; i2 < t->rows; i2++) {
            float id = t->v[(size_t)i2 * cols + c];
            if (!(id >= 0.0f && id < (float)t->nclass[c]) || id != floorf(id)) {
                s = nmz__fail(NMZ_ERR_FORMAT, ".nmzd: row %d of column '%s' is no class id (%g)", i2 + 1,
                              t->names ? t->names[c] : t->row0[c], (double)id);
                goto fail;
            }
        }
    }
    free(f64);
    *out = t;
    return NMZ_OK;
fail:
    free(f64);
    nmz_table_free(t);
    return s;
}

nmz_status nmz_table_load(nmz_table **out, const char *path, const nmz_table_opts *opts) {
    nmz_table_opts o = opts ? *opts : nmz_table_defaults();
    unsigned char head[8];
    FILE *f;
    size_t got;
    nmz_status s;
    if (!out || !path) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    *out = NULL;
    f = nmz__fopen(path, "rb");
    if (!f) return nmz__fail(NMZ_ERR_IO, "cannot open '%s': %s", path, strerror(errno));
    got = fread(head, 1, sizeof head, f);
    if (got == sizeof head && !memcmp(head, k_nmzd_magic, 8)) { /* binary: read it whole */
        unsigned char *buf = NULL;
        size_t len = 0, cap = 0, n;
        rewind(f);
        for (;;) {
            if (cap - len < 65536) {
                size_t nc = cap ? cap * 2 : 1u << 20;
                unsigned char *p = realloc(buf, nc);
                if (!p) {
                    free(buf);
                    fclose(f);
                    return nmz__fail(NMZ_ERR_NOMEM, "out of memory reading '%s'", path);
                }
                buf = p;
                cap = nc;
            }
            n = fread(buf + len, 1, cap - len, f);
            len += n;
            if (n == 0) break;
        }
        if (ferror(f)) {
            free(buf);
            fclose(f);
            return nmz__fail(NMZ_ERR_IO, "error reading '%s'", path);
        }
        fclose(f);
        s = nmz_table_load_nmzd_mem(out, buf, len);
        free(buf);
        if (s != NMZ_OK) { /* the message names the file (copied: nmz__fail writes the same buffer) */
            char why[512];
            snprintf(why, sizeof why, "%s", nmz_last_error());
            return nmz__fail(s, "%s: %s", path, why);
        }
        free((*out)->path);
        (*out)->path = nmz__strdup(path);
        if (!(*out)->path) {
            nmz_table_free(*out);
            *out = NULL;
            return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        }
        return NMZ_OK;
    }
    fclose(f);
    return load_csv(out, path, &o);
}

/* ------------------------------------------------------------- writing */

typedef struct fwriter {
    FILE *f;
    uint32_t crc;
    unsigned char buf[65536];
    size_t n;
    int err;
} fwriter;

static void w_flush(fwriter *w) {
    if (w->n && !w->err) {
        w->crc = nmz__crc32(w->crc, w->buf, w->n);
        if (fwrite(w->buf, 1, w->n, w->f) != w->n) w->err = 1;
    }
    w->n = 0;
}

static void w_bytes(fwriter *w, const void *p, size_t n) {
    const unsigned char *b = p;
    while (n) {
        size_t k = sizeof w->buf - w->n < n ? sizeof w->buf - w->n : n;
        memcpy(w->buf + w->n, b, k);
        w->n += k;
        b += k;
        n -= k;
        if (w->n == sizeof w->buf) w_flush(w);
    }
}

static void w_u32(fwriter *w, uint32_t v) {
    unsigned char b[4];
    b[0] = (unsigned char)v;
    b[1] = (unsigned char)(v >> 8);
    b[2] = (unsigned char)(v >> 16);
    b[3] = (unsigned char)(v >> 24);
    w_bytes(w, b, 4);
}

static void w_str(fwriter *w, const char *s) {
    size_t n = strlen(s);
    if (n > NMZ_TABLE_MAX_STR) n = NMZ_TABLE_MAX_STR;
    w_u32(w, (uint32_t)n);
    w_bytes(w, s, n);
}

static void w_f64(fwriter *w, double d) {
    uint64_t u;
    unsigned char b[8];
    int k;
    memcpy(&u, &d, sizeof u);
    for (k = 0; k < 8; k++) b[k] = (unsigned char)(u >> (8 * k));
    w_bytes(w, b, 8);
}

static void w_f32(fwriter *w, float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof u);
    w_u32(w, u);
}

/* Header decisions shared by the writers and the selections. */

/* 1 = row 0's field of column c is a number (the loader's test, on its text) */
static int row0_number(const nmz_table *t, int c) {
    float tmp;
    return nmz__csv_number(t->row0[c], &tmp);
}

/* the class order with row 0 as data: first appearance, row 0 first.
 * map[old id] = new id; *first0 = row 0's new id (or -1 if it is new and
 * must be added: then it is id 0 and every old id moves up by one). */
static nmz_status remap_with_row0(const nmz_table *t, int c, int *map, char ***names, int *n_out) {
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

int nmz_table_col_f64(const nmz_table *t, int col) {
    return t && t->v64 && col >= 0 && col < t->cols && t->v64[col] != NULL;
}

nmz_status nmz_table_save_nmzd(const nmz_table *t, int header, const char *path) {
    return nmz_table_save_nmzd_f64(t, header, NULL, path);
}

nmz_status nmz_table_save_nmzd_f64(const nmz_table *t, int header, const char *f64_columns, const char *path) {
    fwriter *w;
    char *tmp;
    size_t n, i;
    int c, keep, r0, data0 = 0, *maps = NULL, any64 = 0;
    nmz_status s = NMZ_OK;
    char ***cnames = NULL;
    int *cn = NULL;
    unsigned char *f64 = NULL; /* the columns written as float64 (decision 215) */
    if (!t || !path || !*path) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    if (t->cols < 1 || t->cols > NMZ_TABLE_MAX_COLS) return nmz__fail(NMZ_ERR_ARG, "a table of %d columns", t->cols);
    if (t->broken_line)
        return nmz__fail(NMZ_ERR_FORMAT, "%s:%d: expected %d columns, found %d", t->path, t->broken_line, t->cols, t->broken_n);
    if (!(f64 = calloc((size_t)t->cols, 1))) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    if (f64_columns && !strcmp(f64_columns, "auto")) { /* what the table holds in double precision */
        for (c = 0; c < t->cols; c++) any64 |= f64[c] = (unsigned char)nmz_table_col_f64(t, c);
    } else if (f64_columns && *f64_columns) {
        int *cols = malloc((size_t)t->cols * sizeof *cols), nc = 0, k;
        if (!cols) {
            free(f64);
            return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        }
        s = nmz_table_columns(t, header == -2 ? -1 : header, f64_columns, cols, t->cols, &nc);
        for (k = 0; k < nc && s == NMZ_OK; k++) {
            if (t->nclass[cols[k]]) {
                s = nmz__fail(NMZ_ERR_ARG, "column %s holds class labels: it stays class ids, not float64",
                              nmz_table_col_name(t, cols[k]) ? nmz_table_col_name(t, cols[k]) : "?");
                break;
            }
            f64[cols[k]] = 1;
            any64 = 1;
        }
        free(cols);
        if (s != NMZ_OK) {
            free(f64);
            return s;
        }
    }
    keep = t->undecided && header == -2; /* the cache's form: the first row stays undecided */
    if (t->undecided && !keep) {
        if (header == -1) { /* the auto rule over every column */
            int all = 1, any = 0;
            for (c = 0; c < t->cols; c++) {
                int num = row0_number(t, c);
                all &= !num;
                any |= !num && !t->nclass[c];
            }
            header = all || any;
        }
        data0 = !header;
        if (data0)
            for (c = 0; c < t->cols; c++)
                if (!t->nclass[c] && !row0_number(t, c)) {
                    s = nmz__fail(NMZ_ERR_FORMAT, "%s:%d: column %d: '%s' is not a number", t->path,
                                  t->line ? t->line[0] : 1, c + 1, t->row0[c]);
                    goto out;
                }
    }
    r0 = t->undecided && !keep && !data0 ? 1 : 0; /* a header row: not written */
    if (data0) { /* label columns: the classes with row 0 among them */
        const size_t ncol = (unsigned)t->cols; /* 1 .. NMZ_TABLE_MAX_COLS, checked above */
        maps = calloc(ncol * (NMZ_TABLE_MAX_CLASSES + 1u), sizeof *maps);
        cnames = calloc(ncol, sizeof *cnames);
        cn = calloc(ncol, sizeof *cn);
        if (!maps || !cnames || !cn) {
            s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
            goto out;
        }
        for (c = 0; c < t->cols && s == NMZ_OK; c++)
            if (t->nclass[c]) s = remap_with_row0(t, c, maps + (size_t)c * (NMZ_TABLE_MAX_CLASSES + 1u), &cnames[c], &cn[c]);
        if (s != NMZ_OK) goto out;
    }
    n = strlen(path);
    tmp = malloc(n + 5);
    w = calloc(1, sizeof *w);
    if (!tmp || !w) {
        free(tmp);
        free(w);
        s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        goto out;
    }
    memcpy(tmp, path, n);
    memcpy(tmp + n, ".tmp", 5);
    w->f = nmz__fopen(tmp, "wb");
    if (!w->f) {
        s = nmz__fail(NMZ_ERR_IO, "cannot write '%s': %s", tmp, strerror(errno));
        free(tmp);
        free(w);
        goto out;
    }
    w_bytes(w, k_nmzd_magic, 8);
    w_u32(w, any64 ? 2u : 1u); /* version 2 only with float64 columns: older readers keep reading the rest */
    w_u32(w, keep ? NMZD_FLAG_UNDECIDED : 0u);
    {
        uint64_t rows = (uint64_t)(t->rows - r0);
        w_u32(w, (uint32_t)rows);
        w_u32(w, (uint32_t)(rows >> 32));
    }
    w_u32(w, (uint32_t)t->cols);
    w_u32(w, any64 ? NMZD_DTYPE_PER_COLUMN : NMZD_DTYPE_F32);
    for (c = 0; c < t->cols; c++) {
        char nm[24];
        int k;
        const char *name = t->names ? t->names[c] : NULL;
        if (!name && !keep && !data0) name = t->row0[c]; /* the header's names */
        if (!name) {
            snprintf(nm, sizeof nm, "c%d", c);
            name = nm;
        }
        w_str(w, name);
        if (any64) w_u32(w, f64[c] ? NMZD_DTYPE_F64 : NMZD_DTYPE_F32);
        if (cnames && cnames[c]) {
            w_u32(w, (uint32_t)cn[c]);
            for (k = 0; k < cn[c]; k++) w_str(w, cnames[c][k]);
        } else {
            w_u32(w, (uint32_t)t->nclass[c]);
            for (k = 0; k < t->nclass[c]; k++) w_str(w, t->classes[c][k]);
        }
    }
    if (keep) { /* the cache keeps what deciding the header later needs */
        int k;
        w_u32(w, 3);
        w_str(w, "row0");
        {
            uint32_t len = 0;
            for (c = 0; c < t->cols; c++) len += 4u + (uint32_t)(strlen(t->row0[c]) > NMZ_TABLE_MAX_STR ? NMZ_TABLE_MAX_STR : strlen(t->row0[c]));
            w_u32(w, len);
            for (c = 0; c < t->cols; c++) w_str(w, t->row0[c]);
        }
        w_str(w, "csv_lines");
        w_u32(w, (uint32_t)t->rows * 4u);
        for (k = 0; k < t->rows; k++) w_u32(w, t->line ? (uint32_t)t->line[k] : (uint32_t)k + 1u);
        w_str(w, "csv_bad");
        {
            uint32_t len = 0;
            for (c = 0; c < t->cols; c++)
                len += 12u + (uint32_t)(t->bad_text[c] ? (strlen(t->bad_text[c]) > NMZ_TABLE_MAX_STR ? NMZ_TABLE_MAX_STR : strlen(t->bad_text[c])) : 0);
            w_u32(w, len);
            for (c = 0; c < t->cols; c++) {
                w_u32(w, (uint32_t)t->bad_line[c]);
                w_u32(w, (uint32_t)t->empty_line[c]);
                w_str(w, t->bad_text[c] ? t->bad_text[c] : "");
            }
        }
    } else {
        w_u32(w, 0);
    }
    for (i = (size_t)r0; i < (size_t)t->rows; i++) {
        const float *row = t->v + i * (size_t)t->cols;
        for (c = 0; c < t->cols; c++) {
            float v = row[c];
            if (data0 && t->nclass[c]) { /* the new class ids */
                const int *map = maps + (size_t)c * (NMZ_TABLE_MAX_CLASSES + 1u);
                if (i == 0) {
                    int at = class_of(cnames[c], cn[c], t->row0[c]);
                    v = (float)at;
                } else {
                    v = (float)map[(int)v];
                }
            }
            if (f64[c]) w_f64(w, t->v64[c] ? t->v64[c][i] : (double)v);
            else w_f32(w, v);
        }
    }
    w_flush(w);
    {
        uint32_t crc = w->crc;
        unsigned char b[4];
        b[0] = (unsigned char)crc;
        b[1] = (unsigned char)(crc >> 8);
        b[2] = (unsigned char)(crc >> 16);
        b[3] = (unsigned char)(crc >> 24);
        if (!w->err && fwrite(b, 1, 4, w->f) != 4) w->err = 1;
    }
    if (fclose(w->f) != 0) w->err = 1;
    if (w->err) s = nmz__fail(NMZ_ERR_IO, "write failed: %s", strerror(errno));
    if (s == NMZ_OK && nmz__rename(tmp, path) != 0) {
        nmz__remove(path); /* rename() does not overwrite on Windows */
        if (nmz__rename(tmp, path) != 0) s = nmz__fail(NMZ_ERR_IO, "cannot replace '%s': %s", path, strerror(errno));
    }
    if (s != NMZ_OK) nmz__remove(tmp);
    free(tmp);
    free(w);
out:
    free(f64);
    if (cnames)
        for (c = 0; c < t->cols; c++) free(cnames[c]);
    free(cnames);
    free(cn);
    free(maps);
    return s;
}

/* ------------------------------------------------------- selecting */

/* the header decision and the names for one selection */
typedef struct view {
    const nmz_table *t;
    int header; /* row 0 is a header (undecided tables) */
    int r0;     /* the first data row */
    const char *name;
} view;

static const char *col_name(const view *v, int c, char *buf, size_t n) {
    if (v->t->names) return v->t->names[c];
    if (v->header) return v->t->row0[c];
    snprintf(buf, n, "c%d", c);
    return buf;
}

static int line_of(const view *v, int r) { return v->t->line ? v->t->line[r] : r + 1; }

static int is_int(const char *s, size_t n, long *out) {
    char tmp[32], *end;
    long x;
    if (n == 0 || n >= sizeof tmp) return 0;
    memcpy(tmp, s, n);
    tmp[n] = '\0';
    if (tmp[0] < '0' || tmp[0] > '9') return 0;
    errno = 0;
    x = strtol(tmp, &end, 10);
    if (*end || errno || x < 0 || x > INT_MAX) return 0;
    *out = x;
    return 1;
}

static int find_name(const view *v, const char *s, size_t n) {
    int c;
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

static nmz_status parse_spec(const view *v, const char *spec, int *cols, int max, int *n_out) {
    const char *p = spec;
    int n = 0;
    if (!spec || !*spec) return nmz__fail(NMZ_ERR_ARG, "an empty column list");
    while (*p) {
        const char *e = strchr(p, ','), *dots, *dash;
        size_t len = e ? (size_t)(e - p) : strlen(p);
        int a = -1, b = -1, c;
        long x, y;
        while (len && *p == ' ') p++, len--;
        while (len && p[len - 1] == ' ') len--;
        if (!len) return nmz__fail(NMZ_ERR_ARG, "an empty item in the column list '%s'", spec);
        dots = NULL;
        for (c = 0; c + 1 < (int)len; c++)
            if (p[c] == '.' && p[c + 1] == '.') {
                dots = p + c;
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
            a = b = (int)x;
        } else if (dash && is_int(p, (size_t)(dash - p), &x) && is_int(dash + 1, len - (size_t)(dash - p) - 1, &y)) {
            a = (int)x;
            b = (int)y;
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
            return nmz__fail(NMZ_ERR_ARG, "column %.*s is out of range (the file has %d columns: 0..%d)", (int)len, p,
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
static int auto_header(const nmz_table *t, const int *cols, int n) {
    int c, all = 1, any = 0;
    for (c = 0; c < t->cols; c++) all &= !row0_number(t, c);
    for (c = 0; c < n; c++) any |= !t->nclass[cols[c]] && !row0_number(t, cols[c]);
    return all || any;
}

nmz_status nmz_table_columns(const nmz_table *t, int header, const char *spec, int *cols, int max, int *n) {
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

static nmz_status labels_get(const view *v, int c, labels *l) {
    memset(l, 0, sizeof *l);
    l->row0_id = -1;
    if (v->t->undecided && !v->header) { /* row 0 is data */
        l->map = calloc(NMZ_TABLE_MAX_CLASSES + 1u, sizeof *l->map);
        if (!l->map) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        if (remap_with_row0(v->t, c, l->map, &l->names, &l->n) != NMZ_OK) {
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

static int label_id(const view *v, const labels *l, int c, int r) {
    if (r == 0 && v->t->undecided) return l->row0_id;
    return l->map ? l->map[(int)v->t->v[(size_t)r * v->t->cols + c]] : (int)v->t->v[(size_t)r * v->t->cols + c];
}

/* the value at row r of a numeric column */
static float num_at(const view *v, int c, int r) { return v->t->v[(size_t)r * v->t->cols + c]; }
/* the value in double precision: a float64 column's own, else the float32 one (decision 215) */
static double num64_at(const view *v, int c, int r) {
    return v->t->v64[c] ? v->t->v64[c][r] : (double)v->t->v[(size_t)r * v->t->cols + c];
}

/* the earliest field of these columns that is no number: its line and text */
static int first_bad(const view *v, const int *cols, int n, int *line, const char **text, int *col) {
    int k, best = 0;
    for (k = 0; k < n; k++) {
        int c = cols[k], ln = 0;
        const char *tx = NULL;
        if (v->t->undecided && !v->header && !row0_number(v->t, c)) {
            ln = line_of(v, 0);
            tx = v->t->row0[c];
        } else if (v->t->nclass[c] && !v->t->bad_line[c]) { /* a .nmzd label column: no line to name */
            ln = INT_MAX;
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
static nmz_status bad_field(const view *v, const char *what, int line, int col, const char *text) {
    char buf[24];
    if (line == INT_MAX)
        return nmz__fail(NMZ_ERR_FORMAT, "%s: %s %d ('%s') holds class labels ('%s', ...), not numbers", v->name, what,
                         col + 1, col_name(v, col, buf, sizeof buf), text);
    return nmz__fail(NMZ_ERR_FORMAT, "%s:%d: %s %d: '%s' is not a number", v->name, line, what, col + 1, text);
}

/* the dataset's input names: the chosen columns' */
static nmz_status set_input_names(const view *v, const int *ic, int ni, nmz_dataset *ds) {
    int k;
    char buf[24];
    ds->input_names = calloc((size_t)ni, sizeof *ds->input_names);
    if (!ds->input_names) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    ds->n_input_names = ni;
    for (k = 0; k < ni; k++)
        if (!(ds->input_names[k] = nmz__strdup(col_name(v, ic[k], buf, sizeof buf)))) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    return NMZ_OK;
}

/* fill a dataset's targets from the chosen columns (one-hot for one label column) */
static nmz_status make_targets(const view *v, const int *tc, int nt, int one_hot, nmz_dataset *ds, const int *rows,
                               int n_rows) {
    int k, r;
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
            return nmz__fail(NMZ_ERR_FORMAT, "%s:%d: empty class label", v->name, line_of(v, 0));
        }
        if (v->t->empty_line[tc[0]]) {
            int ln = v->t->empty_line[tc[0]];
            labels_free(&l);
            return nmz__fail(NMZ_ERR_FORMAT, "%s:%d: empty class label", v->name, ln);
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
        for (r = 0; r < n_rows; r++) ds->y[(size_t)r * l.n + (size_t)label_id(v, &l, tc[0], rows[r])] = 1.0f;
        labels_free(&l);
        return NMZ_OK;
    }
    ds->n_outputs = nt;
    ds->y = malloc((size_t)ds->n_samples * (size_t)nt * sizeof(float) + 1);
    if (!ds->y) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    for (r = 0; r < n_rows; r++)
        for (k = 0; k < nt; k++) ds->y[(size_t)r * nt + k] = num_at(v, tc[k], rows[r]);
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
            int c, n_in = sel->n_inputs > 0 ? sel->n_inputs : t->cols - (sel->n_targets > 0 ? sel->n_targets : 1);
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
static nmz_status spec_columns(view *v, const nmz_select *sel, int **ic, int *ni, int **tc, int *nt) {
    int *in = NULL, *tg = NULL, n_in = 0, n_tg = 0, c, k;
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
            s = nmz__fail(NMZ_ERR_ARG, "column %d is chosen twice as an input", in[k]);
            goto fail;
        }
        used[in[k]] = 1;
    }
    for (k = 0; k < n_tg; k++) {
        if (used[tg[k]] == 2) {
            s = nmz__fail(NMZ_ERR_ARG, "column %d is chosen twice as a target", tg[k]);
            goto fail;
        }
        if (used[tg[k]] == 1) {
            s = nmz__fail(NMZ_ERR_ARG, "column %d is both an input and a target", tg[k]);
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
        s = nmz__fail(NMZ_ERR_ARG, "%s: %d input and %d target column(s): at least one of each is needed", v->name, n_in,
                      n_tg);
        goto fail;
    }
    if (v->t->undecided && sel->header == -1 && !spec_has_names(sel->inputs) && !spec_has_names(sel->targets)) {
        int *all = malloc((size_t)(n_in + n_tg) * sizeof *all);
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
    int *ic = NULL, *tc = NULL, ni = 0, nt = 0, *rows = NULL, n, r, k, one_hot = 0, line, col;
    const char *text;
    nmz_dataset *ds = NULL;
    nmz_status s;
    if (!t || !out) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    *out = NULL;
    view_make(t, &sel, &v);
    if (!sel.inputs && !sel.targets) { /* the legacy split, with its messages */
        int n_targets = sel.n_targets, n_in;
        if (sel.inputs_only && sel.n_inputs == t->cols) { /* inputs only: prediction */
            n_targets = 0;
        } else if (sel.n_inputs > 0) {
            if (sel.n_inputs >= t->cols)
                return nmz__fail(NMZ_ERR_FORMAT, "%s:%d: %d column(s), but %d input column(s) plus at least one target are "
                                                 "needed", v.name, line_of(&v, 0), t->cols, sel.n_inputs);
            n_targets = t->cols - sel.n_inputs;
        }
        if (n_targets != 0 && (n_targets < 1 || n_targets >= t->cols))
            return nmz__fail(NMZ_ERR_FORMAT, "%s:%d: %d column(s) cannot hold %d target column(s) plus at least one input",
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
        s = nmz__fail(NMZ_ERR_FORMAT, "%s:%d: expected %d columns, found %d", v.name, t->broken_line, t->cols, t->broken_n);
        goto done;
    }
    if (first_bad(&v, ic, ni, &line, &text, &col)) { /* inputs are numbers */
        s = bad_field(&v, "column", line, col, text);
        goto done;
    }
    if (nt == 0) {
        /* inputs only */
    } else if (nt == 1 && (t->nclass[tc[0]] || (t->undecided && !v.header && !row0_number(t, tc[0])))) {
        if (!t->nclass[tc[0]]) { /* a first-row label in a column of numbers: not a class list */
            s = nmz__fail(NMZ_ERR_FORMAT, "%s:%d: target column %d: '%s' is not a number", v.name, line_of(&v, 0),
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
    ds->x = malloc((size_t)n * (size_t)ni * sizeof(float) + 1);
    if (!ds->x) {
        s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        goto done;
    }
    for (r = 0; r < n; r++)
        for (k = 0; k < ni; k++) ds->x[(size_t)r * ni + k] = num_at(&v, ic[k], rows[r]);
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
static float series_key(const view *v, int c, int r) {
    if (r == 0 && v->t->undecided && v->t->nclass[c]) return (float)class_of(v->t->classes[c], v->t->nclass[c], v->t->row0[c]);
    return num_at(v, c, r);
}

nmz_status nmz_table_windows(const nmz_table *t, const nmz_select *selp, const nmz_window_opts *wp, nmz_dataset **out) {
    nmz_select sel = selp ? *selp : nmz_select_defaults();
    nmz_window_opts w = wp ? *wp : nmz_window_defaults();
    view v;
    int *ic = NULL, *tc = NULL, *sc = NULL, ni = 0, nt = 0, ns = 0, ref = -1, series = -1, one_hot = 0, line, col;
    int *starts = NULL, n_win = 0, cap = 0, r, k, j, *so = NULL, nso = 0, mark = -1, tmode[NMZ_MAX_TARGET_MODES];
    double add = 0.0; /* + range_lo after a minmax with a range */
    const char *text;
    char text_buf[64];
    nmz_dataset *ds = NULL;
    nmz_status s;
    if (!t || !out) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    *out = NULL;
    if (w.window < 1 || w.window > 1000000) return nmz__fail(NMZ_ERR_ARG, "the window must be 1..1000000 rows");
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
        s = nmz__fail(NMZ_ERR_FORMAT, "%s:%d: expected %d columns, found %d", v.name, t->broken_line, t->cols, t->broken_n);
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
                int one;
                if ((s = parse_spec(&v, w.scale_ref, &ref, 1, &one)) != NMZ_OK) goto done;
            } else {
                ref = sc[ns - 1];
            }
        }
    }
    if (w.series) {
        int one;
        if ((s = parse_spec(&v, w.series, &series, 1, &one)) != NMZ_OK) goto done;
    }
    if (w.rows) {
        int one;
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
    for (k = 0; k < NMZ_MAX_TARGET_MODES; k++) tmode[k] = w.scale != NMZ_WSCALE_NONE ? w.scale_targets : 0;
    if (w.target_modes) { /* one per target, or one for all */
        const char *p = w.target_modes;
        int n = 0, all;
        while (*p) {
            const char *c = strchr(p, ',');
            size_t len = c ? (size_t)(c - p) : strlen(p);
            int m = len == 4 && !strncmp(p, "none", 4) ? 0 : len == 4 && !strncmp(p, "same", 4) ? 1
                  : len == 4 && !strncmp(p, "diff", 4) ? 2 : -1;
            if (m < 0) {
                s = nmz__fail(NMZ_ERR_ARG, "target scaling '%.*s': each is none, same or diff", (int)len, p);
                goto done;
            }
            if (n == NMZ_MAX_TARGET_MODES) {
                s = nmz__fail(NMZ_ERR_ARG, "at most %d target scaling modes", NMZ_MAX_TARGET_MODES);
                goto done;
            }
            tmode[n++] = m;
            p = c ? c + 1 : p + len;
        }
        all = n == 1;
        if (!all && n != nt) {
            s = nmz__fail(NMZ_ERR_ARG, "%d target scaling modes for %d target columns (give one, or one per target)", n, nt);
            goto done;
        }
        if (nt > NMZ_MAX_TARGET_MODES && !all) {
            s = nmz__fail(NMZ_ERR_ARG, "a mode per target takes at most %d targets", NMZ_MAX_TARGET_MODES);
            goto done;
        }
        for (k = 1; all && k < NMZ_MAX_TARGET_MODES; k++) tmode[k] = tmode[0];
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
    /* the windows: within each run of the series column's value */
    for (r = v.r0; r < t->rows;) {
        int end = r + 1, p;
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
        for (p = r; p + w.window - 1 + w.horizon < end; p += w.stride) {
            if (mark >= 0) { /* only the rows the column marks end a window */
                double m = num_at(&v, mark, p + w.window - 1);
                if (m == 0.0 || isnan(m)) continue;
            }
            if (n_win == cap) {
                int *q = realloc(starts, (size_t)(cap = cap ? cap * 2 : 1024) * sizeof *q);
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
        s = nmz__fail(NMZ_ERR_FORMAT, "%s: no window of %d row(s)%s fits (%d data rows%s)", v.name, w.window,
                      w.horizon ? " plus the horizon" : "", t->rows - v.r0, series >= 0 ? ", within each series" : "");
        goto done;
    }
    {
        double bytes = (double)n_win * ((double)w.window * ni + (one_hot ? t->nclass[tc[0]] : nt)) * 4.0;
        if (w.max_bytes && bytes > (double)w.max_bytes) {
            s = nmz__fail(NMZ_ERR_ARG, "%d windows of %d x %d values take %.0f MiB, more than the limit of %.0f MiB",
                          n_win, w.window, ni, bytes / 1048576.0, (double)w.max_bytes / 1048576.0);
            goto done;
        }
        if (bytes > (double)SIZE_MAX / 2) {
            s = nmz__fail(NMZ_ERR_ARG, "%d windows of %d x %d values are too many", n_win, w.window, ni);
            goto done;
        }
    }
    if ((double)w.window * ni > (double)INT_MAX) {
        s = nmz__fail(NMZ_ERR_ARG, "a window of %d x %d values is too large", w.window, ni);
        goto done;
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
    ds->x = malloc((size_t)n_win * (size_t)ds->n_inputs * sizeof(float) + 1);
    if (!ds->x) {
        s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        goto done;
    }
    {
        int *trow = malloc((size_t)n_win * sizeof *trow);
        char *is_sc = calloc((size_t)t->cols, 1);
        if (!trow || !is_sc) {
            free(trow);
            free(is_sc);
            s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
            goto done;
        }
        for (k = 0; k < ns; k++) is_sc[sc[k]] = 1;
        for (k = 0; k < nso; k++) is_sc[so[k]] = 2;
        for (k = 0; k < n_win; k++) trow[k] = starts[k] + w.window - 1 + w.horizon;
        if ((s = make_targets(&v, tc, nt, one_hot, ds, trow, n_win)) != NMZ_OK) {
            free(trow);
            free(is_sc);
            goto done;
        }
        free(trow);
        for (k = 0; k < n_win && s == NMZ_OK; k++) {
            int p = starts[k];
            float *xs = ds->x + (size_t)k * ds->n_inputs;
            double off = 0.0, mul = 1.0; /* x' = (x - off) * mul */
            if (w.scale == NMZ_WSCALE_MINMAX || w.scale == NMZ_WSCALE_ZSCORE) {
                double lo = HUGE_VAL, hi = -HUGE_VAL, sum = 0.0, sq = 0.0;
                long cnt = 0;
                for (r = p; r < p + w.window; r++)
                    for (j = 0; j < ns; j++) {
                        double x = num64_at(&v, sc[j], r);
                        if (x < lo) lo = x;
                        if (x > hi) hi = x;
                        sum += x;
                        cnt++;
                    }
                if (w.scale == NMZ_WSCALE_MINMAX && w.has_range) { /* [min, max] -> [range_lo, range_hi] */
                    off = lo;
                    mul = hi > lo ? (w.range_hi - w.range_lo) / (hi - lo) : 0.0;
                    add = w.range_lo;
                } else if (w.scale == NMZ_WSCALE_MINMAX) {
                    off = lo;
                    mul = hi > lo ? 1.0 / (hi - lo) : 0.0;
                } else {
                    double mean = sum / (double)cnt, sd;
                    for (r = p; r < p + w.window; r++)
                        for (j = 0; j < ns; j++) {
                            double d = num64_at(&v, sc[j], r) - mean;
                            sq += d * d;
                        }
                    sd = sqrt(sq / (double)cnt);
                    off = mean;
                    mul = sd > 0.0 ? 1.0 / sd : 0.0;
                }
            } else if (w.scale == NMZ_WSCALE_LAST) {
                double rv = num64_at(&v, ref, p + w.window - 1);
                if (rv == 0.0 || !isfinite(rv)) {
                    s = nmz__fail(NMZ_ERR_NUMERIC, "%s:%d: the reference value of the window ending here is %g", v.name,
                                  line_of(&v, p + w.window - 1), rv);
                    break;
                }
                /* x / ref - 1 = (x - ref) * (1 / ref) */
                off = rv;
                mul = 1.0 / rv;
            }
            for (r = 0; r < w.window; r++)
                for (j = 0; j < ni; j++) {
                    double x = num64_at(&v, ic[j], p + r);
                    if (w.scale != NMZ_WSCALE_NONE && is_sc[ic[j]] == 1) x = add ? (x - off) * mul + add : (x - off) * mul;
                    else if (is_sc[ic[j]] == 2) x = x * mul; /* scale only */
                    xs[(size_t)r * ni + j] = (float)x;
                }
            if (w.scale != NMZ_WSCALE_NONE && !one_hot) { /* from the targets' values in double precision too */
                float *ys = ds->y + (size_t)k * nt;
                const int tr = p + w.window - 1 + w.horizon;
                for (j = 0; j < nt; j++) {
                    int m = tmode[j < NMZ_MAX_TARGET_MODES ? j : 0];
                    double y = num64_at(&v, tc[j], tr);
                    if (m == 1) ys[j] = (float)(add ? (y - off) * mul + add : (y - off) * mul);
                    else if (m == 2) ys[j] = (float)(y * mul);
                }
            }
        }
        free(is_sc);
    }
done:
    if (s == NMZ_OK) *out = ds;
    else nmz_dataset_free(ds);
    free(starts);
    free(ic);
    free(tc);
    free(sc);
    free(so);
    return s;
}
