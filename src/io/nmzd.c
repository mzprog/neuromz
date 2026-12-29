/* nmzd.c — tables in binary: reading and writing .nmzd, and
 * nmz_table_load (a .nmzd or a CSV file, told apart by the magic).
 *
 * .nmzd, little-endian:
 *   magic 89 4E 4D 5A 44 0D 0A 1A, u32 version (1, or 2 with float64
 *   columns), u32 flags (bit 0: the first data row is a CSV's undecided
 *   first row), u64 rows, u32 cols, u32 dtype (1 = float32; 3 = per column,
 *   version 2); per column: string name, [version 2: u32 dtype, 1 = f32 or
 *   2 = f64], u32 class count C, C × string; u32 section count, sections
 *   (string tag, u32 length, bytes); the values row-major, each column in
 *   its width; u32 CRC-32 of every byte before. Strings are u32 length +
 *   bytes. A file without float64 columns is version 1, so older readers keep
 *   reading it. Before 2.3.0 a string had at most 4096 bytes, a column at
 *   most 10000 classes, a table 1000000 columns and 64 sections (the writer
 *   cut longer strings): the counts are now bounded by the file's own bytes,
 *   and a file past the old bounds is refused by older readers, whole.
 *   Version 3 (2.3.0) is version 2 with its sizes 64-bit: the columns' count,
 *   every string's and section's length and the CSV line numbers are u64 (the
 *   class counts, the section count and the dtypes stay u32). It is written
 *   only when a size needs it: more than INT32_MAX rows or columns or a line
 *   number past it (older readers hold them in an int), or a string or a
 *   section of 4 GiB or more; older readers refuse it by its version. */
#include "table_internal.h"

#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const unsigned char k_nmzd_magic[8] = {0x89, 'N', 'M', 'Z', 'D', '\r', '\n', 0x1a};

/* ----------------------------------------------------------------- .nmzd */

typedef struct mreader {
    const unsigned char *p, *end;
    int bad;
    int wide; /* version 3: sizes u64 */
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

/* a size: a u32, a u64 in version 3 (past INT64_MAX: damaged) */
static uint64_t rd_sz(mreader *r) {
    uint64_t v;
    if (!r->wide) return rd_u32(r);
    if ((v = rd_u64(r)) > (uint64_t)INT64_MAX) {
        r->bad = 1;
        return 0;
    }
    return v;
}

/* a string (NUL-terminated copy), or NULL with r->bad set */
static char *rd_str(mreader *r) {
    uint64_t n = rd_sz(r);
    char *s;
    if (r->bad || (uint64_t)(r->end - r->p) < n) {
        r->bad = 1;
        return NULL;
    }
    if (memchr(r->p, 0, n)) { /* a name is text */
        r->bad = 1;
        return NULL;
    }
    s = malloc((size_t)n + 1u);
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

/* a CSV line number: a u32 within an int (versions 1 and 2), a u64 in version 3 */
static int64_t rd_line(mreader *r) { return r->wide ? (int64_t)rd_sz(r) : (int64_t)(rd_u32(r) & 0x7fffffffu); }

/* the sections of the server's cache: the CSV's first row and line numbers */
static int read_section(mreader *r, nmz_table *t, const char *tag, uint64_t len) {
    mreader q;
    int64_t c;
    q.p = r->p;
    q.end = r->p + len;
    q.bad = 0;
    q.wide = r->wide;
    if (!strcmp(tag, "row0") && t->undecided && !t->row0) {
        t->row0 = calloc((size_t)t->cols, sizeof *t->row0);
        if (!t->row0) return 2;
        for (c = 0; c < t->cols && !q.bad; c++) t->row0[c] = rd_str(&q);
    } else if (!strcmp(tag, "csv_lines") && !t->line) {
        int64_t i;
        if (len / (q.wide ? 8u : 4u) != (uint64_t)t->rows || len % (q.wide ? 8u : 4u)) return 1;
        t->line = malloc((size_t)t->rows * sizeof *t->line + 1);
        if (!t->line) return 2;
        for (i = 0; i < t->rows; i++) t->line[i] = rd_line(&q);
    } else if (!strcmp(tag, "csv_bad")) {
        for (c = 0; c < t->cols && !q.bad; c++) {
            t->bad_line[c] = rd_line(&q);
            t->empty_line[c] = rd_line(&q);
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
    uint32_t version, flags, dtype, crc, n_sec, i;
    uint64_t rows, cols, body, row_bytes = 0;
    unsigned char *f64 = NULL; /* versions 2 and 3: 1 for a float64 column */
    nmz_table *t = NULL;
    nmz_status s;
    int64_t c;
    if (!out || !data) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    *out = NULL;
    if (n < 40 || memcmp(d, k_nmzd_magic, 8)) return nmz__fail(NMZ_ERR_FORMAT, "not a .nmzd dataset (no NMZD magic)");
    crc = (uint32_t)d[n - 4] | (uint32_t)d[n - 3] << 8 | (uint32_t)d[n - 2] << 16 | (uint32_t)d[n - 1] << 24;
    if (nmz__crc32(0, d, n - 4) != crc) return nmz__fail(NMZ_ERR_FORMAT, ".nmzd: the CRC does not match (a damaged file)");
    r.p = d + 8;
    r.end = d + n - 4;
    r.bad = 0;
    r.wide = 0;
    version = rd_u32(&r);
    flags = rd_u32(&r);
    rows = rd_u64(&r);
    r.wide = version == 3;
    cols = rd_sz(&r);
    dtype = rd_u32(&r);
    if (version < 1 || version > 3)
        return nmz__fail(NMZ_ERR_FORMAT, ".nmzd version %u (this library reads 1 to 3)", (unsigned)version);
    if (flags & ~NMZD_FLAG_UNDECIDED) return nmz__fail(NMZ_ERR_FORMAT, ".nmzd: unknown flags 0x%x", (unsigned)flags);
    if (version == 1 && dtype != NMZD_DTYPE_F32)
        return nmz__fail(NMZ_ERR_FORMAT, ".nmzd: dtype %u (version 1 has only 1, float32)", (unsigned)dtype);
    if (version >= 2 && dtype != NMZD_DTYPE_PER_COLUMN)
        return nmz__fail(NMZ_ERR_FORMAT, ".nmzd: dtype %u (version %u has 3, one per column)", (unsigned)dtype,
                         (unsigned)version);
    if (r.bad || cols < 1 || rows < 1 || rows > (uint64_t)INT64_MAX)
        return nmz__fail(NMZ_ERR_FORMAT, ".nmzd: %llu rows of %llu columns is out of range", (unsigned long long)rows,
                         (unsigned long long)cols);
    if (cols > (uint64_t)SIZE_MAX / 8u / rows || rows * cols > (uint64_t)n / 4u)
        return nmz__fail(NMZ_ERR_FORMAT, ".nmzd: %llu x %llu values do not fit in %zu bytes", (unsigned long long)rows,
                         (unsigned long long)cols, n);
    if ((s = nmz__table_alloc(&t, (int64_t)rows, (int64_t)cols, "")) != NMZ_OK) return s;
    t->undecided = (flags & NMZD_FLAG_UNDECIDED) != 0;
    t->names = calloc((size_t)cols, sizeof *t->names);
    f64 = calloc((size_t)cols, 1);
    if (!t->names || !f64) {
        s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        goto fail;
    }
    for (c = 0; c < (int64_t)cols && !r.bad; c++) {
        uint32_t nc, k;
        t->names[c] = rd_str(&r);
        if (version >= 2) {
            uint32_t dt = rd_u32(&r);
            if (dt != NMZD_DTYPE_F32 && dt != NMZD_DTYPE_F64) r.bad = 1;
            f64[c] = dt == NMZD_DTYPE_F64;
        }
        nc = rd_u32(&r);
        if (r.bad) break;
        /* labels are class ids: float32; each class name takes at least its 4-byte length */
        if (nc > (uint32_t)INT_MAX || nc > (uint64_t)(r.end - r.p) / 4u || (nc && f64[c])) {
            r.bad = 1;
            break;
        }
        row_bytes += f64[c] ? 8u : 4u;
        if (nc) {
            t->classes[c] = calloc(nc, sizeof(char *));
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
    if (n_sec > (uint64_t)(r.end - r.p) / 8u) r.bad = 1; /* each section takes at least 8 bytes (its tag's length, its own) */
    for (i = 0; i < n_sec && !r.bad; i++) {
        char *tag = rd_str(&r);
        uint64_t len = rd_sz(&r);
        if (!tag || r.bad || (uint64_t)(r.end - r.p) < len) {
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
        s = nmz__fail(NMZ_ERR_FORMAT, ".nmzd: %llu rows of %llu bytes do not fit in %zu bytes", (unsigned long long)rows,
                      (unsigned long long)row_bytes, n);
        goto fail;
    }
    body = rows * row_bytes;
    if ((uint64_t)(r.end - r.p) != body) {
        s = nmz__fail(NMZ_ERR_FORMAT, ".nmzd: %zu bytes of values, %llu expected", (size_t)(r.end - r.p),
                      (unsigned long long)body);
        goto fail;
    }
    for (c = 0; c < (int64_t)cols; c++)
        if (f64[c] && !(t->v64[c] = malloc((size_t)rows * sizeof(double) + 1))) {
            s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
            goto fail;
        }
    if (version == 1) {
        size_t k, nv = (size_t)(rows * cols);
        for (k = 0; k < nv; k++) t->v[k] = le_f32(r.p + 4 * k);
    } else { /* each column in its width; a float64 column keeps its double, and its float32 is (float) of it */
        const unsigned char *p = r.p;
        size_t i2;
        for (i2 = 0; i2 < (size_t)rows; i2++)
            for (c = 0; c < (int64_t)cols; c++) {
                if (f64[c]) {
                    double dv = le_f64(p);
                    if (dv != dv ? 0 : !(fabs(dv) <= 3.0e38)) { /* as a CSV's numbers: finite, within float32 */
                        s = nmz__fail(NMZ_ERR_FORMAT, ".nmzd: row %zu of column %" PRId64 " is %g, outside float32's range",
                                      i2 + 1, c + 1, dv);
                        goto fail;
                    }
                    t->v64[c][i2] = dv;
                    t->v[i2 * (size_t)cols + (size_t)c] = (float)dv;
                    p += 8;
                } else {
                    t->v[i2 * (size_t)cols + (size_t)c] = le_f32(p);
                    p += 4;
                }
            }
    }
    for (c = 0; c < (int64_t)cols; c++) { /* a label column holds class ids */
        int64_t i2;
        if (!t->nclass[c]) continue;
        for (i2 = t->undecided ? 1 : 0; i2 < t->rows; i2++) {
            float id = t->v[(size_t)i2 * (size_t)cols + (size_t)c];
            if (!(id >= 0.0f && id < (float)t->nclass[c]) || id != floorf(id)) {
                s = nmz__fail(NMZ_ERR_FORMAT, ".nmzd: row %" PRId64 " of column '%s' is no class id (%g)", i2 + 1,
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
    if (!f) return nmz__open_fail(path, errno);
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
        if (s != NMZ_OK) return nmz__fail(s, "%s: %s", path, nmz_last_error()); /* the message names the file */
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
    return nmz__table_load_csv(out, path, &o);
}

/* ------------------------------------------------------------- writing */

typedef struct fwriter {
    FILE *f;
    uint32_t crc;
    unsigned char buf[65536];
    size_t n;
    int err;
    int wide; /* version 3: sizes u64 */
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

/* a size: a u32, a u64 in version 3 (the writer chose version 3 when one does not fit a u32: w->err 2 if not) */
static void w_sz(fwriter *w, uint64_t v) {
    if (w->wide) {
        w_u32(w, (uint32_t)v);
        w_u32(w, (uint32_t)(v >> 32));
        return;
    }
    if (v > UINT32_MAX) w->err = 2;
    w_u32(w, (uint32_t)v);
}

/* a string whole */
static void w_str(fwriter *w, const char *s) {
    size_t n = strlen(s);
    w_sz(w, n);
    w_bytes(w, s, n);
}

/* bytes a size and a string take in w's version */
#define SZ_BYTES(w) ((w)->wide ? 8u : 4u)

/* version 3 needed: rows, columns or a line number past an int (older readers hold them in one), or a string or a
 * section of 4 GiB or more */
static int nmzd_needs_wide(const nmz_table *t, int64_t rows, int keep, char ***cnames, const int *cn) {
    int64_t c, k;
    uint64_t row0_len = 0, bad_len = 0;
    if (rows > INT32_MAX || t->cols > INT32_MAX) return 1;
    for (c = 0; c < t->cols; c++) {
        const char *name = t->names ? t->names[c] : t->row0 ? t->row0[c] : NULL;
        const int nc = cnames && cnames[c] ? cn[c] : t->nclass[c];
        if (name && strlen(name) > UINT32_MAX) return 1;
        for (k = 0; k < nc; k++)
            if (strlen(cnames && cnames[c] ? cnames[c][k] : t->classes[c][k]) > UINT32_MAX) return 1;
        if (keep) {
            const size_t r0n = t->row0 ? strlen(t->row0[c]) : 0, bn = t->bad_text[c] ? strlen(t->bad_text[c]) : 0;
            if (r0n > UINT32_MAX || t->bad_line[c] > INT32_MAX || t->empty_line[c] > INT32_MAX || bn > UINT32_MAX)
                return 1;
            row0_len += 4u + (uint64_t)r0n;
            bad_len += 12u + (uint64_t)bn;
        }
    }
    if (keep) {
        if (row0_len > UINT32_MAX || bad_len > UINT32_MAX || (uint64_t)t->rows * 4u > UINT32_MAX) return 1;
        if (t->line) {
            for (k = 0; k < t->rows; k++)
                if (t->line[k] > INT32_MAX) return 1;
        } else if (t->rows > INT32_MAX) {
            return 1;
        }
    }
    return 0;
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

int nmz_table_col_digits(const nmz_table *t, int64_t col) {
    return t && col >= 0 && col < t->cols && t->digits ? t->digits[col] : 0;
}

int nmz_table_col_f64(const nmz_table *t, int64_t col) {
    return t && t->v64 && col >= 0 && col < t->cols && t->v64[col] != NULL;
}

nmz_status nmz_table_save_nmzd(const nmz_table *t, int header, const char *path) {
    return nmz_table_save_nmzd_f64(t, header, NULL, path);
}

nmz_status nmz_table_save_nmzd_f64(const nmz_table *t, int header, const char *f64_columns, const char *path) {
    fwriter *w;
    char *tmp;
    size_t n, i;
    int64_t c;
    int keep, r0, data0 = 0, **maps = NULL, any64 = 0, wide;
    nmz_status s = NMZ_OK;
    char ***cnames = NULL;
    int *cn = NULL;
    unsigned char *f64 = NULL; /* the columns written as float64 */
    if (!t || !path || !*path) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    if (t->cols < 1) return nmz__fail(NMZ_ERR_ARG, "a table of %" PRId64 " columns", t->cols);
    if (t->broken_line)
        return nmz__fail(NMZ_ERR_FORMAT, "%s:%" PRId64 ": expected %" PRId64 " columns, found %" PRId64, t->path,
                         t->broken_line, t->cols, t->broken_n);
    if (!(f64 = calloc((size_t)t->cols, 1))) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    if (f64_columns && !strcmp(f64_columns, "auto")) { /* what the table holds in double precision */
        for (c = 0; c < t->cols; c++) any64 |= f64[c] = (unsigned char)nmz_table_col_f64(t, c);
    } else if (f64_columns && !strcmp(f64_columns, "digits")) { /* more than 7 significant digits (float32 keeps ~7) */
        for (c = 0; c < t->cols; c++) any64 |= f64[c] = (unsigned char)(nmz_table_col_f64(t, c) && nmz_table_col_digits(t, c) > 7);
    } else if (f64_columns && *f64_columns) {
        int64_t *cols = malloc((size_t)t->cols * sizeof *cols), nc = 0, k;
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
                if (!t->nclass[c] && !row0_value(t, c)) {
                    s = nmz__fail(NMZ_ERR_FORMAT, "%s:%" PRId64 ": column %" PRId64 ": '%s' is not a number", t->path,
                                  t->line ? t->line[0] : 1, c + 1, t->row0[c]);
                    goto out;
                }
    }
    r0 = t->undecided && !keep && !data0 ? 1 : 0; /* a header row: not written */
    if (data0) { /* label columns: the classes with row 0 among them */
        const size_t ncol = (size_t)t->cols & (SIZE_MAX >> 1); /* (t->cols >= 1, checked above) */
        maps = calloc(ncol, sizeof *maps); /* a label column's map: its own classes' size */
        cnames = calloc(ncol, sizeof *cnames);
        cn = calloc(ncol, sizeof *cn);
        if (!maps || !cnames || !cn) {
            s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
            goto out;
        }
        for (c = 0; c < t->cols && s == NMZ_OK; c++)
            if (t->nclass[c]) {
                if (!(maps[c] = calloc((size_t)t->nclass[c] + 1u, sizeof *maps[c]))) s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
                else s = nmz__table_remap_with_row0(t, c, maps[c], &cnames[c], &cn[c]);
            }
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
    wide = nmz__wide_formats_forced() || nmzd_needs_wide(t, t->rows - r0, keep, cnames, cn);
    w->wide = wide;
    w->f = nmz__fopen(tmp, "wb");
    if (!w->f) {
        s = nmz__fail(NMZ_ERR_IO, "cannot write '%s': %s", tmp, strerror(errno));
        free(tmp);
        free(w);
        goto out;
    }
    w_bytes(w, k_nmzd_magic, 8);
    /* version 2 only with float64 columns, 3 only with a size past version 2's: older readers keep reading the rest */
    w_u32(w, wide ? 3u : any64 ? 2u : 1u);
    w_u32(w, keep ? NMZD_FLAG_UNDECIDED : 0u);
    {
        uint64_t rows = (uint64_t)(t->rows - r0);
        w_u32(w, (uint32_t)rows);
        w_u32(w, (uint32_t)(rows >> 32));
    }
    w_sz(w, (uint64_t)t->cols);
    w_u32(w, wide || any64 ? NMZD_DTYPE_PER_COLUMN : NMZD_DTYPE_F32);
    for (c = 0; c < t->cols; c++) {
        char nm[24];
        int k;
        const char *name = t->names ? t->names[c] : NULL;
        if (!name && !keep && !data0) name = t->row0[c]; /* the header's names */
        if (!name) {
            snprintf(nm, sizeof nm, "c%" PRId64, c);
            name = nm;
        }
        w_str(w, name);
        if (wide || any64) w_u32(w, f64[c] ? NMZD_DTYPE_F64 : NMZD_DTYPE_F32);
        if (cnames && cnames[c]) {
            w_u32(w, (uint32_t)cn[c]);
            for (k = 0; k < cn[c]; k++) w_str(w, cnames[c][k]);
        } else {
            w_u32(w, (uint32_t)t->nclass[c]);
            for (k = 0; k < t->nclass[c]; k++) w_str(w, t->classes[c][k]);
        }
    }
    if (keep) { /* the cache keeps what deciding the header later needs */
        int64_t k;
        w_u32(w, 3);
        w_str(w, "row0");
        {
            uint64_t len = 0;
            for (c = 0; c < t->cols; c++) len += SZ_BYTES(w) + (uint64_t)strlen(t->row0[c]);
            w_sz(w, len);
            for (c = 0; c < t->cols; c++) w_str(w, t->row0[c]);
        }
        w_str(w, "csv_lines"); /* (a line number: within an int in versions 1 and 2, nmzd_needs_wide) */
        w_sz(w, (uint64_t)t->rows * SZ_BYTES(w));
        for (k = 0; k < t->rows; k++) w_sz(w, t->line ? (uint64_t)t->line[k] : (uint64_t)k + 1u);
        w_str(w, "csv_bad");
        {
            uint64_t len = 0;
            for (c = 0; c < t->cols; c++)
                len += 3u * SZ_BYTES(w) + (uint64_t)(t->bad_text[c] ? strlen(t->bad_text[c]) : 0);
            w_sz(w, len);
            for (c = 0; c < t->cols; c++) {
                w_sz(w, (uint64_t)t->bad_line[c]);
                w_sz(w, (uint64_t)t->empty_line[c]);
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
                const int *map = maps[c];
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
    if (w->err == 2) s = nmz__fail(NMZ_ERR_UNSUPPORTED, "'%s': a text or a section of 4 GiB or more (.nmzd stores their "
                                                         "lengths in 32 bits)", path);
    else if (w->err) s = nmz__fail(NMZ_ERR_IO, "write failed: %s", strerror(errno));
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
    if (maps)
        for (c = 0; c < t->cols; c++) free(maps[c]);
    free(maps);
    return s;
}
