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
 *   and a file past the old bounds is refused by older readers, whole. */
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
    if (r->bad || (size_t)(r->end - r->p) < n) {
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
    if (cols < 1 || cols > (uint32_t)INT_MAX || rows < 1 || rows > (uint64_t)INT_MAX)
        return nmz__fail(NMZ_ERR_FORMAT, ".nmzd: %llu rows of %u columns is out of range", (unsigned long long)rows,
                         (unsigned)cols);
    if (rows * (uint64_t)cols > ((uint64_t)SIZE_MAX / 8u) || rows * (uint64_t)cols * 4u > (uint64_t)n)
        return nmz__fail(NMZ_ERR_FORMAT, ".nmzd: %llu x %u values do not fit in %lu bytes", (unsigned long long)rows,
                         (unsigned)cols, (unsigned long)n);
    if ((s = nmz__table_alloc(&t, (int)rows, (int)cols, "")) != NMZ_OK) return s;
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

/* a string whole (its length is a u32: one of 4 GiB or more cannot be written, w->err 2) */
static void w_str(fwriter *w, const char *s) {
    size_t n = strlen(s);
    if (n > UINT32_MAX) {
        w->err = 2;
        return;
    }
    w_u32(w, (uint32_t)n);
    w_bytes(w, s, n);
}

/* a section's length: the sum of these parts (0xFFFFFFFF + w->err 2 when it does not fit a u32) */
static uint32_t w_len(fwriter *w, uint64_t n) {
    if (n > UINT32_MAX) {
        w->err = 2;
        return 0;
    }
    return (uint32_t)n;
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

int nmz_table_col_digits(const nmz_table *t, int col) {
    return t && col >= 0 && col < t->cols && t->digits ? t->digits[col] : 0;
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
    int c, keep, r0, data0 = 0, **maps = NULL, any64 = 0;
    nmz_status s = NMZ_OK;
    char ***cnames = NULL;
    int *cn = NULL;
    unsigned char *f64 = NULL; /* the columns written as float64 */
    if (!t || !path || !*path) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    if (t->cols < 1) return nmz__fail(NMZ_ERR_ARG, "a table of %d columns", t->cols);
    if (t->broken_line)
        return nmz__fail(NMZ_ERR_FORMAT, "%s:%d: expected %d columns, found %d", t->path, t->broken_line, t->cols, t->broken_n);
    if (!(f64 = calloc((size_t)t->cols, 1))) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    if (f64_columns && !strcmp(f64_columns, "auto")) { /* what the table holds in double precision */
        for (c = 0; c < t->cols; c++) any64 |= f64[c] = (unsigned char)nmz_table_col_f64(t, c);
    } else if (f64_columns && !strcmp(f64_columns, "digits")) { /* more than 7 significant digits (float32 keeps ~7) */
        for (c = 0; c < t->cols; c++) any64 |= f64[c] = (unsigned char)(nmz_table_col_f64(t, c) && nmz_table_col_digits(t, c) > 7);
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
                if (!t->nclass[c] && !row0_value(t, c)) {
                    s = nmz__fail(NMZ_ERR_FORMAT, "%s:%d: column %d: '%s' is not a number", t->path,
                                  t->line ? t->line[0] : 1, c + 1, t->row0[c]);
                    goto out;
                }
    }
    r0 = t->undecided && !keep && !data0 ? 1 : 0; /* a header row: not written */
    if (data0) { /* label columns: the classes with row 0 among them */
        const size_t ncol = (unsigned)t->cols;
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
            uint64_t len = 0;
            for (c = 0; c < t->cols; c++) len += 4u + (uint64_t)strlen(t->row0[c]);
            w_u32(w, w_len(w, len));
            for (c = 0; c < t->cols; c++) w_str(w, t->row0[c]);
        }
        w_str(w, "csv_lines");
        w_u32(w, w_len(w, (uint64_t)t->rows * 4u));
        for (k = 0; k < t->rows; k++) w_u32(w, t->line ? (uint32_t)t->line[k] : (uint32_t)k + 1u);
        w_str(w, "csv_bad");
        {
            uint64_t len = 0;
            for (c = 0; c < t->cols; c++) len += 12u + (uint64_t)(t->bad_text[c] ? strlen(t->bad_text[c]) : 0);
            w_u32(w, w_len(w, len));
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
