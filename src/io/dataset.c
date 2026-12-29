/* dataset.c — in-memory dataset and a small CSV loader.
 *
 * CSV rules: one sample per line; fields separated by `delimiter`; blank
 * lines and lines starting with '#' are ignored; surrounding spaces and
 * double quotes are stripped; the last `n_targets` columns are targets.
 * A non-numeric label column is one-hot encoded (classes numbered in order of
 * first appearance). Errors report "file:line". */
#include "internal.h"

#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>


nmz_csv_opts nmz_csv_defaults(void) {
    nmz_csv_opts o;
    o.n_targets = 1;
    o.n_inputs = 0;
    o.header = -1;
    o.categorical = -1;
    o.delimiter = ',';
    return o;
}

/* nmz_dataset_set_noise: sigma on the 0..255 scale, its seed, the rows drawn so far, and the stream of its draws
 * (nmz__dataset_set_part: the part of a run it is) */
typedef struct nmz__noise {
    double sigma;
    uint64_t seed, drawn, stream;
} nmz__noise;

nmz_status nmz_dataset_set_noise(nmz_dataset *ds, double sigma, uint64_t seed) {
    nmz__noise *nz;
    if (!ds || !(sigma >= 0.0 && sigma <= 255.0)) return nmz__fail(NMZ_ERR_ARG, "the noise's sigma is 0..255");
    if (ds->lazy || ds->time_steps > 0) return nmz__fail(NMZ_ERR_ARG, "noise is added to images, not to windows or text");
    free(ds->noise);
    ds->noise = NULL;
    if (sigma == 0.0) return NMZ_OK;
    if (!(nz = malloc(sizeof *nz))) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    nz->sigma = sigma;
    nz->seed = seed;
    nz->drawn = 0;
    nz->stream = 0;
    ds->noise = nz;
    return NMZ_OK;
}

void nmz__dataset_set_part(const nmz_dataset *ds, int part) {
    if (ds->noise) ((nmz__noise *)ds->noise)->stream = NMZ__PART_STREAM(part);
    nmz__diffusion_set_part(ds, part);
}

/* rows out[0..n) get their noise: row i the (drawn + i)-th of the dataset's generator in its stream, whichever thread
 * draws it */
static void add_noise(nmz__noise *nz, float *out, int n, size_t ni) {
    const uint64_t base = nz->drawn;
    const double scale = nz->sigma / 255.0;
    int i;
    nz->drawn += (uint64_t)n;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nmz_threads()) if ((double)n * (double)ni > 1e5)
#endif
    for (i = 0; i < n; i++) {
        nmz_rng r;
        float *o = out + (size_t)i * ni;
        size_t e;
        nmz_rng_seed(&r, nz->seed, nz->stream + base + (uint64_t)i);
        for (e = 0; e < ni; e += 2) { /* Box-Muller: two normal numbers from two uniform ones */
            double u1 = ((double)nmz_rng_u32(&r) + 1.0) / 4294967296.0, u2 = (double)nmz_rng_u32(&r) / 4294967296.0;
            double m = sqrt(-2.0 * log(u1)) * scale, v;
            v = o[e] + m * cos(6.283185307179586 * u2);
            o[e] = (float)(v < 0.0 ? 0.0 : v > 1.0 ? 1.0 : v);
            if (e + 1 < ni) {
                v = o[e + 1] + m * sin(6.283185307179586 * u2);
                o[e + 1] = (float)(v < 0.0 ? 0.0 : v > 1.0 ? 1.0 : v);
            }
        }
    }
}

nmz_status nmz__dataset_rows(const nmz_dataset *ds, const int *idx, int first, int n, float *out) {
    size_t ni = (size_t)ds->n_inputs;
    const nmz__wsrc *w = ds->lazy;
    float *tmp = NULL;
    int i;
    if (!w) {
        for (i = 0; i < n; i++) {
            int k = idx ? idx[first + i] : first + i;
            memcpy(out + (size_t)i * ni, ds->x + (size_t)k * ni, ni * sizeof(float));
        }
        if (ds->noise) add_noise((nmz__noise *)ds->noise, out, n, ni);
        return NMZ_OK;
    }
    if (!w->perm) {
        /* each window cut from the series now, by the threads: every window is its own, computed
         * the same whichever thread cuts it, so the numbers do not depend on the count */
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nmz_threads()) if (n > 1 && (double)n * (double)ni > 1e5)
#endif
        for (i = 0; i < n; i++) nmz__wsrc_fill(w, idx ? idx[first + i] : first + i, out + (size_t)i * ni);
        return NMZ_OK;
    }
    if (!(tmp = malloc(ni * sizeof *tmp + 1))) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    for (i = 0; i < n; i++) { /* permutation importance: one scratch row, on this thread */
        int k = idx ? idx[first + i] : first + i;
        size_t e;
        float *o = out + (size_t)i * ni;
        nmz__wsrc_fill(w, k, o);
        if (w->perm) { /* permutation importance: the group's inputs from row perm[k] */
            nmz__wsrc_fill(w, w->perm[k], tmp);
            for (e = 0; e < ni; e++)
                if (w->pmask[e]) o[e] = tmp[e];
        }
    }
    free(tmp);
    return NMZ_OK;
}

nmz_status nmz_dataset_inputs(const nmz_dataset *ds, const int *idx, int first, int n, float *out) {
    int i;
    if (!ds || !out || first < 0 || n < 0 || (!idx && first + n > ds->n_samples) || (!ds->x && !ds->lazy))
        return nmz__fail(NMZ_ERR_ARG, "nmz_dataset_inputs: bad arguments");
    for (i = 0; idx && i < n; i++)
        if (idx[first + i] < 0 || idx[first + i] >= ds->n_samples) return nmz__fail(NMZ_ERR_ARG, "row %d is out of range", idx[first + i]);
    return nmz__dataset_rows(ds, idx, first, n, out);
}

int nmz_dataset_is_lazy(const nmz_dataset *ds) { return ds && ds->lazy != NULL; }

size_t nmz_dataset_bytes(const nmz_dataset *ds) {
    size_t per_y;
    if (!ds) return 0;
    per_y = ds->y_index ? (size_t)(ds->time_steps > 0 ? ds->time_steps : 1) : (size_t)ds->n_outputs;
    return (ds->lazy ? nmz__wsrc_bytes(ds->lazy) : (size_t)ds->n_samples * (size_t)ds->n_inputs * sizeof(float)) +
           (size_t)ds->n_samples * per_y * sizeof(float);
}

void nmz_dataset_free(nmz_dataset *ds) {
    int i;
    if (!ds) return;
    nmz__wsrc_free(ds->lazy);
    free(ds->noise);
    nmz__diffusion_free(ds);
    free(ds->x);
    free(ds->y);
    for (i = 0; i < ds->n_classes; i++) free(ds->class_names ? ds->class_names[i] : NULL);
    free(ds->class_names);
    for (i = 0; ds->input_names && i < ds->n_input_names; i++) free(ds->input_names[i]);
    free(ds->input_names);
    nmz_vocab_free(ds->vocab);
    free(ds);
}

nmz_status nmz_dataset_concat(nmz_dataset **out, const nmz_dataset *const *ds, int n) {
    nmz_dataset *d;
    const nmz_dataset *a;
    long long total = 0;
    size_t yw, ox = 0, oy = 0;
    int i, k;
    if (!out || !ds || n < 1 || !ds[0]) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    *out = NULL;
    a = ds[0];
    for (i = 0; i < n; i++) {
        const nmz_dataset *b = ds[i];
        if (!b) return nmz__fail(NMZ_ERR_ARG, "NULL data set");
        if (b->lazy || !b->x) return nmz__fail(NMZ_ERR_UNSUPPORTED, "data set %d is cut into windows as it is read: "
                                                                    "it cannot be joined to another", i + 1);
        if (b->time_steps > 0 && !b->y_index)
            return nmz__fail(NMZ_ERR_UNSUPPORTED, "data set %d: sequences with value targets are not joined", i + 1);
        if (b->n_inputs != a->n_inputs || b->n_outputs != a->n_outputs || b->time_steps != a->time_steps ||
            b->y_index != a->y_index || b->n_classes != a->n_classes)
            return nmz__fail(NMZ_ERR_SHAPE, "data set %d has %d input(s) and %d output(s)%s; the first has %d and %d", i + 1,
                             b->n_inputs, b->n_outputs, b->n_classes != a->n_classes ? " (other classes)" : "",
                             a->n_inputs, a->n_outputs);
        for (k = 0; k < a->n_classes && a->class_names && b->class_names; k++)
            if (strcmp(a->class_names[k], b->class_names[k]))
                return nmz__fail(NMZ_ERR_SHAPE, "data set %d's class %d is '%s', the first's '%s'", i + 1, k + 1,
                                 b->class_names[k], a->class_names[k]);
        total += b->n_samples;
    }
    if (total > 0x7fffffff) return nmz__fail(NMZ_ERR_ARG, "more than 2^31 samples");
    yw = a->y_index ? (size_t)(a->time_steps > 0 ? a->time_steps : 1) : (size_t)a->n_outputs;
    if (!(d = calloc(1, sizeof *d))) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    *d = *a; /* the scalars; the pointers are replaced below */
    d->class_names = NULL;
    d->input_names = NULL;
    d->n_input_names = 0;
    d->vocab = NULL;
    d->noise = NULL; /* the first's, its own (below) */
    d->diffusion = NULL;
    d->n_tokens = d->invalid_utf8 = d->n_removed = 0;
    d->masked = 0;
    d->n_samples = (int)total;
    {
        nmz_status cs = nmz__dataset_memory_check(total, (size_t)a->n_inputs, yw);
        if (cs != NMZ_OK) {
            d->n_classes = 0;
            nmz_dataset_free(d);
            return cs;
        }
    }
    d->x = malloc((size_t)total * (size_t)a->n_inputs * sizeof *d->x);
    d->y = malloc((size_t)total * yw * sizeof *d->y);
    if (!d->x || !d->y) goto nomem;
    for (i = 0; i < n; i++) {
        size_t nx = (size_t)ds[i]->n_samples * (size_t)a->n_inputs, ny = (size_t)ds[i]->n_samples * yw;
        memcpy(d->x + ox, ds[i]->x, nx * sizeof *d->x);
        if (ds[i]->y) memcpy(d->y + oy, ds[i]->y, ny * sizeof *d->y);
        else memset(d->y + oy, 0, ny * sizeof *d->y);
        ox += nx;
        oy += ny;
        d->masked |= ds[i]->masked;
        d->n_tokens += ds[i]->n_tokens;
        d->invalid_utf8 += ds[i]->invalid_utf8;
        d->n_removed += ds[i]->n_removed;
    }
    if (a->class_names) {
        if (!(d->class_names = calloc((size_t)a->n_classes, sizeof *d->class_names))) goto nomem;
        for (k = 0; k < a->n_classes; k++)
            if (!(d->class_names[k] = nmz__strdup(a->class_names[k]))) goto nomem;
    }
    if (a->input_names) {
        if (!(d->input_names = calloc((size_t)a->n_input_names, sizeof *d->input_names))) goto nomem;
        d->n_input_names = a->n_input_names;
        for (k = 0; k < a->n_input_names; k++)
            if (a->input_names[k] && !(d->input_names[k] = nmz__strdup(a->input_names[k]))) goto nomem;
    }
    if (a->vocab && nmz_vocab_copy(&d->vocab, a->vocab) != NMZ_OK) goto nomem;
    if (a->noise && nmz_dataset_set_noise(d, ((const nmz__noise *)a->noise)->sigma, ((const nmz__noise *)a->noise)->seed) != NMZ_OK)
        goto nomem;
    if (nmz__diffusion_copy(d, a) != NMZ_OK) goto nomem;
    *out = d;
    return NMZ_OK;
nomem:
    if (!d->class_names) d->n_classes = 0;
    nmz_dataset_free(d);
    return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
}

nmz_status nmz_dataset_create(nmz_dataset **out, int n_samples, int n_inputs, int n_outputs,
                              const float *x, const float *y) {
    nmz_dataset *ds;
    size_t nx, ny;
    if (!out) return nmz__fail(NMZ_ERR_ARG, "out is NULL");
    *out = NULL;
    if (n_samples < 1 || n_inputs < 1 || n_outputs < 1 || !x)
        return nmz__fail(NMZ_ERR_ARG, "dataset needs samples, inputs, outputs and data");
    nx = (size_t)n_samples * (size_t)n_inputs;
    ny = (size_t)n_samples * (size_t)n_outputs;
    {
        nmz_status s = nmz__dataset_memory_check((size_t)n_samples, (size_t)n_inputs, (size_t)n_outputs);
        if (s != NMZ_OK) return s;
    }
    ds = calloc(1, sizeof *ds);
    if (!ds) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    ds->x = malloc(nx * sizeof(float));
    ds->y = calloc(ny, sizeof(float));
    if (!ds->x || !ds->y) {
        nmz_dataset_free(ds);
        return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    }
    memcpy(ds->x, x, nx * sizeof(float));
    if (y) memcpy(ds->y, y, ny * sizeof(float));
    ds->n_samples = n_samples;
    ds->n_inputs = n_inputs;
    ds->n_outputs = n_outputs;
    *out = ds;
    return NMZ_OK;
}

/* ------------------------------------------------------------------- CSV */

/* the row type and these helpers are shared with the tables (io/csv.c) (internal.h) */
static char *trim(char *s) {
    char *e;
    while (*s == ' ' || *s == '\t') s++;
    e = s + strlen(s);
    while (e > s && (e[-1] == ' ' || e[-1] == '\t' || e[-1] == '\r')) *--e = '\0';
    if (e - s >= 2 && s[0] == '"' && e[-1] == '"') {
        e[-1] = '\0';
        s++;
    }
    return s;
}

/* a CSV field as a number in double precision (the float32 value is (float) of it) */
int nmz__csv_number_d(const char *s, double *out) {
    char *end;
    double v;
    if (!*s) return 0;
    errno = 0;
    v = strtod(s, &end);
    if (*end != '\0' || errno == ERANGE || !isfinite(v) || fabs(v) > 3.0e38) return 0;
    *out = v;
    return 1;
}

/* a number, or a missing one (an empty or nan cell): NaN */
int nmz__csv_value(const char *s, float *out) {
    const char *f = s;
    while (*f == ' ' || *f == '\t') f++;
    if (*f == '-' || *f == '+') f++;
    if (!*s || !*f || ((f[0] == 'n' || f[0] == 'N') && (f[1] == 'a' || f[1] == 'A') && (f[2] == 'n' || f[2] == 'N') && !f[3])) {
        *out = NAN;
        return 1;
    }
    return nmz__csv_number(s, out);
}

int nmz__csv_number(const char *s, float *out) {
    double v;
    if (!nmz__csv_number_d(s, &v)) return 0;
    *out = (float)v;
    return 1;
}

nmz_status nmz__csv_read_all(const char *path, char **out) {
    FILE *f;
    char *buf = NULL;
    size_t len = 0, cap = 0, n;
    nmz_status s = nmz__file_memory_check(path); /* it is read whole */
    if (s != NMZ_OK) return s;
    f = nmz__fopen(path, "rb");
    if (!f) return nmz__open_fail(path, errno);
    for (;;) {
        if (cap - len < 4097) {
            size_t nc = cap ? cap * 2 : 8192;
            char *p = realloc(buf, nc);
            if (!p) {
                free(buf);
                fclose(f);
                return nmz__fail(NMZ_ERR_NOMEM, "out of memory reading '%s'", path);
            }
            buf = p;
            cap = nc;
        }
        n = fread(buf + len, 1, cap - len - 1, f);
        len += n;
        if (n == 0) break;
    }
    if (ferror(f)) {
        free(buf);
        fclose(f);
        return nmz__fail(NMZ_ERR_IO, "error reading '%s'", path);
    }
    fclose(f);
    buf[len] = '\0';
    if (strlen(buf) != len) {
        free(buf);
        return nmz__fail(NMZ_ERR_FORMAT, "'%s' contains NUL bytes (not a text CSV file?)", path);
    }
    *out = buf;
    return NMZ_OK;
}

void nmz__csv_free_rows(nmz__csv_row *rows, int n) {
    int i;
    for (i = 0; i < n; i++) free(rows[i].f);
    free(rows);
}

/* Split the buffer into rows of trimmed fields (pointers into buf). */
nmz_status nmz__csv_split(char *buf, char delim, nmz__csv_row **out_rows, int *out_n) {
    nmz__csv_row *rows = NULL;
    int n = 0, cap = 0, line = 0;
    char *p = buf;
    while (*p) {
        char *eol = strchr(p, '\n'), *s, *fs;
        nmz__csv_row r;
        int fcap = 8;
        line++;
        if (eol) *eol = '\0';
        s = trim(p);
        p = eol ? eol + 1 : p + strlen(p);
        if (*s == '\0' || *s == '#') continue;
        r.n = 0;
        r.line = line;
        r.f = malloc((size_t)fcap * sizeof *r.f);
        if (!r.f) goto oom;
        for (fs = s;;) {
            char *d = strchr(fs, delim);
            if (d) *d = '\0';
            if (r.n == fcap) {
                char **q = realloc(r.f, (size_t)(fcap *= 2) * sizeof *q);
                if (!q) {
                    free(r.f);
                    goto oom;
                }
                r.f = q;
            }
            r.f[r.n++] = trim(fs);
            if (!d) break;
            fs = d + 1;
        }
        if (n == cap) {
            nmz__csv_row *q = realloc(rows, (size_t)(cap = cap ? cap * 2 : 64) * sizeof *q);
            if (!q) {
                free(r.f);
                goto oom;
            }
            rows = q;
        }
        rows[n++] = r;
    }
    *out_rows = rows;
    *out_n = n;
    return NMZ_OK;
oom:
    nmz__csv_free_rows(rows, n);
    return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
}

static int find_class(char **names, int n, const char *s) {
    int i;
    for (i = 0; i < n; i++)
        if (strcmp(names[i], s) == 0) return i;
    return -1;
}

nmz_status nmz_dataset_load_csv(nmz_dataset **out, const char *path, const nmz_csv_opts *opts) {
    nmz_csv_opts o = opts ? *opts : nmz_csv_defaults();
    char *buf = NULL;
    nmz__csv_row *rows = NULL;
    int n_rows = 0, first = 0, n_cols, n_in, i, k, categorical, cap_classes = 0;
    int *labels = NULL;
    nmz_dataset *ds = NULL;
    nmz_status s;
    float tmp;

    if (!out || !path) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    *out = NULL;
    if (o.delimiter == '\0' || o.delimiter == '\n' || o.delimiter == '"')
        return nmz__fail(NMZ_ERR_ARG, "invalid CSV delimiter");
    if ((s = nmz__csv_read_all(path, &buf)) != NMZ_OK) return s;
    if ((s = nmz__csv_split(buf, o.delimiter, &rows, &n_rows)) != NMZ_OK) goto done;
    if (n_rows == 0) {
        s = nmz__fail(NMZ_ERR_FORMAT, "%s: no data rows", path);
        goto done;
    }
    n_cols = rows[0].n;
    if (o.n_inputs > 0) {
        if (o.n_inputs >= n_cols) {
            s = nmz__fail(NMZ_ERR_FORMAT, "%s:%d: %d column(s), but %d input column(s) plus at least one target are needed",
                          path, rows[0].line, n_cols, o.n_inputs);
            goto done;
        }
        o.n_targets = n_cols - o.n_inputs;
    }
    if (o.n_targets < 1 || o.n_targets >= n_cols) {
        s = nmz__fail(NMZ_ERR_FORMAT, "%s:%d: %d column(s) cannot hold %d target column(s) plus at least one input",
                      path, rows[0].line, n_cols, o.n_targets);
        goto done;
    }
    n_in = n_cols - o.n_targets;

    /* header: explicit, or auto = some input field of row 1 is not a number */
    if (o.header == 1) {
        first = 1;
    } else if (o.header == -1) {
        for (k = 0; k < n_in; k++)
            if (!nmz__csv_number(rows[0].f[k], &tmp)) first = 1;
    }
    if (first >= n_rows) {
        s = nmz__fail(NMZ_ERR_FORMAT, "%s: only a header, no data rows", path);
        goto done;
    }
    for (i = first; i < n_rows; i++)
        if (rows[i].n != n_cols) {
            s = nmz__fail(NMZ_ERR_FORMAT, "%s:%d: expected %d columns, found %d", path, rows[i].line, n_cols,
                          rows[i].n);
            goto done;
        }

    categorical = 0;
    if (o.categorical != 0 && o.n_targets == 1) {
        categorical = o.categorical == 1;
        if (o.categorical == -1)
            for (i = first; i < n_rows; i++)
                if (!nmz__csv_value(rows[i].f[n_in], &tmp)) categorical = 1; /* a missing cell does not vote */
    } else if (o.categorical == 1) {
        s = nmz__fail(NMZ_ERR_ARG, "categorical labels need exactly one target column");
        goto done;
    }

    ds = calloc(1, sizeof *ds);
    if (!ds) {
        s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        goto done;
    }
    ds->n_samples = n_rows - first;
    ds->n_inputs = n_in;
    if ((s = nmz__dataset_memory_check((size_t)ds->n_samples, (size_t)n_in, categorical ? 1 : (size_t)o.n_targets)) != NMZ_OK)
        goto done;
    ds->x = malloc((size_t)ds->n_samples * (size_t)n_in * sizeof(float));
    labels = categorical ? malloc((size_t)ds->n_samples * sizeof *labels) : NULL;
    if (!ds->x || (categorical && !labels)) {
        s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        goto done;
    }
    if (categorical) { /* the class names grow as labels come (no count of classes is fixed) */
        cap_classes = 16;
        ds->class_names = calloc((size_t)cap_classes, sizeof *ds->class_names);
        if (!ds->class_names) {
            s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
            goto done;
        }
    }
    for (i = first; i < n_rows; i++) {
        int r = i - first;
        for (k = 0; k < n_in; k++)
            if (!nmz__csv_value(rows[i].f[k], &ds->x[(size_t)r * n_in + k])) {
                s = nmz__fail(NMZ_ERR_FORMAT, "%s:%d: column %d: '%s' is not a number", path, rows[i].line,
                              k + 1, rows[i].f[k]);
                goto done;
            }
        if (categorical) {
            const char *lab = rows[i].f[n_in];
            int c = find_class(ds->class_names, ds->n_classes, lab);
            if (c < 0) {
                if (ds->n_classes == cap_classes) {
                    int nc = cap_classes > INT_MAX / 2 ? INT_MAX : cap_classes * 2;
                    char **names = nc > cap_classes ? realloc(ds->class_names, (size_t)nc * sizeof *names) : NULL;
                    if (!names) {
                        s = nmz__fail(NMZ_ERR_NOMEM, "out of memory (%d classes)", ds->n_classes);
                        goto done;
                    }
                    memset(names + cap_classes, 0, (size_t)(nc - cap_classes) * sizeof *names);
                    ds->class_names = names;
                    cap_classes = nc;
                }
                if (!*lab) {
                    s = nmz__fail(NMZ_ERR_FORMAT, "%s:%d: empty class label", path, rows[i].line);
                    goto done;
                }
                ds->class_names[ds->n_classes] = nmz__strdup(lab);
                if (!ds->class_names[ds->n_classes]) {
                    s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
                    goto done;
                }
                c = ds->n_classes++;
            }
            labels[r] = c;
        }
    }
    ds->n_outputs = categorical ? ds->n_classes : o.n_targets;
    if (categorical && ds->n_classes < 2) {
        s = nmz__fail(NMZ_ERR_FORMAT, "%s: the label column has only one class", path);
        goto done;
    }
    ds->y = calloc((size_t)ds->n_samples * (size_t)ds->n_outputs, sizeof(float));
    if (!ds->y) {
        s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        goto done;
    }
    for (i = first; i < n_rows; i++) {
        int r = i - first;
        if (categorical) {
            ds->y[(size_t)r * ds->n_outputs + labels[r]] = 1.0f; /* one-hot */
        } else {
            for (k = 0; k < o.n_targets; k++)
                if (!nmz__csv_value(rows[i].f[n_in + k], &ds->y[(size_t)r * ds->n_outputs + k])) {
                    s = nmz__fail(NMZ_ERR_FORMAT, "%s:%d: target column %d: '%s' is not a number", path,
                                  rows[i].line, n_in + k + 1, rows[i].f[n_in + k]);
                    goto done;
                }
        }
    }
    s = NMZ_OK;
done:
    if (s == NMZ_OK) {
        *out = ds;
    } else {
        nmz_dataset_free(ds);
    }
    free(labels);
    nmz__csv_free_rows(rows, n_rows);
    free(buf);
    return s;
}

/* the model's classes, listed for a message: 'a', 'b', 'c' (the first 12: a message's display, each name whole) */
static const char *class_list(const nmz_net *net, nmz__sb *b) {
    int k, c = nmz_net_class_count(net);
    for (k = 0; k < c && k < 12; k++) nmz__sb_add(b, "%s'%s'", k ? ", " : "", nmz_net_class_name(net, k));
    if (c > 12) nmz__sb_add(b, ", ...");
    return nmz__sb_str(b);
}

nmz_status nmz_dataset_match_classes(nmz_dataset *ds, nmz_net *net, int learn) {
    int *map, i, k, width, nc;
    nmz_status s = NMZ_OK;
    if (!ds || !net) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    nc = ds->n_classes;
    if (nc < 1 || !ds->class_names || (!ds->y_index && ds->n_outputs != nc) || !ds->y) return NMZ_OK; /* no labels */
    if (nmz_net_class_count(net) == 0 && !learn) return NMZ_OK; /* a model without classes: by position, as before */
    if (!(map = malloc((size_t)nc * sizeof *map))) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    for (i = 0; i < nc && s == NMZ_OK; i++) { /* each of the data's labels: the model's class of that name */
        int have = nmz_net_class_count(net), room = nmz_net_target_size(net);
        for (k = 0; k < have && strcmp(nmz_net_class_name(net, k), ds->class_names[i]); k++) {}
        if (k == have && learn && have < room) { /* a model still learning its classes: the next output takes it */
            char **names = malloc((size_t)(have + 1) * sizeof *names);
            int q;
            if (!names) {
                s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
                break;
            }
            for (q = 0; q < have; q++) names[q] = (char *)nmz_net_class_name(net, q);
            names[have] = ds->class_names[i];
            s = nmz_net_set_class_names(net, have + 1, (const char *const *)names);
            free(names);
        } else if (k == have) {
            nmz__sb lst = {0};
            s = nmz__fail(NMZ_ERR_ARG, "class '%s' is not one of the model's %d classes (%s)%s", ds->class_names[i], have,
                          class_list(net, &lst), learn ? ", and its outputs have no room for another" : "");
            nmz__sb_free(&lst);
        }
        map[i] = k;
    }
    width = nmz_net_class_count(net) > nmz_net_target_size(net) ? nmz_net_class_count(net) : nmz_net_target_size(net);
    if (s == NMZ_OK && ds->y_index) { /* class ids (a negative id: not counted) */
        size_t r, m = (size_t)ds->n_samples * (size_t)(ds->time_steps > 0 ? ds->time_steps : 1);
        for (r = 0; r < m; r++)
            if (ds->y[r] >= 0.0f && (int)ds->y[r] < nc) ds->y[r] = (float)map[(int)ds->y[r]];
    } else if (s == NMZ_OK) { /* one-hot: a column per class of the model, in its order */
        float *y = calloc((size_t)ds->n_samples * (size_t)width + 1, sizeof *y);
        size_t r;
        if (!y) {
            s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        } else {
            for (r = 0; r < (size_t)ds->n_samples; r++)
                for (i = 0; i < nc; i++) y[r * (size_t)width + (size_t)map[i]] = ds->y[r * (size_t)nc + (size_t)i];
            free(ds->y);
            ds->y = y;
            ds->n_outputs = width;
        }
    }
    if (s == NMZ_OK) { /* the model's names, in its order */
        char **names = calloc((size_t)nmz_net_class_count(net) + 1, sizeof *names);
        if (!names) s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        for (k = 0; names && k < nmz_net_class_count(net) && s == NMZ_OK; k++)
            if (!(names[k] = nmz__strdup(nmz_net_class_name(net, k)))) s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        if (s == NMZ_OK) {
            for (i = 0; i < nc; i++) free(ds->class_names[i]);
            free(ds->class_names);
            ds->class_names = names;
            ds->n_classes = nmz_net_class_count(net);
        } else if (names) {
            for (k = 0; k < nmz_net_class_count(net); k++) free(names[k]);
            free(names);
        }
    }
    free(map);
    return s;
}

/* ------------------------------------------------------------------- IDX */

nmz_status nmz_dataset_truncate(nmz_dataset *ds, int n) {
    if (!ds || n < 1) return nmz__fail(NMZ_ERR_ARG, "limit must be >= 1");
    if (n < ds->n_samples) {
        ds->n_samples = n;
        /* the rows cut off may have held every target not counted (a text's last, padded piece): a set with
         * none left is not masked (its loss is the plain mean over every target) */
        if (ds->masked && ds->y_index && ds->y && !ds->lazy) {
            size_t i, m = (size_t)n * (size_t)(ds->time_steps > 0 ? ds->time_steps : 1);
            ds->masked = 0;
            for (i = 0; i < m && !ds->masked; i++) ds->masked = ds->y[i] < 0.0f;
        }
    }
    return NMZ_OK;
}

static int read_be32(FILE *f, uint32_t *v) {
    unsigned char b[4];
    if (fread(b, 1, 4, f) != 4) return 0;
    *v = (uint32_t)b[0] << 24 | (uint32_t)b[1] << 16 | (uint32_t)b[2] << 8 | b[3];
    return 1;
}

static nmz_status idx_open(const char *path, uint32_t magic, int ndims, uint32_t *dims, FILE **out) {
    FILE *f = nmz__fopen(path, "rb");
    uint32_t m = 0;
    int i;
    if (!f) return nmz__open_fail(path, errno);
    if (!read_be32(f, &m) || m != magic) {
        fclose(f);
        return nmz__fail(NMZ_ERR_FORMAT, "%s: not an IDX file of the expected kind (magic 0x%08x, wanted 0x%08x)",
                         path, m, magic);
    }
    for (i = 0; i < ndims; i++) /* (each a count of items, or of pixels: an int) */
        if (!read_be32(f, &dims[i]) || dims[i] == 0 || dims[i] > (uint32_t)INT_MAX) {
            fclose(f);
            return nmz__fail(NMZ_ERR_FORMAT, "%s: corrupt IDX header", path);
        }
    *out = f;
    return NMZ_OK;
}

nmz_status nmz_dataset_load_idx(nmz_dataset **out, const char *images_path, const char *labels_path, int limit) {
    FILE *fi = NULL, *fl = NULL;
    uint32_t di[3] = {0, 0, 0}, dl[1] = {0};
    nmz_dataset *ds = NULL;
    unsigned char *pixels = NULL, *labels = NULL;
    size_t pix, n, i, k;
    int max_label = 0;
    nmz_status s;
    if (!out || !images_path || !labels_path) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    *out = NULL;
    if ((s = idx_open(images_path, 0x00000803u, 3, di, &fi)) != NMZ_OK) return s;
    if ((s = idx_open(labels_path, 0x00000801u, 1, dl, &fl)) != NMZ_OK) goto done;
    if (di[0] != dl[0]) {
        s = nmz__fail(NMZ_ERR_FORMAT, "%s has %u images but %s has %u labels", images_path, di[0], labels_path, dl[0]);
        goto done;
    }
    if ((uint64_t)di[1] * di[2] > (uint64_t)INT_MAX) { /* a sample's values are an int (n_inputs) */
        s = nmz__fail(NMZ_ERR_FORMAT, "%s: images of %ux%u: more pixels than an int counts", images_path, di[1], di[2]);
        goto done;
    }
    { /* a label is a byte of the file: more labels than its bytes are a corrupt header */
        int64_t at = nmz__ftell64(fl), end = nmz__fseek64(fl, 0, SEEK_END) == 0 ? nmz__ftell64(fl) : -1;
        if (at < 0 || end < at || nmz__fseek64(fl, at, SEEK_SET) != 0) {
            s = nmz__fail(NMZ_ERR_IO, "%s: cannot find its size", labels_path);
            goto done;
        }
        if ((uint64_t)(end - at) < dl[0]) {
            s = nmz__fail(NMZ_ERR_FORMAT, "%s: truncated (expected %u labels)", labels_path, dl[0]);
            goto done;
        }
    }
    n = di[0];
    if (limit > 0 && (size_t)limit < n) n = (size_t)limit;
    pix = (size_t)di[1] * di[2];
    labels = malloc(dl[0]); /* all labels: the class count must not depend on the limit */
    pixels = malloc(pix);
    ds = calloc(1, sizeof *ds);
    if (!labels || !pixels || !ds) {
        s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        goto done;
    }
    if (fread(labels, 1, dl[0], fl) != dl[0]) {
        s = nmz__fail(NMZ_ERR_FORMAT, "%s: truncated (expected %u labels)", labels_path, dl[0]);
        goto done;
    }
    for (i = 0; i < dl[0]; i++)
        if (labels[i] > max_label) max_label = labels[i];
    ds->n_samples = (int)n;
    ds->n_inputs = (int)pix;
    ds->n_classes = max_label + 1 < 2 ? 2 : max_label + 1;
    ds->n_outputs = ds->n_classes;
    ds->sample_rank = 3;
    ds->sample_shape[0] = 1;
    ds->sample_shape[1] = (int)di[1];
    ds->sample_shape[2] = (int)di[2];
    if ((s = nmz__dataset_memory_check(n, pix, (size_t)ds->n_outputs)) != NMZ_OK) goto done;
    ds->x = malloc(n * pix * sizeof(float));
    ds->y = calloc(n * (size_t)ds->n_outputs, sizeof(float));
    ds->class_names = calloc((size_t)ds->n_classes, sizeof *ds->class_names);
    if (!ds->x || !ds->y || !ds->class_names) {
        s = nmz__fail(NMZ_ERR_NOMEM, "out of memory (%zu images)", n);
        goto done;
    }
    for (i = 0; i < (size_t)ds->n_classes; i++) {
        char name[8];
        snprintf(name, sizeof name, "%u", (unsigned)i);
        if (!(ds->class_names[i] = nmz__strdup(name))) {
            s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
            goto done;
        }
    }
    for (i = 0; i < n; i++) {
        if (fread(pixels, 1, pix, fi) != pix) {
            s = nmz__fail(NMZ_ERR_FORMAT, "%s: truncated at image %zu", images_path, i);
            goto done;
        }
        for (k = 0; k < pix; k++) ds->x[i * pix + k] = (float)pixels[k];
        ds->y[i * (size_t)ds->n_outputs + labels[i]] = 1.0f;
    }
    s = NMZ_OK;
done:
    if (fi) fclose(fi);
    if (fl) fclose(fl);
    free(pixels);
    free(labels);
    if (s == NMZ_OK)
        *out = ds;
    else
        nmz_dataset_free(ds);
    return s;
}

/* CIFAR-10's binary format (Krizhevsky 2009, the "binary version"): records
 * of 1 label byte (0..9) then 3072 pixel bytes, the red, green and blue
 * planes of a 32x32 image one after another, each row-major — exactly a
 * [3, 32, 32] sample. */
static const char *const k_cifar10_names[10] = {"airplane", "automobile", "bird", "cat",  "deer",
                                                "dog",      "frog",       "horse", "ship", "truck"};

nmz_status nmz_dataset_load_cifar10(nmz_dataset **out, const char *const *paths, int n_paths, int limit) {
    enum { PIX = 3 * 32 * 32, REC = 1 + PIX };
    nmz_dataset *ds = NULL;
    unsigned char *rec = NULL;
    size_t total = 0, n, i = 0, k;
    long long *sizes;
    int p;
    nmz_status s = NMZ_OK;
    if (!out || !paths || n_paths < 1) return nmz__fail(NMZ_ERR_ARG, "need at least one CIFAR-10 batch file");
    *out = NULL;
    if (!(sizes = malloc((size_t)n_paths * sizeof *sizes))) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    for (p = 0; p < n_paths; p++) { /* sizes first: every file is whole records */
        FILE *f = paths[p] ? nmz__fopen(paths[p], "rb") : NULL;
        long long sz;
        if (!f) {
            s = nmz__open_fail(paths[p] ? paths[p] : "(null)", errno);
            free(sizes);
            return s;
        }
        sz = nmz__fseek64(f, 0, SEEK_END) == 0 ? (long long)nmz__ftell64(f) : -1;
        fclose(f);
        if (sz <= 0 || sz % REC != 0) {
            s = nmz__fail(NMZ_ERR_FORMAT, "%s: not a CIFAR-10 binary batch (%lld bytes, not a multiple of %d)", paths[p],
                          sz, (int)REC);
            free(sizes);
            return s;
        }
        sizes[p] = sz / REC;
        total = nmz__add_sat(total, (size_t)sizes[p]);
    }
    n = limit > 0 && (size_t)limit < total ? (size_t)limit : total;
    if (n > (size_t)INT_MAX) { /* the samples are an int (n_samples) */
        free(sizes);
        return nmz__fail(NMZ_ERR_FORMAT, "%zu CIFAR-10 images: more than an int counts (give a limit)", n);
    }
    rec = malloc(REC);
    ds = calloc(1, sizeof *ds);
    if (!rec || !ds) {
        s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        goto done;
    }
    ds->n_samples = (int)n;
    ds->n_inputs = PIX;
    ds->n_classes = 10;
    ds->n_outputs = 10;
    ds->sample_rank = 3;
    ds->sample_shape[0] = 3;
    ds->sample_shape[1] = 32;
    ds->sample_shape[2] = 32;
    if ((s = nmz__dataset_memory_check(n, PIX, 10)) != NMZ_OK) goto done;
    ds->x = malloc(n * PIX * sizeof(float));
    ds->y = calloc(n * 10, sizeof(float));
    ds->class_names = calloc(10, sizeof *ds->class_names);
    if (!ds->x || !ds->y || !ds->class_names) {
        s = nmz__fail(NMZ_ERR_NOMEM, "out of memory (%zu images)", n);
        goto done;
    }
    for (k = 0; k < 10; k++)
        if (!(ds->class_names[k] = nmz__strdup(k_cifar10_names[k]))) {
            s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
            goto done;
        }
    for (p = 0; p < n_paths && i < n; p++) {
        FILE *f = nmz__fopen(paths[p], "rb");
        long long r;
        if (!f) {
            s = nmz__open_fail(paths[p], errno);
            goto done;
        }
        for (r = 0; r < sizes[p] && i < n; r++, i++) {
            if (fread(rec, 1, REC, f) != REC) {
                fclose(f);
                s = nmz__fail(NMZ_ERR_FORMAT, "%s: truncated at record %lld", paths[p], r);
                goto done;
            }
            if (rec[0] > 9) {
                fclose(f);
                s = nmz__fail(NMZ_ERR_FORMAT, "%s: record %lld has label %d (CIFAR-10 has 0..9)", paths[p], r, rec[0]);
                goto done;
            }
            for (k = 0; k < PIX; k++) ds->x[i * PIX + k] = (float)rec[1 + k]; /* raw 0..255, like MNIST */
            ds->y[i * 10 + rec[0]] = 1.0f;
        }
        fclose(f);
    }
done:
    free(rec);
    free(sizes);
    if (s == NMZ_OK)
        *out = ds;
    else
        nmz_dataset_free(ds);
    return s;
}
