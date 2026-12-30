/* text.c — UTF-8 decoding, character vocabularies and text datasets.
 *
 * Characters are Unicode code points, never bytes: "محمد" is 4 tokens
 * (8 bytes of UTF-8), "é" is one. Invalid UTF-8 never aborts a load; each
 * offending byte becomes U+FFFD and is counted, so the caller can report it. */
#include "internal.h"

#include <errno.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>

/* ------------------------------------------------------------------ UTF-8 */

size_t nmz__utf8_one(const unsigned char *s, size_t n, uint32_t *out) {
    uint32_t cp, min;
    size_t len, j;
    if (!n) return 0;
    if (s[0] < 0x80) {
        *out = s[0];
        return 1;
    }
    if ((s[0] & 0xE0) == 0xC0) len = 2, cp = s[0] & 0x1Fu, min = 0x80;
    else if ((s[0] & 0xF0) == 0xE0) len = 3, cp = s[0] & 0x0Fu, min = 0x800;
    else if ((s[0] & 0xF8) == 0xF0) len = 4, cp = s[0] & 0x07u, min = 0x10000;
    else return 0; /* a stray continuation byte, or 0xF8..0xFF */
    for (j = 1; j < len; j++) {
        if (j >= n || (s[j] & 0xC0) != 0x80) return 0; /* truncated */
        cp = (cp << 6) | (s[j] & 0x3Fu);
    }
    if (cp < min || cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) return 0; /* overlong, or a surrogate */
    *out = cp;
    return len;
}

nmz_status nmz_utf8_decode(const char *str, size_t n, uint32_t **out, size_t *out_n, size_t *invalid) {
    const unsigned char *s = (const unsigned char *)str;
    uint32_t *cps;
    size_t i = 0, k = 0, bad = 0;
    if (!out || !out_n || (!str && n)) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    cps = malloc((n ? n : 1) * sizeof *cps); /* at most one code point per byte */
    if (!cps) return nmz__fail(NMZ_ERR_NOMEM, "out of memory decoding %zu bytes", n);
    while (i < n) {
        size_t len = nmz__utf8_one(s + i, n - i, &cps[k]);
        if (len) {
            k++;
            i += len;
        } else {
            cps[k++] = NMZ_REPLACEMENT_CHAR; /* replace one byte and resynchronise */
            bad++;
            i++;
        }
    }
    *out = cps;
    *out_n = k;
    if (invalid) *invalid = bad;
    return NMZ_OK;
}

int nmz_utf8_encode(uint32_t cp, char out[5]) {
    unsigned char *o = (unsigned char *)out;
    int n;
    if (cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) {
        out[0] = '\0';
        return 0;
    }
    if (cp < 0x80) {
        o[0] = (unsigned char)cp;
        n = 1;
    } else if (cp < 0x800) {
        o[0] = (unsigned char)(0xC0 | (cp >> 6));
        o[1] = (unsigned char)(0x80 | (cp & 0x3F));
        n = 2;
    } else if (cp < 0x10000) {
        o[0] = (unsigned char)(0xE0 | (cp >> 12));
        o[1] = (unsigned char)(0x80 | ((cp >> 6) & 0x3F));
        o[2] = (unsigned char)(0x80 | (cp & 0x3F));
        n = 3;
    } else {
        o[0] = (unsigned char)(0xF0 | (cp >> 18));
        o[1] = (unsigned char)(0x80 | ((cp >> 12) & 0x3F));
        o[2] = (unsigned char)(0x80 | ((cp >> 6) & 0x3F));
        o[3] = (unsigned char)(0x80 | (cp & 0x3F));
        n = 4;
    }
    out[n] = '\0';
    return n;
}

/* ------------------------------------------------------------- vocabulary */

void nmz_vocab_free(nmz_vocab *v) {
    if (!v) return;
    free(v->codepoints);
    free(v->counts);
    free(v);
}

nmz_status nmz_vocab_create(nmz_vocab **out, int size, const uint32_t *codepoints, const uint64_t *counts,
                            int items) {
    nmz_vocab *v;
    int i;
    if (!out || size < 1 || size > NMZ_MAX_VOCAB || !codepoints) return nmz__fail(NMZ_ERR_ARG, "invalid vocabulary");
    *out = NULL;
    for (i = 0; i < size; i++) {
        if (codepoints[i] > 0x10FFFF) return nmz__fail(NMZ_ERR_ARG, "invalid code point in vocabulary");
        if (i && codepoints[i] <= codepoints[i - 1])
            return nmz__fail(NMZ_ERR_ARG, "vocabulary code points must be strictly increasing");
    }
    v = calloc(1, sizeof *v);
    if (!v) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    v->codepoints = malloc((size_t)size * sizeof *v->codepoints);
    v->counts = calloc((size_t)size, sizeof *v->counts);
    if (!v->codepoints || !v->counts) {
        nmz_vocab_free(v);
        return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    }
    memcpy(v->codepoints, codepoints, (size_t)size * sizeof *codepoints);
    if (counts) memcpy(v->counts, counts, (size_t)size * sizeof *counts);
    v->size = size;
    v->items = items != 0;
    *out = v;
    return NMZ_OK;
}

nmz_status nmz_vocab_copy(nmz_vocab **out, const nmz_vocab *v) {
    nmz_status s;
    if (!v) return nmz__fail(NMZ_ERR_ARG, "vocabulary is NULL");
    s = nmz_vocab_create(out, v->size, v->codepoints, v->counts, v->items);
    if (s == NMZ_OK) (*out)->normalize = v->normalize;
    return s;
}

static int cmp_u32(const void *a, const void *b) {
    uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
    return x < y ? -1 : x > y;
}

nmz_status nmz_vocab_build(nmz_vocab **out, const uint32_t *cps, size_t n) {
    uint32_t *sorted, *uniq;
    uint64_t *counts;
    size_t i, u = 0;
    nmz_status s;
    if (!out || (!cps && n)) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    if (n == 0) return nmz__fail(NMZ_ERR_FORMAT, "the text is empty");
    sorted = malloc(n * sizeof *sorted);
    if (!sorted) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    memcpy(sorted, cps, n * sizeof *cps);
    qsort(sorted, n, sizeof *sorted, cmp_u32);
    uniq = malloc(n * sizeof *uniq);
    counts = calloc(n, sizeof *counts);
    if (!uniq || !counts) {
        free(sorted);
        free(uniq);
        free(counts);
        return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    }
    for (i = 0; i < n; i++) {
        if (i == 0 || sorted[i] != sorted[i - 1]) uniq[u++] = sorted[i];
        counts[u - 1]++;
    }
    free(sorted);
    if (u > NMZ_MAX_VOCAB) {
        free(uniq);
        free(counts);
        return nmz__fail(NMZ_ERR_FORMAT, "the text has %zu distinct characters (limit %d)", u, NMZ_MAX_VOCAB);
    }
    s = nmz_vocab_create(out, (int)u, uniq, counts, 0);
    free(uniq);
    free(counts);
    return s;
}

int nmz_vocab_index(const nmz_vocab *v, uint32_t cp) {
    int lo = 0, hi;
    if (!v) return -1;
    hi = v->size - 1;
    while (lo <= hi) { /* binary search: code points are sorted */
        int mid = (lo + hi) / 2;
        if (v->codepoints[mid] == cp) return mid;
        if (v->codepoints[mid] < cp) lo = mid + 1;
        else hi = mid - 1;
    }
    return -1;
}

/* ----------------------------------------------------------- text dataset */

nmz_text_opts nmz_text_defaults(void) {
    nmz_text_opts o;
    o.seq_len = 64;
    o.items = 0;
    o.vocab = NULL;
    o.normalize = 0;
    o.bpe = NULL;
    o.max_len = 0;
    o.input_column = NULL;
    o.output_column = NULL;
    o.image[0] = o.image[1] = o.image[2] = 0;
    o.image_resize = 0; /* an image of another size is refused unless the caller asks for it */
    o.image_steps = 0;
    o.image_file = NULL;
    o.image_user = NULL;
    return o;
}

static nmz_status read_file(const char *path, char **buf, size_t *len) {
    FILE *f = nmz__fopen(path, "rb");
    size_t cap = 65536, n = 0, got;
    char *b;
    if (!f) return nmz__open_fail(path, errno);
    b = malloc(cap);
    if (!b) {
        fclose(f);
        return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    }
    while ((got = fread(b + n, 1, cap - n, f)) > 0) {
        n += got;
        if (n == cap) {
            char *p = realloc(b, cap *= 2);
            if (!p) {
                free(b);
                fclose(f);
                return nmz__fail(NMZ_ERR_NOMEM, "out of memory reading '%s'", path);
            }
            b = p;
        }
    }
    if (ferror(f)) {
        free(b);
        fclose(f);
        return nmz__fail(NMZ_ERR_IO, "error reading '%s'", path);
    }
    fclose(f);
    *buf = b;
    *len = n;
    return NMZ_OK;
}

/* the absolute form of path for a message, whole: kept in *keep (free it; NULL: path itself) */
static const char *abs_of(const char *path, char **keep) {
    if (!*keep) *keep = nmz__abspath_dup(path);
    return *keep ? *keep : path;
}

/* a CSV field's text, malloc'd (NULL: no memory) */
static char *field_dup(const char *t, size_t len) {
    char *v = malloc(len + 1);
    if (v) {
        memcpy(v, t, len);
        v[len] = '\0';
    }
    return v;
}

/* BOM, CR LF / CR → LF; in items mode: drop empty lines, trim trailing
 * spaces, start with '\n' and end every item with '\n'. In place. */
size_t nmz_text_normalize(uint32_t *c, size_t n, unsigned flags) {
    size_t i, k = 0;
    if (!c) return 0;
    for (i = 0; i < n; i++) {
        uint32_t ch = c[i];
        if ((flags & NMZ_TEXT_STRIP_DIACRITICS) && ((ch >= 0x064B && ch <= 0x0652) || ch == 0x0670 || ch == 0x0640))
            continue;
        if ((flags & NMZ_TEXT_UNIFY_ALEF) && (ch == 0x0623 || ch == 0x0625 || ch == 0x0622 || ch == 0x0671))
            ch = 0x0627;
        c[k++] = ch;
    }
    return k;
}

static size_t normalise(uint32_t *c, size_t n, int items) {
    size_t i = 0, k = 0;
    while (i < n && c[i] == 0xFEFF) i++; /* BOM(s) */
    if (items) c[k++] = '\n'; /* safe: k <= i + 1 and slot 0 is read first */
    for (; i < n; i++) {
        uint32_t ch = c[i];
        if (ch == '\r') {
            if (i + 1 < n && c[i + 1] == '\n') continue;
            ch = '\n';
        }
        if (items && ch == '\n') {
            while (k > 0 && (c[k - 1] == ' ' || c[k - 1] == '\t')) k--;
            if (k > 0 && c[k - 1] == '\n') continue; /* empty line */
        }
        c[k++] = ch;
    }
    if (items) {
        while (k > 0 && (c[k - 1] == ' ' || c[k - 1] == '\t')) k--;
        if (k == 0 || c[k - 1] != '\n') c[k++] = '\n';
    }
    return k;
}

/* ---------------------------------------------- sequences
 *
 * Every sample is a run of n tokens: input = tokens [0, n-1), target =
 * tokens [1, n), padded to T positions. A target is counted from position
 * `first` on (a CSV row's output: the input's targets are not); the padding
 * and the targets before `first` are -1, not counted. */
typedef struct seqref {
    const int *ids;
    size_t n;     /* tokens (the sequence has n - 1 positions) */
    size_t first; /* the first position whose target counts */
} seqref;

/* every row: its pre_x values (an image, from pre) and its T ids; the targets: pre_y uncounted (the image's
 * positions), then the T next ids */
static nmz_status build_rows(nmz_dataset *ds, const seqref *sq, size_t ns, size_t T, const float *pre, int64_t pre_x,
                             int64_t pre_y) {
    size_t i, t, wx = (size_t)pre_x + T, wy = (size_t)pre_y + T;
    if (nmz__dataset_memory_check(ns, wx, wy) != NMZ_OK) return nmz__last_status();
    ds->n_samples = (int64_t)ns;
    ds->n_inputs = (int64_t)wx;
    ds->time_steps = (int64_t)wy;
    ds->y_index = 1;
    ds->sample_rank = 1;
    ds->sample_shape[0] = (int64_t)wx;
    ds->x = malloc((ns ? ns : 1) * wx * sizeof(float));
    ds->y = malloc((ns ? ns : 1) * wy * sizeof(float));
    if (!ds->x || !ds->y) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    ds->masked = pre_y > 0;
    for (i = 0; i < ns; i++) {
        float *x = ds->x + i * wx, *y = ds->y + i * wy;
        size_t len = sq[i].n - 1; /* positions */
        if (pre_x) memcpy(x, pre + i * (size_t)pre_x, (size_t)pre_x * sizeof(float));
        for (t = 0; t < (size_t)pre_y; t++) y[t] = -1.0f;
        x += pre_x;
        y += pre_y;
        for (t = 0; t < T; t++) {
            if (t < len) {
                x[t] = (float)sq[i].ids[t];
                y[t] = t >= sq[i].first ? (float)sq[i].ids[t + 1] : -1.0f;
            } else {
                x[t] = 0.0f; /* padding: any valid id; nothing reads it back (the attention is causal) */
                y[t] = -1.0f;
            }
            if (y[t] < 0.0f) ds->masked = 1;
        }
    }
    return NMZ_OK;
}

/* the 1-based line number of every non-empty line (the items normalise() keeps) */
static size_t *item_lines(const uint32_t *c, size_t n, size_t *count) {
    size_t i, line = 1, k = 0, cap = 64;
    size_t *v = malloc(cap * sizeof *v);
    int blank = 1;
    if (!v) return NULL;
    for (i = 0; i <= n; i++) {
        uint32_t ch = i < n ? c[i] : '\n';
        if (ch == '\r' && i + 1 < n && c[i + 1] == '\n') continue;
        if (ch == '\n' || ch == '\r') {
            if (!blank) {
                if (k == cap) {
                    size_t *w = realloc(v, (cap *= 2) * sizeof *v);
                    if (!w) {
                        free(v);
                        return NULL;
                    }
                    v = w;
                }
                v[k++] = line;
            }
            line++;
            blank = 1;
        } else if (ch != ' ' && ch != '\t' && ch != 0xFEFF) {
            blank = 0;
        }
    }
    *count = k;
    return v;
}

nmz_status nmz_dataset_load_text(nmz_dataset **out, const char *path, const nmz_text_opts *opts) {
    nmz_text_opts o = opts ? *opts : nmz_text_defaults();
    char *bytes = NULL, *abs = NULL;
    size_t nbytes = 0, ncp = 0, bad = 0, i, n_seq, removed = 0, n_lines = 0, *lines = NULL;
    uint32_t *cps = NULL;
    int *ids = NULL;
    nmz_dataset *ds = NULL;
    seqref *sq = NULL;
    nmz_status s;
    if (!out || !path) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    *out = NULL;
    if (o.seq_len < 1) return nmz__fail(NMZ_ERR_ARG, "sequence length must be >= 1");
    if ((s = read_file(path, &bytes, &nbytes)) != NMZ_OK) return s;
    if (o.bpe) { /* byte-level BPE: the bytes (BOM dropped, CR LF -> LF), then the tokenizer */
        size_t k = 0, n_ids = 0;
        i = nbytes >= 3 && (unsigned char)bytes[0] == 0xEF && (unsigned char)bytes[1] == 0xBB && (unsigned char)bytes[2] == 0xBF
                ? 3
                : 0;
        for (; i < nbytes; i++) {
            if (bytes[i] == '\r') {
                if (i + 1 < nbytes && bytes[i + 1] == '\n') continue;
                bytes[k++] = '\n';
            } else {
                bytes[k++] = bytes[i];
            }
        }
        s = nmz_bpe_encode(o.bpe, bytes, k, 1, &ids, &n_ids);
        free(bytes);
        if (s != NMZ_OK) return s;
        if (n_ids < 2) {
            s = nmz__fail(NMZ_ERR_FORMAT, "%s: %zu token(s) are not enough for one sequence", abs_of(path, &abs),
                          n_ids);
            goto done;
        }
        if (!(ds = calloc(1, sizeof *ds))) {
            s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
            goto done;
        }
        ncp = n_ids;
        ds->n_outputs = nmz_bpe_size(o.bpe);
        o.items = 0; /* items are characters' (a BPE text is running text) */
        goto windows;
    }
    /* one extra slot: items mode prepends '\n' */
    s = nmz_utf8_decode(bytes, nbytes, &cps, &ncp, &bad);
    free(bytes);
    if (s != NMZ_OK) return s;
    {
        uint32_t *bigger = realloc(cps, (ncp + 2) * sizeof *cps);
        if (!bigger) {
            free(cps);
            return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        }
        cps = bigger;
        if (o.items) { /* shift by one so normalise() can write the leading '\n' */
            memmove(cps + 1, cps, ncp * sizeof *cps);
            cps[0] = 0xFEFF; /* skipped like a BOM */
            ncp++;
        }
    }
    {
        unsigned flags = o.vocab ? o.vocab->normalize : o.normalize;
        size_t before = ncp;
        ncp = nmz_text_normalize(cps, ncp, flags);
        removed = before - ncp;
    }
    if (o.items && !(lines = item_lines(cps, ncp, &n_lines))) {
        s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        goto done;
    }
    ncp = normalise(cps, ncp, o.items);
    if (ncp < 2 || (o.items && ncp < 3)) {
        s = nmz__fail(NMZ_ERR_FORMAT, "%s: %zu character(s) are not enough for one sequence",
                      abs_of(path, &abs), ncp);
        goto done;
    }
    ds = calloc(1, sizeof *ds);
    if (!ds) {
        s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        goto done;
    }
    if (o.vocab) {
        if ((s = nmz_vocab_copy(&ds->vocab, o.vocab)) != NMZ_OK) goto done;
    } else {
        if ((s = nmz_vocab_build(&ds->vocab, cps, ncp)) != NMZ_OK) goto done;
        ds->vocab->normalize = o.normalize & NMZ_TEXT_NORMALIZE_ALL;
    }
    ds->vocab->items = o.items;
    ids = malloc(ncp * sizeof *ids);
    if (!ids) {
        s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        goto done;
    }
    for (i = 0; i < ncp; i++) {
        ids[i] = nmz_vocab_index(ds->vocab, cps[i]);
        if (ids[i] < 0) {
            char u[5];
            size_t line = 1, col = 1, j;
            for (j = o.items ? 1 : 0; j < i; j++) { /* its place in the file: items start with a '\n' of their own */
                if (cps[j] == '\n') {
                    line++;
                    col = 1;
                } else {
                    col++;
                }
            }
            nmz_utf8_encode(cps[i], u);
            s = nmz__fail(NMZ_ERR_FORMAT, "%s, line %zu, column %zu: character '%s' (U+%04X) is not in the model's vocabulary",
                          abs_of(path, &abs), line, col, u, (unsigned)cps[i]);
            goto done;
        }
    }
    if (o.vocab) { /* counts describe this text */
        memset(ds->vocab->counts, 0, (size_t)ds->vocab->size * sizeof *ds->vocab->counts);
        for (i = 0; i < ncp; i++) ds->vocab->counts[ids[i]]++;
    }
    ds->n_outputs = ds->vocab->size;
windows:
    ds->n_tokens = ncp;
    ds->invalid_utf8 = bad;
    ds->n_removed = removed;
    if (o.items) { /* every item its own sequence: "\n" + item predicts item + "\n" */
        size_t a = 0, b, k = 0, longest = 0;
        n_seq = 0;
        for (i = 1; i < ncp; i++) n_seq += cps[i] == '\n';
        if (!(sq = malloc((n_seq ? n_seq : 1) * sizeof *sq))) {
            s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
            goto done;
        }
        for (b = 1; b < ncp; b++) {
            if (cps[b] != '\n') continue;
            sq[k].ids = ids + a;
            sq[k].n = b - a + 1;
            sq[k].first = 0;
            if (o.max_len > 0 && sq[k].n - 1 > (size_t)o.max_len) {
                s = nmz__fail(NMZ_ERR_FORMAT,
                              "%s, line %zu: %zu characters, longer than the model's context window of %" PRId64 " (with the "
                              "line's start and end)",
                              abs_of(path, &abs), k < n_lines ? lines[k] : k + 1, sq[k].n - 2, o.max_len);
                goto done;
            }
            if (sq[k].n - 1 > longest) longest = sq[k].n - 1;
            k++;
            a = b;
        }
        ds->items = 1;
        s = build_rows(ds, sq, k, longest, NULL, 0, 0);
        goto done;
    }
    /* running text: windows of seq_len; the last, shorter piece too, its padding not counted */
    n_seq = (ncp - 1 + (size_t)o.seq_len - 1) / (size_t)o.seq_len;
    if (!(sq = malloc(n_seq * sizeof *sq))) {
        s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        goto done;
    }
    for (i = 0; i < n_seq; i++) {
        size_t at = i * (size_t)o.seq_len, left = ncp - at;
        sq[i].ids = ids + at;
        sq[i].n = left < (size_t)o.seq_len + 1 ? left : (size_t)o.seq_len + 1;
        sq[i].first = 0;
    }
    s = build_rows(ds, sq, n_seq, (size_t)o.seq_len, NULL, 0, 0);
done:
    free(abs);
    free(cps);
    free(ids);
    free(sq);
    free(lines);
    if (s == NMZ_OK)
        *out = ds;
    else
        nmz_dataset_free(ds);
    return s;
}

/* ------------------------------------------------ CSV rows */

typedef struct csv_field {
    size_t at, len; /* in the unquoted text buffer */
} csv_field;

typedef struct csv_doc {
    char *text;       /* every field, unquoted, one after the other */
    csv_field *f;     /* all the fields, record after record */
    size_t *rec;      /* record r: fields rec[r] .. rec[r + 1] */
    int64_t *line;    /* the line each record starts on */
    size_t n_rec, n_f;
} csv_doc;

static void csv_free(csv_doc *d) {
    free(d->text);
    free(d->f);
    free(d->rec);
    free(d->line);
    memset(d, 0, sizeof *d);
}

static int csv_push(void **p, size_t *cap, size_t n, size_t size) {
    if (n < *cap) return 1;
    {
        size_t c = *cap ? *cap * 2 : 64;
        void *q = realloc(*p, c * size);
        if (!q) return 0;
        *p = q;
        *cap = c;
    }
    return 1;
}

/* RFC 4180: fields split by ',', a record by a line end; a quoted field may hold commas, line ends and "" */
static nmz_status csv_parse(const char *b, size_t n, csv_doc *d, const char *path) {
    size_t i = 0, k = 0, cap_f = 0, cap_r = 0, cap_l = 0;
    int64_t line = 1;
    memset(d, 0, sizeof *d);
    if (n >= 3 && (unsigned char)b[0] == 0xEF && (unsigned char)b[1] == 0xBB && (unsigned char)b[2] == 0xBF) i = 3;
    if (!(d->text = malloc(n + 1))) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    while (i < n) {
        int more = 1;
        if (!csv_push((void **)&d->rec, &cap_r, d->n_rec + 1, sizeof *d->rec) ||
            !csv_push((void **)&d->line, &cap_l, d->n_rec, sizeof *d->line))
            goto nomem;
        d->rec[d->n_rec] = d->n_f;
        d->line[d->n_rec] = line;
        d->n_rec++;
        while (more) { /* one field */
            size_t at = k;
            if (!csv_push((void **)&d->f, &cap_f, d->n_f, sizeof *d->f)) goto nomem;
            if (i < n && b[i] == '"') {
                int64_t open = line;
                i++;
                for (;;) {
                    if (i >= n) {
                        char *abs = NULL;
                        nmz_status s = nmz__fail(NMZ_ERR_FORMAT, "%s, line %" PRId64 ": a quoted field is not closed",
                                                 abs_of(path, &abs), open);
                        free(abs);
                        csv_free(d);
                        return s;
                    }
                    if (b[i] == '"') {
                        if (i + 1 < n && b[i + 1] == '"') {
                            d->text[k++] = '"';
                            i += 2;
                            continue;
                        }
                        i++;
                        break;
                    }
                    if (b[i] == '\r') { /* CR LF and CR in a field: LF */
                        i += i + 1 < n && b[i + 1] == '\n' ? 2 : 1;
                        d->text[k++] = '\n';
                        line++;
                        continue;
                    }
                    if (b[i] == '\n') line++;
                    d->text[k++] = b[i++];
                }
                while (i < n && b[i] != ',' && b[i] != '\n' && b[i] != '\r') i++; /* after the quote: ignored */
            } else {
                while (i < n && b[i] != ',' && b[i] != '\n' && b[i] != '\r') d->text[k++] = b[i++];
            }
            d->f[d->n_f].at = at;
            d->f[d->n_f].len = k - at;
            d->n_f++;
            if (i < n && b[i] == ',') {
                i++;
            } else {
                if (i < n && b[i] == '\r') i++;
                if (i < n && b[i] == '\n') i++;
                line++;
                more = 0;
            }
        }
    }
    if (!csv_push((void **)&d->rec, &cap_r, d->n_rec + 1, sizeof *d->rec)) goto nomem;
    d->rec[d->n_rec] = d->n_f;
    d->text[k] = '\0';
    return NMZ_OK;
nomem:
    csv_free(d);
    return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
}

/* room for `need` ints in *ids */
static int ids_room(int **ids, size_t *cap, size_t need) {
    size_t c = *cap ? *cap : 256;
    int *q;
    if (need <= *cap) return 1;
    while (c < need) c *= 2;
    if (!(q = realloc(*ids, c * sizeof *q))) return 0;
    *ids = q;
    *cap = c;
    return 1;
}

/* a field's characters (normalised as the vocabulary says; without a vocabulary, the code points) or BPE
 * tokens, appended to *ids. NMZ_ERR_FORMAT with *bad_cp: a character the vocabulary does not have */
static nmz_status field_ids(const csv_doc *d, const csv_field *f, const nmz_text_opts *o, const nmz_vocab *v,
                            int **ids, size_t *n, size_t *cap, uint32_t *bad_cp, size_t *bad_utf8) {
    size_t j;
    if (o->bpe) {
        int *t = NULL;
        size_t nt = 0;
        nmz_status s = nmz_bpe_encode(o->bpe, d->text + f->at, f->len, 1, &t, &nt);
        if (s != NMZ_OK) return s;
        if (!ids_room(ids, cap, *n + nt)) {
            free(t);
            return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        }
        for (j = 0; j < nt; j++) (*ids)[(*n)++] = t[j];
        free(t);
        return NMZ_OK;
    } else {
        uint32_t *c = NULL;
        size_t nc = 0, bad = 0;
        nmz_status s = nmz_utf8_decode(d->text + f->at, f->len, &c, &nc, &bad);
        if (s != NMZ_OK) return s;
        *bad_utf8 += bad;
        nc = nmz_text_normalize(c, nc, v ? v->normalize : o->normalize);
        if (!ids_room(ids, cap, *n + nc)) {
            free(c);
            return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        }
        for (j = 0; j < nc; j++) {
            int id = v ? nmz_vocab_index(v, c[j]) : (int)c[j];
            if (id < 0) {
                *bad_cp = c[j];
                free(c);
                return NMZ_ERR_FORMAT;
            }
            (*ids)[(*n)++] = id;
        }
        free(c);
        return NMZ_OK;
    }
}

static int64_t column_of(const csv_doc *d, const char *name) {
    size_t j, nl = strlen(name);
    for (j = d->rec[0]; j < d->rec[1]; j++) {
        const char *t = d->text + d->f[j].at;
        size_t len = d->f[j].len;
        while (len && (*t == ' ' || *t == '\t')) t++, len--;
        while (len && (t[len - 1] == ' ' || t[len - 1] == '\t')) len--;
        if (len == nl && !memcmp(t, name, nl)) return (int64_t)(j - d->rec[0]);
    }
    return -1;
}

/* the end of a text (a caption starts and ends with it): '\n', or a tokenizer's first special token; in ids as
 * field_ids writes them (a code point without a vocabulary). -1: the model has none */
static int text_end_id(const nmz_text_opts *o, const nmz_vocab *v) {
    if (o->bpe) return nmz_bpe_special_count(o->bpe) > 0 ? nmz_bpe_special_id(o->bpe, 0) : -1;
    return v ? nmz_vocab_index(v, '\n') : '\n';
}

/* nmz_image_path's file, malloc'd whatever its length (NULL with the error set) */
static char *image_path_dup(const char *csv, const char *value) {
    size_t d = 0, i, vl;
    char *out;
    if (!*value) return nmz__fail(NMZ_ERR_FORMAT, "an empty image path"), NULL;
    if (!strncmp(value, "data:", 5))
        return nmz__fail(NMZ_ERR_UNSUPPORTED, "a data: URI: not read yet (give the image's file path)"), NULL;
    for (i = 0; csv[i]; i++)
        if (csv[i] == '/' || csv[i] == '\\') d = i + 1;
    if (value[0] == '/' || value[0] == '\\' || (value[0] && value[1] == ':')) d = 0; /* absolute */
    vl = strlen(value);
    if (!(out = malloc(d + vl + 1))) return nmz__fail(NMZ_ERR_NOMEM, "out of memory"), NULL;
    memcpy(out, csv, d);
    memcpy(out + d, value, vl + 1);
    return out;
}

nmz_status nmz_image_path(const char *csv, const char *value, char *out, size_t n) {
    char *p;
    size_t len;
    if (!csv || !value || !out) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    if (!(p = image_path_dup(csv, value))) return nmz__last_status();
    len = strlen(p);
    if (len + 1 > n) { /* the caller's buffer: refused, never cut */
        free(p);
        return nmz__fail(NMZ_ERR_ARG, "the image path is %zu bytes, longer than the %zu given for it: %s", len, n, value);
    }
    memcpy(out, p, len + 1);
    free(p);
    return NMZ_OK;
}

/* opts->image_file's answer, whole: its path and its reason in buffers of n bytes; a path or a reason that fills
 * its buffer may have been cut, so the call is made again with twice the room. 0: *file (malloc'd) */
static int image_file_dup(const nmz_text_opts *o, const char *value, char **file, char **err) {
    size_t n = 4096 + strlen(value);
    *file = *err = NULL;
    for (;;) {
        char *f = malloc(n), *e = malloc(n);
        int r;
        if (!f || !e) {
            free(f);
            free(e);
            return -1;
        }
        f[0] = e[0] = '\0';
        r = o->image_file(value, f, n, e, n, o->image_user);
        if (memchr(r ? e : f, '\0', n - 1) || n > SIZE_MAX / 2) { /* shorter than the buffer: whole */
            if (r) {
                free(f);
                *err = e;
                return 1;
            }
            free(e);
            *file = f;
            return 0;
        }
        free(f);
        free(e);
        n *= 2;
    }
}

/* row r's image into px (C·H·W floats): its file as opts->image_file or nmz_image_path finds it */
static nmz_status row_image(const nmz_text_opts *o, const char *path, const char *abs, size_t row, int64_t line,
                            const char *value, float *px) {
    char *file = NULL, *err = NULL;
    nmz_status s;
    if (o->image_file) {
        int r = image_file_dup(o, value, &file, &err);
        if (r < 0) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        if (r) {
            s = nmz__fail(NMZ_ERR_FORMAT, "%s, row %zu (line %" PRId64 "): %s", abs, row, line, err);
            free(err);
            return s;
        }
    } else if (!(file = image_path_dup(path, value))) {
        return nmz__fail(NMZ_ERR_FORMAT, "%s, row %zu (line %" PRId64 "): %s", abs, row, line, nmz_last_error());
    }
    s = nmz_image_load(file, o->image[0], o->image[1], o->image[2], o->image_resize, px);
    free(file);
    if (s == NMZ_OK) return s;
    return nmz__fail(s, "%s, row %zu (line %" PRId64 "), image '%s': %s", abs, row, line, value, nmz_last_error());
}

nmz_status nmz_dataset_load_images(nmz_dataset **out, const char *path, const nmz_text_opts *opts) {
    nmz_text_opts o = opts ? *opts : nmz_text_defaults();
    const size_t npx = nmz__mul_sat(nmz__mul_sat((size_t)(o.image[0] > 0 ? o.image[0] : 0), (size_t)o.image[1]), (size_t)o.image[2]);
    const char *in_name = o.input_column && *o.input_column ? o.input_column : "image";
    char *bytes = NULL, *abs_keep = NULL;
    const char *abs;
    size_t nbytes = 0, r, n_rows = 0;
    float *px = NULL;
    nmz_dataset *ds = NULL;
    csv_doc d;
    nmz_status s;
    int64_t ci;
    if (!out || !path) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    *out = NULL;
    if (!npx) return nmz__fail(NMZ_ERR_ARG, "nmz_dataset_load_images: opts->image gives the images' C x H x W");
    if ((s = read_file(path, &bytes, &nbytes)) != NMZ_OK) return s;
    s = csv_parse(bytes, nbytes, &d, path);
    free(bytes);
    if (s != NMZ_OK) return s;
    abs = abs_of(path, &abs_keep);
    if (d.n_rec < 2 || (ci = column_of(&d, in_name)) < 0) {
        s = nmz__fail(NMZ_ERR_FORMAT, d.n_rec < 2 ? "%s: a header and at least one row are needed"
                                                  : "%s: no column '%s' (an image model's CSV names its PNG files in it)",
                      abs, in_name);
        csv_free(&d);
        free(abs_keep);
        return s;
    }
    if ((s = nmz__dataset_memory_check(2 * d.n_rec, npx, 0)) != NMZ_OK || !(px = malloc(d.n_rec * npx * sizeof *px))) {
        csv_free(&d);
        free(abs_keep);
        return s != NMZ_OK ? s : nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    }
    for (r = 1; r < d.n_rec; r++) {
        size_t nf = d.rec[r + 1] - d.rec[r];
        const csv_field *fi;
        char *value;
        if (nf == 1 && d.f[d.rec[r]].len == 0) continue; /* an empty line */
        if ((size_t)ci >= nf || !(fi = &d.f[d.rec[r] + (size_t)ci])->len) {
            s = nmz__fail(NMZ_ERR_FORMAT, "%s, row %zu (line %" PRId64 "): no %s", abs, n_rows + 1, d.line[r], in_name);
            goto done;
        }
        if (!(value = field_dup(d.text + fi->at, fi->len))) {
            s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
            goto done;
        }
        s = row_image(&o, path, abs, n_rows + 1, d.line[r], value, px + n_rows * npx);
        free(value);
        if (s != NMZ_OK) goto done;
        n_rows++;
    }
    if (!n_rows) {
        s = nmz__fail(NMZ_ERR_FORMAT, "%s: no rows", abs);
        goto done;
    }
    if (!(ds = calloc(1, sizeof *ds)) || !(ds->y = malloc(n_rows * npx * sizeof *ds->y))) {
        s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        goto done;
    }
    memcpy(ds->y, px, n_rows * npx * sizeof *px); /* the targets: the images as they are */
    ds->x = px;
    px = NULL;
    ds->n_samples = (int64_t)n_rows;
    ds->n_inputs = ds->n_outputs = (int64_t)npx;
    ds->sample_rank = 3;
    memcpy(ds->sample_shape, o.image, sizeof o.image);
    *out = ds;
    ds = NULL;
done:
    nmz_dataset_free(ds);
    free(px);
    csv_free(&d);
    free(abs_keep);
    return s;
}

/* a diffusion model's rows: the join's inputs in its order (the text's ids padded with its end, the image, the
 * timestep's values, made as the row is read), the image as the targets */
static nmz_status diffusion_rows(nmz_dataset *ds, const seqref *sq, size_t ns, const float *px, size_t npx,
                                 const nmz_net *net, uint64_t seed) {
    nmz__diff_layout ly;
    size_t i, k, w;
    nmz_status s;
    if ((s = nmz__diffusion_layout(net, &ly)) != NMZ_OK) return s;
    if ((size_t)ly.npx != npx) return nmz__fail(NMZ_ERR_SHAPE, "the images are not the model's");
    w = (size_t)ly.text_len + npx + NMZ_TIMESTEP_FEATURES;
    if (nmz__dataset_memory_check(ns, w, npx) != NMZ_OK) return nmz__last_status();
    ds->n_samples = (int64_t)ns;
    ds->n_inputs = (int64_t)w;
    ds->n_outputs = (int64_t)npx;
    ds->time_steps = nmz__layer_out_steps(nmz_net_layer((nmz_net *)net, 0), 1, (int64_t)w, 0); /* the join's positions */
    ds->sample_rank = 1;
    ds->sample_shape[0] = (int64_t)w;
    ds->x = calloc((ns ? ns : 1) * w, sizeof(float));
    ds->y = malloc((ns ? ns : 1) * npx * sizeof(float));
    if (!ds->x || !ds->y) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    for (i = 0; i < ns; i++) {
        float *x = ds->x + i * w;
        for (k = 0; k < (size_t)ly.text_len; k++) x[ly.text_at + k] = k < sq[i].n ? (float)sq[i].ids[k] : (float)ly.end;
        memcpy(x + ly.img_at, px + i * npx, npx * sizeof(float));
        memcpy(ds->y + i * npx, px + i * npx, npx * sizeof(float));
    }
    return nmz__diffusion_attach(ds, net, seed);
}

/* the CSV of a join model (diff NULL), or of a diffusion model's (its rows from seed) */
static nmz_status load_text_csv(nmz_dataset **out, const char *path, const nmz_text_opts *opts, const nmz_net *diff,
                                uint64_t seed) {
    nmz_text_opts o = opts ? *opts : nmz_text_defaults();
    const int img = o.image[0] > 0;
    const size_t npx = img ? nmz__mul_sat(nmz__mul_sat((size_t)o.image[0], (size_t)o.image[1]), (size_t)o.image[2]) : 0;
    const char *in_name = o.input_column && *o.input_column ? o.input_column : img ? "image" : "input";
    const char *out_name = o.output_column && *o.output_column ? o.output_column : img ? "text" : "output";
    char *bytes = NULL, *abs_keep = NULL;
    const char *abs;
    size_t nbytes = 0, r, n_ids = 0, cap = 0, bad_utf8 = 0, longest = 0, n_rows = 0;
    size_t *start = NULL, *in_len = NULL;
    int64_t *row_line = NULL;
    int *ids = NULL, end = -1;
    int64_t ci, co;
    float *px = NULL;
    nmz_vocab *v = NULL;
    nmz_dataset *ds = NULL;
    seqref *sq = NULL;
    csv_doc d;
    nmz_status s;
    if (!out || !path) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    *out = NULL;
    if ((s = read_file(path, &bytes, &nbytes)) != NMZ_OK) return s;
    s = csv_parse(bytes, nbytes, &d, path);
    free(bytes);
    if (s != NMZ_OK) return s;
    abs = abs_of(path, &abs_keep);
    if (d.n_rec < 2) {
        csv_free(&d);
        s = nmz__fail(NMZ_ERR_FORMAT, "%s: a header and at least one row are needed", abs);
        free(abs_keep);
        return s;
    }
    ci = column_of(&d, in_name);
    co = column_of(&d, out_name);
    if (ci < 0 || co < 0) {
        nmz__sb cols = {0};
        size_t j;
        for (j = d.rec[0]; j < d.rec[1]; j++) /* every column, whole */
            if (nmz__sb_add(&cols, "%s", j > d.rec[0] ? ", " : "") >= 0) /* (the name at any length: no int precision) */
                nmz__sb_addn(&cols, d.text + d.f[j].at, d.f[j].len);
        s = cols.oom ? nmz__fail(NMZ_ERR_NOMEM, "out of memory")
                     : nmz__fail(NMZ_ERR_FORMAT, "%s: no column '%s' (its columns: %s)%s", abs, ci < 0 ? in_name : out_name,
                                 nmz__sb_str(&cols),
                                 img ? "; an image model's CSV has an image column (the files) and a text column" : "");
        nmz__sb_free(&cols);
        csv_free(&d);
        free(abs_keep);
        return s;
    }
    if (o.vocab) {
        if ((s = nmz_vocab_copy(&v, o.vocab)) != NMZ_OK) goto done;
    }
    if (img && (end = text_end_id(&o, v)) < 0) {
        s = nmz__fail(NMZ_ERR_FORMAT, "%s: the model's %s, which ends every text", abs,
                      o.bpe ? "tokenizer has no <|endoftext|>" : "vocabulary has no newline");
        goto done;
    }
    start = malloc(d.n_rec * sizeof *start);
    in_len = malloc(d.n_rec * sizeof *in_len);
    row_line = malloc(d.n_rec * sizeof *row_line);
    if (img && (nmz__dataset_memory_check(d.n_rec, npx, 0) != NMZ_OK || !(px = malloc(d.n_rec * npx * sizeof *px)))) {
        s = nmz__last_status() != NMZ_OK ? nmz__last_status() : nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        goto done;
    }
    if (!start || !in_len || !row_line) {
        s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        goto done;
    }
    for (r = 1; r < d.n_rec; r++) { /* the rows: input + output (an image's text: end + text + end) in ids */
        size_t nf = d.rec[r + 1] - d.rec[r], a = n_ids;
        uint32_t bad_cp = 0;
        const csv_field *fi, *fo;
        if (nf == 1 && d.f[d.rec[r]].len == 0) continue; /* an empty line */
        if ((size_t)ci >= nf || (size_t)co >= nf) {
            s = nmz__fail(NMZ_ERR_FORMAT, "%s, row %zu (line %" PRId64 "): %zu field(s); the header has %zu", abs, n_rows + 1,
                          d.line[r], nf, d.rec[1] - d.rec[0]);
            goto done;
        }
        fi = &d.f[d.rec[r] + (size_t)ci];
        fo = &d.f[d.rec[r] + (size_t)co];
        if (!fi->len || !fo->len) {
            s = nmz__fail(NMZ_ERR_FORMAT, "%s, row %zu (line %" PRId64 "): the %s is empty", abs, n_rows + 1, d.line[r],
                          !fi->len ? in_name : out_name);
            goto done;
        }
        if (img) {
            char *value = field_dup(d.text + fi->at, fi->len);
            if (!value) {
                s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
                goto done;
            }
            s = row_image(&o, path, abs, n_rows + 1, d.line[r], value, px + n_rows * npx);
            free(value);
            if (s != NMZ_OK) goto done;
            if (!ids_room(&ids, &cap, n_ids + 1)) {
                s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
                goto done;
            }
            ids[n_ids++] = end;
            in_len[n_rows] = 1;
            if ((s = field_ids(&d, fo, &o, v, &ids, &n_ids, &cap, &bad_cp, &bad_utf8)) == NMZ_OK) {
                if (ids_room(&ids, &cap, n_ids + 1)) ids[n_ids++] = end;
                else s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
            }
        } else if ((s = field_ids(&d, fi, &o, v, &ids, &n_ids, &cap, &bad_cp, &bad_utf8)) == NMZ_OK) {
            in_len[n_rows] = n_ids - a;
            s = field_ids(&d, fo, &o, v, &ids, &n_ids, &cap, &bad_cp, &bad_utf8);
        }
        if (s == NMZ_ERR_FORMAT && bad_cp) {
            char u[5];
            nmz_utf8_encode(bad_cp, u);
            s = nmz__fail(NMZ_ERR_FORMAT, "%s, row %zu (line %" PRId64 "): character '%s' (U+%04X) is not in the model's vocabulary",
                          abs, n_rows + 1, d.line[r], u, (unsigned)bad_cp);
        }
        if (s != NMZ_OK) goto done;
        if (o.max_len > 0 && n_ids - a - 1 > (size_t)o.max_len) {
            s = nmz__fail(NMZ_ERR_FORMAT,
                          diff ? "%s, row %zu (line %" PRId64 "): the text is %zu %s with its start and end, longer than the "
                                 "model's text length of %" PRId64
                          : img ? "%s, row %zu (line %" PRId64 "): the text is %zu %s with its start and end, longer than the "
                                  "model's text length of %" PRId64 " (+1)"
                                : "%s, row %zu (line %" PRId64 "): input + output are %zu %s, longer than the model's context "
                                  "window of %" PRId64 " (+1)",
                          abs, n_rows + 1, d.line[r], n_ids - a, o.bpe ? "tokens" : "characters", o.max_len + !!diff);
            goto done;
        }
        if (n_ids - a - 1 > longest) longest = n_ids - a - 1;
        start[n_rows] = a;
        row_line[n_rows] = d.line[r];
        n_rows++;
    }
    if (!n_rows) {
        s = nmz__fail(NMZ_ERR_FORMAT, "%s: no rows", abs);
        goto done;
    }
    if (!(ds = calloc(1, sizeof *ds))) {
        s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        goto done;
    }
    if (o.bpe) {
        ds->n_outputs = nmz_bpe_size(o.bpe);
    } else {
        size_t j;
        if (!v) { /* no vocabulary given: the rows' characters (ids hold their code points) */
            uint32_t *c = malloc((n_ids ? n_ids : 1) * sizeof *c);
            if (!c) {
                s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
                goto done;
            }
            for (j = 0; j < n_ids; j++) c[j] = (uint32_t)ids[j];
            s = nmz_vocab_build(&v, c, n_ids);
            free(c);
            if (s != NMZ_OK) goto done;
            v->normalize = o.normalize & NMZ_TEXT_NORMALIZE_ALL;
            for (j = 0; j < n_ids; j++) ids[j] = nmz_vocab_index(v, (uint32_t)ids[j]);
        } else { /* counts describe these rows */
            memset(v->counts, 0, (size_t)v->size * sizeof *v->counts);
            for (j = 0; j < n_ids; j++) v->counts[ids[j]]++;
        }
        v->items = 0;
        ds->vocab = v;
        v = NULL;
        ds->n_outputs = ds->vocab->size;
    }
    if (!(sq = malloc(n_rows * sizeof *sq))) {
        s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        goto done;
    }
    for (r = 0; r < n_rows; r++) {
        size_t stop = r + 1 < n_rows ? start[r + 1] : n_ids;
        sq[r].ids = ids + start[r];
        sq[r].n = stop - start[r];
        sq[r].first = in_len[r] - 1; /* the target of the input's last character is the output's first */
    }
    ds->n_tokens = n_ids;
    ds->invalid_utf8 = bad_utf8;
    ds->items = 1;
    s = diff ? diffusion_rows(ds, sq, n_rows, px, npx, diff, seed)
             : build_rows(ds, sq, n_rows, longest, px, (int64_t)npx, img ? o.image_steps : 0);
done:
    csv_free(&d);
    free(abs_keep);
    nmz_vocab_free(v);
    free(ids);
    free(start);
    free(in_len);
    free(row_line);
    free(sq);
    free(px);
    if (s == NMZ_OK)
        *out = ds;
    else
        nmz_dataset_free(ds);
    return s;
}

nmz_status nmz_dataset_load_text_csv(nmz_dataset **out, const char *path, const nmz_text_opts *opts) {
    return load_text_csv(out, path, opts, NULL, 0);
}

nmz_status nmz_dataset_load_diffusion(nmz_dataset **out, const char *path, const nmz_net *net,
                                      const nmz_text_opts *opts, uint64_t seed) {
    nmz_text_opts o = opts ? *opts : nmz_text_defaults();
    nmz__diff_layout ly;
    nmz_status s;
    if (!out || !path || !net) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    *out = NULL;
    if (!nmz_net_diffusion(net, NULL)) return nmz__fail(NMZ_ERR_ARG, "nmz_dataset_load_diffusion: the model is not a diffusion model");
    if ((s = nmz__diffusion_layout(net, &ly)) != NMZ_OK) return s;
    o.vocab = nmz_net_vocab(net);
    o.bpe = nmz_net_tokenizer(net);
    o.image[0] = ly.C;
    o.image[1] = ly.H;
    o.image[2] = ly.W;
    o.image_steps = 0;
    o.max_len = ly.text_len - 1; /* (the end, the text and its end: every id a position) */
    o.items = 0;
    return load_text_csv(out, path, &o, net, seed);
}

/* ------------------------------------------------ a CSV's column */

void nmz_strings_free(char **v, size_t n) {
    size_t i;
    for (i = 0; v && i < n; i++) free(v[i]);
    free(v);
}

/* the parsed CSV and its column's index; the records that are rows (not empty lines) */
static nmz_status column_doc(const char *path, const char *name, csv_doc *d, int64_t *col) {
    char *bytes = NULL, *abs = NULL;
    size_t n = 0;
    nmz_status s;
    if (!path || !name) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    if ((s = read_file(path, &bytes, &n)) != NMZ_OK) return s;
    s = csv_parse(bytes, n, d, path);
    free(bytes);
    if (s != NMZ_OK) return s;
    if (d->n_rec < 1 || (*col = column_of(d, name)) < 0) {
        csv_free(d);
        s = nmz__fail(NMZ_ERR_FORMAT, "%s: no column '%s'", abs_of(path, &abs), name);
        free(abs);
        return s;
    }
    return NMZ_OK;
}

static int is_row(const csv_doc *d, size_t r) { return !(d->rec[r + 1] - d->rec[r] == 1 && d->f[d->rec[r]].len == 0); }

nmz_status nmz_csv_column(const char *path, const char *name, char ***values, size_t *n) {
    csv_doc d;
    int64_t col;
    size_t r, k = 0;
    nmz_status s;
    if (!values || !n) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    *values = NULL;
    *n = 0;
    if ((s = column_doc(path, name, &d, &col)) != NMZ_OK) return s;
    if (!(*values = calloc(d.n_rec ? d.n_rec : 1, sizeof **values))) {
        csv_free(&d);
        return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    }
    for (r = 1; r < d.n_rec; r++) {
        const csv_field *f;
        if (!is_row(&d, r)) continue;
        f = d.rec[r] + (size_t)col < d.rec[r + 1] ? &d.f[d.rec[r] + (size_t)col] : NULL;
        if (!((*values)[k] = malloc(f ? f->len + 1 : 1))) {
            nmz_strings_free(*values, k);
            *values = NULL;
            csv_free(&d);
            return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        }
        if (f) memcpy((*values)[k], d.text + f->at, f->len);
        (*values)[k++][f ? f->len : 0] = '\0';
    }
    *n = k;
    csv_free(&d);
    return NMZ_OK;
}

/* room for `more` bytes in *o */
static int room(char **o, size_t n, size_t *cap, size_t more) {
    char *p;
    size_t c;
    if (n + more <= *cap) return 1;
    c = (n + more) * 2;
    if (!(p = realloc(*o, c))) return 0;
    *o = p;
    *cap = c;
    return 1;
}

/* a field as CSV writes it: quoted when it holds a comma, a quote or a line end */
static int put_field(char **o, size_t *n, size_t *cap, const char *t, size_t len) {
    size_t i;
    int q = 0;
    for (i = 0; i < len && !q; i++) q = t[i] == ',' || t[i] == '"' || t[i] == '\r' || t[i] == '\n'; /* (its len bytes) */
    if (!room(o, *n, cap, 2 * len + 3)) return 0;
    if (q) (*o)[(*n)++] = '"';
    for (i = 0; i < len; i++) {
        if (t[i] == '"') (*o)[(*n)++] = '"';
        (*o)[(*n)++] = t[i];
    }
    if (q) (*o)[(*n)++] = '"';
    return 1;
}

nmz_status nmz_csv_replace_column(const char *path, const char *name, const char *const *values, char **out,
                                  size_t *len) {
    csv_doc d;
    int64_t col;
    size_t r, j, k = 0, n = 0, cap = 0;
    char *o = NULL;
    nmz_status s;
    if (!values || !out || !len) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    *out = NULL;
    *len = 0;
    if ((s = column_doc(path, name, &d, &col)) != NMZ_OK) return s;
    for (r = 0; r < d.n_rec; r++) {
        if (r && !is_row(&d, r)) continue;
        for (j = d.rec[r]; j < d.rec[r + 1]; j++) {
            int mine = r && j - d.rec[r] == (size_t)col;
            const char *t = mine ? values[k] : d.text + d.f[j].at;
            if (!room(&o, n, &cap, 1)) goto nomem;
            if (j > d.rec[r]) o[n++] = ',';
            if (!put_field(&o, &n, &cap, t, mine ? strlen(t) : d.f[j].len)) goto nomem;
        }
        if (!room(&o, n, &cap, 1)) goto nomem;
        o[n++] = '\n';
        k += r > 0;
    }
    csv_free(&d);
    *out = o;
    *len = n;
    return NMZ_OK;
nomem:
    free(o);
    csv_free(&d);
    return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
}
