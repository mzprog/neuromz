/* text.c — UTF-8 decoding, character vocabularies and text datasets.
 *
 * Characters are Unicode code points, never bytes: "محمد" is 4 tokens
 * (8 bytes of UTF-8), "é" is one. Invalid UTF-8 never aborts a load; each
 * offending byte becomes U+FFFD and is counted, so the caller can report it. */
#include "internal.h"

#include <errno.h>
#include <stdlib.h>
#include <string.h>

/* ------------------------------------------------------------------ UTF-8 */

nmz_status nmz_utf8_decode(const char *str, size_t n, uint32_t **out, size_t *out_n, size_t *invalid) {
    const unsigned char *s = (const unsigned char *)str;
    uint32_t *cps;
    size_t i = 0, k = 0, bad = 0;
    if (!out || !out_n || (!str && n)) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    cps = malloc((n ? n : 1) * sizeof *cps); /* at most one code point per byte */
    if (!cps) return nmz__fail(NMZ_ERR_NOMEM, "out of memory decoding %zu bytes", n);
    while (i < n) {
        unsigned char c = s[i];
        uint32_t cp, min;
        int len, j, ok = 1;
        if (c < 0x80) {
            cps[k++] = c;
            i++;
            continue;
        } else if ((c & 0xE0) == 0xC0) {
            len = 2;
            cp = c & 0x1F;
            min = 0x80;
        } else if ((c & 0xF0) == 0xE0) {
            len = 3;
            cp = c & 0x0F;
            min = 0x800;
        } else if ((c & 0xF8) == 0xF0) {
            len = 4;
            cp = c & 0x07;
            min = 0x10000;
        } else {
            len = 0; /* stray continuation byte or 0xF8..0xFF */
            cp = 0;
            min = 0;
            ok = 0;
        }
        for (j = 1; ok && j < len; j++) {
            if (i + (size_t)j >= n || (s[i + j] & 0xC0) != 0x80) ok = 0; /* truncated */
            else cp = (cp << 6) | (s[i + j] & 0x3F);
        }
        if (ok && (cp < min || cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF))) ok = 0; /* overlong/surrogate */
        if (ok) {
            cps[k++] = cp;
            i += (size_t)len;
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

static nmz_status build_rows(nmz_dataset *ds, const seqref *sq, size_t ns, int T) {
    size_t i, t;
    if (ns > 100000000u) return nmz__fail(NMZ_ERR_FORMAT, "too many sequences");
    ds->n_samples = (int)ns;
    ds->n_inputs = T;
    ds->time_steps = T;
    ds->y_index = 1;
    ds->sample_rank = 1;
    ds->sample_shape[0] = T;
    ds->x = malloc((ns ? ns : 1) * (size_t)T * sizeof(float));
    ds->y = malloc((ns ? ns : 1) * (size_t)T * sizeof(float));
    if (!ds->x || !ds->y) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    ds->masked = 0;
    for (i = 0; i < ns; i++) {
        float *x = ds->x + i * (size_t)T, *y = ds->y + i * (size_t)T;
        size_t len = sq[i].n - 1; /* positions */
        for (t = 0; t < (size_t)T; t++) {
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
    char *bytes = NULL, abs[1100];
    size_t nbytes = 0, ncp = 0, bad = 0, i, n_seq, removed = 0, n_lines = 0, *lines = NULL;
    uint32_t *cps = NULL;
    int *ids = NULL;
    nmz_dataset *ds = NULL;
    seqref *sq = NULL;
    nmz_status s;
    if (!out || !path) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    *out = NULL;
    if (o.seq_len < 1 || o.seq_len > 100000) return nmz__fail(NMZ_ERR_ARG, "sequence length must be 1..100000");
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
            s = nmz__fail(NMZ_ERR_FORMAT, "%s: %zu token(s) are not enough for one sequence", nmz__abspath(path, abs, sizeof abs),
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
                      nmz__abspath(path, abs, sizeof abs), ncp);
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
                          nmz__abspath(path, abs, sizeof abs), line, col, u, (unsigned)cps[i]);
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
                              "%s, line %zu: %zu characters, longer than the model's context window of %d (with the "
                              "line's start and end)",
                              nmz__abspath(path, abs, sizeof abs), k < n_lines ? lines[k] : k + 1, sq[k].n - 2, o.max_len);
                goto done;
            }
            if (sq[k].n - 1 > longest) longest = sq[k].n - 1;
            k++;
            a = b;
        }
        ds->items = 1;
        s = build_rows(ds, sq, k, (int)longest);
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
    s = build_rows(ds, sq, n_seq, o.seq_len);
done:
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
    long *line;       /* the line each record starts on */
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
    long line = 1;
    char abs[1100];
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
                long open = line;
                i++;
                for (;;) {
                    if (i >= n) {
                        csv_free(d);
                        return nmz__fail(NMZ_ERR_FORMAT, "%s, line %ld: a quoted field is not closed",
                                         nmz__abspath(path, abs, sizeof abs), open);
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

static int column_of(const csv_doc *d, const char *name) {
    size_t j, nl = strlen(name);
    for (j = d->rec[0]; j < d->rec[1]; j++) {
        const char *t = d->text + d->f[j].at;
        size_t len = d->f[j].len;
        while (len && (*t == ' ' || *t == '\t')) t++, len--;
        while (len && (t[len - 1] == ' ' || t[len - 1] == '\t')) len--;
        if (len == nl && !memcmp(t, name, nl)) return (int)(j - d->rec[0]);
    }
    return -1;
}

nmz_status nmz_dataset_load_text_csv(nmz_dataset **out, const char *path, const nmz_text_opts *opts) {
    nmz_text_opts o = opts ? *opts : nmz_text_defaults();
    const char *in_name = o.input_column && *o.input_column ? o.input_column : "input";
    const char *out_name = o.output_column && *o.output_column ? o.output_column : "output";
    char *bytes = NULL, abs[1100];
    size_t nbytes = 0, r, n_ids = 0, cap = 0, bad_utf8 = 0, longest = 0, n_rows = 0;
    size_t *start = NULL, *in_len = NULL;
    long *row_line = NULL;
    int *ids = NULL, ci, co;
    nmz_vocab *v = NULL;
    nmz_dataset *ds = NULL;
    seqref *sq = NULL;
    csv_doc d;
    nmz_status s;
    if (!out || !path) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    *out = NULL;
    nmz__abspath(path, abs, sizeof abs);
    if ((s = read_file(path, &bytes, &nbytes)) != NMZ_OK) return s;
    s = csv_parse(bytes, nbytes, &d, path);
    free(bytes);
    if (s != NMZ_OK) return s;
    if (d.n_rec < 2) {
        csv_free(&d);
        return nmz__fail(NMZ_ERR_FORMAT, "%s: a header and at least one row are needed", abs);
    }
    ci = column_of(&d, in_name);
    co = column_of(&d, out_name);
    if (ci < 0 || co < 0) {
        char cols[400] = "";
        size_t j;
        for (j = d.rec[0]; j < d.rec[1] && strlen(cols) < sizeof cols - 80; j++)
            snprintf(cols + strlen(cols), sizeof cols - strlen(cols), "%s%.*s", j > d.rec[0] ? ", " : "",
                     (int)(d.f[j].len < 60 ? d.f[j].len : 60), d.text + d.f[j].at);
        s = nmz__fail(NMZ_ERR_FORMAT, "%s: no column '%s' (its columns: %s)", abs, ci < 0 ? in_name : out_name, cols);
        csv_free(&d);
        return s;
    }
    if (o.vocab) {
        if ((s = nmz_vocab_copy(&v, o.vocab)) != NMZ_OK) goto done;
    }
    start = malloc(d.n_rec * sizeof *start);
    in_len = malloc(d.n_rec * sizeof *in_len);
    row_line = malloc(d.n_rec * sizeof *row_line);
    if (!start || !in_len || !row_line) {
        s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        goto done;
    }
    for (r = 1; r < d.n_rec; r++) { /* the rows: input + output, one after the other in ids */
        size_t nf = d.rec[r + 1] - d.rec[r], a = n_ids;
        uint32_t bad_cp = 0;
        const csv_field *fi, *fo;
        if (nf == 1 && d.f[d.rec[r]].len == 0) continue; /* an empty line */
        if ((size_t)ci >= nf || (size_t)co >= nf) {
            s = nmz__fail(NMZ_ERR_FORMAT, "%s, row %zu (line %ld): %zu field(s); the header has %zu", abs, n_rows + 1,
                          d.line[r], nf, d.rec[1] - d.rec[0]);
            goto done;
        }
        fi = &d.f[d.rec[r] + (size_t)ci];
        fo = &d.f[d.rec[r] + (size_t)co];
        if (!fi->len || !fo->len) {
            s = nmz__fail(NMZ_ERR_FORMAT, "%s, row %zu (line %ld): the %s is empty", abs, n_rows + 1, d.line[r],
                          !fi->len ? in_name : out_name);
            goto done;
        }
        if ((s = field_ids(&d, fi, &o, v, &ids, &n_ids, &cap, &bad_cp, &bad_utf8)) == NMZ_OK) {
            in_len[n_rows] = n_ids - a;
            s = field_ids(&d, fo, &o, v, &ids, &n_ids, &cap, &bad_cp, &bad_utf8);
        }
        if (s == NMZ_ERR_FORMAT && bad_cp) {
            char u[5];
            nmz_utf8_encode(bad_cp, u);
            s = nmz__fail(NMZ_ERR_FORMAT, "%s, row %zu (line %ld): character '%s' (U+%04X) is not in the model's vocabulary",
                          abs, n_rows + 1, d.line[r], u, (unsigned)bad_cp);
        }
        if (s != NMZ_OK) goto done;
        if (o.max_len > 0 && n_ids - a - 1 > (size_t)o.max_len) {
            s = nmz__fail(NMZ_ERR_FORMAT,
                          "%s, row %zu (line %ld): input + output are %zu %s, longer than the model's context window of %d "
                          "(+1)",
                          abs, n_rows + 1, d.line[r], n_ids - a, o.bpe ? "tokens" : "characters", o.max_len);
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
        size_t end = r + 1 < n_rows ? start[r + 1] : n_ids;
        sq[r].ids = ids + start[r];
        sq[r].n = end - start[r];
        sq[r].first = in_len[r] - 1; /* the target of the input's last character is the output's first */
    }
    ds->n_tokens = n_ids;
    ds->invalid_utf8 = bad_utf8;
    ds->items = 1;
    s = build_rows(ds, sq, n_rows, (int)longest);
done:
    csv_free(&d);
    nmz_vocab_free(v);
    free(ids);
    free(start);
    free(in_len);
    free(row_line);
    free(sq);
    if (s == NMZ_OK)
        *out = ds;
    else
        nmz_dataset_free(ds);
    return s;
}
