/* safetensors.c — read Hugging Face's .safetensors files:
 * 8 bytes of little-endian u64 header length N, N bytes of JSON
 *     {"name": {"dtype": "F32", "shape": [768, 2304], "data_offsets": [a, b]},
 *      ..., "__metadata__": {...}}
 * then the tensors' bytes (offsets relative to the end of the header), each
 * row-major and little-endian. Tensors are read one at a time and converted
 * to float32: F32 as it is, F16 (IEEE half: subnormals, infinities and NaN
 * included) and BF16 (the top 16 bits of a float32) widened exactly. Pure C;
 * seeking past 2 GiB is the portability layer's (nmz__fseek64). */
#include "internal.h"

#include <errno.h>
#include <limits.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* the format's own bound on the header (safetensors' reference reader refuses a larger one): kept, it is the
 * spec's; the tensors in it are not counted, memory is the only bound */
#define ST_MAX_HEADER (100u * 1024u * 1024u)
/* nmz_safetensors_info's shape[8] (the public call): a tensor of more dimensions is read, its shape refused there */
#define ST_INFO_RANK 8

typedef struct st_tensor {
    char *name;
    char *dtype;
    int rank;
    int64_t *shape; /* rank of them */
    uint64_t begin, end;
    int oom; /* no memory for its shape */
} st_tensor;

struct nmz_safetensors {
    FILE *f;
    uint64_t data_start, file_size;
    int n;
    st_tensor *t;
};

static const char *skip_ws(const char *p, const char *e) {
    while (p < e && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) p++;
    return p;
}

/* a JSON string (p at the opening quote) into a malloc'd C string; escapes
 * \" \\ \/ \n \t \r \b \f and \uXXXX (BMP, as UTF-8) */
static const char *parse_string(const char *p, const char *e, char **out) {
    size_t cap = 32, n = 0;
    char *s;
    *out = NULL;
    if (p >= e || *p != '"') return NULL;
    p++;
    if (!(s = malloc(cap))) return NULL;
    while (p < e && *p != '"') {
        char c = *p++;
        char u[5];
        int nb = 1;
        if (c == '\\' && p < e) {
            char x = *p++;
            if (x == 'u' && p + 4 <= e) {
                unsigned v = 0;
                int k;
                for (k = 0; k < 4; k++) {
                    char h = p[k];
                    v = v * 16 + (unsigned)(h >= '0' && h <= '9' ? h - '0' : h >= 'a' && h <= 'f' ? h - 'a' + 10 : h >= 'A' && h <= 'F' ? h - 'A' + 10 : 0);
                }
                p += 4;
                nb = nmz_utf8_encode(v, u);
                if (nb == 0) u[0] = '?', nb = 1;
            } else {
                u[0] = x == 'n' ? '\n' : x == 't' ? '\t' : x == 'r' ? '\r' : x == 'b' ? '\b' : x == 'f' ? '\f' : x;
            }
        } else {
            u[0] = c;
        }
        if (n + (size_t)nb + 1 > cap) {
            char *q = realloc(s, cap *= 2);
            if (!q) {
                free(s);
                return NULL;
            }
            s = q;
        }
        memcpy(s + n, u, (size_t)nb);
        n += (size_t)nb;
    }
    if (p >= e) {
        free(s);
        return NULL;
    }
    s[n] = '\0';
    *out = s;
    return p + 1;
}

/* skip one JSON value (string, number, object, array, true/false/null) */
static const char *skip_value(const char *p, const char *e) {
    int depth = 0;
    p = skip_ws(p, e);
    if (p >= e) return NULL;
    if (*p == '"') {
        char *s = NULL;
        p = parse_string(p, e, &s);
        free(s);
        return p;
    }
    if (*p != '{' && *p != '[') {
        while (p < e && *p != ',' && *p != '}' && *p != ']') p++;
        return p;
    }
    for (; p < e; p++) {
        if (*p == '"') {
            char *s = NULL;
            if (!(p = parse_string(p, e, &s))) return NULL;
            free(s);
            p--;
        } else if (*p == '{' || *p == '[') {
            depth++;
        } else if (*p == '}' || *p == ']') {
            if (--depth == 0) return p + 1;
        }
    }
    return NULL;
}

static const char *parse_u64(const char *p, const char *e, uint64_t *v) {
    *v = 0;
    p = skip_ws(p, e);
    if (p >= e || *p < '0' || *p > '9') return NULL;
    while (p < e && *p >= '0' && *p <= '9') {
        if (*v > (UINT64_MAX - 9) / 10) return NULL;
        *v = *v * 10 + (uint64_t)(*p++ - '0');
    }
    return p;
}

/* {"dtype": ..., "shape": [...], "data_offsets": [a, b]} */
static const char *parse_tensor(const char *p, const char *e, st_tensor *t) {
    int have = 0;
    p = skip_ws(p, e);
    if (p >= e || *p != '{') return NULL;
    p++;
    for (;;) {
        char *key = NULL;
        p = skip_ws(p, e);
        if (p < e && *p == '}') return have == 7 ? p + 1 : NULL;
        if (!(p = parse_string(p, e, &key))) return NULL;
        p = skip_ws(p, e);
        if (p >= e || *p != ':') {
            free(key);
            return NULL;
        }
        p = skip_ws(p + 1, e);
        if (!strcmp(key, "dtype")) {
            char *v = NULL;
            p = parse_string(p, e, &v);
            if (p && v && !t->dtype) {
                t->dtype = v;
                v = NULL;
                have |= 1;
            }
            free(v);
        } else if (!strcmp(key, "shape") || !strcmp(key, "data_offsets")) {
            int is_shape = key[0] == 's', k = 0, cap = 0;
            uint64_t v;
            if (p >= e || *p != '[') p = NULL;
            else p++;
            while (p) {
                p = skip_ws(p, e);
                if (p < e && *p == ']') {
                    p++;
                    break;
                }
                if (!(p = parse_u64(p, e, &v))) break;
                if (is_shape) {
                    if (v > (uint64_t)INT64_MAX || k == INT_MAX || (have & 2)) {
                        p = NULL;
                        break;
                    }
                    if (k == cap) {
                        int c2 = cap ? (cap > INT_MAX / 2 ? INT_MAX : cap * 2) : 8;
                        int64_t *q = realloc(t->shape, (size_t)c2 * sizeof *q);
                        if (!q) {
                            t->oom = 1;
                            p = NULL;
                            break;
                        }
                        t->shape = q;
                        cap = c2;
                    }
                    t->shape[k] = (int64_t)v;
                } else if (k < 2) {
                    if (k == 0) t->begin = v;
                    else t->end = v;
                }
                k++;
                p = skip_ws(p, e);
                if (p < e && *p == ',') p++;
            }
            if (p) {
                if (is_shape) {
                    t->rank = k;
                    have |= 2;
                } else if (k == 2) {
                    have |= 4;
                }
            }
        } else {
            p = skip_value(p, e);
        }
        free(key);
        if (!p) return NULL;
        p = skip_ws(p, e);
        if (p < e && *p == ',') p++;
    }
}

void nmz_safetensors_close(nmz_safetensors *st) {
    int i;
    if (!st) return;
    if (st->f) fclose(st->f);
    for (i = 0; i < st->n; i++) {
        free(st->t[i].name);
        free(st->t[i].dtype);
        free(st->t[i].shape);
    }
    free(st->t);
    free(st);
}

static size_t dtype_size(const char *d) {
    if (!strcmp(d, "F32")) return 4;
    if (!strcmp(d, "F16") || !strcmp(d, "BF16")) return 2;
    return 0;
}

nmz_status nmz_safetensors_open(nmz_safetensors **out, const char *path) {
    nmz_safetensors *st = NULL;
    unsigned char hb[8];
    uint64_t hn = 0;
    char *hdr = NULL;
    const char *p, *e;
    int i, cap = 0;
    nmz_status s = NMZ_OK;
    if (!out || !path) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    *out = NULL;
    if (!(st = calloc(1, sizeof *st))) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    if (!(st->f = nmz__fopen(path, "rb"))) {
        free(st);
        return nmz__open_fail(path, errno);
    }
    if (fread(hb, 1, 8, st->f) != 8) {
        s = nmz__fail(NMZ_ERR_FORMAT, "%s: not a safetensors file (too short)", path);
        goto done;
    }
    for (i = 7; i >= 0; i--) hn = hn << 8 | hb[i];
    if (hn < 2 || hn > ST_MAX_HEADER) {
        s = nmz__fail(NMZ_ERR_FORMAT, "%s: not a safetensors file (header of %llu bytes)", path, (unsigned long long)hn);
        goto done;
    }
    if (!(hdr = malloc((size_t)hn + 1)) || fread(hdr, 1, (size_t)hn, st->f) != (size_t)hn) {
        s = hdr ? nmz__fail(NMZ_ERR_FORMAT, "%s: truncated header", path) : nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        goto done;
    }
    hdr[hn] = '\0';
    st->data_start = 8 + hn;
    if (nmz__fseek64(st->f, 0, SEEK_END) != 0 || (st->file_size = (uint64_t)nmz__ftell64(st->f)) < st->data_start) {
        s = nmz__fail(NMZ_ERR_IO, "%s: cannot find the file's size", path);
        goto done;
    }
    p = skip_ws(hdr, hdr + hn);
    e = hdr + hn;
    if (p >= e || *p != '{') {
        s = nmz__fail(NMZ_ERR_FORMAT, "%s: the header is not a JSON object", path);
        goto done;
    }
    p++;
    for (;;) {
        char *name = NULL;
        p = skip_ws(p, e);
        if (p < e && *p == '}') break;
        if (!(p = parse_string(p, e, &name))) break;
        p = skip_ws(p, e);
        if (p >= e || *p != ':') {
            free(name);
            p = NULL;
            break;
        }
        p++;
        if (!strcmp(name, "__metadata__")) {
            free(name);
            p = skip_value(p, e);
        } else {
            st_tensor t;
            memset(&t, 0, sizeof t);
            t.name = name;
            if (!(p = parse_tensor(p, e, &t))) {
                free(name);
                free(t.dtype);
                free(t.shape);
                if (t.oom) {
                    s = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
                    goto done;
                }
                break;
            }
            if (st->n == cap) {
                int c2 = cap ? (cap > INT_MAX / 2 ? INT_MAX : cap * 2) : 64;
                st_tensor *q = c2 > cap ? realloc(st->t, (size_t)c2 * sizeof *q) : NULL;
                if (!q) {
                    free(name);
                    free(t.dtype);
                    free(t.shape);
                    s = c2 > cap ? nmz__fail(NMZ_ERR_NOMEM, "out of memory")
                                 : nmz__fail(NMZ_ERR_FORMAT, "%s: more tensors than an int counts", path);
                    goto done;
                }
                st->t = q;
                cap = c2;
            }
            st->t[st->n++] = t;
        }
        if (!p) break;
        p = skip_ws(p, e);
        if (p < e && *p == ',') p++;
    }
    if (!p) {
        s = nmz__fail(NMZ_ERR_FORMAT, "%s: cannot parse the header", path);
        goto done;
    }
    for (i = 0; i < st->n; i++) { /* every tensor inside the file, of its shape's size */
        st_tensor *t = &st->t[i];
        uint64_t count = 1, es = dtype_size(t->dtype);
        int k, big = 0;
        for (k = 0; k < t->rank; k++) {
            uint64_t d = (uint64_t)t->shape[k];
            if (d && count > UINT64_MAX / d) big = 1;
            else count *= d;
        }
        if (es && count > UINT64_MAX / es) big = 1;
        if (t->end < t->begin || t->end > st->file_size - st->data_start || (es && (big || (t->end - t->begin) != count * es))) {
            s = nmz__fail(NMZ_ERR_FORMAT, "%s: tensor '%s' does not fit its offsets", path, t->name);
            goto done;
        }
    }
done:
    free(hdr);
    if (s != NMZ_OK) {
        nmz_safetensors_close(st);
        return s;
    }
    *out = st;
    return NMZ_OK;
}

int nmz_safetensors_count(const nmz_safetensors *st) { return st ? st->n : 0; }

const char *nmz_safetensors_name(const nmz_safetensors *st, int i) { return st && i >= 0 && i < st->n ? st->t[i].name : NULL; }

int nmz_safetensors_find(const nmz_safetensors *st, const char *name) {
    int i;
    if (!st || !name) return -1;
    for (i = 0; i < st->n; i++)
        if (!strcmp(st->t[i].name, name)) return i;
    return -1;
}

nmz_status nmz_safetensors_info(const nmz_safetensors *st, int i, int *rank, int64_t shape[8], const char **dtype) {
    int k;
    if (!st || i < 0 || i >= st->n) return nmz__fail(NMZ_ERR_ARG, "no tensor %d", i);
    if (shape && st->t[i].rank > ST_INFO_RANK)
        return nmz__fail(NMZ_ERR_UNSUPPORTED, "tensor '%s' has %d dimensions; its shape is given for up to %d",
                         st->t[i].name, st->t[i].rank, ST_INFO_RANK);
    if (rank) *rank = st->t[i].rank;
    for (k = 0; shape && k < ST_INFO_RANK; k++) shape[k] = k < st->t[i].rank ? st->t[i].shape[k] : 0;
    if (dtype) *dtype = st->t[i].dtype;
    return NMZ_OK;
}

/* IEEE 754 binary16 -> binary32, exactly */
float nmz__f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16, ex = (h >> 10) & 0x1Fu, man = h & 0x3FFu, bits;
    float f;
    if (ex == 0) {
        if (man == 0) bits = sign; /* ±0 */
        else {                     /* subnormal: normalise */
            int e = -1;
            do {
                e++;
                man <<= 1;
            } while (!(man & 0x400u));
            bits = sign | (uint32_t)(127 - 15 - e) << 23 | (man & 0x3FFu) << 13;
        }
    } else if (ex == 31) {
        bits = sign | 0x7F800000u | man << 13; /* inf, NaN (payload kept) */
    } else {
        bits = sign | (ex - 15 + 127) << 23 | man << 13;
    }
    memcpy(&f, &bits, 4);
    return f;
}

float nmz__bf16_to_f32(uint16_t h) {
    uint32_t bits = (uint32_t)h << 16;
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

nmz_status nmz_safetensors_read_f32(const nmz_safetensors *st, int i, float *out, size_t count) {
    const st_tensor *t;
    size_t es, n, done = 0;
    unsigned char buf[65536];
    if (!st || i < 0 || i >= st->n || (!out && count)) return nmz__fail(NMZ_ERR_ARG, "no tensor %d", i);
    t = &st->t[i];
    es = dtype_size(t->dtype);
    if (!es) return nmz__fail(NMZ_ERR_UNSUPPORTED, "tensor '%s' is %s; only F32, F16 and BF16 are read", t->name, t->dtype);
    n = (size_t)((t->end - t->begin) / es);
    if (n != count) return nmz__fail(NMZ_ERR_SHAPE, "tensor '%s' has %zu values, the caller wants %zu", t->name, n, count);
    if (nmz__fseek64(st->f, (int64_t)(st->data_start + t->begin), SEEK_SET) != 0)
        return nmz__fail(NMZ_ERR_IO, "cannot seek to tensor '%s'", t->name);
    while (done < n) {
        size_t chunk = (n - done) * es < sizeof buf ? (n - done) * es : sizeof buf / es * es, k, m = chunk / es;
        if (fread(buf, 1, chunk, st->f) != chunk) return nmz__fail(NMZ_ERR_FORMAT, "tensor '%s' is truncated", t->name);
        for (k = 0; k < m; k++) {
            const unsigned char *b = buf + k * es;
            if (es == 4) {
                uint32_t u = (uint32_t)b[0] | (uint32_t)b[1] << 8 | (uint32_t)b[2] << 16 | (uint32_t)b[3] << 24;
                memcpy(&out[done + k], &u, 4);
            } else {
                uint16_t h = (uint16_t)(b[0] | b[1] << 8);
                out[done + k] = t->dtype[0] == 'B' ? nmz__bf16_to_f32(h) : nmz__f16_to_f32(h);
            }
        }
        done += m;
    }
    return NMZ_OK;
}
