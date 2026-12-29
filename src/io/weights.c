/* weights.c — one reader for the weights of models made elsewhere:
 * the architectures of the import registry (import.c) find a
 * tensor by name, read its shape and get its values as float32, whatever the
 * file is:
 *
 *   safetensors   the existing reader (safetensors.c)
 *   GGUF          llama.cpp's file: a header, typed metadata (the model's
 *                 settings and its tokenizer), tensor infos, aligned data.
 *                 F32, F16, BF16 (and F64) are read; the block-quantised
 *                 types dequant.c knows are turned into float32, the others
 *                 are refused by their name.
 *   PyTorch .bin  torch.save's zip (pytorch_zip.c): a restricted pickle
 *                 reader that runs no code
 *   ONNX          the graph's initializers (onnx.c): weights only
 *
 * Shapes are given outermost first (PyTorch's order) for every format: GGUF
 * lists its dimensions innermost first, so they are reversed here, and the
 * values are in the same row-major order either way. */
#include "internal.h"
#include "weights.h"

#include <errno.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ------------------------------------------------------------ common */

void nmz__weights_close(nmz__weights *w) {
    int i;
    if (!w) return;
    nmz_safetensors_close(w->st);
    for (i = 0; i < w->n; i++) free(w->t[i].name);
    free(w->t);
    for (i = 0; i < w->n_meta; i++) {
        size_t k;
        free(w->meta[i].key);
        free(w->meta[i].str);
        for (k = 0; w->meta[i].items && k < w->meta[i].n_items; k++) free(w->meta[i].items[k]);
        free(w->meta[i].items);
        free(w->meta[i].nums);
    }
    free(w->meta);
    if (w->file) fclose(w->file);
    for (i = 0; i < w->n_files; i++) {
        free(w->file_names[i]);
        free(w->file_paths[i]);
    }
    free(w->file_names);
    free(w->file_paths);
    free(w->blob);
    free(w);
}

int nmz__weights_count(const nmz__weights *w) {
    if (!w) return 0;
    return w->st ? nmz_safetensors_count(w->st) : w->n;
}

const char *nmz__weights_name(const nmz__weights *w, int i) {
    if (!w) return NULL;
    if (w->st) return nmz_safetensors_name(w->st, i);
    return i >= 0 && i < w->n ? w->t[i].name : NULL;
}

int nmz__weights_find(const nmz__weights *w, const char *name) {
    int i;
    if (!w || !name) return -1;
    if (w->st) return nmz_safetensors_find(w->st, name);
    for (i = 0; i < w->n; i++)
        if (!strcmp(w->t[i].name, name)) return i;
    return -1;
}

nmz_status nmz__weights_info(const nmz__weights *w, int i, int *rank, int64_t shape[W_RANK], const char **dtype) {
    const nmz__wtensor *t;
    if (!w) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    if (w->st) return nmz_safetensors_info(w->st, i, rank, shape, dtype);
    if (i < 0 || i >= w->n) return nmz__fail(NMZ_ERR_ARG, "no tensor %d", i);
    t = &w->t[i];
    if (shape && t->rank > W_RANK)
        return nmz__fail(NMZ_ERR_UNSUPPORTED, "tensor '%s' has %d dimensions; NeuroMZ's parameters have at most %d", t->name,
                         t->rank, NMZ_MAX_RANK);
    if (rank) *rank = t->rank;
    if (shape) memcpy(shape, t->shape, sizeof t->shape);
    if (dtype) *dtype = t->dtype_name;
    return NMZ_OK;
}

/* the values of a tensor of the generic table, widened to float32, from f (its file, open) */
static nmz_status read_in(const nmz__weights *w, const nmz__wtensor *t, FILE *f, float *out, size_t count) {
    size_t es, n, done = 0;
    unsigned char buf[65536];
    if (t->dtype == W_QUANT) { /* whole blocks read, then turned into float32 */
        int e = 0, bb = 0;
        size_t blocks, per, i;
        unsigned char *raw;
        nmz__ggml_block(t->ggml, &e, &bb);
        blocks = (size_t)(t->nbytes / bb);
        if (blocks * (size_t)e != count)
            return nmz__fail(NMZ_ERR_SHAPE, "tensor '%s' has %zu values, the caller wants %zu", t->name, blocks * (size_t)e, count);
        per = 65536 / (size_t)bb ? 65536 / (size_t)bb : 1;
        if (!(raw = malloc(per * (size_t)bb))) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        if (!f || nmz__fseek64(f, t->offset, SEEK_SET) != 0) {
            free(raw);
            return nmz__fail(NMZ_ERR_IO, "cannot seek to tensor '%s'", t->name);
        }
        for (i = 0; i < blocks; i += per) {
            size_t k = blocks - i < per ? blocks - i : per;
            if (fread(raw, (size_t)bb, k, f) != k) {
                free(raw);
                return nmz__fail(NMZ_ERR_FORMAT, "tensor '%s' is truncated", t->name);
            }
            nmz__dequant(t->ggml, raw, out + i * (size_t)e, k);
        }
        free(raw);
        return NMZ_OK;
    }
    switch (t->dtype) {
    case W_F32: es = 4; break;
    case W_F16:
    case W_BF16: es = 2; break;
    case W_F64: es = 8; break;
    default:
        return nmz__fail(NMZ_ERR_UNSUPPORTED, "tensor '%s' is %s; NeuroMZ reads F32, F16, BF16 and F64 tensors%s", t->name,
                         t->dtype_name, t->quantised ? " or a quantised type NeuroMZ dequantises (Q4_0 ... Q8_0, Q2_K ... Q8_K, "
                                                       "IQ4_NL, IQ4_XS); use the model's F16, BF16 or F32 file, or one of those"
                                                     : "");
    }
    n = t->nbytes / (int64_t)es >= 0 ? (size_t)(t->nbytes / (int64_t)es) : 0;
    if (n != count) return nmz__fail(NMZ_ERR_SHAPE, "tensor '%s' has %zu values, the caller wants %zu", t->name, n, count);
    if (w->blob && f == w->file) { /* the whole file is in memory (small files read at once) */
        const unsigned char *p = w->blob + t->offset;
        if (t->offset < 0 || t->offset + t->nbytes > (int64_t)w->blob_n)
            return nmz__fail(NMZ_ERR_FORMAT, "tensor '%s' is truncated", t->name);
        for (done = 0; done < n; done++) {
            const unsigned char *b = p + done * es;
            if (es == 4) {
                uint32_t u = (uint32_t)b[0] | (uint32_t)b[1] << 8 | (uint32_t)b[2] << 16 | (uint32_t)b[3] << 24;
                memcpy(&out[done], &u, 4);
            } else if (es == 8) {
                uint64_t u = 0;
                double d;
                int k;
                for (k = 7; k >= 0; k--) u = u << 8 | b[k];
                memcpy(&d, &u, 8);
                out[done] = (float)d;
            } else {
                uint16_t h = (uint16_t)(b[0] | b[1] << 8);
                out[done] = t->dtype == W_BF16 ? nmz__bf16_to_f32(h) : nmz__f16_to_f32(h);
            }
        }
        return NMZ_OK;
    }
    if (!f || nmz__fseek64(f, t->offset, SEEK_SET) != 0) return nmz__fail(NMZ_ERR_IO, "cannot seek to tensor '%s'", t->name);
    while (done < n) {
        size_t chunk = (n - done) * es < sizeof buf ? (n - done) * es : sizeof buf / es * es, k, m = chunk / es;
        if (fread(buf, 1, chunk, f) != chunk) return nmz__fail(NMZ_ERR_FORMAT, "tensor '%s' is truncated", t->name);
        for (k = 0; k < m; k++) {
            const unsigned char *b = buf + k * es;
            if (es == 4) {
                uint32_t u = (uint32_t)b[0] | (uint32_t)b[1] << 8 | (uint32_t)b[2] << 16 | (uint32_t)b[3] << 24;
                memcpy(&out[done + k], &u, 4);
            } else if (es == 8) {
                uint64_t u = 0;
                double d;
                int q;
                for (q = 7; q >= 0; q--) u = u << 8 | b[q];
                memcpy(&d, &u, 8);
                out[done + k] = (float)d;
            } else {
                uint16_t h = (uint16_t)(b[0] | b[1] << 8);
                out[done + k] = t->dtype == W_BF16 ? nmz__bf16_to_f32(h) : nmz__f16_to_f32(h);
            }
        }
        done += m;
    }
    return NMZ_OK;
}

static nmz_status read_table(const nmz__weights *w, const nmz__wtensor *t, float *out, size_t count) {
    FILE *f;
    nmz_status s;
    if (t->file <= 0) return read_in(w, t, w->file, out, count);
    if (t->file >= w->n_files || !(f = nmz__fopen(w->file_paths[t->file], "rb")))
        return nmz__fail(NMZ_ERR_IO, "tensor '%s': its data file %s cannot be opened", t->name,
                         t->file < w->n_files ? w->file_paths[t->file] : "(none)");
    s = read_in(w, t, f, out, count);
    fclose(f);
    return s;
}

nmz_status nmz__weights_read_f32(const nmz__weights *w, int i, float *out, size_t count) {
    if (!w || (!out && count)) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    if (w->st) return nmz_safetensors_read_f32(w->st, i, out, count);
    if (i < 0 || i >= w->n) return nmz__fail(NMZ_ERR_ARG, "no tensor %d", i);
    if (w->t[i].transposed && w->t[i].rank == 2) { /* stored [in, out]: read, then turned into [out, in] */
        const int64_t R = w->t[i].shape[0], C = w->t[i].shape[1];
        float *tmp = malloc(count * sizeof *tmp);
        nmz_status s;
        int64_t r, c;
        if (!tmp) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        if ((s = read_table(w, &w->t[i], tmp, count)) == NMZ_OK)
            for (r = 0; r < R; r++)
                for (c = 0; c < C; c++) out[r * C + c] = tmp[c * R + r];
        free(tmp);
        return s;
    }
    return read_table(w, &w->t[i], out, count);
}

int nmz__weights_add_file(nmz__weights *w, const char *name, const char *path) {
    char *n, *p;
    if (w->n_files == 0) w->n_files = 1; /* [0]: the weights file itself */
    if (w->n_files >= w->cap_files) {
        int cap = w->cap_files ? (w->cap_files > INT_MAX / 2 ? INT_MAX : w->cap_files * 2) : 8;
        char **a, **b;
        if (cap <= w->n_files) return -1;
        if (!(a = realloc(w->file_names, (size_t)cap * sizeof *a))) return -1;
        w->file_names = a;
        if (!(b = realloc(w->file_paths, (size_t)cap * sizeof *b))) return -1;
        w->file_paths = b;
        if (!w->cap_files) w->file_names[0] = w->file_paths[0] = NULL;
        w->cap_files = cap;
    }
    n = nmz__strdup(name);
    p = nmz__strdup(path);
    if (!n || !p) {
        free(n);
        free(p);
        return -1;
    }
    w->file_names[w->n_files] = n;
    w->file_paths[w->n_files] = p;
    return w->n_files++;
}

/* a tensor added to the generic table (the name copied); NULL when out of memory */
nmz__wtensor *nmz__weights_add(nmz__weights *w, const char *name, size_t name_len) {
    nmz__wtensor *t;
    if (w->n == w->cap) {
        int cap = w->cap ? w->cap * 2 : 64;
        nmz__wtensor *nt = realloc(w->t, (size_t)cap * sizeof *nt);
        if (!nt) return NULL;
        w->t = nt;
        w->cap = cap;
    }
    t = &w->t[w->n];
    memset(t, 0, sizeof *t);
    if (!(t->name = malloc(name_len + 1))) return NULL;
    memcpy(t->name, name, name_len);
    t->name[name_len] = '\0';
    w->n++;
    return t;
}

/* ---------------------------------------------------------- metadata */

static const nmz__meta *meta_find(const nmz__weights *w, const char *key) {
    int i;
    for (i = 0; w && i < w->n_meta; i++)
        if (!strcmp(w->meta[i].key, key)) return &w->meta[i];
    return NULL;
}

int nmz__weights_meta_num(const nmz__weights *w, const char *key, double *v) {
    const nmz__meta *m = meta_find(w, key);
    if (!m || m->kind != META_NUM) return 0;
    *v = m->num;
    return 1;
}

const char *nmz__weights_meta_str(const nmz__weights *w, const char *key) {
    const nmz__meta *m = meta_find(w, key);
    return m && m->kind == META_STR ? m->str : NULL;
}

int64_t nmz__weights_meta_strs(const nmz__weights *w, const char *key, char *const **items) {
    const nmz__meta *m = meta_find(w, key);
    if (!m || m->kind != META_STRS) return -1;
    *items = m->items;
    return (int64_t)m->n_items;
}

int64_t nmz__weights_meta_nums(const nmz__weights *w, const char *key, const double **nums) {
    const nmz__meta *m = meta_find(w, key);
    if (!m || m->kind != META_NUMS) return -1;
    *nums = m->nums;
    return (int64_t)m->n_items;
}

/* -------------------------------------------------------------- GGUF */

/* ggml's tensor types by number (ggml.h): the names say what a refused one is */
static const char *ggml_type_name(uint32_t t, int *quantised) {
    static const char *const k[] = {"F32",     "F16",    "Q4_0",   "Q4_1",    "Q4_2",  "Q4_3",   "Q5_0",   "Q5_1",
                                    "Q8_0",    "Q8_1",   "Q2_K",   "Q3_K",    "Q4_K",  "Q5_K",   "Q6_K",   "Q8_K",
                                    "IQ2_XXS", "IQ2_XS", "IQ3_XXS", "IQ1_S",  "IQ4_NL", "IQ3_S", "IQ2_S",  "IQ4_XS",
                                    "I8",      "I16",    "I32",    "I64",     "F64",   "IQ1_M",  "BF16",   "Q4_0_4_4",
                                    "Q4_0_4_8", "Q4_0_8_8", "TQ1_0", "TQ2_0",  "IQ4_NL_4_4", "IQ4_NL_4_8", "IQ4_NL_8_8",
                                    "MXFP4"};
    *quantised = !(t == 0 || t == 1 || t == 28 || t == 30 || (t >= 24 && t <= 27));
    return t < sizeof k / sizeof k[0] ? k[t] : "an unknown ggml type";
}

typedef struct greader {
    FILE *f;
    const char *path;
    int err;
    uint64_t left; /* the bytes of the file after what was read */
} greader;

static int g_bytes(greader *g, void *p, size_t n) {
    if (g->err) return 0;
    if (n > g->left || fread(p, 1, n, g->f) != n) g->err = 1;
    else g->left -= n;
    return !g->err;
}

static uint64_t g_u(greader *g, int bytes) {
    unsigned char b[8] = {0};
    uint64_t v = 0;
    int k;
    if (!g_bytes(g, b, (size_t)bytes)) return 0;
    for (k = bytes - 1; k >= 0; k--) v = v << 8 | b[k];
    return v;
}

/* a GGUF string: u64 length, bytes; NULL on error (a length past the file's end: corrupt) */
static char *g_str(greader *g) {
    uint64_t n = g_u(g, 8);
    char *s;
    if (g->err || n > g->left || n >= SIZE_MAX) {
        g->err = 1;
        return NULL;
    }
    if (!(s = malloc((size_t)n + 1))) {
        g->err = 2;
        return NULL;
    }
    if (!g_bytes(g, s, (size_t)n)) {
        free(s);
        return NULL;
    }
    s[n] = '\0';
    return s;
}

/* one scalar of GGUF type t as a number (strings are not numbers) */
static int g_num(greader *g, uint32_t t, double *v) {
    uint64_t u;
    switch (t) {
    case 0: *v = (double)(uint8_t)g_u(g, 1); return 1;
    case 1: *v = (double)(int8_t)g_u(g, 1); return 1;
    case 2: *v = (double)(uint16_t)g_u(g, 2); return 1;
    case 3: *v = (double)(int16_t)g_u(g, 2); return 1;
    case 4: *v = (double)(uint32_t)g_u(g, 4); return 1;
    case 5: *v = (double)(int32_t)g_u(g, 4); return 1;
    case 6: {
        uint32_t b = (uint32_t)g_u(g, 4);
        float f;
        memcpy(&f, &b, 4);
        *v = f;
        return 1;
    }
    case 7: *v = (double)(g_u(g, 1) != 0); return 1;
    case 10: *v = (double)g_u(g, 8); return 1;
    case 11: u = g_u(g, 8); *v = (double)(int64_t)u; return 1;
    case 12: {
        double d;
        u = g_u(g, 8);
        memcpy(&d, &u, 8);
        *v = d;
        return 1;
    }
    default: return 0;
    }
}

static size_t g_size(uint32_t t) {
    static const size_t k[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    return t < 13 ? k[t] : 0;
}

static nmz__meta *meta_new(nmz__weights *w, char *key) {
    nmz__meta *m;
    if (w->n_meta == w->cap_meta) {
        int cap = w->cap_meta ? w->cap_meta * 2 : 32;
        nmz__meta *nm = realloc(w->meta, (size_t)cap * sizeof *nm);
        if (!nm) return NULL;
        w->meta = nm;
        w->cap_meta = cap;
    }
    m = &w->meta[w->n_meta++];
    memset(m, 0, sizeof *m);
    m->key = key;
    return m;
}

/* nmz__weights_meta_num's value as an integer of 1..max, 0 when absent; -1 present and not one */
static int meta_uint(const nmz__weights *w, const char *key, double max, uint64_t *out) {
    double a;
    if (!nmz__weights_meta_num(w, key, &a)) return 0;
    if (!(a >= 1 && a <= max) || a != (double)(uint64_t)a) return -1;
    *out = (uint64_t)a;
    return 1;
}

static nmz_status gguf_read(nmz__weights *w, const char *path, const char *abs) {
    greader g;
    char magic[4];
    uint32_t version;
    uint64_t n_tensors, n_kv, i, align = 32;
    int64_t data_start, size;
    FILE *f = nmz__fopen(path, "rb");
    if (!f) return nmz__open_fail(path, errno);
    w->file = f;
    g.f = f;
    g.path = path;
    g.err = 0;
    if (nmz__fseek64(f, 0, SEEK_END) != 0 || (size = nmz__ftell64(f)) < 0 || nmz__fseek64(f, 0, SEEK_SET) != 0)
        return nmz__fail(NMZ_ERR_IO, "%s: cannot find the file's size", abs);
    g.left = (uint64_t)size;
    if (!g_bytes(&g, magic, 4) || memcmp(magic, "GGUF", 4)) return nmz__fail(NMZ_ERR_FORMAT, "%s: not a GGUF file", abs);
    version = (uint32_t)g_u(&g, 4);
    if (g.err) return nmz__fail(NMZ_ERR_FORMAT, "%s: a corrupt GGUF header (cut off)", abs);
    if (version < 2 || version > 3)
        return nmz__fail(NMZ_ERR_UNSUPPORTED, "%s: GGUF version %u; NeuroMZ reads versions 2 and 3", abs, version);
    n_tensors = g_u(&g, 8);
    n_kv = g_u(&g, 8);
    /* each key/value takes at least 12 bytes of the file (an empty key's length, its type) and each tensor's info
     * 32 (an empty name's length, one dimension, its type, its offset): counts past what the file holds are corrupt */
    if (g.err || n_kv > g.left / 12 || n_tensors > g.left / 32 || n_tensors > (uint64_t)INT_MAX)
        return nmz__fail(NMZ_ERR_FORMAT, "%s: a corrupt GGUF header (%llu tensors and %llu keys in %lld bytes)", abs,
                         (unsigned long long)n_tensors, (unsigned long long)n_kv, (long long)size);
    for (i = 0; i < n_kv && !g.err; i++) {
        char *key = g_str(&g);
        uint32_t t = (uint32_t)g_u(&g, 4);
        nmz__meta *m;
        if (!key || g.err) {
            free(key);
            break;
        }
        if (!(m = meta_new(w, key))) {
            free(key);
            return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        }
        if (t == 8) {
            m->kind = META_STR;
            m->str = g_str(&g);
        } else if (t == 9) { /* an array: strings and numbers are kept, nested arrays skipped */
            uint32_t et = (uint32_t)g_u(&g, 4);
            uint64_t n = g_u(&g, 8), k;
            /* each item takes at least a byte of the file (a string 8, its length) */
            if (g.err || n > g.left / (et == 8 ? 8 : g_size(et) ? g_size(et) : 1) || n >= SIZE_MAX / sizeof(double)) {
                g.err = 1;
                break;
            }
            if (et == 8) {
                m->kind = META_STRS;
                if (!(m->items = calloc((size_t)n + 1, sizeof *m->items))) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
                for (k = 0; k < n && !g.err; k++) m->items[k] = g_str(&g);
                m->n_items = (size_t)k;
            } else if (g_size(et)) {
                m->kind = META_NUMS;
                if (!(m->nums = malloc(((size_t)n + 1) * sizeof *m->nums))) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
                for (k = 0; k < n && !g.err; k++) g_num(&g, et, &m->nums[k]);
                m->n_items = (size_t)k;
            } else {
                g.err = 1; /* an array of arrays: no GGUF model writes one */
            }
        } else if (g_size(t)) {
            m->kind = META_NUM;
            g_num(&g, t, &m->num);
        } else {
            g.err = 1;
        }
    }
    if (g.err) return nmz__fail(g.err == 2 ? NMZ_ERR_NOMEM : NMZ_ERR_FORMAT, "%s: corrupt GGUF metadata", abs);
    if (meta_uint(w, "general.alignment", 4294967295.0, &align) < 0)
        return nmz__fail(NMZ_ERR_FORMAT, "%s: general.alignment is not a whole number of bytes (at least 1)", abs);
    for (i = 0; i < n_tensors && !g.err; i++) {
        char *name = g_str(&g);
        uint32_t nd, t, k;
        uint64_t ne[8], off, count = 1;
        nmz__wtensor *wt;
        int q;
        if (!name) break;
        nd = (uint32_t)g_u(&g, 4);
        if (nd < 1 || nd > 8) {
            free(name);
            g.err = 1;
            break;
        }
        for (k = 0; k < nd; k++) {
            ne[k] = g_u(&g, 8);
            if (ne[k] && count > (uint64_t)INT64_MAX / 8 / ne[k]) { /* more bytes than a file has */
                free(name);
                return nmz__fail(NMZ_ERR_FORMAT, "%s: corrupt GGUF tensor infos (a tensor of more values than a file holds)",
                                 abs);
            }
            count *= ne[k];
        }
        t = (uint32_t)g_u(&g, 4);
        off = g_u(&g, 8);
        wt = nmz__weights_add(w, name, strlen(name));
        free(name);
        if (!wt) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        wt->rank = (int)nd;
        for (k = 0; k < nd; k++) wt->shape[k] = (int64_t)ne[nd - 1 - k]; /* outermost first */
        wt->dtype_name = ggml_type_name(t, &q);
        wt->quantised = q;
        wt->dtype = t == 0 ? W_F32 : t == 1 ? W_F16 : t == 30 ? W_BF16 : t == 28 ? W_F64 : W_OTHER;
        wt->offset = (int64_t)off; /* relative to the data for now */
        wt->nbytes = wt->dtype == W_F32 ? (int64_t)count * 4 : wt->dtype == W_F64 ? (int64_t)count * 8
                     : wt->dtype == W_OTHER ? 0 : (int64_t)count * 2;
        {
            int e = 0, bb = 0;
            if (q && nmz__ggml_block(t, &e, &bb) && count % (uint64_t)e == 0) { /* block-quantised */
                wt->dtype = W_QUANT;
                wt->ggml = t;
                wt->nbytes = (int64_t)(count / (uint64_t)e) * bb;
                if (!strstr(w->dequantised, wt->dtype_name) && strlen(w->dequantised) + strlen(wt->dtype_name) + 3 < sizeof w->dequantised)
                    snprintf(w->dequantised + strlen(w->dequantised), sizeof w->dequantised - strlen(w->dequantised), "%s%s",
                             w->dequantised[0] ? ", " : "", wt->dtype_name);
            }
        }
    }
    if (g.err) return nmz__fail(NMZ_ERR_FORMAT, "%s: corrupt GGUF tensor infos", abs);
    data_start = nmz__ftell64(f);
    if (data_start < 0 || (uint64_t)data_start > (uint64_t)INT64_MAX - align)
        return nmz__fail(NMZ_ERR_FORMAT, "%s: corrupt GGUF tensor infos", abs);
    data_start = (int64_t)(((uint64_t)data_start + align - 1) / align * align);
    for (i = 0; i < (uint64_t)w->n; i++) {
        if ((uint64_t)w->t[i].offset > (uint64_t)(INT64_MAX - data_start))
            return nmz__fail(NMZ_ERR_FORMAT, "%s: corrupt GGUF tensor infos (tensor '%s' past any file's end)", abs,
                             w->t[i].name);
        w->t[i].offset += data_start;
    }
    return NMZ_OK;
}

static nmz_status gguf_open(nmz__weights *w, const char *path) {
    char *abs = nmz__abspath_dup(path);
    nmz_status s = gguf_read(w, path, abs ? abs : path);
    free(abs);
    return s;
}

/* -------------------------------------------------------------- open */

nmz_status nmz__weights_open(nmz__weights **out, const char *path, const char *format) {
    nmz__weights *w;
    nmz_status s;
    if (!out || !path || !format) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    *out = NULL;
    if (!(w = calloc(1, sizeof *w))) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    w->format = format;
    if (!strcmp(format, "safetensors")) s = nmz_safetensors_open(&w->st, path);
    else if (!strcmp(format, "GGUF")) s = gguf_open(w, path);
    else if (!strcmp(format, "PyTorch .bin")) s = nmz__torch_open(w, path);
    else if (!strcmp(format, "ONNX")) s = nmz__onnx_open(w, path);
    else s = nmz__fail(NMZ_ERR_UNSUPPORTED, "%s: NeuroMZ does not read %s files", path, format);
    if (s != NMZ_OK) {
        nmz__weights_close(w);
        return s;
    }
    *out = w;
    return NMZ_OK;
}
