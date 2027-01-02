/* nmz.c — portable .nmz model files (the format: docs/FORMATS.md).
 *
 * Every number is written byte by byte in little-endian order, so files are
 * identical on every platform; nothing is written with fwrite(&struct). */
#include "internal.h"

#include <errno.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* The format assumes IEEE-754 binary32/binary64. */
typedef char nmz_static_assert_float[(sizeof(float) == 4 && FLT_MANT_DIG == 24) ? 1 : -1];
typedef char nmz_static_assert_double[(sizeof(double) == 8 && DBL_MANT_DIG == 53) ? 1 : -1];

#define NMZ_FORMAT_VERSION 3u  /* written when every size fits it; 2 to 4 are read */
#define NMZ_FORMAT_WIDE 4u     /* written when a size does not fit format 3 (since 2.3.0) */
#define NMZ__FILE_STRUCTURE 1u /* header flag: the parameters have names and shapes, no values */
/* No fixed counts since 2.3.0: a string's length, the classes, the sections and the settings below are bounded by
 * their fields' types and the file's own bytes (before, at most 4096 bytes a string, 100000 classes and 64
 * sections were read; an older reader refuses a file past those, whole).
 * Format 4 (2.3.0) is format 3 with its sizes 64-bit: every field nmz_write_size writes (the input's and the
 * parameters' dimensions, the batch, a layer config's length and the sizes in it, a string's and a section's
 * length, the optimizer's count of values a parameter, ...) is a u64 in place of a u32; everything else is as in
 * format 3. It is written only when a size needs it: past what format 3's readers take (INT32_MAX for most sizes,
 * which they read into an int; UINT32_MAX for a string's or a section's length), or a step count past theirs.
 * Readers before 2.3.0 refuse it by its version number. */
/* the "optimizer" section's head: the optimizer (u32), Adam's t (u64), the parameters' count (u32) */
#define OPT_HEAD 16u

static const unsigned char k_magic[8] = {0x89, 'N', 'M', 'Z', '\r', '\n', 0x1a, '\n'};

static uint32_t le_u32(const unsigned char *b) {
    return (uint32_t)b[0] | (uint32_t)b[1] << 8 | (uint32_t)b[2] << 16 | (uint32_t)b[3] << 24;
}

/* ------------------------------------------------------------------ CRC-32 */

/* Eight tables, eight bytes a step (the CRC of a byte at a time cost a 538 MB model a second
 * each way); the same values. t[0] is the table of one byte; t[k] advances t[k-1] by one more
 * zero byte. Built once, under the library's lock; each thread takes the lock on its first call,
 * so it sees the finished tables. */
static uint32_t g_crc[8][256];
static int g_crc_ready;

static void crc_tables(void) {
    nmz__lock();
    if (!g_crc_ready) {
        uint32_t k, c;
        int b;
        for (k = 0; k < 256; k++) {
            c = k;
            for (b = 0; b < 8; b++) c = (c & 1u) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
            g_crc[0][k] = c;
        }
        for (k = 0; k < 256; k++)
            for (b = 1; b < 8; b++) g_crc[b][k] = (g_crc[b - 1][k] >> 8) ^ g_crc[0][g_crc[b - 1][k] & 0xffu];
        g_crc_ready = 1;
    }
    nmz__unlock();
}

uint32_t nmz__crc32(uint32_t crc, const void *data, size_t n) {
    static NMZ_THREAD_LOCAL int t_ready;
    const unsigned char *p = data;
    if (!t_ready) {
        crc_tables();
        t_ready = 1;
    }
    crc = ~crc;
    for (; n >= 8; n -= 8, p += 8) {
        uint32_t a = crc ^ ((uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24);
        crc = g_crc[7][a & 0xffu] ^ g_crc[6][(a >> 8) & 0xffu] ^ g_crc[5][(a >> 16) & 0xffu] ^ g_crc[4][a >> 24] ^
              g_crc[3][p[4]] ^ g_crc[2][p[5]] ^ g_crc[1][p[6]] ^ g_crc[0][p[7]];
    }
    for (; n > 0; n--, p++) crc = g_crc[0][(crc ^ *p) & 0xffu] ^ (crc >> 8);
    return ~crc;
}

/* a·b modulo the CRC's polynomial, both reflected (bit 31 is x^0) */
static uint32_t crc_mulmod(uint32_t a, uint32_t b) {
    uint32_t m = (uint32_t)1 << 31, p = 0;
    for (; m; m >>= 1) {
        if (a & m) p ^= b;
        b = (b & 1u) ? (b >> 1) ^ 0xEDB88320u : b >> 1;
    }
    return p;
}

/* crc · x^(8n): x^8 (one byte) squared for each bit of n, the factors of n's set bits multiplied in */
uint32_t nmz__crc32_shift(uint32_t crc, uint64_t n) {
    uint32_t p = (uint32_t)1 << 31, t = (uint32_t)1 << 23; /* x^0; x^8 */
    for (; n; n >>= 1, t = crc_mulmod(t, t))
        if (n & 1u) p = crc_mulmod(t, p);
    return crc_mulmod(p, crc);
}

/* ------------------------------------------------------------ byte writer */

/* A writer with f == NULL only counts bytes (used to size layer configs). */
typedef struct writer_ext {
    struct nmz_writer w;
    size_t count;
    /* the optimizer section in this file: where it begins, where its values begin and the CRC there, and their
     * CRC-32 (the "opt_crc" section's); copied from the net's model file, the net keeps them there once the file is
     * in place */
    size_t opt_at, opt_values_at;
    uint32_t opt_crc0, opt_crc;
    int opt_copied;
} writer_ext;

static nmz_status put_bytes(nmz_writer *w, const void *p, size_t n) {
    writer_ext *x = (writer_ext *)w;
    if (w->err != NMZ_OK) return w->err;
    x->count += n;
    if (!w->f) return NMZ_OK;
    if (fwrite(p, 1, n, w->f) != n) {
        w->err = nmz__fail(NMZ_ERR_IO, "write failed: %s", strerror(errno));
        return w->err;
    }
    w->crc = nmz__crc32(w->crc, p, n);
    return NMZ_OK;
}

nmz_status nmz_write_u32(nmz_writer *w, uint32_t v) {
    unsigned char b[4];
    b[0] = (unsigned char)v;
    b[1] = (unsigned char)(v >> 8);
    b[2] = (unsigned char)(v >> 16);
    b[3] = (unsigned char)(v >> 24);
    return put_bytes(w, b, 4);
}

static nmz_status write_u64(nmz_writer *w, uint64_t v) {
    nmz_write_u32(w, (uint32_t)v);
    return nmz_write_u32(w, (uint32_t)(v >> 32));
}

static NMZ_THREAD_LOCAL int g_force_wide; /* tests: format 4 and .nmzd version 3 whatever the sizes */
void nmz__test_wide_formats(int on) { g_force_wide = on != 0; }
int nmz__wide_formats_forced(void) { return g_force_wide; }

/* a value format 3's readers do not take (cond): the file needs format 4. Measuring (save's first pass), only
 * noted; written, a format-3 file cannot hold it (save measures first, so this is a slip of the writer) */
static void need_wide(nmz_writer *w, int cond, const char *what, uint64_t v) {
    if (!cond || w->wide) return;
    w->need_wide = 1;
    if (w->f && w->err == NMZ_OK)
        w->err = nmz__fail(NMZ_ERR_STATE, "%s %" PRIu64 " does not fit a format-3 model file", what, v);
}

/* a size: a u32 in format 3 (at most old_max, what its readers take), a u64 in format 4 */
static nmz_status write_sz(nmz_writer *w, uint64_t v, uint64_t old_max) {
    if (w->wide) return write_u64(w, v);
    need_wide(w, v > old_max, "a size of", v);
    return nmz_write_u32(w, (uint32_t)v);
}

nmz_status nmz_write_size(nmz_writer *w, int64_t v) {
    if (v < 0) {
        if (w->err == NMZ_OK) w->err = nmz__fail(NMZ_ERR_ARG, "a negative size (%" PRId64 ") for a model file", v);
        return w->err;
    }
    return write_sz(w, (uint64_t)v, INT32_MAX); /* (format 3's readers read a size into an int) */
}

nmz_status nmz_write_size_signed(nmz_writer *w, int64_t v) {
    if (w->wide) return write_u64(w, (uint64_t)v);
    need_wide(w, v < INT32_MIN || v > INT32_MAX, "a value of", (uint64_t)v);
    return nmz_write_u32(w, (uint32_t)(uint64_t)v); /* (the low 32 bits: an int32_t's two's complement) */
}

nmz_status nmz_write_f32(nmz_writer *w, float v) {
    uint32_t u;
    memcpy(&u, &v, 4);
    return nmz_write_u32(w, u);
}

/* n floats, little-endian, as n calls of nmz_write_f32 write them, in blocks of 16 KiB: one write and one CRC
 * update a block, not a number (a 538 MB model's weights were 134 million fwrite calls, 21.6 s) */
static nmz_status write_f32s(nmz_writer *w, const float *v, size_t n) {
    unsigned char b[16384];
    size_t at = 0;
    if (!w->f) { /* measuring: only their bytes (v may be NULL) */
        if (w->err == NMZ_OK) ((writer_ext *)w)->count += n * 4;
        return w->err;
    }
    while (at < n && w->err == NMZ_OK) {
        size_t k, m = n - at < sizeof b / 4 ? n - at : sizeof b / 4;
        for (k = 0; k < m; k++) {
            uint32_t u;
            memcpy(&u, &v[at + k], 4);
            b[4 * k] = (unsigned char)u;
            b[4 * k + 1] = (unsigned char)(u >> 8);
            b[4 * k + 2] = (unsigned char)(u >> 16);
            b[4 * k + 3] = (unsigned char)(u >> 24);
        }
        put_bytes(w, b, 4 * m);
        at += m;
    }
    return w->err;
}

nmz_status nmz_write_f64(nmz_writer *w, double v) {
    uint64_t u;
    memcpy(&u, &v, 8);
    return write_u64(w, u);
}

static nmz_status write_str(nmz_writer *w, const char *s) {
    size_t n = strlen(s);
    if (w->err != NMZ_OK) return w->err;
    write_sz(w, (uint64_t)n, UINT32_MAX); /* (a u32 in format 3: 4 GiB or more needs format 4) */
    return put_bytes(w, s, n);
}

/* ------------------------------------------------------------ byte reader */

typedef struct reader_ext {
    struct nmz_reader r;
    size_t count;
    const char *path; /* the file a model is read from (its optimizer's state stays there, passed over) */
    /* the "optimizer" section (one at most): where its bytes begin and their length. Its values passed over: the
     * file's CRC through its head (file_crc combines it with the values' and the CRC after them); read through: the
     * values' CRC. "opt_crc": the values' CRC as it was written. */
    int opt_seen, opt_skipped, opt_crc_known;
    size_t opt_at;
    uint64_t opt_len;
    uint32_t opt_crc_before, opt_crc_read, opt_crc;
    size_t cfg_end; /* the count at the end of the layer config being read (0: none) */
    /* LOAD_OFFSETS: where each parameter's values begin in the file, in the file's order (round 6c) */
    int64_t *offs;
    int64_t n_offs, cap_offs;
} reader_ext;

size_t nmz__config_left(nmz_reader *r) {
    const reader_ext *x = (const reader_ext *)r;
    return x->cfg_end > x->count ? x->cfg_end - x->count : 0;
}

/* a layer's config through its load_config, which may read up to cfg_len bytes (nmz__config_left): 1 when it read
 * them all */
static nmz_status load_config(nmz_reader *r, const nmz_layer_ops *ops, uint64_t cfg_len, nmz_layer **out, int *whole) {
    reader_ext *x = (reader_ext *)r;
    const size_t outer = x->cfg_end, before = x->count;
    nmz_status s;
    if (cfg_len > SIZE_MAX - before) return r->err = nmz__fail(NMZ_ERR_FORMAT, "corrupt layer config length");
    x->cfg_end = before + (size_t)cfg_len;
    s = ops->load_config(out, r);
    x->cfg_end = outer;
    *whole = x->count - before == cfg_len;
    return s;
}

static nmz_status get_bytes(nmz_reader *r, void *p, size_t n) {
    reader_ext *x = (reader_ext *)r;
    if (r->err != NMZ_OK) return r->err;
    if (fread(p, 1, n, r->f) != n) {
        r->err = nmz__fail(NMZ_ERR_FORMAT, "unexpected end of file (truncated model?)");
        return r->err;
    }
    r->crc = nmz__crc32(r->crc, p, n);
    x->count += n;
    return NMZ_OK;
}

nmz_status nmz_read_u32(nmz_reader *r, uint32_t *v) {
    unsigned char b[4];
    if (get_bytes(r, b, 4) != NMZ_OK) return r->err;
    *v = (uint32_t)b[0] | (uint32_t)b[1] << 8 | (uint32_t)b[2] << 16 | (uint32_t)b[3] << 24;
    return NMZ_OK;
}

static nmz_status read_u64(nmz_reader *r, uint64_t *v) {
    uint32_t lo = 0, hi = 0;
    nmz_read_u32(r, &lo);
    if (nmz_read_u32(r, &hi) != NMZ_OK) return r->err;
    *v = (uint64_t)hi << 32 | lo;
    return NMZ_OK;
}

/* a size: a u32 in format 3, a u64 in format 4 (at most INT64_MAX: a larger one is corrupt) */
static nmz_status read_sz(nmz_reader *r, uint64_t *v) {
    uint32_t u = 0;
    if (r->wide) {
        if (read_u64(r, v) != NMZ_OK) return r->err;
        if (*v > (uint64_t)INT64_MAX) return r->err = nmz__fail(NMZ_ERR_FORMAT, "corrupt file: a size past 2^63");
        return NMZ_OK;
    }
    if (nmz_read_u32(r, &u) != NMZ_OK) return r->err;
    *v = u;
    return NMZ_OK;
}

nmz_status nmz_read_size(nmz_reader *r, int64_t *v) {
    uint64_t u = 0;
    if (read_sz(r, &u) != NMZ_OK) return r->err;
    *v = (int64_t)u;
    return NMZ_OK;
}

nmz_status nmz_read_size_signed(nmz_reader *r, int64_t *v) {
    uint64_t u = 0;
    uint32_t s = 0;
    if (r->wide) {
        if (read_u64(r, &u) != NMZ_OK) return r->err;
        *v = u > (uint64_t)INT64_MAX ? -(int64_t)(~u) - 1 : (int64_t)u; /* (two's complement, without overflow) */
        return NMZ_OK;
    }
    if (nmz_read_u32(r, &s) != NMZ_OK) return r->err;
    *v = s > (uint32_t)INT32_MAX ? -(int64_t)(~s) - 1 : (int64_t)s;
    return NMZ_OK;
}

nmz_status nmz_read_f32(nmz_reader *r, float *v) {
    uint32_t u = 0;
    if (nmz_read_u32(r, &u) != NMZ_OK) return r->err;
    memcpy(v, &u, 4);
    return NMZ_OK;
}

/* n floats as n calls of nmz_read_f32 read them, in blocks of 16 KiB (see write_f32s) */
static nmz_status read_f32s(nmz_reader *r, float *v, size_t n) {
    unsigned char b[16384];
    size_t at = 0;
    while (at < n && r->err == NMZ_OK) {
        size_t k, m = n - at < sizeof b / 4 ? n - at : sizeof b / 4;
        if (get_bytes(r, b, 4 * m) != NMZ_OK) break;
        for (k = 0; v && k < m; k++) { /* (no v: measuring, the values are passed over) */
            uint32_t u = (uint32_t)b[4 * k] | (uint32_t)b[4 * k + 1] << 8 | (uint32_t)b[4 * k + 2] << 16 |
                         (uint32_t)b[4 * k + 3] << 24;
            memcpy(&v[at + k], &u, 4);
        }
        at += m;
    }
    return r->err;
}

nmz_status nmz_read_f64(nmz_reader *r, double *v) {
    uint64_t u = 0;
    if (read_u64(r, &u) != NMZ_OK) return r->err;
    memcpy(v, &u, 8);
    return NMZ_OK;
}

static nmz_status read_str(nmz_reader *r, char **out) {
    uint64_t n64 = 0;
    size_t n;
    char *s;
    *out = NULL;
    size_t cap, got = 0;
    if (read_sz(r, &n64) != NMZ_OK) return r->err;
    if (n64 >= SIZE_MAX) return r->err = nmz__fail(NMZ_ERR_FORMAT, "corrupt file: a text longer than memory");
    n = (size_t)n64;
    /* read as its bytes come (a corrupt length ends at the end of the file, not in a huge allocation) */
    cap = n < 65536u ? n : 65536u;
    if (!(s = malloc(cap + 1))) return r->err = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    while (got < n) {
        size_t chunk = n - got < 65536u ? n - got : 65536u;
        if (got + chunk > cap) {
            size_t nc = cap * 2 < n ? cap * 2 : n;
            char *q = realloc(s, nc + 1);
            if (!q) {
                free(s);
                return r->err = nmz__fail(NMZ_ERR_NOMEM, "out of memory (a text of %zu bytes)", n);
            }
            s = q;
            cap = nc;
        }
        if (get_bytes(r, s + got, chunk) != NMZ_OK) {
            free(s);
            return r->err;
        }
        got += chunk;
    }
    s[n] = '\0';
    *out = s;
    return NMZ_OK;
}

/* --------------------------------------------------------------- registry */

static const nmz_layer_ops *const k_registry[] = {&nmz__dense_ops,     &nmz__activation_ops, &nmz__conv2d_ops,
                                                  &nmz__maxpool2d_ops, &nmz__flatten_ops,    &nmz__dropout_ops,
                                                  &nmz__embedding_ops, &nmz__rnn_ops,       &nmz__lstm_ops,
                                                  &nmz__gru_ops,       &nmz__posenc_ops,    &nmz__layernorm_ops,
                                                  &nmz__attention_ops, &nmz__ffn_ops,       &nmz__block_ops,
                                                  &nmz__tied_output_ops,
                                                  /* layers for time series and convolutions */
                                                  &nmz__pool2d_ops,    &nmz__batchnorm_ops, &nmz__residual_ops,
                                                  &nmz__last_step_ops, &nmz__time_mean_ops, &nmz__patches_ops,
                                                  &nmz__unpatch_ops,
                                                  /* decoder language models */
                                                  &nmz__rmsnorm_ops,   &nmz__rope_attention_ops, &nmz__glu_ffn_ops,
                                                  /* image and text */
                                                  &nmz__join_ops};

const nmz_layer_ops *nmz_layer_ops_find(const char *type) {
    size_t i;
    if (!type) return NULL;
    for (i = 0; i < sizeof k_registry / sizeof k_registry[0]; i++)
        if (strcmp(k_registry[i]->type, type) == 0) return k_registry[i];
    return NULL;
}

/* ------------------------------------------------- nested layer configs
 * A composite layer (res) stores its parts inside its own
 * config the way the file stores layers: string type, u32 config length,
 * config bytes. Their parameters are the composite's own (prefixed names). */

/* a counting writer for w's format (its first pass) */
static void counter_for(writer_ext *counter, const nmz_writer *w) {
    memset(counter, 0, sizeof *counter);
    counter->w.wide = w->wide;
}

nmz_status nmz__save_layer_config(nmz_writer *w, const nmz_layer *l) {
    writer_ext counter;
    counter_for(&counter, w);
    l->ops->save_config(l, &counter.w); /* first pass: measure */
    if (counter.w.err != NMZ_OK) return w->err = counter.w.err;
    write_str(w, l->ops->type);
    write_sz(w, (uint64_t)counter.count, UINT32_MAX);
    l->ops->save_config(l, w);
    return w->err;
}

nmz_status nmz__load_layer_config(nmz_reader *r, nmz_layer **out) {
    char *type = NULL;
    const nmz_layer_ops *ops;
    uint64_t cfg_len = 0;
    int whole = 0;
    nmz_status s;
    *out = NULL;
    if (read_str(r, &type) != NMZ_OK) return r->err;
    ops = nmz_layer_ops_find(type);
    if (!ops) {
        s = nmz__fail(NMZ_ERR_FORMAT, "unknown layer type '%s' inside a composite layer (written by a newer NeuroMZ?)",
                      type);
        free(type);
        return r->err = s;
    }
    free(type);
    if (read_sz(r, &cfg_len) != NMZ_OK) return r->err;
    if ((s = load_config(r, ops, cfg_len, out, &whole)) != NMZ_OK) return r->err != NMZ_OK ? r->err : (r->err = s);
    if (!whole) {
        nmz_layer_free(*out);
        *out = NULL;
        return r->err = nmz__fail(NMZ_ERR_FORMAT, "a %s inside a composite layer has a config of the wrong length",
                                  ops->type);
    }
    return NMZ_OK;
}

/* ------------------------------------------------------------------- save */

/* ------------------------------------------------- optional sections (format 3)
 * u32 count, then per section: string tag, u32 byte length, bytes.
 * Readers skip tags they do not know, so new sections never break old files. */

static void sec_normalize(nmz_net *net, nmz_writer *w) {
    int64_t g;
    nmz_write_u32(w, (uint32_t)net->norm);
    nmz_write_u32(w, (uint32_t)net->norm_fitted);
    nmz_write_size(w, net->norm_fitted ? net->norm_groups : 0);
    for (g = 0; net->norm_fitted && g < net->norm_groups; g++) nmz_write_f32(w, net->norm_offset[g]);
    for (g = 0; net->norm_fitted && g < net->norm_groups; g++) nmz_write_f32(w, net->norm_scale[g]);
}

/* a structure file: which optimizer the full file's state belongs to and Adam's t, not the state */
static void sec_opt_state(nmz_net *net, nmz_writer *w) {
    nmz_write_u32(w, (uint32_t)net->opt_kind);
    need_wide(w, net->opt_t > INT32_MAX, "Adam's step", (uint64_t)net->opt_t); /* (format 3's readers: an int) */
    write_u64(w, (uint64_t)net->opt_t);
}

static nmz_status opt_file_open(nmz_net *net, reader_ext *x, unsigned char *head);
static nmz_status opt_file_fail(const nmz_net *net, const char *why);
static uint64_t optimizer_len(const nmz_net *net, uint32_t kind, int wide);
/* why a state read back or copied from its file is refused when its bytes are not the ones written */
static const char k_opt_mismatch[] = "its bytes do not match their checksum: the file has changed since the model was "
                                     "read, or it is damaged";

/* where the optimizer's values begin in the file written (after the section's head): their CRC for the "opt_crc"
 * section is the writer's from there (sec_optimizer) */
static void opt_values_begin(nmz_writer *w) {
    writer_ext *x = (writer_ext *)w;
    x->opt_values_at = x->count;
    x->opt_crc0 = w->crc;
}

/* the state still in the net's model file: its bytes copied as they are, checked against their CRC (a counting writer
 * only counts them); where they went is kept for the net once the file is in place */
static void copy_opt_file(nmz_net *net, nmz_writer *w) {
    writer_ext *x = (writer_ext *)w;
    reader_ext src;
    unsigned char b[1 << 16];
    uint64_t n = net->opt_file_len - OPT_HEAD;
    int p;
    if (!w->f) { /* the section as written in w's format (save reads the state back when the formats differ) */
        need_wide(w, net->opt_t > INT32_MAX, "Adam's step", (uint64_t)net->opt_t);
        for (p = 0; p < net->n_params; p++)
            need_wide(w, net->opt_m[p].size > INT32_MAX, "a size of", (uint64_t)net->opt_m[p].size);
        if (w->err == NMZ_OK) x->count += (size_t)optimizer_len(net, (uint32_t)net->opt_kind, w->wide);
        return;
    }
    if (net->opt_file_wide != w->wide) { /* (nmz_net_save_ex reads it back first) */
        w->err = nmz__fail(NMZ_ERR_STATE, "the optimizer's state is in a model file of another format");
        return;
    }
    if ((w->err = opt_file_open(net, &src, b)) != NMZ_OK) return;
    put_bytes(w, b, OPT_HEAD);
    opt_values_begin(w);
    while (n && w->err == NMZ_OK) {
        size_t k = n < sizeof b ? (size_t)n : sizeof b;
        if (get_bytes(&src.r, b, k) != NMZ_OK) break;
        put_bytes(w, b, k);
        n -= k;
    }
    fclose(src.r.f);
    if (w->err == NMZ_OK && (n || src.r.crc != net->opt_file_crc)) w->err = opt_file_fail(net, k_opt_mismatch);
    x->opt_copied = w->err == NMZ_OK;
}

/* the state the net holds: the head, then per parameter its size and its values */
static void write_opt_state(nmz_net *net, nmz_writer *w) {
    int k;
    for (k = 0; k < net->n_params; k++)
        if (!nmz__tensor_stored(&net->opt_m[k]) ||
            (nmz__optimizer_uses_v(net->opt_kind) && !nmz__tensor_stored(&net->opt_v[k]))) {
            w->err = nmz__fail(NMZ_ERR_STATE, "this net has no optimizer state to save (save it without)");
            return;
        }
    nmz_write_u32(w, (uint32_t)net->opt_kind);
    need_wide(w, net->opt_t > INT32_MAX, "Adam's step", (uint64_t)net->opt_t); /* (format 3's readers: an int) */
    write_u64(w, (uint64_t)net->opt_t);
    nmz_write_u32(w, (uint32_t)net->n_params);
    opt_values_begin(w);
    for (k = 0; k < net->n_params; k++) { /* (measuring: the values not read, from the device either) */
        nmz_write_size(w, net->opt_m[k].size);
        write_f32s(w, w->f ? nmz__hr(&net->opt_m[k]) : NULL, (size_t)net->opt_m[k].size);
        if (nmz__optimizer_uses_v(net->opt_kind))
            write_f32s(w, w->f ? nmz__hr(&net->opt_v[k]) : NULL, (size_t)net->opt_v[k].size);
    }
}

/* the optimizer's state, from the net or from its model file; the CRC of its values for the "opt_crc" section */
static void sec_optimizer(nmz_net *net, nmz_writer *w) {
    writer_ext *x = (writer_ext *)w;
    x->opt_at = x->count;
    if (net->opt_file)
        copy_opt_file(net, w);
    else
        write_opt_state(net, w);
    x->opt_crc = w->crc ^ nmz__crc32_shift(x->opt_crc0, x->count - x->opt_values_at);
}

/* after "optimizer": the CRC-32 of its values, so that a reader can pass over them and still check the rest */
static void sec_opt_crc(nmz_net *net, nmz_writer *w) {
    (void)net;
    nmz_write_u32(w, ((writer_ext *)w)->opt_crc);
}

/* text models: the vocabulary (code point + count per id) */
static void sec_vocab(nmz_net *net, nmz_writer *w) {
    const nmz_vocab *v = net->vocab;
    int i;
    nmz_write_u32(w, (uint32_t)v->size);
    nmz_write_u32(w, (uint32_t)v->items);
    for (i = 0; i < v->size; i++) {
        nmz_write_u32(w, v->codepoints[i]);
        write_u64(w, v->counts[i]);
    }
}

/* text normalisation flags of the vocabulary (only when set, so models
 * without them stay byte-identical) */
static void sec_text_norm(nmz_net *net, nmz_writer *w) { nmz_write_u32(w, net->vocab->normalize); }

/* training settings: validation, clipping, carried state, sequence length, patience */
static void sec_train_ext(nmz_net *net, nmz_writer *w) {
    nmz_write_f32(w, net->train.val_fraction);
    nmz_write_f32(w, net->train.clip_norm);
    nmz_write_u32(w, (uint32_t)(net->train.carry_state != 0));
    nmz_write_size(w, net->train.seq_len);
    nmz_write_u32(w, (uint32_t)net->train.patience);
}

/* AdamW and warm-up settings (only when used, so older models stay
 * byte-identical) */
static int has_train_ext2(const nmz_net *net) {
    return net->train.weight_decay != 0.0f || net->train.decay_all || net->train.warmup_steps != 0;
}
static void sec_train_ext2(nmz_net *net, nmz_writer *w) {
    nmz_write_f32(w, net->train.weight_decay);
    nmz_write_u32(w, (uint32_t)(net->train.decay_all != 0));
    nmz_write_size(w, net->train.warmup_steps);
}

/* the schedule relative to the run (since 2.1.0): the end rate as a fraction of the run's rate, the warm-up as a
 * fraction of its updates (0: none). train_ext2 keeps absolute values for older readers. A file without it takes
 * the shares a new model of its kind gets (nmz__schedule_shares), so it is written unless both are 0 and the
 * model's kind gets none. */
static int has_train_rel(const nmz_net *net) {
    float min_share, warm_share;
    nmz__schedule_shares(net->train.schedule, net->vocab || net->bpe, nmz__net_has_blocks(net), &min_share,
                         &warm_share);
    return net->train.min_lr_fraction > 0.0f || net->train.warmup_fraction > 0.0f || min_share > 0.0f ||
           warm_share > 0.0f;
}
static void sec_train_rel(nmz_net *net, nmz_writer *w) {
    nmz_write_f32(w, net->train.min_lr_fraction);
    nmz_write_f32(w, net->train.warmup_fraction);
}

/* where the model was trained from: the path and
 * the sorted hashes of line-per-item training data */
static void sec_data_source(nmz_net *net, nmz_writer *w) {
    int64_t i;
    write_str(w, net->data_path ? net->data_path : "");
    nmz_write_size(w, net->n_item_hash);
    for (i = 0; i < net->n_item_hash; i++) write_u64(w, net->item_hash[i]);
}

/* NMZ_NORM_GROUPS_FEATURE (written only then, before
 * "normalize", so other models stay byte-identical) */
static void sec_norm_groups(nmz_net *net, nmz_writer *w) { nmz_write_u32(w, (uint32_t)(net->norm_per_element != 0)); }

/* NMZ_SCHED_STEPS: u32 n, n × (f32 rate, u32 epochs). Format 3's readers take at most 16 steps (OLD_LR_STEPS): more
 * need format 4 (2.3.0), which they refuse by its number; a count is a u32 in both */
#define OLD_LR_STEPS 16
static void sec_lr_steps(nmz_net *net, nmz_writer *w) {
    int64_t i;
    need_wide(w, net->train.n_lr_steps > OLD_LR_STEPS, "a learning-rate schedule of steps", (uint64_t)net->train.n_lr_steps);
    if (net->train.n_lr_steps > (int64_t)UINT32_MAX && w->err == NMZ_OK) /* (a count: a u32 in every format) */
        w->err = nmz__fail(NMZ_ERR_ARG, "%" PRId64 " steps of the learning rate do not fit a model file (at most %" PRIu32 ")",
                           net->train.n_lr_steps, UINT32_MAX);
    nmz_write_u32(w, (uint32_t)net->train.n_lr_steps);
    for (i = 0; i < net->train.n_lr_steps && w->err == NMZ_OK; i++) {
        nmz_write_f32(w, net->train.lr_steps[i]);
        nmz_write_u32(w, (uint32_t)net->train.lr_step_epochs[i]);
    }
}

/* byte-level BPE models: the tokenizer */
static void sec_bpe(nmz_net *net, nmz_writer *w) { nmz__bpe_write(net->bpe, w, put_bytes); }
static void sec_bpe_recipe(nmz_net *net, nmz_writer *w) { nmz__bpe_recipe_write(net->bpe, w, put_bytes); }

/* losses for forecasting: huber, gaussian_nll and heads with their
 * parameters (only for those, so other models stay
 * byte-identical) */
static void sec_loss(nmz_net *net, nmz_writer *w) { nmz__loss_section_write(net, w); }

/* text models' generation settings (only when one is set, so other models stay byte-identical) */
static void sec_generate(nmz_net *net, nmz_writer *w) {
    nmz_write_size(w, net->gen_length);
    nmz_write_f32(w, net->gen_temperature);
    write_str(w, net->gen_end ? net->gen_end : "");
}

/* a text model's chat turn format (only when one is set) */
static void sec_chat(nmz_net *net, nmz_writer *w) {
    write_str(w, net->chat_user ? net->chat_user : "");
    write_str(w, net->chat_agent ? net->chat_agent : "");
}

/* (round 6d) a text model's context layout for answers from a collection (only when one is set) */
static void sec_context(nmz_net *net, nmz_writer *w) {
    write_str(w, net->ctx_layout ? net->ctx_layout : "");
    write_str(w, net->ctx_item ? net->ctx_item : "");
    nmz_write_size(w, net->ctx_k);
}

/* the program's own text (nmz_net_set_app_data; only when set) */
static void sec_app_data(nmz_net *net, nmz_writer *w) { write_str(w, net->app_data ? net->app_data : ""); }

/* a checkpoint inside an epoch (only while on_checkpoint saves the net): u32 1 (the section's version), u32 epoch,
 * u64 batch, u32 part, u64 rng0 state, u64 rng0 inc, u32 measured, f64 sum, f64 weight, f64 right, f64 rows,
 * u32 clipped */
static void sec_resume(nmz_net *net, nmz_writer *w) {
    const nmz__resume_state *c = &net->ckpt;
    nmz_write_u32(w, 1u);
    nmz_write_u32(w, (uint32_t)c->epoch);
    need_wide(w, c->batch > INT32_MAX, "a batch number of", (uint64_t)c->batch); /* (format 3's readers: an int) */
    write_u64(w, (uint64_t)c->batch);
    nmz_write_u32(w, (uint32_t)c->part);
    write_u64(w, c->rng0.state);
    write_u64(w, c->rng0.inc);
    nmz_write_u32(w, (uint32_t)c->measured);
    nmz_write_f64(w, c->sum);
    nmz_write_f64(w, c->weight);
    nmz_write_f64(w, c->right);
    nmz_write_f64(w, c->rows);
    nmz_write_size(w, c->clipped);
}

/* a diffusion model's settings: u32 timesteps, u32 schedule, u32 what it predicts, f32 the text's drop share */
static void sec_diffusion(nmz_net *net, nmz_writer *w) {
    nmz_write_u32(w, (uint32_t)net->diff.timesteps);
    nmz_write_u32(w, (uint32_t)net->diff.schedule);
    nmz_write_u32(w, (uint32_t)net->diff.predicts);
    nmz_write_f32(w, net->diff.text_drop);
}

static void write_section(nmz_net *net, nmz_writer *w, const char *tag, void (*fn)(nmz_net *, nmz_writer *)) {
    writer_ext counter;
    counter_for(&counter, w);
    fn(net, &counter.w); /* measure */
    if (counter.w.err != NMZ_OK && w->err == NMZ_OK) w->err = counter.w.err;
    write_str(w, tag);
    write_sz(w, (uint64_t)counter.count, UINT32_MAX); /* (4 GiB or more: format 4) */
    fn(net, w);
}

/* the file in w's format (w->wide: format 4); a counting writer (f NULL) measures, noting whether format 3 holds it */
static nmz_status save_body(nmz_net *net, nmz_writer *w, unsigned flags) {
    int i, j, d;
    const nmz_train_opts *o = &net->train;
    put_bytes(w, k_magic, sizeof k_magic);
    nmz_write_u32(w, w->wide ? NMZ_FORMAT_WIDE : NMZ_FORMAT_VERSION);
    nmz_write_u32(w, flags & NMZ_SAVE_STRUCTURE ? NMZ__FILE_STRUCTURE : 0); /* flags */
    nmz_write_u32(w, (uint32_t)net->in_rank);
    for (i = 0; i < net->in_rank; i++) nmz_write_size(w, net->in_shape[i]);
    nmz_write_u32(w, (uint32_t)net->loss);
    write_u64(w, net->rng.state);
    write_u64(w, net->rng.inc);
    need_wide(w, net->step > INT32_MAX, "a step count of", (uint64_t)net->step); /* (format 3's readers: an int) */
    write_u64(w, (uint64_t)net->step);
    nmz_write_u32(w, (uint32_t)o->max_epochs);
    nmz_write_size(w, o->batch_size);
    nmz_write_f32(w, o->learning_rate);
    nmz_write_f32(w, o->momentum);
    nmz_write_u32(w, (uint32_t)(o->shuffle != 0));
    nmz_write_f64(w, o->target_loss);
    /* format 3: optimizer and schedule */
    nmz_write_u32(w, (uint32_t)o->optimizer);
    nmz_write_f32(w, o->beta1);
    nmz_write_f32(w, o->beta2);
    nmz_write_f32(w, o->epsilon);
    nmz_write_u32(w, (uint32_t)o->schedule);
    nmz_write_u32(w, (uint32_t)o->step_size);
    nmz_write_f32(w, o->gamma);
    nmz_write_f32(w, o->min_lr);
    nmz_write_u32(w, (uint32_t)net->n_classes);
    for (i = 0; i < net->n_classes; i++) write_str(w, net->class_names[i]);
    nmz_write_u32(w, (uint32_t)net->n_layers);
    for (i = 0; i < net->n_layers; i++) {
        nmz_layer *l = net->layers[i];
        writer_ext counter;
        int np = nmz_layer_param_count(l);
        counter_for(&counter, w);
        l->ops->save_config(l, &counter.w); /* first pass: measure */
        if (counter.w.err != NMZ_OK) return w->err = counter.w.err;
        write_str(w, l->ops->type);
        write_sz(w, (uint64_t)counter.count, UINT32_MAX);
        l->ops->save_config(l, w);
        nmz_write_u32(w, (uint32_t)np);
        for (j = 0; j < np; j++) {
            const nmz_tensor *v = nmz__param(l, j).value;
            write_str(w, nmz_layer_param_name(l, j));
            nmz_write_u32(w, (uint32_t)v->rank);
            for (d = 0; d < v->rank; d++) nmz_write_size(w, v->shape[d]);
            /* (readers before 2.3.0 hold at most 2^31 values a tensor: a larger one is format 4, which they refuse
             * by its version, not by its size) */
            need_wide(w, v->size > (int64_t)1 << 31, "a parameter of", (uint64_t)v->size);
            if (flags & NMZ_SAVE_STRUCTURE) continue; /* the names and shapes only */
            /* from the device, if the net computed there (measuring: not read) */
            write_f32s(w, w->f ? nmz__hr(v) : NULL, (size_t)v->size);
        }
    }
    {
        int with_norm = net->norm != NMZ_NORM_NONE;
        int with_opt = net->opt_kind >= 0 && !(flags & (NMZ_SAVE_NO_OPTIMIZER | NMZ_SAVE_STRUCTURE));
        int with_vocab = net->vocab != NULL;
        int with_tnorm = with_vocab && net->vocab->normalize != 0;
        int with_ext2 = has_train_ext2(net);
        int with_rel = has_train_rel(net);
        int with_src = net->data_path != NULL || net->n_item_hash > 0;
        int with_bpe = net->bpe != NULL;
        int with_recipe = with_bpe && nmz__bpe_has_recipe(net->bpe); /* (round 6a: older readers skip it) */
        int with_groups = with_norm && net->norm_per_element;
        int with_steps = o->schedule == NMZ_SCHED_STEPS;
        int with_loss = NMZ__HOST_LOSS(net->loss);
        int with_opt_state = (flags & NMZ_SAVE_STRUCTURE) && net->opt_kind >= 0; /* a structure file's */
        int with_gen = net->gen_length > 0 || net->gen_temperature > 0.0f || net->gen_end != NULL;
        int with_chat = net->chat_user != NULL || net->chat_agent != NULL;
        int with_ctx = net->ctx_layout != NULL || net->ctx_item != NULL || net->ctx_k > 0;
        int with_diff = net->diffusion;
        int with_app = net->app_data != NULL;
        int with_resume = net->ckpt.valid && !(flags & NMZ_SAVE_STRUCTURE);
        nmz_write_u32(w, (uint32_t)(with_norm + 2 * with_opt + with_opt_state + with_vocab + with_tnorm + 1 +
                                    with_ext2 + with_rel + with_src + with_bpe + with_recipe + with_groups + with_steps + with_loss +
                                    with_gen + with_chat + with_ctx + with_diff + with_app + with_resume));
        if (with_groups) write_section(net, w, "norm_groups", sec_norm_groups);
        if (with_norm) write_section(net, w, "normalize", sec_normalize);
        if (with_opt) {
            write_section(net, w, "optimizer", sec_optimizer);
            write_section(net, w, "opt_crc", sec_opt_crc);
        }
        if (with_opt_state) write_section(net, w, "opt_state", sec_opt_state);
        if (with_vocab) write_section(net, w, "vocab", sec_vocab);
        if (with_tnorm) write_section(net, w, "text_norm", sec_text_norm);
        write_section(net, w, "train_ext", sec_train_ext);
        if (with_ext2) write_section(net, w, "train_ext2", sec_train_ext2);
        if (with_rel) write_section(net, w, "train_rel", sec_train_rel);
        if (with_src) write_section(net, w, "data_source", sec_data_source);
        if (with_bpe) write_section(net, w, "bpe", sec_bpe);
        if (with_recipe) write_section(net, w, "bpe_recipe", sec_bpe_recipe);
        if (with_steps) write_section(net, w, "lr_steps", sec_lr_steps);
        if (with_loss) write_section(net, w, "loss", sec_loss);
        if (with_gen) write_section(net, w, "generate", sec_generate);
        if (with_chat) write_section(net, w, "chat", sec_chat);
        if (with_ctx) write_section(net, w, "context", sec_context);
        if (with_diff) write_section(net, w, "diffusion", sec_diffusion);
        if (with_app) write_section(net, w, "app_data", sec_app_data);
        if (with_resume) write_section(net, w, "resume", sec_resume);
    }
    return nmz_write_u32(w, w->crc); /* footer: CRC of everything above */
}

nmz_status nmz_net_save(nmz_net *net, const char *path) { return nmz_net_save_ex(net, path, 0); }

nmz_status nmz_net_save_ex(nmz_net *net, const char *path, unsigned flags) {
    writer_ext x;
    char *tmp;
    size_t n;
    nmz_status s;
    int wide;
    if (!net || !path || !*path) return nmz__fail(NMZ_ERR_ARG, "net or path is NULL/empty");
    if ((s = nmz_net_build(net)) != NMZ_OK) return s;
    if (net->structure_only && !(flags & NMZ_SAVE_STRUCTURE)) return nmz__fail(NMZ_ERR_STATE, NMZ__STRUCTURE_ONLY);
    if (net->inference_only && net->opt_kind >= 0 && !(flags & (NMZ_SAVE_NO_OPTIMIZER | NMZ_SAVE_STRUCTURE)))
        return nmz__fail(NMZ_ERR_STATE, "%s (save it with NMZ_SAVE_NO_OPTIMIZER)", NMZ__INFERENCE_ONLY);
    /* measured first: format 3 when it holds every size (what older readers read), else format 4 */
    memset(&x, 0, sizeof x);
    x.w.wide = g_force_wide;
    if ((s = save_body(net, &x.w, flags)) != NMZ_OK) return s;
    wide = x.w.wide || x.w.need_wide;
    if (net->opt_file && net->opt_file_wide != wide && net->opt_kind >= 0 &&
        !(flags & (NMZ_SAVE_NO_OPTIMIZER | NMZ_SAVE_STRUCTURE)) &&
        (s = nmz__net_moments(net, net->opt_kind, 1)) != NMZ_OK) /* (its file's sizes are in the other format) */
        return s;
    n = strlen(path);
    tmp = malloc(n + 5);
    if (!tmp) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    memcpy(tmp, path, n);
    memcpy(tmp + n, ".tmp", 5);
    memset(&x, 0, sizeof x);
    x.w.wide = wide;
    x.w.f = nmz__fopen(tmp, "wb");
    if (!x.w.f) {
        s = nmz__fail(NMZ_ERR_IO, "cannot write '%s': %s", tmp, strerror(errno));
        free(tmp);
        return s;
    }
    s = save_body(net, &x.w, flags);
    if (fclose(x.w.f) != 0 && s == NMZ_OK) s = nmz__fail(NMZ_ERR_IO, "write failed: %s", strerror(errno));
    /* write to a temp file, then rename: a failed save never destroys a good model */
    if (s == NMZ_OK && nmz__rename(tmp, path) != 0) {
        nmz__remove(path); /* rename() does not overwrite on Windows */
        if (nmz__rename(tmp, path) != 0) s = nmz__fail(NMZ_ERR_IO, "cannot replace '%s': %s", path, strerror(errno));
    }
    if (s != NMZ_OK) nmz__remove(tmp);
    free(tmp);
    if (s == NMZ_OK && x.opt_copied) { /* the optimizer's state stays in the new file (the old may be this one) */
        char *p = nmz__strdup(path);
        if (!p) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        free(net->opt_file);
        net->opt_file = p;
        net->opt_file_at = (int64_t)x.opt_at;
        net->opt_file_crc = x.opt_crc;
        net->opt_file_wide = wide;
    }
    return s;
}

/* ------------------------------------------------------------------- load */

static nmz_status read_normalize(nmz_reader *r, nmz_net *net) {
    uint32_t kind = 0, fitted = 0;
    int64_t groups = 0, g;
    nmz_read_u32(r, &kind);
    nmz_read_u32(r, &fitted);
    if (nmz_read_size(r, &groups) != NMZ_OK) return r->err;
    if (fitted && !net->norm_per_element && groups != nmz__norm_channel_count(net)) {
        /* one group per input value (NMZ_NORM_GROUPS_FEATURE): its count says so */
        int64_t per = nmz_net_input_size(net);
        if (groups == per) net->norm_per_element = 1;
    }
    if (kind >= NMZ_NORM_COUNT || fitted > 1 || (fitted && groups != nmz__norm_group_count(net)) ||
        (!fitted && groups != 0))
        return r->err = nmz__fail(NMZ_ERR_FORMAT, "corrupt normalize section");
    net->norm = (nmz_norm)kind;
    if (fitted) {
        if ((r->err = nmz__norm_alloc(net, groups)) != NMZ_OK) return r->err;
        for (g = 0; g < groups; g++) nmz_read_f32(r, &net->norm_offset[g]);
        for (g = 0; g < groups; g++) nmz_read_f32(r, &net->norm_scale[g]);
        net->norm_fitted = 1;
    }
    return r->err;
}

/* The "optimizer" section: its head, then per parameter its size and its values (SGD's velocity or Adam's first
 * moment, then Adam's second). The head, checked against the net: */
static nmz_status optimizer_head(nmz_reader *r, const nmz_net *net, const unsigned char *b, uint32_t *kind,
                                 uint64_t *t) {
    *kind = le_u32(b);
    *t = (uint64_t)le_u32(b + 8) << 32 | le_u32(b + 4);
    if (*kind >= NMZ_OPT_COUNT || le_u32(b + 12) != (uint32_t)net->n_params || *t > (uint64_t)INT64_MAX)
        return r->err = nmz__fail(NMZ_ERR_FORMAT, "corrupt optimizer section");
    return NMZ_OK;
}

/* the section's length with the state of kind: the head, then per parameter its size (format 4: a u64) and one or
 * two sets of values */
static uint64_t optimizer_len(const nmz_net *net, uint32_t kind, int wide) {
    const uint64_t sets = nmz__optimizer_uses_v((int)kind) ? 2u : 1u;
    uint64_t n = OPT_HEAD;
    int k;
    for (k = 0; k < net->n_params; k++) n += (wide ? 8u : 4u) + 4u * sets * (uint64_t)net->opt_m[k].size;
    return n;
}

/* the values after the head: passed over (into 0) or read into the net's stored state (into 1) */
static nmz_status optimizer_values(nmz_reader *r, nmz_net *net, uint32_t kind, int into) {
    int64_t count = 0;
    int k;
    for (k = 0; k < net->n_params && r->err == NMZ_OK; k++) {
        if (nmz_read_size(r, &count) != NMZ_OK) break;
        if (count != net->opt_m[k].size)
            return r->err = nmz__fail(NMZ_ERR_FORMAT, "optimizer state does not match the layers");
        read_f32s(r, into ? nmz__hw(&net->opt_m[k]) : NULL, (size_t)count);
        if (nmz__optimizer_uses_v((int)kind)) read_f32s(r, into ? nmz__hw(&net->opt_v[k]) : NULL, (size_t)count);
    }
    return r->err;
}

/* A model read from its file (x->path): the head is read and checked with the file, the values are passed over and
 * the file's CRC restarts after them (file_crc combines the parts); the state stays in the file, not read or checked,
 * until training needs it. Any other reader reads the values through, and keeps the section's CRC to compare with the
 * "opt_crc" section's. */
static nmz_status read_optimizer(nmz_reader *r, nmz_net *net, uint64_t len) {
    reader_ext *x = (reader_ext *)r;
    unsigned char head[OPT_HEAD];
    uint32_t kind = 0;
    uint64_t t = 0;
    if (x->opt_seen) return r->err = nmz__fail(NMZ_ERR_FORMAT, "corrupt file: two optimizer sections");
    x->opt_seen = 1;
    x->opt_at = x->count;
    x->opt_len = len;
    if (len < OPT_HEAD) return r->err = nmz__fail(NMZ_ERR_FORMAT, "corrupt optimizer section");
    if (get_bytes(r, head, OPT_HEAD) != NMZ_OK || optimizer_head(r, net, head, &kind, &t) != NMZ_OK) return r->err;
    if (len != optimizer_len(net, kind, r->wide))
        return r->err = nmz__fail(NMZ_ERR_FORMAT, "optimizer state does not match the layers");
    net->opt_kind = (int)kind;
    net->opt_t = (int64_t)t;
    x->opt_crc_before = r->crc;
    if (!x->path) {
        if (optimizer_values(r, net, kind, 0) == NMZ_OK)
            x->opt_crc_read = r->crc ^ nmz__crc32_shift(x->opt_crc_before, len - OPT_HEAD);
        return r->err;
    }
    if (nmz__fseek64(r->f, (int64_t)(len - OPT_HEAD), SEEK_CUR) != 0)
        return r->err = nmz__fail(NMZ_ERR_FORMAT, "unexpected end of file");
    x->count += len - OPT_HEAD;
    r->crc = 0;
    x->opt_skipped = 1;
    nmz__net_forget_opt_file(net);
    if (!(net->opt_file = nmz__strdup(x->path))) return r->err = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    net->opt_file_at = (int64_t)x->opt_at;
    net->opt_file_len = len;
    net->opt_file_wide = r->wide;
    return NMZ_OK; /* (its CRC: file_crc) */
}

/* the CRC-32 of n bytes of f from at; f left where it was */
static nmz_status crc_range(FILE *f, uint64_t at, uint64_t n, uint32_t *out) {
    unsigned char b[1 << 16];
    const int64_t here = nmz__ftell64(f);
    uint32_t c = 0;
    if (here < 0 || nmz__fseek64(f, (int64_t)at, SEEK_SET) != 0) return NMZ_ERR_FORMAT;
    while (n) {
        size_t k = n < sizeof b ? (size_t)n : sizeof b;
        if (fread(b, 1, k, f) != k) return NMZ_ERR_FORMAT;
        c = nmz__crc32(c, b, k);
        n -= k;
    }
    *out = c;
    return nmz__fseek64(f, here, SEEK_SET) != 0 ? NMZ_ERR_FORMAT : NMZ_OK;
}

/* The CRC-32 of the file so far, for its footer. The optimizer's values passed over, it combines the CRC through their
 * head, theirs (from the "opt_crc" section, or, a file written before it, read once now) and the CRC after them; the
 * net keeps theirs for when the state is read back. Read through, their CRC must be the one "opt_crc" gives. */
static nmz_status file_crc(nmz_reader *r, nmz_net *net, uint32_t *out) {
    reader_ext *x = (reader_ext *)r;
    const uint64_t n = x->opt_len - (uint64_t)OPT_HEAD, after = x->count - x->opt_at - x->opt_len;
    uint32_t values = 0;
    *out = r->crc;
    if (!x->opt_skipped) {
        if (x->opt_seen && x->opt_crc_known && x->opt_crc != x->opt_crc_read)
            return r->err = nmz__fail(NMZ_ERR_FORMAT, "checksum mismatch: the file is corrupted");
        return NMZ_OK;
    }
    if (x->opt_crc_known)
        values = x->opt_crc;
    else if (crc_range(r->f, x->opt_at + OPT_HEAD, n, &values) != NMZ_OK)
        return r->err = nmz__fail(NMZ_ERR_FORMAT, "unexpected end of file");
    net->opt_file_crc = values;
    *out = nmz__crc32_shift(nmz__crc32_shift(x->opt_crc_before, n) ^ values, after) ^ r->crc;
    return NMZ_OK;
}

static nmz_status opt_file_fail(const nmz_net *net, const char *why) {
    return nmz__fail(NMZ_ERR_STATE, "the optimizer's state of this model stays in '%s' until training needs it, and %s: "
                                    "read the model again", net->opt_file, why);
}

/* the net's model file at its optimizer's state, the head read (it must be the one read with the model: the
 * optimizer, its step and the parameters' count), the reader at the values, their CRC from 0 */
static nmz_status opt_file_open(nmz_net *net, reader_ext *x, unsigned char *head) {
    memset(x, 0, sizeof *x);
    x->r.wide = net->opt_file_wide;
    if (!(x->r.f = nmz__fopen(net->opt_file, "rb"))) return opt_file_fail(net, "it cannot be opened any more");
    if (nmz__fseek64(x->r.f, net->opt_file_at, SEEK_SET) == 0 && get_bytes(&x->r, head, OPT_HEAD) == NMZ_OK &&
        le_u32(head) == (uint32_t)net->opt_kind &&
        ((uint64_t)le_u32(head + 8) << 32 | le_u32(head + 4)) == (uint64_t)net->opt_t &&
        le_u32(head + 12) == (uint32_t)net->n_params) {
        x->r.crc = 0;
        return NMZ_OK;
    }
    fclose(x->r.f);
    return opt_file_fail(net, k_opt_mismatch);
}

/* the state read into the net (its tensors stored), its values checked against their CRC: the first time they are */
nmz_status nmz__optimizer_read_back(nmz_net *net) {
    reader_ext x;
    unsigned char head[OPT_HEAD];
    nmz_status s;
    if ((s = opt_file_open(net, &x, head)) != NMZ_OK) return s;
    s = optimizer_values(&x.r, net, (uint32_t)net->opt_kind, 1);
    fclose(x.r.f);
    if (s != NMZ_OK || x.count != net->opt_file_len || x.r.crc != net->opt_file_crc)
        return opt_file_fail(net, k_opt_mismatch);
    nmz__net_forget_opt_file(net); /* the state is the stored one now */
    return NMZ_OK;
}

static nmz_status read_vocab(nmz_reader *r, nmz_net *net) {
    uint32_t n = 0, items = 0, i;
    uint32_t *cps = NULL;
    uint64_t *counts = NULL;
    nmz_read_u32(r, &n);
    if (nmz_read_u32(r, &items) != NMZ_OK) return r->err;
    if (n == 0 || n > NMZ_MAX_VOCAB || items > 1) return r->err = nmz__fail(NMZ_ERR_FORMAT, "corrupt vocab section");
    cps = malloc(n * sizeof *cps);
    counts = malloc(n * sizeof *counts);
    if (!cps || !counts) {
        free(cps);
        free(counts);
        return r->err = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    }
    for (i = 0; i < n; i++) {
        nmz_read_u32(r, &cps[i]);
        read_u64(r, &counts[i]);
    }
    if (r->err == NMZ_OK) {
        nmz_vocab_free(net->vocab);
        net->vocab = NULL;
        if (nmz_vocab_create(&net->vocab, (int)n, cps, counts, (int)items) != NMZ_OK)
            r->err = nmz__fail(NMZ_ERR_FORMAT, "corrupt vocab section (code points must be sorted and valid)");
    }
    free(cps);
    free(counts);
    return r->err;
}

static nmz_status read_train_ext(nmz_reader *r, nmz_net *net) {
    float vf = 0, clip = 0;
    uint32_t carry = 0, pat = 0;
    int64_t seq = 0;
    nmz_read_f32(r, &vf);
    nmz_read_f32(r, &clip);
    nmz_read_u32(r, &carry);
    nmz_read_size(r, &seq);
    if (nmz_read_u32(r, &pat) != NMZ_OK) return r->err;
    if (!(vf >= 0.0f && vf < 1.0f) || !(clip >= 0.0f) || carry > 1 || pat > (uint32_t)INT_MAX)
        return r->err = nmz__fail(NMZ_ERR_FORMAT, "corrupt train_ext section");
    net->train.val_fraction = vf;
    net->train.clip_norm = clip;
    net->train.carry_state = (int)carry;
    net->train.seq_len = seq;
    net->train.patience = (int)pat;
    return NMZ_OK;
}

static void read_data_source(nmz_reader *r, nmz_net *net, uint64_t len) {
    char *path = NULL;
    int64_t n = 0, i;
    uint64_t *h = NULL;
    if (read_str(r, &path) != NMZ_OK || nmz_read_size(r, &n) != NMZ_OK) {
        free(path);
        return;
    }
    if ((uint64_t)n > len / 8u) { /* (n hashes of 8 bytes in the section) */
        free(path);
        r->err = nmz__fail(NMZ_ERR_FORMAT, "corrupt data_source section");
        return;
    }
    if (n && !(h = malloc((size_t)n * sizeof *h))) {
        free(path);
        r->err = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
        return;
    }
    for (i = 0; i < n && r->err == NMZ_OK; i++) {
        read_u64(r, &h[i]);
        if (i && h[i] <= h[i - 1]) r->err = nmz__fail(NMZ_ERR_FORMAT, "corrupt data_source section (unsorted)");
    }
    if (r->err != NMZ_OK) {
        free(path);
        free(h);
        return;
    }
    free(net->data_path);
    net->data_path = NULL;
    if (*path)
        net->data_path = path;
    else
        free(path);
    nmz__net_set_item_hashes(net, h, n);
}

static nmz_status read_sections(nmz_reader *r, nmz_net *net, int *rel_seen) {
    uint32_t n = 0, i;
    uint64_t len = 0;
    if (nmz_read_u32(r, &n) != NMZ_OK) return r->err; /* (a corrupt count ends at the end of the file) */
    for (i = 0; i < n; i++) {
        char *tag = NULL;
        size_t before;
        if (read_str(r, &tag) != NMZ_OK) return r->err;
        if (read_sz(r, &len) != NMZ_OK) {
            free(tag);
            return r->err;
        }
        before = ((reader_ext *)r)->count;
        if (!strcmp(tag, "normalize"))
            read_normalize(r, net);
        else if (!strcmp(tag, "optimizer"))
            read_optimizer(r, net, len);
        else if (!strcmp(tag, "opt_crc")) { /* the CRC-32 of the optimizer section's bytes (file_crc) */
            reader_ext *x = (reader_ext *)r;
            if (len != 4 || x->opt_crc_known)
                r->err = nmz__fail(NMZ_ERR_FORMAT, "corrupt opt_crc section");
            else if (nmz_read_u32(r, &x->opt_crc) == NMZ_OK)
                x->opt_crc_known = 1;
        }
        else if (!strcmp(tag, "opt_state")) { /* a structure file's: what nmz_net_optimizer_state reports */
            uint32_t k = 0;
            uint64_t t = 0;
            nmz_read_u32(r, &k);
            if (read_u64(r, &t) == NMZ_OK) {
                if (k >= NMZ_OPT_COUNT || t > (uint64_t)INT64_MAX)
                    r->err = nmz__fail(NMZ_ERR_FORMAT, "corrupt opt_state section");
                net->opt_kind = (int)k;
                net->opt_t = (int64_t)t;
            }
        }
        else if (!strcmp(tag, "vocab"))
            read_vocab(r, net);
        else if (!strcmp(tag, "train_ext"))
            read_train_ext(r, net);
        else if (!strcmp(tag, "train_ext2")) {
            float wd = 0;
            uint32_t all = 0;
            int64_t warm = 0;
            nmz_read_f32(r, &wd);
            nmz_read_u32(r, &all);
            if (nmz_read_size(r, &warm) == NMZ_OK) {
                if (!(wd >= 0.0f && wd < 10.0f) || all > 1)
                    r->err = nmz__fail(NMZ_ERR_FORMAT, "corrupt train_ext2 section");
                net->train.weight_decay = wd;
                net->train.decay_all = (int)all;
                net->train.warmup_steps = warm;
            }
        }
        else if (!strcmp(tag, "train_rel")) {
            float mf = 0, wf = 0;
            *rel_seen = 1;
            nmz_read_f32(r, &mf);
            if (nmz_read_f32(r, &wf) == NMZ_OK) {
                if (!(mf >= 0.0f && mf <= 1.0f) || !(wf >= 0.0f && wf <= 1.0f))
                    r->err = nmz__fail(NMZ_ERR_FORMAT, "corrupt train_rel section");
                net->train.min_lr_fraction = mf;
                net->train.warmup_fraction = wf;
            }
        }
        else if (!strcmp(tag, "data_source"))
            read_data_source(r, net, len);
        else if (!strcmp(tag, "norm_groups")) {
            uint32_t g = 0;
            if (nmz_read_u32(r, &g) == NMZ_OK) {
                if (g > 1) r->err = nmz__fail(NMZ_ERR_FORMAT, "corrupt norm_groups section");
                net->norm_per_element = (int)g;
            }
        }
        else if (!strcmp(tag, "lr_steps")) {
            uint32_t ns = 0, k, ep = 0;
            float lr = 0, *rates = NULL;
            int *epochs = NULL;
            /* (any number of steps since 2.3.0, the section's length checked against the file's: 16 at most before;
             * more than 16 come in format 4) */
            if (nmz_read_u32(r, &ns) == NMZ_OK && (ns < 1 || (uint64_t)ns * 8u != len - 4u))
                r->err = nmz__fail(NMZ_ERR_FORMAT, "corrupt lr_steps section");
            if (r->err == NMZ_OK && (!(rates = malloc((size_t)ns * sizeof *rates)) ||
                                     !(epochs = malloc((size_t)ns * sizeof *epochs))))
                r->err = nmz__fail(NMZ_ERR_NOMEM, "out of memory for %" PRIu32 " steps of the learning rate", ns);
            for (k = 0; k < ns && r->err == NMZ_OK; k++) {
                nmz_read_f32(r, &lr);
                if (nmz_read_u32(r, &ep) != NMZ_OK) break;
                if (!(lr > 0.0f) || !isfinite(lr) || ep > (uint32_t)INT_MAX) {
                    r->err = nmz__fail(NMZ_ERR_FORMAT, "corrupt lr_steps section");
                    break;
                }
                rates[k] = lr;
                epochs[k] = (int)ep;
            }
            if (r->err == NMZ_OK) { /* (the steps the net's own: copied into its list, the options' given back) */
                nmz_train_opts t = net->train;
                if (nmz_lr_steps_set(&t, (int64_t)ns, rates, epochs) != NMZ_OK) r->err = nmz__last_status();
                t.schedule = net->train.schedule; /* (the header's: a steps section of another schedule stays unused) */
                t.learning_rate = net->train.learning_rate;
                if (r->err == NMZ_OK && nmz__net_set_train(net, &t) != NMZ_OK) r->err = nmz__last_status();
                nmz_train_opts_free(&t);
            }
            free(rates);
            free(epochs);
        }
        else if (!strcmp(tag, "bpe")) {
            nmz_bpe *b = NULL;
            if (nmz__bpe_read(&b, r, get_bytes) != NMZ_OK) r->err = nmz__last_status();
            nmz_bpe_free(net->bpe);
            net->bpe = b;
        }
        else if (!strcmp(tag, "bpe_recipe")) { /* how `new --bpe` built the tokenizer read before it */
            if (!net->bpe) r->err = nmz__fail(NMZ_ERR_FORMAT, "corrupt file: a bpe_recipe section without a tokenizer");
            else if (nmz__bpe_recipe_read(net->bpe, r, get_bytes, len) != NMZ_OK) r->err = nmz__last_status();
        }
        else if (!strcmp(tag, "loss")) {
            nmz_status ls = nmz__loss_section_read(net, r); /* checked against the header's loss after the sections */
            if (ls != NMZ_OK && r->err == NMZ_OK) r->err = ls;
        }
        else if (!strcmp(tag, "generate")) { /* generation settings */
            int64_t gl = 0;
            float gt = 0;
            char *ge = NULL;
            nmz_read_size(r, &gl);
            nmz_read_f32(r, &gt);
            if (r->err == NMZ_OK && read_str(r, &ge) == NMZ_OK) {
                if (!(gt >= 0.0f) || !isfinite(gt))
                    r->err = nmz__fail(NMZ_ERR_FORMAT, "corrupt generate section");
                else {
                    net->gen_length = gl;
                    net->gen_temperature = gt;
                    free(net->gen_end);
                    net->gen_end = ge && *ge ? ge : NULL;
                    if (net->gen_end) ge = NULL;
                }
            }
            free(ge);
        }
        else if (!strcmp(tag, "chat")) { /* the chat turn format */
            char *u = NULL, *a = NULL;
            if (read_str(r, &u) == NMZ_OK && read_str(r, &a) == NMZ_OK) {
                free(net->chat_user);
                free(net->chat_agent);
                net->chat_user = u && *u ? u : NULL;
                net->chat_agent = a && *a ? a : NULL;
                if (net->chat_user) u = NULL;
                if (net->chat_agent) a = NULL;
            }
            free(u);
            free(a);
        }
        else if (!strcmp(tag, "context")) { /* (round 6d) the context layout */
            char *l = NULL, *it = NULL;
            int64_t k = 0;
            if (read_str(r, &l) == NMZ_OK && read_str(r, &it) == NMZ_OK) {
                nmz_read_size(r, &k);
                if (r->err == NMZ_OK && k < 0) r->err = nmz__fail(NMZ_ERR_FORMAT, "corrupt context section");
                if (r->err == NMZ_OK) {
                    free(net->ctx_layout);
                    free(net->ctx_item);
                    net->ctx_layout = l && *l ? l : NULL;
                    net->ctx_item = it && *it ? it : NULL;
                    net->ctx_k = k;
                    if (net->ctx_layout) l = NULL;
                    if (net->ctx_item) it = NULL;
                }
            }
            free(l);
            free(it);
        }
        else if (!strcmp(tag, "app_data")) { /* the program's own text */
            char *t = NULL;
            if (read_str(r, &t) == NMZ_OK) {
                free(net->app_data);
                net->app_data = t && *t ? t : NULL;
                if (net->app_data) t = NULL;
            }
            free(t);
        }
        else if (!strcmp(tag, "resume")) { /* a checkpoint inside an epoch */
            nmz__resume_state c;
            uint32_t ver = 0, ep = 0, part = 0, meas = 0;
            uint64_t b = 0;
            int64_t clip = 0;
            memset(&c, 0, sizeof c);
            nmz_read_u32(r, &ver);
            nmz_read_u32(r, &ep);
            read_u64(r, &b);
            nmz_read_u32(r, &part);
            read_u64(r, &c.rng0.state);
            read_u64(r, &c.rng0.inc);
            nmz_read_u32(r, &meas);
            nmz_read_f64(r, &c.sum);
            nmz_read_f64(r, &c.weight);
            nmz_read_f64(r, &c.right);
            nmz_read_f64(r, &c.rows);
            if (nmz_read_size(r, &clip) == NMZ_OK) {
                if (ver != 1 || ep < 1 || ep > 0x7fffffffu || b < 1 || b > (uint64_t)INT64_MAX || part > 0x7fffffffu)
                    r->err = nmz__fail(NMZ_ERR_FORMAT, "corrupt resume section");
                c.epoch = (int)ep;
                c.batch = (int64_t)b;
                c.part = (int)part;
                c.measured = meas != 0;
                c.clipped = clip;
                c.valid = r->err == NMZ_OK;
                net->resumed = c;
            }
        }
        else if (!strcmp(tag, "diffusion")) {
            uint32_t t = 0, sc = 0, pr = 0;
            float drop = 0.0f;
            nmz_read_u32(r, &t);
            nmz_read_u32(r, &sc);
            nmz_read_u32(r, &pr);
            if (nmz_read_f32(r, &drop) == NMZ_OK) {
                if (t < 2 || t > (uint32_t)INT_MAX || sc >= NMZ_NOISE_SCHEDULE_COUNT || pr != 0 || !(drop >= 0.0f && drop < 1.0f))
                    r->err = nmz__fail(NMZ_ERR_FORMAT, "corrupt diffusion section");
                net->diff.timesteps = (int)t;
                net->diff.schedule = (nmz_noise_schedule)sc;
                net->diff.predicts = (int)pr;
                net->diff.text_drop = drop;
                net->diffusion = r->err == NMZ_OK;
            }
        }
        else if (!strcmp(tag, "text_norm")) {
            uint32_t f = 0;
            if (nmz_read_u32(r, &f) == NMZ_OK) {
                if (!net->vocab || (f & ~NMZ_TEXT_NORMALIZE_ALL))
                    r->err = nmz__fail(NMZ_ERR_FORMAT, "corrupt text_norm section");
                else
                    net->vocab->normalize = f;
            }
        }
        else { /* unknown: skip (written by a newer NeuroMZ) */
            unsigned char buf[256];
            uint64_t left = len;
            while (left > 0 && r->err == NMZ_OK) {
                size_t chunk = left < sizeof buf ? (size_t)left : sizeof buf;
                get_bytes(r, buf, chunk);
                left -= chunk;
            }
        }
        if (r->err == NMZ_OK && ((reader_ext *)r)->count - before != len)
            r->err = nmz__fail(NMZ_ERR_FORMAT, "section '%s' has the wrong length", tag);
        free(tag);
        if (r->err != NMZ_OK) return r->err;
    }
    return NMZ_OK;
}

/* how load_body reads: every value (LOAD_FULL); measuring, up to the layers and their optimizer state, *out
 * staying NULL (LOAD_MEASURE); or the whole file with nothing allocated for the values, which are passed over:
 * a structure-only net (LOAD_STRUCTURE). The last two run between nmz__measure_begin and nmz__measure_end. */
enum { LOAD_FULL, LOAD_MEASURE, LOAD_STRUCTURE, LOAD_OFFSETS };

static nmz_status load_body(nmz_reader *r, nmz_net **out, int mode) {
    unsigned char magic[8] = {0};
    uint32_t version = 0, flags = 0, in_rank = 0, loss = 0, n_classes = 0, n_layers = 0, u = 0;
    int rel_seen = 0; /* a train_rel section was read */
    const int zero_epochs = 0; /* (the header's check of a steps schedule: one step until its section is read) */
    uint64_t st = 0, inc = 0, step = 0, sz = 0;
    int64_t in_shape[NMZ_MAX_RANK];
    nmz_train_opts o;
    nmz_net *net = NULL;
    nmz_status s;
    uint32_t i, j, d;

    if (get_bytes(r, magic, sizeof magic) != NMZ_OK || memcmp(magic, k_magic, sizeof magic) != 0) {
        if (memcmp(magic, "1.", 2) == 0)
            return nmz__fail(NMZ_ERR_FORMAT, "this looks like a NeuroMZ v1 file; v1 files cannot be loaded by v2");
        return nmz__fail(NMZ_ERR_FORMAT, "not a NeuroMZ model file (bad magic number)");
    }
    nmz_read_u32(r, &version);
    nmz_read_u32(r, &flags);
    if (r->err) return r->err;
    if (version < 2 || version > NMZ_FORMAT_WIDE)
        return nmz__fail(NMZ_ERR_FORMAT, "unsupported format version %u (this build reads versions 2 to %u)",
                         version, NMZ_FORMAT_WIDE);
    r->wide = version >= NMZ_FORMAT_WIDE;
    if (flags & ~(uint32_t)NMZ__FILE_STRUCTURE) return nmz__fail(NMZ_ERR_FORMAT, "unsupported format flags 0x%x", flags);
    if (nmz_read_u32(r, &in_rank) != NMZ_OK) return r->err;
    if (in_rank < 1 || in_rank > NMZ_MAX_RANK - 1) return nmz__fail(NMZ_ERR_FORMAT, "corrupt input rank %u", in_rank);
    for (i = 0; i < in_rank; i++) {
        if (read_sz(r, &sz) != NMZ_OK) return r->err;
        if (sz == 0 && i != 0) return nmz__fail(NMZ_ERR_FORMAT, "corrupt input shape");
        in_shape[i] = (int64_t)sz;
    }
    nmz_read_u32(r, &loss);
    read_u64(r, &st);
    read_u64(r, &inc);
    read_u64(r, &step);
    o = nmz_train_defaults(); /* format 2 has no optimizer/schedule fields */
    nmz_read_u32(r, &u);
    o.max_epochs = (int)u;
    read_sz(r, &sz);
    o.batch_size = (int64_t)sz;
    nmz_read_f32(r, &o.learning_rate);
    nmz_read_f32(r, &o.momentum);
    nmz_read_u32(r, &u);
    o.shuffle = u != 0;
    nmz_read_f64(r, &o.target_loss);
    if (version >= 3) {
        uint32_t opt = 0, sched = 0, step_sz = 0;
        nmz_read_u32(r, &opt);
        nmz_read_f32(r, &o.beta1);
        nmz_read_f32(r, &o.beta2);
        nmz_read_f32(r, &o.epsilon);
        nmz_read_u32(r, &sched);
        nmz_read_u32(r, &step_sz);
        nmz_read_f32(r, &o.gamma);
        nmz_read_f32(r, &o.min_lr);
        if (opt >= NMZ_OPT_COUNT || sched >= NMZ_SCHED_COUNT || step_sz > 0x7fffffffu)
            return nmz__fail(NMZ_ERR_FORMAT, "corrupt training configuration");
        o.optimizer = (nmz_optimizer)opt;
        o.schedule = (nmz_schedule)sched;
        o.step_size = (int)step_sz;
    }
    if (r->err) return r->err;
    if (loss >= NMZ_LOSS_COUNT)
        return nmz__fail(NMZ_ERR_FORMAT, "unknown loss id %u (corrupt, or written by a newer NeuroMZ?)", loss);
    if ((inc & 1u) == 0 || u > 1 || o.max_epochs < 0 || o.batch_size < 0 || step > (uint64_t)INT64_MAX)
        return nmz__fail(NMZ_ERR_FORMAT, "corrupt header");
    if (o.schedule == NMZ_SCHED_STEPS) { /* its steps come in the "lr_steps" section, checked after the sections */
        o.n_lr_steps = 1;
        o.lr_steps = &o.learning_rate;
        o.lr_step_epochs = &zero_epochs;
    }
    if (nmz__train_opts_validate(&o) != NMZ_OK) /* (nmz__fail formats its arguments before the old text goes) */
        return nmz__fail(NMZ_ERR_FORMAT, "corrupt training configuration: %s", nmz_last_error());
    o.n_lr_steps = 0; /* until its section is read */
    o.lr_steps = NULL;
    o.lr_step_epochs = NULL;
    o.lr_steps_own = NULL;

    if ((s = nmz_net_create(&net, (int)in_rank, in_shape, 0)) != NMZ_OK) return s;
    net->rng.state = st;
    net->rng.inc = inc;
    net->step = (int64_t)step;
    net->train = o;
    /* huber, gaussian_nll and heads take their heads from the "loss" section:
     * set after the sections are read (nmz__loss_after_load) */
    net->loss = NMZ__HOST_LOSS(loss) ? NMZ_LOSS_MSE : (nmz_loss)loss;

    if (nmz_read_u32(r, &n_classes) != NMZ_OK) goto fail;
    if (n_classes > (uint32_t)INT_MAX) {
        nmz__fail(NMZ_ERR_FORMAT, "corrupt class count");
        goto fail;
    }
    if (n_classes > 0) { /* the names grow as they are read (a corrupt count ends at the end of the file) */
        uint32_t cap = n_classes < 1024u ? n_classes : 1024u;
        net->class_names = calloc(cap, sizeof *net->class_names);
        if (!net->class_names) {
            nmz__fail(NMZ_ERR_NOMEM, "out of memory");
            goto fail;
        }
        for (i = 0; i < n_classes; i++) {
            if (i == cap) {
                uint32_t nc = cap > n_classes / 2 ? n_classes : cap * 2;
                char **q = realloc(net->class_names, (size_t)nc * sizeof *q);
                if (!q) {
                    nmz__fail(NMZ_ERR_NOMEM, "out of memory (%u class names)", n_classes);
                    goto fail;
                }
                memset(q + cap, 0, (size_t)(nc - cap) * sizeof *q);
                net->class_names = q;
                cap = nc;
            }
            if (read_str(r, &net->class_names[i]) != NMZ_OK) goto fail;
            net->n_classes = (int)i + 1;
        }
    }

    if (nmz_read_u32(r, &n_layers) != NMZ_OK) goto fail;
    if (n_layers == 0 || n_layers > INT_MAX) {
        nmz__fail(NMZ_ERR_FORMAT, "corrupt layer count %u", n_layers);
        goto fail;
    }
    for (i = 0; i < n_layers; i++) {
        char *type = NULL;
        const nmz_layer_ops *ops;
        nmz_layer *layer = NULL;
        uint64_t cfg_len = 0;
        uint32_t np = 0;
        int whole = 0;
        if (read_str(r, &type) != NMZ_OK) goto fail;
        ops = nmz_layer_ops_find(type);
        if (!ops) {
            nmz__fail(NMZ_ERR_FORMAT, "unknown layer type '%s' (written by a newer NeuroMZ?)", type);
            free(type);
            goto fail;
        }
        free(type);
        if (read_sz(r, &cfg_len) != NMZ_OK) goto fail;
        if ((s = load_config(r, ops, cfg_len, &layer, &whole)) != NMZ_OK) {
            if (r->err == NMZ_OK) r->err = s;
            goto fail;
        }
        if (!whole) {
            nmz_layer_free(layer);
            nmz__fail(NMZ_ERR_FORMAT, "layer %u config has the wrong length", i);
            goto fail;
        }
        if ((s = nmz_net_add(net, layer)) != NMZ_OK) {
            r->err = s;
            goto fail;
        }
        layer = net->layers[net->n_layers - 1];
        if (nmz_read_u32(r, &np) != NMZ_OK) goto fail;
        if ((int)np != nmz_layer_param_count(layer)) {
            nmz__fail(NMZ_ERR_FORMAT, "layer %u: expected %d parameters, file has %u", i,
                      nmz_layer_param_count(layer), np);
            goto fail;
        }
        for (j = 0; j < np; j++) {
            nmz_tensor *v = nmz__param(layer, (int)j).value;
            char *name = NULL;
            uint32_t rank = 0;
            int ok;
            if (read_str(r, &name) != NMZ_OK) goto fail;
            ok = strcmp(name, nmz_layer_param_name(layer, (int)j)) == 0;
            free(name);
            if (nmz_read_u32(r, &rank) != NMZ_OK) goto fail;
            ok = ok && (int)rank == v->rank;
            for (d = 0; ok && d < rank; d++) {
                if (read_sz(r, &sz) != NMZ_OK) goto fail;
                ok = sz == (uint64_t)v->shape[d];
            }
            if (!ok) {
                nmz__fail(NMZ_ERR_FORMAT, "layer %u parameter %u does not match the layer's shape", i, j);
                goto fail;
            }
            if (mode == LOAD_OFFSETS) { /* where the values are, passed over unread (the explorer reads slices) */
                reader_ext *x = (reader_ext *)r;
                const int64_t bytes = nmz__mul64(v->size, 4);
                if (x->n_offs == x->cap_offs) {
                    int64_t nc = x->cap_offs ? 2 * x->cap_offs : 64, *q = NULL;
                    if ((uint64_t)nc <= SIZE_MAX / sizeof *q) q = realloc(x->offs, (size_t)nc * sizeof *q);
                    if (!q) {
                        r->err = nmz__fail(NMZ_ERR_NOMEM, "out of memory");
                        goto fail;
                    }
                    x->offs = q;
                    x->cap_offs = nc;
                }
                x->offs[x->n_offs++] = (int64_t)x->count;
                if (bytes < 0 || nmz__fseek64(r->f, bytes, SEEK_CUR) != 0) {
                    r->err = nmz__fail(NMZ_ERR_FORMAT, "unexpected end of file (truncated model?)");
                    goto fail;
                }
                x->count += (size_t)bytes;
            } else if (!(flags & NMZ__FILE_STRUCTURE)) { /* a structure file has no values */
                if (read_f32s(r, nmz__hw(v), (size_t)v->size) != NMZ_OK) goto fail;
            }
        }
    }
    if ((s = nmz__net_finish_build(net)) != NMZ_OK) { /* (training's state shaped, not allocated) */
        r->err = s;
        goto fail;
    }
    if (mode == LOAD_MEASURE) { /* the memory is known: no more is needed */
        nmz_net_free(net);
        return r->err;
    }
    if (version >= 3 && read_sections(r, net, &rel_seen) != NMZ_OK) goto fail;
    if (!rel_seen) /* written before the shares were stored: a new model's of its kind */
        nmz__schedule_shares(net->train.schedule, net->vocab || net->bpe, nmz__net_has_blocks(net),
                             &net->train.min_lr_fraction, &net->train.warmup_fraction);
    if (net->train.schedule == NMZ_SCHED_STEPS && nmz__train_opts_validate(&net->train) != NMZ_OK) {
        nmz__fail(NMZ_ERR_FORMAT, "corrupt training configuration: the steps schedule without its lr_steps section");
        goto fail;
    }
    if ((s = nmz__loss_after_load(net, loss)) != NMZ_OK) {
        r->err = s;
        goto fail;
    }
    if (mode == LOAD_OFFSETS) { /* the values were passed over: no checksum to compare, only its place */
        unsigned char b[4];
        if (fread(b, 1, 4, r->f) != 4) {
            nmz__fail(NMZ_ERR_FORMAT, "unexpected end of file (missing checksum)");
            goto fail;
        }
        if (fgetc(r->f) != EOF) {
            nmz__fail(NMZ_ERR_FORMAT, "unexpected data after the end of the model");
            goto fail;
        }
    } else {
        uint32_t expect = 0, stored = 0;
        unsigned char b[4];
        if (file_crc(r, net, &expect) != NMZ_OK) goto fail;
        if (fread(b, 1, 4, r->f) != 4) {
            nmz__fail(NMZ_ERR_FORMAT, "unexpected end of file (missing checksum)");
            goto fail;
        }
        stored = (uint32_t)b[0] | (uint32_t)b[1] << 8 | (uint32_t)b[2] << 16 | (uint32_t)b[3] << 24;
        if (stored != expect) {
            nmz__fail(NMZ_ERR_FORMAT, "checksum mismatch: the file is corrupted");
            goto fail;
        }
        if (fgetc(r->f) != EOF) {
            nmz__fail(NMZ_ERR_FORMAT, "unexpected data after the end of the model");
            goto fail;
        }
    }
    if (mode == LOAD_STRUCTURE || mode == LOAD_OFFSETS) {
        net->structure_only = 1; /* its tensors are shaped, nothing is allocated */
    } else if (flags & NMZ__FILE_STRUCTURE) { /* no values to compute with: no gradients or optimizer state either */
        if ((s = nmz_net_drop_training_state(net)) != NMZ_OK) {
            r->err = s;
            goto fail;
        }
        net->structure_only = 1;
    }
    *out = net;
    return NMZ_OK;
fail:
    nmz_net_free(net);
    return r->err != NMZ_OK ? r->err : NMZ_ERR_FORMAT;
}

nmz_status nmz_net_load(nmz_net **out, const char *path) {
    reader_ext x;
    nmz_status s;
    size_t need;
    if (!out || !path) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    *out = NULL;
    memset(&x, 0, sizeof x);
    x.r.f = nmz__fopen(path, "rb");
    if (!x.r.f) return nmz__open_fail(path, errno);
    /* first measured (its weights: training's state is allocated when training needs it), then read when it fits;
     * the optimizer's state stays in the file */
    nmz__measure_begin();
    s = load_body(&x.r, out, LOAD_MEASURE);
    need = nmz__measure_end();
    if (s == NMZ_OK) s = nmz__host_memory_check(need, "the model (its weights)");
    if (s == NMZ_OK) {
        FILE *f = x.r.f;
        memset(&x, 0, sizeof x);
        x.r.f = f;
        x.path = path;
        rewind(f);
        s = load_body(&x.r, out, LOAD_FULL);
    }
    fclose(x.r.f);
    return s;
}

nmz_status nmz_net_load_structure(nmz_net **out, const char *path) {
    reader_ext x;
    nmz_status s;
    if (!out || !path) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    *out = NULL;
    memset(&x, 0, sizeof x);
    x.r.f = nmz__fopen(path, "rb");
    if (!x.r.f) return nmz__open_fail(path, errno);
    nmz__measure_begin(); /* the values are passed over: nothing is allocated for them */
    s = load_body(&x.r, out, LOAD_STRUCTURE);
    nmz__measure_end();
    fclose(x.r.f);
    return s;
}

nmz_status nmz__load_offsets(const char *path, nmz_net **out, int64_t **offsets, int64_t *n) {
    reader_ext x;
    nmz_status s;
    unsigned char head[16];
    *out = NULL;
    *offsets = NULL;
    *n = 0;
    memset(&x, 0, sizeof x);
    x.r.f = nmz__fopen(path, "rb");
    if (!x.r.f) return nmz__open_fail(path, errno);
    /* a structure file has no values to read a slice of: said before anything else is read */
    if (fread(head, 1, sizeof head, x.r.f) == sizeof head && !memcmp(head, k_magic, sizeof k_magic) &&
        (le_u32(head + 12) & NMZ__FILE_STRUCTURE)) {
        fclose(x.r.f);
        return nmz__fail(NMZ_ERR_STATE, "'%s' is a model's structure without its parameters: it has no weights to "
                                        "read", path);
    }
    rewind(x.r.f);
    x.path = path; /* (the optimizer's state passed over, as a full read does) */
    nmz__measure_begin(); /* the values stay in the file: nothing is allocated for them */
    s = load_body(&x.r, out, LOAD_OFFSETS);
    nmz__measure_end();
    fclose(x.r.f);
    if (s != NMZ_OK) {
        free(x.offs);
        return s;
    }
    *offsets = x.offs;
    *n = x.n_offs;
    return NMZ_OK;
}

/* ---------------------------------------------------------- copying a file
 * A model file copied piece by piece, without its optimizer state (NMZ_SAVE_NO_OPTIMIZER) or without its values
 * (NMZ_SAVE_STRUCTURE): what it keeps passes through one small buffer, so the memory does not grow with the
 * model. The source's layout and checksum are checked as it is read; the copy is the file nmz_net_save_ex
 * writes of the loaded model, with its own checksum. A structure copy keeps which optimizer the state belonged to
 * and Adam's step (the "opt_state" section) in the place of the state. */

/* n bytes on: written (keep) or passed over */
static nmz_status pass_bytes(nmz_reader *r, nmz_writer *w, uint64_t n, int keep) {
    unsigned char b[1 << 16];
    while (n && r->err == NMZ_OK && w->err == NMZ_OK) {
        size_t k = n < sizeof b ? (size_t)n : sizeof b;
        if (get_bytes(r, b, k) != NMZ_OK) break;
        if (keep) put_bytes(w, b, k);
        n -= k;
    }
    return r->err != NMZ_OK ? r->err : w->err;
}

static nmz_status copy_u32(nmz_reader *r, nmz_writer *w, uint32_t *v) {
    uint32_t x = 0;
    if (nmz_read_u32(r, &x) != NMZ_OK) return r->err;
    if (v) *v = x;
    return nmz_write_u32(w, x);
}

/* a size, in the file's format (the copy's is the source's) */
static nmz_status copy_sz(nmz_reader *r, nmz_writer *w, uint64_t *v) {
    uint64_t x = 0;
    if (read_sz(r, &x) != NMZ_OK) return r->err;
    if (v) *v = x;
    return r->wide ? write_u64(w, x) : nmz_write_u32(w, (uint32_t)x);
}

static nmz_status copy_str(nmz_reader *r, nmz_writer *w, char **out) {
    char *s = NULL;
    if (read_str(r, &s) != NMZ_OK) return r->err;
    write_str(w, s);
    if (out) *out = s;
    else free(s);
    return w->err;
}

/* a size read ahead in a file of format 3 (u32) or 4 (u64): 0 at its end */
static int peek_sz(FILE *f, int wide, uint64_t *v) {
    unsigned char b[8];
    const size_t k = wide ? 8u : 4u;
    if (fread(b, 1, k, f) != k) return 0;
    *v = le_u32(b) | (wide ? (uint64_t)le_u32(b + 4) << 32 : 0u);
    return *v <= (uint64_t)INT64_MAX;
}

/* the sections after this point: how many have tag (read ahead, the reader put back where it was) */
static uint32_t count_sections(FILE *f, int wide, uint32_t n, const char *tag) {
    int64_t at = nmz__ftell64(f);
    uint32_t i, found = 0;
    for (i = 0; i < n; i++) {
        char t[16] = ""; /* the tags looked for are short: a longer one is no match, passed over */
        uint64_t tl, len;
        if (!peek_sz(f, wide, &tl)) break;
        if (tl < sizeof t) {
            if (fread(t, 1, (size_t)tl, f) != tl) break;
        } else if (nmz__fseek64(f, (int64_t)tl, SEEK_CUR)) {
            break;
        }
        if (!peek_sz(f, wide, &len)) break;
        found += !strcmp(t, tag);
        if (nmz__fseek64(f, (int64_t)len, SEEK_CUR)) break;
    }
    nmz__fseek64(f, at, SEEK_SET);
    return found;
}

static nmz_status copy_body(nmz_reader *r, nmz_writer *w, unsigned keep) {
    unsigned char magic[8];
    uint32_t version = 0, flags = 0, in_rank = 0, n = 0, i, j, d, np = 0, rank = 0, n_sec = 0;
    uint64_t u = 0;
    int structure = (keep & NMZ_SAVE_STRUCTURE) != 0, slim = structure || (keep & NMZ_SAVE_NO_OPTIMIZER);
    if (get_bytes(r, magic, sizeof magic) != NMZ_OK || memcmp(magic, k_magic, sizeof magic))
        return nmz__fail(NMZ_ERR_FORMAT, "not a NeuroMZ model file (bad magic number)");
    put_bytes(w, magic, sizeof magic);
    nmz_read_u32(r, &version);
    if (nmz_read_u32(r, &flags) != NMZ_OK) return r->err;
    if (version < 2 || version > NMZ_FORMAT_WIDE)
        return nmz__fail(NMZ_ERR_FORMAT, "unsupported format version %u (this build reads versions 2 to %u)", version,
                         NMZ_FORMAT_WIDE);
    if (flags & ~(uint32_t)NMZ__FILE_STRUCTURE) return nmz__fail(NMZ_ERR_FORMAT, "unsupported format flags 0x%x", flags);
    r->wide = w->wide = version >= NMZ_FORMAT_WIDE; /* (the copy keeps the source's format) */
    nmz_write_u32(w, version);
    nmz_write_u32(w, flags | (structure ? NMZ__FILE_STRUCTURE : 0u));
    if (copy_u32(r, w, &in_rank) != NMZ_OK) return r->err;
    if (in_rank < 1 || in_rank > NMZ_MAX_RANK - 1) return nmz__fail(NMZ_ERR_FORMAT, "corrupt input rank %u", in_rank);
    for (i = 0; i < in_rank; i++) copy_sz(r, w, NULL);
    /* loss, the generator (2 x u64), the step (u64), epochs; the batch (a size); lr, momentum, shuffle, the target
     * loss (f64); format 3: the optimizer, beta1, beta2, epsilon, the schedule, its step, gamma, min_lr */
    if (pass_bytes(r, w, 32, 1) != NMZ_OK || copy_sz(r, w, NULL) != NMZ_OK ||
        pass_bytes(r, w, 20 + (version >= 3 ? 32 : 0), 1) != NMZ_OK)
        return r->err != NMZ_OK ? r->err : w->err;
    if (copy_u32(r, w, &n) != NMZ_OK) return r->err;
    if (n > (uint32_t)INT_MAX) return nmz__fail(NMZ_ERR_FORMAT, "corrupt class count");
    for (i = 0; i < n; i++)
        if (copy_str(r, w, NULL) != NMZ_OK) return r->err;
    if (copy_u32(r, w, &n) != NMZ_OK) return r->err;
    if (n == 0 || n > INT_MAX) return nmz__fail(NMZ_ERR_FORMAT, "corrupt layer count %u", n);
    for (i = 0; i < n; i++) { /* type, config, then each parameter's name, shape and values */
        if (copy_str(r, w, NULL) != NMZ_OK || copy_sz(r, w, &u) != NMZ_OK || pass_bytes(r, w, u, 1) != NMZ_OK ||
            copy_u32(r, w, &np) != NMZ_OK)
            return r->err != NMZ_OK ? r->err : w->err;
        for (j = 0; j < np; j++) {
            uint64_t size = 1;
            if (copy_str(r, w, NULL) != NMZ_OK || copy_u32(r, w, &rank) != NMZ_OK) return r->err;
            if (rank > NMZ_MAX_RANK) return nmz__fail(NMZ_ERR_FORMAT, "layer %u: corrupt parameter rank", i);
            for (d = 0; d < rank; d++) {
                if (copy_sz(r, w, &u) != NMZ_OK) return r->err;
                if (u == 0 || size > (uint64_t)INT64_MAX / 4u / u) /* (its values' bytes counted in a uint64_t) */
                    return nmz__fail(NMZ_ERR_FORMAT, "layer %u: corrupt parameter shape", i);
                size *= u;
            }
            if (!(flags & NMZ__FILE_STRUCTURE) && pass_bytes(r, w, size * 4, !structure) != NMZ_OK)
                return r->err != NMZ_OK ? r->err : w->err;
        }
    }
    if (version >= 3) { /* the sections: the optimizer's state and its CRC left out (a structure keeps its kind and
                          * step) */
        uint32_t drop = 0;
        if (nmz_read_u32(r, &n_sec) != NMZ_OK) return r->err;
        if (slim)
            drop = count_sections(r->f, r->wide, n_sec, "opt_crc") +
                   (structure ? 0u : count_sections(r->f, r->wide, n_sec, "optimizer"));
        nmz_write_u32(w, n_sec - drop);
        for (i = 0; i < n_sec; i++) {
            char *tag = NULL;
            uint64_t len = 0;
            if (read_str(r, &tag) != NMZ_OK || read_sz(r, &len) != NMZ_OK) {
                free(tag);
                return r->err;
            }
            if (slim && !strcmp(tag, "optimizer")) {
                if (structure) { /* what the state was: its kind (u32) and step (u64), not the state */
                    unsigned char head[12];
                    if (len < sizeof head || get_bytes(r, head, sizeof head) != NMZ_OK) {
                        free(tag);
                        return r->err != NMZ_OK ? r->err : nmz__fail(NMZ_ERR_FORMAT, "corrupt optimizer section");
                    }
                    write_str(w, "opt_state");
                    write_sz(w, sizeof head, UINT32_MAX);
                    put_bytes(w, head, sizeof head);
                    len -= sizeof head;
                }
                pass_bytes(r, w, len, 0);
            } else if (slim && !strcmp(tag, "opt_crc")) { /* the left-out state's CRC */
                pass_bytes(r, w, len, 0);
            } else {
                write_str(w, tag);
                write_sz(w, len, UINT64_MAX); /* (the source's format holds it) */
                pass_bytes(r, w, len, 1);
            }
            free(tag);
            if (r->err != NMZ_OK || w->err != NMZ_OK) return r->err != NMZ_OK ? r->err : w->err;
        }
    }
    { /* the source's checksum, then nothing after it; the copy's own */
        uint32_t expect = r->crc, stored;
        unsigned char b[4];
        if (fread(b, 1, 4, r->f) != 4) return nmz__fail(NMZ_ERR_FORMAT, "unexpected end of file (missing checksum)");
        stored = (uint32_t)b[0] | (uint32_t)b[1] << 8 | (uint32_t)b[2] << 16 | (uint32_t)b[3] << 24;
        if (stored != expect) return nmz__fail(NMZ_ERR_FORMAT, "checksum mismatch: the file is corrupted");
        if (fgetc(r->f) != EOF) return nmz__fail(NMZ_ERR_FORMAT, "unexpected data after the end of the model");
    }
    return nmz_write_u32(w, w->crc);
}

nmz_status nmz_file_copy(const char *src, const char *dst, unsigned keep) {
    reader_ext x;
    writer_ext y;
    char *tmp;
    size_t n;
    nmz_status s;
    if (!src || !dst || !*dst || (keep & ~(NMZ_SAVE_NO_OPTIMIZER | NMZ_SAVE_STRUCTURE)))
        return nmz__fail(NMZ_ERR_ARG, "nmz_file_copy: bad arguments");
    memset(&x, 0, sizeof x);
    memset(&y, 0, sizeof y);
    if (!(x.r.f = nmz__fopen(src, "rb"))) return nmz__open_fail(src, errno);
    n = strlen(dst);
    if (!(tmp = malloc(n + 5))) {
        fclose(x.r.f);
        return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    }
    memcpy(tmp, dst, n);
    memcpy(tmp + n, ".tmp", 5);
    if (!(y.w.f = nmz__fopen(tmp, "wb"))) {
        s = nmz__fail(NMZ_ERR_IO, "cannot write '%s': %s", tmp, strerror(errno));
        fclose(x.r.f);
        free(tmp);
        return s;
    }
    s = copy_body(&x.r, &y.w, keep);
    fclose(x.r.f);
    if (fclose(y.w.f) != 0 && s == NMZ_OK) s = nmz__fail(NMZ_ERR_IO, "write failed: %s", strerror(errno));
    if (s == NMZ_OK && nmz__rename(tmp, dst) != 0) { /* the copy whole, or no copy */
        nmz__remove(dst);
        if (nmz__rename(tmp, dst) != 0) s = nmz__fail(NMZ_ERR_IO, "cannot replace '%s': %s", dst, strerror(errno));
    }
    if (s != NMZ_OK) nmz__remove(tmp);
    free(tmp);
    return s;
}
