/* error.c — status strings, the thread-local last-error message and small
 * helpers. File names (UTF-8 everywhere) are platform.c's. */
#include "internal.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static NMZ_THREAD_LOCAL nmz_status g_last_status;
/* when a message cannot be kept (no memory for it): a short one that says so */
static NMZ_THREAD_LOCAL const char *g_unkept;

const char *nmz_status_str(nmz_status s) {
    switch (s) {
    case NMZ_OK: return "NMZ_OK";
    case NMZ_ERR_NOMEM: return "NMZ_ERR_NOMEM";
    case NMZ_ERR_ARG: return "NMZ_ERR_ARG";
    case NMZ_ERR_SHAPE: return "NMZ_ERR_SHAPE";
    case NMZ_ERR_STATE: return "NMZ_ERR_STATE";
    case NMZ_ERR_IO: return "NMZ_ERR_IO";
    case NMZ_ERR_FORMAT: return "NMZ_ERR_FORMAT";
    case NMZ_ERR_UNSUPPORTED: return "NMZ_ERR_UNSUPPORTED";
    case NMZ_ERR_NUMERIC: return "NMZ_ERR_NUMERIC";
    case NMZ_ERR_NOT_FOUND: return "NMZ_ERR_NOT_FOUND";
    }
    return "NMZ_ERR_UNKNOWN";
}

const char *nmz_last_error(void) {
    const char *text = g_unkept ? g_unkept : nmz__thread_text();
    return text ? text : "";
}

nmz_status nmz__last_status(void) { return g_last_status; }

/* The message whole, however long. Its arguments may be the last error itself (as "WHAT: %s" of it): the new text is
 * written before the old one goes. */
static nmz_status failv(nmz_status s, const char *fmt, va_list ap) {
    char *text = nmz__vaprintf(fmt, ap);
    g_unkept = NULL;
    if (!text || nmz__thread_text_set(text) != 0) {
        free(text);
        g_unkept = "out of memory (the error message is not kept)";
    }
    g_last_status = s;
    return s;
}

nmz_status nmz__fail(nmz_status s, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    s = failv(s, fmt, ap);
    va_end(ap);
    return s;
}

nmz_status nmz_backend_error(nmz_status s, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    s = failv(s, fmt, ap);
    va_end(ap);
    return s;
}

/* An op found NULL where it needed data: the accessor that should have
 * provided it failed (out of device memory, say) and recorded why. */
nmz_status nmz__op_failed(void) {
    if (g_last_status != NMZ_OK && nmz_last_error()[0]) return g_last_status;
    return nmz__fail(NMZ_ERR_STATE, "internal error: a tensor has no data on the device");
}

char *nmz__vaprintf(const char *fmt, va_list ap) {
    va_list again;
    char *text;
    int n;
    va_copy(again, ap);
    n = vsnprintf(NULL, 0, fmt, ap);
    text = n >= 0 && (size_t)n < SIZE_MAX ? malloc((size_t)n + 1) : NULL;
    if (text) vsnprintf(text, (size_t)n + 1, fmt, again);
    va_end(again);
    return text;
}

char *nmz__aprintf(const char *fmt, ...) {
    va_list ap;
    char *text;
    va_start(ap, fmt);
    text = nmz__vaprintf(fmt, ap);
    va_end(ap);
    return text;
}

/* room for n more bytes and the terminator */
static int sb_room(nmz__sb *b, size_t n) {
    size_t need, cap;
    char *p;
    if (b->oom) return -1;
    if (n > SIZE_MAX - 1 - b->len) return b->oom = 1, -1;
    need = b->len + n + 1;
    if (need <= b->cap) return 0;
    cap = b->cap > SIZE_MAX / 2 ? SIZE_MAX : b->cap * 2;
    if (cap < need) cap = need < 64 ? 64 : need;
    p = realloc(b->s, cap);
    if (!p) return b->oom = 1, -1;
    b->s = p;
    b->cap = cap;
    return 0;
}

int nmz__sb_addn(nmz__sb *b, const char *s, size_t n) {
    if (sb_room(b, n) != 0) return -1;
    memcpy(b->s + b->len, s, n);
    b->len += n;
    b->s[b->len] = 0;
    return 0;
}

int nmz__sb_add(nmz__sb *b, const char *fmt, ...) {
    va_list ap;
    int need;
    va_start(ap, fmt);
    need = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    if (need < 0 || sb_room(b, (size_t)need) != 0) return b->oom = 1, -1;
    va_start(ap, fmt);
    vsnprintf(b->s + b->len, b->cap - b->len, fmt, ap);
    va_end(ap);
    b->len += (size_t)need;
    return 0;
}

const char *nmz__sb_str(const nmz__sb *b) { return b->s ? b->s : ""; }

void nmz__sb_free(nmz__sb *b) {
    free(b->s);
    b->s = NULL;
    b->len = b->cap = 0;
    b->oom = 0;
}

char *nmz__strdup(const char *s) {
    size_t n;
    char *d;
    if (!s) return NULL;
    n = strlen(s) + 1;
    d = malloc(n);
    if (d) memcpy(d, s, n);
    return d;
}

/* the product in int64_t and its bytes in size_t: the only bounds of a shape besides the memory (2^31 values
 * before 2.3.0, NMZ_MAX_ELEMS) */
nmz_status nmz__shape_size(int rank, const int64_t *shape, int64_t *out) {
    int64_t n = 1;
    int i;
    if (rank < 0 || rank > NMZ_MAX_RANK)
        return nmz__fail(NMZ_ERR_SHAPE, "rank %d is outside 0..%d", rank, NMZ_MAX_RANK);
    if (rank > 0 && !shape) return nmz__fail(NMZ_ERR_ARG, "shape is NULL");
    for (i = 0; i < rank; i++)
        if (shape[i] <= 0) return nmz__fail(NMZ_ERR_SHAPE, "dimension %d has invalid size %" PRId64, i, shape[i]);
    for (i = 0; i < rank; i++) {
        n = nmz__mul64(n, shape[i]);
        if (n < 0 || (uint64_t)n > SIZE_MAX / sizeof(float)) { /* the shape, whole: which one is too large shows */
            char dims[NMZ_MAX_RANK * 24 + 1];
            size_t at = 0;
            int k;
            for (k = 0; k < rank; k++)
                at += (size_t)snprintf(dims + at, sizeof dims - at, k ? " x %" PRId64 : "%" PRId64, shape[k]);
            return nmz__fail(NMZ_ERR_SHAPE, "tensor too large: %s values, more than this machine can count in bytes",
                             dims);
        }
    }
    *out = n;
    return NMZ_OK;
}

int nmz__shape_equal(int rank_a, const int64_t *a, int rank_b, const int64_t *b) {
    int i;
    if (rank_a != rank_b) return 0;
    for (i = 0; i < rank_a; i++)
        if (a[i] != b[i]) return 0;
    return 1;
}
