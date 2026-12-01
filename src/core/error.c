/* error.c — status strings, the thread-local last-error message and small
 * helpers. File names (UTF-8 everywhere, decision 113) are platform.c's. */
#include "internal.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static NMZ_THREAD_LOCAL char g_last_error[512];
static NMZ_THREAD_LOCAL nmz_status g_last_status;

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
    }
    return "NMZ_ERR_UNKNOWN";
}

const char *nmz_last_error(void) { return g_last_error; }

nmz_status nmz__last_status(void) { return g_last_status; }

nmz_status nmz__fail(nmz_status s, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(g_last_error, sizeof g_last_error, fmt, ap);
    va_end(ap);
    g_last_status = s;
    return s;
}

nmz_status nmz_backend_error(nmz_status s, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(g_last_error, sizeof g_last_error, fmt, ap);
    va_end(ap);
    g_last_status = s;
    return s;
}

/* An op found NULL where it needed data: the accessor that should have
 * provided it failed (out of device memory, say) and recorded why. */
nmz_status nmz__op_failed(void) {
    if (g_last_status != NMZ_OK && g_last_error[0]) return g_last_status;
    return nmz__fail(NMZ_ERR_STATE, "internal error: a tensor has no data on the device");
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

nmz_status nmz__shape_size(int rank, const int *shape, size_t *out) {
    size_t n = 1;
    int i;
    if (rank < 0 || rank > NMZ_MAX_RANK)
        return nmz__fail(NMZ_ERR_SHAPE, "rank %d is outside 0..%d", rank, NMZ_MAX_RANK);
    if (rank > 0 && !shape) return nmz__fail(NMZ_ERR_ARG, "shape is NULL");
    for (i = 0; i < rank; i++) {
        if (shape[i] <= 0 || shape[i] > NMZ_MAX_DIM)
            return nmz__fail(NMZ_ERR_SHAPE, "dimension %d has invalid size %d", i, shape[i]);
        if (n > NMZ_MAX_ELEMS / (size_t)shape[i])
            return nmz__fail(NMZ_ERR_SHAPE, "tensor too large");
        n *= (size_t)shape[i];
    }
    *out = n;
    return NMZ_OK;
}

int nmz__shape_equal(int rank_a, const int *a, int rank_b, const int *b) {
    int i;
    if (rank_a != rank_b) return 0;
    for (i = 0; i < rank_a; i++)
        if (a[i] != b[i]) return 0;
    return 1;
}
