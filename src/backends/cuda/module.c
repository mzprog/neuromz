/* module.c — the CUDA module's glue: its two exported entry points, and the library functions
 * backend_cuda.cu calls, defined here as calls through the table the program's loader hands over. Compiled
 * into the module only (neuromz_cuda.dll, libneuromz_cuda.so), never into the library. */
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>

#include "module.h"

#if defined(_WIN32)
#define NMZ_MODULE_EXPORT __declspec(dllexport)
#else
#define NMZ_MODULE_EXPORT __attribute__((visibility("default")))
#endif

static const nmz_cuda_host *g_host;

const nmz_backend *nmz__cuda_backend(void); /* backend_cuda.cu */

/* the library's functions, as backend_cuda.cu declares them */
nmz_status nmz__op_failed(void);
int nmz__gpu_driver(void);
const char *nmz__cudnn_path(char *buf, size_t n);
const char *nmz__cuda_lib_file(const char *stem, int major, char *out, size_t n);
void *nmz__cuda_lib_open(const char *file);
void *nmz__cuda_lib_open_in(const char *dir, const char *file);
void *nmz__cuda_lib_symbol(void *lib, const char *name);

nmz_status nmz__op_failed(void) { return g_host->op_failed(); }

nmz_status nmz_backend_error(nmz_status s, const char *fmt, ...) {
    char small[512], *message = small; /* the text whole: a larger one malloc'd */
    va_list ap;
    int n;
    va_start(ap, fmt);
    n = vsnprintf(small, sizeof small, fmt, ap);
    va_end(ap);
    if (n >= (int)sizeof small && (message = malloc((size_t)n + 1)) != NULL) {
        va_start(ap, fmt);
        vsnprintf(message, (size_t)n + 1, fmt, ap);
        va_end(ap);
    }
    if (!message) message = small; /* (no memory: the text's start) */
    s = g_host->backend_error(s, message);
    if (message != small) free(message);
    return s;
}

uint32_t nmz_rng_u32(nmz_rng *r) { return g_host->rng_u32(r); }
int nmz__gpu_driver(void) { return g_host->gpu_driver(); }
nmz_gpu_driver nmz_gpu_driver_get(void) { return g_host->gpu_driver_get(); }
const char *nmz_gpu_driver_name(nmz_gpu_driver d) { return g_host->gpu_driver_name(d); }
const char *nmz__cudnn_path(char *buf, size_t n) { return g_host->cudnn_path(buf, n); }
const char *nmz__cuda_lib_file(const char *stem, int major, char *out, size_t n) {
    return g_host->cuda_lib_file(stem, major, out, n);
}
void *nmz__cuda_lib_open(const char *file) { return g_host->cuda_lib_open(file); }
void *nmz__cuda_lib_open_in(const char *dir, const char *file) { return g_host->cuda_lib_open_in(dir, file); }
void *nmz__cuda_lib_symbol(void *lib, const char *name) { return g_host->cuda_lib_symbol(lib, name); }

NMZ_MODULE_EXPORT int nmz_cuda_module_abi(void);
NMZ_MODULE_EXPORT const nmz_backend *nmz_cuda_module_backend(const nmz_cuda_host *host);

NMZ_MODULE_EXPORT int nmz_cuda_module_abi(void) { return NMZ_CUDA_MODULE_ABI; }

/* the backend table, once the loader has checked the ABI; NULL for a table this module does not know */
NMZ_MODULE_EXPORT const nmz_backend *nmz_cuda_module_backend(const nmz_cuda_host *host) {
    if (!host || host->size < sizeof *host) return NULL;
    g_host = host;
    return nmz__cuda_backend();
}
