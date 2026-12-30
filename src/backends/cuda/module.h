/* module.h — the CUDA backend as a module loaded at run time: what the library's loader
 * (src/backends/cuda_loader.c) and the module (module.c with backend_cuda.cu) agree on.
 *
 * The module is its own file (neuromz_cuda.dll, libneuromz_cuda.so) with the CUDA runtime linked into it, so
 * a program built on the library links no CUDA library at all. It cannot call the program's functions by
 * name (a Windows DLL does not link against its executable), so the loader hands it this table of the
 * library's functions the backend needs; the module's glue (module.c) defines those names as calls through
 * the table. */
#ifndef NMZ_CUDA_MODULE_H
#define NMZ_CUDA_MODULE_H

#include <stddef.h>
#include <stdint.h>

#include "neuromz.h"
#include "neuromz_backend.h"

/* the module's ABI: the backend table's (NMZ_BACKEND_ABI) and this file's host table together; a module
 * built for another one is refused at load, with both numbers */
#define NMZ_CUDA_MODULE_HOST_VERSION 2 /* 2: cudnn_path gives the directory's whole length */
#define NMZ_CUDA_MODULE_ABI (NMZ_BACKEND_ABI * 100 + NMZ_CUDA_MODULE_HOST_VERSION)

#if defined(_WIN32)
#define NMZ_CUDA_MODULE_FILE "neuromz_cuda.dll"
#else
#define NMZ_CUDA_MODULE_FILE "libneuromz_cuda.so"
#endif

/* the module's two entry points, exported by name */
#define NMZ_CUDA_MODULE_ABI_SYMBOL "nmz_cuda_module_abi"
#define NMZ_CUDA_MODULE_BACKEND_SYMBOL "nmz_cuda_module_backend"

/* the library's functions the backend calls */
typedef struct nmz_cuda_host {
    size_t size; /* sizeof (nmz_cuda_host): a smaller table is refused by the module */
    nmz_status (*op_failed)(void);
    nmz_status (*backend_error)(nmz_status s, const char *message); /* the module formats the message */
    uint32_t (*rng_u32)(nmz_rng *r);
    int (*gpu_driver)(void); /* this thread's GPU driver */
    nmz_gpu_driver (*gpu_driver_get)(void);
    const char *(*gpu_driver_name)(nmz_gpu_driver d);
    size_t (*cudnn_path)(char *buf, size_t n); /* the directory into buf (cut to n), its whole length */
    const char *(*cuda_lib_file)(const char *stem, int major, char *out, size_t n);
    void *(*cuda_lib_open)(const char *file);
    void *(*cuda_lib_open_in)(const char *dir, const char *file);
    void *(*cuda_lib_symbol)(void *lib, const char *name);
} nmz_cuda_host;

typedef int (*nmz_cuda_module_abi_fn)(void);
typedef const nmz_backend *(*nmz_cuda_module_backend_fn)(const nmz_cuda_host *host);

#endif
