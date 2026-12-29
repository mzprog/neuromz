/* cuda_loader.c — the CUDA backend comes from a module loaded at run time.
 *
 * The library links no CUDA library: the backend, the CUDA runtime and its kernels are a module of their own,
 * neuromz_cuda.dll (Windows) or libneuromz_cuda.so (Linux), loaded the first time the "cuda" backend is
 * selected or queried. It is looked for
 *   1. next to the running program (the CUDA package's files unzipped beside it), then
 *   2. where nmz_cuda_module_set says (a server's or a program's cuda_module), else NMZ_CUDA_MODULE:
 *      the module's file, or the folder that holds it.
 * The module's ABI (module.h) is checked before anything of it runs; a missing module, a module that cannot
 * be loaded (and why) or one of another ABI leaves the backend unusable with a reason that says what is
 * missing and how to add it, and the program computes on the CPU. The driver and cuBLAS are the module's
 * to find, as before (its init's reasons). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "backends/cuda/module.h"
#include "backends/cuda/reasons.h"
#include "internal.h"

/* the loader turns a symbol's address into a function pointer by copying it (nmz__cuda_module_open) */
typedef char nmz_static_assert_fnptr[sizeof(nmz_cuda_module_abi_fn) == sizeof(void *) ? 1 : -1];

static char *g_configured; /* nmz_cuda_module_set's (malloc'd, any length; NULL: none) */
static char *g_module_dir; /* the loaded module's folder: cuBLAS is looked for there first (malloc'd) */

nmz_status nmz_cuda_module_set(const char *path) {
    char *p = path && *path ? nmz__strdup(path) : NULL;
    if (path && *path && !p) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    nmz__lock();
    free(g_configured);
    g_configured = p;
    nmz__unlock();
    return NMZ_OK;
}

const char *nmz_cuda_module_file(void) { return NMZ_CUDA_MODULE_FILE; }

const char *nmz__cuda_module_dir(void) { return g_module_dir ? g_module_dir : ""; }

static nmz_status host_backend_error(nmz_status s, const char *message) { return nmz_backend_error(s, "%s", message); }

static const nmz_cuda_host k_host = {sizeof(nmz_cuda_host), nmz__op_failed,      host_backend_error,
                                     nmz_rng_u32,           nmz__gpu_driver,     nmz_gpu_driver_get,
                                     nmz_gpu_driver_name,   nmz__cudnn_path,     nmz__cuda_lib_file,
                                     nmz__cuda_lib_open,    nmz__cuda_lib_open_in, nmz__cuda_lib_symbol};

#if defined(_WIN32)
#define SEP "\\"
#else
#define SEP "/"
#endif

/* path joined to the module's file name when it names a folder (or ends with a separator); malloc'd */
static char *module_path(const char *path) {
    size_t k = strlen(path);
    if (k && (path[k - 1] == '/' || path[k - 1] == '\\' || nmz__is_dir(path)))
        return nmz__aprintf("%s%s%s", path, path[k - 1] == '/' || path[k - 1] == '\\' ? "" : SEP, NMZ_CUDA_MODULE_FILE);
    return nmz__strdup(path);
}

static void remember_dir(const char *file) {
    char *d = nmz__strdup(file), *a, *b;
    if (!d) return; /* (cuBLAS is then looked for by the system's search only) */
    a = strrchr(d, '/');
    b = strrchr(d, '\\');
    if (b > a) a = b;
    if (a) *a = '\0';
    else d[0] = '\0';
    free(g_module_dir);
    g_module_dir = d;
}

/* the module in file, or NULL and *why (malloc'd; NULL: no memory for it) */
static const nmz_backend *module_open(const char *file, char **why) {
    char *err = NULL;
    void *h = nmz__lib_load(file, &err);
    nmz_cuda_module_abi_fn abi;
    nmz_cuda_module_backend_fn get;
    void *sym_abi, *sym_get;
    const nmz_backend *be;
    int a;
    *why = NULL;
    if (!h) {
        *why = nmz__aprintf("the CUDA module %s cannot be loaded: %s", file, err ? err : "out of memory");
        free(err);
        return NULL;
    }
    sym_abi = nmz__cuda_lib_symbol(h, NMZ_CUDA_MODULE_ABI_SYMBOL);
    sym_get = nmz__cuda_lib_symbol(h, NMZ_CUDA_MODULE_BACKEND_SYMBOL);
    if (!sym_abi || !sym_get) {
        *why = nmz__aprintf("%s is not a NeuroMZ CUDA module (it has no %s)", file, NMZ_CUDA_MODULE_ABI_SYMBOL);
        nmz__lib_free(h);
        return NULL;
    }
    /* a symbol's address as a function pointer: ISO C has no cast between the two (GCC's -pedantic refuses
     * one); POSIX and Windows give both the same size and representation */
    memcpy(&abi, &sym_abi, sizeof abi);
    memcpy(&get, &sym_get, sizeof get);
    if ((a = abi()) != NMZ_CUDA_MODULE_ABI) {
        *why = nmz__aprintf("the CUDA module %s is for module ABI %d, this program needs %d: use the CUDA package of "
                            "the program's own version (%s)",
                            file, a, NMZ_CUDA_MODULE_ABI, NMZ_VERSION_STRING);
        nmz__lib_free(h);
        return NULL;
    }
    be = get(&k_host);
    if (!be || be->abi != NMZ_BACKEND_ABI || !be->name || strcmp(be->name, "cuda") != 0) {
        *why = nmz__aprintf("the CUDA module %s gave no usable backend table", file);
        nmz__lib_free(h);
        return NULL;
    }
    remember_dir(file); /* kept loaded for the process's life */
    return be;
}

/* (the tests') module_open with the reason in a buffer of theirs */
const nmz_backend *nmz__cuda_module_open(const char *file, char *why, size_t n) {
    char *w = NULL;
    const nmz_backend *be = module_open(file, &w);
    if (n) snprintf(why, n, "%s", be ? "" : w ? w : "out of memory");
    free(w);
    return be;
}

/* lock held (the backend registry's) */
const nmz_backend *nmz__cuda_module_load(char **why) {
    char *dir = nmz__exe_dir_dup(), *file = NULL, *conf;
    const nmz_backend *be = NULL;
    int done = 0;
    *why = NULL;
    if (dir) {
        file = nmz__aprintf("%s" SEP "%s", dir, NMZ_CUDA_MODULE_FILE);
        if (file && nmz__is_file(file)) {
            be = module_open(file, why);
            done = 1;
        }
        free(file);
        file = NULL;
    }
    conf = g_configured ? nmz__strdup(g_configured) : nmz__env_dup("NMZ_CUDA_MODULE");
    if (!done && conf && conf[0]) {
        file = module_path(conf);
        if (file && nmz__is_file(file)) {
            be = module_open(file, why);
            done = 1;
        }
        free(file);
    }
    if (!done) {
        const char *d = dir ? dir : "?", *c = conf ? conf : "";
        if (nmz__nvidia_driver_found()) { /* a GPU here: the package to download, then where the module was sought */
            char pkg[256]; /* (reasons.c's texts are short: a version and a file name) */
            nmz__cuda_why_cpu_package(pkg, sizeof pkg, NMZ_VERSION_STRING);
            *why = nmz__aprintf("%s (%s is not next to the program: %s)", pkg, NMZ_CUDA_MODULE_FILE, d);
        } else {
            *why = nmz__aprintf(NMZ_CUDA_WHY_NO_MODULE ": %s is not next to the program (%s)%s%s%s; the NeuroMZ CUDA "
                                "package has it there (from source: configure with -DNMZ_CUDA=ON)%s",
                                NMZ_CUDA_MODULE_FILE, d, c[0] ? " nor in cuda_module (" : "", c, c[0] ? ")" : "",
                                c[0] ? "" : ", or set cuda_module to its folder");
        }
    }
    free(dir);
    free(conf);
    return be;
}
