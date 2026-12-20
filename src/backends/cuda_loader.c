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
#include <string.h>

#include "backends/cuda/module.h"
#include "backends/cuda/reasons.h"
#include "internal.h"

/* the loader turns a symbol's address into a function pointer by copying it (nmz__cuda_module_open) */
typedef char nmz_static_assert_fnptr[sizeof(nmz_cuda_module_abi_fn) == sizeof(void *) ? 1 : -1];

static char g_configured[1024]; /* nmz_cuda_module_set */
static char g_module_dir[1024]; /* the loaded module's folder: cuBLAS is looked for there first */

nmz_status nmz_cuda_module_set(const char *path) {
    if (path && strlen(path) >= sizeof g_configured) return nmz__fail(NMZ_ERR_ARG, "the CUDA module's path is too long");
    nmz__lock();
    snprintf(g_configured, sizeof g_configured, "%s", path ? path : "");
    nmz__unlock();
    return NMZ_OK;
}

const char *nmz_cuda_module_file(void) { return NMZ_CUDA_MODULE_FILE; }

const char *nmz__cuda_module_dir(void) { return g_module_dir; }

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

/* path joined to the module's file name when it names a folder (or ends with a separator) */
static void module_path(const char *path, char *out, size_t n) {
    size_t k = strlen(path);
    if (k && (path[k - 1] == '/' || path[k - 1] == '\\' || nmz__is_dir(path)))
        snprintf(out, n, "%s%s%s", path, path[k - 1] == '/' || path[k - 1] == '\\' ? "" : SEP, NMZ_CUDA_MODULE_FILE);
    else
        snprintf(out, n, "%s", path);
}

static void remember_dir(const char *file) {
    char *a, *b;
    snprintf(g_module_dir, sizeof g_module_dir, "%s", file);
    a = strrchr(g_module_dir, '/');
    b = strrchr(g_module_dir, '\\');
    if (b > a) a = b;
    if (a) *a = '\0';
    else g_module_dir[0] = '\0';
}

const nmz_backend *nmz__cuda_module_open(const char *file, char *why, size_t n) {
    char err[300];
    void *h = nmz__lib_load(file, err, sizeof err);
    nmz_cuda_module_abi_fn abi;
    nmz_cuda_module_backend_fn get;
    void *sym_abi, *sym_get;
    const nmz_backend *be;
    int a;
    if (!h) {
        snprintf(why, n, "the CUDA module %s cannot be loaded: %s", file, err);
        return NULL;
    }
    sym_abi = nmz__cuda_lib_symbol(h, NMZ_CUDA_MODULE_ABI_SYMBOL);
    sym_get = nmz__cuda_lib_symbol(h, NMZ_CUDA_MODULE_BACKEND_SYMBOL);
    if (!sym_abi || !sym_get) {
        snprintf(why, n, "%s is not a NeuroMZ CUDA module (it has no %s)", file, NMZ_CUDA_MODULE_ABI_SYMBOL);
        nmz__lib_free(h);
        return NULL;
    }
    /* a symbol's address as a function pointer: ISO C has no cast between the two (GCC's -pedantic refuses
     * one); POSIX and Windows give both the same size and representation */
    memcpy(&abi, &sym_abi, sizeof abi);
    memcpy(&get, &sym_get, sizeof get);
    if ((a = abi()) != NMZ_CUDA_MODULE_ABI) {
        snprintf(why, n, "the CUDA module %s is for module ABI %d, this program needs %d: use the CUDA package of "
                         "the program's own version (%s)",
                 file, a, NMZ_CUDA_MODULE_ABI, NMZ_VERSION_STRING);
        nmz__lib_free(h);
        return NULL;
    }
    be = get(&k_host);
    if (!be || be->abi != NMZ_BACKEND_ABI || !be->name || strcmp(be->name, "cuda") != 0) {
        snprintf(why, n, "the CUDA module %s gave no usable backend table", file);
        nmz__lib_free(h);
        return NULL;
    }
    remember_dir(file); /* kept loaded for the process's life */
    return be;
}

/* lock held (the backend registry's) */
const nmz_backend *nmz__cuda_module_load(char *why, size_t n) {
    char dir[1024], file[1100], conf[1024];
    int have_dir = nmz__exe_dir(dir, sizeof dir) == 0;
    if (have_dir) {
        snprintf(file, sizeof file, "%s" SEP "%s", dir, NMZ_CUDA_MODULE_FILE);
        if (nmz__is_file(file)) return nmz__cuda_module_open(file, why, n);
    }
    snprintf(conf, sizeof conf, "%s", g_configured);
    if (!conf[0]) nmz__env_utf8("NMZ_CUDA_MODULE", conf, sizeof conf);
    if (conf[0]) {
        module_path(conf, file, sizeof file);
        if (nmz__is_file(file)) return nmz__cuda_module_open(file, why, n);
    }
    if (nmz__nvidia_driver_found()) { /* a GPU here: the package to download, then where the module was sought */
        size_t k;
        nmz__cuda_why_cpu_package(why, n, NMZ_VERSION_STRING);
        k = strlen(why);
        if (k + 1 < n)
            snprintf(why + k, n - k, " (%s is not next to the program: %s)", NMZ_CUDA_MODULE_FILE, have_dir ? dir : "?");
    } else {
        snprintf(why, n,
                 NMZ_CUDA_WHY_NO_MODULE ": %s is not next to the program (%s)%s%s%s; the NeuroMZ CUDA package has it "
                 "there (from source: configure with -DNMZ_CUDA=ON)%s",
                 NMZ_CUDA_MODULE_FILE, have_dir ? dir : "?", conf[0] ? " nor in cuda_module (" : "", conf[0] ? conf : "",
                 conf[0] ? ")" : "", conf[0] ? "" : ", or set cuda_module to its folder");
    }
    return NULL;
}
