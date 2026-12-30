/* reasons.c — why the GPU is not used (reasons.h). Plain C: the module and the library's tests
 * build the same texts. */
#include "reasons.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* the text, whole, malloc'd (NULL: no memory) */
static char *why_text(const char *fmt, ...)
#if defined(__GNUC__)
    __attribute__((format(printf, 1, 2)))
#endif
    ;
static char *why_text(const char *fmt, ...) {
    va_list ap;
    char *t;
    int n;
    va_start(ap, fmt);
    n = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    if (n < 0 || !(t = malloc((size_t)n + 1))) return NULL;
    va_start(ap, fmt);
    vsnprintf(t, (size_t)n + 1, fmt, ap);
    va_end(ap);
    return t;
}

int nmz__cuda_no_gpu_here(const char *why) {
    static const char *const k[] = {NMZ_CUDA_WHY_NO_MODULE, NMZ_CUDA_WHY_NO_DRIVER, NMZ_CUDA_WHY_NO_DEVICE};
    size_t i;
    if (!why) return 0;
    for (i = 0; i < sizeof k / sizeof k[0]; i++)
        if (!strncmp(why, k[i], strlen(k[i]))) return 1;
    return 0;
}

#if defined(_WIN32)
#define CUDA_PACKAGE "windows-x64-cuda.zip"
#else
#define CUDA_PACKAGE "linux-x64-cuda.tar.gz"
#endif

char *nmz__cuda_why_cpu_package(const char *version) {
    return why_text(NMZ_CUDA_WHY_CPU_PACKAGE ": download neuromz-%s-" CUDA_PACKAGE " to use the GPU", version);
}

int nmz__cuda_cpu_package(const char *why) {
    return why && !strncmp(why, NMZ_CUDA_WHY_CPU_PACKAGE, strlen(NMZ_CUDA_WHY_CPU_PACKAGE));
}

char *nmz__cuda_why_driver(int driver, int runtime) {
    if (driver <= 0)
        return why_text(NMZ_CUDA_WHY_NO_DRIVER ": install NVIDIA's driver for CUDA %d or later", runtime / 1000);
    /* CUDA's minor-version compatibility: any driver of the runtime's major version runs it */
    return why_text("the NVIDIA driver supports CUDA %d.%d; this program needs a driver for CUDA %d or later: update "
                    "the driver",
                    driver / 1000, driver % 1000 / 10, runtime / 1000);
}

char *nmz__cuda_why_old_gpu(const char *name, int major, int minor, int min_cc) {
    return why_text("%s has compute capability %d.%d; this program's GPU code is for %d.%d and newer, so it computes "
                    "on the CPU", name, major, minor, min_cc / 10, min_cc % 10);
}

char *nmz__cuda_why_kernels(const char *name, int major, int minor, int kind, const char *err, int driver,
                            int runtime) {
    if (kind == 1)
        return why_text("%s (compute capability %d.%d) runs this program's code through the driver, which supports "
                        "CUDA %d.%d, older than this program's %d.%d (%s): update the driver",
                        name, major, minor, driver / 1000, driver % 1000 / 10, runtime / 1000, runtime % 1000 / 10, err);
    if (kind == 0)
        return why_text("%s (compute capability %d.%d) has no code in this program (%s): a build whose "
                        "NMZ_CUDA_ARCHITECTURES includes %d%d runs on it",
                        name, major, minor, err, major, minor);
    return why_text("%s cannot run this program's kernels (%s)", name, err);
}
