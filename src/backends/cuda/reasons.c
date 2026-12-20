/* reasons.c — why the GPU is not used (reasons.h). Plain C: the module and the library's tests
 * build the same texts. */
#include "reasons.h"

#include <stdio.h>
#include <string.h>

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

void nmz__cuda_why_cpu_package(char *why, size_t n, const char *version) {
    snprintf(why, n, NMZ_CUDA_WHY_CPU_PACKAGE ": download neuromz-%s-" CUDA_PACKAGE " to use the GPU", version);
}

int nmz__cuda_cpu_package(const char *why) {
    return why && !strncmp(why, NMZ_CUDA_WHY_CPU_PACKAGE, strlen(NMZ_CUDA_WHY_CPU_PACKAGE));
}

void nmz__cuda_why_driver(char *why, size_t n, int driver, int runtime) {
    if (driver <= 0)
        snprintf(why, n, NMZ_CUDA_WHY_NO_DRIVER ": install NVIDIA's driver for CUDA %d or later", runtime / 1000);
    else /* CUDA's minor-version compatibility: any driver of the runtime's major version runs it */
        snprintf(why, n,
                 "the NVIDIA driver supports CUDA %d.%d; this program needs a driver for CUDA %d or later: update "
                 "the driver",
                 driver / 1000, driver % 1000 / 10, runtime / 1000);
}

void nmz__cuda_why_old_gpu(char *why, size_t n, const char *name, int major, int minor, int min_cc) {
    snprintf(why, n, "%s has compute capability %d.%d; this program's GPU code is for %d.%d and newer, so it computes "
             "on the CPU", name, major, minor, min_cc / 10, min_cc % 10);
}

void nmz__cuda_why_kernels(char *why, size_t n, const char *name, int major, int minor, int kind, const char *err,
                           int driver, int runtime) {
    if (kind == 1)
        snprintf(why, n,
                 "%s (compute capability %d.%d) runs this program's code through the driver, which supports CUDA "
                 "%d.%d, older than this program's %d.%d (%s): update the driver",
                 name, major, minor, driver / 1000, driver % 1000 / 10, runtime / 1000, runtime % 1000 / 10, err);
    else if (kind == 0)
        snprintf(why, n,
                 "%s (compute capability %d.%d) has no code in this program (%s): a build whose "
                 "NMZ_CUDA_ARCHITECTURES includes %d%d runs on it",
                 name, major, minor, err, major, minor);
    else
        snprintf(why, n, "%s cannot run this program's kernels (%s)", name, err);
}
