/* reasons.h — why the GPU is not used: the texts the CUDA module's init gives when it cannot use
 * the GPU, in plain C, so that the library's tests check them on a machine without a GPU or CUDA. reasons.c is
 * compiled into the module (with backend_cuda.cu) and into the library (for the tests and for the registry's
 * notes, backend.c).
 *
 * Every case ends the same way: "cuda" unusable with the reason, "auto" on the CPU. Three of them mean that
 * this machine has no GPU to use — no module, no driver, no device — and "auto" then notes only
 * NMZ_CUDA_NOTE_NO_GPU (every training prints it; show device gives the reason). The others (a GPU too old for
 * the code, a driver too old for the runtime, cuBLAS missing, ...) are surprising where a GPU is, so "auto"
 * notes them in full. */
#ifndef NMZ_CUDA_REASONS_H
#define NMZ_CUDA_REASONS_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* the beginnings of the three "no GPU here" reasons (nmz__cuda_no_gpu_here matches them) */
#define NMZ_CUDA_WHY_NO_MODULE "no CUDA module"
#define NMZ_CUDA_WHY_NO_DRIVER "no NVIDIA driver is installed"
#define NMZ_CUDA_WHY_NO_DEVICE "no CUDA device found"
/* "auto"'s note for them */
#define NMZ_CUDA_NOTE_NO_GPU "auto: no usable GPU, using the CPU"

/* 1 when why is one of the three "no GPU here" reasons */
int nmz__cuda_no_gpu_here(const char *why);

/* No module, but NVIDIA's driver is installed: the CPU-only package on a machine with a GPU. The reason names the
 * package with the module to download (version: the program's, as 2.2.0), and "auto" notes it (nmz__cuda_cpu_package
 * matches it). */
#define NMZ_CUDA_WHY_CPU_PACKAGE "NVIDIA driver found, but this package is CPU-only"
char *nmz__cuda_why_cpu_package(const char *version);
int nmz__cuda_cpu_package(const char *why);

/* Each text whole (2.3.0; written into a buffer it was given before), malloc'd: the caller frees it; NULL when there
 * is no memory for it. */

/* cudaGetDeviceCount failed with cudaErrorInsufficientDriver: driver = cudaDriverGetVersion's (0 = none),
 * runtime = cudaRuntimeGetVersion's (13050 = 13.5) */
char *nmz__cuda_why_driver(int driver, int runtime);

/* device 0's compute capability is below the lowest the module has code for (min_cc = 75 for 7.5) */
char *nmz__cuda_why_old_gpu(const char *name, int major, int minor, int min_cc);

/* the probe kernel did not run. kind: 0 = no code for this GPU (cudaErrorNoKernelImageForDevice,
 * cudaErrorInvalidDeviceFunction), 1 = the driver cannot compile the PTX (cudaErrorUnsupportedPtxVersion:
 * the driver is older than the CUDA that compiled it), 2 = anything else; err = cudaGetErrorString's text */
char *nmz__cuda_why_kernels(const char *name, int major, int minor, int kind, const char *err, int driver,
                            int runtime);

#ifdef __cplusplus
}
#endif

#endif
