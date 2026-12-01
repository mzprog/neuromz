/* fake_cuda_module.c — a CUDA module of another ABI (decision 224), for the loader's test
 * (backend/cuda_module): the loader must refuse it, naming both ABIs, before anything of it runs. */
#include "backends/cuda/module.h"

#if defined(_WIN32)
#define NMZ_FAKE_EXPORT __declspec(dllexport)
#else
#define NMZ_FAKE_EXPORT __attribute__((visibility("default")))
#endif

NMZ_FAKE_EXPORT int nmz_cuda_module_abi(void);
NMZ_FAKE_EXPORT const nmz_backend *nmz_cuda_module_backend(const nmz_cuda_host *host);

NMZ_FAKE_EXPORT int nmz_cuda_module_abi(void) { return NMZ_CUDA_MODULE_ABI + 100; } /* the next backend ABI's */

NMZ_FAKE_EXPORT const nmz_backend *nmz_cuda_module_backend(const nmz_cuda_host *host) {
    (void)host;
    return NULL;
}
