/* fake_cuda_noinit.c — a CUDA module of this ABI whose GPU cannot be used (decision 226), for
 * tests/test_cuda_fallback.c: its init fails as the real module's does on a machine without a driver, with a
 * driver older than CUDA 13, with a GPU older than the code, or with a driver that cannot compile the code's PTX
 * (NMZ_FAKE_CUDA_CASE = no_driver | old_driver | old_gpu | old_ptx). The texts come from reasons.c, as the real
 * module's do; nothing of it computes. */
#include <stdlib.h>
#include <string.h>

#include "backends/cuda/module.h"
#include "backends/cuda/reasons.h"

#if defined(_WIN32)
#define NMZ_FAKE_EXPORT __declspec(dllexport)
#else
#define NMZ_FAKE_EXPORT __attribute__((visibility("default")))
#endif

static nmz_status fake_init(const nmz_backend *be, char *why, size_t n) {
    const char *c = getenv("NMZ_FAKE_CUDA_CASE");
    (void)be;
    if (!c) c = "no_driver";
    if (!strcmp(c, "old_driver")) nmz__cuda_why_driver(why, n, 12080, 13050);
    else if (!strcmp(c, "old_gpu")) nmz__cuda_why_old_gpu(why, n, "Tesla P100-PCIE-16GB", 6, 0, 75);
    else if (!strcmp(c, "old_ptx"))
        nmz__cuda_why_kernels(why, n, "NVIDIA RTX PRO 6000", 13, 0, 1, "the provided PTX was compiled with an "
                              "unsupported toolchain", 13000, 13050);
    else nmz__cuda_why_driver(why, n, 0, 13050);
    return NMZ_ERR_UNSUPPORTED;
}

static const nmz_backend k_fake = {.abi = NMZ_BACKEND_ABI, .name = "cuda", .summary = "a GPU that cannot be used",
                                   .init = fake_init};

NMZ_FAKE_EXPORT int nmz_cuda_module_abi(void);
NMZ_FAKE_EXPORT const nmz_backend *nmz_cuda_module_backend(const nmz_cuda_host *host);

NMZ_FAKE_EXPORT int nmz_cuda_module_abi(void) { return NMZ_CUDA_MODULE_ABI; }

NMZ_FAKE_EXPORT const nmz_backend *nmz_cuda_module_backend(const nmz_cuda_host *host) {
    (void)host;
    return &k_fake;
}
