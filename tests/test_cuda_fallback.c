/* test_cuda_fallback.c — the CPU fallback when the CUDA module loads but its GPU cannot be used, or when there is
 * no module where NVIDIA's driver is, without a GPU: tests/fake_cuda_noinit.c fails its init as the real module
 * does for each case.
 *
 *   test_cuda_fallback MODULE CASE     CASE: no_driver | old_driver | old_gpu | old_ptx (the module reads
 *                                      NMZ_FAKE_CUDA_CASE; CTest sets it), or cpu_package: MODULE is a file that
 *                                      does not exist, and CTest puts a fake driver library (an empty
 *                                      libcuda.so.1 or nvcuda.dll) on the loader's path
 *
 * For each: "cuda" is unusable with the case's reason (the text reasons.c builds), selecting it fails with that
 * reason, "auto" computes on the CPU (no driver: the short note of a machine without a GPU; cpu_package: the
 * package to download; the others: the reason in full), and a net trains there, as on "cpu". Exit 0 when all
 * hold. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "backends/cuda/reasons.h"
#include "neuromz.h"

static int fails = 0;
#define CHECK(c, ...)                                                                                              \
    do {                                                                                                           \
        if (c) {                                                                                                   \
            printf("ok   " __VA_ARGS__);                                                                           \
        } else {                                                                                                   \
            fails++;                                                                                               \
            printf("FAIL " __VA_ARGS__);                                                                           \
        }                                                                                                          \
        printf("\n");                                                                                              \
    } while (0)

/* XOR, trained a few epochs on the selected backend; its loss and its outputs for the four inputs (4) */
static int train_xor(const char *backend, double *loss, float *out) {
    static const float x[] = {0, 0, 0, 1, 1, 0, 1, 1}, y[] = {0, 1, 1, 0};
    int n = 0, i;
    int64_t sizes[] = {2, 4, 1};
    nmz_dataset *ds = NULL;
    nmz_net *net = NULL;
    nmz_train_opts *o;
    nmz_train_result res;
    nmz_status s;
    if (nmz_backend_select(backend) != NMZ_OK) return -1;
    if (nmz_dataset_create(&ds, 4, 2, 1, x, y) != NMZ_OK || nmz_net_create_quick(&net, 3, sizes, 7, NULL) != NMZ_OK)
        return -1;
    o = nmz_net_train_config(net);
    o->max_epochs = 20;
    o->target_loss = 0.0;
    s = nmz_net_train(net, ds, NULL, &res);
    if (s == NMZ_OK) {
        *loss = res.loss;
        for (i = 0; i < 4 && s == NMZ_OK; i++) s = nmz_net_predict(net, x + 2 * i, out + i);
        n = 4;
    }
    nmz_net_free(net);
    nmz_dataset_free(ds);
    return s == NMZ_OK ? n : -1;
}

int main(int argc, char **argv) {
    char *want;
    const char *c;
    nmz_device_info di;
    nmz_status s;
    float w_auto[4], w_cpu[4];
    double l_auto = -1, l_cpu = -2;
    int k_auto, k_cpu;
    if (argc != 3) {
        fprintf(stderr, "usage: test_cuda_fallback MODULE CASE\n");
        return 2;
    }
    c = argv[2];
    if (!strcmp(c, "old_driver")) want = nmz__cuda_why_driver(12080, 13050);
    else if (!strcmp(c, "old_gpu")) want = nmz__cuda_why_old_gpu("Tesla P100-PCIE-16GB", 6, 0, 75);
    else if (!strcmp(c, "old_ptx"))
        want = nmz__cuda_why_kernels("NVIDIA RTX PRO 6000", 13, 0, 1,
                                     "the provided PTX was compiled with an unsupported toolchain", 13000, 13050);
    else if (!strcmp(c, "cpu_package")) want = nmz__cuda_why_cpu_package(NMZ_VERSION_STRING);
    else want = nmz__cuda_why_driver(0, 13050);
    if (!want) {
        fprintf(stderr, "out of memory\n");
        return 2;
    }
    printf("case %s: %s\n", c, want);

    CHECK(nmz_cuda_module_set(argv[1]) == NMZ_OK, "the module's path is set before \"cuda\" is used");
    { /* the test must not be next to a real module (the loader looks there first) */
        char dir[1024];
        size_t k;
        snprintf(dir, sizeof dir, "%s", argv[0]);
        for (k = strlen(dir); k > 0 && dir[k - 1] != '/' && dir[k - 1] != '\\'; k--) dir[k - 1] = 0;
        printf("     (the test runs from %s; the module named: %s)\n", dir[0] ? dir : ".", argv[1]);
    }
    memset(&di, 0, sizeof di);
    s = nmz_backend_query("cuda", &di);
    CHECK(s == NMZ_ERR_UNSUPPORTED && !strncmp(di.note, want, strlen(want)), "\"cuda\" is unusable with the reason (%s)",
          di.note);
    if (!strcmp(c, "cpu_package"))
        CHECK(strstr(di.note, nmz_cuda_module_file()) && strstr(di.note, "is not next to the program"),
              "... and where the module was looked for");
    else
        CHECK(strstr(di.note, "module ABI") == NULL && strstr(di.note, "no CUDA module") == NULL,
              "the module itself was loaded (its ABI accepted)");
    s = nmz_backend_select("cuda");
    CHECK(s == NMZ_ERR_UNSUPPORTED && strstr(nmz_last_error(), want) != NULL, "selecting \"cuda\" fails: %s",
          nmz_last_error());
    s = nmz_backend_select("auto");
    memset(&di, 0, sizeof di);
    CHECK(s == NMZ_OK && nmz_backend_info(&di) == NMZ_OK && !strcmp(di.backend, "cpu"), "\"auto\" is the CPU (%s)",
          di.backend);
    if (!strcmp(c, "no_driver"))
        CHECK(!strcmp(di.note, NMZ_CUDA_NOTE_NO_GPU), "no driver: the short note of a machine without a GPU (%s)",
              di.note);
    else if (!strcmp(c, "cpu_package"))
        CHECK(!strncmp(di.note, "auto: ", 6) && !strcmp(di.note + 6, want) && strstr(di.note, "-cuda."),
              "a driver but no module: the note names the package to download (%s)", di.note);
    else
        CHECK(strncmp(di.note, "auto: no usable CUDA device (", 29) == 0 && strstr(di.note, ", using the CPU") &&
                  strncmp(di.note + 29, want, strlen(want)) == 0, /* (whole: 2.3.0; its first 180 bytes before) */
              "a GPU that cannot be used: the note gives the reason (%s)", di.note);
    k_auto = train_xor("auto", &l_auto, w_auto);
    k_cpu = train_xor("cpu", &l_cpu, w_cpu);
    CHECK(k_auto == 4 && isfinite(l_auto), "a net trains with \"auto\" (loss %g)", l_auto);
    CHECK(k_cpu == 4 && l_auto == l_cpu && !memcmp(w_auto, w_cpu, sizeof w_cpu),
          "... and gives the same loss and outputs as on \"cpu\"");
    printf("%s: %d failure(s)\n", c, fails);
    free(want);
    return fails ? 1 : 0;
}
