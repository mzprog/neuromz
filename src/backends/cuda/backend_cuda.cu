/* backend_cuda.cu — the CUDA backend.
 *
 * The C library sees one function, nmz__cuda_backend(), returning the
 * nmz_backend table (neuromz_backend.h); everything else here is private.
 *
 *   - Nothing runs until the backend is selected or queried: init() asks
 *     the runtime for a device, checks its compute capability, launches a
 *     probe kernel (a GPU older than the compiled code fails here, not
 *     later), and loads cuBLAS at run time (src/platform.c). A machine
 *     without a GPU, a driver or the cuBLAS library gets a reason string,
 *     and "auto" stays on the CPU. The CUDA runtime is linked statically
 *     (it loads the driver itself, and reports a missing one as an error).
 *   - Matrix products are cuBLAS SGEMM (FP32; Turing has no TF32), with the
 *     row-major operands passed as the transposed column-major problem.
 *     Every other op is a kernel below, in float with double sums where the
 *     CPU sums in double (reductions, statistics, Adam).
 *   - One stream per host thread (with its own cuBLAS handle, work
 *     buffers and pending results), so nets trained in parallel threads
 *     run side by side on the GPU without sharing state.
 *     These states come from a pool: a thread that ends gives its state
 *     back for the next thread, so a server's thread per request holds as
 *     many as run at once, never one per request.
 *     Ops are asynchronous; scalars an op returns (losses, norms, counts)
 *     are written by a kernel to device memory, copied to pinned host
 *     memory on the thread's stream, and delivered at that thread's sync().
 *     The device, cuBLAS and the allocation table are shared (a mutex).
 *   - Reductions are deterministic: partial sums per block, then one pass
 *     in a fixed order (no atomics), so a run repeats bit for bit. The one
 *     exception is the embedding gradient of a large vocabulary
 *     (vocabulary × positions above 2^24), which adds with atomics.
 *   - Device memory is counted (now and at most) for nmz_backend_info, and
 *     an allocation that fails says what was asked, what is held and what
 *     is free, and to try a smaller batch. */
#include <cuda_runtime.h>

#include <limits.h>
#include <stdarg.h>
#include <math.h>
#include <atomic>
#include <mutex>
#include <new>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "neuromz_backend.h"
#include "reasons.h" /* why the GPU is not used: the texts */

extern "C" nmz_status nmz__op_failed(void);
/* the portability layer (src/platform.c) loads cuBLAS */
extern "C" const char *nmz__cuda_lib_file(const char *stem, int major, char *out, size_t n);
extern "C" void *nmz__cuda_lib_open(const char *file);
extern "C" void *nmz__cuda_lib_symbol(void *lib, const char *name);

/* The few cuBLAS declarations used here (stable ABI values from
 * cublas_api.h), so building needs only nvcc and the CUDA runtime: the
 * library itself is loaded at run time (cu_init). Its major version is the
 * toolkit's (cublas64_13.dll / libcublas.so.13 for CUDA 13). */
typedef struct nmz_cublas_context *cublasHandle_t;
typedef int cublasStatus_t;
typedef int cublasOperation_t;
#define CUBLAS_STATUS_SUCCESS 0
#define CUBLAS_OP_N 0
#define CUBLAS_OP_T 1
#if defined(_MSC_VER)
#define CUBLASWINAPI __stdcall /* cuBLAS's calling convention with MSVC (no effect on x64) */
#else
#define CUBLASWINAPI
#endif
#define CUBLAS_VER_MAJOR (CUDART_VERSION / 1000)

#ifndef NMZ_CUDA_MIN_CC
#define NMZ_CUDA_MIN_CC 75 /* the lowest architecture compiled (CMake passes the real value) */
#endif

/* The few cuDNN 9 declarations used here (the legacy convolution API of
 * cudnn_cnn.h and cudnn_ops.h, ABI values from cuDNN 9's headers), so that
 * building needs nothing of cuDNN: the library is loaded at run time when the
 * "cudnn" GPU driver first asks for it. */
typedef struct nmz_cudnn_context *cudnnHandle_t;
typedef struct nmz_cudnn_tensor *cudnnTensorDescriptor_t;
typedef struct nmz_cudnn_filter *cudnnFilterDescriptor_t;
typedef struct nmz_cudnn_conv *cudnnConvolutionDescriptor_t;
typedef int cudnnStatus_t;
#define DNN_OK 0
#define DNN_FLOAT 0              /* CUDNN_DATA_FLOAT */
#define DNN_NCHW 0               /* CUDNN_TENSOR_NCHW */
#define DNN_CROSS_CORRELATION 1  /* CUDNN_CROSS_CORRELATION: what conv2d computes */
#define DNN_FMA_MATH 3           /* CUDNN_FMA_MATH: float32 FMA only, no tensor-core conversions */
#define DNN_DETERMINISTIC 1      /* CUDNN_DETERMINISTIC */
#define DNN_MAJOR 9
typedef struct dnn_perf {        /* cudnnConvolution{Fwd,BwdData,BwdFilter}AlgoPerf_t: one layout */
    int algo;
    cudnnStatus_t status;
    float time;
    size_t memory;
    int determinism;
    int math;
    int reserved[3];
} dnn_perf;
#define DNNAPI CUBLASWINAPI
typedef cudnnStatus_t(DNNAPI *pd_create)(cudnnHandle_t *);
typedef cudnnStatus_t(DNNAPI *pd_destroy)(cudnnHandle_t);
typedef cudnnStatus_t(DNNAPI *pd_set_stream)(cudnnHandle_t, cudaStream_t);
typedef size_t(DNNAPI *pd_version)(void);
typedef const char *(DNNAPI *pd_error)(cudnnStatus_t);
typedef cudnnStatus_t(DNNAPI *pd_new)(void **);
typedef cudnnStatus_t(DNNAPI *pd_free)(void *);
typedef cudnnStatus_t(DNNAPI *pd_tensor4d)(cudnnTensorDescriptor_t, int, int, int, int, int, int);
typedef cudnnStatus_t(DNNAPI *pd_filter4d)(cudnnFilterDescriptor_t, int, int, int, int, int, int);
typedef cudnnStatus_t(DNNAPI *pd_conv2d)(cudnnConvolutionDescriptor_t, int, int, int, int, int, int, int, int);
typedef cudnnStatus_t(DNNAPI *pd_math)(cudnnConvolutionDescriptor_t, int);
typedef cudnnStatus_t(DNNAPI *pd_fwd_algos)(cudnnHandle_t, cudnnTensorDescriptor_t, cudnnFilterDescriptor_t,
                                            cudnnConvolutionDescriptor_t, cudnnTensorDescriptor_t, int, int *, dnn_perf *);
typedef cudnnStatus_t(DNNAPI *pd_bwd_data_algos)(cudnnHandle_t, cudnnFilterDescriptor_t, cudnnTensorDescriptor_t,
                                                 cudnnConvolutionDescriptor_t, cudnnTensorDescriptor_t, int, int *,
                                                 dnn_perf *);
typedef cudnnStatus_t(DNNAPI *pd_bwd_filter_algos)(cudnnHandle_t, cudnnTensorDescriptor_t, cudnnTensorDescriptor_t,
                                                   cudnnConvolutionDescriptor_t, cudnnFilterDescriptor_t, int, int *,
                                                   dnn_perf *);
typedef cudnnStatus_t(DNNAPI *pd_fwd)(cudnnHandle_t, const void *, cudnnTensorDescriptor_t, const void *,
                                      cudnnFilterDescriptor_t, const void *, cudnnConvolutionDescriptor_t, int, void *,
                                      size_t, const void *, cudnnTensorDescriptor_t, void *);
typedef cudnnStatus_t(DNNAPI *pd_bwd_data)(cudnnHandle_t, const void *, cudnnFilterDescriptor_t, const void *,
                                           cudnnTensorDescriptor_t, const void *, cudnnConvolutionDescriptor_t, int, void *,
                                           size_t, const void *, cudnnTensorDescriptor_t, void *);
typedef cudnnStatus_t(DNNAPI *pd_bwd_filter)(cudnnHandle_t, const void *, cudnnTensorDescriptor_t, const void *,
                                             cudnnTensorDescriptor_t, const void *, cudnnConvolutionDescriptor_t, int,
                                             void *, size_t, const void *, cudnnFilterDescriptor_t, void *);
typedef cudnnStatus_t(DNNAPI *pd_bwd_bias)(cudnnHandle_t, const void *, cudnnTensorDescriptor_t, const void *,
                                           const void *, cudnnTensorDescriptor_t, void *);
typedef cudnnStatus_t(DNNAPI *pd_add)(cudnnHandle_t, const void *, cudnnTensorDescriptor_t, const void *, const void *,
                                      cudnnTensorDescriptor_t, void *);

/* one convolution shape's descriptors and algorithms, in a thread's state */
struct dnn_conv {
    nmz_conv_shape s;
    cudnnTensorDescriptor_t x, y, b;
    cudnnFilterDescriptor_t w;
    cudnnConvolutionDescriptor_t c;
    int fwd, bwd_data, bwd_filter; /* -1: none deterministic fits: the native code */
    size_t ws_fwd, ws_data, ws_filter;
    unsigned long long used;       /* when it was last used: the least recent is replaced */
};
#define DNN_CACHE 24
/* an algorithm's workspace at most by default (and at most a quarter of what is free): NMZ_CUDNN_WORKSPACE_MB sets
 * it (a setting since 2.3.0: a fixed 256 MiB before) */
#define DNN_WS_DEFAULT ((size_t)256 << 20)

/* ------------------------------------------------------------------ state */

typedef cublasStatus_t(CUBLASWINAPI *pf_create)(cublasHandle_t *);
typedef cublasStatus_t(CUBLASWINAPI *pf_destroy)(cublasHandle_t);
typedef cublasStatus_t(CUBLASWINAPI *pf_set_stream)(cublasHandle_t, cudaStream_t);
typedef cublasStatus_t(CUBLASWINAPI *pf_sgemm)(cublasHandle_t, cublasOperation_t, cublasOperation_t, int, int, int,
                                                const float *, const float *, int, const float *, int, const float *,
                                                float *, int);
typedef cublasStatus_t(CUBLASWINAPI *pf_get_version)(cublasHandle_t, int *);
typedef cublasStatus_t(CUBLASWINAPI *pf_set_workspace)(cublasHandle_t, void *, size_t);
typedef cublasStatus_t(CUBLASWINAPI *pf_sgemm_sb)(cublasHandle_t, cublasOperation_t, cublasOperation_t, int, int, int,
                                                   const float *, const float *, int, long long, const float *, int,
                                                   long long, const float *, float *, int, long long, int);
/* their 64-bit forms (cuBLAS 12+): a size past an int */
typedef cublasStatus_t(CUBLASWINAPI *pf_sgemm64)(cublasHandle_t, cublasOperation_t, cublasOperation_t, int64_t,
                                                  int64_t, int64_t, const float *, const float *, int64_t,
                                                  const float *, int64_t, const float *, float *, int64_t);
typedef cublasStatus_t(CUBLASWINAPI *pf_sgemm_sb64)(cublasHandle_t, cublasOperation_t, cublasOperation_t, int64_t,
                                                     int64_t, int64_t, const float *, const float *, int64_t,
                                                     long long, const float *, int64_t, long long, const float *,
                                                     float *, int64_t, long long, int64_t);

#define MAX_PENDING 64
#define GSCAL_RING 16 /* graph_run's blocks of step numbers: a run does not wait for the one before */
#define DEVICE_RESERVE_DEFAULT ((size_t)64 << 20) /* left free on the device, whatever the cap (g.reserve: set by
                                                      * nmz_backend_memory_reserve or NMZ_CUDA_RESERVE_MB) */

typedef struct alloc_slot {
    void *p;
    size_t n;
} alloc_slot;

/* shared by every thread: the device, cuBLAS, the memory accounting (g_mu) */
static struct {
    int ready;
    int dev;
    cudaDeviceProp prop;
    void *lib;
    pf_create create;
    pf_destroy destroy;
    pf_set_stream set_stream;
    pf_sgemm sgemm;
    pf_sgemm_sb sgemm_sb; /* strided batched: attention, one GEMM per head */
    pf_sgemm64 sgemm64;       /* cublasSgemm_v2_64 (cuBLAS 12+), or NULL: then sgemm splits a product past an int */
    pf_sgemm_sb64 sgemm_sb64; /* cublasSgemmStridedBatched_64 (cuBLAS 12+), or NULL */
    pf_set_workspace set_workspace; /* cublasSetWorkspace_v2 (cuBLAS 11.6+), or NULL */
    int blas_version;
    size_t used, peak;
    size_t limit, limit_default; /* what alloc may hand out */
    size_t reserve;              /* what alloc leaves free on the device (0 until set: the default) */
    /* the device memory lost beyond what this library counts (mem_uncounted): the driver's free memory and the
     * library's count when the device started, and the loss now and at most, seen at each allocation */
    size_t free0, used0, uncounted, uncounted_peak;
    alloc_slot *slots; /* open addressing: device pointer → bytes */
    size_t n_slots, n_live;
} g;
static std::mutex g_mu; /* the allocation table, used/peak/limit */

/* one per host thread that computes, from a pool:
 * a thread takes a state on its first op and gives it back when it
 * ends, and the next thread takes it again. Nothing of CUDA happens at a
 * thread's end: on Windows that runs under the loader lock, where freeing
 * CUDA objects did not give the memory back (a server's thread per request
 * left ~8 MiB on the device each, until Windows paged the card to the host
 * and every kernel crawled). */
/* a thread's grow-only buffers: the fused sequences' (0 … 3), the attention ops' (WORK_ATTN: the backward's dP, the
 * forward's few-rows chunks; WORK_HEADS: a long block's stacked heads), the workspace slots (WORK_SLOT + k) */
enum { WORK_ATTN = 4, WORK_HEADS, WORK_SLOT, N_WORK = WORK_SLOT + NMZ_WORKSPACE_SLOTS };
struct cu_thread {
    int started = 0;                  /* the CUDA objects below exist             */
    int busy = 0;                     /* a thread holds it (g_tmu)                */
    cudaStream_t stream = 0;
    cublasHandle_t blas = NULL;
    void *blas_ws = NULL;             /* cuBLAS's workspace, allocated here: counted and under the cap */
    double *pinned = NULL;            /* MAX_PENDING scalars on their way to the host */
    double *dscal = NULL;             /* the same on the device                       */
    double *pend_dst[MAX_PENDING] = {};
    int n_pending = 0;
    double sink = 0.0;                /* where a scalar keep or step_check took goes, if not the last one queued */
    double *kept = NULL;              /* keep's list on the device, room for kept_cap, its count in kcount */
    size_t kept_cap = 0;
    int *kcount = NULL;
    void *scratch = NULL;             /* reductions' partial sums, offsets           */
    size_t scratch_cap = 0;
    float *work[N_WORK] = {}; /* by WORK_* */
    unsigned *attn_count = NULL; /* the attention few-rows kernel's counters (ATTN_ROW_BLOCKS)                    */
    size_t work_cap[N_WORK] = {};
    /* cuDNN: this thread's handle, its workspace (counted), one entry per convolution shape */
    struct nmz_cudnn_context *dnn = NULL;
    void *dnn_ws = NULL;
    size_t dnn_ws_cap = 0;
    struct dnn_conv *convs = NULL;
    int n_convs = 0;
    /* graphs of a training step: recording now, and the optimizer's step numbers */
    int capturing = 0;
    int capture_unsafe = 0;           /* the recording used the host (an upload, a download, the PRNG): discard it */
    float *gscal = NULL;              /* on the device: [lr, bc1, bc2] the recorded optimizer ops read; [3]: the
                                         stop of step_check (0: off), read by the recorded ops that change state */
    float *gscal_h = NULL;            /* pinned: GSCAL_RING blocks of 4, what graph_run copies there   */
    cudaEvent_t gscal_ev[GSCAL_RING] = {}; /* recorded after each block's copy: the block is free again once it ran */
    int gscal_next = 0;
    /* steps that do not wait (ABI 7): a checked scalar goes to sring[count % NMZ_STEP_RING] */
    int *scount = NULL;               /* on the device: the checks run since step_reset                    */
    double *sring = NULL;             /* mapped pinned memory: the host's address ...                    */
    double *sring_d = NULL;           /* ... and the device's                                              */
    cudaEvent_t sev[NMZ_STEP_RING] = {}; /* step_mark's events, by k % NMZ_STEP_RING                        */
    int64_t smark[NMZ_STEP_RING] = {}; /* the check each event marks + 1 (0: none)                        */
};
/* the calling thread's claim on a state: its end gives the state back */
struct cu_claim {
    cu_thread *t = NULL;
    ~cu_claim();
};
static thread_local cu_claim t_claim;
static cu_thread *thread_state(void);
static void dnn_thread_free(cu_thread *t);
#define TS (thread_state())

static nmz_backend g_be;

static nmz_status cuda_fail(cudaError_t e, const char *what) {
    (void)cudaGetLastError(); /* clear it: the next call should not see it again */
    return nmz_backend_error(e == cudaErrorMemoryAllocation ? NMZ_ERR_NOMEM : NMZ_ERR_STATE, "CUDA: %s: %s", what,
                             cudaGetErrorString(e));
}

static nmz_status check(const char *what) {
    cudaError_t e = cudaGetLastError();
    return e == cudaSuccess ? NMZ_OK : cuda_fail(e, what);
}

/* ------------------------------------------------------- allocation table */

static size_t slot_of(void *p) {
    uintptr_t h = (uintptr_t)p;
    h ^= h >> 17;
    h *= (uintptr_t)0x9E3779B97F4A7C15ull;
    return (size_t)(h ^ (h >> 31)) & (g.n_slots - 1);
}

static int table_put(void *p, size_t n) {
    size_t i;
    if ((g.n_live + 1) * 2 > g.n_slots) { /* grow: rehash */
        size_t old = g.n_slots, k;
        alloc_slot *os = g.slots;
        alloc_slot *ns = (alloc_slot *)calloc(old ? old * 2 : 256, sizeof *ns);
        if (!ns) return 0;
        g.slots = ns;
        g.n_slots = old ? old * 2 : 256;
        for (k = 0; k < old; k++)
            if (os[k].p) {
                i = slot_of(os[k].p);
                while (g.slots[i].p) i = (i + 1) & (g.n_slots - 1);
                g.slots[i] = os[k];
            }
        free(os);
    }
    i = slot_of(p);
    while (g.slots[i].p) i = (i + 1) & (g.n_slots - 1);
    g.slots[i].p = p;
    g.slots[i].n = n;
    g.n_live++;
    return 1;
}

static size_t table_take(void *p) {
    size_t i, n, j;
    if (!g.n_slots) return 0;
    i = slot_of(p);
    while (g.slots[i].p && g.slots[i].p != p) i = (i + 1) & (g.n_slots - 1);
    if (!g.slots[i].p) return 0;
    n = g.slots[i].n;
    g.slots[i].p = NULL;
    g.n_live--;
    /* re-insert the rest of the cluster (linear probing deletion) */
    for (j = (i + 1) & (g.n_slots - 1); g.slots[j].p; j = (j + 1) & (g.n_slots - 1)) {
        alloc_slot s = g.slots[j];
        size_t k = slot_of(s.p);
        g.slots[j].p = NULL;
        while (g.slots[k].p) k = (k + 1) & (g.n_slots - 1);
        g.slots[k] = s;
    }
    return n;
}

/* what cudaMalloc takes for an allocation (measured with CUDA 13.5 on Windows): above 1 MiB whole pages of 2 MiB (an
 * allocation of 1.1 MiB takes 2 MiB, of 2.1 MiB 4 MiB); up to 1 MiB pages shared with other small allocations,
 * counted at their size. What the library holds, its cap and its plans count this: SmolLM-135M's training holds
 * 31% more than its tensors' sizes, its tensors of 1.3 to 3.5 MiB taking 2 and 4 MiB, and the count is within 3% of
 * what the device lost. */
#define DEVICE_PAGE ((size_t)2 << 20)
static size_t dev_bytes(size_t bytes) {
    if (!bytes) bytes = 4;
    return bytes > DEVICE_PAGE / 2 ? (bytes + DEVICE_PAGE - 1) / DEVICE_PAGE * DEVICE_PAGE : (bytes + 511) / 512 * 512;
}

/* the reserve in force: set, else NMZ_CUDA_RESERVE_MB, else 64 MiB */
static size_t reserve_default(void) {
    const char *env = getenv("NMZ_CUDA_RESERVE_MB");
    return env && atof(env) >= 0.0 && env[0] ? (size_t)(atof(env) * 1048576.0) : DEVICE_RESERVE_DEFAULT;
}

/* the driver's free memory fr seen now: what the process lost since the device started beyond the library's own
 * count (g_mu held) */
static void uncounted_seen(size_t fr) {
    const long long lost = (long long)g.free0 - (long long)fr, counted = (long long)g.used - (long long)g.used0;
    g.uncounted = lost > counted ? (size_t)(lost - counted) : 0;
    if (g.uncounted > g.uncounted_peak) g.uncounted_peak = g.uncounted;
}

static size_t cu_allocated(const nmz_backend *be, size_t bytes) {
    (void)be;
    return dev_bytes(bytes);
}

static void *cu_alloc(const nmz_backend *be, size_t bytes) {
    void *p = NULL;
    cudaError_t e;
    std::lock_guard<std::mutex> lock(g_mu);
    (void)be;
    if (!bytes) bytes = 4;
    const size_t took = dev_bytes(bytes); /* what the device gives: what is counted */
    if (g.limit && g.used + took > g.limit) { /* beyond the cap the driver would page memory out (WDDM) */
        nmz_backend_error(NMZ_ERR_NOMEM,
                          "out of GPU memory: %.1f MiB more were needed and the library already holds %.1f MiB of the "
                          "%.0f MiB it may use (%s). Try a smaller batch size (or a smaller model)",
                          took / 1048576.0, g.used / 1048576.0, g.limit / 1048576.0,
                          g.limit == g.limit_default ? "what was free on the device when it started; NMZ_CUDA_MEMORY "
                                                       "or nmz_backend_memory_limit change it"
                                                     : "the limit set with NMZ_CUDA_MEMORY or nmz_backend_memory_limit");
        return NULL;
    }
    { /* and what the device has: the cap counts this library's memory only, while the
       * context, the driver and other programs use the card too; beyond its memory WDDM would page */
        size_t fr = 0, tot = 0;
        if (cudaMemGetInfo(&fr, &tot) == cudaSuccess) uncounted_seen(fr);
        else fr = SIZE_MAX; /* (not known: cudaMalloc says) */
        if (fr < took + g.reserve) {
            nmz_backend_error(NMZ_ERR_NOMEM,
                              "out of GPU memory: %.1f MiB more were needed and the device has %.1f MiB free of %.0f MiB "
                              "(this library holds %.1f MiB; the CUDA context, the driver and other programs the rest), "
                              "and %.0f MiB stay free so that the driver does not page GPU memory out to the host. Try a "
                              "smaller batch size (or a smaller model)",
                              took / 1048576.0, fr / 1048576.0, tot / 1048576.0, g.used / 1048576.0,
                              g.reserve / 1048576.0);
            return NULL;
        }
        (void)cudaGetLastError();
    }
    e = cudaMalloc(&p, bytes);
    if (e != cudaSuccess) {
        size_t fr = 0, tot = 0;
        (void)cudaGetLastError();
        cudaMemGetInfo(&fr, &tot);
        nmz_backend_error(NMZ_ERR_NOMEM,
                          "out of GPU memory: %.1f MiB more were needed; the library holds %.1f MiB, %.1f MiB of %.0f "
                          "MiB are free. Try a smaller batch size (or a smaller model)",
                          took / 1048576.0, g.used / 1048576.0, fr / 1048576.0, tot / 1048576.0);
        return NULL;
    }
    if (!table_put(p, took)) {
        cudaFree(p);
        nmz_backend_error(NMZ_ERR_NOMEM, "out of host memory");
        return NULL;
    }
    g.used += took;
    if (g.used > g.peak) g.peak = g.used;
    return p;
}

static void cu_release(const nmz_backend *be, void *p) {
    (void)be;
    if (!p) return;
    {
        std::lock_guard<std::mutex> lock(g_mu);
        g.used -= table_take(p);
    }
    cudaFree(p);
}

/* ------------------------------------------- the per-thread state pool */

#define KEEP_IDLE 4                     /* started states nobody holds, kept for the next threads */
#define MAX_EXTRA 16                    /* torn down at most per take                              */
#define BLAS_WS_BYTES ((size_t)4 << 20) /* cuBLAS's own default workspace below compute 9.0        */
/* every state made; never freed, like the mutex (a thread may end after the
 * program's static destructors ran, and its claim gives the state back) */
static cu_thread **g_states;
static int g_n_states, g_cap_states;
static std::mutex &tmu(void) {
    static std::mutex *m = new std::mutex;
    return *m;
}
static cu_thread g_none; /* when no state could be had: its NULLs make the ops fail with a message */

/* free what a state holds on the device; its holder's next op makes it again.
 * Called by a live thread only, without g_tmu held */
static void teardown(cu_thread *t) {
    int i;
    if (!t->started) return;
    if (t->stream) cudaStreamSynchronize(t->stream);
    for (i = 0; i < N_WORK; i++) {
        if (t->work[i]) cu_release(&g_be, t->work[i]);
        t->work[i] = NULL;
        t->work_cap[i] = 0;
    }
    if (t->scratch) cu_release(&g_be, t->scratch);
    t->scratch = NULL;
    t->scratch_cap = 0;
    if (t->dscal) cu_release(&g_be, t->dscal);
    t->dscal = NULL;
    dnn_thread_free(t); /* cuDNN's handle, descriptors and workspace */
    if (t->gscal) cu_release(&g_be, t->gscal); /* a graph's step numbers */
    t->gscal = NULL;
    if (t->gscal_h) cudaFreeHost(t->gscal_h);
    t->gscal_h = NULL;
    for (i = 0; i < GSCAL_RING; i++) {
        if (t->gscal_ev[i]) cudaEventDestroy(t->gscal_ev[i]);
        t->gscal_ev[i] = NULL;
    }
    t->gscal_next = 0;
    if (t->kept) cu_release(&g_be, t->kept); /* keep's list */
    t->kept = NULL;
    t->kept_cap = 0;
    if (t->kcount) cu_release(&g_be, t->kcount);
    t->kcount = NULL;
    if (t->scount) cu_release(&g_be, t->scount); /* the step ring */
    t->scount = NULL;
    if (t->attn_count) cu_release(&g_be, t->attn_count);
    t->attn_count = NULL;
    if (t->sring) cudaFreeHost(t->sring);
    t->sring = t->sring_d = NULL;
    for (i = 0; i < NMZ_STEP_RING; i++) {
        if (t->sev[i]) cudaEventDestroy(t->sev[i]);
        t->sev[i] = NULL;
        t->smark[i] = 0;
    }
    if (t->pinned) cudaFreeHost(t->pinned);
    t->pinned = NULL;
    if (t->blas && g.destroy) g.destroy(t->blas);
    t->blas = NULL;
    if (t->blas_ws) cu_release(&g_be, t->blas_ws); /* after the handle that used it */
    t->blas_ws = NULL;
    if (t->stream) cudaStreamDestroy(t->stream);
    t->stream = 0;
    t->n_pending = 0;
    t->started = 0;
}

/* a state's CUDA objects, made by the thread that took it; a failure leaves
 * NULLs that make the ops fail with a message, not crash */
static void state_start(cu_thread *t) {
    t->started = 1;
    if (cudaStreamCreateWithFlags(&t->stream, cudaStreamNonBlocking) != cudaSuccess) {
        (void)cudaGetLastError();
        t->stream = 0;
        nmz_backend_error(NMZ_ERR_STATE, "CUDA: could not create a stream for this thread");
        return;
    }
    if (g.create(&t->blas) != CUBLAS_STATUS_SUCCESS || g.set_stream(t->blas, t->stream) != CUBLAS_STATUS_SUCCESS) {
        t->blas = NULL;
        nmz_backend_error(NMZ_ERR_STATE, "CUDA: could not start cuBLAS for this thread");
    } else if (g.set_workspace) { /* after set_stream, which resets it to cuBLAS's own */
        t->blas_ws = cu_alloc(&g_be, BLAS_WS_BYTES);
        if (t->blas_ws && g.set_workspace(t->blas, t->blas_ws, BLAS_WS_BYTES) != CUBLAS_STATUS_SUCCESS) {
            cu_release(&g_be, t->blas_ws);
            t->blas_ws = NULL;
        }
    }
    if (cudaMallocHost((void **)&t->pinned, MAX_PENDING * sizeof(double)) != cudaSuccess) {
        (void)cudaGetLastError();
        t->pinned = NULL;
    }
    t->dscal = (double *)cu_alloc(&g_be, MAX_PENDING * sizeof(double));
}

/* a state for the calling thread: a started one nobody holds, else one to
 * start, else a new one. Started states beyond KEEP_IDLE that nobody holds
 * are torn down here, by a live thread (never at a thread's end). */
static cu_thread *pool_take(void) {
    cu_thread *t = NULL, *extra[MAX_EXTRA];
    int i, n_extra = 0, idle = 0;
    {
        std::lock_guard<std::mutex> lock(tmu());
        for (i = 0; i < g_n_states; i++) {
            cu_thread *s = g_states[i];
            if (!s->busy && (!t || (s->started && !t->started))) t = s;
        }
        if (!t) {
            if (g_n_states == g_cap_states) {
                int cap = g_cap_states ? g_cap_states * 2 : 16;
                cu_thread **n = (cu_thread **)realloc(g_states, (size_t)cap * sizeof *n);
                if (!n) return NULL;
                g_states = n;
                g_cap_states = cap;
            }
            t = new (std::nothrow) cu_thread;
            if (!t) return NULL;
            g_states[g_n_states++] = t;
        }
        t->busy = 1;
        for (i = 0; i < g_n_states && n_extra < MAX_EXTRA; i++) {
            cu_thread *s = g_states[i];
            if (!s->busy && s->started && ++idle > KEEP_IDLE) {
                s->busy = 1; /* ours while it is torn down */
                extra[n_extra++] = s;
            }
        }
    }
    for (i = 0; i < n_extra; i++) {
        teardown(extra[i]);
        std::lock_guard<std::mutex> lock(tmu());
        extra[i]->busy = 0;
    }
    return t;
}

/* the calling thread's stream, cuBLAS handle and buffers: its claimed state,
 * claimed (and started) on its first op */
static cu_thread *thread_state(void) {
    cu_thread *t = t_claim.t;
    if (t && t->started) return t;
    if (!t) {
        if (cudaSetDevice(g.dev) != cudaSuccess) { /* the runtime's device is per host thread */
            (void)cudaGetLastError();
            nmz_backend_error(NMZ_ERR_STATE, "CUDA: could not select the device for this thread");
            g_none.started = 1;
            return &g_none;
        }
        if (!(t = pool_take())) {
            nmz_backend_error(NMZ_ERR_NOMEM, "out of host memory for this thread's CUDA state");
            g_none.started = 1;
            return &g_none;
        }
        t_claim.t = t;
    }
    if (!t->started) state_start(t);
    return t;
}

/* the thread ends: its state goes back to the pool as it is (no CUDA call
 * here: see cu_thread). The next holder's ops queue after the ended thread's
 * on the same stream; the scalars still on their way were the ended thread's. */
cu_claim::~cu_claim() {
    if (!t) return;
    std::lock_guard<std::mutex> lock(tmu());
    t->n_pending = 0;
    t->busy = 0;
    t = NULL;
}

/* nothing computes: every state's CUDA objects go (a holder makes them again
 * on its next op), and the context too when no tensor holds device memory
 * (cudaDeviceReset; the next op starts it again). The states are torn down
 * without g_tmu held, so a thread ending meanwhile never waits on CUDA. */
/* the states no thread holds go, while other threads compute: each is held by this thread while it is torn down
 * (as pool_take tears down the states beyond KEEP_IDLE), so no thread takes it meanwhile */
static int cu_trim_unheld(const nmz_backend *be) {
    cu_thread **idle = NULL;
    int i, n = 0;
    (void)be;
    {
        std::lock_guard<std::mutex> lock(tmu());
        if (g_n_states && (idle = (cu_thread **)malloc((size_t)g_n_states * sizeof *idle)) != NULL)
            for (i = 0; i < g_n_states; i++)
                if (!g_states[i]->busy && g_states[i]->started) {
                    g_states[i]->busy = 1;
                    idle[n++] = g_states[i];
                }
    }
    for (i = 0; i < n; i++) teardown(idle[i]);
    {
        std::lock_guard<std::mutex> lock(tmu());
        for (i = 0; i < n; i++) idle[i]->busy = 0;
    }
    free(idle);
    return n;
}

/* the calling thread lets go of its state (nmz_backend_thread_release): as when it ends (~cu_claim), with
 * give_back its CUDA objects and buffers torn down first (by this live thread, as teardown wants) */
static void cu_thread_release(const nmz_backend *be, int give_back) {
    cu_thread *t = t_claim.t;
    (void)be;
    if (!t) return;
    if (give_back) teardown(t);
    std::lock_guard<std::mutex> lock(tmu());
    t->n_pending = 0;
    t->busy = 0;
    t_claim.t = NULL;
}

static nmz_status cu_trim(const nmz_backend *be, size_t *freed, size_t *held) {
    size_t before, after;
    cu_thread **all = NULL;
    int i, n = 0;
    (void)be;
    {
        std::lock_guard<std::mutex> lock(g_mu);
        before = g.used;
    }
    {
        std::lock_guard<std::mutex> lock(tmu());
        if (g_n_states && (all = (cu_thread **)malloc((size_t)g_n_states * sizeof *all)) != NULL) {
            memcpy(all, g_states, (size_t)g_n_states * sizeof *all);
            n = g_n_states;
        }
    }
    for (i = 0; i < n; i++) teardown(all[i]);
    free(all);
    {
        std::lock_guard<std::mutex> lock(g_mu);
        after = g.used;
    }
    if (after == 0) {
        cudaDeviceSynchronize();
        cudaDeviceReset();
        (void)cudaGetLastError();
    }
    if (freed) *freed = before - after;
    if (held) *held = after;
    return NMZ_OK;
}

/* grow-only work space for reductions */
static void *scratch(size_t bytes) {
    if (bytes > TS->scratch_cap) {
        if (TS->scratch) cu_release(&g_be, TS->scratch);
        TS->scratch_cap = 0;
        TS->scratch = cu_alloc(&g_be, bytes < 65536 ? 65536 : bytes);
        if (!TS->scratch) return NULL;
        TS->scratch_cap = bytes < 65536 ? 65536 : bytes;
    }
    return TS->scratch;
}

/* grow-only buffers of the fused sequence kernels (one op at a time on one
 * stream, so they are never in use by two ops) */
static float *work(int i, size_t floats) {
    if (floats > TS->work_cap[i]) {
        if (TS->work[i]) cu_release(&g_be, TS->work[i]);
        TS->work_cap[i] = 0;
        TS->work[i] = (float *)cu_alloc(&g_be, floats * sizeof(float));
        if (!TS->work[i]) return NULL;
        TS->work_cap[i] = floats;
    }
    return TS->work[i];
}

/* the layers' shared backward buffers: slot k is work[WORK_SLOT + k] */
static float *cu_workspace(const nmz_backend *be, int slot, size_t floats) {
    (void)be;
    if (slot < 0 || slot >= NMZ_WORKSPACE_SLOTS) return NULL;
    return work(WORK_SLOT + slot, floats ? floats : 1);
}

static nmz_status cu_upload(const nmz_backend *be, void *dev, const void *host, size_t bytes) {
    (void)be;
    if (!bytes) return NMZ_OK;
    if (TS->capturing) TS->capture_unsafe = 1; /* host data in a graph: the step does not repeat */
    if (cudaMemcpyAsync(dev, host, bytes, cudaMemcpyHostToDevice, TS->stream) != cudaSuccess)
        return cuda_fail(cudaGetLastError(), "copy to the device");
    return NMZ_OK;
}

static nmz_status cu_sync(const nmz_backend *be);

static nmz_status cu_download(const nmz_backend *be, void *host, const void *dev, size_t bytes) {
    (void)be;
    if (!bytes) return NMZ_OK;
    if (TS->capturing) { /* the host needs a value in the middle of the step: no graph */
        TS->capture_unsafe = 1;
        return NMZ_OK;
    }
    if (cudaMemcpyAsync(host, dev, bytes, cudaMemcpyDeviceToHost, TS->stream) != cudaSuccess)
        return cuda_fail(cudaGetLastError(), "copy to the host");
    return cu_sync(&g_be);
}

static nmz_status cu_sync(const nmz_backend *be) {
    cudaError_t e;
    int i;
    (void)be;
    if (TS->capturing) { /* a sync inside a recording: the step is not one graph (its record is discarded) */
        TS->capture_unsafe = 1;
        return NMZ_OK;
    }
    e = cudaStreamSynchronize(TS->stream);
    if (e != cudaSuccess) return cuda_fail(e, "a kernel failed");
    for (i = 0; i < TS->n_pending; i++) *TS->pend_dst[i] = TS->pinned[i];
    TS->n_pending = 0;
    return NMZ_OK;
}

/* the device slot an op's scalar goes to; it reaches *dst at the next sync */
static double *scalar_slot(double *dst) {
    if (!TS->dscal || !TS->pinned) return NULL;
    if (TS->n_pending == MAX_PENDING && TS->capturing) { /* a recording that queues so many is not a step's */
        TS->capture_unsafe = 1;
        TS->n_pending = 0;
    }
    if (TS->n_pending == MAX_PENDING && cu_sync(&g_be) != NMZ_OK) return NULL;
    TS->pend_dst[TS->n_pending] = dst;
    return TS->dscal + TS->n_pending;
}

static nmz_status scalar_send(void) { /* after the kernel that wrote the slot */
    int i = TS->n_pending++;
    if (cudaMemcpyAsync(&TS->pinned[i], TS->dscal + i, sizeof(double), cudaMemcpyDeviceToHost, TS->stream) != cudaSuccess)
        return cuda_fail(cudaGetLastError(), "copy a result to the host");
    return check("a reduction");
}

/* ------------------------------------------------------------- launching */

#define TPB 256
static unsigned blocks_for(size_t n) {
    size_t b = (n + TPB - 1) / TPB;
    if (b < 1) b = 1;
    return (unsigned)(b > 8192 ? 8192 : b);
}
static unsigned warps_blocks(size_t warps) { /* 8 warps per block */
    size_t b = (warps + 7) / 8;
    return (unsigned)(b < 1 ? 1 : b > 65535 ? 65535 : b);
}
#define GRID_STRIDE(i, n) for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < (n); i += (size_t)gridDim.x * blockDim.x)
/* the same with an index type I: unsigned when every index of the kernel fits in 31 bits (see FITS32), so
 * that the divisions decomposing it are 32-bit — 64-bit division is emulated, many times slower */
#define GRID_STRIDE_T(I, i, n) for (I i = (I)blockIdx.x * blockDim.x + threadIdx.x; i < (I)(n); i += (I)gridDim.x * blockDim.x)
#define FITS32(n) ((size_t)(n) < ((size_t)1 << 31))
#define WARP_ID() (((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5)
#define WARP_STRIDE() (((size_t)gridDim.x * blockDim.x) >> 5)
#define NEED(p) \
    if (!(p)) return nmz__op_failed()

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return __shfl_sync(0xffffffffu, v, 0);
}
__device__ __forceinline__ double warp_sumd(double v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return __shfl_sync(0xffffffffu, v, 0);
}
__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, o));
    return __shfl_sync(0xffffffffu, v, 0);
}
/* the first index of the largest value of the warp's (value, index) pairs */
__device__ __forceinline__ void warp_argmax(float &v, int &i) {
    for (int o = 16; o > 0; o >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, v, o);
        int oi = __shfl_down_sync(0xffffffffu, i, o);
        if (ov > v || (ov == v && oi < i)) v = ov, i = oi;
    }
    v = __shfl_sync(0xffffffffu, v, 0);
    i = __shfl_sync(0xffffffffu, i, 0);
}

/* --------------------------------------------- reductions to one double */

/* partial[block] = Σ of its share; then one thread sums the partials in order */
__global__ void k_sum_partials(const double *part, int n, double scale, double *out, int add) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        double s = 0;
        for (int i = 0; i < n; i++) s += part[i];
        s *= scale;
        *out = add ? *out + s : s;
    }
}

__device__ __forceinline__ void block_reduce_store(double v, double *part) {
    __shared__ double sh[TPB / 32];
    v = warp_sumd(v);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x < 32) {
        double w = threadIdx.x < blockDim.x / 32 ? sh[threadIdx.x] : 0.0;
        w = warp_sumd(w);
        if (threadIdx.x == 0) part[blockIdx.x] = w;
    }
}

__global__ void k_sumsq(size_t n, const float *x, double *part) {
    double s = 0;
    GRID_STRIDE(i, n) s += (double)x[i] * x[i];
    block_reduce_store(s, part);
}

__global__ void k_sum_rows(size_t n, const double *v, double *part) {
    double s = 0;
    GRID_STRIDE(i, n) s += v[i];
    block_reduce_store(s, part);
}

__global__ void k_mse_sum(size_t n, const float *y, const float *t, double *part) {
    double s = 0;
    GRID_STRIDE(i, n) {
        double e = (double)y[i] - t[i];
        s += 0.5 * e * e;
    }
    block_reduce_store(s, part);
}

/* --------------------------------------------------------------- kernels */

__global__ void k_fill(size_t n, float v, float *x) {
    GRID_STRIDE(i, n) x[i] = v;
}
__global__ void k_add(size_t n, const float *a, const float *b, float *o) {
    GRID_STRIDE(i, n) o[i] = a[i] + b[i];
}
__global__ void k_mul(size_t n, const float *a, const float *b, float *o) {
    GRID_STRIDE(i, n) o[i] = a[i] * b[i];
}
__global__ void k_add_bias(size_t n, int cols, float *y, const float *b) {
    GRID_STRIDE(i, n) y[i] += b[i % (size_t)cols];
}
template <typename I> __global__ void k_add_bias3(I n, int B, int C, float *y, const float *bias) {
    GRID_STRIDE_T(I, i, n) y[i] += bias[(i / (I)C) % (I)B];
}
template <typename I> __global__ void k_transpose3(int A, int B, int C, const float *in, float *out) {
    I n = (I)A * B * C;
    GRID_STRIDE_T(I, i, n) { /* i = (b·A + a)·C + c in the output */
        I c = i % (I)C, ba = i / (I)C, a = ba % (I)A, b = ba / (I)A;
        out[i] = in[(a * B + b) * C + c];
    }
}

/* column sums of a (or a ⊙ b), block (32 columns × 8 lanes), partials [gy, cols] */
__global__ void k_colsum_part(size_t rows, int cols, const float *a, const float *b, double *part) {
    __shared__ double sh[8][33];
    int c = blockIdx.x * 32 + threadIdx.x;
    double s = 0;
    if (c < cols)
        for (size_t r = (size_t)blockIdx.y * 8 + threadIdx.y; r < rows; r += (size_t)gridDim.y * 8) {
            float v = a[r * cols + c];
            s += b ? (double)v * b[r * cols + c] : (double)v;
        }
    sh[threadIdx.y][threadIdx.x] = s;
    __syncthreads();
    if (threadIdx.y == 0 && c < cols) {
        for (int k = 1; k < 8; k++) s += sh[k][threadIdx.x];
        part[(size_t)blockIdx.y * cols + c] = s;
    }
}
__global__ void k_colsum_finish(int parts, int cols, const double *part, float *out) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < cols) {
        double s = 0;
        for (int p = 0; p < parts; p++) s += part[(size_t)p * cols + c];
        out[c] += (float)s;
    }
}

__global__ void k_rowsum(size_t rows, size_t cols, const float *a, float *out) {
    for (size_t r = WARP_ID(); r < rows; r += WARP_STRIDE()) {
        int lane = threadIdx.x & 31;
        double s = 0;
        for (size_t c = lane; c < cols; c += 32) s += a[r * cols + c];
        s = warp_sumd(s);
        if (lane == 0) out[r] += (float)s;
    }
}

/* ----------------------------------------------------------- activations */

__device__ __forceinline__ float sigmoid_f(float z) {
    if (z >= 0.0f) return 1.0f / (1.0f + expf(-z));
    {
        float e = expf(z);
        return e / (1.0f + e);
    }
}
__device__ __forceinline__ float act_f(int a, float z, float alpha) {
    switch (a) {
    case NMZ_ACT_SIGMOID: return sigmoid_f(z);
    case NMZ_ACT_TANH: return tanhf(z);
    case NMZ_ACT_RELU: return z > 0.0f ? z : 0.0f;
    case NMZ_ACT_LEAKY_RELU: return z > 0.0f ? z : alpha * z;
    case NMZ_ACT_GELU: return z * 0.5f * (1.0f + erff(z * 0.70710678118654752440f));
    case NMZ_ACT_GELU_TANH: {
        /* in double, like the CPU: the tanh of a large |u| must not lose the tail */
        double zd = z, t = tanh(0.79788456080286535588 * (zd + 0.044715 * zd * zd * zd));
        return (float)(0.5 * zd * (1.0 + t));
    }
    default: return z;
    }
}
__device__ __forceinline__ float act_d(int a, float z, float alpha) {
    switch (a) {
    case NMZ_ACT_LINEAR: return 1.0f;
    case NMZ_ACT_SIGMOID: {
        float s = sigmoid_f(z);
        return s * (1.0f - s);
    }
    case NMZ_ACT_TANH: {
        float t = tanhf(z);
        return 1.0f - t * t;
    }
    case NMZ_ACT_RELU: return z > 0.0f ? 1.0f : 0.0f;
    case NMZ_ACT_LEAKY_RELU: return z > 0.0f ? 1.0f : alpha;
    case NMZ_ACT_GELU:
        return 0.5f * (1.0f + erff(z * 0.70710678118654752440f)) + z * 0.39894228040143267794f * expf(-0.5f * z * z);
    case NMZ_ACT_GELU_TANH: {
        double zd = z, t = tanh(0.79788456080286535588 * (zd + 0.044715 * zd * zd * zd));
        return (float)(0.5 * (1.0 + t) + 0.5 * zd * (1.0 - t * t) * 0.79788456080286535588 * (1.0 + 3.0 * 0.044715 * zd * zd));
    }
    default: return 1.0f;
    }
}
__global__ void k_act_fwd(int a, float alpha, size_t n, const float *z, float *y) {
    GRID_STRIDE(i, n) y[i] = act_f(a, z[i], alpha);
}
__global__ void k_act_bwd(int a, float alpha, size_t n, const float *z, const float *dy, float *dz, float *fp) {
    GRID_STRIDE(i, n) {
        float d = act_d(a, z[i], alpha);
        if (fp) fp[i] = d;
        dz[i] = dy[i] * d;
    }
}

/* one warp per row */
__global__ void k_softmax(size_t rows, int cols, const float *z, float *p) {
    for (size_t r = WARP_ID(); r < rows; r += WARP_STRIDE()) {
        const float *zr = z + r * cols;
        float *pr = p + r * cols;
        int lane = threadIdx.x & 31;
        float mx = -INFINITY;
        double sum = 0;
        for (int k = lane; k < cols; k += 32) mx = fmaxf(mx, zr[k]);
        mx = warp_max(mx);
        for (int k = lane; k < cols; k += 32) sum += expf(zr[k] - mx);
        sum = warp_sumd(sum);
        const float inv = (float)(1.0 / sum); /* one reciprocal per row, not a float64 division per value */
        for (int k = lane; k < cols; k += 32) pr[k] = expf(zr[k] - mx) * inv;
    }
}
__global__ void k_softmax_bwd(size_t rows, int cols, const float *p, const float *dy, float *dz) {
    for (size_t r = WARP_ID(); r < rows; r += WARP_STRIDE()) {
        const float *pr = p + r * cols, *gr = dy + r * cols;
        float *dr = dz + r * cols;
        int lane = threadIdx.x & 31;
        double dot = 0;
        for (int k = lane; k < cols; k += 32) dot += (double)gr[k] * pr[k];
        dot = warp_sumd(dot);
        for (int k = lane; k < cols; k += 32) dr[k] = (float)(pr[k] * ((double)gr[k] - dot));
    }
}

/* per row: −Σ t·log p (from z by log-sum-exp, or from p) */
__global__ void k_ce_rows(size_t rows, int cols, const float *y, const float *t, const float *z, double *out) {
    for (size_t r = WARP_ID(); r < rows; r += WARP_STRIDE()) {
        const float *tr = t + r * cols;
        int lane = threadIdx.x & 31;
        double total = 0;
        if (z) {
            const float *zr = z + r * cols;
            float mx = -INFINITY;
            double sum = 0, lse;
            for (int k = lane; k < cols; k += 32) mx = fmaxf(mx, zr[k]);
            mx = warp_max(mx);
            for (int k = lane; k < cols; k += 32) sum += expf(zr[k] - mx); /* float exp, float64 sum */
            sum = warp_sumd(sum);
            lse = mx + log(sum);
            for (int k = lane; k < cols; k += 32)
                if (tr[k] != 0.0f) total -= tr[k] * ((double)zr[k] - lse);
        } else {
            const float *pr = y + r * cols;
            for (int k = lane; k < cols; k += 32)
                if (tr[k] != 0.0f) total -= tr[k] * log(fmax((double)pr[k], 1e-300));
        }
        total = warp_sumd(total);
        if (lane == 0) out[r] = total;
    }
}
__global__ void k_mse_grad(size_t n, double inv, const float *y, const float *t, float *g) {
    GRID_STRIDE(i, n) g[i] = (float)(((double)y[i] - t[i]) * inv);
}
__global__ void k_ce_grad(size_t rows, int cols, double inv, const float *p, const float *t, float *g) {
    for (size_t r = WARP_ID(); r < rows; r += WARP_STRIDE()) {
        const float *pr = p + r * cols, *tr = t + r * cols;
        float *gr = g + r * cols;
        int lane = threadIdx.x & 31;
        double tsum = 0;
        for (int k = lane; k < cols; k += 32) tsum += tr[k];
        tsum = warp_sumd(tsum);
        const float ts = (float)tsum, fi = (float)inv; /* per value in float */
        for (int k = lane; k < cols; k += 32) gr[k] = (pr[k] * ts - tr[k]) * fi;
    }
}
/* mode 1: argmax(y) = argmax(t); 2: every output on the same side of 0.5 */
__global__ void k_correct(int mode, size_t rows, int cols, const float *y, const float *t, double *out) {
    for (size_t r = WARP_ID(); r < rows; r += WARP_STRIDE()) {
        const float *yr = y + r * cols, *tr = t + r * cols;
        int lane = threadIdx.x & 31, ok;
        if (mode == 1) {
            float vy = -INFINITY, vt = -INFINITY;
            int iy = cols, it = cols;
            for (int k = lane; k < cols; k += 32) {
                if (yr[k] > vy) vy = yr[k], iy = k;
                if (tr[k] > vt) vt = tr[k], it = k;
            }
            warp_argmax(vy, iy);
            warp_argmax(vt, it);
            ok = iy == it;
        } else {
            int bad = 0;
            for (int k = lane; k < cols; k += 32) bad |= (yr[k] >= 0.5f) != (tr[k] >= 0.5f);
            ok = !__any_sync(0xffffffffu, bad);
        }
        if (lane == 0) out[r] = ok;
    }
}

/* the three above against class ids: row r's one-hot row is t[k] = (k == id), so these do the
 * same arithmetic in the same order as k_ce_rows, k_ce_grad and k_correct (mode 1) on it, bit for bit. A row
 * without a class (an id outside [0, cols): a padded position) counts for nothing: no loss, no gradient, not
 * a right answer, and not in the mean, which is over the rows that have one (n of them, counted here) */
__device__ __forceinline__ int row_class(const float *ids, size_t r, int cols) {
    int id = (int)ids[r];
    return id >= 0 && id < cols ? id : -1;
}
__global__ void k_count_ids(size_t rows, int cols, const float *ids, double *part) {
    double s = 0;
    GRID_STRIDE(r, rows) s += row_class(ids, r, cols) >= 0 ? 1.0 : 0.0;
    block_reduce_store(s, part);
}
/* *out = Σ part / *n (0 when n is 0: nothing counted) */
__global__ void k_mean_partials(const double *part, int nb, const double *n, double *out) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        double s = 0;
        for (int i = 0; i < nb; i++) s += part[i];
        *out = *n > 0 ? s * (1.0 / *n) : 0.0;
    }
}
__global__ void k_ce_rows_ids(size_t rows, int cols, const float *y, const float *ids, const float *z, double *out) {
    for (size_t r = WARP_ID(); r < rows; r += WARP_STRIDE()) {
        const int id = row_class(ids, r, cols);
        int lane = threadIdx.x & 31;
        double total = 0;
        if (z) {
            const float *zr = z + r * cols;
            float mx = -INFINITY;
            double sum = 0, lse;
            for (int k = lane; k < cols; k += 32) mx = fmaxf(mx, zr[k]);
            mx = warp_max(mx);
            for (int k = lane; k < cols; k += 32) sum += expf(zr[k] - mx);
            sum = warp_sumd(sum);
            lse = mx + log(sum);
            if (id >= 0 && (id & 31) == lane) total -= 1.0f * ((double)zr[id] - lse);
        } else if (id >= 0 && (id & 31) == lane) {
            total -= 1.0f * log(fmax((double)y[r * cols + id], 1e-300));
        }
        total = warp_sumd(total);
        if (lane == 0) out[r] = total;
    }
}
__global__ void k_ce_grad_ids(size_t rows, int cols, const double *n, const float *p, const float *ids, float *g) {
    const float fi = *n > 0 ? (float)(1.0 / *n) : 0.0f; /* the mean over the n rows with a class */
    for (size_t r = WARP_ID(); r < rows; r += WARP_STRIDE()) {
        const float *pr = p + r * cols;
        float *gr = g + r * cols;
        const int id = row_class(ids, r, cols);
        int lane = threadIdx.x & 31;
        const float ts = id >= 0 ? 1.0f : 0.0f;
        for (int k = lane; k < cols; k += 32) gr[k] = (pr[k] * ts - (k == id ? 1.0f : 0.0f)) * fi;
    }
}
__global__ void k_correct_ids(size_t rows, int cols, const float *y, const float *ids, double *out) {
    for (size_t r = WARP_ID(); r < rows; r += WARP_STRIDE()) {
        const float *yr = y + r * cols;
        const int id = row_class(ids, r, cols);
        int lane = threadIdx.x & 31;
        float vy = -INFINITY;
        int iy = cols;
        for (int k = lane; k < cols; k += 32)
            if (yr[k] > vy) vy = yr[k], iy = k;
        warp_argmax(vy, iy);
        if (lane == 0) out[r] = id >= 0 && iy == id;
    }
}

/* ---------------------------------------------------------- convolution */

/* a convolution's shape in ints, as the kernels take it (cu_im2col and cu_col2im check that every field fits): the
 * indexes within a sample stay 32-bit arithmetic */
struct conv32 {
    int B, C, H, W, F, kh, kw, stride, pad, OH, OW;
};

template <typename I> __global__ void k_im2col(conv32 s, const float *x, float *col) {
    const I P = (I)s.OH * s.OW, N = (I)s.B * P, K = (I)s.C * s.kh * s.kw;
    GRID_STRIDE_T(I, i, K * N) {
        I k = i / N, n = i % N, b = n / P, p = n % P;
        int kx = (int)(k % (I)s.kw), ky = (int)((k / (I)s.kw) % (I)s.kh), ch = (int)(k / ((I)s.kw * s.kh));
        int oy = (int)(p / s.OW), ox = (int)(p % s.OW);
        int iy = oy * s.stride + ky - s.pad, ix = ox * s.stride + kx - s.pad;
        col[i] = (iy < 0 || iy >= s.H || ix < 0 || ix >= s.W) ? 0.0f : x[((b * s.C + ch) * s.H + iy) * s.W + ix];
    }
}
/* gather: each input pixel sums the column entries that copied it */
template <typename I> __global__ void k_col2im(conv32 s, const float *col, float *dx) {
    const I P = (I)s.OH * s.OW, N = (I)s.B * P, n = (I)s.B * s.C * s.H * s.W;
    GRID_STRIDE_T(I, i, n) {
        int ix = (int)(i % (I)s.W), iy = (int)((i / (I)s.W) % (I)s.H), ch = (int)((i / ((I)s.W * s.H)) % (I)s.C);
        I b = i / ((I)s.W * s.H * s.C);
        float sum = 0.0f;
        for (int ky = 0; ky < s.kh; ky++) {
            int ty = iy + s.pad - ky, oy;
            if (ty < 0 || ty % s.stride) continue;
            oy = ty / s.stride;
            if (oy >= s.OH) continue;
            for (int kx = 0; kx < s.kw; kx++) {
                int tx = ix + s.pad - kx, ox;
                if (tx < 0 || tx % s.stride) continue;
                ox = tx / s.stride;
                if (ox >= s.OW) continue;
                sum += col[((I)(ch * s.kh + ky) * s.kw + kx) * N + b * P + (I)oy * s.OW + ox];
            }
        }
        dx[i] = sum;
    }
}
template <typename I>
__global__ void k_pool_fwd(size_t planes, int H, int W, int size, int stride, int OH, int OW, const float *x, float *y,
                           int64_t *am) {
    const I n = (I)planes * OH * OW;
    GRID_STRIDE_T(I, i, n) {
        int ox = (int)(i % (I)OW), oy = (int)((i / (I)OW) % (I)OH);
        const float *xp = x + (i / ((I)OW * OH)) * (I)H * W;
        int best = (oy * stride) * W + ox * stride;
        for (int ky = 0; ky < size; ky++)
            for (int kx = 0; kx < size; kx++) {
                int idx = (oy * stride + ky) * W + ox * stride + kx;
                if (xp[idx] > xp[best]) best = idx;
            }
        y[i] = xp[best];
        am[i] = best;
    }
}
/* gather: an input pixel adds the gradient of every window it won */
template <typename I>
__global__ void k_pool_bwd(size_t planes, int H, int W, int size, int stride, int OH, int OW, const float *dy,
                           const int64_t *am, float *dx) {
    const I n = (I)planes * H * W;
    GRID_STRIDE_T(I, i, n) {
        int ix = (int)(i % (I)W), iy = (int)((i / (I)W) % (I)H), idx = iy * W + ix;
        I pl = i / ((I)W * H);
        const float *gp = dy + pl * (I)OH * OW;
        const int64_t *ap = am + pl * (I)OH * OW;
        int oy0 = iy - size + 1 > 0 ? (iy - size + stride) / stride : 0, oy1 = iy / stride;
        int ox0 = ix - size + 1 > 0 ? (ix - size + stride) / stride : 0, ox1 = ix / stride;
        float sum = 0.0f;
        if (oy1 >= OH) oy1 = OH - 1;
        if (ox1 >= OW) ox1 = OW - 1;
        for (int oy = oy0; oy <= oy1; oy++)
            for (int ox = ox0; ox <= ox1; ox++)
                if (ap[oy * OW + ox] == idx) sum += gp[oy * OW + ox];
        dx[i] = sum;
    }
}

/* ----------------------------------------------------- dropout, lookups */

__device__ __forceinline__ uint64_t mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}
/* counter-based: element i of a mask drawn with key */
__global__ void k_dropout(size_t n, float rate, float keep, uint64_t key, float *mask) {
    GRID_STRIDE(i, n) {
        float u = (float)(mix64(key + (i + 1) * 0x9E3779B97F4A7C15ull) >> 40) * (1.0f / 16777216.0f);
        mask[i] = u < rate ? 0.0f : keep;
    }
}
__global__ void k_embed_fwd(size_t n, int V, int D, const float *ids, const float *W, float *y) {
    GRID_STRIDE(i, n * (size_t)D) {
        size_t r = i / D;
        int id = (int)ids[r];
        id = id < 0 ? 0 : id >= V ? V - 1 : id; /* checked on the host; never read out of bounds */
        y[i] = W[(size_t)id * D + i % D];
    }
}
/* deterministic: one thread per (token, column) adds its occurrences in order */
__global__ void k_embed_bwd(size_t n, int V, int D, const float *ids, const float *dy, float *dW) {
    GRID_STRIDE(i, (size_t)V * D) {
        int v = (int)(i / D), k = (int)(i % D), hit = 0;
        float s = 0.0f;
        for (size_t r = 0; r < n; r++)
            if ((int)ids[r] == v) s += dy[r * D + k], hit = 1;
        if (hit) dW[i] += s;
    }
}
__global__ void k_embed_bwd_atomic(size_t n, int V, int D, const float *ids, const float *dy, float *dW) {
    GRID_STRIDE(i, n * (size_t)D) {
        int id = (int)ids[i / D];
        if (id >= 0 && id < V) atomicAdd(&dW[(size_t)id * D + i % D], dy[i]);
    }
}
__global__ void k_posenc_fwd(int B, int T, int D, int64_t off0, const int64_t *off, const float *x, const float *P,
                             float *y) {
    GRID_STRIDE(i, (size_t)B * T * D) {
        size_t k = i % D, bt = i / D, b = bt / T, t = bt % T;
        int64_t o = off ? off[b] : off0;
        y[i] = x[i] + P[((size_t)o + t) * D + k];
    }
}
__global__ void k_posenc_bwd_same(int B, int T, int D, int64_t off0, const float *dy, float *dP) {
    GRID_STRIDE(i, (size_t)T * D) { /* every row at the same offset: sum over rows in order */
        size_t k = i % D, t = i / D;
        float s = 0.0f;
        for (int b = 0; b < B; b++) s += dy[((size_t)b * T + t) * D + k];
        dP[((size_t)off0 + t) * D + k] += s;
    }
}
__global__ void k_posenc_bwd_atomic(int B, int T, int D, const int64_t *off, const float *dy, float *dP) {
    GRID_STRIDE(i, (size_t)B * T * D) {
        size_t k = i % D, bt = i / D, b = bt / T, t = bt % T;
        atomicAdd(&dP[((size_t)off[b] + t) * D + k], dy[i]);
    }
}

/* ------------------------------------------------------------ LayerNorm */

__global__ void k_ln_fwd(size_t rows, int D, float eps, const float *x, const float *g, const float *b, float *y,
                         float *xh, float *mean, float *rstd) {
    for (size_t r = WARP_ID(); r < rows; r += WARP_STRIDE()) {
        const float *xr = x + r * D;
        int lane = threadIdx.x & 31;
        /* the row's sums in float64, each value's arithmetic in float (float64 per value
         * was most of a Transformer's LayerNorm time on a GPU with slow float64) */
        double mu = 0, var = 0, rs;
        float mf, rf;
        for (int k = lane; k < D; k += 32) mu += xr[k];
        mu = warp_sumd(mu) / D;
        mf = (float)mu;
        for (int k = lane; k < D; k += 32) {
            float dl = xr[k] - mf;
            var += dl * dl;
        }
        var = warp_sumd(var) / D;
        rs = 1.0 / sqrt(var + eps);
        rf = (float)rs;
        if (lane == 0) mean[r] = mf, rstd[r] = rf;
        for (int k = lane; k < D; k += 32) {
            float h = (xr[k] - mf) * rf;
            xh[r * D + k] = h;
            y[r * D + k] = g[k] * h + b[k];
        }
    }
}
__global__ void k_ln_bwd(size_t rows, int D, const float *dy, const float *xh, const float *rstd, const float *gain,
                         float *dx, float *dxhat) {
    for (size_t r = WARP_ID(); r < rows; r += WARP_STRIDE()) {
        const float *g = dy + r * D, *h = xh + r * D;
        int lane = threadIdx.x & 31;
        double m1 = 0, m2 = 0; /* sums in float64, values in float */
        float rs = rstd[r], f1, f2;
        for (int k = lane; k < D; k += 32) {
            float d = g[k] * gain[k];
            m1 += d;
            m2 += d * h[k];
            if (dxhat) dxhat[r * D + k] = d;
        }
        f1 = (float)(warp_sumd(m1) / D);
        f2 = (float)(warp_sumd(m2) / D);
        if (dx)
            for (int k = lane; k < D; k += 32) dx[r * D + k] = rs * (g[k] * gain[k] - f1 - h[k] * f2);
    }
}

/* ------------------------------------------------------------ decoder layers (backend ABI 6): RMSNorm, the
 * rotary turn, shared key/value heads, the gated feed-forward */

/* one warp per row: the sum of squares in float64, each value's arithmetic in float (as LayerNorm) */
__global__ void k_rms_fwd(size_t rows, int D, double eps, const float *x, const float *g, float *y, float *xn,
                          float *r) {
    for (size_t row = WARP_ID(); row < rows; row += WARP_STRIDE()) {
        const float *xr = x + row * D;
        int lane = threadIdx.x & 31;
        double ss = 0;
        float rf;
        for (int k = lane; k < D; k += 32) ss += (double)xr[k] * xr[k];
        rf = (float)(1.0 / sqrt(warp_sumd(ss) / D + eps));
        if (lane == 0) r[row] = rf;
        for (int k = lane; k < D; k += 32) {
            float h = xr[k] * rf;
            xn[row * D + k] = h;
            y[row * D + k] = g[k] * h;
        }
    }
}
/* dx = r·(g ⊙ dy − xn·m), m = (Σ g ⊙ dy ⊙ xn)/D; one warp per row */
__global__ void k_rms_bwd(size_t rows, int D, const float *dy, const float *xn, const float *r, const float *g,
                          float *dx) {
    for (size_t row = WARP_ID(); row < rows; row += WARP_STRIDE()) {
        const float *d = dy + row * D, *h = xn + row * D;
        int lane = threadIdx.x & 31;
        double m = 0;
        float rf = r[row], mf;
        for (int k = lane; k < D; k += 32) m += (double)(g[k] * d[k]) * h[k];
        mf = (float)(warp_sumd(m) / D);
        for (int k = lane; k < D; k += 32) dx[row * D + k] = rf * (g[k] * d[k] - h[k] * mf);
    }
}
/* one thread per pair (i, i + d/2) of a head; the host's float arithmetic (no fused multiply-add: --fmad=false) */
__global__ void k_rope(size_t pairs, int T, int n, int d, int p0, const float *cs, float *x, size_t ld, float sign) {
    const int h = d / 2;
    GRID_STRIDE(e, pairs) {
        size_t row = e / ((size_t)n * h);
        int head = (int)((e / h) % n), i = (int)(e % h), t = (int)(row % T);
        const float *c = cs + ((size_t)(p0 + t) * h + i) * 2;
        float *v = x + row * ld + (size_t)head * d;
        float co = c[0], si = sign * c[1], x1 = v[i], x2 = v[i + h];
        v[i] = x1 * co - x2 * si;
        v[i + h] = x2 * co + x1 * si;
    }
}
__device__ __forceinline__ float glu_act(int gelu, float z) {
    if (gelu) return 0.5f * z * (1.0f + tanhf(0.7978845608028654f * (z + 0.044715f * z * z * z)));
    return z / (1.0f + expf(-z));
}
__device__ __forceinline__ float glu_dact(int gelu, float z) {
    if (gelu) {
        const float c = 0.7978845608028654f, t = tanhf(c * (z + 0.044715f * z * z * z));
        return 0.5f * (1.0f + t) + 0.5f * z * (1.0f - t * t) * c * (1.0f + 3.0f * 0.044715f * z * z);
    } else {
        const float s = 1.0f / (1.0f + expf(-z));
        return s * (1.0f + z * (1.0f - s));
    }
}
__global__ void k_glu_fwd(size_t n, int gelu, const float *g, const float *u, float *a) {
    GRID_STRIDE(i, n) a[i] = glu_act(gelu, g[i]) * u[i];
}
__global__ void k_glu_bwd(size_t n, int gelu, const float *g, const float *u, const float *da, float *dg, float *du) {
    GRID_STRIDE(i, n) {
        const float z = g[i], d = da[i];
        du[i] = d * glu_act(gelu, z);
        dg[i] = d * u[i] * glu_dact(gelu, z);
    }
}
/* ------------------------------------------------------------ attention
 * One call's dimensions are an nmz_attn_dims (neuromz_backend.h): query head h reads key | value head h / G where
 * they are, in the projection's rows or in a cache. Query row (b, t) of head h at q_at, key j of key | value head kh
 * at kv_at (its value vo further), the context at c_at, the weights of (b, h, t) at p_at. */
__device__ __forceinline__ size_t q_at(const nmz_attn_dims &a, int b, int t, int h) {
    return ((size_t)b * a.T + t) * a.qs + (size_t)h * a.d;
}
__device__ __forceinline__ size_t kv_at(const nmz_attn_dims &a, int b, int j, int kh) {
    return ((size_t)b * a.Tk + j) * a.kvs + (size_t)kh * a.d;
}
__device__ __forceinline__ size_t c_at(const nmz_attn_dims &a, int b, int t, int h) {
    return ((size_t)b * a.T + t) * a.cs + (size_t)h * a.d;
}
__device__ __forceinline__ size_t p_at(const nmz_attn_dims &a, int b, int h, int t) {
    return (((size_t)b * a.H + h) * a.T + t) * a.Tk;
}
/* the last key new position t sees (nmz_attn_last): the first Tf positions see one another */
__device__ __forceinline__ int attn_last(int Tp, int Tf, int t) { return max(Tp + t, Tf - 1); }

/* one warp per query row (b, h, t): scores, softmax over keys 0 … attn_last, context */
__global__ void k_attn_fwd(nmz_attn_dims a, float scale, const float *Q, const float *KV, float *P, float *S,
                           float *C) {
    const int T = a.T, H = a.H, d = a.d;
    for (size_t w = WARP_ID(); w < (size_t)a.B * H * T; w += WARP_STRIDE()) {
        int t = (int)(w % T), h = (int)((w / T) % H), b = (int)(w / ((size_t)T * H)), last = attn_last(a.Tp, a.Tf, t);
        int lane = threadIdx.x & 31;
        const float *q = Q + q_at(a, b, t, h), *keys = KV + kv_at(a, b, 0, h / (int)a.G), *vals = keys + a.vo;
        float *p = P + p_at(a, b, h, t);
        float mx = -INFINITY, sum = 0.0f;
        for (int j = lane; j <= last; j += 32) {
            const float *k = keys + (size_t)j * a.kvs;
            float s = 0.0f;
            for (int c = 0; c < d; c++) s += q[c] * k[c];
            s *= scale;
            p[j] = s;
            if (S) S[p_at(a, b, h, t) + j] = s;
            mx = fmaxf(mx, s);
        }
        mx = warp_max(mx);
        for (int j = lane; j <= last; j += 32) {
            float e = expf(p[j] - mx);
            p[j] = e;
            sum += e;
        }
        sum = warp_sum(sum);
        for (int j = lane; j <= last; j += 32) p[j] = p[j] / sum;
        for (int j = last + 1 + lane; j < (int)a.Tk; j += 32) p[j] = 0.0f; /* masked */
        __syncwarp();
        for (int c = lane; c < d; c += 32) {
            const float *v = vals + c;
            float acc = 0.0f;
            for (int j = 0; j <= last; j++) acc += p[j] * v[(size_t)j * a.kvs];
            C[c_at(a, b, t, h) + c] = acc;
        }
    }
}
/* a block's max and sum, the same for every thread, in a fixed order (red: TPB / 32 + 1 floats of shared memory) */
__device__ float block_maxf(float v, float *red) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = (int)(blockDim.x >> 5);
    v = warp_max(v);
    if (lane == 0) red[w] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = red[0];
        for (int k = 1; k < nw; k++) m = fmaxf(m, red[k]);
        red[nw] = m;
    }
    __syncthreads();
    v = red[nw];
    __syncthreads();
    return v;
}
__device__ float block_sumf(float v, float *red) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = (int)(blockDim.x >> 5);
    v = warp_sum(v);
    if (lane == 0) red[w] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.0f;
        for (int k = 0; k < nw; k++) t += red[k];
        red[nw] = t;
    }
    __syncthreads();
    v = red[nw];
    __syncthreads();
    return v;
}

/* The attention of few query rows over many keys (generation: one new position against the KV cache), where a warp
 * per row would walk the keys one at a time. A block takes a chunk of blockDim keys of one new position (b, t) for
 * n <= ATTN_GROUP query heads h0 … h0+n−1 that share key | value head kh, so it reads each key and value once for
 * them: the scores (a key per thread), each head's largest score m and sum of exponentials s over the chunk, and the
 * chunk's values weighed by those exponentials, o (groups of d threads split the keys, d <= blockDim.x). The last of
 * a position's blocks to finish (count, one per position and heads, 0 between calls) combines the chunks in their
 * order: M = max m, S = Σ s·e^(m − M), the context Σ o·e^(m − M) / S, and the scores become the weights e^(s − M) / S.
 * Shared memory: the queries (ng·d floats, ng = min(G, ATTN_GROUP)), the chunk's exponentials (ng·blockDim), the
 * groups' partial contexts (groups·ng·d). part: ng·(d + 2) floats per block (m, s, o). */
#define ATTN_GROUP 8
__global__ void k_attn_fwd_rows(nmz_attn_dims a, float scale, int chunks, const float *Q, const float *KV, float *P,
                                float *S, float *C, float *part, unsigned *count) {
    extern __shared__ float sh[];
    __shared__ float red[TPB / 32 + 1], stat[2 * ATTN_GROUP];
    __shared__ int last_block;
    const int d = a.d, T = a.T, G = a.G, nkv = (int)a.H / G, splits = (G + ATTN_GROUP - 1) / ATTN_GROUP;
    const int ng = G < ATTN_GROUP ? G : ATTN_GROUP, CH = (int)blockDim.x, tid = (int)threadIdx.x;
    const int groups = CH / d, grp = tid / d, c = tid % d;
    const size_t w = blockIdx.x, ps = (size_t)T * a.Tk, pn = (size_t)ng * (d + 2);
    const int ch = (int)(w % chunks), t = (int)((w / chunks) % T), sp = (int)((w / ((size_t)chunks * T)) % splits),
              kh = (int)((w / ((size_t)chunks * T * splits)) % nkv), b = (int)(w / ((size_t)chunks * T * splits * nkv));
    const int last = attn_last(a.Tp, a.Tf, t), h0 = kh * G + sp * ATTN_GROUP, n = min(ATTN_GROUP, (kh + 1) * G - h0);
    const int j0 = ch * CH, j1 = min(j0 + CH, last + 1), j = j0 + tid; /* the chunk's visible keys j0 … j1 − 1 */
    const float *keys = KV + kv_at(a, b, 0, kh), *vals = keys + a.vo;
    float *qs = sh, *ex = sh + ng * d, *pc = ex + ng * CH, *p0 = P + p_at(a, b, h0, t), *mine = part + w * pn;
    float sc[ATTN_GROUP];
    for (int i = tid; i < n * d; i += CH) qs[i] = Q[q_at(a, b, t, h0) + i];
    __syncthreads();
#pragma unroll
    for (int i = 0; i < ATTN_GROUP; i++) sc[i] = -INFINITY;
    if (j < j1) { /* key j's scores */
        const float *k = keys + (size_t)j * a.kvs;
        float acc[ATTN_GROUP] = {};
        for (int e = 0; e < d; e++) {
            const float ke = k[e];
#pragma unroll
            for (int i = 0; i < ATTN_GROUP; i++)
                if (i < n) acc[i] += qs[i * d + e] * ke;
        }
#pragma unroll
        for (int i = 0; i < ATTN_GROUP; i++)
            if (i < n) {
                sc[i] = acc[i] * scale;
                p0[i * ps + j] = sc[i];
                if (S) S[p_at(a, b, h0 + i, t) + j] = sc[i];
            }
    }
#pragma unroll
    for (int i = 0; i < ATTN_GROUP; i++) /* each head's m and s over the chunk */
        if (i < n) {
            const float m = block_maxf(sc[i], red), e = j < j1 ? expf(sc[i] - m) : 0.0f, s = block_sumf(e, red);
            ex[i * CH + tid] = e;
            if (tid == 0) mine[i] = m, mine[ng + i] = s;
        }
    __syncthreads();
    if (grp < groups) { /* the weighed values, the keys split among the groups */
        float acc[ATTN_GROUP] = {};
        for (int jj = j0 + grp; jj < j1; jj += groups) {
            const float v = vals[(size_t)jj * a.kvs + c];
#pragma unroll
            for (int i = 0; i < ATTN_GROUP; i++)
                if (i < n) acc[i] += ex[i * CH + (jj - j0)] * v;
        }
#pragma unroll
        for (int i = 0; i < ATTN_GROUP; i++)
            if (i < n) pc[(i * groups + grp) * d + c] = acc[i];
    }
    __syncthreads();
    for (int i = tid; i < n * d; i += CH) {
        float acc = 0.0f;
        for (int k = 0; k < groups; k++) acc += pc[((i / d) * groups + k) * d + i % d];
        mine[2 * ng + i] = acc;
    }
    __threadfence(); /* this block's results reach every block before its count does */
    __syncthreads();
    if (tid == 0) {
        unsigned *cnt = count + w / chunks;
        last_block = atomicAdd(cnt, 1u) == (unsigned)chunks - 1;
        if (last_block) *cnt = 0; /* every block of the position has counted: ready for the next call */
    }
    __syncthreads();
    if (!last_block) return;
    {
        const float *all = part + (w - ch) * pn; /* the position's chunks, in order, read past the L1 */
        if (tid < n) {
            float M = -INFINITY, s = 0.0f;
            for (int k = 0; k < chunks; k++) M = fmaxf(M, __ldcg(all + k * pn + tid));
            for (int k = 0; k < chunks; k++) s += __ldcg(all + k * pn + ng + tid) * expf(__ldcg(all + k * pn + tid) - M);
            stat[tid] = M;
            stat[ATTN_GROUP + tid] = s;
        }
        __syncthreads();
        for (int i = tid; i < n * d; i += CH) {
            const int hi = i / d;
            float acc = 0.0f;
            for (int k = 0; k < chunks; k++)
                acc += __ldcg(all + k * pn + 2 * ng + i) * expf(__ldcg(all + k * pn + hi) - stat[hi]);
            C[c_at(a, b, t, h0 + hi) + i % d] = acc / stat[ATTN_GROUP + hi];
        }
        for (int i = 0; i < n; i++) { /* the weights; the keys not seen masked */
            float *p = p0 + i * ps;
            const float M = stat[i], s = stat[ATTN_GROUP + i];
            for (int jj = tid; jj < (int)a.Tk; jj += CH) p[jj] = jj <= last ? expf(__ldcg(p + jj) - M) / s : 0.0f;
        }
    }
}

/* per query row: ∂L/∂scores (into dP) and ∂L/∂q (added into dq) */
__global__ void k_attn_bwd_q(nmz_attn_dims a, float scale, const float *KV, const float *P, const float *DC, float *dP,
                             float *DQ) {
    const int T = a.T, H = a.H, d = a.d;
    for (size_t w = WARP_ID(); w < (size_t)a.B * H * T; w += WARP_STRIDE()) {
        int t = (int)(w % T), h = (int)((w / T) % H), b = (int)(w / ((size_t)T * H)), last = attn_last(a.Tp, a.Tf, t);
        int lane = threadIdx.x & 31;
        const float *dc = DC + c_at(a, b, t, h), *p = P + p_at(a, b, h, t);
        const float *keys = KV + kv_at(a, b, 0, h / (int)a.G), *vals = keys + a.vo;
        float *dp = dP + p_at(a, b, h, t);
        float dot = 0.0f;
        for (int j = lane; j <= last; j += 32) {
            const float *v = vals + (size_t)j * a.kvs;
            float gj = 0.0f;
            for (int c = 0; c < d; c++) gj += dc[c] * v[c];
            dp[j] = gj;
            dot += p[j] * gj;
        }
        dot = warp_sum(dot);
        for (int j = lane; j <= last; j += 32) dp[j] = p[j] * (dp[j] - dot);
        for (int j = last + 1 + lane; j < (int)a.Tk; j += 32) dp[j] = 0.0f;
        __syncwarp();
        for (int c = lane; c < d; c += 32) {
            const float *k = keys + c;
            float acc = 0.0f;
            for (int j = 0; j <= last; j++) acc += dp[j] * k[(size_t)j * a.kvs];
            DQ[q_at(a, b, t, h) + c] += acc * scale;
        }
    }
}
/* per key row (b, kh, j): ∂L/∂k_j and ∂L/∂v_j from every query that saw it (all of them for a key of the first Tf, else
 * those from j − Tp on), the G heads one after another */
__global__ void k_attn_bwd_kv(nmz_attn_dims a, float scale, const float *Q, const float *P, const float *DC,
                              const float *dP, float *DKV) {
    const int Tk = a.Tk, nkv = (int)a.H / (int)a.G;
    for (size_t w = WARP_ID(); w < (size_t)a.B * nkv * Tk; w += WARP_STRIDE()) {
        int j = (int)(w % Tk), kh = (int)((w / Tk) % nkv), b = (int)(w / ((size_t)Tk * nkv));
        int lane = threadIdx.x & 31, t0 = j < (int)a.Tf || j < (int)a.Tp ? 0 : j - (int)a.Tp;
        float *dk = DKV + kv_at(a, b, j, kh), *dv = dk + a.vo;
        for (int c = lane; c < (int)a.d; c += 32) {
            float sk = 0.0f, sv = 0.0f;
            for (int h = kh * (int)a.G; h < (kh + 1) * (int)a.G; h++)
                for (int t = t0; t < (int)a.T; t++) {
                    size_t pi = p_at(a, b, h, t) + j;
                    sv += P[pi] * DC[c_at(a, b, t, h) + c];
                    sk += dP[pi] * Q[q_at(a, b, t, h) + c];
                }
            dk[c] += sk * scale;
            dv[c] += sv;
        }
    }
}

/* the attention softmax over the visible keys of each score row (b, h, t):
 * from S (raw scores, masked entries set to 0 for the trace) into P */
__global__ void k_attn_softmax(size_t rows, int T, int Tk, int Tp, int Tf, float *S, float *P) {
    for (size_t r = WARP_ID(); r < rows; r += WARP_STRIDE()) {
        int lane = threadIdx.x & 31, last = attn_last(Tp, Tf, (int)(r % T));
        float *sr = S + r * Tk, *pr = P + r * Tk, mx = -INFINITY;
        double sum = 0;
        for (int j = lane; j <= last; j += 32) mx = fmaxf(mx, sr[j]);
        mx = warp_max(mx);
        for (int j = lane; j <= last; j += 32) sum += expf(sr[j] - mx);
        sum = warp_sumd(sum);
        const float inv = (float)(1.0 / sum); /* one reciprocal per row */
        for (int j = lane; j < Tk; j += 32) {
            if (j <= last) {
                pr[j] = expf(sr[j] - mx) * inv;
            } else {
                pr[j] = 0.0f; /* masked */
                if (S != P) sr[j] = 0.0f;
            }
        }
    }
}
/* dP (∂L/∂weights in) → ∂L/∂scores (out): p ⊙ (dp − Σ p·dp), 0 where masked */
__global__ void k_attn_softmax_bwd(size_t rows, int T, int Tk, int Tp, int Tf, const float *P, float *dP) {
    for (size_t r = WARP_ID(); r < rows; r += WARP_STRIDE()) {
        int lane = threadIdx.x & 31, last = attn_last(Tp, Tf, (int)(r % T));
        const float *pr = P + r * Tk;
        float *dr = dP + r * Tk;
        double dot = 0; /* the sum in float64, each value in float */
        for (int j = lane; j <= last; j += 32) dot += pr[j] * dr[j];
        const float df = (float)warp_sumd(dot);
        for (int j = lane; j < Tk; j += 32) dr[j] = j <= last ? pr[j] * (dr[j] - df) : 0.0f;
    }
}

/* ------------------------------------------------------ recurrent cells */

#define AT(r, b, j) ((r).p[(size_t)(b) * (r).ld + (j)])
#define REC(field, b, j) \
    if (rec.field) rec.field[((size_t)(b) * rec.T + t) * H + (j)]

__global__ void k_rnn_fwd(int B, int H, nmz_rows z, nmz_rows h) {
    GRID_STRIDE(i, (size_t)B * H) {
        int b = (int)(i / H), j = (int)(i % H);
        AT(h, b, j) = tanhf(AT(z, b, j));
    }
}
__global__ void k_rnn_bwd(int B, int H, nmz_rows h, nmz_rows dy, nmz_rows dn, nmz_rows dz, nmz_seq_record rec, int t) {
    GRID_STRIDE(i, (size_t)B * H) {
        int b = (int)(i / H), j = (int)(i % H);
        float hv = AT(h, b, j), n = AT(dn, b, j), d = AT(dy, b, j) + n;
        AT(dz, b, j) = d * (1.0f - hv * hv);
        REC(dh_next, b, j) = n;
        REC(dh, b, j) = d;
    }
}
__device__ __forceinline__ float sig(float a) { return 1.0f / (1.0f + expf(-a)); }
__global__ void k_lstm_fwd(int B, int H, nmz_rows a, nmz_rows cp, nmz_rows c, nmz_rows h) {
    GRID_STRIDE(i, (size_t)B * H) {
        int b = (int)(i / H), j = (int)(i % H);
        float ig = sig(AT(a, b, j)), fg = sig(AT(a, b, H + j)), gg = tanhf(AT(a, b, 2 * H + j)),
              og = sig(AT(a, b, 3 * H + j));
        float cv = fg * AT(cp, b, j) + ig * gg;
        AT(a, b, j) = ig;
        AT(a, b, H + j) = fg;
        AT(a, b, 2 * H + j) = gg;
        AT(a, b, 3 * H + j) = og;
        AT(c, b, j) = cv;
        AT(h, b, j) = og * tanhf(cv);
    }
}
__global__ void k_lstm_bwd(int B, int H, nmz_rows gt, nmz_rows c, nmz_rows cp, nmz_rows dy, nmz_rows dhn, nmz_rows dcn,
                           nmz_rows da, nmz_seq_record rec, int t) {
    GRID_STRIDE(i, (size_t)B * H) {
        int b = (int)(i / H), j = (int)(i % H);
        float ig = AT(gt, b, j), fg = AT(gt, b, H + j), gg = AT(gt, b, 2 * H + j), og = AT(gt, b, 3 * H + j);
        float tc = tanhf(AT(c, b, j)), hn = AT(dhn, b, j), cn = AT(dcn, b, j);
        float dh = AT(dy, b, j) + hn, dc = cn + dh * og * (1.0f - tc * tc);
        AT(da, b, j) = dc * gg * ig * (1.0f - ig);
        AT(da, b, H + j) = dc * AT(cp, b, j) * fg * (1.0f - fg);
        AT(da, b, 2 * H + j) = dc * ig * (1.0f - gg * gg);
        AT(da, b, 3 * H + j) = dh * tc * og * (1.0f - og);
        REC(dh_next, b, j) = hn;
        REC(dh, b, j) = dh;
        REC(dc_next, b, j) = cn;
        REC(dc, b, j) = dc;
        REC(dc_prev, b, j) = dc * fg;
        AT(dcn, b, j) = dc * fg;
    }
}
__global__ void k_gru_fwd1(int B, int H, nmz_rows a, nmz_rows hp, nmz_rows rh) {
    GRID_STRIDE(i, (size_t)B * H) {
        int b = (int)(i / H), j = (int)(i % H);
        float z = sig(AT(a, b, j)), r = sig(AT(a, b, H + j));
        AT(a, b, j) = z;
        AT(a, b, H + j) = r;
        AT(rh, b, j) = r * AT(hp, b, j);
    }
}
__global__ void k_gru_fwd2(int B, int H, nmz_rows a, nmz_rows hp, nmz_rows h) {
    GRID_STRIDE(i, (size_t)B * H) {
        int b = (int)(i / H), j = (int)(i % H);
        float z = AT(a, b, j), n = tanhf(AT(a, b, 2 * H + j));
        AT(a, b, 2 * H + j) = n;
        AT(h, b, j) = z * AT(hp, b, j) + (1.0f - z) * n;
    }
}
__global__ void k_gru_bwd1(int B, int H, nmz_rows gt, nmz_rows hp, nmz_rows dy, nmz_rows dhn, nmz_rows da,
                           nmz_rows direct, nmz_rows rh, nmz_seq_record rec, int t) {
    GRID_STRIDE(i, (size_t)B * H) {
        int b = (int)(i / H), j = (int)(i % H);
        float z = AT(gt, b, j), r = AT(gt, b, H + j), n = AT(gt, b, 2 * H + j), h = AT(hp, b, j), hn = AT(dhn, b, j);
        float dh = AT(dy, b, j) + hn;
        AT(da, b, j) = dh * (h - n) * z * (1.0f - z);
        AT(da, b, 2 * H + j) = dh * (1.0f - z) * (1.0f - n * n);
        AT(direct, b, j) = dh * z;
        AT(rh, b, j) = r * h;
        REC(dh_next, b, j) = hn;
        REC(dh, b, j) = dh;
        REC(direct, b, j) = dh * z;
    }
}
__global__ void k_gru_bwd2(int B, int H, nmz_rows gt, nmz_rows hp, nmz_rows drh, nmz_rows direct, nmz_rows da,
                           nmz_rows dhn) {
    GRID_STRIDE(i, (size_t)B * H) {
        int b = (int)(i / H), j = (int)(i % H);
        float r = AT(gt, b, H + j), d = AT(drh, b, j);
        AT(da, b, H + j) = d * AT(hp, b, j) * r * (1.0f - r);
        AT(dhn, b, j) = AT(direct, b, j) + d * r;
    }
}


/* ------------------------------------------- fused recurrent sequences
 * A recurrence is sequential in t but independent across rows: one thread
 * block per row runs every step of it, keeping h (and c) in shared memory
 * and reading W_h from the cache, so a sequence costs one launch instead
 * of two per step. The input product of all steps and the weight
 * gradients of all steps stay single cuBLAS GEMMs around these kernels. */

#define SEQ_REC(field, j) \
    if (rec.field) rec.field[row * H + (j)]

__global__ void k_rnn_seq_fwd(int T, int H, const float *h0, const float *Whh, float *z, float *y) {
    extern __shared__ float sh[]; /* h [H] */
    const int b = blockIdx.x, j = threadIdx.x;
    if (j < H) sh[j] = h0[(size_t)b * H + j];
    __syncthreads();
    for (int t = 0; t < T; t++) {
        size_t row = (size_t)b * T + t;
        float acc = 0.0f;
        if (j < H) {
            acc = z[row * H + j];
            for (int i = 0; i < H; i++) acc += sh[i] * Whh[(size_t)i * H + j];
        }
        __syncthreads();
        if (j < H) {
            float hv = tanhf(acc);
            z[row * H + j] = acc;
            y[row * H + j] = hv;
            sh[j] = hv;
        }
        __syncthreads();
    }
}

/* WhT = W_hᵀ ([G, H]): ∂L/∂h_{t−1} reads it by rows, coalesced */
__global__ void k_rnn_seq_bwd(int T, int H, const float *y, const float *dy, const float *WhT, float *dz,
                              float *dh_next, nmz_seq_record rec) {
    extern __shared__ float sh[]; /* dz_t [H] */
    const int b = blockIdx.x, j = threadIdx.x;
    float dn = 0.0f;
    for (int t = T - 1; t >= 0; t--) {
        size_t row = (size_t)b * T + t;
        if (j < H) {
            float hv = y[row * H + j], dh = dy[row * H + j] + dn, d = dh * (1.0f - hv * hv);
            dz[row * H + j] = d;
            sh[j] = d;
            SEQ_REC(dh_next, j) = dn;
            SEQ_REC(dh, j) = dh;
            SEQ_REC(da, j) = d;
        }
        __syncthreads();
        if (j < H) {
            float acc = 0.0f;
            for (int k = 0; k < H; k++) acc += sh[k] * WhT[(size_t)k * H + j];
            dn = acc;
            SEQ_REC(dh_prev, j) = acc;
        }
        __syncthreads();
    }
    if (j < H) dh_next[(size_t)b * H + j] = dn;
}

__global__ void k_lstm_seq_fwd(int T, int H, const float *h0, const float *c0, const float *Wh, float *gates, float *c,
                               float *y) {
    extern __shared__ float sh[]; /* h [H], a [4H] */
    const int b = blockIdx.x, j = threadIdx.x, G = 4 * H;
    float *h = sh, *a = sh + H, cprev = 0.0f;
    if (j < H) h[j] = h0[(size_t)b * H + j], cprev = c0[(size_t)b * H + j];
    __syncthreads();
    for (int t = 0; t < T; t++) {
        size_t row = (size_t)b * T + t;
        float *gt = gates + row * G;
        if (j < G) {
            float acc = gt[j];
            for (int i = 0; i < H; i++) acc += h[i] * Wh[(size_t)i * G + j];
            a[j] = acc;
        }
        __syncthreads();
        if (j < H) {
            float ig = sig(a[j]), fg = sig(a[H + j]), gg = tanhf(a[2 * H + j]), og = sig(a[3 * H + j]);
            float cv = fg * cprev + ig * gg, hv = og * tanhf(cv);
            cprev = cv;
            gt[j] = ig, gt[H + j] = fg, gt[2 * H + j] = gg, gt[3 * H + j] = og;
            c[row * H + j] = cv;
            y[row * H + j] = hv;
            h[j] = hv;
        }
        __syncthreads();
    }
}

__global__ void k_lstm_seq_bwd(int T, int H, const float *gates, const float *c, const float *c0, const float *dy,
                               const float *WhT, float *dA, float *dh_next, float *dc_next, nmz_seq_record rec) {
    extern __shared__ float sh[]; /* da_t [4H] */
    const int b = blockIdx.x, j = threadIdx.x, G = 4 * H;
    float dhn = 0.0f, dcn = 0.0f;
    for (int t = T - 1; t >= 0; t--) {
        size_t row = (size_t)b * T + t;
        if (j < H) {
            const float *gt = gates + row * G;
            float ig = gt[j], fg = gt[H + j], gg = gt[2 * H + j], og = gt[3 * H + j], tc = tanhf(c[row * H + j]);
            float cp = t ? c[(row - 1) * H + j] : c0[(size_t)b * H + j];
            float dh = dy[row * H + j] + dhn, dc = dcn + dh * og * (1.0f - tc * tc);
            sh[j] = dc * gg * ig * (1.0f - ig);
            sh[H + j] = dc * cp * fg * (1.0f - fg);
            sh[2 * H + j] = dc * ig * (1.0f - gg * gg);
            sh[3 * H + j] = dh * tc * og * (1.0f - og);
            SEQ_REC(dh_next, j) = dhn;
            SEQ_REC(dh, j) = dh;
            SEQ_REC(dc_next, j) = dcn;
            SEQ_REC(dc, j) = dc;
            SEQ_REC(dc_prev, j) = dc * fg;
            dcn = dc * fg;
        }
        __syncthreads();
        if (j < G) {
            dA[row * G + j] = sh[j];
            if (rec.da) rec.da[row * G + j] = sh[j];
        }
        if (j < H) {
            float acc = 0.0f;
            for (int k = 0; k < G; k++) acc += sh[k] * WhT[(size_t)k * H + j];
            dhn = acc;
            SEQ_REC(dh_prev, j) = acc;
        }
        __syncthreads();
    }
    if (j < H) dh_next[(size_t)b * H + j] = dhn, dc_next[(size_t)b * H + j] = dcn;
}

__global__ void k_gru_seq_fwd(int T, int H, const float *h0, const float *Wh, float *gates, float *y) {
    extern __shared__ float sh[]; /* h [H], a [2H], rh [H] */
    const int b = blockIdx.x, j = threadIdx.x, G = 3 * H;
    float *h = sh, *a = sh + H, *rh = sh + 3 * H;
    if (j < H) h[j] = h0[(size_t)b * H + j];
    __syncthreads();
    for (int t = 0; t < T; t++) {
        size_t row = (size_t)b * T + t;
        float *gt = gates + row * G;
        if (j < 2 * H) { /* z and r see h_{t−1} */
            float acc = gt[j];
            for (int i = 0; i < H; i++) acc += h[i] * Wh[(size_t)i * G + j];
            a[j] = acc;
        }
        __syncthreads();
        if (j < H) {
            float z = sig(a[j]), r = sig(a[H + j]);
            gt[j] = z, gt[H + j] = r;
            rh[j] = r * h[j];
        }
        __syncthreads();
        if (j < H) { /* the candidate sees r ⊙ h_{t−1} */
            float acc = gt[2 * H + j], n, z = gt[j];
            for (int i = 0; i < H; i++) acc += rh[i] * Wh[(size_t)i * G + 2 * H + j];
            n = tanhf(acc);
            gt[2 * H + j] = n;
            y[row * H + j] = z * h[j] + (1.0f - z) * n;
            h[j] = y[row * H + j]; /* only this thread reads h[j] in this phase */
        }
        __syncthreads();
    }
}

__global__ void k_gru_seq_bwd(int T, int H, const float *y, const float *h0, const float *gates, const float *dy,
                              const float *WhT, float *dA, float *RH, float *dh_next, nmz_seq_record rec) {
    extern __shared__ float sh[]; /* da_t [3H] */
    const int b = blockIdx.x, j = threadIdx.x, G = 3 * H;
    float dhn = 0.0f, direct = 0.0f, part = 0.0f, hp = 0.0f, r = 0.0f;
    for (int t = T - 1; t >= 0; t--) {
        size_t row = (size_t)b * T + t;
        if (j < H) {
            const float *gt = gates + row * G;
            float z = gt[j], n = gt[2 * H + j], dh;
            r = gt[H + j];
            hp = t ? y[(row - 1) * H + j] : h0[(size_t)b * H + j];
            dh = dy[row * H + j] + dhn;
            sh[j] = dh * (hp - n) * z * (1.0f - z);
            sh[2 * H + j] = dh * (1.0f - z) * (1.0f - n * n);
            direct = dh * z;
            RH[row * H + j] = r * hp;
            SEQ_REC(dh_next, j) = dhn;
            SEQ_REC(dh, j) = dh;
            SEQ_REC(direct, j) = direct;
        }
        __syncthreads();
        if (j < H) { /* ∂L/∂(r⊙h_{t−1}) = ∂L/∂a_ĥ·W_hĥᵀ, then ∂L/∂a_r */
            float drh = 0.0f;
            for (int k = 0; k < H; k++) drh += sh[2 * H + k] * WhT[(size_t)(2 * H + k) * H + j];
            sh[H + j] = drh * hp * r * (1.0f - r);
            part = direct + drh * r;
        }
        __syncthreads();
        if (j < G) {
            dA[row * G + j] = sh[j];
            if (rec.da) rec.da[row * G + j] = sh[j];
        }
        if (j < H) { /* + [∂L/∂a_z ∂L/∂a_r]·[W_hz W_hr]ᵀ */
            float acc = part;
            for (int k = 0; k < 2 * H; k++) acc += sh[k] * WhT[(size_t)k * H + j];
            dhn = acc;
            SEQ_REC(dh_prev, j) = acc;
        }
        __syncthreads();
    }
    if (j < H) dh_next[(size_t)b * H + j] = dhn;
}

/* ------------------------------------------------------------ optimizers */

__global__ void k_sgd(size_t n, float lr, float mu, int fresh, const float *g, const float *vp, float *vo) {
    GRID_STRIDE(i, n) vo[i] = (fresh ? 0.0f : mu * vp[i]) - lr * g[i];
}
/* Adam in float: in double it was most of a small net's step on a GPU whose float64 runs
 * at 1/32 of float32 (a GTX 1660 Ti: 0.7 of 1.2 ms for an MLP of 0.98 M weights); m and v are stored as
 * float either way, so float math moves the results by float rounding only (the CPU's fast Adam is float
 * too). The coefficients are rounded to float once, on the host. */
__global__ void k_adam(size_t n, float lr, float b1, float b2, float eps, float bc1, float bc2, float b1c, float b2c,
                       float decay, float *w, const float *g, float *m, float *v) {
    GRID_STRIDE(i, n) {
        float gi = g[i];
        float mi = b1 * m[i] + b1c * gi, vi = b2 * v[i] + b2c * gi * gi;
        m[i] = mi;
        v[i] = vi;
        w[i] += -lr * ((mi / bc1) / (sqrtf(vi / bc2) + eps) + decay * w[i]);
    }
}
/* the same with the step's numbers read from the device (a graph's recording): sc = [lr, bc1,
 * bc2], the values k_adam takes by value, so a graph's step is the same step bit for bit */
__global__ void k_adam_dev(size_t n, const float *sc, float b1, float b2, float eps, float b1c, float b2c, float decay,
                           float *w, const float *g, float *m, float *v) {
    const float lr = sc[0], bc1 = sc[1], bc2 = sc[2];
    if (sc[3] != 0.0f) return; /* a step's loss was not finite (step_check): no update from it on */
    GRID_STRIDE(i, n) {
        float gi = g[i];
        float mi = b1 * m[i] + b1c * gi, vi = b2 * v[i] + b2c * gi * gi;
        m[i] = mi;
        v[i] = vi;
        w[i] += -lr * ((mi / bc1) / (sqrtf(vi / bc2) + eps) + decay * w[i]);
    }
}
__global__ void k_sgd_dev(size_t n, const float *sc, float mu, int fresh, const float *g, const float *vp, float *vo) {
    const float lr = sc[0];
    GRID_STRIDE(i, n) vo[i] = (fresh ? 0.0f : mu * vp[i]) - lr * g[i];
}
/* k_sgd, then k_add of the velocity to the weights, in one kernel: the same two roundings, so the same numbers. A
 * recorded step (sc: the learning rate and the stop, as k_adam_dev) has its velocity and its weights in one op, so
 * the stop leaves both as they were */
__global__ void k_sgd_update(size_t n, float lr, float mu, int fresh, const float *g, float *v, float *w) {
    GRID_STRIDE(i, n) {
        float vi = (fresh ? 0.0f : mu * v[i]) - lr * g[i];
        v[i] = vi;
        w[i] = w[i] + vi;
    }
}
__global__ void k_sgd_update_dev(size_t n, const float *sc, float mu, int fresh, const float *g, float *v, float *w) {
    const float lr = sc[0];
    if (sc[3] != 0.0f) return;
    GRID_STRIDE(i, n) {
        float vi = (fresh ? 0.0f : mu * v[i]) - lr * g[i];
        v[i] = vi;
        w[i] = w[i] + vi;
    }
}
/* keep: the scalar an op queued, to the end of the list (cap: its room) */
__global__ void k_keep(const double *x, double *list, int *count, int cap) {
    int k = *count;
    if (k < cap) list[k] = *x;
    *count = k + 1;
}
/* step_check: the scalar a recorded op queued, to the ring; one that is not finite sets the stop */
__global__ void k_step_check(const double *x, double *ring, int *count, float *stop) {
    int k = *count;
    double v = *x;
    ring[k % NMZ_STEP_RING] = v;
    if (!isfinite(v)) *stop = 1.0f;
    *count = k + 1;
    __threadfence_system(); /* the ring is the host's memory */
}
__global__ void k_adam_preview(size_t n, double lr, double b1, double b2, double eps, double bc1, double bc2,
                               double decay, int fresh, const float *w, const float *g, const float *m, const float *v,
                               float *mo, float *vo, float *mh, float *vh, float *dl) {
    GRID_STRIDE(i, n) {
        double gi = g[i], m0 = fresh ? 0.0 : m[i], v0 = fresh ? 0.0 : v[i];
        double mi = b1 * m0 + (1.0 - b1) * gi, vi = b2 * v0 + (1.0 - b2) * gi * gi, a = mi / bc1, c = vi / bc2;
        mo[i] = (float)mi;
        vo[i] = (float)vi;
        mh[i] = (float)a;
        vh[i] = (float)c;
        dl[i] = (float)(-lr * (a / (sqrt(c) + eps) + decay * w[i]));
    }
}
__global__ void k_scale(size_t n, double f, float *x) {
    GRID_STRIDE(i, n) x[i] = (float)(x[i] * f);
}

/* ------------------------------------------------------- training loop */

__global__ void k_norm(size_t n, size_t per, size_t div, int groups, const float *off, const float *sc, float *x,
                       int grad) {
    GRID_STRIDE(i, n) {
        int gi = (int)(((i % per) / div) % (size_t)groups);
        x[i] = grad ? x[i] * sc[gi] : (x[i] - off[gi]) * sc[gi];
    }
}
__global__ void k_gather(size_t rows, size_t width, const int64_t *idx, const float *src, float *dst) {
    GRID_STRIDE(i, rows * width) {
        size_t r = i / width;
        dst[i] = src[(size_t)idx[r] * width + i % width];
    }
}
/* a lazy dataset's windows: each value as nmz__wsrc_fill computes it on the host, in double and
 * with no fused multiply-add (the intrinsics round each step, whatever the flags), so the floats are the same */
__global__ void k_windows(nmz_window_src w, size_t rows, const int64_t *idx, int64_t first, float *out) {
    size_t per = (size_t)w.window * (size_t)w.inputs;
    GRID_STRIDE(e, rows * per) {
        size_t i = e / per, rem = e % per;
        int r = (int)(rem / (size_t)w.inputs), j = (int)(rem % (size_t)w.inputs);
        int64_t k = idx ? idx[i] : first + (int64_t)i;
        int m = w.mode[j];
        int64_t p = (int64_t)w.starts[k] + r, c = w.in[j];
        double x = c >= 0 ? (double)w.f[c + p] : w.d[-1 - c + p];
        if (w.scaled && m == 1) {
            x = __dmul_rn(__dsub_rn(x, w.off[k]), w.mul[k]);
            if (w.add != 0.0) x = __dadd_rn(x, w.add);
        } else if (m == 2) {
            x = __dmul_rn(x, w.mul[k]);
        }
        out[e] = __double2float_rn(x);
    }
}
__global__ void k_onehot(size_t n, int V, const float *ids, float *out) {
    GRID_STRIDE(i, n) {
        int id = (int)ids[i];
        if (id >= 0 && id < V) out[i * V + id] = 1.0f;
    }
}

/* ======================================================= the ops (host) */

/* The kernels take each dimension in an int (their element counts and offsets are 64-bit): an op with a dimension
 * past an int is refused, by name, before anything runs (DIMS); an op its layer composes instead when it is declined
 * is declined (DIMS_OR_DECLINE: NMZ_ERR_UNSUPPORTED, no message) */
static int past_int(const int64_t *d, size_t n, int64_t *v) {
    for (size_t i = 0; i < n; i++)
        if (d[i] > INT_MAX || d[i] < INT_MIN) {
            *v = d[i];
            return 1;
        }
    return 0;
}
static nmz_status too_large(const char *op, int64_t v) {
    return nmz_backend_error(NMZ_ERR_UNSUPPORTED,
                             "CUDA %s: a size of %lld is more than the GPU kernels take (%d at most)", op,
                             (long long)v, INT_MAX);
}
#define DIMS(op, ...)                                                                                                \
    do {                                                                                                             \
        const int64_t d_[] = {__VA_ARGS__};                                                                          \
        int64_t v_;                                                                                                  \
        if (past_int(d_, sizeof d_ / sizeof d_[0], &v_)) return too_large(op, v_);                                   \
    } while (0)
#define DIMS_OR_DECLINE(...)                                                                                         \
    do {                                                                                                             \
        const int64_t d_[] = {__VA_ARGS__};                                                                          \
        int64_t v_;                                                                                                  \
        if (past_int(d_, sizeof d_ / sizeof d_[0], &v_)) return NMZ_ERR_UNSUPPORTED;                                 \
    } while (0)

static const char *cublas_lib(void);

/* row-major C = α·op(A)·op(B) + β·C (strided batched over batch ≥ 1 products; 0: one), as the column-major
 * Cᵀ = op(B)ᵀ·op(A)ᵀ: the operands swapped. Sizes that fit an int take the 32-bit call (the numbers as before);
 * past an int, cuBLAS 12's 64-bit forms, or without them parts that fit: the batch, then C's rows, in parts */
static nmz_status sgemm(int ta, int tb, int64_t M, int64_t N, int64_t K, float alpha, const float *A, int64_t lda,
                        long long sa, const float *B, int64_t ldb, long long sb, float beta, float *C, int64_t ldc,
                        long long sc, int64_t batch) {
    const cublasOperation_t oa = ta ? CUBLAS_OP_T : CUBLAS_OP_N, ob = tb ? CUBLAS_OP_T : CUBLAS_OP_N;
    const int64_t part = (int64_t)1 << 30;
    cublasStatus_t st;
    nmz_status s;
    if (M <= INT_MAX && N <= INT_MAX && K <= INT_MAX && lda <= INT_MAX && ldb <= INT_MAX && ldc <= INT_MAX &&
        batch <= INT_MAX)
        st = batch ? g.sgemm_sb(TS->blas, ob, oa, (int)N, (int)M, (int)K, &alpha, B, (int)ldb, sb, A, (int)lda, sa,
                                &beta, C, (int)ldc, sc, (int)batch)
                   : g.sgemm(TS->blas, ob, oa, (int)N, (int)M, (int)K, &alpha, B, (int)ldb, A, (int)lda, &beta, C,
                             (int)ldc);
    else if (batch ? g.sgemm_sb64 != NULL : g.sgemm64 != NULL)
        st = batch ? g.sgemm_sb64(TS->blas, ob, oa, N, M, K, &alpha, B, ldb, sb, A, lda, sa, &beta, C, ldc, sc, batch)
                   : g.sgemm64(TS->blas, ob, oa, N, M, K, &alpha, B, ldb, A, lda, &beta, C, ldc);
    else if (N > INT_MAX || K > INT_MAX || lda > INT_MAX || ldb > INT_MAX || ldc > INT_MAX)
        return nmz_backend_error(NMZ_ERR_UNSUPPORTED, "cuBLAS SGEMM of %lldx%lldx%lld: a size past %d needs the 64-bit "
                                 "GEMM of cuBLAS 12 or later, which %s lacks", (long long)M, (long long)N, (long long)K,
                                 INT_MAX, cublas_lib());
    else if (batch > INT_MAX) { /* the batch in parts */
        for (int64_t b0 = 0; b0 < batch; b0 += part)
            if ((s = sgemm(ta, tb, M, N, K, alpha, A + b0 * sa, lda, sa, B + b0 * sb, ldb, sb, beta, C + b0 * sc, ldc,
                           sc, batch - b0 < part ? batch - b0 : part)) != NMZ_OK)
                return s;
        return NMZ_OK;
    } else { /* C's rows in parts (A's rows: not transposed, as lda fits an int and M does not) */
        for (int64_t i = 0; i < M; i += part)
            if ((s = sgemm(ta, tb, M - i < part ? M - i : part, N, K, alpha, A + i * lda, lda, sa, B, ldb, sb, beta,
                           C + i * ldc, ldc, sc, batch)) != NMZ_OK)
                return s;
        return NMZ_OK;
    }
    if (st != CUBLAS_STATUS_SUCCESS)
        return batch ? nmz_backend_error(NMZ_ERR_STATE, "cuBLAS strided batched SGEMM failed (status %d)", (int)st)
                     : nmz_backend_error(NMZ_ERR_STATE, "cuBLAS SGEMM failed (status %d) for %lldx%lldx%lld", (int)st,
                                         (long long)M, (long long)N, (long long)K);
    return NMZ_OK;
}

static nmz_status cu_fill(const nmz_backend *be, size_t n, float v, float *x) {
    (void)be;
    if (!n) return NMZ_OK;
    NEED(x);
    if (v == 0.0f && !signbit(v)) {
        if (cudaMemsetAsync(x, 0, n * sizeof(float), TS->stream) != cudaSuccess) return check("fill");
        return NMZ_OK;
    }
    k_fill<<<blocks_for(n), TPB, 0, TS->stream>>>(n, v, x);
    return check("fill");
}

static nmz_status cu_copy(const nmz_backend *be, size_t rows, size_t cols, const float *src, size_t lds, float *dst,
                          size_t ldd) {
    cudaError_t e;
    (void)be;
    if (!rows || !cols) return NMZ_OK;
    NEED(src && dst);
    if (rows == 1 || (lds == cols && ldd == cols))
        e = cudaMemcpyAsync(dst, src, rows * cols * sizeof(float), cudaMemcpyDeviceToDevice, TS->stream);
    else
        e = cudaMemcpy2DAsync(dst, ldd * sizeof(float), src, lds * sizeof(float), cols * sizeof(float), rows,
                              cudaMemcpyDeviceToDevice, TS->stream);
    return e == cudaSuccess ? NMZ_OK : cuda_fail(e, "copy");
}

static nmz_status cu_add(const nmz_backend *be, size_t n, const float *a, const float *b, float *o) {
    (void)be;
    if (!n) return NMZ_OK;
    NEED(a && b && o);
    k_add<<<blocks_for(n), TPB, 0, TS->stream>>>(n, a, b, o);
    return check("add");
}

static nmz_status cu_mul(const nmz_backend *be, size_t n, const float *a, const float *b, float *o) {
    (void)be;
    if (!n) return NMZ_OK;
    NEED(a && b && o);
    k_mul<<<blocks_for(n), TPB, 0, TS->stream>>>(n, a, b, o);
    return check("mul");
}

/* row-major C = op(A)·op(B) is column-major Cᵀ = op(B)ᵀ·op(A)ᵀ: swap the operands */
static nmz_status cu_gemm(const nmz_backend *be, unsigned flags, int64_t M, int64_t N, int64_t K, const float *A,
                          int64_t lda, const float *B, int64_t ldb, float *C, int64_t ldc) {
    const float beta = (flags & NMZ_MM_ACCUMULATE) ? 1.0f : 0.0f;
    int ta = (flags & NMZ_MM_TRANS_A) != 0, tb = (flags & NMZ_MM_TRANS_B) != 0;
    nmz_status s;
    (void)be;
    if (M <= 0 || N <= 0) return NMZ_OK;
    if (ta && tb) return nmz_backend_error(NMZ_ERR_UNSUPPORTED, "gemm: A and B cannot both be transposed");
    NEED(C);
    if (K <= 0) {
        if (flags & NMZ_MM_ACCUMULATE) return NMZ_OK;
        if (cudaMemset2DAsync(C, (size_t)ldc * sizeof(float), 0, (size_t)N * sizeof(float), (size_t)M, TS->stream) !=
            cudaSuccess)
            return check("gemm (K = 0)");
        return NMZ_OK;
    }
    NEED(A && B);
    if ((s = sgemm(ta, tb, M, N, K, 1.0f, A, lda, 0, B, ldb, 0, beta, C, ldc, 0, 0)) != NMZ_OK) return s;
    return check("gemm");
}

static nmz_status cu_add_bias(const nmz_backend *be, size_t rows, int64_t cols, float *y, const float *b) {
    (void)be;
    DIMS("add_bias", cols);
    if (!rows || cols <= 0) return NMZ_OK;
    NEED(y && b);
    k_add_bias<<<blocks_for(rows * cols), TPB, 0, TS->stream>>>(rows * cols, cols, y, b);
    return check("add_bias");
}

static nmz_status cu_add_bias3(const nmz_backend *be, int64_t A, int64_t B, int64_t C, float *y, const float *bias) {
    size_t n = (size_t)A * B * C;
    (void)be;
    DIMS("add_bias3", B, C);
    if (!n) return NMZ_OK;
    NEED(y && bias);
    if (FITS32(n))
        k_add_bias3<unsigned><<<blocks_for(n), TPB, 0, TS->stream>>>((unsigned)n, B, C, y, bias);
    else
        k_add_bias3<size_t><<<blocks_for(n), TPB, 0, TS->stream>>>(n, B, C, y, bias);
    return check("add_bias3");
}

/* out[j] += Σ_r a[r][j] (·b[r][j]), two deterministic passes */
static nmz_status colsum(size_t rows, int64_t cols, const float *a, const float *b, float *out) {
    int gy = (int)((rows + 255) / 256 < 256 ? (rows + 255) / 256 : 256);
    double *part;
    DIMS("column sums", cols);
    if (!rows || cols <= 0) return NMZ_OK;
    if (!(part = (double *)scratch((size_t)gy * cols * sizeof(double)))) return nmz__op_failed();
    k_colsum_part<<<dim3((unsigned)((cols + 31) / 32), (unsigned)gy), dim3(32, 8), 0, TS->stream>>>(rows, cols, a, b, part);
    k_colsum_finish<<<(unsigned)((cols + 127) / 128), 128, 0, TS->stream>>>(gy, cols, part, out);
    return check("column sums");
}

static nmz_status cu_colsum_add(const nmz_backend *be, size_t rows, int64_t cols, const float *a, float *out) {
    (void)be;
    if (!rows || cols <= 0) return NMZ_OK;
    NEED(a && out);
    return colsum(rows, cols, a, NULL, out);
}

static nmz_status cu_rowsum_add(const nmz_backend *be, int64_t rows, size_t cols, const float *a, float *out) {
    (void)be;
    if (rows <= 0) return NMZ_OK;
    NEED(a && out);
    k_rowsum<<<warps_blocks((size_t)rows), TPB, 0, TS->stream>>>((size_t)rows, cols, a, out);
    return check("row sums");
}

static nmz_status cu_transpose3(const nmz_backend *be, int64_t A, int64_t B, int64_t C, const float *in, float *out) {
    size_t n = (size_t)A * B * C;
    (void)be;
    DIMS("transpose", A, B, C);
    if (!n) return NMZ_OK;
    NEED(in && out);
    if (FITS32(n))
        k_transpose3<unsigned><<<blocks_for(n), TPB, 0, TS->stream>>>(A, B, C, in, out);
    else
        k_transpose3<size_t><<<blocks_for(n), TPB, 0, TS->stream>>>(A, B, C, in, out);
    return check("transpose");
}

static nmz_status cu_act_forward(const nmz_backend *be, nmz_act act, float alpha, size_t n, const float *z, float *a) {
    (void)be;
    if (!n) return NMZ_OK;
    NEED(z && a);
    k_act_fwd<<<blocks_for(n), TPB, 0, TS->stream>>>((int)act, alpha, n, z, a);
    return check("activation");
}

static nmz_status cu_act_backward(const nmz_backend *be, nmz_act act, float alpha, size_t n, const float *z,
                                  const float *dy, float *dz, float *fprime) {
    (void)be;
    if (!n) return NMZ_OK;
    NEED(z && dy && dz);
    k_act_bwd<<<blocks_for(n), TPB, 0, TS->stream>>>((int)act, alpha, n, z, dy, dz, fprime);
    return check("activation backward");
}

static nmz_status cu_softmax_forward(const nmz_backend *be, size_t rows, int64_t cols, const float *z, float *p) {
    (void)be;
    DIMS("softmax", cols);
    if (!rows) return NMZ_OK;
    NEED(z && p);
    k_softmax<<<warps_blocks(rows), TPB, 0, TS->stream>>>(rows, cols, z, p);
    return check("softmax");
}

static nmz_status cu_softmax_backward(const nmz_backend *be, size_t rows, int64_t cols, const float *p, const float *dy,
                                      float *dz) {
    (void)be;
    DIMS("softmax backward", cols);
    if (!rows) return NMZ_OK;
    NEED(p && dy && dz);
    k_softmax_bwd<<<warps_blocks(rows), TPB, 0, TS->stream>>>(rows, cols, p, dy, dz);
    return check("softmax backward");
}

/* Σ over a per-block kernel's partials into a scalar slot (· scale) */
#define REDUCE_INTO(dst, scale, n, launch)                                                                           \
    do {                                                                                                             \
        unsigned nb_ = blocks_for(n);                                                                                \
        double *part_ = (double *)scratch((size_t)nb_ * sizeof(double)), *slot_;                                     \
        if (!part_) return nmz__op_failed();                                                                         \
        launch;                                                                                                      \
        if (!(slot_ = scalar_slot(dst))) return nmz__op_failed();                                                    \
        k_sum_partials<<<1, 1, 0, TS->stream>>>(part_, (int)nb_, (scale), slot_, 0);                                   \
        return scalar_send();                                                                                        \
    } while (0)

static nmz_status cu_loss_value(const nmz_backend *be, nmz_loss kind, size_t rows, int64_t cols, const float *y,
                                const float *t, const float *z, double *out) {
    size_t n = rows * (size_t)cols;
    (void)be;
    DIMS("loss", cols);
    NEED(y && t && out);
    if (!rows) return nmz_backend_error(NMZ_ERR_ARG, "loss of an empty batch");
    if (kind == NMZ_LOSS_MSE) {
        REDUCE_INTO(out, 1.0 / (double)rows, n, (k_mse_sum<<<nb_, TPB, 0, TS->stream>>>(n, y, t, part_)));
    } else {
        /* per-row losses after the block partials in the scratch buffer */
        unsigned nb = blocks_for(rows);
        double *part = (double *)scratch((size_t)nb * sizeof(double) + rows * sizeof(double)), *row_loss, *slot;
        if (!part) return nmz__op_failed();
        row_loss = part + nb;
        k_ce_rows<<<warps_blocks(rows), TPB, 0, TS->stream>>>(rows, cols, y, t, z, row_loss);
        k_sum_rows<<<nb, TPB, 0, TS->stream>>>(rows, row_loss, part);
        if (!(slot = scalar_slot(out))) return nmz__op_failed();
        k_sum_partials<<<1, 1, 0, TS->stream>>>(part, (int)nb, 1.0 / (double)rows, slot, 0);
        return scalar_send();
    }
}

static nmz_status cu_loss_grad(const nmz_backend *be, nmz_loss kind, size_t rows, int64_t cols, const float *y,
                               const float *t, float *gr) {
    (void)be;
    DIMS("loss gradient", cols);
    if (!rows) return NMZ_OK;
    NEED(y && t && gr);
    if (kind == NMZ_LOSS_MSE)
        k_mse_grad<<<blocks_for(rows * cols), TPB, 0, TS->stream>>>(rows * cols, 1.0 / (double)rows, y, t, gr);
    else
        k_ce_grad<<<warps_blocks(rows), TPB, 0, TS->stream>>>(rows, cols, 1.0 / (double)rows, y, t, gr);
    return check("loss gradient");
}

/* cross-entropy against class ids: cu_loss_value / cu_loss_grad / cu_count_correct's numbers, the mean over the
 * rows that have a class (every row, when none is padding: then the same bits) */
static void count_ids(size_t rows, int cols, const float *ids, unsigned nb, double *part, double *n) {
    k_count_ids<<<nb, TPB, 0, TS->stream>>>(rows, cols, ids, part);
    k_sum_partials<<<1, 1, 0, TS->stream>>>(part, (int)nb, 1.0, n, 0);
}

static nmz_status cu_ce_ids_value(const nmz_backend *be, size_t rows, int64_t cols, const float *y, const float *ids,
                                  const float *z, double *out) {
    unsigned nb = blocks_for(rows);
    double *part, *row_loss, *n, *slot;
    (void)be;
    DIMS("loss", cols);
    NEED(y && ids && out);
    if (!rows) return nmz_backend_error(NMZ_ERR_ARG, "loss of an empty batch");
    /* the loss's partials, each row's loss, the count's partials, the count */
    if (!(part = (double *)scratch((2 * (size_t)nb + 1) * sizeof(double) + rows * sizeof(double))))
        return nmz__op_failed();
    row_loss = part + nb;
    n = row_loss + rows + nb;
    count_ids(rows, cols, ids, nb, row_loss + rows, n);
    k_ce_rows_ids<<<warps_blocks(rows), TPB, 0, TS->stream>>>(rows, cols, y, ids, z, row_loss);
    k_sum_rows<<<nb, TPB, 0, TS->stream>>>(rows, row_loss, part);
    if (!(slot = scalar_slot(out))) return nmz__op_failed();
    k_mean_partials<<<1, 1, 0, TS->stream>>>(part, (int)nb, n, slot);
    return scalar_send();
}

static nmz_status cu_ce_ids_grad(const nmz_backend *be, size_t rows, int64_t cols, const float *y, const float *ids,
                                 float *gr) {
    unsigned nb = blocks_for(rows);
    double *part;
    (void)be;
    DIMS("loss gradient", cols);
    if (!rows) return NMZ_OK;
    NEED(y && ids && gr);
    if (!(part = (double *)scratch(((size_t)nb + 1) * sizeof(double)))) return nmz__op_failed();
    count_ids(rows, cols, ids, nb, part, part + nb);
    k_ce_grad_ids<<<warps_blocks(rows), TPB, 0, TS->stream>>>(rows, cols, part + nb, y, ids, gr);
    return check("loss gradient");
}

static nmz_status cu_ce_ids_correct(const nmz_backend *be, size_t rows, int64_t cols, const float *y, const float *ids,
                                    double *out) {
    unsigned nb = blocks_for(rows);
    double *part, *ok, *slot;
    (void)be;
    DIMS("accuracy", cols);
    NEED(y && ids && out);
    if (!rows) {
        *out = 0;
        return NMZ_OK;
    }
    if (!(part = (double *)scratch((size_t)nb * sizeof(double) + rows * sizeof(double)))) return nmz__op_failed();
    ok = part + nb;
    k_correct_ids<<<warps_blocks(rows), TPB, 0, TS->stream>>>(rows, cols, y, ids, ok);
    k_sum_rows<<<nb, TPB, 0, TS->stream>>>(rows, ok, part);
    if (!(slot = scalar_slot(out))) return nmz__op_failed();
    k_sum_partials<<<1, 1, 0, TS->stream>>>(part, (int)nb, 1.0, slot, 0);
    return scalar_send();
}

/* the shape in ints (NMZ_OK), or the refusal of a field past an int */
static nmz_status conv_ints(const char *op, const nmz_conv_shape *s, conv32 *c) {
    DIMS(op, s->B, s->C, s->H, s->W, s->F, s->kh, s->kw, s->stride, s->pad, s->OH, s->OW);
    c->B = (int)s->B, c->C = (int)s->C, c->H = (int)s->H, c->W = (int)s->W, c->F = (int)s->F, c->kh = (int)s->kh;
    c->kw = (int)s->kw, c->stride = (int)s->stride, c->pad = (int)s->pad, c->OH = (int)s->OH, c->OW = (int)s->OW;
    return NMZ_OK;
}

static nmz_status cu_im2col(const nmz_backend *be, const nmz_conv_shape *s, const float *x, float *col) {
    size_t n = (size_t)s->C * s->kh * s->kw * s->B * s->OH * s->OW;
    conv32 c;
    nmz_status st;
    (void)be;
    if (!n) return NMZ_OK;
    NEED(x && col);
    if ((st = conv_ints("im2col", s, &c)) != NMZ_OK) return st;
    if (FITS32(n) && FITS32((size_t)s->B * s->C * s->H * s->W))
        k_im2col<unsigned><<<blocks_for(n), TPB, 0, TS->stream>>>(c, x, col);
    else
        k_im2col<size_t><<<blocks_for(n), TPB, 0, TS->stream>>>(c, x, col);
    return check("im2col");
}

static nmz_status cu_col2im(const nmz_backend *be, const nmz_conv_shape *s, const float *col, float *dx) {
    size_t n = (size_t)s->B * s->C * s->H * s->W;
    conv32 c;
    nmz_status st;
    (void)be;
    if (!n) return NMZ_OK;
    NEED(col && dx);
    if ((st = conv_ints("col2im", s, &c)) != NMZ_OK) return st;
    if (FITS32(n) && FITS32((size_t)s->C * s->kh * s->kw * s->B * s->OH * s->OW))
        k_col2im<unsigned><<<blocks_for(n), TPB, 0, TS->stream>>>(c, col, dx);
    else
        k_col2im<size_t><<<blocks_for(n), TPB, 0, TS->stream>>>(c, col, dx);
    return check("col2im");
}

static nmz_status cu_pool_fwd(const nmz_backend *be, int64_t planes, int64_t H, int64_t W, int64_t size, int64_t stride,
                              int64_t OH, int64_t OW, const float *x, float *y, int64_t *am) {
    size_t n = (size_t)planes * OH * OW;
    (void)be;
    DIMS("max-pool", H, W, OH, OW, H * W, OH * OW, size, stride);
    if (!n) return NMZ_OK;
    NEED(x && y && am);
    if (FITS32(n) && FITS32((size_t)planes * H * W))
        k_pool_fwd<unsigned><<<blocks_for(n), TPB, 0, TS->stream>>>((size_t)planes, H, W, size, stride, OH, OW, x, y,
                                                                    am);
    else
        k_pool_fwd<size_t><<<blocks_for(n), TPB, 0, TS->stream>>>((size_t)planes, H, W, size, stride, OH, OW, x, y, am);
    return check("max-pool");
}

static nmz_status cu_pool_bwd(const nmz_backend *be, int64_t planes, int64_t H, int64_t W, int64_t size, int64_t stride,
                              int64_t OH, int64_t OW, const float *dy, const int64_t *am, float *dx) {
    size_t n = (size_t)planes * H * W;
    (void)be;
    DIMS("max-pool backward", H, W, OH, OW, H * W, OH * OW, size, stride);
    if (!n) return NMZ_OK;
    NEED(dy && am && dx);
    if (FITS32(n) && FITS32((size_t)planes * OH * OW))
        k_pool_bwd<unsigned><<<blocks_for(n), TPB, 0, TS->stream>>>((size_t)planes, H, W, size, stride, OH, OW, dy,
                                                                    am, dx);
    else
        k_pool_bwd<size_t><<<blocks_for(n), TPB, 0, TS->stream>>>((size_t)planes, H, W, size, stride, OH, OW, dy, am,
                                                                  dx);
    return check("max-pool backward");
}

static nmz_status cu_dropout_mask(const nmz_backend *be, size_t n, float rate, nmz_rng *rng, float *mask) {
    uint64_t key;
    (void)be;
    if (!n) return NMZ_OK;
    NEED(mask);
    key = ((uint64_t)nmz_rng_u32(rng) << 32) | nmz_rng_u32(rng); /* the net's PRNG decides the mask */
    if (TS->capturing) TS->capture_unsafe = 1;                   /* a new mask every step: not a graph */
    k_dropout<<<blocks_for(n), TPB, 0, TS->stream>>>(n, rate, 1.0f / (1.0f - rate), key, mask);
    return check("dropout");
}

static nmz_status cu_embed_forward(const nmz_backend *be, size_t n, int64_t V, int64_t D, const float *ids,
                                   const float *W, float *y) {
    (void)be;
    DIMS("embedding", V, D);
    if (!n) return NMZ_OK;
    NEED(ids && W && y);
    k_embed_fwd<<<blocks_for(n * D), TPB, 0, TS->stream>>>(n, V, D, ids, W, y);
    return check("embedding");
}

static nmz_status cu_embed_backward(const nmz_backend *be, size_t n, int64_t V, int64_t D, const float *ids,
                                    const float *dy, float *dW) {
    (void)be;
    DIMS("embedding backward", V, D);
    if (!n) return NMZ_OK;
    NEED(ids && dy && dW);
    if ((double)V * (double)n <= 16777216.0)
        k_embed_bwd<<<blocks_for((size_t)V * D), TPB, 0, TS->stream>>>(n, V, D, ids, dy, dW);
    else
        k_embed_bwd_atomic<<<blocks_for(n * D), TPB, 0, TS->stream>>>(n, V, D, ids, dy, dW);
    return check("embedding backward");
}

/* NULL when every row has the same offset (then *off0 is it); else a device copy */
static int64_t *offsets(int64_t B, const int64_t *off, int64_t *off0, nmz_status *s) {
    int64_t b, *d;
    *s = NMZ_OK;
    *off0 = off[0];
    for (b = 1; b < B; b++)
        if (off[b] != off[0]) break;
    if (b == B) return NULL;
    d = (int64_t *)scratch((size_t)B * sizeof(int64_t));
    if (!d) {
        *s = nmz__op_failed();
        return NULL;
    }
    if (TS->capturing) TS->capture_unsafe = 1; /* host offsets in a graph */
    if (cudaMemcpyAsync(d, off, (size_t)B * sizeof(int64_t), cudaMemcpyHostToDevice, TS->stream) != cudaSuccess)
        *s = check("offsets");
    return d;
}

static nmz_status cu_posenc_forward(const nmz_backend *be, int64_t B, int64_t T, int64_t D, const int64_t *off,
                                    const float *x, const float *P, float *y) {
    nmz_status s;
    int64_t o0, *d;
    (void)be;
    DIMS("position encoding", B, T, D);
    if (!B || !T) return NMZ_OK;
    NEED(x && P && y);
    d = offsets(B, off, &o0, &s);
    if (s != NMZ_OK) return s;
    k_posenc_fwd<<<blocks_for((size_t)B * T * D), TPB, 0, TS->stream>>>(B, T, D, o0, d, x, P, y);
    return check("position encoding");
}

static nmz_status cu_posenc_backward(const nmz_backend *be, int64_t B, int64_t T, int64_t D, const int64_t *off,
                                     const float *dy, float *dP) {
    nmz_status s;
    int64_t o0, *d;
    (void)be;
    DIMS("position encoding backward", B, T, D);
    if (!B || !T) return NMZ_OK;
    NEED(dy && dP);
    d = offsets(B, off, &o0, &s);
    if (s != NMZ_OK) return s;
    if (!d)
        k_posenc_bwd_same<<<blocks_for((size_t)T * D), TPB, 0, TS->stream>>>(B, T, D, o0, dy, dP);
    else
        k_posenc_bwd_atomic<<<blocks_for((size_t)B * T * D), TPB, 0, TS->stream>>>(B, T, D, d, dy, dP);
    return check("position encoding backward");
}

static nmz_status cu_ln_forward(const nmz_backend *be, size_t rows, int64_t D, float eps, const float *x,
                                const float *gn, const float *b, float *y, float *xh, float *mean, float *rstd) {
    (void)be;
    DIMS("layernorm", D);
    if (!rows) return NMZ_OK;
    NEED(x && gn && b && y && xh && mean && rstd);
    k_ln_fwd<<<warps_blocks(rows), TPB, 0, TS->stream>>>(rows, D, eps, x, gn, b, y, xh, mean, rstd);
    return check("layernorm");
}

static nmz_status cu_ln_backward(const nmz_backend *be, size_t rows, int64_t D, const float *dy, const float *xh,
                                 const float *rstd, const float *gn, float *dx, float *dg, float *db, float *dxhat) {
    nmz_status s;
    (void)be;
    DIMS("layernorm backward", D);
    if (!rows) return NMZ_OK;
    NEED(dy && xh && rstd && gn && dg && db);
    k_ln_bwd<<<warps_blocks(rows), TPB, 0, TS->stream>>>(rows, D, dy, xh, rstd, gn, dx, dxhat);
    if ((s = check("layernorm backward")) != NMZ_OK) return s;
    if ((s = colsum(rows, D, dy, xh, dg)) != NMZ_OK) return s; /* dg += Σ dy ⊙ x̂ */
    return colsum(rows, D, dy, NULL, db);                       /* db += Σ dy     */
}

/* ---- the decoder layers' ops (backend ABI 6) */
static nmz_status cu_rms_forward(const nmz_backend *be, size_t rows, int64_t D, double eps, const float *x,
                                 const float *gn, float *y, float *xn, float *r) {
    (void)be;
    DIMS("rmsnorm", D);
    if (!rows) return NMZ_OK;
    NEED(x && gn && y && xn && r);
    k_rms_fwd<<<warps_blocks(rows), TPB, 0, TS->stream>>>(rows, D, eps, x, gn, y, xn, r);
    return check("rmsnorm");
}

static nmz_status cu_rms_backward(const nmz_backend *be, size_t rows, int64_t D, const float *dy, const float *xn,
                                  const float *r, const float *gn, float *dx, float *dg) {
    nmz_status s;
    (void)be;
    DIMS("rmsnorm backward", D);
    if (!rows) return NMZ_OK;
    NEED(dy && xn && r && gn && dg);
    if (dx) {
        k_rms_bwd<<<warps_blocks(rows), TPB, 0, TS->stream>>>(rows, D, dy, xn, r, gn, dx);
        if ((s = check("rmsnorm backward")) != NMZ_OK) return s;
    }
    return colsum(rows, D, dy, xn, dg); /* dg += Σ dy ⊙ xn */
}

static nmz_status cu_rope_rotate(const nmz_backend *be, int64_t B, int64_t T, int64_t n, int64_t d, int64_t p0,
                                 const float *cs, float *x, size_t ld, int sign) {
    const size_t pairs = (size_t)B * T * n * (d / 2);
    (void)be;
    DIMS("rotary positions", T, n, d, p0);
    if (!pairs) return NMZ_OK;
    NEED(cs && x);
    k_rope<<<blocks_for(pairs), TPB, 0, TS->stream>>>(pairs, T, n, d, p0, cs, x, ld, sign < 0 ? -1.0f : 1.0f);
    return check("rotary positions");
}

static nmz_status cu_glu_forward(const nmz_backend *be, nmz_act act, size_t n, const float *gt, const float *u, float *a) {
    (void)be;
    if (!n) return NMZ_OK;
    NEED(gt && u && a);
    k_glu_fwd<<<blocks_for(n), TPB, 0, TS->stream>>>(n, act == NMZ_ACT_GELU_TANH, gt, u, a);
    return check("gated feed-forward");
}

static nmz_status cu_glu_backward(const nmz_backend *be, nmz_act act, size_t n, const float *gt, const float *u,
                                  const float *da, float *dg, float *du) {
    (void)be;
    if (!n) return NMZ_OK;
    NEED(gt && u && da && dg && du);
    k_glu_bwd<<<blocks_for(n), TPB, 0, TS->stream>>>(n, act == NMZ_ACT_GELU_TANH, gt, u, da, dg, du);
    return check("gated feed-forward backward");
}

/* row-major, strided batched: C_i = α·op(A_i)·op(B_i) + β·C_i, i = 0 … batch−1 */
static nmz_status gemm_sb(int ta, int tb, int64_t M, int64_t N, int64_t K, float alpha, const float *A, int64_t lda,
                          long long sa, const float *B, int64_t ldb, long long sb, float beta, float *C, int64_t ldc,
                          long long sc, int64_t batch) {
    return sgemm(ta, tb, M, N, K, alpha, A, lda, sa, B, ldb, sb, beta, C, ldc, sc, batch);
}

/* Attention on the GPU (nmz_attn_dims). Long query blocks (training, a prompt): the products of all (row, head)
 * pairs as strided batched cuBLAS GEMMs (S = Q·Kᵀ/√d for all keys, the masked softmax zeroes the keys not seen,
 * C = P·V); the masked part of S is computed and thrown away, which cuBLAS does faster than a masked kernel. When G query
 * heads share a key | value head, their rows are stacked, [B, H, T, d] with the keys and values [B, H/G, Tk, d], so
 * that each product is one call over the B·H/G key | value heads, G·T rows deep, and reads each key | value head
 * once (stacked_heads); with a head of each, each query head reads its key | value head where it is, one call per
 * head or per row (gemm_bh). Short blocks: one warp per query row, one launch; and when the rows are few
 * (generation: one new position per head against the KV cache), blocks of a position's keys for the query heads of
 * a key | value head, in place. */
#define ATTN_GEMM_MIN_T 16
#define ATTN_ROW_BLOCKS 512 /* query rows below which the few-rows kernel runs (and its counters) */

/* where (row b, query head h) of an attention tensor starts: X + b·rows + h·heads, or for the keys | values (kv)
 * X + b·rows + (h / G)·heads */
typedef struct bh_stride {
    size_t rows, heads;
    int kv;
} bh_stride;

/* the product for every (row, query head) pair: one strided batched call per query head (batched over the rows), or
 * per row and place in a group (batched over the key | value heads), whichever makes fewer calls — each call costs
 * a launch, 10–20 µs under WDDM. Both add a key | value head's G products into its gradient (β = 1) in head order. */
static nmz_status gemm_bh(const nmz_attn_dims *a, int ta, int tb, int64_t M, int64_t N, int64_t K, float alpha,
                          const float *A, int64_t lda, bh_stride sa, const float *Bm, int64_t ldb, bh_stride sb,
                          float beta, float *C, int64_t ldc, bh_stride sc) {
    const int64_t G = a->G, nkv = a->H / G;
    nmz_status s;
    if (a->H <= a->B * G) {
        for (int64_t h = 0; h < a->H; h++) {
            const size_t oa = sa.heads * (sa.kv ? h / G : h), ob = sb.heads * (sb.kv ? h / G : h),
                         oc = sc.heads * (sc.kv ? h / G : h);
            if ((s = gemm_sb(ta, tb, M, N, K, alpha, A + oa, lda, (long long)sa.rows, Bm + ob, ldb, (long long)sb.rows,
                             beta, C + oc, ldc, (long long)sc.rows, a->B)) != NMZ_OK)
                return s;
        }
        return NMZ_OK;
    }
    for (int64_t b = 0; b < a->B; b++)
        for (int64_t i = 0; i < G; i++) { /* query head kh·G + i of every key | value head kh */
            const size_t oa = b * sa.rows + (sa.kv ? 0 : i * sa.heads), ob = b * sb.rows + (sb.kv ? 0 : i * sb.heads),
                         oc = b * sc.rows + (sc.kv ? 0 : i * sc.heads);
            if ((s = gemm_sb(ta, tb, M, N, K, alpha, A + oa, lda, (long long)(sa.kv ? sa.heads : G * sa.heads), Bm + ob,
                             ldb, (long long)(sb.kv ? sb.heads : G * sb.heads), beta, C + oc, ldc,
                             (long long)(sc.kv ? sc.heads : G * sc.heads), nkv)) != NMZ_OK)
                return s;
        }
    return NMZ_OK;
}

/* a tensor's heads stacked: x [B, rows, ld] with head h at h·d (a query head, or a key | value head) ↔ y [B, heads,
 * rows, d]; the query heads kh·G … kh·G + G − 1 of key | value head kh are then G·rows consecutive rows */
__global__ void k_heads_stack(size_t n, int rows, int heads, int d, const float *x, size_t ld, float *y) {
    GRID_STRIDE(i, n) {
        const size_t c = i % d, r = i / d % rows, bh = i / ((size_t)d * rows);
        y[i] = x[(bh / heads * rows + r) * ld + bh % heads * d + c];
    }
}
__global__ void k_heads_unstack(size_t n, int rows, int heads, int d, const float *y, float *x, size_t ld, int add) {
    GRID_STRIDE(i, n) {
        const size_t c = i % d, r = i / d % rows, bh = i / ((size_t)d * rows);
        float *o = x + (bh / heads * rows + r) * ld + bh % heads * d + c;
        *o = add ? *o + y[i] : y[i];
    }
}
static nmz_status heads_stack(int64_t B, int64_t rows, int64_t heads, int64_t d, const float *x, size_t ld, float *y) {
    const size_t n = (size_t)B * heads * rows * d;
    k_heads_stack<<<blocks_for(n), TPB, 0, TS->stream>>>(n, rows, heads, d, x, ld, y);
    return check("attention heads");
}
static nmz_status heads_unstack(int64_t B, int64_t rows, int64_t heads, int64_t d, const float *y, float *x, size_t ld,
                                int add) {
    const size_t n = (size_t)B * heads * rows * d;
    k_heads_unstack<<<blocks_for(n), TPB, 0, TS->stream>>>(n, rows, heads, d, y, x, ld, add);
    return check("attention heads");
}

/* a long block stacks its heads (G > 1); its buffer (floats): the queries (the forward's context after them) and the
 * keys and values, and in the backward the context's gradient (∂L/∂q after it) */
static int stacked_heads(int64_t G, int64_t T) { return G > 1 && T >= ATTN_GEMM_MIN_T; }
static size_t stacked_floats(size_t B, size_t H, size_t G, size_t T, size_t Tk, size_t d, int backward) {
    return (backward ? 2 : 1) * B * H * T * d + 2 * B * (H / G) * Tk * d;
}

/* the few-rows kernel's chunk counters: ATTN_ROW_BLOCKS, 0 when made, and left 0 by every call */
static unsigned *attn_counters(void) {
    if (!TS->attn_count) {
        if (!(TS->attn_count = (unsigned *)cu_alloc(&g_be, ATTN_ROW_BLOCKS * sizeof(unsigned)))) return NULL;
        if (cudaMemsetAsync(TS->attn_count, 0, ATTN_ROW_BLOCKS * sizeof(unsigned), TS->stream) != cudaSuccess) {
            cu_release(&g_be, TS->attn_count);
            TS->attn_count = NULL;
            cuda_fail(cudaGetLastError(), "attention");
            return NULL;
        }
    }
    return TS->attn_count;
}

/* a long block with stacked heads: per key | value head e = b·K + kh (K = H/G) the query rows Qe [G·T, d], the keys
 * Ke and values Ve [Tk, d], the scores and weights Pe [G·T, Tk] (where P has them: [B, H, T, Tk] keeps a group's rows
 * together); one strided batched call per product over the B·K heads */
static nmz_status stacked_forward(const nmz_attn_dims *a, float scale, const float *q, const float *kv, float *P,
                                  float *S, float *ctx) {
    const int64_t B = a->B, H = a->H, K = H / a->G, T = a->T, Tk = a->Tk, d = a->d, M = a->G * T;
    const long long sq = (long long)M * d, skv = (long long)Tk * d, sp = (long long)M * Tk;
    float *Q = work(WORK_HEADS, stacked_floats(B, H, a->G, T, Tk, d, 0)), *Kh, *V;
    nmz_status s;
    if (!Q) return nmz__op_failed();
    Kh = Q + (size_t)B * H * T * d;
    V = Kh + (size_t)B * K * Tk * d;
    if ((s = heads_stack(B, T, H, d, q, a->qs, Q)) != NMZ_OK || (s = heads_stack(B, Tk, K, d, kv, a->kvs, Kh)) != NMZ_OK ||
        (s = heads_stack(B, Tk, K, d, kv + a->vo, a->kvs, V)) != NMZ_OK)
        return s;
    if ((s = gemm_sb(0, 1, M, Tk, d, scale, Q, d, sq, Kh, d, skv, 0.0f, S ? S : P, Tk, sp, B * K)) != NMZ_OK) return s;
    k_attn_softmax<<<warps_blocks((size_t)B * H * T), TPB, 0, TS->stream>>>((size_t)B * H * T, T, Tk, a->Tp, a->Tf, S ? S : P, P);
    if ((s = check("attention softmax")) != NMZ_OK) return s;
    if ((s = gemm_sb(0, 0, M, d, Tk, 1.0f, P, Tk, sp, V, d, skv, 0.0f, Q, d, sq, B * K)) != NMZ_OK) return s;
    return heads_unstack(B, T, H, d, Q, ctx, a->cs, 0);
}

/* the stacked backward: dP = dC·Vᵀ through the softmax, then ∂L/∂v = Pᵀ·dC, ∂L/∂q = dS·K/√d, ∂L/∂k = dSᵀ·Q/√d, each
 * into the stacked buffer whose input it no longer needs, and added to the gradients where they are */
static nmz_status stacked_backward(const nmz_attn_dims *a, float scale, const float *q, const float *kv, const float *P,
                                   const float *dctx, float *dP, float *dq, float *dkv) {
    const int64_t B = a->B, H = a->H, K = H / a->G, T = a->T, Tk = a->Tk, d = a->d, M = a->G * T;
    const long long sq = (long long)M * d, skv = (long long)Tk * d, sp = (long long)M * Tk;
    float *Q = work(WORK_HEADS, stacked_floats(B, H, a->G, T, Tk, d, 1)), *DC, *Kh, *V;
    nmz_status s;
    if (!Q) return nmz__op_failed();
    DC = Q + (size_t)B * H * T * d;
    Kh = DC + (size_t)B * H * T * d;
    V = Kh + (size_t)B * K * Tk * d;
    if ((s = heads_stack(B, T, H, d, q, a->qs, Q)) != NMZ_OK || (s = heads_stack(B, T, H, d, dctx, a->cs, DC)) != NMZ_OK ||
        (s = heads_stack(B, Tk, K, d, kv, a->kvs, Kh)) != NMZ_OK ||
        (s = heads_stack(B, Tk, K, d, kv + a->vo, a->kvs, V)) != NMZ_OK)
        return s;
    if ((s = gemm_sb(0, 1, M, Tk, d, 1.0f, DC, d, sq, V, d, skv, 0.0f, dP, Tk, sp, B * K)) != NMZ_OK) return s;
    k_attn_softmax_bwd<<<warps_blocks((size_t)B * H * T), TPB, 0, TS->stream>>>((size_t)B * H * T, T, Tk, a->Tp, a->Tf, P, dP);
    if ((s = check("attention softmax backward")) != NMZ_OK) return s;
    if ((s = gemm_sb(1, 0, Tk, d, M, 1.0f, P, Tk, sp, DC, d, sq, 0.0f, V, d, skv, B * K)) != NMZ_OK ||
        (s = gemm_sb(0, 0, M, d, Tk, scale, dP, Tk, sp, Kh, d, skv, 0.0f, DC, d, sq, B * K)) != NMZ_OK ||
        (s = gemm_sb(1, 0, Tk, d, M, scale, dP, Tk, sp, Q, d, sq, 0.0f, Kh, d, skv, B * K)) != NMZ_OK)
        return s;
    if ((s = heads_unstack(B, T, H, d, DC, dq, a->qs, 1)) != NMZ_OK ||
        (s = heads_unstack(B, Tk, K, d, Kh, dkv, a->kvs, 1)) != NMZ_OK)
        return s;
    return heads_unstack(B, Tk, K, d, V, dkv + a->vo, a->kvs, 1);
}

/* dP NULL (backward): the thread's own buffer (a layer keeps no dP of its own when it is not traced: one buffer for
 * every layer); the forward's few-rows kernel keeps its chunks' partial results in that buffer too */
/* the attention kernels take its dimensions in ints */
#define ATTN_DIMS(op) DIMS(op, a->B, a->H, a->G, a->T, a->Tk, a->Tp, a->Tf, a->d)

static nmz_status cu_attn_forward(const nmz_backend *be, const nmz_attn_dims *a, const float *q, const float *kv,
                                  float *P, float *S, float *ctx) {
    const int64_t B = a->B, H = a->H, T = a->T, Tk = a->Tk, d = a->d;
    const float scale = (float)(1.0 / sqrt((double)d));
    const bh_stride sq = {(size_t)T * a->qs, (size_t)d, 0}, skv = {(size_t)Tk * a->kvs, (size_t)d, 1},
                    sp = {(size_t)H * T * Tk, (size_t)T * Tk, 0}, sc = {(size_t)T * a->cs, (size_t)d, 0};
    nmz_status s;
    (void)be;
    ATTN_DIMS("attention");
    if (!B || !T) return NMZ_OK;
    NEED(q && kv && P && ctx && a->G >= 1 && H % a->G == 0);
    if (T < ATTN_GEMM_MIN_T && (size_t)B * H * T < ATTN_ROW_BLOCKS && d <= TPB) {
        const int ng = (int)(a->G < ATTN_GROUP ? a->G : ATTN_GROUP), chunks = (int)((Tk + TPB - 1) / TPB);
        const size_t blocks = (size_t)B * (H / a->G) * ((a->G + ATTN_GROUP - 1) / ATTN_GROUP) * T * chunks;
        const size_t shared = (size_t)ng * (d + TPB + (TPB / d) * d) * sizeof(float);
        float *part = work(WORK_ATTN, blocks * ng * (d + 2));
        unsigned *count = attn_counters();
        if (!part || !count) return nmz__op_failed();
        k_attn_fwd_rows<<<(unsigned)blocks, TPB, shared, TS->stream>>>(*a, scale, chunks, q, kv, P, S, ctx, part, count);
        return check("attention");
    }
    if (T < ATTN_GEMM_MIN_T) {
        k_attn_fwd<<<warps_blocks((size_t)B * H * T), TPB, 0, TS->stream>>>(*a, scale, q, kv, P, S, ctx);
        return check("attention");
    }
    if (stacked_heads(a->G, T)) return stacked_forward(a, scale, q, kv, P, S, ctx);
    /* scores S = Q·Kᵀ/√d, [T, Tk] per (row, head); then the masked softmax */
    if ((s = gemm_bh(a, 0, 1, T, Tk, d, scale, q, (int64_t)a->qs, sq, kv, (int64_t)a->kvs, skv, 0.0f, S ? S : P, Tk,
                     sp)) != NMZ_OK)
        return s;
    k_attn_softmax<<<warps_blocks((size_t)B * H * T), TPB, 0, TS->stream>>>((size_t)B * H * T, T, Tk, a->Tp, a->Tf, S ? S : P, P);
    if ((s = check("attention softmax")) != NMZ_OK) return s;
    /* context = weights · values, the heads side by side */
    return gemm_bh(a, 0, 0, T, d, Tk, 1.0f, P, Tk, sp, kv + a->vo, (int64_t)a->kvs, skv, 0.0f, ctx, (int64_t)a->cs, sc);
}

static nmz_status cu_attn_backward(const nmz_backend *be, const nmz_attn_dims *a, const float *q, const float *kv,
                                   const float *P, const float *dctx, float *dP, float *dq, float *dkv) {
    const int64_t B = a->B, H = a->H, T = a->T, Tk = a->Tk, d = a->d;
    const float scale = (float)(1.0 / sqrt((double)d));
    const bh_stride sq = {(size_t)T * a->qs, (size_t)d, 0}, skv = {(size_t)Tk * a->kvs, (size_t)d, 1},
                    sp = {(size_t)H * T * Tk, (size_t)T * Tk, 0}, sc = {(size_t)T * a->cs, (size_t)d, 0};
    const int64_t qs = (int64_t)a->qs, kvs = (int64_t)a->kvs, cs = (int64_t)a->cs;
    nmz_status s;
    (void)be;
    ATTN_DIMS("attention backward");
    if (!B || !T) return NMZ_OK;
    if (!dP && !(dP = work(WORK_ATTN, (size_t)B * H * T * Tk))) return nmz__op_failed();
    NEED(q && kv && P && dctx && dq && dkv && a->G >= 1 && H % a->G == 0);
    if (T < ATTN_GEMM_MIN_T) {
        k_attn_bwd_q<<<warps_blocks((size_t)B * H * T), TPB, 0, TS->stream>>>(*a, scale, kv, P, dctx, dP, dq);
        k_attn_bwd_kv<<<warps_blocks((size_t)B * (H / a->G) * Tk), TPB, 0, TS->stream>>>(*a, scale, q, P, dctx, dP, dkv);
        return check("attention backward");
    }
    if (stacked_heads(a->G, T)) return stacked_backward(a, scale, q, kv, P, dctx, dP, dq, dkv);
    /* ∂L/∂weights = ∂L/∂context · Vᵀ, then through the softmax: ∂L/∂S */
    if ((s = gemm_bh(a, 0, 1, T, Tk, d, 1.0f, dctx, cs, sc, kv + a->vo, kvs, skv, 0.0f, dP, Tk, sp)) != NMZ_OK) return s;
    k_attn_softmax_bwd<<<warps_blocks((size_t)B * H * T), TPB, 0, TS->stream>>>((size_t)B * H * T, T, Tk, a->Tp, a->Tf, P, dP);
    if ((s = check("attention softmax backward")) != NMZ_OK) return s;
    /* ∂L/∂q += ∂L/∂S · K/√d   ∂L/∂k += ∂L/∂Sᵀ · Q/√d   ∂L/∂v += Pᵀ · ∂L/∂context */
    if ((s = gemm_bh(a, 0, 0, T, d, Tk, scale, dP, Tk, sp, kv, kvs, skv, 1.0f, dq, qs, sq)) != NMZ_OK ||
        (s = gemm_bh(a, 1, 0, Tk, d, T, scale, dP, Tk, sp, q, qs, sq, 1.0f, dkv, kvs, skv)) != NMZ_OK)
        return s;
    return gemm_bh(a, 1, 0, Tk, d, T, 1.0f, P, Tk, sp, dctx, cs, sc, 1.0f, dkv + a->vo, kvs, skv);
}

static nmz_seq_record rec_of(const nmz_seq_record *r) {
    nmz_seq_record z;
    if (r) return *r;
    memset(&z, 0, sizeof z);
    return z;
}

#define CELL(n) blocks_for((size_t)(n)), TPB, 0, TS->stream
static nmz_status cu_rnn_cell_forward(const nmz_backend *be, int64_t B, int64_t H, nmz_rows z, nmz_rows h) {
    (void)be;
    DIMS("rnn cell", B, H);
    NEED(z.p && h.p);
    k_rnn_fwd<<<CELL(B * H)>>>(B, H, z, h);
    return check("rnn cell");
}
static nmz_status cu_rnn_cell_backward(const nmz_backend *be, int64_t B, int64_t H, nmz_rows h, nmz_rows dy,
                                       nmz_rows dh_next, nmz_rows dz, const nmz_seq_record *rec, int64_t t) {
    (void)be;
    DIMS("rnn cell backward", B, H, t);
    NEED(h.p && dy.p && dh_next.p && dz.p);
    k_rnn_bwd<<<CELL(B * H)>>>(B, H, h, dy, dh_next, dz, rec_of(rec), t);
    return check("rnn cell backward");
}
static nmz_status cu_lstm_cell_forward(const nmz_backend *be, int64_t B, int64_t H, nmz_rows a, nmz_rows c_prev,
                                       nmz_rows c, nmz_rows h) {
    (void)be;
    DIMS("lstm cell", B, H);
    NEED(a.p && c_prev.p && c.p && h.p);
    k_lstm_fwd<<<CELL(B * H)>>>(B, H, a, c_prev, c, h);
    return check("lstm cell");
}
static nmz_status cu_lstm_cell_backward(const nmz_backend *be, int64_t B, int64_t H, nmz_rows gates, nmz_rows c,
                                        nmz_rows c_prev, nmz_rows dy, nmz_rows dh_next, nmz_rows dc_next, nmz_rows da,
                                        const nmz_seq_record *rec, int64_t t) {
    (void)be;
    DIMS("lstm cell backward", B, H, t);
    NEED(gates.p && c.p && c_prev.p && dy.p && dh_next.p && dc_next.p && da.p);
    k_lstm_bwd<<<CELL(B * H)>>>(B, H, gates, c, c_prev, dy, dh_next, dc_next, da, rec_of(rec), t);
    return check("lstm cell backward");
}
static nmz_status cu_gru_cell_forward1(const nmz_backend *be, int64_t B, int64_t H, nmz_rows a, nmz_rows h_prev,
                                       nmz_rows rh) {
    (void)be;
    DIMS("gru cell", B, H);
    NEED(a.p && h_prev.p && rh.p);
    k_gru_fwd1<<<CELL(B * H)>>>(B, H, a, h_prev, rh);
    return check("gru cell");
}
static nmz_status cu_gru_cell_forward2(const nmz_backend *be, int64_t B, int64_t H, nmz_rows a, nmz_rows h_prev,
                                       nmz_rows h) {
    (void)be;
    DIMS("gru cell", B, H);
    NEED(a.p && h_prev.p && h.p);
    k_gru_fwd2<<<CELL(B * H)>>>(B, H, a, h_prev, h);
    return check("gru cell");
}
static nmz_status cu_gru_cell_backward1(const nmz_backend *be, int64_t B, int64_t H, nmz_rows gates, nmz_rows h_prev,
                                        nmz_rows dy, nmz_rows dh_next, nmz_rows da, nmz_rows direct, nmz_rows rh,
                                        const nmz_seq_record *rec, int64_t t) {
    (void)be;
    DIMS("gru cell backward", B, H, t);
    NEED(gates.p && h_prev.p && dy.p && dh_next.p && da.p && direct.p && rh.p);
    k_gru_bwd1<<<CELL(B * H)>>>(B, H, gates, h_prev, dy, dh_next, da, direct, rh, rec_of(rec), t);
    return check("gru cell backward");
}
static nmz_status cu_gru_cell_backward2(const nmz_backend *be, int64_t B, int64_t H, nmz_rows gates, nmz_rows h_prev,
                                        nmz_rows drh, nmz_rows direct, nmz_rows da, nmz_rows dh_next) {
    (void)be;
    DIMS("gru cell backward", B, H);
    NEED(gates.p && h_prev.p && drh.p && direct.p && da.p && dh_next.p);
    k_gru_bwd2<<<CELL(B * H)>>>(B, H, gates, h_prev, drh, direct, da, dh_next);
    return check("gru cell backward");
}


/* ------------------------------------------------- fused sequences (host) */

static unsigned seq_threads(int64_t n) { return (unsigned)((n + 31) / 32 * 32); }

/* W [H, G] → WhT [G, H] (work buffer 0) */
static float *transposed(const float *W, int64_t H, int64_t G) {
    float *t = work(0, (size_t)G * H);
    if (t && FITS32((size_t)G * H))
        k_transpose3<unsigned><<<blocks_for((size_t)G * H), TPB, 0, TS->stream>>>(H, G, 1, W, t);
    else if (t)
        k_transpose3<size_t><<<blocks_for((size_t)G * H), TPB, 0, TS->stream>>>(H, G, 1, W, t);
    return t;
}

/* the weight gradients of all steps at once, as in the layers' composition:
 * dWx += xᵀ·dA, dWh (columns c0 … c0+n) += prevᵀ·dA, db += Σ dA, dx = dA·Wxᵀ */
static nmz_status seq_grads(int64_t B, int64_t T, int64_t D, int64_t H, int64_t G, const float *x, const float *y,
                            const float *h0, const float *Wx, const float *dA, float *dWx, float *dWh, float *db,
                            float *dx, int64_t cols) {
    float *prev = work(2, (size_t)B * T * H);
    nmz_status s;
    if (!prev) return nmz__op_failed();
    if ((s = cu_gemm(&g_be, NMZ_MM_TRANS_A | NMZ_MM_ACCUMULATE, D, G, B * T, x, D, dA, G, dWx, G)) != NMZ_OK) return s;
    if (T > 1 && (s = cu_copy(&g_be, (size_t)B, (size_t)(T - 1) * H, y, (size_t)T * H, prev + H, (size_t)T * H)) != NMZ_OK)
        return s;
    if ((s = cu_copy(&g_be, (size_t)B, (size_t)H, h0, (size_t)H, prev, (size_t)T * H)) != NMZ_OK) return s;
    if ((s = cu_gemm(&g_be, NMZ_MM_TRANS_A | NMZ_MM_ACCUMULATE, H, cols, B * T, prev, H, dA, G, dWh, G)) != NMZ_OK)
        return s;
    if ((s = colsum((size_t)B * T, G, dA, NULL, db)) != NMZ_OK) return s;
    return dx ? cu_gemm(&g_be, NMZ_MM_TRANS_B, B * T, D, G, dA, G, Wx, G, dx, D) : NMZ_OK;
}

static nmz_status cu_rnn_forward(const nmz_backend *be, int64_t B, int64_t T, int64_t D, int64_t H, const float *x,
                                 const float *h0, const float *Wxh, const float *Whh, const float *b, float *y,
                                 float *z) {
    nmz_status s;
    (void)be;
    if (H > 1024) return NMZ_ERR_UNSUPPORTED; /* one block per row: the layer composes it instead */
    DIMS_OR_DECLINE(B, T);
    if (!B || !T) return NMZ_OK;
    NEED(x && h0 && Wxh && Whh && b && y);
    if (!z && !(z = work(1, (size_t)B * T * H))) return nmz__op_failed();
    if ((s = cu_gemm(&g_be, 0, B * T, H, D, x, D, Wxh, H, z, H)) != NMZ_OK ||
        (s = cu_add_bias(&g_be, (size_t)B * T, H, z, b)) != NMZ_OK)
        return s;
    k_rnn_seq_fwd<<<(unsigned)B, seq_threads(H), (size_t)H * sizeof(float), TS->stream>>>(T, H, h0, Whh, z, y);
    return check("rnn sequence");
}

static nmz_status cu_rnn_backward(const nmz_backend *be, int64_t B, int64_t T, int64_t D, int64_t H, const float *x,
                                  const float *y, const float *h0, const float *Wxh, const float *Whh, const float *dy,
                                  float *dWxh, float *dWhh, float *db, float *dx, float *dh_next,
                                  const nmz_seq_record *rec) {
    float *WhT, *dz;
    nmz_status s;
    (void)be;
    if (H > 1024) return NMZ_ERR_UNSUPPORTED;
    DIMS_OR_DECLINE(B, T);
    if (!B || !T) return NMZ_OK;
    NEED(x && y && h0 && Wxh && Whh && dy && dWxh && dWhh && db && dh_next);
    if (!(WhT = transposed(Whh, H, H)) || !(dz = work(1, (size_t)B * T * H))) return nmz__op_failed();
    k_rnn_seq_bwd<<<(unsigned)B, seq_threads(H), (size_t)H * sizeof(float), TS->stream>>>(T, H, y, dy, WhT, dz, dh_next,
                                                                                         rec_of(rec));
    if ((s = check("rnn sequence backward")) != NMZ_OK) return s;
    return seq_grads(B, T, D, H, H, x, y, h0, Wxh, dz, dWxh, dWhh, db, dx, H);
}

static nmz_status cu_lstm_forward(const nmz_backend *be, int64_t B, int64_t T, int64_t D, int64_t H, const float *x,
                                  const float *h0, const float *c0, const float *Wx, const float *Wh, const float *b,
                                  float *y, float *gates, float *c) {
    const int64_t G = 4 * H;
    nmz_status s;
    (void)be;
    if (G > 1024) return NMZ_ERR_UNSUPPORTED;
    DIMS_OR_DECLINE(B, T);
    if (!B || !T) return NMZ_OK;
    NEED(x && h0 && c0 && Wx && Wh && b && y && gates && c);
    if ((s = cu_gemm(&g_be, 0, B * T, G, D, x, D, Wx, G, gates, G)) != NMZ_OK ||
        (s = cu_add_bias(&g_be, (size_t)B * T, G, gates, b)) != NMZ_OK)
        return s;
    k_lstm_seq_fwd<<<(unsigned)B, seq_threads(G), (size_t)5 * H * sizeof(float), TS->stream>>>(T, H, h0, c0, Wh, gates, c,
                                                                                             y);
    return check("lstm sequence");
}

static nmz_status cu_lstm_backward(const nmz_backend *be, int64_t B, int64_t T, int64_t D, int64_t H, const float *x,
                                   const float *y, const float *h0, const float *c0, const float *gates, const float *c,
                                   const float *Wx, const float *Wh, const float *dy, float *dWx, float *dWh,
                                   float *db, float *dx, float *dh_next, float *dc_next, const nmz_seq_record *rec) {
    const int64_t G = 4 * H;
    float *WhT, *dA;
    nmz_status s;
    (void)be;
    if (G > 1024) return NMZ_ERR_UNSUPPORTED;
    DIMS_OR_DECLINE(B, T);
    if (!B || !T) return NMZ_OK;
    NEED(x && y && h0 && c0 && gates && c && Wx && Wh && dy && dWx && dWh && db && dh_next && dc_next);
    if (!(WhT = transposed(Wh, H, G)) || !(dA = work(1, (size_t)B * T * G))) return nmz__op_failed();
    k_lstm_seq_bwd<<<(unsigned)B, seq_threads(G), (size_t)G * sizeof(float), TS->stream>>>(
        T, H, gates, c, c0, dy, WhT, dA, dh_next, dc_next, rec_of(rec));
    if ((s = check("lstm sequence backward")) != NMZ_OK) return s;
    return seq_grads(B, T, D, H, G, x, y, h0, Wx, dA, dWx, dWh, db, dx, G);
}

static nmz_status cu_gru_forward(const nmz_backend *be, int64_t B, int64_t T, int64_t D, int64_t H, const float *x,
                                 const float *h0, const float *Wx, const float *Wh, const float *b, float *y,
                                 float *gates) {
    const int64_t G = 3 * H;
    nmz_status s;
    (void)be;
    if (2 * H > 1024) return NMZ_ERR_UNSUPPORTED;
    DIMS_OR_DECLINE(B, T);
    if (!B || !T) return NMZ_OK;
    NEED(x && h0 && Wx && Wh && b && y && gates);
    if ((s = cu_gemm(&g_be, 0, B * T, G, D, x, D, Wx, G, gates, G)) != NMZ_OK ||
        (s = cu_add_bias(&g_be, (size_t)B * T, G, gates, b)) != NMZ_OK)
        return s;
    k_gru_seq_fwd<<<(unsigned)B, seq_threads(2 * H), (size_t)4 * H * sizeof(float), TS->stream>>>(T, H, h0, Wh, gates, y);
    return check("gru sequence");
}

static nmz_status cu_gru_backward(const nmz_backend *be, int64_t B, int64_t T, int64_t D, int64_t H, const float *x,
                                  const float *y, const float *h0, const float *gates, const float *Wx, const float *Wh,
                                  const float *dy, float *dWx, float *dWh, float *db, float *dx, float *dh_next,
                                  const nmz_seq_record *rec) {
    const int64_t G = 3 * H;
    float *WhT, *dA, *RH;
    nmz_status s;
    (void)be;
    if (G > 1024) return NMZ_ERR_UNSUPPORTED;
    DIMS_OR_DECLINE(B, T);
    if (!B || !T) return NMZ_OK;
    NEED(x && y && h0 && gates && Wx && Wh && dy && dWx && dWh && db && dh_next);
    if (!(WhT = transposed(Wh, H, G)) || !(dA = work(1, (size_t)B * T * G)) || !(RH = work(3, (size_t)B * T * H)))
        return nmz__op_failed();
    k_gru_seq_bwd<<<(unsigned)B, seq_threads(G), (size_t)G * sizeof(float), TS->stream>>>(T, H, y, h0, gates, dy, WhT, dA,
                                                                                         RH, dh_next, rec_of(rec));
    if ((s = check("gru sequence backward")) != NMZ_OK) return s;
    /* z and r saw h_{t−1}, the candidate r ⊙ h_{t−1}: two products for W_h */
    if ((s = seq_grads(B, T, D, H, G, x, y, h0, Wx, dA, dWx, dWh, db, dx, 2 * H)) != NMZ_OK) return s;
    return cu_gemm(&g_be, NMZ_MM_TRANS_A | NMZ_MM_ACCUMULATE, H, H, B * T, RH, H, dA + 2 * H, G, dWh + 2 * H, G);
}

static nmz_status cu_sgd_velocity(const nmz_backend *be, size_t n, float lr, float mu, int fresh, const float *gr,
                                  const float *v_prev, float *v_out) {
    (void)be;
    if (!n) return NMZ_OK;
    NEED(gr && v_prev && v_out);
    if (TS->capturing) k_sgd_dev<<<blocks_for(n), TPB, 0, TS->stream>>>(n, TS->gscal, mu, fresh, gr, v_prev, v_out);
    else k_sgd<<<blocks_for(n), TPB, 0, TS->stream>>>(n, lr, mu, fresh, gr, v_prev, v_out);
    return check("sgd");
}

static nmz_status cu_sgd_update(const nmz_backend *be, size_t n, float lr, float mu, int fresh, const float *gr, float *v,
                                float *w) {
    (void)be;
    if (!n) return NMZ_OK;
    NEED(gr && v && w);
    if (TS->capturing) k_sgd_update_dev<<<blocks_for(n), TPB, 0, TS->stream>>>(n, TS->gscal, mu, fresh, gr, v, w);
    else k_sgd_update<<<blocks_for(n), TPB, 0, TS->stream>>>(n, lr, mu, fresh, gr, v, w);
    return check("sgd");
}

static nmz_status cu_adam_update(const nmz_backend *be, size_t n, double lr, double b1, double b2, double eps,
                                 double bc1, double bc2, double decay, float *w, const float *gr, float *m, float *v) {
    (void)be;
    if (!n) return NMZ_OK;
    NEED(w && gr && m && v);
    if (TS->capturing) /* a graph's recording: the step's numbers come from graph_run */
        k_adam_dev<<<blocks_for(n), TPB, 0, TS->stream>>>(n, TS->gscal, (float)b1, (float)b2, (float)eps, (float)(1.0 - b1),
                                                      (float)(1.0 - b2), (float)decay, w, gr, m, v);
    else
        k_adam<<<blocks_for(n), TPB, 0, TS->stream>>>(n, (float)lr, (float)b1, (float)b2, (float)eps, (float)bc1, (float)bc2,
                                                      (float)(1.0 - b1), (float)(1.0 - b2), (float)decay, w, gr, m, v);
    return check("adam");
}

static nmz_status cu_adam_preview(const nmz_backend *be, size_t n, double lr, double b1, double b2, double eps,
                                  double bc1, double bc2, double decay, int fresh, const float *w, const float *gr,
                                  const float *m, const float *v, float *m_out, float *v_out, float *mhat, float *vhat,
                                  float *delta) {
    (void)be;
    if (!n) return NMZ_OK;
    NEED(w && gr && m && v && m_out && v_out && mhat && vhat && delta);
    k_adam_preview<<<blocks_for(n), TPB, 0, TS->stream>>>(n, lr, b1, b2, eps, bc1, bc2, decay, fresh, w, gr, m, v, m_out,
                                                        v_out, mhat, vhat, delta);
    return check("adam preview");
}

static nmz_status cu_sumsq(const nmz_backend *be, int k, float *const *x, const size_t *n, double *out) {
    double *slot;
    int i;
    (void)be;
    NEED(out);
    if (!(slot = scalar_slot(out))) return nmz__op_failed();
    if (cudaMemsetAsync(slot, 0, sizeof(double), TS->stream) != cudaSuccess) return check("clip");
    for (i = 0; i < k; i++) { /* one tensor after the other, in order */
        unsigned nb = blocks_for(n[i]);
        double *part;
        if (!n[i]) continue;
        NEED(x[i]);
        if (!(part = (double *)scratch((size_t)nb * sizeof(double)))) return nmz__op_failed();
        k_sumsq<<<nb, TPB, 0, TS->stream>>>(n[i], x[i], part);
        k_sum_partials<<<1, 1, 0, TS->stream>>>(part, (int)nb, 1.0, slot, 1);
    }
    return scalar_send();
}

static nmz_status cu_scale(const nmz_backend *be, int k, float *const *x, const size_t *n, double f) {
    int i;
    (void)be;
    for (i = 0; i < k; i++) {
        if (!n[i]) continue;
        NEED(x[i]);
        k_scale<<<blocks_for(n[i]), TPB, 0, TS->stream>>>(n[i], f, x[i]);
    }
    return check("scale");
}

static nmz_status cu_norm_apply(const nmz_backend *be, size_t n, size_t per, size_t div, int64_t groups,
                                const float *offset, const float *scale, float *x, int grad) {
    (void)be;
    DIMS("normalization", groups);
    if (!n || !per) return NMZ_OK;
    NEED(offset && scale && x);
    k_norm<<<blocks_for(n), TPB, 0, TS->stream>>>(n, per, div, groups, offset, scale, x, grad);
    return check("normalization");
}

static nmz_status cu_gather_rows(const nmz_backend *be, int64_t rows, size_t width, const int64_t *idx, const float *src,
                                 float *dst) {
    (void)be;
    if (rows <= 0 || !width) return NMZ_OK;
    NEED(idx && src && dst);
    k_gather<<<blocks_for((size_t)rows * width), TPB, 0, TS->stream>>>((size_t)rows, width, idx, src, dst);
    return check("gather");
}

static nmz_status cu_window_rows(const nmz_backend *be, const nmz_window_src *w, int64_t rows, const int64_t *idx,
                                 int64_t first, float *out) {
    (void)be;
    if (rows <= 0 || !w || w->window <= 0 || w->inputs <= 0) return NMZ_OK;
    NEED(w->in && w->mode && w->starts && w->off && w->mul && out);
    DIMS("windows", w->window, w->inputs);
    k_windows<<<blocks_for((size_t)rows * (size_t)w->window * (size_t)w->inputs), TPB, 0, TS->stream>>>(
        *w, (size_t)rows, idx, first, out);
    return check("windows");
}

static nmz_status cu_onehot(const nmz_backend *be, size_t n, int64_t V, const float *ids, float *out) {
    (void)be;
    DIMS("one-hot", V);
    if (!n) return NMZ_OK;
    NEED(ids && out);
    if (cudaMemsetAsync(out, 0, n * (size_t)V * sizeof(float), TS->stream) != cudaSuccess) return check("one-hot");
    k_onehot<<<blocks_for(n), TPB, 0, TS->stream>>>(n, V, ids, out);
    return check("one-hot");
}

static nmz_status cu_count_correct(const nmz_backend *be, int mode, size_t rows, int64_t cols, const float *y,
                                   const float *t, double *out) {
    unsigned nb = blocks_for(rows);
    double *part, *ok, *slot;
    (void)be;
    DIMS("accuracy", cols);
    NEED(y && t && out);
    if (!rows) {
        *out = 0;
        return NMZ_OK;
    }
    if (!(part = (double *)scratch((size_t)nb * sizeof(double) + rows * sizeof(double)))) return nmz__op_failed();
    ok = part + nb;
    k_correct<<<warps_blocks(rows), TPB, 0, TS->stream>>>(mode, rows, cols, y, t, ok);
    k_sum_rows<<<nb, TPB, 0, TS->stream>>>(rows, ok, part);
    if (!(slot = scalar_slot(out))) return nmz__op_failed();
    k_sum_partials<<<1, 1, 0, TS->stream>>>(part, (int)nb, 1.0, slot, 0);
    return scalar_send();
}

/* ============================================================ lifecycle */

__global__ void k_probe(int *p) { *p = 42; }

static void *load_lib(const char *name) { return nmz__cuda_lib_open(name); }

static void *symbol(void *lib, const char *name) { return nmz__cuda_lib_symbol(lib, name); }

static const char *cublas_lib(void) {
    static char name[32];
    return nmz__cuda_lib_file("cublas", CUBLAS_VER_MAJOR, name, sizeof name);
}
#define CUBLAS_LIB cublas_lib()

/* ---------------------------------------------------- cuDNN */

/* cuDNN, loaded once per process when the "cudnn" driver first asks for it (or show device does) */
static struct {
    int tried, ok;
    void *lib;
    size_t version;
    char *reason; /* why it cannot be used, whole (2.3.0; cut at 192 bytes before): malloc'd, or a text of the module's */
    pd_create create;
    pd_destroy destroy;
    pd_set_stream set_stream;
    pd_error err;
    pd_new new_tensor, new_filter, new_conv;
    pd_free free_tensor, free_filter, free_conv;
    pd_tensor4d tensor4d;
    pd_filter4d filter4d;
    pd_conv2d conv2d;
    pd_math math;
    pd_fwd_algos fwd_algos;
    pd_bwd_data_algos data_algos;
    pd_bwd_filter_algos filter_algos;
    pd_fwd fwd;
    pd_bwd_data bwd_data;
    pd_bwd_filter bwd_filter;
    pd_bwd_bias bwd_bias;
    pd_add add;
} g_dnn;
static std::mutex d_mu;
static std::atomic<long long> g_dnn_calls(0); /* convolution calls cuDNN computed (64 bits everywhere) */
extern "C" int nmz__gpu_driver(void);
extern "C" size_t nmz__cudnn_path(char *buf, size_t n);
extern "C" void *nmz__cuda_lib_open_in(const char *dir, const char *file);

static char g_dnn_oom[] = "out of memory";

/* g_dnn.reason = the text, whole (malloc'd; "out of memory" when there is none for it); d_mu held */
static void dnn_why(const char *fmt, ...) {
    va_list ap;
    int len;
    char *t = NULL;
    va_start(ap, fmt);
    len = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    if (len >= 0 && (t = (char *)malloc((size_t)len + 1)) != NULL) {
        va_start(ap, fmt);
        vsnprintf(t, (size_t)len + 1, fmt, ap);
        va_end(ap);
    }
    if (g_dnn.reason != g_dnn_oom) free(g_dnn.reason);
    g_dnn.reason = t ? t : g_dnn_oom;
}

/* the most workspace an algorithm may take of fr bytes free: NMZ_CUDNN_WORKSPACE_MB (MiB, 0 or more), else 256 MiB;
 * at most a quarter of fr (the memory check, the only other bound) */
static size_t dnn_ws_max(size_t fr) {
    const char *env = getenv("NMZ_CUDNN_WORKSPACE_MB");
    double mb = env && env[0] ? atof(env) : -1.0;
    size_t most = mb >= 0.0 && mb * 1048576.0 < (double)SIZE_MAX ? (size_t)(mb * 1048576.0) : DNN_WS_DEFAULT;
    return fr / 4 < most ? fr / 4 : most;
}

/* 1 = cuDNN is loaded and usable; else g_dnn.reason says why */
static int dnn_load(void) {
    std::lock_guard<std::mutex> lock(d_mu);
    char file[64], *dir; /* (file: "cudnn" and a major version's digits, as nmz__cuda_lib_file names it) */
    size_t dn;
    if (g_dnn.tried) return g_dnn.ok;
    g_dnn.tried = 1;
    dn = nmz__cudnn_path(NULL, 0); /* the directory, any length */
    if (!(dir = (char *)malloc(dn + 1))) {
        dnn_why("out of memory");
        return 0;
    }
    nmz__cudnn_path(dir, dn + 1);
    nmz__cuda_lib_file("cudnn", DNN_MAJOR, file, sizeof file);
    if (!(g_dnn.lib = nmz__cuda_lib_open_in(dir, file))) {
        dnn_why("%s was not found%s%s (install cuDNN %d for CUDA %d, or name its directory: NMZ_CUDNN_PATH)", file,
                dir[0] ? " in " : " on the system's search path", dir, DNN_MAJOR, CUBLAS_VER_MAJOR);
        free(dir);
        return 0;
    }
    free(dir);
#define SYM(field, type, name) (g_dnn.field = (type)nmz__cuda_lib_symbol(g_dnn.lib, name)) != NULL
    if (!(SYM(create, pd_create, "cudnnCreate") && SYM(destroy, pd_destroy, "cudnnDestroy") &&
          SYM(set_stream, pd_set_stream, "cudnnSetStream") && SYM(err, pd_error, "cudnnGetErrorString") &&
          SYM(new_tensor, pd_new, "cudnnCreateTensorDescriptor") && SYM(new_filter, pd_new, "cudnnCreateFilterDescriptor") &&
          SYM(new_conv, pd_new, "cudnnCreateConvolutionDescriptor") &&
          SYM(free_tensor, pd_free, "cudnnDestroyTensorDescriptor") &&
          SYM(free_filter, pd_free, "cudnnDestroyFilterDescriptor") &&
          SYM(free_conv, pd_free, "cudnnDestroyConvolutionDescriptor") &&
          SYM(tensor4d, pd_tensor4d, "cudnnSetTensor4dDescriptor") &&
          SYM(filter4d, pd_filter4d, "cudnnSetFilter4dDescriptor") &&
          SYM(conv2d, pd_conv2d, "cudnnSetConvolution2dDescriptor") && SYM(math, pd_math, "cudnnSetConvolutionMathType") &&
          SYM(fwd_algos, pd_fwd_algos, "cudnnGetConvolutionForwardAlgorithm_v7") &&
          SYM(data_algos, pd_bwd_data_algos, "cudnnGetConvolutionBackwardDataAlgorithm_v7") &&
          SYM(filter_algos, pd_bwd_filter_algos, "cudnnGetConvolutionBackwardFilterAlgorithm_v7") &&
          SYM(fwd, pd_fwd, "cudnnConvolutionForward") && SYM(bwd_data, pd_bwd_data, "cudnnConvolutionBackwardData") &&
          SYM(bwd_filter, pd_bwd_filter, "cudnnConvolutionBackwardFilter") &&
          SYM(bwd_bias, pd_bwd_bias, "cudnnConvolutionBackwardBias") && SYM(add, pd_add, "cudnnAddTensor"))) {
        dnn_why("%s lacks the convolution functions of cuDNN %d (another major version?)", file, DNN_MAJOR);
        return 0;
    }
#undef SYM
    {
        pd_version ver = (pd_version)nmz__cuda_lib_symbol(g_dnn.lib, "cudnnGetVersion");
        g_dnn.version = ver ? ver() : 0;
        if (g_dnn.version / 10000 != DNN_MAJOR) {
            dnn_why("%s is cuDNN %zu.%zu, not %d", file, g_dnn.version / 10000, g_dnn.version % 10000 / 100, DNN_MAJOR);
            return 0;
        }
    }
    g_dnn.ok = 1;
    return 1;
}

static nmz_status dnn_fail(const char *what, cudnnStatus_t st) {
    return nmz_backend_error(NMZ_ERR_STATE, "cuDNN: %s failed: %s", what, g_dnn.err ? g_dnn.err(st) : "?");
}

/* this thread's cuDNN handle, on its stream (NULL: cuDNN cannot start here) */
static cudnnHandle_t dnn_handle(cu_thread *t) {
    if (!t->dnn && t->stream) {
        cudnnHandle_t h = NULL;
        if (g_dnn.create(&h) != DNN_OK || g_dnn.set_stream(h, t->stream) != DNN_OK) {
            if (h) g_dnn.destroy(h);
            (void)cudaGetLastError();
            return NULL;
        }
        t->dnn = h;
    }
    return t->dnn;
}

static void dnn_conv_free(dnn_conv *c) {
    if (c->x) g_dnn.free_tensor(c->x);
    if (c->y) g_dnn.free_tensor(c->y);
    if (c->b) g_dnn.free_tensor(c->b);
    if (c->w) g_dnn.free_filter(c->w);
    if (c->c) g_dnn.free_conv(c->c);
    memset(c, 0, sizeof *c);
}

/* a state's cuDNN objects go (teardown: its stream is idle) */
static void dnn_thread_free(cu_thread *t) {
    int i;
    for (i = 0; i < t->n_convs; i++) dnn_conv_free(&t->convs[i]);
    free(t->convs);
    t->convs = NULL;
    t->n_convs = 0;
    if (t->dnn) g_dnn.destroy(t->dnn);
    t->dnn = NULL;
    if (t->dnn_ws) cu_release(&g_be, t->dnn_ws);
    t->dnn_ws = NULL;
    t->dnn_ws_cap = 0;
}

/* a deterministic algorithm whose workspace fits (cuDNN's heuristics rank them; -1: none) */
static int dnn_pick(const dnn_perf *p, int n, size_t ws_max, size_t *ws) {
    int i;
    for (i = 0; i < n; i++)
        if (p[i].status == DNN_OK && p[i].determinism == DNN_DETERMINISTIC && p[i].memory <= ws_max) {
            *ws = p[i].memory;
            return p[i].algo;
        }
    return -1;
}

/* a shape's descriptors and algorithms, made on its first use in this thread (NULL: cuDNN cannot) */
static dnn_conv *dnn_entry(cu_thread *t, const nmz_conv_shape *s) {
    static std::atomic<unsigned long long> tick(0);
    dnn_conv *c = NULL;
    dnn_perf p[16];
    int i, n = 0;
    size_t fr = 0, tot = 0, ws_max;
    if (!t->convs && !(t->convs = (dnn_conv *)calloc(DNN_CACHE, sizeof *t->convs))) return NULL;
    for (i = 0; i < t->n_convs; i++)
        if (!memcmp(&t->convs[i].s, s, sizeof *s)) {
            t->convs[i].used = ++tick;
            return &t->convs[i];
        }
    if (t->n_convs < DNN_CACHE) c = &t->convs[t->n_convs++];
    else { /* the least recently used shape makes room */
        c = &t->convs[0];
        for (i = 1; i < DNN_CACHE; i++)
            if (t->convs[i].used < c->used) c = &t->convs[i];
        dnn_conv_free(c);
    }
    c->s = *s;
    c->used = ++tick;
    c->fwd = c->bwd_data = c->bwd_filter = -1;
    if (g_dnn.new_tensor((void **)&c->x) != DNN_OK || g_dnn.new_tensor((void **)&c->y) != DNN_OK ||
        g_dnn.new_tensor((void **)&c->b) != DNN_OK || g_dnn.new_filter((void **)&c->w) != DNN_OK ||
        g_dnn.new_conv((void **)&c->c) != DNN_OK || g_dnn.tensor4d(c->x, DNN_NCHW, DNN_FLOAT, s->B, s->C, s->H, s->W) != DNN_OK ||
        g_dnn.tensor4d(c->y, DNN_NCHW, DNN_FLOAT, s->B, s->F, s->OH, s->OW) != DNN_OK ||
        g_dnn.tensor4d(c->b, DNN_NCHW, DNN_FLOAT, 1, s->F, 1, 1) != DNN_OK ||
        g_dnn.filter4d(c->w, DNN_FLOAT, DNN_NCHW, s->F, s->C, s->kh, s->kw) != DNN_OK ||
        g_dnn.conv2d(c->c, s->pad, s->pad, s->stride, s->stride, 1, 1, DNN_CROSS_CORRELATION, DNN_FLOAT) != DNN_OK ||
        g_dnn.math(c->c, DNN_FMA_MATH) != DNN_OK)
        return c; /* every algorithm -1: the native code runs this shape */
    cudaMemGetInfo(&fr, &tot);
    ws_max = dnn_ws_max(fr);
    if (g_dnn.fwd_algos(t->dnn, c->x, c->w, c->c, c->y, 16, &n, p) == DNN_OK) c->fwd = dnn_pick(p, n, ws_max, &c->ws_fwd);
    if (g_dnn.data_algos(t->dnn, c->w, c->y, c->c, c->x, 16, &n, p) == DNN_OK)
        c->bwd_data = dnn_pick(p, n, ws_max, &c->ws_data);
    if (g_dnn.filter_algos(t->dnn, c->x, c->y, c->c, c->w, 16, &n, p) == DNN_OK)
        c->bwd_filter = dnn_pick(p, n, ws_max, &c->ws_filter);
    return c;
}

/* this thread's cuDNN workspace, at least bytes (grow only; counted and under the cap) */
static void *dnn_workspace(cu_thread *t, size_t bytes) {
    if (bytes <= t->dnn_ws_cap) return t->dnn_ws;
    if (t->dnn_ws) {
        cudaStreamSynchronize(t->stream); /* the last call that used it */
        cu_release(&g_be, t->dnn_ws);
    }
    t->dnn_ws_cap = 0;
    if (!(t->dnn_ws = cu_alloc(&g_be, bytes))) return NULL;
    t->dnn_ws_cap = bytes;
    return t->dnn_ws;
}

/* a · b, or INT_MAX + 1 past an int (a, b in 0 … INT_MAX + 1) */
static int64_t dnn_mul(int64_t a, int64_t b) { return a && b > INT_MAX / a ? (int64_t)INT_MAX + 1 : a * b; }

/* cuDNN takes a tensor's dimensions and its element count in ints: the samples it computes at once (the batch, or
 * parts of it whose tensors fit); 0: a field or one sample alone does not fit, and cuDNN declines the shape */
static int64_t dnn_chunk(const nmz_conv_shape *s) {
    const int64_t f[] = {s->B, s->C, s->H, s->W, s->F, s->kh, s->kw, s->stride, s->pad, s->OH, s->OW};
    int64_t xs, ys;
    for (size_t i = 0; i < sizeof f / sizeof f[0]; i++)
        if (f[i] < 0 || (i > 0 && f[i] > INT_MAX)) return 0;
    xs = dnn_mul(dnn_mul(s->C, s->H), s->W), ys = dnn_mul(dnn_mul(s->F, s->OH), s->OW);
    if (xs > INT_MAX || ys > INT_MAX || dnn_mul(dnn_mul(s->F, s->C), dnn_mul(s->kh, s->kw)) > INT_MAX) return 0;
    xs = xs > ys ? xs : ys;
    return xs && s->B > INT_MAX / xs ? INT_MAX / xs : s->B;
}

/* the convolution and its gradients by cuDNN when the thread's driver is "cudnn" and cuDNN has a
 * deterministic algorithm for the shape; otherwise NMZ_ERR_UNSUPPORTED before anything is touched,
 * and conv2d composes the native ops (im2col, cuBLAS). A batch whose tensors do not fit cuDNN's ints runs in
 * parts of *chunk samples: *c the parts' shape, *cr the last part's when it is smaller (else NULL) */
static cu_thread *dnn_ready(const nmz_conv_shape *s, dnn_conv **c, dnn_conv **cr, int64_t *chunk) {
    cu_thread *t;
    nmz_conv_shape p = *s;
    if (nmz__gpu_driver() != NMZ_GPU_CUDNN || !dnn_load() || !(*chunk = dnn_chunk(s))) return NULL;
    t = TS;
    p.B = *chunk;
    if (!t->stream || !dnn_handle(t) || !(*c = dnn_entry(t, &p))) return NULL;
    *cr = NULL;
    if (s->B % *chunk) { /* (the entry just used is the newest: this one does not replace it) */
        p.B = s->B % *chunk;
        if (!(*cr = dnn_entry(t, &p))) return NULL;
    }
    return t;
}

/* the workspace of a backward call (with the input's gradient: data) */
static size_t dnn_bwd_ws(const dnn_conv *c, int data) {
    return c->ws_filter > (data ? c->ws_data : 0) ? c->ws_filter : (data ? c->ws_data : 0);
}

static nmz_status cu_conv_fwd(const nmz_backend *be, const nmz_conv_shape *s, int naive, const float *x, const float *W,
                              const float *b, float *y, float *col) {
    const float one = 1.0f, zero = 0.0f;
    dnn_conv *c = NULL, *cr = NULL;
    int64_t chunk = 0;
    cu_thread *t = dnn_ready(s, &c, &cr, &chunk);
    size_t need, xs, ys;
    void *ws = NULL;
    cudnnStatus_t st;
    (void)be, (void)naive, (void)col;
    if (!t || c->fwd < 0 || (cr && cr->fwd < 0)) return NMZ_ERR_UNSUPPORTED;
    need = cr && cr->ws_fwd > c->ws_fwd ? cr->ws_fwd : c->ws_fwd;
    if (need && !(ws = dnn_workspace(t, need))) return NMZ_ERR_UNSUPPORTED;
    xs = (size_t)(s->C * s->H * s->W), ys = (size_t)(s->F * s->OH * s->OW); /* a sample's (they fit an int) */
    for (int64_t b0 = 0; b0 < s->B; b0 += chunk) {
        const dnn_conv *e = s->B - b0 < chunk ? cr : c;
        float *yb = y + (size_t)b0 * ys;
        if ((st = g_dnn.fwd(t->dnn, &one, e->x, x + (size_t)b0 * xs, e->w, W, e->c, e->fwd, ws, e->ws_fwd, &zero, e->y,
                            yb)) != DNN_OK)
            return dnn_fail("cudnnConvolutionForward", st);
        if ((st = g_dnn.add(t->dnn, &one, e->b, b, &one, e->y, yb)) != DNN_OK)
            return dnn_fail("cudnnAddTensor (the bias)", st);
    }
    g_dnn_calls++;
    return check("conv2d forward (cuDNN)");
}

/* db += Σ dy, dW += the filters' gradient, dx = the input's (when asked) */
static nmz_status cu_conv_bwd(const nmz_backend *be, const nmz_conv_shape *s, int naive, const float *x, const float *W,
                              const float *dy, float *dW, float *db, float *dx, double *acc, float *col, float *dcol) {
    const float one = 1.0f, zero = 0.0f;
    dnn_conv *c = NULL, *cr = NULL;
    int64_t chunk = 0;
    cu_thread *t = dnn_ready(s, &c, &cr, &chunk);
    size_t need, xs, ys;
    void *ws = NULL;
    cudnnStatus_t st;
    (void)be, (void)naive, (void)acc, (void)col, (void)dcol;
    if (!t || c->bwd_filter < 0 || (dx && c->bwd_data < 0) || (cr && (cr->bwd_filter < 0 || (dx && cr->bwd_data < 0))))
        return NMZ_ERR_UNSUPPORTED;
    need = dnn_bwd_ws(c, dx != NULL);
    if (cr && dnn_bwd_ws(cr, dx != NULL) > need) need = dnn_bwd_ws(cr, dx != NULL);
    if (need && !(ws = dnn_workspace(t, need))) return NMZ_ERR_UNSUPPORTED;
    xs = (size_t)(s->C * s->H * s->W), ys = (size_t)(s->F * s->OH * s->OW); /* a sample's (they fit an int) */
    for (int64_t b0 = 0; b0 < s->B; b0 += chunk) { /* db and dW add each part's sums */
        const dnn_conv *e = s->B - b0 < chunk ? cr : c;
        const float *xb = x + (size_t)b0 * xs, *dyb = dy + (size_t)b0 * ys;
        if ((st = g_dnn.bwd_bias(t->dnn, &one, e->y, dyb, &one, e->b, db)) != DNN_OK)
            return dnn_fail("cudnnConvolutionBackwardBias", st);
        if ((st = g_dnn.bwd_filter(t->dnn, &one, e->x, xb, e->y, dyb, e->c, e->bwd_filter, ws, e->ws_filter, &one, e->w,
                                   dW)) != DNN_OK)
            return dnn_fail("cudnnConvolutionBackwardFilter", st);
        if (dx && (st = g_dnn.bwd_data(t->dnn, &one, e->w, W, e->y, dyb, e->c, e->bwd_data, ws, e->ws_data, &zero, e->x,
                                       dx + (size_t)b0 * xs)) != DNN_OK)
            return dnn_fail("cudnnConvolutionBackwardData", st);
    }
    g_dnn_calls++;
    return check("conv2d backward (cuDNN)");
}

/* ------------------------------------------- graphs of a step */

/* a recorded graph and the scalars its ops return (their slots are the recording's) */
struct cu_graph {
    cudaGraphExec_t exec;
    int n_pending;
    double *pend_dst[MAX_PENDING];
};
static std::atomic<long long> g_graph_runs(0); /* steps run as graphs (the device info's graph_runs; 64 bits everywhere) */

/* what graph_run and the recorded optimizer ops use: the step numbers' block on the device (zeroed: the stop
 * off) and the ring of host blocks with their events, made the first time. 0 = they could not be made */
static int graph_state(cu_thread *t) {
    int i;
    if (!t->stream) return 0;
    if (!t->gscal) {
        if (!(t->gscal = (float *)cu_alloc(&g_be, 4 * sizeof(float)))) return 0;
        if (cudaMemsetAsync(t->gscal, 0, 4 * sizeof(float), t->stream) != cudaSuccess) {
            (void)cudaGetLastError();
            cu_release(&g_be, t->gscal);
            t->gscal = NULL;
            return 0;
        }
    }
    if (!t->gscal_h) {
        for (i = 0; i < GSCAL_RING; i++)
            if (!t->gscal_ev[i] && cudaEventCreateWithFlags(&t->gscal_ev[i], cudaEventDisableTiming) != cudaSuccess) {
                (void)cudaGetLastError();
                t->gscal_ev[i] = NULL; /* those made are kept: the teardown destroys them */
                return 0;
            }
        if (cudaMallocHost((void **)&t->gscal_h, GSCAL_RING * 4 * sizeof(float)) != cudaSuccess) {
            (void)cudaGetLastError();
            t->gscal_h = NULL;
            return 0;
        }
        t->gscal_next = 0;
    }
    return 1;
}

static nmz_status cu_graph_begin(const nmz_backend *be) {
    cu_thread *t = TS;
    (void)be;
    if (!t->stream || t->capturing) return NMZ_ERR_UNSUPPORTED;
    if (t->n_pending && cu_sync(&g_be) != NMZ_OK) return NMZ_ERR_UNSUPPORTED; /* the slots start at 0 in a graph */
    if (!graph_state(t)) return NMZ_ERR_UNSUPPORTED;
    /* relaxed: an op that allocates (it should not, after a warm step) does not break the recording */
    if (cudaStreamBeginCapture(t->stream, cudaStreamCaptureModeRelaxed) != cudaSuccess) {
        (void)cudaGetLastError();
        return NMZ_ERR_UNSUPPORTED;
    }
    t->capturing = 1;
    t->capture_unsafe = 0;
    return NMZ_OK;
}

static nmz_status cu_graph_end(const nmz_backend *be, void **out) {
    cu_thread *t = TS;
    cudaGraph_t gr = NULL;
    cudaGraphExec_t ex = NULL;
    cudaError_t e;
    cu_graph *cg;
    (void)be;
    *out = NULL;
    if (!t->capturing) return NMZ_ERR_UNSUPPORTED;
    t->capturing = 0;
    e = cudaStreamEndCapture(t->stream, &gr);
    if (e == cudaSuccess && gr && !t->capture_unsafe) e = cudaGraphInstantiate(&ex, gr, 0);
    if (gr) cudaGraphDestroy(gr);
    if (e != cudaSuccess || !ex || !(cg = new (std::nothrow) cu_graph)) {
        (void)cudaGetLastError();
        if (ex) cudaGraphExecDestroy(ex);
        t->n_pending = 0; /* what the recording queued never ran */
        return NMZ_ERR_UNSUPPORTED;
    }
    cg->exec = ex;
    cg->n_pending = t->n_pending;
    memcpy(cg->pend_dst, t->pend_dst, sizeof cg->pend_dst);
    t->n_pending = 0;
    *out = cg;
    return NMZ_OK;
}

static nmz_status cu_graph_run(const nmz_backend *be, void *gp, const float *sc, int n_sc) {
    cu_thread *t = TS;
    cu_graph *cg = (cu_graph *)gp;
    nmz_status s;
    int i;
    (void)be;
    if (!cg || !t->stream) return nmz_backend_error(NMZ_ERR_STATE, "CUDA: no graph to run");
    if (t->n_pending && (s = cu_sync(&g_be)) != NMZ_OK) return s; /* its scalars use the slots from 0 */
    if (n_sc > 0) { /* into the next block of the ring: the run before may not have read its own yet */
        float *h;
        int b = t->gscal_next;
        if (n_sc > 3 || !t->gscal || !t->gscal_h) return nmz_backend_error(NMZ_ERR_STATE, "CUDA: graph scalars");
        if (cudaEventSynchronize(t->gscal_ev[b]) != cudaSuccess) /* the block's last copy (long done, as a rule) */
            return cuda_fail(cudaGetLastError(), "the graph's step numbers");
        h = t->gscal_h + 4 * b;
        memcpy(h, sc, (size_t)n_sc * sizeof(float));
        if (cudaMemcpyAsync(t->gscal, h, (size_t)n_sc * sizeof(float), cudaMemcpyHostToDevice, t->stream) != cudaSuccess ||
            cudaEventRecord(t->gscal_ev[b], t->stream) != cudaSuccess)
            return cuda_fail(cudaGetLastError(), "the graph's step numbers");
        t->gscal_next = (b + 1) % GSCAL_RING;
    }
    if (cudaGraphLaunch(cg->exec, t->stream) != cudaSuccess) return cuda_fail(cudaGetLastError(), "a graph");
    for (i = 0; i < cg->n_pending; i++) t->pend_dst[i] = cg->pend_dst[i];
    t->n_pending = cg->n_pending;
    g_graph_runs++;
    return NMZ_OK;
}

/* the pending scalar last queued for dst, or -1 */
static int pending_of(const cu_thread *t, const double *dst) {
    int i;
    for (i = t->n_pending - 1; i >= 0 && t->pend_dst[i] != dst; i--) {
    }
    return i;
}

/* that scalar no longer goes to the host: the last one queued leaves the queue (a run of a graph that kept it
 * leaves nothing for the host), an earlier one goes to the sink */
static void pending_drop(cu_thread *t, int i) {
    if (i == t->n_pending - 1) t->n_pending--;
    else t->pend_dst[i] = &t->sink;
}

static nmz_status cu_keep_begin(const nmz_backend *be, size_t n) {
    cu_thread *t = TS;
    (void)be;
    if (t->capturing || !t->stream) return nmz_backend_error(NMZ_ERR_STATE, "CUDA: keep_begin while recording");
    if (n < 1) n = 1;
    if (n > t->kept_cap) {
        if (t->kept) cu_release(&g_be, t->kept);
        t->kept_cap = 0;
        if (!(t->kept = (double *)cu_alloc(&g_be, n * sizeof(double)))) return nmz__op_failed();
        t->kept_cap = n;
    }
    if (!t->kcount && !(t->kcount = (int *)cu_alloc(&g_be, sizeof(int)))) return nmz__op_failed();
    if (cudaMemsetAsync(t->kcount, 0, sizeof(int), t->stream) != cudaSuccess) return cuda_fail(cudaGetLastError(), "keep_begin");
    return NMZ_OK;
}

static nmz_status cu_keep(const nmz_backend *be, double *dst) {
    cu_thread *t = TS;
    int i = pending_of(t, dst);
    (void)be;
    if (i < 0 || !t->kept || !t->kcount) {
        if (t->capturing) t->capture_unsafe = 1;
        return nmz_backend_error(NMZ_ERR_STATE, "CUDA: keep: %s", i < 0 ? "no scalar was queued for that place" : "no keep_begin");
    }
    k_keep<<<1, 1, 0, t->stream>>>(t->dscal + i, t->kept, t->kcount, (int)(t->kept_cap < 0x7fffffff ? t->kept_cap : 0x7fffffff));
    pending_drop(t, i);
    return check("keep");
}

static nmz_status cu_keep_end(const nmz_backend *be, double *out, size_t n) {
    cu_thread *t = TS;
    (void)be;
    if (t->capturing || n > t->kept_cap) return nmz_backend_error(NMZ_ERR_STATE, "CUDA: keep_end of %zu", n);
    if (!n) return cu_sync(&g_be);
    if (cudaMemcpyAsync(out, t->kept, n * sizeof(double), cudaMemcpyDeviceToHost, t->stream) != cudaSuccess)
        return cuda_fail(cudaGetLastError(), "copy the kept results to the host");
    return cu_sync(&g_be);
}

/* the step ring, its count and its events, made the first time */
static nmz_status step_ready(cu_thread *t) {
    int i;
    if (t->sring) return NMZ_OK;
    if (!graph_state(t)) return nmz_backend_error(NMZ_ERR_STATE, "CUDA: no graph state for the step checks");
    if (!t->scount && !(t->scount = (int *)cu_alloc(&g_be, sizeof(int)))) return nmz__op_failed();
    for (i = 0; i < NMZ_STEP_RING; i++)
        if (!t->sev[i] && cudaEventCreateWithFlags(&t->sev[i], cudaEventDisableTiming) != cudaSuccess) {
            t->sev[i] = NULL;
            return cuda_fail(cudaGetLastError(), "the step checks' events");
        }
    if (cudaHostAlloc((void **)&t->sring, NMZ_STEP_RING * sizeof(double), cudaHostAllocMapped) != cudaSuccess) {
        t->sring = NULL;
        return cuda_fail(cudaGetLastError(), "the step checks' ring");
    }
    if (cudaHostGetDevicePointer((void **)&t->sring_d, t->sring, 0) != cudaSuccess) {
        (void)cudaGetLastError();
        cudaFreeHost(t->sring);
        t->sring = t->sring_d = NULL;
        return nmz_backend_error(NMZ_ERR_UNSUPPORTED, "CUDA: no device address for the step checks' ring");
    }
    return NMZ_OK;
}

static nmz_status cu_step_reset(const nmz_backend *be) {
    cu_thread *t = TS;
    nmz_status s;
    int i;
    (void)be;
    if (t->capturing) return nmz_backend_error(NMZ_ERR_STATE, "CUDA: step_reset while recording");
    if ((s = step_ready(t)) != NMZ_OK) return s;
    if (cudaMemsetAsync(t->scount, 0, sizeof(int), t->stream) != cudaSuccess ||
        cudaMemsetAsync(t->gscal + 3, 0, sizeof(float), t->stream) != cudaSuccess)
        return cuda_fail(cudaGetLastError(), "step_reset");
    for (i = 0; i < NMZ_STEP_RING; i++) t->smark[i] = 0;
    return NMZ_OK;
}

static nmz_status cu_step_check(const nmz_backend *be, double *dst) {
    cu_thread *t = TS;
    int i;
    (void)be;
    if (!t->capturing) return nmz_backend_error(NMZ_ERR_STATE, "CUDA: step_check outside a recording");
    if (!t->sring || !t->gscal) { /* step_reset made them: without it no check */
        t->capture_unsafe = 1;
        return nmz_backend_error(NMZ_ERR_STATE, "CUDA: step_check before step_reset");
    }
    if ((i = pending_of(t, dst)) < 0) {
        t->capture_unsafe = 1;
        return nmz_backend_error(NMZ_ERR_STATE, "CUDA: step_check: no scalar was queued for that place");
    }
    k_step_check<<<1, 1, 0, t->stream>>>(t->dscal + i, t->sring_d, t->scount, t->gscal + 3);
    pending_drop(t, i);
    return check("step_check");
}

static nmz_status cu_step_mark(const nmz_backend *be, int64_t k) {
    cu_thread *t = TS;
    int slot = (int)(k % NMZ_STEP_RING);
    (void)be;
    if (t->capturing || !t->sring || k < 0)
        return nmz_backend_error(NMZ_ERR_STATE, "CUDA: step_mark %lld", (long long)k);
    if (cudaEventRecord(t->sev[slot], t->stream) != cudaSuccess) return cuda_fail(cudaGetLastError(), "step_mark");
    t->smark[slot] = k + 1;
    return NMZ_OK;
}

static nmz_status cu_step_wait(const nmz_backend *be, int64_t k, double *value) {
    cu_thread *t = TS;
    int slot = (int)(k % NMZ_STEP_RING);
    (void)be;
    if (t->capturing || !t->sring || k < 0 || t->smark[slot] != k + 1)
        return nmz_backend_error(NMZ_ERR_STATE, "CUDA: step_wait: check %lld is not marked", (long long)k);
    if (cudaEventSynchronize(t->sev[slot]) != cudaSuccess) return cuda_fail(cudaGetLastError(), "a kernel failed");
    if (value) *value = ((volatile double *)t->sring)[slot];
    return NMZ_OK;
}

static void cu_graph_free(const nmz_backend *be, void *gp) {
    cu_graph *cg = (cu_graph *)gp;
    (void)be;
    if (!cg) return;
    cudaGraphExecDestroy(cg->exec);
    delete cg;
}

/* a reason of reasons.c's (malloc'd, NULL: no memory) as init's error (NMZ_BACKEND_ABI 18: whole) */
static nmz_status init_why(char *why) {
    nmz_status s = nmz_backend_error(NMZ_ERR_UNSUPPORTED, "%s", why ? why : "out of memory");
    free(why);
    return s;
}

static nmz_status cu_init(const nmz_backend *be) {
    int count = 0, *probe = NULL, got = 0, runtime = 0, driver = 0;
    cudaError_t e;
    pf_get_version get_version;
    cublasHandle_t h = NULL;
    (void)be;
    if (g.ready) return NMZ_OK;
    /* the runtime linked in: its version without asking the driver (on Windows the call gives 0 when there
     * is no driver, and the reason then asked for "CUDA 0") */
    if (cudaRuntimeGetVersion(&runtime) != cudaSuccess || runtime <= 0) runtime = CUDART_VERSION;
    (void)cudaGetLastError();
    cudaDriverGetVersion(&driver);
    e = cudaGetDeviceCount(&count);
    if (e != cudaSuccess || count == 0) {
        (void)cudaGetLastError();
        if (e == cudaErrorInsufficientDriver) /* none, or one older than the runtime's major version */
            return init_why(nmz__cuda_why_driver(driver, runtime));
        if (e == cudaErrorNoDevice || count == 0) return nmz_backend_error(NMZ_ERR_UNSUPPORTED, NMZ_CUDA_WHY_NO_DEVICE);
        return nmz_backend_error(NMZ_ERR_UNSUPPORTED, "%s", cudaGetErrorString(e));
    }
    g.dev = 0;
    if ((e = cudaSetDevice(g.dev)) != cudaSuccess || (e = cudaGetDeviceProperties(&g.prop, g.dev)) != cudaSuccess) {
        (void)cudaGetLastError();
        return nmz_backend_error(NMZ_ERR_UNSUPPORTED, "%s", cudaGetErrorString(e));
    }
    if (g.prop.major * 10 + g.prop.minor < NMZ_CUDA_MIN_CC) /* before any kernel: no code for it */
        return init_why(nmz__cuda_why_old_gpu(g.prop.name, g.prop.major, g.prop.minor, NMZ_CUDA_MIN_CC));
    /* can this device run the code in this library? */
    if (cudaMalloc((void **)&probe, sizeof(int)) == cudaSuccess) {
        k_probe<<<1, 1>>>(probe);
        e = cudaGetLastError();
        if (e == cudaSuccess) e = cudaMemcpy(&got, probe, sizeof(int), cudaMemcpyDeviceToHost);
        cudaFree(probe);
    } else {
        e = cudaGetLastError();
    }
    if (e != cudaSuccess || got != 42) {
        int kind = e == cudaErrorUnsupportedPtxVersion                                        ? 1
                   : e == cudaErrorNoKernelImageForDevice || e == cudaErrorInvalidDeviceFunction ? 0
                                                                                                 : 2;
        (void)cudaGetLastError();
        return init_why(nmz__cuda_why_kernels(g.prop.name, g.prop.major, g.prop.minor, kind,
                                              e != cudaSuccess ? cudaGetErrorString(e) : "wrong result", driver, runtime));
    }
    g.lib = load_lib(CUBLAS_LIB);
    if (!g.lib)
        return nmz_backend_error(NMZ_ERR_UNSUPPORTED,
                                 "cuBLAS (%s) is neither next to the CUDA module nor on the search path: the package has "
                                 "it next to the program; or install NVIDIA's CUDA %d runtime", CUBLAS_LIB, runtime / 1000);
    g.create = (pf_create)symbol(g.lib, "cublasCreate_v2");
    g.destroy = (pf_destroy)symbol(g.lib, "cublasDestroy_v2");
    g.set_stream = (pf_set_stream)symbol(g.lib, "cublasSetStream_v2");
    g.sgemm = (pf_sgemm)symbol(g.lib, "cublasSgemm_v2");
    g.sgemm_sb = (pf_sgemm_sb)symbol(g.lib, "cublasSgemmStridedBatched");
    g.sgemm64 = (pf_sgemm64)symbol(g.lib, "cublasSgemm_v2_64"); /* (optional: cuBLAS 12+) */
    g.sgemm_sb64 = (pf_sgemm_sb64)symbol(g.lib, "cublasSgemmStridedBatched_64");
    get_version = (pf_get_version)symbol(g.lib, "cublasGetVersion_v2");
    g.set_workspace = (pf_set_workspace)symbol(g.lib, "cublasSetWorkspace_v2");
    if (!g.create || !g.destroy || !g.set_stream || !g.sgemm || !g.sgemm_sb) {
        return nmz_backend_error(NMZ_ERR_UNSUPPORTED, "%s lacks cublasCreate_v2/cublasSgemm_v2/cublasSgemmStridedBatched",
                                 CUBLAS_LIB);
    }
    if (g.create(&h) != CUBLAS_STATUS_SUCCESS) {
        (void)cudaGetLastError();
        return nmz_backend_error(NMZ_ERR_UNSUPPORTED, "could not start cuBLAS on %s", g.prop.name);
    }
    if (get_version) get_version(h, &g.blas_version);
    g.destroy(h);
    { /* the memory cap: what is free now (WDDM would otherwise page to the host), or NMZ_CUDA_MEMORY MiB */
        size_t fr = 0, tot = 0;
        const char *env = getenv("NMZ_CUDA_MEMORY");
        cudaMemGetInfo(&fr, &tot);
        g.limit_default = fr + g.used;
        g.free0 = fr; /* (the context made: what it took is not the library's to count) */
        g.used0 = g.used;
        if (!g.reserve) g.reserve = reserve_default();
        g.limit = env && atof(env) > 0 ? (size_t)(atof(env) * 1048576.0) : g.limit_default;
    }
    g.ready = 1;
    return NMZ_OK;
}

static nmz_status cu_memory_reserve(const nmz_backend *be, size_t bytes) {
    std::lock_guard<std::mutex> lock(g_mu);
    (void)be;
    g.reserve = bytes ? bytes : reserve_default();
    return NMZ_OK;
}

static nmz_status cu_memory_limit(const nmz_backend *be, size_t bytes) {
    std::lock_guard<std::mutex> lock(g_mu);
    (void)be;
    g.limit = bytes ? bytes : g.limit_default;
    return NMZ_OK;
}

/* ------------------------------------------------ the work space of an op (scratch, ABI 10 and 11)
 * A thread's buffers by index, in floats, as the engine plans them, one allocation each: 0 … NMZ_WORKSPACE_SLOTS − 1
 * the workspace slots (work[WORK_SLOT + k]), SB_ATTN the attention ops' (work[WORK_ATTN]), SB_HEADS their stacked
 * heads (work[WORK_HEADS]), SB_SEQ … SB_SEQ + 3 the fused sequences' (work[0 … 3]), then the reductions' partial
 * sums, the thread's own (cuBLAS's workspace, the scalars on their way to the host: made by its first op) and
 * cuDNN's workspace. Every op counts the thread's own and the reductions' least. */
enum { SB_ATTN = NMZ_WORKSPACE_SLOTS, SB_HEADS, SB_SEQ, SB_REDUCE = SB_SEQ + 4, SB_BLAS, SB_SCALARS, SB_DNN, SB_COUNT };

static size_t floats_of(size_t bytes) { return (bytes + sizeof(float) - 1) / sizeof(float); }

/* colsum's partial sums over rows × cols (bytes) */
static size_t colsum_bytes(size_t rows, size_t cols) {
    size_t gy = (rows + 255) / 256;
    return (gy > 256 ? 256 : gy) * cols * sizeof(double);
}

/* cuDNN's workspace for a convolution (bytes), as dnn_entry picks it; -1: cuDNN declines it (the native code)
 * or does not run it on this thread. A shape this thread has not run yet counts the most dnn_entry allows. */
static long long dnn_need(const int64_t *a, int backward) {
    const cu_thread *t = t_claim.t;
    nmz_conv_shape s;
    size_t fr = 0, tot = 0, most = 0;
    int64_t chunk, parts[2];
    int i, j, seen = 0;
    if (nmz__gpu_driver() != NMZ_GPU_CUDNN || !dnn_load()) return -1;
    s.B = a[0], s.C = a[1], s.H = a[2], s.W = a[3], s.F = a[4], s.kh = a[5];
    s.kw = a[6], s.stride = a[7], s.pad = a[8], s.OH = a[9], s.OW = a[10];
    if (!(chunk = dnn_chunk(&s))) return -1; /* cuDNN declines it */
    parts[0] = chunk, parts[1] = s.B % chunk; /* the shapes dnn_ready runs: the parts', the last part's */
    for (j = 0; j < 2 && parts[j]; j++) {
        s.B = parts[j];
        for (i = 0; t && t->started && i < t->n_convs; i++) {
            const dnn_conv *c = &t->convs[i];
            size_t need;
            if (memcmp(&c->s, &s, sizeof s)) continue;
            if (!backward && c->fwd < 0) return -1;
            if (backward && (c->bwd_filter < 0 || (a[12] && c->bwd_data < 0))) return -1;
            need = backward ? dnn_bwd_ws(c, a[12] != 0) : c->ws_fwd;
            if (need > most) most = need;
            seen++;
            break;
        }
    }
    if (seen == (parts[1] ? 2 : 1)) return (long long)most;
    cudaMemGetInfo(&fr, &tot);
    (void)cudaGetLastError();
    return (long long)dnn_ws_max(fr);
}

static int cu_scratch(const nmz_backend *be, int op, const int64_t *a, size_t *blocks, int max) {
    size_t b[SB_COUNT], reduce = 65536; /* scratch()'s least */
    int i;
    (void)be;
    memset(b, 0, sizeof b);
    if (op == NMZ_SCRATCH_HELD) { /* the calling thread's state, without taking one */
        const cu_thread *t = t_claim.t;
        if (!t || !t->started) return 0;
        for (i = 0; i < NMZ_WORKSPACE_SLOTS; i++) b[i] = t->work[WORK_SLOT + i] ? t->work_cap[WORK_SLOT + i] : 0;
        b[SB_ATTN] = t->work[WORK_ATTN] ? t->work_cap[WORK_ATTN] : 0;
        b[SB_HEADS] = t->work[WORK_HEADS] ? t->work_cap[WORK_HEADS] : 0;
        for (i = 0; i < 4; i++) b[SB_SEQ + i] = t->work[i] ? t->work_cap[i] : 0;
        b[SB_REDUCE] = floats_of(t->scratch ? t->scratch_cap : 0);
        b[SB_BLAS] = floats_of(t->blas_ws ? BLAS_WS_BYTES : 0);
        b[SB_SCALARS] = floats_of(t->dscal ? MAX_PENDING * sizeof(double) : 0);
        b[SB_DNN] = floats_of(t->dnn_ws ? t->dnn_ws_cap : 0);
    } else {
        switch (op) { /* the fused sequences' limits and buffers are those of cu_*_forward and cu_*_backward */
        case NMZ_SCRATCH_CONV_FORWARD:
        case NMZ_SCRATCH_CONV_BACKWARD: {
            const long long ws = dnn_need(a, op == NMZ_SCRATCH_CONV_BACKWARD);
            if (ws < 0) return -1;
            b[SB_DNN] = floats_of((size_t)ws);
            break;
        }
        case NMZ_SCRATCH_LSTM_FORWARD:
            if (4 * a[3] > 1024) return -1;
            break;
        case NMZ_SCRATCH_GRU_FORWARD:
            if (2 * a[3] > 1024) return -1;
            break;
        case NMZ_SCRATCH_RNN_FORWARD:
            if (a[3] > 1024) return -1;
            b[SB_SEQ + 1] = (size_t)a[0] * a[1] * a[3]; /* z */
            break;
        case NMZ_SCRATCH_LSTM_BACKWARD:
        case NMZ_SCRATCH_GRU_BACKWARD:
        case NMZ_SCRATCH_RNN_BACKWARD: {
            const size_t BT = (size_t)a[0] * a[1], H = (size_t)a[3],
                         G = op == NMZ_SCRATCH_LSTM_BACKWARD ? 4 * H : op == NMZ_SCRATCH_GRU_BACKWARD ? 3 * H : H;
            if (G > 1024) return -1;
            b[SB_SEQ] = G * H;      /* W_hᵀ */
            b[SB_SEQ + 1] = BT * G; /* the gates' gradient */
            b[SB_SEQ + 2] = BT * H; /* the previous states (seq_grads) */
            if (op == NMZ_SCRATCH_GRU_BACKWARD) b[SB_SEQ + 3] = BT * H; /* r ⊙ h */
            if (colsum_bytes(BT, G) > reduce) reduce = colsum_bytes(BT, G);
            break;
        }
        case NMZ_SCRATCH_LOSS: { /* the per-row losses after the blocks' partials, the counted ids, MSE's partials */
            const size_t rows = (size_t)a[0], nb = blocks_for(rows), ce = (2 * nb + 1 + rows) * sizeof(double),
                         mse = blocks_for(rows * (size_t)a[1]) * sizeof(double);
            if (ce > reduce) reduce = ce;
            if (mse > reduce) reduce = mse;
            break;
        }
        case NMZ_SCRATCH_ATTENTION_FORWARD:
        case NMZ_SCRATCH_ATTENTION_BACKWARD: /* B, H, G, T, Tk, d: a long block's stacked heads */
            if (stacked_heads(a[2], a[3]))
                b[SB_HEADS] = stacked_floats((size_t)a[0], (size_t)a[1], (size_t)a[2], (size_t)a[3], (size_t)a[4],
                                             (size_t)a[5], op == NMZ_SCRATCH_ATTENTION_BACKWARD);
            break;
        default: /* a product (cuBLAS's workspace) or an op of the engine's own */
            break;
        }
        b[SB_REDUCE] = floats_of(reduce);
        b[SB_BLAS] = floats_of(g.set_workspace ? BLAS_WS_BYTES : 0);
        b[SB_SCALARS] = floats_of(MAX_PENDING * sizeof(double));
    }
    for (i = 0; i < SB_COUNT && i < max; i++) blocks[i] = b[i];
    return SB_COUNT;
}

static void cu_info(const nmz_backend *be, nmz_device_info *out) {
    size_t fr = 0, tot = 0;
    (void)be;
    if (!g.ready) return;
    out->device = g.prop.name; /* (whole: 2.3.0; its first 127 bytes before) */
    out->cc_major = g.prop.major;
    out->cc_minor = g.prop.minor;
    cudaMemGetInfo(&fr, &tot);
    out->mem_total = tot ? tot : g.prop.totalGlobalMem;
    out->mem_free = fr;
    { /* the per-thread states */
        int i, j;
        std::lock_guard<std::mutex> lock(tmu());
        for (i = 0; i < g_n_states; i++) {
            const cu_thread *s = g_states[i];
            if (!s->started) continue;
            out->thread_states++;
            if (s->busy) out->thread_states_busy++;
            out->mem_thread_states += (s->blas_ws ? dev_bytes(BLAS_WS_BYTES) : 0) +
                                      (s->dscal ? dev_bytes(MAX_PENDING * sizeof(double)) : 0) +
                                      (s->scratch ? dev_bytes(s->scratch_cap) : 0) + (s->dnn_ws ? dev_bytes(s->dnn_ws_cap) : 0);
            for (j = 0; j < N_WORK; j++) out->mem_thread_states += s->work[j] ? dev_bytes(s->work_cap[j] * sizeof(float)) : 0;
        }
    }
    /* the GPU driver of the calling thread, and whether cuDNN is there */
    out->gpu_driver = nmz_gpu_driver_name(nmz_gpu_driver_get());
    if (dnn_load()) {
        /* the version until the library keeps it: three size_t's digits and two dots, so it always fits */
        static thread_local char version[3 * 20 + 3];
        snprintf(version, sizeof version, "%zu.%zu.%zu", g_dnn.version / 10000, g_dnn.version % 10000 / 100,
                 g_dnn.version % 100);
        out->cudnn = version;
    } else {
        out->cudnn_reason = g_dnn.reason ? g_dnn.reason : ""; /* (whole: 2.3.0; cut at 192 bytes before) */
    }
    out->cudnn_convs = (int64_t)g_dnn_calls;
    out->graph_runs = (int64_t)g_graph_runs;
    std::lock_guard<std::mutex> lock(g_mu);
    out->mem_used = g.used;
    out->mem_peak = g.peak;
    out->mem_limit = g.limit;
    if (fr) uncounted_seen(fr); /* (2.3.0) */
    out->mem_reserve = g.reserve;
    out->mem_uncounted = g.uncounted;
    out->mem_uncounted_peak = g.uncounted_peak;
}

/* --------------------------- pool2d, batchnorm, last/tmean */

/* pool2d: one output per thread, the loops of pool2d.c (the same numbers bit for bit) */
template <typename I>
__global__ void k_pool2d_fwd(I planes, int H, int W, int kh, int kw, int sh, int sw, int OH, int OW, int avg,
                             const float *x, float *y, int64_t *arg) {
    const double inv = 1.0 / ((double)kh * kw);
    GRID_STRIDE_T(I, i, planes * (I)OH * OW) {
        I bc = i / ((I)OH * OW);
        int o = (int)(i - bc * ((I)OH * OW)), oy = o / OW, ox = o - oy * OW, y0 = oy * sh, x0 = ox * sw;
        const float *xp = x + bc * ((I)H * W);
        if (avg) {
            double sum = 0.0;
            for (int ky = 0; ky < kh; ky++)
                for (int kx = 0; kx < kw; kx++) sum += xp[(y0 + ky) * W + x0 + kx];
            y[i] = (float)(sum * inv);
        } else {
            int best = y0 * W + x0;
            for (int ky = 0; ky < kh; ky++)
                for (int kx = 0; kx < kw; kx++) {
                    int idx = (y0 + ky) * W + x0 + kx;
                    if (xp[idx] > xp[best]) best = idx;
                }
            y[i] = xp[best];
            arg[i] = best;
        }
    }
}

/* one input per thread: the outputs whose window holds it, in the order the
 * host adds them (oy, then ox), so the sums are the host's bit for bit and no
 * atomics are needed where windows overlap */
template <typename I>
__global__ void k_pool2d_bwd(I planes, int H, int W, int kh, int kw, int sh, int sw, int OH, int OW, int avg,
                             const float *dy, const int64_t *arg, float *dx) {
    const float inv = (float)(1.0 / ((double)kh * kw));
    GRID_STRIDE_T(I, i, planes * (I)H * W) {
        I bc = i / ((I)H * W);
        int e = (int)(i - bc * ((I)H * W)), iy = e / W, ix = e - iy * W;
        int oy0 = iy >= kh ? (iy - kh) / sh + 1 : 0, oy1 = iy / sh < OH - 1 ? iy / sh : OH - 1;
        int ox0 = ix >= kw ? (ix - kw) / sw + 1 : 0, ox1 = ix / sw < OW - 1 ? ix / sw : OW - 1;
        const float *gp = dy + bc * ((I)OH * OW);
        const int64_t *ap = avg ? NULL : arg + bc * ((I)OH * OW);
        float s = 0.0f;
        for (int oy = oy0; oy <= oy1; oy++)
            for (int ox = ox0; ox <= ox1; ox++) {
                int o = oy * OW + ox;
                if (avg) s += gp[o] * inv;
                else if (ap[o] == e) s += gp[o];
            }
        dx[i] = s;
    }
}

static nmz_status cu_pool2d_fwd(const nmz_backend *be, int64_t planes, int64_t H, int64_t W, int64_t kh, int64_t kw,
                                int64_t sh, int64_t sw, int64_t OH, int64_t OW, int avg, const float *x, float *y,
                                int64_t *arg) {
    size_t n = (size_t)planes * OH * OW;
    (void)be;
    DIMS_OR_DECLINE(H, W, OH, OW, kh, kw, H * W, OH * OW, kh * kw, sh, sw);
    if (!n) return NMZ_OK;
    NEED(x && y && (avg || arg));
    if (FITS32(n) && FITS32((size_t)planes * H * W))
        k_pool2d_fwd<unsigned><<<blocks_for(n), TPB, 0, TS->stream>>>((unsigned)planes, H, W, kh, kw, sh, sw, OH, OW,
                                                                     avg, x, y, arg);
    else
        k_pool2d_fwd<size_t><<<blocks_for(n), TPB, 0, TS->stream>>>((size_t)planes, H, W, kh, kw, sh, sw, OH, OW, avg,
                                                                   x, y, arg);
    return check("pool2d");
}

static nmz_status cu_pool2d_bwd(const nmz_backend *be, int64_t planes, int64_t H, int64_t W, int64_t kh, int64_t kw,
                                int64_t sh, int64_t sw, int64_t OH, int64_t OW, int avg, const float *dy,
                                const int64_t *arg, float *dx) {
    size_t n = (size_t)planes * H * W;
    (void)be;
    DIMS_OR_DECLINE(H, W, OH, OW, kh, kw, H * W, OH * OW, kh * kw, sh, sw);
    if (!n) return NMZ_OK;
    NEED(dy && dx && (avg || arg));
    if (FITS32(n) && FITS32((size_t)planes * OH * OW))
        k_pool2d_bwd<unsigned><<<blocks_for(n), TPB, 0, TS->stream>>>((unsigned)planes, H, W, kh, kw, sh, sw, OH, OW,
                                                                     avg, dy, arg, dx);
    else
        k_pool2d_bwd<size_t><<<blocks_for(n), TPB, 0, TS->stream>>>((size_t)planes, H, W, kh, kw, sh, sw, OH, OW, avg,
                                                                   dy, arg, dx);
    return check("pool2d backward");
}

/* [B, T, H] -> [B, H]: the last step, or the mean over the steps (time_layers.c's loops) */
__global__ void k_steps_fwd(int B, int T, int H, int mean, const float *x, float *y) {
    GRID_STRIDE(i, (size_t)B * H) {
        size_t b = i / (size_t)H;
        int h = (int)(i - b * (size_t)H);
        const float *xb = x + b * (size_t)T * H;
        if (!mean) {
            y[i] = xb[(size_t)(T - 1) * H + h];
        } else {
            double sum = 0.0;
            for (int s = 0; s < T; s++) sum += xb[(size_t)s * H + h];
            y[i] = (float)(sum / T);
        }
    }
}

__global__ void k_steps_bwd(int B, int T, int H, int mean, const float *dy, float *dx) {
    GRID_STRIDE(i, (size_t)B * T * H) {
        size_t b = i / ((size_t)T * H), r = i - b * (size_t)T * H;
        int s = (int)(r / (size_t)H), h = (int)(r - (size_t)s * H);
        float g = dy[b * (size_t)H + h];
        dx[i] = mean ? g / (float)T : (s == T - 1 ? g : 0.0f);
    }
}

static nmz_status cu_steps_fwd(const nmz_backend *be, int64_t B, int64_t T, int64_t H, int mean, const float *x,
                               float *y) {
    (void)be;
    DIMS_OR_DECLINE(B, T, H);
    if (!B || !H) return NMZ_OK;
    NEED(x && y && T > 0);
    k_steps_fwd<<<blocks_for((size_t)B * H), TPB, 0, TS->stream>>>(B, T, H, mean, x, y);
    return check(mean ? "tmean" : "last");
}

static nmz_status cu_steps_bwd(const nmz_backend *be, int64_t B, int64_t T, int64_t H, int mean, const float *dy,
                               float *dx) {
    (void)be;
    DIMS_OR_DECLINE(B, T, H);
    if (!B || !T || !H) return NMZ_OK;
    NEED(dy && dx);
    k_steps_bwd<<<blocks_for((size_t)B * T * H), TPB, 0, TS->stream>>>(B, T, H, mean, dy, dx);
    return check(mean ? "tmean backward" : "last backward");
}

/* a block's sum in a fixed order (warps, then the warps' sums in turn), the same for every thread */
__device__ double block_sumd(double v, double *red) {
    int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = (int)(blockDim.x >> 5), k;
    v = warp_sumd(v);
    if (lane == 0) red[w] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        double t = 0.0;
        for (k = 0; k < nw; k++) t += red[k];
        red[32] = t;
    }
    __syncthreads();
    v = red[32];
    __syncthreads();
    return v;
}

#define BN_X(o, k) (((o) * (size_t)F + f) * inner + (k))

/* one block per feature: the batch's mean and biased variance (two passes, as
 * batchnorm.c), the running statistics moved, μ and 1/σ kept in double (d) */
__global__ void k_bn_stats(size_t outer, int F, size_t inner, double momentum, double eps, const float *x, float *mean,
                           float *var, float *rstd, float *rm, float *rv, double *d, const float *stop) {
    __shared__ double red[33];
    const int f = blockIdx.x;
    const size_t N = outer * inner;
    double sum = 0.0, sq = 0.0, mu;
    for (size_t j = threadIdx.x; j < N; j += blockDim.x) sum += x[BN_X(j / inner, j % inner)];
    mu = block_sumd(sum, red) / (double)N;
    for (size_t j = threadIdx.x; j < N; j += blockDim.x) {
        double e = (double)x[BN_X(j / inner, j % inner)] - mu;
        sq += e * e;
    }
    sq = block_sumd(sq, red);
    if (threadIdx.x == 0) {
        double v = sq / (double)N, rs = 1.0 / sqrt(v + eps);
        if (!stop || *stop == 0.0f) { /* a recorded step after one whose loss was not finite moves nothing */
            rm[f] = (float)((1.0 - momentum) * rm[f] + momentum * mu);
            rv[f] = (float)((1.0 - momentum) * rv[f] + momentum * (sq / (double)(N - 1)));
        }
        mean[f] = (float)mu;
        var[f] = (float)v;
        rstd[f] = (float)rs;
        d[f] = mu;
        d[F + f] = rs;
    }
}

/* evaluation: the running statistics */
__global__ void k_bn_running(int F, double eps, const float *rm, const float *rv, float *mean, float *var, float *rstd,
                             double *d) {
    GRID_STRIDE(f, (size_t)F) {
        double mu = rm[f], v = rv[f], rs = 1.0 / sqrt(v + eps);
        mean[f] = (float)mu;
        var[f] = (float)v;
        rstd[f] = (float)rs;
        d[f] = mu;
        d[F + f] = rs;
    }
}

__global__ void k_bn_apply(size_t n, int F, size_t inner, const float *x, const float *g, const float *b,
                           const double *d, float *xhat, float *y) {
    GRID_STRIDE(e, n) {
        int f = (int)((e / inner) % (size_t)F);
        float xh = (float)(((double)x[e] - d[f]) * d[F + f]);
        xhat[e] = xh;
        y[e] = g[f] * xh + b[f];
    }
}

/* one block per feature: Σ dy and Σ dy·x̂ (into dbeta, dgamma) and the two means the input gradient needs */
__global__ void k_bn_grad_sums(size_t outer, int F, size_t inner, int batch_stats, const float *dy, const float *xhat,
                               const float *g, float *dg, float *db, double *d) {
    __shared__ double red[33];
    const int f = blockIdx.x;
    const size_t N = outer * inner;
    double sdy = 0.0, sdyx = 0.0;
    for (size_t j = threadIdx.x; j < N; j += blockDim.x) {
        size_t e = BN_X(j / inner, j % inner);
        sdy += dy[e];
        sdyx += (double)dy[e] * xhat[e];
    }
    sdy = block_sumd(sdy, red);
    sdyx = block_sumd(sdyx, red);
    if (threadIdx.x == 0) {
        dg[f] += (float)sdyx;
        db[f] += (float)sdy;
        d[f] = batch_stats ? (double)g[f] * sdy / (double)N : 0.0;
        d[F + f] = batch_stats ? (double)g[f] * sdyx / (double)N : 0.0;
    }
}

__global__ void k_bn_dx(size_t n, int F, size_t inner, const float *dy, const float *xhat, const float *rstd,
                        const float *g, const double *d, float *dx, float *dxhat) {
    GRID_STRIDE(e, n) {
        int f = (int)((e / inner) % (size_t)F);
        if (dxhat) dxhat[e] = dy[e] * g[f];
        if (dx) dx[e] = (float)((double)rstd[f] * ((double)dy[e] * g[f] - d[f] - xhat[e] * d[F + f]));
    }
}
#undef BN_X

static nmz_status cu_bn_fwd(const nmz_backend *be, size_t outer, int64_t F, size_t inner, int batch_stats,
                            double momentum, double eps, const float *x, const float *gamma, const float *beta,
                            float *y, float *xhat, float *mean, float *var, float *rstd, float *rmean, float *rvar) {
    size_t n = outer * (size_t)F * inner;
    double *d;
    (void)be;
    DIMS_OR_DECLINE(F);
    if (!n) return NMZ_OK;
    NEED(x && gamma && beta && y && xhat && mean && var && rstd && rmean && rvar);
    NEED(d = (double *)scratch(2 * (size_t)F * sizeof(double)));
    if (batch_stats)
        k_bn_stats<<<(unsigned)F, TPB, 0, TS->stream>>>(outer, F, inner, momentum, eps, x, mean, var, rstd, rmean, rvar,
                                                        d, TS->capturing ? TS->gscal + 3 : NULL);
    else
        k_bn_running<<<blocks_for((size_t)F), TPB, 0, TS->stream>>>(F, eps, rmean, rvar, mean, var, rstd, d);
    k_bn_apply<<<blocks_for(n), TPB, 0, TS->stream>>>(n, F, inner, x, gamma, beta, d, xhat, y);
    return check("batchnorm");
}

static nmz_status cu_bn_bwd(const nmz_backend *be, size_t outer, int64_t F, size_t inner, int batch_stats,
                            const float *dy, const float *xhat, const float *rstd, const float *gamma, float *dgamma,
                            float *dbeta, float *dx, float *dxhat) {
    size_t n = outer * (size_t)F * inner;
    double *d;
    (void)be;
    DIMS_OR_DECLINE(F);
    if (!n) return NMZ_OK;
    NEED(dy && xhat && rstd && gamma && dgamma && dbeta);
    NEED(d = (double *)scratch(2 * (size_t)F * sizeof(double)));
    k_bn_grad_sums<<<(unsigned)F, TPB, 0, TS->stream>>>(outer, F, inner, batch_stats, dy, xhat, gamma, dgamma, dbeta,
                                                        d);
    if (dx || dxhat) k_bn_dx<<<blocks_for(n), TPB, 0, TS->stream>>>(n, F, inner, dy, xhat, rstd, gamma, d, dx, dxhat);
    return check("batchnorm backward");
}

extern "C" const nmz_backend *nmz__cuda_backend(void) {
    nmz_backend *b = &g_be;
    if (b->abi) return b;
    b->abi = NMZ_BACKEND_ABI;
    b->name = "cuda";
    b->summary = "an NVIDIA GPU (cuBLAS + kernels)";
    b->host_memory = 0;
    b->init = cu_init;
    b->info = cu_info;
    b->memory_limit = cu_memory_limit;
    b->memory_reserve = cu_memory_reserve; /* ABI 15 */
    b->alloc = cu_alloc;
    b->release = cu_release;
    b->upload = cu_upload;
    b->download = cu_download;
    b->sync = cu_sync;
    b->trim = cu_trim;
    b->trim_unheld = cu_trim_unheld; /* ABI 12 */
    b->thread_release = cu_thread_release; /* ABI 13 */
    b->pool2d_forward = cu_pool2d_fwd; /* ABI 3 */
    b->pool2d_backward = cu_pool2d_bwd;
    b->batchnorm_forward = cu_bn_fwd;
    b->batchnorm_backward = cu_bn_bwd;
    b->steps_forward = cu_steps_fwd;
    b->steps_backward = cu_steps_bwd;
    b->conv_forward = cu_conv_fwd;   /* cuDNN when it is the thread's driver, else declined */
    b->conv_backward = cu_conv_bwd;
    b->graph_begin = cu_graph_begin; /* ABI 4 */
    b->graph_end = cu_graph_end;
    b->graph_run = cu_graph_run;
    b->graph_free = cu_graph_free;
    b->workspace = cu_workspace;
    b->ce_ids_value = cu_ce_ids_value;
    b->ce_ids_grad = cu_ce_ids_grad;
    b->ce_ids_correct = cu_ce_ids_correct;
    b->fill = cu_fill;
    b->copy = cu_copy;
    b->add = cu_add;
    b->mul = cu_mul;
    b->gemm = cu_gemm;
    b->add_bias = cu_add_bias;
    b->add_bias3 = cu_add_bias3;
    b->colsum_add = cu_colsum_add;
    b->rowsum_add = cu_rowsum_add;
    b->transpose3 = cu_transpose3;
    b->act_forward = cu_act_forward;
    b->act_backward = cu_act_backward;
    b->softmax_forward = cu_softmax_forward;
    b->softmax_backward = cu_softmax_backward;
    b->loss_value = cu_loss_value;
    b->loss_grad = cu_loss_grad;
    b->im2col = cu_im2col;
    b->col2im = cu_col2im;
    b->maxpool_forward = cu_pool_fwd;
    b->maxpool_backward = cu_pool_bwd;
    b->dropout_mask = cu_dropout_mask;
    b->embed_forward = cu_embed_forward;
    b->embed_backward = cu_embed_backward;
    b->posenc_forward = cu_posenc_forward;
    b->posenc_backward = cu_posenc_backward;
    b->layernorm_forward = cu_ln_forward;
    b->layernorm_backward = cu_ln_backward;
    b->attention_forward = cu_attn_forward;
    b->attention_backward = cu_attn_backward;
    b->rnn_cell_forward = cu_rnn_cell_forward;
    b->rnn_cell_backward = cu_rnn_cell_backward;
    b->lstm_cell_forward = cu_lstm_cell_forward;
    b->lstm_cell_backward = cu_lstm_cell_backward;
    b->gru_cell_forward1 = cu_gru_cell_forward1;
    b->gru_cell_forward2 = cu_gru_cell_forward2;
    b->gru_cell_backward1 = cu_gru_cell_backward1;
    b->gru_cell_backward2 = cu_gru_cell_backward2;
    b->sgd_velocity = cu_sgd_velocity;
    b->adam_update = cu_adam_update;
    b->adam_preview = cu_adam_preview;
    b->sumsq = cu_sumsq;
    b->scale = cu_scale;
    b->norm_apply = cu_norm_apply;
    b->gather_rows = cu_gather_rows;
    b->onehot = cu_onehot;
    b->count_correct = cu_count_correct;
    b->window_rows = cu_window_rows; /* ABI 5: a lazy dataset's windows cut on the device */
    b->rmsnorm_forward = cu_rms_forward; /* ABI 6: the decoder layers */
    b->rmsnorm_backward = cu_rms_backward;
    b->rope_rotate = cu_rope_rotate;
    b->glu_forward = cu_glu_forward;
    b->glu_backward = cu_glu_backward;
    b->keep_begin = cu_keep_begin; /* ABI 7: graphs that do not wait */
    b->keep = cu_keep;
    b->keep_end = cu_keep_end;
    b->step_check = cu_step_check;
    b->step_reset = cu_step_reset;
    b->step_mark = cu_step_mark;
    b->step_wait = cu_step_wait;
    b->sgd_update = cu_sgd_update;
    b->rnn_forward = cu_rnn_forward; /* the recurrences: one launch per sequence */
    b->rnn_backward = cu_rnn_backward;
    b->lstm_forward = cu_lstm_forward;
    b->lstm_backward = cu_lstm_backward;
    b->gru_forward = cu_gru_forward;
    b->gru_backward = cu_gru_backward;
    b->scratch = cu_scratch; /* ABI 10: this thread's buffers, kept */
    b->scratch_kept = 1;
    b->allocated = cu_allocated; /* ABI 11: cudaMalloc's pages */
    return b;
}
