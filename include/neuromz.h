/*
 * neuromz.h — NeuroMZ v2 public API.
 *
 * NeuroMZ, a neural network manager system in C: the C11 library. Every public name starts with
 * nmz_ / NMZ_. The library never prints and never exits. Its only global
 * state is the backend registry and the process-wide backend selection
 * (guarded by a lock); the "last error" message and a thread's own backend
 * selection are thread-local.
 *
 * Threads: different nets may be used from different threads
 * at the same time — each net, dataset, vocabulary and trace recorder
 * belongs to one thread at a time, and a net may move to another thread
 * between calls (after nmz_backend_sync on a device, if the last call only
 * queued work: nmz_net_update, nmz_net_optimizer_step). Selection, queries
 * and registration are safe from any thread. Changing the process-wide
 * selection while other threads compute moves their nets at their next
 * call; a server should give each worker thread its own selection instead
 * (nmz_backend_select_thread). The CUDA backend shares one device context
 * and gives every thread its own stream, cuBLAS handle and buffers, so nets
 * on different threads run side by side; the memory cap is shared.
 *
 * See docs/DESIGN.md for the design and README.md for a tutorial.
 */
#ifndef NEUROMZ_H
#define NEUROMZ_H

#include <stddef.h>
#include <inttypes.h> /* (stdint.h; PRId64 for the sizes, int64_t since 2.3.0) */
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

/* "2.0.0-dev" until the first release. Within
 * one MAJOR, a program tests the NMZ_HAVE_* macros below for a feature,
 * not the version numbers. */
#define NMZ_VERSION_MAJOR 2
#define NMZ_VERSION_MINOR 3
#define NMZ_VERSION_PATCH 0
#define NMZ_VERSION_STRING "2.3.0-dev"
/* the build of the library linked in: "SHA DATE", the git short SHA of its
 * source (with "-dirty" when the tree differed from it) and the build date
 * (UTC), e.g. "a8828e3 2026-11-30"; "unknown DATE" outside a git checkout */
#define NMZ_HAVE_BUILD_ID 1
const char *nmz_build_id(void);

/* this library has nmz_backend_select & co. (the device backends) */
#define NMZ_HAVE_BACKENDS 1
/* this library has nmz_backend_select_thread and nmz_model_new & co. */
#define NMZ_HAVE_THREADS 1
#define NMZ_HAVE_MODEL_WORDS 1

#define NMZ_MAX_RANK 4
/* A per-sample dimension of 0 (first dimension only) means "any length":
 * sequence nets are created with input shape [NMZ_ANY_LENGTH] and accept
 * [B, T] batches for any T (64 in training, 1 when generating). */
#define NMZ_ANY_LENGTH 0
#define NMZ_TRACE_MAX_ITEMS 12

/* ------------------------------------------------------------------ errors */

typedef enum nmz_status {
    NMZ_OK = 0,
    NMZ_ERR_NOMEM = -1,       /* allocation failed                         */
    NMZ_ERR_ARG = -2,         /* invalid argument (NULL, out of range, ...) */
    NMZ_ERR_SHAPE = -3,       /* tensor/layer shapes do not fit together   */
    NMZ_ERR_STATE = -4,       /* call not valid in the current state       */
    NMZ_ERR_IO = -5,          /* file could not be opened/read/written     */
    NMZ_ERR_FORMAT = -6,      /* file or CSV content is malformed          */
    NMZ_ERR_UNSUPPORTED = -7, /* valid request the engine cannot do yet    */
    NMZ_ERR_NUMERIC = -8,     /* NaN/Inf appeared (e.g. learning rate too high) */
    NMZ_ERR_NOT_FOUND = -9    /* no such item (a collection's, since 2.3.0 round 6d: NMZ_HAVE_COLLECTIONS) */
} nmz_status;

/* Short constant name of a status, e.g. "NMZ_ERR_SHAPE". */
const char *nmz_status_str(nmz_status s);
/* Human-readable message for the most recent failure on this thread
 * ("" if none). Valid until the next failing call on the same thread. */
const char *nmz_last_error(void);

/* ----------------------------------------------------------------- tensors */

/* Contiguous row-major float tensor. shape[0] is the batch dimension when
 * the tensor holds a batch. Since 2.3.0 every dimension and count of elements is an int64_t (an int and a
 * size_t before): a tensor's only bound is the memory.
 *
 * `data` is host memory. A tensor a device backend has computed on also
 * has a copy in device memory (`dev`, opaque); the two are kept in sync on
 * demand. Every tensor the public API hands out (outputs,
 * parameters, gradients, trace items) has up-to-date host `data` at the
 * time of the call; ask again after further computation. Code that writes
 * `data` directly must do so before the next computation. */
struct nmz_tensor_dev;
typedef struct nmz_tensor {
    int rank;
    int64_t shape[NMZ_MAX_RANK];
    int64_t size;     /* product of shape (1 for rank 0) */
    int64_t capacity; /* allocated floats in `data`      */
    float *data;
    struct nmz_tensor_dev *dev; /* device copy (NULL: host only) */
} nmz_tensor;

#define NMZ_TENSOR_EMPTY {0, {0, 0, 0, 0}, 0, 0, NULL, NULL}
/* this library's sizes are 64-bit: int64_t dimensions, counts of elements, indexes and parameter counts, size_t
 * byte sizes (2.3.0; NMZ_MAX_ELEMS, 2^31 elements a tensor, is gone: the memory is the only bound) */
#define NMZ_HAVE_SIZE64 1

/* Allocate a zero-filled tensor. `t` must be empty or previously freed. */
nmz_status nmz_tensor_init(nmz_tensor *t, int rank, const int64_t *shape);
/* Change shape; reallocates only if the new size exceeds capacity. New
 * contents are unspecified. Works on an empty tensor too. */
nmz_status nmz_tensor_reshape(nmz_tensor *t, int rank, const int64_t *shape);
/* Make `dst` a deep copy of `src` (reusing dst's allocation when possible). */
nmz_status nmz_tensor_copy(nmz_tensor *dst, const nmz_tensor *src);
void nmz_tensor_zero(nmz_tensor *t);
void nmz_tensor_free(nmz_tensor *t);
/* Number of rows when the last dimension is treated as features. */
int64_t nmz_tensor_rows(const nmz_tensor *t);
/* Size of the last dimension (1 for rank 0). */
int64_t nmz_tensor_cols(const nmz_tensor *t);

/* ----------------------------------------------------------------- devices */

/* Where nets compute. The CPU is the default; with the CUDA
 * module (built with -DNMZ_CUDA=ON) a program can also compute on an NVIDIA
 * GPU. A net computes on the backend selected when it runs (it moves when
 * the selection changes); model files are the same whatever the device. */
/* Its texts (since 2.3.0 whole, however long: they were arrays of 16 to 256 bytes that cut them) are never NULL ("" for
 * none) and stay readable to the end of the program (the library keeps each text it gives once), so an info can be
 * kept and copied. A backend's info points them at texts of its own, which need last only until it returns (the
 * library copies them). */
typedef struct nmz_device_info {
    const char *backend;     /* "cpu", "cuda"                                  */
    const char *device;      /* e.g. "NVIDIA GeForce GTX 1660 Ti", "host CPU"   */
    int cc_major, cc_minor;  /* CUDA compute capability (0 for the CPU)        */
    size_t mem_total;        /* device memory in bytes (0 for the CPU)         */
    size_t mem_free;         /* of which free now                              */
    size_t mem_used;         /* bytes this library holds on the device now     */
    size_t mem_peak;         /* ... at most so far                              */
    size_t mem_limit;        /* what it may hold (nmz_backend_memory_limit)     */
    int threads;             /* CPU threads (OpenMP); 0 for a device           */
    const char *note;        /* how it was chosen, or why it is unavailable    */
    /* a device's per-thread states (a stream, a cuBLAS handle and buffers
     * each): those made, those a thread holds now, and the
     * device bytes they hold (part of mem_used). 0 for the CPU. */
    int thread_states;
    int thread_states_busy;
    size_t mem_thread_states;
    /* the GPU driver in force on the calling thread: "native"
     * or "cudnn" ("" for the CPU); cudnn: cuDNN's version when it loaded
     * ("9.28.1"), else "" with the reason in cudnn_reason */
    const char *gpu_driver;
    const char *cudnn;
    const char *cudnn_reason;
    int64_t cudnn_convs; /* convolution calls cuDNN computed in this process (forward or backward); an unsigned long
                            long before 2.3.0 */
    int64_t graph_runs;  /* training steps (forward+backward, or the optimizer) run as graphs (the same) */
    /* (since 2.3.0) what the device's allocations leave free, whatever the cap (nmz_backend_memory_reserve):
     * an allocation that would leave less is refused, and the library's checks count it as taken */
    size_t mem_reserve;
    /* (since 2.3.0) the device memory the process lost beyond what the library counts: now, and at most since
     * the device started (measured at every allocation, from the driver's free memory: the CUDA context's
     * growth as code loads, the cuBLAS and cuDNN handles, the graphs, the allocator's own rounding, and other
     * programs' use since the start, which cannot be told apart). 0 for the CPU. */
    size_t mem_uncounted;
    size_t mem_uncounted_peak;
} nmz_device_info;

/* Which code the CUDA backend runs for the layers cuDNN has:
 * "native", its own kernels and cuBLAS (the default), or "cudnn", NVIDIA's
 * cuDNN 9 for the convolutions (forward, the gradients of the input, the
 * filters and the bias), where cuDNN is installed. cuDNN is loaded at run
 * time (cudnn64_9.dll / libcudnn.so.9, from nmz_cudnn_path_set's directory,
 * the variable NMZ_CUDNN_PATH, or the system's search), so a build needs
 * nothing of it; where it is missing, "cudnn" runs the native code and the
 * device info says why. Results agree with the native code within float
 * rounding (another summation order); cuDNN's algorithms are chosen among
 * its deterministic ones, so a run repeats bit for bit too. */
#define NMZ_HAVE_GPU_DRIVER 1
typedef enum nmz_gpu_driver { NMZ_GPU_NATIVE = 0, NMZ_GPU_CUDNN = 1 } nmz_gpu_driver;
const char *nmz_gpu_driver_name(nmz_gpu_driver d); /* "native", "cudnn" */
nmz_status nmz_gpu_driver_parse(const char *s, nmz_gpu_driver *out);
nmz_status nmz_gpu_driver_set(nmz_gpu_driver d);  /* process-wide */
nmz_status nmz_gpu_driver_set_thread(int d);      /* this thread; -1 = the process-wide again */
nmz_gpu_driver nmz_gpu_driver_get(void);          /* in force on this thread */
/* the directory of cuDNN's libraries (NULL or "": NMZ_CUDNN_PATH, else the system's search); before the
 * first use of cuDNN (it is loaded once per process) */
nmz_status nmz_cudnn_path_set(const char *dir);

/* Graphs of a training step: on a device that has them (CUDA), nmz_net_train records a full
 * mini-batch's forward and backward pass, and its optimizer step, as two graphs once per epoch and runs
 * them for the epoch's other full batches: one launch each instead of one per op, the same numbers bit for
 * bit. Only where nothing in the step depends on the host between ops: data resident on the device, no
 * dropout, no carried state, no gradient clipping, a loss the device computes, no trace; elsewhere, and
 * wherever recording fails, the ops run one by one. There the steps are queued without waiting: the
 * device checks each loss (a loss that is not finite stops that step's update and every later step's, and
 * training fails as always), the host reads it one step later, and on_batch comes one step late
 * (NMZ_STEP_QUEUE=0: every step waits). The passes over a set (the re-evaluation of each epoch,
 * nmz_net_evaluate, nmz_net_predict_dataset) run as graphs of several chunks the same way. On by default;
 * NMZ_CUDA_GRAPHS=0 turns them off. */
#define NMZ_HAVE_CUDA_GRAPHS 1
nmz_status nmz_cuda_graphs_set(int on); /* process-wide */
int nmz_cuda_graphs_get(void);

/* Select the backend by name: "cpu", "cuda", or "auto" (CUDA when a usable
 * GPU is present, otherwise the CPU; the info's note says which and why).
 * Initialises a device lazily: a CUDA build runs on machines without an
 * NVIDIA GPU or driver, where "cuda" fails with NMZ_ERR_UNSUPPORTED and the
 * reason, and "auto" falls back to the CPU. */
nmz_status nmz_backend_select(const char *name);
/* The same for the calling thread only (it wins over nmz_backend_select in
 * this thread); NULL returns the thread to the process-wide selection.
 * Other threads are not affected. */
nmz_status nmz_backend_select_thread(const char *name);
/* Wait until the device work this thread queued is done (no-op on the CPU).
 * Needed only before another thread uses a net whose last call queued work
 * without returning a result (nmz_net_update, nmz_net_optimizer_step). */
nmz_status nmz_backend_sync(void);
/* The selected backend (this thread's, else the process-wide one): device
 * name, compute capability, memory. */
nmz_status nmz_backend_info(nmz_device_info *out);
/* Device memory per thread: the bytes that the tensors and the resident data this thread
 * allocated hold now (used), and at most since this thread's last reset (peak; reset: peak = used now).
 * mem_used and mem_peak above are the whole process's; a program running jobs on several threads reports
 * a job's own peak with these. The backend's own per-thread workspaces are not included. 0 on the CPU. */
void nmz_backend_thread_peak_reset(void);
size_t nmz_backend_thread_peak(void);
size_t nmz_backend_thread_used(void);
/* Any built-in backend by name (initialising it if needed); for one that
 * cannot be used: NMZ_ERR_UNSUPPORTED, the reason in out->note. */
nmz_status nmz_backend_query(const char *name, nmz_device_info *out);
/* Give back what a device backend keeps between uses: per-thread state,
 * and the device context when no tensor holds device memory (a server's
 * idle release). Call it only while no thread computes on that backend.
 * NMZ_OK also when the backend keeps nothing or never started.
 * *freed, *held (may be NULL): bytes given back, bytes still held. */
nmz_status nmz_backend_release_idle(const char *name, size_t *freed, size_t *held);
/* Since 2.2.0: the calling thread is done with its device for now (a server's worker between jobs). Its
 * per-thread state there (stream, library handles, work space) goes back to the pool: another thread takes it,
 * or a memory check that finds the device short gives it back. With give_back non-zero its memory goes at once
 * (after a job that failed or was stopped, whose buffers may have grown for more than the next one needs). The
 * thread's next call on the device takes a state again. A long-lived thread that never calls this holds its
 * state, and the memory of its largest run, for its whole life. No effect on the CPU. */
void nmz_backend_thread_release(int give_back);
/* Cap the device memory the library may hold, in bytes (0 = the default:
 * the memory that was free when the device was initialised). Allocations
 * beyond it fail with NMZ_ERR_NOMEM and a message (a smaller batch size)
 * instead of the driver paging memory out to the host (Windows does, and
 * training then crawls). The environment variable NMZ_CUDA_MEMORY (MiB)
 * sets it at start. No effect on the CPU. */
nmz_status nmz_backend_memory_limit(size_t bytes);
/* What the device's allocations leave free, in bytes, whatever the cap (0 = the backend's default, 64 MiB on
 * CUDA): an allocation that would leave less fails with NMZ_ERR_NOMEM, so that the driver does not page GPU
 * memory out to the host, and the library's checks count it as taken. NMZ_CUDA_RESERVE_MB sets it at start.
 * No effect on the CPU. Since 2.3.0. */
nmz_status nmz_backend_memory_reserve(size_t bytes);
/* What a device takes beyond what the library counts, at the least, in bytes, before the device has shown it
 * (since the device started, the most it lost beyond the library's count, mem_uncounted_peak, is what a
 * training check adds, less what it has lost so far): the CUDA context's code as it loads, the libraries'
 * handles, the graphs, the allocator's rounding. 0 by default; NMZ_GPU_UNCOUNTED_MB sets it at start.
 * Process-wide. Since 2.3.0. */
void nmz_backend_memory_uncounted(size_t bytes);
/* The host memory a program can use now without swapping: MemAvailable on
 * Linux (the free memory plus the page cache and buffers the kernel gives
 * back), the available physical memory on Windows, the free, inactive and
 * purgeable pages on macOS; 0 when unknown. Never "free" alone: a large page
 * cache leaves little memory free while most of it is available. The
 * library's own checks use it: a model built (nmz_model_new) or read
 * (nmz_net_load) is measured before anything is allocated, and training
 * checks its gradients, optimizer state and activations first, each refused
 * with NMZ_ERR_NOMEM saying what it needs and what is available (on a GPU,
 * the device's free memory). Since 2.1.0. */
size_t nmz_memory_available(void);
/* The most host memory the library may hold (0 = no limit of its own, its
 * checks use what nmz_memory_available says): its checks count what is left
 * under it as available, and an allocation past it fails with NMZ_ERR_NOMEM.
 * For a program that shares the machine, and for tests. The device's is
 * nmz_backend_memory_limit. */
void nmz_memory_limit(size_t bytes);
/* Before a check refuses for memory (NMZ_ERR_NOMEM), what nothing uses goes and the check looks again: on a
 * device, the per-thread states of threads that ended (their streams, library handles and buffers); then, when
 * `fn` is set, what the program keeps while idle in that memory (device 1: the device's, 0: the host's), told
 * what the check needs and what is available: its caches, such as models kept loaded for later requests, never
 * what a computation, a session or a job uses now. Set it before threads compute; NULL removes it. `user` is
 * passed back. Since 2.1.0. */
typedef void (*nmz_reclaim_fn)(int device, size_t need, size_t available, void *user);
void nmz_memory_set_reclaim(nmz_reclaim_fn fn, void *user);
/* The host memory the library holds now for tensors and its workspaces,
 * and the most since nmz_memory_peak_reset (which sets it to the bytes held
 * now): on the CPU, a training run's peak less what it held before is what
 * nmz_net_train_memory works out. */
size_t nmz_memory_used(void);
size_t nmz_memory_peak(void);
void nmz_memory_peak_reset(void);
/* The same of what the calling thread took and gave back: a program that trains on several threads at once (a
 * server's jobs) measures each training's own peak with these; nmz_memory_peak counts the others' too. Memory one
 * thread takes and another gives back counts on the first one until the second one's count is 0. Since 2.3.0. */
size_t nmz_memory_thread_used(void);
size_t nmz_memory_thread_peak(void);
void nmz_memory_thread_peak_reset(void);
/* The backends: "cpu", "cuda" and "cpu-generic" (and any nmz_backend_register added). */
int nmz_backend_count(void);
const char *nmz_backend_name(int i);

/* The CUDA backend is a module of its own, loaded the first time "cuda" is selected or
 * queried: neuromz_cuda.dll (Windows) or libneuromz_cuda.so (Linux), with the CUDA runtime in it, so a
 * program links no CUDA library and runs anywhere. It is looked for next to the running program, then
 * where nmz_cuda_module_set says (the module's file or its folder; NULL or "" = the variable
 * NMZ_CUDA_MODULE), before the first use of "cuda". Missing, unloadable or of another version (its ABI is
 * checked), the "cuda" backend is unusable and nmz_backend_query says why and how to add it. */
#define NMZ_HAVE_CUDA_MODULE 1
nmz_status nmz_cuda_module_set(const char *path);
const char *nmz_cuda_module_file(void); /* "neuromz_cuda.dll", "libneuromz_cuda.so" */

/* --------------------------------------------------------------------- rng */

/* PCG32 (O'Neill 2014): small, fast, identical output on every platform. */
typedef struct nmz_rng {
    uint64_t state;
    uint64_t inc;
} nmz_rng;

void nmz_rng_seed(nmz_rng *r, uint64_t seed, uint64_t stream);
uint32_t nmz_rng_u32(nmz_rng *r);
uint32_t nmz_rng_below(nmz_rng *r, uint32_t bound); /* uniform in [0, bound) */
double nmz_rng_uniform(nmz_rng *r);                 /* uniform in [0, 1)     */
double nmz_rng_normal(nmz_rng *r);                  /* standard normal       */

/* ------------------------------------------------------------------- enums */

typedef enum nmz_act {
    NMZ_ACT_LINEAR = 0,
    NMZ_ACT_SIGMOID,
    NMZ_ACT_TANH,
    NMZ_ACT_RELU,
    NMZ_ACT_LEAKY_RELU,
    NMZ_ACT_SOFTMAX,
    NMZ_ACT_GELU, /* x·Φ(x), Φ = standard normal CDF (exact, with erf) */
    NMZ_ACT_GELU_TANH, /* GPT-2's approximation of it ("gelu_new"):
                          ½x(1 + tanh(√(2/π)(x + 0.044715x³)))            */
    NMZ_ACT_COUNT
} nmz_act;

typedef enum nmz_init {
    NMZ_INIT_AUTO = 0, /* He before relu/leaky_relu, Xavier otherwise */
    NMZ_INIT_XAVIER,   /* Glorot uniform: ±sqrt(6/(fan_in+fan_out))  */
    NMZ_INIT_HE,       /* He uniform:     ±sqrt(6/fan_in)            */
    NMZ_INIT_ORTHOGONAL, /* recurrent layers only: the recurrent matrix
                            (each gate's block) is a random orthogonal
                            matrix, the input matrix Glorot              */
    NMZ_INIT_COUNT
} nmz_init;

typedef enum nmz_loss {
    NMZ_LOSS_MSE = 0,       /* L = (1/rows) Σ_rows ½ Σ_k (y_k − t_k)²          */
    NMZ_LOSS_CROSS_ENTROPY, /* L = −(1/rows) Σ_rows Σ_k t_k log p_k (softmax)  */
    /* losses for forecasting, computed on the host: */
    NMZ_LOSS_HUBER,         /* L = (1/rows) Σ_rows Σ_k h(y_k − t_k), h(e) = ½e² for
                               |e| ≤ δ, δ(|e| − ½δ) beyond (δ = 1 unless set)   */
    NMZ_LOSS_GAUSSIAN_NLL,  /* 2K outputs: K means μ, then K log-variances s; K
                               targets. L = (1/rows) Σ_rows Σ_k ½(s_k + (t_k − μ_k)²·e^(−s_k)),
                               s clamped to [NMZ_GAUSS_LOGVAR_MIN, _MAX]; the constant
                               ½·log(2π) per target is left out              */
    NMZ_LOSS_HEADS,         /* one loss per range of outputs ("heads"), weighted:
                               L = Σ_h w_h · (head h's mean over rows)          */
    NMZ_LOSS_L1,            /* since 2.2.0, an image output's: the mean |y − t| over every
                               value (pixels 0..1)                                */
    NMZ_LOSS_IMAGE_MSE,     /* since 2.2.0, an image output's "mse": the mean (y − t)² over
                               every value (nmz_net_set_loss makes NMZ_LOSS_MSE this on an
                               image output)                                      */
    NMZ_LOSS_COUNT
} nmz_loss;

const char *nmz_act_name(nmz_act a);
const char *nmz_init_name(nmz_init i);
const char *nmz_loss_name(nmz_loss l);
/* Parse names (case-sensitive, a few aliases such as "ce", "lrelu"). */
nmz_status nmz_act_parse(const char *s, nmz_act *out);
nmz_status nmz_init_parse(const char *s, nmz_init *out);
nmz_status nmz_loss_parse(const char *s, nmz_loss *out);

/* ---- losses for forecasting: Huber, Gaussian NLL, per-output heads.
 * Outputs are indexed along the last dimension
 * of the net's output (for dense outputs: output i). */
#define NMZ_HAVE_LOSS_HEADS 1
/* (NMZ_MAX_LOSS_HEADS, 64, is gone since 2.3.0: a loss has any number of heads; size per-head arrays by
 * nmz_net_loss_head_count) */
/* the log-variance s of a gauss output is clamped to this range in the loss
 * and in predictions (σ² from e^-15 ≈ 3.1e-7 to e^15 ≈ 3.3e6) */
#define NMZ_GAUSS_LOGVAR_MIN (-15.0f)
#define NMZ_GAUSS_LOGVAR_MAX 15.0f
typedef enum nmz_head_kind {
    NMZ_HEAD_MSE = 0, /* ½(y − t)² per output, one target per output             */
    NMZ_HEAD_HUBER,   /* h(y − t) per output (δ = `delta`), one target per output    */
    NMZ_HEAD_BCE,     /* logit z, p = sigmoid(z) inside the loss:
                         max(z,0) − z·t + log(1 + e^−|z|) per output (= −t log p − (1−t) log(1−p)) */
    NMZ_HEAD_CE,      /* logits z, p = softmax over the head: −Σ t log p, one-hot targets */
    NMZ_HEAD_GAUSS,   /* 2K outputs (K means, K log-variances), K targets          */
    NMZ_HEAD_L1,      /* since 2.2.0: the mean |y − t| of the outputs (NMZ_LOSS_L1's one head) */
    NMZ_HEAD_IMAGE_MSE, /* since 2.2.0: the mean (y − t)² of the outputs (NMZ_LOSS_IMAGE_MSE's one head) */
    NMZ_HEAD_COUNT
} nmz_head_kind;
const char *nmz_head_kind_name(nmz_head_kind k); /* "mse", "huber", "bce", "ce", "gauss", "l1" */
typedef struct nmz_loss_head {
    nmz_head_kind kind;
    int64_t first;    /* first output of the head                                   */
    int64_t count;    /* outputs (2K for gauss); 0 = every output (a single head)   */
    float weight;     /* w_h >= 0 (1 by default)                                     */
    float delta;      /* huber: δ > 0 (1 by default); 0 for the other kinds          */
    int64_t target_first; /* filled in by the net: the head's target columns        */
    int64_t target_count; /* (outputs, or K for gauss); targets follow the outputs' order */
} nmz_loss_head;
/* Parse a loss as `--loss` spells it:
 *   mse | cross_entropy | ce | huber[:delta=D] | gauss | gaussian_nll | bce | l1
 *   | HEAD,HEAD,...   HEAD = KIND:N[-M][:w=W][:delta=D], KIND = mse huber bce ce gauss
 * heads (may be NULL) receives up to max_heads heads, *n_heads (may be NULL)
 * their number (0 for mse and cross_entropy), all of them even past max_heads
 * (call it with NULL, 0 first to size the array). Syntax only: whether the heads
 * fit a net is checked when they are set on a built net or the net is built. */
nmz_status nmz_loss_spec_parse(const char *spec, nmz_loss *kind, nmz_loss_head *heads, int max_heads, int *n_heads);
/* Scalar activation and its derivative w.r.t. its input z (not softmax). */
float nmz_act_apply(nmz_act a, float z, float alpha);
float nmz_act_derivative(nmz_act a, float z, float alpha);

/* ------------------------------------------------------------------ layers */

typedef struct nmz_layer nmz_layer; /* see neuromz_layer.h */

/* Factories return NULL on failure (see nmz_last_error()). Their sizes (units, filters, kernels, widths, lengths)
 * are int64_t since 2.3.0 (int before); a count of heads stays an int. */
nmz_layer *nmz_layer_dense(int64_t units, nmz_init init);
/* alpha is the negative slope for NMZ_ACT_LEAKY_RELU (ignored otherwise;
 * pass 0 to use the default 0.01). */
nmz_layer *nmz_layer_activation(nmz_act act, float alpha);
/* Convolution over per-sample [C, H, W] input: `filters` kernels of
 * kh × kw, zero padding `pad` (or NMZ_PAD_SAME: output keeps H×W; needs
 * stride 1 and an odd kernel). NMZ_INIT_AUTO = He unless a tanh/sigmoid
 * activation follows. Output [filters, OH, OW], OH = (H + 2·pad − kh)/stride + 1. */
#define NMZ_PAD_SAME (-1)
nmz_layer *nmz_layer_conv2d(int64_t filters, int64_t kh, int64_t kw, int64_t stride, int64_t pad, nmz_init init);
/* How conv2d computes (same results up to float rounding): im2col (default;
 * receptive fields copied into a matrix, then matrix products) or the naive
 * nested loops that mirror the formula. Not saved in model files. */
typedef enum nmz_conv_algo { NMZ_CONV_IM2COL = 0, NMZ_CONV_NAIVE } nmz_conv_algo;
nmz_status nmz_layer_conv2d_set_algo(nmz_layer *l, nmz_conv_algo algo);
/* Max pooling over size × size windows (stride 0 = size), no padding. */
nmz_layer *nmz_layer_maxpool2d(int64_t size, int64_t stride);
/* [d1, d2, ...] → [d1·d2·...] (needed between conv/pool and dense layers). */
nmz_layer *nmz_layer_flatten(void);
/* Inverted dropout: in training each value is zeroed with probability `rate`
 * and the rest scaled by 1/(1−rate); identity in evaluation. */
nmz_layer *nmz_layer_dropout(float rate);
/* Token ids [steps] → vectors [steps, dim] (W is [vocab, dim]). Its input is
 * discrete: no input gradient. The weight gradient is sparse (only rows of
 * tokens that occur are written); optimizers still update the full matrix,
 * so Adam/momentum behave exactly as for a dense parameter. */
nmz_layer *nmz_layer_embedding(int64_t vocab, int64_t dim, nmz_init init);
/* Vanilla RNN over [steps, features] → [steps, units]:
 * h_t = tanh(x_t·W_xh + h_{t−1}·W_hh + b); BPTT inside the layer. With
 * carry on (nmz_net_set_carry / train opts carry_state) h_{−1} is the last
 * hidden state of the previous forward pass, else zeros. AUTO = orthogonal
 * (W_hh orthogonal, W_xh Glorot); XAVIER = Glorot for both. */
nmz_layer *nmz_layer_rnn(int64_t units, nmz_init init);
/* LSTM over [steps, features] → [steps, units]. Gates side by side in
 * W_x [D, 4H], W_h [H, 4H], b [4H], in the order i, f, g, o:
 *   i, f, o = σ(·)   g = tanh(·)   of  x_t·W_x + h_{t−1}·W_h + b
 *   c_t = f ⊙ c_{t−1} + i ⊙ g      h_t = o ⊙ tanh(c_t)
 * The forget-gate bias starts at `forget_bias` (1 is the usual choice: the
 * cell remembers by default). The carried state holds h and c ([B, 2H]).
 * AUTO = orthogonal. */
#define NMZ_LSTM_FORGET_BIAS 1.0f
nmz_layer *nmz_layer_lstm(int64_t units, nmz_init init, float forget_bias);
/* GRU (Cho et al. 2014, reset gate applied to h_{t−1} before the product),
 * gates z, r, n side by side in W_x [D, 3H], W_h [H, 3H], b [3H]:
 *   z = σ(x_t·W_xz + h_{t−1}·W_hz + b_z)      update gate
 *   r = σ(x_t·W_xr + h_{t−1}·W_hr + b_r)      reset gate
 *   ĥ = tanh(x_t·W_xn + (r ⊙ h_{t−1})·W_hn + b_n)   candidate
 *   h_t = z ⊙ h_{t−1} + (1 − z) ⊙ ĥ
 * AUTO = orthogonal. */
nmz_layer *nmz_layer_gru(int64_t units, nmz_init init);
/* 1 for rnn/lstm/gru layers. */
int nmz_layer_is_recurrent(const nmz_layer *l);

/* ---- Transformer building blocks (decoder-only, GPT-style). All work on
 * [steps, D] per sample, i.e. [B, T, D] batches. */
/* Position encoding: y_t = x_t + P[offset + t]. LEARNED: P [max_len, D] is a
 * parameter; SINUSOIDAL: P[t][2i] = sin(t/10000^(2i/D)), P[t][2i+1] = cos(…),
 * fixed. max_len is the context window. With carry on (generation) the
 * offset continues from the previous forward pass. */
typedef enum nmz_posenc { NMZ_POS_LEARNED = 0, NMZ_POS_SINUSOIDAL, NMZ_POS_COUNT } nmz_posenc;
nmz_layer *nmz_layer_posenc(nmz_posenc kind, int64_t max_len);
const char *nmz_posenc_name(nmz_posenc k);
/* LayerNorm over the last dimension: y = g ⊙ (x − μ)/√(σ² + ε) + b, with
 * learnable gain g (starts at 1) and bias b (starts at 0); ε = 1e-5. */
#define NMZ_LAYERNORM_EPS 1e-5f
nmz_layer *nmz_layer_layernorm(void);
/* Multi-head self-attention, `heads` heads of `head_dim` numbers
 * (E = heads·head_dim):  [q | k | v] = x·W_qkv + b_qkv   (W_qkv [D, 3E])
 *   per head: weights = softmax(q·kᵀ/√head_dim) over the positions each one
 *             sees (its mode, below; causal: itself and the earlier ones),
 *             context = weights·v
 *   y = context·W_o + b_o   (W_o [E, D]).
 * head_dim 0 = D/heads. With carry on (generation) the keys and values of
 * earlier forward passes are kept (the KV cache, the layer's state). */
nmz_layer *nmz_layer_attention(int heads, int64_t head_dim);
/* Which positions an attention layer's positions see (`W:attn=MODE` on a
 * block in `new`). CAUSAL: itself and the positions before it (the default:
 * a text model predicts each next character). FULL: every position (an
 * image's squares; such a model cannot generate one position at a time).
 * PREFIX: the sequence's prefix (an image's squares: the positions a layer
 * flagged NMZ_LAYER_PREFIX makes, nmz_ctx.prefix) sees the whole prefix,
 * every later position the prefix and the positions before it; with no
 * prefix it is causal. Saved with the model. Since 2.2.0. */
typedef enum nmz_attn_mode { NMZ_ATTN_CAUSAL = 0, NMZ_ATTN_FULL, NMZ_ATTN_PREFIX, NMZ_ATTN_MODES } nmz_attn_mode;
const char *nmz_attn_mode_name(nmz_attn_mode m);              /* "causal", "full", "prefix" */
nmz_status nmz_attn_mode_parse(const char *s, nmz_attn_mode *out);
/* the mode of an attention layer or a block (before the net is built) */
nmz_status nmz_layer_set_attention_mode(nmz_layer *l, nmz_attn_mode m);
/* an attention layer's or block's mode (a res(...)'s: its block's); -1 without one */
int nmz_layer_attention_mode(const nmz_layer *l);
/* Position-wise feed-forward: y = act(x·W1 + b1)·W2 + b2, act gelu, gelu_tanh or relu. */
nmz_layer *nmz_layer_ffn(int64_t hidden, nmz_act act);
/* Pre-LayerNorm Transformer block (one composite layer):
 *   h = x + dropout(attention(LN1(x)))     y = h + dropout(ffn(LN2(h)))
 * hidden 0 = 4·D; dropout 0 = none. */
nmz_layer *nmz_layer_block(int heads, int64_t head_dim, int64_t ff_hidden, nmz_act act, float dropout);
/* Output projection tied to the net's embedding: z = x·Eᵀ + b, E = the
 * embedding matrix [vocab, D] (shared: one parameter, two uses). The
 * embedding is found when the net is built (the nearest embedding layer
 * before this one); `vocab` must match it. */
nmz_layer *nmz_layer_tied_output(int64_t vocab);
/* The same without the bias (z = x·Eᵀ): GPT-2's LM head (`vocab:tied:nobias`). */
nmz_layer *nmz_layer_tied_output_nobias(int64_t vocab);
/* 1 for attention layers and blocks (they hold a KV cache when carrying), and
 * for a res(...) whose part that carries state is one. */
int nmz_layer_has_attention(const nmz_layer *l);

/* ---- Layers of decoder language models, for imported
 * models (nmz_import) and usable like any layer. Host code: on a device the
 * engine runs them on the CPU. */
/* RMSNorm: y = g ⊙ x / √(mean(x²) + eps) over the last dimension (g starts at 1). */
nmz_layer *nmz_layer_rmsnorm(double eps);
/* Causal self-attention with rotary positions: q = x·Wq [heads·head_dim],
 * k = x·Wk and v = x·Wv [kv_heads·head_dim] (kv_heads divides heads: query
 * head h reads key/value head h / (heads/kv_heads)), q and k turned by their
 * position (pairs i, i + head_dim/2 by p·theta^(−2i/head_dim)), softmax over
 * earlier positions, y = context·Wo. No biases unless bias = 1 (q, k, v).
 * head_dim 0 = D/heads; context = the longest sequence it was made for (0 =
 * not limited). With carry on it keeps a KV cache like attention. */
nmz_layer *nmz_layer_rope_attention(int heads, int kv_heads, int64_t head_dim, double theta, int64_t context, int bias);
/* Gated feed-forward: y = (act(x·W_gate) ⊙ (x·W_up))·W_down, act = silu
 * (gelu = 0) or gelu_tanh (gelu = 1); hidden 0 = 4·D. */
nmz_layer *nmz_layer_glu_ffn(int64_t hidden, int gelu);

/* ---- Layers for time series and convolutions.
 * They are host code: on a device the engine brings their data to the host
 * for each call, so they run on every backend. */
/* Pooling over per-sample [C, H, W] with kh × kw windows and strides sh, sw
 * (0 = the window size), no padding: OH = (H − kh)/sh + 1. MAX keeps the
 * largest value (ties: the first in row-major order) and sends the whole
 * gradient to it; AVG keeps the mean and shares the gradient equally.
 * Square max pooling is also nmz_layer_maxpool2d (the older layer). */
typedef enum nmz_pool { NMZ_POOL_MAX = 0, NMZ_POOL_AVG, NMZ_POOL_COUNT } nmz_pool;
nmz_layer *nmz_layer_pool2d(nmz_pool kind, int64_t kh, int64_t kw, int64_t sh, int64_t sw);
const char *nmz_pool_name(nmz_pool k);
/* Batch normalisation, per feature: [F] inputs per feature, [C, H, W] per
 * channel (over the batch and the H·W positions), [T, F] per last-dim
 * feature (over the batch and the steps).
 *   training:   x̂ = (x − μ_B)/√(σ²_B + ε) with the batch's mean and (biased)
 *               variance; running ← (1 − m)·running + m·batch (the running
 *               variance takes the unbiased batch variance)
 *   evaluation: x̂ = (x − running_mean)/√(running_var + ε)
 *   y = γ ⊙ x̂ + β      (parameters "gamma" starts at 1, "beta" at 0)
 * A training batch with one value per feature has no variance: it is
 * normalised with the running statistics, which are not updated. The
 * running statistics are not parameters: they are stored in the layer's
 * configuration in model files. momentum 0 / eps 0 = the defaults. */
#define NMZ_BATCHNORM_MOMENTUM 0.1f
#define NMZ_BATCHNORM_EPS 1e-5f
nmz_layer *nmz_layer_batchnorm(float momentum, float eps);
/* The running statistics of a batchnorm layer (F values each; NULL before
 * the net is built); returns F, or -1 for other layers. */
int64_t nmz_layer_batchnorm_stats(const nmz_layer *l, const float **mean, const float **var);
/* Residual connection y = x + f(x), f = the n layers in order (a composite
 * layer: it owns them, also when it fails). f must give back x's shape.
 * Parameters are named "f<i>.<name>" (f0.W, f1.b, ...). */
nmz_layer *nmz_layer_residual(int n, nmz_layer *const *layers);
int nmz_layer_residual_count(const nmz_layer *l);             /* parts of f, or 0 */
nmz_layer *nmz_layer_residual_part(const nmz_layer *l, int i); /* part i, or NULL  */
/* [T, H] → [H]: the last time step (a forecaster's summary of a sequence). */
nmz_layer *nmz_layer_last_step(void);
/* [T, H] → [H]: the mean over the time steps. */
nmz_layer *nmz_layer_time_mean(void);
/* [C, H, W] → [P, C·k·k]: the image cut into k×k squares (H and W multiples
 * of k), P = (H/k)·(W/k) in reading order, each square one row; a dense
 * layer after it maps every square to a vector (`N:patch:k=K`). Since 2.2.0. */
nmz_layer *nmz_layer_patches(int64_t k);
/* [L, C·k·k] → [C, H, W]: a join's image positions laid back out as the image (the inverse of patches, H and W
 * multiples of k): the P = (H/k)·(W/k) squares from position `at` on (at < 0: L + at, counted from the end), the
 * other positions dropped (`C:unpatch:k=K`, after a dense layer to C·k·k on every position). Since 2.2.0. */
nmz_layer *nmz_layer_unpatch(int64_t k, int64_t C, int64_t H, int64_t W, int64_t at);
/* join( A + B + ... ): several inputs made one sequence (since 2.2.0). Each branch is its input's shape — an image
 * [C, H, W], or a text {NMZ_ANY_LENGTH} (exactly one branch) — and its layers, which turn it into a sequence
 * [L, D]; every branch ends at the same width D. A sample is the branches' inputs one after the other in one row
 * (an image's C·H·W values, then the text's ids); the output is their sequences one after the other, [ΣL, D]. The
 * positions before the text are the prefix an attn=prefix block lets see one another. The join takes the layers
 * over (also when it fails). */
typedef struct nmz_join_branch {
    int rank;
    int64_t shape[NMZ_MAX_RANK];
    int n_layers;
    nmz_layer **layers;
} nmz_join_branch;
nmz_layer *nmz_layer_join(int n, const nmz_join_branch *branches);
int nmz_layer_join_count(const nmz_layer *l);                               /* its branches, 0 for another layer */
const nmz_join_branch *nmz_layer_join_branch(const nmz_layer *l, int i);    /* branch i, or NULL */
/* Free a layer that was NOT added to a net. */
void nmz_layer_free(nmz_layer *l);

const char *nmz_layer_type(const nmz_layer *l);
/* One-line description, e.g. "dense 2→4 (xavier)". Returns the length it needs, like snprintf (since 2.3.0;
 * void before). */
int nmz_layer_describe(const nmz_layer *l, char *buf, size_t n);
int nmz_layer_param_count(const nmz_layer *l);
/* Parameter i: name ("W", "b"), value and gradient tensors. A net holds
 * gradients once it trains: nmz_layer_param_grad is NULL until the net's
 * first backward pass (since 2.1.0; before, a zero tensor). */
const char *nmz_layer_param_name(const nmz_layer *l, int i);
nmz_tensor *nmz_layer_param_value(nmz_layer *l, int i);
nmz_tensor *nmz_layer_param_grad(nmz_layer *l, int i);
/* For activation layers: which function (else -1). */
int nmz_layer_activation_kind(const nmz_layer *l);
/* For dense layers: the init actually used (AUTO resolved after build), else -1. */
int nmz_layer_dense_init(const nmz_layer *l);
/* Same for any layer with initialised weights (dense, conv2d), else -1. */
int nmz_layer_init_used(const nmz_layer *l);
/* Output size per sample (product of the per-sample output shape). */
int64_t nmz_layer_output_size(const nmz_layer *l);
int64_t nmz_layer_input_size(const nmz_layer *l);

/* ------------------------------------------------------------- safetensors */

/* Hugging Face's .safetensors files: a JSON header of
 * names, dtypes, shapes and offsets, then the raw little-endian tensors.
 * Tensors are read one at a time; F32, F16 and BF16 become float32. */
typedef struct nmz_safetensors nmz_safetensors;
#define NMZ_HAVE_SAFETENSORS 1
nmz_status nmz_safetensors_open(nmz_safetensors **out, const char *path);
void nmz_safetensors_close(nmz_safetensors *st);
int nmz_safetensors_count(const nmz_safetensors *st);
const char *nmz_safetensors_name(const nmz_safetensors *st, int i);
int nmz_safetensors_find(const nmz_safetensors *st, const char *name); /* index, -1 if absent */
/* rank, shape (up to 8 dimensions) and dtype ("F32", "F16", "BF16", …) of tensor i */
nmz_status nmz_safetensors_info(const nmz_safetensors *st, int i, int *rank, int64_t shape[8], const char **dtype);
/* tensor i as float32 into out[0..count) (count must be its number of values) */
nmz_status nmz_safetensors_read_f32(const nmz_safetensors *st, int i, float *out, size_t count);

/* --------------------------------------------------------------- the net */

typedef struct nmz_net nmz_net;
typedef struct nmz_dataset nmz_dataset; /* defined below */
typedef struct nmz_vocab nmz_vocab;     /* defined below */
typedef struct nmz_bpe nmz_bpe;         /* byte-level BPE, below */

/* Training configuration (also stored inside each model). */
typedef struct nmz_epoch_info {
    int epoch;           /* 1-based                                  */
    double loss;         /* loss over the whole training set (see measured_in_training) */
    double accuracy;     /* NaN when not meaningful (regression)        */
    float learning_rate; /* η used in this epoch (after the schedule) */
    double val_loss;     /* loss on the validation split (NaN without one) */
    double val_accuracy;
    int64_t clipped_batches; /* batches whose gradients were clipped this epoch (an int64_t since 2.3.0) */
    int improved;        /* 1 if this is the best validation loss so far */
    /* with nmz_train_opts.output_metrics and a validation split, the ROC AUC of each
     * output of the bce heads on it (NaN for another head's output, and for an output whose validation
     * targets are all 0 or all 1): val_auc[k] for output k, n_val_auc of them; NULL / 0 otherwise */
    const double *val_auc;
    int64_t n_val_auc;
    /* Since 2.2.0: with val_auc, each of those outputs' accuracy (p >= 0.5) on the validation split, n_val_auc of
     * them (NaN for another head's output); val_accuracy is their mean */
    const double *val_output_accuracy;
    /* Since 2.2.0: an image-output model's PSNR (dB) of its outputs clipped to 0..1 against the targets, on the
     * training and the validation data (NaN otherwise) */
    double psnr, val_psnr;
    /* Since 2.3.0: 1 when loss and accuracy are the ones measured as the epoch trained (its mini-batches' losses,
     * weighted by their samples, and their right answers) instead of a pass over the training data after it: a run
     * of one epoch, unless its loss is computed on the host (huber, gaussian_nll, heads) or it has an image output;
     * the validation is the same either way */
    int measured_in_training;
    /* Since 2.3.0 (round 6a): with nmz_train_opts.val_part_rows, each validation part's loss and accuracy (NaN as
     * val_loss and val_accuracy would be for it alone), n_val_parts of them, in the order given; val_loss and
     * val_accuracy are the whole set's. NULL / 0 otherwise. Valid during the callback. */
    const double *val_part_loss;
    const double *val_part_accuracy;
    int n_val_parts;
} nmz_epoch_info;

typedef struct nmz_batch_info {
    int epoch;        /* 1-based                               */
    int64_t batch;     /* 1-based index within the epoch        */
    int64_t n_batches; /* mini-batches per epoch                */
    double loss;      /* loss of this mini-batch (before update) */
    double grad_norm; /* global gradient norm before clipping (NaN if clipping is off) */
    int clipped;      /* 1 if the gradients were scaled down    */
    float learning_rate; /* η used for this batch's update      */
} nmz_batch_info;

/* Return non-zero from a callback to stop training early. Where the steps are queued on a device
 * (see the graphs above) on_batch comes one step late, and a stop takes effect after the step already
 * queued behind that batch (applied, without a callback of its own). */
typedef int (*nmz_epoch_fn)(const nmz_epoch_info *info, void *user);
typedef int (*nmz_batch_fn)(const nmz_batch_info *info, void *user);

/* Since 2.3.0: a checkpoint inside an epoch. A program asks for one with nmz_train_checkpoint_request (from
 * on_batch, say); the run takes it at the end of the update that batch is in, with nothing queued on the device,
 * and calls on_checkpoint with the net: the weights then hold exactly the epoch's first `batch` mini-batches, and a
 * file saved from on_checkpoint (nmz_net_save) holds what a resume needs to go on exactly as if the run had not
 * stopped: the position, the generator's state at the start of the epoch's part (its order is drawn again from
 * it), and the epoch's measured sums so far. Training that file again with resume_epoch and resume_batch at its
 * position (nmz_net_checkpoint_position) gives the same weights, bit for bit, as the run without the stop, on the
 * same backend (with carry_state the recurrent state starts again at the position). A request in an epoch's last
 * update lapses: on_epoch comes then. Return non-zero to stop the run, as from on_batch. */
typedef struct nmz_checkpoint_info {
    int epoch;     /* the epoch it is in, 1-based */
    int64_t batch;     /* its mini-batches the weights hold (1 .. n_batches - 1) */
    int64_t n_batches; /* mini-batches per epoch */
} nmz_checkpoint_info;
typedef int (*nmz_checkpoint_fn)(const nmz_checkpoint_info *info, nmz_net *net, void *user);

/* Since 2.2.0: what a training run is doing. After an epoch's mini-batches (which on_batch reports) it measures
 * the epoch: a pass over the training data (the epoch's loss), then one over the validation data; with a
 * validation set it may then go back to the best epoch's weights and measure them again. on_phase reports these
 * passes as they go, a few times per pass at most every chunk of samples: done of total samples (both 0 when a
 * pass starts). Return non-zero to stop the run (as from on_batch): the pass ends at once. */
typedef enum nmz_train_phase {
    NMZ_PHASE_TRAINING = 0, /* the epoch's mini-batches (reported by on_batch, not on_phase) */
    NMZ_PHASE_EVALUATING,   /* the loss over the training data                                */
    NMZ_PHASE_VALIDATING    /* the loss over the validation data                              */
} nmz_train_phase;

typedef struct nmz_phase_info {
    int epoch;             /* 1-based                                           */
    nmz_train_phase phase;
    int64_t done, total;   /* samples of this pass measured, and all of them (long long before 2.3.0) */
} nmz_phase_info;

typedef int (*nmz_phase_fn)(const nmz_phase_info *info, void *user);

typedef enum nmz_optimizer {
    NMZ_OPT_SGD = 0, /* v ← μ·v − η·g ; w ← w + v                                 */
    NMZ_OPT_ADAM,    /* m ← β1·m + (1−β1)·g ; v ← β2·v + (1−β2)·g²
                        w ← w − η·m̂/(√v̂ + ε), m̂ = m/(1−β1^t), v̂ = v/(1−β2^t)      */
    NMZ_OPT_ADAMW,   /* Adam + decoupled weight decay (Loshchilov & Hutter 2019):
                        w ← w − η·(m̂/(√v̂ + ε) + λ·w), λ = weight_decay, applied
                        only to weight matrices unless decay_all is set      */
    NMZ_OPT_COUNT
} nmz_optimizer;

typedef enum nmz_schedule {
    NMZ_SCHED_CONSTANT = 0, /* η_e = η                                               */
    NMZ_SCHED_STEP,         /* η_e = η · γ^floor((e−1)/step_size)                     */
    NMZ_SCHED_COSINE,       /* η_e = η_min + ½(η − η_min)(1 + cos(π·(e−1)/max_epochs)) */
    NMZ_SCHED_WARMUP_COSINE, /* per BATCH s = 1..S (S = max_epochs · batches per epoch),
                                W = warmup_steps:  s ≤ W: η·s/W
                                else η_min + ½(η − η_min)(1 + cos(π·(s−W−1)/(S−W))) */
    NMZ_SCHED_STEPS,        /* η_e = lr_steps[i] for the i-th run of lr_step_epochs[i]
                               epochs (the last one, or one of 0 epochs, lasts to the end) */
    NMZ_SCHED_COUNT
} nmz_schedule;

typedef struct nmz_train_opts {
    int max_epochs;      /* hard limit                                  */
    int64_t batch_size;  /* 1 = online SGD, >= n = full batch           */
    float learning_rate; /* η (initial value when a schedule is used)   */
    float momentum;      /* μ in [0, 1); 0 = plain SGD (SGD only)       */
    int shuffle;         /* reshuffle samples every epoch (1/0)         */
    double target_loss;  /* stop when whole-set loss <= this            */
    nmz_optimizer optimizer;
    float beta1, beta2, epsilon; /* Adam (defaults 0.9, 0.999, 1e-8)    */
    nmz_schedule schedule;
    int step_size;       /* NMZ_SCHED_STEP: epochs between decays       */
    float gamma;         /* NMZ_SCHED_STEP: decay factor                */
    float min_lr;        /* the cosine schedules: final learning rate (see min_lr_fraction) */
    float val_fraction;  /* hold out the LAST fraction of the samples for
                            validation (0 = none); reported every epoch   */
    float clip_norm;     /* > 0: scale all gradients down so their global
                            L2 norm is at most this (0 = off)             */
    int carry_state;     /* recurrent nets: consecutive batches continue
                            the same streams and the hidden state is
                            carried over (truncated BPTT); no shuffling   */
    int64_t seq_len;     /* text: time steps per training sequence (used
                            by the loaders/CLI, stored with the model)   */
    int patience;        /* > 0 with a validation split: stop after this
                            many epochs without a new best validation
                            loss (early stopping); 0 = off. With a
                            validation split the run always ends with
                            the best validation epoch's weights (since
                            2.2.0; before, only with patience)           */
    float weight_decay;  /* NMZ_OPT_ADAMW: λ (0 = plain Adam)           */
    int decay_all;       /* AdamW: 1 = decay every parameter; 0 (default) =
                            only weight matrices — not biases, LayerNorm
                            gains/biases, embeddings or position tables  */
    int64_t warmup_steps; /* NMZ_SCHED_WARMUP_COSINE: batches of linear
                            warm-up from 0 to the learning rate (see
                            warmup_fraction)                              */
    /* NMZ_SCHED_STEPS: the rates and how many epochs each lasts (0: to the end), n_lr_steps of them (1 or more).
     * Since 2.3.0 any number (before: at most 16, in arrays of the struct, NMZ_MAX_LR_STEPS), in lists the options
     * point to. Who owns them:
     * - nmz_lr_steps_set, nmz_lr_steps_parse, nmz_train_option's --lr-steps and nmz_train_opts_copy allocate
     *   them into the options, which own them: nmz_train_opts_free gives them back. Setting new steps gives back
     *   the options' old ones.
     * - A net holds one list of its own (nmz_net_set_train_config, nmz_net_set_train_setting, a loaded file's,
     *   new's): replaced (the old one freed) when its steps change, freed with the net. A copy by value of
     *   *nmz_net_train_config(net) reads the net's list: valid only until the net's steps next change or the
     *   net is freed (nmz_train_opts_free on it frees nothing of the net's). To keep them longer (an undo), take
     *   a copy of its own with nmz_train_opts_copy.
     * - Options written into the net's configuration through nmz_net_train_config stay the program's (the net
     *   reads their lists and never frees them): use nmz_net_set_train_config, then nmz_train_opts_free, to
     *   store options with steps.
     * - A copy by value shares the lists of the options it was copied from: free (or set new steps into) only
     *   one of them, and use neither after.
     * - A program may point them at arrays of its own (lr_steps_own NULL): nmz_train_opts_free leaves those. */
    int64_t n_lr_steps;
    const float *lr_steps;
    const int *lr_step_epochs;
    void *lr_steps_own; /* the library's: who owns the lists above (NULL: nobody, or the program); never set it */
    nmz_epoch_fn on_epoch;
    nmz_batch_fn on_batch;
    void *user;          /* passed to both callbacks                    */
    int output_metrics;  /* 1: each epoch's nmz_epoch_info.val_auc and val_output_accuracy (one more pass
                            over the validation split); 0 (default): none */
    /* Since 2.1.0: the schedule relative to the run (0, the default: min_lr and warmup_steps as they are).
     * min_lr_fraction in (0, 1]: the cosine schedules end at this fraction of the run's learning_rate.
     * warmup_fraction in (0, 1]: NMZ_SCHED_WARMUP_COSINE warms up over this fraction of the run's updates
     * (max_epochs times the batches of an epoch), at least 10 batches and at most all of them.
     * Training sets min_lr and warmup_steps from them when it starts (nmz_train_resolve). A value the caller sets
     * wins over a share stored with the model: options copied from nmz_net_train_config with warmup_steps (or
     * min_lr) changed and the fraction left as stored train with that value, as a program written for 2.0 expects. */
    float min_lr_fraction;
    float warmup_fraction;
    nmz_phase_fn on_phase; /* since 2.2.0: the passes after each epoch (nmz_phase_info), with user; NULL = none */
    /* Since 2.2.0: gradient accumulation. Each update of the weights takes the mean gradient of `accumulate`
     * mini-batches, so it sees batch_size x accumulate samples in the memory of one mini-batch (the last update of
     * an epoch takes the mini-batches left). 0 or 1: every mini-batch updates. The schedules count updates. */
    int accumulate;
    /* Since 2.2.0: this run as a share of a longer schedule (the stages of a plan, each a run): it covers
     * [schedule_from, schedule_from + schedule_span) of it, as fractions of its updates, so a warm-up happens once,
     * at the plan's start, and the decay goes on over all the stages; a warm-up or an end rate given as a share is a
     * share of the whole schedule, a warm-up in batches is counted from its start. schedule_span 0 (the default):
     * the run is the whole schedule. */
    float schedule_from, schedule_span;
    /* Since 2.2.0: a run resumed from a checkpoint. resume_epoch (1-based; 0 = from the start) is the epoch it starts
     * in, resume_batch the mini-batches of that epoch done before (skipped: the epoch's other ones train, in a new
     * order). The epochs keep their numbers and the schedule its place; the best epoch is chosen among the epochs
     * run since. */
    int resume_epoch;
    int64_t resume_batch;
    nmz_checkpoint_fn on_checkpoint; /* since 2.3.0: a checkpoint asked for (above), with user; NULL = none */
    /* Since 2.3.0 (round 6a): a validation set (nmz_net_train_val, nmz_net_train_parts' val) joined from several
     * (nmz_dataset_concat): the rows of each part, in order, n_val_parts of them adding up to its rows. Each epoch
     * then reports every part's loss and accuracy (nmz_epoch_info.val_part_loss) from the one validation pass,
     * which runs part by part (a recurrent state carried through the set starts again at each part). NULL / 0
     * (the default): one set. Never stored with the net. */
    const int64_t *val_part_rows;
    int n_val_parts;
} nmz_train_opts;

typedef struct nmz_train_result {
    int epochs;      /* epochs actually run                          */
    double loss;     /* final whole-set loss (see measured_in_training) */
    double accuracy; /* final accuracy, NaN when not meaningful       */
    int converged;   /* 1 if loss <= target_loss                      */
    int stopped;     /* 1 if the on_epoch callback asked to stop      */
    double val_loss; /* final validation loss (NaN without a split)   */
    double val_accuracy;
    int best_epoch;  /* with a validation split: the epoch whose weights the net has now, the best validation
                        loss's (since 2.2.0 whether or not patience is set); 0 without one, or when the run
                        stopped before its first epoch was validated */
    int64_t norm_fit_rows; /* rows the input normalization was fitted on in this
                          run (0 = it was fitted before, or there is none) */
    int early_stopped; /* 1: patience ended the run (that many epochs without a better validation
                          loss) before max_epochs; a run that reaches max_epochs is 0, even when it
                          kept an earlier best epoch */
    int64_t n_train, n_val; /* samples that trained and that validated (all parts) */
    int val_random;     /* 1: the validation samples were taken at random (items), not the
                           end of the data */
    double psnr, val_psnr; /* since 2.2.0: an image output's (nmz_epoch_info), the kept epoch's; NaN otherwise */
    int measured_in_training; /* since 2.3.0: loss and accuracy measured as the epoch trained (nmz_epoch_info): a
                                 run of one epoch, which also keeps no copy of its weights (they are the best) */
} nmz_train_result;

/* Library defaults (not tuned for any dataset). Options the steps' calls take (nmz_lr_steps_set and _parse,
 * nmz_train_option, nmz_train_opts_free) start from these or from a copy of options that did (since 2.3.0 they read
 * lr_steps_own, which must not be left unset). */
nmz_train_opts nmz_train_defaults(void);
/* Learning rate for epoch e (1-based) under o's schedule (for the per-batch
 * NMZ_SCHED_WARMUP_COSINE: the base rate η). */
float nmz_schedule_lr(const nmz_train_opts *o, int epoch);
/* Learning rate for batch `step` (1-based) of `total` batches in the whole
 * run: NMZ_SCHED_WARMUP_COSINE per batch; other schedules give
 * nmz_schedule_lr of the epoch that batch falls in (`per_epoch` batches). */
float nmz_schedule_lr_step(const nmz_train_opts *o, int64_t step, int64_t total, int64_t per_epoch);
/* The batches of an epoch for these options over these parts, as nmz_net_train_val and nmz_net_train_parts count
 * them (val: a separate validation set, so every sample trains; else val_fraction of each part validates;
 * carry_state leaves out what does not fill a batch). Since 2.1.0. */
int64_t nmz_train_batches(const nmz_train_opts *o, const nmz_dataset *const *parts, int n_parts,
                          const nmz_dataset *val);
/* What a run of `updates` batches in all (max_epochs times nmz_train_batches) will do: min_lr_fraction and
 * warmup_fraction turned into min_lr and warmup_steps, the fractions then 0. Training does this when it starts;
 * a program calls it to say exactly what the run will do (nmz_train_describe of the result). Since 2.1.0. */
void nmz_train_resolve(nmz_train_opts *o, int64_t updates);
/* Since 2.2.0: the updates of the schedule a run with `batches_per_epoch` mini-batches an epoch is in: its own
 * (max_epochs times its updates an epoch, accumulate mini-batches each), or the plan's it is a share of
 * (schedule_span); what nmz_train_resolve takes for this run */
int64_t nmz_train_schedule_updates(const nmz_train_opts *o, int64_t batches_per_epoch);
const char *nmz_optimizer_name(nmz_optimizer o);
const char *nmz_schedule_name(nmz_schedule s);
nmz_status nmz_optimizer_parse(const char *s, nmz_optimizer *out);
nmz_status nmz_schedule_parse(const char *s, nmz_schedule *out);
/* "1e-3x3,3e-4x3,1e-4": RATExEPOCHS items (the last may leave out xEPOCHS:
 * it lasts to the end), as many as the text has (2.3.0; at most 16 before); sets schedule = NMZ_SCHED_STEPS, the
 * steps, and learning_rate = the first rate */
nmz_status nmz_lr_steps_parse(const char *s, nmz_train_opts *o);
/* The same from n rates (> 0) and their epochs (>= 0; 0: to the end), copied into lists the options own (since
 * 2.3.0: what writing into the arrays lr_steps and lr_step_epochs did before). Both give back the lists the options
 * owned before; a refused call leaves the options as they were. */
nmz_status nmz_lr_steps_set(nmz_train_opts *o, int64_t n, const float *rates, const int *epochs);
/* Gives back what the options own (the steps' lists, when nmz_lr_steps_set, nmz_lr_steps_parse or nmz_train_option
 * allocated them into these options) and clears n_lr_steps, lr_steps and lr_step_epochs; a net's lists and a
 * program's own arrays are left alone. NULL is fine. Since 2.3.0 */
void nmz_train_opts_free(nmz_train_opts *o);
/* *dst = *src with lists of its own (since 2.3.0): dst owns copies of src's steps (none if src has none), freed with
 * nmz_train_opts_free, and does not depend on src or on a net src was read from. dst's earlier contents are not read
 * (free them first if they own lists); dst and src are different options. On failure dst is left as it was.
 * An undo of a net's configuration: nmz_train_opts_copy(&saved, nmz_net_train_config(net)); change the net; to
 * restore, nmz_net_set_train_config(net, &saved); then (restored or not) nmz_train_opts_free(&saved). */
nmz_status nmz_train_opts_copy(nmz_train_opts *dst, const nmz_train_opts *src);

/* Input normalization, fitted on training data and stored with the model:
 * x' = (x − offset_g) · scale_g, one (offset, scale) per group g: per
 * channel for [C,H,W] inputs, per feature otherwise.
 *   min-max: offset = min, scale = 1/(max − min)   → values in [0, 1]
 *   z-score: offset = mean, scale = 1/std          → mean 0, std 1
 * (scale = 1 when max = min or std = 0). */
typedef enum nmz_norm { NMZ_NORM_NONE = 0, NMZ_NORM_MINMAX, NMZ_NORM_ZSCORE, NMZ_NORM_COUNT } nmz_norm;
const char *nmz_norm_name(nmz_norm n);
nmz_status nmz_norm_parse(const char *s, nmz_norm *out);

/* Groups of the normalization: one (offset, scale) per channel (the
 * default: the first dimension of [C,H,W] samples, the last of [T,F] or
 * [F] samples) or per feature (every input value its own). Set before
 * fitting; changing it drops a fitted normalization. Saved with the model
 * (as the group count). */
typedef enum nmz_norm_groups { NMZ_NORM_GROUPS_CHANNEL = 0, NMZ_NORM_GROUPS_FEATURE } nmz_norm_groups;
nmz_status nmz_net_set_normalization_groups(nmz_net *net, nmz_norm_groups g);
nmz_norm_groups nmz_net_normalization_groups(const nmz_net *net);

/* Create an empty network for samples of the given per-sample shape. */
nmz_status nmz_net_create(nmz_net **out, int input_rank, const int64_t *input_shape,
                          uint64_t seed);
void nmz_net_free(nmz_net *net);

/* Append a layer. The net ALWAYS takes ownership, also on failure. */
nmz_status nmz_net_add(nmz_net *net, nmz_layer *layer);
/* Convenience: Dense(units, init) followed by Activation(act) (no activation
 * layer is added for NMZ_ACT_LINEAR). */
nmz_status nmz_net_add_dense(nmz_net *net, int64_t units, nmz_act act, nmz_init init);
nmz_status nmz_net_set_loss(nmz_net *net, nmz_loss loss);
/* Freeze the architecture, validate it and initialise parameters. Called
 * implicitly by forward/train/save; explicit calls are allowed. */
nmz_status nmz_net_build(nmz_net *net);
/* Re-initialise all parameters (new random weights) with a new seed. */
nmz_status nmz_net_reinit(nmz_net *net, uint64_t seed);
/* Add `add` Transformer blocks after the last one, made as it is. Each new block passes its input through
 * unchanged (the weights that write into the residual stream start at zero; the others as a new block's), so the
 * net computes what it did. The parameters there were keep their optimizer state; the new ones start without
 * (zero). A net without blocks is refused. */
nmz_status nmz_net_grow(nmz_net *net, int add);
/* A seed of its own (the clock, an address and a counter, mixed), below 10^12 so it can be typed back: what
 * nmz_model_new uses without --seed, for new weights each time. */
uint64_t nmz_random_seed(void);

int nmz_net_layer_count(const nmz_net *net);
nmz_layer *nmz_net_layer(nmz_net *net, int i);
int64_t nmz_net_input_size(const nmz_net *net);  /* per sample */
int64_t nmz_net_output_size(const nmz_net *net); /* per sample */
nmz_loss nmz_net_loss_kind(const nmz_net *net);
int64_t nmz_net_param_count(const nmz_net *net); /* total scalar parameters (a size_t before 2.3.0) */
/* The bytes that its parameters' values take, as they are kept (also of a structure-only net, whose values are not
 * there: what they would take). */
size_t nmz_net_param_bytes(const nmz_net *net);
int nmz_net_is_built(const nmz_net *net);
int64_t nmz_net_step(const nmz_net *net); /* number of backward passes so far */
/* Stored training configuration (saved with the model); never NULL for a
 * valid net. Callbacks in it are not saved. Options written through this pointer are copied by value: their steps'
 * lists stay the program's, to keep as long as the net reads them; nmz_net_set_train_config copies them instead. */
nmz_train_opts *nmz_net_train_config(nmz_net *net);
/* The net's stored configuration set to *o, its steps copied into lists of the net's (freed with the net; since
 * 2.3.0). The program keeps *o and its lists: it may free them after (nmz_train_opts_free). */
nmz_status nmz_net_set_train_config(nmz_net *net, const nmz_train_opts *o);

/* Request a normalization; it is fitted by the next nmz_net_train (or
 * explicitly with nmz_net_fit_normalization) and then frozen. Forward and
 * predict apply it automatically. NMZ_NORM_NONE removes it. */
nmz_status nmz_net_set_normalization(nmz_net *net, nmz_norm kind);
nmz_status nmz_net_fit_normalization(nmz_net *net, const nmz_dataset *ds);
/* Kind, whether fitted, and the per-group parameters (NULL if not fitted). */
nmz_norm nmz_net_normalization(const nmz_net *net, int *fitted, int64_t *groups, const float **offset,
                               const float **scale);

/* Class names for classification outputs (copied). */
nmz_status nmz_net_set_class_names(nmz_net *net, int n, const char *const *names);
int nmz_net_class_count(const nmz_net *net);
const char *nmz_net_class_name(const nmz_net *net, int i);

/* ----------------------------------------------------------------- compute */

/* Forward a batch x of shape [B, input_shape...]. *y points to the net's
 * output buffer (valid until the next forward). */
nmz_status nmz_net_forward(nmz_net *net, const nmz_tensor *x, const nmz_tensor **y);
/* Same with an explicit mode: training = 1 activates dropout (and consumes
 * the net's PRNG); nmz_net_forward uses evaluation mode (training = 0). */
nmz_status nmz_net_forward_mode(nmz_net *net, const nmz_tensor *x, int training, const nmz_tensor **y);
/* Single sample convenience: x has input_size floats, y receives output_size. */
nmz_status nmz_net_predict(nmz_net *net, const float *x, float *y);
/* ---- the losses for forecasting on a net */
/* Set the loss from a spec (any loss nmz_net_set_loss sets, and the
 * parameterised ones). nmz_net_set_loss(NMZ_LOSS_HUBER) means δ = 1;
 * NMZ_LOSS_GAUSSIAN_NLL every output; NMZ_LOSS_HEADS needs this or _heads. */
nmz_status nmz_net_set_loss_spec(nmz_net *net, const char *spec);
/* Set a list of heads (kind NMZ_LOSS_HEADS): every output must belong to
 * exactly one head (checked now on a built net, else when it is built). */
nmz_status nmz_net_set_loss_heads(nmz_net *net, int n, const nmz_loss_head *heads);
/* The loss as a spec string ("mse", "huber:delta=2", "mse:0-3,bce:4:w=0.5", ...);
 * returns the length it needs, like snprintf. */
int nmz_net_loss_spec(const nmz_net *net, char *buf, size_t n);
/* Heads of the loss: 0 for mse and cross_entropy, 1 for huber and
 * gaussian_nll (over every output), n for a list of heads. */
int nmz_net_loss_head_count(const nmz_net *net);
nmz_status nmz_net_loss_head(const nmz_net *net, int i, nmz_loss_head *out);
/* Target values per sample the loss reads: nmz_net_output_size for mse,
 * cross_entropy, huber and heads without gauss; a gauss range of 2K outputs
 * reads K. The data set's n_outputs must equal it. */
int64_t nmz_net_target_size(const nmz_net *net);
/* Predictions with the loss's links: nmz_net_predict applies
 * them for huber (none), gaussian_nll and heads — bce: sigmoid(z); ce head:
 * softmax over the head; gauss: the K means, then the K standard deviations
 * σ = e^(s/2) (s clamped) — and is unchanged for mse and cross_entropy. The
 * raw outputs (logits, log-variances): nmz_net_predict_raw and nmz_net_forward.
 * nmz_net_output_links applies the links to `rows` raw output rows (from
 * nmz_net_forward) into out (out may equal raw). */
nmz_status nmz_net_predict_raw(nmz_net *net, const float *x, float *y);
nmz_status nmz_net_output_links(const nmz_net *net, size_t rows, const float *raw, float *out);
/* Loss of the last forward pass against target t (same shape as output;
 * the last dimension is nmz_net_target_size's per row). */
nmz_status nmz_net_compute_loss(nmz_net *net, const nmz_tensor *t, double *loss);
/* Backward pass for the last forward: zeroes all gradients, then computes
 * every gradient (nothing is updated). Optionally returns the loss. */
nmz_status nmz_net_backward(nmz_net *net, const nmz_tensor *t, double *loss);
/* The same, but not a training step: nmz_net_step is left as it was (a view
 * a trace computes besides the real pass, e.g. the last position's loss
 * alone). */
nmz_status nmz_net_backward_view(nmz_net *net, const nmz_tensor *t, double *loss);
/* Apply one SGD/momentum step using the current gradients:
 *   v ← μ·v − η·g ;  w ← w + v */
nmz_status nmz_net_update(nmz_net *net, float learning_rate, float momentum);
/* Emit the UPDATE trace events nmz_net_update would emit, without changing
 * any weight or velocity (for "what would this step do?" teaching views). */
nmz_status nmz_net_preview_update(nmz_net *net, float learning_rate, float momentum);
/* One optimizer step with o's optimizer (SGD+momentum or Adam) at the given
 * learning rate. Optimizer state (velocity or Adam moments and step t) is
 * kept in the net; switching optimizer resets it. */
nmz_status nmz_net_optimizer_step(nmz_net *net, const nmz_train_opts *o, float learning_rate);
nmz_status nmz_net_optimizer_preview(nmz_net *net, const nmz_train_opts *o, float learning_rate);
/* Which optimizer the stored state belongs to (-1: none yet) and Adam's t. */
int nmz_net_optimizer_state(const nmz_net *net, int64_t *t);
/* Scale all gradients so that their global L2 norm sqrt(Σ g²) is at most
 * max_norm (no change if it already is). *norm receives the norm before
 * clipping, *scale the factor applied (1 = unchanged). Traced as an
 * update-phase event of type "clip". */
nmz_status nmz_net_clip_gradients(nmz_net *net, double max_norm, double *norm, double *scale);

/* Recurrent state: with carry on, recurrent layers start every forward pass
 * from the state the previous one ended in; reset forgets it (zeros). */
void nmz_net_set_carry(nmz_net *net, int on);
void nmz_net_reset_state(nmz_net *net);
/* 1 if the input has a NMZ_ANY_LENGTH time dimension. */
int nmz_net_is_sequence(const nmz_net *net);
/* Context window (positions) of a Transformer: the smallest max_len of its
 * position-encoding layers; 0 if it has none (no limit). */
int64_t nmz_net_context_length(const nmz_net *net);
/* Since 2.3.0 (round 6a): the model's kind in one word, for lists: "diffusion" (text to image), "image-text" (a
 * join model: an image and a text in, text out), "text" (a text model: characters or tokens), "image" (an image
 * out), "series" (a time series STEPSxFEATURES in), "classifier" (cross-entropy, or a heads loss with a bce or ce
 * head), "regression" (anything else); "" for NULL. With a text model's context: nmz_net_context_length (0 for a
 * recurrent one, which reads any length; its training sequence is nmz_net_train_config(net)->seq_len). */
const char *nmz_net_kind_name(const nmz_net *net);
/* a join model's image (its first image branch): C, H, W, and the positions before the text (the image's squares).
 * 1, or 0 for a model without one */
int nmz_net_image_input(const nmz_net *net, int64_t *c, int64_t *h, int64_t *w, int64_t *prefix);
/* Since 2.2.0: an image-output model's output (C:out after image layers): 1 with its channels, height and width
 * (any may be NULL), else 0 */
int nmz_net_image_output(const nmz_net *net, int64_t *c, int64_t *h, int64_t *w);
/* A net kept between uses (a server's model cache). Neither
 * computes; call them only while no thread computes on the net.
 * nmz_net_release_device: the net's device memory back (its parameters
 * and optimizer state to the host first; activations and caches are
 * dropped). The next use on a device uploads again. Call it before
 * nmz_backend_release_idle, so no tensor of this net holds the context.
 * nmz_net_host_bytes: the host memory its tensors hold now (parameters,
 * gradients, optimizer state, activations, the layers' buffers). */
nmz_status nmz_net_release_device(nmz_net *net);
/* The memory training still needs, in bytes, beyond what the net holds, for
 * batches of `batch` samples (sequences of seq_len positions; 0 = the
 * configured length): each layer's buffers and the values it keeps for the
 * backward pass, the activations and their gradients, the batch, the
 * evaluation's chunks and the backend's work space, as a pass shapes them;
 * and the gradients and the optimizer's state (the net's configured
 * optimizer) it does not hold yet, with, on a device, the weights it does
 * not hold there. Saturates at SIZE_MAX. */
size_t nmz_net_train_memory(nmz_net *net, int64_t batch, int64_t seq_len);
/* What a training run of these parts needs, by part, and whether it fits (since 2.3.0): the check
 * nmz_net_train_parts makes before it allocates anything, made alone, so that a program can refuse a job
 * before it starts and say why. On a device the parts are of the device's memory: */
typedef struct nmz_train_memory {
    int device;       /* 1: the parts are the device's memory; 0: the host's */
    size_t weights;   /* the weights the device does not hold yet (0 on the host: the net holds them) */
    size_t gradients; /* the gradients not made yet */
    size_t optimizer; /* the optimizer's state not made yet */
    size_t tensors;   /* a step's and a pass's activations, their gradients, the layers' buffers, the batch */
    size_t workspace; /* the backends' work space: their kept buffers, and what an op takes while it runs */
    size_t best;      /* the copy of the best epoch's weights (a validation set and more than one epoch) */
    size_t lists;     /* the results kept on the device (a pass's chunks, a measured epoch's steps), the
                         graphs' indices */
    size_t uncounted; /* on a device what it will take beyond what the library counts (mem_uncounted_peak, or
                         nmz_backend_memory_uncounted when larger, less mem_uncounted now) */
    size_t need;      /* all of the above */
    size_t available; /* the room: the free memory less the reserve, within the library's cap (the host's:
                         nmz_memory_available within nmz_memory_limit) */
    size_t free;      /* on a device: its free memory now, as the driver says (0 on the host) */
    size_t reserve;   /* on a device: what stays free (mem_reserve) */
    size_t host;      /* on a device: what the run needs on the host too (the state's host copies, the copy) */
    size_t host_available;
    int epochs;       /* the epochs the run trains */
    int measured;     /* its one epoch measured as it trains (no pass over the training data after it) */
    int passes;       /* passes after the training (the evaluation's, the validation's) */
    int copy_best;    /* the best epoch's weights copied */
} nmz_train_memory;
/* NMZ_OK when it fits; NMZ_ERR_NOMEM, with the message the run would give, when it does not (out filled either
 * way). Before refusing, what nothing uses goes, as for every check (nmz_memory_set_reclaim). */
nmz_status nmz_net_train_check(nmz_net *net, const nmz_dataset *const *parts, int n_parts, const nmz_dataset *val,
                               const nmz_train_opts *opts, nmz_train_memory *out);
size_t nmz_net_host_bytes(const nmz_net *net);
/* Training state on demand (since 2.1.0): a net built, imported or read
 * from a file holds its parameters alone (GPT-2 small: 475 MiB, where 2.0.0
 * held 1.9 GiB). Its gradients are allocated at its first backward pass and
 * the optimizer's state at its first optimizer step (SGD: the velocity;
 * Adam, AdamW: the two moments), each checked against the memory first. A
 * model file's optimizer state stays in the file until then: reading the
 * model reads which optimizer it is and its step, and passes over its values
 * (their CRC-32 is in the file's "opt_crc" section, so the rest of the file
 * is still checked whole). They are read back, and checked against that CRC,
 * when training resumes with that optimizer; a save in the meantime copies
 * them from there, checked the same way. A file changed or damaged since is
 * refused then (NMZ_ERR_STATE). A file written before 2.1.0 has no "opt_crc":
 * its values are read once, for the file's checksum, when it is read.
 * nmz_net_drop_training_state gives the gradients and the optimizer state
 * back and makes the net one that only infers (forward, predict, evaluate,
 * generate), unchanged bit for bit: training it (backward, an optimizer
 * step, clipping) fails with NMZ_ERR_STATE, and so does saving it with its
 * optimizer state (NMZ_SAVE_NO_OPTIMIZER saves it). */
nmz_status nmz_net_drop_training_state(nmz_net *net);
/* 1 when the net was loaded from a file saved with NMZ_SAVE_STRUCTURE */
int nmz_net_is_structure_only(const nmz_net *net);
/* Text generation from a character model (embedding input + vocabulary). */
typedef struct nmz_gen_opts {
    const char *prime;  /* UTF-8 text fed first; NULL/"" = the end-of-item
                           token '\n' (or the most frequent character)   */
    int64_t length;     /* characters to generate (an upper bound with
                           stop_at_end)                                    */
    float temperature;  /* > 0: <1 sharper/safer, >1 flatter/wilder       */
    int top_k;          /* sample only among the k most likely (0 = all)  */
    uint64_t seed;      /* same seed + same model = same text             */
    int stop_at_end;    /* stop after generating '\n' (one item)          */
    int64_t context;    /* Transformers: positions the model sees (0 = its
                           context length). When the text outgrows it the
                           window slides: the newest context/2 characters
                           are kept and re-encoded from position 0        */
    int no_cache;       /* Transformers: 1 = recompute the whole window at
                           every step, in one pass, instead of using the
                           KV cache (the reference; the text is
                           bit-identical). The cache takes a long prime in
                           blocks of 512 positions                       */
    const char *stop;   /* NULL, or text that ends the output when it
                           appears in it (not included), e.g. "\nUser:"    */
    /* more sampling controls (all off by default; with them off the text is what it was, bit for bit) */
    float top_p;        /* nucleus sampling: only the most likely tokens whose probabilities (after
                           temperature and top_k) add up to top_p; 0 or 1 = off                   */
    const char *const *stops; /* n_stops more stop texts: the output ends where the first of them, or
                           `stop`, appears (not included); any number of them (2.3.0)       */
    int n_stops;
    float repetition_penalty; /* > 1: a token already in the text (the prime and the output) has its
                           logit divided by it when positive, multiplied when negative (CTRL);
                           1 (or 0) = off; any finite value above (since 2.3.0; at most 100
                           before)                                                         */
    /* streaming (count 1): each piece of the output as soon as it is final (bytes that might begin
     * a stop text wait until they cannot); a non-zero return ends the output there */
    int (*on_text)(void *user, const char *text, size_t n);
    void *user;
    /* before each generated position (every text of a batch at once): a non-zero return ends the
     * generation there, each text as made so far (Ctrl-C, a client gone). Since 2.2.0 */
    int (*on_step)(void *user);
    /* a join model's image (nmz_net_image_input's C x H x W values, e.g. from nmz_image_load): the text is
     * written after it, from a text's start (then the prime), and ends at a text's end (stop_at_end; the end
     * is not part of the output). Since 2.2.0 */
    const float *image;
    /* the prime's length in bytes (since round 6c, NMZ_HAVE_PRIME_N): a prime may hold any byte, a zero byte too;
     * 0 = strlen(prime), as before */
    size_t prime_n;
} nmz_gen_opts;
#define NMZ_HAVE_PRIME_N 1
/* No longer a limit (2.3.0: any number of stop texts): kept so that programs written for 2.2 still compile */
#define NMZ_GEN_MAX_STOPS 16
nmz_gen_opts nmz_gen_defaults(void);
/* The window a generation with these options slides past: the context window (opts->context, else the
 * model's) when the prime's tokens and opts->length together are longer than it, else 0 (they fit, or
 * the model has no window: a recurrent model; or it writes about an image: its text ends at the model's
 * text length at the latest). Past the window the model sees only the newest half of
 * it (the window slides). For a note before generating. Since 2.2.0 */
int64_t nmz_gen_window(const nmz_net *net, const nmz_gen_opts *opts);
/* *out receives malloc'd UTF-8 (free with free()); the prime is not
 * included. *n_chars (may be NULL) = characters generated. */
/* NMZ_OK when the net can generate: a text model (embedding input, a vocabulary or tokenizer) with no attn=full
 * block (a position there sees the later ones, so the text cannot be written one position at a time); else the
 * reason, as nmz_net_generate gives it. Since 2.2.0. */
nmz_status nmz_net_generate_check(const nmz_net *net);
nmz_status nmz_net_generate(nmz_net *net, const nmz_gen_opts *opts, char **out, size_t *n_chars);
/* `count` texts at once (one forward pass per step for the whole batch).
 * Text r uses seed opts->seed + r and equals nmz_net_generate with that
 * seed. outs[0..count) receive malloc'd strings; n_chars may be NULL. */
nmz_status nmz_net_generate_batch(nmz_net *net, const nmz_gen_opts *opts, int count, char **outs, size_t *n_chars);
/* A generation session: generate again and again with the
 * model loaded, keeping a Transformer's KV cache between calls. A call whose
 * prime's tokens begin with the tokens the cache holds (the last prime and
 * what was generated, as fed) feeds only the rest: a chat that sends the
 * whole conversation each turn encodes only the new part. The cache is cut
 * back to the common prefix when the text diverges, and dropped when the
 * window slides, with no_cache, after the weights change (training), or
 * for models with other recurrent state. With the reference kernels the
 * text equals a fresh nmz_net_generate's, bit for bit; the fast kernels'
 * products of other sizes round differently (within the fast kernels' tolerances).
 * The net's carried state belongs to the session between calls: use the
 * net for nothing else meanwhile, or reset the session first. */
typedef struct nmz_gen_session nmz_gen_session;
nmz_status nmz_gen_session_new(nmz_net *net, nmz_gen_session **out);
nmz_status nmz_gen_session_generate(nmz_gen_session *s, const nmz_gen_opts *opts, char **out, size_t *n_chars);
int64_t nmz_gen_session_reused(const nmz_gen_session *s); /* positions the last call took from the cache */
int64_t nmz_gen_session_cached(const nmz_gen_session *s); /* positions the cache holds now (0: none) */
void nmz_gen_session_reset(nmz_gen_session *s);       /* forget the cache (the net's state is cleared) */
void nmz_gen_session_free(nmz_gen_session *s);
#define NMZ_HAVE_GEN_SESSION 1
/* Since 2.3.0 (round 6b): the same three with each text's length in bytes (n_bytes: one per text, may be NULL).
 * The texts stay NUL-terminated, but a byte-level BPE model (or a vocabulary holding U+0000) can write a 0x00
 * byte inside one, where strlen would stop: read a text as out[0 .. n_bytes). n_chars counts units, as before.
 * NMZ_HAVE_GEN_BYTES. */
nmz_status nmz_net_generate_n(nmz_net *net, const nmz_gen_opts *opts, char **out, size_t *n_chars, size_t *n_bytes);
nmz_status nmz_net_generate_batch_n(nmz_net *net, const nmz_gen_opts *opts, int count, char **outs, size_t *n_chars,
                                    size_t *n_bytes);
nmz_status nmz_gen_session_generate_n(nmz_gen_session *s, const nmz_gen_opts *opts, char **out, size_t *n_chars,
                                      size_t *n_bytes);
#define NMZ_HAVE_GEN_BYTES 1

/* Text models: the character vocabulary, saved with the model (copied). */
nmz_status nmz_net_set_vocab(nmz_net *net, const nmz_vocab *v);
const nmz_vocab *nmz_net_vocab(const nmz_net *net);
/* Generation settings stored with a text model (since 2.1.0): the output length (0 = none), the
 * temperature (0 = none: generation then uses NMZ_GEN_TEMPERATURE) and the end text (NULL or "" = none): generation
 * stops when the model writes it, and it is not part of the output. Saved in the .nmz (a "generate" section, only
 * when one is set). nmz_net_gen_opts: nmz_gen_defaults() with the model's settings: length (0 when the model has
 * none: the caller gives one or refuses), temperature (the model's, or NMZ_GEN_TEMPERATURE) and stop (the end text;
 * opts->stops stays free for the caller's own stop texts). */
#define NMZ_GEN_TEMPERATURE 0.7f
nmz_status nmz_net_set_gen_length(nmz_net *net, int64_t length);
nmz_status nmz_net_set_gen_temperature(nmz_net *net, float temperature);
nmz_status nmz_net_set_gen_end(nmz_net *net, const char *end);
int64_t nmz_net_gen_length(const nmz_net *net);
float nmz_net_gen_temperature(const nmz_net *net);
const char *nmz_net_gen_end(const nmz_net *net);
nmz_gen_opts nmz_net_gen_opts(const nmz_net *net);
#define NMZ_HAVE_GEN_SETTINGS 1
/* A conversation's turn format, stored with a text model: the text before a user's line and the text before the
 * model's answer (NULL or "" = none; any length since 2.3.0, at most 4096 bytes each before). A chat writes each
 * turn as user prefix + line + newline + agent prefix and lets the model continue. Saved in the .nmz (a "chat"
 * section, only when one is set). */
nmz_status nmz_net_set_chat_user(nmz_net *net, const char *prefix);
nmz_status nmz_net_set_chat_agent(nmz_net *net, const char *prefix);
const char *nmz_net_chat_user(const nmz_net *net);
const char *nmz_net_chat_agent(const nmz_net *net);
#define NMZ_HAVE_CHAT_FORMAT 1
/* Since 2.3.0 (round 6d, NMZ_HAVE_COLLECTIONS): how a program writes a question with the texts a collection gave for it
 * (`generate --context C`, `chat --context C`), stored with a text model: the prompt's layout (its {context} and
 * {question} replaced), each item's layout in {context} (its {n}, {text}, {source} and {score} replaced), and how many
 * items it takes (k). NULL or "" (k: 0) = unset: the program's defaults. Saved in the .nmz (a "context" section, only
 * when one is set; older readers pass over it) and in a structure file. The library does not use them itself. */
nmz_status nmz_net_set_context_layout(nmz_net *net, const char *layout);
nmz_status nmz_net_set_context_item(nmz_net *net, const char *item);
nmz_status nmz_net_set_context_k(nmz_net *net, int64_t k); /* 0 or more; 0 = unset */
const char *nmz_net_context_layout(const nmz_net *net);
const char *nmz_net_context_item(const nmz_net *net);
int64_t nmz_net_context_k(const nmz_net *net);
/* Since 2.3.0: a program's own text kept with the model (NULL or "" = none; any length), saved in the .nmz
 * (an "app_data" section, only when set; older readers pass over it) and read back with it, even as a structure.
 * The library does not look at it: a server keeps which job wrote a file and where it was, say. */
nmz_status nmz_net_set_app_data(nmz_net *net, const char *text);
const char *nmz_net_app_data(const nmz_net *net);
/* Since 2.3.0: checkpoints inside an epoch (nmz_checkpoint_info above). nmz_train_checkpoint_request asks the
 * run training net for one (a run without on_checkpoint passes over it). nmz_net_checkpoint_position gives the
 * position of the checkpoint the net was read from (1), or 0 when its file is not one; a run with resume_epoch
 * and resume_batch at that position goes on from it exactly, and any other run trains as before. */
void nmz_train_checkpoint_request(nmz_net *net);
int nmz_net_checkpoint_position(const nmz_net *net, int *epoch, int64_t *batch);
/* A text model in one line, as `new text` writes it: "text 320 -> embed 64 -> block 64 -> block 64 ->
 * out 96" (the text length or context, then the layers; three or more equal ones in a row as "block 768 x12").
 * Returns the length (like snprintf); 0 with buf "" for a net that is not a text model. */
int nmz_net_text_line(const nmz_net *net, char *buf, size_t n);
/* Text models with a byte-level BPE tokenizer instead (copied; saved in the
 * model file's "bpe" section). A net has a vocabulary or a tokenizer. With
 * one, generation counts `length` in tokens, primes with the end-of-text
 * special token when the prime is empty, and stop_at_end stops at it. */
nmz_status nmz_net_set_tokenizer(nmz_net *net, const nmz_bpe *b);
const nmz_bpe *nmz_net_tokenizer(const nmz_net *net);
/* Where the model was trained from, saved with it:
 * a path (may be NULL) and, for line-per-item data such as names, the set
 * of training items as 64-bit FNV-1a hashes (items may be NULL / n = 0).
 * Items are compared byte for byte; duplicates are kept once. Replaces any
 * earlier source. */
nmz_status nmz_net_set_data_source(nmz_net *net, const char *path, const char *const *items, int64_t n_items);
const char *nmz_net_data_path(const nmz_net *net); /* NULL when none */
int64_t nmz_net_item_count(const nmz_net *net);    /* distinct items stored */
/* 1 if `item` was a training item, 0 if not, -1 when no items are stored. */
int nmz_net_knows_item(const nmz_net *net, const char *item);
/* ∂L/∂input of the last backward pass ([B, input_shape...]). */
const nmz_tensor *nmz_net_input_grad(const nmz_net *net);
/* Output of layer i from the last forward (i = -1: the input copy). */
const nmz_tensor *nmz_net_activation(const nmz_net *net, int i);
/* ∂L/∂(output of layer i) from the last backward pass (i = -1: ∂L/∂input). */
const nmz_tensor *nmz_net_activation_grad(const nmz_net *net, int i);
/* Is parameter i of layer l decayed by AdamW? Weight matrices yes; biases,
 * gains, embeddings and position tables no — unless decay_all. */
int nmz_layer_param_decays(const nmz_layer *l, int i, int decay_all);

/* ----------------------------------------------------------------- dataset */

/* ------------------------------------------------------------------- text */

/* Character vocabulary over Unicode code points (not bytes). */
typedef struct nmz_vocab {
    int size;
    uint32_t *codepoints; /* sorted ascending; id = position */
    uint64_t *counts;     /* occurrences in the text it was built from */
    int items;            /* 1: line-per-item text; '\n' ends an item */
    unsigned normalize;   /* NMZ_TEXT_* flags applied to every text the
                             model reads (training data, prime, trace) */
} nmz_vocab;

/* Optional Arabic normalisation (off by default; stored with the model):
 * STRIP_DIACRITICS removes the tashkeel (harakat U+064B–U+0652: fathatan,
 * dammatan, kasratan, fatha, damma, kasra, shadda, sukun; superscript alef
 * U+0670) and the tatweel U+0640; UNIFY_ALEF writes أ إ آ ٱ as ا. */
#define NMZ_TEXT_STRIP_DIACRITICS 1u
#define NMZ_TEXT_UNIFY_ALEF 2u
#define NMZ_TEXT_NORMALIZE_ALL (NMZ_TEXT_STRIP_DIACRITICS | NMZ_TEXT_UNIFY_ALEF)
/* Apply NMZ_TEXT_* flags in place; returns the new length. */
size_t nmz_text_normalize(uint32_t *cps, size_t n, unsigned flags);

#define NMZ_REPLACEMENT_CHAR 0xFFFDu
/* Decode UTF-8 (RFC 3629: no overlong forms, surrogates or values above
 * U+10FFFF). Each invalid byte becomes U+FFFD and is counted in *invalid.
 * *out is malloc'd (free with free()). */
nmz_status nmz_utf8_decode(const char *s, size_t n, uint32_t **out, size_t *out_n, size_t *invalid);
/* Encode one code point; writes up to 4 bytes + NUL, returns the byte count
 * (0 for an invalid code point). */
int nmz_utf8_encode(uint32_t cp, char out[5]);
/* Vocabulary of the distinct code points in cps[0..n) with their counts. */
nmz_status nmz_vocab_build(nmz_vocab **out, const uint32_t *cps, size_t n);
nmz_status nmz_vocab_create(nmz_vocab **out, int size, const uint32_t *codepoints, const uint64_t *counts,
                            int items);
nmz_status nmz_vocab_copy(nmz_vocab **out, const nmz_vocab *v);
int nmz_vocab_index(const nmz_vocab *v, uint32_t cp); /* -1 if absent */
void nmz_vocab_free(nmz_vocab *v);

/* Byte-level BPE (GPT-2's scheme): text is cut into
 * pre-tokens with GPT-2's pattern (contractions, letters, numbers, other
 * symbols, white space; Unicode classes), each pre-token starts as its
 * bytes (so every text, Arabic and invalid UTF-8 included, can be encoded)
 * and merges are applied by rank. Special tokens such as "<|endoftext|>"
 * are matched literally when allowed. GPT-2's own files (vocab.json +
 * merges.txt) load and save, so a tokenizer trained here works with
 * GPT-2 tools and GPT-2's tokenizer works here. */

#define NMZ_HAVE_BPE 1
/* Learn merges from UTF-8 text until vocab_size tokens (256 bytes + merges
 * + the special tokens, which come last); fewer when no pair occurs twice.
 * Special tokens in the text separate it (they are never merged across). */
nmz_status nmz_bpe_train(nmz_bpe **out, const char *text, size_t n, int vocab_size, const char *const *specials,
                         int n_specials);
/* The same from a UTF-8 file (read as the text loader reads it: no BOM, CR LF -> LF); *n_bytes (may be NULL)
 * receives the bytes trained on. */
nmz_status nmz_bpe_train_file(nmz_bpe **out, const char *path, int vocab_size, const char *const *specials, int n_specials,
                              size_t *n_bytes);
nmz_status nmz_bpe_load_gpt2(nmz_bpe **out, const char *vocab_json, const char *merges_txt);
nmz_status nmz_bpe_save_gpt2(const nmz_bpe *b, const char *vocab_json, const char *merges_txt);
nmz_status nmz_bpe_copy(nmz_bpe **out, const nmz_bpe *b);
void nmz_bpe_free(nmz_bpe *b);
int nmz_bpe_size(const nmz_bpe *b);        /* tokens */
/* how numbers are cut before BPE, a property of the tokenizer stored with it.
 * NMZ_BPE_DIGITS_GROUPED (0, the default): GPT-2's pattern, a run of digits one piece with the space before
 * it (" 2026"); 1: each digit a piece of its own; N (2..254): runs cut into groups of up to N from the left;
 * NMZ_BPE_DIGITS_RUNS: each run of digits a piece of its own. With any rule but the default, the space before
 * a number is not part of it, and the pattern runs on the text between numbers (Hugging Face's Digits
 * pre-tokenizer). Imports set it from the model's own files; nmz_bpe_build (`new --bpe N --digits RULE`) learns
 * under it; nmz_bpe_train keeps the default. */
#define NMZ_BPE_DIGITS_GROUPED 0
#define NMZ_BPE_DIGITS_RUNS 255
nmz_status nmz_bpe_set_digits(nmz_bpe *b, int rule);
int nmz_bpe_digits(const nmz_bpe *b);
int nmz_bpe_merge_count(const nmz_bpe *b);
/* UTF-8 text → token ids (*ids malloc'd, free with free()); with
 * allow_special the special tokens' texts become their ids. */
nmz_status nmz_bpe_encode(const nmz_bpe *b, const char *text, size_t n, int allow_special, int **ids, size_t *n_ids);
/* token ids → their bytes (malloc'd, NUL-terminated; may be cut in the
 * middle of a UTF-8 character when the ids are) */
nmz_status nmz_bpe_decode(const nmz_bpe *b, const int *ids, size_t n, char **out, size_t *len);
const unsigned char *nmz_bpe_token(const nmz_bpe *b, int id, size_t *len); /* its bytes, NULL if out of range */
int nmz_bpe_special_count(const nmz_bpe *b);
int nmz_bpe_special_id(const nmz_bpe *b, int i);
int nmz_bpe_find(const nmz_bpe *b, const char *token); /* the id of a token's exact bytes, -1 if none */
#define NMZ_HAVE_BPE_REVIEW 1

/* Since 2.3.0 (round 6a): rules for a tokenizer learned here, tokens it must hold, tokens it must not.
 * NMZ_HAVE_BPE_REVIEW: these, nmz_net_tokenize, nmz_net_unit_find, nmz_net_trained and nmz_net_vocab_remove*.
 * Every rule but the digit rule is a constraint on the merges training may learn, so the tokenizer is still only
 * tokens, merges, special tokens and the digit rule: any reader of the "bpe" section encodes a text the same. */
typedef struct nmz_bpe_rules {
    int digits;        /* NMZ_BPE_DIGITS_*: how numbers are cut (default NMZ_BPE_DIGITS_GROUPED, GPT-2's, the
                          only one GPT-2's own files carry)                                                      */
    int max_repeat;    /* the longest run of one repeated symbol a token may hold ("....." -> "...." "." with 4);
                          default 4, 0 = any length                                                             */
    int symbols_apart; /* 1 (default): no token joins a symbol (a character that is no letter, digit or white space)
                          with a letter or digit; GPT-2's pattern keeps them in separate pieces already except in
                          its contractions 's 't 're 've 'm 'll 'd, which become ' and the letters              */
} nmz_bpe_rules;
nmz_bpe_rules nmz_bpe_rules_defaults(void); /* grouped, 4, 1 */

typedef struct nmz_bpe_build_opts {
    int vocab_size;                          /* tokens: 256 bytes + merges + special tokens                    */
    nmz_bpe_rules rules;
    const char *const *specials;             /* special tokens; the first is the end of a text ("<|endoftext|>") */
    int n_specials;
    /* tokens the vocabulary must hold, as given (nmz_bpe_required_parse reads a file's). One the pre-tokenizer
     * keeps whole becomes an ordinary token made by merges (joined after the learned ones, so its own text
     * encodes to it); one it would cut ("<|user|>", "e.g.") a special token, matched whole wherever a text has it.
     * One that starts with a letter or digit is also required with a space before it (" word"), as running text
     * has it. Duplicates, single bytes and the special tokens take no place. */
    const char *const *required;
    int n_required;
    const unsigned char *const *removed;     /* tokens never learned (a review's removed ones): bytes and lengths */
    const size_t *removed_len;
    int n_removed;
} nmz_bpe_build_opts;
nmz_bpe_build_opts nmz_bpe_build_defaults(void); /* vocab_size 0 (to set), the default rules, nothing else */
/* Learn a tokenizer from UTF-8 text under o (nmz_bpe_train is this with no rules: GPT-2's way, as before). */
nmz_status nmz_bpe_build(nmz_bpe **out, const char *text, size_t n, const nmz_bpe_build_opts *o);
/* The same from a file (read as nmz_bpe_train_file reads it), keeping its recipe with the tokenizer: `name` (what
 * the file is called where it lives, e.g. `new`'s --vocab NAME; NULL: path), the file's SHA-256, the size asked,
 * the rules, the required and removed tokens. The recipe is saved in the model file's "bpe_recipe" section (older
 * readers skip it) and lets nmz_net_vocab_remove re-learn the tokenizer. *n_bytes (may be NULL): bytes trained on. */
nmz_status nmz_bpe_build_file(nmz_bpe **out, const char *path, const char *name, const nmz_bpe_build_opts *o,
                              size_t *n_bytes);
/* A required-tokens file's text -> its tokens (*tokens and each one malloc'd; nmz_bpe_required_free): UTF-8, one
 * token per line (a BOM and CR LF fine), white space at either end of a line removed, empty lines skipped; \s is a
 * space ("\sthe" is " the"), \t a tab, \n a line break, \\ a backslash; any other backslash is itself. */
nmz_status nmz_bpe_required_parse(const char *text, size_t n, char ***tokens, int *n_tokens);
nmz_status nmz_bpe_required_read(const char *path, char ***tokens, int *n_tokens); /* the same from a file */
void nmz_bpe_required_free(char **tokens, int n_tokens);
/* How a tokenizer was built (nmz_bpe_build_file): 1 and *out filled when it keeps its recipe, 0 when not (a
 * tokenizer of an older version, an import, GPT-2's files). Strings stay the tokenizer's. */
typedef struct nmz_bpe_recipe {
    const char *data;     /* the text it was learned from, as named when built (a path or a server's dataset)  */
    char sha256[65];      /* that file's SHA-256, hex                                                          */
    uint64_t data_bytes;  /* that file's size                                                               */
    int size;             /* the tokens asked for                                                            */
    nmz_bpe_rules rules;
    int n_required;       /* required tokens as given (nmz_bpe_required_token)                               */
    int n_removed;        /* tokens removed so far, with the ones that went with them (nmz_bpe_removed_token) */
} nmz_bpe_recipe;
int nmz_bpe_get_recipe(const nmz_bpe *b, nmz_bpe_recipe *out);
const unsigned char *nmz_bpe_required_token(const nmz_bpe *b, int i, size_t *len); /* NULL out of range */
const unsigned char *nmz_bpe_removed_token(const nmz_bpe *b, int i, size_t *len);
/* 1 when token `id` is there because it is required (a required token or its " word" form) */
int nmz_bpe_is_required(const nmz_bpe *b, int id);
/* 1 when `id` is a special token (matched whole in a text, never made by merges) */
int nmz_bpe_is_special(const nmz_bpe *b, int id);
/* The two tokens the merge that makes `id` joins (the first such merge by rank): 1 and *left, *right set; 0 for one
 * of the 256 bytes, a special token, or a token no merge makes (left, right may be NULL). */
int nmz_bpe_token_parts(const nmz_bpe *b, int id, int *left, int *right);

/* Since 2.3.0 its counts and dimensions are int64_t (int before). */
typedef struct nmz_dataset {
    int64_t n_samples;
    int64_t n_inputs;
    int64_t n_outputs;
    float *x;           /* n_samples × n_inputs, row-major  */
    float *y;           /* n_samples × n_outputs, row-major — or, when
                           y_index is set, n_samples × time_steps class ids */
    int n_classes;      /* > 0 when targets were one-hot encoded from labels */
    char **class_names; /* n_classes strings, or NULL      */
    int sample_rank;    /* shape of one input sample, e.g. [1,28,28] for */
    int64_t sample_shape[NMZ_MAX_RANK]; /* images; 0 = flat (n_inputs) */
    /* sequences (text): x holds token ids [n_samples × time_steps], y the ids
     * of the next tokens; n_outputs is the vocabulary size and targets are
     * expanded to one-hot rows only when a batch is assembled */
    int64_t time_steps; /* 0 for non-sequence data */
    int y_index;    /* 1: y holds class ids, one per time step (or sample) */
    nmz_vocab *vocab;
    size_t n_tokens;    /* characters in the text after normalisation */
    size_t invalid_utf8; /* bytes replaced by U+FFFD while decoding */
    size_t n_removed;    /* characters removed by the text normalisation */
    /* the inputs' names (from a table's columns), or NULL: one per input,
     * or one per feature (the last dimension) of [T, F] samples */
    char **input_names;
    int64_t n_input_names;
    /* lazy windows: x is NULL and every sample's inputs are cut from the series when a batch
     * needs them (nmz_dataset_inputs); NULL for a dataset whose x holds every sample */
    void *lazy;
    /* items: every sample is one item (a line of a one-item-per-line text, a CSV row)
     * starting at position 0, padded to time_steps; training takes the validation rows at random */
    int items;
    /* 1: some target ids are -1, not counted in the loss or the accuracy (the padding of items or of the
     * last piece of a text, a CSV row's input); the loss is a mean over the counted targets */
    int masked;
    /* since 2.2.0: the noise added to the inputs as they are read (nmz_dataset_set_noise), or NULL */
    void *noise;
    /* since 2.2.0: a diffusion model's rows, each read with its timestep and noise (nmz_dataset_load_diffusion) */
    void *diffusion;
} nmz_dataset;

typedef struct nmz_text_opts {
    int64_t seq_len;        /* time steps per training sequence (default 64)  */
    int items;              /* 1: one item per line (names); '\n' ends an item,
                               empty lines are dropped and the text starts
                               with '\n' so every item has a start context */
    const nmz_vocab *vocab; /* encode with this vocabulary (e.g. the model's);
                               NULL builds one from the text */
    unsigned normalize;     /* NMZ_TEXT_* flags for a new vocabulary (with
                               `vocab` set, the vocabulary's flags apply) */
    int64_t max_len;        /* items and CSV rows: the longest sequence allowed
                               (the model's context window); 0 = no limit */
    const char *input_column, *output_column; /* CSV rows: the columns read
                               (default "input" and "output") */
    const nmz_bpe *bpe;     /* encode with this byte-level BPE instead of
                               characters (its special tokens are allowed in
                               the text); the dataset then has no vocabulary
                               and n_outputs = the tokenizer's size */
    int64_t image[3];       /* a CSV of image,text rows (a join model's): the
                               images' channels, height and width; 0: none.
                               Since 2.2.0 */
    int image_resize;       /* an image of another size: fitted (nmz_image_load), not refused */
    int64_t image_steps;    /* the positions an image makes before the text
                               (the model's prefix, nmz_net_image_input) */
    /* where an image a CSV row names is (NULL: a path relative to the CSV's
     * folder, or absolute): 0, or 1 with the reason in err. A path (or a
     * reason) that fills its buffer may have been cut: the library calls
     * again with twice the room (2.3.0), so nothing is cut */
    int (*image_file)(const char *value, char *path, size_t n, char *err, size_t errn, void *user);
    void *image_user;
} nmz_text_opts;

nmz_text_opts nmz_text_defaults(void);
/* Read a UTF-8 text file. Running text: non-overlapping sequences, input =
 * ids [i·T, i·T+T), target = the same window shifted by one character; the
 * last, shorter piece is a sequence too, its padding not counted.
 * Items (opts->items): every line is its own sequence, "\n" + line
 * predicting line + "\n", from position 0, padded to the longest (a line
 * longer than opts->max_len is refused). Normalisation: a UTF-8 BOM is
 * dropped, CR LF and CR become LF. */
nmz_status nmz_dataset_load_text(nmz_dataset **out, const char *path, const nmz_text_opts *opts);
/* A CSV file whose header names an input and an output column (opts->
 * input_column, output_column; default "input", "output"; other columns are
 * ignored): every row is one sequence, input + output from position 0,
 * padded to the longest row; only the output's characters (tokens) are
 * counted in the loss. A row longer than opts->max_len, or
 * with an empty input or output, is refused with its row number. Fields
 * may be quoted ("a ""b"", c") and hold newlines. */
nmz_status nmz_dataset_load_text_csv(nmz_dataset **out, const char *path, const nmz_text_opts *opts);
/* With opts->image set, the CSV's rows are image,text (the columns opts->input_column and output_column, default
 * "image" and "text"): an image's file (PNG, nmz_image_load) and its text, which starts and ends with the end of a
 * text ('\n', or a BPE tokenizer's <|endoftext|>), as generation stops at it. A row is the image's C·H·W values,
 * then the text's ids; its targets are opts->image_steps uncounted ones (the image's positions), then the text's
 * next ids: the loss is on the text alone. A missing image, one of another size (without opts->image_resize), a CSV
 * without either column is refused with the row. */

/* PNG images (every colour type and bit depth; an alpha channel dropped; grey to RGB repeated, RGB to grey by
 * luminance) as C x H x W floats in [0, 1], C 1 or 3. Another size than H x W is refused, or with resize fitted:
 * scaled (a triangle filter, every pixel counting when it shrinks) to fit H x W with its aspect ratio kept,
 * centred, the rest the mean of its edge pixels. Since 2.2.0. */
nmz_status nmz_image_load(const char *path, int64_t C, int64_t H, int64_t W, int resize, float *out);
nmz_status nmz_image_decode(const void *data, size_t n, int64_t C, int64_t H, int64_t W, int resize, float *out);
/* Since 2.2.0: C x H x W values (clipped to 0..1, C 1 or 3) as an 8-bit grey or RGB PNG: in *png (free it), or a
 * file */
nmz_status nmz_image_encode(const float *px, int64_t C, int64_t H, int64_t W, unsigned char **png, size_t *n);
nmz_status nmz_image_save(const char *path, const float *px, int64_t C, int64_t H, int64_t W);
/* Since 2.2.0: a CSV of images for an image-output model: its column opts->input_column (default "image") names PNG
 * files, read as nmz_dataset_load_text_csv reads an image (opts->image, image_resize, image_file); every row's inputs
 * are the image's C·H·W values, and its targets the same values (nmz_dataset_set_noise makes the inputs noisy) */
nmz_status nmz_dataset_load_images(nmz_dataset **out, const char *path, const nmz_text_opts *opts);
/* Since 2.2.0: Gaussian noise of sigma (on the 0..255 scale; any finite sigma >= 0 since 2.3.0, at most 255 before)
 * added to the inputs every time they are read
 * (training, validation, evaluation), each value clipped to 0..1; the targets stay clean. Drawn from seed, a row at
 * a time (the same seed and reads: the same noise). sigma 0: none. Not for windows or text. */
nmz_status nmz_dataset_set_noise(nmz_dataset *ds, double sigma, uint64_t seed);

/* ---- text to image: diffusion models (since 2.2.0). `new join( text LEN D:embed + image CxHxW D:patch:k=K )
 * LAYER... C:unpatch:k=K C:out --diffusion`: the join gets a third input, the timestep (its sinusoidal embedding of
 * NMZ_TIMESTEP_FEATURES values, then a dense layer to the width); the model reads a text, a noisy image x_t and
 * its timestep t, and predicts the noise ε in x_t = √ᾱ_t·x0 + √(1 − ᾱ_t)·ε, the image x0 scaled to −1..1. */
#define NMZ_TIMESTEP_FEATURES 256
typedef enum nmz_noise_schedule {
    NMZ_NOISE_COSINE = 0, /* Nichol & Dhariwal: ᾱ(s) = cos²((s + 0.008)/1.008·π/2), β_t = min(1 − ᾱ((t+1)/T)/ᾱ(t/T),
                             0.999), ᾱ_t = Π_{i ≤ t} (1 − β_i) */
    NMZ_NOISE_SCHEDULE_COUNT
} nmz_noise_schedule;
typedef struct nmz_diffusion {
    int timesteps;               /* T: training draws t from 0..T−1 (1000) */
    nmz_noise_schedule schedule; /* (cosine) */
    int predicts;                /* 0: the noise ε (the only kind so far) */
    float text_drop;             /* the share of training rows that read the empty text (classifier-free guidance; 0.1) */
} nmz_diffusion;
nmz_diffusion nmz_diffusion_defaults(void);
/* 1 with its settings (out may be NULL) for a diffusion model, else 0 */
int nmz_net_diffusion(const nmz_net *net, nmz_diffusion *out);
/* make a built net a diffusion model (NULL: an ordinary one again): its first layer a join of a text, an image
 * [C, H, W] and the timestep [1, NMZ_TIMESTEP_FEATURES], its output an image of the image's shape */
nmz_status nmz_net_set_diffusion(nmz_net *net, const nmz_diffusion *d);
/* ᾱ_t of the schedule, t in 0..T−1 (NaN outside) */
double nmz_diffusion_alpha_bar(const nmz_diffusion *d, int t);
/* the sinusoidal embedding of timestep t in n values (n even): cos(t·f_i) for i < n/2, then sin(t·f_i),
 * f_i = 10000^(−i/(n/2)) */
void nmz_timestep_embedding(double t, int64_t n, float *out);
/* A CSV of image,text rows (the columns opts->input_column and output_column, default "image" and "text") for a
 * diffusion model, the images and texts read as nmz_dataset_load_text_csv reads a join model's (opts: the columns,
 * image_resize, image_file; the model's vocabulary or tokenizer, image size and text length). A row holds the
 * join's inputs in its order: the text's ids (its end, the text, its end, padded with the end to the model's text
 * length), the image's values, the timestep's; its targets are the image. Every read of a row draws its timestep t
 * and noise ε from seed and makes the inputs x_t and t, the targets ε: in training anew each time, the text dropped
 * for the model's text_drop share of the rows; in evaluation the same for the same row every time. */
nmz_status nmz_dataset_load_diffusion(nmz_dataset **out, const char *path, const nmz_net *net,
                                      const nmz_text_opts *opts, uint64_t seed);
typedef struct nmz_diffuse_opts {
    int steps;       /* DDIM's steps (50), 1..the model's timesteps */
    double guidance; /* classifier-free guidance: ε(∅) + g·(ε(text) − ε(∅)); 1 = the text's pass alone (3);
                        any finite g >= 0 (since 2.3.0; at most 100 before) */
    uint64_t seed;   /* image i's starting noise: from (seed, i) */
} nmz_diffuse_opts;
nmz_diffuse_opts nmz_diffuse_defaults(void);
/* count images of a diffusion model for one text by DDIM (η = 0: the same seed, the same images), each C·H·W values
 * 0..1 in out (count·C·H·W floats) */
nmz_status nmz_net_diffuse(nmz_net *net, const char *text, int64_t count, const nmz_diffuse_opts *o, float *out);
/* the file an image,text CSV's value names: a path relative to the CSV's folder, or absolute (a data: URI is
 * refused) */
nmz_status nmz_image_path(const char *csv, const char *value, char *out, size_t n);
/* a CSV's column (by its header's name): every row's value, as written (free with nmz_strings_free) */
nmz_status nmz_csv_column(const char *path, const char *name, char ***values, size_t *n);
void nmz_strings_free(char **v, size_t n);
/* the CSV with that column's values replaced (values[r] for row r, as nmz_csv_column lists them), quoted where they
 * need it; *out is malloc'd */
nmz_status nmz_csv_replace_column(const char *path, const char *name, const char *const *values, char **out,
                                  size_t *len);

typedef struct nmz_csv_opts {
    int64_t n_targets; /* trailing columns that are targets (default 1)     */
    int64_t n_inputs;  /* if > 0: the first n_inputs columns are inputs and all
                        remaining columns are targets (overrides n_targets) */
    int header;      /* 1 yes, 0 no, -1 auto-detect (default)               */
    int categorical; /* 1: the single target column holds class labels and
                        is one-hot encoded; 0: numeric; -1: auto (default:
                        categorical when any label is not a number)          */
    char delimiter;  /* default ','                                         */
} nmz_csv_opts;

nmz_csv_opts nmz_csv_defaults(void);
nmz_status nmz_dataset_load_csv(nmz_dataset **out, const char *path,
                                const nmz_csv_opts *opts);
/* Copying constructor (y may be NULL for unlabelled data: zero targets). */
/* one data set of the samples of ds[0..n), in order: the
 * same inputs, outputs, steps and target kind (and classes, when labelled);
 * not lazy windows. The names, classes and vocabulary are ds[0]'s (copied). */
nmz_status nmz_dataset_concat(nmz_dataset **out, const nmz_dataset *const *ds, int n);
nmz_status nmz_dataset_create(nmz_dataset **out, int64_t n_samples, int64_t n_inputs,
                              int64_t n_outputs, const float *x, const float *y);
void nmz_dataset_free(nmz_dataset *ds);
/* MNIST-style IDX files (big-endian; images: unsigned bytes [n, rows, cols],
 * labels: unsigned bytes [n]). Pixels are kept as raw 0..255 floats (use
 * normalization); labels are one-hot with class names "0", "1", ...
 * limit > 0 reads only the first `limit` samples. sample shape [1,rows,cols]. */
nmz_status nmz_dataset_load_idx(nmz_dataset **out, const char *images_path, const char *labels_path,
                                int64_t limit);
/* CIFAR-10's binary batches (data_batch_1.bin … data_batch_5.bin for the
 * 50 000 training images, test_batch.bin for the 10 000 test images; get
 * them with `cmake --build build --target data-cifar10`). Records of a label
 * byte and the red, green and blue 32×32 planes: samples [3, 32, 32] with raw
 * 0..255 pixels (use normalization), labels one-hot with the class names
 * airplane, automobile, … truck. The files are read in the order given;
 * limit > 0 reads only the first `limit` images. */
nmz_status nmz_dataset_load_cifar10(nmz_dataset **out, const char *const *paths, int n_paths, int64_t limit);
#define NMZ_HAVE_CIFAR10 1
/* Keep only the first n samples (n >= 1). */
nmz_status nmz_dataset_truncate(nmz_dataset *ds, int64_t n);
/* Since 2.2.0: a dataset's class labels matched by name to the model's classes (a file numbers its labels in the
 * order they first appear in it): its targets are put in the model's order, a column for each of the model's
 * outputs, and its class names become the model's. A label the model does not know is an error naming it; with
 * `learn` (training data), a model with fewer class names than outputs (a new one) takes it as its next class.
 * Nothing changes for data without labels, or (without learn) for a model without class names. */
nmz_status nmz_dataset_match_classes(nmz_dataset *ds, nmz_net *net, int learn);

/* ------------------------------------------------------------------ tables */

/* A table: every column of a CSV or binary (.nmzd) file as float32, with
 * the column names, parsed once and kept (the server caches them). A
 * column whose values are not numbers holds class labels: its values are
 * class ids and it has class names. A CSV's first row is kept both ways
 * until a dataset is made from the table: whether it is a header is decided
 * then, by the same rule nmz_dataset_load_csv uses, so a dataset made from
 * a table equals the one read directly. The table is never changed after
 * loading, so threads may share it. .nmzd (docs/FORMATS.md): little-
 * endian float32 rows with a header of shape and column names, and a CRC. */
typedef struct nmz_table nmz_table;
typedef struct nmz_table_opts {
    char delimiter; /* CSV: default ',' */
    int header;     /* CSV: 1 yes, 0 no, -1 decided when selecting (default) */
} nmz_table_opts;
nmz_table_opts nmz_table_defaults(void);
/* a CSV or .nmzd file (told apart by the .nmzd magic, not the name) */
nmz_status nmz_table_load(nmz_table **out, const char *path, const nmz_table_opts *opts);
/* a .nmzd file from memory (e.g. an upload) */
nmz_status nmz_table_load_nmzd_mem(nmz_table **out, const void *data, size_t n);
void nmz_table_free(nmz_table *t);
int64_t nmz_table_rows(const nmz_table *t); /* data rows (a CSV's first row counted while undecided) */
int64_t nmz_table_cols(const nmz_table *t);
int nmz_table_header_known(const nmz_table *t); /* 1 when the column names are final */
/* the column's name ("c1", "c2", ... without a header), its class count
 * (0 = numbers) and class names */
const char *nmz_table_col_name(const nmz_table *t, int64_t col);
int nmz_table_col_classes(const nmz_table *t, int64_t col);
const char *nmz_table_class_name(const nmz_table *t, int64_t col, int k);
/* the bytes the table takes in memory */
size_t nmz_table_bytes(const nmz_table *t);
/* Write .nmzd (header: 1, 0 or -1 = the auto rule over every column, for
 * a CSV's undecided first row). Atomic (a temporary file, then rename).
 * Every column as float32: a version-1 file. */
nmz_status nmz_table_save_nmzd(const nmz_table *t, int header, const char *path);
/* A table of numbers made here (e.g. predictions written as .nmzd): rows x cols float32 values, row-major,
 * with the column names (NULL: c0, c1, ...). */
nmz_status nmz_table_create(nmz_table **out, int64_t rows, int64_t cols, const float *values, const char *const *names);
/* Float64 columns. A table keeps a column's values in double
 * precision too when it has them: a CSV's numeric column holding a value
 * float32 cannot represent exactly (a price such as 2650.123), or a .nmzd
 * column stored as float64. A dataset takes (float) of each value, the same
 * float32 as always; window scaling (nmz_table_windows) is computed from the
 * double values, so nothing is lost before it. */
#define NMZ_HAVE_TABLE_F64 1
int nmz_table_col_f64(const nmz_table *t, int64_t col); /* 1: column col holds float64 values */
/* the most significant digits a value of column col was written with in its CSV (0: not a CSV's, or labels); with
 * f64_columns "digits", nmz_table_save_nmzd_f64 writes a column as float64 when it is more than 7 (float32 keeps
 * about 7). "auto" stays every column that float32 cannot hold exactly. */
int nmz_table_col_digits(const nmz_table *t, int64_t col);
/* nmz_table_save_nmzd with float64 columns: f64_columns is a column spec,
 * "auto" (the columns the table holds in double precision), or NULL / ""
 * (none: version 1). With any float64 column the file is .nmzd version 2,
 * which readers of version 1 only refuse ("version 2"); label columns
 * cannot be float64. */
nmz_status nmz_table_save_nmzd_f64(const nmz_table *t, int header, const char *f64_columns, const char *path);

/* Which columns are inputs and which are targets. A column spec is a
 * comma-separated list of items: an index (0-based), a range A-B of
 * indices (both included), a column name, or a range of names NAME..NAME.
 * Without specs, the legacy split of nmz_dataset_load_csv applies: the
 * first n_inputs columns are inputs and the rest targets (n_inputs = 0:
 * the last n_targets columns are targets). A single target column of class
 * labels is one-hot encoded; labels anywhere else are an error. */
typedef struct nmz_select {
    const char *inputs;  /* column spec, or NULL */
    const char *targets; /* column spec, or NULL (with inputs set: every other column) */
    int64_t n_inputs;    /* legacy split */
    int64_t n_targets;   /* legacy split (default 1) */
    int header;          /* 1, 0 or -1 (auto), for a CSV's first row */
    const char *name;    /* the file's name for error messages (NULL: the table's path) */
    int inputs_only;     /* 1: no target columns is fine (prediction): n_outputs 0 */
} nmz_select;
nmz_select nmz_select_defaults(void);
nmz_status nmz_table_dataset(const nmz_table *t, const nmz_select *sel, nmz_dataset **out);
/* The column indices a spec names, in order (*n of them, at most max). */
nmz_status nmz_table_columns(const nmz_table *t, int header, const char *spec, int64_t *cols, int64_t max, int64_t *n);

/* Windows cut from a series (one row per time step): sample k is rows
 * [p, p + window) of the input columns, as a [window, inputs] sample, and
 * its targets are the target columns of row p + window - 1 + horizon; p
 * advances by stride. A window never crosses a change of the `series`
 * column (e.g. the symbol). Each window may be scaled on its own, with
 * statistics shared by the scale columns over the window's rows:
 *   minmax: (x - min) / (max - min)        zscore: (x - mean) / sd
 *   last:   x / ref - 1, ref = the scale_ref column at the window's last row
 * and the targets the same way (scale_targets 1), or by the scale only,
 * without the offset (2: for targets that are differences). Every window
 * scaling is x' = (x - off) * mul (+ range_lo for a minmax range); a
 * scale-only column is x * mul, a "diff" target y * mul. (NMZ_MAX_TARGET_MODES, 256, is gone since 2.3.0:
 * a mode per target, for any number of targets.) */
typedef enum nmz_wscale { NMZ_WSCALE_NONE = 0, NMZ_WSCALE_MINMAX, NMZ_WSCALE_ZSCORE, NMZ_WSCALE_LAST, NMZ_WSCALE_COUNT } nmz_wscale;
const char *nmz_wscale_name(nmz_wscale s);
nmz_status nmz_wscale_parse(const char *s, nmz_wscale *out);
typedef struct nmz_window_opts {
    int64_t window;            /* rows per window (>= 1)                         */
    int64_t stride;            /* rows between window starts (default 1)        */
    int64_t horizon;           /* targets from this many rows after the window's
                                  last row (default 0: the last row's targets)   */
    nmz_wscale scale;
    const char *scale_columns; /* column spec sharing the statistics (NULL: every input column) */
    const char *scale_ref;     /* last: the reference column (NULL: the last scale column) */
    int scale_targets;         /* 0 no, 1 like the inputs, 2 the scale only      */
    const char *series;        /* a column that splits the series, or NULL      */
    /* more scalings (all optional: zero / NULL keeps the behaviour above) */
    int has_range;             /* minmax: 1 = map [min, max] to [range_lo, range_hi] instead of [0, 1]:
                                  x' = range_lo + (x - min) * (range_hi - range_lo) / (max - min) */
    double range_lo, range_hi;
    const char *scale_only;    /* input columns divided by the window's scale without the shift
                                  (x' = x * mul, mul as for the scale columns: e.g. an ATR in units of
                                  the window's price range); not also a scale column */
    const char *target_modes;  /* "M,M,...": a mode per target column (none, same, diff), or one mode
                                  for every target; overrides scale_targets */
    const char *rows;          /* a column: only rows where it is nonzero (and not NaN) end a window
                                  (strides, offsets, split boundaries chosen by the data); stride 1 */
    /* lazy windows */
    int lazy;                  /* 1: keep the series (the columns the windows read) and cut each window when a
                                  batch needs it: memory is the series, not the windows. The same numbers as
                                  the windows made at once. Either is refused before it is made when it does
                                  not fit in the memory available (nmz_memory_available). */
} nmz_window_opts;
/* A dataset's inputs, rows idx[first .. first + n) (idx NULL: rows first .. first + n), into out (n x n_inputs):
 * the same values for a lazy dataset as for one whose x holds them. */
nmz_status nmz_dataset_inputs(const nmz_dataset *ds, const int64_t *idx, int64_t first, int64_t n, float *out);
int nmz_dataset_is_lazy(const nmz_dataset *ds);
/* A lazy dataset's window scales (an offset and a factor a window: 16 bytes each), computed now and kept with the
 * dataset, so that training or prediction on a device, which needs them all before its first batch, starts without
 * computing them: a thread can prepare the next dataset while another trains. The same numbers. Nothing to do for
 * a dataset that is not lazy, or whose scales are kept already; not while another thread uses the dataset. */
nmz_status nmz_dataset_window_scales(nmz_dataset *ds);
/* the memory a dataset holds: its inputs (or a lazy dataset's series and kept scales) and targets, in bytes */
size_t nmz_dataset_bytes(const nmz_dataset *ds);
nmz_window_opts nmz_window_defaults(void);
nmz_status nmz_table_windows(const nmz_table *t, const nmz_select *sel, const nmz_window_opts *w, nmz_dataset **out);

/* ------------------------------------------------------ CPU kernels */

/* Which CPU code "the CPU" device runs. The reference kernels are the loops
 * every result of this library was checked against: bit for bit the same on
 * every build (the golden probe). The fast kernels (packed, cache-blocked
 * GEMM with AVX2/FMA micro-kernels chosen at run time, threads over the
 * products, vectorised element-wise ops) sum in another order: deterministic
 * for a given machine and thread count, and within documented tolerances of
 * the reference. The library's default is the
 * reference; programs choose (the CLI's and the server's `cpu_kernels`).
 * Tracing and gradient checks always use the reference. */
#define NMZ_HAVE_CPU_KERNELS 1
typedef enum nmz_cpu_kernels { NMZ_CPU_REFERENCE = 0, NMZ_CPU_FAST = 1 } nmz_cpu_kernels;
const char *nmz_cpu_kernels_name(nmz_cpu_kernels k); /* "reference", "fast" */
nmz_status nmz_cpu_kernels_parse(const char *s, nmz_cpu_kernels *out);
nmz_status nmz_cpu_kernels_set(nmz_cpu_kernels k);         /* process-wide */
nmz_status nmz_cpu_kernels_set_thread(int k);              /* this thread; -1 = the process-wide again */
nmz_cpu_kernels nmz_cpu_kernels_get(void);                 /* in force on this thread */
/* the instruction set the fast kernels use on this machine: "avx2+fma" or "portable C" */
const char *nmz_cpu_fast_isa(void);
/* C (+)= op(A)·op(B) with the fast kernels (flags as nmz_matmul), whatever is selected */
nmz_status nmz_matmul_fast(int64_t M, int64_t N, int64_t K, const float *A, const float *B, float *C, unsigned flags);

/* ---------------------------------------------------------------- training */

/* Train with mini-batch SGD + momentum until the whole-set loss reaches
 * opts->target_loss or opts->max_epochs is hit. opts may be NULL: the net's
 * stored training configuration is used. */
nmz_status nmz_net_train(nmz_net *net, const nmz_dataset *ds,
                         const nmz_train_opts *opts, nmz_train_result *result);
/* Same, validating on a separate data set `val` (e.g. another file) instead
 * of the last val_fraction of `ds`; all of `ds` is used for training. */
nmz_status nmz_net_train_val(nmz_net *net, const nmz_dataset *ds, const nmz_dataset *val, const nmz_train_opts *opts,
                             nmz_train_result *result);
/* Several data sets (e.g. monthly files) in one run: every epoch goes
 * through the parts in turn (in a new order each epoch with shuffle_parts,
 * from its own generator seeded with `seed`, so the net's generator and
 * the order of rows within a part are as in nmz_net_train), with one
 * learning-rate schedule, one validation (the separate set `val`, or the
 * last val_fraction of each part) and early stopping over the whole run.
 * Losses are over all parts, weighted by their samples. An unfitted
 * normalization is fitted on the training samples of all parts. With one
 * part this is nmz_net_train_val exactly. */
typedef struct nmz_parts_opts {
    int shuffle_parts; /* 1: a new order of the parts every epoch */
    uint64_t seed;     /* the order's generator */
    int shuffle_from;  /* with shuffle_parts: the first shuffled epoch (0 or 1 = every epoch); the epochs
                          before it keep the listed order, a curriculum pass. The first
                          shuffled epoch's order is the one epoch 1 would have had without it. */
} nmz_parts_opts;
nmz_status nmz_net_train_parts(nmz_net *net, const nmz_dataset *const *parts, int n_parts, const nmz_dataset *val,
                               const nmz_train_opts *opts, const nmz_parts_opts *po, nmz_train_result *result);
/* Fit the normalization on several data sets together (their first
 * counts[i] samples, or all when counts is NULL). */
nmz_status nmz_net_fit_normalization_parts(nmz_net *net, const nmz_dataset *const *parts, const int64_t *counts, int n);
/* Whole-set loss and accuracy (accuracy NaN when not meaningful). */
nmz_status nmz_net_evaluate(nmz_net *net, const nmz_dataset *ds, double *loss,
                            double *accuracy);
/* The same, and per head (arrays of nmz_net_loss_head_count entries, either
 * may be NULL): head_loss[h] = head h's mean over rows (unweighted; the loss
 * is Σ w_h·head_loss[h]), head_accuracy[h] = for a bce head the mean of its
 * outputs' accuracies (each output right when p >= 0.5 matches t >= 0.5;
 * nmz_net_output_accuracy gives them), for a ce head the rows it gets right
 * (arg-max),
 * NaN for mse, huber and gauss heads. For heads, *accuracy is the mean of
 * the bce and ce heads' accuracies (NaN without one); huber and
 * gaussian_nll are regression: NaN. */
nmz_status nmz_net_evaluate_heads(nmz_net *net, const nmz_dataset *ds, double *loss, double *accuracy,
                                  double *head_loss, double *head_accuracy);
/* Since 2.2.0: the same, with at most `batch` samples a pass (0: as above, up to 64 sequences or 256 rows, or the
 * training batch, halved until a pass fits the memory there is): a pass's memory grows with it, so a large model is
 * tested in small batches (the result is the same, to rounding). head_loss and head_accuracy may be NULL. */
/* Since 2.2.0: an image-output model's evaluation (as nmz_net_evaluate_batch): its loss, the PSNR (dB) of its
 * outputs clipped to 0..1 against the targets, and that of the inputs as read (with the noise) when they have the
 * output's shape (else NaN): the gain the model makes. Any may be NULL. */
nmz_status nmz_net_evaluate_image(nmz_net *net, const nmz_dataset *ds, int64_t batch, double *loss, double *psnr,
                                  double *input_psnr);
nmz_status nmz_net_evaluate_batch(nmz_net *net, const nmz_dataset *ds, int64_t batch, double *loss, double *accuracy,
                                  double *head_loss, double *head_accuracy);
/* Since 2.2.0: the most samples, up to `rows`, that one forward pass (no backward; sequences of `steps` positions,
 * 0 = 1) fits in the memory there is now, on the device the net computes on or the host: `rows` halved until a
 * pass fits, at least 1. nmz_net_evaluate_batch's passes without a batch. */
int64_t nmz_net_fitting_rows(nmz_net *net, int64_t rows, int64_t steps);

/* -------------------------------------------------------------- quick mode */

/* The defaults "quick mode" picks for a network with the given layer sizes
 * (sizes[0] = inputs, sizes[n-1] = outputs), with a one-line reason each. */
typedef struct nmz_quick {
    nmz_act hidden_act;
    const char *why_hidden_act;
    nmz_act output_act;
    const char *why_output_act;
    nmz_init init; /* resolved for the hidden activation */
    const char *why_init;
    nmz_loss loss;
    const char *why_loss;
    nmz_train_opts train;
    const char *why_learning_rate;
    const char *why_momentum;
    const char *why_batch;
    const char *why_epochs;
    const char *why_target_loss;
} nmz_quick;

nmz_status nmz_quick_defaults(int n_sizes, const int64_t *sizes, nmz_quick *out);
/* Only the training fields (train, why_learning_rate ... why_target_loss)
 * for a given loss; nmz_quick_defaults uses this too. */
nmz_status nmz_quick_train_defaults(nmz_loss loss, nmz_quick *out);
/* Build a fully configured net from layer sizes using nmz_quick_defaults.
 * `quick` (may be NULL) receives the choices that were made. */
nmz_status nmz_net_create_quick(nmz_net **out, int n_sizes, const int64_t *sizes,
                                uint64_t seed, nmz_quick *quick);

/* The accuracy of each output of the bce heads of a heads loss on ds
 * (p >= 0.5 against t >= 0.5): acc[k] for output k (NaN for an output of
 * another head), at most max of them. Returns the outputs (0: no bce head,
 * or data that do not fit). The heads loss's accuracy is the mean of these
 * decisions (and of the ce heads' rows). */
int64_t nmz_net_output_accuracy(nmz_net *net, const nmz_dataset *ds, double *acc, int64_t max);
/* the ROC AUC of each output of the bce heads on ds:
 * the chance that a random row with target 1 scores above a random row
 * with target 0 (ties count half). auc[k] for output k (NaN for another
 * head's output, or when ds has only one class for it), at most max of
 * them. Returns the outputs, as nmz_net_output_accuracy. */
int64_t nmz_net_output_auc(nmz_net *net, const nmz_dataset *ds, double *auc, int64_t max);

/* signs that training has collapsed, from one forward
 * pass over the first `rows` samples of ds (any number since 2.3.0: at most 256 before). */
typedef struct nmz_health {
    int64_t dead_units; /* units after a relu that are 0 (z <= 0) for every row */
    int64_t relu_units; /* the units after relu activations (leaky_relu units are never dead: not counted) */
    int dead_layer;   /* the first layer (0-based) with a dead unit, -1 = none */
    int64_t const_outputs; /* outputs of the net that are the same for every row (rows >= 2) */
    int64_t outputs;
    double max_preact; /* the largest |z| fed to an activation layer */
    int preact_layer;  /* the layer that produced it, -1 = none */
} nmz_health;
nmz_status nmz_net_health(nmz_net *net, const nmz_dataset *ds, int64_t rows, nmz_health *out);

/* ----------------------------------------------------- batch prediction */

/* The outputs of n samples: x [n × inputs] -> y [n × outputs], in
 * evaluation mode, a chunk of rows at a time (on a device, chunks there). */
nmz_status nmz_net_predict_batch(nmz_net *net, const float *x, int64_t n, float *y);
/* The outputs of every sample of a dataset, y [samples × outputs]: the numbers nmz_net_predict_batch gives for
 * its inputs (the same chunks). On a device the inputs stay there (a lazy dataset's windows are cut there) and
 * the device is waited for once per 16,384 rows. After each such block on_rows (may be NULL) is told the rows done
 * of the total; a non-zero return stops the run (NMZ_OK; *done, may be NULL, says how many rows have their outputs). */
typedef int (*nmz_rows_fn)(int64_t done, int64_t total, void *user);
nmz_status nmz_net_predict_dataset(nmz_net *net, const nmz_dataset *ds, float *y, nmz_rows_fn on_rows, void *user,
                                   int64_t *done);

/* ------------------------------------------------------------ importance */

/* Which inputs belong together, from a spec:
 *   NULL, "" or "inputs"  one group per input value
 *   "features"            [T, F] samples: one group per feature (every time
 *                         step); flat samples: one per input
 *   "ages[:N]"            [T, F] samples: N time steps per group (default 1),
 *                         counted from the end (age 0 = the last row)
 *   "NAME=COLS;NAME=COLS" explicit groups: COLS is a comma list of input
 *                         indices, ranges A-B, or input (feature) names
 * group_of[e] is the group of input value e (-1: in none). */
nmz_status nmz_importance_groups(const nmz_dataset *ds, const char *spec, int **group_of, char ***names,
                                 int *n_groups);
struct nmz_importance;
typedef struct nmz_importance_opts {
    int repeats;   /* permutations per group (default 5) */
    uint64_t seed; /* their generator (nmz_net_importance_set: repeat r's seed is seed + r) */
    int64_t limit; /* > 0: only the first `limit` samples */
    /* nmz_net_importance_set: called after each pass over the data (the
     * base, then each group of each repeat), done of total; nonzero stops */
    int (*on_pass)(int done, int total, void *user);
    void *user;
    int64_t sample; /* > 0: that many rows drawn at random (from `seed`) instead of all of them
                   (nmz_net_importance_set; after `limit`) */
    /* Since 2.2.0, nmz_net_importance_set: called when group g has all its repeats; imp's entries for g
     * (names, size, delta, ci, weight, repeat_delta, target_delta, target_ci) are final, and the earlier
     * groups' too */
    void (*on_group)(const struct nmz_importance *imp, int g, void *user);
} nmz_importance_opts;
nmz_importance_opts nmz_importance_defaults(void);
typedef struct nmz_importance {
    int n_groups; /* stopped: the groups finished, the first n_groups of the set */
    char **names;
    int64_t *size;      /* inputs in each group */
    double base_loss;   /* the loss with nothing permuted */
    double *delta;      /* mean loss increase when the group's columns are permuted together */
    double *ci;         /* the half-width of its 95% interval over the repeats (t), NaN with one repeat */
    double *weight;     /* the first layer's weight RMS over the group's inputs, NaN when not known */
    double scale_ratio; /* largest / smallest standard deviation of the inputs as the first layer sees
                           them (after the normalization); weights compare only when this is near 1 */
    int repeats;
    int64_t samples;
    /* nmz_net_importance_set only (NULL from nmz_net_importance): */
    uint64_t *seeds;      /* [repeats]: repeat r's seed (one row order per repeat, for every group) */
    double *repeat_delta; /* [n_groups × repeats]: each repeat's loss increase */
    int64_t n_targets;    /* the targets the loss reads (nmz_net_target_size) */
    double *target_base;  /* [n_targets]: each target's own loss term with nothing permuted (its head's
                             weight included: the terms add up to base_loss) */
    double *target_delta; /* [n_groups × n_targets]: each term's mean increase (they add up to delta) */
    /* nmz_net_importance_set only: */
    double *target_ci; /* [n_groups × n_targets]: each term's 95% half-width over the repeats, NaN with one */
    int stopped;       /* 1: on_pass stopped the run; the result is the groups finished before it (n_groups) */
} nmz_importance;
/* Permutation importance: for each group and repeat, the rows of the
 * group's columns are shuffled together and the loss over the data set is
 * measured again. The net's generator is not used. */
nmz_status nmz_net_importance(nmz_net *net, const nmz_dataset *ds, const int *group_of, char *const *names,
                              int n_groups, const nmz_importance_opts *opts, nmz_importance **out);
void nmz_importance_free(nmz_importance *imp);
/* Groups that may overlap: group g's inputs are
 * members[start[g] .. start[g + 1] - 1], sorted. The spec is
 * nmz_importance_groups's, and the explicit form may also put one group
 * per line (blank lines and lines starting with '#' are skipped). An input
 * may be in several explicit groups; a group without inputs is an error. */
typedef struct nmz_importance_set {
    int n_groups;
    char **names;
    int64_t *start;   /* [n_groups + 1] */
    int64_t *members; /* [start[n_groups]] */
} nmz_importance_set;
nmz_status nmz_importance_set_parse(const nmz_dataset *ds, const char *spec, nmz_importance_set **out);
void nmz_importance_set_free(nmz_importance_set *set);
/* Permutation importance over a set: each group is permuted on its own
 * pass. Repeat r draws one row order from seed + r and permutes every
 * group with it, so the groups are compared on the same draws and a
 * repeat can be reproduced alone. Since 2.2.0 the groups run one after
 * the other, each with all its repeats (on_group tells when one is done). The loss here is each target's own term
 * summed (the result's target_base and target_delta), equal to
 * nmz_net_evaluate's loss to rounding. */
nmz_status nmz_net_importance_set(nmz_net *net, const nmz_dataset *ds, const nmz_importance_set *set,
                                  const nmz_importance_opts *opts, nmz_importance **out);
/* when on_pass stops the run after at least one whole group, nmz_net_importance_set
 * returns NMZ_OK with `stopped` set and the finished groups' result; before that, an error. */

/* ---------------------------------------------------------------- file I/O */

/* Portable .nmz format (docs/FORMATS.md). Builds the net if needed. Writes
 * format 3; optimizer state (velocity / Adam moments) is included when the
 * net has been trained, unless NMZ_SAVE_NO_OPTIMIZER is given. Files of
 * format 2 and 3 can be loaded. */
#define NMZ_SAVE_NO_OPTIMIZER 1u
/* NMZ_SAVE_STRUCTURE: the model without its parameters' values — the layers, their
 * parameters' names and shapes, the vocabulary, the tokenizer, the classes, the normalization and the
 * training settings — so a program can describe a model (show, a trace's printing) without its weights
 * (GPT-2 small: about 2 MiB instead of 476). The header's flag tells a reader; readers before it refuse
 * the file. Loaded, it is a structure-only net: its parameters' values are unset, and computing with it
 * (forward, predict, train, generate) or saving it whole fails with NMZ_ERR_STATE; its gradients and
 * optimizer state are never allocated. No optimizer state is written. */
#define NMZ_SAVE_STRUCTURE 2u
/* A model file copied without its optimizer state (NMZ_SAVE_NO_OPTIMIZER) or
 * without its values (NMZ_SAVE_STRUCTURE), piece by piece: the memory does
 * not grow with the model, the source is checked (layout, sizes, checksum)
 * as it is read, and the copy is the file nmz_net_save_ex writes of the
 * loaded model. A structure file's net, read whole with nmz_net_load_structure,
 * holds no values either: its tensors are shaped, nothing is allocated, so
 * any model file is read and checked in memory that does not grow with it.
 * Since 2.1.0. */
nmz_status nmz_file_copy(const char *src, const char *dst, unsigned keep);
nmz_status nmz_net_load_structure(nmz_net **out, const char *path);
nmz_status nmz_net_save(nmz_net *net, const char *path);
nmz_status nmz_net_save_ex(nmz_net *net, const char *path, unsigned flags);
nmz_status nmz_net_load(nmz_net **out, const char *path);

/* ------------------------------------------------------------------- trace */

typedef enum nmz_trace_phase {
    NMZ_TRACE_FORWARD = 0,
    NMZ_TRACE_LOSS,
    NMZ_TRACE_BACKWARD,
    NMZ_TRACE_UPDATE
} nmz_trace_phase;

typedef struct nmz_trace_item {
    const char *name;
    const nmz_tensor *t;
} nmz_trace_item;

#define NMZ_TRACE_MAX_SCALARS 8

/* A named number attached to an event: "L" (loss), "lr", "momentum", ... */
typedef struct nmz_trace_scalar {
    const char *name;
    double value;
} nmz_trace_scalar;

typedef struct nmz_trace_event {
    nmz_trace_phase phase;
    int64_t step;           /* 1-based number of the pass the event belongs to */
    int layer;              /* layer index, -1 for loss events              */
    int64_t time_step;      /* -1 unless a sequence layer emits per step    */
    const char *layer_type; /* "dense", "activation", "loss", ...           */
    const char *detail;     /* activation/loss name, or param name for updates */
    int n_scalars;          /* loss events: "L"; update events: "lr", "momentum" */
    nmz_trace_scalar scalars[NMZ_TRACE_MAX_SCALARS];
    int n_items;
    nmz_trace_item items[NMZ_TRACE_MAX_ITEMS];
} nmz_trace_event;

typedef void (*nmz_trace_fn)(const nmz_trace_event *ev, void *user);

/* Install (or with fn == NULL remove) a trace callback. Tensors inside an
 * event are only valid during the callback. */
void nmz_net_set_trace(nmz_net *net, nmz_trace_fn fn, void *user);

const char *nmz_trace_phase_name(nmz_trace_phase p);
/* Find an item by name in an event (NULL if absent). */
const nmz_tensor *nmz_trace_find(const nmz_trace_event *ev, const char *name);
/* Find a scalar by name; returns 1 and stores it in *out if present. */
int nmz_trace_scalar_get(const nmz_trace_event *ev, const char *name, double *out);
/* Write one event as one JSON line (no trailing comma, ends with '\n'). */
nmz_status nmz_trace_event_write_json(const nmz_trace_event *ev, FILE *f);
/* One event as a JSON object for a document that groups events by phase
 * (no newline, no phase or step; only the fields that apply). Since 2.1.0. */
nmz_status nmz_trace_event_write_json_obj(const nmz_trace_event *ev, FILE *f);
#define NMZ_HAVE_TRACE_JSON_OBJ 1

/* A recorder deep-copies every event it receives. Use
 * nmz_net_set_trace(net, nmz_trace_recorder_fn, rec). */
typedef struct nmz_trace_recorder nmz_trace_recorder;
nmz_status nmz_trace_recorder_create(nmz_trace_recorder **out);
void nmz_trace_recorder_free(nmz_trace_recorder *rec);
void nmz_trace_recorder_fn(const nmz_trace_event *ev, void *rec);
void nmz_trace_recorder_clear(nmz_trace_recorder *rec);
size_t nmz_trace_recorder_count(const nmz_trace_recorder *rec);
const nmz_trace_event *nmz_trace_recorder_get(const nmz_trace_recorder *rec, size_t i);
/* NMZ_ERR_NOMEM if a copy failed while recording (events were dropped). */
nmz_status nmz_trace_recorder_status(const nmz_trace_recorder *rec);

/* ----------------------------------------- what a text model does over a text
 * Computed where the model is (a program's own model, a server's model) so
 * that every program reports the same numbers. Each call puts back the net's
 * trace callback and its carry setting. A text model reads characters (a
 * vocabulary) or byte-level BPE tokens (a tokenizer): its units. Since
 * 2.1.0. */

/* A text in the model's units: nmz_vocab_encode with its vocabulary, or
 * its tokenizer's ids (special tokens' text read as plain text). Not a
 * text model: NMZ_ERR_ARG. *ids is malloc'd. */
nmz_status nmz_net_encode(const nmz_net *net, const char *text, size_t n, int **ids, int64_t *n_ids, uint32_t *bad);
/* How the views show unit `id` (UTF-8 in buf, which is returned): a
 * character itself, a space as "␣", a line break as "⏎", a tab as "\t",
 * other control characters as U+XXXX; a token's text, its spaces, line
 * breaks and tabs shown the same way, its other control bytes and the bytes
 * that are no whole character as \xNN (cut when buf is full: a buffer of nmz_net_unit_label_size bytes takes
 * it whole). ascii: in
 * ASCII ("' '", "\n" for a character's space and line break; '_' and "\n"
 * in a token; '.' or U+XXXX for any other non-ASCII character). An id out
 * of range: "#id". */
const char *nmz_net_unit_label(const nmz_net *net, int id, int ascii, char *buf, size_t n);
/* Since 2.3.0: the bytes a buffer needs for unit `id`'s whole label (nmz_net_unit_label, the same ascii), its
 * terminating NUL included: a buffer of this size is never cut, however long the token. */
size_t nmz_net_unit_label_size(const nmz_net *net, int id, int ascii);
/* "character" or "token" (plural: "characters", "tokens"); "" when the net
 * is not a text model. */
const char *nmz_net_unit_name(const nmz_net *net, int plural);
/* The number of units (the vocabulary's characters, the tokenizer's
 * tokens); 0 when the net is not a text model. */
int nmz_net_unit_count(const nmz_net *net);

/* The ids of a text under a character vocabulary, read as the text loader
 * reads a file (a leading BOM dropped, CRLF and a lone CR as LF) and
 * normalised with the vocabulary's flags. A character outside the
 * vocabulary: NMZ_ERR_ARG naming it, the character in *bad (may be NULL).
 * *ids is malloc'd. */
nmz_status nmz_vocab_encode(const nmz_vocab *v, const char *text, size_t n, int **ids, int64_t *n_ids, uint32_t *bad);

/* Since 2.3.0 (round 6a): how the model's tokenizer cuts a text (`tokenize "TEXT"`): per unit its id and where
 * its bytes are in the text given, text[at .. at + len). A BPE model: one span per token; a character model: one
 * per character (a CR LF is one line-break unit of 2 bytes, a character its vocabulary's normalisation removes
 * has none, a leading BOM none). Flags: NMZ_TOKENIZE_SPECIAL reads special tokens' text as those tokens (as
 * training data and a prime are read: what the command should show); NMZ_TOKENIZE_UNKNOWN makes a character
 * outside a character vocabulary a span of id -1 instead of an error. *spans malloc'd (free()). Not a text
 * model: NMZ_ERR_ARG. Show a unit with nmz_net_unit_label. */
typedef struct nmz_unit_span {
    int id;
    int64_t at, len;
} nmz_unit_span;
#define NMZ_TOKENIZE_SPECIAL 1u
#define NMZ_TOKENIZE_UNKNOWN 2u
nmz_status nmz_net_tokenize(const nmz_net *net, const char *text, size_t n, unsigned flags, nmz_unit_span **spans,
                            int64_t *count);
/* Since 2.3.0 (round 6a): the id of the unit written as `text`: its own bytes, or as the views label it
 * (nmz_net_unit_label, Unicode or ASCII: "␣the", "⏎", "\xNN"); -1 when the model has none such. */
int nmz_net_unit_find(const nmz_net *net, const char *text);
/* Since 2.3.0 (round 6b): step-by-step generation (`generate TEXT --top N`, a server's models.predict with ids).
 * NMZ_HAVE_NEXT_UNITS: nmz_next_unit, nmz_net_next_units and nmz_net_unit_bytes.
 * nmz_net_next_units: the `top` most likely units to follow ids[0..n) (unit ids of the model's vocabulary or
 * tokenizer, kept as ids: never re-encoded), with their probabilities at temperature 1 (generate's softmax of the
 * last position's logits, before any sampling control), the likeliest first, equal ones the smaller id first. top
 * has no bound but the vocabulary: *n_out = min(top, nmz_net_unit_count). The model reads its last context window
 * of the ids (nmz_net_context_length positions, from position 0; a recurrent model, or a Transformer with no
 * window, all of them), fed as generate feeds a prime, on the net's device; the net's carried state is reset
 * before and after (as generate's), its trace callback and carry setting put back. *out malloc'd (free()).
 * Refused (NMZ_ERR_ARG, saying so): an empty sequence (n < 1), top < 1, an id outside 0 .. units - 1; NMZ_ERR_STATE:
 * not a text model, or one that writes text about an image (it needs the image). The same call on any program
 * (a command-line program's own model, a server's) gives the same list. */
typedef struct nmz_next_unit {
    int id;
    double p; /* 0..1 */
} nmz_next_unit;
nmz_status nmz_net_next_units(nmz_net *net, const int *ids, int64_t n, int64_t top, nmz_next_unit **out,
                              int64_t *n_out);
/* Since 2.3.0 (round 6b): unit `id`'s raw bytes (a token's bytes, a special token's text, a character's UTF-8):
 * up to n of them into buf (no NUL added; buf may be NULL with n 0), returning the unit's whole length; 0 for an
 * id out of range or a net that is not a text model. Its visible label: nmz_net_unit_label. */
size_t nmz_net_unit_bytes(const nmz_net *net, int id, void *buf, size_t n);
/* Since 2.3.0 (round 6b): the model's end-of-text unit, where a text with no unit of its own begins (as generate
 * begins from an empty prime, and step-by-step generation from an empty text): a BPE model's first special token
 * (<|endoftext|>), else its line-break token; a character model's line break. -1 when it has none (or the net is
 * not a text model). */
int nmz_net_end_unit(const nmz_net *net);
#define NMZ_HAVE_NEXT_UNITS 1
/* Since 2.3.0 (round 6a): 1 when the net has been trained: a training step taken (nmz_net_step > 0), an
 * optimizer's state kept (in memory or in its model file), or read from a checkpoint inside an epoch. */
int nmz_net_trained(const nmz_net *net);

/* Gate activity of every LSTM and GRU layer over ids[0..n): one stream in
 * evaluation mode, the state carried through passes of 256 positions. */
typedef struct nmz_gate_layer {
    int layer;        /* the layer's index */
    int lstm;         /* 1: lstm (gate blocks i f g o), 0: gru (z r h~) */
    int64_t units;
    int64_t steps;       /* positions read */
    double *unit_sum;    /* [4 × units]: each block's values summed per unit (the candidate block, g or h~: 0) */
    int64_t hist[4][4];  /* per block: values < 0.1, 0.1-0.5, 0.5-0.9, > 0.9 */
} nmz_gate_layer;
typedef struct nmz_gate_stats {
    nmz_gate_layer *layers;
    int n;
} nmz_gate_stats;
nmz_status nmz_net_gate_stats(nmz_net *net, const int *ids, int64_t n, nmz_gate_stats *out);
void nmz_gate_stats_free(nmz_gate_stats *s);

/* What every attention head attends to over ids[0..n), in windows of the
 * context length (256 without one), each from position 0, in evaluation
 * mode: per head, the attention weight on each kind of key position against
 * what uniform attention gives, its entropy and its top weight, summed over
 * the queries from position 2 on. With them, the weights of one layer
 * (`layer`, a net layer index) and head (`head`, from 0) over the first
 * window, for a heatmap. */
enum {
    NMZ_ATTN_SELF,   /* the query's own position */
    NMZ_ATTN_PREV,   /* the previous character (token) */
    NMZ_ATTN_PREV2,  /* the character (token) two back */
    NMZ_ATTN_SAME,   /* earlier copies of the same character (token) */
    NMZ_ATTN_AFTER,  /* the character (token) after an earlier copy */
    NMZ_ATTN_WORD,   /* the start of the current word (a token: also one that begins with a space) */
    NMZ_ATTN_SEP,    /* the last space or punctuation (a token of them alone) */
    NMZ_ATTN_FIRST,  /* the window's first position */
    NMZ_ATTN_FAR,    /* more than 16 positions back */
    NMZ_ATTN_PATTERNS
};
typedef struct nmz_attn_layer {
    int layer, heads;
    int64_t queries;       /* the queries summed */
    double *mass, *base;   /* [heads × NMZ_ATTN_PATTERNS]: the weight on each pattern, and uniform attention's */
    double *entropy, *top; /* [heads]: the entropy of the weights, the largest weight */
} nmz_attn_layer;
typedef struct nmz_attn_stats {
    nmz_attn_layer *layers;
    int n;
    int64_t window; /* positions per window */
    int heads;      /* the chosen layer's heads */
    int64_t T;      /* positions of the first window */
    float *weights; /* [T × T]: the chosen head over the first window (query × key); NULL when head >= heads */
} nmz_attn_stats;
nmz_status nmz_net_attention_stats(nmz_net *net, const int *ids, int64_t n, int layer, int head, nmz_attn_stats *out);
/* The same per-head numbers from one forward attention event over ids
 * (positions from 0) of a character vocabulary, e.g. one recorded by a
 * trace: added to s (zeroed before the first). Other events are skipped.
 * (nmz_net_attention_stats counts a BPE model's tokens.) */
nmz_status nmz_attn_stats_add(nmz_attn_stats *s, const nmz_trace_event *ev, const int *ids, const nmz_vocab *v);
void nmz_attn_stats_free(nmz_attn_stats *s);

/* ---------------------------------------------------------- gradient check */

typedef struct nmz_gradcheck_result {
    size_t checked;      /* number of scalars compared                 */
    double max_abs_err;  /* max |analytic − numeric|                   */
    double max_rel_err;  /* max |a − n| / max(|a| + |n|, 1e-8)         */
    int worst_layer;     /* -1 means the input gradient                 */
    const char *worst_param; /* "W", "b", "x": the parameter's name, whole (2.3.0: an array of 16 bytes
                            that cut a longer one): the layer's own text, valid while the net and
                            its layers are; "" when nothing was compared  */
    size_t worst_index;
    double worst_analytic;
    double worst_numeric;
    size_t failures;     /* scalars with |a−n| > atol + rtol·max(|a|,|n|) */
    size_t kinks;        /* checks skipped, at a kink: a relu changed side, a
                            max-pool winner changed or (since 2.2.0) an l1
                            residual y − t changed sign within ±eps, so the
                            loss has no derivative there and the difference
                            quotient is meaningless (not counted in
                            `checked` nor in `failures`)                  */
} nmz_gradcheck_result;

/* Compare backprop gradients (all params and the input) with central
 * differences (L(w+eps) − L(w−eps)) / 2eps. Parameters are restored.
 * Tolerances: atol + rtol·max(|a|,|n|); pass 0 for defaults (1e-4, 2e-2). */
nmz_status nmz_net_gradcheck(nmz_net *net, const nmz_tensor *x, const nmz_tensor *t,
                             double eps, double atol, double rtol,
                             nmz_gradcheck_result *result);
/* Same, choosing the mode: training = 1 (dropout active; the PRNG state is
 * replayed before every forward pass so each pass sees the same mask) or
 * training = 0 (evaluation mode). nmz_net_gradcheck uses training = 1. */
nmz_status nmz_net_gradcheck_mode(nmz_net *net, const nmz_tensor *x, const nmz_tensor *t,
                                  double eps, double atol, double rtol, int training,
                                  nmz_gradcheck_result *result);

/* ------------------------------------------------------------ matrix product */

/* C[M,N] = A[M,K]·B[K,N], row-major floats, sums in float in increasing k.
 * TRANS_A: A is stored [K,M]; TRANS_B: B is stored [N,K] (not both);
 * ACCUMULATE: C += A·B. nmz_matmul is cache-blocked (and multi-threaded
 * when built with OpenMP); nmz_matmul_naive is the three-loop reference.
 * Both give bit-identical results. */
#define NMZ_MM_TRANS_A 1u
#define NMZ_MM_TRANS_B 2u
#define NMZ_MM_ACCUMULATE 4u
nmz_status nmz_matmul(int64_t M, int64_t N, int64_t K, const float *A, const float *B, float *C, unsigned flags);
nmz_status nmz_matmul_naive(int64_t M, int64_t N, int64_t K, const float *A, const float *B, float *C, unsigned flags);
/* Threads the library computes with (1 unless built with OpenMP): the number
 * nmz_threads_set gave, else OpenMP's (OMP_NUM_THREADS, or every core). */
int nmz_threads(void);
/* The threads of every product and parallel loop of the library, process-wide:
 * n > 0, or 0 for OpenMP's own default. OMP_NUM_THREADS is
 * read once, when the OpenMP runtime loads with the program, so a program
 * that sets it from its own configuration is too late; this is not. No
 * effect on the results (each output is computed by one thread, in a fixed
 * order), nor without OpenMP. NMZ_ERR_ARG unless 0 <= n <= 4096. */
nmz_status nmz_threads_set(int n);

/* ----------------------------------------------------------------- summary */

/* Write a human-readable multi-line summary of the architecture. Returns the
 * number of characters that would have been written (like snprintf). */
int nmz_net_summary(const nmz_net *net, char *buf, size_t n);


/* ------------------------------------------- models described in words */

/* The layer grammar and explained defaults of the program's `new`
 * command, so that every program building a model
 * from a description builds the same model and explains it in the same
 * words: the command-line program, neuromz-server and its clients. */
typedef void (*nmz_line_fn)(const char *line, void *user);
typedef struct nmz_model_env {
    nmz_line_fn print; /* each explanation line, without '\n' (NULL: quiet) */
    void *user;
    /* --data NAME -> the file to read into `path` (a server maps dataset
     * names to its files); NULL: NAME is the path. Non-zero = not available,
     * with a message in err. */
    int (*data_path)(const char *name, char *path, size_t n, char *err, size_t errn, void *user);
    /* called once the arguments are parsed, before anything is built; a
     * non-zero return stops with NMZ_ERR_STATE and an empty message (the
     * callback reported why) */
    int (*ready)(void *user);
    /* called after the last setting line (the program adds its device) */
    void (*after_settings)(void *user);
} nmz_model_env;

/* Build a net from the arguments of `neuromz new` without the command name:
 *   an input (784 | 1x28x28 | 28x28 | text) and layer specs
 *   written NUMBER:type:option=value (64:relu 8:conv:k=3:relu 8:pool:k=2 ...; a text model as `new text`
 *   writes it: text 320 64:embed 64 64:lstm 96:out; a time series as 64x4 32:proj 32 32:last 1); options
 *   --vocab ascii|FILE (text), --length --temperature --end --chat-user --chat-agent (a text model's generation
 *   settings),
 *   --loss, --normalize, --seed, --items/--no-items, --vocab ascii, --strip-diacritics,
 *   --unify-alef, and every training option of nmz_train_option.
 * Every choice is explained through env->print, one line each. On success
 * *out is the built net with its training configuration (and vocabulary). */
nmz_status nmz_model_new(int argc, char *const *argv, const nmz_model_env *env, nmz_net **out);
/* `new`'s tokenizer options (with --bpe N, round 6a): --digits grouped|runs|N, --max-repeat N, --symbols-apart /
 * --no-symbols-apart, --required FILE (through env->data_path, as --vocab FILE), --require TOKEN (repeatable).
 * The tokenizer keeps its recipe (nmz_bpe_build_file, the name --vocab gave). */

/* Since 2.3.0 (round 6a): the review of a tokenizer `new --bpe` built, before the model trains. Removing tokens:
 * the ones asked for and every token built only on them go (the check lists them all); every other token keeps its
 * id and its bytes, and the merges that stay keep their order. The places that went are filled, in the same ids,
 * with the next merges learned from the same text (env->data_path maps the recipe's name to a file, as for `new`;
 * it must have the same SHA-256) after the merges that stay, under the same rules, every token removed now or before
 * banned: exactly as many as went. Refused, with a sentence saying why and nothing changed: a trained net
 * (nmz_net_trained), a tokenizer without a recipe, a byte token, <|endoftext|>, a required or special token, one a
 * required token is built on, an id out of range, the text gone or changed (refused by the check too), or a text
 * with too few pairs left to fill the places (the removal only). The check gives the ids that would go (ascending;
 * *going malloc'd), so a program asks before removing; the removal gives the ids of the new tokens: the same ids,
 * *n_added == *n_going (*added malloc'd, may be NULL). The net's layers keep their sizes. */
nmz_status nmz_net_vocab_remove_check(const nmz_net *net, const int *ids, int n, const nmz_model_env *env, int **going,
                                      int *n_going);
nmz_status nmz_net_vocab_remove(nmz_net *net, const int *ids, int n, const nmz_model_env *env, int **added,
                                int *n_added);
/* One explanation line: "  WHAT  VALUE  [TAG]  WHY" in the columns `new` uses. */
void nmz_model_format(char *buf, size_t n, const char *what, const char *value, const char *tag, const char *why);

/* ------------------------------------------------ passes explained in words
 * The views a program prints of a pass (trace, step), of a text model's
 * gates and attention, and the numbers of a comparison, made by the library
 * so that a program and a server print the same lines from the same
 * numbers: a server computes where the model is and sends the lines. Every
 * view writes whole lines (without '\n') through print. Since 2.1.0. */
typedef struct nmz_explain_opts {
    int ascii;     /* ASCII symbols and labels instead of Unicode ones */
    int legend;    /* the legends: what each table and symbol means */
    int full;      /* nothing left out */
    int max_rows;  /* table rows before the rest is left out (0: every row) */
    int max_terms; /* sum terms written out before the rest is left out (0: every one) */
    int at_set;
    int64_t at_c, at_y, at_x; /* a convolution's position to follow (from 0) */
} nmz_explain_opts;
nmz_explain_opts nmz_explain_defaults(void); /* 12 rows, 6 terms */

/* How much of the last step's loss gradient reaches every step of a text,
 * at one recurrent layer (or, for a Transformer, at its first block's
 * input), from a pass of that loss alone. */
typedef struct nmz_survival {
    int64_t T;         /* steps */
    int layer;         /* the layer's index */
    char kind[8];      /* "rnn", "lstm", "gru", "gpt" */
    double *h;         /* |dL/dh_t| (gpt: |dL/dx_t|) */
    double *c;         /* lstm: |dL/dc_t|, else NULL */
    double *gate_prod; /* lstm: the mean over cells of the product of f after t; gru: of z */
    double *x;         /* |dL/de_t| at the embedding's output */
    int64_t *n_keep;   /* lstm, gru: units whose product from t on is at least 0.5 */
    int64_t units;
} nmz_survival;
/* from a recorded pass: layer < 0 = the first recurrent layer; 0 = made */
int nmz_survival_collect(const nmz_trace_recorder *rec, int layer, int64_t T, nmz_survival *sv);
void nmz_survival_free(nmz_survival *sv);
/* the mean factor per step from v[T-1] back to v[0]; *left = v[0] / v[T-1] */
double nmz_survival_rate(const double *v, int64_t T, double *left);
/* a comparison's numbers for one model: ids[0..T] (the text), the loss of
 * predicting ids[T] alone, followed back; layer_n: the recurrent layer from 1 */
nmz_status nmz_net_survival(nmz_net *net, const int *ids, int64_t T, int layer_n, nmz_survival *sv, double *loss);

/* One sample's pass as trace and step make it: the update previewed
 * (apply 0) or applied (a step); with NMZ_PASS_RECORD every event recorded;
 * with NMZ_PASS_VIEWS, for a text model, first a pass of the last step's loss
 * alone (its survival at recurrent layer `layer`, an index or -1; a
 * Transformer's |dL/dx_t|). */
typedef struct nmz_trace_pass {
    nmz_trace_recorder *rec;
    double loss;
    int64_t T;        /* a text model's steps (0 otherwise) */
    nmz_survival sv;  /* sv.T 0: none */
    double *grad_e;   /* a Transformer's |dL/dx_t| of the last step's loss, [T]; else NULL */
} nmz_trace_pass;
#define NMZ_PASS_RECORD 1u /* every event into out->rec */
#define NMZ_PASS_VIEWS 2u  /* a text model's pass of the last step's loss first (out->sv, out->grad_e) */
nmz_status nmz_net_trace_pass(nmz_net *net, const nmz_tensor *x, const nmz_tensor *t, const nmz_train_opts *o, int apply,
                              unsigned flags, int layer, nmz_trace_pass *out);
void nmz_trace_pass_free(nmz_trace_pass *p);

/* what to follow in a text model's views: unit, layer (an index), pos and
 * head from 0 or -1 (the view picks), attn_n the attention layer from 1 */
typedef struct nmz_explain_seq {
    int unit, layer;
    int64_t pos;
    int head, attn_n;
    const nmz_survival *sv; /* how far the gradient reaches (may be NULL) */
    const double *grad_e;   /* a Transformer's |dL/dx_t| (may be NULL) */
} nmz_explain_seq;
/* every value of a recorded pass with its formula (seq: a text model's
 * choices, NULL = the view picks); applied: a step's update, else a preview */
nmz_status nmz_explain_trace(const nmz_trace_recorder *rec, const nmz_net *net, const nmz_explain_opts *o, int applied,
                             const nmz_explain_seq *seq, nmz_line_fn print, void *user);
/* nmz_net_trace_pass (NMZ_PASS_VIEWS) with what one view prints recorded,
 * and nothing more: nmz_explain_trace of out->rec, with the same o->full
 * and seq's layer and attn_n (seq NULL: the defaults), prints the lines it
 * prints of the whole pass; with other choices it is refused (NMZ_ERR_ARG).
 * Of each weight's update it keeps the rows the view's table shows (all of
 * them with o->full), so a large model's trace is about its pass's values
 * (SmolLM-135M over 15 positions: a peak of 2.6 GiB instead of 6.8). The
 * pass, its loss and a step's update are nmz_net_trace_pass's. A trace kept
 * whole (to write it, or for more than one view) needs nmz_net_trace_pass. */
nmz_status nmz_net_trace_view(nmz_net *net, const nmz_tensor *x, const nmz_tensor *t, const nmz_train_opts *o, int apply,
                              const nmz_explain_opts *eo, const nmz_explain_seq *seq, nmz_trace_pass *out);
/* a text model's gate activity (nmz_net_gate_stats) */
nmz_status nmz_explain_gates(const nmz_gate_stats *gs, const nmz_net *net, const nmz_explain_opts *o, nmz_line_fn print,
                             void *user);
/* a matrix as rows of numbers (max_rows, max_cols 0: all of them; title may be NULL) */
nmz_status nmz_explain_matrix(const char *title, const nmz_tensor *t, int64_t max_rows, int64_t max_cols, const nmz_explain_opts *o,
                              nmz_line_fn print, void *user);
/* one character for v on a scale lo..hi: ' ' (lo) to '@' (hi) */
char nmz_explain_heat(double v, double lo, double hi);
/* what its heads attend to and one head's heatmap (nmz_net_attention_stats; ids: the first window's) */
nmz_status nmz_explain_attention(const nmz_attn_stats *as, const int *ids, int layer_n, int head_n, const nmz_net *net,
                                 const nmz_explain_opts *o, nmz_line_fn print, void *user);
/* A Hugging Face GPT-2 directory (config.json, model.safetensors, vocab.json,
 * merges.txt, e.g. openai-community/gpt2) as a NeuroMZ net with the same
 * arithmetic: embedding, learned positions, pre-LN
 * blocks with gelu_tanh, a final LayerNorm, the tied LM head without bias,
 * GPT-2's tokenizer. `print` (may be NULL) receives a few progress lines. */
nmz_status nmz_import_gpt2(nmz_net **out, const char *dir, nmz_line_fn print, void *user);
/* A model made elsewhere (since 2.1.0): PATH is a checkpoint's
 * directory or its weights file. The format is detected from the file
 * (safetensors, GGUF, PyTorch .bin, ONNX initializers; Keras is recognised
 * and refused by name), the architecture read from
 * config.json beside the weights (or GGUF's metadata) through a registry
 * (model_type or architectures: GPT-2, nmz_import_gpt2's net, and decoders
 * with RMSNorm, rotary attention and a gated feed-forward). `print` (may be NULL) receives a few progress
 * lines. nmz_import_formats / nmz_import_architectures list what is read
 * (names[0..max-1]; they return the count). */
nmz_status nmz_import(nmz_net **out, const char *path, nmz_line_fn print, void *user);
/* The same, saying what was found: the format, the architecture's row, and the quantised GGUF
 * types the weights were dequantised from into float32 ("Q4_K, Q6_K"; "" when none). format and
 * architecture are the library's own texts, whole ("" when the import failed early); since 2.3.0
 * pointers (they were arrays of 32 that cut the architecture's name). dequantised holds every type
 * the reader dequantises at once (86 bytes), so it stays an array. */
typedef struct nmz_import_report {
    const char *format;
    const char *architecture;
    char dequantised[96];
} nmz_import_report;
nmz_status nmz_import_ex(nmz_net **out, const char *path, nmz_line_fn print, void *user, nmz_import_report *report);
/* The files an import of PATH reads (since 2.1.0): its weights file, an ONNX file's external data, and beside
 * them (or in the folder above, for an ONNX export's onnx/ folder) config.json, vocab.json, merges.txt and
 * tokenizer.json when they are there. Each has its path here and a path below one folder (rel, '/' between
 * names); a folder holding the files at those paths, imported at import_rel below it ("." for the folder itself),
 * gives the same model as importing PATH: what a program sends a server. *files is malloc'd (free it: one
 * free() gives back the records and their texts). Since 2.3.0 path and rel point to whole texts in that block
 * (they were arrays of 1200 and 400 that refused longer paths); import_rel must have room for its text (else
 * NMZ_ERR_ARG says how much it needs). */
typedef struct nmz_import_file {
    char *path;
    char *rel;
} nmz_import_file;
nmz_status nmz_import_files(const char *path, nmz_import_file **files, int *n, char *import_rel, size_t irn);
int nmz_import_formats(const char **names, int max);
int nmz_import_architectures(const char **names, int max);
#define NMZ_HAVE_IMPORT 1
#define NMZ_HAVE_GPT2_IMPORT 1

/* Training options as the program spells them: argv[*i] (and its value)
 * into *o; *mask records which were given. Returns 1 if consumed (*i then
 * points at its last argument), 0 if argv[*i] is not a training option, -1
 * for a bad value (nmz_last_error says why). Options: --lr --momentum
 * --batch --epochs --target-loss --optimizer --beta1 --beta2 --eps
 * --schedule --step-size --gamma --min-lr --weight-decay --decay-all
 * --warmup --shuffle --no-shuffle --carry --no-carry --val --clip
 * --patience --seq-len --accumulate (since 2.2.0). */
#define NMZ_SET_LR 1u
#define NMZ_SET_MOMENTUM 2u
#define NMZ_SET_BATCH 4u
#define NMZ_SET_EPOCHS 8u
#define NMZ_SET_TARGET 16u
#define NMZ_SET_SHUFFLE 32u
#define NMZ_SET_OPTIMIZER 64u
#define NMZ_SET_BETAS 128u
#define NMZ_SET_SCHEDULE 256u
#define NMZ_SET_VAL 512u
#define NMZ_SET_CLIP 1024u
#define NMZ_SET_CARRY 2048u
#define NMZ_SET_PATIENCE 4096u
#define NMZ_SET_SEQLEN 8192u
#define NMZ_SET_DECAY 16384u
#define NMZ_SET_WARMUP 32768u
#define NMZ_SET_ACCUMULATE 65536u /* since 2.2.0 */
int nmz_train_option(int argc, char *const *argv, int *i, nmz_train_opts *o, unsigned *mask);
/* The configuration in one line ("adam lr 0.001 (beta1 0.9, ...), batch 32, ..."); a fraction of the run's rate
 * or updates (min_lr_fraction, warmup_fraction) is written as such ("warm-up 5% of the updates"). --warmup and
 * --min-lr take one as a percentage ("5%", "10%"); a plain number is absolute and clears it. What fits in the buffer
 * is written (cut, NUL-terminated); returns the whole text's length, without the NUL, as snprintf does (since 2.3.0;
 * void before): a buffer of the result + 1 bytes holds it whole, and buf NULL with n 0 only measures. */
size_t nmz_train_describe(const nmz_train_opts *o, char *buf, size_t n);

/* A net's training settings by name, as a program's `set NAME VALUE` and `show` write them: the stored
 * training configuration (the one training starts from when a run gives no options of its own) and the loss.
 * Names: optimizer lr schedule batch epochs loss (the main ones), momentum beta1 beta2 eps weight-decay
 * decay-all warmup step-size gamma min-lr lr-steps target-loss shuffle val patience clip seq-len carry.
 * Values are text: numbers, the names nmz_train_option takes, on/off for decay-all, shuffle and carry, a loss
 * spec for loss, `none` for lr-steps when there are none. Since 2.1.0. nmz_net_train_setting writes what fits in
 * the buffer (cut, NUL-terminated; lr-steps is as long as its list since 2.3.0); nmz_net_train_setting_size gives
 * the bytes a buffer needs for it whole, the NUL included (0: no such setting or net), like
 * nmz_net_unit_label_size. */
int nmz_train_setting_count(void);
const char *nmz_train_setting_name(int i);   /* NULL out of range */
int nmz_train_setting_main(int i);           /* 1: one of the main ones */
int nmz_train_setting_index(const char *name); /* -1: not a setting */
nmz_status nmz_net_train_setting(const nmz_net *net, int i, char *buf, size_t n);
size_t nmz_net_train_setting_size(const nmz_net *net, int i); /* since 2.3.0 */
/* change one, checked as nmz_train_option (and nmz_net_set_loss_spec) check it; on an error the net is
 * unchanged and the message names the setting */
nmz_status nmz_net_set_train_setting(nmz_net *net, const char *name, const char *value);

/* ------------------------------------------------------------------------------------------------------------------
 * The network explorer (since 2.3.0, round 6c; NMZ_HAVE_EXPLORE). A net seen as stages: a stage is a group of
 * neurons drawn as one column, with the lines (weights) from the stage it reads. A net layer is one stage, except
 * that a layer with parts is several (a Transformer block: its layernorms, attention q, k, v, context and output, the
 * two residual adds, its ffn's hidden and output layers), a recurrent layer adds the stage its recurrent weights make,
 * and a dense, conv2d or tied output layer followed by an activation layer is one stage (Z from the first, A from the
 * activation: the activation layer has no stage of its own). Names are human ("layer 1 · embedding",
 * "block 3 · ffn hidden", "layer 5 · dense + relu"), unique in the net, and the same in every program.
 *
 * A stage's units are its neurons: per position for a sequence (a Transformer's d_model, not T·d_model), a map's
 * channels (a conv layer's filters), a vector's values. Its source is the stage it reads (-1: the net's input,
 * the tokens or the input values; a recurrent stage's source is the layer's output stage: the previous step's h).
 * Links (the lines from source unit i to unit j):
 *   NMZ_LINKS_DENSE       unit j reads every source unit i through w[j][i]
 *   NMZ_LINKS_ONE_TO_ONE  unit j reads source unit j through one weight g[j] (layernorm, rmsnorm, batchnorm)
 *   NMZ_LINKS_KERNEL      a conv filter j reads input channel i through a kh×kw kernel (kernel = kh·kw numbers)
 *   NMZ_LINKS_TABLE       an embedding: the source is the vocabulary (inputs = its size), line t→j is table[t][j]
 *   NMZ_LINKS_NONE        no weights: attention's mixing (the context), pooling, posenc, the residual adds,
 *                         flatten, dropout, a standalone activation, last_step, time_mean, a join, patches, unpatch,
 *                         a recurrent layer's output from its gates
 *
 * Input, Z and A of a unit at one position (the stage's own positions: a sequence's steps, a map's pixels in
 * row-major order; a vector has one, which every pos gives):
 *   a stage with weights (DENSE, KERNEL, TABLE, ONE_TO_ONE): Input = what reaches the neuron before its own bias and
 *     activation: Σ w·x (Z − bias) for DENSE and KERNEL (a recurrent layer: x_t·W_x alone, the input's part;
 *     rope attention: x·W before the rotation), the table row for TABLE, the normalised value x̂ (layernorm,
 *     batchnorm: (x − μ)/σ; rmsnorm: x/rms) for ONE_TO_ONE; Z = after its weight and bias (pre-activation: a
 *     recurrent layer's x_t·W_x + h_{t−1}·W_h + b, rope attention's rotated q and k); A = after its activation
 *     (A = Z without one; a dense/conv/tied output followed by an activation layer: that layer's output; a gated
 *     layer's gates: σ for i f o z r, tanh for g and h~)
 *   a stage without weights (NONE): Input = the value it reads at that unit (the residual adds: the branch's output,
 *     before the input is added; posenc: x before P[t]; an LSTM's output: c_{t−1}; a GRU's: h_{t−1}), or its output
 *     when there is no one such value (pooling, the context, flatten, join, patches, unpatch, last_step,
 *     time_mean); Z = its output before an activation; A = its output (a standalone activation layer: Input = Z = z,
 *     A = act(z); an LSTM's output: Z = c_t, A = h_t).
 *   the recurrent stage: Input = Z = A = what the recurrent weights add at that step (h_{t−1}·W_h; a GRU's h~ part:
 *     (r ⊙ h_{t−1})·W_h~). */
#define NMZ_HAVE_EXPLORE 1
typedef enum nmz_links { NMZ_LINKS_NONE = 0, NMZ_LINKS_DENSE, NMZ_LINKS_ONE_TO_ONE, NMZ_LINKS_KERNEL, NMZ_LINKS_TABLE } nmz_links;
typedef struct nmz_stage {
    const char *name;   /* owned by the net, valid while it lives and its layers do not change */
    int layer;          /* the net layer it belongs to (0-based) */
    int source;         /* the stage it reads, -1: the net's input */
    int64_t units;      /* its neurons */
    int64_t inputs;     /* the source's units (TABLE: the vocabulary size; source -1: the net's input size) */
    nmz_links links;
    int64_t kernel;     /* numbers per link: KERNEL kh*kw, DENSE, ONE_TO_ONE and TABLE 1, NONE 0 */
    int has_bias;
    int has_values;     /* Input/Z/A can be read for it (nmz_net_stage_values) */
    int activation;     /* the nmz_act of its A, -1 when A = Z or its activation is none of nmz_act (act_name) */
    const char *act_name; /* its A's activation by name ("relu", "gelu", "silu", "gates": a gated layer's own
                           * σ and tanh), NULL when A = Z; static */
} nmz_stage;
/* the stages of a net (built or not, a structure-only net too: nmz_net_load_structure, nmz_model_file_net); 0 for
 * NULL or a net without layers */
int nmz_net_stage_count(const nmz_net *net);
nmz_status nmz_net_stage(const nmz_net *net, int s, nmz_stage *out); /* NMZ_ERR_ARG: no such stage (saying so) */
/* the stage called `name` (as nmz_stage.name), -1 when none is */
int nmz_net_stage_find(const nmz_net *net, const char *name);
/* The weights of units [from, from+count) × source units [in_from, in_from+in_count) of stage s:
 * w[count][in_count][kernel] row-major (NULL: skip), bias[count] (NULL: skip; zeros when the stage has none).
 * ONE_TO_ONE: in_from, in_count must be from, count (the same units) and w is w[count]. NONE: w is not written.
 * TABLE: in_* are token ids. Refused in a sentence (NMZ_ERR_ARG): no such stage, a range outside its units or
 * inputs, count or in_count < 0. Only the slice is read; nothing is allocated for it (the caller's buffers). A
 * device's weights are read where they are newest. */
nmz_status nmz_net_stage_weights(nmz_net *net, int s, int64_t from, int64_t count, int64_t in_from, int64_t in_count,
                                 float *w, float *bias);
/* One forward pass in evaluation mode (a text model: ids[0..n), x NULL; any other model: x, one sample [1, input...],
 * ids NULL) and, for every ask, units [from, from+count) of its stage at position pos (the position of the text's
 * ids, 0-based, -1 the last; another model: of the stage's own positions): input, z, a (each float[count], NULL:
 * skip). Only the asked values are kept: each stage's values are taken from the pass as its layer computes them, not
 * every layer's outputs. A text model reads its last context window of the ids (nmz_net_context_length positions, as
 * nmz_net_next_units does): a position before it is refused, saying so. Refused in a sentence: no such stage, a unit
 * range outside the stage, a position outside the text (or the stage's positions), an id outside the vocabulary, a
 * structure-only net (no values to compute with), and (NMZ_ERR_NOMEM) a pass that does not fit in memory. On any
 * backend (a device's pass, its values brought to the host); the net's carried state is reset before and after, its
 * trace callback and carry setting put back. */
typedef struct nmz_stage_ask {
    int stage;
    int64_t from, count;
    float *input, *z, *a;
} nmz_stage_ask;
nmz_status nmz_net_stage_values(nmz_net *net, const int *ids, int64_t n, const nmz_tensor *x, int64_t pos,
                                nmz_stage_ask *asks, int n_asks);
/* Since round 6d: the same, and at[k] (at may be NULL) the position ask k's values were read at: pos, or -1 resolved
 * (a text's last position; another model's: the stage's last of its own positions, a vector stage's one: 0). */
nmz_status nmz_net_stage_values_at(nmz_net *net, const int *ids, int64_t n, const nmz_tensor *x, int64_t pos,
                                   nmz_stage_ask *asks, int n_asks, int64_t *at);
/* A model file read a slice at a time: its structure (a structure-only net, nothing allocated for its values) and
 * where each parameter's values are in the file; nmz_model_file_stage_weights reads only the asked slice's bytes at
 * their offsets (the same arguments and result as nmz_net_stage_weights on the loaded net). The file's checksum is
 * not checked (that would read the whole file): a file changed after it was opened gives what it now holds. Refused:
 * a structure file (it has no values). One thread at a time per nmz_model_file. */
typedef struct nmz_model_file nmz_model_file;
nmz_status nmz_model_file_open(const char *path, nmz_model_file **out);
nmz_net *nmz_model_file_net(const nmz_model_file *f); /* the structure, owned by f */
nmz_status nmz_model_file_stage_weights(nmz_model_file *f, int s, int64_t from, int64_t count, int64_t in_from,
                                        int64_t in_count, float *w, float *bias);
void nmz_model_file_close(nmz_model_file *f);
/* Training items with their lengths (since round 6c): an item may hold any byte, a zero byte too; the hash of an item
 * without one is the one nmz_net_set_data_source and nmz_net_knows_item give, so the files written before are read
 * as they were. lens NULL: each item's strlen. */
nmz_status nmz_net_set_data_source_n(nmz_net *net, const char *path, const char *const *items, const size_t *lens,
                                     int64_t n_items);
int nmz_net_knows_item_n(const nmz_net *net, const void *item, size_t len); /* as nmz_net_knows_item */
int nmz_bpe_find_n(const nmz_bpe *b, const void *token, size_t len);       /* as nmz_bpe_find, with a length */
#define NMZ_HAVE_KNOWS_ITEM_N 1 /* these three */

/* ------------------------------------------------------------------------------------------------------------------
 * Embeddings, chunks and collections (since 2.3.0, round 6d; NMZ_HAVE_COLLECTIONS; docs/FORMATS.md for the files).
 *
 * The embedding of a text: a text model's final hidden state per token, the input of its output layer (the last
 * dense or tied output layer; after the final norm when the net has one), D = nmz_net_embed_dim values per token (a
 * Transformer's d_model, an LSTM's hidden size; the logits are not an embedding), pooled over the text's tokens
 * (NMZ_EMBED_MEAN, the default: their mean; NMZ_EMBED_LAST: the last token's) and scaled to length 1 (a zero vector
 * stays zero). A text longer than the model's window (nmz_net_context_length; a Transformer with none: its training
 * sequence length) is read window by window, the windows side by side, each from a state of its own (every position
 * read once): the mean is over every token, last the last window's last token; a recurrent model carries its state
 * through the whole text. Evaluation mode, on the net's device (CPU or GPU); the net's carried state is reset before
 * and after, its trace callback and carry setting put back; the pass's memory is checked first (NMZ_ERR_NOMEM, saying
 * what it needs). Refused in a sentence (NMZ_ERR_STATE): not a text model (embedding input and a vocabulary or
 * tokenizer), an image-text or image-output model, a net with no layer before its output; NMZ_ERR_ARG: an empty text,
 * an id outside the units. */
typedef enum nmz_embed_pool { NMZ_EMBED_MEAN = 0, NMZ_EMBED_LAST } nmz_embed_pool;
const char *nmz_embed_pool_name(nmz_embed_pool p);                   /* "mean", "last" */
nmz_status nmz_embed_pool_parse(const char *s, nmz_embed_pool *out); /* "mean" | "last", else NMZ_ERR_ARG */
/* D, or -1 when the net makes no embedding (the reasons above; a structure-only net has a D too) */
int64_t nmz_net_embed_dim(const nmz_net *net);
/* ids[0..n) (n >= 1, the model's unit ids) into out[D] */
nmz_status nmz_net_embed(nmz_net *net, const int *ids, int64_t n, nmz_embed_pool pool, float *out);
/* text bytes (any byte, a zero byte too) through the model's tokenizer (special tokens' text read as plain text; a
 * character outside a character vocabulary left out); *tokens (NULL: not asked): the units read */
nmz_status nmz_net_embed_text(nmz_net *net, const char *text, size_t len, nmz_embed_pool pool, float *out,
                              int64_t *tokens);
/* count texts at once into out[count × D]: texts that fit one window go through in batches (padded on the right: a
 * causal or recurrent model's positions never see what follows them; a model whose positions see the later ones,
 * attn=full, reads them one at a time), each the same as nmz_net_embed of it alone up to rounding; a batch that does
 * not fit in memory is halved */
nmz_status nmz_net_embed_batch(nmz_net *net, const int *const *ids, const int64_t *n, int64_t count,
                               nmz_embed_pool pool, float *out);
/* count texts (texts[k], lens[k] bytes) through the tokenizer as nmz_net_embed_text, embedded together as
 * nmz_net_embed_batch into out[count × D]; tokens[k] (tokens may be NULL): the units read. A text with no unit the
 * model knows (an empty one too) is not refused here: its tokens[k] is 0 and its vector zeros (the caller skips it) */
nmz_status nmz_net_embed_texts(nmz_net *net, const char *const *texts, const size_t *lens, int64_t count,
                               nmz_embed_pool pool, float *out, int64_t *tokens);
/* what makes two models' vectors comparable, as 16 lowercase hex digits and a NUL into out (n >= 17): its units (the
 * vocabulary's characters, the tokenizer's tokens), its layers' kinds and sizes, and D. Training leaves it as it is;
 * growing the model or another tokenizer changes it. */
nmz_status nmz_net_embed_fingerprint(const nmz_net *net, char *out, size_t n);

/* Chunks: a text cut into pieces of about `chunk` units of the model (its tokens; a character model's characters)
 * with `overlap` units shared by neighbours (0 <= overlap < chunk; chunk is cut to the model's window). A chunk
 * starts at a word (white space before it skipped) and ends at the last sentence end (". " "! " "? ", after a closing
 * quote or bracket too, and 。！？) or line end in its last quarter when there is one, else at the last word boundary
 * there, else where its units end; never inside a UTF-8 character. nmz_net_chunk_next: the chunk of text[at..len):
 * out->start (at, past white space), out->end, and out->next (where the next one starts; len after the last). final
 * 0: the text goes on after len (a file read in pieces): when the chunk needs more of it, out->more = 1 and nothing
 * else is set (give a longer buffer from the same place). No chunk left (only white space): start = end = next = len.
 * A model file's structure (nmz_net_load_structure) is enough: only the tokenizer is used. */
typedef struct nmz_chunk {
    size_t start, end, next;
    int more;
} nmz_chunk;
nmz_status nmz_net_chunk_next(const nmz_net *net, const char *text, size_t len, size_t at, int64_t chunk,
                              int64_t overlap, int final, nmz_chunk *out);
/* every chunk of a whole text: fn(user, start, end, line) with its first line (1-based); non-zero stops (NMZ_OK) */
typedef int (*nmz_chunk_fn)(void *user, size_t start, size_t end, int64_t line);
nmz_status nmz_net_chunk_text(const nmz_net *net, const char *text, size_t len, int64_t chunk, int64_t overlap,
                              nmz_chunk_fn fn, void *user);

/* A collection: texts (items) and their vectors made by one model, in a file PATH (NAME.nmzc by convention) and its
 * index PATH.hnsw. Items have an id (in order, never used again in that collection), their text (any bytes), where
 * they came from (a source: the file's name as given, "" for a single text; start and end: byte offsets in it; line:
 * the first, 1-based) and a vector of D floats. The file is append-only (items, removal marks, each record with its
 * CRC): an interrupted write loses at most its last record (opening checks the tail; one opened writable is cut back,
 * nmz_coll_info.repaired says how many bytes). Opening reads no texts and no vectors: per record its place, per id 12
 * bytes (its place and source) and a bit. Removed items' space comes back by a compaction (the live items written into
 * a new file, their ids kept, which replaces the old one): remove does it when the removed items pass compact_removed
 * percent of those in the file (0: never), nmz_coll_compact at any time.
 *
 * Search: the k nearest live items by dot product (cosine for length-1 vectors), best first, equal scores the smaller
 * id first. Below hnsw_min_items live items, or with exact, every vector is read from the file a block at a time (a
 * collection larger than memory is searched too). From hnsw_min_items on, the collection keeps an HNSW index (Malkov &
 * Yashunin): built when it gets there (or at the first search or add that needs it), then kept up to date (an add
 * inserts, a remove marks: a marked node stays as a path and is never returned; rebuilt when the marked pass
 * hnsw_rebuild_removed percent of its nodes, the old one serving until the new one is there). The index holds its
 * graph and a copy of the vectors in memory: its memory is checked before it is loaded or built (NMZ_ERR_NOMEM in a
 * sentence when it does not fit: an exact search still works; adds go on and the index catches up when it fits). A
 * search through it reads ef = max(hnsw_ef_search, k) candidates. nmz_coll_flush (and close, of a collection opened
 * writable) writes it to PATH.hnsw; an index file older than the items is caught up when it is loaded, one of another
 * file (a compaction) or damaged is built again. A build (or a catch-up) writes the index file too, a collection opened
 * to be read as well when its folder is writable (so the next open loads it; a new file of a name of its own,
 * PATH.hnsw.HEX.tmp, renamed over the old in one step: a reader and a writer may both write one). hnsw_m and
 * hnsw_ef_construction apply to an index built from then on. A compaction keeps the index in memory when none of its
 * nodes is removed (the ids and vectors are the same), else rebuilds it.
 *
 * Building: the nodes are linked by the library's threads (nmz_threads, nmz_threads_set: a server's CPU threads
 * setting), each node by one thread, the links of a node under its own lock (as hnswlib); with one thread (or without
 * OpenMP) the same items added in the same order give the same graph, with more the graph depends on the threads'
 * timing (its quality does not). hnsw_background 0 (the default): the call that needs the index builds it (a search,
 * an add past hnsw_min_items, a remove past hnsw_rebuild_removed). hnsw_background 1: no call builds it; until the
 * caller's build is done a search is exact (*method "exact"; during a rebuild the old index serves). The caller's
 * build, in steps (the collection's lock as each says), so that searches and adds go on while it runs:
 *   nmz_coll_index_wanted (a reader): 1 when an index is wanted (none yet, or a rebuild due) and no build runs;
 *   nmz_coll_index_begin (a reader): a copy of what is in the collection now (blocks, removed ids; a file of its own);
 *   nmz_coll_index_run (no lock: the collection may be read and written meanwhile): its file loaded and caught up,
 *     or the graph built, over the copy; the index file written;
 *   nmz_coll_index_refresh (a reader): the copy brought up to date, *pending the items added since (run again to put
 *     them in without the lock; repeat while that shrinks);
 *   nmz_coll_index_finish (the writer): the rest added since put in, the removed since marked, the index swapped in;
 *     a compaction a remove left for after the build (a compaction does not run while a build reads the file:
 *     nmz_coll_compact refuses it, NMZ_ERR_STATE) runs now. A failure (NMZ_ERR_NOMEM in a sentence, the memory check's)
 *     is said here, and the collection does not try again until something changes;
 *   nmz_coll_index_cancel (any thread, during run: run stops soon, NMZ_ERR_STATE), nmz_coll_index_abandon (instead of
 *     finish: the build dropped; c may be NULL once the collection is closed). Finish or abandon every build before
 *     the collection is closed.
 *
 * Models: a collection belongs to the model that makes its vectors (nmz_coll_model: its name, the version that made
 * them, a fingerprint, D). Adding or checking with another name, another D, or another fingerprint (both given) is
 * refused (NMZ_ERR_STATE, a sentence naming both); the same model at another version with the same D is not: each
 * block of items keeps the version that made it (nmz_coll_info.version_oldest, version_newest).
 *
 * Threads: nmz_coll_search, _get, _next, _info_get, _sources, _model_of, _check_model, _verify, _index_wanted,
 * _index_begin and _index_refresh may run at the same time on one collection from several threads (the file is read under its lock; a first search may load the index,
 * one reader at a time); _add, _remove, _remove_source, _compact, _flush, _set_params and _close need the collection
 * to themselves (the caller's lock: a reader-writer lock). Different collections: any threads. One process writes a
 * collection at a time (no lock between processes). Little-endian machines only (NMZ_ERR_UNSUPPORTED otherwise). */
typedef struct nmz_coll nmz_coll;
typedef struct nmz_coll_model {
    const char *name;        /* the model's name: a server's model; locally its name, else its file's name */
    int64_t version;         /* the version that makes the vectors (0: none known) */
    const char *fingerprint; /* nmz_net_embed_fingerprint, or NULL / "" (not compared) */
    int64_t dim;             /* D */
} nmz_coll_model;
typedef struct nmz_coll_params {
    int64_t hnsw_min_items;       /* live items from which the collection keeps an index (20000; 0: always) */
    int64_t hnsw_m;               /* an index node's links (16, 2 or more; level 0 has twice as many) */
    int64_t hnsw_ef_construction; /* candidates an insert looks at (200) */
    int64_t hnsw_ef_search;       /* candidates a search looks at (100; at least k) */
    int hnsw_rebuild_removed;     /* percent of the index's nodes removed that rebuilds it (20; 1 to 100) */
    int compact_removed;          /* percent of the file's items removed that compacts it (30; 0 = never) */
    int hnsw_background;          /* 1: the caller builds the index (nmz_coll_index_*, below); 0 (default): the call that needs it */
} nmz_coll_params;
nmz_coll_params nmz_coll_params_defaults(void); /* the numbers above (a program's settings start from these) */
/* a new collection (path must not exist; an old PATH.hnsw goes), opened writable; p NULL: the defaults */
nmz_status nmz_coll_create(const char *path, const nmz_coll_model *m, const nmz_coll_params *p, nmz_coll **out);
nmz_status nmz_coll_open(const char *path, const nmz_coll_params *p, int writable, nmz_coll **out);
nmz_status nmz_coll_set_params(nmz_coll *c, const nmz_coll_params *p);
nmz_status nmz_coll_flush(nmz_coll *c); /* the index written when it changed (PATH.hnsw removed below hnsw_min_items) */
void nmz_coll_close(nmz_coll *c);       /* flushes a writable one (a failure: the next open catches the index up) */
nmz_status nmz_coll_model_of(const nmz_coll *c, nmz_coll_model *out); /* strings owned by c; version: the newest */
nmz_status nmz_coll_check_model(const nmz_coll *c, const nmz_coll_model *m);
typedef struct nmz_coll_new {
    const char *text;      /* len bytes (any) */
    size_t len;
    const char *source;    /* the file as given; "" or NULL: a single text */
    int64_t start, end, line; /* in that file (0 0 0: none) */
    const float *vec;      /* D floats, stored as they are (give length-1 vectors) */
} nmz_coll_new;
/* n items (m checked first, its version kept with them) as one record: ids *first_id .. *first_id + n - 1 */
nmz_status nmz_coll_add(nmz_coll *c, const nmz_coll_model *m, const nmz_coll_new *items, int64_t n, int64_t *first_id);
/* the live ones of ids[0..n) removed (*removed: how many; others passed over) */
nmz_status nmz_coll_remove(nmz_coll *c, const int64_t *ids, int64_t n, int64_t *removed);
nmz_status nmz_coll_remove_source(nmz_coll *c, const char *source, int64_t *removed); /* every item of that file */
nmz_status nmz_coll_compact(nmz_coll *c);
typedef struct nmz_coll_info {
    int64_t items, removed;          /* live items; removed ones still in the file */
    int64_t dim, next_id, sources;   /* D; the next id; files with live items */
    int64_t bytes, index_bytes;      /* the file's bytes; the index file's (0: none) */
    int64_t index_nodes, index_removed; /* of the index in memory (0 0: not loaded) */
    int indexed;                     /* it keeps an index (items >= hnsw_min_items) */
    int64_t version_oldest, version_newest; /* the model's versions that made the live items' vectors */
    int64_t created, changed;        /* unix seconds */
    int64_t repaired;                /* bytes of an interrupted write opening dropped */
    int index_building;              /* an index is being built (nmz_coll_index_begin .. finish) */
} nmz_coll_info;
nmz_status nmz_coll_info_get(nmz_coll *c, nmz_coll_info *out);
typedef struct nmz_coll_hit {
    int64_t id;
    float score;
    int64_t start, end, line;
} nmz_coll_hit;
/* the k (>= 1) nearest of vec (D floats) into hits[k], *n of them (fewer when the collection has fewer); *method:
 * "exact" or "hnsw" (static) */
nmz_status nmz_coll_search(nmz_coll *c, const float *vec, int64_t k, int exact, nmz_coll_hit *hits, int64_t *n,
                           const char **method);
typedef struct nmz_coll_item {
    int64_t id;
    char *text;            /* malloc'd, len bytes and a NUL: free() it */
    size_t len;
    const char *source;    /* owned by the collection */
    int64_t start, end, line;
    int64_t version;       /* the model's version that made its vector */
} nmz_coll_item;
/* item id (NMZ_ERR_NOT_FOUND: none, or removed); vec NULL or D floats */
nmz_status nmz_coll_get(nmz_coll *c, int64_t id, nmz_coll_item *out, float *vec);
nmz_status nmz_coll_next(nmz_coll *c, int64_t after, int64_t *id); /* the first live id after `after` (-1: from the
                                                                      * start); NMZ_ERR_NOT_FOUND: none */
typedef int (*nmz_coll_source_fn)(void *user, const char *source, int64_t items);
nmz_status nmz_coll_sources(nmz_coll *c, nmz_coll_source_fn fn, void *user); /* each file with live items, by name;
                                                                             * non-zero stops */
nmz_status nmz_coll_verify(nmz_coll *c); /* every record's CRC (the whole file read): NMZ_ERR_FORMAT naming the place */
/* the index built beside the collection's readers and writers (see Building above) */
typedef struct nmz_coll_build nmz_coll_build;
int nmz_coll_index_wanted(nmz_coll *c);
nmz_status nmz_coll_index_begin(nmz_coll *c, nmz_coll_build **out);
nmz_status nmz_coll_index_run(nmz_coll_build *b);
nmz_status nmz_coll_index_refresh(nmz_coll *c, nmz_coll_build *b, int64_t *pending);
nmz_status nmz_coll_index_finish(nmz_coll *c, nmz_coll_build *b); /* b freed */
void nmz_coll_index_cancel(nmz_coll_build *b);
void nmz_coll_index_abandon(nmz_coll *c, nmz_coll_build *b); /* b freed */
#define NMZ_HAVE_COLLECTIONS 1

#ifdef __cplusplus
}
#endif

#endif /* NEUROMZ_H */
