/* internal.h — private declarations shared by libneuromz sources. */
#ifndef NMZ_INTERNAL_H
#define NMZ_INTERNAL_H

#include "neuromz.h"
#include "neuromz_backend.h"
#include "neuromz_layer.h"

#include <inttypes.h> /* PRId64: sizes are int64_t (2.3.0) */
#include <stdarg.h>

#define NMZ_LEAKY_DEFAULT 0.01f
/* token ids travel as floats (an embedding's input, a text's targets): every whole number below 2^24 is exact in a
 * float, so a vocabulary has at most 2^24 entries. A format bound, not a cap: memory is the other one */
#define NMZ_MAX_VOCAB (1 << 24)

/* thread-local storage: the last error message and a thread's own backend
 * selection */
#if defined(_MSC_VER)
#define NMZ_THREAD_LOCAL __declspec(thread)
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
#define NMZ_THREAD_LOCAL _Thread_local
#else
#define NMZ_THREAD_LOCAL
#endif

/* Record a formatted message as the last error and return `s`. */
nmz_status nmz__fail(nmz_status s, const char *fmt, ...)
#if defined(__GNUC__)
    __attribute__((format(printf, 2, 3)))
#endif
    ;

char *nmz__strdup(const char *s);
/* a formatted text, malloc'd and whole whatever its length (NULL: no memory) */
char *nmz__aprintf(const char *fmt, ...)
#if defined(__GNUC__)
    __attribute__((format(printf, 1, 2)))
#endif
    ;
char *nmz__vaprintf(const char *fmt, va_list ap);
/* A text that grows as it is written (error.c): start it zeroed ({0}); nmz__sb_add appends a formatted piece
 * (-1 and b->oom set when there is no memory for it: the text so far stays whole), nmz__sb_str is "" before the
 * first piece, nmz__sb_free gives it back (and zeroes it) */
typedef struct nmz__sb {
    char *s;
    size_t len, cap;
    int oom;
} nmz__sb;
int nmz__sb_add(nmz__sb *b, const char *fmt, ...)
#if defined(__GNUC__)
    __attribute__((format(printf, 2, 3)))
#endif
    ;
int nmz__sb_addn(nmz__sb *b, const char *s, size_t n); /* n bytes of s as they are */
const char *nmz__sb_str(const nmz__sb *b);
void nmz__sb_free(nmz__sb *b);
/* the status of the last recorded failure on this thread */
nmz_status nmz__last_status(void);

/* ----- backends and device copies of tensors (backend.c) */
extern const nmz_backend nmz__cpu_backend;         /* the reference loops                */
extern const nmz_backend nmz__cpu_generic_backend; /* the same ops, no fused kernels     */
extern const nmz_backend nmz__cpu_fast_backend;    /* the fast kernels    */
/* the reference CPU kernels for this thread, whatever is selected (tracing, gradcheck); nests */
void nmz__reference_begin(void);
void nmz__reference_end(void);
/* the fast kernels (cpu_fast.c): the register tile, its AVX2 micro-kernel, the strided GEMM */
#define NMZ_FAST_MR 6
#define NMZ_FAST_NR 16
void nmz__micro_avx2(int64_t kc, const float *a, const float *b, float *c, size_t ldc, int store);
void nmz__micro_avx2_direct(int64_t kc, const float *const *ar, size_t sk, const float *b, size_t ldb, float *c, size_t ldc,
                            int store);
void nmz__row_nt_avx2(int64_t K, const float *a, const float *b, size_t ldb, int64_t n, float *c, int store);
void nmz__row_t_avx2(int64_t K, const float *a, const float *b, size_t ldb, int64_t n, float *c, int store);
nmz_status nmz__fast_gemm(unsigned flags, int64_t M, int64_t N, int64_t K, const float *A, int64_t lda, const float *B,
                          int64_t ldb, float *C, int64_t ldc);
/* The attention core on the CPU (the Transformer's attention and the decoder's; nmz_attn_dims, neuromz_backend.h):
 * a task is a row's key | value head with its G query heads, so each key and value is read once for them (and,
 * backward, its gradient is summed by one thread, its heads in order), and the tasks share the threads once there
 * is enough work. Every query's sums run in the same order whatever T and the threads, so a cached pass equals the
 * whole pass bit for bit. */
/* the core's threads: no more than its tasks, and only as many as its work keeps busy (2^18 multiply-adds of scores
 * each), as the fast products size their teams: a short core on a whole team would wake threads that the products
 * around it (a generation step's few rows) leave asleep, which costs more than the core, and far more when other
 * programs keep the cores busy (a generation step's core over a 1024-position cache: 2 threads, not 4) */
static inline int nmz__attn_team(const nmz_attn_dims *g) {
    const int64_t tasks = g->B * (g->H / g->G);
    const double work = (double)g->B * (double)g->H * (double)g->T * (double)g->Tk * (double)g->d;
    int team = nmz_threads();
    if (work < 262144.0 * team) team = (int)(work / 262144.0); /* (below the threads: an int) */
    if (team > tasks) team = (int)tasks;
    return team < 1 ? 1 : team;
}
/* the reference core (attention.c: the loops, dot products and softmax in double; S: the raw scores too, or NULL)
 * and the fast one (float, vectorised) */
void nmz__ref_attend(const nmz_attn_dims *g, const float *q, const float *kv, float *P, float *S, float *ctx);
void nmz__fast_attend(const nmz_attn_dims *g, const float *q, const float *kv, float *P, float *ctx);
/* the core's backward: the reference (attention.c) and the fast one; dP NULL: the scores' gradient is not kept (a
 * row of it at a time) */
nmz_status nmz__ref_attend_back(const nmz_attn_dims *g, const float *q, const float *kv, const float *P,
                                const float *dctx, float *dP, float *dq, float *dkv);
nmz_status nmz__fast_attend_back(const nmz_attn_dims *g, const float *q, const float *kv, const float *P,
                                 const float *dctx, float *dP, float *dq, float *dkv);
nmz_status nmz__fast_dense(int64_t rows, int64_t n_in, int64_t units, const float *x, const float *W, const float *b, float *z,
                           nmz_act act, float alpha, float *out);
/* a dense layer and the activation layer after it in one pass on the fast kernels (dense.c); 1 = done */
int nmz__dense_act_fused(nmz_layer *dense, const nmz_layer *act, const nmz_tensor *x, nmz_tensor *z, nmz_tensor *a,
                         nmz_status *s);
/* the vectorised kernels (cpu_fast_ops.h), one table per compilation (portable, AVX2) */
typedef struct nmz_fast_ops {
    void (*act_forward)(nmz_act act, float alpha, size_t n, const float *z, float *a);
    void (*act_backward)(nmz_act act, float alpha, size_t n, const float *z, const float *dy, float *dz);
    void (*lstm_forward)(int64_t B, int64_t H, nmz_rows a, nmz_rows c_prev, nmz_rows c, nmz_rows h);
    void (*lstm_backward)(int64_t B, int64_t H, nmz_rows gates, nmz_rows c, nmz_rows c_prev, nmz_rows dy,
                          nmz_rows dh_next, nmz_rows dc_next, nmz_rows da);
    void (*layernorm_forward)(size_t rows, int64_t D, float eps, const float *x, const float *g, const float *b,
                              float *y, float *xhat, float *mean, float *rstd);
    void (*layernorm_backward)(size_t rows, int64_t D, const float *dy, const float *xhat, const float *rstd,
                               const float *gain, float *dx, float *ag, float *ab);
    void (*attend)(const nmz_attn_dims *g, const float *q, const float *kv, float *P, float *ctx, int64_t b,
                   int64_t kh);
    void (*attend_back)(const nmz_attn_dims *g, const float *q, const float *kv, const float *P, const float *dctx,
                        float *dP, float *dq, float *dkv, int64_t b, int64_t kh, float *row); /* row: Tk, when dP is NULL */
    void (*adam)(size_t n, float lr, float b1, float b2, float eps, float bc1, float bc2, float decay, float *w,
                 const float *g, float *m, float *v);
    void (*norm_apply)(size_t n, size_t per, size_t div, int64_t groups, const float *offset, const float *scale,
                       float *x, int grad);
    void (*softmax)(size_t rows, int64_t cols, const float *z, float *p);
    /* the GRU's gates, SGD, the losses (0 MSE, 1 cross-entropy) */
    void (*gru_forward1)(int64_t B, int64_t H, nmz_rows a, nmz_rows h_prev, nmz_rows rh);
    void (*gru_forward2)(int64_t B, int64_t H, nmz_rows a, nmz_rows h_prev, nmz_rows h);
    void (*gru_backward1)(int64_t B, int64_t H, nmz_rows gates, nmz_rows h_prev, nmz_rows dy, nmz_rows dh_next,
                          nmz_rows da, nmz_rows direct, nmz_rows rh);
    void (*gru_backward2)(int64_t B, int64_t H, nmz_rows gates, nmz_rows h_prev, nmz_rows drh, nmz_rows direct,
                          nmz_rows da, nmz_rows dh_next);
    void (*sgd_velocity)(size_t n, float lr, float mu, int fresh, const float *g, const float *v_prev, float *v_out);
    double (*loss_value)(int kind, size_t rows, int64_t cols, const float *y, const float *t, const float *z);
    void (*loss_grad)(int kind, size_t rows, int64_t cols, const float *y, const float *t, float *g);
} nmz_fast_ops;
extern const nmz_fast_ops nmz__fast_ops_table_c, nmz__fast_ops_table_avx2;
const nmz_fast_ops *nmz__fast_ops(void);
void *nmz__fast_scratch_take(size_t n, float **p); /* a pooled buffer of n floats */
/* nmz__fast_gemm with the caller's packing buffer (nmz__fast_gemm_scratch floats; any when that is 0): an op that
 * runs products inside takes all its work space from the pool at once */
nmz_status nmz__fast_gemm_in(unsigned flags, int64_t M, int64_t N, int64_t K, const float *A, int64_t lda,
                             const float *B, int64_t ldb, float *C, int64_t ldc, float *work);
void nmz__fast_scratch_give(void *h);
/* the floats the fast GEMM's packing takes for a product (0: none); the pool's buffers back to the system */
size_t nmz__fast_gemm_scratch(unsigned flags, int64_t M, int64_t N, int64_t K);
void nmz__fast_pool_release(void);
/* the floats nmz_matmul takes for its copies of Bᵀ and Aᵀ while it runs, into blocks[0..2); returns how many */
int nmz__matmul_scratch(unsigned flags, int64_t M, int64_t N, int64_t K, size_t *blocks);
/* the CUDA backend, from its module (src/backends/cuda_loader.c): loaded on the first use of
 * "cuda" with the registry's lock held, or NULL and why */
const nmz_backend *nmz__cuda_module_load(char **why); /* NULL and *why (malloc'd; NULL: no memory) */
const nmz_backend *nmz__cuda_module_open(const char *file, char *why, size_t n); /* that file (tests) */
const char *nmz__cuda_module_dir(void);                                         /* "" until one is loaded */
enum { NMZ__BOTH = 0, NMZ__HOST = 1, NMZ__DEVICE = 2 }; /* which copy is newer */
struct nmz_tensor_dev {
    const nmz_backend *be; /* the device backend that owns ptr */
    float *ptr;            /* device memory (NULL until first needed)    */
    size_t cap;            /* floats at ptr                               */
    int where;             /* NMZ__HOST / NMZ__DEVICE: that copy is newer */
    int borrowed;          /* ptr is a backend workspace: never released, contents dead
                            * once the layer's backward returns */
};
/* the slow path of the accessors below: binds t to a device backend,
 * allocates and moves data as needed; NULL on failure (message set) */
float *nmz__acquire(const nmz_backend *be, nmz_tensor *t, unsigned mode);
/* back to host only: newest data to the host, device copy freed */
void nmz__tensor_to_host(nmz_tensor *t);
/* write one element in every copy (gradcheck perturbations) */
nmz_status nmz__tensor_set(nmz_tensor *t, int64_t i, float v);
/* Pointers into t's data in be's memory. Host tensors on host backends
 * take the first branch: one test, nothing else (the CPU's hot path). */
static inline const float *nmz__r(const nmz_backend *be, const nmz_tensor *t) {
    if (!t) return NULL;
    if (!t->dev && be->host_memory) return t->data;
    return nmz__acquire(be, (nmz_tensor *)t, NMZ_READ);
}
static inline float *nmz__w(const nmz_backend *be, nmz_tensor *t) {
    if (!t) return NULL;
    if (!t->dev && be->host_memory) return t->data;
    return nmz__acquire(be, t, NMZ_WRITE);
}
static inline float *nmz__u(const nmz_backend *be, nmz_tensor *t) {
    if (!t) return NULL;
    if (!t->dev && be->host_memory) return t->data;
    return nmz__acquire(be, t, NMZ_UPDATE);
}
/* the layers' `buffers` entries: copy ts[0..n) to out (at most max) */
static inline int nmz__list(nmz_tensor **out, int max, int n, nmz_tensor *const *ts) {
    int i;
    for (i = 0; i < n && i < max; i++) out[i] = ts[i];
    return n;
}
/* give a tensor's device memory back; keep = bring its newest data to the
 * host first (else the contents are dropped: caches) */
void nmz__tensor_drop_device(nmz_tensor *t, int keep);
/* t shaped [rank, shape] for a buffer a layer needs only inside its backward: on a device
 * backend with a workspace, untraced, its device memory is the shared slot's; else t is the layer's own
 * tensor as before. The contents are written before they are read and are dead after the backward. */
nmz_status nmz__transient(const nmz_ctx *ctx, nmz_tensor *t, int rank, const int64_t *shape, int slot);
enum { /* the workspace slots of the layers' backward-only buffers */
    NMZ__WS_BLOCK_DA,
    NMZ__WS_BLOCK_DH,
    NMZ__WS_BLOCK_DX,
    NMZ__WS_BLOCK_DO,
    NMZ__WS_FFN_DZ,
    NMZ__WS_ATTN_DCV,
    NMZ__WS_ATTN_DQKV,
    NMZ__WS_ATTN_DKV
};
/* t = 0 in be's memory */
nmz_status nmz__zero_on(const nmz_backend *be, nmz_tensor *t);
/* host access from engine code (read / overwrite / update) */
#define nmz__hr(t) nmz__r(&nmz__cpu_backend, (t))
#define nmz__hw(t) nmz__w(&nmz__cpu_backend, (t))
#define nmz__hu(t) nmz__u(&nmz__cpu_backend, (t))
/* Positions (int64_t: the max-pool's winners, a position counter) kept in a tensor's storage, two floats each, so
 * that they move between the host and a device as any tensor; read and written as int64_t only (NMZ__POS), never as
 * floats. nmz__pos_reshape: room for the positions of `shape` (its last dimension doubled). nmz__pos_view: the
 * positions as floats, shaped `shape`, into view (a trace's item, which is floats: exact below 2^24). */
nmz_status nmz__pos_reshape(nmz_tensor *t, int rank, const int64_t *shape);
nmz_status nmz__pos_view(nmz_tensor *pos, nmz_tensor *view, int rank, const int64_t *shape);
#define NMZ__POS(p) ((int64_t *)(void *)(p))
#define NMZ__CPOS(p) ((const int64_t *)(const void *)(p))

/* CPU reference kernels that live next to their layers (the CPU backend's
 * table points at them, backend_cpu.c); signatures as in neuromz_backend.h */
nmz_status nmz__cpu_dense_forward(const nmz_backend *be, size_t rows, int64_t n_in, int64_t units, const float *x,
                                  const float *W, const float *b, float *y);
nmz_status nmz__cpu_dense_backward(const nmz_backend *be, size_t rows, int64_t n_in, int64_t units, const float *x,
                                   const float *W, const float *dy, float *dW, float *db, float *dx);
nmz_status nmz__cpu_conv_forward(const nmz_backend *be, const nmz_conv_shape *s, int naive, const float *x,
                                 const float *W, const float *b, float *y, float *col);
nmz_status nmz__cpu_conv_backward(const nmz_backend *be, const nmz_conv_shape *s, int naive, const float *x,
                                  const float *W, const float *dy, float *dW, float *db, float *dx, double *acc,
                                  float *col, float *dcol);
nmz_status nmz__cpu_rnn_forward(const nmz_backend *be, int64_t B, int64_t T, int64_t D, int64_t H, const float *x, const float *h0,
                                const float *Wxh, const float *Whh, const float *b, float *y, float *z);
nmz_status nmz__cpu_rnn_backward(const nmz_backend *be, int64_t B, int64_t T, int64_t D, int64_t H, const float *x, const float *y,
                                 const float *h0, const float *Wxh, const float *Whh, const float *dy, float *dWxh,
                                 float *dWhh, float *db, float *dx, float *dh_next, const nmz_seq_record *rec);
nmz_status nmz__cpu_lstm_forward(const nmz_backend *be, int64_t B, int64_t T, int64_t D, int64_t H, const float *x, const float *h0,
                                 const float *c0, const float *Wx, const float *Wh, const float *b, float *y,
                                 float *gates, float *c);
nmz_status nmz__cpu_lstm_backward(const nmz_backend *be, int64_t B, int64_t T, int64_t D, int64_t H, const float *x, const float *y,
                                  const float *h0, const float *c0, const float *gates, const float *c,
                                  const float *Wx, const float *Wh, const float *dy, float *dWx, float *dWh,
                                  float *db, float *dx, float *dh_next, float *dc_next, const nmz_seq_record *rec);
nmz_status nmz__cpu_gru_forward(const nmz_backend *be, int64_t B, int64_t T, int64_t D, int64_t H, const float *x, const float *h0,
                                const float *Wx, const float *Wh, const float *b, float *y, float *gates);
nmz_status nmz__cpu_gru_backward(const nmz_backend *be, int64_t B, int64_t T, int64_t D, int64_t H, const float *x, const float *y,
                                 const float *h0, const float *gates, const float *Wx, const float *Wh,
                                 const float *dy, float *dWx, float *dWh, float *db, float *dx, float *dh_next,
                                 const nmz_seq_record *rec);
nmz_status nmz__cpu_attention_forward(const nmz_backend *be, const nmz_attn_dims *g, const float *q, const float *kv,
                                      float *P, float *S, float *ctx);
nmz_status nmz__cpu_attention_backward(const nmz_backend *be, const nmz_attn_dims *g, const float *q, const float *kv,
                                       const float *P, const float *dctx, float *dP, float *dq, float *dkv);
nmz_status nmz__cpu_layernorm_forward(const nmz_backend *be, size_t rows, int64_t D, float eps, const float *x,
                                      const float *g, const float *b, float *y, float *xhat, float *mean,
                                      float *rstd);
nmz_status nmz__cpu_layernorm_backward(const nmz_backend *be, size_t rows, int64_t D, const float *dy, const float *xhat,
                                       const float *rstd, const float *g, float *dx, float *dg, float *db,
                                       float *dxhat);
nmz_status nmz__cpu_embed_forward(const nmz_backend *be, size_t n, int64_t V, int64_t D, const float *ids, const float *W,
                                  float *y);
nmz_status nmz__cpu_embed_backward(const nmz_backend *be, size_t n, int64_t V, int64_t D, const float *ids, const float *dy,
                                   float *dW);
nmz_status nmz__cpu_maxpool_forward(const nmz_backend *be, int64_t planes, int64_t H, int64_t W, int64_t size, int64_t stride, int64_t OH,
                                    int64_t OW, const float *x, float *y, int64_t *argmax);
nmz_status nmz__cpu_maxpool_backward(const nmz_backend *be, int64_t planes, int64_t H, int64_t W, int64_t size, int64_t stride, int64_t OH,
                                     int64_t OW, const float *dy, const int64_t *argmax, float *dx);
nmz_status nmz__cpu_posenc_forward(const nmz_backend *be, int64_t B, int64_t T, int64_t D, const int64_t *off, const float *x,
                                   const float *P, float *y);
nmz_status nmz__cpu_posenc_backward(const nmz_backend *be, int64_t B, int64_t T, int64_t D, const int64_t *off, const float *dy,
                                    float *dP);
nmz_status nmz__cpu_act_forward(const nmz_backend *be, nmz_act act, float alpha, size_t n, const float *z, float *a);
nmz_status nmz__cpu_act_backward(const nmz_backend *be, nmz_act act, float alpha, size_t n, const float *z,
                                 const float *dy, float *dz, float *fprime);
nmz_status nmz__cpu_softmax_forward(const nmz_backend *be, size_t rows, int64_t cols, const float *z, float *p);
nmz_status nmz__cpu_softmax_backward(const nmz_backend *be, size_t rows, int64_t cols, const float *p, const float *dy,
                                     float *dz);
nmz_status nmz__cpu_loss_value(const nmz_backend *be, nmz_loss kind, size_t rows, int64_t cols, const float *y,
                               const float *t, const float *z, double *out);
nmz_status nmz__cpu_loss_grad(const nmz_backend *be, nmz_loss kind, size_t rows, int64_t cols, const float *y,
                              const float *t, float *g);
/* layers pick the fused kernel when the backend has one */
#define NMZ_FUSED(be, op) ((be)->op != NULL)
/* status for an op that got NULL for data it needs (an acquire failed and
 * set the message), or a generic one */
nmz_status nmz__op_failed(void);
/* the portability layer (platform.c): file names are UTF-8 on
 * every system; the process-wide lock of the backend registry; with CUDA,
 * CUDA libraries loaded at run time ("cublas", 13 → cublas64_13.dll or
 * libcublas.so.13) */
FILE *nmz__fopen(const char *path, const char *mode);
/* the absolute form of path for messages, whole (malloc'd; NULL: no memory, then show path itself) */
char *nmz__abspath_dup(const char *path);
nmz_status nmz__open_fail(const char *path, int err);            /* "no file /abs/path" */
/* the import registry's architectures (import.c) */
nmz_status nmz__import_gpt2(nmz_net **out, const char *dir, const char *weights, nmz_line_fn print, void *user);
nmz_status nmz__bpe_from_lists(nmz_bpe **out, char *const *tokens, int n, char *const *merges, int n_merges, const char *what);
/* decoder_parts.c */
extern const nmz_layer_ops nmz__rmsnorm_ops;
extern const nmz_layer_ops nmz__rope_attention_ops;
extern const nmz_layer_ops nmz__glu_ffn_ops;
int64_t nmz__rope_max_len(const nmz_layer *l);
int nmz__rope_heads(const nmz_layer *l);
int nmz__attention_heads(const nmz_layer *l); /* an attention layer's (or block's) heads, 0 for another layer */
/* memory.c: sizes that saturate at SIZE_MAX; measuring (tensors shaped, nothing allocated, the bytes added
 * up); the room where the computation runs and the check against it (NMZ_ERR_NOMEM saying both) */
size_t nmz__add_sat(size_t a, size_t b);
/* the library's host allocations (tensors, workspaces) counted: take before allocating (-1: past
 * nmz_memory_limit, nothing taken), give after freeing */
int nmz__mem_take(size_t bytes);
void nmz__mem_give(size_t bytes);
size_t nmz__mul_sat(size_t a, size_t b);
void nmz__measure_begin(void);
size_t nmz__measure_end(void);
int nmz__measuring(void);
void nmz__measure_add(size_t bytes);
size_t nmz__memory_room(int *device);
/* need bytes against the computation's memory: the device's on a device, else the host's (a pass, training) */
nmz_status nmz__memory_check(size_t need, const char *what);
/* need bytes against the host's memory, whichever backend computes: what the library allocates on the host (a
 * model's values, a dataset, a file read whole, and training's gradients and optimizer state when they are stored) */
nmz_status nmz__host_memory_check(size_t need, const char *what);
/* training's memory beyond what the net holds (bytes, nmz_net_train_memory), on the device (1) or the host, for data
 * sets of at most max_rows samples like ds (carry: carrying the state, as nmz_train_opts; ds: its targets, class ids
 * on the device as nmz__class_ids says, one per step; NULL: a row of the output's); checked before the first step,
 * with the best epoch's weights when they are copied (a validation set and more than one epoch: on the host, and on a
 * device there too) */
int nmz__class_ids(const nmz_net *net, const nmz_dataset *ds); /* train.c: a data set's targets as class ids there */
/* passes: the run measures its epochs by passes after the training (the evaluation's over the training data, the
 * validation's), in chunks; 0: a run of one epoch measured as it trains with no validation set makes none
 * (nmz__train_measures: whether a run of these parts measures its one epoch as it trains, train.c) */
int nmz__train_measures(nmz_net *net, const nmz_train_opts *o, const nmz_dataset *const *parts, int n_parts);
/* (tensors, may be NULL: the part of it the passes' tensors take; the rest is the backends' work space) */
size_t nmz__train_memory(nmz_net *net, int64_t batch, int64_t seq_len, int carry, const nmz_dataset *ds,
                         int64_t max_rows, int passes, int device, size_t *tensors);
/* what the library allocates for the run (nmz__train_parts' need less what the device takes beyond its count) */
size_t nmz__train_need(nmz_net *net, const nmz_train_opts *o, const nmz_dataset *ds, int64_t max_rows, int keep_best,
                       int passes, int device);
/* a run's shape, for the lists a device keeps for it (nmz__train_parts) */
#define NMZ__EVAL_GRAPH 8 /* a pass's chunks recorded as one graph (train.c) */
typedef struct nmz__run_shape {
    int64_t batches;    /* its mini-batches (a measured epoch keeps a count of each on the device) */
    int64_t train_rows; /* the most rows of a part, which the evaluation's pass goes over */
    int64_t val_rows;   /* the validation's rows */
    int measured;   /* its one epoch measured as it trains */
    int evaluates;  /* a pass over the training data after each epoch */
    int validates;  /* a validation pass after each epoch */
} nmz__run_shape;
/* the run's need by part (nmz_train_memory), on the device (device 1) or the host: rs NULL: no device lists */
void nmz__train_parts(nmz_net *net, const nmz_train_opts *o, const nmz_dataset *ds, int64_t max_rows, int keep_best,
                      int passes, int device, const nmz__run_shape *rs, nmz_train_memory *m);
/* m's need against the room (and, on a device, its host part against the host's): m->available filled; NOMEM with
 * the parts in the message */
nmz_status nmz__train_parts_check(nmz_train_memory *m);
/* the layers' memory plans (memory.c): a buffer a backward borrows from a device's shared slot (as
 * nmz__transient), a fused op's work space (NMZ_SCRATCH_*), the backend the layer planned computes on */
void nmz__plan_transient(nmz_memory_plan *p, const nmz_tensor *t, int rank, const int64_t *shape, int slot);
int nmz__plan_scratch(nmz_memory_plan *p, int op, const int64_t *arg); /* 0: the backend declines the op */
/* the attention ops' own work space: B rows, H query heads in groups of G per key | value head, T queries against T
 * keys (an untraced pass), heads of d; the backward's too when training */
void nmz__plan_attention(nmz_memory_plan *p, int64_t B, int64_t H, int64_t G, int64_t T, int64_t d, int training);
void nmz__plan_device_buffer(nmz_memory_plan *p, size_t floats); /* a device backend's own buffer, shared by all */
const nmz_backend *nmz__plan_backend(const nmz_memory_plan *p);
int nmz__plan_carry(const nmz_memory_plan *p); /* the passes carry the recurrent layers' state */
int64_t nmz__plan_rows(const nmz_layer *l, int64_t rows, int64_t T); /* its input's rows: all but the last dimension */
/* t shaped [rows, shape] (a sequence's any-length dimension as T): like a layer's input or output */
void nmz__plan_batch(nmz_memory_plan *p, const nmz_tensor *t, int64_t rows, int rank, const int64_t *shape, int64_t T);
size_t nmz__plan_floats(int64_t rows, int rank, const int64_t *shape, int64_t T); /* the floats of such a tensor (saturating) */
void nmz__plan_floats_of(nmz_memory_plan *p, const nmz_tensor *t, size_t floats); /* t at floats, where it computes */
/* where the layer computes from here on (its tensors' memory). nmz__plan_on_host: a layer computing on the host in
 * a device's pass (a decoder's part when traced): its input, output, their gradients and its parameters copied to the
 * host (its weights not on the device for it), the CPU's backend planned until the one returned is put back
 * (nmz__plan_compute_on). nmz__plan_hosted: whether a layer planned since the last call computed on the host */
void nmz__plan_compute_on(nmz_memory_plan *p, const nmz_backend *be);
const nmz_backend *nmz__plan_on_host(nmz_memory_plan *p, const nmz_layer *l, int training);
int nmz__plan_hosted(nmz_memory_plan *p);
/* t at n floats on the host: a device tensor's host copy (its numbers read there), or a tensor of the host's */
void nmz__plan_host(nmz_memory_plan *p, const nmz_tensor *t, size_t floats);
/* A traced pass (nmz__plan_traced: the layers' traced paths planned, their events reported): a layer's trace events
 * as it emits them, one (steps 0) or one per time step (steps), each item a tensor (NULL: none) of n floats. The
 * items: the layer's input, output and their gradients as the net or a composite layer passes them (nmz__plan_io:
 * NMZ__IO_X …; the input's gradient NULL when the layer gets none), a parameter, any tensor at n floats. A composite
 * layer sets its parts' (nmz__plan_set_io), its own kept and put back around them. */
typedef struct nmz__plan_item {
    const char *name;
    const nmz_tensor *t;
    size_t n;
} nmz__plan_item;
int nmz__plan_traced(const nmz_memory_plan *p);
void nmz__plan_event(nmz_memory_plan *p, nmz_trace_phase phase, const char *type, const char *detail, int64_t steps, int n,
                     const nmz__plan_item *items);
enum { NMZ__IO_X, NMZ__IO_Y, NMZ__IO_DY, NMZ__IO_DX };
nmz__plan_item nmz__plan_io(const nmz_memory_plan *p, const char *name, int which);
nmz__plan_item nmz__plan_it(const char *name, const nmz_tensor *t, size_t n);
nmz__plan_item nmz__plan_param(const char *name, const nmz_tensor *t); /* at its size */
int nmz__plan_has_dx(const nmz_memory_plan *p);
void nmz__plan_set_io(nmz_memory_plan *p, const nmz_tensor *x, size_t xn, const nmz_tensor *y, size_t yn,
                      const nmz_tensor *dy, const nmz_tensor *dx);
void nmz__plan_get_io(const nmz_memory_plan *p, const nmz_tensor **io, size_t *n);
void nmz__plan_put_io(nmz_memory_plan *p, const nmz_tensor *const *io, const size_t *n);
nmz_status nmz__device_entry_check(nmz_net *net, const nmz_tensor *x); /* a net's first pass on a device */
nmz_status nmz__dataset_memory_check(size_t samples, size_t inputs, size_t outputs); /* before its arrays */
nmz_status nmz__file_memory_check(const char *path);                                 /* a file read whole */
const nmz_layer *nmz__residual_stateful(const nmz_layer *l); /* the part of a res(...) that carries state, or NULL */
int nmz__remove(const char *path);
int nmz__rename(const char *from, const char *to);
void nmz__lock(void);
void nmz__unlock(void);
/* (round 6d) a lock of an object's own (NULL: no memory), the file calls a collection needs: its writes on the disk,
 * its file cut back to a length (an interrupted write); 0 = done */
typedef struct nmz__mutex nmz__mutex;
nmz__mutex *nmz__mutex_new(void);
void nmz__mutex_free(nmz__mutex *m);
void nmz__mutex_lock(nmz__mutex *m);
void nmz__mutex_unlock(nmz__mutex *m);
int nmz__fsync(FILE *f);
int nmz__ftruncate(FILE *f, int64_t len);
/* the calling thread's last-error text (NULL: none yet), and a new one in its place (malloc'd; the old one is freed,
 * and so is this one when the thread ends). -1: it could not be kept (then the caller frees it) */
char *nmz__thread_text(void);
int nmz__thread_text_set(char *text);
/* seek and tell past 2 GiB (safetensors.c) */
int nmz__fseek64(FILE *f, int64_t off, int whence);
int64_t nmz__ftell64(FILE *f);
/* half-precision values of safetensors files, widened exactly */
float nmz__f16_to_f32(uint16_t h);
float nmz__bf16_to_f32(uint16_t h);
const char *nmz__cuda_lib_file(const char *stem, int major, char *out, size_t n);
void *nmz__cuda_lib_open(const char *file); /* the CUDA module's folder first, then the system's search */
void *nmz__cuda_lib_open_in(const char *dir, const char *file); /* in dir (cuDNN), or by the system's search */
void *nmz__cuda_lib_symbol(void *lib, const char *name);
char *nmz__env_dup(const char *name); /* a variable's value in UTF-8, whole, malloc'd ("" unset; NULL: no memory) */
/* the code point that s[0..n) starts with, and its length in bytes; 0 when s does not start with a whole UTF-8
 * character (text.c) */
size_t nmz__utf8_one(const unsigned char *s, size_t n, uint32_t *cp);
/* A text model's units, as its views show them (inspect.c): the characters of its vocabulary, or its byte-level BPE
 * tokens. nmz__units_count: 0 when the net is not a text model. nmz__char_label: a character itself, or a visible
 * stand-in (a space, a line break, a tab, a control character; in ASCII also any non-ASCII one). nmz__unit_label:
 * a character's label, or a token's text with its spaces and line breaks made visible (ASCII: '_' and "\n"), its
 * other control bytes and the bytes that are no whole character as \xNN. A separator: white space or punctuation
 * (a token: nothing else); a token that starts a word: its text begins with white space, a word follows. */
typedef struct nmz__units {
    const nmz_vocab *v;
    const nmz_bpe *bpe;
} nmz__units;
nmz__units nmz__net_units(const nmz_net *net);
int nmz__units_count(const nmz__units *u);
const char *nmz__units_noun(const nmz__units *u, int plural);
const char *nmz__char_label(uint32_t cp, int ascii, char *buf, size_t n);
const char *nmz__unit_label(const nmz__units *u, int id, int ascii, char *buf, size_t n);
/* the bytes nmz__unit_label needs for the whole label, its NUL included */
size_t nmz__unit_label_size(const nmz__units *u, int id, int ascii);
int nmz__unit_is_sep(const nmz__units *u, int id);
int nmz__unit_starts_word(const nmz__units *u, int id);
nmz_status nmz__attn_stats_add_units(nmz_attn_stats *s, const nmz_trace_event *ev, const int *ids, const nmz__units *u);
/* a forward event of an attention layer: "attention", or "rope_attention" (rotary positions, shared key | value
 * heads: its "kv_heads" says how many) */
int nmz__is_attention_event(const nmz_trace_event *ev);
/* trace.c: a recorder with a filter, for a pass recorded for its view alone (explain/keep.c). The filter says which
 * items of an event to keep (keep[i] = 1) and, for a weight's update, the rows to keep of each item (rows->idx, with
 * rows->gathered: the items hold those rows alone, in that order); it returns 1 to keep the event, 0 to leave it out,
 * -1 when out of memory. The recorder keeps a copy of the filter's state (size bytes) as long as it lives. */
typedef struct nmz__trace_rows {
    size_t n;                      /* the weight's values */
    int rank;
    int64_t shape[NMZ_MAX_RANK];   /* its shape (a row's index is written in it) */
    double sum_abs, max_abs;       /* sum of |delta| and the largest |delta|, over all of them */
    size_t top;                    /* the first of the largest |delta| */
    size_t k, *idx;                /* the rows shown, in their order */
    int gathered;                  /* the event's items hold those rows alone */
} nmz__trace_rows;
typedef int (*nmz__trace_keep_fn)(void *state, const nmz_trace_event *ev, unsigned char *keep, nmz__trace_rows *rows);
nmz_status nmz__trace_recorder_filter(nmz_trace_recorder *rec, nmz__trace_keep_fn fn, const void *state, size_t size);
const void *nmz__trace_recorder_filter_state(const nmz_trace_recorder *rec);
/* event i's rows when its items hold only some (NULL: its items are whole) */
const nmz__trace_rows *nmz__trace_recorder_rows(const nmz_trace_recorder *rec, size_t i);
void nmz__trace_rows_free(nmz__trace_rows *r);
/* explain/trace.c: the rows of a weight's update its table shows: every one (all, or no more than
 * NMZ__UPDATE_ROWS), else the NMZ__UPDATE_ROWS largest |delta| (equal ones by index) */
#define NMZ__UPDATE_ROWS 8
nmz_status nmz__update_rows_select(const nmz_tensor *w, const nmz_tensor *delta, int all, nmz__trace_rows *out);
/* A view's passes (memory.c), planned together before the first: one forward over rows samples of steps steps,
 * with its backward (the activations' and the weights' gradients) and an update's terms (optimizer >= 0, previewed,
 * or applied: the optimizer's step on the net's backend), its state carried (carry), its trace events emitted
 * (traced) and copied by a recorder (record: every item, or what the filter keep keeps of the layers' events, its
 * state as the recorder starts it; of each weight's update update_rows values of each item, SIZE_MAX all), and the
 * pass's own extras (host, device: bytes).
 * nmz__view_need: the bytes beyond what the net holds, on its device and on the host; nmz__view_check: refused with
 * NMZ_ERR_NOMEM, saying `what`, when either does not fit; else the view runs its passes until nmz__view_done
 * (net->view_checked), their own checks covered by its check. nmz__view_last_need: what the last view check on this
 * thread worked out (the memory test compares it with the passes' real peak). */
typedef struct nmz__pass {
    int64_t rows, steps;
    int backward, optimizer, apply, carry, traced, record;
    nmz__trace_keep_fn keep;
    const void *keep_state;
    size_t keep_size, update_rows;
    size_t host, device;
} nmz__pass;
void nmz__view_need(nmz_net *net, const nmz__pass *ps, int n, size_t *dev, size_t *host);
nmz_status nmz__view_check(nmz_net *net, const nmz__pass *ps, int n, const char *what);
void nmz__view_done(nmz_net *net);
void nmz__view_last_need(size_t *host, size_t *dev);
int nmz__is_file(const char *path);
int nmz__is_dir(const char *path);
char *nmz__exe_dir_dup(void); /* the running program's folder, malloc'd; NULL = not found (or no memory) */
int nmz__nvidia_driver_found(void);                      /* NVIDIA's driver library is there (not loaded) */
void *nmz__lib_load(const char *path, char **why); /* a shared library by path, or NULL and *why (malloc'd) */
void nmz__lib_free(void *lib);
/* the GPU driver in force on the calling thread (NMZ_GPU_NATIVE, NMZ_GPU_CUDNN) and where
 * cuDNN is loaded from (nmz_cudnn_path_set, else NMZ_CUDNN_PATH, else "") — for the device backends */
int nmz__gpu_driver(void);
size_t nmz__cudnn_path(char *buf, size_t n);
/* the "bpe" section of model files (bpe.c, read and written by io/nmz.c) */
nmz_status nmz__bpe_write(const nmz_bpe *b, nmz_writer *w, nmz_status (*put)(nmz_writer *, const void *, size_t));
nmz_status nmz__bpe_read(nmz_bpe **out, nmz_reader *r, nmz_status (*get)(nmz_reader *, void *, size_t));
/* round 6a (bpe.c): the "bpe_recipe" section (after "bpe"; len: the section's bytes), and the review of a tokenizer
 * `new --bpe` built: the ids that go with removing ids[0..n) (refusing what cannot go, in a sentence), its source's
 * SHA-256 checked against the file at path, and the tokenizer learned again from that file with the going tokens
 * banned, at the old one's size */
int nmz__bpe_has_recipe(const nmz_bpe *b);
nmz_status nmz__bpe_recipe_write(const nmz_bpe *b, nmz_writer *w, nmz_status (*put)(nmz_writer *, const void *, size_t));
nmz_status nmz__bpe_recipe_read(nmz_bpe *b, nmz_reader *r, nmz_status (*get)(nmz_reader *, void *, size_t), uint64_t len);
nmz_status nmz__bpe_going(const nmz_bpe *b, const int *ids, int n, int **going, int *n_going);
nmz_status nmz__bpe_source_check(const nmz_bpe *b, const char *path);
nmz_status nmz__bpe_refill(const nmz_bpe *old, const char *path, const int *going, int n_going, nmz_bpe **out);
void nmz__sha256_hex(const void *p, size_t n, char hex[65]); /* tests */
void nmz__bpe_drop_recipe(nmz_bpe *b); /* tests: a tokenizer as one written before round 6a */
/* `new ... --tokenizer PATH`: GPT-2's files in a directory, or a model's tokenizer */
nmz_status nmz__load_tokenizer(const char *path, nmz_bpe **out);
/* The product of the dimensions (1 for rank 0), checked: every dimension >= 0, and neither the product nor its
 * bytes as floats past what an int64_t and a size_t hold (NMZ_ERR_SHAPE saying so; the memory is the other bound). */
nmz_status nmz__shape_size(int rank, const int64_t *shape, int64_t *out);
/* a·b and a + b of counts >= 0, or -1 when they do not fit an int64_t */
static inline int64_t nmz__mul64(int64_t a, int64_t b) { return a < 0 || b < 0 ? -1 : b != 0 && a > INT64_MAX / b ? -1 : a * b; }
static inline int64_t nmz__add64(int64_t a, int64_t b) { return a < 0 || b < 0 ? -1 : a > INT64_MAX - b ? -1 : a + b; }
/* uniform in [0, bound) for a shuffle of any size: nmz_rng_below's numbers when bound fits 32 bits (rng.c) */
int64_t nmz__rng_index(nmz_rng *r, int64_t bound);
/* nmz_tensor_reshape for a tensor that grows a step at a time (growing != 0: a KV cache, and the tensors sized by
 * it, one position more per generated token), about to be used on `be`. When such a tensor outgrows its memory,
 * the host (and its copy on be, when be is a device) get half as much again as it needs, so n steps allocate
 * O(log n) times instead of n times (each reallocation copied, and each device one waited for the GPU). Its first
 * allocation is exact, as is every reshape with growing = 0. The contents are unspecified after a growth, as with
 * nmz_tensor_reshape. */
nmz_status nmz__tensor_reshape_growing(nmz_tensor *t, int rank, const int64_t *shape, int growing, const nmz_backend *be);
/* t [B, R, C] grown to [B, R + n, C] with every row's R·C values kept, in be's memory (a carried KV cache, which a
 * pass extends by its new positions; t of another shape counts as empty: it becomes [B, n, C]). The new positions
 * are unspecified. One row (B = 1) grows in place, and is copied only when it outgrows its storage, which then has
 * room to grow (half as much again): no copy per step. The rows of a batch move apart: one copy into spare, which
 * becomes t (spare then holds t's old storage). */
nmz_status nmz__tensor_extend(nmz_tensor *t, nmz_tensor *spare, int64_t B, int64_t n, int64_t C, const nmz_backend *be);
/* Training state on demand: a parameter's gradient (and the optimizer's state) is shaped when its layer is set up,
 * with no storage (data NULL, capacity 0: its size is known, so the memory checks count it), and gets its storage,
 * zero-filled, when training needs it (nmz__tensor_storage; nothing when it has it). nmz__tensor_unstore gives
 * the storage (the host's and a device's) back and keeps the shape. */
nmz_status nmz__tensor_shape_only(nmz_tensor *t, int rank, const int64_t *shape);
nmz_status nmz__tensor_storage(nmz_tensor *t);
void nmz__tensor_unstore(nmz_tensor *t);
static inline int nmz__tensor_stored(const nmz_tensor *t) { return t->capacity >= t->size; }
int nmz__shape_equal(int rank_a, const int64_t *a, int rank_b, const int64_t *b);

/* ----- byte I/O (io/nmz.c) */
struct nmz_writer {
    FILE *f;
    uint32_t crc;
    nmz_status err;
    int wide;      /* format 4: sizes (nmz_write_size) as u64; 0: format 3, as u32 */
    int need_wide; /* a size past a u32 was given while not wide: the file needs format 4 */
};
struct nmz_reader {
    FILE *f;
    uint32_t crc;
    nmz_status err;
    int wide; /* format 4: sizes as u64 */
};
/* tests only: this thread's .nmz files written in format 4 and its .nmzd files in version 3, whatever their sizes, so
 * that the wide layouts are read and written end to end with small models (io/nmz.c, io/nmzd.c) */
void nmz__test_wide_formats(int on);
int nmz__wide_formats_forced(void);
uint32_t nmz__crc32(uint32_t crc, const void *data, size_t n);
/* the CRC-32 of a message A moved past n more bytes: crc(A ‖ B) = nmz__crc32_shift(crc(A), |B|) ^ crc(B), so two
 * CRCs combine, and crc(B) = crc(A ‖ B) ^ nmz__crc32_shift(crc(A), |B|) (zlib's crc32_combine) */
uint32_t nmz__crc32_shift(uint32_t crc, uint64_t n);
/* batchnorm.c: running statistics kept outside the parameters (early stopping) */
int nmz__layer_stat_tensors(nmz_layer *l, nmz_tensor **out, int max);
/* every tensor a list op gives (fn(l, out, max) puts up to max of them in out and returns how many there are, like
 * the buffers op): in stack when they fit in its `room`, else in a malloc'd list (free it when it is not stack);
 * NULL when there is no memory for the list (net.c) */
typedef int (*nmz__tensor_list_fn)(nmz_layer *l, nmz_tensor **out, int max);
nmz_tensor **nmz__tensors_of(nmz__tensor_list_fn fn, nmz_layer *l, nmz_tensor **stack, int room, int *n);
/* a layer's description whole (its describe op cuts at the buffer it is given): malloc'd, NULL when there is no
 * memory (net.c) */
char *nmz__layer_describe_dup(const nmz_layer *l);

/* CSV reading, shared by dataset.c and the tables (csv.c, nmzd.c): the whole file (NUL bytes
 * refused), split into rows of trimmed fields that point into the buffer
 * (empty lines and '#' comments skipped), and strtod's numbers (finite,
 * |v| <= 3e38) */
typedef struct nmz__csv_row {
    char **f;
    int64_t n;
    int64_t line;
} nmz__csv_row;
nmz_status nmz__csv_read_all(const char *path, char **out);
nmz_status nmz__csv_split(char *buf, char delim, nmz__csv_row **out_rows, int64_t *out_n);
void nmz__csv_free_rows(nmz__csv_row *rows, int64_t n);
/* the generator's sampler with top-p and the repetition penalty (seen: VS flags, or NULL); -1: no memory (the error
 * says so) */
int nmz__sample_token(const float *z, int V, const nmz_gen_opts *o, const unsigned char *seen, nmz_rng *rng, double *probs);
int nmz__csv_number(const char *s, float *out);
int nmz__csv_value(const char *s, float *out); /* a number, or NaN for an empty or nan cell */
int nmz__csv_number_d(const char *s, double *out); /* the same field in double precision */

/* ----- built-in layer ops */
extern const nmz_layer_ops nmz__dense_ops;
extern const nmz_layer_ops nmz__activation_ops;
extern const nmz_layer_ops nmz__conv2d_ops;
extern const nmz_layer_ops nmz__maxpool2d_ops;
extern const nmz_layer_ops nmz__flatten_ops;
extern const nmz_layer_ops nmz__dropout_ops;
extern const nmz_layer_ops nmz__embedding_ops;
extern const nmz_layer_ops nmz__rnn_ops;
extern const nmz_layer_ops nmz__lstm_ops;
extern const nmz_layer_ops nmz__gru_ops;
extern const nmz_layer_ops nmz__posenc_ops;
int64_t nmz__posenc_length(const nmz_layer *l); /* posenc.c: its context length, 0 for another layer */
extern const nmz_layer_ops nmz__layernorm_ops;
extern const nmz_layer_ops nmz__attention_ops;
extern const nmz_layer_ops nmz__ffn_ops;
extern const nmz_layer_ops nmz__block_ops;
extern const nmz_layer_ops nmz__tied_output_ops;
/* layers for time series and convolutions (pool2d.c, batchnorm.c,
 * residual.c, time_layers.c) */
extern const nmz_layer_ops nmz__pool2d_ops;
extern const nmz_layer_ops nmz__batchnorm_ops;
extern const nmz_layer_ops nmz__residual_ops;
extern const nmz_layer_ops nmz__last_step_ops;
extern const nmz_layer_ops nmz__time_mean_ops;
extern const nmz_layer_ops nmz__patches_ops; /* patches.c */
extern const nmz_layer_ops nmz__unpatch_ops; /* unpatch.c */
/* join.c: several inputs made one sequence. The positions a layer outputs for an input of `steps` positions in rows
 * of B (a join: its images' and its text's; carry: a row continuing its text gives the text's alone), the input that
 * gives `steps` outputs, the prefix a NMZ_LAYER_PREFIX layer makes */
extern const nmz_layer_ops nmz__join_ops;
int64_t nmz__layer_out_steps(const nmz_layer *l, int64_t B, int64_t steps, int carry);
int64_t nmz__net_steps(const nmz_net *net, const nmz_tensor *x); /* a pass's positions on x (after a join), 1: no sequence */
int64_t nmz__layer_in_steps(const nmz_layer *l, int64_t steps);
int64_t nmz__layer_prefix(const nmz_layer *l);
int64_t nmz__join_out_steps(const nmz_layer *l, int64_t B, int64_t steps, int carry);
int64_t nmz__join_in_steps(const nmz_layer *l, int64_t steps);
int64_t nmz__join_prefix(const nmz_layer *l);
nmz_layer *nmz__join_text_layer(const nmz_layer *l, const nmz_layer_ops *ops); /* its text branch's layer of ops */
const nmz_layer *nmz__join_param_part(const nmz_layer *l, int i, int *index);   /* the part of parameter i */
nmz_status nmz__join_check_ids(const nmz_layer *l, const float *x, size_t rows, size_t width);
size_t nmz__join_kinks(const nmz_layer *l, float *out);
/* the ids of a net's input rows (an embedding's, a join's text), checked on the host */
nmz_status nmz__input_check_ids(const nmz_layer *first, const float *x, size_t rows, size_t width);
/* the embedding of a layer: itself, or a join's text branch's (NULL: none) */
nmz_layer *nmz__layer_embedding(nmz_layer *l);
const nmz_tensor *nmz__pool2d_argmax(const nmz_layer *l); /* NULL for average pooling */
/* gradcheck: the switch pattern of one layer whose input is `in` (relu
 * sides, max-pool winners; recursive inside res) */
size_t nmz__layer_kinks(const nmz_layer *l, const nmz_tensor *in, float *out);
/* gradcheck: batchnorm running statistics (also inside res), up to max into out */
int nmz__running_stats(nmz_layer *l, nmz_tensor **out, int max);
int nmz__batchnorm_running(nmz_layer *l, nmz_tensor **out, int max);
/* io/nmz.c: a layer's type and config inside a composite layer's config */
nmz_status nmz__save_layer_config(nmz_writer *w, const nmz_layer *l);
nmz_status nmz__load_layer_config(nmz_reader *r, nmz_layer **out);
/* the bytes of the layer config being read that are still to come (0 outside one): a field added to a config is
 * read only when the file has it */
size_t nmz__config_left(nmz_reader *r);
/* an attention mode in a layer's config (attention.c): written only when not causal, read when the config has it */
nmz_status nmz__write_attn_mode(nmz_writer *w, int mode);
nmz_status nmz__read_attn_mode(nmz_reader *r, int *mode);
int nmz__attention_mode(const nmz_layer *attention);
void nmz__attention_set_mode(nmz_layer *attention, int mode);
int nmz__recurrent_init_used(const nmz_layer *l);
/* transformer helpers (attention.c and the Transformer layers: posenc.c, layernorm.c, ffn.c, transformer.c) */
void nmz__attention_dims(const nmz_layer *l, int *heads, int64_t *head_dim, int64_t *head_dim_req);
nmz_layer *nmz__block_sub(const nmz_layer *l, int i); /* 0 ln1, 1 attention, 2 ln2, 3 ffn */
nmz_layer *nmz__block_identity(const nmz_layer *l, nmz_rng *rng, const nmz_layer *next); /* a new block like l, passing its input through */
size_t nmz__block_measure(const nmz_layer *l); /* the memory one more block like l takes (measured) */
int nmz__tied_embedding(const nmz_layer *l);          /* index of the shared embedding, or -1 */
size_t nmz__kink_signature(const nmz_layer *l, float *out); /* relu sides inside ffn/block (gradcheck) */
int nmz__gated_init_used(const nmz_layer *l); /* lstm or gru */
/* the explorer's view of a few layers' settings (explore.c): an ffn's activation, a glu_ffn's (NMZ_ACT_SIGMOID
 * standing for silu, or NMZ_ACT_GELU_TANH; -1 another layer), an rmsnorm's ε, a tied output's table (the
 * embedding's W; NULL until the net is built) */
nmz_act nmz__ffn_act(const nmz_layer *l);
int nmz__glu_act(const nmz_layer *l);
double nmz__rmsnorm_eps(const nmz_layer *l);
const nmz_tensor *nmz__tied_table(const nmz_layer *l);
/* the net's stages (explore.c), kept with it and freed with it */
struct nmz__stages;
void nmz__stages_free(struct nmz__stages *t);
/* io/nmz.c: a model file's structure read with the file offset of each parameter's values (every parameter of
 * every layer in the file's order, *n of them, malloc'd), the values passed over and not checked (no checksum) */
nmz_status nmz__load_offsets(const char *path, nmz_net **out, int64_t **offsets, int64_t *n);
int nmz__lstm_init_used(const nmz_layer *l);
float nmz__lstm_forget_bias(const nmz_layer *l);
/* recurrent.c helpers shared by rnn/lstm/gru */
nmz_status nmz__orthogonal_block(float *W, int64_t n, int64_t ld, int64_t col0, nmz_rng *rng);
nmz_status nmz__recurrent_init(nmz_init init, nmz_init *resolved, nmz_tensor *Wx, nmz_tensor *Wh, int64_t D, int64_t H,
                               int gates, nmz_rng *rng);
/* Σ a[j]·b[j] in double with four independent partial sums: the same
 * precision as one double accumulator, but the additions do not wait for
 * each other (the recurrent backward passes spend most of their time here). */
static inline double nmz__dot(const float *a, const float *b, int64_t n) {
    double s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    int64_t j = 0;
    for (; j + 4 <= n; j += 4) {
        s0 += (double)a[j] * b[j];
        s1 += (double)a[j + 1] * b[j + 1];
        s2 += (double)a[j + 2] * b[j + 2];
        s3 += (double)a[j + 3] * b[j + 3];
    }
    for (; j < n; j++) s0 += (double)a[j] * b[j];
    return (s0 + s1) + (s2 + s3);
}

/* copy step t of a [B, T, F] tensor into a [B, F] tensor; _tc: only the
 * columns col0 … col0+n−1, into [B, n] */
nmz_status nmz__slice_t(const nmz_tensor *src, int64_t t, nmz_tensor *dst);
/* recurrent layers' generic path (recurrent.c): a_t (cols c0 … c0+n) += h_{t−1}·W_h;
 * h_{t−1} for every step [B, T, H]; trace records [B, T, widths[k] or G] */
nmz_status nmz__rec_product(const nmz_backend *be, int64_t B, int64_t T, int64_t t, int64_t H, int64_t G, int64_t c0,
                            int64_t n, const float *h0, const float *y, const float *Wh, float *a);
nmz_status nmz__rec_prev(const nmz_backend *be, int64_t B, int64_t T, int64_t H, const float *h0, const float *y,
                         float *prev);
nmz_status nmz__rec_alloc(const nmz_backend *be, nmz_tensor *t, int n, int64_t B, int64_t T, int64_t G,
                          nmz_seq_record *rec, float **out[], const int64_t *widths);
nmz_status nmz__slice_tc(const nmz_tensor *src, int64_t t, int64_t col0, int64_t n, nmz_tensor *dst);
int nmz__conv2d_init_used(const nmz_layer *l);
const nmz_tensor *nmz__maxpool_argmax(const nmz_layer *l);

/* the parameter pair without the public accessors' host synchronisation */
nmz_param nmz__param(const nmz_layer *l, int i);
/* token ids of an embedding layer's input are integers in range (checked on
 * the host before a device computes, since a kernel cannot report it) */
nmz_status nmz__check_ids(const nmz_layer *embedding, const float *ids, size_t n);

/* Activation layer accessors */
nmz_act nmz__activation_layer_act(const nmz_layer *l);
float nmz__activation_layer_alpha(const nmz_layer *l);

/* ----- losses (loss.c). Tensors are treated as rows × last-dim.
 * `z` is the softmax input for cross-entropy (may be NULL → uses p). */
nmz_status nmz__loss_value(const nmz_backend *be, nmz_loss kind, const nmz_tensor *y, const nmz_tensor *t,
                           const nmz_tensor *z, double *out);
/* the same, *out valid after the backend's next sync (no wait) */
nmz_status nmz__loss_value_queued(const nmz_backend *be, nmz_loss kind, const nmz_tensor *y, const nmz_tensor *t,
                                  const nmz_tensor *z, double *out);
/* MSE: g = ∂L/∂y = (y − t)/rows.
 * CE (fused with softmax): g = ∂L/∂z = (p·Σt − t)/rows. */
nmz_status nmz__loss_grad(const nmz_backend *be, nmz_loss kind, const nmz_tensor *y, const nmz_tensor *t,
                          nmz_tensor *g);
/* cross-entropy against class ids: `ids` holds one class per row of y (be's ce_ids ops,
 * which a caller checks for first); the numbers of the two above on the one-hot rows */
int nmz__ce_ids_ok(const nmz_backend *be);
nmz_status nmz__ce_ids_value_queued(const nmz_backend *be, const nmz_tensor *y, const nmz_tensor *ids,
                                    const nmz_tensor *z, double *out);
nmz_status nmz__ce_ids_grad(const nmz_backend *be, const nmz_tensor *y, const nmz_tensor *ids, nmz_tensor *g);

/* ----- losses for forecasting (loss_heads.c). They are
 * computed on the host whatever the backend: the outputs are read with
 * nmz__hr and ∂L/∂y is written to the host copy (a device reads it from
 * there), so no backend op is needed. */
struct nmz_net;
/* is the net's loss one of these (computed on the host)? */
#define NMZ__HOST_LOSS(kind) ((kind) >= NMZ_LOSS_HUBER)
/* outputs per row (the output's last dimension) and target columns per row */
int64_t nmz__net_out_cols(const struct nmz_net *net);
int64_t nmz__net_target_cols(const struct nmz_net *net);
/* check the heads against the built net and resolve their ranges and
 * target columns (called when the net is built and when the loss is set on
 * a built net) */
nmz_status nmz__loss_check(struct nmz_net *net);
nmz_status nmz__loss_check_links(const struct nmz_net *net); /* no sigmoid before bce/ce heads */
int64_t nmz__head_decisions(const struct nmz_net *net, int h); /* outputs of a bce head, 1 for a ce head */
/* the AUC and the accuracy (p >= 0.5) of each bce output over the rows [first[i], first[i] + count[i]) of ds[i],
 * i < n; auc[k] and acc[k] (either may be NULL) for output k (NaN as nmz_net_output_auc), at most max; returns the
 * outputs (0: none) */
int64_t nmz__output_auc_ranges(struct nmz_net *net, const struct nmz_dataset *const *ds, const int64_t *first,
                               const int64_t *count, int n, int64_t chunk, double *auc, double *acc, int64_t max); /* chunk: rows per pass, at most 256 (in training:
                                                                    * the batch, so the buffers keep their size) */
/* the loss of `rows` rows: *total = Σ w_h L_h, per_head[h] = L_h (may be
 * NULL), g (may be NULL) = ∂total/∂y, rows × out_cols */
nmz_status nmz__heads_loss(const struct nmz_net *net, size_t rows, const float *y, const float *t, double *total,
                           double *per_head, float *g);
/* rows a bce/ce head gets right, added to correct[h] (others unchanged) */
void nmz__heads_correct(const struct nmz_net *net, size_t rows, const float *y, const float *t, int64_t *correct);
/* does head h measure accuracy (bce, ce)? */
int nmz__head_classifies(const struct nmz_net *net, int h);
/* the loss of the last forward on the host (compute_loss) and the loss with
 * its gradient into dacts[n_layers] (backward); t is checked by the caller */
nmz_status nmz__host_loss_value(struct nmz_net *net, const nmz_tensor *t, double *loss);
nmz_status nmz__host_loss_grad(struct nmz_net *net, const nmz_tensor *t, double *loss);
/* nmz_net_set_loss with huber (δ = 1), gaussian_nll or heads */
nmz_status nmz__net_set_host_loss(struct nmz_net *net, nmz_loss loss);
/* free the heads (back to no heads) */
void nmz__loss_heads_free(struct nmz_net *net);
/* the "loss" section of model files (io/nmz.c) */
nmz_status nmz__loss_section_write(const struct nmz_net *net, nmz_writer *w);
nmz_status nmz__loss_section_read(struct nmz_net *net, nmz_reader *r);
/* after the sections were read: the header's loss kind and the section agree */
nmz_status nmz__loss_after_load(struct nmz_net *net, uint32_t kind);

/* ----- the network object (net.c) */
typedef struct nmz__param_ref {
    int layer;
    int index;
} nmz__param_ref;

/* a training run's measuring passes, reported to nmz_train_opts.on_phase (train.c) */
typedef struct nmz__phase {
    nmz_phase_fn fn;
    void *user;
    nmz_phase_info info;
    int64_t base;    /* the samples of this pass measured before the current range */
    int stop;       /* the callback asked to stop */
} nmz__phase;

/* diffusion.c: a diffusion model's join inputs in a row: the text's place and length, the image's (C·H·W values),
 * the timestep's (NMZ_TIMESTEP_FEATURES); the text's end id (the padding, and the empty text) */
typedef struct nmz__diff_layout {
    int64_t text_at, text_len, img_at, npx, t_at, C, H, W;
    int end;
} nmz__diff_layout;
nmz_status nmz__diffusion_layout(const nmz_net *net, nmz__diff_layout *ly);
/* ... and its data, each row made x_t, t and ε as it is read */
nmz_status nmz__diffusion_attach(nmz_dataset *ds, const nmz_net *net, uint64_t seed);
nmz_status nmz__diffusion_copy(nmz_dataset *dst, const nmz_dataset *src);
/* The k-th part of a training run (nmz_net_train_parts): its training draws (--noise, a diffusion model's t and noise)
 * come from a stream of their own, so several files never share draws; part 0's are those of a run of one file.
 * Evaluation's draws are not changed. */
#define NMZ__PART_STREAM(k) ((uint64_t)(k) << 40)
void nmz__dataset_set_part(const nmz_dataset *ds, int part);
void nmz__diffusion_set_part(const nmz_dataset *ds, int part);
void nmz__diffusion_free(nmz_dataset *ds);
nmz_status nmz__diffusion_rows(const nmz_dataset *ds, const int64_t *idx, int64_t first, int64_t n, float *x, float *y,
                               int train);

/* where a run stopped for a checkpoint inside an epoch, and what its resume needs to go on as if it had not
 * (2.3.0): the file's "resume" section (nmz.c), written while on_checkpoint saves the net and read back with it */
typedef struct nmz__resume_state {
    int valid;
    int epoch;               /* the epoch it is in, 1-based */
    int64_t batch;           /* its mini-batches whose updates the weights hold */
    int part;                /* the place in the epoch's order of the part it is in (0: one part) */
    nmz_rng rng0;            /* the net's generator before that part's shuffle (its order drawn again from it) */
    int measured;            /* the epoch measured as it trains: its sums so far */
    double sum, weight, right, rows;
    int64_t clipped;         /* its mini-batches clipped so far */
} nmz__resume_state;

struct nmz_net {
    const nmz_backend *be; /* where the net computes (follows the selection) */
    int recording;       /* a training step is being recorded as a graph: the loss is queued; the optimizer's
                            SGD update is one op (sgd_update) */
    double loss_pending; /* ... into here, delivered at the sync after the graph ran (or checked on the device:
                            step_check) */
    double loss_count;   /* > 0: the one-hot targets of this pass are masked: the loss is a mean over this
                            many counted rows, not over all of them (the training loop sets it per batch
                            gathered on the host; class-id targets count their rows on the device) */
    int right_mode;      /* > 0 (the training loop's: a run of one epoch measured as it trains, on a device): each
                            training pass counts its right answers as an evaluation does (accuracy mode 1: the
                            argmax, 2: every output on the side of 0.5) and keeps the count on the device (keep) */
    double right_q;      /* ... queued for here */
    int in_rank;
    int64_t in_shape[NMZ_MAX_RANK];

    int n_layers;
    int cap_layers;
    nmz_layer **layers;

    nmz_tensor *acts;  /* n_layers + 1: acts[0] input copy, acts[i+1] layer i out */
    nmz_tensor *dacts; /* n_layers + 1: ∂L/∂acts[i]                              */

    int n_params; /* parameter tensors (not scalars) */
    nmz__param_ref *param_refs;
    /* optimizer state, one pair per parameter tensor:
     * SGD: opt_m = velocity ; Adam: opt_m = first moment, opt_v = second */
    nmz_tensor *opt_m, *opt_v; /* shaped with the net, stored when an optimizer step needs them (nmz__net_moments) */
    int opt_kind; /* nmz_optimizer the state belongs to, -1 = none yet */
    int64_t opt_t; /* Adam step counter */
    /* the state of a model read from a file stays in the file, its values not read or checked, until an optimizer
     * step needs it: the file, the section's place and length, and the CRC-32 of its values (the bytes after the
     * section's head: the file's "opt_crc" section, or for a file from before it, computed when the model was read).
     * Read back, its head must be the one read with the model, and its values must give that CRC. */
    char *opt_file;
    int64_t opt_file_at;
    uint64_t opt_file_len;
    uint32_t opt_file_crc;
    int opt_file_wide; /* that file is in format 4 (its sizes u64) */
    /* the largest training pass (rows, steps) found to fit on pass_be (nmz__pass_check): a pass no larger needs
     * nothing more there, so it is not planned again */
    const nmz_backend *pass_be;
    int64_t pass_rows, pass_steps;
    int view_checked; /* a view runs the passes its check covered (nmz__view_check): theirs are not checked again */
    nmz_tensor scratch[6]; /* trace-only temporaries */

    /* input normalization */
    nmz_norm norm;
    int norm_fitted;
    int64_t norm_groups;
    int norm_per_element; /* NMZ_NORM_GROUPS_FEATURE: one group per input value */
    float *norm_offset, *norm_scale;
    nmz_tensor norm_t; /* offset | scale copied for the backend (when norm_ver changes) */
    int64_t norm_ver, norm_t_ver;
    nmz_tensor in1, out1; /* predict() single-sample buffers */
    nmz_tensor tgt;       /* a caller's target, copied for a device backend */

    nmz_loss loss;
    int built;
    int have_forward;
    int have_grads;
    int keep_grads;     /* a backward pass adds to the gradients there are (accumulation) instead of zeroing them */
    int inference_only; /* nmz_net_drop_training_state: no gradients, no optimizer state */
    int structure_only; /* loaded from an NMZ_SAVE_STRUCTURE file: no parameter values */
    int training;
    int64_t train_batch; /* the batch size of the last training run (device evaluation chunks) */
    nmz_rng rng;
    int64_t step;
    nmz_train_opts train;
    struct nmz__steps *lr_list; /* the list of its configuration's steps (nmz__net_set_train): one, freed with it */

    int n_classes;
    char **class_names;

    nmz_trace_fn trace;
    void *trace_user;
    struct nmz__phase *phase; /* a training run's measuring passes (nmz_train_opts.on_phase), else NULL */

    int carry;            /* recurrent layers continue from their state */
    int64_t prefix;       /* the positions of a sequence's prefix (an image's squares; NMZ_LAYER_PREFIX), 0: none */
    nmz_vocab *vocab;     /* text models: the character vocabulary      */
    nmz_bpe *bpe;         /* ... or a byte-level BPE tokenizer (bpe.c)  */
    char *data_path;      /* training data source        */
    uint64_t *item_hash;  /* sorted FNV-1a hashes of training items     */
    int64_t n_item_hash;
    /* text models: generation settings stored with the model */
    int64_t gen_length;    /* 0 = none                                   */
    float gen_temperature; /* 0 = none                                   */
    char *gen_end;         /* NULL = none                                */
    char *chat_user;       /* chat's turn prefixes (NULL = none)         */
    char *chat_agent;
    char *ctx_layout, *ctx_item; /* (round 6d) answers from a collection: the prompt's layout, an item's (NULL = none) */
    int64_t ctx_k;               /* ... the items it takes (0 = unset) */
    char *app_data;        /* the program's own text, kept in its file (2.3.0; NULL = none) */
    /* checkpoints during training (2.3.0): asked for (nmz_train_checkpoint_request), the one being written now
     * (while on_checkpoint runs: its "resume" section), and the one read from the file */
    int ckpt_request;
    nmz__resume_state ckpt, resumed;

    /* losses for forecasting (loss_heads.c): huber and
     * gaussian_nll are one head over every output, NMZ_LOSS_HEADS a list */
    int n_heads;
    nmz_loss_head *heads;

    int diffusion; /* a diffusion model (diffusion.c), its settings */
    nmz_diffusion diff;
    struct nmz__stages *stages; /* the explorer's stages (explore.c), made when first asked for */
};
/* net.c: store an already sorted, distinct hash set (takes ownership) */
void nmz__net_set_item_hashes(nmz_net *net, uint64_t *h, int64_t n);

/* The backend the net computes on now (follows nmz_backend_select). */
const nmz_backend *nmz__net_backend(nmz_net *net);
/* the backend a traced pass computes on where the net computes on be: the reference kernels for the fast ones */
const nmz_backend *nmz__traced_backend(const nmz_backend *be);
/* After running out of device memory: free the activations and layer
 * caches on the device (they are rebuilt at the size the next call needs) */
void nmz__net_drop_buffers(nmz_net *net);
#define NMZ__INFERENCE_ONLY "this net's training state was dropped (nmz_net_drop_training_state): it only infers"
/* windows cut from a series (io/table.c): the columns they read, copied once; a lazy dataset
 * (ds->lazy) holds one and fills each window's inputs when a batch needs them */
typedef struct nmz__wsrc {
    int64_t rows, window, ni, ns, ncol;
    float **cf;               /* per needed column: its values as float ... */
    double **cd;              /* ... or as double (a float64 column) */
    int64_t *ic, *sc, ref;    /* inputs, scale columns, the reference: indices of needed columns */
    unsigned char *in_mode;   /* per input: 0 plain, 1 a scale column, 2 scale only */
    nmz_wscale scale;
    int has_range;
    double range_lo, range_hi, add;
    int64_t *starts, n_win;   /* window k starts at row starts[k] */
    double *scales;           /* NULL, or kept (nmz_dataset_window_scales): window k's offset [k], factor [n_win + k] */
    int owned;                /* freed with its dataset (a view's copy is not) */
    const int64_t *perm;      /* permutation importance's view: the columns of pmask come from row perm[k] */
    const unsigned char *pmask;
} nmz__wsrc;
static inline double nmz__wsrc_val(const nmz__wsrc *w, int64_t k, int64_t r) {
    return w->cd[k] ? w->cd[k][r] : (double)w->cf[k][r];
}
size_t nmz__wsrc_bytes(const nmz__wsrc *x);
void nmz__wsrc_free(nmz__wsrc *x);
void nmz__wsrc_scale(const nmz__wsrc *w, int64_t p, double *off, double *mul);
void nmz__wsrc_fill(const nmz__wsrc *w, int64_t k, float *xs);
/* rows of a dataset's inputs, materialized or lazy (idx NULL: first..first+n) */
nmz_status nmz__dataset_rows(const nmz_dataset *ds, const int64_t *idx, int64_t first, int64_t n, float *out);

/* a device allocation and its release, counted per thread (backend.c) */
void *nmz__dev_alloc(const nmz_backend *be, size_t bytes);
void nmz__dev_release(const nmz_backend *be, void *p, size_t bytes);
#define NMZ__STRUCTURE_ONLY "this net is a model's structure without its parameters (NMZ_SAVE_STRUCTURE): it cannot compute"

/* Is the loss fused with a final softmax layer? */
int nmz__net_fused_ce(const nmz_net *net);
/* Does the net end in a softmax activation layer? */
int nmz__net_fused_ce_possible(const nmz_net *net);
/* Forward with explicit training flag. */
nmz_status nmz__net_forward(nmz_net *net, const nmz_tensor *x, int training,
                            const nmz_tensor **y);
/* nmz_net_backward with class ids as the targets: one per output row, on the device; the
 * net ends in a softmax trained with cross-entropy and the backend has the ce_ids ops */
nmz_status nmz__net_backward_ids(nmz_net *net, const nmz_tensor *ids, double *loss);
/* After the layers exist: the parameters' table, the activations' slots and the optimizer's state, shaped (none of
 * the training state is stored: see nmz__tensor_shape_only). */
nmz_status nmz__net_finish_build(nmz_net *net);
/* Training state on demand. The gradients stored, zero-filled (a backward pass, clipping); the state of `optimizer`
 * stored (SGD: the velocity; Adam, AdamW: both moments), and with `restore` the state the net's model file holds read
 * back into it (io/nmz.c's nmz__optimizer_read_back) when it is that optimizer's. */
nmz_status nmz__net_grads(nmz_net *net);
nmz_status nmz__net_scale_grads(nmz_net *net, double f); /* every gradient times f */
nmz_status nmz__net_moments(nmz_net *net, int optimizer, int restore);
int nmz__optimizer_uses_v(int optimizer); /* Adam and AdamW keep a second moment */
void nmz__net_forget_opt_file(nmz_net *net); /* the state is in memory now, or another optimizer's replaced it */
nmz_status nmz__optimizer_read_back(nmz_net *net);
/* A pass's memory, checked before it allocates (memory.c), on the host and on the net's device, refused with
 * NMZ_ERR_NOMEM saying what it needs and what is available. A training pass (training != 0) of `rows` samples of
 * `steps` steps: the forward pass with what its backward reads, the backward, the gradients and, for optimizer >= 0,
 * that optimizer's state; `extra` host bytes of the caller's. Not training: the weights a device does not hold yet
 * and an inference pass's activations. A training pass no larger than one that fitted on the same backend is not
 * planned again (net->pass_be). nmz__moments_check: an optimizer step's, what is not stored yet (the gradients, the
 * state of `optimizer`; on a device, also the weights it does not hold). A traced pass's or a view's passes:
 * nmz__view_check, before the first. */
nmz_status nmz__pass_check(nmz_net *net, int64_t rows, int64_t steps, int training, int optimizer, size_t extra);
nmz_status nmz__moments_check(nmz_net *net, int optimizer);
nmz_status nmz__net_check_dataset(const nmz_net *net, const nmz_dataset *ds);
nmz_status nmz__train_opts_validate(const nmz_train_opts *o);
/* net->train = *o, its steps copied into the net's list (its one list, replacing the one before; freed with the net:
 * nmz__net_lr_free); *o is the caller's still */
nmz_status nmz__net_set_train(nmz_net *net, const nmz_train_opts *o);
void nmz__net_lr_free(nmz_net *net);
/* whether o's steps are lists of net's (nmz__net_set_train), not options' or a program's */
int nmz__steps_of(const nmz_train_opts *o, const nmz_net *net);
int64_t nmz__net_lr_lists(const nmz_net *net); /* (tests: how many lists the net holds: 0 or 1) */
/* the shares of the run a new model of its kind takes for its schedule (0: none): warm-up and cosine end at a tenth
 * of the run's rate in a model with Transformer blocks and warm up over 5% of the run's updates in a text model.
 * `new` gives them; a file without the train_rel section (written before they were stored) takes them on load. */
void nmz__schedule_shares(nmz_schedule schedule, int is_text, int has_blocks, float *min_lr_fraction,
                          float *warmup_fraction);
int nmz__net_has_blocks(const nmz_net *net); /* a Transformer block among its layers (or inside a res(...)) */

/* generate.c: temperature + top-k sampling from logits z[0..V); probs is
 * scratch for V doubles and receives the final distribution. -1: no memory for the top-k (the error says so). */
int nmz__sample_next(const float *z, int V, double temperature, int top_k, nmz_rng *rng, double *probs);

/* normalize.c */
int64_t nmz__norm_group_count(const nmz_net *net);
int64_t nmz__norm_channel_count(const nmz_net *net); /* the groups of NMZ_NORM_GROUPS_CHANNEL */
/* group of element e (0-based within one sample) */
int64_t nmz__norm_group_of(const nmz_net *net, int64_t e);
nmz_status nmz__norm_alloc(nmz_net *net, int64_t groups);
void nmz__norm_free(nmz_net *net);

#endif
