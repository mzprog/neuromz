/*
 * neuromz_layer.h — API for writing new layer types.
 *
 * A layer is a vtable (nmz_layer_ops) plus private state. The engine talks to
 * layers only through this table, so Conv, RNN, Embedding, Attention, ... can
 * be added without changing net.c or train.c. See docs/DESIGN.md.
 */
#ifndef NEUROMZ_LAYER_H
#define NEUROMZ_LAYER_H

#include "neuromz.h"

#ifdef __cplusplus
extern "C" {
#endif

/* A parameter and its gradient, always exposed together. */
typedef struct nmz_param {
    const char *name;
    nmz_tensor *value;
    nmz_tensor *grad;
} nmz_param;

/* Per-call context handed to forward/backward. */
typedef struct nmz_ctx {
    nmz_trace_fn trace; /* NULL when tracing is off */
    void *trace_user;
    int64_t step;
    int layer_index;
    int training; /* 1 during training passes, 0 for evaluation */
    nmz_rng *rng; /* the net's PRNG (dropout masks); never NULL in forward */
    int carry;    /* recurrent layers start from (and update) their carried
                     state instead of zeros (truncated BPTT, generation) */
    const struct nmz_backend *backend; /* where to compute (neuromz_backend.h);
                                          never NULL in forward/backward */
    int64_t prefix; /* positions 0 … prefix−1 of a sequence are its prefix: what
                       the layer flagged NMZ_LAYER_PREFIX made (an image's squares);
                       an attn=prefix attention lets them see one another. Since 2.2.0. */
} nmz_ctx;

/* Little-endian byte writer/reader used by save_config/load_config. */
typedef struct nmz_writer nmz_writer;
typedef struct nmz_reader nmz_reader;
nmz_status nmz_write_u32(nmz_writer *w, uint32_t v);
nmz_status nmz_write_f32(nmz_writer *w, float v);
nmz_status nmz_write_f64(nmz_writer *w, double v);
nmz_status nmz_read_u32(nmz_reader *r, uint32_t *v);
nmz_status nmz_read_f32(nmz_reader *r, float *v);
nmz_status nmz_read_f64(nmz_reader *r, double *v);
/* A size (a dimension, a count of values) in a layer's config: a u32 in a file of format 3, a u64 in one of format
 * 4, which the library writes only when a size needs it (since 2.3.0; docs/FORMATS.md). nmz_write_size takes
 * 0 .. INT64_MAX; nmz_read_size refuses a value past INT64_MAX. The _signed pair: an i32 in format 3, an i64 in
 * format 4 (unpatch's position). */
nmz_status nmz_write_size(nmz_writer *w, int64_t v);
nmz_status nmz_read_size(nmz_reader *r, int64_t *v);
nmz_status nmz_write_size_signed(nmz_writer *w, int64_t v);
nmz_status nmz_read_size_signed(nmz_reader *r, int64_t *v);

/* A pass's memory, worked out before it runs (the `memory` op below): the
 * engine adds up what every layer says the pass will shape and run. */
typedef struct nmz_memory_plan nmz_memory_plan;
/* the pass shapes t, one of the layer's own tensors, [rank, shape] */
void nmz_plan_tensor(nmz_memory_plan *plan, const nmz_tensor *t, int rank, const int64_t *shape);
/* the pass calls backend->gemm with these arguments (its work space) */
void nmz_plan_gemm(nmz_memory_plan *plan, unsigned flags, int64_t M, int64_t N, int64_t K, int64_t lda, int64_t ldb,
                   int64_t ldc);

typedef struct nmz_layer_ops {
    const char *type;
    /* Shape inference from the per-sample input shape; allocate params. (Every size is an int64_t since 2.3.0.) */
    nmz_status (*setup)(nmz_layer *l, int in_rank, const int64_t *in_shape,
                        int *out_rank, int64_t *out_shape);
    /* Initialise parameters. `next` is the following layer or NULL. */
    nmz_status (*init_params)(nmz_layer *l, nmz_rng *rng, const nmz_layer *next);
    /* y = f(x). y has already been shaped [B, out_shape...] by the engine. */
    nmz_status (*forward)(nmz_layer *l, const nmz_tensor *x, nmz_tensor *y,
                          const nmz_ctx *ctx);
    /* dy = ∂L/∂y. ADD parameter gradients into the grad tensors. Write
     * dx = ∂L/∂x (already shaped like x) unless dx is NULL. */
    nmz_status (*backward)(nmz_layer *l, const nmz_tensor *x, const nmz_tensor *y,
                           const nmz_tensor *dy, nmz_tensor *dx, const nmz_ctx *ctx);
    int (*param_count)(const nmz_layer *l);
    nmz_param (*param)(nmz_layer *l, int i);
    nmz_status (*save_config)(const nmz_layer *l, nmz_writer *w);
    nmz_status (*load_config)(nmz_layer **out, nmz_reader *r);
    void (*describe)(const nmz_layer *l, char *buf, size_t n);
    void (*destroy)(nmz_layer *l);
    /* --- optional (NULL / 0 for most layers) --- */
    /* The state a recurrent layer carries from one forward to the next
     * (e.g. the RNN's last hidden state, [B, H]); an empty tensor means
     * "start from zeros". The engine resets it (frees it) and gradcheck
     * snapshots/restores it, so the layer only has to read/write it. */
    nmz_tensor *(*state)(nmz_layer *l);
    unsigned flags; /* NMZ_LAYER_* */
    /* Called when the net is built (and after loading), with the whole
     * stack: lets a layer use another layer's parameter (weight tying). */
    nmz_status (*bind)(nmz_layer *l, nmz_layer *const *layers, int n_layers, int self_index);
    /* The layer's own tensors other than its parameters and gradients
     * (caches, work space, carried state): up to max of them into out,
     * returns how many there are. Lets the engine give their device memory
     * back (moving to the CPU, after running out of device memory). */
    int (*buffers)(nmz_layer *l, nmz_tensor **out, int max);
    /* What a pass over `rows` samples of T steps each (the first dimension
     * of an input [steps, features], a sequence's length for its any-length
     * one; 1 for an input of rank 1) needs besides the parameters and the engine's
     * activations, before it runs: every tensor of its own the pass shapes
     * (nmz_plan_tensor, as the pass shapes it) and every product it runs
     * through the backend (nmz_plan_gemm, with the arguments of the call).
     * training: a training step (its forward and backward); else a forward
     * alone. NULL: nothing of its own. Since 2.1.0. */
    void (*memory)(nmz_layer *l, int64_t rows, int64_t T, int training, nmz_memory_plan *plan);
} nmz_layer_ops;

/* The layer's input is discrete (token ids): there is no input gradient,
 * and gradcheck does not perturb the input. */
#define NMZ_LAYER_DISCRETE_INPUT 1u
/* AdamW does not decay this layer's parameters (position tables). */
#define NMZ_LAYER_NO_DECAY 2u
/* The layer computes through ctx->backend (neuromz_backend.h), so it runs
 * on any backend. Without this flag the layer is treated as host code: on a
 * device the engine brings its input, output, parameters and gradients to
 * the host before each call and marks them changed there afterwards. */
#define NMZ_LAYER_BACKEND 4u
/* The positions this layer outputs are the sequence's prefix (an image's
 * squares): nmz_ctx.prefix is their number for the layers after it. */
#define NMZ_LAYER_PREFIX 8u

struct nmz_layer {
    const nmz_layer_ops *ops;
    void *self;
    int in_rank;
    int64_t in_shape[NMZ_MAX_RANK];
    int out_rank;
    int64_t out_shape[NMZ_MAX_RANK];
};

/* Allocate an nmz_layer shell around ops/self (NULL on OOM). */
nmz_layer *nmz_layer_alloc(const nmz_layer_ops *ops, void *self);

/* Emit a trace event if tracing is on. Cheap when ctx->trace is NULL; wrap
 * expensive preparation in `if (NMZ_TRACING(ctx))`. */
#define NMZ_TRACING(ctx) ((ctx) != NULL && (ctx)->trace != NULL)
void nmz_trace_emit(const nmz_ctx *ctx, nmz_trace_phase phase, const char *layer_type,
                    const char *detail, int n_scalars, const nmz_trace_scalar *scalars,
                    int n_items, const nmz_trace_item *items);

/* Same, for one time step of a sequence layer (event.time_step = t). */
void nmz_trace_emit_step(const nmz_ctx *ctx, nmz_trace_phase phase, const char *layer_type, const char *detail,
                         int64_t time_step, int n_items, const nmz_trace_item *items);

/* Registry used by the loader: type name → ops. Built-in layers are always
 * registered. Returns NULL if unknown. */
const nmz_layer_ops *nmz_layer_ops_find(const char *type);

#ifdef __cplusplus
}
#endif

#endif /* NEUROMZ_LAYER_H */
