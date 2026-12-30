/*
 * neuromz_backend.h — the device backend interface.
 *
 * A backend is a table of functions: memory management and the numeric
 * kernels ("ops") the layers are written in. Every layer computes through
 * the backend in its nmz_ctx, so the same layer code runs on the CPU and on
 * a GPU. The CPU backend is the reference: its ops are the reference loops
 * (the library's CPU code from before the backends),
 * so results on the CPU are bit-identical to that code.
 *
 * Who needs this header:
 *   - authors of a new backend (HIP, Vulkan, OpenCL, ...): implement the
 *     table and add it to the registry in src/backend.c;
 *   - authors of a layer that should run on every backend: get pointers
 *     with nmz_tensor_ptr() and call ctx->backend->ops (a layer that reads
 *     tensor->data directly still works: the engine moves its data to the
 *     host around each call, see NMZ_LAYER_BACKEND in neuromz_layer.h).
 *
 * Conventions for every op:
 *   - matrices are row-major floats; pointers are memory of THIS backend
 *     (host memory for the CPU backend, device memory otherwise), obtained
 *     with nmz_tensor_ptr();
 *   - ops may run asynchronously; results written through `double *` (or
 *     `float *` host) scalar pointers are valid only after be->sync(be);
 *   - "+=" in a comment means the op adds into its output;
 *   - an op returns NMZ_OK or an error (with nmz_last_error() set).
 * Required ops must be provided by every backend. Fused kernels (marked
 * optional) may be NULL: the layer then composes the same math from the
 * required ops (that is what the CUDA backend does).
 */
#ifndef NEUROMZ_BACKEND_H
#define NEUROMZ_BACKEND_H

#include "neuromz.h"

#ifdef __cplusplus
extern "C" {
#endif

#define NMZ_BACKEND_ABI 18 /* bumped when the table below or what its ops compute changes (2: trim; 3: pool2d, batchnorm, steps; 4: graphs, workspace, class ids; 5: window_rows; 6: decoder layers; 7: graphs that do not wait; 8: class ids average over the rows that have a class; 9: the attention ops take nmz_attn_dims, shared key/value heads read in place, kv_heads gone; 10: scratch; 11: scratch's buffers by index, what a thread holds, a declined op, the recurrent layers', the loss's and the attention ops', what an allocation takes; 12: trim_unheld; 13: thread_release; 14: the attention's visible prefix, nmz_attn_dims.Tf; 15: memory_reserve, the info's mem_reserve and mem_uncounted; 16: every dimension, count, index and stride an int64_t, the scratch arguments and the step marks too; 17: the positions the ops store or read, int64_t: the max-pool's winners, the rows gather_rows and window_rows read; 18: init gives its reason with nmz_backend_error, whole (it wrote into a buffer it was given), and info points the texts of nmz_device_info at its own (they were arrays it wrote into); the conv ops get the reference kernel's work buffers only on the host backends' paths that take them) */

typedef struct nmz_backend nmz_backend;

/* A lazy dataset's windows in a backend's memory (window_rows, ABI 5): every pointer is in that
 * memory. */
typedef struct nmz_window_src {
    int64_t window, inputs; /* rows per window, inputs per row                                       */
    int scaled;          /* 1: the inputs of mode 1 are scaled per window                             */
    double add;          /* added after the scaling (a min-max range's low end), or 0                 */
    const float *f;      /* the float columns the inputs read, one after another                      */
    const double *d;     /* the double columns (a float64 column of the table)                       */
    const int64_t *in;   /* per input: >= 0 its column's first value in f, < 0 −1 − its first in d    */
    const int *mode;     /* per input: 0 as is, 1 scaled, 2 multiplied only                            */
    const int64_t *starts; /* per window: its first row                                               */
    const double *off;   /* per window: x' = (x − off)·mul                                            */
    const double *mul;
} nmz_window_src;

/* Access modes for nmz_tensor_ptr. */
#define NMZ_READ 1u   /* the op only reads the tensor                        */
#define NMZ_WRITE 2u  /* the op overwrites every element (old values unused) */
#define NMZ_UPDATE 3u /* the op reads and writes (e.g. adds into a gradient)  */

/* Pointer to t's data in `be`'s memory, valid until the next access of t
 * through another backend or a host access. A tensor keeps one copy per
 * memory and moves data only when the copy asked for is out of date
 * Returns NULL for t == NULL, or on failure (out of device
 * memory: nmz_last_error() says how much was needed). */
float *nmz_tensor_ptr(const nmz_backend *be, nmz_tensor *t, unsigned mode);

/* B rows of n numbers starting at p, row r at p + r·ld (a [B, n] slice of
 * a larger matrix, e.g. time step t of a [B, T, n] sequence: p = base + t·n,
 * ld = T·n). */
typedef struct nmz_rows {
    float *p;
    int64_t ld;
} nmz_rows;

/* One call of the attention core (attention_forward/backward, ABI 9): B rows of T new positions after Tp cached
 * ones (Tk = Tp + T keys), H query heads of d values over H / G key | value heads (query head h reads
 * key | value head h / G). The queries are rows of stride qs (head h at column h·d), the keys | values of every
 * position rows of stride kvs (key head j at column j·d, its values vo further), the contexts rows of
 * stride cs; the gradients are laid out as what they are the gradients of. The keys | values may sit in the
 * queries' rows (a projection's [q | k | v]: kv = q + E, kvs = qs) or in a cache of their own.
 * The first Tf positions (0 <= Tf <= Tk, ABI 14) see one another: new position t sees keys 0 … max(Tp + t, Tf − 1)
 * (nmz_attn_last). Tf 0: causal, each position itself and those before it; Tk: every key; between: a prefix. */
typedef struct nmz_attn_dims {
    int64_t B, H, G, T, Tk, Tp, d;
    size_t qs, kvs, vo, cs;
    int64_t Tf;
} nmz_attn_dims;

/* the last key new position t of g sees */
static inline int64_t nmz_attn_last(const nmz_attn_dims *g, int64_t t) { return g->Tp + t > g->Tf - 1 ? g->Tp + t : g->Tf - 1; }

/* Trace-only per-step values of a recurrent backward pass, each [B, T, H]
 * (da: [B, T, G], G = gates·H). NULL members are not wanted. */
typedef struct nmz_seq_record {
    int64_t T;
    float *dh_next; /* ∂L/∂h_t arriving from step t+1              */
    float *dh;      /* ∂L/∂h_t (from above + from t+1)             */
    float *da;      /* ∂L/∂(gate inputs) (RNN: ∂L/∂z)              */
    float *dh_prev; /* ∂L/∂h_{t−1}, sent to step t−1                */
    float *dc_next; /* LSTM: ∂L/∂c_t from step t+1 (already × f)   */
    float *dc;      /* LSTM: ∂L/∂c_t                                */
    float *dc_prev; /* LSTM: ∂L/∂c_{t−1} = ∂L/∂c_t ⊙ f              */
    float *direct;  /* GRU: ∂L/∂h_t ⊙ z (the direct path)          */
} nmz_seq_record;

/* Shapes of one conv2d call: x [B, C, H, W], W [F, C, kh, kw], y [B, F, OH, OW]. */
typedef struct nmz_conv_shape {
    int64_t B, C, H, W, F, kh, kw, stride, pad, OH, OW;
} nmz_conv_shape;

/* GEMM flags (as for nmz_matmul): TRANS_A = A is stored [K, M], TRANS_B = B
 * is stored [N, K] (not both), ACCUMULATE = C += A·B instead of C = A·B. */

struct nmz_backend {
    int abi;              /* NMZ_BACKEND_ABI                                    */
    const char *name;     /* "cpu", "cuda", ...                                 */
    const char *summary;  /* one line for listings                               */
    int host_memory;      /* 1: computes in host memory (tensors never move)    */
    void *impl;           /* the backend's own state                            */

    /* ---- lifecycle (device backends initialise lazily, on first selection) */
    /* NMZ_OK when usable; otherwise NMZ_ERR_UNSUPPORTED, saying why with nmz_backend_error (any length; ABI 18). */
    nmz_status (*init)(const nmz_backend *be);
    /* out comes with its texts "" and its numbers 0; info points the texts it gives at its own, which need last only
     * until it returns: the library keeps a copy (ABI 18) */
    void (*info)(const nmz_backend *be, nmz_device_info *out);
    /* optional: cap the memory alloc may hand out (0 = the backend's default) */
    nmz_status (*memory_limit)(const nmz_backend *be, size_t bytes);

    /* ---- memory (unused when host_memory) */
    void *(*alloc)(const nmz_backend *be, size_t bytes); /* NULL + message on failure */
    void (*release)(const nmz_backend *be, void *p);
    nmz_status (*upload)(const nmz_backend *be, void *dev, const void *host, size_t bytes);
    nmz_status (*download)(const nmz_backend *be, void *host, const void *dev, size_t bytes);
    nmz_status (*sync)(const nmz_backend *be); /* wait; scalar outputs become valid */

    /* ---- element-wise and data movement */
    nmz_status (*fill)(const nmz_backend *be, size_t n, float v, float *x);
    /* dst[r][c] = src[r][c] for a rows × cols block (row strides lds, ldd) */
    nmz_status (*copy)(const nmz_backend *be, size_t rows, size_t cols, const float *src, size_t lds, float *dst,
                       size_t ldd);
    nmz_status (*add)(const nmz_backend *be, size_t n, const float *a, const float *b, float *out); /* a + b */
    nmz_status (*mul)(const nmz_backend *be, size_t n, const float *a, const float *b, float *out); /* a · b */

    /* ---- matrix products and reductions */
    /* C[M,N] (+)= op(A)·op(B), row strides lda, ldb, ldc (the stored rows) */
    nmz_status (*gemm)(const nmz_backend *be, unsigned flags, int64_t M, int64_t N, int64_t K, const float *A, int64_t lda,
                       const float *B, int64_t ldb, float *C, int64_t ldc);
    nmz_status (*add_bias)(const nmz_backend *be, size_t rows, int64_t cols, float *y, const float *b); /* y[r] += b */
    /* y[a][b][c] += bias[b] for y [A, B, C] (conv bias per filter) */
    nmz_status (*add_bias3)(const nmz_backend *be, int64_t A, int64_t B, int64_t C, float *y, const float *bias);
    /* out[j] += Σ_r a[r][j] (summed in double) */
    nmz_status (*colsum_add)(const nmz_backend *be, size_t rows, int64_t cols, const float *a, float *out);
    /* out[r] += Σ_j a[r][j] (summed in double) */
    nmz_status (*rowsum_add)(const nmz_backend *be, int64_t rows, size_t cols, const float *a, float *out);
    /* out[b][a][c] = in[a][b][c] for in [A, B, C] */
    nmz_status (*transpose3)(const nmz_backend *be, int64_t A, int64_t B, int64_t C, const float *in, float *out);

    /* ---- activations, softmax, losses */
    nmz_status (*act_forward)(const nmz_backend *be, nmz_act act, float alpha, size_t n, const float *z, float *a);
    /* dz = dy · f'(z) (dz may alias dy); fprime (optional) receives f'(z) */
    nmz_status (*act_backward)(const nmz_backend *be, nmz_act act, float alpha, size_t n, const float *z,
                               const float *dy, float *dz, float *fprime);
    nmz_status (*softmax_forward)(const nmz_backend *be, size_t rows, int64_t cols, const float *z, float *p);
    /* dz = p ⊙ (dy − Σ dy·p), per row */
    nmz_status (*softmax_backward)(const nmz_backend *be, size_t rows, int64_t cols, const float *p, const float *dy,
                                   float *dz);
    /* mean loss over rows into *out (valid after sync); z = softmax input
     * for cross-entropy (NULL: computed from y) */
    nmz_status (*loss_value)(const nmz_backend *be, nmz_loss kind, size_t rows, int64_t cols, const float *y,
                             const float *t, const float *z, double *out);
    /* MSE: g = (y − t)/rows; CE fused with softmax: g = (p·Σt − t)/rows */
    nmz_status (*loss_grad)(const nmz_backend *be, nmz_loss kind, size_t rows, int64_t cols, const float *y,
                            const float *t, float *g);

    /* ---- convolution and pooling */
    /* col [C·kh·kw, B·OH·OW]: column b·OH·OW + p holds the receptive field of
     * output position p of sample b (zero padding) */
    nmz_status (*im2col)(const nmz_backend *be, const nmz_conv_shape *s, const float *x, float *col);
    /* dx = the sum of every column entry back at the input it came from */
    nmz_status (*col2im)(const nmz_backend *be, const nmz_conv_shape *s, const float *col, float *dx);
    /* planes = B·C; argmax = winner's flat index iy·W + ix (first max wins), in this memory */
    nmz_status (*maxpool_forward)(const nmz_backend *be, int64_t planes, int64_t H, int64_t W, int64_t size, int64_t stride, int64_t OH,
                                  int64_t OW, const float *x, float *y, int64_t *argmax);
    nmz_status (*maxpool_backward)(const nmz_backend *be, int64_t planes, int64_t H, int64_t W, int64_t size, int64_t stride, int64_t OH,
                                   int64_t OW, const float *dy, const int64_t *argmax, float *dx);

    /* ---- dropout, embeddings, positions */
    /* mask = 0 with probability rate, else 1/(1−rate); draws from rng (the
     * CPU draws one number per element, a device may draw a seed) */
    nmz_status (*dropout_mask)(const nmz_backend *be, size_t n, float rate, nmz_rng *rng, float *mask);
    /* y[i] = W[ids[i]] (rows of D); ids are floats, exact integers < V */
    nmz_status (*embed_forward)(const nmz_backend *be, size_t n, int64_t V, int64_t D, const float *ids, const float *W,
                                float *y);
    nmz_status (*embed_backward)(const nmz_backend *be, size_t n, int64_t V, int64_t D, const float *ids, const float *dy,
                                 float *dW); /* dW[ids[i]] += dy[i] */
    /* y[b][t] = x[b][t] + P[off[b] + t]; off is a HOST array of B offsets */
    nmz_status (*posenc_forward)(const nmz_backend *be, int64_t B, int64_t T, int64_t D, const int64_t *off, const float *x,
                                 const float *P, float *y);
    nmz_status (*posenc_backward)(const nmz_backend *be, int64_t B, int64_t T, int64_t D, const int64_t *off, const float *dy,
                                  float *dP); /* dP[off[b] + t] += dy[b][t] */

    /* ---- LayerNorm and attention */
    nmz_status (*layernorm_forward)(const nmz_backend *be, size_t rows, int64_t D, float eps, const float *x,
                                    const float *g, const float *b, float *y, float *xhat, float *mean, float *rstd);
    /* dg += Σ dy·x̂, db += Σ dy; dx (optional) =; dxhat (optional, trace) */
    nmz_status (*layernorm_backward)(const nmz_backend *be, size_t rows, int64_t D, const float *dy, const float *xhat,
                                     const float *rstd, const float *g, float *dx, float *dg, float *db,
                                     float *dxhat);
    /* the core of multi-head attention for every (row, query head) of g (nmz_attn_dims): query t sees
     * keys 0 … nmz_attn_last(g, t); P [B, H, T, Tk] the weights (0 where masked), S (optional, trace) the raw scores,
     * ctx the contexts */
    nmz_status (*attention_forward)(const nmz_backend *be, const nmz_attn_dims *g, const float *q, const float *kv,
                                    float *P, float *S, float *ctx);
    /* dP = ∂L/∂scores (out); dq and dkv += (zero them first: a key | value head's gradient sums its G query
     * heads'); they may share rows as q and kv do */
    nmz_status (*attention_backward)(const nmz_backend *be, const nmz_attn_dims *g, const float *q, const float *kv,
                                     const float *P, const float *dctx, float *dP, float *dq, float *dkv);

    /* ---- recurrent gate math: one time step of B rows (nmz_rows slices).
     * The layers do the matrix products around them with gemm. */
    nmz_status (*rnn_cell_forward)(const nmz_backend *be, int64_t B, int64_t H, nmz_rows z, nmz_rows h); /* h = tanh(z) */
    /* dh = dy + dh_next; dz = dh ⊙ (1 − h²); rec (optional) at step t */
    nmz_status (*rnn_cell_backward)(const nmz_backend *be, int64_t B, int64_t H, nmz_rows h, nmz_rows dy, nmz_rows dh_next,
                                    nmz_rows dz, const nmz_seq_record *rec, int64_t t);
    /* a: gate inputs [B, 4H] (i f g o) in, gates after σ/tanh out (in place);
     * c = f⊙c_prev + i⊙g; h = o⊙tanh(c) */
    nmz_status (*lstm_cell_forward)(const nmz_backend *be, int64_t B, int64_t H, nmz_rows a, nmz_rows c_prev, nmz_rows c,
                                    nmz_rows h);
    /* da [B, 4H] out; dc_next in/out (becomes ∂L/∂c_{t−1}) */
    nmz_status (*lstm_cell_backward)(const nmz_backend *be, int64_t B, int64_t H, nmz_rows gates, nmz_rows c,
                                     nmz_rows c_prev, nmz_rows dy, nmz_rows dh_next, nmz_rows dc_next, nmz_rows da,
                                     const nmz_seq_record *rec, int64_t t);
    /* GRU (gates z r h~ in a [B, 3H]): step 1: z, r = σ(a) in place,
     * rh = r ⊙ h_prev; step 2 (after a_h~ += rh·W_hh~): h~ = tanh(a_h~) in
     * place, h = z⊙h_prev + (1−z)⊙h~ */
    nmz_status (*gru_cell_forward1)(const nmz_backend *be, int64_t B, int64_t H, nmz_rows a, nmz_rows h_prev, nmz_rows rh);
    nmz_status (*gru_cell_forward2)(const nmz_backend *be, int64_t B, int64_t H, nmz_rows a, nmz_rows h_prev, nmz_rows h);
    /* step 1: dh = dy + dh_next; da_z, da_h~ out; direct = dh⊙z; rh = r⊙h_prev
     * step 2 (after drh = da_h~·W_hh~ᵀ): da_r out; dh_next = direct + drh⊙r
     * (the layer then adds [da_z da_r]·[W_hz W_hr]ᵀ) */
    nmz_status (*gru_cell_backward1)(const nmz_backend *be, int64_t B, int64_t H, nmz_rows gates, nmz_rows h_prev,
                                     nmz_rows dy, nmz_rows dh_next, nmz_rows da, nmz_rows direct, nmz_rows rh,
                                     const nmz_seq_record *rec, int64_t t);
    nmz_status (*gru_cell_backward2)(const nmz_backend *be, int64_t B, int64_t H, nmz_rows gates, nmz_rows h_prev,
                                     nmz_rows drh, nmz_rows direct, nmz_rows da, nmz_rows dh_next);

    /* ---- optimizers and clipping */
    /* v_out = (fresh ? 0 : μ·v_prev) − η·g (v_out may alias v_prev) */
    nmz_status (*sgd_velocity)(const nmz_backend *be, size_t n, float lr, float mu, int fresh, const float *g,
                               const float *v_prev, float *v_out);
    /* Adam(W) in place: m, v moments, w −= η·(m̂/(√v̂ + ε) + λ·w) */
    nmz_status (*adam_update)(const nmz_backend *be, size_t n, double lr, double b1, double b2, double eps,
                              double bc1, double bc2, double decay, float *w, const float *g, float *m, float *v);
    /* the same step computed aside (trace, preview): new m, v, m̂, v̂, Δ */
    nmz_status (*adam_preview)(const nmz_backend *be, size_t n, double lr, double b1, double b2, double eps,
                               double bc1, double bc2, double decay, int fresh, const float *w, const float *g,
                               const float *m, const float *v, float *m_out, float *v_out, float *mhat, float *vhat,
                               float *delta);
    /* Σ of x_k[e]² over all k tensors, in double, into *out (after sync) */
    nmz_status (*sumsq)(const nmz_backend *be, int k, float *const *x, const size_t *n, double *out);
    nmz_status (*scale)(const nmz_backend *be, int k, float *const *x, const size_t *n, double f); /* x ·= f */

    /* ---- the training loop */
    /* x = (x − offset_g)·scale_g (grad = 0) or x ·= scale_g (grad = 1), with
     * g = ((e mod per) / div) mod groups; offset, scale in this memory */
    nmz_status (*norm_apply)(const nmz_backend *be, size_t n, size_t per, size_t div, int64_t groups,
                             const float *offset, const float *scale, float *x, int grad);
    /* dst[r] = src[idx[r]] (rows of `width` floats; idx in this memory) */
    nmz_status (*gather_rows)(const nmz_backend *be, int64_t rows, size_t width, const int64_t *idx, const float *src,
                              float *dst);
    /* out [n, V] = one-hot rows of the ids (exact integers < V) */
    nmz_status (*onehot)(const nmz_backend *be, size_t n, int64_t V, const float *ids, float *out);
    /* mode 1: argmax(y) == argmax(t); 2: every output on the same side of
     * 0.5; *out (after sync) = the number of correct rows */
    nmz_status (*count_correct)(const nmz_backend *be, int mode, size_t rows, int64_t cols, const float *y,
                                const float *t, double *out);

    /* ---- optional fused kernels (NULL: composed from the ops above). A
     * kernel may also decline a call it does not handle (a hidden size too
     * large for one thread block, say) by returning NMZ_ERR_UNSUPPORTED
     * before touching anything; the layer then composes the math. */
    nmz_status (*dense_forward)(const nmz_backend *be, size_t rows, int64_t n_in, int64_t units, const float *x,
                                const float *W, const float *b, float *y);
    nmz_status (*dense_backward)(const nmz_backend *be, size_t rows, int64_t n_in, int64_t units, const float *x,
                                 const float *W, const float *dy, float *dW, float *db, float *dx);
    /* scratch: col and dcol hold C·kh·kw·OH·OW floats, acc F·C·kh·kw doubles, host memory: given to a backend of
     * host memory (the library's own CPU tables only on the paths that use them; NULL otherwise, ABI 18), NULL to a
     * device's */
    nmz_status (*conv_forward)(const nmz_backend *be, const nmz_conv_shape *s, int naive, const float *x,
                               const float *W, const float *b, float *y, float *col);
    nmz_status (*conv_backward)(const nmz_backend *be, const nmz_conv_shape *s, int naive, const float *x,
                                const float *W, const float *dy, float *dW, float *db, float *dx, double *acc,
                                float *col, float *dcol);
    /* z (optional, trace) = pre-activations [B, T, H] */
    nmz_status (*rnn_forward)(const nmz_backend *be, int64_t B, int64_t T, int64_t D, int64_t H, const float *x, const float *h0,
                              const float *Wxh, const float *Whh, const float *b, float *y, float *z);
    /* dh_next: [B, H] work space */
    nmz_status (*rnn_backward)(const nmz_backend *be, int64_t B, int64_t T, int64_t D, int64_t H, const float *x, const float *y,
                               const float *h0, const float *Wxh, const float *Whh, const float *dy, float *dWxh,
                               float *dWhh, float *db, float *dx, float *dh_next, const nmz_seq_record *rec);
    nmz_status (*lstm_forward)(const nmz_backend *be, int64_t B, int64_t T, int64_t D, int64_t H, const float *x, const float *h0,
                               const float *c0, const float *Wx, const float *Wh, const float *b, float *y,
                               float *gates, float *c);
    nmz_status (*lstm_backward)(const nmz_backend *be, int64_t B, int64_t T, int64_t D, int64_t H, const float *x, const float *y,
                                const float *h0, const float *c0, const float *gates, const float *c, const float *Wx,
                                const float *Wh, const float *dy, float *dWx, float *dWh, float *db, float *dx,
                                float *dh_next, float *dc_next, const nmz_seq_record *rec);
    nmz_status (*gru_forward)(const nmz_backend *be, int64_t B, int64_t T, int64_t D, int64_t H, const float *x, const float *h0,
                              const float *Wx, const float *Wh, const float *b, float *y, float *gates);
    nmz_status (*gru_backward)(const nmz_backend *be, int64_t B, int64_t T, int64_t D, int64_t H, const float *x, const float *y,
                               const float *h0, const float *gates, const float *Wx, const float *Wh, const float *dy,
                               float *dWx, float *dWh, float *db, float *dx, float *dh_next,
                               const nmz_seq_record *rec);

    /* ---- ABI 2: give back what the backend keeps between uses:
     * every thread's own state (streams, library handles, scratch buffers,
     * pinned host memory) and, when no tensor holds device memory any more,
     * the device context itself. Called only while no thread computes on the
     * backend; the next op makes what it needs again. NULL = it keeps nothing.
     * *freed: bytes of device memory given back that the backend counted;
     * *held: what tensors still hold. */
    nmz_status (*trim)(const nmz_backend *be, size_t *freed, size_t *held);

    /* ---- ABI 3: optional kernels of pool2d, batchnorm and the last/tmean layers. NULL, or
     * NMZ_ERR_UNSUPPORTED before touching anything: the layer computes on the host (its data moved
     * there and back). */
    /* pool2d on planes of H×W: kh×kw windows, strides sh×sw,
     * OH×OW out; avg 1 = the mean, 0 = the maximum, with its index in the
     * plane (ties to the first, row-major) into arg (in this memory; NULL for the mean) */
    nmz_status (*pool2d_forward)(const nmz_backend *be, int64_t planes, int64_t H, int64_t W, int64_t kh, int64_t kw, int64_t sh, int64_t sw,
                                 int64_t OH, int64_t OW, int avg, const float *x, float *y, int64_t *arg);
    /* dx = ∂L/∂x: the maximum's gradient to its winner, the mean's shared by
     * the window (each input's sum in the order of the outputs) */
    nmz_status (*pool2d_backward)(const nmz_backend *be, int64_t planes, int64_t H, int64_t W, int64_t kh, int64_t kw, int64_t sh, int64_t sw,
                                  int64_t OH, int64_t OW, int avg, const float *dy, const int64_t *arg, float *dx);
    /* batchnorm of x [outer, F, inner] per feature: batch_stats
     * 1 = the batch's mean and biased variance, rmean/rvar moved by momentum
     * (the unbiased variance); 0 = rmean/rvar used. mean, var, rstd [F], xhat
     * and y written */
    nmz_status (*batchnorm_forward)(const nmz_backend *be, size_t outer, int64_t F, size_t inner, int batch_stats,
                                    double momentum, double eps, const float *x, const float *gamma,
                                    const float *beta, float *y, float *xhat, float *mean, float *var, float *rstd,
                                    float *rmean, float *rvar);
    /* dgamma += Σ dy·x̂, dbeta += Σ dy; dx (optional) =; dxhat (optional, trace) = dy·γ */
    nmz_status (*batchnorm_backward)(const nmz_backend *be, size_t outer, int64_t F, size_t inner, int batch_stats,
                                     const float *dy, const float *xhat, const float *rstd, const float *gamma,
                                     float *dgamma, float *dbeta, float *dx, float *dxhat);
    /* [B, T, H] → [B, H]: mean 0 = the last step, 1 = the mean over the steps */
    nmz_status (*steps_forward)(const nmz_backend *be, int64_t B, int64_t T, int64_t H, int mean, const float *x, float *y);
    /* dx = ∂L/∂x [B, T, H] */
    nmz_status (*steps_backward)(const nmz_backend *be, int64_t B, int64_t T, int64_t H, int mean, const float *dy, float *dx);

    /* ---- ABI 4: graphs of a training step. NULL: none. graph_begin records the calling
     * thread's later ops instead of running them, until graph_end makes them a graph (*graph; failure:
     * NULL and NMZ_ERR_UNSUPPORTED, and nothing ran). While recording, the optimizer ops read their
     * step-dependent numbers (the learning rate, Adam's two bias corrections) from a block graph_run
     * fills with scalars [lr, bc1, bc2]; graph_run runs a graph, and the scalars its ops return reach
     * their places at the next sync, as they would have without it. */
    nmz_status (*graph_begin)(const nmz_backend *be);
    nmz_status (*graph_end)(const nmz_backend *be, void **graph);
    nmz_status (*graph_run)(const nmz_backend *be, void *graph, const float *scalars, int n_scalars);
    void (*graph_free)(const nmz_backend *be, void *graph);
    /* A grow-only buffer of at least `floats` floats in the calling thread's state, by slot
     * (0 <= slot < NMZ_WORKSPACE_SLOTS): every layer of one kind puts a buffer it needs only
     * during its backward there, so a stack of blocks holds one set instead of one per block. Valid until
     * the next call for that slot asks for more. NULL (the op or the result): each layer keeps its own.
     * A device backend that has this op also takes dP == NULL in attention_backward: a buffer of its own for
     * the score gradients. */
    float *(*workspace)(const nmz_backend *be, int slot, size_t floats);
    /* Cross-entropy against class ids: ids[r], an integer held in a float, is row r's class;
     * one outside [0, cols) marks a row without one (a padded position: the mask travels with the ids). The
     * same numbers as loss_value, loss_grad and count_correct (mode 1) on the one-hot rows, without a [rows,
     * cols] target in memory, except that a row without a class counts for nothing: the value and the gradient
     * are means over the n rows that have one (counted in this memory; n = 0: 0), and it is never a right
     * answer. NULL (any of the three): the one-hot rows. */
    nmz_status (*ce_ids_value)(const nmz_backend *be, size_t rows, int64_t cols, const float *y, const float *ids,
                               const float *z, double *out);
    nmz_status (*ce_ids_grad)(const nmz_backend *be, size_t rows, int64_t cols, const float *y, const float *ids,
                              float *g);
    nmz_status (*ce_ids_correct)(const nmz_backend *be, size_t rows, int64_t cols, const float *y, const float *ids,
                                 double *out);

    /* ---- ABI 5: a lazy dataset's windows cut in this memory. out [rows,
     * window, inputs] = windows idx[0 … rows) (in this memory; NULL: first, first + 1, …) as the host
     * cuts them, bit for bit: input j of row r of window k is x = its column's value at row starts[k] + r,
     * in double; then (x − off[k])·mul[k] (+ add when add ≠ 0) for mode 1 when scaled, x·mul[k] for mode 2;
     * rounded to float. NULL: the windows are cut on the host and copied batch by batch. */
    nmz_status (*window_rows)(const nmz_backend *be, const nmz_window_src *w, int64_t rows, const int64_t *idx, int64_t first,
                              float *out);

    /* ---- ABI 6: the decoder layers (RMSNorm, rotary attention with shared key/value heads, the gated
     * feed-forward) in this memory. NULL (any of them): those layers compute on the host.
     * rmsnorm_forward: r[row] = 1/√(mean(x²) + eps), xn = x·r, y = g ⊙ xn.
     * rmsnorm_backward: dg += Σ dy ⊙ xn; dx (optional) = r·(g ⊙ dy − xn·(Σ g ⊙ dy ⊙ xn)/D). */
    nmz_status (*rmsnorm_forward)(const nmz_backend *be, size_t rows, int64_t D, double eps, const float *x,
                                  const float *g, float *y, float *xn, float *r);
    nmz_status (*rmsnorm_backward)(const nmz_backend *be, size_t rows, int64_t D, const float *dy, const float *xn,
                                   const float *r, const float *g, float *dx, float *dg);
    /* the rotary turn: row (b, t) of B×T rows, at x + (b·T + t)·ld, holds n heads of d values; in each head the
     * pairs (i, i + d/2) turn by the angle of position p0 + t, from cs [positions][d/2][cos, sin]; sign −1 turns
     * them back */
    nmz_status (*rope_rotate)(const nmz_backend *be, int64_t B, int64_t T, int64_t n, int64_t d, int64_t p0, const float *cs, float *x,
                              size_t ld, int sign);
    /* the gated feed-forward's product: a = act(g) ⊙ u (act: silu, given as NMZ_ACT_SIGMOID, or gelu_tanh);
     * backward: du = da ⊙ act(g), dg = da ⊙ u ⊙ act′(g) */
    nmz_status (*glu_forward)(const nmz_backend *be, nmz_act act, size_t n, const float *g, const float *u, float *a);
    nmz_status (*glu_backward)(const nmz_backend *be, nmz_act act, size_t n, const float *g, const float *u,
                               const float *da, float *dg, float *du);

    /* ---- ABI 7: graphs run without waiting for the host. NULL (any of them): the caller waits as before.
     * keep_begin (queued): the list of kept scalars emptied, with room for n; keep: the scalar queued last for dst
     * goes to the end of that list in this memory instead of reaching dst (also while recording: each run of the
     * graph adds its scalar again); keep_end: waits, then the first n kept scalars into out, in the order kept.
     * step_check (while recording): the scalar queued last for dst (a training step's loss) stays in this
     * memory instead of reaching dst: each run writes it to the next place of a ring of NMZ_STEP_RING, and
     * a value that is not finite stops what the recorded ops would change for good (the optimizer's update,
     * the running statistics) in that run and in every later run, until step_reset. step_reset (queued): the
     * ring's count to 0 and the stop off. step_mark (k-th check since step_reset, its ops queued): marks it;
     * step_wait: waits until the ops of marked check k have run, *value the scalar it checked. At most
     * NMZ_STEP_RING checks may be marked and not yet waited for. sgd_update: sgd_velocity, then w += v, the
     * same numbers; recorded, it reads the learning rate as sgd_velocity does and the stop as above. */
    nmz_status (*keep_begin)(const nmz_backend *be, size_t n);
    nmz_status (*keep)(const nmz_backend *be, double *dst);
    nmz_status (*keep_end)(const nmz_backend *be, double *out, size_t n);
    nmz_status (*step_check)(const nmz_backend *be, double *dst);
    nmz_status (*step_reset)(const nmz_backend *be);
    nmz_status (*step_mark)(const nmz_backend *be, int64_t k);
    nmz_status (*step_wait)(const nmz_backend *be, int64_t k, double *value);
    nmz_status (*sgd_update)(const nmz_backend *be, size_t n, float lr, float mu, int fresh, const float *g, float *v,
                             float *w);

    /* ---- ABI 10: the memory an op takes for itself while it runs (packing buffers, columns), so that a step's
     * memory is known before it runs: op is one of NMZ_SCRATCH_* with its arguments in arg; the buffers it holds
     * at once go to blocks (floats each, at most max of them); returns how many it holds, or -1 when the backend
     * declines the op (the layer's generic ops run instead). NULL: none, and every op runs.
     * scratch_kept: 1 when the buffers stay with the backend for the next ops, by index: blocks[i] is the
     * backend's buffer i, which grows to the largest any op asks of it (a pool that settles at the largest
     * buffer of each rank gives its ranks); a device backend's buffers 0 … NMZ_WORKSPACE_SLOTS − 1 are its
     * workspace slots and NMZ_WORKSPACE_SLOTS its own buffer, as the engine plans them. 0: freed as the op
     * returns. NMZ_SCRATCH_HELD (ABI 11): what the calling thread holds now, by the same index, without
     * allocating anything; 0 when it is not known (then a run's need is counted from nothing). */
    int (*scratch)(const nmz_backend *be, int op, const int64_t *arg, size_t *blocks, int max);
    int scratch_kept;

    /* ---- ABI 11: the memory an allocation of `bytes` takes (a device's allocator gives whole pages, or a share of
     * one to a small allocation), which is what the library counts and plans for each tensor and buffer; NULL:
     * bytes. scratch's blocks are one allocation each. */
    size_t (*allocated)(const nmz_backend *be, size_t bytes);

    /* ---- ABI 12: give back the per-thread states no thread holds (their threads ended; the next threads would
     * take them again): their streams, library handles and buffers. Other threads may compute meanwhile; a state
     * is not taken while it goes. Returns how many went. NULL: the backend keeps none. */
    int (*trim_unheld)(const nmz_backend *be);

    /* ---- ABI 13: the calling thread is done with the device for now: its per-thread state goes back to the pool,
     * where another thread takes it or trim_unheld gives it back; with give_back its buffers go at once. The
     * thread's next op takes a state again. NULL: the backend keeps none. */
    void (*thread_release)(const nmz_backend *be, int give_back);

    /* ---- ABI 15: what the device's allocations leave free, whatever the cap (0: the backend's default), which
     * its info reports as mem_reserve; and its info's mem_uncounted, mem_uncounted_peak. NULL: none. */
    nmz_status (*memory_reserve)(const nmz_backend *be, size_t bytes);
};
#define NMZ_WORKSPACE_SLOTS 8
/* scratch's ops and their arguments */
enum {
    NMZ_SCRATCH_GEMM,           /* flags, M, N, K, lda, ldb, ldc */
    NMZ_SCRATCH_DENSE_FORWARD,  /* rows, n_in, units */
    NMZ_SCRATCH_CONV_FORWARD,   /* nmz_conv_shape's B, C, H, W, F, kh, kw, stride, pad, OH, OW, then naive */
    NMZ_SCRATCH_CONV_BACKWARD,  /* the same, then 1 when dx is computed */
    NMZ_SCRATCH_LSTM_FORWARD,   /* B, T, D, H */
    NMZ_SCRATCH_LSTM_BACKWARD,  /* B, T, D, H, then 1 when dx is computed */
    NMZ_SCRATCH_HELD,           /* none (ABI 11) */
    NMZ_SCRATCH_GRU_FORWARD,    /* B, T, D, H */
    NMZ_SCRATCH_GRU_BACKWARD,   /* B, T, D, H, then 1 when dx is computed */
    NMZ_SCRATCH_RNN_FORWARD,    /* B, T, D, H */
    NMZ_SCRATCH_RNN_BACKWARD,   /* B, T, D, H, then 1 when dx is computed */
    NMZ_SCRATCH_LOSS,           /* rows, cols: the loss and its gradient on the backend */
    NMZ_SCRATCH_ATTENTION_FORWARD, /* B, H, G, T, Tk, d (nmz_attn_dims) */
    NMZ_SCRATCH_ATTENTION_BACKWARD /* the same */
};
#define NMZ_STEP_RING 64

/* Add a backend to the registry (selectable by name with
 * nmz_backend_select). `be` must stay valid for the life of the program.
 * The built-in backends are always registered. */
nmz_status nmz_backend_register(const nmz_backend *be);
/* The backend that nets compute on (the selected one, CPU by default). */
const nmz_backend *nmz_backend_current(void);
/* For backend code: record the message nmz_last_error() returns and give
 * back s (e.g. return nmz_backend_error(NMZ_ERR_NOMEM, "...") from alloc). */
nmz_status nmz_backend_error(nmz_status s, const char *fmt, ...)
#if defined(__GNUC__)
    __attribute__((format(printf, 2, 3)))
#endif
    ;

#ifdef __cplusplus
}
#endif

#endif /* NEUROMZ_BACKEND_H */
