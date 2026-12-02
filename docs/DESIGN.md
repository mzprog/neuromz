# NeuroMZ v2 — Design

NeuroMZ v2 is an **educational** neural-network engine in C11. Its job is to be
*correct and inspectable* first, fast second. A beginner can build and train a
network with one command; an advanced student can configure every layer and
training knob; and after (or during) training the engine can expose every
intermediate value — `z`, `a`, `δ`, gradients, weight updates — so the math
can be printed now and visualised later.

Status of this document: written before implementation, then corrected where
the implementation taught us something (see the git history of this file).
Phase 1 (dense networks) added decisions 27–33; phase 2 (CNN, Adam,
normalization, MNIST) added decisions 34–50; phase 3 (text, Embedding,
RNN, generation) added decisions 51–70; phase 4 (LSTM, GRU, orthogonal
init, gate traces, gradient-survival comparison, Arabic prose) added
decisions 71–90; phase 5 (a decoder-only Transformer, AdamW, warm-up,
the blocked matrix product, the KV cache, attention traces) added
decisions 91–110. Release 2.1 (device backends: the backend layer, the
CPU and CUDA backends, devices in the program) added §11 and decisions
127–157. Release 2.2 (threads, models described in words in the library,
the program's remote mode; the server and the protocol have their own
design documents) added §11.8 and decisions 158–165; the program's remote
mode over the NeuroMZ protocol added decisions 166–168 (whose records call
it "protocol 2": the HTTP stage of early development before it never
counts as a protocol version, so it is protocol 1). The release numbers in
this document (2.0.0 to 2.3.0) name development snapshots: their tags and
releases were withdrawn, nothing is released until the owner says so, and
development continues on the branch `2.0.0-dev` (decisions 169–173 and
180). Phase 6 (the first public release) added decisions 111–126, and the
work since release 2.2 decisions 174–219; the index at the start of §10
lists every group of decisions.

---

## 1. Directory layout

```
include/
  neuromz.h            public API (everything a library user needs)
  neuromz_layer.h      layer-author API (vtable, params, trace emit, byte I/O)
  neuromz_backend.h    backend-author API (the table of ops, tensor pointers)
src/                   libneuromz — platform-independent C11, libc + libm (and
                       the system's threads outside Windows, decision 158);
                       in directories by what they do (decision 219)
  internal.h           private declarations shared by every directory
  core/
    error.c            status strings, thread-local last-error message
    tensor.c           contiguous float tensor
    rng.c              PCG32 PRNG (seedable, reproducible everywhere)
    net.c              nmz_net: layer stack, forward/backward, optimizer step
    train.c            epochs, shuffling, mini-batches, stop rule, evaluation
    loss.c             MSE, softmax+cross-entropy
    loss_heads.c       the losses for forecasting (decisions 190-195)
    normalize.c        input normalization, LR schedules, optimizer/schedule names
    predict.c          the outputs of many samples, permutation importance
    trace.c            trace events, recorder, JSON-lines export
    gradcheck.c        numerical gradient check (public: it is a teaching tool)
    build_id.c         nmz_build_id (decision 209)
  layers/
    activation.c       activation functions + derivatives, Activation layer
    dense.c            Dense (fully connected) layer
    conv2d.c           Conv2D (im2col by default, naive loops as reference)
    pool2d.c           pooling with any window and stride, max or average
    batchnorm.c        batch normalisation
    shape_layers.c     MaxPool2D, Flatten, Dropout
    residual.c         res(...): y = x + f(x), a composite layer
    time_layers.c      last, tmean: one vector per sequence
    recurrent.c        Embedding, RNN (time loop + BPTT inside the layer),
                       orthogonal init and helpers shared with lstm.c/gru.c
    lstm.c             LSTM (gates i f g o, cell state c, BPTT along h and c)
    gru.c              GRU (Cho et al. 2014: gates z r, candidate h~)
    attention.c        causal multi-head self-attention (+ KV cache)
    posenc.c           position encoding (learned or sinusoidal)
    layernorm.c        LayerNorm
    ffn.c              the position-wise feed-forward layer
    transformer.c      the pre-LN block (composite layer), tied output
    transformer_parts.h  private to the four files above
  backends/
    backend.c          backend registry and selection; device copies of
                       tensors (§11)
    cpu/backend_cpu.c  the CPU backend: the ops (the reference loops) and the
                       "cpu-generic" table without fused kernels
    cpu/matmul.c       C = A·B, cache-blocked with a register tile, the
                       naive reference, optional OpenMP (-DNMZ_OPENMP=ON)
    cpu_fast/          the fast CPU kernels (decisions 208, 213, 217): the
                       GEMM, its AVX2 + FMA micro-kernel, cpu_fast_ops.h
                       (element-wise kernels, portable C and AVX2 builds)
    cuda/backend_cuda.cu  the CUDA backend (cuBLAS, cuDNN, kernels; §11.7)
  io/
    nmz.c              portable .nmz save/load, CRC32, byte writer/reader
    table.c            tables: columns, datasets made from them, windows
    csv.c, nmzd.c      a table from a CSV; .nmzd read and written (§7.1)
    table_internal.h   private to the three table files
    dataset.c          dataset type, CSV loader, IDX (MNIST) and CIFAR-10
                       loaders
    safetensors.c      Hugging Face .safetensors files
    gpt2.c             import a GPT-2 checkpoint (decision 176)
  text/
    text.c             UTF-8 decoding, code-point vocabularies, text datasets
    bpe.c              byte-level BPE (+ unicode_tables.h, data)
    generate.c         sampling text: temperature, top-k, top-p, stops,
                       seeded PCG32, batches of rows; Transformers: KV cache,
                       context window, sliding
  model/
    model.c            `new`: a net built and explained from words (§8)
    spec.c             the layer grammar
    presets.c          the presets (`new --preset`)
    train_opts.c       the training options and their description
    defaults.c         "quick mode" defaults and the reasons for them
    model_internal.h   private to the model files
  platform/platform.c  the portability layer (decision 173)
tests/                 test_*.c (unit, gradient checks, convergence, I/O),
                       data/*.nmz (model files of earlier phases), package/
                       (a find_package consumer); all run under sanitizers
examples/              xor.csv, xor_and.csv, iris.csv (+ 120/30 train/test
                       split), names_en.txt, names_ar.txt, DATASETS.md,
                       api_xor.c, api_mnist.c (CTest regressions),
                       bench_conv.c, bench_matmul.c, bench_device.c
bench/                 bench_cpu.c, run.sh, torch_bench.py (the CPU kernels
                       against PyTorch, decision 208), bench_gpu.c (training
                       steps on the GPU, decisions 210–212)
scripts/get_mnist.*    downloads MNIST into data/ (gitignored), verifies
                       MD5 + SHA-256 (.sh: Unix-like systems, .ps1: Windows)
scripts/get_cifar10.*  downloads CIFAR-10 (binary version) into data/,
                       verifies MD5 + SHA-256 (decision 177)
scripts/get_text.*     downloads Alice (Gutenberg #11) and Kalila wa-Dimna
                       (Arabic Wikisource, fixed revisions) into data/,
                       verifies SHA-256 of every download and of the result;
                       strip_wikitext.awk removes markup (ported in .ps1)
scripts/linux-check.sh the local Linux check of the four repositories side
                       by side: GCC and Clang, Release and ASan + UBSan,
                       every suite (decision 180)
cmake/                 neuromzConfig.cmake.in (find_package support)
docs/DESIGN.md         this file
legacy/                v1 sources (2017–2020), unchanged, tag `v1-legacy`
CMakeLists.txt         library, tests, examples, benchmarks; test, sanitize,
                       bench, data, data-text, data-cifar10 targets;
                       install + package config
```

The `neuromz` program is its own repository since v2.0.0,
[neuromz-cli](https://github.com/mzprog/neuromz-cli) (`src/` there; it
was `cli/` here, and its history came along — decision 121). It uses only
the public headers. Build trees are CMake's (`build/` by convention, the
sanitizer tree `build-san/`); `-DNMZ_OPENMP=ON` builds with OpenMP.

The library never touches the terminal, never prints, and never calls
`exit()`/`abort()`. Only `src/platform/platform.c` includes operating-system
headers (decision 173): it opens UTF-8 file names on Windows (decision
113), holds the backend registry's lock (an SRW lock, or a pthread mutex
elsewhere; decision 158), loads the CUDA libraries at run time and seeks
in files past 2 GiB. The CLI is the only place allowed to do the rest.

---

## 2. Core data model

### 2.1 Tensor

```c
#define NMZ_MAX_RANK 4
typedef struct nmz_tensor {
    int    rank;                 /* 0..4                                  */
    int    shape[NMZ_MAX_RANK];  /* shape[0] is the batch dim when batched */
    size_t size;                 /* product of shape                      */
    size_t capacity;             /* allocated floats (>= size)            */
    float *data;                 /* contiguous, row-major (C order)       */
    struct nmz_tensor_dev *dev;  /* device copy (2.1, §11.3), or NULL     */
} nmz_tensor;
```

* One dtype: `float` (32-bit). Integer token ids for future embedding layers
  are stored as floats; they are exact up to 2^24 = 16.7M, far beyond any
  vocabulary this project will use.
* Row-major and **batch-first**: Dense uses `[B, F]`, sequence layers will use
  `[B, T, F]`, convolution `[B, C, H, W]`. Rank 4 covers all planned layers.
* `nmz_tensor_reshape` re-uses the allocation when it is large enough, so the
  per-layer activation buffers are allocated once and re-used every batch.

### 2.2 Network handle (no globals)

```c
typedef struct nmz_net nmz_net;   /* opaque */
```

An `nmz_net` owns: the per-sample input shape, a stack of layers, one
activation tensor per layer boundary (`acts[0]` = input copy, `acts[i+1]` =
output of layer `i`), one gradient tensor per boundary (`dacts[i]` =
∂L/∂acts[i]), the loss kind (and, for huber, gaussian_nll and heads, its
heads: decision 190), the PRNG, optimizer state (one velocity tensor per
parameter), the stored training configuration, optional class names, the
trace callback, and a step counter. Any number of networks can coexist; the
library has no mutable global state except the thread-local error message
and a few process-wide settings: the selected backend (decision 132), the
CPU kernels (208), the GPU driver (210), CUDA graphs on or off (211) and
the thread count (214). The first three can also be set per thread
(decisions 158, 208, 210).

### 2.3 Layer interface (vtable)

```c
typedef struct nmz_param { const char *name; nmz_tensor *value; nmz_tensor *grad; } nmz_param;

typedef struct nmz_layer_ops {
    const char *type;                                  /* "dense", "activation", ... */
    /* shape inference + allocation, from the per-sample input shape */
    nmz_status (*setup)(nmz_layer *, int in_rank, const int *in_shape,
                        int *out_rank, int *out_shape);
    /* (re)initialise parameters; `next` lets AUTO init look ahead       */
    nmz_status (*init_params)(nmz_layer *, nmz_rng *, const nmz_layer *next);
    nmz_status (*forward)(nmz_layer *, const nmz_tensor *x, nmz_tensor *y,
                          const nmz_ctx *);
    /* dy = ∂L/∂y in; ADDS into param grads; writes dx = ∂L/∂x (dx may be NULL) */
    nmz_status (*backward)(nmz_layer *, const nmz_tensor *x, const nmz_tensor *y,
                           const nmz_tensor *dy, nmz_tensor *dx, const nmz_ctx *);
    int        (*param_count)(const nmz_layer *);
    nmz_param  (*param)(nmz_layer *, int i);           /* value + grad pair   */
    nmz_status (*save_config)(const nmz_layer *, nmz_writer *);
    nmz_status (*load_config)(nmz_layer **out, nmz_reader *);
    void       (*describe)(const nmz_layer *, char *buf, size_t n);
    void       (*destroy)(nmz_layer *);
    /* optional (phase 3): carried recurrent state, and NMZ_LAYER_* flags */
    nmz_tensor *(*state)(nmz_layer *);
    unsigned   flags;                            /* NMZ_LAYER_DISCRETE_INPUT */
} nmz_layer_ops;

struct nmz_layer {
    const nmz_layer_ops *ops;
    void *self;                                   /* layer-private state */
    int in_rank,  in_shape[NMZ_MAX_RANK];         /* per-sample shapes   */
    int out_rank, out_shape[NMZ_MAX_RANK];
};
```

The engine only ever talks to layers through this table. Adding Conv, RNN,
Embedding or Attention means writing one new `.c` file with an `ops` table and
adding one line to the layer registry (used by the file loader to map a type
name to its `load_config`). Nothing in `net.c` or `train.c` changes.

"params" and "grads" are exposed together as `nmz_param` pairs so a value can
never be paired with the wrong gradient; the optimizer, the saver, the
gradient checker and the trace all iterate over the same list.

Release 2.1 appended three things for device backends (§11): the field
`nmz_ctx.backend` (where to compute), the flag `NMZ_LAYER_BACKEND` (the
layer computes through it) and the optional entry `buffers` (the layer's
caches, so their device memory can be given back).

---

## 3. Sequences: embeddings, RNN and BPTT (implemented in phase 3)

What was planned before phase 3 held up; this is what exists now.

* **The layer owns its time loop.** The RNN layer receives `[B, T, D]` and
  returns all hidden states `[B, T, H]`. Its forward pass loops over `t`
  and keeps what backward needs (the h_t are its output; the initial state
  h₀ in its private cache). Its backward pass walks `t = T−1 … 0`
  (backpropagation through time) and **adds** into the shared weight
  gradients. The engine sees one forward and one backward call.
* **Any-length time dimension.** A per-sample shape may start with
  `NMZ_ANY_LENGTH` (0): text nets are created with input `[T]` and accept
  `[B, T]` batches for any T — 64 in training, 1 per step when generating.
  Every layer computes from the actual tensor shapes; the engine replaces
  the 0 by the batch's T when it shapes the activation buffers; sizes such
  as `nmz_net_output_size` are per time step.
* **Gradient accumulation convention** (engine zeroes, layers add) is what
  makes the shared RNN weights work with no special case.
* **Carried state (truncated BPTT)** uses two optional vtable fields that
  were appended to `nmz_layer_ops` (old layer tables set them to `NULL, 0`):
  `state(l)` returns the tensor the layer carries between forward passes
  (the RNN's last h, `[B, H]`; empty = start from zeros), and `flags`.
  `nmz_ctx.carry` tells the layer to start from / update that state. The
  engine resets it (`nmz_net_reset_state`) at every epoch start and around
  evaluation and generation; gradcheck snapshots and restores it before
  every pass, so the carried state is a constant input like x. The gradient
  that would flow into the carried state is dropped — that is the
  truncation, with window = `seq_len` (k1 = k2 in the usual notation). No
  `detach_state` entry was needed: state is copied values, never a graph.
* **Embedding** takes `[B, T]` token ids (floats, exact < 2^24), returns
  `[B, T, D]`, has `NMZ_LAYER_DISCRETE_INPUT` (no input gradient; gradcheck
  does not perturb ids) and writes only the gradient rows of tokens that
  occur. The optimizer still updates the full matrix (decision 59).
* **The per-step output head needed no wrapper:** Dense acts on the last
  dimension and softmax + cross-entropy work on rows, so
  `rnn → dense(V) → softmax` on `[B, T, H]` is a "time-distributed" head
  with B·T rows. The loss is the mean over all B·T next-character
  predictions (nats per character); perplexity = e^loss.
* **Trace events carry `time_step`:** the RNN emits one summary event per
  pass (`time_step` = −1: x, h₀, W_xh, W_hh, b, all h) and one event per
  step (x_t, h_prev, z_t, h_t forward; dL/dh_out, dL/dh_next, dL/dh, dL/dz,
  dL/dh_prev backward), so the CLI can draw the unrolled network.
* **Attention / residual connections** stay composite layers inside the
  sequential stack: the Transformer block (§3.2) and, for any other net,
  `res(...)` (decisions 184–185).

### 3.1 LSTM and GRU (implemented in phase 4, no engine change)

The plan written before phase 4 (an `lstm.c` with an ops table and one
registry line) held; this is what exists.

| piece | LSTM (`lstm.c`) | GRU (`gru.c`) |
|---|---|---|
| shapes | `[T, D]` → `[T, H]`, like the RNN | same |
| parameters | `W_x` `[D, 4H]`, `W_h` `[H, 4H]`, `b` `[4H]`, gates side by side in the order i, f, g, o | `W_x` `[D, 3H]`, `W_h` `[H, 3H]`, `b` `[3H]`, order z, r, h~ |
| forward | `a = x_t·W_x + h_{t−1}·W_h + b`; i, f, o = σ, g = tanh; `c_t = f⊙c_{t−1} + i⊙g`; `h_t = o⊙tanh(c_t)`; the gates and c are cached | z, r = σ(…); `h~ = tanh(x_t·W_xh~ + (r⊙h_{t−1})·W_hh~ + b_h~)`; `h_t = z⊙h_{t−1} + (1−z)⊙h~` (decision 73) |
| backward | BPTT inside the layer carrying ∂L/∂h and ∂L/∂c; `∂L/∂c_{t−1} = ∂L/∂c_t ⊙ f` | carrying ∂L/∂h; the direct part `∂L/∂h_t ⊙ z` is traced separately |
| init | forget-gate bias = 1 (configurable); AUTO = each H×H gate block of `W_h` orthogonal, `W_x` Glorot | AUTO = orthogonal blocks, Glorot `W_x`, biases 0 |
| carried state | one `[B, 2H]` tensor, h \| c side by side | `[B, H]` |
| trace | per step `x_t h_prev c_prev i f g o c_t h_t`; summary `x h0 c0 W_x W_h b gates c h` | per step `x_t h_prev z r h~ h_t`; summary `x h0 W_x W_h b gates h` |
| file | config: units, init, resolved init, f32 forget bias | units, init, resolved init |

What did **not** change: `net.c`, `train.c` and `gradcheck.c`. Any-length
time, carry/reset/state, gradcheck's snapshot of the carried state,
clipping, validation, early stopping, the vocabulary and generation were
written against the vtable in phase 3 and work for the new layers as they
are. Stacking (`lstm:64 dropout:0.2 lstm:64`) needed nothing either: a
recurrent layer's output `[T, H]` is a valid input for the next one, and
Dropout is element-wise. Two things outside the layer files did change:

* `NMZ_TRACE_MAX_ITEMS` went from 8 to 12 — one LSTM step has nine values
  to show. It is a capacity constant of the event struct, not engine
  logic.
* Batched generation (decision 80) removes finished rows from every
  layer's carried state. It relies on the contract that a state tensor has
  one row per stream (`[B, …]`), which all three recurrent layers follow;
  it does not need to know what the row contains.

### 3.2 The Transformer (implemented in phase 5)

A decoder-only, GPT-style character model is a stack the engine already
knows how to run:

```
embedding → posenc → block → block → … → layernorm → tied_output (or dense) → softmax
```

| layer | shapes | parameters | what it does |
|---|---|---|---|
| `posenc` | `[T, D]` → `[T, D]` | learned: `P [max_len, D]`; sinusoidal: none | `y_t = x_t + P[offset + t]`; `max_len` is the context window |
| `layernorm` | any → same | `g`, `b` `[D]` | per row: `(x − μ)/√(σ² + ε) ⊙ g + b` |
| `attention` | `[T, D]` → `[T, D]` | `W_qkv [D, 3E]`, `b_qkv`, `W_o [E, D]`, `b_o` | causal multi-head self-attention, E = heads × head_dim |
| `ffn` | `[T, D]` → `[T, D]` | `W1 [D, F]`, `b1`, `W2 [F, D]`, `b2` | `act(x·W1 + b1)·W2 + b2`, act = gelu or relu |
| `block` | `[T, D]` → `[T, D]` | the 12 of its parts, named `ln1.g`, `attn.W_qkv`, … | `h = x + drop(attn(LN1(x)))`, `y = h + drop(ffn(LN2(h)))` |
| `tied_output` | `[T, D]` → `[T, V]` | `b [V]` (+ the embedding's `W`, shared) | `z = x·Eᵀ + b` |

**The block is a composite layer** (decision 6 had planned residual wiring
this way): it owns four ordinary layers (`layernorm`, `attention`,
`layernorm`, `ffn`), calls them through their ops tables with its own
buffers, adds the residual connections and exposes their parameters under
prefixed names. Each part is also a layer of its own, so each has its own
gradient check, and the CLI can build an attention or feed-forward layer
alone. Trace events of the parts reach the net's callback with `detail` set
to their role (`ln1`, `attn`, `ln2`, `ffn`); the block adds its own event
with the residual stream (`x`, `attn_out`, `h`, `ffn_out`, `y`).

**What changed outside the new layer files**, each the smallest change that
does the job:

* One optional vtable field, `bind(layer, layers, n, index)`, called when
  the net is built (and after loading). Weight tying needs one layer to use
  another layer's parameter; `setup` only sees shapes and `init_params`
  only the next layer. The tied output finds the nearest embedding before
  it and keeps pointers to its `W` and gradient. The engine's rule "zero
  every gradient, then layers add" makes the shared gradient right with no
  special case: the output adds `∂L/∂zᵀ·x` and the embedding adds its rows.
* One layer flag, `NMZ_LAYER_NO_DECAY` (position tables), and AdamW in the
  optimizer (decision 94).
* A per-batch learning rate in the training loop (decision 95); per-epoch
  schedules are unchanged.
* `nmz_net_activation_grad` (∂L/∂ of any layer's output), a read-only
  accessor like `nmz_net_activation`.
* Gradcheck's kink detector also looks at the ReLU inside a feed-forward
  layer (decision 45 extended).

`net.c`'s forward/backward loops, the dataset/batching code, early
stopping, clipping, the file format's structure and the trace mechanism did
not change. The KV cache is the carried state of phase 3 (decision 98).

### 3.3 Time series and convolutions (decisions 181–189)

| layer | shapes | parameters | what it does |
|---|---|---|---|
| `pool2d` | `[C, H, W]` → `[C, OH, OW]` | none | max or average over kh × kw windows, strides sh × sw; `OH = (H − kh)/sh + 1` |
| `batchnorm` | any of `[F]`, `[T, F]`, `[C, H, W]` → same | `gamma`, `beta` `[F]` (running mean and variance in the config) | `y = γ ⊙ (x − μ)/√(σ² + ε) + β`, μ and σ² of the batch in training, the running ones in evaluation |
| `residual` | x → x's shape | its parts', named `f0.W`, `f1.b`, … | `y = x + f(x)`, f = its parts in order |
| `last_step` | `[T, H]` → `[H]` | none | `y = x_{T−1}` |
| `time_mean` | `[T, H]` → `[H]` | none | `y = (1/T) Σ_t x_t` |

Numbers in sequence (`new 500x4 lstm:64 last 1`): the net's input is
`[T, F]` with a fixed T, the recurrent layers read it as they read
embeddings (their `W_x` is the learned input projection), a Transformer
starts with `proj:D` (a dense layer on the last dimension, which dense
already was), and `last` or `tmean` turns the steps into one vector for a
dense head. Such a net is not a "sequence net" in the sense of §3 (its T is
not `NMZ_ANY_LENGTH`): `predict`, CSV data (a row holds the T·F numbers
step by step, x₀'s F values first, then the targets) and `--normalize`
(per feature, over every step) work as for any fixed-size input; text
models, generation and the KV cache are untouched.

All five layers were host code at first (decision 189; decision 204 gave
pool2d, batchnorm, last and tmean device kernels and `res` the device): on a
device the engine brings their data to the host for each call (the path of
§2.3 that every layer without the flag takes), so they run everywhere.

## 4. Trace system

Goal: show every number the math produces, at near-zero cost when unused.

### 4.1 Mechanism

```c
typedef void (*nmz_trace_fn)(const nmz_trace_event *ev, void *user);
void nmz_net_set_trace(nmz_net *, nmz_trace_fn fn, void *user);  /* NULL = off */
```

Every layer gets an `nmz_ctx` holding the callback pointer. When it is `NULL`
(the default) the only cost is one pointer comparison per layer per pass: no
allocation, no copying, no formatting. When it is set, layers fill a small
stack-allocated event that *points at* their existing tensors and call the
callback synchronously. Pointers are valid only during the callback.

`nmz_trace_recorder` is a ready-made callback that deep-copies events so they
can be inspected later (e.g. by a GUI). `nmz_trace_event_write_json` writes one
event as one JSON line, so a run can be streamed to a `.jsonl` file. The
JSON keys follow the struct (the counts are the arrays' lengths), except
`layer_type`, which is written as `"type"`.

### 4.2 Event format

```c
typedef enum { NMZ_TRACE_FORWARD, NMZ_TRACE_LOSS, NMZ_TRACE_BACKWARD,
               NMZ_TRACE_UPDATE } nmz_trace_phase;
typedef struct { const char *name; const nmz_tensor *t; } nmz_trace_item;
typedef struct nmz_trace_event {
    nmz_trace_phase phase;
    long        step;        /* backward-pass counter of the net (1, 2, ...) */
    int         layer;       /* layer index, -1 for the loss               */
    int         time_step;   /* -1 unless a sequence layer emits per step   */
    const char *layer_type;  /* "dense", "activation", "loss", ...         */
    const char *detail;      /* "sigmoid", "mse", "softmax+cross_entropy",
                                "W"/"b" for updates, ...                   */
    int         n_scalars;   /* named numbers: "L" for loss events,         */
    nmz_trace_scalar scalars[NMZ_TRACE_MAX_SCALARS]; /* 8; "lr", "momentum"
                                                        for update events */
    int         n_items;
    nmz_trace_item items[NMZ_TRACE_MAX_ITEMS];
} nmz_trace_event;
```

Item names are a fixed, documented vocabulary (tensors are `[B, …]`):

| Event | items |
|---|---|
| dense forward | `x` (input a⁽ˡ⁻¹⁾), `W`, `b`, `z` |
| activation forward | `z`, `a` |
| loss | `y` (prediction), `t` (target); scalar `L` |
| loss backward | `dL/dy` — or, fused softmax+CE, `dL/dz` (= p − t) |
| activation backward | `dL/da`, `f'(z)` (omitted for softmax), `dL/dz` |
| dense backward | `dL/dz` (= δ), `x`, `dL/dW`, `dL/db`, `dL/dx` |
| normalize forward (layer −1) | `x` (raw), `offset`, `scale` (per group), `x_norm`; `detail` = minmax/zscore |
| conv2d forward | `x`, `W` [F,C,KH,KW], `b`, `z`; scalars `stride`, `pad` |
| conv2d backward | `dL/dz`, `x`, `W`, `dL/dW`, `dL/db`, `dL/dx` |
| maxpool2d forward | `x`, `y`, `argmax` (winner's flat index iy·W+ix per output); scalars `size`, `stride` |
| maxpool2d backward | `dL/dy`, `argmax`, `dL/dx` |
| flatten | forward `x`, `y`; backward `dL/dy`, `dL/dx` |
| embedding | forward `ids`, `W` [V,D], `e`; backward `dL/de`, `ids`, `dL/dW` (only rows of occurring tokens non-zero) |
| rnn (time_step −1) | forward `x`, `h0`, `W_xh`, `W_hh`, `b`, `h` (all steps); backward `dL/dW_xh`, `dL/dW_hh`, `dL/db`, `W_hh`, `dL/dx`; scalar `steps` |
| rnn (time_step t) | forward `x_t`, `h_prev`, `z_t`, `h_t`; backward `dL/dh_out` (from the layer above at t), `dL/dh_next` (from step t+1), `dL/dh` (their sum), `dL/dz` (after tanh′), `dL/dh_prev` (sent to t−1) |
| lstm (time_step −1) | forward `x`, `h0`, `c0`, `W_x`, `W_h`, `b`, `gates` ([B,T,4H] after σ/tanh, order i f g o), `c`, `h`; scalars `steps`, `forget_bias`; backward `dL/dW_x`, `dL/dW_h`, `dL/db`, `W_h`, `dL/dx` |
| lstm (time_step t) | forward `x_t`, `h_prev`, `c_prev`, `i`, `f`, `g`, `o`, `c_t`, `h_t`; backward `dL/dh_out`, `dL/dh_next`, `dL/dh`, `dL/dc_next` (from step t+1, already × f_{t+1}), `dL/dc`, `dL/da` ([B,4H], the gate inputs), `dL/dh_prev`, `dL/dc_prev` (= dL/dc ⊙ f) |
| gru (time_step −1) | forward `x`, `h0`, `W_x`, `W_h`, `b`, `gates` ([B,T,3H], order z r h~), `h`; backward as lstm |
| gru (time_step t) | forward `x_t`, `h_prev`, `z`, `r`, `h~`, `h_t`; backward `dL/dh_out`, `dL/dh_next`, `dL/dh`, `dL/da` ([B,3H]), `dL/dh_direct` (= dL/dh ⊙ z, the direct path), `dL/dh_prev` |
| posenc | forward `x`, `P` (the rows used, `[T, D]`), `y`; scalars `offset`, `max_len`; `detail` = learned / sinusoidal; backward `dL/dy`, `dL/dP`, `dL/dx` |
| layernorm | forward `x`, `mean`, `rstd` (1/√(σ²+ε), per row), `x_hat`, `g`, `b`, `y`; scalar `epsilon`; backward `dL/dy`, `dL/dx_hat`, `dL/dg`, `dL/db`, `dL/dx` |
| attention | forward `x`, `W_qkv`, `q` `[B,T,E]`, `k`, `v` `[B,Tk,E]` (Tk = cached + new positions), `scores` `[B,H,T,Tk]` (q·k/√d; 0 where masked), `weights` (softmax; 0 where masked), `context` `[B,T,E]`, `W_o`, `y`; scalars `heads`, `head_dim`, `past`; backward `dL/dy`, `dL/dcontext`, `dL/dscores`, `dL/dq`, `dL/dk`, `dL/dv`, `dL/dx` |
| ffn | forward `x`, `W1`, `z`, `a`, `W2`, `y`; backward `dL/dy`, `dL/da`, then `dL/dz`, `dL/dx` |
| block | forward `x`, `attn_out` (after dropout: what is added), `h`, `ffn_out`, `y`; scalar `dropout`; backward `dL/dy`, `dL/dh`, `dL/dx`. Its parts emit their own events with `detail` = `ln1`/`attn`/`ln2`/`ffn` |
| tied_output | forward `x`, `W` (the embedding's matrix), `b`, `z`; scalar `embedding_layer`; backward `dL/dz`, `dL/dW` (the shared gradient so far), `dL/dx` |
| clip (update phase, layer −1) | scalars `norm` (before), `max_norm`, `scale`; `detail` = clipped / unchanged |
| dropout | forward `x`, `y`, `mask` (training only); backward `dL/dy`, `dL/dx`, `mask`; scalars `rate`, `training` |
| pool2d | forward `x`, `y`, `argmax` (max only); backward `dL/dy`, `dL/dx`, `argmax` (max only); scalars `kh`, `kw`, `stride_h`, `stride_w`; `detail` = max / avg |
| batchnorm | forward `x`, `mean`, `var` (the batch's, or the running ones used), `x_hat`, `gamma`, `beta`, `y`, `running_mean`, `running_var` (after the update); scalars `momentum`, `epsilon`, `batch_stats` (1 = the batch's statistics), `count` (values per feature); backward `dL/dy`, `dL/dx_hat`, `dL/dgamma`, `dL/dbeta`, `dL/dx`; `detail` = batch / running |
| residual | forward `x`, `f(x)`, `y`; scalar `parts`; backward `dL/dy`, `dL/dx_f` (∂L/∂x through f), `dL/dx` (= dL/dy + dL/dx_f). Its parts emit their own events with `detail` = `f<i>`, or `f<i>.<their detail>` (`f1.relu`; nested: `f2.f0`) |
| last_step, time_mean | forward `x`, `y`; backward `dL/dy`, `dL/dx`; scalar `steps` |
| update, SGD (per param) | `value` (before), `grad`, `velocity_prev`, `delta` (= new velocity); scalars `lr`, `momentum`; `detail` = param name |
| update, Adam (per param) | `value` (before), `grad`, `m`, `v` (new moments), `m_hat`, `v_hat`, `delta`; scalars `lr`, `beta1`, `beta2`, `epsilon`, `t`; AdamW adds `weight_decay` (the λ applied to that parameter, 0 when excluded) |

The CLI's `trace`/`step` commands turn these into tables with formulas, e.g.
`z_j = Σ_i x_i·W_ij + b_j`. A future GUI consumes the same events (live via the
callback, or offline via the JSON lines).

---

## 5. Public API (summary)

All names use the `nmz_` / `NMZ_` prefix. The full header is
`include/neuromz.h`; this is the shape of it.

```c
/* errors */      nmz_status; nmz_status_str(); nmz_last_error();
/* tensors */     nmz_tensor_init/reshape/copy/zero/free
/* rng */         nmz_rng_seed/u32/below/uniform/normal
/* names */       nmz_act_name/nmz_act_parse, nmz_init_*, nmz_loss_*
/* build */       nmz_net_create(&net, rank, shape, seed); nmz_net_free(net);
                  nmz_layer_conv2d(F, kh, kw, stride, pad|NMZ_PAD_SAME, init)
                  nmz_layer_maxpool2d(size, stride); nmz_layer_flatten();
                  nmz_layer_dropout(rate); nmz_layer_conv2d_set_algo(l, algo)
                  nmz_layer_embedding(V, D, init); nmz_layer_rnn(H, init)
                  nmz_layer_lstm(H, init, forget_bias); nmz_layer_gru(H, init)
                  (NMZ_INIT_ORTHOGONAL: recurrent layers only; AUTO = it)
                  nmz_layer_posenc(LEARNED|SINUSOIDAL, max_len); nmz_layer_layernorm()
                  nmz_layer_attention(heads, head_dim); nmz_layer_ffn(F, act)
                  nmz_layer_block(heads, head_dim, F, act, dropout)
                  nmz_layer_tied_output(V); nmz_layer_has_attention
                  nmz_layer_pool2d(MAX|AVG, kh, kw, sh, sw); nmz_pool_name
                  nmz_layer_batchnorm(momentum, eps); nmz_layer_batchnorm_stats
                  nmz_layer_residual(n, layers); nmz_layer_residual_count/part
                  nmz_layer_last_step(); nmz_layer_time_mean()
                  nmz_net_context_length; NMZ_ACT_GELU
                  nmz_net_set_normalization(net, NMZ_NORM_ZSCORE|MINMAX|NONE)
                  nmz_net_add(net, layer)             /* takes ownership      */
                  nmz_net_add_dense(net, units, act, init) /* Dense+Activation */
                  nmz_layer_dense(units, init); nmz_layer_activation(act, alpha)
                  nmz_net_set_loss(net, loss); nmz_net_build(net);
                  nmz_net_set_loss_spec(net, "mse:0-3,bce:4:w=0.5,gauss:5-6");
                  nmz_net_set_loss_heads(net, n, heads); nmz_loss_spec_parse;
                  nmz_net_loss_spec / _head_count / _head; nmz_net_target_size
                  (NMZ_LOSS_HUBER, _GAUSSIAN_NLL, _HEADS; decisions 190-195)
                  nmz_net_create_quick(&net, n_sizes, sizes, seed, &quick)
                  nmz_quick_defaults / nmz_quick_train_defaults (choices + reasons)
/* inspect */     nmz_net_layer_count/layer/input_size/output_size/param_count,
                  nmz_layer_type/describe/param_count/param_*, nmz_net_summary,
                  nmz_layer_activation_kind, nmz_layer_dense_init
/* compute */     nmz_net_forward(net, x, &y); nmz_net_predict(net, x, y);
                  nmz_net_backward(net, t, &loss); nmz_net_update(net, lr, mu);
                  nmz_net_preview_update(net, lr, mu) /* trace only, no change */
                  nmz_net_optimizer_step(net, &opts, lr)  /* SGD, Adam or AdamW */
                  nmz_net_optimizer_preview(net, &opts, lr)
                  nmz_net_forward_mode(net, x, training, &y)
                  nmz_net_predict_raw(net, x, y); nmz_net_output_links(net, rows, raw, out)
                  nmz_net_compute_loss(net, t, &loss)
/* text */        nmz_utf8_decode/encode, nmz_vocab_*, nmz_text_normalize (flags
                  NMZ_TEXT_STRIP_DIACRITICS | NMZ_TEXT_UNIFY_ALEF),
                  nmz_dataset_load_text, nmz_net_set_vocab/vocab,
                  nmz_net_generate, nmz_net_generate_batch (row r = seed + r;
                  gen opts context, no_cache for Transformers)
/* train */       nmz_train_opts (max_epochs, batch_size, learning_rate, momentum,
                  shuffle, target_loss, optimizer, beta1/beta2/epsilon,
                  schedule/step_size/gamma/min_lr, weight_decay/decay_all,
                  warmup_steps, on_epoch/on_batch callbacks);
                  nmz_schedule_lr(&opts, epoch); nmz_schedule_lr_step(&opts,
                  batch, total, per_epoch); nmz_net_fit_normalization
                  nmz_net_train(net, ds, &opts, &result);
                  nmz_net_train_val(net, ds, val, &opts, &result) /* separate validation set */
                  nmz_net_evaluate(net, ds, &loss, &accuracy);
                  nmz_net_evaluate_heads(net, ds, &loss, &acc, head_loss, head_acc);
                  nmz_net_train_config(net)  /* defaults stored with the model */
/* data */        nmz_dataset_load_csv(&ds, path, &csv_opts); nmz_dataset_create;
                  nmz_dataset_load_idx(&ds, images, labels, limit);
                  nmz_dataset_truncate; nmz_dataset_free
/* io */          nmz_net_save(net, path); nmz_net_save_ex(net, path, flags);
                  nmz_net_load(&net, path)
/* serving */     nmz_net_drop_training_state(net); nmz_net_release_device(net);
                  nmz_net_host_bytes(net)  /* a net kept between uses (218) */
/* trace */       nmz_net_set_trace; nmz_trace_recorder_*; nmz_trace_event_write_json
/* inspect */     nmz_net_activation_grad(net, i); nmz_layer_param_decays(l, i, all)
/* matmul */      nmz_matmul / nmz_matmul_naive(M, N, K, A, B, C, TRANS_A|TRANS_B|
                  ACCUMULATE); nmz_threads()
/* devices */     nmz_backend_select("auto"|"cpu"|"cuda"); nmz_backend_info(&info);
                  nmz_backend_query(name, &info); nmz_backend_count/name;
                  nmz_backend_select_thread(name) /* this thread; NULL = back */
                  nmz_backend_memory_limit(bytes); nmz_backend_release_idle
                  nmz_gpu_driver_set/_set_thread(NATIVE|CUDNN); nmz_cudnn_path_set;
                  nmz_cuda_graphs_set(on)            /* decisions 210-211 */
                  (neuromz_backend.h) nmz_backend_register, nmz_tensor_ptr
/* CPU kernels */ nmz_cpu_kernels_set/_set_thread(REFERENCE|FAST); nmz_matmul_fast;
                  nmz_cpu_fast_isa(); nmz_threads_set(n) /* decisions 208, 214 */
/* in words */    nmz_model_new(argc, argv, &env, &net) /* the program's `new` */
                  nmz_preset_count/name/summary; nmz_train_option; nmz_train_describe
/* tokens */      nmz_bpe_train/encode/decode/load_gpt2/save_gpt2; nmz_net_set_tokenizer;
                  nmz_safetensors_*; nmz_import_gpt2(&net, dir, print, user)
                  nmz_gen_session_new/generate/free  /* KV cache kept (216) */
/* tables */      nmz_table_load (CSV or .nmzd); nmz_table_dataset; nmz_table_windows;
                  nmz_table_save_nmzd/_f64; nmz_dataset_load_cifar10
                  nmz_net_train_parts; nmz_net_predict_batch;
                  nmz_net_importance/_set   /* decisions 196-207 */
/* teaching */    nmz_net_gradcheck(net, x, t, eps, atol, rtol, &result);
                  nmz_net_gradcheck_mode(..., training, &result)
/* build id */    nmz_build_id()   /* "SHA DATE" of the library linked in (209) */
```

Ownership: `nmz_net_add` always takes ownership of the layer (it frees it on
failure too), so callers never leak a layer on an error path. Anything
returned through an out-parameter (`nmz_net **`, `nmz_dataset **`) is owned by
the caller and freed with the matching `*_free`.

---

## 6. Error handling

* Every fallible function returns `nmz_status` (`NMZ_OK == 0`, errors < 0):
  `NMZ_ERR_NOMEM, ARG, SHAPE, STATE, IO, FORMAT, UNSUPPORTED, NUMERIC`.
* Constructors return objects through out-parameters so they can also return
  a status. Layer factories (`nmz_layer_dense`, …) return `NULL` on failure.
* A human-readable message for the most recent failure on the current thread
  is available from `nmz_last_error()` (thread-local where C11 threads are
  available). The CLI prints it; the library never prints.
* No `exit()`, `abort()` or `assert()` in the library. Arguments are
  validated at the API boundary (`NULL` net, wrong sizes, layers added after
  build, …) and turn into `NMZ_ERR_ARG`/`NMZ_ERR_STATE`.
* Training watches for NaN/Inf loss and stops with `NMZ_ERR_NUMERIC` instead
  of silently producing garbage (typical cause: learning rate too high).

---

## 7. File format (`.nmz`, format version 3; version 2 is still read)

All integers are fixed-width **little-endian**; floats are IEEE-754 binary32
(`f32`) / binary64 (`f64`) stored little-endian. Strings are `u32 length` +
bytes (no terminator, max 4096). The writer never dumps C structs, so padding,
`sizeof(long)` and host endianness do not matter.

```
offset  field
0       magic        8 bytes: 89 4E 4D 5A 0D 0A 1A 0A  ("\x89NMZ\r\n\x1a\n")
8       u32          format version = 3 (2 is accepted)
12      u32          flags = 0 (reserved)
        u32          input rank R, then R × u32 input dims (per sample)
        u32          loss kind (0 = mse, 1 = cross_entropy, 2 = huber,
                     3 = gaussian_nll, 4 = heads; 2-4 have a "loss" section)
        u64, u64     PRNG state, PRNG increment (resume reproducibly)
        u64          step counter
        train config u32 max_epochs, u32 batch_size, f32 learning_rate,
                     f32 momentum, u32 shuffle, f64 target_loss
   [v3] train ext.   u32 optimizer, f32 beta1, f32 beta2, f32 epsilon,
                     u32 schedule, u32 step_size, f32 gamma, f32 min_lr
        u32          class-name count C, then C × string
        u32          layer count N, then per layer:
                       string   type ("dense", "activation", "conv2d",
                                "maxpool2d", "flatten", "dropout",
                                "embedding", "rnn", "lstm", "gru",
                                "posenc", "layernorm", "attention",
                                "ffn", "block", "tied_output",
                                "pool2d", "batchnorm", "residual",
                                "last_step", "time_mean")
                       u32      config byte length, then config bytes
                       u32      parameter count P, then per parameter:
                                string name, u32 rank, rank × u32 dims,
                                product(dims) × f32
   [v3] u32          section count S, then per section:
                       string tag, u32 byte length, bytes
                     "normalize": u32 kind, u32 fitted, u32 groups G,
                                  G × f32 offset, G × f32 scale
                     "optimizer": u32 kind, u64 t, u32 n_params, then per
                                  parameter u32 count, count × f32 (velocity
                                  or Adam m), and for Adam count × f32 v
                     "vocab":     u32 size V, u32 items, then V × (u32 code
                                  point, u64 count), code points ascending
                     "train_ext": f32 val_fraction, f32 clip_norm,
                                  u32 carry_state, u32 seq_len, u32 patience
                     "text_norm": u32 NMZ_TEXT_* flags (written only when
                                  non-zero, after "vocab")
                     "train_ext2": f32 weight_decay, u32 decay_all,
                                  u32 warmup_steps (written only when one
                                  is non-zero, so older models stay
                                  byte-identical)
                     "data_source": string path of the training data
                                  ("" = none), u32 n, n × u64 item hashes
                                  in ascending order (decision 111;
                                  written only when one is known)
                     "bpe":       the byte-level BPE tokenizer (decision
                                  174): u32 version 1, u32 token count n
                                  (≥ 256), n × (u32 length, bytes), u32
                                  merge count, per merge 3 × u32 (left,
                                  right, result), u32 special count, that
                                  many × u32 token id
                     "loss":      u32 head count H (1-64), then per head
                                  u32 kind (0 mse, 1 huber, 2 bce, 3 ce,
                                  4 gauss), u32 first output, u32 output
                                  count, f32 weight, f32 delta (huber's δ,
                                  else 0); written only for the loss kinds
                                  2-4 (decision 194)
                     "norm_groups": u32 1 (NMZ_NORM_GROUPS_FEATURE),
                                  written only then, before "normalize"
                                  (decision 200)
                     "lr_steps":  u32 n (1-16), n × (f32 rate, u32
                                  epochs, 0 = to the end); written only
                                  with schedule 4, NMZ_SCHED_STEPS
                                  (decision 199)
end     u32          CRC-32 (IEEE, reflected 0xEDB88320) of every byte above
```

The magic follows PNG's trick: the high byte catches 7-bit transfers, the
CR-LF/LF pair catches newline translation, `0x1A` stops `type` on Windows.
The loader checks magic, version, every count against sane limits, every
parameter shape against what the layer expects after `setup`, every section
length, and the CRC. Unknown section tags are skipped, so later versions can
add sections without breaking this reader. A version-2 file loads with SGD,
a constant schedule, no normalization and no optimizer state
(`tests/data/v2_xor.nmz` is a real phase-1 file used as a fixture).
Phase 5 added values, not structure: optimizer 2 = AdamW (its section
stores m and v like Adam), schedule 3 = warm-up + cosine, the layer types
above and the `train_ext2` section. `tests/data/v3_phase3_names_ar.nmz` and
`tests/data/v3_phase4_names_en.nmz` (written by the last phase-3 and
phase-4 commits) must load and generate the same text. The losses for
forecasting (decision 194) added loss kinds 2-4 and the `loss` section;
the header's kind tells a reader from before that it cannot load the
model ("corrupt loss id 2"), and this reader says "unknown loss id … (written
by a newer NeuroMZ?)" for a kind it does not know.
The layers of decisions 181–189 added types, not structure. Their configs:
`pool2d` u32 kind (0 max, 1 avg), u32 kh, kw, sh, sw; `batchnorm` f32
momentum, f32 ε, u32 F, F × f32 running mean, F × f32 running variance;
`residual` u32 n, then per part string type, u32 config length, config
bytes (the layer record without its parameters, nested to any depth up to
8), its parts' parameters being its own under prefixed names;
`last_step` and `time_mean` none. A file without them is written byte for
byte as before.

---

### 7.1 Tables in binary (`.nmzd`, versions 1 and 2)

A data file as a table (decisions 196–198): what `nmz_table_save_nmzd`
writes and `nmz_table_load` reads (by the magic, whatever the name).
Little-endian; strings are `u32 length` + bytes (at most 4096, no NUL).

```
offset  field
0       magic        8 bytes: 89 4E 4D 5A 44 0D 0A 1A  ("\x89NMZD\r\n\x1a")
8       u32          version = 1, or 2 with float64 columns (decision 215)
12      u32          flags: bit 0 = row 0 is a CSV's undecided first row
16      u64          rows (1 .. 2^31-1)
24      u32          columns C (1 .. 1 000 000)
28      u32          dtype = 1 (float32; version 1), 3 (one per column; version 2)
32      per column:  string name, [version 2: u32 dtype, 1 = float32 or
                     2 = float64], u32 class count K (0 = numbers,
                     <= 10000; a float64 column has none), K × string
                     class name (its values are class ids)
        u32          section count (<= 64), then per section: string tag,
                     u32 length, bytes (unknown tags skipped). With flag
                     bit 0: "row0" (C strings: the first row's texts),
                     "csv_lines" (u32 per row), "csv_bad" (per column u32
                     line of the first field that is no number, u32 line
                     of the first empty label, string that field)
        rows × C values  row-major, each column in its width (f32, or f64
                     in version 2: finite, within ±3·10^38); row 0 of an
                     undecided table: NaN where its field is no number
end     u32          CRC-32 of every byte above
```

The loader checks the magic, version, flags, dtype, every count against
these limits, that the values fill the file exactly, that a label
column's values are class ids, and the CRC; `tests/test_table.c` flips
every byte of a file (with the CRC fixed, so the parser itself is
tested) and truncates it at every length.

**The numbers a CSV holds** (both loaders, `nmz__csv_number`): a field is
trimmed of spaces, tabs and a trailing CR, and of one pair of surrounding
double quotes; then it must be read whole by C's `strtod` in the "C"
locale: an optional `+` or `-`, digits with an optional `.` (`.5`, `-.25`,
`3.`, `007`), an optional exponent (`1e3`, `2.5E-4`, `-1e+2`), and also
C's hexadecimal floats (`0x1p3`, `0x10`). It must be finite and within
±3·10^38 (a float32): `nan`, `inf`, `infinity`, `1e39`, an empty field,
`1,5` as a decimal comma and `1 000` are not numbers. A column with any
field that is not a number holds class labels (only the single target
column may: elsewhere it is an error naming the line). Empty lines and
lines starting with `#` are skipped; the delimiter is `,` (another with
`nmz_table_opts.delimiter` or `nmz_csv_opts.delimiter`).

## 8. CLI

(The program lives in [neuromz-cli](https://github.com/mzprog/neuromz-cli)
since the split into repositories (decision 121); this section stays here
because the decisions below refer to it.) `neuromz` with no arguments starts
an interactive shell (prompt only when stdin is a terminal, so scripts can
be piped in). `neuromz CMD ARGS...` runs
one command; `-m FILE` loads a model first and `-o FILE` saves it after, so
one-shot use composes in shell scripts.

Layer spec grammar (one argument per layer after the input size):
`SIZE[:ACTIVATION[:INIT]]`, activation `leaky_relu=ALPHA` allowed.
`new 2 4 1` is quick mode; `new 4 8:relu:he 3:softmax --loss ce` is advanced
mode — the same command, quick mode is just "everything defaulted", and every
defaulted choice is printed with a one-line reason.

Image layers use the same style: the first field names the layer, the rest
are activation/init names or `key=value` options:
`conv:FILTERS:K[:ACT][:INIT][:stride=S][:pad=P|same]`, `pool:K[:stride=S]`,
`flatten`, `dropout:RATE`, and `dense:N` as a long form of `N`. The input may
be an image shape (`1x28x28`). Presets (`new --preset mnist-cnn|mnist-mlp`)
are named lists of such specs plus training options, each with its reason.
Datasets are named by file (CSV, IDX) or as `mnist` (`mnist:train`,
`mnist:test`); `--sample N` picks one sample for `predict`/`trace`/`step`/
`gradcheck`/`show sample`.

Text models use the input `text` (with `--data FILE` to build the
vocabulary at creation time, so layer sizes are known) and the specs
`embed:D`, `rnn:H`, `lstm:H[:forget_bias=F]`, `gru:H` (inits auto =
orthogonal, xavier, he) and `vocab[:ACT]` (a dense output with one unit per
character); recurrent layers stack, with `dropout:R` between them.
`--strip-diacritics` / `--unify-alef` set the Arabic normalisation of the
vocabulary. `generate` samples from them; `trace --text TEXT [--layer N]`
draws a recurrent layer unrolled through time with every gate;
`show gates` summarises the gates over a text; `compare A.nmz B.nmz …`
puts the gradient survival of several trained models side by side;
`train --val-file FILE` validates on a separate set.

Transformers use the same style: `pos:learned:CTX` / `pos:sin:CTX`,
`block[:heads=H][:head_dim=K][:ff=F][:gelu|relu][:dropout=R]`, the parts
`attn[:heads=H][:head_dim=K]`, `ffn[:F][:gelu|relu]`, `ln`, and
`vocab:tied`. Presets `names-gpt`, `char-gpt`, `arabic-gpt`. `trace --text
T [--pos P] [--layer N] [--head H]` shows attention at one position with
real numbers; `show attention` a heatmap and the head patterns over any
text; `show params` the parameters per component; `generate --context N
--no-cache`; `compare` accepts Transformers.

Time series and convolutions (decisions 181–189), in the same style:

```
pool:K[:stride=S]                    square max pooling: the maxpool2d layer, as before
pool:KxL | maxpool:KxL               max pooling over K rows x L columns (pool2d)
avgpool:K | avgpool:KxL              average pooling (pool2d)
pool:K[xL]:avg | pool:K[xL]:max      the same, kind as an option
   ...:stride=S | :stride=SxT        strides (rows x columns; default = the window)
bn | batchnorm[:momentum=M][:eps=E]  batch normalisation (M in (0, 1], default 0.1;
                                     E in (0, 1), default 1e-5)
res(SPEC,SPEC,...)                   y = x + f(x), f = the specs in order (any spec
                                     of this grammar but embed and vocab, res(...)
                                     included); f(x) must have x's shape. A dense or
                                     conv part defaults to relu, the last part to
                                     linear. Quote it in a shell: 'res(16:relu,16)'
proj:D[:ACT][:INIT]                  a dense layer on the last dimension (every step)
last | tmean                         [T, H] -> [H]: the last step, the mean over steps
input STEPSxFEATURES                 e.g. 500x4: a numeric sequence [T, F] when the
                                     net has a sequence layer (rnn, lstm, gru, proj,
                                     pos, block, attn, ffn, ln, last, tmean) and no
                                     conv/pool layer; otherwise HxW = 1xHxW as before
```

Examples: `new 500x4 lstm:64 last 1`, `new 64x4 proj:32 pos:learned:64
block:heads=2 last 3:linear`, `new 1x28x28 conv:16:3:pad=same bn
'res(conv:16:3:pad=same,bn,conv:16:3:pad=same)' avgpool:2 10:softmax`.

Remote mode (decisions 161–165; over the NeuroMZ protocol, decisions 166–168):
profiles in `client.conf` (`--profile NAME`, `--host`, `--token`); the same
commands against a
[neuromz-server](https://github.com/mzprog/neuromz-server) over the
[NeuroMZ protocol](https://github.com/mzprog/neuromz-protocol).

Devices (decisions 154–157): `--device auto|cpu|cuda` for one command
or the shell, `set --device D` in the shell, `train … --device D` for one
run, `show device`; `new` and `train` print the device with the other
settings, tagged `[auto]` (with the reason) or `[yours]`.

---

## 9. What v2 fixes from v1

| v1 problem | v2 answer |
|---|---|
| multi-output backprop updated only column 0 | per-layer `δ` tensors, matrix-form `dW = xᵀδ`; test `xor_and` |
| weights updated before δ propagated | backward computes every gradient, update is a separate pass |
| global `neuromz` state | `nmz_net*` handle, no globals |
| softsign/softplus/gaussian derivatives wrong | numerical gradient check for every activation and loss |
| biased init, no `srand` | Xavier/He uniform from a seeded PCG32 |
| no epoch limit, stop on last sample | full-dataset loss per epoch + `max_epochs` |
| raw struct dump file | portable little-endian format with magic, version, CRC |
| heap overflows, use-after-free, NULL derefs | tests (and, in neuromz-cli, the CLI smoke test) run under ASan/UBSan (`--target sanitize`, and in CI) |
| fixed 32-byte token buffer | dynamic line reader/tokenizer |

---

## 10. Decisions

Each non-obvious choice and why.

Index, in the order of this section (169–173 stand after 174–179):

| decisions | section |
|---|---|
| 1–26 | the design before implementation |
| 27–33 | added during implementation (phase 1, dense networks) |
| 34–50 | phase 2: CNN, Adam, normalization, MNIST |
| 51–70 | phase 3: text, Embedding, RNN, generation |
| 71–90 | phase 4: LSTM, GRU, gate traces, gradient survival, Arabic prose |
| 91–110 | phase 5: a decoder-only Transformer, AdamW, warm-up, the KV cache, attention traces |
| 111–126 | Phase 6: first public release (v2.0.0) |
| 127–137 | Release 2.1: device backends (Step A: the backend layer and the CPU backend) |
| 138–153 | Release 2.1, Steps B and C: the CUDA backend and its tests |
| 154–157 | Release 2.1, Step D: devices in the program |
| 158–165 | Release 2.2: threads, models in words, remote mode |
| 166–168 | Program 2.3: the remote mode over protocol 2 |
| 174–179 | Experiments: CIFAR-10, byte-level BPE, GPT-2 (2026-11-28) |
| 169–173, 180 | Versions, branches, pins and platforms |
| 181–189 | Layers for time series and convolutions (2026-11-29) |
| 190–195 | Losses for forecasting (2026-11-29) |
| 196–202 | Data for real studies (2026-11-29) |
| 203–204 | The GPU across many threads (2026-11-29, Windows) |
| 205–207 | The remaining gaps of a study (2026-11-29, evening) |
| 208 | Fast CPU kernels beside the reference (2026-11-30) |
| 209–218 | The Windows check, a field report, the GPU (2026-11-30) |
| 219 | The source layout (2026-12-01) |

1. **float storage, double accumulation.** Tensors are `float` (what real
   engines and future GPU/embedded work use), but dot products and loss sums
   accumulate in `double`. This costs little and makes the numerical gradient
   check reliable at float precision.
2. **`W` is stored `[inputs, outputs]` and `z = x·W + b`.** With batch-first
   rows this is one row-vector product per sample, and `W_ij` reads "weight
   from input *i* to neuron *j*" — the textbook notation and the v1 notation.
3. **Activation is its own layer.** It keeps Dense simple, lets any layer be
   followed by any activation, and makes `z` and `a` separate, inspectable
   values. `nmz_net_add_dense(net, units, act, init)` adds the pair in one
   call, and the CLI shows the pair as one "layer" to beginners.
4. **MSE is defined as L = (1/B) Σ_rows ½ Σ_k (y_k − t_k)².** The ½ makes
   ∂L/∂y = (y − t)/B, the textbook δ, matching what a student derives by hand.
   (It is half of the "mean of squared errors" when there is one output.)
5. **Cross-entropy is only offered fused with softmax.** The fused gradient
   ∂L/∂z = (p − t)/B is exact and numerically stable; a separate CE layer
   would divide by tiny probabilities. Choosing CE without a softmax output is
   rejected at build time with a clear message. A standalone softmax backward
   (Jacobian-vector product) still exists for softmax+MSE.
6. **Top level is a sequential stack**, with composite layers for residual
   wiring (section 3). A general graph engine would be overkill for the
   planned models and much harder to trace for a student.
7. **Layers add into gradients; the engine zeroes them** (section 3).
8. **Parameters and gradients are exposed as pairs** (`nmz_param`).
9. **Token ids are stored as floats** (one dtype keeps the engine and trace
   simple; exact up to 2^24).
10. **PCG32** (O'Neill) as PRNG: tiny, fast, statistically good, identical
    output on every platform, unlike `rand()`. Bounded integers use Lemire's
    rejection method (no modulo bias); normals use Box–Muller.
11. **Glorot (Xavier) uniform and He uniform.** Same variance as the normal
    variants (2/(fan_in+fan_out) and 2/fan_in) but bounded, so no outlier
    weights in small teaching nets. Biases start at 0 (symmetry is already
    broken by the weights).
12. **`NMZ_INIT_AUTO` is resolved at build time** by looking at the next layer:
    He before relu/leaky_relu, Xavier otherwise. That is why parameter
    initialisation is a separate `init_params` step run by `nmz_net_build`
    (called implicitly by the first forward/train/save).
13. **Quick-mode defaults**: hidden `tanh` (zero-centred, smooth, does not die
    like ReLU in 2–4 unit nets), Xavier init; one output → `sigmoid` + MSE;
    two or more outputs → `softmax` + cross-entropy (assumes one-hot classes;
    multi-label needs `:sigmoid --loss mse`, and quick mode says so); SGD with
    momentum 0.9; learning rate, batch size and epochs chosen by
    `nmz_quick_defaults` and printed with reasons. Defaults live in the
    library (`defaults.c`) so library users and the CLI get the same ones.
14. **The library never prints.** Progress goes through `on_epoch` and trace
    callbacks; errors through status + `nmz_last_error()`.
15. **Thread-local last-error buffer** rather than an error object parameter
    on every call: keeps the API small for beginners, still thread-safe.
16. **Classical momentum** `v ← μ·v − η·g; w ← w + v`. With μ = 0 it is plain
    SGD, so one code path serves both and the trace always shows `velocity`
    and `delta`.
17. **Optimizer velocity is not saved** in the model file. A loaded model is
    for inference or fresh fine-tuning; saving optimizer state is deferred
    with Adam.
18. **Training config and class names are saved with the model**, so
    `neuromz train -m iris.nmz data.csv` reuses what `new` chose, and
    `predict` can answer "setosa" instead of "class 0".
19. **Stop rule** = loss over the whole training set, computed after each
    epoch in evaluation mode, `≤ target_loss` → converged; otherwise stop at
    `max_epochs`. One extra forward pass per epoch is a fair price for a rule
    that means what it says (v1 looked only at the last sample).
20. **One PRNG per net** drives both initialisation and shuffling, and its
    state is saved, so "same seed + same commands" ⇒ identical results.
21. **Layer types are strings in the file**, not numeric ids, so future layers
    never collide over id numbers.
22. **CRC-32 footer**: cheap, catches truncation and corruption, which the v1
    loader silently accepted.
23. **Accuracy** is reported only when it means something: argmax match for
    softmax outputs, all-outputs-match at threshold 0.5 when every target is
    0 or 1, otherwise "n/a" (regression).
24. **`nmz_net_gradcheck` is public**, not just a test helper: "check my
    backprop numerically" is itself a lesson, and the CLI exposes it.
25. **v2 is developed on branch `v2`**; `master` still points at v1. Merging is
    the owner's call.
26. **CLI is one-shot + shell**, not only a shell: one-shot commands with
    `-m/-o` are scriptable and testable; the shell keeps v1's interactive feel.

Added during implementation:

27. **Default seed is 42**, not the clock: a beginner who repeats a lesson gets
    the same numbers as the README and the teacher.
28. **Quick-mode hyper-parameters were measured, not guessed.** For
    softmax+cross-entropy, lr 0.05 (the first guess) stalled at 66.7% on some
    Iris seeds, lr 0.02 converged on 30/30; the Iris training loss plateaus at
    ≈0.06–0.07, so the CE target is 0.07 (lower mostly memorises the data).
    MSE/sigmoid uses lr 0.5, target 0.001 (XOR: 20/20 seeds). See the README
    results table and `examples/benchmark.sh`.
29. **One step number per pass.** Forward events carry `step + 1` and the
    backward pass increments `step`, so all events of one forward/backward/
    update pass share a number (a GUI can group them).
30. **`nmz_net_preview_update`** emits the update events without touching
    weights or velocity, so `trace` can show "what the next step would do"
    without the CLI needing private access to optimizer state.
31. **CSV column split comes from the network** (`n_inputs`): the first
    `input_size` columns are inputs and the rest targets, so `train` needs no
    extra flags for multi-output data.
32. **Evaluation passes are not traced** (`nmz_net_evaluate` suspends the
    callback): the whole-set loss check after each epoch is bookkeeping, not
    part of the learning math a student follows.
33. **Saving is atomic**: the model is written to `FILE.tmp` and renamed, so a
    failed save never destroys the previous good file.

Added in phase 2 (CNN, Adam, normalization, MNIST):

34. **Normalization belongs to the net, not to a layer.** It has fitted (not
    learned) parameters; as a layer the optimizer, gradcheck and the
    parameter list would all need a "non-trainable" notion. As net state it
    is fitted once at the first `train` (then frozen, so test data is scaled
    with training statistics), saved as a section, applied by forward and
    predict, traced as a `normalize` event (layer −1), and the input
    gradient is reported w.r.t. the raw input.
35. **Normalization groups**: one per channel for `[C,H,W]` inputs (per-pixel
    statistics on MNIST would divide by zero on the always-black border and
    are not what CNNs use), one per feature otherwise (Iris-style columns).
36. **Optimizer state lives in the net, one pair of tensors per parameter**
    (velocity, or Adam's m and v) plus Adam's t. Switching optimizer resets
    it. It is saved by default (an optional section), so training resumes
    exactly; `save --no-optimizer` / `NMZ_SAVE_NO_OPTIMIZER` drops it.
    Supersedes decision 17.
37. **Adam trace values are the weight *before* the step** plus m, v, m̂, v̂
    and Δ, like the SGD events; the printer derives "w new = w + Δ". Traced
    updates compute everything into scratch tensors first, emit, then apply,
    so preview and apply show identical numbers.
38. **Schedules are per epoch** (constant, step, cosine), computed by
    `nmz_schedule_lr`, reported in `nmz_epoch_info.learning_rate`. Per-batch
    warm-up etc. are deferred: per-epoch values are easy to show and reason
    about.
39. **Each epoch's shuffle starts from the identity permutation**, so its order
    depends only on the PRNG state. Found by the resume test: 5 + 5 epochs
    (also across save/load) must equal 10 epochs, and did not while the
    permutation was carried from epoch to epoch.
40. **File format 3 = format 2 + extra header fields + optional sections.**
    New data goes into tagged, length-prefixed sections that unknown readers
    skip; the version number only changes when the fixed part changes.
41. **Conv shape convention**: per-sample `[C,H,W]`, batch `[B,C,H,W]`,
    weights `[F,C,KH,KW]`; it is cross-correlation (no kernel flip), as in
    every deep-learning library. Max-pool has no padding; ties go to the
    first maximum in row-major order; overlapping windows add gradients.
42. **Conv AUTO init is He** unless a tanh/sigmoid activation follows (then
    Glorot) — "He by default" for the usual conv+relu.
43. **Flatten is explicit in the library, automatic in the CLI.** Dense acts
    on the last dimension (rows convention), so Dense after `[C,H,W]` would
    silently mix only the W axis; the library leaves the choice to the
    caller, while the CLI inserts (and announces) a flatten before a dense
    layer that follows conv/pool.
44. **Dropout uses the net's PRNG through `nmz_ctx.rng`**, so masks are
    reproducible; it is "inverted" (scale 1/(1−p) in training, identity in
    evaluation). `trace` runs in evaluation mode and changes nothing; `step`
    runs a real training step (dropout active). Gradcheck replays the PRNG
    state before every forward, so dropout can be checked in training mode.
45. **Gradcheck skips kinks.** If a ±ε perturbation flips a relu input's sign
    or a max-pool winner, the loss is not differentiable between the two
    points and the difference quotient is meaningless; such checks are
    counted as `kinks`, not failures. Found when gradchecking a trained CNN
    from the CLI: one dense unit sat 0.006 from its kink while its input was
    6.9, so ε = 0.001 crossed it for 144 weights at once.
46. **im2col is the default conv implementation; the naive loops stay** as the
    readable reference (`nmz_layer_conv2d_set_algo`). Both pass the same
    gradchecks and agree to 1e-5. With `-O3` (now the default CFLAGS) im2col
    is 2.1–2.4× faster on the MNIST CNN; at `-O2` only ~1.1× because GCC 12's
    -O2 cost model does not vectorise the inner loops. The im2col forward sums
    in float (≤ C·KH·KW terms per output; vectorisable), the weight gradient
    uses 8 partial sums per dot product and a double batch accumulator.
47. **IDX pixels stay raw (0..255)** in the dataset; scaling is the model's
    normalization, so `predict` and `show sample` take raw images. Class
    counts come from all labels in the file, not from a `--limit` subset
    (a bug found when `show sample 1` saw only 8 classes).
48. **MNIST download**: two public mirrors (the original host now refuses
    automated downloads), MD5 sums from torchvision as the independent
    reference, data in `data/` (gitignored), `NEUROMZ_DATA` to relocate.
49. **Trace focus for feature maps**: one output position per spatial layer,
    by default where channel 1's output is largest ("where the filter
    fires"), remembered per layer so the backward pass shows the same
    position; `--at F,Y,X` (1-based) overrides. A centred default showed
    blank background patches on most digits.
50. **Presets are CLI data** (layer specs + options + one reason each), not a
    library API: they are a teaching/UI concern, and library users write the
    same network in five calls (see README).

Added in phase 3 (text, Embedding, RNN, generation):

51. **Tokens are Unicode code points, never bytes**, and the vocabulary is
    sorted by code point (deterministic ids). Invalid UTF-8 is never fatal:
    each invalid byte becomes U+FFFD and is counted and reported. One U+FFFD
    per byte (rather than per "maximal subpart") is simpler and still
    resynchronises at the next valid byte.
52. **Text normalisation is minimal**: drop a BOM, turn CR LF / CR into LF.
    No Unicode normalisation of the data — the model learns the text as it
    is written (the Arabic list was NFC-normalised when it was compiled).
53. **The end-of-item token is the newline itself.** In item mode (one item
    per line) empty lines are dropped and the text starts with '\n', so
    every item, including the first, follows an end token; generation of
    one item = prime '\n', sample until '\n'. No separate special token
    keeps the vocabulary = the characters of the file.
54. **Sequence datasets store ids, not one-hot targets**; one-hot rows are
    built per batch. The book as one-hot targets would need ~145k × 75 floats
    per copy; ids need 145k.
55. **Any-length time dimension (decision in §3)** instead of a fixed T in the
    model: the same weights train on 64-step windows and generate one step
    at a time.
56. **No time-distributed wrapper**: Dense's rows convention already is one.
57. **Optional vtable fields `state` and `flags` were appended** to
    `nmz_layer_ops` instead of a parallel "stateful layer" interface; the
    engine never needs to know which layers are recurrent.
58. **RNN init: Glorot for W_xh and W_hh** — W_hh entries then have variance
    1/H, a spectral radius near 1. Orthogonal init is better known for RNNs
    but adds a QR decomposition to the library for little gain at this size.
59. **Sparse embedding gradient, dense optimizer step** = exact Adam
    ("lazy" Adam would freeze rows absent from a batch even though their
    momentum is non-zero). Tested against a hand-computed Adam step for such
    a row. At character scale the dense step costs nothing.
60. **Truncated BPTT window = seq_len; carry arranges B parallel streams**
    (row r of batch k+1 continues row r of batch k), without shuffling, and
    the state is reset every epoch. Without carry, sequences start from
    h = 0 and are shuffled.
61. **A model trained with carried state is evaluated with carried state**
    (the split read in order as one stream). Found by measuring: on Alice,
    the stateless evaluation reported validation loss 1.671 after 20 epochs
    for the carry model vs 1.615 for the shuffled one; evaluated as it is
    run, the carry model reached 1.591 by epoch 16 — better, not worse.
62. **Validation = the last fraction of the samples** (`val_fraction`),
    generic for tabular, image and text data. For text, sequences don't
    overlap, so the tail of the sequences is the tail of the text.
    Normalisation is fitted on the training split only.
63. **Early stopping (`patience`) restores the best weights** and
    re-measures; the optimizer state is not rolled back (training after it
    continues from the restored weights with the latest moments). Found
    needed on the Arabic list (~2.7k characters), which overfits after
    ~7–15 epochs.
64. **Clipping by global L2 norm**, after the backward pass and before the
    optimizer, default 5 for recurrent nets (off otherwise), traced as a
    `clip` event so the CLI can show "‖g‖ = 7.3 > 5 → ×0.68".
65. **The vocabulary is built at `new`** (`--data FILE`), so embedding and
    output sizes are known when the layers are created; it is stored in a
    `vocab` section, and training text is encoded with the model's
    vocabulary (unknown characters are an error naming the code point).
    Text-training settings went into a `train_ext` section, keeping format 3.
66. **Generation has its own PCG32 stream** seeded by `--seed` (it never
    disturbs the training PRNG); temperature divides the logits before the
    softmax; top-k keeps ties at the k-th probability; `--count N` collects N
    distinct items by retrying with seed+attempt; `--data FILE` marks items
    already in the training data (`--new-only` skips them).
67. **The RNN trace shows one hidden unit in full arithmetic** (by default
    the one that changes most over the sequence) plus a heatmap of all
    units; and a *second* backward pass with only the last step's loss
    isolates the gradient that travels through time, so its per-step
    factor (vanishing < 1 < exploding) can be read off directly.
68. **`trace` runs in evaluation mode and changes nothing; `step` is a
    training step** (applies clipping and the update) — as for CNNs.
69. **Datasets**: English names from the US Census 1990 lists (public
    domain), Arabic names compiled by hand (CC0), Alice from Project
    Gutenberg through its mirrors with a SHA-256 check (www.gutenberg.org
    refuses automated downloads). Sources in `examples/DATASETS.md`.
70. **Arabic is printed in logical order as UTF-8**; shaping and right-to-
    left ordering are left to the terminal (many do it imperfectly). Where
    the trace puts one character per column the letters appear in their
    isolated forms, which is what a character model actually sees.

Added in phase 4 (LSTM, GRU, gate traces, gradient survival, Arabic prose):

71. **One matrix per gate group, gates side by side** (`W_x [D, 4H]`,
    `W_h [H, 4H]`, order i f g o; GRU `[·, 3H]`, order z r h~): one
    vector-matrix product per step computes every gate; the trace slices the
    columns back into named gates. Four separate matrices would read more
    like the textbook but quadruple the parameter list for no gain.
72. **Forget-gate bias starts at 1** (Gers et al. 2000; Jozefowicz et al.
    2015): with f ≈ σ(1) = 0.73 a new cell keeps most of its state and the
    gradient along c survives from the first epoch. Configurable
    (`lstm:H:forget_bias=F`, `nmz_layer_lstm(H, init, F)`), saved in the
    layer config; `new` explains the resulting σ(F).
73. **GRU variant: the original (Cho et al. 2014)**, reset gate applied to
    h_{t−1} *before* the product with W_h, one bias per gate, and
    h_t = z⊙h_{t−1} + (1−z)⊙h~ (z = 1 keeps the state, as in the paper and
    PyTorch). PyTorch/cuDNN apply r after the product (r⊙(h·W + b_h), two
    biases) because it fuses into one matrix product per step; that is a
    speed choice, and the original reads more directly: "r decides how much
    of the past the candidate may see". The trace and the hand-computed
    test spell the formula out.
74. **Orthogonal initialisation is the default for recurrent matrices**
    (rnn, lstm, gru: AUTO = each H×H gate block of W_h orthogonal, W_x
    Glorot). It is a Gaussian matrix orthonormalised by modified
    Gram–Schmidt (two passes, in double) — the Q of a QR decomposition, so
    no linear-algebra library is needed (decision 58 had deferred it for
    that reason). All singular values are 1, so repeated multiplication by
    W_h neither shrinks nor blows up h; Glorot W_hh has spectral radius ≈ 1
    but singular values spread from ≈ 0 to ≈ 2. `xavier` keeps the phase-3
    initialisation; dense, conv and embedding layers reject `orthogonal`
    (their matrices are not applied repeatedly). Tested: WᵀW = I within 1e-7.
    Compatibility is one-way: every phase-3 file loads, but a phase-3 build
    rejects a new RNN whose init field says `orthogonal` ("corrupt rnn
    config") — as it rejects any layer type it does not know.
75. **The engine did not change** (DESIGN §3.1). The only edits outside
    the new layer files: `NMZ_TRACE_MAX_ITEMS` 8 → 12, the layer registry
    lines, helpers moved into recurrent.c for sharing, and batch generation
    (decision 80), which needed the "one state row per stream" contract to
    be written down.
76. **The LSTM's carried state is one `[B, 2H]` tensor, h | c.** The
    engine and gradcheck treat it as opaque. The gradient through c_{t−1}
    is tested directly: the trace's `dL/dc_prev` at t = 0 (the gradient
    that truncation drops) is compared with central differences of the loss
    in the carried c — the cell-state path checked numerically.
77. **Trace names**: the LSTM/GRU per-step events keep the RNN's `dL/dh`,
    `dL/dh_prev`, `dL/dh_out`, `dL/dh_next`, so the BPTT table works
    unchanged, and add `dL/dc`, `dL/dc_next`, `dL/dc_prev` (LSTM) and
    `dL/dh_direct` (GRU). The gradient of the gate inputs is `dL/da`, not
    `dL/dz`, because z is the GRU's update gate.
78. **Gradient survival is measured with a separate backward pass where
    only the last step has a loss** (as in phase 3), reported relative to
    the last step, so models whose gradients have different overall sizes
    compare directly. For an LSTM it is reported along h and along c, plus
    the mean over cells of Π f over the later steps — what the cell path
    alone would pass back (Π z for the GRU's direct path). `compare` loads
    up to six models, encodes the same text with each model's vocabulary
    and normalisation, and shows a table, log-scale sparklines and a
    summary (per-step factor, what is left after 10 and all steps, steps
    until below 1 %).
79. **`show gates` summarises gates over a text with the state carried**
    (evaluation mode, 256-character chunks of one stream) through a trace
    callback that accumulates instead of recording, so 20 000 characters
    cost one forward pass and no copies. The "half-life" ln 0.5 / ln f̄ is an
    intuition, not a measurement: how long a cell with that mean forget gate
    would keep half its content if nothing were written.
80. **Batch generation: row r uses seed + r** and is bit-identical to a
    single run with that seed (every layer computes rows independently), so
    `generate --count N` gives exactly the phase-3 output. Rows that finish
    leave the batch: their row of every layer's carried state is removed.
    Found by measuring: without that, a batch keeps stepping until its
    longest item ends, and 500 names took 4× longer than one at a time (and
    the CLI asked for 1.5× the rows it needed, to allow for duplicates;
    now it asks for exactly the missing number, round after round).
    Measured now: 500 names 37–42 ms vs 38–43 ms one at a time, 50 × 300
    characters of Alice 218–235 ms vs 226–228 ms — the same. Batching turns
    15 000 forward calls into 300, but on one thread the arithmetic per row
    is unchanged; reusing each weight row for all rows of the batch (loop
    order) is what would make it faster, and is deferred.
81. **Arabic normalisation is a vocabulary option**, off by default:
    `NMZ_TEXT_STRIP_DIACRITICS` (harakat U+064B–U+0652, superscript alef
    U+0670, tatweel U+0640) and `NMZ_TEXT_UNIFY_ALEF` (أ إ آ ٱ → ا). The
    flags live in `nmz_vocab`, so they are applied wherever the model reads
    text (training data, `--val-file`, prime, trace, compare), and are saved
    as a `text_norm` section written only when non-zero, so models without
    it are byte-identical to phase 3. Off by default because it changes
    the task: the model no longer predicts the marks, and unified alef
    loses the hamza spelling.
82. **The Arabic prose comes from Wikisource at fixed page revisions**
    (`oldid`): a revision never changes, so its SHA-256 is stable even when
    the page is edited later, and no copy of the text has to be hosted.
    The markup is removed by a 25-line awk script run with `LC_ALL=C`
    (byte-wise, the same in gawk, mawk and busybox). Rejected sources:
    Gutenberg (almost no Arabic), the Tanzil Qur'an text (no modification
    allowed, and imitation scripture is inappropriate), OpenITI
    (non-commercial licence).
83. **`--val-file` = `nmz_net_train_val`**: validation on a separate data
    set; then all of the training file trains and `val_fraction` is ignored.
    It is a per-run option, not stored in the model.
84. **Comparisons use the same parameter budget**: rnn:128 ≈ lstm:64 ≈
    gru:75 (within ±3 % for every vocabulary used here). An LSTM cell has
    four gates, so "the same number of units" would give it 4× the
    weights; the presets `names-lstm` and `char-lstm` are the matched
    versions of `names` and `char-rnn`.
85. **The phase-3 regression tests pin the RNN to `xavier`**, so their
    exact strings still check the phase-3 model, and a model file written by
    the last phase-3 commit (b0047fc) is a fixture that must load and
    generate the same names. Found when the new orthogonal default changed
    one test's generated item: it came from a context (zero state + '\n')
    that never occurs in that test's training text — the old pass was luck.
86. **Learning rates were swept per architecture, not shared.** Gated
    layers take a larger step: on English names LSTM 0.005 → 2.038 and
    0.01 → 2.028, GRU 2.061 → 2.056; on Alice LSTM 0.004/0.006/0.01 →
    1.648/1.639/1.621 after 20 epochs. The RNN is best at its phase-3
    values (names 0.003 → 2.118 vs 0.006 → 2.108, within noise; Alice
    0.004 → 1.638 vs 0.008 → 1.667). Hence `names-lstm`/`char-lstm` use
    0.01, and `char-lstm` allows 30 epochs (the LSTM was still improving
    at 20). `arabic-text` (two stacked LSTMs of 96) uses 0.005, chosen
    from these results rather than measured on its own.
87. **Dropout between stacked recurrent layers is the ordinary Dropout
    layer**: an independent mask for every value of [B, T, H], applied to
    the outputs that go up the stack, never to the recurrent connection.
    "Variational" dropout (one mask per sequence, also on h_{t−1}) needs a
    hook inside the recurrent layer; deferred.
88. **`compare` reports the per-step factor over all steps *and* from k ≥ 16
    on.** Found by looking at the first trained models: one average hid the
    lesson. On Alice the LSTM's cell-state gradient shrinks ×0.859 per step
    on average — barely better than the RNN's ×0.803 — because the trained
    LSTM concentrates on the last few characters; from 16 steps back on it
    is ×0.942 against ×0.820, and the count of cells with Π f ≥ 0.5 over
    the whole window (12 of 64) shows where that comes from.
89. **Four partial sums in the recurrent backward dot products**
    (`nmz__dot`). The input and h_{t−1} gradients are row dot products
    accumulated in double; with one accumulator every addition waits for
    the previous one. Four independent sums (still double, so decision 1
    holds) cut the LSTM backward by about a third (gprof, Alice).
90. **The results are reported as measured, including the unflattering
    ones**: the gated layers win on all four texts at equal size, by
    0.2 nats on the 2.7 k-character Arabic names but only 0.01–0.06 on the
    books; orthogonal initialisation made no measurable difference for the
    RNN (names 2.118 vs 2.112 with Glorot, Alice 1.638 vs 1.634); the GRU
    hardly uses its direct path on Alice yet is the best model there.
    Next-character prediction depends mostly on the last few characters;
    the long-range gradient the cell state preserves is visible in
    `compare` but worth little loss at this scale.

Added in phase 5 (a decoder-only Transformer, AdamW, warm-up, the KV cache,
attention traces):

91. **Every Transformer building block is an ordinary layer, and the block
    is a composite of them** (§3.2). The alternative, one monolithic
    "transformer" layer, would hide LayerNorm, attention and the
    feed-forward net from the gradient check and from the CLI. The engine
    changes are listed in §3.2; each is an optional field, a flag or an
    accessor that old layers and old files never see.
92. **A blocked matrix product that is bit-identical to the naive loops.**
    `nmz_matmul` keeps the sum order of `c_ij = Σ_k a_ik·b_kj` (increasing
    k, one float addition at a time) and only changes which c_ij is worked
    on when: blocks of B stay in the cache, and a 1 × 32 tile of C stays in
    registers across a block of k (32 sums = 8 SSE registers; GCC
    vectorises it at -O3 without -ffast-math). Transposed operands are
    copied once into row order. Measured on one core of an i7-7500U
    (`bench_matmul`, the shapes of a D = 64 model): 15–19 GFLOP/s against
    1.7–1.9 for the naive loops (7–10×; 35× for the weight gradient, where
    the naive loop reads A by columns). A 4 × 8 tile came out at 4–6
    GFLOP/s (GCC kept it on the stack), the plain row loop at 11–12. Bit
    equality is what makes the KV cache test exact (decision 98): a row of
    C depends only on that row of A, never on how many rows are computed
    together. The sums are in float, as in the im2col convolution
    (decision 46); softmax, LayerNorm statistics and the attention scores'
    dot products stay in double (decision 1).
93. **Pre-LayerNorm blocks, `h = x + attn(LN(x))`, not post-LN
    `h = LN(x + attn(x))`** (the original Transformer). With pre-LN the
    residual path from the output back to the embedding is the identity:
    `∂L/∂x = ∂L/∂h + (the sub-layer's contribution)` at every block, so
    the gradient reaches the first block unchanged whatever the sub-layers
    do. Post-LN puts a normalisation on that path at every block; its
    gradients near the output are larger at initialisation and it needs a
    careful warm-up to train at all (Xiong et al. 2020). GPT-2 and most
    later models use pre-LN; the price is a final LayerNorm before the
    output, because the last block's output is never normalised.
94. **AdamW with decoupled weight decay, on weight matrices only by
    default.** `Δ = −η·(m̂/(√v̂ + ε) + λ·w)`: the decay is not divided by
    √v̂, so every weight shrinks at the same relative rate (Loshchilov &
    Hutter 2019); L2 regularisation inside Adam's gradient would decay
    weights with large gradients less. Excluded: vectors (biases,
    LayerNorm gains and biases: decaying a gain towards 0 fights the
    normalisation) and lookup tables (embedding rows and position rows are
    selected, not multiplied; decay would pull rarely seen characters
    towards 0 between their updates). The rule is generic — "rank ≥ 2 and
    the layer is not discrete-input or NO_DECAY" — so no layer has to list
    its parameters. `--decay-all` decays everything; λ defaults to 0.1 for
    Transformers. Tested against a hand-computed step, with an unused
    embedding row staying put.
95. **Warm-up + cosine per batch** (decision 38 had deferred it). Batch s of
    S: `η·s/W` during the W warm-up batches, then a cosine from η towards
    η_min; the last batch uses a rate one step above η_min, so no update is
    wasted at 0. W defaults to 5% of all updates (at least 10), computed by
    `new` from the text's length, the batch size and the epochs. Early
    Adam steps are noisy (v̂ rests on a few gradients), and in a fresh
    Transformer large early steps can saturate the attention softmax; a
    short ramp avoids both. The epoch schedules are unchanged.
96. **GELU is the exact x·Φ(x) with `erf`**, not GPT-2's tanh
    approximation: one libm call either way, and the formula a student
    looks up. It is also an ordinary activation (`dense:64:gelu`).
97. **Attention: q, k, v side by side in one W_qkv** (as the LSTM gates,
    decision 71), biases on all projections, Glorot initialisation (each of
    q, k, v is a D → E projection), scores scaled by 1/√d. The causal mask
    is the loop bound `j ≤ t`, not an added −∞ matrix: masked weights are
    exactly 0 and no gradient reaches the future (tested bit-exactly: the
    output at t does not change when later inputs do). The weights
    `[B, H, T, T]` are kept for backward and the trace: memory grows with
    T² (16 × 4 × 128 × 128 floats = 4 MB for the presets).
98. **The KV cache is the carried state of phase 3.** An attention layer's
    state is `[B, Tc, 2E]` (keys | values of every position seen), the
    position encoding's state is its offset; `nmz_net_reset_state`,
    gradcheck's snapshot and the batch generator's row compaction work on
    them unchanged. One new position per step costs one row of every layer
    instead of the whole window. Because every query is computed by the same
    code over the same keys, and the matrix product of a row does not
    depend on the other rows (decision 92), cached generation is
    bit-identical to recomputing the window at every step (`no_cache`,
    tested with slides, small windows, long primes, items and batches).
    Positions are absolute, so a cached key cannot be shifted when the text
    outgrows the window: the window then slides by half (the newest
    context/2 characters are re-encoded from position 0, one full pass),
    and single steps continue — a sliding-by-one window would need a full
    pass at every step. Training never carries a cache: an attention layer
    refuses carry in training mode, and `new` refuses `--carry`.
99. **Positions: learned (default) or sinusoidal.** Learned rows start at
    N(0, 0.02²), small next to the character vectors (Glorot, ≈ 0.1), as in
    GPT-2: position is a hint the model strengthens as it needs. The
    sinusoidal table is the original Transformer's, fixed, with no
    parameters. `max_len` is the context window (`nmz_net_context_length`);
    longer inputs are an error, and generation slides (decision 98).
100. **Weight tying through `bind`, one parameter for two uses.** `vocab:tied`
    replaces the V × D output matrix by the embedding's transpose: 2 400 of
    char-gpt's 32 043 weights would otherwise be a second table, and a
    character's input vector and output direction are learned together
    (Press & Wolf 2017). The shared matrix counts once, is saved once and
    follows the embedding's AdamW rule (not decayed by default). Tested:
    the output side adds into the embedding gradient (a row for a token
    absent from the batch gets a gradient), save/load keeps the tie, and
    the whole tied model passes the gradient check.
101. **Head patterns are inferred from the measured weights, never from a
    label table.** For every head and query (positions ≥ 2) the weight
    falling on eight kinds of earlier position is summed — itself, the
    previous character, two back, earlier copies of the same character,
    the start of the current word, the last space or punctuation, the
    first position, more than 16 back — and compared with what uniform
    attention over the visible positions would give. The label is the kind
    with the largest excess (≥ 10 points; otherwise "spread out"), shown
    with its share, the uniform share, the runner-up, the span e^entropy
    (how many positions the head effectively looks at) and the mean top
    weight. Categories overlap (the previous character can be the word
    start); the excess over uniform keeps short windows from flattering
    "the first position".
102. **The attention trace answers "which characters, and why" at one
    position**: q, every k, the raw scores, the mask, the weights as bars
    labelled with the characters, the three largest terms of q·k for the
    winner, the weighted sum and its three largest contributions. Default
    position: the last; default head: the one with the largest single
    weight there (the most decisive). The residual stream table gives the
    length of the vector before and after each block and of what attention
    and the feed-forward net added. The gradient-path view and `compare`
    use |∂L/∂x_t| at the embedding output from a backward pass with only
    the last position's loss — the same measurement as for the recurrent
    models, which for a Transformer follows the attention weights, not the
    distance.
103. **Arabic on heatmap axes: one column per character.** Terminals that
    apply the Unicode bidirectional algorithm reverse runs of Arabic
    letters and join them, which would scramble an axis. Each Arabic
    letter is followed by ZWNJ (no joining) and LRM (left-to-right), each
    line starts with LRM, combining marks get a dotted circle — all
    zero-width, so the columns stay aligned in terminals with and without
    bidi support. `--ascii` prints `.` for every non-ASCII character (and
    `_`/`~` for space/newline); the row labels keep the position numbers.
104. **Transformer training defaults**: no carried state (each window is
    complete), shuffled windows, sequence length = the context window
    (every position of a window is one prediction), clipping at 1 (Adam
    with a warm-up rarely needs it; it guards the first steps), AdamW
    λ = 0.1, warm-up + cosine to a tenth of the peak rate.
105. **OpenMP is optional and changes no result.** `make OMP=1` splits the
    row blocks of every matrix product and the (row, head) pairs of
    attention among threads; each number is still computed by one thread
    in the same order, so the OpenMP build gives bit-identical results
    (all tests pass in both builds, including the KV-cache equality).
    Small products stay single-threaded (an `if` clause), so generation
    does not pay thread start-up per character. Measured on the 2-core /
    4-thread i7-7500U: matrix products 1.1–2× faster with 2 threads, a
    training epoch of a 113 k-parameter model 16.2 s → 11.2 s; 4 threads
    (hyper-threads) were slower than 2 (14.6 s).
106. **The Transformer presets match the phase-4 parameter budgets, and
    their rates were swept.** `names-gpt` (24 085 weights) sits next to
    `names-lstm` (25 029), `char-gpt` (32 043) next to `char-lstm`
    (32 107): two blocks of 32 with 4 heads, tied output. The learning rate
    was the decisive knob: on Alice the peak rate 0.001 / 0.002 / 0.003 /
    0.005 / 0.01 / 0.02 gave validation loss 2.30 / 2.02 / 1.82 / 1.72 /
    1.67 / 1.66 after 30 epochs (batch 16) — tiny Transformers want
    large steps, ten times Adam's usual 0.001. Batch 8 (twice the updates
    per epoch) gave 1.633, sinusoidal positions 1.637, dropout 0.1 1.70
    (worse: at this size the model underfits). On the English names 0.01
    with batch 16 was best (2.109; 0.003 2.166–2.176), and dropout 0.1
    helped there (2.097), as that list is small enough to overfit within
    20 epochs. Hence names-gpt: 0.01, batch 16, dropout 0.1; char-gpt: 0.01,
    batch 8, no dropout.
107. **A file written by the last phase-4 commit (348bcaf) is a fixture**:
    an embed → lstm → dropout → gru → dense names model with Adam state. It
    must load, keep its optimizer state and generate exactly the strings
    the phase-4 library generated (recorded with the phase-4 build). All
    phase-5 additions to the format are values and an optional section, so
    the older files are read unchanged; files that use AdamW, the new
    schedule or the new layers are not readable by a phase-4 build (as in
    decision 74).
108. **The results are reported as measured** (README "Results"): at equal
    size the Transformer does not beat the recurrent models on these
    texts — Alice 1.633 against the LSTM's 1.614 and the GRU's 1.580,
    Kalila 1.940 against 1.951 and 1.938, the English names 2.097 against
    2.028 / 2.056 — and it is clearly worse on the 504 Arabic names (2.77
    against 2.46), where it overfits after nine epochs. It also trains
    1.2–4× more slowly per run. With more capacity and dropout it wins on
    Alice (213 k weights, 1.564); on Kalila the 162 k arabic-gpt (1.883)
    stays slightly behind phase 4's two stacked LSTMs (130 k, 1.863). The
    gradient path is the clear difference: 63 characters back the
    Transformer receives 0.86% (Alice) / 0.29% (Kalila) of the last
    prediction's gradient, against 7.1e-5 / 4.9e-7 along an LSTM's cell
    state and 4.6e-7 / 1.8e-5 for the GRU. At character level and this
    scale the next character depends mostly on the last few, so that reach
    buys little loss — the same conclusion as decision 90, one step
    further.
109. **The heads found are reported, not hoped for.** Every trained model's
    first layer turned into local n-gram detectors (previous character,
    two back, itself, the start of the word), the clearest a head with
    50–64% of its weight on the previous character; the deeper layers'
    heads spread over 14–22 positions. A word-start head appeared in the
    Arabic model's second layer (where Arabic attaches its prefixes). No
    induction ("what came next last time") head formed at these sizes —
    the pattern is measured for every head and stayed within 2 points of
    uniform.
110. **The benchmark is deterministic and was run once, sequentially**, so
    the times are uncontended and the losses reproducible to every digit
    (the LSTM and GRU reproduced phase 4 exactly). The exploration runs
    behind the presets (learning rates, batch, dropout, positions, larger
    configurations) were run two at a time and are reported in decisions
    106 and README, not as benchmark times.

### Phase 6: first public release (v2.0.0)

111. **A model remembers what it was trained on.** `train FILE` stores the
    absolute path of FILE and, for line-per-item text (names), the set of
    training items as sorted 64-bit FNV-1a hashes (`nmz_net_set_data_source`,
    a new optional `data_source` section of the file). `generate --new-only`
    and the "(in the training data)" note then work without `--data`, and
    `show gates` / `show attention` without a text use a 2000-character
    excerpt of the file. Hashes rather than the items keep a model file
    small (8 bytes per name) and do not copy the data into it; a false
    "known" needs a 64-bit collision (about 10⁻¹¹ for 20 000 names). Items
    are compared after the model's own text normalisation and with the
    `--prime` included (before, a primed name was compared without its
    prime and never matched). `--data FILE` still overrides. Older readers
    skip the section (decision 40), and older files load with no source.
112. **`--optimizer adamw` chosen by hand gets Adam's learning rate (0.001)
    and weight decay 0.01** (PyTorch's default) instead of SGD's 0.5 and no
    decay; the Transformer defaults (0.1, decision 94) are unchanged.
113. **The operating system is reached from two places only.**
    `cli/platform.c` holds everything the program needs: terminal detection
    (`isatty` / `_isatty`), terminal width, UTF-8 console output and UTF-8
    `argv` on Windows (`SetConsoleOutputCP(CP_UTF8)`, `CommandLineToArgvW`),
    file names (`_wfopen`), absolute paths (`realpath` / `_wfullpath`) and a
    monotonic clock (`clock_gettime` / `QueryPerformanceCounter`). The
    library stays plain C11 except for file names: on Windows `fopen` reads
    a `char *` name in the ANSI code page, so `nmz__fopen`, `nmz__rename`
    and `nmz__remove` convert the UTF-8 name to UTF-16 with the library's
    own decoder and call `_wfopen` / `_wrename` / `_wremove` — no
    `<windows.h>` in the library. Names are UTF-8 on every system.
114. **CMake 3.21 replaces the Makefile.** 3.21 is the first version that
    passes `/std:c11` to MSVC; everything else (presets, FetchContent,
    `PROJECT_IS_TOP_LEVEL`) is older. The old `make` targets are CMake
    targets: `test` (CTest; a `build` fixture brings the tree up to date
    first, so `--target test` never runs stale binaries), `sanitize` (a
    second tree `build-san/` with ASan + UBSan, then its tests), `bench`,
    `data`, `data-text`. OpenMP is the option `NMZ_OPENMP` on every compiler
    (a compiler without OpenMP gives a warning and a single-threaded
    build); sanitizers are `NMZ_SANITIZE`.
115. **One warning set per compiler family, errors on by default.**
    GCC/Clang: the Makefile's set plus `-Wvla` (MSVC has no VLAs; the code
    had none). MSVC: `/W4 /WX /utf-8` without C4244/C4267/C4305, the
    implicit-narrowing warnings that GCC and Clang only give under
    `-Wconversion`, which was never enabled; `_CRT_SECURE_NO_WARNINGS`
    because the "secure" `fopen_s` family is not portable C11. `/utf-8`
    because the CLI's sources contain Greek letters and Arabic.
116. **The data scripts exist twice, with the same checksums.**
    `get_mnist.sh` / `get_text.sh` for Unix-like systems, `get_mnist.ps1` /
    `get_text.ps1` for Windows (PowerShell 5.1 and 7, built-in cmdlets and
    .NET only); `--target data` picks the right one. Both now also check
    the SHA-256 of what they produce (the decompressed IDX files, the
    prepared `alice.txt` and `kalila.txt`), so a different awk or a
    different port cannot silently change the data the results in README
    were measured on. The PowerShell port of `strip_wikitext.awk` was
    checked against the awk output with a regex port in Python (same
    backtracking semantics as .NET); it runs in the manual `data` workflow,
    not in CI.
117. **Training output says what each number is.** The epoch line labels
    its accuracy `train accuracy` or `val accuracy` (with validation the
    column was the validation accuracy, while the final line reported the
    training accuracy — the "37.7% vs 33.5%" of manual testing). A note
    under the header says that epoch lines re-evaluate whole sets after
    the epoch's updates and that the live bar shows the last batch's loss;
    the final line says "on the training set" and, after early stopping,
    "re-evaluated with the kept weights". The live bar is never wider than
    the terminal and is erased exactly (its drawn width is remembered):
    an 83-column bar erased with 79 spaces left "…0.0s     .0s" behind.
    The training header prints only the active optimizer's settings.
118. **Weight-update tables show the 8 largest |Δ| by default**, largest
    first, after one summary line per matrix (count, mean |Δ|, max |Δ| and
    where); `--full` lists every weight in index order. Δ (an update) is
    now distinct from δ (a backpropagated error) in these tables.
119. **Preset descriptions quote measured times** (one core of the
    i7-7500U, two epochs each): mnist-cnn ~30 s per epoch (the "about a
    minute (naive convolution)" predates im2col), mnist-mlp ~20 s, names /
    names-lstm ~2 s, names-gpt ~1.5 s, char-rnn / char-lstm / char-gpt
    ~9–10 s, arabic-text ~1 min, arabic-gpt ~50 s.
120. **No floating-point contraction (`-ffp-contract=off`).** With FMA,
    `c += a·b` is rounded once instead of twice, and a compiler may fuse it
    in one loop and not in another: on Apple Clang / arm64 the blocked
    matmul then differed from the naive loops in the last bit (and one
    convolution gradient check fell just outside its tolerance). GCC
    already does not contract in ISO C mode; Clang does by default, so the
    flag is set for GCC and Clang. MSVC does not contract under its
    default `/fp:precise`. Bit-identical results across code paths are
    what the KV-cache and blocked-matmul tests rely on (decisions 92, 98);
    across platforms the results agree as well where the libm agrees (the
    XOR quick-mode run converges in 172 epochs with GCC on Linux and with
    MSVC on Windows).
121. **The CLI moved to its own repository with its history**
    ([neuromz-cli](https://github.com/mzprog/neuromz-cli)), the first step
    of splitting the project into `neuromz` (the library, later its CPU and
    CUDA backends), `neuromz-protocol`, `neuromz-server`, `neuromz-cli` and
    `neuromz-web`. `git filter-repo` kept every commit that touched
    `cli/`, the smoke test, the fixtures and the example data and scripts
    the program uses, with `cli/` renamed to `src/`. What stays here: the
    library, its tests, the C examples and benchmarks (`api_xor`,
    `api_mnist`, `bench_conv`, `bench_matmul`), the data scripts (one copy
    of the checksums; the CLI's `data` targets call them), DESIGN and the
    `v1-legacy` tag. The CLI-driven benchmark scripts and the CLI
    walkthroughs of the README moved with the program; this README keeps
    the build, the C API, the performance numbers and a summary of the
    results. The small example datasets are in both repositories (the
    library's tests and the program's smoke test both read them).
122. **The program pins the library by tag.** `neuromz-cli` fetches the
    library with CMake's FetchContent at `NMZ_LIBRARY_TAG` (default the
    release it was tested with, `v2.0.0`), so a checkout of a CLI release
    always builds the same library; `-DNMZ_LOCAL_PATH=../neuromz` builds
    against a working copy and `-DNMZ_USE_INSTALLED=ON` against an
    installed package (`find_package(neuromz 2.0)`, provided by
    `cmake --install`: headers, the static library, `neuromzConfig.cmake`
    with OpenMP as a dependency when the library was built with it). The
    CLI's CI has one job against the library's `master`, to see breakage
    before a release. Library and CLI share version numbers. When the
    library is a subproject, its tests and examples are off and its
    warnings are not errors (a newer compiler must not break a user's
    build); its own CI keeps `-Werror`. *(Superseded by decisions 170 and
    172: versions move in lockstep by MAJOR only, and the program pins the
    library by commit SHA.)*
123. **The library's regressions run without the CLI.** CTest runs the unit
    tests, `examples/api_xor.c` (fails if quick-mode or hand-built XOR does
    not converge) and `examples/api_mnist.c` (the mnist-cnn architecture,
    one epoch on 20 000 images, at least 95% test accuracy; 96.6% measured;
    exit 77 = skipped when the data has not been downloaded), and
    `tests/package` checks in CI that an installed library is usable via
    `find_package`. XOR+AND, Iris and the text models stay covered by the
    unit tests (decisions 85, 107 and the fixtures).
124. **Release v2.0.0, MIT licence.** Both repositories carry the MIT
    licence (copyright Mohamad Zbib), a CHANGELOG in the Keep a Changelog
    format, and the same version number. The library's `master` gets `v2`
    merged (no squash: the phase history is the documentation of how the
    engine grew); tags `v2.0.0` in both repositories. Before publishing,
    both repositories were checked for tracked datasets, models (only the
    small `tests/data/*.nmz` fixtures are tracked), build outputs and
    secrets. The contact address in `legacy/` is the v1 code's own and was
    already public. *(The tags and releases were withdrawn: decision 169.)*
125. **The GitHub repository is `mzprog/neuromz`** (renamed from
    `NeuroMZ` with `gh repo rename` at the release; GitHub redirects the
    old URL, and the names of the planned repositories are lower case too).
    Both repositories have a `.gitattributes` with `* text=auto eol=lf`:
    Git for Windows checks text out with CRLF by default, which changed the
    bytes of the example data on Windows — the library's loader already
    reads CRLF as LF, but the CLI's text excerpts (`show gates --data`,
    `compare`) did not; they now do, and checkouts are identical anyway.
    The PowerShell scripts must be ASCII (CI checks it): Windows
    PowerShell 5.1 reads a script without a BOM in the ANSI code page, and
    the Arabic words of one regex had been written as letters instead of
    `\uXXXX` escapes; hashing uses .NET because `Get-FileHash` does not
    load in 5.1 started from 7.
126. **A patch release, not a moved tag.** The PowerShell problems above
    were found by the first run of the manual `data` workflow, minutes
    after `v2.0.0` was published. Published tags are not rewritten:
    `v2.0.1` carries the fix, and `neuromz-cli` 2.0.1 pins it (its data
    targets run the library's scripts from the fetched release). *(Withdrawn
    with the other tags: decision 169.)*

### Release 2.1: device backends (Step A: the backend layer and the CPU backend)

127. **A backend is a table of ops; fused kernels are optional.** The table
    (`nmz_backend`, `neuromz_backend.h`) has the memory functions and about
    fifty required ops the layers are written in: GEMM with transpose
    flags and row strides, element-wise ops, activations and their
    derivatives, softmax and the fused cross-entropy, reductions, im2col /
    col2im, pooling, dropout masks, embeddings and positions, LayerNorm,
    the attention core, one time step of each recurrent cell, the
    optimizer updates, the clipping norm, normalisation and the training
    loop's gathers. Ten fused layer kernels (dense, conv2d, rnn, lstm and
    gru, forward and backward) may be NULL: a layer then composes the same
    math from the required ops. Each layer therefore has two paths, the
    fused call and the composition; the composition is what a GPU runs,
    written once in the layer for every device. The granularity was chosen
    by the CPU: v2.0.1's dense, convolution and recurrent loops keep
    intermediate sums in double that a GEMM-then-activation split would
    round to float in between, so bit-identity needs them as one kernel;
    every other layer's v2.0.1 code already was a sequence of GEMMs and
    simple loops, which became ops one for one. A recurrent sequence is
    one fused kernel, as in cuDNN: a backend can then pick its own
    schedule (the CPU walks each row through all its steps; the
    composition does the input product of all steps at once, one
    recurrent product and one cell op per step, and the weight gradients
    of all steps as single GEMMs after the loop).
128. **The CPU backend is v2.0.1, bit for bit.** Its ops are the old loops,
    moved into `backend_cpu.c` or left next to their layer as `nmz__cpu_*`
    kernels; the CPU path through a layer is the old arithmetic with the
    old operation order. Verified three ways: the 87 unit tests pass with
    unchanged numbers; a probe program (public API only) that trains a
    model of every layer type (XOR quick mode, Iris with Adam/patience and
    with SGD/clipping/step schedule, a CNN with both convolution
    algorithms, RNN/LSTM/GRU with carried states and dropout, a tied
    Transformer with AdamW and warm-up, the Transformer parts), records a
    traced step and a gradient check, generates text (KV cache and no
    cache) and loads the four fixtures gives the same output as v2.0.1 and
    11 byte-identical model files — in the single-threaded and the OpenMP
    build; and the benchmarks are no slower (im2col 4.32 → 4.17 s, naive
    convolution 13.2 → 10.6 s, a char-LSTM epoch 6.80 → 6.53 s, a
    char-GPT epoch 8.64 → 8.45 s: plain pointers into the kernels let MSVC
    optimise the inner loops better).
129. **A tensor keeps its host data and, once a device computes on it, a
    device copy plus a note of which is newer** (Caffe's synced memory).
    `nmz_tensor` gained one pointer, `dev`; `data` stays host memory.
    `nmz__r/w/u(be, t)` (public: `nmz_tensor_ptr`) return the tensor's
    data in a backend's memory for reading, overwriting or updating, move
    data only when that copy is out of date, and mark the other copy
    stale after a write; for a host tensor on the CPU they are one test.
    A device copy is allocated on first use; `nmz_tensor_reshape` drops one
    that became too small (contents are unspecified on growth anyway),
    `nmz_tensor_copy` and `nmz_tensor_zero` work where the newest data is.
    Device-only tensors were the alternative, and would have broken the
    public API: `nmz_layer_param_value(l, i)->data[k] = …` (the unit tests
    set hand-computed weights that way), `nmz_net_forward`'s output,
    trace events and the CLI all read `data` directly.
130. **What the public API hands out is current on the host at the time of
    the call.** `nmz_net_forward`/`_mode` (the output), `nmz_net_activation`,
    `nmz_net_activation_grad`, `nmz_net_input_grad`, every trace item and
    `nmz_layer_param_value`/`_grad` bring their tensor to the host; the
    parameter accessors also mark the host copy as the newer one, because
    the caller may write. A pointer kept across later computation can be
    stale: ask again. Internally the engine uses `nmz__param` (no
    synchronisation), so counting parameters, saving or clipping never
    moves data that does not have to move. A caller's input and target
    are copied into the net, never given device copies of their own (the
    caller owns those structs and may free them with `free`).
131. **Layers declare `NMZ_LAYER_BACKEND`.** All built-in layers compute
    through `ctx->backend` (a field appended to `nmz_ctx`). A layer table
    without the flag — one written for v2.0 that reads `->data` — still
    runs on a device: the engine brings its input, output gradient and
    parameters to the host before the call, marks its output, input
    gradient and parameter gradients as changed there, and gives it the
    CPU backend in its context. Tested with such a layer inside a net on a
    device (the result equals the host run bit for bit).
132. **The selection is process-wide, the default is the CPU.** Selecting a
    backend is the library's one piece of global state besides the
    thread-local error message: a device is a property of the process
    (one CUDA context), and `nmz_backend_select` is called once at start
    by a program (`--device`) more often than per net. A net computes on
    the backend selected when it runs: entry points that compute look at
    the selection, and a net that moves to the CPU brings every tensor
    home and frees its device memory. Model files never record a device.
    "auto" picks CUDA when it is built in and a usable GPU is found and
    otherwise the CPU, and its note says which and why ("auto: no usable
    CUDA device (…), using the CPU"): the library does not print, so the
    one clear message is the note, which the CLI prints.
133. **The generic compositions and the device data path are tested on
    every CI runner, without a GPU.** Two backends do it: `cpu-generic`
    (the CPU's ops with no fused kernels: the compositions a GPU runs) is
    built in and selectable; a fake device registered by the test through
    the public API (`nmz_backend_register`) uses the same ops on memory of
    its own, with explicit copies, memory poisoned with NaN when
    allocated, and an optional limit. cpu-generic agrees with the CPU to
    2.4·10⁻⁷ relative on every layer type (outputs, all gradients); the
    fake device must give cpu-generic's bits exactly — any missed or stale
    copy would show — for passes, gradient checks, training with the data
    set on the device, moving a net mid-training, generation with and
    without the KV cache, traced values and a host-only layer.
134. **Token ids are checked on the host before a device sees them.** The
    CPU's embedding kernel reports "token id 7.5 is not an integer in
    0..64"; a kernel cannot. On a device the net checks a caller's input
    on the host before copying it, and training checks the whole data set
    once before it goes to the device.
135. **Running out of device memory is a clean error, and the net lets go
    of its buffers.** An allocation that fails returns `NMZ_ERR_NOMEM`
    with a message that says how much was needed, what is in use and what
    to try (a smaller batch); nothing crashes and the device stays usable.
    Training and evaluation that fail this way free the activations and
    every layer's caches on the device, so a retry with a smaller batch in
    the same process starts from nothing. For that the layer table gained
    one more optional entry, `buffers(l, out, max)`: the layer's tensors
    other than its parameters (caches, work space, carried state). The
    same list lets a net that moves back to the CPU free all its device
    memory.
136. **On a device the training data stays on the device.** A run copies
    the data set (and a separate validation set) to the device once, the
    epoch's shuffled order once per epoch, and gathers every batch there
    (`gather_rows`, `onehot` for text targets); evaluation counts correct
    predictions on the device (`count_correct`). What comes back during an
    epoch is the batch loss (and, with clipping, the gradient norm), which
    the loop needs for its NaN check, the clipping decision and the
    `on_batch` report; the epoch's metrics; nothing else. A data set too
    large for the device falls back to gathering batches on the host and
    copying them one at a time.
137. **Traces work on any device, with the same events in the same order.**
    `nmz_trace_emit` brings every item to the host before the callback.
    The recurrent layers used to emit their per-step backward events from
    inside the time loop; the loop now lives in a kernel, so the kernels
    record those values in `[B, T, ·]` buffers (`nmz_seq_record`) and the
    layer emits the same events, with the same numbers, after the loop.
    The fake device's traced numbers equal cpu-generic's.

### Release 2.1, Steps B and C: the CUDA backend and its tests

138. **The CUDA backend is a build option and one CUDA file behind a C
    ABI.** `-DNMZ_CUDA=ON` (off by default) compiles
    `src/backends/cuda/backend_cuda.cu` with nvcc. The C sources see one function,
    `nmz__cuda_backend()`, declared `extern "C"`, which returns the filled
    table; nothing of CUDA appears in a public header (`nmz_device_info` is
    a plain struct), so a program using the library is still plain C and
    needs no CUDA header. The file is CUDA C++ only as far as nvcc needs it
    (kernel launches, `__global__`); it uses no C++ library. Rejected: the
    driver API with PTX loaded by hand (no `<<< >>>`, a lot of loading code
    for nothing) and NVRTC (a JIT compiler as a run-time dependency).
139. **Architectures: the building machine's GPU by default, machine code
    plus PTX for each listed one.** `NMZ_CUDA_ARCHITECTURES` defaults to
    what `nvidia-smi --query-gpu=compute_cap` reports, else 75 (Turing,
    the oldest architecture CUDA 13 compiles for). Every entry is compiled
    to SASS and PTX, so a newer GPU runs the library through the driver's
    JIT (a slower first start, then full speed). A binary for others:
    `-DNMZ_CUDA_ARCHITECTURES="75;86;89;120"` (Turing, Ampere, Ada,
    consumer Blackwell; add 80 and 90 for data-centre parts). The lowest
    entry is compiled in as `NMZ_CUDA_MIN_CC`; `init` refuses an older GPU
    with a message naming the option, and launches a probe kernel, so a GPU
    the binary has no code for is found at selection rather than in the
    first training step.
140. **A CUDA build starts on any machine, and selection never crashes.**
    The CUDA runtime is linked statically (it finds the driver at run time
    and reports a missing or old one as an error code); cuBLAS is loaded
    with `LoadLibrary`/`dlopen` when the backend initialises
    (`cublas64_13.dll` / `libcublas.so.13`, the toolkit's major version;
    on Windows also from `%CUDA_PATH%\bin\x64` and `\bin`), so the program
    has no load-time dependency on the driver or on cuBLAS. The few cuBLAS
    declarations used (a handle, an operation enum, a status, three
    functions) are written out instead of including `cublas_v2.h`, so
    building needs only nvcc and the runtime — the CI jobs install exactly
    those. Initialisation is lazy (the first `select` or `query` of
    "cuda") and checks, in order: driver present, driver new enough, a
    device, its compute capability, the probe kernel, cuBLAS, then creates
    the stream, cuBLAS handle and pinned buffers. Any failure becomes the
    reason ("no NVIDIA driver is installed", "the NVIDIA driver supports
    CUDA 12.4, this library needs 13.0: update the driver", "the cuBLAS
    library (cublas64_13.dll) was not found: …"), is remembered, and is
    what "cuda" fails with and what "auto" prints when it falls back.
    Tested on the CI runners, which have no GPU: the CUDA builds pass the
    CPU suite, the `gpu` tests report "skipped" (exit 77), and
    `unit_no_gpu` (the same build with `CUDA_VISIBLE_DEVICES=-1`) checks
    the fallback and its note.
141. **The CUDA backend is tested against the CPU at three levels, with
    stated tolerances.** `test_gpu` (ctest `gpu`, label `gpu`): every
    required op on random inputs and many shapes — sizes 1, odd, prime,
    above the block and warp sizes, row strides, every GEMM flag; every
    layer type's forward and backward against the CPU; the gradient checks
    of every layer type on the GPU; traces (the same events, the values
    within tolerance); the KV cache; moving nets between devices; two GPU
    runs giving the same bits; running out of memory. `test_gpu --parity`
    (ctest `gpu_parity`): XOR, Iris, the MNIST CNN, the names RNN, the
    Alice LSTM and a small Transformer trained on both devices reach the
    same quality. Without a usable GPU both exit 77 and CTest reports them
    skipped. Tolerances, as largest |gpu − cpu| over largest |cpu| of a
    result: 0 for data movement, element-wise +, ×, gathers, one-hot,
    im2col, pooling, normalisation and counts (the same float operations
    in the same order); 1e-6 for reductions and the optimizers (both sum
    in double, in different orders); 2e-6 for transcendental functions,
    softmax, losses, LayerNorm and the recurrent cells (CUDA's `expf`,
    `tanhf`, `erff` are float functions within 2 ulp; the CPU computes in
    double and rounds once) and col2im (another summation order); 1e-5 for
    matrix products and attention (cuBLAS accumulates in its own order and
    blocking); 1e-4 for whole layers and models, where all of these
    compound. The largest errors measured: GEMM 1.2·10⁻⁶, GELU backward
    3.4·10⁻⁷, attention backward 3·10⁻⁷, any layer ≤ 1·10⁻⁶. Results:
    15 tests and 1369 checks pass; parity in the README.
142. **The library caps its device memory at what was free when the device
    was initialised.** On Windows the display driver (WDDM) lets
    `cudaMalloc` succeed far beyond the card — 16 GB on this 6 GB GTX 1660
    Ti — by paging device memory to the host, and training then slows
    to a crawl instead of failing. So `alloc` refuses
    beyond a cap with `NMZ_ERR_NOMEM` and a message (what was needed, what
    is held, the cap, "try a smaller batch size"); the cap defaults to the
    free memory at initialisation and is changed with
    `nmz_backend_memory_limit(bytes)` or `NMZ_CUDA_MEMORY` (MiB) at start.
    Every allocation is recorded in a hash table (pointer → size), which
    gives `mem_used` and `mem_peak` in `nmz_device_info`; these are the
    VRAM numbers in the README. On Linux the cap only makes the error
    message friendlier: the driver fails by itself.
143. **One stream, no waiting until a number is needed.** Kernels, cuBLAS
    calls and copies go to one stream, in order. An op that produces a
    scalar for the host (a loss, a squared norm, a count) queues a copy
    into pinned host memory and records where the value belongs; the value
    is valid after `sync`, which the engine calls when it reads one (up to
    64 may be pending; a 65th syncs first). A training step therefore
    waits for the batch loss and, with clipping, the gradient norm, and
    nothing else; evaluation queues the results of all its chunks and
    waits once per data set.
144. **GEMMs in cuBLAS, everything else in the library's own kernels, all
    of it deterministic.** Row-major products are cuBLAS's column-major
    products with the operands swapped (Cᵀ = Bᵀ·Aᵀ), in FP32 (Turing has
    no TF32 or BF16 tensor cores to tempt anyone). Reductions are two
    passes in double: each block writes a partial sum, one block adds the
    partials in a fixed order, so the same run gives the same bits every
    time. Atomics, whose order varies, appear in two places only: the
    embedding gradient when vocabulary × tokens exceeds 2²⁴ (a
    deterministic version would need a sort; for the models here the
    deterministic kernel runs), and the positional-encoding gradient when
    the rows of a batch start at different positions (generation, not
    training). The test of decision 141 checks that two GPU trainings
    write identical model files.
145. **No fused multiply-add in the kernels (`--fmad=false`)**, as on the
    CPU (decision 120). The optimizer updates then round exactly as the
    CPU's (the op tests find the momentum step bit-identical and Adam,
    computed in double on both, within 1e-6), and the element-wise ops differ
    from the CPU only where CUDA's math library does. cuBLAS keeps its own
    FMA, which is why products get 1e-5.
146. **On CUDA a recurrent sequence is one kernel launch.** The
    composition (decision 127) launches a recurrent GEMM and one to three
    cell kernels per time step; at the sizes of the presets (H = 64,
    batches of 32) each launch does almost nothing and costs 10–15 µs on
    Windows, so the Alice LSTM spent its time in launches. The CUDA
    backend implements the fused sequence kernels: the input product of
    all steps is one cuBLAS GEMM, then one thread block per batch row walks
    all T steps with its state in shared memory, reading W_h from global
    memory (cached in L2), and the backward pass is the mirror image with
    the weight gradients as single GEMMs after the loop. A block holds at
    most 1024 threads, one per gate unit, so the kernels serve RNN with
    H ≤ 1024, GRU with H ≤ 512 and LSTM with H ≤ 256. For larger layers
    they decline (`NMZ_ERR_UNSUPPORTED` before touching anything, a rule
    added to the table's contract) and the layer composes the step-by-step
    version, where the per-step GEMMs are large enough to keep the GPU
    busy. Both paths are tested on the GPU.
147. **Attention uses batched cuBLAS products for training, warp kernels
    for generation.** For query blocks of 16 positions or more, for each
    batch row, the scores of all heads are one strided batched GEMM
    (S = Q·Kᵀ/√d over all keys), a kernel applies the causal softmax
    (zeroing the future), and a second batched GEMM gives P·V; the
    backward pass is four batched GEMMs around a softmax-backward kernel.
    The masked half of S is computed and discarded. Each batched call
    covers one head for all rows (or one row for all heads, when there are
    more heads than rows): a first version made one call per row, which
    at batch 32 meant about 190 launches per layer and step and made the
    small models slower than with the warp kernels. Measured against
    warp kernels for every length: about even for the small models (0.53
    vs 0.47 s per epoch for the 32k Transformer at T = 128, 1.04 vs 1.10 s
    for the 213k one) and 1.7× faster for the 25M one at T = 256 (8.9 vs
    15.2 s of updates per epoch), so the products start at T = 16. Short
    blocks — generation with the KV cache, one new position at a time —
    run one warp per query row in a single launch.
148. **Dropout masks on a device come from a counter-based generator keyed
    by the net's PRNG.** Each mask takes two numbers from the net's PCG32
    and hashes key + element index (SplitMix64's finaliser) in parallel,
    so a run on the GPU is reproducible and the net's random stream
    advances the same way per mask; but the masks are not the CPU's (which
    draws one PCG32 number per element, in order). With dropout the two
    devices therefore train along different random paths of the same
    distribution: parity compares quality, not bits.
149. **On a device, evaluation chunks are no larger than the training
    batch.** A host evaluation runs 64 rows at a time; on the GPU the
    largest Transformer trained at batch 16 and then ran out of memory in
    evaluation, because 64 rows of activations (attention weights grow
    with T²) did not fit beside the optimizer state. Evaluation now uses at
    most the training batch, so what trained also evaluates.
150. **Model files do not know the device.** Saving brings the parameters
    and optimizer moments to the host; loading creates host tensors that
    move to a device on first use. Tested: a model trained on the GPU,
    saved, loaded on the CPU, predicts what the GPU predicts (within 1e-5)
    and continues training on the CPU from the GPU's optimizer state; the
    same loaded net, moved to the GPU, predicts the same. Loading never
    touches a device, so a CPU-trained file is the same case.
151. **CI compiles the CUDA backend on Linux (GCC) and Windows (MSVC,
    Ninja)** with CUDA 13.5's redistributable archives (nvcc, NVVM, the
    runtime, CCCL headers — no installer), with warnings as errors in the
    CUDA code too, and runs the whole test suite there without a GPU
    (decision 140). The GPU tests run on the one machine with a GPU, before
    a release.
152. **What the GPU is worth here, measured, including where it is not.**
    Intel Core i5-8500 (6 cores) and a GTX 1660 Ti (6 GB, Turing, no
    tensor cores), Windows 11, MSVC 19.52, CUDA 13.5, driver 621.40;
    `bench_device`, time per epoch (updates and the evaluation of the
    training and validation sets), README "On the GPU". The GPU is 10× on
    the MNIST CNN (24.3 → 2.35 s), 9.5× on the Alice LSTM (6.67 → 0.70 s),
    16× on the 32k Transformer (8.55 → 0.54 s; 7.6× against 6 OpenMP
    threads), 33× on the 213k one (33.9 → 1.04 s; 13× against 6 threads),
    and about 240× on a 25M-parameter Transformer (8 blocks of 512,
    context 256, batch 16, 3.5 GB of the 6 GB at its peak): 8.9 s of
    updates per epoch against an extrapolated 36 min on one core and
    8.7 min on six. Where it does not help: XOR trains in 0.00 s on the CPU
    and 0.15 s on the GPU, Iris in 0.01 s and 0.42 s — the device's start
    and one launch per op cost more than the arithmetic of such nets, so
    they belong on the CPU (the library's default; "auto" is a choice).
    The small models are launch-bound on the GPU too: the LSTM's 0.70 s
    epoch is 0.12 s of updates and 0.58 s of evaluation, which runs the
    16 text streams step by step (the fused kernel serves training; the
    evaluation passes are short and many), and the 32k Transformer's
    0.54 s is near the floor of a few hundred launches per batch at
    10–15 µs each under WDDM. OpenMP speeds up only what goes through the
    blocked product and the attention heads: the Transformers (2.1–2.5×
    on six threads) but not the CNN or the LSTM, whose CPU kernels are
    single-threaded loops.
153. **Release 2.1.0 for both repositories.** A minor version: everything
    of 2.0 still compiles and behaves the same on the CPU, and the
    additions are the device API, `neuromz_backend.h` and the optional
    layer-table entry. `nmz_tensor`, `nmz_ctx` and `nmz_layer_ops` grew
    by a pointer each, so code built against 2.0 must be recompiled (the
    library is a static library by default, which a program rebuilds with
    it anyway). The CLI 2.1.0 pins `v2.1.0` and adds `--device`.
    *(Withdrawn with the other tags: decision 169.)*

### Release 2.1, Step D: devices in the program

154. **The program's default is `--device auto`; the library's stays the
    CPU.** A program chooses for its user (decision 132). A plain build has
    no CUDA, so there "auto" is the CPU and every walkthrough's numbers
    stay bit for bit what they were; whoever builds with `-DNMZ_CUDA=ON`
    asked for the GPU, so "auto" takes it when there is a usable one. The
    output never hides the choice: `new` lists `device cuda [auto] NVIDIA
    GeForce GTX 1660 Ti, 6144 MiB: a usable GPU was found (--device cpu
    for the CPU)` with the other settings, `train` prints it in its header,
    and a fallback prints the library's reason ("no usable CUDA device (no
    NVIDIA driver is installed), using the CPU"). An explicit `--device
    cuda` that cannot be used is an error with that reason, not a silent
    fallback.
155. **The device is the session's, not the model's.** Model files record
    no device (decision 150), so `set --device` changes the shell, works
    without a network, and checks the device at once (reporting it or the
    reason it cannot be used, and keeping the old one then). `train …
    --device D` follows `train`'s rule that options override for one run;
    `new … --device D` sets the session's (new creates its network);
    one-shot `--device D` anywhere on the line applies to that command,
    except after `set`, which reports the device itself.
156. **The device is selected only when a command computes.** `help`,
    `load`, `save` or `show params` never initialise a GPU (that costs a
    few hundred milliseconds and a driver call); `new`, `train`, `test`,
    `predict`, `trace`, `step`, `gradcheck`, `generate`, `compare` and the
    `show` views that run the network select it first. `show device` lists
    the device, why it was chosen, the GPU's compute capability and memory
    (total, free, held by the program now and at most, the cap), and which
    devices the build can use.
157. **The program is honest about small networks.** `train` on a GPU
    reports the GPU memory used at the end, and for a network under 5000
    weights notes that the CPU is usually faster (decision 152: Iris
    trains in 0.42 s on the GPU, 0.01 s on the CPU). "auto" does not switch
    devices by size: a choice that depends on a threshold would be harder
    to predict than a note. The smoke test covers devices in every build:
    without a usable GPU it checks the fallback and the clean failure of
    `--device cuda`; with one it trains on the GPU, loads the file on the
    CPU, runs gradient checks and traces on the GPU and exhausts a small
    memory cap — and in a CUDA build with a GPU the whole script, every
    model type and view, runs on the GPU.

### Release 2.2: threads, models in words, remote mode

158. **Nets on several threads at once; the selection and the CUDA state
    per thread.** A server runs jobs in parallel threads, each with its own
    nmz_net. The audit found the library's state already per net, the
    error message thread-local, and three shared things: the backend
    registry (lazy initialisation), the process-wide selection, and the
    CUDA backend's stream, cuBLAS handle, work buffers and pending
    scalars. The registry and the selection now sit behind one lock (SRW
    lock / pthread mutex; the library links Threads on POSIX), and a
    thread may select a backend for itself (`nmz_backend_select_thread`),
    which wins over the process-wide one in that thread only — a worker
    runs its job on its job's device. The CUDA backend shares the device
    context, cuBLAS and the allocation table (a mutex) and gives every
    host thread its own stream, cuBLAS handle, pinned slots and work
    buffers, created on the thread's first op and released when it ends:
    nets on different threads run side by side on the GPU and never see
    each other's buffers. The rules are in `neuromz.h`: a net, dataset,
    vocabulary or recorder belongs to one thread at a time and may move
    between calls (after `nmz_backend_sync` if the last call only queued
    device work). Tested: six nets of four kinds trained in six threads
    give byte-identical model files to sequential runs; three GPU jobs and
    a CPU job at once give the files of sequential runs; a thread's
    selection does not leak; errors stay per thread; eight threads call
    the registry concurrently. CPU results are bit-identical to 2.1.0 (the
    probe of decision 128: 75 lines and 11 model files).
159. **Models described in words belong to the library.** The program's
    `new` — the layer grammar, the presets, the explained defaults — was
    the only place that turned a description into a model, and the
    server must build exactly the same models (and the web client show
    the same explanations). It moved to the library as `nmz_model_new`
    (the arguments of `new`, an explanation line callback, a data-path
    callback so a server can map dataset names to its files, and two
    hooks the program uses for its device line), with
    `nmz_model_format`, the preset list, `nmz_train_option` (the training
    options as the program spells them) and `nmz_train_describe` (the
    configuration in one line). The library still never prints. Moving
    rather than rewriting kept every message: the program's `new` prints
    byte for byte what it printed before (43 cases: presets, specs, text
    and Transformer models, 15 errors; stdout, stderr and status).
160. **Progress and stopping use the callbacks that exist.** `on_batch`
    and `on_epoch` already let a caller stop training (a non-zero return,
    `res.stopped`); a server's cancel returns non-zero from `on_batch`, so
    training stops after the current batch with the weights of the
    batches done. Now tested: stopped after three batches, the weights
    equal a one-epoch run over the same three batches, bit for bit.
161. **In remote mode the current model lives on the server.** The program
    keeps one model; in remote mode it is a model on a neuromz-server,
    named, and commands act on it there: `new` builds it on the server
    (which explains it with the library's lines, decision 159), `load
    FILE` uploads a file and `load NAME` picks a server model, `save FILE`
    downloads it (`-m`/`-o` work the same way in one-shot use), and
    `train`, `test`, `predict`, `generate` and `trace` compute on the
    server. The views (`show`, and the printing of a trace) download the
    model and use the program's own printers, so remote output reads like
    local output; the trace's numbers come from the server's events. Every
    command says which server it used, and the shell's prompt names the
    server and the model.
162. **Profiles in client.conf; local mode unchanged.** `client.conf`
    (Linux `~/.config/neuromz/`, Windows `%APPDATA%\NeuroMZ\`, or
    `$NEUROMZ_CLIENT_CONFIG`) holds named profiles: `mode = local`, or
    `host`, `port`, `token`, `save`; `default = NAME` picks one when no
    `--profile` is given. `--host` and `--token` override. Without a
    file, or with a local profile, the program is exactly what it was:
    the smoke test runs unchanged in local mode and passes.
163. **Data goes to the server once.** A local data file a remote command
    needs (CSV, text, MNIST's IDX pair) is uploaded as a dataset named by
    its file name and SHA-256 (`xor.csv` becomes `xor-csv-` and ten hex
    digits); a file the server already has is not sent again (its
    `sha256` answers). The program counts samples from 1, the protocol
    from 0: the program converts.
164. **Remote training streams the server's events.** `train` starts a job
    with the program's own option arguments (the server parses them with
    the same library parser, so the same options mean the same thing and
    a bad one gets the same message) and prints the server's epoch events
    with the local epoch line. With `save = client` on a stored model the
    result is a new client model (`NAME.jID`), which becomes the current
    model.
165. **Some commands stay local.** `step`, `gradcheck`, `compare`,
    `reinit` and `set` (except `set --device`) change or examine a model
    in ways the protocol 1.0 does not cover; in remote mode they say so
    and suggest `save FILE` and a local profile. Plain HTTP only: TLS is
    a reverse proxy's job (the server's README).

### Program 2.3: the remote mode over protocol 2

The protocol's owner replaced HTTP with a binary protocol of its own
(neuromz-protocol 2.0.0, its decisions P18–P37); neuromz-server 0.2.0
speaks only that. The program follows; the library does not change.

166. **The remote mode speaks protocol 2 through `nmzp`; nothing else
    changes for its user.** The same profiles, flags, commands, messages
    and outputs: a request is a MessagePack map instead of a JSON body, a
    file goes in DATA frames with its SHA-256 instead of an HTTP body, and
    `train` follows the job through a subscription on the same connection
    instead of a second HTTP stream (decision 164 otherwise stands). One
    connection serves a whole run of the program (a shell session keeps
    it, and reconnects if the server closed it as idle). `host` is
    `HOST[:PORT]`; a URL (`http://…`, a protocol 1 address) is refused with
    a message that says so. The token is proved in the handshake and
    never sent; the server's proof is checked, and a program that holds a
    token refuses a server that offers no authentication, since an
    attacker on the path could otherwise pose as the server.

167. **The program has its own version from 2.3.** Until 2.2 the program
    and the library shared version numbers (decision 122). A change of the program alone — its remote mode — should
    not release a library whose code did not change, so the program is
    2.3.0 against library 2.2.0; `neuromz --version` names the program,
    the library and the protocol (`neuromz 2.3.0 (library 2.2.0, remote
    protocol 2.0)`), and `NMZ_LIBRARY_TAG` still pins the library.
    *(Superseded by decisions 169–172: every repository is `2.0.0-dev`
    until the release, `--version` reads `neuromz-cli 2.0.0-dev (library
    2.0.0-dev, wire protocol 2)`, and `NMZ_LIBRARY_REF` pins a commit.)*

168. **Local mode stays byte for byte.** The commands that run locally are
    untouched; their output and the model files they write are compared
    with 2.2.0's in the release checks (the same text, the same bytes).

### Experiments: CIFAR-10, byte-level BPE, GPT-2 (2026-11-28)

The owner's experiments (NeuroMZ against PyTorch on CIFAR-10, a GPT
trained from scratch, GPT-2 imported) needed four things the library did
not have. Each is plain C11 on the existing layers.

174. **A byte-level BPE tokenizer, GPT-2's scheme exactly.** Characters
    are the right unit for a teaching model of names, but a vocabulary of
    words and pieces is what makes a GPT of a few million parameters write
    stories, and what GPT-2 itself reads. `bpe.c` implements GPT-2's
    byte-level BPE: the text is cut into pre-tokens with GPT-2's pattern
    (`'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`,
    written out by hand: the letter and number classes are tables generated
    from Unicode 15.1, `unicode_tables.h`, white space is the White_Space
    property); each pre-token starts as its bytes (256 base tokens: any
    text, Arabic or invalid UTF-8 included, is encodable and decodes byte
    for byte); the merge of lowest rank among adjacent pairs is applied
    everywhere in the piece until none is left; special tokens
    (`<|endoftext|>`) are matched literally first when the caller allows
    them. Training counts the corpus's pre-tokens and merges the most
    frequent pair (ties: the smaller pair of ids) with per-word count
    updates and a lazy heap; it stops early when no pair occurs twice.
    GPT-2's files (`vocab.json` through GPT-2's byte-to-character map,
    `merges.txt` in rank order) load and save, so GPT-2's tokenizer works
    here and ours works with GPT-2 tools; on GPT-2's own vocabulary the ids
    equal Hugging Face's (English, code, Arabic, emoji, CJK, tabs). A model
    stores its tokenizer in a new optional section `bpe` of the file (older
    readers skip it). A net has a vocabulary or a tokenizer; with one, text
    datasets are token ids, `generate` counts tokens and stops at
    `<|endoftext|>` with `stop_at_end`, and a stop text (`nmz_gen_opts.stop`)
    ends the output where it appears. `new text … --bpe N` learns a
    tokenizer of N tokens from `--data`; `--tokenizer DIR|FILE.nmz` takes
    GPT-2's files or a model's.

175. **safetensors, read in C.** Hugging Face publishes weights as
    `.safetensors`: a JSON header (names, dtypes, shapes, offsets) and the
    raw little-endian tensors. `safetensors.c` parses the header (strings
    with escapes, nested values skipped, every tensor checked to lie inside
    the file with the size its shape says), reads one tensor at a time and
    widens F16 (IEEE half, subnormals, infinities and NaN included) and
    BF16 exactly to float32. Offsets past 2 GiB go through the portability
    layer (`nmz__fseek64`, decision 173).

176. **GPT-2 imported with its own arithmetic.** `nmz_import_gpt2` builds
    the net GPT-2 is — embedding, learned positions, pre-LN blocks with
    the fused `[q | k | v]` projection, a final LayerNorm, the head tied to
    the embedding — and copies every tensor after checking its shape.
    Three things were added for it: the activation `gelu_tanh` (GPT-2's
    approximation of GELU, `gelu_new`; the exact `gelu` stays the default
    of `block`), the tied output without bias (`vocab:tied:nobias`, flagged
    in the top bit of the saved vocabulary size so files of models with a
    bias are unchanged), and nothing else: GPT-2's Conv1D stores weights
    `[in, out]` (the transpose of `torch.nn.Linear`), which is NeuroMZ's
    dense layout, and its heads lie in the same columns, so the tensors are
    copied as they are. LayerNorm's ε is 1e-5 in both. Measured on five
    prompts: logits within 3–8·10⁻⁴ of PyTorch + transformers on the CPU
    and 0.5–8·10⁻⁴ on the GPU (relative 10⁻⁵), the same arg-max at every
    position, and the same greedy continuation.

177. **CIFAR-10, and two presets for it.** `nmz_dataset_load_cifar10`
    reads the binary batches (a label byte and the red, green and blue
    32×32 planes: exactly a `[3, 32, 32]` sample), raw 0..255 like MNIST,
    with the ten class names; `scripts/get_cifar10.sh|.ps1` download the
    archive, check its published MD5 and each batch's SHA-256
    (`--target data-cifar10`). `cifar10-cnn` is `mnist-cnn` on 3×32×32;
    `cifar10-vgg` three stages of two padded 3×3 convolutions (64, 128,
    256 channels), a dense layer of 256 and dropout 0.5 — 2.2 M weights,
    minutes per epoch on a GPU. It has no batch normalisation: with He
    initialisation and Adam it trains without (≈ 70% test accuracy after
    two epochs), so batch normalisation stays deferred.

178. **Convolutions use the threads too, and the GPU's index arithmetic is
    32-bit.** The comparison with PyTorch on CIFAR-10 found two slow spots.
    (1) The CPU convolution kernels were single-threaded loops, so an
    OpenMP build trained a CNN no faster than one thread (decision 152
    said so). They now share the work of one sample among the threads —
    im2col by rows, the forward product and the weight gradient by filters,
    dcol by rows, col2im by input channels — while the samples stay in
    order; each number is still computed by one thread in the order of the
    single-threaded loops, so results are bit-identical with any number of
    threads (test `layers/conv_cpu_threads_bit_identical` compares against
    the previous loops with `memcmp`; model files and training runs are
    unchanged). cifar10-vgg on six threads: 43.3 samples/s instead of 10.2
    (4.3×); the small cifar10-cnn gains less (26.3 s per epoch instead of
    32.2 s), its layers being too small to share well. (2) On the GPU the
    convolution's helper kernels (im2col, col2im, the transposes, the bias,
    max-pooling) took a third of the time, decomposing 64-bit flat indices
    with 64-bit divisions, which the GPU emulates. They are templates on the
    index type now and run with 32-bit indices whenever every index fits in
    31 bits: im2col 851 → 567 ms in 100 cifar10-vgg batches, an epoch
    32.9 → 30.2 s, results bit-identical. The rest of the gap to cuDNN
    (9.6–10.3 s per epoch in PyTorch) is the method: im2col + SGEMM against
    cuDNN's Winograd and implicit-GEMM kernels, out of scope for a
    library that explains its arithmetic.

179. **A product of a few rows is shared by columns and reads Bᵀ in
    place.** Generation computes one position at a time, so its products
    have one row. `nmz_matmul` copied Bᵀ first whenever B was transposed —
    for the tied output layer of GPT-2 a 154 MB copy of the 50257 × 768
    embedding for every token — and OpenMP shared only row blocks, so one
    row ran on one thread: GPT-2 generated 5.2 tokens/s on the CPU with one
    thread and 5.1 with six (PyTorch: 24.4). For M ≤ 8 the product is now
    shared by column blocks, and with `NMZ_MM_TRANS_B` B is read where it
    is, eight columns at a time, each its own running float sum over
    increasing k — the operations of the blocked path in the same order,
    so the results (and the KV cache's equality with a full recomputation,
    decision 98) are bit for bit the same; `tf/matmul` covers 1–9 rows.
    GPT-2 now generates 15.0 tokens/s on one thread and 24.2 on six, the
    same text. On the GPU nothing changed (cuBLAS): 83 tokens/s, against
    66 for transformers' `generate`.

### Versions, branches, pins and platforms

The owner's decisions of 2026-11-28, in the same words in the DESIGN.md of
every NeuroMZ repository (neuromz, neuromz-cli, neuromz-protocol,
neuromz-server).

169. **No releases and no version tags until the owner says the project is
    ready.** NeuroMZ is in active development. The version tags and GitHub
    releases published before 2026-11-28 (library 2.0.0 to 2.2.0, program
    2.0.0 to 2.3.0, protocol 1.0.0 and 2.0.0, server 0.1.0 and 0.2.0) were
    development snapshots and are withdrawn; where older decisions and
    changelog entries name those numbers, they name the snapshots. The
    NeuroMZ 1 code keeps its tags (`v1-legacy`, and `v1.0` in the library).
    No tag and no release is made in any repository until the owner says the
    project is ready.

170. **Versions move in lockstep by MAJOR; neuromz-protocol versions the
    protocol.** neuromz, neuromz-cli and neuromz-server share the same MAJOR
    version: their first release will be 2.0.0, and so will the first
    release of every repository created later, even one that never had a
    1.x. MINOR and PATCH are each repository's own: several repositories may
    move together while others stay on older numbers. Any 2.x repository
    works with any other 2.x repository: newer features are negotiated
    through the capabilities of the protocol's handshake, and a missing
    feature gives a clear error, never a crash. A breaking change, a new
    protocol among them, means 3.0.0 for all three. neuromz-protocol is the
    exception, because it versions the protocol itself: its first release
    will be 1.0.0, for protocol 1, and its MAJOR is the protocol's number in
    the handshake (1; the minor there stays 0), which changes only when the
    bytes on the wire change incompatibly. The HTTP stage of early
    development never counts as a protocol version. Until their first
    release the version strings are `2.0.0-dev`, and `1.0.0-dev` for
    neuromz-protocol: CMake's `project(VERSION)` holds numbers only, so it
    says 2.0.0 (1.0.0), and the full string is carried in a variable next to
    it and in a macro in the code. `neuromz --version` names the program,
    the library and the protocol (`neuromz-cli 2.0.0-dev (library 2.0.0-dev,
    protocol 1.0.0-dev)`), and `neuromz-server --version` the same way.

171. **Development happens on the `-dev` branches; `master` waits for the
    release; testing is local.** Every repository has a development branch
    named after its next release, created from `master` on 2026-11-28:
    `2.0.0-dev`, and `1.0.0-dev` for neuromz-protocol. It is the default
    branch on GitHub, and all development continues there. `master` stays
    where it was and is updated only at release time (until then the
    program's and the server's `master` pin the withdrawn tags, so they no
    longer build from a fresh clone). All testing is local: Windows with
    MSVC (plain, OpenMP, CUDA), and GCC, Clang and the sanitizers on Linux
    through `linux-check.sh`, which builds the four repositories side by
    side. The CI files stay in the repositories for the public badge; a
    change is done when the local checks pass, not when CI does. Nothing
    reaches GitHub (pushes, branches, tags, releases, settings) without the
    owner's approval.

172. **The repositories pin each other by full commit SHA.** Every
    FetchContent declaration between the repositories (the program and the
    server fetch the library and the protocol) and every ref that CI checks
    out by default (the program's and the protocol's CI build the server)
    names the full 40-digit SHA of a commit on the dependency's development
    branch, never a tag or a branch, so a build is reproducible. The
    local-path options (`-DNMZ_LOCAL_PATH`, `-DNMZP_LOCAL_PATH`) and the
    manual CI inputs (`protocol_ref`, `server_ref`) stay, for working on
    several repositories at once or trying another commit; one job of the
    program's CI also builds against the library's `2.0.0-dev` as it is, to
    show breakage before a pin moves. **When a dependency changes, the
    pinned SHAs in the dependent repositories are updated in the same piece
    of work**, and the dependents are built and tested against those commits
    (through the local-path options while the commits are not on GitHub yet)
    before the work is done. A pin is a commit on the development branch,
    not necessarily the newest: a commit that changes only a dependency's CI
    or documentation needs no new pins, which also ends the one cycle (the
    protocol's CI builds the server, which pins the protocol).

173. **Platform code stays in the portability layers; nothing depends on
    Python.** Code that differs between operating systems lives only in each
    repository's portability layer: the library's `src/platform/platform.c` (file
    names, the process-wide lock, loading shared libraries such as cuBLAS),
    the program's `src/platform.c`, the protocol's `src/sock.c` (sockets,
    randomness, sleeping, clocks) and the server's `src/plat.c` (with
    `src/service.c` for the Windows service); the tests keep theirs in one
    helper each. Everything else is plain C11 on top of these layers, with
    no `#if` on the operating system: the only other conditionals are
    compiler attributes (`__attribute__((format))`), the feature macros a
    layer needs for strict C11, and device backends such as CUDA behind the
    library's table of ops. A new platform need is added to the layer, not
    to the code that uses it. No repository needs Python to build, test or
    run: Python is used only in the local experiments, inside their own
    virtual environment.

180. **Before any push, `linux-check.sh` passes on Linux.** Nothing is
    pushed to any NeuroMZ repository until `scripts/linux-check.sh` (in the
    library's repository; it builds the four repositories side by side)
    has passed on Linux at the commits to be pushed: GCC and Clang, each in
    Release and with ASan + UBSan, warnings as errors in every repository
    (the library and the protocol included, which are lenient only as
    another project's dependency), and every suite — the protocol's unit
    tests, vectors and fuzzer, the library's tests plain and with OpenMP,
    the server's unit, integration and conformance tests, and the
    program's smoke test with its remote section against the server just
    built. The server and the program are built on the local checkouts,
    so a pin only ever moves to commits that passed with their dependents.
    A GPU test that skips without a GPU is not a failure; the Windows
    checks (MSVC plain, OpenMP and CUDA) are still run as the decision on
    local testing says. The script never reads the user's `client.conf`,
    so no check can reach a real server.

### Layers for time series and convolutions (2026-11-29)

Forecasting from numbers in sequence, and convolutional nets as they are
built today, needed five layers and a few words of grammar (§3.3, §8). They
are plain C on the vtable of §2.3; `net.c`, `train.c`, `loss.c` and the
normalisation did not change.

181. **Pooling with any window, stride and kind is a new layer type,
    `pool2d`; `pool:K` is still `maxpool2d`.** `pool2d` takes kh × kw
    windows with strides sh × sw (0 = the window size) and keeps the
    maximum (the winner's index recorded, ties to the first in row-major
    order, as in maxpool2d) or the mean (the gradient shared equally by the
    window; without padding every window is full, so the divisor is always
    kh·kw). Widening `maxpool2d` instead would have changed its config, so
    every saved CNN and the spec `pool:K` would have meant a new layer;
    as it is, the grammar builds `maxpool2d` whenever the window and stride
    are square and the kind is max (`pool:2`, `pool:3:stride=2`,
    `pool:2:max`), and `pool2d` for everything else (`pool:2x1`,
    `avgpool:2`, `pool:2:stride=1x2`). Files and specs from before read and
    build what they always did.

182. **Batch normalisation normalises per feature, the feature being what
    the next layer sees as one.** `[F]`: each of the F values over the
    batch; `[C, H, W]`: each channel over the batch and all H·W positions
    (a convolution applies one filter everywhere, so its channel is one
    feature); `[T, F]`: each of the F values over the batch and all steps.
    Training normalises with the batch's mean and biased variance (the
    numbers the gradient formula of the paper is written for) and moves the
    running statistics by `running ← (1 − m)·running + m·batch`, the
    running variance taking the unbiased batch variance, as PyTorch does
    (m = 0.1 and ε = 1e-5 by default, the same numbers). Evaluation — the
    net's training flag off, so `predict`, `test` and validation — uses the
    running statistics, and the backward pass then treats μ and σ² as
    constants. γ starts at 1 and β at 0; both are vectors, so AdamW does
    not decay them (decision 94). A training batch with a single value per
    feature (a batch of one `[F]` sample, which a data set's last batch can
    be, or `step` on one sample) has no variance: that batch is normalised
    with the running statistics, which it does not update, instead of
    failing the run.

183. **The running statistics are configuration, not parameters and not
    carried state.** As parameters the optimizer would update them, AdamW
    would see them, gradcheck would perturb them and the trace would list
    gradients that do not exist; as carried state (`state`) the engine
    would reset them at every epoch start. So they live in the layer's
    config bytes (`f32 momentum, f32 ε, u32 F, F × mean, F × variance`), are
    written with every save and read back before the layer is set up (the
    shape is checked against F then), and `nmz_net_reinit` puts them back
    to 0 and 1. A training-mode gradient check runs dozens of forward
    passes; it now saves and restores the running statistics of every
    batchnorm (inside `res` too), so a check changes nothing. One
    consequence is not handled, because the training loop stays as it is:
    early stopping (`--patience`) restores the parameters of the best epoch
    but keeps the running statistics of the last one.

184. **`res(...)` is a composite layer, built like the Transformer
    block.** `y = x + f(x)` with f its parts in order; it owns them, calls
    them through their ops tables with its own buffers (`buf[i]` the output
    of part i, `dbuf[i]` the gradient at its input) and adds the shortcut
    in the backward pass (`∂L/∂x = ∂L/∂y + ∂L/∂x through f`). f must give
    back x's shape — a projection shortcut would be a second branch, and a
    clear error ("f turns the input 16 into 8") says what to change
    instead. Its parameters are its parts', named `f<i>.<name>` (nested:
    `f2.f0.W`), so the optimizer, the saver, gradcheck and `show params`
    see them with no change. A part's trace events reach the callback with
    `detail` = `f<i>`, or `f<i>.<its own detail>` when it had one: the
    block overwrites the detail of its parts, which have none, but an
    activation inside `res` must still say it is a relu (`f1.relu`); the
    layer adds its own event with x, f(x) and y. At most one part may carry
    state (an LSTM inside `res` keeps its carried state and is reset like
    any other; two would need two state tensors in one), and an embedding
    or a tied output cannot be a part (f(x) is added to x). Gradcheck's
    kink detector (decision 45) looks inside it: relu sides and max-pool
    winners of its parts count, as inside a block's feed-forward layer.

185. **A composite layer stores its parts inside its config, the way the
    file stores layers.** `residual`'s config is `u32 n`, then per part
    the layer record without parameters — string type, u32 config length,
    config — written and read by `nmz__save_layer_config` /
    `nmz__load_layer_config` in `io.c` (now `io/nmz.c`), so a part can be any registered
    layer, `res` itself included. The parameters stay where every
    parameter is, in the layer's own list (prefixed names, checked by name
    and shape on load). The file format's structure and version are
    unchanged; a reader from before stops at "unknown layer type
    'residual'". Nesting is limited to 8 levels and 64 parts on load, so a
    corrupt file cannot exhaust the stack.

186. **`last` and `tmean` are layers of their own.** A forecaster turns
    `[T, H]` into one vector for a dense head; doing it as an option of
    every recurrent layer would have touched rnn, lstm, gru and the block,
    while a layer works after any of them (and after `proj`, `bn` or
    `res`). `last_step` keeps x_{T−1} (the step that has seen the whole
    sequence; its gradient goes to that step only), `time_mean` the mean
    (every step gets ∂L/∂y / T). Both compute from the batch's actual T.
    The grammar rejects them in text models, which predict at every step.

187. **Numbers in sequence: `STEPSxFEATURES` is `[T, F]` when the net has a
    sequence layer.** `new 500x4 …` used to mean a 1×500×4 image, and still
    does when the net has a conv or pool layer or no sequence layer (rnn,
    lstm, gru, proj, pos, block, attn, ffn, ln, last, tmean, inside `res`
    too): then it is 500 steps of 4 floats. Nothing new was needed in the
    recurrent layers — they always read `[B, T, D]`, and their `W_x` is the
    learned input projection an embedding is for text. A Transformer gets
    `proj:D`, a dense layer on the last dimension (dense always worked on
    the last dimension, §3's time-distributed head: the spec only skips the
    flatten),
    so `new 64x4 proj:32 pos:learned:64 block:heads=2 last 3:linear` is a
    complete model; the grammar checks that the context window holds the
    steps. T is fixed, so these nets are not sequence nets in the sense of
    §3: `predict` takes one flat sample, a CSV row holds the T·F numbers
    step by step, `--normalize` works per feature across the steps (the
    existing grouping by the last dimension), and nothing of text models —
    any-length input, embeddings, generation, the KV cache — changed.

188. **Defaults for numeric sequences, and for the parts of `res`.** A
    numeric-sequence net defaults to Adam at 0.001 (recurrent and attention
    weights do poorly with plain SGD at quick mode's rates), at most 50
    epochs, gradient clipping at 5 with a recurrent layer and 1 otherwise
    (the values of text models, decisions 64 and 104), relu hidden layers in
    the dense head, and a linear output when it has one unit (a forecast is
    any real number; quick mode's sigmoid suits 0/1 targets, so the reason
    says to write `:sigmoid` for those). Several outputs keep softmax and
    cross-entropy. Inside `res(...)` a dense or conv part defaults to relu
    and the last part to linear: f(x) is a correction added to x and must
    be able to be negative. Every part gets its own explanation line, and
    the inits used inside `res` are reported after the build like the
    others.

189. **The new layers are host code.** There is no CUDA compiler on the
    machine they were written on, and a device kernel that has never run is
    not a feature, so none of the five has `NMZ_LAYER_BACKEND`: on a device
    the engine brings their input, output, parameters and gradients to the
    host before each call and marks what they wrote (§2.3, the path every
    layer without the flag takes), and their own caches never have device
    copies. They therefore run on every backend with the CPU's numbers. The
    price is two transfers per layer per pass; for `res` its parts run on
    the CPU as well (they get the CPU in their context), even a dense or
    conv part that could have run on the GPU. Still to be done on a CUDA
    machine: the GPU test suite with these layers in nets (the CPU and the
    GPU agree to the usual tolerance, gradient checks pass on the device),
    training a CNN with `bn` and `res` and a forecaster on the GPU, and
    measuring whether device kernels are worth it — batchnorm and pooling
    are memory-bound and small next to the convolutions, `res` is the one
    whose parts lose the most.

---

### Losses for forecasting (2026-11-29)

A user forecasting time series needed a mean and an uncertainty per
target, protection against heavy-tailed targets, and one model with
regression outputs beside a calibrated probability. The library had MSE
and softmax cross-entropy, one loss for every output.

190. **`--loss` names one loss or a list of heads.** The grammar
    (`nmz_loss_spec_parse`, the same for `nmz_net_set_loss_spec` and
    `new --loss`):

    ```
    SPEC  = mse | cross_entropy | ce | crossentropy      (as before)
          | huber[:delta=D]                              NMZ_LOSS_HUBER, every output
          | gauss | gaussian_nll                         NMZ_LOSS_GAUSSIAN_NLL, every output
          | bce                                          one bce head over every output
          | HEAD{,HEAD}                                  NMZ_LOSS_HEADS (also a single HEAD with a range)
    HEAD  = KIND:RANGE{:OPT}
    KIND  = mse | huber | bce | ce | gauss               (aliases binary_cross_entropy,
                                                          cross_entropy, crossentropy, gaussian_nll)
    RANGE = N | N-M                                      output indices, 0-based, inclusive
    OPT   = w=W | weight=W                               W > 0, default 1
          | delta=D                                      huber only, D > 0, default 1
    ```

    e.g. `mse:0-3,bce:4:w=0.5,ce:5-7,huber:8:delta=2,gauss:9-10`. A head
    owns a range of the last dimension of the output (for a dense output:
    outputs N to M); every output is in exactly one head, which is checked
    when the net is built or the loss is set on a built net, with the
    offending output named ("output 2 is in head 1 (mse) and in head 2
    (bce)", "output 5 of 0-7 is in no head", "the gauss head (outputs 9-11)
    has an odd width 3"). The loss is `L = Σ_h w_h · L_h`, each `L_h` the
    head's mean over rows, like every loss here. Plain `ce` stays the fused
    cross-entropy of decision 5 (it needs a softmax layer); a `ce` head has
    its softmax inside and needs a linear output. At most 64 heads. C
    programs can also pass `nmz_loss_head` structs (`nmz_net_set_loss_heads`)
    and read them back (`nmz_net_loss_head`; `nmz_net_loss_spec` writes the
    canonical spec).

191. **The definitions, and targets that are not the outputs.** With
    `e = y − t` and R rows:
    `huber` ℓ = Σ_k h(e_k), h(e) = ½e² for |e| ≤ δ and δ(|e| − ½δ) beyond,
    ∂ℓ/∂y = clamp(e, −δ, δ) — half the squared error near the target like
    MSE (decision 4; with a δ no error reaches it is MSE bit for bit), and
    an outlier pulls with at most δ. `bce` ℓ = max(z, 0) − z·t +
    log(1 + e^−|z|) on the logit z, which is −t·log p − (1−t)·log(1−p) with
    p = σ(z) without ever forming log p, ∂ℓ/∂z = p − t. `ce` head:
    −Σ t_k log softmax(z)_k over the head, from z − logsumexp(z),
    ∂ℓ/∂z = p·Σt − t. `gauss`: the head's 2K outputs are K means μ, then K
    log-variances s = log σ²; ℓ = Σ_k ½(s_k + (t_k − μ_k)²·e^−s_k),
    ∂ℓ/∂μ = (μ − t)e^−s, ∂ℓ/∂s = ½(1 − (t − μ)²e^−s). The log-variance
    because it needs no constraint (σ² = e^s > 0) and makes the loss smooth
    in it. s is clamped to [−15, 15] (`NMZ_GAUSS_LOGVAR_MIN/MAX`: σ² from
    3·10⁻⁷ to 3·10⁶, σ from 5.5·10⁻⁴ to 1808) in the loss and in
    predictions, so neither e^−s nor the gradient overflows a float; the
    gradient is the one at the clamped value passed straight through to the
    raw output, as PyTorch's `GaussianNLLLoss` does, so an output beyond the
    range is still pulled back (with the true derivative of the clamp it
    would get 0 and stay there). The reported value leaves out the constant
    ½·log(2π) ≈ 0.919 per target (PyTorch's default too): it changes no
    gradient, and without it a perfect σ = 1 fit reads ½ per target; the
    full negative log-likelihood is the value + 0.919·K. A gauss head reads
    K targets for its 2K outputs, so the target columns of a row are no
    longer the outputs: they follow the outputs' order, each head taking
    as many as it reads (for the example above: 0-3 mse, 4 bce, 5-7 ce one-hot,
    8 huber, 9 the gauss mean's target: 10 columns for 11 outputs).
    `nmz_net_target_size` says how many; `nmz__net_check_dataset`, the
    target check of `nmz_net_compute_loss`/`backward` and the training
    batches use it. For mse, cross_entropy, huber and heads without gauss
    it equals `nmz_net_output_size`. Text (class-id) data still trains
    only with cross_entropy.

192. **The new losses are computed on the host, on every backend.**
    `loss_heads.c` reads the outputs with `nmz__hr`, computes the loss in
    double and writes ∂L/∂y (one float rounding, w_h·∂ℓ/∂y / R) to the
    host copy of the output gradient; on a device the layer below fetches
    it before it reads (§11.3). No op was added to the backend table
    and the CUDA backend is unchanged (it would have treated an unknown
    kind as cross-entropy, so the tensor-level loss ops now refuse the new
    kinds). The cost on a GPU is one copy of the outputs and one of the
    gradient per batch, small next to the layers for the nets these losses
    are for. MSE and cross-entropy keep their code paths and their backend
    ops: their results, models and files are bit-identical. A net trained
    with one of the new losses must end in a linear layer (a softmax output
    is refused; bce and ce heads have their own links), and `new` makes the
    output linear unless you chose its activation.

193. **`nmz_net_predict` applies the links of the new losses; raw
    outputs stay available.** A prediction should be what the model
    predicts: for a bce head the probability σ(z), for a ce head the
    softmax over the head, for a gauss head the K means and then the K
    standard deviations σ = e^(s/2) (s clamped as in the loss), for mse
    and huber the value. So `nmz_net_predict` returns these for huber,
    gaussian_nll and heads, in the outputs' places (the buffer is still
    `nmz_net_output_size` floats). For mse and cross_entropy it returns
    exactly what it did (cross_entropy nets end in their softmax layer, so
    there was never a link to apply). The raw outputs — logits,
    log-variances — come from `nmz_net_predict_raw` (equal to
    `nmz_net_predict` for mse and cross_entropy) and, for batches, from
    `nmz_net_forward`, whose outputs `nmz_net_output_links(net, rows, raw,
    out)` turns into predictions. A separate "predict with links" function
    beside an unchanged `nmz_net_predict` was the alternative; it would have
    made every program print logits for a bce head unless it knew about
    heads.

194. **Model files: the kind in the header, the heads in a section.** The
    header's loss field holds the new kinds (2 huber, 3 gaussian_nll, 4
    heads) and a new optional section `loss` holds the heads (kind, first
    output, count, weight, δ), written only for these kinds: every other
    model is byte for byte what it was, and the format version stays 3. An
    older reader checks the header's kind before anything else and stops
    with "corrupt loss id 2" — it fails, and cannot load the model as MSE;
    writing 0 in the header and the kind only in the section would have let
    it load a gauss model as an MSE model without a word. This reader
    calls an unknown id "unknown loss id N (corrupt, or written by a newer
    NeuroMZ?)", checks that the section matches the header's kind, and
    checks the heads against the net like `nmz_net_build` does.

195. **Accuracy and metrics per head; no loss target by default.**
    Accuracy stays as decision 23 says for mse and cross_entropy. Huber and
    gaussian_nll are regression: NaN (also when the targets happen to be
    0 and 1). For heads, `nmz_net_evaluate_heads` fills each head's loss
    (its unweighted mean over rows, so the loss is Σ w_h·head_loss[h]) and
    the accuracy of bce heads (every output of the row on the right side of
    0.5) and ce heads (arg-max), NaN for the others; the accuracy that
    training and `nmz_net_evaluate` report is the mean of the bce and ce
    heads' accuracies, NaN without one. A Gaussian NLL is negative once σ
    is small, so `target_loss = 0` (the target the program writes for "no
    target") means no target for these losses instead of "stop as soon as
    the loss is ≤ 0"; a positive target works as usual. `new` defaults for
    them: Adam at 0.001 (linear outputs on the data's own scale), at most
    1000 epochs, no loss target, each choice explained, each head on its
    own line with its outputs, weight and what it computes, and the number
    of target columns the data needs.

### Data for real studies (2026-11-29)

A field report (a forecaster on 2.6 million candles, trained on a remote
GPU) spent 34 of 71 minutes parsing the same CSV files again, trained 66
calls an epoch, and could not predict a million rows in reasonable time.
These decisions are the library's part of the answer.

196. **A table is the parsed file; datasets are made from it.**
     `nmz_table` holds every column as float32 with the names (and the
     class names of a label column), and never changes after loading, so a
     server keeps one per file and shares it between jobs. A dataset is a
     choice of columns (`nmz_table_dataset`) or of windows
     (`nmz_table_windows`), made by copying: the training loop and the
     backends keep their one layout, `x` and `y` arrays.

197. **A table equals the CSV loader, first row included.** Whether a CSV's
     first row is a header depends, in `nmz_dataset_load_csv`, on its
     input columns only, which a table does not know when it is read. So
     the row is kept both ways (its texts, and its numbers) and decided
     when a dataset is made, by the same rule for the legacy split, with
     the same messages in the same order (a short row is reported after
     the column checks, as before). The one case that differs: a
     first-row label above a column of numbers that is the only target,
     which the loader makes a class list of every number's text ("8",
     "0.5"); a table, which keeps no texts, refuses it. Tested on every
     fixture and 17 edge files, both ways, also through the `.nmzd` cache
     form.

198. **Windows are cut from the table, with per-window scaling.** A window
     is `window` rows of the input columns as a `[window, inputs]` sample
     (a sequence net reads it as `[T, F]`; a flat net as T·F inputs), its
     targets those of the row `horizon` after its last. Statistics for
     `minmax`, `zscore` and `last` are shared by the scale columns over
     the window (OHLC prices scale together); targets scale alike or, for
     differences, by the scale alone. A `series` column ends a run of
     windows where its value changes. Windows are materialized: the
     training loop and device residency need arrays, and `max_bytes`
     refuses a set too large before it is allocated.

199. **Several data sets in one run, one schedule and one early stopping.**
     `nmz_net_train_parts` goes through the parts every epoch (in a new
     order with `shuffle_parts`, drawn from its own generator so the
     net's generator and every part's row order are those of
     `nmz_net_train`), with batches inside each part, the schedule over
     the whole run, validation from a separate set or the end of every
     part, losses weighted by samples, and patience over epochs of the
     whole run. One part is `nmz_net_train_val` exactly — that function
     is now a call of this one, bit-identical on the CLI harness. The
     steps schedule (`NMZ_SCHED_STEPS`, `--lr-steps 1e-3x3,3e-4x3`) keeps
     its steps inline in `nmz_train_opts` (no pointers: the struct is
     copied and stored) and in an `lr_steps` section written only then.
     Early stopping keeps the best epoch's batchnorm running statistics
     with its weights.

200. **Normalization groups: per channel, or per input value.** The
     backends' `norm_apply` already maps an element to its group from the
     group count and a divisor, so `NMZ_NORM_GROUPS_FEATURE` (one group per
     value) needed no kernel; it is saved as the group count (read back
     from it) and, for an unfitted net, a `norm_groups` section. A fit over
     several parts sums them in order (one part sums as before), and a
     run reports how many rows it fitted on, so the program can warn when
     that was a small first shard.

201. **Batch prediction and permutation importance in the library.**
     `nmz_net_predict_batch` runs 256 rows a forward pass, with the loss's
     links, and gives the same numbers as `nmz_net_predict` row by row.
     `nmz_net_importance` shuffles a group's columns together between the
     samples (keeping their joint distribution) `repeats` times from its
     own generator, and reports the mean loss increase, a 95% t interval,
     the first layer's weight RMS over the group (dense, recurrent `W_x`,
     conv2d per channel) and the spread of the inputs' scales, since
     weights compare only on a common scale.

202. **A device backend can give back what it keeps between uses.** An
     optional table entry `trim` (backend ABI 2): the CUDA backend
     registers every thread's state (stream, cuBLAS handle, scratch,
     pinned memory), tears each down — the thread makes it again on its
     next op — and, when no tensor holds device memory, resets the device
     so the context's memory goes too. `nmz_backend_release_idle` calls it;
     only the caller knows that nothing computes (a server's idle
     release), so the library does not decide when. Not compiled here (no
     nvcc): to verify on Windows with the GPU.

### The GPU across many threads (2026-11-29, Windows)

A server that runs a thread per request (the users phase) became 28 times
slower per epoch on the GPU after a few thousand requests: the same MLP,
the same data, the same losses, 1% GPU utilisation, 5.8 GB of the card's
6 GB in use and 11 GB more paged out to system memory by Windows (WDDM).
Every thread that computes on the GPU gets a stream, a cuBLAS handle and
buffers (decision 158); they were freed by the thread's `thread_local`
destructor. On Windows that destructor runs at the thread's end, under the
loader lock, and the CUDA and cuBLAS calls it made there did not give the
device memory back: 8.5 MiB stayed per thread (500 threads: 4.2 GB; the
library's own count fell back each time, so its cap saw nothing).

203. **Per-thread device states come from a pool; a thread's end makes no
     CUDA call.** A thread takes a state on its first op (a started one
     nobody holds, else one to start, else a new one) and its end gives
     the state back as it is — a mutex and two flags, nothing of CUDA — for
     the next thread to take. Streams, cuBLAS handles and pinned memory
     belong to the context, not to a host thread, so another thread may use
     them; the next holder's ops queue after the ended thread's on the same
     stream, and the scalars still on their way to the ended thread are
     dropped. The states are as many as threads compute at once, never one
     per request; more than 4 started states that nobody holds are torn
     down by the next thread that takes one (a live thread, never under the
     loader lock), and `trim` (decision 202) tears every one down without
     holding the pool's mutex, so a thread that ends meanwhile never waits
     on CUDA. cuBLAS gets its workspace from the library
     (`cublasSetWorkspace_v2`, 4 MiB, cuBLAS's own default below compute
     9.0), so that memory is counted, capped and given back with the rest.
     And the cap of decision 142 counted only the library's allocations,
     while the card is shared with the context, the driver and other
     programs: an allocation now also fails, with a message, when it would
     leave less than 64 MiB free on the device (`cudaMemGetInfo`), so the
     library never pushes the card into WDDM's paging, whatever the cap.
     `nmz_device_info` says how many states there are (`thread_states`),
     how many a thread holds now (`thread_states_busy`) and the device
     memory they hold (`mem_thread_states`, part of `mem_used`). Tested by
     `gpu/thread_state_released`: 500 short-lived threads, 4 at a time, a
     prediction each; the device's free memory stays within 64 MiB (it was
     4.2 GB less before, and is 0.0 MiB less now).

204. **Device kernels for pool2d, batchnorm, last and tmean; `res(...)` on
     the device; the losses of decision 192 stay on the host.** Measured on
     the GTX 1660 Ti, the host path of decision 189 cost what its activations
     cost to move twice per pass: an epoch of `conv bn res(conv,bn,conv)
     avgpool:2` took 19.6 s instead of 0.56 s (35×: `res` also ran its
     convolutions on the CPU), non-square pooling 8.4×, `lstm bn last` 9.3×,
     `lstm last` 1.75×, a Transformer with `tmean` 1.5×. So the backend table
     (ABI 3) has optional `pool2d_forward/backward`, `batchnorm_forward/
     backward` and `steps_forward/backward`; a layer calls them on a device
     that has them and otherwise runs its host loops, data moved, as before
     (NULL, or `NMZ_ERR_UNSUPPORTED` before touching anything, as fused ops
     decline), so the CPU path is the same code. The four layers carry
     `NMZ_LAYER_BACKEND` now. pool2d, last and tmean repeat the host's loops
     in the host's order — the pooling backward gathers each input's
     contributions in the order the host adds them, so windows that overlap
     need no atomics — and give the CPU's outputs bit for bit; batchnorm sums
     a feature's values in one block in a fixed order (deterministic, within
     5e-7 of the host). `res` adds its shortcut with the backend's `add` (on
     the CPU the same `a + b` loop), so its parts run where it runs. `proj:D`
     is a dense layer and always ran on the device. Huber, Gaussian NLL and
     the heads stay host code: an MLP of 2,000 inputs at batch 64 took 0.075
     s (Huber) and 0.080 s (Gauss) per epoch against MSE's 0.065 s, at batch
     512 the same 0.015–0.020 s; the price is one copy of the outputs and the
     gradient per batch (a few KiB) and the sync it forces, which a loop that
     reports every batch's loss (the server's jobs do) pays anyway. Tested by
     `gpu/ts_layers_and_losses` (GPU against CPU in both modes, the three
     exact layers alone, gradient checks on the GPU).

### The remaining gaps of a study (2026-11-29, evening)

A field report's follow-ups (a forecaster trained on 66 monthly files, its
inputs ranked, its windows cut on the server) named what a study still
could not say in one call. None of it changes a model file or a number of
the existing paths: every addition is a field that is zero by default.

205. **A curriculum before the shuffle; "early stop" means patience
     stopped it.** `nmz_parts_opts.shuffle_from` keeps the listed order for
     the epochs before it and shuffles from it on (0 or 1: every epoch, as
     before), so a study's calendar-order pass and its shuffled epochs are
     one run with one schedule and one early stopping. The first shuffled
     epoch draws what epoch 1 would have drawn: the order's generator is
     not touched before it, so `shuffle_from = 2` is "epoch 1 in order, then
     the run `shuffle_from = 0` would have had from its first epoch".
     `nmz_train_result.early_stopped` is 1 only when patience ended the run
     before `max_epochs`; a run that reaches the limit is 0 even when it
     kept an earlier epoch (`best_epoch < epochs`). Programs said "Early
     stop" whenever the kept epoch was not the last, which read as if
     patience had stopped a run that had simply used up its epochs.
     Tested by `parts/shuffle_from` and `parts/shuffle_and_stop`.

206. **Importance over groups that may overlap, a seed per repeat, a term
     per target.** `nmz_importance_groups` gives each input one group
     (`group_of[e]`), so a later group silently took an input from an
     earlier one, and the earlier was reported with 0 inputs as having "no
     measurable effect". A study's groups overlap on purpose (ages 26–500
     and ages 51–500). `nmz_importance_set` holds each group's inputs (CSR:
     `start`, `members`), parsed by `nmz_importance_set_parse` from the same
     specs, the explicit form also one group per line (blank lines and `#`
     comments skipped); a group without inputs is an error, and
     `nmz_importance_groups` now refuses an overlap with a message instead of
     emptying a group. `nmz_net_importance_set` permutes each group on its
     own pass. Repeat r draws one row order from `seed + r` and permutes every
     group with it: the groups are compared on the same draws (their
     differences have less noise than independent draws give), and one
     repeat is reproduced alone by its seed (`seeds`, `repeat_delta`). The
     loss is computed here from the raw outputs as each target's own term
     (MSE ½e², Huber, BCE, a softmax head's −t log p per class, a Gaussian
     target's ½(s + e²e^−s); a head's weight included), so the terms add up
     to the loss (`target_base`, `target_delta`): a user sees which output a
     group matters for, where the loss alone mixes them. The sum equals
     `nmz_net_evaluate`'s loss to rounding (summed in another order); it is
     one forward pass per evaluation, as before. `on_pass` reports progress
     (and stops when it returns nonzero). `nmz_net_importance` is unchanged,
     bit for bit. Tested by `predict/importance_set` (overlap, seeds, a
     repeat alone, the terms of a two-head loss, the errors).

207. **Window scalings a study can state: a range, scale-only columns, a
     mode per target, the rows that end a window.** A study's windows were
     2(x − L)/(H − L) − 1 on the prices, the ATR divided by the window's
     range without the shift, its two price targets scaled like differences
     and its direction left as it was, and only every 8th bar of the
     training split ended a window. `nmz_window_opts` gains, all optional:
     `has_range`, `range_lo`, `range_hi` (minmax to [LO, HI]: x' = LO + (x −
     min)·(HI − LO)/(max − min)); `scale_only` (input columns multiplied by
     the window's `mul` with no shift: x·mul, as `scale_targets` 2 does for
     targets; a column may not be in both sets); `target_modes` ("none",
     "same" or "diff" per target column, or one for all; it overrides
     `scale_targets`); `rows` (a column: only rows where it is nonzero and
     not NaN end a window; the stride must stay 1, since the column chooses
     strides, offsets and split boundaries). Every scaling stays x' = (x −
     off)·mul, so without the new fields the arithmetic is the old one, and
     a [0, 1] range gives plain minmax bit for bit. Tested by
     `table/table_windows_study` against values computed by hand.

### Fast CPU kernels beside the reference (2026-11-30)

208. **Two CPU paths: the reference, kept bit for bit, and fast kernels by
     choice.** NeuroMZ trained 4–9× slower than PyTorch on the CPU (an
     i7-7500U: an MLP 8.7×, an LSTM 6×). The reference loops are worth
     keeping as they are — every result so far was checked against them,
     the golden probe pins them, and they are the arithmetic `trace`,
     `step` and `gradcheck` show — so the speed is a second table of CPU
     ops, `nmz__cpu_fast_backend`, which "the CPU" device runs when
     `nmz_cpu_kernels_set(NMZ_CPU_FAST)` (process-wide) or
     `nmz_cpu_kernels_set_thread` (a server's job thread) says so. The
     library's own default stays the reference; the CLI and the server
     choose fast (`cpu_kernels`). A traced pass (`net->trace` set) and a
     gradient check always use the reference (`nmz__reference_begin`).
     What makes the fast path fast, each explained in its source:
     - **The GEMM** (cpu_fast.c, after Goto & van de Geijn): A and B packed
       into panels in the order the inner loop reads them, blocks sized for
       L1/L2/L3 (KC 256, MC 72, NC 1024), a 6 × 16 register tile updated with
       fused multiply-adds by an AVX2 micro-kernel (cpu_fast_avx2.c, the only
       file built with -mavx2 -mfma, called after a run-time CPU check; a
       portable micro-kernel elsewhere). 3–9× the reference on one core
       (~80 GFLOP/s at 512³). Products of up to 2²¹ multiply-adds with B not
       transposed skip packing (the recurrent step's 32 × 64 × 256 cost more
       to pack than to multiply). One OpenMP region per product, with as many
       threads as the work keeps busy (2²² multiply-adds each).
     - **Fusion:** the bias, and the activation of an activation layer that
       follows a dense layer, are applied to each C tile while it is in L1
       (the GEMM's epilogue); the net skips that activation layer's forward.
     - **Vectorised element-wise kernels** (cpu_fast_ops.h, compiled twice,
       portable and AVX2): a branch-free exp (Cody–Waite reduction, Cephes
       polynomial, ~1 ulp) and tanh, logistic and erf (A&S 7.1.26, 1.5e-7)
       built on it; sums in 8 partial lanes; float throughout. The
       activations, the LSTM gates (in separate passes: the fused loop did not
       vectorise), LayerNorm, the attention core, softmax, Adam and the input
       normalization. -fno-trapping-math on these two files lets the compiler
       turn selects into vector blends (it changes no value).
     - **Memory:** the attention core reads keys and values in place in the
       projection (row stride 3E) instead of copying them into kv (and dkv
       back); the per-epoch evaluation runs in chunks of the training batch,
       not 256 rows, so no buffer is sized 8× larger than training needs. The
       Transformer below: 134.5 MiB peak with the reference, 33.9 fast.
     - **No allocation in the batch loop:** the GEMM's packing buffers come
       from a pool (8 allocations per epoch, all in the run's setup, against
       1,608 for the reference Transformer's per-product transposes).
     **Determinism and agreement.** Each element of C is computed by one
     thread from the same packed data, in a fixed order, so a result does not
     depend on the thread count (tested: 1 thread = many, bit for bit); it
     depends on the machine (FMA, or the portable kernel) and the build.
     Against the reference (tests/test_cpu_fast.c tests the first three; the
     rest measured with `bench_cpu agree`):

     | what | tolerance (tested) | measured |
     |---|---|---|
     | a GEMM, max \|fast − ref\| / max \|ref\| | 1e-5 (K ≤ 1030, every transpose, accumulate, strides, edges) | 1.4e-7 … 2.6e-6 (K up to 4096) |
     | a forward pass of a whole net (MLP, CNN, LSTM+GRU, Transformer) | 1e-5 | 7.5e-8 … 4.9e-7 |
     | one training step (loss, every weight) | 1e-5 | passes |
     | the loss after 1 epoch (Adam, 100–200 batches) | documented, not a bound | 6e-10 (MLP, CNN, LSTM) … 1.8e-4 (Transformer) |
     | the loss after 3 epochs | documented, not a bound | 3e-10 (MLP) … 1.7e-4 (CNN), 7.6e-5 (Transformer) |

     Training is chaotic: the differences of the first steps grow, as two
     PyTorch builds' would; they stay at the level of float rounding in the
     loss. The portable kernel differs from the AVX2 one by the same amounts.
     **Speed** (bench/, `bench/run.sh`: the same models, data, batch sizes,
     Adam lr 1e-3 in `bench/torch_bench.py`, PyTorch 2.15.0 CPU with oneDNN;
     the updates of one epoch, best of two after a warm-up, seconds; peak
     resident memory, PyTorch's including its ~210 MiB of libraries):

     | model | threads | reference | fast | PyTorch | fast / PyTorch | MiB ref / fast / torch |
     |---|---|---|---|---|---|---|
     | MLP 784-256-128-10, 12 800 × batch 64 | 1 | 4.96 | 0.48 | 0.59 | 0.82× | 48 / 47 / 348 |
     |  | 2 | 5.29 | 0.68 | 0.81 | 0.84× | |
     |  | 4 | 6.07 | 0.62 | 0.57 | 1.08× | |
     | CNN conv8-pool-conv16-pool-64-10, 3 200 × 32 | 1 | 1.11 | 0.50 | 0.54 | 0.92× | 35 / 23 / 340 |
     |  | 2 | 1.32 | 0.49 | 0.52 | 0.95× | |
     |  | 4 | 1.29 | 0.39 | 0.41 | 0.95× | |
     | LSTM 32×16 → 64 → last → 1, 3 200 × 32 | 1 | 2.45 | 0.38 | 0.40 | 0.94× | 23 / 14 / 325 |
     |  | 2 | 2.44 | 0.36 | 0.31 | 1.17× | |
     |  | 4 | 2.44 | 0.47 | 0.37 | 1.26× | |
     | Transformer 32×16 → 64, 2 blocks of 4 heads, 3 200 × 32 | 1 | 5.62 | 1.95 | 1.83 | 1.07× | 135 / 34 / 376 |
     |  | 2 | 4.75 | 1.50 | 1.42 | 1.05× | |
     |  | 4 | 6.12 | 1.76 | 1.63 | 1.08× | |

     From 4–9× slower to 0.8–1.3× PyTorch's time, with a quarter to a seventh
     of its memory. The laptop has 2 cores with 2 hyper-threads each, and
     another program used about half a core during these runs: the numbers
     move by ±15 % between runs, and 4 threads gain little or nothing over 2
     for either library (hyper-threads share a core's FMA units). Not done:
     convolutions and recurrences as one batched product per layer
     (PyTorch's LSTM batches its input projection the same way; its small
     lead at 2–4 threads is its threading of the recurrent step), packed
     weights kept between batches, an AVX-512 kernel, and the GRU and RNN
     cells (they run the reference cell loops on the fast path).

### The Windows check, a field report, the GPU (2026-11-30)

209. **The library says which build it is: `nmz_build_id()`.** A field
     report could not tell which build of a server it was talking to; the
     version strings of every component were `2.0.0-dev`. Each repository
     stamps a build id at every build: `cmake/build_id.cmake` (a custom
     target, run by every build) writes `nmz_build_id.h` with the git short
     SHA of the source tree (`-dirty` when tracked files differ from it) and
     the build date in UTC, rewriting it only when the id changed, so an
     unchanged tree rebuilds nothing; `SOURCE_DATE_EPOCH` gives a
     reproducible date, and outside a checkout (a source archive) the SHA is
     `unknown`. A tree that is not the top of its own checkout (an archive unpacked inside
     another repository, a subdirectory) is `unknown` too, not the enclosing
     repository's commit: the SHA counts only when `git rev-parse
     --show-toplevel` is the source directory itself (the Linux check). `nmz_build_id()` returns "SHA DATE" — the id of the library
     linked in, not of the header a program was compiled against
     (`NMZ_HAVE_BUILD_ID`). Only `src/core/build_id.c` includes the generated
     header. No result of any computation depends on it.

210. **A second GPU driver: cuDNN for the convolutions, chosen per
     thread, loaded at run time.** The CUDA backend's convolution is
     im2col + cuBLAS: on a VGG-sized layer it is 3–4× slower than PyTorch
     (cuDNN) and holds a column buffer per layer (151 MiB for 64 images of
     64×32×32 with 3×3 filters). `nmz_gpu_driver_set` (process) and
     `nmz_gpu_driver_set_thread` (a server's job) choose `native` (the
     default, unchanged) or `cudnn`; the backend's optional `conv_forward`
     and `conv_backward` ops (the fused ops of the CPU backend, now on the
     device too) compute with cuDNN 9's convolution API when the calling
     thread's driver is `cudnn`, and otherwise decline (`NMZ_ERR_UNSUPPORTED`
     before touching anything), so `conv2d` composes the native ops as
     before. cuDNN is optional at build and at run time, like cuBLAS: the
     few declarations used are in `backend_cuda.cu`, the library is loaded on
     first use (`cudnn64_9.dll` / `libcudnn.so.9`) from
     `nmz_cudnn_path_set`'s directory, `NMZ_CUDNN_PATH`, or the system's
     search (on Windows the directory also goes first in the process's PATH,
     where cuDNN finds its parts); where it is missing or another major
     version, `cudnn` runs the native code and `nmz_device_info` says why
     (`gpu_driver`, `cudnn`, `cudnn_reason`, and `cudnn_convs`: the calls
     cuDNN computed). Per thread state: a cuDNN handle on the thread's
     stream, a workspace from the backend's counted allocator (under the cap,
     at most 256 MiB and a quarter of what is free), and up to 24
     convolution shapes with their descriptors and algorithms (least recently
     used replaced). The algorithms come from cuDNN's heuristics
     (`cudnnGetConvolution*Algorithm_v7`, as PyTorch without
     `cudnn.benchmark`), the first that is **deterministic** and fits the
     workspace, with `CUDNN_FMA_MATH` (float32, no tensor-core
     conversions): a run repeats bit for bit; a shape with no such algorithm
     runs natively. The bias is `cudnnAddTensor`; the gradients accumulate
     (`dW`, `db` with β = 1) as the native ops do; `dx` is written. cuDNN's
     own handle memory is outside the counted bytes (the device-free check of
     decision 203 still guards). Tested (ctest label `gpu`): seven shapes —
     kernels 1, 2×3, 3, 5, strides 1 and 2, paddings 0, 1, 2 and "same", odd
     and non-square inputs, batches 1 to 6 — cuDNN against the CPU's
     reference within 3.3e-7 (the tolerance is the GPU layers' 1e-4) and
     against the native GPU code within 3.3e-7; gradient checks with cuDNN
     in both modes; two training runs identical bit for bit; the MNIST CNN's
     parity (96.56 % on both devices); and cuDNN's call count, so a test that
     silently fell back would fail.
     **When each wins** (bench/bench_gpu.c: one block conv → relu → global
     average pool → dense 10 → softmax/CE, Adam; a training step's median,
     ms, GTX 1660 Ti, cuDNN 9.28.1; PyTorch 2.14.1 with cuDNN 9.24 the same
     block, `cudnn.benchmark` off/on; multiply-adds of the convolution per
     step in the second column):

     | batch × input → filters, kernel, stride, pad | conv MACs | native | cuDNN | PyTorch off / on | peak MiB native / cuDNN / PyTorch |
     |---|---|---|---|---|---|
     | 32 × 1×28×28 → 8, 3×3, s1 p0 | 1.6 M | 0.79 | **0.53** | 1.78 / 2.28 | 14 / 12 / 23 |
     | 32 × 8×13×13 → 16, 3×3, s1 p0 | 4.5 M | **0.39** | 0.49 | 1.69 / 2.30 | 16 / 13 / 24 |
     | 1 × 3×32×32 → 16, 3×3 | 0.4 M | **0.39** | 0.55 | 1.78 / 1.31 | 5 / 5 / 17 |
     | 32 × 3×32×32 → 32, 3×3 | 28 M | 1.49 | **1.15** | 1.32 / 1.41 | 49 / 39 / 45 |
     | 32 × 32×16×16 → 64, 3×3 | 151 M | 1.25 | **1.09** | 1.83 / 1.86 | 82 / 96 / 72 |
     | 64 × 3×32×32 → 64, 3×3 | 113 M | 2.90 | 2.02 | **1.60** / 1.65 | 135 / 105 / 98 |
     | 64 × 64×32×32 → 64, 3×3 | 2.4 G | 13.53 | 4.02 | 3.03 / **3.01** | 1157 / 925 / 825 |
     | 64 × 128×16×16 → 128, 3×3 | 2.4 G | 9.41 | 2.76 | **2.11** / 2.13 | 583 / 469 / 425 |
     | 64 × 256×8×8 → 256, 3×3 | 2.4 G | 5.94 | 2.44 | **1.92** / 2.12 | 302 / 253 / 236 |
     | 64 × 512×4×4 → 512, 3×3 | 2.4 G | 6.05 | 4.04 | 2.87 / **2.50** | 185 / 192 / 190 |
     | 64 × 32×32×32 → 64, 5×5, p2 | 3.4 G | 18.09 | 4.84 | 3.56 / **3.04** | 877 / 526 / 458 |
     | 64 × 256×16×16 → 64, 1×1 | 268 M | 2.18 | **1.37** | 1.74 / 1.78 | 841 / 809 / 749 |
     | 64 × 64×32×32 → 128, 3×3, s2 | 1.2 G | 6.07 | 3.55 | **2.30** / 2.30 | 902 / 822 / 761 |
     | 32 × 64×64×64 → 64, 3×3 | 4.8 G | 27.40 | 8.16 | 5.78 / **5.52** | 2309 / 1845 / 1633 |

     The guide: below about 5 M multiply-adds per step (a batch of 1, or
     small planes with few channels — the MNIST CNN's second layer) the
     native code is a little faster (0.1–0.16 ms a step: cuDNN's own launch
     and descriptor work); from about 30 M on cuDNN is faster, 2–4× from a
     few hundred million (VGG-sized layers: 13.5 → 4.0 ms), and it holds
     less memory (no column buffers). A single-channel input (MNIST's first
     layer) is cuDNN's even when small. PyTorch keeps a 25–60 % lead on the
     large shapes (its other ops are faster too: this table times the whole
     block). Whole nets (CLI, cifar10-vgg, 3 200 images, Nsight Systems): the
     GPU's kernel time 2 482 ms native, 902 ms with cuDNN — im2col, col2im
     and the transposes were 616 ms of it. **Pooling stays native**: it is
     1.7 % of the native run's kernel time and 4.8 % of cuDNN's (43 ms in
     both), so cuDNN's pooling could not clearly win, and its backward needs
     the input and the output where ours reads the forward's winners (the
     interface of decision 204). The losses, normalizations and the other
     layers are the native kernels in both drivers. Native stays the
     default: most jobs here (MLPs, recurrent nets, Transformers) have no
     convolution, and cuDNN is a 1 GB dependency outside the library.

211. **A small net's GPU step: Adam in float, and the step as two graphs.**
     Measured first (bench_gpu, Nsight Systems; GTX 1660 Ti): a step of an
     MLP of 0.98 M weights (2000-480-32-5, batch 32) took 1.21 ms, against
     PyTorch's 1.88 ms, and three quarters of the GPU's time in it was the Adam
     kernel — 118 µs a call — because it computed in double, which this GPU
     runs at 1/32 of float. So, first, **the device's Adam is float**: m and v
     are stored as float anyway; the coefficients are rounded to float once on
     the host (lr, β, ε, 1 − β, the bias corrections 1 − β^t); the update
     keeps its order of operations (`--fmad=false`). The CPU's fast kernels'
     Adam was float already (decision 208). The GPU now differs from the CPU's
     double reference by float rounding (the op test's tolerance, 1e-6 of the
     largest value, holds; every parity run's loss is unchanged to the digits
     it prints). The MLP's step: 1.21 → 0.49 ms. Then the remaining cost of a
     small step is the host's: 40–50 ops, each a launch (WDDM), against
     0.10 ms of device work for a 64-64-64-1 MLP. **CUDA graphs** (backend ABI
     4: `graph_begin`, `graph_end`, `graph_run`, `graph_free`): per epoch and
     part, the first full mini-batch runs op by op (it sizes every buffer),
     the second is recorded as two graphs — the forward and backward pass,
     then the optimizer step, with the loss read and checked between them, so
     a step whose loss is not finite is still never applied — and the epoch's
     other full batches run them: the batch's indices are copied where the
     recorded gather reads them, and the optimizer ops read the step's numbers
     ([lr, bc1, bc2]) from a device block that each run fills (`k_adam_dev`,
     `k_sgd_dev`: the same arithmetic as by value). The host state the skipped
     calls would change is changed by the loop (the net's step, the
     optimizer's t). The ops and arguments are the recorded ones, so a run
     with graphs is the run without, bit for bit (tested). Graphs are dropped
     at each part's start (an epoch's evaluation may reallocate buffers) and
     recorded again. Not for a step that depends on the host between ops:
     data not resident on the device, dropout (a new mask every step), carried
     state, gradient clipping (its norm is read on the host), a loss the host
     computes, a trace; and the backend discards a recording that used the
     host after all — an upload, a download, a sync, the PRNG, more queued
     scalars than its slots — and that run trains op by op (relaxed capture:
     nothing is prohibited, the record just is not used). The last, partial
     batch always runs op by op. `nmz_cuda_graphs_set` / `NMZ_CUDA_GRAPHS=0`
     turn them off; `nmz_device_info.graph_runs` counts the runs. Tested
     (`gpu/graphs_bit_identical`): an MLP with Adam, one with SGD + momentum
     and a step schedule, a CNN with batchnorm, an LSTM with AdamW, a
     Transformer block — 3 epochs with graphs on and off, the same weights,
     loss and step bit for bit, and exactly the 36 graph runs expected; a
     dropout net trains without any. cuDNN's convolutions record too.

     | step, ms (bench_gpu, median of 60) | before | float Adam | + graphs | PyTorch |
     |---|---|---|---|---|
     | MLP 64-64-64-1, batch 32 | 0.41 | 0.41 | **0.12** | 1.90 |
     | MLP 784-256-128-10, batch 64 | 0.55 | 0.44 | **0.24** | 1.95 |
     | MLP 2000-480-32-5, batch 32 | 1.21 | 0.49 | **0.39** | 1.88 |
     | MLP 2000-480-32-5, batch 256 | 1.68 | 0.99 | **0.97** | 2.48 |
     | MLP 784-1024-1024-10, batch 128 | 2.56 | 1.09 | **0.98** | 1.85 |
     | conv block 32 × 1×28×28 → 8, native | 0.79 | 0.76 | **0.57** | 1.78 |
     | the same, cuDNN | 0.53 | 0.52 | **0.34** | |
     | conv block 64 × 64×32×32 → 64, cuDNN | 4.02 | 4.04 | **3.91** | 3.03 |

     Where the device's work dominates (large batches, large layers) graphs
     change little; for the small nets the jobs here train they are 1.3–3.5×.

212. **The Transformer on the GPU: float per-element math, attention in
     place, one set of backward buffers, class ids as targets.** The GPT of
     the PyTorch comparison (6 blocks, width 256, 8 heads, 256 positions,
     batch 32, 8192 tokens, tied output; GTX 1660 Ti) trained at 38,775
     tokens/s in 3888.6 MB against PyTorch's 52,600 in 2022 MB: 1.36×
     slower, 1.92× the memory. Five changes, each measured:

     1. *Per-element math in float.* The softmax, cross-entropy, layer
        norm and attention-softmax kernels computed every value in double;
        on a GPU with float64 at 1/32 of the float rate (Turing and most
        consumer cards) they were a quarter of the step. Each value is now
        float, the sums over a row stay double. The CPU reference is
        untouched; the GPU stays within the parity tests' tolerances.
     2. *Attention in place.* On a device the keys and values are read
        where the projection put them (qkv's columns E…3E, rows of 3E) and
        their gradients written into dqkv's columns, as the fast CPU kernels
        do (208): no kv and dkv tensors and two copies fewer per layer. The
        score gradients dP [B, H, T, Tk] are one backend buffer for every
        layer instead of one per layer.
     3. *No residual copies without dropout.* A block kept the sub-layers'
        outputs twice (o and the residual r = o or o ⊙ mask) and copied the
        gradient into d_o; without dropout (rate 0, or not training) it adds
        o itself and passes the gradient on as it is. On every backend: a
        copy is exact, so the CPU's numbers stay bit for bit.
     4. *One set of backward buffers.* The buffers a layer needs only inside
        its backward (a block's d_a, d_h, d_x, d_o; the FFN's dz; attention's
        dcv, dqkv, dkv) live in per-thread workspace slots (backend ABI 4,
        `workspace`; `nmz__transient`), one slot per kind, which every layer
        of that kind uses in turn: a stack of N blocks holds one set instead
        of N. The tensor borrows the slot's memory (`nmz_tensor_dev.borrowed`:
        never released, the contents dead once the backward returns). Off
        while tracing (the trace reads them) and on the CPU. A device
        backend that has the op also takes item 2's conventions (kv == qkv +
        E, dP == NULL); one without it (a third party's) keeps the copies.
     5. *Class ids as the targets.* Text data holds one class id per
        position; training made a one-hot batch [B·T, V] of them on the
        device for the cross-entropy to read (256 MiB here, 400 MiB at GPT-2's
        50,257 tokens and batch 8). With a resident data set, a softmax
        trained with cross-entropy and a backend with the ops (ABI 4
        `ce_ids_value`, `ce_ids_grad`, `ce_ids_correct`), training and
        evaluation pass the ids instead; the kernels do the one-hot path's
        arithmetic in its order, so the numbers are the same bits
        (`NMZ_CE_IDS=0` keeps the one-hot rows, for comparisons).

     | GPT, GTX 1660 Ti | tokens/s | peak MB |
     |---|---|---|
     | before (decisions 210–211) | 38,775 | 3888.6 |
     | 1. float per-element math | 47,189 | 3888.6 |
     | 2. attention in place, one dP | 47,808 | 3376.6 |
     | 3. no residual copies without dropout | 48,304 | 3232.6 |
     | 4. one set of backward buffers | 48,329 | 2792.6 |
     | 5. class ids as targets | **50,338** | **2536.6** |
     | PyTorch 2.x (the same model, AdamW, fp32) | 52,600 | 2022 |

     1.04× PyTorch's time (was 1.36×), 1.25× its memory (was 1.92×). What is
     left is mostly attention's weights P [B, H, T, T], kept for the backward
     (64 MiB per block here): PyTorch's memory-efficient attention keeps
     none and recomputes them. A fused attention that recomputes P (flash
     attention) is the next step and a decision of its own. Tested:
     `gpu/class_ids_and_workspace` (with and without dropout, graphs on and
     off: the same weights, losses and accuracies bit for bit with ids and
     with one-hot rows, and less memory held), the parity suite (the
     Transformer's validation loss 2.4199 on the CPU and the GPU), the GPU
     gradchecks of every layer, `gpu/graphs_bit_identical`,
     `backend/fake_device_bits` (a device without the workspace), and the
     CPU's golden traces and model files, identical.

213. **The fast kernels' products of a few rows: no packing, one row of C
     at a time.** The rerun of the PyTorch comparison on this machine
     (i5-8500, 6 cores) found GPT-2's generation *slower* on the fast
     kernels than on the reference: 8.9 against 15.2 tokens/s on one thread,
     12.2 against 24.1 on six. Generation multiplies one row (the next
     token) by every weight of the model, and the GEMM of decision 208 is
     built for many rows. Its register tile computed 6 rows and kept one,
     and the tied output layer (logits = x·Eᵀ, E of 50,257 × 768) has B
     transposed, which always took the packed path: every token gathered all
     of E into panels with a stride of 768 floats before multiplying.
     A product of fewer than MR (6) rows now takes its own path
     (`gemm_skinny`): each row of C is computed from B in place. With B
     transposed each value is one dot product (the rows of B are
     contiguous; 4 at a time, each load of A serving 4 rows of B); with B
     not transposed, 64 values of a row of C stay in 8 AVX2 registers while
     all of K streams past. op(A)'s few rows are copied contiguous first when
     A is transposed. The columns go to the threads in fixed chunks of 64,
     and each value is the same chain of fused multiply-adds whichever chunk
     or thread computes it, so the result still does not depend on the
     thread count. These products are bound by memory (B is read once per
     row of A, which is all a product this thin can do), so threads join
     sooner: from 2^18 multiply-adds each, about 1 MiB of B. Products of 6
     rows or more are unchanged.

     | GPT-2 124M, 100 new tokens, tokens/s | 1 thread | 6 threads |
     |---|---|---|
     | reference | 15.3 | 24.6 |
     | fast, before | 8.9 | 12.2 |
     | fast, now | **24.9** | **24.0** |
     | PyTorch eager 2.14 (CPU, oneDNN) | 24.6 | 25.5 |

     One thread reads the weights about as fast as the memory delivers
     them: neither library gains from more threads here. Tested: the
     tolerance test's new shapes (1–5 rows; whole and partial chunks, K not
     a multiple of 8, every transpose, accumulate, the threaded size) and
     `fast_gemm_deterministic` (1 thread = many, bit for bit, with B either
     way), with the AVX2 and the portable kernels. The reference path is
     untouched.

     **Decision 208's table on this machine** (`bench/run.sh`, MSVC 19.52
     Release, an i5-8500 with 6 cores and no hyper-threads, PyTorch 2.14.1;
     the updates of one epoch, seconds; fast ÷ PyTorch at 1 / 2 / 4 / 6
     threads; peak working set, PyTorch's with its 506 MiB after `import
     torch`):

     | model | reference, 1 thread | fast, 1 thread | PyTorch, 1 thread | fast ÷ PyTorch | MiB ref / fast / torch |
     |---|---|---|---|---|---|
     | MLP | 4.29 | 0.31 | 0.42 | 0.73 / 0.57 / 0.51 / 0.50× | 50 / 49 / 746 |
     | CNN | 1.00 | 0.37 | 0.47 | 0.79 / 1.07 / 1.27 / 1.31× | 37 / 24 / 728 |
     | LSTM | 2.32 | 0.63 | 0.39 | 1.61 / 2.07 / 2.46 / 2.35× | 25 / 16 / 724 |
     | Transformer | 6.75 | 3.17 | 1.82 | 1.74 / 1.96 / 2.22 / 2.36× | 128 / 34 / 748 |

     The laptop's 0.8–1.3× holds for the MLP and the CNN on one thread, not
     for the LSTM and the Transformer. The reason is the compiler, not the
     machine. The reference runs as fast here as on the laptop or faster,
     but the fast LSTM takes 0.63 s where the laptop's GCC build took 0.38,
     and the Transformer 3.17 s where it took 1.95. MSVC's vectorizer report
     (`/Qvec-report:2`) on cpu_fast_ops_avx2.c leaves most of the
     element-wise loops scalar:
     - the activations and the LSTM gates, for "control flow" (the clamps
       and selects of fexp and ftanh, which GCC and Clang turn into blends);
     - LayerNorm's and attention's partial sums, as reductions and strided
       accesses.

     Only the GEMM, written with intrinsics, is as fast as with GCC. Beyond
     one thread, the fast kernels' small products stay on one thread: the
     CNN's per-sample convolutions and the LSTM's recurrent step, where
     PyTorch threads more. Not done here: those kernels written for MSVC
     (intrinsics, or selects it vectorizes), each checked to give the same
     numbers in both compilations.

214. **The thread count is the library's to set: `nmz_threads_set`.** A
     server's `[compute] cpu_threads` set `OMP_NUM_THREADS` in its own
     `main`, as the configuration was read. That was too late, every time:
     the OpenMP runtime (GCC's libgomp, MSVC's vcomp) reads the variable
     once, when it loads with the program, before `main`. A server
     configured for 5 threads reported, and used, 6. Only a variable set
     before the process starts counted. And `omp_set_num_threads` would not
     do either: it sets the calling thread's count, not that of the job
     threads the server starts later.
     So the count is now a process-wide setting of the library's own, like
     the CPU kernels' choice. `nmz_threads_set(n)` (0 = OpenMP's default,
     that is `OMP_NUM_THREADS` or every core), and `nmz_threads()` returns
     it. Every parallel region of the library names it:
     `num_threads(nmz_threads())` on the reference's loops (the matrix
     product, convolutions, attention), and the fast GEMM's team is at most
     `nmz_threads()`. Nothing else changes: each output is still computed
     by one thread, in a fixed order, so results are the same at any count.
     The reference is pinned bit for bit, and the fast kernels'
     determinism test covers them.
     Measured (an OpenMP build, nothing in the environment): a 1024³ fast
     product takes 22.6 ms at `nmz_threads_set(1)`, 7.9 at 3, 4.3 at 6, and
     4.2 at the default. Tested: `threads_set` (the count read back, 1 and 3
     threads giving the same bits, the reference's and the fast kernels'
     products, 0 restoring the default, the bounds).

215. **Float64 columns: prices are not rounded before the scaling.** A
     table held every number as float32, so a gold price of 2650.123 became
     2650.1230469 (float32's step there is 0.000244) before a window was
     scaled from it; on a window whose range is a few dollars that is noise
     of about 1e-5 in the scaled input, and the CSV's digits were lost.
     A table now keeps a column's values in double precision too
     (`v64[c]`) when it has them:
     - **from a CSV**, every numeric column holding a value float32 cannot
       represent exactly (`(double)(float)x != x`; whole numbers, flags and
       volumes stay float32 only, labels are class ids);
     - **from a `.nmzd`**, every column stored as float64.

     A dataset takes `(float)` of each value: the same float32 a CSV always
     gave, so every non-windowed dataset is bit for bit what it was.
     `nmz_table_windows` scales from the double values (the statistics, the
     inputs and the targets), then rounds once; for float32-only columns
     that is the same arithmetic as before. So a CSV's windows change by
     that last rounding error and are now as exact as its text; a float32
     `.nmzd` packed from it keeps the old values.

     **`.nmzd` version 2** (§7.1): the header's dtype is 3 (per column) and
     every column has a u32 dtype after its name, 1 = float32 or 2 =
     float64; the values stay row-major, each column in its width. Labels
     are float32 class ids, and a float64 value must be finite and within
     ±3·10^38, as a CSV's numbers. `nmz_table_save_nmzd_f64(t, header,
     spec, path)` chooses the columns by a spec (as `--inputs`), `"auto"`
     (those the table holds in double), or none; a file without float64
     columns is still version 1, so older readers keep reading everything
     else, and refuse a version-2 file by name (".nmzd version 2 (this
     library reads 1)"). Memory: a float64 column takes 12 bytes per value
     in a table (its float32 copy stays, which every other path reads).
     Tested (`table_f64`): which CSV columns are kept, a version-2 round
     trip byte for byte, plain datasets equal from the CSV, the float64
     and the float32 files, windows (minmax, targets `same`) bit for bit
     equal from the CSV and the float64 file (also in the server's cache
     form) and different from the float32 file, one window value computed
     by hand in double, chosen columns, labels refused, version 3 and an
     out-of-range float64 refused, every byte flipped and every truncation
     of two version-2 files.

216. **Generation for a demo: streaming, top-p, stop texts, a penalty, a
     session that keeps the cache.** The chat demo on GPT-2 printed
     nothing until a reply was whole, reloaded 500 MB per message (the
     shell could not take a prompt with newlines) and re-encoded the whole
     conversation each turn. `nmz_gen_opts` gains, all off by default:
     - **`on_text`**: each piece of the output when it is final. Bytes that
       could still begin a stop text wait (`stop_holdback`: the longest end
       of the text that is a beginning of one), so a stop text is never
       streamed; the pieces add up to the returned text exactly.
     - **`top_p`** (nucleus sampling, Holtzman et al. 2020), after the
       temperature and `top_k`: the tokens in order of probability (ties:
       the lower id first) until their mass reaches `top_p` of the total,
       the one that crosses it kept; then one uniform draw over the ids in
       order, as before.
     - **`stops` / `n_stops`** (up to 16) beside `stop`: the output ends
       before the earliest of them.
     - **`repetition_penalty`** (CTRL, Keskar et al. 2019): a token already
       in the text (the prime and the output) has its logit divided by
       `r` when positive and multiplied when negative.

     With top-p and the penalty off the sampler is `nmz__sample_next`,
     untouched: every text of before is the same, bit for bit (the golden
     probe; GPT-2's greedy continuations, below).

     **Sessions** (`nmz_gen_session_*`): a session keeps the net's carried
     state after a call, with the token ids it holds (the prime and what
     was fed of the output, from position 0). The next call finds the
     longest common prefix of those ids and its own prime's, cuts every KV
     cache back to it (`[1, Tc, 2E]` → `[1, m, 2E]`; the first positions
     stay in place) and sets the position encodings' counters to `m`, then
     feeds only the rest: a chat that sends the whole conversation each
     turn encodes the new turn only. At least one token is always fed (its
     logits choose the next). Nothing is reused when the window slides
     (the cache no longer starts at position 0), with `no_cache`, when the
     net's step or optimizer counters moved (training), when a cache does
     not have the length the session recorded (the net was used
     otherwise), or for models with other recurrent state, which cannot be
     cut back. With the reference kernels a reused cache gives the text a
     fresh run gives, bit for bit (each position's arithmetic does not
     depend on how many are fed together, decision 98); the fast kernels
     round products of other sizes differently.

     Tested: `gen_sampler_by_hand` (top-p 0.8, 0.7 at a boundary, top-k 3
     then top-p 0.9, the penalty on a negative and a positive logit,
     against values computed by hand; 200,000 draws within 4.5 standard
     deviations of the nucleus distribution), `gen_stops_stream` (two stop
     texts from a text's middle: the output is the text cut before the
     earlier, streamed in pieces that add up to it and contain neither;
     the same seed twice), `gen_penalty_effect` (characters new to their
     text: 457 of 600 without, 538 with a penalty of 5), `gen_session`
     (a prime that extends the text reuses 19 positions and equals a fresh
     run on a twin net; one that leaves it halfway is cut back and equals
     too; after a training step nothing is reused). GPT-2 124M: five
     prompts' 40-token greedy continuations equal an independent PyTorch
     implementation's (the checkpoint read directly, no transformers) with
     both kernel sets, and NeuroMZ's of before, bit for bit.

217. **The fast path completed: explicit vectors, the batch on the
     threads.** Decision 208's element-wise kernels were plain C left to the
     compiler's vectoriser: GCC and Clang vectorised them, MSVC did not (the
     LSTM and the Transformer 1.6–2.5× PyTorch's time on Windows against
     ~1.0× with GCC), and the CNN's and the LSTM's work outside the large
     products ran on one thread.

     **Explicit vectors.** `cpu_fast_ops.h` is written once on `v8`, eight
     floats: in `cpu_fast_ops_avx2.c` a `__m256` with AVX2 intrinsics, in
     `cpu_fast_ops_c.c` a struct of eight floats with loops (the run-time
     choice is 208's). `fexp8`, `ftanh8`, `fsigm8` and `ferf8` are the
     scalar functions operation for operation (selects for the clamps and
     the switch points, the exponent built in the bits); every kernel runs
     eight elements at a time and the rest with the scalar helpers. Both
     compilations do the same float operations in the same order (no fused
     multiply-add outside the GEMM's micro-kernel; MSVC does not contract
     intrinsics), so they give the same bits, which is now tested rather
     than hoped for. Covered: the activations and their derivatives, the
     LSTM's and (new) the GRU's gates, LayerNorm, the softmax, attention's
     dot products and weighted sums, Adam and (new) SGD's velocity, the
     input normalisation and (new) the MSE and cross-entropy losses' values
     and gradients (other losses stay on the reference).

     **The batch on the threads**, in a partition fixed by the batch alone,
     so the result does not depend on the thread count:
     - the convolution (fused fast ops): each sample's im2col, product,
       bias and, backward, col2im on a thread with its own columns (pooled
       buffers: no allocation once the first batch has run); the weight and
       bias gradients summed per group of 4 samples and the groups added in
       order;
     - the LSTM (fused fast ops): parts of 8 rows (a remainder of fewer
       than 6 joins the last part, so a part never drops below the GEMM's
       6-row tile and takes another path), each part through all the steps
       on its own thread, forward and backward (rows never meet in an LSTM
       except in the weight gradients, which are then computed over all
       rows at once, threaded inside the GEMM). The backward pass uses W_hᵀ
       transposed once per call: a transposed B is packed on every product,
       and per part and per step that cost more than the product (the first
       version was 40% slower on one thread).

     Tested: `fast_ops_avx2_equals_c` (18 kernels, lengths 1–41 for the
     vector body and the tail, values past the clamps and at tanh's switch:
     the same bits), `fast_batch_threads` (a CNN and an LSTM of 29 rows: a
     forward pass and an SGD step with momentum the same bits at 1 and 3
     threads), `fast_nets` (every net, the GRU, SGD and both losses within
     1e-5 of the reference). The reference path is untouched.

     Measured on this laptop (GCC, 2 cores with hyper-threads, a noisy
     machine; seconds of updates per epoch, the median of 3 interleaved
     runs; `bench_cpu`): CNN 0.442 → 0.437 at 1 thread, **0.416 → 0.293**
     at 2; LSTM 0.414 → 0.390 at 1, **0.427 → 0.363** at 2. On GCC the
     element-wise kernels were vectorised already, so the gain here is the
     threads; the explicit vectors are for MSVC, where the full table
     against PyTorch (`bench/run.sh`, 1, 2, 4 and 6 threads) is to be
     measured.

     **Measured on Windows** (MSVC 19.52 `/O2`, the AVX2 compilation with
     `/arch:AVX2`; Core i5-8500, 6 cores without hyper-threads; PyTorch
     2.14.1 eager, oneDNN; `bench/run.sh`, 3 epochs, seconds of updates per
     epoch; the same machine and script as decision 213's Windows table):
     fast ÷ PyTorch at 1 / 2 / 4 / 6 threads.

     | model | before (213) | now | fast, s at 1 / 6 threads | PyTorch, s at 1 / 6 | MiB fast / torch |
     |---|---|---|---|---|---|
     | MLP | 0.73 / 0.57 / 0.51 / 0.50× | 0.64 / 0.51 / 0.45 / 0.52× | 0.287 / 0.171 | 0.449 / 0.328 | 49 / 750 |
     | CNN | 0.79 / 1.07 / 1.27 / 1.31× | **0.80 / 0.67 / 0.54 / 0.55×** | 0.397 / 0.156 | 0.493 / 0.285 | 20–23 / 732 |
     | LSTM | 1.61 / 2.07 / 2.46 / 2.35× | **0.74 / 0.62 / 0.52 / 0.53×** | 0.284 / 0.136 | 0.386 / 0.259 | 17 / 728 |
     | Transformer | 1.74 / 1.96 / 2.22 / 2.36× | **0.86 / 0.83 / 0.91 / 1.02×** | 1.570 / 1.052 | 1.819 / 1.036 | 34 / 756 |

     So with MSVC the LSTM and the Transformer now run at or below
     PyTorch's time at every thread count, as with GCC (decision 208's
     table: 0.94–1.26× and 1.05–1.08× on the laptop), where they took 1.6–2.5
     times as long; the LSTM went from 0.625 to 0.284 s at one thread (the
     gates in vectors), the Transformer from 3.17 to 1.57 s, and both and
     the CNN now gain from threads (the batch partition). The MLP was
     already vectorised in its GEMMs; its 1-thread figure is the median of
     three interleaved runs (the table's first run, 0.410 s, was a cold
     start; decision 213's build gives 0.290 s the same way). The
     reference kernels' times are unchanged (2.33 s LSTM, 6.73 s
     Transformer at one thread). Every result is the same at 1, 3 and 6
     threads: the CNN's and the LSTM's model files after an epoch, byte for
     byte, with MSVC's OpenMP too.

218. **A net kept between uses: its device memory back, its training
     state dropped, its size.** For a server's model cache (the server's
     S55), three calls, all additive (nothing else changes, the reference
     path included):
     - `nmz_net_release_device(net)`: the net's device memory back — the
       activations and the layers' caches dropped (their contents are not
       needed between uses), the parameters, gradients, optimizer state
       and normalization copied to the host first where the device copy is
       newer. The net stays on its backend; its next use there uploads
       again. It is what moving a net to a host backend already did
       (`release_device`), made public so a caller can empty the device
       before `nmz_backend_release_idle`, which keeps the context while any
       tensor holds device memory.
     - `nmz_net_drop_training_state(net)`: frees every parameter's
       gradient, the optimizer's moments and the activation gradients, and
       marks the net inference-only. A loaded model holds four copies of
       its parameters (values, gradients, Adam's two moments, allocated
       when it is built, used or not); a net that only infers needs one:
       GPT-2 small goes from 1.9 GiB to 475 MiB (482.6 with its
       activations). Forward, predict, evaluate and generate never touch
       what was freed, so their output is the same, bit for bit (tested).
       Training it fails cleanly with `NMZ_ERR_STATE` and a message naming
       the call: `nmz_net_train*`, backward, any optimizer step or preview,
       clipping; saving it with its optimizer state too
       (`NMZ_SAVE_NO_OPTIMIZER` saves it). There is no way back short of
       loading the file again: a net trimmed for serving is not trained.
     - `nmz_net_host_bytes(net)`: the host memory its tensors hold now
       (`capacity`, not `size`: what is allocated), parameters, gradients,
       optimizer state, activations and the layers' buffers; the
       vocabulary, the tokenizer and small bookkeeping are not counted. A
       cache bounds its memory with it.
     Tested on the fake device (`backend/release_device`): a names model
     generates the same text on the host and on the fake device, its
     device memory returns to what it was after the release, it generates
     the same again (uploaded afresh), and after the drop its host bytes
     fall and its text is still the same on both, while backward and an
     update fail with the message. A CUDA build runs the same calls; the
     GPU check of the server's cache is on the Windows machine.

### The source layout (2026-12-01)

219. **The sources in directories by what they do; the largest files
     split along their seams.** `src/` had 46 files side by side, three of
     them over 1,700 lines (`model.c` 2,302, `table.c` 1,745, and the CUDA
     backend's 3,300), and `transformer.c` held five layers. The plan:
     ```
     src/internal.h      private declarations shared by every directory
     src/core/           tensor, rng, error, net, train, loss, loss_heads,
                         normalize, predict, trace, gradcheck, build_id
     src/layers/         activation, dense, conv2d, pool2d, batchnorm,
                         shape_layers, residual, time_layers, recurrent,
                         lstm, gru, attention; transformer.c split into
                         posenc.c, layernorm.c, ffn.c and transformer.c
                         (the block and the tied output)
     src/backends/       backend.c (the registry and the device copies)
       cpu/              backend_cpu.c (the reference), matmul.c
       cpu_fast/         cpu_fast.c, cpu_fast_avx2.c, cpu_fast_ops*.{c,h}
       cuda/             backend_cuda.cu (cuBLAS, cuDNN and the kernels)
     src/io/             nmz.c (was io.c: .nmz files), table.c split into
                         table.c (columns, datasets, windows), csv.c and
                         nmzd.c; dataset.c, safetensors.c, gpt2.c
     src/text/           text.c, bpe.c (+ unicode_tables.h), generate.c
     src/model/          model.c split into model.c (`new`), spec.c (the
                         layer grammar), presets.c and train_opts.c;
                         defaults.c
     src/platform/       platform.c
     ```
     The rules of the move: `git mv` first (history kept: `git log
     --follow`), then each split in its own commit; nothing public
     changes (headers, API, ABI, file formats, the wire protocol), no
     logic changes and no public renames. A helper that a split shares
     between files is either `static inline` in a private header of its
     directory (a few lines) or a private `nmz__` function declared there,
     as before for helpers shared between files. The CUDA backend moves
     but is not split: it cannot be built on the Linux machine (no CUDA
     toolkit), and a split nobody compiled is not safe; it is split, if
     at all, on the Windows machine. The proof that nothing changed: after
     every step the library builds with GCC and Clang and its tests pass;
     a pure move leaves every function's machine code the same (compared
     function by function); at the end the full linux-check, the golden
     probe bit for bit at 1 and 4 threads and GPT-2's greedy checks.
     Done as planned (2026-12-01). Every pure move left all 859 functions'
     machine code the same (GCC, compared function by function); the
     splits changed only callers where GCC had inlined a helper now in
     another file, and the new private names. The golden probe (72 files:
     models, traces, outputs) is bit-identical to the build before the
     move (e7d1e1b / 5ce11af) with the reference and the fast kernels, at
     1 and 4 threads; the linux-check passed (140 steps), GPT-2's greedy
     continuations included. Not checked here: MSVC and the CUDA build
     (the Windows machine).
     The server and the program keep their flat `src/`; their three files
     over 2,500 lines are split the same way (the server's `jobs.c`, the
     program's `remote.c` and `commands.c`). The protocol keeps its
     layout (its largest own file is the conformance suite, a test
     program).
     Checked on Windows (2026-12-01): MSVC `/W4 /WX` builds the new
     layout without a warning, plain, with OpenMP, with CUDA (the moved
     `src/backends/cuda/backend_cuda.cu`, not split) and with both; every
     suite passes, the GPU tests included, and every `.c` under `src/` (and
     the `.cu` in the CUDA builds) is in the generated projects.

### The model cache on a real GPU (2026-12-01)

220. **A released net leaves nothing on the device: GPT-2's head never
     touches the bias it does not have.** On the Windows machine's GTX
     1660 Ti, decision 218 did not hold for GPT-2: after
     `nmz_net_release_device` 0.2 MiB stayed on the device, so the server's
     idle release (`nmz_backend_release_idle`, which resets the device only
     when nothing is held) kept the CUDA context: the server process held
     68.8 MiB of the card through every "release" while its model cache
     held GPT-2. The 0.2 MiB was the tied output's bias, 50,257 floats:
     GPT-2's head has none (`nmz_layer_tied_output_nobias`, decision 176),
     but its forward pass still asked for the bias tensor's device copy
     (`nmz__r`), and a tensor that is neither a parameter (a head without a
     bias has none) nor in the layer's buffers is not something the
     release knows to drop; the backward pass did the same with its
     gradient. Both now leave the tensor alone when there is no bias; the
     arithmetic is unchanged (the pointer was never used), so the CPU's
     results are the same bit for bit. Tested
     (`backend/release_device_everything`, the fake device): a small
     Transformer with a head without a bias generates the same text on the
     host and the device and leaves the device at exactly its bytes before;
     so does `predict` through the net's input buffer. On the GPU (the
     server's GPU test and its LAN check): GPT-2 cached, then the release:
     487.1 MiB given back, 0.0 held, the process's own GPU memory 0.0 MiB.

### A model's structure alone (2026-12-01)

221. **A model's structure without its parameters (`NMZ_SAVE_STRUCTURE`).**
     A remote `show` of GPT-2 small downloaded the whole model (476 MiB,
     228 s on the LAN) to print a table of layers: the program's views
     read a net. `nmz_net_save_ex(net, path, NMZ_SAVE_STRUCTURE)` writes
     the file as always — layers and their configuration, every
     parameter's name and shape, the classes, the normalization, the
     training settings, the vocabulary, the BPE tokenizer — but no
     parameter values and no optimizer state; the header's flags word
     (always 0 until now) has bit 0 set, so every earlier reader refuses
     the file ("unsupported format flags 0x1") rather than misreading it.
     Loading such a file gives a
     structure-only net (`nmz_net_is_structure_only`): its parameter
     tensors have their shapes but unset values, its gradients and
     optimizer state are dropped as by `nmz_net_drop_training_state`, and
     a forward pass (so predict, evaluate, train, generate) or a save
     without the flag fails with `NMZ_ERR_STATE`. One small section is
     written only in a structure file, `opt_state` (the optimizer the full
     file's state belongs to and Adam's t), so `nmz_net_optimizer_state`
     says what the full file keeps. A program fills the
     values it needs itself (the program's `show weights` and `show
     filters`, from the server's `models.parameters`). Nothing else
     changes: a normal file is written and read as before, bit for bit.
     Test `io/structure_only`: names, shapes, summary, classes, settings
     and a text model's vocabulary come back; predict, forward and a full
     save are refused; a structure file saved again is the same bytes; an
     unknown flag is still refused.

222. **Device memory per thread.** `nmz_device_info`'s `mem_peak` is the
     process's highest device use since it started, so a server reported
     every job's "GPU memory at most" as the largest of any job before it.
     Every device allocation of a tensor or of resident training data goes
     through `nmz__dev_alloc` / `nmz__dev_release` (backend.c, tensor.c,
     train.c), which count the bytes per thread (thread-local, C11
     `_Thread_local`, MSVC `__declspec(thread)`): `nmz_backend_thread_used()`
     now, `nmz_backend_thread_peak()` at most since this thread's
     `nmz_backend_thread_peak_reset()` (which sets the peak to what is held
     now). A server's job runs on one thread, so a reset at its start and a
     read at its end give its own peak while other jobs run. Memory another
     thread allocated and this one frees is not counted below zero. The
     backends' own per-thread workspaces (cuBLAS, cuDNN, the scratch of
     decision 203) are not included: they are the device's, not the job's.
     No computation changes. Test `backend/thread_peak` (the fake device:
     the thread's count equals the device's, the peak covers the
     parameters, survives the release, and a reset starts from what is
     held).

223. **Windows are cut from the series when a batch needs them.**
     `nmz_table_windows` built every window of a series in memory: 200
     bars × 72 features are 57.6 KB a window, so a server's 4 GiB held
     about 74,000 windows, and an M5 series of 2,000,000 bars (107 GiB of
     windows) could not be used. With `nmz_window_opts.lazy`, the dataset
     keeps one copy of the columns its windows read (inputs, scale
     columns, the reference; a float64 column as double, the rest as
     float), the window starts (from the stride or the column of window
     ends) and the targets; its `x` is NULL and `lazy` points to that
     series. Every reader cuts the windows it needs: `nmz_dataset_inputs`
     (public; rows by index or a range), the training batches (shuffled by
     permuting indices, as before), evaluation, prediction, fitting the
     input normalization (a chunk at a time, summed in the same order) and
     permutation importance (the permutation is applied while cutting: row
     i's group columns from row perm[i], no copy of the inputs). The
     windows made at once are now computed by the same function
     (`nmz__wsrc_fill`, from the same copy), so the two are equal by
     construction, and tested bit for bit (`table_lazy_windows`: five
     configurations, every scaling, a float64 column, a series column, a
     column of window ends; the inputs, the targets, training with a
     shuffle, a validation split and a fitted normalization, evaluation,
     prediction and importance). On a device a lazy dataset is never
     resident: each batch is cut on the host and uploaded through the
     existing path (`backend/lazy_windows_device`: the same weights as
     resident windows on the fake device). (Decision 225: cut by the
     threads, and on the device where the backend can.) `max_bytes` limits a lazy
     dataset's series and targets; `nmz_dataset_bytes` says what a dataset
     holds. Measured on the laptop (`bench/bench_windows`, 2 threads,
     200-bar windows of 72 features, stride 1, z-scored, a net of 16
     hidden units, batch 64):

     | bars | windows | dataset | resident after / at most | epoch |
     |---|---|---|---|---|
     | 30,000, at once | 29,801 | 1,637 MiB | 1,648 / 1,704 MiB | 16.5 s |
     | 30,000, lazy | 29,801 | 8.5 MiB | 13 / 75 MiB | 21.8 s |
     | 2,000,000, lazy | 1,999,801 | 565 MiB | 569 / 1,132 MiB | 1,159 s |
     | 2,000,000, at once | — | 107 GiB: does not fit | | |

     The same loss both ways. Cutting costs time: 32% more per epoch here,
     where the net is small (the copy of 14,400 values and the window's
     statistics per sample against a net of 230,000 weights); a larger net
     hides it. The "at most" of the long series is the table and the copy
     together while the dataset is made; the table is freed after.

### One program, the GPU at run time (2026-12-01)

224. **The CUDA backend is a module loaded at run time.** A build with
     `NMZ_CUDA` compiled the backend into the library and linked the CUDA
     runtime into every program: the program and the server came in two
     builds, the CUDA one needing the toolkit to build. Now the backend is a
     module of its own, `neuromz_cuda.dll` (Windows) or
     `libneuromz_cuda.so` (Linux): `backend_cuda.cu` with the CUDA runtime
     linked statically into it, and its glue (`module.c`). The library links
     nothing of CUDA in any build; its loader (`cuda_loader.c`) loads the
     module the first time `"cuda"` is selected or queried, so a program is
     one file that computes on the GPU wherever the module is.
     - **Where:** next to the running program first (the CUDA package's
       files unzipped beside it), then where `nmz_cuda_module_set` says (the
       server's and the program's `cuda_module`: the module's file or its
       folder), else the variable `NMZ_CUDA_MODULE`. cuBLAS is then looked
       for in the module's folder first (the package brings it), then by the
       system's search and `CUDA_PATH`, as before.
     - **What the program says:** the `"cuda"` slot is always there; until
       its module is loaded it is a table with only its name, and
       `usable()` swaps in the module's table. A missing module, a module
       that cannot be loaded (the system's words: a missing dependency, not
       a DLL) or one of another ABI leaves `"cuda"` unusable with that reason
       in `nmz_backend_query`'s note ("no CUDA module: neuromz_cuda.dll is
       not next to the program (…); unzip the CUDA package next to the
       program or set cuda_module to its folder"), and `"auto"` uses the CPU.
       A missing driver or cuBLAS is reported by the module's own `init`, as
       before.
     - **The ABI:** the module exports `nmz_cuda_module_abi` and
       `nmz_cuda_module_backend`. The loader calls the first before anything
       else runs and refuses a module of another ABI with both numbers
       (`NMZ_CUDA_MODULE_ABI` = the backend table's ABI × 100 + the version
       of the host table, `module.h`). A Windows DLL cannot call its program
       by name, so the loader hands the module a table of the library
       functions the backend uses (errors, the RNG, the GPU driver, cuDNN's
       path, the run-time loading of the CUDA libraries); `module.c` defines
       those names as calls through it.
     - **The build:** `NMZ_CUDA=ON` adds the target `neuromz_cuda` (a CMake
       `MODULE`), written into the top-level project's output folder, next
       to its programs and tests; the server and the program depend on it,
       so building them builds it. `install` puts it next to the programs.
       The results on each device are those of before: the backend's code is
       the same, only where it is linked changed.
     Tested: `backend/cuda_module` (every build): a module of another ABI
     (`tests/fake_cuda_module.c`, built as its own module) is refused naming
     both ABIs; a file that is no module cannot be loaded; without a module
     next to the tests (a CPU build) `"cuda"` says what is missing and how to
     add it; with one (a CUDA build) it loads.
     Checked on Windows (MSVC, CUDA 13.5, a GTX 1660 Ti): the program and
     the server import no CUDA library (`dumpbin /dependents`: Windows' own
     DLLs, the UCRT, `VCRUNTIME140` and `VCOMP140`); the module imports
     the Visual C++ runtime (with `MSVCP140`) and exports its two names. With the module the GPU suites pass and the
     GPU's numbers are those of the build that linked the backend (a
     windowed training's 230,433 weights, the same bits). In a folder with
     the program alone, `show device` says `cuda   not usable: no CUDA
     module: neuromz_cuda.dll is not next to the program (FOLDER); unzip
     the CUDA package next to the program or set cuda_module to its
     folder`, and `auto` notes only `no CUDA module, using the CPU` (a CPU
     install: every training prints that line). A module of another ABI:
     `… is for module ABI 601, this program needs 501: use the CUDA package
     of the program's own version (2.0.0-dev)`. Without cuBLAS (CUDA's
     folders off `PATH`, `CUDA_PATH` unset): `cuBLAS (cublas64_13.dll) is
     neither next to the CUDA module nor on the search path: unzip the CUDA
     package next to the program or install NVIDIA's CUDA 13 runtime`; with
     no driver, `no NVIDIA driver is installed: install NVIDIA's driver for
     CUDA 13 or later`. **No error box:** loading a file that is no DLL made
     Windows show its "Bad Image" box on the desktop besides failing (the
     test's text file did); a server would have waited for someone to click
     OK. Every load of the module and of the CUDA libraries now sets the
     thread's error mode (`SEM_FAILCRITICALERRORS`) for that call, and the
     reason comes back as text only. Not checked here: the Linux module
     (`libneuromz_cuda.so`, `dlopen`, `/proc/self/exe`).
     **The Linux review (2026-12-02),** GCC 12, Clang 14, and CI's CUDA
     job (no GPU):
     - The loader turned `dlsym`'s object pointer into a function pointer
       by a cast, which ISO C does not define and GCC's `-pedantic`
       refuses (`-Werror`: every GCC build failed). It now copies the
       pointer (`memcpy`), with a compile-time check that the two have the
       same size, as POSIX and Windows guarantee.
     - The module links with `--no-undefined`, so a library function the
       glue does not forward fails the link instead of `dlopen`, and with
       `--exclude-libs,ALL`, so the static CUDA runtime's names stay inside
       it: it exports `nmz_cuda_module_abi` and `nmz_cuda_module_backend`
       only (CI checks both with `nm -D` and `ldd -r`, that the test
       programs import no CUDA library, and that the module loads and says
       `no NVIDIA driver is installed`).
     - macOS has no `/proc/self/exe`: the program's folder comes from
       `_NSGetExecutablePath` there (no CUDA on macOS, but `show device`
       names the folder instead of `?`).
     - The message says "unpack the CUDA package" on Linux (a `.tar.gz`),
       "unzip" on Windows.
     - The search order is unchanged: next to the program, then
       `cuda_module` / `nmz_cuda_module_set`, then `NMZ_CUDA_MODULE`;
       `dlopen(RTLD_NOW | RTLD_LOCAL)`, so a module with a missing
       dependency is refused when it is loaded, with `dlerror`'s words.

### Lazy windows on the threads and the GPU (2026-12-01)

225. **A lazy dataset's windows are cut by the threads, and on the GPU.**
     Decision 223 cut a batch's windows on one thread and, on a device,
     uploaded every batch: on this machine's GTX 1660 Ti an epoch of the
     29,801 windows of 200 × 72 (z-scored; a net of 16 hidden units, Adam,
     batch 64) took 4.29 s, against 0.61 s for the windows made at once and
     resident on the device.
     - **On the host, by the threads:** `nmz__dataset_rows` cuts a batch's
       windows in parallel (OpenMP, `nmz_threads`). Each window is its own
       and computed the same whichever thread cuts it, so the numbers do
       not depend on the thread count: 4.29 → 1.77 s an epoch on the GPU,
       15.7 → 14.2 s on the CPU (6 threads), the same weights.
       The two `omp` loops (here and in training's resident series) are
       inside `#ifdef _OPENMP`, as every other one: GCC's `-Wall` refuses an
       unknown pragma in a build without OpenMP (found on Linux).
     - **On the device:** backend ABI 5 adds `window_rows` and
       `nmz_window_src` (`neuromz_backend.h`). Where the backend has it,
       training makes a lazy dataset resident as its series: one block on
       the device with the columns its inputs read (float or double, as the
       dataset holds them), each window's scale (offset and factor, computed
       once on the host by `nmz__wsrc_scale`, on the threads, so the doubles
       of the host's cut), the inputs' modes and the window starts; the
       targets and the epoch's order are resident as for any dataset. The
       kernel cuts each batch, one thread per value: the value in double,
       each step rounded on its own (`__dsub_rn`, `__dmul_rn`, `__dadd_rn`:
       no fused multiply-add, whatever the flags), then rounded to float,
       which are the floats `nmz__wsrc_fill` gives. The step graphs of
       decision 211 record it as they record a resident set's gather.
       Without the op (a host backend, a backend from outside the library),
       with `NMZ_LAZY_DEVICE=0`, for permutation importance's view, with ids
       as inputs, or when the series does not fit on the device, the batches
       are cut on the host as before. The device holds the series' columns
       (8.5 MiB for the windows above, against 1,637 MiB made at once) and 16
       bytes a window.
     - **Measured** (GTX 1660 Ti, i5-8500, 6 threads; the mean of epochs 2
       and 3; `bench_windows`'s series and net):

       | hidden units | cut on the GPU | made at once, resident | cut on the host, threads | one thread (223) |
       |---|---|---|---|---|
       | 16 | 0.288 s | 0.607 s | 1.754 s | 4.29 s |
       | 256 | 0.671 s | 1.001 s | 1.81 s | |

       Cutting on the GPU is faster than gathering the windows made at
       once: it reads 8.5 MiB of series instead of 1.6 GiB of windows. The
       weights are the same bits as with the windows made at once and as
       with the host's cut (230,433 and 3,686,913 parameters).
     - **Against the CPU:** the models' tolerance, 1e-4 (test_gpu), holds
       for a windowed training: 1.4e-5 at most in `gpu/lazy_windows_cut_on_
       device` (four scalings, three epochs of SGD). The benchmark's series
       (an unscaled random walk as the target) trains chaotically: there the
       two devices' weights are 6e-9 apart after 2 SGD steps, 2e-6 after 26
       and 1.5% after 51, as with the windows made at once (the inputs are
       the same bits on both devices); with Adam they part sooner (float on
       the GPU, double on the CPU, decision 211).
     Tested: `gpu/lazy_windows_cut_on_device` (min-max with a range and a
     scale-only column, z-score with a column of window ends, last with a
     stride, none; a float64 column, two series): the windows made at once,
     cut on the GPU with and without graphs, and cut on the host give the
     same weights, and the same losses where the set is resident (the
     host's cut evaluates in chunks of 256 rows, so its losses are summed
     in another order); the CPU within 1e-4. `backend/lazy_windows_device`
     (every build; the fake device's op written in C): the same weights as
     the resident windows and the host's cut, and the series moved once
     instead of every batch.

### One package; when the GPU cannot be used (2026-12-02)

226. **Every way the GPU cannot be used ends on the CPU with a reason
     that says what to do; a machine without a GPU gets one short note.**
     The packages became one per system (the program's C46): the CUDA
     module is next to every program, so the module now loads on machines
     without an NVIDIA GPU, and its `init` is what fails.
     - **The texts** are in `src/backends/cuda/reasons.c`, plain C compiled
       into the module and into the library, so the tests check them
       without a GPU:
       - no driver: `no NVIDIA driver is installed: install NVIDIA's driver
         for CUDA 13 or later`;
       - a driver older than the runtime's major version
         (`cudaErrorInsufficientDriver` with a version): `the NVIDIA driver
         supports CUDA 12.8; this program needs a driver for CUDA 13 or
         later: update the driver`. It said "needs 13.5" before; CUDA's
         minor-version compatibility runs a 13.5 runtime on any CUDA 13
         driver, so the major is what to ask for;
       - a GPU below the lowest architecture compiled (7.5 for CUDA 13,
         which compiles nothing older), checked before any kernel: `Tesla
         P100-PCIE-16GB has compute capability 6.0; this program's GPU code
         is for 7.5 and newer, so it computes on the CPU` (it asked to
         rebuild with `NMZ_CUDA_ARCHITECTURES`, which CUDA 13 cannot do for
         6.0);
       - the probe kernel failing: PTX the driver cannot compile
         (`cudaErrorUnsupportedPtxVersion`: a GPU newer than the machine
         code, so its code is the PTX, and a driver older than the CUDA that
         wrote it) says to update the driver; no code for the GPU
         (`cudaErrorNoKernelImageForDevice`) names the architecture a build
         needs; anything else gives CUDA's words.
     - **"auto"'s note:** no module, no driver and no CUDA device mean the
       same thing to the person training (this machine has no GPU to use),
       and every training prints the note, so all three now note
       `auto: no usable GPU, using the CPU` (it was `no CUDA module, using
       the CPU` for the first only; a package on a machine without a driver
       printed the driver's full sentence on every training).
       `show device` and `nmz_backend_query("cuda")` keep the reason. A GPU
       that is there but cannot be used (too old, an old driver, cuBLAS
       missing) is a surprise, so its note keeps the reason in full. The
       guides' outputs are then the same for a build from source, a
       package on a machine without a GPU and one whose GPU is hidden.
     - **The runtime's version** comes from `CUDART_VERSION` when
       `cudaRuntimeGetVersion` gives none: on Windows it gives 0 without a
       driver, and the reason asked for "a driver for CUDA 0" (CI's Windows
       CUDA job, through the fallback test, found it).
     - **The no-module reason** names where the module comes from: `the
       NeuroMZ package has it there (from source: configure with
       -DNMZ_CUDA=ON), or set cuda_module to its folder`.
     - **Tests:** `backend/cuda_reasons` (the texts, and which are "no GPU
       here"); `cuda_fallback_{no_driver,old_driver,old_gpu,old_ptx}`
       (`tests/test_cuda_fallback.c` with `tests/fake_cuda_noinit.c`, a
       module of this ABI whose `init` fails as the real one does): the
       module loads, `"cuda"` is unusable with the case's reason, selecting
       it fails with it, `"auto"` is the CPU with the right note, and a net
       trains there to the same loss and outputs as on `"cpu"`. The test
       program is built into the fake module's folder: next to a real
       module (a CUDA build's tests folder) the loader would take that one
       first.
     - **Only a real machine can confirm:** that CUDA 13's runtime still
       enumerates a pre-Turing GPU under a driver that has it (R580 is the
       last branch for Maxwell, Pascal and Volta), so that the compute
       capability check is reached rather than a runtime error (either ends
       on the CPU with CUDA's words); the error a CUDA 12 driver gives a 13.5
       runtime; PTX on a GPU newer than 12.0; and that a GPU in a bad state
       cannot make `cudaGetDeviceCount` or the probe hang (the driver's
       timeouts, not the library's).
     - The tables of `src/text/unicode_tables.h` come from the Unicode
       Character Database 15.1.0; the header now carries the Unicode
       License v3 notice, as the packages' THIRD-PARTY-NOTICES do.

## 11. Device backends (release 2.1)

### 11.1 The layer

```
 layers (dense.c, lstm.c, attention.c, …)       the engine (net.c, train.c)
        │  ctx->backend->gemm(…), ->lstm_cell_forward(…), …       │
        ▼                                                         ▼
 nmz_backend  ── memory: alloc release upload download sync ──────┘
   ├─ "cpu"          the reference loops + fused kernels         (backend_cpu.c)
   ├─ "cpu-generic"  the same ops, no fused kernels              (testing)
   └─ "cuda"         cuBLAS + kernels, device memory    (src/backends/cuda/, §11.7)
```

Every layer computes through the backend in its context; the optimizer,
clipping, normalisation, the loss and the training loop's gathers through
`net->be`. Pointers come from `nmz__r/w/u(be, tensor)`. The ops are listed
in `neuromz_backend.h` with their exact contracts (row-major, strides,
which outputs are added into, which scalars are valid only after `sync`).

### 11.2 The CPU backend and cpu-generic

The CPU table is the reference loops (decision 128). `cpu-generic` shares its ops and
leaves the fused kernels out, so on the CPU it runs exactly what a GPU
runs: one input GEMM for all time steps, a recurrent GEMM and a cell op
per step, im2col over the whole batch and one GEMM per pass; it is the
reference the device path is tested against (decision 133). Since decision
208 "the CPU" has a second table, the fast kernels
(`src/backends/cpu_fast/`), which it runs when `nmz_cpu_kernels_set` or
`nmz_cpu_kernels_set_thread` asks for them; the reference stays the
library's default.

### 11.3 Tensors on devices

A tensor's `dev` (struct `nmz_tensor_dev`: owning backend, device pointer,
capacity, which copy is newer) appears the first time a device backend
asks for the tensor's data (decision 129). Host code keeps working as long
as it goes through the accessors (`nmz__hr/hw/hu` in the library, the
public accessors outside it, decision 130).

### 11.4 Selection

`nmz_backend_select("auto" | "cpu" | "cuda")`, `nmz_backend_info`,
`nmz_backend_query`, `nmz_backend_count/name` (decision 132). A device
backend's `init` runs once, the first time it is selected or queried, and
its answer (usable, or why not) is remembered.

### 11.5 Training on a device

Decision 136: the data set is copied once, batches are gathered on the
device, and per batch only the loss (and the clipping norm) come back. A
lazy dataset's series is copied instead, and its windows are cut there
(decision 225).

### 11.6 Adding a backend (HIP, Vulkan, OpenCL, …)

1. Write `src/backends/<name>/backend_<name>.<ext>` exporting
   `const nmz_backend *nmz__<name>_backend(void)`: fill the table of
   `neuromz_backend.h` — `init` (find the device lazily; return
   `NMZ_ERR_UNSUPPORTED` and the reason when there is none, never crash),
   `info`, the memory functions (`alloc` reports failures with
   `nmz_backend_error(NMZ_ERR_NOMEM, …)`), `sync`, and every required op.
   Leave the fused kernels NULL: the layers then compose them from the
   required ops.
2. Add one `add_slot()` line to `builtins()` in `backend.c`, under a
   compile-time switch, and the sources and the switch to CMake (as
   `NMZ_CUDA` does).
3. Test it the way the CUDA backend is tested (§11.7): every op against
   the CPU on random inputs, the gradient checks of every layer type,
   training parity. The engine, the layers and the file format need no
   change; `nmz_backend_register` also adds a backend from outside the
   library (the test suite's fake device is one).

### 11.7 The CUDA backend

```
 nmz__cuda_backend()            src/backends/cuda/backend_cuda.cu, behind extern "C"
   init      driver → device → compute capability → probe kernel →
             cuBLAS (loaded at run time) → stream, handle, pinned slots
   memory    cudaMalloc under a cap, every block in a table (used, peak)
   GEMM      cuBLAS SGEMM; attention: strided batched SGEMM per batch row
   the rest  grid-stride kernels (element-wise), one warp per row
             (softmax, LayerNorm, losses, short attention), two-pass
             double reductions, one block per row for whole sequences
             (rnn, lstm, gru)
   scalars   queued into pinned memory, valid after sync
```

Building and choosing it: `-DNMZ_CUDA=ON`, `NMZ_CUDA_ARCHITECTURES`
(decision 139), `nmz_backend_select("cuda" | "auto")`. What runs where:
the dense and convolution layers compose cuBLAS products with bias and
activation kernels (im2col over the whole batch and one GEMM per pass);
the recurrent layers use the fused sequence kernels (decision 146);
attention uses batched products for training and warp kernels for
generation (decision 147); the optimizers, clipping, normalisation and the
training loop's gathers are kernels; nothing in an epoch moves to the host
but the batch loss (decision 136). Tests: decision 141. Memory: decision
142. Determinism: decision 144.

Deferred (not in 2.1): half precision and tensor cores (the GTX 1660 Ti
has none); several GPUs; a persistent kernel for whole recurrent stacks;
cuDNN (another large run-time dependency, for convolutions that are
already cuBLAS-bound here); CUDA graphs to cut the remaining launch cost of
short batches. (Both came later: cuDNN for the convolutions, as an
optional GPU driver, in decision 210; CUDA graphs in decision 211.)

### 11.8 Threads

The library's own state is per net; what is shared is the backend
registry, the process-wide selection (one lock) and the CUDA device
(decision 158). A thread chooses its device with
`nmz_backend_select_thread`; the CUDA backend gives each thread a stream,
a cuBLAS handle and buffers of its own, so nets on different threads run
side by side, on the CPU and on the GPU, with the results of sequential
runs. A net belongs to one thread at a time and may move between calls.
Those per-thread states come from a pool and go back to it when their
thread ends (decision 203): a program may start a thread per request.
