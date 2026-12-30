# NeuroMZ library — design

NeuroMZ is a neural-network engine in C11 for building, training, importing and serving
models, correct and inspectable first, fast second. A beginner trains a network with one command, an advanced user sets every
layer and option, and every intermediate value (`z`, `a`, `δ`, gradients, updates) can be
shown. This document states how the library is built and why, one rule at a time.
Measurements are in [BENCHMARKS.md](BENCHMARKS.md); the program, server and protocol have
their own design documents.

## Contents

1. [Principles](#1-principles)
2. [Source layout](#2-source-layout)
3. [Core data model](#3-core-data-model)
4. [Numerics and determinism](#4-numerics-and-determinism)
5. [Initialisation](#5-initialisation)
6. [Layers](#6-layers)
7. [Losses, links and metrics](#7-losses-links-and-metrics)
8. [Training](#8-training)
9. [Defaults](#9-defaults)
10. [Data](#10-data)
11. [Text models](#11-text-models)
12. [Imports](#12-imports)
13. [Prediction and analysis](#13-prediction-and-analysis)
14. [Trace and teaching tools](#14-trace-and-teaching-tools)
15. [Public API and errors](#15-public-api-and-errors)
16. [The `.nmz` model file](#16-the-nmz-model-file)
17. [The `.nmzd` table file](#17-the-nmzd-table-file)
18. [Device backends](#18-device-backends)
19. [Fast CPU kernels](#19-fast-cpu-kernels)
20. [The CUDA backend](#20-the-cuda-backend)
21. [Threads and serving](#21-threads-and-serving)
22. [The program's rules](#22-the-programs-rules)
23. [Build, platforms, versions, tests](#23-build-platforms-versions-tests)

---

## 1. Principles

- **The library never prints** and never calls `exit()`, `abort()` or `assert()`: progress
  goes through callbacks, errors through a status and `nmz_last_error()`, since only the
  host program knows where output belongs.
- **No mutable globals** but the thread-local error message and five process-wide settings
  (backend, CPU kernels, GPU driver, CUDA graphs, thread count; the first three also per
  thread).
- **The reference arithmetic is kept bit for bit**, because every result was checked
  against it and `trace`, `step` and `gradcheck` show it; speed comes from explicitly chosen
  second paths (fast CPU kernels, devices). A golden probe (public API only: every layer
  type trained, traced, gradient-checked, generating; fixtures loaded) pins its outputs and
  model files byte for byte. It changes only on purpose, said in the changelog: in 2.1.0 the
  Transformer's attention gradients round a score row once (§6.6), so its reference results
  differ from 2.0.0's in the last digits.
- **OS code lives in `src/platform/platform.c`** (UTF-8 file names on Windows, the registry
  lock, loading shared libraries, seeks past 2 GiB); the rest is C11 with no `#if` on the
  OS, only compiler attributes, strict-C11 feature macros and backends behind the ops table.
  Each repository has one such layer (program `src/platform.c`, protocol `src/sock.c`,
  server `src/plat.c` + `src/service.c`; tests one helper each).
- **Nothing needs Python** to build, test or run (only local comparison experiments use it,
  in their own virtual environment). **Results are reported as measured** (BENCHMARKS.md).
- **v1's faults, and the rules that replaced them:**

  | v1 problem | the rule |
  |---|---|
  | multi-output backprop updated only column 0 | per-layer `δ`, `dW = xᵀδ`; test `xor_and` |
  | weights updated before δ propagated | backward computes every gradient; the update is a separate pass |
  | global state | an `nmz_net *` handle |
  | wrong softsign/softplus/gaussian derivatives | a gradient check of every activation and loss |
  | biased init, no `srand` | Glorot/He uniform from a seeded PCG32 |
  | no epoch limit, stop on the last sample | whole-set loss per epoch, `max_epochs` |
  | raw struct dump | portable little-endian format, magic, version, CRC |
  | overflows, use-after-free, NULL dereferences | every test under ASan + UBSan (`-O1`; the memory tests on their small models) |
  | a fixed 32-byte token buffer | a dynamic line reader |

## 2. Source layout

```
include/neuromz.h          public API;  neuromz_layer.h  layer-author API;  neuromz_backend.h  backend API
src/internal.h             private declarations shared by every directory
src/core/       error, tensor, rng (PCG32), net (stack, forward/backward, step), train, loss (MSE,
                softmax+CE), loss_heads, normalize (+ schedules, names), predict, trace, gradcheck,
                build_id, diffusion (schedule, timestep embedding, the data's rows, DDIM)
src/layers/     activation, dense, conv2d, pool2d, batchnorm, shape_layers (maxpool2d, flatten,
                dropout), residual, time_layers, patches, unpatch, join, recurrent (embedding, rnn,
                orthogonal init),
                lstm, gru, attention, posenc, layernorm, ffn, transformer (block, tied output),
                decoder_parts (rmsnorm, rope_attention, glu_ffn), transformer_parts.h
src/backends/   backend.c (registry, selection, device copies), cuda_loader.c, cpu/ (backend_cpu.c,
                matmul.c), cpu_fast/ (GEMM, AVX2 kernel, cpu_fast_ops.h), cuda/ (backend_cuda.cu,
                module.c/.h, reasons.c/.h)
src/io/         nmz.c, table.c, csv.c, nmzd.c, table_internal.h, dataset.c (CSV, IDX, CIFAR-10),
                safetensors.c, weights.c/.h, pytorch_zip.c, onnx.c, dequant.c, import.c, gpt2.c, llama.c
src/text/       text.c (UTF-8, vocabularies, text datasets), bpe.c (+ unicode_tables.h), generate.c
src/model/      model.c (`new`), spec.c (layer grammar), spec_old.c (older forms), train_opts.c,
                train_settings.c (the training settings by name), defaults.c
src/platform/   platform.c
tests/          test_*.c, data/ (fixtures), package/ (a find_package consumer)
examples/       xor.csv, xor_and.csv, iris*.csv, names_en.txt, names_ar.txt, DATASETS.md, api_xor.c,
                api_mnist.c, bench_conv.c, bench_matmul.c, bench_device.c
bench/          bench_cpu.c, bench_gpu.c, bench_windows.c, run.sh, torch_bench.py
scripts/        get_mnist.*, get_cifar10.*, get_text.* (.sh, .ps1), strip_wikitext.awk, linux-check.sh
cmake/          neuromzConfig.cmake.in, build_id.cmake
legacy/         the v1 sources, unchanged (tags v1-legacy, v1.0)
```

- A helper shared inside a directory is `static inline` in its private header or a
  private `nmz__` function declared there; the CUDA backend stays one file, since a split
  nobody compiled is not safe.
- The program is its own repository and uses only the public headers. The library keeps
  the tests, C examples, benchmarks and data scripts (one copy of the checksums); the
  small example datasets are in both repositories, since both test suites read them.

## 3. Core data model

```c
typedef struct nmz_tensor {
    int rank; int64_t shape[NMZ_MAX_RANK]; /* NMZ_MAX_RANK 4; shape[0] = batch */
    int64_t size, capacity;              /* floats used, allocated           */
    float *data;                         /* row-major, host memory           */
    struct nmz_tensor_dev *dev;          /* device copy (§18) or NULL        */
} nmz_tensor;
```

- **One dtype, float32**, ids included (exact to 2²⁴ = 16.7 M), keeping engine and trace
  simple; **row-major, batch-first** (`[B, F]`, `[B, T, F]`, `[B, C, H, W]`).
  `nmz_tensor_reshape` reuses a large-enough allocation, so activations are allocated once.
- **Every size is 64-bit** (since 2.3.0): dimensions, element counts, indexes, rows, steps
  and parameter counts are `int64_t`, byte sizes `size_t`, never `long` (32 bits on Windows);
  ranks, kinds, flags and counts of layers or heads stay `int`. Nothing caps a tensor's
  elements: `nmz__shape_size` refuses only a product past `int64_t` or bytes past `size_t`,
  and the memory check is the only other bound. Products of sizes are made in 64 bits
  (`nmz__mul64`, or `nmz__mul_sat` for bytes that feed a check). Where a value travels as a
  float (token ids) it is exact to 2²⁴, and the code keeps to that (a vocabulary of at most
  2²⁴). Positions a layer or the engine keeps (a max-pool's winners, `posenc`'s carried
  offset, the rows a device reads a dataset by) are `int64_t`, stored two floats each in a
  tensor's storage (`nmz__pos_reshape`, `NMZ__POS`) so they move and are counted like any
  tensor; the trace shows them as floats (`nmz__pos_view`).
- **A net owns** its input shape, layers, one activation per boundary (`acts[0]` the input
  copy, `acts[i+1]` layer i's output) and its gradient (`dacts[i]`), loss and heads, PRNG,
  optimizer state, training settings, class names, normalization, vocabulary or tokenizer,
  generation settings, trace callback and step counter.
- **Layers are tables of functions** (`nmz_layer_ops` in `neuromz_layer.h`: `type`, `setup`
  from the per-sample input shape, `init_params` seeing the next layer, `forward`,
  `backward` adding into parameter gradients, `param_count`/`param` returning
  `nmz_param {name, value, grad}` pairs, `save_config`/`load_config`, `describe`,
  `destroy`, then the optional `state`, `flags`, `bind`, `buffers`, `memory`). The engine talks to
  layers only through it: a new layer is one `.c` file and one registry line (type name →
  `load_config`). `nmz_ctx` carries the backend, `carry`, the training flag, the PRNG and
  the trace callback.
- **Parameters come paired with their gradients**, so optimizer, saver, gradcheck and trace
  iterate one list and never mismatch; **the engine zeroes gradients and layers add**, so
  shared weights (RNN steps, tied output) need no special case.
- **Training's state is allocated when training needs it**: a gradient has its shape from the
  start but its values from the first backward pass, and the optimizer's state (SGD's
  velocity, Adam's two moments) from the first update that uses it, each checked first
  (`nmz__pass_check`, `nmz__moments_check`). A model loaded, built or imported for
  generation, prediction or a view holds its weights only (SmolLM-135M generating: a peak of
  532 MiB, where the gradients and moments made with the model took it to 2,071 MiB). A file's
  optimizer state stays in the file until an update needs it, and is copied from the file
  when the model is saved before then. The load reads the state's head (the optimizer, its
  step) and passes over its values: their CRC-32 is the file's `opt_crc` section, combined
  with the CRCs before and after them into the footer's (`nmz__crc32_shift`), so the rest of
  the file is checked whole and the values when they are read back or copied (a file changed
  since is refused then). Reading SmolLM-135M with Adam's state takes 1.4 s, not 2.5.
  `nmz_net_drop_training_state` gives all of it back.
- **The top level is a sequential stack**; residual wiring is a composite layer (`block`,
  `res`) owning its parts, calling them through their tables with its own buffers and
  exposing their parameters under prefixed names. A graph engine would exceed the models'
  needs and be harder to trace.
- **Optional fields, appended (older tables leave them NULL/0), instead of parallel
  interfaces**: `state` + `flags` (the engine never asks which layers are recurrent), `bind`
  (weight tying, called at build and after load, since `setup` sees only shapes),
  `buffers` (non-parameter tensors, to free device memory), `memory` (what a pass of a given
  batch shapes and runs, so training's memory is known before it starts). Flags: `DISCRETE_INPUT` (ids:
  no input gradient, not perturbed by gradcheck), `NO_DECAY`, `BACKEND` (computes through
  the context's backend).
- **Ownership**: `nmz_net_add` takes the layer even on failure; out-parameter objects belong
  to the caller (`*_free`); layer factories return `NULL` on failure. These structs grow
  by appended fields, so code built against older headers is recompiled (the library is
  static by default).

## 4. Numerics and determinism

- **Float storage, double accumulation** (dot products, loss sums, softmax, LayerNorm
  statistics, attention scores, reductions, reference optimizers), which makes the gradient
  check reliable. Float sums by choice: the blocked product and the im2col forward
  (vectorisable); conv weight gradients use 8 partial sums and a double batch accumulator;
  recurrent backward dots four double partial sums (`nmz__dot`, LSTM backward ~⅓ faster).
- **PCG32** (the same everywhere, unlike `rand()`), Lemire's rejection for bounded integers,
  Box–Muller for normals. **One generator per net** drives init, shuffling and dropout and
  is saved, so seed + commands reproduce results; generation, importance, part order and
  random validation picks use their own streams (or a copy). **Without `--seed` every new
  model gets a seed of its own** (`nmz_random_seed`, below 10¹² so it can be typed back),
  shown by `--explain` as `[random]`; a model is made again with `--seed` and that number.
  `reinit` without a seed does the same.
- **`nmz_matmul` is bit-identical to the naive loops**: same sum order (increasing k, one
  float add at a time), only reordered tiles (B blocks in cache, a 1 × 32 C tile in 8 SSE
  registers at -O3 without -ffast-math; ~7–10× faster). Transposed operands are copied once,
  except products of ≤ 8 rows, which split by column blocks and read Bᵀ in place eight
  columns at a time in the same order (`NMZ_MM_TRANS_B`; the copy cost 154 MB per GPT-2
  token). A row of C depends only on its row of A, which keeps the KV cache exact.
- **No contraction**: `-ffp-contract=off` (GCC, Clang, which contracts by default), MSVC
  `/fp:precise`, CUDA `--fmad=false`; platforms agree where libm does (XOR quick mode: 172
  epochs on GCC/Linux and MSVC/Windows).
- **OpenMP (`-DNMZ_OPENMP=ON`) changes no result**: one thread computes each number in the
  serial order (product row blocks, attention (row, key/value head) groups, a convolution
  sample's im2col/dcol rows, filters and col2im channels, samples in order); small products
  stay serial (an `if` clause) and the attention core takes a thread per 2¹⁵ multiply-adds,
  so generation pays no thread start; pragmas sit in `#ifdef
  _OPENMP` (GCC `-Wall`); without OpenMP the build is serial with a warning.
- **The thread count is the library's** (`nmz_threads_set(n)`, 0 = OpenMP's default;
  `nmz_threads()` in every region), since the runtime reads `OMP_NUM_THREADS` before `main`
  and `omp_set_num_threads` is per calling thread.
- **Guarantees**: the reference CPU path gives the same bits at any thread count, with or
  without OpenMP; the fast path at any thread count, per machine (FMA or portable) and
  build; CUDA repeats bit for bit and meets §20's tolerances.

## 5. Initialisation

- **Glorot and He uniform** (the normal variants' variances, bounded: no outliers in small
  nets); biases 0.
- **`NMZ_INIT_AUTO` is resolved at build from the next layer** (He before relu/leaky_relu,
  else Glorot; conv He unless tanh/sigmoid follows), so `init_params` is a step of
  `nmz_net_build` (implicit in the first forward, train or save).
- **Recurrent W_h is orthogonal** per H×H gate block (W_x Glorot): all singular values 1, so
  repeated products neither shrink nor grow h (Glorot W_hh's spread ≈ 0–2). Two-pass modified
  Gram–Schmidt in double, no linear-algebra library; WᵀW = I within 1e-7. `xavier` keeps
  Glorot; dense, conv and embedding reject `orthogonal`.
- **LSTM forget bias 1** (Gers 2000, Jozefowicz 2015: σ(1) = 0.73 keeps state and gradient
  from the first epoch); `H:lstm:forget_bias=F`, saved.
- **Learned positions N(0, 0.02²)**, small beside Glorot character vectors (≈ 0.1), as GPT-2.
  **Batchnorm** γ 1, β 0, running mean 0, variance 1 (`nmz_net_reinit` restores).

## 6. Layers

| type | per-sample shapes | parameters | notes |
|---|---|---|---|
| `dense` | `[…, I]` → `[…, U]` | `W [I, U]`, `b` | on the last dimension |
| `activation` | same | — | linear, sigmoid, tanh, relu, leaky_relu=α, softmax, gelu, gelu_tanh |
| `conv2d` | `[C, H, W]` → `[F, OH, OW]` | `W [F, C, KH, KW]`, `b [F]` | stride, padding or `same` |
| `maxpool2d`, `pool2d` | `[C, H, W]` → `[C, OH, OW]` | — | square max; max/avg kh × kw, strides sh × sw, `OH = (H − kh)/sh + 1` |
| `flatten`, `dropout` | flat / same | — | |
| `batchnorm` | `[F]`, `[T, F]`, `[C, H, W]` | `gamma`, `beta [F]` | |
| `residual` | x's shape | parts', `f0.W`, … | `y = x + f(x)` |
| `last_step`, `time_mean` | `[T, H]` → `[H]` | — | `x_{T−1}`; mean over steps |
| `embedding` | `[T]` ids → `[T, D]` | `W [V, D]` | |
| `rnn`, `lstm`, `gru` | `[T, D]` → `[T, H]` | `W_x`, `W_h`, `b` | gates side by side |
| `posenc` | `[T, D]` | learned `P [max_len, D]`; sinusoidal none | `y_t = x_t + P[offset + t]` |
| `layernorm` | same | `g`, `b [D]` | |
| `attention` | `[T, D]` | `W_qkv [D, 3E]`, `b_qkv`, `W_o [E, D]`, `b_o` | E = heads × head_dim |
| `ffn` | `[T, D]` | `W1 [D, F]`, `b1`, `W2 [F, D]`, `b2` | gelu or relu |
| `block` | `[T, D]` | parts' 12, `ln1.g`, `attn.W_qkv`, … | `h = x + drop(attn(LN1 x))`, `y = h + drop(ffn(LN2 h))` |
| `tied_output` | `[T, D]` → `[T, V]` | optional `b [V]` + embedding's `W` | `z = x·Eᵀ + b` |
| `rmsnorm` | same | `g` | ε stored (1e-5 or 1e-6); mean of squares in double |
| `rope_attention` | `[T, D]` | `Wq`, `Wk`, `Wv`, `Wo` (+ optional q/k/v biases) | rotary, grouped heads |
| `glu_ffn` | `[T, D]` | `Wg`, `Wu`, `Wd` | `(act(x·Wg) ⊙ x·Wu)·Wd`, silu or gelu_tanh |

### 6.1 Dense, activation, dropout

- **`W` is `[in, out]`, `z = x·W + b`**: `W_ij` runs from input i to neuron j, as in
  textbooks. **Activation is its own layer**, so `z` and `a` are separate values
  (`nmz_net_add_dense` adds the pair). Dense acting on the last dimension is already a
  per-step head on `[B, T, H]`.
- **GELU is the exact x·Φ(x)** (the formula a student looks up); `gelu_tanh` is GPT-2's
  approximation, for imports.
- **Dropout is inverted** and draws from the net's PRNG (`nmz_ctx.rng`), so masks repeat and
  gradcheck (which replays the PRNG) checks it in training mode. Between recurrent layers it
  masks outputs only; variational dropout would need a hook inside the recurrent layer.

### 6.2 Convolution, pooling, batch normalisation

- **Cross-correlation with `[F, C, KH, KW]` weights**, as other libraries. **im2col is the
  default and the naive loops stay** as readable reference (`nmz_layer_conv2d_set_algo`;
  agreement 1e-5; im2col ~2× faster at the default -O3).
- **Max pooling** has no padding; ties go to the first maximum in row-major order;
  overlapping windows add gradients; the winners are `int64_t` positions in the plane. `pool2d` adds any window, stride (0 = window) and
  averaging (divisor kh·kw: windows are full); square max specs still build `maxpool2d`, so
  old files and specs keep their meaning.
- **Flatten is explicit in the library** (dense after `[C, H, W]` would mix only the W axis);
  the model builder inserts and announces one before a dense layer after conv/pool.
- **Batch normalisation is per feature as the next layer sees it** (`[F]` per value,
  `[C, H, W]` per channel over positions, `[T, F]` per value over steps): batch mean and
  biased variance in training, running statistics updated as PyTorch does
  (`(1 − m)·running + m·batch`, unbiased variance; m 0.1 in (0, 1], ε 1e-5 in (0, 1)) and
  used as constants in evaluation. A batch with one value per feature is normalised with the
  running statistics, unchanged, instead of failing.
- **Running statistics are config**, not parameters (the optimizer, AdamW and gradcheck
  would see them) nor state (epochs would reset them): saved with the layer, restored around
  training-mode gradient checks, kept with the best epoch by early stopping.

### 6.3 Residual and time layers

- **`res( LAYER ... )` is a composite like `block`**: written as its parts in series, separated by
  spaces like `join( ... )`, with no width of its own (it takes the width and shape it receives); the
  last part is linear unless written. f must keep x's shape (a projection shortcut would be a second
  branch; "res( ... ) turns the input 3x64x64 into 3x31x31"); the older `W:res(LAYER,...)` is refused
  with the command in this form. Parameters `f<i>.<name>`
  (nested `f2.f0.W`); part events carry `detail` `f<i>` or `f<i>.<own detail>` (`f1.relu`);
  at most one part carries state; no embedding or tied output inside; gradcheck's kink
  detector looks in. Its config nests its parts' layer records (§16), at most 8 levels and
  64 parts on load.
- **`last_step` and `time_mean` are layers** (usable after any sequence layer, rather than an
  option on each); they use the batch's T; text models reject them (they predict every step).
- **Time series are written like text models**, every layer a number: `new 64x4 32:proj 32
  32:heads=4 32:last 1:linear`. With a series layer (`N:proj`, `N:rnn|lstm|gru`, `N:last`,
  `N:mean`), `STEPSxFEATURES` is `[T, F]`, else `1×H×W`. `N:proj` (first, optional) maps each
  step's features to the width and adds the positions (`pos=learned`, the default with blocks,
  `pos=sin` or `pos=none`; a context of T); a plain number is a pre-LN block (as in text models: one
  head per 64 of width; `:heads=H` alone, H of width/H; `:head_dim=K` alone, width/K of K; both as written) and needs `N:proj` before it; recurrent layers read the features directly (W_x is
  the projection), so positions with no block are refused. `N:last` or `N:mean` (the width it
  receives) turns the steps into one vector, and dense layers follow; `res( ... )` takes blocks
  and recurrent layers in the sequence part. `D:patch:k=K` first in an image model is a series of the
  image's squares (a weightless `patches` layer, then the dense layer `proj` is, positions, the blocks; the
  mean over the squares unless `W:mean|W:last` is written). After a join, `C:unpatch:k=K C:out` is the inverse:
  a dense layer to C·k·k on every position, then the weightless `unpatch` (the backend's transpose and col2im)
  lays the image's positions out as the image; with `--diffusion` the join gets the timestep as a third branch
  (its sinusoidal embedding is computed on the host when a row is read, so no device needs a sine) and the
  rows' noise is drawn in the data's read (`nmz__diffusion_rows`, after `gather`), not in a layer. The old words (`proj:D`, `pos:`, `block`, `attn`,
  `ffn`, `ln`, `last`, `tmean`, `lstm:H`) are refused with the command in the new form. T is
  fixed, so these are ordinary fixed-size nets: a CSV row is T·F numbers step by step then
  targets, and `--normalize` is per feature over all steps.

### 6.4 Recurrent layers and embeddings

- **The layer owns its time loop** (BPTT inside, adding into shared gradients); the engine
  sees one call per pass, and a device runs the loop as one fused kernel.
- **Any length**: a shape may start with `NMZ_ANY_LENGTH` (0), so text nets take `[B, T]` for
  any T (a window in training, 1 per generated step); sizes are per step.
- **Carried state (truncated BPTT)**: `state(l)` is carried between passes (RNN `[B, H]`,
  LSTM `[B, 2H]` = h | c, GRU `[B, H]`, attention `[B, Tc, 2E]`, posenc its offset), one row
  per stream; `nmz_ctx.carry` uses it; the engine resets it each epoch and around evaluation
  and generation; gradcheck snapshots it. The gradient into it is dropped (window `seq_len`,
  k1 = k2); it is copied values, so nothing needs detaching.
- **Gates side by side**: LSTM `W_x [D, 4H]`, `W_h [H, 4H]`, `b [4H]` in order i f g o; GRU
  `[·, 3H]` in order z r h~; one product per step (separate matrices would quadruple the
  parameter list).
- **The GRU is Cho et al. 2014's**: r applied to h_{t−1} before W_h, one bias per gate,
  `h_t = z⊙h_{t−1} + (1−z)⊙h~`; PyTorch's variant is a speed choice, the original reads as
  "r decides how much of the past the candidate sees".
- **Config**: units, init, resolved init (LSTM + f32 forget bias); unknown init values are
  rejected.
- **Embedding gradients touch only occurring tokens; the optimizer updates the whole matrix**
  (exact Adam; lazy Adam would freeze absent rows with momentum). Ids are checked on the host
  ("token id 7.5 is not an integer in 0..64") before a device sees them.

### 6.5 Transformer parts

`embedding → posenc → block … → layernorm → tied_output (or dense) → softmax`.

- **Each part is an ordinary layer, the block a composite**, so each part has its own
  gradient check and can stand alone; part events carry `detail` `ln1`, `attn`, `ln2`, `ffn`.
- **Pre-LN**: the residual path to the embedding is the identity, so gradients reach the first
  block unchanged (post-LN needs careful warm-up, Xiong et al. 2020); hence a final LayerNorm.
- **Attention**: q, k, v side by side in `W_qkv`, biases everywhere, Glorot, scores / √d;
  the mask is the loop bound `j ≤ max(t, Tf − 1)`, so masked weights are exactly 0 and no
  gradient reaches a key a position does not see; weights `[B, H, T, T]` are kept for backward
  and the trace.
- **Three masks as one rule** (`W:attn=` on a block, since 2.2.0): the first Tf positions see
  one another (`nmz_attn_dims.Tf`, every kernel the same bound). Causal, the default, is Tf 0:
  the text a model learns to continue. Full is Tf = T: an image's squares have no order. Prefix
  is Tf = the sequence's prefix, the positions the layer flagged `NMZ_LAYER_PREFIX` makes (the
  `patch` layer's squares; `nmz_ctx.prefix`, fixed by the model's input, so every pass and
  every block agrees): the prefix sees all of itself, a later position the prefix and the
  positions before it, which is the join of an image and its caption. With no prefix it is
  causal, and in an image model (all squares) full. The cache stays exact for causal and
  prefix blocks once the prefix is in the first pass; a full block cannot run in pieces, so
  a carried pass (generation) refuses it and `nmz_net_generate_check` refuses the model.
- **Positions learned (default) or sinusoidal**; `max_len` is the context
  (`nmz_net_context_length`); longer inputs are an error, generation slides (§11.4).
- **Tying through `bind`**: `tied_output` uses the nearest earlier embedding's transpose
  (input vector and output direction learned together, Press & Wolf 2017), counted and saved
  once, decayed by the embedding's rule. Without bias (`:nobias`) it never touches a bias
  tensor, so a released net leaves nothing on the device.
- **Block dropout** applies to what joins the stream; without it the block adds sub-layer
  outputs with no copies.

### 6.6 Decoder language-model layers

- **`rope_attention`**: `[in, out]` projections; K key/value heads for H query heads (head h
  reads h/(H/K)); rotary pairs (i, i + d/2) ("rotate half") turned by p·θ^(−2i/d), angles in
  float32 as the reference computes them, from a table grown on demand. The cache holds
  rotated keys, so carried passes and session cuts work; its context is the net's.
- **On a device they compute there** (backend ABI 6): the projections are device matrix
  products, `rope_rotate` turns q and k, the attention core is the backend's fused one, each
  query head reading its key/value head in the cache `[B, T, 2·K·d]` itself (ABI 9: no copy
  per head or per step; the key/value gradients sum their query heads'), and `rmsnorm_*`,
  `glu_*` are fused kernels. A backend without these
  ops, or a traced pass, runs the host code, which is the CPU's arithmetic. `res` composes
  them into pre-norm blocks, and `nmz_layer_has_attention` / `nmz_net_context_length` look
  inside `res`.
- **On the host the core shares the Transformer's** (`nmz__ref_attend`, `nmz__fast_attend`
  with the fast kernels): a task is a row and a key/value head, whose H/K query heads score
  each key and weigh each value of the cache in one read, in place in `[B, T, 2·K·d]`. Each
  query's arithmetic and order are a single head's, so a cached pass equals the whole pass
  at any thread count.
- **Its gradients round a score row once** (the reference kernels): ∂L/∂weights of a row is
  kept in double and rounded once into ∂L/∂scores, the decoder's form, for the Transformer's
  attention too. 2.0.0's Transformer rounded the row to float and ∂L/∂scores again, so its
  reference gradients, and `trace`, `step`, `gradcheck` and `compare` of a Transformer, differ
  from 2.0.0's in the last digits since 2.1.0. One rounding is the more exact form and one
  core serves both layers; the fast kernels compute in float and the GPU in its own kernels,
  as before.

## 7. Losses, links and metrics

- **MSE = (1/B) Σ_rows ½ Σ_k (y_k − t_k)²**, so ∂L/∂y = (y − t)/B, the δ derived by hand.
- **Cross-entropy only fused with softmax** (∂L/∂z = (p − t)/B is exact and stable); CE
  without a softmax output is refused; a softmax backward exists for softmax + MSE.
- **One loss or a list of heads** (`nmz_loss_spec_parse`, `nmz_net_set_loss_spec`, `new --loss`):

  ```
  SPEC  = mse | cross_entropy | ce | crossentropy | huber[:delta=D] | gauss | gaussian_nll
        | bce (one head over every output) | HEAD{,HEAD}            (NMZ_LOSS_HEADS)
  HEAD  = KIND:RANGE{:OPT}   KIND = mse | huber | bce | ce | gauss
                             (aliases binary_cross_entropy, cross_entropy, crossentropy, gaussian_nll)
  RANGE = N | N-M (0-based, inclusive)   OPT = w=W | weight=W (> 0, default 1) | delta=D (huber, > 0, default 1)
  ```

  Each output is in exactly one head, checked with the output named ("output 5 of 0-7 is in
  no head", "the gauss head (outputs 9-11) has an odd width 3"); `L = Σ_h w_h·L_h`, each a
  row mean; ≤ 64 heads; `nmz_loss_head` structs via `nmz_net_set_loss_heads` /
  `nmz_net_loss_head`; `nmz_net_loss_spec` gives the canonical spec.
- **Choices in the definitions**: huber's gradient is clamp(e, −δ, δ) (MSE bit for bit below
  δ); bce works on the logit; a ce head contains its softmax and needs a linear output (plain
  `ce` stays fused); gauss reads K means then K log-variances s (no constraint needed),
  clamps s to [−15, 15] (`NMZ_GAUSS_LOGVAR_MIN/MAX`, σ 5.5·10⁻⁴ … 1808) in loss and
  prediction, passes the gradient at the clamp through (as PyTorch, so outputs beyond are
  pulled back) and omits ½·log 2π ≈ 0.919 per target.
- **Targets follow the heads** (gauss reads K targets for 2K outputs), so
  `nmz_net_target_size` can differ from the output size. Class-id data trains only with CE.
- **Forecasting losses run on the host** (double) on every backend: one small copy per
  batch, a sync a loop reporting losses pays anyway; tensor loss ops refuse them.
- **Links**: such nets must end linear (a softmax output, or a sigmoid before bce/ce, is
  refused: σ(σ(z)) barely trains; saved ones still load); `new` makes outputs linear unless
  chosen. `nmz_net_predict` applies links (σ, head softmax, means then σ = e^(s/2)), so a
  prediction is what the model predicts; raw values via `nmz_net_predict_raw` or
  `nmz_net_forward` + `nmz_net_output_links`.
- **Accuracy only where meaningful**: softmax arg-max; MSE with 0/1 targets, every output on
  the right side of 0.5; else NaN. A bce head counts each output's decision (p ≥ 0.5 vs
  t ≥ 0.5, `nmz_net_output_accuracy`), a ce head arg-max; overall = their mean;
  `nmz_net_evaluate_heads` gives per-head loss and accuracy.
- **AUC per bce output** (`nmz_net_output_auc`; `val_auc` with `output_metrics`):
  Mann–Whitney over ranks, ties sharing ranks, because accuracy at 0.5 hides ranking on
  unbalanced targets; off by default (one extra validation pass, host inputs, 8 bytes ×
  rows × outputs).
- **`target_loss = 0` means no target** for huber, gauss and heads (Gaussian NLL goes
  negative). The loss event's detail is the spec, so readers print each head's formula.

## 8. Training

- **Optimizers**: SGD with classical momentum `v ← μ·v − η·g; w ← w + v` (μ = 0 is plain SGD,
  one path); Adam; AdamW `Δ = −η·(m̂/(√v̂ + ε) + λ·w)` (decoupled, so every weight shrinks at
  one rate). Only matrices decay — "rank ≥ 2, not discrete-input, not NO_DECAY" — sparing
  gains (decay fights normalisation) and lookup rows (decay pulls rare ones to 0) without
  per-layer lists; `--decay-all` decays all.
- **Optimizer state lives in the net**, resets on switching, and is saved by default so
  training resumes exactly (`NMZ_SAVE_NO_OPTIMIZER` drops it).
- **Schedules**: per epoch constant, step (`η·γ^floor((e−1)/step_size)`), cosine
  (`η_min + ½(η − η_min)(1 + cos(π(e−1)/max_epochs))`), steps (`--lr-steps 1e-3x3,3e-4x3`,
  any number of pairs: lists the options own, given back by `nmz_train_opts_free`; a net holds one list of its
  own, replaced when its steps change, so the options struct is still copied by value, a copy sharing the lists,
  and `nmz_train_opts_copy` makes one with lists of its own); per batch warm-up +
  cosine (`η·s/W`, then cosine to η_min, the last batch one step above). W = 5 % of updates
  (≥ 10), since early Adam steps are noisy and large ones saturate a fresh attention softmax.
- **Stop rule**: the whole training set's loss after each epoch (evaluation mode)
  `≤ target_loss`, else `max_epochs`. NaN/Inf stops with `NMZ_ERR_NUMERIC`; missing values
  are refused up front, naming the first.
- **Each epoch's shuffle starts from the identity**, so 5 + 5 epochs (also across save/load)
  equal 10.
- **Validation**: the last `val_fraction` (for text, the tail); a separate set
  (`nmz_net_train_val`; all training data then trains); for items a random pick from a copy
  of the net's generator (a list's last rows would never train), its last `n_val` rows.
  `nmz_train_result` reports counts and whether the pick was random. Normalization is fitted
  on the training split.
- **Early stopping** restores the best weights and batchnorm statistics, not the moments;
  `early_stopped` is 1 only when patience ended the run early. The best epoch's weights are copied
  (one buffer of every parameter, on the host and on a device in its memory too) only in a run of
  more than one epoch, and the memory check counts the copy only then.
- **A checkpoint inside an epoch goes on exactly** (2.3.0). A program asks for one
  (`nmz_train_checkpoint_request`, from any callback); the loop takes it at the end of the next
  update, after the queued device steps have run and their counts are read, and calls
  `on_checkpoint` with the net as it is there. The net then carries its position (`ckpt`): the
  epoch, the mini-batches done, the part, the generator as it was before that part's shuffle, the
  loss sums and the clipped count, which a save writes as the `resume` section. A run given the
  same `resume_epoch` and `resume_batch` from that file sets the generator back to the state
  before the shuffle, shuffles again (the same order), skips the mini-batches done, and puts the
  generator where the checkpoint had it, so dropout draws on as before; the sums go on from the
  checkpoint's, and with `shuffle_parts` the part order's generator replays the epochs before.
  The result is the file of the run that never stopped, bit for bit. A position that does not
  match the file's (an older file, a resume at an epoch's start) runs as before 2.3.0.
- **A run of one epoch is measured as it trains** (2.3.0, `measured_in_training`): no pass over
  the training data after it. Its loss is the mean of its mini-batches' losses (each weighted by
  its samples, by its counted targets when they are masked), its accuracy their right answers over
  their rows, counted as an evaluation counts them: on the host from the outputs, on a device by
  the same ops (`count_correct`, `ce_ids_correct`) inside the step, recorded in its graph too, each
  count appended to the device list (`keep`) and read once after the epoch. The validation pass is
  unchanged, so the weights, the checkpoint and the validation loss are those a pass gave. Not for
  host losses or an image output (their pass stays), nor masked one-hot targets on a device, nor a
  run resumed past its last mini-batch. `NMZ_EPOCH_PASS=1` makes the pass and the copy as before.
  With no validation set such a run makes no pass at all, and its memory check counts none: the
  training step is planned a second time instead, adding nothing, so that each op's freed work
  space sits on every tensor the first step made, as in the run's later steps (the pass's ops used
  to cover that).
- **Clipping by global L2 norm** between backward and update, traced as `clip`.
- **Training's memory is worked out before the first step, exactly** (`nmz_net_train_memory`):
  every layer's `memory` op names each tensor of its own a pass shapes, with the shape the pass
  gives it (`nmz_plan_tensor`, transient ones by device slot), and every product it runs
  (`nmz_plan_gemm`, the backend call's arguments); the engine adds the activations and their
  gradients, the batch, and the evaluations' chunks (keyed by tensor: the largest size over the
  passes); the backend's `scratch` op says what each product or fused op takes for itself and
  whether it keeps it (the fast pool) or frees it (the reference's copies, counted per pass with
  the evaluation's batch). Against the library's allocator (`nmz_memory_peak`), the 14 models of
  `tests/memory_cases.c` (7 families, small and large) come out exact with both CPU kernel sets and any thread count; the GPU
  test compares the device's peak (within 1.1 %): a device backend's buffers 0 … `NMZ_WORKSPACE_SLOTS`−1
  are its workspace slots, the plan takes the largest need of each buffer over the passes, less
  what the thread holds already; a fused op the backend declines is planned as the layer's
  generic ops. Before: three times each layer's output, 40–90 % off.
- **A view's passes are planned the same way** (`nmz__view_need`, `nmz__view_check`): attention
  and gate statistics, a trace, a step, a comparison's survival pass and a gradient check give
  their passes (`nmz__pass`: rows, steps, backward, optimizer, applied or previewed, traced,
  recorded with the view's filter), planned in the order they run: the forward (a layer's
  training report repeats its forward ops: they count once), the loss, the backward from the
  last layer; an op's freed work space on what is live at that op; a trace's events replayed
  through the recorder's filter for the copies it keeps; on a device, where each tensor lives (the
  weights only host-computed layers read stay on the host, a residual block's buffers live where
  its parts use them). An optimizer's update reads every weight on the device after the
  backward (applied, or previewed by Adam's family: SGD's preview reads the gradients and the
  velocity only), so it is its own point of the timeline: the tensors that stay between ops and
  every weight. Traced passes plan the kernels they run on (the reference ones on the CPU).
- **Before a refusal, what nothing uses goes**: a check short of the device's memory tears down
  the per-thread states no thread holds (`trim_unheld`, ABI 12), then calls the program's
  reclaim (`nmz_memory_set_reclaim`, also for the host's memory: a server's cached models) and
  looks again; a reclaim's own checks do not reclaim (thread-local).
- **A step that runs out of memory is no step**: the forward and backward allocate before they
  change anything, a failed backward leaves the step count as it was, and the update brings
  every tensor it touches to where it computes before it changes a weight; the error says what
  was needed. Training is refused before its first step when the plan does not fit.
- **Carried state**: row r of batch k+1 continues row r of batch k (no shuffle; reset per
  epoch), and such a model is evaluated with state carried; attention refuses carry in
  training (`new` refuses `--carry` for Transformers).
- **Parts** (`nmz_net_train_parts`): parts per epoch (reordered by `shuffle_parts` from their
  own generator), batches within, one schedule, validation from a set or each part's end,
  sample-weighted losses, patience over epochs; `nmz_net_train_val` is one part, bit for bit;
  `shuffle_from` keeps the listed order until that epoch, whose draw is epoch 1's.
- **Stopping**: a non-zero `on_batch`/`on_epoch` return stops after the batch, keeping its
  weights (`res.stopped`); where the steps are queued on a device (section 12, CUDA graphs) the
  callbacks come one step late, and a stop takes effect after the step already queued behind. Evaluation is not traced and runs in chunks of 64 rows on the
  host, at most the training batch on a device (what trained must evaluate).

## 9. Defaults

Defaults live in the library (`defaults.c`, `nmz_quick_defaults`, `nmz_quick_train_defaults`)
with one-line reasons, so every program gets the same.

- **Quick mode** (`new 2 4 1`): tanh hidden (smooth, zero-centred, no dying in 2–4-unit
  nets), Glorot; one output: sigmoid + MSE, lr 0.5, target 0.001; several: softmax + CE
  (one-hot; multi-label needs `:sigmoid --loss mse`, as it says), lr 0.02 (0.05 stalled on
  some Iris seeds), target 0.07 (Iris plateaus near 0.06–0.07); SGD momentum 0.9.
- **`--optimizer adamw` by hand**: lr 0.001, decay 0.01 (PyTorch's). **Recurrent text**: clip
  5. **Transformers**: no carry, shuffled windows, sequence = context, clip 1, AdamW λ 0.1,
  warm-up + cosine to a tenth of the peak.
- **Numeric sequences**: Adam 0.001 (recurrent and attention weights train poorly with SGD
  at quick rates), ≤ 50 epochs, clip 5 with a recurrent layer else 1, relu head, linear
  single output (a forecast is any number; `:sigmoid` suggested for 0/1). **Forecasting
  losses**: Adam 0.001, ≤ 1000 epochs, no target. **`res` parts**: dense/conv relu, the last
  linear (a correction must go negative).
- **No presets in the library:** a preset is a file of `new`'s arguments that the program
  ships and the user owns (the program's docs/DESIGN.md), so `nmz_model_new` has no `--preset`
  and the library no list of models. Comparisons are made at equal parameter budgets
  (128:rnn ≈ 64:lstm ≈ 75:gru; two Transformer blocks of 32, 4 heads, tied, beside 64:lstm),
  since equal units give an LSTM 4× the weights. Swept rates: one 64-cell LSTM 0.01, two
  LSTMs of 96 0.005, a 128-unit RNN 0.003 (names) / 0.004 (books), small Transformers 0.01 at
  batch 8–16 (tiny Transformers want ~10× Adam's usual 0.001).

## 10. Data

- **CSV numbers** (`nmz__csv_number`): after trimming spaces, tabs, a trailing CR and one pair
  of quotes, `strtod` in the "C" locale must read the whole field (signs, `.5`, `3.`,
  exponents, hex floats), finite within ±3·10^38 (not `inf`, `1e39`, `1,5`, `1 000`). An
  empty cell or `nan` is a missing number (NaN: prediction takes it, training refuses it,
  naming the first). Other non-numbers make a label column, allowed only as the single target
  (else an error naming the line; an empty label is "empty class label"). Empty and `#` lines
  are skipped; the delimiter is `,` unless set.
- **The net splits CSV columns**: `input_size` inputs, then `nmz_net_target_size` targets.
- **IDX and CIFAR-10 pixels stay raw (0..255)**, since scaling is the model's normalization
  (`predict` takes raw images); class counts come from all labels in the file. CIFAR-10
  binary batches are a label byte and R, G, B 32×32 planes, with class names.
- **Normalization belongs to the net** (fitted, not learned; as a layer the optimizer and
  gradcheck would need "non-trainable"): fitted at the first `train`, frozen, saved, applied by
  forward and predict, traced as layer −1, input gradients w.r.t. raw input. Kinds minmax,
  zscore, none; groups per channel for `[C, H, W]` (per-pixel statistics divide by zero on
  MNIST's border), per last-dimension feature, or per value (`NMZ_NORM_GROUPS_FEATURE`, stored
  as the group count, or `norm_groups` before fitting; `norm_apply` maps elements by count and
  divisor). A fit over parts sums them in order and reports its row count.
- **A table is the parsed file; datasets are copies from it.** `nmz_table` (float32 columns,
  labels as class ids, names) never changes after loading, so a server shares one per file;
  `nmz_table_dataset` (columns) and `nmz_table_windows` copy into the one `x`/`y` layout
  training and backends use; `nmz_table_create` builds one from values.
- **A table equals the CSV loader**: row 0 is kept as text and numbers and decided with the
  loader's rule and messages when a dataset is made (a header over the only, numeric target
  is refused, where the loader made class names).
- **Float64 columns** (`v64[c]`) keep CSV values float32 cannot hold and `.nmzd` float64
  columns, since float32 rounding (step 0.000244 at 2650) is visible in a window spanning a
  few dollars; datasets take `(float)`, windows scale from doubles and round once; 12 bytes
  per value. `nmz_table_col_digits` records written digits (`--f64-columns digits` keeps
  float64 above 7); `auto` stays "anything float32 cannot hold" so `.nmzd` windows equal the
  CSV's.
- **Windows** (`nmz_window_opts`): `window` rows of inputs as `[window, inputs]`, targets from
  `horizon` rows after; `minmax`, `zscore`, `last` statistics shared by the scale columns
  (OHLC prices scale together); targets alike or, for differences, by the scale alone; a
  `series` column ends runs; a range (`has_range`, `range_lo/hi`; [0, 1] = minmax bit for
  bit); `scale_only` columns (x·mul); `target_modes` ("none", "same", "diff"; overrides
  `scale_targets`); `rows` (a column marking window ends; stride 1). All scaling is
  x' = (x − off)·mul; `max_bytes` refuses before allocating.
- **Lazy windows** (`lazy`) keep one copy of the read columns, the starts and targets (`x`
  NULL); every reader cuts what it needs with the function that makes windows at once
  (`nmz__wsrc_fill`), so both agree by construction, and 2 000 000 bars × 72 features take
  565 MiB instead of 107 GiB. Cutting is threaded and, where possible, on the device (§20);
  `nmz_dataset_bytes` reports size.
- **`nmz_dataset_concat`** joins sets with equal shapes, target kind and classes (not lazy).
- **Download scripts** (`.sh` and `.ps1`, same checksums; data in `data/`, `NEUROMZ_DATA`
  relocates) check every download and prepared file, so tools cannot change the data. The
  `.ps1` run on PowerShell 5.1 and 7 with built-ins and .NET only, in ASCII (5.1 reads
  BOM-less scripts in the ANSI code page), hashing via .NET (`Get-FileHash` fails in 5.1
  started from 7). Sources: MNIST from two mirrors (the original refuses scripts), MD5 from
  torchvision plus SHA-256; CIFAR-10's MD5 plus per-batch SHA-256; Alice (Gutenberg #11 via
  mirrors); Kalila wa-Dimna from Arabic Wikisource at fixed `oldid` revisions (stable hashes,
  nothing hosted), markup stripped by a 25-line awk script under `LC_ALL=C` (gawk, mawk,
  busybox alike; the PowerShell port checked against it); names from the US Census 1990
  (public domain) and an Arabic list made by hand (CC0). Rejected: Gutenberg for Arabic
  (almost none), Tanzil's Qur'an (no modification allowed; imitation scripture is
  inappropriate), OpenITI (non-commercial). `* text=auto eol=lf` keeps checkouts identical.

## 11. Text models

### 11.1 Characters and sequences

- **Tokens are code points**, sorted (deterministic ids); invalid UTF-8 gives one counted
  U+FFFD per byte (simple, and it resynchronises).
- **Minimal normalisation** (drop a BOM, CR LF/CR → LF). Arabic options, off by default as
  they change the task: `NMZ_TEXT_STRIP_DIACRITICS` (U+064B–U+0652, U+0670, U+0640) and
  `NMZ_TEXT_UNIFY_ALEF` (أ إ آ ٱ → ا), held in `nmz_vocab` so every text the model reads
  gets them (`--strip-diacritics`, `--unify-alef`).
- **The vocabulary is fixed at `new`**: newline + U+0020..U+007E (96 ids, `--vocab ascii`,
  default) or a file's characters (`--vocab FILE`); unknown characters are refused with code
  point, line and column. Datasets store ids, one-hot rows are made per batch (or skipped,
  §20). The newline ends an item, so the vocabulary is just the file's characters.
- **Sequences**: running text in non-overlapping `seq_len` windows (the last piece too);
  items (one per line, empty lines dropped) each `"\n" + line` → `line + "\n"` from position
  0, where generation starts; CSV rows (`nmz_dataset_load_text_csv`, columns `input` and
  `output` by default, quoted fields may hold newlines; known by `.csv` or that header) each
  `input + output` from position 0. A line longer than the context is refused.
- **Masked targets**: padding and a row's input get target −1 and are not counted in loss
  or accuracy (`nmz_dataset.masked`). With class ids (§20) the −1 is the mask on the device
  too; one-hot targets (a trace, `NMZ_CE_IDS=0`) gather masked data on the host.
- **A model remembers its data**: path and, for items, sorted 64-bit FNV-1a hashes (8 bytes
  each; a false match ~10⁻¹¹ at 20 000 names), compared after normalisation with the prime,
  so `--new-only` needs no `--data` (which still overrides).

### 11.2 Byte-level BPE

- **GPT-2's scheme exactly**: its pre-token pattern
  `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+` by hand (tables
  from Unicode 15.1.0 in `unicode_tables.h` with its License v3 notice; White_Space), 256 byte
  tokens (any text round-trips), lowest-rank merges, special tokens (`<|endoftext|>`) first
  when allowed. Word pieces let small GPTs write stories, and GPT-2 reads them.
- **Training** merges the most frequent pair (ties: smaller ids) with per-word counts and a
  lazy heap until no pair repeats (`--bpe N` on the `--vocab` file). GPT-2's `vocab.json`
  and `merges.txt` load and save, ids equal to Hugging Face's. A tokenizer may lack bytes no
  UTF-8 has (encoding drops them), never printable ASCII.
- **The digit rule belongs to the tokenizer** (`nmz_bpe_digits`: 0 grouped = GPT-2, 1 one by
  one, N groups of ≤ N, 255 whole runs); non-default digits are pieces without the leading
  space, as Hugging Face's Digits + ByteLevel. Imports read it from tokenizer.json or infer
  it from the vocabulary (a space+digit token means default, else the longest digit run);
  trained tokenizers keep the default.
- **A net has a vocabulary or a tokenizer**; with one, datasets are token ids and `generate`
  counts tokens, stopping at `<|endoftext|>` with `stop_at_end`; `--tokenizer DIR|FILE.nmz`.
- **The views take either unit** (`nmz__units`: a vocabulary or a tokenizer;
  `nmz_net_encode`, `nmz_net_unit_label`, `nmz_net_unit_name`): a token is shown as its
  text, a space as `␣`, a line break as `⏎`, a byte that is no whole character as `\xNN`,
  in cells of 10 columns where a character takes 5; a heatmap's column is headed by its
  token's first character after a leading space. A rotary attention layer traces its
  rotated keys, values and scores (traced passes run on the host), so the statistics and
  the trace view read the Llama family as the GPT family, each query head with its
  key/value head.

### 11.3 The grammars of `nmz_model_new`

Every layer is `NUMBER:type:option=value`, as in `new 2 4:relu 1:sigmoid` or `8:conv:k=3:relu`;
only options default. The number is what the layer outputs (units, filters, a recurrent width,
embed's width) or the width it keeps (a block, pool, bn, dropout, res, last, mean), so a model reads
as its widths from left to right; `nmz__model_check_widths` compares each kept width with the one
that reaches the layer before anything is built, and the message names the layer that set it.
`flatten` is not written (a dense layer after maps gets one) and `dense:N` is `N`.

The full grammar, text and numeric, is in [FORMATS.md, The layer grammar](FORMATS.md#the-layer-grammar).
Older forms (`conv:8:3`, `pool:2`, `dropout:0.1`, `bn`, `res(...)`, `embed:64`, `pos:`, `block`,
`ln`, `vocab:tied`, ...) are refused by one translator (spec_old.c) with the whole command in the
current form, so one way of writing remains and the parsers know only it; `--data` at `new` is
refused; the grammar is the builder's, not the file format's. `nmz_net_text_line` prints a model
in that grammar's one line.

### 11.4 Generation, the KV cache and sessions

- **Sampling** has its own PCG32 stream (`--seed`): temperature divides logits; top-k keeps
  ties; top-p keeps tokens by probability (ties lower id first) until the mass reaches
  `top_p`, the crossing one included; one uniform draw follows. `repetition_penalty` divides
  a positive logit of a seen token by r, multiplies a negative one. Off, the sampler is the
  unchanged code.
- **Stops**: `stop` and up to 16 `stops`, ending before the earliest; `on_text` streams final
  pieces, holding back bytes that may start a stop (`stop_holdback`), so pieces sum to the
  result and never contain a stop.
- **Batches**: row r uses seed + r and equals a single run; finished rows leave (their state
  rows removed). `--count N` retries with seed + attempt.
- **Chat turn format** (a user prefix and an agent prefix; `chat` section, only when set): data
  of the model, read by a program's chat; the library builds no conversation itself.
- **Stored settings** (length, temperature, end; `generate` section): `nmz_net_gen_opts`
  starts from them (length 0 = the caller asks; temperature else 0.7; the end as `stop`, not
  returned, so callers' stops stay in `stops`).
- **The KV cache is carried state**, so reset, gradcheck and row removal apply unchanged; a
  new position costs one row per layer, appended in place (`nmz__tensor_extend`): a single
  row grows into its storage's room, and only an outgrown storage or a batch (whose rows
  move apart) is copied, once, into the spare buffer with half as much room again, which
  then holds the cache. Since a row's product ignores the others, cached
  output is bit-identical to recomputing (`no_cache`). **Past the window it slides by half**
  (the newest context/2 re-encoded from position 0), as positions are absolute and sliding by
  one would cost a pass per token.
- **Sessions** (`nmz_gen_session_*`) keep state and ids; the next call cuts every cache to the
  common prefix with its prime (`[1, Tc, 2E]` → `[1, m, 2E]`), sets position counters to m and
  feeds the rest (≥ 1 token), so a resent chat encodes only its new turn. No reuse after a
  slide, with `no_cache`, after training, on a length mismatch, or with other recurrent
  state; reuse is bit-exact with the reference kernels.

## 12. Imports

- **Two registries, formats and structures** (`nmz_import`; `nmz_import_ex` also reports the
  dequantised types): formats are detected from the first bytes (safetensors: u64 header
  length, then `{`), so messages say what a file is; `weights.c` is one interface (tensor by
  name, shape outermost first, float32 values).
- **What an import reads is a list** (`nmz_import_files`): the same path resolution as the import,
  then the weights, an ONNX file's external data and the files beside them the import opens when
  they are there, each with a path below one folder. A program sends those to a server, which
  imports them at the same paths: the same model, byte for byte, without sending a checkpoint
  folder's other files (a Hugging Face folder may hold the weights in four formats).
- **No name decides what is built**: structures are recognised by their tensors (GPT-2's
  fused `c_attn`; or `q_proj`, `gate_proj` and a gain-only norm), settings come from
  config.json or GGUF metadata under the file's prefix, differences are stored in the
  `.nmz`, and whatever would not be computed faithfully is refused by name (unused tensors
  such as `q_norm` or rope tables, ONNX constants excepted; `sliding_window` below the
  context; `rope_scaling`; `mlp_bias`; unknown activations).
- **safetensors**: escapes and nested values handled; each tensor checked inside the file at
  its size; F16 (subnormals, inf, NaN) and BF16 widened exactly.
- **GGUF**: typed metadata, `general.alignment`; F32/F16/BF16/F64; quantised types become
  float32 on import as ggml's reference computes them: Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q8_1,
  Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K, IQ4_NL, IQ4_XS; refused by name: IQ1_S, IQ1_M, IQ2_XXS,
  IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S (lattice codebooks), TQ1_0, TQ2_0, MXFP4. Read little-endian.
- **PyTorch `.bin`/`.pt`**: stored zip entries (zip64); the pickle runs on an own stack
  machine that builds only plain values and accepts only `collections.OrderedDict`,
  `torch._utils._rebuild_tensor_v2`, `_rebuild_parameter` and storage classes without
  calling them (a tensor is a record whose values are read from `data/<key>`); any other global is refused first ("NeuroMZ runs no code from a model
  file"), as are non-contiguous tensors, compression, big-endian data and pre-1.6 files.
- **ONNX**: initializers only (raw_data, packed float_data, external files), structure from
  config.json beside or one folder up; a constant-folded transposed weight
  (`onnx::MatMul_…`) also answers to its module's weight name, as `[out, in]`.
- **Keras is refused** (HDF5 would be a new dependency; the message suggests safetensors or
  ONNX).
- **GPT-2**: embedding, learned positions, pre-LN blocks with fused qkv, final LayerNorm,
  tied head without bias, `gelu_tanh`, ε 1e-5; Conv1D weights are already `[in, out]`, so
  tensors copy as they are (`nmz_import_gpt2` remains). **Llama-style decoders**:
  `res(rmsnorm, rope_attention)` and `res(rmsnorm, glu_ffn)` per layer, final rmsnorm, tied
  output or `lm_head`; Linear weights transposed to `[in, out]`; llama.cpp's q/k row order
  undone; the tokenizer from vocab.json + merges.txt or GGUF's lists (byte-level BPE whenever
  they are, whatever `tokenizer.ggml.model` says).

## 13. Prediction and analysis

- **`nmz_net_predict_batch`**: 256 rows per pass with links, equal to row-by-row prediction.
- **`nmz_net_predict_dataset`**: a dataset's outputs in the same 256-row passes, so the same numbers.
  On a device the inputs stay there: a lazy dataset's windows are cut by `window_rows` from the
  resident series (the scales computed once, as training does), other inputs are uploaded once, and
  each pass's outputs are copied into a block of 16,384 rows on the device; the device is waited for
  once a block, when the block comes to the host for the links and the progress callback (`on_rows`,
  which may stop the run). Without room or `window_rows` it is the host's cut and
  `nmz_net_predict_batch`, block by block. 863,951 windows of 50 x 5 (a 897-parameter forecaster) on
  a GTX 1660 Ti: 0.92 s -> 0.52 s, 864 MB uploaded -> 52 MB, 3,375 waits -> 55. Every block after the
  first runs as one CUDA graph of its 64 passes (section 12), the same outputs: 0.48 -> 0.31 µs a
  window.
- **Permutation importance** (`nmz_net_importance`): a group's columns shuffled together
  (keeping their joint distribution) `repeats` times from an own generator; mean loss
  increase, a 95 % t interval, the first layer's weight RMS over the group and the inputs'
  scale spread (weights compare only on one scale). **Sets** (`nmz_importance_set`: CSR
  `start`/`members`; `nmz_importance_set_parse`, a group per line, blanks and `#` skipped)
  may overlap; an empty group is an error and `nmz_importance_groups` refuses overlaps.
  Repeat r draws one order from `seed + r` for every group (same draws for all; one repeat
  reproducible: `seeds`, `repeat_delta`). Per-target terms sum to the loss (`target_base`,
  `target_delta`, `target_ci`). `on_pass` may stop between passes, keeping whole repeats
  (`stopped`); `sample` draws N rows (partial Fisher–Yates, file order), `limit` takes N first.
- **`nmz_net_health`**: one forward over ≤ 256 rows (or the caller's batch) reports dead relu
  units, outputs constant over rows and the largest |z| into an activation; the program
  decides what to warn about; sequence models are skipped.

## 14. Trace and teaching tools

### 14.1 Mechanism

The callback and event struct are in [FORMATS.md, Trace events](FORMATS.md#trace-events).

- **Near-zero cost when off** (one pointer test per layer); when on, layers fill a stack
  event pointing at existing tensors and call back synchronously (pointers valid only then).
- **One number per pass**: forward events carry `step + 1`, backward increments it.
  `nmz_net_backward_view` is a backward for views that leaves the counter alone.
- **A recorded pass is checked first** (`nmz_net_trace_pass`, `nmz__trace_check`): the pass's
  memory and what the recorder will copy of it, as planned (the pass's tensors, and per
  weight its value, gradient and the update's terms: 7 copies with Adam, 4 with SGD, and the
  terms computed aside for the largest weight). SmolLM-135M's trace of a 9-token text: 5.7 GiB
  beyond its weights, refused with that number under a smaller limit.
- **A pass recorded for one view** (`nmz_net_trace_view`, `src/explain/keep.c`): the recorder
  takes a filter (`nmz__trace_recorder_filter`: a function and a copy of its state) that says,
  per event, which items are kept and, of a weight's update, which rows (`nmz__trace_rows`: the
  8 largest |Δ| of `nmz__update_rows_select`, with Σ|Δ| and the largest), gathered as the items
  are copied. The printers take an update's rows from the recorder (`nmz__trace_recorder_rows`)
  or choose them the same way; `nmz_explain_trace` reads the filter's state and refuses a view
  with other choices. The check counts 8 values per weight for such a trace: SmolLM-135M's
  view of 15 positions asks 2.2 GiB instead of 5.7, and peaks at 2,657 MiB instead of 6,953.
- **Output**: `nmz_trace_recorder` deep-copies events; `nmz_trace_event_write_json` writes
  one line per event with every field (`time_step: -1`, `detail: ""`; `layer_type` as
  `"type"`), the streaming form; `nmz_trace_event_write_json_obj` writes an object for a
  larger document (no phase or step, only applicable fields). Programs render formulas
  (`z_j = Σ_i x_i·W_ij + b_j`); a GUI can consume the same events.
- **Updates are traced before they apply** (computed into scratch, emitted, then applied),
  so `nmz_net_preview_update` / `nmz_net_optimizer_preview` show exactly what a step does;
  the value is the weight before.
- **Same events on any device**: items are brought to the host; recurrent kernels record
  per-step values in `[B, T, ·]` buffers (`nmz_seq_record`) emitted after the loop. Traced
  passes and gradient checks use the reference CPU kernels.

### 14.2 Event items

Every layer's forward and backward items, and the clip and update events, are listed in
[FORMATS.md, Trace events](FORMATS.md#trace-events). LSTM and GRU reuse the RNN's names so
one BPTT view serves all three.

### 14.3 Gradient check and views

- **`nmz_net_gradcheck[_mode]` is public**, because checking backprop numerically is itself
  a lesson.
- **Kinks are skipped**: when ±ε flips a relu sign or a max-pool winner (also inside ffn and
  `res`), the quotient is meaningless and counts as a `kink`, not a failure.
- **Rounding is told from a wrong derivative**: a float32 loss gives the quotient rounding
  of about |L|·2⁻²³/ε (amplified by LayerNorm), so a failure at ε is re-measured at 10ε and
  passes if it agrees there.
- **Read-only accessors** `nmz_net_activation` and `nmz_net_activation_grad` serve views.
- **Gradient survival** is measured by a backward pass with only the last step's loss,
  relative to the last step (so models compare directly): along h and c for an LSTM plus
  the cells' mean Π f (Π z for the GRU's direct path), |∂L/∂x_t| at the embedding for a
  Transformer; the per-step factor is given over all steps and from 16 back, since one
  average hides that trained LSTMs focus on the last characters.
- **Head patterns come from measured weights, not labels**: per head and query the weight
  on eight kinds of earlier position (itself, previous, two back, earlier copies, word
  start, last space or punctuation, first position, more than 16 back) is compared with
  uniform attention; the label is the largest excess (≥ 10 points, else "spread out"),
  with share, uniform share, runner-up, span e^entropy and mean top weight. The excess
  keeps short windows from flattering "the first position".
- **Gate summaries** carry state over a text in 256-character chunks through a summing
  callback (one forward pass, no copies).

## 15. Public API and errors

All names are `nmz_` / `NMZ_`; `include/neuromz.h` is the reference. Its groups: errors,
tensors, RNG, names (`nmz_act_name/parse`, `nmz_pool_name`, …), building (layer factories,
`nmz_net_add[_dense]`, losses, normalization, `nmz_net_build`, `nmz_net_create_quick`,
`nmz_net_reinit`, `nmz_net_grow`), inspection (`nmz_net_summary`, `nmz_layer_param_decays`,
`nmz_layer_batchnorm_stats`, `nmz_layer_residual_count/part`, …), compute, training
(`nmz_net_fit_normalization`, `nmz_schedule_lr[_step]`, `nmz_net_train_config`, …), text and
tokens (`nmz_utf8_*`, `nmz_vocab_*`, `nmz_text_normalize`, `nmz_net_set_vocab`,
`nmz_bpe_*` incl. `load_gpt2`/`save_gpt2`, `nmz_net_set_tokenizer`,
`nmz_net_set_data_source`), data and tables (`nmz_dataset_load_csv/_idx/_cifar10/_text`,
`nmz_dataset_truncate`, `nmz_table_*`), I/O and imports (`nmz_net_save[_ex]`, `nmz_net_load`,
`nmz_safetensors_*`), analysis, serving, trace, matmul (`nmz_matmul`, `_naive`, `_fast`;
TRANS_A, TRANS_B, ACCUMULATE), devices (`nmz_backend_*`, `nmz_gpu_driver_set`,
`nmz_cudnn_path_set`, `nmz_cuda_graphs_set`, `nmz_cuda_module_set`), CPU kernels
(`nmz_cpu_kernels_set`, `nmz_cpu_fast_isa`, `nmz_threads[_set]`), models in words,
gradcheck, `nmz_build_id`.

- **Models described in words belong to the library** (`nmz_model_new`: `new`'s arguments,
  an explanation-line callback, a data-path callback for servers, device-line hooks;
  `nmz_model_format`; `nmz_train_option` parses options as the program spells them;
  `nmz_train_describe` gives one line; `nmz_net_train_setting` and `nmz_net_set_train_setting`
  read and change the training settings by name, as a program's `show` and `set` write them), so
  program, server and web client build, explain and change the same models.
- **Errors**: `nmz_status` (`NMZ_OK` 0; `NMZ_ERR_NOMEM, ARG, SHAPE, STATE, IO, FORMAT,
  UNSUPPORTED, NUMERIC` < 0); constructors return objects through out-parameters so they can
  return a status; arguments are validated at the boundary. The message is **thread-local**
  (`nmz_last_error()`), keeping the API small and thread-safe.
- **Unopenable files are named by absolute path** (`nmz__open_fail`: "no file
  /home/me/data.csv", "cannot open /abs/path: why"): the current folder joined to the given
  path, links unresolved, so it is what was looked up.
- **`nmz_build_id()`** returns "SHA DATE" of the linked library (not the header;
  `NMZ_HAVE_BUILD_ID`), so a program names its build when version strings agree.
  `cmake/build_id.cmake` writes `nmz_build_id.h` each build (short SHA, `-dirty`; UTC date or
  `SOURCE_DATE_EPOCH`; rewritten only on change; `unknown` outside its own checkout). Only
  `build_id.c` includes it; nothing computed depends on it.

## 16. The `.nmz` model file

The byte layout, the section tags and the layer configs are in
[FORMATS.md, The .nmz model file](FORMATS.md#the-nmz-model-file). Nothing is dumped as a C
struct, so padding, `sizeof(long)` and endianness do not matter.

- **The magic follows PNG** (high byte: 7-bit transfers; CR-LF/LF: newline translation;
  `0x1A`: stops `type` on Windows). **Layer types are strings**, so new layers never collide.
- **New data goes in tagged sections older readers skip**; the version changes only with the
  fixed part, and a section or value is written only when used, so files not using a feature
  stay byte-identical.
- **Sizes past format 3 make format 4** (since 2.3.0): save measures the file first, and only
  a size that format 3's readers would not take (past an int, or a length past a u32) makes it
  write format 4, the same layout with 64-bit sizes; everything else is the same bytes as
  before. Older readers refuse format 4 by its version.
- **A feature an older reader cannot ignore makes it fail, never load wrongly**: new loss
  kinds are in the header ("corrupt loss id 2", not a gauss model loaded as MSE), structure
  files set a flag ("unsupported format flags 0x1"), new types or init values stop at
  "unknown layer type" / "corrupt … config", bpe version 2 is a corrupt section. This reader
  says "unknown loss id N (corrupt, or written by a newer NeuroMZ?)" and checks the `loss`
  section against the header and the net.
- **The loader checks** magic, version, every count against limits, every parameter shape
  against `setup`, every section length and the CRC (which catches the truncation v1
  accepted). A version-2 file loads with SGD, constant schedule, no normalization, no
  optimizer state.
- **No device is recorded**: saving brings tensors to the host, loading makes host tensors
  that move on first use.
- **Saving is atomic** (`FILE.tmp`, then rename), so a failed save never destroys the old file.
- **Read and copied without the values** (`nmz_net_load_structure`, `nmz_file_copy`): the
  structure read from a whole file (its values skipped, every length and the CRC checked), and
  a file copied without its optimizer state or values section by section, in memory
  independent of the model's size, giving the bytes saving the loaded model would. A server
  describes, checks and slims stored files this way (GPT-2: 1.9 GB loaded before, 5–8 MB now).
- **Structure only** (`NMZ_SAVE_STRUCTURE`): everything but parameter values and optimizer
  state (`opt_state` says what the full file keeps, `nmz_net_optimizer_state`), so a view of
  a large remote model needs no weights; loaded, the net (`nmz_net_is_structure_only`) has
  shapes but unset values and refuses forward and full saves (`NMZ_ERR_STATE`); saved again
  it is the same bytes.
- **Training settings and class names are saved**, so `train -m iris.nmz` reuses `new`'s
  choices and `predict` answers "setosa".
- **Fixtures** written by earlier builds (`tests/data/v2_xor.nmz`, `v3_iris.nmz`,
  `v3_names_ar.nmz`, `v3_names_en.nmz` — the last an embed → lstm → dropout →
  gru → dense model with Adam state) must load, keep optimizer state and generate the
  recorded text.

## 17. The `.nmzd` table file

Written by `nmz_table_save_nmzd[_f64]`, read by `nmz_table_load` (by magic, whatever the
name); the layout is in [FORMATS.md, The .nmzd table file](FORMATS.md#the-nmzd-table-file).

- The loader checks magic, version, flags, dtype, every count, that values fill the file
  exactly, that labels are class ids, and the CRC (the test flips every byte with the CRC
  fixed and truncates at every length).
- Without float64 columns a file stays version 1 for older readers, which refuse version 2
  by name (".nmzd version 2 (this library reads 1)"); version 3 (64-bit sizes, since 2.3.0)
  is written only when a size needs it, the same way. `nmz_table_save_nmzd_f64(t, header,
  spec, path)` picks float64 columns by a spec, `"auto"` (those held as double) or none.

## 18. Device backends

```
 layers ── ctx->backend->gemm(…), ->lstm_cell_forward(…) ─┐   engine (net->be): optimizer, clipping,
                                                          ▼   normalisation, loss, gathers
 nmz_backend ── memory: alloc release upload download sync
   ├─ "cpu"          reference loops + fused kernels, or the fast kernels (§19)
   ├─ "cpu-generic"  the same ops without fused kernels (what a GPU runs; testing)
   └─ "cuda"         cuBLAS, cuDNN, kernels (a run-time module, §20)
```

- **A backend is a table of ops** (`neuromz_backend.h`, exact contracts: row-major, strides,
  which outputs accumulate, which scalars are valid after `sync`): memory functions and about
  fifty required ops (GEMM with transpose flags and strides, element-wise, activations,
  softmax and fused CE, reductions, im2col/col2im, pooling, dropout masks, embeddings,
  positions, LayerNorm, the attention core, one recurrent cell step, optimizer updates, clip
  norm, normalisation, gathers). Ten fused kernels (dense, conv2d, rnn, lstm, gru, both
  directions) may be NULL; the layer then composes the same math, written once for all
  devices. They are fused because they keep double intermediate sums a split would round; a
  whole recurrent sequence is one kernel (as cuDNN), so each backend picks its schedule.
- **Optional ops by ABI**: `trim` (2); `pool2d_*`, `batchnorm_*`, `steps_*` (3); `graph_*`,
  `workspace`, `ce_ids_*` (4); `window_rows` + `nmz_window_src` (5); `rmsnorm_*`, `rope_rotate`,
  `glu_*` (6: the decoder layers on the device); `keep_*`, `step_*`,
  `sgd_update` (7: results kept on the device, a step's loss checked there); 8 changes no op's
  signature: the class-id cross-entropy ops skip a row without a class (a masked position) and
  average over the rows that have one; 9: the attention ops take `nmz_attn_dims` (query heads
  over shared key/value heads, the row strides of queries, keys | values and contexts), so a
  core reads keys and values wherever they are, and `kv_heads` (6) is gone; `scratch`,
  `scratch_kept` (10: the work space an op takes for itself, for the memory plan; 11: buffers
  by index, `NMZ_SCRATCH_HELD` for what the thread holds, -1 for an op the backend declines,
  the GRU's, RNN's and loss's);
  `conv_forward/backward` (cuDNN); 16 changes no op but every signature: each dimension,
  count, index and stride is an `int64_t` (the scratch arguments and step marks too); 17:
  the positions the ops store or read (the max-pool's winners, the rows `gather_rows` and
  `window_rows` read) are `int64_t`, not floats. An op that cannot serve returns `NMZ_ERR_UNSUPPORTED` before touching anything,
  and the layer falls back.
- **"cpu" is the reference arithmetic**; `cpu-generic` agrees with it to 2.4·10⁻⁷.
- **Tensors keep host data plus a device copy and a note of which is newer** (Caffe's synced
  memory): `nmz__r/w/u(be, t)` (public `nmz_tensor_ptr`) return data to read, overwrite or
  update, copying only stale data; device-only tensors would break the API, which reads
  `data`. **What the API returns is current on the host** (outputs, activations and their
  gradients, `nmz_net_input_grad`, trace items, `nmz_layer_param_value/_grad`, which mark the
  host newer because callers may write); held pointers can go stale. The engine uses
  unsynchronised `nmz__param`; caller inputs are copied in.
- **Device kernels where moving data costs** (the host path moves activations twice per pass,
  up to 35× slower): pool2d, last and mean repeat the host loops in order (bit for bit;
  pooling backward gathers in host order, no atomics); batchnorm sums each feature in one
  block in fixed order (within 5e-7); `res` adds with the backend's `add`, so its parts run
  where it runs. **Layers without `NMZ_LAYER_BACKEND`** get their data brought to the host
  and the CPU backend (bit-equal).
- **Selection is process-wide, default the CPU** (a device is a process property, chosen once):
  `nmz_backend_select("auto"|"cpu"|"cpu-generic"|"cuda")`, `_info`, `_query`, `_count/name`;
  `nmz_backend_select_thread` (NULL = back). A net uses the selection when it runs; moving to
  the CPU frees its device memory. "auto" takes usable CUDA, else the CPU, with a note why.
  `init` runs once, at first select or query, and is remembered.
- **Training data stays on the device**: copied once (validation too), the shuffled order once
  per epoch, batches gathered (`gather_rows`, `onehot`) and correct predictions counted
  (`count_correct`) there; only batch loss, clip norm and epoch metrics come back. Sets too
  large, masked text with one-hot targets and lazy windows without `window_rows` are gathered
  on the host.
- **Out of device memory is a clean error** (`NMZ_ERR_NOMEM`: needed, in use, what to try);
  failed training frees activations and caches (`buffers`), so a retry starts empty.
- **Adding a backend**: `src/backends/<name>/backend_<name>.<ext>` exporting
  `const nmz_backend *nmz__<name>_backend(void)` with a lazy `init` (no device:
  `NMZ_ERR_UNSUPPORTED` and a reason, never a crash), `info`, memory functions (`alloc`
  failures via `nmz_backend_error(NMZ_ERR_NOMEM, …)`), `sync`, every required op, fused kernels
  NULL; one `add_slot()` line in `builtins()` (`backend.c`) under a compile-time switch, and
  CMake sources; tests of every op against the CPU, every layer's gradient check, training
  parity. `nmz_backend_register` adds one from outside.
- **Tested without a GPU** on every CI runner by `cpu-generic` and a fake device registered by
  the test (own NaN-poisoned memory, explicit copies, optional limit) that must match
  cpu-generic's bits through passes, gradient checks, resident training, moving nets,
  generation, traces and a host-only layer.

## 19. Fast CPU kernels

- **A second table** (`nmz__cpu_fast_backend`) that "the CPU" uses when
  `nmz_cpu_kernels_set(NMZ_CPU_FAST)` or `_set_thread` asks; the reference stays the
  default (programs and the server choose fast), and traces and gradient checks always use
  it (`nmz__reference_begin`). It brings training to about PyTorch's speed.
- **GEMM** (Goto & van de Geijn): packed panels, KC 256, MC 72, NC 1024, a 6 × 16 FMA tile in
  an AVX2 micro-kernel (`cpu_fast_avx2.c`, the only `-mavx2 -mfma` file, after a run-time
  check; portable otherwise); products ≤ 2²¹ multiply-adds with untransposed B skip packing;
  one OpenMP region per product, a thread per 2²² multiply-adds; pooled packing buffers sized
  to the product (`mpad·kc + kc·npad`, not a fixed 1 MiB). **An op takes all its work space at
  once** (a convolution its threads' columns and their products' packing, `nmz__fast_gemm_in`):
  the pool, best fit, then settles at the largest op's block per thread, which a memory plan
  can count whatever the order of the ops; a training run gives it back at its end.
- **Under 6 rows** (`gemm_skinny`): each row of C from B in place (transposed B: dot products,
  4 rows per load of A; else 64 values of C in 8 registers while K streams), columns to
  threads in fixed chunks of 64, threads from 2¹⁸ multiply-adds; these products are
  memory-bound, and packing per token gathered GPT-2's whole embedding.
- **Fusion**: bias and a following activation applied to each C tile in L1, the activation
  layer's forward then skipped.
- **Element-wise kernels on eight-float vectors** (`cpu_fast_ops.h` on `v8`: `__m256` in
  `cpu_fast_ops_avx2.c`, a struct in `cpu_fast_ops_c.c`), because MSVC left clamps and
  selects scalar. `fexp8` (Cody–Waite, Cephes, ~1 ulp), `ftanh8`, `fsigm8`, `ferf8` (A&S
  7.1.26, 1.5e-7) match the scalar functions op for op; both builds do the same float
  operations (no FMA outside the GEMM; MSVC does not contract intrinsics), hence the same
  bits; `-fno-trapping-math` lets selects become blends. Covered: activations, LSTM and GRU
  gates, LayerNorm, softmax, attention, Adam, SGD, input normalisation, MSE, CE.
- **Memory**: attention reads k and v in place (stride 3E); evaluation uses training-batch
  chunks.
- **Attention by key/value head** (`nmz__fast_attend`, the decoder's too): a task is a row
  and a key/value head, its query heads scoring a key and weighing a value in one read; a
  thread per 2¹⁵ multiply-adds and at most one per task, since a larger team woke sleeping
  threads in every layer of every generated token.
- **The batch on the threads, partitioned by the batch alone**: convolution samples on
  threads with pooled columns, weight gradients summed per 4 samples in order; LSTM parts of
  8 rows (a remainder under 6 joins the last, staying above the 6-row tile) through all
  steps, weight gradients in one GEMM, W_hᵀ transposed once per call.
- **Agreement**: within 1e-5 for any GEMM (K ≤ 1030, all transposes, accumulate, strides,
  edges, 1–5 rows), a whole-net forward and a training step; 1 thread = many and AVX2 =
  portable, bit for bit. Longer training drifts at float-rounding level.
- **Not done**: batched convolution and recurrence products, weights kept packed, AVX-512,
  fused GRU and RNN cells.

## 20. The CUDA backend

```
 nmz__cuda_backend()   backend_cuda.cu behind extern "C", in the module neuromz_cuda
   init     driver → device → compute capability → probe kernel → cuBLAS → stream, handle, pinned slots
   memory   cudaMalloc under a cap, every block in a hash table (used, peak)
   GEMM     cuBLAS SGEMM in FP32 (Cᵀ = Bᵀ·Aᵀ); attention: strided batched SGEMM
   other    grid-stride element-wise kernels; a warp per row (softmax, LayerNorm, losses, short
            attention); two-pass double reductions; a block per row for whole sequences; blocks
            of keys per position and key/value head for generation's attention
   scalars  queued into pinned memory, valid after sync
```

**Packaging and start-up**
- **A run-time module**: `-DNMZ_CUDA=ON` (off by default) builds `neuromz_cuda.dll` /
  `libneuromz_cuda.so` (a CMake `MODULE` next to the programs, which depend on it) from
  `backend_cuda.cu` with the CUDA runtime static, plus `module.c`; the library links nothing
  of CUDA and `cuda_loader.c` loads the module on first use of "cuda", so one program file
  uses a GPU wherever the module is. No public header mentions CUDA; the `.cu` uses C++ only
  where nvcc must. Rejected: hand-loaded PTX (much loading code), NVRTC (a JIT dependency).
- **Search order**: beside the program (`/proc/self/exe`, `_NSGetExecutablePath`), then
  `nmz_cuda_module_set` (`cuda_module`), then `NMZ_CUDA_MODULE`. Linux: `dlopen(RTLD_NOW |
  RTLD_LOCAL)` (missing dependencies fail at load, with `dlerror`), `dlsym` results copied by
  `memcpy` (a cast is undefined in ISO C), linked `--no-undefined --exclude-libs,ALL` to
  export only `nmz_cuda_module_abi` and `nmz_cuda_module_backend`. Windows loads set
  `SEM_FAILCRITICALERRORS`, so no dialog can block a server.
- **ABI** `NMZ_CUDA_MODULE_ABI` = table ABI × 100 + host-table version, checked first (a
  mismatch names both). A Windows DLL cannot call its program by name, so the loader passes
  a table of the library functions it uses. Until loaded, "cuda" is a name-only slot.
- **Architectures**: `NMZ_CUDA_ARCHITECTURES` defaults to `nvidia-smi`'s compute capability,
  else 75 (the oldest CUDA 13 builds); each gets SASS + PTX (newer GPUs JIT); e.g.
  `"75;86;89;120"`, + 80 and 90 for data-centre parts. The lowest is `NMZ_CUDA_MIN_CC`;
  `init` refuses older GPUs and runs a probe kernel, so a GPU without code fails at
  selection.
- **Start-up never crashes**: the runtime finds the driver at run time; cuBLAS
  (`cublas64_13.dll` / `libcublas.so.13`) and cuDNN load from the module's folder, the system
  search and `CUDA_PATH` (`\bin\x64`, `\bin`), declared by hand so building needs only nvcc
  and the runtime. Each failure is a remembered reason, its text in `reasons.c` (also in the
  library, so tests check it without a GPU): no driver "no NVIDIA driver is installed:
  install NVIDIA's driver for CUDA 13 or later"; old driver "… needs a driver for CUDA 13 or
  later: update the driver" (the major is what matters; the version falls back to
  `CUDART_VERSION` when the runtime reports 0); a GPU below 7.5 "… so it computes on the
  CPU"; bad PTX asks for a driver update; missing code names the architecture; missing
  cuBLAS or module says where to put it ("unpack"/"unzip"; "from source: configure with
  -DNMZ_CUDA=ON, or set cuda_module"). "auto" notes `auto: no usable GPU, using the CPU`
  for no module, driver or device (the same to a user, printed every training); a present
  but unusable GPU keeps its full reason.

**Memory and streams**
- **A cap at the memory free at init** (`nmz_backend_memory_limit`, `NMZ_CUDA_MEMORY` MiB),
  since WDDM lets allocations succeed far beyond the card by paging, and training crawls
  instead of failing; allocations also fail below 64 MiB free (the card is shared;
  `nmz_backend_memory_reserve`, `NMZ_CUDA_RESERVE_MB`). A hash
  table gives `mem_used` and `mem_peak`; cuBLAS's 4 MiB workspace is the library's
  (`cublasSetWorkspace_v2`), so counted.
- **What the device loses beyond the count** (2.3.0): at init the driver's free memory and the
  count are noted; at each allocation (which asks the driver's free memory anyway) and each
  `info`, the free memory lost beyond what the count grew is `mem_uncounted`, its most
  `mem_uncounted_peak`: the context's code loading lazily, cuBLAS's and cuDNN's handles and
  their internal memory, graph instantiations, the driver's rounding past the 2 MiB pages
  counted. Another process's memory counts there too, so it errs on the safe side.
- **The check before training** (`nmz__train_parts`, `nmz_net_train_check`, 2.3.0): the
  parts — the weights still to copy, gradients, optimizer state (from what each would add
  on the device), the memory plan's tensors and the backend's work space (scratch,
  including cuDNN's for unseen shapes up to `DNN_WS_MAX`), the best epoch's copy (counted
  as the allocator rounds it), the kept results (keep lists: the largest of an epoch's
  counts, the evaluating and validating passes' chunks, plus the count) and the graphs'
  index tensors, and the uncounted memory (the most seen, or `nmz_backend_memory_uncounted`
  when larger, less what is lost now) — against the free memory less the reserve, capped
  by the limit less the count. The run makes the same check first; resident data is not a
  part: it goes only where it leaves the need free.
- **One stream per thread**: host scalars (loss, norm, count) queue into pinned memory, valid
  after `sync` (≤ 64 pending, the 65th syncs); a step waits for its loss and clip norm only.
- **Per-thread state comes from a pool; a thread's end makes no CUDA call**, because state
  freed by a `thread_local` destructor under Windows' loader lock leaked 8.5 MiB per thread.
  A thread takes an idle or new state on its first op and returns it at its end (a mutex, two
  flags); the next holder queues after the old work, whose pending scalars are dropped; over
  4 idle states are torn down by the next taker, and every idle one by a check short of device
  memory (`trim_unheld`); `trim` (via `nmz_backend_release_idle`)
  tears all down without holding the pool lock and resets the device when no tensor holds
  memory — only the caller knows nothing computes. `nmz_device_info`: `thread_states`,
  `thread_states_busy`, `mem_thread_states`.

**Arithmetic**
- **Deterministic**: fixed-order two-pass double reductions, FP32 GEMMs; atomics only in the
  embedding gradient beyond 2²⁴ vocabulary × tokens and the position gradient for rows at
  different positions (generation). Dropout masks hash key + index (SplitMix64's finaliser,
  key = two PCG32 numbers): reproducible, advancing the net's stream as the CPU does, but
  other masks than the CPU's, so dropout parity compares quality.
- **Float element math with double row sums, and float Adam** (coefficients rounded once on
  the host, order kept), since float64 runs at 1/32 speed on consumer GPUs; the CPU stays
  double. Convolution helpers use 32-bit indices when they fit (64-bit division is emulated).
- **A recurrent sequence is one launch** (one GEMM for all inputs, then a block per row walks
  all steps with state in shared memory; backward mirrored), since per-step launches cost
  10–15 µs under WDDM for little work. One thread per gate unit caps it at RNN H ≤ 1024, GRU
  ≤ 512, LSTM ≤ 256; larger layers compose step by step.
- **Attention**: query blocks of ≥ 16 positions use batched cuBLAS (Q·Kᵀ/√d, a masked
  softmax kernel, P·V; backward four batched GEMMs), one call per head for all rows (or per
  row and place in a group when heads outnumber rows), computing and discarding the masked
  half; shorter blocks use a warp per query row. Fewer than 512 query rows (generation: one
  new position per head against the cache) take a block per 256 keys of a position and up to
  8 query heads of one key/value head, which reads each key and value once for its heads:
  scores, each head's chunk maximum and sum of exponentials, the chunk's weighed values; the
  last of a position's blocks to finish (an atomic counter) combines the chunks in their
  order and turns the scores into weights, in the one launch. Shared key/value heads are
  read where they are (`nmz_attn_dims`): k and v in place in qkv or in the cache, gradients
  into dqkv or dkv, a key/value head's summing its query heads' in head order (no atomics,
  the same bits every run); dP `[B, H, T, Tk]` is one shared buffer.
- **The KV cache grows with room**: generating, the cache and the tensors sized by it gain a
  position a step; when outgrown they get half as much again, on the host and the device
  (`nmz__tensor_reshape_growing`), so n steps allocate O(log n) times (a `cudaFree` waits for
  the GPU); the cache itself is extended in place (§11.4), its earlier positions not copied.
- **Backward-only buffers** (a block's d_a, d_h, d_x, d_o; ffn dz; attention dcv, dqkv, dkv)
  are per-thread `workspace` slots shared by all layers of a kind (`borrowed`); off while
  tracing.
- **Class ids as targets** (resident data, softmax + CE, `ce_ids_*`) replace one-hot rows
  `[B·T, V]` with the same bits (`NMZ_CE_IDS=0` keeps one-hot). An id outside `[0, V)` is a
  masked position: the ops average over the rows that have a class, counted on the device
  (graph-friendly), so masked text stays resident.
- **Lazy windows cut on the device** (`window_rows`): resident series columns (float or
  double), each window's scale (computed once by `nmz__wsrc_scale` on the host threads, or
  ahead by `nmz_dataset_window_scales`, e.g. in another thread while a stage trains),
  modes and starts (16 bytes a window); one thread per value in double, each step rounded
  alone (`__dsub_rn`, `__dmul_rn`, `__dadd_rn`), then float: the floats `nmz__wsrc_fill`
  gives. Host cutting instead without the op, with `NMZ_LAZY_DEVICE=0`, for importance, id
  inputs, or a series that does not fit.
- **CUDA graphs** for launch-bound small steps (default on; `nmz_cuda_graphs_set`,
  `NMZ_CUDA_GRAPHS=0`; `graph_runs`): per epoch and part the first full batch runs op by op,
  the second records two graphs (forward + backward; update), the loss checked between so a
  non-finite step is never applied; the rest replay (indices copied to the recorded gather,
  lr and bias corrections from a ring of device blocks, `k_adam_dev`/`k_sgd_update_dev`),
  bit-identical. Not used with non-resident data, dropout, carried state, clipping, host
  losses or traces; a recording that touched the host is discarded; the last partial batch
  runs op by op.
- **Queued steps** (ABI 7, `NMZ_STEP_QUEUE=0` turns them off): the recorded pass ends with
  `k_step_check`, which writes the loss to a mapped host ring (64 slots, an event each) and,
  when it is not finite, sets a stop flag that the recorded updates (`k_adam_dev`,
  `k_sgd_update_dev`) and running statistics (`k_bn_stats`, while recording) honour. The
  host queues every full batch and reads loss k after queueing step k + 1: on a non-finite
  loss nothing after that step's pass has changed the net, the host puts back its step and
  the optimizer's t, and the run fails with the usual message. 196.9 -> 173.7 µs a step for
  an 897-parameter forecaster (GTX 1660 Ti); the waiting version is 202 µs.
- **Pass graphs**: an evaluation (the per-epoch re-evaluation, `nmz_net_evaluate`) records
  eight full chunks as one graph whose gathers read rows from a block of indices (the
  identity order), and replays it for every later group of eight; each chunk's count and loss
  are appended to a device list (`keep`) and read once at the end (`keep_end`), then summed on
  the host in the same order, so the numbers are the same bit for bit. A prediction records a
  block of 64 passes the same way. 1.314 -> 0.615 s a re-evaluation of 2.6 M windows;
  0.48 -> 0.31 µs a predicted window.
- **cuDNN, an optional per-thread driver for convolutions** (`nmz_gpu_driver_set[_thread]`:
  `native` im2col + cuBLAS by default, or `cudnn`): loaded at run time (`cudnn64_9.dll` /
  `libcudnn.so.9` from `nmz_cudnn_path_set`, `NMZ_CUDNN_PATH` or the system; first in PATH
  on Windows); missing means native, reported in `gpu_driver`, `cudnn`, `cudnn_reason`,
  `cudnn_convs`. Per thread a handle, a counted workspace (≤ `NMZ_CUDNN_WORKSPACE_MB`, 256 MiB by default, and a
  quarter of free memory), up to 24 shapes (LRU); the heuristic's first deterministic algorithm that fits,
  with `CUDNN_FMA_MATH` (none: native); dW, db accumulate (β = 1). Native stays default: it
  wins below ~5 M multiply-adds per step, most jobs have no convolution, cuDNN weighs 1 GB.
  Pooling stays native (a few % of time; cuDNN's backward needs input and output).

**Tests and limits**
- **Tolerances against the CPU** (largest |gpu − cpu| / largest |cpu|; ctest `gpu`,
  `gpu_parity`, exit 77 without a GPU): 0 data movement, +/×, gathers, one-hot, im2col,
  pooling, normalisation, counts; 1e-6 reductions, optimizers; 2e-6 transcendentals,
  softmax, losses, LayerNorm, cells (CUDA float functions within 2 ulp), col2im; 1e-5
  products and attention; 1e-4 layers and models. cuDNN within 3.3e-7. Tests cover every op
  on awkward sizes, every layer and gradient check, traces, the cache, moving nets, repeat
  runs, out of memory, parity training, thread states, graphs and cuDNN call counts.
- **Not done**: half precision and tensor cores, several GPUs, persistent recurrent kernels,
  attention that recomputes P.

## 21. Threads and serving

- **Nets run on many threads at once**: state is per net; shared are the registry and the
  process-wide selection (one SRW lock / pthread mutex; Threads linked on POSIX) and the CUDA
  context, cuBLAS and allocation table (a mutex). A thread's selection, kernels and driver
  apply to it only. A net, dataset, vocabulary or recorder belongs to one thread at a time,
  moving between calls (after `nmz_backend_sync` if work was only queued). Parallel runs
  give the files of sequential runs.
- **Device memory per thread** is counted through `nmz__dev_alloc` / `nmz__dev_release`
  (`_Thread_local` / `__declspec(thread)`): `nmz_backend_thread_used()`, `_thread_peak()` since
  `_thread_peak_reset()`, so a job gets its own peak (`mem_peak` is the process's); frees by
  another thread do not go below zero; backend workspaces are not counted.
- **A net kept between uses**: `nmz_net_release_device` drops activations and caches and
  copies newer device state home (re-uploaded on next use; call it before
  `nmz_backend_release_idle`, which keeps the context while any tensor holds device memory).
  `nmz_net_drop_training_state` frees gradients, moments and activation gradients (a loaded
  model holds four copies of its parameters; inference needs one): inference is unchanged,
  while training, backward, updates, previews, clipping and saving optimizer state fail with
  `NMZ_ERR_STATE` naming the call, with no way back but reloading. `nmz_net_host_bytes`
  counts allocated tensor capacity (not vocabulary, tokenizer or bookkeeping) so a cache can
  bound memory.

## 22. The program's rules

The `neuromz` program's behaviour (shell and one-shot use, views, training output, devices,
remote mode) is specified in the program's docs/DESIGN.md. The library enforces only what
the program builds on: the grammars of `nmz_model_new` (§11.3), the explanation lines and
defaults (§9), the device notes (§18, §20), the trace events (§14), and the rule that
`auto` is the library's choice only when a program asks for it (the library's default
backend is the CPU; the program's default is `--device auto`).

## 23. Build, platforms, versions, tests

- **CMake ≥ 3.21** (the first to pass `/std:c11` to MSVC): targets `test` (a `build` fixture
  updates the tree first), `sanitize` (`build-san/`, ASan + UBSan), `bench`, `data`,
  `data-text`, `data-cifar10`; options `NMZ_OPENMP`, `NMZ_SANITIZE`, `NMZ_CUDA`;
  `find_package(neuromz)` after install (OpenMP as a dependency when used; `tests/package`).
  As a subproject, tests and examples are off and warnings are not errors, so a newer
  compiler cannot break a user's build.
- **Warnings are errors**: GCC/Clang strict with `-Wvla`, `-pedantic`; MSVC `/W4 /WX /utf-8`
  (Greek and Arabic in sources) minus C4244/C4267/C4305 (narrowing GCC reports only with
  `-Wconversion`), `_CRT_SECURE_NO_WARNINGS` (`fopen_s` is not portable); CUDA code too.
- **UTF-8 file names**: on Windows `nmz__fopen`, `nmz__rename`, `nmz__remove` convert to
  UTF-16 with the library's decoder for the `_w` calls (plain `fopen` uses the ANSI code
  page); no `<windows.h>` outside the platform file.
- **Versions**: nothing is released; CHANGELOG versions are development snapshots, and no
  tag or release is made until the project is declared ready (v1's `v1-legacy`, `v1.0` stay).
  neuromz, neuromz-cli, neuromz-server share MAJOR (first releases 2.0.0); MINOR and PATCH
  are per repository. Any 2.x works with any 2.x (features negotiated by handshake
  capabilities; a missing one is a clear error); a breaking change, a new protocol included,
  is 3.0.0 for all. neuromz-protocol versions the protocol (first 1.0.0; MAJOR = the
  handshake's protocol number, minor 0; the early HTTP stage counts as none). Until release
  the strings are `2.0.0-dev` (`1.0.0-dev`), beside CMake's numeric `project(VERSION)` and as
  a macro.
- **Branches and pins**: work happens on the `-dev` branch named after the next release (the
  default branch); `master` moves at release. Repositories pin each other by full 40-digit
  SHA on the dev branch, never a tag or branch, for reproducible builds; `-DNMZ_LOCAL_PATH`,
  `-DNMZP_LOCAL_PATH`, `-DNMZ_USE_INSTALLED=ON` and manual CI refs serve cross-repository
  work, and one program CI job builds the library's dev branch. A dependency change moves
  the dependents' pins in the same work, after testing them; CI- or docs-only commits need
  none.
- **Testing is local; CI stays for the badge**: Windows MSVC (plain, OpenMP, CUDA) and
  `scripts/linux-check.sh` (the four repositories side by side; GCC and Clang, Release and
  ASan + UBSan at `-O1`, warnings as errors; every suite, the program's smoke test against the fresh
  server included) must pass before anything is pushed; a skipped GPU test is no failure;
  the script never reads the user's `client.conf`. CI builds the CUDA backend on Linux and
  Windows (Ninja) from CUDA 13.5 redistributable archives and runs everything without a GPU
  (`unit_no_gpu`: `CUDA_VISIBLE_DEVICES=-1`); PowerShell scripts are checked for ASCII.
- **Regressions need no program**: unit tests; `examples/api_xor.c` (quick and hand-built XOR
  converge); `examples/api_mnist.c` (mnist-cnn, one epoch on 20 000 images, ≥ 95 %; exit 77
  without data); the package test; fake CUDA modules (`tests/fake_cuda_module.c` of another
  ABI, `tests/fake_cuda_noinit.c` failing as no driver, old driver, old GPU, old PTX), after
  which a net trains on the CPU to the same loss. Older recurrent tests pin `xavier` so their
  strings still test their model. A refactor proves itself by function-by-function machine
  code, the golden probe at 1 and 4 threads, and GPT-2's greedy checks.
- **Unconfirmed on hardware**: pre-Turing GPUs under R580 drivers (last for Maxwell, Pascal,
  Volta), a CUDA 12 driver's error for a 13.5 runtime, PTX beyond compute 12.0, and hangs of
  `cudaGetDeviceCount` or the probe on a bad GPU (driver timeouts govern).
- **Licence** MIT; a Keep a Changelog CHANGELOG; third-party notices (Unicode data) in the
  packages; lower-case repository names (`mzprog/neuromz`, …).
