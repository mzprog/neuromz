# NeuroMZ: a neural network manager system in C

[![CI](https://github.com/mzprog/neuromz/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/mzprog/neuromz/actions/workflows/ci.yml?query=branch%3Amaster)

This repository is its library: a small, dependency-free C11
library (libc + libm, and the system's threads outside Windows; a handle
per net, no global model state) whose every forward and backward pass can
be *watched*: each layer reports the numbers it computes — `z`, `a`, the
loss, every `δ`, every gradient and every weight update — as trace events,
and every derivative is checked against numerical gradients.

This is NeuroMZ 2.2.0, released on 2026-12-21 (2.1.0 was released on
2026-12-13, 2.0.0 on 2026-12-02; development continues on the `2.2.0-dev` branch). The `v1.0`
release of 2017 is the old NeuroMZ 1
([`legacy/`](legacy/)).

* Dense, Conv2D (naive and im2col), MaxPool2D, Flatten, Dropout; SGD with
  momentum, Adam, AdamW; step, cosine and warm-up + cosine schedules; input
  normalisation stored with the model
* Embedding, RNN, **LSTM** and **GRU** (backpropagation through time inside
  the layer, truncated BPTT with a carried state, stacking, clipping,
  orthogonal initialisation); UTF-8 text with code-point vocabularies,
  Arabic included
* A decoder-only **Transformer** (position encodings, LayerNorm, causal
  multi-head attention, GELU feed-forward, pre-LN blocks, weight tying), a
  cache-blocked matrix product bit-identical to the naive loops, and a KV
  cache for generation that is bit-identical to recomputation
* Portable model files (little-endian, versioned, CRC-32): files from every
  earlier phase still load
* **Fast CPU kernels** beside the reference loops (`nmz_cpu_kernels_set`):
  a packed GEMM with an AVX2 + FMA micro-kernel, fused bias and activation,
  vectorised element-wise kernels, a convolution's or an LSTM's batch shared
  among threads; within 1e-5 of the reference, the same result at any
  thread count. The reference stays the default and is what traces and
  gradient checks use
* **Device backends**: the CPU by default (bit-identical to the code before them)
  and, built with `-DNMZ_CUDA=ON`, NVIDIA GPUs — every layer type trains
  there (cuBLAS + the library's own kernels; cuDNN for the convolutions if
  chosen and installed), 2.4–12× faster than six CPU threads on the models
  below; the public API stays C, traces still work, model files are the
  same on every device, and a CUDA build still runs without a GPU
* **Threads**: several nets train at once in several threads, each
  on its own device (`nmz_backend_select_thread`), with the results of
  sequential runs — on the CPU and on the GPU; and models **described in
  words** (`nmz_model_new`: the layer grammar of the program's `new`, with
  the explanation of every default)
* **Byte-level BPE** (GPT-2's scheme: its pre-tokenizer pattern, merges by
  rank, special tokens): trained on any UTF-8 text, Arabic included, saved in
  the model, and compatible with GPT-2's `vocab.json` + `merges.txt` both ways;
  text models then train and generate in tokens instead of characters
* **GPT-2 imported**: a Hugging Face checkpoint (`model.safetensors`, read in
  pure C with F16/BF16 widened to float32) becomes a NeuroMZ model with the
  same arithmetic — `gelu_tanh`, the fused QKV, learned positions, pre-LN, the
  tied head without bias, GPT-2's tokenizer; its logits match PyTorch +
  transformers to ~1e-4 and its greedy text is the same
* **More imports**: decoders with RMSNorm, rotary attention with shared
  key/value heads and a gated feed-forward (SmolLM-135M: transformers'
  greedy text), from safetensors, a GGUF file (F32/F16/BF16, or quantised:
  dequantised on import), PyTorch's `.bin` (read without running its
  pickle) or an ONNX model's initializers; the structure is recognised from
  the tensors, never from a model's name
* **CIFAR-10** (`nmz_dataset_load_cifar10`, `--target data-cifar10`)
* Builds with GCC, Clang and MSVC (Windows natively), optional OpenMP;
  tested on Linux, Windows and macOS, under ASan + UBSan

**See it work:** the command-line program [`neuromz`](https://github.com/mzprog/neuromz-cli) is built on
this library — quick start, walkthroughs (MNIST, names, Alice, Arabic prose,
RNN vs LSTM vs GRU, *how attention works, step by step*) and the benchmark
results are in [its README](https://github.com/mzprog/neuromz-cli#readme).
**Over the network:** [`neuromz-server`](https://github.com/mzprog/neuromz-server)
hosts models and runs training and inference jobs on the CPU or a GPU, and
[`neuromz-protocol`](https://github.com/mzprog/neuromz-protocol) is its
protocol — protocol 1, a binary protocol of its own over TCP (frames, a
MessagePack subset, an HMAC challenge, pushed progress; its C library
`nmzp`, shared test vectors and a conformance suite). The program's remote
mode speaks it; a pure-PHP client library (`neuromz-php`, planned) will
let web applications use a server.

NeuroMZ started in 2017 as a beginner's project. That code is preserved in
[`legacy/`](legacy/) (git tag `v1-legacy`); v2 is a rewrite. The design and
every decision behind it are in [`docs/DESIGN.md`](docs/DESIGN.md); changes
in [`CHANGELOG.md`](CHANGELOG.md). The comparison with PyTorch (CPU and GPU,
time, memory, agreement) is [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md). For the
program: a [quick start](https://github.com/mzprog/neuromz-cli/blob/v2.2.0/docs/QUICKSTART.md), a
[tutorial on the trace](https://github.com/mzprog/neuromz-cli/blob/v2.2.0/docs/TRACE.md) and
[running the server](https://github.com/mzprog/neuromz-cli/blob/v2.2.0/docs/SERVER.md).

---

## Build and install

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build                       # libneuromz, the tests, the C examples and benchmarks
cmake --build build --target test         # build, then run the tests (= ctest --test-dir build)
cmake --build build --target sanitize     # GCC/Clang: the same under ASan + UBSan (in build-san/)
cmake --build build --target data         # MNIST (~11 MB) into data/, checksums verified
cmake --build build --target data-text    # Alice in Wonderland and Kalila wa-Dimna into data/
cmake --build build --target data-cifar10 # CIFAR-10 (~163 MB, binary version) into data/, checksums verified
cmake --build build --target bench        # slow: matrix-product and convolution benchmarks
cmake --install build --prefix /usr/local # headers, libneuromz, a CMake package
```

Options: `-DNMZ_CUDA=ON` (the GPU backend, [below](#on-an-nvidia-gpu-cuda)),
`-DNMZ_OPENMP=ON` (multi-threaded matrix products, attention heads and
convolutions; same results), `-DNMZ_SANITIZE=ON`, `-DNMZ_WERROR=OFF`,
`-DNMZ_BUILD_TESTS=OFF` / `-DNMZ_BUILD_EXAMPLES=OFF` (both on when NeuroMZ is
the top-level project). With MSVC,
use `--config Release` for the build and `ctest -C Release`. Requirements:
CMake ≥ 3.21 and a C11 compiler (GCC, Clang, or MSVC from Visual Studio
2019 16.8 on); the data targets use `sh` with `curl`/`wget` on Unix-like
systems and PowerShell on Windows — both scripts check the same SHA-256
sums, including those of the files they produce. The MNIST regression test
runs only when the data has been downloaded.

Using it from another CMake project:

```cmake
find_package(neuromz 2.0 REQUIRED)          # after cmake --install
target_link_libraries(app PRIVATE neuromz::neuromz)

# or without installing (pin a release tag, or a full commit SHA of the
# 2.2.0-dev branch as neuromz-cli and neuromz-server do):
include(FetchContent)
FetchContent_Declare(neuromz GIT_REPOSITORY https://github.com/mzprog/neuromz.git GIT_TAG <commit SHA>)
FetchContent_MakeAvailable(neuromz)
target_link_libraries(app PRIVATE neuromz::neuromz)
```

### On an NVIDIA GPU (CUDA)

```bash
cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release -DNMZ_CUDA=ON
cmake --build build-cuda
ctest --test-dir build-cuda -L gpu        # every op against the CPU, gradient checks, training parity
```

The CUDA backend is a module of its own:
`-DNMZ_CUDA=ON` builds `neuromz_cuda.dll` (Windows) or
`libneuromz_cuda.so` (Linux) next to the build's programs, with the CUDA
runtime linked statically into it; building it needs the CUDA Toolkit
(tested with 13.5). The library and the programs built on it link nothing
of CUDA, with or without `NMZ_CUDA`: a program loads the module the first
time it uses `"cuda"`, from next to itself, else from `nmz_cuda_module_set`'s
path (`NMZ_CUDA_MODULE`), and checks its ABI. Without the module, an NVIDIA
GPU or the driver, `"cuda"` fails with the reason (what is missing and how
to add it) and `"auto"` uses the CPU. To compute on a GPU, a machine needs
the module, the NVIDIA driver and cuBLAS (`cublas64_13.dll` and
`cublasLt64_13.dll` on Windows, `libcublas.so.13` and `libcublasLt.so.13`
on Linux: next to the module, installed with the CUDA Toolkit, or on the
system's search path). cuDNN 9 is optional, at build and at run
time: `nmz_gpu_driver_set(NMZ_GPU_CUDNN)` (or per thread) has it compute
the convolutions, loaded on first use (`cudnn64_9.dll` / `libcudnn.so.9`)
from `nmz_cudnn_path_set`'s directory, `NMZ_CUDNN_PATH` or the system's
search; where it is missing the native code runs and `nmz_backend_info`
says why.
GPUs from compute capability 7.5 (Turing, the oldest CUDA 13 supports).
`-DNMZ_CUDA_ARCHITECTURES` chooses the code compiled in: by default the GPU
of the building machine (else 75); for a binary for others list them, e.g.
`"75;86;89;120"` (Turing, Ampere, Ada, consumer Blackwell; add 80 and 90 for
data-centre GPUs). Each entry also embeds PTX, so newer GPUs run it through
the driver's JIT compiler. The kernels are compiled behind a C ABI; the
headers stay C, and programs using the library are still compiled as C.

Device memory: the library holds at most what was free on the GPU when it
started (Windows would otherwise page GPU memory out to the host and
training would crawl); `NMZ_CUDA_MEMORY=MiB` or `nmz_backend_memory_limit`
change that. Running out is an error with a message ("out of GPU memory:
… Try a smaller batch size"), never a crash, and the device stays usable.
Before a training run allocates anything, the library checks that it fits
(`nmz_net_train_check` gives the parts): 64 MiB stay free
(`NMZ_CUDA_RESERVE_MB`, `nmz_backend_memory_reserve`), and what the driver
takes beyond the library's count is measured as it runs, with a floor to set
from a measured run (`NMZ_GPU_UNCOUNTED_MB`, `nmz_backend_memory_uncounted`).
How a backend works and how to add another (HIP, Vulkan, OpenCL):
[`docs/DESIGN.md`](docs/DESIGN.md) and
[`include/neuromz_backend.h`](include/neuromz_backend.h).

## Using the library from C

```c
#include "neuromz.h"

nmz_net *net;
nmz_dataset *train;
nmz_train_result res;
nmz_train_opts opts = nmz_train_defaults();
int shape[3] = {1, 28, 28};

nmz_dataset_load_idx(&train, "data/train-images-idx3-ubyte", "data/train-labels-idx1-ubyte", 0);
nmz_net_create(&net, 3, shape, /*seed*/ 42);
nmz_net_add(net, nmz_layer_conv2d(8, 3, 3, /*stride*/ 1, /*pad*/ 0, NMZ_INIT_AUTO));
nmz_net_add(net, nmz_layer_activation(NMZ_ACT_RELU, 0));
nmz_net_add(net, nmz_layer_maxpool2d(2, 0));
nmz_net_add(net, nmz_layer_flatten());
nmz_net_add_dense(net, 10, NMZ_ACT_SOFTMAX, NMZ_INIT_AUTO);
nmz_net_set_loss(net, NMZ_LOSS_CROSS_ENTROPY);
nmz_net_set_normalization(net, NMZ_NORM_ZSCORE);
opts.optimizer = NMZ_OPT_ADAM;
opts.learning_rate = 0.001f;
opts.max_epochs = 2;
opts.target_loss = 0;
if (nmz_net_train(net, train, &opts, &res) != NMZ_OK)
    fprintf(stderr, "%s\n", nmz_last_error());
nmz_net_save(net, "small_cnn.nmz");
```

Devices: nets compute on the selected backend (the CPU unless told
otherwise); every result the API hands back is on the host.

```c
nmz_device_info di;
nmz_backend_select("auto");               /* "cpu", "cuda", or "auto" */
nmz_backend_info(&di);                    /* e.g. "cuda", "NVIDIA GeForce GTX 1660 Ti", 7.5, 6144 MiB */
printf("%s: %s (%s)\n", di.backend, di.device, di.note);   /* note: why this device */
/* ... train as above; di.mem_used / mem_peak / mem_limit: the library's GPU memory */
```

Threads: a net, dataset, vocabulary or recorder belongs to one thread at a
time; different nets train at once in different threads. A thread can pick
its own device, which wins over the process-wide choice in that thread:

```c
static int worker(void *arg) {             /* one per job, e.g. in a server */
    nmz_backend_select_thread("cuda");     /* this thread only; NULL: back to the process-wide one */
    /* ... build, train and save this job's net ... */
    nmz_backend_select_thread(NULL);
    return 0;
}
```

The CUDA backend gives every thread its own stream, cuBLAS handle and
buffers; the device and its memory cap are shared. Returning non-zero from
`opts.on_batch` or `opts.on_epoch` stops training cleanly after that batch
(`res.stopped`; on a GPU whose steps are queued, after the step queued
behind it): that is how a server cancels a job. The rules are at the
top of [`include/neuromz.h`](include/neuromz.h) and in
[`docs/DESIGN.md`](docs/DESIGN.md).

Models described in words, as the program's `new` takes them:

```c
static void line(const char *text, void *user) { puts(text); }   /* the explanation, line by line */
char *const argv[] = {"2", "8:tanh", "1:sigmoid", "--loss", "mse"};
nmz_model_env env = {0};
env.print = line;
if (nmz_model_new(5, argv, &env, &net) != NMZ_OK) fprintf(stderr, "%s\n", nmz_last_error());
/* training options as the program spells them: nmz_train_option, nmz_train_describe */
```

All functions are documented in [`include/neuromz.h`](include/neuromz.h).
The beginner API (`nmz_net_create_quick`), forward/backward/update by hand,
trace callbacks and the trace recorder are shown in
[`examples/api_xor.c`](examples/api_xor.c); a CNN on MNIST in
[`examples/api_mnist.c`](examples/api_mnist.c). New layer types implement
the vtable in [`include/neuromz_layer.h`](include/neuromz_layer.h). The
trace events — what a layer reports and under which names — are listed in
[`docs/DESIGN.md`](docs/DESIGN.md).

## Performance

One core of an Intel Core i7-7500U (a 2017 laptop, 2.7 GHz), GCC 12.2 `-O3`; measured on
2026-12-08 with library commit e363f76.

Convolution is implemented twice: naive loops that mirror the formula, and
im2col (receptive fields copied into a matrix, then contiguous matrix
products; the default). Both pass the same gradient checks and agree to
1e-5. One epoch of the CNN on 10 000 images (`bench_conv`):

| conv implementation | 1 epoch, 10 000 images |
|---|---|
| naive loops | 9.35 s |
| im2col (default) | 4.31 s (2.17× faster) |

`-O3` is the default: GCC's `-O2` does not vectorise the inner loops.

Attention and the feed-forward net are matrix products; `nmz_matmul`
computes them cache-blocked, keeping a 1 × 32 tile of the result in
registers. It gives **bit-identical** results to the three-loop
reference (same sum order; tested), which is also what makes the KV cache
exact. `bench_matmul` (`--target bench`), one core of the i7-7500U:

| product (M × N × K), as in a D = 64 model | naive loops | blocked, 1 thread | speedup | GFLOP/s | 2 threads (OpenMP) |
|---|---|---|---|---|---|
| `x·W_qkv` 4096 × 192 × 64 | 41.7 ms | 4.39 ms | 9.5× | 22.9 | 3.05 ms (33.1 GFLOP/s) |
| `a·W2` 4096 × 64 × 256 | 71.3 ms | 5.48 ms | 13.0× | 24.5 | 2.68 ms (50.2) |
| `x·W1` 4096 × 256 × 64 | 60.4 ms | 6.72 ms | 9.0× | 20.0 | 3.55 ms (37.8) |
| `dW1 = xᵀ·dz` 64 × 256 × 4096 | 496 ms | 10.8 ms | 46× | 12.5 | 6.54 ms (20.5) |
| `dx = dz·W1ᵀ` 4096 × 64 × 256 | 64.7 ms | 5.52 ms | 11.7× | 24.3 | 2.71 ms (49.6) |

(The naive weight-gradient loop reads A by columns; the blocked version
copies Aᵀ once.)

`-DNMZ_OPENMP=ON` builds with OpenMP (off by default; the library stays
dependency-free): the row blocks of each product, the (row, head) pairs
of attention and the work of each sample in a convolution are shared among
threads, each number is still computed by one thread in the same order, so
results stay bit-identical (all tests pass in both builds). The Transformer of `bench/run.sh` trains an
epoch in 6.29 s on one thread with the reference kernels, 4.92 s on 2 threads, 6.73 s on 4 (hyper-threads).

Everything above is the reference code, the library's default. The fast
CPU kernels (`nmz_cpu_kernels_set(NMZ_CPU_FAST)`; the program and the
server choose them) pack the operands of
each product for a 6 × 16 register tile updated by an AVX2 + FMA
micro-kernel (chosen at run time; a portable one elsewhere): 2.7–4.5× the
reference's product on one core at the shapes of `bench_cpu gemm`, 45–78 GFLOP/s. A forward pass
agrees with the reference within 1e-5 (tested), and the result does not
depend on the thread count. `bench/run.sh` compares four small
models with PyTorch on the CPU; [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)
has the results.

### On the GPU

An Intel Core i5-8500 (6 cores) and an NVIDIA GeForce GTX 1660 Ti (6 GB,
Turing, no tensor cores), Windows 11, MSVC, CUDA 13.5; `bench_device`
([`examples/bench_device.c`](examples/bench_device.c)) with NeuroMZ 2.1.0
on 2026-12-13: the updates of an epoch, and in brackets the whole epoch
with the evaluation of the training and validation sets the CLI reports
after every epoch; the CPU with the fast kernels (its default) on six
threads; the median of three runs. PyTorch 2.14.1 runs the same models
(eager, float32); [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) has 2.0.0
beside them.

| model | weights | CPU, 6 threads | GPU | GPU vs CPU | PyTorch: CPU / GPU | GPU memory, peak |
|---|---|---|---|---|---|---|
| MNIST CNN (the CLI's preset), 60 000 images | 27.6 k | 2.85 s (4.22 s) | **1.18 s** (1.45 s) | 2.4× | 5.63 s / 6.03 s | 200 MiB |
| Alice LSTM: embed 32 → lstm 64 | 32 k | 0.44 s (0.93 s) | **0.11 s** (0.68 s) | 4.0× | 0.55 s / 0.36 s | 10 MiB |
| Alice Transformer: 2 blocks of 32, context 128 | 32 k | 1.09 s (1.68 s) | **0.40 s** (0.49 s) | 2.7× | | 20 MiB |
| Alice Transformer: 4 blocks of 64, context 128 | 213 k | 3.85 s (5.49 s) | **0.76 s** (0.97 s) | 5.1× | | 49 MiB |
| Alice Transformer: 8 blocks of 512, context 256, batch 16 | 25.4 M | 96.9 s ¹ | **7.96 s** (10.96 s) | 12× | 100.5 s ¹ / 7.50 s | 2471 MiB |

¹ from 3 of the epoch's 32 batches. The largest model is sized to fit
comfortably: 2.5 GB of the 6 GB (PyTorch's allocator peaks at 1.5 GB: it
recomputes the attention weights in the backward pass where NeuroMZ keeps
them). The reference kernels (`--kernels reference`, the library's
default) take 2.3–10× the fast kernels' time on the CPU (the 25 M
Transformer 505 s, the LSTM 4.63 s).

Where the GPU does not help: **tiny nets** train *slower* (XOR in 0.15 s
instead of milliseconds, Iris in 0.42 s instead of 0.01 s, measured with
earlier 2.1.0 development code) — starting the device and one kernel launch
per operation cost more than all of their arithmetic, which is one reason
the CPU stays the default. **Small models are launch-bound**: of the
LSTM's 0.68 s epoch on the GPU, 0.11 s are the updates and the rest is
evaluating the text step by step, at 10–15 µs per launch under Windows'
display driver. The GPU pays off as models grow: 2.4–5× the six CPU
threads' speed at 27 k–213 k weights, 12× at 25 M. Against PyTorch, NeuroMZ
trains the CNN and the LSTM 1.25–5.1× faster on either device; PyTorch is
1.06× faster on the 25 M Transformer's GPU updates, NeuroMZ 1.04× on its
CPU updates.

Training reaches the same quality on both devices (`ctest -L gpu`; the
same seeds; times are whole runs; the Windows machine, earlier 2.1.0
development code):

| run | CPU | GPU |
|---|---|---|
| XOR, quick mode (172 epochs) | loss 0.0010, 100% | loss 0.0010, 100% |
| Iris, 100 epochs | loss 0.1965, 93.33% | loss 0.1965, 93.33% |
| MNIST CNN, 1 epoch on 20 000 images | 96.56%, 9.3 s | 96.56%, 1.2 s |
| names RNN, 8 epochs | loss 2.1305, 10.3 s | loss 2.1305, 0.70 s |
| Alice LSTM, 3 epochs | loss 1.8555, 19.5 s | loss 1.8555, 2.2 s |
| Alice Transformer (32 k), 3 epochs | loss 2.4199, 24.9 s | loss 2.4199, 1.7 s |

The numbers agree to 4 digits; a GPU sums in another order (cuBLAS, its
own reductions), so they are not bit-identical. With dropout the devices
draw different masks and train along different random paths (the 213 k
Transformer: validation loss 2.4645 on the CPU, 2.4607 on the GPU). Two
runs on the same GPU give identical model files.

## Results in brief

Measured with the CLI's benchmark scripts ([details, samples, attention
patterns and the gradient-survival comparison](https://github.com/mzprog/neuromz-cli#results)); one core
of the same laptop with the fast kernels, seed 42, 2026-12-08; validation
loss in nats per character (lower is better).

| task | model | result |
|---|---|---|
| MNIST (10 000 test images) | small CNN, 27.6 k weights, 3 epochs, 31 s | **98.8%** test accuracy |
| MNIST | MLP 784 → 128 relu → 10, 5 epochs, 18 s | 97.7% |
| English names (5163) | LSTM / GRU / Transformer, ~25 k weights | 1.974 / 1.985 / **1.901** |
| Alice in Wonderland | LSTM / GRU / Transformer, ~32 k weights | **1.586** / 1.615 / 1.637 |
| Alice in Wonderland | Transformer, 4 blocks of 64, 213 k weights, 6.4 min | **1.565** |
| Kalila wa-Dimna (Arabic) | LSTM / GRU / Transformer, ~30 k weights | **1.909** / 1.930 / 1.954 |
| Kalila wa-Dimna | two LSTMs of 96 (130 k) / Transformer (162 k) | **1.831** / 1.883 |

At equal size the Transformer beats the gated recurrent models only on the
English names; on the books the LSTM leads by 0.02–0.05. Its advantage is
the gradient path: 63 characters back it still receives 0.85% of the last
prediction's gradient on Alice, against 2.4·10⁻⁷ along an LSTM's cell state.

## Tests

`cmake --build build --target test` runs 170 unit tests (~111 000 checks) in
a few seconds, the two C examples as regressions (XOR must converge; the
MNIST CNN must reach 95% after one epoch on 20 000 images, when the data is
present), and in CI a consumer of the installed package:

* **numerical gradient checks** for Dense, every activation (incl. the softmax
  Jacobian), MSE, fused softmax+cross-entropy, a deep mixed network, batch
  size 1, rank-2 samples; **Conv2D** over 7 stride/padding/kernel combinations
  (both implementations), **MaxPool2D** (incl. overlapping windows), Flatten,
  a whole CNN, **Dropout** in evaluation and training mode, and normalization
  (gradients w.r.t. the raw input);
* hand-computed values: dense/SGD/momentum, a 2×2 convolution, max-pool
  winners and gradient routing, **Adam** over three steps;
* **XOR over 20 seeds** (SGD and Adam with schedules), **XOR+AND** with two
  outputs (the case v1 got wrong), Iris-style CSV loading;
* determinism, resuming Adam after save/load (bit-identical), early stop, NaN
  detection, seeded dropout masks;
* model files: round trip, little-endian layout, checksum/truncation, **a real
  format-2 file from an older version still loads**, unknown sections are
  skipped;
* **sequences**: gradient checks for the RNN over 5 steps (incl. input
  gradients), embed → rnn → per-step dense → softmax/CE, a loss on the last
  step only (so earlier gradients can only arrive through h_{t−1}), and the
  RNN with a carried state h₀ ≠ 0; the RNN against hand-computed BPTT; the
  sparse embedding gradient with exact (dense) Adam; gradient clipping;
  learning a repeating text with and without carried state; validation
  splits for text and tabular data; early stopping restores the best epoch;
* **text**: UTF-8 with Arabic and 4-byte characters and every class of
  invalid sequence, vocabulary order/counts, line-per-item normalisation,
  the vocabulary round trip through save/load, deterministic generation
  (seed, greedy top-1, temperature), an Arabic model generating valid UTF-8,
  and **a format-3 file from an older version (without the newer sections)
  still loads**;
* **gated layers**: the LSTM and GRU forward against hand-computed values;
  gradient checks over 6 steps with per-step heads, with the loss on the
  last step only, with a carried state (h and c ≠ 0), stacked (lstm→lstm,
  gru→gru, lstm→dropout→gru→dropout→rnn in evaluation mode, lstm→dropout→
  lstm in training mode); **the gradient into c_{t−1} and h_{t−1}** from
  the trace against central differences of the loss in the carried state;
  carrying the state over two halves = one pass over the whole; orthogonal
  initialisation (WᵀW = I for every gate block); forget-gate bias, save and
  load of both layers;
* **more text**: Arabic normalisation (tashkeel, tatweel, alef forms;
  the vocabulary and the saved flags), batch generation equals one-at-a-time
  generation row by row, a separate validation set, and **a character RNN
  written by an older version still loads and generates exactly the
  same names**;
* **Transformer**: the blocked matrix product bit-identical to the naive
  loops (36 shapes × transposition/accumulation flags); LayerNorm, the
  sinusoidal position table and one attention head against hand-computed
  values; gradient checks of every building block (LayerNorm, learned and
  sinusoidal positions, attention with E = D and E ≠ D, GELU and ReLU
  feed-forward, the block with dropout in evaluation and training mode),
  of whole two-block models (tied and untied output, learned and
  sinusoidal positions, a loss on the last position only); **the causal
  mask** (the output at t is bit-identical when later inputs change, and
  ∂L/∂x_j = 0 exactly for j > t); **weight tying** (one matrix, both
  gradients, save/load keeps the tie); **the KV cache equals recomputing
  the window** for small windows, slides, long primes, items and batches;
  **AdamW and warm-up + cosine against hand-computed steps** (and which
  parameters decay); save/load of a Transformer; the attention trace
  events; and **a model written by an older version still loads and
  generates exactly the same names**;
* **devices**, on every machine: `cpu-generic` (the CPU's ops without its
  fused kernels: exactly what a GPU runs) against the CPU for every layer
  type, and a fake device registered through the public API (its own
  memory, poisoned with NaN, explicit copies) bit-identical to
  cpu-generic for passes, gradient checks, training with the data on the
  device, moving a net mid-training, generation with and without the KV
  cache, traces and a layer written before the backends; running out of
  device memory and retrying with a smaller batch;
* **the GPU** (`-DNMZ_CUDA=ON`, `ctest -L gpu`, skipped without a GPU):
  every op of the CUDA backend against the CPU on random inputs and odd
  shapes, within tolerances stated and explained in
  [`tests/test_gpu.c`](tests/test_gpu.c) (0 for data movement, 1e-6 to
  1e-5 for arithmetic, 1e-4 for whole models); every layer type and its
  gradient check on the GPU, recurrent layers too wide for the fused
  kernels, traces, the KV cache, a GPU-trained file on the CPU, identical
  files from two GPU runs, running out of memory; the parity runs above
  several GPU nets and a CPU net trained at once in four threads, every
  file identical to the sequential runs; cuDNN's convolutions against the
  CPU, its gradient checks and determinism; CUDA graphs bit-identical to
  op-by-op training, evaluation and prediction; queued steps stopped by a
  non-finite loss leave the net byte for byte as waiting steps do, and their
  callbacks come in order; class-id targets (29 tests in `gpu`, 7 parity
  runs in `gpu_parity`);
* **threads**: six nets of four kinds trained in six threads give model
  files byte-identical to sequential runs; a thread's device choice does
  not leak into other threads; errors stay per thread; eight threads use
  the backend registry at once; training stopped after three batches
  equals one epoch over those three batches, bit for bit;
* **models in words**: the layer grammar builds the models the program
  builds, errors are messages, data paths go through
  the caller's callback, training options parse as the program's;
* **the fast CPU kernels**: the GEMM within 1e-5 of the reference (every
  transpose, accumulation, stride and edge), whole nets and a training
  step within 1e-5, 1 thread = many threads bit for bit, the AVX2 and the
  portable element-wise kernels giving the same bits;
* **later layers and data**: pool2d, batchnorm, `res(...)`, `last` and
  `mean` (by hand, gradient checks, files); the forecasting losses and
  their heads; tables from CSV and `.nmzd` (every byte flipped, every
  truncation), windows, several data sets per run, batch prediction and
  permutation importance; byte-level BPE and GPT-2's files; safetensors
  and a GPT-2 import; the decoder layers' gradients and KV cache, a
  208-position CPU generation whose last steps take at most 1.6 times its
  first, and a tiny decoder
  imported from safetensors, GGUF, .bin and ONNX;
* CSV and IDX parsing errors; every API entry point with `NULL`/bad input.
* the training data a model remembers (path and item hashes) through
  save/load, and older files without it.

CI (GitHub Actions) runs them with GCC and Clang on Linux (Release, OpenMP,
and ASan + UBSan), MSVC on Windows (with and without OpenMP) and Apple Clang
on macOS, and compiles the CUDA backend with GCC and MSVC (CUDA 13.5); those
builds' tests run there without a GPU (the GPU tests report "skipped"). Benchmarks and dataset downloads are not part of CI; the data
scripts have a manual workflow (`data.yml`).

## Layout

```
include/neuromz.h        public API            src/       the library (C11), by directory:
include/neuromz_layer.h  layer-author API                 core/ layers/ backends/ io/ text/
                                                          model/ platform/
                                               src/backends/cuda/  the CUDA backend (one .cu, C ABI)
include/neuromz_backend.h backend-author API   tests/     unit tests, GPU tests, fixtures, package consumer
docs/DESIGN.md           design principles     examples/  example data, C examples, benchmarks
docs/FORMATS.md          file formats, trace events, layer grammar
cmake/                   package config        bench/     CPU and GPU benchmarks, PyTorch comparison
legacy/                  v1 (2017–2020)        scripts/   MNIST / text / CIFAR-10 download (sh + PowerShell),
                                                          linux-check.sh
                                               data/      downloaded datasets (gitignored)
```

Dataset sources and licences: [`examples/DATASETS.md`](examples/DATASETS.md).
Model files (`.nmz`) use a portable little-endian format with a magic
number, version, optional sections and CRC-32
([`docs/DESIGN.md`](docs/DESIGN.md)).

## Roadmap

Done: dense networks; convolution, pooling, dropout, Adam, schedules,
normalization and MNIST; text, embeddings, a vanilla RNN with truncated
BPTT, clipping, validation/early stopping and generation; LSTM, GRU, gate
traces, gradient survival, Arabic prose; a decoder-only Transformer with
AdamW, warm-up, a blocked matrix product, a KV cache and attention traces;
CMake, native Windows,
CI and the split into repositories; device backends with CUDA; threads and
models described in words, with
[`neuromz-protocol`](https://github.com/mzprog/neuromz-protocol) and
[`neuromz-server`](https://github.com/mzprog/neuromz-server) in their own
repositories and the program's remote mode over a binary protocol of its
own, the NeuroMZ protocol 1. Releases share one version across the
library, the server and the program (see
[`docs/DESIGN.md`](docs/DESIGN.md)). Next: `neuromz-php` (a PHP client of
the protocol, for web applications and a web viewer of the trace events);
in this repository, more backends (HIP, Vulkan) on the same table of ops.

## License

MIT — see [`LICENSE`](LICENSE). Copyright (c) 2017–2026 Mohamad Zbib.
