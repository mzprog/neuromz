# NeuroMZ and PyTorch: benchmarks

This page collects the measured comparisons of NeuroMZ with PyTorch: on
the CPU and on the GPU, time, memory and accuracy. The numbers come from
two places, and each table says which:

- [`DESIGN.md`](DESIGN.md), decisions 208, 210, 211, 212, 213 and 217:
  small benchmarks, each made for one change.
- **The experiments**: the comparison of whole models with PyTorch on the
  Windows machine (CIFAR-10, a GPT trained from scratch, GPT-2 imported),
  run on 2026-11-30 with the library of decisions 208–213. Its scripts,
  raw results and report (`RESULTS.md`) are kept on that machine and are
  not in this repository. Its rules: the same models, data, seeds and
  hyper-parameters on both sides, float32, the first epoch untimed, only
  the updates timed, the data resident on the GPU, the median of three
  runs.

Nothing was measured again for this page. Where neither source gives the
hardware, a version or a method, this page says "not recorded".

NeuroMZ has two CPU paths. The **reference** kernels are the library's
default: the loops that every result was first checked against, and what
`trace`, `step` and `gradcheck` show. The **fast** kernels
(`nmz_cpu_kernels_set(NMZ_CPU_FAST)`, decision 208) are a second table of
CPU operations; the program and the server choose them. The comparisons
with PyTorch on the CPU are of the fast kernels.

In the tables, "fast / PyTorch" or "fast ÷ PyTorch" is NeuroMZ's time
divided by PyTorch's: below 1 NeuroMZ is faster, above 1 PyTorch is
faster.

## In short

| comparison | result | source |
|---|---|---|
| CPU training, laptop, GCC, 1–4 threads | fast kernels at 0.82–1.26× PyTorch's time; PyTorch faster for the Transformer at every thread count, the LSTM at 2 and 4 threads, the MLP at 4 | decision 208 |
| CPU training, Windows, MSVC, 1–6 threads | 0.45–1.02× PyTorch's time; PyTorch faster only for the Transformer at 6 threads (1.02×) | decision 217 |
| CPU training of whole models, Windows, before decision 217 | the fast kernels at 1.40–2.52× PyTorch's time (the CIFAR-10 CNN and VGG, a GPT); not measured again since | the experiments |
| CPU memory, training | NeuroMZ 14–49 MiB with the fast kernels (up to 135 MiB with the reference), PyTorch 325–756 MiB, PyTorch's figure including its libraries (~210 MiB on the laptop, 506 MiB on Windows) | decisions 208, 213, 217 |
| CPU generation, GPT-2 124M | about equal: 24.9 against 24.6 tokens/s on one thread; PyTorch ahead at 6 threads (25.5 against 24.0). The experiments' run: 24.3 against 24.7, and 23.7 against 25.6 | decision 213; the experiments |
| GPU, one convolution block | NeuroMZ (native or cuDNN) faster on 6 of 14 shapes, the small ones and a 1×1 convolution; PyTorch faster on the other 8, by 25–60 % on the large ones | decision 210 |
| GPU, CIFAR-10 training | VGG with cuDNN 9.35 s per epoch against PyTorch's 9.44 (`cudnn.benchmark` on) and 10.09 (off); the small CNN 0.91 s (cuDNN) and 1.43 s (native) against 4.23–4.44 | the experiments |
| GPU, a small net's training step | NeuroMZ 0.12–0.98 ms against PyTorch's 1.85–2.48 ms for MLPs; PyTorch faster on a large convolution block (3.03 against 3.91 ms) | decision 211 |
| GPU, a GPT's training | PyTorch 1.04× faster (52,600 against 50,338 tokens/s) and uses less memory (2022 against 2536.6 MB); over a whole pre-training run, 1.06× (147.0 against 139.3 s per epoch) and 2538 against 2022 MB | decision 212; the experiments |
| GPU, GPT-2 124M | generation: NeuroMZ 91.1 tokens/s against transformers' 67.1; fine-tuning: 2844 against PyTorch's 3045 tokens/s | the experiments |
| accuracy against PyTorch | the same within the spread of seeds: CIFAR-10 test accuracy 64.76 against 64.40 % (CNN) and 81.78 against 82.02 % (VGG); the GPT's validation loss 2.1478 against 2.1492; GPT-2's logits within 1.2e-3 of transformers', its greedy continuations identical | the experiments |

## Hardware and software

| | the laptop | the Windows machine |
|---|---|---|
| CPU | Intel Core i7-7500U, 2 cores with 2 hyper-threads each (208) | Intel Core i5-8500, 6 cores, no hyper-threads (213, 217); 32 GB of memory |
| GPU | none used | NVIDIA GeForce GTX 1660 Ti, 6 GB (Turing, sm_75, no tensor cores) (210, 211, 212) ¹ |
| operating system | not recorded | Windows 11 (211 names WDDM, Windows' display driver model) |
| compiler | GCC (named in 213 and 217); version and flags not recorded (`bench/run.sh` asks for a Release build with OpenMP) | MSVC 19.52, Release (213); `/O2`, the AVX2 file with `/arch:AVX2` (217) |
| PyTorch, CPU | 2.15.0, CPU build with oneDNN (208) | 2.14.1+cu130 (its CUDA build, run on the CPU), eager, oneDNN (213, 217, the experiments) |
| PyTorch, GPU | — | the same 2.14.1+cu130, with its cuDNN 9.24, eager (210, 211, 212, the experiments); `torch.compile` does not run there (no Triton on Windows) |
| cuDNN for NeuroMZ | — | 9.28.1 for CUDA 13 (210) |
| CUDA toolkit, NVIDIA driver | — | CUDA 13.5, driver 621.40 |
| profiler | — | Nsight Systems (210, 211) |

¹ Decisions 210–212 name only the GPU. They were measured on the Windows
machine, the one of decisions 213 and 217 and of the experiments, whose
notes record the operating system, the memory, CUDA, the driver and the
PyTorch build of this column.

The laptop was not idle: during decision 208's runs another program used
about half a core, and its numbers move by ±15 % between runs (208).
Decision 217 calls it "a noisy machine".

## Method

### CPU training (decisions 208, 213, 217)

`bench/run.sh` runs `bench/bench_cpu.c` (NeuroMZ) and `bench/torch_bench.py`
(PyTorch) on the same four models, the same synthetic data, the same batch
sizes, Adam with learning rate 1e-3, float32 (208):

| model | layers | samples × batch |
|---|---|---|
| MLP | 784 → 256 relu → 128 relu → 10 softmax | 12 800 × 64 |
| CNN | 1×28×28: conv 8 3×3 relu → pool 2 → conv 16 3×3 relu → pool 2 → 64 relu → 10 | 3 200 × 32 |
| LSTM | 32 steps × 16 features → LSTM 64 → last step → 1 | 3 200 × 32 |
| Transformer | 32 × 16 → projection 64 → learned positions → 2 pre-LN blocks (4 heads, feed-forward 256, GELU) → LayerNorm → last step → 1 | 3 200 × 32 |

(The layer details are those of `bench/bench_cpu.c`'s header; decision 208
gives the short forms.)

- **Time:** the seconds of the updates of one epoch (the loop over the
  shuffled mini-batches, without NeuroMZ's evaluation of the training set
  after the epoch). Decision 208: the best of two epochs after a warm-up
  epoch. Decision 213: "the updates of one epoch". Decision 217: 3 epochs
  per run on Windows; the laptop's figures in 217 are the median of 3
  interleaved runs.
- **Threads:** `OMP_NUM_THREADS` for NeuroMZ (an OpenMP build);
  `--threads N` for PyTorch, which `torch_bench.py` passes to
  `torch.set_num_threads` (with one inter-op thread).
- **Memory:** the process's peak resident set (on Windows its peak working
  set). PyTorch's includes its own libraries: about 210 MiB on the laptop
  (208), 506 MiB after `import torch` on Windows (213). This makes the
  memory comparison unfavourable to PyTorch by that amount.

### CPU generation (decision 213)

GPT-2 124M, 100 new tokens, tokens per second, at 1 and 6 threads; PyTorch
eager 2.14 on the CPU with oneDNN. The commands and the PyTorch script are
not recorded in the decision. The experiments measured the same thing in
their own run (NeuroMZ's generation with its KV cache against
transformers' `generate`, 100 new tokens, top-k 40, the median of three).

### GPU (decisions 210, 211, 212)

- **Convolution blocks (210):** `bench/bench_gpu.c`: one block conv → relu
  → global average pool → dense 10 → softmax/cross-entropy, Adam; the
  median of a training step's time in ms. PyTorch: "the same block", with
  `cudnn.benchmark` off and on. Peak memory: NeuroMZ's is the library's
  own device memory (`nmz_device_info.mem_peak`); how PyTorch's was read is
  not recorded. The PyTorch script is not in this repository.
- **Small nets (211):** `bench_gpu`, the median of 60 steps, ms per step.
  The PyTorch script and version are not recorded.
- **The GPT (212):** 6 blocks, width 256, 8 heads, 256 positions, batch
  32, 8192 tokens, tied output; tokens per second of training and peak MB.
  PyTorch: "the same model, AdamW, fp32". The commands are not recorded.

## CPU training

### The laptop, GCC (decision 208)

Seconds of the updates of one epoch; peak resident memory in MiB.

| model | threads | reference | fast | PyTorch | fast / PyTorch | MiB ref / fast / torch |
|---|---|---|---|---|---|---|
| MLP | 1 | 4.96 | 0.48 | 0.59 | 0.82× | 48 / 47 / 348 |
|  | 2 | 5.29 | 0.68 | 0.81 | 0.84× | |
|  | 4 | 6.07 | 0.62 | 0.57 | 1.08× | |
| CNN | 1 | 1.11 | 0.50 | 0.54 | 0.92× | 35 / 23 / 340 |
|  | 2 | 1.32 | 0.49 | 0.52 | 0.95× | |
|  | 4 | 1.29 | 0.39 | 0.41 | 0.95× | |
| LSTM | 1 | 2.45 | 0.38 | 0.40 | 0.94× | 23 / 14 / 325 |
|  | 2 | 2.44 | 0.36 | 0.31 | 1.17× | |
|  | 4 | 2.44 | 0.47 | 0.37 | 1.26× | |
| Transformer | 1 | 5.62 | 1.95 | 1.83 | 1.07× | 135 / 34 / 376 |
|  | 2 | 4.75 | 1.50 | 1.42 | 1.05× | |
|  | 4 | 6.12 | 1.76 | 1.63 | 1.08× | |

Before the fast kernels NeuroMZ trained 4–9× slower than PyTorch on this
laptop (an MLP 8.7×, an LSTM 6×; 208). With 2 cores and 2 hyper-threads
each, 4 threads gain little or nothing over 2 for either library (208).
PyTorch is faster for the Transformer at every thread count and for the
LSTM at 2 and 4 threads; decision 208 attributes the LSTM case to
PyTorch's threading of the recurrent step.

Decision 217 later threaded the batch of the CNN and the LSTM. On the
laptop (GCC; seconds of updates per epoch, median of 3 interleaved runs;
`bench_cpu`): CNN 0.442 → 0.437 s at 1 thread and 0.416 → 0.293 s at 2;
LSTM 0.414 → 0.390 s at 1 and 0.427 → 0.363 s at 2. PyTorch was not run
again on the laptop for decision 217.

### The Windows machine, MSVC, before decision 217 (decision 213)

Seconds of the updates of one epoch at 1 thread; fast ÷ PyTorch at 1 / 2 /
4 / 6 threads; peak working set in MiB.

| model | reference, 1 thread | fast, 1 thread | PyTorch, 1 thread | fast ÷ PyTorch | MiB ref / fast / torch |
|---|---|---|---|---|---|
| MLP | 4.29 | 0.31 | 0.42 | 0.73 / 0.57 / 0.51 / 0.50× | 50 / 49 / 746 |
| CNN | 1.00 | 0.37 | 0.47 | 0.79 / 1.07 / 1.27 / 1.31× | 37 / 24 / 728 |
| LSTM | 2.32 | 0.63 | 0.39 | 1.61 / 2.07 / 2.46 / 2.35× | 25 / 16 / 724 |
| Transformer | 6.75 | 3.17 | 1.82 | 1.74 / 1.96 / 2.22 / 2.36× | 128 / 34 / 748 |

Here PyTorch was faster for the LSTM and the Transformer at every thread
count and for the CNN from 2 threads on. Decision 213 found the cause in
the compiler: MSVC left most of the fast element-wise kernels scalar
(GCC and Clang vectorised them), and the CNN's convolutions and the LSTM's
recurrent step ran on one thread.

### The Windows machine, MSVC, now (decision 217)

The same machine and script as decision 213's table; 3 epochs; seconds of
updates per epoch; fast ÷ PyTorch at 1 / 2 / 4 / 6 threads.

| model | before (213) | now | fast, s at 1 / 6 threads | PyTorch, s at 1 / 6 | MiB fast / torch |
|---|---|---|---|---|---|
| MLP | 0.73 / 0.57 / 0.51 / 0.50× | 0.64 / 0.51 / 0.45 / 0.52× | 0.287 / 0.171 | 0.449 / 0.328 | 49 / 750 |
| CNN | 0.79 / 1.07 / 1.27 / 1.31× | 0.80 / 0.67 / 0.54 / 0.55× | 0.397 / 0.156 | 0.493 / 0.285 | 20–23 / 732 |
| LSTM | 1.61 / 2.07 / 2.46 / 2.35× | 0.74 / 0.62 / 0.52 / 0.53× | 0.284 / 0.136 | 0.386 / 0.259 | 17 / 728 |
| Transformer | 1.74 / 1.96 / 2.22 / 2.36× | 0.86 / 0.83 / 0.91 / 1.02× | 1.570 / 1.052 | 1.819 / 1.036 | 34 / 756 |

The MLP's 1-thread times are the medians of three interleaved runs (the
table's own run, 0.410 s against PyTorch's 0.463 s, began with a cold
start). The memory is the 6-thread run's; over 1–6 threads the fast
kernels held 17–49 MiB and PyTorch 724–756 MiB. The reference kernels'
times did not change (2.33 s LSTM, 6.73 s Transformer at one thread).
PyTorch is still faster for the Transformer at 6 threads (1.02×).

### Whole models on the Windows machine (the experiments)

Before decision 217 (library 2799762: the fast kernels of decisions 208
and 213), 1 and 6 threads; the CNN's test accuracy after 4 epochs.
Memory here is the peak private memory of the run's process (the data set
included: 737 MB of CIFAR-10 images), PyTorch's with about 1080 MB that
`import torch` alone commits.

| model | threads | unit | reference | fast | PyTorch | fast ÷ PyTorch, time | peak MB ref / fast / torch | test accuracy ref / fast / torch |
|---|---|---|---|---|---|---|---|---|
| CIFAR-10 CNN | 1 | s / epoch | 31.40 | 13.66 | 9.74 | 1.40× | 743 / 727 / 1952 | 61.38 / 61.03 / 60.91 % |
|  | 6 | s / epoch | 24.04 | 13.67 | 6.25 | 2.19× | 744 / 727 / 2144 | 61.38 / 61.03 / 61.00 % |
| CIFAR-10 VGG (31 batches) | 1 | samples / s | 10.3 | 58.3 | 82.8 | 1.42× | 1397 / 1698 / 2124 | — |
|  | 6 | samples / s | 44.0 | 110.2 | 256.5 | 2.33× | 1398 / 1699 / 2357 | — |
| GPT training (6 batches of 32 × 256) | 1 | tokens / s | 201.8 | 787.3 | 1583.4 | 2.01× | 3951 / 3510 / 3939 | — |
|  | 6 | tokens / s | 666.3 | 1685.8 | 4252.6 | 2.52× | 3951 / 3511 / 4128 | — |

On these models the fast kernels took 1.4–2.5× PyTorch's time, more than
on `bench/run.sh`'s small ones, and gained little from 6 threads (the
CNN nothing): the CNN's convolutions ran one sample at a time on one
thread until decision 217 spread the batch over the threads. These runs
were not repeated after decision 217.

## CPU generation (decision 213)

GPT-2 124M, 100 new tokens, tokens per second, on the Windows machine:
decision 213's own run, and the experiments' run (NeuroMZ's generation
against transformers' `generate`, the median of three).

| | 1 thread | 6 threads | the experiments: 1 / 6 threads |
|---|---|---|---|
| NeuroMZ, reference | 15.3 | 24.6 | 15.1 / 24.1 |
| NeuroMZ, fast, before decision 213 | 8.9 | 12.2 | 8.9 / 12.2 |
| NeuroMZ, fast, now | 24.9 | 24.0 | 24.3 / 23.7 |
| PyTorch eager 2.14 (CPU, oneDNN) | 24.6 | 25.5 | 24.7 / 25.6 (transformers' `generate`) |

Generation multiplies one row by every weight, which is bound by memory:
neither library gains from more threads here (213). At 6 threads PyTorch
is faster than the fast kernels (25.5 against 24.0), and NeuroMZ's
reference is slightly faster than its fast kernels (24.6).

## GPU

All on the GTX 1660 Ti (see ¹ under the hardware table).

### One convolution block (decision 210)

A training step's median in ms; conv MACs = multiply-adds of the
convolution per step; NeuroMZ's two GPU drivers (`native`: im2col +
cuBLAS; `cudnn`: cuDNN 9.28.1); PyTorch 2.14.1 with cuDNN 9.24,
`cudnn.benchmark` off / on. Bold: the fastest of the row.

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

NeuroMZ (with the faster of its two drivers) wins on 6 of the 14 shapes:
the six smallest except 64 × 3×32×32 → 64 (113 M), and the 1×1 convolution.
PyTorch wins on the other 8, the large 3×3 and 5×5 shapes among them;
decision 210 puts its lead at 25–60 % on the large shapes ("its other ops
are faster too: this table times the whole block"). PyTorch also holds
less device memory on the large shapes, NeuroMZ less on the small ones (how
PyTorch's peak was measured is not recorded). Below about 5 M
multiply-adds per step NeuroMZ's native code beats its cuDNN driver,
except for a single-channel input; native stays the default driver (210).

### A small net's training step (decision 211)

ms per step, the median of 60 (`bench_gpu`). "before": the GPU's Adam in
double; "float Adam": in float; "+ graphs": the step as two CUDA graphs.

| step, ms | before | float Adam | + graphs | PyTorch |
|---|---|---|---|---|
| MLP 64-64-64-1, batch 32 | 0.41 | 0.41 | **0.12** | 1.90 |
| MLP 784-256-128-10, batch 64 | 0.55 | 0.44 | **0.24** | 1.95 |
| MLP 2000-480-32-5, batch 32 | 1.21 | 0.49 | **0.39** | 1.88 |
| MLP 2000-480-32-5, batch 256 | 1.68 | 0.99 | **0.97** | 2.48 |
| MLP 784-1024-1024-10, batch 128 | 2.56 | 1.09 | **0.98** | 1.85 |
| conv block 32 × 1×28×28 → 8, native | 0.79 | 0.76 | **0.57** | 1.78 |
| the same, cuDNN | 0.53 | 0.52 | **0.34** | |
| conv block 64 × 64×32×32 → 64, cuDNN | 4.02 | 4.04 | **3.91** | 3.03 |

On the MLPs NeuroMZ's step is shorter than PyTorch's once Adam computes
in float (before that, the 784-1024-1024-10 MLP took 2.56 ms against
PyTorch's 1.85). On the large convolution block PyTorch is faster (3.03
against 3.91 ms). Decision 211: where the device's work dominates (large
batches, large layers) the graphs change little.

### A GPT's training (decision 212)

6 blocks, width 256, 8 heads, 256 positions, batch 32, 8192 tokens, tied
output; each row adds one change to the one above.

| GPT, GTX 1660 Ti | tokens/s | peak MB |
|---|---|---|
| NeuroMZ before (decisions 210–211) | 38,775 | 3888.6 |
| 1. float per-element math | 47,189 | 3888.6 |
| 2. attention in place, one dP | 47,808 | 3376.6 |
| 3. no residual copies without dropout | 48,304 | 3232.6 |
| 4. one set of backward buffers | 48,329 | 2792.6 |
| 5. class ids as targets | **50,338** | **2536.6** |
| PyTorch 2.x (the same model, AdamW, fp32) | 52,600 | 2022 |

PyTorch is faster (NeuroMZ takes 1.04× its time) and holds less memory
(NeuroMZ 1.25× its peak). Decision 212 attributes most of the remaining
memory to the attention weights P [B, H, T, T] that NeuroMZ keeps for the
backward pass (64 MiB per block here), where PyTorch's memory-efficient
attention keeps none and recomputes them. PyTorch's row is the
experiments' first pre-training run of this GPT (52,605 tokens/s, an
allocator peak of 2022 MB, `cudnn.benchmark` off).

### Whole models (the experiments)

The library of decisions 208–212 (4240bf7) against PyTorch 2.14.1 eager;
NeuroMZ with its native GPU code and with cuDNN for the convolutions
(decision 210). Times are the median of the runs; peaks are each
library's allocator peak (`nmz_device_info.mem_peak`, PyTorch's
`max_memory_allocated`).

| CIFAR-10, 10 epochs, 3 seeds | s / epoch | test accuracy | peak MB |
|---|---|---|---|
| CNN: NeuroMZ, cuDNN | 0.91 | 64.72 ± 0.37 % | 600 |
| CNN: NeuroMZ, native | 1.43 | 64.76 ± 0.37 % | 610 |
| CNN: PyTorch, `cudnn.benchmark` off / on | 4.23 / 4.44 | 64.40 / 64.37 % | 778 / 850 |
| VGG: NeuroMZ, cuDNN | 9.35 | 81.60 ± 0.40 % | 949 |
| VGG: NeuroMZ, native | 29.25 | 81.78 ± 0.32 % | 1558 |
| VGG: PyTorch, `cudnn.benchmark` off / on | 10.09 / 9.44 | 82.02 / 81.96 % | 2420 / 3511 |

| the GPT above, trained from scratch | s / epoch | tokens / s | final validation loss | peak MB |
|---|---|---|---|---|
| pre-training on TinyStories, 4 epochs, 3 seeds: NeuroMZ | 147.0 | 49,872–50,053 | 2.1478 ± 0.0054 | 2538 |
| the same: PyTorch | 139.3 | 52,754–52,925 | 2.1492 ± 0.0024 | 2022 |
| a dialogue fine-tune (OASST1), 4 epochs: NeuroMZ | 33.0 | 49,973 | 4.505 | 2494 |
| the same: PyTorch | 31.2 | 52,920 | 4.501 | 1932 |

| GPT-2 124M, imported | NeuroMZ | PyTorch |
|---|---|---|
| generation with a KV cache, 100 new tokens, top-k 40 | 91.1 tokens/s | 67.1 (transformers' `generate`) |
| fine-tuning, batch 4 × 256 tokens | 2844 tokens/s, peak 3459 MB | 3045 tokens/s, peak 3423 MB |
| one epoch of fine-tuning on OASST1 | 501 s, validation loss 2.435 | 468 s, 2.432 |

On VGG, cuDNN makes NeuroMZ as fast as PyTorch with its own convolution
search, at under half its memory; the small CNN is 4.6× faster than
PyTorch with cuDNN (3.0× with the native code), PyTorch's per-operation
dispatch dominating a step that small. The GPT's training and GPT-2's
fine-tuning stay 5–7 % behind; GPT-2's generation is 1.36× as fast as
transformers'.

## Accuracy and agreement

The decisions' benchmarks compare time and memory only; the experiments
also compare what the training reached, on the same models, data and
seeds:

| what | NeuroMZ | PyTorch |
|---|---|---|
| CIFAR-10 CNN, test accuracy after 10 epochs (3 seeds), GPU | 64.76 ± 0.37 % (native), 64.72 ± 0.37 % (cuDNN) | 64.40 ± 0.44 %, 64.37 ± 0.64 % (`cudnn.benchmark` off, on) |
| CIFAR-10 VGG, the same | 81.78 ± 0.32 %, 81.60 ± 0.40 % | 82.02 ± 0.45 %, 81.96 ± 0.05 % |
| CIFAR-10 CNN, test accuracy after 4 epochs, CPU | 61.38 % (reference), 61.03 % (fast) | 60.91 % (1 thread), 61.00 % (6) |
| the GPT, final validation loss (3 seeds) | 2.1478 ± 0.0054 | 2.1492 ± 0.0024 |
| its dialogue fine-tune; GPT-2's one-epoch fine-tune | 4.505; 2.435 | 4.501; 2.432 |
| GPT-2's logits against transformers' (6 texts, 212 tokens) | the largest difference 1.22e-3 on the CPU, 7.93e-4 on the GPU; the same arg-max at every token; greedy continuations identical in 20 of 20 | — |

The differences are within the spread between seeds. What the decisions
record is how closely NeuroMZ's faster paths agree with its own
reference:

| what | agreement | source |
|---|---|---|
| a GEMM, fast against reference, max \|fast − ref\| / max \|ref\| | tested within 1e-5; measured 1.4e-7 … 2.6e-6 (K up to 4096) | 208 |
| a forward pass of a whole net (MLP, CNN, LSTM+GRU, Transformer) | tested within 1e-5; measured 7.5e-8 … 4.9e-7 | 208 |
| one training step (loss, every weight) | within 1e-5 (tested) | 208 |
| the loss after 1 epoch (Adam, 100–200 batches) | 6e-10 (MLP, CNN, LSTM) … 1.8e-4 (Transformer) | 208 |
| the loss after 3 epochs | 3e-10 (MLP) … 1.7e-4 (CNN), 7.6e-5 (Transformer) | 208 |
| the fast kernels at 1 thread and at many | the same bits (tested) | 208, 213, 217 |
| the AVX2 and the portable element-wise kernels | the same bits (tested) | 217 |
| cuDNN's convolutions against the CPU's reference and the native GPU code | within 3.3e-7 (seven shapes); the MNIST CNN's parity 96.56 % on both devices | 210 |
| the GPU's float Adam against the CPU's double reference | within the op test's 1e-6 of the largest value; the parity runs' printed losses unchanged | 211 |
| a run with CUDA graphs against one without | the same weights, loss and step, bit for bit (tested) | 211 |
| the Transformer on the GPU after decision 212 | the parity suite's validation loss 2.4199 on the CPU and the GPU | 212 |

Decision 208 notes that training is chaotic: the small differences of the
first steps grow, as two PyTorch builds' would, and stay at the level of
float rounding in the loss.

## Where NeuroMZ is slower, and where it is faster

Slower than PyTorch:

- CPU training on the laptop (GCC): the Transformer at 1, 2 and 4 threads
  (1.05–1.08×), the LSTM at 2 and 4 threads (1.17×, 1.26×), the MLP at 4
  threads (1.08×) (208).
- CPU training on Windows (MSVC): the Transformer at 6 threads (1.02×)
  (217); before decision 217, the LSTM and the Transformer at every thread
  count and the CNN from 2 threads on (213).
- CPU training of the experiments' whole models before decision 217: the
  CIFAR-10 CNN and VGG and a GPT, 1.40–2.52× PyTorch's time (not measured
  again since).
- CPU generation of GPT-2 at 6 threads: 24.0 against 25.5 tokens/s (213).
- GPU convolutions with large shapes, by 25–60 % (210, 211); VGG on the
  native code (29.25 against 9.44–10.09 s per epoch; with cuDNN, 9.35).
- GPU training of the GPT: 50,338 against 52,600 tokens/s, and 2536.6
  against 2022 MB (212); 1.06× over a whole run (the experiments).
- GPU fine-tuning of GPT-2: 2844 against 3045 tokens/s (the experiments).

Faster than PyTorch, or equal:

- CPU training of the MLP and the CNN on one thread on both machines, and
  on Windows after decision 217 every model at 1–4 threads and all but the
  Transformer at 6 (208, 217).
- CPU memory: 14–49 MiB with the fast kernels against 325–756 MiB,
  PyTorch's including 210–506 MiB of its own libraries (208, 213, 217).
- CPU generation of GPT-2 on one thread: 24.9 against 24.6 tokens/s (213).
- GPU training steps of small nets: 0.12–0.98 ms against 1.85–2.48 ms for
  the MLPs of decision 211, and 6 of the 14 convolution blocks of decision
  210 (the small ones and the 1×1).
- GPU training of the experiments' CIFAR-10 models: the small CNN 0.91 s
  per epoch against 4.23–4.44 s, VGG with cuDNN 9.35 against 9.44–10.09 s
  at under half PyTorch's memory.
- GPU generation of GPT-2: 91.1 against transformers' 67.1 tokens/s.

The reference kernels, the library's default, are slower than PyTorch on
every CPU training benchmark here (4.29 s against 0.42 s for the MLP on
Windows, 213); they exist to be read and checked, not for speed.

## Reproducing

The CPU table (`bench/run.sh`): a Release build with OpenMP, then the
script with the `bench_cpu` program, a Python with PyTorch (optional; no
PyTorch column without it) and the thread counts (default: 1 and the
number of cores):

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DNMZ_OPENMP=ON
cmake --build build
sh bench/run.sh build/bench_cpu python3 1 2 4
```

It runs every model with the reference kernels, the fast kernels and
PyTorch at each thread count, one process per run (so each peak memory is
its own), 3 epochs each, prints one `RESULT` line per run and then the
table: updates in s per epoch (reference, fast, torch), fast/torch, and
the peak MiB of each. With MSVC, pass the path of `bench_cpu.exe` in the
build tree (decision 213 ran the script on Windows). Single runs:

```bash
OMP_NUM_THREADS=2 build/bench_cpu lstm --kernels fast --epochs 3
python3 bench/torch_bench.py lstm --threads 2 --epochs 3
build/bench_cpu agree transformer     # the fast kernels against the reference: a forward pass, 1 and 3 epochs
build/bench_cpu gemm --kernels fast   # GFLOP/s of the products, with the error against the reference
```

The GPU tables of decisions 210 and 211 (`bench/bench_gpu.c`, a build with
`-DNMZ_CUDA=ON`): `bench_gpu conv B C H W F K [S P]` times one
convolution block (stride 1 and padding K/2 when S and P are left out),
`bench_gpu mlp B IN H1 H2 OUT` an MLP (relu, relu, linear output, MSE);
options `--steps N` (timed, after 5 untimed steps; default 50),
`--driver native|cudnn`, `--graphs on|off`, `--lr X`. For example:

```bash
cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release -DNMZ_CUDA=ON
cmake --build build-cuda
build-cuda/bench_gpu conv 32 1 28 28 8 3 1 0 --driver cudnn    # 210: 32 × 1×28×28 → 8, 3×3, s1 p0
build-cuda/bench_gpu conv 64 64 32 32 64 3 --driver native     # 210: 64 × 64×32×32 → 64, 3×3
build-cuda/bench_gpu mlp 32 2000 480 32 5 --steps 60           # 211: MLP 2000-480-32-5, batch 32
```

Each run prints the median ms per step, the library's peak device memory
and the last loss, then a `RESULT` line. Not in this repository: the
PyTorch scripts of the GPU comparisons (210, 211, 212), the commands of
the GPT run (212) and of the GPT-2 generation (213), and the
experiments (their programs, PyTorch scripts and results stay on the
Windows machine).
