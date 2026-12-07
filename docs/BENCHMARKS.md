# NeuroMZ and PyTorch: benchmarks

This page collects the measured comparisons of NeuroMZ with PyTorch: on
the CPU and on the GPU, time, memory and accuracy. The numbers come from
two places, and each table says which:

- **The benchmarks**: small benchmarks, each made when one part of the
  library changed, named in the tables as follows:
  - *fast kernels*: the fast CPU kernels against PyTorch on the laptop;
  - *MSVC*: the same benchmark on the Windows machine with MSVC, and
    GPT-2's generation on the CPU;
  - *vectorised kernels*: the same again after the fast element-wise
    kernels were written on explicit eight-float vectors and the batch of
    the convolution and the LSTM was spread over the threads;
  - *cuDNN*: one convolution block on the GPU, with the native code and
    with cuDNN;
  - *graphs*: a small net's training step on the GPU, with Adam in float
    and the step as CUDA graphs;
  - *GPT*: a GPT's training on the GPU.
- **The experiments**: the comparison of whole models with PyTorch on the
  Windows machine (CIFAR-10, a GPT trained from scratch, GPT-2 imported),
  run on 2026-11-30 with the library of that day (each table names its
  commit). Its scripts, raw results and report (`RESULTS.md`) are kept on
  that machine and are not in this repository. Its rules: the same models,
  data, seeds and hyper-parameters on both sides, float32, the first epoch
  untimed, only the updates timed, the data resident on the GPU, the median
  of three runs.

Nothing was measured again for this page. Where neither source gives the
hardware, a version or a method, this page says "not recorded".

NeuroMZ has two CPU paths. The **reference** kernels are the library's
default: the loops that every result was first checked against, and what
`trace`, `step` and `gradcheck` show. The **fast** kernels
(`nmz_cpu_kernels_set(NMZ_CPU_FAST)`) are a second table of
CPU operations; the program and the server choose them. The comparisons
with PyTorch on the CPU are of the fast kernels.

In the tables, "fast / PyTorch" or "fast ÷ PyTorch" is NeuroMZ's time
divided by PyTorch's: below 1 NeuroMZ is faster, above 1 PyTorch is
faster.

## In short

| comparison | result | source |
|---|---|---|
| CPU training, laptop, GCC, 1–4 threads | fast kernels at 0.82–1.26× PyTorch's time; PyTorch faster for the Transformer at every thread count, the LSTM at 2 and 4 threads, the MLP at 4 | fast kernels |
| CPU training, Windows, MSVC, 1–6 threads | 0.45–1.02× PyTorch's time; PyTorch faster only for the Transformer at 6 threads (1.02×) | vectorised kernels |
| CPU training of whole models, Windows, before the vectorised kernels | the fast kernels at 1.40–2.52× PyTorch's time (the CIFAR-10 CNN and VGG, a GPT); not measured again since | the experiments |
| CPU memory, training | NeuroMZ 14–49 MiB with the fast kernels (up to 135 MiB with the reference), PyTorch 325–756 MiB, PyTorch's figure including its libraries (~210 MiB on the laptop, 506 MiB on Windows) | fast kernels, MSVC, vectorised kernels |
| CPU generation, GPT-2 124M | about equal: 24.9 against 24.6 tokens/s on one thread; PyTorch ahead at 6 threads (25.5 against 24.0). The experiments' run: 24.3 against 24.7, and 23.7 against 25.6 | MSVC; the experiments |
| GPU, one convolution block | NeuroMZ (native or cuDNN) faster on 6 of 14 shapes, the small ones and a 1×1 convolution; PyTorch faster on the other 8, by 25–60 % on the large ones | cuDNN |
| GPU, CIFAR-10 training | VGG with cuDNN 9.35 s per epoch against PyTorch's 9.44 (`cudnn.benchmark` on) and 10.09 (off); the small CNN 0.91 s (cuDNN) and 1.43 s (native) against 4.23–4.44 | the experiments |
| GPU, a small net's training step | NeuroMZ 0.12–0.98 ms against PyTorch's 1.85–2.48 ms for MLPs; PyTorch faster on a large convolution block (3.03 against 3.91 ms) | graphs |
| GPU, a GPT's training | PyTorch 1.04× faster (52,600 against 50,338 tokens/s) and uses less memory (2022 against 2536.6 MB); over a whole pre-training run, 1.06× (147.0 against 139.3 s per epoch) and 2538 against 2022 MB | GPT; the experiments |
| GPU, GPT-2 124M | generation: NeuroMZ 91.1 tokens/s against transformers' 67.1; fine-tuning: 2844 against PyTorch's 3045 tokens/s | the experiments |
| accuracy against PyTorch | the same within the spread of seeds: CIFAR-10 test accuracy 64.76 against 64.40 % (CNN) and 81.78 against 82.02 % (VGG); the GPT's validation loss 2.1478 against 2.1492; GPT-2's logits within 1.2e-3 of transformers', its greedy continuations identical | the experiments |

## Hardware and software

| | the laptop | the Windows machine |
|---|---|---|
| CPU | Intel Core i7-7500U, 2 cores with 2 hyper-threads each (fast kernels) | Intel Core i5-8500, 6 cores, no hyper-threads (MSVC, vectorised kernels); 32 GB of memory |
| GPU | none used | NVIDIA GeForce GTX 1660 Ti, 6 GB (Turing, sm_75, no tensor cores) (cuDNN, graphs, GPT) ¹ |
| operating system | not recorded | Windows 11 (the graphs notes name WDDM, Windows' display driver model) |
| compiler | GCC (named in the MSVC and vectorised-kernels notes); version and flags not recorded (`bench/run.sh` asks for a Release build with OpenMP) | MSVC 19.52, Release (MSVC); `/O2`, the AVX2 file with `/arch:AVX2` (vectorised kernels) |
| PyTorch, CPU | 2.15.0, CPU build with oneDNN (fast kernels) | 2.14.1+cu130 (its CUDA build, run on the CPU), eager, oneDNN (MSVC, vectorised kernels, the experiments) |
| PyTorch, GPU | — | the same 2.14.1+cu130, with its cuDNN 9.24, eager (cuDNN, graphs, GPT, the experiments); `torch.compile` does not run there (no Triton on Windows) |
| cuDNN for NeuroMZ | — | 9.28.1 for CUDA 13 (cuDNN) |
| CUDA toolkit, NVIDIA driver | — | CUDA 13.5, driver 621.40 |
| profiler | — | Nsight Systems (cuDNN, graphs) |

¹ The cuDNN, graphs and GPT benchmarks name only the GPU. They were
measured on the Windows machine, the one of the MSVC and vectorised-kernels
benchmarks and of the experiments, whose notes record the operating system,
the memory, CUDA, the driver and the
PyTorch build of this column.

The laptop was not idle: during the fast-kernels runs another program used
about half a core, and its numbers move by ±15 % between runs. The
vectorised-kernels notes call it "a noisy machine".

## Method

### CPU training (fast kernels, MSVC, vectorised kernels)

`bench/run.sh` runs `bench/bench_cpu.c` (NeuroMZ) and `bench/torch_bench.py`
(PyTorch) on the same four models, the same synthetic data, the same batch
sizes, Adam with learning rate 1e-3, float32:

| model | layers | samples × batch |
|---|---|---|
| MLP | 784 → 256 relu → 128 relu → 10 softmax | 12 800 × 64 |
| CNN | 1×28×28: conv 8 3×3 relu → pool 2 → conv 16 3×3 relu → pool 2 → 64 relu → 10 | 3 200 × 32 |
| LSTM | 32 steps × 16 features → LSTM 64 → last step → 1 | 3 200 × 32 |
| Transformer | 32 × 16 → projection 64 → learned positions → 2 pre-LN blocks (4 heads, feed-forward 256, GELU) → LayerNorm → last step → 1 | 3 200 × 32 |

(The layer details are those of `bench/bench_cpu.c`'s header.)

- **Time:** the seconds of the updates of one epoch (the loop over the
  shuffled mini-batches, without NeuroMZ's evaluation of the training set
  after the epoch). Fast kernels: the best of two epochs after a warm-up
  epoch. MSVC: "the updates of one epoch". Vectorised kernels: 3 epochs
  per run on Windows; its laptop figures are the median of 3 interleaved
  runs.
- **Threads:** `OMP_NUM_THREADS` for NeuroMZ (an OpenMP build);
  `--threads N` for PyTorch, which `torch_bench.py` passes to
  `torch.set_num_threads` (with one inter-op thread).
- **Memory:** the process's peak resident set (on Windows its peak working
  set). PyTorch's includes its own libraries: about 210 MiB on the laptop
  (fast kernels), 506 MiB after `import torch` on Windows (MSVC). This makes the
  memory comparison unfavourable to PyTorch by that amount.

### CPU generation (MSVC)

GPT-2 124M, 100 new tokens, tokens per second, at 1 and 6 threads; PyTorch
eager 2.14 on the CPU with oneDNN. The commands and the PyTorch script are
not recorded. The experiments measured the same thing in
their own run (NeuroMZ's generation with its KV cache against
transformers' `generate`, 100 new tokens, top-k 40, the median of three).

### GPU (cuDNN, graphs, GPT)

- **Convolution blocks (cuDNN):** `bench/bench_gpu.c`: one block conv → relu
  → global average pool → dense 10 → softmax/cross-entropy, Adam; the
  median of a training step's time in ms. PyTorch: "the same block", with
  `cudnn.benchmark` off and on. Peak memory: NeuroMZ's is the library's
  own device memory (`nmz_device_info.mem_peak`); how PyTorch's was read is
  not recorded. The PyTorch script is not in this repository.
- **Small nets (graphs):** `bench_gpu`, the median of 60 steps, ms per step.
  The PyTorch script and version are not recorded.
- **The GPT:** 6 blocks, width 256, 8 heads, 256 positions, batch
  32, 8192 tokens, tied output; tokens per second of training and peak MB.
  PyTorch: "the same model, AdamW, fp32". The commands are not recorded.

## CPU training

### The laptop, GCC (fast kernels)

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
laptop (an MLP 8.7×, an LSTM 6×). With 2 cores and 2 hyper-threads
each, 4 threads gain little or nothing over 2 for either library.
PyTorch is faster for the Transformer at every thread count and for the
LSTM at 2 and 4 threads; the LSTM case is attributed to PyTorch's
threading of the recurrent step.

The vectorised-kernels change also threaded the batch of the CNN and the
LSTM. On the laptop (GCC; seconds of updates per epoch, median of 3
interleaved runs;
`bench_cpu`): CNN 0.442 → 0.437 s at 1 thread and 0.416 → 0.293 s at 2;
LSTM 0.414 → 0.390 s at 1 and 0.427 → 0.363 s at 2. PyTorch was not run
again on the laptop for it.

### The Windows machine, MSVC, before the vectorised kernels (MSVC)

Seconds of the updates of one epoch at 1 thread; fast ÷ PyTorch at 1 / 2 /
4 / 6 threads; peak working set in MiB.

| model | reference, 1 thread | fast, 1 thread | PyTorch, 1 thread | fast ÷ PyTorch | MiB ref / fast / torch |
|---|---|---|---|---|---|
| MLP | 4.29 | 0.31 | 0.42 | 0.73 / 0.57 / 0.51 / 0.50× | 50 / 49 / 746 |
| CNN | 1.00 | 0.37 | 0.47 | 0.79 / 1.07 / 1.27 / 1.31× | 37 / 24 / 728 |
| LSTM | 2.32 | 0.63 | 0.39 | 1.61 / 2.07 / 2.46 / 2.35× | 25 / 16 / 724 |
| Transformer | 6.75 | 3.17 | 1.82 | 1.74 / 1.96 / 2.22 / 2.36× | 128 / 34 / 748 |

Here PyTorch was faster for the LSTM and the Transformer at every thread
count and for the CNN from 2 threads on. The cause was in the compiler: MSVC
left most of the fast element-wise kernels scalar
(GCC and Clang vectorised them), and the CNN's convolutions and the LSTM's
recurrent step ran on one thread.

### The Windows machine, MSVC, with the vectorised kernels

The same machine and script as the table above; 3 epochs; seconds of
updates per epoch; fast ÷ PyTorch at 1 / 2 / 4 / 6 threads.

| model | before | after | fast, s at 1 / 6 threads | PyTorch, s at 1 / 6 | MiB fast / torch |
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

Before the vectorised kernels (library 2799762: the fast kernels of the
fast-kernels and MSVC benchmarks), 1 and 6 threads; the CNN's test accuracy
after 4 epochs.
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
thread until the vectorised-kernels change spread the batch over the
threads. These runs were not repeated after it.

## CPU generation (MSVC)

GPT-2 124M, 100 new tokens, tokens per second, on the Windows machine:
the MSVC benchmark's own run, and the experiments' run (NeuroMZ's generation
against transformers' `generate`, the median of three).

| | 1 thread | 6 threads | the experiments: 1 / 6 threads |
|---|---|---|---|
| NeuroMZ, reference | 15.3 | 24.6 | 15.1 / 24.1 |
| NeuroMZ, fast, before the change for small products | 8.9 | 12.2 | 8.9 / 12.2 |
| NeuroMZ, fast, after it | 24.9 | 24.0 | 24.3 / 23.7 |
| PyTorch eager 2.14 (CPU, oneDNN) | 24.6 | 25.5 | 24.7 / 25.6 (transformers' `generate`) |

Generation multiplies one row by every weight, which is bound by memory:
neither library gains from more threads here. At 6 threads PyTorch
is faster than the fast kernels (25.5 against 24.0), and NeuroMZ's
reference is slightly faster than its fast kernels (24.6).

## GPU

All on the GTX 1660 Ti (see ¹ under the hardware table).

### One convolution block (cuDNN)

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
its lead is 25–60 % on the large shapes ("its other ops
are faster too: this table times the whole block"). PyTorch also holds
less device memory on the large shapes, NeuroMZ less on the small ones (how
PyTorch's peak was measured is not recorded). Below about 5 M
multiply-adds per step NeuroMZ's native code beats its cuDNN driver,
except for a single-channel input; native stays the default driver.

### A small net's training step (graphs)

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
against 3.91 ms). Where the device's work dominates (large
batches, large layers) the graphs change little.

### A GPT's training (GPT benchmark)

6 blocks, width 256, 8 heads, 256 positions, batch 32, 8192 tokens, tied
output; each row adds one change to the one above.

| GPT, GTX 1660 Ti | tokens/s | peak MB |
|---|---|---|
| NeuroMZ before (with cuDNN and graphs) | 38,775 | 3888.6 |
| 1. float per-element math | 47,189 | 3888.6 |
| 2. attention in place, one dP | 47,808 | 3376.6 |
| 3. no residual copies without dropout | 48,304 | 3232.6 |
| 4. one set of backward buffers | 48,329 | 2792.6 |
| 5. class ids as targets | **50,338** | **2536.6** |
| PyTorch 2.x (the same model, AdamW, fp32) | 52,600 | 2022 |

PyTorch is faster (NeuroMZ takes 1.04× its time) and holds less memory
(NeuroMZ 1.25× its peak). Most of the remaining memory is the attention
weights P [B, H, T, T] that NeuroMZ keeps for the backward pass (64 MiB
per block here), where PyTorch's memory-efficient attention keeps none and
recomputes them. PyTorch's row is the
experiments' first pre-training run of this GPT (52,605 tokens/s, an
allocator peak of 2022 MB, `cudnn.benchmark` off).

### Whole models (the experiments)

The library at 4240bf7 (with the GPU changes of the cuDNN, graphs and GPT
benchmarks) against PyTorch 2.14.1 eager; NeuroMZ with its native GPU code
and with cuDNN for the convolutions. Times are the median of the runs; peaks
are each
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

The small benchmarks compare time and memory only; the experiments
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

The differences are within the spread between seeds. The small
benchmarks record how closely NeuroMZ's faster paths agree with its own
reference:

| what | agreement | source |
|---|---|---|
| a GEMM, fast against reference, max \|fast − ref\| / max \|ref\| | tested within 1e-5; measured 1.4e-7 … 2.6e-6 (K up to 4096) | fast kernels |
| a forward pass of a whole net (MLP, CNN, LSTM+GRU, Transformer) | tested within 1e-5; measured 7.5e-8 … 4.9e-7 | fast kernels |
| one training step (loss, every weight) | within 1e-5 (tested) | fast kernels |
| the loss after 1 epoch (Adam, 100–200 batches) | 6e-10 (MLP, CNN, LSTM) … 1.8e-4 (Transformer) | fast kernels |
| the loss after 3 epochs | 3e-10 (MLP) … 1.7e-4 (CNN), 7.6e-5 (Transformer) | fast kernels |
| the fast kernels at 1 thread and at many | the same bits (tested) | fast kernels, MSVC, vectorised kernels |
| the AVX2 and the portable element-wise kernels | the same bits (tested) | vectorised kernels |
| cuDNN's convolutions against the CPU's reference and the native GPU code | within 3.3e-7 (seven shapes); the MNIST CNN's parity 96.56 % on both devices | cuDNN |
| the GPU's float Adam against the CPU's double reference | within the op test's 1e-6 of the largest value; the parity runs' printed losses unchanged | graphs |
| a run with CUDA graphs against one without | the same weights, loss and step, bit for bit (tested) | graphs |
| the Transformer on the GPU after the GPT benchmark's changes | the parity suite's validation loss 2.4199 on the CPU and the GPU | GPT |

Training is chaotic: the small differences of the
first steps grow, as two PyTorch builds' would, and stay at the level of
float rounding in the loss.

## Where NeuroMZ is slower, and where it is faster

Slower than PyTorch:

- CPU training on the laptop (GCC): the Transformer at 1, 2 and 4 threads
  (1.05–1.08×), the LSTM at 2 and 4 threads (1.17×, 1.26×), the MLP at 4
  threads (1.08×) (fast kernels).
- CPU training on Windows (MSVC): the Transformer at 6 threads (1.02×)
  (vectorised kernels); before them, the LSTM and the Transformer at every
  thread count and the CNN from 2 threads on (MSVC).
- CPU training of the experiments' whole models before the vectorised
  kernels: the
  CIFAR-10 CNN and VGG and a GPT, 1.40–2.52× PyTorch's time (not measured
  again since).
- CPU generation of GPT-2 at 6 threads: 24.0 against 25.5 tokens/s (MSVC).
- GPU convolutions with large shapes, by 25–60 % (cuDNN, graphs); VGG on the
  native code (29.25 against 9.44–10.09 s per epoch; with cuDNN, 9.35).
- GPU training of the GPT: 50,338 against 52,600 tokens/s, and 2536.6
  against 2022 MB (GPT); 1.06× over a whole run (the experiments).
- GPU fine-tuning of GPT-2: 2844 against 3045 tokens/s (the experiments).

Faster than PyTorch, or equal:

- CPU training of the MLP and the CNN on one thread on both machines, and
  on Windows with the vectorised kernels every model at 1–4 threads and all
  but the Transformer at 6 (fast kernels, vectorised kernels).
- CPU memory: 14–49 MiB with the fast kernels against 325–756 MiB,
  PyTorch's including 210–506 MiB of its own libraries (fast kernels, MSVC,
  vectorised kernels).
- CPU generation of GPT-2 on one thread: 24.9 against 24.6 tokens/s (MSVC).
- GPU training steps of small nets: 0.12–0.98 ms against 1.85–2.48 ms for
  the MLPs of the graphs benchmark, and 6 of the 14 convolution blocks of
  the cuDNN benchmark (the small ones and the 1×1).
- GPU training of the experiments' CIFAR-10 models: the small CNN 0.91 s
  per epoch against 4.23–4.44 s, VGG with cuDNN 9.35 against 9.44–10.09 s
  at under half PyTorch's memory.
- GPU generation of GPT-2: 91.1 against transformers' 67.1 tokens/s.

The reference kernels, the library's default, are slower than PyTorch on
every CPU training benchmark here (4.29 s against 0.42 s for the MLP on
Windows, MSVC); they exist to be read and checked, not for speed.

## NeuroMZ on its own: models, kernels and devices

Measurements of NeuroMZ against itself (reference against blocked or fast kernels, host
against device, one architecture against another), on the same two machines; the rules
they support are in `docs/DESIGN.md`. The benchmarks are deterministic and were run one
at a time, so their losses reproduce to every digit.

### Text models (the laptop, reference kernels)

Validation loss in nats per character. "Alice" is *Alice in Wonderland*, "Kalila" the
Arabic prose of Kalila wa-Dimna, the names lists are `examples/names_en.txt` and
`examples/names_ar.txt` (504 names, 2.7 k characters).

Learning rates, swept per architecture:

| model, data | rate → loss |
|---|---|
| LSTM, English names | 0.005 → 2.038; 0.01 → 2.028 |
| GRU, English names | 2.061 → 2.056 (the same sweep) |
| LSTM, Alice, 20 epochs | 0.004 / 0.006 / 0.01 → 1.648 / 1.639 / 1.621 |
| RNN, English names | 0.003 → 2.118; 0.006 → 2.108 (within noise) |
| RNN, Alice | 0.004 → 1.638; 0.008 → 1.667 |
| Transformer (char-gpt), Alice, batch 16, 30 epochs | 0.001 / 0.002 / 0.003 / 0.005 / 0.01 / 0.02 → 2.30 / 2.02 / 1.82 / 1.72 / 1.67 / 1.66 |
| the same at 0.01 | batch 8: 1.633; sinusoidal positions: 1.637; dropout 0.1: 1.70 |
| Transformer, English names, batch 16 | 0.01 → 2.109; 0.003 → 2.166–2.176; 0.01 with dropout 0.1 → 2.097 |

Tiny Transformers want about ten times Adam's usual 0.001. The LSTM was still improving
at 20 epochs on Alice. The Arabic names overfit after about 7–15 epochs (recurrent) and
after nine (Transformer).

At equal parameter budgets (128:rnn ≈ 64:lstm ≈ 75:gru; the names Transformer 24 085 weights,
names-lstm 25 029; char-gpt 32 043, the 64-cell character LSTM 32 107):

| data | RNN | LSTM | GRU | Transformer |
|---|---|---|---|---|
| Alice | 1.638 (Glorot W_hh: 1.634) | 1.614 | 1.580 | 1.633 |
| Kalila | — | 1.951 | 1.938 | 1.940 |
| English names | 2.118 (Glorot: 2.112) | 2.028 | 2.056 | 2.097 |
| Arabic names | — | best recurrent 2.46 | | 2.77 |

- The gated layers win on all four texts at equal size, by 0.2 nats on the Arabic names
  but only 0.01–0.06 on the books. Orthogonal initialisation makes no measurable
  difference to the RNN. The GRU hardly uses its direct path on Alice yet is the best
  model there.
- Larger models: a 213 k-weight Transformer with dropout reaches 1.564 on Alice; on
  Kalila the 162 k arabic-gpt reaches 1.883 against two stacked LSTMs of 96 (130 k
  weights) at 1.863. The Transformer trains 1.2–4× more slowly per run.
- A model trained with carried state, evaluated without it, reads 1.671 on Alice after 20
  epochs against the shuffled model's 1.615; evaluated with its state carried it reaches
  1.591 by epoch 16.
- The gradient that survives through time (backward pass with only the last step's loss):
  on Alice an LSTM's cell-state gradient shrinks ×0.859 per step over the window against
  the RNN's ×0.803, and ×0.942 against ×0.820 from 16 steps back (12 of 64 cells keep
  Π f ≥ 0.5 over the window). 63 characters back the Transformer receives 0.86 % (Alice) /
  0.29 % (Kalila) of the last prediction's gradient, an LSTM's cell 7.1e-5 / 4.9e-7, the
  GRU 4.6e-7 / 1.8e-5. Next-character prediction depends mostly on the last few
  characters, so that reach buys little loss at this scale.
- Attention heads: every trained model's first layer turned into local n-gram detectors
  (previous character, two back, itself, the start of the word; the clearest put 50–64 %
  of its weight on the previous character); deeper heads spread over 14–22 positions; a
  word-start head appeared in the Arabic model's second layer (where Arabic attaches its
  prefixes); no induction head formed (every head within 2 points of uniform on that
  pattern).
- Batch generation (rows that finish leave the batch): 500 names in 37–42 ms against
  38–43 ms one at a time; 50 × 300 characters of Alice in 218–235 ms against 226–228 ms.
  Without removing finished rows, 500 names took 4× as long. On one thread the arithmetic
  per row does not change; reusing each weight row across the batch's rows would.
- Preset times (one laptop core, two epochs each): mnist-cnn ~30 s per epoch, mnist-mlp
  ~20 s, the names RNN / names-lstm ~2 s, the names Transformer ~1.5 s, the character RNN / LSTM / char-gpt
  ~9–10 s, two LSTMs of 96 on Kalila ~1 min, arabic-gpt ~50 s. The VGG-style CIFAR-10 net: ≈ 70 % test accuracy after
  two epochs with He init and Adam. `examples/api_mnist.c` (mnist-cnn, one epoch on 20 000
  images): 96.6 % test accuracy.
- Quick-mode rates: for softmax + cross-entropy, lr 0.05 stalled at 66.7 % on some Iris
  seeds while 0.02 converged on 30 of 30; Iris's training loss plateaus near 0.06–0.07.
  For sigmoid + MSE, lr 0.5 with target 0.001 trains XOR on 20 of 20 seeds.
- Weight tying: in char-gpt, 2 400 of the 32 043 weights would otherwise be a second
  (output) table.
- Gradient-check kinks: in a trained CNN one dense unit sat 0.006 from its relu kink while
  its input was 6.9, so ε = 0.001 crossed the kink for 144 weights at once.

### CPU kernels

| what | measured |
|---|---|
| blocked product (`bench_matmul`, one i7-7500U core, the shapes of a D = 64 model) | 15–19 GFLOP/s against 1.7–1.9 for the naive loops (7–10×; 35× for the weight gradient, where the naive loop reads A by columns); a 4 × 8 register tile 4–6 GFLOP/s (kept on the stack by GCC), the plain row loop 11–12 |
| im2col against the naive convolution, MNIST CNN | 2.1–2.4× faster at -O3; ~1.1× at -O2 (GCC 12 does not vectorise the inner loops there); the two agree to 1e-5 |
| four partial sums in the recurrent backward dot products | the LSTM backward about a third faster (gprof, Alice) |
| OpenMP, laptop (2 cores, 4 threads) | matrix products 1.1–2× faster with 2 threads; an epoch of a 113 k-parameter model 16.2 s → 11.2 s at 2 threads, 14.6 s at 4 |
| convolution threads, 6 cores | the VGG-style CIFAR-10 net 43.3 samples/s against 10.2 single-threaded (4.3×); cifar10-cnn 26.3 s per epoch against 32.2 |
| GPT-2 generation, reference, products of a few rows | reading Bᵀ in place and sharing by columns: 5.2 → 15.0 tokens/s on one thread, 5.1 → 24.2 on six (copying Bᵀ cost 154 MB per token); PyTorch 24.4 |
| fast GEMM, 1024³ | 22.6 ms at `nmz_threads_set(1)`, 7.9 at 3, 4.3 at 6, 4.2 at the default; ~80 GFLOP/s at 512³ on one core |
| fast GEMM packing | 8 allocations per epoch (all in the run's setup) against 1 608 per-product transposes for the reference Transformer |

Lazy windows on the CPU (`bench/bench_windows`, laptop, 2 threads; 200-bar windows of 72
features, stride 1, z-scored; a net of 16 hidden units, batch 64):

| bars | windows | dataset | resident after / at most | epoch |
|---|---|---|---|---|
| 30 000, made at once | 29 801 | 1 637 MiB | 1 648 / 1 704 MiB | 16.5 s |
| 30 000, lazy | 29 801 | 8.5 MiB | 13 / 75 MiB | 21.8 s |
| 2 000 000, lazy | 1 999 801 | 565 MiB | 569 / 1 132 MiB | 1 159 s |
| 2 000 000, made at once | — | 107 GiB: does not fit | | |

The losses are the same both ways. Cutting costs 32 % per epoch here, where the net is
small (14 400 values copied per sample against 230 000 weights).

### GPU against the CPU (the Windows machine)

`bench_device`, time per epoch (updates and evaluation of the training and validation
sets):

| model | CPU, one core | GPU | speed-up |
|---|---|---|---|
| MNIST CNN | 24.3 s | 2.35 s | 10× |
| Alice LSTM | 6.67 s | 0.70 s (0.12 s updates, 0.58 s evaluation stepping 16 streams) | 9.5× |
| 32 k Transformer | 8.55 s | 0.54 s | 16× (7.6× against 6 OpenMP threads) |
| 213 k Transformer | 33.9 s | 1.04 s | 33× (13× against 6 threads) |
| 25 M Transformer (8 blocks of 512, context 256, batch 16, 3.5 GB) | ~36 min extrapolated (8.7 min on six) | 8.9 s of updates | ~240× |
| XOR | 0.00 s | 0.15 s | — |
| Iris | 0.01 s | 0.42 s | — |

Small models are launch-bound: 10–15 µs per launch under WDDM, a few hundred launches per
batch. On the CPU OpenMP speeds up the Transformers 2.1–2.5× on six threads.

| what | measured |
|---|---|
| attention, batched cuBLAS products against warp kernels (per epoch) | 0.53 vs 0.47 s (32 k Transformer, T = 128); 1.04 vs 1.10 s (213 k); 8.9 vs 15.2 s of updates (25 M, T = 256); one call per batch row made ~190 launches per layer and step |
| time-series layers on the host path (data moved twice per pass) against device kernels | `conv bn res(conv,bn,conv) avgpool:2` 19.6 s against 0.56 s per epoch (35×, `res` also ran its convolutions on the CPU); non-square pooling 8.4×; `lstm bn last` 9.3×; `lstm last` 1.75×; a Transformer with `tmean` 1.5× |
| forecasting losses on the host, an MLP of 2 000 inputs | batch 64: Huber 0.075 s, Gauss 0.080 s, MSE 0.065 s per epoch; batch 512: 0.015–0.020 s for all |
| 32-bit index arithmetic in the convolution helpers | im2col 851 → 567 ms in 100 batches of the VGG-style CIFAR-10 net; an epoch 32.9 → 30.2 s |
| VGG-style CIFAR-10 kernel time (Nsight Systems, 3 200 images) | 2 482 ms native (616 ms of it im2col, col2im and transposes), 902 ms with cuDNN; pooling 43 ms in both (1.7 % / 4.8 %) |
| the GPU's Adam in double | 118 µs per call, three quarters of an MLP step's GPU time (2000-480-32-5, batch 32: 1.21 ms, 0.49 ms in float) |
| GPT-2 124M generation on the GPU | 83 tokens/s against 66 for transformers' `generate` |
| cuDNN's column buffers avoided | 151 MiB for 64 images of 64×32×32 with 3×3 filters |
| one-hot targets avoided (class ids) | 256 MiB in the benchmark GPT, 400 MiB at GPT-2's vocabulary and batch 8 |
| attention weights kept for backward | 64 MiB per block in the benchmark GPT |

Lazy windows on the GPU (GTX 1660 Ti, i5-8500, 6 threads; the mean of epochs 2 and 3;
`bench_windows`'s series):

| hidden units | cut on the GPU | made at once, resident | cut on the host, 6 threads | cut on the host, 1 thread |
|---|---|---|---|---|
| 16 | 0.288 s | 0.607 s | 1.754 s | 4.29 s |
| 256 | 0.671 s | 1.001 s | 1.81 s | |

On the CPU (6 threads) the threaded cut takes 14.2 s per epoch against 15.7 single-threaded.
The GPU's cut reads 8.5 MiB of series instead of 1.6 GiB of windows; the weights equal the
windows made at once (230 433 and 3 686 913 parameters).

Memory:

| what | measured |
|---|---|
| WDDM's paging | `cudaMalloc` succeeds up to 16 GB on the 6 GB card |
| per-thread device state freed by a `thread_local` destructor (Windows) | 8.5 MiB left per thread, 4.2 GB after 500 threads; a thread-per-request server 28× slower per epoch (1 % GPU use, 5.8 GB in use, 11 GB paged out); with the pool, 500 threads 4 at a time leave the free memory unchanged (0.0 MiB) |
| `nmz_net_drop_training_state`, GPT-2 small | 1.9 GiB → 475 MiB (482.6 MiB with its activations) |
| `nmz_net_release_device`, GPT-2 cached | 487.1 MiB given back, 0.0 MiB held by the process |
| a remote view of GPT-2 small downloading the full model | 476 MiB, 228 s on a LAN (a structure file avoids it) |

### Agreement of NeuroMZ's paths

| what | measured |
|---|---|
| cpu-generic (the compositions a GPU runs) against the CPU | 2.4e-7 relative, every layer type |
| GPU against CPU, largest errors | GEMM 1.2e-6, GELU backward 3.4e-7, attention backward 3e-7, any layer ≤ 1e-6, batchnorm 5e-7 |
| a windowed training, GPU against CPU (four scalings, three SGD epochs) | 1.4e-5 at most |
| an unscaled random-walk target, GPU against CPU (chaotic training) | weights 6e-9 apart after 2 SGD steps, 2e-6 after 26, 1.5 % after 51 |
| a GPU-trained model loaded on the CPU | predictions within 1e-5 |
| GPT-2 imported, against PyTorch + transformers, five prompts | logits within 3–8e-4 on the CPU, 0.5–8e-4 on the GPU (relative 1e-5); the same arg-max at every position and the same greedy continuation |
| SmolLM-135M imported (safetensors, PyTorch .bin, ONNX), against transformers (float32) | the same token ids, top-5 next-token log-probabilities within 1e-4, the same 40 greedy tokens; the F16 GGUF the same against F16-rounded weights |
| quantised SmolLM-135M GGUF files | every tensor bit for bit with the gguf package's reference (2 700 tensors, 13 types); generation agrees with F16 on the first token, Q8_0 on 30 greedy tokens, 4-bit and smaller for a few tokens less |
| float32 gradient check with an LSTM before the output's LayerNorm | ε = 1e-3: errors of 1.3e-4 on derivatives near 1e-4; ε = 3e-4: 2 420 "failures"; ε = 1e-2: none (rounding, not backprop) |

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
build tree (the MSVC benchmark ran the script on Windows). Single runs:

```bash
OMP_NUM_THREADS=2 build/bench_cpu lstm --kernels fast --epochs 3
python3 bench/torch_bench.py lstm --threads 2 --epochs 3
build/bench_cpu agree transformer     # the fast kernels against the reference: a forward pass, 1 and 3 epochs
build/bench_cpu gemm --kernels fast   # GFLOP/s of the products, with the error against the reference
```

The GPU tables of the cuDNN and graphs benchmarks (`bench/bench_gpu.c`, a
build with
`-DNMZ_CUDA=ON`): `bench_gpu conv B C H W F K [S P]` times one
convolution block (stride 1 and padding K/2 when S and P are left out),
`bench_gpu mlp B IN H1 H2 OUT` an MLP (relu, relu, linear output, MSE);
options `--steps N` (timed, after 5 untimed steps; default 50),
`--driver native|cudnn`, `--graphs on|off`, `--lr X`. For example:

```bash
cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release -DNMZ_CUDA=ON
cmake --build build-cuda
build-cuda/bench_gpu conv 32 1 28 28 8 3 1 0 --driver cudnn    # cuDNN: 32 × 1×28×28 → 8, 3×3, s1 p0
build-cuda/bench_gpu conv 64 64 32 32 64 3 --driver native     # cuDNN: 64 × 64×32×32 → 64, 3×3
build-cuda/bench_gpu mlp 32 2000 480 32 5 --steps 60           # graphs: MLP 2000-480-32-5, batch 32
```

Each run prints the median ms per step, the library's peak device memory
and the last loss, then a `RESULT` line. Not in this repository: the
PyTorch scripts of the GPU comparisons (cuDNN, graphs, GPT), the commands
of the GPT run and of the GPT-2 generation (MSVC), and the
experiments (their programs, PyTorch scripts and results stay on the
Windows machine).
