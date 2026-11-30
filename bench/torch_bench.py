"""torch_bench.py — the models of bench_cpu.c in PyTorch (CPU), for comparison.

    python torch_bench.py MODEL --threads N [--epochs E]

Same sizes, data shapes, batch sizes, optimizer (Adam, lr 1e-3) and float32
as bench_cpu.c (DESIGN decision 208). Two times, like bench_cpu: the updates
of an epoch (the training loop over shuffled mini-batches) and the whole
epoch with an evaluation of the training set, as NeuroMZ's training loop
does after every epoch. The first epoch is a warm-up; the best of the others
counts. Peak memory: the process's maximum resident set (on Windows its
peak working set), which includes PyTorch's own libraries (printed apart as
the baseline after `import torch`).
The last line is machine-readable: RESULT ...
"""
import argparse
import sys
import time

import torch
from torch import nn

if sys.platform == 'win32':  # no resource module: the peak working set, which is the same measure
    import ctypes
    from ctypes import wintypes

    class _Counters(ctypes.Structure):
        _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD),
                    ('PeakWorkingSetSize', ctypes.c_size_t), ('WorkingSetSize', ctypes.c_size_t),
                    ('QuotaPeakPagedPoolUsage', ctypes.c_size_t), ('QuotaPagedPoolUsage', ctypes.c_size_t),
                    ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t), ('QuotaNonPagedPoolUsage', ctypes.c_size_t),
                    ('PagefileUsage', ctypes.c_size_t), ('PeakPagefileUsage', ctypes.c_size_t)]

    def peak_mib():
        c = _Counters()
        c.cb = ctypes.sizeof(c)
        k32 = ctypes.WinDLL('kernel32')
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(_Counters), wintypes.DWORD]
        k32.K32GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb)
        return c.PeakWorkingSetSize / 1048576.0
else:
    import resource

    def peak_mib():
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


class Block(nn.Module):
    """NeuroMZ's pre-LN causal block: x + attn(ln(x)), then x + ff(ln(x))."""

    def __init__(self, d, heads, ff):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True, dropout=0.0)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Linear(ff, d))

    def forward(self, x, mask):
        h = self.ln1(x)
        x = x + self.attn(h, h, h, attn_mask=mask, need_weights=False, is_causal=True)[0]
        return x + self.ff(self.ln2(x))


class Transformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(16, 64)
        self.pos = nn.Parameter(torch.zeros(32, 64))
        self.blocks = nn.ModuleList([Block(64, 4, 256) for _ in range(2)])
        self.ln = nn.LayerNorm(64)
        self.out = nn.Linear(64, 1)
        self.register_buffer("mask", torch.triu(torch.full((32, 32), float("-inf")), 1))

    def forward(self, x):
        h = self.proj(x) + self.pos
        for b in self.blocks:
            h = b(h, self.mask)
        return self.out(self.ln(h)[:, -1])


class Lstm(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(16, 64, batch_first=True)
        self.out = nn.Linear(64, 1)

    def forward(self, x):
        return self.out(self.lstm(x)[0][:, -1])


def build(name):
    """model, inputs, targets, batch, classification"""
    g = torch.Generator().manual_seed(12345)
    if name == "mlp":
        m = nn.Sequential(nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 10))
        return m, torch.rand(12800, 784, generator=g), torch.randint(0, 10, (12800,), generator=g), 64, True
    if name == "cnn":
        m = nn.Sequential(nn.Conv2d(1, 8, 3), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(8, 16, 3), nn.ReLU(),
                          nn.MaxPool2d(2), nn.Flatten(), nn.Linear(16 * 5 * 5, 64), nn.ReLU(), nn.Linear(64, 10))
        return m, torch.rand(3200, 1, 28, 28, generator=g), torch.randint(0, 10, (3200,), generator=g), 32, True
    x, y = torch.rand(3200, 32, 16, generator=g), torch.rand(3200, 1, generator=g) - 0.5
    return (Lstm() if name == "lstm" else Transformer()), x, y, 32, False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=["mlp", "cnn", "lstm", "transformer"])
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=3)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    base = peak_mib()
    m, x, y, batch, ce = build(a.model)
    lossf = nn.CrossEntropyLoss() if ce else nn.MSELoss()
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    n = x.shape[0]
    best_up = best_ep = float("inf")
    loss = float("nan")
    for e in range(a.epochs):
        t0 = time.perf_counter()
        perm = torch.randperm(n)
        m.train()
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            opt.zero_grad(set_to_none=True)
            lv = lossf(m(x[idx]), y[idx])
            lv.backward()
            opt.step()
        t1 = time.perf_counter()
        m.eval()
        with torch.no_grad():  # the whole-set loss NeuroMZ computes after each epoch
            loss = sum(lossf(m(x[i:i + 256]), y[i:i + 256]).item() * len(x[i:i + 256]) for i in range(0, n, 256)) / n
        t2 = time.perf_counter()
        if e == 0 and a.epochs > 1:
            continue
        best_up, best_ep = min(best_up, t1 - t0), min(best_ep, t2 - t0)
    params = sum(p.numel() for p in m.parameters())
    print(f"{a.model}, PyTorch {torch.__version__}, threads {torch.get_num_threads()}: {params} params, updates "
          f"{best_up:.3f} s/epoch, whole epoch {best_ep:.3f} s, loss {loss:.6g}, peak {peak_mib():.1f} MiB "
          f"(after import: {base:.1f})")
    print(f"RESULT {a.model} torch {torch.get_num_threads()} {params} {best_up:.4f} {best_ep:.4f} {loss:.6g} "
          f"{peak_mib():.1f} {base:.1f}")


if __name__ == "__main__":
    main()
