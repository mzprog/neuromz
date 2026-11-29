#!/bin/sh
# run.sh BENCH_CPU [PYTHON] [THREADS...] — the CPU benchmark table (DESIGN decision 208):
# every model with the reference kernels, the fast kernels and PyTorch, at each thread
# count (default: 1 and all), one process per run (so each peak memory is its own).
#   BENCH_CPU  the bench_cpu program (a Release build with -DNMZ_OPENMP=ON)
#   PYTHON     a Python with PyTorch (default: no PyTorch column)
# Prints one RESULT line per run, then the table:
#   model threads | updates s/epoch: reference fast torch | fast/torch | peak MiB: reference fast torch
set -u
b=$1
py=${2:-}
shift 2 2>/dev/null || shift $#
threads=${*:-"1 $(nproc 2>/dev/null || echo 4)"}
here=$(cd "$(dirname "$0")" && pwd)
out=$(mktemp)
for m in mlp cnn lstm transformer; do
    for t in $threads; do
        for k in reference fast; do
            OMP_NUM_THREADS=$t "$b" $m --kernels $k --epochs 3 | grep '^RESULT' | sed "s/^/$t /" >>"$out"
        done
        if [ -n "$py" ]; then "$py" "$here/torch_bench.py" $m --threads $t --epochs 3 | grep '^RESULT' | sed "s/^/$t /" >>"$out"; fi
    done
done
cat "$out"
echo
printf '%-12s %3s | %9s %9s %9s | %10s | %9s %9s %9s\n' model thr reference fast torch fast/torch "ref MiB" "fast MiB" "torch MiB"
awk '{ key = $3 " " $1; up[key, $4] = $7; mem[key, $4] = $10; if (!(key in seen)) { seen[key] = 1; order[n++] = key } }
     END { for (i = 0; i < n; i++) { k = order[i]; split(k, p, " ");
           r = up[k, "reference"]; f = up[k, "fast"]; t = up[k, "torch"];
           printf "%-12s %3s | %9s %9s %9s | %10s | %9s %9s %9s\n", p[1], p[2], r, f, (t == "" ? "-" : t),
                  (t == "" ? "-" : sprintf("%.2fx", f / t)), mem[k, "reference"], mem[k, "fast"], (t == "" ? "-" : mem[k, "torch"]) } }' "$out"
rm -f "$out"
