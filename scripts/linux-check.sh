#!/bin/sh
# linux-check.sh — the local Linux check of the four NeuroMZ repositories:
# neuromz-protocol, neuromz (the library),
# neuromz-server and neuromz-cli, checked out side by side, each built with
# GCC and with Clang, in Release and with ASan + UBSan (Debug at -O1), warnings as
# errors everywhere (the library's and the protocol's too when they are
# subprojects), and every test suite run:
#   protocol  unit, the vectors (checked and written afresh), the fuzzer
#             (a longer run under the sanitizers)
#   library   the unit tests and examples, plain and with OpenMP (the memory
#             tests on their small models under the sanitizers)
#   server    unit, integration (with the conformance suite), the example
#             configuration; the GPU test skips without a GPU
#   program   the smoke test, its remote section against the server just built
#             (and, in the plain builds, GPT-2's greedy text against PyTorch's
#             when ../gpt2.nmz exists: NEUROMZ_GPT2)
#   conformance  the protocol's own nmz-conformance against that server
# The server and the program are built from the local checkouts
# (-DNMZ_LOCAL_PATH, -DNMZP_LOCAL_PATH), so a change is checked against its
# dependents before any pin moves. Before a push this
# must pass.
#
# Usage: sh scripts/linux-check.sh [--cc gcc|clang] [--mode plain|san] [WORKSPACE]
#   WORKSPACE  the directory that holds the four checkouts (default: the
#              parent of this repository); builds go to WORKSPACE/build-check
#              (or $NMZ_CHECK_DIR), logs to its logs/.
#   --cc, --mode  run part of the matrix (repeatable); the default is all of it.
# Exit status 0 only when every build and every test passed.
set -u

here=$(cd "$(dirname "$0")/.." && pwd)
ws=""
ccs=""
modes=""
while [ $# -gt 0 ]; do
    case $1 in
        --cc) ccs="$ccs $2"; shift 2 ;;
        --mode) modes="$modes $2"; shift 2 ;;
        -h|--help) sed -n '2,29p' "$0"; exit 0 ;;
        -*) echo "linux-check: unknown option $1" >&2; exit 2 ;;
        *) ws=$1; shift ;;
    esac
done
[ -n "$ws" ] || ws=$(dirname "$here")
ws=$(cd "$ws" && pwd) || exit 2
ccs=${ccs:-gcc clang}
modes=${modes:-plain san}
for r in neuromz neuromz-cli neuromz-protocol neuromz-server; do
    [ -f "$ws/$r/CMakeLists.txt" ] || { echo "linux-check: no $r checkout in $ws" >&2; exit 2; }
done
out=${NMZ_CHECK_DIR:-$ws/build-check}
mkdir -p "$out/logs" || exit 2
log=$out/logs
jobs=$(nproc 2>/dev/null || echo 4)
gen=""
command -v ninja >/dev/null 2>&1 && gen="-G Ninja"
# the program reads client.conf: never let a check reach a real server
NEUROMZ_CLIENT_CONFIG=$out/no-client.conf
export NEUROMZ_CLIENT_CONFIG
rm -f "$NEUROMZ_CLIENT_CONFIG"
export ASAN_OPTIONS="${ASAN_OPTIONS:+$ASAN_OPTIONS:}detect_leaks=1"
export UBSAN_OPTIONS="${UBSAN_OPTIONS:+$UBSAN_OPTIONS:}print_stacktrace=1"

summary=""
failed=0
note() { # note NAME STATUS
    summary="$summary$(printf '%-34s %s' "$1" "$2")
"
    [ "$2" = ok ] || failed=$((failed + 1))
}

# step NAME LOGFILE COMMAND...: run, keep the output, record ok/FAIL
step() { # (its own variable names: sh has no locals, and build() keeps $name)
    s_name=$1; s_file=$2; shift 2
    printf '%-34s ' "$s_name"
    if "$@" >"$s_file" 2>&1; then
        echo ok; note "$s_name" ok; return 0
    fi
    echo "FAIL (see $s_file)"
    # every compiler error (one -Werror failure can hide many), else the end of the log
    if grep -q ': error:' "$s_file"; then grep ': error:' "$s_file" | sort -u; else tail -n 25 "$s_file"; fi | sed 's/^/    | /'
    note "$s_name" FAIL; return 1
}

# build NAME SRC BUILD-DIR CMAKE-ARGS...: configure + build (-k: every error at once)
build() {
    name=$1; src=$2; dir=$3; shift 3
    f=$log/$(echo "$name" | tr / -)
    step "$name: configure" "$f.configure.log" cmake -S "$src" -B "$dir" $gen "$@" &&
        step "$name: build" "$f.build.log" cmake --build "$dir" -j "$jobs" -- $([ -n "$gen" ] && echo "-k 0" || echo -k)
}

# test NAME BUILD-DIR: ctest; a skipped test (no GPU) is not a failure
test_dir() {
    step "$1: tests" "$log/$(echo "$1" | tr / -).test.log" ctest --test-dir "$2" --output-on-failure -j "$jobs"
}

conformance() { # conformance NAME SERVER CONFORMANCE-BINARY
    c_name=$1; srv=$2; conf=$3; d=$out/$c_name.run
    rm -rf "$d"; mkdir -p "$d"
    trainer=$(od -An -N24 -tx1 /dev/urandom | tr -d ' \n'); reader=$(od -An -N24 -tx1 /dev/urandom | tr -d ' \n')
    printf 'trainer train %s\nreader read %s\n' "$trainer" "$reader" >"$d/tokens.conf"
    "$srv" --port 0 --port-file "$d/port" --models-dir "$d/models" --datasets-dir "$d/datasets" \
        --tokens-file "$d/tokens.conf" --log-file "$d/server.log" --set network.idle_timeout_s=10 \
        --set "auth.accounts_file=$d/accounts.json" --set "jobs.dir=$d/jobs" --set "logging.audit_file=$d/audit.log" \
        >"$d/server.out" 2>&1 &
    pid=$!
    i=0
    while [ $i -lt 200 ] && [ ! -s "$d/port" ]; do sleep 0.1; i=$((i + 1)); done
    if [ ! -s "$d/port" ]; then kill "$pid" 2>/dev/null; cat "$d/server.out"; return 1; fi
    port=$(tr -d '\r\n' <"$d/port")
    rc=0
    "$conf" --host "127.0.0.1:$port" --token "$trainer" --read-token "$reader" || rc=$?
    kill "$pid" 2>/dev/null
    wait "$pid" 2>/dev/null
    # a sanitizer report from the server is a failure too
    if grep -q "Sanitizer\|runtime error" "$d/server.out"; then cat "$d/server.out"; rc=1; fi
    return $rc
}

remote_ran() { # the smoke test's remote section ran (it is skipped without a server)
    grep -q "remote checks run" "$1/Testing/Temporary/LastTest.log"
}

echo "linux-check: $ws -> $out ($(gcc --version 2>/dev/null | head -1); $(clang --version 2>/dev/null | head -1))"
for cc in $ccs; do
    for mode in $modes; do
        tag=$cc-$mode
        b=$out/$tag
        case $mode in
            plain) bt="-DCMAKE_BUILD_TYPE=Release"; pfx="-DNMZP_SANITIZE=OFF"; lsan="-DNMZ_SANITIZE=OFF"
                   ssan="-DNMZS_SANITIZE=OFF" ;;
            san) bt="-DCMAKE_BUILD_TYPE=Debug"; pfx="-DNMZP_SANITIZE=ON"; lsan="-DNMZ_SANITIZE=ON"
                 ssan="-DNMZS_SANITIZE=ON" ;;
            *) echo "linux-check: --mode is plain or san" >&2; exit 2 ;;
        esac
        common="-DCMAKE_C_COMPILER=$cc $bt -DNMZ_WERROR=ON -DNMZP_WERROR=ON"
        local_paths="-DNMZ_LOCAL_PATH=$ws/neuromz -DNMZP_LOCAL_PATH=$ws/neuromz-protocol"
        echo "--- $tag"

        # the protocol
        if build "$tag/protocol" "$ws/neuromz-protocol" "$b/protocol" $common $pfx; then
            test_dir "$tag/protocol" "$b/protocol"
            if [ "$mode" = san ]; then
                step "$tag/protocol: fuzz 2M" "$log/$tag-protocol.fuzz.log" "$b/protocol/fuzz_wire" 2000000 "$(date +%s)"
            fi
        fi

        # the library, plain and with OpenMP
        for omp in OFF ON; do
            n=$tag/library$([ $omp = ON ] && echo -openmp)
            d=$b/library$([ $omp = ON ] && echo -openmp)
            build "$n" "$ws/neuromz" "$d" $common $lsan -DNMZ_OPENMP=$omp && test_dir "$n" "$d"
        done

        # the server, on the local library and protocol
        # (OpenMP on, the programs' default: the fast CPU kernels with their threads)
        if build "$tag/server" "$ws/neuromz-server" "$b/server" $common $ssan -DNMZS_WERROR=ON -DNMZ_OPENMP=ON $local_paths; then
            test_dir "$tag/server" "$b/server"
            if [ -x "$b/protocol/nmz-conformance" ]; then
                step "$tag/conformance" "$log/$tag-conformance.log" conformance "$tag-conformance" \
                    "$b/server/neuromz-server" "$b/protocol/nmz-conformance"
            fi
        fi

        # the program, its smoke test's remote section against that server; in the plain builds also GPT-2's
        # greedy continuations against PyTorch's, when gpt2.nmz (`neuromz import gpt2/`) lies beside the checkouts
        if [ "$mode" = plain ] && [ -f "$ws/gpt2.nmz" ]; then NEUROMZ_GPT2=$ws/gpt2.nmz; export NEUROMZ_GPT2
        else unset NEUROMZ_GPT2; fi
        if build "$tag/cli" "$ws/neuromz-cli" "$b/cli" $common $lsan -DNMZ_CLI_WERROR=ON -DNMZ_OPENMP=ON $local_paths \
            -DNMZ_SERVER="$b/server/neuromz-server"; then
            test_dir "$tag/cli" "$b/cli" &&
                step "$tag/cli: remote section ran" "$log/$tag-cli.remote.log" remote_ran "$b/cli"
        fi
        unset NEUROMZ_GPT2
    done
done

echo
echo "=== linux-check summary"
printf '%s' "$summary"
if [ "$failed" -ne 0 ]; then
    echo "linux-check: $failed step(s) FAILED"
    exit 1
fi
echo "linux-check: everything passed"
