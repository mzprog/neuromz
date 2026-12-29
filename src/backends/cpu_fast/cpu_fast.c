/* cpu_fast.c — the fast CPU kernels.
 *
 * The reference kernels (matmul.c, backend_cpu.c) compute every product as
 * one running float sum per output, in increasing k: easy to follow, the
 * same bits on every machine and thread count, and 15–20 GFLOP/s on one
 * core. A core of a 2016 laptop (i7-7500U) can do ~110 (two 8-wide fused
 * multiply-adds per cycle). What the gap is made of, and what closes it:
 *
 *  1. Memory, not arithmetic. A naive product reads B column by column;
 *     every read misses the cache. So the operands are PACKED: the block of
 *     A that will be used next (MC rows × KC of depth) is copied into
 *     row-panels of MR rows, the block of B (KC × NC) into column-panels of
 *     NR columns, each laid out in exactly the order the inner loop reads
 *     them. Packing costs O(MK + KN); the product is O(MKN), so it pays for
 *     itself once the matrices are more than a few dozen wide. Transposed
 *     and strided operands are just different packing loops: the inner loop
 *     never sees them.
 *  2. Blocking for the caches (Goto & van de Geijn, "Anatomy of
 *     high-performance matrix multiplication", 2008): a KC × NR panel of B
 *     stays in L1 while it meets every MR-row panel of A; an MC × KC block
 *     of A stays in L2; a KC × NC block of B in L3.
 *  3. A register tile. The micro-kernel keeps an MR × NR = 6 × 16 tile of C
 *     in 12 AVX2 registers for the whole KC loop: per k it loads 16 values
 *     of B (2 registers), broadcasts 6 of A and does 12 fused multiply-adds
 *     — 192 flops for 22 floats read, all from L1.
 *  4. Threads (OpenMP) over the tiles of C, once a product is large enough
 *     to pay for waking them (FAST_PAR_FLOPS). Each tile of C is computed by
 *     one thread from the same packed data, so the result does not depend
 *     on the number of threads.
 *
 * What it costs: each c_ij is now a sum of KC-long fused chains, added
 * block after block — not the reference's one float addition per k. The
 * result is deterministic (the same machine and build give the same bits,
 * at any thread count), but not bit-equal to the reference: FMA rounds once
 * where the reference rounds twice. The tolerances are in docs/DESIGN.md and
 * tests/test_cpu_fast.c.
 *
 * The AVX2 micro-kernel is in cpu_fast_avx2.c, compiled for AVX2 and FMA
 * and called only when the CPU has them (checked once, at run time). Every
 * other machine runs the portable micro-kernel below, which the compiler
 * vectorises as it can. */
#include "internal.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <immintrin.h>
#include <intrin.h>
#endif

/* the block sizes: KC × NR floats of B (16 KiB) in L1, MC × KC of A (72 KiB) in L2, KC × NC of B (1 MiB) in L3 */
#define MR NMZ_FAST_MR
#define NR NMZ_FAST_NR
#define KC 256
#define MC 72
#define NC 1024
/* below this many multiply-adds a product stays on one thread: waking a team costs ~10 µs */
#define FAST_PAR_FLOPS (1 << 22)
/* up to this many multiply-adds (B not transposed) a product skips packing */
#define FAST_DIRECT_FLOPS (1 << 21)

/* ------------------------------------------------------- micro-kernels */

/* portable: acc[MR][NR] = Σ_k a[k][i]·b[k][j] over the packed panels, then
 * C = acc (store) or C += acc. The compiler vectorises the j loop. */
static void micro_c(int64_t kc, const float *a, const float *b, float *c, size_t ldc, int store) {
    float acc[MR][NR];
    int i, j;
    int64_t k;
    memset(acc, 0, sizeof acc);
    for (k = 0; k < kc; k++) {
        const float *ak = a + (size_t)k * MR, *bk = b + (size_t)k * NR;
        for (i = 0; i < MR; i++) {
            const float av = ak[i];
            for (j = 0; j < NR; j++) acc[i][j] += av * bk[j];
        }
    }
    for (i = 0; i < MR; i++)
        for (j = 0; j < NR; j++) c[(size_t)i * ldc + j] = store ? acc[i][j] : c[(size_t)i * ldc + j] + acc[i][j];
}

typedef void (*micro_fn)(int64_t kc, const float *a, const float *b, float *c, size_t ldc, int store);
static micro_fn g_micro;
static const char *g_isa = "portable C";

#ifdef NMZ_FAST_AVX2 /* its only caller: an arm64 build (Apple silicon) has no AVX2 kernel to choose */
static int cpu_has_avx2_fma(void) {
    /* the MSVC runtime first: clang-cl defines __clang__ too, but its runtime has no __builtin_cpu_supports */
#if defined(NMZ_FAST_AVX2) && defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    int r[4];
    __cpuid(r, 1);
    if (!(r[2] & (1 << 12)) || !(r[2] & (1 << 27)) || (_xgetbv(0) & 6) != 6) return 0; /* FMA, OSXSAVE, YMM saved */
    __cpuidex(r, 7, 0);
    return (r[1] & (1 << 5)) != 0; /* AVX2 */
#elif defined(NMZ_FAST_AVX2) && (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#else
    return 0;
#endif
}
#endif

/* chosen once; NMZ_FAST_ISA=c forces the portable kernel (tests compare both) */
static micro_fn micro(void) {
    if (!g_micro) {
        const char *force = getenv("NMZ_FAST_ISA");
        micro_fn m = micro_c;
        const char *isa = "portable C";
#ifdef NMZ_FAST_AVX2
        if (!(force && !strcmp(force, "c")) && cpu_has_avx2_fma()) {
            m = nmz__micro_avx2;
            isa = "avx2+fma";
        }
#endif
        (void)force;
        g_isa = isa;
        g_micro = m; /* the same value from every thread that races here */
    }
    return g_micro;
}

const char *nmz_cpu_fast_isa(void) {
    micro();
    return g_isa;
}

/* the element-wise kernels follow the micro-kernel's choice */
const nmz_fast_ops *nmz__fast_ops(void) {
#ifdef NMZ_FAST_AVX2
    if (micro() != micro_c) return &nmz__fast_ops_table_avx2;
#endif
    micro();
    return &nmz__fast_ops_table_c;
}

/* ------------------------------------------------- small, unpacked products */

/* Packing pays for itself when a block is reused by many tiles. In the
 * products of one recurrent step (a batch of 32 rows times a 64 × 256
 * weight) or of a small layer, copying the weight into panels on every call
 * costs about as much as the arithmetic. When B is not transposed its rows
 * are already NR-wide runs of contiguous values, so the micro-kernel can
 * read them in place (row stride ldb) and take A through 6 row pointers
 * (any stride): no packing at all. */
static void micro_direct_c(int64_t kc, const float *const *ar, size_t sk, const float *b, size_t ldb, float *c,
                           size_t ldc, int store) {
    float acc[MR][NR];
    int i, j;
    int64_t k;
    memset(acc, 0, sizeof acc);
    for (k = 0; k < kc; k++) {
        const float *bk = b + (size_t)k * ldb;
        for (i = 0; i < MR; i++) {
            const float av = ar[i][(size_t)k * sk];
            for (j = 0; j < NR; j++) acc[i][j] += av * bk[j];
        }
    }
    for (i = 0; i < MR; i++)
        for (j = 0; j < NR; j++) c[(size_t)i * ldc + j] = store ? acc[i][j] : c[(size_t)i * ldc + j] + acc[i][j];
}

/* C (+)= op(A)·B for B not transposed, by whole NR-column panels; the last
 * columns (fewer than NR) one value at a time */
static void gemm_direct(int ta, int acc, int64_t M, int64_t N, int64_t K, const float *A, int64_t lda, const float *B,
                        int64_t ldb, float *C, int64_t ldc) {
    const size_t sk = ta ? (size_t)lda : 1, si = ta ? 1 : (size_t)lda;
    const int64_t nfull = N / NR * NR;
    int64_t i, j, k, pc;
    for (pc = 0; pc < K; pc += KC) {
        const int64_t kc = K - pc < KC ? K - pc : KC;
        const int store = pc == 0 && !acc;
        for (i = 0; i < M; i += MR) {
            const int m = (int)(M - i < MR ? M - i : MR);
            const float *ar[MR];
            int r;
            for (r = 0; r < MR; r++) ar[r] = A + (size_t)(i + (r < m ? r : m - 1)) * si + (size_t)pc * sk; /* edge rows repeat a row */
            for (j = 0; j < nfull; j += NR) {
                float *c = C + (size_t)i * ldc + j;
                const float *b = B + (size_t)pc * ldb + j;
                if (m == MR) {
#ifdef NMZ_FAST_AVX2
                    if (micro() != micro_c) nmz__micro_avx2_direct(kc, ar, sk, b, (size_t)ldb, c, (size_t)ldc, store);
                    else
#endif
                        micro_direct_c(kc, ar, sk, b, (size_t)ldb, c, (size_t)ldc, store);
                } else { /* the last rows: through a scratch tile */
                    float t[MR * NR];
                    int q;
                    for (r = 0; r < m; r++)
                        for (q = 0; q < NR; q++) t[r * NR + q] = store ? 0.0f : c[(size_t)r * ldc + q];
#ifdef NMZ_FAST_AVX2
                    if (micro() != micro_c) nmz__micro_avx2_direct(kc, ar, sk, b, (size_t)ldb, t, NR, store);
                    else
#endif
                        micro_direct_c(kc, ar, sk, b, (size_t)ldb, t, NR, store);
                    for (r = 0; r < m; r++)
                        for (q = 0; q < NR; q++) c[(size_t)r * ldc + q] = t[r * NR + q];
                }
            }
            for (r = 0; r < m; r++) /* columns past the last whole panel */
                for (j = nfull; j < N; j++) {
                    float sum = 0.0f;
                    for (k = 0; k < kc; k++) sum += ar[r][(size_t)k * sk] * B[(size_t)(pc + k) * ldb + j];
                    C[(size_t)(i + r) * ldc + j] = store ? sum : C[(size_t)(i + r) * ldc + j] + sum;
                }
        }
    }
}

/* ------------------------------------------------------ a few rows of C */

/* Fewer than MR rows: generation's next token (one row through every weight
 * of the model), a prediction of a few samples. The register tile would
 * compute MR rows and keep m, and with B transposed (a tied output layer:
 * logits = x·Eᵀ, E of 50,257 × 768 in GPT-2) packing gathered all of B with
 * a stride on every call: the fast kernels generated half as fast as the
 * reference. Here each row of C is computed on its own from B in place:
 * B transposed, one dot product per value (rows of B are contiguous); B not
 * transposed, SKINNY_NB values of a row of C kept in registers while all of
 * K streams past. B is read once per row of A, which is all a product this
 * thin can do, and the columns are split over the threads in fixed chunks
 * (each value is computed the same way at any thread count). */
#define SKINNY_NB 64
/* these products are bound by memory, not arithmetic, and a generation step is a run of dozens of them, each with
 * its own fork and barrier: a thread takes 2^20 multiply-adds at least (4 MiB of B), so that its share outlasts the
 * wait for a thread the system scheduled late. With 2^18 a 512-wide model's every product of a step woke the whole
 * team; beside other busy programs each barrier then waited for a descheduled thread, and generation on a 4-core
 * laptop ran at 50 s per 100 characters instead of 3 (2.2.0) */
#define FAST_SKINNY_PAR (1 << 20)

static void row_nt_c(int64_t K, const float *a, const float *b, size_t ldb, int64_t n, float *c, int store) {
    float acc[SKINNY_NB];
    int64_t j, k;
    for (j = 0; j < n; j++) acc[j] = 0.0f;
    for (k = 0; k < K; k++) {
        const float av = a[k], *bk = b + (size_t)k * ldb;
        for (j = 0; j < n; j++) acc[j] += av * bk[j];
    }
    for (j = 0; j < n; j++) c[j] = store ? acc[j] : c[j] + acc[j];
}

static void row_t_c(int64_t K, const float *a, const float *b, size_t ldb, int64_t n, float *c, int store) {
    int64_t j, k;
    int l;
    for (j = 0; j < n; j++) {
        const float *bj = b + (size_t)j * ldb;
        float s[8], r;
        for (l = 0; l < 8; l++) s[l] = 0.0f;
        for (k = 0; k + 8 <= K; k += 8) /* 8 partial sums: the compiler can keep them in one vector */
            for (l = 0; l < 8; l++) s[l] += a[k + l] * bj[k + l];
        r = ((s[0] + s[4]) + (s[2] + s[6])) + ((s[1] + s[5]) + (s[3] + s[7]));
        for (; k < K; k++) r += a[k] * bj[k];
        c[j] = store ? r : c[j] + r;
    }
}

/* ------------------------------------------------------------- packing */

/* A(i, k) of op(A): rows [i0, i0+mc), depth [p0, p0+kc) into MR-row panels:
 * panel r holds, for each k, the MR values A(i0 + r·MR + 0..MR-1, k) (zeros past the edge) */
static void pack_a(int64_t mc, int64_t kc, const float *A, int64_t lda, int ta, int64_t i0, int64_t p0, float *dst) {
    int64_t r, k;
    int i;
    for (r = 0; r < mc; r += MR) {
        const int m = (int)(mc - r < MR ? mc - r : MR);
        float *d = dst + (size_t)r * kc;
        for (k = 0; k < kc; k++, d += MR) {
            for (i = 0; i < m; i++) {
                size_t ii = (size_t)(i0 + r + i), kk = (size_t)(p0 + k);
                d[i] = ta ? A[kk * (size_t)lda + ii] : A[ii * (size_t)lda + kk];
            }
            for (; i < MR; i++) d[i] = 0.0f;
        }
    }
}

/* B(k, j) of op(B): depth [p0, p0+kc), columns [j0, j0+nc) into NR-column panels */
static void pack_b(int64_t kc, int64_t nc, const float *B, int64_t ldb, int tb, int64_t p0, int64_t j0, float *dst) {
    int64_t c, k;
    int j;
    for (c = 0; c < nc; c += NR) {
        const int n = (int)(nc - c < NR ? nc - c : NR);
        float *d = dst + (size_t)c * kc;
        for (k = 0; k < kc; k++, d += NR) {
            size_t kk = (size_t)(p0 + k);
            if (!tb && n == NR) {
                memcpy(d, B + kk * (size_t)ldb + (size_t)(j0 + c), NR * sizeof(float));
                continue;
            }
            for (j = 0; j < n; j++) {
                size_t jj = (size_t)(j0 + c + j);
                d[j] = tb ? B[jj * (size_t)ldb + kk] : B[kk * (size_t)ldb + jj];
            }
            for (; j < NR; j++) d[j] = 0.0f;
        }
    }
}

/* ---------------------------------------------------------- workspaces */

/* Packing buffers come from a small pool and go back after each product, so
 * a training loop allocates nothing once its first batch has run, and a
 * server's short-lived threads leave nothing behind. An op takes all its
 * work space at once (the fused ops their threads' columns and products'
 * packing in one block: nmz__fast_gemm_in), the smallest buffer free that
 * is large enough, else the largest free one, grown: a thread's buffer
 * settles at its largest op's (what a memory plan counts,
 * nmz_net_train_memory). */
typedef struct ws {
    float *a, *b; /* the two parts of p this take asked for */
    float *p;
    size_t cap;
    struct ws *next;
} ws;
static ws *g_free;

static ws *ws_take(size_t na, size_t nb) {
    size_t need = na + nb ? na + nb : 1;
    ws *w = NULL, **at = NULL, **q;
    nmz__lock();
    for (q = &g_free; *q; q = &(*q)->next) { /* the smallest that fits, else the largest */
        ws *e = *q;
        if (!w || (e->cap >= need ? w->cap < need || e->cap < w->cap : w->cap < need && e->cap > w->cap)) {
            w = e;
            at = q;
        }
    }
    if (w) *at = w->next;
    nmz__unlock();
    if (!w && !(w = calloc(1, sizeof *w))) return NULL;
    if (w->cap < need) { /* (the library's memory, counted: a pool's buffers stay) */
        float *p;
        if (nmz__mem_take((need - w->cap) * sizeof *p)) goto fail;
        if (!(p = realloc(w->p, need * sizeof *p))) {
            nmz__mem_give((need - w->cap) * sizeof *p);
            goto fail;
        }
        w->p = p;
        w->cap = need;
    }
    w->a = w->p;
    w->b = w->p + na;
    return w;
fail:
    nmz__mem_give(w->cap * sizeof(float));
    free(w->p);
    free(w);
    return NULL;
}

static void ws_give(ws *w) {
    nmz__lock();
    w->next = g_free;
    g_free = w;
    nmz__unlock();
}

void nmz__fast_pool_release(void) {
    ws *w;
    nmz__lock();
    w = g_free;
    g_free = NULL;
    nmz__unlock();
    while (w) {
        ws *n = w->next;
        nmz__mem_give(w->cap * sizeof(float));
        free(w->p);
        free(w);
        w = n;
    }
}

/* the pool for the fused ops' buffers: *p gets n floats; the handle goes back with give */
void *nmz__fast_scratch_take(size_t n, float **p) {
    ws *w = ws_take(n ? n : 1, 0);
    *p = w ? w->a : NULL;
    return w;
}

void nmz__fast_scratch_give(void *h) {
    if (h) ws_give((ws *)h);
}

/* -------------------------------------------------------------- the GEMM */

/* the fused epilogue: after the last depth block a tile is
 * final, and still in L1 — the place to add the bias and apply the
 * activation, instead of two more passes over C in memory. z keeps the sum
 * plus bias (the activation's backward needs it), out receives act(z). */
typedef struct epilogue {
    const float *bias; /* [N] or NULL */
    float *out;        /* act(z) [M, ldo], or NULL */
    int64_t ldo;
    nmz_act act;
    float alpha;
} epilogue;

static void epi_apply(const epilogue *e, float *C, int64_t ldc, int64_t i, int64_t j, int64_t m, int64_t n) {
    int64_t r, q;
    for (r = 0; r < m; r++) {
        float *z = C + (size_t)(i + r) * ldc + j;
        if (e->bias)
            for (q = 0; q < n; q++) z[q] += e->bias[j + q];
        if (e->out) nmz__fast_ops()->act_forward(e->act, e->alpha, (size_t)n, z, e->out + (size_t)(i + r) * e->ldo + j);
    }
}

/* one MR × NR tile of C at (i, j): straight into C when it is whole, else
 * through a scratch tile (the edges of C) */
static void tile(micro_fn mk, int64_t kc, const float *ap, const float *bp, float *C, int64_t ldc, int64_t i, int64_t j,
                 int m, int n, int store, const epilogue *e) {
    float *c = C + (size_t)i * ldc + j;
    if (m == MR && n == NR) {
        mk(kc, ap, bp, c, (size_t)ldc, store);
    } else {
        float t[MR * NR];
        int r, q;
        for (r = 0; r < m; r++)
            for (q = 0; q < n; q++) t[r * NR + q] = store ? 0.0f : c[(size_t)r * ldc + q];
        mk(kc, ap, bp, t, NR, store);
        for (r = 0; r < m; r++)
            for (q = 0; q < n; q++) c[(size_t)r * ldc + q] = t[r * NR + q];
    }
    if (e) epi_apply(e, C, ldc, i, j, m, n);
}

static nmz_status gemm_skinny(int ta, int tb, int acc, int64_t M, int64_t N, int64_t K, const float *A, int64_t lda,
                              const float *B, int64_t ldb, float *C, int64_t ldc, const epilogue *e, float *buf) {
    typedef void (*row_fn)(int64_t, const float *, const float *, size_t, int64_t, float *, int);
    row_fn row = tb ? row_t_c : row_nt_c;
    const int64_t tasks = (N + SKINNY_NB - 1) / SKINNY_NB;
    const int store = !acc;
    const float *ar = A;
    size_t sa = (size_t)lda;
    ws *w = NULL;
    int team = 1;
    int64_t t;
#ifdef NMZ_FAST_AVX2
    if (micro() != micro_c) row = tb ? nmz__row_t_avx2 : nmz__row_nt_avx2;
#endif
    if (ta) { /* op(A)'s few rows are columns of A: made contiguous first (M·K values) */
        int64_t r, k;
        float *d;
        if (!buf && !(w = ws_take((size_t)M * (size_t)K, 0)))
            return nmz__fail(NMZ_ERR_NOMEM, "out of memory for the GEMM's packing buffers");
        d = buf ? buf : w->a;
        for (r = 0; r < M; r++)
            for (k = 0; k < K; k++) d[(size_t)r * K + k] = A[(size_t)k * lda + r];
        ar = d;
        sa = (size_t)K;
    }
#ifdef _OPENMP
    {
        const double work = (double)M * N * K;
        team = nmz_threads();
        if (work < (double)FAST_SKINNY_PAR * team) team = (int)(work / FAST_SKINNY_PAR);
        if (team > tasks) team = (int)tasks; /* (fewer tasks than threads: an int) */
        if (team < 1) team = 1;
    }
#pragma omp parallel for schedule(static) num_threads(team) if (team > 1)
#endif
    for (t = 0; t < tasks; t++) {
        const int64_t j0 = t * SKINNY_NB, n = N - j0 < SKINNY_NB ? N - j0 : SKINNY_NB;
        const float *b = tb ? B + (size_t)j0 * (size_t)ldb : B + j0;
        int64_t r;
        for (r = 0; r < M; r++) row(K, ar + (size_t)r * sa, b, (size_t)ldb, n, C + (size_t)r * ldc + j0, store);
        if (e) epi_apply(e, C, ldc, 0, j0, M, n); /* these values are final, and still in cache */
    }
    (void)team;
    if (w) ws_give(w);
    return NMZ_OK;
}

/* buf: the caller's buffer of nmz__fast_gemm_scratch floats, or NULL: from the pool */
static nmz_status gemm_ex(unsigned flags, int64_t M, int64_t N, int64_t K, const float *A, int64_t lda, const float *B,
                          int64_t ldb, float *C, int64_t ldc, const epilogue *epi, float *buf) {
    const int ta = (flags & NMZ_MM_TRANS_A) != 0, tb = (flags & NMZ_MM_TRANS_B) != 0;
    const int acc = (flags & NMZ_MM_ACCUMULATE) != 0;
    micro_fn mk = micro();
    size_t mpad, kc0, npad0;
    ws *w, own;
    if (M < 0 || N < 0 || K < 0 || (ta && tb)) return nmz__fail(NMZ_ERR_ARG, "gemm: bad sizes or flags");
    if (M == 0 || N == 0) return NMZ_OK;
    if (K == 0) {
        int64_t i;
        if (!acc)
            for (i = 0; i < M; i++) memset(C + (size_t)i * ldc, 0, (size_t)N * sizeof *C);
        if (epi) epi_apply(epi, C, ldc, 0, 0, M, N);
        return NMZ_OK;
    }
    /* fewer rows than the register tile: one row of C at a time, B in place (above) */
    if (M < MR) return gemm_skinny(ta, tb, acc, M, N, K, A, lda, B, ldb, C, ldc, epi, buf);
    /* small products with B in place: no packing (above); one thread, as they are too small to share */
    if (!tb && N >= NR && (double)M * N * K <= FAST_DIRECT_FLOPS) {
        gemm_direct(ta, acc, M, N, K, A, lda, B, ldb, C, ldc);
        if (epi) epi_apply(epi, C, ldc, 0, 0, M, N); /* small: C is still in cache */
        return NMZ_OK;
    }
    /* all of op(A)'s rows for one depth block at once: the tiles of C are then independent tasks */
    mpad = ((size_t)M + MR - 1) / MR * MR;
    kc0 = (size_t)(K < KC ? K : KC);
    npad0 = ((size_t)(N < NC ? N : NC) + NR - 1) / NR * NR;
    if (buf) { /* the caller's */
        own.a = buf;
        own.b = buf + mpad * kc0;
        w = &own;
    } else if (!(w = ws_take(mpad * kc0, (size_t)kc0 * npad0))) {
        return nmz__fail(NMZ_ERR_NOMEM, "out of memory for the GEMM's packing buffers");
    }
    {
        /* One parallel region for the whole product (not one per block: each costs barriers), and only as
         * many threads as the product can keep busy: a medium product on a whole team of a 2-core laptop with
         * hyper-threads was slower than on one core. Every thread runs the same loops; the omp for's split the
         * packing and the tiles, and their implicit barriers order the phases. */
        const double work = (double)M * N * K;
        int team = 1;
#ifdef _OPENMP
        team = nmz_threads();
        if (work < (double)FAST_PAR_FLOPS * team) team = (int)(work / FAST_PAR_FLOPS);
        if (team < 1) team = 1;
#endif
        (void)work;
        (void)team;
#ifdef _OPENMP
#pragma omp parallel num_threads(team) if (team > 1)
#endif
        {
            int64_t jc2, pc2;
            for (jc2 = 0; jc2 < N; jc2 += NC) {
                const int64_t nc = N - jc2 < NC ? N - jc2 : NC, npan = (nc + NR - 1) / NR;
                for (pc2 = 0; pc2 < K; pc2 += KC) {
                    const int64_t kc = K - pc2 < KC ? K - pc2 : KC, mpan = (M + MR - 1) / MR;
                    const int store = pc2 == 0 && !acc; /* the first block writes C, the others add to it */
                    const int64_t tasks = mpan * npan;
                    int64_t t, r;
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
                    for (r = 0; r < mpan; r++) { /* MR-row panels of A */
                        const int64_t i0 = r * MR, m = M - i0 < MR ? M - i0 : MR;
                        pack_a(m, kc, A, lda, ta, i0, pc2, w->a + (size_t)i0 * (size_t)kc);
                    }
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
                    for (r = 0; r < npan; r++) { /* NR-column panels of B */
                        const int64_t j0 = r * NR, n = nc - j0 < NR ? nc - j0 : NR;
                        pack_b(kc, n, B, ldb, tb, pc2, jc2 + j0, w->b + (size_t)j0 * (size_t)kc);
                    }
                    /* the tiles of C, MC rows of A at a time so that block of A stays in L2; within it the
                     * row panel varies fastest, so neighbouring tasks share a panel of B (in L1) */
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
                    for (t = 0; t < tasks; t++) {
                        const int64_t per_mc = (int64_t)(MC / MR) * npan, blk = t / per_mc, in = t % per_mc;
                        const int64_t left = mpan - blk * (MC / MR);
                        const int64_t rows_here = left < (MC / MR) ? left : (MC / MR);
                        const int64_t rp = blk * (MC / MR) + in % rows_here, cp = in / rows_here;
                        const int64_t i = rp * MR, j = cp * NR;
                        const int m = (int)(M - i < MR ? M - i : MR), n = (int)(nc - j < NR ? nc - j : NR);
                        tile(mk, kc, w->a + (size_t)i * (size_t)kc, w->b + (size_t)j * (size_t)kc, C, ldc, i, jc2 + j,
                             m, n, store, pc2 + kc == K ? epi : NULL); /* the last depth block: the tile is final */
                    }
                }
            }
        }
    }
    if (w != &own) ws_give(w);
    return NMZ_OK;
}

size_t nmz__fast_gemm_scratch(unsigned flags, int64_t M, int64_t N, int64_t K) { /* as gemm_ex takes it */
    const int ta = (flags & NMZ_MM_TRANS_A) != 0, tb = (flags & NMZ_MM_TRANS_B) != 0;
    size_t kc0, npad0;
    if (M <= 0 || N <= 0 || K <= 0) return 0;
    if (M < MR) return ta ? nmz__mul_sat((size_t)M, (size_t)K) : 0;
    if (!tb && N >= NR && (double)M * N * K <= FAST_DIRECT_FLOPS) return 0;
    kc0 = (size_t)(K < KC ? K : KC);
    npad0 = ((size_t)(N < NC ? N : NC) + NR - 1) / NR * NR;
    return nmz__add_sat(nmz__mul_sat(((size_t)M + MR - 1) / MR * MR, kc0), kc0 * npad0);
}

nmz_status nmz__fast_gemm(unsigned flags, int64_t M, int64_t N, int64_t K, const float *A, int64_t lda, const float *B,
                          int64_t ldb, float *C, int64_t ldc) {
    return gemm_ex(flags, M, N, K, A, lda, B, ldb, C, ldc, NULL, NULL);
}

nmz_status nmz__fast_gemm_in(unsigned flags, int64_t M, int64_t N, int64_t K, const float *A, int64_t lda,
                             const float *B, int64_t ldb, float *C, int64_t ldc, float *work) {
    return gemm_ex(flags, M, N, K, A, lda, B, ldb, C, ldc, NULL, work);
}

/* z = x·W + b, and a = act(z) when out is given: a dense layer and the activation after it in one pass */
nmz_status nmz__fast_dense(int64_t rows, int64_t n_in, int64_t units, const float *x, const float *W, const float *b,
                           float *z, nmz_act act, float alpha, float *out) {
    epilogue e;
    e.bias = b;
    e.out = out;
    e.ldo = units;
    e.act = act;
    e.alpha = alpha;
    return gemm_ex(0, rows, units, n_in, x, n_in, W, units, z, units, &e, NULL);
}

nmz_status nmz_matmul_fast(int64_t M, int64_t N, int64_t K, const float *A, const float *B, float *C, unsigned flags) {
    int ta = (flags & NMZ_MM_TRANS_A) != 0, tb = (flags & NMZ_MM_TRANS_B) != 0;
    if (M > 0 && N > 0 && (!C || (K > 0 && (!A || !B)))) return nmz__fail(NMZ_ERR_ARG, "matmul: NULL matrix");
    return nmz__fast_gemm(flags, M, N, K, A, ta ? M : K, B, tb ? K : N, C, N);
}
