/* cpu_fast_avx2.c — the fast GEMM's micro-kernel for AVX2 + FMA.
 * This file alone is compiled with -mavx2 -mfma (/arch:AVX2
 * with MSVC); cpu_fast.c calls it only after checking that the CPU has both.
 *
 * It computes one 6 × 16 tile of C from a packed panel of A (6 values per k)
 * and one of B (16 values per k):
 *
 *     for k:   b0 = B[k][0..7]   b1 = B[k][8..15]
 *              for i in 0..5:  a = broadcast(A[k][i])
 *                              c[i][0..7]  += a·b0   (one fused multiply-add)
 *                              c[i][8..15] += a·b1
 *
 * 12 registers hold the tile, 2 hold B, 1 holds the broadcast: 15 of the 16
 * YMM registers, so nothing is spilled to memory in the loop. Each k is 12
 * FMAs (192 flops) for 22 floats read from L1. */
#include "internal.h"

/* MSVC's /arch:AVX2 enables FMA3 too but defines no __FMA__ (only __AVX2__) */
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
#include <immintrin.h>

void nmz__micro_avx2(int64_t kc, const float *a, const float *b, float *c, size_t ldc, int store) {
    __m256 c00 = _mm256_setzero_ps(), c01 = c00, c10 = c00, c11 = c00, c20 = c00, c21 = c00;
    __m256 c30 = c00, c31 = c00, c40 = c00, c41 = c00, c50 = c00, c51 = c00;
    int64_t k;
    for (k = 0; k < kc; k++, a += NMZ_FAST_MR, b += NMZ_FAST_NR) {
        const __m256 b0 = _mm256_loadu_ps(b), b1 = _mm256_loadu_ps(b + 8);
        __m256 av = _mm256_broadcast_ss(a);
        c00 = _mm256_fmadd_ps(av, b0, c00);
        c01 = _mm256_fmadd_ps(av, b1, c01);
        av = _mm256_broadcast_ss(a + 1);
        c10 = _mm256_fmadd_ps(av, b0, c10);
        c11 = _mm256_fmadd_ps(av, b1, c11);
        av = _mm256_broadcast_ss(a + 2);
        c20 = _mm256_fmadd_ps(av, b0, c20);
        c21 = _mm256_fmadd_ps(av, b1, c21);
        av = _mm256_broadcast_ss(a + 3);
        c30 = _mm256_fmadd_ps(av, b0, c30);
        c31 = _mm256_fmadd_ps(av, b1, c31);
        av = _mm256_broadcast_ss(a + 4);
        c40 = _mm256_fmadd_ps(av, b0, c40);
        c41 = _mm256_fmadd_ps(av, b1, c41);
        av = _mm256_broadcast_ss(a + 5);
        c50 = _mm256_fmadd_ps(av, b0, c50);
        c51 = _mm256_fmadd_ps(av, b1, c51);
    }
    /* C = tile, or C += tile (later depth blocks) */
#define ROW(i, x0, x1)                                                                                                 \
    do {                                                                                                               \
        float *ci = c + (size_t)(i) * ldc;                                                                             \
        if (store) {                                                                                                   \
            _mm256_storeu_ps(ci, x0);                                                                                  \
            _mm256_storeu_ps(ci + 8, x1);                                                                              \
        } else {                                                                                                       \
            _mm256_storeu_ps(ci, _mm256_add_ps(_mm256_loadu_ps(ci), x0));                                              \
            _mm256_storeu_ps(ci + 8, _mm256_add_ps(_mm256_loadu_ps(ci + 8), x1));                                      \
        }                                                                                                              \
    } while (0)
    ROW(0, c00, c01);
    ROW(1, c10, c11);
    ROW(2, c20, c21);
    ROW(3, c30, c31);
    ROW(4, c40, c41);
    ROW(5, c50, c51);
#undef ROW
}
/* the same tile from A through 6 row pointers (stride sk along k) and B in
 * place (row stride ldb): the unpacked path of small products */
void nmz__micro_avx2_direct(int64_t kc, const float *const *ar, size_t sk, const float *b, size_t ldb, float *c,
                            size_t ldc, int store) {
    __m256 c00 = _mm256_setzero_ps(), c01 = c00, c10 = c00, c11 = c00, c20 = c00, c21 = c00;
    __m256 c30 = c00, c31 = c00, c40 = c00, c41 = c00, c50 = c00, c51 = c00;
    const float *a0 = ar[0], *a1 = ar[1], *a2 = ar[2], *a3 = ar[3], *a4 = ar[4], *a5 = ar[5];
    size_t k, o = 0;
    for (k = 0; k < (size_t)kc; k++, o += sk, b += ldb) {
        const __m256 b0 = _mm256_loadu_ps(b), b1 = _mm256_loadu_ps(b + 8);
        __m256 av = _mm256_broadcast_ss(a0 + o);
        c00 = _mm256_fmadd_ps(av, b0, c00);
        c01 = _mm256_fmadd_ps(av, b1, c01);
        av = _mm256_broadcast_ss(a1 + o);
        c10 = _mm256_fmadd_ps(av, b0, c10);
        c11 = _mm256_fmadd_ps(av, b1, c11);
        av = _mm256_broadcast_ss(a2 + o);
        c20 = _mm256_fmadd_ps(av, b0, c20);
        c21 = _mm256_fmadd_ps(av, b1, c21);
        av = _mm256_broadcast_ss(a3 + o);
        c30 = _mm256_fmadd_ps(av, b0, c30);
        c31 = _mm256_fmadd_ps(av, b1, c31);
        av = _mm256_broadcast_ss(a4 + o);
        c40 = _mm256_fmadd_ps(av, b0, c40);
        c41 = _mm256_fmadd_ps(av, b1, c41);
        av = _mm256_broadcast_ss(a5 + o);
        c50 = _mm256_fmadd_ps(av, b0, c50);
        c51 = _mm256_fmadd_ps(av, b1, c51);
    }
#define ROW(i, x0, x1)                                                                                                 \
    do {                                                                                                               \
        float *ci = c + (size_t)(i) * ldc;                                                                             \
        if (store) {                                                                                                   \
            _mm256_storeu_ps(ci, x0);                                                                                  \
            _mm256_storeu_ps(ci + 8, x1);                                                                              \
        } else {                                                                                                       \
            _mm256_storeu_ps(ci, _mm256_add_ps(_mm256_loadu_ps(ci), x0));                                              \
            _mm256_storeu_ps(ci + 8, _mm256_add_ps(_mm256_loadu_ps(ci + 8), x1));                                      \
        }                                                                                                              \
    } while (0)
    ROW(0, c00, c01);
    ROW(1, c10, c11);
    ROW(2, c20, c21);
    ROW(3, c30, c31);
    ROW(4, c40, c41);
    ROW(5, c50, c51);
#undef ROW
}

/* One row of C from one row of A with B in place: the products of fewer
 * than 6 rows (generation's single token, a prediction of a few samples),
 * where packing B would cost more than the product. Each value of c is one
 * chain of fused multiply-adds in increasing k, whichever group or thread
 * computes it. */

/* c[0..n) (+)= Σ_k a[k]·B[k][0..n) (B not transposed, row stride ldb): n ≤ 64 values of c in 8 registers over all of K */
void nmz__row_nt_avx2(int64_t K, const float *a, const float *b, size_t ldb, int64_t n, float *c, int store) {
    int64_t k, j = 0;
    if (n == 64) {
        __m256 x0 = _mm256_setzero_ps(), x1 = x0, x2 = x0, x3 = x0, x4 = x0, x5 = x0, x6 = x0, x7 = x0;
        const float *bk = b;
        for (k = 0; k < K; k++, bk += ldb) {
            const __m256 av = _mm256_broadcast_ss(a + k);
            x0 = _mm256_fmadd_ps(av, _mm256_loadu_ps(bk), x0);
            x1 = _mm256_fmadd_ps(av, _mm256_loadu_ps(bk + 8), x1);
            x2 = _mm256_fmadd_ps(av, _mm256_loadu_ps(bk + 16), x2);
            x3 = _mm256_fmadd_ps(av, _mm256_loadu_ps(bk + 24), x3);
            x4 = _mm256_fmadd_ps(av, _mm256_loadu_ps(bk + 32), x4);
            x5 = _mm256_fmadd_ps(av, _mm256_loadu_ps(bk + 40), x5);
            x6 = _mm256_fmadd_ps(av, _mm256_loadu_ps(bk + 48), x6);
            x7 = _mm256_fmadd_ps(av, _mm256_loadu_ps(bk + 56), x7);
        }
#define PUT(q, x) _mm256_storeu_ps(c + 8 * (q), store ? (x) : _mm256_add_ps(_mm256_loadu_ps(c + 8 * (q)), (x)))
        PUT(0, x0);
        PUT(1, x1);
        PUT(2, x2);
        PUT(3, x3);
        PUT(4, x4);
        PUT(5, x5);
        PUT(6, x6);
        PUT(7, x7);
        return;
    }
    for (; j + 8 <= n; j += 8) { /* the last chunk of a row: 8 values at a time */
        __m256 x = _mm256_setzero_ps();
        const float *bk = b + j;
        for (k = 0; k < K; k++, bk += ldb) x = _mm256_fmadd_ps(_mm256_broadcast_ss(a + k), _mm256_loadu_ps(bk), x);
        PUT(0, x);
        c += 8;
    }
#undef PUT
    for (; j < n; j++, c++) { /* and the last few one at a time */
        __m128 x = _mm_setzero_ps();
        const float *bk = b + j;
        for (k = 0; k < K; k++, bk += ldb) x = _mm_fmadd_ss(_mm_load_ss(a + k), _mm_load_ss(bk), x);
        *c = store ? _mm_cvtss_f32(x) : *c + _mm_cvtss_f32(x);
    }
}

/* the 8 lanes added in a fixed order */
static float hsum8(__m256 v) {
    __m128 x = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    x = _mm_add_ps(x, _mm_movehl_ps(x, x));
    x = _mm_add_ss(x, _mm_shuffle_ps(x, x, 1));
    return _mm_cvtss_f32(x);
}

/* c[j] (+)= Σ_k a[k]·B[j][k] for j < n (B transposed: its rows are contiguous, row stride ldb): one dot product per
 * value, 4 at a time so each load of a serves 4 rows of B */
void nmz__row_t_avx2(int64_t K, const float *a, const float *b, size_t ldb, int64_t n, float *c, int store) {
    int64_t j = 0, k;
    for (; j + 4 <= n; j += 4) {
        const float *b0 = b + (size_t)j * ldb, *b1 = b0 + ldb, *b2 = b1 + ldb, *b3 = b2 + ldb;
        __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
        float r0, r1, r2, r3;
        for (k = 0; k + 8 <= K; k += 8) {
            const __m256 av = _mm256_loadu_ps(a + k);
            s0 = _mm256_fmadd_ps(av, _mm256_loadu_ps(b0 + k), s0);
            s1 = _mm256_fmadd_ps(av, _mm256_loadu_ps(b1 + k), s1);
            s2 = _mm256_fmadd_ps(av, _mm256_loadu_ps(b2 + k), s2);
            s3 = _mm256_fmadd_ps(av, _mm256_loadu_ps(b3 + k), s3);
        }
        r0 = hsum8(s0);
        r1 = hsum8(s1);
        r2 = hsum8(s2);
        r3 = hsum8(s3);
        for (; k < K; k++) {
            r0 += a[k] * b0[k];
            r1 += a[k] * b1[k];
            r2 += a[k] * b2[k];
            r3 += a[k] * b3[k];
        }
        c[j] = store ? r0 : c[j] + r0;
        c[j + 1] = store ? r1 : c[j + 1] + r1;
        c[j + 2] = store ? r2 : c[j + 2] + r2;
        c[j + 3] = store ? r3 : c[j + 3] + r3;
    }
    for (; j < n; j++) { /* the same arithmetic, one row of B */
        const float *b0 = b + (size_t)j * ldb;
        __m256 s0 = _mm256_setzero_ps();
        float r0;
        for (k = 0; k + 8 <= K; k += 8) s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + k), _mm256_loadu_ps(b0 + k), s0);
        r0 = hsum8(s0);
        for (; k < K; k++) r0 += a[k] * b0[k];
        c[j] = store ? r0 : c[j] + r0;
    }
}
#else
/* not built for AVX2: never called (cpu_fast.c checks NMZ_FAST_AVX2) */
typedef int nmz__no_avx2_here;
#endif
