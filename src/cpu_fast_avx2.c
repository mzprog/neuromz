/* cpu_fast_avx2.c — the fast GEMM's micro-kernel for AVX2 + FMA (DESIGN
 * decision 208). This file alone is compiled with -mavx2 -mfma (/arch:AVX2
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

void nmz__micro_avx2(int kc, const float *a, const float *b, float *c, size_t ldc, int store) {
    __m256 c00 = _mm256_setzero_ps(), c01 = c00, c10 = c00, c11 = c00, c20 = c00, c21 = c00;
    __m256 c30 = c00, c31 = c00, c40 = c00, c41 = c00, c50 = c00, c51 = c00;
    int k;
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
void nmz__micro_avx2_direct(int kc, const float *const *ar, size_t sk, const float *b, size_t ldb, float *c, size_t ldc,
                            int store) {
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
#else
/* not built for AVX2: never called (cpu_fast.c checks NMZ_FAST_AVX2) */
typedef int nmz__no_avx2_here;
#endif
