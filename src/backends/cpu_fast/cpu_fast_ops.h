/* cpu_fast_ops.h — the fast CPU kernels other than the GEMM,
 * written once and compiled twice: cpu_fast_ops_c.c
 * for any CPU and cpu_fast_ops_avx2.c with AVX2, chosen at run time. FAST(x)
 * names this compilation's copy (x_c, x_avx2).
 *
 * The reference kernels call the C library for every element (exp, tanh,
 * erf, in double) and keep their sums in double. Here:
 *
 *  - exp is a branch-free polynomial (fexp below: Cody–Waite range reduction
 *    and the degree-6 polynomial of Cephes' expf, ~1 ulp). tanh, the
 *    logistic function and erf are built from it.
 *  - A sum is kept in LANES partial sums (s[l] += x[i + l]), added at the end
 *    in a fixed order: deterministic, though no longer the reference order.
 *  - Every intermediate stays in float.
 *
 * Vectors are explicit: every kernel works on v8, eight
 * floats, eight elements at a time, and the elements left over one at a time
 * with the scalar helpers. In the AVX2 compilation v8 is a __m256 and its
 * operations are AVX2 intrinsics, so the speed no longer depends on a
 * compiler's vectoriser (MSVC's left the element-wise loops of 208 scalar).
 * In the portable compilation v8 is a struct of eight floats and its
 * operations are loops. Both do the same float operations in the same order:
 * an add is an add, a multiply a multiply (no fused multiply-add here;
 * -ffp-contract=off, and MSVC does not contract intrinsics), a select a
 * select, division and the square root IEEE's. So the two compilations give
 * the same numbers, bit for bit, and so do a vector lane and the scalar tail
 * (tested). Only the GEMM's micro-kernel uses FMA. */

#define LANES 8
/* the scalar helpers are inlined into the loops */
#if defined(__GNUC__) || defined(__clang__)
#define FINLINE static inline __attribute__((always_inline))
#elif defined(_MSC_VER)
#define FINLINE static __forceinline
#else
#define FINLINE static __inline
#endif

/* ------------------------------------------------------------------ v8 */

#if defined(NMZ_FAST_V8_AVX2)
#include <immintrin.h>
typedef __m256 v8;
FINLINE v8 vld(const float *p) { return _mm256_loadu_ps(p); }
FINLINE void vst(float *p, v8 a) { _mm256_storeu_ps(p, a); }
FINLINE v8 vset(float x) { return _mm256_set1_ps(x); }
FINLINE v8 vadd(v8 a, v8 b) { return _mm256_add_ps(a, b); }
FINLINE v8 vsub(v8 a, v8 b) { return _mm256_sub_ps(a, b); }
FINLINE v8 vmul(v8 a, v8 b) { return _mm256_mul_ps(a, b); }
FINLINE v8 vdiv(v8 a, v8 b) { return _mm256_div_ps(a, b); }
FINLINE v8 vsqrt(v8 a) { return _mm256_sqrt_ps(a); }
FINLINE v8 vneg(v8 a) { return _mm256_xor_ps(a, _mm256_set1_ps(-0.0f)); }
/* a < b ? x : y, a > b ? x : y (false for a NaN, as the C comparison) */
FINLINE v8 vsel_lt(v8 a, v8 b, v8 x, v8 y) { return _mm256_blendv_ps(y, x, _mm256_cmp_ps(a, b, _CMP_LT_OQ)); }
FINLINE v8 vsel_gt(v8 a, v8 b, v8 x, v8 y) { return _mm256_blendv_ps(y, x, _mm256_cmp_ps(a, b, _CMP_GT_OQ)); }
/* 2^n for integral n in float (|n| <= 127): the exponent bits built directly */
FINLINE v8 vpow2i(v8 n) {
    __m256i i = _mm256_cvttps_epi32(n);
    i = _mm256_slli_epi32(_mm256_add_epi32(i, _mm256_set1_epi32(127)), 23);
    return _mm256_castsi256_ps(i);
}
#else
typedef struct v8 {
    float f[8];
} v8;
FINLINE v8 vld(const float *p) {
    v8 r;
    int l;
    for (l = 0; l < 8; l++) r.f[l] = p[l];
    return r;
}
FINLINE void vst(float *p, v8 a) {
    int l;
    for (l = 0; l < 8; l++) p[l] = a.f[l];
}
FINLINE v8 vset(float x) {
    v8 r;
    int l;
    for (l = 0; l < 8; l++) r.f[l] = x;
    return r;
}
#define V8_OP(name, expr)                                                                                              \
    FINLINE v8 name(v8 a, v8 b) {                                                                                      \
        v8 r;                                                                                                          \
        int l;                                                                                                         \
        for (l = 0; l < 8; l++) r.f[l] = (expr);                                                                       \
        return r;                                                                                                      \
    }
V8_OP(vadd, a.f[l] + b.f[l])
V8_OP(vsub, a.f[l] - b.f[l])
V8_OP(vmul, a.f[l] * b.f[l])
V8_OP(vdiv, a.f[l] / b.f[l])
#undef V8_OP
FINLINE v8 vsqrt(v8 a) {
    int l;
    for (l = 0; l < 8; l++) a.f[l] = sqrtf(a.f[l]);
    return a;
}
FINLINE v8 vneg(v8 a) {
    int l;
    for (l = 0; l < 8; l++) a.f[l] = -a.f[l];
    return a;
}
FINLINE v8 vsel_lt(v8 a, v8 b, v8 x, v8 y) {
    int l;
    for (l = 0; l < 8; l++) y.f[l] = a.f[l] < b.f[l] ? x.f[l] : y.f[l];
    return y;
}
FINLINE v8 vsel_gt(v8 a, v8 b, v8 x, v8 y) {
    int l;
    for (l = 0; l < 8; l++) y.f[l] = a.f[l] > b.f[l] ? x.f[l] : y.f[l];
    return y;
}
FINLINE v8 vpow2i(v8 n) {
    int l;
    for (l = 0; l < 8; l++) {
        union {
            int32_t i;
            float f;
        } u;
        u.i = ((int32_t)n.f[l] + 127) << 23;
        n.f[l] = u.f;
    }
    return n;
}
#endif

/* ------------------------------------------------- exp, tanh, σ, erf */

/* e^x for x in [-87.3, 88.3] (clamped), ~1 ulp: x = n·ln2 + r with |r| ≤ ln2/2
 * (ln2 in two parts, so n·ln2 is exact), e^r by a polynomial, then 2^n built
 * directly in the exponent bits. fexp8 is the same, eight at a time. */
FINLINE float fexp(float x) {
    float t, n, r, p;
    x = x < -87.3f ? -87.3f : x;
    x = x > 88.3f ? 88.3f : x;
    t = x * 1.44269504088896341f;
    n = (t + 12582912.0f) - 12582912.0f; /* round to nearest: 1.5·2^23 pushes the fraction out */
    r = x - n * 0.693359375f;
    r = r - n * -2.12194440e-4f;
    p = 1.9875691500e-4f;
    p = p * r + 1.3981999507e-3f;
    p = p * r + 8.3334519073e-3f;
    p = p * r + 4.1665795894e-2f;
    p = p * r + 1.6666665459e-1f;
    p = p * r + 5.0000001201e-1f;
    p = p * r * r + r + 1.0f;
    {
        union {
            int32_t i;
            float f;
        } u;
        u.i = ((int32_t)n + 127) << 23;
        return p * u.f;
    }
}

FINLINE v8 fexp8(v8 x) {
    v8 t, n, r, p;
    x = vsel_lt(x, vset(-87.3f), vset(-87.3f), x);
    x = vsel_gt(x, vset(88.3f), vset(88.3f), x);
    t = vmul(x, vset(1.44269504088896341f));
    n = vsub(vadd(t, vset(12582912.0f)), vset(12582912.0f));
    r = vsub(x, vmul(n, vset(0.693359375f)));
    r = vsub(r, vmul(n, vset(-2.12194440e-4f)));
    p = vset(1.9875691500e-4f);
    p = vadd(vmul(p, r), vset(1.3981999507e-3f));
    p = vadd(vmul(p, r), vset(8.3334519073e-3f));
    p = vadd(vmul(p, r), vset(4.1665795894e-2f));
    p = vadd(vmul(p, r), vset(1.6666665459e-1f));
    p = vadd(vmul(p, r), vset(5.0000001201e-1f));
    p = vadd(vadd(vmul(vmul(p, r), r), r), vset(1.0f));
    return vmul(p, vpow2i(n));
}

FINLINE float fsigm(float x) { return 1.0f / (1.0f + fexp(-x)); }
FINLINE v8 fsigm8(v8 x) { return vdiv(vset(1.0f), vadd(vset(1.0f), fexp8(vneg(x)))); }

/* tanh: Cephes' odd polynomial near 0 (where 1 − 2/(e^2x + 1) would cancel),
 * the exponential form beyond; both computed, one selected (no branch) */
FINLINE float ftanh(float x) {
    float ax = x < 0.0f ? -x : x, z = x * x, small, big;
    small = ((((-5.70498872745e-3f * z + 2.06390887954e-2f) * z - 5.37397155531e-2f) * z + 1.33314422036e-1f) * z -
             3.33332819422e-1f) * z * x + x;
    big = 1.0f - 2.0f / (fexp(2.0f * (ax < 9.0f ? ax : 9.0f)) + 1.0f);
    big = x < 0.0f ? -big : big;
    return ax < 0.625f ? small : big;
}

FINLINE v8 ftanh8(v8 x) {
    const v8 zero = vset(0.0f);
    v8 ax = vsel_lt(x, zero, vneg(x), x), z = vmul(x, x), small, big;
    small = vadd(vmul(vset(-5.70498872745e-3f), z), vset(2.06390887954e-2f));
    small = vsub(vmul(small, z), vset(5.37397155531e-2f));
    small = vadd(vmul(small, z), vset(1.33314422036e-1f));
    small = vsub(vmul(small, z), vset(3.33332819422e-1f));
    small = vadd(vmul(vmul(small, z), x), x);
    big = vsub(vset(1.0f),
               vdiv(vset(2.0f), vadd(fexp8(vmul(vset(2.0f), vsel_lt(ax, vset(9.0f), ax, vset(9.0f)))), vset(1.0f))));
    big = vsel_lt(x, zero, vneg(big), big);
    return vsel_lt(ax, vset(0.625f), small, big);
}

/* erf, Abramowitz & Stegun 7.1.26 (absolute error ≤ 1.5e-7) */
FINLINE float ferf(float x) {
    float ax = x < 0.0f ? -x : x, t = 1.0f / (1.0f + 0.3275911f * ax), y;
    y = ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
    y = 1.0f - y * fexp(-ax * ax);
    return x < 0.0f ? -y : y;
}

FINLINE v8 ferf8(v8 x) {
    const v8 zero = vset(0.0f);
    v8 ax = vsel_lt(x, zero, vneg(x), x), t = vdiv(vset(1.0f), vadd(vset(1.0f), vmul(vset(0.3275911f), ax))), y;
    y = vsub(vmul(vset(1.061405429f), t), vset(1.453152027f));
    y = vadd(vmul(y, t), vset(1.421413741f));
    y = vsub(vmul(y, t), vset(0.284496736f));
    y = vadd(vmul(y, t), vset(0.254829592f));
    y = vmul(y, t);
    y = vsub(vset(1.0f), vmul(y, fexp8(vmul(vneg(ax), ax))));
    return vsel_lt(x, zero, vneg(y), y);
}

/* the eight lanes of a sum, added in a fixed order */
FINLINE float lane_sum(const float *s) {
    return ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]));
}

/* ------------------------------------------------------------ activations */

/* the element-wise maps: each a scalar and an eight-lane form of the same arithmetic */
FINLINE float gelu1(float x) { return x * 0.5f * (1.0f + ferf(x * 0.70710678f)); }
FINLINE v8 gelu8(v8 x) { return vmul(vmul(x, vset(0.5f)), vadd(vset(1.0f), ferf8(vmul(x, vset(0.70710678f))))); }
FINLINE float gelut1(float x) { return 0.5f * x * (1.0f + ftanh(0.79788456f * (x + 0.044715f * x * x * x))); }
FINLINE v8 gelut8(v8 x) {
    v8 c = vmul(vmul(vmul(vset(0.044715f), x), x), x);
    return vmul(vmul(vset(0.5f), x), vadd(vset(1.0f), ftanh8(vmul(vset(0.79788456f), vadd(x, c)))));
}

static void FAST(act_forward)(nmz_act act, float alpha, size_t n, const float *z, float *a) {
    size_t i = 0;
    const v8 zero = vset(0.0f), va = vset(alpha);
    switch (act) {
    case NMZ_ACT_SIGMOID:
        for (; i + 8 <= n; i += 8) vst(a + i, fsigm8(vld(z + i)));
        for (; i < n; i++) a[i] = fsigm(z[i]);
        break;
    case NMZ_ACT_TANH:
        for (; i + 8 <= n; i += 8) vst(a + i, ftanh8(vld(z + i)));
        for (; i < n; i++) a[i] = ftanh(z[i]);
        break;
    case NMZ_ACT_RELU:
        for (; i + 8 <= n; i += 8) {
            v8 x = vld(z + i);
            vst(a + i, vsel_gt(x, zero, x, zero));
        }
        for (; i < n; i++) a[i] = z[i] > 0.0f ? z[i] : 0.0f;
        break;
    case NMZ_ACT_LEAKY_RELU:
        for (; i + 8 <= n; i += 8) {
            v8 x = vld(z + i);
            vst(a + i, vsel_gt(x, zero, x, vmul(va, x)));
        }
        for (; i < n; i++) a[i] = z[i] > 0.0f ? z[i] : alpha * z[i];
        break;
    case NMZ_ACT_GELU: /* z·Φ(z), Φ(z) = ½(1 + erf(z/√2)) */
        for (; i + 8 <= n; i += 8) vst(a + i, gelu8(vld(z + i)));
        for (; i < n; i++) a[i] = gelu1(z[i]);
        break;
    case NMZ_ACT_GELU_TANH:
        for (; i + 8 <= n; i += 8) vst(a + i, gelut8(vld(z + i)));
        for (; i < n; i++) a[i] = gelut1(z[i]);
        break;
    default: /* linear (softmax is its own op) */
        if (a != z) memcpy(a, z, n * sizeof *a);
        break;
    }
}

/* the derivatives, dy·f'(z) */
FINLINE float dgelu1(float x, float dy) {
    return dy * (0.5f * (1.0f + ferf(x * 0.70710678f)) + x * 0.39894228f * fexp(-0.5f * x * x));
}
FINLINE v8 dgelu8(v8 x, v8 dy) {
    v8 phi = vmul(vset(0.5f), vadd(vset(1.0f), ferf8(vmul(x, vset(0.70710678f)))));
    v8 dens = vmul(vmul(x, vset(0.39894228f)), fexp8(vmul(vmul(vset(-0.5f), x), x)));
    return vmul(dy, vadd(phi, dens));
}
FINLINE float dgelut1(float x, float dy) {
    float t = ftanh(0.79788456f * (x + 0.044715f * x * x * x));
    return dy * (0.5f * (1.0f + t) + 0.5f * x * (1.0f - t * t) * 0.79788456f * (1.0f + 3.0f * 0.044715f * x * x));
}
FINLINE v8 dgelut8(v8 x, v8 dy) {
    v8 t = ftanh8(vmul(vset(0.79788456f), vadd(x, vmul(vmul(vmul(vset(0.044715f), x), x), x))));
    v8 left = vmul(vset(0.5f), vadd(vset(1.0f), t));
    v8 right = vmul(vmul(vmul(vset(0.5f), x), vsub(vset(1.0f), vmul(t, t))), vset(0.79788456f));
    right = vmul(right, vadd(vset(1.0f), vmul(vmul(vset(3.0f * 0.044715f), x), x)));
    return vmul(dy, vadd(left, right));
}

static void FAST(act_backward)(nmz_act act, float alpha, size_t n, const float *z, const float *dy, float *dz) {
    size_t i = 0;
    const v8 zero = vset(0.0f), one = vset(1.0f), va = vset(alpha);
    switch (act) {
    case NMZ_ACT_SIGMOID:
        for (; i + 8 <= n; i += 8) {
            v8 s = fsigm8(vld(z + i));
            vst(dz + i, vmul(vmul(vld(dy + i), s), vsub(one, s)));
        }
        for (; i < n; i++) {
            float s = fsigm(z[i]);
            dz[i] = dy[i] * s * (1.0f - s);
        }
        break;
    case NMZ_ACT_TANH:
        for (; i + 8 <= n; i += 8) {
            v8 t = ftanh8(vld(z + i));
            vst(dz + i, vmul(vld(dy + i), vsub(one, vmul(t, t))));
        }
        for (; i < n; i++) {
            float t = ftanh(z[i]);
            dz[i] = dy[i] * (1.0f - t * t);
        }
        break;
    case NMZ_ACT_RELU:
        for (; i + 8 <= n; i += 8) vst(dz + i, vsel_gt(vld(z + i), zero, vld(dy + i), zero));
        for (; i < n; i++) dz[i] = z[i] > 0.0f ? dy[i] : 0.0f;
        break;
    case NMZ_ACT_LEAKY_RELU:
        for (; i + 8 <= n; i += 8) {
            v8 g = vld(dy + i);
            vst(dz + i, vsel_gt(vld(z + i), zero, g, vmul(va, g)));
        }
        for (; i < n; i++) dz[i] = z[i] > 0.0f ? dy[i] : alpha * dy[i];
        break;
    case NMZ_ACT_GELU: /* Φ(z) + z·φ(z) */
        for (; i + 8 <= n; i += 8) vst(dz + i, dgelu8(vld(z + i), vld(dy + i)));
        for (; i < n; i++) dz[i] = dgelu1(z[i], dy[i]);
        break;
    case NMZ_ACT_GELU_TANH:
        for (; i + 8 <= n; i += 8) vst(dz + i, dgelut8(vld(z + i), vld(dy + i)));
        for (; i < n; i++) dz[i] = dgelut1(z[i], dy[i]);
        break;
    default:
        if (dz != dy) memcpy(dz, dy, n * sizeof *dz);
        break;
    }
}

/* ----------------------------------------------------- LSTM and GRU cells */

#define FAT(r, b, j) (r).p[(size_t)(b) * (size_t)(r).ld + (size_t)(j)]

/* in place over n values: σ or tanh */
FINLINE void sigm_n(float *p, int64_t n) {
    int64_t j = 0;
    for (; j + 8 <= n; j += 8) vst(p + j, fsigm8(vld(p + j)));
    for (; j < n; j++) p[j] = fsigm(p[j]);
}
FINLINE void tanh_n(float *p, int64_t n) {
    int64_t j = 0;
    for (; j + 8 <= n; j += 8) vst(p + j, ftanh8(vld(p + j)));
    for (; j < n; j++) p[j] = ftanh(p[j]);
}

/* the gates in separate passes over each H-wide block of a row */
static void FAST(lstm_forward)(int64_t B, int64_t H, nmz_rows a, nmz_rows c_prev, nmz_rows c, nmz_rows h) {
    int64_t b, j;
    for (b = 0; b < B; b++) {
        float *ai = &FAT(a, b, 0), *af = ai + H, *ag = af + H, *ao = ag + H;
        const float *cp = &FAT(c_prev, b, 0);
        float *cv = &FAT(c, b, 0), *hv = &FAT(h, b, 0);
        sigm_n(ai, H);
        sigm_n(af, H);
        tanh_n(ag, H);
        sigm_n(ao, H);
        for (j = 0; j + 8 <= H; j += 8) {
            v8 cn = vadd(vmul(vld(af + j), vld(cp + j)), vmul(vld(ai + j), vld(ag + j)));
            vst(cv + j, cn);
            vst(hv + j, vmul(vld(ao + j), ftanh8(cn)));
        }
        for (; j < H; j++) {
            cv[j] = af[j] * cp[j] + ai[j] * ag[j];
            hv[j] = ao[j] * ftanh(cv[j]);
        }
    }
}

static void FAST(lstm_backward)(int64_t B, int64_t H, nmz_rows gates, nmz_rows c, nmz_rows c_prev, nmz_rows dy,
                                nmz_rows dh_next, nmz_rows dc_next, nmz_rows da) {
    const v8 one = vset(1.0f);
    int64_t b, j;
    for (b = 0; b < B; b++) {
        const float *gi = &FAT(gates, b, 0), *gf = gi + H, *gg = gf + H, *go = gg + H;
        const float *cv = &FAT(c, b, 0), *cp = &FAT(c_prev, b, 0), *y = &FAT(dy, b, 0), *dhn = &FAT(dh_next, b, 0);
        float *dcn = &FAT(dc_next, b, 0), *di = &FAT(da, b, 0), *df = di + H, *dg = df + H, *dO = dg + H;
        for (j = 0; j + 8 <= H; j += 8) {
            v8 tc = ftanh8(vld(cv + j)), dh = vadd(vld(y + j), vld(dhn + j)), vi = vld(gi + j), vf = vld(gf + j),
               vg = vld(gg + j), vo = vld(go + j), dc;
            dc = vadd(vld(dcn + j), vmul(vmul(dh, vo), vsub(one, vmul(tc, tc))));
            vst(di + j, vmul(vmul(vmul(dc, vg), vi), vsub(one, vi)));
            vst(df + j, vmul(vmul(vmul(dc, vld(cp + j)), vf), vsub(one, vf)));
            vst(dg + j, vmul(vmul(dc, vi), vsub(one, vmul(vg, vg))));
            vst(dO + j, vmul(vmul(vmul(dh, tc), vo), vsub(one, vo)));
            vst(dcn + j, vmul(dc, vf));
        }
        for (; j < H; j++) {
            const float tc = ftanh(cv[j]), dh = y[j] + dhn[j], dc = dcn[j] + dh * go[j] * (1.0f - tc * tc);
            di[j] = dc * gg[j] * gi[j] * (1.0f - gi[j]);
            df[j] = dc * cp[j] * gf[j] * (1.0f - gf[j]);
            dg[j] = dc * gi[j] * (1.0f - gg[j] * gg[j]);
            dO[j] = dh * tc * go[j] * (1.0f - go[j]);
            dcn[j] = dc * gf[j];
        }
    }
}

/* GRU: z, r = σ; r ⊙ h_prev for the candidate's product; n = tanh; h = z·h_prev + (1 − z)·n */
static void FAST(gru_forward1)(int64_t B, int64_t H, nmz_rows a, nmz_rows h_prev, nmz_rows rh) {
    int64_t b, j;
    for (b = 0; b < B; b++) {
        float *az = &FAT(a, b, 0), *ar = az + H, *o = &FAT(rh, b, 0);
        const float *hp = &FAT(h_prev, b, 0);
        sigm_n(az, H);
        sigm_n(ar, H);
        for (j = 0; j + 8 <= H; j += 8) vst(o + j, vmul(vld(ar + j), vld(hp + j)));
        for (; j < H; j++) o[j] = ar[j] * hp[j];
    }
}

static void FAST(gru_forward2)(int64_t B, int64_t H, nmz_rows a, nmz_rows h_prev, nmz_rows h) {
    const v8 one = vset(1.0f);
    int64_t b, j;
    for (b = 0; b < B; b++) {
        float *az = &FAT(a, b, 0), *an = az + 2 * H, *o = &FAT(h, b, 0);
        const float *hp = &FAT(h_prev, b, 0);
        tanh_n(an, H);
        for (j = 0; j + 8 <= H; j += 8) {
            v8 z = vld(az + j);
            vst(o + j, vadd(vmul(z, vld(hp + j)), vmul(vsub(one, z), vld(an + j))));
        }
        for (; j < H; j++) o[j] = az[j] * hp[j] + (1.0f - az[j]) * an[j];
    }
}

static void FAST(gru_backward1)(int64_t B, int64_t H, nmz_rows gates, nmz_rows h_prev, nmz_rows dy, nmz_rows dh_next,
                                nmz_rows da, nmz_rows direct, nmz_rows rh) {
    const v8 one = vset(1.0f);
    int64_t b, j;
    for (b = 0; b < B; b++) {
        const float *gz = &FAT(gates, b, 0), *gr = gz + H, *gn = gz + 2 * H, *hp = &FAT(h_prev, b, 0);
        const float *y = &FAT(dy, b, 0), *dhn = &FAT(dh_next, b, 0);
        float *dz = &FAT(da, b, 0), *dn = dz + 2 * H, *dir = &FAT(direct, b, 0), *o = &FAT(rh, b, 0);
        for (j = 0; j + 8 <= H; j += 8) {
            v8 z = vld(gz + j), n = vld(gn + j), p = vld(hp + j), dh = vadd(vld(y + j), vld(dhn + j));
            vst(dz + j, vmul(vmul(vmul(dh, vsub(p, n)), z), vsub(one, z)));
            vst(dn + j, vmul(vmul(dh, vsub(one, z)), vsub(one, vmul(n, n))));
            vst(dir + j, vmul(dh, z));
            vst(o + j, vmul(vld(gr + j), p));
        }
        for (; j < H; j++) {
            const float z = gz[j], n = gn[j], p = hp[j], dh = y[j] + dhn[j];
            dz[j] = dh * (p - n) * z * (1.0f - z);
            dn[j] = dh * (1.0f - z) * (1.0f - n * n);
            dir[j] = dh * z;
            o[j] = gr[j] * p;
        }
    }
}

static void FAST(gru_backward2)(int64_t B, int64_t H, nmz_rows gates, nmz_rows h_prev, nmz_rows drh, nmz_rows direct,
                                nmz_rows da, nmz_rows dh_next) {
    const v8 one = vset(1.0f);
    int64_t b, j;
    for (b = 0; b < B; b++) {
        const float *gr = &FAT(gates, b, 0) + H, *hp = &FAT(h_prev, b, 0), *d = &FAT(drh, b, 0), *dir = &FAT(direct, b, 0);
        float *dr = &FAT(da, b, 0) + H, *dhn = &FAT(dh_next, b, 0);
        for (j = 0; j + 8 <= H; j += 8) {
            v8 r = vld(gr + j), dv = vld(d + j);
            vst(dr + j, vmul(vmul(vmul(dv, vld(hp + j)), r), vsub(one, r)));
            vst(dhn + j, vadd(vld(dir + j), vmul(dv, r)));
        }
        for (; j < H; j++) {
            dr[j] = d[j] * hp[j] * gr[j] * (1.0f - gr[j]);
            dhn[j] = dir[j] + d[j] * gr[j];
        }
    }
}

/* ---------------------------------------------------------------- LayerNorm */

/* Σ x over n values, in eight lanes (the leftovers into lane 0), added in order */
FINLINE float sum8(const float *x, int64_t n) {
    float s[8];
    v8 acc = vset(0.0f);
    int64_t k = 0;
    for (; k + 8 <= n; k += 8) acc = vadd(acc, vld(x + k));
    vst(s, acc);
    for (; k < n; k++) s[0] += x[k];
    return lane_sum(s);
}

static void FAST(layernorm_forward)(size_t rows, int64_t D, float eps, const float *x, const float *g, const float *b,
                                    float *y, float *xhat, float *mean, float *rstd) {
    size_t r;
    int64_t k;
    for (r = 0; r < rows; r++) {
        const float *xr = x + r * D;
        float *xh = xhat + r * D, *yr = y + r * D, s[8], mu, var, rs;
        v8 acc = vset(0.0f), vm, vr;
        mu = sum8(xr, D) / (float)D;
        vm = vset(mu);
        for (k = 0; k + 8 <= D; k += 8) {
            v8 d = vsub(vld(xr + k), vm);
            acc = vadd(acc, vmul(d, d));
        }
        vst(s, acc);
        for (; k < D; k++) s[0] += (xr[k] - mu) * (xr[k] - mu);
        var = lane_sum(s) / (float)D;
        rs = 1.0f / sqrtf(var + eps);
        mean[r] = mu;
        rstd[r] = rs;
        vr = vset(rs);
        for (k = 0; k + 8 <= D; k += 8) {
            v8 h = vmul(vsub(vld(xr + k), vm), vr);
            vst(xh + k, h);
            vst(yr + k, vadd(vmul(vld(g + k), h), vld(b + k)));
        }
        for (; k < D; k++) {
            xh[k] = (xr[k] - mu) * rs;
            yr[k] = g[k] * xh[k] + b[k];
        }
    }
}

/* the gain's and bias's gradients summed over rows into float accumulators (the caller adds them in) */
static void FAST(layernorm_backward)(size_t rows, int64_t D, const float *dy, const float *xhat, const float *rstd,
                                     const float *gain, float *dx, float *ag, float *ab) {
    size_t r;
    int64_t k;
    for (r = 0; r < rows; r++) {
        const float *g = dy + r * D, *xh = xhat + r * D;
        float s1[8], s2[8], m1, m2, rs = rstd[r];
        v8 a1 = vset(0.0f), a2 = vset(0.0f), vm1, vm2, vrs;
        for (k = 0; k + 8 <= D; k += 8) {
            v8 d = vmul(vld(g + k), vld(gain + k));
            a1 = vadd(a1, d);
            a2 = vadd(a2, vmul(d, vld(xh + k)));
        }
        vst(s1, a1);
        vst(s2, a2);
        for (; k < D; k++) {
            float d = g[k] * gain[k];
            s1[0] += d;
            s2[0] += d * xh[k];
        }
        m1 = lane_sum(s1) / (float)D;
        m2 = lane_sum(s2) / (float)D;
        for (k = 0; k + 8 <= D; k += 8) {
            vst(ag + k, vadd(vld(ag + k), vmul(vld(g + k), vld(xh + k))));
            vst(ab + k, vadd(vld(ab + k), vld(g + k)));
        }
        for (; k < D; k++) {
            ag[k] += g[k] * xh[k];
            ab[k] += g[k];
        }
        if (dx) {
            float *dxr = dx + r * D;
            vm1 = vset(m1);
            vm2 = vset(m2);
            vrs = vset(rs);
            for (k = 0; k + 8 <= D; k += 8)
                vst(dxr + k, vmul(vrs, vsub(vsub(vmul(vld(g + k), vld(gain + k)), vm1), vmul(vld(xh + k), vm2))));
            for (; k < D; k++) dxr[k] = rs * (g[k] * gain[k] - m1 - xh[k] * m2);
        }
    }
}

/* ---------------------------------------------------------------- attention */

FINLINE float dotf(const float *a, const float *b, int64_t d) {
    float s[8];
    v8 acc = vset(0.0f);
    int64_t k = 0;
    for (; k + 8 <= d; k += 8) acc = vadd(acc, vmul(vld(a + k), vld(b + k)));
    vst(s, acc);
    for (; k < d; k++) s[0] += a[k] * b[k];
    return lane_sum(s);
}

/* y[0..d) += a · x[0..d) */
FINLINE void axpy(float a, const float *x, float *y, int64_t d) {
    const v8 va = vset(a);
    int64_t k = 0;
    for (; k + 8 <= d; k += 8) vst(y + k, vadd(vld(y + k), vmul(va, vld(x + k))));
    for (; k < d; k++) y[k] += a * x[k];
}

/* the core for row b's key | value head kh and its G query heads (nmz_attn_dims), as the reference's but in float,
 * with fexp; each key and value is read once for the G heads */
static void FAST(attend)(const nmz_attn_dims *g, const float *Q, const float *KV, float *P, float *C, int64_t b,
                         int64_t kh) {
    const int64_t H = g->H, G = g->G, T = g->T, Tk = g->Tk, d = g->d, h0 = kh * G;
    const float scale = 1.0f / sqrtf((float)d);
    const float *keys = KV + (size_t)b * Tk * g->kvs + (size_t)kh * d, *vals = keys + g->vo;
    int64_t t, i, j, k;
    for (t = 0; t < T; t++) {
        const int64_t last = nmz_attn_last(g, t);
        const float *q = Q + ((size_t)b * T + t) * g->qs + (size_t)h0 * d;
        float *p0 = P + (((size_t)b * H + h0) * T + t) * Tk, *c = C + ((size_t)b * T + t) * g->cs + (size_t)h0 * d;
        const size_t ps = (size_t)T * Tk; /* from one head's weights to the next's */
        for (j = 0; j <= last; j++) {
            const float *kj = keys + (size_t)j * g->kvs;
            for (i = 0; i < G; i++) p0[i * ps + j] = dotf(q + (size_t)i * d, kj, d) * scale;
        }
        for (i = 0; i < G; i++) {
            float *p = p0 + i * ps, mx = -3.0e38f, sum = 0.0f, inv;
            for (j = 0; j <= last; j++) mx = p[j] > mx ? p[j] : mx;
            {
                const v8 vm = vset(mx);
                for (j = 0; j + 8 <= last + 1; j += 8) vst(p + j, fexp8(vsub(vld(p + j), vm)));
                for (; j <= last; j++) p[j] = fexp(p[j] - mx);
            }
            for (j = 0; j <= last; j++) sum += p[j];
            inv = 1.0f / sum;
            {
                const v8 vi = vset(inv);
                for (j = 0; j + 8 <= last + 1; j += 8) vst(p + j, vmul(vld(p + j), vi));
                for (; j <= last; j++) p[j] *= inv;
            }
            for (j = last + 1; j < Tk; j++) p[j] = 0.0f;
            for (k = 0; k < d; k++) c[(size_t)i * d + k] = 0.0f;
        }
        for (j = 0; j <= last; j++) {
            const float *vj = vals + (size_t)j * g->kvs;
            for (i = 0; i < G; i++) axpy(p0[i * ps + j], vj, c + (size_t)i * d, d);
        }
    }
}

/* backward of the core for row b's key | value head kh and its G query heads, one head after another (the key |
 * value gradients sum theirs in head order); DP NULL: a score row's gradient in row (Tk) */
static void FAST(attend_back)(const nmz_attn_dims *g, const float *Q, const float *KV, const float *P, const float *DC,
                              float *DP, float *DQ, float *DKV, int64_t b, int64_t kh, float *row) {
    const int64_t H = g->H, G = g->G, T = g->T, Tk = g->Tk, d = g->d;
    const float scale = 1.0f / sqrtf((float)d);
    const size_t at_kv = (size_t)b * Tk * g->kvs + (size_t)kh * d;
    const float *keys = KV + at_kv, *vals = keys + g->vo;
    float *dkeys = DKV + at_kv, *dvals = dkeys + g->vo;
    int64_t h, t, j;
    for (h = kh * G; h < (kh + 1) * G; h++)
        for (t = 0; t < T; t++) {
            const int64_t last = nmz_attn_last(g, t);
            const size_t at = (((size_t)b * H + h) * T + t) * Tk;
            const float *q = Q + ((size_t)b * T + t) * g->qs + (size_t)h * d, *p = P + at;
            const float *dc = DC + ((size_t)b * T + t) * g->cs + (size_t)h * d;
            float *dp = DP ? DP + at : row, *dq = DQ + ((size_t)b * T + t) * g->qs + (size_t)h * d;
            float dot = 0.0f;
            for (j = 0; j <= last; j++) {
                const float pj = p[j], gj = dotf(dc, vals + (size_t)j * g->kvs, d);
                dot += pj * gj;
                dp[j] = gj;
                axpy(pj, dc, dvals + (size_t)j * g->kvs, d);
            }
            for (j = 0; j <= last; j++) {
                const float ds = p[j] * (dp[j] - dot), gs = ds * scale;
                dp[j] = ds;
                axpy(gs, keys + (size_t)j * g->kvs, dq, d);
                axpy(gs, q, dkeys + (size_t)j * g->kvs, d);
            }
            for (j = last + 1; DP && j < Tk; j++) dp[j] = 0.0f;
        }
}

/* -------------------------------------------------- the optimizers, the rest */

static void FAST(adam)(size_t n, float lr, float b1, float b2, float eps, float bc1, float bc2, float decay, float *w,
                       const float *g, float *m, float *v) {
    size_t e = 0;
    const float ib1 = 1.0f - b1, ib2 = 1.0f - b2, rbc1 = 1.0f / bc1, rbc2 = 1.0f / bc2;
    const v8 vb1 = vset(b1), vb2 = vset(b2), vib1 = vset(ib1), vib2 = vset(ib2), vr1 = vset(rbc1), vr2 = vset(rbc2),
             veps = vset(eps), vlr = vset(lr), vdec = vset(decay);
    for (; e + 8 <= n; e += 8) {
        const v8 gi = vld(g + e), wi = vld(w + e);
        const v8 mi = vadd(vmul(vb1, vld(m + e)), vmul(vib1, gi)), vi = vadd(vmul(vb2, vld(v + e)), vmul(vmul(vib2, gi), gi));
        vst(m + e, mi);
        vst(v + e, vi);
        vst(w + e, vsub(wi, vmul(vlr, vadd(vdiv(vmul(mi, vr1), vadd(vsqrt(vmul(vi, vr2)), veps)), vmul(vdec, wi)))));
    }
    for (; e < n; e++) {
        const float gi = g[e], mi = b1 * m[e] + ib1 * gi, vi = b2 * v[e] + ib2 * gi * gi;
        m[e] = mi;
        v[e] = vi;
        w[e] -= lr * ((mi * rbc1) / (sqrtf(vi * rbc2) + eps) + decay * w[e]);
    }
}

/* SGD with momentum: v' = μ·v − lr·g (v' = −lr·g on the first step) */
static void FAST(sgd_velocity)(size_t n, float lr, float mu, int fresh, const float *g, const float *v_prev, float *v_out) {
    size_t e = 0;
    const v8 vlr = vset(lr), vmu = vset(mu);
    if (fresh) {
        for (; e + 8 <= n; e += 8) vst(v_out + e, vsub(vset(0.0f), vmul(vlr, vld(g + e))));
        for (; e < n; e++) v_out[e] = 0.0f - lr * g[e];
    } else {
        for (; e + 8 <= n; e += 8) vst(v_out + e, vsub(vmul(vmu, vld(v_prev + e)), vmul(vlr, vld(g + e))));
        for (; e < n; e++) v_out[e] = mu * v_prev[e] - lr * g[e];
    }
}

/* the input normalization over n values of samples of `per` values: groups of `div` values share a statistic */
static void FAST(norm_apply)(size_t n, size_t per, size_t div, int64_t groups, const float *offset, const float *scale,
                             float *x, int grad) {
    size_t s, q, e;
    for (s = 0; s < n; s += per)
        for (q = 0; q < per; q += div) {
            const size_t gi = q / div % (size_t)groups;
            const float o = offset[gi], sc = scale[gi];
            const v8 vo = vset(o), vs = vset(sc);
            float *xp = x + s + q;
            const size_t m = div < per - q ? div : per - q;
            e = 0;
            if (grad) {
                for (; e + 8 <= m; e += 8) vst(xp + e, vmul(vld(xp + e), vs));
                for (; e < m; e++) xp[e] *= sc;
            } else {
                for (; e + 8 <= m; e += 8) vst(xp + e, vmul(vsub(vld(xp + e), vo), vs));
                for (; e < m; e++) xp[e] = (xp[e] - o) * sc;
            }
        }
}

static void FAST(softmax)(size_t rows, int64_t cols, const float *z, float *p) {
    size_t r;
    int64_t k;
    for (r = 0; r < rows; r++) {
        const float *zr = z + r * cols;
        float *pr = p + r * cols, mx = zr[0], sum = 0.0f, inv;
        v8 vm, vi;
        for (k = 1; k < cols; k++) mx = zr[k] > mx ? zr[k] : mx;
        vm = vset(mx);
        for (k = 0; k + 8 <= cols; k += 8) vst(pr + k, fexp8(vsub(vld(zr + k), vm)));
        for (; k < cols; k++) pr[k] = fexp(zr[k] - mx);
        for (k = 0; k < cols; k++) sum += pr[k];
        inv = 1.0f / sum;
        vi = vset(inv);
        for (k = 0; k + 8 <= cols; k += 8) vst(pr + k, vmul(vld(pr + k), vi));
        for (; k < cols; k++) pr[k] *= inv;
    }
}

/* the losses: MSE ½ Σ (y − t)² and cross-entropy −Σ t·log p, averaged over rows; sums in float
 * lanes. kind: 0 MSE, 1 cross-entropy; z (cross-entropy): the logits, else log p from y */
static double FAST(loss_value)(int kind, size_t rows, int64_t cols, const float *y, const float *t, const float *z) {
    double total = 0.0;
    size_t r;
    int64_t k;
    if (kind == 0) {
        const size_t n = rows * (size_t)cols;
        size_t i = 0;
        float s[8];
        v8 acc = vset(0.0f);
        for (; i + 8 <= n; i += 8) {
            v8 e = vsub(vld(y + i), vld(t + i));
            acc = vadd(acc, vmul(vmul(vset(0.5f), e), e));
        }
        vst(s, acc);
        for (; i < n; i++) {
            float e = y[i] - t[i];
            s[0] += 0.5f * e * e;
        }
        total = lane_sum(s);
    } else {
        for (r = 0; r < rows; r++) {
            const float *tr = t + r * (size_t)cols;
            float row = 0.0f;
            if (z) { /* log p_k = z_k − (max + log Σ exp(z − max)) */
                const float *zr = z + r * (size_t)cols;
                float mx = zr[0], lse, sum = 0.0f;
                for (k = 1; k < cols; k++) mx = zr[k] > mx ? zr[k] : mx;
                for (k = 0; k < cols; k++) sum += fexp(zr[k] - mx);
                lse = mx + logf(sum);
                for (k = 0; k < cols; k++)
                    if (tr[k] != 0.0f) row -= tr[k] * (zr[k] - lse);
            } else {
                const float *pr = y + r * (size_t)cols;
                for (k = 0; k < cols; k++)
                    if (tr[k] != 0.0f) row -= tr[k] * logf(pr[k] > 1e-30f ? pr[k] : 1e-30f);
            }
            total += row;
        }
    }
    return total / (double)rows;
}

static void FAST(loss_grad)(int kind, size_t rows, int64_t cols, const float *y, const float *t, float *g) {
    const float inv = (float)(1.0 / (double)rows);
    const v8 vinv = vset(inv);
    size_t r, i;
    int64_t k;
    if (kind == 0) {
        const size_t n = rows * (size_t)cols;
        for (i = 0; i + 8 <= n; i += 8) vst(g + i, vmul(vsub(vld(y + i), vld(t + i)), vinv));
        for (; i < n; i++) g[i] = (y[i] - t[i]) * inv;
    } else {
        for (r = 0; r < rows; r++) {
            const float *pr = y + r * (size_t)cols, *tr = t + r * (size_t)cols;
            float *gr = g + r * (size_t)cols, tsum = sum8(tr, cols);
            const v8 vt = vset(tsum);
            for (k = 0; k + 8 <= cols; k += 8) vst(gr + k, vmul(vsub(vmul(vld(pr + k), vt), vld(tr + k)), vinv));
            for (; k < cols; k++) gr[k] = (pr[k] * tsum - tr[k]) * inv;
        }
    }
}

const nmz_fast_ops FAST(nmz__fast_ops_table) = {
    FAST(act_forward),   FAST(act_backward),  FAST(lstm_forward),  FAST(lstm_backward), FAST(layernorm_forward),
    FAST(layernorm_backward), FAST(attend),   FAST(attend_back),   FAST(adam),          FAST(norm_apply),
    FAST(softmax),       FAST(gru_forward1),  FAST(gru_forward2),  FAST(gru_backward1), FAST(gru_backward2),
    FAST(sgd_velocity),  FAST(loss_value),    FAST(loss_grad),
};
