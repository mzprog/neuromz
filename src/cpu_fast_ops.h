/* cpu_fast_ops.h — the fast CPU kernels other than the GEMM (DESIGN
 * decision 208), written once and compiled twice: cpu_fast_ops_c.c for any
 * CPU and cpu_fast_ops_avx2.c with -mavx2 -mfma, chosen at run time. FAST(x)
 * names this compilation's copy (x_c, x_avx2).
 *
 * The reference kernels call the C library for every element (exp, tanh,
 * erf, in double) and keep their sums in double. A compiler cannot turn
 * those into vector instructions: a libm call is one value at a time, and
 * without -ffast-math it may not reorder a sum. So, here:
 *
 *  - exp is a branch-free polynomial (fexp below: Cody–Waite range reduction
 *    and the degree-6 polynomial of Cephes' expf, ~1 ulp). tanh, the
 *    logistic function and erf are built from it. Every step is a plain
 *    float operation or a select, so GCC and Clang vectorise the loops that
 *    use them: 4 lanes with SSE2, 8 with AVX2.
 *  - A sum is kept in LANES partial sums (s[l] += x[i + l]), added at the
 *    end: the order is fixed (deterministic), it is no longer the reference
 *    order, and the compiler can map the lanes onto one vector register.
 *  - Every intermediate stays in float: half the memory traffic, twice the
 *    lanes.
 *
 * -ffp-contract=off holds here too (no fused multiply-add is formed behind
 * our back), so the two compilations give the same numbers; only the GEMM's
 * micro-kernel uses FMA explicitly. */

#define LANES 8
/* the scalar helpers are inlined into the loops, or those loops cannot be vectorised */
#if defined(__GNUC__) || defined(__clang__)
#define FINLINE static inline __attribute__((always_inline))
#elif defined(_MSC_VER)
#define FINLINE static __forceinline
#else
#define FINLINE static __inline
#endif

/* e^x for x in [-87.3, 88.3] (clamped), ~1 ulp: x = n·ln2 + r with |r| ≤ ln2/2
 * (ln2 in two parts, so n·ln2 is exact), e^r by a polynomial, then 2^n built
 * directly in the exponent bits */
FINLINE float fexp(float x) {
    float t, n, r, p;
    int32_t bits;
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
        } u; /* the bit pattern of 2^n (a union: a cast the vectoriser sees through) */
        bits = ((int32_t)n + 127) << 23;
        u.i = bits;
        return p * u.f;
    }
}

FINLINE float fsigm(float x) { return 1.0f / (1.0f + fexp(-x)); }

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

/* erf, Abramowitz & Stegun 7.1.26 (absolute error ≤ 1.5e-7) */
FINLINE float ferf(float x) {
    float ax = x < 0.0f ? -x : x, t = 1.0f / (1.0f + 0.3275911f * ax), y;
    y = ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
    y = 1.0f - y * fexp(-ax * ax);
    return x < 0.0f ? -y : y;
}

/* ------------------------------------------------------------ activations */

static void FAST(act_forward)(nmz_act act, float alpha, size_t n, const float *z, float *a) {
    size_t i;
    switch (act) {
    case NMZ_ACT_SIGMOID:
        for (i = 0; i < n; i++) a[i] = fsigm(z[i]);
        break;
    case NMZ_ACT_TANH:
        for (i = 0; i < n; i++) a[i] = ftanh(z[i]);
        break;
    case NMZ_ACT_RELU:
        for (i = 0; i < n; i++) a[i] = z[i] > 0.0f ? z[i] : 0.0f;
        break;
    case NMZ_ACT_LEAKY_RELU:
        for (i = 0; i < n; i++) a[i] = z[i] > 0.0f ? z[i] : alpha * z[i];
        break;
    case NMZ_ACT_GELU: /* z·Φ(z), Φ(z) = ½(1 + erf(z/√2)) */
        for (i = 0; i < n; i++) a[i] = z[i] * 0.5f * (1.0f + ferf(z[i] * 0.70710678f));
        break;
    case NMZ_ACT_GELU_TANH:
        for (i = 0; i < n; i++) {
            float x = z[i];
            a[i] = 0.5f * x * (1.0f + ftanh(0.79788456f * (x + 0.044715f * x * x * x)));
        }
        break;
    default: /* linear (softmax is its own op) */
        if (a != z) memcpy(a, z, n * sizeof *a);
        break;
    }
}

static void FAST(act_backward)(nmz_act act, float alpha, size_t n, const float *z, const float *dy, float *dz) {
    size_t i;
    switch (act) {
    case NMZ_ACT_SIGMOID:
        for (i = 0; i < n; i++) {
            float s = fsigm(z[i]);
            dz[i] = dy[i] * s * (1.0f - s);
        }
        break;
    case NMZ_ACT_TANH:
        for (i = 0; i < n; i++) {
            float t = ftanh(z[i]);
            dz[i] = dy[i] * (1.0f - t * t);
        }
        break;
    case NMZ_ACT_RELU:
        for (i = 0; i < n; i++) dz[i] = z[i] > 0.0f ? dy[i] : 0.0f;
        break;
    case NMZ_ACT_LEAKY_RELU:
        for (i = 0; i < n; i++) dz[i] = z[i] > 0.0f ? dy[i] : alpha * dy[i];
        break;
    case NMZ_ACT_GELU: /* Φ(z) + z·φ(z) */
        for (i = 0; i < n; i++) {
            float x = z[i];
            dz[i] = dy[i] * (0.5f * (1.0f + ferf(x * 0.70710678f)) + x * 0.39894228f * fexp(-0.5f * x * x));
        }
        break;
    case NMZ_ACT_GELU_TANH:
        for (i = 0; i < n; i++) {
            float x = z[i], t = ftanh(0.79788456f * (x + 0.044715f * x * x * x));
            dz[i] = dy[i] * (0.5f * (1.0f + t) + 0.5f * x * (1.0f - t * t) * 0.79788456f * (1.0f + 3.0f * 0.044715f * x * x));
        }
        break;
    default:
        if (dz != dy) memcpy(dz, dy, n * sizeof *dz);
        break;
    }
}

/* -------------------------------------------------------------- LSTM cells */

#define FAT(r, b, j) (r).p[(size_t)(b) * (size_t)(r).ld + (size_t)(j)]

/* The gates in separate passes over each H-wide block of a row: one loop
 * with five exponentials, many pointers and a read-modify-write did not
 * vectorise; each pass below is as simple as an activation's loop, and does. */
static void FAST(lstm_forward)(int B, int H, nmz_rows a, nmz_rows c_prev, nmz_rows c, nmz_rows h) {
    int b, j;
    for (b = 0; b < B; b++) {
        float *restrict ai = &FAT(a, b, 0), *restrict af = ai + H, *restrict ag = af + H, *restrict ao = ag + H;
        const float *restrict cp = &FAT(c_prev, b, 0);
        float *restrict cv = &FAT(c, b, 0), *restrict hv = &FAT(h, b, 0);
        for (j = 0; j < H; j++) ai[j] = fsigm(ai[j]);
        for (j = 0; j < H; j++) af[j] = fsigm(af[j]);
        for (j = 0; j < H; j++) ag[j] = ftanh(ag[j]);
        for (j = 0; j < H; j++) ao[j] = fsigm(ao[j]);
        for (j = 0; j < H; j++) cv[j] = af[j] * cp[j] + ai[j] * ag[j];
        for (j = 0; j < H; j++) hv[j] = ao[j] * ftanh(cv[j]);
    }
}

static void FAST(lstm_backward)(int B, int H, nmz_rows gates, nmz_rows c, nmz_rows c_prev, nmz_rows dy, nmz_rows dh_next,
                                nmz_rows dc_next, nmz_rows da) {
    float tcb[256], dhb[256], dcb[256];
    int b, j, j0;
    for (b = 0; b < B; b++) {
        const float *restrict gi = &FAT(gates, b, 0), *restrict gf = gi + H, *restrict gg = gf + H, *restrict go = gg + H;
        const float *restrict cv = &FAT(c, b, 0), *restrict cp = &FAT(c_prev, b, 0), *restrict y = &FAT(dy, b, 0);
        const float *restrict dhn = &FAT(dh_next, b, 0);
        float *restrict dcn = &FAT(dc_next, b, 0), *restrict di = &FAT(da, b, 0), *restrict df = di + H,
                       *restrict dg = df + H, *restrict dO = dg + H;
        for (j0 = 0; j0 < H; j0 += 256) { /* 256 cells at a time through small buffers */
            const int n = H - j0 < 256 ? H - j0 : 256;
            for (j = 0; j < n; j++) tcb[j] = ftanh(cv[j0 + j]);
            for (j = 0; j < n; j++) dhb[j] = y[j0 + j] + dhn[j0 + j];
            for (j = 0; j < n; j++) dcb[j] = dcn[j0 + j] + dhb[j] * go[j0 + j] * (1.0f - tcb[j] * tcb[j]);
            for (j = 0; j < n; j++) di[j0 + j] = dcb[j] * gg[j0 + j] * gi[j0 + j] * (1.0f - gi[j0 + j]);
            for (j = 0; j < n; j++) df[j0 + j] = dcb[j] * cp[j0 + j] * gf[j0 + j] * (1.0f - gf[j0 + j]);
            for (j = 0; j < n; j++) dg[j0 + j] = dcb[j] * gi[j0 + j] * (1.0f - gg[j0 + j] * gg[j0 + j]);
            for (j = 0; j < n; j++) dO[j0 + j] = dhb[j] * tcb[j] * go[j0 + j] * (1.0f - go[j0 + j]);
            for (j = 0; j < n; j++) dcn[j0 + j] = dcb[j] * gf[j0 + j];
        }
    }
}

/* ---------------------------------------------------------------- LayerNorm */

FINLINE float lane_sum(const float *s) {
    return ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]));
}

static void FAST(layernorm_forward)(size_t rows, int D, float eps, const float *x, const float *g, const float *b, float *y,
                                    float *xhat, float *mean, float *rstd) {
    size_t r;
    int k, l;
    for (r = 0; r < rows; r++) {
        const float *xr = x + r * D;
        float *xh = xhat + r * D, *yr = y + r * D, s[LANES], mu, var, rs;
        for (l = 0; l < LANES; l++) s[l] = 0.0f;
        for (k = 0; k + LANES <= D; k += LANES)
            for (l = 0; l < LANES; l++) s[l] += xr[k + l];
        for (; k < D; k++) s[0] += xr[k];
        mu = lane_sum(s) / (float)D;
        for (l = 0; l < LANES; l++) s[l] = 0.0f;
        for (k = 0; k + LANES <= D; k += LANES)
            for (l = 0; l < LANES; l++) s[l] += (xr[k + l] - mu) * (xr[k + l] - mu);
        for (; k < D; k++) s[0] += (xr[k] - mu) * (xr[k] - mu);
        var = lane_sum(s) / (float)D;
        rs = 1.0f / sqrtf(var + eps);
        mean[r] = mu;
        rstd[r] = rs;
        for (k = 0; k < D; k++) {
            xh[k] = (xr[k] - mu) * rs;
            yr[k] = g[k] * xh[k] + b[k];
        }
    }
}

/* the gain's and bias's gradients summed over rows into float accumulators (the caller adds them in) */
static void FAST(layernorm_backward)(size_t rows, int D, const float *dy, const float *xhat, const float *rstd,
                                     const float *gain, float *dx, float *ag, float *ab) {
    size_t r;
    int k, l;
    for (r = 0; r < rows; r++) {
        const float *g = dy + r * D, *xh = xhat + r * D;
        float s1[LANES], s2[LANES], m1, m2, rs = rstd[r];
        for (l = 0; l < LANES; l++) s1[l] = s2[l] = 0.0f;
        for (k = 0; k + LANES <= D; k += LANES)
            for (l = 0; l < LANES; l++) {
                float d = g[k + l] * gain[k + l];
                s1[l] += d;
                s2[l] += d * xh[k + l];
            }
        for (; k < D; k++) {
            float d = g[k] * gain[k];
            s1[0] += d;
            s2[0] += d * xh[k];
        }
        m1 = lane_sum(s1) / (float)D;
        m2 = lane_sum(s2) / (float)D;
        for (k = 0; k < D; k++) {
            ag[k] += g[k] * xh[k];
            ab[k] += g[k];
        }
        if (dx)
            for (k = 0; k < D; k++) dx[r * D + k] = rs * (g[k] * gain[k] - m1 - xh[k] * m2);
    }
}

/* ---------------------------------------------------------------- attention */

FINLINE float dotf(const float *a, const float *b, int d) {
    float s[LANES];
    int k, l;
    for (l = 0; l < LANES; l++) s[l] = 0.0f;
    for (k = 0; k + LANES <= d; k += LANES)
        for (l = 0; l < LANES; l++) s[l] += a[k + l] * b[k + l];
    for (; k < d; k++) s[0] += a[k] * b[k];
    return lane_sum(s);
}

/* the core for one (row b, head h), as the reference's attend() but in float, with fexp */
/* kvs: the row stride of kv (2E for the separate keys | values; 3E when they are read in place in qkv) */
static void FAST(attend)(int H, int T, int Tk, int Tp, int d, int E, int kvs, const float *qkv, const float *kv, float *Pw,
                         float *cv, int b, int h) {
    const float scale = 1.0f / sqrtf((float)d);
    int t, j, k;
    for (t = 0; t < T; t++) {
        const int last = Tp + t;
        const float *q = qkv + ((size_t)b * T + t) * 3 * E + (size_t)h * d;
        float *p = Pw + (((size_t)b * H + h) * T + t) * Tk, *c = cv + ((size_t)b * T + t) * E + (size_t)h * d;
        float mx = -3.0e38f, sum = 0.0f, inv;
        for (j = 0; j <= last; j++) {
            p[j] = dotf(q, kv + ((size_t)b * Tk + j) * kvs + (size_t)h * d, d) * scale;
            mx = p[j] > mx ? p[j] : mx;
        }
        for (j = 0; j <= last; j++) {
            p[j] = fexp(p[j] - mx);
            sum += p[j];
        }
        inv = 1.0f / sum;
        for (j = 0; j <= last; j++) p[j] *= inv;
        for (j = last + 1; j < Tk; j++) p[j] = 0.0f;
        for (k = 0; k < d; k++) c[k] = 0.0f;
        for (j = 0; j <= last; j++) {
            const float pj = p[j], *v = kv + ((size_t)b * Tk + j) * kvs + E + (size_t)h * d;
            for (k = 0; k < d; k++) c[k] += pj * v[k];
        }
    }
}

static void FAST(attend_back)(int H, int T, int Tk, int Tp, int d, int E, int kvs, const float *qkv, const float *kv,
                              const float *P, const float *dcv, float *dP, float *dqkv, float *dkv, int b, int h) {
    const float scale = 1.0f / sqrtf((float)d);
    int t, j, k;
    for (t = 0; t < T; t++) {
        const int last = Tp + t;
        const float *q = qkv + ((size_t)b * T + t) * 3 * E + (size_t)h * d, *p = P + (((size_t)b * H + h) * T + t) * Tk;
        const float *dc = dcv + ((size_t)b * T + t) * E + (size_t)h * d;
        float *dp = dP + (((size_t)b * H + h) * T + t) * Tk, *dq = dqkv + ((size_t)b * T + t) * 3 * E + (size_t)h * d;
        float dot = 0.0f;
        for (j = 0; j <= last; j++) {
            const float *v = kv + ((size_t)b * Tk + j) * kvs + E + (size_t)h * d;
            float *dv = dkv + ((size_t)b * Tk + j) * kvs + E + (size_t)h * d;
            const float pj = p[j], g = dotf(dc, v, d);
            dot += pj * g;
            dp[j] = g;
            for (k = 0; k < d; k++) dv[k] += pj * dc[k];
        }
        for (j = 0; j <= last; j++) {
            const float *kj = kv + ((size_t)b * Tk + j) * kvs + (size_t)h * d;
            float *dk = dkv + ((size_t)b * Tk + j) * kvs + (size_t)h * d;
            const float ds = p[j] * (dp[j] - dot), g = ds * scale;
            dp[j] = ds;
            for (k = 0; k < d; k++) {
                dq[k] += g * kj[k];
                dk[k] += g * q[k];
            }
        }
        for (j = last + 1; j < Tk; j++) dp[j] = 0.0f;
    }
}

/* -------------------------------------------------- the optimizer, the rest */

static void FAST(adam)(size_t n, float lr, float b1, float b2, float eps, float bc1, float bc2, float decay, float *w,
                       const float *g, float *m, float *v) {
    size_t e;
    const float ib1 = 1.0f - b1, ib2 = 1.0f - b2, rbc1 = 1.0f / bc1, rbc2 = 1.0f / bc2;
    for (e = 0; e < n; e++) {
        const float gi = g[e], mi = b1 * m[e] + ib1 * gi, vi = b2 * v[e] + ib2 * gi * gi;
        m[e] = mi;
        v[e] = vi;
        w[e] -= lr * ((mi * rbc1) / (sqrtf(vi * rbc2) + eps) + decay * w[e]);
    }
}

/* the input normalization over n values of samples of `per` values: groups of `div` values share a statistic */
static void FAST(norm_apply)(size_t n, size_t per, size_t div, int groups, const float *offset, const float *scale, float *x,
                             int grad) {
    size_t s, q, e;
    for (s = 0; s < n; s += per)
        for (q = 0; q < per; q += div) {
            const int gi = (int)(q / div % (size_t)groups);
            const float o = offset[gi], sc = scale[gi];
            float *xp = x + s + q;
            const size_t m = div < per - q ? div : per - q;
            if (grad)
                for (e = 0; e < m; e++) xp[e] *= sc;
            else
                for (e = 0; e < m; e++) xp[e] = (xp[e] - o) * sc;
        }
}

static void FAST(softmax)(size_t rows, int cols, const float *z, float *p) {
    size_t r;
    int k;
    for (r = 0; r < rows; r++) {
        const float *zr = z + r * cols;
        float *pr = p + r * cols, mx = zr[0], sum = 0.0f, inv;
        for (k = 1; k < cols; k++) mx = zr[k] > mx ? zr[k] : mx;
        for (k = 0; k < cols; k++) pr[k] = fexp(zr[k] - mx);
        for (k = 0; k < cols; k++) sum += pr[k];
        inv = 1.0f / sum;
        for (k = 0; k < cols; k++) pr[k] *= inv;
    }
}

const nmz_fast_ops FAST(nmz__fast_ops_table) = {
    FAST(act_forward),       FAST(act_backward), FAST(lstm_forward), FAST(lstm_backward), FAST(layernorm_forward),
    FAST(layernorm_backward), FAST(attend),      FAST(attend_back),  FAST(adam),          FAST(norm_apply),
    FAST(softmax),
};
