/* dequant.c — GGUF's block-quantised tensors to float32 on import.
 * A quantised tensor is a row of blocks; each block holds a
 * scale (and sometimes a minimum) as float16, and small integers. The
 * arithmetic follows ggml's reference dequantisation (ggml-quants.c), in
 * float, in the same order, so the values are those llama.cpp and the gguf
 * Python package compute.
 *
 *   legacy, 32 values a block:  Q4_0 Q4_1 Q5_0 Q5_1 Q8_0 Q8_1
 *   K-quants, 256 a block:      Q2_K Q3_K Q4_K Q5_K Q6_K Q8_K
 *   non-linear 4-bit:           IQ4_NL (32), IQ4_XS (256): 16 fixed levels
 *
 * The other IQ types (IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS,
 * IQ3_S) index lattices of thousands of fixed entries, and TQ1_0, TQ2_0,
 * MXFP4 are other schemes: they are refused by name (weights.c). */
#include "internal.h"
#include "weights.h"

#include <string.h>

enum {
    T_Q4_0 = 2, T_Q4_1 = 3, T_Q5_0 = 6, T_Q5_1 = 7, T_Q8_0 = 8, T_Q8_1 = 9, T_Q2_K = 10, T_Q3_K = 11, T_Q4_K = 12,
    T_Q5_K = 13, T_Q6_K = 14, T_Q8_K = 15, T_IQ4_NL = 20, T_IQ4_XS = 23
};

#define QK_K 256

static const int8_t k_iq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

static float h2f(const unsigned char *p) { return nmz__f16_to_f32((uint16_t)(p[0] | p[1] << 8)); }

int nmz__ggml_block(uint32_t type, int *elems, int *bytes) {
    static const struct {
        uint32_t t;
        int e, b;
    } k[] = {{T_Q4_0, 32, 18}, {T_Q4_1, 32, 20},  {T_Q5_0, 32, 22},  {T_Q5_1, 32, 24},  {T_Q8_0, 32, 34},
             {T_Q8_1, 32, 36}, {T_Q2_K, 256, 84}, {T_Q3_K, 256, 110}, {T_Q4_K, 256, 144}, {T_Q5_K, 256, 176},
             {T_Q6_K, 256, 210}, {T_Q8_K, 256, 292}, {T_IQ4_NL, 32, 18}, {T_IQ4_XS, 256, 136}};
    size_t i;
    for (i = 0; i < sizeof k / sizeof k[0]; i++)
        if (k[i].t == type) {
            *elems = k[i].e;
            *bytes = k[i].b;
            return 1;
        }
    return 0;
}

static void scale_min_k4(int j, const unsigned char *q, unsigned char *d, unsigned char *m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (unsigned char)((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        *m = (unsigned char)((q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4));
    }
}

/* one block of type at b into y (nmz__ggml_block's elems values) */
static void block(uint32_t type, const unsigned char *b, float *y) {
    int j, l;
    switch (type) {
    case T_Q4_0: {
        const float d = h2f(b);
        const unsigned char *qs = b + 2;
        for (j = 0; j < 16; j++) {
            y[j] = (float)((qs[j] & 0x0F) - 8) * d;
            y[j + 16] = (float)((qs[j] >> 4) - 8) * d;
        }
        break;
    }
    case T_Q4_1: {
        const float d = h2f(b), m = h2f(b + 2);
        const unsigned char *qs = b + 4;
        for (j = 0; j < 16; j++) {
            y[j] = (float)(qs[j] & 0x0F) * d + m;
            y[j + 16] = (float)(qs[j] >> 4) * d + m;
        }
        break;
    }
    case T_Q5_0:
    case T_Q5_1: {
        const int one = type == T_Q5_1;
        const float d = h2f(b), m = one ? h2f(b + 2) : 0.0f;
        const unsigned char *qhp = b + (one ? 4 : 2), *qs = qhp + 4;
        const uint32_t qh = (uint32_t)qhp[0] | (uint32_t)qhp[1] << 8 | (uint32_t)qhp[2] << 16 | (uint32_t)qhp[3] << 24;
        for (j = 0; j < 16; j++) {
            const unsigned char xh0 = (unsigned char)(((qh >> j) << 4) & 0x10), xh1 = (unsigned char)((qh >> (j + 12)) & 0x10);
            if (one) {
                y[j] = (float)((qs[j] & 0x0F) | xh0) * d + m;
                y[j + 16] = (float)((qs[j] >> 4) | xh1) * d + m;
            } else {
                y[j] = (float)(((qs[j] & 0x0F) | xh0) - 16) * d;
                y[j + 16] = (float)(((qs[j] >> 4) | xh1) - 16) * d;
            }
        }
        break;
    }
    case T_Q8_0:
    case T_Q8_1: { /* Q8_1: d, then the sum s (not needed), then the values */
        const float d = h2f(b);
        const int8_t *qs = (const int8_t *)(b + (type == T_Q8_1 ? 4 : 2));
        for (j = 0; j < 32; j++) y[j] = (float)qs[j] * d;
        break;
    }
    case T_Q2_K: { /* scales[16], qs[64], d, dmin */
        const unsigned char *sc = b, *q = b + 16;
        const float d = h2f(b + 80), min = h2f(b + 82);
        int is = 0, n;
        for (n = 0; n < QK_K; n += 128) {
            int shift = 0;
            for (j = 0; j < 4; j++) {
                unsigned char s = sc[is++];
                float dl = d * (float)(s & 0xF), ml = min * (float)(s >> 4);
                for (l = 0; l < 16; l++) *y++ = dl * (float)((int8_t)((q[l] >> shift) & 3)) - ml;
                s = sc[is++];
                dl = d * (float)(s & 0xF);
                ml = min * (float)(s >> 4);
                for (l = 0; l < 16; l++) *y++ = dl * (float)((int8_t)((q[l + 16] >> shift) & 3)) - ml;
                shift += 2;
            }
            q += 32;
        }
        break;
    }
    case T_Q3_K: { /* hmask[32], qs[64], scales[12], d */
        const uint32_t kmask1 = 0x03030303, kmask2 = 0x0f0f0f0f;
        const unsigned char *hm = b, *q = b + 32;
        const float d_all = h2f(b + 108);
        uint32_t aux[4], tmp;
        int8_t scales[16];
        unsigned char m = 1;
        int is = 0, n;
        memcpy(aux, b + 96, 12);
        tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
        aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
        memcpy(scales, aux, 16); /* little-endian, as ggml reads them */
        for (n = 0; n < QK_K; n += 128) {
            int shift = 0;
            for (j = 0; j < 4; j++) {
                float dl = d_all * (float)(scales[is++] - 32);
                for (l = 0; l < 16; l++) *y++ = dl * (float)((int8_t)((q[l] >> shift) & 3) - ((hm[l] & m) ? 0 : 4));
                dl = d_all * (float)(scales[is++] - 32);
                for (l = 0; l < 16; l++) *y++ = dl * (float)((int8_t)((q[l + 16] >> shift) & 3) - ((hm[l + 16] & m) ? 0 : 4));
                shift += 2;
                m = (unsigned char)(m << 1);
            }
            q += 32;
        }
        break;
    }
    case T_Q4_K:
    case T_Q5_K: { /* d, dmin, scales[12], (Q5_K: qh[32]), qs[128] */
        const int five = type == T_Q5_K;
        const float d = h2f(b), min = h2f(b + 2);
        const unsigned char *scl = b + 4, *qh = b + 16, *q = b + (five ? 48 : 16);
        unsigned char u1 = 1, u2 = 2;
        int is = 0;
        for (j = 0; j < QK_K; j += 64) {
            unsigned char sc, mm;
            float d1, m1, d2, m2;
            scale_min_k4(is + 0, scl, &sc, &mm);
            d1 = d * (float)sc;
            m1 = min * (float)mm;
            scale_min_k4(is + 1, scl, &sc, &mm);
            d2 = d * (float)sc;
            m2 = min * (float)mm;
            for (l = 0; l < 32; l++) *y++ = d1 * (float)((q[l] & 0xF) + (five && (qh[l] & u1) ? 16 : 0)) - m1;
            for (l = 0; l < 32; l++) *y++ = d2 * (float)((q[l] >> 4) + (five && (qh[l] & u2) ? 16 : 0)) - m2;
            q += 32;
            is += 2;
            u1 = (unsigned char)(u1 << 2);
            u2 = (unsigned char)(u2 << 2);
        }
        break;
    }
    case T_Q6_K: { /* ql[128], qh[64], scales[16] (int8), d */
        const unsigned char *ql = b, *qh = b + 128;
        const int8_t *sc = (const int8_t *)(b + 192);
        const float d = h2f(b + 208);
        int n;
        for (n = 0; n < QK_K; n += 128) {
            for (l = 0; l < 32; l++) {
                const int is = l / 16;
                const int8_t q1 = (int8_t)((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const int8_t q3 = (int8_t)((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                const int8_t q4 = (int8_t)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                y[l + 0] = d * (float)sc[is + 0] * (float)q1;
                y[l + 32] = d * (float)sc[is + 2] * (float)q2;
                y[l + 64] = d * (float)sc[is + 4] * (float)q3;
                y[l + 96] = d * (float)sc[is + 6] * (float)q4;
            }
            y += 128;
            ql += 64;
            qh += 32;
            sc += 8;
        }
        break;
    }
    case T_Q8_K: { /* d (float32), qs[256], bsums[16] (not needed) */
        float d;
        uint32_t u = (uint32_t)b[0] | (uint32_t)b[1] << 8 | (uint32_t)b[2] << 16 | (uint32_t)b[3] << 24;
        const int8_t *qs = (const int8_t *)(b + 4);
        memcpy(&d, &u, 4);
        for (j = 0; j < QK_K; j++) y[j] = d * (float)qs[j];
        break;
    }
    case T_IQ4_NL: {
        const float d = h2f(b);
        const unsigned char *qs = b + 2;
        for (j = 0; j < 16; j++) {
            y[j] = d * (float)k_iq4nl[qs[j] & 0xF];
            y[j + 16] = d * (float)k_iq4nl[qs[j] >> 4];
        }
        break;
    }
    case T_IQ4_XS: { /* d, scales_h (u16), scales_l[4], qs[128] */
        const float d = h2f(b);
        const uint16_t sh = (uint16_t)(b[2] | b[3] << 8);
        const unsigned char *sl = b + 4, *qs = b + 8;
        int ib;
        for (ib = 0; ib < QK_K / 32; ib++) {
            const int ls = ((sl[ib / 2] >> 4 * (ib % 2)) & 0xF) | (((sh >> 2 * ib) & 3) << 4);
            const float dl = d * (float)(ls - 32);
            for (j = 0; j < 16; j++) {
                y[j] = dl * (float)k_iq4nl[qs[j] & 0xF];
                y[j + 16] = dl * (float)k_iq4nl[qs[j] >> 4];
            }
            y += 32;
            qs += 16;
        }
        break;
    }
    default: break;
    }
}

void nmz__dequant(uint32_t type, const unsigned char *src, float *dst, size_t n_blocks) {
    int e = 0, bytes = 0;
    size_t i;
    if (!nmz__ggml_block(type, &e, &bytes)) return;
    for (i = 0; i < n_blocks; i++) block(type, src + i * (size_t)bytes, dst + i * (size_t)e);
}
