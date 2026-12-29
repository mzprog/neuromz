/* png.c — PNG images as C x H x W floats in [0, 1], for image,text data and `generate --image`.
 *
 * The library has no outside dependencies, so the PNG reader is its own: the
 * chunks (IHDR, PLTE, IDAT; the CRCs checked), zlib's deflate (RFC 1951:
 * stored, fixed and dynamic Huffman blocks, decoded as in zlib's puff.c), the
 * five filters and Adam7 interlacing. Every colour type and bit depth of the
 * standard: grey, grey + alpha, RGB, RGBA and palette, 1 to 16 bits.
 *
 * Channels: an alpha channel is dropped (as most image tools do when they make
 * RGB of RGBA); a grey image gives a 3-channel model the same value three
 * times, an RGB image a 1-channel model its luminance 0.299 R + 0.587 G +
 * 0.114 B. A size other than the model's is refused: resizing changes what
 * the image shows, so that is left to the user's tools. */
#include "internal.h"

#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* ------------------------------------------------------------ inflate */

typedef struct bits {
    const unsigned char *in;
    size_t n, at;
    unsigned buf, cnt;
    unsigned char *out;
    size_t out_n, out_at;
} bits;

typedef struct huff {
    short count[16];  /* codes of each length */
    short symbol[320]; /* the symbols, by code */
} huff;

static int need(bits *s, unsigned want, unsigned *v) { /* want bits, LSB first; 0: the data ran out */
    while (s->cnt < want) {
        if (s->at >= s->n) return 0;
        s->buf |= (unsigned)s->in[s->at++] << s->cnt;
        s->cnt += 8;
    }
    *v = s->buf & ((1u << want) - 1u);
    s->buf >>= want;
    s->cnt -= want;
    return 1;
}

static int decode(bits *s, const huff *h) { /* a symbol, or -1 */
    int code = 0, first = 0, index = 0, len;
    unsigned b;
    for (len = 1; len < 16; len++) {
        if (!need(s, 1, &b)) return -1;
        code |= (int)b;
        if (code - h->count[len] < first) return h->symbol[index + (code - first)];
        index += h->count[len];
        first = (first + h->count[len]) << 1;
        code <<= 1;
    }
    return -1;
}

static int build(huff *h, const short *length, int n) { /* 0 ok (an incomplete code is allowed), -1 over-full */
    short offs[16];
    int sym, len, left = 1;
    memset(h->count, 0, sizeof h->count);
    for (sym = 0; sym < n; sym++) h->count[length[sym]]++;
    for (len = 1; len < 16; len++) {
        left = (left << 1) - h->count[len];
        if (left < 0) return -1;
    }
    offs[1] = 0;
    for (len = 1; len < 15; len++) offs[len + 1] = (short)(offs[len] + h->count[len]);
    for (sym = 0; sym < n; sym++)
        if (length[sym]) h->symbol[offs[length[sym]]++] = (short)sym;
    return 0;
}

static int put(bits *s, unsigned char c) {
    if (s->out_at >= s->out_n) return 0;
    s->out[s->out_at++] = c;
    return 1;
}

static int codes(bits *s, const huff *lc, const huff *dc) {
    static const short lbase[29] = {3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
                                    35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
    static const short lext[29] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
    static const short dbase[30] = {1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193,
                                    257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577};
    static const short dext[30] = {0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13};
    for (;;) {
        int sym = decode(s, lc);
        unsigned e;
        size_t len, dist;
        if (sym < 0) return 0;
        if (sym < 256) {
            if (!put(s, (unsigned char)sym)) return 0;
            continue;
        }
        if (sym == 256) return 1;
        if ((sym -= 257) >= 29 || !need(s, (unsigned)lext[sym], &e)) return 0;
        len = (size_t)lbase[sym] + e;
        if ((sym = decode(s, dc)) < 0 || sym >= 30 || !need(s, (unsigned)dext[sym], &e)) return 0;
        dist = (size_t)(unsigned short)dbase[sym] + e;
        if (dist > s->out_at) return 0;
        while (len--)
            if (!put(s, s->out[s->out_at - dist])) return 0;
    }
}

static int dynamic(bits *s) {
    static const short order[19] = {16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};
    short lengths[320];
    unsigned nlen, ndist, ncode, v;
    int i;
    huff lc, dc;
    if (!need(s, 5, &nlen) || !need(s, 5, &ndist) || !need(s, 4, &ncode)) return 0;
    nlen += 257;
    ndist += 1;
    ncode += 4;
    if (nlen > 286 || ndist > 30) return 0;
    memset(lengths, 0, sizeof lengths);
    for (i = 0; i < (int)ncode; i++) {
        if (!need(s, 3, &v)) return 0;
        lengths[order[i]] = (short)v;
    }
    if (build(&lc, lengths, 19)) return 0;
    for (i = 0; i < (int)(nlen + ndist);) {
        int sym = decode(s, &lc), len = 0;
        unsigned rep;
        if (sym < 0) return 0;
        if (sym < 16) {
            lengths[i++] = (short)sym;
            continue;
        }
        if (sym == 16) {
            if (!i || !need(s, 2, &rep)) return 0;
            len = lengths[i - 1];
            rep += 3;
        } else if (!need(s, sym == 17 ? 3 : 7, &rep)) {
            return 0;
        } else {
            rep += sym == 17 ? 3 : 11;
        }
        if (i + (int)rep > (int)(nlen + ndist)) return 0;
        while (rep--) lengths[i++] = (short)len;
    }
    if (!lengths[256] || build(&lc, lengths, (int)nlen) || build(&dc, lengths + nlen, (int)ndist)) return 0;
    return codes(s, &lc, &dc);
}

static int fixed(bits *s) {
    static huff lc, dc;
    static int ready; /* (built once; the same tables every time, so a race only builds them twice) */
    if (!ready) {
        short l[288];
        int i;
        for (i = 0; i < 144; i++) l[i] = 8;
        for (; i < 256; i++) l[i] = 9;
        for (; i < 280; i++) l[i] = 7;
        for (; i < 288; i++) l[i] = 8;
        build(&lc, l, 288);
        for (i = 0; i < 30; i++) l[i] = 5;
        build(&dc, l, 30);
        ready = 1;
    }
    return codes(s, &lc, &dc);
}

/* a zlib stream (RFC 1950) into out, exactly out_n bytes: 1, or 0 when it is damaged or not that long */
static int inflate_zlib(const unsigned char *in, size_t n, unsigned char *out, size_t out_n) {
    bits s;
    unsigned last = 0, type, v;
    if (n < 2 || (in[0] & 15) != 8 || ((unsigned)in[0] << 8 | in[1]) % 31 || (in[1] & 32)) return 0;
    memset(&s, 0, sizeof s);
    s.in = in + 2;
    s.n = n - 2;
    s.out = out;
    s.out_n = out_n;
    while (!last) {
        if (!need(&s, 1, &last) || !need(&s, 2, &type)) return 0;
        if (type == 0) { /* stored: LEN, NLEN, the bytes */
            size_t len;
            s.buf = s.cnt = 0;
            if (s.at + 4 > s.n) return 0;
            len = (size_t)s.in[s.at] | (size_t)s.in[s.at + 1] << 8;
            v = (unsigned)s.in[s.at + 2] | (unsigned)s.in[s.at + 3] << 8;
            if ((len ^ v) != 0xFFFF || (s.at += 4) + len > s.n || s.out_at + len > s.out_n) return 0;
            memcpy(s.out + s.out_at, s.in + s.at, len);
            s.at += len;
            s.out_at += len;
        } else if (type == 1 ? !fixed(&s) : type == 2 ? !dynamic(&s) : 1) {
            return 0;
        }
    }
    return s.out_at == out_n;
}

/* ---------------------------------------------------------------- PNG */

static uint32_t be32(const unsigned char *p) { return (uint32_t)p[0] << 24 | (uint32_t)p[1] << 16 | (uint32_t)p[2] << 8 | p[3]; }

static int paeth(int a, int b, int c) {
    int p = a + b - c, pa = abs(p - a), pb = abs(p - b), pc = abs(p - c);
    return pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
}

/* the rows of one (sub-)image in place: each row is its filter byte, then w·bpp... bytes */
static int unfilter(unsigned char *d, size_t rows, size_t stride, size_t bpp) {
    size_t y, x;
    for (y = 0; y < rows; y++) {
        unsigned char *r = d + y * (stride + 1), f = r[0], *c = r + 1, *p = y ? d + (y - 1) * (stride + 1) + 1 : NULL;
        if (f > 4) return 0;
        for (x = 0; x < stride; x++) {
            int a = x >= bpp ? c[x - bpp] : 0, b = p ? p[x] : 0, cc = p && x >= bpp ? p[x - bpp] : 0;
            c[x] = (unsigned char)(c[x] + (f == 1 ? a : f == 2 ? b : f == 3 ? (a + b) / 2 : f == 4 ? paeth(a, b, cc) : 0));
        }
    }
    return 1;
}

/* sample i of a row (depth 1..16 bits), as a fraction of its largest value; palette entries as their index */
static unsigned sample(const unsigned char *row, size_t i, int depth) {
    if (depth == 16) return (unsigned)row[2 * i] << 8 | row[2 * i + 1];
    if (depth == 8) return row[i];
    return (unsigned)(row[i * (size_t)depth / 8] >> (8 - depth - (int)(i * (size_t)depth % 8))) & ((1u << depth) - 1u);
}

typedef struct png_info {
    uint32_t w, h;
    int depth, type, interlace, ns; /* samples per pixel */
    unsigned char plte[256 * 3];
    int n_plte;
} png_info;

/* pixel (x, y) of a sub-image row into rgb[3] (grey: 3 equal values; alpha dropped) */
static void pixel_rgb(const png_info *pi, const unsigned char *row, size_t x, float rgb[3]) {
    float top = (float)((1u << pi->depth) - 1u);
    int k;
    if (pi->type == 3) {
        unsigned ix = sample(row, x, pi->depth);
        for (k = 0; k < 3; k++) rgb[k] = (int)ix < pi->n_plte ? pi->plte[3 * ix + (unsigned)k] / 255.0f : 0.0f;
        return;
    }
    if (pi->type == 0 || pi->type == 4) { /* grey (+ alpha) */
        rgb[0] = rgb[1] = rgb[2] = (float)sample(row, x * (size_t)pi->ns, pi->depth) / top;
        return;
    }
    for (k = 0; k < 3; k++) rgb[k] = (float)sample(row, x * (size_t)pi->ns + (size_t)k, pi->depth) / top;
}

/* the header, the palette and the compressed data (the IDAT chunks, joined) of a PNG */
static nmz_status png_chunks(const unsigned char *d, size_t n, png_info *pi, unsigned char **raw, size_t *raw_n) {
    size_t at = 8, total = 0;
    int ihdr = 0;
    unsigned char *z = NULL;
    *raw = NULL;
    if (n < 8 || memcmp(d, "\x89PNG\r\n\x1a\n", 8)) return nmz__fail(NMZ_ERR_FORMAT, "not a PNG image (NeuroMZ reads PNG)");
    memset(pi, 0, sizeof *pi);
    while (at + 12 <= n) { /* length, type, data, CRC */
        uint32_t len = be32(d + at);
        const unsigned char *type = d + at + 4, *body = d + at + 8;
        if (len > n - at - 12) break;
        if (nmz__crc32(0, type, (size_t)len + 4) != be32(body + len)) {
            free(z);
            return nmz__fail(NMZ_ERR_FORMAT, "a damaged PNG (the CRC of its %.4s chunk)", (const char *)type);
        }
        if (!memcmp(type, "IHDR", 4) && len >= 13) {
            pi->w = be32(body);
            pi->h = be32(body + 4);
            pi->depth = body[8];
            pi->type = body[9];
            pi->interlace = body[12];
            ihdr = 1;
        } else if (!memcmp(type, "PLTE", 4)) {
            pi->n_plte = (int)(len / 3 > 256 ? 256 : len / 3); /* (a palette has at most 256 entries: PNG's) */
            memcpy(pi->plte, body, (size_t)pi->n_plte * 3);
        } else if (!memcmp(type, "IDAT", 4)) {
            unsigned char *z2 = realloc(z, total + len + 1);
            if (!z2) {
                free(z);
                return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
            }
            z = z2;
            memcpy(z + total, body, len);
            total += len;
        } else if (!memcmp(type, "IEND", 4)) {
            break;
        }
        at += (size_t)len + 12;
    }
    if (!ihdr || !total || !pi->w || !pi->h || pi->w > 0x7fffffffu || pi->h > 0x7fffffffu) { /* (PNG's 2^31 - 1) */
        free(z);
        return nmz__fail(NMZ_ERR_FORMAT, "a damaged PNG (%s)", !ihdr ? "no header" : !total ? "no image data" : "its size");
    }
    pi->ns = pi->type == 0 || pi->type == 3 ? 1 : pi->type == 4 ? 2 : pi->type == 2 ? 3 : pi->type == 6 ? 4 : 0;
    if (!pi->ns || pi->interlace > 1 || (pi->type == 3 ? pi->depth > 8 : pi->type ? pi->depth < 8 : 0) ||
        (pi->depth != 1 && pi->depth != 2 && pi->depth != 4 && pi->depth != 8 && pi->depth != 16)) {
        free(z);
        return nmz__fail(NMZ_ERR_FORMAT, "a PNG of colour type %d and depth %d is not of the standard", pi->type, pi->depth);
    }
    *raw = z;
    *raw_n = total;
    return NMZ_OK;
}

static const int adam7[7][4] = {{0, 0, 8, 8}, {4, 0, 8, 8}, {0, 4, 4, 8}, {2, 0, 4, 4}, {0, 2, 2, 4}, {1, 0, 2, 2}, {0, 1, 1, 2}};

/* one line of n_in values (src[i * ss]) resampled to n_out (dst[o * ds]): a triangle filter as wide as a source
 * pixel, or as an output pixel when it shrinks (every source pixel counts), the weights summing to 1. The same
 * size: the line itself. */
static void resample_line(const float *src, size_t ss, int64_t n_in, float *dst, size_t ds, int64_t n_out) {
    double scale = (double)n_in / (double)n_out, support = scale > 1 ? scale : 1;
    int64_t o, i;
    for (o = 0; o < n_out; o++) {
        double c = ((double)o + 0.5) * scale - 0.5, sum = 0, wsum = 0;
        int64_t lo = (int64_t)ceil(c - support), hi = (int64_t)floor(c + support);
        for (i = lo < 0 ? 0 : lo; i <= hi && i < n_in; i++) {
            double w = 1 - fabs((double)i - c) / support;
            if (w <= 0) continue;
            sum += w * src[(size_t)i * ss];
            wsum += w;
        }
        dst[(size_t)o * ds] = (float)(sum / wsum); /* (the nearest source pixel weighs > 0) */
    }
}

/* img (C x ih x iw) into out (C x H x W): fitted, its aspect ratio kept, centred; the rest is the mean of the
 * image's edge pixels (its background, as a rule). The same size: img itself. */
static nmz_status fit_image(const float *img, int64_t C, int64_t ih, int64_t iw, int64_t H, int64_t W, float *out) {
    double sc = (double)W / (double)iw < (double)H / (double)ih ? (double)W / (double)iw : (double)H / (double)ih;
    int64_t tw = (int64_t)((double)iw * sc + 0.5), th = (int64_t)((double)ih * sc + 0.5), ox, oy, k, x, y;
    float *tmp;
    tw = tw < 1 ? 1 : tw > W ? W : tw;
    th = th < 1 ? 1 : th > H ? H : th;
    ox = (W - tw) / 2;
    oy = (H - th) / 2;
    if (!(tmp = malloc((size_t)tw * (size_t)ih * sizeof *tmp))) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    for (k = 0; k < C; k++) {
        const float *pl = img + (size_t)k * ih * iw;
        float *o = out + (size_t)k * H * W;
        double edge = 0;
        for (x = 0; x < iw; x++) edge += pl[x] + pl[(size_t)(ih - 1) * iw + x];
        for (y = 0; y < ih; y++) edge += pl[(size_t)y * iw] + pl[(size_t)y * iw + iw - 1];
        for (x = 0; x < H * W; x++) o[x] = (float)(edge / (2.0 * (double)(iw + ih)));
        for (y = 0; y < ih; y++) resample_line(pl + (size_t)y * iw, 1, iw, tmp + (size_t)y * tw, 1, tw);
        for (x = 0; x < tw; x++) resample_line(tmp + x, (size_t)tw, ih, o + (size_t)oy * W + ox + x, (size_t)W, th);
    }
    free(tmp);
    return NMZ_OK;
}

nmz_status nmz_image_decode(const void *data, size_t n, int64_t C, int64_t H, int64_t W, int resize, float *out) {
    png_info pi;
    unsigned char *z = NULL, *px = NULL;
    float *img = NULL;
    size_t zn = 0, size = 0, bpp, off, x, y, plane;
    int pass, passes, k;
    nmz_status s;
    if (!data || !out || (C != 1 && C != 3) || H < 1 || W < 1)
        return nmz__fail(NMZ_ERR_ARG, "an image is read for 1 (grey) or 3 (RGB) channels, got %" PRId64, C);
    if ((s = png_chunks(data, n, &pi, &z, &zn)) != NMZ_OK) return s;
    if (((int64_t)pi.w != W || (int64_t)pi.h != H) && !resize) {
        free(z);
        return nmz__fail(NMZ_ERR_FORMAT, "the image is %ux%u (width x height), the model reads %" PRId64 "x%" PRId64 " (--resize fits it)",
                         pi.w, pi.h, W, H);
    }
    bpp = ((size_t)pi.ns * (size_t)pi.depth + 7) / 8;
    passes = pi.interlace ? 7 : 1;
    for (pass = 0; pass < passes; pass++) { /* the filtered bytes of every (sub-)image (saturating: too large) */
        size_t pw = pi.interlace ? (pi.w - (uint32_t)adam7[pass][0] + (uint32_t)adam7[pass][2] - 1) / (uint32_t)adam7[pass][2] : pi.w;
        size_t ph = pi.interlace ? (pi.h - (uint32_t)adam7[pass][1] + (uint32_t)adam7[pass][3] - 1) / (uint32_t)adam7[pass][3] : pi.h;
        if (pw && ph)
            size = nmz__add_sat(size, nmz__mul_sat(ph, nmz__add_sat(nmz__mul_sat(pw, (size_t)pi.ns * (size_t)pi.depth), 7) / 8 + 1));
    }
    plane = nmz__mul_sat((size_t)pi.h, (size_t)pi.w);
    { /* no fixed count of pixels: what the memory holds */
        size_t need = nmz__add_sat(size, nmz__mul_sat(nmz__mul_sat((size_t)C, plane), sizeof *img));
        char *what = nmz__aprintf("a PNG image of %u x %u pixels", pi.w, pi.h);
        s = need == SIZE_MAX ? nmz__fail(NMZ_ERR_NOMEM, "%s is too large to read", what ? what : "a PNG image")
                             : nmz__host_memory_check(need, what ? what : "a PNG image");
        free(what);
        if (s != NMZ_OK) {
            free(z);
            return s;
        }
    }
    if (!(px = malloc(size ? size : 1)) || !(img = malloc((size_t)C * plane * sizeof *img))) {
        free(z);
        free(px);
        return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    }
    if (!inflate_zlib(z, zn, px, size)) {
        free(z);
        free(px);
        free(img);
        return nmz__fail(NMZ_ERR_FORMAT, "a damaged PNG (its compressed data)");
    }
    free(z);
    for (pass = 0, off = 0; pass < passes; pass++) {
        size_t x0 = pi.interlace ? (size_t)adam7[pass][0] : 0, dx = pi.interlace ? (size_t)adam7[pass][2] : 1;
        size_t y0 = pi.interlace ? (size_t)adam7[pass][1] : 0, dy = pi.interlace ? (size_t)adam7[pass][3] : 1;
        size_t pw = pi.w > x0 ? (pi.w - x0 + dx - 1) / dx : 0, ph = pi.h > y0 ? (pi.h - y0 + dy - 1) / dy : 0;
        size_t stride = (pw * (size_t)pi.ns * (size_t)pi.depth + 7) / 8;
        if (!pw || !ph) continue;
        if (!unfilter(px + off, ph, stride, bpp)) {
            free(px);
            free(img);
            return nmz__fail(NMZ_ERR_FORMAT, "a damaged PNG (a row's filter)");
        }
        for (y = 0; y < ph; y++)
            for (x = 0; x < pw; x++) {
                float rgb[3];
                size_t at = (y0 + y * dy) * (size_t)pi.w + x0 + x * dx;
                pixel_rgb(&pi, px + off + y * (stride + 1) + 1, x, rgb);
                if (C == 1)
                    img[at] = 0.299f * rgb[0] + 0.587f * rgb[1] + 0.114f * rgb[2];
                else
                    for (k = 0; k < 3; k++) img[(size_t)k * plane + at] = rgb[k];
            }
        off += ph * (stride + 1);
    }
    free(px);
    s = fit_image(img, C, (int64_t)pi.h, (int64_t)pi.w, H, W, out);
    free(img);
    return s;
}

nmz_status nmz_image_load(const char *path, int64_t C, int64_t H, int64_t W, int resize, float *out) {
    FILE *f;
    unsigned char *b = NULL;
    size_t n = 0, cap = 0, got;
    char *abs;
    nmz_status s;
    if (!path || !out) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    if (!(f = nmz__fopen(path, "rb"))) return nmz__open_fail(path, errno);
    do {
        if (n == cap) {
            unsigned char *b2 = cap > SIZE_MAX / 2 ? NULL : realloc(b, cap = cap ? 2 * cap : 65536);
            if (!b2) {
                free(b);
                fclose(f);
                return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
            }
            b = b2;
        }
        n += got = fread(b + n, 1, cap - n, f);
    } while (got);
    fclose(f);
    s = nmz_image_decode(b, n, C, H, W, resize, out);
    free(b);
    if (s == NMZ_OK) return s;
    abs = nmz__abspath_dup(path); /* (nmz__fail formats its arguments before the old text goes) */
    s = nmz__fail(s, "%s: %s", abs ? abs : path, nmz_last_error());
    free(abs);
    return s;
}

/* ------------------------------------------------------------- writing
 * 8-bit grey or RGB, filter 0 on every row, the zlib stream in stored blocks (no compression: the images a model
 * writes are small, and a stored block needs no encoder) */

static void put32(unsigned char *p, uint32_t v) {
    p[0] = (unsigned char)(v >> 24);
    p[1] = (unsigned char)(v >> 16);
    p[2] = (unsigned char)(v >> 8);
    p[3] = (unsigned char)v;
}

/* the zlib stream goes in IDAT chunks of at most this many bytes (a chunk holds less than 2^31; libpng writes 8 KiB
 * ones): a larger image takes several, any reader joins them */
#define IDAT_MAX ((size_t)1 << 20)

/* a chunk at p: length, type, data (already at p + 8), CRC; returns its whole size */
static size_t chunk(unsigned char *p, const char *type, size_t len) {
    put32(p, (uint32_t)len);
    memcpy(p + 4, type, 4);
    put32(p + 8 + len, nmz__crc32(0, p + 4, len + 4));
    return len + 12;
}

nmz_status nmz_image_encode(const float *px, int64_t C, int64_t H, int64_t W, unsigned char **png, size_t *n) {
    size_t stride, raw_n, blocks, z_n, n_idat, total, at = 8, i, r, k;
    unsigned char *b, *z, *raw;
    uint32_t a1 = 1, a2 = 0;
    int64_t x, y, c;
    if (!px || !png || !n) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    *png = NULL;
    *n = 0;
    if ((C != 1 && C != 3) || H < 1 || W < 1)
        return nmz__fail(NMZ_ERR_ARG, "a PNG is written from 1 or 3 channels (got %" PRId64 "x%" PRId64 "x%" PRId64 ")", C, H, W);
    if (H > 0x7fffffff || W > 0x7fffffff) /* the format's bound: a PNG's sides go to 2^31 - 1 */
        return nmz__fail(NMZ_ERR_ARG, "a PNG's sides are at most 2147483647 pixels (got %" PRId64 " x %" PRId64 ")", W, H);
    stride = nmz__add_sat(nmz__mul_sat((size_t)W, (size_t)C), 1);
    raw_n = nmz__mul_sat(stride, (size_t)H);
    blocks = raw_n / 65535 + 1; /* (a stored block holds at most 65535 bytes: deflate's) */
    z_n = nmz__add_sat(nmz__add_sat(raw_n, nmz__mul_sat(blocks, 5)), 6); /* (its head, the blocks, the Adler-32) */
    n_idat = z_n / IDAT_MAX + 1;
    total = nmz__add_sat(nmz__add_sat(8 + (12 + 13) + 12, z_n), nmz__mul_sat(n_idat, 12));
    if (nmz__add_sat(total, raw_n) == SIZE_MAX)
        return nmz__fail(NMZ_ERR_NOMEM, "an image of %" PRId64 " x %" PRId64 " x %" PRId64 " is too large to write", C, H, W);
    if (!(b = malloc(total + raw_n))) return nmz__fail(NMZ_ERR_NOMEM, "out of memory");
    raw = b + total;
    for (y = 0; y < H; y++) { /* the rows, each after its filter byte 0; values clipped to 0..1 and rounded */
        unsigned char *row = raw + (size_t)y * stride;
        row[0] = 0;
        for (x = 0; x < W; x++)
            for (c = 0; c < C; c++) {
                float v = px[((size_t)c * H + y) * W + x];
                v = v > 0.0f ? (v < 1.0f ? v : 1.0f) : 0.0f; /* (NaN to 0) */
                row[1 + (size_t)x * C + c] = (unsigned char)(v * 255.0f + 0.5f);
            }
    }
    memcpy(b, "\x89PNG\r\n\x1a\n", 8);
    put32(b + at + 8, (uint32_t)W); /* (both at most 2^31 - 1: checked) */
    put32(b + at + 12, (uint32_t)H);
    b[at + 16] = 8;               /* bit depth */
    b[at + 17] = C == 3 ? 2 : 0;  /* RGB or grey */
    b[at + 18] = b[at + 19] = b[at + 20] = 0;
    at += chunk(b + at, "IHDR", 13);
    z = b + at + 8;
    z[0] = 0x78;
    z[1] = 0x01;
    for (i = 0, r = 2; i < raw_n || i == 0; ) { /* stored blocks of at most 65535 bytes */
        size_t m = raw_n - i < 65535 ? raw_n - i : 65535;
        z[r] = i + m == raw_n;
        z[r + 1] = (unsigned char)m;
        z[r + 2] = (unsigned char)(m >> 8);
        z[r + 3] = (unsigned char)~m;
        z[r + 4] = (unsigned char)(~m >> 8);
        memcpy(z + r + 5, raw + i, m);
        r += 5 + m;
        i += m;
        if (i == raw_n) break;
    }
    for (i = 0; i < raw_n; i++) { /* Adler-32 */
        a1 = (a1 + raw[i]) % 65521;
        a2 = (a2 + a1) % 65521;
    }
    put32(z + r, a2 << 16 | a1);
    r += 4;
    /* the stream in chunks of IDAT_MAX bytes: chunk k's bytes moved 12 k on (from the last), its head and CRC in
     * the gaps */
    n_idat = (r + IDAT_MAX - 1) / IDAT_MAX;
    for (k = n_idat; k-- > 1;) {
        size_t len = r - k * IDAT_MAX < IDAT_MAX ? r - k * IDAT_MAX : IDAT_MAX;
        memmove(z + k * IDAT_MAX + 12 * k, z + k * IDAT_MAX, len);
    }
    for (k = 0; k < n_idat; k++) at += chunk(b + at, "IDAT", r - k * IDAT_MAX < IDAT_MAX ? r - k * IDAT_MAX : IDAT_MAX);
    at += chunk(b + at, "IEND", 0);
    *png = b;
    *n = at;
    return NMZ_OK;
}

nmz_status nmz_image_save(const char *path, const float *px, int64_t C, int64_t H, int64_t W) {
    unsigned char *png;
    size_t n;
    char *abs;
    FILE *f;
    nmz_status s;
    int ok;
    if (!path) return nmz__fail(NMZ_ERR_ARG, "NULL argument");
    if ((s = nmz_image_encode(px, C, H, W, &png, &n)) != NMZ_OK) return s;
    if (!(f = nmz__fopen(path, "wb"))) {
        free(png);
        return nmz__open_fail(path, errno);
    }
    ok = fwrite(png, 1, n, f) == n;
    ok &= fclose(f) == 0;
    free(png);
    if (ok) return NMZ_OK;
    abs = nmz__abspath_dup(path);
    s = nmz__fail(NMZ_ERR_IO, "%s: could not write the image", abs ? abs : path);
    free(abs);
    return s;
}
