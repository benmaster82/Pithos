/* image.c - PNG and JPEG decoding to RGB, and PIL's bicubic resize (see image.h). */
#include "image.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void image_free(Image *im) {
    free(im->rgb);
    im->rgb = NULL;
    im->w = im->h = 0;
}

static int fail(char *err, int errlen, const char *msg) {
    snprintf(err, (size_t)errlen, "%s", msg);
    return 0;
}

/* ================================================================== inflate (RFC 1951) */

typedef struct {
    const uint8_t *p, *end;
    uint32_t bits;
    int nbits;
    uint8_t *out;
    size_t n, cap;
    int bad;
} Inflate;

static int in_bits(Inflate *z, int n) {
    while (z->nbits < n) {
        if (z->p >= z->end) { z->bad = 1; return 0; }
        z->bits |= (uint32_t)*z->p++ << z->nbits;
        z->nbits += 8;
    }
    const int v = (int)(z->bits & ((1u << n) - 1));
    z->bits >>= n;
    z->nbits -= n;
    return v;
}

typedef struct { uint16_t count[16], sym[288]; } Huff;

static void huff_build(Huff *h, const uint8_t *len, int n) {
    uint16_t offs[16];
    memset(h->count, 0, sizeof(h->count));
    for (int i = 0; i < n; i++) h->count[len[i]]++;
    h->count[0] = 0;
    offs[1] = 0;
    for (int i = 1; i < 15; i++) offs[i + 1] = (uint16_t)(offs[i] + h->count[i]);
    for (int i = 0; i < n; i++) if (len[i]) h->sym[offs[len[i]]++] = (uint16_t)i;
}

static int huff_decode(Inflate *z, const Huff *h) {   /* canonical codes, bit by bit (puff.c) */
    int code = 0, first = 0, index = 0;
    for (int len = 1; len < 16; len++) {
        code |= in_bits(z, 1);
        const int count = h->count[len];
        if (code - count < first) return h->sym[index + (code - first)];
        index += count;
        first += count;
        first <<= 1;
        code <<= 1;
        if (z->bad) return -1;
    }
    z->bad = 1;
    return -1;
}

static void out_byte(Inflate *z, uint8_t b) {
    if (z->n == z->cap) {
        z->cap = z->cap ? z->cap * 2 : 1 << 16;
        z->out = (uint8_t *)realloc(z->out, z->cap);
    }
    z->out[z->n++] = b;
}

static int inflate_block(Inflate *z, const Huff *lit, const Huff *dist) {
    static const uint16_t lbase[29] = { 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59,
                                        67, 83, 99, 115, 131, 163, 195, 227, 258 };
    static const uint8_t lext[29] = { 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0 };
    static const uint16_t dbase[30] = { 1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769,
                                        1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577 };
    static const uint8_t dext[30] = { 0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13 };
    for (;;) {
        int s = huff_decode(z, lit);
        if (s < 0 || z->bad) return 0;
        if (s < 256) { out_byte(z, (uint8_t)s); continue; }
        if (s == 256) return 1;
        s -= 257;
        if (s >= 29) return 0;
        const int len = lbase[s] + in_bits(z, lext[s]);
        const int ds = huff_decode(z, dist);
        if (ds < 0 || ds >= 30) return 0;
        const size_t d = (size_t)dbase[ds] + (size_t)in_bits(z, dext[ds]);
        if (d > z->n || z->bad) return 0;
        for (int i = 0; i < len; i++) out_byte(z, z->out[z->n - d]);
    }
}

/* a zlib stream's data; NULL when malformed */
static uint8_t *zlib_inflate(const uint8_t *p, size_t n, size_t *out_n) {
    if (n < 2 || (p[0] & 15) != 8 || ((p[0] << 8) | p[1]) % 31) return NULL;
    Inflate z = { p + 2, p + n, 0, 0, NULL, 0, 0, 0 };
    for (int last = 0; !last;) {
        last = in_bits(&z, 1);
        const int type = in_bits(&z, 2);
        if (z.bad) break;
        if (type == 0) {   /* stored */
            z.bits = 0;
            z.nbits = 0;
            if (z.end - z.p < 4) { z.bad = 1; break; }
            const int len = z.p[0] | z.p[1] << 8;
            z.p += 4;
            if (z.end - z.p < len) { z.bad = 1; break; }
            for (int i = 0; i < len; i++) out_byte(&z, z.p[i]);
            z.p += len;
        } else if (type == 1 || type == 2) {
            Huff lit, dist;
            uint8_t len[320];
            if (type == 1) {   /* the fixed codes */
                for (int i = 0; i < 288; i++) len[i] = i < 144 ? 8 : i < 256 ? 9 : i < 280 ? 7 : 8;
                huff_build(&lit, len, 288);
                for (int i = 0; i < 30; i++) len[i] = 5;
                huff_build(&dist, len, 30);
            } else {
                const int nlen = in_bits(&z, 5) + 257, ndist = in_bits(&z, 5) + 1, ncode = in_bits(&z, 4) + 4;
                static const uint8_t order[19] = { 16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15 };
                uint8_t cl[19] = { 0 };
                for (int i = 0; i < ncode; i++) cl[order[i]] = (uint8_t)in_bits(&z, 3);
                Huff ch;
                huff_build(&ch, cl, 19);
                int i = 0;
                while (i < nlen + ndist && !z.bad) {
                    const int s = huff_decode(&z, &ch);
                    if (s < 0) break;
                    if (s < 16) { len[i++] = (uint8_t)s; continue; }
                    int rep, v = 0;
                    if (s == 16) { if (!i) { z.bad = 1; break; } v = len[i - 1]; rep = 3 + in_bits(&z, 2); }
                    else if (s == 17) rep = 3 + in_bits(&z, 3);
                    else rep = 11 + in_bits(&z, 7);
                    if (i + rep > nlen + ndist) { z.bad = 1; break; }
                    while (rep--) len[i++] = (uint8_t)v;
                }
                if (z.bad) break;
                huff_build(&lit, len, nlen);
                huff_build(&dist, len + nlen, ndist);
            }
            if (!inflate_block(&z, &lit, &dist)) { z.bad = 1; break; }
        } else { z.bad = 1; break; }
    }
    if (z.bad) { free(z.out); return NULL; }
    *out_n = z.n;
    return z.out ? z.out : (uint8_t *)malloc(1);
}

/* ================================================================== PNG */

static uint32_t be32(const uint8_t *p) { return (uint32_t)p[0] << 24 | (uint32_t)p[1] << 16 | (uint32_t)p[2] << 8 | p[3]; }

static int paeth(int a, int b, int c) {
    const int p = a + b - c, pa = abs(p - a), pb = abs(p - b), pc = abs(p - c);
    return pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
}

/* one pass's scanlines unfiltered in place: h rows of 1 + rowbytes bytes */
static int unfilter(uint8_t *d, int h, size_t rowbytes, int bpp) {
    uint8_t *prev = NULL;
    for (int y = 0; y < h; y++) {
        uint8_t *row = d + (size_t)y * (rowbytes + 1), f = row[0], *x = row + 1;
        for (size_t i = 0; i < rowbytes; i++) {
            const int a = i >= (size_t)bpp ? x[i - bpp] : 0, b = prev ? prev[i] : 0, c = prev && i >= (size_t)bpp ? prev[i - bpp] : 0;
            switch (f) {
            case 0: break;
            case 1: x[i] = (uint8_t)(x[i] + a); break;
            case 2: x[i] = (uint8_t)(x[i] + b); break;
            case 3: x[i] = (uint8_t)(x[i] + ((a + b) >> 1)); break;
            case 4: x[i] = (uint8_t)(x[i] + paeth(a, b, c)); break;
            default: return 0;
            }
        }
        prev = x;
    }
    return 1;
}

static int png_decode(const uint8_t *data, size_t n, Image *out, char *err, int errlen) {
    if (n < 33 || memcmp(data + 12, "IHDR", 4)) return fail(err, errlen, "a PNG file without its header");
    const int w = (int)be32(data + 16), h = (int)be32(data + 20), depth = data[24], ct = data[25], inter = data[28];
    if (w <= 0 || h <= 0 || (int64_t)w * h > 200000000) return fail(err, errlen, "a PNG picture of an unreadable size");
    const int ch = ct == 0 ? 1 : ct == 2 ? 3 : ct == 3 ? 1 : ct == 4 ? 2 : ct == 6 ? 4 : 0;
    if (!ch || !(depth == 1 || depth == 2 || depth == 4 || depth == 8 || depth == 16) || (ct == 3 && depth == 16) ||
        ((ct == 2 || ct == 4 || ct == 6) && depth < 8) || data[26] || data[27] || inter > 1)
        return fail(err, errlen, "a PNG picture in a format that does not exist");
    uint8_t pal[256][3];
    memset(pal, 0, sizeof(pal));
    uint8_t *idat = NULL;
    size_t ni = 0;
    for (size_t at = 8; at + 12 <= n;) {
        const size_t len = be32(data + at);
        const uint8_t *type = data + at + 4, *body = data + at + 8;
        if (len > n - at - 12) break;
        if (!memcmp(type, "PLTE", 4)) for (size_t i = 0; i < len / 3 && i < 256; i++) memcpy(pal[i], body + 3 * i, 3);
        else if (!memcmp(type, "IDAT", 4)) {
            idat = (uint8_t *)realloc(idat, ni + len + 1);
            memcpy(idat + ni, body, len);
            ni += len;
        } else if (!memcmp(type, "IEND", 4)) break;
        at += len + 12;
    }
    size_t zn = 0;
    uint8_t *raw = idat ? zlib_inflate(idat, ni, &zn) : NULL;
    free(idat);
    if (!raw) return fail(err, errlen, "a PNG file with damaged data");
    const int bits = ch * depth, bpp = bits < 8 ? 1 : bits / 8;
    out->w = w;
    out->h = h;
    out->rgb = (uint8_t *)malloc((size_t)w * h * 3);
    /* Adam7 passes, or one */
    static const int ax[7] = { 0, 4, 0, 2, 0, 1, 0 }, ay[7] = { 0, 0, 4, 0, 2, 0, 1 };
    static const int dx[7] = { 8, 8, 4, 4, 2, 2, 1 }, dy[7] = { 8, 8, 8, 4, 4, 2, 2 };
    size_t at = 0;
    int ok = 1;
    for (int pass = 0; pass < (inter ? 7 : 1) && ok; pass++) {
        const int x0 = inter ? ax[pass] : 0, y0 = inter ? ay[pass] : 0, sx = inter ? dx[pass] : 1, sy = inter ? dy[pass] : 1;
        const int pw = (w - x0 + sx - 1) / sx, ph = (h - y0 + sy - 1) / sy;
        if (pw <= 0 || ph <= 0) continue;
        const size_t rowbytes = ((size_t)pw * bits + 7) / 8;
        if (at + (size_t)ph * (rowbytes + 1) > zn || !unfilter(raw + at, ph, rowbytes, bpp)) { ok = 0; break; }
        for (int y = 0; y < ph; y++) {
            const uint8_t *row = raw + at + (size_t)y * (rowbytes + 1) + 1;
            for (int x = 0; x < pw; x++) {
                int v[4];
                for (int c = 0; c < ch; c++) {
                    if (depth == 16) v[c] = row[2 * (x * ch + c)];   /* the high byte */
                    else if (depth == 8) v[c] = row[x * ch + c];
                    else {
                        const int bit = x * depth, s = (row[bit >> 3] >> (8 - depth - (bit & 7))) & ((1 << depth) - 1);
                        v[c] = ct == 3 ? s : s * 255 / ((1 << depth) - 1);
                    }
                }
                uint8_t *o = out->rgb + ((size_t)(y0 + y * sy) * w + (size_t)(x0 + x * sx)) * 3;
                if (ct == 3) memcpy(o, pal[v[0]], 3);
                else if (ch <= 2) o[0] = o[1] = o[2] = (uint8_t)v[0];
                else { o[0] = (uint8_t)v[0]; o[1] = (uint8_t)v[1]; o[2] = (uint8_t)v[2]; }
            }
        }
        at += (size_t)ph * (rowbytes + 1);
    }
    free(raw);
    if (!ok) { image_free(out); return fail(err, errlen, "a PNG file with damaged data"); }
    return 1;
}

/* ================================================================== JPEG (baseline, libjpeg-turbo's arithmetic) */

typedef struct {
    uint8_t bits[17], val[256];
    int maxcode[18], valptr[17], mincode[17];
    int ok;
} JHuff;

typedef struct {
    int id, h, v, tq, td, ta;
    int bw, bh;           /* blocks across and down, a whole number of MCUs */
    int dw, dh;           /* the downsampled size libjpeg reads (ceil(image * h / hmax)) */
    uint8_t *plane;       /* [bh * 8][bw * 8] */
    int16_t *coef;        /* progressive: [bh][bw][64] in natural order, until every scan is in */
    int pred;
} JComp;

typedef struct {
    const uint8_t *p, *end;
    uint32_t bits;
    int nbits, marker;
    uint16_t q[4][64];
    JHuff dc[4], ac[4];
    JComp c[4];
    int nc, w, h, hmax, vmax, restart, adobe, transform;
    int progressive, eobrun;
} Jpeg;

static const uint8_t ZIGZAG[64] = { 0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48,
                                    41, 34, 27, 20, 13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23,
                                    30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63 };

static void jhuff_build(JHuff *t) {
    int code = 0, k = 0;
    for (int l = 1; l <= 16; l++) {
        t->valptr[l] = k;
        t->mincode[l] = code;
        code += t->bits[l];
        k += t->bits[l];
        t->maxcode[l] = t->bits[l] ? code - 1 : -1;
        code <<= 1;
    }
    t->maxcode[17] = 0x7fffffff;
    t->ok = 1;
}

static int jbit(Jpeg *j) {
    if (!j->nbits) {
        uint8_t b = 0;
        if (!j->marker && j->p < j->end) {
            b = *j->p++;
            if (b == 0xFF) {
                const uint8_t nx = j->p < j->end ? *j->p : 0;
                if (nx == 0) j->p++;
                else { j->marker = nx; b = 0; }   /* a marker: zeros from here on */
            }
        }
        j->bits = b;
        j->nbits = 8;
    }
    j->nbits--;
    return (j->bits >> j->nbits) & 1;
}

static int jbits(Jpeg *j, int n) {
    int v = 0;
    for (int i = 0; i < n; i++) v = v << 1 | jbit(j);
    return v;
}

static int jdecode(Jpeg *j, const JHuff *t) {
    int code = jbit(j);
    for (int l = 1; l <= 16; l++) {
        if (code <= t->maxcode[l]) return t->val[t->valptr[l] + code - t->mincode[l]];
        code = code << 1 | jbit(j);
    }
    return 0;
}

static int extend(int v, int s) { return s && v < (1 << (s - 1)) ? v - (1 << s) + 1 : v; }

/* jidctint.c's jpeg_idct_islow */
#define CONST_BITS 13
#define PASS1_BITS 2
#define DESCALE(x, n) (((x) + (1 << ((n) - 1))) >> (n))
static void idct_islow(const int *in, const uint16_t *q, uint8_t *out, int stride) {
    int ws[64];
    for (int c = 0; c < 8; c++) {
        const int *i = in + c;
        const uint16_t *qq = q + c;
        int *w = ws + c;
        if (!i[8] && !i[16] && !i[24] && !i[32] && !i[40] && !i[48] && !i[56]) {
            const int dc = i[0] * qq[0] * (1 << PASS1_BITS);
            for (int k = 0; k < 8; k++) w[8 * k] = dc;
            continue;
        }
        long z2 = (long)i[16] * qq[16], z3 = (long)i[48] * qq[48];
        long z1 = (z2 + z3) * 4433;
        long tmp2 = z1 + z3 * -15137, tmp3 = z1 + z2 * 6270;
        z2 = (long)i[0] * qq[0];
        z3 = (long)i[32] * qq[32];
        long tmp0 = (z2 + z3) * (1 << CONST_BITS), tmp1 = (z2 - z3) * (1 << CONST_BITS);
        const long tmp10 = tmp0 + tmp3, tmp13 = tmp0 - tmp3, tmp11 = tmp1 + tmp2, tmp12 = tmp1 - tmp2;
        tmp0 = (long)i[56] * qq[56];
        tmp1 = (long)i[40] * qq[40];
        tmp2 = (long)i[24] * qq[24];
        tmp3 = (long)i[8] * qq[8];
        z1 = tmp0 + tmp3;
        z2 = tmp1 + tmp2;
        z3 = tmp0 + tmp2;
        long z4 = tmp1 + tmp3, z5 = (z3 + z4) * 9633;
        tmp0 *= 2446; tmp1 *= 16819; tmp2 *= 25172; tmp3 *= 12299;
        z1 *= -7373; z2 *= -20995; z3 *= -16069; z4 *= -3196;
        z3 += z5; z4 += z5;
        tmp0 += z1 + z3; tmp1 += z2 + z4; tmp2 += z2 + z3; tmp3 += z1 + z4;
        w[0] = (int)DESCALE(tmp10 + tmp3, CONST_BITS - PASS1_BITS);
        w[56] = (int)DESCALE(tmp10 - tmp3, CONST_BITS - PASS1_BITS);
        w[8] = (int)DESCALE(tmp11 + tmp2, CONST_BITS - PASS1_BITS);
        w[48] = (int)DESCALE(tmp11 - tmp2, CONST_BITS - PASS1_BITS);
        w[16] = (int)DESCALE(tmp12 + tmp1, CONST_BITS - PASS1_BITS);
        w[40] = (int)DESCALE(tmp12 - tmp1, CONST_BITS - PASS1_BITS);
        w[24] = (int)DESCALE(tmp13 + tmp0, CONST_BITS - PASS1_BITS);
        w[32] = (int)DESCALE(tmp13 - tmp0, CONST_BITS - PASS1_BITS);
    }
#define RL(x) ((x) < 0 ? 0 : (x) > 255 ? 255 : (x))
    for (int r = 0; r < 8; r++) {
        const int *w = ws + 8 * r;
        uint8_t *o = out + (size_t)r * stride;
        if (!w[1] && !w[2] && !w[3] && !w[4] && !w[5] && !w[6] && !w[7]) {
            const int v = (int)DESCALE((long)w[0], PASS1_BITS + 3) + 128, cv = RL(v);
            for (int k = 0; k < 8; k++) o[k] = (uint8_t)cv;
            continue;
        }
        long z2 = w[2], z3 = w[6];
        long z1 = (z2 + z3) * 4433;
        long tmp2 = z1 + z3 * -15137, tmp3 = z1 + z2 * 6270;
        long tmp0 = ((long)w[0] + w[4]) * (1 << CONST_BITS), tmp1 = ((long)w[0] - w[4]) * (1 << CONST_BITS);
        const long tmp10 = tmp0 + tmp3, tmp13 = tmp0 - tmp3, tmp11 = tmp1 + tmp2, tmp12 = tmp1 - tmp2;
        tmp0 = w[7]; tmp1 = w[5]; tmp2 = w[3]; tmp3 = w[1];
        z1 = tmp0 + tmp3; z2 = tmp1 + tmp2; z3 = tmp0 + tmp2;
        long z4 = tmp1 + tmp3, z5 = (z3 + z4) * 9633;
        tmp0 *= 2446; tmp1 *= 16819; tmp2 *= 25172; tmp3 *= 12299;
        z1 *= -7373; z2 *= -20995; z3 *= -16069; z4 *= -3196;
        z3 += z5; z4 += z5;
        tmp0 += z1 + z3; tmp1 += z2 + z4; tmp2 += z2 + z3; tmp3 += z1 + z4;
        const int sh = CONST_BITS + PASS1_BITS + 3;
        const int v[8] = { (int)DESCALE(tmp10 + tmp3, sh), (int)DESCALE(tmp11 + tmp2, sh), (int)DESCALE(tmp12 + tmp1, sh),
                           (int)DESCALE(tmp13 + tmp0, sh), (int)DESCALE(tmp13 - tmp0, sh), (int)DESCALE(tmp12 - tmp1, sh),
                           (int)DESCALE(tmp11 - tmp2, sh), (int)DESCALE(tmp10 - tmp3, sh) };
        for (int k = 0; k < 8; k++) o[k] = (uint8_t)RL(v[k] + 128);
    }
}

static int jdecode_block(Jpeg *j, JComp *c, uint8_t *dst, int stride) {
    int coef[64];
    memset(coef, 0, sizeof(coef));
    const JHuff *dc = &j->dc[c->td], *ac = &j->ac[c->ta];
    if (!dc->ok || !ac->ok) return 0;
    const int s = jdecode(j, dc);
    c->pred += extend(jbits(j, s), s);
    coef[0] = c->pred;
    for (int k = 1; k < 64;) {
        const int rs = jdecode(j, ac), r = rs >> 4, sz = rs & 15;
        if (sz) {
            k += r;
            if (k > 63) break;
            coef[ZIGZAG[k]] = extend(jbits(j, sz), sz);
            k++;
        } else if (r == 15) k += 16;
        else break;
    }
    idct_islow(coef, j->q[c->tq], dst, stride);
    return 1;
}

/* the entropy-coded data after a restart marker or a scan start */
static void jreset(Jpeg *j) {
    j->nbits = 0;
    j->bits = 0;
}

/* past the next RSTn marker: the bits before it are padding */
static void jrestart(Jpeg *j) {
    jreset(j);
    if (j->marker) {
        if (j->marker >= 0xD0 && j->marker <= 0xD7) j->p++;
    } else
        while (j->p + 1 < j->end) {
            if (j->p[0] == 0xFF && j->p[1] >= 0xD0 && j->p[1] <= 0xD7) { j->p += 2; break; }
            j->p++;
        }
    j->marker = 0;
}

/* ------------------------------------------------------------------ progressive scans (jdphuff.c) */

/* one block of a progressive scan: spectral band [ss, se], successive approximation ah / al */
static void prog_block(Jpeg *j, JComp *c, int16_t *b, int ss, int se, int ah, int al) {
    if (ss == 0) {   /* DC */
        if (!ah) {
            const int s = jdecode(j, &j->dc[c->td]);
            c->pred += extend(jbits(j, s), s);
            b[0] = (int16_t)(c->pred * (1 << al));
        } else if (jbit(j)) b[0] = (int16_t)(b[0] | (1 << al));
        return;
    }
    const JHuff *ac = &j->ac[c->ta];
    if (!ah) {   /* AC, first pass */
        if (j->eobrun > 0) { j->eobrun--; return; }
        for (int k = ss; k <= se; k++) {
            const int rs = jdecode(j, ac), r = rs >> 4, s = rs & 15;
            if (s) {
                k += r;
                if (k > 63) break;
                b[ZIGZAG[k]] = (int16_t)(extend(jbits(j, s), s) * (1 << al));
            } else if (r == 15) k += 15;
            else {
                j->eobrun = 1 << r;
                if (r) j->eobrun += jbits(j, r);
                j->eobrun--;
                break;
            }
        }
        return;
    }
    /* AC refinement */
    const int p1 = 1 << al, m1 = -1 * (1 << al);
    int k = ss;
    if (j->eobrun == 0) {
        for (; k <= se; k++) {
            const int rs = jdecode(j, ac);
            int r = rs >> 4, s = rs & 15;
            if (s) s = jbit(j) ? p1 : m1;
            else if (r != 15) {
                j->eobrun = 1 << r;
                if (r) j->eobrun += jbits(j, r);
                break;
            }
            do {
                int16_t *t = &b[ZIGZAG[k]];
                if (*t) {
                    if (jbit(j) && !(*t & p1)) *t = (int16_t)(*t >= 0 ? *t + p1 : *t + m1);
                } else if (--r < 0) break;
                k++;
            } while (k <= se);
            if (s && k <= 63) b[ZIGZAG[k]] = (int16_t)s;
        }
    }
    if (j->eobrun > 0) {
        for (; k <= se; k++) {
            int16_t *t = &b[ZIGZAG[k]];
            if (*t && jbit(j) && !(*t & p1)) *t = (int16_t)(*t >= 0 ? *t + p1 : *t + m1);
        }
        j->eobrun--;
    }
}

static int jpeg_scan_prog(Jpeg *j, JComp **sc, int ns, int ss, int se, int ah, int al) {
    if (ss > se || se > 63 || (ss == 0 && se != 0) || (ss > 0 && ns != 1)) return 0;
    for (int i = 0; i < ns; i++) {
        if (ss == 0 && !ah && !j->dc[sc[i]->td].ok) return 0;
        if (ss > 0 && !j->ac[sc[i]->ta].ok) return 0;
    }
    jreset(j);
    j->marker = 0;
    j->eobrun = 0;
    for (int i = 0; i < ns; i++) sc[i]->pred = 0;
    int todo = j->restart;
#define RESTART()                                         \
    if (j->restart && !todo) {                            \
        jrestart(j);                                      \
        j->eobrun = 0;                                    \
        for (int i_ = 0; i_ < ns; i_++) sc[i_]->pred = 0; \
        todo = j->restart;                                \
    }
    if (ns == 1) {   /* one component: its own blocks */
        JComp *c = sc[0];
        const int bx = (c->dw + 7) / 8, by = (c->dh + 7) / 8;
        for (int y = 0; y < by; y++)
            for (int x = 0; x < bx; x++) {
                RESTART();
                prog_block(j, c, c->coef + ((size_t)y * c->bw + x) * 64, ss, se, ah, al);
                todo--;
            }
        return 1;
    }
    const int mcux = (j->w + 8 * j->hmax - 1) / (8 * j->hmax), mcuy = (j->h + 8 * j->vmax - 1) / (8 * j->vmax);
    for (int my = 0; my < mcuy; my++)
        for (int mx = 0; mx < mcux; mx++) {
            RESTART();
            for (int i = 0; i < ns; i++) {
                JComp *c = sc[i];
                for (int v = 0; v < c->v; v++)
                    for (int h = 0; h < c->h; h++)
                        prog_block(j, c, c->coef + ((size_t)(my * c->v + v) * c->bw + mx * c->h + h) * 64, ss, se, ah, al);
            }
            todo--;
        }
#undef RESTART
    return 1;
}

static int jpeg_scan(Jpeg *j, JComp **sc, int ns) {
    const int mcux = (j->w + 8 * j->hmax - 1) / (8 * j->hmax), mcuy = (j->h + 8 * j->vmax - 1) / (8 * j->vmax);
    jreset(j);
    j->marker = 0;
    for (int i = 0; i < ns; i++) sc[i]->pred = 0;
    int todo = j->restart;
    if (ns == 1) {   /* one component: its own blocks, in raster order */
        JComp *c = sc[0];
        const int bx = (c->dw + 7) / 8, by = (c->dh + 7) / 8, stride = c->bw * 8;
        for (int y = 0; y < by; y++)
            for (int x = 0; x < bx; x++) {
                if (j->restart && !todo) {
                    jrestart(j);
                    c->pred = 0;
                    todo = j->restart;
                }
                if (!jdecode_block(j, c, c->plane + (size_t)y * 8 * stride + x * 8, stride)) return 0;
                todo--;
            }
        return 1;
    }
    for (int my = 0; my < mcuy; my++)
        for (int mx = 0; mx < mcux; mx++) {
            if (j->restart && !todo) {
                jrestart(j);
                for (int i = 0; i < ns; i++) sc[i]->pred = 0;
                todo = j->restart;
            }
            for (int i = 0; i < ns; i++) {
                JComp *c = sc[i];
                const int stride = c->bw * 8;
                for (int v = 0; v < c->v; v++)
                    for (int h = 0; h < c->h; h++)
                        if (!jdecode_block(j, c, c->plane + (size_t)((my * c->v + v) * 8) * stride + (size_t)(mx * c->h + h) * 8, stride))
                            return 0;
            }
            todo--;
        }
    return 1;
}

/* a component's plane at full resolution, as libjpeg-turbo upsamples it (fancy: triangle filters
 * for 2:1, edge samples repeated) into out [h][w] */
static void upsample(const Jpeg *j, const JComp *c, uint8_t *out) {
    const int W = j->w, H = j->h, sx = j->hmax / c->h, sy = j->vmax / c->v, stride = c->bw * 8, dw = c->dw, dh = c->dh;
    const uint8_t *p = c->plane;
    int *row = (int *)malloc(sizeof(int) * (size_t)(2 * dw + 2));
    uint8_t *line = (uint8_t *)malloc((size_t)(dw * 2 + 16));
    for (int y = 0; y < H; y++) {
        const uint8_t *src;
        if (sx == 1 && sy == 1) { memcpy(out + (size_t)y * W, p + (size_t)y * stride, (size_t)W); continue; }
        if (sy == 2) {
            const int iy = y / 2, v = y & 1;
            const uint8_t *r0 = p + (size_t)iy * stride;
            const int ny = v ? (iy + 1 < dh ? iy + 1 : dh - 1) : (iy > 0 ? iy - 1 : 0);
            const uint8_t *r1 = p + (size_t)ny * stride;
            if (sx == 2) {   /* h2v2_fancy_upsample */
                for (int x = 0; x < dw; x++) row[x] = r0[x] * 3 + r1[x];
                if (dw == 1) { line[0] = (uint8_t)((row[0] * 4 + 8) >> 4); line[1] = (uint8_t)((row[0] * 4 + 7) >> 4); }
                else {
                    line[0] = (uint8_t)((row[0] * 4 + 8) >> 4);
                    line[1] = (uint8_t)((row[0] * 3 + row[1] + 7) >> 4);
                    for (int x = 1; x < dw - 1; x++) {
                        line[2 * x] = (uint8_t)((row[x] * 3 + row[x - 1] + 8) >> 4);
                        line[2 * x + 1] = (uint8_t)((row[x] * 3 + row[x + 1] + 7) >> 4);
                    }
                    line[2 * dw - 2] = (uint8_t)((row[dw - 1] * 3 + row[dw - 2] + 8) >> 4);
                    line[2 * dw - 1] = (uint8_t)((row[dw - 1] * 4 + 7) >> 4);
                }
                src = line;
            } else if (sx == 1) {   /* h1v2_fancy_upsample */
                const int bias = v ? 2 : 1;
                for (int x = 0; x < dw; x++) line[x] = (uint8_t)((r0[x] * 3 + r1[x] + bias) >> 2);
                src = line;
            } else {
                for (int x = 0; x < W; x++) line[x] = r0[x / sx];
                src = line;
            }
        } else if (sy == 1 && sx == 2) {   /* h2v1_fancy_upsample */
            const uint8_t *r0 = p + (size_t)y * stride;
            if (dw == 1) { line[0] = line[1] = r0[0]; }
            else {
                line[0] = r0[0];
                line[1] = (uint8_t)((r0[0] * 3 + r0[1] + 2) >> 2);
                for (int x = 1; x < dw - 1; x++) {
                    line[2 * x] = (uint8_t)((r0[x] * 3 + r0[x - 1] + 1) >> 2);
                    line[2 * x + 1] = (uint8_t)((r0[x] * 3 + r0[x + 1] + 2) >> 2);
                }
                line[2 * dw - 2] = (uint8_t)((r0[dw - 1] * 3 + r0[dw - 2] + 1) >> 2);
                line[2 * dw - 1] = r0[dw - 1];
            }
            src = line;
        } else {   /* other factors: each sample repeated */
            const uint8_t *r0 = p + (size_t)(y / sy) * stride;
            for (int x = 0; x < W; x++) line[x] = r0[x / sx];
            src = line;
        }
        memcpy(out + (size_t)y * W, src, (size_t)W);
    }
    free(row);
    free(line);
}

static int jpeg_decode(const uint8_t *data, size_t n, Image *out, char *err, int errlen) {
    Jpeg *j = (Jpeg *)calloc(1, sizeof(Jpeg));
    j->p = data + 2;
    j->end = data + n;
    int ok = 0, frame = 0;
    const char *why = "a damaged JPEG file";
    while (j->p + 4 <= j->end) {
        if (j->p[0] != 0xFF) { j->p++; continue; }
        const int m = j->p[1];
        if (m == 0xFF) { j->p++; continue; }
        if (m == 0xD9) break;
        if (m >= 0xD0 && m <= 0xD7) { j->p += 2; continue; }
        const int len = j->p[2] << 8 | j->p[3];
        const uint8_t *s = j->p + 4, *e = j->p + 2 + len;
        if (len < 2 || e > j->end) break;
        j->p = e;
        if (m >= 0xC3 && m <= 0xCF && m != 0xC4 && m != 0xC8 && m != 0xCC) { why = "a JPEG file of a kind Pithos does not read (lossless or arithmetic)"; break; }
        if (m == 0xDB) {   /* quantization tables */
            while (s < e) {
                const int pq = s[0] >> 4, tq = s[0] & 3;
                s++;
                for (int k = 0; k < 64; k++) {
                    j->q[tq][ZIGZAG[k]] = (uint16_t)(pq ? (s[0] << 8 | s[1]) : s[0]);
                    s += pq ? 2 : 1;
                }
            }
        } else if (m == 0xC4) {   /* Huffman tables */
            while (s + 17 <= e) {
                const int tc = s[0] >> 4, th = s[0] & 3;
                JHuff *t = tc ? &j->ac[th] : &j->dc[th];
                int total = 0;
                for (int l = 1; l <= 16; l++) total += t->bits[l] = s[l];
                s += 17;
                if (total > 256 || s + total > e) break;
                memcpy(t->val, s, (size_t)total);
                s += total;
                jhuff_build(t);
            }
        } else if (m == 0xDD) j->restart = s[0] << 8 | s[1];
        else if (m == 0xEE && len >= 14 && !memcmp(s, "Adobe", 5)) { j->adobe = 1; j->transform = s[11]; }
        else if (m == 0xC0 || m == 0xC1 || m == 0xC2) {   /* the frame: baseline, extended or progressive */
            j->progressive = m == 0xC2;
            if (s[0] != 8) { why = "a JPEG file of 12-bit samples"; break; }
            j->h = s[1] << 8 | s[2];
            j->w = s[3] << 8 | s[4];
            j->nc = s[5];
            if (j->w <= 0 || j->h <= 0 || (int64_t)j->w * j->h > 200000000 || (j->nc != 1 && j->nc != 3 && j->nc != 4)) {
                why = "a JPEG picture of an unreadable size";
                break;
            }
            for (int i = 0; i < j->nc; i++) {
                JComp *c = &j->c[i];
                c->id = s[6 + 3 * i];
                c->h = s[7 + 3 * i] >> 4;
                c->v = s[7 + 3 * i] & 15;
                c->tq = s[8 + 3 * i] & 3;
                if (c->h < 1 || c->h > 4 || c->v < 1 || c->v > 4) break;
                if (c->h > j->hmax) j->hmax = c->h;
                if (c->v > j->vmax) j->vmax = c->v;
            }
            const int mcux = (j->w + 8 * j->hmax - 1) / (8 * j->hmax), mcuy = (j->h + 8 * j->vmax - 1) / (8 * j->vmax);
            for (int i = 0; i < j->nc; i++) {
                JComp *c = &j->c[i];
                if (j->hmax % c->h || j->vmax % c->v) { why = "a JPEG file with unusual chroma sampling"; goto done; }
                c->bw = mcux * c->h;
                c->bh = mcuy * c->v;
                c->dw = (j->w * c->h + j->hmax - 1) / j->hmax;
                c->dh = (j->h * c->v + j->vmax - 1) / j->vmax;
                c->plane = (uint8_t *)calloc((size_t)c->bw * 8 * c->bh * 8, 1);
                if (j->progressive) c->coef = (int16_t *)calloc((size_t)c->bw * c->bh * 64, sizeof(int16_t));
            }
            frame = 1;
        } else if (m == 0xDA) {   /* a scan */
            if (!frame) break;
            const int ns = s[0];
            JComp *sc[4];
            if (ns < 1 || ns > 4) break;
            for (int i = 0; i < ns; i++) {
                const int id = s[1 + 2 * i];
                int k = 0;
                while (k < j->nc && j->c[k].id != id) k++;
                if (k == j->nc) goto done;
                sc[i] = &j->c[k];
                sc[i]->td = s[2 + 2 * i] >> 4 & 3;
                sc[i]->ta = s[2 + 2 * i] & 3;
            }
            j->p = e;
            const int ss = s[1 + 2 * ns], se = s[2 + 2 * ns], ah = s[3 + 2 * ns] >> 4, al = s[3 + 2 * ns] & 15;
            if (j->progressive ? !jpeg_scan_prog(j, sc, ns, ss, se, ah, al) : !jpeg_scan(j, sc, ns)) break;
            while (j->p + 1 < j->end && !(j->p[0] == 0xFF && j->p[1] != 0 && !(j->p[1] >= 0xD0 && j->p[1] <= 0xD7))) j->p++;
            ok = 1;
        }
    }
done:
    if (ok && j->progressive)   /* every scan in: the blocks' samples */
        for (int i = 0; i < j->nc; i++) {
            JComp *c = &j->c[i];
            const int stride = c->bw * 8;
            for (int y = 0; y < c->bh; y++)
                for (int x = 0; x < c->bw; x++) {
                    int coef[64];
                    const int16_t *b = c->coef + ((size_t)y * c->bw + x) * 64;
                    for (int k = 0; k < 64; k++) coef[k] = b[k];
                    idct_islow(coef, j->q[c->tq], c->plane + (size_t)y * 8 * stride + x * 8, stride);
                }
        }
    if (ok) {
        const int W = j->w, H = j->h;
        out->w = W;
        out->h = H;
        out->rgb = (uint8_t *)malloc((size_t)W * H * 3);
        uint8_t *pl[4] = { NULL, NULL, NULL, NULL };
        for (int i = 0; i < j->nc; i++) {
            pl[i] = (uint8_t *)malloc((size_t)W * H);
            upsample(j, &j->c[i], pl[i]);
        }
        const int rgb = j->nc == 3 && ((j->adobe && j->transform == 0) ||
                                       (!j->adobe && j->c[0].id == 'R' && j->c[1].id == 'G' && j->c[2].id == 'B'));
        /* jdcolor.c's tables: SCALEBITS 16 */
        static int cr_r[256], cb_b[256], cr_g[256], cb_g[256], ready;
        if (!ready) {
            for (int i = 0; i < 256; i++) {
                const int x = i - 128;
                cr_r[i] = (int)((91881 * x + 32768) >> 16);
                cb_b[i] = (int)((116130 * x + 32768) >> 16);
                cr_g[i] = -46802 * x;
                cb_g[i] = -22554 * x + 32768;
            }
            ready = 1;
        }
        for (size_t i = 0; i < (size_t)W * H; i++) {
            uint8_t *o = out->rgb + 3 * i;
            if (j->nc == 1) { o[0] = o[1] = o[2] = pl[0][i]; continue; }
            if (rgb) { o[0] = pl[0][i]; o[1] = pl[1][i]; o[2] = pl[2][i]; continue; }
            if (j->nc == 4) {
                /* CMYK, or YCCK (Adobe transform 2) as libjpeg turns it into CMYK; Adobe's files hold it
                 * inverted (PIL's "CMYK;I"); then PIL's cmyk2rgb */
                int cmyk[4] = { pl[0][i], pl[1][i], pl[2][i], pl[3][i] };
                if (j->adobe && j->transform == 2) {
                    const int y = cmyk[0], cb = cmyk[1], cr = cmyk[2];
                    cmyk[0] = 255 - RL(y + cr_r[cr]);
                    cmyk[1] = 255 - RL(y + ((cb_g[cb] + cr_g[cr]) >> 16));
                    cmyk[2] = 255 - RL(y + cb_b[cb]);
                }
                if (j->adobe)
                    for (int k = 0; k < 4; k++) cmyk[k] = 255 - cmyk[k];
                const int nk = 255 - cmyk[3];
                for (int k = 0; k < 3; k++) {
                    const int t = cmyk[k] * nk + 128, v = nk - (((t >> 8) + t) >> 8);
                    o[k] = (uint8_t)RL(v);
                }
                continue;
            }
            const int y = pl[0][i], cb = pl[1][i], cr = pl[2][i];
            const int r = y + cr_r[cr], g = y + ((cb_g[cb] + cr_g[cr]) >> 16), b = y + cb_b[cb];
            o[0] = (uint8_t)RL(r);
            o[1] = (uint8_t)RL(g);
            o[2] = (uint8_t)RL(b);
        }
        for (int i = 0; i < j->nc; i++) free(pl[i]);
    } else fail(err, errlen, why);
    for (int i = 0; i < 4; i++) { free(j->c[i].plane); free(j->c[i].coef); }
    free(j);
    return ok;
}

/* ================================================================== files */

int image_decode(const uint8_t *data, size_t n, Image *out, char *err, int errlen) {
    memset(out, 0, sizeof(*out));
    if (n >= 8 && !memcmp(data, "\x89PNG\r\n\x1a\n", 8)) return png_decode(data, n, out, err, errlen);
    if (n >= 4 && data[0] == 0xFF && data[1] == 0xD8) return jpeg_decode(data, n, out, err, errlen);
    return fail(err, errlen, "not a PNG or JPEG picture");
}

int image_read(const char *path, Image *out, char *err, int errlen) {
    FILE *f = fopen(path, "rb");
    if (!f) { snprintf(err, (size_t)errlen, "cannot read %s", path); return 0; }
    fseek(f, 0, SEEK_END);
    const long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *d = (uint8_t *)malloc((size_t)(n > 0 ? n : 1));
    const int got = n > 0 && fread(d, 1, (size_t)n, f) == (size_t)n;
    fclose(f);
    const int ok = got && image_decode(d, (size_t)n, out, err, errlen);
    if (!got) snprintf(err, (size_t)errlen, "cannot read %s", path);
    free(d);
    return ok;
}

/* ================================================================== PIL's resize (Resample.c) */

#define PRECISION_BITS (32 - 8 - 2)

static double bicubic(double x) {
    const double a = -0.5;
    if (x < 0) x = -x;
    if (x < 1) return ((a + 2) * x - (a + 3)) * x * x + 1;
    if (x < 2) return (((x - 5) * x + 8) * x - 4) * a;
    return 0;
}

/* precompute_coeffs and normalize_coeffs_8bpc: each output's first input, count and weights, in
 * fixed point of *prec bits: PIL's 22, or (torch_int16) as torchvision's uint8 kernels scale them,
 * the most bits that keep the largest weight in an int16 */
static int coeffs(int in_size, int out_size, int **bounds, int **kk, int torch_int16, int *prec) {
    const double scale = (double)in_size / out_size;
    double filterscale = scale < 1 ? 1 : scale;
    const double support = 2.0 * filterscale, ss = 1.0 / filterscale;
    const int ksize = (int)ceil(support) * 2 + 1;
    *bounds = (int *)malloc(sizeof(int) * 2 * (size_t)out_size);
    *kk = (int *)malloc(sizeof(int) * (size_t)out_size * ksize);
    double *k = (double *)malloc(sizeof(double) * (size_t)ksize), *all = (double *)calloc((size_t)out_size * ksize, sizeof(double));
    for (int xx = 0; xx < out_size; xx++) {
        const double center = (xx + 0.5) * scale;
        int xmin = (int)(center - support + 0.5), xmax = (int)(center + support + 0.5);
        if (xmin < 0) xmin = 0;
        if (xmax > in_size) xmax = in_size;
        xmax -= xmin;
        double ww = 0;
        for (int x = 0; x < xmax; x++) { k[x] = bicubic((x + xmin - center + 0.5) * ss); ww += k[x]; }
        for (int x = 0; x < ksize; x++) all[xx * ksize + x] = x < xmax && ww != 0 ? k[x] / ww : 0;
        (*bounds)[2 * xx] = xmin;
        (*bounds)[2 * xx + 1] = xmax;
    }
    int bits = PRECISION_BITS;
    if (torch_int16) {
        double wmax = 0;
        for (int i = 0; i < out_size * ksize; i++) if (all[i] > wmax) wmax = all[i];
        for (bits = 0; bits < 22; bits++)
            if ((int)(0.5 + wmax * (1 << (bits + 1))) >= (1 << 15)) break;
    }
    for (int i = 0; i < out_size * ksize; i++) {
        const double v = all[i] * (1 << bits);
        (*kk)[i] = v < 0 ? (int)(v - 0.5) : (int)(v + 0.5);
    }
    *prec = bits;
    free(k);
    free(all);
    return ksize;
}

static uint8_t clip8(int v, int bits) {
    v >>= bits;
    return (uint8_t)(v < 0 ? 0 : v > 255 ? 255 : v);
}

static void resize(const Image *in, int w, int h, Image *out, int torch_int16) {
    int *bh, *kh, *bv, *kv, ph, pv;
    const int ksh = coeffs(in->w, w, &bh, &kh, torch_int16, &ph), ksv = coeffs(in->h, h, &bv, &kv, torch_int16, &pv);
    const int y_first = bv[0], y_last = bv[2 * h - 2] + bv[2 * h - 1];
    const int need_h = w != in->w, need_v = h != in->h;
    /* the horizontal pass over the rows the vertical one reads */
    const uint8_t *src = in->rgb;
    int sw = in->w, y_off = 0;
    uint8_t *tmp = NULL;
    if (need_h) {
        const int rows = y_last - y_first;
        tmp = (uint8_t *)malloc((size_t)w * rows * 3);
        for (int y = 0; y < rows; y++)
            for (int x = 0; x < w; x++) {
                const int xmin = bh[2 * x], xmax = bh[2 * x + 1], *k = kh + x * ksh;
                int s0 = 1 << (ph - 1), s1 = s0, s2 = s0;
                const uint8_t *p = in->rgb + ((size_t)(y + y_first) * in->w + xmin) * 3;
                for (int i = 0; i < xmax; i++) { s0 += p[3 * i] * k[i]; s1 += p[3 * i + 1] * k[i]; s2 += p[3 * i + 2] * k[i]; }
                uint8_t *o = tmp + ((size_t)y * w + x) * 3;
                o[0] = clip8(s0, ph);
                o[1] = clip8(s1, ph);
                o[2] = clip8(s2, ph);
            }
        src = tmp;
        sw = w;
        y_off = y_first;
    }
    out->w = w;
    out->h = h;
    out->rgb = (uint8_t *)malloc((size_t)w * h * 3);
    if (!need_v) {
        for (int y = 0; y < h; y++) memcpy(out->rgb + (size_t)y * w * 3, src + (size_t)y * sw * 3, (size_t)w * 3);
    } else
        for (int y = 0; y < h; y++) {
            const int ymin = bv[2 * y] - y_off, ymax = bv[2 * y + 1], *k = kv + y * ksv;
            for (int x = 0; x < w; x++) {
                int s0 = 1 << (pv - 1), s1 = s0, s2 = s0;
                for (int i = 0; i < ymax; i++) {
                    const uint8_t *p = src + ((size_t)(ymin + i) * sw + x) * 3;
                    s0 += p[0] * k[i];
                    s1 += p[1] * k[i];
                    s2 += p[2] * k[i];
                }
                uint8_t *o = out->rgb + ((size_t)y * w + x) * 3;
                o[0] = clip8(s0, pv);
                o[1] = clip8(s1, pv);
                o[2] = clip8(s2, pv);
            }
        }
    free(tmp);
    free(bh);
    free(kh);
    free(bv);
    free(kv);
}

void image_resize_bicubic(const Image *in, int w, int h, Image *out) { resize(in, w, h, out, 0); }

void image_resize_bicubic_torch(const Image *in, int w, int h, Image *out) { resize(in, w, h, out, 1); }
