// SPDX-License-Identifier: MIT
// Fixed-shape Dense4. CHW RGB bytes in, bounding boxes in source pixels out.
#include "counter.h"
#include <math.h>
#include <string.h>

typedef struct {
    int in, out, k, stride, dilation;
    float *weights, *gamma, *bias;
} Layer;
static Layer layers[13] = {{3, 6, 3, 2, 1, NULL, NULL, NULL},   {6, 8, 3, 2, 1, NULL, NULL, NULL},
                           {8, 10, 3, 2, 1, NULL, NULL, NULL},  {10, 10, 3, 2, 1, NULL, NULL, NULL},
                           {10, 12, 3, 2, 1, NULL, NULL, NULL}, {12, 12, 3, 1, 2, NULL, NULL, NULL},
                           {10, 10, 3, 1, 1, NULL, NULL, NULL}, {10, 10, 3, 1, 1, NULL, NULL, NULL},
                           {10, 10, 1, 1, 1, NULL, NULL, NULL}, {10, 10, 1, 1, 1, NULL, NULL, NULL},
                           {12, 10, 1, 1, 1, NULL, NULL, NULL}, {10, 10, 1, 1, 1, NULL, NULL, NULL},
                           {10, 5, 1, 1, 1, NULL, NULL, NULL}};
static float params[7061], activation[8193][2], norm8[256];
static float *input, *a, *b, *c, *p, *d, *q, *s, *e, *f;

static float half_value(const uint8_t *v) {
    unsigned bits = v[0] | ((unsigned)v[1] << 8);
    int exp = (bits >> 10) & 31;
    float value = ldexpf((float)((bits & 1023) + (exp ? 1024 : 0)), exp ? exp - 25 : -24);
    return bits & 0x8000 ? -value : value;
}

int load_dense(const uint8_t *model, unsigned size, float *work) {
    if (!model || !work || size != MODEL_BYTES || memcmp(model, "BTL5K001", 8) || model[8] != 1 ||
        model[9] != 2 || model[10] != 4 || model[11] != 2)
        return 0;
    uint32_t crc = ~0u, expected;
    memcpy(&expected, model + 94, 4);
    for (unsigned i = 0; i < size; i++) {
        crc ^= (i >= 94 && i < 98) ? 0 : model[i];
        for (int j = 0; j < 8; j++)
            crc = (crc >> 1) ^ ((crc & 1) ? 0xedb88320u : 0);
    }
    if ((~crc) != expected)
        return 0;
    const uint8_t *ptr = model + 98;
    float *dst = params;
    for (int i = 0; i < 13; i++) {
        Layer *l = &layers[i];
        const int length = l->k * l->k * l->in;
        const uint8_t *scales = ptr;
        ptr += 4 * l->out;
        l->weights = dst;
        for (int o = 0; o < l->out; o++) {
            float factor;
            memcpy(&factor, scales + 4 * o, 4);
            for (int t = 0; t < length; t++) {
                int j = o * length + t;
                int u = (ptr[j / 2] >> ((j & 1) * 4)) & 15;
                *dst++ = (u >= 8 ? u - 16 : u) * factor;
            }
        }
        ptr += (l->out * length + 1) / 2;
        if (i < 8) {
            l->gamma = dst;
            for (int j = 0; j < l->out; j++, ptr += 2)
                *dst++ = half_value(ptr);
        }
        l->bias = dst;
        for (int j = 0; j < l->out; j++, ptr += 2)
            *dst++ = half_value(ptr);
    }
    if (ptr - model != size || dst - params != 7061)
        return 0;
    for (int j = 0; j <= 8192; j++) {
        float x = (j - 4096) * (1.f / 256.f);
        activation[j][0] = x / (1.f + expf(-x));
        // Cache each linear interpolation slope once per model load.
        if (j > 0)
            activation[j - 1][1] = activation[j][0] - activation[j - 1][0];
    }
    for (int j = 0; j < 256; j++)
        norm8[j] = j * (1.f / 255);
    input = work;
    a = input + INPUT_N;
    // After layer 0, reuse the expanded RGB buffer for all later feature maps.
    b = work;
    c = b + 8 * 128 * 48;
    p = c + 10 * 64 * 24;
    d = p + 10 * 64 * 24;
    q = d + 10 * 32 * 12;
    s = q + 10 * 32 * 12;
    e = s + 10 * 32 * 12;
    f = e + 12 * 16 * 6;
    return 1;
}

static inline float silu(float x) {
    float pos = x * 256.f + 4096.f;
    // |x| < 15 implies 256 < pos < 7936 up to endpoint rounding. A single
    // magnitude test handles the common case. In the tails preserve the
    // original position test, including when rounding yields exactly 8192.
    if (__builtin_expect(!(fabsf(x) < 15.f), 0) &&
        !(pos > 0.f && pos < 8192.f))
        return pos <= 0.f ? 0.f : x;
    int k = (int)pos;
    return activation[k][0] + (pos - k) * activation[k][1];
}

static struct {
    int index, h, w;
    const float *src;
    float *dest;
} job;

// Fixed-shape 3x3 filters. Interior outputs have no bounds checks. In particular,
// keep the nine weights in registers and reuse samples across adjacent windows.
// Preserve the old (input channel, kernel row, kernel column) accumulation order.
static inline __attribute__((always_inline)) float pixel(float value, const float *top,
                                                         const float *mid, const float *bot,
                                                         const float *k, int x, int d) {
    value += top[x - d] * k[0];
    value += top[x] * k[1];
    value += top[x + d] * k[2];
    value += mid[x - d] * k[3];
    value += mid[x] * k[4];
    value += mid[x + d] * k[5];
    value += bot[x - d] * k[6];
    value += bot[x] * k[7];
    value += bot[x + d] * k[8];
    return value;
}

static inline __attribute__((always_inline)) void spatial(float *restrict out,
                                                          const float *restrict src,
                                                          const float *restrict k, int h, int w,
                                                          int step, int d, int first) {
    static const float zeros[512] = {0};
    const int ow = w / step;
    for (int y = 0; y < h; y += step, out += ow) {
        const float *mid = src + y * w;
        const float *top = y < d ? zeros : mid - d * w;
        const float *bot = y + d >= h ? zeros : mid + d * w;
        const int start = step == 2 ? 1 : d;
        const int end = step == 2 ? ow : ow - d;
        for (int x = 0; x < start; x++) {
            int m = x * step;
            float z = first ? 0.f : out[x];
            z += top[m] * k[1];
            z += top[m + d] * k[2];
            z += mid[m] * k[4];
            z += mid[m + d] * k[5];
            z += bot[m] * k[7];
            z += bot[m + d] * k[8];
            out[x] = z;
        }
        int x = start;
        for (; x + 3 < end; x += 4) {
            out[x] = pixel(first ? 0.f : out[x], top, mid, bot, k, x * step, d);
            out[x + 1] = pixel(first ? 0.f : out[x + 1], top, mid, bot, k, (x + 1) * step, d);
            out[x + 2] = pixel(first ? 0.f : out[x + 2], top, mid, bot, k, (x + 2) * step, d);
            out[x + 3] = pixel(first ? 0.f : out[x + 3], top, mid, bot, k, (x + 3) * step, d);
        }
        for (; x < end; x++)
            out[x] = pixel(first ? 0.f : out[x], top, mid, bot, k, x * step, d);
        for (; x < ow; x++) {
            float z = first ? 0.f : out[x];
            z += top[x - d] * k[0];
            z += top[x] * k[1];
            z += mid[x - d] * k[3];
            z += mid[x] * k[4];
            z += bot[x - d] * k[6];
            z += bot[x] * k[7];
            out[x] = z;
        }
    }
}

static inline __attribute__((always_inline)) void pointwise(float *restrict out,
                                                            const float *restrict src,
                                                            const float *restrict weights,
                                                            float bias, int channels, int area) {
    // Dense4 uses 96, 384 or 1536 pixels per map. Keep the accumulators
    // in registers and reuse one weight across the whole tile.
    for (int j = 0; j < area; j += 12) {
        float tile[12];
#pragma GCC unroll 12
        for (int k = 0; k < 12; k++)
            tile[k] = bias;
#pragma GCC unroll 1
        for (int i = 0; i < channels; i++) {
            const float *p = src + i * area + j;
#pragma GCC unroll 12
            for (int k = 0; k < 12; k++)
                tile[k] += p[k] * weights[i];
        }
#pragma GCC unroll 12
        for (int k = 0; k < 12; k++)
            out[j + k] = tile[k];
    }
}

// The two output channel ranges also coincide with the two GroupNorm groups.
static void execute(int lane) {
    const int index = job.index;
    const Layer *l = layers + index;
    const int st = l->stride, dil = l->dilation, h = job.h, w = job.w;
    const int oh = h / st, ow = w / st, area = oh * ow;
    const int begin = lane * l->out / 2, end = (lane + 1) * l->out / 2;
    for (int o = begin; o < end; o++) {
        float *out = job.dest + o * area;
        if (l->k == 1) {
            if (l->in == 10)
                pointwise(out, job.src, l->weights + o * 10, l->bias[o], 10, area);
            else
                pointwise(out, job.src, l->weights + o * 12, l->bias[o], 12, area);
            continue;
        }
        // Fold clearing the output into the first channel on the downsampling path.
        if (st == 2)
            spatial(out, job.src, l->weights + o * l->in * 9, h, w, 2, 1, 1);
        else
            memset(out, 0, area * sizeof(float));
        for (int i = (st == 2); i < l->in; i++) {
            const float *in = job.src + i * w * h;
            const float *k = l->weights + (o * l->in + i) * 9;
            if (st == 2)
                spatial(out, in, k, h, w, 2, 1, 0);
            else if (dil == 1)
                spatial(out, in, k, h, w, 1, 1, 0);
            else
                spatial(out, in, k, h, w, 1, 2, 0);
        }
    }
    const int n = area * (end - begin);
    float *v = job.dest + begin * area;
    if (index < 8) {
        float sum = 0, var = 0;
        for (int j = 0; j < n; j += 32) {
            float part = 0;
#pragma GCC unroll 32
            for (int m = 0; m < 32; m++)
                part += v[j + m];
            sum += part;
        }
        float mean = sum / n;
        for (int j = 0; j < n; j += 32) {
            float part = 0;
#pragma GCC unroll 32
            for (int m = 0; m < 32; m++) {
                float delta = v[j + m] - mean;
                part += delta * delta;
            }
            var += part;
        }
        const float inv = 1.f / sqrtf(var / n + 1e-5f);
        for (int o = begin; o < end; o++) {
            float *row = job.dest + o * area;
            const float scale = l->gamma[o] * inv, bias = l->bias[o];
#pragma GCC unroll 1
            for (int j = 0; j < area; j++)
                row[j] = silu((row[j] - mean) * scale + bias);
        }
    } else if (index == 11) {
        for (int j = 0; j < n; j++)
            v[j] = silu(v[j]);
    }
}

static void run(int index, const float *x, int h, int w, float *out) {
    job.index = index;
    job.h = h;
    job.w = w;
    job.src = x;
    job.dest = out;
    parallel_channels(execute);
}
static void upadd(float *to, const float *from, int h, int w) {
    for (int ch = 0; ch < 10; ch++)
        for (int y = 0; y < h; y += 2) {
            float *lo = to + (ch * h + y) * w;
            for (int x = 0; x < w; x += 2) {
                float z = *from++;
                lo[x] += z;
                lo[x + 1] += z;
                lo[x + w] += z;
                lo[x + w + 1] += z;
            }
        }
}
static float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }
static float limit(float x, float high) { return fminf(high, fmaxf(0, x)); }

static int decode(const float *hm, Box *boxes) {
    Box peaks[200];
    int np = 0, n = 0;
    for (int y = 0; y < 24; y++)
        for (int x = 0; x < 64; x++) {
            int j = y * 64 + x;
            if (hm[j] < -2.19722458f)
                continue; // logit(0.10)
            int peak = 1;
            for (int dy = -1; dy <= 1; dy++)
                for (int dx = -1; dx <= 1; dx++) {
                    if ((unsigned)(x + dx) < 64 && (unsigned)(y + dy) < 24 &&
                        hm[j + dy * 64 + dx] > hm[j])
                        peak = 0;
                }
            if (!peak)
                continue;
            float cx = (x + sigmoid(hm[j + GRID_N])) * 8;
            float cy = (y + sigmoid(hm[j + 2 * GRID_N])) * 8;
            float hw = 4 * expf(fmaxf(-3, fminf(7, hm[j + 3 * GRID_N])));
            float hh = 4 * expf(fmaxf(-3, fminf(7, hm[j + 4 * GRID_N])));
            float l = limit(cx - hw, 512), r = limit(cx + hw, 512);
            float t = limit(cy - hh, 192), u = limit(cy + hh, 192);
            Box item = {(l + r) * .5f, (t + u) * .5f, r - l, u - t, sigmoid(hm[j])};
            int k = np;
            while (k > 0 && peaks[k - 1].score < item.score) {
                if (k < 200)
                    peaks[k] = peaks[k - 1];
                k--;
            }
            if (k < 200)
                peaks[k] = item;
            if (np < 200)
                np++;
        }
    Box kept[MAX_DET];
    int nk = 0;
    for (int i = 0; i < np && nk < MAX_DET; i++) {
        Box v = peaks[i];
        float x = v.x - v.w * .5f, y = v.y - v.h * .5f;
        int keep = 1;
        for (int j = 0; j < nk; j++) {
            Box z = kept[j];
            float l = z.x - z.w * .5f, t = z.y - z.h * .5f;
            float dx = fminf(x + v.w, l + z.w) - fmaxf(x, l),
                  dy = fminf(y + v.h, t + z.h) - fmaxf(y, t);
            if (dx > 0 && dy > 0 && dx * dy > .4f * (v.w * v.h + z.w * z.h - dx * dy))
                keep = 0;
        }
        if (!keep)
            continue;
        kept[nk++] = v;
        float left = x * (1843.f / 512), right = (x + v.w) * (1843.f / 512);
        float top = limit((y - 9) * (626.f / 174), 626),
              bottom = limit((y + v.h - 9) * (626.f / 174), 626);
        if (right - left >= 1 && bottom - top >= 1) {
            boxes[n++] = (Box){(left + right) * .5f, 238 + (top + bottom) * .5f, right - left,
                               bottom - top, v.score};
        }
    }
    return n;
}

static const uint8_t *pixels;
static void normalize(int lane) {
    const int start = lane * (INPUT_N / 2);
    const uint8_t *restrict rgb = pixels + start;
    float *restrict dst = input + start;
#pragma GCC unroll 32
    for (int i = 0; i < INPUT_N / 2; i++)
        dst[i] = norm8[rgb[i]];
}

int infer(const uint8_t *rgb, Box *boxes) {
    pixels = rgb;
    parallel_pixels(normalize);
    run(0, input, 192, 512, a);
    run(1, a, 96, 256, b);
    run(2, b, 48, 128, c);
    run(3, c, 24, 64, d);
    run(4, d, 12, 32, e);
    run(5, e, 6, 16, f);
    run(9, d, 12, 32, q);
    run(10, f, 6, 16, e);
    upadd(q, e, 12, 32);
    run(6, q, 12, 32, s);
    run(8, c, 24, 64, p);
    upadd(p, s, 24, 64);
    run(7, p, 24, 64, c);
    run(11, c, 24, 64, p);
    run(12, p, 24, 64, c);
    return decode(c, boxes);
}
