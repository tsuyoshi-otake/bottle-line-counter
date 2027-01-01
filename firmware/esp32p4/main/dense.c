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
static float params[7061], activation[8193];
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
        activation[j] = x / (1.f + expf(-x));
    }
    input = work;
    a = input + INPUT_N;
    b = a + 6 * 256 * 96;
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
    if (x <= -16.f)
        return 0;
    if (x >= 16.f)
        return x;
    float pos = x * 256.f + 4096.f;
    int k = (int)pos;
    if (k >= 8192)
        return x;
    return activation[k] + (pos - k) * (activation[k + 1] - activation[k]);
}

static struct {
    int index, h, w;
    const float *src;
    float *dest;
} job;

// The two output channel ranges also coincide with the two GroupNorm groups.
static void execute(int lane) {
    const int index = job.index;
    const Layer *l = layers + index;
    const int st = l->stride, dil = l->dilation, h = job.h, w = job.w;
    const int oh = h / st, ow = w / st, area = oh * ow;
    const int begin = lane * l->out / 2, end = (lane + 1) * l->out / 2;
    for (int o = begin; o < end; o++) {
        float *out = job.dest + o * area;
        for (int j = 0; j < area; j++)
            out[j] = index < 8 ? 0 : l->bias[o];
        for (int i = 0; i < l->in; i++) {
            const float *in = job.src + i * w * h;
            const float *k = l->weights + (o * l->in + i) * l->k * l->k;
            if (l->k == 1) {
                for (int j = 0; j < area; j++)
                    out[j] += in[j] * k[0];
                continue;
            }
            for (int y = 0; y < oh; y++) {
                int cy = y * st;
                int x = 0;
                if (cy >= dil && cy + dil < h) {
                    const float *mid = in + cy * w;
                    const float *top = mid - dil * w, *bottom = mid + dil * w;
                    for (x = (dil + st - 1) / st; x * st + dil < w; x++) {
                        const int m = x * st, j = y * ow + x;
                        float z = out[j];
                        z += top[m - dil] * k[0];
                        z += top[m] * k[1];
                        z += top[m + dil] * k[2];
                        z += mid[m - dil] * k[3];
                        z += mid[m] * k[4];
                        z += mid[m + dil] * k[5];
                        z += bottom[m - dil] * k[6];
                        z += bottom[m] * k[7];
                        z += bottom[m + dil] * k[8];
                        out[j] = z;
                    }
                }
                for (int edge = 0; edge < ow; edge++) {
                    if (x > 0 && edge == (dil + st - 1) / st) {
                        edge = x;
                        if (edge >= ow)
                            break;
                    }
                    float z = out[y * ow + edge];
                    for (int ky = 0; ky < 3; ky++) {
                        int yy = cy + (ky - 1) * dil;
                        if ((unsigned)yy >= (unsigned)h)
                            continue;
                        for (int kx = 0; kx < 3; kx++) {
                            int xx = edge * st + (kx - 1) * dil;
                            if ((unsigned)xx < (unsigned)w)
                                z += in[yy * w + xx] * k[ky * 3 + kx];
                        }
                    }
                    out[y * ow + edge] = z;
                }
            }
        }
    }
    const int n = area * (end - begin);
    float *v = job.dest + begin * area;
    if (index < 8) {
        float sum = 0, var = 0;
        for (int j = 0; j < n; j += 32) {
            float part = 0;
            for (int m = 0; m < 32; m++)
                part += v[j + m];
            sum += part;
        }
        float mean = sum / n;
        for (int j = 0; j < n; j += 32) {
            float part = 0;
            for (int m = 0; m < 32; m++) {
                float delta = v[j + m] - mean;
                part += delta * delta;
            }
            var += part;
        }
        const float inv = 1.f / sqrtf(var / n + 1e-5f);
        for (int o = begin; o < end; o++) {
            float *row = job.dest + o * area;
            const float scale = l->gamma[o] * inv;
            for (int j = 0; j < area; j++)
                row[j] = silu((row[j] - mean) * scale + l->bias[o]);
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
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++)
                to[(ch * h + y) * w + x] += from[(ch * (h / 2) + y / 2) * (w / 2) + x / 2];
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

int infer(const uint8_t *rgb, Box *boxes) {
    for (int i = 0; i < INPUT_N; i++)
        input[i] = rgb[i] * (1.f / 255);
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
