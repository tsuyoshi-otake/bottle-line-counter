// SPDX-License-Identifier: MIT
// Small fixed-memory tracker for a single directional line, no list of expected events.
#include "counter.h"
#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct {
    int id, hits;
    Box last;
    float vx, vy, seen;
    bool updated, armed, pending, done;
    float crossing, crossing_y;
} Track;
static Track tracks[64];
static unsigned next_id, total;
static Track *assigned[MAX_DET];
// Export the association in FRAME order after timing. Unmatched candidates use ID zero.
void print_tracks(int frame, int n) {
    printf("TRACK %d %d", frame, n);
    for (int i = 0; i < n; ++i) {
        const Track *t = assigned[i];
        printf(" %d,%d", t ? t->id : 0, t && t->done);
    }
    printf("\n");
}
typedef struct {
    int id, frame;
    long at, confirmed, y;
    unsigned count;
} Event;
static Event events[MAX_DET];
static unsigned pending_count;
void print_events(void) {
    for (unsigned i = 0; i < pending_count; i++) {
        const Event *ev = events + i;
        printf("CROSS id=%d frame=%d at_ms=%ld confirm_ms=%ld y_px=%ld count=%u\n", ev->id,
               ev->frame, ev->at, ev->confirmed, ev->y, ev->count);
    }
    pending_count = 0;
}
unsigned counted(void) { return total; }

static float cost(const Track *t, Box b, float now, int low) {
    Box a = t->last;
    a.x += t->vx * (now - t->seen);
    a.y += t->vy * (now - t->seen);
    float ratio = fmaxf(fmaxf(a.w / b.w, b.w / a.w), fmaxf(a.h / b.h, b.h / a.h));
    float gate = fminf(80.f, 1.1f * sqrtf(a.w * a.w + a.h * a.h)) * (low ? .75f : 1.f);
    float dx = a.x - b.x, dy = a.y - b.y;
    float dist = sqrtf(dx * dx + dy * dy);
    if (ratio > 3 || dist > gate)
        return 100;
    float overlap_x = fminf(a.x + a.w / 2, b.x + b.w / 2) - fmaxf(a.x - a.w / 2, b.x - b.w / 2);
    float overlap_y = fminf(a.y + a.h / 2, b.y + b.h / 2) - fmaxf(a.y - a.h / 2, b.y - b.h / 2);
    float inter = fmaxf(0, overlap_x) * fmaxf(0, overlap_y);
    float iou = inter / (a.w * a.h + b.w * b.h - inter);
    return .48f * (1 - iou) + .47f * dist / gate + .05f * logf(ratio);
}

static void observe(Track *t, Box b, int frame, float now) {
    const float line = 652.8f, band = 8.64f;
    const float dt = now - t->seen;
    float alpha = t->hits == 1 ? 1.f : .7f;
    t->vx = alpha * (b.x - t->last.x) / dt + (1 - alpha) * t->vx;
    t->vy = alpha * (b.y - t->last.y) / dt + (1 - alpha) * t->vy;
    t->hits++;
    if (!t->done) {
        if (t->armed && t->last.x > line && b.x <= line) {
            float part = (t->last.x - line) / (t->last.x - b.x);
            t->crossing = t->seen + dt * part;
            t->crossing_y = t->last.y + (b.y - t->last.y) * part;
            t->pending = true;
        }
        if (b.x >= line + band) {
            t->armed = true;
            t->pending = false;
        } else if (b.x <= line - band && t->armed) {
            if (t->pending && t->crossing_y >= 270 && t->crossing_y <= 972) {
                t->done = true;
                total++;
                if (pending_count >= MAX_DET)
                    abort();
                events[pending_count++] = (Event){t->id,
                                                  frame,
                                                  lroundf(t->crossing * 1000),
                                                  lroundf(now * 1000),
                                                  lroundf(t->crossing_y),
                                                  total};
            }
            t->armed = false;
            t->pending = false;
        }
    }
    t->seen = now;
    t->last = b;
    t->updated = true;
}

void track(const Box *boxes, int n, int frame, float now) {
    for (int j = 0; j < n; ++j)
        assigned[j] = NULL;
    for (int i = 0; i < 64; i++) {
        if (now - tracks[i].seen > .80001f)
            tracks[i].id = 0;
        tracks[i].updated = false;
    }
    for (int pass = 0; pass < 2; pass++) {
        for (;;) {
            int ti = -1, di = -1;
            float best = 10;
            for (int i = 0; i < 64; i++) {
                Track *t = &tracks[i];
                if (!t->id || t->updated || (pass && t->hits < 2))
                    continue;
                for (int j = 0; j < n; j++) {
                    if (assigned[j] || ((boxes[j].score < .35f) != pass))
                        continue;
                    float c = cost(t, boxes[j], now, pass);
                    if (c < best) {
                        best = c;
                        ti = i;
                        di = j;
                    }
                }
            }
            if (ti < 0)
                break;
            observe(&tracks[ti], boxes[di], frame, now);
            assigned[di] = &tracks[ti];
        }
    }
    for (int j = 0; j < n; j++)
        if (!assigned[j] && boxes[j].score >= .35f) {
            int i = 0;
            while (i < 64 && tracks[i].id)
                i++;
            if (i == 64)
                abort();
            assigned[j] = &tracks[i];
            tracks[i] = (Track){.id = ++next_id, .hits = 1, .last = boxes[j], .seen = now};
        }
}
