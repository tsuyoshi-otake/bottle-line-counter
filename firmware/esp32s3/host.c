// SPDX-License-Identifier: MIT
#include "main/counter.h"
#include <stdio.h>
#include <stdlib.h>

void parallel_channels(ChannelWork work) {
    work(0);
    work(1);
}
void parallel_pixels(ChannelWork work) { parallel_channels(work); }
int main(void) {
    FILE *file = fopen("frames.bin", "rb"), *weights = fopen("main/dense4.bin", "rb");
    uint32_t header[4];
    static uint8_t rgb[INPUT_N], model[MODEL_BYTES];
    static float scratch[WORK_FLOATS];
    if (!file || !weights || fread(header, sizeof header, 1, file) != 1 ||
        fread(model, sizeof model, 1, weights) != 1 || !load_dense(model, MODEL_BYTES, scratch))
        return 2;
    for (unsigned i = 0; i < header[1]; i++) {
        if (fread(rgb, sizeof rgb, 1, file) != 1)
            return 3;
        Box boxes[MAX_DET];
        int n = infer(rgb, boxes);
        printf("FRAME %u %d", i * header[2], n);
        for (int j = 0; j < n; j++)
            printf(" %.3f,%.3f,%.3f,%.3f,%.6f", boxes[j].x, boxes[j].y, boxes[j].w, boxes[j].h,
                   boxes[j].score);
        puts("");
        track(boxes, n, i * header[2], i * header[2] / (float)header[3]);
        print_tracks(i * header[2], n);
        print_events();
    }
    printf("END count=%u\n", counted());
    return 0;
}
