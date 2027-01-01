// SPDX-License-Identifier: MIT
#pragma once
#include <stdint.h>

#define INPUT_N (512 * 192 * 3)
#define GRID_N (64 * 24)
#define MODEL_BYTES 4422
#define MAX_DET 32
typedef struct {
    float x, y, w, h, score;
} Box;
typedef void (*ChannelWork)(int lane);
void parallel_channels(ChannelWork work);
void parallel_pixels(ChannelWork work);
int load_dense(const uint8_t *model, unsigned size, float *work);
#define WORK_FLOATS (INPUT_N + 6 * 256 * 96)
_Static_assert(8 * 128 * 48 + 2 * 10 * 64 * 24 + 3 * 10 * 32 * 12 + 2 * 12 * 16 * 6 <= INPUT_N,
               "The later feature maps must fit in the retired RGB workspace.");
void print_tracks(int frame, int n);
int infer(const uint8_t *rgb, Box *boxes);
void track(const Box *boxes, int n, int frame, float time);
unsigned counted(void);
void print_events(void);
