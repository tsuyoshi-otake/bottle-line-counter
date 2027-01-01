// SPDX-License-Identifier: MIT
#pragma once
// Position in tenths of a source pixel. q is an integer rank, not a probability.
typedef struct { int x,y,w,h,q,id,done,ms,cy; } Box;
extern Box box[12];
extern int n,total;
void scan(const unsigned char *p,int half);
void finish(int now);
void step(const unsigned char *image,int time_ms,int workers);
void setup_worker(void);
