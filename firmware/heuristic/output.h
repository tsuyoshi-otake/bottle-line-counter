// SPDX-License-Identifier: MIT
#pragma once
#include <stdio.h>
#include "core.h"
// Telemetry only, no decisions, geometry conversion or matching.
static void emit(int frame) {
    int before=total;
    printf("FRAME %d %d",frame,n);
    for(int j=0;j<n;j++){
        Box *p=box+j;
        printf(" %d,%d,%d,%d,%d",p->x,p->y,p->w,p->h,p->q);
        before-=p->ms!=0;
    }
    printf("\nTRACK %d %d",frame,n);
    for(int j=0;j<n;j++)printf(" %d,%d",box[j].id,box[j].done);
    printf("\n");
    for(int j=0;j<n;j++)if(box[j].ms)
        printf("CROSS id=%d frame=%d at_ms=%d confirm_ms=%d y_px=%d count=%d\n",
               box[j].id,frame,box[j].ms,frame*40,box[j].cy,++before);
}
