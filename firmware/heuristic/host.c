// SPDX-License-Identifier: MIT
#include "output.h"
#include <stdlib.h>
static unsigned char rgb[512*192*3];
int main(int argc,char **argv){
    if(argc!=2)return 2;
    FILE *f=fopen(argv[1],"rb");
    unsigned header[4];
    if(!f||fread(header,4,4,f)!=4||header[0]!=0x354c5442||(header[2]!=5&&header[2]!=1)||header[3]!=25)return 2;
    for(unsigned k=0;k<header[1];k++){
        if(fread(rgb,1,sizeof rgb,f)!=sizeof rgb)return 3;
        scan(rgb,0);scan(rgb,1);finish(k*header[2]*40);
        emit(k*header[2]);
    }
    printf("RESULT frames=%u count=%d\n",header[1],total);
    return fclose(f);
}
