// SPDX-License-Identifier: MIT
#include "core.h"
#include "rules.h"
// Two independent scans of the 512x192 planar RGB frame. No frame number,
// previous scene or known count is used by the detector.
Box box[12];
int n,total;
static int points[512];
void scan(const unsigned char *p,int half){
  int x,k;
  if(half){
    // Compare the observed neck texture with a sparse binary template.
    for(x=300;x<=492;x+=2){
      const unsigned char *v=p+98304+512*64+x;
      int s=0;
      for(k=0;k<N;k++)
        s+=v[R[k][0]]-v[R[k][1]]>R[k][2];
      points[x]=s;
    }
  }else{
    // Red dominance at cap height. The capping chuck hides the top.
    for(x=0;x<300;x++){
      int s=0;
      for(k=28;k<48;k+=2){
        int j=x+k*512;
        int a=p[j],b=p[j+98304],c=p[j+196608];
        s+=a-(b>c?b:c)>((x>=242&&x<266)?WEAK:RED);
      }
      points[x]=s;
    }
  }
}

static void add(int x,int q,int covered){
  if(n==12)return;
  // Perspective of the known belt. The chuck occludes the lower body.
  int left=x<221,middle=x>=221&&x<298;
  int w=left?41+(220-x)/17:middle?36:43;
  int t=left?27+x/38:middle?(covered?45:27):36+(x-300)/38;
  int b=left?179:middle?95:(x<338?167:181);
  int a=x-w/2;
  int r=a+w;
  if(a<0)a=0;
  if(r>512)r=512;
  Box *o=box+n++;
  o->x=(a+r)*18;
  o->w=(r-a)*36;
  o->y=2380+(b+t-18)*18;
  o->h=(b-t)*36;
  o->q=q;
}
// Fixed capacity. A track can survive a short disappearance.
typedef struct {int x,y,v,id,at,arm,cross,cy,done;} Track;
static Track tr[12];
static int last;
void finish(int now){
  int i,j,l=0,r=-10,sum=0;
  n=0;
  for(i=0;i<=304;i++){
    if(i<300&&points[i]>=2){
      if(!sum)l=i;
      r=i;
      sum+=points[i];
    }
    if(i-r==5&&sum){
      if((sum>=MINRED&&r-l>=4)||(!l&&points[0]>=EDGE)){
        int x=(l+r+1)/2;
        add(x+(270-x)/25-2,6000+(sum>100?100:sum)*39,sum<60);
      }
      sum=0;
    }
  }
  // Nonmaximum suppression along the lane, preferring the leftmost tie.
  for(i=300;i<=492;i+=2){
    int s=points[i];
    if(s<CUT)continue;
    for(j=i-28;j<i+30;j+=2)
      if(j>=300&&j<=492&&points[j]+(j<i)>s)break;
    if(j==i+30)add(i,s*10000/N,0);
  }
  for(i=0;i<n;i++){
    Box *o=box+i;
    int x=o->x,d=1280;
    Track *p=0,*free_slot=0;
    for(j=0;j<12;j++){
      Track *a=tr+j;
      int dt=now-a->at;
      if(!a->id||dt>1000){
        free_slot=a;
        continue;
      }
      if(dt<=0||x>a->x+430)continue;
      int g=a->x+a->v-x;
      if(g<0)g=-g;
      if(g<d){d=g;p=a;}
    }
    o->ms=o->done=o->id=0;
    if(!p){
      p=free_slot;
      if(!p)continue;
      p->id=++last;
      p->cross=p->done=p->arm=p->v=0;
    }else{
      int dx=x-p->x;
      p->v=(p->v+dx)/2;
      if(p->arm&&p->x>6528&&x<=6528){
        p->cross=p->at+(p->x-6528)*(now-p->at)/(-dx);
        p->cy=(p->y+(p->x-6528)*(o->y-p->y)/(-dx)+5)/10;
      }
    }
    if(x>=6615){p->arm=1;p->cross=0;}
    if(x<=6441&&p->arm&&p->cross&&!p->done&&p->cy>=270&&p->cy<=972){
      total++;
      p->done=1;
      o->ms=p->cross;
      o->cy=p->cy;
    }
    p->x=x;p->y=o->y;p->at=now;
    o->id=p->id;o->done=p->done;
  }
}
