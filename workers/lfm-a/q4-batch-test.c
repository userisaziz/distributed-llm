#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include "q4-batch.c"

int main(void) {
  enum { R=7, C=64, B=5, NB=C/32 };
  uint8_t w[R*NB*18]; float x[B*C], y[B*R];
  for (int i=0;i<R*NB;i++) {
    w[i*18]=0; w[i*18+1]=0x3c;
    for(int j=0;j<16;j++) w[i*18+2+j]=(uint8_t)((i+j*3)&255);
  }
  for(int i=0;i<B*C;i++) x[i]=(float)((i%19)-9)/7.0f;
  q4_matmul_batch(w,x,y,R,C,B);
  for(int b=0;b<B;b++) for(int r=0;r<R;r++) {
    float ref=0; const uint8_t *row=w+r*NB*18;
    for(int k=0;k<NB;k++) for(int j=0;j<16;j++) {
      uint8_t q=row[k*18+2+j];
      ref += ((float)(q&15)-8)*x[b*C+k*32+j];
      ref += ((float)(q>>4)-8)*x[b*C+k*32+j+16];
    }
    assert(fabsf(ref-y[b*R+r]) < 1e-4f);
  }
  puts("Q4_0 batched kernel scalar-reference test passed");
}
