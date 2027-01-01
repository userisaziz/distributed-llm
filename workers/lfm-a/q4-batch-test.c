#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "q4-batch.c"

static void put_f16_one(uint8_t *p) { p[0]=0x00; p[1]=0x3c; }

int main(void) {
  enum { R=8, C=96, B=5, NB=C/32 };
  uint8_t canonical[R*NB*18], packed[(R/4)*NB*72];
  float x[B*C], y[B*R];
  for(int r=0;r<R;r++) for(int k=0;k<NB;k++) {
    uint8_t *p=canonical+(r*NB+k)*18;
    put_f16_one(p);
    for(int j=0;j<16;j++) p[2+j]=(uint8_t)((r*31+k*17+j*3)&255);
  }
  /* Reproduce n.wasm::repack: four scales, then four packed nibble rows. */
  for(int g=0;g<R/4;g++) for(int k=0;k<NB;k++) {
    uint8_t *dst=packed+(g*NB+k)*72;
    for(int r=0;r<4;r++) {
      const uint8_t *src=canonical+((g*4+r)*NB+k)*18;
      memcpy(dst+r*2,src,2);
      memcpy(dst+8+r*16,src+2,16);
    }
  }
  for(int i=0;i<B*C;i++) x[i]=(float)((i%29)-14)/9.0f;
  q4_matmul_batch(packed,x,y,R,C,B);
  for(int b=0;b<B;b++) for(int r=0;r<R;r++) {
    float ref=0.0f;
    const uint8_t *row=canonical+r*NB*18;
    for(int k=0;k<NB;k++) for(int j=0;j<16;j++) {
      uint8_t q=row[k*18+2+j];
      ref+=((float)(q&15u)-8.0f)*x[b*C+k*32+j];
      ref+=((float)(q>>4)-8.0f)*x[b*C+k*32+j+16];
    }
    assert(fabsf(ref-y[b*R+r])<1e-4f);
  }
  puts("Repacked Q4_0 batched kernel parity test passed");
}
