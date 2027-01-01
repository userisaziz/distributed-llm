/*
 * Reconstructed portable Q4_0 batched matrix-multiplication kernel.
 * Input weights use canonical GGML Q4_0 row-major blocks (18 bytes per 32 values).
 * Inputs are row-major [batch, cols], outputs are row-major [batch, rows].
 * Each weight block is reused across all activation rows in the batch.
 */
#include <stdint.h>
#include <stddef.h>

static float f16_to_f32(uint16_t h) {
  uint32_t sign=(uint32_t)(h&0x8000u)<<16, exp=(h>>10)&31u, mant=h&1023u, bits;
  if (!exp) {
    if (!mant) bits=sign;
    else { int e=-14; while (!(mant&1024u)){mant<<=1;--e;} mant&=1023u;
      bits=sign|((uint32_t)(e+127)<<23)|(mant<<13); }
  } else if (exp==31) bits=sign|0x7f800000u|(mant<<13);
  else bits=sign|((exp+112u)<<23)|(mant<<13);
  union { uint32_t u; float f; } v={bits}; return v.f;
}
#ifdef __wasm__
__attribute__((export_name("q4_matmul_batch")))
#endif
void q4_matmul_batch(const uint8_t *weights,const float *input,float *output,
                     int out_rows,int in_cols,int batch) {
  if(!weights||!input||!output||out_rows<=0||in_cols<=0||batch<=0||(in_cols&31)) return;
  const int blocks=in_cols/32, stride=blocks*18;
  for(int b=0;b<batch;b++) for(int r=0;r<out_rows;r++) {
    const uint8_t *row=weights+(size_t)r*stride;
    const float *x=input+(size_t)b*in_cols;
    float sum=0.0f;
    for(int k=0;k<blocks;k++) {
      const uint8_t *p=row+k*18;
      uint16_t hb=(uint16_t)p[0]|((uint16_t)p[1]<<8);
      float scale=f16_to_f32(hb), dot=0.0f;
      for(int j=0;j<16;j++) {
        uint8_t q=p[2+j];
        dot+=((float)(q&15u)-8.0f)*x[k*32+j];
        dot+=((float)(q>>4)-8.0f)*x[k*32+j+16];
      }
      sum+=scale*dot;
    }
    output[(size_t)b*out_rows+r]=sum;
  }
}
