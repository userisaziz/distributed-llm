/*
 * Batched Q4_0 matmul for the exact four-row packed layout produced by
 * workers/lfm-a/n.wasm::repack().
 *
 * For each group of four output rows and each 32-column block, the 72-byte
 * record is: four little-endian FP16 scales, then four 16-byte nibble rows.
 * Inputs are row-major [batch, in_cols]; outputs are [batch, out_rows].
 * This deliberately computes against FP32 activations, avoiding a second
 * activation quantization pass while preserving the stored Q4_0 weights.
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
  if(!weights||!input||!output||out_rows<=0||in_cols<=0||batch<=0||
     (in_cols&31)||(out_rows&3)) return;
  const int blocks=in_cols/32;
  const size_t group_stride=(size_t)blocks*72u;
  for(int b=0;b<batch;b++) {
    const float *x=input+(size_t)b*in_cols;
    float *y=output+(size_t)b*out_rows;
    for(int g=0;g<out_rows/4;g++) {
      const uint8_t *group=weights+(size_t)g*group_stride;
      float sums[4]={0,0,0,0};
      for(int k=0;k<blocks;k++) {
        const uint8_t *p=group+(size_t)k*72u;
        for(int r=0;r<4;r++) {
          const uint8_t *q=p+8+r*16;
          uint16_t h=(uint16_t)p[r*2]|((uint16_t)p[r*2+1]<<8);
          const float scale=f16_to_f32(h);
          float dot=0.0f;
          for(int j=0;j<16;j++) {
            dot+=((float)(q[j]&15u)-8.0f)*x[(size_t)k*32+j];
            dot+=((float)(q[j]>>4)-8.0f)*x[(size_t)k*32+j+16];
          }
          sums[r]+=scale*dot;
        }
      }
      for(int r=0;r<4;r++) y[g*4+r]=sums[r];
    }
  }
}
