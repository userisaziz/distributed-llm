/*
 * Reconstructed, portable Q4_0 batched matrix-multiplication kernel.
 *
 * Layout matches the repository's prepared Q4_0 tensors:
 *   each 32-column block = little-endian fp16 scale + 16 packed bytes;
 *   low nibbles encode columns 0..15, high nibbles 16..31;
 *   stored values are signed offsets (nibble - 8).
 *
 * Inputs are row-major [batch, cols], outputs [batch, rows].
 * A single call reuses each weight block across all activation rows.
 */
#include <stdint.h>
#include <stddef.h>

static float f16_to_f32(uint16_t h) {
  uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1fu;
  uint32_t mant = h & 0x03ffu;
  uint32_t bits;
  if (exp == 0) {
    if (mant == 0) bits = sign;
    else {
      int e = -14;
      while ((mant & 0x0400u) == 0) { mant <<= 1; --e; }
      mant &= 0x03ffu;
      bits = sign | ((uint32_t)(e + 127) << 23) | (mant << 13);
    }
  } else if (exp == 31) {
    bits = sign | 0x7f800000u | (mant << 13);
  } else {
    bits = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  union { uint32_t u; float f; } v = { bits };
  return v.f;
}

/* Exported ABI: q4_matmul_batch(W, X, Y, out_rows, in_cols, batch). */
__attribute__((export_name("q4_matmul_batch")))
void q4_matmul_batch(const uint8_t *weights, const float *input,
                     float *output, int out_rows, int in_cols, int batch) {
  if (!weights || !input || !output || out_rows <= 0 ||
      in_cols <= 0 || batch <= 0 || (in_cols & 31)) return;
  const int blocks_per_row = in_cols / 32;
  const int bytes_per_row = blocks_per_row * 18;
  for (int b = 0; b < batch; ++b) {
    for (int r = 0; r < out_rows; ++r) {
      const uint8_t *row = weights + (size_t)r * bytes_per_row;
      const float *x = input + (size_t)b * in_cols;
      float sum = 0.0f;
      for (int k = 0; k < blocks_per_row; ++k) {
        const uint8_t *block = row + k * 18;
        const uint16_t scale_bits = (uint16_t)block[0] |
                                    ((uint16_t)block[1] << 8);
        const float scale = f16_to_f32(scale_bits);
        const uint8_t *packed = block + 2;
        const float *xx = x + k * 32;
        float dot = 0.0f;
        for (int j = 0; j < 16; ++j) {
          const uint8_t q = packed[j];
          dot += ((float)(q & 15u) - 8.0f) * xx[j];
          dot += ((float)(q >> 4) - 8.0f) * xx[j + 16];
        }
        sum += scale * dot;
      }
      output[(size_t)b * out_rows + r] = sum;
    }
  }
}
