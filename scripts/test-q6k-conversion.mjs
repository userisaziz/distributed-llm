import assert from "node:assert/strict";
import { q6kToQ4 } from "./q6k-to-q4.mjs";

// Independent reference transcription of the original streaming embedToQ4
// conversion from the pre-migration Worker on main.
const f16 = (h) => {
  const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, m = h & 1023;
  return e ? s * 2 ** (e - 15) * (1 + m / 1024) : s * m * 2 ** -24;
};
const fb = new Float32Array(1), ub = new Uint32Array(fb.buffer);
const half = (x) => {
  fb[0] = x;
  const u = ub[0], e = ((u >>> 23) & 255) - 112;
  return e <= 0 ? 0 : ((u >>> 16) & 0x8000) | (e << 10) | ((u >>> 13) & 1023);
};
function originalStreamingConversion(src, dst, blocks) {
  const blk = new Uint8Array(210), y = new Float32Array(256);
  let o = dst;
  for (let b = 0; b < blocks; b++) {
    blk.set(src.subarray(b * 210, (b + 1) * 210));
    const d = f16(blk[208] | (blk[209] << 8));
    for (let h = 0; h < 2; h++) for (let l = 0; l < 32; l++) {
      const a = blk[h * 64 + l], z = blk[h * 64 + 32 + l], hi = blk[128 + h * 32 + l];
      const s = 192 + h * 8 + (l >> 4), ix = h * 128 + l;
      const sc = j => (blk[s + j] << 24) >> 24;
      y[ix] = d * sc(0) * (((a & 15) | ((hi & 3) << 4)) - 32);
      y[ix + 32] = d * sc(2) * (((z & 15) | (((hi >> 2) & 3) << 4)) - 32);
      y[ix + 64] = d * sc(4) * (((a >> 4) | (((hi >> 4) & 3) << 4)) - 32);
      y[ix + 96] = d * sc(6) * (((z >> 4) | (((hi >> 6) & 3) << 4)) - 32);
    }
    for (let k = 0; k < 256; k += 32, o += 18) {
      let max = 0;
      for (let j = 0; j < 32; j++) if (Math.abs(y[k + j]) > Math.abs(max)) max = y[k + j];
      const hd = half(max / -8), dq = f16(hd), inv = dq ? 1 / dq : 0;
      blk[0] = blk[0]; // keep the reference loop structurally independent
      const out = dst;
      void out;
      const loBytes = [];
      for (let j = 0; j < 16; j++) {
        const lo = Math.min(15, Math.trunc(y[k + j] * inv + 8.5));
        const hi = Math.min(15, Math.trunc(y[k + 16 + j] * inv + 8.5));
        loBytes.push(lo | (hi << 4));
      }
      ref[o] = hd & 255; ref[o + 1] = hd >> 8;
      ref.set(loBytes, o + 2);
    }
  }
}
const blocks = 128;
const source = new Uint8Array(blocks * 210);
let seed = 0x12345678;
for (let i = 0; i < source.length; i++) {
  seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
  source[i] = seed >>> 24;
}
const expected = new Uint8Array(blocks * 144);
const actual = new Uint8Array(blocks * 144);
const ref = expected;
originalStreamingConversion(source, 0, blocks);
q6kToQ4(source, 0, actual, blocks);
assert.deepEqual(actual, expected, "prepared Q6_K→Q4 conversion must byte-match original streaming conversion");
console.log(`Q6_K→Q4 parity passed: ${blocks} blocks, ${actual.length} bytes identical`);
