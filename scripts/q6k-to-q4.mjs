const f16 = (h) => { const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, m = h & 1023; return e ? s * 2 ** (e - 15) * (1 + m / 1024) : s * m * 2 ** -24; };
const fb = new Float32Array(1), ub = new Uint32Array(fb.buffer);
const half = (x) => { fb[0] = x; const u = ub[0], e = ((u >>> 23) & 255) - 112; return e <= 0 ? 0 : ((u >>> 16) & 0x8000) | (e << 10) | ((u >>> 13) & 1023); };
export function q6kToQ4(src, dst, u, blocks) {
  let o = dst;
  const blk = new Uint8Array(src.buffer, src.byteOffset, src.byteLength), y = new Float32Array(256);
  for (let b = 0; b < blocks; b++) {
    const at = b * 210, d = f16(blk[at + 208] | (blk[at + 209] << 8));
    for (let h = 0; h < 2; h++) for (let l = 0; l < 32; l++) {
      const a = blk[at + h * 64 + l], z = blk[at + h * 64 + 32 + l], hi = blk[at + 128 + h * 32 + l], s = at + 192 + h * 8 + (l >> 4), ix = h * 128 + l;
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
      u[o] = hd & 255; u[o + 1] = hd >> 8;
      for (let j = 0; j < 16; j++) {
        const lo = Math.min(15, Math.trunc(y[k + j] * inv + 8.5));
        const hi = Math.min(15, Math.trunc(y[k + 16 + j] * inv + 8.5));
        u[o + 2 + j] = lo | (hi << 4);
      }
    }
  }
}
