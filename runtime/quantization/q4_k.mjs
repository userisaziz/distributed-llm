import { registerQuantization } from "./registry.mjs";

function halfToFloat(h) {
  const sign = (h & 0x8000) ? -1 : 1;
  const exp = (h >>> 10) & 31;
  const mant = h & 1023;
  if (exp === 0) return sign * Math.pow(2, -14) * (mant / 1024);
  if (exp === 31) return mant ? NaN : sign * Infinity;
  return sign * Math.pow(2, exp - 15) * (1 + mant / 1024);
}

function scaleMinK4(index, scales, offset) {
  if (index < 0 || index >= 8) throw new RangeError("Q4_K scale index outside block");
  if (index < 4) {
    return [scales[offset + index] & 0x3f, scales[offset + index + 4] & 0x3f];
  }
  return [
    (scales[offset + index + 4] & 0x0f) | ((scales[offset + index - 4] >>> 6) << 4),
    (scales[offset + index + 4] >>> 4) | ((scales[offset + index] >>> 6) << 4)
  ];
}

export const q4_k = {
  blockBytes: 144,
  valuesPerBlock: 256,
  validateTensor(t) {
    if (t.quantization !== "Q4_K" && t.dtype !== "Q4_K" && t.dtype !== "Q4_K_M") {
      throw new TypeError("Q4_K codec received non-Q4_K tensor");
    }
    if (!Array.isArray(t.shape) || !t.shape.length || t.shape[t.shape.length - 1] % 256 !== 0) {
      throw new RangeError("Q4_K row width must be divisible by 256");
    }
    return true;
  },
  decodeBlock(input, offset = 0) {
    const bytes = input instanceof Uint8Array ? input : new Uint8Array(input);
    if (!Number.isSafeInteger(offset) || offset < 0 || offset + 144 > bytes.byteLength) {
      throw new RangeError("Q4_K block outside input");
    }
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const d = halfToFloat(view.getUint16(offset, true));
    const dmin = halfToFloat(view.getUint16(offset + 2, true));
    const scales = bytes.subarray(offset + 4, offset + 16);
    const qs = bytes.subarray(offset + 16, offset + 144);
    const out = new Float32Array(256);
    for (let group = 0; group < 4; group++) {
      const [sc0, min0] = scaleMinK4(group * 2, scales, 0);
      const [sc1, min1] = scaleMinK4(group * 2 + 1, scales, 0);
      const d0 = d * sc0, m0 = dmin * min0;
      const d1 = d * sc1, m1 = dmin * min1;
      for (let i = 0; i < 32; i++) {
        const q0 = qs[group * 32 + i];
        const q1 = qs[group * 32 + i + 128];
        out[group * 64 + i] = d0 * (q0 & 0x0f) - m0;
        out[group * 64 + i + 32] = d0 * (q0 >>> 4) - m0;
        out[group * 64 + i + 64] = d1 * (q1 & 0x0f) - m1;
        out[group * 64 + i + 96] = d1 * (q1 >>> 4) - m1;
      }
    }
    return out;
  }
};

registerQuantization("Q4_K", q4_k);
