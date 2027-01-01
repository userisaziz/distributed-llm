export function f16(h) {
  const sign = (h & 0x8000) ? -1 : 1;
  const exponent = (h >>> 10) & 0x1f;
  const mantissa = h & 0x03ff;
  if (exponent === 0) return sign * mantissa * 2 ** -24;
  if (exponent === 0x1f) return mantissa === 0 ? sign * Infinity : NaN;
  return sign * 2 ** (exponent - 15) * (1 + mantissa / 1024);
}

// Keep this module isolated so the decoder can be tested independently in Node.js.

// IEEE-754 binary16 to JavaScript Number.
