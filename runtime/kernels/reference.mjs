function assertVector(v, name) {
  if (!(v instanceof Float32Array) && !Array.isArray(v)) throw new TypeError(name + " must be a Float32Array or number array");
}
export function rmsNorm(input, weight, epsilon = 1e-6) {
  assertVector(input, "input"); assertVector(weight, "weight");
  if (input.length !== weight.length || !input.length) throw new RangeError("RMSNorm vector sizes must match and be non-empty");
  if (!(epsilon > 0) || !Number.isFinite(epsilon)) throw new RangeError("epsilon must be positive and finite");
  let sum = 0;
  for (let i = 0; i < input.length; i++) sum += input[i] * input[i];
  const scale = 1 / Math.sqrt(sum / input.length + epsilon);
  const out = new Float32Array(input.length);
  for (let i = 0; i < input.length; i++) out[i] = input[i] * scale * weight[i];
  return out;
}
export function silu(input) {
  assertVector(input, "input");
  const out = new Float32Array(input.length);
  for (let i = 0; i < input.length; i++) out[i] = input[i] / (1 + Math.exp(-input[i]));
  return out;
}
export function softmax(input) {
  assertVector(input, "input");
  if (!input.length) throw new RangeError("softmax input must not be empty");
  let max = -Infinity;
  for (const x of input) { if (Number.isNaN(x)) throw new TypeError("softmax input contains NaN"); if (x > max) max = x; }
  const out = new Float32Array(input.length); let sum = 0;
  for (let i = 0; i < input.length; i++) { out[i] = Math.exp(input[i] - max); sum += out[i]; }
  if (!Number.isFinite(sum) || sum === 0) throw new RangeError("softmax normalization failed");
  for (let i = 0; i < out.length; i++) out[i] /= sum;
  return out;
}
export function applyRope(vector, position, headDim, theta = 10000) {
  assertVector(vector, "vector");
  if (!Number.isSafeInteger(position) || position < 0 || !Number.isSafeInteger(headDim) || headDim <= 0 || headDim % 2 || vector.length % headDim) throw new RangeError("invalid RoPE position or head dimensions");
  if (!(theta > 0) || !Number.isFinite(theta)) throw new RangeError("RoPE theta must be positive and finite");
  const out = new Float32Array(vector);
  for (let base = 0; base < vector.length; base += headDim) {
    for (let i = 0; i < headDim; i += 2) {
      const angle = position / Math.pow(theta, i / headDim), c = Math.cos(angle), s = Math.sin(angle);
      const x = vector[base + i], y = vector[base + i + 1];
      out[base + i] = x * c - y * s;
      out[base + i + 1] = x * s + y * c;
    }
  }
  return out;
}
// Reference GQA attention for one decode step. Cache entries are time-major K/V vectors.
export function groupedQueryAttention(query, keyCache, valueCache, { queryHeads, kvHeads, headDim, scale = 1 / Math.sqrt(headDim) } = {}) {
  assertVector(query, "query");
  if (!Array.isArray(keyCache) || !Array.isArray(valueCache) || !keyCache.length || keyCache.length !== valueCache.length) throw new RangeError("key/value caches must be non-empty and have equal lengths");
  if (![queryHeads, kvHeads, headDim].every(Number.isSafeInteger) || queryHeads <= 0 || kvHeads <= 0 || headDim <= 0 || queryHeads % kvHeads || headDim * queryHeads !== query.length) throw new RangeError("invalid GQA dimensions");
  const width = kvHeads * headDim;
  for (let t = 0; t < keyCache.length; t++) if (keyCache[t].length !== width || valueCache[t].length !== width) throw new RangeError("KV cache entry has incorrect width");
  const out = new Float32Array(query.length), group = queryHeads / kvHeads;
  const scores = new Float32Array(keyCache.length);
  for (let h = 0; h < queryHeads; h++) {
    const kvBase = Math.floor(h / group) * headDim, qBase = h * headDim;
    for (let t = 0; t < keyCache.length; t++) {
      let dot = 0; for (let d = 0; d < headDim; d++) dot += query[qBase + d] * keyCache[t][kvBase + d];
      scores[t] = dot * scale;
    }
    const probs = softmax(scores);
    for (let d = 0; d < headDim; d++) {
      let sum = 0; for (let t = 0; t < keyCache.length; t++) sum += probs[t] * valueCache[t][kvBase + d];
      out[qBase + d] = sum;
    }
  }
  return out;
}
export function linear(input, weights, outputSize, inputSize) {
  assertVector(input, "input"); assertVector(weights, "weights");
  if (!Number.isSafeInteger(outputSize) || !Number.isSafeInteger(inputSize) || outputSize <= 0 || inputSize <= 0 || input.length !== inputSize || weights.length !== outputSize * inputSize) throw new RangeError("linear projection dimensions do not match row-major [output,input] weights");
  const out = new Float32Array(outputSize);
  for (let o = 0; o < outputSize; o++) { let sum = 0; const base = o * inputSize; for (let i = 0; i < inputSize; i++) sum += weights[base + i] * input[i]; out[o] = sum; }
  return out;
}
