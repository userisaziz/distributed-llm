import { tensorByteLength } from "../formats/gguf.mjs";

const TYPE_IDS = Object.freeze({ F32: 0, F16: 1, Q4_K: 12, Q5_K: 13, Q6_K: 14, BF16: 30 });
const finiteNonNegative = n => typeof n === "number" && Number.isFinite(n) && n >= 0;

/**
 * Exact serialized byte count for a supported GGUF tensor representation.
 * Shape uses GGUF dimension order; element count is invariant to dimension order.
 */
export function estimateGGUFTensorBytes(shape, dtype) {
  const type = TYPE_IDS[dtype];
  if (type === undefined) throw new TypeError("unsupported GGUF dtype: " + dtype);
  return tensorByteLength(shape, type);
}

/**
 * Allocate a strict total-byte budget across tensors using measured per-option
 * KL divergence. This is a sparse multiple-choice knapsack with Pareto pruning.
 *
 * Input item: { name, sensitivity?, options: [{ dtype, bytes, klDivergence }] }
 * sensitivity scales measured KL for importance-weighted allocation.
 *
 * The allocator does not invent quality measurements or quantize tensors. A
 * calibration/compiler stage must provide measured KL values and exact bytes.
 */
export function allocateQuantizationBudget({ items, budgetBytes, maxStates = 100000 }) {
  if (!Array.isArray(items) || items.length === 0) throw new TypeError("items must be a non-empty array");
  if (!Number.isSafeInteger(budgetBytes) || budgetBytes <= 0) throw new RangeError("budgetBytes must be a positive safe integer");
  if (!Number.isSafeInteger(maxStates) || maxStates < 2) throw new RangeError("maxStates must be at least 2");

  const names = new Set();
  const normalized = items.map((item, index) => {
    if (!item || typeof item.name !== "string" || !item.name || names.has(item.name)) {
      throw new TypeError("item names must be non-empty and unique (item " + index + ")");
    }
    names.add(item.name);
    const sensitivity = item.sensitivity === undefined ? 1 : item.sensitivity;
    if (!finiteNonNegative(sensitivity)) throw new RangeError("invalid sensitivity for " + item.name);
    if (!Array.isArray(item.options) || item.options.length === 0) throw new TypeError("options are required for " + item.name);
    const seen = new Set();
    const options = item.options.map(option => {
      if (!option || typeof option.dtype !== "string" || !option.dtype || seen.has(option.dtype)) {
        throw new TypeError("option dtypes must be non-empty and unique for " + item.name);
      }
      seen.add(option.dtype);
      if (!Number.isSafeInteger(option.bytes) || option.bytes <= 0) throw new RangeError("invalid byte count for " + item.name + "/" + option.dtype);
      if (!finiteNonNegative(option.klDivergence)) throw new RangeError("invalid KL divergence for " + item.name + "/" + option.dtype);
      return { dtype: option.dtype, bytes: option.bytes, klDivergence: option.klDivergence,
        cost: option.klDivergence * sensitivity };
    }).filter(option => option.bytes <= budgetBytes);
    if (!options.length) throw new RangeError("no option for " + item.name + " fits the entire budget");
    return { name: item.name, options };
  });

  // state: exact bytes -> { bytes, cost, choices }. Keep only nondominated states.
  let states = [{ bytes: 0, cost: 0, choices: [] }];
  for (const item of normalized) {
    const byBytes = new Map();
    for (const state of states) for (const option of item.options) {
      const bytes = state.bytes + option.bytes;
      if (bytes > budgetBytes) continue;
      const cost = state.cost + option.cost;
      const old = byBytes.get(bytes);
      if (!old || cost < old.cost) byBytes.set(bytes, { bytes, cost, choices: [...state.choices, option] });
    }
    const sorted = [...byBytes.values()].sort((a, b) => a.bytes - b.bytes || a.cost - b.cost);
    states = [];
    let bestCost = Infinity;
    for (const state of sorted) {
      if (state.cost < bestCost) {
        states.push(state);
        bestCost = state.cost;
      }
    }
    if (states.length > maxStates) {
      throw new RangeError("allocator frontier exceeded maxStates; split the calibration set or use a larger planning budget");
    }
    if (!states.length) throw new RangeError("no feasible quantization plan fits budgetBytes");
  }

  states.sort((a, b) => a.cost - b.cost || a.bytes - b.bytes);
  const best = states[0];
  return {
    schemaVersion: 1,
    objective: "sensitivity_weighted_sum_kl",
    budgetBytes,
    totalBytes: best.bytes,
    remainingBytes: budgetBytes - best.bytes,
    estimatedWeightedKL: best.cost,
    selections: normalized.map((item, index) => ({
      name: item.name,
      dtype: best.choices[index].dtype,
      bytes: best.choices[index].bytes,
      measuredKL: best.choices[index].klDivergence,
      sensitivity: items[index].sensitivity ?? 1
    }))
  };
}

/** Greedy contiguous layer packing under explicit Worker memory limits. */
export function planGenericLayerShards({ layers, maxWeightBytes, memoryLimitBytes, runtimeReserveBytes = 48 * 1024 * 1024, maxLayersPerShard = 4 }) {
  if (!Array.isArray(layers) || !layers.length) throw new TypeError("layers must be a non-empty array");
  for (const [i, layer] of layers.entries()) {
    if (!layer || !Number.isSafeInteger(layer.weightBytes) || layer.weightBytes <= 0) {
      throw new RangeError("invalid weightBytes for layer " + i);
    }
  }
  for (const [key, value] of Object.entries({ maxWeightBytes, memoryLimitBytes, maxLayersPerShard })) {
    if (!Number.isSafeInteger(value) || value <= 0) throw new RangeError(key + " must be a positive safe integer");
  }
  if (!Number.isSafeInteger(runtimeReserveBytes) || runtimeReserveBytes < 0) throw new RangeError("invalid runtimeReserveBytes");
  const budgetBytes = Math.min(maxWeightBytes, memoryLimitBytes - runtimeReserveBytes);
  if (budgetBytes <= 0) throw new RangeError("runtime reserve consumes the Worker memory budget");

  const shards = [];
  let current = null;
  for (let i = 0; i < layers.length; i++) {
    const bytes = layers[i].weightBytes;
    if (bytes > budgetBytes) throw new RangeError("layer " + i + " exceeds shard budget; tensor parallelism or smaller quantization is required");
    if (!current || current.weightBytes + bytes > budgetBytes || current.layers.length >= maxLayersPerShard) {
      current = { id: shards.length, firstLayer: i, lastLayerExclusive: i, weightBytes: 0, layers: [] };
      shards.push(current);
    }
    current.layers.push(i);
    current.weightBytes += bytes;
    current.lastLayerExclusive = i + 1;
  }
  return { budgetBytes, shards };
}

export const GGUF_QUANTIZATION_TYPES = Object.freeze(Object.keys(TYPE_IDS));
