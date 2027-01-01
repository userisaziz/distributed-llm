import { registerArchitecture } from "./registry.mjs";

function validateLlamaFamily(manifest, expected) {
  const d = manifest.dimensions;
  if (manifest.architecture !== expected) throw new TypeError("architecture adapter mismatch: " + expected);
  if (d.attentionHeads % d.kvHeads !== 0) throw new TypeError(expected + " requires attentionHeads divisible by kvHeads");
  if (d.hiddenSize !== d.attentionHeads * d.headDim) throw new TypeError(expected + " hiddenSize must equal attentionHeads * headDim");
  return { groupedQueryAttention: d.kvHeads < d.attentionHeads, queryGroups: d.attentionHeads / d.kvHeads, queryProjectionSize: d.hiddenSize, kvProjectionSize: 2 * d.kvHeads * d.headDim };
}
function makeAdapter(name, options = {}) {
  return {
    validate(manifest) { return validateLlamaFamily(manifest, name); },
    planLayer(layerIndex, manifest) {
      if (!Number.isSafeInteger(layerIndex) || layerIndex < 0 || layerIndex >= manifest.dimensions.layers) throw new RangeError("layer index outside model");
      const ops = [
        { op: "rmsnorm", input: "hidden", weights: "input_layernorm" },
        { op: "qkv_projection", layout: "separate-or-fused", queryHeads: manifest.dimensions.attentionHeads, kvHeads: manifest.dimensions.kvHeads, headDim: manifest.dimensions.headDim },
        { op: "rope", position: "absolute", theta: manifest.ropeTheta || 10000 },
        { op: "causal_attention", cache: "session-kv", groupedQuery: true },
        { op: "residual_add" },
        { op: "rmsnorm", weights: "post_attention_layernorm" },
        { op: "mlp_gate_up", activation: "silu" },
        { op: "mlp_down" },
        { op: "residual_add" }
      ];
      if (options.slidingWindow && manifest.slidingWindow) ops[3].window = manifest.slidingWindow;
      return ops;
    }
  };
}
// These adapters describe the shared Llama-style execution graph. Weight naming,
// tokenizer rules and model-specific variants are resolved by the loader.
for (const name of ["llama", "mistral", "qwen2"]) registerArchitecture(name, makeAdapter(name, { slidingWindow: name === "mistral" }));
