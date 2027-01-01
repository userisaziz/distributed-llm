import { registerArchitecture } from "./registry.mjs";
const qwen3 = {
  validate(manifest) {
    const d = manifest.dimensions;
    if (manifest.architecture !== "qwen3") throw new TypeError("Qwen3 adapter received a different architecture");
    if (d.attentionHeads % d.kvHeads !== 0) throw new TypeError("Qwen3 GQA requires attentionHeads divisible by kvHeads");
    if (d.headDim * d.attentionHeads <= 0) throw new TypeError("invalid Qwen3 attention projection dimensions");
    return { groupedQueryAttention: d.kvHeads < d.attentionHeads, queryGroups: d.attentionHeads / d.kvHeads, queryProjectionSize: d.attentionHeads * d.headDim, kvProjectionSize: 2 * d.kvHeads * d.headDim };
  },
  planLayer(layerIndex, manifest) {
    if (!Number.isSafeInteger(layerIndex) || layerIndex < 0 || layerIndex >= manifest.dimensions.layers) throw new RangeError("layer index outside model");
    return [
      { op: "rmsnorm", input: "hidden", weights: "input_layernorm" },
      { op: "qkv_projection", layout: "qwen3-gqa", queryHeads: manifest.dimensions.attentionHeads, kvHeads: manifest.dimensions.kvHeads, headDim: manifest.dimensions.headDim },
      { op: "rmsnorm", target: "query", weights: "q_norm" }, { op: "rmsnorm", target: "key", weights: "k_norm" },
      { op: "rope", position: "absolute" }, { op: "causal_attention", cache: "session-kv" },
      { op: "residual_add" }, { op: "rmsnorm", weights: "post_attention_layernorm" },
      { op: "mlp_gate_up", activation: "silu" }, { op: "mlp_down" }, { op: "residual_add" }
    ];
  }
};
registerArchitecture("qwen3", qwen3);
export default qwen3;
