const FORMATS = new Set(["gguf", "safetensors", "prepared"]);
const TOKENIZERS = new Set(["sentencepiece", "bpe", "tiktoken", "qwen-bpe", "custom"]);
const positive = n => Number.isSafeInteger(n) && n > 0;
export function validateManifest(m) {
  const errors = [];
  if (!m || typeof m !== "object" || Array.isArray(m)) return ["manifest must be an object"];
  if (m.schemaVersion !== 1) errors.push("schemaVersion must be 1");
  for (const k of ["modelId", "architecture", "quantization"]) if (typeof m[k] !== "string" || !m[k].trim()) errors.push(k + " must be a non-empty string");
  if (!FORMATS.has(m.format)) errors.push("unsupported format: " + m.format);
  if (!m.tokenizer || !TOKENIZERS.has(m.tokenizer.format) || typeof m.tokenizer.artifact !== "string" || !m.tokenizer.artifact) errors.push("invalid tokenizer descriptor");
  const d = m.dimensions || {};
  for (const k of ["layers", "hiddenSize", "attentionHeads", "kvHeads", "headDim", "intermediateSize", "vocabSize"]) if (!positive(d[k])) errors.push("dimensions." + k + " must be a positive integer");
  if (positive(d.attentionHeads) && positive(d.kvHeads) && d.attentionHeads % d.kvHeads !== 0) errors.push("attentionHeads must be divisible by kvHeads for grouped-query attention");
  if (!positive(m.contextLength)) errors.push("contextLength must be a positive integer");
  if (!Array.isArray(m.tensors)) errors.push("tensors must be an array");
  else {
    const names = new Set();
    for (const [i, t] of m.tensors.entries()) {
      if (!t || typeof t.name !== "string" || !t.name || names.has(t.name)) errors.push("tensors[" + i + "] has missing or duplicate name");
      else names.add(t.name);
      if (!Array.isArray(t.shape) || !t.shape.length || !t.shape.every(positive)) errors.push("tensors[" + i + "].shape must contain positive dimensions");
      if (typeof t.dtype !== "string" || !t.dtype) errors.push("tensors[" + i + "].dtype is required");
    }
  }
  if (!Array.isArray(m.shards) || !m.shards.length) errors.push("shards must be a non-empty array");
  else {
    const ids = new Set();
    for (const [i, s] of m.shards.entries()) {
      if (!Number.isSafeInteger(s.id) || s.id < 0 || ids.has(s.id)) errors.push("shards[" + i + "] has invalid or duplicate id");
      ids.add(s.id);
      if (!positive(s.weightBytes)) errors.push("shards[" + i + "].weightBytes must be positive");
    }
  }
  return errors;
}
export function assertManifest(manifest) {
  const errors = validateManifest(manifest);
  if (errors.length) throw new TypeError("Invalid model manifest: " + errors.join("; "));
  return Object.freeze(structuredClone(manifest));
}
