const ARCHITECTURES = new Set(["qwen3", "qwen2", "llama", "mistral", "gemma", "gemma2", "phi3", "deepseek2"]);
const positiveInt = n => Number.isSafeInteger(n) && n > 0;

function readPositive(metadata, key, fallback) {
  const value = metadata[key] ?? fallback;
  if (!positiveInt(value)) throw new TypeError("invalid or missing GGUF model metadata: " + key);
  return value;
}

/**
 * Normalize common decoder-only GGUF metadata without assuming tensor names
 * identify the architecture. Recognition is deliberately separate from the
 * execution-adapter support check.
 */
export function deriveGGUFModelConfig(parsed) {
  if (!parsed || !parsed.metadata || !Array.isArray(parsed.tensors)) throw new TypeError("parsed GGUF metadata and tensors are required");
  const metadata = parsed.metadata;
  const architecture = metadata["general.architecture"];
  if (typeof architecture !== "string" || !architecture) throw new TypeError("GGUF general.architecture is required");
  const prefix = architecture + ".";
  const get = (suffix, fallback) => metadata[prefix + suffix] ?? fallback;
  const layerCount = readPositive(metadata, prefix + "block_count");
  const hiddenSize = readPositive(metadata, prefix + "embedding_length");
  const attentionHeads = readPositive(metadata, prefix + "attention.head_count");
  const kvHeads = readPositive(metadata, prefix + "attention.head_count_kv", attentionHeads);
  const contextLength = readPositive(metadata, prefix + "context_length");
  if (hiddenSize % attentionHeads !== 0) throw new RangeError("embedding_length must be divisible by attention.head_count");
  if (attentionHeads % kvHeads !== 0) throw new RangeError("attention.head_count must be divisible by attention.head_count_kv");
  const headDim = hiddenSize / attentionHeads;
  const feedForwardSize = get("feed_forward_length", null);
  if (feedForwardSize !== null && !positiveInt(feedForwardSize)) throw new TypeError("invalid feed_forward_length");
  const ropeDimensionCount = get("rope.dimension_count", headDim);
  if (!positiveInt(ropeDimensionCount) || ropeDimensionCount > headDim) throw new RangeError("invalid rope.dimension_count");

  const recognized = ARCHITECTURES.has(architecture);
  const executor = architecture === "qwen3" ? "qwen3" : null;
  const names = new Set(parsed.tensors.map(t => t.name));
  const hasEmbedding = [...names].some(name => /(^|\.)token_embd\.weight$/.test(name));
  const hasOutput = names.has("output.weight");
  return {
    schemaVersion: 1,
    format: "GGUF",
    architecture,
    recognizedArchitecture: recognized,
    executionAdapter: executor,
    runnableByCurrentWorkerExecutor: executor === "qwen3",
    layerCount,
    hiddenSize,
    attentionHeads,
    kvHeads,
    headDim,
    feedForwardSize,
    contextLength,
    ropeDimensionCount,
    tiedOutputEmbedding: hasEmbedding && !hasOutput,
    tensorCount: parsed.tensors.length
  };
}
