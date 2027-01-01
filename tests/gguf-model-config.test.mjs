import test from "node:test";
import assert from "node:assert/strict";
import { deriveGGUFModelConfig } from "../runtime/formats/gguf-model-config.mjs";

const fixture = (architecture = "qwen3") => ({
  metadata: {
    "general.architecture": architecture,
    [architecture + ".block_count"]: 36,
    [architecture + ".embedding_length"]: 2560,
    [architecture + ".attention.head_count"]: 20,
    [architecture + ".attention.head_count_kv"]: 4,
    [architecture + ".context_length"]: 32768,
    [architecture + ".feed_forward_length"]: 9728,
    [architecture + ".rope.dimension_count"]: 128
  },
  tensors: [{name:"token_embd.weight"},{name:"blk.0.attn_q.weight"}]
});

test("normalizes Qwen3 GGUF metadata and identifies the current executor", () => {
  const config = deriveGGUFModelConfig(fixture());
  assert.equal(config.layerCount, 36);
  assert.equal(config.hiddenSize, 2560);
  assert.equal(config.headDim, 128);
  assert.equal(config.kvHeads, 4);
  assert.equal(config.executionAdapter, "qwen3");
  assert.equal(config.runnableByCurrentWorkerExecutor, true);
  assert.equal(config.tiedOutputEmbedding, true);
});

test("recognizes other decoder architectures without falsely claiming execution support", () => {
  const config = deriveGGUFModelConfig(fixture("llama"));
  assert.equal(config.recognizedArchitecture, true);
  assert.equal(config.executionAdapter, null);
  assert.equal(config.runnableByCurrentWorkerExecutor, false);
});

test("rejects inconsistent attention dimensions and missing architecture", () => {
  const bad = fixture();
  bad.metadata["qwen3.attention.head_count_kv"] = 6;
  assert.throws(() => deriveGGUFModelConfig(bad), /divisible/);
  assert.throws(() => deriveGGUFModelConfig({metadata:{},tensors:[]}), /general.architecture/);
});
