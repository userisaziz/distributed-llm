import test from "node:test";
import assert from "node:assert/strict";
import { Qwen3TextRuntime } from "../runtime/distributed/qwen3-text-runtime.mjs";

test("runtime streams incremental token deltas and stops at EOS", async () => {
  let projections = 0;
  const tokenizer = {
    eosTokenId: 3,
    encode: () => [0],
    decode: ids => ids.map(String).join(""),
    createDecoder: () => ({ push: id => id === 1 ? "hello " : "", finish: () => "" })
  };
  const runtime = new Qwen3TextRuntime({
    tokenizer,
    embedToken: async id => new Float32Array([id]),
    forwardLayers: async hidden => hidden,
    finalNorm: hidden => hidden,
    projectLogits: async () => ++projections === 1 ? new Float32Array([0, 2, 0, 0]) : new Float32Array([0, 0, 0, 3])
  });
  const parts = [];
  for await (const part of runtime.generate({ prompt: "test", maxNewTokens: 5, maxContextLength: 8 })) parts.push(part);
  assert.deepEqual(parts.map(x => x.text), ["hello "]);
  assert.equal(parts[0].tokenId, 1);
  assert.equal(projections, 2);
});

test("runtime rejects prompts that exceed context before execution", async () => {
  const runtime = new Qwen3TextRuntime({
    tokenizer: { encode: () => [1, 2, 3], decode: () => "" },
    embedToken: async () => new Float32Array([0]),
    forwardLayers: async x => x,
    finalNorm: x => x,
    projectLogits: async () => new Float32Array([1])
  });
  await assert.rejects(async () => {
    for await (const _ of runtime.generate({ prompt: "too long", maxNewTokens: 2, maxContextLength: 4 })) {}
  }, /exceeds the model context limit/);
});


test("runtime batches prompt prefill and projects logits from the final prompt position", async () => {
  const batches = [];
  let projectedHidden = null;
  const runtime = new Qwen3TextRuntime({
    tokenizer: { eosTokenId: 3, encode: () => [0, 1, 2], decode: () => "" },
    embedToken: async id => new Float32Array([id]),
    forwardLayers: async hidden => hidden,
    finalNorm: hidden => { projectedHidden = hidden[0]; return hidden; },
    projectLogits: async () => new Float32Array([0, 0, 0, 4]),
    defaults: {
      prefillBatchSize: 2,
      prefillLayers: async (embeddings, { startPosition }) => {
        batches.push({ startPosition, values: embeddings.map(x => x[0]) });
        return embeddings.map(x => new Float32Array([x[0] + 10]));
      }
    }
  });
  const parts = [];
  for await (const part of runtime.generate({ prompt: "three tokens", maxNewTokens: 1, maxContextLength: 8 })) parts.push(part);
  assert.deepEqual(batches, [
    { startPosition: 0, values: [0, 1] },
    { startPosition: 2, values: [2] }
  ]);
  assert.equal(projectedHidden, 12);
  assert.deepEqual(parts, []);
});


test("runtime uses chunk-batched embedding lookup for prompt prefill", async () => {
  const batches = [];
  const runtime = new Qwen3TextRuntime({
    tokenizer: { eosTokenId: 3, encode: () => [1, 2, 3], decode: () => "" },
    embedToken: async () => { throw new Error("single-row embedding path should not be used for prefill"); },
    embedTokens: async ids => { batches.push([...ids]); return ids.map(id => new Float32Array([id])); },
    forwardLayers: async hidden => hidden,
    finalNorm: hidden => hidden,
    projectLogits: async () => new Float32Array([0, 0, 0, 4]),
    defaults: {
      prefillBatchSize: 2,
      prefillLayers: async embeddings => embeddings.map(x => x)
    }
  });
  for await (const _ of runtime.generate({ prompt: "three tokens", maxNewTokens: 1, maxContextLength: 8 })) {}
  assert.deepEqual(batches, [[1, 2], [3]]);
});
