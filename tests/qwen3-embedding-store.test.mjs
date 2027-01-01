import test from "node:test";
import assert from "node:assert/strict";
import { Qwen3EmbeddingStore } from "../runtime/distributed/qwen3-output.mjs";

test("embedding getMany fetches each touched R2 chunk once and preserves token order", async () => {
  let calls = 0;
  const bytes = new Uint8Array(12);
  const view = new DataView(bytes.buffer);
  view.setFloat32(0, 10, true);
  view.setFloat32(4, 20, true);
  view.setFloat32(8, 30, true);
  const bucket = {
    async get(key, options) {
      calls++;
      assert.equal(key, "embedding-chunk-0");
      assert.equal(options, undefined);
      return { async arrayBuffer() { return bytes.buffer; } };
    }
  };
  const store = new Qwen3EmbeddingStore({
    bucket,
    descriptor: { dtype: "F32", chunks: [{ objectKey: "embedding-chunk-0", firstToken: 0, rowCount: 3, byteLength: 12 }] },
    hiddenSize: 1,
    vocabSize: 3
  });
  const rows = await store.getMany([2, 0, 2, 1]);
  assert.deepEqual(rows.map(row => row[0]), [30, 10, 30, 20]);
  assert.equal(calls, 1);
});

test("embedding getMany rejects token ids outside the vocabulary", async () => {
  const store = new Qwen3EmbeddingStore({
    bucket: { get: async () => { throw new Error("must not fetch"); } },
    descriptor: { dtype: "F32", chunks: [] },
    hiddenSize: 1,
    vocabSize: 2
  });
  await assert.rejects(() => store.getMany([2]), /embedding token id out of range/);
});
