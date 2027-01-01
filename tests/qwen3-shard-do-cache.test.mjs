import test from "node:test";
import assert from "node:assert/strict";
import { Qwen3LayerShardDO } from "../runtime/distributed/qwen3-shard-do.mjs";

function makeRequest() {
  const hidden = new Uint8Array(4);
  new DataView(hidden.buffer).setFloat32(0, 4, true);
  return new Request("https://qwen3-shard/v1/output/project?chunkIndex=0", {
    method: "POST",
    headers: { "content-type": "application/octet-stream" },
    body: hidden
  });
}

function makeShard(weightBytes = 0) {
  let reads = 0;
  const weights = new Uint8Array(8);
  const view = new DataView(weights.buffer);
  view.setFloat32(0, 2, true);
  view.setFloat32(4, 3, true);
  const env = {
    MODEL_MANIFEST_KEY: "manifest.json",
    WEIGHTS: {
      async get(key) {
        reads++;
        assert.equal(key, "output-chunk");
        return { async arrayBuffer() { return weights.buffer; } };
      }
    }
  };
  const shard = new Qwen3LayerShardDO({}, env);
  shard.manifest = {
    hiddenSize: 1,
    outputHead: { chunks: [{ objectKey: "output-chunk", dtype: "F32", firstToken: 0, rowCount: 2, byteLength: 8 }] }
  };
  shard.loaded = { weightBytes };
  return { shard, reads: () => reads };
}

test("output projection caches a chunk when the shard memory budget allows it", async () => {
  const { shard, reads } = makeShard();
  const first = await shard.fetch(makeRequest());
  const second = await shard.fetch(makeRequest());
  assert.equal(first.headers.get("x-output-weight-cache"), "stored");
  assert.equal(second.headers.get("x-output-weight-cache"), "hit");
  assert.deepEqual(
    [new DataView(await first.arrayBuffer()).getFloat32(0, true), new DataView(await second.arrayBuffer()).getFloat32(4, true)],
    [8, 12]
  );
  assert.equal(reads(), 1);
});

test("output projection skips caching when shard weights consume the memory budget", async () => {
  const { shard, reads } = makeShard(100 * 1024 * 1024);
  const first = await shard.fetch(makeRequest());
  const second = await shard.fetch(makeRequest());
  assert.equal(first.headers.get("x-output-weight-cache"), "bypass-memory-budget");
  assert.equal(second.headers.get("x-output-weight-cache"), "bypass-memory-budget");
  assert.equal(reads(), 2);
});
