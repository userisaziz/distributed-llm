import test from "node:test";
import assert from "node:assert/strict";
import { Qwen3LayerShardDO } from "../runtime/distributed/qwen3-shard-do.mjs";

test("pruneSessions releases abandoned shard KV sessions after the idle TTL", () => {
  const shard = new Qwen3LayerShardDO({}, { SESSION_TTL_MS: 10000 });
  shard.sessions.set("stale", { lastActivity: 1000, kv: {} });
  shard.sessions.set("active", { lastActivity: 9500, kv: {} });
  const removed = shard.pruneSessions(12000);
  assert.equal(removed, 1);
  assert.equal(shard.sessions.has("stale"), false);
  assert.equal(shard.sessions.has("active"), true);
});

test("pruneSessions safely removes legacy sessions without timestamps", () => {
  const shard = new Qwen3LayerShardDO({}, {});
  shard.sessions.set("legacy", { lastPosition: 2, kv: {} });
  assert.equal(shard.pruneSessions(20000), 1);
  assert.equal(shard.sessions.size, 0);
});

test("pruneSessions keeps active sessions and defaults to a two-minute TTL", () => {
  const shard = new Qwen3LayerShardDO({}, {});
  shard.sessions.set("active", { lastActivity: 119000, kv: {} });
  assert.equal(shard.pruneSessions(120000), 0);
  assert.equal(shard.sessions.size, 1);
});

// Keep this fix on a CI-enabled feature branch.

test("binary hidden-state requests round-trip without JSON arrays", async () => {
  const shard = new Qwen3LayerShardDO({}, { MAX_SESSIONS: "1" });
  shard.manifest = { hiddenSize: 2, contextLength: 8, runtimeContextLength: 8 };
  shard.load = async shardId => ({ shardId });
  shard.executor = { forward: ({ hidden }) => Float32Array.from(hidden, value => value + 0.5) };
  const input = new Uint8Array(8), view = new DataView(input.buffer);
  view.setFloat32(0, 1.25, true); view.setFloat32(4, -2, true);
  const request = new Request("https://shard/v1/layers/forward?shardId=0&sessionId=0123456789abcdef&position=0", {
    method: "POST", headers: { "content-type": "application/octet-stream" }, body: input
  });
  const response = await shard.fetch(request);
  assert.equal(response.status, 200);
  assert.equal(response.headers.get("content-type"), "application/octet-stream");
  const output = new DataView(await response.arrayBuffer());
  assert.equal(output.getFloat32(0, true), 1.75);
  assert.equal(output.getFloat32(4, true), -1.5);
});
test("binary hidden-state requests reject wrong widths and non-finite values", async () => {
  const shard = new Qwen3LayerShardDO({}, {});
  shard.manifest = { hiddenSize: 2, contextLength: 8, runtimeContextLength: 8 };
  shard.load = async shardId => ({ shardId });
  shard.executor = { forward: ({ hidden }) => hidden };
  const badWidth = await shard.fetch(new Request("https://shard/v1/layers/forward?shardId=0&sessionId=0123456789abcdef&position=0", {
    method: "POST", headers: { "content-type": "application/octet-stream" }, body: new Uint8Array(4)
  }));
  assert.equal(badWidth.status, 400);
  const values = new Float32Array([1, Number.NaN]);
  const nonFinite = await shard.fetch(new Request("https://shard/v1/layers/forward?shardId=0&sessionId=0123456789abcdef&position=0", {
    method: "POST", headers: { "content-type": "application/octet-stream" }, body: new Uint8Array(values.buffer)
  }));
  assert.equal(nonFinite.status, 400);
});


test("binary prefill batches preserve sequential positions and shard KV state", async () => {
  const shard = new Qwen3LayerShardDO({}, { MAX_SESSIONS: "1" });
  shard.manifest = { hiddenSize: 2, contextLength: 8, runtimeContextLength: 8 };
  shard.load = async shardId => ({ shardId });
  const positions = [];
  shard.executor = { forward: ({ hidden, position, kv }) => {
    positions.push(position);
    kv.count = (kv.count || 0) + 1;
    return Float32Array.from(hidden, value => value + position);
  }};
  const input = new Float32Array([1, 2, 3, 4]);
  const request = new Request("https://shard/v1/layers/forward?batch=1&shardId=0&sessionId=0123456789abcdef&position=0", {
    method: "POST", headers: { "content-type": "application/octet-stream" }, body: new Uint8Array(input.buffer)
  });
  const response = await shard.fetch(request);
  assert.equal(response.status, 200);
  assert.deepEqual(positions, [0, 1]);
  const output = new Float32Array(await response.arrayBuffer());
  assert.deepEqual(Array.from(output), [1, 2, 4, 5]);
  assert.equal(shard.sessions.get("0123456789abcdef").lastPosition, 1);
  assert.equal(shard.sessions.get("0123456789abcdef").kv.count, 2);
});

test("output projection endpoint scores one vocabulary chunk in the shard DO", async () => {
  const weights = new Uint8Array(16), view = new DataView(weights.buffer);
  [1, 2, 3, 4].forEach((value, index) => view.setFloat32(index * 4, value, true));
  const shard = new Qwen3LayerShardDO({}, {
    WEIGHTS: { get: async (key, options) => {
      assert.equal(key, "output/chunk-0.bin");
      assert.deepEqual(options, { range: { offset: 0, length: 16 } });
      return { arrayBuffer: async () => weights.buffer };
    }}
  });
  shard.manifest = {
    hiddenSize: 2,
    outputHead: { chunks: [{ objectKey: "output/chunk-0.bin", offset: 0, byteLength: 16, dtype: "F32", rowCount: 2, firstToken: 1 }] }
  };
  const input = new Uint8Array(8), inputView = new DataView(input.buffer);
  inputView.setFloat32(0, 2, true); inputView.setFloat32(4, 1, true);
  const response = await shard.fetch(new Request("https://shard/v1/output/project?chunkIndex=0", {
    method: "POST", headers: { "content-type": "application/octet-stream" }, body: input
  }));
  assert.equal(response.status, 200);
  assert.equal(response.headers.get("x-output-chunk"), "0");
  const output = new Float32Array(await response.arrayBuffer());
  assert.deepEqual(Array.from(output), [4, 10]);
});

test("output projection endpoint rejects invalid chunks and hidden-state widths", async () => {
  const shard = new Qwen3LayerShardDO({}, {});
  shard.manifest = { hiddenSize: 2, outputHead: { chunks: [] } };
  const unknown = await shard.fetch(new Request("https://shard/v1/output/project?chunkIndex=0", { method: "POST", body: new Uint8Array(8) }));
  assert.equal(unknown.status, 404);
  shard.manifest.outputHead.chunks.push({ objectKey: "chunk.bin", offset: 0, byteLength: 16, dtype: "F32", rowCount: 2, firstToken: 0 });
  const wrongWidth = await shard.fetch(new Request("https://shard/v1/output/project?chunkIndex=0", { method: "POST", body: new Uint8Array(4) }));
  assert.equal(wrongWidth.status, 400);
});
