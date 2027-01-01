import test from "node:test";
import assert from "node:assert/strict";
import { Qwen3LayerShardDO } from "../runtime/distributed/qwen3-shard-do.mjs";

function makeStorage() {
  const values = new Map();
  return {
    values,
    async get(key) { return values.get(key); },
    async put(key, value) { values.set(key, structuredClone(value)); },
    async delete(key) { return values.delete(key); }
  };
}

function makeShard(storage) {
  const shard = new Qwen3LayerShardDO({ storage }, { SESSION_TTL_MS: "900000", MAX_SESSIONS: "1" });
  shard.manifest = { hiddenSize: 1, runtimeContextLength: 32, contextLength: 32 };
  shard.loaded = { shardId: 0, modelId: "test", firstLayer: 0, lastLayerExclusive: 1, tensors: {}, weightBytes: 0 };
  shard.executor = {
    forward({ hidden, position, kv }) {
      const layer = (kv[0] ||= { k: [], v: [] });
      layer.k.push(new Float32Array([position]));
      layer.v.push(new Float32Array([hidden[0]]));
      return Float32Array.from([hidden[0] + 1]);
    }
  };
  return shard;
}

function batchRequest(sessionId, position, value) {
  const bytes = new Uint8Array(4);
  new DataView(bytes.buffer).setFloat32(0, value, true);
  return new Request("https://qwen3-shard/v1/layers/forward?batch=1&shardId=0&sessionId=" + sessionId + "&position=" + position, {
    method: "POST",
    headers: { "content-type": "application/octet-stream" },
    body: bytes
  });
}

function decodeRequest(sessionId, position, value) {
  const bytes = new Uint8Array(4);
  new DataView(bytes.buffer).setFloat32(0, value, true);
  return new Request("https://qwen3-shard/v1/layers/forward?shardId=0&sessionId=" + sessionId + "&position=" + position, {
    method: "POST",
    headers: { "content-type": "application/octet-stream" },
    body: bytes
  });
}

test("shard KV session survives Durable Object instance recreation", async () => {
  const storage = makeStorage();
  const sessionId = "session_1234567890123456";
  const firstInstance = makeShard(storage);
  const prefill = await firstInstance.fetch(batchRequest(sessionId, 0, 2));
  assert.equal(prefill.status, 200);
  assert.equal(firstInstance.sessions.size, 1);
  assert.equal(storage.values.size, 1);

  // Simulate Cloudflare evicting and recreating the Durable Object instance.
  const recreatedInstance = makeShard(storage);
  const decoded = await recreatedInstance.fetch(decodeRequest(sessionId, 1, 3));
  assert.equal(decoded.status, 200);
  assert.equal(new DataView(await decoded.arrayBuffer()).getFloat32(0, true), 4);
  assert.equal(recreatedInstance.sessions.get(sessionId).kv[0].k.length, 2);
  assert.equal(storage.values.size, 1);
});

test("closing a shard session removes its durable KV snapshot", async () => {
  const storage = makeStorage();
  const sessionId = "session_1234567890123456";
  const shard = makeShard(storage);
  await shard.fetch(batchRequest(sessionId, 0, 2));
  const response = await shard.fetch(new Request("https://qwen3-shard/v1/session/close", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ sessionId })
  }));
  assert.equal(response.status, 200);
  assert.equal(storage.values.size, 0);
});

test("replayed prefill batch returns cached output without executing KV twice", async () => {
  const storage = makeStorage();
  const sessionId = "session_1234567890123456";
  const shard = makeShard(storage);
  let calls = 0;
  const forward = shard.executor.forward;
  shard.executor.forward = args => { calls++; return forward(args); };

  const first = await shard.fetch(batchRequest(sessionId, 0, 2));
  const firstBytes = new Uint8Array(await first.arrayBuffer());
  const replay = await shard.fetch(batchRequest(sessionId, 0, 2));
  const replayBytes = new Uint8Array(await replay.arrayBuffer());

  assert.equal(replay.headers.get("x-idempotent-replay"), "1");
  assert.deepEqual(replayBytes, firstBytes);
  assert.equal(calls, 1);
  assert.equal(shard.sessions.get(sessionId).kv[0].k.length, 1);
});

test("replayed decode returns cached output without advancing KV twice", async () => {
  const storage = makeStorage();
  const sessionId = "session_1234567890123456";
  const shard = makeShard(storage);
  await shard.fetch(batchRequest(sessionId, 0, 2));
  let calls = 0;
  const forward = shard.executor.forward;
  shard.executor.forward = args => { calls++; return forward(args); };

  const first = await shard.fetch(decodeRequest(sessionId, 1, 3));
  const firstBytes = new Uint8Array(await first.arrayBuffer());
  const replay = await shard.fetch(decodeRequest(sessionId, 1, 3));
  const replayBytes = new Uint8Array(await replay.arrayBuffer());

  assert.equal(replay.headers.get("x-idempotent-replay"), "1");
  assert.deepEqual(replayBytes, firstBytes);
  assert.equal(calls, 1);
  assert.equal(shard.sessions.get(sessionId).kv[0].k.length, 2);
});
