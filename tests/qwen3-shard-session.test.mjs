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
