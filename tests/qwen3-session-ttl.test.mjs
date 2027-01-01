import test from "node:test";
import assert from "node:assert/strict";
import { Qwen3LayerShardDO } from "../runtime/distributed/qwen3-shard-do.mjs";

test("default shard session TTL covers slow distributed prompt prefill", () => {
  const shard = new Qwen3LayerShardDO({}, {});
  shard.sessions.set("session_1234567890123456", {
    createdAt: 1_000,
    lastActivity: 1_000,
    kv: Object.create(null)
  });

  assert.equal(shard.pruneSessions(241_000), 0, "a session active four minutes ago must survive");
  assert.equal(shard.sessions.size, 1);
  assert.equal(shard.pruneSessions(901_001), 1, "an idle session older than fifteen minutes must expire");
  assert.equal(shard.sessions.size, 0);
});

test("SESSION_TTL_MS can override the default session lifetime", () => {
  const shard = new Qwen3LayerShardDO({}, { SESSION_TTL_MS: "30000" });
  shard.sessions.set("session_1234567890123456", {
    createdAt: 1_000,
    lastActivity: 1_000,
    kv: Object.create(null)
  });

  assert.equal(shard.pruneSessions(32_000), 1);
  assert.equal(shard.sessions.size, 0);
});
