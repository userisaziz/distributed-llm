import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { assertManifest, validateManifest } from "../runtime/model-manifest.mjs";
import { getArchitecture, listArchitectures } from "../runtime/architectures/registry.mjs";
import "../runtime/architectures/qwen3.mjs";
import "../runtime/architectures/llama-family.mjs";
import { estimateKvBytes, planCapacity, planLayerShards } from "../runtime/planner.mjs";
import { ModelScheduler } from "../runtime/scheduler.mjs";
import { SessionStore } from "../runtime/session-store.mjs";
import { parseChatCompletionRequest } from "../runtime/api/openai-compatible.mjs";
const qwen = JSON.parse(await readFile(new URL("../examples/qwen3-4b-q4km.manifest.json", import.meta.url)));
test("Qwen3 example manifest validates and adapter plans GQA", () => {
  assert.deepEqual(validateManifest(qwen), []);
  assert.equal(assertManifest(qwen).modelId, "Qwen3-4B-Q4_K_M");
  assert.deepEqual(getArchitecture("qwen3").validate(qwen), { groupedQueryAttention: true, queryGroups: 4, queryProjectionSize: 4096, kvProjectionSize: 2048 });
  assert.equal(getArchitecture("qwen3").planLayer(0, qwen)[4].op, "rope");
  assert.deepEqual(listArchitectures(), ["llama","mistral","qwen2","qwen3"]);
});
test("manifest rejects invalid GQA dimensions", () => { const bad = structuredClone(qwen); bad.dimensions.kvHeads = 7; assert.ok(validateManifest(bad).some(x => x.includes("divisible"))); });
test("KV estimator and memory capacity planner", () => {
  assert.equal(estimateKvBytes({ layers:36, kvHeads:8, headDim:128, contextTokens:512 }), 75_497_472);
  const p = planCapacity({ isolateBytes:128*1024*1024, shardWeightBytes:50*1024*1024, runtimeReserveBytes:16*1024*1024, perSessionKvBytes:10*1024*1024 });
  assert.equal(p.maxResidentSessions, 6);
});
test("layer planner respects shard memory budget", () => {
  const p = planLayerShards({ layers:36, shardCount:2, layerBytes:20, maxShardBytes:200 });
  assert.equal(p.shardCount, 4); assert.ok(p.shards.every(s => s.estimatedBytes <= 200));
});
test("scheduler enforces active and queued bounds", async () => {
  const s = new ModelScheduler({ maxActive:1, maxQueued:1 }), release1 = await s.acquire(), second = s.acquire();
  await assert.rejects(s.acquire(), e => e.status === 429);
  release1(); const release2 = await second; assert.equal(s.stats.active, 1); release2(); assert.equal(s.stats.active, 0);
});
test("scheduler removes cancelled queued requests", async () => {
  const s = new ModelScheduler({ maxActive:1, maxQueued:2 }), release = await s.acquire(), controller = new AbortController(), queued = s.acquire({ signal:controller.signal });
  controller.abort(); await assert.rejects(queued, e => e.name === "AbortError"); assert.equal(s.stats.queued, 0); release();
});
test("OpenAI request parser normalizes request shape", () => {
  const r = parseChatCompletionRequest({ model:"qwen", messages:[{role:"user",content:"hi"}], max_tokens:32, stream:true });
  assert.equal(r.maxTokens,32); assert.equal(r.stream,true); assert.throws(() => parseChatCompletionRequest({model:"qwen",messages:[]}));
});

test("session store requires atomic create and isolates opaque IDs", async () => {
  const map = new Map(), storage = {
    get: async k => map.get(k) || null,
    put: async (k,v) => map.set(k,v),
    delete: async k => map.delete(k),
    createIfAbsent: async (k,v) => { if(map.has(k)) return false; map.set(k,v); return true; }
  };
  const store = new SessionStore({storage});
  await store.create("session_user_0001", {model:"qwen",kvRef:"kv-a"});
  assert.equal((await store.get("session_user_0001")).kvRef,"kv-a");
  await assert.rejects(store.create("session_user_0001",{model:"other"}),/already exists/);
  await assert.rejects(store.get("bad"),/invalid session id/);
});

test("Llama-family adapters validate common GQA model dimensions",()=>{
  const base={architecture:"llama",dimensions:{layers:2,hiddenSize:8,attentionHeads:4,kvHeads:2,headDim:2,intermediateSize:16,vocabSize:32}};
  const llama=getArchitecture("llama");
  assert.deepEqual(llama.validate(base),{groupedQueryAttention:true,queryGroups:2,queryProjectionSize:8,kvProjectionSize:8});
  assert.equal(llama.planLayer(0,{...base,contextLength:128})[3].op,"causal_attention");
  assert.ok(getArchitecture("mistral").planLayer(0,{...base,architecture:"mistral",slidingWindow:4096})[3].window===4096);
  assert.ok(getArchitecture("qwen2"));
});
