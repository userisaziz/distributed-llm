import test from "node:test";
import assert from "node:assert/strict";
import {sampleLogits} from "../runtime/distributed/qwen3-sampling.mjs";
import {Qwen3TextRuntime} from "../runtime/distributed/qwen3-text-runtime.mjs";
test("greedy sampling selects the maximum logit",()=>assert.equal(sampleLogits([0,4,2]),1));
test("top-k and top-p sampling is bounded and deterministic with injected RNG",()=>{
  assert.equal(sampleLogits([0,4,2],{temperature:1,topK:1,topP:1,random:()=>0.5}),1);
  assert.equal(sampleLogits([0,4,2],{temperature:1,topK:2,topP:0.01,random:()=>0.5}),1);
});
test("text runtime runs prefill then autoregressive decode",async()=>{
  const tokenizer={eosTokenId:9,encode:()=>[1,2],decode:ids=>String(ids[0])};
  const seen=[];
  const runtime=new Qwen3TextRuntime({tokenizer,embedToken:async id=>new Float32Array([id]),forwardLayers:async(x,{position})=>{seen.push(position);return x;},finalNorm:async x=>x,projectLogits:async()=>new Float32Array([0,2,0])});
  const chunks=[];for await(const item of runtime.generate({prompt:"x",maxNewTokens:2}))chunks.push(item);
  assert.deepEqual(chunks.map(x=>x.tokenId),[1,1]);assert.deepEqual(seen,[0,1,2]);
});

test("text runtime rejects prompts that exceed the model context",async()=>{
  const tokenizer={encode:()=>[1,2,3],decode:ids=>String(ids[0])};
  const runtime=new Qwen3TextRuntime({tokenizer,embedToken:async()=>new Float32Array([0]),forwardLayers:async x=>x,finalNorm:async x=>x,projectLogits:async()=>new Float32Array([1])});
  await assert.rejects(async()=>{for await(const _ of runtime.generate({prompt:"long",maxNewTokens:2,maxContextLength:4})){}},/exceeds the model context limit/);
});
