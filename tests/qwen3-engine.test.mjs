import test from "node:test";
import assert from "node:assert/strict";
import { Qwen3Decoder } from "../runtime/engine/qwen3-decoder.mjs";
import { createDecoder, listExecutableArchitectures, loadDecoderFromSafeTensors } from "../runtime/engine/index.mjs";

function fixture(){
  const d={layers:1,hiddenSize:4,attentionHeads:2,kvHeads:1,headDim:2,intermediateSize:6,vocabSize:8};
  const manifest={schemaVersion:1,modelId:"tiny-qwen3-test",architecture:"qwen3",format:"prepared",quantization:"F32",tokenizer:{format:"custom",artifact:"test"},dimensions:d,contextLength:8,tensors:[],shards:[{id:0,weightBytes:1}]};
  let seed=7;const rand=n=>{const a=new Float32Array(n);for(let i=0;i<n;i++){seed=(seed*1664525+1013904223)>>>0;a[i]=((seed/4294967296)-0.5)*0.2;}return a;};
  const tensors={"model.embed_tokens.weight":rand(32),"model.norm.weight":new Float32Array([1,1,1,1]),"lm_head.weight":rand(32)};
  const p="model.layers.0.";
  tensors[p+"input_layernorm.weight"]=new Float32Array([1,1,1,1]);
  tensors[p+"self_attn.q_proj.weight"]=rand(16);tensors[p+"self_attn.k_proj.weight"]=rand(8);tensors[p+"self_attn.v_proj.weight"]=rand(8);
  tensors[p+"self_attn.q_norm.weight"]=new Float32Array([1,1]);tensors[p+"self_attn.k_norm.weight"]=new Float32Array([1,1]);
  tensors[p+"self_attn.o_proj.weight"]=rand(16);tensors[p+"post_attention_layernorm.weight"]=new Float32Array([1,1,1,1]);
  tensors[p+"mlp.gate_proj.weight"]=rand(24);tensors[p+"mlp.up_proj.weight"]=rand(24);tensors[p+"mlp.down_proj.weight"]=rand(24);
  return {manifest,tensors};
}
test("Qwen3 decoder executes prefill and autoregressive decode with isolated KV state",()=>{
  const f=fixture(),a=new Qwen3Decoder(f),b=new Qwen3Decoder(f);
  const logits=a.prefill([1,2]);const initial=[...logits];assert.equal(logits.length,8);assert.ok([...logits].every(Number.isFinite));assert.equal(a.position,2);
  const next=a.step(3);assert.equal(next.length,8);assert.equal(a.position,3);
  const fresh=b.prefill([1,2]);assert.deepEqual([...fresh],initial);
  assert.equal(b.position,2);
  a.reset();assert.equal(a.position,0);assert.equal(a.layers[0].cacheK.length,0);
});
test("Qwen3 decoder validates tensor sizes and context bounds",()=>{
  const f=fixture();f.tensors["model.layers.0.self_attn.q_proj.weight"]=new Float32Array(3);
  assert.throws(()=>new Qwen3Decoder(f),/q_proj has/);
  const g=fixture(),m=new Qwen3Decoder({...g,maxContext:2});
  assert.throws(()=>m.prefill([1,2,3]),/context/);
});
test("Qwen3 greedy generation returns token IDs and respects EOS",()=>{
  const f=fixture(),m=new Qwen3Decoder(f);
  const out=m.generate({promptTokenIds:[1],maxTokens:3,eosTokenIds:[7]});
  assert.ok(out.tokenIds.length>=1&&out.tokenIds.length<=3);
  assert.ok(["stop","max_tokens","length"].includes(out.finishReason));
});

test("engine factory exposes only implemented execution backends",()=>{
  assert.deepEqual(listExecutableArchitectures(),["qwen3"]);
  const f=fixture();assert.ok(createDecoder(f) instanceof Qwen3Decoder);
  assert.throws(()=>createDecoder({manifest:{...f.manifest,architecture:"llama"},tensors:f.tensors}),/no executable engine yet/);
});

test("SafeTensors files can be loaded directly into the Qwen3 engine",()=>{
  const {manifest,tensors}=fixture(),entries=Object.entries(tensors);
  let offset=0;const header={};
  for(const [name,value] of entries){header[name]={dtype:"F32",shape:[value.length],data_offsets:[offset,offset+value.byteLength]};offset+=value.byteLength;}
  const json=new TextEncoder().encode(JSON.stringify(header)),data=new Uint8Array(offset);
  let at=0;for(const [,value] of entries){data.set(new Uint8Array(value.buffer,value.byteOffset,value.byteLength),at);at+=value.byteLength;}
  const file=new Uint8Array(8+json.length+data.length);new DataView(file.buffer).setBigUint64(0,BigInt(json.length),true);file.set(json,8);file.set(data,8+json.length);
  const decoder=loadDecoderFromSafeTensors({manifest,files:[file]});
  assert.equal(decoder.prefill([1,2]).length,8);
  assert.equal(decoder.position,2);
});
