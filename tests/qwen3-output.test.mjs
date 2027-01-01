import test from "node:test";
import assert from "node:assert/strict";
import {embeddingRow,rmsNorm,projectVocabularyChunk} from "../runtime/distributed/qwen3-output.mjs";
function q4block(){const b=new Uint8Array(144),v=new DataView(b.buffer);v.setUint16(0,0x3c00,true);v.setUint16(2,0,true);b.fill(0x99,16);return b;}
test("embedding row decodes F32 and quantized Q4_K token rows",()=>{
  const floats=new Uint8Array(4*2*4),v=new DataView(floats.buffer);for(let i=0;i<8;i++)v.setFloat32(i*4,i+1,true);
  assert.deepEqual([...embeddingRow({bytes:floats,dtype:"F32",shape:[4,2],tokenId:1})],[5,6,7,8]);
  const q=new Uint8Array(144*2);q.set(q4block());q.set(q4block(),144);
  assert.equal(embeddingRow({bytes:q,dtype:"Q4_K",shape:[256,2],tokenId:0}).length,256);
});
test("RMSNorm returns normalized weighted vector",()=>{
  const out=rmsNorm(new Float32Array([3,4]),new Float32Array([1,1]),0);
  assert.ok(Math.abs(out[0]-(3/Math.sqrt(12.5)))<1e-6);assert.ok(Math.abs(out[1]-(4/Math.sqrt(12.5)))<1e-6);
});
test("output head projects one F32 vocabulary row",()=>{
  const bytes=new Uint8Array(2*2*4),v=new DataView(bytes.buffer);[1,2,3,4].forEach((x,i)=>v.setFloat32(i*4,x,true));
  assert.deepEqual([...projectVocabularyChunk({bytes,dtype:"F32",hidden:new Float32Array([2,1]),hiddenSize:2,rowCount:2})],[4,10]);
});

test("R2 embedding store fetches only the requested vocabulary row",async()=>{
  const bytes=new Uint8Array(16),view=new DataView(bytes.buffer);for(let i=0;i<4;i++)view.setFloat32(i*4,i+1,true);
  let requested;
  const bucket={get:async(key,options)=>{requested={key,options};const part=bytes.slice(options.range.offset,options.range.offset+options.range.length);return {arrayBuffer:async()=>part.buffer};}};
  const store=new (await import("../runtime/distributed/qwen3-output.mjs")).Qwen3EmbeddingStore({bucket,descriptor:{dtype:"F32",chunks:[{firstToken:0,rowCount:2,objectKey:"embedding/0.bin",offset:0}]},hiddenSize:2,vocabSize:2});
  const row=await store.get(1);
  assert.deepEqual([...row],[3,4]);assert.equal(requested.options.range.offset,8);assert.equal(requested.options.range.length,8);
});
test("chunked vocabulary projection fills the correct token positions",async()=>{
  const values=[1,2,3,4],bytes=new Uint8Array(16),view=new DataView(bytes.buffer);values.forEach((x,i)=>view.setFloat32(i*4,x,true));
  const bucket={get:async(key,options)=>({arrayBuffer:async()=>bytes.slice(options.range.offset,options.range.offset+options.range.length).buffer})};
  const {projectVocabulary}=await import("../runtime/distributed/qwen3-output.mjs");
  const logits=await projectVocabulary({bucket,chunks:[{firstToken:2,rowCount:2,dtype:"F32",objectKey:"head/2.bin",offset:0,byteLength:16}],hidden:new Float32Array([1,1]),hiddenSize:2,vocabSize:4});
  assert.deepEqual([...logits],[0,0,3,7]);
});

test("output projection bounds concurrent R2 chunk reads",async()=>{
  let active=0,maxActive=0;
  const chunks=Array.from({length:5},(_,i)=>({firstToken:i,rowCount:1,dtype:"F32",objectKey:"chunk/"+i,offset:0,byteLength:4}));
  const bucket={get:async(key)=>{active++;maxActive=Math.max(maxActive,active);await new Promise(resolve=>setTimeout(resolve,2));const index=Number(key.split("/").at(-1));const bytes=new Uint8Array(4);new DataView(bytes.buffer).setFloat32(0,index+1,true);active--;return {arrayBuffer:async()=>bytes.buffer};}};
  const {projectVocabulary}=await import("../runtime/distributed/qwen3-output.mjs");
  const logits=await projectVocabulary({bucket,chunks,hidden:new Float32Array([1]),hiddenSize:1,vocabSize:5,concurrency:2});
  assert.deepEqual([...logits],[1,2,3,4,5]);
  assert.ok(maxActive<=2);
});
