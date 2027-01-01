import test from "node:test";
import assert from "node:assert/strict";
import {Qwen3CheckpointImporterDO} from "../workers/qwen3-importer/index.mjs";
function fakeBucket(){
  const objects=new Map();
  return {
    objects,
    async get(key){const bytes=objects.get(key);if(!bytes)return null;return {json:async()=>JSON.parse(new TextDecoder().decode(bytes)),arrayBuffer:async()=>bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.byteLength)};},
    async head(key){const bytes=objects.get(key);return bytes?{size:bytes.length}:null;},
    async put(key,value){let bytes;if(typeof value==="string")bytes=new TextEncoder().encode(value);else bytes=new Uint8Array(await new Response(value).arrayBuffer());objects.set(key,bytes);}
  };
}
function fixture({tied=false,vocab=2}={}){
  const tensors=[
    {name:"token_embd.weight",shape:[256,vocab],typeName:"Q4_K",offset:100,byteLength:144*vocab},
    {name:"output_norm.weight",shape:[256],typeName:"F32",offset:500,byteLength:1024}
  ];
  if(!tied)tensors.push({name:"output.weight",shape:[256,vocab],typeName:"Q6_K",offset:2000,byteLength:210*vocab});
  const metadata={
    "qwen3.embedding_length":256,"qwen3.attention.head_count":2,"qwen3.attention.head_count_kv":1,
    "qwen3.block_count":36,"qwen3.feed_forward_length":512,"tokenizer.ggml.tokens":Array.from({length:vocab},(_,i)=>"token"+i),
    "tokenizer.ggml.merges":[],"tokenizer.ggml.token_type":[1,1],"tokenizer.ggml.model":"gpt2","tokenizer.ggml.pre":"qwen2"
  };
  return {version:3,metadata,tensors};
}
async function withFakeFetch(fn){
  const original=globalThis.fetch;
  globalThis.fetch=async(url,options)=>{
    const match=/bytes=(\d+)-(\d+)/.exec(options.headers.Range),start=Number(match[1]),end=Number(match[2]);
    const bytes=new Uint8Array(end-start+1);bytes.fill((start%251)+1);
    return new Response(bytes,{status:206,headers:{"content-range":`bytes ${start}-${end}/100000`}});
  };
  try{return await fn();}finally{globalThis.fetch=original;}
}
test("global importer stages tokenizer, output norm, embedding and output-head chunks",async()=>{
  await withFakeFetch(async()=>{
    const bucket=fakeBucket(),importer=new Qwen3CheckpointImporterDO({}, {WEIGHTS:bucket});
    importer.indexGGUF=async()=>fixture();
    const first=await (await importer.importGlobalsNext()).json();
    const second=await (await importer.importGlobalsNext()).json();
    const done=await (await importer.importGlobalsNext()).json();
    assert.equal(first.imported,1);assert.equal(second.imported,2);assert.equal(done.done,true);
    const plan=JSON.parse(new TextDecoder().decode(bucket.objects.get("qwen3-4b-q4km/v1/import/globals-tasks.json")));
    assert.equal(plan.embedding.chunks.length,1);assert.equal(plan.outputHead.chunks.length,1);
    assert.equal(plan.embedding.dtype,"Q4_K");assert.equal(plan.outputHead.dtype,"Q6_K");
    assert.ok(bucket.objects.has(plan.tokenizerKey));assert.ok(bucket.objects.has(plan.outputNorm.objectKey));
  });
});
test("global importer reuses token embeddings when GGUF ties the output head",async()=>{
  await withFakeFetch(async()=>{
    const bucket=fakeBucket(),importer=new Qwen3CheckpointImporterDO({}, {WEIGHTS:bucket});
    importer.indexGGUF=async()=>fixture({tied:true});
    const first=await (await importer.importGlobalsNext()).json();
    const done=await (await importer.importGlobalsNext()).json();
    assert.equal(first.imported,1);assert.equal(done.done,true);
    const plan=JSON.parse(new TextDecoder().decode(bucket.objects.get("qwen3-4b-q4km/v1/import/globals-tasks.json")));
    assert.equal(plan.outputHead.tied,true);
    assert.equal(plan.outputHead.chunks[0].objectKey,plan.embedding.chunks[0].objectKey);
  });
});

test("tied output head uses bounded ranged projection chunks",async()=>{
  await withFakeFetch(async()=>{
    const bucket=fakeBucket(),importer=new Qwen3CheckpointImporterDO({}, {WEIGHTS:bucket});
    importer.indexGGUF=async()=>fixture({tied:true,vocab:9000});
    await (await importer.importGlobalsNext()).json();
    const plan=JSON.parse(new TextDecoder().decode(bucket.objects.get("qwen3-4b-q4km/v1/import/globals-tasks.json")));
    assert.equal(plan.embedding.chunks.length,1);
    assert.equal(plan.outputHead.chunks.length,2);
    assert.equal(plan.outputHead.chunks[0].offset,0);
    assert.equal(plan.outputHead.chunks[0].rowCount,8192);
    assert.equal(plan.outputHead.chunks[1].firstToken,8192);
    assert.equal(plan.outputHead.chunks[1].offset,8192*144);
    assert.equal(plan.outputHead.chunks[1].rowCount,808);
  });
});
