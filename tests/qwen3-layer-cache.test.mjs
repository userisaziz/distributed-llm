import test from "node:test";
import assert from "node:assert/strict";
import { Qwen3LayerShardDO } from "../runtime/distributed/qwen3-shard-do.mjs";

function fixture() {
  const reads=[];
  const bucket={async get(key){
    reads.push(key);
    const bytes=new Uint8Array(4);
    return {size:4,arrayBuffer:async()=>bytes.buffer};
  }};
  const manifest={
    schemaVersion:1,architecture:"qwen3",modelId:"test",layerCount:2,
    hiddenSize:1,contextLength:32,bucketPrefix:"weights",
    shards:[{id:0,firstLayer:0,lastLayerExclusive:2,weightBytes:8,tensors:[
      {name:"blk.0.weight",dtype:"F32",shape:[1],offset:0,byteLength:4,objectKey:"layer-0"},
      {name:"blk.1.weight",dtype:"F32",shape:[1],offset:0,byteLength:4,objectKey:"layer-1"}
    ]}]
  };
  const shard=new Qwen3LayerShardDO({}, {WEIGHTS:bucket});
  shard.manifest=manifest;
  shard.loaded={shardId:0,modelId:"test",firstLayer:0,lastLayerExclusive:2,tensors:{},weightBytes:0};
  const calls=[];
  shard.executor={forward({shard,hidden,position,kv}){
    const layer=shard.firstLayer;
    calls.push({layer,position});
    (kv[layer] ||= []).push(position);
    return Float32Array.of(hidden[0]+layer+1);
  }};
  return {shard,reads,calls};
}

test("prefill batches process tokens layer-by-layer and fetch each layer only once",async()=>{
  const {shard,reads,calls}=fixture();
  const kv={};
  const first=await shard.forwardBatchLayers(0,[Float32Array.of(1),Float32Array.of(2)],0,kv);
  assert.deepEqual(first.map(x=>x[0]),[4,5]);
  assert.deepEqual(calls,[
    {layer:0,position:0},{layer:0,position:1},
    {layer:1,position:0},{layer:1,position:1}
  ]);
  assert.deepEqual(reads,["layer-0","layer-1"]);
  assert.deepEqual(kv[0],[0,1]);
  assert.deepEqual(kv[1],[0,1]);

  calls.length=0;
  const second=await shard.forwardBatchLayers(0,[Float32Array.of(3),Float32Array.of(4)],2,kv);
  assert.deepEqual(second.map(x=>x[0]),[6,7]);
  assert.equal(reads.length,2,"cached layer weights should not be fetched again");
  assert.equal(shard.loaded.weightBytes,8);
});
