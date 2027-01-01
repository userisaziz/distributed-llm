import test from "node:test";
import assert from "node:assert/strict";
import {validateShardManifest,assertShardManifest,planQwen3LayerShards} from "../runtime/distributed/shard-manifest.mjs";
import {loadAssignedShard} from "../runtime/distributed/r2-shard-loader.mjs";
import {decodeQ4KBlock,q4kMatvec} from "../runtime/distributed/q4k-matvec.mjs";
const manifest={schemaVersion:1,modelId:"test/qwen3",architecture:"qwen3",layerCount:2,hiddenSize:4,contextLength:128,bucketPrefix:"test/qwen3",shards:[
{id:0,firstLayer:0,lastLayerExclusive:1,objectKey:"test/qwen3/shard-0.bin",weightBytes:4,tensors:[{name:"layer.0.weight",dtype:"F32",shape:[1],offset:0,byteLength:4}]},
{id:1,firstLayer:1,lastLayerExclusive:2,objectKey:"test/qwen3/shard-1.bin",weightBytes:4,tensors:[{name:"layer.1.weight",dtype:"F32",shape:[1],offset:0,byteLength:4}]}
]};
test("manifest requires exact once-only contiguous layer coverage",()=>{assert.deepEqual(validateShardManifest(manifest),[]);const bad=structuredClone(manifest);bad.shards[1].firstLayer=0;assert.ok(validateShardManifest(bad).some(x=>x.includes("exactly once")));assert.doesNotThrow(()=>assertShardManifest(manifest));});
test("layer planner respects memory reserve and packs contiguous layers",()=>{const p=planQwen3LayerShards({layerTensorBytes:[40,40,40,20],maxWeightBytes:100,runtimeReserveBytes:10,memoryLimitBytes:128});assert.deepEqual(p.shards.map(x=>[x.firstLayer,x.lastLayerExclusive]),[[0,2],[2,4]]);assert.ok(p.shards.every(x=>x.weightBytes<=90));});
test("R2 loader reads only the selected shard object",async()=>{let read=[];const bucket={async get(key){read.push(key);return {size:4,async arrayBuffer(){return new Uint8Array([0,0,128,63]).buffer;}};}};const s=await loadAssignedShard({bucket,manifest,shardId:1,verify:false});assert.deepEqual(read,["test/qwen3/shard-1.bin"]);assert.equal(s.firstLayer,1);assert.deepEqual([...s.tensors["layer.1.weight"].bytes],[0,0,128,63]);});
test("Q4_K matvec validates layout and executes block",()=>{const block=new Uint8Array(144);const view=new DataView(block.buffer);view.setUint16(0,0x3c00,true);for(let i=4;i<16;i++)block[i]=1;block.fill(0x21,16);const w=decodeQ4KBlock(block);assert.equal(w[0],1);assert.equal(w[32],2);const x=new Float32Array(256).fill(1);const y=q4kMatvec({bytes:block,input:x,outputSize:1,inputSize:256});assert.equal(y[0],384);});
