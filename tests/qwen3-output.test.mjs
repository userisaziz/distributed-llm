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
