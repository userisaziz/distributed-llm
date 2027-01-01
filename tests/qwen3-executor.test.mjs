import test from "node:test";
import assert from "node:assert/strict";
import {decodeQ6KBlock,Qwen3ShardExecutor} from "../runtime/distributed/qwen3-executor.mjs";
function vector(values){const b=new Uint8Array(values.length*4),v=new DataView(b.buffer);values.forEach((x,i)=>v.setFloat32(i*4,x,true));return {dtype:"F32",shape:[values.length],bytes:b};}
function matrix(input,rows,values){const b=new Uint8Array(values.length*4),v=new DataView(b.buffer);values.forEach((x,i)=>v.setFloat32(i*4,x,true));return {dtype:"F32",shape:[input,rows],bytes:b};}
function identity(rows,cols){const a=new Array(rows*cols).fill(0);for(let r=0;r<rows;r++)for(let c=0;c<cols;c++)if(r===c)a[r*cols+c]=1;return a;}
test("Q6_K block decodes the GGML four-lane layout and signed scales",()=>{
  const b=new Uint8Array(210),v=new DataView(b.buffer);v.setUint16(208,0x3c00,true);b.fill(1,192,208);b.fill(0x11,0,128);
  const out=decodeQ6KBlock(b);assert.equal(out.length,256);assert.equal(out[0],-31);assert.equal(out[32],-31);assert.equal(out[64],-31);assert.equal(out[96],-31);
  b[192]=255;assert.equal(decodeQ6KBlock(b)[0],31);b[192]=1;b[200]=255;assert.equal(decodeQ6KBlock(b)[128],31);
});
test("Qwen3 shard executor runs one assigned layer and maintains its KV cache",()=>{
  const t=Object.create(null),p="blk.0.";
  t[p+"attn_norm.weight"]=vector([1,1,1,1]);t[p+"ffn_norm.weight"]=vector([1,1,1,1]);
  t[p+"attn_q_norm.weight"]=vector([1,1]);t[p+"attn_k_norm.weight"]=vector([1,1]);
  t[p+"attn_q.weight"]=matrix(4,4,identity(4,4));
  t[p+"attn_k.weight"]=matrix(4,2,[1,0,0,0,0,1,0,0]);
  t[p+"attn_v.weight"]=matrix(4,2,[1,0,0,0,0,1,0,0]);
  t[p+"attn_output.weight"]=matrix(4,4,identity(4,4));
  t[p+"ffn_gate.weight"]=matrix(4,6,identity(6,4));
  t[p+"ffn_up.weight"]=matrix(4,6,identity(6,4));
  t[p+"ffn_down.weight"]=matrix(6,4,identity(4,6));
  const manifest={dimensions:{hiddenSize:4,attentionHeads:2,kvHeads:1,headDim:2,intermediateSize:6},ropeTheta:1000000,rmsNormEpsilon:1e-6};
  const executor=new Qwen3ShardExecutor(manifest),shard={firstLayer:0,lastLayerExclusive:1,tensors:t},kv={};
  const first=executor.forward({shard,hidden:new Float32Array([0.1,0.2,0.3,0.4]),position:0,kv});
  assert.equal(first.length,4);assert.ok([...first].every(Number.isFinite));assert.equal(kv[0].k.length,1);
  const second=executor.forward({shard,hidden:first,position:1,kv});
  assert.equal(second.length,4);assert.ok([...second].every(Number.isFinite));assert.equal(kv[0].k.length,2);
});
