import test from "node:test";
import assert from "node:assert/strict";
import { rmsNorm, silu, softmax, applyRope, groupedQueryAttention, linear } from "../runtime/kernels/reference.mjs";
test("reference kernels: RMSNorm, SiLU and stable softmax",()=>{
  const n=rmsNorm(new Float32Array([3,4]),new Float32Array([1,1]),1e-6);
  assert.ok(Math.abs(n[0]-0.848528)<1e-5 && Math.abs(n[1]-1.13137)<1e-5);
  assert.ok(Math.abs(silu(new Float32Array([0,1]))[1]-0.7310586)<1e-6);
  const p=softmax(new Float32Array([1000,1001]));assert.ok(Math.abs(p[0]+p[1]-1)<1e-6);assert.ok(p[1]>p[0]);
});
test("reference RoPE rotates each head independently",()=>{
  const r=applyRope(new Float32Array([1,0,1,0]),1,2,10000);
  assert.ok(Math.abs(r[0]-Math.cos(1))<1e-6);assert.ok(Math.abs(r[1]-Math.sin(1))<1e-6);
});
test("reference GQA maps query heads onto shared KV heads",()=>{
  const q=new Float32Array([1,0,1,0]);
  const k=[new Float32Array([1,0])],v=[new Float32Array([2,3])];
  assert.deepEqual([...groupedQueryAttention(q,k,v,{queryHeads:2,kvHeads:1,headDim:2})],[2,3,2,3]);
});
test("reference linear projection uses output-major weights",()=>{
  assert.deepEqual([...linear(new Float32Array([2,3]),new Float32Array([1,0,0,1,1,1]),3,2)],[2,3,5]);
});
