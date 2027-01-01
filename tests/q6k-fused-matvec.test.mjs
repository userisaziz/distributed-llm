import test from "node:test";
import assert from "node:assert/strict";
import {q6kMatvec} from "../runtime/distributed/q4k-matvec.mjs";
import {decodeQ6KBlock} from "../runtime/distributed/qwen3-executor.mjs";

test("fused Q6_K matvec matches block-decoded reference across rows and blocks",()=>{
  const inputSize=512,outputSize=2,bytes=new Uint8Array(outputSize*2*210),input=new Float32Array(inputSize);
  for(let i=0;i<bytes.length;i++)bytes[i]=(i*47+31)&255;
  const view=new DataView(bytes.buffer);
  for(let block=0;block<outputSize*2;block++)view.setUint16(block*210+208,0x2500,true);
  for(let i=0;i<input.length;i++)input[i]=Math.cos(i*0.13);
  const actual=q6kMatvec({bytes,input,outputSize,inputSize}),expected=new Float32Array(outputSize),blocks=inputSize/256;
  for(let row=0;row<outputSize;row++)for(let bi=0;bi<blocks;bi++){
    const w=decodeQ6KBlock(bytes,(row*blocks+bi)*210);
    for(let j=0;j<256;j++)expected[row]+=w[j]*input[bi*256+j];
  }
  for(let i=0;i<outputSize;i++)assert.ok(Math.abs(actual[i]-expected[i])<=Math.max(1e-3,Math.abs(expected[i])*1e-6),`row ${i}: ${actual[i]} != ${expected[i]}`);
});
test("fused Q6_K matvec rejects malformed dimensions",()=>{
  assert.throws(()=>q6kMatvec({bytes:new Uint8Array(209),input:new Float32Array(256),outputSize:1,inputSize:256}),/dimensions or byte length/);
});
