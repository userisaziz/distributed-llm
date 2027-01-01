import test from "node:test";
import assert from "node:assert/strict";
import {decodeQ4KBlock,q4kMatvec} from "../runtime/distributed/q4k-matvec.mjs";

function reference(bytes,input,outputSize,inputSize){
  const out=new Float32Array(outputSize),blocks=inputSize/256;
  for(let row=0;row<outputSize;row++)for(let bi=0;bi<blocks;bi++){
    const w=decodeQ4KBlock(bytes,(row*blocks+bi)*144);
    for(let j=0;j<256;j++)out[row]+=w[j]*input[bi*256+j];
  }
  return out;
}
test("fused Q4_K matvec matches block-decoded reference across rows and blocks",()=>{
  const inputSize=512,outputSize=3,bytes=new Uint8Array(outputSize*2*144),input=new Float32Array(inputSize);
  for(let i=0;i<bytes.length;i++)bytes[i]=(i*73+19)&255;
  const view=new DataView(bytes.buffer);
  for(let block=0;block<outputSize*2;block++){view.setUint16(block*144,0x2f10,true);view.setUint16(block*144+2,0x2510,true);}
  for(let i=0;i<input.length;i++)input[i]=Math.sin(i*0.17);
  const actual=q4kMatvec({bytes,input,outputSize,inputSize}),expected=reference(bytes,input,outputSize,inputSize);
  for(let i=0;i<outputSize;i++)assert.ok(Math.abs(actual[i]-expected[i])<=Math.max(1e-4,Math.abs(expected[i])*1e-6),`row ${i}: ${actual[i]} != ${expected[i]}`);
});
test("fused Q4_K matvec rejects malformed dimensions",()=>{
  assert.throws(()=>q4kMatvec({bytes:new Uint8Array(143),input:new Float32Array(256),outputSize:1,inputSize:256}),/dimensions or byte length/);
});
