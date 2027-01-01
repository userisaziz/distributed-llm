import test from "node:test";
import assert from "node:assert/strict";
import { parseSafeTensorsHeader } from "../runtime/formats/safetensors.mjs";
import { parseGGUF, tensorByteLength } from "../runtime/formats/gguf.mjs";
import { q4_0 } from "../runtime/quantization/q4_0.mjs";
import { q4_k } from "../runtime/quantization/q4_k.mjs";
test("SafeTensors parser validates ranges and tensor metadata",()=>{
  const header=new TextEncoder().encode(JSON.stringify({weight:{dtype:"F32",shape:[2],data_offsets:[0,8]},__metadata__:{format:"pt"}}));
  const bytes=new Uint8Array(8+header.length+8);new DataView(bytes.buffer).setBigUint64(0,BigInt(header.length),true);bytes.set(header,8);
  const parsed=parseSafeTensorsHeader(bytes);assert.equal(parsed.tensors[0].name,"weight");assert.equal(parsed.tensors[0].length,8);
});
test("GGUF parser reads v3 metadata and tensor table",()=>{
  const chunks=[];const push=b=>chunks.push(...b);const u32=n=>{const b=new Uint8Array(4);new DataView(b.buffer).setUint32(0,n,true);push(b);};const u64=n=>{const b=new Uint8Array(8);new DataView(b.buffer).setBigUint64(0,BigInt(n),true);push(b);};const str=s=>{const b=new TextEncoder().encode(s);u64(b.length);push(b);};
  push(new TextEncoder().encode("GGUF"));u32(3);u64(1);u64(1);str("general.alignment");u32(4);u32(32);str("tensor");u32(1);u64(32);u32(2);u64(0);
  while(chunks.length%32)chunks.push(0);for(let i=0;i<18;i++)chunks.push(0);const parsed=parseGGUF(new Uint8Array(chunks));assert.equal(parsed.tensors[0].typeName,"Q4_0");assert.equal(parsed.tensors[0].shape[0],32);assert.equal(parsed.tensors[0].byteLength,18);
});
test("Q4_0 decoder expands a known unit-scale block",()=>{
  const block=new Uint8Array(18);block[0]=0;block[1]=0x3c;for(let i=0;i<16;i++)block[i+2]=0x88;
  const decoded=q4_0.decodeBlock(block);assert.equal(decoded.length,32);assert.ok(decoded.every(x=>x===0));
});

test("Q4_K decoder expands a zero block and validates block boundaries",()=>{
  const block=new Uint8Array(144);
  const decoded=q4_k.decodeBlock(block);
  assert.equal(decoded.length,256);
  assert.ok(decoded.every(x=>x===0));
  assert.throws(()=>q4_k.decodeBlock(new Uint8Array(143)),/outside input/);
  assert.throws(()=>q4_k.validateTensor({dtype:"Q4_K",shape:[255]}),/divisible by 256/);
  assert.equal(q4_k.validateTensor({dtype:"Q4_K",shape:[2,256]}),true);
});

test("GGUF tensor byte sizing covers quantized K blocks and rejects invalid rows",()=>{
  assert.equal(tensorByteLength([256],12),144);
  assert.equal(tensorByteLength([512,4],12),1152);
  assert.equal(tensorByteLength([33],99),null);
  assert.throws(()=>tensorByteLength([255],12),/divisible/);
});
test("GGUF parser rejects truncated tensor payloads",()=>{
  const chunks=[];const push=b=>chunks.push(...b);const u32=n=>{const b=new Uint8Array(4);new DataView(b.buffer).setUint32(0,n,true);push(b);};const u64=n=>{const b=new Uint8Array(8);new DataView(b.buffer).setBigUint64(0,BigInt(n),true);push(b);};const str=s=>{const b=new TextEncoder().encode(s);u64(b.length);push(b);};
  push(new TextEncoder().encode("GGUF"));u32(3);u64(1);u64(1);str("general.alignment");u32(4);u32(32);str("tensor");u32(1);u64(256);u32(12);u64(0);
  while(chunks.length%32)chunks.push(0);
  assert.throws(()=>parseGGUF(new Uint8Array(chunks)),/tensor data outside GGUF/);
});
