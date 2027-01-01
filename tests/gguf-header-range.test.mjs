import test from "node:test";
import assert from "node:assert/strict";
import {parseGGUF} from "../runtime/formats/gguf.mjs";
function buildHeader(){
  const parts=[];const u32=n=>{const b=new Uint8Array(4);new DataView(b.buffer).setUint32(0,n,true);parts.push(b);};
  const u64=n=>{const b=new Uint8Array(8);new DataView(b.buffer).setBigUint64(0,BigInt(n),true);parts.push(b);};
  const str=s=>{const b=new TextEncoder().encode(s);u64(b.length);parts.push(b);};
  parts.push(new TextEncoder().encode("GGUF"));u32(3);u64(1);u64(1);
  str("general.alignment");u32(4);u32(32);
  str("blk.0.attn_q.weight");u32(1);u64(32);u32(2);u64(0);
  const size=parts.reduce((n,p)=>n+p.length,0),offset=Math.ceil(size/32)*32;
  const header=new Uint8Array(offset);let p=0;for(const part of parts){header.set(part,p);p+=part.length;}
  return header;
}
test("GGUF header-range mode parses tensor metadata without requiring tensor payload bytes",()=>{
  const header=buildHeader();
  const parsed=parseGGUF(header,{allowTruncatedTensorData:true});
  assert.equal(parsed.tensors.length,1);assert.equal(parsed.tensors[0].name,"blk.0.attn_q.weight");
  assert.equal(parsed.tensors[0].offset,header.length);assert.equal(parsed.tensors[0].byteLength,18);
  assert.throws(()=>parseGGUF(header),/tensor offset outside GGUF/);
});
