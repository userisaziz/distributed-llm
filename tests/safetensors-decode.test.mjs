import test from "node:test";
import assert from "node:assert/strict";
import { decodeSafeTensors } from "../runtime/formats/safetensors-decode.mjs";

function makeFile(header,tensorBytes){
  const json=new TextEncoder().encode(JSON.stringify(header));
  const out=new Uint8Array(8+json.length+tensorBytes.length);
  new DataView(out.buffer).setBigUint64(0,BigInt(json.length),true);
  out.set(json,8);out.set(tensorBytes,8+json.length);return out;
}
test("SafeTensors decoder reads F32, F16 and BF16 into Float32 arrays",()=>{
  const data=new Uint8Array(4+4+4),v=new DataView(data.buffer);
  v.setFloat32(0,1.25,true);v.setUint16(4,0x3c00,true);v.setUint16(6,0xc000,true);v.setUint16(8,0x3f80,true);
  const file=makeFile({a:{dtype:"F32",shape:[1],data_offsets:[0,4]},b:{dtype:"F16",shape:[2],data_offsets:[4,8]},c:{dtype:"BF16",shape:[1],data_offsets:[8,10]}},data);
  const result=decodeSafeTensors(file);
  assert.deepEqual([...result.tensors.a],[1.25]);assert.deepEqual([...result.tensors.b],[1,-2]);assert.deepEqual([...result.tensors.c],[1]);
});
test("SafeTensors decoder validates byte lengths and supports name filtering",()=>{
  const file=makeFile({a:{dtype:"F32",shape:[2],data_offsets:[0,4]}},new Uint8Array(4));
  assert.throws(()=>decodeSafeTensors(file),/byte length/);
  const valid=makeFile({a:{dtype:"F32",shape:[1],data_offsets:[0,4]}},new Uint8Array(4));
  assert.deepEqual(Object.keys(decodeSafeTensors(valid,{includeNames:new Set(["other"])}).tensors),[]);
});
