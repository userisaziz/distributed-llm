import { registerQuantization } from "./registry.mjs";
function halfToFloat(h) {
  const sign=(h&0x8000)?-1:1, exp=(h>>10)&31, mant=h&1023;
  if(exp===0)return sign*Math.pow(2,-14)*(mant/1024);
  if(exp===31)return mant?NaN:sign*Infinity;
  return sign*Math.pow(2,exp-15)*(1+mant/1024);
}
export const q4_0 = {
  blockBytes:18, valuesPerBlock:32,
  validateTensor(t) { if(t.quantization!=="Q4_0"&&t.dtype!=="Q4_0")throw new TypeError("Q4_0 codec received non-Q4_0 tensor");if(!Array.isArray(t.shape)||t.shape[t.shape.length-1]%32!==0)throw new RangeError("Q4_0 row width must be divisible by 32");return true; },
  decodeBlock(bytes,offset=0) {
    if(offset<0||offset+18>bytes.byteLength)throw new RangeError("Q4_0 block outside input");
    const v=new DataView(bytes.buffer,bytes.byteOffset,bytes.byteLength),scale=halfToFloat(v.getUint16(offset,true)),out=new Float32Array(32);
    for(let i=0;i<16;i++){const q=bytes[offset+2+i];out[i]=scale*((q&15)-8);out[i+16]=scale*((q>>4)-8);}
    return out;
  }
};
registerQuantization("Q4_0",q4_0);
