import { parseSafeTensorsHeader } from "./safetensors.mjs";

function halfToFloat(h){
  const sign=(h&0x8000)?-1:1,exp=(h>>>10)&31,mant=h&1023;
  if(exp===0)return sign*Math.pow(2,-14)*(mant/1024);
  if(exp===31)return mant?NaN:sign*Infinity;
  return sign*Math.pow(2,exp-15)*(1+mant/1024);
}
export function decodeSafeTensors(input,{includeNames=null}={}){
  const bytes=input instanceof Uint8Array?input:new Uint8Array(input);
  const parsed=parseSafeTensorsHeader(bytes),view=new DataView(bytes.buffer,bytes.byteOffset,bytes.byteLength);
  const tensors=Object.create(null);
  for(const meta of parsed.tensors){
    if(includeNames && !includeNames.has(meta.name))continue;
    if(!meta.shape.every(n=>Number.isSafeInteger(n)&&n>=0))throw new RangeError("invalid SafeTensors shape: "+meta.name);
    const count=meta.shape.reduce((a,b)=>a*b,1);
    if(!Number.isSafeInteger(count))throw new RangeError("SafeTensors tensor too large: "+meta.name);
    const width=meta.dtype==="F32"?4:(meta.dtype==="F16"||meta.dtype==="BF16"?2:0);
    if(!width)throw new Error("unsupported SafeTensors dtype "+meta.dtype+" for "+meta.name);
    if(meta.length!==count*width)throw new RangeError("SafeTensors byte length does not match shape: "+meta.name);
    const out=new Float32Array(count);
    for(let i=0;i<count;i++){
      const at=meta.offset+i*width;
      if(meta.dtype==="F32")out[i]=view.getFloat32(at,true);
      else if(meta.dtype==="F16")out[i]=halfToFloat(view.getUint16(at,true));
      else out[i]=view.getUint16(at,true)<<16; // replaced below with bit reinterpretation
    }
    if(meta.dtype==="BF16"){
      const bits=new Uint32Array(count);
      for(let i=0;i<count;i++)bits[i]=view.getUint16(meta.offset+i*2,true)<<16;
      const floats=new Float32Array(bits.buffer);
      out.set(floats);
    }
    tensors[meta.name]=out;
  }
  return {metadata:parsed.metadata,tensors,descriptors:parsed.tensors.map(({name,dtype,shape,length})=>({name,dtype,shape,length}))};
}
