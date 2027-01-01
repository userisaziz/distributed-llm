const textDecoder = new TextDecoder();
const TYPE_READERS = [
   (v,p)=>v.getUint8(p), (v,p)=>v.getInt8(p), (v,p)=>v.getUint16(p,true), (v,p)=>v.getInt16(p,true),
  (v,p)=>v.getUint32(p,true), (v,p)=>v.getInt32(p,true), (v,p)=>v.getFloat32(p,true), (v,p)=>v.getUint8(p) !== 0,
  null, null, (v,p)=>Number(v.getBigUint64(p,true)), (v,p)=>Number(v.getBigInt64(p,true)), (v,p)=>v.getFloat64(p,true)
];
const GGML_TYPES = {0:"F32",1:"F16",2:"Q4_0",3:"Q4_1",6:"Q5_0",7:"Q5_1",8:"Q8_0",10:"Q2_K",11:"Q3_K",12:"Q4_K",13:"Q5_K",14:"Q6_K",15:"Q8_K",30:"BF16"};
export function parseGGUF(input) {
  const bytes = input instanceof Uint8Array ? input : new Uint8Array(input);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let p=0;
  const need=n=>{ if(!Number.isSafeInteger(n)||n<0||p+n>view.byteLength) throw new RangeError("truncated or invalid GGUF at byte "+p); };
  const u32=()=>{need(4);const x=view.getUint32(p,true);p+=4;return x;};
  const u64=()=>{need(8);const x=view.getBigUint64(p,true);p+=8;if(x>BigInt(Number.MAX_SAFE_INTEGER))throw new RangeError("GGUF value exceeds safe integer range");return Number(x);};
  const str=()=>{const n=u64();need(n);const s=textDecoder.decode(bytes.subarray(p,p+n));p+=n;return s;};
  const value=(type)=>{
    if(type===8)return str();
    if(type===9){const t=u32(),n=u64();if(n>1e7)throw new RangeError("GGUF metadata array too large");const a=[];for(let i=0;i<n;i++)a.push(value(t));return a;}
    const read=TYPE_READERS[type];if(!read)throw new Error("unsupported GGUF metadata type "+type);
    const size=[1,1,2,2,4,4,4,1,0,0,8,8,8][type];need(size);const v=read(view,p);p+=size;return v;
  };
  need(4);if(textDecoder.decode(bytes.subarray(0,4))!=="GGUF")throw new Error("invalid GGUF magic");p=4;
  const version=u32();if(version<2||version>3)throw new Error("unsupported GGUF version "+version);
  const tensorCount=u64(),metadataCount=u64();if(tensorCount>1e7||metadataCount>1e6)throw new RangeError("unreasonable GGUF table size");
  const metadata={};
  for(let i=0;i<metadataCount;i++){const key=str(),type=u32();metadata[key]=value(type);}
  const tensors=[];
  for(let i=0;i<tensorCount;i++){
    const name=str(),ndim=u32();if(ndim<1||ndim>4)throw new Error("unsupported tensor rank for "+name);
    const shape=[];for(let j=0;j<ndim;j++)shape.push(u64());
    const type=u32(),offset=u64();tensors.push({name,shape,type,typeName:GGML_TYPES[type]||("GGML_TYPE_"+type),relativeOffset:offset});
  }
  const alignment=Number(metadata["general.alignment"]||32);if(!Number.isSafeInteger(alignment)||alignment<=0||(alignment&(alignment-1)))throw new Error("invalid GGUF alignment");
  const dataOffset=Math.ceil(p/alignment)*alignment;
  for(const t of tensors){t.offset=dataOffset+t.relativeOffset;if(t.offset>bytes.byteLength)throw new RangeError("tensor offset outside GGUF: "+t.name);}
  return {version,metadata,tensors,dataOffset,fileBytes:bytes.byteLength};
}
