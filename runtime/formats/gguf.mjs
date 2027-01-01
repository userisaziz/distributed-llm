const textDecoder = new TextDecoder();
const TYPE_READERS = [
   (v,p)=>v.getUint8(p), (v,p)=>v.getInt8(p), (v,p)=>v.getUint16(p,true), (v,p)=>v.getInt16(p,true),
  (v,p)=>v.getUint32(p,true), (v,p)=>v.getInt32(p,true), (v,p)=>v.getFloat32(p,true), (v,p)=>v.getUint8(p) !== 0,
  null, null, (v,p)=>Number(v.getBigUint64(p,true)), (v,p)=>Number(v.getBigInt64(p,true)), (v,p)=>v.getFloat64(p,true)
];
const GGML_TYPES = {0:"F32",1:"F16",2:"Q4_0",3:"Q4_1",6:"Q5_0",7:"Q5_1",8:"Q8_0",10:"Q2_K",11:"Q3_K",12:"Q4_K",13:"Q5_K",14:"Q6_K",15:"Q8_K",30:"BF16"};
const TYPE_LAYOUTS = {
  0:{blockElements:1,blockBytes:4},1:{blockElements:1,blockBytes:2},2:{blockElements:32,blockBytes:18},
  3:{blockElements:32,blockBytes:20},6:{blockElements:32,blockBytes:22},7:{blockElements:32,blockBytes:24},
  8:{blockElements:32,blockBytes:34},10:{blockElements:256,blockBytes:84},11:{blockElements:256,blockBytes:110},
  12:{blockElements:256,blockBytes:144},13:{blockElements:256,blockBytes:176},14:{blockElements:256,blockBytes:210},
  15:{blockElements:256,blockBytes:292},30:{blockElements:1,blockBytes:2}
};
export function tensorByteLength(shape, type) {
  const layout = TYPE_LAYOUTS[type];
  if (!layout) return null;
  if (!Array.isArray(shape) || !shape.length || !shape.every(n=>Number.isSafeInteger(n)&&n>0)) throw new RangeError("invalid GGUF tensor shape");
  let elements=1;
  for(const n of shape){elements*=n;if(!Number.isSafeInteger(elements))throw new RangeError("GGUF tensor element count exceeds safe integer range");}
  if(elements%layout.blockElements!==0)throw new RangeError("GGUF tensor element count is not divisible by quantization block size");
  const bytes=(elements/layout.blockElements)*layout.blockBytes;
  if(!Number.isSafeInteger(bytes))throw new RangeError("GGUF tensor byte length exceeds safe integer range");
  return bytes;
}
export function parseGGUF(input, { allowTruncatedTensorData = false } = {}) {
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
    const type=u32(),relativeOffset=u64(),layout=TYPE_LAYOUTS[type];
    const byteLength=tensorByteLength(shape,type);
    tensors.push({name,shape,type,typeName:GGML_TYPES[type]||("GGML_TYPE_"+type),relativeOffset,byteLength,blockElements:layout?.blockElements??null,blockBytes:layout?.blockBytes??null});
  }
  const alignment=Number(metadata["general.alignment"]||32);if(!Number.isSafeInteger(alignment)||alignment<=0||(alignment&(alignment-1)))throw new Error("invalid GGUF alignment");
  const dataOffset=Math.ceil(p/alignment)*alignment;
  const known=tensors.filter(t=>t.byteLength!==null).sort((a,b)=>a.relativeOffset-b.relativeOffset);
  for(let i=0;i<tensors.length;i++){
    const t=tensors[i];t.offset=dataOffset+t.relativeOffset;
    if(!allowTruncatedTensorData&&t.offset>bytes.byteLength)throw new RangeError("tensor offset outside GGUF: "+t.name);
    if(!allowTruncatedTensorData&&t.byteLength!==null&&t.offset+t.byteLength>bytes.byteLength)throw new RangeError("tensor data outside GGUF: "+t.name);
    if(t.relativeOffset%alignment!==0)throw new RangeError("tensor offset is not aligned: "+t.name);
  }
  for(let i=1;i<known.length;i++)if(known[i-1].relativeOffset+known[i-1].byteLength>known[i].relativeOffset)throw new RangeError("overlapping GGUF tensors: "+known[i-1].name+" and "+known[i].name);
  return {version,metadata,tensors,dataOffset,fileBytes:bytes.byteLength};
}
