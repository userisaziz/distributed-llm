const decoder=new TextDecoder();
export function parseSafeTensorsHeader(input) {
  const bytes=input instanceof Uint8Array?input:new Uint8Array(input);
  if(bytes.byteLength<8)throw new RangeError("truncated SafeTensors file");
  const view=new DataView(bytes.buffer,bytes.byteOffset,bytes.byteLength), headerLength=Number(view.getBigUint64(0,true));
  if(!Number.isSafeInteger(headerLength)||headerLength<=1||headerLength>bytes.byteLength-8)throw new RangeError("invalid SafeTensors header length");
  let header;try{header=JSON.parse(decoder.decode(bytes.subarray(8,8+headerLength)));}catch{throw new Error("invalid SafeTensors JSON header");}
  const dataBytes=bytes.byteLength-8-headerLength,tensors=[];
  for(const [name,meta] of Object.entries(header)){
    if(name==="__metadata__")continue;
    if(!meta||typeof meta.dtype!=="string"||!Array.isArray(meta.shape)||!Array.isArray(meta.data_offsets)||meta.data_offsets.length!==2)throw new Error("invalid SafeTensors entry: "+name);
    const [start,end]=meta.data_offsets;
    if(!Number.isSafeInteger(start)||!Number.isSafeInteger(end)||start<0||end<start||end>dataBytes)throw new RangeError("SafeTensors data range outside file: "+name);
    tensors.push({name,dtype:meta.dtype,shape:meta.shape,offset:8+headerLength+start,length:end-start});
  }
  return {metadata:header.__metadata__||{},tensors,dataOffset:8+headerLength,fileBytes:bytes.byteLength};
}
