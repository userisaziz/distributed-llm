import {decodeQ4KBlock,q4kMatvec,q6kMatvec} from "./q4k-matvec.mjs";
import {decodeQ6KBlock} from "./qwen3-executor.mjs";
const bf16Buffer=new ArrayBuffer(4),bf16View=new DataView(bf16Buffer);
function half(h){const sign=h&0x8000?-1:1,e=(h>>>10)&31,m=h&1023;if(e===0)return sign*Math.pow(2,-14)*(m/1024);if(e===31)return m?NaN:sign*Infinity;return sign*Math.pow(2,e-15)*(1+m/1024);}
function scalar(bytes,offset,dtype){const v=new DataView(bytes.buffer,bytes.byteOffset,bytes.byteLength);if(dtype==="F32")return v.getFloat32(offset,true);const h=v.getUint16(offset,true);if(dtype==="F16")return half(h);if(dtype==="BF16"){bf16View.setUint32(0,h<<16,true);return bf16View.getFloat32(0,true);}throw new Error("unsupported scalar dtype "+dtype);}
export function embeddingRow({bytes,dtype,shape,tokenId}){
  if(!Array.isArray(shape)||shape.length!==2)throw new TypeError("embedding tensor must be rank 2");
  const hidden=shape[0],vocab=shape[1];
  if(!Number.isSafeInteger(tokenId)||tokenId<0||tokenId>=vocab)throw new RangeError("embedding token id out of range");
  const rowBytes=dtype==="Q4_K"?(hidden/256)*144:dtype==="Q6_K"?(hidden/256)*210:dtype==="F16"||dtype==="BF16"?hidden*2:dtype==="F32"?hidden*4:0;
  if(!rowBytes||hidden%256!==0&&dtype.startsWith("Q"))throw new Error("unsupported embedding dtype or hidden width");
  const offset=tokenId*rowBytes;if(offset+rowBytes>bytes.length)throw new RangeError("embedding row exceeds tensor bytes");
  const out=new Float32Array(hidden);
  if(dtype==="Q4_K"||dtype==="Q6_K"){
    const decode=dtype==="Q4_K"?decodeQ4KBlock:decodeQ6KBlock,blockBytes=dtype==="Q4_K"?144:210;
    for(let i=0;i<hidden/256;i++)out.set(decode(bytes,offset+i*blockBytes),i*256);
  }else for(let i=0;i<hidden;i++)out[i]=scalar(bytes,offset+i*(dtype==="F32"?4:2),dtype);
  return out;
}
export function decodeVectorTensor({bytes,dtype,shape}){
  if(!Array.isArray(shape)||shape.length!==1)throw new TypeError("expected rank-1 vector tensor");
  const n=shape[0],stride=dtype==="F32"?4:2;
  if(!["F32","F16","BF16"].includes(dtype)||bytes.length!==n*stride)throw new Error("unsupported vector tensor dtype or length");
  const out=new Float32Array(n);for(let i=0;i<n;i++)out[i]=scalar(bytes,i*stride,dtype);return out;
}
export function rmsNorm(input,weight,epsilon=1e-6){
  if(input.length!==weight.length)throw new RangeError("RMSNorm input and weight widths differ");
  let sum=0;for(let i=0;i<input.length;i++)sum+=input[i]*input[i];
  const scale=1/Math.sqrt(sum/input.length+epsilon),out=new Float32Array(input.length);
  for(let i=0;i<input.length;i++)out[i]=input[i]*scale*weight[i];
  return out;
}
export function projectVocabularyChunk({bytes,dtype,hidden,hiddenSize,rowCount}){
  if(dtype==="Q4_K")return q4kMatvec({bytes,input:hidden,outputSize:rowCount,inputSize:hiddenSize});
  if(dtype==="Q6_K")return q6kMatvec({bytes,input:hidden,outputSize:rowCount,inputSize:hiddenSize});
  const rowBytes=dtype==="F16"||dtype==="BF16"?hiddenSize*2:dtype==="F32"?hiddenSize*4:0;
  if(!rowBytes||bytes.length!==rowCount*rowBytes)throw new Error("unsupported output-head chunk dtype or length");
  const view=new DataView(bytes.buffer,bytes.byteOffset,bytes.byteLength),out=new Float32Array(rowCount);
  for(let r=0;r<rowCount;r++){let sum=0,base=r*rowBytes;for(let i=0;i<hiddenSize;i++)sum+=scalar(bytes,base+i*(dtype==="F32"?4:2),dtype)*hidden[i];out[r]=sum;}
  return out;
}
export async function projectVocabulary({bucket,chunks,hidden,hiddenSize,vocabSize,concurrency=2}){
  if(!Array.isArray(chunks)||!chunks.length)throw new TypeError("output-head chunks are required");
  if(!Number.isSafeInteger(concurrency)||concurrency<1||concurrency>4)throw new RangeError("projection concurrency must be between 1 and 4");
  const logits=new Float32Array(vocabSize);
  let cursor=0;
  async function run(){
    while(true){
      const index=cursor++;
      if(index>=chunks.length)return;
      const chunk=chunks[index];
      const options=chunk.offset!==undefined?{range:{offset:chunk.offset,length:chunk.byteLength}}:undefined;
      const obj=await bucket.get(chunk.objectKey,options);
      if(!obj)throw new Error("missing output-head chunk "+chunk.objectKey);
      const bytes=new Uint8Array(await obj.arrayBuffer());
      const values=projectVocabularyChunk({bytes,dtype:chunk.dtype,hidden,hiddenSize,rowCount:chunk.rowCount});
      logits.set(values,chunk.firstToken);
    }
  }
  await Promise.all(Array.from({length:Math.min(concurrency,chunks.length)},run));
  return logits;
}

export class Qwen3EmbeddingStore {
  constructor({bucket,descriptor,hiddenSize,vocabSize}){this.bucket=bucket;this.descriptor=descriptor;this.hiddenSize=hiddenSize;this.vocabSize=vocabSize;this.rowBytes=descriptor.dtype==="Q4_K"?(hiddenSize/256)*144:descriptor.dtype==="Q6_K"?(hiddenSize/256)*210:descriptor.dtype==="F32"?hiddenSize*4:hiddenSize*2;}
  findChunk(tokenId){
    if(!Number.isSafeInteger(tokenId)||tokenId<0||tokenId>=this.vocabSize)throw new RangeError("embedding token id out of range");
    const chunk=this.descriptor.chunks.find(c=>tokenId>=c.firstToken&&tokenId<c.firstToken+c.rowCount);
    if(!chunk)throw new Error("embedding manifest has no chunk for token "+tokenId);
    return chunk;
  }
  async get(tokenId){
    const chunk=this.findChunk(tokenId),offset=(chunk.offset||0)+(tokenId-chunk.firstToken)*this.rowBytes;
    const obj=await this.bucket.get(chunk.objectKey,{range:{offset,length:this.rowBytes}});
    if(!obj)throw new Error("missing embedding tensor chunk "+chunk.objectKey);
    const bytes=new Uint8Array(await obj.arrayBuffer());
    if(bytes.length!==this.rowBytes)throw new Error("embedding row range length mismatch");
    return embeddingRow({bytes,dtype:this.descriptor.dtype,shape:[this.hiddenSize,1],tokenId:0});
  }
  async getMany(tokenIds){
    if(!Array.isArray(tokenIds))throw new TypeError("embedding token ids must be an array");
    const result=new Array(tokenIds.length),groups=new Map();
    for(let i=0;i<tokenIds.length;i++){
      const chunk=this.findChunk(tokenIds[i]);
      let group=groups.get(chunk);
      if(!group){group=[];groups.set(chunk,group);}
      group.push({index:i,tokenId:tokenIds[i]});
    }
    // Fetch each touched embedding chunk once per prefill batch, then retain only
    // the requested decoded rows. This bounds peak memory to one chunk at a time.
    for(const [chunk,items] of groups){
      const options=chunk.offset!==undefined?{range:{offset:chunk.offset,length:chunk.byteLength}}:undefined;
      const obj=await this.bucket.get(chunk.objectKey,options);
      if(!obj)throw new Error("missing embedding tensor chunk "+chunk.objectKey);
      const bytes=new Uint8Array(await obj.arrayBuffer());
      const expected=chunk.byteLength??chunk.rowCount*this.rowBytes;
      if(bytes.byteLength!==expected)throw new Error("embedding chunk byte length mismatch for "+chunk.objectKey);
      for(const item of items){
        const start=(item.tokenId-chunk.firstToken)*this.rowBytes,end=start+this.rowBytes;
        if(end>bytes.byteLength)throw new Error("embedding row exceeds chunk "+chunk.objectKey);
        result[item.index]=embeddingRow({bytes:bytes.subarray(start,end),dtype:this.descriptor.dtype,shape:[this.hiddenSize,1],tokenId:0});
      }
    }
    return result;
  }
}
