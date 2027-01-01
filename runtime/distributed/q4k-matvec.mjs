function halfToFloat(h){
  const sign=(h&0x8000)?-1:1,exp=(h>>>10)&31,mant=h&1023;
  if(exp===0)return sign*Math.pow(2,-14)*(mant/1024);
  if(exp===31)return mant?NaN:sign*Infinity;
  return sign*Math.pow(2,exp-15)*(1+mant/1024);
}
function scaleMin(index,s){
  if(index<4)return [s[index]&63,s[index+4]&63];
  return [(s[index+4]&15)|((s[index-4]>>>6)<<4),(s[index+4]>>>4)|((s[index]>>>6)<<4)];
}
export function decodeQ4KBlock(bytes,offset=0){
  if(!(bytes instanceof Uint8Array)||!Number.isSafeInteger(offset)||offset<0||offset+144>bytes.length)throw new RangeError("invalid Q4_K block");
  const v=new DataView(bytes.buffer,bytes.byteOffset,bytes.byteLength),d=halfToFloat(v.getUint16(offset,true)),dm=halfToFloat(v.getUint16(offset+2,true)),s=bytes.subarray(offset+4,offset+16),q=bytes.subarray(offset+16,offset+144),out=new Float32Array(256);
  for(let g=0;g<4;g++){
    const [s0,m0]=scaleMin(g*2,s),[s1,m1]=scaleMin(g*2+1,s);
    for(let i=0;i<32;i++){const b=q[g*32+i];out[g*64+i]=d*s0*(b&15)-dm*m0;out[g*64+i+32]=d*s1*(b>>>4)-dm*m1;}
  }
  return out;
}
/** Matrix-vector product for GGUF Q4_K [input, output] tensors (GGML ne[0], ne[1]). */
export function q4kMatvec({bytes,input,outputSize,inputSize}){
  if(!(input instanceof Float32Array)||!(bytes instanceof Uint8Array))throw new TypeError("Q4_K matvec requires Uint8Array weights and Float32Array input");
  if(!Number.isSafeInteger(inputSize)||!Number.isSafeInteger(outputSize)||input.length!==inputSize||inputSize%256!==0||bytes.length!==outputSize*(inputSize/256)*144)throw new RangeError("Q4_K matrix dimensions or byte length mismatch");
  const out=new Float32Array(outputSize),blocksPerRow=inputSize/256;
  for(let row=0;row<outputSize;row++){
    let sum=0,base=row*blocksPerRow*144;
    for(let b=0;b<blocksPerRow;b++){
      const w=decodeQ4KBlock(bytes,base+b*144),x=b*256;
      for(let j=0;j<256;j++)sum+=w[j]*input[x+j];
    }
    out[row]=sum;
  }
  return out;
}
