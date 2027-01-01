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
/** Fused Q4_K dot product; no temporary dequantized block allocations. */
export function q4kMatvec({bytes,input,outputSize,inputSize}){
  if(!(input instanceof Float32Array)||!(bytes instanceof Uint8Array))throw new TypeError("Q4_K matvec requires Uint8Array weights and Float32Array input");
  if(!Number.isSafeInteger(inputSize)||!Number.isSafeInteger(outputSize)||input.length!==inputSize||inputSize%256!==0||bytes.length!==outputSize*(inputSize/256)*144)throw new RangeError("Q4_K matrix dimensions or byte length mismatch");
  const out=new Float32Array(outputSize),blocksPerRow=inputSize/256,view=new DataView(bytes.buffer,bytes.byteOffset,bytes.byteLength);
  for(let row=0;row<outputSize;row++){
    let sum=0,base=row*blocksPerRow*144;
    for(let bi=0;bi<blocksPerRow;bi++){
      const off=base+bi*144,d=halfToFloat(view.getUint16(off,true)),dm=halfToFloat(view.getUint16(off+2,true));
      const scales=bytes.subarray(off+4,off+16),packed=off+16,xBase=bi*256;
      for(let g=0;g<4;g++){
        const [s0,m0]=scaleMin(g*2,scales),[s1,m1]=scaleMin(g*2+1,scales),qBase=packed+g*32,x0=xBase+g*64;
        const a=d*s0,b=dm*m0,c=d*s1,e=dm*m1;
        for(let j=0;j<32;j++){
          const q=bytes[qBase+j];
          sum+=(a*(q&15)-b)*input[x0+j];
          sum+=(c*(q>>>4)-e)*input[x0+j+32];
        }
      }
    }
    out[row]=sum;
  }
  return out;
}
/** Fused Q6_K dot product; preserves GGML's 256-value block ordering. */
export function q6kMatvec({bytes,input,outputSize,inputSize}){
  if(!(input instanceof Float32Array)||!(bytes instanceof Uint8Array))throw new TypeError("Q6_K matvec requires Uint8Array weights and Float32Array input");
  if(!Number.isSafeInteger(inputSize)||!Number.isSafeInteger(outputSize)||input.length!==inputSize||inputSize%256!==0||bytes.length!==outputSize*(inputSize/256)*210)throw new RangeError("Q6_K matrix dimensions or byte length mismatch");
  const out=new Float32Array(outputSize),blocks=inputSize/256,view=new DataView(bytes.buffer,bytes.byteOffset,bytes.byteLength);
  for(let row=0;row<outputSize;row++){
    let sum=0,base=row*blocks*210;
    for(let bi=0;bi<blocks;bi++){
      const off=base+bi*210,ql=off,qh=off+128,sc=off+192,d=halfToFloat(view.getUint16(off+208,true)),xBase=bi*256;
      const scales=new Int8Array(bytes.buffer,bytes.byteOffset+sc,16);
      for(let n=0;n<256;n+=128)for(let l=0;l<32;l++){
        const is=(n>>4)+(l>>4),hi=bytes[qh+(n>>2)+l],a=bytes[ql+(n>>1)+l],b=bytes[ql+(n>>1)+l+32];
        const q1=(a&15)|((hi&3)<<4),q2=(b&15)|(((hi>>2)&3)<<4),q3=(a>>4)|(((hi>>4)&3)<<4),q4=(b>>4)|(((hi>>6)&3)<<4);
        const x=xBase+n+l;
        sum+=d*scales[is]*(q1-32)*input[x];
        sum+=d*scales[is+2]*(q2-32)*input[x+32];
        sum+=d*scales[is+4]*(q3-32)*input[x+64];
        sum+=d*scales[is+6]*(q4-32)*input[x+96];
      }
    }
    out[row]=sum;
  }
  return out;
}
