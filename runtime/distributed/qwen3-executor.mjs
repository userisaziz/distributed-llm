import { decodeQ4KBlock, q4kMatvec, q6kMatvec } from "./q4k-matvec.mjs";

function f16(h){const sign=(h&0x8000)?-1:1,e=(h>>>10)&31,m=h&1023;if(e===0)return sign*Math.pow(2,-14)*(m/1024);if(e===31)return m?NaN:sign*Infinity;return sign*Math.pow(2,e-15)*(1+m/1024);}
function f32(bytes,offset){return new DataView(bytes.buffer,bytes.byteOffset,bytes.byteLength).getFloat32(offset,true);}
function readVector(t){
  if(!t||!Array.isArray(t.shape)||t.shape.length!==1)throw new Error("expected vector tensor");
  const n=t.shape[0],b=t.bytes;
  if(t.dtype==="F32"){if(b.length!==n*4)throw new Error("F32 vector length mismatch");const out=new Float32Array(n);for(let i=0;i<n;i++)out[i]=f32(b,i*4);return out;}
  if(t.dtype==="F16"||t.dtype==="BF16"){if(b.length!==n*2)throw new Error(t.dtype+" vector length mismatch");const v=new DataView(b.buffer,b.byteOffset,b.byteLength),out=new Float32Array(n);for(let i=0;i<n;i++){const h=v.getUint16(i*2,true);if(t.dtype==="F16")out[i]=f16(h);else{const tmp=new DataView(new ArrayBuffer(4));tmp.setUint32(0,h<<16,true);out[i]=tmp.getFloat32(0,true);}}return out;}
  throw new Error("unsupported vector dtype "+t.dtype);
}
function matvec(t,x){
  if(!t||!Array.isArray(t.shape)||t.shape.length!==2)throw new Error("expected matrix tensor");
  const input=t.shape[0],output=t.shape[1],b=t.bytes;
  if(x.length!==input)throw new RangeError("matrix input dimension mismatch");
  const out=new Float32Array(output);
  if(t.dtype==="Q4_K")return q4kMatvec({bytes:b,input:x,outputSize:output,inputSize:input});
  if(t.dtype==="Q6_K")return q6kMatvec({bytes:b,input:x,outputSize:output,inputSize:input});
  if(t.dtype==="Q4_K"||t.dtype==="Q6_K"){
    const blockBytes=t.dtype==="Q4_K"?144:210;
    if(input%256||b.length!==output*(input/256)*blockBytes)throw new RangeError("quantized matrix layout mismatch");
    const blocks=input/256;
    for(let row=0;row<output;row++){let sum=0;for(let bi=0;bi<blocks;bi++){const off=(row*blocks+bi)*blockBytes;const w=t.dtype==="Q4_K"?decodeQ4KBlock(b,off):decodeQ6KBlock(b,off);const base=bi*256;for(let j=0;j<256;j++)sum+=w[j]*x[base+j];}out[row]=sum;}
    return out;
  }
  const view=new DataView(b.buffer,b.byteOffset,b.byteLength);
  if(t.dtype==="F32"&&b.length===input*output*4){for(let r=0;r<output;r++){let sum=0,base=r*input*4;for(let i=0;i<input;i++)sum+=view.getFloat32(base+i*4,true)*x[i];out[r]=sum;}return out;}
  if((t.dtype==="F16"||t.dtype==="BF16")&&b.length===input*output*2){for(let r=0;r<output;r++){let sum=0,base=r*input*2;for(let i=0;i<input;i++){const h=view.getUint16(base+i*2,true),w=t.dtype==="F16"?f16(h):(()=>{const v=new DataView(new ArrayBuffer(4));v.setUint32(0,h<<16,true);return v.getFloat32(0,true);})();sum+=w*x[i];}out[r]=sum;}return out;}
  throw new Error("unsupported matrix dtype/layout "+t.dtype);
}
function decodeQ6KBlock(bytes,offset=0){
  if(!(bytes instanceof Uint8Array)||offset<0||offset+210>bytes.length)throw new RangeError("invalid Q6_K block");
  const ql=bytes.subarray(offset,offset+128),qh=bytes.subarray(offset+128,offset+192),sc=new Int8Array(bytes.buffer,bytes.byteOffset+offset+192,16),v=new DataView(bytes.buffer,bytes.byteOffset,bytes.byteLength),d=f16(v.getUint16(offset+208,true)),out=new Float32Array(256);
  for(let n=0;n<256;n+=128){for(let l=0;l<32;l++){const is=(n>>4)+(l>>4),qhByte=qh[(n>>2)+l],a=ql[(n>>1)+l],b=ql[(n>>1)+l+32];const q1=(a&15)|((qhByte&3)<<4),q2=(b&15)|(((qhByte>>2)&3)<<4),q3=(a>>4)|(((qhByte>>4)&3)<<4),q4=(b>>4)|(((qhByte>>6)&3)<<4);out[n+l]=d*sc[is]* (q1-32);out[n+l+32]=d*sc[is+2]*(q2-32);out[n+l+64]=d*sc[is+4]*(q3-32);out[n+l+96]=d*sc[is+6]*(q4-32);}}
  return out;
}
function rms(x,w,eps){let s=0;for(let i=0;i<x.length;i++)s+=x[i]*x[i];const k=1/Math.sqrt(s/x.length+eps),o=new Float32Array(x.length);for(let i=0;i<x.length;i++)o[i]=x[i]*k*w[i];return o;}
function add(a,b){for(let i=0;i<a.length;i++)a[i]+=b[i];return a;}
function rope(x,pos,heads,dim,theta){const out=new Float32Array(x),half=dim/2;for(let h=0;h<heads;h++)for(let i=0;i<half;i++){const a=pos/Math.pow(theta,i/half),c=Math.cos(a),s=Math.sin(a),p=h*dim+i,q=p+half,u=x[p],v=x[q];out[p]=u*c-v*s;out[q]=u*s+v*c;}return out;}
function headNorm(x,w,heads,dim,eps){const o=new Float32Array(x.length);for(let h=0;h<heads;h++)o.set(rms(x.subarray(h*dim,(h+1)*dim),w,eps),h*dim);return o;}
function get(tensors,name){const t=tensors[name];if(!t)throw new Error("missing Qwen3 shard tensor "+name);return t;}
function attention(q,ks,vs,qHeads,kvHeads,dim){const out=new Float32Array(q.length),group=qHeads/kvHeads,scale=1/Math.sqrt(dim);for(let h=0;h<qHeads;h++){const qb=h*dim,kb=Math.floor(h/group)*dim,scores=new Float64Array(ks.length);let max=-Infinity;for(let p=0;p<ks.length;p++){let d=0;for(let j=0;j<dim;j++)d+=q[qb+j]*ks[p][kb+j];scores[p]=d*scale;if(scores[p]>max)max=scores[p];}let sum=0;for(let p=0;p<scores.length;p++){scores[p]=Math.exp(scores[p]-max);sum+=scores[p];}for(let j=0;j<dim;j++){let a=0;for(let p=0;p<vs.length;p++)a+=(scores[p]/sum)*vs[p][kb+j];out[qb+j]=a;}}return out;}
/** Executes only the contiguous Qwen3 layers assigned to one shard. */
export class Qwen3ShardExecutor{
  constructor(manifest){this.manifest=manifest;this.d=manifest.dimensions||manifest;this.eps=manifest.rmsNormEpsilon??1e-6;this.theta=manifest.ropeTheta??1000000;}
  forward({shard,hidden,position,kv}){
    const {hiddenSize:h,attentionHeads:qh,kvHeads:kh,headDim:hd,intermediateSize:m}=this.d;
    let x=new Float32Array(hidden);
    for(let i=shard.firstLayer;i<shard.lastLayerExclusive;i++){
      const p="blk."+i+".",t=shard.tensors;
      const inputNorm=readVector(get(t,p+"attn_norm.weight")),postNorm=readVector(get(t,p+"ffn_norm.weight"));
      const qNorm=readVector(get(t,p+"attn_q_norm.weight")),kNorm=readVector(get(t,p+"attn_k_norm.weight"));
      const n=rms(x,inputNorm,this.eps);
      const q=headNorm(matvec(get(t,p+"attn_q.weight"),n),qNorm,qh,hd,this.eps);
      const k=headNorm(matvec(get(t,p+"attn_k.weight"),n),kNorm,kh,hd,this.eps);
      const v=matvec(get(t,p+"attn_v.weight"),n);
      const qRot=rope(q,position,qh,hd,this.theta),kRot=rope(k,position,kh,hd,this.theta);
      const layer=(kv[i] ||= {k:[],v:[]});layer.k.push(kRot);layer.v.push(v);
      x=add(new Float32Array(x),matvec(get(t,p+"attn_output.weight"),attention(qRot,layer.k,layer.v,qh,kh,hd)));
      const f=rms(x,postNorm,this.eps),gate=matvec(get(t,p+"ffn_gate.weight"),f),up=matvec(get(t,p+"ffn_up.weight"),f);
      for(let j=0;j<gate.length;j++)gate[j]=(gate[j]/(1+Math.exp(-gate[j])))*up[j];
      x=add(x,matvec(get(t,p+"ffn_down.weight"),gate));
    }
    return x;
  }
}
export { decodeQ6KBlock };
