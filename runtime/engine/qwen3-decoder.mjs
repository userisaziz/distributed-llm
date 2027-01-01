import { assertManifest } from "../model-manifest.mjs";
import { linear, rmsNorm, silu, groupedQueryAttention } from "../kernels/reference.mjs";
import "../architectures/qwen3.mjs";
import { getArchitecture } from "../architectures/registry.mjs";

function asF32(value, name) {
  if (value instanceof Float32Array) return value;
  if (ArrayBuffer.isView(value) || Array.isArray(value)) return Float32Array.from(value);
  throw new TypeError("missing or unsupported tensor: " + name + " (expected decoded Float32Array)");
}
function addInPlace(a, b) {
  if (a.length !== b.length) throw new RangeError("residual dimensions do not match");
  for (let i=0;i<a.length;i++) a[i]+=b[i];
  return a;
}
function ropeNeoX(x, position, heads, headDim, theta) {
  if (headDim % 2) throw new RangeError("Qwen3 RoPE requires an even head dimension");
  const out=new Float32Array(x);
  for(let h=0;h<heads;h++){
    const base=h*headDim, half=headDim/2;
    for(let i=0;i<half;i++){
      const angle=position/Math.pow(theta, i/half), c=Math.cos(angle), s=Math.sin(angle);
      const a=x[base+i], b=x[base+i+half];
      out[base+i]=a*c-b*s; out[base+i+half]=a*s+b*c;
    }
  }
  return out;
}
function normHeads(x, weight, heads, headDim, epsilon) {
  const out=new Float32Array(x.length);
  for(let h=0;h<heads;h++) out.set(rmsNorm(x.subarray(h*headDim,(h+1)*headDim),weight,epsilon),h*headDim);
  return out;
}
function argmax(x) {
  let best=0; for(let i=1;i<x.length;i++) if(x[i]>x[best]) best=i; return best;
}

/**
 * Executable reference Qwen3 decoder for already-decoded F32 tensors.
 * Weight matrices use Hugging Face [out_features, in_features] row-major layout.
 * This is deliberately a correctness backend; it is not a production-speed backend.
 */
export class Qwen3Decoder {
  constructor({ manifest, tensors, maxContext = manifest?.contextLength }) {
    this.manifest=assertManifest(manifest);
    if(this.manifest.architecture!=="qwen3") throw new TypeError("Qwen3Decoder only accepts architecture=qwen3");
    getArchitecture("qwen3").validate(this.manifest);
    if(!tensors || typeof tensors!=="object") throw new TypeError("decoded tensor map is required");
    this.d=this.manifest.dimensions;
    this.maxContext=Math.min(maxContext,this.manifest.contextLength);
    if(!Number.isSafeInteger(this.maxContext)||this.maxContext<=0) throw new RangeError("invalid maxContext");
    this.epsilon=this.manifest.rmsNormEpsilon ?? 1e-6;
    this.theta=this.manifest.ropeTheta ?? 1000000;
    this.w={};
    const get=(name)=>{ if(!(name in tensors)) throw new Error("missing model tensor: "+name); return asF32(tensors[name],name); };
    this.w.embed=get("model.embed_tokens.weight");
    this.w.finalNorm=get("model.norm.weight");
    this.w.head=tensors["lm_head.weight"] ? asF32(tensors["lm_head.weight"],"lm_head.weight") : this.w.embed;
    const {hiddenSize:h,vocabSize:v,layers:n,attentionHeads:qh,kvHeads:kh,headDim:hd,intermediateSize:m}=this.d;
    if(this.w.embed.length!==v*h) throw new RangeError("embedding tensor shape does not match vocabSize * hiddenSize");
    if(this.w.finalNorm.length!==h || this.w.head.length!==v*h) throw new RangeError("final norm or LM head shape mismatch");
    this.layers=[];
    for(let i=0;i<n;i++){
      const p="model.layers."+i+".";
      const layer={
        inputNorm:get(p+"input_layernorm.weight"),
        q:get(p+"self_attn.q_proj.weight"), k:get(p+"self_attn.k_proj.weight"), v:get(p+"self_attn.v_proj.weight"),
        qNorm:get(p+"self_attn.q_norm.weight"), kNorm:get(p+"self_attn.k_norm.weight"),
        o:get(p+"self_attn.o_proj.weight"), postNorm:get(p+"post_attention_layernorm.weight"),
        gate:get(p+"mlp.gate_proj.weight"), up:get(p+"mlp.up_proj.weight"), down:get(p+"mlp.down_proj.weight"),
        cacheK:[],cacheV:[]
      };
      const shape=(name,x,rows,cols)=>{if(x.length!==rows*cols)throw new RangeError(name+" has "+x.length+" values; expected "+(rows*cols));};
      shape(p+"q_proj",layer.q,qh*hd,h); shape(p+"k_proj",layer.k,kh*hd,h); shape(p+"v_proj",layer.v,kh*hd,h);
      shape(p+"o_proj",layer.o,h,qh*hd); shape(p+"gate_proj",layer.gate,m,h); shape(p+"up_proj",layer.up,m,h); shape(p+"down_proj",layer.down,h,m);
      if(layer.inputNorm.length!==h||layer.postNorm.length!==h||layer.qNorm.length!==hd||layer.kNorm.length!==hd)throw new RangeError("normalization tensor shape mismatch in "+p);
      this.layers.push(layer);
    }
    this.position=0;
  }
  reset(){for(const l of this.layers){l.cacheK.length=0;l.cacheV.length=0;}this.position=0;}
  step(tokenId){
    const {hiddenSize:h,vocabSize:v,attentionHeads:qh,kvHeads:kh,headDim:hd,intermediateSize:m}=this.d;
    if(!Number.isSafeInteger(tokenId)||tokenId<0||tokenId>=v)throw new RangeError("token ID outside vocabulary");
    if(this.position>=this.maxContext)throw new RangeError("model context length exceeded");
    const pos=this.position++, hidden=this.w.embed.subarray(tokenId*h,(tokenId+1)*h);
    let x=new Float32Array(hidden);
    for(const l of this.layers){
      const residual=new Float32Array(x);
      const n=rmsNorm(x,l.inputNorm,this.epsilon);
      const q=normHeads(linear(n,l.q,qh*hd,h),l.qNorm,qh,hd,this.epsilon);
      const k=normHeads(linear(n,l.k,kh*hd,h),l.kNorm,kh,hd,this.epsilon);
      const value=linear(n,l.v,kh*hd,h);
      l.cacheK.push(ropeNeoX(k,pos,kh,hd,this.theta));
      l.cacheV.push(value);
      const qr=ropeNeoX(q,pos,qh,hd,this.theta);
      const attended=groupedQueryAttention(qr,l.cacheK,l.cacheV,{queryHeads:qh,kvHeads:kh,headDim:hd});
      x=addInPlace(residual,linear(attended,l.o,h,qh*hd));
      const residual2=new Float32Array(x);
      const ff=rmsNorm(x,l.postNorm,this.epsilon);
      const gate=silu(linear(ff,l.gate,m,h)), up=linear(ff,l.up,m,h);
      for(let j=0;j<m;j++)gate[j]*=up[j];
      x=addInPlace(residual2,linear(gate,l.down,h,m));
    }
    const normalized=rmsNorm(x,this.w.finalNorm,this.epsilon);
    return linear(normalized,this.w.head,v,h);
  }
  prefill(tokenIds){
    if(!Array.isArray(tokenIds)&&!(tokenIds instanceof Int32Array)&&!(tokenIds instanceof Uint32Array))throw new TypeError("tokenIds must be an array of integer IDs");
    if(!tokenIds.length)throw new RangeError("prompt must contain at least one token");
    if(tokenIds.length>this.maxContext)throw new RangeError("prompt exceeds model context length");
    let logits=null;for(const id of tokenIds)logits=this.step(id);
    return logits;
  }
  generate({promptTokenIds,maxTokens=32,eosTokenIds=[]}={}){
    if(!Number.isSafeInteger(maxTokens)||maxTokens<1||maxTokens>this.maxContext)throw new RangeError("invalid maxTokens");
    let logits=this.prefill(promptTokenIds), generated=[];
    for(let i=0;i<maxTokens;i++){
      const id=argmax(logits);generated.push(id);
      if(eosTokenIds.includes(id))break;
      if(this.position>=this.maxContext)break;
      logits=this.step(id);
    }
    return {tokenIds:generated,finishReason:generated.length&&eosTokenIds.includes(generated.at(-1))?"stop":(this.position>=this.maxContext?"length":"max_tokens")};
  }
}
