import { parseGGUF } from "../../runtime/formats/gguf.mjs";
import { planQwen3LayerShards } from "../../runtime/distributed/shard-manifest.mjs";

const MODEL_URL="https://huggingface.co/Qwen/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q4_K_M.gguf";
const PREFIX="qwen3-4b-q4km/v1";
const HEADER_KEY=PREFIX+"/import/gguf-header.bin";
const ALLOWED=new Set(["Q4_K","Q6_K","F16","F32","BF16"]);
const REQUIRED=["attn_norm.weight","attn_q.weight","attn_k.weight","attn_v.weight","attn_q_norm.weight","attn_k_norm.weight","attn_output.weight","ffn_norm.weight","ffn_gate.weight","ffn_up.weight","ffn_down.weight"];

async function readHeader(env){
  let obj=await env.WEIGHTS.get(HEADER_KEY);
  if(!obj){
    const res=await fetch(MODEL_URL,{headers:{Range:"bytes=0-16777215"}});
    if(res.status!==206)throw new Error("Hugging Face did not honor the GGUF header Range request (status "+res.status+")");
    await env.WEIGHTS.put(HEADER_KEY,res.body,{httpMetadata:{contentType:"application/octet-stream"}});
    obj=await env.WEIGHTS.get(HEADER_KEY);
  }
  const bytes=new Uint8Array(await obj.arrayBuffer());
  const parsed=parseGGUF(bytes,{allowTruncatedTensorData:true});
  return {bytes,parsed};
}
function modelConfig(meta){
  const get=(k,fallback)=>meta["qwen3."+k]??fallback;
  const hiddenSize=get("embedding_length",2560),attentionHeads=get("attention.head_count",32),kvHeads=get("attention.head_count_kv",8);
  return {layers:get("block_count",36),hiddenSize,attentionHeads,kvHeads,headDim:hiddenSize/attentionHeads,intermediateSize:get("feed_forward_length",9728),vocabSize:(meta["tokenizer.ggml.tokens"]||[]).length,contextLength:get("context_length",40960),ropeTheta:get("rope.freq_base",1000000),rmsNormEpsilon:get("attention.layer_norm_rms_epsilon",1e-6)};
}
export class Qwen3CheckpointImporterDO{
  constructor(ctx,env){this.ctx=ctx;this.env=env;this.index=null;}
  async indexGGUF(){if(this.index)return this.index;const {parsed}=await readHeader(this.env);this.index=parsed;return parsed;}
  async fetch(request){
    const url=new URL(request.url),parts=url.pathname.split("/").filter(Boolean);
    if(request.method!=="POST")return new Response("Method not allowed",{status:405});
    const auth=request.headers.get("authorization");
    if(!this.env.IMPORT_TOKEN||auth!=="Bearer "+this.env.IMPORT_TOKEN)return new Response("Unauthorized",{status:401});
    if(parts[0]==="import"&&parts[1]==="layer"&&/^\d+$/.test(parts[2]||""))return this.importLayer(Number(parts[2]));
    if(parts[0]==="import"&&parts[1]==="finalize")return this.finalize();
    return new Response("Not found",{status:404});
  }
  async importLayer(layer){
    const parsed=await this.indexGGUF(),cfg=modelConfig(parsed.metadata);
    if(layer<0||layer>=cfg.layers)return Response.json({error:"layer out of range"},{status:400});
    const selected=parsed.tensors.filter(t=>t.name.startsWith("blk."+layer+"."));
    if(!selected.length)throw new Error("GGUF contains no tensors for layer "+layer);
    const names=new Set(selected.map(t=>t.name.slice(("blk."+layer+".").length)));
    const missing=REQUIRED.filter(n=>!names.has(n));
    if(missing.length)throw new Error("layer "+layer+" is missing Qwen3 tensors: "+missing.join(", "));
    let weightBytes=0;const tensors=[];
    for(const t of selected){
      if(!ALLOWED.has(t.typeName))throw new Error("unsupported Q4_K_M tensor type "+t.typeName+" for "+t.name);
      if(!Number.isSafeInteger(t.byteLength)||t.byteLength<=0)throw new Error("invalid tensor byte length for "+t.name);
      const key=PREFIX+"/tensors/"+layer+"/"+t.name+".bin";
      const existing=await this.env.WEIGHTS.head(key);
      if(!existing||existing.size!==t.byteLength){
        const res=await fetch(MODEL_URL,{headers:{Range:"bytes="+t.offset+"-"+(t.offset+t.byteLength-1)}});
        if(res.status!==206)throw new Error("range fetch failed for "+t.name+" (status "+res.status+")");
        const range=res.headers.get("content-range");
        if(range&&!range.startsWith("bytes "+t.offset+"-"))throw new Error("wrong Content-Range for "+t.name);
        await this.env.WEIGHTS.put(key,res.body,{httpMetadata:{contentType:"application/octet-stream"}});
      }
      tensors.push({name:t.name,dtype:t.typeName,shape:t.shape,offset:0,byteLength:t.byteLength,objectKey:key});
      weightBytes+=t.byteLength;
    }
    const layerInfo={layer,weightBytes,tensors};
    await this.env.WEIGHTS.put(PREFIX+"/import/layers/"+layer+".json",JSON.stringify(layerInfo),{httpMetadata:{contentType:"application/json"}});
    return Response.json({ok:true,layer,tensorCount:tensors.length,weightBytes});
  }
  async finalize(){
    const parsed=await this.indexGGUF(),cfg=modelConfig(parsed.metadata),layerRecords=[];
    for(let layer=0;layer<cfg.layers;layer++){
      const obj=await this.env.WEIGHTS.get(PREFIX+"/import/layers/"+layer+".json");
      if(!obj)return Response.json({error:"layer "+layer+" has not been imported"},{status:409});
      layerRecords.push(await obj.json());
    }
    const plan=planQwen3LayerShards({layerTensorBytes:layerRecords.map(x=>x.weightBytes),maxWeightBytes:80*1024*1024,runtimeReserveBytes:48*1024*1024,memoryLimitBytes:128*1024*1024});
    const shards=plan.shards.map(s=>({id:s.id,firstLayer:s.firstLayer,lastLayerExclusive:s.lastLayerExclusive,weightBytes:s.weightBytes,tensors:layerRecords.slice(s.firstLayer,s.lastLayerExclusive).flatMap(x=>x.tensors)}));
    const manifest={schemaVersion:1,modelId:"Qwen/Qwen3-4B-GGUF:Q4_K_M",architecture:"qwen3",format:"gguf",quantization:"Q4_K_M",layerCount:cfg.layers,hiddenSize:cfg.hiddenSize,dimensions:cfg,contextLength:cfg.contextLength,runtimeContextLength:1024,ropeTheta:cfg.ropeTheta,rmsNormEpsilon:cfg.rmsNormEpsilon,bucketPrefix:PREFIX,source:{url:MODEL_URL,bytes:2497280256,formatVersion:parsed.version},shards};
    await this.env.WEIGHTS.put(PREFIX+"/manifest.json",JSON.stringify(manifest),{httpMetadata:{contentType:"application/json"}});
    return Response.json({ok:true,modelId:manifest.modelId,shardCount:shards.length,totalWeightBytes:shards.reduce((n,s)=>n+s.weightBytes,0),shards:shards.map(s=>({id:s.id,firstLayer:s.firstLayer,lastLayerExclusive:s.lastLayerExclusive,weightBytes:s.weightBytes}))});
  }
}
