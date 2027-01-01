import { parseGGUF } from "../../runtime/formats/gguf.mjs";
import { planQwen3LayerShards } from "../../runtime/distributed/shard-manifest.mjs";

const MODEL_URL="https://huggingface.co/Qwen/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q4_K_M.gguf";
const PREFIX="qwen3-4b-q4km/v1";
const HEADER_KEY=PREFIX+"/import/gguf-header.bin";
const ALLOWED=new Set(["Q4_K","Q6_K","F16","F32","BF16"]);
const REQUIRED=["attn_norm.weight","attn_q.weight","attn_k.weight","attn_v.weight","attn_q_norm.weight","attn_k_norm.weight","attn_output.weight","ffn_norm.weight","ffn_gate.weight","ffn_up.weight","ffn_down.weight"];
const GLOBALS_KEY=PREFIX+"/import/globals.json";
const GLOBAL_PROGRESS_KEY=PREFIX+"/import/globals-progress.json";
const GLOBAL_TASKS_KEY=PREFIX+"/import/globals-tasks.json";
function tensorRowBytes(t){if(!t.shape||t.shape.length!==2||!Number.isSafeInteger(t.shape[1])||t.shape[1]<=0||t.byteLength%t.shape[1]!==0)throw new Error("invalid global tensor layout for "+t.name);return t.byteLength/t.shape[1];}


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
    if(parts[0]==="import"&&parts[1]==="globals"&&parts[2]==="next")return this.importGlobalsNext();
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

  async putRange(t,offset,length,key){
    const existing=await this.env.WEIGHTS.head(key);
    if(existing&&existing.size===length)return;
    const start=t.offset+offset,end=start+length-1;
    const res=await fetch(MODEL_URL,{headers:{Range:"bytes="+start+"-"+end}});
    if(res.status!==206)throw new Error("range fetch failed for "+t.name+" (status "+res.status+")");
    const range=res.headers.get("content-range");
    if(range&&!range.startsWith("bytes "+start+"-"))throw new Error("wrong Content-Range for "+t.name);
    await this.env.WEIGHTS.put(key,res.body,{httpMetadata:{contentType:"application/octet-stream"}});
  }
  async prepareGlobals(parsed,cfg){
    const old=await this.env.WEIGHTS.get(GLOBAL_TASKS_KEY);if(old)return old.json();
    const find=name=>parsed.tensors.find(t=>t.name===name);
    const embedding=find("token_embd.weight"),norm=find("output_norm.weight"),output=find("output.weight");
    if(!embedding||!norm)throw new Error("GGUF is missing token_embd.weight or output_norm.weight");
    const vocab=cfg.vocabSize,hidden=cfg.hiddenSize;
    if(embedding.shape[0]!==hidden||embedding.shape[1]!==vocab)throw new Error("token embedding shape does not match model dimensions");
    const head=output||embedding;
    if(head.shape[0]!==hidden||head.shape[1]!==vocab)throw new Error("output head shape does not match model dimensions");
    for(const t of [embedding,norm,head])if(!ALLOWED.has(t.typeName))throw new Error("unsupported global tensor type "+t.typeName+" for "+t.name);
    if(!["F32","F16","BF16"].includes(norm.typeName))throw new Error("output_norm.weight must use F32, F16 or BF16");
    const metadata=parsed.metadata;
    const tokenizer={tokens:metadata["tokenizer.ggml.tokens"],merges:metadata["tokenizer.ggml.merges"]||[],tokenTypes:metadata["tokenizer.ggml.token_type"]||[],model:metadata["tokenizer.ggml.model"],pre:metadata["tokenizer.ggml.pre"],bosTokenId:metadata["tokenizer.ggml.bos_token_id"],eosTokenId:metadata["tokenizer.ggml.eos_token_id"],unknownTokenId:metadata["tokenizer.ggml.unknown_token_id"]};
    if(!Array.isArray(tokenizer.tokens)||!Array.isArray(tokenizer.merges))throw new Error("GGUF tokenizer metadata is incomplete");
    const tokenizerKey=PREFIX+"/tokenizer.json";
    await this.env.WEIGHTS.put(tokenizerKey,JSON.stringify(tokenizer),{httpMetadata:{contentType:"application/json"}});
    const normKey=PREFIX+"/globals/output_norm.bin";
    await this.putRange(norm,0,norm.byteLength,normKey);
    const tasks=[],makeChunks=(tensor,label,rowsPerChunk)=>{
      const rowBytes=tensorRowBytes(tensor),rows=tensor.shape[1],chunks=[];
      rowsPerChunk=Math.min(rowsPerChunk,Math.max(1,Math.floor((48*1024*1024)/rowBytes)));
      for(let first=0;first<rows;first+=rowsPerChunk){
        const rowCount=Math.min(rowsPerChunk,rows-first),offset=first*rowBytes,byteLength=rowCount*rowBytes;
        const objectKey=PREFIX+"/globals/"+label+"/"+String(first).padStart(7,"0")+".bin";
        chunks.push({firstToken:first,rowCount,offset:0,byteLength,objectKey,dtype:tensor.typeName});
        tasks.push({tensorName:tensor.name,sourceOffset:offset,byteLength,objectKey});
      }
      return {dtype:tensor.typeName,shape:tensor.shape,rowBytes,chunks};
    };
    const embeddingDescriptor=makeChunks(embedding,"embedding",32768);
    let outputDescriptor;
    if(output)outputDescriptor=makeChunks(output,"output",8192);
    else{
      const projectionRows=Math.max(1,Math.min(8192,Math.floor((32*1024*1024)/embeddingDescriptor.rowBytes)));
      const chunks=[];
      for(const source of embeddingDescriptor.chunks)for(let row=0;row<source.rowCount;row+=projectionRows){
        const rowCount=Math.min(projectionRows,source.rowCount-row);
        chunks.push({firstToken:source.firstToken+row,rowCount,offset:row*embeddingDescriptor.rowBytes,byteLength:rowCount*embeddingDescriptor.rowBytes,objectKey:source.objectKey,dtype:embeddingDescriptor.dtype});
      }
      outputDescriptor={dtype:embeddingDescriptor.dtype,shape:embeddingDescriptor.shape,rowBytes:embeddingDescriptor.rowBytes,tied:true,chunks};
    }
    const plan={tokenizerKey,embedding:embeddingDescriptor,outputNorm:{dtype:norm.typeName,shape:norm.shape,objectKey:normKey,byteLength:norm.byteLength},outputHead:outputDescriptor,tasks};
    await this.env.WEIGHTS.put(GLOBAL_TASKS_KEY,JSON.stringify(plan),{httpMetadata:{contentType:"application/json"}});
    await this.env.WEIGHTS.put(GLOBAL_PROGRESS_KEY,JSON.stringify({next:0,done:tasks.length===0}),{httpMetadata:{contentType:"application/json"}});
    return plan;
  }
  async importGlobalsNext(){
    const parsed=await this.indexGGUF(),cfg=modelConfig(parsed.metadata),plan=await this.prepareGlobals(parsed,cfg);
    const progressObj=await this.env.WEIGHTS.get(GLOBAL_PROGRESS_KEY),progress=progressObj?await progressObj.json():{next:0,done:false};
    if(progress.next>=plan.tasks.length)return Response.json({ok:true,done:true,imported:progress.next,total:plan.tasks.length});
    const task=plan.tasks[progress.next],tensor=parsed.tensors.find(t=>t.name===task.tensorName);
    if(!tensor)throw new Error("GGUF global tensor disappeared: "+task.tensorName);
    await this.putRange(tensor,task.sourceOffset,task.byteLength,task.objectKey);
    const next=progress.next+1,done=next>=plan.tasks.length;
    await this.env.WEIGHTS.put(GLOBAL_PROGRESS_KEY,JSON.stringify({next,done,lastObject:task.objectKey,updatedAt:new Date().toISOString()}),{httpMetadata:{contentType:"application/json"}});
    return Response.json({ok:true,done,imported:next,total:plan.tasks.length,lastObject:task.objectKey,byteLength:task.byteLength});
  }
  async finalize(){
    const parsed=await this.indexGGUF(),cfg=modelConfig(parsed.metadata),layerRecords=[];
    const globalsObj=await this.env.WEIGHTS.get(GLOBAL_TASKS_KEY),progressObj=await this.env.WEIGHTS.get(GLOBAL_PROGRESS_KEY);
    if(!globalsObj||!progressObj)return Response.json({error:"global tokenizer/embedding/output import has not been prepared"},{status:409});
    const globals=await globalsObj.json(),globalProgress=await progressObj.json();
    if(!globalProgress.done)return Response.json({error:"global tensor import is incomplete",imported:globalProgress.next,total:globals.tasks.length},{status:409});
    for(let layer=0;layer<cfg.layers;layer++){
      const obj=await this.env.WEIGHTS.get(PREFIX+"/import/layers/"+layer+".json");
      if(!obj)return Response.json({error:"layer "+layer+" has not been imported"},{status:409});
      layerRecords.push(await obj.json());
    }
    const plan=planQwen3LayerShards({layerTensorBytes:layerRecords.map(x=>x.weightBytes),maxWeightBytes:80*1024*1024,runtimeReserveBytes:48*1024*1024,memoryLimitBytes:128*1024*1024});
    const shards=plan.shards.map(s=>({id:s.id,firstLayer:s.firstLayer,lastLayerExclusive:s.lastLayerExclusive,weightBytes:s.weightBytes,tensors:layerRecords.slice(s.firstLayer,s.lastLayerExclusive).flatMap(x=>x.tensors)}));
    const manifest={schemaVersion:1,modelId:"Qwen/Qwen3-4B-GGUF:Q4_K_M",architecture:"qwen3",format:"gguf",quantization:"Q4_K_M",layerCount:cfg.layers,hiddenSize:cfg.hiddenSize,dimensions:cfg,contextLength:cfg.contextLength,runtimeContextLength:1024,ropeTheta:cfg.ropeTheta,rmsNormEpsilon:cfg.rmsNormEpsilon,bucketPrefix:PREFIX,tokenizer:globals.tokenizerKey,embedding:globals.embedding,outputNorm:globals.outputNorm,outputHead:globals.outputHead,source:{url:MODEL_URL,bytes:2497280256,formatVersion:parsed.version},shards};
    await this.env.WEIGHTS.put(PREFIX+"/manifest.json",JSON.stringify(manifest),{httpMetadata:{contentType:"application/json"}});
    return Response.json({ok:true,modelId:manifest.modelId,shardCount:shards.length,totalWeightBytes:shards.reduce((n,s)=>n+s.weightBytes,0),globalTasks:globals.tasks.length,shards:shards.map(s=>({id:s.id,firstLayer:s.firstLayer,lastLayerExclusive:s.lastLayerExclusive,weightBytes:s.weightBytes}))});
  }
}
