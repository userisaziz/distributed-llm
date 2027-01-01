import { Qwen3LayerShardDO } from "../../runtime/distributed/qwen3-shard-do.mjs";
import { Qwen3CheckpointImporterDO } from "./index.mjs";
import {Qwen3Tokenizer} from "../../runtime/tokenization/qwen3-tokenizer.mjs";
import {Qwen3TextRuntime} from "../../runtime/distributed/qwen3-text-runtime.mjs";
import {Qwen3EmbeddingStore,decodeVectorTensor,rmsNorm,projectVocabulary} from "../../runtime/distributed/qwen3-output.mjs";
export { Qwen3LayerShardDO, Qwen3CheckpointImporterDO };

const json=(data,status=200)=>Response.json(data,{status});
function importer(env){return env.IMPORTERS.get(env.IMPORTERS.idFromName("qwen3-4b-q4km-importer"));}
function shard(env,id){return env.SHARDS.get(env.SHARDS.idFromName("Qwen/Qwen3-4B-GGUF:Q4_K_M:shard:"+id));}
export default {
  async scheduled(controller,env){
    const key="qwen3-4b-q4km/v1/import/scheduled-progress.json";
    let state={nextLayer:0,done:false};
    const saved=await env.WEIGHTS.get(key);if(saved)state=await saved.json();
    if(state.done)return;
    const stub=importer(env),total=Number(env.QWEN3_LAYER_COUNT||36);
    if(state.nextLayer<total){
      const layer=state.nextLayer;
      const response=await stub.fetch("https://qwen3-importer/import/layer/"+layer,{method:"POST",headers:{authorization:"Bearer "+env.IMPORT_TOKEN}});
      const data=await response.json();
      if(!response.ok)throw new Error("Qwen3 layer "+layer+" import failed: "+JSON.stringify(data));
      state={nextLayer:layer+1,done:false,lastLayer:layer,lastWeightBytes:data.weightBytes,updatedAt:new Date().toISOString()};
      await env.WEIGHTS.put(key,JSON.stringify(state),{httpMetadata:{contentType:"application/json"}});
      return;
    }
    const globalResponse=await stub.fetch("https://qwen3-importer/import/globals/next",{method:"POST",headers:{authorization:"Bearer "+env.IMPORT_TOKEN}});
    const globalData=await globalResponse.json();
    if(!globalResponse.ok)throw new Error("Qwen3 global import failed: "+JSON.stringify(globalData));
    if(!globalData.done){
      state={...state,phase:"globals",globalImported:globalData.imported,globalTotal:globalData.total,updatedAt:new Date().toISOString()};
      await env.WEIGHTS.put(key,JSON.stringify(state),{httpMetadata:{contentType:"application/json"}});
      return;
    }
    const response=await stub.fetch("https://qwen3-importer/import/finalize",{method:"POST",headers:{authorization:"Bearer "+env.IMPORT_TOKEN}});
    const data=await response.json();
    if(!response.ok)throw new Error("Qwen3 manifest finalization failed: "+JSON.stringify(data));
    state={...state,done:true,phase:"complete",finalizedAt:new Date().toISOString(),manifest:data};
    await env.WEIGHTS.put(key,JSON.stringify(state),{httpMetadata:{contentType:"application/json"}});
  },
  async fetch(request,env){
    const url=new URL(request.url);
    if(request.method==="GET"&&url.pathname==="/health")return json({ok:true,service:"qwen3-4b-layer-shards",model:"Qwen/Qwen3-4B-GGUF",quantization:"Q4_K_M",manifestKey:env.MODEL_MANIFEST_KEY||"qwen3-4b-q4km/v1/manifest.json"});
    if(url.pathname.startsWith("/admin/")){
      if(!env.IMPORT_TOKEN||request.headers.get("authorization")!=="Bearer "+env.IMPORT_TOKEN)return new Response("Unauthorized",{status:401});
      const stub=importer(env);
      if(request.method==="POST"&&url.pathname==="/admin/import/all"){
        const total=Number(env.QWEN3_LAYER_COUNT||36),results=[];
        for(let layer=0;layer<total;layer++){
          const r=await stub.fetch("https://qwen3-importer/import/layer/"+layer,{method:"POST",headers:{authorization:"Bearer "+env.IMPORT_TOKEN}});
          const data=await r.json();if(!r.ok)return json({ok:false,failedLayer:layer,error:data},r.status);results.push(data);
        }
        return json({ok:true,importedLayers:results.length,totalTensorBytes:results.reduce((n,x)=>n+x.weightBytes,0),results});
      }
      if(request.method==="POST"&&url.pathname==="/admin/import/globals/next")return stub.fetch("https://qwen3-importer/import/globals/next",{method:"POST",headers:{authorization:"Bearer "+env.IMPORT_TOKEN}});
      if(request.method==="POST"&&url.pathname==="/admin/finalize")return stub.fetch("https://qwen3-importer/import/finalize",{method:"POST",headers:{authorization:"Bearer "+env.IMPORT_TOKEN}});
      const match=url.pathname.match(/^\/admin\/import\/layer\/(\d+)$/);
      if(request.method==="POST"&&match)return stub.fetch("https://qwen3-importer/import/layer/"+match[1],{method:"POST",headers:{authorization:"Bearer "+env.IMPORT_TOKEN}});
      return new Response("Not found",{status:404});
    }
    if(request.method==="GET"&&url.pathname==="/v1/text/health"){
      const key=env.MODEL_MANIFEST_KEY||"qwen3-4b-q4km/v1/manifest.json",obj=await env.WEIGHTS.get(key);
      if(!obj)return json({ok:false,ready:false,reason:"manifest_missing"},503);
      const manifest=await obj.json();
      const ready=!!(manifest.tokenizer&&manifest.embedding&&manifest.outputNorm&&manifest.outputHead);
      return json({ok:ready,ready,modelId:manifest.modelId,tokenizer:!!manifest.tokenizer,embedding:!!manifest.embedding,outputNorm:!!manifest.outputNorm,outputHead:!!manifest.outputHead},ready?200:503);
    }
    if(request.method==="POST"&&url.pathname==="/v1/chat"){
      if(env.REQUIRE_CHAT_AUTH==="true"||env.CHAT_TOKEN){
        if(!env.CHAT_TOKEN||request.headers.get("authorization")!=="Bearer "+env.CHAT_TOKEN)return new Response("Unauthorized",{status:401});
      }
      const contentLength=Number(request.headers.get("content-length")||0);
      if(contentLength>16384)return json({error:"request body exceeds 16 KiB"},413);
      const rawBody=await request.text();
      if(new TextEncoder().encode(rawBody).byteLength>16384)return json({error:"request body exceeds 16 KiB"},413);
      let body;
      try{body=JSON.parse(rawBody);}catch{return json({error:"request body must be valid JSON"},400);}
      if(!body||typeof body!=="object"||Array.isArray(body))return json({error:"request body must be a JSON object"},400);
      if(body.prompt!==undefined&&(typeof body.prompt!=="string"||body.prompt.length>8192))return json({error:"prompt must be a string of at most 8192 characters"},400);
      if(body.messages!==undefined){
        if(!Array.isArray(body.messages)||body.messages.length<1||body.messages.length>32)return json({error:"messages must contain between 1 and 32 entries"},400);
        let total=0;
        for(const message of body.messages){
          if(!message||typeof message!=="object"||!["system","developer","user","assistant"].includes(message.role)||typeof message.content!=="string"||message.content.length>4096)return json({error:"each message must have a supported role and content of at most 4096 characters"},400);
          total+=message.content.length;
        }
        if(total>8192)return json({error:"combined message content exceeds 8192 characters"},400);
      }
      const maxTokens=Number(body.max_new_tokens??body.maxNewTokens??64);
      if(!Number.isSafeInteger(maxTokens)||maxTokens<1||maxTokens>128)return json({error:"max_new_tokens must be between 1 and 128"},400);
      const temperature=Number(body.temperature??0);
      if(!Number.isFinite(temperature)||temperature<0||temperature>2)return json({error:"temperature must be between 0 and 2"},400);
      const topK=Number(body.top_k??0);
      if(!Number.isSafeInteger(topK)||topK<0||topK>512)return json({error:"top_k must be between 0 and 512"},400);
      const topP=Number(body.top_p??1);
      if(!Number.isFinite(topP)||topP<=0||topP>1)return json({error:"top_p must be greater than 0 and at most 1"},400);
      const manifestKey=env.MODEL_MANIFEST_KEY||"qwen3-4b-q4km/v1/manifest.json",manifestObj=await env.WEIGHTS.get(manifestKey);
      if(!manifestObj)return json({error:"Qwen3 manifest is not finalized"},503);
      const manifest=await manifestObj.json();
      if(!manifest.tokenizer||!manifest.embedding||!manifest.outputNorm||!manifest.outputHead)return json({error:"Qwen3 text-generation tensors are not imported"},503);
      if((body.messages===undefined)===(body.prompt===undefined))return json({error:"provide exactly one of messages or prompt"},400);
      const tokenizerObj=await env.WEIGHTS.get(manifest.tokenizer);
      const normObj=await env.WEIGHTS.get(manifest.outputNorm.objectKey);
      if(!tokenizerObj||!normObj)return json({error:"tokenizer or output norm artifact is missing"},503);
      const tokData=await tokenizerObj.json(),specialTokens={},addedTokens={};
      const knownSpecial=new Set(["<|endoftext|>","<|im_start|>","<|im_end|>","<|object_ref_start|>","<|object_ref_end|>","<|box_start|>","<|box_end|>","<|quad_start|>","<|quad_end|>","<|vision_start|>","<|vision_end|>","<|vision_pad|>","<|image_pad|>","<|video_pad|>"]);
      for(let i=0;i<tokData.tokens.length;i++){
        if(tokData.tokenTypes?.length){if(tokData.tokenTypes[i]===3)specialTokens[tokData.tokens[i]]=i;else if(tokData.tokenTypes[i]===4)addedTokens[tokData.tokens[i]]=i;}
        else if(knownSpecial.has(tokData.tokens[i]))specialTokens[tokData.tokens[i]]=i;
      }
      const tokenizer=new Qwen3Tokenizer({tokens:tokData.tokens,merges:tokData.merges,specialTokens,addedTokens,unknownTokenId:tokData.unknownTokenId??null});
      const outputNorm=decodeVectorTensor({bytes:new Uint8Array(await normObj.arrayBuffer()),dtype:manifest.outputNorm.dtype,shape:manifest.outputNorm.shape});
      const embeddingStore=new Qwen3EmbeddingStore({bucket:env.WEIGHTS,descriptor:manifest.embedding,hiddenSize:manifest.hiddenSize,vocabSize:manifest.dimensions.vocabSize});
      const sessionId=crypto.randomUUID().replaceAll("-","");let sessionStarted=false;
      try{
        const runtime=new Qwen3TextRuntime({
          tokenizer,
          embedToken:id=>embeddingStore.get(id),
          forwardLayers:async(hidden,{position})=>{
            sessionStarted=true;
            const response=await shard(env,0).fetch("https://qwen3-shard/v1/layers/forward",{method:"POST",headers:{"content-type":"application/json"},body:JSON.stringify({shardId:0,sessionId,position,hidden:Array.from(hidden)})});
            const result=await response.json();if(!response.ok)throw new Error(result.error||"distributed layer execution failed");
            return Float32Array.from(result.hidden);
          },
          finalNorm:hidden=>rmsNorm(hidden,outputNorm,manifest.rmsNormEpsilon),
          projectLogits:hidden=>projectVocabulary({bucket:env.WEIGHTS,chunks:manifest.outputHead.chunks,hidden,hiddenSize:manifest.hiddenSize,vocabSize:manifest.dimensions.vocabSize})
        });
        const maxNewTokens=Number(body.max_new_tokens??body.maxNewTokens??64);
        let text="",tokens=0;
        for await(const part of runtime.generate({messages:body.messages,prompt:body.prompt,maxNewTokens,maxContextLength:manifest.runtimeContextLength,temperature:body.temperature??0,topK:body.top_k??0,topP:body.top_p??1,sessionId})){text+=part.text;tokens++;}
        return json({ok:true,model:manifest.modelId,text,generatedTokens:tokens});
      }catch(error){return json({ok:false,error:error?.message||String(error)},500);}
      finally{if(sessionStarted){try{await shard(env,0).fetch("https://qwen3-shard/v1/session/close",{method:"POST",headers:{"content-type":"application/json"},body:JSON.stringify({sessionId})});}catch{}}}
    }
    if(request.method==="POST"&&url.pathname==="/v1/layers/forward"){
      const body=await request.json();body.shardId=0;
      return shard(env,0).fetch("https://qwen3-shard/v1/layers/forward",{method:"POST",headers:{"content-type":"application/json"},body:JSON.stringify(body)});
    }
    if(request.method==="GET"&&url.pathname==="/v1/shards/health"){
      const manifestKey=env.MODEL_MANIFEST_KEY||"qwen3-4b-q4km/v1/manifest.json",obj=await env.WEIGHTS.get(manifestKey);
      if(!obj)return json({ok:false,manifestLoaded:false},503);
      const manifest=await obj.json();
      return json({ok:true,manifestLoaded:true,modelId:manifest.modelId,shardCount:manifest.shards.length,layers:manifest.layerCount,contextLimit:manifest.runtimeContextLength});
    }
    return new Response("Not found",{status:404});
  }
};
