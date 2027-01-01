import { Qwen3LayerShardDO } from "../../runtime/distributed/qwen3-shard-do.mjs";
import { Qwen3CheckpointImporterDO } from "./index.mjs";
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
