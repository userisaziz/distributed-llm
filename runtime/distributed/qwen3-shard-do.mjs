import { assertShardManifest } from "./shard-manifest.mjs";
import { loadAssignedShard, readJsonObject } from "./r2-shard-loader.mjs";

/**
 * Durable Object host for a single immutable contiguous layer range.
 * The executor is supplied by the architecture kernel module; the object never
 * reads another shard's R2 object. Session KV is keyed by session id in this DO.
 */
export class Qwen3LayerShardDO {
  constructor(ctx,env){this.ctx=ctx;this.env=env;this.loaded=null;this.manifest=null;this.sessions=new Map();}
  async load(){
    if(this.loaded)return this.loaded;
    const key=this.env.MODEL_MANIFEST_KEY||"qwen3-4b/manifest.json";
    this.manifest ||= await readJsonObject(this.env.WEIGHTS,key);
    const manifest=assertShardManifest(this.manifest);
    const shardId=Number(this.env.SHARD_ID);
    if(!Number.isSafeInteger(shardId)||shardId<0)throw new Error("SHARD_ID binding must identify this DO's immutable shard");
    this.loaded=await loadAssignedShard({bucket:this.env.WEIGHTS,manifest,shardId});
    return this.loaded;
  }
  async fetch(request){
    const url=new URL(request.url);
    if(request.method==="GET"&&url.pathname==="/health"){
      const s=await this.load();return Response.json({ok:true,modelId:s.modelId,shardId:s.shardId,firstLayer:s.firstLayer,lastLayerExclusive:s.lastLayerExclusive,loadedTensorCount:Object.keys(s.tensors).length,loadedWeightBytes:s.weightBytes});
    }
    if(request.method!=="POST"||url.pathname!=="/v1/layers/forward")return new Response("Not found",{status:404});
    const body=await request.json();
    if(typeof body.sessionId!=="string"||!/^[a-zA-Z0-9_-]{16,128}$/.test(body.sessionId))return Response.json({error:"invalid sessionId"},{status:400});
    if(!Number.isSafeInteger(body.position)||body.position<0)return Response.json({error:"invalid position"},{status:400});
    if(!Array.isArray(body.hidden)||body.hidden.length===0||body.hidden.length>8192||!body.hidden.every(Number.isFinite))return Response.json({error:"invalid hidden state"},{status:400});
    const shard=await this.load();
    if(body.hidden.length!==this.manifest.hiddenSize)return Response.json({error:"hidden state width mismatch"},{status:400});
    const executor=this.env.QWEN3_EXECUTOR;
    if(!executor||typeof executor.forward!=="function")return Response.json({error:"QWEN3_EXECUTOR service binding is required; weights loaded but no kernel executor is configured"},{status:503});
    const state=this.sessions.get(body.sessionId)||{lastPosition:-1,kv:Object.create(null)};
    if(body.position!==state.lastPosition+1)return Response.json({error:"non-sequential position for session"},{status:409});
    const result=await executor.forward({shard,hidden:Float32Array.from(body.hidden),position:body.position,kv:state.kv});
    if(!(result?.hidden instanceof Float32Array)||result.hidden.length!==this.manifest.hiddenSize)throw new Error("Qwen3 executor returned invalid hidden state");
    state.lastPosition=body.position;this.sessions.set(body.sessionId,state);
    return Response.json({shardId:shard.shardId,position:body.position,hidden:Array.from(result.hidden)});
  }
}
