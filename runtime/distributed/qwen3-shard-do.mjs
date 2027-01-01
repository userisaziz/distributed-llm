import { assertShardManifest } from "./shard-manifest.mjs";
import { loadAssignedShard, readJsonObject } from "./r2-shard-loader.mjs";
import { Qwen3ShardExecutor } from "./qwen3-executor.mjs";

export class Qwen3LayerShardDO {
  constructor(ctx,env){this.ctx=ctx;this.env=env;this.loaded=null;this.manifest=null;this.sessions=new Map();this.executor=null;}
  pruneSessions(now=Date.now()){
    const configured=Number(this.env.SESSION_TTL_MS||120000);
    const ttl=Number.isFinite(configured)&&configured>=1000?configured:120000;
    let removed=0;
    for(const [id,state] of this.sessions){
      const lastActivity=Number(state.lastActivity||state.createdAt||0);
      if(!lastActivity||now-lastActivity>ttl){this.sessions.delete(id);removed++;}
    }
    return removed;
  }
  async load(shardId){
    if(this.loaded){if(this.loaded.shardId!==shardId)throw new Error("Durable Object is pinned to a different shard id");return this.loaded;}
    const key=this.env.MODEL_MANIFEST_KEY||"qwen3-4b-q4km/v1/manifest.json";
    this.manifest=assertShardManifest(await readJsonObject(this.env.WEIGHTS,key));
    if(!Number.isSafeInteger(shardId)||shardId<0)throw new Error("request must identify a valid shard id");
    this.loaded=await loadAssignedShard({bucket:this.env.WEIGHTS,manifest:this.manifest,shardId});
    this.executor=new Qwen3ShardExecutor(this.manifest);
    return this.loaded;
  }
  async fetch(request){
    const url=new URL(request.url);
    if(request.method==="GET"&&url.pathname==="/health"){this.pruneSessions();const shardId=Number(url.searchParams.get("shardId")||0);const s=await this.load(shardId);return Response.json({ok:true,modelId:s.modelId,shardId:s.shardId,firstLayer:s.firstLayer,lastLayerExclusive:s.lastLayerExclusive,loadedTensorCount:Object.keys(s.tensors).length,loadedWeightBytes:s.weightBytes,activeSessions:this.sessions.size});}
    if(request.method==="POST"&&url.pathname==="/v1/session/close"){
      this.pruneSessions();
      const body=await request.json();
      if(typeof body.sessionId!=="string")return Response.json({error:"invalid sessionId"},{status:400});
      this.sessions.delete(body.sessionId);
      if(this.loaded&&this.loaded.shardId+1<this.manifest.shards.length&&this.env.SHARDS){
        const next=this.env.SHARDS.get(this.env.SHARDS.idFromName(this.manifest.modelId+":shard:"+String(this.loaded.shardId+1)));
        await next.fetch("https://qwen3-shard/v1/session/close",{method:"POST",headers:{"content-type":"application/json"},body:JSON.stringify({sessionId:body.sessionId})});
      }
      return Response.json({ok:true});
    }
    if(request.method!=="POST"||url.pathname!=="/v1/layers/forward")return new Response("Not found",{status:404});
    this.pruneSessions();
    const body=await request.json();
    if(typeof body.sessionId!=="string"||!/^[a-zA-Z0-9_-]{16,128}$/.test(body.sessionId))return Response.json({error:"invalid sessionId"},{status:400});
    if(!Number.isSafeInteger(body.position)||body.position<0)return Response.json({error:"invalid position"},{status:400});
    if(!Array.isArray(body.hidden)||body.hidden.length>8192||!body.hidden.length||!body.hidden.every(Number.isFinite))return Response.json({error:"invalid hidden state"},{status:400});
    if(!Number.isSafeInteger(body.shardId)||body.shardId<0)return Response.json({error:"invalid shardId"},{status:400});
    const shard=await this.load(body.shardId);
    if(body.hidden.length!==this.manifest.hiddenSize)return Response.json({error:"hidden state width mismatch"},{status:400});
    const maxContext=Math.min(this.manifest.runtimeContextLength||1024,this.manifest.contextLength);
    if(body.position>=maxContext)return Response.json({error:"runtime context limit reached; configured limit is "+maxContext},{status:413});
    let state=this.sessions.get(body.sessionId);
    if(!state){
      if(body.position!==0)return Response.json({error:"session state expired; restart generation"},{status:410});
      const maxSessions=Number(this.env.MAX_SESSIONS||1);
      if(this.sessions.size>=maxSessions)return Response.json({error:"shard session memory is full"},{status:429});
      state={lastPosition:-1,createdAt:Date.now(),lastActivity:Date.now(),kv:Object.create(null)};
    }
    if(body.position!==state.lastPosition+1)return Response.json({error:"non-sequential position for session"},{status:409});
    const hidden=this.executor.forward({shard,hidden:Float32Array.from(body.hidden),position:body.position,kv:state.kv});
    state.lastPosition=body.position;state.lastActivity=Date.now();this.sessions.set(body.sessionId,state);
    if(shard.shardId+1<this.manifest.shards.length){
      if(!this.env.SHARDS)return Response.json({error:"SHARDS Durable Object namespace binding is required for distributed execution"},{status:503});
      const next=this.env.SHARDS.get(this.env.SHARDS.idFromName(this.manifest.modelId+":shard:"+String(shard.shardId+1)));
      const response=await next.fetch("https://qwen3-shard/v1/layers/forward",{method:"POST",headers:{"content-type":"application/json"},body:JSON.stringify({shardId:shard.shardId+1,sessionId:body.sessionId,position:body.position,hidden:Array.from(hidden)})});
      return new Response(response.body,{status:response.status,headers:response.headers});
    }
    return Response.json({shardId:shard.shardId,position:body.position,hidden:Array.from(hidden)});
  }
}
