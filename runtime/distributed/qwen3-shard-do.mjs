import { assertShardManifest } from "./shard-manifest.mjs";
import { loadAssignedLayer, readJsonObject } from "./r2-shard-loader.mjs";
import { Qwen3ShardExecutor } from "./qwen3-executor.mjs";
import { projectVocabularyChunk } from "./qwen3-output.mjs";

export class Qwen3LayerShardDO {
  constructor(ctx,env){this.ctx=ctx;this.env=env;this.loaded=null;this.manifest=null;this.sessions=new Map();this.executor=null;this.outputChunkCache=new Map();this.layerCache=new Map();this.layerLoadPromises=new Map();this.layerCacheBytes=0;}
  sessionKey(id){return "qwen3-session:"+id;}
  sessionTtl(){
    const configured=Number(this.env.SESSION_TTL_MS||900000);
    return Number.isFinite(configured)&&configured>=1000?configured:900000;
  }
  pruneSessions(now=Date.now()){
    const ttl=this.sessionTtl();
    let removed=0;
    for(const [id,state] of this.sessions){
      const lastActivity=Number(state.lastActivity||state.createdAt||0);
      if(!lastActivity||now-lastActivity>ttl){
        this.sessions.delete(id);
        if(this.ctx?.storage?.delete)this.ctx.storage.delete(this.sessionKey(id)).catch(()=>{});
        removed++;
      }
    }
    return removed;
  }
  async getSession(id){
    let state=this.sessions.get(id);
    if(!state&&this.ctx?.storage?.get)state=await this.ctx.storage.get(this.sessionKey(id));
    if(!state)return null;
    const lastActivity=Number(state.lastActivity||state.createdAt||0);
    if(!lastActivity||Date.now()-lastActivity>this.sessionTtl()){
      this.sessions.delete(id);
      if(this.ctx?.storage?.delete)await this.ctx.storage.delete(this.sessionKey(id));
      return null;
    }
    this.sessions.set(id,state);
    return state;
  }
  async saveSession(id,state){
    this.sessions.set(id,state);
    if(this.ctx?.storage?.put)await this.ctx.storage.put(this.sessionKey(id),state);
  }
  async deleteSession(id){
    this.sessions.delete(id);
    if(this.ctx?.storage?.delete)await this.ctx.storage.delete(this.sessionKey(id));
  }
  async load(shardId){
    if(this.loaded){if(this.loaded.shardId!==shardId)throw new Error("Durable Object is pinned to a different shard id");return this.loaded;}
    const key=this.env.MODEL_MANIFEST_KEY||"qwen3-4b-q4km/v1/manifest.json";
    this.manifest=assertShardManifest(await readJsonObject(this.env.WEIGHTS,key));
    if(!Number.isSafeInteger(shardId)||shardId<0)throw new Error("request must identify a valid shard id");
    const descriptor=this.manifest.shards.find(x=>x.id===shardId);
    if(!descriptor)throw new RangeError("unknown shard id: "+shardId);
    // Keep only the descriptor resident; weights are fetched one layer at a time.
    this.loaded={modelId:this.manifest.modelId,shardId,firstLayer:descriptor.firstLayer,lastLayerExclusive:descriptor.lastLayerExclusive,tensors:Object.create(null),weightBytes:0};
    this.layerCache=new Map();this.layerLoadPromises=new Map();this.layerCacheBytes=0;
    this.executor=new Qwen3ShardExecutor(this.manifest);
    return this.loaded;
  }
  async getLayerWeights(shardId,layer){
    const cached=this.layerCache.get(layer);
    if(cached)return cached;
    let pending=this.layerLoadPromises.get(layer);
    if(!pending){
      pending=loadAssignedLayer({bucket:this.env.WEIGHTS,manifest:this.manifest,shardId,layer});
      this.layerLoadPromises.set(layer,pending);
    }
    try{
      const loaded=await pending;
      const raced=this.layerCache.get(layer);
      if(raced)return raced;
      const budget=Number(this.env.QWEN3_LAYER_CACHE_BYTES||80*1024*1024);
      if(this.layerCacheBytes+loaded.weightBytes<=budget){
        this.layerCache.set(layer,loaded);
        this.layerCacheBytes+=loaded.weightBytes;
        if(this.loaded)this.loaded.weightBytes=this.layerCacheBytes;
      }
      return loaded;
    }finally{this.layerLoadPromises.delete(layer);}
  }
  async forwardBatchLayers(shardId,hiddenBatch,startPosition,kv){
    if(!Array.isArray(this.manifest?.shards)){
      return hiddenBatch.map((hidden,i)=>this.executor.forward({shard:this.loaded,hidden,position:startPosition+i,kv}));
    }
    const descriptor=this.manifest.shards.find(x=>x.id===shardId);
    if(!descriptor)throw new RangeError("unknown shard id: "+shardId);
    let current=hiddenBatch.map(x=>new Float32Array(x));
    for(let layer=descriptor.firstLayer;layer<descriptor.lastLayerExclusive;layer++){
      const loaded=await this.getLayerWeights(shardId,layer);
      for(let token=0;token<current.length;token++){
        current[token]=this.executor.forward({shard:loaded,hidden:current[token],position:startPosition+token,kv});
      }
    }
    return current;
  }
  async forwardLayers(shardId,hidden,position,kv){
    const result=await this.forwardBatchLayers(shardId,[hidden],position,kv);
    return result[0];
  }
  async fetch(request){
    const url=new URL(request.url);
    if(request.method==="GET"&&url.pathname==="/health"){this.pruneSessions();const shardId=Number(url.searchParams.get("shardId")||0);const s=await this.load(shardId);return Response.json({ok:true,modelId:s.modelId,shardId:s.shardId,firstLayer:s.firstLayer,lastLayerExclusive:s.lastLayerExclusive,loadedTensorCount:Object.keys(s.tensors).length,loadedWeightBytes:s.weightBytes,activeSessions:this.sessions.size});}
    if(request.method==="POST"&&url.pathname==="/v1/output/project"){
      const chunkIndex=Number(url.searchParams.get("chunkIndex"));
      if(!Number.isSafeInteger(chunkIndex)||chunkIndex<0)return Response.json({error:"invalid output chunk index"},{status:400});
      if(!this.manifest){
        const key=this.env.MODEL_MANIFEST_KEY||"qwen3-4b-q4km/v1/manifest.json";
        this.manifest=assertShardManifest(await readJsonObject(this.env.WEIGHTS,key));
      }
      const chunks=this.manifest.outputHead?.chunks;
      const chunk=Array.isArray(chunks)?chunks[chunkIndex]:null;
      if(!chunk)return Response.json({error:"unknown output-head chunk "+chunkIndex},{status:404});
      const inputBytes=new Uint8Array(await request.arrayBuffer());
      if(inputBytes.byteLength!==this.manifest.hiddenSize*4)return Response.json({error:"output projection hidden-state width mismatch"},{status:400});
      const inputView=new DataView(inputBytes.buffer,inputBytes.byteOffset,inputBytes.byteLength),hidden=new Float32Array(this.manifest.hiddenSize);
      for(let i=0;i<hidden.length;i++){hidden[i]=inputView.getFloat32(i*4,true);if(!Number.isFinite(hidden[i]))return Response.json({error:"output projection hidden state contains a non-finite value"},{status:400});}
      let weights=this.outputChunkCache.get(chunkIndex),cacheStatus=weights?"hit":"miss";
      if(!weights){
        const options=chunk.offset!==undefined?{range:{offset:chunk.offset,length:chunk.byteLength}}:undefined;
        const object=await this.env.WEIGHTS.get(chunk.objectKey,options);
        if(!object)return Response.json({error:"missing output-head chunk "+chunk.objectKey},{status:404});
        weights=new Uint8Array(await object.arrayBuffer());
        if(weights.byteLength!==chunk.byteLength)return Response.json({error:"output-head chunk byte length mismatch"},{status:500});
        // Keep at most one output chunk per shard DO and reserve 32 MiB for
        // transient inference buffers under the 128 MiB DO memory ceiling.
        const cacheBudget=Math.max(0,96*1024*1024-Number(this.loaded?.weightBytes||0));
        if(weights.byteLength<=cacheBudget&&weights.byteLength<=32*1024*1024){
          this.outputChunkCache.clear();
          this.outputChunkCache.set(chunkIndex,weights);
          cacheStatus="stored";
        }else cacheStatus="bypass-memory-budget";
      }
      const logits=projectVocabularyChunk({bytes:weights,dtype:chunk.dtype,hidden,hiddenSize:this.manifest.hiddenSize,rowCount:chunk.rowCount});
      const result=new Uint8Array(logits.length*4),resultView=new DataView(result.buffer);
      for(let i=0;i<logits.length;i++)resultView.setFloat32(i*4,logits[i],true);
      return new Response(result,{headers:{"content-type":"application/octet-stream","cache-control":"no-store","x-output-chunk":String(chunkIndex),"x-output-weight-cache":cacheStatus}});
    }
    if(request.method==="POST"&&url.pathname==="/v1/session/close"){
      this.pruneSessions();
      const body=await request.json();
      if(typeof body.sessionId!=="string")return Response.json({error:"invalid sessionId"},{status:400});
      await this.deleteSession(body.sessionId);
      return Response.json({ok:true});
    }
    if(request.method!=="POST"||url.pathname!=="/v1/layers/forward")return new Response("Not found",{status:404});
    this.pruneSessions();
    const binary=request.headers.get("content-type")?.includes("application/octet-stream")===true;
    if(binary&&url.searchParams.get("batch")==="1"){
      const shardId=Number(url.searchParams.get("shardId"));
      if(!Number.isSafeInteger(shardId)||shardId<0)return Response.json({error:"invalid shardId"},{status:400});
      const shard=await this.load(shardId);
      const bytes=new Uint8Array(await request.arrayBuffer());
      const width=this.manifest.hiddenSize,vectorBytes=width*4;
      if(!bytes.length||bytes.byteLength>vectorBytes*64||bytes.byteLength%vectorBytes!==0)return Response.json({error:"invalid prefill batch payload"},{status:400});
      const body={sessionId:url.searchParams.get("sessionId"),position:Number(url.searchParams.get("position")),shardId:Number(url.searchParams.get("shardId"))};
      if(typeof body.sessionId!=="string"||!/^[a-zA-Z0-9_-]{16,128}$/.test(body.sessionId))return Response.json({error:"invalid sessionId"},{status:400});
      if(!Number.isSafeInteger(body.position)||body.position<0||!Number.isSafeInteger(body.shardId)||body.shardId<0)return Response.json({error:"invalid batch position or shardId"},{status:400});
      if(body.shardId!==shard.shardId)return Response.json({error:"shardId mismatch"},{status:400});
      const maxContext=Math.min(this.manifest.runtimeContextLength||1024,this.manifest.contextLength),count=bytes.byteLength/vectorBytes;
      if(body.position+count>maxContext)return Response.json({error:"prefill batch exceeds runtime context limit"},{status:413});
      let state=await this.getSession(body.sessionId);
      if(state?.lastRequest?.kind==="batch"&&state.lastRequest.position===body.position&&state.lastRequest.count===count){
        return new Response(state.lastRequest.output.slice(),{headers:{"content-type":"application/octet-stream","cache-control":"no-store","x-prefill-batch-size":String(count),"x-idempotent-replay":"1"}});
      }
      if(!state){
        if(body.position!==0)return Response.json({error:"session state expired; restart generation"},{status:410});
        const maxSessions=Number(this.env.MAX_SESSIONS||1);
        if(this.sessions.size>=maxSessions)return Response.json({error:"shard session memory is full"},{status:429});
        state={lastPosition:-1,createdAt:Date.now(),lastActivity:Date.now(),kv:Object.create(null)};
      }
      if(body.position!==state.lastPosition+1)return Response.json({error:"non-sequential prefill batch position"},{status:409});
      const inputView=new DataView(bytes.buffer,bytes.byteOffset,bytes.byteLength),output=new Uint8Array(bytes.byteLength),outputView=new DataView(output.buffer);
      const hiddenBatch=[];
      for(let token=0;token<count;token++){
        const hidden=new Float32Array(width),base=token*vectorBytes;
        for(let i=0;i<width;i++){hidden[i]=inputView.getFloat32(base+i*4,true);if(!Number.isFinite(hidden[i]))return Response.json({error:"prefill batch contains a non-finite value"},{status:400});}
        hiddenBatch.push(hidden);
      }
      const nextKv=structuredClone(state.kv);
      const results=await this.forwardBatchLayers(shard.shardId,hiddenBatch,body.position,nextKv);
      for(let token=0;token<count;token++)for(let i=0;i<width;i++)outputView.setFloat32(token*vectorBytes+i*4,results[token][i],true);
      state.kv=nextKv;state.lastPosition=body.position+count-1;state.lastActivity=Date.now();
      state.lastRequest={kind:"batch",position:body.position,count,output:output.slice()};
      await this.saveSession(body.sessionId,state);
      return new Response(output,{headers:{"content-type":"application/octet-stream","cache-control":"no-store","x-prefill-batch-size":String(count),"x-layer-cache-bytes":String(this.layerCacheBytes)}});
    }
    let body,hiddenInput;
    if(binary){
      const bytes=new Uint8Array(await request.arrayBuffer());
      if(!bytes.length||bytes.byteLength>32768||bytes.byteLength%4!==0)return Response.json({error:"invalid binary hidden state length"},{status:400});
      body={sessionId:url.searchParams.get("sessionId"),position:Number(url.searchParams.get("position")),shardId:Number(url.searchParams.get("shardId"))};
      hiddenInput=bytes;
    }else{
      body=await request.json();
      if(!Array.isArray(body.hidden)||body.hidden.length>8192||!body.hidden.length||!body.hidden.every(Number.isFinite))return Response.json({error:"invalid hidden state"},{status:400});
      hiddenInput=Float32Array.from(body.hidden);
    }
    if(typeof body.sessionId!=="string"||!/^[a-zA-Z0-9_-]{16,128}$/.test(body.sessionId))return Response.json({error:"invalid sessionId"},{status:400});
    if(!Number.isSafeInteger(body.position)||body.position<0)return Response.json({error:"invalid position"},{status:400});
    if(!Number.isSafeInteger(body.shardId)||body.shardId<0)return Response.json({error:"invalid shardId"},{status:400});
    const shard=await this.load(body.shardId);
    if(binary){
      if(hiddenInput.byteLength!==this.manifest.hiddenSize*4)return Response.json({error:"hidden state width mismatch"},{status:400});
      const view=new DataView(hiddenInput.buffer,hiddenInput.byteOffset,hiddenInput.byteLength);
      const values=new Float32Array(this.manifest.hiddenSize);
      for(let i=0;i<values.length;i++){values[i]=view.getFloat32(i*4,true);if(!Number.isFinite(values[i]))return Response.json({error:"hidden state contains a non-finite value"},{status:400});}
      hiddenInput=values;
    }
    if(hiddenInput.length!==this.manifest.hiddenSize)return Response.json({error:"hidden state width mismatch"},{status:400});
    const maxContext=Math.min(this.manifest.runtimeContextLength||1024,this.manifest.contextLength);
    if(body.position>=maxContext)return Response.json({error:"runtime context limit reached; configured limit is "+maxContext},{status:413});
    let state=await this.getSession(body.sessionId);
    if(state?.lastRequest?.kind==="decode"&&state.lastRequest.position===body.position&&state.lastRequest.binary===binary){
      const replay=state.lastRequest.output;
      return binary
        ? new Response(replay.slice(),{headers:{"content-type":"application/octet-stream","cache-control":"no-store","x-idempotent-replay":"1"}})
        : Response.json(replay);
    }
    if(!state){
      if(body.position!==0)return Response.json({error:"session state expired; restart generation"},{status:410});
      const maxSessions=Number(this.env.MAX_SESSIONS||1);
      if(this.sessions.size>=maxSessions)return Response.json({error:"shard session memory is full"},{status:429});
      state={lastPosition:-1,createdAt:Date.now(),lastActivity:Date.now(),kv:Object.create(null)};
    }
    if(body.position!==state.lastPosition+1)return Response.json({error:"non-sequential position for session"},{status:409});
    const nextKv=structuredClone(state.kv);
    const hidden=await this.forwardLayers(shard.shardId,hiddenInput,body.position,nextKv);
    state.kv=nextKv;state.lastPosition=body.position;state.lastActivity=Date.now();
    let responseBody;
    if(binary){
      const bytes=new Uint8Array(hidden.length*4),view=new DataView(bytes.buffer);
      for(let i=0;i<hidden.length;i++)view.setFloat32(i*4,hidden[i],true);
      responseBody=bytes;
    }else responseBody={shardId:shard.shardId,position:body.position,hidden:Array.from(hidden)};
    state.lastRequest={kind:"decode",position:body.position,binary,output:binary?responseBody.slice():responseBody};
    await this.saveSession(body.sessionId,state);
    // Each shard returns to the coordinator. The coordinator calls the next shard
    // directly, keeping Durable Object fetch depth constant instead of nesting
    // one DO fetch inside another (Cloudflare caps subrequest depth).
    return binary
      ? new Response(responseBody,{headers:{"content-type":"application/octet-stream","cache-control":"no-store"}})
      : Response.json(responseBody);
  }
}
