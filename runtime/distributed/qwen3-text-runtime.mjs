import {sampleLogits} from "./qwen3-sampling.mjs";
import {formatQwen3Chat} from "./qwen3-chat-template.mjs";
export class Qwen3TextRuntime {
  constructor({tokenizer,embedToken,embedTokens=null,forwardLayers,prefillLayers=null,projectLogits,finalNorm,defaults={}}){
    for(const [name,fn] of Object.entries({embedToken,forwardLayers,projectLogits,finalNorm}))if(typeof fn!=="function")throw new TypeError(name+" callback is required");
    if(!tokenizer||typeof tokenizer.encode!=="function"||typeof tokenizer.decode!=="function")throw new TypeError("Qwen3 tokenizer is required");
    this.tokenizer=tokenizer;this.embedToken=embedToken;this.embedTokens=embedTokens;this.forwardLayers=forwardLayers;this.prefillLayers=prefillLayers||defaults.prefillLayers||null;this.projectLogits=projectLogits;this.finalNorm=finalNorm;this.defaults=defaults;
  }
  async *generate({messages,prompt,maxNewTokens=128,maxContextLength=4096,temperature=0,topK=0,topP=1,stopTokenIds=[],sessionId,signal}={}){
    if(!Number.isSafeInteger(maxNewTokens)||maxNewTokens<1||maxNewTokens>4096)throw new RangeError("maxNewTokens must be between 1 and 4096");
    if(!Number.isSafeInteger(maxContextLength)||maxContextLength<1)throw new RangeError("maxContextLength must be positive");
    if((messages===undefined)===(prompt===undefined))throw new TypeError("provide exactly one of messages or prompt");
    const text=messages!==undefined?formatQwen3Chat(messages):prompt;
    if(typeof text!=="string")throw new TypeError("prompt must be a string or messages must be an array");
    const promptIds=this.tokenizer.encode(text);
    if(!promptIds.length)throw new Error("prompt produced no tokens");
    if(promptIds.length+maxNewTokens>maxContextLength)throw new RangeError("prompt plus requested generation exceeds the model context limit");
    const kv=Object.create(null);let logits;
    if(this.prefillLayers){
      const batchSize=Math.max(1,Math.min(64,this.defaults.prefillBatchSize||64));
      for(let start=0;start<promptIds.length;start+=batchSize){
        if(signal?.aborted)throw new DOMException("Generation aborted","AbortError");
        const end=Math.min(promptIds.length,start+batchSize),ids=promptIds.slice(start,end);
        let embeddings;
        if(this.embedTokens){
          embeddings=await this.embedTokens(ids);
          if(!Array.isArray(embeddings)||embeddings.length!==ids.length)throw new Error("embedTokens returned an invalid embedding batch");
        }else{
          embeddings=[];
          for(const id of ids){
            if(signal?.aborted)throw new DOMException("Generation aborted","AbortError");
            embeddings.push(await this.embedToken(id));
          }
        }
        const hiddenBatch=await this.prefillLayers(embeddings,{startPosition:start,sessionId,kv});
        if(!Array.isArray(hiddenBatch)||hiddenBatch.length!==embeddings.length)throw new Error("prefillLayers returned an invalid hidden-state batch");
        if(end===promptIds.length)logits=await this.projectLogits(await this.finalNorm(hiddenBatch[hiddenBatch.length-1]));
      }
    }else{
      for(let position=0;position<promptIds.length;position++){
        if(signal?.aborted)throw new DOMException("Generation aborted","AbortError");
        const embedding=await this.embedToken(promptIds[position]);
        const hidden=await this.forwardLayers(embedding,{position,kv,sessionId});
        if(position===promptIds.length-1)logits=await this.projectLogits(await this.finalNorm(hidden));
      }
    }
    const stop=new Set(stopTokenIds);
    if(this.tokenizer.eosTokenId!==undefined)stop.add(this.tokenizer.eosTokenId);
    const options={...this.defaults,temperature,topK,topP};
    const generated=[];let decoded="";
    const incremental=this.tokenizer.createDecoder?.();
    for(let i=0;i<maxNewTokens;i++){
      if(signal?.aborted)throw new DOMException("Generation aborted","AbortError");
      const id=sampleLogits(logits,options);
      if(stop.has(id)){
        const tail=incremental?.finish();
        if(tail)yield {tokenId:id,text:tail,index:i};
        return;
      }
      generated.push(id);
      let delta;
      if(incremental)delta=incremental.push(id);
      else{const full=this.tokenizer.decode(generated);delta=full.slice(decoded.length);decoded=full;}
      yield {tokenId:id,text:delta,index:i};
      if(i===maxNewTokens-1)continue;
      const embedding=await this.embedToken(id);
      const hidden=await this.forwardLayers(embedding,{position:promptIds.length+i,kv,sessionId});
      logits=await this.projectLogits(await this.finalNorm(hidden));
    }
    const tail=incremental?.finish();
    if(tail)yield {tokenId:null,text:tail,index:generated.length};
  }
}
