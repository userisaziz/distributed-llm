import { Qwen3LayerShardDO } from "../../runtime/distributed/qwen3-shard-do.mjs";
import { Qwen3CheckpointImporterDO } from "./index.mjs";
import {Qwen3Tokenizer} from "../../runtime/tokenization/qwen3-tokenizer.mjs";
import {Qwen3TextRuntime} from "../../runtime/distributed/qwen3-text-runtime.mjs";
import {formatQwen3Chat} from "../../runtime/distributed/qwen3-chat-template.mjs";
import {Qwen3EmbeddingStore,decodeVectorTensor,rmsNorm} from "../../runtime/distributed/qwen3-output.mjs";
export { Qwen3LayerShardDO, Qwen3CheckpointImporterDO };

const json=(data,status=200)=>Response.json(data,{status});
const CHAT_HTML = "<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">\n<meta name=\"theme-color\" content=\"#101714\"><title>Qwen3-4B · Distributed Chat</title>\n<style>\n:root{color-scheme:dark;font-family:Inter,ui-sans-serif,system-ui,-apple-system,Segoe UI,sans-serif;background:#0b100e;color:#e8f0eb}\n*{box-sizing:border-box}body{margin:0;min-height:100vh;background:radial-gradient(ellipse at 50% -20%,#244b37 0,transparent 55%),#0b100e}\nmain{max-width:900px;margin:auto;padding:28px 18px 42px;display:flex;min-height:100vh;flex-direction:column}\nheader{display:flex;align-items:center;gap:12px;padding:8px 0 22px;border-bottom:1px solid #26352d}\n.mark{width:40px;height:40px;border-radius:13px;background:#b5f36b;color:#14200e;display:grid;place-items:center;font-weight:900;font-size:18px}\nh1{font-size:18px;margin:0;letter-spacing:-.4px} .sub{font-size:12px;color:#91a398;margin-top:4px}\n.pill{margin-left:auto;border:1px solid #755c31;color:#f1c879;border-radius:999px;padding:6px 10px;font-size:11px}\n.notice{margin:18px 0;padding:12px 14px;border:1px solid #39483e;background:#111a15;border-radius:12px;color:#b5c5ba;font-size:12px;line-height:1.5}\n#status{color:#a6b8ac}#status.ready{color:#b5f36b}#status.bad{color:#ff9b8d}\n.chat{flex:1;min-height:260px;padding:22px 0;display:flex;flex-direction:column;gap:16px}\n.empty{margin:auto;text-align:center;color:#829389;font-size:14px;line-height:1.7}.empty strong{display:block;color:#e4eee7;font-size:20px;margin-bottom:8px}\n.msg{max-width:85%;padding:13px 15px;border-radius:16px;white-space:pre-wrap;overflow-wrap:anywhere;line-height:1.55;font-size:14px}\n.user{align-self:flex-end;background:#243a2b;border:1px solid #38533e}.assistant{align-self:flex-start;background:#141d18;border:1px solid #29382f}\n.meta{font-size:10px;color:#8ea095;margin-bottom:6px}\nform{border:1px solid #34443a;background:#111914;border-radius:18px;padding:12px}\ntextarea{display:block;width:100%;resize:vertical;min-height:68px;max-height:180px;background:transparent;border:0;outline:0;color:#edf5ef;font:inherit;font-size:14px;padding:6px}\n.controls{display:flex;align-items:center;gap:10px;flex-wrap:wrap;padding:8px 4px 2px}\nbutton,select,input{font:inherit}button{border:0;border-radius:11px;background:#b5f36b;color:#14200e;font-weight:750;padding:10px 17px;cursor:pointer}\nbutton:disabled{opacity:.45;cursor:wait}select,input{background:#18231c;color:#dce9df;border:1px solid #34443a;border-radius:9px;padding:8px;font-size:12px}\nlabel{font-size:11px;color:#91a398;display:flex;align-items:center;gap:6px}\n.auth{width:145px}.hint{font-size:11px;color:#819087;margin-left:auto}\nfooter{padding-top:14px;color:#728177;font-size:11px;text-align:center}\n@media(max-width:560px){main{padding:16px 12px 24px}.msg{max-width:94%}.hint{width:100%;margin:0}.auth{width:120px}}\n</style></head>\n<body><main>\n<header><div class=\"mark\">Q</div><div><h1>Qwen3-4B</h1><div class=\"sub\">Distributed inference · Cloudflare Workers staging</div></div><div class=\"pill\">EXPERIMENTAL</div></header>\n<div class=\"notice\"><b>Staging test interface.</b> Real inference is not yet performance-validated. Requests run on the staging Worker and may hit platform CPU limits. Start with short replies. <span id=\"status\">Checking model readiness…</span></div>\n<section class=\"chat\" id=\"chat\" aria-live=\"polite\"><div class=\"empty\"><strong>Chat with Qwen3</strong>Send a short prompt to test the distributed model runtime.</div></section>\n<form id=\"form\"><textarea id=\"prompt\" maxlength=\"4096\" placeholder=\"Message Qwen3…\" required></textarea>\n<div class=\"controls\"><label>Max tokens <select id=\"tokens\"><option value=\"8\" selected>8 · safest</option><option value=\"16\">16</option><option value=\"32\">32</option><option value=\"64\">64</option></select></label>\n<label>Access token <input class=\"auth\" id=\"auth\" type=\"password\" autocomplete=\"off\" placeholder=\"If required\"></label>\n<button id=\"send\" type=\"submit\">Send message ↗</button><span class=\"hint\" id=\"hint\">No prompt is sent until you press Send.</span></div></form>\n<footer>Qwen3-4B Q4_K_M · Experimental staging · Do not enter private or sensitive information</footer>\n</main>\n<script>\n(function(){\nvar form=document.getElementById('form'),prompt=document.getElementById('prompt'),chat=document.getElementById('chat'),send=document.getElementById('send'),status=document.getElementById('status'),hint=document.getElementById('hint');\nfunction add(role,text,meta){var empty=chat.querySelector('.empty');if(empty)empty.remove();var wrap=document.createElement('div');wrap.className='msg '+role;var label=document.createElement('div');label.className='meta';label.textContent=role==='user'?'YOU':'QWEN3'+(meta?' · '+meta:'');var body=document.createElement('div');body.textContent=text;wrap.append(label,body);chat.appendChild(wrap);wrap.scrollIntoView({behavior:'smooth',block:'end'});return body;}\nfetch('/v1/text/health').then(function(r){return r.json().then(function(d){return {ok:r.ok,data:d};});}).then(function(x){status.textContent=x.ok&&x.data.ready?'Model artifacts ready · '+(x.data.modelId||'Qwen3'):'Model not ready · '+(x.data.reason||'check health endpoint');status.className=x.ok&&x.data.ready?'ready':'bad';}).catch(function(){status.textContent='Health check unavailable';status.className='bad';});\nform.addEventListener('submit',async function(e){e.preventDefault();var text=prompt.value.trim();if(!text||send.disabled)return;add('user',text);prompt.value='';send.disabled=true;send.textContent='Running…';hint.textContent='Waiting for distributed inference…';var started=Date.now();try{var headers={'content-type':'application/json'},token=document.getElementById('auth').value.trim();if(token)headers.authorization='Bearer '+token;var response=await fetch('/v1/chat',{method:'POST',headers:headers,body:JSON.stringify({messages:[{role:'user',content:text}],max_new_tokens:Number(document.getElementById('tokens').value),temperature:0,stream:true})});if(!response.ok){var err=await response.json().catch(function(){return {};});throw new Error(err.error||('Request failed ('+response.status+')'));}var requestId=response.headers.get('x-request-id')||'unknown',reader=response.body.getReader(),decoder=new TextDecoder(),buffer='',assistantBody=add('assistant','','streaming · '+requestId),done=false,tokens=0;while(!done){var part=await reader.read();if(part.done)break;buffer+=decoder.decode(part.value,{stream:true});var events=buffer.split(/\\r?\\n\\r?\\n/);buffer=events.pop();for(var event of events){var line=event.split(/\\r?\\n/).find(function(x){return x.startsWith('data:');});if(!line)continue;var payload=line.slice(5).trim();if(payload==='[DONE]'){done=true;break;}var chunk=JSON.parse(payload);if(chunk.error)throw new Error((chunk.error.message||'Generation failed')+(chunk.error.stage?' [stage: '+chunk.error.stage+']':'')+(chunk.error.request_id?' [request: '+chunk.error.request_id+']':''));var delta=chunk.choices&&chunk.choices[0]&&chunk.choices[0].delta&&chunk.choices[0].delta.content;if(delta){assistantBody.textContent+=delta;tokens++;}/* consume the terminal [DONE] frame before ending the reader */}}var elapsed=((Date.now()-started)/1000).toFixed(1);assistantBody.previousSibling.textContent='QWEN3 · '+tokens+' streamed chunks · '+elapsed+'s · '+requestId;hint.textContent='Completed in '+elapsed+'s';}catch(err){add('assistant','Request failed: '+err.message,'error');hint.textContent='Connection interrupted. Retry once; share request ID '+(typeof requestId==='string'?requestId:'not received')+' if it repeats.';}finally{send.disabled=false;send.textContent='Send message ↗';prompt.focus();}});\nprompt.addEventListener('keydown',function(e){if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();form.requestSubmit();}});\n})();\n</script></body></html>";

function importer(env){return env.IMPORTERS.get(env.IMPORTERS.idFromName("qwen3-4b-q4km-importer"));}
function shard(env,id){return env.SHARDS.get(env.SHARDS.idFromName("Qwen/Qwen3-4B-GGUF:Q4_K_M:shard:"+id));}
async function callShard(env,id,url,init){
  let attempt=0;
  while(true){
    try{
      // Consume the response inside the retry boundary: DO resets can surface
      // while reading a successful-looking response stream, not only at fetch().
      const response=await shard(env,id).fetch(url,init);
      const bytes=new Uint8Array(await response.arrayBuffer());
      const text=response.status>=500?new TextDecoder().decode(bytes):"";
      const reset=/Durable Object reset because its code was updated/i.test(text);
      if(reset&&!init.signal?.aborted&&attempt<3){
        const delay=150*(2**attempt)+Math.floor(Math.random()*150);
        attempt++;
        await new Promise(resolve=>setTimeout(resolve,delay));
        continue;
      }
      return new Response(bytes,{status:response.status,statusText:response.statusText,headers:response.headers});
    }catch(error){
      if(init.signal?.aborted||error?.overloaded)throw error;
      const retryable=error?.retryable===true||error?.isDurableObjectReset===true||/Durable Object reset because its code was updated/i.test(error?.message||"");
      if(!retryable||attempt>=3)throw error;
      const delay=150*(2**attempt)+Math.floor(Math.random()*150);
      attempt++;
      await new Promise(resolve=>setTimeout(resolve,delay));
    }
  }
}

function nativeJobStream(upstream,jobId,modelName,includeRole=true){
  const encoder=new TextEncoder(),completionId="chatcmpl-"+jobId.slice(0,24),created=Math.floor(Date.now()/1000);
  const stream=new ReadableStream({
    start(controller){
      let closed=false,heartbeat=setInterval(()=>{if(!closed)try{controller.enqueue(encoder.encode("data: "+JSON.stringify({id:completionId,object:"chat.completion.chunk",created,model:modelName,choices:[],ping:true})+"\n\n"));}catch{}},10000);
      const emit=(value,seq)=>{if(closed)return;controller.enqueue(encoder.encode((seq!==undefined?"id: "+seq+"\n":"")+"data: "+JSON.stringify(value)+"\n\n"));};
      const finish=()=>{if(closed)return;controller.enqueue(encoder.encode("data: [DONE]\n\n"));controller.close();closed=true;};
      (async()=>{
        if(includeRole)emit({id:completionId,object:"chat.completion.chunk",created,model:modelName,choices:[{index:0,delta:{role:"assistant"},finish_reason:null}]});
        const reader=upstream.body.getReader(),decoder=new TextDecoder();let buffer="",terminal=false;
        while(!terminal){
          const part=await reader.read();
          if(part.done)break;
          buffer+=decoder.decode(part.value,{stream:true});
          const events=buffer.split("\n\n");buffer=events.pop();
          for(const event of events){
            if(!event||event.startsWith(":"))continue;
            let seq, item;
            for(const line of event.split("\n")){
              if(line.startsWith("id:"))seq=Number(line.slice(3).trim());
              else if(line.startsWith("data:"))item=JSON.parse(line.slice(5).trim());
            }
            if(!item)continue;
            if(item.type==="delta")emit({id:completionId,object:"chat.completion.chunk",created,model:modelName,choices:[{index:0,delta:{content:item.content},finish_reason:null}]},seq);
            else if(item.type==="finish")emit({id:completionId,object:"chat.completion.chunk",created,model:modelName,choices:[{index:0,delta:{},finish_reason:item.reason||"stop"}]},seq);
            else if(item.type==="error"){emit({error:{message:item.message||"native generation failed",type:"server_error",request_id:jobId}},seq);terminal=true;break;}
            else if(item.type==="done"){terminal=true;break;}
          }
        }
        if(!terminal)emit({error:{message:"native job event stream ended before a terminal event",type:"server_error",request_id:jobId}});
        finish();
      })().catch(error=>{try{emit({error:{message:error?.message||String(error),type:"server_error",request_id:jobId}});finish();}catch{closed=true;}}).finally(()=>clearInterval(heartbeat));
    },
    // A disconnected browser never cancels the durable inference job.
    cancel(){}
  });
  return new Response(stream,{headers:{"content-type":"text/event-stream; charset=utf-8","cache-control":"no-cache, no-transform","x-accel-buffering":"no","x-request-id":jobId,"x-job-id":jobId,"access-control-expose-headers":"x-request-id,x-job-id"}});
}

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
    if(request.method==="GET"&&url.pathname==="/")return new Response(CHAT_HTML,{headers:{"content-type":"text/html; charset=utf-8","cache-control":"no-store","x-content-type-options":"nosniff","referrer-policy":"no-referrer"}});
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
    if(request.method==="GET"&&env.QWEN3_BACKEND_URL&&url.pathname==="/v1/text/health"){
      if(!env.QWEN3_BACKEND_TOKEN)return json({ok:false,ready:false,reason:"native_backend_token_missing"},503);
      try{
        const base=env.QWEN3_BACKEND_URL.replace(/\/$/,"");
        const r=await fetch(base+"/health",{headers:{authorization:"Bearer "+env.QWEN3_BACKEND_TOKEN}});
        const d=await r.json().catch(()=>({}));
        const ready=r.ok&&d.ok===true;
        return json({ok:ready,ready,modelId:"Qwen3-4B",engine:"llama.cpp",reason:ready?undefined:"native_backend_unavailable"},ready?200:503);
      }catch(error){return json({ok:false,ready:false,reason:"native_backend_unavailable"},503);}
    }
    if(request.method==="GET"&&env.QWEN3_BACKEND_URL){
      const resume=url.pathname.match(/^\/v1\/jobs\/([a-f0-9-]+)\/events$/i);
      if(resume){
        if(env.REQUIRE_CHAT_AUTH==="true"||env.CHAT_TOKEN){if(!env.CHAT_TOKEN||request.headers.get("authorization")!=="Bearer "+env.CHAT_TOKEN)return new Response("Unauthorized",{status:401});}
        const after=Math.max(0,Number(url.searchParams.get("after")||0));
        if(!Number.isSafeInteger(after))return json({error:"invalid event cursor"},400);
        const base=env.QWEN3_BACKEND_URL.replace(/\/$/,"");
        const upstream=await fetch(base+"/v1/chat/jobs/"+resume[1]+"/events?after="+after,{headers:{authorization:"Bearer "+env.QWEN3_BACKEND_TOKEN}});
        return new Response(upstream.body,{status:upstream.status,headers:{"content-type":"text/event-stream; charset=utf-8","cache-control":"no-cache, no-transform","x-accel-buffering":"no"}});
      }
    }
    if(request.method==="GET"&&url.pathname==="/v1/text/health"){
      const key=env.MODEL_MANIFEST_KEY||"qwen3-4b-q4km/v1/manifest.json",obj=await env.WEIGHTS.get(key);
      if(!obj)return json({ok:false,ready:false,reason:"manifest_missing"},503);
      const manifest=await obj.json();
      const ready=!!(manifest.tokenizer&&manifest.embedding&&manifest.outputNorm&&manifest.outputHead);
      return json({ok:ready,ready,modelId:manifest.modelId,tokenizer:!!manifest.tokenizer,embedding:!!manifest.embedding,outputNorm:!!manifest.outputNorm,outputHead:!!manifest.outputHead},ready?200:503);
    }
    if(request.method==="GET"&&url.pathname==="/v1/models"){
      const key=env.MODEL_MANIFEST_KEY||"qwen3-4b-q4km/v1/manifest.json",obj=await env.WEIGHTS.get(key);
      if(!obj)return json({error:"model manifest is not ready"},503);
      const manifest=await obj.json();
      return json({object:"list",data:[{id:manifest.modelId,object:"model",created:0,owned_by:"distributed-llm"}]});
    }
    if(request.method==="POST"&&(url.pathname==="/v1/chat"||url.pathname==="/v1/chat/completions")){
      const openAI=url.pathname==="/v1/chat/completions";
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
      if(openAI&&(typeof body.model!=="string"||!body.model))return json({error:"model is required"},400);
      if(body.prompt!==undefined&&(typeof body.prompt!=="string"||body.prompt.length>8192))return json({error:"prompt must be a string of at most 8192 characters"},400);
      if(body.messages!==undefined){
        if(!Array.isArray(body.messages)||body.messages.length<1||body.messages.length>32)return json({error:"messages must contain between 1 and 32 entries"},400);
        let total=0;
        for(const message of body.messages){
          if(!message||typeof message!=="object"||!["system","developer","user","assistant","tool"].includes(message.role)||typeof message.content!=="string"||message.content.length>4096)return json({error:"each message must have a supported role and content of at most 4096 characters"},400);
          total+=message.content.length;
        }
        if(total>8192)return json({error:"combined message content exceeds 8192 characters"},400);
      }
      if((body.messages===undefined)===(body.prompt===undefined))return json({error:"provide exactly one of messages or prompt"},400);
      const requestedTokens=Number(body.max_new_tokens??body.maxNewTokens??body.max_tokens??body.max_completion_tokens??64);
      if(!Number.isSafeInteger(requestedTokens)||requestedTokens<1||requestedTokens>128)return json({error:"max_tokens must be between 1 and 128"},400);
      const temperature=Number(body.temperature??0);
      if(!Number.isFinite(temperature)||temperature<0||temperature>2)return json({error:"temperature must be between 0 and 2"},400);
      const topK=Number(body.top_k??0);
      if(!Number.isSafeInteger(topK)||topK<0||topK>512)return json({error:"top_k must be between 0 and 512"},400);
      const topP=Number(body.top_p??1);
      if(!Number.isFinite(topP)||topP<=0||topP>1)return json({error:"top_p must be greater than 0 and at most 1"},400);
      // Native CPU backend: the durable gateway owns generation independently of
      // this browser stream. A dropped client connection therefore does not cancel
      // llama.cpp; clients can reconnect with GET /v1/jobs/{id}/events?after=N.
      if(env.QWEN3_BACKEND_URL){
        const base=env.QWEN3_BACKEND_URL.replace(/\/$/,"");
        if(!env.QWEN3_BACKEND_TOKEN)return json({error:"native backend token is not configured"},503);
        const backendHeaders={"content-type":"application/json","authorization":"Bearer "+env.QWEN3_BACKEND_TOKEN};
        const jobBody={messages:body.messages||[{role:"user",content:body.prompt}],model:"Qwen3-4B",max_tokens:requestedTokens,temperature,top_p:topP,top_k:topK,stream:true};
        const createdJob=await fetch(base+"/v1/chat/jobs",{method:"POST",headers:backendHeaders,body:JSON.stringify(jobBody)});
        const job=await createdJob.json().catch(()=>({}));
        if(!createdJob.ok)return json({error:job.detail||job.error||"native inference backend rejected the job"},createdJob.status);
        const jobId=job.id;
        if(typeof jobId!=="string")return json({error:"native backend returned an invalid job id"},502);
        const completionId="chatcmpl-"+jobId.slice(0,24),created=Math.floor(Date.now()/1000),modelName=body.model||"Qwen3-4B";
        const upstream=await fetch(base+"/v1/chat/jobs/"+jobId+"/events?after=0",{headers:{"authorization":"Bearer "+env.QWEN3_BACKEND_TOKEN}});
        if(!upstream.ok||!upstream.body)return json({error:"could not attach to native inference job",job_id:jobId},502);
        if(body.stream===false){
          const textParts=[];const reader=upstream.body.getReader();const decoder=new TextDecoder();let buffer="",finished=false;
          while(!finished){const part=await reader.read();if(part.done)break;buffer+=decoder.decode(part.value,{stream:true});const events=buffer.split(/\r?\n\r?\n/);buffer=events.pop();for(const event of events){const line=event.split(/\r?\n/).find(x=>x.startsWith("data:"));if(!line)continue;const item=JSON.parse(line.slice(5).trim());if(item.type==="delta")textParts.push(item.content||"");if(item.type==="done"||item.type==="error")finished=true;if(item.type==="error")return json({ok:false,error:item.message,job_id:jobId},500);}}
          const text=textParts.join("");
          if(openAI)return json({id:completionId,object:"chat.completion",created,model:modelName,choices:[{index:0,message:{role:"assistant",content:text},finish_reason:"stop"}]});
          return json({ok:true,model:modelName,text,job_id:jobId});
        }
        const encoder=new TextEncoder();
        const stream=new ReadableStream({
          start(controller){
            let closed=false,heartbeat=setInterval(()=>{if(!closed)try{controller.enqueue(encoder.encode("data: "+JSON.stringify({id:completionId,object:"chat.completion.chunk",created,model:modelName,choices:[],ping:true})+"\\n\\n"));}catch{}},10000);
            const emit=value=>{if(!closed)controller.enqueue(encoder.encode("data: "+JSON.stringify(value)+"\\n\\n"));};
            (async()=>{
              emit({id:completionId,object:"chat.completion.chunk",created,model:modelName,choices:[{index:0,delta:{role:"assistant"},finish_reason:null}]});
              const reader=upstream.body.getReader(),decoder=new TextDecoder();let buffer="",finished=false;
              while(!finished){const part=await reader.read();if(part.done)break;buffer+=decoder.decode(part.value,{stream:true});const events=buffer.split(/\r?\n\r?\n/);buffer=events.pop();for(const event of events){let seq=null,item=null;for(const line of event.split(/\r?\n/)){if(line.startsWith("id:"))seq=Number(line.slice(3).trim());if(line.startsWith("data:"))item=JSON.parse(line.slice(5).trim());}if(!item)continue;
                if(item.type==="delta")emit({id:completionId,object:"chat.completion.chunk",created,model:modelName,choices:[{index:0,delta:{content:item.content},finish_reason:null}]});
                else if(item.type==="finish")emit({id:completionId,object:"chat.completion.chunk",created,model:modelName,choices:[{index:0,delta:{},finish_reason:item.reason||"stop"}]});
                else if(item.type==="error"){emit({error:{message:item.message||"native generation failed",type:"server_error",request_id:jobId}});finished=true;}
                else if(item.type==="done"){finished=true;}
              }}
              if(!closed){controller.enqueue(encoder.encode("data: [DONE]\\n\\n"));controller.close();closed=true;}
            })().catch(error=>{try{emit({error:{message:error?.message||String(error),type:"server_error",request_id:jobId}});controller.enqueue(encoder.encode("data: [DONE]\\n\\n"));controller.close();}catch{}closed=true;}).finally(()=>clearInterval(heartbeat));
          },
          // Deliberately do not cancel the backend job when the browser disconnects.
          cancel(){ }
        });
        return new Response(stream,{headers:{"content-type":"text/event-stream; charset=utf-8","cache-control":"no-cache, no-transform","x-accel-buffering":"no","x-request-id":jobId,"x-job-id":jobId,"access-control-expose-headers":"x-request-id,x-job-id"}});
      }
      const manifestKey=env.MODEL_MANIFEST_KEY||"qwen3-4b-q4km/v1/manifest.json",manifestObj=await env.WEIGHTS.get(manifestKey);
      if(!manifestObj)return json({error:"Qwen3 manifest is not finalized"},503);
      const manifest=await manifestObj.json();
      if(body.model&&body.model!==manifest.modelId&&body.model!=="qwen3-4b")return json({error:"model not found: "+body.model},404);
      if(!manifest.tokenizer||!manifest.embedding||!manifest.outputNorm||!manifest.outputHead)return json({error:"Qwen3 text-generation tensors are not imported"},503);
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
      const promptText=body.messages?formatQwen3Chat(body.messages):body.prompt;
      const promptTokenCount=tokenizer.encode(promptText).length;
      // Workers Free allows a bounded number of internal subrequests per invocation.
      // Every token crosses each shard boundary, so cap the total prompt+decode steps
      // before execution rather than failing halfway through a response.
      const perStepCalls=manifest.shards.length;
      const stepBudget=Math.max(1,Math.floor(900/perStepCalls));
      if(promptTokenCount>=stepBudget)return json({error:"prompt is too long for the current distributed Worker request budget",prompt_tokens:promptTokenCount,max_prompt_tokens:stepBudget-1},413);
      const maxNewTokens=Math.min(requestedTokens,stepBudget-promptTokenCount);
      const completionId="chatcmpl-"+crypto.randomUUID().replaceAll("-","").slice(0,24);
      const created=Math.floor(Date.now()/1000),modelName=body.model||manifest.modelId;
      const sessionId=crypto.randomUUID().replaceAll("-",""),requestId=crypto.randomUUID(),abortController=new AbortController();
      let currentStage="request_setup",currentShard=null;
      if(request.signal.aborted)abortController.abort();
      else request.signal.addEventListener("abort",()=>abortController.abort(),{once:true});
      let sessionStarted=false,cleanupPromise=null;
      const cleanupSessions=()=>{
        if(!sessionStarted)return Promise.resolve();
        if(cleanupPromise)return cleanupPromise;
        cleanupPromise=Promise.all(manifest.shards.map(async descriptor=>{
          try{await shard(env,descriptor.id).fetch("https://qwen3-shard/v1/session/close",{method:"POST",headers:{"content-type":"application/json"},body:JSON.stringify({sessionId})});}catch{}
        }));
        return cleanupPromise;
      };
      const encodeBatch=states=>{
        const bytes=new Uint8Array(states.length*manifest.hiddenSize*4),view=new DataView(bytes.buffer);
        for(let t=0;t<states.length;t++)for(let i=0;i<manifest.hiddenSize;i++)view.setFloat32((t*manifest.hiddenSize+i)*4,states[t][i],true);
        return bytes;
      };
      const decodeBatch=(bytes,count)=>{
        if(bytes.byteLength!==count*manifest.hiddenSize*4)throw new Error("shard returned an invalid prefill batch");
        const view=new DataView(bytes.buffer,bytes.byteOffset,bytes.byteLength),states=[];
        for(let t=0;t<count;t++){const hidden=new Float32Array(manifest.hiddenSize);for(let i=0;i<hidden.length;i++)hidden[i]=view.getFloat32((t*hidden.length+i)*4,true);states.push(hidden);}
        return states;
      };
      const runtime=new Qwen3TextRuntime({
        tokenizer,
        embedToken:id=>embeddingStore.get(id),
        embedTokens:ids=>embeddingStore.getMany(ids),
        prefillLayers:async(embeddings,{startPosition})=>{currentStage="prompt_prefill";currentShard=null;
          sessionStarted=true;
          let current=embeddings;
          for(const descriptor of manifest.shards){
            currentShard=descriptor.id;
            const target="https://qwen3-shard/v1/layers/forward?batch=1&shardId="+descriptor.id+"&sessionId="+sessionId+"&position="+startPosition;
            const response=await callShard(env,descriptor.id,target,{method:"POST",headers:{"content-type":"application/octet-stream"},body:encodeBatch(current),signal:abortController.signal});
            if(!response.ok){let detail={};try{detail=await response.json();}catch{}throw new Error("prefill shard "+descriptor.id+": "+(detail.error||"distributed prefill failed ("+response.status+")"));}
            current=decodeBatch(new Uint8Array(await response.arrayBuffer()),embeddings.length);
          }
          return current;
        },
        forwardLayers:async(hidden,{position})=>{currentStage="decode";currentShard=null;
          sessionStarted=true;
          let current=hidden;
          for(const descriptor of manifest.shards){
            currentShard=descriptor.id;
            const bytes=new Uint8Array(current.length*4),view=new DataView(bytes.buffer);
            for(let i=0;i<current.length;i++)view.setFloat32(i*4,current[i],true);
            const target="https://qwen3-shard/v1/layers/forward?shardId="+descriptor.id+"&sessionId="+sessionId+"&position="+position;
            const response=await callShard(env,descriptor.id,target,{method:"POST",headers:{"content-type":"application/octet-stream"},body:bytes,signal:abortController.signal});
            if(!response.ok){let detail={};try{detail=await response.json();}catch{}throw new Error("shard "+descriptor.id+": "+(detail.error||"distributed layer execution failed ("+response.status+")"));}
            const result=new Uint8Array(await response.arrayBuffer());
            if(result.byteLength!==manifest.hiddenSize*4)throw new Error("shard "+descriptor.id+" returned an invalid binary hidden state");
            const dataView=new DataView(result.buffer,result.byteOffset,result.byteLength),next=new Float32Array(manifest.hiddenSize);
            for(let i=0;i<next.length;i++)next[i]=dataView.getFloat32(i*4,true);
            current=next;
          }
          return current;
        },
        finalNorm:hidden=>rmsNorm(hidden,outputNorm,manifest.rmsNormEpsilon),
        projectLogits:async hidden=>{
          currentStage="output_projection";currentShard=null;
          const chunks=manifest.outputHead.chunks;
          if(!Array.isArray(chunks)||!chunks.length||chunks.length>manifest.shards.length)throw new Error("output-head chunk count must be between 1 and the shard count");
          const input=new Uint8Array(hidden.length*4),inputView=new DataView(input.buffer);
          for(let i=0;i<hidden.length;i++)inputView.setFloat32(i*4,hidden[i],true);
          const pieces=await Promise.all(chunks.map(async(chunk,index)=>{
            const shardId=manifest.shards[index]?.id;
            if(!Number.isSafeInteger(shardId)||shardId<0)throw new Error("missing shard mapping for output projection chunk "+index);
            const response=await callShard(env,shardId,"https://qwen3-shard/v1/output/project?chunkIndex="+index,{method:"POST",headers:{"content-type":"application/octet-stream"},body:input.slice(),signal:abortController.signal});
            if(!response.ok){let detail={};try{detail=await response.json();}catch{}throw new Error("output projection chunk "+index+": "+(detail.error||"distributed projection failed ("+response.status+")"));}
            const bytes=new Uint8Array(await response.arrayBuffer());
            if(bytes.byteLength!==chunk.rowCount*4)throw new Error("output projection chunk "+index+" returned an invalid logits length");
            const view=new DataView(bytes.buffer,bytes.byteOffset,bytes.byteLength),values=new Float32Array(chunk.rowCount);
            for(let i=0;i<values.length;i++)values[i]=view.getFloat32(i*4,true);
            return {chunk,values};
          }));
          const logits=new Float32Array(manifest.dimensions.vocabSize);
          for(const piece of pieces)logits.set(piece.values,piece.chunk.firstToken);
          return logits;
        }
      });
      const generation={messages:body.messages,prompt:body.prompt,maxNewTokens,maxContextLength:manifest.runtimeContextLength,temperature,topK,topP,sessionId,signal:abortController.signal};
      if(body.stream===true){
        const encoder=new TextEncoder();
        let heartbeat=null;
        const stream=new ReadableStream({
          start(controller){
            const emit=value=>controller.enqueue(encoder.encode("data: "+JSON.stringify(value)+"\n\n"));
            heartbeat=setInterval(()=>{try{emit({id:completionId,object:"chat.completion.chunk",created,model:modelName,choices:[],ping:true});}catch{}},2500);
            (async()=>{
              emit({id:completionId,object:"chat.completion.chunk",created,model:modelName,choices:[{index:0,delta:{role:"assistant"},finish_reason:null}]});
              let tokens=0;
              for await(const part of runtime.generate(generation)){
                if(part.tokenId!==null&&part.tokenId!==undefined)tokens++;
                if(part.text)emit({id:completionId,object:"chat.completion.chunk",created,model:modelName,choices:[{index:0,delta:{content:part.text},finish_reason:null}]});
              }
              emit({id:completionId,object:"chat.completion.chunk",created,model:modelName,choices:[{index:0,delta:{},finish_reason:tokens>=maxNewTokens?"length":"stop"}]});
              controller.enqueue(encoder.encode("data: [DONE]\n\n"));controller.close();
            })().catch(error=>{
              console.error(JSON.stringify({event:"qwen3_stream_error",requestId,stage:currentStage,shardId:currentShard,message:error?.message||String(error),stack:error?.stack}));
              try{emit({error:{message:error?.message||String(error),type:"server_error",stage:currentStage,shard_id:currentShard,request_id:requestId}});controller.enqueue(encoder.encode("data: [DONE]\n\n"));controller.close();}catch{}
            }).finally(()=>{if(heartbeat!==null)clearInterval(heartbeat);return cleanupSessions();});
          },
          cancel(){if(heartbeat!==null)clearInterval(heartbeat);abortController.abort();return cleanupSessions();}
        });
        return new Response(stream,{headers:{"content-type":"text/event-stream; charset=utf-8","cache-control":"no-cache, no-transform","connection":"keep-alive","x-content-type-options":"nosniff","x-accel-buffering":"no","x-request-id":requestId,"access-control-expose-headers":"x-request-id"}});
      }
      try{
        let text="",generatedTokens=0;
        for await(const part of runtime.generate(generation)){text+=part.text;if(part.tokenId!==null&&part.tokenId!==undefined)generatedTokens++;}
        if(openAI)return json({id:completionId,object:"chat.completion",created,model:modelName,choices:[{index:0,message:{role:"assistant",content:text},finish_reason:generatedTokens>=maxNewTokens?"length":"stop"}],usage:{prompt_tokens:promptTokenCount,completion_tokens:generatedTokens,total_tokens:promptTokenCount+generatedTokens}});
        return json({ok:true,model:manifest.modelId,text,generatedTokens,promptTokens:promptTokenCount,limited:maxNewTokens<requestedTokens,maxNewTokens});
      }catch(error){return json({ok:false,error:error?.message||String(error)},500);}
      finally{await cleanupSessions();}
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
