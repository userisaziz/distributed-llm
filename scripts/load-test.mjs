#!/usr/bin/env node
// Black-box streaming load test for an OpenAI-compatible endpoint.
// Required: LOAD_TEST_URL, MODEL. Optional: API_KEY, PROMPT, CONCURRENCY="1,2,5,10,20", MAX_TOKENS=64.
const endpoint=process.env.LOAD_TEST_URL, model=process.env.MODEL;
if(!endpoint||!model){console.error("Set LOAD_TEST_URL and MODEL");process.exit(2);}
const levels=(process.env.CONCURRENCY||"1,2,5,10,20").split(",").map(Number);
const prompt=process.env.PROMPT||"Explain what a distributed inference runtime does in three short sentences.";
const maxTokens=Number(process.env.MAX_TOKENS||64);
const percentile=(xs,p)=>xs.length?xs.slice().sort((a,b)=>a-b)[Math.min(xs.length-1,Math.ceil(xs.length*p)-1)]:null;
async function oneRequest(index){
 const headers={"content-type":"application/json"};if(process.env.API_KEY)headers.authorization="Bearer "+process.env.API_KEY;
 const start=performance.now();let ttft=null,chunks=0,chars=0,status=0,error=null;
 try{
  const res=await fetch(endpoint,{method:"POST",headers,body:JSON.stringify({model,messages:[{role:"user",content:prompt}],stream:true,max_tokens:maxTokens})});
  status=res.status;if(!res.ok){error=(await res.text()).slice(0,300);return {index,status,ttftMs:null,durationMs:performance.now()-start,chunks,chars,error};}
  const reader=res.body.getReader(),decoder=new TextDecoder();let pending="";
  for(;;){const {done,value}=await reader.read();if(done)break;pending+=decoder.decode(value,{stream:true});
   const events=pending.split("\n\n");pending=events.pop()||"";
   for(const event of events){for(const line of event.split("\n")){if(!line.startsWith("data:"))continue;const raw=line.slice(5).trim();if(raw==="[DONE]")continue;try{const obj=JSON.parse(raw),text=obj.choices?.[0]?.delta?.content;if(text){if(ttft===null)ttft=performance.now()-start;chunks++;chars+=text.length;}}catch{}}}
  }
 }catch(e){error=String(e);}
 const durationMs=performance.now()-start;
 return {index,status,ttftMs:ttft,durationMs,chunks,chars,error};
}
for(const concurrency of levels){
 if(!Number.isSafeInteger(concurrency)||concurrency<1)throw new Error("invalid CONCURRENCY level");
 const started=performance.now(),results=await Promise.all(Array.from({length:concurrency},(_,i)=>oneRequest(i)));
 const elapsedMs=performance.now()-started,ok=results.filter(x=>x.status>=200&&x.status<300&&!x.error),ttfts=ok.map(x=>x.ttftMs).filter(Number.isFinite),durations=ok.map(x=>x.durationMs);
 const totalChunks=ok.reduce((n,x)=>n+x.chunks,0),totalChars=ok.reduce((n,x)=>n+x.chars,0);
 console.log(JSON.stringify({concurrency,successful:ok.length,failed:concurrency-ok.length,ttftP50Ms:percentile(ttfts,.5),ttftP95Ms:percentile(ttfts,.95),durationP50Ms:percentile(durations,.5),durationP95Ms:percentile(durations,.95),aggregateContentChunksPerSecond:totalChunks/(elapsedMs/1000),aggregateCharactersPerSecond:totalChars/(elapsedMs/1000),elapsedMs,errors:results.filter(x=>x.error).map(x=>({status:x.status,error:x.error}))}));
}
