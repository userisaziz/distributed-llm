const base=(process.env.QWEN3_STAGING_URL||"https://qwen3-4b-shards-staging.azizadnan370.workers.dev").replace(/\/$/,"");
const attempts=Math.max(1,Math.min(3,Number(process.env.QWEN3_GENERATION_ATTEMPTS||1)));
const healthResponse=await fetch(base+"/v1/text/health",{signal:AbortSignal.timeout(20000)});
const health=await healthResponse.json().catch(()=>({}));
console.log(JSON.stringify({type:"health",status:healthResponse.status,body:health}));
if(!healthResponse.ok||health.ready!==true)throw new Error("Qwen3 model artifacts are not ready; refusing to count this as a generation test");

const prompt="What is 2 + 2? Answer with one number.";
const failures=[];
for(let attempt=1;attempt<=attempts;attempt++){
  const started=Date.now();
  try{
    const response=await fetch(base+"/v1/chat",{
      method:"POST",
      headers:{"content-type":"application/json"},
      body:JSON.stringify({prompt,max_new_tokens:4,temperature:0,stream:false}),
      signal:AbortSignal.timeout(240000)
    });
    const rawBody=await response.text();
    let payload={};
    try{payload=JSON.parse(rawBody);}catch{payload={raw:rawBody.slice(0,2000)};}
    const elapsedMs=Date.now()-started;
    const text=typeof payload.text==="string"?payload.text:"";
    const generatedTokens=Number(payload.generatedTokens||0);
    const success=response.ok&&payload.ok===true&&generatedTokens>0&&text.trim().length>0;
    const diagnostics={type:"generation_attempt",attempt,status:response.status,elapsed_ms:elapsedMs,content_type:response.headers.get("content-type"),cf_ray:response.headers.get("cf-ray"),generated_tokens:generatedTokens,text:text.slice(0,200),success,error:payload.error||null,response_body:rawBody.slice(0,2000)};
    console.log(JSON.stringify(diagnostics));
    if(success){
      console.log(JSON.stringify({type:"QWEN3_LIVE_GENERATION_PASS",model:payload.model,prompt_tokens:payload.promptTokens,generated_tokens:generatedTokens,output:text,attempt}));
      process.exit(0);
    }
    failures.push({attempt,status:response.status,error:payload.error||"empty generated text",generatedTokens,text,responseBody:rawBody.slice(0,2000)});
  }catch(error){
    const item={attempt,error:String(error),elapsed_ms:Date.now()-started};
    failures.push(item);
    console.log(JSON.stringify({type:"generation_attempt_error",...item}));
  }
  if(attempt<attempts)await new Promise(resolve=>setTimeout(resolve,3000));
}
console.error(JSON.stringify({type:"QWEN3_LIVE_GENERATION_FAIL",attempts,failures}));
process.exit(1);
