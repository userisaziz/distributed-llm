const base=(process.env.QWEN3_STAGING_URL||"https://qwen3-4b-shards-staging.azizadnan370.workers.dev").replace(/\/$/,"");
const attempts=Number(process.env.QWEN3_HEALTH_ATTEMPTS||12);
for(let i=1;i<=attempts;i++){
  const response=await fetch(base+"/v1/text/health");
  const body=await response.json();
  console.log(JSON.stringify({attempt:i,status:response.status,body}));
  if(response.ok&&body.ready===true){
    const shards=await fetch(base+"/v1/shards/health");
    const shardBody=await shards.json();
    if(!shards.ok||shardBody.ok!==true)throw new Error("shard health failed: "+JSON.stringify(shardBody));
    console.log(JSON.stringify({textReady:true,shards:shardBody}));
    process.exit(0);
  }
  if(i<attempts)await new Promise(resolve=>setTimeout(resolve,60_000));
}
throw new Error("Qwen3 text-generation artifacts did not become ready within the polling window");
