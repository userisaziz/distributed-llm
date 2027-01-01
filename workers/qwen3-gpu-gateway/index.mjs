const PAGE = `<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Qwen3-4B Chat (staging)</title><style>
:root{color-scheme:dark}*{box-sizing:border-box}body{margin:0;background:#101411;color:#e9f1eb;font:15px system-ui;display:flex;flex-direction:column;height:100dvh}
header{padding:15px 18px;border-bottom:1px solid #344238;display:flex;justify-content:space-between;gap:12px;align-items:center}
small{color:#9eb0a2}#log{flex:1;overflow:auto;padding:18px;display:flex;flex-direction:column;gap:12px;max-width:900px;width:100%;margin:auto}
.msg{white-space:pre-wrap;overflow-wrap:anywhere;padding:12px 15px;border-radius:14px;max-width:88%;line-height:1.5;background:#26332a}.user{align-self:flex-end;background:#245b3a}
form{display:flex;gap:9px;padding:14px;max-width:900px;width:100%;margin:auto}textarea{flex:1;resize:none;min-height:48px;max-height:180px;padding:12px;border:1px solid #46564a;border-radius:12px;background:#1b241e;color:inherit;font:inherit}
button{border:0;border-radius:12px;padding:0 20px;background:#6ac58a;color:#07140b;font-weight:700;font:inherit}button:disabled{opacity:.5}
#auth{padding:10px 14px;border-bottom:1px solid #344238;display:flex;gap:8px}#token{flex:1;min-width:0;background:#1b241e;color:inherit;border:1px solid #46564a;border-radius:8px;padding:9px}
</style></head><body><header><b>Qwen3-4B Chat</b><small>GPU inference · staging</small></header>
<div id="auth"><input id="token" type="password" placeholder="Staging chat access token" autocomplete="off"><button id="save">Connect</button></div>
<div id="log"><small>Connect with your staging access token to begin.</small></div>
<form id="form"><textarea id="prompt" placeholder="Message Qwen3-4B…" rows="1"></textarea><button id="send">Send</button></form>
<script>
const log=document.querySelector("#log"),token=document.querySelector("#token"),prompt=document.querySelector("#prompt"),send=document.querySelector("#send");
token.value=sessionStorage.getItem("qwen-chat-token")||"";
document.querySelector("#save").onclick=()=>{sessionStorage.setItem("qwen-chat-token",token.value.trim());add("assistant","Access token saved for this tab.");};
function add(role,text){const d=document.createElement("div");d.className="msg "+(role==="user"?"user":"");d.textContent=text;log.appendChild(d);log.scrollTop=log.scrollHeight;return d}
document.querySelector("#form").onsubmit=async e=>{e.preventDefault();const text=prompt.value.trim(),key=sessionStorage.getItem("qwen-chat-token");if(!text||send.disabled)return;if(!key){add("assistant","Enter your staging access token first.");return}
prompt.value="";add("user",text);const out=add("assistant","");send.disabled=true;
try{const r=await fetch("/v1/chat/completions",{method:"POST",headers:{"content-type":"application/json","authorization":"Bearer "+key},body:JSON.stringify({messages:[{role:"user",content:text}],stream:true,max_tokens:512,temperature:0.7})});
if(!r.ok){const msg=await r.text();throw new Error("HTTP "+r.status+": "+msg.slice(0,500))}
const reader=r.body.getReader(),decoder=new TextDecoder();let buf="";
for(;;){const {done,value}=await reader.read();if(done)break;buf+=decoder.decode(value,{stream:true});const lines=buf.split("\n");buf=lines.pop();for(const line of lines){if(!line.startsWith("data:"))continue;const payload=line.slice(5).trim();if(payload==="[DONE]")continue;try{const j=JSON.parse(payload);out.textContent+=j.choices?.[0]?.delta?.content||"";log.scrollTop=log.scrollHeight}catch{}}}
}catch(err){out.textContent="Request failed: "+err.message}finally{send.disabled=false;prompt.focus()}
};
</script></body></html>`;

function json(data,status=200){return Response.json(data,{status,headers:{"cache-control":"no-store"}})}
function validMessages(messages){
  return Array.isArray(messages)&&messages.length>0&&messages.length<=32&&messages.every(m=>
    m&&["system","user","assistant"].includes(m.role)&&typeof m.content==="string"&&m.content.length<=16000);
}
export default {
  async fetch(request,env){
    const url=new URL(request.url);
    if(request.method==="GET"&&url.pathname==="/health"){
      const configured=!!(env.INFERENCE_BASE_URL&&env.INFERENCE_API_KEY&&env.INFERENCE_MODEL&&env.CHAT_ACCESS_TOKEN);
      return json({ok:true,service:"qwen3-chat-gateway",model:env.INFERENCE_MODEL||"Qwen/Qwen3-4B",inferenceConfigured:configured,execution:"remote-gpu-vllm",chatReady:configured});
    }
    if(request.method==="GET"&&url.pathname==="/")return new Response(PAGE,{headers:{"content-type":"text/html;charset=utf-8","cache-control":"no-store"}});
    if(request.method!=="POST"||url.pathname!=="/v1/chat/completions")return new Response("Not found",{status:404});
    if(!env.CHAT_ACCESS_TOKEN||request.headers.get("authorization")!=="Bearer "+env.CHAT_ACCESS_TOKEN)return json({error:{message:"Unauthorized"}},401);
    if(!env.INFERENCE_BASE_URL||!env.INFERENCE_API_KEY||!env.INFERENCE_MODEL)return json({error:{message:"GPU inference backend is not configured"}},503);
    let body;try{body=await request.json()}catch{return json({error:{message:"Invalid JSON"}},400)}
    if(!validMessages(body.messages))return json({error:{message:"messages must contain 1–32 system/user/assistant text messages (max 16k chars each)"}},400);
    const maxTokens=Number(body.max_tokens??512),temperature=Number(body.temperature??0.7);
    if(!Number.isInteger(maxTokens)||maxTokens<1||maxTokens>2048||!Number.isFinite(temperature)||temperature<0||temperature>2)return json({error:{message:"Invalid max_tokens or temperature"}},400);
    let upstream;
    try{const base=new URL(env.INFERENCE_BASE_URL);if(base.protocol!=="https:")return json({error:{message:"Inference URL must use HTTPS"}},500);
      upstream=await fetch(base.toString().replace(/\/$/,"")+"/v1/chat/completions",{method:"POST",headers:{"authorization":"Bearer "+env.INFERENCE_API_KEY,"content-type":"application/json"},body:JSON.stringify({model:env.INFERENCE_MODEL,messages:body.messages,stream:body.stream!==false,max_tokens:maxTokens,temperature,top_p:body.top_p??0.9})});
    }catch(e){return json({error:{message:"Inference backend request failed",detail:String(e.message||e)}},502)}
    const headers=new Headers(upstream.headers);headers.set("cache-control","no-store");headers.delete("content-length");
    return new Response(upstream.body,{status:upstream.status,headers});
  }
};
