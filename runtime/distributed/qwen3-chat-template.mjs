const ROLES=new Set(["system","developer","user","assistant","tool"]);
export function formatQwen3Chat(messages,{addGenerationPrompt=true}={}){
  if(!Array.isArray(messages)||!messages.length)throw new TypeError("messages must be a non-empty array");
  let out="";
  for(const message of messages){
    if(!message||!ROLES.has(message.role)||typeof message.content!=="string")throw new TypeError("each message needs a supported role and string content");
    out+="<|im_start|>"+message.role+"\n"+message.content+"<|im_end|>\n";
  }
  if(addGenerationPrompt)out+="<|im_start|>assistant\n";
  return out;
}
