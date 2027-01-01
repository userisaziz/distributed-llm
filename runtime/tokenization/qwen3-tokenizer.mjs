const encoder = new Map();
const decoder = new Map();
function buildByteMap() {
  const visible=[];
  for(let b=33;b<=126;b++)visible.push(b);
  for(let b=161;b<=172;b++)visible.push(b);
  for(let b=174;b<=255;b++)visible.push(b);
  const map=new Map();let j=0;
  for(let b=0;b<256;b++) {
    if(visible.includes(b))map.set(b,String.fromCodePoint(b));
    else map.set(b,String.fromCodePoint(256+j++));
  }
  return map;
}
const BYTE_ENCODER=buildByteMap();
for(const [byte,char] of BYTE_ENCODER){encoder.set(byte,char);decoder.set(char.codePointAt(0),byte);}
const PRETOKEN=/(?:'(?:s|t|re|ve|m|ll|d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)/giu;
const utf8=new TextEncoder();
const utf8Decoder=new TextDecoder("utf-8",{fatal:false});
function toByteAlphabet(text){let out="";for(const b of utf8.encode(text))out+=encoder.get(b);return out;}
function pairKey(a,b){return a+"\u0000"+b;}
function mergeBpe(symbols,ranks){
  while(symbols.length>1){
    let best=Infinity,index=-1;
    for(let i=0;i<symbols.length-1;i++){const rank=ranks.get(pairKey(symbols[i],symbols[i+1]));if(rank!==undefined&&rank<best){best=rank;index=i;}}
    if(index<0)break;
    symbols.splice(index,2,symbols[index]+symbols[index+1]);
  }
  return symbols;
}
const REGEX_META=new Set([".","*","+","?","^","$","{","}","(",")","|","[","]","\\","/"]);
function escapeRegex(s){let out="";for(const ch of s)out+=(REGEX_META.has(ch)?"\\":"")+ch;return out;}
const KNOWN_SPECIAL=["<|endoftext|>","<|im_start|>","<|im_end|>","<|object_ref_start|>","<|object_ref_end|>","<|box_start|>","<|box_end|>","<|quad_start|>","<|quad_end|>","<|vision_start|>","<|vision_end|>","<|vision_pad|>","<|image_pad|>","<|video_pad|>"];
export class Qwen3Tokenizer {
  constructor({tokens,merges=[],specialTokens={},addedTokens={},unknownTokenId=null}){
    if(!Array.isArray(tokens)||tokens.length===0)throw new TypeError("GGUF tokenizer tokens are required");
    this.tokens=tokens;this.tokenToId=new Map(tokens.map((t,i)=>[t,i]));
    this.ranks=new Map();
    for(let i=0;i<merges.length;i++){
      const item=merges[i];let a,b;
      if(Array.isArray(item)){[a,b]=item;}else{const at=item.indexOf(" ");if(at<0)continue;a=item.slice(0,at);b=item.slice(at+1);}
      if(typeof a==="string"&&typeof b==="string")this.ranks.set(pairKey(a,b),i);
    }
    this.specialTokens={...specialTokens};this.addedTokens={...addedTokens};
    this.specialToId=new Map(Object.entries(specialTokens));this.addedToId=new Map(Object.entries(addedTokens));
    this.matchToId=new Map([...this.addedToId,...this.specialToId]);
    this.specialPattern=this.matchToId.size?new RegExp([...this.matchToId.keys()].sort((a,b)=>b.length-a.length).map(escapeRegex).join("|"),"g"):null;
    this.unknownTokenId=unknownTokenId;
    this.eosTokenId=this.specialTokens["<|im_end|>"]??this.specialTokens["<|endoftext|>"]??this.tokenToId.get("<|im_end|>");
  }
  static fromGGUFMetadata(metadata){
    const tokens=metadata["tokenizer.ggml.tokens"],merges=metadata["tokenizer.ggml.merges"]||[];
    if(!Array.isArray(tokens)||!Array.isArray(merges))throw new Error("GGUF is missing Qwen tokenizer tokens or BPE merges");
    const types=metadata["tokenizer.ggml.token_type"]||[],specialTokens={},addedTokens={};
    for(let i=0;i<tokens.length;i++){
      if(types.length){if(types[i]===3)specialTokens[tokens[i]]=i;else if(types[i]===4)addedTokens[tokens[i]]=i;}
      else if(KNOWN_SPECIAL.includes(tokens[i]))specialTokens[tokens[i]]=i;
    }
    return new Qwen3Tokenizer({tokens,merges,specialTokens,addedTokens,unknownTokenId:metadata["tokenizer.ggml.unknown_token_id"]??null});
  }
  encode(text,{addSpecialTokens=false}={}){
    if(typeof text!=="string")throw new TypeError("tokenizer input must be a string");
    const ids=[];
    const encodePlain=part=>{
      PRETOKEN.lastIndex=0;let match;
      while((match=PRETOKEN.exec(part))!==null){
        const alphabet=toByteAlphabet(match[0]);
        for(const piece of mergeBpe([...alphabet],this.ranks)){
          const id=this.tokenToId.get(piece);
          if(id===undefined){if(this.unknownTokenId!==null)ids.push(this.unknownTokenId);else throw new Error("tokenizer vocabulary is missing BPE piece "+JSON.stringify(piece));}
          else ids.push(id);
        }
      }
    };
    if(this.specialPattern){
      let last=0,m;this.specialPattern.lastIndex=0;
      while((m=this.specialPattern.exec(text))!==null){
        if(m.index>last)encodePlain(text.slice(last,m.index));
        ids.push(this.matchToId.get(m[0]));last=m.index+m[0].length;
      }
      if(last<text.length)encodePlain(text.slice(last));
    }else encodePlain(text);
    if(addSpecialTokens&&this.specialTokens["<|begin_of_text|>"]!==undefined)ids.unshift(this.specialTokens["<|begin_of_text|>"]);
    return ids;
  }
  decode(ids,{skipSpecialTokens=false}={}){
    let bytes=[];
    const flush=()=>{const out=utf8Decoder.decode(new Uint8Array(bytes));bytes=[];return out;};
    let text="";
    for(const id of ids){
      if(!Number.isInteger(id)||id<0||id>=this.tokens.length)throw new RangeError("token id out of range: "+id);
      const token=this.tokens[id];
      if(this.specialToId.has(token)){
        text+=flush();
        if(!skipSpecialTokens)text+=token;
      }else if(this.addedToId.has(token)){text+=flush()+token;
      }else{
        for(const ch of token){const b=decoder.get(ch.codePointAt(0));if(b===undefined)throw new Error("cannot decode non-byte token "+JSON.stringify(token));bytes.push(b);}
      }
    }
    return text+flush();
  }
  createDecoder({skipSpecialTokens=false}={}){
    const streamDecoder=new TextDecoder("utf-8",{fatal:false});
    let closed=false;
    return {
      push:(id)=>{
        if(closed)throw new Error("token decoder is already closed");
        if(!Number.isInteger(id)||id<0||id>=this.tokens.length)throw new RangeError("token id out of range: "+id);
        const token=this.tokens[id];
        if(this.specialToId.has(token)){
          const prefix=streamDecoder.decode();
          return prefix+(skipSpecialTokens?"":token);
        }
        if(this.addedToId.has(token))return streamDecoder.decode()+token;
        const bytes=new Uint8Array([...token].map(ch=>{
          const byte=decoder.get(ch.codePointAt(0));
          if(byte===undefined)throw new Error("cannot decode non-byte token "+JSON.stringify(token));
          return byte;
        }));
        return streamDecoder.decode(bytes,{stream:true});
      },
      finish:()=>{
        if(closed)return "";
        closed=true;
        return streamDecoder.decode();
      }
    };
  }
}
export {toByteAlphabet,mergeBpe};