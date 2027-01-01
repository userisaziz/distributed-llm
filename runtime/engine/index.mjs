import { assertManifest } from "../model-manifest.mjs";
import { Qwen3Decoder } from "./qwen3-decoder.mjs";
import { decodeSafeTensors } from "../formats/safetensors-decode.mjs";

const factories=new Map([["qwen3", options=>new Qwen3Decoder(options)]]);
export function listExecutableArchitectures(){return [...factories.keys()].sort();}
export function createDecoder(options){
  const manifest=assertManifest(options?.manifest);
  const factory=factories.get(manifest.architecture);
  if(!factory)throw new Error("architecture has a plan adapter but no executable engine yet: "+manifest.architecture);
  return factory({...options,manifest});
}

export function loadDecoderFromSafeTensors({manifest,files,maxContext}){
  if(!Array.isArray(files)||!files.length)throw new TypeError("one or more SafeTensors files are required");
  const tensors=Object.create(null);
  for(const file of files){
    const decoded=decodeSafeTensors(file);
    for(const [name,value] of Object.entries(decoded.tensors)){
      if(Object.hasOwn(tensors,name))throw new Error("duplicate tensor across SafeTensors shards: "+name);
      tensors[name]=value;
    }
  }
  return createDecoder({manifest,tensors,maxContext});
}
