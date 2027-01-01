import { assertManifest } from "../model-manifest.mjs";
import { Qwen3Decoder } from "./qwen3-decoder.mjs";

const factories=new Map([["qwen3", options=>new Qwen3Decoder(options)]]);
export function listExecutableArchitectures(){return [...factories.keys()].sort();}
export function createDecoder(options){
  const manifest=assertManifest(options?.manifest);
  const factory=factories.get(manifest.architecture);
  if(!factory)throw new Error("architecture has a plan adapter but no executable engine yet: "+manifest.architecture);
  return factory({...options,manifest});
}
