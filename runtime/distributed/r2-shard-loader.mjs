import { assertShardManifest, getShardDescriptor } from "./shard-manifest.mjs";
const decoder=new TextDecoder();
function asBytes(value){return value instanceof Uint8Array?value:new Uint8Array(value);}
export async function loadAssignedShard({bucket,manifest,shardId,verify=true}){
  if(!bucket||typeof bucket.get!=="function") throw new TypeError("R2 bucket binding is required");
  const m=assertShardManifest(manifest),shard=getShardDescriptor(m,shardId);
  const object=await bucket.get(shard.objectKey);
  if(!object) throw new Error("assigned shard object is missing: "+shard.objectKey);
  if(object.size!==shard.weightBytes) throw new Error("assigned shard byte length does not match manifest");
  const bytes=asBytes(await object.arrayBuffer());
  if(verify&&shard.sha256){
    const digest=await crypto.subtle.digest("SHA-256",bytes);
    const actual=[...new Uint8Array(digest)].map(x=>x.toString(16).padStart(2,"0")).join("");
    if(actual!==shard.sha256) throw new Error("assigned shard SHA-256 mismatch");
  }
  const tensors=Object.create(null);
  for(const t of shard.tensors){
    const end=t.offset+t.byteLength;
    if(end>bytes.length) throw new RangeError("tensor range exceeds shard object: "+t.name);
    tensors[t.name]={dtype:t.dtype,shape:t.shape,bytes:bytes.subarray(t.offset,end)};
  }
  return {modelId:m.modelId,shardId,firstLayer:shard.firstLayer,lastLayerExclusive:shard.lastLayerExclusive,tensors,weightBytes:bytes.byteLength};
}
export async function readJsonObject(bucket,key){
  if(!bucket||typeof bucket.get!=="function") throw new TypeError("R2 bucket binding is required");
  const obj=await bucket.get(key);if(!obj)throw new Error("R2 object not found: "+key);
  return JSON.parse(decoder.decode(await obj.arrayBuffer()));
}
