import { assertShardManifest, getShardDescriptor } from "./shard-manifest.mjs";
const decoder=new TextDecoder();
function asBytes(value){return value instanceof Uint8Array?value:new Uint8Array(value);}
async function fetchObject(bucket,key,expectedBytes){
  const object=await bucket.get(key);if(!object)throw new Error("R2 tensor object is missing: "+key);
  if(expectedBytes!==undefined&&object.size!==expectedBytes)throw new Error("R2 tensor byte length mismatch: "+key);
  return asBytes(await object.arrayBuffer());
}
async function verify(bytes,sha256,key){
  if(!sha256)return;
  const digest=await crypto.subtle.digest("SHA-256",bytes);
  const actual=[...new Uint8Array(digest)].map(x=>x.toString(16).padStart(2,"0")).join("");
  if(actual!==sha256)throw new Error("R2 SHA-256 mismatch: "+key);
}
export async function loadAssignedShard({bucket,manifest,shardId,verify:check=true}){
  if(!bucket||typeof bucket.get!=="function")throw new TypeError("R2 bucket binding is required");
  const m=assertShardManifest(manifest),shard=getShardDescriptor(m,shardId),tensors=Object.create(null);
  const perTensor=shard.tensors.every(t=>typeof t.objectKey==="string");
  if(perTensor){
    let total=0;
    for(const t of shard.tensors){
      const bytes=await fetchObject(bucket,t.objectKey,t.byteLength);
      if(check)await verify(bytes,t.sha256,t.objectKey);
      tensors[t.name]={dtype:t.dtype,shape:t.shape,bytes};total+=bytes.byteLength;
    }
    if(total!==shard.weightBytes)throw new Error("sum of tensor objects differs from shard weightBytes");
    return {modelId:m.modelId,shardId,firstLayer:shard.firstLayer,lastLayerExclusive:shard.lastLayerExclusive,tensors,weightBytes:total};
  }
  const bytes=await fetchObject(bucket,shard.objectKey,shard.weightBytes);
  if(check)await verify(bytes,shard.sha256,shard.objectKey);
  for(const t of shard.tensors){
    const end=t.offset+t.byteLength;if(end>bytes.length)throw new RangeError("tensor range exceeds shard object: "+t.name);
    tensors[t.name]={dtype:t.dtype,shape:t.shape,bytes:bytes.subarray(t.offset,end)};
  }
  return {modelId:m.modelId,shardId,firstLayer:shard.firstLayer,lastLayerExclusive:shard.lastLayerExclusive,tensors,weightBytes:bytes.byteLength};
}
export async function readJsonObject(bucket,key){
  if(!bucket||typeof bucket.get!=="function")throw new TypeError("R2 bucket binding is required");
  const obj=await bucket.get(key);if(!obj)throw new Error("R2 object not found: "+key);
  return JSON.parse(decoder.decode(await obj.arrayBuffer()));
}

/**
 * Load exactly one transformer layer from R2. This keeps the resident weight
 * set bounded to a single layer instead of the complete multi-layer shard.
 */
export async function loadAssignedLayer({bucket,manifest,shardId,layer,verify:check=true}) {
  const m=assertShardManifest(manifest), shard=getShardDescriptor(m,shardId);
  if(!Number.isSafeInteger(layer)||layer<shard.firstLayer||layer>=shard.lastLayerExclusive) {
    throw new RangeError("layer is outside the assigned shard");
  }
  const prefix="blk."+layer+".";
  const selected=shard.tensors.filter(t=>t.name.startsWith(prefix));
  if(!selected.length) throw new Error("manifest has no tensors for layer "+layer);
  const tensors=Object.create(null);
  if(selected.every(t=>typeof t.objectKey==="string")) {
    // Tensor objects are independent R2 keys. Fetch them concurrently so the
    // per-layer cold load pays one network round-trip rather than eleven.
    const loaded=await Promise.all(selected.map(async t=>{
      const bytes=await fetchObject(bucket,t.objectKey,t.byteLength);
      if(check) await verify(bytes,t.sha256,t.objectKey);
      return [t.name,{dtype:t.dtype,shape:t.shape,bytes}];
    }));
    let total=0;
    for(const [name,tensor] of loaded){tensors[name]=tensor;total+=tensor.bytes.byteLength;}
    return {modelId:m.modelId,shardId,firstLayer:layer,lastLayerExclusive:layer+1,tensors,weightBytes:total};
  }
  const object=await bucket.get(shard.objectKey);
  if(!object) throw new Error("R2 tensor object is missing: "+shard.objectKey);
  const bytes=asBytes(await object.arrayBuffer());
  if(check) await verify(bytes,shard.sha256,shard.objectKey);
  for(const t of selected) {
    const end=t.offset+t.byteLength;
    if(end>bytes.length) throw new RangeError("tensor range exceeds shard object: "+t.name);
    tensors[t.name]={dtype:t.dtype,shape:t.shape,bytes:bytes.subarray(t.offset,end)};
  }
  return {modelId:m.modelId,shardId,firstLayer:layer,lastLayerExclusive:layer+1,tensors,weightBytes:selected.reduce((n,t)=>n+t.byteLength,0)};
}
