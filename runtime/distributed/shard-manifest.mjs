const POSITIVE = n => Number.isSafeInteger(n) && n > 0;
const SAFE_KEY = s => typeof s === "string" && s.length > 0 && !s.startsWith("/") && !s.split("/").includes("..");
export function validateShardManifest(m) {
  const errors=[];
  if(!m||typeof m!=="object") return ["manifest must be an object"];
  if(m.schemaVersion!==1) errors.push("schemaVersion must be 1");
  if(m.architecture!=="qwen3") errors.push("architecture must be qwen3");
  if(typeof m.modelId!=="string"||!m.modelId) errors.push("modelId is required");
  if(!Number.isSafeInteger(m.layerCount)||m.layerCount<=0) errors.push("layerCount must be positive");
  if(!Number.isSafeInteger(m.hiddenSize)||m.hiddenSize<=0) errors.push("hiddenSize must be positive");
  if(!Number.isSafeInteger(m.contextLength)||m.contextLength<=0) errors.push("contextLength must be positive");
  if(typeof m.bucketPrefix!=="string"||!SAFE_KEY(m.bucketPrefix)) errors.push("bucketPrefix is invalid");
  if(!Array.isArray(m.shards)||!m.shards.length) errors.push("shards must be non-empty");
  else {
    const ids=new Set(), covered=new Array(m.layerCount).fill(0);
    for(const [i,s] of m.shards.entries()){
      if(!Number.isSafeInteger(s.id)||s.id<0||ids.has(s.id)) errors.push("shard id is invalid or duplicated at "+i); ids.add(s.id);
      if(!Number.isSafeInteger(s.firstLayer)||!Number.isSafeInteger(s.lastLayerExclusive)||s.firstLayer<0||s.lastLayerExclusive<=s.firstLayer||s.lastLayerExclusive>m.layerCount) errors.push("invalid layer range in shard "+s.id);
      else for(let n=s.firstLayer;n<s.lastLayerExclusive;n++) covered[n]++;
      if(s.objectKey!==undefined&&!SAFE_KEY(s.objectKey)) errors.push("invalid objectKey in shard "+s.id);
      if(!POSITIVE(s.weightBytes)) errors.push("invalid weightBytes in shard "+s.id);
      if(!Array.isArray(s.tensors)||!s.tensors.length) errors.push("shard tensors must be a non-empty array in shard "+s.id);
      else {
        const names=new Set();
        for(const t of s.tensors){
          if(!t||typeof t.name!=="string"||!t.name||names.has(t.name)) errors.push("invalid or duplicate tensor name in shard "+s.id);
          else names.add(t.name);
          if((t.objectKey!==undefined&&!SAFE_KEY(t.objectKey))||(!SAFE_KEY(s.objectKey)&&!SAFE_KEY(t.objectKey))) errors.push("tensor has no valid R2 object key in shard "+s.id);
          if(!Number.isSafeInteger(t.offset)||t.offset<0||!POSITIVE(t.byteLength)) errors.push("invalid tensor byte range in shard "+s.id);
          if(!Array.isArray(t.shape)||!t.shape.length||!t.shape.every(POSITIVE)) errors.push("invalid tensor shape in shard "+s.id);
          if(!["Q4_K","Q6_K","F16","F32","BF16"].includes(t.dtype)) errors.push("unsupported tensor dtype in shard "+s.id+": "+t.dtype);
        }
      }
    }
    if(covered.some(n=>n!==1)) errors.push("layer ranges must cover every layer exactly once");
  }
  return errors;
}
export function assertShardManifest(m){
  const errors=validateShardManifest(m);
  if(errors.length) throw new TypeError("Invalid distributed shard manifest: "+errors.join("; "));
  return structuredClone(m);
}
export function getShardDescriptor(manifest,shardId){
  const m=assertShardManifest(manifest),s=m.shards.find(x=>x.id===shardId);
  if(!s) throw new RangeError("unknown shard id: "+shardId);
  return s;
}
export function planQwen3LayerShards({layerTensorBytes, maxWeightBytes, runtimeReserveBytes=48*1024*1024, memoryLimitBytes=128*1024*1024, maxLayersPerShard=4}){
  if(!Array.isArray(layerTensorBytes)||!layerTensorBytes.length||!layerTensorBytes.every(POSITIVE)) throw new TypeError("layerTensorBytes must contain positive byte counts");
  if(!POSITIVE(maxWeightBytes)||!POSITIVE(memoryLimitBytes)||!Number.isSafeInteger(runtimeReserveBytes)||runtimeReserveBytes<0||!POSITIVE(maxLayersPerShard)) throw new RangeError("invalid shard memory budget");
  const budget=Math.min(maxWeightBytes,memoryLimitBytes-runtimeReserveBytes);
  if(budget<=0) throw new RangeError("no memory remains for weights after runtime reserve");
  const shards=[];let first=0,bytes=0;
  for(let i=0;i<layerTensorBytes.length;i++){
    if(layerTensorBytes[i]>budget) throw new Error("layer "+i+" alone exceeds the shard weight budget; tensor parallelism is required");
    if(bytes+layerTensorBytes[i]>budget||i-first>=maxLayersPerShard){shards.push({id:shards.length,firstLayer:first,lastLayerExclusive:i,weightBytes:bytes});first=i;bytes=0;}
    bytes+=layerTensorBytes[i];
  }
  shards.push({id:shards.length,firstLayer:first,lastLayerExclusive:layerTensorBytes.length,weightBytes:bytes});
  return {budgetBytes:budget,shards};
}
