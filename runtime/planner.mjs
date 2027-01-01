export function estimateKvBytes({ layers, kvHeads, headDim, contextTokens, bytesPerElement = 2 }) {
  for ( (const [k, v] of Object.entries({ layers, kvHeads, headDim, contextTokens, bytesPerElement })) {
    if (!Number.isSafeInteger(v) || v <= 0) throw new RangeError(k + " must be a positive integer");
  }
  return layers * 2 * kvHeads * headDim * contextTokens * bytesPerElement;
}
export function planCapacity({ isolateBytes = 128 * 1024 * 1024, shardWeightBytes, runtimeReserveBytes = 16 * 1024 * 1024, perSessionKvBytes, perSessionScratchBytes = 0, maxSessions = 100 }) {
  const values = { isolateBytes, shardWeightBytes, runtimeReserveBytes, perSessionKvBytes, perSessionScratchBytes, maxSessions };
  for (const [k, v] of Object.entries(values)) if (!Number.isSafeInteger(v) || v < 0) throw new RangeError(k + " must be a non-negative safe integer");
  if (!perSessionKvBytes) throw new RangeError("perSessionKvBytes must be positive");
  const available = isolateBytes - shardWeightBytes - runtimeReserveBytes, perSession = perSessionKvBytes + perSessionScratchBytes;
  return { availableBytes: Math.max(0, available), bytesPerSession: perSession, maxResidentSessions: Math.max(0, Math.min(maxSessions, Math.floor(Math.max(0, available) / perSession))) };
}
export function planLayerShards({ layers, shardCount, layerBytes, maxShardBytes }) {
  if (![layers, shardCount, layerBytes, maxShardBytes].every(Number.isSafeInteger) || layers <= 0 || shardCount <= 0 || layerBytes <= 0 || maxShardBytes <= 0) throw new RangeError("invalid layer planning input");
  const totalBytes = layers * layerBytes, count = Math.max(shardCount, Math.ceil(totalBytes / maxShardBytes));
  if (count > layers) throw new Error("cannot fit model: required shard count exceeds layer count; tensor parallelism or external memory is required");
  const shards = Array.from({ length: count }, (_, id) => ({ id, firstLayer: Math.floor(id * layers / count), lastLayerExclusive: Math.floor((id + 1) * layers / count), estimatedBytes: 0 }));
  for (const s of shards) s.estimatedBytes = (s.lastLayerExclusive - s.firstLayer) * layerBytes;
  if (shards.some(s => s.estimatedBytes > maxShardBytes)) throw new Error("planner produced an over-budget shard");
  return { totalBytes, shardCount: count, shards };
}
