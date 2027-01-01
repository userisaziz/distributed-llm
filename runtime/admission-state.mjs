export function pruneLeases(leases, now = Date.now()) {
  const active = {};
  for (const [id, expiresAt] of Object.entries(leases || {})) if (Number.isSafeInteger(expiresAt) && expiresAt > now) active[id] = expiresAt;
  return active;
}
export function tryAcquireLease(leases, { leaseId, now = Date.now(), ttlMs = 30_000, maxActive = 1 }) {
  if (!leaseId || !Number.isSafeInteger(ttlMs) || ttlMs < 1000 || ttlMs > 120_000 || !Number.isSafeInteger(maxActive) || maxActive < 1) throw new RangeError("invalid lease request");
  const active = pruneLeases(leases, now);
  if (Object.keys(active).length >= maxActive) return { ok: false, active, retryAfterMs: Math.max(1000, Math.min(...Object.values(active).map(t => t - now))) };
  active[leaseId] = now + ttlMs;
  return { ok: true, active, expiresAt: active[leaseId] };
}
export function releaseLease(leases, leaseId, now = Date.now()) {
  const active = pruneLeases(leases, now); delete active[leaseId]; return active;
}
