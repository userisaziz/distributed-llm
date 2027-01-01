import { DurableObject } from "cloudflare:workers";
import { pruneLeases, tryAcquireLease, releaseLease } from "../../runtime/admission-state.mjs";

export class ModelAdmission extends DurableObject {
  async #scheduleAlarm() {
    const now = Date.now(), stored = await this.ctx.storage.get("leases") || {}, active = pruneLeases(stored, now);
    if (Object.keys(active).length !== Object.keys(stored).length) await this.ctx.storage.put("leases", active);
    const expiries = Object.values(active);
    if (expiries.length) await this.ctx.storage.setAlarm(Math.min(...expiries));
    else await this.ctx.storage.deleteAlarm();
  }
  async fetch(request) {
    if (!this.env.ADMISSION_TOKEN || request.headers.get("authorization") !== "Bearer " + this.env.ADMISSION_TOKEN) return new Response("unauthorized", { status: 401 });
    const url = new URL(request.url), now = Date.now();
    if (url.pathname === "/stats" && request.method === "GET") {
      await this.#scheduleAlarm();
      const state = await this.ctx.storage.get("leases") || {};
      return Response.json({ active: Object.keys(state).length, maxActive: Number(this.env.MAX_ACTIVE_GENERATIONS || 1) });
    }
    if (url.pathname === "/acquire" && request.method === "POST") {
      const body = await request.json().catch(() => ({})), leaseId = crypto.randomUUID();
      const maxActive = Number(this.env.MAX_ACTIVE_GENERATIONS || 1), ttlMs = Number(body.ttlMs || 30_000);
      const result = await this.ctx.storage.transaction(async tx => {
        const leases = await tx.get("leases") || {};
        const next = tryAcquireLease(leases, { leaseId, now, ttlMs, maxActive });
        await tx.put("leases", next.active);
        return next;
      });
      await this.#scheduleAlarm();
      if (!result.ok) return Response.json({ error: "model is at capacity", retryAfterMs: result.retryAfterMs }, { status: 429, headers: { "retry-after": String(Math.ceil(result.retryAfterMs / 1000)) } });
      return Response.json({ leaseId, expiresAt: result.expiresAt });
    }
    if (url.pathname === "/release" && request.method === "POST") {
      const body = await request.json().catch(() => ({}));
      if (typeof body.leaseId !== "string") return Response.json({ error: "leaseId required" }, { status: 400 });
      await this.ctx.storage.transaction(async tx => { const leases = await tx.get("leases") || {}; await tx.put("leases", releaseLease(leases, body.leaseId)); });
      await this.#scheduleAlarm();
      return Response.json({ released: true });
    }
    if (url.pathname === "/renew" && request.method === "POST") {
      const body = await request.json().catch(() => ({}));
      if (typeof body.leaseId !== "string") return Response.json({ error: "leaseId required" }, { status: 400 });
      const ttlMs = Number(body.ttlMs || 30_000);
      const result = await this.ctx.storage.transaction(async tx => {
        const leases = pruneLeases(await tx.get("leases") || {}, now);
        if (!leases[body.leaseId]) return null;
        leases[body.leaseId] = now + Math.min(120_000, Math.max(1000, ttlMs)); await tx.put("leases", leases); return leases[body.leaseId];
      });
      await this.#scheduleAlarm();
      return result ? Response.json({ expiresAt: result }) : Response.json({ error: "lease expired" }, { status: 404 });
    }
    return new Response("not found", { status: 404 });
  }
  async alarm() { await this.#scheduleAlarm(); }
}
