import { DurableObject } from "cloudflare:workers";
import kernel from "./m.wasm";
import kernel2 from "./n.wasm";
import { f16 } from "./half.mjs";
function rms(x, w) {
  let s = 0;
  for (let i = 0; i < x.length; i++) s += x[i] * x[i];
  const k = 1 / Math.sqrt(s / x.length + 1e-5), out = new Float32Array(x.length);
  for (let i = 0; i < x.length; i++) out[i] = x[i] * k * w[i];
  return out;
}
function rope(x, pos) {
  for (let h = 0; h < x.length; h += 64) for (let i = 0; i < 32; i++) {
    const t = pos * Math.pow(1000000, -i / 32), c = Math.cos(t), s = Math.sin(t), a = x[h + i], b = x[h + 32 + i];
    x[h + i] = a * c - b * s;
    x[h + 32 + i] = b * c + a * s;
  }
}
const MAXPOS = 768;
export class Shard extends DurableObject {
  load() {
    this.p ||= this.init().catch((e) => { this.p = null; throw e; });
    return this.p;
  }
  async init() {
    const A = this.env.ROLE === "A";
    const root = "lfm2.5-230m/v1/";
    const manifestObject = await this.env.WEIGHTS.get(root + "manifest.json");
    if (!manifestObject) throw new Error("prepared weights manifest missing");
    const manifest = await manifestObject.json();
    if (manifest.schema !== 1 || manifest.model !== "LFM2.5-230M-QAD-Q4_0") throw new Error("unsupported prepared weights manifest");
    const shard = manifest.shards[A ? "a" : "b"];
    if (!shard || !Array.isArray(shard.groups)) throw new Error("prepared shard manifest missing");
    const stored = await this.env.WEIGHTS.head(shard.key);
    if (!stored || stored.size !== shard.size || stored.customMetadata?.sha256 !== shard.sha256) throw new Error("prepared shard size/checksum metadata mismatch");
    const e = new WebAssembly.Instance(kernel).exports;
    const base = e.memory.buffer.byteLength;
    let top = base;
    const alloc = (n) => { const at = top; top += Math.ceil(n / 16) * 16; return at; };
    for (const g of shard.groups) g.at = alloc(g.length);
    const embAt = A ? alloc(shard.embedding.length) : 0;
    const X = alloc(2560 * 4), Q = alloc(2560), S = alloc(640), Y = alloc(65536 * 4), T = alloc(8192);
    e.memory.grow(Math.ceil(Math.max(0, top - base) / 65536));
    const u = new Uint8Array(e.memory.buffer);
    const k = new WebAssembly.Instance(kernel2, { env: { memory: e.memory } }).exports;
    const t = {};
    const copyRange = async (key, offset, length, dest) => {
      const obj = await this.env.WEIGHTS.get(key, { range: { offset, length } });
      if (!obj) throw new Error("prepared weight object missing: " + key);
      const reader = obj.body.getReader();
      let pos = 0;
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        if (pos + value.length > length) throw new Error("oversized prepared weight range");
        u.set(value, dest + pos); pos += value.length;
      }
      if (pos !== length) throw new Error("short prepared weight range: " + key);
    };
    for (const g of shard.groups) {
      await copyRange(shard.key, g.offset, g.length, g.at);
      for (const x of g.tensors) {
        const at = g.at + x.offset;
        if (x.kind === "q4") t[x.name] = { ptr: at, cols: x.cols, rows: x.rows };
        else if (x.kind === "f32") t[x.name] = new Float32Array(e.memory.buffer.slice(at, at + x.length));
        else throw new Error("unknown prepared tensor kind: " + x.kind);
      }
    }
    if (A) {
      await copyRange(shard.key, shard.embedding.offset, shard.embedding.length, embAt);
      t.output = { ptr: embAt, cols: shard.embedding.cols, rows: shard.embedding.rows };
      const tok = await this.env.WEIGHTS.get(root + "tokenizer.json");
      if (!tok) throw new Error("prepared tokenizer missing");
      this.tokens = (await tok.json()).tokens;
    }
    this.k = k; this.e = e; this.u = u; this.t = t; this.a = { X, Q, S, Y, T }; this.lo = A ? 0 : 4; this.hi = A ? 4 : 14; this.embAt = embAt;
    this.reset();
  }
  reset() { this.conv = {}; this.kv = {}; }
  mv(m, x) {
    const { X, Q, S, Y, T } = this.a, buf = this.e.memory.buffer;
    new Float32Array(buf, X, m.cols).set(x);
    // Clear reusable WASM scratch regions so cold and warm matvecs are deterministic.
    new Uint8Array(buf, Q, 2560).fill(0);
    new Uint8Array(buf, S, 640).fill(0);
    new Uint8Array(buf, T, 8192).fill(0);
    new Float32Array(buf, Y, m.rows).fill(0);
    this.e.quant(X, Q, S, m.cols);
    this.k.matvec(m.ptr, Q, S, Y, m.rows, m.cols);
    return new Float32Array(buf, Y, m.rows).slice();
  }
  layers(h, pos) {
    for (let il = this.lo; il < this.hi; il++) {
      const w = (n) => this.t["blk." + il + "." + n + ".weight"];
      const n = rms(h, w("attn_norm"));
      let o;
      if (w("shortconv.in_proj")) {
        const bcx = this.mv(w("shortconv.in_proj"), n), k = w("shortconv.conv");
        const st = (this.conv[il] ||= [new Float32Array(1024), new Float32Array(1024)]);
        const bx = new Float32Array(1024), m = new Float32Array(1024);
        for (let i = 0; i < 1024; i++) {
          bx[i] = bcx[i] * bcx[2048 + i];
          m[i] = bcx[1024 + i] * (k[3 * i] * st[0][i] + k[3 * i + 1] * st[1][i] + k[3 * i + 2] * bx[i]);
        }
        this.conv[il] = [st[1], bx];
        o = this.mv(w("shortconv.out_proj"), m);
      } else {
        const q = this.mv(w("attn_q"), n), k = this.mv(w("attn_k"), n), v = this.mv(w("attn_v"), n);
        const qw = w("attn_q_norm"), kw = w("attn_k_norm");
        for (let i = 0; i < 1024; i += 64) q.set(rms(q.subarray(i, i + 64), qw), i);
        for (let i = 0; i < 512; i += 64) k.set(rms(k.subarray(i, i + 64), kw), i);
        rope(q, pos); rope(k, pos);
        const c = (this.kv[il] ||= { k: new Float32Array(MAXPOS * 512), v: new Float32Array(MAXPOS * 512) });
        c.k.set(k, pos * 512); c.v.set(v, pos * 512);
        const out = new Float32Array(1024), p = new Float32Array(pos + 1);
        for (let hd = 0; hd < 16; hd++) {
          const kvh = (hd >> 1) * 64;
          let max = -Infinity, sum = 0;
          for (let s = 0; s <= pos; s++) {
            let d = 0;
            for (let j = 0; j < 64; j++) d += q[hd * 64 + j] * c.k[s * 512 + kvh + j];
            p[s] = d / 8; if (p[s] > max) max = p[s];
          }
          for (let s = 0; s <= pos; s++) { p[s] = Math.exp(p[s] - max); sum += p[s]; }
          for (let s = 0; s <= pos; s++) { const a = p[s] / sum; for (let j = 0; j < 64; j++) out[hd * 64 + j] += a * c.v[s * 512 + kvh + j]; }
        }
        o = this.mv(w("attn_output"), out);
      }
      for (let i = 0; i < 1024; i++) h[i] += o[i];
      const f = rms(h, w("ffn_norm"));
      const g = this.mv(w("ffn_gate"), f), up = this.mv(w("ffn_up"), f);
      for (let i = 0; i < g.length; i++) g[i] = (g[i] / (1 + Math.exp(-g[i]))) * up[i];
      const down = this.mv(w("ffn_down"), g);
      for (let i = 0; i < 1024; i++) h[i] += down[i];
    }
    return h;
  }
  async run(h, pos) {
    await this.load();
    if (pos === 0) this.reset();
    if (this.env.DEBUG_STATE_LOGS === "enabled") {
      this.instanceId ||= crypto.randomUUID();
      console.log("B_RUN_STATE", { instanceId: this.instanceId, doId: this.ctx?.id?.toString?.() || "unknown", pos, kvLayers: Object.keys(this.kv || {}).length, convLayers: Object.keys(this.conv || {}).length });
    }
    const out = this.layers(h, pos);
    const keepAliveMs = Number(this.env.KEEPALIVE_MS || 0);
    if (keepAliveMs > 0 && this.ctx?.waitUntil) this.ctx.waitUntil(new Promise(resolve => setTimeout(resolve, keepAliveMs)));
    if (this.env.DEBUG_STATE_LOGS === "enabled") console.log("B_RUN_DONE", { instanceId: this.instanceId, doId: this.ctx?.id?.toString?.() || "unknown", pos, kvLayers: Object.keys(this.kv || {}).length, convLayers: Object.keys(this.conv || {}).length });
    return out;
  }
  embed(id) {
    const h = new Float32Array(1024), dv = new DataView(this.e.memory.buffer);
    for (let b = 0; b < 32; b++) {
      const r = id & 3, o = this.embAt + (id >> 2) * 2304 + b * 72, d = f16(dv.getUint16(o + 2 * r, true));
      for (let j = 0; j < 16; j++) { const x = this.u[o + 8 + 16 * r + j]; h[b * 32 + j] = d * ((x & 15) - 8); h[b * 32 + 16 + j] = d * ((x >> 4) - 8); }
    }
    return h;
  }
  async prefillBuf(buf, n, first) {
    await this.load();
    if (first === 0) this.reset();
    if (this.env.DEBUG_STATE_LOGS === "enabled") {
      this.instanceId ||= crypto.randomUUID();
      console.log("B_PREFILL_START", { instanceId: this.instanceId, doId: this.ctx?.id?.toString?.() || "unknown", first, n });
    }
    let h = null;
    for (let i = 0; i < n; i++) h = this.layers(new Float32Array(buf, i * 4096, 1024), first + i);
    if (this.env.DEBUG_STATE_LOGS === "enabled") console.log("B_PREFILL_DONE", { instanceId: this.instanceId, doId: this.ctx?.id?.toString?.() || "unknown", first, n, kvLayers: Object.keys(this.kv || {}).length, convLayers: Object.keys(this.conv || {}).length });
    const keepAliveMs = Number(this.env.KEEPALIVE_MS || 0);
    if (keepAliveMs > 0 && this.ctx?.waitUntil) this.ctx.waitUntil(new Promise(resolve => setTimeout(resolve, keepAliveMs)));
    return h.slice();
  }
  async promptBatch(ids, region = "weur", session = null) {
    const bName = session === null ? "lfm-b-" + region : "lfm-b-" + region + "-" + session;
    const b = this.env.B.get(this.env.B.idFromName(bName), { locationHint: region });
    this.reset();
    // Preserve the original 64-token RPC chunking while keeping a stable B DO per region/session.
    let last = null;
    for (let at = 0; at < ids.length; at += 64) {
      const n = Math.min(64, ids.length - at);
      const buf = new ArrayBuffer(n * 4096), view = new Float32Array(buf);
      for (let i = 0; i < n; i++) view.set(this.layers(this.embed(ids[at + i]), at + i), i * 1024);
      last = await b.prefillBuf(buf, n, at);
    }
    return last;
  }
  async step(id, pos, wantLogits, region = "weur", session = null) {
    if (pos === 0) this.reset();
    if (this.env.DEBUG_STATE_LOGS === "enabled") {
      this.instanceId ||= crypto.randomUUID();
      console.log("A_STEP_STATE", { instanceId: this.instanceId, doId: this.ctx?.id?.toString?.() || "unknown", pos, region, session, kvLayers: Object.keys(this.kv || {}).length, convLayers: Object.keys(this.conv || {}).length });
    }
    let h = this.layers(this.embed(id), pos);
    const bName = session === null ? "lfm-b-" + region : "lfm-b-" + region + "-" + session;
    const b = this.env.B.get(this.env.B.idFromName(bName), { locationHint: region });
    h = await b.run(h, pos);
    if (!wantLogits) return null;
    const logits = this.head(h);
    if (this.env.DEBUG_STATE_LOGS === "enabled") console.log("A_STEP_DONE", { instanceId: this.instanceId, doId: this.ctx?.id?.toString?.() || "unknown", pos, region, session });
    return logits;
  }
  head(h) {
    return this.mv(this.t.output, rms(h, this.t["token_embd_norm.weight"]));
  }
  async fetch(request) {
    const { ids, max, region: requestedRegion, session: requestedSession } = await request.json();
    const region = requestedRegion === "apac" ? "apac" : "weur";
    const session = requestedRegion ? (requestedSession || ids.length) : null;
    if (new URL(request.url).pathname === "/debug/logits") {
      if (this.env.DEBUG_LOGITS !== "enabled") return new Response("Not found", { status: 404 });
      if (this.busy && Date.now() - this.busy < 30000) return new Response("Busy", { status: 503 });
      this.busy = Date.now();
      try {
        await this.load();
        const logits = this.head(await this.promptBatch(ids, region, session));
        const seen = new Set(ids);
        let firstToken = 0, bestScore = -Infinity;
        for (let i = 0; i < logits.length; i++) {
          let score = logits[i];
          if (seen.has(i)) score = score > 0 ? score / 1.05 : score * 1.05;
          if (score > bestScore) { bestScore = score; firstToken = i; }
        }
        const decodeLogits = await this.step(firstToken, ids.length, true, region, session);
        this.busy = 0;
        return Response.json({ logits: Array.from(logits), first_token: firstToken, decode_logits: Array.from(decodeLogits) });
      } catch (e) {
        this.busy = 0;
        return new Response("Logits diagnostic failed: " + e.message + "\n" + (e.stack || ""), { status: 500 });
      }
    }
    if (this.busy && Date.now() - this.busy < 30000) return new Response("Busy with another reply, try again shortly.", { status: 503 });
    this.busy = Date.now();
    this.instanceId ||= crypto.randomUUID();
    let releaseA = null, releasedA = false;
    const aLease = new Promise(resolve => { releaseA = resolve; });
    if (this.ctx?.waitUntil) this.ctx.waitUntil(aLease);
    const finishA = () => { if (!releasedA) { releasedA = true; releaseA?.(); } };
    if (this.env.DEBUG_STATE_LOGS === "enabled") console.log("A_FETCH_START", { instanceId: this.instanceId, doId: this.ctx?.id?.toString?.() || "unknown", region, session, inputTokens: ids.length });
    const enc = new TextEncoder(), dec = new TextDecoder();
    const chars = [], bytes = new Map();
    let extra = 0;
    for (let b = 0; b < 256; b++) { const ok = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174; bytes.set(String.fromCharCode(ok ? b : 256 + extra++), b); }
    const seen = new Set(ids);
    let pos = 0, made = 0, logits = null, started = 0;
    const stream = new ReadableStream({
      pull: async (c) => {
        try {
          if (!logits) {
            await this.load();
            logits = this.head(await this.promptBatch(ids, region, session));
            pos = ids.length;
            started = Date.now();
          }
          let best = 0, score = -Infinity;
          for (let i = 0; i < logits.length; i++) {
            let v = logits[i];
            if (seen.has(i)) v = v > 0 ? v / 1.05 : v * 1.05;
            if (v > score) { score = v; best = i; }
          }
          const piece = this.tokens[best];
          const stop = piece === "<|im_end|>" || piece === "<|endoftext|>";
          if (!stop) {
            seen.add(best); made++;
            c.enqueue(enc.encode(dec.decode(new Uint8Array(Array.from(piece, (ch) => bytes.get(ch) ?? 63)), { stream: true })));
          }
          if (stop || made >= max || pos >= MAXPOS) {
            const secs = (Date.now() - started) / 1000;
            c.enqueue(enc.encode("\n[" + made + " tokens" + (secs > 0 ? ", " + (made / secs).toFixed(1) + " tok/s" : "") + "]"));
              this.busy = 0; finishA();
              if (this.env.DEBUG_STATE_LOGS === "enabled") console.log("A_FETCH_DONE", { instanceId: this.instanceId, doId: this.ctx?.id?.toString?.() || "unknown", region, session, made });
              c.close(); return;
          }
          this.busy = Date.now();
          logits = await this.step(best, pos++, true, region, session);
        } catch (e) {
          console.error("generation stream failed", e, { made, pos, max, region, session });
          this.busy = 0; finishA();
          if (this.env.DEBUG_STATE_LOGS === "enabled") console.log("A_FETCH_ERROR", { instanceId: this.instanceId, doId: this.ctx?.id?.toString?.() || "unknown", region, session, made, pos, error: e.message });
          c.enqueue(enc.encode("\nError: " + e.message)); c.close();
        }
      },
      cancel: () => { this.busy = 0; finishA(); },
    });
    return new Response(stream, { headers: { "content-type": "text/plain; charset=utf-8" } });
  }
}
export default { fetch() { return new Response("", { status: 404 }); } };
