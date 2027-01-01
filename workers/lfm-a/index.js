import { DurableObject } from "cloudflare:workers";
import kernel from "./m.wasm";
import kernel2 from "./n.wasm";
const URL_ = "https://huggingface.co/LiquidAI/LFM2.5-230M-GGUF/resolve/main/LFM2.5-230M-QAD-Q4_0.gguf";
async function range(a, b) {
  const r = await fetch(URL_, { headers: { Range: "bytes=" + a + "-" + b } });
  if (r.status !== 206) throw new Error("download status " + r.status);
  return r;
}
function parse(buf, wantTokens) {
  const v = new DataView(buf), td = new TextDecoder();
  let p = 0, align = 32, tokens = null;
  const u32 = () => { const x = v.getUint32(p, true); p += 4; return x; };
  const u64 = () => { const x = Number(v.getBigUint64(p, true)); p += 8; return x; };
  const str = () => { const n = u64(); const s = td.decode(new Uint8Array(buf, p, n)); p += n; return s; };
  const size = { 0:1, 1:1, 2:2, 3:2, 4:4, 5:4, 6:4, 7:1, 10:8, 11:8, 12:8 };
  const skip = (t) => {
    if (t === 8) { const n = u64(); p += n; }
    else if (t === 9) { const it = u32(), n = u64(); if (it === 8) { for (let i = 0; i < n; i++) skip(8); } else p += size[it] * n; }
    else p += size[t];
  };
  u32(); u32(); const nt = u64(), nk = u64();
  for (let i = 0; i < nk; i++) {
    const k = str(), t = u32();
    if (k === "general.alignment") align = v.getUint32(p, true);
    if (wantTokens && k === "tokenizer.ggml.tokens") { u32(); const n = u64(); tokens = Array.from({ length: n }, str); }
    else skip(t);
  }
  const tensors = [];
  for (let i = 0; i < nt; i++) {
    const name = str(), nd = u32(), dims = [];
    for (let d = 0; d < nd; d++) dims.push(u64());
    const type = u32(), offset = u64();
    tensors.push({ name, dims, type, offset });
  }
  return { tensors, tokens, dataStart: Math.ceil(p / align) * align };
}
const f16 = (h) => { const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, m = h & 1023; return e ? s * 2 ** (e - 15) * (1 + m / 1024) : s * m * 2 ** -24; };
const fb = new Float32Array(1), ub = new Uint32Array(fb.buffer);
const half = (x) => { fb[0] = x; const u = ub[0], e = ((u >>> 23) & 255) - 112; return e <= 0 ? 0 : ((u >>> 16) & 0x8000) | (e << 10) | ((u >>> 13) & 1023); };
async function embedToQ4(res, u, dst, blocks) {
  const reader = res.body.getReader();
  const blk = new Uint8Array(210), y = new Float32Array(256);
  let fill = 0, done6 = 0, o = dst;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    let i = 0;
    while (i < value.length) {
      const n = Math.min(210 - fill, value.length - i);
      blk.set(value.subarray(i, i + n), fill); fill += n; i += n;
      if (fill < 210) continue;
      fill = 0; done6++;
      const d = f16(blk[208] | (blk[209] << 8));
      for (let h = 0; h < 2; h++) for (let l = 0; l < 32; l++) {
        const a = blk[h * 64 + l], b = blk[h * 64 + 32 + l], hi = blk[128 + h * 32 + l], s = 192 + h * 8 + (l >> 4), at = h * 128 + l;
        const sc = (j) => (blk[s + j] << 24) >> 24;
        y[at] = d * sc(0) * (((a & 15) | ((hi & 3) << 4)) - 32);
        y[at + 32] = d * sc(2) * (((b & 15) | (((hi >> 2) & 3) << 4)) - 32);
        y[at + 64] = d * sc(4) * (((a >> 4) | (((hi >> 4) & 3) << 4)) - 32);
        y[at + 96] = d * sc(6) * (((b >> 4) | (((hi >> 6) & 3) << 4)) - 32);
      }
      for (let k = 0; k < 256; k += 32, o += 18) {
        let max = 0;
        for (let j = 0; j < 32; j++) if (Math.abs(y[k + j]) > Math.abs(max)) max = y[k + j];
        const hd = half(max / -8), dq = f16(hd), inv = dq ? 1 / dq : 0;
        u[o] = hd & 255; u[o + 1] = hd >> 8;
        for (let j = 0; j < 16; j++) {
          const lo = Math.min(15, Math.trunc(y[k + j] * inv + 8.5)), up = Math.min(15, Math.trunc(y[k + 16 + j] * inv + 8.5));
          u[o + 2 + j] = lo | (up << 4);
        }
      }
    }
  }
  if (done6 !== blocks) throw new Error("short embedding download");
}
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
    this.k = k; this.e = e; this.u = u; this.t = t; this.a = { X, Q, S, Y }; this.lo = A ? 0 : 4; this.hi = A ? 4 : 14; this.embAt = embAt;
    this.reset();
  }
  reset() { this.conv = {}; this.kv = {}; }
  mv(m, x) {
    const { X, Q, S, Y } = this.a, buf = this.e.memory.buffer;
    new Float32Array(buf, X, m.cols).set(x);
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
    return this.layers(h, pos);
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
    let h = null;
    for (let i = 0; i < n; i++) h = this.layers(new Float32Array(buf, i * 4096, 1024), first + i);
    return h.slice();
  }
  async promptBatch(ids) {
    const b = this.env.B.get(this.env.B.idFromName("lfm-b-weur"), { locationHint: "weur" });
    this.reset();
    let last = null;
    for (let at = 0; at < ids.length; at += 64) {
      const n = Math.min(64, ids.length - at), buf = new ArrayBuffer(n * 4096), view = new Float32Array(buf);
      for (let i = 0; i < n; i++) view.set(this.layers(this.embed(ids[at + i]), at + i), i * 1024);
      last = await b.prefillBuf(buf, n, at);
    }
    return last;
  }
  async step(id, pos, wantLogits) {
    if (pos === 0) this.reset();
    let h = this.layers(this.embed(id), pos);
    const b = this.env.B.get(this.env.B.idFromName("lfm-b-weur"), { locationHint: "weur" });
    h = await b.run(h, pos);
    if (!wantLogits) return null;
    return this.head(h);
  }
  head(h) {
    return this.mv(this.t.output, rms(h, this.t["token_embd_norm.weight"]));
  }
  async fetch(request) {
    const { ids, max } = await request.json();
    if (this.busy && Date.now() - this.busy < 30000) return new Response("Busy with another reply, try again shortly.");
    this.busy = Date.now();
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
            logits = this.head(await this.promptBatch(ids));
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
            this.busy = 0; c.close(); return;
          }
          this.busy = Date.now();
          logits = await this.step(best, pos++, true);
        } catch (e) {
          this.busy = 0; c.enqueue(enc.encode("\nError: " + e.message)); c.close();
        }
      },
      cancel: () => { this.busy = 0; },
    });
    return new Response(stream, { headers: { "content-type": "text/plain; charset=utf-8" } });
  }
}
export default { fetch() { return new Response("", { status: 404 }); } };
