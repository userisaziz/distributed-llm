import { DurableObject } from "cloudflare:workers";
const PAGE = `<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>LFM Chat</title><style>
:root{color-scheme:light dark}body{margin:0;font:16px system-ui;display:flex;flex-direction:column;height:100dvh}
header{padding:12px;border-bottom:1px solid #8884}#log{flex:1;overflow:auto;padding:12px;display:flex;flex-direction:column;gap:10px}
.m{padding:10px 14px;border-radius:14px;max-width:85%;white-space:pre-wrap;background:#8882}.u{align-self:flex-end;background:#2563eb;color:#fff}
form{display:flex;gap:8px;padding:12px}input{flex:1;font:inherit;padding:12px;border-radius:12px;border:1px solid #8886}button{font:inherit;padding:0 18px;border-radius:12px;border:0;background:#2563eb;color:#fff}
</style></head><body><header><b>LFM Chat</b> (experimental)</header><div id="log"></div>
<form id="f"><input id="i" placeholder="Message" autocomplete="off"><button>Send</button></form><script>
const log=document.getElementById("log"),i=document.getElementById("i"),b=document.querySelector("button");
function add(c,t){const d=document.createElement("div");d.className="m "+c;d.textContent=t;log.appendChild(d);log.scrollTop=log.scrollHeight;return d}
document.getElementById("f").onsubmit=async e=>{e.preventDefault();const t=i.value.trim();if(!t||b.disabled)return;i.value="";b.disabled=true;add("u",t);const out=add("","");
try{const s=performance.now(),r=await fetch("/api/chat",{method:"POST",body:t});if(!r.ok)throw new Error(r.status);const rd=r.body.getReader(),dec=new TextDecoder();
for(;;){const{done,value}=await rd.read();if(done)break;out.textContent+=dec.decode(value,{stream:true});log.scrollTop=log.scrollHeight}
out.textContent+="\\n("+Math.round(performance.now()-s)+" ms)"}catch(x){out.textContent="Error: "+x.message}b.disabled=false}
</script></body></html>`;
export default {
  async fetch(request, env) {
    const { pathname } = new URL(request.url);
    if (pathname === "/api/chat" && request.method === "POST") {
      const msg = (await request.text()).slice(0, 500);
      const ids = await env.TOK.get(env.TOK.idFromName("t"), { locationHint: "weur" }).prompt(msg);
      const a = env.A.get(env.A.idFromName("lfm-a-weur"), { locationHint: "weur" });
      return a.fetch("https://a/generate", { method: "POST", body: JSON.stringify({ ids, max: 500 }) });
    }
    if (pathname !== "/") return new Response("", { status: 404 });
    return new Response(PAGE, { headers: { "content-type": "text/html; charset=utf-8" } });
  },
};

const URL_ = "https://huggingface.co/LiquidAI/LFM2.5-230M-GGUF/resolve/main/LFM2.5-230M-QAD-Q4_0.gguf";
function readTok(buf) {
  const v = new DataView(buf), td = new TextDecoder();
  let p = 0;
  const u32 = () => { const x = v.getUint32(p, true); p += 4; return x; };
  const u64 = () => { const x = Number(v.getBigUint64(p, true)); p += 8; return x; };
  const str = () => { const n = u64(); const s = td.decode(new Uint8Array(buf, p, n)); p += n; return s; };
  const size = { 0:1, 1:1, 2:2, 3:2, 4:4, 5:4, 6:4, 7:1, 10:8, 11:8, 12:8 };
  const skip = (t) => {
    if (t === 8) { const n = u64(); p += n; }
    else if (t === 9) { const it = u32(), n = u64(); if (it === 8) { for (let i = 0; i < n; i++) skip(8); } else p += size[it] * n; }
    else p += size[t];
  };
  u32(); u32(); u64(); const nk = u64(), out = {};
  for (let i = 0; i < nk; i++) {
    const k = str(), t = u32();
    if (k === "tokenizer.ggml.tokens" || k === "tokenizer.ggml.merges") { u32(); const n = u64(); out[k.slice(15)] = Array.from({ length: n }, str); }
    else skip(t);
  }
  return out;
}
function byteChars() {
  const map = [];
  let n = 0;
  for (let b = 0; b < 256; b++) {
    const ok = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174;
    map[b] = String.fromCharCode(ok ? b : 256 + n++);
  }
  return map;
}
export class Tokenizer extends DurableObject {
  load() {
    this.p ||= (async () => {
      const r = await fetch(URL_, { headers: { Range: "bytes=0-16777215" } });
      if (r.status !== 206) throw new Error("download status " + r.status);
      const { tokens, merges } = readTok(await r.arrayBuffer());
      this.tokens = tokens;
      this.ids = new Map(tokens.map((t, i) => [t, i]));
      this.ranks = new Map(merges.map((m, i) => [m, i]));
      this.chars = byteChars();
      this.bytes = new Map(this.chars.map((c, b) => [c, b]));
    })().catch((e) => { this.p = null; throw e; });
    return this.p;
  }
  encode(s) {
    const enc = new TextEncoder(), out = [];
    for (const piece of s.match(/'(?:[sSdDmMtT]|[lL][lL]|[vV][eE]|[rR][eE])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+/gu) || []) {
      const parts = Array.from(enc.encode(piece), (b) => this.chars[b]);
      for (;;) {
        let best = Infinity, at = -1;
        for (let i = 0; i + 1 < parts.length; i++) {
          const rank = this.ranks.get(parts[i] + " " + parts[i + 1]);
          if (rank !== undefined && rank < best) { best = rank; at = i; }
        }
        if (at < 0) break;
        parts.splice(at, 2, parts[at] + parts[at + 1]);
      }
      for (const part of parts) out.push(this.ids.get(part) ?? -1);
    }
    return out;
  }
  decode(ids) {
    const b = [];
    for (const id of ids) for (const c of this.tokens[id] ?? "") b.push(this.bytes.get(c) ?? 63);
    return new TextDecoder().decode(new Uint8Array(b));
  }
  async prompt(msg) {
    await this.load();
    const id = (s) => this.ids.get(s);
    return [id("<|startoftext|>"), id("<|im_start|>"), ...this.encode("user\n" + msg), id("<|im_end|>"), ...this.encode("\n"), id("<|im_start|>"), ...this.encode("assistant\n")];
  }
  async report(msg) {
    try {
      await this.load();
      const ids = this.encode(msg);
      return "Token IDs: " + ids.join(", ") + "\nPieces: " + ids.map((i) => JSON.stringify(this.decode([i]))).join(" | ") +
        "\nRound trip: " + (this.decode(ids) === msg ? "OK" : "MISMATCH") + "\nVocabulary: " + this.tokens.length;
    } catch (e) { return "Error: " + e.message; }
  }
}
