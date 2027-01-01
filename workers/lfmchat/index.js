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

const BENCH_PAGE = `<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>LFM Staging Benchmark</title><style>
body{font:16px system-ui;max-width:760px;margin:32px auto;padding:0 16px}button,select{padding:10px 16px;margin:4px;border:0;border-radius:8px;background:#2563eb;color:white;font:inherit}button:disabled{opacity:.5}pre{white-space:pre-wrap;background:#8882;padding:14px;border-radius:10px;min-height:180px}
</style></head><body><h2>LFM staging benchmark</h2><p>Runs exact input-context lengths (including the chat template) with an 8-token output cap. Run once cold, then again warm.</p><label>Placement <select id="region"><option value="weur">Western Europe (existing baseline)</option><option value="apac">APAC (new staging objects)</option></select></label><div><button data-n="17">17 tokens</button><button data-n="128">128 tokens</button><button data-n="498">498 tokens</button><button id="all">Run all</button></div><pre id="out">Ready.</pre><h3>Full-logits parity vs original runtime</h3><p>Compares the 65,536 logits from the R2 runtime against the original GGUF-loading runtime.</p><div><button data-parity="17">Compare 17</button><button data-parity="128">Compare 128</button><button data-parity="498">Compare 498</button></div><pre id="parity">Ready.</pre><script>
const out=document.querySelector("#out"),parityOut=document.querySelector("#parity"),buttons=[...document.querySelectorAll("button")],session=crypto.randomUUID().replace(/-/g,"");
async function run(n){buttons.forEach(b=>b.disabled=true);const region=document.querySelector("#region").value;out.textContent+="\\n\\n"+region+" / "+n+" input tokens: ";
try{const start=performance.now(),r=await fetch("/api/benchmark",{method:"POST",headers:{"content-type":"application/json"},body:JSON.stringify({tokens:n,region:document.querySelector("#region").value,session})});if(!r.ok)throw new Error("HTTP "+r.status);const reader=r.body.getReader(),dec=new TextDecoder();let first=null,body="";
for(;;){const x=await reader.read();if(x.done)break;if(first===null)first=performance.now();body+=dec.decode(x.value,{stream:true});}
const end=performance.now(),m=body.match(/\\[(\\d+) tokens(?:, ([\\d.]+) tok\\/s)?\\]/);out.textContent+=JSON.stringify({ttft_ms:first===null?null:+(first-start).toFixed(1),total_ms:+(end-start).toFixed(1),generated_tokens:m?+m[1]:null,decode_tokens_per_sec:m&&m[2]?+m[2]:null,output:body.slice(0,180)},null,2);
}catch(e){out.textContent+="ERROR "+e.message;}buttons.forEach(b=>b.disabled=false);}
buttons.filter(b=>b.dataset.n).forEach(b=>b.onclick=()=>run(+b.dataset.n));
document.querySelector("#all").onclick=async()=>{for(const n of [17,128,498])await run(n)};
async function compare(n){buttons.forEach(b=>b.disabled=true);parityOut.textContent="Comparing "+n+"-token logits against the original runtime...";
try{const r=await fetch("/api/logits",{method:"POST",headers:{"content-type":"application/json"},body:JSON.stringify({tokens:n,session})});const data=await r.json();if(!r.ok)throw new Error(data.error||("HTTP "+r.status));parityOut.textContent=JSON.stringify(data,null,2);}
catch(e){parityOut.textContent="ERROR "+e.message;}buttons.forEach(b=>b.disabled=false);}
document.querySelectorAll("[data-parity]").forEach(b=>b.onclick=()=>compare(+b.dataset.parity));
</script></body></html>`;

export default {
  async fetch(request, env) {
    const { pathname } = new URL(request.url);
    if (pathname === "/api/logits" && request.method === "POST") {
      if (new URL(request.url).hostname !== "lfmchat-staging.azizadnan370.workers.dev") return new Response("staging only", { status: 404 });
      let body;
      try { body = await request.json(); } catch { return Response.json({ error: "invalid JSON" }, { status: 400 }); }
      const tokens = Number(body.tokens);
      if (![17, 128, 498].includes(tokens)) return Response.json({ error: "tokens must be 17, 128, or 498" }, { status: 400 });
      const session = typeof body.session === "string" && /^[a-zA-Z0-9_-]{1,64}$/.test(body.session) ? body.session : "parity-" + crypto.randomUUID().replace(/-/g, "");
      const ids = await env.TOK.get(env.TOK.idFromName("t-parity-" + tokens + "-" + session), { locationHint: "weur" }).benchmarkPrompt(tokens);
      if (ids.length !== tokens) return Response.json({ error: "tokenizer length mismatch", expected: tokens, actual: ids.length }, { status: 502 });
      const preparedWeur = env.A.get(env.A.idFromName("lfm-a-parity-weur-" + tokens + "-" + session), { locationHint: "weur" });
      const preparedApac = env.A.get(env.A.idFromName("lfm-a-parity-apac-" + tokens + "-" + session), { locationHint: "apac" });
      const reference = env.REF_A.get(env.REF_A.idFromName("lfm-a-parity-ref-" + tokens + "-" + session), { locationHint: "weur" });
      const [pw, pa, rr] = await Promise.all([
        preparedWeur.fetch("https://prepared-weur/debug/logits", { method: "POST", body: JSON.stringify({ ids, region: "weur", session: session + "-weur" }) }),
        preparedApac.fetch("https://prepared-apac/debug/logits", { method: "POST", body: JSON.stringify({ ids, region: "apac", session: session + "-apac" }) }),
        reference.fetch("https://reference/debug/logits", { method: "POST", body: JSON.stringify({ ids, session: session + "-ref" }) })
      ]);
      if (!pw.ok || !pa.ok || !rr.ok) {
        const [pwe, pae, re] = await Promise.all([pw.text(), pa.text(), rr.text()]);
        return Response.json({ error: "logits endpoint failed", weur_status: pw.status, apac_status: pa.status, reference_status: rr.status, weur_error: pwe, apac_error: pae, reference_error: re }, { status: 502 });
      }
      const [wv, av, rv] = await Promise.all([pw.json(), pa.json(), rr.json()]);
      const metrics = (x, y) => {
        if (!Array.isArray(x) || !Array.isArray(y) || x.length !== y.length) return { error: "logit vector mismatch", x_length: x?.length, y_length: y?.length };
        let maxAbs = 0, maxRel = 0, sumSq = 0, dot = 0, normX = 0, normY = 0, topX = 0, topY = 0;
        const top = (v) => { const a = []; for (let i = 0; i < v.length; i++) { let at = a.length; while (at > 0 && v[i] > v[a[at - 1]]) at--; if (at < 5) { a.splice(at, 0, i); if (a.length > 5) a.pop(); } } return a; };
        for (let i = 0; i < x.length; i++) {
          const d = x[i] - y[i], ad = Math.abs(d);
          if (ad > maxAbs) maxAbs = ad;
          const rel = ad / Math.max(Math.abs(y[i]), 1e-8);
          if (rel > maxRel) maxRel = rel;
          sumSq += d * d; dot += x[i] * y[i]; normX += x[i] * x[i]; normY += y[i] * y[i];
          if (x[i] > x[topX]) topX = i;
          if (y[i] > y[topY]) topY = i;
        }
        const tx = top(x), ty = top(y);
        return {
          max_abs_diff: maxAbs, rms_diff: Math.sqrt(sumSq / x.length),
          max_relative_diff: maxRel, cosine_similarity: dot / Math.sqrt(normX * normY),
          top1_match: topX === topY, prepared_top1: topX, reference_top1: topY,
          top5_overlap: tx.filter(i => ty.includes(i)).length
        };
      };
      return Response.json({
        input_tokens: tokens, logits: wv.logits?.length,
        weur_vs_reference: metrics(wv.logits, rv.logits),
        apac_vs_reference: metrics(av.logits, rv.logits),
        apac_vs_weur: metrics(av.logits, wv.logits)
      });
    }
    if (pathname === "/api/benchmark" && request.method === "POST") {
      if (new URL(request.url).hostname !== "lfmchat-staging.azizadnan370.workers.dev") return new Response("staging only", { status: 404 });
      let body;
      try { body = await request.json(); } catch { return new Response("invalid JSON", { status: 400 }); }
      const tokens = Number(body.tokens);
      if (![17, 128, 498].includes(tokens)) return new Response("tokens must be 17, 128, or 498", { status: 400 });
      const region = body.region === "apac" ? "apac" : "weur";
      const session = typeof body.session === "string" && /^[a-zA-Z0-9_-]{1,64}$/.test(body.session) ? body.session : "browser-" + crypto.randomUUID().replace(/-/g, "");
      const tokId = "t-" + region + "-" + tokens + "-" + session;
      const aId = "lfm-a-" + region + "-" + tokens + "-" + session;
      try {
        const ids = await env.TOK.get(env.TOK.idFromName(tokId), { locationHint: region }).benchmarkPrompt(tokens);
        if (ids.length !== tokens) throw new Error("tokenizer returned " + ids.length + " tokens, expected " + tokens);
        const a = env.A.get(env.A.idFromName(aId), { locationHint: region });
        const promptHash = ids.reduce((h, id) => Math.imul(h ^ id, 16777619) >>> 0, 2166136261);
        console.log("benchmark dispatch", { tokens, region, session, aId, tokId, promptTokens: ids.length, promptHash });
        const response = await a.fetch("https://a/generate", { method: "POST", body: JSON.stringify({ ids, max: 8, region, session }) });
        console.log("benchmark response", { tokens, region, status: response.status, hasBody: !!response.body });
        if (!response.body) return new Response("generation response body missing", { status: 502 });
        const reader = response.body.getReader();
        let firstChunk = true;
        const relayed = new ReadableStream({
          async pull(controller) {
            try {
              const { done, value } = await reader.read();
              if (done) {
                console.log("benchmark stream complete", { tokens, region, session });
                controller.close();
                return;
              }
              if (firstChunk) {
                console.log("benchmark first chunk", { tokens, region, session, bytes: value.byteLength });
                firstChunk = false;
              }
              controller.enqueue(value);
            } catch (e) {
              console.error("benchmark stream relay failed", e, { tokens, region, session });
              controller.error(e);
            }
          },
          cancel(reason) { return reader.cancel(reason); }
        });
        return new Response(relayed, { status: response.status, statusText: response.statusText, headers: response.headers });
      } catch (e) {
        console.error("benchmark route failed", e, { tokens, region, session, aId, tokId });
        return new Response("benchmark failed: " + e.message, { status: 502 });
      }
    }
    if (pathname === "/benchmark") {
      if (new URL(request.url).hostname !== "lfmchat-staging.azizadnan370.workers.dev") return new Response("Not found", { status: 404 });
      return new Response(BENCH_PAGE, { headers: { "content-type": "text/html; charset=utf-8", "cache-control": "no-store" } });
    }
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
      const r = await this.env.WEIGHTS.get("lfm2.5-230m/v1/tokenizer.json");
      if (!r) throw new Error("prepared tokenizer missing");
      const { tokens, merges } = await r.json();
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
  async benchmarkPrompt(target) {
    await this.load();
    const id = (s) => this.ids.get(s);
    const prefix = [id("<|startoftext|>"), id("<|im_start|>"), ...this.encode("user\\n")];
    const suffix = [id("<|im_end|>"), ...this.encode("\\n"), id("<|im_start|>"), ...this.encode("assistant\\n")];
    const slots = target - prefix.length - suffix.length;
    let instruction = this.encode("Explain distributed systems briefly.");
    if (slots < instruction.length) instruction = this.encode("Explain briefly.");
    if (slots < instruction.length) throw new Error("benchmark target shorter than chat template");
    const filler = this.encode("Distributed systems coordinate work across machines. ");
    if (!filler.length) throw new Error("benchmark filler tokenization returned no tokens");
    const content = [];
    while (content.length + instruction.length < slots) {
      content.push(...filler.slice(0, Math.min(filler.length, slots - content.length - instruction.length)));
    }
    content.push(...instruction);
    return [...prefix, ...content, ...suffix];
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
