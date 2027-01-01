#!/usr/bin/env node
import { readFile, mkdir, writeFile } from "node:fs/promises";
import { createHash } from "node:crypto";
import { dirname, resolve } from "node:path";

const MODEL_URL = "https://huggingface.co/LiquidAI/LFM2.5-230M-GGUF/resolve/main/LFM2.5-230M-QAD-Q4_0.gguf";
const OUT = resolve(process.argv[2] || "artifacts/weights/v1");
const ALIGN = 32;
const f16 = (h) => { const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, m = h & 1023; return e ? s * 2 ** (e - 15) * (1 + m / 1024) : s * m * 2 ** -24; };
const fb = new Float32Array(1), ub = new Uint32Array(fb.buffer);
const half = (x) => { fb[0] = x; const u = ub[0], e = ((u >>> 23) & 255) - 112; return e <= 0 ? 0 : ((u >>> 16) & 0x8000) | (e << 10) | ((u >>> 13) & 1023); };

async function getRange(start, end) {
  const r = await fetch(MODEL_URL, { headers: { Range: \`bytes=\${start}-\${end}\` } });
  if (r.status !== 206) throw new Error(\`Hugging Face range \${start}-\${end} returned \${r.status}\`);
  const bytes = new Uint8Array(await r.arrayBuffer());
  if (bytes.length !== end - start + 1) throw new Error(\`Short source range \${start}-\${end}: \${bytes.length}\`);
  return bytes;
}
function parseHeader(buf) {
  const v = new DataView(buf), td = new TextDecoder();
  let p = 0, align = ALIGN, tokens = null, merges = null;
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
    const key = str(), type = u32();
    if (key === "general.alignment") align = v.getUint32(p, true);
    if (key === "tokenizer.ggml.tokens" || key === "tokenizer.ggml.merges") {
      const itemType = u32(), n = u64();
      if (itemType !== 8) throw new Error("Unexpected tokenizer array type");
      const values = Array.from({ length: n }, str);
      if (key.endsWith(".tokens")) tokens = values; else merges = values;
    } else skip(type);
  }
  const tensors = [];
  for (let i = 0; i < nt; i++) {
    const name = str(), nd = u32(), dims = [];
    for (let d = 0; d < nd; d++) dims.push(u64());
    const type = u32(), offset = u64();
    tensors.push({ name, dims, type, offset });
  }
  return { tensors, tokens, merges, dataStart: Math.ceil(p / align) * align };
}
const tensorBytes = (t) => {
  const n = t.dims.reduce((a, c) => a * c, 1);
  if (t.type === 2) return (n / 32) * 18;
  if (t.type === 14) return (n / 256) * 210;
  return n * 4;
};
function makeGroups(tensors) {
  const groups = [];
  for (const t of [...tensors].sort((a, b) => a.offset - b.offset)) {
    const end = t.offset + tensorBytes(t), g = groups.at(-1);
    if (g && t.offset - g.end < 1_000_000) { g.end = end; g.tensors.push(t); }
    else groups.push({ start: t.offset, end, tensors: [t] });
  }
  return groups.map(g => ({ ...g, length: g.end - g.start }));
}
function q6kToQ4(src, dst, u, blocks) {
  let o = dst;
  const blk = new Uint8Array(src.buffer, src.byteOffset, src.byteLength), y = new Float32Array(256);
  for (let b = 0; b < blocks; b++) {
    const at = b * 210, d = f16(blk[at + 208] | (blk[at + 209] << 8));
    for (let h = 0; h < 2; h++) for (let l = 0; l < 32; l++) {
      const a = blk[at + h * 64 + l], z = blk[at + h * 64 + 32 + l], hi = blk[at + 128 + h * 32 + l], s = at + 192 + h * 8 + (l >> 4), ix = h * 128 + l;
      const sc = j => (blk[s + j] << 24) >> 24;
      y[ix] = d * sc(0) * (((a & 15) | ((hi & 3) << 4)) - 32);
      y[ix + 32] = d * sc(2) * (((z & 15) | (((hi >> 2) & 3) << 4)) - 32);
      y[ix + 64] = d * sc(4) * (((a >> 4) | (((hi >> 4) & 3) << 4)) - 32);
      y[ix + 96] = d * sc(6) * (((z >> 4) | (((hi >> 6) & 3) << 4)) - 32);
    }
    for (let k = 0; k < 256; k += 32, o += 18) {
      let max = 0;
      for (let j = 0; j < 32; j++) if (Math.abs(y[k + j]) > Math.abs(max)) max = y[k + j];
      const hd = half(max / -8), dq = f16(hd), inv = dq ? 1 / dq : 0;
      u[o] = hd & 255; u[o + 1] = hd >> 8;
      for (let j = 0; j < 16; j++) {
        const lo = Math.min(15, Math.trunc(y[k + j] * inv + 8.5));
        const hi = Math.min(15, Math.trunc(y[k + 16 + j] * inv + 8.5));
        u[o + 2 + j] = lo | (hi << 4);
      }
    }
  }
}
async function main() {
  await mkdir(OUT, { recursive: true });
  const header = await getRange(0, 3_145_727);
  const parsed = parseHeader(header.buffer.slice(header.byteOffset, header.byteOffset + header.byteLength));
  if (!parsed.tokens || !parsed.merges) throw new Error("Tokenizer metadata missing from GGUF header");
  const aTensors = parsed.tensors.filter(t => { const m = t.name.match(/^blk\.(\d+)\./); return m ? +m[1] < 4 : t.name === "token_embd_norm.weight"; });
  const bTensors = parsed.tensors.filter(t => { const m = t.name.match(/^blk\.(\d+)\./); return m ? +m[1] >= 4 && +m[1] < 14 : false; });
  const aGroups = makeGroups(aTensors), bGroups = makeGroups(bTensors);
  const emb = parsed.tensors.find(t => t.name === "token_embd.weight");
  if (!emb || emb.type !== 14) throw new Error("Expected Q6_K token embedding tensor");
  const embBytes = tensorBytes(emb), embQ4Bytes = 65536 * 1024 / 32 * 18;
  const allBytes = [...aGroups, ...bGroups].reduce((s, g) => s + g.length, 0) + embQ4Bytes + 1_000_000;
  const mBytes = await readFile(new URL("../workers/lfm-a/m.wasm", import.meta.url));
  const nBytes = await readFile(new URL("../workers/lfm-a/n.wasm", import.meta.url));
  const e = (await WebAssembly.instantiate(mBytes)).instance.exports;
  const base = e.memory.buffer.byteLength;
  e.memory.grow(Math.ceil(Math.max(0, allBytes - (base - 65536)) / 65536));
  const k = (await WebAssembly.instantiate(nBytes, { env: { memory: e.memory } })).instance.exports;
  let top = base;
  const alloc = n => { const at = top; top += Math.ceil(n / 16) * 16; return at; };
  const temp = alloc(8192), u = new Uint8Array(e.memory.buffer);
  const writeGroups = async (groups, key) => {
    const pieces = [], manifestGroups = [];
    let fileOffset = 0;
    for (const g of groups) {
      const at = alloc(g.length);
      const raw = await getRange(parsed.dataStart + g.start, parsed.dataStart + g.end - 1);
      u.set(raw, at);
      const desc = [];
      for (const t of g.tensors) {
        const local = t.offset - g.start, len = tensorBytes(t), ptr = at + local;
        if (t.type === 2) {
          k.repack(ptr, t.dims[1], t.dims[0], temp);
          desc.push({ name: t.name, offset: local, length: len, kind: "q4", cols: t.dims[0], rows: t.dims[1] });
        } else {
          desc.push({ name: t.name, offset: local, length: len, kind: "f32" });
        }
      }
      const bytes = Buffer.from(u.slice(at, at + g.length));
      pieces.push(bytes);
      manifestGroups.push({ offset: fileOffset, length: g.length, tensors: desc });
      fileOffset += g.length;
      const pad = (16 - (fileOffset % 16)) % 16;
      if (pad) { pieces.push(Buffer.alloc(pad)); fileOffset += pad; }
    }
    return { pieces, groups: manifestGroups, fileOffset };
  };
  const a = await writeGroups(aGroups, "a"), b = await writeGroups(bGroups, "b");
  const embRaw = await getRange(parsed.dataStart + emb.offset, parsed.dataStart + emb.offset + embBytes - 1);
  const embAt = alloc(embQ4Bytes);
  q6kToQ4(embRaw, embAt, u, 65536 * 4);
  k.repack(embAt, 65536, 1024, temp);
  const embPacked = Buffer.from(u.slice(embAt, embAt + embQ4Bytes));
  a.pieces.push(embPacked);
  const embedding = { offset: a.fileOffset, length: embQ4Bytes, cols: 1024, rows: 65536 };
  a.fileOffset += embQ4Bytes;
  const aFile = Buffer.concat(a.pieces), bFile = Buffer.concat(b.pieces);
  await writeFile(resolve(OUT, "shard-a.bin"), aFile);
  await writeFile(resolve(OUT, "shard-b.bin"), bFile);
  const tokenizer = Buffer.from(JSON.stringify({ tokens: parsed.tokens, merges: parsed.merges }));
  await writeFile(resolve(OUT, "tokenizer.json"), tokenizer);
  const sha = x => createHash("sha256").update(x).digest("hex");
  const manifest = {
    schema: 1, model: "LFM2.5-230M-QAD-Q4_0", source: MODEL_URL,
    shards: {
      a: { key: "lfm2.5-230m/v1/shard-a.bin", size: aFile.length, sha256: sha(aFile), groups: a.groups, embedding },
      b: { key: "lfm2.5-230m/v1/shard-b.bin", size: bFile.length, sha256: sha(bFile), groups: b.groups }
    },
    tokenizer: { key: "lfm2.5-230m/v1/tokenizer.json", size: tokenizer.length, sha256: sha(tokenizer) }
  };
  await writeFile(resolve(OUT, "manifest.json"), JSON.stringify(manifest, null, 2) + "\n");
  console.log(JSON.stringify({ output: OUT, aBytes: aFile.length, bBytes: bFile.length, tokenizerBytes: tokenizer.length, aGroups: a.groups.length, bGroups: b.groups.length }, null, 2));
}
main().catch(e => { console.error(e); process.exitCode = 1; });
