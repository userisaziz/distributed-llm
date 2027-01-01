import { readFile } from "node:fs/promises";
import { createHash } from "node:crypto";
import { join } from "node:path";

// CI checks the offline artifact format and Worker source before any upload or deployment.
const dir = process.argv[2] || "artifacts/weights/v1";
const manifest = JSON.parse(await readFile(join(dir, "manifest.json"), "utf8"));
if (manifest.schema !== 1 || manifest.model !== "LFM2.5-230M-QAD-Q4_0") throw new Error("invalid manifest identity");
for (const role of ["a", "b"]) {
  const shard = manifest.shards?.[role];
  if (!shard || !Array.isArray(shard.groups)) throw new Error("missing shard " + role);
  const bytes = await readFile(join(dir, role === "a" ? "shard-a.bin" : "shard-b.bin"));
  if (bytes.length !== shard.size) throw new Error(role + " size mismatch");
  if (createHash("sha256").update(bytes).digest("hex") !== shard.sha256) throw new Error(role + " checksum mismatch");
  for (const group of shard.groups) {
    if (group.offset < 0 || group.length <= 0 || group.offset + group.length > bytes.length) throw new Error(role + " group outside artifact");
    for (const tensor of group.tensors) {
      if (tensor.offset < 0 || tensor.length <= 0 || tensor.offset + tensor.length > group.length) throw new Error(role + " tensor outside group");
      if (!["q4", "f32"].includes(tensor.kind)) throw new Error("unknown tensor kind");
    }
  }
  if (role === "a") {
    const e = shard.embedding;
    if (!e || e.cols !== 1024 || e.rows !== 65536 || e.length !== 65536 * 1024 / 32 * 18 || e.offset + e.length !== bytes.length) throw new Error("embedding descriptor mismatch");
  }
}
const tokenizer = await readFile(join(dir, "tokenizer.json"));
if (tokenizer.length !== manifest.tokenizer.size) throw new Error("tokenizer size mismatch");
if (createHash("sha256").update(tokenizer).digest("hex") !== manifest.tokenizer.sha256) throw new Error("tokenizer checksum mismatch");
const vocab = JSON.parse(tokenizer);
if (!Array.isArray(vocab.tokens) || !Array.isArray(vocab.merges) || vocab.tokens.length < 1000 || vocab.merges.length < 1000) throw new Error("tokenizer data incomplete");
console.log("Prepared artifacts validated", { a: manifest.shards.a.size, b: manifest.shards.b.size, vocab: vocab.tokens.length });
