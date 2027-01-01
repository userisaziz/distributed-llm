import { createReadStream } from "node:fs";
import { readFile, stat } from "node:fs/promises";
import { join } from "node:path";
import { S3Client, PutObjectCommand, HeadObjectCommand } from "@aws-sdk/client-s3";

const account = process.env.CF_ACCOUNT_ID || "42f6031dde7b1a28c26aa6815192b08d";
const bucket = process.env.R2_BUCKET || "distributed-llm-weights";
const root = process.argv[2] || "artifacts/weights/v1";
if (!process.env.R2_ACCESS_KEY_ID || !process.env.R2_SECRET_ACCESS_KEY) throw new Error("R2_ACCESS_KEY_ID and R2_SECRET_ACCESS_KEY are required");
const client = new S3Client({
  region: "auto",
  endpoint: `https://${account}.r2.cloudflarestorage.com`,
  forcePathStyle: true,
  credentials: { accessKeyId: process.env.R2_ACCESS_KEY_ID, secretAccessKey: process.env.R2_SECRET_ACCESS_KEY }
});
const manifest = JSON.parse(await readFile(join(root, "manifest.json"), "utf8"));
const files = [
  { name: "shard-a.bin", key: manifest.shards.a.key, sha256: manifest.shards.a.sha256 },
  { name: "shard-b.bin", key: manifest.shards.b.key, sha256: manifest.shards.b.sha256 },
  { name: "tokenizer.json", key: manifest.tokenizer.key, sha256: manifest.tokenizer.sha256 }
];
for (const file of files) {
  const path = join(root, file.name), info = await stat(path);
  const result = await client.send(new PutObjectCommand({
    Bucket: bucket, Key: file.key, Body: createReadStream(path), ContentLength: info.size,
    ContentType: file.name.endsWith(".json") ? "application/json" : "application/octet-stream",
    Metadata: { sha256: file.sha256 }
  }));
  const head = await client.send(new HeadObjectCommand({ Bucket: bucket, Key: file.key }));
  if (head.ContentLength !== info.size || head.Metadata?.sha256 !== file.sha256) throw new Error("R2 verification failed for " + file.key);
  console.log("Uploaded and verified", file.key, info.size, result.ETag);
}
const manifestPath = join(root, "manifest.json"), manifestInfo = await stat(manifestPath);
const manifestBytes = await readFile(manifestPath);
const { createHash } = await import("node:crypto");
const manifestHash = createHash("sha256").update(manifestBytes).digest("hex");
const manifestKey = "lfm2.5-230m/v1/manifest.json";
await client.send(new PutObjectCommand({
  Bucket: bucket, Key: manifestKey, Body: createReadStream(manifestPath), ContentLength: manifestInfo.size,
  ContentType: "application/json", Metadata: { sha256: manifestHash }
}));
const finalHead = await client.send(new HeadObjectCommand({ Bucket: bucket, Key: manifestKey }));
if (finalHead.ContentLength !== manifestInfo.size || finalHead.Metadata?.sha256 !== manifestHash) throw new Error("R2 manifest verification failed");
console.log("Manifest published last:", manifestKey);
