import { createServer } from "node:http";
import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";

const ROOT = dirname(fileURLToPath(import.meta.url));
const MAX_BODY_BYTES = 1024 * 1024;

function sendJson(res, status, value) {
  res.writeHead(status, { "content-type": "application/json; charset=utf-8", "cache-control": "no-store" });
  res.end(JSON.stringify(value));
}
async function readRequestBody(req) {
  const chunks = [];
  let size = 0;
  for await (const chunk of req) {
    size += chunk.length;
    if (size > MAX_BODY_BYTES) throw Object.assign(new Error("request body exceeds 1 MiB"), { status: 413 });
    chunks.push(chunk);
  }
  return Buffer.concat(chunks);
}
async function relay(upstream, res) {
  res.statusCode = upstream.status;
  const headers = {};
  for (const name of ["content-type", "cache-control", "retry-after"]) {
    const value = upstream.headers.get(name);
    if (value) headers[name] = value;
  }
  res.writeHead(upstream.status, headers);
  if (!upstream.body) return res.end();
  for await (const chunk of upstream.body) {
    if (!res.write(Buffer.from(chunk))) await new Promise(resolve => res.once("drain", resolve));
  }
  res.end();
}

/**
 * Local-only gateway for llama.cpp's OpenAI-compatible server.
 * It deliberately binds to loopback by default and does not expose model compute
 * through the Cloudflare Worker or any public network interface.
 */
export function createLocalGateway({
  llamaUrl = process.env.LLAMA_SERVER_URL || "http://127.0.0.1:8081",
  host = process.env.GATEWAY_HOST || "127.0.0.1",
  port = Number(process.env.GATEWAY_PORT || 3000)
} = {}) {
  const upstreamBase = llamaUrl.replace(/\/+$/, "");
  return createServer(async (req, res) => {
    const url = new URL(req.url || "/", "http://127.0.0.1");
    if (req.method === "GET" && url.pathname === "/") {
      try {
        const html = await readFile(join(ROOT, "index.html"));
        res.writeHead(200, { "content-type": "text/html; charset=utf-8", "cache-control": "no-store", "x-content-type-options": "nosniff" });
        return res.end(html);
      } catch {
        return sendJson(res, 500, { error: "local chat UI is missing" });
      }
    }
    const allowed = (req.method === "GET" && (url.pathname === "/health" || url.pathname === "/v1/models")) ||
      (req.method === "POST" && url.pathname === "/v1/chat/completions");
    if (!allowed) return sendJson(res, 404, { error: "not found" });

    const controller = new AbortController();
    req.on("aborted", () => controller.abort());
    res.on("close", () => { if (!res.writableEnded) controller.abort(); });
    try {
      let body;
      if (req.method === "POST") {
        const raw = await readRequestBody(req);
        let parsed;
        try { parsed = JSON.parse(raw.toString("utf8")); }
        catch { return sendJson(res, 400, { error: "request body must be valid JSON" }); }
        if (!parsed || typeof parsed !== "object" || Array.isArray(parsed) ||
            !Array.isArray(parsed.messages) || parsed.messages.length === 0) {
          return sendJson(res, 400, { error: "messages must be a non-empty array" });
        }
        body = JSON.stringify(parsed);
      }
      const target = upstreamBase + url.pathname;
      const upstream = await fetch(target, {
        method: req.method,
        headers: body ? { "content-type": "application/json" } : undefined,
        body,
        signal: controller.signal
      });
      if (req.method === "GET" && url.pathname === "/health") {
        const details = await upstream.json().catch(() => ({ status: upstream.ok ? "ready" : "unavailable" }));
        return sendJson(res, upstream.ok ? 200 : 503, { ok: upstream.ok, backend: "llama.cpp", details });
      }
      await relay(upstream, res);
    } catch (error) {
      if (res.headersSent) return res.destroy(error);
      sendJson(res, error.status || 502, { error: error.message || "local inference backend unavailable" });
    }
  }).listen(port, host);
}

if (process.argv[1] && fileURLToPath(import.meta.url) === process.argv[1]) {
  const server = createLocalGateway();
  server.on("listening", () => {
    const address = server.address();
    process.stdout.write("Local chat: http://127.0.0.1:" + address.port + "\n");
    process.stdout.write("llama.cpp backend: " + (process.env.LLAMA_SERVER_URL || "http://127.0.0.1:8081") + "\n");
  });
  server.on("error", error => { process.stderr.write(error.stack + "\n"); process.exitCode = 1; });
}
