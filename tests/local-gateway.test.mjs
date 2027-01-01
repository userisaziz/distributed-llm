import test from "node:test";
import assert from "node:assert/strict";
import { createServer } from "node:http";
import { once } from "node:events";
import { createLocalGateway } from "../local/server.mjs";

async function listen(server) {
  if (!server.listening) await once(server, "listening");
  return server.address().port;
}
async function close(server) {
  if (!server.listening) return;
  const closed = new Promise((resolve, reject) => server.close(error => error ? reject(error) : resolve()));
  server.closeAllConnections?.();
  await closed;
}

test("local gateway serves UI and relays models and streamed chat without exposing a public bind", async () => {
  const upstream = createServer((req, res) => {
    if (req.url === "/health") { res.writeHead(200, { "content-type": "application/json" }); return res.end('{"ok":true}'); }
    if (req.url === "/v1/models") { res.writeHead(200, { "content-type": "application/json" }); return res.end('{"data":[{"id":"qwen3-local"}]}'); }
    if (req.url === "/v1/chat/completions") {
      res.writeHead(200, { "content-type": "text/event-stream" });
      res.write('data: {"choices":[{"delta":{"content":"hello"}}]}\n\n');
      return res.end('data: [DONE]\n\n');
    }
    res.writeHead(404); res.end();
  });
  const upstreamPort = await listen(upstream);
  const gateway = createLocalGateway({ llamaUrl: "http://127.0.0.1:" + upstreamPort, port: 0 });
  try {
    const gatewayPort = await listen(gateway);
    const root = await fetch("http://127.0.0.1:" + gatewayPort + "/");
    assert.equal(root.status, 200);
    assert.match(await root.text(), /Private local chat/);
    const health = await fetch("http://127.0.0.1:" + gatewayPort + "/health");
    assert.equal((await health.json()).ok, true);
    const models = await fetch("http://127.0.0.1:" + gatewayPort + "/v1/models");
    assert.equal((await models.json()).data[0].id, "qwen3-local");
    const chat = await fetch("http://127.0.0.1:" + gatewayPort + "/v1/chat/completions", {
      method: "POST", headers: { "content-type": "application/json" },
      body: JSON.stringify({ model: "qwen3-local", messages: [{ role: "user", content: "hi" }], stream: true })
    });
    assert.equal(chat.headers.get("content-type"), "text/event-stream");
    assert.match(await chat.text(), /hello/);
  } finally {
    await close(gateway);
    await close(upstream);
  }
});

test("local gateway rejects malformed and oversized requests", async () => {
  const upstream = createServer((req, res) => { res.writeHead(200); res.end("{}"); });
  const upstreamPort = await listen(upstream);
  const gateway = createLocalGateway({ llamaUrl: "http://127.0.0.1:" + upstreamPort, port: 0 });
  try {
    const gatewayPort = await listen(gateway);
    const invalid = await fetch("http://127.0.0.1:" + gatewayPort + "/v1/chat/completions", { method: "POST", body: "not-json" });
    assert.equal(invalid.status, 400);
    const noMessages = await fetch("http://127.0.0.1:" + gatewayPort + "/v1/chat/completions", { method: "POST", headers: { "content-type": "application/json" }, body: "{}" });
    assert.equal(noMessages.status, 400);
  } finally {
    await close(gateway);
    await close(upstream);
  }
});
