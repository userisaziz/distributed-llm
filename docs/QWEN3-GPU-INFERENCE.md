# Qwen3-4B inference execution architecture

## Decision

Do not run Qwen3-4B transformer layers inside Cloudflare Workers or Durable Objects. Workers become the stateless API/UI gateway; model execution moves to a GPU-backed vLLM server. This removes the 36-layer sequential Worker/DO chain from the generation hot path and uses vLLM for tokenizer, embeddings, KV cache, batching, sampling, and streaming.

## Target topology

Browser chat
  -> Cloudflare Worker (this directory; HTTPS, access token, input limits, SSE passthrough)
  -> private OpenAI-compatible vLLM endpoint
  -> Qwen/Qwen3-4B BF16 weights from Hugging Face Hub

Cloudflare remains responsible for the public edge, chat UI, routing, authentication gate and request validation. The GPU service owns all model execution and KV cache. The existing Q4_K_M R2 importer and layer-shard DOs remain isolated for research; they are not on the chat inference path.

## Configure

Set these Worker secrets:
- INFERENCE_BASE_URL: base URL of the GPU vLLM server (without /v1)
- INFERENCE_API_KEY: upstream bearer key
- CHAT_ACCESS_TOKEN: private token required by the staging chat UI/API

Set INFERENCE_MODEL to Qwen/Qwen3-4B. Deploy this Worker only after the GPU endpoint is provisioned and the three values are set. Never expose INFERENCE_API_KEY in browser code.

The upstream must expose POST /v1/chat/completions and support SSE streaming. For vLLM, serve Qwen/Qwen3-4B with a short initial context limit (e.g. 8k) and a modest max sequence count, then benchmark before raising concurrency.

## Cost and deployment gate

GPU compute is billed separately and continuously while provisioned. Do not create a paid endpoint or GPU sandbox without explicit budget authorization. The connected Hugging Face account has Jobs access, but no endpoint-provisioning action is available through the current integration. The gateway can be deployed independently once a backend URL and credentials exist.

## Safety / operational gates

- Keep the existing LFM2.5 Worker untouched.
- Keep qwen3-4b-shards-staging and PR #4 unchanged.
- Require Cloudflare Access or rotate CHAT_ACCESS_TOKEN before exposing a public demo.
- Configure an upstream idle timeout, request timeout, concurrency cap and budget alert.
- Verify model identity from /v1/models, test short/long prompts, inspect first-token latency and decode throughput, and run parallel-request tests before calling this complete.
