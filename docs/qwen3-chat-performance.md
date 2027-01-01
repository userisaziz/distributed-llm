# Qwen3 chat runtime: performance contract

## What this change improves

The Qwen3 staging endpoint now supports token streaming over Server-Sent Events, an OpenAI-compatible `/v1/chat/completions` endpoint, model discovery at `/v1/models`, incremental UTF-8 decoding, binary Float32 activation transfer between the coordinator and shard Durable Objects, and bounded concurrent output-head reads.

These changes improve time-to-first-visible-text and reduce JavaScript serialization overhead. They do not make the current Workers-only 4B inference path equivalent to ChatGPT infrastructure.

## Current execution topology

The imported Qwen3-4B Q4_K_M checkpoint is approximately 2.17 GB of tensor data and is split across 36 Durable Object shards. Each prompt/decode position traverses the shards in order because transformer layer N depends on the hidden state produced by layer N-1. This is a sequential dependency, not work that can safely be parallelized across layers.

The coordinator therefore makes one direct Durable Object request per shard per token position. Binary activation payloads reduce serialization and transfer overhead, but do not remove those network round trips. The output head also reads multiple R2 ranges to compute the vocabulary logits. Those costs dominate the current architecture.

The Worker applies a conservative prompt-plus-generation step budget based on the 1,000 internal subrequest ceiling, so a request is capped before it fails partway through. The cap is deliberately conservative and should be revised only after platform limits and actual subrequest accounting are measured.

## Batched prompt prefill experiment

The runtime now has an optional batched-prefill path. Prompt embeddings are grouped into bounded batches (up to 64 positions), and each batch traverses the shard sequence once. A shard processes the positions in order and updates its own per-layer KV state before returning the batch activations to the next shard. Autoregressive decode remains token-by-token because each generated token depends on the previous token's sampled result.

For a prompt of P tokens, S shards, and batch size B, the coordinator-to-shard request count during prefill changes from approximately P × S to ceil(P / B) × S. This is a reduction in network round trips, not a reduction in transformer arithmetic. It should improve prompt-side latency if shard RPC overhead is significant, but actual gains must be measured; embedding R2 reads and the serial shard chain remain costs.

The batch endpoint is bounded to 64 hidden states per request, validates finite Float32 activations, enforces sequential positions and the configured context limit, and shares the same session TTL/cleanup behaviour as single-token decode. Keep this path behind the optional runtime callback until integration tests and real-model parity checks pass.

## Why this is not yet ChatGPT-speed

ChatGPT-class serving depends on specialized GPU kernels, high-bandwidth memory, continuous batching, efficient attention/KV-cache management, and a scheduler that can keep accelerators saturated. A chain of 36 network-separated Workers cannot substitute for a single optimized GPU execution engine.

The Cloudflare Workers-only Qwen3-4B path remains an experimental, zero-additional-compute backend. Do not represent it as production-fast until real end-to-end generation, numerical parity, cold/warm TTFT, decode throughput, concurrency, and error rates have been measured.

## Recommended next execution backend

Keep Cloudflare as the control plane (authentication, model registry, routing, rate limiting, and streaming API). For fast local inference without a hosted GPU bill, add an optional local backend using an optimized native runtime such as llama.cpp on the user's own machine. A browser/WebGPU backend is another possible route, but needs separate kernel, memory, and browser-compatibility validation. A multi-user hosted service with consistent low latency ultimately needs dedicated inference hardware; no Worker-only code change can manufacture that compute capacity.

## Acceptance gates before production

1. Verify a short Qwen3 prompt returns a correct, non-empty completion.
2. Compare tokenizer output and logits against a trusted reference implementation.
3. Measure cold and warm TTFT, prefill tokens/sec, decode tokens/sec, and p50/p95 latency.
4. Verify stream cancellation releases every shard session.
5. Load-test multiple callers and confirm bounded admission, no state leakage, and graceful 429 responses.
6. Measure actual Worker subrequest usage and R2 operations under the target deployment plan.
7. Keep the existing LFM production Workers isolated; this staging project must not alter them.

## API

- `GET /v1/models`
- `POST /v1/chat` with `stream: true` for the browser chat UI
- `POST /v1/chat/completions` with OpenAI-style `messages`, `model`, `max_tokens`, and optional `stream: true`

Streaming responses use SSE `data:` frames and terminate with `data: [DONE]`.
