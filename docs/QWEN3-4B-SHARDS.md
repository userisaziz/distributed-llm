# Qwen3-4B distributed layer shards

This worker is an isolated staging implementation for the official
[Qwen3-4B Q4_K_M GGUF checkpoint](https://huggingface.co/Qwen/Qwen3-4B-GGUF/blob/main/Qwen3-4B-Q4_K_M.gguf).

## Execution shape

- One Durable Object identity per contiguous shard: `Qwen/Qwen3-4B-GGUF:Q4_K_M:shard:N`.
- Each object reads the model manifest and only its own tensor object keys from the `distributed-llm-weights` R2 bucket.
- Tensor bytes stay quantized in memory. Q4_K and Q6_K matrix-vector kernels dequantize one 256-value block at a time; F16/BF16/F32 tensors are also supported.
- Each shard executes its assigned Qwen3 layers, retains per-session KV state, then forwards the hidden vector to the next shard through the Durable Object namespace.
- The chain makes one inter-shard RPC per shard per token, rather than asking the ingress Worker to fan out 36 calls.
- Import uses Hugging Face HTTP Range requests and writes each tensor as a separate R2 object. It can resume by checking the existing object's byte length.

## Conservative initial limits

The initial importer caps shard weights at 80 MiB, reserves 48 MiB for runtime/scratch/KV, limits a shard to at most four layers, and sets runtime context to 1,024 tokens. Each shard admits one active session by default. These are safety defaults, not measured throughput claims. Raise them only after observing per-isolate memory and CPU on staging.

## Deploy isolated staging Worker

The isolated Worker has now been uploaded as `qwen3-4b-shards-staging`, and its workers.dev subdomain is enabled at `https://qwen3-4b-shards-staging.azizadnan370.workers.dev`. The R2 and Durable Object bindings are provisioned. The `IMPORT_TOKEN` secret has not been provisioned from this session, so protected import endpoints remain locked until an operator sets it.

From the repository root (only needed to rotate/redeploy):

```sh
npx wrangler deploy --config workers/qwen3-importer/wrangler.toml
npx wrangler secret put IMPORT_TOKEN --config workers/qwen3-importer/wrangler.toml
```

The Worker uses the existing R2 bucket but a separate `qwen3-4b-q4km/v1/` prefix. It does not change the LFM2.5 workers.

## Import and finalize

Set `IMPORT_TOKEN` to a long random value, then call:

```sh
curl -X POST -H "Authorization: Bearer $IMPORT_TOKEN" \
  https://qwen3-4b-shards-staging.<your-workers-dev-subdomain>.workers.dev/admin/import/all

curl -X POST -H "Authorization: Bearer $IMPORT_TOKEN" \
  https://qwen3-4b-shards-staging.<your-workers-dev-subdomain>.workers.dev/admin/finalize
```

The importer validates that every layer has the Qwen3 attention, normalization, and MLP tensors, rejects unsupported quantization types, and refuses to finalize if any layer is missing. Finalization writes `qwen3-4b-q4km/v1/manifest.json`.

## Current API boundary

`POST /v1/layers/forward` accepts a hidden vector, `sessionId`, and token `position`; it runs the distributed transformer layer stack and returns the final hidden vector. This milestone does **not** yet expose text chat: embedding lookup, output projection/vocabulary sharding, tokenizer, chat-template handling, sampling, and full-checkpoint logits parity still need to be connected. The checkpoint has not been imported into R2 or run through the Worker chain yet.

Do not route production traffic to this Worker until the checkpoint import, independent llama.cpp logits parity, per-shard resource measurements, and multi-session isolation tests pass.
