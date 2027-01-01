# Native Qwen3-4B CPU inference

This is the performance path for Qwen3. The existing 36-shard Cloudflare Worker implementation remains available as a fallback/reference; it is not used when `QWEN3_BACKEND_URL` is configured. The native path runs llama.cpp on a persistent CPU host and uses this FastAPI gateway to keep generation alive independently of a browser connection.

## Why this architecture

The current Workers design sends each decode step through 36 sequential Durable Object calls. That network coordination dominates latency. llama.cpp executes the quantized model in one process with CPU-optimized kernels and local KV cache. The gateway persists generated SSE events in SQLite. If the browser disconnects, the inference task continues; reconnect with the job ID and last event cursor to replay events.

## Requirements

- Linux x86-64 CPU with AVX2 or better; AVX-512 / VNNI is useful when supported by the build.
- 16 GB RAM minimum; 32 GB recommended for the model, context, OS and concurrent processes.
- Fast dual-channel or multi-channel memory. Decode throughput is often memory-bandwidth-bound.
- Docker Engine + Compose plugin.
- A public HTTPS origin for the gateway, preferably Cloudflare Tunnel. Do not expose port 8090 directly to the public internet.

**40 tok/s is a benchmark target, not a guaranteed result.** Qwen3-4B Q4_K_M reads multiple gigabytes of quantized weights during decode. A low-power laptop or small VPS may be far below 40 tok/s. Measure on the actual host before claiming the target.

## 1. Download weights

From this directory:

```sh
cp .env.example .env
# Edit .env and set two different long random secrets.
./download-model.sh
```

The expected file is `models/Qwen3-4B-Q4_K_M.gguf`. The download script retrieves the named file from `Qwen/Qwen3-4B-GGUF`. Check available disk space first (allow at least 10 GB).

## 2. Start the engine and durable gateway

```sh
docker compose up -d --build
docker compose ps
docker compose logs -f llama gateway
```

The gateway is bound to localhost at `127.0.0.1:8090`. The llama.cpp API is internal to the Compose network and is not published. Health check:

```sh
curl -H "Authorization: Bearer $(grep '^BACKEND_TOKEN=' .env | cut -d= -f2-)" http://127.0.0.1:8090/health
```

Expose the gateway through a Cloudflare Tunnel (or another HTTPS reverse proxy with streaming enabled) to a hostname such as `https://qwen-inference.example.com`. Keep authentication enabled and preserve streaming responses without buffering.

## 3. Connect the staging Worker

Set these Worker environment values on **qwen3-4b-shards-staging only**:

- `QWEN3_BACKEND_URL`: the HTTPS gateway origin, without a trailing slash.
- `QWEN3_BACKEND_TOKEN`: the exact `BACKEND_TOKEN` from the backend `.env`, stored as a Worker secret.

Do not put either secret in source control or browser code. Once configured, `/v1/text/health` checks the native backend and `POST /v1/chat` routes to llama.cpp. If `QWEN3_BACKEND_URL` is absent, the legacy distributed Worker runtime remains unchanged. LFM production is not involved.

## 4. Measure decode speed

Run after the server is warm:

```sh
LLAMA_API_KEY="$(grep '^LLAMA_API_KEY=' .env | cut -d= -f2-)" python3 benchmark.py
```

The benchmark reads llama.cpp's `predicted_n` and `predicted_ms` metadata and reports median decode tokens/second across three trials. Use at least 128 generated tokens; test several prompt lengths and repeat after warmup. A pass requires median decode throughput >= 40 tok/s on the actual deployment host. Also record TTFT, prompt-processing throughput, peak RSS, and concurrent-user throughput before switching production traffic.

Tune `LLAMA_THREADS`, `LLAMA_THREADS_BATCH`, `LLAMA_CONTEXT_SIZE`, and memory placement for the host. Start with physical-core count rather than blindly setting every logical thread. Keep `MAX_ACTIVE_JOBS=1` until concurrency and memory use are benchmarked.

## Durable job API

- `POST /v1/chat/jobs` creates a generation job and returns its ID.
- `GET /v1/chat/jobs/{id}/events?after=0` streams persisted events.
- Reconnect with the last received SSE `id` as `after` to resume without restarting inference.
- `GET /v1/chat/jobs/{id}` reports job status.

SQLite data lives in the persistent `gateway-data` Docker volume. A gateway process restart marks in-flight jobs as interrupted rather than pretending they resumed. Use a supervised persistent host and back up the volume if job history matters.

## Rollout safety

This branch does not deploy or change the live Cloudflare Worker. First deploy the backend on a CPU host, verify health and 40 tok/s benchmarks, then configure only the staging Worker secrets. Keep the existing staging path available by removing `QWEN3_BACKEND_URL`. Do not switch production LFM traffic.
