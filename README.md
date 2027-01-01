# Distributed LFM2.5-230M on Cloudflare Workers (Free plan)

LFM2.5-230M (Q4_0) generates token by token across two Durable Objects that each hold
half of the transformer's layers. Weights are never stored — the shards HTTP-range-stream
them from Hugging Face when they first wake up.

This directory is the only copy of that source. It was pulled back out of the deployed
bundles on 2027-01-01; `workers/*/settings.json` records the live bindings so a shard can be
restored exactly. Account `42f6031dde7b1a28c26aa6815192b08d` (`azizadnan370@gmail.com`),
workers.dev subdomain `azizadnan370`.

## Layout

| Worker | Files | Role |
| --- | --- | --- |
| `lfmchat` | [workers/lfmchat/index.js](file:///Users/abdulaziz/repos/Distrbuted_LLM/workers/lfmchat/index.js) | chat page, `/api/chat`, `Tokenizer` DO (BPE built from the GGUF header) |
| `lfm-a` | [workers/lfm-a/index.js](file:///Users/abdulaziz/repos/Distrbuted_LLM/workers/lfm-a/index.js) | shard A: `token_embd` + blocks 0-3 + output logits |
| `lfm-b` | same bundle as `lfm-a`, `ROLE=B` | shard B: blocks 4-13 |
| `m.wasm` / `n.wasm` | in `workers/lfm-a/` | `quant` + `matvec`/`repack` kernels, 1,396 / 1,118 bytes |

`ROLE` is the only difference between the two shards: `lo = A ? 0 : 4, hi = A ? 4 : 14`.
Generation is `A.step() -> B.run() -> A.head()` — one RPC per token, because A needs B's
output to score logits.

Bundle checksums of the deployed versions are in [SHA256SUMS](file:///Users/abdulaziz/repos/Distrbuted_LLM/SHA256SUMS).

## Memory budget

The 128 MB per-isolate ceiling (JS heap **and** WASM memory, both plans) is the hard wall.
Measured against `LFM2.5-230M-QAD-Q4_0.gguf` (149,081,056 bytes, metadata ends at 2,387,933):

| | shard A | shard B |
| --- | --- | --- |
| block weights (Q4_0) | 26.6 MB | 65.0 MB |
| `token_embd` requantised Q6_K -> Q4_0 | 37.7 MB | — |
| KV cache at `MAXPOS = 768` | 3.1 MB (1 attn layer) | 15.7 MB (5 attn layers) |
| **resident** | **~75 MB** | **~81 MB** |

Attention is in blocks 2, 4, 6, 8, 10, 12; the rest are `shortconv`. So the split is not
balanced by memory: A pays for the 65,536-token embedding because it also owns the output
logits (the embedding is the output matrix).

## Measured (2027-01-01)

| Case | Result |
| --- | --- |
| Warm reply, 17-token prompt | TTFT 0.47 s, 45-55 tok/s |
| Cold reply | 4.5-5.9 s, almost all weight loading |
| 498-token prompt, 40-token reply | TTFT 11.5-13.6 s batched (14.6-17.7 s unbatched) |
| Long context generation | 20-30 tok/s |

Kernel throughput is ~6.5 GMAC/s on real weights (~11-12 GMAC/s microbenchmarked) over
~229M MAC/token; a laptop with AVX2 and 20-40 GB/s of RAM bandwidth does the same model at
100-200 tok/s, which is the gap this project works against.

## Backing up and redeploying

```sh
export CLOUDFLARE_API_TOKEN=...      # Scripts:Edit
scripts/pull.sh lfm-a lfmchat        # deployed bundle -> workers/<name>/
scripts/deploy.sh lfm-a              # workers/lfm-a -> deployed, bindings from settings.json
scripts/deploy.sh lfm-b              # uses ../lfm-a/index.js with ROLE=B
```

Testing from this Mac works because the workers.dev URLs are reachable:

```sh
curl -sN -X POST https://lfmchat.azizadnan370.workers.dev/api/chat -d 'hello'
```

Gotchas learned the hard way:

- A bundle must export every Durable Object class a binding declares *for that script*, or
  `PUT /content` fails with error `10064`. `lfm-a`/`lfm-b` export `Shard`; `lfmchat` exports
  only `Tokenizer`, and its `A` binding reaches `Shard` through `script_name: "lfm-a"`.
- `PUT .../content` preserves existing bindings; `PATCH .../settings` is for binding-only
  changes.
- Workers Free gives 10 ms CPU per plain HTTP invocation, 50 external subrequests,
  1,000 internal (DO) subrequests, and 100,000 requests/day. DO invocations get 30 s of CPU
  per incoming request, which is why the inference has to live inside objects.
- DO placement cannot be controlled. `locationHint: "weur"` is set on every stub; the
  `lfm-o1`/`lfm-o2` scorer experiment (deleted 2027-01-01) showed a peer can still sit
  ~13 ms away, which is more than the work it saves.

## Open cost: cold start

Each cold shard re-downloads and re-quantises: A streams 2.4 MB of header + 26.6 MB of
blocks + 55.1 MB of Q6_K embedding, B streams 2.4 MB + 65.0 MB. Three fixes, cheapest first:

1. The header range is `bytes=0-16777215` but metadata ends at byte 2,387,933 — ~28 MB of
   the ~151 MB downloaded per cold start is thrown away.
2. Bake the Q4_0 images offline (the requantisation in `init()` is deterministic) and let a
   shard memcpy instead of compute.
3. Ship those images as Workers **static assets** (25 MiB per file on Free) so a waking shard
   reads its weights from local disk instead of Hugging Face.


## Prepared weights in R2 (migration branch)

The `feat/r2-prepared-weights` branch moves GGUF parsing, Q6_K-to-Q4_0 embedding conversion, and Q4_0 WASM repacking into a one-time offline preparation step. The shard Workers then load the already-packed shard artifacts from the `distributed-llm-weights` R2 bucket; the tokenizer reads its extracted vocabulary/merges JSON from the same bucket.

The artifact builder is:

```sh
node scripts/prepare-weights.mjs
```

It writes `artifacts/weights/v1/{manifest.json,shard-a.bin,shard-b.bin,tokenizer.json}`. The manifest records tensor offsets, lengths, matrix dimensions, and SHA-256 digests. The shard loader reads only the required byte ranges from R2 and does not call Hugging Face or `repack()` during startup.

To run the manual GitHub Actions upload workflow, add these repository Actions secrets:
- `R2_ACCESS_KEY_ID`
- `R2_SECRET_ACCESS_KEY`

Use an R2 S3 token scoped only to the `distributed-llm-weights` bucket with object read/write permissions. Then run **Actions → Prepare and upload model weights → Run workflow**. The upload workflow does not deploy Workers. Deploy only after the generated artifacts have been validated against the original runtime and tokenizer.

The R2 bucket is in APAC. The production Workers have not been changed by this branch.
