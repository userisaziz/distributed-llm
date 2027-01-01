# Implementation status

| Workstream | Branch status | Remaining before production |
|---|---|---|
| 1. Model manifest | Versioned JSON schema, validator and Qwen3 example | Validate against actual GGUF metadata |
| 2. Tensor/weight loader | GGUF v2/v3 metadata/tensor-table reader and SafeTensors header/range reader | Tensor byte-size validation, streaming range loader, real-model fixtures |
| 3. Quantization backends | Codec registry and Q4_0 block decoder | Q4_K/Q4_K_M codec, reference parity and SIMD kernels |
| 4. Architecture adapters | Registry and Qwen3 GQA layer-plan contract | Full Qwen3 execution ops and port LFM as second adapter |
| 5. Session isolation | TTL session-store abstraction and strict session IDs | Wire each session to a dedicated Durable Object; enforce atomic creation and state lifecycle |
| 6. Scheduler/batching | Bounded FIFO process scheduler plus durable per-model lease admission DO | Bind and route production requests through it; add continuous batching |
| 7. Distributed planner | KV estimator and layer-shard memory planner | Tensor parallelism, measured network cost, actual artifact placement |
| 8. Benchmarking | Black-box streaming load test for 1/2/5/10/20 concurrent requests | Run against a deployed staging API and record actual results |

This branch is not deployed. Existing production LFM2.5 Workers remain unchanged. A Qwen3 manifest passing validation does not mean Qwen3 inference is ready: Q4_K_M decoding, the full Qwen3 execution graph, tokenizer, chat template, logits parity and staging load tests remain release blockers.
