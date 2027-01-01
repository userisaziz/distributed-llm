# Implementation status

| Workstream | Branch status | Remaining before production |
|---|---|---|
| 1. Model manifest | Schema, validator and Qwen3 example | Validate against actual GGUF metadata |
| 2. Tensor/weight loader | Contract defined in architecture docs | Generic GGUF and SafeTensors parsers, range/checksum tests |
| 3. Quantization backends | Registry contract | Implement and parity-test Q4_0 and Q4_K separately |
| 4. Architecture adapters | Registry and Qwen3 GQA layer-plan contract | Complete Qwen3 ops; port LFM as second adapter |
| 5. Session isolation | TTL storage abstraction and strict session IDs | Durable Object owner, race tests, no shared fallback IDs |
| 6. Scheduler/batching | Bounded FIFO scheduler primitive and cancellation | Durable per-model coordinator and continuous batching |
| 7. Distributed planner | Memory estimator and layer partition planner | Tensor parallelism, measured network cost, actual artifact placement |
| 8. Benchmarking | Capacity model and test contracts | Real Worker load generator, 1/2/5/10/20 session measurements |

This branch is not deployed. Existing production LFM2.5 Workers remain unchanged.
