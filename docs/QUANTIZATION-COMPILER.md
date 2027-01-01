# Model-independent quantization compiler boundary

This milestone borrows the *method* used by LookAtMyQuant, not its Python/MLX/CUDA runtime or its experimental trellis format.

## Pipeline

1. **Inspect** a source checkpoint (GGUF or SafeTensors) and normalize model metadata, tensor names, shapes, layer ownership, tied embeddings, and architecture capabilities.
2. **Calibrate** each tensor or execution group against a full-precision reference. Store measured KL divergence (and optionally task-specific metrics) for each supported encoding. Measurements must be produced by a real reference run; the planner never fabricates them.
3. **Allocate** the exact serialized-byte budget using the sparse multiple-choice knapsack in `runtime/quantization/allocator.mjs`. A sensitivity multiplier can prioritize tensors whose errors have a larger downstream effect. This is a proxy objective; final model-level validation is still mandatory.
4. **Pack** selected tensors into contiguous Worker shards under both a weight ceiling and a runtime reserve.
5. **Verify** the emitted checkpoint: exact tensor byte lengths, hashes, no missing/duplicate tensors, manifest consistency, then compare logits against the source model.

## Current implementation

- Exact GGUF block byte accounting for F16, BF16, F32, Q4_K, Q5_K and Q6_K.
- Exact-byte sparse DP allocation from externally measured per-tensor KL values.
- Sensitivity-weighted objective and strict feasibility checks.
- Generic contiguous layer-to-shard packing with a configurable memory reserve.
- GGUF architecture metadata normalization for Qwen3, Qwen2, Llama, Mistral, Gemma, Phi-3 and DeepSeek2 identifiers. Only Qwen3 is currently connected to a Worker execution adapter; recognizing metadata is not a claim that every family can execute.
- No conversion kernel or calibration harness is claimed by this milestone. The current Qwen3 runtime continues to consume its existing GGUF-derived tensors.

## Why this boundary

LookAtMyQuant's useful idea is to measure compression damage per tensor and spend a fixed storage budget where it buys the most quality. Its own compiler can use PyTorch, Transformers and llama.cpp and its runtime targets MLX/CUDA/Swift. Cloudflare Workers have different CPU, memory, execution-time and storage constraints, so those kernels cannot simply be copied. GGUF is retained as the interchange format until a new encoding has a proven Worker decoder and parity tests.

## Follow-on gates

- Architecture inspection adapters for Qwen, Llama, Gemma and other decoder-only families.
- Reproducible calibration corpus manifests and held-out evaluation.
- Actual Q4_K/Q5_K/Q6_K vs BF16 logit KL measurements on Qwen3-4B.
- A checkpoint builder that emits the selected per-tensor GGUF-compatible objects and a signed manifest.
- Worker CPU/memory profiling and real-checkpoint logits parity before any production deployment.
