# Model-independent quantization compiler boundary

This milestone borrows the *method* used by LookAtMyQuant, not its Python/MLX/CUDA runtime or its experimental trellis format.

## Pipeline
1. **Inspect** a source checkpoint (GGUF or SafeTensors) and normalize model metadata, tensor names, shapes, layer ownership, tied embeddings, and architecture capabilities.
2. **Calibrate** each tensor or execution group against a full-precision reference. Store paired reference/candidate logits for the same prompt and next-token position. The runtime computes stable KL(reference || candidate), token count and top-1 agreement. Calibration values are never guessed or filled with synthetic defaults.
3. **Allocate** the exact serialized-byte budget using the sparse multiple-choice knapsack in `runtime/quantization/allocator.mjs`. A sensitivity multiplier can prioritize tensors whose errors have a larger downstream effect. This is a proxy objective; final model-level validation is still mandatory.
4. **Plan** a per-tensor checkpoint allocation by joining the GGUF inventory to the calibration report. The plan explicitly labels whether each selected dtype requires conversion.
5. **Convert and verify** in a later backend: emit exact payloads, verify tensor lengths/hashes, no missing/duplicate tensors, manifest consistency, then compare full-model logits against the source model.

## Implemented
- Exact GGUF block byte accounting for F16, BF16, F32, Q4_K, Q5_K and Q6_K.
- Stable logit KL calculation and calibration aggregation by tensor/dtype.
- Calibration report schema validation, minimum sample gates, and top-1 agreement.
- Exact-byte allocation from measured per-tensor KL, with optional sensitivity weighting.
- Checkpoint quantization planner joins actual tensor inventory to measured candidates and reports conversion requirements honestly.
- Generic contiguous layer-to-shard packing with configurable memory reserve.
- GGUF architecture metadata normalization for Qwen3, Qwen2, Llama, Mistral, Gemma, Phi-3 and DeepSeek2 identifiers. Only Qwen3 is currently connected to a Worker execution adapter.

## CLI

The allocation tool can be run with Node.js without adding dependencies:

\`\`\`sh
node scripts/build-quantization-plan.mjs tensor-inventory.json paired-logits.jsonl 120000000 quantization-plan.json
\`\`\`

The inventory is a JSON object containing the parsed GGUF tensor descriptors (names, shapes, source dtype and source byte lengths). The JSONL file contains paired reference/candidate vocabulary logits, one record per next-token position and per tensor/dtype intervention. This CLI computes calibration metrics and writes both the calibration report and allocation plan. It does not run model inference or convert tensor payloads.

## Important boundary
The calibration API requires paired logits produced by actual reference and candidate model runs. This repository does not yet include a local reference backend or tensor requantization kernels. Therefore it cannot yet generate a real Qwen3-4B calibration report or converted mixed-precision checkpoint by itself. A conversion plan is not a converted model.

LookAtMyQuant's useful idea is to measure compression damage per tensor and spend a fixed storage budget where it buys the most quality. Its own compiler/runtime targets MLX/CUDA/Swift. Those kernels cannot simply be copied into Cloudflare Workers. GGUF remains the interchange format until a new encoding has a proven Worker decoder and parity tests.

## Next gates
- Add a reproducible reference runner (llama.cpp or Transformers) and candidate quantization runner for Qwen3-4B.
- Produce a real calibration report on a fixed prompt corpus with at least 128 next-token positions per candidate.
- Add actual tensor conversion or use pre-quantized source checkpoints; verify output bytes against the selected GGUF layout.
- Add a checkpoint builder that emits selected tensor objects and a signed manifest.
- Compare real-checkpoint logits with the reference model and benchmark Worker CPU/memory before production.
