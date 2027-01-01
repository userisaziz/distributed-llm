# Implementation status

This branch is an incremental model-runtime foundation, not yet a drop-in runtime for arbitrary Hugging Face models.

## Implemented in this branch
- Versioned model manifest validation and architecture/codec registries.
- GGUF v2/v3 metadata and tensor table parsing; SafeTensors header/range parsing.
- Q4_0 and Q4_K block decoders (Q4_K uses the GGML 256-value / 144-byte block layout).
- Portable reference kernels for RMSNorm, SiLU, stable softmax, RoPE, grouped-query attention, and dense linear projection. These are correctness/reference implementations, not optimized inference kernels.
- Architecture execution-plan adapters for Qwen3, Llama, Mistral, and Qwen2.
- Session/admission abstractions, capacity planner, and load-test harness from the initial foundation.

## Executable reference milestone added
- Qwen3 decoder now executes embeddings, Q/K/V projections, per-head Q/K RMSNorm, NeoX-style RoPE, GQA attention with per-session KV arrays, output projection, gated SiLU MLP, final norm and logits.
- Greedy token generation and context-bound checks are implemented.
- SafeTensors F32/F16/BF16 decoding and a loader path connect SafeTensors files to the Qwen3 reference decoder.
- Synthetic tiny-model tests exercise prefill, incremental decode, KV isolation, generation and SafeTensors-to-logits execution.

## Not yet supported as production-ready models
- No tokenizer implementation or chat-template engine is connected to the decoder; callers must supply token IDs.
- No streaming/sharded SafeTensors loader, GGUF-to-HF tensor-name mapping, or full GGUF quantized tensor decoding. The SafeTensors loader currently materializes selected files in memory.
- Q4_K decoder still needs non-zero parity fixtures against an independently trusted GGML implementation; a zero-block test alone is not sufficient validation.
- No full transformer execution engine that wires model tensors through every layer.
- No optimized SIMD/WASM/GPU backend for the new reference kernels.
- No parity against Hugging Face/llama.cpp logits for a real Qwen3 checkpoint. Synthetic tests prove internal execution only.
- Admission/session services and continuous batching are not yet connected to a deployed inference gateway.
- No real multi-user staging capacity benchmark has been run for this generic runtime.

## Deployment policy
Do not merge or deploy this branch to production until codec fixtures, tokenizer/template tests, model-logit parity, resource-bound tests, and staging load tests pass. Existing LFM2.5 production remains the regression baseline.
