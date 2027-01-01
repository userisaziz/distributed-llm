# Model-agnostic distributed inference architecture

## Runtime contract
The model manifest is the source of truth for architecture, tensor dimensions, tokenizer, quantization, context length and weight-shard placement. Runtime code must not infer these from a model name or hardcode LFM dimensions.

## Components
- API: validates OpenAI-compatible chat-completion requests.
- Registry: resolves an architecture adapter from the manifest.
- Format loaders: read GGUF metadata/tensor tables and SafeTensors metadata/ranges.
- Quantization codec: owns block parsing, dequantization and dot-product kernels. Q4_0 and Q4_K are separate implementations.
- Architecture adapter: defines layer graph and attention/cache semantics. Qwen3 GQA is not interchangeable with LFM short-convolution blocks.
- Planner: chooses layer/tensor partitioning from measured weight bytes, memory budgets and communication cost.
- Scheduler: bounds active generations and queue depth. The process-local scheduler is a test primitive; the per-model ModelAdmission Durable Object is the global lease gate.
- Session store: isolates prompt state, KV cache, sampling state and cancellation by opaque session ID. Each active session must have a single owner; never use a shared default session name.
- Workers: provide routing, object ownership, streaming and storage. They are not assumed to be fast CPU accelerators.

## Multi-user capacity
Open connections are not the capacity metric. Track active generations, queued requests, TTFT, inter-token latency, aggregate tokens/sec, per-session KV bytes and rejection count. Apply admission control before allocating KV memory.

Resident memory = shard weights + runtime reserve + active sessions * (KV bytes/session + scratch bytes/session). This is only a memory upper bound; CPU, DO concurrency, network round trips and account quotas can lower it.

The ModelAdmission Durable Object uses transactional leases with expiry and explicit acquire/release/renew endpoints. It requires an ADMISSION_TOKEN secret and a MAX_ACTIVE_GENERATIONS setting. Bind one named Durable Object instance per model; do not expose it as a public API route. Leases must be released in a finally block and renewed during long generations.

## Qwen3-4B target
The example manifest is a metadata contract, not a claim that Qwen3 inference is implemented. A production loader must inspect the actual GGUF header and tensor table, validate every tensor shape/type/offset, and build a prepared artifact. The Qwen3 adapter must implement RMSNorm, RoPE, GQA attention, Q/K normalization, KV cache, gated SiLU MLP, residuals, tokenizer and chat template. Logit parity against a trusted reference is a release gate.

## Rollout
1. Keep existing LFM2.5 production Workers untouched.
2. Add manifest, architecture and codec contracts with tests.
3. Implement generic GGUF/SafeTensors readers and Q4_0/Q4_K codecs with fixtures.
4. Port LFM2.5 behind an adapter as regression implementation.
5. Implement Qwen3 adapter and validate logits/tokenizer against a trusted reference.
6. Bind durable per-model admission and session ownership; verify session isolation.
7. Run streaming load tests at 1/2/5/10/20 active generations.
8. Deploy to staging only after correctness, memory and load-test gates pass.

## Non-goals
Do not merge an LFM-specific microkernel into the generic runtime contract. Do not claim arbitrary models work just because a manifest validates. Do not promise concurrency from open-connection limits. Do not deploy Qwen3 to production until end-to-end reference comparison succeeds.
