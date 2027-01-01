# Qwen3 text-generation integration

This milestone adds the model-independent components around the existing transformer-layer executor:

- Qwen2 byte-level BPE tokenization from GGUF token and merge metadata, including special tokens.
- Qwen3 ChatML message formatting.
- Greedy, top-k and nucleus (top-p) sampling.
- Embedding-row decoding for F32/F16/BF16/Q4_K/Q6_K.
- Final RMS normalization and output-head projection, including vocabulary-row chunk projection.
- An autoregressive runtime that performs prompt prefill, logits projection, sampling and decode callbacks.

## Runtime contract

```js
const runtime = new Qwen3TextRuntime({
  tokenizer,
  embedToken: tokenId => embeddingStore.get(tokenId),
  forwardLayers: (hidden, state) => distributedLayerForward(hidden, state),
  finalNorm: hidden => rmsNorm(hidden, outputNorm),
  projectLogits: hidden => projectVocabulary({ bucket, chunks, hidden, hiddenSize, vocabSize })
});
for await (const token of runtime.generate({ messages, maxNewTokens: 128 })) {
  // token.text is the decoded token fragment
}
```

## Remaining checkpoint integration

The importer still needs to publish tokenizer metadata and import `token_embd.weight`, `output_norm.weight`, and `output.weight` (or prove tied embeddings). The output matrix must be partitioned by vocabulary rows: loading the complete matrix into one Worker exceeds the per-isolate memory budget. A chunked projection can calculate logits without retaining the full weight matrix.

The new runtime is callback-based and not yet wired to the deployed Worker. The current staging API only executes transformer blocks. End-to-end generation remains gated on actual GGUF tensor import, tokenizer parity against the reference tokenizer, all-shard KV-cache correctness, and a live prompt-to-text test.

## Staging API

Readiness (returns HTTP 200 only after tokenizer, embeddings, final norm and output head are in the manifest):

```sh
curl https://qwen3-4b-shards-staging.azizadnan370.workers.dev/v1/text/health
```

Basic text request:

```sh
curl -X POST https://qwen3-4b-shards-staging.azizadnan370.workers.dev/v1/chat \
  -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"Say hello."}],"max_new_tokens":16,"temperature":0}'
```

The endpoint is experimental. A successful readiness check proves the artifacts are present, not that a real generation has passed numerical parity or Worker CPU limits. Do not use it as a production endpoint.
