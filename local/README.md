# Local Qwen3 inference (no hosted GPU)

This is the recommended fast path when you want to keep inference compute off Cloudflare and avoid hosted GPU charges. It runs Qwen3 locally through llama.cpp and exposes a ChatGPT-style streaming UI at `http://127.0.0.1:3000`.

## Requirements

- Apple Silicon Mac (Metal-enabled llama.cpp build recommended).
- A local Qwen3-4B Q4_K_M GGUF file.
- Recent Node.js (22+) and CMake.

## Build llama.cpp with Metal

```sh
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
cmake -B build -DGGML_METAL=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -t llama-server
```

Set `LLAMA_SERVER_BIN` to the resulting `llama.cpp/build/bin/llama-server` if it is not on PATH.

## Model file

Place the Qwen3-4B Q4_K_M GGUF file at:

```
~/models/Qwen3-4B-Q4_K_M.gguf
```

Or set `MODEL_PATH=/absolute/path/to/model.gguf`.

## Run

From the repository root:

```sh
chmod +x scripts/run-local-qwen3.sh
MODEL_PATH="$HOME/models/Qwen3-4B-Q4_K_M.gguf" \
LLAMA_SERVER_BIN="$HOME/src/llama.cpp/build/bin/llama-server" \
./scripts/run-local-qwen3.sh
```

Open `http://127.0.0.1:3000`. The script starts llama.cpp on loopback port 8081, waits for its health endpoint, then starts the local chat gateway on port 3000. Ctrl+C stops both processes.

## Security and cost

- Both services bind to `127.0.0.1`; they are not exposed to your LAN or the public internet.
- Prompts and completions go from the browser to localhost and then to the local llama.cpp process.
- No Cloudflare Worker, R2 bucket, hosted GPU, or external inference API is used by this local UI.
- The only downloads are the model file and llama.cpp source/build dependencies.
- Do not change the existing LFM production Workers to use this backend.

## Tuning

The launcher defaults to context 4096, one parallel sequence, Flash Attention, and Metal offload for all supported layers. If memory pressure appears, lower `CTX_SIZE`; if your llama.cpp build lacks Metal, rebuild with `GGML_METAL=ON`. Benchmark warm TTFT and decode tokens/sec on the target machine rather than assuming a speed.
