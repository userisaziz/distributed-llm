#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL_PATH="${MODEL_PATH:-$HOME/models/Qwen3-4B-Q4_K_M.gguf}"
LLAMA_SERVER_BIN="${LLAMA_SERVER_BIN:-$(command -v llama-server || true)}"
LLAMA_PORT="${LLAMA_PORT:-8081}"
GATEWAY_PORT="${GATEWAY_PORT:-3000}"
CTX_SIZE="${CTX_SIZE:-4096}"

if [[ -z "$LLAMA_SERVER_BIN" ]]; then
  echo "llama-server was not found. Build llama.cpp with Metal support and set LLAMA_SERVER_BIN." >&2
  echo "See local/README.md for setup." >&2
  exit 1
fi
if [[ ! -f "$MODEL_PATH" ]]; then
  echo "Model file not found: $MODEL_PATH" >&2
  echo "Set MODEL_PATH to your local Qwen3-4B Q4_K_M GGUF file." >&2
  exit 1
fi

LOG_FILE="${TMPDIR:-/tmp}/distributed-llm-llama-server.log"
"$LLAMA_SERVER_BIN" -m "$MODEL_PATH" --host 127.0.0.1 --port "$LLAMA_PORT" \
  --ctx-size "$CTX_SIZE" --n-gpu-layers 99 --flash-attn on \
  --parallel 1 --batch-size 512 --ubatch-size 128 >"$LOG_FILE" 2>&1 &
LLAMA_PID=$!
cleanup() { kill "$LLAMA_PID" 2>/dev/null || true; wait "$LLAMA_PID" 2>/dev/null || true; }
trap cleanup EXIT INT TERM

export LLAMA_SERVER_URL="http://127.0.0.1:$LLAMA_PORT"
export GATEWAY_PORT
for _ in $(seq 1 120); do
  if curl -fsS "$LLAMA_SERVER_URL/health" >/dev/null 2>&1; then break; fi
  if ! kill -0 "$LLAMA_PID" 2>/dev/null; then
    echo "llama-server exited. Last log lines:" >&2
    tail -n 60 "$LOG_FILE" >&2
    exit 1
  fi
  sleep 1
done
if ! curl -fsS "$LLAMA_SERVER_URL/health" >/dev/null 2>&1; then
  echo "llama-server did not become ready. See $LOG_FILE" >&2
  exit 1
fi
node "$ROOT/local/server.mjs"
