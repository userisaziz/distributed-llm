#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$ROOT/models"
python -m pip install --user --upgrade huggingface_hub
hf download Qwen/Qwen3-4B-GGUF Qwen3-4B-Q4_K_M.gguf --local-dir "$ROOT/models"
test -s "$ROOT/models/Qwen3-4B-Q4_K_M.gguf"
echo "Model ready: $ROOT/models/Qwen3-4B-Q4_K_M.gguf"
