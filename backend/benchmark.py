#!/usr/bin/env python3
"""Measure llama.cpp decode throughput using its server timing metadata."""
import json
import os
import statistics
import time
import urllib.request

BASE = os.getenv("LLAMA_SERVER_URL", "http://127.0.0.1:8080").rstrip("/")
KEY = os.getenv("LLAMA_API_KEY", "")
PROMPT = os.getenv("BENCH_PROMPT", "Explain why memory bandwidth matters for CPU language model inference.")
TOKENS = int(os.getenv("BENCH_TOKENS", "128"))
TRIALS = int(os.getenv("BENCH_TRIALS", "3"))


def run_once():
    body = json.dumps({
        "model": "Qwen3-4B",
        "messages": [{"role": "user", "content": PROMPT}],
        "temperature": 0,
        "max_tokens": TOKENS,
        "stream": False,
    }).encode()
    headers = {"content-type": "application/json"}
    if KEY:
        headers["authorization"] = "Bearer " + KEY
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=body, headers=headers)
    started = time.perf_counter()
    with urllib.request.urlopen(req, timeout=900) as response:
        payload = json.loads(response.read())
    wall = time.perf_counter() - started
    timings = payload.get("timings") or {}
    n = int(timings.get("predicted_n", 0))
    ms = float(timings.get("predicted_ms", 0))
    if n <= 0 or ms <= 0:
        raise RuntimeError("llama.cpp did not return predicted_n/predicted_ms timing metadata: " + json.dumps(payload)[:1000])
    return n / (ms / 1000), wall, n


def main():
    print(f"Model=Qwen3-4B tokens={TOKENS} trials={TRIALS}")
    rates = []
    for index in range(TRIALS):
        rate, wall, count = run_once()
        rates.append(rate)
        print(f"trial {index + 1}: decode={rate:.2f} tok/s generated={count} wall={wall:.2f}s")
    print(f"median decode throughput: {statistics.median(rates):.2f} tok/s")
    print("target: 40.00 tok/s" if statistics.median(rates) >= 40 else "target not met: 40.00 tok/s")


if __name__ == "__main__":
    main()
