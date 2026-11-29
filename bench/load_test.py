"""Load-test an OpenAI-compatible server.

    python -m bench.load_test --name ft_r32 --model gl
    python -m bench.load_test --name zero_shot --model unsloth/Llama-3.2-1B-Instruct
    python -m bench.load_test --name few_shot  --model unsloth/Llama-3.2-1B-Instruct
"""

import argparse
import asyncio
import json
import time
from pathlib import Path

import httpx

from glc.metrics import load_split
from glc.prompts import build_messages, pick_shots

URL = "http://localhost:8000/v1/chat/completions"


def percentile(values, q):
    values = sorted(values)
    index = round((len(values) - 1) * q / 100)
    return values[index]


async def one_request(client, model, messages, sem, latencies, tokens):
    async with sem:                              # at most `concurrency` in flight
        start = time.perf_counter()
        r = await client.post(URL, json={"model": model, "messages": messages,
                                         "temperature": 0, "max_tokens": 16})
        r.raise_for_status()
        latencies.append(time.perf_counter() - start)
        tokens.append(r.json()["usage"]["prompt_tokens"])


async def run_level(model, conversations, concurrency):
    sem = asyncio.Semaphore(concurrency)
    latencies, tokens = [], []
    async with httpx.AsyncClient(timeout=120) as client:
        start = time.perf_counter()
        await asyncio.gather(*(one_request(client, model, m, sem, latencies, tokens)
                               for m in conversations))
        wall = time.perf_counter() - start

    return {
        "concurrency": concurrency,
        "p50_ms": percentile(latencies, 50) * 1000,
        "p95_ms": percentile(latencies, 95) * 1000,
        "req_per_s": len(conversations) / wall,
        "avg_prompt_tokens": sum(tokens) / len(tokens) if tokens else 0
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--requests", type=int, default=500)
    args = parser.parse_args()

    test = load_split("test")
    shots = pick_shots(load_split("train")) if args.name == "few_shot" else None
    conversations = [build_messages(d, shots) for d in test["description"][:args.requests]]

    runs = []
    for c in (1, 8, 32):
        r = asyncio.run(run_level(args.model, conversations, c))
        print(r)
        runs.append(r)
    Path("results/bench").mkdir(parents=True, exist_ok=True)
    Path(f"results/bench/{args.name}.json").write_text(json.dumps(runs, indent=2))


if __name__ == "__main__":
    main()