#!/usr/bin/env python3
"""Synthetic giant-prompt stress for the ubatch-storm investigation.

POSTs one huge prompt (default ~175K tokens of numbered prose) to /completion
with a tiny n_predict, then reports wall time, completion tokens, and the
server's reported slot progress. The server log is the source of truth for
"failed to prepare attention ubatches" (storm) events.

Usage:
  python scripts/ubatch_stress.py --endpoint http://192.168.10.222:8081 \
      --n-target-tokens 175000 --timeout 7200
"""

import argparse
import json
import time

import requests


def build_prompt(n_target_tokens: int) -> str:
    # ~4-5 chars/token for prose; slight overshoot is fine
    n_chars = n_target_tokens * 5
    unit = (
        "The harbor records for the autumn quarter show progressively greater "
        "traffic across the northern piers, with approximately three hundred and "
        "forty vessels logged between the equinox and the end of December. "
    )
    parts = []
    i = 0
    total = 0
    while total < n_chars:
        parts.append(f"[{i % 1000:04d}] {unit}")
        total += len(parts[-1])
        i += 1
    return " ".join(parts)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", required=True)
    ap.add_argument("--n-target-tokens", type=int, default=175000)
    ap.add_argument("--n-predict", type=int, default=16, help="short decode tail")
    ap.add_argument("--timeout", type=int, default=7200)
    args = ap.parse_args()

    prompt = build_prompt(args.n_target_tokens)
    print(json.dumps({"prompt_chars": len(prompt)}), flush=True)

    t0 = time.time()
    r = requests.post(
        args.endpoint.rstrip("/") + "/completion",
        json={"prompt": prompt, "n_predict": args.n_predict, "temperature": 0},
        timeout=args.timeout,
    )
    wall = time.time() - t0
    r.raise_for_status()
    body = r.json()
    out = {
        "wall_s": round(wall, 1),
        "content": body.get("content", ""),
        "tokens_predicted": body.get("tokens_predicted"),
        "tokens_evaluated": body.get("tokens_evaluated"),
        "generation_settings": body.get("generation_settings", {}).get("n_ctx"),
    }
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
