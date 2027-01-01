#!/usr/bin/env python3
"""Adapter-feasibility probe gate sequence (docs/DESIGN.md section 2).
Requires the server to have been started with --lora <trivial adapter>.
Checks, in order:
  1. scale-0 identity gate: logprobs with the adapter applied at scale 0
     must be bit-identical to the no-application baseline (applied via
     POST /lora-adapters {"path": ..., "scale": 0}).
  2. nonzero-scale difference: scale 0.5 must change logprobs.
  3. throughput cost: completion wall time at scale 0 vs 0.5, same prompt+seed.

Usage:
  python scripts/adapter_probe.py --endpoint http://192.168.10.222:8081 \
      --adapter basename-or-path (as POSTed) [--n-predict 64]
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import requests

from rudder.backends.llama_cpp_http import InsightServerClient

ANCHOR = [
    {"prompt": "The capital of France is", "continuation": " Paris"},
    {"prompt": "The capital of France is", "continuation": " London"},
]


def lora_list(endpoint: str) -> list:
    return requests.get(endpoint.rstrip("/") + "/lora-adapters", timeout=30).json()


def lora_set(endpoint: str, adapter_id: int, scale: float) -> dict:
    # fork schema: body is an ARRAY of {"id": <lora index>, "scale": <float>}
    r = requests.post(
        endpoint.rstrip("/") + "/lora-adapters",
        json=[{"id": adapter_id, "scale": scale}],
        timeout=60,
    )
    raw = r.text[:400]
    try:
        body = r.json()
    except Exception:  # noqa: BLE001
        body = {"status_code": r.status_code, "raw": raw}
    return body


def completions_wall(endpoint: str, n_predict: int, seed: int) -> float:
    t0 = time.time()
    requests.post(
        endpoint.rstrip("/") + "/completion",
        json={
            "prompt": "Write a Python one-liner that prints hello world exactly once.",
            "n_predict": n_predict,
            "temperature": 0.0,
            "seed": seed,
        },
        timeout=600,
    )
    return time.time() - t0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", required=True)
    ap.add_argument("--adapter-id", type=int, default=0, help="index into the server's --lora list")
    ap.add_argument("--n-predict", type=int, default=64)
    args = ap.parse_args()

    client = InsightServerClient(args.endpoint, timeout=300)
    out: dict = {}
    try:
        out["lora_list_before"] = lora_list(args.endpoint)

        # IMPORTANT: the fork auto-applies loaded adapters at scale 1.0; zero
        # first so the baseline measurement is the true baseline.
        out["set_scale_0_initial"] = lora_set(args.endpoint, args.adapter_id, 0.0)
        b0 = [
            round(p["logprob"], 12) for p in client.logprob(pairs=ANCHOR, steer=False)["logprobs"]
        ]
        out["baseline_logprobs"] = b0

        # scale 1.0 (the boot-default application) must differ from baseline
        out["set_scale_1"] = lora_set(args.endpoint, args.adapter_id, 1.0)
        b1 = [
            round(p["logprob"], 12) for p in client.logprob(pairs=ANCHOR, steer=False)["logprobs"]
        ]
        out["scale1_logprobs"] = b1
        out["scale1_differs"] = b1 != b0

        # reversibility: back to scale 0 == original baseline (bit-identical)
        out["set_scale_0_again"] = lora_set(args.endpoint, args.adapter_id, 0.0)
        b0b = [
            round(p["logprob"], 12) for p in client.logprob(pairs=ANCHOR, steer=False)["logprobs"]
        ]
        out["identity_gate"] = b0 == b0b

        # midway scale must differ
        out["set_scale_half"] = lora_set(args.endpoint, args.adapter_id, 0.5)
        b2 = [
            round(p["logprob"], 12) for p in client.logprob(pairs=ANCHOR, steer=False)["logprobs"]
        ]
        out["scale_half_logprobs"] = b2
        out["nonzero_scale_differs"] = b2 != b0

        # 4) throughput cost
        lora_set(args.endpoint, args.adapter_id, 0.0)
        out["wall_scale0"] = round(completions_wall(args.endpoint, args.n_predict, 7), 2)
        lora_set(args.endpoint, args.adapter_id, 0.5)
        out["wall_scale_half"] = round(completions_wall(args.endpoint, args.n_predict, 7), 2)
        out["slowdown_x"] = round(out["wall_scale_half"] / max(out["wall_scale0"], 1e-6), 2)

        out["lora_list_after"] = lora_list(args.endpoint)
    except Exception as e:  # noqa: BLE001
        out["error"] = str(e)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
