#!/usr/bin/env python3
"""Layer-spread sensitivity probe: do slight random perturbations behave
differently when spread across many layers vs applied at one layer?

Arms (identical per-slice norm 0.5, same RNG seed per arm so directions are
comparable where possible):
  base          no steering
  l24           classic single crystal layer [24]
  l_all         all 40 layers
  l_even        every other layer (20 layers)
  l_early       first 10 layers
  l_anchors     12/24/36 (3-layer)
Each arm: identity-gate logprobs (zero chain), then 5-seed one-turn pass rates
on the two characterized borderline tasks (hard11_lru2, hard12_baseconv).

Reads a spread→behavior map, not an optimization: same conditions, same seeds,
same session (noise-floor paired).
"""

import argparse
import json
import time
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from bench.runner import load_tasks, run_task
from rudder.backends.llama_cpp_http import InsightServerClient

SEEDS = [730608542, 710864062, 859516007, 242281076, 988695348]

SPREADS = {
    "l24": [24],
    "l_all": list(range(1, 40)),  # server validates [1, n_layer): 1..39
    "l_even": list(range(2, 40, 2)),  # 19 layers
    "l_early": list(range(1, 11)),
    "l_anchors": [12, 24, 36],
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="data/tasks/hard15.jsonl")
    ap.add_argument("--endpoint", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--task-ids", default="hard11_lru2,hard12_baseconv")
    ap.add_argument("--per-slice-norm", type=float, default=0.5)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    client = InsightServerClient(args.endpoint, timeout=600)
    caps = client.capabilities()
    dim = caps.get("n_embd", 2048)
    if caps.get("n_layer"):
        n_layer = caps["n_layer"]
    else:
        n_layer = 40
    tasks = {t.id: t for t in load_tasks(args.tasks)}
    task_ids = [x.strip() for x in args.task_ids.split(",") if x.strip()]
    rng = np.random.default_rng(424242)

    results = {"config": {"per_slice_norm": args.per_slice_norm}, "arms": {}}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    for arm_name, layers in SPREADS.items():
        # server contract: layers must be in [1, n_layer)
        layers = [l for l in layers if 1 <= l < n_layer]
        flat = rng.standard_normal(dim * len(layers)).astype(np.float32)
        flat /= np.linalg.norm(flat) + 1e-9
        flat *= args.per_slice_norm * np.sqrt(len(layers))

        # identity gate with zero chain
        try:
            client.apply_chain(np.zeros(dim * len(layers), dtype=np.float32), layers)
            anchor = [
                {"prompt": "The capital of France is", "continuation": " Paris"},
                {"prompt": "The capital of France is", "continuation": " London"},
            ]
            steered_zero = [
                round(p["logprob"], 12) for p in client.logprob(pairs=anchor)["logprobs"]
            ]
        finally:
            client.clear()
        zero_ok = steered_zero == [
            round(p["logprob"], 12) for p in client.logprob(pairs=anchor, steer=False)["logprobs"]
        ]

        per_task: dict[str, dict] = {}
        per_task_details: dict[str, dict] = {}
        for tid in task_ids:
            if tid not in tasks:
                continue
            t = tasks[tid]
            passes = {}
            details: dict = {}
            for arm_apply, label in ((False, "base"), (True, "vector")):
                n_ok = 0
                per_seed = []
                for s in SEEDS:
                    if arm_apply:
                        client.apply_chain(flat, layers)
                    t0 = time.time()
                    try:
                        r = run_task(
                            t,
                            endpoint=args.endpoint,
                            model=args.model,
                            mode="treatment" if arm_apply else "baseline",
                            max_turns=1,
                            temperature=0.2,
                            max_tokens=1536,
                            seed=s,
                        )
                    finally:
                        if arm_apply:
                            client.clear()
                    per_seed.append(
                        {
                            "seed": s,
                            "ok": r.success,
                            "failure": r.failure_mode,
                            "wall_s": round(time.time() - t0, 1),
                        }
                    )
                    n_ok += int(r.success)
                passes[label] = n_ok
                details[label] = per_seed
            per_task[tid] = passes
            per_task_details[tid] = dict(details)
            print(
                json.dumps({"arm": arm_name, "task": tid, "layers": layers, **passes}),
                flush=True,
            )
        results["arms"][arm_name] = {
            "layers": layers,
            "zero_identity": zero_ok,
            "per_task": per_task,
            "details": per_task_details,
        }
        (out / "spread_probe.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
