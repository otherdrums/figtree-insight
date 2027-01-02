#!/usr/bin/env python3
"""Evaluate an all-layer (or any) steering chain against a cleared baseline.

For each task x seed, runs baseline (cleared) then treatment (chain applied),
paired, same conditions. Records per-seed failure_mode + wall time.

Usage:
  python scripts/eval_all_layer.py \
    --tasks data/tasks/context_style.jsonl \
    --endpoint http://192.168.10.222:8081 \
    --model /path/to/model.gguf \
    --boundary results/runs/all-layer-schedules/all_layer_instruction.npy \
    --layers 1-39 \
    --out results/runs/eval-instruction-ctx-style
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from bench.runner import load_tasks, run_task
from rudder.backends.llama_cpp_http import InsightServerClient

SEEDS = [730608542, 710864062, 859516007, 242281076, 988695348]


def parse_layers(s: str, n_layer: int) -> list[int]:
    s = s.strip()
    if "-" in s and "," not in s:
        a, b = s.split("-", 1)
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in s.split(",") if x.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--endpoint", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--boundary", required=True)
    ap.add_argument("--layers", default="1-39")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    ap.add_argument("--label", default="treatment")
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--max-tokens", type=int, default=1536)
    args = ap.parse_args()

    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    client = InsightServerClient(args.endpoint, timeout=600)
    caps = client.capabilities()
    dim = caps.get("n_embd", 2048)
    n_layer = caps.get("n_layer", 40)
    layers = parse_layers(args.layers, n_layer)
    layers = [l for l in layers if 1 <= l < n_layer]

    b = np.load(args.boundary).astype(np.float32)
    expected = (dim * len(layers),)
    assert b.shape == expected, f"boundary shape {b.shape} != {expected} (dim={dim} layers={len(layers)})"

    tasks = load_tasks(args.tasks)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    jsonl_path = out / "results.jsonl"

    per_task = {}
    for t in tasks:
        task_rec = {"base": [], "treatment": []}
        for s in seeds:
            # baseline (cleared)
            t0 = time.time()
            r0 = run_task(t, endpoint=args.endpoint, model=args.model, mode="baseline",
                          max_turns=1, temperature=args.temperature, max_tokens=args.max_tokens, seed=s)
            rec0 = {"arm": "base", "task": t.id, "seed": s, "ok": r0.success,
                    "failure": r0.failure_mode, "wall_s": round(time.time() - t0, 1)}
            task_rec["base"].append(rec0)
            with jsonl_path.open("a") as f: f.write(json.dumps(rec0) + "\n")

            # treatment (applied)
            client.apply_chain(b, layers)
            t0 = time.time()
            try:
                r1 = run_task(t, endpoint=args.endpoint, model=args.model, mode="treatment",
                              max_turns=1, temperature=args.temperature, max_tokens=args.max_tokens, seed=s)
            finally:
                client.clear()
            rec1 = {"arm": "treatment", "task": t.id, "seed": s, "ok": r1.success,
                    "failure": r1.failure_mode, "wall_s": round(time.time() - t0, 1)}
            task_rec["treatment"].append(rec1)
            with jsonl_path.open("a") as f: f.write(json.dumps(rec1) + "\n")
            print(json.dumps({"task": t.id, "seed": s, "base": r0.success, "treatment": r1.success,
                              "base_fail": r0.failure_mode, "treat_fail": r1.failure_mode}), flush=True)

        per_task[t.id] = {
            "base": sum(x["ok"] for x in task_rec["base"]),
            "treatment": sum(x["ok"] for x in task_rec["treatment"]),
            "n": len(seeds),
            "base_failures": [x["failure"] for x in task_rec["base"] if not x["ok"]],
            "treatment_failures": [x["failure"] for x in task_rec["treatment"] if not x["ok"]],
        }
        print(json.dumps({"task": t.id, **per_task[t.id]}), flush=True)

    summary = {
        "label": args.label,
        "boundary": args.boundary,
        "layers": layers,
        "n_layers": len(layers),
        "seeds": seeds,
        "tasks": [t.id for t in tasks],
        "per_task": per_task,
        "base_total": sum(v["base"] for v in per_task.values()),
        "treatment_total": sum(v["treatment"] for v in per_task.values()),
        "n": len(tasks) * len(seeds),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
