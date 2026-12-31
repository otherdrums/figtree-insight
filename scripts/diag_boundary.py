#!/usr/bin/env python3
"""Diagnostic: does scaling the boundary norm help pass rate? Per-task sensitivity?

1. Per-task worst-token logprob with zero vs the trained boundary.
2. Pass-rate probe on the 4 train tasks at boundary scales k in {0,1,2,4} (seed 0).
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from bench.runner import load_tasks, run_task
from rudder.backends.llama_cpp_http import InsightServerClient
from rudder.learners.spsa import chat_prompt_for

TRAIN = ["hard05_parse_int", "hard09_dedupe_sorted", "hard11_lru2", "hard14_eval_rpn"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--endpoint", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--boundary", required=True)
    args = ap.parse_args()

    client = InsightServerClient(args.endpoint)
    caps = client.capabilities()
    layer = caps.get("crystal_layer_default", 24)
    v = np.load(args.boundary).astype(np.float32)
    tasks = [t for t in load_tasks(args.tasks) if t.id in TRAIN]

    print(f"boundary norm: {np.linalg.norm(v):.3f}")

    # 1) per-task worst-token logprob: zero vs boundary
    print("\n== worst-token logprob: zero vs boundary ==")
    for t in tasks:
        prompt = chat_prompt_for(t)
        vals = []
        for label, vec in [("zero", np.zeros_like(v)), ("boundary", v)]:
            client.apply(vector=vec, layer=layer)
            try:
                r = client.logprob(pairs=[{"prompt": prompt, "continuation": t.gold_solution}])
            finally:
                client.clear()
            per = r["logprobs"][0].get("per_token") or []
            worst = min(per) if per else float("nan")
            vals.append(worst)
        d = vals[1] - vals[0]
        print(f"  {t.id}: zero {vals[0]:.3f} -> boundary {vals[1]:.3f}  (d={d:+.3f})")

    # 2) pass-rate probe at scales
    print("\n== pass rate at scales (seed 0, temp 0) ==")
    for k in [0, 1, 2, 4]:
        passes = 0
        for t in tasks:
            client.apply(vector=(k * v).astype(np.float32), layer=layer)
            try:
                r = run_task(
                    t,
                    endpoint=args.endpoint,
                    model=args.model,
                    mode="probe",
                    max_turns=1,
                    temperature=0.0,
                    max_tokens=1024,
                    seed=0,
                )
            finally:
                client.clear()
            passes += int(r.success)
        print(f"  scale {k}x: {passes}/{len(tasks)}")


if __name__ == "__main__":
    main()
