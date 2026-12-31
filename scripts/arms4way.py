#!/usr/bin/env python3
"""Sprint 2 acceptance test: four-arm comparison on behavior-context tasks.

Arms (same seeds, same binary, same day):
  arm_bare             no context, no vector
  arm_context          context in system verbatim, no vector
  arm_vector           distilled residual applied (steering session), no context
  arm_vector_context   distilled residual + context

Measures (a) how much behavior the context carries, (b) how much the vector
recovers alone, (c) whether vector + context compose or cancel. Without
--vector only the two context arms run.

Steering sessions are per-generation apply/clear windows (v3 gatekeeper):
other tenants' requests WAIT during each window — use only when coordinated.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from bench.runner import load_tasks, run_task
from rudder.backends.llama_cpp_http import InsightServerClient

STOCK_SEEDS = [730608542, 710864062, 859516007, 242281076, 988695348]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="data/tasks/context_style.jsonl")
    ap.add_argument("--endpoint", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--vector", default=None, help="distilled boundary (.npy); enables vector arms")
    ap.add_argument("--layers", default=None, help="comma list for multi-layer chains")
    ap.add_argument("--task-ids", default=None, help="comma list; default = all tasks")
    ap.add_argument("--seeds", default=",".join(map(str, STOCK_SEEDS)))
    ap.add_argument(
        "--gap",
        type=float,
        default=0.0,
        help="seconds to sleep between generations (politeness under contention)",
    )
    args = ap.parse_args()

    tasks = load_tasks(args.tasks)
    if args.task_ids:
        want = set(args.task_ids.split(","))
        tasks = [t for t in tasks if t.id in want]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    out_jsonl = Path(args.out + ".jsonl")
    out_sum = Path(args.out + ".json")

    client = None
    vector = None
    layers = None
    if args.vector:
        client = InsightServerClient(args.endpoint)
        caps = client.capabilities()
        dim = caps.get("n_embd", 2048)
        layers = (
            [int(x) for x in args.layers.split(",")]
            if args.layers
            else [caps.get("crystal_layer_default", 24)]
        )
        vector = np.load(args.vector).astype(np.float32)
        assert vector.size == dim * len(layers), (
            f"vector size {vector.size} != dim {dim} x layers {len(layers)}"
        )

    arms = ["arm_bare", "arm_context"]
    if vector is not None:
        arms += ["arm_vector", "arm_vector_context"]

    per_arm: dict[str, dict[str, int]] = {a: {} for a in arms}
    for arm in arms:
        for t in tasks:
            passes = 0
            for s in seeds:
                use_ctx = "context" in arm
                use_vec = "vector" in arm
                if use_vec:
                    if len(layers) == 1:
                        client.apply(vector=vector, layer=layers[0])
                    else:
                        client.apply_chain(vector, layers)
                try:
                    r = run_task(
                        t,
                        endpoint=args.endpoint,
                        model=args.model,
                        mode="treatment" if use_vec else "baseline",
                        max_turns=1,
                        temperature=0.2,
                        max_tokens=1536,
                        seed=s,
                        system_extra=(t.context if use_ctx else ""),
                    )
                finally:
                    if use_vec:
                        client.clear()
                passes += int(r.success)
                with out_jsonl.open("a") as f:
                    f.write(
                        json.dumps(
                            {
                                "arm": arm,
                                "task": t.id,
                                "seed": s,
                                "ok": r.success,
                                "failure": r.failure_mode,
                            }
                        )
                        + "\n"
                    )
                print(
                    json.dumps({"arm": arm, "task": t.id, "seed": s, "ok": r.success}), flush=True
                )
                if args.gap:
                    import time

                    time.sleep(args.gap)
            per_arm[arm][t.id] = passes
            print(json.dumps({arm: per_arm[arm]}), flush=True)

    summary = {
        "seeds": seeds,
        "n_tasks": len(tasks),
        "vector": args.vector,
        "layers": layers,
        "per_arm": per_arm,
        "totals": {a: sum(per_arm[a].values()) for a in arms},
        "n_generations": len(arms) * len(tasks) * len(seeds),
    }
    out_sum.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
