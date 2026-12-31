#!/usr/bin/env python3
"""Sprint 2 behavioral arms: bare vs with-context pass rates over the
context_style suite, 5 standard seeds each.

Measures how much of the gold behavior the context actually carries (the
distillable ceiling) before any training. Paired protocol: same seeds, same
binary, same day; context placed in the system message verbatim on the
context arm only.

Output:
  <out>.jsonl     one line per generation
  <out>.json      per-task / per-arm pass counts
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench.runner import load_tasks, run_task

STOCK_SEEDS = [730608542, 710864062, 859516007, 242281076, 988695348]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="data/tasks/context_style.jsonl")
    ap.add_argument("--endpoint", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--seeds",
        default=",".join(map(str, STOCK_SEEDS)),
        help="comma-separated seeds",
    )
    ap.add_argument(
        "--gap",
        type=float,
        default=0.0,
        help="seconds to sleep between generations (politeness under contention)",
    )
    args = ap.parse_args()

    tasks = load_tasks(args.tasks)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    out_jsonl = Path(args.out + ".jsonl")
    out_sum = Path(args.out + ".json")

    per_arm: dict[str, dict[str, int]] = {}
    for arm in ("arm_bare", "arm_context"):
        per_task: dict[str, int] = {}
        for t in tasks:
            passes = 0
            for s in seeds:
                r = run_task(
                    t,
                    endpoint=args.endpoint,
                    model=args.model,
                    mode="baseline",
                    max_turns=1,
                    temperature=0.2,
                    max_tokens=1536,
                    seed=s,
                    system_extra=(t.context if arm == "arm_context" else ""),
                )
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
                                "tokens": r.tokens_in_total + r.tokens_out_total,
                            }
                        )
                        + "\n"
                    )
                print(
                    json.dumps({"arm": arm, "task": t.id, "seed": s, "ok": r.success}),
                    flush=True,
                )
                if args.gap:
                    import time

                    time.sleep(args.gap)
            per_task[t.id] = passes
            print(json.dumps({arm: per_task}), flush=True)
        per_arm[arm] = per_task

    summary = {
        "seeds": seeds,
        "n_tasks": len(tasks),
        "per_arm": per_arm,
        "arm_bare_total": sum(per_arm["arm_bare"].values()),
        "arm_context_total": sum(per_arm["arm_context"].values()),
        "n_generations": 2 * len(tasks) * len(seeds),
    }
    out_sum.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
