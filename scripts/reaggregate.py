#!/usr/bin/env python3
"""Rebuild a sweep's top-level aggregates from per-seed events.jsonl files.

Use after a per-seed repair re-run (e.g. a seed containing a client-side
server_error gets re-run into the sweep dir). Replicates bench/sweep.py's
aggregate.json / aggregate.md / per_task_matrix.csv exactly, so downstream
consumers (run_treatment.py diffs against aggregate.json) are unaffected.

Usage:
  python scripts/reaggregate.py --dir results/runs/<sweep> \
      --seeds 730608542,710864062,... --max-turns 1
"""

import argparse
import csv
import json
from pathlib import Path


def load_events(seed_dir: Path) -> list[dict]:
    events = seed_dir / "events.jsonl"
    if not events.exists():
        raise SystemExit(f"missing {events}")
    return [json.loads(line) for line in events.read_text().splitlines() if line.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="sweep out dir")
    ap.add_argument("--seeds", required=True, help="comma-separated seeds")
    ap.add_argument("--max-turns", type=int, default=1)
    ap.add_argument("--tag", default=None, help="override aggregate tag (default: keep old)")
    args = ap.parse_args()

    out = Path(args.dir)
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    per_seed = {}
    per_task: dict[str, dict[str, dict]] = {}
    n_tasks = None
    for seed in seeds:
        sdir = out / f"seed_{seed}"
        events = load_events(sdir)
        if n_tasks is None:
            n_tasks = len(events)
        assert len(events) == n_tasks, f"seed {seed}: {len(events)} events != {n_tasks}"
        passes = sum(1 for e in events if e["success"])
        per_seed[seed] = passes
        for e in events:
            tid = e["task_id"]
            per_task.setdefault(tid, {})[seed] = {
                "success": bool(e["success"]),
                "failure": e.get("failure_mode"),
                "turns": (
                    e["turns_to_solution"] if e["turns_to_solution"] is not None else args.max_turns
                ),
                "tokens": (e.get("tokens_in_total") or 0) + (e.get("tokens_out_total") or 0),
            }

    old_agg = out / "aggregate.json"
    tag = args.tag
    if tag is None:
        try:
            tag = json.loads(old_agg.read_text()).get("tag", "") if old_agg.exists() else ""
        except Exception:  # noqa: BLE001
            tag = ""

    # per_task_matrix.csv
    with (out / "per_task_matrix.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["task_id"] + [f"seed_{s}" for s in seeds] + ["passes", "pass_rate"])
        for task_id in sorted(per_task):
            row = [task_id]
            passes = 0
            for s in seeds:
                cell = per_task[task_id][s]
                if cell["success"]:
                    passes += 1
                    row.append("pass")
                else:
                    row.append(f"fail:{cell['failure']}")
            row += [passes, f"{100.0 * passes / len(seeds):.1f}%"]
            w.writerow(row)

    per_seed_pass = {
        str(s): round(100.0 * per_seed[s] / n_tasks, 10) for s in seeds
    }  # match sweep.py float math
    mean_pass = sum(per_seed_pass.values()) / len(seeds)
    agg = {
        "seeds": seeds,
        "n_tasks": n_tasks,
        "tag": tag,
        "per_seed_pass_rate": per_seed_pass,
        "mean_pass_rate": mean_pass,
        "per_task": {
            tid: {
                "passes": sum(1 for s in seeds if per_task[tid][s]["success"]),
                "n_seeds": len(seeds),
                "failures_by_seed": {
                    str(s): per_task[tid][s]["failure"]
                    for s in seeds
                    if not per_task[tid][s]["success"]
                },
                "mean_turns": sum(per_task[tid][s]["turns"] for s in seeds) / len(seeds),
                "mean_tokens": sum(per_task[tid][s]["tokens"] for s in seeds) / len(seeds),
            }
            for tid in sorted(per_task)
        },
    }
    (out / "aggregate.json").write_text(json.dumps(agg, indent=2) + "\n")

    lines = ["# Multi-seed aggregate", ""]
    lines += [
        f"- seeds: {seeds}",
        f"- mean pass rate: **{mean_pass:.1f}%** ({mean_pass / 100 * n_tasks:.2f} of {n_tasks} tasks on average)",
        f"- per-seed pass rates: "
        + ", ".join(f"seed {s}: {per_seed_pass[str(s)]:.1f}%" for s in seeds),
        "",
        "| task | " + " | ".join(f"s{s}" for s in seeds) + " | passes |",
        "|" + "---|" * (len(seeds) + 2),
    ]
    for tid in sorted(per_task):
        cells = ["pass" if per_task[tid][s]["success"] else "FAIL" for s in seeds]
        p = sum(1 for s in seeds if per_task[tid][s]["success"])
        lines.append(f"| {tid} | " + " | ".join(cells) + f" | {p}/{len(seeds)} |")
    lines.append("")
    (out / "aggregate.md").write_text("\n".join(lines) + "\n")

    print(
        json.dumps(
            {
                "dir": args.dir,
                "seeds": seeds,
                "per_seed_passes": {str(s): per_seed[s] for s in seeds},
                "mean_pass_rate": f"{mean_pass:.1f}%",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
