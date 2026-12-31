from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from .report import summarize_results, write_reports
from .runner import load_tasks, run_suite


def cmd_sweep(args: argparse.Namespace) -> int:
    """Run the same suite across several seeds and aggregate per-task pass rates.

    Produces:
      <out>/seed_<N>/...      full per-seed reports (events.jsonl, per_task.csv, summary.*)
      <out>/per_task_matrix.csv  task x seed pass/fail matrix
      <out>/aggregate.json        mean pass rate + per-task pass counts
      <out>/aggregate.md
    """
    tasks = load_tasks(args.tasks)
    if args.split:
        tasks = [t for t in tasks if t.split == args.split]
    if args.limit:
        tasks = tasks[: args.limit]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    if not seeds:
        raise SystemExit("--seeds must be a comma-separated list of integers")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    per_seed_summaries: dict[int, dict] = {}
    per_task: dict[str, dict[int, dict]] = {}
    for seed in seeds:
        print(f"[sweep] seed={seed}", flush=True)
        results = run_suite(
            tasks,
            endpoint=args.endpoint,
            model=args.model,
            mode=args.mode,
            max_turns=args.max_turns,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            seed=seed,
            gap=args.gap,
        )
        run_meta = {
            "tasks": args.tasks,
            "endpoint": args.endpoint,
            "model": args.model,
            "mode": args.mode,
            "max_turns": args.max_turns,
            "temperature": args.temperature,
            "max_tokens": args.max_tokens,
            "seed": seed,
            "tag": args.tag,
        }
        write_reports(results, out / f"seed_{seed}", run_meta=run_meta)
        per_seed_summaries[seed] = summarize_results(results)
        for r in results:
            per_task.setdefault(r.task_id, {})[seed] = {
                "success": r.success,
                "failure": r.failure_mode,
                "turns": r.turns_to_solution,
                "tokens": r.tokens_in_total + r.tokens_out_total,
            }

    # per-task matrix csv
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

    per_seed_pass = {str(s): per_seed_summaries[s]["pass_rate"] for s in seeds}
    mean_pass = sum(per_seed_pass.values()) / len(seeds)
    agg = {
        "seeds": seeds,
        "n_tasks": len(tasks),
        "tag": args.tag,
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
                "mean_turns": sum(
                    (
                        per_task[tid][s]["turns"]
                        if per_task[tid][s]["turns"] is not None
                        else args.max_turns
                    )
                    for s in seeds
                )
                / len(seeds),
                "mean_tokens": sum(per_task[tid][s]["tokens"] for s in seeds) / len(seeds),
            }
            for tid in sorted(per_task)
        },
    }
    (out / "aggregate.json").write_text(json.dumps(agg, indent=2) + "\n")

    lines = ["# Multi-seed aggregate", ""]
    lines += [
        f"- seeds: {seeds}",
        f"- mean pass rate: **{mean_pass:.1f}%** ({sum(per_seed_pass.values()) / len(seeds):.2f} of {len(tasks)} tasks on average)",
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
                "out": str(out),
                "mean_pass_rate": f"{mean_pass:.1f}%",
                "per_seed_pass_rate": per_seed_pass,
            },
            indent=2,
        )
    )
    return 0
