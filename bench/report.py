from __future__ import annotations

import csv
import json
from dataclasses import asdict
from pathlib import Path
from statistics import mean, median
from typing import Any

from .runner import TaskResult


def _pct(n: int, d: int) -> float:
    return 0.0 if d == 0 else 100.0 * n / d


def summarize_results(results: list[TaskResult], *, mode: str | None = None) -> dict[str, Any]:
    rs = [r for r in results if mode is None or r.mode == mode]
    n = len(rs)
    succ = [r for r in rs if r.success]
    failures = [r for r in rs if not r.success]

    def avg(vals):
        return mean(vals) if vals else None

    def med(vals):
        return median(vals) if vals else None

    failure_modes: dict[str, int] = {}
    for r in failures:
        k = r.failure_mode or "unknown"
        failure_modes[k] = failure_modes.get(k, 0) + 1
    tokens_total = [r.tokens_in_total + r.tokens_out_total for r in rs]
    turns = [r.turns_to_solution for r in succ if r.turns_to_solution is not None]
    turns_all = [(r.turns_to_solution or r.model_calls) for r in rs]
    wall = [r.wall_ms_total / 1000 for r in rs]
    model_wall = [r.wall_ms_model / 1000 for r in rs]
    ct_wall = [r.wall_ms_compile_test / 1000 for r in rs]
    insight_used = [r for r in rs if r.insight_ids]
    return {
        "mode": mode or "all",
        "tasks": n,
        "passed": len(succ),
        "pass_rate": _pct(len(succ), n),
        "mean_tokens": avg(tokens_total),
        "median_tokens": med(tokens_total),
        "mean_turns_success": avg(turns),
        "median_turns_success": med(turns),
        "mean_turns_all": avg(turns_all),
        "median_turns_all": med(turns_all),
        "mean_wall_s": avg(wall),
        "median_wall_s": med(wall),
        "mean_model_wall_s": avg(model_wall),
        "mean_compile_test_wall_s": avg(ct_wall),
        "success_only_mean_tokens": avg([r.tokens_in_total + r.tokens_out_total for r in succ]),
        "success_only_median_tokens": med([r.tokens_in_total + r.tokens_out_total for r in succ]),
        "success_only_mean_wall_s": avg([r.wall_ms_total / 1000 for r in succ]),
        "success_only_median_wall_s": med([r.wall_ms_total / 1000 for r in succ]),
        "failure_modes": failure_modes,
        "failure_mode_pct": {k: _pct(v, n) for k, v in failure_modes.items()},
        "insight_used_count": len(insight_used),
        "insight_used_pct": _pct(len(insight_used), n),
    }


def write_reports(
    results: list[TaskResult], out_dir: str | Path, *, run_meta: dict[str, Any] | None = None
) -> dict[str, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    # jsonl events
    events = out / "events.jsonl"
    with events.open("w") as f:
        for r in results:
            f.write(json.dumps(asdict(r), ensure_ascii=False) + "\n")
    # per-task csv
    csv_path = out / "per_task.csv"
    fields = [
        "task_id",
        "mode",
        "model_id",
        "success",
        "turns_to_solution",
        "loops_to_solution",
        "model_calls",
        "tokens_in_total",
        "tokens_out_total",
        "wall_ms_total",
        "wall_ms_model",
        "wall_ms_compile_test",
        "compile_ok",
        "tests_passed",
        "tests_total",
        "failure_mode",
        "insight_ids",
    ]
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in results:
            row = asdict(r)
            row["insight_ids"] = json.dumps(row["insight_ids"])
            w.writerow({k: row.get(k) for k in fields})
    # summaries per mode
    modes = sorted({r.mode for r in results})
    summaries = {m: summarize_results(results, mode=m) for m in modes}
    if len(modes) != 1:
        summaries["all"] = summarize_results(results)
    summary = {"run_meta": run_meta or {}, "modes": summaries}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")

    # markdown
    lines = ["# figtree-insight benchmark summary", ""]
    if run_meta:
        lines += ["## Run metadata", ""]
        for k, v in run_meta.items():
            lines.append(f"- **{k}**: {v}")
        lines.append("")
    lines += [
        "## Side-by-side",
        "",
        "| mode | pass_rate | mean_tokens | median_tokens | mean_turns(success) | median_turns(success) | mean_wall_s | success_only_mean_tokens | success_only_mean_wall_s | insight_used% | failure_modes |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]

    def fmt(v):
        return "" if v is None else (f"{v:.2f}" if isinstance(v, float) else str(v))

    for m in modes:
        s = summaries[m]
        lines.append(
            f"| {m} | {fmt(s['pass_rate'])}% | {fmt(s['mean_tokens'])} | {fmt(s['median_tokens'])} | {fmt(s['mean_turns_success'])} | {fmt(s['median_turns_success'])} | {fmt(s['mean_wall_s'])} | {fmt(s['success_only_mean_tokens'])} | {fmt(s['success_only_mean_wall_s'])} | {fmt(s['insight_used_pct'])}% | {json.dumps(s['failure_modes'])} |"
        )
    lines += [
        "",
        "## Per-task",
        "",
        "| task | mode | success | turns | tokens_total | wall_s | failure |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for r in results:
        lines.append(
            f"| {r.task_id} | {r.mode} | {int(r.success)} | {r.turns_to_solution or ''} | {r.tokens_in_total + r.tokens_out_total} | {r.wall_ms_total / 1000:.2f} | {r.failure_mode or ''} |"
        )
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    return {
        "events": events,
        "csv": csv_path,
        "json": out / "summary.json",
        "md": out / "summary.md",
    }
