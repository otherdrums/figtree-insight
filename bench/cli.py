from __future__ import annotations

import argparse
import json
from pathlib import Path

from .runner import load_tasks, run_suite
from .report import write_reports, summarize_results
from .sweep import cmd_sweep


def cmd_run(args: argparse.Namespace) -> int:
    tasks = load_tasks(args.tasks)
    if args.split:
        tasks = [t for t in tasks if t.split == args.split]
    if args.limit:
        tasks = tasks[: args.limit]
    insight_ids = []
    if args.insights:
        from rudder.core.store import InsightStore

        store = InsightStore(args.insights)
        # simple v1: pick top utility insights globally (task-specific retrieval later)
        recs = store.list_insights(status="active")[: args.top_k]
        insight_ids = [r.insight_id for r in recs]
        print(f"using insights: {insight_ids}")
    system_hint = None
    if args.hints_file:
        import json as _json

        hints = _json.loads(Path(args.hints_file).read_text())
        # v1: global hints joined
        if isinstance(hints, list):
            system_hint = "\n".join(hints)
        elif isinstance(hints, dict):
            system_hint = "\n".join(hints.get("global", []))
    results = run_suite(
        tasks,
        endpoint=args.endpoint,
        model=args.model,
        mode=args.mode,
        max_turns=args.max_turns,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        insight_ids=insight_ids,
        system_hint=system_hint,
        seed=args.seed,
    )
    run_meta = {
        "tasks": args.tasks,
        "endpoint": args.endpoint,
        "model": args.model,
        "mode": args.mode,
        "max_turns": args.max_turns,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "split": args.split,
        "seed": args.seed,
        "tag": args.tag,
    }
    paths = write_reports(results, args.out, run_meta=run_meta)
    print(json.dumps({k: str(v) for k, v in paths.items()}, indent=2))
    s = summarize_results(results)
    print(
        f"pass_rate={s['pass_rate']:.1f}% mean_tokens={s['mean_tokens']} mean_turns_success={s['mean_turns_success']}"
    )
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    summaries = []
    for p in args.summaries:
        obj = json.loads(Path(p).read_text())
        summaries.append((p, obj))
    # print simple table
    print(
        "| mode | pass_rate | mean_tokens | median_tokens | mean_turns(success) | mean_wall_s | success_only_mean_tokens | insight_used% |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for path, obj in summaries:
        modes = obj.get("modes", {})
        for mode, s in modes.items():
            if mode == "all" and len(modes) > 1:
                continue

            def f(v):
                return "" if v is None else (f"{v:.2f}" if isinstance(v, float) else str(v))

            print(
                f"| {mode} | {f(s.get('pass_rate'))}% | {f(s.get('mean_tokens'))} | {f(s.get('median_tokens'))} | {f(s.get('mean_turns_success'))} | {f(s.get('mean_wall_s'))} | {f(s.get('success_only_mean_tokens'))} | {f(s.get('insight_used_pct'))}% |"
            )
    return 0


def main() -> None:
    ap = argparse.ArgumentParser(prog="figtree-insight-bench")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--tasks", required=True)
    r.add_argument("--endpoint", required=True)
    r.add_argument("--model", required=True)
    r.add_argument("--mode", default="baseline")
    r.add_argument("--max-turns", type=int, default=4)
    r.add_argument("--temperature", type=float, default=0.2)
    r.add_argument("--max-tokens", type=int, default=1536)
    r.add_argument("--split", default=None)
    r.add_argument("--limit", type=int, default=None)
    r.add_argument(
        "--seed", type=int, default=42, help="Sampling seed (deterministic at temperature 0)"
    )
    r.add_argument(
        "--tag",
        default="",
        help="Technique label recorded in run metadata (for experiment tracking)",
    )
    r.add_argument(
        "--insights", default=None, help="Path to insight store (enables treatment mode)"
    )
    r.add_argument("--top-k", type=int, default=1)
    r.add_argument(
        "--hints-file", default=None, help="JSON file with distilled text hints (text-insight mode)"
    )
    r.add_argument("--out", required=True)
    r.set_defaults(func=cmd_run)

    c = sub.add_parser("compare")
    c.add_argument("summaries", nargs="+")
    c.set_defaults(func=cmd_compare)

    sw = sub.add_parser("sweep")
    sw.add_argument("--tasks", required=True)
    sw.add_argument("--endpoint", required=True)
    sw.add_argument("--model", required=True)
    sw.add_argument("--mode", default="baseline")
    sw.add_argument("--max-turns", type=int, default=4)
    sw.add_argument("--temperature", type=float, default=0.2)
    sw.add_argument("--max-tokens", type=int, default=1536)
    sw.add_argument("--split", default=None)
    sw.add_argument("--limit", type=int, default=None)
    sw.add_argument(
        "--gap",
        type=float,
        default=0.0,
        help="seconds to sleep between generations (politeness under shared-GPU contention)",
    )
    sw.add_argument(
        "--tag",
        default="",
        help="Technique label recorded in run metadata (for experiment tracking)",
    )
    sw.add_argument(
        "--seeds", required=True, help="Comma-separated sampling seeds (e.g. 11,42,777,2024,31337)"
    )
    sw.add_argument("--out", required=True)
    sw.set_defaults(func=cmd_sweep)

    args = ap.parse_args()
    raise SystemExit(args.func(args))


if __name__ == "__main__":
    main()
