#!/usr/bin/env python3
"""Append an experiment record to results/experiments.jsonl (the machine-readable notebook)."""

import argparse
import datetime
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--technique", required=True)
    ap.add_argument("--arm", required=True, choices=["stock", "insight", "other"])
    ap.add_argument(
        "--result", required=True, help="headline metric, e.g. '70.7%% mean t1 pass (5 seeds)'"
    )
    ap.add_argument("--config", default="")
    ap.add_argument("--rundir", default="", help="e.g. results/runs/baseline-hard15-t1-5seed")
    ap.add_argument("--notes", default="")
    args = ap.parse_args()

    rec = {
        "date": datetime.datetime.now().isoformat(timespec="minutes"),
        "technique": args.technique,
        "arm": args.arm,
        "config": args.config,
        "result": args.result,
        "rundir": args.rundir,
        "notes": args.notes,
    }
    p = Path(__file__).resolve().parents[1] / "results" / "experiments.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec, indent=2))


if __name__ == "__main__":
    main()
