#!/usr/bin/env python3
"""Treatment sweep: apply a trained boundary, run the 5-seed single-turn suite
under identical conditions to the stock baseline, and diff the two.

The boundary is applied once server-side (control vector) and cleared after.
This is the stock-vs-insight comparison that matters.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from bench.report import summarize_results, write_reports
from bench.runner import load_tasks, run_task
from rudder.backends.llama_cpp_http import InsightServerClient

SEEDS = [730608542, 710864062, 859516007, 242281076, 988695348]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--endpoint", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument(
        "--boundary", default=None, help="trained .npy boundary vector (single global boundary)"
    )
    ap.add_argument(
        "--boundaries",
        default=None,
        help="JSON file mapping task_id -> .npy boundary (per-task insight retrieval)",
    )
    ap.add_argument("--stock-dir", required=True, help="stock 5-seed sweep dir (for the delta)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="treatment")
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    ap.add_argument(
        "--layers",
        default=None,
        help="comma list: multi-layer chain apply (global --boundary only)",
    )
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",")]
    client = InsightServerClient(args.endpoint)
    caps = client.capabilities()
    layer = caps.get("crystal_layer_default", 24)
    dim = caps.get("n_embd", 2048)
    layers = [int(x) for x in args.layers.split(",")] if args.layers else None

    boundaries: dict[str, np.ndarray] = {}
    if args.boundary:
        b = np.load(args.boundary).astype(np.float32)
        expected = (dim * len(layers),) if (layers and len(layers) > 1) else (dim,)
        assert b.shape == expected, f"boundary shape {b.shape} != {expected}"
        boundaries["__global__"] = b
        boundary_label = args.boundary
    elif args.boundaries:
        import json as _json

        mapping = _json.loads(Path(args.boundaries).read_text())
        for tid, path in mapping.items():
            b = np.load(path).astype(np.float32)
            assert b.shape == (dim,), f"boundary shape {b.shape} != ({dim},) for {tid}"
            boundaries[tid] = b
        boundary_label = args.boundaries
    else:
        raise SystemExit("--boundary or --boundaries required")

    tasks = load_tasks(args.tasks)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    per_seed: dict[int, float] = {}
    per_task: dict[str, dict[int, bool]] = {}
    for seed in seeds:
        print(f"[treatment] seed={seed}", flush=True)
        results = []
        for t in tasks:
            # per-task insight retrieval: apply this task's boundary, or none
            b = boundaries.get(t.id) if "__global__" not in boundaries else boundaries["__global__"]
            applied = b is not None
            if applied:
                if layers and len(layers) > 1:
                    client.apply_chain(b, layers)
                else:
                    client.apply(vector=b, layer=layer)
            try:
                r = run_task(
                    t,
                    endpoint=args.endpoint,
                    model=args.model,
                    mode="treatment",
                    max_turns=1,
                    temperature=0.2,
                    max_tokens=1536,
                    seed=seed,
                )
            finally:
                if applied:
                    client.clear()
            results.append(r)
        write_reports(
            results,
            out / f"seed_{seed}",
            run_meta={
                "tasks": args.tasks,
                "endpoint": args.endpoint,
                "model": args.model,
                "mode": "treatment",
                "max_turns": 1,
                "temperature": 0.2,
                "max_tokens": 1536,
                "seed": seed,
                "tag": args.tag,
                "boundary": boundary_label,
                "layer": layer,
                "per_task_boundaries": sorted(k for k in boundaries if k != "__global__"),
            },
        )
        per_seed[seed] = summarize_results(results)["pass_rate"]
        for r in results:
            per_task.setdefault(r.task_id, {})[seed] = r.success

    mean_pass = sum(per_seed.values()) / len(seeds)
    stock = json.loads((Path(args.stock_dir) / "aggregate.json").read_text())
    stock_mean = stock["mean_pass_rate"]
    stock_task = stock["per_task"]

    lines = [
        "# treatment vs stock",
        "",
        f"- boundary: {boundary_label} (layer {layer})",
        f"- stock mean pass: **{stock_mean:.1f}%** | treatment mean pass: **{mean_pass:.1f}%** "
        f"| delta: **{mean_pass - stock_mean:+.1f}pt**",
        "",
        "| task | stock | treatment | delta |",
        "|---|---|---|---|",
    ]
    for tid in sorted(per_task):
        s = stock_task[tid]["passes"]
        t = sum(1 for sd in seeds if per_task[tid][sd])
        lines.append(f"| {tid} | {s}/5 | {t}/5 | {t - s:+d} |")
    (out / "comparison.md").write_text("\n".join(lines) + "\n")

    agg = {
        "seeds": seeds,
        "tag": args.tag,
        "boundary": boundary_label,
        "layer": layer,
        "per_task_boundaries": sorted(k for k in boundaries if k != "__global__"),
        "per_seed_pass_rate": {str(s): per_seed[s] for s in seeds},
        "mean_pass_rate": mean_pass,
        "stock_mean_pass_rate": stock_mean,
        "delta_pt": mean_pass - stock_mean,
        "per_task": {
            tid: {
                "stock_passes": stock_task[tid]["passes"],
                "treatment_passes": sum(1 for sd in seeds if per_task[tid][sd]),
            }
            for tid in sorted(per_task)
        },
    }
    (out / "aggregate.json").write_text(json.dumps(agg, indent=2) + "\n")
    print(json.dumps(agg, indent=2))


if __name__ == "__main__":
    main()
