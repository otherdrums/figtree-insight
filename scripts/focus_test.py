#!/usr/bin/env python3
"""Focused significance test for a single task: stock vs per-task boundary,
more seeds, plus a same-seed stock re-run to measure the run-to-run noise floor.

1. stock re-run (same 5 seeds as the original baseline sweep) -> noise floor
2. hard09 (or any --task-id): N fresh seeds, stock vs boundary, per-seed pairing
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from bench.report import summarize_results
from bench.runner import load_tasks, run_task
from rudder.backends.llama_cpp_http import InsightServerClient

STOCK_SEEDS = [730608542, 710864062, 859516007, 242281076, 988695348]


def run_one(t, endpoint, model, seed, client=None, boundary=None, layer=None, layers=None):
    applied = boundary is not None
    if applied:
        if layers and len(layers) > 1:
            client.apply_chain(boundary, layers)
        else:
            client.apply(vector=boundary, layer=layer)
    try:
        r = run_task(
            t,
            endpoint=endpoint,
            model=model,
            mode="treatment" if applied else "stock",
            max_turns=1,
            temperature=0.2,
            max_tokens=1536,
            seed=seed,
        )
    finally:
        if applied:
            client.clear()
    return r.success


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--endpoint", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--task-id", required=True)
    ap.add_argument("--boundary", required=True)
    ap.add_argument("--n-seeds", type=int, default=12)
    ap.add_argument("--seed-base", type=int, default=900000)
    ap.add_argument("--skip-focused", action="store_true", help="only run the noise floor")
    ap.add_argument(
        "--skip-noise",
        action="store_true",
        help="skip the same-seed stock re-run (noise floor); use when a noise floor "
        "for this binary/config already exists in the run dir",
    )
    ap.add_argument(
        "--stock-dir",
        required=True,
        help="stock 5-seed sweep dir matched to the CURRENT server config (diffs compare against it)",
    )
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--layers",
        default=None,
        help="comma list: apply the boundary as a multi-layer chain (flat npy spanning these layers)",
    )
    args = ap.parse_args()

    client = InsightServerClient(args.endpoint)
    caps = client.capabilities()
    layer = caps.get("crystal_layer_default", 24)
    dim = caps.get("n_embd", 2048)
    layers = [int(x) for x in args.layers.split(",")] if args.layers else None
    boundary = np.load(args.boundary).astype(np.float32)
    expected = (dim * len(layers),) if layers else (dim,)
    assert boundary.shape == expected, f"boundary shape {boundary.shape} != {expected}"

    task = next(t for t in load_tasks(args.tasks) if t.id == args.task_id)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # 1) noise floor: same-seed stock re-run, all tasks
    if args.skip_noise:
        print("== noise floor skipped (--skip-noise) ==", flush=True)
    else:
        print("== noise floor: same-seed stock re-run ==", flush=True)
        tasks_all = load_tasks(args.tasks)
        stock_orig = json.loads((Path(args.stock_dir) / "aggregate.json").read_text())
        noise_rec = {"seeds": [], "rerun_passes": [], "orig_passes": [], "diffs": []}
        for seed in STOCK_SEEDS:
            passes = sum(1 for t in tasks_all if run_one(t, args.endpoint, args.model, seed))
            orig = round(stock_orig["per_seed_pass_rate"][str(seed)] * len(tasks_all) / 100)
            noise_rec["seeds"].append(seed)
            noise_rec["rerun_passes"].append(passes)
            noise_rec["orig_passes"].append(orig)
            noise_rec["diffs"].append(passes - orig)
            print(
                f"  seed {seed}: rerun {passes}/{len(tasks_all)} (orig {orig}) d={passes - orig:+d}",
                flush=True,
            )
        (out / "noise_floor.json").write_text(json.dumps(noise_rec, indent=2) + "\n")
        print(f"  noise floor: {noise_rec['diffs']}", flush=True)

    if args.skip_focused:
        print("== skipping focused test (--skip-focused) ==", flush=True)
        return

    # 2) focused stock vs treatment on the single task
    print(f"== focused: {args.task_id}, {args.n_seeds} fresh seeds ==", flush=True)
    rng = np.random.default_rng(args.seed_base)
    seeds = [int(rng.integers(1, 10**9)) for _ in range(args.n_seeds)]
    s_pass = t_pass = 0
    paired = []
    for s in seeds:
        st = run_one(task, args.endpoint, args.model, s)
        tr = run_one(
            task,
            args.endpoint,
            args.model,
            s,
            client=client,
            boundary=boundary,
            layer=layer,
            layers=layers,
        )
        s_pass += int(st)
        t_pass += int(tr)
        paired.append({"seed": s, "stock": st, "treatment": tr})
    rec = {
        "task_id": args.task_id,
        "seeds": seeds,
        "stock_passes": s_pass,
        "treatment_passes": t_pass,
        "stock_pct": round(100 * s_pass / len(seeds), 1),
        "treatment_pct": round(100 * t_pass / len(seeds), 1),
        "paired": paired,
    }
    (out / "focused.json").write_text(json.dumps(rec, indent=2) + "\n")
    print(json.dumps(rec, indent=2))


if __name__ == "__main__":
    main()
