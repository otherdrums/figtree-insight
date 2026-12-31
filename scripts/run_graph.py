#!/usr/bin/env python3
"""figtree graph run: chain stored boundaries for unseen composite tasks.

For each composite task the graph resolves a tree path (explicit compose_of
edges, or skill-tag retrieval). Arms, each as a 5-seed sweep under identical
conditions to the stock baseline:

  - lone-<constituent>: each constituent boundary applied alone    (transfer)
  - sum:               naive sum of the path's boundaries          (chain, v1)
  - norm:              sum rescaled to the mean constituent norm   (chain, sane norm)
  - gs:                Gram-Schmidt chain (orthogonal stacking)    (chain, v2)
  - delta:             SPSA residual trained ON TOP of the sum     (chained refinement)

The delta arm is the figtree answer to cancellation: instead of hoping the
sum still works, a composite node learns the residual conditioned on its
constituents being applied. Model weights stay frozen throughout.

Outcomes are written into the graph store: composite nodes, compose_of edges
with weights, and utility propagation back to every constituent (credit
assignment along the path).
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from bench.report import summarize_results, write_reports
from bench.runner import load_tasks, run_task
from rudder.backends.llama_cpp_http import InsightServerClient
from rudder.core.graph import GraphSpec, GraphStore, compose

SEEDS = [730608542, 710864062, 859516007, 242281076, 988695348]

COMPOSE_MODES = ("sum", "norm", "gs", "delta")


def run_sweep(args, task_vec: dict[str, np.ndarray | None], arm: str, out_dir: Path) -> dict:
    """One 5-seed sweep over the suite; task_vec maps task id -> boundary or None."""
    client = InsightServerClient(args.endpoint)
    layer = args.layer
    seeds = [int(s) for s in args.seeds.split(",")]
    out_dir.mkdir(parents=True, exist_ok=True)
    per_task: dict[str, dict[int, bool]] = {}
    for seed in seeds:
        results = []
        for t in args.tasks_list:
            b = task_vec.get(t.id)
            if b is not None:
                client.apply(vector=b, layer=layer)
            try:
                results.append(
                    run_task(
                        t,
                        endpoint=args.endpoint,
                        model=args.model,
                        mode="treatment",
                        max_turns=1,
                        temperature=0.2,
                        max_tokens=1536,
                        seed=seed,
                    )
                )
            finally:
                if b is not None:
                    client.clear()
        write_reports(
            results,
            out_dir / f"seed_{seed}",
            run_meta={
                "tasks": args.tasks,
                "endpoint": args.endpoint,
                "model": args.model,
                "mode": "treatment",
                "max_turns": 1,
                "temperature": 0.2,
                "max_tokens": 1536,
                "seed": seed,
                "tag": f"graph:{arm}",
                "layer": layer,
                "arm": arm,
                "armed_tasks": sorted(k for k, v in task_vec.items() if v is not None),
            },
        )
        for r in results:
            per_task.setdefault(r.task_id, {})[seed] = r.success
    agg = {
        "arm": arm,
        "seeds": seeds,
        "per_task": {
            tid: {
                "passes": sum(1 for s in seeds if per_task[tid][s]),
                "seed_success": {str(s): per_task[tid][s] for s in seeds},
            }
            for tid in sorted(per_task)
        },
    }
    (out_dir / "aggregate.json").write_text(json.dumps(agg, indent=2) + "\n")
    return agg


def train_delta(args, comp_id: str, sum_path: Path, out_path: Path, log_path: Path) -> None:
    """SPSA residual on top of the composed sum (chained-refinement edge)."""
    cmd = [
        sys.executable,
        "-m",
        "rudder.learners.spsa",
        "--tasks",
        args.tasks,
        "--train-ids",
        comp_id,
        "--endpoint",
        args.endpoint,
        "--model",
        args.model,
        "--reward",
        "dense",
        "--reward-shape",
        "worst",
        "--iterations",
        str(args.spsa_iters),
        "--lr",
        str(args.lr),
        "--delta",
        str(args.delta),
        "--rank",
        str(args.rank),
        "--norm-cap",
        str(args.norm_cap),
        "--base",
        str(sum_path),
        "--tag",
        f"graph-delta:{comp_id}",
        "--log",
        str(log_path),
        "--out",
        str(out_path),
    ]
    print(f"[delta] training {comp_id} on top of {sum_path}", flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--graph", default=None, help="figtree graph spec JSON (composites + skills)")
    ap.add_argument(
        "--boundaries", required=True, help="JSON map task_id -> .npy (trained per-task boundaries)"
    )
    ap.add_argument("--endpoint", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--stock-dir", required=True, help="stock 5-seed sweep dir (aggregate.json)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--store", default=None, help="graph store root (SQLite + tensors)")
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    ap.add_argument(
        "--arms", default="lone,sum,norm,delta", help="comma list: lone,sum,norm,gs,delta"
    )
    ap.add_argument("--spsa-iters", type=int, default=30)
    ap.add_argument("--lr", type=float, default=2.0)
    ap.add_argument("--delta", type=float, default=1.5)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--norm-cap", type=float, default=8.0)
    ap.add_argument(
        "--skip-train", action="store_true", help="skip delta training (reuse existing files)"
    )
    ap.add_argument(
        "--wait-stock",
        action="store_true",
        help="wait for stock-dir/aggregate.json before applying anything",
    )
    args = ap.parse_args()
    args.tasks_list = load_tasks(args.tasks)

    # never touch the server's global cvec while the baseline is mid-sweep
    if args.wait_stock:
        stock_agg = Path(args.stock_dir) / "aggregate.json"
        waited = 0
        while not stock_agg.exists() and waited < 7200:
            print(f"[gate] waiting for {stock_agg} ({waited}s)", flush=True)
            time.sleep(30)
            waited += 30
        if not stock_agg.exists():
            raise SystemExit("stock aggregate never appeared; baseline may have failed")

    client = InsightServerClient(args.endpoint)
    caps = client.capabilities()
    args.layer = caps.get("crystal_layer_default", 24)
    dim = caps.get("n_embd", 2048)
    print(f"[graph] layer={args.layer} dim={dim} caps={json.dumps(caps)}")

    spec = GraphSpec(args.graph)
    bmap = {
        k: np.load(p).astype(np.float32)
        for k, p in json.loads(Path(args.boundaries).read_text()).items()
    }
    for k, v in bmap.items():
        assert v.shape == (dim,), f"{k}: shape {v.shape} != ({dim},)"

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]

    # per-composite resolution: {comp_id: [(task_id, weight), ...]}
    resolution: dict[str, list[dict]] = {}
    for t in args.tasks_list:
        edges = [e for e in spec.resolve(t.id, t.tags) if e["task"] in bmap]
        if not edges:
            print(f"[graph] {t.id}: no resolvable constituents (skips composition arms)")
        resolution[t.id] = edges

    # ---- build arm -> task vector maps ----
    arm_maps: dict[str, dict[str, np.ndarray | None]] = {}
    constituents_seen = sorted({e["task"] for edges in resolution.values() for e in edges})
    if "lone" in arms:
        for cid in constituents_seen:
            m: dict[str, np.ndarray | None] = {}
            for t in args.tasks_list:
                m[t.id] = bmap[cid] if any(e["task"] == cid for e in resolution[t.id]) else None
            arm_maps[f"lone-{cid}"] = m

    composed_files: dict[str, tuple[Path, dict]] = {}
    need_sum = "sum" in arms or "delta" in arms
    for mode in ("sum", "norm", "gs"):
        if mode not in arms and not (mode == "sum" and need_sum):
            continue
        m: dict[str, np.ndarray | None] = {}
        for t in args.tasks_list:
            eds = resolution[t.id]
            if not eds:
                m[t.id] = None
                continue
            vs = [bmap[e["task"]] for e in eds]
            ws = [e.get("w", 1.0) for e in eds]
            vec, meta = compose(vs, ws, mode=mode)
            if mode in arms:
                m[t.id] = vec
            f = out / f"{t.id}-{mode}.npy"
            np.save(f, vec)
            (Path(str(f) + ".meta.json")).write_text(json.dumps(meta, indent=2))
            if mode == "sum":
                composed_files[t.id] = (f, meta)
        if mode in arms:
            arm_maps[mode] = m

    # delta arm: train residuals on top of each composite's sum
    if "delta" in arms:
        m: dict[str, np.ndarray | None] = {}
        for t in args.tasks_list:
            if t.id not in composed_files:
                m[t.id] = None
                continue
            sum_file = composed_files[t.id][0]
            vec_path = out / f"{t.id}-delta.npy"
            if not (vec_path.exists() and args.skip_train):
                train_delta(args, t.id, sum_file, vec_path, out / f"{t.id}-delta-train.jsonl")
            m[t.id] = np.load(vec_path).astype(np.float32)
        arm_maps["delta"] = m

    # ---- store wiring: nodes + compose_of edges (before outcomes) ----
    gstore = GraphStore(args.store) if args.store else None
    bid: dict[str, str] = {}
    if gstore:
        bid = gstore.import_boundaries(args.boundaries, model_id=args.model, layer=args.layer)
        for t in args.tasks_list:
            for mode in COMPOSE_MODES:
                if mode in arm_maps and arm_maps[mode].get(t.id) is not None:
                    edges = [e for e in resolution[t.id] if e["task"] in bid]
                    meta = {}
                    meta_file = out / f"{t.id}-{mode}.npy.meta.json"
                    if mode in ("sum", "norm", "gs") and meta_file.exists():
                        meta = {k: v for k, v in json.loads(meta_file.read_text()).items()}
                    gstore.register_composite(
                        name=f"composite:{t.id}:{mode}",
                        task_id=t.id,
                        vector=arm_maps[mode][t.id],
                        model_id=args.model,
                        layer=args.layer,
                        constituent_ids=[bid[e["task"]] for e in edges],
                        weights=[e.get("w", 1.0) for e in edges],
                        meta=meta | {"constituents": [e["task"] for e in edges]},
                    )

    # ---- run arms ----
    stock = json.loads((Path(args.stock_dir) / "aggregate.json").read_text())
    results: dict[str, dict] = {}
    for arm, m in arm_maps.items():
        print(
            f"[graph] arm={arm} armed={sorted(k for k, v in m.items() if v is not None)}",
            flush=True,
        )
        results[arm] = run_sweep(args, m, arm, out / f"arm_{arm}")
        if gstore:
            for t in args.tasks_list:
                if m.get(t.id) is None:
                    continue
                if arm in COMPOSE_MODES:
                    node = f"composite:{t.id}:{arm}"
                else:
                    cid = arm.removeprefix("lone-")
                    node = bid.get(cid)
                if node is None:
                    continue
                for s, ok in results[arm]["per_task"][t.id]["seed_success"].items():
                    gstore.record_outcome(node, success=ok)

    # ---- summary tables ----
    arm_order = sorted(results)
    lines = ["# figtree graph — unseen composite tasks (stock vs chained arms)", ""]
    lines.append("| task | stock | " + " | ".join(arm_order) + " |")
    lines.append("|" + "---|" * (3 + len(arm_order)))
    for t in args.tasks_list:
        st = stock["per_task"][t.id]["passes"]
        cells = [f"{st}/5"]
        for a in arm_order:
            if arm_maps[a].get(t.id) is None:
                cells.append("—")
            else:
                cells.append(f"{results[a]['per_task'][t.id]['passes']}/5")
        lines.append(f"| {t.id} | {' | '.join(cells)} |")
    (out / "summary.md").write_text("\n".join(lines) + "\n")

    # cancellation analysis: does the chain beat each constituent alone?
    cancel_rows = []
    for t in args.tasks_list:
        lone = {
            a: results[a]["per_task"][t.id]["passes"]
            for a in arm_order
            if a.startswith("lone-") and arm_maps[a].get(t.id) is not None
        }
        for a in ("sum", "norm", "gs", "delta"):
            if a in results and arm_maps[a].get(t.id) is not None:
                s = results[a]["per_task"][t.id]["passes"]
                effect = s - max(lone.values()) if lone else None
                verdict = (
                    None
                    if effect is None
                    else ("cancel-out" if effect < 0 else ("synergy" if effect > 0 else "additive"))
                )
                cancel_rows.append(
                    {
                        "task": t.id,
                        "lone": lone,
                        "arm": a,
                        "passes": s,
                        "effect_vs_best_lone": effect,
                        "verdict": verdict,
                    }
                )
    (out / "cancellation.json").write_text(json.dumps({"rows": cancel_rows}, indent=2) + "\n")
    print(json.dumps(cancel_rows, indent=2))
    print(f"summary: {out / 'summary.md'}")


if __name__ == "__main__":
    main()
