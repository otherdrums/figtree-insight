from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .client import InsightServerClient
from bench.runner import load_tasks, run_task


def reward_on(task, client, model, insight, layer, seed=0):
    """Apply insight, run one-turn generation, return [0..1] reward = tests passed / total."""
    client.apply(vector=insight, layer=layer)
    try:
        r = run_task(task, endpoint=client.endpoint, model=model, mode="treatment",
                     max_turns=1, temperature=0.0, max_tokens=1024)
    finally:
        client.clear()
    if r.tests_total == 0:
        return 1.0 if r.success else 0.0
    return (r.tests_passed or 0) / r.tests_total


def evaluate(tasks, client, model, insight, layer):
    """Mean reward over tasks (and pass rate)."""
    rewards = []
    passed = 0
    for t in tasks:
        rw = reward_on(t, client, model, insight, layer)
        rewards.append(rw)
        if rw >= 1.0:
            passed += 1
    return float(np.mean(rewards)), passed, len(tasks)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--train-ids", required=True, help="comma-separated task ids for training")
    ap.add_argument("--endpoint", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--layer", type=int, default=None)
    ap.add_argument("--iterations", type=int, default=8)
    ap.add_argument("--lr", type=float, default=0.4)
    ap.add_argument("--delta", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="insight.npy")
    args = ap.parse_args()

    client = InsightServerClient(args.endpoint)
    model = args.model
    caps = client.capabilities()
    dim = caps.get("n_embd", 2048)
    layer = args.layer or caps.get("crystal_layer_default", 24)
    print(json.dumps({"dim": dim, "layer": layer, "caps": caps}))

    tasks = load_tasks(args.tasks)
    train_ids = {x.strip() for x in args.train_ids.split(",") if x.strip()}
    train = [t for t in tasks if t.id in train_ids]
    heldout = [t for t in tasks if t.id not in train_ids]
    print(f"train={[t.id for t in train]} heldout={[t.id for t in heldout]}")

    rng = np.random.default_rng(args.seed)
    insight = np.zeros(dim, dtype=np.float32)

    best = (insight.copy(), -1.0)
    for it in range(args.iterations):
        d = rng.standard_normal(dim).astype(np.float32)
        d /= (np.linalg.norm(d) + 1e-9)
        rp = evaluate(train, client, model, insight + args.delta * d, layer)[0]
        rm = evaluate(train, client, model, insight - args.delta * d, layer)[0]
        grad = (rp - rm) / (2 * args.delta) * d
        insight = insight + args.lr * grad
        insight = insight.astype(np.float32)
        # keep norm bounded
        n = np.linalg.norm(insight)
        if n > 8.0:
            insight *= 8.0 / n
        r_cur = evaluate(train, client, model, insight, layer)[0]
        if r_cur > best[1]:
            best = (insight.copy(), r_cur)
        print(json.dumps({"iter": it, "r_plus": round(rp, 3), "r_minus": round(rm, 3),
                          "r_cur": round(r_cur, 3), "norm": round(float(np.linalg.norm(insight)), 2)}))

    insight, r_best = best
    np.save(args.out, insight)
    print(json.dumps({"saved": args.out, "train_reward": r_best, "norm": float(np.linalg.norm(insight))}))

    # final heldout eval
    hr = evaluate(heldout, client, model, insight, layer)
    print(json.dumps({"heldout_reward": hr[0], "heldout_pass": f"{hr[1]}/{hr[2]}"}))


if __name__ == "__main__":
    main()
