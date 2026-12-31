from __future__ import annotations

"""Collect (task, boundary) -> logprob samples from the server for surrogate training.

Perturbs a base boundary per task and queries /insights/logprob (batched pairs).
Run this when the inference box is otherwise idle; the heavy part is the
frozen-model decodes, the learning happens on the control host afterwards.
"""

import argparse
import base64
import json
from pathlib import Path

import numpy as np

from ..backends.llama_cpp_http import InsightServerClient
from .spsa import chat_prompt_for, gold_continuation
from bench.runner import load_tasks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--task-ids", required=True, help="comma-separated task ids to sample")
    ap.add_argument("--endpoint", required=True)
    ap.add_argument("--layer", type=int, default=None)
    ap.add_argument("--base", default=None, help="npy base boundary (default: zeros)")
    ap.add_argument("--n-dirs", type=int, default=8, help="random directions per task")
    ap.add_argument("--steps", type=int, default=3, help="perturbation magnitudes per direction")
    ap.add_argument("--sigma", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True, help="JSONL output")
    args = ap.parse_args()

    client = InsightServerClient(args.endpoint)
    caps = client.capabilities()
    dim = caps.get("n_embd", 2048)
    layer = args.layer or caps.get("crystal_layer_default", 24)

    base = np.zeros(dim, dtype=np.float32)
    if args.base:
        base = np.load(args.base).astype(np.float32)

    rng = np.random.default_rng(args.seed)
    ids = {x.strip() for x in args.task_ids.split(",") if x.strip()}
    tasks = [t for t in load_tasks(args.tasks) if t.id in ids]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    n_saved = 0
    with out.open("a") as f:
        for t in tasks:
            prompt = chat_prompt_for(t)
            for _ in range(args.n_dirs):
                d = rng.standard_normal(dim).astype(np.float32)
                d /= np.linalg.norm(d) + 1e-9
                for k in range(1, args.steps + 1):
                    v = base + args.sigma * k * d
                    # the endpoint scores under the currently applied boundary
                    client.apply(vector=v, layer=layer)
                    try:
                        r = client.logprob(
                            pairs=[
                                {
                                    "prompt": prompt,
                                    "continuation": gold_continuation(t),
                                }
                            ]
                        )
                    finally:
                        client.clear()
                    lp = r["logprobs"][0]
                    n = lp.get("n_scored") or 0
                    rec = {
                        "task_id": t.id,
                        "task_prompt": t.prompt,
                        "task_gold": t.gold_solution,
                        "vector_b64": base64.b64encode(v.tobytes()).decode("ascii"),
                        "logprob": lp["logprob"],
                        "per_token_logprob": lp["logprob"] / n if n else None,
                        "n_scored": n,
                    }
                    f.write(json.dumps(rec) + "\n")
                    n_saved += 1
                    print(
                        json.dumps(
                            {
                                "task": t.id,
                                "samples": n_saved,
                                "lp": round(rec["per_token_logprob"] or 0, 4),
                            }
                        ),
                        flush=True,
                    )

    print(json.dumps({"saved": n_saved, "out": str(out)}))


if __name__ == "__main__":
    main()
