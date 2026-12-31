"""rudder.learners.distill — context distillation (zero server changes).

Teacher/student on the existing /insights/logprob endpoint:

  phase 1  collect-teacher: per-token logprobs of the gold continuation given
           the prompt WITH the house-style context block (teacher), archived.
  phase 2  distill: SPSA trains a residual vector on the BARE prompt so its
           per-token logprobs match the archived teacher — reward is the
           shaped (student - teacher) per-token gap, worst-10% by default.

This is the behavior channel of the context taxonomy (docs/DESIGN.md): a
vector can carry output conventions, not facts. Behavioral arms (pass rates
with/without context, with/without vector) are the acceptance test; the
gap reward alone can overfit (comp02 gold-only precedent).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ..backends.llama_cpp_http import InsightServerClient
from .spsa import (
    SYSTEM,
    _shape,
    apply_insight,
    chat_prompt_for,
    gold_continuation,
)

TRAIN_TAG = "context-distill"


def context_prompt(task) -> str:
    """Prompt the model conditions on when the context block is present.

    Context is appended to the SYSTEM message verbatim — the same placement
    the eval arms use via run_task(system_extra=...). Bare prompts (the
    student side) use chat_prompt_for() unchanged.
    """
    return (
        f"<|im_start|>system\n{SYSTEM}\n\n{task.context}<|im_end|>\n"
        f"<|im_start|>user\n{task.prompt}<|im_end|>\n"
        "<|im_start|>assistant"
    )


def load_teacher(path: str) -> dict[str, list[float]]:
    """task_id -> archived per-token teacher logprobs (with-context gold)."""
    teacher: dict[str, list[float]] = {}
    for line in open(path):
        row = json.loads(line)
        teacher[row["task_id"]] = [float(x) for x in row["per_token"]]
    return teacher


def collect_teacher(args) -> None:
    client = InsightServerClient(args.endpoint, timeout=args.timeout)
    from bench.runner import load_tasks

    tasks = [t for t in load_tasks(args.tasks) if t.context]
    if not tasks:
        raise SystemExit("no tasks with a context block in --tasks")
    out = Path(args.teacher_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for t in tasks:
            r = client.logprob(
                pairs=[{"prompt": context_prompt(t), "continuation": gold_continuation(t)}],
                steer=False,
            )
            lp = r["logprobs"][0]
            row = {
                "task_id": t.id,
                "context": t.context,
                "continuation": gold_continuation(t),
                "n_scored": lp.get("n_scored"),
                "logprob": round(float(lp["logprob"]), 6),
                "per_token": [round(float(x), 6) for x in (lp.get("per_token") or [])],
            }
            f.write(json.dumps(row) + "\n")
            print(
                json.dumps(
                    {"teacher": t.id, "n_scored": row["n_scored"], "logprob": row["logprob"]}
                )
            )
    print(json.dumps({"teacher_saved": args.teacher_out, "n_tasks": len(tasks)}))


def make_distill_reward(teacher: dict[str, list[float]], shape: str):
    """reward = shaped(student_per_token - teacher_per_token) on the BARE prompt."""

    def fn(task, client, model, insight, layers):
        tgt = teacher.get(task.id)
        if not tgt:
            return -100.0
        apply_insight(client, insight, layers)
        try:
            r = client.logprob(
                pairs=[{"prompt": chat_prompt_for(task), "continuation": gold_continuation(task)}]
            )
            per = r["logprobs"][0].get("per_token") or []
        finally:
            client.clear()
        k = min(len(per), len(tgt))
        if k == 0:
            return -100.0
        gaps = [per[i] - tgt[i] for i in range(k)]
        return _shape(gaps, shape)

    return fn


def distill(args) -> None:
    from bench.runner import load_tasks

    client = InsightServerClient(args.endpoint, timeout=args.timeout)
    caps = client.capabilities()
    dim = caps.get("n_embd", 2048)
    layers = (
        [int(x) for x in args.layers.split(",")]
        if args.layers
        else [args.layer or caps.get("crystal_layer_default", 24)]
    )
    dim_total = dim * len(layers)

    tasks = load_tasks(args.tasks)
    train_ids = {x.strip() for x in args.train_ids.split(",") if x.strip()}
    train = [t for t in tasks if t.id in train_ids]
    if not train:
        raise SystemExit("no train tasks matched --train-ids")
    teacher = load_teacher(args.teacher_file)
    missing = [t.id for t in train if t.id not in teacher]
    if missing:
        raise SystemExit(f"train tasks missing from teacher archive: {missing}")

    reward_fn = make_distill_reward(teacher, args.reward_shape)
    rng = np.random.default_rng(args.seed)
    if args.rank and args.rank > 0:
        B = rng.standard_normal((dim_total, args.rank)).astype(np.float32)
        B, _ = np.linalg.qr(B, mode="reduced")
        B = B.astype(np.float32)
        w = np.zeros(args.rank, dtype=np.float32)
        make_delta = lambda wv: (B @ wv).astype(np.float32)  # noqa: E731
        pert_dim = args.rank
    else:
        w = np.zeros(dim_total, dtype=np.float32)
        make_delta = lambda wv: wv.astype(np.float32)  # noqa: E731
        pert_dim = dim_total

    def evaluate(insight):
        rs = [reward_fn(t, client, args.model, insight, layers) for t in train]
        return float(np.mean(rs))

    print(
        json.dumps(
            {
                "mode": "distill",
                "train": [t.id for t in train],
                "layers": layers,
                "rank": args.rank,
                "teacher": args.teacher_file,
            }
        )
    )
    best = (np.zeros(dim_total, dtype=np.float32), -float("inf"))
    log_path = Path(args.log) if args.log else None
    if log_path:
        log_path.parent.mkdir(parents=True, exist_ok=True)
    for it in range(args.iterations):
        d = rng.standard_normal(pert_dim).astype(np.float32)
        d /= np.linalg.norm(d) + 1e-9
        rp = evaluate(make_delta(w + args.delta * d))
        rm = evaluate(make_delta(w - args.delta * d))
        grad = ((rp - rm) / (2.0 * args.delta)) * d
        w = w + args.lr * grad
        w = w.astype(np.float32)
        n = np.linalg.norm(w)
        if n > args.norm_cap:
            w *= args.norm_cap / n
        insight = make_delta(w)
        r_cur = evaluate(insight)
        if r_cur > best[1]:
            best = (insight.copy(), r_cur)
        rec = {
            "iter": it,
            "r_plus": round(rp, 4),
            "r_minus": round(rm, 4),
            "r_cur": round(r_cur, 4),
            "best": round(best[1], 4),
            "norm": round(float(np.linalg.norm(insight)), 3),
            "rank": args.rank,
            "layers": layers,
            "tag": args.tag,
        }
        print(json.dumps(rec))
        if log_path:
            with log_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")

    insight, r_best = best
    np.save(args.out, insight)
    print(
        json.dumps(
            {"saved": args.out, "train_reward": r_best, "norm": float(np.linalg.norm(insight))}
        )
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--endpoint", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument(
        "--collect-teacher",
        action="store_true",
        help="phase 1: archive with-context per-token logprobs",
    )
    ap.add_argument("--teacher-out", default="results/runs/teacher.jsonl")
    ap.add_argument("--teacher-file", default=None, help="archived teacher JSONL (phase 2)")
    ap.add_argument("--train-ids", default=None, help="comma task ids (phase 2)")
    ap.add_argument("--layer", type=int, default=None)
    ap.add_argument("--layers", default=None, help="comma list (multi-layer chain)")
    ap.add_argument("--reward-shape", choices=["mean", "worst", "min"], default="worst")
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--iterations", type=int, default=60)
    ap.add_argument("--lr", type=float, default=0.5)
    ap.add_argument("--delta", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--norm-cap", type=float, default=8.0)
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--tag", default=TRAIN_TAG)
    ap.add_argument("--log", default=None)
    ap.add_argument("--out", default="distill.npy")
    args = ap.parse_args()

    if args.collect_teacher:
        collect_teacher(args)
        return
    if not args.teacher_file or not args.train_ids:
        raise SystemExit(
            "phase 2 requires --teacher-file and --train-ids (or use --collect-teacher)"
        )
    distill(args)


if __name__ == "__main__":
    main()
