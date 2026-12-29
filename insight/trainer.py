from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np

from .client import InsightServerClient
from .store import InsightStore


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


class SimpleBoundaryHead:
    """Tiny numpy 'JEPA+head' baseline.

    This is a deliberately simple, dependency-light stand-in so the full loop runs.
    It learns a bias vector per task-tag bucket via gradient-free hill climbing on
    through-model logprob. Replace with torch JEPA+MLP for real training.
    """

    def __init__(self, dim: int):
        self.dim = dim
        self.bias = np.zeros(dim, dtype=np.float32)

    def predict(self, prompt: str) -> np.ndarray:
        # deterministic pseudo-feature from prompt hash
        rng = np.random.default_rng(abs(hash(prompt)) % (2**32))
        feat = rng.standard_normal(self.dim).astype(np.float32)
        feat /= (np.linalg.norm(feat) + 1e-9)
        # small bias + feature mix
        v = 0.01 * feat + self.bias
        # keep norm small/stable
        v = v.astype(np.float32)
        n = np.linalg.norm(v) + 1e-9
        return (v / n * 0.05).astype(np.float32)

    def step(self, prompt: str, reward: float, lr: float = 0.01) -> None:
        rng = np.random.default_rng(abs(hash(prompt)) % (2**32))
        feat = rng.standard_normal(self.dim).astype(np.float32)
        feat /= (np.linalg.norm(feat) + 1e-9)
        self.bias = (self.bias + lr * reward * feat).astype(np.float32)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, dim=self.dim, bias=self.bias)

    @classmethod
    def load(cls, path: str | Path) -> "SimpleBoundaryHead":
        d = np.load(path)
        obj = cls(int(d["dim"]))
        obj.bias = d["bias"].astype(np.float32)
        return obj


def load_tasks(path: str) -> list[dict[str, Any]]:
    out = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def train(args: argparse.Namespace) -> int:
    _set_seed(args.seed)
    tasks = load_tasks(args.tasks)
    if args.split:
        tasks = [t for t in tasks if t.get("split") == args.split]
    client = InsightServerClient(args.endpoint)
    store = InsightStore(args.store)
    caps = {}
    try:
        caps = client.capabilities()
    except Exception:
        # fallback to /props
        try:
            props = client.props()
            caps = {"n_embd": 2048}
        except Exception:
            caps = {"n_embd": args.dim}
    dim = int(caps.get("n_embd") or args.dim)
    head = SimpleBoundaryHead(dim)
    if args.resume and Path(args.out).with_suffix('.npz').exists():
        head = SimpleBoundaryHead.load(Path(args.out).with_suffix('.npz'))

    log_path = Path(args.out).with_suffix('.jsonl')
    log_path.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(args.epochs):
        random.shuffle(tasks)
        for t in tasks:
            prompt = f"Write a C program for this task.\n\n{t['prompt']}\n\nReturn only C code."
            gold = t['gold_solution']
            vec = head.predict(prompt)
            insight_id = f"ins_train_{t['id']}"
            # register candidate
            try:
                client.register_insight(insight_id=insight_id, vector=vec, layer=caps.get('crystal_layer_default'), meta={'task_id': t['id'], 'epoch': epoch})
                baseline = client.logprob(prompt=prompt, continuation=gold, insight_ids=[])
                with_ins = client.logprob(prompt=prompt, continuation=gold, insight_ids=[insight_id])
                b = float(baseline.get('logprob', 0.0))
                w = float(with_ins.get('logprob', 0.0))
                reward = w - b
            except Exception as e:
                # server may not have insight endpoints yet; record and continue
                b, w, reward = 0.0, 0.0, 0.0
                err = str(e)
                rec = {"epoch": epoch, "task_id": t['id'], "error": err}
                with log_path.open('a') as f: f.write(json.dumps(rec) + '\n')
                print(rec)
                continue
            head.step(prompt, reward, lr=args.lr)
            rec = {"epoch": epoch, "task_id": t['id'], "baseline_logprob": b, "insight_logprob": w, "delta": reward}
            with log_path.open('a') as f: f.write(json.dumps(rec) + '\n')
            print(rec)
            # store promoted candidate if positive
            if reward > 0:
                store_rec = store.register_insight(vector=vec, model_id=caps.get('model_id','unknown'), layer=int(caps.get('crystal_layer_default') or 0), kind='boundary', source='train', tags=t.get('tags',[]), meta={'task_id': t['id'], 'delta_logprob': reward})
                store.add_edge(src_id=store_rec.insight_id, dst_id=t['id'], edge_type='supports_task', meta={'delta_logprob': reward})
    head.save(Path(args.out).with_suffix('.npz'))
    print(f"saved {Path(args.out).with_suffix('.npz')}")
    return 0


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    t = sub.add_parser('train')
    t.add_argument('--tasks', required=True)
    t.add_argument('--split', default=None)
    t.add_argument('--endpoint', required=True)
    t.add_argument('--store', required=True)
    t.add_argument('--out', required=True)
    t.add_argument('--epochs', type=int, default=3)
    t.add_argument('--lr', type=float, default=0.01)
    t.add_argument('--dim', type=int, default=2048)
    t.add_argument('--seed', type=int, default=0)
    t.add_argument('--resume', action='store_true')
    t.set_defaults(func=train)
    args = ap.parse_args()
    raise SystemExit(args.func(args))


if __name__ == '__main__':
    main()
