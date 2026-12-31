from __future__ import annotations

import argparse
import json
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from ..backends.llama_cpp_http import InsightServerClient
from bench.runner import load_tasks, run_task


def _ngram_features(
    text: str, n_feats: int = 8192, device: torch.device | None = None
) -> torch.Tensor:
    """Deterministic character n-gram hashing -> sparse feature vector.

    NOTE: uses crc32, NOT Python's built-in hash() — that one is salted per
    process (PYTHONHASHSEED) and would make features non-reproducible across
    runs and saved models unusable in a new process.
    """
    x = np.zeros(n_feats, dtype=np.float32)
    t = text.lower()
    for n in (1, 2, 3, 4):
        for i in range(len(t) - n + 1):
            h = zlib.crc32(t[i : i + n].encode("utf-8")) & 0x7FFFFFFF
            x[h % n_feats] += 1.0
    norm = np.linalg.norm(x) + 1e-9
    out = torch.from_numpy(x / norm).float()
    return out.to(device) if device is not None else out


class JEPA(nn.Module):
    """Small external predictor: task text -> residual boundary (control vector)."""

    def __init__(self, n_feats: int = 8192, latent: int = 256, out: int = 2048):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(n_feats, latent),
            nn.ReLU(),
            nn.Linear(latent, latent),
        )
        self.head = nn.Sequential(
            nn.Linear(latent, latent),
            nn.ReLU(),
            nn.Linear(latent, out),
        )
        self._scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        z = self.encoder(feat)
        mu = self.head(z)
        mu = mu / (mu.norm(dim=-1, keepdim=True) + 1e-8)
        return mu * self._scale

    @torch.no_grad()
    def boundary(self, text: str) -> np.ndarray:
        device = next(self.parameters()).device
        feat = _ngram_features(text).unsqueeze(0).to(device)
        return self(feat).squeeze(0).cpu().numpy()


def normalize_boundary(v: np.ndarray) -> np.ndarray:
    """L2-normalize a boundary vector (zero stays zero). Pair targets are directions."""
    v = np.asarray(v, dtype=np.float32).reshape(-1)
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


def load_pairs(args, tasks) -> list[tuple[str, str, np.ndarray]]:
    """Assemble (task_id, prompt, normalized_target) triples.

    Sources: --boundaries JSON {task_id: npy_path} (prompts from --tasks) and
    --pairs-extra JSONL rows {"task_id"|"prompt", "boundary": npy_path}.
    Task ids without a matching task in --tasks are skipped with a warning.
    """
    pairs: list[tuple[str, str, np.ndarray]] = []
    by_id = {t.id: t for t in tasks}
    if args.boundaries:
        bmap = json.loads(Path(args.boundaries).read_text())
        for tid, path in bmap.items():
            t = by_id.get(tid)
            if t is None:
                print(json.dumps({"warn": f"task {tid} not in --tasks; skipped"}))
                continue
            pairs.append((tid, t.prompt, normalize_boundary(np.load(path))))
    if args.pairs_extra:
        for line in open(args.pairs_extra):
            row = json.loads(line)
            tid = row.get("task_id", "extra")
            prompt = row.get("prompt")
            if prompt is None:
                t = by_id.get(tid)
                if t is None:
                    print(json.dumps({"warn": f"pairs-extra task {tid} not in --tasks; skipped"}))
                    continue
                prompt = t.prompt
            pairs.append((tid, prompt, normalize_boundary(np.load(row["boundary"]))))
    return pairs


def train_pairs(args, tasks) -> None:
    """Dense supervised pair training: task text -> SPSA-found boundary direction.

    JEPA-style principle: distract the target - the objective lives entirely on
    the (prompt, boundary) embedding pairs, never on a sampled utility scalar,
    so training needs no inference server at all.
    """
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(
        "cuda"
        if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())
        else "cpu"
    )
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    pairs = load_pairs(args, tasks)
    if not pairs:
        raise SystemExit("no pairs loaded (empty --boundaries and no --pairs-extra)")
    dim = args.dim or int(pairs[0][2].size)
    print(
        json.dumps(
            {
                "mode": "pairs",
                "n_pairs": len(pairs),
                "dim": dim,
                "device": str(device),
                "tasks": [tid for tid, _, _ in pairs],
            }
        )
    )

    model = JEPA(out=dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    feats = [(tid, _ngram_features(p), torch.from_numpy(y).to(device)) for tid, p, y in pairs]
    log_every = max(1, args.epochs // 10)

    for epoch in range(args.epochs):
        model.train()
        order = np.random.permutation(len(feats))
        total = 0.0
        for i in order:
            tid, x, y = feats[i]
            pred = model(x.unsqueeze(0).to(device))
            loss = torch.mean((pred - y) ** 2)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss)
        if epoch % log_every == 0 or epoch == args.epochs - 1:
            cos = []
            model.eval()
            with torch.no_grad():
                for tid, x, y in feats:
                    pr = model(x.unsqueeze(0).to(device)).squeeze(0)
                    c = float(torch.dot(pr, y) / (pr.norm() + 1e-9))
                    cos.append((tid, round(c, 3)))
            print(
                json.dumps(
                    {"epoch": epoch, "loss": round(total / len(feats), 4), "cos_per_task": cos}
                )
            )

    torch.save(model.state_dict(), args.out)
    print(json.dumps({"saved": args.out, "mode": "pairs"}))


def reward_on(task, client, model, boundary, layer):
    """Apply boundary, run one-turn generation, return test-fraction reward [0..1]."""
    client.apply(vector=boundary, layer=layer)
    try:
        r = run_task(
            task,
            endpoint=client.endpoint,
            model=model,
            mode="treatment",
            max_turns=1,
            temperature=0.0,
            max_tokens=500,
        )
    finally:
        client.clear()
    if r.tests_total == 0:
        return 1.0 if r.success else 0.0
    return (r.tests_passed or 0) / r.tests_total


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True)
    ap.add_argument(
        "--pairs",
        action="store_true",
        help="pairs mode: supervised task->boundary training from SPSA-found "
        "artifacts (--boundaries/--pairs-extra). No server needed.",
    )
    ap.add_argument(
        "--boundaries",
        default=None,
        help="JSON {task_id: npy_path} of trained per-task boundaries (pairs mode)",
    )
    ap.add_argument(
        "--pairs-extra",
        default=None,
        help='JSONL rows {"task_id"|"prompt", "boundary": npy_path} (pairs mode)',
    )
    ap.add_argument(
        "--dim", type=int, default=None, help="boundary dim (pairs mode; inferred if absent)"
    )
    ap.add_argument("--train-ids", default=None)
    ap.add_argument("--endpoint", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--layer", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--lr", type=float, default=0.3)
    ap.add_argument("--sigma", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto", help="auto (cuda if available) | cpu | cuda")
    ap.add_argument("--out", default="jepa.pt")
    args = ap.parse_args()

    if args.pairs:
        train_pairs(args, load_tasks(args.tasks))
        return
    if not args.train_ids:
        raise SystemExit("--train-ids required unless --pairs")
    if not (args.endpoint and args.model):
        raise SystemExit("--endpoint and --model required unless --pairs")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device(
        "cuda"
        if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())
        else "cpu"
    )
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    client = InsightServerClient(args.endpoint)
    model = args.model
    caps = client.capabilities()
    layer = args.layer or caps.get("crystal_layer_default", 24)
    dim = caps.get("n_embd", 2048)

    tasks = load_tasks(args.tasks)
    train_ids = {x.strip() for x in args.train_ids.split(",") if x.strip()}
    train = [t for t in tasks if t.id in train_ids]
    heldout = [t for t in tasks if t.id not in train_ids]
    print(
        json.dumps(
            {
                "layer": layer,
                "dim": dim,
                "device": str(device),
                "train": [t.id for t in train],
                "heldout": [t.id for t in heldout],
            }
        )
    )

    jepa = JEPA(out=dim).to(device)
    opt = torch.optim.Adam(jepa.parameters(), lr=args.lr)

    baseline = 0.0
    for epoch in range(args.epochs):
        sigma = args.sigma * (0.6**epoch)
        for t in train:
            feat = _ngram_features(t.prompt).unsqueeze(0).to(device)
            mu = jepa(feat)  # [1, dim]
            rewards = []
            grads = []
            for _ in range(args.samples):
                eps = torch.randn_like(mu)
                b = (mu + sigma * eps).squeeze(0).detach().numpy()
                r = reward_on(t, client, model, b, layer)
                rewards.append(r)
                grads.append((r, eps.squeeze(0)))
            rb = np.mean(rewards)
            baseline = 0.9 * baseline + 0.1 * rb
            # policy gradient: sum (r - baseline) * eps / sigma
            grad = torch.zeros_like(mu)
            for r, eps in grads:
                grad += (r - baseline) * eps / sigma
            grad = grad / args.samples
            opt.zero_grad()
            mu.backward(-grad)  # maximize: loss = -sum grad*mu
            opt.step()
            print(
                json.dumps(
                    {
                        "epoch": epoch,
                        "task": t.id,
                        "reward_mean": round(rb, 3),
                        "baseline": round(baseline, 3),
                        "sigma": round(sigma, 2),
                    }
                )
            )

    torch.save(jepa.state_dict(), args.out)
    print(json.dumps({"saved": args.out, "norm_scale": round(float(jepa._scale.item()), 2)}))

    # heldout eval: mean reward with predicted boundary vs baseline (zero)
    def heldout_reward(tasks):
        tot, n = 0.0, 0
        for t in tasks:
            b = jepa.boundary(t.prompt)
            tot += reward_on(t, client, model, b, layer)
            n += 1
        return tot / n if n else 0.0

    hr = heldout_reward(heldout)
    print(json.dumps({"heldout_reward_predicted": round(hr, 3)}))


if __name__ == "__main__":
    main()
