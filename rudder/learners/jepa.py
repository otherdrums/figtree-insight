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
    ap.add_argument("--train-ids", required=True)
    ap.add_argument("--endpoint", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--layer", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--lr", type=float, default=0.3)
    ap.add_argument("--sigma", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto", help="auto (cuda if available) | cpu | cuda")
    ap.add_argument("--out", default="jepa.pt")
    args = ap.parse_args()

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
