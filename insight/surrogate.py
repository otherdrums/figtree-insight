from __future__ import annotations

"""Reward surrogate: small predictor of the teacher-forced logprob reward.

Trained on the control host (Quadro GPU when available) from (task, boundary) ->
reward samples collected from the server. Lets the SPSA learner estimate its
gradient locally so the inference box only serves generations + occasional
ground-truth recalibration (the near-realtime path).
"""

import argparse
import base64
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .jepa import _ngram_features


def task_feat(text: str) -> torch.Tensor:
    # prompt + gold-solution character n-grams describe the task
    return _ngram_features(text).unsqueeze(0)  # [1, 8192]


class RewardSurrogate(nn.Module):
    def __init__(self, n_feats: int = 8192, latent: int = 128, dim: int = 2048):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(n_feats, latent),
            nn.ReLU(),
            nn.Linear(latent, latent),
        )
        self.regressor = nn.Sequential(
            nn.Linear(latent + dim, latent),
            nn.ReLU(),
            nn.Linear(latent, 1),
        )

    def forward(self, feat: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        z = self.encoder(feat)
        return self.regressor(torch.cat([z, v], dim=-1)).squeeze(-1)

    def predict(self, feat: torch.Tensor, v: torch.Tensor) -> float:
        with torch.no_grad():
            return float(self(feat, v).item())


def load_samples(path: str | Path) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def make_tensors(samples: list[dict], dim: int, device: torch.device):
    X, V, Y = [], [], []
    for s in samples:
        v = np.frombuffer(base64.b64decode(s["vector_b64"]), dtype=np.float32)
        if v.shape[0] != dim:
            continue
        X.append(task_feat(s["task_prompt"] + "\n" + s["task_gold"]).squeeze(0))
        V.append(torch.from_numpy(v))
        Y.append(s["per_token_logprob"])
    return (
        torch.stack(X).to(device),
        torch.stack(V).to(device),
        torch.tensor(Y, dtype=torch.float32).to(device),
    )


def fit(
    samples: list[dict],
    *,
    dim: int = 2048,
    epochs: int = 200,
    lr: float = 1e-3,
    batch: int = 128,
    seed: int = 0,
    device: torch.device,
    out: str | None = None,
) -> RewardSurrogate:
    torch.manual_seed(seed)
    X, V, Y = make_tensors(samples, dim, device)
    n = X.shape[0]
    perm = torch.randperm(n)
    n_val = max(1, n // 5)
    tr_idx, va_idx = perm[n_val:], perm[:n_val]

    model = RewardSurrogate(dim=dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best_mae = float("inf")
    for epoch in range(epochs):
        model.train()
        for i in range(0, len(tr_idx), batch):
            idx = tr_idx[i : i + batch]
            pred = model(X[idx], V[idx])
            loss = ((pred - Y[idx]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        if (epoch + 1) % 20 == 0:
            model.eval()
            with torch.no_grad():
                pv = model(X[va_idx], V[va_idx])
                mae = (pv - Y[va_idx]).abs().mean().item()
            if mae < best_mae and out:
                best_mae = mae
                torch.save(model.state_dict(), out)
            print(
                json.dumps(
                    {
                        "epoch": epoch + 1,
                        "train_mse": round(loss.item(), 5),
                        "val_mae": round(mae, 5),
                    }
                )
            )
    if out and best_mae == float("inf"):
        torch.save(model.state_dict(), out)
    model.eval()
    return model


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--samples",
        required=True,
        help="JSONL of {task_prompt, task_gold, vector_b64, per_token_logprob}",
    )
    ap.add_argument("--dim", type=int, default=2048)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="surrogate.pt")
    args = ap.parse_args()

    device = torch.device(
        "cuda"
        if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())
        else "cpu"
    )
    samples = load_samples(args.samples)
    print(json.dumps({"samples": len(samples), "device": str(device)}))
    model = fit(samples, dim=args.dim, epochs=args.epochs, lr=args.lr, device=device, out=args.out)
    print(json.dumps({"saved": args.out}))


if __name__ == "__main__":
    main()
