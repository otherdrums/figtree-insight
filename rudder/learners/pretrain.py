from __future__ import annotations

"""Local pre-training of the JEPA encoder on the task corpus (no server).

BYOL-style: a context encoder (prompt) predicts the latent of an EMA target
encoder (gold solution), giving the boundary predictor a warm start before any
reward feedback. Runs entirely on the control-host GPU (Quadro).
"""

import argparse
import copy
import json
from pathlib import Path

import torch
import torch.nn as nn

from .jepa import _ngram_features
from bench.runner import load_tasks


class PretrainNet(nn.Module):
    def __init__(self, n_feats: int = 8192, latent: int = 256):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(n_feats, latent),
            nn.ReLU(),
            nn.Linear(latent, latent),
        )
        self.target = copy.deepcopy(self.encoder)
        for p in self.target.parameters():
            p.requires_grad_(False)
        self.predictor = nn.Sequential(
            nn.Linear(latent, latent),
            nn.ReLU(),
            nn.Linear(latent, latent),
        )

    def forward(self, x_ctx: torch.Tensor, x_tgt: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x_ctx)
        with torch.no_grad():
            h = self.target(x_tgt)
        p = self.predictor(z)
        return nn.functional.mse_loss(p, h)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--ema", type=float, default=0.99)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="jepa_pretrained.pt")
    args = ap.parse_args()

    device = torch.device(
        "cuda"
        if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())
        else "cpu"
    )
    torch.manual_seed(args.seed)

    tasks = load_tasks(args.tasks)
    X = torch.stack([_ngram_features(t.prompt) for t in tasks]).to(device)
    Y = torch.stack([_ngram_features(t.gold_solution) for t in tasks]).to(device)

    net = PretrainNet().to(device)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    print(
        json.dumps({"tasks": [t.id for t in tasks], "device": str(device), "epochs": args.epochs})
    )

    for epoch in range(args.epochs):
        opt.zero_grad()
        loss = net(X, Y)
        loss.backward()
        opt.step()
        with torch.no_grad():
            for p_enc, p_tgt in zip(net.encoder.parameters(), net.target.parameters()):
                p_tgt.mul_(args.ema).add_(p_enc, alpha=1 - args.ema)
        if (epoch + 1) % 50 == 0:
            print(json.dumps({"epoch": epoch + 1, "loss": round(loss.item(), 6)}))

    torch.save(net.encoder.state_dict(), args.out)
    print(json.dumps({"saved": args.out, "final_loss": round(loss.item(), 6)}))


if __name__ == "__main__":
    main()
