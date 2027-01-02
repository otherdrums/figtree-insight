#!/usr/bin/env python3
"""Per-layer sensitivity / threshold map for residual steering.

For each layer: apply a single random residual at a fixed direction across a
norm grid and measure the anchor-logprob delta from baseline. A layer's
threshold = the norm where its delta first crosses `--delta-scale`; layers
with low thresholds are high-leverage for that channel.

Two anchor channels (instruction/fact classes):
  fact:        "The capital of France is" -> " Paris"  (knowledge)
  instruction: a formatting-convention continuation

Works against any SteeringBackend contract backend:
  HF (local, offline):   --hf-model sshleifer/tiny-gpt2
  HTTP (server):         --endpoint http://...:8081 --server-layers 39

Usage (offline):
  python scripts/layer_sensitivity.py --hf-model hf-internal-testing/tiny-random-gpt2 \
      --layers 1,2,3 --norms 0.2,0.5,1.0

Outputs JSONL lines per (layer, norm, channel) + a summary map.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from rudder.backends.base import SteeringBackend

FACT = {"prompt": "The capital of France is", "continuation": " Paris"}
INSTRUCTION = {"prompt": "Format the result as hex.  255 + 16 =", "continuation": " 0x10f"}

KEYS = ["fact", "instruction"]


def build_backend(args) -> SteeringBackend:
    n_layer = None
    if args.hf_model:
        from rudder.backends.hf import HFLocalBackend

        be = HFLocalBackend(args.hf_model)
        n_layer = be.n_layer
    else:
        from rudder.backends.llama_cpp_http import InsightServerClient

        be = InsightServerClient(args.endpoint, timeout=600)
        caps = be.capabilities()
        n_layer = caps.get("n_layer", 40)
    return be, n_layer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf-model", default=None, help="local HF model id (offline mode)")
    ap.add_argument("--endpoint", default=None, help="server endpoint (http mode)")
    ap.add_argument("--layers", default=None, help="comma list (default: all valid)")
    ap.add_argument("--norms", default="0.2,0.5,1.0,2.0")
    ap.add_argument(
        "--delta-scale",
        type=float,
        default=0.2,
        help="per-anchor-pair |logprob delta| (nats) that defines the layer threshold",
    )
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=911)
    args = ap.parse_args()

    be, n_layer = build_backend(args)
    if args.layers:
        layers = [int(x) for x in args.layers.split(",") if x.strip()]
    else:
        layers = list(range(1, n_layer))  # contract: [1, n_layer)
        if args.hf_model is None:
            layers = [l for l in layers if 1 <= l < n_layer]
    norms = [float(x) for x in args.norms.split(",") if x.strip()]
    dim = be.capabilities().get("n_embd", 2048) if not args.hf_model else be.n_embd
    if args.hf_model is None:
        dim = be.capabilities().get("n_embd", 2048)

    rng = np.random.default_rng(args.seed)
    anchors = {"fact": FACT, "instruction": INSTRUCTION}
    baseline = {
        k: [round(p["logprob"], 12) for p in be.logprob(pairs=[v])["logprobs"]]
        for k, v in anchors.items()
    }
    # per-layer fixed directions (same direction across the norm grid)
    dirs = {l: rng.standard_normal(dim).astype(np.float32) for l in layers}
    for l in layers:
        dirs[l] /= np.linalg.norm(dirs[l]) + 1e-9

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    thresholds: dict[str, dict[int, float | None]] = {k: {} for k in KEYS}
    max_delta: dict[str, dict[int, float]] = {k: {} for k in KEYS}

    with out_path.open("w") as f:
        for l in layers:
            for norm in norms:
                be.apply(vector=dirs[l] * norm, layer=l)
                try:
                    steered = {
                        k: [round(p["logprob"], 12) for p in be.logprob(pairs=[v])["logprobs"]]
                        for k, v in anchors.items()
                    }
                finally:
                    be.clear()
                for k in KEYS:
                    delta = sum(abs(a - b) for a, b in zip(steered[k], baseline[k]))
                    row = {"layer": l, "norm": norm, "channel": k, "delta": round(delta, 6)}
                    f.write(json.dumps(row) + "\n")
                    print(json.dumps(row), flush=True)
                    md = max_delta[k].setdefault(l, 0.0)
                    md = max(md, delta)
                    max_delta[k][l] = md
                    if thresholds[k].get(l) is None and delta >= args.delta_scale:
                        thresholds[k][l] = norm
        f.flush()

    summary = {
        "n_layer": n_layer,
        "layers": layers,
        "norms": norms,
        "delta_scale": args.delta_scale,
        "threshold_by_layer_fact": {str(l): thresholds["fact"].get(l) for l in layers},
        "threshold_by_layer_instruction": {
            str(l): thresholds["instruction"].get(l) for l in layers
        },
        "max_delta_fact": {str(l): max_delta["fact"].get(l) for l in layers},
        "max_delta_instruction": {str(l): max_delta["instruction"].get(l) for l in layers},
    }
    (out_path.parent / (out_path.stem + "_summary.json")).write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
