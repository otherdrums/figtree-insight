#!/usr/bin/env python3
"""Build per-channel all-layer steering schedules from a layer-sensitivity map.

Reads the *_summary.json produced by scripts/layer_sensitivity.py and emits
one .npy chain per channel (fact, instruction). Each layer slice gets the
same random direction as the sensitivity scan (same seed) scaled to that
layer's measured threshold norm. Layers with no measured threshold (never
crossed delta_scale) get norm 0 by default (or --default-norm).

This makes the per-layer magnitude follow the measured sensitivity: hot
layers get only as much norm as needed to cross the threshold; inert layers
stay at zero.

Usage:
  python scripts/build_all_layer_schedule.py \
    --summary results/runs/layer-sensitivity-qwen4_summary.json \
    --out-dir results/runs/all-layer-schedules \
    --seed 911 --default-norm 0.0 --scale 1.0
"""
import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", required=True, help="*_summary.json from layer_sensitivity.py")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=911, help="must match sensitivity scan seed")
    ap.add_argument("--dim", type=int, default=None, help="vector dim (default: read from server caps not needed; pass explicitly)")
    ap.add_argument("--n-embd", type=int, default=2048)
    ap.add_argument("--default-norm", type=float, default=0.0,
                    help="norm for layers with no measured threshold (None)")
    ap.add_argument("--scale", type=float, default=1.0,
                    help="multiply each threshold norm by this factor")
    ap.add_argument("--cap", type=float, default=None,
                    help="optional per-layer norm cap")
    args = ap.parse_args()

    summary = json.loads(Path(args.summary).read_text())
    layers = [int(x) for x in summary["layers"]]
    dim = args.dim or args.n_embd
    rng = np.random.default_rng(args.seed)
    # reproduce the same per-layer directions as the scan
    dirs = {}
    for l in layers:
        v = rng.standard_normal(dim).astype(np.float32)
        v /= np.linalg.norm(v) + 1e-9
        dirs[l] = v

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"source_summary": args.summary, "seed": args.seed, "scale": args.scale,
                "default_norm": args.default_norm, "cap": args.cap, "channels": {}}

    for channel, key in (("fact", "threshold_by_layer_fact"), ("instruction", "threshold_by_layer_instruction")):
        thr_map = {int(k): v for k, v in summary[key].items()}
        slices = []
        schedule = {}
        for l in layers:
            thr = thr_map.get(l)
            norm = (args.default_norm if thr is None else float(thr)) * args.scale
            if args.cap is not None:
                norm = min(norm, args.cap)
            slices.append((dirs[l] * norm).astype(np.float32))
            schedule[str(l)] = {"threshold": thr, "norm": round(norm, 6)}
        flat = np.concatenate(slices).astype(np.float32)
        path = out / f"all_layer_{channel}.npy"
        np.save(path, flat)
        manifest["channels"][channel] = {
            "path": str(path),
            "n_layers": len(layers),
            "layers": layers,
            "n_nonzero": sum(1 for v in schedule.values() if v["norm"] > 0),
            "total_norm": round(float(np.linalg.norm(flat)), 6),
            "schedule": schedule,
        }
        print(json.dumps({"channel": channel, "path": str(path),
                          "n_nonzero": manifest["channels"][channel]["n_nonzero"],
                          "total_norm": manifest["channels"][channel]["total_norm"]}))

    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {out / 'manifest.json'}")


if __name__ == "__main__":
    main()
