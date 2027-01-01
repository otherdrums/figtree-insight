#!/usr/bin/env python3
"""Craft a trivial rank-2 LoRA GGUF targeting this base model's real tensor
names (Qwen4-A3B "qwen4exp" fork naming), for the adapter-feasibility probe
(docs/DESIGN.md section 2).

Targets one dense attention weight and two MoE expert weights; values are
tiny (rank-2 random at 1e-3). alpha=16. Loader-required metadata:
adapter.type="lora". Run on the box that hosts the model.

Usage (on synapse-2):
  python3 scripts/make_probe_lora.py \
      --model /home/otherdrums/models/qwen4-35b-a3b/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
      --out /tmp/opencode/lora-probe-r2.gguf
"""

import argparse

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--targets",
        default="blk.5.ffn_gate_inp.weight,blk.5.ffn_up_shexp.weight,blk.5.ffn_down_shexp.weight",
        help="comma-separated base tensor names",
    )
    args = ap.parse_args()

    import gguf

    reader = gguf.GGUFReader(args.model, "r")
    tensors = {t.name: t for t in reader.tensors}
    arch = None
    if "general.architecture" in reader.fields:
        arch = str(reader.get_field("general.architecture").parts[-1].tobytes(), "utf-8")

    targets = [t.strip() for t in args.targets.split(",") if t.strip()]
    rng = np.random.default_rng(20261231)

    writer = gguf.GGUFWriter(args.out, arch=arch if arch else "qwen4exp")
    writer.add_string("general.type", "adapter")
    writer.add_string("adapter.type", "lora")
    writer.add_float32("adapter.lora.alpha", 16.0)

    info = []
    for name in targets:
        base = tensors.get(name)
        if base is None:
            print(f"WARN: {name} not in model, skipping")
            continue
        shape = tuple(base.data.shape)  # (out, in) for weights
        if len(shape) != 2:
            print(f"NOTE: {name}: 3D expert tensor {shape} - LoRA-unsupported shape, skipping")
            continue
        out_, in_ = shape
        rank = 2
        # GGUF stores dims reversed vs numpy; C++ sees ne[0]=in, so
        # a=(rank,in) gives a.ne[0]=in==base.ne[0], b=(out,rank) gives b.ne[1]=out
        a = (rng.standard_normal((rank, in_)) * 1e-3).astype(np.float32)
        b = (rng.standard_normal((out_, rank)) * 1e-3).astype(np.float32)
        writer.add_tensor(name + ".lora_a", a)
        writer.add_tensor(name + ".lora_b", b)
        info.append({"name": name, "shape": list(shape), "rank": rank})

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    print(
        {
            "out": args.out,
            "arch": arch,
            "targets": info,
        }
    )


if __name__ == "__main__":
    main()
