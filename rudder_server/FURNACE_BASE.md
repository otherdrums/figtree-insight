# Base inference fork (runtime record template)

This project keeps its llama-server changes **separate from the base inference
fork**. The base fork is used for gfx906/Radeon VII compatibility.

Keep machine-specific/local runtime details (IPs, absolute host paths,
credentials) in a local untracked file (e.g. `server/FURNACE_BASE.local.md`,
which is gitignored) or in your run manifest. This tracked file records only
the portable facts needed to reproduce the overlay.

## Pinned base (fill in for your deployment)

- Base fork: `https://github.com/sixvolts/llamacpp-gfx906-furnace` (example;
  use your actual fork). Reference deployment pins commit `6546e4a`,
  branch `gfx906-perf`.
- Overlay: this repo's `rudder_server/patch/insight-v2.diff` (control-vector insight
  endpoints + logprob task). See `rudder_server/patch/README.md`.
- Built binary: `llama-server` built from the clean base-fork tree **plus** the
  overlay patch (never modify the base checkout in place).

## Frozen model (demo target)

- Model: `Qwen4-35B-A3B` (Qwen4 MoE, 3B active), Q3_XXS quant, GGUF format
  (record the exact file hash in run manifests).
- Example observed model properties: `n_embd=2048`, `n_layer=40`,
  `n_ctx_train=1048576`, vocab ~248k.
- Endpoint (baseline): `http://<inference-server>:<port>`.

## Server commands

Baseline (stock) server — example shape:

```bash
llama-server \
  -m <MODEL_GGUF> \
  --mmproj <MMPROJ_GGUF> \
  -c 524288 -ngl 999 -fa on -ctk q8_0 -ctv q5_0 \
  -t 8 -tb 16 -b 1024 -ub 2048 --parallel 3 -kvu --jinja \
  --host 0.0.0.0 --port <port> --metrics
```

Patched (insights) server — same flags plus `--no-mtp` (the control-vector
path conflicts with MTP spec decode), on a separate dev port:

```bash
<build-dir>/build-hip/bin/llama-server \
  -m <MODEL_GGUF> --mmproj <MMPROJ_GGUF> \
  -c 524288 -ngl 999 -fa on -ctk q8_0 -ctv q5_0 \
  -t 8 -tb 16 -b 1024 -ub 2048 --parallel 3 -kvu --jinja \
  --no-mtp --host 0.0.0.0 --port <dev-port> --metrics
```

> The `-ctk q8_0 -ctv q5_0` pair must match the build's `GGML_CUDA_FA_QUANTS`
> (it must include `q8_0-q5_0`), otherwise FlashAttention falls back to f16 K/V
> conversion — slower and different numerics (this invalidated earlier
> baselines). Record the exact command/flags in the local runtime record or run
> manifest.

## Overlay policy

- Do **not** commit changes to the base fork.
- Maintain the patch in this repo under `rudder_server/patch/` (canonical:
  `insight-v2.diff`).
- Build a separate binary from a clean base-fork checkout + our patch.
- Dev port: separate from production. Production-port cutover only in planned
  windows; restore baseline after.
- Record patch hash and base-fork commit in every run manifest.
