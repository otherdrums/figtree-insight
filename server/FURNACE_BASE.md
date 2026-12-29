# Base inference fork (runtime record template)

This project keeps its llama-server changes **separate from the base inference fork**. The base fork is used for gfx906/Radeon VII compatibility.

Keep machine-specific/local runtime details (IPs, absolute host paths, credentials) in a local untracked file (e.g. `server/FURNACE_BASE.local.md`, which is gitignored) or in your run manifest. This tracked file records only the portable facts needed to reproduce the overlay.

## Pinned base (fill in for your deployment)

- Base fork: `https://github.com/sixvolts/llamacpp-gfx906-furnace` (example; use your actual fork)
- Branch: `<branch>`
- Commit: `<commit>`
- Built binary: `llama-server` (from that fork)

## Frozen model (demo target)

- Model: `Qwen4-35B-A3B` (Qwen4 MoE, A3B active) or equivalent frozen coding model
- Quant/format: GGUF (record exact file hash in run manifest)
- Example observed model properties (from `/v1/models`): `n_embd=2048`, `n_ctx_train=1048576`, vocab ~248k
- Endpoint (baseline): `http://<inference-server>:<port>`

## Baseline server command (example shape)

```bash
llama-server \
  -m <MODEL_GGUF> \
  --mmproj <MMPROJ_GGUF> \
  -c 524288 -ngl 999 -fa on -ctk q8_0 -ctv q5_0 \
  -t 8 -tb 16 -b 1024 -ub 2048 --parallel 3 -kvu --jinja \
  --host 0.0.0.0 --port <port> --metrics
```

Record the exact command/flags in the local runtime record or run manifest.

## Overlay policy

- Do **not** commit changes to the base fork.
- Maintain patch/extension in this repo under `server/patch/` and `server/extension/`.
- Build a separate binary (`llama-server-insights`) from a clean base-fork checkout + our patch.
- Dev port: separate from production. Production-port cutover only in planned windows; restore baseline after.
- Record patch hash and base-fork commit in every run manifest.
