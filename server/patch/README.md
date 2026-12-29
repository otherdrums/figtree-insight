# Furnace overlay patch (insight injection)

Target base: `sixvolts/llamacpp-gfx906-furnace` (pinned commit recorded in run manifest / local runtime record).

## Goal

Add a minimal, auditable overlay that:
- registers named insight vectors
- accepts `insight_ids` on completion/chat requests
- injects insight vectors into the frozen model forward pass
- exposes `/insights/capabilities`, `/insights/register`, `/insights/logprob`, `/insights/loss`

No model weight updates. No base-fork commits.

## v1 injection (implement first)

**Embedding-prefix injection (layer 0).**

- On request, resolve `insight_ids` -> vectors (dim must equal `n_embd_inp`).
- Prepend vector(s) as embedding rows to the prompt evaluation (same mechanism as `inp_embd` multimodal/realtime rows in furnace server).
- Record `insight_mode=embd_prefix_v1` in response metadata.

Why v1 first: uses existing server embedding path, minimal risk, end-to-end measurable. Limitation: injects at input embedding layer, not crystal layer.

## v2 injection (next)

**Crystal-layer suffix replay.**

- Capture/insert boundary at layer `L = round(0.6 * n_layers)` (configurable).
- Prepend boundary row at L, shift prompt positions/masks/RoPE as in mathdb replay notes.
- Requires a small llama.cpp decode hook (graph input / callback) to override hidden state at L.

## Files to add/change (furnace)

- `tools/server/server-insight.h/.cpp` (new): registry + logprob/loss helpers
- `tools/server/server-context.h/.cpp`: parse `insight_ids`/`insight_mode`; prepend embd rows
- `tools/server/server-http.cpp` (or route registration site): add `/insights/*` handlers
- `tools/server/CMakeLists.txt`: compile new files

## Build

```bash
# on inference server, in a clean build dir (never modify base fork checkout)
git clone <furnace-checkout-or-remote> <build-dir>
cd <build-dir> && git checkout <pinned-commit>
git apply /path/to/figtree-insight/server/patch/insight-v1.patch
cmake -B build-hip -S . <same flags as base build>
cmake --build build-hip -j --target llama-server
# binary: build-hip/bin/llama-server (run on dev port)
```

## Verification

1. `/health` ok on dev port.
2. `/insights/capabilities` reports model + patch hash.
3. Zero-vector insight => same completion/logprob as baseline (within tolerance).
4. Random insight != same effect as trained insight (ablation).
5. Teacher-forced logprob endpoint returns stable values.
6. Production port untouched until planned cutover.
