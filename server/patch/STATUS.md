# Residual injection overlay — status (verified on gfx906 hardware)

## Live and working
- `/insights/capabilities`, `/insights/register` — live (vector registry, dim check).
- `insight_embd` / `insight_mode` parsing on `/completion` + `/v1/chat/completions`.
- Patched binary builds clean (HIP/gfx906), serves baseline requests stably.
- Run requirement: `--no-mtp` (see below).

## The residual injection — precise finding

This fork's (upstream llama.cpp) batch/decode layer **does not support injecting a
raw embedding prefix into a text prompt** without deeper surgery:

1. **Mixed embd+token batch is rejected.** `common_batch` tracks a single content
   type per batch (`has_token()` / `has_embd()` check only `tokens[0]`). Prepending
   an `add_embd` row to the text-prompt batch => `llama_process` returns -1
   (`"Invalid input batch"`).

2. **Separate position-0 embed decode creates a KV position gap.** Decoding the
   boundary row in its own `llama_process` at position 0, then text at positions
   1..N, is rejected because the model's generic embd-input path is wired for the
   *vision* tokens (via the mtmd/mmproj adapter), not for a raw hidden-state prefix;
   the slot's memory seq then has a gap / embd row the token path can't continue.

3. **MTP conflict** (orthogonal): `--spec-type draft-mtp` throws
   `unsupported batch.has_embd + spec` when spec is active and an embd row exists
   (draft model `n_embd_inp` != target). Must run `--no-mtp`.

**What is proven:** the full pipeline parses and carries the boundary to the decode
call, and the request path is clean (no server crash — the current build logs and
serves baseline for insight requests).

## Correct next step (v2, the actual mathdb approach)

Inject the residual **at the crystal layer inside ggml** (`ggml_build_forward` /
`llama-graph.cpp`), not at the batch input layer:

- Add a hook that, after layer `L ≈ 0.6 * n_layers`, adds the boundary vector
  `b` (dim == hidden) to the residual stream: `h_L <- h_L + b` (norm-matched),
  for the chosen sequence rows.
- This is exactly mathdb/LARQL's "crystal-layer residual"; it avoids the embd-input
  and mixed-batch constraints entirely, and is compatible with speculative decoding.
- Gate: zero boundary == baseline logits (already the standing test).

## Monitoring
Server log: `tail -f /tmp/opencode/qwen4-insights.log` (patched, `--no-mtp`).
