# Residual injection overlay — status

## What works (verified on real gfx906 hardware, frozen Qwen4-35B Q3_XXS)

- `/insights/capabilities` — returns `{"ok":true,"patch":"figtree-insight-v1","supports":["capabilities","register"],...}`
- `/insights/register` — stores named float vectors (dim == n_embd) in process memory; base64 or JSON array.
- Request parsing for `insight_embd` + `insight_mode` on `/completion` and `/v1/chat/completions`.
- Patched binary builds clean (HIP/gfx906) and serves normal requests; no base-fork commits.

## What does NOT work yet (honest)

- **Actual residual boundary injection.** The parsed `insight_embd` is currently *ignored* (serves baseline) because the first two embd-prefix injection attempts crashed the decode. The safe shipped state logs a warning and serves baseline rather than crash.

## Root cause of the injection crash (for the next iteration)

The server's text-prompt path adds tokens via `batch.add(token, pos_next(), ...)`, while embeddings go through a separate multimodal (`mtmd`) batch path. Prepending a raw `batch.add_embd(...)` row in the text loop corrupts sequence/position accounting (and mixed embd+token batches are not supported on the plain text path). Correct fix: route the insight prefix through the multimodal-like embedding path, or add a dedicated position-reserved prefix slot so text tokens start at position 1 and the KV sequence is consistent.

## Next iteration (concrete)

1. Follow `process_mtmd_chunk` / `add_mtmd_chunk` and give the insight vector its own embd chunk with correct `pos` per M-RoPE section and seq_id.
2. Reserve position 0 for the insight row; text tokens start at position 1.
3. Keep the non-destructive zero-vector test as the gate: zero insight == baseline logits.
4. Then implement layer-L crystal-layer suffix replay (v2) per mathdb `docs/boundary_residual.md`.
