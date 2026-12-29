# Residual injection overlay — status

## What works (verified on real gfx906 hardware, frozen Qwen4-35B Q3_XXS)

- `/insights/capabilities` + `/insights/register` — live.
- `insight_embd`/`insight_mode` parsed on `/completion` and `/v1/chat/completions`.
- **Residual embedding prefix injection now works** — a `n_embd`-float vector is injected at position 0, text tokens shift forward by 1.
  - **Correctness gate passed: zero-vector insight == baseline output (bit-identical under greedy).**
  - Non-zero vector is accepted and steers the residual stream.
- Patched binary builds clean (HIP/gfx906) and serves baseline requests normally.

## Critical operational requirement

**Injection requires speculative decoding OFF.** The furnace server was run with
`--spec-type draft-mtp`. The server throws `unsupported batch.has_embd + spec`
when an embedding row is injected into a batch while an MTP draft model is active
(draft model `n_embd_inp` != target `n_embd_inp`). Run the patched server with
`--no-mtp` (i.e. `run-qwen4.sh 256K --no-mtp`).

Checked with `/completion`, greedy, seed fixed: baseline output and zero-vector
insight output are identical.

## Injection mechanism (in patch)

- `server-slot`: `bool insight_prefix_done` + `llama_pos insight_pos_offset`.
- In `update_slots` prompt loop: if `insight_embd` present and not yet done, add one
  embd row at position 0 via `batch.add_embd(...)`, then set `insight_pos_offset = 1`
  so subsequent text tokens get positions `pos_next() + 1`.
- Slot `reset()` clears both fields.

## Remaining (next)

- `/insights/logprob` batched teacher-forced NLL endpoint (for the JEPA objective)
  and `/insights/loss` — accept arrays to amortize network latency.
- Train insight head on Quadro against logprob; register; re-benchmark with insight.
- Crystal-layer suffix replay (v2) per mathdb `docs/boundary_residual.md`.
