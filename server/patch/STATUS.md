# Residual injection overlay — status (verified on gfx906 hardware)

## WORKING — crystal-layer residual injection via control vectors

llama.cpp already implements per-layer residual injection as **control vectors**
(`llama_adapter_cvec`): each layer L has a residual tensor `h_L <- h_L + v_L`
added via `ggml_add` (`build_cvec`). Our patch exposes this as an insight API.

### Endpoints (live, verified)
- `GET /insights/capabilities` -> `{n_layer, n_embd, crystal_layer_default, ...}`
  (measured: n_layer=40, n_embd=2048, crystal=24)
- `POST /insights/register` -> store `{insight_id, layer, vector_b64}`
- `POST /insights/apply` -> apply an insight at layer L (builds the flat
  per-layer cvec buffer and calls `llama_set_adapter_cvec(ctx, flat, n_embd*n_layer, n_embd, L, L)`)
- `POST /insights/clear` -> `llama_set_adapter_cvec(ctx, nullptr, ...)` (baseline)

### Verified behavior
- **Zero-vector insight == baseline output (bit-identical under greedy)** — non-destructive gate PASSED.
- **Non-zero insight steers the model** — measured next-token logprob change
  (-1.5640 -> -5.0404) and greedy token change after applying a random vector at layer 24.
- Run with `--no-mtp` (control-vector + embd paths conflict with MTP spec decode).

### Why this is the correct fix
Earlier batch-layer embd-prefix injection failed because llama.cpp rejects mixed
embd+token batches and the embd-input path is wired for vision tokens only.
The control-vector mechanism injects mid-network (the actual crystal layer), so
it avoids both constraints and matches the mathdb/LARQL residual approach.

### Key implementation note (the gotcha)
`llama_adapter_cvec::apply` expects a FLAT buffer of `n_embd * n_layer` floats,
with data for layer L at offset `(L-1)*n_embd` (layer 0 has no tensor). Passing a
bare `n_embd` vector silently lands on layer 1. The apply endpoint builds the
correct zeroed flat buffer with the vector placed at the target layer.

## Files
- `server/patch/insight-v1.patch` — full git diff against pinned furnace commit.
- `server/patch/server-insight.h` — insight registry header (drop into tools/server/).

## Next (learning loop)
- Python learner: train the insight vector (control vector) to maximize gold
  continuation logprob / pass rate on train split, then re-benchmark heldout.

## Update: dense reward (`/insights/logprob`)
- Attempted teacher-forced logprob via a raw forward pass in the HTTP handler.
- **Crashes the server**: a raw `llama_process`/`llama_synchronize` on the handler thread is
  not thread-safe in this fork (crash in httplib thread-pool worker). Not committed.
- Correct approach: run it on the main loop as a dedicated task type
  (`SERVER_TASK_TYPE_LOGPROB`), mirroring the embedding/LoRA task plumbing
  (`post_embeddings` -> `SERVER_TASK_TYPE_EMBEDDING` -> slot decode -> read logits via
  `llama_get_logits_ith`), and return the summed logsoftmax over continuation tokens.
