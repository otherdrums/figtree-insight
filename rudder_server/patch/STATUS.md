# Residual injection overlay — status (verified on gfx906)

## Current: WORKING — control-vector boundary + dense logprob reward

llama.cpp already implements per-layer residual injection as **control
vectors** (`llama_adapter_cvec`): each layer L gets `h_L ← h_L + v_L` via
`ggml_add` in the graph build. Our overlay exposes that machinery as an HTTP
insight API and adds a teacher-forced logprob task for training. Canonical
combined patch: **`insight-v2.diff`** (apply scripts: `patch_cvec.py` then
`patch_logprob_task.py`; registry header: `server-insight.h`).

### Endpoints (live, verified)

- `GET /insights/capabilities` → measured `n_layer=40`, `n_embd=2048`,
  `crystal_layer_default=24`, supports `["register","apply","clear","logprob"]`.
- `POST /insights/register` `{insight_id, layer?, vector_b64}` → `{ok, insight_id, dim}`.
- `POST /insights/apply` `{insight_id}` or `{vector_b64, layer}` → builds the
  flat per-layer cvec buffer and calls
  `llama_set_adapter_cvec(ctx, flat, n_embd*n_layer, n_embd, L, L)`.
- `POST /insights/clear` `{}` → `llama_set_adapter_cvec(ctx, nullptr, …)` (baseline).
- `POST /insights/logprob` `{pairs:[{prompt, continuation}, …]}` →
  `{logprobs:[{index, logprob, n_scored, per_token}, …]}` (summed logsoftmax over the
  continuation tokens under the applied boundary).

### Verified behavior

- **Zero-vector insight == baseline** (bit-identical greedy) — non-destructive
  gate PASSED (apply-zero and clear both verified).
- **Non-zero insight steers the model** — random vector at layer 24: next-token
  logprob −1.5640 → −5.0404, greedy token changed.
- **Logprob endpoint correct** — " Paris" ≈ −1.09 vs " London" ≈ −6.91 for
  "The capital of France is"; `n_scored` matches the continuation token count
  exactly; zero-cvec == baseline on this channel too.
- Server runs with `--no-mtp` (control-vector + MTP spec decode conflict).

### Why control vectors (and not the v1 approach)

The earlier embedding-prefix design (v1) failed because llama.cpp rejects mixed
embd+token batches and the embd-input path is wired for vision tokens only.
Control vectors inject mid-network at the actual crystal layer, avoiding both
constraints and matching the mathdb/LARQL residual approach. v1 is superseded:
see `insight_v1_reference.md`.

### Key implementation gotchas (the ones that cost days)

1. **Flat cvec buffer.** `llama_adapter_cvec::apply` expects a FLAT
   `n_embd · n_layer` float buffer, data for layer L at offset `(L−1)·n_embd`
   (layer 0 has no tensor). Passing a bare `n_embd` vector silently lands on
   layer 1. The apply handler builds the correct zeroed flat buffer.
2. **Logprob task dispatch.** Every task type needs a case in
   `process_single_task()` (server-context.cpp) or it is **silently dropped**
   and the handler blocks forever in `wait_for_all`. Added
   `case SERVER_TASK_TYPE_LOGPROB:` alongside the embedding/rerank cases.
3. **Output limits.** Chat servers cap logits outputs at `n_parallel` via
   `server_output_limits()`. The logprob task requests one logits row per
   scored token, so the limit was raised: `result.total` bumped to
   `FIGTREE_LOGPROB_MAX_OUTPUTS = 512` (~310 MB worst-case logits reserve;
   measured VRAM headroom ~1.85 GB, fine), and logits are flagged ONLY at
   continuation positions (`batch.set_output` in the prompt-done block),
   mirroring the `label_pos` decision pattern. LOGPROB deliberately does NOT
   set `need_embd()`.
4. **No GPU work in handler threads.** A raw `llama_process`/`llama_synchronize`
   in an httplib handler thread crashes the server. The logprob path is a
   proper task on the main loop (handler tokenizes + posts task; slot pipeline
   decodes; `send_logprob()` reads `llama_get_logits_ith` at
   `SLOT_STATE_DONE_PROMPT` and replies).
5. **FA kernel numerics.** The server warned
   `no FlashAttention vector kernel compiled for K/V types q8_0-q5_0`
   (launcher uses `-ctk q8_0 -ctv q5_0`) and fell back to f16 K/V conversion —
   slower AND different numerics. Fixed by reconfiguring `GGML_CUDA_FA_QUANTS`
   to include `q8_0-q5_0` (the fork compiles one `fattn-vec-instance-<K>-<V>.cu`
   per pair). **All baselines predating this rebuild are superseded** — the
   authoritative 5-seed baseline was measured on the rebuilt binary.
6. **Continuation length.** Guarded to 1..480 tokens per continuation
   (limit 512 rows minus prompt/headroom). Measured max gold continuation on
   hard15 = 456 tokens (hard06_word_freq).

## Files

- `rudder_server/patch/insight-v2.diff` — canonical combined diff (endpoints + logprob task).
- `rudder_server/patch/patch_cvec.py` — applies the control-vector overlay.
- `rudder_server/patch/patch_logprob_task.py` — applies the logprob task on top.
- `rudder_server/patch/server-insight.h` — insight registry header (drop into tools/server/).
- `rudder_server/patch/insight-v1.patch`, `insight_v1_reference.md` — superseded v1 (embd-prefix).

## Next (learning loop)

- Python learner: train the boundary (control vector) against the dense reward
  (`/insights/logprob` gold-continuation score, `insight/learn.py --reward dense`)
  on the stable failure set, then re-benchmark heldout — **in progress**.

## Audit notes (post-verification)
- **apply/clear run on HTTP handler threads.** `llama_adapter_cvec::apply` writes the cvec
  tensors directly; a *concurrent* decode could read them mid-write. All current clients
  (bench, learners) serialize requests and never decode while applying, so this is safe in
  practice — but a concurrent client would race. Routing apply/clear through a CONTROL task
  on the main loop would close this properly if concurrency ever matters.
- **parse_special=true (fixed).** The logprob endpoint originally tokenized prompts with
  `parse_special=false`, so ChatML markers (`<|im_start|>` etc.) became subword text
  (42 tokens vs 18) — the reward scored the gold continuation against a *different* prompt
  than the chat path feeds the model. Fixed in the handler + patch recipe.
