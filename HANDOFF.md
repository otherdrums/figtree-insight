# figtree-insight — handoff / current state

## Goal (one line)
Frozen Qwen4-35B (Radeon VII) + a small external predictor (control host) that injects a
**residual boundary** at the crystal layer to improve C-task pass rate and reduce turns-to-solution,
without ever updating model weights.

## The one experiment that matters (not yet run)
- **Stock baseline:** Qwen4-35B Q3_XXS, single turn, no insight, seed=42, reasoning_effort=none
  on `hard15` = **73.3% (11/15)**. Failing: hard05 (wrong output), hard11 (compile), hard12
  (wrong output), hard14 (compile).
- **Treatment (the goal):** same harness/seed/conditions, single turn, but with a **learned
  residual boundary** injected at layer 24. Target: solve those 4 tasks in 1 turn.
- (The multi-turn repair loop reaching 100% in ~2 turns is a *separate* harness capability, not
  the residual-insight result. Don't conflate them.)

## What is DONE and VERIFIED
1. **Residual injection works.** `server/patch/insight-v1.patch` exposes
   `/insights/{capabilities,register,apply,clear}` via llama.cpp **control vectors**
   (`llama_adapter_cvec` — per-layer residual `h_L <- h_L + v`, already in llama.cpp).
   Verified: **zero-vector == baseline** (bit-identical greedy), **non-zero steers logits**
   (next-token logprob -1.56 -> -5.04, token changed).
2. Model facts: n_layer=40, n_embd=2048, crystal_layer_default=24 (0.6*40).
3. **Thinking-mode bug fixed** (critical): Qwen4 is a reasoning model; by default it burns the
   token budget on `reasoning_content` and returns empty `content`. Bench harness now sends
   `reasoning_effort: "none"` + `seed: 42` (deterministic).
4. torch JEPA (`insight/jepa.py`) + SPSA learner (`insight/learn.py`) + client
   (`insight/client.py`), insight store (`insight/store.py`), bench harness (`bench/`).

## Key technical gotchas (do NOT rediscover)
- **MTP conflict:** run the patched server with `--no-mtp`; `--spec-type draft-mtp` + embd
  throws `unsupported batch.has_embd + spec`.
- **Control-vector flat buffer:** `llama_set_adapter_cvec(ctx, data, len, n_embd, L0, L1)` wants
  a FLAT `n_embd * n_layer` buffer, layer L at offset `(L-1)*n_embd`. A bare n_embd vector
  silently lands on layer 1. `data==nullptr` clears.
- **logprob in a handler thread crashes the server.** DONE: `/insights/logprob` is implemented
  as `SERVER_TASK_TYPE_LOGPROB` on the main loop (mirrors the embedding path; reads logits at
  `SLOT_STATE_DONE_PROMPT` via `llama_get_logits_ith`). Two extra gotchas found on the way:
  1. Every task type needs a case in `process_single_task()` (server-context.cpp) or it is
     silently dropped and the handler blocks forever in `wait_for_all`.
  2. Chat servers cap logits outputs at `n_parallel` via `server_output_limits()`
     (`n_outputs_max`). The task requests one output per scored token, so the limit was
     bumped to 512 (`FIGTREE_LOGPROB_MAX_OUTPUTS`) and logits are flagged ONLY at
     continuation positions (`batch.set_output` in the prompt-done block).
  3. `GGML_CUDA_FA_QUANTS` must include `q8_0-q5_0` (launcher uses `-ctk q8_0 -ctv q5_0`) or
     FlashAttention falls back to f16 K/V conversion (slow + different numerics).
- **Batch-layer embd-prefix injection is a dead end** (mixed embd+token batches rejected;
  embd-input is vision-only). Control vectors are the correct mechanism.
- **Seed-dependent variance:** hard05/09/11/12/14 flip pass/fail with the seed. Always compare
  same-seed runs; use seed=42. A rigorous lift claim needs multi-seed averaging.
- torch is CPU-only here (T1000 is sm_75/Turing; modern CUDA torch wheels don't ship sm_75).

## Repo layout
- `server/patch/insight-v1.patch` — the working overlay (apply/clear/capabilities/register).
- `server/patch/server-insight.h` — insight registry header.
- `server/patch/STATUS.md` — detailed injection findings.
- `bench/` — C-task runner (compile+test, full stats, JSON/MD/CSV), `data/tasks/hard15.jsonl`.
- `insight/` — client, store, learn (SPSA), jepa (torch REINFORCE).
- `results/` — sanitized sample results; raw runs in `results/runs/` (gitignored).
- Docs: `README.md`, `ARCHITECTURE.md`, `THEORY.md`, `ATTRIBUTION.md`, `DATA.md`, `DEMO.md`, `RESULTS.md`.

## Next steps (in order)
1. ~~Implement `/insights/logprob` as a task type on the main loop~~ DONE and verified
   (Paris -1.09 vs London -6.91; n_scored == token count; zero-cvec == baseline).
2. 5-seed stock baseline (`bench.cli sweep`, seeds 730608542,710864062,859516007,242281076,
   988695348) — running now; identifies the stable failure set for training.
3. Train a boundary (dense-reward SPSA, `insight/learn.py --reward dense`) on the stable
   failures using the gold-solution logprob as reward.
4. 5-seed treatment sweep (same binary, same seeds, boundary applied via `/insights/apply`)
   vs the stock sweep — the clean single-turn comparison.
5. Optionally validate patched-no-insight == unpatched-stock at the benchmark level (should be
   bit-identical by construction — patch is additive; zero-cvec == baseline already shown).

## Operational details
See `server/HANDOFF.local.md` (gitignored) for IPs, paths, and the exact server launch command.
