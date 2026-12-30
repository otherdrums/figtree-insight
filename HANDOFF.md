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
- **logprob in a handler thread crashes the server.** A raw `llama_process`/`llama_synchronize`
  from an HTTP handler is not thread-safe here (crash in httplib worker). Must run on the main
  loop via a `SERVER_TASK_TYPE_LOGPROB` task (mirror the embedding/LoRA path:
  `post_embeddings` -> task -> slot decode -> `llama_get_logits_ith`).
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
1. Implement `/insights/logprob` as a **task type on the main loop** (dense teacher-forced
   logprob of the gold continuation under the applied boundary). This is the linchpin.
2. Train a boundary (SPSA or JEPA) against that dense reward on the 4 failing tasks.
3. Run the clean experiment: stock single-turn vs boundary single-turn, seed=42, hard15.
4. Optionally validate patched-no-insight == unpatched-stock at the benchmark level (should be
   bit-identical by construction — patch is additive; zero-cvec == baseline already shown).

## Operational details
See `server/HANDOFF.local.md` (gitignored) for IPs, paths, and the exact server launch command.
