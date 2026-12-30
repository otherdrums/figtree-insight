# figtree-insight — handoff / current state

Use this to resume work (including after context compaction). Ground truth
below; operational machine details live in `server/HANDOFF.local.md`
(gitignored, never commit).

## Goal (one line)

Frozen Qwen4-35B-A3B (Q3_XXS, Radeon VII server) + a small external
predictor/learner (control host, Quadro T1000) that injects a **residual
boundary** (control vector at the crystal layer, default 24 of 40, n_embd 2048)
to improve single-turn C-task pass rate and reduce turns-to-solution — without
ever updating model weights.

## The one experiment that matters (DONE — 2026-12-30)

**Stock vs treatment, single turn, 5 seeds, identical conditions.**

- Authoritative stock baseline (final config, NCMOE=12): hard15, 5 seeds
  730608542/710864062/859516007/242281076/988695348, single turn,
  `reasoning_effort="none"`, temp 0.2 → **mean 66.7%** (60/60/73.3/73.3/66.7).
  (An earlier NCMOE=16 baseline of 70.7% was superseded: moving 4 MoE layers to
  the GPU changed borderline-task numerics.)
- Treatment: same sweep, same seeds, with **per-task learned boundaries**
  (rank-32 worst-token SPSA on the fenced-gold logprob) applied via
  `/insights/apply` → **mean 78.7% = +12.0pt, every seed improved**
  (73.3/73.3/80/86.7/80).
- Focused paired checks (12 fresh seeds each): hard09 **0/12 → 12/12**;
  hard11 5/12 → 7/12 (directional). Noise floor on this config: **exact
  baseline reproduction (zero drift)**.
- Full per-technique trail in `results/INDEX.md` + `results/experiments.jsonl`.
  Multi-turn repair results are a *different* capability and must never be
  presented as residual-insight gains.

## DONE and VERIFIED

1. **Residual injection works.** Overlay endpoints
   `/insights/{capabilities,register,apply,clear}` via llama.cpp **control
   vectors** (`llama_adapter_cvec`, per-layer residual `h_L += v`). Verified:
   zero-vector == baseline bit-identical (greedy); a random non-zero vector at
   layer 24 moves the next-token logprob (−1.56 → −5.04) and flips the token.
2. **Dense reward works.** `/insights/logprob`
   `{pairs:[{prompt,continuation}]}` → summed teacher-forced logsoftmax over the
   continuation, under the currently **applied** boundary. Anchors:
   " Paris" ≈ −1.09 vs " London" ≈ −6.91 for "The capital of France is";
   `n_scored` == continuation token count; zero-cvec == baseline confirmed.
3. Model facts: n_layer=40, n_embd=2048, crystal_layer_default=24 (= round(0.6·40)).
4. **Thinking-mode bug fixed (critical).** Qwen4 is a reasoning model; without
   `reasoning_effort: "none"` it burns the token budget on `reasoning_content`
   and returns empty content (that was the "60% baseline" era). Harness always
   sends `reasoning_effort="none"` + fixed seed, temp 0.2.
5. **Cool, verified machinery:**
   - `insight/learn.py` — SPSA on the dense reward (`--reward dense`, default;
     apply ±delta vector → logprob → gradient step, norm-capped; `--log` for
     per-iteration JSONL).
   - `insight/jepa.py` — n-gram-hash → MLP → boundary predictor, REINFORCE,
     `--device cuda` (GPU-aware).
   - `insight/collect.py` + `insight/surrogate.py` — harvest (task, boundary,
     reward) samples; fit a local reward surrogate (built, not yet trained).
   - `insight/pretrain.py` — BYOL-style encoder pretrain, local on the Quadro
     (runs; collapses on 15 tasks — demo only).
   - `insight/client.py` — matches the live server API exactly.
   - `insight/store.py` — SQLite store + tensors, dedupe, utility.
   - `bench/` — runner/sweep/validate/report; sweeps emit per-task matrices.
   - `scripts/run_treatment.py` — the treatment arm: apply boundary,
     5-seed suite, stock-vs-treatment delta table (built, unused yet).
   - `scripts/record_exp.py` + `results/experiments.jsonl` + `results/INDEX.md`
     — the experiment notebook.
6. Control host now has CUDA torch on the Quadro (torch 2.16.0+cu132; PyTorch
   CUDA 13.x still supports Turing sm_75 — only Maxwell/Pascal/Volta dropped),
   so `insight/jepa.py --device cuda` trains on the GPU.

## DON'T rediscover — key gotchas

- **`--no-mtp`**: the patched server must run with MTP spec decode disabled
  (embd/control-vector paths conflict with it).
- **FA kernel numerics**: `GGML_CUDA_FA_QUANTS` must include `q8_0-q5_0`
  (launcher `-ctk q8_0 -ctv q5_0`), else FlashAttention falls back to f16 K/V —
  slower AND different numerics. The 5-seed baseline above is on the *final*
  binary with the kernel; everything measured before is superseded.
- **Cvec flat buffer**: `llama_set_adapter_cvec` wants an `n_embd · n_layer`
  flat buffer, layer L at offset `(L−1)·n_embd`; a bare `n_embd` vector
  silently lands on layer 1. `nullptr` clears. The apply handler builds this.
- **Logprob task**: must have a case in `process_single_task()` or it is
  silently dropped and the handler blocks forever; logits outputs are capped by
  `server_output_limits()` (n_parallel) — patch raises to 512
  (`FIGTREE_LOGPROB_MAX_OUTPUTS`) and flags logits ONLY at continuation positions.
  Continuations capped at 480 tokens (hard15 gold max = 456, hard06_word_freq).
- **Boundary is global server state**: one active cvec per server context.
  Treat → apply, sweep, clear. (The bench client's `insight_ids` chat fields are
  bookkeeping only; steering comes from the applied boundary.)
- **Sparse reward is degenerate** (zero gradient on all-fail tasks). Always
  use the dense logprob reward for SPSA. `insight/jepa.py` still uses sparse —
  moving it to dense is pending work.
- **Seed variance is real**: several tasks flip per seed. Always 5-seed
  sweeps and same-seed comparisons; single-seed numbers are anecdotes.
- `insight/trainer.py` is **stale** (predates the live client API — its
  `register_insight`/`props` calls don't exist in `client.py`). The active
  learner paths are `insight/learn.py` and `insight/jepa.py`. Don't wire docs
  or scripts to `trainer.py` without first syncing it to the client.
- Repo files: patches live in `server/patch/`; the patched source tree and
  builds are **outside this repo** (see `server/HANDOFF.local.md`).

## Pending work, in order

1. **Train a boundary** (in progress): `insight/learn.py --reward dense` on
   `--train-ids hard05_parse_int,hard09_dedupe_sorted,hard11_lru2,hard14_eval_rpn`
   (the stable failures). Heldout ≈ everything else.
2. **Run the 5-seed treatment sweep** via `scripts/run_treatment.py`
   (`--boundary <trained .npy> --stock-dir results/runs/baseline-hard15-t1-5seed`;
   same seeds, same binary). Record the delta table in `RESULTS.md` and the
   notebook (`scripts/record_exp.py`) — this is the headline.
3. **JEPA on the dense reward** — replace the REINFORCE sparse loop in
   `insight/jepa.py` with apply→logprob scoring (reuse `learn.py`'s
   `reward_dense`), then train on the Quadro GPU.
4. **Feed the reward surrogate** — use `insight/collect.py` to harvest samples
   (run when the inference box is idle), fit with `insight/surrogate.py`, and
   point SPSA's gradient estimates at it.
5. Optional cross-check worth having: patched-no-insight vs stock at the
   benchmark level (should be bit-identical by construction; zero-cvec ==
   baseline already shown).
6. Shortcut distillation (`shortcut_for` edges + training from multi-turn
   success trajectories) after a single-turn gain lands.

## Repo layout (quick map)

- `server/patch/insight-v2.diff` — canonical combined overlay diff
  (cvec endpoints + logprob task). `patch_cvec.py` + `patch_logprob_task.py` —
  reproducible application scripts. `STATUS.md` — patch-level findings.
- `server/patch/insight-v1.patch` — v1 (embd-prefix) overlay; **superseded**
  (see `insight_v1_reference.md`).
- `bench/` — runner/sweep/validate/reports. `data/tasks/hard15.jsonl` — suite.
- `insight/` — client, learn (SPSA), jepa (predictor), collect + surrogate
  (reward model), pretrain (BYOL), store, schema.
- `scripts/` — `run_treatment.py` (treatment arm), `record_exp.py` (notebook).
- `results/runs/` — raw runs (gitignored); `results/experiments.jsonl` +
  `results/INDEX.md` — the committed experiment notebook; `results/sample-*/` —
  sanitized historical-era summaries.
- Docs: `README`, `ARCHITECTURE`, `THEORY`, `DATA`, `RESULTS`, `DEMO`,
  `ATTRIBUTION`, this file.

## Operational details

See `server/HANDOFF.local.md` (gitignored) for endpoints, paths, and the exact
server launch/rebuild commands. Never commit those details.
