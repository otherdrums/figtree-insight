# rudder (fka figtree-insight) — handoff / current state

Use this to resume work (including after context compaction). Ground truth
below; operational machine details live in `rudder_server/HANDOFF.local.md`
(gitignored, never commit).

## Goal (one line)

Frozen Qwen4-35B-A3B (Q3_XXS, Radeon VII server) + a small external
learner (control host, Quadro T1000) that injects **residual steering
vectors** (h_L += v, crystal layer default 24 of 40, n_embd 2048) to improve
single-turn C-task pass rate — without ever training model weights (overlay
artifacts only: residual vectors live; adapters/projectors probed in
`docs/DESIGN.md`). The
system is packaged as **rudder**: a methodology-agnostic substrate
(backends/core) with learner plugins, and **rudder-server**: the llama.cpp
overlay speaking the versioned protocol.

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

## Composition & transfer — the graph era results (2026-12-30)

Everything below was measured paired/seeded on this same server config; raw
trail in `results/INDEX.md` (Composition verdicts table) + `experiments.jsonl`.

- **Naive chaining cancels + crosstalks.** Summed independent vectors applied
  globally: hard11 **5/5→1/5** (annihilated), hard15 −2, hard08 −1; +9.3pt.
- **Joint chains fix cancellation.** One multi-layer chain (24+36), trained by
  ONE objective over hard09+hard11: hard09 focus **3/12→12/12**; with
  `--task-weights hard11:3` the same chain applied GLOBALLY matched the
  per-task record **+12.0pt (78.7%) with ZERO holdout damage** — first
  composed artifact to equal per-task. BUT the joint objective allocates
  capacity unevenly: hard11 never recovers its per-task level (sweep seeds
  1/5 vs its own boundary 5/5). Next knob: per-layer ownership.
- **Transfer facts (matched seeds, comp02 0/12 stock):** static vector
  transfer = nothing; cross-task failure-record contrast = nothing (retrieved
  scored ABOVE gold, −0.84 gap); chained/parent-seeded init = 0/12; gold-only
  200 iters = 0/12. The ONLY crossing recipe for unseen tasks: **single-layer,
  from-scratch, own-failure contrast** (2–3/12 across draws).
- **Pool currency locked to data**: same-task vectors (task_id match, +12pt
  case), per-site fresh failure harvest, methods/outcomes. Cross-site records
  don't transfer as contrast targets.
- **Server**: protocol v2 live (`patch_version: 2`, `apply-multi`, logprob
  cap 992); identity gate implemented in the backend contract. **License:
  plain MIT.**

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
   `n_scored` == continuation token count; **per-token logprobs returned**
   (`per_token`) for reward shaping; zero-cvec == baseline confirmed.
3. Model facts: n_layer=40, n_embd=2048, crystal_layer_default=24 (= round(0.6·40)).
4. **Thinking-mode bug fixed (critical).** Qwen4 is a reasoning model; without
   `reasoning_effort: "none"` it burns the token budget on `reasoning_content`
   and returns empty content (that was the "60% baseline" era). Harness always
   sends `reasoning_effort="none"` + fixed seed, temp 0.2.
5. **Cool, verified machinery:**
   - `rudder/learners/spsa.py` — SPSA on the dense reward (`--reward dense`, default;
     apply ±delta vector → logprob → gradient step, norm-capped; `--log` for
     per-iteration JSONL).
   - `rudder/learners/jepa.py` — n-gram-hash → MLP → boundary predictor, REINFORCE,
     `--device cuda` (GPU-aware).
   - `rudder/learners/collect.py` + `rudder/learners/surrogate.py` — harvest (task, boundary,
     reward) samples; fit a local reward surrogate (built, not yet trained).
   - `rudder/learners/pretrain.py` — BYOL-style encoder pretrain, local on the Quadro
     (runs; collapses on 15 tasks — demo only).
   - `rudder/backends/llama_cpp_http.py` — matches the live server API exactly.
   - `rudder/core/store.py` — SQLite store + tensors, dedupe, utility.
   - `bench/` — runner/sweep/validate/report; sweeps emit per-task matrices.
   - `scripts/run_treatment.py` — the treatment arm: apply boundary,
     5-seed suite, stock-vs-treatment delta table (**used for the +12.0pt result**; supports `--boundaries <json>` for per-task retrieval).
   - `scripts/record_exp.py` + `results/experiments.jsonl` + `results/INDEX.md`
     — the experiment notebook.
6. Control host now has CUDA torch on the Quadro (torch 2.16.0+cu132; PyTorch
   CUDA 13.x still supports Turing sm_75 — only Maxwell/Pascal/Volta dropped),
   so `rudder/learners/jepa.py --device cuda` trains on the GPU.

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
  Continuations capped at 992 tokens (raised from 480 in the graph sprint:
  `FIGTREE_LOGPROB_MAX_OUTPUTS` 512→1024; cap-only rebuild passed the
  same-seed identity gate: per_task.csv rows bit-identical at seed 730608542).
- **Boundary is global server state**: one active cvec per server context.
  Treat → apply, sweep, clear. (The bench client's `insight_ids` chat fields are
  bookkeeping only; steering comes from the applied boundary.)
- **Sparse reward is degenerate** (zero gradient on all-fail tasks). Always
  use the dense logprob reward for SPSA. `rudder/learners/jepa.py` still uses sparse —
  moving it to dense is pending work.
- **Reward construction (three stacked bugs, all fixed — do not regress):**
  1. The logprob endpoint must tokenize with `parse_special=true` (ChatML markers
     as special tokens; false makes 18-token prompts into 42 subword tokens).
  2. No trailing `\n` after the `<|im_start|>assistant` marker (costs the correct
     first token ~30 nats).
  3. The continuation must be the **fenced** gold (`"```c\n" + gold + "\n```"`),
     not the bare code — the model emits the fence.
  `rudder/learners/spsa.py`'s `chat_prompt_for` / `gold_continuation` encode all three.
- **Reward shaping**: mean per-token logprob is swamped by certain tokens;
  `--reward-shape worst` (worst 10%) is what produced the working boundaries.
  `--shape min` is sharper but noisier.
- **Joint reward cancels across tasks**: a single boundary trained on the mean
  over heterogeneous tasks sacrifices some (observed: hard05 d=−0.05 while
  hard14 d=+1.58). Train **per-task boundaries** (one `--train-ids <one id>`
  SPSA run each). Keep rank-32 (`--rank 32`): full-dim SPSA crawls
  (~1/√2048 gradient alignment) and mean-reward full-dim gets norm ≈ 0.01 in 40
  iters vs per-task rank-32 ≈ 1.1–1.9.
- **NCMOE changes numerics**: `-ncmoe` (MoE layers on CPU) 16→12 gave +60%
  generation speed but shifted borderline-task results (baseline 70.7%→66.7%).
  Any CPU↔GPU placement change → redo baselines. Final config: NCMOE=12.
- **Seed variance is real**: several tasks flip per seed. Always 5-seed
  sweeps and same-seed comparisons; single-seed numbers are anecdotes.
- `rudder/learners/trainer.py` is **stale** (predates the live client API — its
  `register_insight`/`props` calls don't exist in `client.py`). The active
  learner paths are `rudder/learners/spsa.py` and `rudder/learners/jepa.py`. Don't wire docs
  or scripts to `trainer.py` without first syncing it to the client.
- Repo files: patches live in `rudder_server/patch/`; the patched source tree and
  builds are **outside this repo** (see `rudder_server/HANDOFF.local.md`).

## Next sprint (in order)

0. **B+C in progress (server multi-tenancy)**: v3 = per-sequence steering
   (masked cvec add, opt-in `steer` flag on completion/chat/logprob, marks on
   slot start/release; `rudder_server/patch/patch_perslot_cvec.py` +
   `patch_version: 3`). Client v3 landed (steer sessions, `isolation_gate` in
   the contract, auto-steer treatments). Build pipeline: checkout → scp the
   three patch scripts → run patch_cvec → patch_logprob_task →
   patch_perslot_cvec → **scp server-insight.h AFTER the checkout** → build
   -j2. Once the binary builds: restart with `--parallel 2` (B), run identity
   + isolation gates, re-baseline sweep. Only then resume item 1.

1. **Per-layer ownership in joint chains** (`--layer-owns id:layer,...`):
   each member task's gradient only updates the slices of the layers it owns —
   the fix for the hard11 dilution (M1/M2: hard09 dominates the shared
   gradient). Implemented (`7a92295`) with 7/7 offline tests. **Verified,
   first pass**: `joint-chain-owned` (hard09 owns 24, hard11 owns 36,
   uniform weights lr 1.0, gold-only worst, 200 iters, rank 32) trained;
   **mean-best froze at iter 16** (norm 0.22) — hard09's slice kept improving
   (−3.04→~−2.9) while hard11's slice went flat (~−3.25→−3.3): its logprob
   signal at layer 36 is near zero (solo hard11 at layer 24 reaches −2.7).
   Two hypotheses: (a) layer misassignment — hard11's signal lives at 24
   (its solo layer); (b) evaluation coupling — ownership decouples updates
   but not evaluations (each task's reward is read on the full chain).
   Focus on this artifact in flight (`focus-joint-owned-{hard09,hard11}`).
   Next: retrain swapped `hard09→36, hard11→24` with per-task best saves
   (selection flaw fixed in `c5f2a15`). Success = sweep protocol hard11
   1/5→5/5 with hard09 ≥4/5, zero holdout damage. If the swap also fails,
   test evaluation coupling with staged/alternating slice training.
   **Swap-run verdict (v3 server, 200 iters complete):** per-task bests
   hard09 −2.84 / hard11 −3.0855 (best-ever joint hard11, still short of
   solo −2.7); late iters oversteer. HYBRID chain (hard11.slice24 +
   hard09.slice36, norm 1.02) swept globally: suite 66.7→73.3 (+6.7),
   hard09 0/5→4/5 (bar MET), hard11 1/5→3/5 (bar 5/5 FAIL; best-ever
   chain result, M2 was 2/5), holdout hard02 −1 (first collateral since
   M2). Layer-owns decomposes + recombines with partial strength.
   **IN FLIGHT:** staged refinement (`--freeze hard09`) — hard11's slice
   re-trains on the hybrid init while hard09's slice holds; hard09 reward
   logged = evaluation-coupling measurement.
   **First-pass verdict (focus, 12 seeds, base 900000):** owned artifact
   (hard09→24, hard11→36) gave hard09 0/12→1/12 and hard11 **7/12→5/12
   (harm)**; noise floor [0,0,0,0,0] (re-verified zero, measured under
   concurrent 2nd-slot agentic load — numerics unaffected by contention).
   Ownership with hard11@36 FAILS: its slice signal is ~zero there (flat
   training reward) and mildly hurts. Swapped retrain IN FLIGHT
   (`joint-chain-owned-swap`, hard09→36, hard11→24).
2. **Context-dependent task suite + context distillation** (agreed order;
   design in `docs/DESIGN.md` §1): teacher = with-context logprobs vs student
   = bare prompt + vector, zero server changes; worst-10% shaping; behavioral
   arms required (KL alone overfits — comp02 gold-only precedent).
3. **Adapter feasibility probe** (`docs/DESIGN.md` §2): hour-one MoE+quant
   load test on the furnace tree, license source, speed/VRAM, scale-0 gate.
   Kill cheaply if the MoE/IQ3_XXS conversion fails. Policy adopted: base
   frozen, overlay artifacts allowed (wording updated repo-wide).
4. **Second backend** (proves the SteeringBackend split): an HF/transformers
   backend (local) — same contract, own identity gate; enabler for adapter
   training, distillation on small models, and the surrogate
   (`rudder/learners/collect.py`+`surrogate.py`, then point SPSA gradient
   estimates at it, recalibrate every K iters).
5. **Context-conditional predictor** — the 2026 steering literature (SVF,
   FineSteer) says static vectors misalign out of context; `rudder/learners/jepa.py`
   is the scaffold. Dense-reward it and train on the Quadro. Per the JEPA
   discussion: distract the target — predict SPSA-found (task → boundary)
   embedding pairs, not the utility scalar.
6. **hard05 / hard14 on hard15**: re-try with the contrastive recipe that
   worked on comp02 (200 iters, worst-shape, `--bad-dir` = own baseline
   events), possibly single-layer.
7. **Reputation/hygiene**: separate-`rudder-server` repo at the first stable
   protocol tag (parked; PROTOCOL.md v3 sketches per-slot steering, insight
   admission lists, conditional artifacts).
8. **Projector op (abliteration)** — DEMOTED to future-proofing
   (`docs/DESIGN.md` §3); no server patch until a policy-gated task set
   exists. Optional cross-check whenever convenient: patched-no-insight vs
   stock at the benchmark level (should be bit-identical by construction;
   zero-cvec == baseline already shown).

## Repo layout (quick map)

- `rudder/` — the library (v0.2.0, MIT):
  - `rudder/backends/` — `SteeringBackend` contract (steer+score+identity
    gate) + `llama_cpp_http.py` reference implementation (patch_version
    handshake).
  - `rudder/core/` — methodology-blind substrate: `insight.py` (artifact +
    config fingerprint), `store.py`, `graph.py`, `pool.py`.
  - `rudder/learners/` — plugin methodologies: `spsa.py` (dense/contrast,
    ranks, `--task-weights`, multi-layer), `jepa.py`, `collect.py`+
    `surrogate.py`, `pretrain.py`, `trainer.py` (stale — do not wire).
- `rudder_server/` — the llama.cpp overlay package: `patch/` recipes +
  canonical diffs + `STATUS.md`, `PROTOCOL.md` (v2), `scripts/` (launcher).
- `bench/` — runner/sweep/validate/reports. `data/tasks/` — hard15.jsonl +
  composite.jsonl; `data/graphs/composite-spec.json`.
- `scripts/` — `run_treatment.py` (+`--layers`), `run_graph.py`,
  `focus_test.py` (+`--layers`), `pool_cli.py`, `record_exp.py`.
- `results/experiments.jsonl` + `results/INDEX.md` — the committed experiment
  notebook; `results/runs/` — raw runs (gitignored).
- Docs: `README`, `ARCHITECTURE`, `THEORY`, `DATA`, `RESULTS`, `DEMO`,
  `ATTRIBUTION`, this file.

## Operational details

See `rudder_server/HANDOFF.local.md` (gitignored) for endpoints, paths, and the exact
server launch/rebuild commands. Never commit those details.
