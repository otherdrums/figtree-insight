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

0. **B+C SHIPPED (2026-12-31, supersedes the mask design)**: protocol v3 =
   **steering-window exclusion (gatekeeper)** — `apply` marks a steering
   session; requests without `"steer": true` wait (20 ms poll) until `clear`;
   120 s stale auto-release; opt-in on /completion, /v1/chat/completions,
   /insights/logprob. Zero graph changes (the per-seq mask segfaulted in the
   graph measurement pass; parked as v4 in PROTOCOL.md). Gates PASS on live
   box: handshake v3, identity (bit-identical), isolation (exclusion proof:
   unsteered blocks during a session, == baseline after). Client v3:
   steer sessions, isolation_gate, auto-steer treatments. Re-baseline at the
   time was 66.7% EXACT (v3 + parallel 2 changed nothing numerically).
   Patch pipeline: checkout → scp patch_cvec/patch_logprob_task/
   patch_perslot_cvec → run in that order → **scp server-insight.h AFTER the
   checkout** → build. NOTE the per-seq mask design lives in PROTOCOL.md v4.
   **CURRENT SERVER CONFIG (user's agents, science resumed 2026-12-31):**
   512K ctx, PARALLEL=2, NCMOE=24, MTP off, FA on, KV q8_0/q5_0,
   `-b 2048 -ub 1024`. **NEW AUTHORITATIVE BASELINE 76.0%** (73.3/66.7/80/86.7/
   73.3; supersedes 74.7% draft w/ 1 server_error and the 66.7% ncmoe12-era
   baseline). **NOISE FLOOR MEASURED**: same seed re-run flips 4/14 borderline
   tasks (this config is NOT bitwise-stable run-to-run; ncmoe12 era was
   [0,0,0,0,0]). Suspect CPU-MoE numerics (24 layers off-GPU) + -b/-ub.
   Consequence: per-task deltas must beat a multi-task flip floor; use the
   stable ncmoe12/256K config in science windows for fine claims. Client
   resilience: bench runner now retries 5xx/timeout/conn (600s timeout,
   --gap arg); server_error can never enter a record without a repair
   (events splice + scripts/reaggregate.py).

1. **Per-layer ownership in joint chains** (`--layer-owns id:layer,...`) —
   **CLOSED (2026-12-31, verdict in notebook `sprint1-verdict`).**
   `--layer-owns` is implemented (`7a92295`, 7 tests), `--freeze` staged
   refinement exists, per-task bests are saved, and the live verification ran
   end-to-end on the v3 server. **Mechanism verified with partial strength**:
   the slice-composed hybrid (hard11.slice24 + hard09.slice36, per-task bests)
   swept hard09 0/5→4/5 and hard11 1/5→**3/5 — the best-ever joint-chain
   hard11** (M2 was 2/5), at +6.7pt suite with one holdout tick (hard02 −1).
   **The head-to-head bar FAILED**: no configuration reached hard11 5/5 +
   hard09 ≥4/5 + zero holdout damage. Staged refinement (logprob-wise −3.09→
   −3.02) overfit its single-reading candidate and deployed worse; evaluation
   coupling measured MILD (frozen hard09 held −2.79 during hard11
   refinement). Hard facts: hard11's solo-5/5 does not transfer into composed
   chains; M2 balanced remains the suite-first artifact (+12.0pt, zero
   collateral). Caveat logged: slice-composition breaks the rank-32 subspace
   (--init projection distorts; use slice-direct composition or rank 0).
   Ranked by purpose: M2 = suite headroom; owned-hybrid = hard11 focus.
   **First-pass verdict (focus, 12 seeds, base 900000):** owned artifact
   (hard09→24, hard11→36) gave hard09 0/12→1/12 and hard11 **7/12→5/12
   (harm)**; noise floor [0,0,0,0,0] (re-verified zero, measured under
   concurrent 2nd-slot agentic load — numerics unaffected by contention).
   Ownership with hard11@36 FAILS: its slice signal is ~zero there (flat
   training reward) and mildly hurts. Swapped retrain IN FLIGHT
   (`joint-chain-owned-swap`, hard09→36, hard11→24).
2. **Context-dependent task suite + context distillation** (design in
   `docs/DESIGN.md` §1) — **IN PROGRESS, pieces shipped**: `data/tasks/
   context_style.jsonl` (6 behavior-context tasks: hex/ERR/uppercase/
   precision/ANS/pipe conventions; golds compile -Werror + pass offline);
   `rudder/learners/distill.py` (phase 1 `--collect-teacher` archives
   with-context per-token logprobs — DONE live: results/runs/
   teacher-context-style.jsonl, logprobs −19..−62; phase 2 SPSA on worst-10%
   of (student−teacher) gaps, bare prompt) + 4/4 offline tests
   (`tests/test_distill.py`); `Task.context` field + `run_task(system_extra=)`
   keep train/eval prompts aligned (context in system, verbatim). RESULTS on
   the NCMOE=24/512K config: **arms — bare 0/30 vs context 29/30** (only
   miss ctx_ans_max/730608542 that run; five conventions 5/5 vs 0/5) — the
   context carries essentially all behavior; teacher re-collected 6/6
   (`teacher-context-style-ncmoe24.jsonl`). **CLOSED (2026-12-31) with an
   honest negative**: distill SPSA trained hex (-4.47→-4.09, norm 0.62) and
   ans (-3.47→-3.16, norm 0.59) gap-rewards, but the 4-arm acceptance test
   was 2/2 NEGATIVE — vector-only 0/5 on both tasks (bare 0/5, context 5/5,
   vector+context 5/5). Verdict: worst-10% logprob-gap shaping is too weak to
   move output conventions behaviorally at this norm; context-in-system is
   the only working convention channel (worlds apart from the skill-task
   SPSA channel, M2 +12pt). Follow-ups if revisited: behavioral
   (completion-based) reward, layer sweep for the convention site, stronger
   norms.

3. **Adapter feasibility probe** (`docs/DESIGN.md` §2) — **DONE (2026-12-31),
   VERDICT: PATH WORKS, gate passed.** Hour-one probe: hand-crafted rank-2
   adapter (scripts/make_probe_lora.py + adapter_probe.py) on the live box;
   scale-0 identity gate TRUE (bit-identical to no-lora server, reversible),
   nonzero scales act, ~0.97x speed at rank 2. **Fork quirks recorded**: lora
   auto-applied at scale 1.0 on load; POST /lora-adapters = [{id, scale}];
   target families: gate_inp valid, shexp/down + packed prism attn reject
   shape validation, 3D routed experts not LoRA-addressable. No licensed
   community adapter exists for this base -> adapters must be authored or
   trained (small-model HF track); the full adapter pool + per-task routing
   (DESIGN §2) is still future work, but the make-or-break gate passed.
4. **Second backend** (proves the SteeringBackend split) — **SHIPPED
   (2026-12-31)**: `rudder/backends/hf.py` (HFLocalBackend, implementation
   #2 of the contract; torch 2.16 + transformers 5.27, local CPU) + 10/10
   offline tests incl. a drop-in proof (distill reward runs unmodified
   against it; zero residual reproduces the teacher exactly). Pulled ahead
   of item 3 because the adapter probe needs the furnace tree on synapse-2
   while it serves tenants. Enabler for adapter training, distillation on
   small models, and the surrogate (`rudder/learners/collect.py`+
   `surrogate.py`, then point SPSA gradient estimates at it, recalibrate
   every K iters).
5. **Context-conditional predictor** (SVF/FineSteer: static vectors misalign
   out of context; `rudder/learners/jepa.py` is the scaffold; pairs mode
   CUDA-validated on the Quadro). **STATUS (2027-01-01): data-starved on the
   current config.** Harvest round 1 rejected both candidates: hard11 vector
   1/5 vs bare 3/5 (harmful), hard12 4/5 = 4/5 (failure relocated, not
   removed - noise-floor borderline). The only non-cliff headroom tasks on
   ncmoe24 live inside the flip zone, so no working pairs exist to learn
   from. Resumes when a stable-config science window (ncmoe12/256K) yields
   hard09-class crossings, or the task pool grows.
6. **hard05 / hard14 on hard15** — **DONE (2027-01-01): NEGATIVE x2, closing
   rule set.** comp02's contrast recipe (own-fail contrast, 200 iters, rs32,
   lr3) replayed on the current config: hard05 contrast −2.0→−1.0, hard14
   −2.1→−1.7 — then 12 fresh paired seeds: **0/12 = 0/12 on BOTH tasks.**
   The comp02 crossing was a COMPOSITE effect (synergy of known skills), not
   a cliff-climbing effect. These two individual-skill cliffs have now
   resisted every family (M2 suite, owned chains, hybrids, contrast) across
   3 server eras — no further SPSA variants. Next lever class if revisited:
   task-specific LoRA adapters (adapter path now validated) or
   instruction-space interventions.
7. **Reputation/hygiene**: separate-`rudder-server` repo at the first stable
   protocol tag (parked; PROTOCOL.md v3 sketches per-slot steering, insight
   admission lists, conditional artifacts).
8. **Projector op (abliteration)** — DEMOTED to future-proofing
   (`docs/DESIGN.md` §3); no server patch until a policy-gated task set
   exists. Optional cross-check whenever convenient: patched-no-insight vs
   stock at the benchmark level (should be bit-identical by construction;
   zero-cvec == baseline already shown).
9. **ALL-LAYER STEERING with per-layer thresholds (current direction,
   2027-01-01, user-set) — DONE, negative on random directions**:
   (a) Qwen4 39L sensitivity map (`results/runs/layer-sensitivity-qwen4_summary.json`):
   thresholds differ by layer+channel. Fact 18/39 cross (hot early 1-7,9,10;
   deep 23-30,32-39 inert, max_delta<0.06@norm2). Instruction 33/39 cross
   (very hot 1-8 max_delta 5-15; only 23,24,28,35,37,39 inert). Early layers
   hyper-sensitive to BOTH; instruction footprint wider.
   (b) Spread probe (uniform random, per-slice 0.5, clean): l24 noise (2->1,3->4);
   l_anchors(3) mild (2->1,3->2); l_early(10) severe (2->0,3->1); l_even(19)
   catastrophic (2->0,3->0, compile_errors); l_all(39) catastrophic (2->0,3->0).
   Spread is high-leverage; uniform spread overdrives early layers.
   (c) Calibrated schedules (threshold-scaled random dirs, seed 911) evaluated:
   instruction s0.5/s1.0 on context_style = 0/30, 0/30 (no lift; s1.0 adds
   compile errors). fact s0.5 on hard probe = 20/25 -> 0/25 (catastrophic,
   all compile_error incl. stable controls). s1.0 skipped.
   FINDING: isolated per-layer thresholds DO NOT COMPOSE for joint application
   (combined perturbation overdrives even at half isolated threshold). The map
   is a sensitivity profile / per-layer magnitude budget signal, but direction
   is the missing piece — threshold-calibrated random direction is inert at
   jointly-safe magnitudes and destructive at isolated-threshold magnitudes.
   NEXT LEVER: combine per-layer magnitude budget with a LEARNED direction
   (per-layer SPSA/distill/adapter), not random dirs; or constrain joint
   total norm to the safe regime (<~1.0) while allocating by sensitivity.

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
