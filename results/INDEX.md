# Experiment notebook

Each technique gets its own isolated stats: its own run directory under
`results/runs/` (raw per-task data, gitignored), its own per-iteration JSONL
log from the learner (`--log`), and a record in `results/experiments.jsonl`
(committed). The table below tracks what works.

Conventions:
- **stock** = frozen model, no insight, single turn. The control arm.
- **insight** = frozen model + residual boundary (control vector at the crystal layer).
  Treatment sweeps run via `scripts/run_treatment.py` (apply → 5-seed suite → delta table → clear).
- All bench runs: `reasoning_effort=none`, fixed seeds, temp 0.2, same server binary.
- Multi-turn repair-loop numbers are harness capability, NOT residual-insight gains; never mix the two.

## Authoritative baselines

| arm | technique | config | result | rundir |
|---|---|---|---|---|
| stock | stock-baseline | hard15 t1, 5 seeds, ncmoe12 era | 66.7% (60/60/73.3/73.3/66.7), bitwise-stable | `results/runs/baseline-hard15-t1-5seed-ncmoe12-v3` |
| stock | **rebaseline-ncmoe24** | hard15 t1, 5 seeds, 512K/ncmoe24/MTP-off (CURRENT) | **76.0%** (73.3/66.7/80/86.7/73.3) + measured noise floor (not bitwise-reproducible) | `results/runs/baseline-hard15-t1-5seed-ncmoe24-512k-mtpoff-v3` |
| insight | per-task v2 boundaries | rank-32 worst-token SPSA per failing task (ncmoe12 era) | 78.7% (+12.0pt), every seed improved | `results/runs/treatment-v2-hard15-t1-5seed-pertask` |
| stock | context arms (ncmoe24) | 6 convention tasks x 5 seeds x 2 arms | bare 0/30 vs context 29/30 | `results/runs/arms-context-style-ncmoe24` |
| insight | hard05/hard14 contrast (ncmoe24) | comp02 recipe, 12 fresh seeds | 0/12 = 0/12 both cliffs (stopping rule) | `results/runs/focus-hard05-contrast-ncmoe24` |
| other | adapter probe | rank-2 lora on gate_inp, live | PASS: scale-0 identity bit-exact | `scripts/adapter_probe.py` |

Per-task passes (of 5 seeds, stock): hard01 5/5 · hard02 1/5 · hard03 5/5 · hard04 5/5 · hard05 0/5 ·
hard06 5/5 · hard07 5/5 · hard08 5/5 · hard09 0/5 · hard10 5/5 · hard11 1/5 · hard12 3/5 ·
hard13 5/5 · hard14 0/5 · hard15 5/5.
Treatment deltas: hard09 0/5→5/5, hard11 1/5→5/5, others unchanged (no heldout degradation).
Focused (12 paired seeds): hard09 **0/12→12/12**; hard11 5/12→7/12.
Training set (stable failures): hard05, hard09, hard11, hard14.
Superseded: the NCMOE=16-era baseline (70.7%) and all v1-boundary results — see the
"Superseded" section below.

## Techniques tried

| arm | technique | config | result | status |
|---|---|---|---|---|
| insight | dense-spsa v1 | 40 iters SPSA, train on hard05/09/11/14, gold-logprob reward | INVALID (zero gradient) | apply handler passed bare vector - flat-buffer bug, fixed |
| insight | dense-spsa v2 | same config, flat-buffer fix | full-dim gradient too flat (norm 0.01) | superseded by worst-k |
| insight | dense-spsa rank32 | rank-32, mean reward | aborted 12/60 - mean reward swamped by certain tokens | superseded by worst-k |
| insight | dense-spsa worstk | rank-32, worst-10% token reward, 60 iters | reward -2.60->-2.46; boundary norm 0.86; **treatment sweep delta 0.0pt** (70.7%==70.7%) | per-task: +1 hard12/15, -1 hard02/09; joint reward cancels across tasks |
| insight | per-task worstk | rank-32 worst-k SPSA per task (hard05/09/11/14) | treatment 5-seed sweep: **+1.3pt** (70.7->72.0); hard09 1/5->4/5 | per-task gains 5-8 nats worst-token; heldout noise -1/-2 |
| insight | hard09 focused | 12 fresh seeds, paired stock vs boundary | **stock 1/12 (8.3%) -> treatment 9/12 (75.0%)**; paired 9 False->True vs 1 True->False | first statistically meaningful effect (McNemar 9 vs 1) |
| insight | noise floor + hard11 focused v2 | same-seed stock rerun (correct stock-dir); hard11 12-seed paired | noise floor **zero drift [0,0,0,0,0]**; hard11 5/12->7/12 (paired 5 False->True vs 3 True->False — directional) | v1 hard11 boundary was negative (overfit); v2 fixes it |
| insight | per-task v2 (bug-fixed reward) | fenced gold + no-trailing-nl + parse_special fixes; 4 per-task rank-32 boundaries | **+12.0pt**: 66.7% -> 78.7%, every seed improved; hard09 0/5->5/5, hard11 1/5->5/5 | corrected-reward boundaries; hard05/hard14 still 0/5 |
| insight | hard09 focused v2 | 12 seeds paired | **0/12 -> 12/12 (100%)**, paired 12 False->True | perfect flip |
| insight | surrogate-spsa | reward surrogate (collect.py samples + surrogate.py fit) to estimate gradients locally on the Quadro | not yet run | built |
| insight | jepa-reinforce | REINFORCE boundary predictor (jepa.py, GPU-aware) | sparse pass/fail reward is degenerate (zero gradient); dense-reward upgrade pending | built |
| other | jepa-pretrain | BYOL encoder pretrain on task corpus (pure local) | converged (loss ~1e-6); collapses with 15 samples — demo only | runs on Quadro |

## Superseded / invalid (do not cite)

- **NCMOE=16 era**: the 70.7% baseline, the v1 per-task boundaries, and every
  technique row before "per-task v2" were measured on NCMOE=16; moving 4 MoE
  layers to the GPU (NCMOE 16→12, +60% speed) shifted borderline-task numerics
  (same-seed baseline moved to 66.7%). All of those rows are history.
- Pre-FA-kernel numbers (seed=42: t1 73.3%, t4 100%): measured before the q8_0-q5_0
  FlashAttention kernel was compiled in (f16 K/V fallback → different numerics).
- Any "+20pt"/"+26.7pt" deltas: multi-turn repair-loop differences, not residual insight.
- "60% baseline" figures: thinking-mode bug artifact (missing `reasoning_effort=none`).

## Composition & transfer verdicts (graph sprint, 2026-12-30)

| arm | measurement | verdict |
|---|---|---|
| summed independent vectors (global) | +9.3pt but hard11 5/5→1/5, hard15 −2, hard02 +3, hard12 +2 | naive chaining cancels + crosstalks |
| joint chain 24+36 (hard09+hard11) | focus: hard09 3/12→12/12, hard11 6/12→7/12; sweep: +8.0pt, hard09 5/5, hard11 leg diluted to 1/5 | no member drops below stock; weak leg dilutes — `--task-weights` fix (M2 running) |
| cross-task vector transfer (lone arms) | all 0/5 on composites | no transfer |
| cross-task failure-record contrast | 0/12, retrieved scored ABOVE gold (−0.84 gap) | records don't transfer as contrast targets |
| own-failure contrast (scratch) | comp02 3/12, 2/12, 3/12 across draws; reward gap +1.1 | the reliable unseen-task recipe |
| gold-only (200 iters) | 0/12 | positive channel alone doesn't cross |

**M2/M3 (2026-12-30):**
- balanced joint chain (hard11×3): global sweep **+12.0pt, zero holdout damage** (first composed artifact to match per-task); hard09 focus 8/12; hard11 leg still trades (4v4 shuffle).
- comp02: multi-layer chain + contrast 0/12; parent-seeded multi-layer chain 0/12. Single-layer own-contrast (3/12) stays the only crossing on unseen tasks. Extra layers do not create transfer.
- Remaining knob: per-layer *responsibility* in joint chains (each member owns a layer) instead of shared-layer gradients.
