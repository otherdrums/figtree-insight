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

## Authoritative baselines (final binary, q8_0-q5_0 FA kernel)

| arm | technique | config | result | rundir |
|---|---|---|---|---|
| stock | stock-baseline | hard15 t1, 5 seeds | **70.7%** (73.3/73.3/66.7/66.7/73.3) | `results/runs/baseline-hard15-t1-5seed` |

Per-task passes (of 5 seeds): hard01 5/5 · hard02 3/5 · hard03 5/5 · hard04 5/5 · hard05 0/5 ·
hard06 5/5 · hard07 5/5 · hard08 5/5 · hard09 1/5 · hard10 5/5 · hard11 2/5 · hard12 4/5 ·
hard13 5/5 · hard14 0/5 · hard15 3/5.
Training set (stable failures): hard05, hard09, hard11, hard14.

## Techniques tried

| arm | technique | config | result | status |
|---|---|---|---|---|
| insight | dense-spsa v1 | 40 iters SPSA, train on hard05/09/11/14, gold-logprob reward | INVALID (zero gradient) | apply handler passed bare vector - flat-buffer bug, fixed |
| insight | dense-spsa v2 | same config, flat-buffer fix | full-dim gradient too flat (norm 0.01) | superseded by worst-k |
| insight | dense-spsa rank32 | rank-32, mean reward | aborted 12/60 - mean reward swamped by certain tokens | superseded by worst-k |
| insight | dense-spsa worstk | rank-32, worst-10% token reward, 60 iters | reward -2.60->-2.46; boundary norm 0.86; **treatment sweep delta 0.0pt** (70.7%==70.7%) | per-task: +1 hard12/15, -1 hard02/09; joint reward cancels across tasks |
| insight | per-task worstk | rank-32 worst-k SPSA per task (hard05/09/11/14) | treatment 5-seed sweep: **+1.3pt** (70.7->72.0); hard09 1/5->4/5 | per-task gains 5-8 nats worst-token; heldout noise -1/-2 |
| insight | hard09 focused | 12 fresh seeds, paired stock vs boundary | **stock 1/12 (8.3%) -> treatment 9/12 (75.0%)**; paired 9 False->True vs 1 True->False | first statistically meaningful effect (McNemar 9 vs 1) |
| insight | noise floor + hard11 focused | same-seed stock rerun; hard11 12-seed paired | ncmoe12 baseline reproduces EXACTLY (0 drift); hard11 focused running | v1 hard11 boundary negative; v2 shows 1/5->5/5 in sweep |
| insight | per-task v2 (bug-fixed reward) | fenced gold + no-trailing-nl + parse_special fixes; 4 per-task rank-32 boundaries | **+12.0pt**: 66.7% -> 78.7%, every seed improved; hard09 0/5->5/5, hard11 1/5->5/5 | corrected-reward boundaries; hard05/hard14 still 0/5 |
| insight | hard09 focused v2 | 12 seeds paired | **0/12 -> 12/12 (100%)**, paired 12 False->True | perfect flip |
| insight | surrogate-spsa | reward surrogate (collect.py samples + surrogate.py fit) to estimate gradients locally on the Quadro | not yet run | built |
| insight | jepa-reinforce | REINFORCE boundary predictor (jepa.py, GPU-aware) | sparse pass/fail reward is degenerate (zero gradient); dense-reward upgrade pending | built |
| other | jepa-pretrain | BYOL encoder pretrain on task corpus (pure local) | converged (loss ~1e-6); collapses with 15 samples — demo only | runs on Quadro |

## Superseded / invalid (do not cite)

- Pre-FA-kernel numbers (seed=42: t1 73.3%, t4 100%): measured before the q8_0-q5_0
  FlashAttention kernel was compiled in (f16 K/V fallback → different numerics).
- Any "+20pt"/"+26.7pt" deltas: multi-turn repair-loop differences, not residual insight.
- "60% baseline" figures: thinking-mode bug artifact (missing `reasoning_effort=none`).
