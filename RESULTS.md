# Results

All numbers: frozen Qwen4-35B-A3B Q3_XXS, Radeon VII, single turn, `reasoning_effort=none`,
fixed seeds, temp 0.2, run on the final server binary (q8_0-q5_0 FlashAttention kernel,
NCMOE=12, insight overlay v2 with the corrected reward path).

## Authoritative comparison (identical conditions: same binary, same seeds)

**Stock vs per-task residual boundaries (v2, bug-fixed reward)** — 5-seed sweep on hard15:

| arm | mean pass | per-seed |
|---|---:|---|
| stock | **66.7%** | 60.0 / 60.0 / 73.3 / 73.3 / 66.7 |
| treatment | **78.7%** | 73.3 / 73.3 / 80.0 / 86.7 / 80.0 |
| **delta** | **+12.0pt** | every seed improved |

Per-task (passes of 5 seeds):
- hard09_dedupe_sorted: 0/5 -> **5/5**
- hard11_lru2: 1/5 -> **5/5**
- hard05_parse_int, hard14_eval_rpn: 0/5 -> 0/5 (unfixed — failure cliff unreached)
- all other tasks: unchanged (no heldout degradation)

## Focused significance tests (paired, 12 fresh seeds each)
- **hard09:** stock 0/12 -> treatment **12/12 (100%)**; all 12 pairs fail->pass.
- **hard11:** stock 5/12 -> treatment **7/12**; paired 5 fail->pass vs 3 pass->fail (directional, not
  decisive at n=12; the 5-seed sweep showed 1/5 -> 5/5 on its seeds).

## Measurement noise
- Same-seed stock re-run on this config reproduces the baseline exactly (per-seed drift = 0).
- Earlier config (NCMOE=16) had a noise band of +/-1 task per seed.

## How the boundaries were trained
- Per task: rank-32 SPSA, 60 iterations, worst-10%-token teacher-forced logprob reward on
  the fenced gold continuation under the exact chat-template prompt
  (`parse_special=true`, no trailing newline after the assistant marker).
- Frozen base weights, overlay-only learning; the boundary is a control vector added at layer 24
  (0.6 x 40) only at generation time, retrieved per task.

## Superseded (do not cite)
- NCMOE=16 baseline 70.7% and every result trained/measured on that config: superseded
  after moving 4 MoE layers from CPU to GPU (NCMOE 16->12, +60% generation speed) which
  shifted borderline-task numerics.
- All boundaries trained before the reward-path bug fixes (unfenced gold continuation,
  trailing newline after the assistant marker, `parse_special=false`) — v1 technique rows
  in `results/INDEX.md`.
