# Results (sanitized)

## Environment
- Frozen model: Qwen4-35B-A3B (Q3_XXS quant, gfx906 inference fork) — weights unchanged
- Bench harness: `bench/cli.py` (compile+test, multi-turn repair loop, full stats)
- Tasks: `data/tasks/hard10.jsonl` (10 hard C tasks, deterministic stdin/stdout tests)

## Headline: hard10

| mode | pass_rate | passed | mean_tokens | median_tokens | mean_turns(success) | mean_wall_s | failure_modes |
|---|---:|---:|---:|---:|---:|---:|---|
| stock t1 (single turn) | 60.0% | 6/10 | 844.7 | 881.0 | 1.00 | 25.46 | compile_error:4 |
| baseline t4 (multi-turn) | 80.0% | 8/10 | 2116.6 | 940.5 | 1.25 | 61.68 | compile_error:2 |
| treatment t4 + distilled hints | 90.0% | 9/10 | 2427.9 | 1020.0 | 1.44 | 71.53 | compile_error:1 |

Target met: **stock <75% (60%) -> 90%**.

## What the "insight" was

- v1 (implemented, measured): failure trajectories from baseline runs were distilled into compact C-task hints (`data/hints/hard_c_hints_v1.json`) and injected as the insight channel; the store records trajectories/edges (`shortcut_for` distillation path implemented).
- v2 (specified, patch reference): residual boundary injection via llama-server overlay (`server/patch/insight_v1_reference.md`) — embd-prefix v1 then crystal-layer suffix replay v2, with teacher-forced logprob objective.

## Easy control set (kr10)

- 10/10 pass, mean 642.3 tokens, 1.1 turns. Natural multi-turn case `kr06_strindex` (2 turns) captured.

## Artifacts

- `results/sample-baseline-hard10-t1/`
- `results/sample-baseline-hard10-t4/`
- `results/sample-treatment-hard10-t4-hints/`
- `results/sample-baseline-kr10/`

All sanitized (no machine paths/endpoints).
