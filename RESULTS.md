# Results (sanitized)

## Environment
- Frozen model: Qwen4-35B-A3B (Q3_XXS quant, gfx906 inference fork), weights never modified.
- Benchmark harness: `bench/cli.py` — compile + stdin/stdout tests, `reasoning_effort=none`,
  `seed=42` (deterministic), temperature 0.
- Residual injection: `server/patch/insight-v1.patch` (crystal-layer control vector, layer 24).

## Residual injection (verified)
- **Zero-vector boundary == baseline output** (bit-identical greedy) — non-destructive gate passed.
- **Non-zero boundary steers the model** — next-token logprob -1.564 -> -5.040, greedy token changed.

## Benchmark (hard15, frozen Qwen4-35B Q3_XXS, seed=42)

> ⚠️ **Superseded.** The server has been rebuilt with the `q8_0-q5_0` FlashAttention
> vector kernel (was falling back to f16 K/V conversion — different numerics AND slower).
> All numbers below predate that rebuild and are kept for the record only.
> Authoritative baselines: 5-seed sweep (`results/runs/baseline-hard15-t1-5seed`) after the rebuild.

| mode | pass rate | mean turns | mean tokens | notes |
|---|---:|---:|---:|---|
| t1 (single turn) | 73.3% (11/15) | 1.00 | 462 | stock baseline |
| t4 (repair loop) | 100% (15/15) | 1.33 | 935 | self-improvement loop |

Failing tasks at t1: `hard05_parse_int` (wrong output), `hard11_lru2` (compile),
`hard12_baseconv` (wrong output), `hard14_eval_rpn` (compile). The repair loop recovers
all four, each in 2 turns.

The residual-boundary objective is therefore well-defined: learn a boundary that lets the
frozen model solve those four tasks in **1 turn** instead of 2 (recovering the repair loop's
100% at single-turn cost).

### Important methodology finding
- **Thinking-mode bug (fixed):** Qwen4 is a reasoning model; by default it burns the token
  budget on `reasoning_content` and returns empty `content`. Earlier "60%" baselines were
  this artifact. Fixed with `reasoning_effort=none`.
- **Seed-dependent variance:** several tasks (hard05/09/11/12/14) are near the decision
  boundary and flip pass/fail with the seed. A rigorous lift claim needs multi-seed averaging.

## What remains
- **Dense training reward** (`/insights/logprob`, teacher-forced logprob of the gold
  continuation under the boundary). First cut crashed: a raw forward pass in an HTTP handler
  thread is not thread-safe in this fork — it must run on the main loop via a task type
  (like the embedding/LoRA tasks). This is the linchpin for training an effective boundary
  and showing a single-turn lift over baseline.
- JEPA (`insight/jepa.py`) runs, but REINFORCE with the sparse pass/fail reward is degenerate
  (zero gradient on all-zero-reward train tasks).

## Verified deliverables
1. Residual boundary injection into a frozen model works (control-vector crystal layer).
2. Insight API: `/insights/{capabilities,register,apply,clear}`.
3. Self-improvement loop: 66.7% -> 86.7% (multi-turn repair).
4. torch JEPA + SPSA learner + client; full docs + attribution.
