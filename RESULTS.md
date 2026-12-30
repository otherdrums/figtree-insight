# Results

## Environment (authoritative)

- Frozen model: Qwen4-35B-A3B, Q3_XXS, served by the patched furnace fork
  (Radeon VII). Weights never modified.
- **Server binary:** the *final* build with the `q8_0-q5_0` FlashAttention
  vector kernel compiled in (`GGML_CUDA_FA_QUANTS` includes `q8_0-q5_0`; launch
  with `-ctk q8_0 -ctv q5_0`, `--no-mtp`). This numerics change is why earlier
  numbers are superseded (below).
- Harness: `bench/cli.py` — model writes C, compiled with
  `gcc -Wall -Wextra -Werror -O2 -pipe`, graded on hidden stdin/stdout tests.
  `reasoning_effort="none"` (critical: Qwen4 would otherwise burn the token
  budget on `reasoning_content` and return empty content), temperature 0.2,
  fixed seed per run, single turn (`--max-turns 1`).

## Authoritative stock baseline (hard15, 5 seeds, single turn)

Seeds: 730608542, 710864062, 859516007, 242281076, 988695348.
Raw data: `results/runs/baseline-hard15-t1-5seed/` (gitignored).

| seed | pass rate |
|---:|---:|
| 730608542 | 73.3% (11/15) |
| 710864062 | 73.3% (11/15) |
| 859516007 | 66.7% (10/15) |
| 242281076 | 66.7% (10/15) |
| 988695348 | 73.3% (11/15) |
| **mean** | **70.7%** |

Per-task pass/fail matrix (P = pass, F = fail):

| task | s1 | s2 | s3 | s4 | s5 | passes | failures |
|---|---|---|---|---:|---:|---|
| hard01_ring_buffer | P | P | P | P | P | 5/5 | — |
| hard02_csv_field | P | P | F | F | P | 3/5 | wrong_output ×2 |
| hard03_rle | P | P | P | P | P | 5/5 | — |
| hard04_brackets | P | P | P | P | P | 5/5 | — |
| hard05_parse_int | F | F | F | F | F | 0/5 | wrong_output ×5 |
| hard06_word_freq | P | P | P | P | P | 5/5 | — |
| hard07_transpose | P | P | P | P | P | 5/5 | — |
| hard08_rle_decode | P | P | P | P | P | 5/5 | — |
| hard09_dedupe_sorted | F | F | F | F | P | 1/5 | compile_error ×4 |
| hard10_palindrome_words | P | P | P | P | P | 5/5 | — |
| hard11_lru2 | P | P | F | F | F | 2/5 | compile_error ×3, wrong_output ×1 |
| hard12_baseconv | F | P | P | P | P | 4/5 | wrong_output ×1 |
| hard13_uniq_c | P | P | P | P | P | 5/5 | — |
| hard14_eval_rpn | F | F | F | F | F | 0/5 | compile_error ×5 |
| hard15_longest_word | P | F | P | P | F | 3/5 | compile_error ×2 |

**Training targets (stable failures):** `hard05_parse_int`, `hard14_eval_rpn`,
`hard09_dedupe_sorted`, `hard11_lru2`. Near-boundary seed-flippers
(`hard02`, `hard12`, `hard15`) stay held out as generalization probes.

## Residual injection + dense reward (verified on the live server)

- **Zero-vector boundary == baseline**, bit-identical under greedy — the
  non-destructive gate passed (apply-zero and clear both verified).
- **Non-zero boundary steers the model:** a random vector at layer 24 moved the
  next-token logprob from −1.564 to −5.040 and changed the greedy token.
- **`/insights/logprob`** (teacher-forced, summed logsoftmax over continuation
  tokens): `" Paris"` ≈ −1.09 vs `" London"` ≈ −6.91 for
  `"The capital of France is"`; `n_scored` matches the token count exactly.
- **Dense reward enables smooth SPSA** (`insight/learn.py --reward dense`) on
  the gold-solution logprob. The earlier sparse pass/fail reward was degenerate
  (zero gradient).

## Treatment vs stock — ⏳ NOT YET RUN

The headline experiment — a learned boundary applied via `/insights/apply`,
5-seed single-turn sweep under **identical** conditions (same binary, seeds,
prompts, temperature) compared against the table above — **has not been
completed**. The runner (`scripts/run_treatment.py`) applies the boundary,
runs the same seeds, and emits a stock-vs-treatment delta table when it is
used. Boundary training (dense SPSA) is in progress. No insight gain is
claimed until that comparison lands and is recorded here.

## Superseded results (kept for the record only)

> These numbers are retained for history. **Do not cite them as current.** Each
> is invalidated for a specific reason below.

### seed=42 numbers (73.3% t1 / 100% t4)

**Superseded.** Measured on the *pre-rebuild* server binary, whose FlashAttention
fell back to f16 K/V conversion (the `q8_0-q5_0` vector kernel was not compiled
in) — different numerics. After the kernel fix, all baselines were redone as the
5-seed sweep above. The "100% t4" value is additionally a multi-turn repair-loop
result, not a single-turn insight result.

### hard10 60% → 80% → 90% table (text-hint era)

**Superseded.** The "60% baseline" was an artifact of the thinking-mode bug: the
harness had not yet forced `reasoning_effort="none"`, so the model burned its
token budget on `reasoning_content` and returned empty content (hence the
compile-error-heavy failures). The observed deltas came from pumping textual
hints through *more* context and from repair turns — they do not measure
residual insights. The sample summaries remain in
`results/sample-*/` for reproducibility of that era.

### "+20pt / +26.7pt" deltas

**Superseded — mislabeled.** These were multi-turn **repair-loop** differences
(t1 → t4 with feedback), never residual-insight gains. The comparison that
matters is stock single-turn vs insight single-turn under identical conditions;
multi-turn repair is a different capability and must not be conflated.

## Verified deliverables so far

1. Crystal-layer residual boundary injection into a frozen model works
   (llama.cpp control vectors, layer 24/40).
2. Insight API: `/insights/{capabilities,register,apply,clear,logprob}`.
3. Dense teaching signal for boundary training (teacher-forced gold logprob).
4. Authoritative 5-seed stock baseline: **70.7%** on hard15 single-turn.
5. Learners (SPSA dense, JEPA predictor) + client + store + harness, all
   running against the live server.
