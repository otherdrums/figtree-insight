# Theory

## Problem
A frozen code-capable LLM can solve C tasks, but may require many turns, tokens, and retries. We want the *system* to get faster at similar tasks over time **without updating model weights**.

## Core mechanism: residual insight channel

A frozen transformer represents context as residual-stream activations. Instead of adding more text context (which costs prompt tokens and relies on in-context interpretation), we predict a small **boundary/residual insight vector** and inject it into the model's forward pass at a chosen **crystal layer**.

- **Text context:** flexible but verbose; consumes context window; model must parse/reason from tokens.
- **Residual insight:** compact (one or few vectors of `n_embd`); injected directly into internal state; can steer computation before formatting.
- **MoE routing:** selects experts inside the frozen model; not a learned external memory. Insight injection is orthogonal: it changes the residual state that experts see.

The external JEPA learns to predict *which residual state* helps the frozen model produce correct C continuations. Language and execution remain inside the frozen model.

## Why through-model NLL is the right objective

Cosine similarity to a captured residual is a proxy, not the goal. A boundary is useful only if the frozen model's likelihood of the correct continuation improves when the boundary is injected.

Therefore training uses **through-model NLL/CE**:

`L = -log P_gold(answer | prompt, inject(boundary_theta(prompt)))`

The frozen model provides the forward pass and loss signal; gradients/update apply only to the external JEPA/head parameters (`theta`). This makes the objective *consumer-defined*: the boundary is good if the frozen consumer can use it.

Teacher-forced gold logprob is used for stable measurement; autoregressive generation is used for end-to-end task success.

## Crystal-layer injection and suffix replay

Following the mathdb/LARQL-style finding recorded in mathdb `docs/boundary_residual.md`:

- Capture/use a boundary around a "crystal layer" (rule of thumb: ~60% depth, after commitment, before formatting).
- **Suffix replay** prepends the boundary row at the crystal layer and continues the prompt from there (with position/mask adjustment). This was far better than naive all-layer injection in mathdb measurements.
- **Correctness conditions:** valid RoPE/position ids for the boundary slot; prompt shifted; attention mask includes boundary; inject at/after crystal layer only; norm matched.

Known risk (must be measured, not assumed): mathdb's oracle boundary test on GSM8K showed that even a correct-solution boundary did not reliably help, and real per-token K/V replay was exact while compressed boundary replay was not. This means the channel is promising but compression/consumption is the hard part. We therefore gate on causal logprob/benchmark deltas and keep K/V-prefix control measurements.

## FigTree-style graph as external residual memory

Insights are stored as graph nodes (Figment-like records) with tensors:

- **Node types:** `insight` (boundary), `trajectory` (full solve trace), `task/concept` tags.
- **Edges:** `derived_from`, `supports_task`, `shortcut_for`, `near_duplicate_of`, `promoted_from`.
- **Dedupe:** near-duplicate boundaries (cosine threshold + same model/layer/tags) are merged to prevent store bloat.
- **Utility:** updated from real use (success/failure, steps saved). Retrieval ranks by relevance + utility.
- **Selective replay:** only top-k relevant, high-utility insights are injected.

This gives an external memory that grows by *useful residual cues*, not by model weight edits.

## Self-improvement loop (no weight updates)

1. Frozen model attempts C task (possibly multi-turn).
2. Compile/tests score result; trajectory is logged.
3. Successful trajectories (especially multi-turn) become training data.
4. JEPA/head trains to predict boundaries that increase gold/accepted continuation likelihood.
5. Promoted insights are registered in the graph.
6. Future attempts retrieve/inject them.

The frozen model stays fixed; only the external predictor and graph change.

## Learning from multi-turn / looped solutions (shortcut distillation)

A key requirement: if a solution is found only after many turns/loops, the system should learn *how* so next time is faster.

### Trajectory
Record ordered turns: prompt prefix, response, tool/test feedback, token counts, wall time, insight IDs, success/failure, pivotal markers.

### Credit assignment
- **Trajectory objective:** use pivotal late-turn continuations (the fix/synthesis) as targets conditioned on earlier prefixes.
- **Shortcut objective (primary speed objective):** train a boundary from the *original prompt* to make the accepted short solution likely. This compresses the long search into an upfront cue.

### Promotion
Distill a shortcut insight, then evaluate on heldout similar tasks. Promote only if it reduces turns/loops/tokens/time without hurting pass rate. Link with `shortcut_for` edge to source trajectories.

### Why this can speed up future solves
The boundary can encode the "correction/synthesis" that the model originally discovered only after feedback. Injecting it up front moves probability mass toward the successful path earlier, reducing retries.

## Measurement

We measure both quality and efficiency:

- completion/pass rate (compile+tests)
- tokens-to-solution (in/out/total, mean/median)
- turns/loops/model-calls to solution
- wall-clock (total/model/compile-test)
- success-only token/time
- failure modes
- insight-use rate and delta vs baseline

A result counts as improvement only when reported with this full table.

## Limits / open questions

- **Compression vs replay:** single boundary may be too lossy; multi-row or K/V-prefix may be needed (mathdb evidence).
- **Causal gain is model/task dependent:** oracle/logprob tests must gate promotion.
- **Composition:** multiple insights may interfere; start with top-1/top-k small.
- **Multi-layer injection:** more expressive but riskier/harder to train.
- **Quantization sensitivity:** Qwen4-35B IQ3_XXS may respond differently than fp16; measure on target.
- **Generalization:** shortcut insight may overfit a task family; use heldout tasks and dedupe/utility.
- **Attribution/licensing:** mathdb is AGPL-3.0-or-later; avoid verbatim code copying.

## Originality note

The trajectory-to-shortcut distilled residual cue for faster future solves is an original contribution of this project. The residual injection and through-model loss training signal are adapted from mathdb prior art (see `ATTRIBUTION.md`).
