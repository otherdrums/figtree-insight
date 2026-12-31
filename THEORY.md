# Theory

## Problem

A frozen, code-capable LLM solves C tasks, but sometimes needs multiple turns,
tokens, and retries. We want the *system* to get faster at similar tasks over
time **without training model weights**. All learning must live outside the
model, in artifacts we control and can inspect.

## Core mechanism: the residual boundary

A transformer's forward pass processes a residual stream: at every layer,
`h_L ← h_L + f_L(h_L, ...)`. Instead of adding more *text* context (which costs
prompt tokens and relies on the model parsing and obeying prose), we add a
small learned **boundary vector** directly to the residual stream at one chosen
layer:

```
h_L ← h_L + v          (v ∈ R^n_embd, injected at the "crystal" layer L)
```

This is exactly what llama.cpp's **control-vector** machinery
(`llama_adapter_cvec`) implements; the **rudder-server** overlay exposes it
per-layer over HTTP (protocol v2). The learned artifact is one vector of
`n_embd = 2048` floats per insight — about 8 KB — compared to hundreds of
tokens of textual guidance.

What injection is and isn't:

- **Direct steering:** the boundary changes the internal state the later layers
  (and, in this MoE model, the router) consume. It is not a learned memory bank
  and not a weight edit.
- **Frozen consumer:** language, formatting, and execution all stay inside the
  frozen model. The boundary only nudges conditions — the model still has to do
  the work, which is precisely what makes the pass/fail signal meaningful.
- **Non-destructive gate:** a zero boundary must reproduce baseline exactly.
  Verified: zero-vector apply is bit-identical to clear and to stock.

## Why a single "crystal" layer at ~0.6·n_layer

Following the boundary-work practice recorded in mathdb
(`docs/boundary_residual.md`, AGPL — referenced, not copied), injection works
best **after commitment but before formatting**: too early and the signal is
rewritten by the bulk of the network; too late and it cannot meaningfully
change the trajectory. The rule of thumb is ~60% depth; for Qwen4-35B-A3B
(n_layer = 40) that is layer **24**, and it is configurable via the API.

This is an empirical heuristic, not a theorem. We verify it the only way that
counts: does injecting at the chosen layer change the model's likelihood of the
correct continuation, measured causally? Both halves now have answers on this
config: a non-zero vector at layer 24 *steers* logits (verified early), and
strictly local vectors **learned at layer 24 steer *well*** — hard09 flipped
0/12→12/12 paired, and the per-task set took the 5-seed sweep from 66.7% to
78.7% (+12.0pt) with every seed improving.

## Why teacher-forced logprob is the right dense reward

The objective of a boundary is: **the frozen model's likelihood of the correct
continuation improves when the boundary is injected.** Formally,

```
L(θ) = − log P_gold(answer | prompt, h_L += b_θ(prompt))
```

Only the external predictor parameters (`θ` — or the SPSA-searched vector) are
updated; the frozen model supplies the forward pass and the reward.

- **Sparse pass/fail is degenerate.** A sampled completion either passes or
  fails, and almost every boundary perturbation leaves that unchanged — all-zero
  reward, all-zero gradient. Empirically confirmed early on.
- **Teacher-forced logprob is smooth.** The model computes
  `Σ logsoftmax_logits[v_t]` over the gold continuation tokens. Logits vary
  smoothly with the boundary, so every perturbation yields a scalar, comparable
  reward — exactly what SPSA needs.
- **Consumer-defined.** The objective is the downstream consumer's logprob
  under the *same* injection used at test time: apply → measure → score. No
  proxy targets (cosine distance to some captured state is a proxy, not the goal).

The server implementation (`/insights/logprob`) decodes prompt+continuation in
one teacher-forced pass and returns the summed continuation logprob plus
`n_scored`; the harness reports per-token means so different-length golds are
comparable. Sanity anchors: " Paris" ≫ " London" for "The capital of France is".

## Multi-turn distillation into shortcut insights

A first-class goal, not an afterthought: if a task is only solved after a
repair loop (turn 1 fails → feedback → turn 2 succeeds), the *speedup* claim
depends on compressing that trajectory.

- **Record** every trajectory: turns, feedback, tokens, wall time, failure
  modes, pivotal turn.
- **Credit assignment:** the pivotal later turn contains the correction. The
  *shortcut* objective trains the boundary from the **original prompt** to make
  the accepted solution likely up front — `L_shortcut = −log P_gold(· | original
  prompt, boundary)`.
- **Promotion:** a shortcut candidate is promoted only on heldout improvement
  (fewer turns/tokens *without* hurting pass rate), linked to its source
  trajectory via a `shortcut_for` edge.

Note the discipline this imposes on reporting: a repair loop that reaches 100%
in 2 turns is a **multi-turn** result. It is *not* a residual-insight gain and
must never be presented as one. The residual-insight claim is strictly:
single-turn stock vs single-turn with-boundary, same seeds, same binary.

## Insight store as a simple energy model

The store computes, for each insight, a scalar quality estimate:

```
utility = (successes / uses) + 0.1 · mean_steps_saved
```

Think of it as a crude, hand-built energy function over the insight graph:
useful cues get low "energy" (high utility), unverified ones stay as
candidates, near-duplicates merge. Honest scope: this is a heuristic scorebook,
not a learned energy model — but it is the right scaffold: disjoint from the
frozen model, auditable, and it gives retrieval a principled ranking signal.

## Measurement discipline

- **Single-turn stock vs single-turn insight** under identical conditions is
  *the* comparison. Same task file, same prompts, same seeds, same binary, same
  sampling params (`reasoning_effort="none"`, temperature 0.2, fixed seed).
- Multi-seed averaging: several tasks sit near the decision boundary and flip
  with the seed — single-seed numbers are anecdotes.
- Report pass rate, tokens-to-solution, turns, wall time, and failure modes —
  a lift claim only counts when stated with the full table.
- Quantization sensitivity: we measure on the deployed Q3_XXS build — numerics
  differ from fp16, so all numbers are tied to the exact server binary (the FA
  kernel change altered numerics and invalidated earlier baselines; see
  `RESULTS.md`).

## Limits / open questions

- **Single vector capacity:** 2048 scalars at one layer may be too little for
  complex corrections. Multi-layer chains work with the same machinery — the
  measured law so far: joint chains trained as ONE objective don't cancel
  (the balanced 24+36 chain matched per-task +12.0pt globally, zero
  collateral), naive summed vectors do (hard11 5/5→1/5) — but the joint
  objective allocates capacity unevenly and the weak member trades its own
  leg. Per-layer *ownership* in the joint objective is the open knob.
- **Causal gain is task/model dependent:** promotion must be gated by heldout
  logprob/benchmark deltas, not training-set rewards.
- **Composition:** multiple insights interfere; joint training fixes
  cancellation while naive summation crosstalks — composition is measured per
  task, never assumed.
- **Generalization:** the transfer record is blunt: on unseen composites only
  single-layer, from-scratch, own-failure contrast crossed (comp02 3/12);
  static vectors and cross-task failure records transfer ~nothing. Same-task
  vectors + fresh local failure harvest + methods/outcomes are the pool
  currency.
- **Global apply:** one active boundary per server context means batch
  treatment comparisons run serially (apply → sweep → clear).
- **Attribution/licensing:** mathdb is AGPL-3.0-or-later; we reference ideas
  and keep our code/experiments separate (see `ATTRIBUTION.md`).

## Originality note

The residual-boundary injection mechanism (llama.cpp control vectors) and the
through-model logprob training signal are prior art we adapt from the mathdb
work. The specific framing contributed here is the **trajectory-to-shortcut
distillation loop** for code tasks: learn an external boundary from multi-turn
repair traces so the frozen model solves similar tasks in fewer turns, with
promotion gated only on heldout measurement. See `ATTRIBUTION.md` for the full
crediting and what remains borrowed vs. original.
