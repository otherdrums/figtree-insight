# Architecture

## Overview

```
              control host (Quadro T1000, 4GB)               inference server (Radeon VII / gfx906, ROCm/HIP)
┌──────────────────────────────────────────────┐    HTTP    ┌───────────────────────────────────────────────┐
│ bench harness (bench/cli.py, sweep.py)       │───────────▶│ llama-server (sixvolts furnace fork 6546e4a)  │
│  • C tasks -> /v1/chat/completions           │            │  + rudder-server overlay (insight-v2.diff)  │
│  • gcc -Wall -Wextra -Werror -O2, hidden     │◀───────────│  • frozen Qwen4-35B-A3B Q3_XXS GGUF            │
│    stdin/stdout tests, failure modes         │            │  • /insights/capabilities                     │
│  • events.jsonl + JSON/MD/CSV summaries      │            │  • /insights/register | apply | clear         │
│                                              │            │  • /insights/logprob (teacher-forced reward)  │
│ insight store (rudder/core/store.py + graph.py)      │  logprob   │  • control-vector injection h_L += v, layer 24 │
│  • SQLite: insights, trajectories, turns,        │◀─ reward ──│    (llama_adapter_cvec; weights never change) │
│    edges, metrics + tensors/ *.npy               │            └───────────────────────────────────────────────┘
│  • graph: compose_of edges, composite nodes,     │
│    chained deltas, utility propagation           │
│  • composition policies (sum/norm/gs/delta)      │
│                                              │
│ learners (all on the control host)           │
│  • SPSA (rudder/learners/spsa.py): gradient-free    │
│    hill-climbing on the dense logprob reward │
│  • predictor (rudder/learners/jepa.py): n-gram hash  │
│    -> small MLP -> boundary vector           │
│  • reward surrogate (collect.py+surrogate.py)│
│  • BYOL pretrain (pretrain.py, local)        │
└──────────────────────────────────────────────┘
```

## Components

### 1) Frozen inference server

- Base: `sixvolts/llamacpp-gfx906-furnace` @ `6546e4a` (`gfx906-perf` branch), built for Radeon VII.
- Overlay: the **rudder-server** package in this repo (`rudder_server/`), whose
  canonical combined patch (`rudder_server/patch/insight-v2.diff` = control-vector
  endpoints + logprob task, protocol v2, `patch_version: 2`) is applied to a
  **separate build tree**; the base fork checkout is never modified. Binary name:
  `llama-server` built from the patched tree.
- **No model weight mutation.** The frozen GGUF is read-only; all learned state
  lives in the boundary vector + insight store on the control host.

#### Insight API (live, verified)

All endpoints are additive; the stock chat/completion API is unchanged.

- `GET /insights/capabilities` →
  `{ok, patch, patch_version: 2, supports: ["register","apply","apply-multi","clear","logprob"], n_layer, n_embd, crystal_layer_default, insights_registered}`.
  The reference client (`rudder/backends/llama_cpp_http.py`) enforces the
  `patch_version` handshake: a legacy v1 overlay that doesn't report the field
  is refused up front.
  Measured on the target model: `n_layer=40`, `n_embd=2048`, `crystal_layer_default=24` (`round(0.6·40)`).
- `POST /insights/register` `{insight_id, layer?, vector_b64}` → `{ok, insight_id, dim}`.
  Stores a named boundary vector (base64 float32, dim must be `n_embd`).
- `POST /insights/apply` `{insight_id}` or `{vector_b64, layer}` → `{ok, layer, n_embd, n_layer}`.
  Activates the boundary server-wide via `llama_set_adapter_cvec(ctx, vec, n_embd, n_embd, layer, layer)`.
  `apply-multi` takes a flat multi-layer buffer (+ layer list) for one joint chain.
- `POST /insights/clear` `{}` → `{ok}`. Restores pure baseline (nullptr cvec).
- `POST /insights/logprob` `{pairs: [{prompt, continuation}, ...]}` →
  `{logprobs: [{index, logprob, n_scored, per_token}, ...]}`. Teacher-forced: decodes
  prompt+continuation in one pass, sums logsoftmax over the continuation tokens
  under the **currently applied boundary**. Continuations are capped at 992 tokens
  (raised from 480 in the graph sprint: composite-task golds exceeded 480).

Verified behavior: zero boundary == baseline **bit-identical** (both apply-zero and clear);
`" Paris"` scores ≈ −1.09 vs `" London"` ≈ −6.91 for prompt `"The capital of France is"`;
`n_scored` equals the continuation token count exactly.

**Operational note:** the control vector is *global* state on the server context —
one active intervention at a time (a single vector, or one joint multi-layer
chain). Treatment runs apply the boundary, run plain chat requests, then clear.
(The bench client may attach `insight_ids` to chat requests for bookkeeping;
the actual steering comes from the applied boundary.)

### 2) Injection mechanism (implemented)

- **llama.cpp control vectors** (`llama_adapter_cvec`): each layer L has a
  residual tensor, `h_L ← h_L + v_L`, added via `ggml_add` in the graph build.
- The overlay exposes this per-layer machinery with a **single boundary vector
  at the crystal layer** (default 24, ~60% depth). The apply endpoint builds the
  flat `n_embd · n_layer` buffer with the vector placed at the target layer and
  zeros elsewhere.
- **Zero-vector == baseline** is the required non-destructive gate (verified).
- Earlier designs (embedding-prefix rows; mixed embd+token batches) were rejected —
  see `rudder_server/patch/STATUS.md` for why.

### 3) Insight store (control host)

- SQLite (schema in `rudder/schemas/schema.sql`) + one `.npy` tensor per insight.
- Tables: `insights` (kind: `boundary|composite|shortcut|kv_prefix`; status:
  `active|candidate|rejected|retired`; utility/stats), `trajectories`, `turns`,
  `edges` (`shortcut_for|derived_from|supports_task|near_duplicate_of|promoted_from|
  compose_of`), `metrics`.
- Dedupe: cosine threshold against stored tensors (`find_near_duplicates`).
- Retrieval: top-k by utility score (simple v0.1; embedding-based retrieval planned).

### 3.5) Insight graph / composition (implemented — `rudder/core/graph.py`)

Single-task boundaries are leaves. An unseen task maps to a **tree path** of
stored boundaries, composed into one vector client-side — the server, its
binary, and its numerics are untouched (the composed vector rides the exact
same single-vector apply endpoint). The graph:

- **Nodes**: `boundary` (per-task trained) and `composite` (chained) insights.
- **Edges**: `compose_of`, weight = composition coefficient; **utility
  propagation** credits every constituent in a path for each outcome of its
  composite (`GraphStore.record_outcome`).
- **Retrieval** (`GraphSpec.resolve`): explicit `compose_of` edges for known
  composite tasks + a skill-tag fallback (`skills` map) for tasks the graph
  never saw.
- **Composition policies** (`compose`, chosen per node):
  - `sum` — naive chain;
  - `norm` — sum rescaled to the mean constituent norm (stays inside the
    magnitude regime the leaves were validated at);
  - `gs` — Gram-Schmidt chain: each later leaf has its in-span component with
    earlier leaves removed before summing (fights geometric cancellation);
  - `delta` — **chained refinement**: SPSA residual trained *on top of* the
    applied sum (`rudder/learners/spsa.py --base`), i.e. the composite node is learned
    conditioned on its constituents, like a shortcut insight refining its
    parent task's context.
  - `joint` (**verified 2026-12-30**) — the composition that survives:
    ONE boundary spanning several layers (`rudder/learners/spsa.py --layers 24,36`), trained
    by a single SPSA objective over ALL member tasks at once. Trained as a
    unit, layers cannot fight: hard09 3/12→**12/12** paired while hard11 held
    its individual level (6/12→7/12) — vs the summed-independent-vectors
    artifact which annihilated hard11 to 1/5. M2/M3 finish: balancing the joint
    objective (`--task-weights hard11:3`) made that **same chain applied
    GLOBALLY match the per-task record +12.0pt (78.7%) with ZERO holdout
    damage** — the first composed artifact to equal per-task. What it did not
    fix: the joint objective allocates capacity unevenly, so hard11's own leg
    still trades away (sweep seeds 1/5 vs its per-task boundary 5/5). The
    remaining knob is per-layer *ownership* (each member task's gradient only
    updates the layer slices it owns). Server-side: one `vectors`-list
    `apply-multi` (`llama_adapter_cvec` over the layer span); zero-chain ==
    cleared bit-identically (gate applied at every rebuild).
- The **no-cancellation question** is measured empirically per task:
  `pass(chain)` vs `max(pass(constituents alone))` — see
  `scripts/run_graph.py`, which runs each arm as a 5-seed sweep under
  identical conditions and emits `cancellation.json`.
- Composite evaluation suite: `data/tasks/composite.jsonl` (chained-skill
  tasks unseen in any training run) + `data/graphs/composite-spec.json`.

### 3.6) Insight pool / P2P exchange (implemented — `rudder/core/pool.py`)

For agent swarms: harvesting sites exchange negative knowledge through
**mailboxes** of bundles (export/import/sync; `scripts/pool_cli.py`). Design
follows directly from the graph-v2 measurement:

- **Currency is locked to the data (matched-seed transfer facts).** Static
  *vectors* transfer ~nothing (0/12), and *cross-task* failure records
  transfer ~nothing either — a record retrieved as a contrast target scored
  ABOVE gold (−0.84 gap). The only mechanism that crossed an unseen composite
  cliff was **single-layer, from-scratch, own-failure contrast** (comp02,
  3/12 across draws). So the pool's currency is: **same-task vectors**
  (task_id match — the +12.0pt case), **per-site fresh failure harvest**, and
  **methods/outcomes**; cross-site records don't transfer as contrast targets
  and aren't shipped as such. Bundles ship `failures.jsonl` +
  `insights.jsonl` (vectors attached) + `edges.jsonl`.
- **Provenance and trust**: every record carries `site_id`, `source`, `seed`;
  import is content-addressed (failure ids = crc32 of task|response) and
  idempotent; insights update only by newer `updated_at`; edges dedupe by
  (src, dst, type). The local promotion rule is unchanged: nothing becomes
  `active` just because a peer shipped it — utility accrues locally.
- **Crosstalk discipline — measured, not assumed**: the global-sum run
  (`treatment-hard15-globalsum-norm`) showed crosstalk is NOT low: summing
  the four boundaries and applying globally scored +9.3pt (vs +12.0 per-task)
  but canceled hard11's own gain (5/5→1/5) and moved unrelated tasks both
  ways (hard02 +3, hard12 +2, hard15 −2). Apply discipline is therefore a
  correctness rule: each site applies boundaries only in apply→run→clear
  transactions against its own server (the global-cvec race is documented in
  `rudder_server/patch/STATUS.md`); pooled vectors are consumed as
  initialization/contrast input, never as blind global injection. The
  transfer data adds a second rule: cross-site *records* don't transfer as
  contrast targets either — the safe shared currency is per-site, freshly
  harvested failures.
- **Composition beats summation.** The cancellation the global-sum run exposed
  is fixed by training a *joint* multi-layer chain as ONE objective rather
  than summing independent vectors: the balanced chain (`--task-weights
  hard11:3`) matched the per-task record (+12.0pt) applied globally, with zero
  collateral. Summing stays a policy, not a default.

### 4) Learners (control host; all on the Quadro GPU where torch is involved)

- **SPSA** (`rudder/learners/spsa.py`): gradient-free two-point estimation on the dense
  reward = mean per-token teacher-forced gold-solution logprob
  (`/insights/logprob`). Smooth in the boundary → real gradient signal, unlike
  the earlier sparse pass/fail reward (zero gradient on all-fail tasks).
  Per-iteration: apply `θ±δd`, score, step `θ += lr·(r₊−r₋)/(2δ)·d`, norm-capped.
  Logs per-iteration stats with `--log` (for `results/experiments.jsonl` tracking).
  - `--base path[:coeff],...`: chained-refinement mode — SPSA trains a residual
    *delta* on top of an always-applied base composition (`insight = base + delta`).
  - `--bad-dir` + `--bad-seeds`: **contrastive reward** — shaped(gold logprob)
    minus the shaped logprob of the model's own failing response recorded from a
    stock run, so the boundary learns to suppress its actual failure mode rather
    than only pull toward gold.
  - `--init`: resume SPSA from a previously trained vector (projected into the
    subspace when `--rank` is used).
- **Reward collector + surrogate** (`rudder/learners/collect.py`, `rudder/learners/surrogate.py`):
  sample `(task, boundary) → per-token logprob` pairs from the server when it is
  idle, then fit a small MLP regressor that predicts the reward locally. Lets
  SPSA estimate gradients without hammering the inference box; the server is
  still the ground truth for occasional recalibration. **Built, not yet trained.**
- **Predictor** (`rudder/learners/jepa.py`): character n-gram (1–4) hashing → 8192-dim
  sparse features → small MLP (`8192→256→256→2048`) → L2-normalized boundary
  scaled by a learned scalar. Trains via REINFORCE-style updates against the
  frozen model over HTTP, on the Quadro GPU (torch 2.16.0+cu132).
  *Still on the sparse pass/fail reward (degenerate); moving to dense is next.*
- **Encoder pretrain** (`rudder/learners/pretrain.py`): BYOL-style warm start — a
  context encoder learns to predict the latent of an EMA target encoder on
  `(prompt, gold_solution)` pairs, entirely local (no server). Runs on the
  Quadro GPU; with only 15 tasks the representation collapses (loss → ~1e-6),
  so treat it as a mechanical demo until the corpus grows.

Boundary training is the **headline measurement**: per-task rank-32 worst-token
SPSA boundaries take the 5-seed single-turn sweep from 66.7% to **78.7%
(+12.0pt, every seed improved)** under identical conditions — the recorded
treatment-vs-stock delta (see `results/INDEX.md`). The balanced joint chain
matches it globally with zero collateral; single-task hard05/hard14 still
don't cross the pass/fail cliff.

### 5) Pi extension (scaffold)

- TypeScript scaffold in `pi-extension/insights/`: retrieve/attach insight IDs,
  log turns/trajectories, export multi-turn successes. Not yet wired to the live
  server API; the Python `bench/` harness is the working path today.

### 6) Benchmark runner

- `bench/runner.py`: chat completion (system+task prompt, `reasoning_effort="none"`,
  temperature 0.2, fixed seed) → extract ```c block → compile in a temp dir
  (`gcc -Wall -Wextra -Werror -O2 -pipe`) → run hidden stdin/stdout tests.
  Up to `--max-turns` repair turns on failure (feedback injected as a follow-up
  user message). Records per-turn and per-task stats + failure mode
  (`compile_error`, `wrong_output`, `empty_response`, ...).
- `bench/report.py` → `events.jsonl`, `per_task.csv`, `summary.json`, `summary.md`.
- `bench/sweep.py` → multi-seed aggregation: `per_task_matrix.csv`, `aggregate.json/md`.
- `bench/validate.py` → verifies every gold solution compiles and passes its tests.

## Data flow

1. **Ingest** — curated C tasks with prompt + gold solution + hidden tests (`data/tasks/`).
2. **Baseline** — 5-seed single-turn sweep, no boundary. This is the reference
   every treatment claim is compared against (identical binary, seeds, prompts).
3. **Train** — SPSA (or the JEPA predictor) proposes a boundary; the server
   returns the teacher-forced gold logprob under it (`/insights/logprob`);
   only the external learner updates. Dense reward = mean per-token logprob.
   Optional accelerators: `collect.py` harvests (task, boundary, reward)
   samples and `surrogate.py` learns to predict the reward locally;
   `pretrain.py` warm-starts the encoder on the task corpus.
4. **Register/apply** — the candidate boundary is stored (SQLite + `.npy`);
   `/insights/register` + `/insights/apply` activate it server-side.
5. **Treat** — `scripts/run_treatment.py` applies the boundary, runs the same
   5-seed suite, and diffs stock vs treatment; `/insights/clear` restores
   baseline afterwards.
6. **Chain** — for an unseen task, `rudder/core/graph.py` resolves a path of stored
   boundaries and composes it (sum/norm/gs), trains a delta on top
   (`rudder/learners/spsa.py --base`), or trains one joint multi-layer chain
   (`rudder/learners/spsa.py --layers`/`--task-weights`);
   `scripts/run_graph.py` runs the arms and compares against the same-seed stock
   baseline; outcomes propagate utility along `compose_of` edges.
7. **Distill** (future) — multi-turn successes become shortcut-insight training
   data; promote only on heldout improvement.
8. **Re-benchmark / compare** — `bench.cli compare` side-by-side summaries;
   outcomes recorded via `scripts/record_exp.py` into `results/experiments.jsonl`
   and summarized in `results/INDEX.md`.

## Correctness conditions (injection)

- Inject only at the crystal layer (default 24), or at the explicit layer list
  of a jointly-trained chain (`--layers`); all other layers see the unmodified
  residual stream.
- Vector dim must equal `n_embd` (2048); layer `1..n_layer−1`; flat buffer places
  the vector at the target layer only (a bare `n_embd` buffer silently lands on layer 1).
- Zero vector → baseline behavior, bit-identical under greedy (verified); the
  identity gate (`SteeringBackend.identity_gate`) + the `patch_version`
  handshake are enforced by the reference client on every connect.
- No writes to model weights; no persistent KV mutation across unrelated requests.
- Patched server runs with `--no-mtp` (control-vector + MTP spec decode conflict).

## Observability

Every bench run records a `run_meta` (tasks, endpoint, model, mode, max-turns,
temperature, max-tokens, split, seed) in `summary.json`, plus per-turn events.
For reproducible claims, additionally record: base-fork commit + patch hash
(`/insights/capabilities`), model file hash, and the server launch flags —
the FA quant pair `-ctk q8_0 -ctv q5_0` must match `GGML_CUDA_FA_QUANTS` in the
build, otherwise numerics change (see `rudder_server/patch/STATUS.md`).
