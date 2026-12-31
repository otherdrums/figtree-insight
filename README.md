# rudder

**rudder** (formerly figtree-insight) is a self-learning **residual-steering**
system for C programming tasks, shipped as two parts: the **rudder** Python
library (steering backend contract, insight store/graph/pool, learner plugins)
and **rudder-server** (the llama.cpp overlay package, protocol v2).

**Core idea:** a **frozen** Qwen4-35B-A3B (Q3_XXS quantized) runs on a Radeon VII
inference server (ROCm/HIP llama.cpp furnace fork). A small external
predictor/learner on a separate control host trains a **residual boundary** — a
per-layer control vector (llama.cpp `llama_adapter_cvec` machinery: residual
`h_L += v` at a chosen "crystal" layer, default layer 24 of 40, `n_embd` 2048) —
that is injected into the frozen model to improve its pass rate on C tasks and
reduce turns-to-solution. **Model weights are never modified**; all learning
lives in the external boundary and the insight store.

```
  control host (learner/predictor)                     inference server (frozen model)
┌──────────────────────────────────────┐   HTTP    ┌──────────────────────────────────────┐
│ bench harness (bench/cli.py)         │──────────▶│ llama-server (furnace fork + overlay)│
│  C tasks -> chat completions         │           │  frozen Qwen4-35B-A3B Q3_XXS GGUF    │
│  gcc -Wall -Wextra -Werror -O2       │◀──────────│  /v1/chat/completions                │
│  hidden stdin/stdout tests           │           │  /insights/{capabilities,register,  │
│                                      │           │   apply,clear,logprob}               │
│ learners                             │           │  control-vector injection:           │
│  SPSA (rudder/learners/spsa.py)             │ logprob ◀─│   h_L += v at layer 24               │
│  JEPA-ish predictor (rudder/learners/jepa.py)│  reward   └──────────────────────────────────────┘
│ insight store (SQLite + tensors)     │
└──────────────────────────────────────┘
```

## Status (verified vs. in progress)

| Piece | Status |
|---|---|
| Crystal-layer boundary injection (`/insights/{register,apply,clear}`) | ✅ verified — zero vector == baseline (bit-identical greedy); a random non-zero vector steers logits |
| Dense reward endpoint (`/insights/logprob`, teacher-forced logprob of a continuation under the applied boundary) | ✅ verified — per-token logprobs; anchors " Paris" ≈ −1.09 vs " London" ≈ −6.91 |
| Stock baseline (authoritative) | ✅ measured — 5-seed single-turn sweep on hard15: **mean 66.7%** (see `RESULTS.md`) |
| Dense-reward SPSA training (`rudder/learners/spsa.py --reward dense`) | ✅ works — rank-32 worst-token SPSA produced the boundaries used in the treatment result |
| **Treatment-vs-stock 5-seed single-turn comparison** | ✅ **DONE — +12.0pt** (66.7% → 78.7%, every seed improved; hard09 0/12 → 12/12 focused) |
| Joint multi-layer chains (`--layers 24,36`, server `apply-multi`) | ✅ **DONE — the balanced joint chain matched +12.0pt GLOBALLY with zero collateral** (first composed artifact to equal per-task): one chain, ONE SPSA objective over hard09+hard11 with `--task-weights hard11:3`. Naive summed vectors annihilated hard11 to 1/5. Open knob: the weak member (hard11) still trades its own leg — next up is per-layer ownership |
| Composition/transfer ablation (comp02, matched seeds) | ✅ **DONE — the transfer facts**: static vectors transfer ~nothing; cross-task failure records transfer ~nothing (retrieved scored ABOVE gold); the only crossing is **single-layer from-scratch own-failure contrast** (comp02 3/12) |
| P2P insight pool (`rudder/core/pool.py`, mailbox bundles, failure records + provenance) | ✅ built & verified — currency list locked to data: same-task vectors, per-site fresh failures, methods/outcomes |
| JEPA predictor (`rudder/learners/jepa.py`, n-gram hash → small MLP → boundary) | 🧱 built — GPU training works (Quadro); REINFORCE still on the sparse reward, dense upgrade is the obvious next sprint |
| Reward surrogate + collector (`rudder/learners/collect.py`, `rudder/learners/surrogate.py`) | 🧱 built — local gradient estimates so the inference box isn't hammered; not yet trained |
| BYOL encoder pretrain (`rudder/learners/pretrain.py`) | ✅ runs on the Quadro GPU — but with 15 tasks the representation collapses (loss → ~1e-6); needs more data, demo only |
| Treatment sweep runner (`scripts/run_treatment.py`) | ✅ used — per-task boundary retrieval, diffs vs stock, per-seed dirs |

Final numbers and the full per-technique trail: `RESULTS.md`, `results/INDEX.md`,
`results/experiments.jsonl`. Current-state resume: `HANDOFF.md`; patch-level
detail: `rudder_server/patch/STATUS.md`.

## What this repo contains

- `rudder_server/` — the **llama.cpp overlay package** (protocol v2, `patch_version: 2`):
  control-vector injection + logprob task + `apply-multi` chains. `patch/`
  holds the recipes and canonical combined patch (`insight-v2.diff`), plus
  `PROTOCOL.md`, `STATUS.md`, and the launcher `scripts/`. Keeps the base fork untouched.
- `rudder/` — the library (v0.2.0, MIT):
  - `rudder/backends/` — `SteeringBackend` contract (steer + score, identity
    gate) + `llama_cpp_http.py` reference client (patch_version handshake);
  - `rudder/core/` — `insight.py` (insight artifact + config fingerprint),
    `store.py` (SQLite + tensors), `graph.py` (composition), `pool.py`
    (P2P mailboxes);
  - `rudder/learners/` — plugin methodologies: `spsa.py` (dense/contrast,
    ranks, `--task-weights`, multi-layer), `jepa.py`, `collect.py` +
    `surrogate.py`, `pretrain.py`, `trainer.py` (stale — do not wire).
- `bench/` — C-task runner (compile + hidden tests), multi-seed sweep, validate,
  JSON/MD/CSV reports.
- `scripts/` — treatment sweep (`run_treatment.py`, supports `--layers`),
  graph arms (`run_graph.py`), focus tests (`focus_test.py`), pool CLI
  (`pool_cli.py`), experiment recorder (`record_exp.py`), env report.
- `pi-extension/` — Pi (pi.dev) extension scaffold for insight
  attach/trajectory logging (not yet wired to the live API).
- `data/` — task suites (`kr10`, `hard10`, `hard15`, `repair5`) and distilled text hints.
- `results/` — the experiment notebook (`INDEX.md` + `experiments.jsonl`),
  sample summaries, and raw run data (`results/runs/`, gitignored).
- Docs: `ARCHITECTURE.md`, `THEORY.md`, `DATA.md`, `RESULTS.md`, `DEMO.md`, `ATTRIBUTION.md`.

## Hardware split

| Role | Machine | What runs |
|---|---|---|
| Frozen inference | Inference server (Radeon VII, ROCm/HIP) | patched `llama-server` serving the frozen Qwen GGUF |
| Control / learning | Control host (Quadro T1000, 4GB, sm_75) | bench harness, SPSA/JEPA learners, insight store |

Communication is plain HTTP (chat completions + the low-bandwidth
`/insights/logprob` channel). No weight updates, ever. The control host has CUDA
torch working on the Quadro (torch 2.16.0+cu132; PyTorch CUDA 13.x builds still
support sm_75/Turing), so the JEPA predictor can train on the GPU.

## Quickstart (baseline benchmark, no server changes)

Prereqs: Python 3.10+, `gcc`, network access to the LLM endpoint.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e .[dev]          # add .[train] to install torch for the predictors

# Validate gold tasks locally (compiles and runs every gold solution; no model)
python3 -m bench.validate --tasks data/tasks/hard15.jsonl     # expect: ok 15/15

# Single-seed baseline (1 turn per task; reasoning_effort="none" is critical)
python3 -m bench.cli run \
  --tasks data/tasks/hard15.jsonl \
  --endpoint http://<inference-server>:<port> \
  --model <MODEL_GGUF_ID_OR_PATH> \
  --mode baseline --max-turns 1 --seed 42 \
  --out results/runs/baseline-hard15-t1-seed42

# Multi-seed sweep (the authoritative baseline form; per-task matrix + aggregate)
python3 -m bench.cli sweep \
  --tasks data/tasks/hard15.jsonl \
  --endpoint http://<inference-server>:<port> \
  --model <MODEL_GGUF_ID_OR_PATH> \
  --seeds 730608542,710864062,859516007,242281076,988695348 \
  --max-turns 1 \
  --out results/runs/baseline-hard15-t1-5seed
```

Outputs per run: `events.jsonl`, `per_task.csv`, `summary.json`, `summary.md`;
a sweep additionally writes `per_task_matrix.csv`, `aggregate.json`, `aggregate.md`.

Train a residual boundary (the learner CLI — dense SPSA against the live server):

```bash
.venv/bin/python -m rudder.learners.spsa \
  --tasks data/tasks/hard15.jsonl \
  --train-ids hard05_parse_int,hard09_dedupe_sorted,hard11_lru2,hard14_eval_rpn \
  --endpoint http://<inference-server>:<port> \
  --model <MODEL_GGUF_ID_OR_PATH> \
  --reward dense --reward-shape worst --rank 32 --iterations 60 \
  --log results/runs/spsa.log.jsonl --out results/boundary.npy
```

(The measured `+12.0pt` boundaries used exactly this shape: rank-32,
worst-10%-token reward, one boundary per failing task. See `DEMO.md` for the
full end-to-end walkthrough.)

> Important: Qwen4 is a reasoning model. The harness always sends
> `reasoning_effort="none"`, temperature 0.2, and a fixed seed — without this the
> model burns its token budget on `reasoning_content` and returns empty content.

## Results (current, honest)

See `RESULTS.md` for the full tables. In one line:

- **Authoritative stock baseline** (final server binary, q8_0–q5_0 FlashAttention
  kernel, NCMOE=12): 5-seed single-turn sweep on hard15 — **mean pass rate 66.7%**
  (60.0 / 60.0 / 73.3 / 73.3 / 66.7). Training targets: `hard05`, `hard09`,
  `hard11`, `hard14` (stable failures on this config).
- **Treatment (per-task residual boundaries)**: same sweep, same seeds —
  **78.7% = +12.0pt**, every seed improved; hard09 0/5→5/5 (focused 0/12→12/12),
  hard11 1/5→5/5. Noise floor on this config: exact baseline reproduction.
- An earlier NCMOE=16 baseline of 70.7% and all results on that config are
  **superseded** (moving 4 MoE layers to the GPU — a +60% speed change — shifted
  borderline-task numerics). Older "seed=42 73.3%/100%" and "60% baseline"
  numbers are also superseded for the reasons listed in `RESULTS.md`.
- **Composition-era verdicts** (same server, matched seeds): a balanced joint
  multi-layer chain (`--layers 24,36`, `--task-weights hard11:3`) **matched the
  per-task record +12.0pt globally with ZERO holdout moves** — the first
  composed artifact to equal per-task. Transfer ablations on unseen composites
  (comp02, 0/12 stock): static vectors and cross-task failure records transfer
  ~nothing; only **single-layer from-scratch own-failure contrast** crosses
  (3/12). Pool currency is therefore same-task vectors + fresh local failure
  harvest + methods/outcomes.

## What's next

1. Give each member of a joint chain **per-layer ownership** (`--layer-owns`):
   the hard11 dilution fix — hard09 dominates the shared gradient, so hard11's
   own leg trades away. Re-verify on the hard09+hard11 sweep protocol.
2. Fix the remaining single-task failures: `hard05` and `hard14` — re-try with
   the contrastive recipe that worked on comp02 (own-baseline failure events,
   worst-shape reward, possibly single-layer).
3. Move the **JEPA predictor** to the dense reward (it currently optimizes a
   sparse pass/fail reward, which is degenerate); the BYOL pretrain gives a
   warm start once there's enough task data.
4. Train the **reward surrogate** from `rudder/learners/collect.py` samples so SPSA
   gradients can be estimated locally on the control host.
5. A **second backend** (HF/transformers, local) to prove the `SteeringBackend`
   contract beyond llama.cpp.
6. Then: multi-turn shortcut distillation, and a larger task suite
   (see `DATA.md` expansion sources).

## Safety / ops

- The inference endpoint may be in use by others. Benchmark politely, prefer
  dedicated windows, and restore the baseline (clear the boundary) afterwards.
- Dev builds run on a separate port; the patched server runs with `--no-mtp`
  and the launcher's `-ctk q8_0 -ctv q5_0` (see `rudder_server/patch/STATUS.md`).
- Never modify model weights. All learning artifacts go to the insight store
  and checkpoints on the control host.

## License

**MIT** — plain, unconditional, OSI-approved. Everyone gets everything the
license grants, including competitors; the moat is the work, not the text.
See `LICENSE`; upstream components retain their own licenses.
