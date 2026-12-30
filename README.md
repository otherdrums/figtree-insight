# figtree-insight

A self-learning **residual-insight** demo for C programming tasks.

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
│  SPSA (insight/learn.py)             │ logprob ◀─│   h_L += v at layer 24               │
│  JEPA-ish predictor (insight/jepa.py)│  reward   └──────────────────────────────────────┘
│ insight store (SQLite + tensors)     │
└──────────────────────────────────────┘
```

## Status (verified vs. in progress)

| Piece | Status |
|---|---|
| Crystal-layer boundary injection (`/insights/{register,apply,clear}`) | ✅ verified — zero vector == baseline (bit-identical greedy); a random non-zero vector steers logits |
| Dense reward endpoint (`/insights/logprob`, teacher-forced logprob of a continuation under the applied boundary) | ✅ verified — per-token logprobs; anchors " Paris" ≈ −1.09 vs " London" ≈ −6.91 |
| Stock baseline (authoritative) | ✅ measured — 5-seed single-turn sweep on hard15: **mean 66.7%** (see `RESULTS.md`) |
| Dense-reward SPSA training (`insight/learn.py --reward dense`) | ✅ works — rank-32 worst-token SPSA produced the boundaries used in the treatment result |
| **Treatment-vs-stock 5-seed single-turn comparison** | ✅ **DONE — +12.0pt** (66.7% → 78.7%, every seed improved; hard09 0/12 → 12/12 focused) |
| Joint multi-layer chains (`--layers 24,36`, server `vectors` apply) | ✅ **DONE — chaining with cancellation fixed**: one jointly-trained chain nails hard09 12/12 while members never drop below stock; naive summed vectors annihilated hard11 to 1/5. Weak member leg dilutes in joint objective (fixed knob: `--task-weights`; M2 running) |
| Composition/transfer ablation (comp02, matched seeds) | ✅ **DONE — the transfer facts**: cross-task vectors and failure records do NOT transfer (all 0/12); own-failure contrast = the whole effect (3/12) |
| P2P insight pool (`insight/pool.py`, mailbox bundles, failure records + provenance) | ✅ built & verified — currency list locked to data: same-task vectors, per-site fresh failures, methods/outcomes |
| JEPA predictor (`insight/jepa.py`, n-gram hash → small MLP → boundary) | 🧱 built — GPU training works (Quadro); REINFORCE still on the sparse reward, dense upgrade is the obvious next sprint |
| Reward surrogate + collector (`insight/collect.py`, `insight/surrogate.py`) | 🧱 built — local gradient estimates so the inference box isn't hammered; not yet trained |
| BYOL encoder pretrain (`insight/pretrain.py`) | ✅ runs on the Quadro GPU — but with 15 tasks the representation collapses (loss → ~1e-6); needs more data, demo only |
| Treatment sweep runner (`scripts/run_treatment.py`) | ✅ used — per-task boundary retrieval, diffs vs stock, per-seed dirs |

Final numbers and the full per-technique trail: `RESULTS.md`, `results/INDEX.md`,
`results/experiments.jsonl`. Current-state resume: `HANDOFF.md`; patch-level
detail: `server/patch/STATUS.md`.

## What this repo contains

- `server/` — overlay patch + reproducible apply scripts for
  `llama-server-insights` (control-vector injection + logprob task). Canonical
  combined patch: `server/patch/insight-v2.diff`. Keeps the base fork untouched.
- `insight/` — server client (`client.py`), SPSA learner (`learn.py`), predictor
  (`jepa.py`), reward collector (`collect.py`) and surrogate (`surrogate.py`),
  encoder pretrain (`pretrain.py`), SQLite + tensor insight store (`store.py`, `schema.sql`).
- `bench/` — C-task runner (compile + hidden tests), multi-seed sweep, validate,
  JSON/MD/CSV reports.
- `scripts/` — treatment sweep (`run_treatment.py`), experiment recorder (`record_exp.py`), env report.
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

## What's next

1. Fix the remaining failures: `hard05` and `hard14` boundaries improve
   worst-token logprob but don't cross the pass/fail cliff — try longer training,
   per-layer choice, or contrastive (fail-vs-gold) rewards.
2. Move the **JEPA predictor** to the dense reward (it currently optimizes a
   sparse pass/fail reward, which is degenerate); the BYOL pretrain gives a
   warm start once there's enough task data.
3. Train the **reward surrogate** from `insight/collect.py` samples so SPSA
   gradients can be estimated locally on the control host.
4. Run the **treatment-vs-stock 5-seed single-turn comparison**
   (`scripts/run_treatment.py`: same binary, same seeds, boundary applied via
   `/insights/apply`) — the experiment that actually decides whether residual
   insights help.
5. Then: multi-turn shortcut distillation, and a larger task suite
   (see `DATA.md` expansion sources).

## Safety / ops

- The inference endpoint may be in use by others. Benchmark politely, prefer
  dedicated windows, and restore the baseline (clear the boundary) afterwards.
- Dev builds run on a separate port; the patched server runs with `--no-mtp`
  and the launcher's `-ctk q8_0 -ctv q5_0` (see `server/patch/STATUS.md`).
- Never modify model weights. All learning artifacts go to the insight store
  and checkpoints on the control host.

## License

**MITNC-1.0** — "MIT + NO CLAUDE" (license text © The Shop,
[the-shop/mitnc](https://github.com/the-shop/mitnc)): MIT-style terms for
everyone except Anthropic, PBC, its affiliates, and its training/evaluation
pipelines. Source-available, not OSI-approved. See `LICENSE` for the full text
and `ATTRIBUTION.md` for the rationale; upstream components retain their own
licenses.
