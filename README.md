# figtree-insight

A self-learning residual-insight demo for C programming tasks.

**Core idea:** a small external JEPA (trained on a control host) predicts residual "insight" boundaries that are injected into a frozen Qwen model served on an inference server via a patched `llama-server` (gfx906/furnace fork overlay). The frozen model weights never change. A Pi (pi.dev) harness solves C tasks, logs trajectories, and distills successful multi-turn solutions into shortcut insights so future attempts are faster and cheaper.

> Status: residual boundary injection **works** (crystal-layer control-vector injection into a frozen Qwen4-35B: zero-vector == baseline, non-zero steers logits). Insight API (register/apply/clear/capabilities) live as a separate furnace overlay. A torch JEPA (text -> boundary) trains on the control host via REINFORCE against the frozen model. See `server/patch/STATUS.md`.

## What this repo contains

- `server/` — furnace overlay patch/scripts for `llama-server-insights` (residual injection + logprob/loss endpoints). Keeps the base fork untouched.
- `insight/` — SQLite + tensor insight store, retrieval, utility tracking, trajectory logging.
- `bench/` — C task runner (compile+tests), full stats, JSON/MD/CSV reports.
- `pi-extension/` — Pi (pi.dev) extension for insight retrieval/injection/trajectory export (scaffold).
- `data/tasks/` — small curated C task set (`kr10.jsonl`) with gold solutions and tests.
- `results/` — run manifests and summaries.
- Docs: `THEORY.md`, `ARCHITECTURE.md`, `ATTRIBUTION.md`, `DEMO.md`, `DATA.md`.

## Hardware split

| Role | Machine | What runs |
|---|---|---|
| Control/training | Training/control host | Agent, JEPA training, FigTree insight store, Pi harness, benchmarks |
| Frozen inference | Inference server (Radeon VII / gfx906) | `llama-server-insights` (base fork overlay) serving frozen Qwen on a configured port |

Communication: HTTP to the inference server (+ low-bandwidth logprob/loss channel). No weight updates.

## Frozen model (current target)

- `Qwen4-35B-A3B` (MoE, ~56B total / ~3B active), IQ3_XXS GGUF, served by a gfx906-compatible llama.cpp fork.
- Baseline endpoint: configured via `--endpoint` (e.g. the existing inference server). Do not interrupt an actively used server unnecessarily.
- Dev endpoint: a separate port for the patched overlay during development.

See [`server/FURNACE_BASE.md`](server/FURNACE_BASE.md) for the local runtime record template.

## Quickstart (baseline benchmark, no server changes)

Prereqs: Python 3.10+, `gcc`, network access to the frozen inference server.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e .[dev]

# Validate gold tasks locally (no model needed)
python3 -m bench.validate --tasks data/tasks/kr10.jsonl

# Run baseline benchmark against the existing inference server (non-invasive; normal chat completions)
python3 -m bench.cli run \
  --tasks data/tasks/kr10.jsonl \
  --endpoint http://<inference-server>:8081 \
  --model <MODEL_ID_OR_PATH> \
  --mode baseline \
  --max-turns 4 \
  --out results/runs/baseline-kr10
```

Outputs: `events.jsonl`, `per_task.csv`, `summary.json`, `summary.md` (side-by-side stats).

## Results (real runs, sanitized)

**Easy set (`kr10`, 10 tasks):** 100% pass, mean 642.3 tokens, 1.1 mean turns. Natural multi-turn case: `kr06_strindex` (2 turns, compile fail -> fix).

**Hard set (`hard10`, 10 tasks, frozen Qwen4-35B Q3_XXS):**

| mode | pass_rate | mean_tokens | mean_turns(success) | notes |
|---|---:|---:|---:|---|
| stock t1 (single turn) | 60.0% | 844.7 | 1.00 | baseline, <75% target met |
| baseline t4 (multi-turn) | 80.0% | 2116.6 | 1.25 | retry/repair loop |
| treatment t4 + distilled hints | 90.0% | 2427.9 | 1.44 | failure-derived insights injected |

See `results/sample-baseline-hard10-t1/`, `results/sample-baseline-hard10-t4/`, `results/sample-treatment-hard10-t4-hints/`.

This demonstrates the self-improvement loop (failures -> distilled insights -> higher pass rate). In addition, the **residual-boundary channel is now implemented and verified**: `server/patch/insight-v1.patch` adds `/insights/{capabilities,register,apply,clear}` which inject a learned vector at the crystal layer (layer 24) via llama.cpp control vectors. A torch JEPA (`insight/jepa.py`) predicts the boundary from task text and is trained via REINFORCE against the frozen model over HTTP.

## What "done" looks like

See the Definition of Done in [`DEMO.md`](DEMO.md). In short: a third party can reproduce a measured C benchmark lift (pass rate and/or tokens/turns/time) using residual insights on the control+inference split, with full stats, no frozen-weight updates, and complete attribution.

## Safety / ops

- The production inference endpoint may be actively in use. Benchmark runs should be resumable and scheduled politely.
- Dev builds run on a separate port. Cut over to the production port only for planned demo windows; restore baseline after.
- Never modify model weights. All learning artifacts go to the insight store + checkpoints.

## License

MIT for original code in this repo. Upstream components retain their own licenses (see `ATTRIBUTION.md`).
