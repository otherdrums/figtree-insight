# Demo

A concrete walkthrough that uses the actual code in this repo. Two phases:
(1) reproduce the **stock baseline**, (2) exercise the **insight channel** a
third party can verify: injection correctness, dense reward, boundary training,
and the completed treatment-vs-stock comparison.

## Preconditions

- Control host: Python 3.10+, `gcc`, this repo (`pip install -e .[dev]` for the
  bench; `.[train]` additionally for the predictors).
- Inference server: frozen Qwen4-35B-A3B GGUF served by the patched
  llama-server (see `rudder_server/patch/README.md` for the build), reachable over HTTP.
- For phase 1, a **stock** endpoint is enough. Phase 2 needs the patched binary.
  Run the patched server on a dev port with `--no-mtp` (plus the launcher's
  `-ctk q8_0 -ctv q5_0`).

## Phase 0 — validate the data (no model)

```bash
python3 -m bench.validate --tasks data/tasks/hard15.jsonl
# expect: PASS ... ok 15/15  (every gold solution compiles and passes its tests)
```

## Phase 1 — stock baseline

Single-seed run:

```bash
python3 -m bench.cli run \
  --tasks data/tasks/hard15.jsonl \
  --endpoint http://<inference-server>:<port> \
  --model <MODEL_GGUF_ID_OR_PATH> \
  --mode baseline --max-turns 1 --seed 42 \
  --out results/runs/baseline-hard15-t1-seed42
```

Authoritative multi-seed sweep:

```bash
python3 -m bench.cli sweep \
  --tasks data/tasks/hard15.jsonl \
  --endpoint http://<inference-server>:<port> \
  --model <MODEL_GGUF_ID_OR_PATH> \
  --seeds 730608542,710864062,859516007,242281076,988695348 \
  --max-turns 1 \
  --out results/runs/baseline-hard15-t1-5seed
```

Outputs: per-seed `summary.md/json`, and at the sweep root
`per_task_matrix.csv`, `aggregate.json`, `aggregate.md`. On the reference server config this lands at
a **mean 66.7% pass rate** (per-seed 60/60/73.3/73.3/66.7) with the stable
failure set `hard05`, `hard09`, `hard11`, `hard14`.

## Phase 2 — insight channel

### 2.1 Capabilities + injection correctness (curl)

```bash
curl -s http://<inference-server>:<dev-port>/insights/capabilities
# -> n_layer=40, n_embd=2048, crystal_layer_default=24,
#    supports: ["register","apply","clear","logprob"]

# Teacher-forced sanity check (no boundary applied):
curl -s -X POST http://<inference-server>:<dev-port>/insights/logprob \
  -H 'Content-Type: application/json' \
  -d '{"pairs":[{"prompt":"The capital of France is","continuation":" Paris"},
                {"prompt":"The capital of France is","continuation":" London"}]}'
# expect on the reference build: " Paris" logprob ~ -1.09 (n_scored=2),
# " London" ~ -6.91 — the summed logprob clearly prefers the true continuation
```

Correctness gates to verify before trusting any treatment run:

1. **Zero == baseline:** apply a zero vector and confirm greedy output is
   bit-identical to stock; `/insights/clear` then restores stock. (Python:
   `c.apply(vector=np.zeros(2048), layer=24)` then diff a completion.)
2. **Non-zero steers:** apply a random vector — logprobs and greedy output change.

### 2.2 Train a boundary (dense SPSA — the measured loop)

```bash
.venv/bin/python -m rudder.learners.spsa \
  --tasks data/tasks/hard15.jsonl \
  --train-ids hard05_parse_int,hard09_dedupe_sorted,hard11_lru2,hard14_eval_rpn \
  --endpoint http://<inference-server>:<dev-port> \
  --model <MODEL_GGUF_ID_OR_PATH> \
  --reward dense --reward-shape worst --rank 32 \
  --iterations 60 --lr 0.5 --delta 1.0 \
  --log results/runs/spsa-dense.jsonl \
  --out results/boundary.dense.npy
```

- `--reward dense` uses the teacher-forced gold-solution logprob
  (apply perturbed vector → `/insights/logprob` → score).
- `--reward sparse` (one-turn pass fraction) exists but is **degenerate** —
  zero gradient on all-fail tasks. Use dense.
- The measured `+12.0pt` recipe = rank-32 subspace SPSA with
  `--reward-shape worst` (mean of the worst 10% of continuation tokens), ONE
  boundary per failing task (`--train-ids <one id>` per run — a joint mean
  reward cancels across heterogeneous tasks).
- Each iteration applies `θ ± δ·d` and clears afterwards (the boundary is
  global server state). `--log` keeps the per-iteration record for the
  experiment notebook.

Optional trainers (control host GPU):

```bash
# 1) harvest (task, boundary) -> reward samples for the local reward surrogate
.venv/bin/python -m rudder.learners.collect \
  --tasks data/tasks/hard15.jsonl \
  --task-ids hard05_parse_int,hard09_dedupe_sorted,hard11_lru2,hard14_eval_rpn \
  --endpoint http://<inference-server>:<dev-port> \
  --out results/runs/surrogate-samples.jsonl

# 2) BYOL-style encoder pretrain (local, warm start; demo-scale data collapses)
.venv/bin/python -m rudder.learners.pretrain --tasks data/tasks/hard15.jsonl --device cuda --out results/jepa_pretrained.pt
```

### 2.3 Treatment sweep (the headline experiment, completed on the reference config)

```bash
python3 scripts/run_treatment.py \
  --tasks data/tasks/hard15.jsonl \
  --endpoint http://<inference-server>:<dev-port> \
  --model <MODEL_GGUF_ID_OR_PATH> \
  --boundaries results/runs/boundaries-per-task-v2.json \
  --stock-dir results/runs/baseline-hard15-t1-5seed-ncmoe12 \
  --out results/runs/treatment-v2-hard15-t1-5seed-pertask
```

This applies the boundary via `/insights/apply`, runs the **same 5 seeds**
under identical conditions (same binary, prompts, temperature), clears the
boundary in a `finally` block, and writes a stock-vs-treatment delta table
(`comparison.md` + `aggregate.json`).

**Reference result (already measured):**

```bash
python3 scripts/record_exp.py \
  --technique per-task-v2 --arm insight \
  --config "hard15 t1, 5 seeds, per-task rank-32 worst-token SPSA boundaries" \
  --result "delta +12.0pt: stock 66.7% -> treatment 78.7%, every seed improved" \
  --rundir results/runs/treatment-v2-hard15-t1-5seed-pertask
```

The measured statement: single-turn delta under identical conditions
(66.7% -> 78.7%, +12.0pt; hard09 0/5->5/5, hard11 1/5->5/5; noise floor =
exact baseline reproduction). Multi-turn repair results are a
different capability and must not be presented as insight gains.

### 2.4 Predictor (optional, in progress)

```bash
.venv/bin/python -m rudder.learners.jepa \
  --tasks data/tasks/hard15.jsonl \
  --train-ids hard05_parse_int,hard09_dedupe_sorted,hard11_lru2,hard14_eval_rpn \
  --endpoint http://<inference-server>:<dev-port> \
  --model <MODEL_GGUF_ID_OR_PATH> \
  --device cuda --out results/jepa.pt
```

trains the n-gram → MLP → boundary predictor (REINFORCE against the frozen
model). Currently on the sparse reward; wiring it to the dense reward is next.

## Definition of done

- [ ] Patched server builds as an overlay from the pinned furnace base; stock
      `/v1/chat/completions` unchanged.
- [ ] Zero-boundary == baseline verified (bit-identical); clear restores stock.
- [ ] Frozen weights untouched (model file hash recorded in the run manifest).
- [ ] 5-seed stock sweep reproduced (± seed/cache noise on a fresh machine).
- [ ] A trained boundary shows a **single-turn** heldout improvement over stock
      (same seeds, same binary), with distinct failure-mode accounting.
- [ ] README/DEMO/RESULTS are reproducible by a third party.
