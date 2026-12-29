# Demo

## Goal
Show a measurable improvement from residual insights on C tasks, with full stats and no frozen-model weight updates.

## Preconditions

- Training/control host: this repo, Python 3.10+, `gcc`.
- Inference server reachable over HTTP.
- Frozen Qwen model served by the base fork / overlay on a configured port.
- For the injection demo: patched `llama-server-insights` built from the pinned base fork + this repo's patch.

## 0. Validate data (local)

```bash
python3 -m bench.validate --tasks data/tasks/kr10.jsonl
```

Expected: `ok 10/10`.

## 1. Baseline benchmark (no insights, existing server)

> Non-invasive: uses normal chat completions. Do not run heavy parallel load against an actively used production endpoint.

```bash
python3 -m bench.cli run \
  --tasks data/tasks/kr10.jsonl \
  --endpoint http://<inference-server>:<port> \
  --model <MODEL_ID_OR_PATH> \
  --mode baseline \
  --max-turns 4 \
  --out results/runs/baseline-kr10
```

Expected output files:
- `results/runs/baseline-kr10/summary.md` (human table)
- `results/runs/baseline-kr10/summary.json` (machine-readable)
- `results/runs/baseline-kr10/events.jsonl` (per-turn trace)
- `results/runs/baseline-kr10/per_task.csv`

## 2. Build patched server on a dev port

On the inference server (planned window; does not touch the production port):

```bash
# from this repo (synced to the inference server) or via ssh
bash server/scripts/apply_patch.sh --furnace <furnace-checkout> --build <build-dir>
bash server/scripts/run_insights_server.sh --port <dev-port>
```

Smoke test:

```bash
curl -s http://<inference-server>:<dev-port>/health
curl -s http://<inference-server>:<dev-port>/insights/capabilities
```

## 3. Correctness checks (required before claiming lift)

```bash
python3 -m insight.harness verify --endpoint http://<inference-server>:<dev-port>
```

Must show:
- zero-boundary injection ~= baseline logprob/output (within tolerance)
- model hash unchanged
- logprob endpoint stable

Oracle check (recorded, honest): correct-solution boundary vs no boundary vs wrong boundary.

## 4. Train insights (training/control host)

```bash
python3 -m insight.trainer train \
  --tasks data/tasks/kr10.jsonl \
  --split train \
  --endpoint http://<inference-server>:<dev-port> \
  --store .figtree \
  --out checkpoints/insight-head
```

## 5. Treatment benchmark (insights enabled)

```bash
python3 -m bench.cli run \
  --tasks data/tasks/kr10.jsonl \
  --endpoint http://<inference-server>:<dev-port> \
  --model <MODEL_ID_OR_PATH> \
  --mode treatment \
  --insights .figtree \
  --top-k 1 \
  --max-turns 4 \
  --out results/runs/treatment-kr10
```

## 6. Self-improve / shortcut distillation

```bash
python3 -m insight.trainer distill \
  --events results/runs/baseline-kr10/events.jsonl \
  --endpoint http://<inference-server>:<dev-port> \
  --store .figtree \
  --out checkpoints/insight-head-distilled

python3 -m bench.cli run ... --mode treatment-distilled --out results/runs/treatment-distilled-kr10
```

## 7. Compare

```bash
python3 -m bench.cli compare \
  results/runs/baseline-kr10/summary.json \
  results/runs/treatment-kr10/summary.json \
  results/runs/treatment-distilled-kr10/summary.json
```

Expected report shape (example columns):

| mode | pass_rate | mean_tokens | median_tokens | mean_turns(success) | mean_wall_s | success_only_mean_tokens | insight_used% | failure_modes |
|---|---:|---:|---:|---:|---:|---:|---:|---|

## Definition of Done

- [ ] Patched server runs as a base-fork overlay (separate binary/patch), no base-fork commits.
- [ ] Zero-boundary/no-op equivalence verified.
- [ ] Frozen model weights unchanged (hash recorded).
- [ ] Baseline + treatment + distilled runs produce full stats (JSON+MD+CSV+events).
- [ ] At least one multi-turn success is distilled into a shortcut insight that reduces turns/tokens on a subsequent attempt (recorded trace).
- [ ] Insight store registers/dedupes/retrieves/promotes insights; `shortcut_for` edges present.
- [ ] README+DEMO reproducible by a third party.
- [ ] THEORY/ARCHITECTURE/ATTRIBUTION/DATA complete and honest.
