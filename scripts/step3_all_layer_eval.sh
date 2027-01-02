#!/usr/bin/env bash
# Step 3: evaluate calibrated all-layer schedules after spread probe finishes.
# Run from repo root. Exclusive GPU required (sequential).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
EP=http://192.168.10.222:8081
MODEL=/home/otherdrums/models/qwen4-35b-a3b/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
SEEDS=730608542,710864062,859516007,242281076,988695348

# --- Instruction channel -> instruction-class targets (context_style) ---
$PY scripts/eval_all_layer.py \
  --tasks data/tasks/context_style.jsonl \
  --endpoint $EP --model $MODEL \
  --boundary results/runs/all-layer-schedules/all_layer_instruction.npy \
  --layers 1-39 --seeds $SEEDS \
  --label instruction-s1.0-ctxstyle \
  --out results/runs/eval-alllayer-instruction-s1.0-ctxstyle

$PY scripts/eval_all_layer.py \
  --tasks data/tasks/context_style.jsonl \
  --endpoint $EP --model $MODEL \
  --boundary results/runs/all-layer-schedules-half/all_layer_instruction.npy \
  --layers 1-39 --seeds $SEEDS \
  --label instruction-s0.5-ctxstyle \
  --out results/runs/eval-alllayer-instruction-s0.5-ctxstyle

# --- Fact channel -> borderline/general probe (small hard15 subset) ---
# No dedicated fact-recall coding suite; this measures damage/generalization.
# hard01=stable control, hard09/11/12=borderline, hard03=mid.
# For full hard15, change --tasks to data/tasks/hard15.jsonl and drop --task-ids handling (script runs all).
$PY - <<'PY2'
# run fact evals on a probe subset by making a temp task file
import json
keep = {'hard01_ring_buffer','hard03_rle','hard09_dedupe_sorted','hard11_lru2','hard12_baseconv'}
out = open('/tmp/opencode/hard15_probe.jsonl','w')
for line in open('data/tasks/hard15.jsonl'):
    t=json.loads(line)
    if t['id'] in keep: out.write(line)
out.close(); print('probe tasks written')
PY2

$PY scripts/eval_all_layer.py \
  --tasks /tmp/opencode/hard15_probe.jsonl \
  --endpoint $EP --model $MODEL \
  --boundary results/runs/all-layer-schedules/all_layer_fact.npy \
  --layers 1-39 --seeds $SEEDS \
  --label fact-s1.0-hardprobe \
  --out results/runs/eval-alllayer-fact-s1.0-hardprobe

$PY scripts/eval_all_layer.py \
  --tasks /tmp/opencode/hard15_probe.jsonl \
  --endpoint $EP --model $MODEL \
  --boundary results/runs/all-layer-schedules-half/all_layer_fact.npy \
  --layers 1-39 --seeds $SEEDS \
  --label fact-s0.5-hardprobe \
  --out results/runs/eval-alllayer-fact-s0.5-hardprobe

echo STEP3_DONE
