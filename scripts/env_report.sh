#!/usr/bin/env bash
set -euo pipefail
# Portable environment report. Pass machine-specific values via env vars.
# Example:
#   INFERENCE_ENDPOINT=http://<inference-server>:8081 INFERENCE_SSH=<host> FURNACE_DIR=<furnace-checkout> ./scripts/env_report.sh

INFERENCE_ENDPOINT="${INFERENCE_ENDPOINT:-http://<inference-server>:8081}"
INFERENCE_SSH="${INFERENCE_SSH:-}"
FURNACE_DIR="${FURNACE_DIR:-<furnace-checkout>}"

echo "== host =="
hostname
uname -a
echo "== python =="
python3 --version
echo "== gcc =="
gcc --version | head -1
echo "== git =="
git --version
echo "== inference endpoint =="
curl -s --max-time 5 "${INFERENCE_ENDPOINT}/health" || true
echo
curl -s --max-time 5 "${INFERENCE_ENDPOINT}/props" | python3 -c "import sys,json; d=json.load(sys.stdin); print(json.dumps({k:d.get(k) for k in ['model_path','model_ftype','n_ctx','total_slots']}, indent=2))" 2>/dev/null || true
echo "== inference server (optional ssh) =="
if [ -n "${INFERENCE_SSH}" ]; then
  ssh -o BatchMode=yes -o ConnectTimeout=5 "${INFERENCE_SSH}" "cd '${FURNACE_DIR}' && git remote -v && git log --oneline -1 && echo '---' && ps aux | grep llama-server | grep -v grep" 2>/dev/null || true
else
  echo "(set INFERENCE_SSH to collect remote info)"
fi
