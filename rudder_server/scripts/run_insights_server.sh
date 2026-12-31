#!/usr/bin/env bash
set -euo pipefail
# Run patched llama-server-insights on a DEV port. Does not touch production.
# Provide all model/server paths via env vars or args.

BIN="${BIN:-./build-hip/bin/llama-server}"
MODEL="${MODEL:-}"
MMPROJ="${MMPROJ:-}"
PORT="${PORT:-8082}"
HOST="${HOST:-0.0.0.0}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --bin) BIN="$2"; shift 2;;
    --model) MODEL="$2"; shift 2;;
    --mmproj) MMPROJ="$2"; shift 2;;
    --port) PORT="$2"; shift 2;;
    --host) HOST="$2"; shift 2;;
    *) EXTRA_ARGS="$EXTRA_ARGS $1"; shift 1;;
  esac
done

if [[ -z "$MODEL" ]]; then
  echo "usage: MODEL=<gguf> $0 --port 8082 [--mmproj <mmproj>] [--bin <llama-server>]" >&2
  exit 2
fi

echo "Starting insights server on ${HOST}:${PORT}" >&2
exec "$BIN" -m "$MODEL" ${MMPROJ:+--mmproj "$MMPROJ"} --host "$HOST" --port "$PORT" $EXTRA_ARGS
