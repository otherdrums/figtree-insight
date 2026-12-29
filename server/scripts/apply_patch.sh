#!/usr/bin/env bash
set -euo pipefail
# Build llama-server-insights from a pinned base fork + this repo's patch.
# Does NOT modify the base fork checkout.

FURNACE=""
BUILD=""
PATCH_FILE=""
REF=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --furnace) FURNACE="$2"; shift 2;;
    --build) BUILD="$2"; shift 2;;
    --patch) PATCH_FILE="$2"; shift 2;;
    --ref) REF="$2"; shift 2;;
    *) echo "unknown arg: $1" >&2; exit 2;;
  esac
done

if [[ -z "$FURNACE" || -z "$BUILD" ]]; then
  echo "usage: $0 --furnace <base-fork-checkout> --build <new-build-dir> [--patch <patch>] [--ref <commit>]" >&2
  exit 2
fi

PATCH_FILE="${PATCH_FILE:-$(dirname "$0")/../patch/insight-v1.patch}"

echo "== source =="
git -C "$FURNACE" remote -v | head -2
git -C "$FURNACE" log --oneline -1

echo "== preparing build dir =="
rm -rf "$BUILD"
cp -a "$FURNACE" "$BUILD"
if [[ -n "$REF" ]]; then
  git -C "$BUILD" checkout "$REF"
fi

echo "== applying patch =="
if [[ -f "$PATCH_FILE" ]]; then
  git -C "$BUILD" apply --check "$PATCH_FILE"
  git -C "$BUILD" apply "$PATCH_FILE"
  echo "patch applied: $PATCH_FILE"
else
  echo "NO PATCH FILE FOUND: $PATCH_FILE" >&2
  echo "Create the patch first (see server/patch/README.md)." >&2
  exit 1
fi

echo "== build =="
echo "Run cmake with the same flags as your base gfx906 build, then:"
echo "  cmake --build <build-dir>/build-hip -j --target llama-server"
echo "Build dir ready: $BUILD"
