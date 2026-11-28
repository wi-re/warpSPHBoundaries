#!/usr/bin/env bash
# Regenerate the Maple exports (maple/exports/*.txt).
# Run from anywhere; needs Maple 2026 (override with MAPLE=/path/to/maple).
set -euo pipefail
cd "$(dirname "$0")/.."
MAPLE="${MAPLE:-$HOME/maple2026/bin/maple}"
mkdir -p maple/exports
for s in 00_setup 01_planar 03_sphere; do
  echo "=== maple $s.mpl ==="
  "$MAPLE" -q "maple/$s.mpl"
done
echo "all maple scripts complete"
