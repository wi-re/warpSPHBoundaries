#!/usr/bin/env bash
# Maple can report a failed identity or an evaluation error and still exit zero.
set -euo pipefail
cd "$(dirname "$0")/.."
log=$(mktemp)
trap 'rm -f "$log"' EXIT
for script in "$@"; do
    echo "=== maple $script.mpl ==="
    "${MAPLE:-$HOME/maple2026/bin/maple}" -q "maple/$script.mpl" 2>&1 | tee "$log"
    if grep -Eq '^[[:space:]]*Error,|syntax error,|(^|[^[:alnum:]_])FAIL([^[:alnum:]_]|$)' "$log" || ! grep -Eq '(^|[[:space:]])PASS([[:space:]]|$)' "$log"; then
        echo "Maple verification failed in $script" >&2
        exit 1
    fi
done
