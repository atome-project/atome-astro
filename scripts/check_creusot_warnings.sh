#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Locks the Creusot frontend warning census for atome-astro-kernel.
# Set ATOME_REQUIRE_CREUSOT=1 (used in CI) to fail closed when cargo-creusot
# is absent; otherwise skips with a note on machines without Creusot.
set -euo pipefail
cd "$(dirname "$0")/.."

if ! command -v cargo-creusot >/dev/null 2>&1; then
  if [[ "${ATOME_REQUIRE_CREUSOT:-0}" == "1" ]]; then
    echo "error: cargo-creusot not found and ATOME_REQUIRE_CREUSOT=1" >&2
    exit 1
  fi
  echo "check_creusot_warnings: note — cargo-creusot not installed; skipping"
  exit 0
fi

EXPECTED_TOTAL=0
EXPECTED_EXTERN=0

log="$(mktemp)"
trap 'rm -f "$log"' EXIT
if ! cargo creusot -p atome-astro-kernel --dry-run-why3find >"$log" 2>&1; then
  echo "check_creusot_warnings: creusot frontend FAILED (compile error)" >&2
  tail -20 "$log" >&2
  exit 1
fi

total="$( { grep '^warning: ' "$log" | grep -v 'generated [0-9]* warning' || true; } | wc -l | tr -d '[:space:]')"
extern="$( { grep -c 'calling external function' "$log" || true; } | tr -d '[:space:]')"

if [[ "$total" != "$EXPECTED_TOTAL" || "$extern" != "$EXPECTED_EXTERN" ]]; then
  echo "check_creusot_warnings: drift — expected total=$EXPECTED_TOTAL extern=$EXPECTED_EXTERN, found total=$total extern=$extern" >&2
  echo "  update the lock only after a reviewed change" >&2
  exit 1
fi
echo "check_creusot_warnings: OK (total=$total/$EXPECTED_TOTAL extern=$extern/$EXPECTED_EXTERN)"
