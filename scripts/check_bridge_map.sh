#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Verifies doc/BRIDGE-MAP.md: every backticked artifact exists and every
# ASTRO-* theorem row id is unique.
set -euo pipefail
cd "$(dirname "$0")/.."
MAP="doc/BRIDGE-MAP.md"

if [[ ! -f "$MAP" ]]; then
  echo "check_bridge_map: $MAP missing" >&2
  exit 1
fi

issues=0
paths="$(grep -oE '`[a-zA-Z0-9_./-]+\.(v|rs|cu|cpp)`' "$MAP" | tr -d '`' | sort -u)"
for p in $paths; do
  if [[ ! -f "$p" ]]; then
    echo "BRIDGE-MAP: missing artifact $p"
    issues=$((issues + 1))
  fi
done

ids="$(grep -oE '^\| ASTRO-[A-Z]+-[0-9]+' "$MAP" | tr -d '| ' | sort)"
dupes="$(printf '%s\n' "$ids" | uniq -d)"
if [[ -n "$dupes" ]]; then
  echo "BRIDGE-MAP: duplicate ids:"
  printf '%s\n' "$dupes"
  issues=$((issues + 1))
fi

rows="$(printf '%s\n' "$ids" | grep -c . || true)"
echo "check_bridge_map: $rows rows checked"
if [[ "$issues" -gt 0 ]]; then
  echo "check_bridge_map: $issues issue(s)" >&2
  exit 1
fi
echo "check_bridge_map: OK"
