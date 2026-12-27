#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Style checker for atome-astro CUDA sources (.cu): SPDX header on line 1,
# <= 79 columns.
set -euo pipefail
cd "$(dirname "$0")/.."

issues=0
count=0
while IFS= read -r f; do
  count=$((count + 1))
  first="$(head -n 1 "$f")"
  if [[ "$first" != "// SPDX-License-Identifier: MIT" ]]; then
    printf '%s:1: missing or wrong SPDX header\n' "$f"
    issues=$((issues + 1))
  fi
  over="$(awk 'length($0) > 79 { print FNR; exit }' "$f")"
  if [[ -n "$over" ]]; then
    printf '%s:%s: line exceeds 79 columns\n' "$f" "$over"
    issues=$((issues + 1))
  fi
done < <(find . -path ./target -prune -o -path ./.git -prune -o -type f -name '*.cu' -print | sort)

if [[ "$count" -eq 0 ]]; then
  printf 'check_cuda_style: no .cu files found\n'
  exit 1
fi
if [[ "$issues" -gt 0 ]]; then
  printf 'check_cuda_style: %d issue(s)\n' "$issues"
  exit 1
fi
printf 'check_cuda_style: OK (%d files)\n' "$count"
