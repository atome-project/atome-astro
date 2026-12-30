#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Drift detector for hand-maintained proof/verification status claims in docs:
# every numeric claim below must match the live-measured repository state.
set -euo pipefail
cd "$(dirname "$0")/.."

issues=0
bt='`'

# 1. Rocq Qed. total vs docs.
qed="$( { grep -h '^Qed\.' rocq/theories/*.v || true; } | wc -l | tr -d '[:space:]')"
for f in README.md rocq/README.md doc/TCB-BOUNDARIES.md doc/BRIDGE-MAP.md; do
  if ! grep -qE "(^|[^0-9])${qed}${bt}? (${bt}?Qed|Qeds)" "$f"; then
    echo "check_status_claims: $f does not claim live Qed. total ($qed)"
    issues=$((issues + 1))
  fi
done

# 2. Audited theorem count vs docs.
theorems="$( { grep -E '^[[:space:]]*"L1_Astro_' scripts/check_rocq_assumptions.sh || true; } | wc -l | tr -d '[:space:]')"
for f in README.md rocq/README.md doc/TCB-BOUNDARIES.md doc/BRIDGE-MAP.md; do
  if ! grep -q "${theorems}/${theorems}" "$f"; then
    echo "check_status_claims: $f does not claim ${theorems}/${theorems} audited theorems"
    issues=$((issues + 1))
  fi
done

# 3. Kani harness count across all 4 crates vs docs.
kani="$( { grep -h '#\[kani::proof\]' crates/*/src/kani_harnesses.rs || true; } | wc -l | tr -d '[:space:]')"
for f in README.md doc/TCB-BOUNDARIES.md doc/BRIDGE-MAP.md doc/VALIDATION-THRESHOLDS.md; do
  if ! grep -q "${kani}/${kani}" "$f"; then
    echo "check_status_claims: $f does not claim ${kani}/${kani} Kani harnesses"
    issues=$((issues + 1))
  fi
done

# 4. BRIDGE-MAP row count vs its own Count line.
rows="$(grep -cE '^\| ASTRO-[A-Z]+-[0-9]+' doc/BRIDGE-MAP.md || true)"
if ! grep -q "\*\*Count:\*\* ${rows} rows" doc/BRIDGE-MAP.md; then
  echo "check_status_claims: doc/BRIDGE-MAP.md Count line != live rows ($rows)"
  issues=$((issues + 1))
fi

# 5. Creusot .coma, why3find.proofs/*.json, and warning lock counts.
coma="$(find verif -type f -name '*.coma' | wc -l | tr -d '[:space:]')"
json="$(find why3find.proofs -maxdepth 1 -type f -name '*.json' | wc -l | tr -d '[:space:]')"
if [[ "$coma" != "$json" ]]; then
  echo "check_status_claims: verif .coma count ($coma) != why3find.proofs .json count ($json)"
  issues=$((issues + 1))
fi
for f in README.md verif/README.md doc/TCB-BOUNDARIES.md doc/BRIDGE-MAP.md doc/VALIDATION-THRESHOLDS.md; do
  if ! grep -q "${coma}/${coma}" "$f"; then
    echo "check_status_claims: $f does not claim ${coma}/${coma} Creusot proofs"
    issues=$((issues + 1))
  fi
done

cwarn="$(grep -E '^EXPECTED_TOTAL=' scripts/check_creusot_warnings.sh | cut -d= -f2)"
for f in README.md verif/README.md doc/TCB-BOUNDARIES.md doc/BRIDGE-MAP.md doc/VALIDATION-THRESHOLDS.md; do
  if ! grep -q "${cwarn}/${cwarn}" "$f"; then
    echo "check_status_claims: $f does not state ${cwarn}/${cwarn} Creusot warnings"
    issues=$((issues + 1))
  fi
done

# 6. CUDA .cu kernel file count vs docs.
cu="$(find crates -type f -path '*/kernels/*.cu' | wc -l | tr -d '[:space:]')"
for f in README.md doc/TCB-BOUNDARIES.md doc/BRIDGE-MAP.md doc/VALIDATION-THRESHOLDS.md; do
  if ! grep -q "${cu}/${cu}" "$f"; then
    echo "check_status_claims: $f does not claim ${cu}/${cu} CUDA .cu kernels"
    issues=$((issues + 1))
  fi
done

if [[ "$issues" -gt 0 ]]; then
  echo "check_status_claims: $issues drifted claim(s)" >&2
  exit 1
fi
echo "check_status_claims: OK (qed=$qed theorems=$theorems kani=$kani rows=$rows coma=$coma json=$json cwarn=$cwarn cu=$cu)"
