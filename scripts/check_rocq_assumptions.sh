#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Print Assumptions audit on all proved Layer 1 AtomeAstro theorems.
set -euo pipefail
cd "$(dirname "$0")/.."
ROCQ_SWITCH="${ROCQ_SWITCH:-atome-rocq}"

if command -v rocq >/dev/null 2>&1; then
  ROCQ=(rocq)
elif command -v opam >/dev/null 2>&1 \
    && grep -qx "$ROCQ_SWITCH" <<< "$(opam switch list --color=never --short 2>/dev/null || true)"; then
  ROCQ=(opam exec --switch="$ROCQ_SWITCH" -- rocq)
else
  if [[ "${ATOME_REQUIRE_ROCQ:-0}" == "1" ]]; then
    echo "error: rocq not found (ATOME_REQUIRE_ROCQ=1)" >&2
    exit 1
  fi
  echo "note: rocq not found; skipping assumptions audit"
  exit 0
fi

VO_DIR=rocq/_build/default/theories
if [[ ! -d "$VO_DIR" ]] || ! ls "$VO_DIR"/*.vo >/dev/null 2>&1; then
  echo "error: no compiled theories in $VO_DIR; run 'make rocq' first" >&2
  exit 1
fi

CLOSED_THEOREMS=(
  "L1_Astro_Morton morton_code_3d_lt_2_63"
  "L1_Astro_Morton morton_encode_deterministic"
  "L1_Astro_Morton morton_decode_encode_roundtrip"
  "L1_Astro_Morton morton_code_3d_injective"
  "L1_Astro_Morton witness_morton_roundtrip"
  "L1_Astro_Morton lbvh_traversal_terminates"
  "L1_Astro_Morton lbvh_subtree_disjoint"
  "L1_Astro_Reduction astro_two_pass_cta_arrival_independent"
  "L1_Astro_Reduction astro_two_pass_canonical_arrival_independent"
  "L1_Astro_Reduction witness_astro_cta_perm"
)

REAL_THEOREMS=(
  "L1_Astro_Leapfrog kdk_time_reversible"
  "L1_Astro_Leapfrog kdk_volume_preserving"
  "L1_Astro_Leapfrog cfl_dt_positive"
  "L1_Astro_Sph wendland_c2_nonneg"
  "L1_Astro_Sph wendland_c2_compact_boundary"
  "L1_Astro_Sph wendland_c2_deriv_nonpos"
  "L1_Astro_Sph balsara_bounded"
  "L1_Astro_Sph sph_pairwise_momentum_conserved"
  "L1_Astro_Majorant cardelli_extinction_ordering"
  "L1_Astro_Majorant chromatic_majorant_dominates"
  "L1_Astro_Majorant woodcock_accept_prob_in_unit"
  "L1_Astro_Majorant woodcock_effective_rate_unbiased"
  "L1_Astro_Majorant woodcock_accept_b64_in_unit"
  "L1_Astro_Majorant woodcock_accept_b64_rel_error"
  "L1_Astro_Majorant witness_woodcock_accept_half"
  "L1_Astro_KerrPol kerr_horizon_real_and_ge_mass"
  "L1_Astro_KerrPol ks_metric_symmetric"
  "L1_Astro_KerrPol ks_null_vector_self_orthogonal"
  "L1_Astro_KerrPol ks_spatial_l_unit_norm"
  "L1_Astro_KerrPol ks_full_l_self_orthogonal"
  "L1_Astro_KerrPol faraday_rotation_preserves_linear_pol"
  "L1_Astro_KerrPol faraday_rotation_preserves_stokes_physical"
  "L1_Astro_KerrPol penrose_walker_gauge_invariant"
  "L1_Astro_KerrPol penrose_walker_norm_sq_factorized"
  "L1_Astro_KerrPol penrose_walker_self_vanishes"
  "L1_Astro_V032 quadrupole_symmetric_and_traceless"
  "L1_Astro_V032 quadrupole_sum_traceless"
  "L1_Astro_V032 doppler_factor_positive"
  "L1_Astro_V032 doppler_approaching_exceeds_receding"
  "L1_Astro_V032 periodic_min_image_norm_bound"
  "L1_Astro_V032 sph_ideal_pressure_nonneg"
  "L1_Astro_V032 sph_polytrope_pressure_nonneg"
  "L1_Astro_V034_Stars tov_dp_dr_negative"
  "L1_Astro_V034_Stars tov_gr_exceeds_newtonian"
  "L1_Astro_V034_Stars schwarzschild_redshift_gt_one"
  "L1_Astro_V034_Stars tde_fallback_rate_monotone_decreasing"
  "L1_Astro_V034_Stars bateman_ni56_chain_mass_conserved"
  "L1_Astro_V034_Stars sobolev_escape_prob_unit_interval"
  "L1_Astro_V034_Stars bipolar_chimney_bounded"
  "L1_Astro_V034_Stars limb_darkening_monotone_bounded"
  "L1_Astro_V034_Stars relativistic_doppler_factor_positive"
  "L1_Astro_V034_Stars cram16_shifted_solve_mass_invariant"
  "L1_Astro_V034_Stars cram16_ipf_real_step_mass_scaling"
  "L1_Astro_V034_Stars cram16_stiff_resolvent_nonsingular"
  "L1_Astro_Reduction astro_b64_plus_rel_error"
  "L1_Astro_Reduction astro_pass1_f64_error_bound"
  "L1_Astro_Reduction astro_two_pass_f64_error_bound"
  "L1_Astro_Reduction astro_two_pass_f64_cta_perm_independent"
  "L1_Astro_Reduction witness_astro_two_pass_f64_value"
  "L1_Astro_Reduction witness_astro_two_pass_error_bound_nonvac"
)

TMP_V="$(mktemp /tmp/astro_assumptions_XXXXXX.v)"
trap 'rm -f "$TMP_V"' EXIT
{
  for entry in "${CLOSED_THEOREMS[@]}" "${REAL_THEOREMS[@]}"; do
    mod="${entry%% *}"
    echo "From AtomeAstro Require Import ${mod}."
  done | sort -u
  for entry in "${CLOSED_THEOREMS[@]}" "${REAL_THEOREMS[@]}"; do
    mod="${entry%% *}"
    thm="${entry##* }"
    echo "Print Assumptions ${mod}.${thm}."
  done
} > "$TMP_V"

out="$("${ROCQ[@]}" compile -Q "$VO_DIR" AtomeAstro "$TMP_V" 2>&1)" || {
  echo "$out" >&2
  exit 1
}

python3 - "$out" "${#CLOSED_THEOREMS[@]}" "${#REAL_THEOREMS[@]}" <<'PY'
import sys

out = sys.argv[1]
n_closed = int(sys.argv[2])
n_real = int(sys.argv[3])
total = n_closed + n_real

ALLOWED_STDLIB_PREFIXES = (
    "ClassicalDedekindReals.",
    "Classical_Prop.",
    "Classical_Pred_Type.",
    "FunctionalExtensionality.",
    "IndefiniteDescription.",
    "ProofIrrelevance.",
    "Choice.",
    "Epsilon.",
    "RelationalChoice.",
    "Logic.",
    "Stdlib.Reals.",
    "Coq.Reals.",
    "Stdlib.Logic.",
    "Coq.Logic.",
)

ALLOWED_EXACT = {
    "classic",
    "functional_extensionality_dep",
    "constructive_indefinite_description",
    "sig_forall_dec",
    "sig_not_dec",
    "dependent_unique_choice",
    "proof_irrelevance",
}

def classify(name: str) -> str:
    if name.startswith("AtomeAstro."):
        return "FORBIDDEN"
    if name in ALLOWED_EXACT or name.startswith(ALLOWED_STDLIB_PREFIXES):
        return "OK-STDLIB"
    if any(tok in name for tok in (
        "ClassicalDedekindReals",
        "functional_extensionality",
        "constructive_indefinite_description",
        "sig_forall_dec",
        "sig_not_dec",
        "proof_irrelevance",
    )):
        return "OK-STDLIB"
    return "FORBIDDEN"

blocks = []
cur = None
for line in out.splitlines():
    s = line.strip()
    if s == "Closed under the global context":
        blocks.append(("closed", []))
        cur = None
    elif s.startswith("Axioms:"):
        cur = []
        blocks.append(("axioms", cur))
    elif cur is not None and s:
        if not line[0].isspace() and ":" in s:
            ax = s.split(":", 1)[0].strip()
            if ax.replace("_", "").replace(".", "").isalnum():
                cur.append(ax)

if len(blocks) != total:
    print(f"error: expected {total} assumption blocks, got {len(blocks)}", file=sys.stderr)
    sys.exit(1)

issues = 0
for i, (kind, axs) in enumerate(blocks):
    if i < n_closed:
        if kind != "closed":
            print(f"error: closed theorem #{i} has axioms: {axs}", file=sys.stderr)
            issues += 1
    else:
        for ax in axs:
            if classify(ax) != "OK-STDLIB":
                print(f"error: real theorem #{i} uses forbidden axiom: {ax}", file=sys.stderr)
                issues += 1

if issues:
    sys.exit(1)
print(f"check_rocq_assumptions: OK ({n_closed} closed + {n_real} stdlib-classical-R = {total} theorems)")
PY
