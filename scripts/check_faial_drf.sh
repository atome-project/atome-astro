#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Runs Faial static data-race-freedom (DRF) verification across every CUDA
# kernel source under crates/*/kernels/*.cu.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

cu_files=()
while IFS= read -r f; do
  cu_files+=("${f}")
done < <(find "${ROOT_DIR}/crates" -type f -path '*/kernels/*.cu' | sort)

if [[ "${#cu_files[@]}" -eq 0 ]]; then
  echo "error: no .cu files found under '${ROOT_DIR}/crates/*/kernels'" >&2
  exit 1
fi

# Data-dependent indirect-index/bijection kernels whose write disjointness
# depends on runtime input invariants (unique radix offsets, Morton/gas
# permutations, tiled 8x8x4 voxel bijection, compacted active-ray queues,
# Karras tree topology, level disjointness). Verified with `--find-true-dr`
# (zero CIDI true alarms, zero shared-memory races, zero parse errors); all
# other kernels run strict zero-flag `faial-drf` (zero CIDI & CIDD).
CIDD_LBVH_KERNELS=(
  "galaxy_radix_scatter"
  "galaxy_lbvh_init_parents"
  "galaxy_lbvh_aabb_merge"
  "galaxy_lbvh_merge_depth"
  "galaxy_lbvh_merge_h_depth"
  "galaxy_lbvh_quad_merge_depth_f32"
)
CIDD_SPH_KERNELS=(
  "galaxy_sph_density_h"
  "galaxy_sph_forces"
)
CIDD_TREE_KERNELS=(
  "galaxy_tree_accel"
  "galaxy_tree_accel_quad_f32"
)
CIDD_VOLRT_KERNELS=(
  "galaxy_volrt_deposit"
)
CIDD_KERR_KERNELS=(
  "grrt_kerr_step"
)
CIDD_WOODCOCK_KERNELS=(
  "grrt_woodcock_step"
)

if command -v faial-drf >/dev/null 2>&1; then
  failed=0
  total_strict_files=0
  total_strict_split=0
  total_true_dr=0

  run_split_file() {
    local f="$1"
    local rel="$2"
    shift 2
    local true_dr_kernels=("$@")

    echo "==> faial-drf --list-kernels ${rel}"
    local listed=()
    local k
    while IFS= read -r k; do
      if [[ -n "${k}" ]]; then
        listed+=("${k}")
      fi
    done < <(faial-drf --list-kernels "${f}")
    if [[ "${#listed[@]}" -eq 0 ]]; then
      echo "FAIL: faial-drf --list-kernels returned empty for ${rel}" >&2
      failed=1
      return
    fi

    local req found
    for req in "${true_dr_kernels[@]}"; do
      found=0
      for k in "${listed[@]}"; do
        if [[ "${k}" == "${req}" ]]; then
          found=1
          break
        fi
      done
      if [[ "${found}" -ne 1 ]]; then
        echo "FAIL: stale true-DR kernel entry '${req}' not in ${rel}" >&2
        failed=1
      fi
    done

    local is_true_dr item
    for k in "${listed[@]}"; do
      is_true_dr=0
      for item in "${true_dr_kernels[@]}"; do
        if [[ "${item}" == "${k}" ]]; then
          is_true_dr=1
          break
        fi
      done
      if [[ "${is_true_dr}" -eq 1 ]]; then
        echo "==> faial-drf --find-true-dr --kernel ${k} ${rel}"
        if ! faial-drf --find-true-dr --kernel "${k}" "${f}"; then
          echo "FAIL: faial-drf --find-true-dr rejected ${rel}:${k}" >&2
          failed=1
        else
          total_true_dr=$((total_true_dr + 1))
        fi
      else
        echo "==> faial-drf --kernel ${k} ${rel}"
        if ! faial-drf --kernel "${k}" "${f}"; then
          echo "FAIL: faial-drf rejected ${rel}:${k}" >&2
          failed=1
        else
          total_strict_split=$((total_strict_split + 1))
        fi
      fi
    done
  }

  for f in "${cu_files[@]}"; do
    rel="${f#"${ROOT_DIR}/"}"
    case "${rel}" in
      "crates/atome-astro-galaxy/kernels/galaxy_lbvh_build.cu")
        run_split_file "${f}" "${rel}" "${CIDD_LBVH_KERNELS[@]}"
        ;;
      "crates/atome-astro-galaxy/kernels/galaxy_sph.cu")
        run_split_file "${f}" "${rel}" "${CIDD_SPH_KERNELS[@]}"
        ;;
      "crates/atome-astro-galaxy/kernels/galaxy_tree.cu")
        run_split_file "${f}" "${rel}" "${CIDD_TREE_KERNELS[@]}"
        ;;
      "crates/atome-astro-galaxy/kernels/galaxy_volrt.cu")
        run_split_file "${f}" "${rel}" "${CIDD_VOLRT_KERNELS[@]}"
        ;;
      "crates/atome-astro-rt/kernels/grrt_kerr.cu")
        run_split_file "${f}" "${rel}" "${CIDD_KERR_KERNELS[@]}"
        ;;
      "crates/atome-astro-rt/kernels/grrt_woodcock.cu")
        run_split_file "${f}" "${rel}" "${CIDD_WOODCOCK_KERNELS[@]}"
        ;;
      *)
        echo "==> faial-drf ${rel}"
        if ! faial-drf "${f}"; then
          echo "FAIL: faial-drf rejected ${rel}" >&2
          failed=1
        else
          total_strict_files=$((total_strict_files + 1))
        fi
        ;;
    esac
  done
  if [[ "${failed}" -ne 0 ]]; then
    exit 1
  fi
  echo "PASS: faial-drf verified ${#cu_files[@]} CUDA kernel file(s) (${total_strict_files}/${#cu_files[@]} strict files + ${total_strict_split} strict & ${total_true_dr} --find-true-dr in split files)."
  exit 0
fi

if [[ "${ATOME_REQUIRE_FAIAL:-0}" == "1" ]]; then
  echo "error: faial-drf not found in PATH and ATOME_REQUIRE_FAIAL=1" >&2
  exit 1
fi

errors=0
for f in "${cu_files[@]}"; do
  rel="${f#"${ROOT_DIR}/"}"
  if grep -nE '^[[:space:]]*#[[:space:]]*include\b' "${f}" >/dev/null; then
    echo "FAIL: ${rel} contains #include (must remain header-free for NVRTC)" >&2
    errors=1
  fi
  if grep -nE '\batomicAdd\s*\(' "${f}" >/dev/null; then
    echo "FAIL: ${rel} calls atomicAdd (forbidden by deterministic GPU contract)" >&2
    errors=1
  fi
  open_cnt="$(grep -c '/\*@' "${f}" || true)"
  close_cnt="$(grep -c '@\*/' "${f}" || true)"
  if [[ "${open_cnt}" -eq 0 ]]; then
    echo "FAIL: ${rel} missing Faial DRF annotations (/*@ ... @*/)" >&2
    errors=1
  elif [[ "${open_cnt}" -ne "${close_cnt}" ]]; then
    echo "FAIL: ${rel} unbalanced Faial DRF annotations (open=${open_cnt}, close=${close_cnt})" >&2
    errors=1
  else
    echo "OK   ${rel} (header-free, zero atomicAdd, ${open_cnt} Faial annotation block(s))"
  fi
done

if [[ "${errors}" -ne 0 ]]; then
  exit 1
fi

echo "NOTE: faial-drf not installed locally; skipped live DRF solver."
echo "      Verified header-free NVRTC cleanliness, zero atomicAdd, and /*@...@*/ annotations across ${#cu_files[@]} .cu file(s)."
echo "      Run with ghcr.io/atome-project/faial-drf:2026.12 (ATOME_REQUIRE_FAIAL=1) for full DRF proof."
