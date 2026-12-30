#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Turnkey 5-stage NVIDIA GPU silicon certification harness for atome-astro.
#
# Runs on Colab A100/L4/G4 (or any CUDA-capable host with nvcc + nvidia-smi):
#   Stage 1: Hardened nvcc -cubin --fmad=false --ftz=false --prec-div=true
#            --prec-sqrt=true -Xptxas=-v on ALL 10/10 .cu kernels (0 B spill)
#   Stage 2: ATOME_REQUIRE_GPU=1 cargo test --release --features cuda --workspace
#            (13 live-GPU parity tests covering 10/10 .cu files)
#   Stage 3: 4-tool compute-sanitizer (memcheck, racecheck, synccheck, initcheck)
#            on all 3 CUDA lib test binaries (skip with --skip-sanitize)
#   Stage 4: All 11 quantitative external oracles (--mode verify-oracles)
#   Stage 5: scripts/gpu_microbench.sh --suite all --skip-build (+ --also-4k)
#            and writes cert_summary.csv + SHA256SUMS.

set -euo pipefail

log_info() { printf '%s [INFO] %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*" >&2; }
log_warn() { printf '%s [WARN] %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*" >&2; }
log_err()  { printf '%s [ERROR] %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*" >&2; }
trap 'rc=$?; log_err "exit=${rc} line=${LINENO} cmd=${BASH_COMMAND}"' ERR

DRY_RUN=0
ALSO_4K=0
SKIP_SANITIZE=0
OUT_DIR=""

usage() {
  cat <<'EOF'
Usage: scripts/gpu_silicon_cert.sh [options]

Options:
  --out-dir DIR      Output directory (default: export/gpu_silicon_cert/<UTC>)
  --also-4k          Pass --also-4k to scripts/gpu_microbench.sh
  --skip-sanitize    Skip Stage 3 (4-tool compute-sanitizer)
  --dry-run          Print all 5 stages and validate kernel inventory without GPU
  -h, --help         Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --out-dir)
      OUT_DIR="$2"
      shift 2
      ;;
    --also-4k)
      ALSO_4K=1
      shift
      ;;
    --skip-sanitize)
      SKIP_SANITIZE=1
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "error: unknown flag '$1'" >&2
      usage >&2
      exit 1
      ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

STAMP="$(date -u +%Y%m%d_%H%M%S)"
if [[ -z "${OUT_DIR}" ]]; then
  OUT_DIR="${REPO_ROOT}/export/gpu_silicon_cert/${STAMP}"
fi

KERNELS=(
  "crates/atome-astro-rt/kernels/grrt_woodcock.cu"
  "crates/atome-astro-rt/kernels/grrt_kerr.cu"
  "crates/atome-astro-rt/kernels/grrt_kerr_pol.cu"
  "crates/atome-astro-rt/kernels/postproc_bloom.cu"
  "crates/atome-astro-galaxy/kernels/galaxy_nbody.cu"
  "crates/atome-astro-galaxy/kernels/galaxy_tree.cu"
  "crates/atome-astro-galaxy/kernels/galaxy_lbvh_build.cu"
  "crates/atome-astro-galaxy/kernels/galaxy_sph.cu"
  "crates/atome-astro-galaxy/kernels/galaxy_volrt.cu"
  "crates/atome-astro-stars/kernels/stars_rt.cu"
)

for cu in "${KERNELS[@]}"; do
  if [[ ! -f "${cu}" ]]; then
    echo "error: missing CUDA kernel ${cu}" >&2
    exit 1
  fi
done

NVCC_FLAGS=(
  -std=c++20
  -cubin
  --fmad=false
  --ftz=false
  --prec-div=true
  --prec-sqrt=true
  -Xptxas=-v
)

if [[ "${DRY_RUN}" -eq 1 ]]; then
  echo "=== DRY RUN: atome-astro 5-stage GPU silicon cert ==="
  echo "out_dir=${OUT_DIR}"
  echo "kernels=${#KERNELS[@]}/10 verified present"
  echo "[1/5] nvcc ${NVCC_FLAGS[*]} -arch=sm_<CAP> on all ${#KERNELS[@]} .cu kernels (assert 0 B spill)"
  echo "[2/5] ATOME_REQUIRE_GPU=1 cargo test --release --features cuda --workspace -- --nocapture"
  if [[ "${SKIP_SANITIZE}" -eq 1 ]]; then
    echo "[3/5] SKIPPED (--skip-sanitize)"
  else
    echo "[3/5] compute-sanitizer --tool {memcheck,racecheck,synccheck,initcheck} --error-exitcode=1 on 3 cuda lib test binaries"
  fi
  echo "[4/5] --mode verify-oracles across atome-astro, atome-galaxy, atome-stars -> ${OUT_DIR}/oracles"
  echo "[5/5] scripts/gpu_microbench.sh --suite all --skip-build -> ${OUT_DIR}/microbench (also_4k=${ALSO_4K})"
  echo "=== DRY RUN OK ==="
  exit 0
fi

for tool in nvidia-smi nvcc cargo sha256sum; do
  if ! command -v "${tool}" >/dev/null 2>&1; then
    echo "error: required tool '${tool}' not found in PATH" >&2
    exit 1
  fi
done

GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)"
CAP="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1)"
SM_ARCH="sm_${CAP//./}"
DRIVER_VER="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -n 1)"

mkdir -p "${OUT_DIR}/oracles" "${OUT_DIR}/microbench" "${OUT_DIR}/logs"
SUMMARY_CSV="${OUT_DIR}/cert_summary.csv"
echo "stage,status,gpu,sm_arch,driver,detail" > "${SUMMARY_CSV}"

echo "=== [1/5] Hardened nvcc (${SM_ARCH}, 0-spill check) on ${#KERNELS[@]}/10 kernels ==="
NVCC_LOG="${OUT_DIR}/logs/nvcc_ptxas.log"
: > "${NVCC_LOG}"
CUBIN_DIR="${OUT_DIR}/logs/cubins"
mkdir -p "${CUBIN_DIR}"
for cu in "${KERNELS[@]}"; do
  base="$(basename "${cu}" .cu)"
  echo "--- nvcc ${cu} (${SM_ARCH}) ---" | tee -a "${NVCC_LOG}"
  nvcc "${NVCC_FLAGS[@]}" -arch="${SM_ARCH}" "${cu}" -o "${CUBIN_DIR}/${base}.cubin" 2>&1 | tee -a "${NVCC_LOG}"
done
if grep -E '[1-9][0-9]* bytes spill (stores|loads)' "${NVCC_LOG}"; then
  echo "error: non-zero register spill detected in nvcc -Xptxas=-v output" >&2
  exit 1
fi
echo "1_nvcc_zero_spill,PASS,${GPU_NAME},${SM_ARCH},${DRIVER_VER},${#KERNELS[@]}/10 kernels 0B spill" >> "${SUMMARY_CSV}"

echo "=== [2/5] Live-GPU parity suite (ATOME_REQUIRE_GPU=1) ==="
TEST_LOG="${OUT_DIR}/logs/gpu_tests.log"
ATOME_REQUIRE_GPU=1 cargo test --release --features cuda --workspace -- --nocapture 2>&1 | tee "${TEST_LOG}"
echo "2_live_gpu_tests,PASS,${GPU_NAME},${SM_ARCH},${DRIVER_VER},ATOME_REQUIRE_GPU=1" >> "${SUMMARY_CSV}"

echo "=== [3/5] 4-tool compute-sanitizer ==="
if [[ "${SKIP_SANITIZE}" -eq 1 ]]; then
  echo "Skipping compute-sanitizer (--skip-sanitize)"
  echo "3_compute_sanitizer,SKIP,${GPU_NAME},${SM_ARCH},${DRIVER_VER},skipped_by_flag" >> "${SUMMARY_CSV}"
else
  if ! command -v compute-sanitizer >/dev/null 2>&1; then
    echo "error: compute-sanitizer not found (pass --skip-sanitize to skip)" >&2
    exit 1
  fi
  TEST_BINS=()
  for pkg in atome-astro-rt atome-astro-galaxy atome-astro-stars; do
    bin_path="$(cargo test --release --features cuda -p "${pkg}" --lib --no-run --message-format=json \
      | python3 -c 'import json,sys
for line in sys.stdin:
    try:
        m = json.loads(line)
    except Exception:
        continue
    if m.get("reason") == "compiler-artifact" and m.get("profile", {}).get("test") and m.get("executable"):
        print(m["executable"])' | tail -n 1)"
    if [[ -z "${bin_path}" || ! -x "${bin_path}" ]]; then
      echo "error: could not locate CUDA lib test binary for ${pkg}" >&2
      exit 1
    fi
    TEST_BINS+=("${bin_path}")
  done
  for tool in memcheck racecheck synccheck initcheck; do
    extra_args=()
    if [[ "${tool}" == "racecheck" ]]; then
      extra_args=(--racecheck-report=hazard)
    fi
    for bin_path in "${TEST_BINS[@]}"; do
      bname="$(basename "${bin_path}")"
      echo "--- compute-sanitizer --tool ${tool} ${bname} ---"
      ATOME_REQUIRE_GPU=1 compute-sanitizer --tool "${tool}" ${extra_args[@]+"${extra_args[@]}"} --error-exitcode=1 \
        "${bin_path}" gpu_ --test-threads=1 2>&1 | tee "${OUT_DIR}/logs/cs_${tool}_${bname}.log"
    done
  done
  echo "3_compute_sanitizer,PASS,${GPU_NAME},${SM_ARCH},${DRIVER_VER},4 tools x 3 crates 0 errors" >> "${SUMMARY_CSV}"
fi

echo "=== [4/5] 11 Quantitative External Oracles ==="
cargo run --release --features cuda -p atome-astro-rt --bin atome-astro -- \
  --mode verify-oracles --out-dir "${OUT_DIR}/oracles" 2>&1 | tee "${OUT_DIR}/logs/oracle_bh.log"
cargo run --release --features cuda -p atome-astro-galaxy --bin atome-galaxy -- \
  --mode verify-oracles --out-dir "${OUT_DIR}/oracles" 2>&1 | tee "${OUT_DIR}/logs/oracle_galaxy.log"
cargo run --release --features cuda -p atome-astro-stars --bin atome-stars -- \
  --mode verify-oracles --out-dir "${OUT_DIR}/oracles" 2>&1 | tee "${OUT_DIR}/logs/oracle_stars.log"
echo "4_verify_oracles,PASS,${GPU_NAME},${SM_ARCH},${DRIVER_VER},11/11 oracles PASS" >> "${SUMMARY_CSV}"

echo "=== [5/5] GPU microbenchmark suite ==="
MB_ARGS=(--suite all --skip-build --out-dir "${OUT_DIR}/microbench")
if [[ "${ALSO_4K}" -eq 1 ]]; then
  MB_ARGS+=(--also-4k)
fi
bash "${SCRIPT_DIR}/gpu_microbench.sh" "${MB_ARGS[@]}" 2>&1 | tee "${OUT_DIR}/logs/gpu_microbench.log"
echo "5_gpu_microbench,PASS,${GPU_NAME},${SM_ARCH},${DRIVER_VER},suite=all" >> "${SUMMARY_CSV}"

(
  cd "${OUT_DIR}"
  find . -type f ! -name 'SHA256SUMS' | sort | xargs sha256sum > SHA256SUMS
)
echo "=== GPU SILICON CERT PASS: ${OUT_DIR} ==="
