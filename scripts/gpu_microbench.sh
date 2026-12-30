#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# GPU microbenchmark & ptxas spill/register harness for atome-astro (Stars, BH, Galaxy).
set -euo pipefail

log_info() { printf '%s [INFO] %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*" >&2; }
log_warn() { printf '%s [WARN] %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*" >&2; }
log_err()  { printf '%s [ERROR] %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*" >&2; }
trap 'rc=$?; log_err "exit=${rc} line=${LINENO} cmd=${BASH_COMMAND}"' ERR

usage() {
  cat <<'EOF'
Usage:
  scripts/gpu_microbench.sh [options]

Options:
  --suite <list>      all (default) | ptx | stars | bh | galaxy
  --res <WxH>         Stars kernel microbench resolution (default: 1920x1080)
  --also-4k           Also run a 3840x2160 Stars kernel microbench pass
  --warmup <N>        Warmup launches per kernel (default: 3)
  --iters <N>         Timed launches per kernel (default: 10)
  --out-dir <DIR>     Output directory (default: export/gpu_microbench/<timestamp>)
  --compare <CSV>     Optional baseline CSV to compute speedup deltas
  --skip-build        Skip cargo --features cuda release build
  --dry-run           Print planned commands without executing GPU builds/runs
  -h, --help          Show this help message
EOF
}

SUITE="all"
RES="1920x1080"
ALSO_4K=0
WARMUP=3
ITERS=10
OUT_DIR=""
COMPARE_CSV=""
SKIP_BUILD=0
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help)
      usage
      exit 0
      ;;
    --suite)
      [[ $# -ge 2 ]] || { echo "error: --suite requires a value" >&2; exit 2; }
      SUITE="$2"
      shift 2
      ;;
    --res)
      [[ $# -ge 2 ]] || { echo "error: --res requires WxH" >&2; exit 2; }
      RES="$2"
      shift 2
      ;;
    --also-4k)
      ALSO_4K=1
      shift
      ;;
    --warmup)
      [[ $# -ge 2 ]] || { echo "error: --warmup requires an integer" >&2; exit 2; }
      WARMUP="$2"
      shift 2
      ;;
    --iters)
      [[ $# -ge 2 ]] || { echo "error: --iters requires an integer" >&2; exit 2; }
      ITERS="$2"
      shift 2
      ;;
    --out-dir)
      [[ $# -ge 2 ]] || { echo "error: --out-dir requires a path" >&2; exit 2; }
      OUT_DIR="$2"
      shift 2
      ;;
    --compare)
      [[ $# -ge 2 ]] || { echo "error: --compare requires a CSV path" >&2; exit 2; }
      COMPARE_CSV="$2"
      shift 2
      ;;
    --skip-build)
      SKIP_BUILD=1
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    *)
      echo "error: unknown flag '$1'" >&2
      usage >&2
      exit 2
      ;;
  esac
done

case "${SUITE}" in
  all|ptx|stars|bh|galaxy) ;;
  *)
    echo "error: --suite must be one of all|ptx|stars|bh|galaxy" >&2
    exit 2
    ;;
esac

if [[ ! "${RES}" =~ ^([0-9]+)x([0-9]+)$ ]]; then
  echo "error: --res must match WxH (got '${RES}')" >&2
  exit 2
fi
WIDTH="${BASH_REMATCH[1]}"
HEIGHT="${BASH_REMATCH[2]}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

STAMP="$(date -u +%Y%m%d_%H%M%S)"
if [[ -z "${OUT_DIR}" ]]; then
  OUT_DIR="${REPO_ROOT}/export/gpu_microbench/${STAMP}"
fi

CARGO_CMD=(cargo)
if [[ -n "${CARGO_TOOLCHAIN:-}" ]]; then
  CARGO_CMD=(cargo "+${CARGO_TOOLCHAIN}")
fi
TARGET_RELEASE="${CARGO_TARGET_DIR:-${REPO_ROOT}/target}/release"

GPU_NAME="unknown"
SM_ARCH="sm_80"
VRAM_MIB="0"
DRIVER_VER="unknown"
CLOCKS="unknown"
if command -v nvidia-smi >/dev/null 2>&1; then
  GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1 || echo unknown)"
  CAP="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 || echo 8.0)"
  SM_ARCH="sm_${CAP//./}"
  VRAM_MIB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 || echo 0)"
  DRIVER_VER="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -n 1 || echo unknown)"
  CLOCKS="$(nvidia-smi --query-gpu=clocks.sm,clocks.mem --format=csv,noheader | head -n 1 || echo unknown)"
fi

if [[ "${DRY_RUN}" -eq 1 ]]; then
  echo "=== DRY RUN: atome-astro GPU microbench ==="
  echo "suite=${SUITE} res=${WIDTH}x${HEIGHT} also_4k=${ALSO_4K} warmup=${WARMUP} iters=${ITERS}"
  echo "gpu=${GPU_NAME} arch=${SM_ARCH} vram_mib=${VRAM_MIB} driver=${DRIVER_VER}"
  echo "out_dir=${OUT_DIR}"
  echo "cargo=${CARGO_CMD[*]}"
  if [[ "${SUITE}" == "all" || "${SUITE}" == "ptx" ]]; then
    echo "[ptx] nvcc -cubin -Xptxas=-v -arch=${SM_ARCH} --fmad=false --ftz=false --prec-div=true --prec-sqrt=true crates/atome-astro-*/kernels/*.cu (assert 0 spill)"
  fi
  if [[ "${SKIP_BUILD}" -eq 0 && "${SUITE}" != "ptx" ]]; then
    echo "[build] ${CARGO_CMD[*]} build --release --features cuda -p atome-astro-rt -p atome-astro-galaxy -p atome-astro-stars"
  fi
  if [[ "${SUITE}" == "all" || "${SUITE}" == "stars" ]]; then
    echo "[stars] ${TARGET_RELEASE}/atome-stars --mode microbench --gpu --width ${WIDTH} --height ${HEIGHT} --warmup ${WARMUP} --iters ${ITERS} --out-dir ${OUT_DIR}"
    if [[ "${ALSO_4K}" -eq 1 ]]; then
      echo "[stars_4k] ${TARGET_RELEASE}/atome-stars --mode microbench --gpu --width 3840 --height 2160 --warmup ${WARMUP} --iters ${ITERS} --out-dir ${OUT_DIR}/stars_4k"
    fi
  fi
  if [[ "${SUITE}" == "all" || "${SUITE}" == "bh" ]]; then
    echo "[bh] ${TARGET_RELEASE}/atome-astro --mode bench --gpu --out-dir ${OUT_DIR}"
  fi
  if [[ "${SUITE}" == "all" || "${SUITE}" == "galaxy" ]]; then
    echo "[galaxy] ${TARGET_RELEASE}/atome-galaxy --mode bench --gpu --out-dir ${OUT_DIR}"
  fi
  echo "[report] write ${OUT_DIR}/gpu_microbench_summary.csv & ${OUT_DIR}/GPU_MICROBENCH_REPORT.md"
  exit 0
fi

mkdir -p "${OUT_DIR}"
{
  echo "date=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "git_head=$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
  echo "gpu=${GPU_NAME}"
  echo "arch=${SM_ARCH}"
  echo "vram_mib=${VRAM_MIB}"
  echo "driver=${DRIVER_VER}"
  echo "clocks=${CLOCKS}"
  echo "suite=${SUITE}"
  echo "res=${WIDTH}x${HEIGHT}"
  echo "warmup=${WARMUP}"
  echo "iters=${ITERS}"
} > "${OUT_DIR}/env.txt"

if [[ "${SUITE}" == "all" || "${SUITE}" == "ptx" ]]; then
  echo "=== [1/5] Hardened nvcc -cubin -Xptxas=-v (${SM_ARCH}, strict 0-spill) ==="
  PTX_TMP="$(mktemp -d)"
  trap 'rm -rf "${PTX_TMP}"' EXIT
  log_info "Starting hardened nvcc -cubin -Xptxas=-v (${SM_ARCH}, strict 0-spill)"
  PTX_LOG="${OUT_DIR}/ptxas_raw.log"
  : > "${PTX_LOG}"
  for cu in crates/atome-astro-*/kernels/*.cu; do
    [[ -f "${cu}" ]] || continue
    echo "--- nvcc ${cu} ---" | tee -a "${PTX_LOG}"
    nvcc -std=c++20 -cubin -Xptxas=-v -arch="${SM_ARCH}" \
      --fmad=false --ftz=false --prec-div=true --prec-sqrt=true \
      "${cu}" -o "${PTX_TMP}/$(basename "${cu%.cu}").cubin" 2>&1 | tee -a "${PTX_LOG}"
  done
  python3 - "${PTX_LOG}" "${OUT_DIR}/ptx_regs.csv" <<'PY'
import csv, re, sys
from pathlib import Path

log_text = Path(sys.argv[1]).read_text()
out_csv = Path(sys.argv[2])
cur_file = ""
cur_fn = ""
rows = []
spills = []
for line in log_text.splitlines():
    m_f = re.match(r"^--- nvcc (\S+) ---$", line)
    if m_f:
        cur_file = m_f.group(1)
        cur_fn = ""
        continue
    m_fn = re.search(r"Compiling entry function '([^']+)'", line)
    if m_fn:
        cur_fn = m_fn.group(1)
        continue
    m_fp = re.search(r"Function properties for (\S+)", line)
    if m_fp:
        cur_fn = m_fp.group(1)
        continue
    m_sp = re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", line)
    if m_sp:
        stack_b, ss, sl = int(m_sp.group(1)), int(m_sp.group(2)), int(m_sp.group(3))
        rows.append([cur_file, cur_fn, "", stack_b, ss, sl])
        if ss > 0 or sl > 0:
            spills.append((cur_file, cur_fn, ss, sl))
        continue
    m_reg = re.search(r"Used (\d+) registers", line)
    if m_reg and rows and rows[-1][1] == cur_fn and rows[-1][2] == "":
        rows[-1][2] = int(m_reg.group(1))

with out_csv.open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["file", "entry", "regs", "stack_bytes", "spill_stores", "spill_loads"])
    w.writerows(rows)

if spills:
    print(f"CUBIN_SPILL_CHECK=FAIL ({spills})", file=sys.stderr)
    sys.exit(1)
print(f"CUBIN_SPILL_CHECK=PASS ({len(rows)} functions, 0 bytes spill)")
PY
fi

if [[ "${SKIP_BUILD}" -eq 0 && "${SUITE}" != "ptx" ]]; then
  echo "=== [2/5] Build release --features cuda binaries ==="
  "${CARGO_CMD[@]}" build --release --features cuda \
    -p atome-astro-rt -p atome-astro-galaxy -p atome-astro-stars
fi

if [[ "${SUITE}" == "all" || "${SUITE}" == "stars" ]]; then
  echo "=== [3/5] Track E Stars GPU kernel-only microbench (${WIDTH}x${HEIGHT}) ==="
  "${TARGET_RELEASE}/atome-stars" --mode microbench --gpu \
    --width "${WIDTH}" --height "${HEIGHT}" \
    --warmup "${WARMUP}" --iters "${ITERS}" \
    --out-dir "${OUT_DIR}" | tee "${OUT_DIR}/stars_microbench.log"
  if [[ "${ALSO_4K}" -eq 1 ]]; then
    echo "=== [3b/5] Track E Stars GPU kernel-only microbench (3840x2160) ==="
    mkdir -p "${OUT_DIR}/stars_4k"
    "${TARGET_RELEASE}/atome-stars" --mode microbench --gpu \
      --width 3840 --height 2160 \
      --warmup "${WARMUP}" --iters "${ITERS}" \
      --out-dir "${OUT_DIR}/stars_4k" | tee "${OUT_DIR}/stars_microbench_4k.log"
  fi
fi

if [[ "${SUITE}" == "all" || "${SUITE}" == "bh" ]]; then
  echo "=== [4/5] Black Hole GPU benchmark suite ==="
  "${TARGET_RELEASE}/atome-astro" --mode bench --gpu \
    --out-dir "${OUT_DIR}" | tee "${OUT_DIR}/bh_gpu_bench.log"
fi

if [[ "${SUITE}" == "all" || "${SUITE}" == "galaxy" ]]; then
  echo "=== [5/5] Galaxy GPU benchmark suite ==="
  "${TARGET_RELEASE}/atome-galaxy" --mode bench --gpu \
    --out-dir "${OUT_DIR}" | tee "${OUT_DIR}/galaxy_gpu_bench.log"
fi

python3 - "${OUT_DIR}" "${GPU_NAME}" "${SM_ARCH}" "${VRAM_MIB}" "${COMPARE_CSV}" <<'PY'
import csv, sys
from pathlib import Path

out_dir = Path(sys.argv[1])
gpu, arch, vram = sys.argv[2], sys.argv[3], sys.argv[4]
compare_path = Path(sys.argv[5]) if sys.argv[5] else None

baseline = {}
if compare_path and compare_path.exists():
    with compare_path.open() as f:
        for r in csv.DictReader(f):
            key = (r.get("suite", ""), r.get("name", ""), r.get("dims", ""))
            try:
                baseline[key] = float(r.get("median_ms", "0"))
            except ValueError:
                pass

summary_rows = []
md = [
    "# `atome-astro` GPU Microbenchmark Report",
    "",
    f"- **GPU:** `{gpu}` (`{arch}`, `{vram} MiB` VRAM)",
    "",
]

ptx_csv = out_dir / "ptx_regs.csv"
if ptx_csv.exists():
    md += [
        "## `ptxas` Register & Spill Audit",
        "",
        "| File | Entry | Regs | Stack (B) | Spill S/L |",
        "| :--- | :--- | ---: | ---: | :---: |",
    ]
    with ptx_csv.open() as f:
        for r in csv.DictReader(f):
            if r["regs"] == "":
                continue
            md.append(
                f"| `{r['file']}` | `{r['entry']}` | {r['regs']} | "
                f"{r['stack_bytes']} | {r['spill_stores']}/{r['spill_loads']} |"
            )
    md.append("")

for label, csv_file in [
    ("Track E Stars Kernel-Only Microbench", out_dir / "stars_gpu_microbench.csv"),
    ("Track E Stars Kernel-Only Microbench (4K)", out_dir / "stars_4k" / "stars_gpu_microbench.csv"),
]:
    if not csv_file.exists():
        continue
    md += [
        f"## {label}",
        "",
        "| Workload | Kernel | Dims | Min (ms) | Median (ms) | P95 (ms) | Thr (mrays/s) | D2H (ms / GB/s) | Est. 18K (s) | Speedup |",
        "| :--- | :--- | :---: | ---: | ---: | ---: | ---: | :---: | ---: | :---: |",
    ]
    with csv_file.open() as f:
        for r in csv.DictReader(f):
            dims = f"{r['width']}x{r['height']}"
            med = float(r["median_ms"])
            key = ("stars", r["name"], dims)
            spd = f"{baseline[key] / med:.2f}x" if key in baseline and med > 0 else "—"
            summary_rows.append(["stars", r["name"], dims, r["median_ms"], r["thr_mrays_s"], "mrays/s"])
            md.append(
                f"| `{r['name']}` | `{r['kernel']}` | {dims} | "
                f"{float(r['min_ms']):.3f} | {med:.3f} | {float(r['p95_ms']):.3f} | "
                f"{float(r['thr_mrays_s']):.4f} | {float(r['d2h_ms']):.3f} / {float(r['d2h_gb_s']):.2f} | "
                f"{float(r['est_18k_s']):.2f} | {spd} |"
            )
    md.append("")

bh_csv = out_dir / "bench_blackhole.csv"
if bh_csv.exists():
    md += [
        "## Black Hole Suite (`bench_blackhole.csv`)",
        "",
        "| Benchmark | Backend | Dims | SPP | Steps | Wall (ms) | Throughput |",
        "| :--- | :---: | :---: | ---: | ---: | ---: | ---: |",
    ]
    with bh_csv.open() as f:
        for r in csv.DictReader(f):
            dims = f"{r['width']}x{r['height']}"
            if r["backend"] == "gpu":
                summary_rows.append(["bh", r["name"], dims, r["wall_ms"], r["throughput"], r["unit"]])
            md.append(
                f"| `{r['name']}` | {r['backend']} | {dims} | {r['spp']} | "
                f"{r['max_steps']} | {float(r['wall_ms']):.2f} | "
                f"{float(r['throughput']):.4f} {r['unit']} |"
            )
    md.append("")

gal_csv = out_dir / "bench_galaxy.csv"
if gal_csv.exists():
    md += [
        "## Galaxy Suite (`bench_galaxy.csv`)",
        "",
        "| Benchmark | Backend | N | Steps | ms/step | Throughput |",
        "| :--- | :---: | ---: | ---: | ---: | ---: |",
    ]
    with gal_csv.open() as f:
        for r in csv.DictReader(f):
            if r["backend"] == "gpu":
                summary_rows.append(["galaxy", r["name"], f"n={r['particles']}", r["ms_per_step"], r["throughput"], r["unit"]])
            md.append(
                f"| `{r['name']}` | {r['backend']} | {r['particles']} | {r['steps']} | "
                f"{float(r['ms_per_step']):.2f} | {float(r['throughput']):.3f} {r['unit']} |"
            )
    md.append("")

with (out_dir / "gpu_microbench_summary.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["suite", "name", "dims", "median_ms", "throughput", "unit"])
    w.writerows(summary_rows)

report_path = out_dir / "GPU_MICROBENCH_REPORT.md"
report_path.write_text("\n".join(md) + "\n")
print(report_path.read_text())
PY
