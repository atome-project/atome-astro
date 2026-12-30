#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Encodes a deterministic sequence of PPM P6 frames produced by `atome-astro`
# into an H.264 MP4, a 6-second short highlight clip, and a palette-optimized
# looping GIF using `ffmpeg`.
#
# Usage:
#   ./scripts/encode_frames.sh <frame_dir> [prefix] [fps]
# Example:
#   ./scripts/encode_frames.sh export/orbit orbit 24

set -euo pipefail

log_info() { printf '%s [INFO] %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*" >&2; }
log_warn() { printf '%s [WARN] %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*" >&2; }
log_err()  { printf '%s [ERROR] %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*" >&2; }
trap 'rc=$?; log_err "exit=${rc} line=${LINENO} cmd=${BASH_COMMAND}"' ERR

if [[ $# -lt 1 ]]; then
  log_err "usage: $0 <frame_dir> [prefix=orbit] [fps=24]"
  exit 2
fi

FRAME_DIR="$1"
PREFIX="${2:-orbit}"
FPS="${3:-24}"

if ! command -v ffmpeg >/dev/null 2>&1; then
  log_err "ffmpeg not found in PATH"
  exit 1
fi

PATTERN="${FRAME_DIR}/${PREFIX}_%04d.ppm"
OUT_MP4="${FRAME_DIR}/${PREFIX}.mp4"
OUT_SHORT="${FRAME_DIR}/${PREFIX}_short_6s.mp4"
OUT_GIF="${FRAME_DIR}/${PREFIX}.gif"

ffmpeg -nostdin -y -framerate "${FPS}" -i "${PATTERN}" \
  -c:v libx264 -pix_fmt yuv420p -crf 16 -preset slow -movflags +faststart \
  "${OUT_MP4}"

ffmpeg -nostdin -y -t 6 -i "${OUT_MP4}" \
  -c:v libx264 -pix_fmt yuv420p -crf 16 -movflags +faststart \
  "${OUT_SHORT}"

ffmpeg -nostdin -y -framerate "${FPS}" -i "${PATTERN}" \
  -vf "scale='min(720,iw)':-2:flags=lanczos,split[s0][s1];[s0]palettegen=stats_mode=diff[p];[s1][p]paletteuse=dither=sierra2_4a" \
  "${OUT_GIF}"

echo "Encoded: ${OUT_MP4}, ${OUT_SHORT}, and ${OUT_GIF}"
