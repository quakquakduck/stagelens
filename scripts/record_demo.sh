#!/usr/bin/env bash
# One-command demo footage of StageLens running on the ASUS UGen300 (Hailo-10H).
#
#   scripts/record_demo.sh [--live] [CLIP] [VIEW] [-- extra src/main.py args]
#
#   CLIP  input video        (default samples/clip_A_1m54.mp4)
#   VIEW  split|debug|output (default split; the debug HUD is always on)
#   --live  also show the preview window, so a screen recorder can capture it
#
# Writes out/demo_ugen300_<clip>_<view>.mp4 (original audio kept).
# Python: ~/ugen/venv/bin/python, override with PYTHON=/path/to/python.
# Example: scripts/record_demo.sh --live samples/clip_B_4m06.mp4 debug -- --max-frames 1800
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-$HOME/ugen/venv/bin/python}"

LIVE=0
POS=()
EXTRA=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --live) LIVE=1; shift ;;
        -h|--help) sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        --) shift; EXTRA=("$@"); break ;;
        *) POS+=("$1"); shift ;;
    esac
done
CLIP="${POS[0]:-samples/clip_A_1m54.mp4}"
VIEW="${POS[1]:-split}"
case "$VIEW" in split|debug|output) ;; *) echo "error: VIEW must be split, debug or output (got '$VIEW')" >&2; exit 2 ;; esac

cd "$ROOT"
[[ -f "$CLIP" ]] || { echo "error: clip not found: $CLIP" >&2; exit 2; }
[[ -x "$PYTHON" ]] || { echo "error: python not found: $PYTHON (set PYTHON=...)" >&2; exit 2; }

NAME="$(basename "${CLIP%.*}")"
OUT="out/demo_ugen300_${NAME}_${VIEW}.mp4"
mkdir -p out

echo "=== 1/2  UGen300 device check (hailortcli fw-control identify) ==="
if command -v hailortcli >/dev/null 2>&1; then
    if ! hailortcli fw-control identify 2>&1 | grep -E "Executing on device|Firmware Version|Device Architecture|warning"; then
        echo "error: hailortcli could not identify a Hailo device. Is the UGen300 plugged in?" >&2
        exit 1
    fi
else
    echo "warning: hailortcli not on PATH, skipping device check" >&2
fi
echo

SHOW=(--no-show)
[[ $LIVE -eq 1 ]] && SHOW=(--show)

CMD=("$PYTHON" src/main.py --backend hailo --input "$CLIP" --view "$VIEW" --debug
     --output "$OUT" "${SHOW[@]}" "${EXTRA[@]}")
echo "=== 2/2  StageLens on UGen300: ${CMD[*]} ==="
"${CMD[@]}"
echo
echo "demo video -> $ROOT/$OUT"
