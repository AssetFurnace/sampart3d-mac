#!/usr/bin/env bash
# Run Pointcept/SAMPart3D 3D part segmentation locally on Apple Silicon (MPS).
# Usage: ./run_mac.sh <input.glb|input.obj|input.ply> [run_name] [extra sampart3d_runner.py args...]
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: ./run_mac.sh <input.glb|input.obj|input.ply> [run_name] [--iters 500] [--scales 0.0 0.5 1.0 1.5]" >&2
  exit 1
fi

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="$ROOT_DIR/.venv"

INPUT_ARG="$1"
shift
RUN_NAME="mac_run"
if [[ $# -ge 1 && "$1" != --* ]]; then
  RUN_NAME="$1"
  shift
fi

if [[ ! -d "$VENV_DIR" ]]; then
  echo "Error: .venv not found. Run ./setup_mac.sh first." >&2
  exit 1
fi

if [[ "$INPUT_ARG" = /* ]]; then
  INPUT_PATH="$INPUT_ARG"
else
  INPUT_PATH="$(cd "$(dirname "$INPUT_ARG")" && pwd)/$(basename "$INPUT_ARG")"
fi

if [[ ! -f "$INPUT_PATH" ]]; then
  echo "Error: Input file not found: $INPUT_PATH" >&2
  exit 1
fi

# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"

OUT_DIR="$ROOT_DIR/results/$RUN_NAME"
python "$ROOT_DIR/sampart3d_runner.py" "$INPUT_PATH" --out "$OUT_DIR" "$@"
