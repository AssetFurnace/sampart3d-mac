#!/usr/bin/env bash
# Native Apple Silicon (MPS + ModernGL) setup for Pointcept/SAMPart3D (MIT).
# Usage: ./setup_mac.sh [--skip-weights]
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$ROOT_DIR/SAMPart3D"
VENV_DIR="$ROOT_DIR/.venv"
CKPT_DIR="$ROOT_DIR/ckpts"

SAMPART3D_COMMIT="6a508d145be5cecd7e80bce6e4248ea7abbd71b7"

SKIP_WEIGHTS=0
for arg in "$@"; do
  case "$arg" in
    --skip-weights) SKIP_WEIGHTS=1 ;;
    -h|--help)
      echo "Usage: ./setup_mac.sh [--skip-weights]"
      exit 0
      ;;
    *)
      echo "Unknown option: $arg" >&2
      exit 1
      ;;
  esac
done

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "Warning: setup_mac.sh is tailored for macOS (Apple Silicon). Continuing anyway..." >&2
fi

if ! command -v git >/dev/null 2>&1; then
  echo "Error: 'git' is required." >&2
  exit 1
fi

echo "=== 1. Clone Pointcept/SAMPart3D (MIT) ==="
if [[ ! -d "$REPO_DIR/.git" ]]; then
  git clone --depth 1 https://github.com/Pointcept/SAMPart3D.git "$REPO_DIR"
  if [[ "$(git -C "$REPO_DIR" rev-parse HEAD)" != "$SAMPART3D_COMMIT" ]]; then
    git -C "$REPO_DIR" fetch --depth 1 origin "$SAMPART3D_COMMIT"
    git -C "$REPO_DIR" checkout "$SAMPART3D_COMMIT"
  fi
fi

echo "=== 2. Apply Apple Silicon MPS compatibility patch ==="
if git -C "$REPO_DIR" apply --check "$ROOT_DIR/patches/sampart3d-mps.patch" 2>/dev/null; then
  git -C "$REPO_DIR" apply "$ROOT_DIR/patches/sampart3d-mps.patch"
  echo "Applied patches/sampart3d-mps.patch"
elif git -C "$REPO_DIR" apply --reverse --check "$ROOT_DIR/patches/sampart3d-mps.patch" 2>/dev/null; then
  echo "patches/sampart3d-mps.patch already applied"
else
  echo "Error: patches/sampart3d-mps.patch could not be applied cleanly." >&2
  exit 1
fi

echo "=== 3. Create Python 3.11 venv & install Mac-compatible packages (no CUDA/Blender deps) ==="
PACKAGES=(
  torch torchvision mlx
  numpy scipy scikit-learn trimesh Pillow matplotlib addict timm
  transformers huggingface_hub opencv-python-headless einops
  yapf termcolor tensorboardX moderngl
)

if command -v uv >/dev/null 2>&1; then
  if [[ ! -d "$VENV_DIR" ]]; then
    uv venv --python 3.11 "$VENV_DIR"
  fi
  # shellcheck disable=SC1091
  source "$VENV_DIR/bin/activate"
  uv pip install "${PACKAGES[@]}"
else
  if ! command -v python3.11 >/dev/null 2>&1; then
    echo "Error: install 'uv' or 'python3.11' first (e.g. brew install uv)." >&2
    exit 1
  fi
  if [[ ! -d "$VENV_DIR" ]]; then
    python3.11 -m venv "$VENV_DIR"
  fi
  # shellcheck disable=SC1091
  source "$VENV_DIR/bin/activate"
  python -m pip install --upgrade pip
  python -m pip install "${PACKAGES[@]}"
fi

if [[ "$SKIP_WEIGHTS" -eq 0 ]]; then
  echo "=== 4. Download PTv3-object weights (~452 MB, MIT) ==="
  mkdir -p "$CKPT_DIR"
  python -c "from sampart3d_runner import download_weights; p = download_weights('$CKPT_DIR'); print('Ready:', p)"
  echo "Note: facebook/sam-vit-huge (~2.4 GB) downloads automatically on first run via Hugging Face."
else
  echo "=== 4. Skipped weight download (--skip-weights) ==="
fi

echo ""
echo "Setup complete!"
echo "Test with: ./run_mac.sh /path/to/model.glb my_run"
