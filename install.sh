#!/usr/bin/env bash
# AV-Sync omni project — ML stack for the Phase 1 probe. Run AFTER setup.sh.
# Installs torch + the Qwen2.5-Omni inference stack into the conda env, then
# verifies CUDA is live and the model actually loads.
#
#   bash install.sh          install, then verify
#   bash install.sh --check  verify only (no installs)
set -euo pipefail

CHECK_ONLY=0
[ "${1:-}" = "--check" ] && CHECK_ONLY=1

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

say() { printf '\n\033[1;36m==> %s\033[0m\n' "$*"; }
have() { command -v "$1" >/dev/null 2>&1; }

ENV_NAME="video_ai_research"
CUDA_TAG="cu124"          # driver 596.x supports 12.x; cu124 is what current torch wheels target
TRANSFORMERS_VER="4.52.3" # pinned: older versions raise KeyError: 'qwen2_5_omni'

# ---------- 0. activate the env ----------
say "Activating conda env: $ENV_NAME"
have conda || { echo "ERROR: conda not on PATH. Run from an 'Anaconda Prompt'."; exit 1; }
# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENV_NAME"

# Never install into base — a failed activate used to fall through and do exactly that.
case "$(which python)" in
  *"$ENV_NAME"*) echo "python: $(which python)" ;;
  *) echo "ERROR: '$ENV_NAME' not active (python=$(which python)). Run setup.sh first."; exit 1 ;;
esac

# ---------- 1. ffmpeg (Phase 1 dependency, not just Phase 3) ----------
# qwen-omni-utils shells out to ffmpeg to demux audio from the clips, so the probe
# cannot run without it. Not pip-installable; must be on PATH.
say "Checking ffmpeg"
if have ffmpeg; then
  echo "ffmpeg: $(ffmpeg -version 2>/dev/null | head -1)"
else
  echo "ERROR: ffmpeg not found, and qwen-omni-utils needs it to load the benchmark clips."
  echo "  Install it, reopen the shell, and re-run:"
  echo "      winget install Gyan.FFmpeg"
  exit 1
fi

# ---------- 2. the stack ----------
if [ "$CHECK_ONLY" = 0 ]; then
  say "Installing PyTorch ($CUDA_TAG)"
  python -m pip install -q torch torchvision torchaudio \
    --index-url "https://download.pytorch.org/whl/$CUDA_TAG"

  say "Installing Qwen2.5-Omni inference stack"
  # qwen-omni-utils WITHOUT [decord]: decord ships no Windows wheel, so it falls back
  # to torchvision for video decode. Slower, but it works.
  python -m pip install -q \
    "transformers==$TRANSFORMERS_VER" \
    accelerate \
    qwen-omni-utils \
    soundfile librosa av

  # flash-attn is deliberately NOT installed: it needs a CUDA toolchain and routinely
  # fails to build on Windows. Note that Qwen's VRAM table assumes it IS enabled, so
  # expect higher attention memory than the published numbers without it.
fi

# ---------- 3. verify ----------
say "Verifying"
python - <<'PY'
import sys
import torch, transformers
print(f"torch        {torch.__version__}")
print(f"transformers {transformers.__version__}")
print(f"cuda available: {torch.cuda.is_available()}")
if not torch.cuda.is_available():
    sys.exit("ERROR: CUDA not available — torch cannot see the GPU.")
print(f"gpu          {torch.cuda.get_device_name(0)}")
print(f"vram         {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

# The pin exists for this import: it is absent from older transformers.
from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor  # noqa: F401
from qwen_omni_utils import process_mm_info  # noqa: F401
print("qwen2_5_omni classes: ok")
PY

say "Done."
echo "Stack is installed and CUDA is live. The model is NOT loaded yet."
echo "Next: smoke-test one real benchmark clip and watch peak VRAM (16 GB is tight)."
