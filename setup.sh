#!/usr/bin/env bash
# AV-Sync omni project — resource setup. Run in Git Bash from the project root.
# Idempotent: re-running skips anything already present.
set -u

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
mkdir -p data models repos

say() { printf '\n\033[1;36m==> %s\033[0m\n' "$*"; }
have() { command -v "$1" >/dev/null 2>&1; }

clone() { # clone <url> <dir>
  if [ -d "repos/$2/.git" ]; then echo "skip clone $2 (exists)"; else
    git clone --depth 1 "$1" "repos/$2"; fi
}

# ---------- 0. conda env ----------
ENV_NAME="video_ai_research"
say "Setting up conda env: $ENV_NAME"
have conda || { echo "ERROR: conda not on PATH. Open an 'Anaconda Prompt' Git Bash, or run 'conda init bash' once."; exit 1; }

CONDA_BASE="$(conda info --base)"
# shellcheck disable=SC1091
source "$CONDA_BASE/etc/profile.d/conda.sh"

if conda env list | grep -qE "^\s*$ENV_NAME\s"; then
  echo "skip create (env $ENV_NAME exists)"
else
  conda create -y -n "$ENV_NAME" python=3.10
fi
conda activate "$ENV_NAME"
echo "active python: $(which python)"

# ---------- 0b. tooling (into the env) ----------
say "Installing Python tools into $ENV_NAME"
python -m pip install -q --upgrade pip
python -m pip install -q modelscope "huggingface_hub[cli]" yt-dlp

if have ffmpeg; then echo "ffmpeg: ok"; else
  echo "WARNING: ffmpeg not found. Needed for the augmentation stage (not for probe)."
  echo "  Install later: winget install Gyan.FFmpeg   (or download static build)"
fi

# ---------- 1. benchmark data (the exam) ----------
say "Downloading AV-SyncBench from ModelScope  (~several GB of clips)"
if [ -d "data/AVSyncBench" ] && [ -n "$(ls -A data/AVSyncBench 2>/dev/null)" ]; then
  echo "skip AVSyncBench (data/AVSyncBench not empty)"
else
  modelscope download --dataset coming245/AVSyncBench --local_dir ./data/AVSyncBench
fi

# ---------- 2. the model ----------
say "Downloading Qwen2.5-Omni-3B  (~7 GB)"
if [ -d "models/Qwen2.5-Omni-3B" ] && [ -n "$(ls -A models/Qwen2.5-Omni-3B 2>/dev/null)" ]; then
  echo "skip Qwen2.5-Omni-3B (already present)"
else
  huggingface-cli download Qwen/Qwen2.5-Omni-3B --local-dir ./models/Qwen2.5-Omni-3B
fi

# ---------- 3. code repos ----------
say "Cloning code repos"
clone https://github.com/QwenLM/Qwen2.5-Omni.git        Qwen2.5-Omni      # model usage/cookbook
clone https://github.com/modelscope/ms-swift.git         ms-swift          # LoRA finetuning harness
clone https://github.com/v-iashin/Synchformer.git        Synchformer       # specialist baseline (later)

# ---------- done ----------
say "Done. Layout:"
echo "  data/AVSyncBench          benchmark (test-only, never train on this)"
echo "  models/Qwen2.5-Omni-3B    model under test"
echo "  repos/Qwen2.5-Omni        usage examples"
echo "  repos/ms-swift            finetuning (fix stage)"
echo "  repos/Synchformer         specialist upper bound (comparison stage)"
echo
echo "Env: conda activate $ENV_NAME"
echo "Next: inspect data/AVSyncBench structure, then design the LLM pairwise-eval."
