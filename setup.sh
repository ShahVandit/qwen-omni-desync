#!/usr/bin/env bash
# AV-Sync omni project — asset setup: conda env, benchmark, model, code repos.
# The ML stack (torch/transformers/...) is install.sh — run this first, that second.
# Idempotent: re-running skips anything already present and resumes partial downloads.
#
#   bash setup.sh          Phase 1 (probe) only: env, benchmark, model, Qwen cookbook.
#   bash setup.sh --later  Additionally fetch Phase 3/5 assets (ms-swift, Synchformer, yt-dlp).
set -euo pipefail

LATER=0
[ "${1:-}" = "--later" ] && LATER=1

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
  # conda-forge only: the defaults channels demand an interactive ToS accept, which
  # dies with CondaToSNonInteractiveError under a script.
  conda create -y -n "$ENV_NAME" -c conda-forge --override-channels python=3.10
fi
conda activate "$ENV_NAME"
echo "active python: $(which python)"

# Guard: a failed create previously fell through and installed everything into base.
case "$(which python)" in
  *"$ENV_NAME"*) ;;
  *) echo "ERROR: '$ENV_NAME' not active (python=$(which python)). Aborting."; exit 1 ;;
esac

# ---------- 0b. tooling (into the env) ----------
say "Installing Python tools into $ENV_NAME"
python -m pip install -q --upgrade pip
python -m pip install -q modelscope "huggingface_hub[cli]"   # the two downloaders below

if [ "$LATER" = 1 ]; then
  say "Installing Phase 3 tooling"
  python -m pip install -q yt-dlp                             # pulls augmentation source clips
fi

# ---------- 1. benchmark data (the exam) ----------
# Ships as a tar.gz split across part_aa..part_ad, so "directory is non-empty" is not a
# completion test — a half-finished download looks identical. Key off the extracted tree.
BENCH_DIR="data/AVSyncBench"
say "Downloading AV-SyncBench from ModelScope"
if [ -d "$BENCH_DIR/AV_SyncBench" ]; then
  echo "skip AVSyncBench (already extracted)"
else
  modelscope download --dataset coming245/AVSyncBench --local_dir "$BENCH_DIR"

  if ls "$BENCH_DIR"/*.incomplete >/dev/null 2>&1; then
    echo "ERROR: download left .incomplete parts. Re-run to resume."; exit 1
  fi

  say "Reassembling and extracting split archive"
  cat "$BENCH_DIR"/AV_SyncBench.tar.gz.part_* > "$BENCH_DIR/AV_SyncBench.tar.gz"
  tar -xzf "$BENCH_DIR/AV_SyncBench.tar.gz" -C "$BENCH_DIR"
  rm -f "$BENCH_DIR/AV_SyncBench.tar.gz"   # drop the joined copy; parts stay for re-extract
fi

# ---------- 2. the model ----------
MODEL_DIR="models/Qwen2.5-Omni-3B"
say "Downloading Qwen2.5-Omni-3B"
if [ -f "$MODEL_DIR/config.json" ]; then
  echo "skip Qwen2.5-Omni-3B (already present)"
else
  # `huggingface-cli` is deprecated and a hard no-op in huggingface_hub >=1.0; use `hf`.
  hf download Qwen/Qwen2.5-Omni-3B --local-dir "$MODEL_DIR"
  [ -f "$MODEL_DIR/config.json" ] || { echo "ERROR: model download produced no config.json"; exit 1; }
fi

# ---------- 3. code repos ----------
say "Cloning code repos"
clone https://github.com/QwenLM/Qwen2.5-Omni.git        Qwen2.5-Omni      # model usage/cookbook

if [ "$LATER" = 1 ]; then
  clone https://github.com/modelscope/ms-swift.git       ms-swift          # LoRA finetuning (Phase 3)
  clone https://github.com/v-iashin/Synchformer.git      Synchformer       # specialist baseline (Phase 5)
fi

# ---------- done ----------
say "Done. Layout:"
echo "  data/AVSyncBench          benchmark (test-only, never train on this)"
echo "  models/Qwen2.5-Omni-3B    model under test"
echo "  repos/Qwen2.5-Omni        usage examples"
if [ "$LATER" = 1 ]; then
  echo "  repos/ms-swift            finetuning (fix stage)"
  echo "  repos/Synchformer         specialist upper bound (comparison stage)"
else
  echo
  echo "Phase 3/5 assets skipped. Fetch them later with: bash setup.sh --later"
fi
echo
echo "Env: conda activate $ENV_NAME"
echo "Next: bash install.sh   (torch + transformers stack; assets alone can't run the model)"
