#!/usr/bin/env bash
# Produces artefacts/fastvithd.mlpackage by running Apple's
# export_vision_encoder.py against the apple/FastVLM-1.5B safetensors
# checkpoint. This is separate from download_artefacts.sh because it
# needs PyTorch + coremltools and takes several minutes.
#
# Requirements:
#   pip install torch coremltools transformers safetensors
#   ~8 GB RAM, a few minutes on an M-series Mac.
set -euo pipefail

cd "$(dirname "$0")/.."
REPO_ROOT="$(pwd)"
WORK="${REPO_ROOT}/.fastvlm_export"
mkdir -p "$WORK"
cd "$WORK"

FASTVLM_REPO="${FASTVLM_REPO:-$WORK/ml-fastvlm}"
if [ ! -d "$FASTVLM_REPO" ]; then
  git clone https://github.com/apple/ml-fastvlm "$FASTVLM_REPO"
fi

CKPT_DIR="${CKPT_DIR:-$WORK/fastvlm-1.5b}"
if [ ! -d "$CKPT_DIR" ]; then
  # Pinned to the commit recorded in scripts/download_artefacts.sh
  git clone https://huggingface.co/apple/FastVLM-1.5B "$CKPT_DIR"
  (cd "$CKPT_DIR" && git checkout dd6608dfa0e17b050e1dde2856c3437fcba197ac)
fi

cd "$FASTVLM_REPO/model_export"
python export_vision_encoder.py --model-path "$CKPT_DIR"

mv "$CKPT_DIR/fastvithd.mlpackage" "$REPO_ROOT/artefacts/fastvithd.mlpackage"

echo "Wrote $REPO_ROOT/artefacts/fastvithd.mlpackage"
