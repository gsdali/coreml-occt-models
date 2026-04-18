#!/usr/bin/env bash
# Downloads Apple's pre-built .mlpackage files from HuggingFace at the
# commits this repo is pinned to. Run once from the repo root before
# using the Swift wrappers or Python bridges.
#
# Requires: git, git-lfs (`brew install git-lfs && git lfs install`),
# and network access to huggingface.co.
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p artefacts
cd artefacts

if ! command -v git-lfs >/dev/null 2>&1; then
  echo "ERROR: git-lfs required. brew install git-lfs && git lfs install" >&2
  exit 1
fi

clone_at() {
  local repo="$1" sha="$2" dest="$3"
  if [ -d "$dest/.git" ]; then
    (cd "$dest" && git fetch origin "$sha" && git checkout "$sha")
  else
    GIT_LFS_SKIP_SMUDGE=0 git clone "https://huggingface.co/$repo" "$dest"
    (cd "$dest" && git checkout "$sha" && git lfs pull)
  fi
}

# --- SAM 2 tiny (Apache-2.0) ----------------------------------------
clone_at apple/coreml-sam2-tiny \
  6d04587b4937500c26afbdeeb9777a336efaeef6 \
  _sam2_src
for f in SAM2TinyImageEncoderFLOAT16.mlpackage \
         SAM2TinyPromptEncoderFLOAT16.mlpackage \
         SAM2TinyMaskDecoderFLOAT16.mlpackage; do
  rm -rf "$f"; cp -R "_sam2_src/$f" "./$f"
done

# --- MobileCLIP S2 (Apple Sample Code License) ----------------------
clone_at apple/coreml-mobileclip \
  3e0a7bfb9fe83da8a3efaa3fd8f7df24214bb947 \
  _mobileclip_src
for f in mobileclip_s2_image.mlpackage mobileclip_s2_text.mlpackage; do
  rm -rf "$f"; cp -R "_mobileclip_src/$f" "./$f"
done

# --- DETR ResNet-50 semantic segmentation (Apache-2.0) --------------
clone_at apple/coreml-detr-semantic-segmentation \
  7c771f8867a479d1441ac5fb0a8de31feea76bb6 \
  _detr_src
rm -rf DETRResnet50SemanticSegmentationF16.mlpackage
cp -R _detr_src/DETRResnet50SemanticSegmentationF16.mlpackage ./DETRResnet50SemanticSegmentationF16.mlpackage

# --- FastVLM 1.5B (Apple Sample Code License) -----------------------
# There is no pre-built CoreML export on HuggingFace. Users must run
# the upstream export_vision_encoder.py script. See
# scripts/export_fastvlm_vision.sh for a turnkey wrapper.
if [ ! -d fastvithd.mlpackage ]; then
  echo ""
  echo "NOTE: fastvithd.mlpackage not mirrored — Apple does not publish"
  echo "      a pre-built CoreML export for FastVLM. Run:"
  echo "          scripts/export_fastvlm_vision.sh"
  echo "      to produce it from the apple/FastVLM-1.5B safetensors"
  echo "      checkpoint via apple/ml-fastvlm's model_export harness."
fi

# Clean up source clones to save disk (keep only the .mlpackage files).
rm -rf _sam2_src _mobileclip_src _detr_src

echo ""
echo "Artefacts ready in $(pwd):"
ls -la
