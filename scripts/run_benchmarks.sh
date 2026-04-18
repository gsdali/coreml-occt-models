#!/usr/bin/env bash
# Run all four benchmarks against test_data/sample_drawing.png and
# emit a condensed summary to stdout. Assumes artefacts have already
# been downloaded via scripts/download_artefacts.sh.
set -euo pipefail

cd "$(dirname "$0")/.."
IMG="${1:-test_data/sample_drawing.png}"

echo "=== Building benchmarks (release) ==="
swift build -c release

echo ""
echo "=== Running on $IMG ==="
.build/release/bench-sam        "$IMG"
.build/release/bench-mobileclip "$IMG"
.build/release/bench-layout     "$IMG"
if [ -d artefacts/fastvithd.mlpackage ]; then
  .build/release/bench-fastvlm "$IMG"
else
  echo "fastvithd.mlpackage not present — skipping bench-fastvlm. Run scripts/export_fastvlm_vision.sh first."
fi
