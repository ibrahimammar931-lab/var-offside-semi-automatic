#!/usr/bin/env bash
# Multi-HMR 2 body meshes (3D stage, section 14): what the notebook did at run time in mhmr_setup():
#   git clone https://github.com/naver/multi-hmr2.git <MHMR_REPO>   and   pip install -e <MHMR_REPO>
# Usage: bash scripts/setup_multihmr2.sh [MHMR_REPO]      (default: third_party/multi-hmr2, as in configs/pipeline.yaml)
# The checkpoint (multihmr2.pt) is downloaded by the multihmr2 CLI on first use to MHMR_CHECKPOINT, as in the notebook.
set -euo pipefail
REPO="${1:-third_party/multi-hmr2}"
if [ ! -d "$REPO" ]; then
  mkdir -p "$(dirname "$REPO")"
  git clone -q https://github.com/naver/multi-hmr2.git "$REPO"
fi
python -m pip install -q -e "$REPO"
echo "Multi-HMR 2 installed from $REPO (set recon3d.MHMR_REPO to this folder)"
