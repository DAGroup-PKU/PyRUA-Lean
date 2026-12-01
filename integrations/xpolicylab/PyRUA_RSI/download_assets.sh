#!/bin/bash
# The one checkpoint PyRUA_Lean loads: SAM3 (segmentation), 3.4 GB, into ./checkpoints/sam3.pt,
# where setup_eval_policy_server.sh looks when SAM3_CHECKPOINT_PATH is not set.
#
#   bash download_assets.sh              # Hugging Face (facebook/sam3 is gated: accept its
#                                        # licence on the model page and `hf auth login` first)
#   bash download_assets.sh modelscope   # ModelScope mirror (facebook/sam3)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TARGET="${SCRIPT_DIR}/checkpoints"
mkdir -p "${TARGET}"

if [[ "${1:-huggingface}" == "modelscope" ]]; then
    python -m pip install -q modelscope
    modelscope download --model facebook/sam3 sam3.pt --local_dir "${TARGET}"
else
    python -m pip install -q "huggingface_hub>=0.34"
    hf download facebook/sam3 sam3.pt --local-dir "${TARGET}"
fi

test -s "${TARGET}/sam3.pt"
echo "[assets] ${TARGET}/sam3.pt"

# Cache DINOv2 ViT-S/14 weights used by shared RGB perception tasks (~84 MB).
if [[ "${SKIP_DINOV2:-0}" != "1" ]]; then
    python - <<'PY_DINO'
import timm
timm.create_model("vit_small_patch14_reg4_dinov2.lvd142m", pretrained=True, num_classes=0)
print("[assets] cached timm/vit_small_patch14_reg4_dinov2.lvd142m")
PY_DINO
fi
