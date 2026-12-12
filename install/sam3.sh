#!/usr/bin/env bash
# SAM3, the segmentation model behind `locate` and `segment`, served to the simulator hosts by
# pyrualean.hosts.sam3_service: torch 2.7.0 with CUDA 12.8, the sam3 package at the commit the
# masks were measured with, this repository, and SAM3's checkpoint, in one Python virtual environment.
#
#   bash install/sam3.sh <venv-dir> [<checkpoint-dir>]
#   source <venv-dir>/pyrua-sam3.env
#   python -m pyrualean.hosts.sam3_service --port 8455 --gpu 0
#
# 1. creates the venv from $PYTHON (default python3.11, the version this was verified with);
# 2. installs torch 2.7.0+cu128 and torchvision 0.22.0+cu128 (PyTorch's index; their CUDA libraries
#    from PyPI), the sam3 package (github.com/RLinf/sam3, a fixed commit), what its image model
#    imports without declaring it (einops, pycocotools, psutil), numpy 1.x and this repository, and
#    on a machine with B300-class GPUs NVRTC 12.9 next to them (below);
# 3. SAM3's checkpoint: $SAM3_CHECKPOINT_PATH when it is set, else facebook/sam3's sam3.pt (3.4 GB)
#    into <checkpoint-dir> (default: sam3-checkpoint/ next to the venv).  facebook/sam3 is gated:
#    accept its licence on Hugging Face and log in (hf auth login, or HF_TOKEN) first;
# 4. writes <venv-dir>/pyrua-sam3.env;
# 5. checks the result: loads SAM3 on GPU $SAM3_CHECK_GPU (default 0; "none" skips it) and segments
#    a picture with a text prompt and with a point.
#
# Needs an NVIDIA driver that supports CUDA 12.8 (570 or newer).  Run it on the machine the service
# will run on (the NVRTC choice depends on its GPUs).  Running the script again reuses what is
# already there.
set -euo pipefail
VENV=$(mkdir -p "${1:?usage: sam3.sh <venv-dir> [<checkpoint-dir>]}" && cd "$1" && pwd)
CKPT_DIR=${2:-$(dirname "$VENV")/sam3-checkpoint}
PYTHON=${PYTHON:-python3.11}
CHECK_GPU=${SAM3_CHECK_GPU:-0}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)

SAM3_COMMIT=c1f6b1e83967c912f675d8975d437ccdc41e17d8  # github.com/RLinf/sam3
TORCH=2.7.0+cu128
TORCHVISION=0.22.0+cu128
PACKAGES=(
  "torch==$TORCH" "torchvision==$TORCHVISION"
  "sam3 @ https://github.com/RLinf/sam3/archive/$SAM3_COMMIT.tar.gz"
  einops==0.8.1 pycocotools==2.0.11 psutil==5.9.8
  numpy==1.26.4 pillow==11.3.0 timm==1.0.30 huggingface_hub==0.36.2 httpx==0.28.1 PyYAML==6.0.3
)
# torch 2.7.0+cu128 compiles some kernels when they first run (SAM3's text prompts need one) with
# NVRTC 12.8, which does not know GPUs of compute capability 10.3 (B300) or 12.1 (GB10): on a
# machine with such a GPU the env file preloads NVRTC 12.9 instead (the same library interface).
NVRTC=nvidia-cuda-nvrtc-cu12==12.9.86
say() { echo "[sam3] $*"; }

if ! command -v "$PYTHON" >/dev/null; then
  say "no $PYTHON: set PYTHON to a Python 3.11 interpreter (uv python install 3.11; PYTHON=\$(uv python find 3.11))" >&2
  exit 1
fi

# 1. the venv
[ -x "$VENV/bin/python" ] || "$PYTHON" -m venv "$VENV"
PY="$VENV/bin/python"
"$PY" -c 'import sys; sys.exit(0 if (3, 10) <= sys.version_info[:2] <= (3, 12) else 1)' ||
  { say "the venv needs Python 3.10 to 3.12 (3.11 verified), not $("$PY" -V)" >&2; exit 1; }
pip_install() { "$PY" -m pip install --disable-pip-version-check "$@"; }
pip_install --upgrade "pip>=25.1"

# 2. the packages.  torch and torchvision come from PyTorch's CUDA 12.8 index without their
# dependencies first: that index links the CUDA libraries to pypi.nvidia.com, which not every
# network reaches; listing torch again below takes the same libraries from PyPI.
pip_install --no-deps --index-url https://download.pytorch.org/whl/cu128 \
  "torch==$TORCH" "torchvision==$TORCHVISION"
pip_install "${PACKAGES[@]}" -e "$REPO"
PRELOAD=
if command -v nvidia-smi >/dev/null &&
  nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | grep -qxE '10\.3|12\.1'; then
  PRELOAD="$VENV/nvrtc-12.9/nvidia/cuda_nvrtc/lib/libnvrtc.so.12"
  [ -f "$PRELOAD" ] || pip_install --no-deps --target "$VENV/nvrtc-12.9" "$NVRTC"
fi

# 3. the checkpoint
if [ -n "${SAM3_CHECKPOINT_PATH:-}" ]; then
  CKPT=$(cd "$(dirname "$SAM3_CHECKPOINT_PATH")" && pwd)/$(basename "$SAM3_CHECKPOINT_PATH")
  [ -s "$CKPT" ] || { say "SAM3_CHECKPOINT_PATH=$SAM3_CHECKPOINT_PATH: no such file" >&2; exit 1; }
else
  CKPT="$CKPT_DIR/sam3.pt"
  if [ ! -s "$CKPT" ]; then
    mkdir -p "$CKPT_DIR"
    "$VENV/bin/hf" download facebook/sam3 sam3.pt --local-dir "$CKPT_DIR" || {
      say "could not download facebook/sam3 (gated): accept its licence on https://huggingface.co/facebook/sam3," >&2
      say "log in (hf auth login, or export HF_TOKEN=...) and run this again, or set SAM3_CHECKPOINT_PATH" >&2
      exit 1
    }
  fi
fi

# 4. the env file
{
  echo "# source this file before starting the SAM3 service:"
  echo "#   python -m pyrualean.hosts.sam3_service --port 8455 --gpu 0"
  echo "export SAM3_CHECKPOINT_PATH='$CKPT'"
  if [ -n "$PRELOAD" ]; then
    echo "# NVRTC 12.9 in place of torch's 12.8, which cannot compile for this machine's GPUs (sm_103 / sm_121)"
    echo "export LD_PRELOAD='$PRELOAD'\${LD_PRELOAD:+:\$LD_PRELOAD}"
  fi
  echo "source '$VENV/bin/activate'"
} > "$VENV/pyrua-sam3.env"

# 5. the check
(
  source "$VENV/pyrua-sam3.env"
  [ "$CHECK_GPU" = none ] || export CUDA_VISIBLE_DEVICES=$CHECK_GPU
  CHECK_GPU=$CHECK_GPU python - <<'PY'
import importlib.metadata as md
import os

import numpy as np
import torch
from sam3.model.sam3_image_processor import Sam3Processor  # noqa: F401
from sam3.model_builder import build_sam3_image_model  # noqa: F401

from pyrualean.hosts import sam3_service  # noqa: F401 - the service

print("[sam3] " + ", ".join(f"{p} {md.version(p)}" for p in ("torch", "torchvision", "sam3", "numpy", "pyrualean")))
gpu = os.environ["CHECK_GPU"]
if gpu == "none":
    print("[sam3] the model check is skipped (SAM3_CHECK_GPU=none)")
elif not torch.cuda.is_available():
    print(f"[sam3] WARNING: torch sees no CUDA GPU {gpu}: the model check is skipped")
else:
    from pyrualean.hosts.sam3_local import LocalSam3

    picture = np.full((480, 640, 3), 200, dtype=np.uint8)
    picture[180:300, 260:380] = (200, 30, 30)  # a red square on a grey table
    model = LocalSam3()  # on the one GPU CUDA_VISIBLE_DEVICES leaves visible
    text = model.segment(picture, text_prompt="red square")
    point = model.segment(picture, point=[240, 320])
    major, minor = torch.cuda.get_device_capability(0)
    pixels = None if text.mask is None else int(text.mask.sum())
    print(f"[sam3] GPU {gpu} ({torch.cuda.get_device_name(0)}, sm_{major}{minor}): 'red square' "
          f"found={text.found} score={text.score} mask={pixels} px (the square is 14400); "
          f"point [240, 320] found={point.found} score={point.score}")
PY
)
say "done: source $VENV/pyrua-sam3.env && python -m pyrualean.hosts.sam3_service --port 8455 --gpu 0"
