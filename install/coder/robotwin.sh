#!/usr/bin/env bash
# RoboTwin 2.0 for the robot `robotwin_xpl`: RoboTwin's own simulator and evaluation client, at the
# commit the paper's numbers were produced with, and this repository installed in the same conda
# environment (the policy side runs there too).
#
#   bash install/coder/robotwin.sh <dir> [conda env name, default pyrua-robotwin]
#
# Clones RoboTwin into <dir>/RoboTwin (with its XPolicyLab submodule), creates the conda env
# (Python 3.10), runs RoboTwin's own installer (scripts/_install.sh: SAPIEN, mplib, cuRobo,
# pytorch3d ...) and asset download (scripts/_download_assets.sh, about 3 GB), installs this
# repository with what its host needs (websockets >= 13, msgpack-numpy), and writes
# <dir>/pyrua-robotwin.env to source before running:  source <dir>/pyrua-robotwin.env
#
# Needs conda, git, a CUDA GPU with Vulkan (SAPIEN renders with it), about 30 GB of disk.
# RoboTwin's installer is RoboTwin's: if it fails on your machine, follow
# https://robotwin-platform.github.io/doc/usage/robotwin-install.html at the same commit.
set -euo pipefail
DIR=$(mkdir -p "${1:?usage: robotwin.sh <dir> [env]}" && cd "$1" && pwd)
ENV=${2:-pyrua-robotwin}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
ROBOTWIN_COMMIT=ea8b21121ebb3cd201ff5b3fe361944ac94eda3f

if [ ! -d "$DIR/RoboTwin/.git" ]; then
  git clone https://github.com/RoboTwin-Platform/RoboTwin.git "$DIR/RoboTwin"
fi
git -C "$DIR/RoboTwin" checkout -q "$ROBOTWIN_COMMIT"
git -C "$DIR/RoboTwin" submodule update --init --recursive

source "$(conda info --base)/etc/profile.d/conda.sh"
conda env list | grep -q "^$ENV " || conda create -y -n "$ENV" python=3.10
conda activate "$ENV"
(cd "$DIR/RoboTwin" && bash scripts/_install.sh && bash scripts/_download_assets.sh)

# this repository and what its RoboTwin host needs beyond RoboTwin's own packages
python -m pip install -e "${REPO}[coder]" "websockets>=13" msgpack-numpy pyyaml pillow

cat > "$DIR/pyrua-robotwin.env" <<ENVFILE
# source this file before running the robot robotwin_xpl (pyrualean coder eval --bench robotwin)
source "\$(conda info --base)/etc/profile.d/conda.sh"
conda activate $ENV
export ROBOTWIN_SOURCE_ROOT=$DIR/RoboTwin
# the interpreter that runs RoboTwin's evaluation client (the same environment here)
export ROBOTWIN_CLIENT_PYTHON=\$(command -v python)
# RoboTwin's ray tracer: OIDN can fail to create a device on some GPUs and then hands back grainy
# frames without an error; OptiX was used for the paper's numbers
export ROBOTWIN_RT_DENOISER=optix
# headless SAPIEN needs the NVIDIA Vulkan ICD; point VK_ICD_FILENAMES at it if Vulkan finds no GPU
# export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json  (or /usr/share/vulkan/icd.d/...)
export PYRUALEAN_SAM3_ENDPOINT=\${PYRUALEAN_SAM3_ENDPOINT:-127.0.0.1:8455}
ENVFILE
python - <<'PY'
import sapien, mplib, websockets  # noqa: F401
import pyrualean.coder.robots
pyrualean.coder.robots.get_adapter("robotwin_xpl").host_module()
print("[robotwin] SAPIEN", sapien.__version__, "and the robotwin_xpl host import")
PY
echo "[robotwin] done: source $DIR/pyrua-robotwin.env"
