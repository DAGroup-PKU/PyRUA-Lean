#!/usr/bin/env bash
# RoboLab (NVlabs, Isaac Lab, RoboLab-120) for the robot `robolab_xpl`, at the commit the paper's
# numbers were produced with: Isaac Sim 5.1 / Isaac Lab 2.3.2.post1 (RoboLab's `isaac51` extra),
# Python 3.11, and this repository installed in RoboLab's environment.
#
#   bash install/coder/robolab.sh <dir>
#
# Clones RoboLab into <dir>/RoboLab (its assets, about 7 GB, come with the clone), builds its
# environment with uv (`uv sync --extra isaac51` into <dir>/RoboLab/.venv-51), installs this
# repository into it (and on a machine with B300-class GPUs NVRTC 12.9 to preload, see
# install/coder/README.md) and writes <dir>/pyrua-robolab.env:  source <dir>/pyrua-robolab.env
#
# Needs uv (https://docs.astral.sh/uv/), git, git-lfs, ffmpeg, an NVIDIA RTX-class GPU (RoboLab
# recommends 48 GB+), and accepting the NVIDIA Omniverse EULA (OMNI_KIT_ACCEPT_EULA=YES below).
set -euo pipefail
DIR=$(mkdir -p "${1:?usage: robolab.sh <dir>}" && cd "$1" && pwd)
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
ROBOLAB_COMMIT=dc3383888b7279b4256312268a35a5f9046c44d3

if [ ! -d "$DIR/RoboLab/.git" ]; then
  git clone https://github.com/NVlabs/RoboLab.git "$DIR/RoboLab"
fi
git -C "$DIR/RoboLab" checkout -q "$ROBOLAB_COMMIT"
git -C "$DIR/RoboLab" lfs pull || true
export OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y PRIVACY_CONSENT=N
(cd "$DIR/RoboLab" && UV_PROJECT_ENVIRONMENT=.venv-51 uv sync --python 3.11 --extra isaac51)
PY="$DIR/RoboLab/.venv-51/bin/python"
uv pip install --python "$PY" -e "${REPO}[coder]"
# Isaac Lab's torch compiles some kernels at first use with NVRTC 12.8, which does not know GPUs of
# compute capability 10.3 (B300) or 12.1 (GB10): on such a machine NVRTC 12.9 is preloaded instead.
PRELOAD=
if command -v nvidia-smi >/dev/null &&
  nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | grep -qxE '10\.3|12\.1'; then
  PRELOAD="$DIR/nvrtc-12.9/nvidia/cuda_nvrtc/lib/libnvrtc.so.12"
  [ -f "$PRELOAD" ] || uv pip install --python "$PY" --no-deps --target "$DIR/nvrtc-12.9" nvidia-cuda-nvrtc-cu12==12.9.86
fi

cat > "$DIR/pyrua-robolab.env" <<ENVFILE
# source this file before running the robot robolab_xpl (pyrualean coder eval --bench robolab --python \$ROBOLAB_PY)
export OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y PRIVACY_CONSENT=N
export ROBOLAB_PY=$PY
export PYRUALEAN_SAM3_ENDPOINT=\${PYRUALEAN_SAM3_ENDPOINT:-127.0.0.1:8455}
ENVFILE
if [ -n "$PRELOAD" ]; then
  echo "# NVRTC 12.9 in place of torch's 12.8, which cannot compile for this machine's GPUs (sm_103 / sm_121)" >> "$DIR/pyrua-robolab.env"
  echo "export LD_PRELOAD=$PRELOAD\${LD_PRELOAD:+:\$LD_PRELOAD}" >> "$DIR/pyrua-robolab.env"
fi
OMNI_KIT_ACCEPT_EULA=YES "$PY" - <<'PY'
import pyrualean.coder.robots
import robolab  # noqa: F401
pyrualean.coder.robots.get_adapter("robolab_xpl").host_module()
print("[robolab] RoboLab and the robolab_xpl host import")
PY
echo "[robolab] done: source $DIR/pyrua-robolab.env"
