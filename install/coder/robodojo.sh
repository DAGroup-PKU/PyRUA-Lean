#!/usr/bin/env bash
# RoboDojo for the robot `robodojo_xpl`, the way the paper's numbers were produced: RoboDojo's own
# evaluation (scripts/robodojo.sh eval) with this repository's XPolicyLab policy
# (src/pyrualean/coder/integrations/xpolicylab/PyRUA_Lean), at the RoboDojo commit and asset revision of the paper.
#
#   bash install/coder/robodojo.sh <dir> [sim env, default pyrua-sim] [policy env, default pyrua-policy]
#
# 1. clones RoboDojo into <dir>/RoboDojo with its XPolicyLab submodule;
# 2. the simulator's conda env (Python 3.11): RoboDojo's own installer (scripts/install.sh: Isaac Sim
#    5.1, Isaac Lab, cuRobo ...) and its assets at the paper's revision (scripts/init_assets.sh,
#    about 40 GB from the Hugging Face dataset RoboDojo-Benchmark/RoboDojo);
# 3. links the policy into XPolicyLab/policy/PyRUA_Lean;
# 4. the policy's conda env (Python 3.11): torch (CUDA 12.8 wheels, as RoboDojo's), then the
#    policy's own installer (XPolicyLab, this repository, SAM3) and SAM3's checkpoint
#    (facebook/sam3 is gated: accept its licence on Hugging Face and `hf auth login` first), and on a
#    machine with B300-class GPUs NVRTC 12.9 to preload (see install/coder/README.md);
# 5. writes <dir>/pyrua-robodojo.env:  source <dir>/pyrua-robodojo.env
#
# RoboDojo's installer is RoboDojo's: if it fails on your machine, follow
# https://robodojo-benchmark.com/doc/usage/install-and-download/ at the same commit.
set -euo pipefail
DIR=$(mkdir -p "${1:?usage: robodojo.sh <dir> [sim env] [policy env]}" && cd "$1" && pwd)
SIM_ENV=${2:-pyrua-sim}
POLICY_ENV=${3:-pyrua-policy}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
ROBODOJO_COMMIT=cb2a37d58dbbeb2777b0c2b30e97ecb8ab91095c   # its XPolicyLab submodule: 53c5da5a01bc720d1cf0e6ab6ed212e8cef0eda2
ASSETS_REVISION=0a709fe7863f6c869a8d141676585a883fce4270  # RoboDojo-Benchmark/RoboDojo on Hugging Face
R="$DIR/RoboDojo"

if [ ! -d "$R/.git" ]; then
  git clone https://github.com/RoboDojo-Benchmark/RoboDojo.git "$R"
fi
git -C "$R" checkout -q "$ROBODOJO_COMMIT"
git -C "$R" submodule update --init --recursive

source "$(conda info --base)/etc/profile.d/conda.sh"
export OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y PRIVACY_CONSENT=N

# the simulator
conda env list | grep -q "^$SIM_ENV " || conda create -y -n "$SIM_ENV" python=3.11
conda activate "$SIM_ENV"
(cd "$R" && bash scripts/install.sh && HF_REVISION="$ASSETS_REVISION" bash scripts/init_assets.sh)
# what the policy's client_root.py reads (it switches the depth image on in a copy of env_cfg)
python -m pip install pyyaml msgpack-numpy
conda deactivate

# the policy
ln -sfn "$REPO/src/pyrualean/coder/integrations/xpolicylab/PyRUA_Lean" "$R/XPolicyLab/policy/PyRUA_Lean"
conda env list | grep -q "^$POLICY_ENV " || conda create -y -n "$POLICY_ENV" python=3.11
conda activate "$POLICY_ENV"
# torch's CUDA 12.8 wheels from PyTorch's index without their dependencies, then the same
# requirement again for the CUDA libraries from PyPI (PyTorch's index links them to pypi.nvidia.com,
# which not every network reaches)
if ! python -c "import torch" 2>/dev/null; then
  python -m pip install --no-deps --index-url https://download.pytorch.org/whl/cu128 \
    torch==2.7.0+cu128 torchvision==0.22.0+cu128
  python -m pip install torch==2.7.0+cu128 torchvision==0.22.0+cu128
fi
bash "$R/XPolicyLab/policy/PyRUA_Lean/install.sh" "$REPO"
[ -n "${SAM3_CHECKPOINT_PATH:-}" ] || bash "$R/XPolicyLab/policy/PyRUA_Lean/download_assets.sh"
# torch 2.7 compiles a few kernels when they first run (SAM3's text prompts need one) with NVRTC
# 12.8, which does not know GPUs of compute capability 10.3 (B300) or 12.1 (GB10): on such a
# machine NVRTC 12.9 is preloaded instead (the same library interface), as install/coder/sam3.sh does.
PRELOAD=
if command -v nvidia-smi >/dev/null &&
  nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | grep -qxE '10\.3|12\.1'; then
  PRELOAD="$DIR/nvrtc-12.9/nvidia/cuda_nvrtc/lib/libnvrtc.so.12"
  [ -f "$PRELOAD" ] || python -m pip install --no-deps --target "$DIR/nvrtc-12.9" nvidia-cuda-nvrtc-cu12==12.9.86
fi
conda deactivate

cat > "$DIR/pyrua-robodojo.env" <<ENVFILE
# source this file before pyrualean coder eval --bench robodojo
export ROBODOJO_SOURCE_ROOT=$R
export OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y PRIVACY_CONSENT=N
# the conda envs pyrualean coder eval hands RoboDojo's scripts (--robodojo-eval-env / --robodojo-policy-env)
export PYRUA_ROBODOJO_SIM_ENV=$SIM_ENV PYRUA_ROBODOJO_POLICY_ENV=$POLICY_ENV
ENVFILE
if [ -n "$PRELOAD" ]; then
  echo "# NVRTC 12.9 in place of torch's 12.8, which cannot compile for this machine's GPUs (sm_103 / sm_121)" >> "$DIR/pyrua-robodojo.env"
  echo "export LD_PRELOAD=$PRELOAD\${LD_PRELOAD:+:\$LD_PRELOAD}" >> "$DIR/pyrua-robodojo.env"
fi
echo "[robodojo] done: source $DIR/pyrua-robodojo.env"
echo "[robodojo] check the wiring without a model: (cd $R && EVAL_ENV_TYPE=debug bash scripts/robodojo.sh eval \\"
echo "    --policy-dir XPolicyLab/policy/PyRUA_Lean --task stack_blocks --ckpt none --policy-env $POLICY_ENV \\"
echo "    --eval-env $SIM_ENV --env-cfg arx_x5 --action-type joint --seed 2 --eval-num 1)"
