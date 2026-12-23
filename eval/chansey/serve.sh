#!/usr/bin/env bash
# One-GPU test only. Run in the service pod with an isolated Python prefix.
set -euo pipefail
umask 077
prefix=/tmp/pyrua-policy
mkdir -p "$prefix"
cd "$prefix"
if ! test -e ready; then
    tar xf /inputs/sglang.tar
    ln -sfn "$prefix/usr/local/bin/python3.12" opt/eval/bin/python
    sed -i "s|^home = .*|home = $prefix/usr/local/bin|" opt/eval/pyvenv.cfg
    ln -sfn "$prefix/usr/local/cuda-13.0/compat/libcuda.so" opt/eval/lib/python3.12/site-packages/nvidia/cu13/lib/stubs/libcuda.so
    touch ready
fi
export HOME="$prefix" PYTHONPATH="" SGLANG_PYTHON="$prefix/opt/eval/bin/python"
export LD_LIBRARY_PATH="$prefix/usr/local/lib:$prefix/usr/local/cuda-13.0/compat:/usr/local/nvidia/lib64"
export CUDA_HOME="$prefix/opt/eval/lib/python3.12/site-packages/nvidia/cu13"
export PATH="$CUDA_HOME/bin:$prefix/opt/eval/bin:$PATH"
export MEM=0.65 MAMBA=12 MAX_RUNNING=2 MTP=0 HOST=0.0.0.0
exec bash /inputs/serve/serve.sh /inputs/PyRUA-Coder-1.0 30000
