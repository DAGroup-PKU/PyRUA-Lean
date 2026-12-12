#!/usr/bin/env bash
# Serve PyRUA-Coder 1.0 with SGLang, as in the paper's evaluation.
#
#   bash serve/serve.sh <checkpoint: a local directory or the Hugging Face repo id> [port=30000]
#
# Environment: GPUS (CUDA_VISIBLE_DEVICES, default 0), TP (tensor parallel size, default 1),
# MEM (--mem-fraction-static, default 0.85), MAX_RUNNING (concurrent requests, default 24),
# MAMBA (--max-mamba-cache-size, default 96: the linear-attention state slots, 5 per running request
# with MTP; they cap the concurrent requests), MTP (1: speculative decoding with the checkpoint's
# MTP head, as in the evaluation; 0: off),
# SGLANG_PYTHON (the interpreter with SGLang, default python3), NAME (served model name).
#
# The flags are the evaluation's: a 262144-token context, thinking parsed by SGLang's qwen3
# reasoning parser but asked for as raw text by the client (the client cuts replies itself), NO
# --tool-call-parser (the client reads the <tool_call> blocks), the slow image processor (the one
# the model was trained with), and the tools block rendered the trained way (launch_sglang.py).
# Check a running server with:  python serve/check_server.py --base-url http://127.0.0.1:$PORT/v1
set -euo pipefail
MODEL=${1:?usage: serve.sh <checkpoint> [port]}
PORT=${2:-30000}
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY=${SGLANG_PYTHON:-python3}
export CUDA_VISIBLE_DEVICES=${GPUS:-0}
ARGS=(
  "$HERE/launch_sglang.py"
  --model-path "$MODEL" --served-model-name "${NAME:-PyRUA-Coder-1.0}"
  --host "${HOST:-127.0.0.1}" --port "$PORT" --tp "${TP:-1}"
  --mem-fraction-static "${MEM:-0.85}" --context-length 262144 --trust-remote-code
  --mm-feature-transport cpu --reasoning-parser qwen3
  --constrained-json-disable-any-whitespace --max-mamba-cache-size "${MAMBA:-96}"
  --disable-fast-image-processor --max-running-requests "${MAX_RUNNING:-24}"
)
if [ "${MTP:-1}" = "1" ]; then
  ARGS+=(--speculative-algorithm NEXTN --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4)
fi
exec "$PY" "${ARGS[@]}"
