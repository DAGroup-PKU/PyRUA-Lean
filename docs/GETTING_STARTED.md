# Getting started with PyRUA-Duplex

[Quick start](../README.md#quick-start) · [Live steering](#live-steering) · [Benchmarks](#benchmarks) · [Tests](#tests)

## Setup

Use Linux and Python 3.11. Run the commands from the root of the Duplex checkout.

```bash
git clone --branch Duplex --single-branch https://github.com/DAGroup-PKU/PyRUA-Lean.git
cd PyRUA-Lean
```

### Run a LIBERO episode

Follow the [environment guide](../install/README.md) for GPU, EGL, and checkpoint prerequisites. Run both terminals from the repository root. Start SAM3 with an accessible checkpoint, then configure the [hosted model](https://pyrua-coder-api.pku-dagroup.com/) or a [local server](../serve/README.md).

```bash
# Terminal 1
bash install/sam3.sh envs/sam3
source envs/sam3/pyrua-sam3.env
python -m pyrualean.hosts.sam3_service --port 8455 --gpu 0
```

```bash
# Terminal 2, with PYRUA_CODER_API_KEY already set in the environment
bash install/libero.sh envs/libero
source envs/libero/pyrua-libero.env
python serve/check_server.py --base-url https://pyrua-coder-api.pku-dagroup.com/v1 \
  --api-key-env PYRUA_CODER_API_KEY
pyrualean play --robot libero_xpl --suite libero_goal --task 0 --seed 40 \
  --out runs/duplex-demo --model PyRUA-Coder-1.0 \
  --base-url https://pyrua-coder-api.pku-dagroup.com/v1 \
  --api-key-env PYRUA_CODER_API_KEY --sam3-endpoint 127.0.0.1:8455 --duplex
```

For the baseline, remove `--duplex` and use a different `--out` directory. Keep the model, seed and task the same.

## Live steering

With a local model server, use the optional terminal input on Linux or macOS. Enter one instruction per line to redirect the arm. Use `/next TEXT` to queue a follow-up task for the same scene, or `/stop` to send a stop event.

```bash
pyrualean play --robot libero_xpl --suite libero_goal --task 0 --seed 40 \
  --model PyRUA-Coder-1.0 --base-url http://127.0.0.1:30000/v1 \
  --sam3-endpoint 127.0.0.1:8455 --out runs/duplex-interactive \
  --duplex --duplex-s3 --duplex-bilingual --duplex-continuous --steering-stdin
```

For audio, also set `--voice-asr-url` to your transcription service or `--voice-whisper-dir` to a local Whisper checkpoint with PyTorch and Transformers installed. Then enter `/wav /absolute/path/clip.wav` for a redirect or `/next-wav /absolute/path/clip.wav` for a follow-up. The optional `--voice-sys1-url` enables spoken intent classification. With a remote service, selected audio is sent to that service. Microphone capture, VAD and model serving are external. [Voice integration](PYRUA_DUPLEX.md#voice)

## Tests

Use a separate development environment. Simulator tests require the corresponding [installations](../install/README.md) and may skip on a CPU-only machine.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,xpolicylab]'
python -m pytest tests -q -rs
```

## Benchmarks

Run the LIBERO commands inside the LIBERO environment with the local model and SAM3 servers running.

### LIBERO-MAX Lite-PRO

Install [LIBERO-MAX](https://github.com/liberomax/LIBERO-MAX/tree/90536fe4d505f37877dc8d967c44e7f2b529ddb4) and prepare its PRO substrate in a separate directory.

```bash
export MAX_ROOT="$PWD/envs/LIBERO-MAX"
git clone https://github.com/liberomax/LIBERO-MAX.git "$MAX_ROOT"
git -C "$MAX_ROOT" checkout 90536fe4d505f37877dc8d967c44e7f2b529ddb4
python -m pip install -e "$MAX_ROOT"
mkdir -p "$MAX_ROOT/.deps"
export LIBERO_MAX_MANIFEST="$MAX_ROOT/benchmark/lite/libero_max_lite.json"
export LIBERO_MAX_PRO_REPO="$MAX_ROOT/.deps/LIBERO-PRO"
export LIBERO_MAX_PRO_DATA="$MAX_ROOT/.deps/libero-pro-data"
git clone https://github.com/Zxy-MLlab/LIBERO-PRO.git "$LIBERO_MAX_PRO_REPO"
git -C "$LIBERO_MAX_PRO_REPO" checkout 2b910b5b5f53016bef9907632f6f840f1ce2229c
# Requires the Hugging Face hf CLI
python "$MAX_ROOT/scripts/setup_libero_pro_substrate.py" \
  --libero-pro-root "$LIBERO_MAX_PRO_REPO" --dataset-root "$LIBERO_MAX_PRO_DATA" \
  --config-dir "$MAX_ROOT/.deps/libero-pro-config"

# 8 events × 30 cases × base/dynamic × 2 harnesses = 960 episodes
PYTHONPATH=src python -u benchmarks/libero_max_bench.py \
  --manifest "$LIBERO_MAX_MANIFEST" --source pro --per-event 30 \
  --pro-repo "$LIBERO_MAX_PRO_REPO" --pro-data "$LIBERO_MAX_PRO_DATA" \
  --episode-end evaluator --modes release,pyrua_duplex --workers 4 \
  --base-url http://127.0.0.1:30000/v1 --model PyRUA-Coder-1.0 \
  --sam3-endpoint 127.0.0.1:8455 --out runs/libero_max_lite_pro
```

### LIBERO-Long and RT-Bench

```bash
# LIBERO-Long, 100 pairs
PYTHONPATH=src python -u benchmarks/rt_bench.py \
  --suite libero_long --modes release,pyrua_duplex --seeds 40,41,42,43,44,45,46,47,48,49 \
  --base-url http://127.0.0.1:30000/v1 --model PyRUA-Coder-1.0 \
  --sam3-endpoint 127.0.0.1:8455 --out runs/libero_long

# RT-Bench, 90 pairs
PYTHONPATH=src python -u benchmarks/rt_bench.py \
  --suite all --modes release,pyrua_duplex --seeds 40,41,42 --out runs/rt_bench
python benchmarks/audit_rt.py runs/rt_bench > runs/rt_audit.jsonl
```

### Record a LIBERO-MAX replay

The LIBERO-MAX runner defaults to five cases per event for a smoke test. For a replay, use a **fresh** output directory, supply `CASE_ID` from the manifest and record frames explicitly. Rendering requires FFmpeg.

```bash
: "${CASE_ID:?Set CASE_ID to one PRO case from the manifest}"
PYTHONPATH=src python benchmarks/libero_max_bench.py --case-ids "$CASE_ID" \
  --arms dynamic --modes release,pyrua_duplex --workers 1 --record-frames --out runs/recording
PYTHONPATH=src python benchmarks/render_libero_max_demos.py \
  --release-dir "runs/recording/episodes/${CASE_ID}__dynamic__release" \
  --duplex-dir "runs/recording/episodes/${CASE_ID}__dynamic__pyrua_duplex" \
  --out-mp4 demos/case.mp4 --out-gif demos/case.gif --fps 10 --speed 2.0
```

### RoboDojo

For [RoboDojo](../install/README.md), run the following in a separate shell on the Isaac Sim machine with the project installed. The installer creates the policy and simulator environments. Source its settings before invoking the runner. Override `--sam3-ckpt` if your checkpoint is elsewhere.

```bash
bash install/robodojo.sh envs/robodojo
source envs/robodojo/pyrua-robodojo.env
PYTHONPATH=src python -u benchmarks/robodojo_bench.py \
  --tasks general_pickup,swap_T,stack_blocks,align_blocks,solve_equation,stack_bowls,put_bottles_into_dustbin,match_and_pick_from_conveyor,cover_blocks,fold_clothes_random \
  --layouts 0,1,2,3,4,5,6,7,8,9 --modes release,pyrua_duplex --episode-end finish \
  --base-url http://127.0.0.1:30000/v1 --model PyRUA-Coder-1.0 \
  --bench-root runs/robodojo_workspace --out runs/robodojo_bench
```

Keep separate output directories for different models, server settings and protocols. A runner resumes results already recorded under the same task and mode.

## Repository structure

```text
src/pyrualean/           Core PyRUA-Coder simulation harness (prompt, sandbox, Robot API, hosts)
src/pyrualean/skydive/   PyRUA-Duplex full-duplex & streaming engine (SSE, prefetch, reflexes, safety, KV)
benchmarks/              Paired LIBERO-MAX, RoboDojo, LIBERO-Long & side-by-side demo renderers
docs/                    Architecture & benchmark documentation + raw summary JSONs
serve/                   Server verification & SGLang serving scripts
eval/                    Official simulation benchmark protocols, runner and summary
install/                 Environment scripts for SAM3 and simulators
integrations/            XPolicyLab simulation policies for RoboDojo and RoboTwin (PYRUALEAN_DUPLEX=1)
tests/                   Unit and integration tests (test_skydive_duplex.py, test_skydive_s3_voice.py)
```
