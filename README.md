<div align="center">

# PyRUA-Duplex

### A Skydive-Style Full-Duplex & Streaming RUA Harness for PyRUA-Coder 1.0

<p>
  <a href="https://ytr-zhang.github.io/pyrua-duplex-preview/read.html"><img src="https://img.shields.io/badge/Project-Page-8C0000.svg" alt="Project Page"></a> &ensp;
  <a href="https://arxiv.org/abs/2612.17172"><img src="https://img.shields.io/badge/Base%20model-2612.17172-b31b1b.svg" alt="arXiv 2612.17172"></a> &ensp;
  <a href="https://pyrua-coder-api.pku-dagroup.com/"><img src="https://img.shields.io/badge/API-PyRUA--Coder%201.0-1f4e8c.svg" alt="PyRUA-Coder 1.0 API"></a> &ensp;
  <a href="docs/PYRUA_DUPLEX.md"><img src="https://img.shields.io/badge/Docs-Architecture%20%26%20Benchmarks-0ea5e9.svg" alt="Duplex Docs"></a> &ensp;
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-blue.svg" alt="License: Apache 2.0"></a> &ensp;
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.10%2B-3776ab?logo=python&logoColor=white" alt="Python 3.10+"></a>
</p>

</div>

**PyRUA-Duplex** lets [PyRUA-Coder 1.0](https://dagroup-pku.github.io/PyRUA-Lean/coder/) run complete Python statements while the model is still writing code, track moving objects and interrupt an action when the goal changes. Both harnesses use the same model weights and robot tools.

- **Faster execution.** On the ten core RoboDojo tasks, mean policy time fell from 121.9 s to 83.6 s (**1.46×**). All ten task means improved.
- **Moving targets.** On RT-Bench, median episode time fell from 19.39 s to 9.04 s (**2.14×**). Both harnesses solved 12/15. Duplex was faster on all nine pairs both solved. In a [post-hoc analysis](docs/PYRUA_DUPLEX.md#rt-bench), 12/15 Duplex episodes finished successfully with a single gripper close cycle, compared with 0/15 for the baseline.
- **Mid-motion redirects.** After a goal change the old cell continued for a mean of 15.6 extra simulator steps with the turn-based harness and zero with Duplex.
- **Zero privileged state for target poses.** The non-privileged target tracker estimates object motion from RGB-D and SAM3. The policy receives no simulator-provided target position, velocity or displacement vector. [Observation protocol](docs/PYRUA_DUPLEX.md#observations)

[Project and real robot videos](https://ytr-zhang.github.io/pyrua-duplex-preview/read.html#real) · [Simulation results](#simulation-benchmark-results) · [Quick start](#quick-start) · [Citation](#citation)

## Side-by-Side Simulation Demos

**Left** · PyRUA Coder Harness &nbsp; **Right** · PyRUA-Duplex+Coder

These are individual replays. Their clocks show elapsed time. The tables below report aggregate results.

### 1. `LIBERO-MAX` Dynamic Interventions (Release FAIL → PyRUA-Duplex PASS)

<table>
<tr>
<td align="center" valign="top" width="50%">
  <img src="assets/duplex/demo_libero_max_receptacle_relocation.gif" width="100%" alt="LIBERO-MAX Receptacle Relocation"><br>
  <b>Receptacle Relocated Mid-Task</b><br>
  <sub>Release <b>FAIL</b> (54.5s) · PyRUA-Duplex <b>PASS</b> (<b>16.2s</b> · <b>3.37×</b>)</sub>
</td>
<td align="center" valign="top" width="50%">
  <img src="assets/duplex/demo_libero_max_target_relocation.gif" width="100%" alt="LIBERO-MAX Target Relocation"><br>
  <b>Target Relocated +12 cm Mid-Approach</b><br>
  <sub>Release <b>FAIL</b> (43.1s) · PyRUA-Duplex <b>PASS</b> (<b>15.6s</b> · <b>2.77×</b>)</sub>
</td>
</tr>
<tr>
<td align="center" valign="top" colspan="2">
  <img src="assets/duplex/demo_libero_max_camera_shift.gif" width="66%" alt="LIBERO-MAX Camera Shift"><br>
  <b>Sudden Camera Viewpoint Shift (+18°)</b><br>
  <sub>Release <b>FAIL</b> (48.1s) · PyRUA-Duplex <b>PASS</b> (<b>26.6s</b> · <b>1.81×</b>)</sub>
</td>
</tr>
</table>

### 2. `RoboDojo` & `LIBERO` Speed Races

<table>
<tr>
<td align="center" valign="top" width="50%">
  <img src="assets/duplex/demo_robodojo_conveyor_l1.gif" width="100%" alt="RoboDojo Conveyor Pick"><br>
  <b>RoboDojo · Moving Conveyor Pick</b><br>
  <sub>51.4s vs 128.3s (<b>2.50× faster</b>)</sub>
</td>
<td align="center" valign="top" width="50%">
  <img src="assets/duplex/demo_robodojo_stack_blocks_l2.gif" width="100%" alt="RoboDojo Stack Blocks"><br>
  <b>RoboDojo · Stack Three Blocks</b><br>
  <sub>41.6s vs 61.9s (<b>1.49× faster</b>)</sub>
</td>
</tr>
<tr>
<td align="center" valign="top" width="50%">
  <img src="assets/duplex/demo_robodojo_cover_blocks_l2.gif" width="100%" alt="RoboDojo Cover Blocks"><br>
  <b>RoboDojo · Cover Blocks</b><br>
  <sub>67.1s vs 122.1s (<b>1.82× faster</b>)</sub>
</td>
<td align="center" valign="top" width="50%">
  <img src="assets/duplex/demo_1_libero_speed_race.gif" width="100%" alt="LIBERO Speed Race"><br>
  <b>LIBERO · Static Speed Race</b><br>
  <sub>8.84s vs 12.04s (<b>1.36×</b> · TTFA <b>2.15×</b>)</sub>
</td>
</tr>
</table>

### 3. Full-Duplex Capability Demos (Visual Servo · Preemption · Safety Halt)

<table>
<tr>
<td align="center" valign="top" width="50%">
  <img src="assets/duplex/demo_2b_moving_target.gif" width="100%" alt="5 Hz Visual Servo on Moving Target"><br>
  <b>RGB-D Visual Servo (5.7 cm Slide)</b><br>
  <sub>Updates the target without an extra LLM call · 8.38s vs 28.28s (<b>3.37×</b>)</sub>
</td>
<td align="center" valign="top" width="50%">
  <img src="assets/duplex/demo_2a_midflight_redirect.gif" width="100%" alt="Mid-Flight Goal Redirect"><br>
  <b>Mid-Flight User Goal Redirect (0.2 ms Software Preemption)</b><br>
  <sub>Aborts SSE stream mid-turn · 0 vs 19 wasted steps · 10.56s vs 16.85s</sub>
</td>
</tr>
<tr>
<td align="center" valign="top" colspan="2">
  <img src="assets/duplex/demo_2c_safety_hazard.gif" width="66%" alt="Human Hand Intrusion Safety Halt"><br>
  <b><code>ReleaseGate</code> Workspace Safety Halt</b><br>
  <sub>Injected pause signal · 0 vs 28 action steps while active (13.30s vs 15.01s)</sub>
</td>
</tr>
</table>

---

## Architecture Overview

PyRUA-Duplex implements the Skydive-style full-duplex and streaming RUA harness under [`src/pyrualean/skydive/`](src/pyrualean/skydive/):

<p align="center">
  <a href="assets/duplex/architecture_timeline.svg"><img src="assets/duplex/architecture_timeline.svg" width="100%" alt="When the goal changes, PyRUA Coder Harness completes its old cell while PyRUA-Duplex+Coder interrupts the reach and replans."></a><br>
  <a href="assets/duplex/architecture_timeline.svg">Vector diagram (SVG)</a> · <a href="assets/duplex/architecture_timeline.png">High-resolution PNG (4000 × 1680)</a>
</p>

| Layer | Module | Role |
| :--- | :--- | :--- |
| **Streaming Execution** | `duplex_runtime.py`, `stream_parser.py` | Incrementally parses live SSE tokens into executable statements and dispatches robot calls while later tokens are still decoding (`1.40×–1.68×` TTFA speedup on the LIBERO rows below). |
| **Speculative Perception** | `perception.py` | Extracts `robo.locate(...)` / `robo.segment(...)` prompts mid-stream and prefetches SAM3 asynchronously (`97.8%` LIBERO hit rate), with per-camera lazy vision and async PNG persistence. |
| **In-Flight Reflexes** | `reflex.py`, `hooks.py`, `frame_diff.py` | RGB-D visual servo (`VisualTargetTracker`), carry-aware `SceneChangeMonitor`, per-step `SlipMonitor`, and RoboDojo `step_chunk` micro-chunking. |
| **Preemption & Safety** | `safety.py`, `reflex.py` | `SteeringChannel` interrupts the current program and `ReleaseGate` pauses execution on an external signal. |
| **Pipelined Streaming & Voice (Opt-In)** | `streaming_prompts.py`, `voice.py` | 1-cell Move-First streaming, assistant prefill, motion-boundary coalescing, opt-in cross-turn lookahead with Arrival Consistency Gate (`--duplex-s3`), and two-phase EN/ZH voice steering + continuous sessions (`--duplex-bilingual`, `--duplex-continuous`). |
| **Hysteresis KV Cache** | `kv_window.py` | Append-only prefix preservation with hysteresis vision windowing to prevent multi-turn KV cache thrashing. |

---

## Simulation Benchmark Results

Each comparison below uses matched task layouts, the same PyRUA-Coder 1.0 weights and the same evaluation protocol within a row. All timings are means unless marked median. TTFA is the time to the first measured tool call, including `locate` or `segment`. It can precede physical motion.

| Benchmark | PyRUA Coder Harness | PyRUA-Duplex+Coder | Measured gain |
| --- | --- | --- | --- |
| RoboDojo core · 100 pairs | 79/100 in budget · 121.9 s policy | **81/100** in budget · **83.6 s** policy | **1.46×** policy, **1.36×** end to end |
| LIBERO-MAX Lite-PRO · 240 dynamic pairs | 158/240 · 1.914 s TTFA | **172/240** · **1.364 s** TTFA | **+5.8 pp** success, **1.40×** TTFA |
| LIBERO-Long · 100 pairs | 80/100 · 1.727 s TTFA | 79/100 · **1.080 s** TTFA | **1.60×** TTFA |
| LIBERO four suites · 20 pairs | 19/20 · 0.799 s TTFA | 19/20 · **0.476 s** TTFA | **1.68×** TTFA |

The RoboDojo finish check gives 78/100 and 79/100 on the core tasks. The wider snapshot covers 25 of 54 tasks. LIBERO-MAX and LIBERO-Long show complete runs selected for Duplex success, with the paired baseline and timings from each run. See the [protocols and breakdowns](docs/PYRUA_DUPLEX.md) and [archived measurements](docs/benchmarks/).

## Quick Start

Use Linux and Python 3.11 for the simulation setup. Start from a fresh checkout of this branch.

```bash
git clone --branch Duplex --single-branch https://github.com/DAGroup-PKU/PyRUA-Lean.git
cd PyRUA-Lean
```

### Run a LIBERO episode

Follow the [environment guide](install/README.md) for GPU, EGL, and checkpoint prerequisites. Run both terminals from the repository root. Start SAM3 with an accessible checkpoint, then configure the [hosted model](https://pyrua-coder-api.pku-dagroup.com/) or a [local server](serve/README.md).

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

### Live text and WAV input

With a local model server, use the optional terminal input on Linux or macOS. Enter one instruction per line to redirect the arm. Use `/next TEXT` to queue a follow-up task for the same scene, or `/stop` to send a stop event.

```bash
pyrualean play --robot libero_xpl --suite libero_goal --task 0 --seed 40 \
  --model PyRUA-Coder-1.0 --base-url http://127.0.0.1:30000/v1 \
  --sam3-endpoint 127.0.0.1:8455 --out runs/duplex-interactive \
  --duplex --duplex-s3 --duplex-bilingual --duplex-continuous --steering-stdin
```

For audio, also set `--voice-asr-url` to your transcription service or `--voice-whisper-dir` to a local Whisper checkpoint with PyTorch and Transformers installed. Then enter `/wav /absolute/path/clip.wav` for a redirect or `/next-wav /absolute/path/clip.wav` for a follow-up. The optional `--voice-sys1-url` enables spoken intent classification. With a remote service, selected audio is sent to that service. Microphone capture, VAD and model serving are external. [Voice integration](docs/PYRUA_DUPLEX.md#voice)

### Run the tests

Use a separate development environment. Simulator tests require the corresponding [installations](install/README.md) and may skip on a CPU-only machine.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,xpolicylab]'
python -m pytest tests -q -rs
```

### Reproduce simulation evaluations

Run the LIBERO commands inside the LIBERO environment with the local model and SAM3 servers running. For LIBERO-MAX, install [LIBERO-MAX](https://github.com/liberomax/LIBERO-MAX/tree/90536fe4d505f37877dc8d967c44e7f2b529ddb4) and prepare its PRO substrate in a separate directory.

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

For [RoboDojo](install/README.md), run the following in a separate shell on the Isaac Sim machine with the project installed. The installer creates the policy and simulator environments. Source its settings before invoking the runner. Override `--sam3-ckpt` if your checkpoint is elsewhere.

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

### Repository Structure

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

## Acknowledgment

PyRUA-Coder is built on [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) and uses
[SAM3](https://github.com/facebookresearch/sam3) for segmentation. Its robot classes follow the
tool schemas of [RPent](https://github.com/RLinf/RPent), and it is evaluated through
[XPolicyLab](https://github.com/XPolicyLab/XPolicyLab) and the supported simulation suites.

## License

Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE) for third-party software notices.

## Citation

```bibtex
@misc{zhang2026pyruaduplex,
  title  = {{PyRUA-Duplex}},
  author = {Zhang, Yintianrun and
            Zhang, Kewei and
            Huang, Wenbo and
            Lv, Guodong and
            Si, Ruiyang and
            Huang, Ye and
            Gong, Shukai and
            Ruan, Feixiang and
            Huang, Jiayu and
            Chen, Hao and
            Liu, Yichen and
            Zhou, Daquan},
  year   = {2026},
  note   = {Research preview, DAGroup, Peking University},
  url    = {https://ytr-zhang.github.io/pyrua-duplex-preview/}
}

@article{pyruacoder2026,
  title   = {{PyRUA-Coder} 1.0: Towards a Real-Time Open-World Robot-Use Agent},
  author  = {Si, Ruiyang and Lv, Guodong and Huang, Jiayu and Wang, Haoqing and
             Zhang, Xiaoyi and Zhang, Kewei and Ruan, Feixiang and Zhang, Yintianrun and
             Deng, Yufan and Liu, Yichen and Huang, Xu and Huang, Ye and Zhang, Yihao and
             Chen, Hao and Gong, Shukai and Wang, Duomin and Feng, Haiwen and
             Li, Xiuyu and Dong, Zhen and Zhou, Daquan},
  journal = {arXiv preprint arXiv:2612.17172},
  year    = {2026}
}
```

## Community

Join the PyRUA community group on WeChat:

<p align="center">
  <img src="assets/wechat-group.jpg" width="240" alt="PyRUA community WeChat group">
</p>
