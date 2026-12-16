<div align="center">

# PyRUA-Duplex

### A Skydive-Style Full-Duplex & Streaming RUA Harness for PyRUA-Coder 1.0

<p>
  <a href="https://dagroup-pku.github.io/PyRUA-Lean/coder/"><img src="https://img.shields.io/badge/Project-Page-8C0000.svg" alt="Project Page"></a> &ensp;
  <a href="https://arxiv.org/abs/2612.17172"><img src="https://img.shields.io/badge/arXiv-2612.17172-b31b1b.svg" alt="arXiv 2612.17172"></a> &ensp;
  <a href="https://pyrua-coder-api.pku-dagroup.com/"><img src="https://img.shields.io/badge/API-PyRUA--Coder%201.0-1f4e8c.svg" alt="PyRUA-Coder 1.0 API"></a> &ensp;
  <a href="docs/PYRUA_DUPLEX.md"><img src="https://img.shields.io/badge/Docs-Architecture%20%26%20Benchmarks-0ea5e9.svg" alt="Duplex Docs"></a> &ensp;
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-blue.svg" alt="License: Apache 2.0"></a> &ensp;
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.10%2B-3776ab?logo=python&logoColor=white" alt="Python 3.10+"></a>
</p>

</div>

**PyRUA-Duplex** is a **Skydive-style full-duplex and streaming Robot-Use Agent (RUA) harness** for **PyRUA-Coder 1.0** (`Qwen3.8-27B`). Without modifying model weights, tool schemas, or simulator inputs, it turns the blocking turn-based loop into a live streaming runtime (`--duplex`):

- **Streaming Execution & Speculative Prefetch**: incrementally parses and executes robot actions while tokens are still decoding, overlapping LLM inference and SAM3 perception directly with robot motion (**1.46×–1.68×** policy-side speedup, **10/10** RoboDojo core tasks faster).
- **Full-Duplex Dynamic Recovery**: 5 Hz non-privileged RGB-D visual servo and scene-change monitoring lift dynamic success rate by **+5.8 pp** on `LIBERO-MAX Lite-PRO` (**+30 pp** on receptacle relocation).
- **Sub-Millisecond Preemption & Safety**: `0.2 ms` mid-turn SSE stream abort for live goal redirects and instant `ReleaseGate` workspace halt.

---

## Side-by-Side Simulation Demos (Left: Official Release · Right: PyRUA-Duplex)

All comparisons use identical `PyRUA-Coder-1.0` weights, synchronized clocks, and zero privileged state.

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
  <b>5 Hz RGB-D Visual Servo (5.7 cm Slide)</b><br>
  <sub>Tracks moving target with 0 ms LLM latency · 8.38s vs 28.28s (<b>3.37×</b>)</sub>
</td>
<td align="center" valign="top" width="50%">
  <img src="assets/duplex/demo_2a_midflight_redirect.gif" width="100%" alt="Mid-Flight Goal Redirect"><br>
  <b>Mid-Flight User Goal Redirect (0.2 ms Preempt)</b><br>
  <sub>Aborts SSE stream mid-turn · 0 vs 19 wasted steps · 10.56s vs 16.85s</sub>
</td>
</tr>
<tr>
<td align="center" valign="top" colspan="2">
  <img src="assets/duplex/demo_2c_safety_hazard.gif" width="66%" alt="Human Hand Intrusion Safety Halt"><br>
  <b><code>ReleaseGate</code> Workspace Safety Halt</b><br>
  <sub>Freezes at 0 mm/s (0 vs 28 violation steps) and still finishes first (13.30s vs 15.01s)</sub>
</td>
</tr>
</table>

---

## Architecture Overview

PyRUA-Duplex implements the Skydive-style full-duplex and streaming RUA harness under [`src/pyrualean/skydive/`](src/pyrualean/skydive/):

```mermaid
flowchart LR
    V["RGB-D Stream<br/>(FrameDiff + Async IO)"] --> KW["Hysteresis KV Window<br/>(90–93% Prefix Hit)"]
    U["Live Steering / Safety<br/>(EventBus &lt;0.5 ms)"] --> SC["SteeringChannel +<br/>ReleaseGate (T1/T2)"]
    KW --> LLM["Qwen3.8-27B<br/>(SSE Streaming)"]
    LLM --> SP["Incremental AST<br/>Statement Parser"]
    SP --> PF["Speculative SAM3<br/>Prefetcher (97.8% Hit)"]
    SP --> EX["Streaming Cell Executor<br/>(Decode/Action Overlap)"]
    PF --> EX
    SC --> EX
    EX --> R0["Tier-0 Reflexes (5–20 Hz)<br/>VisualServo · SceneChange · Slip · Micro-Chunk"]
    R0 --> ENV["Simulators<br/>(LIBERO · LIBERO-MAX · RoboDojo · RoboTwin)"]
```

| Layer | Module | Role |
| :--- | :--- | :--- |
| **Streaming Execution** | `duplex_runtime.py`, `stream_parser.py` | Incrementally parses live SSE tokens into executable statements and dispatches robot calls while later tokens are still decoding (`1.46×–1.68×` faster TTFA). |
| **Speculative Perception** | `perception.py` | Extracts `robo.locate(...)` / `robo.segment(...)` prompts mid-stream and prefetches SAM3 asynchronously (`97.8%` LIBERO hit rate), with per-camera lazy vision and async PNG persistence. |
| **Tier-0 Reflexes** | `reflex.py`, `hooks.py`, `frame_diff.py` | 5 Hz non-privileged RGB-D visual servo (`VisualTargetTracker`), carry-aware `SceneChangeMonitor`, 20 Hz `SlipMonitor`, and RoboDojo `step_chunk` micro-chunking. |
| **Preemption & Safety** | `safety.py`, `reflex.py` | `< 0.5 ms` `SteeringChannel` interrupts (clean SSE stream + motion abort) and `ReleaseGate` + T1/T2 safety probes. |
| **Pipelined Streaming & Voice (Opt-In)** | `streaming_prompts.py`, `voice.py` | 1-cell Move-First streaming, assistant prefill, motion-boundary coalescing, opt-in cross-turn lookahead with Arrival Consistency Gate (`--duplex-s3`), and two-phase EN/ZH voice steering + continuous sessions (`--duplex-bilingual`, `--duplex-continuous`). |
| **Hysteresis KV Cache** | `kv_window.py` | Append-only prefix preservation with hysteresis vision windowing to prevent multi-turn KV cache thrashing. |

---

## Simulation Benchmark Results

All evaluations use identical `PyRUA-Coder-1.0` (`Qwen3.8-27B`) weights and zero privileged simulator state. Speedups below report **policy-side latency** (excluding fixed simulator physics and rendering overhead) and are achieved **purely by the full-duplex and streaming harness**.

| Benchmark | PyRUA-Coder Release | PyRUA-Duplex | Policy-Side Gain |
| :--- | :---: | :---: | :--- |
| **RoboDojo** | Solved 79.0% · Policy 121.9s | **Solved 81.0%** · **Policy 83.6s** | **1.46×** policy speedup (up to **1.76×**, **10/10** tasks faster) · **+2.0 pp** SR |
| **LIBERO-MAX Lite-PRO** | Dyn 65.8% · TTFA 2.00s | **Dyn 71.7%** · **TTFA 1.37s** | **1.46×** TTFA · **10.4s/ep** decode overlapped · **+5.8 pp** Dyn SR |
| **LIBERO-Long** | 80.0% · TTFA 1.73s | 79.0% · **TTFA 1.08s** | **1.60×** TTFA · **13.1s/ep** decode overlapped |
| **LIBERO 4-Suite** | 95.0% · TTFA 0.80s | **95.0%** · **TTFA 0.48s** | **1.68×** TTFA · **4.1s/ep** decode overlapped |

<sub>Full per-task breakdowns, end-to-end timings, ablations, and raw JSON logs are in [`docs/PYRUA_DUPLEX.md`](docs/PYRUA_DUPLEX.md) and [`docs/benchmarks/`](docs/benchmarks/). Full 54-task RoboDojo evaluation is finishing and will be updated upon completion.</sub>

---

## Quick Start

### 1. Run any simulation episode in full-duplex streaming mode (`--duplex`)

Works with both the hosted [PyRUA-Coder 1.0 API](https://pyrua-coder-api.pku-dagroup.com/) and local SGLang / vLLM OpenAI-compatible servers:

```bash
# Single LIBERO episode with PyRUA-Duplex enabled
pyrualean play --robot libero --suite libero_goal --task 0 --seed 40 \
  --model PyRUA-Coder-1.0 \
  --base-url https://pyrua-coder-api.pku-dagroup.com/v1 \
  --api-key-env PYRUA_CODER_API_KEY \
  --sam3 127.0.0.1:8455 \
  --duplex

# Opt-in S3 pipelined streaming + bilingual voice / continuous multi-task mode
pyrualean play --robot libero --suite libero_goal --task 0 --seed 40 \
  --model PyRUA-Coder-1.0 --base-url http://127.0.0.1:30000/v1 \
  --sam3 127.0.0.1:8455 --duplex --duplex-s3 --duplex-bilingual --duplex-continuous

# Enable PyRUA-Duplex in RoboDojo XPolicyLab deploy.py
export PYRUALEAN_DUPLEX=1
export PYRUALEAN_TRANSIT_CHUNK=16
export PYRUALEAN_CARRY_CHUNK=12
export PYRUALEAN_LAZY_VISION=1
export PYRUALEAN_KV_VISION_HI=48
export PYRUALEAN_KV_VISION_LO=20
```

### 2. Run the unit test suite (`492 passed`)

```bash
PYTHONPATH=src python3 -m pytest tests/ -q
```

### 3. Reproduce benchmarks & side-by-side demos

```bash
# Paired LIBERO-MAX Lite-PRO
PYTHONPATH=src python3 -u benchmarks/libero_max_bench.py \
  --manifest /path/to/LIBERO-MAX/lite_pro_240.json \
  --modes release,pyrua_duplex --workers 4 \
  --base-url http://127.0.0.1:30000/v1 --model PyRUA-Coder-1.0 \
  --sam3-endpoint 127.0.0.1:8455 --out runs/libero_max_lite_pro

# Paired RoboDojo
PYTHONPATH=src python3 -u benchmarks/robodojo_bench.py \
  --tasks stack_blocks,swap_T,cover_blocks,align_blocks,general_pickup \
  --layouts 0,1,2,3,4,5,6,7,8,9 --modes release,pyrua_duplex --episode-end finish \
  --base-url http://127.0.0.1:30000/v1 --model PyRUA-Coder-1.0 \
  --out runs/robodojo_bench

# Paired LIBERO-Long
PYTHONPATH=src python3 -u benchmarks/rt_bench.py \
  --suite libero_long --modes release,pyrua_duplex --seeds 40,41,42,43,44,45,46,47,48,49 \
  --base-url http://127.0.0.1:30000/v1 --model PyRUA-Coder-1.0 \
  --sam3-endpoint 127.0.0.1:8455 --out runs/libero_long

# Render side-by-side LIBERO-MAX demo MP4 + GIF
PYTHONPATH=src python3 benchmarks/render_libero_max_demos.py \
  --release-dir runs/demos/case/release --duplex-dir runs/demos/case/pyrua_duplex \
  --out-mp4 demos/case.mp4 --out-gif demos/case.gif --fps 10 --speed 2.0
```

---

## Upstream PyRUA-Coder 1.0 Setup & Simulation Environments

PyRUA-Coder 1.0 is a 27B robot-use agent built on Qwen3.8-27B and trained only in simulation.
Sign in at [pyrua-coder-api.pku-dagroup.com](https://pyrua-coder-api.pku-dagroup.com/) with GitHub to create an API key, or serve a local OpenAI-compatible endpoint. See [`install/README.md`](install/README.md) for SAM3 and simulator environment scripts (`LIBERO`, `LIBERO-PRO`, `RoboDojo`, `RoboTwin 2.0`, `RoboLab-120`).

```bash
# Terminal 1: SAM3 segmentation service behind robo.locate
bash install/sam3.sh envs/sam3 && source envs/sam3/pyrua-sam3.env
python -m pyrualean.hosts.sam3_service --port 8455 --gpu 0

# Terminal 2: verify API & run LIBERO
export PYRUA_CODER_API_KEY=<your key>
bash install/libero.sh envs/libero && source envs/libero/pyrua-libero.env
python serve/check_server.py --base-url https://pyrua-coder-api.pku-dagroup.com/v1 \
    --api-key-env PYRUA_CODER_API_KEY
```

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
tests/                   492 unit & integration tests (test_skydive_duplex.py, test_skydive_s3_voice.py)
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
