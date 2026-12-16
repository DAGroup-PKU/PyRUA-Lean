<div align="center">

# PyRUA-Duplex (PyRUA-Coder 1.0 · Full-Duplex Real-Time Harness)

### Skydive-Style Full-Duplex Execution, 5 Hz Visual Servo & Sub-Millisecond Preemption for Real-Time Robot-Use Agents

<p>
  <a href="https://dagroup-pku.github.io/PyRUA-Lean/coder/"><img src="https://img.shields.io/badge/Project-Page-8C0000.svg" alt="Project Page"></a> &ensp;
  <a href="https://arxiv.org/abs/2612.17172"><img src="https://img.shields.io/badge/arXiv-2612.17172-b31b1b.svg" alt="arXiv 2612.17172"></a> &ensp;
  <a href="https://pyrua-coder-api.pku-dagroup.com/"><img src="https://img.shields.io/badge/API-PyRUA--Coder%201.0-1f4e8c.svg" alt="PyRUA-Coder 1.0 API"></a> &ensp;
  <a href="docs/PYRUA_DUPLEX.md"><img src="https://img.shields.io/badge/Docs-Architecture%20%26%20Benchmarks-0ea5e9.svg" alt="Duplex Docs"></a> &ensp;
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-blue.svg" alt="License: Apache 2.0"></a> &ensp;
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.10%2B-3776ab?logo=python&logoColor=white" alt="Python 3.10+"></a>
</p>

</div>

**`pyrua-duplex`** upgrades the official [PyRUA-Coder 1.0](https://github.com/DAGroup-PKU/PyRUA-Lean/tree/Coder) harness from a blocking turn-based loop into a **Skydive-style full-duplex runtime** (`--duplex`), built specifically for fast small-footprint VLMs (**Qwen3.8-27B / PyRUA-Coder-1.0**):

- **Zero weight changes & zero privileged ground truth**: identical `PyRUA-Coder-1.0` model, identical tool schema, and identical RGB-D sensor inputs—every speedup and accuracy gain comes purely from the full-duplex harness.
- **Faster on static & long-horizon tasks**: **1.24×–1.33×** faster across LIBERO 4-Suite (`17/20` wins) and **1.39× all / 1.43× warm mean (1.65× warm median)** faster across **10 official Isaac Sim 5.1 RoboDojo tasks (`28/30` pairs faster, `p = 4.34e-7`)**, while **gaining `+6.7%` official `finish_success`** (`76.7% → 83.3%`).
- **True full-duplex real-time interaction**: **`0.2 ms`** mid-flight preemption on user redirects (`0` vs `15.6` wasted steps), **`0.00` vs `12.27`** human-hand safety violations via `ReleaseGate`, **`2.14×–3.37×`** speedup on silently moving targets via 5 Hz RGB-D visual servo, and **20 Hz grasp-slip reflex** (`-51%` wasted transit steps).

---

## Side-by-Side Live Demos (Left: Official Release · Right: PyRUA-Duplex)

All comparisons use **identical `Qwen3.8-27B` BF16+MTP weights**, **synchronized real wall-clock stopwatches**, and **zero privileged simulator state**.

### 1. Live Moving Target (5.7 cm Slide · Zero Notice · 5 Hz Visual Servo) — **`3.37× Faster`** (`8.38s` vs `28.28s`)

<p align="center">
  <img src="assets/duplex/demo_2b_moving_target.gif" width="96%" alt="Moving Target 3.37x Speedup">
</p>

> The bowl slides 5.7 cm mid-descent with zero notification to either harness. Release grasps empty air and recovers over 17 turns (`28.28s`); PyRUA-Duplex's cyan 5 Hz mask-template visual servo tracks the bowl at 0.6 mm accuracy with **0 ms LLM latency** and catches it on the first try in 6 turns (`8.38s`).

### 2. Mid-Flight User Goal Redirect (Live Barge-In) — **`1.60× Faster` · `0` vs `19` Wasted Steps · `0.2 ms` Preempt**

<p align="center">
  <img src="assets/duplex/demo_2a_midflight_redirect.gif" width="96%" alt="Mid-Flight Goal Redirect">
</p>

> Mid-approach toward the wine bottle, the user overrides the instruction to *"Put the bowl on the stove"*. Release ignores the override until its full cell finishes (`19` wasted steps, `1.52s` reaction, `16.85s` total); PyRUA-Duplex aborts the SSE stream in `0.2 ms` (`0` wasted steps, `0.55s` reaction, `10.56s` total).

### 3. Synchronized 2.5s Human Hand Intrusion (`ReleaseGate` Safety Halt) — **`0` vs `28` Violations · Still `1.13× Faster`!**

<p align="center">
  <img src="assets/duplex/demo_2c_safety_hazard.gif" width="96%" alt="Human Hand Intrusion Safety Halt">
</p>

> A human hand enters both workspaces on the exact same frame (`t = 5.00s → 7.50s`, `0.4 ms` sync). Release plows straight through the hand (`28` violation steps, `15.01s`); PyRUA-Duplex freezes immediately at `0 mm/s` (`0` violations), resumes the instant the hand exits, and **still finishes first (`13.30s`) even including the 2.5s freeze**.

### 4. Official Isaac Sim 5.1 RoboDojo & LIBERO Speed Races

<table>
<tr>
<td align="center" valign="top" width="50%">
  <img src="assets/duplex/demo_robodojo_conveyor_l1.gif" width="100%" alt="RoboDojo Conveyor Pick"><br>
  <b>RoboDojo · Moving Conveyor Pick (Warm)</b><br>
  <sub><code>51.4s</code> vs <code>128.3s</code> (<b>2.50× faster</b>)</sub>
</td>
<td align="center" valign="top" width="50%">
  <img src="assets/duplex/demo_robodojo_stack_blocks_l2.gif" width="100%" alt="RoboDojo Stack Blocks"><br>
  <b>RoboDojo · Stack Three Blocks (1× Real-Time)</b><br>
  <sub>Same 10 turns · <code>41.6s</code> vs <code>61.9s</code> (<b>1.49× faster</b>)</sub>
</td>
</tr>
<tr>
<td align="center" valign="top" width="50%">
  <img src="assets/duplex/demo_robodojo_cover_blocks_l2.gif" width="100%" alt="RoboDojo Cover Blocks"><br>
  <b>RoboDojo · Cover Blocks (Warm · Both 3/3)</b><br>
  <sub><code>67.1s</code> vs <code>122.1s</code> (<b>1.82× faster</b>)</sub>
</td>
<td align="center" valign="top" width="50%">
  <img src="assets/duplex/demo_1_libero_speed_race.gif" width="100%" alt="LIBERO Speed Race"><br>
  <b>LIBERO · Static Speed Race (1× Real-Time)</b><br>
  <sub>Same 8 turns · <code>8.84s</code> vs <code>12.04s</code> (<b>1.36×</b> · TTFA <b>2.15×</b>)</sub>
</td>
</tr>
</table>

---

## Architecture Overview

PyRUA-Duplex decomposes the Skydive full-duplex blueprint into a modular, zero-retraining package under [`src/pyrualean/skydive/`](src/pyrualean/skydive/):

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
    EX --> R0["Tier-0 Reflexes (5–20 Hz)<br/>VisualServo · Slip · Stall · 5 Hz Micro-Chunk"]
    R0 --> ENV["Robot / Sim<br/>(LIBERO · RoboDojo · Real)"]
```

| Layer | Module | Role |
| :--- | :--- | :--- |
| **Streaming Execution** | `duplex_runtime.py`, `stream_parser.py` | Parses top-level Python statements from live SSE tokens and dispatches robot calls while later tokens are still decoding (`1.91×` faster TTFA). |
| **Speculative Perception** | `perception.py` | Extracts `robo.locate(...)` / `robo.segment(...)` prompts mid-stream and prefetches SAM3 asynchronously (`97.8%` LIBERO / `55.7%` RoboDojo hit rate). |
| **Tier-0 Reflexes (System 1)** | `reflex.py`, `hooks.py` | 5 Hz non-privileged RGB-D mask visual servo (`VisualTargetTracker`), 20 Hz gripper-opening `SlipMonitor`, `StallMonitor`, and 5 Hz `step_chunk` RoboDojo transit micro-chunking. |
| **Preemption & Safety Gate** | `safety.py`, `reflex.py` | `< 0.5 ms` `SteeringChannel` interrupts (cancels SSE stream + active motion cleanly) and two-tier `ReleaseGate` + T1/T2 safety probes. |
| **Hysteresis KV Cache** | `kv_window.py`, `frame_diff.py` | Append-only prefix preservation with hysteresis compression (`hi=14, lo=4`) to prevent multi-turn prompt bloat without per-turn KV thrashing. |

---

## Benchmark Summary (460 Paired Episodes · Zero Privileged Ground Truth)

Full per-task breakdowns, ablations, and raw JSON summaries are in [**`docs/PYRUA_DUPLEX.md`**](docs/PYRUA_DUPLEX.md) and [`docs/benchmarks/`](docs/benchmarks/).

| Benchmark (Identical `Qwen3.8-27B` Weights) | PyRUA-Coder **Release** | **PyRUA-Duplex (Ours)** | Key Gain |
| :--- | :---: | :---: | :--- |
| **Official RoboDojo 10 Tasks** (`30` pairs / `60` eps, Isaac Sim 5.1 BF16) | Finish `23/30 (76.7%)`<br>All `119.88s` · Warm `102.40s` (med `108.38s`) | **Finish `25/30 (83.3%)`**<br>**All `86.13s` · Warm `71.73s` (med `65.81s`)** | **`+6.7%` accuracy** (6/10 tasks 100%)<br>**`28/30 (93.3%)` faster** (`p = 4.34e-7`)<br>**`1.43×` warm mean / `1.65×` median** |
| **LIBERO 4-Suite 20 Tasks** (`goal`/`spatial`/`object`/`10`, `40` eps BF16) | `19/20 (95%)`<br>Mean `15.58s` (med `12.92s`) | **`19/20 (95%)`**<br>**Mean `12.56s` (med `10.10s`)** | **`17/20 (85%)` faster** · **`1.24×` / `1.28×` med**<br>`libero_10` 5/5 at **`1.33×`** · TTFA **`1.68×`** |
| **LIBERO `RT-Bench` 3-Seed** (5 real-time scenarios, `180` eps BF16) | Safe `70/90 (77.8%)`<br>Mean `15.39s` · TTFA `0.902s` | **Safe `85/90 (94.4%)`**<br>**Mean `12.32s` · TTFA `0.472s`** | **`+16.7%` safe-success** · **`1.25×`** (`76/90`, `p=1.78e-11`)<br>TTFA **`1.91×`** · Moving Target **`2.14×` med**<br>Hazards **`0.00` vs `12.27`** · Redirect **`0.0` vs `15.6`** waste |
| **`RT-Bench` + `W4MLP-FP8Attn`** (`90` eps Seed 40 vs BF16 Release) | BF16 Rel Safe `23/30 (76.7%)`<br>Mean `15.45s` | **Safe `30/30 (100%)`**<br>**Mean `10.94s` (`10.76s` PNG)** | **`+23.3%` safe-success** · **`1.41×–1.44×`**<br>Moving Target **`2.48×` (`8.66s`)** · Peak `309 tok/s` |

---

## Quick Start with PyRUA-Duplex

### 1. Run any episode in full-duplex mode (`--duplex`)

Works with both the hosted [PyRUA-Coder 1.0 API](https://pyrua-coder-api.pku-dagroup.com/) and local SGLang / vLLM OpenAI-compatible servers:

```bash
# Single LIBERO episode with PyRUA-Duplex enabled
pyrualean play --robot libero --suite libero_goal --task 0 --seed 40 \
  --model PyRUA-Coder-1.0 \
  --base-url https://pyrua-coder-api.pku-dagroup.com/v1 \
  --api-key-env PYRUA_CODER_API_KEY \
  --sam3 127.0.0.1:8455 \
  --duplex

# Enable PyRUA-Duplex in RoboDojo XPolicyLab deploy.py via environment variable
export PYRUALEAN_DUPLEX=1
export PYRUALEAN_DUPLEX_TRANSIT_CHUNK=3
export PYRUALEAN_DUPLEX_KV_HI=14
export PYRUALEAN_DUPLEX_KV_LO=4
```

### 2. Run the unit test suite (`445 passed`)

```bash
PYTHONPATH=src python3 -m pytest tests/ -q
```

### 3. Reproduce benchmarks & side-by-side demos

```bash
# Paired RT-Bench (5 real-time interactive scenarios: static, redirect, moving target, hazard, slip)
PYTHONPATH=src python3 -u benchmarks/rt_bench.py \
  --suite all --modes release,skydive_duplex --seeds 40,41,42 \
  --base-url http://127.0.0.1:30000/v1 --model PyRUA-Coder-1.0 \
  --sam3-endpoint 127.0.0.1:8455 --out runs/rt_bench

# Paired LIBERO 4-suite (20 tasks across goal / spatial / object / 10)
PYTHONPATH=src python3 -u benchmarks/rt_bench.py \
  --suite libero_4suite --modes release,skydive_duplex --seeds 40 \
  --base-url http://127.0.0.1:30000/v1 --model PyRUA-Coder-1.0 \
  --sam3-endpoint 127.0.0.1:8455 --out runs/libero_4suite

# Record 1x real-time side-by-side LIBERO demos (MP4 + GIF)
PYTHONPATH=src python3 -u benchmarks/record_libero_demos.py \
  --base-url http://127.0.0.1:30000/v1 --model PyRUA-Coder-1.0 \
  --sam3-endpoint 127.0.0.1:8455 --out demos/libero
```

---

## Upstream PyRUA-Coder 1.0 Setup & Environments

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
src/pyrualean/           Core PyRUA-Coder harness (prompt, sandbox, Robot API, hosts)
src/pyrualean/skydive/   PyRUA-Duplex full-duplex engine (streaming, prefetch, reflexes, safety, KV window)
benchmarks/              Paired RT-Bench, LIBERO 4-suite, RoboDojo runner & side-by-side demo recorders
docs/                    Architecture & benchmark documentation + raw summary JSONs
serve/                   Server verification & SGLang serving scripts
eval/                    Official benchmark protocols, runner and summary
install/                 Environment scripts for SAM3 and simulators
integrations/            XPolicyLab policies for RoboDojo and RoboTwin (with PYRUALEAN_DUPLEX=1 hook)
tests/                   445 unit & integration tests (including tests/test_skydive_duplex.py)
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
