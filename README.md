<div align="center">

# PyRUA-Duplex (PyRUA-Coder 1.0 · Full-Duplex Simulation Harness)

### Full-Duplex Execution, 5 Hz Non-Privileged RGB-D Visual Servo & Sub-Millisecond Preemption for Real-Time Robot-Use Agents

<p>
  <a href="https://dagroup-pku.github.io/PyRUA-Lean/coder/"><img src="https://img.shields.io/badge/Project-Page-8C0000.svg" alt="Project Page"></a> &ensp;
  <a href="https://arxiv.org/abs/2612.17172"><img src="https://img.shields.io/badge/arXiv-2612.17172-b31b1b.svg" alt="arXiv 2612.17172"></a> &ensp;
  <a href="https://pyrua-coder-api.pku-dagroup.com/"><img src="https://img.shields.io/badge/API-PyRUA--Coder%201.0-1f4e8c.svg" alt="PyRUA-Coder 1.0 API"></a> &ensp;
  <a href="docs/PYRUA_DUPLEX.md"><img src="https://img.shields.io/badge/Docs-Architecture%20%26%20Benchmarks-0ea5e9.svg" alt="Duplex Docs"></a> &ensp;
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-blue.svg" alt="License: Apache 2.0"></a> &ensp;
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.10%2B-3776ab?logo=python&logoColor=white" alt="Python 3.10+"></a>
</p>

</div>

**`PyRUA-Duplex`** (`Duplex` branch of [`DAGroup-PKU/PyRUA-Lean`](https://github.com/DAGroup-PKU/PyRUA-Lean/tree/Coder)) upgrades the official **PyRUA-Coder 1.0** simulation harness from a blocking turn-based loop into a **Skydive-style full-duplex runtime** (`--duplex`), designed specifically for fast 27B VLMs (**`Qwen3.8-27B` / `PyRUA-Coder-1.0`**) across simulation benchmarks (`LIBERO`, `LIBERO-Long`, `LIBERO-MAX Lite-PRO`, `LIBERO RT-Bench`, `RoboDojo` / Isaac Sim 5.1, `RoboTwin 2.0`):

- **Zero weight changes, zero privileged ground truth, simulation-only**: identical `PyRUA-Coder-1.0` weights, identical tool schema, and identical RGB-D sensor observations—every speedup and accuracy gain comes purely from the full-duplex harness.
- **Strong gains under mid-execution dynamic interventions (`LIBERO-MAX Lite-PRO`, 240 pairs / 960 eps per run)**:
  - **Base-Zero-FP release (`v3.3`)**: **Base `+2.91 pp`** (`76.67% → 79.58%`), **`1.15×`** faster wall-clock (`32.96s → 28.58s`), **`1.47×`** faster TTFA (`2.01s → 1.37s`); **Dynamic `+0.41 pp`** (`67.92% → 68.33%`), **`1.13×`** wall (`37.88s → 33.55s`), **`1.39×`** TTFA (`receptacle_relocation +26.7 pp & 1.34×`, `camera_shift +10.0 pp & 1.11×`).
  - **Dynamic-Reactive profile (`v3`)**: **Dynamic `+5.84 pp`** (`65.83% → 71.67%`), cuts paired dynamic decay **`Δ: −12.92 pp → −6.25 pp (+6.67 pp)`** (`receptacle_relocation +30.0 pp`, `distractor_burst +20.0 pp`, `target_relocation +10.0 pp`), **`1.14×` / `1.13×`** wall (**`1.24×`** dynamic median), **`1.46×` / `1.40×`** TTFA.
- **Faster on static & long-horizon simulation benchmarks**:
  - **Official RoboDojo 10-Task Core (`60` eps, Isaac Sim 5.1)**: **`+6.7 pp`** `finish_success` (`76.7% → 83.3%`), **`1.39×`** all / **`1.43×`** warm mean (**`1.65×`** warm median), **`28/30 (93.3%)`** faster (`p = 4.34e-7`).
  - **Official RoboDojo 54-Task × 10-Seed (`v4`, 25/54 tasks = 500 paired eps completed so far, `0` errors)**: **`1.32×`** policy wall speedup (`174.7s → 132.1s`, `24/25` tasks faster), **`+6.67 pp`** on `_random` tasks (`76.7% → 83.3%`).
  - **LIBERO 4-Suite (`40` eps)** & **LIBERO-Long 10-Seed (`200` eps)**: **`1.24×` / `1.28×` med** on 4-Suite (`95%` vs `95%`, `libero_10` `1.33×`, TTFA `1.68×`); **`1.14×`** median wall & **`1.60×`–`1.65×`** TTFA on 10-seed `LIBERO-Long`.
- **True full-duplex real-time interaction (`RT-Bench` 3-Seed, 180 eps)**: **`+16.7 pp`** Safe-Success (`77.8% → 94.4%`), **`0.20 ms`** mid-flight preemption (`0.0` vs `15.6` wasted steps), **`0.00` vs `12.27`** human-hand safety violations via `ReleaseGate`, **`2.14×`–`3.37×`** speedup on silently moving targets via 5 Hz RGB-D visual servo, and **20 Hz grasp-slip reflex** (`−51%` wasted transit steps).

---

## Side-by-Side Live Simulation Demos (Left: Official Release · Right: PyRUA-Duplex)

All comparisons use **identical `Qwen3.8-27B` BF16+MTP weights**, **synchronized real wall-clock stopwatches**, and **zero privileged simulator state**.

### 1. `LIBERO-MAX` Mid-Execution Dynamic Interventions (Release FAIL → PyRUA-Duplex PASS)

<table>
<tr>
<td align="center" valign="top" width="50%">
  <img src="assets/duplex/demo_libero_max_receptacle_relocation.gif" width="100%" alt="LIBERO-MAX Receptacle Relocation"><br>
  <b>Receptacle Relocated Mid-Task (2× Real-Time)</b><br>
  <sub>Release <b>FAIL</b> (<code>54.5s</code>, 18 turns) · PyRUA-Duplex <b>PASS</b> (<b><code>16.2s</code></b>, 6 turns · <b>3.37× faster</b>)</sub>
</td>
<td align="center" valign="top" width="50%">
  <img src="assets/duplex/demo_libero_max_target_relocation.gif" width="100%" alt="LIBERO-MAX Target Relocation"><br>
  <b>Target Relocated +12 cm Mid-Approach (2× Real-Time)</b><br>
  <sub>Release <b>FAIL</b> (<code>43.1s</code>, 16 turns) · PyRUA-Duplex <b>PASS</b> (<b><code>15.6s</code></b>, 6 turns · <b>2.77× faster</b>)</sub>
</td>
</tr>
<tr>
<td align="center" valign="top" colspan="2">
  <img src="assets/duplex/demo_libero_max_camera_shift.gif" width="66%" alt="LIBERO-MAX Camera Shift"><br>
  <b>Sudden Camera Viewpoint Shift (+18° / +12 FOV, 2× Real-Time)</b><br>
  <sub>Release <b>FAIL</b> (<code>48.1s</code>, 14 turns) · PyRUA-Duplex <b>PASS</b> (<b><code>26.6s</code></b>, 9 turns · <b>1.81× faster</b>)</sub>
</td>
</tr>
</table>

### 2. Real-Time Full-Duplex Interaction Demos (`RT-Bench`, 1× Real-Time)

#### Moving Target (5.7 cm Slide · Zero Notice · 5 Hz Visual Servo) — **`3.37× Faster`** (`8.38s` vs `28.28s`)

<p align="center">
  <img src="assets/duplex/demo_2b_moving_target.gif" width="94%" alt="Moving Target 3.37x Speedup">
</p>

> The bowl slides 5.7 cm mid-descent with zero notification to either harness. Release grasps empty air and recovers over 17 turns (`28.28s`); PyRUA-Duplex's cyan 5 Hz RGB-D mask-template visual servo tracks the bowl at 0.6 mm accuracy with **0 ms LLM latency** and catches it on the first try in 6 turns (`8.38s`).

#### Mid-Flight User Goal Redirect (Live Barge-In) — **`1.60× Faster` · `0` vs `19` Wasted Steps · `0.2 ms` Preempt**

<p align="center">
  <img src="assets/duplex/demo_2a_midflight_redirect.gif" width="94%" alt="Mid-Flight Goal Redirect">
</p>

> Mid-approach toward the wine bottle, the user overrides the instruction to *"Put the bowl on the stove"*. Release ignores the override until its full cell finishes (`19` wasted steps, `1.52s` reaction, `16.85s` total); PyRUA-Duplex aborts the SSE stream in `0.2 ms` (`0` wasted steps, `0.55s` reaction, `10.56s` total).

#### Synchronized 2.5s Human Hand Intrusion (`ReleaseGate` Safety Halt) — **`0` vs `28` Violations · Still `1.13× Faster`**

<p align="center">
  <img src="assets/duplex/demo_2c_safety_hazard.gif" width="94%" alt="Human Hand Intrusion Safety Halt">
</p>

> A human hand enters both workspaces on the exact same frame (`t = 5.00s → 7.50s`, `0.4 ms` sync). Release plows straight through the hand (`28` violation steps, `15.01s`); PyRUA-Duplex freezes immediately at `0 mm/s` (`0` violations), resumes the instant the hand exits, and **still finishes first (`13.30s`) even including the 2.5s freeze**.

### 3. Official Isaac Sim 5.1 RoboDojo & LIBERO Speed Races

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
    EX --> R0["Tier-0 Reflexes (5–20 Hz)<br/>VisualServo · SceneChange · Slip · Micro-Chunk"]
    R0 --> ENV["Simulators<br/>(LIBERO · LIBERO-MAX · RoboDojo · RoboTwin)"]
```

| Layer | Module | Role |
| :--- | :--- | :--- |
| **Streaming Execution** | `duplex_runtime.py`, `stream_parser.py` | Parses top-level Python statements from live SSE tokens and dispatches robot calls while later tokens are still decoding (`1.47×–1.91×` faster TTFA); drains non-preempted Python errors cleanly to protect hybrid Mamba-SSM RadixCache. |
| **Speculative Perception** | `perception.py` | Extracts `robo.locate(...)` / `robo.segment(...)` prompts mid-stream and prefetches SAM3 asynchronously (`97.8%` LIBERO hit rate), plus per-camera lazy vision materialization and async PNG persistence. |
| **Tier-0 Reflexes (System 1)** | `reflex.py`, `hooks.py`, `frame_diff.py` | 5 Hz non-privileged RGB-D visual servo (`VisualTargetTracker` with projected-box SAM3 guard & template reacquisition), carry-aware `SceneChangeMonitor` (`is_carrying` arm+payload dilation), 20 Hz `SlipMonitor`, and RoboDojo `step_chunk` transit/carry micro-chunking (`transit=16, carry=12`). |
| **Preemption & Safety Gate** | `safety.py`, `reflex.py` | `< 0.5 ms` `SteeringChannel` interrupts (cancels SSE stream + active motion cleanly) and two-tier `ReleaseGate` + T1/T2 pre-execution safety probes. |
| **Hysteresis KV Cache** | `kv_window.py` | Append-only prefix preservation with task-appropriate hysteresis bounds (`hi=14, lo=4` on LIBERO; `hi=48, lo=20, 110K` on long-horizon RoboDojo) to eliminate Radix KV thrashing. |

---

## Simulation Benchmark Summary (Strictly Paired · Zero Privileged Ground Truth)

Full per-task/per-event breakdowns, 4-run `LIBERO-MAX` ablations, and raw JSON summaries are in [**`docs/PYRUA_DUPLEX.md`**](docs/PYRUA_DUPLEX.md) and [`docs/benchmarks/`](docs/benchmarks/).

| Benchmark (Identical `Qwen3.8-27B` BF16+MTP Weights) | PyRUA-Coder **Release** | **PyRUA-Duplex (Ours)** | Key Gain |
| :--- | :---: | :---: | :--- |
| **`LIBERO-MAX Lite-PRO` v3.3** (`240` pairs / `960` eps, Base-Zero-FP) | Base `76.67%` (`32.96s` / TTFA `2.01s`)<br>Dyn `67.92%` (`37.88s` / TTFA `1.93s`) | **Base `79.58%`** (**`28.58s`** / TTFA **`1.37s`**)<br>**Dyn `68.33%`** (**`33.55s`** / TTFA **`1.39s`**) | **Base `+2.91 pp`** · **`1.15×` wall** · **`1.47×` TTFA**<br>Dyn **`+0.41 pp`** · **`1.13×` wall** (`receptacle +26.7 pp`) |
| **`LIBERO-MAX Lite-PRO` v3** (`240` pairs / `960` eps, Dynamic-Reactive) | Base `78.75%` (`32.99s`)<br>Dyn `65.83%` (`37.91s`, `Δ −12.92 pp`) | Base `77.92%` (**`28.91s`**)<br>**Dyn `71.67%`** (**`33.43s`**, **`Δ −6.25 pp`**) | **Dyn `+5.84 pp`** · **Decay `Δ +6.67 pp`**<br>**`1.14×` / `1.13×` wall** (`1.24×` dyn med) · **`1.46×` TTFA** |
| **Official RoboDojo 10-Task Core** (`30` pairs / `60` eps, Isaac Sim 5.1) | Finish `23/30 (76.7%)`<br>All `119.88s` · Warm `102.40s` (med `108.38s`) | **Finish `25/30 (83.3%)`**<br>**All `86.13s` · Warm `71.73s` (med `65.81s`)** | **`+6.7 pp` accuracy** (6/10 tasks 100%)<br>**`28/30 (93.3%)` faster** (`p = 4.34e-7`)<br>**`1.43×` warm mean / `1.65×` median** |
| **Official RoboDojo 54-Task × 10-Seed** (`v4`, `25/54` tasks / `500` eps done*) | Bud `48.4%` · Fin `48.0%`<br>Policy `174.7s` · Total `213.5s` | Bud `47.6%` · Fin `46.8%` (`_random` **`83.3%`** vs `76.7%`)<br>**Policy `132.1s` · Total `168.9s`** | **`1.32×` policy wall** (`24/25` tasks faster)<br>**`+6.67 pp`** on `_random` tasks · **`0` errors** |
| **`LIBERO-Long` 10-Seed** (`10` tasks × `10` seeds = `200` eps, v3) | `80.0%` (`47.34s` / med `40.07s` / TTFA `1.73s`) | `79.0%` (**`43.22s`** / med **`35.05s`** / TTFA **`1.08s`**) | **`1.14×` median wall** · **`1.60×` TTFA**<br>`13.05s`/ep decode/action overlap saved |
| **LIBERO 4-Suite 20 Tasks** (`goal`/`spatial`/`object`/`10`, `40` eps) | `19/20 (95%)`<br>Mean `15.58s` (med `12.92s`) | **`19/20 (95%)`**<br>**Mean `12.56s` (med `10.10s`)** | **`17/20 (85%)` faster** · **`1.24×` / `1.28×` med**<br>`libero_10` 5/5 at **`1.33×`** · TTFA **`1.68×`** |
| **LIBERO `RT-Bench` 3-Seed** (5 real-time scenarios, `180` eps) | Safe `70/90 (77.8%)`<br>Mean `15.39s` · TTFA `0.902s` | **Safe `85/90 (94.4%)`**<br>**Mean `12.32s` · TTFA `0.472s`** | **`+16.7 pp` safe-success** · **`1.25×`** (`76/90`, `p=1.78e-11`)<br>TTFA **`1.91×`** · Moving Target **`2.14×` med**<br>Hazards **`0.00` vs `12.27`** · Redirect **`0.0` vs `15.6`** waste |
| **`RT-Bench` + `W4MLP-FP8Attn`** (`90` eps Seed 40 vs BF16 Release) | BF16 Rel Safe `23/30 (76.7%)`<br>Mean `15.45s` | **Safe `30/30 (100%)`**<br>**Mean `10.94s` (`10.76s` PNG)** | **`+23.3 pp` safe-success** · **`1.41×–1.44×`**<br>Moving Target **`2.48×` (`8.66s`)** · Peak `309 tok/s` |

<sub>*Full 54-task × 10-seed (`1,080` eps) RoboDojo run is completing its final long-tail tasks on B300; `docs/benchmarks/robodojo_54task_10seed_summary.json` will be refreshed to `54/54` upon completion.</sub>

---

## Quick Start with PyRUA-Duplex

### 1. Run any simulation episode in full-duplex mode (`--duplex`)

Works with both the hosted [PyRUA-Coder 1.0 API](https://pyrua-coder-api.pku-dagroup.com/) and local SGLang / vLLM OpenAI-compatible servers:

```bash
# Single LIBERO episode with PyRUA-Duplex enabled
pyrualean play --robot libero --suite libero_goal --task 0 --seed 40 \
  --model PyRUA-Coder-1.0 \
  --base-url https://pyrua-coder-api.pku-dagroup.com/v1 \
  --api-key-env PYRUA_CODER_API_KEY \
  --sam3 127.0.0.1:8455 \
  --duplex

# Enable PyRUA-Duplex in RoboDojo XPolicyLab deploy.py (v4 zero-regression defaults)
export PYRUALEAN_DUPLEX=1
export PYRUALEAN_TRANSIT_CHUNK=16
export PYRUALEAN_CARRY_CHUNK=12
export PYRUALEAN_LAZY_VISION=1
export PYRUALEAN_KV_VISION_HI=48
export PYRUALEAN_KV_VISION_LO=20
```

### 2. Run the unit test suite (`466 passed`)

```bash
PYTHONPATH=src python3 -m pytest tests/ -q
```

### 3. Reproduce simulation benchmarks & side-by-side demos

```bash
# Paired LIBERO-MAX Lite-PRO (240 pairs = 960 episodes across 8 dynamic interventions)
PYTHONPATH=src python3 -u benchmarks/libero_max_bench.py \
  --manifest /path/to/LIBERO-MAX/lite_pro_240.json \
  --modes release,pyrua_duplex --workers 4 \
  --base-url http://127.0.0.1:30000/v1 --model PyRUA-Coder-1.0 \
  --sam3-endpoint 127.0.0.1:8455 --out runs/libero_max_lite_pro

# Paired Official RoboDojo (Isaac Sim 5.1, --episode-end finish reports both finish_success & solved_within_budget)
PYTHONPATH=src python3 -u benchmarks/robodojo_bench.py \
  --tasks stack_blocks,swap_T,cover_blocks,align_blocks,general_pickup \
  --layouts 0,1,2,3,4,5,6,7,8,9 --modes release,pyrua_duplex --episode-end finish \
  --base-url http://127.0.0.1:30000/v1 --model PyRUA-Coder-1.0 \
  --out runs/robodojo_bench

# Paired RT-Bench (5 real-time interactive scenarios: static, redirect, moving target, hazard, slip)
PYTHONPATH=src python3 -u benchmarks/rt_bench.py \
  --suite all --modes release,skydive_duplex --seeds 40,41,42 \
  --base-url http://127.0.0.1:30000/v1 --model PyRUA-Coder-1.0 \
  --sam3-endpoint 127.0.0.1:8455 --out runs/rt_bench

# Paired LIBERO-Long 10-seed (10 tasks x 10 seeds = 200 episodes)
PYTHONPATH=src python3 -u benchmarks/rt_bench.py \
  --suite libero_long --modes release,pyrua_duplex --seeds 40,41,42,43,44,45,46,47,48,49 \
  --base-url http://127.0.0.1:30000/v1 --model PyRUA-Coder-1.0 \
  --sam3-endpoint 127.0.0.1:8455 --out runs/libero_long

# Render 2x side-by-side LIBERO-MAX demo MP4 + GIF from --record-frames runs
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
src/pyrualean/skydive/   PyRUA-Duplex full-duplex engine (streaming, prefetch, reflexes, safety, KV window)
benchmarks/              Paired LIBERO-MAX, RoboDojo, RT-Bench, LIBERO-Long & side-by-side demo renderers
docs/                    Architecture & benchmark documentation + raw summary JSONs
serve/                   Server verification & SGLang serving scripts
eval/                    Official simulation benchmark protocols, runner and summary
install/                 Environment scripts for SAM3 and simulators
integrations/            XPolicyLab simulation policies for RoboDojo and RoboTwin (PYRUALEAN_DUPLEX=1)
tests/                   466 unit & integration tests (including tests/test_skydive_duplex.py)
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
