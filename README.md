<div align="center">

# PyRUA-Duplex

### A Skydive-Style Full-Duplex & Streaming RUA Harness for PyRUA-Coder 1.0

<p align="center">
  Yintianrun Zhang<sup>*</sup> · <a href="https://xiwen1.github.io/">Kewei Zhang</a><sup>*</sup> · Wenbo Huang · Guodong Lv · <a href="https://ruiyangsi.github.io/">Ruiyang Si</a> · <a href="https://yeyeah.life/">Ye Huang</a> · <a href="https://gongshukai.github.io/">Shukai Gong</a><br>
  <a href="https://vme0522.github.io/">Feixiang Ruan</a> · Jiayu Huang · Hao Chen · Yichen Liu · Yufan Deng · <a href="https://zhoudaquan.github.io/homepage.io/index.html">Daquan Zhou<sup>†</sup></a><br>
  <sub>* Equal contribution · † Corresponding author</sub>
</p>

<p>
  <a href="https://dagroup-pku.github.io/pyrua-duplex/"><img src="https://img.shields.io/badge/Blog%20%26%20Project%20Page-PyRUA--Duplex-8C0000.svg" alt="Blog & Project Page"></a> &ensp;
  <a href="https://arxiv.org/abs/2612.17172"><img src="https://img.shields.io/badge/Base%20model-2612.17172-b31b1b.svg" alt="arXiv 2612.17172"></a> &ensp;
  <a href="https://pyrua-coder-api.pku-dagroup.com/"><img src="https://img.shields.io/badge/API-PyRUA--Coder%201.0-1f4e8c.svg" alt="PyRUA-Coder 1.0 API"></a> &ensp;
  <a href="docs/PYRUA_DUPLEX.md"><img src="https://img.shields.io/badge/Docs-Architecture%20%26%20Benchmarks-0ea5e9.svg" alt="Duplex Docs"></a> &ensp;
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-blue.svg" alt="License: Apache 2.0"></a> &ensp;
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.10%2B-3776ab?logo=python&logoColor=white" alt="Python 3.10+"></a>
</p>

<p>
  <b>Blog &amp; Project Page:</b> <a href="https://dagroup-pku.github.io/pyrua-duplex/">https://dagroup-pku.github.io/pyrua-duplex/</a>
</p>

</div>

**PyRUA-Duplex** lets [PyRUA-Coder 1.0](https://dagroup-pku.github.io/PyRUA-Lean/coder/) run complete Python statements while the model is still writing code, track moving objects and interrupt an action when the goal changes. Both harnesses use the same model weights and robot tools.

- **Faster execution.** On the ten core RoboDojo tasks, mean policy time fell from 121.9 s to 83.6 s (**1.46×**). All ten task means improved.
- **Moving targets.** On RT-Bench, PyRUA-Duplex+Coder solved **13/15** trials versus **7/15** for the baseline, and median episode time fell from 23.53 s to 9.71 s (**2.42×**; mean 26.96 s to 11.88 s, **2.27×**). Duplex was faster on all seven pairs both solved. In a [post-hoc analysis](docs/PYRUA_DUPLEX.md#rt-bench), 11/15 Duplex episodes finished successfully with a single gripper close cycle, compared with 0/15 for the baseline.
- **Mid-motion redirects.** Across 15 paired redirects, both harnesses solved **15/15**. After a goal change the old cell continued for a mean of 17.53 extra simulator steps with the turn-based harness and zero with Duplex (mean time to next tool call 2.303 s to 0.567 s).
- **Zero privileged state for target poses.** The non-privileged target tracker estimates object motion from RGB-D and SAM3. The policy receives no simulator-provided target position, velocity or displacement vector. [Observation protocol](docs/PYRUA_DUPLEX.md#observations)
- **Frontier LLM APIs (`gpt-6.3-astra`).** Native `--api-protocol openai_tools` support with automatic JPEG 92 (4:4:4) wire transport, HTTP/2 negotiation, and vision-window KV compaction (zero HTTP 413 failures). See paired results vs. **The original PyRUA-Lean Harness** below.
- **Official Hosted API (`PyRUA-Coder-1.0`, 600 paired episodes).** Auto-enables `hosted_api` (JPEG-85 + prefix-digest-anchored SSE `previous_response_id` delta upload + full-duplex reflexes): **+9.2 pp** SR / **3.20×** faster on LIBERO-MAX (`n=240`), **+13.3 pp** SR / **2.57×** faster on RT-Bench (`n=60`), up to **+46.7 pp** SR / **5.04×** faster on real-time relocation & moving targets, and **2.8–3.2×** lower TTFA & reaction latency (`0` errors, `0` HTTP 429).

[Blog & Project Page](https://dagroup-pku.github.io/pyrua-duplex/) · [Real robot videos](https://dagroup-pku.github.io/pyrua-duplex/#real) · [Simulation results](#simulation-benchmark-results) · [Quick start](#quick-start) · [Contributors](#contributors) · [Citation](#citation)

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
| **Streaming Execution** | `duplex_runtime.py`, `stream_parser.py` | Incrementally parses live SSE tokens into executable statements and dispatches robot calls while later tokens are still decoding (`1.40×–1.72×` TTFA speedup on the LIBERO rows below). |
| **Speculative Perception** | `perception.py` | Extracts `robo.locate(...)` / `robo.segment(...)` prompts mid-stream and prefetches SAM3 asynchronously (`97.8%` LIBERO hit rate), with per-camera lazy vision and async PNG persistence. |
| **In-Flight Reflexes** | `reflex.py`, `hooks.py`, `frame_diff.py` | RGB-D visual servo (`VisualTargetTracker`), carry-aware `SceneChangeMonitor`, per-step `SlipMonitor`, and RoboDojo `step_chunk` micro-chunking. |
| **Preemption & Visual Safety** | `safety.py`, `reflex.py` | `SteeringChannel` interrupts the current program, non-privileged RGB-D `HumanHandSafetyMonitor` / `VisualSafetyWatcher` detects entering human hands for instant `0 mm/s` halt, and `ReleaseGate` auto-resumes once the workspace clears. |
| **Pipelined Streaming & Voice** | `streaming_prompts.py`, `voice.py` | 1-cell Move-First streaming, assistant prefill, motion-boundary coalescing, opt-in cross-turn lookahead with Arrival Consistency Gate, post-action visual verification, and two-phase EN/ZH voice steering + continuous sessions. |
| **Hysteresis KV Cache** | `kv_window.py` | Append-only prefix preservation with high-ceiling hysteresis vision windowing to preserve long-horizon visual memory and prevent multi-turn KV cache thrashing. |

---

## Simulation Benchmark Results

Each pair runs the same case once per harness with identical PyRUA-Coder 1.0 weights. Counts and mean times are per harness.

| Benchmark | Tasks and sampling | PyRUA Coder Harness | PyRUA-Duplex+Coder | Gain |
| :--- | :--- | ---: | ---: | ---: |
| **RoboDojo core** | 10 tasks × 10 layouts | 79/100 in budget<br>121.9 s policy | **81/100** in budget<br>**83.6 s** policy | **+2.0 pp** success<br>**1.46×** policy · **1.36×** E2E |
| **LIBERO-MAX**<br>Lite-PRO · dynamic | 8 events × 30 cases<br><sub>40 tasks · 1 seed</sub> | 158/240<br>1.914 s TTFA | **172/240**<br>**1.364 s** TTFA | **+5.8 pp** success<br>**1.40×** TTFA |
| **LIBERO-Long** | 10 tasks × 5 seeds | 38/50<br>1.50 s TTFA · 45.7 s wall | **39/50**<br>**0.87 s** TTFA · **36.3 s** wall | **+2.0 pp** success<br>**1.72×** TTFA · **1.26×** E2E |
| **LIBERO**<br>Four suites | 20 tasks × 1 seed<br><sub>5 tasks per suite</sub> | 19/20<br>0.799 s TTFA | **19/20**<br>**0.476 s** TTFA | **1.68×** TTFA<br>(**1.59×** E2E with streaming) |

LIBERO-MAX samples 30 cases per event type, with 1–12 cases per task. TTFA measures time to the first tool call, including `locate` or `segment`, which can precede motion.

The RoboDojo finish check gives 78/100 and 79/100 across the ten core tasks (10/10 tasks faster in policy time). LIBERO-MAX and LIBERO-Long report paired complete runs with matched weights and layouts. See the [protocols and breakdowns](docs/PYRUA_DUPLEX.md) and [archived measurements](docs/benchmarks/).

### Official Hosted API Results (`PyRUA-Coder-1.0`, 600 Paired Episodes)

Paired evaluations on `https://pyrua-coder-api.pku-dagroup.com/v1` under identical weights, tasks, seeds, and `360 s` budget (`0` errors, `0` HTTP 429). Overall: **+9.2 pp** SR / **3.20×** median speedup on LIBERO-MAX (`240` pairs) and **+13.3 pp** SR / **2.57×** on RT-Bench (`60` pairs); real-time relocation & moving targets gain **+33.3 to +46.7 pp** SR and **4.29–5.04×** speed; TTFA and reaction latency drop **2.8–3.2×** (`1.77 s` median TTFT).

<p align="center">
  <img src="assets/duplex/hosted_coder_api_results.svg" width="100%" alt="PyRUA-Duplex vs. PyRUA Coder Harness on Official Hosted API (PyRUA-Coder-1.0)">
</p>

#### 1. Overall & Real-Time Dynamic Scenarios (SR + Completion Speed)

| Benchmark / Dynamic Scenario | Pairs | PyRUA Coder Harness<br><sub>SR · Med Wall (Mean)</sub> | **PyRUA-Duplex (`hosted_api`)**<br><sub>SR · Med Wall (Mean)</sub> | Direct Gain |
| :--- | ---: | ---: | ---: | ---: |
| **LIBERO-MAX Dynamic** (all 8 events) | 240 | 57.5% (138/240) · 134.4 s (166.4 s) | **66.7% (160/240)** · **41.9 s** (71.6 s) | **+9.2 pp** (`p=0.0046`) · **3.20×** (2.32×) |
| **RT-Bench** (all 4 suites · 3 seeds) | 60 | 80.0% (48/60) · 90.7 s (116.7 s) | **93.3% (56/60)** · **35.2 s** (67.6 s) | **+13.3 pp** (`p=0.077`) · **2.57×** (1.73×) |
| **Target Relocation** (`LIBERO-MAX`) | 30 | 36.7% (11/30) · 229.8 s | **70.0% (21/30)** · **45.6 s** | **+33.3 pp** (`p=0.0020`) · **5.04×** |
| **Receptacle Relocation** (`LIBERO-MAX`) | 30 | 10.0% (3/30) · 169.4 s | **50.0% (15/30)** · **39.5 s** | **+40.0 pp** (`p=0.0005`) · **4.29×** |
| **Moving Target** (`RT-Bench`) | 15 | 53.3% (8/15) · 120.8 s | **100.0% (15/15)** · **27.6 s** | **+46.7 pp** (`p=0.0156`) · **4.37×** |
| **Live Goal Redirect** (`RT-Bench`) | 15 | 73.3% (11/15) · 90.2 s · 17.1 wasted | **86.7% (13/15)** · **43.6 s** · **0 wasted** | **+13.3 pp** · **2.07×** · **0 wasted steps** |
| **Safety Hazard** (`RT-Bench`) | 15 | 100.0% (15/15) · 67.2 s · 12.2 viol. | **100.0% (15/15)** · **29.2 s** · **0 viol.** | **2.30×** (`15/15` faster) · **0 violations** |

#### 2. Latency & Responsiveness (TTFT · TTFA · Reaction Latency)

| Metric (Median across paired episodes) | PyRUA Coder Harness | **PyRUA-Duplex (`hosted_api`)** | Speedup |
| :--- | ---: | ---: | ---: |
| **TTFT** (streaming first token, RT-Bench `n=60`) | *(turn-based blocking)* | **1.77 s** (`1.41 s` moving target) | Live streaming |
| **Episode TTFA** · LIBERO-MAX (`n=231`) | 18.33 s (mean 33.90 s) | **5.75 s** (mean **12.54 s**) | **3.19×** (`90.5%` faster) |
| **Episode TTFA** · RT-Bench (`n=59`) | 14.85 s | **5.36 s** (`4.25 s` moving target) | **2.77×** |
| **Event Reaction Latency** · RT-Bench (`n=43`) | 8.11 s | **2.73 s** (`2.13 s` moving / `3.10 s` redirect) | **2.97×** |
| **Per-Turn LLM Wait** · LIBERO-MAX (`n=240`) | 10.36 s / turn | **3.24 s / turn** (+2.17 s/ep overlap saved) | **3.20×** |

<sub>Zero-timeout sensitivity: excluding pairs where either arm hit the 360 s cap gives LIBERO-MAX `n=198` (`70.7% vs 68.2%`, **2.74×** med wall; receptacle `58.3% vs 12.5%`, `p=0.0010`) and RT-Bench `n=53` (`94.3% vs 88.7%`, **2.48×** med wall). Speed gains come jointly from JPEG-85 + SSE `previous_response_id` delta upload + streaming overlap; dynamic SR and zero-wasted/zero-violation gains come from Duplex visual servo, instant preemption, and `ReleaseGate`. Full 8-event and 4-suite breakdowns: [`docs/PYRUA_DUPLEX.md`](docs/PYRUA_DUPLEX.md#35-official-hosted-api-pyrua-coder-10-600-paired-episodes) and [`docs/benchmarks/`](docs/benchmarks/).</sub>

### Frontier LLM API Results (`gpt-6.3-astra`)

Paired evaluations comparing **PyRUA-Duplex** against **The original PyRUA-Lean Harness** under identical model, tools, and task layouts (`--api-protocol openai_tools`):

<p align="center">
  <img src="assets/duplex/frontier_astra_results.svg" width="100%" alt="PyRUA-Duplex vs. The Original PyRUA-Lean Harness on Frontier LLM API (gpt-6.3-astra)">
</p>

| Benchmark (`gpt-6.3-astra`) | Protocol | Original PyRUA-Lean Harness | **PyRUA-Duplex** | Gain |
| :--- | :--- | ---: | ---: | ---: |
| **RT-Bench** (all 5 scenarios) | `high` · 90 pairs | 73/90 (81.1%) · 90.6 s · $0.38 | **80/90 (88.9%)** · **48.1 s** · **$0.15** | **+7.8 pp** · **1.88×** · **−61% cost** |
| **RT-Bench · Safety Hazard** | `high` · 15 pairs | 7/15 (46.7%) · 11.7 violations | **14/15 (93.3%)** · **0 violations** | **+46.6 pp** · **1.42×** · **0 violations** |
| **LIBERO-MAX Dynamic** | `xhigh` · 40 pairs | 29/40 (72.5%) · 246.3 s · $1.37 | **31/40 (77.5%)** · **166.4 s** · **$0.80** | **+5.0 pp** · **1.48×** · **−42% cost** |
| **LIBERO-MAX Base** | `xhigh` · 40 pairs | 29/40 (72.5%) · 245.7 s · $1.37 | **30/40 (75.0%)** · **157.1 s** · **$0.78** | **+2.5 pp** · **1.56×** · **−43% cost** |
| **LIBERO-PRO Static** | `high` · 240 pairs | 220/240 (91.7%) · 107.1 s · 6 err (413) | **221/240 (92.1%)** · 0 err<br><sub>Static profile: 88.3% · **52.8 s** (med **27.7 s**) · **$0.23**</sub> | **0 vs 6 HTTP 413**<br><sub>Static profile: **2.03×** (med **2.89×**) · **−53% cost**</sub> |

## Quick Start

[Set up LIBERO and start SAM3](docs/GETTING_STARTED.md#setup), then set `PYRUA_CODER_API_KEY` with your [PyRUA-Coder API key](https://pyrua-coder-api.pku-dagroup.com/) (`--duplex` auto-enables `hosted_api` JPEG-85 + SSE `previous_response_id` delta upload; pass `--duplex-profile hosted_api_static` for static sweeps):

```bash
source envs/libero/pyrua-libero.env
pyrualean play --robot libero_xpl --suite libero_goal --task 0 --seed 40 \
  --base-url https://pyrua-coder-api.pku-dagroup.com/v1 --api-key-env PYRUA_CODER_API_KEY \
  --out runs/duplex-demo --duplex
```

With **Frontier LLM APIs** (e.g., `gpt-6.3-astra`; auto-enables `astra_eval` JPEG 92 + HTTP/2 + vision window):

```bash
pyrualean play --robot libero_xpl --suite libero_goal --task 0 --seed 40 \
  --model gpt-6.3-astra --api-protocol openai_tools --reasoning-effort high \
  --base-url "$OPENAI_BASE_URL" --api-key-env OPENAI_API_KEY \
  --out runs/duplex-astra --duplex
```

[Live steering](docs/GETTING_STARTED.md#live-steering) · [Benchmarks](docs/GETTING_STARTED.md#benchmarks) · [Tests](docs/GETTING_STARTED.md#tests)

## Contributors

Duplex code and documentation by [Yintianrun Zhang (@ytr-zhang)](https://github.com/ytr-zhang), [Kewei Zhang (@xiwen1)](https://github.com/xiwen1) and [Wenbo Huang (@hwbhwbhwb)](https://github.com/hwbhwbhwb).

[Full author list](https://dagroup-pku.github.io/pyrua-duplex/#top) · [Commit history](https://github.com/DAGroup-PKU/PyRUA-Lean/commits/Duplex/)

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
            Deng, Yufan and
            Zhou, Daquan},
  year   = {2026},
  note   = {Research preview, DAGroup, Peking University},
  url    = {https://dagroup-pku.github.io/pyrua-duplex/}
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
