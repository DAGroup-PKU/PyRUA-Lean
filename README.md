<div align="center">

# PyRUA-Duplex

### A Skydive-Style Full-Duplex & Streaming RUA Harness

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

**PyRUA-Duplex** executes Python robot statements while the VLM is still decoding, tracks moving objects from RGB-D + SAM3 (zero privileged target state), and interrupts actions mid-motion when the goal or workspace changes—using the exact same model weights and tools.

- **Faster execution:** **1.46×** policy speedup across all 10 core RoboDojo tasks (`121.9 s → 83.6 s`); **1.40×–1.72×** faster TTFA on LIBERO.
- **In-flight visual servo:** **13/15 vs. 7/15** solved on RT-Bench moving targets (**2.42×** median speedup; 11/15 vs. 0/15 single-close grasps) with no simulator-provided target poses ([observation protocol](docs/PYRUA_DUPLEX.md#observations)).
- **Instant preemption & safety:** **0 vs. 17.5** wasted steps after mid-motion redirects and **0** workspace violations during active safety pauses.
- **Official Coder & Frontier APIs:** Auto-optimizes for the official **PyRUA-Coder API** (`hosted_api`: up to **+46.7 pp** SR / **5.04×** speed) and **Frontier LLM APIs** (`gpt-6.3-astra`: up to **+46.6 pp** SR / **2.03×** speed / **−61%** cost, zero HTTP 413).

[Blog & Project Page](https://dagroup-pku.github.io/pyrua-duplex/) · [Real robot videos](https://dagroup-pku.github.io/pyrua-duplex/#real) · [Benchmarks](#simulation-benchmark-results) · [Quick start](#quick-start) · [Citation](#citation)

---

## Side-by-Side Simulation Demos

**Left** · PyRUA Coder Harness &nbsp;|&nbsp; **Right** · PyRUA-Duplex+Coder

<table>
<tr>
<td align="center" valign="top" width="50%">
  <img src="assets/duplex/demo_libero_max_receptacle_relocation.gif" width="100%" alt="LIBERO-MAX Receptacle Relocation"><br>
  <b>Receptacle Relocated Mid-Task</b><br>
  <sub>Release <b>FAIL</b> (54.5s) · Duplex <b>PASS</b> (<b>16.2s · 3.37×</b>)</sub>
</td>
<td align="center" valign="top" width="50%">
  <img src="assets/duplex/demo_2b_moving_target.gif" width="100%" alt="RGB-D Visual Servo on Moving Target"><br>
  <b>RGB-D Visual Servo (5.7 cm Slide)</b><br>
  <sub>Tracks without extra LLM turn · <b>8.38s</b> vs 28.28s (<b>3.37×</b>)</sub>
</td>
</tr>
<tr>
<td align="center" valign="top" width="50%">
  <img src="assets/duplex/demo_2a_midflight_redirect.gif" width="100%" alt="Mid-Flight Goal Redirect"><br>
  <b>Mid-Flight Goal Redirect (0.2 ms Preemption)</b><br>
  <sub>0 vs 19 wasted steps · <b>10.56s</b> vs 16.85s</sub>
</td>
<td align="center" valign="top" width="50%">
  <img src="assets/duplex/demo_robodojo_conveyor_l1.gif" width="100%" alt="RoboDojo Conveyor Pick"><br>
  <b>RoboDojo · Moving Conveyor Pick</b><br>
  <sub><b>51.4s</b> vs 128.3s (<b>2.50× faster</b>)</sub>
</td>
</tr>
</table>

<details>
<summary><b>More side-by-side replays</b> (6 more demos: Target Relocation, Camera Shift, Safety Halt, RoboDojo &amp; LIBERO)</summary>
<br>
<table>
<tr>
<td align="center" valign="top" width="50%">
  <img src="assets/duplex/demo_libero_max_target_relocation.gif" width="100%" alt="LIBERO-MAX Target Relocation"><br>
  <b>Target Relocated +12 cm</b> · <sub>FAIL (43.1s) vs <b>PASS (15.6s · 2.77×)</b></sub>
</td>
<td align="center" valign="top" width="50%">
  <img src="assets/duplex/demo_libero_max_camera_shift.gif" width="100%" alt="LIBERO-MAX Camera Shift"><br>
  <b>Camera Viewpoint Shift (+18°)</b> · <sub>FAIL (48.1s) vs <b>PASS (26.6s · 1.81×)</b></sub>
</td>
</tr>
<tr>
<td align="center" valign="top" width="50%">
  <img src="assets/duplex/demo_robodojo_stack_blocks_l2.gif" width="100%" alt="RoboDojo Stack Blocks"><br>
  <b>RoboDojo · Stack Three Blocks</b> · <sub><b>41.6s</b> vs 61.9s (<b>1.49×</b>)</sub>
</td>
<td align="center" valign="top" width="50%">
  <img src="assets/duplex/demo_robodojo_cover_blocks_l2.gif" width="100%" alt="RoboDojo Cover Blocks"><br>
  <b>RoboDojo · Cover Blocks</b> · <sub><b>67.1s</b> vs 122.1s (<b>1.82×</b>)</sub>
</td>
</tr>
<tr>
<td align="center" valign="top" width="50%">
  <img src="assets/duplex/demo_1_libero_speed_race.gif" width="100%" alt="LIBERO Speed Race"><br>
  <b>LIBERO · Static Speed Race</b> · <sub><b>8.84s</b> vs 12.04s (<b>1.36×</b> · TTFA <b>2.15×</b>)</sub>
</td>
<td align="center" valign="top" width="50%">
  <img src="assets/duplex/demo_2c_safety_hazard.gif" width="100%" alt="Workspace Safety Halt"><br>
  <b><code>ReleaseGate</code> Safety Halt</b> · <sub><b>0</b> vs 28 action steps during pause</sub>
</td>
</tr>
</table>
</details>

---

## Architecture Overview

Implemented under [`src/pyrualean/skydive/`](src/pyrualean/skydive/) ([full architecture docs](docs/PYRUA_DUPLEX.md)):

<p align="center">
  <a href="assets/duplex/architecture_timeline.svg"><img src="assets/duplex/architecture_timeline.svg" width="100%" alt="Execution and interruption timeline comparing PyRUA Coder Harness and PyRUA-Duplex+Coder."></a>
</p>

| Layer | Modules | Role |
| :--- | :--- | :--- |
| **Streaming Execution** | `duplex_runtime.py`, `stream_parser.py` | Parses SSE tokens incrementally and dispatches complete robot statements during decoding. |
| **Speculative Perception** | `perception.py` | Prefetches SAM3 `locate`/`segment` calls mid-stream (`97.8%` LIBERO hit rate) with lazy vision. |
| **In-Flight Reflexes** | `reflex.py`, `hooks.py`, `frame_diff.py` | Non-privileged RGB-D visual servo, carry-aware scene-change detection, slip recovery, and micro-chunking. |
| **Preemption & Safety** | `safety.py`, `reflex.py` | Instant `SteeringChannel` interruption, RGB-D hand-intrusion halt (`0 mm/s`), and `ReleaseGate` auto-resume. |
| **Pipelining, Voice & KV** | `streaming_prompts.py`, `voice.py`, `kv_window.py` | Move-first streaming, EN/ZH voice steering, and append-only hysteresis KV windowing. |

---

## Simulation Benchmark Results

All comparisons are paired under identical model weights, tools, and task layouts ([protocols & raw JSONL](docs/PYRUA_DUPLEX.md) · [`docs/benchmarks/`](docs/benchmarks/)).

### Local `PyRUA-Coder-1.0`

| Benchmark | Sampling | PyRUA Coder Harness | **PyRUA-Duplex+Coder** | Gain |
| :--- | :--- | ---: | ---: | ---: |
| **RoboDojo core** | 10 tasks × 10 layouts | 79/100 · 121.9 s policy | **81/100** · **83.6 s** policy | **+2.0 pp** · **1.46×** policy (**1.36×** E2E) |
| **LIBERO-MAX** (dynamic) | 8 events × 30 cases | 158/240 · 1.914 s TTFA | **172/240** · **1.364 s** TTFA | **+5.8 pp** · **1.40×** TTFA |
| **LIBERO-Long** | 10 tasks × 5 seeds | 38/50 · 1.50 s TTFA · 45.7 s | **39/50** · **0.87 s** TTFA · **36.3 s** | **+2.0 pp** · **1.72×** TTFA · **1.26×** E2E |
| **LIBERO** (4 suites) | 20 tasks × 1 seed | 19/20 · 0.799 s TTFA | **19/20** · **0.476 s** TTFA | **1.68×** TTFA (**1.59×** E2E streaming) |

### API Benchmark Overview (Official Coder API & Frontier LLM APIs)

<p align="center">
  <img src="assets/duplex/api_radar_overview.svg" width="100%" alt="Radar chart showing PyRUA-Duplex full-envelope gains over baseline harnesses on Official Coder API (PyRUA-Coder-1.0) and Frontier LLM APIs (gpt-6.3-astra)">
</p>

### Official Coder API (`PyRUA-Coder-1.0`) Results

<p align="center">
  <img src="assets/duplex/hosted_coder_api_results.svg" width="100%" alt="PyRUA-Duplex vs. PyRUA Coder Harness on Official Coder API (PyRUA-Coder-1.0)">
</p>

<details>
<summary><b>Additional latency &amp; real-time control metrics</b> (TTFT, reaction latency, per-turn wait, zero wasted/hazard steps)</summary>
<br>

| Metric | PyRUA Coder Harness | **PyRUA-Duplex (`hosted_api`)** | Gain |
| :--- | ---: | ---: | ---: |
| **TTFT** · streaming first token (`RT-Bench n=60`) | *(turn-based blocking)* | **1.77 s** (`1.41 s` moving target) | Live streaming |
| **Event Reaction Latency** · median (`RT-Bench n=43`) | 8.11 s | **2.73 s** (`2.13 s` moving / `3.10 s` redirect) | **2.97×** |
| **Per-Turn LLM Wait** · median (`LIBERO-MAX n=240`) | 10.36 s / turn | **3.24 s / turn** (+2.17 s/ep overlap) | **3.20×** |
| **Wasted Steps After Redirect** (`RT-Bench n=15`) | 17.1 steps | **0.0 steps** | **−100%** |
| **Hazard Violations During Pause** (`RT-Bench n=15`) | 12.2 steps | **0.0 steps** | **−100%** |

<sub>Full 8-event / 4-suite breakdowns: [`docs/PYRUA_DUPLEX.md`](docs/PYRUA_DUPLEX.md#35-official-hosted-api-pyrua-coder-10-600-paired-episodes) · [`docs/benchmarks/`](docs/benchmarks/).</sub>
</details>

### Frontier LLM APIs (`gpt-6.3-astra`) Results

<p align="center">
  <img src="assets/duplex/frontier_astra_results.svg" width="100%" alt="PyRUA-Duplex vs. The Original PyRUA-Lean Harness on Frontier LLM API (gpt-6.3-astra)">
</p>

<sub>Additional highlights: **RT-Safety Hazard** reduces workspace violations from `11.7` to **`0`**; on **LIBERO-PRO Static** (`240` pairs), full Duplex achieves **`92.1%` vs. `91.7%`** with **`0` vs. `6` HTTP 413** errors (chart shows `static` profile: `88.3%`, **2.03×** wall, **−53%** cost).</sub>

---

## Quick Start

[Set up LIBERO & SAM3](docs/GETTING_STARTED.md#setup), then run with the [Official PyRUA-Coder API](https://pyrua-coder-api.pku-dagroup.com/) (auto-enables `hosted_api`):

```bash
source envs/libero/pyrua-libero.env
pyrualean play --robot libero_xpl --suite libero_goal --task 0 --seed 40 \
  --base-url https://pyrua-coder-api.pku-dagroup.com/v1 --api-key-env PYRUA_CODER_API_KEY \
  --out runs/duplex-demo --duplex
```

Or with **Frontier LLM APIs** (e.g., `gpt-6.3-astra`; auto-enables `astra_eval`):

```bash
pyrualean play --robot libero_xpl --suite libero_goal --task 0 --seed 40 \
  --model gpt-6.3-astra --api-protocol openai_tools --reasoning-effort high \
  --base-url "$OPENAI_BASE_URL" --api-key-env OPENAI_API_KEY \
  --out runs/duplex-astra --duplex
```

[Live steering](docs/GETTING_STARTED.md#live-steering) · [Benchmarks](docs/GETTING_STARTED.md#benchmarks) · [Tests](docs/GETTING_STARTED.md#tests)

---

## Contributors & Acknowledgment

Duplex code and docs by [Yintianrun Zhang (@ytr-zhang)](https://github.com/ytr-zhang), [Kewei Zhang (@xiwen1)](https://github.com/xiwen1) and [Wenbo Huang (@hwbhwbhwb)](https://github.com/hwbhwbhwb) ([full author list](https://dagroup-pku.github.io/pyrua-duplex/#top)). Built on [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B), [SAM3](https://github.com/facebookresearch/sam3), [RPent](https://github.com/RLinf/RPent), and [XPolicyLab](https://github.com/XPolicyLab/XPolicyLab). Licensed under [Apache 2.0](LICENSE) ([NOTICE](NOTICE)).

## Citation

```bibtex
@misc{zhang2026pyruaduplex,
  title  = {{PyRUA-Duplex}},
  author = {Zhang, Yintianrun and Zhang, Kewei and Huang, Wenbo and Lv, Guodong and
            Si, Ruiyang and Huang, Ye and Gong, Shukai and Ruan, Feixiang and
            Huang, Jiayu and Chen, Hao and Liu, Yichen and Deng, Yufan and Zhou, Daquan},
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

<p align="center">
  <img src="assets/wechat-group.jpg" width="220" alt="PyRUA community WeChat group">
</p>
