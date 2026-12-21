# PyRUA-Duplex

<p align="center"><b>PyRUA-Duplex: A Skydive-Style Full-Duplex &amp; Streaming RUA Harness</b></p>

<p align="center">
  <a href="https://dagroup-pku.github.io/pyrua-duplex/"><img src="https://img.shields.io/badge/Blog%20%26%20Project%20Page-PyRUA--Duplex-8C0000.svg" alt="Blog & Project Page"></a>
  <a href="https://arxiv.org/abs/2612.17172"><img src="https://img.shields.io/badge/Base%20model-2612.17172-b31b1b.svg" alt="Base model arXiv 2612.17172"></a>
  <a href="https://github.com/DAGroup-PKU/PyRUA-Lean/tree/Duplex"><img src="https://img.shields.io/badge/GitHub-Duplex%20branch-101A2B.svg?logo=github" alt="GitHub Duplex branch"></a>
  <a href="https://github.com/DAGroup-PKU/PyRUA-Lean/blob/Duplex/docs/PYRUA_DUPLEX.md"><img src="https://img.shields.io/badge/Docs-Architecture%20%26%20Benchmarks-0ea5e9.svg" alt="Architecture & Benchmarks"></a>
</p>

This page summarizes **PyRUA-Duplex**, a Skydive-style full-duplex and streaming harness built for
[PyRUA-Coder 1.0](https://dagroup-pku.github.io/PyRUA-Lean/coder/). The code and benchmark artifacts live on the
[`Duplex` branch](https://github.com/DAGroup-PKU/PyRUA-Lean/tree/Duplex).

??? abstract "Overview"

    **PyRUA-Duplex** executes complete Python statements while the VLM is still decoding, tracks moving objects using
    non-privileged RGB-D and SAM3 perception, and interrupts actions immediately when the goal changes or a workspace
    hazard appears—using identical model weights and robot tools. On the **Official Coder API** (`PyRUA-Coder-1.0`,
    600 paired episodes), it gains **+9.2 pp** SR / **3.20×** median speedup on LIBERO-MAX and **100%** (15/15 vs.
    8/15) / **4.37×** speedup on RT-Bench moving targets with **0** wasted redirect steps and **0** pause violations.
    On **Frontier LLM APIs** (`gpt-6.3-astra`), it gains **+7.8 pp** SR / **1.88×** speed / **−61%** cost on RT-Bench
    and **+46.6 pp** on RT-Safety with zero HTTP 413 failures. Across ten core **RoboDojo** tasks in Isaac Sim 5.1,
    mean policy time falls from 121.9 s to **83.6 s (1.46×)**.

![PyRUA-Duplex architecture timeline: when the goal changes, PyRUA Coder Harness completes its old cell while PyRUA-Duplex+Coder interrupts the reach and replans](https://raw.githubusercontent.com/DAGroup-PKU/PyRUA-Lean/Duplex/assets/duplex/architecture_timeline.png)

______________________________________________________________________

## How It Works

PyRUA-Duplex resolves the sequential bottlenecks of turn-based coding agents inside the harness
([`src/pyrualean/skydive/`](https://github.com/DAGroup-PKU/PyRUA-Lean/tree/Duplex/src/pyrualean/skydive)) without
changing model weights or tool schemas:

- **Streaming execution.** Incremental AST parsing splits live SSE tokens into complete top-level Python statements
  and dispatches robot calls while later tokens are still decoding (`1.40×–1.72×` faster TTFA on LIBERO).
- **Speculative perception.** `robo.locate(...)` and `robo.segment(...)` prompts are extracted mid-stream and
  prefetched asynchronously through SAM3 (`97.8%` LIBERO hit rate), paired with lazy camera materialization and
  async PNG persistence.
- **In-flight reflexes.** Non-privileged RGB-D `VisualTargetTracker` tracks moving targets without simulator-provided
  target poses, alongside carry-aware `SceneChangeMonitor`, per-step `SlipMonitor`, and RoboDojo micro-chunking.
- **Preemption & safety.** `SteeringChannel` interrupts the running program with sub-millisecond preemption (zero
  extra simulator steps on mid-motion redirects), `HumanHandSafetyMonitor` / `ReleaseGate` halts on workspace hazards
  and resumes once clear, and two-phase EN/ZH voice steering supports continuous multi-goal sessions.
- **Hysteresis KV cache.** Append-only prefix preservation with high-ceiling vision windowing prevents multi-turn KV
  cache thrashing across long-horizon episodes.

Full architectural details and observation protocols are documented in
[`docs/PYRUA_DUPLEX.md`](https://github.com/DAGroup-PKU/PyRUA-Lean/blob/Duplex/docs/PYRUA_DUPLEX.md).

______________________________________________________________________

## Results

Each paired benchmark runs the same layouts once per harness with identical model weights and robot tools.

![PyRUA-Duplex Full-Envelope Gains — Official Coder API & Frontier LLM APIs](https://raw.githubusercontent.com/DAGroup-PKU/PyRUA-Lean/Duplex/assets/duplex/api_radar_overview.svg)

| Evaluation | Sampling | Baseline Harness | **PyRUA-Duplex** | Gain |
| :--- | :--- | ---: | ---: | ---: |
| **Official Coder API · LIBERO-MAX** (`PyRUA-Coder-1.0`) | 240 pairs · 8 events | 57.5% · 134.4 s med | **66.7%** · **41.9 s** med | **+9.2 pp** · **3.20×** wall · **3.19×** TTFA |
| **Official Coder API · RT-Bench** (`PyRUA-Coder-1.0`) | 60 pairs · 4 suites | 80.0% · 90.7 s med | **93.3%** · **35.2 s** med | **+13.3 pp** · **2.57×** wall · **0** wasted/viol. |
| **Official Coder API · Moving Target** (`PyRUA-Coder-1.0`) | 15 pairs · RT-Bench | 53.3% · 120.8 s med | **100.0%** · **27.6 s** med | **+46.7 pp** · **4.37×** wall |
| **Frontier API · RT-Bench** (`gpt-6.3-astra`) | 90 pairs · `high` | 81.1% · 90.6 s · $0.38 | **88.9%** · **48.1 s** · **$0.15** | **+7.8 pp** · **1.88×** · **−61%** cost |
| **Frontier API · RT-Safety** (`gpt-6.3-astra`) | 15 pairs · `high` | 46.7% · 11.7 viol. | **93.3%** · **0** viol. | **+46.6 pp** · **1.42×** · **−52%** cost |
| **Frontier API · LIBERO-MAX Dynamic** (`gpt-6.3-astra`) | 40 pairs · `xhigh` | 72.5% · 246.3 s · $1.37 | **77.5%** · **166.4 s** · **$0.80** | **+5.0 pp** · **1.48×** · **−42%** cost |
| **RoboDojo core** (Isaac Sim 5.1, local `PyRUA-Coder-1.0`) | 10 tasks × 10 layouts | 79/100 · 121.9 s policy | **81/100** · **83.6 s** policy | **+2.0 pp** · **1.46×** policy · **1.36×** E2E |

Detailed bar charts, real-robot videos, and side-by-side replays are available on the
[Blog & Project Page](https://dagroup-pku.github.io/pyrua-duplex/) and the
[`Duplex` branch](https://github.com/DAGroup-PKU/PyRUA-Lean/tree/Duplex).

______________________________________________________________________

## Quick Start

Set up LIBERO and SAM3 following the [`Duplex` getting started guide](https://github.com/DAGroup-PKU/PyRUA-Lean/blob/Duplex/docs/GETTING_STARTED.md#setup),
then export `PYRUA_CODER_API_KEY` with your [PyRUA-Coder API key](https://pyrua-coder-api.pku-dagroup.com/):

```bash
git clone -b Duplex https://github.com/DAGroup-PKU/PyRUA-Lean.git && cd PyRUA-Lean
source envs/libero/pyrua-libero.env
pyrualean play --robot libero_xpl --suite libero_goal --task 0 --seed 40 \
  --base-url https://pyrua-coder-api.pku-dagroup.com/v1 --api-key-env PYRUA_CODER_API_KEY \
  --out runs/duplex-demo --duplex
```

______________________________________________________________________

## Related

- [PyRUA-Lean](pyrua-lean.md): the PyRUA harness in which robot-use agents act through Python cells.
- [PyRUA-REAL](real.md): coding agents that refine robot programs on physical robots.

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
```
