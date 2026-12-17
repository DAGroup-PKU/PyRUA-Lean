# PyRUA-Duplex

<p align="center"><b>PyRUA-Duplex: A Skydive-Style Full-Duplex &amp; Streaming RUA Harness for PyRUA-Coder 1.0</b></p>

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

    **PyRUA-Duplex** lets PyRUA-Coder 1.0 execute complete Python statements while the model is still writing code,
    track moving objects using non-privileged RGB-D and SAM3 perception, and interrupt an action immediately when the
    goal changes or a workspace hazard appears. Both the turn-based PyRUA Coder harness and PyRUA-Duplex run with
    identical model weights and robot tools. Across ten core RoboDojo tasks, mean policy time falls from 121.9 s to
    83.6 s (1.46×); on RT-Bench moving targets, median episode time drops from 19.39 s to 9.04 s (2.14×); on dynamic
    LIBERO-MAX Lite-PRO, success rises from 158/240 to 172/240 (+5.8 pp); and after a mid-motion goal redirect,
    the old cell continues for zero extra simulator steps (against a mean of 15.6 for the turn-based harness).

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

Each paired benchmark runs the same layouts once per harness with identical PyRUA-Coder 1.0 weights.

| Benchmark | Tasks and sampling | PyRUA Coder Harness | PyRUA-Duplex+Coder | Gain |
| :--- | :--- | ---: | ---: | ---: |
| **RoboDojo core** | 10 tasks × 10 layouts | 79/100 in budget · 121.9 s policy | **81/100** in budget · **83.6 s** policy | **+2.0 pp** · **1.46×** policy · **1.36×** E2E |
| **RT-Bench** | 15 moving-target cases | 12/15 · 19.39 s median · 0/15 single-grasp | **12/15** · **9.04 s** median · **12/15** single-grasp | **2.14×** median episode time |
| **LIBERO-MAX** (Lite-PRO dynamic) | 8 events × 30 cases (40 tasks, 1 seed) | 158/240 · 1.914 s TTFA | **172/240** · **1.364 s** TTFA | **+5.8 pp** · **1.40×** TTFA |
| **LIBERO-Long** | 10 tasks × 5 seeds | 38/50 · 1.50 s TTFA · 45.7 s wall | **39/50** · **0.87 s** TTFA · **36.3 s** wall | **+2.0 pp** · **1.72×** TTFA · **1.26×** E2E |
| **LIBERO** (Four suites) | 20 tasks × 1 seed (5 per suite) | 19/20 · 0.799 s TTFA | **19/20** · **0.476 s** TTFA | **1.68×** TTFA (**1.59×** E2E w/ streaming) |

Real-robot videos and side-by-side replays are available on the
[Blog & Project Page](https://dagroup-pku.github.io/pyrua-duplex/#real).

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
