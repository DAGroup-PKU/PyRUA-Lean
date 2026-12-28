<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-dark.svg">
    <img src="docs/assets/logo.svg" width="70%" alt="PyRUA-Lean: Python for Lean Robot-Use Agents"/>
  </picture>
</p>

<p align="center">
  <strong>PyRUA-Lean</strong> lets a vision model control a robot by writing Python.<br>
  Run a Lean policy, try PyRUA-Coder 1.0, or connect your own multimodal model.
</p>

<p align="center">
  <a href="https://pypi.org/project/pyrualean/"><img src="https://img.shields.io/pypi/v/pyrualean?logo=pypi&amp;logoColor=white&amp;color=8C0000" alt="PyPI version"></a>
  <a href="https://pypi.org/project/pyrualean/"><img src="https://img.shields.io/badge/Python-3.10%2B-3776ab?logo=python&amp;logoColor=white" alt="Python 3.10 and up"></a>
  <a href="https://dagroup-pku.github.io/PyRUA-Lean/docs/"><img src="https://img.shields.io/badge/Docs-Quick%20start-295E91" alt="Documentation"></a>
  <a href="https://dagroup-pku.github.io/PyRUA-Lean/"><img src="https://img.shields.io/badge/Project-Page-8C0000" alt="Project page"></a>
  <a href="https://arxiv.org/abs/2610.01939"><img src="https://img.shields.io/badge/arXiv-2610.01939-b31b1b.svg" alt="Paper"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-blue.svg" alt="License"></a>
</p>

<p align="center">
  <a href="#quick-start"><strong>Quick start</strong></a> ·
  <a href="docs/robots/coder.md">PyRUA-Coder</a> ·
  <a href="docs/robots/uni.md">Uni simulations</a> ·
  <a href="#robots">Robots</a> ·
  <a href="#research">Papers &amp; models</a> ·
  <a href="docs/guide/cli.md">CLI reference</a>
</p>

<!-- WeChat group QR code. WeChat expires it 7 days after it is made (this one on 2027/01/04):
     to renew it, overwrite docs/assets/wechat-group.jpg with the new code and keep the file name -->
<p align="center">
  <img src="docs/assets/wechat-group.jpg" width="240" alt="WeChat QR code of the PyRUA community group (PyRUA 社区交流群)"><br>
  <sub>微信扫码加入 PyRUA 社区交流群<br>Scan with WeChat to join the PyRUA community group</sub>
</p>

**New in [0.1.0](https://pypi.org/project/pyrualean/0.1.0/)** · One CLI now runs Lean and Coder.
Preview any of 1,755 Coder episodes or test a Uni simulation without calling a model.

<a id="quick-start"></a>

## 🚀 Quick start

**1. Install and check Lean.** Use a fresh Python 3.10+ environment. These commands need no GPU,
simulator or API key. Use `uv pip install` in place of `python -m pip install` if you use uv.

```bash
python -m pip install pyrualean
pyrualean doctor
pyrualean list robots
pyrualean api
```

`doctor` reports the active Python and package versions. `api` shows the methods a Lean agent can call on `robo`.

**2. Preview a Coder evaluation.** The Coder extra adds a second command group in the same environment.

```bash
python -m pip install 'pyrualean[coder]'
pyrualean coder doctor
pyrualean coder list benchmarks
pyrualean coder eval --bench libero --limit 2 --dry-run
```

The preview prints two task IDs and seeds as JSON. It starts no simulator, sends no requests and writes no files.
Coder includes LIBERO, LIBERO-PRO, RoboTwin, RoboLab and RoboDojo protocols.

**3. Choose what to run.**

| Goal | First step | Guide |
| --- | --- | --- |
| Use the hosted PyRUA-Coder 1.0 model | Set `PYRUA_CODER_API_KEY` and run `pyrualean coder check-server` | [Model setup](docs/robots/coder.md#select-the-model) |
| Use your own vision model | Run `pyrualean coder check-server --base-url http://127.0.0.1:8000/v1 --model my-model` | [Chat Completions and tool calls](docs/robots/coder.md#select-the-model) |
| Test a simulator without a model | Install `'pyrualean[uni,robouse]'` on Python 3.11 and run the probe below | [Uni Direct and Clean](docs/robots/uni.md) |
| Run a Lean agent with Codex, Claude or an OpenAI-compatible service | Configure a robot stack, then use `pyrualean play` | [First Lean episode](docs/getting-started/rpent.md) |

Both server checks send a one-token test request and may consume quota. For a private endpoint,
add `--api-key-env MY_MODEL_KEY` to name the variable holding its key. A custom URL receives no key by default.

<details>
<summary><strong>Try a MuJoCo simulation without a model</strong></summary>

Use a fresh Python 3.11 environment with a working MuJoCo rendering backend.

```bash
python -m pip install 'pyrualean[uni,robouse]'
pyrualean doctor --profile robouse
pyrualean probe --robouse-task libero-style/libero-push-block-to-pad \
  --seed 0 --out runs/first-probe
```

Check `runs/first-probe/probe.json` for two steps and two RGB views (`front` and `top`).
Expect `task_success=false` because the probe holds the arm still. Use a new output directory for each run.

</details>

<details>
<summary><strong>Run a Lean policy on the same MuJoCo task</strong></summary>

After the probe passes, set `OPENAI_API_KEY`, `BASE_URL` and `MODEL` for an OpenAI-compatible
vision model. Run this in an isolated environment because Lean executes model-generated Python.

```bash
pyrualean play --robot uni_gripper --arm cells --tool-profile direct \
  --robouse-task libero-style/libero-push-block-to-pad --seed 0 \
  --runtime openai --base-url "$BASE_URL" --model "$MODEL" --out runs/first-policy
```

</details>

<details>
<summary><strong>Run a Coder episode and summarize a batch</strong></summary>

Prepare [LIBERO and SAM3](install/coder/README.md) first. With the team key set and the SAM3 service running,
use a fresh output directory for each example.

```bash
pyrualean coder play --robot libero_xpl --suite libero_goal --task 0 --seed 40 \
  --sam3-endpoint 127.0.0.1:8455 --out runs/first-episode
pyrualean coder eval --bench libero --limit 2 --slots 0:1 \
  --sam3 127.0.0.1:8455 --out runs/first-batch
pyrualean coder summarize runs/first-batch --json
```

To change providers, use the same `--base-url`, `--model` and optional `--api-key-env` flags as for `check-server`.
Run model-generated Python in an isolated environment with only the resources the episode needs.

</details>

## 🔥 News

- [2026/12/22] **[PyRUA-Lean 0.1.0 is on PyPI](https://pypi.org/project/pyrualean/0.1.0/).**
  Try the [Coder CLI](docs/robots/coder.md), run a [Uni simulation](docs/robots/uni.md),
  or start with an [offline example](#quick-start).

<details>
<summary>Earlier releases and research updates</summary>

<!-- Newest first. An entry of another PyRUA project names the project in bold and links its page and paper. -->

- [2026/12/16] ⚡ **PyRUA-Duplex: blog, project page and code are out.** A Skydive-style full-duplex and streaming
  harness for [PyRUA-Coder 1.0](https://dagroup-pku.github.io/PyRUA-Lean/coder/) and Frontier LLM APIs that executes
  complete Python statements while the model is still writing code, tracks moving objects without privileged target
  poses, and interrupts motions on mid-flight goal changes. Under identical weights and tools, it delivers **+9.2 pp**
  SR / **3.20×** median speedup on LIBERO-MAX (240 pairs) and **100%** (15/15 vs. 8/15) / **4.37×** speedup on
  RT-Bench moving targets via the Official Coder API, **+7.8 pp** / **1.88×** / **−61%** cost on RT-Bench with
  `gpt-6.3-astra`, and **1.46×** policy speedup across all ten core RoboDojo tasks (`121.9 s → 83.6 s`).
  [[Page]](https://dagroup-pku.github.io/pyrua-duplex/)
  [[Code]](https://github.com/DAGroup-PKU/PyRUA-Lean/tree/Duplex)
  [[Docs]](https://github.com/DAGroup-PKU/PyRUA-Lean/blob/Duplex/docs/PYRUA_DUPLEX.md)
- [2026/12/12] 🤖 **PyRUA-Coder 1.0: API and harness are out.** A 27B robot-use agent built on Qwen3.8-27B and
  trained only in simulation: it acts by writing Python against a single Robot API, takes about 1 s per turn on a
  single 48 GB RTX 4090, and works zero-shot on unseen tasks, environments, objects and embodiments, including an
  unseen physical dual-arm Franka. The model is served through the PyRUA-Coder API.
  [[Page]](https://dagroup-pku.github.io/PyRUA-Lean/coder/) [[Paper]](https://arxiv.org/abs/2612.17172)
  [[API]](https://pyrua-coder-api.pku-dagroup.com/) [[Code]](https://github.com/DAGroup-PKU/PyRUA-Lean/tree/Coder)
- [2026/11/25] 🖐️ **PyRUA-Dex: paper is out.** Coding agents learn dexterous bimanual manipulation as Python
  programs, without demonstrations. PyRUA-Dex sets a new state of the art on Bench2Dex with a score of **72.9** and
  reaches **81.0%** success on DexJoCo under full randomization, ahead of every trained policy on both benchmarks.
  On a real platform with two 22-DoF hands it learns to play piano and write calligraphy; a new piece from sheet
  music takes as little as 30 minutes.
  [[Page]](https://vme0522.github.io/PyRUA-Dex/) [[Paper]](https://arxiv.org/abs/2611.33144)
  [[Code]](https://github.com/DAGroup-PKU/PyRUA-Lean/tree/dex)
- [2026/11/05] ⚖️ **PyRUA-RSIJudge: paper and code are out.** When a self-improving robot agent reads the
  benchmark's success criteria while it learns, does it learn the task or the verifier? On 16 RoboDojo tasks whose
  criteria ask for more than the instruction, reading them leads **51.6% to 27.8%** under the original criteria, but
  **45.0% against 47.2%** on the same episodes under instruction-faithful criteria, and what it adds does not carry
  over to new tasks.
  [[Page]](https://dagroup-pku.github.io/PyRUA-Lean/RSIJudge/) [[Paper]](https://arxiv.org/abs/2611.08318)
  [[Code]](https://github.com/DAGroup-PKU/PyRUA-Lean/tree/RSIJudge)
- [2026/11/04] 🦾 **PyRUA-REAL: paper is out.** Coding agents learn reusable robot skills by testing and refining Python programs on real robots. PyRUA-REAL averages **91.1% success across 8 real-world tasks** during development. On RoboDojo, the resulting programs reach **84.4% average success across 42 tasks** without language-model calls at evaluation time.
  [[Page]](https://dagroup-pku.github.io/PyRUA-Lean/real/) [[Paper]](https://arxiv.org/abs/2611.06768)
- [2026/11/04] 🚜 **PyRUA-DataFarm: paper and code are out.** A coding agent takes over the teleoperator's job:
  from a data request and one calibration episode, it rebuilds the task in simulation and renders photographic,
  action-labelled multi-view data. On five real-robot tasks, policies trained only on farm data reach 93 successes
  in 100 trials against 84 for teleoperated data, and 87 against 46 under an unseen tablecloth and coloured light.
  [[Page]](https://dagroup-pku.github.io/PyRUA-Lean/DataFarm/) [[Paper]](https://arxiv.org/abs/2611.05320)
  [[Code]](https://github.com/DAGroup-PKU/PyRUA-Lean/tree/DataFarm)
- [2026/11/03] 🏟️ **Rank 1 on the RoboColiseum leaderboard**: on [RoboColiseum](https://robocoliseum.ai/leaderboard),
  an embodied-AI benchmark jointly initiated by nearly 20 universities, companies and research institutes worldwide,
  including Hugging Face, NVIDIA and Tsinghua University, PyRUA-Lean with GPT-6.1 Sol and no VLA policy is **rank 1**
  of 26 entries overall (0.8276), with Instruction Following 0.9925, Spatial Reasoning 0.9792, Robustness 0.8492 and
  General Manipulation 0.4897.
  [[Leaderboard]](https://robocoliseum.ai/leaderboard) [[Docs]](https://dagroup-pku.github.io/PyRUA-Lean/docs/robots/robocoliseum/)
  <br><img src="docs/assets/robocoliseum-leaderboard.jpg" width="90%"
       alt="RoboColiseum leaderboard on November 3, 2026: PyRUA-Lean is rank 1 on the overall board">
- [2026/10/30] 🔁 **PyRUA-RSI, offline version, open-sourced**: one fixed Python program per RoboDojo task, written
  ahead of time against the same `robo` API and run with no model call at evaluation time. On RoboDojo eval seed 0
  (54 task configurations, 2,100 episodes) it reaches an **82.82%** average success rate (Score 87.16); on the held-out
  seed 2, 80.73% (85.36). [[Programs]](integrations/xpolicylab/PyRUA_RSI)
  [[Results]](integrations/xpolicylab/evaluation/robodojo_summary_rsi.md). Details in a forthcoming technical report.
- [2026/10/24] 🏔️ **#1 on the RoboDojo-Sim leaderboard**: PyRUA-Lean is now listed on the official leaderboard with
  Score 55.26 and a **50.35%** average success rate, the first entry above 50%.
  [[Leaderboard]](https://robodojo-benchmark.com/leaderboard)
  <br><img src="docs/assets/robodojo-leaderboard.jpg" width="90%"
       alt="RoboDojo-Sim leaderboard on October 24, 2026: PyRUA-Lean is the highest of 62 models on the summit chart">
- [2026/10/21] 🏆 **RoboDojo official evaluation**: run by the RoboDojo team, PyRUA-Lean reaches a **50.35%** average
  success rate (Score 55.26) on all 42 tasks, **rank 1** against the current RoboDojo-Sim leaderboard.
  [[Official results]](integrations/xpolicylab/evaluation/robodojo_summary_official.md)
- [2026/10/21] 🦾 **Real robot**: on an AF8 dual-arm robot, GPT-6 Astra writes every Python cell and puts all five
  tabletop blocks into a bowl, in two independent uncut episodes (41 and 42 cells, about 22 minutes each).
  [[Videos]](https://dagroup-pku.github.io/PyRUA-Lean/#real-robot)
- [2026/10/15] 🤗 **PyRUA-Lean Coder v0.1-4B** is on Hugging Face. [[Model]](https://huggingface.co/DAGroup-PKU/PyRUA-Lean-Coder-v0.1-4B)
- [2026/10/13] 📄 **arXiv v2** is out as a technical report: it adds RoboDojo and PyRUA-Lean Coder v0.1-4B.
  [[Paper]](https://arxiv.org/abs/2610.01939)
- [2026/10/13] 🤖 **RoboDojo**: without any VLA policy or privileged information, PyRUA-Lean reaches a **51.62%**
  average success rate (Score 58.20), 19.4 points above the best entry of the public leaderboard (snapshot of October 9, 2026).
  The adapter is open as a pull request to XPolicyLab for RoboDojo's official evaluation
  ([XPolicyLab#168](https://github.com/XPolicyLab/XPolicyLab/pull/168)).
  [[Adapter]](integrations/xpolicylab)
- [2026/10/01] 📄 **arXiv v1** is out. [[Paper]](https://arxiv.org/abs/2610.01939v1)

</details>

<a id="research"></a>

## 💡 Introduction

**PyRUA** (*Py*thon for *R*obot-*U*se *A*gents, the robot counterpart of computer-use agents) is a series of
projects on robot agents that act through Python code. PyRUA-Lean and PyRUA-Coder 1.0 come first; the other
papers of the series follow.

<!-- PyRUA projects: PyRUA-Lean and PyRUA-Coder stay on the first line. Every other project adds
     ` | <a href="<its project page>"><b>🌐 PyRUA-Name</b></a>` to the second line,
     in the order of "More PyRUA papers" in Introduction -->
<h3 align="center">
<a href="https://dagroup-pku.github.io/PyRUA-Lean/docs/"><b>📚 Docs</b></a> |
<a href="https://dagroup-pku.github.io/PyRUA-Lean/"><b>🌐 PyRUA-Lean</b></a> |
<a href="https://dagroup-pku.github.io/PyRUA-Lean/coder/"><b>🌐 PyRUA-Coder</b></a>
</h3>
<h4 align="center">
<a href="https://dagroup-pku.github.io/PyRUA-Lean/DataFarm/"><b>🌐 PyRUA-DataFarm</b></a> |
<a href="https://dagroup-pku.github.io/PyRUA-Lean/real/"><b>🌐 PyRUA-REAL</b></a> |
<a href="https://dagroup-pku.github.io/PyRUA-Lean/RSIJudge/"><b>🌐 PyRUA-RSIJudge</b></a> |
<a href="https://vme0522.github.io/PyRUA-Dex/"><b>🌐 PyRUA-Dex</b></a> |
<a href="https://dagroup-pku.github.io/pyrua-duplex/"><b>🌐 PyRUA-Duplex</b></a>
</h4>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/overview-dark.png">
    <img src="docs/assets/overview.png" width="100%"
         alt="PyRUA-Lean at a glance. Top: against tool calling with the same planner and primitives, success rate 63.1% to 71.7% overall, 65% fewer input tokens and 2.2x cheaper per solved episode. Bottom left: RoboDojo, 51.6% average success rate against 32.3% for the best entry of the public leaderboard. Bottom right: PyRUA-Lean Coder v0.1-4B, 18.8% to 44.1% on unseen task instances after GRPO training on 45 LIBERO-PRO instances">
  </picture>
</p>

### PyRUA-Lean

[[Page]](https://dagroup-pku.github.io/PyRUA-Lean/) [[Paper]](https://arxiv.org/abs/2610.01939) [[Model]](https://huggingface.co/DAGroup-PKU/PyRUA-Lean-Coder-v0.1-4B) [[Docs]](https://dagroup-pku.github.io/PyRUA-Lean/docs/)

A token-efficient harness for robot-use agents, with a higher success rate than tool calling, that generalizes
across robots and benchmarks; PyRUA-Lean Coder v0.1-4B is trained in it.

- **The framework.** The agent composes robot primitives, VLA policies among them, into Python cells that check
  and retry locally and return only the images and state it asks for. On 700 task instances from LIBERO-PRO,
  RoboTwin 2.0 and RoboCasa365, with the same GPT-6 Astra planner and the same primitives as tool calling, success
  goes from **63.1% to 71.7%**, with **49% fewer LLM calls** and **65% fewer input tokens** on the instances both
  agents solve.
- **RoboDojo.** With this library's own motion, gripper and perception primitives and the colour images of the
  benchmark's default observation, PyRUA-Lean reaches **51.62% average success rate (Score 58.20)**, first on all
  five dimensions of the public leaderboard (snapshot of October 9, 2026).
- **[PyRUA-Lean Coder v0.1-4B](https://huggingface.co/DAGroup-PKU/PyRUA-Lean-Coder-v0.1-4B).** Qwen3.5-4B trained
  with GRPO in the PyRUA-Lean framework, on 45 LIBERO-PRO instances, goes from **18.8% to 44.1%** on 655 task
  instances it never saw in training, above the Qwen3.5-27B base model (29.2%).

### PyRUA-Coder 1.0

[[Page]](https://dagroup-pku.github.io/PyRUA-Lean/coder/) [[Paper]](https://arxiv.org/abs/2612.17172) [[API]](https://pyrua-coder-api.pku-dagroup.com/) [[CLI guide]](docs/robots/coder.md)

A real-time open-world robot-use agent, served through the [PyRUA-Coder API](https://pyrua-coder-api.pku-dagroup.com/).
Use `pyrualean coder` with the hosted model or your own multimodal endpoint. The [original Coder branch](https://github.com/DAGroup-PKU/PyRUA-Lean/tree/Coder) contains the paper release.

- **Code as action.** A 27B model built on Qwen3.8-27B and trained only in simulation acts by writing Python
  against a single Robot API; Residual Contextual Reasoning (RCR), line-level annotations that carry the
  task-relevant context its code does not express, takes the place of a long chain of thought.
- **Real-time.** About 1 s per turn on a single 48 GB RTX 4090.
- **Open-world.** Zero-shot on unseen tasks, environments, objects and embodiments, including an unseen physical
  dual-arm Franka.

### More PyRUA papers

<!-- PyRUA projects: one bullet per project, in order of release: `- **[PyRUA-Name](<its project page>)**: <one line
     on what it is>`, details as indented sub-bullets. Add the project to the second line of links at the top as well. -->

- **[PyRUA-DataFarm](https://dagroup-pku.github.io/PyRUA-Lean/DataFarm/)**: a data farm in which a coding agent
  takes over the teleoperator's job, turning a data request and one calibration episode into real-ready robot data:
  synchronized photographic camera views labelled with the robot's exact actions. Code on the
  [`DataFarm` branch](https://github.com/DAGroup-PKU/PyRUA-Lean/tree/DataFarm).
  - **The farm.** The agent rebuilds the task in simulation, writing the scene, an expert controller and a success
    judge; a video model conditioned on real images renders each rollout, and independent judges certify the expert
    and every rendered episode before admission.
  - **Real robot.** On five real-robot tasks, π<sub>0.5</sub> policies trained only on farm data match policies
    trained on as many teleoperated episodes (**93 vs. 84** successes in 100 trials), and under an unseen tablecloth
    and coloured light keep **87** successes where the teleoperation-trained policies fall to 46.
  - **Cost.** Adapting a task is fully automatic and costs **$21** of API usage on average, plus $5 for a render
    contract; every further episode costs **$0.80** on average, with no robot or operator.
- **[PyRUA-REAL](https://dagroup-pku.github.io/PyRUA-Lean/real/)**: a framework in which coding agents run
  Python programs on physical robots, use feedback from each attempt to revise the code, and retain the
  resulting skills for future tasks.
  - **Real-world manipulation.** PyRUA-REAL averaged **91.1% success** across **8 real-world tasks** during development:
    tic-tac-toe, five-block stacking, Tower of Hanoi, towel folding, Push T, block sorting, block storage, and Ethernet insertion.
    Only Ethernet insertion required online agent assistance.
  - **RoboDojo.** Across **42 tasks**, the fixed programs achieved **84.4%** average success, with no language-model calls during evaluation.
  - **Faster execution.** Across two real-world tasks, PyRUA-REAL achieved a **4.6–5.0× speedup** over PyRUA-Lean’s online coding and a **9.9–11.5× speedup** over GPT-6-Astra’s online action selection.
- **[PyRUA-RSIJudge](https://dagroup-pku.github.io/PyRUA-Lean/RSIJudge/)**: a controlled study of Criteria Exposure,
  self-improving robot agents that read the benchmark's success criteria while they learn, with instruction-faithful
  criteria that verify only what the instruction asks. Code on the
  [`RSIJudge` branch](https://github.com/DAGroup-PKU/PyRUA-Lean/tree/RSIJudge).
  - **One switch.** One self-improvement loop, a GPT-6 Astra actor writing Python cells against `robo` and a Claude
    Code learner revising a per-task library of skills and memory, runs on 25 RoboDojo tasks twice: the learner reads
    only whether each episode succeeded (w/o CE), or also the criteria code, score and stages (w/ CE).
  - **The lead follows the verifier.** On the 16 tasks whose criteria ask for more than the instruction, exposure
    leads **51.6% to 27.8%** under the original criteria; judged by instruction-faithful criteria on the same
    episodes, it is **45.0% against 47.2%**. A learner that reads the faithful criteria instead scores 65.0% under
    them and 13.5% under the original ones.
  - **Transfer.** Distilled into one library, the success-only libraries add 15 successes in 200 on ten new
    RoboDojo tasks and the exposed ones 6; on LIBERO-PRO and RoboCasa365, only experience gathered within the
    target benchmark helps.
- **[PyRUA-Dex](https://vme0522.github.io/PyRUA-Dex/)**: a framework in which coding agents learn dexterous bimanual
  manipulation as Python programs, without demonstrations. Code on the
  [`dex` branch](https://github.com/DAGroup-PKU/PyRUA-Lean/tree/dex).
  - **Two stages.** During exploration, multiple agents explore in parallel for task skills and ways to compose
    them, and a distilling agent condenses the successful attempts into a task library and one program; during
    refinement, the program is improved on randomized layouts for robustness and execution efficiency. The frozen
    program calls no language model.
  - **Bench2Dex.** On 26 tasks, PyRUA-Dex sets a new state of the art with a score of **72.9**, above every entry
    trained on the benchmark's demonstrations (best 70.5).
  - **DexJoCo.** On the 16-DoF Allegro hand in MuJoCo, it succeeds in **88.5%** of the rand-obj episodes and
    **81.0%** of the rand-full ones, against 54.1% and 40.3% for the strongest trained policy, π<sub>0.5</sub>.
  - **Real world.** On two Franka FR3 arms with two 22-DoF Sharpa Wave SE hands, frozen programs put cubes into a
    basket, stack cubes, write "Dex" with a brush and play piano with both hands; with the piano skill, a new piece
    from sheet music takes as little as 30 minutes.
- **[PyRUA-Duplex](https://dagroup-pku.github.io/pyrua-duplex/)**: a Skydive-style full-duplex and streaming harness
  for [PyRUA-Coder 1.0](https://dagroup-pku.github.io/PyRUA-Lean/coder/) and Frontier LLM APIs that executes complete
  Python statements while the model is still writing code, tracks moving objects, and interrupts actions on goal
  changes or workspace hazards—using identical model weights and robot tools. Code on the
  [`Duplex` branch](https://github.com/DAGroup-PKU/PyRUA-Lean/tree/Duplex).
  - **Official Coder API (`PyRUA-Coder-1.0`).** Across 600 paired episodes (`hosted_api`), Duplex delivers **+9.2 pp**
    SR / **3.20×** median speedup on LIBERO-MAX (240 pairs), **+13.3 pp** / **2.57×** on RT-Bench (60 pairs), and
    **100%** (15/15 vs. 8/15) / **4.37×** faster completion on moving targets, with **0** wasted redirect steps and
    **0** workspace pause violations.
  - **Frontier LLM APIs (`gpt-6.3-astra`).** Achieves **+7.8 pp** SR / **1.88×** faster / **−61%** API cost on
    RT-Bench, **+46.6 pp** (`0` vs. `11.7` violations) on RT-Safety, **+5.0 pp** / **1.48×** / **−42%** cost on
    LIBERO-MAX Dynamic, and **0** vs. `6` HTTP 413 errors on LIBERO-PRO Static.
  - **RoboDojo core (Isaac Sim 5.1).** Across 10 core tasks (100 layouts, local `PyRUA-Coder-1.0`), mean policy time
    falls from 121.9 s to **83.6 s (1.46×)** with **81/100** solved in budget (vs. 79/100), improving all ten tasks.

<a id="robots"></a>

## 🦾 Robots

Use `pyrualean list robots` for Lean adapters. The [Coder registry](docs/robots/coder.md#prepare-the-simulator)
has its own robot names and evaluation rules. Run `pyrualean coder list robots` to inspect it.

| Robot | Benchmark | Runs on | Robot and skills |
|---|---|---|---|
| `uni_gripper` | [Uni simulations](docs/robots/uni.md) | Local process or prepared Uni episode | Direct or Clean, dynamic cameras and one or more arms |
| `robodojo_xpl_rgb` | [RoboDojo](https://dagroup-pku.github.io/PyRUA-Lean/docs/robots/robodojo/) | [XPolicyLab](https://github.com/XPolicyLab/XPolicyLab), under RoboDojo's own evaluation client | two ARX-X5 arms; this library's own motion, gripper and perception primitives, SAM3; the three colour images of the default observation; no VLA |
| `libero` (default) | [LIBERO-PRO](https://dagroup-pku.github.io/PyRUA-Lean/docs/robots/libero/) | RPent | Franka arm; scripted servos, Pi0.5 VLA, SAM3 perception |
| `robotwin` | [RoboTwin 2.0](https://dagroup-pku.github.io/PyRUA-Lean/docs/robots/robotwin/) | RPent | two arms; LingBot-VLA |
| `robocasa` | [RoboCasa365](https://dagroup-pku.github.io/PyRUA-Lean/docs/robots/robocasa/) | RPent | mobile manipulator; RLDX-1 VLA, navigation |
| `robocoliseum` | [RoboColiseum](docs/robots/robocoliseum.md) | GenieSim | AgiBot G2 with RGB-D cameras and SAM3 |
| *real robot* | [Demos](https://dagroup-pku.github.io/PyRUA-Lean/#real-robot) | AF8 dual-arm robot | two arms, a head camera and two RGB-D wrist cameras; motion planning, gripper and perception primitives with force and torque guards; no VLA; integration coming soon |

New robots are added through XPolicyLab ([Adding a Robot](https://dagroup-pku.github.io/PyRUA-Lean/docs/robots/adding-a-robot/)).

## 📊 Performance

**Code cells against tool calling** (GPT-6 Astra, same primitives; calls, tokens and cost per solved episode on
the task instances both agents solved):

| Benchmark | Success, tool calling | Success, PyRUA-Lean | LLM calls | Input tokens | Cost |
|---|---|---|---|---|---|
| LIBERO-PRO | 83.0 | **94.0** | 21.4 → 8.4 | 1.23M → 273k | $2.49 → $0.79 |
| RoboTwin 2.0 | 60.0 | **69.2** | 12.2 → 8.9 | 415k → 245k | $1.00 → $0.66 |
| RC365 atomic | 78.9 | **86.7** | 10.4 → 5.6 | 261k → 171k | $0.62 → $0.54 |
| RC365 composite | 34.4 | **39.4** | 28.4 → 14.9 | 1.22M → 603k | $2.01 → $1.25 |
| **All** | 63.1 | **71.7** | 17.0 → 8.7 | 788k → 276k | $1.63 → $0.74 |

**RoboDojo** (success rate %, the leaderboard's average over its five dimensions; top entries of a snapshot
of the public leaderboard taken on October 9, 2026; the official evaluation was run by the RoboDojo team,
[full results](integrations/xpolicylab/evaluation/robodojo_summary_official.md)):

| Entry | Type | Average | Gen. | Prec. | Long-Hor. | Memory | Open |
|---|---|---|---|---|---|---|---|
| **PyRUA-Lean** (GPT-6 Astra), official evaluation | Agent | **50.35** | 43.17 | **38.25** | 43.75 | **68.33** | 58.25 |
| **PyRUA-Lean** (GPT-6 Astra), our run | Agent | **51.62** | **45.83** | 37.25 | **48.00** | 63.00 | **64.00** |
| **PyRUA-RSI** (fixed programs), our run, seed 0 | Code | 82.82 | 72.33 | 83.50 | 80.00 | 95.00 | 83.25 |
| VPP2 | WAM | 32.26 | 29.50 | 35.17 | 37.00 | 55.56 | 4.08 |
| PhysicalRSI | Agent + VLA | 31.38 | 15.62 | 32.50 | 37.33 | 46.56 | 24.92 |
| Awomo-0.5 | WAM | 29.64 | 23.84 | 33.50 | 26.75 | 41.22 | 22.92 |
| Simate-beta | VLA | 27.96 | 27.95 | 26.92 | 43.42 | 33.00 | 8.50 |

**PyRUA-Lean Coder v0.1-4B** (success rate %, PyRUA-Lean framework):

| Planner | Trained on (45) | LIBERO-PRO other (155) | RoboTwin 2.0 (250) | RC365 atomic (90) | RC365 composite (160) | All unseen (655) |
|---|---|---|---|---|---|---|
| Qwen3.5-4B | 37.8 | 13.5 | 14.0 | 52.2 | 12.5 | 18.8 |
| Qwen3.5-27B | 64.4 | **38.1** | 20.8 | 65.6 | 13.1 | 29.2 |
| **PyRUA-Lean Coder v0.1-4B** | **71.1** | 37.4 | **52.4** | **76.7** | **19.4** | **44.1** |

## 🤗 Acknowledgements

Thanks to the following open-source projects:

- [RPent](https://github.com/RLinf/RPent)
- [XPolicyLab](https://github.com/XPolicyLab/XPolicyLab)
- [RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo)
- [GenieSim](https://github.com/AgibotTech/genie_sim)
- [SAM 3](https://github.com/facebookresearch/sam3)
- [Codex CLI](https://github.com/openai/codex)
- [miles](https://github.com/radixark/miles)
- [SGLang](https://github.com/sgl-project/sglang)
- [Qwen3.5](https://huggingface.co/Qwen/Qwen3.5-4B)

## 🌟 Star History

[![Star History Chart](https://api.star-history.com/svg?repos=DAGroup-PKU/PyRUA-Lean&type=Date)](https://star-history.com/#DAGroup-PKU/PyRUA-Lean&Date)

## 📖 BibTeX

```bibtex
@article{si2026fewer,
  title={Fewer tokens, better action: GPT-6 Astra robot agents with 14\% higher success rate but 65\% fewer tokens},
  author={Si, Ruiyang and Bi, Jianxin and Yang, Shunyu and Ni, Rui and Huang, Wenbo and Wang, Qiang and Jiang, Shulong and Zhang, Yintianrun and Ruan, Feixiang and Zhang, Kewei and Wang, Duomin and Li, Xiuyu and Feng, Haiwen and Dong, Zhen and Zhou, Daquan},
  journal={arXiv preprint arXiv:2610.01939},
  year={2026}
}
```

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

<!-- PyRUA projects: the BibTeX of the other projects goes here, in this one collapsed block -->
<details>
<summary>BibTeX of the other PyRUA projects</summary>

```bibtex
@misc{datafarm2026,
  title  = {PyRUA-DataFarm: LLM Agent as a Cost-Efficient Teleoperator for Real-Ready Robot Data},
  author = {Zhang, Kewei and Ma, Juncheng and Lv, Guodong and Wang, Duomin and Ruan, Feixiang and Si, Ruiyang and
            Zhang, Chuanrui and Chen, Yuxuan and Chen, Hao and Liu, Yichen and Zhang, Yintianrun and Deng, Yufan and
            Xie, Enze and Zhou, Daquan},
  year   = {2026},
  eprint = {2611.05320},
  archivePrefix = {arXiv},
  url    = {https://arxiv.org/abs/2611.05320}
}
```
```bibtex
@misc{wang2026pyruareal,
  title = {{PyRUA-REAL}: Robot Exploration and Adaptive Learning through {RSI} in the Real World},
  author = {Qiang Wang and Jianxin Bi and Shulong Jiang and Ruiyang Si and Wenbo Huang and Kaiqi Chen and Jiaxin Li and Liyun Li and Xuanyi Li and Daquan Zhou},
  year = {2026},
  eprint = {2611.06768},
  archivePrefix = {arXiv},
  primaryClass = {cs.RO},
  url = {https://arxiv.org/abs/2611.06768}
}
```
```bibtex
@article{huang2026criteria,
  title   = {Learning the Task or Learning the Verifier? Rethinking Criteria Exposure in Embodied Self-Improvement},
  author  = {Huang, Wenbo and Bi, Jianxin and Yang, Shunyu and Si, Ruiyang and Ni, Rui and Wang, Qiang and
             Jiang, Shulong and Zhang, Yintianrun and Ruan, Feixiang and Zhang, Kewei and Huang, Ye and
             Gong, Shukai and Zhou, Daquan},
  journal = {arXiv preprint arXiv:2611.08318},
  year    = {2026}
}
```
```bibtex
@article{ruan2026pyruadex,
  title   = {{PyRUA-Dex}: Learning Programmatic Policies for Dexterous Bimanual
             Manipulation with Coding Agents},
  author  = {Ruan, Feixiang and Lv, Guodong and Zhang, Kewei and Huang, Wenbo and
             Zhang, Yintianrun and Wang, Qiang and Si, Ruiyang and Yang, Shunyu and
             Jiang, Shulong and Duan, Weicheng and Ni, Rui and Bi, Jianxin and
             Wang, Lekai and Fan, Yuze and Li, Haobo and Fu, Zeliang and
             Zhang, Jiankun and Wang, Duomin and Xie, Enze and Zhou, Daquan},
  journal = {arXiv preprint arXiv:2611.33144},
  year    = {2026}
}
```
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

</details>
