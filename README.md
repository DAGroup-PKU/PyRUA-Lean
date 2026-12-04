<div align="center">

# PyRUA-REAL: Robot Exploration and Adaptive Learning through RSI in the Real World

Qiang Wang<sup>1,*</sup>, Jianxin Bi<sup>1,3,*,‡</sup>, Shulong Jiang<sup>1,*</sup>, Ruiyang Si<sup>1</sup>, Wenbo Huang<sup>1</sup>, Kaiqi Chen<sup>1</sup>, Jiaxin Li<sup>1</sup>, Liyun Li<sup>2</sup>, Xuanyi Li<sup>2,†</sup>, Daquan Zhou<sup>1,†</sup>

<sup>1</sup>Peking University &nbsp; <sup>2</sup>EngineAI &nbsp; <sup>3</sup>National University of Singapore

<sup>*</sup>Equal contribution &nbsp; <sup>‡</sup>Project lead &nbsp; <sup>†</sup>Corresponding author

[![Project Page](https://img.shields.io/badge/Project-Page-8C0000.svg)](https://dagroup-pku.github.io/PyRUA-Lean/real/)
[![arXiv](https://img.shields.io/badge/arXiv-2611.06768-b31b1b.svg)](https://arxiv.org/abs/2611.06768)
[![Hugging Face](https://img.shields.io/badge/🤗%20HuggingFace-Paper-yellow.svg)](https://huggingface.co/papers/2611.06768)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

[🌐 Project Page](https://dagroup-pku.github.io/PyRUA-Lean/real/) · [📄 Paper](https://arxiv.org/pdf/2611.06768) · [🎬 Videos](https://dagroup-pku.github.io/PyRUA-Lean/real/#performance)

</div>

**PyRUA-REAL** studies how coding agents turn physical interaction into lasting robot capabilities.
Agents explore tasks on real robots, revise programs using execution feedback, and retain what they
learn as persistent memory and reusable skills. The foundation model parameters stay fixed;
improvement is stored in code and experience.

<p align="center">
  <img src="website/assets/pyrua-real-teaser-final.png" width="100%" alt="PyRUA-REAL overview: embodied recursive self-improvement, continued program refinement, real-world manipulation tasks, and RoboDojo evaluation.">
</p>

This branch contains the **project website and its assets**. The robot-control framework and
experiment implementation are not included in this branch.

## 🔥 News

- [2026/11/04] 📄 The [PyRUA-REAL paper](https://arxiv.org/abs/2611.06768) is on arXiv.
  Explore the [project page](https://dagroup-pku.github.io/PyRUA-Lean/real/) for task videos,
  development histories, and interactive results.

## 💡 How it works

A **researcher agent** chooses experimental objectives and technical approaches. An **engineer
agent** implements programs, runs robot trials, and diagnoses failures. Their reports connect local
code revisions with decisions about when to refine an approach or try a different one.

A persistent repository retains environmental facts, attempted approaches, outcomes, and reusable
implementations. Later experiments use this experience to develop and adapt robot skills. For
deployment, the resulting programs can run without online language-model decisions while still
using live observations for perception, control, and recovery.

The study examines improvement beyond first success, agent collaboration, execution feedback,
explicit task requirements, skill transfer, and the efficiency of deployment without an online agent.

## Starting an exploration session

**Set up the workstation once.** On the robot workstation, open the workspace that contains
the installed robot controller. For example:

```bash
cd /home/estar/workspace
mkdir -p platforms/dual_fr3_robotiq
```

Create or update `platforms/dual_fr3_robotiq/FACTS.md` with the hardware and calibration
facts for this station. Include the arm and camera assignments, coordinate frames, units,
and paths to verified calibration files. The example platform ID comes from
[the Franka Duo platform configuration](platform/franka_duo/PLATFORM.yaml). If you use a
different platform ID, use it for both the facts directory and the active task below.

**For each new task**, fill in the following two files. The example uses a task named
`stack_blocks` and Codex CLI for both agents.

**Create `tasks/stack_blocks/goal.yaml`.** Describe the task and what you would count as success.

```yaml
goal: Stack the blue block on the red block.
success_criterion: The blue block stays on the red block for five seconds after release.
```

**Fill in `runtime/ACTIVE_TASK.yaml`.** Use your task ID in both paths and set
`workspace_root` to the absolute path of the robot workspace.

```yaml
task_id: stack_blocks
platform_id: dual_fr3_robotiq
goal_path: tasks/stack_blocks/goal.yaml
task_runtime: runtime/tasks/stack_blocks
workspace_root: /home/estar/workspace
```

**Run from the workspace root.** The commands read the task ID from the active task file
and start each agent in its own tmux session.

```bash
task_id=$(python3 -c 'import yaml; print(yaml.safe_load(open("runtime/ACTIVE_TASK.yaml"))["task_id"])')
tmux new-session -d -s "${task_id}_engineer" -c "$PWD" 'exec codex "$(cat agents/prompts/ENGINEERING_AGENT.md)"'
tmux new-session -d -s "${task_id}_researcher" -c "$PWD" 'exec codex "$(cat agents/prompts/RESEARCHER_RUNNER.md)"'
tmux attach-session -t "${task_id}_researcher"
```

## 📊 Results

### Real-world manipulation

Experiments cover eight tasks on a dual-arm Franka platform: tic-tac-toe, five-block stacking,
Tower of Hanoi, towel folding, Push T, block sorting, block storage, and Ethernet insertion.

The average recorded success rate is **91.1% across the eight tasks**. These are development
statistics aggregated across attempts and program revisions, not a held-out evaluation of one
frozen policy. Seven tasks yield agent-free skills; Ethernet insertion uses online agent assistance.
The paper evaluates frozen-program deployment separately.

See the [task videos](https://dagroup-pku.github.io/PyRUA-Lean/real/#performance),
[real-world results](https://dagroup-pku.github.io/PyRUA-Lean/real/#real-world-charts), and
[continued improvement](https://dagroup-pku.github.io/PyRUA-Lean/real/#result-improvement).

### RoboDojo

Complementary evaluation covers **42 RoboDojo tasks** across generalization, precision,
long-horizon execution, memory, and open-ended tasks. The paper abstract and project page report
**84.4% average success**. The website provides an
[interactive comparison by capability group](https://dagroup-pku.github.io/PyRUA-Lean/real/#result-benchmark).

## 📖 Citation

```bibtex
@article{wang2026pyruareal,
  title={PyRUA-REAL: Robot Exploration and Adaptive Learning through RSI in the Real World},
  author={Wang, Qiang and Bi, Jianxin and Jiang, Shulong and Si, Ruiyang and Huang, Wenbo and Chen, Kaiqi and Li, Jiaxin and Li, Liyun and Li, Xuanyi and Zhou, Daquan},
  journal={arXiv preprint arXiv:2611.06768},
  year={2026},
  url={https://arxiv.org/abs/2611.06768}
}
```

## 🤗 License

Repository code is licensed under [Apache License 2.0](LICENSE). The bundled HLS player retains
its [upstream license](website/vendor/hls-LICENSE.txt).
