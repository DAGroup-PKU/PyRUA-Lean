<div align="center" markdown>
![PyRUA-Lean: Python for Lean Robot-Use Agents](assets/logo.svg#only-light){ width="72%" }
![PyRUA-Lean: Python for Lean Robot-Use Agents](assets/logo-dark.svg#only-dark){ width="72%" }
</div>

Write Python against `robo` to inspect a scene, move an arm and check the result.
[`pyrualean` 0.1.0 is on PyPI](https://pypi.org/project/pyrualean/0.1.0/).
Use `pyrualean play` for Lean and `pyrualean coder play` for PyRUA-Coder 1.0.

## Quick Start

Run the first commands in a fresh Python 3.10+ environment. Python 3.11 works for all three examples.

=== "Lean"

    ```bash
    python -m pip install pyrualean
    pyrualean doctor
    pyrualean list robots
    pyrualean api
    ```

    Inspect the robot methods before configuring a simulator. [Run a Lean episode](getting-started/rpent.md).

=== "Coder"

    ```bash
    python -m pip install 'pyrualean[coder]'
    pyrualean coder doctor
    pyrualean coder list benchmarks
    pyrualean coder eval --bench libero --limit 2 --dry-run
    ```

    Preview two LIBERO episodes offline. [Connect the team API or your own model](robots/coder.md#select-the-model).

=== "Uni"

    ```bash
    python -m pip install 'pyrualean[uni,robouse]'
    pyrualean doctor --profile robouse
    pyrualean list integrations
    pyrualean list tasks --json > tasks.json
    ```

    Use Python 3.11 or 3.12. Inspect the task catalog, then [run a model-free probe](robots/uni.md#start-with-mujoco).

[Quick Start](getting-started/quickstart.md){ .md-button .md-button--primary }
[CLI reference](guide/cli.md){ .md-button }
[Robot catalog](robots/index.md){ .md-button }

## Where to go next

<div class="grid cards" markdown>

-   :material-language-python: **[How It Works](getting-started/how-it-works.md)**

    Trace a Python cell from the model's request to camera feedback and the simulator's verdict.

-   :material-robot-industrial: **[PyRUA-Coder 1.0](robots/coder.md)**

    Run one episode or resume a batch across five protocols covering 1,755 episodes.

-   :material-camera: **[Uni simulations](robots/uni.md)**

    Choose Direct or Clean, inspect RGB observations and connect an external worker.

-   :material-file-document-outline: **[Output files](guide/outputs.md)**

    Find a run's code, tool calls, token use and benchmark results.

</div>

## Introduction

**PyRUA-Lean** (*Py*thon for lean *R*obot-*U*se *A*gents, the robot counterpart of computer-use agents)
turns a robot into a Python object. A tool-calling agent spends a full LLM call on every small step of a task
and re-sends everything before it each time. A PyRUA-Lean agent writes code against `robo` instead, so one call
can find an object, move above it, grasp, check the gripper and try again.

![PyRUA-Lean at a glance](assets/overview.png#only-light)
![PyRUA-Lean at a glance](assets/overview-dark.png#only-dark)

The original Lean paper reports three results.

- **The framework.** The agent composes robot primitives, VLA policies among them, into Python cells that check
  and retry locally and return only the images and state it asks for. On 700 task instances from LIBERO-PRO,
  RoboTwin 2.0 and RoboCasa365, with the same GPT-6 Astra planner and the same primitives as tool calling, success
  goes from **63.1% to 71.7%**, with **49% fewer LLM calls** and **65% fewer input tokens** on the instances both
  agents solve.
- **RoboDojo.** With this library's own motion, gripper and perception primitives and the colour images of the
  benchmark's default observation, PyRUA-Lean reaches **51.62% average success rate (Score 58.20)**, first on all
  five dimensions of the public leaderboard (snapshot of October 9, 2026).
- **PyRUA-Lean Coder v0.1-4B.** Qwen3.5-4B trained with GRPO in the PyRUA-Lean framework, on 45 LIBERO-PRO
  instances, goes from **18.8% to 44.1%** on 655 task instances it never saw in training, above the Qwen3.5-27B base
  model (29.2%).

## Citation

If you use PyRUA-Lean, please cite our paper:

```bibtex
@article{si2026fewer,
  title={Fewer tokens, better action: GPT-6 Astra robot agents with 14\% higher success rate but 65\% fewer tokens},
  author={Si, Ruiyang and Bi, Jianxin and Yang, Shunyu and Ni, Rui and Huang, Wenbo and Wang, Qiang and Jiang, Shulong and Zhang, Yintianrun and Ruan, Feixiang and Zhang, Kewei and Wang, Duomin and Li, Xiuyu and Feng, Haiwen and Dong, Zhen and Zhou, Daquan},
  journal={arXiv preprint arXiv:2610.01939},
  year={2026}
}
```
