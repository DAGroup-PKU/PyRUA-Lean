# PyRUA-RSIJudge

<p align="center"><b>Learning the Task or Learning the Verifier? Rethinking Criteria Exposure in Embodied Self-Improvement</b></p>

<p align="center">
  <a href="https://dagroup-pku.github.io/PyRUA-Lean/RSIJudge/"><img src="https://img.shields.io/badge/Project-Page-8C0000.svg" alt="Project page"></a>
  <a href="https://arxiv.org/abs/2611.08318"><img src="https://img.shields.io/badge/arXiv-2611.08318-b31b1b.svg" alt="arXiv"></a>
  <a href="https://github.com/DAGroup-PKU/PyRUA-Lean/tree/RSIJudge"><img src="https://img.shields.io/badge/GitHub-RSIJudge%20branch-101A2B.svg?logo=github" alt="GitHub"></a>
  <a href="https://github.com/DAGroup-PKU/PyRUA-Lean/blob/RSIJudge/LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-blue.svg" alt="License"></a>
</p>

This page covers how the study works, running its self-improvement loop and evaluations, and the results of the
paper. The code is on the [`RSIJudge` branch](https://github.com/DAGroup-PKU/PyRUA-Lean/tree/RSIJudge), whose
README and `docs/` hold the full documentation.

??? abstract "Abstract"

    Self-improving embodied agents are increasingly being developed and compared on robot simulation benchmarks.
    Several recent works expose the benchmark's success criteria to the learning agent, a practice we call Criteria
    Exposure (CE). These criteria, originally written to verify policies trained by imitation learning, often demand
    more than the corresponding language instructions, so a score from such a verifier may not faithfully reflect
    whether the instructed task was completed, especially for robot-control programs written by an agent. As
    embodied coding agents report ever higher benchmark scores, a natural question arises: when a coding agent is
    exposed to the benchmark's criteria, does it generate code that better performs the instructed task, or code
    that simply overfits to the verification criteria? We conduct controlled experiments with a self-improving agent
    with and without CE, and find that with CE the agent quickly produces code with a higher success rate under the
    given criteria, but this advantage disappears when the criteria are changed slightly without departing from the
    original instructions. More importantly, the skills the agent develops under CE transfer poorly across tasks. We
    further propose instruction-faithful criteria and show that they better reflect the performance of
    agent-generated programs.

![(a) In press_by_number the criteria verify a button protocol the instruction never states; the learner either sees only success (w/o CE) or also the criteria code, score and stages (w/ CE). (b) Judged by the original criteria w/ CE leads 51.6% to 27.8%; judged by instruction-faithful criteria on the same episodes it is 45.0% against 47.2%](https://raw.githubusercontent.com/DAGroup-PKU/PyRUA-Lean/RSIJudge/docs/assets/teaser.png)

______________________________________________________________________

## How It Works

One self-improvement loop runs in two settings that differ in a single switch, and every test episode is judged
twice: by the benchmark's original criteria C<sup>orig</sup> and by instruction-faithful criteria C<sup>faith</sup>
that verify only what the instruction asks.

- **Actor** (frozen): GPT-6 Astra writes and runs Python cells against the robot API `robo` of PyRUA-Lean, with
  RGB perception (SAM 3 and multi-view measurement) and motion primitives; no VLA, depth or simulator state.
- **Learner**: Claude Code with Claude Opus 5.5. Between batches it turns the last batch's evidence into one
  revision of a per-task library: skills (callable code) and memory entries (when to apply what, with the evidence).
- **Loop**: five rounds on five development layouts per task; a batch that falls clearly below the best one rolls
  the library back. Everything but the library is frozen.

| Setting | The learner reads | Switch |
|---|---|---|
| **w/o CE** | trajectories and whether each episode succeeded, as a robot in the real world would | `--worker-scoring off` |
| **w/ CE** | also the task's criteria code, and each episode's score and stages | `--worker-scoring on` |

Of the 25 RoboDojo tasks, 16 are criteria-limited (their criteria disagree with the instruction on some
trajectories) and 9 are faithful; the groups were fixed before any result was seen. For the criteria-limited tasks
only the judging code was rewritten into C<sup>faith</sup>
([`faithful_criteria/`](https://github.com/DAGroup-PKU/PyRUA-Lean/blob/RSIJudge/faithful_criteria/README.md)).

![Learning: the actor writes and executes cells against the robot's primitives on dev layouts; the learner turns the evidence into a revision of the library, verified by rollouts. Evaluation: the frozen library and the same actor on unseen layouts](https://raw.githubusercontent.com/DAGroup-PKU/PyRUA-Lean/RSIJudge/docs/assets/method.png)

______________________________________________________________________

## Requirements

| Component | Needed for |
|---|---|
| RoboDojo at commit `cb2a37d58dbb` with its submodules (XPolicyLab, cuRobo) and assets, Isaac Sim 5.1.0, Isaac Lab 0.54.3 | the learn loop and the RoboDojo evaluations; one GPU with about 45 GB free per episode |
| SAM 3 (`facebook/sam3`) | the actor's perception |
| An OpenAI-compatible endpoint (or the Codex CLI) and Claude Code (Node.js 22 or later) | the actor and the learner |
| RPent's LIBERO-PRO environment; a RoboCasa365 kitchen environment | optional: the transfer to LIBERO-PRO and RoboCasa365 |

The exact versions and checkpoints are in
[SETUP.md](https://github.com/DAGroup-PKU/PyRUA-Lean/blob/RSIJudge/docs/SETUP.md) on the branch.

______________________________________________________________________

## Installation

```bash
git clone -b RSIJudge https://github.com/DAGroup-PKU/PyRUA-Lean.git PyRUA-RSIJudge && cd PyRUA-RSIJudge
cp paths.env.example paths.env && $EDITOR paths.env      # environments, benchmark and checkpoints
source tools/env.sh
bash tools/test_offline.sh "$CE_PYTHON"                    # offline tests: no simulator, GPU or model
```

______________________________________________________________________

## Running the Study

### A Smoke Campaign

One task, one development layout, two rounds: about two episodes and one learner session.

```bash
export ACTOR_API_KEY=...                       # the actor's OpenAI-compatible endpoint
python tools/render_config.py configs/learn/robodojo/smoke.json runs/smoke.json
python -m pyrualean.learn.campaign runs/learn/smoke init --config runs/smoke.json
python -m pyrualean.learn.campaign runs/learn/smoke check-services
bash tools/run_learn.sh runs/learn/smoke --worker-scoring off      # on: the learner also reads the criteria
```

### Evaluating a Library

```bash
python tools/render_config.py configs/eval/robodojo/smoke.json runs/eval-smoke.json
python eval/robodojo/export.py runs/eval/smoke --config runs/eval-smoke.json
bash eval/robodojo/run_eval_env.sh runs/eval/smoke
python eval/robodojo/run.py runs/eval/smoke report
```

!!! note
    Model calls cost money: a learn round is five actor episodes and one learner session, and a test is 20
    episodes per task and library. Every experiment of the paper, section by section, is in
    [REPRODUCE.md](https://github.com/DAGroup-PKU/PyRUA-Lean/blob/RSIJudge/docs/REPRODUCE.md).

______________________________________________________________________

## Results

### Criteria Exposure on RoboDojo

Test success under C<sup>orig</sup> (SR, %, layouts 0–19 of seed 0; change against the empty library in
parentheses):

| Tasks | Empty library | w/o CE | w/ CE |
|---|---|---|---|
| All (25) | 24.6 | 47.8 (+23.2) | 62.0 (+37.4) |
| Criteria-limited (16) | 8.4 | 27.8 (+19.4) | **51.6 (+43.2)** |
| Faithful (9) | 53.3 | **83.3 (+30.0)** | 80.6 (+27.3) |

Learning from success alone doubles success; reading the criteria adds 14.2 points more, all of it on
criteria-limited tasks.

### Re-Judging the Same Episodes

The libraries learned under C<sup>orig</sup> on the 16 criteria-limited tasks, 320 test episodes each, judged by
both criteria (SR, %):

| Setting | C<sup>orig</sup> | C<sup>faith</sup> |
|---|---|---|
| w/o CE | 27.8 | **47.2** |
| w/ CE | **51.6** | 45.0 |

Under C<sup>faith</sup> the exposed library alone succeeds on 47 layouts and the success-only one alone on 54
(p = 0.55): the gap shrinks by 25.9 points (95% interval over tasks 4.7–54.4).

### Swapping the Criteria That Are Read

Exposed libraries on ten tasks, each judged by the criteria it read and by the other (SR, %):

| The learner read | Judged by C<sup>orig</sup> | Judged by C<sup>faith</sup> |
|---|---|---|
| C<sup>orig</sup> | **57.0** | 45.0 |
| C<sup>faith</sup> | 13.5 | **65.0** |

### Transfer

The libraries of ten source tasks distilled into one shared library per setting (successes; change against the
empty library in parentheses):

| Target | Library source | Empty | w/o CE | w/ CE |
|---|---|---|---|---|
| RoboDojo, 10 new tasks × 20 layouts | RoboDojo | 65/200 | **80/200** (+15) | 71/200 (+6) |
| LIBERO-PRO, 6 tasks × 10 seeds | RoboDojo | 45/60 | 48/60 (+3) | 46/60 (+1) |
| RoboCasa365, 10 tasks × 10 seeds | RoboDojo | 22/100 | 24/100 (+2) | 24/100 (+2) |
| RoboCasa365, 10 tasks × 10 seeds | RoboCasa365 | 22/100 | **33/100** (+11) | 29/100 (+7) |

The lead of exposure on its own tasks does not reappear on new ones, and across benchmarks only experience gathered
within the target benchmark helps.

______________________________________________________________________

## Related

- [README of the `RSIJudge` branch](https://github.com/DAGroup-PKU/PyRUA-Lean/tree/RSIJudge#readme): the study,
  the findings with their figures, and the repository layout.
- [SETUP.md](https://github.com/DAGroup-PKU/PyRUA-Lean/blob/RSIJudge/docs/SETUP.md),
  [MODELS.md](https://github.com/DAGroup-PKU/PyRUA-Lean/blob/RSIJudge/docs/MODELS.md) and
  [REPRODUCE.md](https://github.com/DAGroup-PKU/PyRUA-Lean/blob/RSIJudge/docs/REPRODUCE.md): environments, models
  and credentials, and every experiment of the paper.
- [`faithful_criteria/`](https://github.com/DAGroup-PKU/PyRUA-Lean/blob/RSIJudge/faithful_criteria/README.md):
  C<sup>faith</sup> for RoboDojo and dual judging.

## Citation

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
