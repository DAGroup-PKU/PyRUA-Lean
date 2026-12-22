# PyRUA_Lean

**Contributor:** PKU DAGroup | **Model:** PyRUA-Coder 1.0 | **Code:** https://github.com/DAGroup-PKU/PyRUA-Lean/tree/Coder

`PyRUA_Lean` is the XPolicyLab policy that RoboDojo's own evaluation client talks to when it
evaluates PyRUA-Coder 1.0. The model writes Python against the `robo` API, one cell at a time,
while the episode runs; each motion call becomes native joint actions. The model itself is served
elsewhere, behind an OpenAI-compatible endpoint (`serve/` of the repository); the policy process
loads only SAM3, the segmentation model behind `robo.locate` and `robo.segment`. The policy is
evaluation-only and supports `bench_name=RoboDojo`, `env_cfg_type=arx_x5`, `action_type=joint`.

Shared conventions (argument meanings, checkpoint naming, split-machine deployment,
`EVAL_ENV_TYPE`) are documented in the [XPolicyLab README](../../README.md).

## Installation

The policy environment needs a CUDA build of `torch` and the `torchvision` built for it first;
`install.sh` installs neither and keeps both as they are.

```bash
cd XPolicyLab/policy/PyRUA_Lean     # this directory, linked or copied into XPolicyLab/policy
bash install.sh                     # XPolicyLab's policy server, PyRUA-Lean, the sam3 package
bash download_assets.sh             # SAM3's checkpoint (3.4 GB) into ./checkpoints/sam3.pt
```

`install.sh` installs PyRUA-Lean from the checkout this directory is linked from, or from the
`Coder` branch of the public repository when the directory was copied; a PyRUA-Lean checkout or a
pip requirement as its argument installs that instead. `download_assets.sh modelscope` fetches the
checkpoint from the ModelScope mirror; `SAM3_CHECKPOINT_PATH` names a checkpoint kept elsewhere.
The simulator's environment needs RoboDojo's own installation and PyYAML. `install/coder/robodojo.sh` of
the repository builds both environments and links this directory into RoboDojo's XPolicyLab.

## Evaluation

The model is served through the [PyRUA-Coder API](https://pyrua-coder-api.pku-dagroup.com/)
(sign in with GitHub to create a key):

```bash
export PYRUALEAN_BASE_URL=https://pyrua-coder-api.pku-dagroup.com/v1   # the PyRUA-Coder API
export PYRUALEAN_MODEL=PyRUA-Coder-1.0                                  # its name there
export PYRUALEAN_API_KEY_ENV=PYRUA_CODER_API_KEY                        # the variable holding the key
export PYRUA_CODER_API_KEY=<your key>

# From the root of the RoboDojo checkout: one task, the first five layouts of layout set 2
bash scripts/robodojo.sh eval --policy-dir XPolicyLab/policy/PyRUA_Lean --task stack_blocks \
    --ckpt pyrua-coder-1.0 --policy-env <policy env> --eval-env <simulator env> \
    --env-cfg arx_x5 --action-type joint --seed 2 --policy-gpu 0 --env-gpu 0 --eval-num 5

# Offline wiring check (no simulator, no model call)
EVAL_ENV_TYPE=debug bash XPolicyLab/policy/PyRUA_Lean/eval.sh RoboDojo stack_bowls \
    pyrua-coder-1.0 arx_x5 joint 0 0 0 <policy env> <simulator env>
```

The paper's protocol (54 tasks, layouts 0-4 of layout set 2, 270 episodes) is run by
`pyrualean coder eval --bench robodojo` of the repository, one layout per RoboDojo run, several runs at a
time; `eval/summarize.py` reports the success rate and compares it with the paper's run episode
by episode.

`action_type` must be `joint`: the program's grasp points are solved to joint targets by
PyRUA-Lean's own kinematics. `ckpt_name` only names the results. One conversation drives one
environment (`eval_batch: false`). The policy GPU holds SAM3 (about 8 GB). Each episode's record
is written under `result_dir`: the prompt, every request and reply (`messages.json`), every cell
the model wrote (`workspace/cell_*.py`), every call of `robo` (`calls.jsonl`) and `result.json`.

`EVAL_ENV_TYPE=debug` holds the robot where the debug client's observation has it: the loop, the
action keys and their dimensions are exercised, and no episode is started.

## Configuration

`deploy.yml` holds the settings of the paper's evaluation. Keys beyond the shared set:

| Key | Role |
| --- | --- |
| `observation` | `rgbd`: the client sends the depth image and the camera matrices as well (below); `rgb`: RoboDojo's default observation |
| `robot` | `robodojo_xpl`: the robot the programs are written against (PyRUA-Lean's `robots.py`) |
| `runtime`, `model` | `openai` (a chat-completions endpoint) and the model's name there (`PYRUALEAN_MODEL` wins) |
| `max_turns` | `python` calls an episode (100) |
| `budget_s` | an episode's wall-clock limit, set far above an episode's length (43200 s) so that the speed of the card serving the model decides no episode: the client does not step the simulator while the policy answers "wait" |
| `openai_options` | sent with every request: thinking off, temperature 0.6, top-p 0.95, top-k 20, 8192 tokens a reply; and the episode's limits on replies (120) and on replies without a tool call (`nudges`, 20) |
| `poll_s` | the longest the policy server holds one `get_action` before answering "wait" |
| `wrap_up_s` | the longest the verdict's acknowledgement waits for the episode's record to be written |
| `result_dir` | where each episode's record is written, relative to this directory |
| `episode_end` | `finish`: the episode ends when the program calls `finish` or a budget runs out (below) |

Environment variables: `PYRUALEAN_BASE_URL`, `PYRUALEAN_MODEL` (above); `PYRUALEAN_API_KEY_ENV`
names the variable that holds the endpoint's key, if it needs one; `SAM3_CHECKPOINT_PATH` (default
`./checkpoints/sam3.pt`); `PYRUALEAN_RESULT_DIR` overrides `result_dir`; `PYRUALEAN_EPISODE_END`
overrides `episode_end`.

### Observation

With `observation: rgbd`, `setup_eval_env_client.sh` starts RoboDojo's client from a root of its
own (`client_root.py`): RoboDojo's code and configuration copied (a few megabytes), the depth image
and each camera's intrinsic and extrinsic matrices switched on in the copy of
`env_cfg/<env_cfg_type>.yml`, `Assets` and `eval_result` linked back. Nothing in the RoboDojo
checkout is edited, and results land in its `eval_result/` as always. This is the configuration of
the paper's results: the harness locates objects from SAM3's masks and the depth image, in the
robot's frame through the camera matrices. Note that RoboDojo's leaderboard (Agentic track) does
not accept ground-truth depth.

The policy reads what the client sends and nothing else: the camera images, the joint and
end-effector state, the instruction, and the episode's step count and limit (below). It reads no
object pose, no layout file, no success signal and no simulator handle: the policy server is a
separate process that sees only what the protocol carries.

## Notes

- **What the model is told.** One prompt for every task: the contract of the `python` tool, the
  API reference of `robo` and a task card (the instruction and the embodiment: two ARX-X5 arms,
  their grippers, the three cameras). The card holds no task recipe; it does state how RoboDojo
  judges an episode where the instruction does not spell it out (for most tasks, both arms back
  where they started; how strictly the final scene is checked), read from RoboDojo's task code.
- **`deploy.py` differs from `demo_policy`'s in three places**, each because the policy is a
  program a model writes while the episode runs: `get_action` is asked again while it answers
  "wait" (a model thinks for seconds to minutes; no request is held longer than `poll_s`); an empty
  answer means the program has finished, and RoboDojo judges the scene; every observation carries
  the episode's step count and limit (`additional_info["pyrualean"]`), which the program budgets
  its motions by, and the verdict is reported back through the protocol's `trial_end` once the
  episode is over (it is recorded; the model never sees it).
- **`episode_end: finish`.** RoboDojo still judges the task after every action, but a task that
  holds no longer ends the episode: the first action after which it held is recorded
  (`first_solved_step`), and the episode runs until the program calls `finish` or a budget runs
  out, when RoboDojo judges it with its own checks. A check that fails the episode (an object the
  task forbids to lift) still ends it at once. RoboDojo's code is not changed: the deferral is one
  wrapper around the reward manager's `get_reward` for the length of the episode. Without the key
  or the variable the episode ends the way RoboDojo's own protocol ends it.
