# PyRUA_Lean_RoboTwin

**Contributor:** PKU DAGroup | **Model:** PyRUA-Coder 1.0 | **Code:** https://github.com/DAGroup-PKU/PyRUA-Lean/tree/Coder

`PyRUA_Lean_RoboTwin` connects PyRUA-Coder 1.0 to RoboTwin 2.0's own evaluation client
(`scripts/eval_policy_xpolicylab.py`, the one RoboTwin evaluates every XPolicyLab policy with). It
is what is behind the robot `robotwin_xpl` of PyRUA-Lean: the dual-arm station of RoboTwin
(`aloha-agilex`) under the same `robo` API as every other station, the scene in the harness's
canonical frame. RoboTwin is an unseen benchmark for the model: nothing of it was trained on.

## How it runs

`pyrualean coder play --robot robotwin_xpl` (and `pyrualean coder eval --bench robotwin`, which runs it
for every cell of the protocol) does everything in one command:

1. the host (`pyrualean.coder.hosts.xpolicylab_robotwin`) starts XPolicyLab's policy server in its own
   process, with `model.py` of this directory as the policy;
2. it starts RoboTwin's client through `robotwin_client.py` of this directory, with RoboTwin's
   interpreter (`ROBOTWIN_CLIENT_PYTHON`), for one task and one scene seed;
3. the client sends observations and asks for actions; the model writes Python against `robo`, and
   each motion call becomes joint targets.

```bash
source <dir>/pyrua-robotwin.env          # written by install/coder/robotwin.sh
pyrualean coder play --robot robotwin_xpl --suite demo_randomized --task adjust_bottle \
    --seed 100000 --out runs/demo --base-url https://pyrua-coder-api.pku-dagroup.com/v1 \
    --api-key-env PYRUA_CODER_API_KEY --sam3-endpoint 127.0.0.1:8455 --cuda-device 0
```

`--cuda-device` is the GPU RoboTwin's client runs on, numbered as `nvidia-smi` numbers it: the host
hands it to the client as `CUDA_VISIBLE_DEVICES`. The host itself needs no GPU (SAM3 is a service).

The paper's numbers were produced this way. `eval.sh` and the two `setup_eval_*.sh` scripts are
XPolicyLab's standard entry for a policy directory linked into `XPolicyLab/policy/` of the RoboTwin
checkout; `deploy.yml` holds the evaluation's settings for that entry.

## What `robotwin_client.py` adds

It runs RoboTwin's script unchanged (its seeds and expert check, its instructions, its step limits,
its success predicate, its result files), with wrappers around a few of its functions:

- every observation also carries the episode's step count and limit, the task and the seed, and the
  measured joint positions of both arms and of the finger joints (RoboTwin's own `state` holds the
  commanded ones, so a gripper closed on an object and one closed on nothing read the same there);
- `get_action` is asked again while the policy server answers "wait" (a model thinks for seconds to
  minutes between two actions; no simulator step is spent meanwhile), and an empty answer means the
  program has finished: RoboTwin's loop ends the episode and reports its verdict;
- the depth image is switched on and the cameras are `Large_D435` (the stock 37 degree field of view
  at 640 x 480) after RoboTwin reads the task configuration; the file itself is not changed;
- with `PYRUALEAN_ROBOTWIN_START_SEED` (set by the host) the run evaluates that one scene seed;
- the instruction is generated as in a run of 100 episodes (RoboTwin's default), whatever the
  number of episodes of this run (`PYRUALEAN_ROBOTWIN_INSTRUCTION_COUNT`).

Under `episode_end: finish` RoboTwin still checks its predicate after every simulator step, but a
predicate that holds no longer ends the episode: the first step after which it held is recorded
(`first_solved_step`), and the episode runs until the program calls `finish` or the step limit is
reached.

RoboTwin's client skips a scene seed its scripted expert cannot solve. The protocol of the paper
(`src/pyrualean/coder/evaluation/protocols/robotwin.tsv`) leaves out the five such seeds among its 250 cells.

## Environment

| Variable | Role |
| --- | --- |
| `ROBOTWIN_SOURCE_ROOT` | the RoboTwin checkout (the commit of `install/coder/robotwin.sh`) |
| `ROBOTWIN_CLIENT_PYTHON` | the interpreter of RoboTwin's environment |
| `ROBOTWIN_RT_DENOISER` | the ray-tracing denoiser; RoboTwin asks for OIDN, which on some GPUs cannot create a device and returns grainy frames without an error: `optix` was used for the paper's numbers |
| `PYRUALEAN_SAM3_ENDPOINT` | the SAM3 service (`pyrualean coder sam3`) |

The repository must be installed in editable mode (`pip install -e`, as `install/coder/robotwin.sh`
does) or run from its checkout: the host finds `robotwin_client.py` beside the package.
