"""The evaluation loop of the PyRUA_Lean adapter.

The policy is a program a language model writes while the episode runs: between two actions it
may think for minutes, and it decides itself when it has finished.  The loop is demo_policy's
with three differences, each because of that:

* ``get_action`` is asked again while it answers "wait" (the policy server never holds one
  request longer than a few seconds, so the client's request timeout stays what it is);
* an empty answer means the program has finished: the episode ends there and RoboDojo judges
  the scene as it stands;
* every observation carries the episode's step count and limit, which the program needs to
  budget its motions, and whether this client's pictures run an observation behind its state
  (``additional_info["pyrualean"]``); the benchmark's verdict is reported to the policy
  server once the episode is over (the protocol's ``trial_end``).

Nothing else is read from the environment: the observation is the one RoboDojo's client
builds, the actions are joint targets.

``episode_end: finish`` in the adapter's ``deploy.yml`` (beside this file; ``model.py`` reads the same
key), or ``PYRUALEAN_EPISODE_END=finish`` in the client's environment, which wins (PyRUA-Lean's host sets
it for the client it starts), runs the episode under the ``finish`` protocol (``pyrualean.episode_end``): RoboDojo
still judges the task after every action, but a task that holds no longer ends the episode; the
first action after which it held is noted (``first_solved_step``), and the episode runs until the
program has finished or the budget is spent, when RoboDojo judges it with its own checks, as it
stands then (:func:`_judge_as_it_stands`).  A check that fails the episode (an object the task
forbids to lift) still ends it at once, as before.  When RoboDojo ends an episode before the program
has finished (that failure, or the budget spent), the program is shown the last observation, which
says the episode is over, and the verdict waits until the agent's last reply (to call ``finish``) is
done (:func:`_wrap_up`), so that it is recorded before the run can end.  The deferral is one
wrapper around the reward manager's ``get_reward`` for the length of the episode; RoboDojo's code
is not changed.  The
verdict the policy side is sent (``trial_end``) also carries RoboDojo's own score of the episode
(``score``, :func:`_episode_score`, what ``_result.json`` records next), because under this protocol
the partial score too counts only with ``finish("success")``, which only the policy side knows.
Without the variable or the key the protocol is RoboDojo's own (``evaluator``).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

#: The variable that selects the protocol, and its values (``pyrualean.episode_end``).
EPISODE_END_VAR = "PYRUALEAN_EPISODE_END"
EPISODE_ENDS = ("evaluator", "finish")
#: RoboDojo's own threshold for a reward that means "solved" (``is_episode_end``).
SOLVED_REWARD = 1 - 1e-3


def _configured() -> str | None:
    """``episode_end`` of the adapter's ``deploy.yml`` (None: not there, or not readable here)."""

    try:
        import yaml

        cfg = yaml.safe_load(Path(__file__).with_name("deploy.yml").read_text(encoding="utf-8")) or {}
        value = cfg.get("episode_end") if isinstance(cfg, dict) else None
    except Exception:  # noqa: BLE001 - no file, no yaml: the policy side refuses a mismatch
        return None
    return str(value).strip() if value else None


def episode_end() -> str:
    """The protocol this client runs: ``PYRUALEAN_EPISODE_END``, else ``deploy.yml``'s ``episode_end``,
    else ``evaluator``."""

    value = (os.environ.get(EPISODE_END_VAR) or "").strip() or _configured() or "evaluator"
    if value not in EPISODE_ENDS:
        raise ValueError(f"{EPISODE_END_VAR} / episode_end must be one of {EPISODE_ENDS}, got {value!r}")
    return value


def _pictures_behind() -> int:
    """How many observations the client's pictures run behind its state.

    RoboDojo's client used to hand out the frame rendered before the current physics state:
    an observation's pictures showed the robot one observation earlier than its state did
    (RoboDojo issue 38).  Since ``env/camera_manager/capture/render_sync.py`` (commit 6e3190f)
    it renders the current state before it captures.  The policy pairs a picture with the
    state it shows, so it has to know which client this is.
    """

    try:
        from env.camera_manager.capture import render_sync  # noqa: F401 - RoboDojo's own
    except Exception:  # noqa: BLE001 - an older client, or not a RoboDojo client at all
        return 1
    return 0


def _status(
    task_env: Any, env_idx: int = 0, note: dict[str, Any] | None = None, over: bool = False
) -> dict[str, Any]:
    info: dict[str, Any] = {"pictures_behind": _pictures_behind()}
    if note is not None:  # the finish protocol: say so, and when the task first held
        info["episode_end"] = "finish"
        info["first_solved_step"] = note.get("first_solved_step")
    if over:  # the finish protocol: RoboDojo has ended the episode, no action is taken any more
        info["over"] = True
    # RoboDojo's environment counts per environment; XPolicyLab's debug environment has one
    # counter and its own names
    taken = getattr(task_env, "take_action_cnt", None)
    try:
        info["step"] = int(taken[env_idx])
    except (TypeError, IndexError, ValueError):
        if isinstance(getattr(task_env, "episode_step", None), int):
            info["step"] = task_env.episode_step
    for name in ("step_lim", "episode_step_limit"):
        try:
            info["step_limit"] = int(getattr(task_env, name))
            break
        except (TypeError, ValueError, AttributeError):
            continue
    for name in ("task_name", "eval_seed"):
        value = getattr(task_env, name, None)
        if value is not None:
            info[name] = value
    seeds = getattr(task_env, "env_seeds", None)
    try:
        info["layout"] = int(seeds[env_idx])
    except (TypeError, IndexError, ValueError):
        pass
    return info


def _waiting(actions: Any) -> bool:
    return (
        isinstance(actions, (list, tuple))
        and len(actions) == 1
        and isinstance(actions[0], dict)
        and actions[0].get("pyrualean") == "wait"
    )


class _Deferred:
    """The ``finish`` protocol's wrapper around RoboDojo's ``reward_manager.get_reward``.

    ``is_episode_end`` ends an episode whose reward is full, at once.  While the episode runs this
    reports a full reward as none (the task's checks run as they always do, and a failed check
    still fails the episode), noting the action count when it was first full.  It reports the
    reward as it is once the native-action budget is spent and once ``judging`` is set (the
    program has finished): RoboDojo then judges the scene with its own rule.  The scores RoboDojo
    keeps (``get_score``, from inside ``get_reward``) are its own throughout.
    """

    def __init__(self, task_env: Any) -> None:
        self.task_env = task_env
        self.manager = task_env.reward_manager
        self.get_reward = self.manager.get_reward
        self.note: dict[str, Any] = {"first_solved_step": None}
        self.judging = False

    def __call__(self, final_check: bool = True) -> list[float]:
        rewards = list(self.get_reward(final_check=final_check))
        counts = self.task_env.take_action_cnt
        for env_idx, reward in enumerate(rewards):
            if reward <= SOLVED_REWARD:
                continue
            if self.note["first_solved_step"] is None:
                self.note["first_solved_step"] = int(counts[env_idx])
            if not self.judging and int(counts[env_idx]) < int(self.task_env.step_lim):
                rewards[env_idx] = 0.0
        return rewards

    def install(self) -> "_Deferred":
        self.manager.get_reward = self
        return self

    def remove(self) -> None:
        if self.manager.__dict__.get("get_reward") is self:
            del self.manager.get_reward  # the class's method again


def _defer(task_env: Any) -> _Deferred | None:
    """The ``finish`` protocol's deferral on ``task_env`` (None: the evaluator protocol, or an
    environment with no reward manager to defer, the debug one)."""

    if episode_end() != "finish" or not hasattr(getattr(task_env, "reward_manager", None), "get_reward"):
        return None
    return _Deferred(task_env).install()


def _judge_as_it_stands(task_env: Any, deferred: _Deferred | None = None) -> None:
    """End an episode the program has finished: RoboDojo runs its final checks now.

    Under the ``finish`` protocol (``deferred``) RoboDojo first judges the scene as it stands, a
    full reward ending the episode as solved; only a scene it does not judge solved is ended as
    before (marked failed, so that ``is_episode_end`` ends it).
    """

    if deferred is not None:
        deferred.judging = True
    if task_env.is_episode_end() or not hasattr(task_env, "success"):
        return  # over already (solved now, under the finish protocol), or the debug environment
    running = (
        task_env.get_running_env_idx_list()
        if hasattr(task_env, "get_running_env_idx_list")
        else [0]
    )
    for env_idx in running:
        task_env.success[env_idx] = False
    task_env.is_episode_end()


def _episode_score(task_env: Any, env_idx: int = 0) -> float | None:
    """RoboDojo's own score of the episode, as its ``run_eval`` records it once the episode is over
    (``_result.json`` ``details[...]["score"]``, 0-1): 1.0 for a success, else the task's process
    score (``reward_manager.get_score()``, a percentage, kept by ``get_reward``) when the task keeps
    one, else 0.0.  None: not readable here (the debug environment).  ``get_score`` reads only."""

    try:
        if bool(task_env.success[env_idx]):
            return 1.0
        if not hasattr(task_env, "get_score"):
            return 0.0
        return float(task_env.reward_manager.get_score()[env_idx]) / 100.0
    except Exception:  # noqa: BLE001 - a score that cannot be read is not a verdict
        return None


def _wrap_up(task_env: Any, model_client: Any, note: dict[str, Any] | None) -> None:
    """The ``finish`` protocol, an episode RoboDojo ended before the program had finished (the
    native-action budget is spent, or a check failed it): show the program the last observation,
    whose status says the episode is over (``over``), and wait until it has finished (``get_action``
    answers nothing).  The agent takes its last reply here, to call ``finish``, while this client
    waits: the verdict follows it.  Sent after the verdict instead (the evaluator protocol's order),
    that reply would race the end of the run: after its last trial the client exits and the script
    that started the policy server stops it at once, ``wrap_up_s`` after the verdict at the latest
    (``model.py``), so a reply that took longer would never be recorded.  An action that still
    comes is not taken (RoboDojo takes none after the end); the same observation answers it."""

    obs = task_env.get_obs()
    info = dict(obs.get("additional_info") or {})
    info["pyrualean"] = _status(task_env, note=note, over=True)
    obs["additional_info"] = info
    while True:
        model_client.call(func_name="update_obs", obs=obs)
        actions = model_client.call(func_name="get_action")
        while _waiting(actions):
            actions = model_client.call(func_name="get_action")
        if not actions:
            return  # the program has finished


def _capture_requested(actions: Any) -> bool:
    return (
        isinstance(actions, (list, tuple))
        and len(actions) == 1
        and isinstance(actions[0], dict)
        and actions[0].get("pyrualean") == "capture_obs"
    )


def _split_state_only(actions: Any) -> tuple[list[dict[str, Any]], bool]:
    """Strip an optional trailing ``{"pyrualean": "state_only"}`` marker from an action chunk."""
    if (
        isinstance(actions, (list, tuple))
        and actions
        and isinstance(actions[-1], dict)
        and actions[-1].get("pyrualean") == "state_only"
    ):
        return list(actions[:-1]), True
    return list(actions or []), False


def _fast_state_obs(task_env: Any, note: dict[str, Any] | None = None) -> dict[str, Any] | None:
    """Read only joint/gripper state without triggering RTX camera render_for_capture (~0.2 ms).

    Mirrors ``ObservationManager.get_obs`` robot_manager state collection exactly. Returns ``None``
    if the environment does not expose RoboDojo's ``obs_manager.robot_manager`` (e.g. debug env),
    in which case the caller falls back cleanly to ``task_env.get_obs()``.
    """
    om = getattr(task_env, "obs_manager", None)
    rm = getattr(om, "robot_manager", None)
    if om is None or rm is None:
        return None
    try:
        from copy import deepcopy

        env_idx = 0
        state: dict[str, Any] = {}
        robot_cfg = getattr(om, "robot_cfg", None) or {}
        if robot_cfg.get("joint_states", True):
            for robot in rm.robot_list:
                if getattr(robot, "type", None) != "target":
                    continue
                if getattr(robot, "robot_type", None) == "arm":
                    joints = rm.get_joint(robot=robot, env_idx_list=[env_idx])
                    state[f"{robot.arm_name}_joint_state"] = deepcopy(joints[env_idx])
        if robot_cfg.get("world_ee_state", False):
            for robot in rm.robot_list:
                if getattr(robot, "type", None) != "target":
                    continue
                endpose = rm.get_real_endpose(robot=robot, env_idx_list=[env_idx])
                if rm.target_arm_nums == 1:
                    state["ee_pose"] = deepcopy(endpose[env_idx])
                else:
                    name = robot.arm_name.split("_")[0]
                    state[f"{name}_ee_pose"] = deepcopy(endpose[env_idx])
        if hasattr(rm, "control_manager") and rm.control_manager.prev_control:
            for key, data in rm.control_manager.prev_control[env_idx].items():
                position = data["position"]
                if key.endswith("ee_joint_state"):
                    end_effector_name = rm.restore_name(deepcopy(key))
                    robot = rm.get_robot_by_gripper_name(end_effector_name)
                    if robot.ee_type == "gripper":
                        val = position[0]
                        if robot.gripper_move["sign"] == 1:
                            val = (val - robot.gripper_scale[0]) / (
                                robot.gripper_scale[1] - robot.gripper_scale[0]
                            )
                        else:
                            val = (robot.gripper_scale[1] - val) / (
                                robot.gripper_scale[1] - robot.gripper_scale[0]
                            )
                        if robot_cfg.get("joint_states", True):
                            state[key] = [val]
                    elif robot_cfg.get("joint_states", True):
                        state[key] = deepcopy(position)
                elif robot_cfg.get("joint_states", True) and key not in state:
                    state[key] = deepcopy(position)
        if not state:
            return None
        status = _status(task_env, note=note)
        instr_list = getattr(om, "instruction", None)
        instruction = instr_list[env_idx] if instr_list else ""
        return {
            "vision": {},
            "state": state,
            "action": {},
            "data_format_version": "v1.0",
            "instruction": instruction,
            "additional_info": {
                "frequency": getattr(om, "collect_freq", 20),
                "pyrualean": status,
                "pyrualean_lazy_vision": True,
                "pyrualean_vision_skipped": True,
            },
            "env_idx": env_idx,
        }
    except Exception:  # noqa: BLE001 - safe fallback to full get_obs
        return None


def eval_one_episode(TASK_ENV: Any, model_client: Any) -> None:
    deferred = _defer(TASK_ENV)
    note = deferred.note if deferred is not None else None
    model_client.call(func_name="reset")
    finished = False
    want_state_only = False
    try:
        while not TASK_ENV.is_episode_end():
            obs = _fast_state_obs(TASK_ENV, note=note) if want_state_only else None
            if obs is None:
                obs = TASK_ENV.get_obs()
                info = dict(obs.get("additional_info") or {})
                info["pyrualean"] = _status(TASK_ENV, note=note)
                info["pyrualean_lazy_vision"] = True
                obs["additional_info"] = info
            model_client.call(func_name="update_obs", obs=obs)
            actions = model_client.call(func_name="get_action")
            while _waiting(actions):
                actions = model_client.call(func_name="get_action")
            if not actions:
                finished = True
                break  # the program has finished
            if _capture_requested(actions):
                # On-demand full RTX vision capture at current physics state (0 actions stepped)
                want_state_only = False
                continue
            real_actions, want_state_only = _split_state_only(actions)
            for action in real_actions:
                TASK_ENV.take_action(action)
                if TASK_ENV.is_episode_end():
                    want_state_only = False
                    break
        if deferred is not None and not finished:
            _wrap_up(TASK_ENV, model_client, note)
    finally:
        try:
            _judge_as_it_stands(TASK_ENV, deferred)
            verdict = dict(_status(TASK_ENV, note=note))
            try:
                verdict["success"] = bool(TASK_ENV.success[0])
            except (TypeError, IndexError, AttributeError):
                verdict["success"] = False
            if deferred is not None:
                # the finish protocol: the partial score too counts only with finish("success"), which
                # the policy side knows; it is told RoboDojo's own score of the scene the episode left
                verdict["score"] = _episode_score(TASK_ENV)
        finally:
            if deferred is not None:
                deferred.remove()  # RoboDojo scores the episode from what get_reward left (run_eval)
        try:
            model_client.call(func_name="trial_end", obs=verdict)
        except Exception as exc:  # noqa: BLE001 - the trial stands whether or not it was heard
            print(f"[PyRUA_Lean] the verdict did not reach the policy server: {exc}", flush=True)


def eval_one_episode_batch(TASK_ENV: Any, model_client: Any) -> None:
    num_envs = int(getattr(TASK_ENV, "num_envs", 1) or 1)
    if num_envs > 1:
        raise RuntimeError(
            f"RoboDojo started {num_envs} environments; PyRUA_Lean drives one conversation per "
            "environment.  Keep eval_batch: false in deploy.yml."
        )
    eval_one_episode(TASK_ENV, model_client)
