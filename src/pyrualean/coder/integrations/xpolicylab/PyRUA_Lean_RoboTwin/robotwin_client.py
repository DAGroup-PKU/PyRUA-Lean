#!/usr/bin/env python
"""RoboTwin's evaluation client, run for the PyRUA_Lean_RoboTwin adapter.

RoboTwin evaluates every policy with one script, ``scripts/eval_policy_xpolicylab.py``, whose
loop is: send an observation, ask for an action chunk, take the actions, until the task's
success predicate holds or the task's step limit is reached.  RoboDojo's client leaves that
loop to a per-policy ``deploy.py``; RoboTwin's has it inline.  The policy of this adapter is a
program a language model writes while the episode runs: it thinks for minutes between two
actions, it decides itself when it has finished, and its tools read what a real gripper
reports.  This file runs RoboTwin's script unchanged (its ``main``, its seeds and expert
check, its instructions, its step limits, its success predicate, its result files) with what
that loop lacks, each a wrapper around one function of the script:

* ``robotwin_obs_to_xpolicylab``: every observation also carries, under
  ``additional_info["pyrualean"]``, the episode's step count and limit (the program budgets
  its motions with them), the task, its configuration and the seed, and the MEASURED joint
  positions of both
  arms and of the four finger joints.  RoboTwin's own ``state`` holds what the joints are
  commanded, so a gripper closed on an object and one closed on nothing read the same there.
* ``build_policy_client``: ``get_action`` is asked again while the policy server answers
  "wait" (the server never holds one request longer than a few seconds, so the client's
  request timeout stays what it is and thinking costs no simulator step); an empty answer
  means the program has finished: the step budget is marked spent, RoboTwin's loop ends the
  episode there and reports the verdict it has.
* ``load_task_args``: two switches of RoboTwin's task configuration are set after the
  configuration file is read (the file is not changed): ``data_type.depth`` on and the
  camera type ``Large_D435`` (the stock 37 degree field of view at 640 x 480).
  ``PYRUALEAN_ROBOTWIN_DEPTH=0`` / ``PYRUALEAN_ROBOTWIN_CAMERAS=`` leave them as configured.
* ``build_instruction``: with ``PYRUALEAN_ROBOTWIN_INSTRUCTION_COUNT=<n>`` the instruction is
  generated as in a run of ``<n>`` episodes (RoboTwin passes ``test_num`` to its instruction
  generator; 100 is its default run), whatever ``--test_num`` this run has.
* ``eval_remote_policy`` / ``prepare_policy_case`` / ``class_decorator``: with
  ``PYRUALEAN_ROBOTWIN_START_SEED=<s>`` the run starts at scene seed ``s`` instead of
  ``100000 * (1 + seed)`` and evaluates that seed and no other: one cell, chosen elsewhere (the
  cells of an earlier evaluation).  RoboTwin's client skips a seed its scripted expert cannot
  solve; here the expert still runs (its result names the objects of the instruction), its
  verdict is reported as ``expert_ok`` and the seed is evaluated anyway.  A seed whose scene
  RoboTwin finds unstable cannot be evaluated: the client would go on to the next seed, and
  this run stops instead (exit status 3).

``episode_end: finish`` in the adapter's ``deploy.yml`` (beside this file; ``model.py`` reads the
same
key), or ``PYRUALEAN_EPISODE_END=finish``, which wins (PyRUA-Lean's host sets it for the client it
starts), runs the episode under the ``finish`` protocol (``pyrualean.coder.episode_end``):
RoboTwin still checks
its predicate after every simulator step, but a predicate that holds no longer ends the episode
(``defer_success``: during ``take_action`` the check notes the first action after which it held,
``first_solved_step``, and answers False).  The episode runs until the program has finished or the
step limit is reached; then the predicate is asked once more, on the scene as it stands, and
RoboTwin's loop reports that verdict as its own (``eval_success``).  Every observation's status
and the ``trial_end`` verdict say ``episode_end`` and ``first_solved_step``.  Without the variable
(``evaluator``, RoboTwin's own protocol) nothing here differs from what it was.

Under ``finish`` the status of a task whose check depends on something its instruction does not say
also carries it, under ``task_facts`` (:data:`TASK_FACTS`): open_laptop's ``arm_tag``, the one arm
whose
grasp point the check measures (set by the laptop's orientation; its instructions often do not
name the
arm).  PyRUA-Lean's card states it (``pyrualean.coder.robotwin_judging``); RoboTwin's own
evaluation does not
tell a policy.  Every other task's status is as it was.

``ROBOTWIN_RT_DENOISER=<name>`` replaces the ray-tracing denoiser RoboTwin asks for (it asks
for OIDN, which cannot create a device on some GPUs and then returns grainy frames without
an error; ``optix`` works there).  Nothing here imports PyRUA-Lean: the simulator's
environment needs nothing beyond what RoboTwin's own client needs.

Usage: the arguments of ``scripts/eval_policy.sh`` (``setup_eval_env_client.sh`` passes them).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

STATUS_KEY = "pyrualean"
ARMS = ("left", "right")
#: The variable that selects the protocol, and its values (``pyrualean.coder.episode_end``).
EPISODE_END_VAR = "PYRUALEAN_EPISODE_END"
EPISODE_ENDS = ("evaluator", "finish")
#: What the wrappers have seen of the episode in flight.
_SEEN: dict[str, Any] = {}
#: The attributes of a task's environment its check reads that its instruction may not say, sent
#: under
#: ``finish`` in the status's ``task_facts`` (open_laptop counts only ``arm_tag``'s arm).
TASK_FACTS: dict[str, tuple[str, ...]] = {"open_laptop": ("arm_tag",)}


def _flag(name: str, default: str) -> str:
    return os.environ.get(name, default).strip()


def _configured() -> str | None:
    """``episode_end`` of the adapter's ``deploy.yml`` (None: not there, or not readable here)."""

    try:
        import yaml

        cfg = (
            yaml.safe_load(Path(__file__).with_name("deploy.yml").read_text(encoding="utf-8")) or {}
        )
        value = cfg.get("episode_end") if isinstance(cfg, dict) else None
    except Exception:  # noqa: BLE001 - no file, no yaml: the policy side refuses a mismatch
        return None
    return str(value).strip() if value else None


def episode_end() -> str:
    """The protocol this client runs: ``PYRUALEAN_EPISODE_END``, else ``deploy.yml``'s
    ``episode_end``,
    else ``evaluator``."""

    value = _flag(EPISODE_END_VAR, "") or _configured() or "evaluator"
    if value not in EPISODE_ENDS:
        raise SystemExit(
            f"[PyRUA_Lean_RoboTwin] {EPISODE_END_VAR} / episode_end "
            f"must be one of {EPISODE_ENDS}, got {value!r}"
        )
    return value


def _record() -> dict[str, Any]:
    """What the ``finish`` protocol adds to a status and to the verdict."""

    return {"episode_end": "finish", "first_solved_step": _SEEN.get("first_solved_step")}


def root_dir(argv: list[str]) -> Path:
    for index, arg in enumerate(argv):
        if arg == "--root_dir" and index + 1 < len(argv):
            return Path(argv[index + 1]).resolve()
        if arg.startswith("--root_dir="):
            return Path(arg.split("=", 1)[1]).resolve()
    return Path.cwd().resolve()


def is_wait(actions: Any) -> bool:
    return (
        isinstance(actions, (list, tuple))
        and len(actions) == 1
        and isinstance(actions[0], dict)
        and actions[0].get(STATUS_KEY) == "wait"
    )


def measured(robot: Any) -> dict[str, list[float]]:
    """Joint positions as the simulator has them (not the drive targets RoboTwin reports)."""

    out: dict[str, list[float]] = {}
    for side in ARMS:
        entity = getattr(robot, f"{side}_entity")
        qpos = entity.get_qpos()
        active = entity.get_active_joints()
        out[f"{side}_arm"] = [
            float(qpos[active.index(joint)]) for joint in getattr(robot, f"{side}_arm_joints")
        ]
        out[f"{side}_fingers"] = [
            float(qpos[active.index(joint)]) for joint, *_ in getattr(robot, f"{side}_gripper")
        ]
    return out


def status(task_env: Any) -> dict[str, Any]:
    info: dict[str, Any] = {
        "step": int(task_env.take_action_cnt),
        "step_limit": int(task_env.step_lim),
    }
    for name in ("task_name", "seed", "task_config", "expert_ok"):
        if _SEEN.get(name) is not None:
            info[name] = _SEEN[name]
    if _SEEN.get("episode_end") == "finish":
        info.update(_record())
        names = TASK_FACTS.get(str(_SEEN.get("task_name")))
        if names:
            info["task_facts"] = {
                name: str(getattr(task_env, name))
                for name in names
                if getattr(task_env, name, None) is not None
            }
    try:
        info["measured"] = measured(task_env.robot)
    except Exception as exc:  # noqa: BLE001 - the observation must survive a read-out failure
        info["measured_error"] = f"{type(exc).__name__}: {exc}"
    return info


def keep_pinned_seed(task_env: Any) -> Any:
    """Have RoboTwin's expert check pass on ``task_env`` whatever the expert achieved.

    The client's loop runs ``setup_demo``, ``play_once`` and ``close_env`` for the seed, then skips
    it unless ``plan_success and check_success()``.  Right after ``play_once`` this makes that test
    read true once and keeps the real verdict as ``expert_ok``; every later ``check_success`` (the
    one ``take_action`` makes after each action) is RoboTwin's own.
    """

    play_once = task_env.play_once
    check_success = task_env.check_success
    pending = {"on": False}

    def play_and_note(*args: Any, **kwargs: Any) -> Any:
        _SEEN["expert_plan_success"] = None
        info = play_once(*args, **kwargs)
        _SEEN["expert_plan_success"] = bool(getattr(task_env, "plan_success", False))
        pending["on"] = True
        task_env.plan_success = True
        return info

    def check_or_pass(*args: Any, **kwargs: Any) -> Any:
        if pending["on"]:
            pending["on"] = False
            solved = bool(check_success(*args, **kwargs))
            _SEEN["expert_ok"] = bool(_SEEN.get("expert_plan_success")) and solved
            return True
        return check_success(*args, **kwargs)

    task_env.play_once = play_and_note
    task_env.check_success = check_or_pass
    return task_env


def judge_now(task_env: Any) -> bool:
    """The ``finish`` protocol's verdict: RoboTwin's predicate on the scene as it stands, taken as
    RoboTwin's own (``eval_success``, which its loop reports and counts)."""

    if not task_env.eval_success and bool(task_env.check_success()):
        task_env.eval_success = True
    return bool(task_env.eval_success)


def defer_success(task_env: Any) -> Any:
    """Have ``task_env`` leave a solved episode running (the ``finish`` protocol).

    RoboTwin's ``take_action`` asks ``check_success`` after every simulator step and returns the
    moment
    it holds, with ``eval_success`` set; its loop then ends the episode.  During ``take_action`` the
    check here notes the first action after which it held (``first_solved_step``, the action
    count) and
    answers False; any other call (the expert check, :func:`judge_now`) is RoboTwin's own.  When an
    action reaches the step limit, :func:`judge_now` gives the verdict on the scene it leaves.
    """

    check_success = task_env.check_success
    take_action = task_env.take_action
    acting = {"on": False}

    def check_noting(*args: Any, **kwargs: Any) -> Any:
        held = check_success(*args, **kwargs)
        if not acting["on"]:
            return held
        if held and _SEEN.get("first_solved_step") is None:
            _SEEN["first_solved_step"] = int(task_env.take_action_cnt)
        return False

    def take_action_deferred(*args: Any, **kwargs: Any) -> Any:
        acting["on"] = True
        try:
            out = take_action(*args, **kwargs)
        finally:
            acting["on"] = False
        if task_env.take_action_cnt >= task_env.step_lim:
            judge_now(task_env)  # the budget is spent: the scene is judged as it is left
        return out

    task_env.check_success = check_noting
    task_env.take_action = take_action_deferred
    return task_env


def install(script: Any) -> None:
    """Wrap the functions of RoboTwin's client script (module ``script``) named above."""

    mode = episode_end()
    _SEEN["episode_end"] = mode

    to_xpolicylab = script.robotwin_obs_to_xpolicylab

    def obs_with_status(observation: Any, **kwargs: Any) -> dict[str, Any]:
        out = to_xpolicylab(observation, **kwargs)
        task_env = kwargs.get("task_env")
        if task_env is not None:
            _SEEN["task_env"] = task_env
            info = dict(out.get("additional_info") or {})
            info[STATUS_KEY] = status(task_env)
            out["additional_info"] = info
        return out

    script.robotwin_obs_to_xpolicylab = obs_with_status

    build_client = script.build_policy_client

    def client_that_waits(usr_args: dict[str, Any]) -> Any:
        client = build_client(usr_args)
        call = client.call

        def call_until_answered(
            func_name: str | None = None, obs: Any = None, **kwargs: Any
        ) -> Any:
            if func_name == "trial_end" and mode == "finish" and isinstance(obs, dict):
                obs = {**obs, **_record()}
            result = call(func_name=func_name, obs=obs, **kwargs)
            if func_name != "get_action":
                return result
            while is_wait(result):
                result = call(func_name="get_action")
            if not result:
                # the program has finished: RoboTwin's loop ends an episode on success or on
                # the step limit only, so the budget is marked spent (take_action then does
                # nothing) and the loop reports the verdict the simulator has (the finish
                # protocol: the predicate on the scene as it stands, judge_now)
                task_env = _SEEN.get("task_env")
                if task_env is not None and mode == "finish":
                    judge_now(task_env)
                if task_env is not None and not task_env.eval_success:
                    task_env.take_action_cnt = task_env.step_lim
                return [{}]
            return result

        client.call = call_until_answered
        return client

    script.build_policy_client = client_that_waits

    depth = _flag("PYRUALEAN_ROBOTWIN_DEPTH", "1") not in ("", "0", "false")
    cameras = _flag("PYRUALEAN_ROBOTWIN_CAMERAS", "Large_D435")
    video = _flag("PYRUALEAN_ROBOTWIN_VIDEO", "")
    load_task_args = script.load_task_args

    def task_args_with_switches(usr_args: dict[str, Any]) -> Any:
        args, embodiment = load_task_args(usr_args)
        _SEEN["task_config"] = str(args.get("task_config") or "")
        if depth:
            args.setdefault("data_type", {})["depth"] = True
        if cameras:
            camera = args.setdefault("camera", {})
            camera["head_camera_type"] = cameras
            camera["wrist_camera_type"] = cameras
            config = script.get_camera_config(cameras)
            args["head_camera_h"], args["head_camera_w"] = config["h"], config["w"]
        if video in ("0", "false"):
            args["eval_video_log"] = False
        return args, embodiment

    script.load_task_args = task_args_with_switches

    count = _flag("PYRUALEAN_ROBOTWIN_INSTRUCTION_COUNT", "")
    if count:
        build_instruction = script.build_instruction

        def instruction_of_a_full_run(args, episode_info, instruction_type, test_num, seed):  # noqa: ANN001, ARG001
            return build_instruction(args, episode_info, instruction_type, int(count), seed)

        script.build_instruction = instruction_of_a_full_run

    start = _flag("PYRUALEAN_ROBOTWIN_START_SEED", "")
    prepare_case = script.prepare_policy_case

    def prepare_and_note(model_client, task_name, seed, instruction, action_type):  # noqa: ANN001
        if start and int(seed) != int(start):
            print(
                f"[PyRUA_Lean_RoboTwin] RoboTwin skipped seed {start} of {task_name} (its scene is "
                f"unstable, or setting it up failed) and went on to seed {seed}: stopping, this "
                f"run is for seed {start} only",
                flush=True,
            )
            raise SystemExit(3)
        _SEEN.update(
            task_name=str(task_name), seed=int(seed), task_env=None, first_solved_step=None
        )
        return prepare_case(model_client, task_name, seed, instruction, action_type)

    script.prepare_policy_case = prepare_and_note

    if start or mode == "finish":
        make_task = script.class_decorator

        def task_that_keeps_the_seed(task_name):  # noqa: ANN001, ANN202
            task_env = make_task(task_name)
            if start:
                task_env = keep_pinned_seed(task_env)
            if mode == "finish":
                task_env = defer_success(task_env)
            return task_env

        script.class_decorator = task_that_keeps_the_seed
    if start:
        eval_remote_policy = script.eval_remote_policy

        def eval_from(task_name, task_env, args, model_client, st_seed, **kwargs):  # noqa: ANN001, ARG001
            return eval_remote_policy(task_name, task_env, args, model_client, int(start), **kwargs)

        script.eval_remote_policy = eval_from


def use_denoiser(name: str) -> None:
    """Have ``sapien.render.set_ray_tracing_denoiser`` set ``name``, whatever is asked for."""

    import sapien.render as render

    set_denoiser = render.set_ray_tracing_denoiser

    def set_named(_requested: str) -> None:
        set_denoiser(name)

    render.set_ray_tracing_denoiser = set_named


def main() -> None:
    root = root_dir(sys.argv[1:])
    if not (root / "scripts" / "eval_policy_xpolicylab.py").is_file():
        raise SystemExit(f"[PyRUA_Lean_RoboTwin] not a RoboTwin tree (--root_dir): {root}")
    os.chdir(root)  # RoboTwin's paths (assets, eval_result) are relative to its root
    for path in (root / "description" / "utils", root / "scripts", root):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    args_file = os.environ.get("ROBOTWIN_EVAL_ARGS_FILE")  # as scripts/eval_policy.sh reads it
    if args_file:
        with open(args_file, encoding="utf-8") as handle:
            sys.argv += [line.rstrip("\n") for line in handle if line.strip()]
    denoiser = _flag("ROBOTWIN_RT_DENOISER", "")
    if denoiser:
        use_denoiser(denoiser)

    import eval_policy_xpolicylab as script

    install(script)
    from test_render import Sapien_TEST

    Sapien_TEST()
    parsed = script.parse_args()
    if script.parse_bool(parsed.get("eval_batch", False)):
        raise SystemExit(
            "[PyRUA_Lean_RoboTwin] one conversation drives one environment: keep eval_batch false"
        )
    script.main(parsed)


if __name__ == "__main__":
    main()
