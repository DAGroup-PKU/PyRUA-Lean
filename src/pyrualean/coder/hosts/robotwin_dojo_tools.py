# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""RoboDojo's tools on RoboTwin's simulator: ``move_pose``, ``grip``, ``home``, ``locate``,
``segment`` and ``back_project`` with the arguments, results and behaviour of
:mod:`.robodojo_tools`.

The RoboTwin robot ``robotwin_xpl`` (:mod:`pyrualean.coder.robotwin_xpl`: RoboTwin's own evaluation
client, through XPolicyLab) presents the coder API, so that a program written for RoboDojo runs
here unchanged.  This module is what is behind it.  The simulator is reached through a *rig*
(``primitives.rig``: :class:`.robotwin_native.Rig`, the state, the native actions and the
pictures of XPolicyLab's observation).  It is a port, function by function, of
:mod:`.robodojo_tools`; what it keeps and what RoboTwin makes different:

* Motion is the same algorithm: the host solves the arm's inverse kinematics for the full
  pose (:mod:`.robotwin_kinematics`, the same solver on RoboTwin's arm), follows a straight
  line where it can and commands joint angles; the half-turned pose for an empty gripper,
  the near-miss rule, the reachable alternatives named after a refusal and the ``blocked``
  test are RoboDojo's.  RoboTwin's own ``move_to`` (cuRobo plan to a wrist pose) is not
  used: it takes no line, gives no reason for a refusal and ends 4-9 mm off (its planner
  ignores the 0.01 / 0.02 rad yaw of the arm bases).
* One native action here is one of RoboTwin's ``qpos`` actions: both arms' six joint targets
  and gripper commands, executed as a time-parameterised trajectory (the simulator moves as
  far as the target is; RoboDojo's moved a joint about 0.2 rad an action).  RoboTwin's own
  client takes them one at a time (it renders after each).
* The gripper is commanded 0 .. 1 by RoboTwin (0 = closed: the finger joints' target is 1 cm
  beyond closed, so a held object is squeezed).  Measurements come from the finger joints'
  positions (added to the observation by the adapter's client wrapper): RoboTwin's own state
  reports the command.
* Perception has what RoboTwin records: a colour image AND a per-pixel world map of every
  camera.  ``locate`` measures the mask's points above the table
  (:mod:`.robotwin_sight`), so one camera gives a height (``views`` is 1).
* The table's height differs per scene; :func:`register` reads it from the first head world
  map and configures the kinematics with it.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from functools import partial
from typing import Any

import numpy as np

from . import robotwin_kinematics as kin

ARMS = kin.ARMS
#: Extra native actions at the end of a motion while the joints settle on the target.
SETTLE_ACTIONS = 8
#: The motion has arrived when the grasp point is this close (metres) and turned this little.
ARRIVE_M = 0.01
ARRIVE_DEG = 5.0
#: A gripper stroke stops when the opening changes less than this in one action.
GRIP_STILL = 0.004
GRIP_MAX_ACTIONS = 10
#: Largest joint change commanded in one action of a joint-space swing (radians).
JOINT_STEP_RAD = 0.15
#: A pose the IK misses by no more than this is taken (the closest one), with a note.
NEAR_M = 0.02
NEAR_DEG = 8.0
#: ``home`` first lifts a grasp point lower than this above the table straight up (by up to
#: HOME_LIFT_M) so the swing back does not sweep across the table.  RoboDojo's rule is an
#: absolute 1.0 m over a table at 0.765.
HOME_LIFT_BELOW_TABLE = 0.235
HOME_LIFT_M = 0.06
HOME_MAX_ACTIONS = 25
HOME_TOL_RAD = 0.01
#: ``move_pose`` may take the half-turned pose (fingers swapped) only with a gripper this open.
OPEN_FOR_HALF_TURN = 0.9
#: After a close, an opening above this means the fingers stopped on something.
HOLD_MIN_OPENING = 0.01
#: One finger joint's position with the gripper open, metres: where the fingers rest at
#: RoboTwin's open command (measured at the start of every episode: 0.0442; the command's
#: target is 0.045 and the joint stops between the two).  An opening of 1.0 is both fingers
#: there, so an open gripper reads 1.0 as on RoboDojo.
FINGER_OPEN_M = 0.0442
#: RoboTwin's gripper command <-> finger joint target: target = SCALE_LO + command x
#: (SCALE_HI - SCALE_LO) (``config.yml`` ``gripper_scale``).
SCALE_LO = -0.01
SCALE_HI = 0.045
#: The width of what is held at a measured opening, metres: GRIP_ZERO_M + GRIP_SPAN_M x
#: opening.  The fingers' inner faces meet at the centre line when both joints read 0, so the
#: gap is the sum of the two joint positions.
GRIP_ZERO_M = 0.0
GRIP_SPAN_M = 2 * FINGER_OPEN_M
#: What the coder harness's embodiment block says about the grippers (``pyrualean.coder.harness``):
#: the
#: widest the fingers open (both at FINGER_OPEN_M), their kind; no depth range is known.
GRIP_MAX_M = GRIP_ZERO_M + GRIP_SPAN_M
GRIPPER_KIND = "parallel two-finger"
DEPTH_NEAR_M: dict[str, float] = {}
#: The gripper beyond the wrist, in link6's frame (x the pointing direction, y the closing
#: axis; metres), from the collision meshes: the rail the fingers run on, 8.7 cm to either
#: side up to 7.6 cm out, and the two fingers from 7 cm out to the tips, 3.7 cm thick.
RAIL_AT_M = 0.04
RAIL_HALF_M = 0.087
RAIL_RADIUS_M = 0.045
FINGER_FROM_M = 0.07
FINGER_HALF_THICK_M = 0.0187
FINGER_RADIUS_M = 0.035
#: Camera names of this primitive set -> RoboTwin's views.
VIEWS = {"cam_head": "head", "cam_left_wrist": "left_wrist", "cam_right_wrist": "right_wrist"}


# ---------------------------------------------------------------------------
# state and action plumbing
# ---------------------------------------------------------------------------


def _rig(primitives: Any) -> Any:
    """The rig the tools reach the simulator through, or None on a toolkit without one."""

    return getattr(primitives, "rig", None)


def _state(primitives: Any) -> dict[str, Any]:
    rig = _rig(primitives)
    if rig is not None:
        return rig.state()
    return primitives.env.last_info["robot_state"]


def _status(primitives: Any) -> dict[str, Any]:
    rig = _rig(primitives)
    if rig is not None:
        return rig.status()
    status = primitives.env.last_info.get("episode_status") or {}
    return {"step": status.get("take_action_cnt"), "step_limit": status.get("step_lim")}


def _over(primitives: Any) -> bool:
    """The simulator takes no more actions: the task is solved or the budget is spent."""

    rig = _rig(primitives)
    if rig is not None:
        return bool(rig.over())
    env = primitives.env
    return bool(getattr(env, "terminated", False) or getattr(env, "truncated", False))


def _joints(state: dict[str, Any], arm: str) -> list[float]:
    """The six measured arm joint angles."""

    q = np.asarray(state["arm_qpos_real12"], dtype=float).reshape(-1)
    at = 0 if arm == "left" else 6
    return [float(v) for v in q[at : at + 6]]


def _targets(state: dict[str, Any]) -> np.ndarray:
    """What both arms and grippers are commanded now (14: left 6 + gripper, right 6 + gripper)."""

    return np.asarray(state["qpos_target14"], dtype=float).reshape(-1).copy()


def _opening(state: dict[str, Any], arm: str) -> float:
    """The measured opening: 1.0 = both fingers at the open position, 0.0 = closed on nothing."""

    fingers = state.get(f"{arm}_finger_qpos")
    if fingers is None:  # the stock env server: only the command is known
        return float(state.get(f"{arm}_gripper", 0.0))
    travel = float(np.sum(np.asarray(fingers, dtype=float)))
    return min(1.0, max(0.0, travel / (2 * FINGER_OPEN_M)))


def _command(gripper: Any) -> float | None:
    """1 (close) -> 0.0, -1 (open) -> 1.0, 0 / None (keep) -> None: RoboTwin's command value."""

    if gripper is None:
        return None
    g = float(gripper)
    if g > 0:
        return 0.0
    if g < 0:
        return 1.0
    return None


def _remember_grip(primitives: Any, arm: str, command: float) -> None:
    """The last gripper command a tool gave this arm (what ``_closed_last`` reads)."""

    try:
        memo = primitives.__dict__.setdefault("_grip_commands", {})
    except AttributeError:
        return
    memo[arm] = float(command)


def _closed_last(primitives: Any, arm: str) -> bool:
    """The gripper was last commanded to close (a wide object can hold the fingers fully open)."""

    last = (getattr(primitives, "_grip_commands", None) or {}).get(arm)
    return last is not None and last <= 0.05


def _command_for_opening(opening: float) -> float:
    """RoboTwin's command whose finger target is the measured ``opening`` (1.0: its open
    command).
    """

    if opening >= 1.0:
        return 1.0
    return float(np.clip((opening * FINGER_OPEN_M - SCALE_LO) / (SCALE_HI - SCALE_LO), 0.0, 1.0))


def _actions(
    state: dict[str, Any],
    arm_ways: dict[str, Sequence[Sequence[float]]],
    grips: dict[str, float | None],
) -> np.ndarray:
    """Native ``qpos`` actions: the arms named in ``arm_ways`` through their waypoints (the same
    number for each), the others held at what they are commanded; a gripper given no command
    keeps its last one."""

    base = _targets(state)
    count = max((len(ways) for ways in arm_ways.values()), default=1)
    out = np.tile(base, (count, 1))
    for arm, ways in arm_ways.items():
        at = 0 if arm == "left" else 7
        for i, way in enumerate(ways):
            out[i, at : at + 6] = [float(v) for v in way]
        out[len(ways) :, at : at + 6] = [float(v) for v in ways[-1]]
    for arm, command in grips.items():
        if command is not None:
            out[:, 6 if arm == "left" else 13] = float(command)
    return out


def _run(primitives: Any, actions: np.ndarray) -> tuple[dict[str, Any], int]:
    """Execute native actions; returns the state after them and how many ran."""

    if _over(primitives) or len(actions) == 0:
        return _state(primitives), 0
    primitives._check_cancelled()
    rig = _rig(primitives)
    if rig is not None:
        executed = int(rig.run(actions, check=primitives._check_cancelled))
        primitives.native_actions = int(getattr(primitives, "native_actions", 0)) + executed
        return _state(primitives), executed
    try:
        if len(actions) == 1:
            _obs, _reward, _term, _trunc, info = primitives.env.step(actions[0], action_type="qpos")
        else:
            _obs, _reward, _term, _trunc, info = primitives.env.chunk_step(
                actions, action_type="qpos"
            )
    except (RuntimeError, ValueError) as exc:
        # the episode ended before or inside the chunk (RoboTwin takes no action once the task
        # is solved): what was executed stands, the rest is dropped
        if "terminal" in str(exc) or "invalid RoboTwin chunk result" in str(exc):
            return _state(primitives), 0
        raise
    executed = int((info or {}).get("executed_actions", len(actions)))
    primitives.native_actions += executed
    return _state(primitives), executed


def _tcp(arm: str, q: Sequence[float]) -> list[float]:
    return [round(float(v), 4) for v in kin.tcp(kin.fk(arm, q))]


def _pose_summary(arm: str, q: Sequence[float]) -> dict[str, Any]:
    pose = kin.fk(arm, q)
    pitch, yaw, roll = kin.angles(pose[:3, :3])
    return {
        "xyz": [round(float(v), 4) for v in kin.tcp(pose)],
        "pitch": round(pitch, 1),
        "yaw": round(yaw, 1),
        "roll": round(roll, 1),
    }


# ---------------------------------------------------------------------------
# motion (RoboDojo's move_pose / grip / home on RoboTwin's joints)
# ---------------------------------------------------------------------------


def _target(arm: str, q: Sequence[float], xyz, pitch, yaw, roll) -> tuple[np.ndarray, tuple]:
    cur = kin.angles(kin.fk(arm, q)[:3, :3])
    want = tuple(
        float(v) if v is not None else c for v, c in zip((pitch, yaw, roll), cur, strict=True)
    )
    t = np.eye(4)
    t[:3, :3] = kin.orientation(*want)
    t[:3, 3] = [float(v) for v in xyz]
    return t, want


def _joint_path_clear(arm: str, q0: Sequence[float], q1: Sequence[float]) -> bool:
    a, b = np.asarray(q0, float), np.asarray(q1, float)
    return all(
        not kin.clearance_violations(arm, a + (b - a) * t) for t in np.linspace(0, 1, 11)[1:]
    )


def _pose_of(arm: str, q: Sequence[float]) -> np.ndarray:
    """The grasp-point pose (rotation of link6, position of the grasp point) of joints ``q``."""

    t = kin.fk(arm, q)
    out = np.eye(4)
    out[:3, :3] = t[:3, :3]
    out[:3, 3] = kin.tcp(t)
    return out


def _plan(
    arm: str, q: Sequence[float], target: np.ndarray, path: str, start_joints
) -> tuple[list, str | None, str | None, str | None]:
    """(joint waypoints, the path taken, why nothing can be done, a note) for one target pose.

    The pose itself is solved first, so a refusal says whether the TARGET is out of reach or
    only the straight line to it.  A target missed by at most NEAR_M / NEAR_DEG is replaced by
    the closest reachable pose, and the note says so.
    """

    res = kin.best_solution(arm, target, q, extra_seeds=[start_joints[arm]])
    near = res.pos_err_m <= NEAR_M and res.rot_err_deg <= NEAR_DEG
    if not res.ok and not near:
        return [], None, _unreachable(res), None
    if res.collides:
        return [], None, "every solution puts part of the arm into the table", None
    note = None
    goal = target
    if not res.ok:
        goal = _pose_of(arm, res.q)
        note = (
            f"the exact pose is out of reach; went to the closest one, {res.pos_err_m:.3f} m "
            f"and {res.rot_err_deg:.0f} deg from it"
        )
    if path in ("line", "auto"):
        ways, why = kin.line_path(arm, q, goal)
        if why is None:
            return _followable(q, ways), "line", None, note
        if path == "line":
            return [], "line", why + " (the target itself is reachable: path='auto' swings)", None
    if not _joint_path_clear(arm, q, res.q):
        return [], "joint", "the joint-space swing to this pose passes through the table", None
    return _followable(q, [res.q]), "joint", None, note


def _unreachable(res: kin.IKResult) -> str:
    return (
        f"out of reach: the closest pose the arm can take is {res.pos_err_m:.3f} m and "
        f"{res.rot_err_deg:.0f} deg away"
    )


def _alternatives(
    arm: str, q: Sequence[float], xyz: Sequence[float], want: tuple, start_joints
) -> list[str]:
    """Nearby poses that ARE reachable: a less steep pitch here, or this pose higher / lower."""

    def ok(p: tuple[float, float, float], angles: tuple[float, float, float]) -> bool:
        t = np.eye(4)
        t[:3, :3] = kin.orientation(*angles)
        t[:3, 3] = p
        res = kin.best_solution(arm, t, q, extra_seeds=[start_joints[arm]])
        return res.ok and not res.collides

    out = []
    pitch, yaw, roll = want
    for p in (60.0, 45.0, 30.0, 0.0):
        if p < pitch - 5.0 and ok(tuple(xyz), (p, yaw, roll)):
            out.append(f"pitch={p:.0f} at this position")
            break
    for dz in (-0.03, -0.06, -0.10, 0.03, 0.06):
        z = xyz[2] + dz
        if z > kin.TABLE_Z + 0.015 and ok((xyz[0], xyz[1], z), want):
            out.append(f"z={z:.3f} with this orientation")
            break
    return out


def _followable(q: Sequence[float], ways: Sequence[Sequence[float]]) -> list[list[float]]:
    """Waypoints split into steps of at most JOINT_STEP_RAD per joint, one action each."""

    out: list[list[float]] = []
    a = np.asarray(q, float)
    for way in ways:
        b = np.asarray(way, float)
        n = max(1, math.ceil(float(np.max(np.abs(b - a))) / JOINT_STEP_RAD))
        out.extend(list(a + (b - a) * (i / n)) for i in range(1, n + 1))
        a = b
    return out


def move_pose(
    primitives: Any,
    start_joints: dict[str, list[float]],
    xyz: Sequence[float],
    arm: str = "right",
    gripper: float = 0,
    pitch: float | None = None,
    yaw: float | None = None,
    roll: float | None = None,
    path: str = "auto",
) -> dict[str, Any]:
    """Move one arm's grasp point to ``xyz`` and an orientation: the tool behind ``move_to``.

    The arguments, the result and the rules are those of ``robodojo_tools.move_pose``.
    """

    if arm not in ARMS:
        return {"error": "arm must be 'left' or 'right'"}
    if path not in ("auto", "line", "joint"):
        return {"error": "path must be 'auto', 'line' or 'joint'"}
    try:
        xyz = [float(v) for v in xyz]
    except (TypeError, ValueError):
        return {"error": "xyz must be three numbers"}
    if len(xyz) != 3 or not all(math.isfinite(v) for v in xyz):
        return {"error": "xyz must be three finite numbers"}
    grip = _command(gripper)
    state = _state(primitives)
    q = _joints(state, arm)
    start = _tcp(arm, q)
    target, want = _target(arm, q, xyz, pitch, yaw, roll)
    flipped, _ = _target(arm, q, xyz, want[0], want[1], want[2] + 180.0)
    # The fingers are interchangeable only while they hold nothing: with an object in the hand
    # the half-turned pose turns the object.
    empty = (
        _opening(state, arm) >= OPEN_FOR_HALF_TURN
        and grip != 0.0
        and not (grip is None and _closed_last(primitives, arm))
    )
    options = []
    first_why: str | None = None
    for t in (target, flipped) if empty else (target,):
        ways, taken, why, note = _plan(arm, q, t, path, start_joints)
        if why is None:
            travel = float(np.sum(np.abs(np.asarray(ways[-1]) - np.asarray(q))))
            options.append((note is not None, travel, ways, taken, t, note))  # exact beats near
        elif first_why is None or first_why.startswith("out of reach"):
            first_why = why
    result: dict[str, Any] = {
        "arm": arm,
        "target_xyz": [round(v, 4) for v in xyz],
        "target_angles": {
            "pitch": round(want[0], 1),
            "yaw": round(want[1], 1),
            "roll": round(want[2], 1),
        },
        "start_xyz": start,
        "steps_used": 0,
        "path": None,
    }
    if not options:
        if first_why and first_why.startswith("out of reach"):
            alts = _alternatives(arm, q, xyz, want, start_joints)
            first_why += (
                "; reachable instead: " + ", or ".join(alts)
                if alts
                else "; nothing close is reachable either: use the other arm or move the object"
            )
        now = _pose_summary(arm, q)
        result.update(
            final_xyz=now["xyz"],
            final_angles={k: now[k] for k in ("pitch", "yaw", "roll")},
            dist_to_target_m=round(float(np.linalg.norm(np.asarray(now["xyz"]) - xyz)), 4),
            orientation_error_deg=round(
                kin.rotation_error(kin.fk(arm, q)[:3, :3], target[:3, :3]), 1
            ),
            reached=False,
            ik_error=first_why,
        )
        return result
    _near, _travel, ways, taken, goal, note = min(options, key=lambda o: (o[0], o[1]))
    result["path"] = taken
    if goal is flipped:
        half = (
            "took the pose turned half a turn about the pointing direction (the empty "
            "fingers are interchangeable): yaw / roll read 180 off"
        )
        note = f"{note}; {half}" if note else half
    if note:
        result["note"] = note
    if grip is not None:
        _remember_grip(primitives, arm, grip)
    state, steps = _run(primitives, _actions(state, {arm: ways}, {arm: grip}))
    final_q = ways[-1]
    for _ in range(SETTLE_ACTIONS):
        if _over(primitives):
            break
        err = max(abs(a - b) for a, b in zip(_joints(state, arm), final_q, strict=True))
        if err < 0.01:
            break
        state, used = _run(primitives, _actions(state, {arm: [final_q]}, {arm: grip}))
        steps += used
    q_now = _joints(state, arm)
    now = _pose_summary(arm, q_now)
    dist = float(np.linalg.norm(np.asarray(kin.tcp(kin.fk(arm, q_now))) - np.asarray(xyz)))
    turn = kin.rotation_error(kin.fk(arm, q_now)[:3, :3], goal[:3, :3])
    result.update(
        final_xyz=now["xyz"],
        final_angles={k: now[k] for k in ("pitch", "yaw", "roll")},
        dist_to_target_m=round(dist, 4),
        orientation_error_deg=round(turn, 1),
        reached=bool(dist <= ARRIVE_M and turn <= ARRIVE_DEG),
        steps_used=steps,
        ik_error=None,
    )
    planned = kin.tcp(kin.fk(arm, final_q))
    lag_m = float(np.linalg.norm(np.asarray(kin.tcp(kin.fk(arm, q_now))) - planned))
    if lag_m > 0.005 and not _over(primitives):
        result["blocked"] = "the arm stopped short of the planned pose: something is in the way"
    return result


def grip(
    primitives: Any, arm: str = "right", gripper: float = 1, opening: float | None = None
) -> dict[str, Any]:
    """Close (1) or open (-1) one gripper: repeat the command until the fingers stop.

    ``opening`` (0..1, with an open command only) opens to that reading instead of all the
    way, e.g. to reach between close neighbours.
    """

    if arm not in ARMS:
        return {"error": "arm must be 'left' or 'right'"}
    command = _command(gripper)
    if command is None:
        return {"error": "gripper must be 1 (close) or -1 (open)"}
    if opening is not None:
        try:
            opening = float(opening)
        except (TypeError, ValueError):
            return {"error": "opening must be a number between 0 and 1"}
        if command < 0.5 or not 0.0 < opening <= 1.0:
            return {"error": "opening is for an open command, between 0 (excluded) and 1"}
        command = _command_for_opening(opening)
    closing = command == 0.0
    state = _state(primitives)
    before = _opening(state, arm)
    steps = 0
    last = before
    for _ in range(GRIP_MAX_ACTIONS):
        if _over(primitives):
            break
        _remember_grip(primitives, arm, command)
        state, used = _run(primitives, _actions(state, {}, {arm: command}))
        steps += used
        now = _opening(state, arm)
        if steps >= 2 and abs(now - last) < GRIP_STILL:
            break
        last = now
    measured = _opening(state, arm)
    holding = bool(closing and measured > HOLD_MIN_OPENING)
    width = GRIP_ZERO_M + GRIP_SPAN_M * measured if holding else 0.0
    status = _status(primitives)
    return {
        "arm": arm,
        "gripper": "closed" if closing else "open",
        "opening": round(measured, 3),
        "opening_before": round(before, 3),
        "holding": holding,
        "width_m": round(width, 4) if closing else None,
        "steps_used": steps,
        "status": {k: v for k, v in status.items() if v is not None},
    }


def home(
    primitives: Any,
    start_joints: dict[str, list[float]],
    arm: str = "both",
    tol: float = HOME_TOL_RAD,
    max_steps: int = HOME_MAX_ACTIONS,
    lift: bool = True,
) -> dict[str, Any]:
    """Drive one arm or both back to ``start_joints``: the tool behind ``robo.home``.

    With ``lift``, an arm away from its start whose grasp point is lower than
    HOME_LIFT_BELOW_TABLE above the table first goes straight up by HOME_LIFT_M (or less,
    where the line ends sooner), orientation kept; then the starting angles are commanded.
    The grippers keep what they were last commanded.
    """

    if arm not in (*ARMS, "both"):
        return {"error": "arm must be 'left', 'right' or 'both'"}
    arms = ARMS if arm == "both" else (arm,)

    def error_of(state: dict[str, Any]) -> float:
        gaps = [0.0]
        for name in arms:
            gaps += [
                abs(a - b) for a, b in zip(_joints(state, name), start_joints[name], strict=True)
            ]
        return max(gaps)

    state = _state(primitives)
    error = error_of(state)
    steps_used = 0
    lifted: dict[str, float] = {}
    for name in arms if lift and error > tol else ():
        q = _joints(state, name)
        if max(abs(a - b) for a, b in zip(q, start_joints[name], strict=True)) <= tol:
            continue
        pose = _pose_of(name, q)
        if pose[2, 3] >= kin.TABLE_Z + HOME_LIFT_BELOW_TABLE:
            continue
        for dz in (HOME_LIFT_M, HOME_LIFT_M * 2 / 3, HOME_LIFT_M / 3):
            up = pose.copy()
            up[2, 3] += dz
            ways, why = kin.line_path(name, q, up)
            if why is None:
                state, used = _run(primitives, _actions(state, {name: _followable(q, ways)}, {}))
                steps_used += used
                lifted[name] = round(dz, 3)
                break
        if _over(primitives):
            break
    error = error_of(state)
    swing = 0
    while error > tol and swing < max_steps and not _over(primitives):
        ways = {}
        for name in arms:
            ways[name] = _followable(_joints(state, name), [start_joints[name]])
        count = max(len(w) for w in ways.values())
        for name in arms:  # the shorter swing waits at its end while the longer one finishes
            ways[name] = ways[name] + [ways[name][-1]] * (count - len(ways[name]))
        state, used = _run(primitives, _actions(state, ways, {}))
        steps_used += used
        swing += max(1, used)
        error = error_of(state)
    out = {
        "arm": arm,
        "reached": error <= tol,
        "max_joint_error_rad": round(error, 4),
        "steps_used": steps_used,
    }
    if lifted:
        out["lifted_m"] = lifted
    return out


# ---------------------------------------------------------------------------
# perception (a colour image and a world map of every camera, at every recorded step)
# ---------------------------------------------------------------------------


def on_robot(state: dict[str, Any], points: np.ndarray, radius: float = 0.045) -> np.ndarray:
    """Which world points (N x 3) lie on either arm: within ``radius`` of its links (base to
    the fingertips), on the rail of its gripper or on one of its fingers, wherever they stand."""

    hit = np.zeros(len(points), dtype=bool)
    if len(points) == 0:
        return hit

    def near(a: np.ndarray, b: np.ndarray, within: float) -> np.ndarray:
        ab = b - a
        n = float(ab @ ab)
        t = np.clip(((points - a) @ ab) / n, 0.0, 1.0) if n > 1e-12 else np.zeros(len(points))
        return np.linalg.norm(points - (a + t[:, None] * ab), axis=1) < within

    for arm in ARMS:
        try:
            q = _joints(state, arm)
        except (KeyError, TypeError, ValueError):
            continue
        if len(q) != 6:
            continue
        fr = kin.frames(arm, q)
        chain = [f[:3, 3] for f in fr]
        chain.append(fr[-1][:3, 3] + fr[-1][:3, 0] * kin.TIP_OFFSET)
        for a, b in zip(chain, chain[1:], strict=False):
            hit |= near(a, b, radius)
        origin, forward, side = fr[-1][:3, 3], fr[-1][:3, 0], fr[-1][:3, 1]
        rail = origin + forward * RAIL_AT_M
        hit |= near(rail - side * RAIL_HALF_M, rail + side * RAIL_HALF_M, RAIL_RADIUS_M)
        fingers = state.get(f"{arm}_finger_qpos")
        if fingers is None:
            fingers = (FINGER_OPEN_M, FINGER_OPEN_M)
        for sign, travel in zip((1.0, -1.0), fingers, strict=False):
            off = side * sign * (FINGER_HALF_THICK_M + float(travel))
            hit |= near(
                origin + forward * FINGER_FROM_M + off,
                origin + forward * kin.TIP_OFFSET + off,
                FINGER_RADIUS_M,
            )
    return hit


def _view(toolkit: Any, camera: str) -> tuple[np.ndarray, np.ndarray] | None:
    """(colour image H x W x 3 uint8, world map H x W x 3) of the latest recorded step."""

    name = VIEWS.get(camera)
    if name is None:
        return None
    rig = _rig(toolkit._primitives)
    if rig is not None:
        return rig.view(camera)
    try:
        rgb = np.asarray(toolkit.state.load(f"{name}_rgb.png", step=-1))[..., :3]
        world = np.asarray(toolkit.state.load(f"{name}_world_xyz.npy", step=-1), dtype=np.float64)
    except (LookupError, OSError):
        return None
    return rgb.astype(np.uint8), world


def _robot_pixels(primitives: Any, world: np.ndarray) -> np.ndarray:
    """Pixels (H x W bool) whose world point lies on the robot's own arms."""

    flat = world.reshape(-1, 3)
    finite = np.isfinite(flat).all(axis=1)
    hit = np.zeros(len(flat), dtype=bool)
    hit[finite] = on_robot(_state(primitives), flat[finite])
    return hit.reshape(world.shape[:2])


def _segment(toolkit: Any, camera: str, text_prompt: str, min_score: float):
    primitives = toolkit._primitives
    if not isinstance(text_prompt, str) or not text_prompt.strip():
        return None, {"error": "text_prompt must be a non-empty string"}
    view = _view(toolkit, camera)
    if view is None:
        return None, {"error": f"camera {camera!r} not in observation"}
    sam3 = getattr(primitives, "sam3_client", None)
    if sam3 is None:
        return None, {"error": "sam3_client not configured"}
    res = sam3.segment(view[0], text_prompt=text_prompt, min_score=float(min_score))
    return (view, res), None


def segment(
    toolkit: Any, text_prompt: str, camera: str = "cam_head", min_score: float = 0.2
) -> dict[str, Any]:
    """Segment an object by text in the current image of ``camera`` (SAM3): its mask's centroid,
    area, score and box."""

    from . import robotwin_sight as sight

    found, error = _segment(toolkit, camera, text_prompt, min_score)
    if error is not None:
        return error
    _view_now, res = found
    if not res.found:
        return {"camera": camera, "found": False, "text_prompt": text_prompt}
    mask = np.asarray(res.mask, dtype=bool)
    summary = sight.mask_summary(mask)
    return {
        "camera": camera,
        "found": True,
        "text_prompt": text_prompt,
        "score": round(float(res.score), 3),
        "centroid_rc": summary["centroid_rc"],
        "mask_moments": [summary["area_px"]],
        "box_px": res.box,
    }


segment._readonly = True  # type: ignore[attr-defined]


def back_project(toolkit: Any, row: int, col: int, camera: str = "cam_head") -> dict[str, Any]:
    """The world point a pixel shows, from the camera's world map."""

    from . import robotwin_sight as sight

    view = _view(toolkit, camera)
    if view is None:
        return {"error": f"camera {camera!r} not in observation"}
    _rgb, world = view
    row, col = int(row), int(col)
    seen = sight.seen_point(world, row, col, kin.TABLE_Z)
    if "error" in seen:
        return {"error": seen["error"]}
    out = {
        "camera": camera,
        "pixel": [row, col],
        "world_xyz": [round(float(v), 4) for v in seen["xyz"]],
        "surface": seen["surface"],
    }
    try:
        rig = _rig(toolkit._primitives)
        if rig is not None:
            depth = rig.depth(camera)
        else:
            depth = np.asarray(toolkit.state.load(f"{VIEWS[camera]}_depth.npy", step=-1))
        value = float(depth[row, col])
        if math.isfinite(value):
            out["depth_m"] = round(value, 4)
    except (LookupError, OSError, IndexError, TypeError):
        pass
    return out


back_project._readonly = True  # type: ignore[attr-defined]


#: Another camera counts as seeing a measured object when this many of its pixels show
#: points inside the object's measured box (640 x 480 images).
VIEW_MIN_PX = 60
VIEW_MARGIN_M = 0.01


def _views(toolkit: Any, camera: str, geo: dict[str, Any]) -> int:
    """How many cameras see the object where ``camera`` measured it (that one included).

    RoboDojo's ``views`` counts the cameras whose masks agree on one solid.  Here every camera
    has depth: another camera agrees when its own world map has points inside the measured
    box (the footprint rectangle and the height above the table, a centimetre wider), not on
    the robot's arms.  An object too flat to stand above the table is not counted in others.
    """

    count = 1
    cx, cy = float(geo["center_xyz"][0]), float(geo["center_xyz"][1])
    top = float(geo["top_z"])
    if top - kin.TABLE_Z < 0.008:
        return count
    a = math.radians(float(geo.get("long_axis_deg") or 0.0))
    u, v = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
    half_l = float(geo["length_m"]) / 2 + VIEW_MARGIN_M
    half_w = float(geo["width_m"]) / 2 + VIEW_MARGIN_M
    state = _state(toolkit._primitives)
    for other in VIEWS:
        if other == camera:
            continue
        view = _view(toolkit, other)
        if view is None:
            continue
        pts = view[1].reshape(-1, 3)
        pts = pts[np.isfinite(pts).all(axis=1)]
        pts = pts[(pts[:, 2] > kin.TABLE_Z + 0.004) & (pts[:, 2] < top + VIEW_MARGIN_M)]
        if len(pts) < VIEW_MIN_PX:
            continue
        d = pts[:, :2] - np.array([cx, cy])
        inside = (np.abs(d @ u) <= half_l) & (np.abs(d @ v) <= half_w)
        pts = pts[inside]
        if len(pts) < VIEW_MIN_PX:
            continue
        if int((~on_robot(state, pts)).sum()) >= VIEW_MIN_PX:
            count += 1
    return count


def locate(
    toolkit: Any, text_prompt: str, camera: str = "cam_head", min_score: float = 0.2
) -> dict[str, Any]:
    """Segment an object by text and measure it in 3D from the camera's world map."""

    from . import robotwin_sight as sight

    found, error = _segment(toolkit, camera, text_prompt, min_score)
    if error is not None:
        return error
    (_rgb, world), res = found
    if not res.found:
        return {"camera": camera, "found": False, "text_prompt": text_prompt}
    mask = np.asarray(res.mask, dtype=bool)
    summary = sight.mask_summary(mask)
    out: dict[str, Any] = {
        "camera": camera,
        "found": True,
        "text_prompt": text_prompt,
        "score": round(float(res.score), 3),
        "area_px": summary["area_px"],
        "centroid_rc": summary["centroid_rc"],
        "views": 1,
    }
    geo, info = sight.measure(
        mask, world, kin.TABLE_Z, drop=_robot_pixels(toolkit._primitives, world)
    )
    if info.get("robot_px_fraction"):
        out["robot_px_fraction"] = round(float(info["robot_px_fraction"]), 3)
    if geo is None:
        out["geometry_error"] = info.get("error") or "too few points above the table"
        return out
    x, y = float(geo["center_xyz"][0]), float(geo["center_xyz"][1])
    native_x = x - kin.FRAME_OFFSET[0]  # the bound is RoboTwin's, whatever frame the episode is in
    if not (-0.95 <= native_x <= 0.95 and kin.TABLE_Y[0] - 0.10 <= y <= kin.TABLE_Y[1] + 0.10):
        # far beyond the table, wherever the scene puts it (two tasks shift it 0.3 m
        # towards +x and stand a dustbin beside it): the background, not a thing to handle
        out["geometry_error"] = "what the mask shows is not on the table"
        return out
    out.update(geo)
    out["views"] = _views(toolkit, camera, geo)
    if info.get("note"):
        out["height_guess"] = info["note"]  # the robot class shows it as ``note``
    return out


locate._readonly = True  # type: ignore[attr-defined]


def table_height_of(world: np.ndarray) -> float:
    """The table top's height in a head-camera world map: the dominant horizontal plane
    between 0.55 and 0.80 m (:func:`.robotwin_sight.table_height`; one task puts the table
    0.1 m lower than the others, at 0.62-0.64)."""

    from . import robotwin_sight as sight

    return float(sight.table_height(world))


# ---------------------------------------------------------------------------
# the handlers a toolkit runs
# ---------------------------------------------------------------------------


def handlers(toolkit: Any, start: dict[str, list[float]]) -> dict[str, Any]:
    """This module's tools bound to ``toolkit`` (its ``_primitives``) and the start joints."""

    primitives = toolkit._primitives
    return {
        "move_pose": partial(move_pose, primitives, start),
        "grip": partial(grip, primitives),
        "home": partial(home, primitives, start),
        "locate": partial(locate, toolkit),
        "segment": partial(segment, toolkit),
        "back_project": partial(back_project, toolkit),
    }


__all__ = [
    "GRIP_SPAN_M",
    "GRIP_ZERO_M",
    "HOLD_MIN_OPENING",
    "HOME_MAX_ACTIONS",
    "HOME_TOL_RAD",
    "VIEWS",
    "back_project",
    "grip",
    "handlers",
    "home",
    "locate",
    "move_pose",
    "on_robot",
    "segment",
    "table_height_of",
]
