# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""RoboDojo's tools on RoboLab's DROID arm: what is behind the robot ``robolab_xpl``.

``move_pose``, ``grip``, ``home``, ``locate``, ``segment``, ``back_project`` and
``view_env_state`` take the arguments and give the results of :mod:`.robodojo_tools` (RoboDojo's
depth robot) and :mod:`.libero_dojo_tools` (the same on LIBERO's Panda), so that the policy-facing
class is RoboDojo's.  It is a port, function by function: the motion rules are RoboDojo's (the
arm is driven by joint targets, as there), the single-arm plumbing and the perception LIBERO's.
What RoboLab makes different, and how each tool keeps RoboDojo's meaning:

* **One arm**, the coder harness's ``"right"``.  A call that names another arm is refused, with the
  names there are.
* **The native action** is RoboLab's control step (15 Hz): seven joint targets and the gripper's
  target (:class:`.robolab_scene.RobolabScene`).  ``move_pose`` plans with the host's inverse
  kinematics (:class:`.robolab_kinematics.RobolabKinematics`: RoboDojo's refusals, out of reach
  or into the table, with the reachable alternatives and the near-miss rule) and commands the
  plan's joints: ``path="line"`` waypoints every 2 cm / 8 degrees along the straight line, each
  solved from the last (a jump of more than 0.6 rad between two is the wrist flipping);
  ``"joint"`` a straight joint-space swing to the solution; ``"auto"`` the line, and the swing
  when the line leaves the arm's reach or meets the table.  Waypoints are split so that no joint
  target moves more than 0.15 rad in one action (RoboDojo's ``_followable``), and up to 8 more
  actions let the joints settle on the last one.  ``blocked``: the grasp point ended more than
  5 mm short of the planned pose (something is in the way).
* **The gripper** is the Robotiq 2F-85's ``finger_joint``: RoboLab's open (0) and closed (pi/4)
  targets, any target between them for a part-way opening.  The opening is measured from the
  pads' distance: 1.0 as at the start (open), 0.0 closed on nothing; the width between the pads is
  ``GRIP_ZERO_M + GRIP_SPAN_M`` times that.  A stroke repeats the command until the fingers stop
  (RoboDojo's ``grip``).  KEEP repeats the last command.
* **``home``** RoboDojo's: a grasp point lower than 0.235 m above the table first goes straight up
  by up to 6 cm, then the episode's first joints are commanded, one native action after another,
  until every joint is within 0.01 rad or 25 actions are spent (the Panda's own gains and effort
  limits set the pace: a 1 rad target is about 0.25 rad away after one action, 0.13 after six).
* **Perception** LIBERO's: colour and an exact depth image of both cameras, with their matrices;
  ``locate`` measures the mask's points above the table (:mod:`.robotwin_sight`), without the
  points on the robot (:meth:`.robolab_scene.RobolabScene.robot_pixels`).
* **No task-success flag** is in any result.  The scene checks RoboLab's success terms after every
  native action (:class:`.robolab_scene.RobolabScene`).

Everything is in the canonical frame (:mod:`.robolab_scene`).
"""

from __future__ import annotations

import math
import threading
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

from . import robodojo_kinematics as rk
from . import robotwin_sight as sight
from .libero_scene import CANONICAL_TABLE_Z, world_map
from .robodojo_native import Steps
from .robolab_scene import ARM, CAMERAS, FINGER_CLOSED, FINGER_OPEN, RobolabScene

ARMS = (ARM,)
#: RoboDojo's: arrival within this distance and turn (``Move.reached``).
ARRIVE_M = 0.01
ARRIVE_DEG = 5.0
#: RoboDojo's near-miss rule: a pose the IK misses by no more than this is taken instead.
NEAR_M = 0.02
NEAR_DEG = 8.0
#: Waypoints of a straight line; the largest joint-target change of one action; a jump between two
#: waypoints that is the wrist flipping.
LINE_STEP_M = 0.02
LINE_STEP_DEG = 8.0
JOINT_STEP_RAD = 0.15
FLIP_RAD = 0.6
#: Extra native actions at the end of a motion while the joints settle on the target.
SETTLE_ACTIONS = 8
SETTLE_RAD = 0.01
#: ``blocked``: the grasp point ended this far or further from the planned pose.
BLOCKED_M = 0.005
#: ``move_pose`` may take the half-turned pose (fingers swapped) only with a gripper this open.
OPEN_FOR_HALF_TURN = 0.9
#: A gripper stroke stops when the opening changes less than this in one action.
GRIP_STILL = 0.004
GRIP_MAX_ACTIONS = 10
#: After a close, an opening above this means the fingers stopped on something (RoboDojo's).
HOLD_MIN_OPENING = 0.01
#: The width between the pads at a measured opening r: GRIP_ZERO_M + span x r metres, the span being
#: the pads' distance at the episode's start (RoboLab's open target; the station records the
#: measured
#: one, :meth:`.robolab_scene.RobolabScene.pad_gap`).  These are the Robotiq 2F-85's nominal numbers
#: (85 mm stroke), the fallback; the zero is the closed pads' distance (CLOSED_GAP_M).
GRIP_ZERO_M = 0.0005
GRIP_SPAN_M = 0.083
GRIP_MAX_M = GRIP_ZERO_M + GRIP_SPAN_M
GRIPPER_KIND = "parallel two-finger"
#: ``finger_joint`` target (radians) -> the opening the empty gripper rests at, measured in the
#: simulator: what turns an opening into a target
#: (``open to an opening``).
FINGER_TABLE = (
    (0.0, 1.0),
    (0.1, 0.8919),
    (0.2, 0.776),
    (0.3, 0.6535),
    (0.4, 0.5256),
    (0.5, 0.3935),
    (0.6, 0.2587),
    (0.7, 0.1223),
    (FINGER_CLOSED, 0.0),
)
#: ``home``: RoboDojo's lift (a grasp point lower than this above the table first goes straight up
#: by
#: up to HOME_LIFT_M), action cap and tolerance.
HOME_LIFT_BELOW_TABLE = 0.235
HOME_LIFT_M = 0.06
HOME_MAX_ACTIONS = 25
HOME_TOL_RAD = 0.01


class Cancelled(Exception):
    """The episode was stopped while a tool was running."""


def finger_for_opening(opening: float) -> float:
    """The ``finger_joint`` target at which the empty gripper rests at ``opening``."""

    angles = [a for a, _ in FINGER_TABLE]
    openings = [r for _, r in FINGER_TABLE]
    # the opening falls as the angle rises: interpolate on the reversed table
    return float(np.interp(float(opening), openings[::-1], angles[::-1]))


def grip_span(scene: Any) -> tuple[float, float]:
    """(zero, span) of the width scale on this scene: GRIP_ZERO_M and the pads' distance at
    the start.
    """

    span = float(getattr(scene, "open_gap", 0.0) or 0.0) - GRIP_ZERO_M
    return GRIP_ZERO_M, (span if span > 0.01 else GRIP_SPAN_M)


class Session:
    """What the tools are bound to: the scene, SAM3, the last gripper command, the pictures of
    the latest native action."""

    def __init__(self, scene: RobolabScene, sam3_client: Any = None) -> None:
        self.scene = scene
        self.sam3_client = sam3_client
        self.cancelled = threading.Event()
        #: the gripper's last command (1 close, -1 open; 0 none yet)
        self.grip_command = 0.0
        self._views: dict[str, dict[str, Any]] = {}
        self._views_at: int | None = None

    def check_cancelled(self) -> None:
        if self.cancelled.is_set():
            raise Cancelled()

    def views(self) -> dict[str, dict[str, Any]]:
        if self._views_at != self.scene.steps or not self._views:
            self._views = {camera: self.scene.view(camera) for camera in CAMERAS}
            self._views_at = self.scene.steps
        return self._views

    def world(self, camera: str) -> np.ndarray:
        view = self.views()[camera]
        if "world" not in view:
            view["world"] = world_map(view)
        return view["world"]

    def robot_pixels(self, camera: str) -> np.ndarray:
        view = self.views()[camera]
        if "robot" not in view:
            view["robot"] = self.scene.robot_pixels(camera, self.world(camera))
        return view["robot"]


# ---------------------------------------------------------------------------
# state (RoboDojo's raw keys, canonical frame)
# ---------------------------------------------------------------------------


def raw_state(scene: RobolabScene) -> dict[str, Any]:
    """The robot's state under RoboDojo's names: the hand's pose (position of the gripper's base
    flange, orientation of the gripper frame, ``[x, y, z, w, x, y, z]``), the grasp point, the
    opening, the seven joints."""

    q = scene.joints()
    flange = scene.kin.hand_pose(q)
    tcp = scene.kin.fk(q)
    return {
        f"{ARM}_ee_pose": [float(v) for v in flange[:3, 3]] + list(rk.quat_wxyz(flange[:3, :3])),
        f"{ARM}_tcp_pos": [float(v) for v in tcp[:3, 3]],
        f"{ARM}_ee_joint_state": [round(scene.opening(), 4)],
        f"{ARM}_arm_joint_state": [float(v) for v in q],
    }


def observation(session: Session) -> dict[str, Any]:
    return {
        "vision": session.views(),
        "state": raw_state(session.scene),
        "instruction": session.scene.task_language,
    }


def _status(session: Session) -> dict[str, Any]:
    return session.scene.status()


def _arm_error(arm: Any) -> str | None:
    if arm in ARMS:
        return None
    return f"arm must be one of {ARMS} (this robot has one arm, {ARM!r}), got {arm!r}"


def _opening(session: Session) -> float:
    return session.scene.opening()


# ---------------------------------------------------------------------------
# native actions
# ---------------------------------------------------------------------------


def _finger_target(session: Session, command: float | None) -> float | None:
    """The finger target of a gripper command: 1 close, -1 open, an opening (0 < r < 1) part way;
    None (KEEP) the last target again."""

    if command is None:
        return None
    if command > 0:
        session.grip_command = 1.0
        return FINGER_CLOSED
    session.grip_command = -1.0
    return FINGER_OPEN


def _act(session: Session, q: Sequence[float], finger: float | None) -> bool:
    session.check_cancelled()
    return session.scene.act(q, finger)


def _grip_value(gripper: Any) -> float | None:
    """1 (close), -1 (open), 0 / None (KEEP: None)."""

    if gripper is None:
        return None
    g = float(gripper)
    if g > 0:
        return 1.0
    if g < 0:
        return -1.0
    return None


def _followable(q: Sequence[float], ways: Sequence[Sequence[float]]) -> list[np.ndarray]:
    """Waypoints split into steps that turn no joint target more than JOINT_STEP_RAD
    (RoboDojo's).
    """

    out: list[np.ndarray] = []
    a = np.asarray(q, float)
    for way in ways:
        b = np.asarray(way, float)
        n = max(1, math.ceil(float(np.max(np.abs(b - a))) / JOINT_STEP_RAD))
        out.extend(a + (b - a) * (i / n) for i in range(1, n + 1))
        a = b
    return out


def _drive(session: Session, ways: Sequence[np.ndarray], finger: float | None) -> int:
    """Command ``ways`` one native action each, then settle on the last (up to SETTLE_ACTIONS)."""

    scene = session.scene
    steps = 0
    for way in ways:
        if not _act(session, way, finger):
            return steps
        steps += 1
    final = np.asarray(ways[-1], float) if len(ways) else scene.joints()
    for _ in range(SETTLE_ACTIONS):
        if scene.over():
            break
        if float(np.max(np.abs(scene.joints() - final))) < SETTLE_RAD:
            break
        if not _act(session, final, finger):
            break
        steps += 1
    return steps


# ---------------------------------------------------------------------------
# planning (the host's inverse kinematics)
# ---------------------------------------------------------------------------


def _pose(xyz: Sequence[float], angles: Sequence[float]) -> np.ndarray:
    t = np.eye(4)
    t[:3, :3] = rk.orientation(*angles)
    t[:3, 3] = [float(v) for v in xyz]
    return t


def _summary(pose: np.ndarray) -> dict[str, Any]:
    pitch, yaw, roll = rk.angles(pose[:3, :3])
    return {
        "xyz": [round(float(v), 4) for v in pose[:3, 3]],
        "pitch": round(pitch, 1),
        "yaw": round(yaw, 1),
        "roll": round(roll, 1),
    }


def _unreachable(res: Any) -> str:
    return (
        f"out of reach: the closest pose the arm can take is {res.pos_err_m:.3f} m and "
        f"{res.rot_err_deg:.0f} deg away"
    )


def line_path(
    session: Session, q: Sequence[float], target: np.ndarray
) -> tuple[list[np.ndarray], str | None]:
    """Joint waypoints that move the grasp point along a straight line to ``target`` (RoboDojo's
    ``line_path``: every waypoint solved from the previous one), and why the line cannot be
    followed when it cannot."""

    kin = session.scene.kin
    start = kin.fk(q)
    p0 = start[:3, 3]
    dist = float(np.linalg.norm(target[:3, 3] - p0))
    turn = rk.rotation_error(start[:3, :3], target[:3, :3])
    n = max(1, math.ceil(dist / LINE_STEP_M), math.ceil(turn / LINE_STEP_DEG))
    seed = np.asarray(q, dtype=float)
    out: list[np.ndarray] = []
    for k in range(1, n + 1):
        t = k / n
        way = np.eye(4)
        way[:3, :3] = rk.slerp(start[:3, :3], target[:3, :3], t)
        way[:3, 3] = p0 + (target[:3, 3] - p0) * t
        res = kin.solve(way, seed, rest=session.scene.start_joints)
        if not res.ok:
            return out, f"the line leaves the arm's reach {t * dist:.3f} m along it"
        if kin.clearance_violations(res.q):
            return out, f"the line takes the arm into the table {t * dist:.3f} m along it"
        if float(np.max(np.abs(res.q - seed))) > FLIP_RAD:
            return out, "the line passes a singular pose (the wrist would flip)"
        seed = res.q
        out.append(res.q)
    return out, None


def _joint_path_clear(session: Session, q0: Sequence[float], q1: Sequence[float]) -> bool:
    kin = session.scene.kin
    a, b = np.asarray(q0, float), np.asarray(q1, float)
    n = max(10, math.ceil(float(np.max(np.abs(b - a))) / JOINT_STEP_RAD))
    return all(not kin.clearance_violations(a + (b - a) * t) for t in np.linspace(0, 1, n + 1)[1:])


def _plan(
    session: Session, q: np.ndarray, target: np.ndarray, path: str
) -> tuple[list[np.ndarray], str | None, str | None, str | None]:
    """(joint waypoints, the path taken, why nothing can be done, a note) for one target pose
    (RoboDojo's ``_plan``)."""

    kin = session.scene.kin
    res = kin.best_solution(target, q, extra_seeds=[session.scene.start_joints])
    near = res.pos_err_m <= NEAR_M and res.rot_err_deg <= NEAR_DEG
    if not res.ok and not near:
        return [], None, _unreachable(res), None
    if res.collides:
        return [], None, "every solution puts part of the arm into the table", None
    note = None
    goal = target
    if not res.ok:
        goal = kin.fk(res.q)
        note = (
            f"the exact pose is out of reach; went to the closest one, {res.pos_err_m:.3f} m "
            f"and {res.rot_err_deg:.0f} deg from it"
        )
    if path in ("line", "auto"):
        ways, why = line_path(session, q, goal)
        if why is None:
            return _followable(q, ways), "line", None, note
        if path == "line":
            return [], "line", why + " (the target itself is reachable: path='auto' swings)", None
    if not _joint_path_clear(session, q, res.q):
        return [], "joint", "the joint-space swing to this pose passes through the table", None
    return _followable(q, [res.q]), "joint", None, note


def _alternatives(session: Session, q: np.ndarray, xyz: Sequence[float], want: tuple) -> list[str]:
    """Nearby poses that ARE reachable: a less steep pitch here, or this pose higher / lower."""

    kin = session.scene.kin

    def ok(p: Sequence[float], angles: Sequence[float]) -> bool:
        res = kin.best_solution(_pose(p, angles), q, extra_seeds=[session.scene.start_joints])
        return res.ok and not res.collides

    out = []
    pitch, yaw, roll = want
    for p in (60.0, 45.0, 30.0, 0.0):
        if p < pitch - 5.0 and ok(xyz, (p, yaw, roll)):
            out.append(f"pitch={p:.0f} at this position")
            break
    for dz in (-0.03, -0.06, -0.10, 0.03, 0.06):
        z = xyz[2] + dz
        if z > CANONICAL_TABLE_Z + 0.015 and ok((xyz[0], xyz[1], z), want):
            out.append(f"z={z:.3f} with this orientation")
            break
    return out


# ---------------------------------------------------------------------------
# the tools
# ---------------------------------------------------------------------------


def move_pose(
    session: Session,
    xyz: Sequence[float],
    arm: str = ARM,
    gripper: float = 0,
    pitch: float | None = None,
    yaw: float | None = None,
    roll: float | None = None,
    path: str = "auto",
) -> dict[str, Any]:
    """Move the grasp point to ``xyz`` with an orientation (degrees; None keeps the angle): the
    tool behind ``move_to`` (module docstring; RoboDojo's ``move_pose``)."""

    error = _arm_error(arm)
    if error:
        return {"error": error}
    if path not in ("auto", "line", "joint"):
        return {"error": "path must be 'auto', 'line' or 'joint'"}
    try:
        xyz = [float(v) for v in xyz]
    except (TypeError, ValueError):
        return {"error": "xyz must be three numbers"}
    if len(xyz) != 3 or not all(math.isfinite(v) for v in xyz):
        return {"error": "xyz must be three finite numbers"}
    scene = session.scene
    kin = scene.kin
    grip = _grip_value(gripper)
    q = scene.joints()
    start = kin.fk(q)
    cur = rk.angles(start[:3, :3])
    want = tuple(
        float(v) if v is not None else c for v, c in zip((pitch, yaw, roll), cur, strict=True)
    )
    target = _pose(xyz, want)
    flipped = _pose(xyz, (want[0], want[1], want[2] + 180.0))
    # the fingers are interchangeable only while they hold nothing (RoboDojo's rule): open, not told
    # to close by this call, nor (keeping the command) by the last one
    empty = (
        _opening(session) >= OPEN_FOR_HALF_TURN
        and grip != 1.0
        and not (grip is None and session.grip_command > 0)
    )
    options = []
    first_why: str | None = None
    for t in (target, flipped) if empty else (target,):
        ways, taken, why, note = _plan(session, q, t, path)
        if why is None:
            travel = float(np.sum(np.abs(np.asarray(ways[-1]) - q)))
            options.append((note is not None, travel, ways, taken, t, note))
        elif first_why is None or first_why.startswith("out of reach"):
            first_why = why
    result: dict[str, Any] = {
        "arm": ARM,
        "target_xyz": [round(v, 4) for v in xyz],
        "target_angles": {
            "pitch": round(want[0], 1),
            "yaw": round(want[1], 1),
            "roll": round(want[2], 1),
        },
        "start_xyz": [round(float(v), 4) for v in start[:3, 3]],
        "steps_used": 0,
        "path": None,
    }
    if not options:
        if first_why and first_why.startswith("out of reach"):
            alts = _alternatives(session, q, xyz, want)
            first_why += (
                "; reachable instead: " + ", or ".join(alts)
                if alts
                else (
                    "; nothing close is reachable either: move the object or come from another side"
                )
            )
        now = _summary(start)
        result.update(
            final_xyz=now["xyz"],
            final_angles={k: now[k] for k in ("pitch", "yaw", "roll")},
            dist_to_target_m=round(float(np.linalg.norm(start[:3, 3] - np.asarray(xyz))), 4),
            orientation_error_deg=round(rk.rotation_error(start[:3, :3], target[:3, :3]), 1),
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
    steps = _drive(session, ways, _finger_target(session, grip))
    q_now = scene.joints()
    now_pose = kin.fk(q_now)
    now = _summary(now_pose)
    dist = float(np.linalg.norm(now_pose[:3, 3] - np.asarray(xyz)))
    turn = rk.rotation_error(now_pose[:3, :3], goal[:3, :3])
    result.update(
        final_xyz=now["xyz"],
        final_angles={k: now[k] for k in ("pitch", "yaw", "roll")},
        dist_to_target_m=round(dist, 4),
        orientation_error_deg=round(turn, 1),
        reached=bool(dist <= ARRIVE_M and turn <= ARRIVE_DEG),
        steps_used=steps,
        ik_error=None,
    )
    planned = kin.fk(np.asarray(ways[-1], float))[:3, 3]
    lag_m = float(np.linalg.norm(now_pose[:3, 3] - planned))
    if lag_m > BLOCKED_M and not scene.over():
        result["blocked"] = "the arm stopped short of the planned pose: something is in the way"
    return result


def grip(
    session: Session, arm: str = ARM, gripper: float = 1, opening: float | None = None
) -> dict[str, Any]:
    """Close (1) or open (-1) the gripper until the fingers stop; ``opening`` (0..1, with an open
    command only) opens to that reading instead of all the way (RoboDojo's ``grip``)."""

    error = _arm_error(arm)
    if error:
        return {"error": error}
    command = _grip_value(gripper)
    if command is None:
        return {"error": "gripper must be 1 (close) or -1 (open)"}
    if opening is not None:
        try:
            opening = float(opening)
        except (TypeError, ValueError):
            return {"error": "opening must be a number between 0 and 1"}
        if command > 0 or not 0.0 < opening <= 1.0:
            return {"error": "opening is for an open command, between 0 (excluded) and 1"}
    scene = session.scene
    hold = scene.joints()  # the arm keeps the joints it has
    before = _opening(session)
    finger = _finger_target(session, command)
    if opening is not None and opening < 1.0:
        finger = finger_for_opening(opening)
    steps = 0
    last = before
    for _ in range(GRIP_MAX_ACTIONS):
        if not _act(session, hold, finger):
            break
        steps += 1
        now = _opening(session)
        if steps >= 2 and abs(now - last) < GRIP_STILL:
            break
        last = now
    measured = _opening(session)
    closing = command > 0
    holding = bool(closing and measured > HOLD_MIN_OPENING)
    zero, span = grip_span(scene)
    width = zero + span * measured if holding else 0.0
    status = _status(session)
    return {
        "arm": ARM,
        "gripper": "closed" if closing else "open",
        "opening": round(measured, 3),
        "opening_before": round(before, 3),
        "holding": holding,
        "width_m": round(width, 4) if closing else None,
        "steps_used": steps,
        "status": {k: status[k] for k in ("step", "step_limit") if k in status},
    }


def home(session: Session, arm: str = "both") -> dict[str, Any]:
    """Back to the joints the episode started with (module docstring): the tool behind ``home``."""

    if arm not in (*ARMS, "both"):
        return {
            "error": f"arm must be one of {(*ARMS, 'both')} "
            f"(this robot has one arm, {ARM!r}), got {arm!r}"
        }
    scene = session.scene
    kin = scene.kin
    q0 = np.asarray(scene.start_joints, float)

    def error_of() -> float:
        return float(np.max(np.abs(scene.joints() - q0)))

    steps = 0
    lifted: float | None = None
    if error_of() > HOME_TOL_RAD:
        q = scene.joints()
        pose = kin.fk(q)
        if pose[2, 3] < CANONICAL_TABLE_Z + HOME_LIFT_BELOW_TABLE:
            for dz in (HOME_LIFT_M, HOME_LIFT_M * 2 / 3, HOME_LIFT_M / 3):
                up = pose.copy()
                up[2, 3] += dz
                ways, why = line_path(session, q, up)
                if why is None:
                    for way in _followable(q, ways):
                        if not _act(session, way, None):
                            break
                        steps += 1
                    lifted = round(dz, 3)
                    break
        swing = 0
        while error_of() > HOME_TOL_RAD and swing < HOME_MAX_ACTIONS and not scene.over():
            if not _act(session, q0, None):
                break
            steps += 1
            swing += 1
    error = error_of()
    out: dict[str, Any] = {
        "arm": arm,
        "reached": error <= HOME_TOL_RAD,
        "max_joint_error_rad": round(error, 4),
        "steps_used": steps,
    }
    if lifted:
        out["lifted_m"] = {ARM: lifted}
    return out


# -- perception (LIBERO's) -------------------------------------------------------------------------


def _camera_error(camera: Any) -> str | None:
    if camera in CAMERAS:
        return None
    return f"camera must be one of {tuple(CAMERAS)}, got {camera!r}"


def _segmented(session: Session, text_prompt: Any, camera: str, min_score: float):
    if not isinstance(text_prompt, str) or not text_prompt.strip():
        return None, {"error": "text_prompt must be a non-empty string"}
    error = _camera_error(camera)
    if error:
        return None, {"error": error}
    sam3 = session.sam3_client
    if sam3 is None:
        return None, {"error": "sam3_client not configured"}
    color = session.views()[camera]["color"]
    return sam3.segment(color, text_prompt=text_prompt, min_score=float(min_score)), None


def segment(
    session: Session, text_prompt: str, camera: str = "cam_head", min_score: float = 0.2
) -> dict[str, Any]:
    """Segment an object by text in the current image of ``camera`` (SAM3)."""

    res, error = _segmented(session, text_prompt, camera, min_score)
    if error is not None:
        return error
    if not res.found:
        return {"camera": camera, "found": False, "text_prompt": text_prompt}
    mask = np.asarray(res.mask, dtype=bool)
    rows, cols = np.nonzero(mask)
    count = int(rows.size)
    return {
        "camera": camera,
        "found": True,
        "text_prompt": text_prompt,
        "score": round(float(res.score), 3) if res.score is not None else None,
        "box_px": [float(v) for v in res.box] if getattr(res, "box", None) is not None else None,
        "mask_shape": list(mask.shape),
        "mask_moments": [count, int(rows.sum()), int(cols.sum())],
        "centroid_rc": [int(rows.sum()) // count, int(cols.sum()) // count] if count else None,
    }


def back_project(session: Session, row: int, col: int, camera: str = "cam_head") -> dict[str, Any]:
    """The world point a pixel shows, through the depth image (RoboDojo's depth answer)."""

    error = _camera_error(camera)
    if error:
        return {"error": error}
    view = session.views()[camera]
    depth = np.asarray(view["depth"])
    h, w = int(depth.shape[0]), int(depth.shape[1])
    row, col = int(row), int(col)
    if not (0 <= row < h and 0 <= col < w):
        return {"error": f"pixel out of range: row 0..{h - 1}, col 0..{w - 1}"}
    d = float(depth[row, col])
    if not math.isfinite(d) or d <= 0:
        return {"error": f"invalid depth at pixel: {d}"}
    xyz = session.world(camera)[row, col]
    return {
        "camera": camera,
        "pixel": [row, col],
        "depth_m": round(d, 4),
        "world_xyz": [round(float(v), 4) for v in xyz],
    }


def locate(
    session: Session, text_prompt: str, camera: str = "cam_head", min_score: float = 0.2
) -> dict[str, Any]:
    """Segment an object by text and measure it in 3D from the camera's depth."""

    res, error = _segmented(session, text_prompt, camera, min_score)
    if error is not None:
        return error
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
    }
    view = session.views()[camera]
    eye = np.asarray(view["extrinsic_matrix"], dtype=float)[:3, 3]
    geo, info = sight.measure(
        mask, session.world(camera), CANONICAL_TABLE_Z, drop=session.robot_pixels(camera), eye=eye
    )
    if info.get("robot_px_fraction"):
        out["robot_px_fraction"] = round(float(info["robot_px_fraction"]), 3)
    if geo is None:
        out["geometry_error"] = (
            info.get("error") or "too few points above the table (flat, far or hidden)"
        )
        return out
    out.update(geo)
    if info.get("note"):
        out["measure_note"] = info["note"]
    return out


segment._readonly = True  # type: ignore[attr-defined]
back_project._readonly = True  # type: ignore[attr-defined]
locate._readonly = True  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# the toolkit and the backend (LIBERO's)
# ---------------------------------------------------------------------------

STATEFUL = frozenset({"move_pose", "grip", "home"})


class RobolabToolkit:
    """The robot's tools over a :class:`.robolab_scene.RobolabScene`, with the steps they record."""

    #: Every native action of the episode, one JSON list a line (7 joint targets, the finger
    #: target).
    ACTIONS_FILE = "native_actions.jsonl"

    def __init__(self, scene: RobolabScene, sam3_client: Any, out_dir: Path) -> None:
        self.scene = scene
        self.session = Session(scene, sam3_client)
        self.state = Steps(out_dir)
        self._lock = threading.Lock()
        self._actions_path = Path(out_dir) / self.ACTIONS_FILE
        self._logged = 0
        self._log_actions()
        self._tools: dict[str, Callable[..., dict[str, Any]]] = {
            "move_pose": partial(move_pose, self.session),
            "grip": partial(grip, self.session),
            "home": partial(home, self.session),
            "locate": partial(locate, self.session),
            "back_project": partial(back_project, self.session),
            "segment": partial(segment, self.session),
        }
        self.state.record(observation(self.session), self._status())

    def _status(self) -> dict[str, Any]:
        return self.scene.status()

    def _log_actions(self) -> None:
        import json

        new = self.scene.actions[self._logged :]
        if new or not self._actions_path.exists():
            with self._actions_path.open("a", encoding="utf-8") as handle:
                for a in new:
                    handle.write(json.dumps([round(float(v), 9) for v in a]) + "\n")
        self._logged = len(self.scene.actions)

    def _envelope(self, step: int, tool: str | None, payload: dict[str, Any]) -> dict[str, Any]:
        index = self.state.index(step)
        record = self.state.records[index]
        return {
            "step": index,
            "task_language": record["instruction"],
            "terminated": False,
            "truncated": record["truncated"],
            "state": {
                "state": record["state"],
                "instruction": record["instruction"],
                "cameras": record["cameras"],
            },
            "log": {"tool": tool, "result": payload},
        }

    def execute_tool(self, name: str, input_dict: dict[str, Any]) -> dict[str, Any]:
        kwargs = dict(input_dict or {})
        if name == "view_env_state":
            try:
                return self._envelope(int(kwargs.get("step", -1)), name, {})
            except IndexError as exc:
                return {"error": str(exc)}
        handler = self._tools.get(name)
        if handler is None:
            return {"error": f"this RoboLab host has no tool {name!r}"}
        with self._lock:
            try:
                payload = handler(**kwargs)
            except Cancelled:
                payload = {"interrupted": True, "code": "tool_cancelled"}
            except TypeError as exc:
                return {"error": f"{name}: {exc}"}
            if name not in STATEFUL:
                return payload
            self._log_actions()
            step = self.state.record(observation(self.session), self._status())
            return self._envelope(step, name, payload)

    def solved(self) -> bool:
        return bool(self.scene.solved)

    def episode_over(self) -> bool:
        return bool(self.scene.over())

    def conclude(self) -> None:
        self.scene.conclude()

    def episode_record(self) -> dict[str, Any]:
        return {"first_solved_step": self.scene.first_solved_step}

    def cancel_active_and_wait(self) -> None:
        self.session.cancelled.set()

    def close(self) -> None:
        self.session.cancelled.set()
        self.scene.close()


class RobolabBackend:
    """A :class:`RobolabToolkit` as a :class:`pyrualean.coder.Backend`."""

    def __init__(self, toolkit: RobolabToolkit) -> None:
        self._toolkit = toolkit

    @property
    def toolkit(self) -> RobolabToolkit:
        return self._toolkit

    def execute_tool(self, name: str, input_dict: dict[str, Any]) -> Any:
        return self._toolkit.execute_tool(name, input_dict)

    def conclude(self) -> None:
        self._toolkit.conclude()

    def episode_record(self) -> dict[str, Any]:
        return self._toolkit.episode_record()

    def solved(self) -> bool:
        return self._toolkit.solved()

    def episode_over(self) -> bool:
        return self._toolkit.episode_over()

    def artifact(self, name: str, step: int = -1) -> bytes:
        return self._toolkit.state.load_bytes(name, step=step)

    def env_steps(self) -> int | None:
        return int(self._toolkit.scene.steps)

    def cancel(self) -> None:
        self._toolkit.cancel_active_and_wait()


__all__ = [
    "ARMS",
    "GRIPPER_KIND",
    "GRIP_MAX_M",
    "GRIP_SPAN_M",
    "GRIP_ZERO_M",
    "HOME_MAX_ACTIONS",
    "HOME_TOL_RAD",
    "RobolabBackend",
    "RobolabToolkit",
    "Session",
    "back_project",
    "finger_for_opening",
    "grip",
    "grip_span",
    "home",
    "line_path",
    "locate",
    "move_pose",
    "observation",
    "raw_state",
    "segment",
]
