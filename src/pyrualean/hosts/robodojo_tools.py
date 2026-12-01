# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""RoboDojo tools of this library's own, registered on RPent's toolkit at boot.

RPent's RoboDojo toolset moves an arm only by position (``move_to``) and grips one native
action at a time (``set_gripper``); its perception returns one mask centroid and one surface
point.  The tools here are what a program needs on top of that, computed in the host from the
same observations and commanded through the same action path:

``move_pose``    the grasp point to a position AND an orientation, along a straight line,
                 with the host's own IK (:mod:`.robodojo_kinematics`);
``grip``         a full gripper stroke, repeated until the fingers stop, with what they hold;
``locate``       an object's 3D extent, heading and top from its mask and the depth image;
``home``         the joints the episode started with (:func:`home`, kept from before).

Every tool is registered as a stateful (not read-only) tool, so RPent's toolkit records a step
after it like after its own motions.  Each native action is one ``env.step`` and counts against
the episode's budget; a tool stops at the step limit.
"""

from __future__ import annotations

import inspect
import math
import zlib
from collections.abc import Sequence
from functools import partial, wraps
from typing import Any

import numpy as np

from ..robodojo import HOME_MAX_ACTIONS, HOME_TOL_RAD
from . import robodojo_kinematics as kin
from . import robodojo_sight as sight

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
#: A pose the IK misses by no more than this is taken (the closest one), with a note: in the
#: first sweep 11 of 17 refused targets were within 2 cm and 7 degrees of a reachable pose.
NEAR_M = 0.02
NEAR_DEG = 8.0
#: ``home`` first lifts a grasp point lower than this straight up (by up to HOME_LIFT_M) so the
#: swing back does not sweep across the table: one swing knocked a placed board off.
HOME_LIFT_BELOW = 1.0
HOME_LIFT_M = 0.06
#: ``locate`` measures a footprint on a grid this fine (metres), one point per occupied cell:
#: an oblique camera sees an object's sides edge-on, and counted pixel by pixel they outweigh
#: its top (a cube's sides pulled its long axis onto the diagonal).
FOOTPRINT_CELL_M = 0.002
#: A footprint spread at least this many times further along its principal axis than across it
#: (variances) is measured along its principal axes; one nearer to a square or a circle has no
#: axis of its own and takes the sides of the smallest rectangle around it.
LONG_FOOTPRINT = 1.4
#: The extents of a footprint leave this percentage of its cells outside at either end: a few
#: stray cells at the mask's edge do not stretch it, and a thin end (a brush's head) stays in.
FOOTPRINT_TRIM = 0.5
#: The lowest points of a mask are as often what the object stands on as the object (a pad
#: under a cube, 5 mm high, added 1.5 cm to its footprint): for an object taller than
#: FOOT_MIN_HEIGHT_M the footprint is taken from the points more than FOOT_M above its lowest.
FOOT_M = 0.003
FOOT_MIN_HEIGHT_M = 0.012
#: ``locate`` completes a round object's hidden far side: a slice this thick (metres) whose
#: points lie on an arc of a circle of a graspable size, within this fraction of the radius
#: (the two sides of a box corner miss their best circle by a tenth of it) and over at least
#: this much of the circle, counts as round.
SLICE_M = 0.01
ROUND_MIN_RADIUS_M = 0.008
ROUND_MAX_RADIUS_M = 0.12
ROUND_FIT = 0.04
ROUND_MIN_ARC_DEG = 100.0
#: ... and, of three or more such slices, one whose centre is further than this (metres) from
#: the median of their centres is dropped: a sparse slice of a doll once fitted a circle twice
#: too large.  More than half of them have to be that close, or none is used.
ROUND_AXIS_M = 0.006
#: The gripper beyond the arm's links, in the end-effector link's frame (x the pointing
#: direction, y the closing axis; metres), as the head camera saw it at five openings: the rail
#: the fingers run on, 9 cm to either side at 7.5 cm out, and the two fingers from 9 cm out to
#: the tips, 1.3 cm off the axis closed and 5.8 cm open.  ``locate`` drops mask pixels on them.
RAIL_AT_M = 0.075
RAIL_HALF_M = 0.09
RAIL_RADIUS_M = 0.04
FINGER_FROM_M = 0.09
FINGER_CLOSED_M = 0.013
FINGER_TRAVEL_M = 0.045
FINGER_RADIUS_M = 0.035
#: Without a depth image an object is looked for in the other cameras at pixels at least this
#: far apart (pixels), and a pixel asked about lies on a measured object when one of that
#: object's measured pixels is this near.  A mask over more than PROBE_TABLE_SHARE of the image
#: is the table.
SEED_APART_PX = 6
#: Without depth, a mask is the robot's own arm when the segmenter was this unsure of it and
#: this share of it lies on the robot's outline in the picture (a block under an open gripper
#: lies on that outline too, but is found with a high score).
ROBOT_MASK_SCORE = 0.5
ROBOT_MASK_SHARE = 0.5
#: ... and a measured centre this far outside the table top is not an object on the table.
OFF_TABLE_M = 0.02
#: The robot is in front of part of an object when this share of the rim just outside its mask
#: (RIM_PX wide) lies on the robot's outline.
HIDDEN_RIM_SHARE = 0.15
RIM_PX = 3
#: Two cameras whose masks fit the measured solid less well than this (F1) agree only roughly:
#: over 260 objects the height was then off by 7 mm at the median and 35 mm at the worst tenth,
#: against 3 and 15 above it.
ROUGH_MATCH = 0.9
PROBE_REACH_PX = 2.5
PROBE_TABLE_SHARE = 0.25
#: ``move_pose`` may take the half-turned pose (fingers swapped) only with a gripper this open.
OPEN_FOR_HALF_TURN = 0.9
#: A gripper closed on nothing reads an opening of 0.0 (448 closes in the sweeps read under
#: 0.0025 and six more under 0.01); after a close, an opening above this means the fingers
#: stopped on something.  It was 0.05 once: a coin, a key or a mug's handle stops them between
#: 0.01 and 0.05, and 47 such closes were reported as holding nothing.
HOLD_MIN_OPENING = 0.01
#: The width of what is held at a measured opening, metres: GRIP_ZERO_M + GRIP_SPAN_M x
#: opening.  Fitted in the simulator to cubes of 3.0 and 3.5 cm held across two faces
#: (openings 0.254 and 0.300) and across the diagonal (0.368 and 0.433) and to an 8 cm bottle
#: (0.711): all five within 0.5 mm.  The fingers' travel in the URDF, 0.088 m, is not the
#: span: with it a 3.5 cm cube read 2.6 cm.
GRIP_ZERO_M = 0.0023
GRIP_SPAN_M = 0.1091


# ---------------------------------------------------------------------------
# observation and action plumbing
# ---------------------------------------------------------------------------


def _obs(primitives: Any) -> dict[str, Any]:
    obs = primitives.env.get_obs()
    primitives._last_obs = obs
    return obs


def _joints(state: dict[str, Any], arm: str) -> list[float]:
    return [float(v) for v in state[f"{arm}_arm_joint_state"]]


def _opening(state: dict[str, Any], arm: str) -> float:
    value = state.get(f"{arm}_ee_joint_state")
    for _ in range(4):
        if value is None or isinstance(value, (int, float)):
            break
        try:
            value = next(iter(value))
        except (TypeError, StopIteration):
            break
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _command(gripper: Any) -> float | None:
    """1 (close) -> 0.0, -1 (open) -> 1.0, 0 / None (keep) -> None."""

    if gripper is None:
        return None
    g = float(gripper)
    if g > 0:
        return 0.0
    if g < 0:
        return 1.0
    return None


def _joint_hold(primitives: Any, state: dict[str, Any]) -> dict[str, Any]:
    """Episode-local references; feedback must not move an inactive arm's target."""
    hold = getattr(primitives, "_joint_hold", None)
    if hold is None:
        hold = {"targets": {a: _joints(state, a) for a in ARMS}, "steps": 0}
        primitives._joint_hold = hold
    return hold


def _joint_motion(function):
    """Latch achieved joints after explicit motion, including blocked/cancelled moves.

    The other arm retains its reference across tools. A blocked arm must not keep
    pushing toward its unreachable target while a subsequent tool moves the other.
    """
    signature = inspect.signature(function)

    @wraps(function)
    def wrapped(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        primitives, arm = bound.arguments["primitives"], bound.arguments["arm"]
        if arm not in (*ARMS, "both"):
            return function(*args, **kwargs)
        hold = _joint_hold(primitives, _obs(primitives)["state"])
        steps = hold["steps"]
        scene_guard = bound.arguments.get("scene_guard")
        if scene_guard is not None:
            primitives._hang_mugs_scene = scene_guard
        try:
            return function(*args, **kwargs)
        except Exception as exc:
            if scene_guard is not None and type(exc).__name__ == "SceneCollision":
                state = _obs(primitives)["state"]
                for name in ARMS:
                    hold["targets"][name] = _joints(state, name)
                current = _pose_summary(arm, _joints(state, arm)) if arm in ARMS else None
                return dict(
                    arm=arm,
                    reached=False,
                    ik_error=str(exc),
                    blocked=False,
                    failure_reason="estimated_scene_collision",
                    steps_used=hold["steps"] - steps,
                    final_xyz=current["xyz"] if current else None,
                    dist_to_target_m=9.0,
                    orientation_error_deg=180.0,
                    holding=False,
                    opening=_opening(state, arm) if arm in ARMS else 0.0,
                    note=str(exc),
                )
            raise
        finally:
            if scene_guard is not None:
                primitives._hang_mugs_scene = None
            if hold["steps"] != steps:
                state = _obs(primitives)["state"]
                for name in ARMS if arm == "both" else (arm,):
                    hold["targets"][name] = _joints(state, name)

    return wrapped


def _act(
    primitives: Any,
    state: dict[str, Any],
    joints: dict[str, Sequence[float]],
    grips: dict[str, float | None],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """One native action: the arms named in ``joints`` to those angles, the others held."""

    hold = _joint_hold(primitives, state)
    action: dict[str, list[float]] = {}
    for arm in ARMS:
        if arm in joints:
            hold["targets"][arm] = [float(v) for v in joints[arm]]
        action[f"{arm}_arm_joint_state"] = list(hold["targets"][arm])
        g = grips.get(arm)
        if g is None:
            g = _keep(primitives, state, arm)
        _remember(primitives, arm, g)
        action[f"{arm}_ee_joint_state"] = [float(g)]
    scene = getattr(primitives, "_hang_mugs_scene", None)
    if scene is not None:
        from .hang_mugs_collision import SceneCollision, validate_motion

        why = validate_motion(
            state,
            {a: action[a + "_arm_joint_state"] for a in ARMS},
            scene,
            {a: action[a + "_ee_joint_state"][0] for a in ARMS},
        )
        if why:
            raise SceneCollision(why)
    hold["steps"] += 1
    _obs_step, _reward, _done, info = primitives.env.step(action)
    obs = _obs(primitives)
    return obs["state"], (info.get("status") or {}) if isinstance(info, dict) else {}


def _remember(primitives: Any, arm: str, command: float) -> None:
    commands = getattr(primitives, "_grip_commands", None)
    if commands is None:
        commands = {}
        try:
            primitives._grip_commands = commands
        except AttributeError:  # an object that takes no attributes: KEEP measures, as before
            return
    commands[arm] = float(command)


def _keep(primitives: Any, state: dict[str, Any], arm: str) -> float:
    """The opening to command for a gripper that keeps what it has.

    The last command again, not the measured opening: commanding the opening a held object
    leaves takes the squeeze off (a held object was lost after the OTHER arm's motions 9.6 % of
    the time, after its own 6.1 %).  Unless the gripper is no longer where that command put it
    (the VLA moved it in between): closed further than commanded -> keep it closed; opened
    further -> follow it.
    """

    measured = _opening(state, arm)
    last = (getattr(primitives, "_grip_commands", None) or {}).get(arm)
    if last is None:
        return measured
    if last <= 0.05:  # last told to close
        return 0.0 if measured < 0.95 else measured
    if abs(measured - last) <= 0.08:
        return last
    return 0.0 if measured < last else measured


def _spent(status: dict[str, Any]) -> bool:
    try:
        return int(status.get("step", 0)) >= int(status.get("step_limit", 1 << 30))
    except (TypeError, ValueError):
        return False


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
# motion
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


def _joint_path_clear(
    arm: str,
    q0: Sequence[float],
    q1: Sequence[float],
    *,
    tip_offset: float = kin.TIP_OFFSET,
    table_clearance: float = 0.002,
) -> bool:
    a, b = np.asarray(q0, float), np.asarray(q1, float)
    return all(
        not kin.clearance_violations(
            arm, a + (b - a) * t, tip_offset=tip_offset, table_clearance=table_clearance
        )
        for t in np.linspace(0, 1, 11)[1:]
    )


def _pose_of(arm: str, q: Sequence[float]) -> np.ndarray:
    """The grasp-point pose (rotation of link6, position of the grasp point) of joints ``q``."""

    t = kin.fk(arm, q)
    out = np.eye(4)
    out[:3, :3] = t[:3, :3]
    out[:3, 3] = kin.tcp(t)
    return out


def _plan(
    arm: str,
    q: Sequence[float],
    target: np.ndarray,
    path: str,
    start_joints,
    step_rad: float = JOINT_STEP_RAD,
    collision_guard: bool = False,
) -> tuple[list, str | None, str | None, str | None]:
    """(joint waypoints, the path taken, why nothing can be done, a note) for one target pose.

    The pose itself is solved first, so a refusal says whether the TARGET is out of reach or
    only the straight line to it.  A target missed by at most NEAR_M / NEAR_DEG is replaced by
    the closest reachable pose, and the note says so.
    """
    kin_kw = (
        dict(tip_offset=0.15757, table_clearance=0.0002, pos_tol=0.0005, rot_tol_deg=0.5)
        if collision_guard
        else {}
    )
    clr_kw = dict(tip_offset=0.15757, table_clearance=0.0002) if collision_guard else {}

    res = kin.best_solution(arm, target, q, extra_seeds=[start_joints[arm]], **kin_kw)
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
        ways, why = kin.line_path(arm, q, goal, **kin_kw)
        if why is None:
            return _followable(q, ways, step_rad), "line", None, note
        if path == "line":
            return [], "line", why + " (the target itself is reachable: path='auto' swings)", None
    if not _joint_path_clear(arm, q, res.q, **clr_kw):
        return [], "joint", "the joint-space swing to this pose passes through the table", None
    return _followable(q, [res.q], step_rad), "joint", None, note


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


def _followable(
    q: Sequence[float], ways: Sequence[Sequence[float]], step_rad: float = JOINT_STEP_RAD
) -> list[list[float]]:
    """Waypoints split into steps the simulator can follow in one action each.

    It turns a joint about 0.2 rad per action; an arm that then falls behind its waypoints is
    one that something stopped.
    """

    out: list[list[float]] = []
    a = np.asarray(q, float)
    for way in ways:
        b = np.asarray(way, float)
        n = max(1, math.ceil(float(np.max(np.abs(b - a))) / step_rad))
        out.extend(list(a + (b - a) * (i / n)) for i in range(1, n + 1))
        a = b
    return out


def _precision_plan(
    arm, q, target, path, start_joints, pos_tol, rot_tol, step_rad: float = JOINT_STEP_RAD
):
    """Plan against the requested pose; never substitute a nearby pose.

    Aim inside the requested tolerance to leave tracking margin. Failure to
    find an IK solution is reported as a solver failure, not proof of physical
    unreachability. Clearance checks here cover the modeled robot/table only.
    """
    res = kin.best_solution(arm, target, q, extra_seeds=[start_joints[arm]],
                            pos_tol=min(.002, pos_tol / 2),
                            rot_tol_deg=min(1., rot_tol / 2))
    if res.collides or res.pos_err_m > pos_tol or res.rot_err_deg > rot_tol:
        # The tighter solve is a preference for tracking margin, not the
        # acceptance contract. solve() preserves legacy approximate solutions
        # unless its bounded refinement meets the supplied tolerances. Retry
        # with the caller's tolerances so a valid bounded candidate is retained.
        # Target, joint limits, clearance, path and measured arrival checks stay
        # unchanged; no fallback is used by legacy non-precision calls.
        res = kin.best_solution(arm, target, q, extra_seeds=[start_joints[arm]],
                                pos_tol=pos_tol, rot_tol_deg=rot_tol)
    info = dict(ik_position_error_m=res.pos_err_m, ik_orientation_error_deg=res.rot_err_deg)
    if res.collides:
        info["failure_reason"] = "planned_collision"
        return [], None, "no collision-free IK solution found (robot/table clearance)", None, info
    if res.pos_err_m > pos_tol or res.rot_err_deg > rot_tol:
        info["failure_reason"] = "ik_tolerance_unmet"
        return [], None, ("no IK solution within requested precision; best residual "
                         f"{res.pos_err_m:.6f} m / {res.rot_err_deg:.4f} deg"), None, info
    if path in ("line", "auto"):
        ways, why = kin.line_path(arm, q, target, pos_tol=pos_tol, rot_tol_deg=rot_tol)
        if why is None:
            return _followable(q, ways, step_rad), "line", None, None, info
        if path == "line":
            info["failure_reason"] = "path_unavailable"
            return [], None, why, None, info
    if not _joint_path_clear(arm, q, res.q):
        info["failure_reason"] = "planned_collision"
        return [], None, "the joint-space swing passes through the table", None, info
    return _followable(q, [res.q], step_rad), "joint", None, None, info


def _precision_settle(
    primitives,
    state,
    status,
    arm,
    final_q,
    grip,
    target,
    pos_tol,
    rot_tol,
    min_improve: float = 0.0001,
    stall_limit: int = 12,
):
    """Keep the joint target until observed TCP meets the requested precision.

    A full window without measurable improvement returns an explicit tracking
    failure. This is not a collision sensor and must not be labeled confirmed
    contact. Cancellation and the native episode budget always take precedence.
    """
    steps, stalled = 0, 0
    best = math.inf
    while True:
        primitives._check_cancelled()
        now = kin.fk(arm, _joints(state, arm))
        dist = float(np.linalg.norm(kin.tcp(now) - target[:3, 3]))
        turn = kin.rotation_error(now[:3, :3], target[:3, :3])
        if dist <= pos_tol and turn <= rot_tol:
            return state, status, steps, None
        if _spent(status):
            return state, status, steps, "budget_exhausted"
        score = max(dist / pos_tol, turn / rot_tol)
        if score < best - min_improve:
            best, stalled = score, 0
        else:
            stalled += 1
        if stalled >= stall_limit:
            return state, status, steps, "tracking_stalled"
        state, status = _act(primitives, state, {arm: final_q}, {arm: grip})
        steps += 1


@_joint_motion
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
    position_tolerance_m: float | None = None,
    orientation_tolerance_deg: float | None = None,
    scene_guard: dict | None = None,
    collision_guard: bool = False,
) -> dict[str, Any]:
    """Move one arm's grasp point to ``xyz`` and an orientation: the tool behind ``move_to``.

    ``pitch`` / ``yaw`` / ``roll`` in degrees (:mod:`.robodojo_kinematics`); an angle left None
    keeps its current value, so a plain position move no longer turns the wrist.  The two
    fingers are interchangeable, so the target turned half a turn about the pointing axis is
    tried too and the one needing less joint travel is taken.  ``path``: ``"line"`` moves the
    grasp point along a straight line (waypoints every 2.5 cm or 8 degrees, each solved from the
    last), ``"joint"`` swings the joints straight to the solution, ``"auto"`` takes the line and
    falls back to the swing when the line cannot be followed.  Nothing moves when the target is
    out of reach or the motion would take the arm into the table: the result says why.
    Explicit pose tolerances enable precise planning and TCP settling against the original
    requested pose, without near-pose or empty-gripper half-turn substitutions. An omitted
    tolerance uses the legacy arrival threshold for that component. Tracking stalls, budget
    exhaustion and planning failures return reached=False with failure_reason.
    """

    precision = position_tolerance_m is not None or orientation_tolerance_deg is not None
    pos_tol = ARRIVE_M if position_tolerance_m is None else position_tolerance_m
    rot_tol = ARRIVE_DEG if orientation_tolerance_deg is None else orientation_tolerance_deg
    try:
        pos_tol, rot_tol = float(pos_tol), float(rot_tol)
    except (TypeError, ValueError):
        return {"error": "pose tolerances must be finite positive numbers"}
    if not (math.isfinite(pos_tol) and pos_tol > 0 and math.isfinite(rot_tol) and rot_tol > 0):
        return {"error": "pose tolerances must be finite positive numbers"}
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
    state = _obs(primitives)["state"]
    q = _joints(state, arm)
    start = _tcp(arm, q)
    target, want = _target(arm, q, xyz, pitch, yaw, roll)
    flipped, _ = _target(arm, q, xyz, want[0], want[1], want[2] + 180.0)
    # The fingers are interchangeable only while they hold nothing: with an object in the hand
    # the half-turned pose turns the object (172 of 3373 moves made holding something arrived
    # turned 180 degrees: pours tipped the wrong way, a laptop stood up upside down).
    empty = _opening(state, arm) >= OPEN_FOR_HALF_TURN and grip != 0.0
    options = []
    first_why: str | None = None
    first_info = {}
    arm_holding = bool(scene_guard is not None and arm in (scene_guard.get("held") or {}))
    travel_step = (
        0.18
        if (
            scene_guard is not None
            and not arm_holding
            and scene_guard.get("phase") not in ("insert", "seat")
        )
        else JOINT_STEP_RAD
    )
    for t in (target, flipped) if empty and not precision else (target,):
        if precision:
            ways, taken, why, note, info = _precision_plan(
                arm, q, t, path, start_joints, pos_tol, rot_tol, step_rad=travel_step
            )
        else:
            ways, taken, why, note = _plan(
                arm, q, t, path, start_joints, step_rad=travel_step, collision_guard=collision_guard
            )
            info = {}
        if why is None and collision_guard:
            from .robodojo_collision import validate_motion as validate_static_motion

            guarded = validate_static_motion(
                state, arm, ways, getattr(primitives, "_grip_commands", {}) or {}, grip
            )
            if guarded:
                first_why = guarded
                continue
        if why is None and scene_guard is not None:
            from .hang_mugs_collision import validate_motion as validate_scene_motion

            predicted = dict(state)
            for way in ways:
                why = validate_scene_motion(
                    predicted,
                    {arm: way},
                    scene_guard,
                    {**(getattr(primitives, "_grip_commands", {}) or {}), arm: grip},
                )
                if why:
                    break
                predicted[arm + "_arm_joint_state"] = list(way)
            if why:
                info["failure_reason"] = "estimated_scene_collision"
        if why is None:
            travel = float(np.sum(np.abs(np.asarray(ways[-1]) - np.asarray(q))))
            # an exact solution beats a near miss
            options.append((note is not None, travel, ways, taken, t, note, info))
        elif first_why is None or first_why.startswith("out of reach"):
            first_why = why
            first_info = info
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
    if precision:
        result.update(position_tolerance_m=pos_tol, orientation_tolerance_deg=rot_tol, target_xyz=list(xyz))
    if not options:
        result.update(first_info)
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
    _near, _travel, ways, taken, goal, note, info = min(options, key=lambda o: (o[0], o[1]))
    result.update(info)
    result["path"] = taken
    if goal is flipped:
        half = (
            "took the pose turned half a turn about the pointing direction (the empty "
            "fingers are interchangeable): yaw / roll read 180 off"
        )
        note = f"{note}; {half}" if note else half
    if note:
        result["note"] = note
    steps = 0
    status: dict[str, Any] = {}
    for way in ways:
        primitives._check_cancelled()
        state, status = _act(primitives, state, {arm: way}, {arm: grip})
        steps += 1
        if _spent(status):
            break
    final_q = ways[-1]
    failure_reason = None
    if precision:
        planned_pose = kin.fk(arm, final_q)
        result.update(ik_position_error_m=float(np.linalg.norm(kin.tcp(planned_pose) - target[:3, 3])),
                      ik_orientation_error_deg=kin.rotation_error(planned_pose[:3, :3], target[:3, :3]))
        settle_kw = (
            dict(min_improve=0.0005, stall_limit=6) if scene_guard is not None else {}
        )
        state, status, extra_steps, failure_reason = _precision_settle(
            primitives, state, status, arm, final_q, grip, target, pos_tol, rot_tol, **settle_kw
        )
        steps += extra_steps
    else:
        settle_tol = 0.002 if collision_guard else 0.01
        for _ in range(SETTLE_ACTIONS):
            if _spent(status):
                break
            err = max(abs(a - b) for a, b in zip(_joints(state, arm), final_q, strict=True))
            if err < settle_tol:
                break
            primitives._check_cancelled()
            state, status = _act(primitives, state, {arm: final_q}, {arm: grip})
            steps += 1
    q_now = _joints(state, arm)
    now = _pose_summary(arm, q_now)
    dist = float(np.linalg.norm(np.asarray(kin.tcp(kin.fk(arm, q_now))) - np.asarray(xyz)))
    turn = kin.rotation_error(kin.fk(arm, q_now)[:3, :3], goal[:3, :3])
    result.update(
        final_xyz=now["xyz"],
        final_angles={k: now[k] for k in ("pitch", "yaw", "roll")},
        dist_to_target_m=round(dist, 4),
        orientation_error_deg=round(turn, 1),
        reached=bool(dist <= pos_tol and turn <= rot_tol),
        steps_used=steps,
        ik_error=None,
    )
    # behind the planned pose by more than a few mm: a joint lag of 0.03 rad is already ~1 cm
    # at the grasp point (a press stalled 1.5 cm short read as no lag at all)
    planned = kin.tcp(kin.fk(arm, final_q))
    lag_m = float(np.linalg.norm(np.asarray(kin.tcp(kin.fk(arm, q_now))) - planned))
    if precision:
        result.update(failure_reason=failure_reason, tracking_position_error_m=lag_m,
                      tracking_orientation_error_deg=kin.rotation_error(
                          kin.fk(arm, q_now)[:3, :3], kin.fk(arm, final_q)[:3, :3]),
                      dist_to_target_m=dist, orientation_error_deg=turn,
                      final_xyz=[float(v) for v in kin.tcp(kin.fk(arm, q_now))])
        # Do not equate a servo plateau with a proven physical collision.
        if failure_reason == "tracking_stalled":
            result["note"] = "joint tracking stalled; contact or actuator limits are possible, not confirmed"
    elif lag_m > 0.005 and not _spent(status):
        result["blocked"] = "the arm stopped short of the planned pose: something is in the way"
    return result


def grip(
    primitives: Any,
    arm: str = "right",
    gripper: float = 1,
    opening: float | None = None,
    scene_guard: dict | None = None,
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
        command = opening
    state = _obs(primitives)["state"]
    before = _opening(state, arm)
    steps = 0
    status: dict[str, Any] = {}
    last = before
    if scene_guard is not None:
        primitives._hang_mugs_scene = scene_guard
    try:
        for _ in range(GRIP_MAX_ACTIONS):
            primitives._check_cancelled()
            state, status = _act(primitives, state, {}, {arm: command})
            steps += 1
            now = _opening(state, arm)
            if steps >= 2 and abs(now - last) < GRIP_STILL:
                break
            last = now
            if _spent(status):
                break
    except Exception as exc:
        if scene_guard is not None and type(exc).__name__ == "SceneCollision":
            state = _obs(primitives)["state"]
            current = _pose_summary(arm, _joints(state, arm))
            return dict(
                arm=arm,
                reached=False,
                ik_error=str(exc),
                blocked=False,
                failure_reason="estimated_scene_collision",
                steps_used=steps,
                final_xyz=current["xyz"],
                dist_to_target_m=9.0,
                orientation_error_deg=180.0,
                holding=False,
                opening=_opening(state, arm),
                note=str(exc),
            )
        raise
    finally:
        if scene_guard is not None:
            primitives._hang_mugs_scene = None
    measured = _opening(state, arm)
    closing = command == 0.0
    holding = bool(closing and measured > HOLD_MIN_OPENING)
    width = GRIP_ZERO_M + GRIP_SPAN_M * measured if holding else 0.0
    return {
        "arm": arm,
        "gripper": "closed" if closing else "open",
        "opening": round(measured, 3),
        "opening_before": round(before, 3),
        "holding": holding,
        "width_m": round(width, 4) if closing else None,
        "steps_used": steps,
        "status": {k: status[k] for k in ("step", "step_limit") if k in status},
    }


@_joint_motion
def home(
    primitives: Any,
    start_joints: dict[str, list[float]],
    arm: str = "both",
    tol: float = HOME_TOL_RAD,
    max_steps: int = HOME_MAX_ACTIONS,
    lift: bool = True,
    scene_guard: dict | None = None,
) -> dict[str, Any]:
    """Drive one arm or both back to ``start_joints``: the tool behind ``robo.home``.

    With ``lift``, an arm away from its start whose grasp point is below HOME_LIFT_BELOW first
    goes straight up by HOME_LIFT_M (or less, where the line ends sooner), orientation kept.

    The same joint action as ``move_pose``, the other arm held where it is and each gripper
    commanded its measured opening, with the joint target given instead of solved for.  The
    simulator moves a joint about 0.2 rad in one action: a return from a short reach took 5,
    and of 135 returns in one sweep half were still under way after 10 (the limit then).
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

    state = _obs(primitives)["state"]
    error = error_of(state)
    steps_used = 0
    status: dict[str, Any] = {}
    lifted: dict[str, float] = {}
    for name in arms if lift and error > tol else ():
        q = _joints(state, name)
        if max(abs(a - b) for a, b in zip(q, start_joints[name], strict=True)) <= tol:
            continue
        pose = _pose_of(name, q)
        if pose[2, 3] >= HOME_LIFT_BELOW:
            continue
        for dz in (HOME_LIFT_M, HOME_LIFT_M * 2 / 3, HOME_LIFT_M / 3):
            up = pose.copy()
            up[2, 3] += dz
            ways, why = kin.line_path(name, q, up)
            if why is None:
                for way in _followable(q, ways):
                    primitives._check_cancelled()
                    state, status = _act(primitives, state, {name: way}, {})
                    steps_used += 1
                    if _spent(status):
                        break
                lifted[name] = round(dz, 3)
                break
        if _spent(status):
            break
    error = error_of(state)
    swing = 0
    if scene_guard is not None:
        max_steps = max(max_steps, 45)
        from .hang_mugs_collision import SceneCollision, bases_from_joints, check_pose
    while error > tol and swing < max_steps and not _spent(status):
        primitives._check_cancelled()
        goals = {name: start_joints[name] for name in arms}
        if scene_guard is not None:
            cur_joints = {a: _joints(state, a) for a in ARMS}
            cur_gap, _ = check_pose(
                state,
                cur_joints,
                scene_guard,
                bases_from_joints(state),
                getattr(primitives, "_grip_commands", {}) or {},
            )
            held_map = scene_guard.get("held") or {}
            any_held = any(name in held_map for name in arms)
            max_inc = 0.10 if any_held else (0.20 if cur_gap >= 0.05 else (0.14 if cur_gap >= 0.025 else 0.10))
            for name in arms:
                current = np.asarray(cur_joints[name])
                delta = np.asarray(start_joints[name]) - current
                goals[name] = (current + delta / max(1.0, float(np.max(np.abs(delta))) / max_inc)).tolist()
            try:
                state, status = _act(primitives, state, goals, {})
            except SceneCollision:
                if max_inc <= 0.10:
                    raise
                for name in arms:
                    current = np.asarray(cur_joints[name])
                    delta = np.asarray(start_joints[name]) - current
                    goals[name] = (current + delta / max(1.0, float(np.max(np.abs(delta))) / 0.10)).tolist()
                state, status = _act(primitives, state, goals, {})
        else:
            state, status = _act(primitives, state, goals, {})
        steps_used += 1
        swing += 1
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
# perception
# ---------------------------------------------------------------------------


def _on_robot(state: dict[str, Any], points: np.ndarray, radius: float = 0.045) -> np.ndarray:
    """Which world points lie on either arm: within ``radius`` of its links (base to the tips),
    on the rail of its gripper or on one of its fingers, wherever those stand open."""

    hit = np.zeros(len(points), dtype=bool)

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
        opening = min(max(_opening(state, arm), 0.0), 1.0)
        for sign in (1.0, -1.0):
            off = side * sign * (FINGER_CLOSED_M + FINGER_TRAVEL_M * opening)
            hit |= near(
                origin + forward * FINGER_FROM_M + off,
                origin + forward * kin.TIP_OFFSET + off,
                FINGER_RADIUS_M,
            )
    return hit


def _camera(obs: dict[str, Any], camera: str) -> dict[str, Any] | None:
    return (obs.get("vision") or {}).get(camera)


def depth_image(cam: dict[str, Any]) -> np.ndarray | None:
    """A camera's depth along its optical axis, metres (H x W), or None when it has none.

    RoboDojo's simulator gives it as ``depth`` (float metres; RPent's bridge calls the same
    array ``distance_to_image_plane``) or as ``approximate_depth`` (whole millimetres, the
    form its released data has), whichever its configuration switches on.
    """

    for key, scale in (
        ("distance_to_image_plane", 1.0),
        ("depth", 1.0),
        ("approximate_depth", 1e-3),
    ):
        raw = cam.get(key)
        if raw is None:
            continue
        depth = np.asarray(raw)
        scale = 1e-3 if depth.dtype.kind in "iu" else scale  # integers are millimetres
        depth = depth.astype(np.float64) * scale
        return depth[..., 0] if depth.ndim == 3 else depth
    return None


def extrinsic_of(cam: dict[str, Any]) -> Any:
    """A camera's pose in the world (4 x 4): RoboDojo names it ``extrinsic_matrix``,
    XPolicyLab's observation format ``extrinsics_matrix``."""

    pose = cam.get("extrinsic_matrix")
    return cam.get("extrinsics_matrix") if pose is None else pose


def world_points(
    cam: dict[str, Any], rows: np.ndarray, cols: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """World points of pixels through the depth image, and which pixels had a valid depth.

    The same projection as RPent's ``back_project``: Isaac cameras look along -Z and the
    depth (``distance_to_image_plane``) is along the optical axis.
    """

    depth = depth_image(cam)
    if depth is None:
        raise KeyError("no depth image in the observation")
    k = np.asarray(cam["intrinsic_matrix"], dtype=np.float64)
    t = np.asarray(extrinsic_of(cam), dtype=np.float64)
    d = depth[rows, cols]
    valid = np.isfinite(d) & (d > 0)
    r, c, d = rows[valid], cols[valid], d[valid]
    fx, fy, cx, cy = k[0, 0], k[1, 1], k[0, 2], k[1, 2]
    p = np.stack([(c - cx) / fx * d, -(r - cy) / fy * d, -d, np.ones_like(d)])
    return (t @ p)[:3].T, valid


def _cells(xy: np.ndarray, cell: float = FOOTPRINT_CELL_M) -> np.ndarray:
    """One point per occupied grid cell (the mean of the points in it): the footprint with
    the same weight everywhere."""

    _, cell_of, count = np.unique(
        np.floor(xy / cell).astype(np.int64), axis=0, return_inverse=True, return_counts=True
    )
    cell_of = cell_of.reshape(-1)
    sums = np.stack([np.bincount(cell_of, weights=xy[:, i]) for i in (0, 1)], axis=1)
    return sums / count[:, None]


def _footprint(xy: np.ndarray) -> tuple[float, float, float, np.ndarray]:
    """A footprint's rectangle: the heading of its long side (degrees from +x, -90 .. 90), its
    length and width, and its centre.

    Every occupied cell counts once, so the answer does not depend on how densely each part
    of the object was seen.  A footprint clearly longer one way lies along its principal
    axes (a T, a hammer, a shoe: their smallest rectangle can sit askew).  A square or a
    circle has no principal axis: there the rectangle of least area over all headings is
    taken, which finds the sides of a square.
    """

    cells = _cells(xy)
    trim = [FOOTPRINT_TRIM, 100.0 - FOOTPRINT_TRIM]

    def extents(deg: float) -> tuple[float, float, float, float, float, np.ndarray, np.ndarray]:
        a = math.radians(deg)
        u = np.array([math.cos(a), math.sin(a)])
        v = np.array([-u[1], u[0]])
        (ul, uh), (vl, vh) = np.percentile(cells @ u, trim), np.percentile(cells @ v, trim)
        return float((uh - ul) * (vh - vl)), ul, uh, vl, vh, u, v

    spread, axes = np.linalg.eigh(np.cov((cells - cells.mean(axis=0)).T))
    if spread[1] >= LONG_FOOTPRINT * max(float(spread[0]), 1e-12):
        heading = math.degrees(math.atan2(axes[1, 1], axes[0, 1]))
    else:
        coarse = min(np.arange(0.0, 90.0, 2.0), key=lambda d: extents(d)[0])
        heading = min(np.arange(coarse - 2.0, coarse + 2.01, 0.25), key=lambda d: extents(d)[0])
    _, ul, uh, vl, vh, u, v = extents(heading)
    centre = u * (ul + uh) / 2 + v * (vl + vh) / 2
    length, width = uh - ul, vh - vl
    if width > length:
        length, width, heading = width, length, heading + 90.0
    return (heading + 90.0) % 180.0 - 90.0, float(length), float(width), centre


def _far_side(pts: np.ndarray) -> np.ndarray:
    """Footprint points (N x 2) of what the camera cannot see of a round object.

    A camera sees the near half of an upright bottle, cup or doll, so its visible points end
    at the middle and their footprint sits towards the camera: against the scenes' true poses
    the centre of an upright bottle was 6 to 14 mm off and its far edge up to 2 cm short.
    Each horizontal slice whose visible points lie on a circular arc is completed to the full
    circle, provided the circles of the object share one upright axis.  Flat-sided objects are
    left alone: their slices are not arcs, and their tops, which the camera does see, cover
    them.  So is a rounded body that is not round about an upright axis.
    """

    circles = []
    for low in np.arange(kin.TABLE_Z + 0.004, float(pts[:, 2].max()), SLICE_M):
        xy = pts[(pts[:, 2] >= low) & (pts[:, 2] < low + SLICE_M), :2]
        if len(xy) < 15:
            continue
        # algebraic circle fit: |p|^2 = 2 c.p + (r^2 - |c|^2)
        sol, *_ = np.linalg.lstsq(np.c_[2 * xy, np.ones(len(xy))], (xy**2).sum(axis=1), rcond=None)
        centre = sol[:2]
        radius = math.sqrt(max(float(sol[2] + centre @ centre), 0.0))
        if not ROUND_MIN_RADIUS_M <= radius <= ROUND_MAX_RADIUS_M:
            continue
        rms = float(np.sqrt(((np.linalg.norm(xy - centre, axis=1) - radius) ** 2).mean()))
        angles = np.sort(np.arctan2(xy[:, 1] - centre[1], xy[:, 0] - centre[0]))
        gaps = np.diff(np.r_[angles, angles[0] + 2 * math.pi])
        arc = 360.0 - math.degrees(float(gaps.max()))  # what the points cover of the circle
        if rms <= ROUND_FIT * radius and arc >= ROUND_MIN_ARC_DEG:
            circles.append((centre, radius))
    if len(circles) >= 3:
        # The slices of a round object share an axis: a circle off it is a misfit.  And when no
        # more than half of them share one, the object is not round about an upright axis: the
        # body of a piggy bank lying on its feet gave four circles, two of them alike, and the
        # two put 2 cm on its width.
        axis = np.median(np.array([c for c, _ in circles]), axis=0)
        alike = [(c, r) for c, r in circles if np.linalg.norm(c - axis) <= ROUND_AXIS_M]
        circles = alike if 2 * len(alike) > len(circles) else []
    turn = np.linspace(0.0, 2 * math.pi, 90, endpoint=False)
    ring = np.c_[np.cos(turn), np.sin(turn)]
    return np.vstack([c + r * ring for c, r in circles]) if circles else np.zeros((0, 2))


def object_geometry(points: np.ndarray) -> dict[str, Any] | None:
    """Extent, heading and heights of an object from its visible surface points (N x 3)."""

    pts = points[points[:, 2] > kin.TABLE_Z + 0.004]  # the table seen through gaps in the mask
    if len(pts) < 12:
        return None
    med = np.median(pts[:, :2], axis=0)
    spread = np.median(np.linalg.norm(pts[:, :2] - med, axis=1))
    keep = np.linalg.norm(pts[:, :2] - med, axis=1) <= max(4.0 * spread, 0.03)
    pts = pts[keep]  # pixels of other things at the mask's edge
    top = float(np.percentile(pts[:, 2], 97))
    low = float(pts[:, 2].min())
    standing = pts[pts[:, 2] > low + FOOT_M] if top - low > FOOT_MIN_HEIGHT_M else pts
    heading, length, width, mid = _footprint(np.vstack([standing[:, :2], _far_side(pts)]))
    across_heading = (heading + 180.0) % 180.0 - 90.0
    return {
        "center_xyz": [
            round(float(mid[0]), 4),
            round(float(mid[1]), 4),
            round((top + kin.TABLE_Z) / 2, 4),
        ],
        "top_z": round(top, 4),
        "height_m": round(top - kin.TABLE_Z, 4),
        "length_m": round(length, 4),
        "width_m": round(width, 4),
        "long_axis_deg": round(heading, 1),
        # pointing straight down, this yaw closes the fingers across the narrow side
        "grasp_yaw": round(across_heading, 1),
        "points": int(len(pts)),
    }


# ---------------------------------------------------------------------------
# perception without a depth image (RoboDojo's evaluation client sends none by default)
# ---------------------------------------------------------------------------

_WRISTS = {"cam_left_wrist": "left", "cam_right_wrist": "right"}


def colour_only(primitives: Any, cam: dict[str, Any] | None = None) -> bool:
    """Whether perception works from colour images alone.

    Always when the host says so (``primitives.colour_only``, which the host for RoboDojo's
    own evaluation client sets), and whenever the observation simply carries no depth image.
    """

    if getattr(primitives, "colour_only", False):
        return True
    if cam is None:
        return False
    return depth_image(cam) is None


def _shown(obs: dict[str, Any]) -> dict[str, Any]:
    """The robot state an observation's pictures show.

    RoboDojo's evaluation client before its commit 6e3190f hands out each picture one
    observation late: the state is the robot's now, the pictures are of the state before the
    last action (measured in that client: a wrist camera's picture fits the previous
    end-effector pose to a millimetre and the current one not at all while the arm moves).  A
    host that knows this puts the state the pictures belong to under ``image_state``; without
    it they are taken to be current.
    """

    shown = obs.get("image_state")
    return shown if isinstance(shown, dict) and shown else (obs.get("state") or {})


def _view(camera: str, state: dict[str, Any]) -> sight.View | None:
    """A camera's pose from the state alone: the head camera is fixed, a wrist camera rides on
    its arm's end-effector link."""

    if camera == "cam_head":
        return sight.head_view()
    arm = _WRISTS.get(camera)
    pose = state.get(f"{arm}_ee_pose") if arm else None
    if pose is None:
        return None
    return sight.wrist_view([float(v) for v in np.ravel(pose)[:7]])


def _scene(primitives: Any, obs: dict[str, Any]) -> dict[str, Any]:
    """What has been measured in the images of this observation (kept until they change)."""

    marks = []
    for name in sorted(obs.get("vision") or {}):
        color = (obs["vision"][name] or {}).get("color")
        if color is not None:
            marks.append(zlib.crc32(np.ascontiguousarray(np.asarray(color)[::8, ::8]).tobytes()))
    key = tuple(marks)
    scene = getattr(primitives, "_scene", None)
    if not isinstance(scene, dict) or scene.get("key") != key:
        scene = {"key": key, "regions": []}
        try:
            primitives._scene = scene
        except AttributeError:
            pass
    return scene


def _heights(primitives: Any) -> dict[str, tuple[float, str, float | None]]:
    known = getattr(primitives, "_measured_heights", None)
    if known is None:
        known = {}
        try:
            primitives._measured_heights = known
        except AttributeError:
            pass
    return known


def _behind_robot(mask: np.ndarray, outline: np.ndarray) -> bool:
    """Whether the robot's outline runs along the mask's edge: it then hides part of the object."""

    grown = mask.copy()
    for _ in range(RIM_PX):
        wider = grown.copy()
        wider[1:] |= grown[:-1]
        wider[:-1] |= grown[1:]
        wider[:, 1:] |= grown[:, :-1]
        wider[:, :-1] |= grown[:, 1:]
        grown = wider
    rim = grown & ~mask
    return bool(rim.any()) and float(outline[rim].mean()) >= HIDDEN_RIM_SHARE


def _measure_in_colour(
    primitives: Any,
    obs: dict[str, Any],
    camera: str,
    mask: np.ndarray,
    text_prompt: str | None,
    min_score: float,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """An object's geometry from its mask in ``camera`` and whatever the other cameras show of it.

    The other cameras are asked for the object twice: by the same words, and by the pixels
    where points of the first mask's rays fall in their image (:func:`.robodojo_sight.seeds`);
    :func:`.robodojo_sight.measure` takes of those masks the one that is the same object.
    Returns the geometry (``object_geometry`` of the surface points) and what was seen.
    """

    state = _shown(obs)
    vision = obs.get("vision") or {}
    seen: dict[str, Any] = {"views": 1}
    view = _view(camera, state)
    if view is None:
        return None, seen
    first = sight.Sight(view, mask)
    sam3 = getattr(primitives, "sam3_client", None)
    others = []
    spots = sight.seeds(first)
    for name in vision:
        if name == camera or sam3 is None:
            continue
        other = _view(name, state)
        color = (vision[name] or {}).get("color")
        if other is None or color is None:
            continue
        robot = sight.robot_pixels(other, state, own=_WRISTS.get(name))
        masks = []
        if text_prompt:
            res = sam3.segment(color, text_prompt=text_prompt, min_score=min_score)
            if res.found:
                masks.append(np.asarray(res.mask, dtype=bool))
        tried: list[tuple[int, int]] = []
        if len(spots):
            r, c, depth = other.project(spots)
            for ri, ci, di in zip(r, c, depth, strict=True):
                at = (int(round(float(ri))), int(round(float(ci))))
                inside = 0 <= at[0] < other.shape[0] and 0 <= at[1] < other.shape[1]
                if di <= 0.02 or not inside or robot[at]:
                    continue
                if any(abs(at[0] - a) + abs(at[1] - b) < SEED_APART_PX for a, b in tried):
                    continue
                if any(m[at] for m in masks):
                    continue  # the mask there is already a candidate
                tried.append(at)
                res = sam3.segment(color, point=[at[0], at[1]], min_score=min_score)
                if res.found:
                    masks.append(np.asarray(res.mask, dtype=bool))
        if masks:
            others.append([sight.Sight(other, m, robot) for m in masks])
    key = " ".join(str(text_prompt or "").lower().split())
    known = _heights(primitives).get(key) if key else None
    res = sight.measure(first, others, known=known)
    if res is None:
        return None, seen
    seen["views"] = int(res["views"])
    if res["views"] == 1 and not res.get("remembered"):
        # one camera, nothing to check it against: has the robot got in front of the object?
        outline = sight.robot_pixels(view, state, own=_WRISTS.get(camera), scale=1.0, between=False)
        if _behind_robot(np.asarray(mask, dtype=bool), outline):
            if res.get("outgrown"):
                # two cameras measured it taller than what shows now: the rest is behind the arm
                seen["hidden"] = (
                    "the robot's arm hides part of it now (move the arm away and locate again)"
                )
                return None, seen
            seen["guess"] = (
                "one camera sees it and the robot's arm is in front of part of it: its size and "
                "place may be off (move the arm away and locate again)"
            )
            points = np.asarray(res["points"], dtype=np.float64)
            return object_geometry(points), seen
    if res["views"] >= 2:
        rough = res["match"] is not None and res["match"] < ROUGH_MATCH
        if key and not rough:
            # only what the cameras agreed on well is kept: a rough reading (an object in the
            # gripper read as a column down to the table) would spoil every later one
            _heights(primitives)[key] = (float(res["height_m"]), str(res["kind"]), res["match"])
        if rough:
            seen["guess"] = (
                "the cameras agree only roughly: its height may be centimetres off "
                "(locate it again from above before a grasp)"
            )
    elif res.get("remembered"):
        seen["guess"] = "its height as measured before"
    else:
        seen["guess"] = (
            "one camera sees it: its height is a guess (locate it again from above before a grasp)"
        )
    points = np.asarray(res["points"], dtype=np.float64)
    _scene(primitives, obs)["regions"].append(
        {"camera": camera, "rows": res["rows"], "cols": res["cols"], "points": points}
    )
    return object_geometry(points), seen


def probe(primitives: Any, row: int, col: int, camera: str = "cam_head") -> dict[str, Any]:
    """The world point a pixel shows, without a depth image.

    The object under the pixel is segmented from that pixel and measured as ``locate`` measures
    one; the answer is where the pixel's ray meets it.  A pixel on nothing that stands out
    (the table, or something too flat to measure) is where its ray meets the table.
    """

    obs = _obs(primitives)
    cam = _camera(obs, camera)
    if cam is None:
        return {"error": f"camera {camera!r} not in observation"}
    color = cam.get("color")
    if color is None:
        return {"error": "camera color image missing"}
    state = _shown(obs)
    view = _view(camera, state)
    if view is None:
        return {"error": f"no pose for camera {camera!r} in the state"}
    row, col = int(row), int(col)
    if not (0 <= row < view.shape[0] and 0 <= col < view.shape[1]):
        return {
            "error": f"pixel [{row}, {col}] is outside the {view.shape[0]} x {view.shape[1]} image"
        }

    def answer(xyz: np.ndarray, surface: str) -> dict[str, Any]:
        depth = float(-((xyz - view.pos) @ view.rot)[2])
        return {
            "camera": camera,
            "pixel": [row, col],
            "world_xyz": [round(float(v), 4) for v in xyz],
            "depth_m": round(depth, 4),
            "surface": surface,
        }

    def on_table() -> dict[str, Any]:
        xy, ok = view.on_plane(np.array([row]), np.array([col]), kin.TABLE_Z)
        x, y = float(xy[0, 0]), float(xy[0, 1])
        on = kin.TABLE_X[0] - 0.01 <= x <= kin.TABLE_X[1] + 0.01
        on = on and kin.TABLE_Y[0] - 0.01 <= y <= kin.TABLE_Y[1] + 0.01
        if not ok[0] or not on:
            return {"error": "the pixel looks past the table: there is no depth image to say where"}
        return answer(np.array([x, y, kin.TABLE_Z]), "table")

    def in_region(region: dict[str, Any]) -> dict[str, Any] | None:
        if region["camera"] != camera or len(region["rows"]) == 0:
            return None
        gap = (region["rows"] - row) ** 2 + (region["cols"] - col) ** 2
        i = int(np.argmin(gap))
        if gap[i] > PROBE_REACH_PX**2:
            return None
        if gap[i] == 0:
            return answer(region["points"][i], "object")
        # between measured pixels: this pixel's own ray, as far out as its neighbour's point
        d = view.rays(np.array([row]), np.array([col]))[0]
        depth = float(-((region["points"][i] - view.pos) @ view.rot)[2])
        return answer(view.pos + d * depth, "object")

    scene = _scene(primitives, obs)
    for region in scene["regions"]:
        hit = in_region(region)
        if hit is not None:
            return hit
    for flat in scene.get("flat", ()):
        if flat["camera"] == camera and flat["mask"][row, col]:
            return on_table()
    sam3 = getattr(primitives, "sam3_client", None)
    if sam3 is None:
        return on_table()
    res = sam3.segment(color, point=[row, col], min_score=0.0)
    mask = np.asarray(res.mask, dtype=bool) if res.found else None
    if mask is None or not mask[row, col] or mask.sum() > PROBE_TABLE_SHARE * mask.size:
        if mask is not None and mask[row, col]:
            scene.setdefault("flat", []).append({"camera": camera, "mask": mask})
        return on_table()
    geo, _seen = _measure_in_colour(primitives, obs, camera, mask, None, 0.0)
    if geo is not None:
        hit = in_region(scene["regions"][-1])
        if hit is not None:
            return hit
    scene.setdefault("flat", []).append({"camera": camera, "mask": mask})
    return on_table()


probe._readonly = True  # type: ignore[attr-defined]


def back_project(primitives: Any, row: int, col: int, camera: str = "cam_head") -> dict[str, Any]:
    """The world point a pixel shows: through the depth image where there is one.

    With depth it is RPent's ``back_project`` (the same projection, the same answer and the
    same errors), for a host that runs without RPent; without depth it is :func:`probe`.
    """

    obs = _obs(primitives)
    cam = _camera(obs, camera)
    if cam is None:
        return {"error": f"camera {camera!r} not in observation"}
    if colour_only(primitives, cam):
        return probe(primitives, row, col, camera)
    depth = depth_image(cam)
    k = np.asarray(cam.get("intrinsic_matrix"), dtype=np.float64)
    t = np.asarray(extrinsic_of(cam), dtype=np.float64)
    if k.shape != (3, 3) or t.shape != (4, 4):
        return {"error": f"calibration missing/invalid: K={k.shape} T={t.shape}"}
    h, w = int(depth.shape[0]), int(depth.shape[1])
    row, col = int(row), int(col)
    if not (0 <= row < h and 0 <= col < w):
        return {"error": f"pixel out of range: row 0..{h - 1}, col 0..{w - 1}"}
    d = float(depth[row, col])
    if not math.isfinite(d) or d <= 0:
        return {"error": f"invalid depth at pixel: {d}"}
    points, _valid = world_points(cam, np.array([row]), np.array([col]))
    return {
        "camera": camera,
        "pixel": [row, col],
        "depth_m": round(d, 4),
        "world_xyz": [round(float(v), 4) for v in points[0]],
    }


back_project._readonly = True  # type: ignore[attr-defined]


def locate(
    primitives: Any,
    text_prompt: str,
    camera: str = "cam_head",
    min_score: float = 0.2,
) -> dict[str, Any]:
    """Segment an object by text and measure it in 3D from the depth image."""

    if not isinstance(text_prompt, str) or not text_prompt.strip():
        return {"error": "text_prompt must be a non-empty string"}
    obs = _obs(primitives)
    cam = _camera(obs, camera)
    if cam is None:
        return {"error": f"camera {camera!r} not in observation"}
    color = cam.get("color")
    if color is None:
        return {"error": "camera color image missing"}
    sam3 = getattr(primitives, "sam3_client", None)
    if sam3 is None:
        return {"error": "sam3_client not configured"}
    res = sam3.segment(color, text_prompt=text_prompt, min_score=float(min_score))
    if not res.found:
        return {"camera": camera, "found": False, "text_prompt": text_prompt}
    mask = np.asarray(res.mask, dtype=bool)
    rows, cols = np.nonzero(mask)
    out: dict[str, Any] = {
        "camera": camera,
        "found": True,
        "text_prompt": text_prompt,
        "score": round(float(res.score), 3),
        "area_px": int(mask.sum()),
        "centroid_rc": [int(rows.mean()), int(cols.mean())] if len(rows) else None,
    }
    if colour_only(primitives, cam):
        view = _view(camera, _shown(obs))
        if view is not None:
            outline = sight.robot_pixels(
                view, _shown(obs), own=_WRISTS.get(camera), scale=1.0, between=False
            )
            share = float(outline[mask].mean()) if mask.any() else 0.0
            if share > 0:
                out["robot_px_fraction"] = round(share, 3)
            if share >= ROBOT_MASK_SHARE and float(res.score) < ROBOT_MASK_SCORE:
                out["views"] = 1
                out["geometry_error"] = "the mask lies on the robot's own arm or gripper"
                return out
        geo, seen = _measure_in_colour(primitives, obs, camera, mask, text_prompt, float(min_score))
        out["views"] = seen["views"]
        if seen.get("guess"):
            out["height_guess"] = seen["guess"]
        if geo is None:
            out["geometry_error"] = (
                seen.get("hidden") or "too little of it above the table (flat, far or hidden)"
            )
            return out
        x, y = float(geo["center_xyz"][0]), float(geo["center_xyz"][1])
        if not (
            kin.TABLE_X[0] - OFF_TABLE_M <= x <= kin.TABLE_X[1] + OFF_TABLE_M
            and kin.TABLE_Y[0] - OFF_TABLE_M <= y <= kin.TABLE_Y[1] + OFF_TABLE_M
        ):
            out["geometry_error"] = "what the mask shows is not on the table"
            return out
        out.update(geo)
        return out
    try:
        points, _valid = world_points(cam, rows, cols)
    except Exception as exc:  # noqa: BLE001 - a missing depth image is a result, not a crash
        out["geometry_error"] = f"no depth: {exc}"
        return out
    on_robot = _on_robot(_shown(obs), points)
    if on_robot.any():
        out["robot_px_fraction"] = round(float(on_robot.mean()), 3)
        points = points[~on_robot]
    geo = object_geometry(points)
    if geo is None:
        out["geometry_error"] = (
            "the mask lies on the robot's own arm or gripper"
            if out.get("robot_px_fraction", 0) > 0.5
            else "too few points above the table (flat, far or hidden)"
        )
        return out
    out.update(geo)
    return out


#: Changes nothing in the scene: RPent's toolkit records no step after it (its ``readonly``).
locate._readonly = True  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# registration
# ---------------------------------------------------------------------------

def mug_release_plan(primitives, arm, scene_guard):
    from .hang_mugs_collision.release_planner import plan_release
    state=_obs(primitives)['state']
    return plan_release(state,arm,scene_guard,commands=getattr(primitives,'_grip_commands',{}))
mug_release_plan._readonly=True


def mug_hang_plan(primitives, arm, scene_guard, candidate_pegs=None):
    from .hang_mugs_collision.hang_planner import plan_hang
    state=_obs(primitives)['state']
    return plan_hang(state,arm,scene_guard,candidate_pegs=candidate_pegs,commands=getattr(primitives,'_grip_commands',{}))
mug_hang_plan._readonly=True


def held_mug_pose(primitives, model, arm, relative_R, relative_t, allow_single=False, single_min_iou=0.78, single_min_vis=0.48):
    from ..hang_mugs_held_pose import fit_held, project
    from ..hang_mugs_geometry import model as mug_model
    obs=_obs(primitives);state=obs["state"];viewstate=_shown(obs)
    name="cam_"+("right" if arm=="left" else "left")+"_wrist"
    view=_view(name,viewstate);color=(obs.get("vision",{}).get(name) or {}).get("color")
    if view is None or color is None:return dict(accepted=False,reason="current opposing wrist RGB unavailable",views=0)
    q=_joints(state,arm);T=kin.fk(arm,q);tcp=kin.tcp(T)
    # Store only public images/calibration/robot state. A moving holder or changed
    # prior starts a fresh observation sequence; the model never reads object truth.
    key=(int(model),arm,tuple(np.asarray(relative_R).ravel()),tuple(relative_t))
    cache=getattr(primitives,"_mug_wrist_views",None)
    if cache is None or cache['key']!=key or np.linalg.norm(cache['tcp']-tcp)>.002 or kin.rotation_error(cache['R'],T[:3,:3])>2.:
        cache=dict(key=key,tcp=tcp.copy(),R=T[:3,:3].copy(),views=[]);primitives._mug_wrist_views=cache
    cad=mug_model(int(model));Rw=T[:3,:3]@np.asarray(relative_R);tw=tcp+T[:3,:3]@np.asarray(relative_t)
    sam=getattr(primitives,'sam3_client',None)
    raw_snap=dict({k:np.array(v).copy() for k,v in viewstate.items() if k.endswith(('joint_state','ee_pose'))},_held_arm=arm)
    step=int(primitives.env.get_status().get('step',-1))

    def seg_crop(img, cam):
        if sam is None:return None
        uv,depth=project(cad['outline']@Rw.T+tw,cam[0],cam[1])
        lo=np.maximum(np.floor(uv.min(0)-60),[0,0]).astype(int);hi=np.minimum(np.ceil(uv.max(0)+60),[img.shape[1],img.shape[0]]).astype(int)
        if min(hi-lo)<=24 or depth.min()<=.02:return None
        x0,y0=lo;x1,y1=hi
        prompts=('black mug','mug','cup') if int(model)==12 else ('mug','cup','coffee mug')
        for prompt in prompts:
            seg=sam.segment(np.ascontiguousarray(img[y0:y1,x0:x1]),text_prompt=prompt,min_score=.18)
            if seg.found:
                mask=np.asarray(seg.mask,bool)
                if mask.shape==(y1-y0,x1-x0) and mask.sum()>50:
                    fg=np.zeros(img.shape[:2],np.uint8);fg[y0:y1,x0:x1]=mask;return fg
        return None

    camera=(np.array([[view.fx,0,view.cx],[0,view.fy,view.cy],[0,0,1.]]),view.pose.copy())
    image=np.asarray(color)[:,:,:3].copy()
    foreground=seg_crop(image,camera)
    fresh=(image,camera,raw_snap,step,foreground,False)
    # Do not count repeated fits on an identical camera pose as a second view.
    if not cache['views'] or all(np.linalg.norm(v[1][1][:3,3]-view.pos)>.025 for v in cache['views']):cache['views'].append(fresh)
    else:cache['views'][-1]=fresh
    cache['views']=cache['views'][-4:];views=list(cache['views'])

    # Include head camera as an auxiliary wide-baseline view when available.
    hview=_view("cam_head",viewstate);hcolor=(obs.get("vision",{}).get("cam_head") or {}).get("color")
    if hview is not None and hcolor is not None:
        hcam=(np.array([[hview.fx,0,hview.cx],[0,hview.fy,hview.cy],[0,0,1.]]),hview.pose.copy())
        himg=np.asarray(hcolor)[:,:,:3].copy()
        hfg=seg_crop(himg,hcam)
        views.append((himg,hcam,raw_snap,step,hfg,True))

    result=fit_held(int(model),[v[0] for v in views],[v[1] for v in views],[v[2] for v in views],tcp,T[:3,:3],relative_R,relative_t,foregrounds=[v[4] for v in views],is_heads=[v[5] for v in views],allow_single=bool(allow_single),single_min_iou=float(single_min_iou),single_min_vis=float(single_min_vis))
    result['source']='opposing_wrist_and_head_multiview';result['view_steps']=[v[3] for v in cache['views']]
    return result
held_mug_pose._readonly=True


_ARM = {"type": "string", "enum": list(ARMS)}
SPECS: dict[str, dict[str, Any]] = {
    "move_pose": {
        "name": "move_pose",
        "description": "Move an arm's grasp point to a position and orientation (degrees) with "
        "the host's IK; angles left out keep their current value.",
        "input_schema": {
            "type": "object",
            "properties": {
                "xyz": {"type": "array", "items": {"type": "number"}},
                "arm": _ARM,
                "gripper": {"type": "number"},
                "pitch": {"type": "number"},
                "yaw": {"type": "number"},
                "roll": {"type": "number"},
                "path": {"type": "string", "enum": ["auto", "line", "joint"]},
                "position_tolerance_m": {"type": "number", "exclusiveMinimum": 0},
                "orientation_tolerance_deg": {"type": "number", "exclusiveMinimum": 0},
                "scene_guard": {"type": ["object", "null"]},
                "collision_guard": {"type": "boolean"},
            },
            "required": ["xyz"],
        },
    },
    "grip": {
        "name": "grip",
        "description": "Close (1) or open (-1) a gripper fully and report what it holds.",
        "input_schema": {
            "type": "object",
            "properties": {
                "arm": _ARM,
                "gripper": {"type": "number"},
                "opening": {"type": "number"},
                "scene_guard": {"type": ["object", "null"]},
            },
            "required": ["gripper"],
        },
    },
    "locate": {
        "name": "locate",
        "description": "Segment an object by text and measure its extent, heading and height.",
        "input_schema": {
            "type": "object",
            "properties": {
                "text_prompt": {"type": "string"},
                "camera": {"type": "string"},
                "min_score": {"type": "number"},
            },
            "required": ["text_prompt"],
        },
    },
    "back_project": {
        "name": "back_project",
        "description": "The world point a pixel shows: on the object under it, else on the table.",
        "input_schema": {
            "type": "object",
            "properties": {
                "row": {"type": "integer"},
                "col": {"type": "integer"},
                "camera": {"type": "string"},
            },
            "required": ["row", "col"],
        },
    },
    "home": {
        "name": "home",
        "description": "Return one arm or both to the joint angles the episode started with; "
        "gripper openings are kept.",
        "input_schema": {
            "type": "object",
            "properties": {"arm": {"type": "string", "enum": [*ARMS, "both"]}, "scene_guard": {"type": ["object", "null"]}},
            "required": [],
        },
    },
}


def register(toolkit: Any) -> None:
    """Add this module's tools to a freshly booted RoboDojo toolkit.

    The joint angles of ``home`` are read here: boot leaves both arms at their origin.  RPent's
    toolkit records a step after every handler except ``locate`` (marked read-only; RPent
    looks through the ``partial``).
    """

    primitives = toolkit._primitives
    state = primitives.env.get_obs().get("state", {})
    start = {arm: _joints(state, arm) for arm in ARMS}
    handlers = {
        "move_pose": partial(move_pose, primitives, start),
        "grip": partial(grip, primitives),
        "locate": partial(locate, primitives),
        "home": partial(home, primitives, start),
    }
    for name, handler in handlers.items():
        toolkit.add_tool(name, SPECS[name], handler)


__all__ = [
    "GRIP_SPAN_M",
    "GRIP_ZERO_M",
    "HOLD_MIN_OPENING",
    "HOME_MAX_ACTIONS",
    "HOME_TOL_RAD",
    "SPECS",
    "back_project",
    "colour_only",
    "depth_image",
    "extrinsic_of",
    "grip",
    "home",
    "locate",
    "move_pose",
    "object_geometry",
    "probe",
    "register",
    "world_points",
]


# ---------------------------------------------------------------------------
# synchronized dual-arm motion (fold_dual_arm_v1)
# ---------------------------------------------------------------------------


def _resample_joint_path(q0: Sequence[float], ways: Sequence[Sequence[float]], n_steps: int) -> list[list[float]]:
    """Resample a joint-space polyline [q0, *ways] to exactly ``n_steps`` synchronized samples."""
    pts = [np.asarray(q0, dtype=float)] + [np.asarray(w, dtype=float) for w in ways]
    if n_steps <= 1 or len(pts) <= 1:
        return [pts[-1].tolist()] * max(1, n_steps)
    seg_lens = [float(np.max(np.abs(pts[i + 1] - pts[i]))) for i in range(len(pts) - 1)]
    total = sum(seg_lens)
    if total <= 1e-9:
        return [pts[-1].tolist()] * n_steps
    cum = [0.0]
    for s in seg_lens:
        cum.append(cum[-1] + s)
    out: list[list[float]] = []
    for k in range(1, n_steps + 1):
        d = total * (k / float(n_steps))
        # locate segment
        idx = len(seg_lens) - 1
        for i in range(len(seg_lens)):
            if d <= cum[i + 1] + 1e-12:
                idx = i
                break
        seg = seg_lens[idx]
        t = 1.0 if seg <= 1e-12 else max(0.0, min(1.0, (d - cum[idx]) / seg))
        out.append((pts[idx] + t * (pts[idx + 1] - pts[idx])).tolist())
    return out


@_joint_motion
def move_both(
    primitives: Any,
    start_joints: dict[str, list[float]],
    left: dict[str, Any],
    right: dict[str, Any],
    gripper: float = 0,
    path: str = "auto",
    arm: str = "both",
) -> dict[str, Any]:
    """Move both arms simultaneously along synchronized time-parameterized joint paths."""
    if path not in ("auto", "line", "joint"):
        return {"error": "path must be 'auto', 'line' or 'joint'"}
    specs = {"left": dict(left or {}), "right": dict(right or {})}
    state = _obs(primitives)["state"]
    plans: dict[str, dict[str, Any]] = {}
    errors: dict[str, str] = {}

    for side in ARMS:
        sp = specs[side]
        try:
            xyz = [float(v) for v in sp["xyz"]]
        except (KeyError, TypeError, ValueError):
            return {"error": f"{side}.xyz must be three finite numbers"}
        if len(xyz) != 3 or not all(math.isfinite(v) for v in xyz):
            return {"error": f"{side}.xyz must be three finite numbers"}
        g_cmd = _command(sp.get("gripper", gripper))
        p_mode = str(sp.get("path", path))
        if p_mode not in ("auto", "line", "joint"):
            return {"error": f"{side}.path must be 'auto', 'line' or 'joint'"}
        q = _joints(state, side)
        target, want = _target(side, q, xyz, sp.get("pitch"), sp.get("yaw"), sp.get("roll"))
        flipped, _ = _target(side, q, xyz, want[0], want[1], want[2] + 180.0)
        empty = _opening(state, side) >= OPEN_FOR_HALF_TURN and g_cmd != 0.0
        options = []
        first_why: str | None = None
        for t_mat in (target, flipped) if empty else (target,):
            ways, taken, why, note = _plan(side, q, t_mat, p_mode, start_joints)
            if why is None:
                travel = float(np.sum(np.abs(np.asarray(ways[-1]) - np.asarray(q))))
                options.append((note is not None, travel, ways, taken, t_mat, note))
            elif first_why is None or first_why.startswith("out of reach"):
                first_why = why
        if not options:
            errors[side] = first_why or "ik failed"
        else:
            _near, _travel, ways, taken, goal, note = min(options, key=lambda o: (o[0], o[1]))
            plans[side] = {
                "q0": q,
                "xyz": xyz,
                "want": want,
                "ways": ways,
                "taken": taken,
                "goal": goal,
                "note": note,
                "grip": g_cmd,
            }

    if errors:
        ik_msg = "; ".join(f"{k}: {v}" for k, v in errors.items())
        out: dict[str, Any] = {"reached": False, "steps_used": 0, "ik_error": ik_msg}
        for side in ARMS:
            q = _joints(state, side)
            now = _pose_summary(side, q)
            xyz = [float(v) for v in specs[side]["xyz"]]
            out[side] = {
                "arm": side,
                "final_xyz": now["xyz"],
                "final_angles": {k: now[k] for k in ("pitch", "yaw", "roll")},
                "dist_to_target_m": round(float(np.linalg.norm(np.asarray(now["xyz"]) - xyz)), 4),
                "reached": False,
                "ik_error": errors.get(side),
            }
        return out

    n_steps = max(len(plans["left"]["ways"]), len(plans["right"]["ways"]), 1)
    sync_q = {
        side: _resample_joint_path(plans[side]["q0"], plans[side]["ways"], n_steps)
        for side in ARMS
    }
    grips = {side: plans[side]["grip"] for side in ARMS}
    steps = 0
    status: dict[str, Any] = {}
    for i in range(n_steps):
        primitives._check_cancelled()
        state, status = _act(
            primitives,
            state,
            {"left": sync_q["left"][i], "right": sync_q["right"][i]},
            grips,
        )
        steps += 1
        if _spent(status):
            break

    final_q = {side: plans[side]["ways"][-1] for side in ARMS}
    for _ in range(SETTLE_ACTIONS):
        if _spent(status):
            break
        err = max(
            max(abs(a - b) for a, b in zip(_joints(state, side), final_q[side], strict=True))
            for side in ARMS
        )
        if err < 0.01:
            break
        primitives._check_cancelled()
        state, status = _act(primitives, state, final_q, grips)
        steps += 1

    out = {"steps_used": steps, "ik_error": None}
    all_reached = True
    any_blocked = False
    for side in ARMS:
        q_now = _joints(state, side)
        now = _pose_summary(side, q_now)
        xyz = plans[side]["xyz"]
        dist = float(np.linalg.norm(np.asarray(kin.tcp(kin.fk(side, q_now))) - np.asarray(xyz)))
        turn = kin.rotation_error(kin.fk(side, q_now)[:3, :3], plans[side]["goal"][:3, :3])
        reached = bool(dist <= ARRIVE_M and turn <= ARRIVE_DEG)
        planned = kin.tcp(kin.fk(side, final_q[side]))
        lag_m = float(np.linalg.norm(np.asarray(kin.tcp(kin.fk(side, q_now))) - planned))
        blocked = bool(lag_m > 0.005 and not _spent(status))
        all_reached = all_reached and reached
        any_blocked = any_blocked or blocked
        out[side] = {
            "arm": side,
            "final_xyz": now["xyz"],
            "final_angles": {k: now[k] for k in ("pitch", "yaw", "roll")},
            "dist_to_target_m": round(dist, 4),
            "orientation_error_deg": round(turn, 1),
            "reached": reached,
            "blocked": blocked,
            "path": plans[side]["taken"],
        }
    out["reached"] = all_reached
    out["blocked"] = any_blocked
    return out


def grip_both(
    primitives: Any,
    left_gripper: float = 1,
    right_gripper: float = 1,
    opening: float | None = None,
) -> dict[str, Any]:
    """Open or close both grippers simultaneously."""
    cmds = {}
    for side, val in (("left", left_gripper), ("right", right_gripper)):
        c = _command(val)
        if c is None:
            return {"error": f"{side}_gripper must be 1 (close) or -1 (open)"}
        if opening is not None:
            op = float(opening)
            if c < 0.5 or not 0.0 < op <= 1.0:
                return {"error": "opening is for an open command, between 0 (excluded) and 1"}
            c = op
        cmds[side] = c
    state = _obs(primitives)["state"]
    last = {side: _opening(state, side) for side in ARMS}
    steps = 0
    status: dict[str, Any] = {}
    for _ in range(GRIP_MAX_ACTIONS):
        primitives._check_cancelled()
        state, status = _act(primitives, state, {}, cmds)
        steps += 1
        now = {side: _opening(state, side) for side in ARMS}
        if steps >= 2 and all(abs(now[s] - last[s]) < GRIP_STILL for s in ARMS):
            break
        last = now
        if _spent(status):
            break
    out: dict[str, Any] = {
        "steps_used": steps,
        "status": {k: status[k] for k in ("step", "step_limit") if k in status},
    }
    for side in ARMS:
        measured = _opening(state, side)
        closing = cmds[side] == 0.0
        holding = bool(closing and measured > HOLD_MIN_OPENING)
        out[side] = {
            "opening": round(measured, 3),
            "holding": holding,
            "gripper": "closed" if closing else "open",
        }
    return out
