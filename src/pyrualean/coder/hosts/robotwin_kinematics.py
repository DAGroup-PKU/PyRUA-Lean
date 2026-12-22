# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""Kinematics of RoboTwin's two aloha-agilex arms, computed in the host: full pose, no RPC.

This is :mod:`.robodojo_kinematics` for RoboTwin's robot, so that the RoboDojo-style primitive
set (``robotwin_dojo``) moves an arm the way RoboDojo's does: the host solves the inverse
kinematics for a full pose, follows a straight line where it can, and commands joint angles.
The functions and their meaning are the same; what differs is the robot:

* The chain is RoboTwin's URDF (``embodiments/aloha-agilex/urdf/arx5_description_isaac.urdf``,
  joints ``fl_joint1`` .. ``fl_joint6`` / ``fr_joint1`` .. ``fr_joint6``, ending at ``link6``):
  the same arm family as RoboDojo's ARX-X5 (same joint order and axes), with slightly
  different link offsets.  The arms' bases are the URDF's ``fl_base_joint`` / ``fr_base_joint``
  under the robot's root pose (``config.yml``: ``[0, -0.65, 0]``, turned 90 degrees about z):
  x = -0.297 / +0.306, y = -0.42, z = 0.78, i.e. 7 cm in front of the table's near edge and
  about 4 cm above its top.  Checked against the simulator (``tests``).
* RoboTwin reports an arm's end-effector pose (``<arm>_eef_pose``) at ``link6``'s origin;
  :func:`fk` returns exactly that frame (the URDF chain's last frame: 0.00 mm and 0.000
  degrees from the simulator's report at eight arm configurations of both arms).  In it, as
  on RoboDojo, x is the pointing direction and the fingers close along y; at the start it
  reads ``Rz(91 deg)``: level, pointing away from the robot, fingers side by side.
* The URDF gives every arm joint +-10 rad and the simulator enforces nothing else (RoboTwin's
  own planner turned joint1 by more than a full turn in the recorded runs).  The limits here
  are the arm's real ones as RoboDojo's simulator enforces them (:mod:`.robodojo_kinematics`):
  they keep the elbow on one side and the wrist from winding up.
* The table top is not at a fixed height: RoboTwin lowers it by up to 3 cm per scene.
  :func:`configure` sets :data:`TABLE_Z` for the episode (one episode at a time per process).
* Under the coder harness the scene is presented in the canonical frame
  (``pyrualean.coder.harness``:
  the table top at z = 0.765, the bases' midpoint at x, y = 0, -0.45): :func:`configure` with
  an ``offset`` moves the bases and the table by it, so forward kinematics, the IK targets and
  the table checks are all in that frame; the cameras' poses are moved by the same offset where
  the observation is read (:mod:`.robotwin_native`).  Without one, RoboTwin's own frame.
* :data:`TCP_OFFSET`: the fingers' inner faces run from 7.0 to 15.6 cm out from ``link6``
  (collision meshes), and pointing straight down the fingertips touch the table when
  RoboTwin's own "TCP" (0.12 m out) is 3.5 cm above it (measured).  The grasp point of this
  primitive set is put where RoboDojo's is, 0.145 m out: 1.1 cm short of the fingertips, so
  the heights a program learned on RoboDojo (grasp point about 1.5-2 cm above the table for
  a small block) mean the same thing here.

Orientation for people: ``pitch`` is how far the pointing direction is below the horizontal
(0 level, 90 straight down), ``yaw`` its heading on the table (0 away from the robot, +90 to
the robot's left, i.e. world -x), ``roll`` the turn of the fingers about the pointing direction
(0 as at the start).  The rotation is ``Rz(90 + yaw) @ Ry(pitch) @ Rx(roll)``; pointing straight
down, ``yaw`` and ``roll`` both turn about the vertical, and :func:`angles` reports roll 0.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

ARMS = ("left", "right")

#: Joint origins (xyz, rpy) and axes of fl_joint1 .. fl_joint6 of arx5_description_isaac.urdf
#: (the fr_ joints are identical).
_CHAIN = (
    ((0.0, 0.0, 0.058), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    ((0.025013, 0.00060169, 0.042), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
    ((-0.26396, 0.0044548, 0.0), (-3.1416, 0.0, -0.015928), (0.0, 1.0, 0.0)),
    ((0.246, -0.00025, -0.06), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
    ((0.06775, 0.0015, -0.0855), (0.0, 0.0, -0.015928), (0.0, 0.0, 1.0)),
    ((0.03095, 0.0, 0.0855), (-3.1416, 0.0, 0.0), (1.0, 0.0, 0.0)),
)
#: Joint limits used by the solver: the arm's real ranges as RoboDojo's simulator enforces
#: them (measured there: joint5 stops at +-1.56, joint3 at -0.04 and joint2 at -0.23 below the
#: start).  RoboTwin's URDF says +-10 for every joint and its simulator enforces nothing more.
JOINT_LIMITS = (
    (-3.1, 3.1),
    (-0.2, 3.1),
    (0.0, 3.1),
    (-1.75, 1.75),
    (-1.52, 1.52),
    (-3.1, 3.1),
)
#: Base of each arm in RoboTwin's own frame: (x, y, z) and yaw about the world z axis.  The
#: robot's root pose ([0, -0.65, 0], 90 degrees about z) composed with the URDF's fl_base_joint
#: (xyz 0.2305 0.297 0.782, yaw 0.02) / fr_base_joint (xyz 0.2315 -0.3063 0.781, yaw 0.01).
NATIVE_BASES = {
    "left": ((-0.297, -0.4195, 0.782), math.pi / 2 + 0.02),
    "right": ((0.3063, -0.4185, 0.781), math.pi / 2 + 0.01),
}
#: The table top's extent [x], [y] in RoboTwin's frame (``create_table``: 1.2 x 0.7 m centred at
#: the origin).  The arms stand 7 cm in front of its near edge (y = -0.35), their bases above it.
NATIVE_TABLE_X = (-0.60, 0.60)
NATIVE_TABLE_Y = (-0.35, 0.35)
#: How far the episode's frame is moved from RoboTwin's (x, y, z), metres: (0, 0, 0) in
#: RoboTwin's own frame; the canonical frame's shift under the coder harness (:func:`configure`).
FRAME_OFFSET: tuple[float, float, float] = (0.0, 0.0, 0.0)
#: Base of each arm in the episode's frame (RoboTwin's moved by :data:`FRAME_OFFSET`).
BASES = dict(NATIVE_BASES)
#: Table surface height of the current scene, in the episode's frame: in RoboTwin's, 0.74 lowered
#: by up to 0.03 (``random_table_height``); in the canonical frame 0.765.  Set by :func:`configure`.
TABLE_Z = 0.74
#: The table top's extent [x], [y] in the episode's frame.
TABLE_X = NATIVE_TABLE_X
TABLE_Y = NATIVE_TABLE_Y
_EDGE_MARGIN = 0.03
#: The grasp point on link6's x axis, metres (module docstring): RoboDojo's value.
TCP_OFFSET = 0.145
#: The fingertips, for the table check (collision meshes: 0.1556).
TIP_OFFSET = 0.156
#: RoboTwin's own "TCP" (``gripper_bias``), metres along the same axis: what its state reports
#: as ``<arm>_tcp_pose``.
NATIVE_TCP_OFFSET = 0.12
#: What the coder harness's embodiment block says about this station (``pyrualean.coder.harness``):
#: the
#: body and its maker; how far a native action turns a joint at most (the tools split a joint
#: swing into steps of this, :data:`.robotwin_dojo_tools.JOINT_STEP_RAD`); how far above the table
#: the fingertips and the joints are kept (:func:`clearance_violations`: 2 mm, 1.5 cm); who
#: judges (RoboTwin's evaluation client: its success predicate after every native action).
BODY = "RoboTwin's aloha-agilex station: two ARX5 arms (ARX) at a table"
ACTION_STEP_RAD = 0.15
TIP_KEEP_M = 0.002
JOINT_KEEP_M = 0.015
JUDGING: str | None = "sim"


def configure(*, table_z: float, offset: Sequence[float] = (0.0, 0.0, 0.0)) -> None:
    """Set the scene this process plays: its table height (metres) and its frame.

    ``offset`` moves RoboTwin's frame (the arm bases and the table's extent; ``table_z`` is given
    in the moved frame): (0, 0, 0) keeps RoboTwin's own, the canonical frame's shift
    (``pyrualean.coder.harness.canonical_shift``) presents the scene in that one.  Every call sets
    both, so an episode never inherits the frame of the one before.
    """

    global TABLE_Z, FRAME_OFFSET, BASES, TABLE_X, TABLE_Y, _BASE_T
    dx, dy, dz = (float(v) for v in offset)
    z = float(table_z)
    if not 0.55 <= z - dz <= 0.80:
        raise ValueError(f"table_z {z!r} (RoboTwin's {z - dz!r}) is not a RoboTwin table height")
    FRAME_OFFSET = (dx, dy, dz)
    BASES = {
        arm: ((xyz[0] + dx, xyz[1] + dy, xyz[2] + dz), yaw)
        for arm, (xyz, yaw) in NATIVE_BASES.items()
    }
    _BASE_T = {arm: _homogeneous(_rot_z(yaw), xyz) for arm, (xyz, yaw) in BASES.items()}
    TABLE_X = (NATIVE_TABLE_X[0] + dx, NATIVE_TABLE_X[1] + dx)
    TABLE_Y = (NATIVE_TABLE_Y[0] + dy, NATIVE_TABLE_Y[1] + dy)
    TABLE_Z = z


def _rot_x(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def _rot_y(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def _rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    x, y, z = axis
    c, s, t = math.cos(angle), math.sin(angle), 1.0 - math.cos(angle)
    return np.array(
        [
            [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
            [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
            [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
        ]
    )


def _homogeneous(rot: np.ndarray, pos: Sequence[float]) -> np.ndarray:
    out = np.eye(4)
    out[:3, :3] = rot
    out[:3, 3] = pos
    return out


_ORIGINS = tuple(
    _homogeneous(_rot_z(rpy[2]) @ _rot_y(rpy[1]) @ _rot_x(rpy[0]), xyz) for xyz, rpy, _ in _CHAIN
)
_AXES = tuple(np.asarray(axis) for _, _, axis in _CHAIN)
_BASE_T = {arm: _homogeneous(_rot_z(yaw), xyz) for arm, (xyz, yaw) in BASES.items()}


def _check_arm(arm: str) -> None:
    if arm not in ARMS:
        raise ValueError(f"arm must be 'left' or 'right', got {arm!r}")


def frames(arm: str, q: Sequence[float]) -> list[np.ndarray]:
    """World poses of each joint frame (after its rotation) and of link6, in chain order."""

    _check_arm(arm)
    if len(q) != 6:
        raise ValueError("an arm has 6 joints")
    t = _BASE_T[arm]
    out = []
    for origin, axis, angle in zip(_ORIGINS, _AXES, q, strict=True):
        t = t @ origin @ _homogeneous(_axis_angle(axis, float(angle)), (0.0, 0.0, 0.0))
        out.append(t)
    return out


def fk(arm: str, q: Sequence[float]) -> np.ndarray:
    """World pose (4x4) of the frame RoboTwin reports as ``<arm>_eef_pose`` (at link6)."""

    return frames(arm, q)[-1]


def tcp(pose: np.ndarray, offset: float = TCP_OFFSET) -> np.ndarray:
    """The grasp point of a link6 pose."""

    return pose[:3, 3] + pose[:3, 0] * offset


def quat_wxyz(rot: np.ndarray) -> tuple[float, float, float, float]:
    """A rotation matrix as a unit quaternion [w, x, y, z] (w >= 0)."""

    m = rot
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        q = (0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s)
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = ((m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s)
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = ((m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s)
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = ((m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s)
    n = math.sqrt(sum(v * v for v in q))
    q = tuple(v / n for v in q)
    return q if q[0] >= 0 else tuple(-v for v in q)  # type: ignore[return-value]


def rot_from_quat(q: Sequence[float]) -> np.ndarray:
    """[w, x, y, z] to a rotation matrix."""

    w, x, y, z = (float(v) for v in q)
    n = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def orientation(pitch: float, yaw: float, roll: float) -> np.ndarray:
    """The gripper rotation for (pitch, yaw, roll) in degrees (module docstring)."""

    return (
        _rot_z(math.radians(90.0 + yaw)) @ _rot_y(math.radians(pitch)) @ _rot_x(math.radians(roll))
    )


_VERTICAL = math.sin(math.radians(1.0))


def angles(rot: np.ndarray) -> tuple[float, float, float]:
    """(pitch, yaw, roll) in degrees of a gripper rotation; roll 0 when pointing straight down."""

    point = rot[:, 0]
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, -point[2]))))
    horizontal = math.hypot(point[0], point[1])
    # within a degree of straight up or down, heading and roll turn about (almost) the same
    # axis and only their difference is well defined: report it as the heading, roll 0
    if horizontal < _VERTICAL:
        jaw = rot[:, 1]
        # with roll 0 the jaw axis is Rz(90 + yaw) applied to +y, i.e. (-cos yaw, -sin yaw, 0)
        yaw = math.degrees(math.atan2(-jaw[1], -jaw[0]))
        return pitch, _wrap(yaw), 0.0
    yaw = math.degrees(math.atan2(point[1], point[0])) - 90.0
    base = orientation(pitch, yaw, 0.0)
    rest = base.T @ rot  # a rotation about x by roll
    roll = math.degrees(math.atan2(rest[2, 1], rest[1, 1]))
    return pitch, _wrap(yaw), _wrap(roll)


def _wrap(deg: float) -> float:
    return (deg + 180.0) % 360.0 - 180.0


def rotation_error(a: np.ndarray, b: np.ndarray) -> float:
    """Angle in degrees between two rotations."""

    c = (np.trace(a.T @ b) - 1.0) / 2.0
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def _rotvec(rot: np.ndarray) -> np.ndarray:
    c = (np.trace(rot) - 1.0) / 2.0
    angle = math.acos(max(-1.0, min(1.0, c)))
    if angle < 1e-9:
        return np.zeros(3)
    w = np.array([rot[2, 1] - rot[1, 2], rot[0, 2] - rot[2, 0], rot[1, 0] - rot[0, 1]])
    s = math.sin(angle)
    if s < 1e-6:  # angle near pi: take the axis from the symmetric part
        axis = np.sqrt(np.maximum(np.diag(rot) + 1.0, 0.0) / 2.0)
        axis = axis * np.sign(w + (w == 0))
        return axis / np.linalg.norm(axis) * angle
    return w / (2 * s) * angle


def jacobian(arm: str, q: Sequence[float], offset: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """(6x6 world-frame geometric Jacobian of the point ``offset`` along link6's x, its pose)."""

    fr = frames(arm, q)
    end = fr[-1]
    point = end[:3, 3] + end[:3, 0] * offset
    jac = np.zeros((6, 6))
    for i, (t, axis) in enumerate(zip(fr, _AXES, strict=True)):
        a = t[:3, :3] @ axis
        jac[:3, i] = np.cross(a, point - t[:3, 3])
        jac[3:, i] = a
    return jac, end


@dataclass(frozen=True)
class IKResult:
    q: tuple[float, ...]
    pos_err_m: float
    rot_err_deg: float
    ok: bool
    collides: bool


def clearance_violations(arm: str, q: Sequence[float], offset: float = TCP_OFFSET) -> list[str]:
    """Parts of the arm in the table: below its top, over its extent."""

    def over(p: np.ndarray) -> bool:
        return (
            TABLE_X[0] - _EDGE_MARGIN <= p[0] <= TABLE_X[1] + _EDGE_MARGIN
            and TABLE_Y[0] - _EDGE_MARGIN <= p[1] <= TABLE_Y[1] + _EDGE_MARGIN
        )

    fr = frames(arm, q)
    bad = []
    for i, t in enumerate(fr[1:], start=2):  # joint1's frame is at the base
        if t[2, 3] < TABLE_Z + 0.015 and over(t[:3, 3]):
            bad.append(f"joint{i}")
    tip = fr[-1][:3, 3] + fr[-1][:3, 0] * max(offset, TIP_OFFSET)
    if tip[2] < TABLE_Z + 0.002 and over(tip):
        bad.append("fingertips")
    return bad


def solve(
    arm: str,
    target: np.ndarray,
    seed: Sequence[float],
    *,
    offset: float = TCP_OFFSET,
    rot_weight: float = 0.2,
    pos_tol: float = 0.002,
    rot_tol_deg: float = 1.0,
    iterations: int = 150,
) -> IKResult:
    """Damped least squares from ``seed`` for a 4x4 target of the point ``offset`` along link6's x.

    ``rot_weight`` is metres per radian in the error: it only sets how the solver trades the two
    while it converges, and what it settles on when the pose is out of reach.
    """

    q = np.array(seed, dtype=float)
    lo = np.array([lim[0] for lim in JOINT_LIMITS])
    hi = np.array([lim[1] for lim in JOINT_LIMITS])
    damping = 0.02
    pos_err = rot_err = math.inf
    for _ in range(iterations):
        jac, end = jacobian(arm, q, offset)
        point = end[:3, 3] + end[:3, 0] * offset
        dp = target[:3, 3] - point
        dr = _rotvec(target[:3, :3] @ end[:3, :3].T)
        pos_err, rot_err = float(np.linalg.norm(dp)), math.degrees(float(np.linalg.norm(dr)))
        if pos_err < pos_tol * 0.25 and rot_err < rot_tol_deg * 0.25:
            break
        err = np.concatenate([dp, rot_weight * dr])
        j = jac.copy()
        j[3:] *= rot_weight
        step = j.T @ np.linalg.solve(j @ j.T + damping**2 * np.eye(6), err)
        norm = float(np.linalg.norm(step))
        if norm > 0.25:
            step *= 0.25 / norm
        q = np.clip(q + step, lo, hi)
    end = fk(arm, q)
    point = end[:3, 3] + end[:3, 0] * offset
    pos_err = float(np.linalg.norm(target[:3, 3] - point))
    rot_err = rotation_error(target[:3, :3], end[:3, :3])
    ok = pos_err <= pos_tol and rot_err <= rot_tol_deg
    return IKResult(
        tuple(float(v) for v in q), pos_err, rot_err, ok, bool(clearance_violations(arm, q, offset))
    )


def best_solution(
    arm: str,
    target: np.ndarray,
    current: Sequence[float],
    *,
    offset: float = TCP_OFFSET,
    extra_seeds: Sequence[Sequence[float]] = (),
    **kwargs,
) -> IKResult:
    """The solution nearest ``current`` that reaches the target and clears the table.

    Seeds: the current joints, the same with the wrist turned half a turn either way, the extra
    seeds given (the starting joints), and a few fixed perturbations of the current joints.  When
    no seed reaches the target, the closest miss is returned (``ok`` False).
    """

    cur = np.array(current, dtype=float)
    seeds = [cur]
    for d in (math.pi, -math.pi):
        s = cur.copy()
        s[5] = s[5] + d
        if JOINT_LIMITS[5][0] <= s[5] <= JOINT_LIMITS[5][1]:
            seeds.append(s)
    seeds.extend(np.array(s, dtype=float) for s in extra_seeds)
    rng = np.random.default_rng(0)
    seeds.extend(cur + rng.normal(0.0, 0.6, size=6) for _ in range(6))
    good, misses = [], []
    for s in seeds:
        res = solve(arm, target, s, offset=offset, **kwargs)
        (good if res.ok and not res.collides else misses).append(res)
    if good:
        weights = np.array([2.0, 2.0, 1.5, 1.0, 1.0, 0.5])
        return min(good, key=lambda r: float(np.sum(weights * np.abs(np.array(r.q) - cur))))
    return min(misses, key=lambda r: (r.collides, r.pos_err_m + 0.1 * math.radians(r.rot_err_deg)))


def slerp(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    """Rotation a fraction ``t`` of the way from ``a`` to ``b``."""

    rv = _rotvec(a.T @ b)
    angle = float(np.linalg.norm(rv))
    if angle < 1e-9:
        return a.copy()
    return a @ _axis_angle(rv / angle, angle * t)


def line_path(
    arm: str,
    start_q: Sequence[float],
    target: np.ndarray,
    *,
    offset: float = TCP_OFFSET,
    step_m: float = 0.02,
    step_deg: float = 8.0,
) -> tuple[list[tuple[float, ...]], str | None]:
    """Joint waypoints that move the grasp point along a straight line to ``target``.

    Every waypoint is solved from the previous one, so the arm cannot jump between IK branches
    on the way; returns the waypoints and, when the line cannot be followed, why not.
    """

    start = fk(arm, start_q)
    p0 = start[:3, 3] + start[:3, 0] * offset
    dist = float(np.linalg.norm(target[:3, 3] - p0))
    turn = rotation_error(start[:3, :3], target[:3, :3])
    n = max(1, math.ceil(dist / step_m), math.ceil(turn / step_deg))
    q = tuple(float(v) for v in start_q)
    out = []
    for k in range(1, n + 1):
        t = k / n
        way = np.eye(4)
        way[:3, :3] = slerp(start[:3, :3], target[:3, :3], t)
        way[:3, 3] = p0 + (target[:3, 3] - p0) * t
        res = solve(arm, way, q, offset=offset)
        if not res.ok:
            return out, f"the line leaves the arm's reach {t * dist:.3f} m along it"
        if res.collides:
            return out, f"the line takes the arm into the table {t * dist:.3f} m along it"
        if max(abs(a - b) for a, b in zip(res.q, q, strict=True)) > 0.6:
            return out, "the line passes a singular pose (the wrist would flip)"
        q = res.q
        out.append(q)
    return out, None


__all__ = [
    "ACTION_STEP_RAD",
    "ARMS",
    "BASES",
    "BODY",
    "FRAME_OFFSET",
    "JOINT_KEEP_M",
    "JUDGING",
    "NATIVE_BASES",
    "NATIVE_TABLE_X",
    "NATIVE_TABLE_Y",
    "NATIVE_TCP_OFFSET",
    "TIP_KEEP_M",
    "configure",
    "IKResult",
    "JOINT_LIMITS",
    "TABLE_X",
    "TABLE_Y",
    "TABLE_Z",
    "TCP_OFFSET",
    "TIP_OFFSET",
    "angles",
    "best_solution",
    "clearance_violations",
    "fk",
    "frames",
    "jacobian",
    "line_path",
    "orientation",
    "quat_wxyz",
    "rot_from_quat",
    "rotation_error",
    "slerp",
    "solve",
    "tcp",
]
