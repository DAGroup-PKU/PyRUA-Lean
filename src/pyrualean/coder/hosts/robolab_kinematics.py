# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""Kinematics of RoboLab's DROID arm (a Franka Panda with a Robotiq 2F-85), in the host.

RoboLab drives the arm by joint targets (``DroidJointPositionActionCfg``) or by Isaac Lab's
differential IK on the gripper's base flange; neither can say whether a pose is reachable, nor
plan a straight line to it.  So the host solves the inverse kinematics itself, as the RoboDojo,
RoboTwin and LIBERO hosts do, and commands the solution as joint targets.

The chain is the Panda's (Franka's published modified Denavit-Hartenberg parameters, the frames
of ``panda_link1`` .. ``panda_link7`` in RoboLab's USD), then a fixed transform from
``panda_link7`` to the grasp point, measured in the simulator when the scene is built
(:class:`RobolabKinematics`: the USD's own ``panda_link7`` -> ``Robotiq_2F_85/base_link`` pose,
the finger pads' midpoint ahead of it).  At boot the host checks this chain against the
simulator's own link poses (:meth:`RobolabKinematics.check_against`).

Frames.  Everything is in the coder harness's canonical frame (x from the robot's left to its
right, y away from the robot, z up, the table top at 0.765; :class:`.libero_scene.Frame` turns
RoboLab's world into it).  The gripper's frame is RoboDojo's: x the pointing direction (wrist to
fingertips), y along the line the fingers close on, z completing it; its sign is chosen at boot
so that the starting pose reads roll 0, as on the other stations.  Orientations are
:mod:`.robodojo_kinematics`'s ``pitch`` / ``yaw`` / ``roll``.

The solver is :class:`.libero_scene.PandaKinematics`'s (damped least squares with
Levenberg-Marquardt steps, the seventh degree of freedom drawn towards a rest posture in the
Jacobian's null space, several seeds, the table check), on this chain instead of a MuJoCo model.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .libero_scene import CANONICAL_TABLE_Z, rotvec

#: Franka Panda, modified DH (Craig): per joint (a_{i-1}, d_i, alpha_{i-1}); the joint turns about
#: the z axis of its own frame.  Franka's documentation; the frames are ``panda_link1`` ..
#: ``panda_link7`` of the robot's description (and of RoboLab's USD, checked at boot).
PANDA_DH = (
    (0.0, 0.333, 0.0),
    (0.0, 0.0, -math.pi / 2),
    (0.0, 0.316, math.pi / 2),
    (0.0825, 0.0, math.pi / 2),
    (-0.0825, 0.384, -math.pi / 2),
    (0.0, 0.0, math.pi / 2),
    (0.088, 0.0, math.pi / 2),
)
#: Franka's joint limits (radians), the fallback when the simulator gives none.
PANDA_LIMITS = (
    (-2.8973, 2.8973),
    (-1.7628, 1.7628),
    (-2.8973, 2.8973),
    (-3.0718, -0.0698),
    (-2.8973, 2.8973),
    (-0.0175, 3.7525),
    (-2.8973, 2.8973),
)


def _rx(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def _rz(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _dh(a: float, d: float, alpha: float, theta: float) -> np.ndarray:
    """Modified DH: Rx(alpha) Tx(a) Rz(theta) Tz(d)."""

    t = np.eye(4)
    t[:3, :3] = _rx(alpha) @ _rz(theta)
    t[:3, 3] = _rx(alpha) @ np.array([a, 0.0, 0.0]) + _rx(alpha) @ _rz(theta) @ np.array(
        [0.0, 0.0, d]
    )
    return t


def link_frames(q: Sequence[float]) -> list[np.ndarray]:
    """The frames of ``panda_link1`` .. ``panda_link7`` in ``panda_link0``'s frame at joints
    ``q``.
    """

    t = np.eye(4)
    out = []
    for (a, d, alpha), theta in zip(PANDA_DH, q, strict=True):
        t = t @ _dh(a, d, alpha, float(theta))
        out.append(t.copy())
    return out


@dataclass
class IKResult:
    """One inverse-kinematics answer: the joints, and how far their pose is from the target."""

    q: np.ndarray
    ok: bool
    pos_err_m: float
    rot_err_deg: float
    collides: bool = False


class RobolabKinematics:
    """Forward and inverse kinematics of the DROID arm in the canonical frame.

    ``base`` is ``panda_link0``'s pose (4 x 4, canonical); ``tool`` the grasp point's pose in
    ``panda_link7``'s frame, with the gripper frame's axes (x pointing, y the closing line);
    ``hand`` the gripper's base flange (``Robotiq_2F_85/base_link``) in ``panda_link7``'s frame
    (its position is the state's ``eef_pos``).  ``tip_ahead_m``: how far beyond the grasp point the
    fingertips reach along the pointing direction; ``tip_half_width_m``: how far either fingertip
    is off the pointing axis, the gripper open.  The table check is RoboDojo's: the fingertips at
    least ``tip_keep_m`` and the arm from the fourth link out at least ``joint_keep_m`` above the
    table top.
    """

    #: Damped least squares (LIBERO's solver): iterations, damping, how much an orientation error
    #: weighs against a position error (metres per radian), and the step's limit (radians).
    ITERATIONS = 200
    DAMPING = 0.03
    ROT_WEIGHT = 0.15
    MAX_STEP_RAD = 0.25
    POS_TOL_M = 0.001
    ROT_TOL_DEG = 0.5

    def __init__(
        self,
        base: np.ndarray,
        tool: np.ndarray,
        hand: np.ndarray,
        *,
        limits: Sequence[Sequence[float]] = PANDA_LIMITS,
        tip_ahead_m: float = 0.02,
        tip_half_width_m: float = 0.045,
        tip_keep_m: float = 0.002,
        joint_keep_m: float = 0.015,
        table_z: float = CANONICAL_TABLE_Z,
    ) -> None:
        self.base = np.asarray(base, dtype=float)
        self.tool = np.asarray(tool, dtype=float)
        self.hand = np.asarray(hand, dtype=float)
        self.limits = np.asarray(limits, dtype=float)
        self.tip_ahead_m = float(tip_ahead_m)
        self.tip_half_width_m = float(tip_half_width_m)
        self.tip_keep_m = float(tip_keep_m)
        self.joint_keep_m = float(joint_keep_m)
        self.table_z = float(table_z)

    # -- forward ----------------------------------------------------------------------------------

    def frames(self, q: Sequence[float]) -> list[np.ndarray]:
        """``panda_link1`` .. ``panda_link7`` (canonical)."""

        return [self.base @ f for f in link_frames(q)]

    def fk(self, q: Sequence[float]) -> np.ndarray:
        """The grasp point's pose (4 x 4, canonical, the gripper frame) at joints ``q``."""

        return self.base @ link_frames(q)[-1] @ self.tool

    def hand_pose(self, q: Sequence[float]) -> np.ndarray:
        """The gripper's base flange at ``q`` (position), with the gripper frame's axes."""

        link7 = self.base @ link_frames(q)[-1]
        out = link7 @ self.tool
        out[:3, 3] = (link7 @ self.hand)[:3, 3]
        return out

    def tips(self, q: Sequence[float]) -> list[np.ndarray]:
        """The two fingertips (the gripper open), canonical."""

        t = self.fk(q)
        ahead = t[:3, 3] + t[:3, 0] * self.tip_ahead_m
        side = t[:3, 1] * self.tip_half_width_m
        return [ahead + side, ahead - side]

    def jacobian(self, q: Sequence[float]) -> np.ndarray:
        """6 x 7: the grasp point's linear velocity and the gripper's angular velocity per joint."""

        frames = self.frames(q)
        p = (frames[-1] @ self.tool)[:3, 3]
        jac = np.zeros((6, 7))
        for i, f in enumerate(frames):
            z = f[:3, 2]
            jac[:3, i] = np.cross(z, p - f[:3, 3])
            jac[3:, i] = z
        return jac

    def clearance_violations(self, q: Sequence[float]) -> list[str]:
        """What of the arm at ``q`` would be lower than the table check allows."""

        out = []
        for tip in self.tips(q):
            if tip[2] < self.table_z + self.tip_keep_m:
                out.append(f"fingertip {tip[2] - self.table_z:+.3f} m")
        frames = self.frames(q)
        points = [f[:3, 3] for f in frames[3:]] + [self.hand_pose(q)[:3, 3]]
        for p in points:
            if p[2] < self.table_z + self.joint_keep_m:
                out.append(f"joint {p[2] - self.table_z:+.3f} m")
        return out

    # -- inverse ----------------------------------------------------------------------------------

    def _error(self, target: np.ndarray, pose: np.ndarray) -> np.ndarray:
        pos = target[:3, 3] - pose[:3, 3]
        rot = rotvec(target[:3, :3] @ pose[:3, :3].T)
        return np.concatenate([pos, self.ROT_WEIGHT * rot])

    def solve(
        self, target: np.ndarray, seed: Sequence[float], rest: Sequence[float] | None = None
    ) -> IKResult:
        """Damped least squares from ``seed`` towards ``target`` (canonical, gripper frame), the
        spare degree of freedom drawn towards ``rest`` (the seed when None); joint limits kept."""

        lo, hi = self.limits[:, 0], self.limits[:, 1]
        q = np.clip(np.asarray(seed, dtype=float), lo, hi)
        rest = np.asarray(rest if rest is not None else seed, dtype=float)
        damping = self.DAMPING
        weight = np.diag([1.0, 1.0, 1.0, self.ROT_WEIGHT, self.ROT_WEIGHT, self.ROT_WEIGHT])

        def error_of(qq: np.ndarray) -> tuple[np.ndarray, float]:
            e = self._error(target, self.fk(qq))
            return e, float(np.linalg.norm(e))

        err, size = error_of(q)
        for _ in range(self.ITERATIONS):
            pos_err = float(np.linalg.norm(err[:3]))
            rot_err = math.degrees(float(np.linalg.norm(err[3:])) / self.ROT_WEIGHT)
            if pos_err <= self.POS_TOL_M and rot_err <= self.ROT_TOL_DEG:
                break
            jac = weight @ self.jacobian(q)
            jjt = jac @ jac.T + damping**2 * np.eye(6)
            dq = jac.T @ np.linalg.solve(jjt, err)
            null = np.eye(7) - jac.T @ np.linalg.solve(jjt, jac)
            dq += null @ (0.05 * (rest - q))
            step = float(np.max(np.abs(dq)))
            if step > self.MAX_STEP_RAD:
                dq *= self.MAX_STEP_RAD / step
            trial = np.clip(q + dq, lo, hi)
            trial_err, trial_size = error_of(trial)
            if trial_size < size:
                q, err, size = trial, trial_err, trial_size
                damping = max(1e-3, damping * 0.5)
            else:
                damping = min(1.0, damping * 4.0)
                if damping >= 1.0 and trial_size >= size:
                    break
        pos_err = float(np.linalg.norm(err[:3]))
        rot_err = math.degrees(float(np.linalg.norm(err[3:])) / self.ROT_WEIGHT)
        ok = pos_err <= 0.002 and rot_err <= 1.0
        return IKResult(q=q, ok=ok, pos_err_m=pos_err, rot_err_deg=rot_err)

    def seeds(
        self, q_now: Sequence[float], extra: Sequence[Sequence[float]] = ()
    ) -> list[np.ndarray]:
        """Where to start the search: the arm now, the extra seeds, and each of them with the last
        joint (the hand's turn) half a turn either way, where the limits allow."""

        lo, hi = self.limits[6]
        out: list[np.ndarray] = []
        for base in [np.asarray(q_now, dtype=float), *[np.asarray(s, dtype=float) for s in extra]]:
            out.append(base)
            for turn in (math.pi, -math.pi):
                if lo <= base[6] + turn <= hi:
                    other = base.copy()
                    other[6] += turn
                    out.append(other)
        return out

    def best_solution(
        self,
        target: np.ndarray,
        q_now: Sequence[float],
        extra_seeds: Sequence[Sequence[float]] = (),
    ) -> IKResult:
        """The best of several seeds (:meth:`seeds`): a solution clear of the table and nearest to
        ``q_now``, else the closest miss (:class:`.libero_scene.PandaKinematics`'s rule)."""

        q_now = np.asarray(q_now, dtype=float)
        results = []
        for seed in self.seeds(q_now, extra_seeds):
            res = self.solve(target, seed, rest=seed)
            res.collides = bool(self.clearance_violations(res.q)) if res.ok else False
            results.append(res)
            if res.ok and not res.collides and seed is q_now:
                break
        good = [r for r in results if r.ok and not r.collides]
        if good:
            return min(good, key=lambda r: float(np.sum(np.abs(r.q - q_now))))
        solved = [r for r in results if r.ok]
        if solved:
            return min(solved, key=lambda r: float(np.sum(np.abs(r.q - q_now))))
        return min(results, key=lambda r: r.pos_err_m + 0.002 * r.rot_err_deg)

    # -- the boot check --------------------------------------------------------------------------

    def check_against(self, q: Sequence[float], links: Sequence[np.ndarray]) -> tuple[float, float]:
        """The largest position (m) and rotation (deg) gap between this chain's ``panda_link1`` ..
        ``panda_link7`` at ``q`` and the simulator's (``links``, canonical 4 x 4)."""

        dp, dr = 0.0, 0.0
        for mine, theirs in zip(self.frames(q), links, strict=True):
            dp = max(dp, float(np.linalg.norm(mine[:3, 3] - theirs[:3, 3])))
            dr = max(
                dr, math.degrees(float(np.linalg.norm(rotvec(mine[:3, :3] @ theirs[:3, :3].T))))
            )
        return dp, dr


__all__ = ["IKResult", "PANDA_DH", "PANDA_LIMITS", "RobolabKinematics", "link_frames"]
