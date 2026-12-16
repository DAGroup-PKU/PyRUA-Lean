# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""Coder motions on RoboCasa's PandaOmron. Only ``scene.step`` moves the robot."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..robodojo import HOME_TOL_RAD, _angle, _command, _floats
from . import libero_dojo_tools as panda
from . import robodojo_kinematics as rk
from .libero_scene import CLOSED_GAP_M, Frame, PandaKinematics, rotvec, virtual_rotation

_BASE_STEPS = 10
_NAV_STEPS = 300
_NAV_TOL_M = 0.02


class _Panda:
    """The scene interface of the shared Panda planner and OSC servo.

    The same grip site, model joints and controller scales as LIBERO, but no
    canonical-table transform. The arm's origin follows the mobile base; all
    Cartesian targets and measured velocities stay in the kitchen world.
    """

    def __init__(self, scene: Any):
        self.scene = scene
        env = scene.env
        robot = env.robots[0]
        self.osc = robot.part_controllers["right"]
        self.base = robot.part_controllers["base"]
        self.fingers = robot.gripper["right"]
        parts = robot.composite_controller.get_action_info_dict()
        self._shape = parts["Action Dimension"]
        self._arm = slice(*parts["right"])
        self._grip = parts["right_gripper"][0]
        self._base = slice(*parts["base"])
        self._finger_target = float(self.fingers.current_action[0])

        self.data = env.sim.data._data
        origin = np.zeros(3)
        self.frame = Frame(np.eye(3), origin, origin, table_z=0.0)
        self.kin = PandaKinematics(
            env.sim.model._model, self.data, self.frame, tip_keep_m=0.0, joint_keep_m=0.0
        )
        # There is a floor, not one fixed-height table. The servo detects
        # actual contacts with counters, shelves, etc. by lack of progress.
        self.kin.table_z = self.frame.table_z
        self.start_joints = self.joints()

    def over(self) -> bool:
        return self.scene.over()

    def joints(self) -> np.ndarray:
        return self.data.qpos[self.kin.qpos_adr]

    def opening(self) -> float:
        left, right = self.scene.obs["robot0_gripper_qpos"]
        return float(np.clip((left - right - CLOSED_GAP_M) / panda.GRIP_SPAN_M, 0.0, 1.0))

    def site_pose_libero(self) -> tuple[np.ndarray, np.ndarray]:
        """Native grip-site pose, before the shared servo's frame transform."""
        return self.data.site_xpos[self.kin.site], self.data.site_xmat[self.kin.site].reshape(3, 3)

    def tcp_pose(self) -> np.ndarray:
        position, rotation = self.site_pose_libero()
        pose = np.eye(4)
        pose[:3, 3] = position
        # Panda: +site Z points out of the wrist, -site X is the closing line.
        pose[:3, :3] = virtual_rotation(rotation)
        return pose

    def tcp_velocity(self) -> tuple[np.ndarray, np.ndarray]:
        mj = self.kin.mujoco
        velocity = np.empty(6)
        mj.mj_objectVelocity(self.kin.model, self.data, mj.mjtObj.mjOBJ_SITE, self.kin.site, velocity, 0)
        return velocity[3:], velocity[:3]

    @property
    def base_rot(self) -> np.ndarray:
        # OSC composes both its translation and its left-multiplied axis-angle
        # delta in the right_center frame, not the wrist or the initial base.
        return self.osc.origin_ori if self.osc.input_ref_frame == "base" else self.frame.rot

    def set_aperture(self, opening: float) -> None:
        # PandaGripper integrates sign(action) * speed in [-1, 1]. Its first
        # actuator goes from -1 (closed) to +1 (open). A zero input holds that
        # actuator target, even when an object stops the fingers short of it.
        self._finger_target = 2.0 * opening - 1.0

    def finger_action(self) -> float:
        error = float(self.fingers.current_action[0]) - self._finger_target
        # Pick the nearest discrete target, without oscillating at a midpoint.
        if abs(error) <= self.fingers.speed / 2 + 1e-9:
            return 0.0
        return math.copysign(1.0, error)

    def act(self, action: np.ndarray, posture: np.ndarray | None = None) -> bool:
        """One arm-mode action (six normalized OSC offsets, then the gripper).

        The shared planner supplies a posture as well as its FK waypoint. The
        twelve native channels have no null-space command: track the waypoint
        and leave the redundant joint to the unmodified Panda controller.
        """
        if self.over():
            return False
        if action[6]:
            self.set_aperture(0.0 if action[6] > 0 else 1.0)
        native = np.zeros(self._shape)
        native[self._arm] = np.clip(action[:6], -1.0, 1.0)
        native[self._grip] = self.finger_action()
        native[-1] = -1.0  # update OSC goal from the achieved pose
        self.scene.step(native)
        return True

    def drive(self, velocity: np.ndarray, *, first: bool) -> None:
        # The base controller transforms its input slice *in place*. Never
        # reuse a previous step's transformed values as local commands.
        native = np.zeros(self._shape)
        native[self._base] = velocity
        native[self._grip] = self.finger_action()
        # Reset stores a world-space goal; a blocked move can also leave a
        # stale one. Anchor to the achieved pose on the first drive step,
        # then hold that desired base-relative pose. Both modes drive the base.
        native[-1] = -1.0 if first else 1.0
        self.scene.step(native)


class Motion:
    """Per-episode arm, gripper and mobile-base control of one PandaOmron."""

    def __init__(self, scene: Any):
        self.scene = scene
        self._arm = _Panda(scene)
        self._session = panda.Session(self._arm)

    def state(self) -> dict[str, Any]:
        obs = self.scene.obs
        arm = self._arm
        pitch, yaw, roll = rk.angles(arm.tcp_pose()[:3, :3])
        # robosuite's eef_pos is the grip *site*, but its legacy eef_quat
        # is the wrist *body*. Pair the latter with the actual flange position.
        return {
            "tcp_pos": np.asarray(obs["robot0_eef_pos"]).tolist(),
            "pitch": pitch,
            "yaw": yaw,
            "roll": roll,
            "eef_pos": arm.data.xpos[arm.kin.hand].tolist(),
            "eef_quat": np.asarray(obs["robot0_eef_quat"]).tolist(),
            "gripper": arm.opening(),
            "joints": arm.joints().tolist(),
            "base_pos": np.asarray(obs["robot0_base_pos"]).tolist(),
            "base_quat": np.asarray(obs["robot0_base_quat"]).tolist(),
        }

    def execute(self, name: str, kwargs: dict[str, Any]) -> dict[str, Any]:
        if name == "move_base":
            velocity = _floats([kwargs.get(k, 0) for k in ("forward", "lateral", "turn")], 3, "velocity")
            return self._move_base(np.clip(velocity, -1.0, 1.0))
        if name == "navigate_to":
            return self._navigate(np.asarray(_floats(kwargs["xy"], 2, "xy")))
        if kwargs.get("arm", "right") != "right":
            return {"error": "PandaOmron has only the 'right' arm"}
        if name == "grip":
            return self._grip(_command(kwargs["gripper"], allow_keep=False), kwargs.get("opening"))
        if name == "home":
            return self._home()
        if name == "move_pose":
            # Plan on scratch MjData at the *current* base and torso pose,
            # including after a turn. No live simulator state is written.
            self._arm.kin.scratch.qpos[:] = self._arm.data.qpos
            return panda.move_pose(
                self._session,
                xyz=kwargs["xyz"],
                gripper=_command(kwargs.get("gripper", 0), allow_keep=True),
                path=kwargs.get("path", "auto"),
                **{k: _angle(kwargs.get(k), k) for k in ("pitch", "yaw", "roll")},
            )
        raise ValueError(f"unknown RoboCasa motion: {name!r}")

    def _grip(self, command: int, opening: float | None) -> dict[str, Any]:
        if opening is not None and (command != -1 or not 0.0 < float(opening) <= 1.0):
            return {"error": "opening goes with OPEN and must be in (0, 1]"}
        arm = self._arm
        start = self.scene.steps
        pose = arm.tcp_pose()
        before = last = arm.opening()
        closing = command > 0
        arm.set_aperture(0.0 if closing else 1.0 if opening is None else float(opening))
        self._session.grip_command = command
        stopped = False
        for _ in range(panda.GRIP_MAX_ACTIONS):
            if arm.over():
                break
            used, outcome = panda.servo(self._session, [pose], 0.0, max_actions=1)
            if not used and outcome != "over":
                arm.act(np.zeros(7))  # at the requested pose; still advance the fingers
            now = arm.opening()
            stopped = self.scene.steps - start >= 2 and abs(now - last) < panda.GRIP_STILL
            last = now
            if stopped and not arm.finger_action():
                break
        holding = closing and stopped and last > panda.HOLD_MIN_OPENING
        width = panda.GRIP_ZERO_M + panda.GRIP_SPAN_M * last if holding else 0.0
        return {
            "arm": "right",
            "gripper": "closed" if closing else "open",
            "opening": last,
            "opening_before": before,
            "holding": holding,
            "width_m": width if closing else None,
            "steps_used": self.scene.steps - start,
            "status": {"step": self.scene.steps, "step_limit": self.scene.limit},
        }

    def _home(self) -> dict[str, Any]:
        arm = self._arm
        start = self.scene.steps
        best = math.inf
        improved = start
        while True:
            q = arm.joints()
            delta = arm.start_joints - q
            error = float(np.max(np.abs(delta)))
            if error <= HOME_TOL_RAD or arm.over() or self.scene.steps - start >= panda.MAX_MOTION_ACTIONS:
                break
            if error < best - 0.001:
                best, improved = error, self.scene.steps
            elif self.scene.steps - improved >= panda.HELD_ACTIONS:
                break
            # Recompute FK with the actual mobile base every step. A stored
            # world-space pose would send the wrist back across the kitchen.
            arm.kin.scratch.qpos[:] = arm.data.qpos
            goal = arm.kin.fk(q + delta * min(1.0, panda.JOINT_STEP_RAD / error))
            current = arm.tcp_pose()
            v, w = arm.tcp_velocity()
            dp = goal[:3, 3] - current[:3, 3] - panda.LEAD_S * v
            dr = rotvec(goal[:3, :3] @ current[:3, :3].T) - panda.LEAD_S * w
            action = np.zeros(7)
            action[:3] = arm.base_rot.T @ dp / panda.SPAN_M
            action[3:6] = arm.base_rot.T @ dr / panda.SPAN_RAD
            arm.act(action)
        return {
            "arm": "right",
            "reached": error <= HOME_TOL_RAD,
            "max_joint_error_rad": error,
            "steps_used": self.scene.steps - start,
        }

    def _base_result(self, start: int, reached: bool) -> dict[str, Any]:
        return {
            "reached": reached,
            "base_pos": np.asarray(self.scene.obs["robot0_base_pos"]).tolist(),
            "steps_used": self.scene.steps - start,
        }

    def _move_base(self, velocity: np.ndarray) -> dict[str, Any]:
        start = self.scene.steps
        for i in range(_BASE_STEPS):
            if self.scene.over():
                break
            self._arm.drive(velocity, first=i == 0)
        return self._base_result(start, self.scene.steps - start == _BASE_STEPS)

    def _navigate(self, target: np.ndarray) -> dict[str, Any]:
        start = self.scene.steps
        best = math.inf
        improved = start
        while True:
            error = target - self.scene.obs["robot0_base_pos"][:2]
            distance = float(np.linalg.norm(error))
            if distance <= _NAV_TOL_M or self.scene.over() or self.scene.steps - start >= _NAV_STEPS:
                break
            if distance < best - 0.001:
                best, improved = distance, self.scene.steps
            elif self.scene.steps - improved >= panda.HELD_ACTIONS:
                break
            # RoboCasa's PandaOmron takes holonomic velocity in the *current*
            # base frame. Project the world error onto its forward and left
            # axes every step, including after a turn or contact. Ease in.
            rotation = self._arm.base.get_base_pose()[1]
            velocity = np.zeros(3)
            velocity[:2] = rotation[:2, :2].T @ error / max(distance, 0.05)
            self._arm.drive(velocity, first=self.scene.steps == start)
        return self._base_result(start, distance <= _NAV_TOL_M)
