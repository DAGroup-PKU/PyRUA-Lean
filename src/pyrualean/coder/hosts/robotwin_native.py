# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""A RoboTwin toolkit that needs nothing but RoboTwin's own evaluation client.

RoboTwin evaluates a policy through XPolicyLab: its client (``scripts/eval_policy_xpolicylab.py``)
owns the simulator, sends an observation and asks for joint targets.  This module is what the
robot class needs on top of it, the RoboTwin twin of
:mod:`.robodojo_native`:

* :func:`normalise` turns the client's observation into the shape RoboDojo's has, which is
  what the robot class and the recorded steps read: per arm the measured joint angles, the
  end-effector link's pose and the measured gripper opening; per camera the colour image,
  the depth image in metres, the intrinsic matrix and the camera's pose in the world
  (RoboDojo's convention: the camera looks down its own -z axis with +y up).
* :class:`Rig` is how the tools of :mod:`.robotwin_dojo_tools` reach the simulator: the
  state, the episode's step count and budget, native actions (one ``qpos`` action of the
  client each) and a camera's world map.
* :class:`RobotwinToolkit` runs the tools, records a step after each state-changing one and
  wraps its result in the envelope :func:`pyrualean.coder._backend.unwrap` reads;
  :class:`.robodojo_native.NativeBackend` serves it to the robot class.

What RoboTwin's client does not send by itself and the adapter's wrapper of it adds
(``integrations/xpolicylab/PyRUA_Lean_RoboTwin/robotwin_client.py``): the measured arm and
finger joint positions (RoboTwin's own state holds the commands) and the episode's step
count and limit, both under ``additional_info["pyrualean"]``; a depth image and 640 x 480
cameras, which are switches of RoboTwin's task configuration.

Under the coder harness the toolkit presents the scene in the canonical frame
(``canonical=True``; ``pyrualean.coder.harness.canonical_shift`` from the table height of the first
head picture and the arm bases): the kinematics' bases and table move by the shift
(:func:`.robotwin_kinematics.configure`), and so does every camera's pose read from the client,
so poses, world maps, measured objects and motion targets are all in that frame.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from . import robotwin_dojo_tools as tools
from . import robotwin_kinematics as kin
from .robodojo_native import Cancelled, NativeBackend, Steps
from .xpolicylab_bridge import STATUS_KEY

CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
STATEFUL = frozenset({"move_pose", "grip", "home"})
#: Under ``additional_info["pyrualean"]``: what the client wrapper measured.
MEASURED_KEY = "measured"
#: A depth image whose median is above this is in millimetres (RoboTwin's own unit).
_MM_ABOVE = 20.0


def camera_pose(extrinsic: Any) -> np.ndarray:
    """A camera's pose in the world, 4 x 4, looking down its own -z axis with +y up.

    RoboTwin sends ``extrinsic_cv``: world to camera, 3 x 4 (or 4 x 4), in OpenCV's camera
    axes (x right, y down, z forward).  Inverted, with y and z flipped, it is the pose
    RoboDojo's ``extrinsic_matrix`` holds.
    """

    e = np.asarray(extrinsic, dtype=np.float64)
    if e.shape == (3, 4):
        e = np.vstack([e, [0.0, 0.0, 0.0, 1.0]])
    if e.shape != (4, 4):
        raise ValueError(f"a camera extrinsic must be 3 x 4 or 4 x 4, got {e.shape}")
    return np.linalg.inv(e) @ np.diag([1.0, -1.0, -1.0, 1.0])


def depth_metres(raw: Any) -> np.ndarray:
    """A depth image along the optical axis in metres, H x W (RoboTwin's is in millimetres)."""

    depth = np.asarray(raw, dtype=np.float64)
    if depth.ndim == 3:
        depth = depth[..., 0]
    seen = depth[np.isfinite(depth) & (depth > 0)]
    if depth.dtype.kind in "iu" or (len(seen) and float(np.median(seen)) > _MM_ABOVE):
        depth = depth * 1e-3
    return depth


def world_map(depth: np.ndarray, intrinsic: Any, pose: np.ndarray) -> np.ndarray:
    """The world point every pixel shows (H x W x 3, NaN where the depth is not valid)."""

    k = np.asarray(intrinsic, dtype=np.float64)
    fx, fy, cx, cy = k[0, 0], k[1, 1], k[0, 2], k[1, 2]
    h, w = depth.shape
    cols, rows = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    d = np.where(np.isfinite(depth) & (depth > 0), depth, np.nan)
    cam = np.stack([(cols - cx) / fx * d, -(rows - cy) / fy * d, -d], axis=-1)
    return cam @ pose[:3, :3].T + pose[:3, 3]


def _floats(value: Any) -> list[float]:
    return [float(v) for v in np.asarray(value, dtype=np.float64).reshape(-1)]


def status_of(obs: dict[str, Any]) -> dict[str, Any]:
    info = (obs.get("additional_info") or {}).get(STATUS_KEY)
    return dict(info) if isinstance(info, dict) else {}


def lacking(obs: dict[str, Any]) -> list[str]:
    """What robot ``robotwin_xpl`` reads and this observation does not hold."""

    head = (obs.get("vision") or {}).get("cam_head") or {}
    measured = status_of(obs).get(MEASURED_KEY) or {}
    return [
        name
        for name, got in (
            ("depth image", head.get("depth") is not None),
            ("intrinsic_matrix", head.get("intrinsic_matrix") is not None),
            (
                "extrinsics_matrix",
                head.get("extrinsics_matrix") is not None
                or head.get("extrinsic_matrix") is not None,
            ),
            (
                "measured joint positions",
                all(
                    measured.get(f"{arm}_{part}") is not None
                    for arm in kin.ARMS
                    for part in ("arm", "fingers")
                ),
            ),
            ("step count and limit", status_of(obs).get("step_limit") is not None),
        )
        if not got
    ]


def normalise(obs: dict[str, Any], shift: Any = None) -> dict[str, Any]:
    """RoboTwin's XPolicyLab observation in the shape RoboDojo's has.

    ``shift`` (a ``pyrualean.coder.harness.FrameShift``) moves every camera's pose into the
    episode's
    frame; the arms' poses come from :mod:`.robotwin_kinematics`, which is configured with it.

    ``state`` gets, per arm, ``<arm>_arm_joint_state`` (the six MEASURED joint angles),
    ``<arm>_ee_pose`` (the end-effector link's pose [x, y, z, qw, qx, qy, qz], from them) and
    ``<arm>_ee_joint_state`` (the measured opening, 1.0 = open), and what the tools read
    beside: ``qpos_target14`` (the commands both arms and grippers hold), ``arm_qpos_real12``,
    ``<arm>_finger_qpos``, ``<arm>_gripper`` (the gripper command, 0 .. 1).  ``vision`` gets
    per camera ``color``, ``shape``, ``intrinsic_matrix``, ``extrinsic_matrix`` (the pose,
    see :func:`camera_pose`) and ``depth`` in metres.
    """

    raw = obs.get("state") or {}
    measured = status_of(obs).get(MEASURED_KEY) or {}
    state: dict[str, Any] = {}
    targets: list[float] = []
    real: list[float] = []
    for arm in kin.ARMS:
        target = _floats(raw[f"{arm}_arm_joint_state"])
        command = _floats(raw[f"{arm}_ee_joint_state"])[0]
        joints = measured.get(f"{arm}_arm")
        q = _floats(joints) if joints is not None else target
        fingers = measured.get(f"{arm}_fingers")
        targets += [*target, command]
        real += q
        state[f"{arm}_gripper"] = command
        if fingers is not None:
            state[f"{arm}_finger_qpos"] = _floats(fingers)
        pose = kin.fk(arm, q)
        state[f"{arm}_arm_joint_state"] = q
        state[f"{arm}_ee_pose"] = [*(float(v) for v in pose[:3, 3]), *kin.quat_wxyz(pose[:3, :3])]
        state[f"{arm}_ee_joint_state"] = tools._opening(state, arm)
    state["qpos_target14"] = targets
    state["arm_qpos_real12"] = real
    vision: dict[str, Any] = {}
    for name in CAMERAS:
        cam = (obs.get("vision") or {}).get(name)
        if not isinstance(cam, dict) or cam.get("color") is None:
            continue
        color = np.ascontiguousarray(np.asarray(cam["color"])[..., :3].astype(np.uint8))
        entry: dict[str, Any] = {
            "color": color,
            "shape": [int(color.shape[0]), int(color.shape[1]), 3],
        }
        if cam.get("intrinsic_matrix") is not None:
            entry["intrinsic_matrix"] = np.asarray(cam["intrinsic_matrix"], dtype=np.float64)
        extrinsic = cam.get("extrinsics_matrix")
        if extrinsic is not None:
            entry["extrinsic_matrix"] = camera_pose(extrinsic)
        elif cam.get("extrinsic_matrix") is not None:  # already a pose
            entry["extrinsic_matrix"] = np.asarray(cam["extrinsic_matrix"], dtype=np.float64)
        if shift is not None and entry.get("extrinsic_matrix") is not None:
            entry["extrinsic_matrix"] = shift.pose(entry["extrinsic_matrix"])
        if cam.get("depth") is not None:
            entry["depth"] = depth_metres(cam["depth"])
        vision[name] = entry
    instruction = obs.get("instruction")
    if not instruction and obs.get("instructions"):
        instruction = obs["instructions"][0]
    return {
        "state": state,
        "vision": vision,
        "instruction": str(instruction or ""),
        "status": status_of(obs),
    }


class Rig:
    """RoboTwin's state, native actions and pictures over an XPolicyLab bridge.

    ``env`` is a :class:`.xpolicylab_bridge.BridgeEnv`: ``get_obs()``, ``step(action)``,
    ``get_status()`` and ``episode_over()``.
    """

    def __init__(self, env: Any, shift: Any = None) -> None:
        self.env = env
        #: the frame the observation is read in (None: RoboTwin's own)
        self.shift = shift
        self._raw: Any = None
        self._obs: dict[str, Any] | None = None
        self._world: dict[str, np.ndarray] = {}
        self._limit: int | None = None

    def set_shift(self, shift: Any) -> None:
        """Read the observation in another frame from now on (the kinematics are told apart)."""

        self.shift = shift
        self._obs, self._world, self._raw = None, {}, None

    # -- observation ---------------------------------------------------------------------------

    def obs(self) -> dict[str, Any]:
        raw = self.env.get_obs()
        if raw is not self._raw or self._obs is None:
            self._obs, self._world, self._raw = normalise(raw, self.shift), {}, raw
        return self._obs

    def state(self) -> dict[str, Any]:
        return self.obs()["state"]

    def status(self) -> dict[str, Any]:
        """``step`` and ``step_limit`` of the episode (the limit as the client first gave it)."""

        raw = self.env.get_status()
        raw = raw if isinstance(raw, dict) else {}
        try:
            step: int | None = int(raw.get("step"))
        except (TypeError, ValueError):
            step = None
        if self._limit is None and not raw.get("over"):
            try:
                self._limit = int(raw.get("step_limit"))
            except (TypeError, ValueError):
                self._limit = None
        return {"step": step, "step_limit": self._limit}

    def spent(self) -> bool:
        status = self.status()
        return (
            status["step"] is not None
            and status["step_limit"] is not None
            and status["step"] >= status["step_limit"]
        )

    def solved(self) -> bool:
        """The client has ended the episode as a success."""

        over = getattr(getattr(self.env, "bridge", None), "over", None)
        return bool((over or {}).get("success"))

    def over(self) -> bool:
        """No more action is taken: the client ended the episode, or the budget is spent."""

        return bool(self.env.episode_over()) or self.spent()

    # -- action --------------------------------------------------------------------------------

    def run(self, actions: Any, check: Callable[[], None] | None = None) -> int:
        """Have the client take native ``qpos`` actions (rows of 14: left six joints and
        gripper command, right the same), one at a time; returns how many it took."""

        taken = 0
        for row in np.asarray(actions, dtype=np.float64).reshape(-1, 14):
            if self.over():
                break
            if check is not None:
                check()
            action = {
                "left_arm_joint_state": [float(v) for v in row[0:6]],
                "left_ee_joint_state": [float(row[6])],
                "right_arm_joint_state": [float(v) for v in row[7:13]],
                "right_ee_joint_state": [float(row[13])],
            }
            _obs, _reward, ended, _info = self.env.step(action)
            taken += 1
            if ended:
                break
        return taken

    # -- pictures ------------------------------------------------------------------------------

    def depth(self, camera: str) -> np.ndarray | None:
        cam = self.obs()["vision"].get(camera) or {}
        return cam.get("depth")

    def view(self, camera: str) -> tuple[np.ndarray, np.ndarray] | None:
        """(colour image H x W x 3 uint8, world map H x W x 3) of the current observation."""

        cam = self.obs()["vision"].get(camera)
        if cam is None:
            return None
        if camera not in self._world:
            if any(
                cam.get(key) is None for key in ("depth", "intrinsic_matrix", "extrinsic_matrix")
            ):
                return None
            self._world[camera] = world_map(
                cam["depth"], cam["intrinsic_matrix"], cam["extrinsic_matrix"]
            )
        return cam["color"], self._world[camera]


class _Primitives:
    """What the tools of :mod:`.robotwin_dojo_tools` are bound to."""

    colour_only = False

    def __init__(self, rig: Rig, sam3_client: Any) -> None:
        self.rig = rig
        self.env = rig.env
        self.sam3_client = sam3_client
        self.native_actions = 0
        self.cancelled = threading.Event()

    def _check_cancelled(self) -> None:
        if self.cancelled.is_set():
            raise Cancelled()


class RobotwinToolkit:
    """The robot's tools over RoboTwin's evaluation client, with the steps they record.

    ``canonical`` presents the scene in the canonical frame (the coder harness): the shift is
    worked out from this scene's table height and the arm bases, and the kinematics and the
    cameras are moved by it before the first step is recorded.
    """

    def __init__(self, env: Any, sam3_client: Any, out_dir: Path, canonical: bool = False) -> None:
        self.rig = Rig(env)
        lacks = lacking(env.get_obs())
        if lacks:
            raise RuntimeError(
                f"the evaluation client sends no {' / '.join(lacks)}: start RoboTwin's client "
                "through the adapter (integrations/xpolicylab/PyRUA_Lean_RoboTwin: "
                "setup_eval_env_client.sh runs robotwin_client.py, which adds them)"
            )
        self._primitives = _Primitives(self.rig, sam3_client)
        self.state = Steps(out_dir)
        self._lock = threading.Lock()
        view = self.rig.view("cam_head")
        assert view is not None
        #: this scene's table height in RoboTwin's frame, from the head camera's first depth image
        self.native_table_z = tools.table_height_of(view[1])
        #: the shift into the canonical frame (``pyrualean.coder.harness.FrameShift``), or None
        self.shift = None
        if canonical:
            from ..harness import CANONICAL_TABLE_Z, canonical_shift

            self.shift = canonical_shift(
                self.native_table_z, {arm: kin.NATIVE_BASES[arm][0] for arm in kin.ARMS}
            )
            kin.configure(table_z=CANONICAL_TABLE_Z, offset=self.shift.offset)
        else:
            kin.configure(table_z=self.native_table_z)
        # read again: the poses of the arms come from the kinematics just configured (an earlier
        # episode of this process may have left another frame in them), the cameras' from the shift
        self.rig.set_shift(self.shift)
        #: the table height of the episode's frame
        self.table_z = kin.TABLE_Z
        state = self.rig.state()
        self.start_joints = {arm: tools._joints(state, arm) for arm in tools.ARMS}
        self._tools = tools.handlers(self, self.start_joints)
        self._record()

    # -- records -------------------------------------------------------------------------------

    def _status(self) -> dict[str, Any]:
        return self.rig.status()

    def _record(self) -> int:
        obs = self.rig.obs()
        solved = self.rig.solved()
        # a solved episode is over without being truncated: Steps.record reads "over" as spent
        step = self.state.record(obs, self.rig.status())
        record = self.state.records[step]
        record["terminated"] = solved
        record["truncated"] = bool(self.rig.spent() or (self.rig.over() and not solved))
        record["status"] = self.rig.status()
        return step

    def _envelope(self, step: int, tool: str | None, payload: dict[str, Any]) -> dict[str, Any]:
        index = self.state.index(step)
        record = self.state.records[index]
        return {
            "step": index,
            "task_language": record["instruction"],
            "terminated": bool(record.get("terminated")),
            "truncated": record["truncated"],
            "state": {
                "state": record["state"],
                "instruction": record["instruction"],
                "cameras": record["cameras"],
                "status": record.get("status") or {},
            },
            "log": {"tool": tool, "result": payload},
        }

    # -- the toolkit interface -------------------------------------------------------------------

    def execute_tool(self, name: str, input_dict: dict[str, Any]) -> dict[str, Any]:
        """Run one tool; a state-changing one answers with the step it recorded."""

        kwargs = dict(input_dict or {})
        if name == "view_env_state":
            try:
                return self._envelope(int(kwargs.get("step", -1)), name, {})
            except IndexError as exc:
                return {"error": str(exc)}
        handler = self._tools.get(name)
        if handler is None:
            return {"error": f"this RoboTwin host has no tool {name!r}"}
        with self._lock:
            try:
                payload = handler(**kwargs)
            except Cancelled:
                payload = {"interrupted": True, "code": "tool_cancelled"}
            except TypeError as exc:
                return {"error": f"{name}: {exc}"}
            if name not in STATEFUL:
                return payload
            return self._envelope(self._record(), name, payload)

    def conclude(self) -> None:
        """The policy has finished: the client ends the episode with the verdict it has."""

        conclude = getattr(self._primitives.env, "conclude", None)
        if callable(conclude):
            conclude()

    def solved(self) -> bool:
        return self.rig.solved()

    def episode_record(self) -> dict[str, Any]:
        """What the client noted of its checks (``first_solved_step``), or ``{}``."""

        record = getattr(self._primitives.env, "episode_record", None)
        return dict(record() or {}) if callable(record) else {}

    def episode_over(self) -> bool:
        over = getattr(self._primitives.env, "episode_over", None)
        return bool(over()) if callable(over) else False

    def cancel_active_and_wait(self) -> None:
        self._primitives.cancelled.set()

    def close(self) -> None:
        self._primitives.cancelled.set()


class RobotwinBackend(NativeBackend):
    """A :class:`RobotwinToolkit` as a :class:`pyrualean.coder.Backend`."""


__all__ = [
    "CAMERAS",
    "MEASURED_KEY",
    "Rig",
    "RobotwinBackend",
    "RobotwinToolkit",
    "camera_pose",
    "depth_metres",
    "lacking",
    "normalise",
    "status_of",
    "world_map",
]
