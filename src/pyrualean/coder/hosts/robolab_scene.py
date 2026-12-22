# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""One RoboLab task in this process, in the coder harness's canonical frame.

RoboLab (NVlabs/RoboLab, Isaac Lab on Isaac Sim) evaluates a policy through a server-client loop:
every control step the policy gets the observation and returns an action.  The robot
``robolab_xpl`` (RoboDojo's depth primitives on RoboLab) needs more of the simulator than that:
the arm's link poses for the kinematics' boot check, cameras with depth and their matrices, the
task's success check on demand.  So the environment is built here, in the process that runs the
tools, the way RoboLab's own runners build it (:func:`robolab.core.environments.runtime.create_env`
on the DROID registration with joint-position actions, ``auto_register_droid_envs``):

* the cell ``(task, seed)`` is one of RoboLab-120's tasks (the task class's name, e.g.
  ``BananaInBowlTask``) and an initial layout: seed 0 is the scene as authored (RoboLab's
  benchmark), seed ``s > 0`` RoboLab's own initial-pose randomization
  (``make_init_pose_event(noise_m=INIT_POSE_NOISE_M)``) at episode index ``s``;
* the instruction is the task's ``default`` one; the success check is the task's own (its
  termination terms other than ``time_out``, any of which ends a RoboLab episode as a success);
* the native action is RoboLab's control step (15 Hz: ``dt = 1/120``, ``decimation = 8``): seven
  joint targets for the Panda (``DroidJointPositionActionCfg``'s arm term, as is) and a target for
  the Robotiq's ``finger_joint``.  RoboLab's gripper term is binary (0 open, pi/4 closed); here the
  same joint takes any target between those two (a joint-position term on ``finger_joint``), so
  that ``set_gripper`` can open part way, as on the other stations.  Open and close send RoboLab's
  own two targets;
* the budget is the task's ``episode_length_s`` at 15 Hz.

What differs from RoboLab's runner changes no physics: the two cameras the harness uses (RoboLab's
default DROID preset, the left over-shoulder camera and the wrist camera) render depth as well
(``data_types`` rgb + depth: RoboLab's ``with_depth``), the viewport camera is not built, and the
termination terms are taken out of the environment (it
would freeze the episode the moment the task holds): the scene checks them itself after every
native action (the ``evaluator`` protocol ends the episode then; under ``finish``,
:mod:`pyrualean.coder.episode_end`, the first action after which they held is noted and
:meth:`RobolabScene.conclude` asks them once more when the policy has finished).

The canonical frame (``pyrualean.coder.harness``): x from the robot's left to its right, y away
from the
robot, z up; the table top at z = 0.765, the arm's base at x = 0, y = -0.45.  RoboLab's robot faces
+x as LIBERO's does, so :class:`.libero_scene.Frame` turns RoboLab's world by 90 degrees about z and
shifts it.
"""

from __future__ import annotations

import math
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .libero_scene import Frame
from .robolab_kinematics import PANDA_LIMITS, RobolabKinematics

#: RoboLab's control rate (``dt = 1/120`` s, ``decimation = 8``): native actions per second.
CONTROL_HZ = 15
#: The harness's camera names -> RoboLab's default camera preset for DROID (``WRIST_LEFT``): the
#: left
#: over-shoulder camera (``OverShoulderLeftCameraCfg``, DROID's ``exterior_image_1_left``: beside
#: the
#: robot's left shoulder, 0.66 m above the table, looking ahead and to the right over the table)
#: and the
#: wrist camera (``DroidCfg.wrist_cam``), both as RoboLab configures them (1280 x 720).  RoboLab's
#: ``HeadCameraCfg`` is not used: its quaternion is written (x, y, z, w) where Isaac Lab reads (w,
#: x, y, z),
#: and the picture comes out turned a quarter turn (up = the robot's right).
CAMERAS = {"cam_head": "over_shoulder_left_camera", "cam_right_wrist": "wrist_cam"}
#: The one arm, by the coder harness's name for a station's single arm (LIBERO's too).
ARM = "right"
#: RoboLab's gripper targets (``finger_joint``, radians): open and closed.
FINGER_OPEN = 0.0
FINGER_CLOSED = math.pi / 4
#: An initial layout other than the authored one: RoboLab's ``--init-pose-noise`` this many metres
#: (yaw RoboLab's default for it).
INIT_POSE_NOISE_M = 0.05
#: The Panda's joints and the Robotiq's driven joint, by name.
ARM_JOINTS = tuple(f"panda_joint{i}" for i in range(1, 8))
FINGER_JOINT = "finger_joint"
#: Bodies of the gripper: its base flange and the two inner fingers (the pads are part of them).
GRIPPER_BASE = "base_link"
FINGERS = ("left_inner_finger", "right_inner_finger")
#: The pads: the part of a finger's mesh within this distance of the fingertip along the pointing
#: direction; its inner face is the points within PAD_FACE_M of the finger's innermost point there.
PAD_LENGTH_M = 0.035
PAD_FACE_M = 0.002
#: The grasp point lies on the pointing direction this far short of the fingertips, between the
#: pads:
#: the other stations' convention (RoboDojo 13 mm, RoboTwin 11 mm, LIBERO 11.4 mm), the middle of
#: the
#: Robotiq's pads.
GRASP_SHORT_OF_TIP_M = 0.012
#: The pads' inner faces this far apart read as closed (opening 0): RoboLab's closed target on
#: nothing
#: settles at 0.53 mm (measured on BananaInBowlTask); open is the distance at the episode's
#: start (RoboLab's open target: 83.7 mm).
CLOSED_GAP_M = 0.0005
#: The robot's pixels in a picture (``robot_pixels``): world points within this distance of a
#: segment of the arm's chain (link 0 .. link 7, the gripper's base, the pads) are the robot's.
ARM_RADIUS_M = 0.065
GRIPPER_RADIUS_M = 0.05

_APP: dict[str, Any] = {}


def launch(*, headless: bool = True) -> Any:
    """Isaac Sim's app, once per process (RoboLab's runners: ``AppLauncher`` with cameras on).
    The GPU is ``cuda:0`` of the process (``CUDA_VISIBLE_DEVICES`` chooses it)."""

    if "app" in _APP:
        return _APP["app"]
    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    import cv2  # noqa: F401  (RoboLab: "must import this before isaaclab")
    from isaaclab.app import AppLauncher

    launcher = AppLauncher(headless=headless, enable_cameras=True, device="cuda:0")
    _APP["launcher"] = launcher
    _APP["app"] = launcher.app
    return launcher.app


def _np(x: Any) -> np.ndarray:
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x)


def _rot_of_wxyz(q: Sequence[float]) -> np.ndarray:
    w, x, y, z = (float(v) for v in q)
    n = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def _pose(pos: Sequence[float], quat_wxyz: Sequence[float]) -> np.ndarray:
    t = np.eye(4)
    t[:3, :3] = _rot_of_wxyz(quat_wxyz)
    t[:3, 3] = [float(v) for v in pos]
    return t


def _segment_distance(points: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ab = b - a
    denom = float(ab @ ab)
    if denom < 1e-12:
        return np.linalg.norm(points - a, axis=-1)
    t = np.clip(((points - a) @ ab) / denom, 0.0, 1.0)
    return np.linalg.norm(points - (a + t[..., None] * ab), axis=-1)


class RobolabScene:
    """One RoboLab task, built in this process (module docstring)."""

    def __init__(
        self,
        task: str,
        seed: int,
        out_dir: Path,
        *,
        max_env_steps: int | None = None,
        tip_keep_m: float = 0.002,
        joint_keep_m: float = 0.015,
        end_on_success: bool = True,
    ) -> None:
        launch()
        import robolab.constants as rc
        import torch

        self.torch = torch
        self.task_name, self.seed = str(task), int(seed)
        rc.ENABLE_SUBTASK_PROGRESS_CHECKING = False
        rc.RECORD_IMAGE_DATA = False
        rc.set_output_dir(str(Path(out_dir) / "robolab"))
        from robolab.core.environments.config import parse_env_cfg
        from robolab.core.environments.runtime import create_env
        from robolab.registrations.droid.auto_env_registrations_jointpos import (
            auto_register_droid_envs,
        )
        from robolab.registrations.droid.camera_presets import WRIST_LEFT

        auto_register_droid_envs(
            task=[self.task_name], cameras=WRIST_LEFT, lazy_sensor_update=False
        )
        cfg = parse_env_cfg(self.task_name, device="cuda:0", num_envs=1, use_fabric=True)
        self._configure(cfg)
        events = None
        if self.seed > 0:
            from robolab.core.events.reset_pose import make_init_pose_event

            events = make_init_pose_event(noise_m=INIT_POSE_NOISE_M)
        self.env, self.env_cfg = create_env(
            cfg,
            device="cuda:0",
            seed=int(cfg.seed or 0),
            num_envs=1,
            events=events,
            instruction_type=["default"],
        )
        env = self.env
        # the episode index that seeds RoboLab's initial-pose randomization (``run_index * num_envs
        # + env_id``)
        env.run_index = self.seed
        env.reset()
        env.reset()
        self.robot = env.scene["robot"]
        names = list(self.robot.data.joint_names)
        self._arm_ids = [names.index(n) for n in ARM_JOINTS]
        self._finger_id = names.index(FINGER_JOINT)
        bodies = list(self.robot.data.body_names)
        self.body_names = bodies
        self._link_ids = [bodies.index(f"panda_link{i}") for i in range(8)]
        self._gripper_id = next(i for i, n in enumerate(bodies) if n == GRIPPER_BASE)
        missing = [n for n in FINGERS if n not in bodies]
        if missing:
            raise RuntimeError(f"no finger bodies {missing} among the robot's bodies: {bodies}")
        self._pad_ids = [bodies.index(n) for n in FINGERS]
        self.task_language = self._instruction()
        # the frame: the robot's root, the table top under the workspace
        root = _pose(_np(self.robot.data.root_pos_w)[0], _np(self.robot.data.root_quat_w)[0])
        self.root_world = root
        self.table_z_world = self._table_height(root)
        self.frame = Frame.of(root[:3, 3], root[:3, :3], self.table_z_world)
        self.base_rot = root[:3, :3]
        limits = _np(self.robot.data.soft_joint_pos_limits)[0][self._arm_ids]
        if not np.all(np.isfinite(limits)):
            limits = np.asarray(PANDA_LIMITS, dtype=float)
        self.start_joints = self.joints().copy()
        self.kin = self._kinematics(limits, tip_keep_m, joint_keep_m)
        self.limit = (
            int(max_env_steps)
            if max_env_steps
            else int(round(float(self.episode_length_s) * CONTROL_HZ))
        )
        self.steps = 0
        self.finger_target = FINGER_OPEN
        self.open_gap = self.pad_gap()
        self.solved = False
        self.end_on_success = bool(end_on_success)
        self.first_solved_step: int | None = None
        self.concluded = False
        self.actions: list[list[float]] = []

    # -- building -------------------------------------------------------------------------------

    def _configure(self, cfg: Any) -> None:
        """The environment's changes (module docstring): depth on the two cameras, no other camera,
        the gripper term continuous, the termination terms checked here instead."""

        import isaaclab.envs.mdp as mdp

        scene = cfg.scene
        for name in CAMERAS.values():
            cam = getattr(scene, name)
            cam.data_types = ["rgb", "depth"]
        for name in list(vars(scene)):
            value = getattr(scene, name, None)
            if name not in CAMERAS.values() and type(value).__name__ in (
                "TiledCameraCfg",
                "CameraCfg",
            ):
                setattr(scene, name, None)
        scene.lazy_sensor_update = False
        obs = cfg.observations
        for group in ("image_obs", "viewport_cam"):
            if hasattr(obs, group):
                setattr(obs, group, None)
        cfg.actions.finger_joint = mdp.JointPositionActionCfg(
            asset_name="robot",
            joint_names=[FINGER_JOINT],
            preserve_order=True,
            use_default_offset=False,
        )
        terms = cfg.terminations
        self.episode_length_s = float(cfg.episode_length_s)
        self._success_terms: list[tuple[str, Any]] = []
        for name in list(vars(terms)):
            term = getattr(terms, name)
            if term is None or name.startswith("_"):
                continue
            if name != "time_out":
                self._success_terms.append((name, term))
            setattr(terms, name, None)
        if not self._success_terms:
            raise RuntimeError(f"task {self.task_name} has no success term")
        # no time-out: the budget is counted here (the task's episode length at 15 Hz)
        cfg.episode_length_s = 1.0e6

    def _instruction(self) -> str:
        ins = getattr(self.env_cfg, "instruction", None)
        if isinstance(ins, dict):
            return str(ins.get("default") or next(iter(ins.values())))
        return str(ins)

    def _table_height(self, root: np.ndarray) -> float:
        """The table top's height (RoboLab's world): the most frequent height, at 2 mm, of the head
        camera's points ahead of the robot (0.3 .. 0.9 m ahead, within 0.5 m to either side, within
        0.3 m of the robot's root height)."""

        view = self._raw_view("cam_head")
        world = self._world_raw(view)
        rel = world - root[:3, 3]
        ahead = rel @ root[:3, 0]
        side = rel @ root[:3, 1]
        up = rel[..., 2]
        keep = (
            np.isfinite(up)
            & (ahead > 0.3)
            & (ahead < 0.9)
            & (np.abs(side) < 0.5)
            & (np.abs(up) < 0.3)
        )
        z = np.round(world[..., 2][keep] / 0.002) * 0.002
        if z.size < 100:
            raise RuntimeError("the head camera sees no table ahead of the robot")
        values, counts = np.unique(z, return_counts=True)
        return float(values[int(np.argmax(counts))])

    def _finger_points(self) -> dict[str, np.ndarray]:
        """Each inner finger's mesh points (RoboLab's world, N x 3) as the stage authors them: the
        articulation at its rest pose, the gripper open (RoboLab's start)."""

        import omni.usd
        from pxr import Usd, UsdGeom

        stage = omni.usd.get_context().get_stage()
        root = stage.GetPrimAtPath("/World/envs/env_0/robot")
        found: dict[str, list[str]] = {name: [] for name in FINGERS}
        for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
            if prim.GetName() in found:
                found[prim.GetName()].append(str(prim.GetPath()))
        out: dict[str, np.ndarray] = {}
        time = Usd.TimeCode.Default()
        for name, paths in found.items():
            if not paths:
                raise RuntimeError(f"no prim {name} under the robot")
            top = stage.GetPrimAtPath(min(paths, key=len))
            pts = []
            for prim in Usd.PrimRange(top, Usd.TraverseInstanceProxies()):
                if not prim.IsA(UsdGeom.Mesh):
                    continue
                local = UsdGeom.Mesh(prim).GetPointsAttr().Get(time)
                if not local:
                    continue
                m = np.array(
                    UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(time), dtype=float
                )
                p = np.asarray(local, dtype=float)
                pts.append(np.c_[p, np.ones(len(p))] @ m)
            if not pts:
                raise RuntimeError(f"no mesh under {top.GetPath()}")
            out[name] = np.concatenate(pts)[:, :3]
        return out

    def _kinematics(
        self, limits: np.ndarray, tip_keep_m: float, joint_keep_m: float
    ) -> RobolabKinematics:
        """The chain (:mod:`.robolab_kinematics`) with this USD's tool, measured now in the
        canonical
        frame: ``panda_link7`` -> the gripper's base flange (``Robotiq_2F_85/base_link``) and the
        grasp
        point, the middle between the two pads' inner faces (the gripper open); checked against the
        simulator's links.  The pads come from the inner fingers' meshes: the part within
        PAD_LENGTH_M of the fingertip, its inner face.  Their points are kept in the fingers' own
        frames, so :meth:`pad_gap` measures the faces' distance at any opening."""

        fr = self.frame
        links_w = self._body_poses(self._link_ids)
        hand_w = self._body_poses([self._gripper_id])[0]
        fingers_w = self._body_poses(self._pad_ids)
        pts = self._finger_points()
        hand_o = hand_w[:3, 3]
        allp = np.concatenate([pts[n] for n in FINGERS])
        # the pointing direction and the closing line: the flange's own axes nearest to the fingers'
        # direction from it and to the line from the left finger to the right one
        axes = [hand_w[:3, k] * sgn for k in range(3) for sgn in (1.0, -1.0)]
        guess = allp.mean(axis=0) - hand_o
        pointing = max(axes, key=lambda a: float(a @ guess))
        across = pts[FINGERS[1]].mean(axis=0) - pts[FINGERS[0]].mean(axis=0)
        closing = max(
            (a for a in axes if abs(float(a @ pointing)) < 0.5), key=lambda a: float(a @ across)
        )
        d_tip = float(((allp - hand_o) @ pointing).max())
        faces, outer = [], 0.0
        for name, inward in ((FINGERS[0], 1.0), (FINGERS[1], -1.0)):
            p = pts[name]
            rel = p - hand_o
            pad = p[(rel @ pointing) > d_tip - PAD_LENGTH_M]
            side = (pad - hand_o) @ closing * inward  # larger = nearer the middle
            face = pad[side >= side.max() - PAD_FACE_M]
            faces.append(face.mean(axis=0))
            outer = max(outer, float(np.abs((pad - hand_o) @ closing).max()))
        mid = (faces[0] + faces[1]) / 2.0
        # the grasp point: between the pads, GRASP_SHORT_OF_TIP_M short of the fingertips
        mid = mid + pointing * (d_tip - GRASP_SHORT_OF_TIP_M - float((mid - hand_o) @ pointing))
        # the pads' face centres in the fingers' own frames (they move with the fingers)
        self._pad_local = [np.linalg.inv(fingers_w[i]) @ np.r_[faces[i], 1.0] for i in range(2)]
        # the gripper frame, canonical: x pointing, y the closing line; its sign gives roll 0 at
        # the start
        from . import robodojo_kinematics as rk

        pc, cc = fr.rotation(np.column_stack([pointing, closing, np.cross(pointing, closing)]))[
            :, :2
        ].T
        best = None
        for sgn in (1.0, -1.0):
            rot = np.column_stack([pc, sgn * cc, np.cross(pc, sgn * cc)])
            roll = abs(rk.angles(rot)[2])
            if best is None or roll < best[0]:
                best = (roll, rot)
        tcp = np.eye(4)
        tcp[:3, :3] = best[1]
        tcp[:3, 3] = fr.point(mid)
        links = [fr.pose(t) for t in links_w]
        hand = fr.pose(hand_w)
        inv7 = np.linalg.inv(links[7])
        self.tcp_offset_m = float((mid - hand_o) @ pointing)
        self.tip_offset_m = d_tip
        self.gripper_geometry = {
            "tcp_from_flange_m": round(self.tcp_offset_m, 4),
            "tip_from_flange_m": round(d_tip, 4),
            "pad_faces_apart_m": round(float(np.linalg.norm(faces[0] - faces[1])), 4),
            "outer_half_width_m": round(outer, 4),
        }
        kin = RobolabKinematics(
            links[0],
            inv7 @ tcp,
            inv7 @ hand,
            limits=limits,
            tip_ahead_m=d_tip - self.tcp_offset_m,
            tip_half_width_m=outer,
            tip_keep_m=tip_keep_m,
            joint_keep_m=joint_keep_m,
        )
        gap = kin.check_against(self.joints(), links[1:])
        self.chain_gap = gap
        if gap[0] > 0.002 or gap[1] > 1.0:
            raise RuntimeError(
                "the Panda chain misses the simulator's links "
                f"by {gap[0] * 1000:.1f} mm / {gap[1]:.2f} deg"
            )
        return kin

    # -- bookkeeping ----------------------------------------------------------------------------

    def _check_success(self) -> bool:
        env = self.env
        for _name, term in self._success_terms:
            func = term.func
            if isinstance(func, type):
                cache = self.__dict__.setdefault("_term_objects", {})
                if _name not in cache:
                    cache[_name] = func(cfg=term, env=env)
                func = cache[_name]
            value = func(env, **(term.params or {}))
            if bool(_np(value).reshape(-1)[0]):
                return True
        return False

    def over(self) -> bool:
        return self.solved or self.concluded or self.steps >= self.limit

    def conclude(self) -> bool:
        if not self.end_on_success and not self.concluded:
            self.concluded = True
            self.solved = bool(self._check_success())
        return self.solved

    def status(self) -> dict[str, Any]:
        return {"step": self.steps, "step_limit": self.limit, "over": self.over()}

    def act(self, joints: Sequence[float], finger: float | None = None) -> bool:
        """One native action: the arm's seven joint targets and the finger joint's target (None:
        the last one again).  Returns False, doing nothing, once over."""

        if self.over():
            return False
        if finger is not None:
            self.finger_target = float(min(FINGER_CLOSED, max(FINGER_OPEN, finger)))
        q = [float(v) for v in joints]
        action = self.torch.tensor(
            [q + [self.finger_target]], dtype=self.torch.float32, device=self.env.device
        )
        self.env.step(action)
        self.steps += 1
        self.actions.append(q + [self.finger_target])
        if self._check_success():
            if self.first_solved_step is None:
                self.first_solved_step = self.steps
            if self.end_on_success:
                self.solved = True
        return True

    def close(self) -> None:
        try:
            self.env.close()
        except Exception:  # noqa: BLE001 - shutting down
            pass

    # -- the robot's state (canonical) ----------------------------------------------------------

    def joints(self) -> np.ndarray:
        return np.array(_np(self.robot.data.joint_pos)[0][self._arm_ids], dtype=float)

    def finger(self) -> float:
        return float(_np(self.robot.data.joint_pos)[0][self._finger_id])

    def _body_poses(self, ids: Sequence[int]) -> list[np.ndarray]:
        pos = _np(self.robot.data.body_pos_w)[0]
        quat = _np(self.robot.data.body_quat_w)[0]
        return [_pose(pos[i], quat[i]) for i in ids]

    def link_poses(self) -> list[np.ndarray]:
        """``panda_link0`` .. ``panda_link7``, canonical."""

        return [self.frame.pose(t) for t in self._body_poses(self._link_ids)]

    def pad_points(self) -> list[np.ndarray]:
        """The two pads' inner-face centres now (RoboLab's world)."""

        return [
            (t @ local)[:3]
            for t, local in zip(self._body_poses(self._pad_ids), self._pad_local, strict=True)
        ]

    def pad_gap(self) -> float:
        """Metres between the two pads' inner faces (RoboLab's world and the canonical frame
        agree).
        """

        a, b = self.pad_points()
        return float(np.linalg.norm(a - b))

    def opening(self) -> float:
        """The measured opening: 1.0 as at the start (open), 0.0 closed on nothing."""

        return float(
            min(1.0, max(0.0, (self.pad_gap() - CLOSED_GAP_M) / (self.open_gap - CLOSED_GAP_M)))
        )

    def tcp_pose(self) -> np.ndarray:
        """The grasp point's pose (4 x 4, canonical, the gripper frame), from the arm's joints."""

        return self.kin.fk(self.joints())

    def flange_pose(self) -> np.ndarray:
        """The gripper's base flange (position), with the gripper frame's axes (canonical)."""

        return self.kin.hand_pose(self.joints())

    def offsets(self) -> tuple[float, float]:
        return self.tcp_offset_m, self.tip_offset_m

    # -- the cameras ----------------------------------------------------------------------------

    def _raw_view(self, camera: str) -> dict[str, Any]:
        cam = self.env.scene[CAMERAS[camera]]
        out = cam.data.output
        rgb = _np(out["rgb"])[0][..., :3].astype(np.uint8)
        depth = _np(out["depth"])[0].astype(np.float64)
        if depth.ndim == 3:
            depth = depth[..., 0]
        k = _np(cam.data.intrinsic_matrices)[0].astype(float)
        pose = _pose(_np(cam.data.pos_w)[0], _np(cam.data.quat_w_opengl)[0])
        return {"color": np.ascontiguousarray(rgb), "depth": depth, "k": k, "pose_world": pose}

    @staticmethod
    def _world_raw(view: dict[str, Any]) -> np.ndarray:
        depth = view["depth"]
        k, pose = view["k"], view["pose_world"]
        rows, cols = np.mgrid[0 : depth.shape[0], 0 : depth.shape[1]]
        x = (cols - k[0, 2]) / k[0, 0] * depth
        y = -(rows - k[1, 2]) / k[1, 1] * depth
        cam = np.stack([x, y, -depth], axis=-1)
        out = cam @ pose[:3, :3].T + pose[:3, 3]
        out[~np.isfinite(depth) | (depth <= 0)] = np.nan
        return out

    def view(self, camera: str) -> dict[str, Any]:
        """One camera now: colour (rows x cols x 3), depth along the optical axis (metres), the
        intrinsics and the camera-to-world pose (canonical; the camera looks down its own -z with
        +y up, RoboDojo's convention)."""

        raw = self._raw_view(camera)
        pose = self.frame.pose(raw["pose_world"])
        rows, cols = raw["depth"].shape
        return {
            "color": raw["color"],
            "depth": np.ascontiguousarray(raw["depth"]),
            "intrinsic_matrix": raw["k"].tolist(),
            "extrinsic_matrix": pose.tolist(),
            "shape": [int(rows), int(cols), 3],
        }

    def robot_pixels(self, camera: str, world: np.ndarray) -> np.ndarray:
        """Pixels (rows x cols bool) whose world point (``world``, canonical) lies on the robot:
        within ARM_RADIUS_M of the arm's chain or GRIPPER_RADIUS_M of the gripper's."""

        del camera
        links = [t[:3, 3] for t in self.link_poses()]
        grip = [self.frame.pose(self._body_poses([self._gripper_id])[0])[:3, 3]] + [
            self.frame.point(p) for p in self.pad_points()
        ]
        flat = world.reshape(-1, 3)
        ok = np.all(np.isfinite(flat), axis=1)
        hit = np.zeros(len(flat), dtype=bool)
        pts = flat[ok]
        near = np.zeros(len(pts), dtype=bool)
        for a, b in zip(links[:-1], links[1:], strict=True):
            near |= _segment_distance(pts, a, b) < ARM_RADIUS_M
        near |= _segment_distance(pts, links[-1], grip[0]) < ARM_RADIUS_M
        pads_mid = (grip[1] + grip[2]) / 2.0
        near |= _segment_distance(pts, grip[0], pads_mid) < GRIPPER_RADIUS_M
        for pad in grip[1:]:
            near |= _segment_distance(pts, grip[0], pad) < GRIPPER_RADIUS_M
        hit[ok] = near
        return hit.reshape(world.shape[:2])


__all__ = [
    "ARM",
    "CAMERAS",
    "CONTROL_HZ",
    "FINGER_CLOSED",
    "FINGER_OPEN",
    "INIT_POSE_NOISE_M",
    "RobolabScene",
    "launch",
]
