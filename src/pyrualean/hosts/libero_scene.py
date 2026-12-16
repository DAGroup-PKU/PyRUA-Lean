# Modified for PyRUA-Skydive simulation support.
# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""One LIBERO-PRO cell in this process, in the coder harness's canonical frame.

The robot ``libero_xpl`` (the coder API on LIBERO) needs more of the simulator than 7-number OSC
actions: the arm's joint angles and the controller's own model for its motion, an inverse
kinematics on the same MuJoCo model for its reachability answers, cameras at 640 x 480 with depth
and matrices, and which pixels show the robot.  So the scene is built here, in the process that
runs the tools, the way RLinf's ``LiberoEnv`` builds it:

* the cell ``(suite, task, seed)`` is the same scene: the suite's task ``task``, its BDDL file
  and the initial state ``seed % trials`` (``specific_reset_id``), reset,
  then 15 native actions with the gripper open and the arm still (RLinf's reset);
* the task instruction is the suite's (``task.language``), the success predicate LIBERO's own
  (``_check_success`` after every native action: the episode ends when it holds, or, under the
  ``finish`` protocol (``end_on_success=False``, :mod:`pyrualean.episode_end`), the first native
  action after which it held is noted and the episode runs on until the policy has finished, when
  :meth:`LiberoScene.conclude` asks the predicate once more; robosuite refuses a step only past
  its horizon, which is out of reach here);
* the native action is LIBERO's: 7 numbers to robosuite's OSC_POSE controller at 20 Hz (the
  position and rotation of the grip site, as offsets of at most 5 cm and 0.5 rad, in the
  robot base's frame) and the gripper's direction (-1 opens, 1 closes, 0 holds).

What differs from RLinf's environment changes no physics: robosuite renders no camera
observation at every native action (``use_camera_obs=False``: the tools render when a step is
recorded), and rendering may run on the CPU (Mesa's software EGL device): LIBERO's scenes
need no GPU at all.

The canonical frame (``pyrualean.harness``): x from the robot's left to its right, y away from
the robot, z up; the surface the objects stand on (a table, or the floor in LIBERO-Object) at
z = 0.765, the arm's base at x = 0, y = -0.45.  LIBERO's robot faces +x, so the frame turns
LIBERO's world by 90 degrees about z and shifts it (:class:`Frame`).  Orientations of the
gripper are given in RoboDojo's convention: a frame whose x axis is the pointing direction
and whose y axis lies along the line the fingers close on (:func:`virtual_rotation`).
"""

from __future__ import annotations

import importlib
import math
import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .common import _step_callback

#: The canonical frame's surface height and the base's place on it (``pyrualean.harness``).
CANONICAL_TABLE_Z = 0.765
CANONICAL_BASE_XY = (0.0, -0.45)
#: RLinf's reset: native actions with the arm still and the gripper opening, after the
#: initial state is set (``LiberoEnv.reset``: 15 zero actions, ``reset_gripper_open``).
SETTLE_ACTIONS = 15
#: Native actions an episode may take, per suite: LIBERO's standard horizons at 20 Hz.  A
#: perturbed suite (``libero_10_swap``) takes its base suite's.
SUITE_STEPS = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
    "libero_90": 400,
}
#: The fingers' joints this far apart read as closed (opening 0): closed on nothing they stop
#: about 1.8 mm apart; the pads' inner faces are 1 mm inside the joints' gap (they meet at 1 mm).
CLOSED_GAP_M = 0.002
PAD_INSET_M = 0.001
#: The pictures: RoboDojo's size.
IMAGE_ROWS, IMAGE_COLS = 480, 640
#: The head camera: ``"agentview"`` (LIBERO's own, across the table facing the robot) or
#: ``"robot_side"`` (the scene's ``birdview`` camera, a world camera nothing of LIBERO's uses, moved
#: above the table looking down from the robot's side, as RoboDojo's head camera looks).
#:
#: agentview is the head camera.  It puts the robot's left on the image's right, which the coder
#: harness's shared words ("the LEFT arm ... appears on the LEFT of the head image") do not say;
#: but LIBERO's instructions say left and right as agentview sees them (libero_10 task 4's "left
#: plate" stands on the robot's right, task 6's "to the right of the plate" on its left), and SAM3
#: finds the named object far more often in it: on 26 prompts over 9 scenes its best mask was on
#: the right object 18 times, against 0 to 9 for robot-side placements (from above the arm, which
#: hides the middle of the table, objects are seen from their tops).  The station records which
#: way the camera faces (``left_on_left``).
HEAD_CAMERA = "agentview"
#: The coder harness's camera names -> LIBERO's (the camera in the hand is ``robot0_eye_in_hand``).
CAMERAS = {
    "cam_head": "agentview" if HEAD_CAMERA == "agentview" else "birdview",
    "cam_right_wrist": "robot0_eye_in_hand",
}
#: The robot-side head camera's pose (canonical: the eye, the point it looks at) and vertical field.
HEAD_EYE = (0.0, 0.0, 2.05)
HEAD_AT = (0.0, 0.10, 0.765)
HEAD_FOVY_DEG = 50.0
#: The one arm, by robosuite's own name for it (``PandaRobot.arms``).
ARM = "right"
#: What a native action's six arm numbers mean to robosuite's OSC_POSE (``default_panda.json``:
#: ``output_max``): 1.0 moves the controller's goal 5 cm, or turns it 0.5 rad.
POS_ACTION_M = 0.05
ROT_ACTION_RAD = 0.5
#: Columns of the grip site's rotation -> RoboDojo's gripper frame: x the pointing direction
#: (the site's z), y along the closing line (minus the site's x: the fingers move along the
#: hand's y, which is the site's -x), z completing the frame (minus the site's y).  Of the two
#: signs of the closing line this one reads roll 0 at the start, as RoboDojo's arms do: the
#: Panda starts pointing down, tilted 3 degrees back towards its base (pitch 86.8, yaw 180,
#: roll 0).  :func:`virtual_rotation`.
_SITE_TO_VIRTUAL = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])

# -- rendering and LIBERO-PRO's import, before robosuite is imported ----------------------------

_MESA_VENDOR = "/usr/share/glvnd/egl_vendor.d/50_mesa.json"


def software_egl_device() -> int | None:
    """Index of the EGL device Mesa renders on the CPU with (llvmpipe), or None.

    With Mesa's vendor library, EGL lists one device per GPU (which Mesa cannot drive) and
    its software device last; robosuite renders on ``MUJOCO_EGL_DEVICE_ID``.  The index is
    the last device that initialises.
    """

    if "software" in _EGL_DEVICE:
        return _EGL_DEVICE["software"]
    from mujoco.egl import egl_ext as egl

    found = None
    for i, device in enumerate(egl.eglQueryDevicesEXT()):
        display = egl.eglGetPlatformDisplayEXT(egl.EGL_PLATFORM_DEVICE_EXT, device, None)
        try:
            # left initialised: robosuite opens the same display again (terminating it here
            # would break the next scene's context in this process)
            if display != egl.EGL_NO_DISPLAY and egl.eglInitialize(display, None, None):
                found = i
        except Exception:  # noqa: BLE001 - a device Mesa cannot open
            continue
    _EGL_DEVICE["software"] = found
    return found


_EGL_DEVICE: dict[str, int | None] = {}


def configure_rendering(render: str = "cpu") -> str:
    """Set the variables robosuite renders by; returns what was set (for the result record).

    ``cpu``: Mesa's software EGL device (no GPU used); ``egl:<n>``: the GPU's EGL device
    ``n`` (NVIDIA's vendor library).  Has to run before robosuite is imported.
    """

    os.environ["MUJOCO_GL"] = "egl"
    os.environ["PYOPENGL_PLATFORM"] = "egl"
    if render == "cpu":
        # llvmpipe starts a thread per core by default: 180 threads per scene on these machines
        os.environ.setdefault("LP_NUM_THREADS", "4")
        if not os.path.exists(_MESA_VENDOR):
            raise RuntimeError(f"CPU rendering needs Mesa's EGL vendor file {_MESA_VENDOR}")
        os.environ["__EGL_VENDOR_LIBRARY_FILENAMES"] = _MESA_VENDOR
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)  # robosuite parses it as a device list
        device = os.environ.get("PYRUALEAN_LIBERO_EGL_DEVICE")
        if device is None:
            index = software_egl_device()
            if index is None:
                raise RuntimeError("no EGL device renders on the CPU (Mesa's llvmpipe)")
            device = str(index)
        os.environ["MUJOCO_EGL_DEVICE_ID"] = device
        return f"cpu (Mesa EGL device {device})"
    if render.startswith("egl:"):
        os.environ["MUJOCO_EGL_DEVICE_ID"] = render.split(":", 1)[1]
        os.environ.pop("__EGL_VENDOR_LIBRARY_FILENAMES", None)
        return render
    raise ValueError(f"render must be 'cpu' or 'egl:<device>', got {render!r}")


_LIBERO: dict[str, Any] = {}


def libero_pro() -> dict[str, Any]:
    """LIBERO-PRO's packages, under the names LIBERO's own code imports them by (RLinf's
    ``LiberoEnv`` aliases them the same way), and its asset paths."""

    if _LIBERO:
        return _LIBERO
    os.environ.setdefault("LIBERO_TYPE", "pro")
    pkg = importlib.import_module("liberopro")
    core = importlib.import_module("liberopro.liberopro")
    bench = importlib.import_module("liberopro.liberopro.benchmark")
    envs = importlib.import_module("liberopro.liberopro.envs")
    sys.modules.update(
        {
            "libero": pkg,
            "libero.libero": core,
            "libero.libero.benchmark": bench,
            "libero.libero.envs": envs,
        }
    )
    root = os.path.dirname(core.__file__)
    for key, sub in (
        ("LIBERO_ASSET_ROOT", "assets"),
        ("LIBERO_BDDL_PATH", "bddl_files"),
        ("LIBERO_INIT_STATES_PATH", "init_files"),
    ):
        os.environ[key] = os.path.join(root, sub)
    _LIBERO.update(core=core, bench=bench, envs=envs)
    return _LIBERO


def suite_steps(suite: str) -> int:
    """LIBERO's standard native-action budget of ``suite`` (a perturbed suite takes its base's)."""

    for base in sorted(SUITE_STEPS, key=len, reverse=True):
        if suite == base or suite.startswith(base + "_"):
            return SUITE_STEPS[base]
    raise ValueError(f"no standard step budget for suite {suite!r}; known: {sorted(SUITE_STEPS)}")


# -- the frame ------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Frame:
    """LIBERO's world -> the canonical frame: ``p_c = rot @ (p_L - base) + base_c``."""

    #: rows: the canonical axes in LIBERO's world (x: the robot's right, y: ahead, z: up)
    rot: np.ndarray
    #: the arm's base in LIBERO's world, and where it goes
    base: np.ndarray
    base_c: np.ndarray
    #: the surface the objects stand on, in LIBERO's world (z)
    table_z: float

    @classmethod
    def of(cls, base_pos: Sequence[float], base_rot: np.ndarray, table_z: float) -> Frame:
        axes = np.asarray(base_rot, dtype=float)  # columns: the base's x (ahead), y (left), z
        rot = np.stack([-axes[:, 1], axes[:, 0], axes[:, 2]])
        base = np.asarray(base_pos, dtype=float)
        base_c = np.array(
            [*CANONICAL_BASE_XY, CANONICAL_TABLE_Z + float(base[2]) - float(table_z)]
        )
        return cls(rot=rot, base=base, base_c=base_c, table_z=float(table_z))

    def point(self, p: Sequence[float]) -> np.ndarray:
        return self.rot @ (np.asarray(p, dtype=float) - self.base) + self.base_c

    def points(self, p: np.ndarray) -> np.ndarray:
        """Many points (... x 3); NaN stays NaN."""

        return (np.asarray(p, dtype=float) - self.base) @ self.rot.T + self.base_c

    def point_libero(self, p: Sequence[float]) -> np.ndarray:
        return self.rot.T @ (np.asarray(p, dtype=float) - self.base_c) + self.base

    def rotation(self, r: np.ndarray) -> np.ndarray:
        return self.rot @ np.asarray(r, dtype=float)

    def rotation_libero(self, r: np.ndarray) -> np.ndarray:
        return self.rot.T @ np.asarray(r, dtype=float)

    def pose(self, t: np.ndarray) -> np.ndarray:
        """A 4 x 4 pose (LIBERO's world) in the canonical frame."""

        out = np.eye(4)
        out[:3, :3] = self.rotation(t[:3, :3])
        out[:3, 3] = self.point(t[:3, 3])
        return out


def virtual_rotation(site_rot: np.ndarray) -> np.ndarray:
    """The grip site's rotation -> RoboDojo's gripper frame (x pointing, y the closing line)."""

    return np.asarray(site_rot, dtype=float) @ _SITE_TO_VIRTUAL


def site_rotation(virtual: np.ndarray) -> np.ndarray:
    """RoboDojo's gripper frame -> the grip site's rotation."""

    return np.asarray(virtual, dtype=float) @ _SITE_TO_VIRTUAL.T


def rotvec(rot: np.ndarray) -> np.ndarray:
    """The rotation vector (axis x angle, radians) of a 3 x 3 rotation."""

    r = np.asarray(rot, dtype=float)
    c = max(-1.0, min(1.0, (np.trace(r) - 1.0) / 2.0))
    angle = math.acos(c)
    if angle < 1e-9:
        return np.zeros(3)
    if angle > math.pi - 1e-6:
        # half a turn: the axis is the column of (r + I) / 2 with the largest norm
        m = (r + np.eye(3)) / 2.0
        axis = m[:, int(np.argmax(np.linalg.norm(m, axis=0)))]
        return axis / np.linalg.norm(axis) * angle
    w = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    return w / (2.0 * math.sin(angle)) * angle


# -- the arm's kinematics, on the scene's own model -----------------------------------------------


@dataclass
class IKResult:
    """One inverse-kinematics answer: the joints, and how far their pose is from the target."""

    q: np.ndarray
    ok: bool
    pos_err_m: float
    rot_err_deg: float
    collides: bool = False


class PandaKinematics:
    """Forward and inverse kinematics of the scene's Panda on its own MuJoCo model.

    A scratch ``MjData`` holds the arm at the joints asked about (nothing of the simulation is
    touched).  Poses are of the grip site in the canonical frame, as RoboDojo's gripper
    frame (x pointing, y the closing line).  The table check is RoboDojo's: the fingertips at
    least ``tip_keep_m`` and the arm's joints from the elbow out at least ``joint_keep_m`` above
    the surface.
    """

    #: Damped least squares: iterations, damping, how much an orientation error weighs
    #: against a position error (metres per radian), and the step's limit (radians).
    ITERATIONS = 200
    DAMPING = 0.03
    ROT_WEIGHT = 0.15
    MAX_STEP_RAD = 0.25
    #: A solution counts when its pose is this close.
    POS_TOL_M = 0.001
    ROT_TOL_DEG = 0.5

    def __init__(self, model: Any, data: Any, frame: Frame, *, tip_keep_m: float, joint_keep_m: float):
        import mujoco

        self.mujoco = mujoco
        self.model = model
        self.scratch = mujoco.MjData(model)
        self.scratch.qpos[:] = data.qpos
        self.frame = frame
        name = lambda kind, n: mujoco.mj_name2id(model, kind, n)  # noqa: E731
        self.joint_ids = [name(mujoco.mjtObj.mjOBJ_JOINT, f"robot0_joint{i}") for i in range(1, 8)]
        self.qpos_adr = np.array([model.jnt_qposadr[j] for j in self.joint_ids])
        self.dof_adr = np.array([model.jnt_dofadr[j] for j in self.joint_ids])
        self.limits = np.array([model.jnt_range[j] for j in self.joint_ids], dtype=float)
        self.site = name(mujoco.mjtObj.mjOBJ_SITE, "gripper0_right_grip_site")
        self.hand = name(mujoco.mjtObj.mjOBJ_BODY, "robot0_right_hand")
        self.tips = [
            name(mujoco.mjtObj.mjOBJ_BODY, "gripper0_right_finger_joint1_tip"),
            name(mujoco.mjtObj.mjOBJ_BODY, "gripper0_right_finger_joint2_tip"),
        ]
        self.links = [name(mujoco.mjtObj.mjOBJ_BODY, f"robot0_link{i}") for i in (4, 5, 6, 7)] + [
            self.hand
        ]
        self.tip_keep_m = float(tip_keep_m)
        self.joint_keep_m = float(joint_keep_m)
        self.table_z = CANONICAL_TABLE_Z

    def _set(self, q: Sequence[float]) -> None:
        mujoco = self.mujoco
        self.scratch.qpos[self.qpos_adr] = np.asarray(q, dtype=float)
        mujoco.mj_kinematics(self.model, self.scratch)

    def fk(self, q: Sequence[float]) -> np.ndarray:
        """The grip site's pose (4 x 4, canonical, RoboDojo's gripper frame) at joints ``q``."""

        self._set(q)
        t = np.eye(4)
        t[:3, :3] = self.frame.rotation(
            virtual_rotation(self.scratch.site_xmat[self.site].reshape(3, 3))
        )
        t[:3, 3] = self.frame.point(self.scratch.site_xpos[self.site])
        return t

    def clearance_violations(self, q: Sequence[float]) -> list[str]:
        """What of the arm at ``q`` would be lower than the table check allows."""

        self._set(q)
        out = []
        for body in self.tips:
            z = self.frame.point(self.scratch.xpos[body])[2]
            if z < self.table_z + self.tip_keep_m:
                out.append(f"fingertip {z - self.table_z:+.3f} m")
        for body in self.links:
            z = self.frame.point(self.scratch.xpos[body])[2]
            if z < self.table_z + self.joint_keep_m:
                out.append(f"joint {z - self.table_z:+.3f} m")
        return out

    def _error(self, target: np.ndarray, pose: np.ndarray) -> np.ndarray:
        pos = target[:3, 3] - pose[:3, 3]
        rot = rotvec(target[:3, :3] @ pose[:3, :3].T)
        return np.concatenate([pos, self.ROT_WEIGHT * rot])

    def _jacobian(self) -> np.ndarray:
        mujoco = self.mujoco
        mujoco.mj_comPos(self.model, self.scratch)
        jp = np.zeros((3, self.model.nv))
        jr = np.zeros((3, self.model.nv))
        mujoco.mj_jacSite(self.model, self.scratch, jp, jr, self.site)
        rot = self.frame.rot
        return np.vstack([rot @ jp[:, self.dof_adr], self.ROT_WEIGHT * (rot @ jr[:, self.dof_adr])])

    def solve(self, target: np.ndarray, seed: Sequence[float], rest: Sequence[float] | None = None) -> IKResult:
        """Damped least squares from ``seed`` towards ``target`` (canonical, gripper frame), the
        spare degree of freedom drawn towards ``rest`` (the seed when None); joint limits kept."""

        lo, hi = self.limits[:, 0], self.limits[:, 1]
        q = np.clip(np.asarray(seed, dtype=float), lo, hi)
        rest = np.asarray(rest if rest is not None else seed, dtype=float)
        damping = self.DAMPING

        def error_of(qq: np.ndarray) -> tuple[np.ndarray, float]:
            e = self._error(target, self.fk(qq))
            return e, float(np.linalg.norm(e))

        err, size = error_of(q)
        for _ in range(self.ITERATIONS):
            pos_err = float(np.linalg.norm(err[:3]))
            rot_err = math.degrees(float(np.linalg.norm(err[3:])) / self.ROT_WEIGHT)
            if pos_err <= self.POS_TOL_M and rot_err <= self.ROT_TOL_DEG:
                break
            self._set(q)
            jac = self._jacobian()
            jjt = jac @ jac.T + damping**2 * np.eye(6)
            dq = jac.T @ np.linalg.solve(jjt, err)
            # the spare degree of freedom: towards the rest posture, in the Jacobian's null space
            null = np.eye(7) - jac.T @ np.linalg.solve(jjt, jac)
            dq += null @ (0.05 * (rest - q))
            step = float(np.max(np.abs(dq)))
            if step > self.MAX_STEP_RAD:
                dq *= self.MAX_STEP_RAD / step
            trial = np.clip(q + dq, lo, hi)
            trial_err, trial_size = error_of(trial)
            if trial_size < size:  # Levenberg-Marquardt: accept and trust the step more
                q, err, size = trial, trial_err, trial_size
                damping = max(1e-3, damping * 0.5)
            else:  # reject and damp harder
                damping = min(1.0, damping * 4.0)
                if damping >= 1.0 and trial_size >= size:
                    break
        pos_err = float(np.linalg.norm(err[:3]))
        rot_err = math.degrees(float(np.linalg.norm(err[3:])) / self.ROT_WEIGHT)
        ok = pos_err <= 0.002 and rot_err <= 1.0
        return IKResult(q=q, ok=ok, pos_err_m=pos_err, rot_err_deg=rot_err)

    def seeds(self, q_now: Sequence[float], extra: Sequence[Sequence[float]] = ()) -> list[np.ndarray]:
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
        self, target: np.ndarray, q_now: Sequence[float], extra_seeds: Sequence[Sequence[float]] = ()
    ) -> IKResult:
        """The best of several seeds (:meth:`seeds`): a solution clear of the table and nearest to
        ``q_now``, else the closest miss."""

        q_now = np.asarray(q_now, dtype=float)
        results = []
        for seed in self.seeds(q_now, extra_seeds):
            res = self.solve(target, seed, rest=seed)
            res.collides = bool(self.clearance_violations(res.q)) if res.ok else False
            results.append(res)
            if res.ok and not res.collides and seed is q_now:
                break  # the arm's own posture found it: the nearest there is
        good = [r for r in results if r.ok and not r.collides]
        if good:
            return min(good, key=lambda r: float(np.sum(np.abs(r.q - q_now))))
        solved = [r for r in results if r.ok]
        if solved:
            return min(solved, key=lambda r: float(np.sum(np.abs(r.q - q_now))))
        return min(results, key=lambda r: (r.pos_err_m + 0.002 * r.rot_err_deg))


# -- the scene ------------------------------------------------------------------------------------


def surface_height(model: Any, data: Any, centre: Sequence[float], exclude_bodies: set[int]) -> float:
    """The z of the surface the objects stand on, in LIBERO's world: rays straight down over a
    0.7 m square around ``centre``; the static body (not the robot, not a movable object) that
    most of them hit, at its most frequent height.  LIBERO's ``workspace_offset`` is the table
    fixture's origin, not its top (the living-room table's top is 2.7 cm above it)."""

    import collections

    import mujoco

    geomid = np.zeros(1, dtype=np.int32)
    hits: dict[int, list[float]] = collections.defaultdict(list)
    cx, cy = float(centre[0]), float(centre[1])
    for x in np.linspace(cx - 0.35, cx + 0.35, 15):
        for y in np.linspace(cy - 0.35, cy + 0.35, 15):
            dist = mujoco.mj_ray(
                model, data, np.array([x, y, 3.0]), np.array([0.0, 0.0, -1.0]), None, 1, -1, geomid
            )
            if dist < 0:
                continue
            body = int(model.geom_bodyid[int(geomid[0])])
            while int(model.body_parentid[body]) != 0:
                body = int(model.body_parentid[body])
            if body in exclude_bodies:
                continue
            hits[body].append(round(3.0 - float(dist), 4))
    if not hits:
        raise RuntimeError("no surface under the workspace")
    body = max(hits, key=lambda b: len(hits[b]))
    heights = collections.Counter(hits[body])
    return float(heights.most_common(1)[0][0])


class LiberoScene:
    """One LIBERO-PRO cell, built in this process (module docstring)."""

    def __init__(
        self,
        suite: str,
        task: int,
        seed: int,
        *,
        max_env_steps: int | None = None,
        render: str = "cpu",
        rows: int = IMAGE_ROWS,
        cols: int = IMAGE_COLS,
        tip_keep_m: float = 0.002,
        joint_keep_m: float = 0.015,
        end_on_success: bool = True,
    ) -> None:
        self.render_mode = configure_rendering(render)
        lib = libero_pro()
        import mujoco

        self.mujoco = mujoco
        self.suite_name, self.task_id, self.seed = str(suite), int(task), int(seed)
        self.rows, self.cols = int(rows), int(cols)
        bench = lib["bench"].get_benchmark(self.suite_name)()
        task_obj = bench.get_task(self.task_id)
        self.task_name = str(task_obj.name)
        self.task_language = str(task_obj.language)
        self.bddl = os.path.join(
            lib["core"].get_libero_path("bddl_files"), task_obj.problem_folder, task_obj.bddl_file
        )
        inits = bench.get_task_init_states(self.task_id)
        if len(inits) == 0:
            raise RuntimeError(
                f"{self.suite_name} task {self.task_id} ({self.task_name}) has no initial states: "
                "LIBERO-PRO at the pinned commit ships four tasks with empty files, which "
                "install/libero.sh repairs (install/libero-pro-fixes)"
            )
        self.trial = self.seed % len(inits)
        self.limit = int(max_env_steps) if max_env_steps else suite_steps(self.suite_name)
        self.env = lib["envs"].OffScreenRenderEnv(
            bddl_file_name=self.bddl,
            use_camera_obs=False,
            camera_heights=self.rows,
            camera_widths=self.cols,
            horizon=100000,
        )
        self.env.seed(self.seed)
        self.env.reset()
        self.env.set_init_state(inits[self.trial])
        for _ in range(SETTLE_ACTIONS):
            self.env.step(np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]))
        self.rs = self.env.env
        self.sim = self.rs.sim
        self.model = self.sim.model._model
        self.data = self.sim.data._data
        self.robot = self.rs.robots[0]
        self.controller = self.robot.part_controllers[ARM]
        name = lambda kind, n: mujoco.mj_name2id(self.model, kind, n)  # noqa: E731
        self._site = name(mujoco.mjtObj.mjOBJ_SITE, "gripper0_right_grip_site")
        self._hand = name(mujoco.mjtObj.mjOBJ_BODY, "robot0_right_hand")
        base = name(mujoco.mjtObj.mjOBJ_BODY, self.robot.robot_model.root_body)
        self._fingers = [
            self.model.jnt_qposadr[name(mujoco.mjtObj.mjOBJ_JOINT, f"gripper0_right_finger_joint{i}")]
            for i in (1, 2)
        ]
        # the robot's bodies (for the surface rays, and the robot's pixels in a picture)
        self.robot_bodies = self._robot_bodies()
        movable = set()
        for i in range(self.model.nbody):
            if self.model.body_jntnum[i] and int(self.model.body_parentid[i]) == 0:
                movable.add(i)  # a free object: a child of the world with joints of its own
        centre = self.data.xpos[base][:2] + self.data.xmat[base].reshape(3, 3)[:2, 0] * 0.66
        table = surface_height(self.model, self.data, centre, self.robot_bodies | movable)
        #: the base's rotation in LIBERO's world: the controller takes its offsets in that frame
        self.base_rot = self.data.xmat[base].reshape(3, 3).copy()
        self.frame = Frame.of(self.data.xpos[base].copy(), self.base_rot, table)
        if HEAD_CAMERA == "robot_side":
            self._place_head_camera()
        self.kin = PandaKinematics(
            self.model, self.data, self.frame, tip_keep_m=tip_keep_m, joint_keep_m=joint_keep_m
        )
        self.start_joints = self.joints().copy()
        # the controller's null space holds the arm towards the posture the episode starts in;
        # a motion moves it along its planned joints (``act(posture=)``)
        self.controller.update_initial_joints(self.start_joints)
        self._posture = self.start_joints.copy()
        #: the open gripper's finger gap at the start (both fingers at the open position)
        self.open_gap = self.finger_gap()
        self.steps = 0
        #: LIBERO's verdict: latched when its predicate first holds (``end_on_success``), else given
        #: by :meth:`conclude`
        self.solved = False
        #: the evaluator protocol: the episode ends the moment the predicate holds; False is the
        #: ``finish`` protocol's (the episode runs on, :meth:`conclude` judges)
        self.end_on_success = bool(end_on_success)
        #: native actions taken when the predicate first held (None: not yet)
        self.first_solved_step: int | None = None
        #: the policy has finished (:meth:`conclude`): no native action is taken any more
        self.concluded = False
        #: every native action since the reset, for a replay that rebuilds this state
        self.actions: list[list[float]] = []

    def _place_head_camera(self) -> None:
        """The robot-side head camera (``HEAD_CAMERA``): move ``CAMERAS["cam_head"]``, a camera
        fixed to the world, to ``HEAD_EYE``, looking at ``HEAD_AT``, with ``HEAD_FOVY_DEG``."""

        mujoco = self.mujoco
        cid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, CAMERAS["cam_head"])
        if cid < 0 or int(self.model.cam_bodyid[cid]) != 0:
            raise RuntimeError(f"the scene has no world camera {CAMERAS['cam_head']!r} to place")
        eye = self.frame.point_libero(np.asarray(HEAD_EYE, dtype=float))
        at = self.frame.point_libero(np.asarray(HEAD_AT, dtype=float))
        back = (eye - at) / np.linalg.norm(eye - at)  # the camera's z: it looks down its -z
        ahead = self.frame.rotation_libero(np.eye(3))[:, 1]  # canonical +y in LIBERO's world
        right = np.cross(ahead, back)
        right /= np.linalg.norm(right)
        up = np.cross(back, right)
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, np.stack([right, up, back], axis=1).reshape(-1))
        self.model.cam_pos[cid] = eye
        self.model.cam_quat[cid] = quat
        self.model.cam_fovy[cid] = HEAD_FOVY_DEG
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_camlight(self.model, self.data)

    # -- bookkeeping ----------------------------------------------------------------------------

    def _robot_bodies(self) -> set[int]:
        out = set()
        for i in range(self.model.nbody):
            body_name = self.mujoco.mj_id2name(self.model, self.mujoco.mjtObj.mjOBJ_BODY, i) or ""
            if body_name.startswith(("robot0_", "gripper0_", "mount0_")):
                out.add(i)
        return out

    def over(self) -> bool:
        """No more native actions: the task is solved (LIBERO ends the episode; under the ``finish``
        protocol, the policy has finished) or the budget is spent."""

        return self.solved or self.concluded or self.steps >= self.limit

    def conclude(self) -> bool:
        """The policy has finished: LIBERO's verdict is the one it has; returns it.

        Under the ``finish`` protocol (``end_on_success=False``) that is LIBERO's predicate on the scene
        as it is now, and the episode is over (no native action is taken after it); a second call
        asks nothing.  Under the evaluator protocol it is the latch ``act`` set, and nothing changes.
        """

        if not self.end_on_success and not self.concluded:
            self.concluded = True
            self.solved = bool(self.rs._check_success())
        return self.solved

    def status(self) -> dict[str, Any]:
        return {"step": self.steps, "step_limit": self.limit, "over": self.over()}

    @property
    def posture(self) -> np.ndarray:
        """The joints the controller's null space holds the arm towards."""

        return self._posture.copy()

    def set_posture(self, q: Sequence[float]) -> None:
        """Hold the arm's redundancy (the elbow) towards ``q``: the operational-space controller
        moves the hand and lets the seventh degree of freedom drift towards this posture.  A
        motion sets it to the joints its plan was checked for (in reach, clear of the table),
        so the arm takes those joints rather than wandering into a joint limit."""

        q = np.asarray(q, dtype=float)
        if q.shape != (7,) or np.array_equal(q, self._posture):
            return
        self.controller.update_initial_joints(q)
        self._posture = q.copy()

    def act(self, action: Sequence[float], posture: Sequence[float] | None = None) -> bool:
        """One native action (7 numbers, LIBERO's), with the controller's posture (``set_posture``)
        if given.  Returns False, doing nothing, once over.  ``actions`` records both: the action's
        7 numbers and the 7 joints of the posture it ran with."""

        if self.over():
            return False
        if posture is not None:
            self.set_posture(posture)
        a = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        _obs, _reward, done, _info = self.env.step(a)
        self.steps += 1
        self.actions.append([float(v) for v in a] + [float(v) for v in self._posture])
        if done:  # LIBERO's ``done`` is its predicate (``_check_success``) after the step
            if self.first_solved_step is None:
                self.first_solved_step = self.steps
            if self.end_on_success:
                self.solved = True
        if (callback := _step_callback.get()) is not None:
            # As in view(), robosuite renders bottom row first. No depth or calibration needed.
            callback(
                {
                    camera: self._render(camera_name=name, depth=False)[::-1]
                    for camera, name in CAMERAS.items()
                }
            )
        return True

    def replay(self, actions: Sequence[Sequence[float]]) -> None:
        """Run recorded native actions again (a fresh scene of the same cell: the same state).
        An entry is the action's 7 numbers, then the 7 joints of the posture it ran with (an
        entry of 7 numbers keeps the posture as it is)."""

        for entry in actions:
            entry = [float(v) for v in entry]
            self.act(entry[:7], posture=entry[7:14] if len(entry) >= 14 else None)

    def close(self) -> None:
        try:
            self.env.close()
        except Exception:  # noqa: BLE001 - shutting down
            pass

    # -- the robot's state (canonical) ----------------------------------------------------------

    def joints(self) -> np.ndarray:
        return np.array(self.data.qpos[self.kin.qpos_adr], dtype=float)

    def finger_gap(self) -> float:
        """Metres between the fingers' joints (both 0 when they meet)."""

        q = self.data.qpos[self._fingers]
        return float(q[0] - q[1])

    def opening(self) -> float:
        """The measured opening: 1.0 as at the start (open), 0.0 closed on nothing.

        Closed on nothing the fingers' joints come to rest about 2 mm apart (the pads, a
        millimetre inside the joints' gap, nearly touch) and creep closer for a long time: the
        scale starts there (:data:`CLOSED_GAP_M`), so an empty close reads under 0.01 as on
        RoboDojo and a held object's width is ``GRIP_ZERO_M + GRIP_SPAN_M`` x the reading.
        """

        span = self.open_gap - CLOSED_GAP_M
        return float(min(1.0, max(0.0, (self.finger_gap() - CLOSED_GAP_M) / span)))

    def tcp_pose(self) -> np.ndarray:
        """The grip site's pose (4 x 4, canonical, RoboDojo's gripper frame)."""

        t = np.eye(4)
        t[:3, :3] = self.frame.rotation(virtual_rotation(self.data.site_xmat[self._site].reshape(3, 3)))
        t[:3, 3] = self.frame.point(self.data.site_xpos[self._site])
        return t

    def flange_pose(self) -> np.ndarray:
        """The hand's (the wrist flange's) pose, with the gripper frame's axes (canonical)."""

        t = self.tcp_pose()
        t[:3, 3] = self.frame.point(self.data.xpos[self._hand])
        return t

    def offsets(self) -> tuple[float, float]:
        """How far in front of the hand (the wrist flange) the grasp point and the fingertips are,
        along the pointing direction (metres): the card's grasp-point line."""

        hand = np.asarray(self.data.xpos[self._hand], dtype=float)
        point = np.asarray(self.data.site_xmat[self._site], dtype=float).reshape(3, 3)[:, 2]
        tcp = float(np.dot(np.asarray(self.data.site_xpos[self._site]) - hand, point))
        tips = [
            float(np.dot(np.asarray(self.data.xpos[b]) - hand, point)) for b in self.kin.tips
        ]
        return tcp, float(np.mean(tips))

    def tcp_velocity(self) -> tuple[np.ndarray, np.ndarray]:
        """The grip site's linear and angular velocity in LIBERO's world (m/s, rad/s)."""

        vel = np.zeros(6)
        self.mujoco.mj_objectVelocity(
            self.model, self.data, self.mujoco.mjtObj.mjOBJ_SITE, self._site, vel, 0
        )
        return vel[3:].copy(), vel[:3].copy()

    def site_pose_libero(self) -> tuple[np.ndarray, np.ndarray]:
        return (
            np.array(self.data.site_xpos[self._site], dtype=float),
            np.array(self.data.site_xmat[self._site], dtype=float).reshape(3, 3),
        )

    # -- the cameras ----------------------------------------------------------------------------

    def _metric(self, depth: np.ndarray) -> np.ndarray:
        extent = float(self.model.stat.extent)
        near = float(self.model.vis.map.znear) * extent
        far = float(self.model.vis.map.zfar) * extent
        return near / (1.0 - np.asarray(depth, dtype=np.float64) * (1.0 - near / far))

    def _render(self, **kwargs: Any) -> Any:
        """``sim.render`` at the pictures' size, with this scene's GL context made current first:
        robosuite makes a context current only when it creates it, so with a second scene in the
        process (a test, a recovery) this scene would draw into the other's context."""

        context = getattr(self.sim, "_render_context_offscreen", None)
        if context is not None:
            context.gl_ctx.make_current()
        return self.sim.render(width=self.cols, height=self.rows, **kwargs)

    def view(self, camera: str) -> dict[str, Any]:
        """One camera now: colour (rows x cols x 3, row 0 at the top), depth along the optical
        axis (metres), the intrinsics and the camera-to-world pose (canonical; the camera looks
        down its own -z with +y up, RoboDojo's convention)."""

        from robosuite.utils import camera_utils

        name = CAMERAS[camera]
        rgb, depth = self._render(camera_name=name, depth=True)
        k = camera_utils.get_camera_intrinsic_matrix(self.sim, name, self.rows, self.cols)
        cv = camera_utils.get_camera_extrinsic_matrix(self.sim, name)  # x right, y down, z ahead
        gl = np.asarray(cv, dtype=float) @ np.diag([1.0, -1.0, -1.0, 1.0])
        pose = np.eye(4)
        pose[:3, :3] = self.frame.rotation(gl[:3, :3])
        pose[:3, 3] = self.frame.point(gl[:3, 3])
        return {
            "color": np.ascontiguousarray(rgb[::-1]),
            "depth": np.ascontiguousarray(self._metric(depth)[::-1]),
            "intrinsic_matrix": np.asarray(k, dtype=float).tolist(),
            "extrinsic_matrix": pose.tolist(),
            "shape": [self.rows, self.cols, 3],
        }

    def robot_pixels(self, camera: str) -> np.ndarray:
        """Pixels (rows x cols bool) that show the robot (arm, hand, fingers): from the
        renderer's segmentation, so ``locate`` leaves the robot out of a mask."""

        name = CAMERAS[camera]
        seg = self._render(camera_name=name, segmentation=True)
        seg = np.asarray(seg)[::-1]
        objtype, objid = seg[..., 0], seg[..., 1]
        geom = objtype == int(self.mujoco.mjtObj.mjOBJ_GEOM)
        out = np.zeros(objid.shape, dtype=bool)
        if geom.any():
            bodies = self.model.geom_bodyid[np.clip(objid, 0, self.model.ngeom - 1)]
            robot = np.isin(bodies, np.fromiter(self.robot_bodies, dtype=np.int64))
            out = geom & robot
        return out


def world_map(view: dict[str, Any]) -> np.ndarray:
    """The world point (canonical) each pixel of a :meth:`LiberoScene.view` shows (rows x cols x 3)."""

    depth = np.asarray(view["depth"], dtype=np.float64)
    k = np.asarray(view["intrinsic_matrix"], dtype=np.float64)
    pose = np.asarray(view["extrinsic_matrix"], dtype=np.float64)
    rows, cols = np.mgrid[0 : depth.shape[0], 0 : depth.shape[1]]
    x = (cols - k[0, 2]) / k[0, 0] * depth
    y = -(rows - k[1, 2]) / k[1, 1] * depth
    cam = np.stack([x, y, -depth], axis=-1)
    out = cam @ pose[:3, :3].T + pose[:3, 3]
    bad = ~np.isfinite(depth) | (depth <= 0)
    out[bad] = np.nan
    return out


__all__ = [
    "ARM",
    "CAMERAS",
    "CANONICAL_BASE_XY",
    "CANONICAL_TABLE_Z",
    "CLOSED_GAP_M",
    "Frame",
    "IKResult",
    "IMAGE_COLS",
    "IMAGE_ROWS",
    "LiberoScene",
    "PAD_INSET_M",
    "PandaKinematics",
    "POS_ACTION_M",
    "ROT_ACTION_RAD",
    "SETTLE_ACTIONS",
    "SUITE_STEPS",
    "configure_rendering",
    "libero_pro",
    "rotvec",
    "site_rotation",
    "software_egl_device",
    "suite_steps",
    "surface_height",
    "virtual_rotation",
    "world_map",
]
