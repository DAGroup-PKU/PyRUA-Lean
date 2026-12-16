# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""One native RoboCasa365 kitchen. Step video and Coder share the latest RGB-D render."""

from __future__ import annotations

import json
import math
import threading
from pathlib import Path
from typing import Any

import numpy as np

from .common import _step_callback

CAMERAS = {
    "cam_head": "robot0_agentview_center",
    "cam_nav": "robot0_frontview",
    "cam_right_wrist": "robot0_eye_in_hand",
}
SIDE = 256


def _create_env(cell: Any) -> Any:
    from robocasa.utils.env_utils import create_env

    # Keep the native offscreen renderer, but avoid duplicating our RGB-D
    # renders in robosuite's observation sensors at each action.
    return create_env(
        env_name=cell.task, robots="PandaOmron", split=cell.suite, seed=cell.seed, camera_names=[]
    )


def _view(sim: Any, camera: str) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """A paired, upright image and metric optical-axis depth, with this step's pose."""
    rgb, depth = sim.render(camera_name=camera, width=SIDE, height=SIDE, depth=True)
    if not (0 <= depth.min() and depth.max() <= 1):
        raise RuntimeError(f"{camera}: invalid depth buffer")
    model = sim.model
    near = float(model.vis.map.znear * model.stat.extent)
    far = float(model.vis.map.zfar * model.stat.extent)
    # Record clipped pixels as invalid before rounding the metric depth to
    # float32: a background pixel must never project to a distant object.
    depth[(depth == 0) | (depth == 1)] = np.nan
    depth *= near / far - 1.0
    depth += 1.0
    np.divide(near, depth, out=depth)

    cid = model.camera_name2id(camera)
    # MuJoCo's vertical field of view, square pixels and centred principal point.
    half = SIDE / 2
    focal = half / math.tan(math.radians(model.cam_fovy[cid]) / 2)
    pose = np.eye(4)
    pose[:3, :3] = sim.data.cam_xmat[cid].reshape(3, 3)
    pose[:3, 3] = sim.data.cam_xpos[cid]
    meta = {
        "intrinsic": ((focal, 0, half), (0, focal, half), (0, 0, 1)),
        "extrinsic_cam2world": pose,
        "depth_near": near,
        "depth_far": far,
    }
    # sim.render returns OpenGL rows, bottom first, for both channels.
    return rgb[::-1], depth[::-1], meta


class Scene:
    def __init__(self, cell: Any, output: Path, *, episode_end: str):
        self.output = output
        self.limit = cell.max_episode_steps
        self.steps = 0
        self.cancelled = threading.Event()
        self.solved = False
        self.first_solved_step: int | None = None
        self.end_on_success = episode_end == "evaluator"
        self._views: dict[str, tuple[np.ndarray, np.ndarray, dict[str, Any]]] | None = None
        self.env = _create_env(cell)
        try:
            self.obs = self.env.reset()
            self.instruction = self.env.get_ep_meta()["lang"]
            # Values outside MuJoCo's normalized range can cause GL_INVALID_VALUE
            # during readback. Only adjust this episode's visual materials.
            shininess = self.env.sim.model.mat_shininess
            np.clip(shininess, 0, 1, out=shininess)
            self.log = (output / "native_actions.jsonl").open("x", encoding="utf-8", buffering=1)
        except BaseException:
            self.env.close()
            raise

    def views(self) -> dict[str, tuple[np.ndarray, np.ndarray, dict[str, Any]]]:
        if self._views is None:
            self._views = {name: _view(self.env.sim, native) for name, native in CAMERAS.items()}
        return self._views

    def over(self) -> bool:
        return self.cancelled.is_set() or self.steps >= self.limit or (self.end_on_success and self.solved)

    def step(self, action: np.ndarray) -> None:
        if self.over():
            return
        # The base controller can rotate the action slice in place. Record
        # the issued local command rather than the controller's internal one.
        command = action.tolist()
        self.obs, _, _, _ = self.env.step(action)
        self.steps += 1
        self._views = None
        if self.env.timestep != self.steps:
            self.cancelled.set()
            raise RuntimeError("RoboCasa skipped a native step")
        # As in RoboCasaGymEnv, check after step has updated the fixtures.
        self.solved = bool(self.env._check_success())
        if self.solved and self.first_solved_step is None:
            self.first_solved_step = self.steps
        self.log.write(json.dumps({"step": self.steps, "action": command}, allow_nan=False) + "\n")
        callback = _step_callback.get()
        if callback is not None:
            callback({name: view[0] for name, view in self.views().items()})

    def close(self) -> None:
        self.cancelled.set()
        self.log.close()
        self.env.close()
