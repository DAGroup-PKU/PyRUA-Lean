# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""RoboCasa365's native PandaOmron simulator on the mobile Coder API."""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..episode_end import check_episode_end
from ..harness import DEFAULT_STATIONS
from ..prompt import TaskCard
from ..robocasa_coder import CAMERAS, RobocasaCoderRobot
from .libero_dojo import sam3_client
from .robocasa_motion import Motion
from .robocasa_scene import Scene
from .robocasa_vision import Vision
from .robodojo_native import Steps

EPISODE_END_OPTION = True
ROBOT = RobocasaCoderRobot.NAME
_MOTIONS = frozenset({"move_pose", "grip", "home", "navigate_to", "move_base"})
_DEFAULT_STEPS = 10_000


@dataclass(frozen=True)
class Cell:
    suite: str
    task: str
    seed: int
    max_episode_steps: int = _DEFAULT_STEPS
    cuda_device: int | None = None


def add_cell_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--suite", choices=("target", "pretrain", "all"), default="target")
    parser.add_argument("--task", required=True, help="RoboCasa365 environment name")
    parser.add_argument("--seed", type=int, required=True)


def add_boot_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--sam3-endpoint",
        default=os.getenv("PYRUALEAN_SAM3_ENDPOINT"),
        help="Optional SAM3 service for locate/segment; else use --cuda-device with SAM3_CHECKPOINT_PATH",
    )
    parser.add_argument(
        "--render", choices=("egl", "osmesa"), default=os.getenv("MUJOCO_GL", "egl"),
        help="EGL on the selected GPU or software OSMesa (requires libOSMesa)",
    )


def cell_from_args(args: argparse.Namespace) -> Cell:
    limit = args.max_episode_steps if args.max_episode_steps is not None else _DEFAULT_STEPS
    return Cell(args.suite, args.task, args.seed, limit, args.cuda_device)


def boot_options(args: argparse.Namespace) -> dict[str, Any]:
    return {"sam3_endpoint": args.sam3_endpoint, "render": args.render}


class Kitchen:
    """One recorded observation per motion call, not per native action."""

    def __init__(self, scene: Scene, sam3: Any) -> None:
        self.scene = scene
        self.motion = Motion(scene)
        self.vision = Vision(sam3)
        self.state = Steps(scene.output)
        self._record()

    def _record(self) -> int:
        views = self.scene.views()
        self.vision.update(views)
        images = self.vision.metadata()
        for name, (rgb, depth, _) in views.items():
            images[name].update(color=rgb, depth=depth)
        return self.state.record(
            {"vision": images, "state": self.motion.state(), "instruction": self.scene.instruction},
            {"step": self.scene.steps, "step_limit": self.scene.limit, "over": self.scene.over()},
        )

    def execute_tool(self, name: str, input_dict: dict[str, Any]) -> dict[str, Any]:
        if name == "view_env_state":
            try:
                index = self.state.index(int(input_dict.get("step", -1)))
            except IndexError as exc:
                return {"error": str(exc)}
            result = {}
        elif name in _MOTIONS:
            if self.scene.over():
                return {"interrupted": True}
            result = self.motion.execute(name, input_dict)
            index = self._record()
        else:
            return self.vision.execute(name, input_dict)
        record = self.state.records[index]
        return {
            "step": index,
            "task_language": record["instruction"],
            "state": record,
            "truncated": record["truncated"],
            "terminated": False,
            "log": {"tool": name, "result": result},
        }

    def artifact(self, name: str, step: int = -1) -> bytes:
        if name not in RobocasaCoderRobot.ON_MOTION_IMAGES:
            raise ValueError("unknown RoboCasa camera artifact")
        return self.state.load_bytes(name, step=step)

    def env_steps(self) -> int:
        return self.scene.steps

    def episode_over(self) -> bool:
        return self.scene.over()

    def episode_record(self) -> dict[str, Any]:
        return {"first_solved_step": self.scene.first_solved_step}

    def cancel(self) -> None:
        self.scene.cancelled.set()

    def solved(self) -> bool:
        return self.scene.solved

    def close(self) -> None:
        self.scene.close()


def boot(
    cell: Cell,
    out_dir: Path,
    *,
    sam3_endpoint: str | None = None,
    render: str = "egl",
    episode_end: str = "evaluator",
) -> tuple[Kitchen, list]:
    check_episode_end(episode_end)
    if cell.max_episode_steps <= 0:
        raise ValueError("the native action budget must be positive")
    if render not in ("egl", "osmesa"):
        raise ValueError("render must be egl or osmesa")
    # Both robosuite and PyOpenGL pick their rendering backend on first import.
    os.environ["MUJOCO_GL"] = os.environ["PYOPENGL_PLATFORM"] = render
    if render == "egl" and cell.cuda_device is not None:
        os.environ["MUJOCO_EGL_DEVICE_ID"] = str(cell.cuda_device)
    local_device = cell.cuda_device if os.getenv("SAM3_CHECKPOINT_PATH") else None
    sam3 = sam3_client(sam3_endpoint, local_device)
    out_dir.mkdir(parents=True, exist_ok=True)
    scene = Scene(cell, out_dir, episode_end=episode_end)
    try:
        return Kitchen(scene, sam3), []
    except BaseException:
        scene.close()
        raise


def make_backend(toolkit: Kitchen) -> Kitchen:
    return toolkit


def dump_card(toolkit: Kitchen, cell: Cell, out_dir: Path) -> TaskCard:
    raw = toolkit.state.records[0]["state"]
    card = TaskCard(
        suite=cell.suite,
        task=cell.task,
        seed=cell.seed,
        robot=ROBOT,
        task_language=toolkit.scene.instruction,
        max_env_steps=cell.max_episode_steps,
        object_names=[],
        images={cam: str(toolkit.state.artifact_path(f"{cam}.png", step=0)) for cam in CAMERAS},
        station=DEFAULT_STATIONS[ROBOT].to_json(),
        facts={
            "initial mobile base [x, y, z] (m)": [round(x, 4) for x in raw["base_pos"]],
            "initial right grasp point [x, y, z] (m)": [round(x, 4) for x in raw["tcp_pos"]],
            "initial right pitch / yaw / roll (deg)": [round(raw[k], 2) for k in ("pitch", "yaw", "roll")],
            "initial right gripper opening": round(raw["gripper"], 3),
        },
    )
    (out_dir / "card.json").write_text(card.to_json() + "\n", encoding="utf-8")
    return card
