# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""The host of the robot ``robolab_xpl``: one RoboLab task in this process, RoboDojo's tools on it.

One episode per process, like every host (``pyrualean coder play --robot robolab_xpl --task
BananaInBowlTask --seed 0 ...``).  The environment is built here (:mod:`.robolab_scene`: Isaac Sim
5.1 / Isaac Lab 2.3 through RoboLab's own registration of the DROID arm with joint-position
actions) and the tools of :mod:`.robolab_tools` run on it.  SAM3 is the one service, as for
``libero_xpl``: ``--sam3-endpoint`` (or ``PYRUALEAN_SAM3_ENDPOINT``) names this library's SAM3
service (:mod:`.sam3_service`, ``host:port``); without one ``locate`` / ``segment`` answer that SAM3
is not configured.

It needs RoboLab, Isaac Lab and Isaac Sim importable: run it with RoboLab's interpreter
(``install/robolab.sh``) with this library installed.  The GPU is the process's ``cuda:0``
(``CUDA_VISIBLE_DEVICES``).

The task card is LIBERO's (the arm's initial grasp point, its gripper's angles and opening, the
native-action budget: the task's ``episode_length_s`` at RoboLab's 15 Hz) and carries the station
(:class:`pyrualean.coder.harness.Station`): one Panda arm with a Robotiq gripper, its base,
cameras and
reach, in the canonical frame, for the coder harness's embodiment block.
"""

from __future__ import annotations

import argparse
import math
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..prompt import TaskCard
from .libero_dojo import compute_reach, sam3_client
from .libero_scene import CANONICAL_TABLE_Z

ROBOT = "robolab_xpl"
SUITE = "robolab120"
#: Joints of the arm at rest: the table checks of RoboDojo's (fingertips 2 mm, joints 1.5 cm).
TIP_KEEP_M = 0.002
JOINT_KEEP_M = 0.015
#: ``pyrualean coder play``'s default ``--max-episode-steps``: taken as "not given" (the task's own
#: episode length then).
_PLAY_DEFAULT_STEPS = 10000
#: :func:`boot` takes ``episode_end``: under ``finish`` RoboLab's success terms do not end a solved
#: episode, the scene notes when they first held and judges the scene when the policy has finished.
EPISODE_END_OPTION = True
#: A native action turns a joint by at most about this much: the Panda's joint speed limits
#: (2.175 rad/s for joints 1-4, 2.61 for 5-7) at 15 Hz, and the motion's own step
#: (``JOINT_STEP_RAD``).
ACTION_STEP_RAD = 0.15


@dataclass(frozen=True)
class Cell:
    """One RoboLab cell: a RoboLab-120 task (its class name) and an initial layout (``seed``: 0 the
    authored scene, s > 0 RoboLab's initial-pose randomization at episode index s)."""

    task: str
    seed: int
    #: None: the task's own episode length at 15 Hz
    max_episode_steps: int | None = None
    suite: str = SUITE
    cuda_device: int | None = field(default=None, compare=False)

    def __post_init__(self) -> None:
        steps = self.max_episode_steps
        if steps is not None and int(steps) == _PLAY_DEFAULT_STEPS:
            object.__setattr__(self, "max_episode_steps", None)

    @property
    def tag(self) -> str:
        return f"{self.task}_s{self.seed}"


def add_cell_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--task", required=True, help="a RoboLab-120 task class, e.g. BananaInBowlTask"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="0: the authored layout; s > 0: RoboLab's init-pose noise",
    )


def add_boot_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--sam3-endpoint",
        default=os.environ.get("PYRUALEAN_SAM3_ENDPOINT"),
        help=(
            "SAM3: host:port of pyrualean.coder.hosts.sam3_service; "
            "default $PYRUALEAN_SAM3_ENDPOINT"
        ),
    )


def cell_from_args(args: argparse.Namespace) -> Cell:
    steps = getattr(args, "max_episode_steps", None)
    return Cell(
        task=str(args.task),
        seed=int(args.seed),
        max_episode_steps=None if steps is None else int(steps),
        cuda_device=getattr(args, "cuda_device", None),
    )


def boot_options(args: argparse.Namespace) -> dict[str, Any]:
    return {"sam3_endpoint": getattr(args, "sam3_endpoint", None)}


def boot(
    cell: Cell,
    out_dir: Path,
    *,
    sam3_endpoint: str | None = None,
    episode_end: str = "evaluator",
    **ignored: Any,
) -> tuple[Any, list[Any]]:
    """Build the scene and the toolkit; returns ``(toolkit, daemons)`` (no daemons)."""

    del ignored
    from ..episode_end import check_episode_end

    check_episode_end(episode_end)
    from .robolab_scene import RobolabScene
    from .robolab_tools import RobolabToolkit

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scene = RobolabScene(
        cell.task,
        cell.seed,
        out_dir,
        max_env_steps=cell.max_episode_steps,
        tip_keep_m=TIP_KEEP_M,
        joint_keep_m=JOINT_KEEP_M,
        end_on_success=episode_end == "evaluator",
    )
    try:
        toolkit = RobolabToolkit(scene, sam3_client(sam3_endpoint, None), out_dir)
    except BaseException:
        scene.close()
        raise
    return toolkit, []


def make_backend(toolkit: Any) -> Any:
    from .robolab_tools import RobolabBackend

    return RobolabBackend(toolkit)


# -- the station: the embodiment block's numbers ------------------------------------------------

BODY = (
    "RoboLab's DROID station: one Panda arm (Franka "
    "Robotics) with a Robotiq 2F-85 gripper, at a table"
)


def station_of(toolkit: Any) -> Any:
    """The station of this scene (:class:`pyrualean.coder.harness.Station`), canonical frame."""

    from ..harness import Camera, Station, field_of_view, left_on_left
    from . import robolab_tools as tools
    from .robolab_scene import ARM, CAMERAS

    scene = toolkit.scene
    record = toolkit.state.records[0]
    cameras = []
    for name in CAMERAS:
        meta = (record.get("cameras") or {}).get(name) or {}
        shape = meta.get("shape") or [0, 0, 3]
        rows, cols = int(shape[0]), int(shape[1])
        fixed = name == "cam_head"
        cameras.append(
            Camera(
                name,
                "fixed" if fixed else f"{ARM} wrist",
                rows,
                cols,
                field_of_view(meta.get("intrinsic_matrix"), rows, cols),
                bool(meta.get("has_depth", True)),
                None,
                # the left over-shoulder camera looks ahead over the table: the robot's left on the
                # image's left
                left_on_left(meta.get("extrinsic_matrix")) if fixed else None,
            )
        )
    tcp_offset, tip_offset = scene.offsets()
    zero, span = tools.grip_span(scene)
    return Station(
        body=BODY,
        arms=(ARM,),
        joints=len(scene.start_joints),
        action_step_rad=ACTION_STEP_RAD,
        bases={ARM: tuple(round(float(v), 4) for v in scene.frame.base_c)},  # type: ignore[misc]
        table_top_z=CANONICAL_TABLE_Z,
        gripper_kind=tools.GRIPPER_KIND,
        grip_zero_m=round(zero, 4),
        grip_span_m=round(span, 4),
        grip_max_m=round(zero + span, 4),
        cameras=tuple(cameras),
        tip_keep_m=TIP_KEEP_M,
        reach=compute_reach(scene),
        joint_keep_m=JOINT_KEEP_M,
        # RoboLab checks its success terms after every native action: under the evaluator protocol
        # it
        # ends the episode when they hold; under finish, it judges the scene when the policy has
        # finished
        judging="sim",
        tcp_offset_m=round(tcp_offset, 4),
        tip_offset_m=round(tip_offset, 4),
        control=None,
    )


def _fmt(values: Any) -> str:
    return "[" + ", ".join(f"{float(v):.3f}" for v in values) + "]"


def _head_viewpoint_fact(extrinsic: Any) -> str | None:
    """Describe an obliquely mounted head camera whose image axes are rotated relative to
    world x/y.
    """

    if extrinsic is None:
        return None
    try:
        rows = [[float(v) for v in row] for row in extrinsic]
    except (TypeError, ValueError):
        return None
    if len(rows) != 4 or any(len(r) != 4 for r in rows):
        return None
    # OpenGL camera looks along -Z; yaw_deg = clockwise angle from canonical +y toward +x.
    look_x, look_y = -rows[0][2], -rows[1][2]
    yaw_deg = math.degrees(math.atan2(look_x, look_y))
    if abs(yaw_deg) < 15.0 or abs(yaw_deg) > 135.0:
        return None
    shoulder = "left" if rows[0][3] < 0 else "right"
    turn = "clockwise" if yaw_deg > 0 else "counter-clockwise"
    return (
        f"cam_head sits over the robot's {shoulder} "
        f"shoulder, angled about {round(abs(yaw_deg))} deg "
        f"{turn} across the table; judge left/right (negative/positive x) and front/back "
        "(negative/positive y) from world coordinates rather than the image axes"
    )


def dump_card(toolkit: Any, cell: Cell, out_dir: Path) -> TaskCard:
    """Write ``card.json`` plus the step-0 images and return the card (LIBERO's facts for the one
    arm, the native-action budget, the station).  Nothing privileged: no object poses."""

    from ..robodojo import _arm_state
    from .robolab_scene import ARM, CAMERAS

    record = toolkit.state.records[0]
    raw = record["state"]
    card_dir = Path(out_dir) / "card"
    card_dir.mkdir(exist_ok=True)
    images: dict[str, str] = {}
    for camera in CAMERAS:
        source = toolkit.state.artifact_path(f"{camera}.png", step=0)
        if source.is_file():
            target = card_dir / f"{camera}.png"
            shutil.copyfile(source, target)
            images[camera] = str(target)
    start = _arm_state(raw, ARM)
    tcp = raw.get(f"{ARM}_tcp_pos") or list(start.tcp_pos)
    opening = float((raw.get(f"{ARM}_ee_joint_state") or [1.0])[0])
    facts: dict[str, Any] = {
        f"{ARM} arm initial grasp point [x, y, z]": f"{_fmt(tcp)} m",
        f"{ARM} gripper initial pitch / yaw / roll": (
            f"{round(start.pitch)} / {round(start.yaw)} / {round(start.roll)} deg"
        ),
        f"{ARM} gripper opening": f"{opening:.2f} (1 = open, 0 = closed)",
    }
    head_meta = (record.get("cameras") or {}).get("cam_head") or {}
    viewpoint = _head_viewpoint_fact(head_meta.get("extrinsic_matrix"))
    if viewpoint:
        facts["head camera viewpoint"] = viewpoint
    budget = int(toolkit.scene.limit)
    facts["native action budget"] = f"{budget} (a motion call spends one or more)"
    card = TaskCard(
        suite=cell.suite,
        task=cell.task,
        seed=cell.seed,
        task_language=record["instruction"],
        object_names=[],
        images=images,
        max_env_steps=budget,
        robot=ROBOT,
        facts=facts,
        station=station_of(toolkit).to_json(),
    )
    (Path(out_dir) / "card.json").write_text(card.to_json() + "\n", encoding="utf-8")
    return card


__all__ = [
    "BODY",
    "EPISODE_END_OPTION",
    "Cell",
    "ROBOT",
    "SUITE",
    "add_boot_args",
    "add_cell_args",
    "boot",
    "boot_options",
    "cell_from_args",
    "dump_card",
    "make_backend",
    "station_of",
]
