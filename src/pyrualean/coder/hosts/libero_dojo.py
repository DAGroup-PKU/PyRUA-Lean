# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""The host of the robot ``libero_xpl``: LIBERO and LIBERO-PRO in this process, the coder tools on
it.

One episode per process, like every host (``pyrualean coder play --robot libero_xpl ...``).  The
scene is
built here (:mod:`.libero_scene`: LIBERO's suites and initial states as RLinf's ``LiberoEnv`` maps a
cell, LIBERO's success predicate), rendered on the CPU by default, and the tools of
:mod:`.libero_dojo_tools` run on it.  SAM3 is the one service: ``--sam3-endpoint`` (or
``PYRUALEAN_SAM3_ENDPOINT``) names this library's SAM3 service (:mod:`.sam3_service`,
``host:port``); without one, SAM3 is loaded in this process on ``--cuda-device``
(:mod:`.sam3_local`), and without that either ``locate`` / ``segment`` answer that SAM3 is not
configured.

It needs LIBERO-PRO, robosuite and MuJoCo importable (``install/libero.sh``).

The task card is the coder harness's (the arm's initial grasp point, its gripper's angles and
opening, the native-action budget: LIBERO's standard horizon of the suite) and carries the station
(:class:`pyrualean.coder.harness.Station`): one Panda arm, its base, gripper, cameras and reach,
in the
canonical frame, for the card's embodiment block.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..prompt import TaskCard
from .libero_scene import ARM, CAMERAS, CANONICAL_TABLE_Z, suite_steps

ROBOT = "libero_xpl"
#: Joints of the arm at rest: the table checks of RoboDojo's (fingertips 2 mm, joints 1.5 cm).
TIP_KEEP_M = 0.002
JOINT_KEEP_M = 0.015
#: ``pyrualean coder play``'s default ``--max-episode-steps``: taken as "not given" (the suite's own
#: horizon then).
_PLAY_DEFAULT_STEPS = 10000
#: func:`boot` takes ``episode_end`` (:mod:`pyrualean.coder.episode_end`): under ``finish`` LIBERO
#: does not
#: end a solved episode, it notes when its predicate first held and judges the scene when the policy
#: has finished.
EPISODE_END_OPTION = True


@dataclass(frozen=True)
class Cell:
    """One LIBERO-PRO cell: suite, task index, seed (the initial state ``seed % trials``)."""

    suite: str
    task: int
    seed: int
    #: None: LIBERO's standard horizon of the suite (spatial 220, object 280, goal 300, long 520)
    max_episode_steps: int | None = None
    libero_type: str = "pro"
    cuda_device: int | None = None
    #: ``cpu`` (Mesa's software renderer) or ``egl:<device>``
    render: str = field(default="cpu", compare=False)

    def __post_init__(self) -> None:
        if self.libero_type != "pro":
            raise ValueError("libero_xpl runs LIBERO-PRO's suites (libero_type 'pro')")
        steps = self.max_episode_steps
        if steps is None or int(steps) == _PLAY_DEFAULT_STEPS:
            object.__setattr__(self, "max_episode_steps", suite_steps(self.suite))

    @property
    def tag(self) -> str:
        return f"{self.suite.replace('libero_', '')}_t{self.task}_s{self.seed}"


def add_cell_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--suite", required=True, help="e.g. libero_spatial_swap")
    parser.add_argument("--task", type=int, required=True, help="task index within the suite")
    parser.add_argument("--seed", type=int, default=0, help="initial state: seed %% trials")
    parser.add_argument("--libero-type", default="pro")


def add_boot_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--sam3-endpoint",
        default=os.environ.get("PYRUALEAN_SAM3_ENDPOINT"),
        help="SAM3: host:port of pyrualean coder sam3; default $PYRUALEAN_SAM3_ENDPOINT, "
        "else in this process on --cuda-device",
    )
    parser.add_argument(
        "--render",
        default=os.environ.get("PYRUALEAN_LIBERO_RENDER", "cpu"),
        help="cpu (Mesa's software EGL device, no GPU) or egl:<device>",
    )


def cell_from_args(args: argparse.Namespace) -> Cell:
    steps = getattr(args, "max_episode_steps", None)
    return Cell(
        suite=str(args.suite),
        task=int(args.task),
        seed=int(args.seed),
        max_episode_steps=None if steps is None else int(steps),
        libero_type=str(getattr(args, "libero_type", "pro")),
        cuda_device=getattr(args, "cuda_device", None),
    )


def boot_options(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "sam3_endpoint": getattr(args, "sam3_endpoint", None),
        "render": getattr(args, "render", None) or "cpu",
    }


def sam3_client(endpoint: str | None, cuda_device: int | None = None) -> Any:
    """SAM3 for the tools: this library's service at ``endpoint``, else the model in this process on
    ``cuda_device``, else None."""

    endpoint = endpoint or os.environ.get("PYRUALEAN_SAM3_ENDPOINT")
    if endpoint:
        from .sam3_service import Remote

        return Remote(endpoint)
    if cuda_device is not None:
        from . import sam3_local

        return sam3_local.shared(cuda_device=cuda_device)
    return None


def boot(
    cell: Cell,
    out_dir: Path,
    *,
    sam3_endpoint: str | None = None,
    render: str | None = None,
    replay_actions: str | None = None,
    episode_end: str = "evaluator",
    **ignored: Any,
) -> tuple[Any, list[Any]]:
    """Build the scene and the toolkit; returns ``(toolkit, daemons)`` (no daemons: nothing is
    started besides this process).  ``ignored`` swallows options other hosts take.

    ``replay_actions`` names a ``native_actions.jsonl`` of an episode of the same cell (a crashed
    simulator's): its actions are run first, so the episode resumes where that one was (exactly on
    calm motions; long ones can part by numerical noise, see ``tests/test_libero_xpl.py``).
    ``episode_end`` is the episode's protocol (:mod:`pyrualean.coder.episode_end`): ``evaluator``,
    LIBERO's
    own (the episode ends when the predicate holds), or ``finish`` (it runs on; judged at the
    end)."""

    del ignored
    from ..episode_end import check_episode_end

    check_episode_end(episode_end)
    from .libero_dojo_tools import LiberoToolkit
    from .libero_scene import LiberoScene

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scene = LiberoScene(
        cell.suite,
        cell.task,
        cell.seed,
        max_env_steps=cell.max_episode_steps,
        render=render or cell.render,
        tip_keep_m=TIP_KEEP_M,
        joint_keep_m=JOINT_KEEP_M,
        end_on_success=episode_end == "evaluator",
    )
    replay = None
    if replay_actions:
        import json

        with open(replay_actions, encoding="utf-8") as handle:
            replay = [json.loads(line) for line in handle if line.strip()]
    try:
        toolkit = LiberoToolkit(
            scene, sam3_client(sam3_endpoint, cell.cuda_device), out_dir, replay=replay
        )
    except BaseException:
        scene.close()
        raise
    return toolkit, []


def make_backend(toolkit: Any) -> Any:
    from .libero_dojo_tools import LiberoBackend

    return LiberoBackend(toolkit)


# -- the station: the embodiment block's numbers ------------------------------------------------

#: The heights and pitches of the embodiment block's reach (``pyrualean.coder.harness``).
REACH_HEIGHTS = (0.80, 0.90, 1.00)
REACH_PITCHES = (90, 60, 45)


def compute_reach(scene: Any) -> dict[str, tuple[float | None, ...]]:
    """The furthest y the grasp point reaches straight ahead of the base (x = 0), per pitch and
    height, from the starting joints, clear of the table: RoboDojo's search (from y = 0.60 down
    in 5 cm steps, then to 1 cm) with the scene's own inverse kinematics."""

    from . import robodojo_kinematics as rk

    kin = scene.kin
    q0 = scene.start_joints
    x = float(scene.frame.base_c[0])

    def reachable(y: float, z: float, pitch: float) -> bool:
        # the empty gripper's fingers are interchangeable: either roll will do (``move_to``'s rule)
        for roll in (0.0, 180.0):
            target = np.eye(4)
            target[:3, :3] = rk.orientation(pitch, 0.0, roll)
            target[:3, 3] = (x, y, z)
            res = kin.best_solution(target, q0)
            if res.ok and not res.collides:
                return True
        return False

    out: dict[str, tuple[float | None, ...]] = {}
    for pitch in REACH_PITCHES:
        row: list[float | None] = []
        for z in REACH_HEIGHTS:
            y, found = 0.60, None
            while y >= -0.30 - 1e-9:
                if reachable(y, z, pitch):
                    found = y
                    break
                y = round(y - 0.05, 4)
            if found is not None:
                lo, hi = found, min(0.60, round(found + 0.05, 4))
                while hi - lo > 0.01 + 1e-9:
                    mid = round((lo + hi) / 2, 4)
                    lo, hi = (mid, hi) if reachable(mid, z, pitch) else (lo, mid)
                found = round(lo, 2)
            row.append(found)
        out[str(pitch)] = tuple(row)
    return out


def body_of(scene: Any) -> str:
    """What the embodiment block names: the arm, and what the objects stand on."""

    floor = scene.frame.table_z < 0.05  # LIBERO-Object: the objects stand on the floor
    where = "over the floor (the floor is the table top here)" if floor else "at a table"
    return f"LIBERO's single-arm station: one Panda arm (Franka Robotics) {where}"


#: How the arm is driven, as the card says it after its joints (measured on LIBERO's scenes: the
#: grip site moves at most 1.27 cm and turns at most 3.8-4.8 degrees in a native action at full
#: offset; a gripper stroke, open to closed on nothing, takes 13-14 native actions).
CONTROL = (
    "operational-space control of the hand's pose, not of the joints: a native action moves the "
    "grasp point by at most about 0.013 m and turns it by at most about 4 deg; the gripper "
    "opens or "
    "closes all the way in about 14 native actions"
)


def station_of(toolkit: Any) -> Any:
    """The station of this scene (:class:`pyrualean.coder.harness.Station`), canonical frame."""

    from ..harness import Camera, Station, field_of_view, left_on_left
    from . import libero_dojo_tools as tools

    scene = toolkit.scene
    record = toolkit.state.records[0]
    cameras = []
    for name in CAMERAS:
        meta = (record.get("cameras") or {}).get(name) or {}
        shape = meta.get("shape") or [scene.rows, scene.cols, 3]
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
                # agentview faces the robot: its left on the image's right
                # (libero_scene.HEAD_CAMERA)
                left_on_left(meta.get("extrinsic_matrix")) if fixed else None,
            )
        )
    tcp_offset, tip_offset = scene.offsets()
    return Station(
        body=body_of(scene),
        arms=(ARM,),
        joints=len(scene.start_joints),
        action_step_rad=0.2,
        bases={ARM: tuple(round(float(v), 4) for v in scene.frame.base_c)},  # type: ignore[misc]
        table_top_z=CANONICAL_TABLE_Z,
        gripper_kind=tools.GRIPPER_KIND,
        grip_zero_m=tools.GRIP_ZERO_M,
        grip_span_m=tools.GRIP_SPAN_M,
        grip_max_m=tools.GRIP_MAX_M,
        cameras=tuple(cameras),
        tip_keep_m=TIP_KEEP_M,
        reach=compute_reach(scene),
        joint_keep_m=JOINT_KEEP_M,
        # LIBERO checks its predicate after every native action: it ends the episode when it holds,
        # or
        # (the finish protocol) judges the scene when the policy has finished
        judging="sim",
        tcp_offset_m=round(tcp_offset, 4),
        tip_offset_m=round(tip_offset, 4),
        control=CONTROL,
    )


#: LIBERO's instructions say left and right as its agentview camera (the head camera) sees the
#: table, facing the robot: libero_10 task 4's "left plate" stands on the robot's right, task 6's
#: "to the right of the plate" on its left (their BDDL regions).  A card whose instruction says
#: either word says so.
LEFT_RIGHT_FACT = (
    "as the head camera's image shows them; cam_head faces the robot, so the instruction's left is "
    "the robot's right (positive x) and its right the robot's left (negative x)"
)
FRONT_BACK_FACT = (
    "as the head camera's image shows them; cam_head faces the robot, so the instruction's "
    "front is "
    "closer to the camera (bottom of the image, larger y, further from the robot) and its back is "
    "further from the camera (top of the image, smaller y, closer to the robot)"
)
_SIDES = re.compile(r"\b(left|right)\b", re.IGNORECASE)
_FRONT_BACK = re.compile(r"\b(front|back)\b", re.IGNORECASE)


def _fmt(values: Any) -> str:
    return "[" + ", ".join(f"{float(v):.3f}" for v in values) + "]"


def dump_card(toolkit: Any, cell: Cell, out_dir: Path) -> TaskCard:
    """Write ``card.json`` plus the step-0 images and return the card (RoboDojo's facts for the one
    arm, the native-action budget, the station).  Nothing privileged: no object poses."""

    from ..robodojo import _arm_state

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
    if _SIDES.search(record["instruction"]):
        facts["left and right in the task instruction"] = LEFT_RIGHT_FACT
    if _FRONT_BACK.search(record["instruction"]):
        facts["front and back in the task instruction"] = FRONT_BACK_FACT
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
    "CONTROL",
    "EPISODE_END_OPTION",
    "FRONT_BACK_FACT",
    "LEFT_RIGHT_FACT",
    "Cell",
    "ROBOT",
    "add_boot_args",
    "add_cell_args",
    "boot",
    "boot_options",
    "body_of",
    "cell_from_args",
    "compute_reach",
    "dump_card",
    "make_backend",
    "sam3_client",
    "station_of",
]
