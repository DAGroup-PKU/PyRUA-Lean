# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""LIBERO with the coder API: the robot ``libero_xpl``.

LIBERO's and LIBERO-PRO's cells (the same scene, the same instruction, LIBERO's own success
predicate) with the primitives of the coder API (:class:`pyrualean.coder.robodojo.RobodojoRobot`):
the same
names, arguments, result types and fields, so a program written for one station runs on the
other.  What LIBERO's robot is, the task card's embodiment block says: one Franka Panda arm,
robosuite's ``"right"``, with a parallel gripper, at a table (the floor in LIBERO-Object); LIBERO's
fixed camera across the table facing the robot (``cam_head``: the robot's left is on its image's
right), and one in the hand (``cam_right_wrist``), 640 x 480 with depth.  A call that names
another arm or camera is refused with the names there are; ``state().left`` is None.  How the
tools work on LIBERO (an OSC servo planned with the scene's own inverse kinematics, the gripper's
direction, the canonical frame) is in :mod:`pyrualean.coder.hosts.libero_dojo_tools`; the host is
:mod:`pyrualean.coder.hosts.libero_dojo`.

The model-facing documentation is the coder API's, so the prompt is the same up to the task card.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

from . import robodojo as _dojo
from .robodojo import ArmState, Gripper, Home, Move, RobodojoRobot, _scalar, _sequence
from .robodojo_xpl import RobodojoOfficialRobot
from .robots import RobotAdapter

#: The one arm (robosuite's name for it) and the cameras.
ARM = "right"
CAMERAS = ("cam_head", "cam_right_wrist")


def _check_arm(arm: Any, arms: tuple[str, ...], *, both: bool = False) -> None:
    allowed = (*arms, "both") if both else arms
    if arm not in allowed:
        raise ValueError(
            f"arm must be one of {allowed} (this robot "
            f"has {len(arms)} arm: {arms[0]!r}), got {arm!r}"
        )


@dataclass(frozen=True)
class State(_dojo.State):
    __doc__ = _dojo.State.__doc__

    def arm(self, name: str) -> ArmState:
        if name == ARM:
            return self.right
        raise ValueError(f"arm must be one of {(ARM,)} (this robot has one arm), got {name!r}")


class LiberoDojoRobot(RobodojoOfficialRobot):
    __doc__ = RobodojoRobot.__doc__

    NAME: ClassVar[str] = "libero_xpl"
    #: The one arm (the coder reference says ``robo.ARMS`` is the robot's arms; the card names it).
    ARMS: tuple[str, ...] = (ARM,)
    CAMERAS: ClassVar[tuple[str, ...]] = CAMERAS
    IMAGE_ARTIFACTS: ClassVar[dict[tuple[str, str], str]] = {
        (camera, "high"): f"{camera}.png" for camera in CAMERAS
    }
    ON_MOTION_IMAGES: ClassVar[tuple[str, ...]] = tuple(f"{camera}.png" for camera in CAMERAS)
    RESULT_TYPES: ClassVar[tuple[type, ...]] = tuple(
        State if cls is _dojo.State else cls for cls in RobodojoRobot.RESULT_TYPES
    )
    #: The grasp point (the grip site) is this far ahead of the hand along the pointing direction.
    TCP_OFFSET: ClassVar[float] = 0.0968

    # -- motion: RoboDojo's calls, refusing an arm this robot does not have -------------------

    def move_to(
        self,
        xyz: Sequence[float],
        arm: str = "right",
        gripper: int = 0,
        pitch: float | None = None,
        yaw: float | None = None,
        roll: float | None = None,
        path: str = "auto",
    ) -> Move:
        _check_arm(arm, self.ARMS)
        return super().move_to(xyz, arm, gripper, pitch, yaw, roll, path)

    move_to.__doc__ = RobodojoRobot.move_to.__doc__

    def set_gripper(self, arm: str, gripper: int, opening: float | None = None) -> Gripper:
        _check_arm(arm, self.ARMS)
        return super().set_gripper(arm, gripper, opening)

    set_gripper.__doc__ = RobodojoRobot.set_gripper.__doc__

    def home(self, arm: str = "both") -> Home:
        _check_arm(arm, self.ARMS, both=True)
        return super().home(arm)

    home.__doc__ = RobodojoRobot.home.__doc__

    # -- internals ------------------------------------------------------------------------------

    def _state_from_envelope(self, envelope: dict[str, Any]) -> State:
        summary = envelope.get("state") or {}
        raw = summary.get("state") or {}
        base = _dojo._arm_state(raw, ARM)
        tcp = _sequence(raw.get(f"{ARM}_tcp_pos"))
        right = ArmState(
            tcp_pos=tcp if len(tcp) == 3 else base.tcp_pos,  # type: ignore[arg-type]
            pitch=base.pitch,
            yaw=base.yaw,
            roll=base.roll,
            eef_pos=base.eef_pos,
            eef_quat=base.eef_quat,
            gripper=_scalar(raw.get(f"{ARM}_ee_joint_state")),
            joints=base.joints,
        )
        return State(
            step=int(envelope.get("step", -1)),
            task=str(envelope.get("task_language") or summary.get("instruction") or ""),
            left=None,  # type: ignore[arg-type]
            right=right,
            truncated=bool(envelope.get("truncated")),
        )


ADAPTER = RobotAdapter(
    name="libero_xpl",
    robot_cls=LiberoDojoRobot,
    host="pyrualean.coder.hosts.libero_dojo",
)


__all__ = ["ADAPTER", "ARM", "CAMERAS", "LiberoDojoRobot", "State"]
