# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""RoboTwin 2.0 under its own evaluation client: the robot ``robotwin_xpl``.

The coder API (RoboDojo's depth robot, :class:`pyrualean.coder.robodojo.RobodojoRobot`), field for
field,
on RoboTwin's dual-arm robot in the canonical frame, served to RoboTwin's evaluation client as an
XPolicyLab policy (:mod:`pyrualean.coder.hosts.xpolicylab_robotwin`).  The client owns the
simulator,
picks the seeds, writes the instruction, counts the task's native-action budget and gives the
verdict.

Reads from the client: three colour images, a depth image and the matrices of each camera, the
joint targets, and the measured joint and finger positions and the step count the adapter's
client wrapper adds.  Nothing a call returns says that the task is solved: when the client ends
the episode the state reports ``truncated`` and motion calls end with reason ``truncated``, as on
RoboDojo.  What makes RoboTwin's robot another one (its grippers, its bases above the table, its
reach, its cameras) is on the task card's embodiment block.
"""

from __future__ import annotations

from typing import Any, ClassVar

from . import robodojo as _dojo
from .robodojo import RobodojoRobot, _arm_state
from .robots import RobotAdapter


class RobotwinXplRobot(RobodojoRobot):
    """RoboTwin 2.0's dual-arm robot (aloha-agilex) with the coder API.

    The API reference of the coder harness is rendered from :class:`RobodojoRobot`; the members are
    RoboDojo's, with RoboTwin's state and verdict read from its evaluation client.
    """

    NAME: ClassVar[str] = "robotwin_xpl"

    @property
    def done(self) -> bool:
        """Absent (not in the API reference): there is no success flag to read."""
        raise AttributeError(
            "there is no robo.done: the episode ends by itself the moment the task is solved "
            "(motion calls then raise EpisodeFinished); until then judge progress from the "
            "images and the robot state"
        )

    def _reported_success(self) -> bool:
        # host-facing only (the verdict of play.py, the runtime): no result carries it
        return bool(self._backend.solved())

    # -- internals ----------------------------------------------------------

    def _state_from_envelope(self, envelope: dict[str, Any]) -> _dojo.State:
        summary = envelope.get("state") or {}
        raw = summary.get("state") or {}
        return _dojo.State(
            step=int(envelope.get("step", -1)),
            task=str(envelope.get("task_language") or summary.get("instruction") or ""),
            left=_arm_state(raw, "left"),
            right=_arm_state(raw, "right"),
            # the client has ended the episode (solved, or its budget spent): no further motion
            truncated=bool(envelope.get("truncated") or envelope.get("terminated")),
        )

    def _absorb(self, envelope: dict[str, Any] | None) -> None:
        """Latch ``truncated`` only, whatever ended the episode (as RoboDojo's robot does)."""
        if envelope is None:
            return
        state = self._state_from_envelope(envelope)
        self._last_state = state
        if state.truncated:
            self._truncated = True


ADAPTER = RobotAdapter(
    name="robotwin_xpl",
    robot_cls=RobotwinXplRobot,
    host="pyrualean.coder.hosts.xpolicylab_robotwin",
)


__all__ = ["ADAPTER", "RobotwinXplRobot"]
