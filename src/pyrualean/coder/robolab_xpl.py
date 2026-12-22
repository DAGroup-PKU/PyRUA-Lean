# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""RoboLab with the coder API: the robot ``robolab_xpl``.

NVlabs' RoboLab (Isaac Lab, RoboLab-120: 120 tasks with RoboLab's own success checks) with the
primitives of the coder API (:class:`pyrualean.coder.robodojo.RobodojoRobot`), as LIBERO has them
(``pyrualean.coder.libero_xpl``): the same names, arguments, result types and fields, one arm
(``"right"``), the cameras ``cam_head`` and ``cam_right_wrist``.  The class is LIBERO's single-arm
class: a program written for LIBERO or RoboDojo runs here unchanged, and the prompt is the other
stations' up to the task card.

What RoboLab's robot is, the task card's embodiment block says: DROID's Franka Panda with a Robotiq
2F-85 gripper at a table; RoboLab's default DROID cameras: the left over-shoulder camera, beside the
robot looking ahead over the table (``cam_head``), and the wrist camera (``cam_right_wrist``),
1280 x 720
with depth.  How the tools behind the class work on RoboLab (joint targets planned with
the host's inverse kinematics, the gripper's targets, the canonical frame) is in
:mod:`pyrualean.coder.hosts.robolab_tools`; the host is :mod:`pyrualean.coder.hosts.robolab_dojo`.
"""

from __future__ import annotations

from typing import ClassVar

from .libero_xpl import ARM, CAMERAS, LiberoDojoRobot, State
from .robots import RobotAdapter


class RobolabDojoRobot(LiberoDojoRobot):
    __doc__ = LiberoDojoRobot.__doc__

    NAME: ClassVar[str] = "robolab_xpl"


ADAPTER = RobotAdapter(
    name="robolab_xpl",
    robot_cls=RobolabDojoRobot,
    host="pyrualean.coder.hosts.robolab_dojo",
)


__all__ = ["ADAPTER", "ARM", "CAMERAS", "RobolabDojoRobot", "State"]
