# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""Registry of the robots the coder harness drives.

Each robot module (``pyrualean.coder.libero_xpl``, ``pyrualean.coder.robotwin_xpl``,
``pyrualean.coder.robodojo_xpl``,
``pyrualean.coder.robolab_xpl``) defines a module-level ``ADAPTER``: the robot class and the host
module
that boots the simulator for it.  ``get_adapter(name)`` imports the module lazily, so a robot whose
simulator is not installed does not break the others.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any

#: The robots, one per simulator: LIBERO (LIBERO and LIBERO-PRO), RoboTwin 2.0, RoboDojo, RoboLab.
ROBOTS: tuple[str, ...] = ("libero_xpl", "robotwin_xpl", "robodojo_xpl", "robolab_xpl")


@dataclass(frozen=True)
class RobotAdapter:
    """What the host and the prompt need to know about one robot."""

    #: The robot's name (one of :data:`ROBOTS`).
    name: str
    #: The program-facing robot class (a :class:`pyrualean.coder._robot.RobotBase`).
    robot_cls: type
    #: Module exposing ``Cell``, ``add_cell_args``, ``add_boot_args``, ``cell_from_args``,
    #: ``boot_options``, ``boot``, ``make_backend`` and ``dump_card`` (see ``hosts/common.py``).
    host: str

    @property
    def cameras(self) -> tuple[str, ...]:
        return tuple(getattr(self.robot_cls, "CAMERAS", ()))

    def host_module(self) -> Any:
        return importlib.import_module(self.host)


def get_adapter(name: str) -> RobotAdapter:
    """Return the adapter of robot ``name`` (one of :data:`ROBOTS`)."""

    if name not in ROBOTS:
        raise ValueError(f"unknown robot {name!r}; known: {ROBOTS}")
    module = importlib.import_module(f"pyrualean.coder.{name}")
    adapter = getattr(module, "ADAPTER", None)
    if not isinstance(adapter, RobotAdapter):
        raise ImportError(f"pyrualean.coder.{name} defines no ADAPTER")
    return adapter


__all__ = ["ROBOTS", "RobotAdapter", "get_adapter"]
