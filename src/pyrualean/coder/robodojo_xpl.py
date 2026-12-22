# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""RoboDojo's depth robot under RoboDojo's own evaluation client, through XPolicyLab.

The coder API (:class:`pyrualean.coder.robodojo.RobodojoRobot`) served to RoboDojo's evaluation
client as
an XPolicyLab policy: the client owns the simulator and gives the verdict
(:mod:`pyrualean.coder.hosts.xpolicylab_robodojo`).  Its perception reads a depth image and the
camera
matrices: the adapter's client configuration switches them on in RoboDojo's evaluation client
(``integrations/xpolicylab/PyRUA_Lean/client_root.py``).
"""

from __future__ import annotations

from typing import ClassVar

from .robodojo import RobodojoRobot
from .robots import RobotAdapter


class RobodojoOfficialRobot(RobodojoRobot):
    __doc__ = RobodojoRobot.__doc__

    NAME: ClassVar[str] = "robodojo_xpl"

    def _reported_success(self) -> bool:
        # RoboDojo's client ends the episode itself the moment the task is solved, and reports
        # that verdict; by then no action is taken any more, so the hosts may stop there too
        return bool(self._backend.solved())


ADAPTER = RobotAdapter(
    name="robodojo_xpl",
    robot_cls=RobodojoOfficialRobot,
    host="pyrualean.coder.hosts.xpolicylab_robodojo",
)


__all__ = ["ADAPTER", "RobodojoOfficialRobot"]
