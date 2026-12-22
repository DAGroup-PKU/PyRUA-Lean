# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""PyRUA-Lean, Coder branch: the harness PyRUA-Coder 1.0 is trained and evaluated with.

A model drives a robot by writing Python: one tool, ``python(code)``, runs each reply's code in a
persistent session where ``robo`` (the coder API, :class:`pyrualean.coder.robodojo.RobodojoRobot`)
is
bound to the live robot.  The same prompt and the same API run on every station: LIBERO and
LIBERO-PRO (``libero_xpl``), RoboTwin 2.0 (``robotwin_xpl``), RoboDojo (``robodojo_xpl``) and
RoboLab (``robolab_xpl``).  :func:`pyrualean.coder.play.play_episode` runs one episode against an
OpenAI-compatible server of the model.
"""

from .. import __version__ as __version__
from ._backend import Backend, CallRecord, EpisodeFinished, Ledger, ToolError
from ._robot import RobotBase
from .prompt import TaskCard, api_reference
from .robots import ROBOTS, RobotAdapter, get_adapter

__all__ = [
    "Backend",
    "CallRecord",
    "EpisodeFinished",
    "Ledger",
    "ROBOTS",
    "RobotAdapter",
    "RobotBase",
    "TaskCard",
    "ToolError",
    "api_reference",
    "get_adapter",
    "__version__",
]
