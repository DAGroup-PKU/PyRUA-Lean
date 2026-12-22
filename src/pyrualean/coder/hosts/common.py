# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""What every host shares.

A host module (``libero_dojo``, ``xpolicylab_robotwin``, ``xpolicylab_robodojo``, ``robolab_dojo``)
exposes ``Cell``, ``add_cell_args(parser)``, ``add_boot_args(parser)``, ``cell_from_args(args)``,
``boot_options(args)``, ``boot(cell, out_dir, **options) -> (toolkit, daemons)``,
``make_backend(toolkit)`` (a :class:`pyrualean.coder.Backend`) and ``dump_card(toolkit, cell,
out_dir)``
(a :class:`pyrualean.coder.prompt.TaskCard`); :mod:`pyrualean.coder.play` drives any of them
through the
robot's adapter.  ``EPISODE_END_OPTION`` says that ``boot`` takes ``episode_end``
(:mod:`pyrualean.coder.episode_end`), ``CANONICAL_OPTION`` that it takes ``canonical`` (the scene
translated into the canonical frame).
"""

from __future__ import annotations

import contextlib
from typing import Any

#: The schema of ``result.json``.
RESULT_SCHEMA = "pyrualean-episode-v2"


def stop_all(toolkit: Any, daemons: list[Any]) -> None:
    """Close the toolkit and stop its servers, ignoring errors."""

    if toolkit is not None:
        with contextlib.suppress(Exception):
            toolkit.close()
    for daemon in reversed(daemons):
        with contextlib.suppress(Exception):
            daemon.stop()


__all__ = ["RESULT_SCHEMA", "stop_all"]
