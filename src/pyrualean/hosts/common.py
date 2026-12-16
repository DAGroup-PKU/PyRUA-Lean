# Modified for PyRUA-Skydive simulation support.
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
``make_backend(toolkit)`` (a :class:`pyrualean.Backend`) and ``dump_card(toolkit, cell, out_dir)``
(a :class:`pyrualean.prompt.TaskCard`); :mod:`pyrualean.play` drives any of them through the
robot's adapter.  ``EPISODE_END_OPTION`` says that ``boot`` takes ``episode_end``
(:mod:`pyrualean.episode_end`), ``CANONICAL_OPTION`` that it takes ``canonical`` (the scene
translated into the canonical frame).
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterator
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np

#: The schema of ``result.json``.
RESULT_SCHEMA = "pyrualean-episode-v2"

_step_callback: ContextVar[Callable[[dict[str, np.ndarray]], None] | None] = ContextVar(
    "step_callback", default=None
)


@contextlib.contextmanager
def capture_steps(callback: Callable[[dict[str, np.ndarray]], None]) -> Iterator[None]:
    """Observe native actions synchronously in this context, not reset or tool records.

    Each camera's upright HWC uint8 RGB image is borrowed for the duration of the call.
    Copy it if keeping it, and do not mutate it. An evaluation client that ends without
    sending a final observation produces no frame for that last action.
    """

    token = _step_callback.set(callback)
    try:
        yield
    finally:
        _step_callback.reset(token)


def _capture_xpl(env: Any, obs: dict[str, Any], ended: bool) -> None:
    """RoboDojo and RoboTwin already receive upright colour with each native action."""

    callback = _step_callback.get()
    if callback is None:
        return

    import numpy as np

    from ..harness import ROBODOJO_CAMERAS
    from .xpolicylab_bridge import BridgeEnv

    # BridgeEnv returns its previous observation when the client ends without a new one.
    # A bare environment can instead return a fresh image along with its terminal flag.
    if ended and isinstance(env, BridgeEnv):
        return
    vision = obs["vision"]
    callback(
        {
            name: np.asarray(color, dtype=np.uint8)[..., :3]
            for name in ROBODOJO_CAMERAS
            if (color := (vision.get(name) or {}).get("color")) is not None
        }
    )


def stop_all(toolkit: Any, daemons: list[Any]) -> None:
    """Close the toolkit and stop its servers, ignoring errors."""

    if toolkit is not None:
        with contextlib.suppress(Exception):
            toolkit.close()
    for daemon in reversed(daemons):
        with contextlib.suppress(Exception):
            daemon.stop()


__all__ = ["RESULT_SCHEMA", "capture_steps", "stop_all"]
