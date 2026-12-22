# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0


"""Policy API for Uni's prepared gripper simulations. No simulator imports."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, ClassVar

from ._robot import RobotBase
from .robots import RobotAdapter


@dataclass(frozen=True)
class Scene:
    """A recorded observation. Angles are fixed-axis XYZ radians, lengths metres."""

    task: str
    step: int
    ended: bool
    arms: dict[str, dict[str, Any]]
    snapshot_id: str
    cameras: tuple[str, ...]
    calibration: dict[str, dict[str, Any]]


@dataclass(frozen=True)
class Motion:
    """Measured result. A missing arrival flag gives no evidence of arrival."""

    state: Scene
    feedback: dict[str, Any]
    image_error: str | None


class UniGripperRobot(RobotBase):
    """One or more simulated grippers controlled at their world-frame grasp sites."""

    NAME: ClassVar[str] = "uni_gripper"
    ABSENT_MEMBERS = frozenset({"world_map", "done"})
    STATEFUL_TOOLS = frozenset({"move", "hold"})
    RESULT_TYPES: ClassVar[tuple] = (Scene, Motion)
    SUMMARY_KEYS = ("step", "targets_reached", "stop_reason", "image_error")

    @property
    def done(self):
        raise AttributeError("The native verdict is read after the episode")

    def world_map(self, *args, **kwargs):
        raise AttributeError("This backend does not expose dense world maps")

    def _state_from_envelope(self, envelope):
        return Scene(**envelope["state"])

    def _summary_dict(self):
        state = self._current_state()
        return dict(step=state.step, arms=state.arms, ended=state.ended, cameras=state.cameras)

    def state(self, step: int = -1) -> Scene:
        """Read the last state or a recorded native step. Each arm has pose and gripper."""
        return super().state(step)

    def capture(self) -> Scene:
        """Refresh all RGB views and available calibration without stepping physics."""
        return self._state_from_envelope(self._readonly("capture_scene", {}))

    def _motion(self, name, args):
        return self._stateful(
            name,
            args,
            lambda payload: Motion(
                self._last_state, payload["feedback"], payload.get("image_error")
            ),
        )

    def move(
        self, targets: list[dict], *, profile: str = "standard", max_steps: int = 24
    ) -> Motion:
        """Move simultaneously to absolute world grasp-site targets. Other arms hold.

        Each dict needs arm (name), pose ([x,y,z,roll,pitch,yaw] in m and XYZ radians)
        and optionally gripper (0 closed to 1 open). Omitting gripper preserves its command.
        Arms with metric limits also accept gripper_opening_m instead of gripper.
        Use standard, approach or precision for 1-24 steps. Check feedback and measured pose.
        """
        return self._motion("move", dict(targets=targets, profile=profile, max_steps=max_steps))

    def hold(self, steps: int = 1) -> Motion:
        """Hold the current targets for 1 to 40 control commands."""
        return self._motion("hold", {"steps": steps})


class DirectGripperRobot(UniGripperRobot):
    """Simulated grippers with separate opening and closing commands."""

    STATEFUL_TOOLS = UniGripperRobot.STATEFUL_TOOLS | {"grasp", "release"}

    def grasp(self, arms: list[str], steps: int = 6) -> Motion:
        """Close the listed grippers together for 1 to 12 commands."""
        return self._motion("grasp", dict(targets=[{"arm": name} for name in arms], steps=steps))

    def release(self, arms: list[str], steps: int = 6) -> Motion:
        """Open the listed grippers together for 1 to 12 commands."""
        return self._motion("release", dict(targets=[{"arm": name} for name in arms], steps=steps))


class LocalizingRobot(DirectGripperRobot):
    """Simulated grippers with snapshot localization."""

    def locate(self, method: str, *, snapshot_id: str | None = None, **arguments) -> dict:
        """Query a frozen snapshot. See the task card for enabled methods. Use [row,col].

        triangulate takes observations=[{"camera": name, "pixel": [row,col]}, ...].
        pixels takes camera and 1-4 points=[[row,col], ...] on calibrated depth views.
        segment takes camera and either prompt or point. Defaults to the latest snapshot.
        """
        return self._readonly(
            "locate",
            dict(method=method, snapshot_id=snapshot_id or self.state().snapshot_id, **arguments),
        )


def for_episode(adapter, backend):
    """Keep camera names and supported methods local to this episode's API and prompt."""
    base = UniGripperRobot
    if backend.profile == "direct":
        base = LocalizingRobot if backend.methods else DirectGripperRobot
    cameras = backend.cameras
    cls = type(
        base.__name__,
        (base,),
        {
            "__doc__": base.__doc__,
            "CAMERAS": cameras,
            "IMAGE_ARTIFACTS": {(name, "high"): name for name in cameras},
            "ON_MOTION_IMAGES": cameras,
        },
    )
    return replace(adapter, robot_cls=cls, show_examples=f"`robo.show({cameras[0]!r})`")


ADAPTER = RobotAdapter(
    name="uni_gripper",
    robot_cls=UniGripperRobot,
    host="pyrualean.hosts.uni",
    knowledge="uni_gripper",
    blurb="a simulated gripper system in a prepared Uni episode",
)
