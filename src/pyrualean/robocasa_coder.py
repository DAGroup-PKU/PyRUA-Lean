# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""The single-arm Coder API on RoboCasa365's mobile PandaOmron."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Integral, Real
from typing import Any, ClassVar

from .libero_xpl import ARM, LiberoDojoRobot, _check_arm
from .libero_xpl import State as SingleArmState
from .robodojo import ArmState, Gripper, Home, Move, ObjectPose, Segment, WorldPoint
from .robots import RobotAdapter

CAMERAS = ("cam_head", "cam_nav", "cam_right_wrist")


@dataclass(frozen=True)
class State(SingleArmState):
    """Recorded step (0 = initial), task instruction, arm and mobile base.

    right: the Panda arm, also available as ``state.arm('right')``. ``left`` is None.
    base_pos: mobile base [x, y, z] in the same fixed world frame as the arm, metres.
    base_quat: mobile base orientation [x, y, z, w].
    truncated: the simulator has stopped; no further motion is possible.
    """

    base_pos: tuple[float, float, float]
    base_quat: tuple[float, float, float, float]


def _step(step: int) -> int:
    if isinstance(step, bool) or not isinstance(step, Integral) or step < -1:
        raise ValueError("step must be -1 (latest) or a non-negative integer")
    return int(step)


def _number(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    return float(value)


def _score(text_prompt: str, min_score: float) -> float:
    if not isinstance(text_prompt, str) or not text_prompt.strip():
        raise ValueError("text_prompt must be a nonempty string")
    score = _number(min_score, "min_score")
    if not 0 <= score <= 1:
        raise ValueError("min_score must be in [0, 1]")
    return score


def _base_result(payload: dict[str, Any]) -> dict[str, Any]:
    # Never forward the host's status, log or task verdict to the program.
    return {
        "reached": bool(payload["reached"]),
        "base_pos": list(payload["base_pos"]),
        "steps_used": int(payload["steps_used"]),
    }


class RobocasaCoderRobot(LiberoDojoRobot):
    """A single ``'right'`` arm and parallel gripper on a mobile base.

    World frame: native kitchen [x, y, z] in metres, z up. The axes and origin
    stay fixed when the base moves or turns. There is no common table height.
    Both arm and base quaternions are [x, y, z, w]. Only ``move_base`` uses
    robot-local commands. Measure again after moving: all three cameras move.

    ``move_to`` drives the grasp point between the finger pads (``state().right.tcp_pos``).
    Angles are in degrees in the fixed world frame. Pitch is 0 level, 90 straight down.
    Yaw is the pointing direction's heading (0 towards +y, +90 towards -x, -90
    towards +x). Roll turns the fingers about the pointing direction. Straight
    down with roll 0, the fingers close along a line at yaw degrees from +x,
    counter-clockwise from above.

    Gripper COMMANDS: ``robo.OPEN`` (-1), ``robo.CLOSE`` (+1), ``robo.KEEP`` (0,
    ``move_to`` only). MEASUREMENTS: 1.0 fully open, 0.0 closed on nothing.
    Motion calls block and consume native actions up to the episode budget.
    Once spent, ``state().truncated`` is true and further motion raises ``EpisodeFinished``.

    Cameras: ``cam_head`` (centre agent view), ``cam_nav`` (front view, looking
    down from the base), ``cam_right_wrist`` (wrist). Each is upright 256 x 256
    RGB; pixels are (row, col), origin top left. Perception reads the current view.
    """

    NAME: ClassVar[str] = "robocasa_coder"
    CAMERAS: ClassVar[tuple[str, ...]] = CAMERAS
    IMAGE_ARTIFACTS: ClassVar[dict[tuple[str, str], str]] = {
        (camera, "high"): f"{camera}.png" for camera in CAMERAS
    }
    ON_MOTION_IMAGES: ClassVar[tuple[str, ...]] = tuple(IMAGE_ARTIFACTS.values())
    STATEFUL_TOOLS: ClassVar[frozenset[str]] = LiberoDojoRobot.STATEFUL_TOOLS | {"navigate_to", "move_base"}
    RESULT_TYPES: ClassVar[tuple[type, ...]] = tuple(
        State if cls is SingleArmState else cls for cls in LiberoDojoRobot.RESULT_TYPES
    )
    # The shared dataclasses describe a fixed table and a different quaternion order.
    _RESULT_DOCS: ClassVar[dict[type, str]] = {
        ArmState: """The right arm. ``tcp_pos`` is the grasp point and ``eef_pos`` the
            wrist flange position, both in world metres. ``eef_quat`` is [x, y, z, w].
            Pitch, yaw and roll are world angles in degrees (see Robot). ``gripper``
            is the measured opening (1 open, 0 closed); joints are in radians.""",
        Move: """Outcome of ``move_to``. ``target_xyz``, ``start_xyz`` and ``final_xyz``
            refer to the grasp point. Test ``reached`` (within 0.01 m and 5 degrees);
            inspect the position and orientation errors, final angles in degrees,
            ``path``, ``blocked``, ``ik_error`` and ``note`` if short of the goal.
            ``steps_used`` counts native actions. ``truncated`` means the budget ran out.""",
        Home: """Outcome of ``home`` on the right arm. ``reached`` means every joint is
            within 0.01 rad of its starting angle. ``max_joint_error_rad`` is the largest
            remaining difference; ``steps_used`` counts native actions.""",
        ObjectPose: """Measured from a SAM3 mask and depth. A detection (``found``) can
            lack a 3D result: check ``center_xyz`` and ``note``. ``centroid`` is (row, col).
            ``center_xyz`` is the XY footprint rectangle's centre halfway from estimated
            support to visible ``top_z``. Dimensions and heights are in metres. Occlusion
            or an uncertain support can bias the measurement. ``long_axis_deg`` is from
            world +x; use ``grasp_yaw`` with pitch 90 and roll 0 to close across the short side.""",
    }

    def task(self) -> str:
        """Return the authoritative task instruction."""
        return self._current_state().task

    def state(self, step: int = -1) -> State:
        """Read arm and base state at a recorded step (-1 latest, 0 initial).

        Each motion call records a step, even if it took many native actions.
        """
        return super().state(_step(step))

    def image(self, camera: str = "cam_head", *, resolution: str = "high", step: int = -1) -> Any:
        """Read a recorded RGB image as a (256, 256, 3) numpy uint8 array.

        Resolution is ``'high'`` only. Step -1 is latest, 0 is initial.
        """
        return super().image(camera, resolution=resolution, step=step)

    def show(self, camera: str = "cam_head") -> None:
        """Attach the current camera image to this turn's feedback when you need to look."""
        super().show(camera)

    def artifact(self, name: str, *, step: int = -1) -> bytes:
        """Read recorded PNG bytes: cam_head.png, cam_nav.png or cam_right_wrist.png."""
        if name not in self.ON_MOTION_IMAGES:
            raise ValueError(f"artifact name must be one of {self.ON_MOTION_IMAGES}")
        return super().artifact(name, step=_step(step))

    def camera_meta(self, camera: str = "cam_head", *, step: int = -1) -> dict[str, Any]:
        """Calibration at a recorded step: shape, intrinsic_matrix (3 x 3),
        extrinsic_matrix (4 x 4 camera-to-world, looking down -z with +y up), has_depth.
        """
        return super().camera_meta(camera, step=_step(step))

    def segment(
        self, text_prompt: str, camera: str = "cam_head", min_score: float = 0.2
    ) -> Segment:
        """Find a SAM3 mask for one visible object described by text, e.g. 'red mug'.

        Check ``found`` and ``score``; min_score is in [0, 1]. Pass the centroid
        to ``back_project`` with the same camera and without moving first.
        """
        return super().segment(text_prompt, camera, _score(text_prompt, min_score))

    def locate(
        self, text_prompt: str, camera: str = "cam_head", min_score: float = 0.2
    ) -> ObjectPose:
        """Measure an object from the current SAM3 mask and depth, in world metres.

        Describe one object as in ``segment``. Check ``found`` and ``center_xyz``
        before planning a grasp. ``min_score`` is in [0, 1].
        """
        return super().locate(text_prompt, camera, _score(text_prompt, min_score))

    def back_project(self, row: int, col: int, camera: str = "cam_head") -> WorldPoint:
        """World surface point at a current pixel (row, col each 0..255).

        This is the first visible surface, not the object's centre. Invalid depth raises ToolError.
        """
        for index in (row, col):
            if isinstance(index, bool) or not isinstance(index, Integral) or not 0 <= index < 256:
                raise ValueError("row and col must be integers in [0, 255]")
        return super().back_project(row, col, camera)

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
        """Move the right grasp point to world [x, y, z] in metres, not the base.

        Pitch / yaw / roll are degrees; None keeps that angle. ``gripper`` is
        -1 to open, +1 to close, 0 to keep the last command (including while
        carrying). ``'line'`` follows an IK-checked straight path (waypoints up to
        2 cm or 8 degrees apart); ``'joint'`` interpolates joint angles, so the
        grasp point may curve. ``'auto'`` tries line then joint. An empty, open
        gripper can swap fingers by a half turn. A near pose within 2 cm and
        8 degrees may be used; ``reached`` measures against the requested pose.
        Check the final pose. Up to 150 native actions.
        """
        _number(gripper, "gripper")
        if isinstance(xyz, (str, bytes)):
            raise ValueError("xyz must be three world coordinates in metres")
        for name, angle in (("pitch", pitch), ("yaw", yaw), ("roll", roll)):
            if angle is not None:
                _number(angle, name)
        return super().move_to(xyz, arm, gripper, pitch, yaw, roll, path)

    def set_gripper(self, arm: str, gripper: int, opening: float | None = None) -> Gripper:
        """Command the right gripper: -1 open, +1 close. KEEP is invalid here.

        Only with OPEN, ``opening`` in (0, 1] asks for a partial or full opening.
        Up to 16 native actions. After closing, verify a grasp by checking that
        the intended object moves with the arm; ``holding`` alone is not proof.
        """
        _number(gripper, "gripper")
        if opening is not None:
            _number(opening, "opening")
        return super().set_gripper(arm, gripper, opening)

    def home(self, arm: str = "right") -> Home:
        """Return the right arm to its starting joint angles, not the base to its
        starting location. Up to 150 native actions; check ``reached``.
        """
        _check_arm(arm, self.ARMS)
        return super().home(arm)

    def navigate_to(self, xy: Sequence[float]) -> dict[str, Any]:
        """Drive the base towards world [x, y] in metres, up to 300 native actions.

        Choose a clear floor position, not an object's centre. Returns a dict:
        ``reached`` (within 0.02 m), ``base_pos`` (final world [x, y, z] in metres)
        and ``steps_used`` (native actions).
        """
        try:
            x, y = xy
        except (TypeError, ValueError) as exc:
            raise ValueError("xy must be two finite world coordinates in metres") from exc
        target = [_number(x, "x"), _number(y, "y")]
        return self._stateful("navigate_to", {"xy": target}, _base_result)

    def move_base(
        self, forward: float = 0.0, lateral: float = 0.0, turn: float = 0.0
    ) -> dict[str, Any]:
        """Apply robot-local forward, lateral and yaw velocities for 10 native actions.

        Positive commands drive forward (local +x), left (local +y) and turn
        counter-clockwise as seen from above, respectively.

        Inputs are normalised commands clipped to [-1, 1], NOT metres or degrees.
        Returns a dict: ``reached`` (all 10 actions issued, not a position test),
        ``base_pos`` (final world [x, y, z] in metres) and ``steps_used``.
        """
        kwargs = {
            "forward": _number(forward, "forward"),
            "lateral": _number(lateral, "lateral"),
            "turn": _number(turn, "turn"),
        }
        return self._stateful("move_base", kwargs, _base_result)

    def _state_from_envelope(self, envelope: dict[str, Any]) -> State:
        summary = envelope["state"]
        raw = summary["state"]
        return State(
            step=int(envelope["step"]),
            task=str(envelope.get("task_language") or summary.get("instruction") or ""),
            left=None,  # type: ignore[arg-type]
            right=ArmState(
                tcp_pos=tuple(raw["tcp_pos"]),
                pitch=float(raw["pitch"]),
                yaw=float(raw["yaw"]),
                roll=float(raw["roll"]),
                eef_pos=tuple(raw["eef_pos"]),
                eef_quat=tuple(raw["eef_quat"]),
                gripper=float(raw["gripper"]),
                joints=tuple(raw["joints"]),
            ),
            truncated=bool(envelope.get("truncated")),
            base_pos=tuple(raw["base_pos"]),
            base_quat=tuple(raw["base_quat"]),
        )


ADAPTER = RobotAdapter(
    name=RobocasaCoderRobot.NAME,
    robot_cls=RobocasaCoderRobot,
    host="pyrualean.hosts.robocasa_coder",
)

__all__ = ["ADAPTER", "ARM", "CAMERAS", "RobocasaCoderRobot", "State"]
