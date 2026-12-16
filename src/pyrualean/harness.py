# Modified for PyRUA-Skydive simulation support.
# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""The coder harness: one prompt for every embodiment PyRUA-Coder drives.

The prompt of an episode is three parts, in this order:

*   the contract (:func:`coder_contract`): one tool, ``python(code)``, a persistent session, how
    a result looks, how images are asked for, the sandbox, how the episode is scored and ended.
    It names no robot, benchmark or simulator;
*   the API reference of the ``robo`` object (:func:`pyrualean.prompt.api_reference`), rendered
    from a checked class, shown as ``Robot``. The mobile station extends the shared API
    with base motion and pose (:func:`check_coder_robot`);
*   the task card (:func:`render_card`): the instruction, how the task is judged, the embodiment
    block (:class:`Station`: the arms, their bases, joints, grippers, cameras, reach and the safety
    margins), the table top, the episode's starting facts, its budgets and its attached images.

Everything before the task card is the same text on fixed stations (``tests/test_harness.py``
pins its sha256). The mobile station uses its own cameras and native, fixed kitchen frame.

The fixed stations' world frame is canonical: x from the robot's left to its right, y away, z
square to the table top, the table top at z = 0.765, the arm bases' midpoint (one arm: its base)
at x = 0, y = -0.45.  A host whose scene does not have it translates its poses into it
(:class:`FrameShift`); :func:`render_card` refuses a station whose table top is anywhere else.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

#: The version of the coder harness's shared words (the contract and the API reference).
CODER_VERSION = 3
#: sha256 of the fixed stations' contract and API reference (``tests/test_harness.py``).
CODER_PREFIX_SHA256 = "ee0b7a488894b32e0c260b9c8b71a92af65fb327d7e32ef3d9d95cae9f8c67b6"
#: The paragraph of the API reference for a station with a single arm.
CODER_SINGLE_ARM_PARAGRAPH = (
    "\n"
    "    A station may have a single arm instead: the embodiment block names it, "
    "``robo.ARMS`` lists it alone, x = 0 is at its base, ``State`` holds None "
    "for the missing arm and only that arm's wrist camera exists.\n"
)
#: The class name the prompt shows: no robot or benchmark in it.
CODER_CLASS_NAME = "Robot"
#: The canonical world frame's table top.
CANONICAL_TABLE_Z = 0.765
#: Where the arm bases' midpoint (one arm: its base) is in the canonical frame (x, y), and how
#: far a station's may be from it.
CANONICAL_BASE_MIDPOINT_XY = (0.0, -0.45)
CANONICAL_BASE_TOL_M = 0.01


# -- the station: what the coder card says about the embodiment and the scene ----------------

#: The heights (m) and pitches (degrees) of the reach the embodiment block states.
REACH_HEIGHTS: tuple[float, ...] = (0.80, 0.90, 1.00)
REACH_PITCHES: tuple[int, ...] = (90, 60, 45)


@dataclass(frozen=True)
class Camera:
    """One camera of a station: its name (the ``camera`` argument), where it is, its picture."""

    name: str
    #: ``"fixed"``, ``"<arm> wrist"`` or the description of a mobile camera mount.
    mount: str
    rows: int
    cols: int
    #: Field of view across and up the picture, degrees (from the intrinsic matrix); None unknown.
    fov_deg: tuple[float, float] | None = None
    #: Whether a depth image comes with the colour one.
    depth: bool = True
    #: The nearest distance the depth image measures, metres, where it is known.
    depth_near_m: float | None = None
    #: A fixed camera: whether the robot's left (negative x) is on the left of its image (True:
    #: it looks from the robot's side; False: it faces the robot); None where not known.  The API
    #: reference says the head image has the robot's left on the left; a camera that faces the
    #: robot (LIBERO's agentview) says on the card that it is the other way round.
    left_on_left: bool | None = None

    def phrase(self) -> str:
        where = self.mount
        if self.mount == "fixed":
            where = "fixed, the whole table"
        elif self.mount.endswith(" wrist"):
            where = f"on the {self.mount.split()[0]} gripper"
        bits = [where]
        if self.mount == "fixed" and self.left_on_left is False:
            bits.append("facing the robot, so the robot's left (negative x) is on the image's right")
        if self.fov_deg:
            bits.append(f"{self.fov_deg[0]:.0f} x {self.fov_deg[1]:.0f} deg")
        return f"{self.name} ({', '.join(bits)})"


@dataclass(frozen=True)
class Station:
    """One embodiment and its scene in world metres: what the coder card's embodiment
    block says. A mobile station has no fixed arm base or common table top."""

    #: What the body is and who makes it, e.g. "RoboDojo's dual-arm station: two ARX-X5 arms (ARX)".
    body: str
    arms: tuple[str, ...]
    #: Revolute joints per arm.
    joints: int
    #: A native action turns a joint by at most about this much (joint-position control).
    action_step_rad: float
    #: Each fixed arm's base, [x, y, z]; for a mobile station, see the initial pose in facts.
    bases: dict[str, tuple[float, float, float]]
    table_top_z: float | None
    gripper_kind: str
    #: A gripper reading r (1.0 = fully open, 0.0 = closed on nothing) is ``grip_zero_m +
    #: grip_span_m * r`` metres between the fingers, up to ``grip_max_m``.
    grip_zero_m: float
    grip_span_m: float
    grip_max_m: float
    cameras: tuple[Camera, ...]
    #: The fingertips are kept at least this far above the table top (a pose that needs them
    #: lower is refused or stopped).
    tip_keep_m: float
    #: Furthest y the grasp point reaches straight ahead of the right arm's base, per pitch, at
    #: each of :data:`REACH_HEIGHTS` (None: nowhere): ``{"90": [y, y, y], "60": ..., "45": ...}``.
    reach: dict[str, tuple[float | None, ...]]
    #: The joints are kept at least this far above the table top (the library's table check).
    joint_keep_m: float = 0.015
    #: Who judges the episodes of this station: ``"robodojo"`` (RoboDojo's evaluator: the card
    #: gives the task's own rule, :mod:`pyrualean.robodojo_judging`), ``"sim"`` (a simulator's
    #: evaluator that checks the task after every native action: under the ``evaluator`` protocol
    #: it ends the episode the moment the task is done, :data:`CODER_SIM_JUDGED_LINE`; under
    #: ``finish`` it judges the scene when the model calls ``finish``, :data:`CODER_SIM_FINISH_LINE`;
    #: :mod:`pyrualean.episode_end`).
    judging: str | None = None
    #: The grasp point (``tcp_pos``), metres in front of the end-effector link along the pointing
    #: direction, and the fingertips likewise (None: not known).  Recorded, not shown on the card.
    tcp_offset_m: float | None = None
    tip_offset_m: float | None = None
    #: How the arms are driven, as the card says it after the joints (None: joint-position
    #: control with :attr:`action_step_rad` per native action).
    control: str | None = None

    @property
    def control_phrase(self) -> str:
        return self.control or (
            f"joint-position control, a native action turns a joint by at most about "
            f"{self.action_step_rad:g} rad"
        )

    def to_json(self) -> dict[str, Any]:
        return {
            "body": self.body,
            "arms": list(self.arms),
            "joints": int(self.joints),
            "action_step_rad": float(self.action_step_rad),
            "bases": {arm: [float(v) for v in xyz] for arm, xyz in self.bases.items()},
            "table_top_z": None if self.table_top_z is None else float(self.table_top_z),
            "gripper": {
                "kind": self.gripper_kind,
                "zero_m": float(self.grip_zero_m),
                "span_m": float(self.grip_span_m),
                "max_m": float(self.grip_max_m),
            },
            "cameras": [
                {
                    "name": c.name,
                    "mount": c.mount,
                    "rows": int(c.rows),
                    "cols": int(c.cols),
                    "fov_deg": list(c.fov_deg) if c.fov_deg else None,
                    "depth": bool(c.depth),
                    "depth_near_m": c.depth_near_m,
                    "left_on_left": c.left_on_left,
                }
                for c in self.cameras
            ],
            "tip_keep_m": float(self.tip_keep_m),
            "joint_keep_m": float(self.joint_keep_m),
            "judging": self.judging,
            "tcp_offset_m": None if self.tcp_offset_m is None else float(self.tcp_offset_m),
            "tip_offset_m": None if self.tip_offset_m is None else float(self.tip_offset_m),
            "control": self.control,
            "reach": {
                "heights_m": list(REACH_HEIGHTS) if self.table_top_z is not None else [],
                "y_m": {pitch: list(ys) for pitch, ys in self.reach.items()},
            },
        }

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> Station:
        gripper = data["gripper"]
        return cls(
            body=str(data["body"]),
            arms=tuple(data["arms"]),
            joints=int(data["joints"]),
            action_step_rad=float(data["action_step_rad"]),
            bases={arm: tuple(float(v) for v in xyz) for arm, xyz in data["bases"].items()},  # type: ignore[misc]
            table_top_z=None if data["table_top_z"] is None else float(data["table_top_z"]),
            gripper_kind=str(gripper["kind"]),
            grip_zero_m=float(gripper["zero_m"]),
            grip_span_m=float(gripper["span_m"]),
            grip_max_m=float(gripper["max_m"]),
            cameras=tuple(
                Camera(
                    str(c["name"]),
                    str(c["mount"]),
                    int(c["rows"]),
                    int(c["cols"]),
                    tuple(float(v) for v in c["fov_deg"]) if c.get("fov_deg") else None,  # type: ignore[arg-type]
                    bool(c.get("depth", True)),
                    None if c.get("depth_near_m") is None else float(c["depth_near_m"]),
                    None if c.get("left_on_left") is None else bool(c["left_on_left"]),
                )
                for c in data["cameras"]
            ),
            tip_keep_m=float(data["tip_keep_m"]),
            joint_keep_m=float(data.get("joint_keep_m", 0.015)),
            judging=data.get("judging"),
            tcp_offset_m=None if data.get("tcp_offset_m") is None else float(data["tcp_offset_m"]),
            tip_offset_m=None if data.get("tip_offset_m") is None else float(data["tip_offset_m"]),
            control=data.get("control"),
            reach={
                str(pitch): tuple(None if y is None else float(y) for y in ys)
                for pitch, ys in data["reach"]["y_m"].items()
            },
        )


#: The cameras of the coder API: a fixed one that sees the whole table, and one on each arm's
#: gripper, ``cam_<arm>_wrist`` (a robot with one arm, ``"right"``, has ``cam_right_wrist``).
HEAD_CAMERA = "cam_head"


def wrist_camera(arm: str) -> str:
    return f"cam_{arm}_wrist"


def _camera_mount(name: str) -> str:
    for arm in ("left", "right"):
        if name == wrist_camera(arm):
            return f"{arm} wrist"
    return "fixed"


def left_on_left(extrinsic: Any) -> bool | None:
    """Whether a camera with this pose (4 x 4 camera-to-world, looking down its own -z with +y
    up, so +x is the image's right) shows the robot's left (world -x) on the left of its image;
    None when it looks along x (within 30 degrees) or the pose is not known."""

    try:
        right_x = float(extrinsic[0][0])
    except (TypeError, ValueError, IndexError):
        return None
    if abs(right_x) < 0.5:
        return None
    return right_x > 0


def field_of_view(intrinsic: Any, rows: int, cols: int) -> tuple[float, float] | None:
    """Degrees across and up a picture of ``cols`` x ``rows`` pixels, from its 3 x 3 intrinsics."""

    try:
        fx, fy = float(intrinsic[0][0]), float(intrinsic[1][1])
    except (TypeError, ValueError, IndexError):
        return None
    if fx <= 0 or fy <= 0:
        return None
    return (
        round(math.degrees(2 * math.atan(cols / 2 / fx)), 1),
        round(math.degrees(2 * math.atan(rows / 2 / fy)), 1),
    )


#: RoboDojo's ARX-X5 station, as its kinematics and tools give it (``tests/test_harness.py`` checks
#: the literal against them).  Fully open is the reading's formula at 1.0 (fitted on 3 to 8 cm);
#: the fields of view are those of the cameras' intrinsics (head fx 288.1, wrists 397.0 at 640 px);
#: the reach was computed by :func:`compute_reach` from the starting joints (all 0).
ROBODOJO_ARX_X5 = Station(
    body="RoboDojo's dual-arm station: two ARX-X5 arms (ARX) at a table",
    arms=("left", "right"),
    joints=6,
    action_step_rad=0.2,
    bases={"left": (-0.30, -0.45, 0.765), "right": (0.30, -0.45, 0.765)},
    table_top_z=0.765,
    gripper_kind="parallel two-finger",
    grip_zero_m=0.0023,
    grip_span_m=0.1091,
    grip_max_m=0.0023 + 0.1091,
    cameras=(
        Camera("cam_head", "fixed", 480, 640, (96.0, 79.6), True, None, True),
        Camera("cam_left_wrist", "left wrist", 480, 640, (77.7, 62.3), True, None),
        Camera("cam_right_wrist", "right wrist", 480, 640, (77.7, 62.3), True, None),
    ),
    tip_keep_m=0.002,
    reach={"90": (0.06, -0.01, None), "60": (0.19, 0.15, 0.07), "45": (0.24, 0.21, 0.16)},
    joint_keep_m=0.015,
    judging="robodojo",
    tcp_offset_m=0.145,
    tip_offset_m=0.158,
)

#: A mobile station has no canonical table or fixed arm base. Its initial pose is episode-specific.
_PANDA_OMRON = Station(
    body="RoboCasa365 PandaOmron: one Franka Panda arm on a mobile Omron base",
    arms=("right",),
    joints=7,
    action_step_rad=0.0,
    control="operational-space control of the grasp point",
    bases={},
    table_top_z=None,
    gripper_kind="parallel two-finger",
    grip_zero_m=0.001,
    grip_span_m=0.076,
    grip_max_m=0.077,
    cameras=(
        Camera("cam_head", "on the mobile robot, looking over the arm", 256, 256),
        Camera("cam_nav", "on the base, looking forward and down", 256, 256),
        Camera("cam_right_wrist", "right wrist", 256, 256),
    ),
    tip_keep_m=0.0,
    joint_keep_m=0.0,
    reach={},
    judging="sim",
)

#: The station a card without one describes, by the card's robot.
DEFAULT_STATIONS: dict[str, Station] = {
    "robodojo": ROBODOJO_ARX_X5,
    "robodojo_xpl": ROBODOJO_ARX_X5,
    "robocasa_coder": _PANDA_OMRON,
}


def _default_kinematics() -> Any:
    from .hosts import robodojo_kinematics

    return robodojo_kinematics


def _kinematics_key(start_q: Any, kinematics: Any = None) -> str:
    """What the reach depends on: the chain, limits, bases, table and the arm's starting joints."""

    import hashlib
    import json

    kin = kinematics or _default_kinematics()

    def r(x: Any) -> Any:
        import numpy as np

        return np.round(np.asarray(x, dtype=float), 5).tolist()

    data = {
        "origins": [r(o) for o in kin._ORIGINS],
        "axes": [r(a) for a in kin._AXES],
        "bases": {arm: [r(kin.BASES[arm][0]), round(float(kin.BASES[arm][1]), 5)] for arm in kin.ARMS},
        "limits": r(kin.JOINT_LIMITS),
        "table": [float(kin.TABLE_Z), r(kin.TABLE_X), r(kin.TABLE_Y), float(kin.TIP_OFFSET)],
        "start": r(start_q),
    }
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:16]


_REACH_CACHE: dict[str, dict[str, tuple[float | None, ...]]] = {}


def compute_reach(
    start_q: Any, arm: str = "right", kinematics: Any = None
) -> dict[str, tuple[float | None, ...]]:
    """Furthest y the grasp point reaches straight ahead of ``arm``'s base (x of the base), for each
    pitch of :data:`REACH_PITCHES` at each height of :data:`REACH_HEIGHTS`, from ``kinematics``
    (a kinematics module of :mod:`pyrualean.hosts`, as configured in this process; RoboDojo's by
    default): the pose counts when ``move_to``'s solver finds it from the starting joints and the
    arm clears the table.  Searched from y = 0.60 down in 5 cm steps, then to 1 cm; cached by the
    kinematics it was computed for."""

    import numpy as np

    kin = kinematics or _default_kinematics()
    key = _kinematics_key(start_q, kin) + arm
    if key in _REACH_CACHE:
        return _REACH_CACHE[key]
    q0 = [float(v) for v in start_q]
    x = float(kin.BASES[arm][0][0])

    def reachable(y: float, z: float, pitch: float) -> bool:
        target = np.eye(4)
        target[:3, :3] = kin.orientation(pitch, 0.0, 0.0)
        target[:3, 3] = (x, y, z)
        res = kin.best_solution(arm, target, q0, extra_seeds=[q0])
        return bool(res.ok and not res.collides)

    out: dict[str, tuple[float | None, ...]] = {}
    for pitch in REACH_PITCHES:
        row: list[float | None] = []
        for z in REACH_HEIGHTS:
            y, found = 0.60, None
            while y >= -0.30 - 1e-9:
                if reachable(y, z, pitch):
                    found = y
                    break
                y = round(y - 0.05, 4)
            if found is not None:
                lo, hi = found, min(0.60, round(found + 0.05, 4))
                while hi - lo > 0.01 + 1e-9:
                    mid = round((lo + hi) / 2, 4)
                    lo, hi = (mid, hi) if reachable(mid, z, pitch) else (lo, mid)
                found = round(lo, 2)
            row.append(found)
        out[str(pitch)] = tuple(row)
    _REACH_CACHE[key] = out
    return out


#: The key of RoboDojo's own kinematics with the arms at their start (all joints 0): its reach is
#: the literal's, so a simulated episode needs no IK search (``tests/test_harness.py`` checks it).
ARX_X5_KINEMATICS_KEY = "8d9d8b5de89076da"
#: RoboDojo's cameras (the depth robot's), and their size where a summary does not give one.
ROBODOJO_CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")


def station_from_modules(
    cameras: dict[str, Any] | None = None,
    start_q: dict[str, Any] | None = None,
    *,
    kinematics: Any = None,
    tools: Any = None,
    camera_names: tuple[str, ...] | None = None,
) -> Station:
    """The station a kinematics module and a tools module of this process are set to.

    The modules (``kinematics``, ``tools``; RoboDojo's ``hosts/robodojo_kinematics`` and
    ``hosts/robodojo_tools`` by default) hold one station per process, in the canonical frame:
    RoboDojo's ARX-X5 unless a host installed another (the LIBERO, RoboTwin and RoboLab hosts
    translate their scenes into the canonical frame and configure their own modules).  What is read: ``ARMS`` (one arm
    or two), ``JOINT_LIMITS``, ``BASES``, ``TABLE_Z``, ``TCP_OFFSET``, ``TIP_OFFSET``, and where
    they are set ``BODY``, ``ACTION_STEP_RAD``, ``CONTROL``, ``TIP_KEEP_M``, ``JOINT_KEEP_M`` and
    ``JUDGING`` of the kinematics; ``GRIP_ZERO_M``, ``GRIP_SPAN_M``, ``GRIP_MAX_M``,
    ``GRIPPER_KIND`` and ``DEPTH_NEAR_M`` of the tools.

    ``cameras`` is a recorded step's camera summary (``{name: {"shape", "intrinsic_matrix",
    "has_depth"}}``); ``camera_names`` the cameras, in order (default: RoboDojo's three; a
    camera without a summary is RoboDojo's 480 x 640 with depth); ``start_q``
    the arms' starting joints (the reach is computed from them, for the right arm when there is
    one; RoboDojo's all-zero start reuses the literal's reach).
    """

    kin = kinematics or _default_kinematics()
    if tools is None:
        from .hosts import robodojo_tools as tools
    arms = tuple(kin.ARMS)
    if not 1 <= len(arms) <= 2 or any(arm not in ("left", "right") for arm in arms):
        raise ValueError(f"a coder station has one or two arms named 'left' / 'right', not {arms}")
    zero = float(tools.GRIP_ZERO_M)
    span = float(tools.GRIP_SPAN_M)
    widest = float(getattr(tools, "GRIP_MAX_M", None) or zero + span)
    near = dict(getattr(tools, "DEPTH_NEAR_M", None) or {})
    names = tuple(camera_names or ROBODOJO_CAMERAS)
    out_cameras = []
    for name in names:
        summary = (cameras or {}).get(name) or {}
        shape = summary.get("shape") or [480, 640, 3]
        rows, cols = int(shape[0]), int(shape[1])
        mount = _camera_mount(name)
        side = left_on_left(summary.get("extrinsic_matrix")) if mount == "fixed" else None
        if side is None and mount == "fixed" and kin is _default_kinematics() and name == HEAD_CAMERA:
            side = True  # RoboDojo's head camera looks over the arms (robodojo_sight.head_view)
        out_cameras.append(
            Camera(
                name,
                mount,
                rows,
                cols,
                field_of_view(summary.get("intrinsic_matrix"), rows, cols),
                bool(summary.get("has_depth", True)),
                near.get(name),
                side,
            )
        )
    reach_arm = "right" if "right" in arms else arms[0]
    q0 = list((start_q or {}).get(reach_arm) or [0.0] * len(kin.JOINT_LIMITS))
    if kin is _default_kinematics() and _kinematics_key(q0, kin) == ARX_X5_KINEMATICS_KEY:
        reach = dict(ROBODOJO_ARX_X5.reach)
    else:
        reach = compute_reach(q0, reach_arm, kin)
    return Station(
        body=str(getattr(kin, "BODY", ROBODOJO_ARX_X5.body)),
        arms=arms,
        joints=len(kin.JOINT_LIMITS),
        action_step_rad=float(getattr(kin, "ACTION_STEP_RAD", 0.2)),
        bases={arm: tuple(float(v) for v in kin.BASES[arm][0]) for arm in arms},  # type: ignore[misc]
        table_top_z=float(kin.TABLE_Z),
        gripper_kind=str(getattr(tools, "GRIPPER_KIND", "parallel two-finger")),
        grip_zero_m=zero,
        grip_span_m=span,
        grip_max_m=widest,
        cameras=tuple(out_cameras),
        tip_keep_m=float(getattr(kin, "TIP_KEEP_M", 0.002)),
        reach=reach,
        joint_keep_m=float(getattr(kin, "JOINT_KEEP_M", 0.015)),
        judging=getattr(kin, "JUDGING", None),
        tcp_offset_m=float(kin.TCP_OFFSET),
        tip_offset_m=float(kin.TIP_OFFSET),
        control=getattr(kin, "CONTROL", None),
    )


def station_of(card: Any) -> Station:
    """The station of a task card: its own, else the default of its robot."""

    data = getattr(card, "station", None)
    if data:
        return Station.from_json(data)
    robot = getattr(card, "robot", "")
    if robot in DEFAULT_STATIONS:
        return DEFAULT_STATIONS[robot]
    raise ValueError(
        f"the coder harness needs the station's numbers: card of robot {robot!r} has no "
        "`station` and there is no default for it"
    )


# -- the task card ---------------------------------------------------------------------------


def _xyz(values: Any) -> str:
    return "[" + ", ".join(f"{float(v):.3f}" for v in values) + "]"


def _width(value: float) -> str:
    return f"{value:.3f}"


def _y(value: float | None) -> str:
    return "nowhere" if value is None else f"{value:.2f}"


#: Facts of a host's card that the coder card says in its own words (the budgets line).
_CARD_FACTS_REPLACED = frozenset({"native action budget"})


def embodiment_lines(station: Station) -> list[str]:
    """The embodiment block: what body the program controls and its facts (a few hundred tokens).

    Two arms read as "arms: 'left' and 'right', N revolute joints each", their bases, grippers
    and the reach "straight ahead of an arm's base"; one arm as "arm: 'right', N revolute
    joints", its base, its gripper and the reach "straight ahead of the arm's base"."""

    arms = station.arms
    one = len(arms) == 1
    names = " and ".join(f"{arm!r}" for arm in arms)
    lines = [f"- embodiment: {station.body}"]
    if one:
        lines.append(f"  - arm: {names}, {station.joints} revolute joints; {station.control_phrase}")
    else:
        lines.append(
            f"  - arms: {names}, {station.joints} revolute joints each; {station.control_phrase}"
        )
    if station.table_top_z is None:
        lines.append(
            "  - mobile base: native world frame in metres, z up; no single work surface. "
            "The base pose changes with navigation; the world axes do not."
        )
    elif one:
        (arm,) = arms
        base = station.bases[arm]
        lines.append(
            f"  - base (m): {arm} {_xyz(base)}; above the table top: "
            f"{base[2] - station.table_top_z:.3f}"
        )
    else:
        xs = [station.bases[arm] for arm in arms]
        above = ", ".join(f"{arm} {station.bases[arm][2] - station.table_top_z:.3f}" for arm in arms)
        spacing = math.dist(xs[0][:2], xs[-1][:2])
        lines.append(
            "  - bases (m): "
            + ", ".join(f"{arm} {_xyz(station.bases[arm])}" for arm in arms)
            + f"; above the table top: {above}; {spacing:.3f} apart"
        )
    lines.append(
        f"  - {'gripper' if one else 'grippers'}: {station.gripper_kind}; a reading r (1 = fully "
        f"open, 0 = closed on nothing) is {_width(station.grip_zero_m)} + "
        f"{_width(station.grip_span_m)} x r m between the fingers; fully open "
        f"{_width(station.grip_max_m)} m"
    )
    sizes = {(c.rows, c.cols) for c in station.cameras}
    depths = {(c.depth, c.depth_near_m) for c in station.cameras}
    cams = "; ".join(c.phrase() for c in station.cameras)
    if len(sizes) == 1:
        rows, cols = next(iter(sizes))
        cams += f"; each {rows} rows x {cols} cols" if len(station.cameras) > 1 else f"; {rows} rows x {cols} cols"
    else:
        cams = "; ".join(f"{c.phrase()} {c.rows} rows x {c.cols} cols" for c in station.cameras)
    if len(depths) == 1:
        depth, near = next(iter(depths))
        cams += ", with depth" if depth else ", colour only"
        if depth and near:
            cams += f" (from {near:.2f} m)"
    else:
        cams += "; depth: " + ", ".join(
            f"{c.name} {'yes' if c.depth else 'no'}" + (f" from {c.depth_near_m:.2f} m" if c.depth_near_m else "")
            for c in station.cameras
        )
    lines.append(f"  - cameras: {cams}")
    if station.table_top_z is None:
        return lines
    heights = " / ".join(f"{z:.2f}" for z in REACH_HEIGHTS)
    parts = []
    for pitch in REACH_PITCHES:
        ys = station.reach.get(str(pitch)) or ()
        label = "pointing straight down" if pitch == 90 else f"at pitch {pitch}"
        parts.append(f"{label}: " + " / ".join(_y(y) for y in ys))
    whose = "the arm's base" if one else "an arm's base"
    lines.append(
        f"  - reach: the furthest y of the grasp point straight ahead of {whose}, at z = {heights}: "
        + "; ".join(parts)
    )
    lines.append(
        f"  - safety: over the table, the fingertips stay at least {station.tip_keep_m:.3f} m and the "
        f"joints at least {station.joint_keep_m:.3f} m above its top; a pose that would take them "
        "lower is refused"
    )
    return lines


#: The ``done when`` line of a simulated station whose evaluator checks the task after every native
#: action (``judging="sim"``: LIBERO, RoboTwin, RoboLab) under the ``evaluator`` protocol
#: (:mod:`pyrualean.episode_end`): the evaluator ends a solved episode at once.
CODER_SIM_JUDGED_LINE = (
    "- done when: the scene is as the instruction wants it; the evaluator checks the scene after every "
    "native action and ends the episode the moment it is, so an episode still running is not solved, and "
    "`finish` would end it unsolved: keep checking and correcting, and call `finish` only when you see no "
    "way left to get closer"
)
#: What a judged station's ``done when`` line says after the task's condition under the ``finish``
#: protocol (the protocol PyRUA-Coder was trained and evaluated with): the episode is judged when the
#: model calls ``finish``.  That only ``finish(status="success")`` counts is the contract's.
CODER_FINISH_JUDGED = (
    "the evaluator judges the scene when you call `finish`, so end the episode with `finish` once the "
    "scene shows it"
)
#: The ``done when`` line of a simulated station (``judging="sim"``) under the ``finish`` protocol.
CODER_SIM_FINISH_LINE = f"- done when: the scene is as the instruction wants it; {CODER_FINISH_JUDGED}"
#: The version of the card's rules (``result.json`` ``host.coder_card_version``) under ``finish``:
#: the ``done when`` lines above, RoboDojo's per-task rules (:mod:`pyrualean.robodojo_judging`), and
#: the RoboTwin and RoboLab tasks whose check needs more than the generic line
#: (:mod:`pyrualean.robotwin_judging`, :mod:`pyrualean.robolab_judging`).
CODER_CARD_VERSION = 6
#: The card version an ``evaluator`` episode renders (the evaluator ends a solved episode).
CODER_EVALUATOR_CARD_VERSION = 3
#: Who judges a coder station (:attr:`Station.judging`).
JUDGINGS: tuple[str, ...] = ("robodojo", "sim")


def coder_card_version(episode_end: str = "finish") -> int:
    """The card version a coder episode under protocol ``episode_end`` renders."""

    return CODER_CARD_VERSION if episode_end == "finish" else CODER_EVALUATOR_CARD_VERSION


def judging_lines(
    judging: str,
    task: str,
    episode_end: str = "finish",
    *,
    robot: str | None = None,
    frame: Any = None,
    facts: Any = None,
) -> list[str]:
    """The judging lines of a coder card, right below the instruction.

    ``judging="sim"``: one generic line (:data:`CODER_SIM_FINISH_LINE` under ``finish``,
    :data:`CODER_SIM_JUDGED_LINE` under ``evaluator``), except under ``finish`` for a RoboTwin or
    RoboLab task whose check needs more (``robot`` and ``task``), which has its own line with this
    episode's heights from ``frame`` and what the client reported (``facts``, the card's
    ``task_facts``).  ``judging="robodojo"``: the task's own rules
    (:func:`pyrualean.robodojo_judging.card_lines`).
    """

    from .episode_end import check_episode_end

    check_episode_end(episode_end)
    if judging == "sim":
        if episode_end != "finish":
            return [CODER_SIM_JUDGED_LINE]
        from . import robolab_judging, robotwin_judging

        if robotwin_judging.is_robotwin(robot) and (
            str(task) in robotwin_judging.TASKS or str(task) in robotwin_judging.LATCHED
        ):
            return [robotwin_judging.done_line(str(task), frame, facts)]
        if robolab_judging.is_robolab(robot) and str(task) in robolab_judging.PICK_TASKS:
            return [robolab_judging.done_line(str(task))]
        return [CODER_SIM_FINISH_LINE]
    from .robodojo_judging import card_lines

    return card_lines(judging, task, episode_end=episode_end)


def render_card(
    card: Any,
    station: Station | None = None,
    *,
    max_calls: int | None,
    episode_end: str = "finish",
) -> str:
    """The coder task card: the instruction, how the task is judged (:func:`judging_lines`), the
    embodiment block, the table, the episode's start, its budgets and its attached images.

    ``max_calls`` is the episode's ``python``-call budget (None: no call budget).  The wall clock
    is a ceiling that depends on how fast the model is served, and the card does not state it.
    ``episode_end`` is the episode's protocol (:mod:`pyrualean.episode_end`); the host must run the
    episode under the same protocol (``play_episode`` passes one value to both).
    """

    station = station or station_of(card)
    if getattr(card, "robot", None) == "robocasa_coder":
        if (station.table_top_z is not None or station.arms != _PANDA_OMRON.arms
                or tuple(c.name for c in station.cameras) != tuple(c.name for c in _PANDA_OMRON.cameras)):
            raise ValueError("robocasa_coder requires the mobile PandaOmron station in its native frame")
    else:
        if station.table_top_z is None or not math.isclose(station.table_top_z, CANONICAL_TABLE_Z, abs_tol=1e-6):
            raise ValueError(
                f"the coder harness's world frame has the table top at z = {CANONICAL_TABLE_Z}; this "
                f"station's is at {station.table_top_z}: translate the scene's poses into the frame"
            )
        middle = [sum(station.bases[arm][i] for arm in station.arms) / len(station.arms) for i in (0, 1)]
        if math.dist(middle, CANONICAL_BASE_MIDPOINT_XY) > CANONICAL_BASE_TOL_M:
            raise ValueError(
                f"the coder harness's world frame has the arm bases' midpoint at x, y = "
                f"{CANONICAL_BASE_MIDPOINT_XY}; this station's is at ({middle[0]:.3f}, {middle[1]:.3f}): "
                "translate the scene's poses into the frame"
            )
    if station.judging not in JUDGINGS:
        raise ValueError(f"unknown judging {station.judging!r}; known: {JUDGINGS}")
    judged = judging_lines(
        station.judging,
        getattr(card, "task", ""),
        episode_end,
        robot=getattr(card, "robot", None),
        frame=getattr(card, "frame", None),
        facts=getattr(card, "task_facts", None),
    )
    lines = [
        "# Task card",
        f"- task instruction (authoritative): {card.task_language!r}",
        *judged,
        *embodiment_lines(station),
    ]
    if station.table_top_z is not None:
        lines.append(f"- table top: z = {station.table_top_z:.3f} m")
    for key, value in (getattr(card, "facts", None) or {}).items():
        if key not in _CARD_FACTS_REPLACED:
            lines.append(f"- {key}: {value}")
    budgets = [f"{int(card.max_env_steps)} native actions (a motion call spends one or more)"]
    if max_calls:
        budgets.append(f"{int(max_calls)} `python` calls")
    lines.append("- budgets: " + ", ".join(budgets))
    images = getattr(card, "images", None) or {}
    if images:
        listed = ", ".join(f"{k} ({Path(v).name})" for k, v in images.items())
        cameras = ", ".join(f"`robo.image({k!r})`" for k in images)
        lines.append(
            f"- attached images: {listed}. They are step 0 of your run, exactly what {cameras} "
            "return before any motion."
        )
    return "\n".join(lines)


# -- the contract ----------------------------------------------------------------------------

CODER_CELLS_CONTRACT = """\
# How you control the robot

You control the robot that the task card's embodiment block describes, through ONE tool, `python(code)`.  Each call executes your code in a persistent Python session (like a notebook): `robo` (a `{cls}` bound to the live robot{svc}), `np`, `math`, `time`, `log(value)` and `display(image)` are predefined, and every variable, function or import you create stays available in later calls: helpers you define once can be called directly in any later call, without re-defining or re-importing them.
{feedback_note}
{image_note}
The session is sandboxed: you may import `numpy`, `math`, `time`, `json`, `re`, `PIL` and other pure-computation modules, but not `os`, `sys`, `subprocess`, `pathlib` or networking, and `open` only works inside your workspace; code that reaches for Python internals (`__globals__`, `__subclasses__`, ...) is refused.

# How the episode is scored

- Success is judged from the final scene, after the episode has ended.  Nothing reports it while you work: no result carries a task-success flag, so judge progress from the images and the robot state.
{ending_note}
- End every episode with `finish`: once the scene shows that the instruction is satisfied, call `finish(status="success", ...)` in a reply of its own; if you cannot make progress, call `finish` with `failure` or `stuck`.

Your working directory is a scratch workspace: you may keep notes or helper files there.  Do not read files outside it; every action goes through `python`.
"""

#: What a ``python`` call returns: the code's own output, the call's ``cell`` number and run time,
#: the names of the attached images and why the episode ended during the call, if it did.
CODER_FEEDBACK_NOTE = (
    "The tool returns what your code produced - stdout, stderr, the exception if any and the "
    "value of a trailing expression - with the call's number (`cell`) and run time in seconds "
    "(`elapsed_s`); `images` names the pictures attached to the result and `episode_finished` "
    "gives the reason when the episode ended during the call.  Nothing about the robot is "
    "added: print what you want to know (for example `print(robo.state())` or the result of a "
    "motion call)."
)
#: How images reach the model: only when the code asks for them (``robo.show``, ``display``).
CODER_IMAGE_NOTE = (
    "Images are NOT attached automatically: call `robo.show('cam_head')`, "
    "`robo.show('cam_left_wrist')` or `robo.show('cam_right_wrist')` to see a current camera "
    "view, or `display(image)` to show any image array you built (a crop, an overlay, a picture "
    "you kept in memory), when you need to look before writing the next turn.  Prefer cells that "
    "carry out several steps with in-code checks (segment, back_project, gripper opening, "
    "Move.reached) and look only when a decision depends on the picture."
)
#: How an episode ends when a budget runs out.
CODER_ENDING_NOTE = (
    "- The episode ends when a budget of the task card runs out (native actions or "
    "`python` calls); the scene is judged as it is then.  Every call counts, including "
    "calls that only look, print or display: make every call do purposeful work and "
    "verify results in code."
)
#: The service ``robo`` is bound to, as the contract names it.
CODER_SERVICES = ", a SAM3 segmentation service"


def _is_robocasa(robot_cls: type | None) -> bool:
    if getattr(robot_cls, "NAME", None) != "robocasa_coder":
        return False
    from .robocasa_coder import RobocasaCoderRobot

    return robot_cls is RobocasaCoderRobot


def coder_contract(robot_cls: type | None = None) -> str:
    """The coder contract: the ``python`` tool, its results, how images are asked for, the sandbox,
    how the episode is scored and ended."""

    return CODER_CELLS_CONTRACT.format(
        cls=CODER_CLASS_NAME,
        svc=CODER_SERVICES,
        feedback_note=CODER_FEEDBACK_NOTE,
        image_note=(
            CODER_IMAGE_NOTE.replace("cam_left_wrist", "cam_nav") if _is_robocasa(robot_cls) else CODER_IMAGE_NOTE
        ),
        ending_note=CODER_ENDING_NOTE,
    )


# -- the robots the coder harness drives -----------------------------------------------------

#: The names an arm may have, in the order ``robo.ARMS`` lists them.
ARM_NAMES: tuple[str, ...] = ("left", "right")
#: Result fields that would tell a program whether the task is solved: no coder result has one.
SUCCESS_FIELDS = frozenset({"success", "terminated", "done", "eval_success", "solved"})


def coder_reference_class() -> type:
    """The class the coder API reference is rendered from: RoboDojo's depth robot."""

    from .robodojo_xpl import RobodojoOfficialRobot

    return RobodojoOfficialRobot


def coder_robot_class(robot_cls: type) -> type:
    """The class a program drives ``robot_cls``'s robot through: its ``CODER_CLASS`` (a subclass
    presenting the coder API), else the class itself."""

    return getattr(robot_cls, "CODER_CLASS", None) or robot_cls


def _coder_api(robot_cls: type) -> dict[str, Any]:
    """What a program can see of a robot class: its members' signatures, its result types' fields,
    its constants, how an episode can end, its cameras."""

    import inspect
    from dataclasses import fields, is_dataclass

    from .prompt import _annotation, _format_parameters, _public_members, constants_of

    members: dict[str, tuple[str, str, str]] = {}
    for name, member in _public_members(robot_cls).items():
        fn = member.fget if isinstance(member, property) else member
        sig = inspect.signature(fn)
        members[name] = (
            "property" if isinstance(member, property) else "method",
            ", ".join(_format_parameters(sig)),
            _annotation(sig.return_annotation),
        )
    types = {
        cls.__name__: tuple((f.name, _annotation(f.type)) for f in fields(cls))
        for cls in getattr(robot_cls, "RESULT_TYPES", ())
        if is_dataclass(cls)
    }
    return {
        "members": members,
        "types": types,
        "constants": constants_of(robot_cls),
        "done_absent": "done" in getattr(robot_cls, "ABSENT_MEMBERS", ()),
        "cameras": tuple(getattr(robot_cls, "CAMERAS", ())),
    }


def coder_api_mismatches(robot_cls: type) -> list[str]:
    """How ``robot_cls`` differs from the coder API (empty: it is the coder API).

    The fixed-station API is RoboDojo's depth robot's (:func:`coder_reference_class`): the same
    public members with the same arguments, defaults and return types; the same result types
    with the same fields; the same constants, except ``ARMS``, which names the
    robot's own arms (one or two of ``"left"``, ``"right"``, in that order); no ``done`` (no result
    says whether the task is solved); and the cameras ``cam_head`` and ``cam_<arm>_wrist`` of each
    of its arms. Only RoboCasa may have the exact mobile extension below.
    """

    want = _coder_api(coder_reference_class())
    mobile = _is_robocasa(robot_cls)
    if mobile:
        # Derive the common surface from the reference, never compare a class to itself.
        want["members"].update({
            "task": ("method", "", "str"),
            "home": ("method", "arm: str = 'right'", "Home"),
            "navigate_to": ("method", "xy: Sequence[float]", "dict[str, Any]"),
            "move_base": (
                "method", "forward: float = 0.0, lateral: float = 0.0, turn: float = 0.0", "dict[str, Any]"
            ),
        })
        want["types"]["State"] += (
            ("base_pos", "tuple[float, float, float]"),
            ("base_quat", "tuple[float, float, float, float]"),
        )
    got = _coder_api(robot_cls)
    out: list[str] = []
    for name in sorted(set(want["members"]) - set(got["members"])):
        out.append(f"member {name!r} is missing")
    for name in sorted(set(got["members"]) - set(want["members"])):
        out.append(f"member {name!r} is not in the coder API")
    for name in sorted(set(want["members"]) & set(got["members"])):
        if want["members"][name] != got["members"][name]:
            kind, params, ret = got["members"][name]
            w_kind, w_params, w_ret = want["members"][name]
            out.append(
                f"{name}: {kind} ({params}) -> {ret or 'None'}, the coder API's is "
                f"{w_kind} ({w_params}) -> {w_ret or 'None'}"
            )
    for name in sorted(set(want["types"]) ^ set(got["types"])):
        side = "missing" if name in want["types"] else "not in the coder API"
        out.append(f"result type {name!r} is {side}")
    for name in sorted(set(want["types"]) & set(got["types"])):
        if want["types"][name] != got["types"][name]:
            out.append(f"result type {name}: fields {got['types'][name]} differ from {want['types'][name]}")
        flags = SUCCESS_FIELDS & {field for field, _ in got["types"][name]}
        if flags:
            out.append(f"result type {name} carries a task-success field: {sorted(flags)}")
    arms = got["constants"].get("ARMS")
    if not arms or not isinstance(arms, tuple) or tuple(a for a in ARM_NAMES if a in arms) != arms:
        out.append(f"ARMS must name one or two of {ARM_NAMES}, in that order; it is {arms!r}")
    w_const = {k: v for k, v in want["constants"].items() if k != "ARMS"}
    g_const = {k: v for k, v in got["constants"].items() if k != "ARMS"}
    if w_const != g_const:
        out.append(f"constants {g_const} differ from the coder API's {w_const}")
    if not got["done_absent"]:
        out.append("`done` is a member: no coder result says whether the task is solved")
    if mobile:
        if arms != _PANDA_OMRON.arms:
            out.append("robocasa_coder ARMS must be ('right',)")
        expected = tuple(c.name for c in _PANDA_OMRON.cameras)
        if got["cameras"] != expected:
            out.append(f"cameras {got['cameras']} are not {expected}")
    elif isinstance(arms, tuple) and arms:
        cameras = {HEAD_CAMERA, *(wrist_camera(arm) for arm in arms)}
        if set(got["cameras"]) != cameras:
            out.append(f"cameras {got['cameras']} are not {sorted(cameras)} (the head and a wrist per arm)")
    return out


def check_coder_robot(robot_cls: type) -> type:
    """Refuse a robot the coder harness is not defined for; return the class a program drives the
    robot through (:func:`coder_robot_class`)."""

    driven = coder_robot_class(robot_cls)
    mismatches = coder_api_mismatches(driven)
    if mismatches:
        raise ValueError(
            f"the coder harness drives a robot through one API; {driven.__name__} "
            "differs: " + "; ".join(mismatches[:6]) + (" ..." if len(mismatches) > 6 else "")
        )
    return driven


# -- the canonical frame ---------------------------------------------------------------------


@dataclass(frozen=True)
class FrameShift:
    """How a scene's own world frame maps to the canonical one: turn about the vertical by
    ``yaw_deg`` (counter-clockwise seen from above), then move by ``offset`` (metres).

    A host whose scene is not in the canonical frame applies one shift to everything it reads
    (the arm bases of its kinematics, so every forward-kinematics pose; its cameras' poses, so
    its world maps and every point measured in them) and solves every target it is given in the
    shifted kinematics: positions, camera extrinsics, world maps, object poses and motion
    targets then all live in the canonical frame together.  :func:`canonical_shift` computes it
    from the scene's table top and arm bases."""

    offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
    yaw_deg: float = 0.0

    @property
    def is_identity(self) -> bool:
        return all(abs(v) < 1e-12 for v in self.offset) and abs(self.yaw_deg) < 1e-12

    def rotation(self) -> list[list[float]]:
        """The 3 x 3 turn about z, rows."""

        c, s = math.cos(math.radians(self.yaw_deg)), math.sin(math.radians(self.yaw_deg))
        return [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]

    def point(self, xyz: Any) -> tuple[float, float, float]:
        """A point [x, y, z] of the scene's frame in the canonical one."""

        r = self.rotation()
        x, y, z = (float(v) for v in xyz)
        return (
            r[0][0] * x + r[0][1] * y + self.offset[0],
            r[1][0] * x + r[1][1] * y + self.offset[1],
            z + self.offset[2],
        )

    def points(self, array: Any) -> Any:
        """An array of points (..., 3) of the scene's frame in the canonical one (NaN stays NaN)."""

        import numpy as np

        a = np.asarray(array, dtype=np.float64)
        return a @ np.asarray(self.rotation()).T + np.asarray(self.offset)

    def pose(self, matrix: Any) -> Any:
        """A 4 x 4 pose (a link's, a camera's) of the scene's frame in the canonical one."""

        import numpy as np

        m = np.asarray(matrix, dtype=np.float64)
        out = m.copy()
        r = np.asarray(self.rotation())
        out[:3, :3] = r @ m[:3, :3]
        out[:3, 3] = r @ m[:3, 3] + np.asarray(self.offset)
        return out

    def heading(self, deg: float) -> float:
        """A direction on the table, degrees from +x, of the scene's frame in the canonical one."""

        return (float(deg) + self.yaw_deg + 180.0) % 360.0 - 180.0

    def inverse(self) -> FrameShift:
        """The shift from the canonical frame back to the scene's."""

        r = self.rotation()
        ox, oy, oz = self.offset
        # x = R^T (x' - offset): the turn back, then minus the turned-back offset
        back = (-(r[0][0] * ox + r[1][0] * oy), -(r[0][1] * ox + r[1][1] * oy), -oz)
        return FrameShift(back, -self.yaw_deg)

    def to_json(self) -> dict[str, Any]:
        return {"offset": [float(v) for v in self.offset], "yaw_deg": float(self.yaw_deg)}

    @classmethod
    def from_json(cls, data: dict[str, Any] | None) -> FrameShift:
        data = data or {}
        offset = tuple(float(v) for v in data.get("offset") or (0.0, 0.0, 0.0))
        return cls(offset, float(data.get("yaw_deg") or 0.0))  # type: ignore[arg-type]


def canonical_shift(
    table_top_z: float, bases: Any, yaw_deg: float = 0.0
) -> FrameShift:
    """The shift that puts a scene in the canonical frame.

    ``table_top_z`` is the main table top's height in the scene's frame; ``bases`` each arm's
    base [x, y, ...] there (a dict or a sequence; one arm or two); ``yaw_deg`` the turn about the
    vertical that makes the scene's axes the canonical ones (x from the robot's left to its
    right, y away from it), 0 when they already are.  After the shift the table top is at
    z = 0.765 and the bases' midpoint (one arm: its base) at x, y = (0, -0.45).
    """

    points = list(bases.values()) if isinstance(bases, dict) else list(bases)
    if not 1 <= len(points) <= 2:
        raise ValueError("a coder station has one or two arm bases")
    turn = FrameShift((0.0, 0.0, 0.0), yaw_deg)
    turned = [turn.point((p[0], p[1], 0.0)) for p in points]
    mid_x = sum(p[0] for p in turned) / len(turned)
    mid_y = sum(p[1] for p in turned) / len(turned)
    return FrameShift(
        (
            CANONICAL_BASE_MIDPOINT_XY[0] - mid_x,
            CANONICAL_BASE_MIDPOINT_XY[1] - mid_y,
            CANONICAL_TABLE_Z - float(table_top_z),
        ),
        float(yaw_deg),
    )


# -- the tools and the runtime's nudge -------------------------------------------------------

#: What the runtime says when a reply calls no tool before the episode is over.
CODER_NUDGE_TEXT = (
    "The episode is not over: you have not called `finish`. Continue by calling the "
    "`python` tool, or call `finish`."
)


def coder_tools() -> list[dict[str, Any]]:
    """The tool definitions: ``python`` (what a call returns) and ``finish``."""

    returns = (
        "Returns stdout, stderr, the exception if any and the value of a trailing expression"
        "; images only when the code calls `robo.show` or `display`"
    )
    return [
        {
            "name": "python",
            "description": (
                "Execute Python code in a persistent session where `robo` (the robot), `np`, "
                "`math` and `time` are defined. Variables, functions and imports persist between "
                f"calls. {returns}."
            ),
            "input_schema": {
                "type": "object",
                "properties": {"code": {"type": "string", "description": "Python source"}},
                "required": ["code"],
            },
        },
        {
            "name": "finish",
            "description": (
                "End the episode; every episode ends with this call: once the scene shows "
                "that the instruction is satisfied, or when you cannot make progress."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "status": {"type": "string", "enum": ["success", "failure", "stuck"]},
                    "summary": {"type": "string", "description": "one or two sentences"},
                },
                "required": ["status", "summary"],
            },
        },
    ]


__all__ = [
    "ARM_NAMES",
    "CANONICAL_BASE_MIDPOINT_XY",
    "CANONICAL_BASE_TOL_M",
    "CANONICAL_TABLE_Z",
    "CODER_CARD_VERSION",
    "CODER_CLASS_NAME",
    "CODER_EVALUATOR_CARD_VERSION",
    "CODER_FINISH_JUDGED",
    "CODER_NUDGE_TEXT",
    "CODER_PREFIX_SHA256",
    "CODER_SIM_FINISH_LINE",
    "CODER_SIM_JUDGED_LINE",
    "CODER_SINGLE_ARM_PARAGRAPH",
    "CODER_VERSION",
    "Camera",
    "DEFAULT_STATIONS",
    "FrameShift",
    "HEAD_CAMERA",
    "JUDGINGS",
    "ROBODOJO_ARX_X5",
    "ROBODOJO_CAMERAS",
    "SUCCESS_FIELDS",
    "Station",
    "canonical_shift",
    "check_coder_robot",
    "coder_api_mismatches",
    "coder_card_version",
    "coder_contract",
    "coder_reference_class",
    "coder_robot_class",
    "coder_tools",
    "compute_reach",
    "embodiment_lines",
    "judging_lines",
    "render_card",
    "station_from_modules",
    "station_of",
    "wrist_camera",
]
