"""Behaviour of the typed robot API of the coder harness (``pyrualean.coder.robodojo``) over a
scripted
RoboDojo-shaped backend, the host's ``home`` tool and the RoboDojo cell."""

from __future__ import annotations

import io
import math
from argparse import Namespace
from pathlib import Path
from typing import Any

import pytest

from pyrualean.coder import EpisodeFinished, ToolError, api_reference, get_adapter
from pyrualean.coder.arms import ArmToolkit
from pyrualean.coder.hosts import robodojo_tools as tools
from pyrualean.coder.hosts import xpolicylab_robodojo as host
from pyrualean.coder.prompt import _public_members
from pyrualean.coder.robodojo import (
    HOME_TOL_RAD,
    ArmState,
    Gripper,
    Home,
    Move,
    ObjectPose,
    RobodojoRobot,
    Segment,
    State,
    WorldPoint,
)
from pyrualean.coder.robots import ROBOTS

ROWS, COLS = 480, 640
CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")


def _axis_quat(degrees: float, axis: int) -> list[float]:
    half = math.radians(degrees) / 2
    quat = [math.cos(half), 0.0, 0.0, 0.0]
    quat[1 + axis] = math.sin(half)
    return quat


def _mul(a: list[float], b: list[float]) -> list[float]:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return [
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ]


def _quat(pitch: float, yaw: float, roll: float) -> list[float]:
    """The library's convention: Rz(90 + yaw) Ry(pitch) Rx(roll), as [w, x, y, z]."""
    return _mul(_mul(_axis_quat(90.0 + yaw, 2), _axis_quat(pitch, 1)), _axis_quat(roll, 0))


def _pointing(quat: list[float]) -> list[float]:
    w, x, y, z = quat
    return [1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w)]


class _ToolResult:
    """A tool result as an object with ``.result`` (``pyrualean.coder._backend.unwrap`` takes it
    as well
    as a bare dict)."""

    def __init__(self, name: str, result: dict[str, Any]) -> None:
        self.name = name
        self.result = result


class FakeRobodojoBackend:
    """Two arms, a bottle and a bin.

    Every state-changing tool returns a ``view_env_state`` envelope whose
    ``log.result`` holds the primitive's own return value; ``segment`` /
    ``back_project`` / ``locate`` return their payload directly.  The tools are
    the host's (``hosts/robodojo_tools.py``, the same payload keys): an arm is
    its grasp point and its pitch / yaw / roll; the recorded ``*_ee_pose`` is
    the flange, 0.145 m behind the grasp point.  The recorded state never says
    whether the task is solved (``solved()`` does: bottle released over the
    bin).
    """

    TASK = "Put the green bottle into the dustbin."
    STEP_LIMIT = 120
    TABLE_Z = 0.765
    REACH_Z = 0.78  # grasp points below this have no IK solution
    BOTTLE = [0.10, -0.10, 0.85]  # centre; 0.17 m tall, 0.04 m across
    BIN = [-0.60, -0.10, 0.80]
    READONLY = ("view_env_state", "segment", "back_project", "locate")

    def __init__(self) -> None:
        self.arms: dict[str, dict[str, Any]] = {
            "left": {"tcp": [-0.30, -0.20, 1.00], "angles": [0.0, 0.0, 0.0], "grip": 1.0},
            "right": {"tcp": [0.30, -0.20, 1.00], "angles": [0.0, 0.0, 0.0], "grip": 1.0},
        }
        for arm in self.arms.values():
            arm["wrist"] = 0.0
        self.start = {
            name: (list(arm["tcp"]), list(arm["angles"])) for name, arm in self.arms.items()
        }
        self.bottle = list(self.BOTTLE)
        self.step_count = 0
        self.holding: str | None = None
        self.in_bin = False
        self.steps: list[dict[str, Any]] = []
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.solved_calls = 0
        self.cancelled = False
        self._record(None, None)

    # -- Backend contract ---------------------------------------------------

    def execute_tool(self, name: str, input_dict: dict[str, Any]) -> Any:
        self.calls.append((name, dict(input_dict)))
        handler = getattr(self, f"_do_{name}", None)
        if handler is None:
            return _ToolResult(name, {"error": f"unknown tool: {name}"})
        failed = False
        try:
            if self.cancelled and name not in self.READONLY:
                result = {
                    "error": "tool operation interrupted",
                    "code": "tool_cancelled",
                    "interrupted": True,
                }
                failed = True
            else:
                result = handler(**input_dict)
        except TypeError as exc:
            result = {"error": f"bad arguments for {name}: {exc}", "got": input_dict}
            failed = True
        except (ValueError, RuntimeError) as exc:
            result = {"error": str(exc), "traceback": "Traceback ..."}
            failed = True
        if name in self.READONLY:
            return _ToolResult(name, result)
        self._record({"action": name, **input_dict}, result)
        envelope = self._view(-1)
        if failed:
            for key, value in result.items():
                envelope.setdefault(key, value)
        return _ToolResult(name, envelope)

    def solved(self) -> bool:
        self.solved_calls += 1
        return self.in_bin

    def artifact(self, name: str, step: int = -1) -> bytes:
        if name in ("cam_head.png", "cam_left_wrist.png", "cam_right_wrist.png"):
            from PIL import Image

            buf = io.BytesIO()
            Image.new("RGB", (COLS, ROWS), (10, 20, 30)).save(buf, format="PNG")
            return buf.getvalue()
        raise FileNotFoundError(name)

    def env_steps(self) -> int:
        return self.step_count

    def cancel(self) -> None:
        self.cancelled = True

    # -- native bookkeeping -------------------------------------------------

    def _spent(self) -> bool:
        return self.step_count >= self.STEP_LIMIT

    def _tick(self, n: int = 1) -> int:
        executed = max(0, min(int(n), self.STEP_LIMIT - self.step_count))
        self.step_count += executed
        return executed

    def _summary(self) -> dict[str, Any]:
        state: dict[str, Any] = {}
        for name, arm in self.arms.items():
            quat = _quat(*arm["angles"])
            point = _pointing(quat)
            flange = [t - 0.145 * p for t, p in zip(arm["tcp"], point, strict=True)]
            state[f"{name}_ee_pose"] = [*flange, *quat]
            state[f"{name}_ee_joint_state"] = [arm["grip"]]
            state[f"{name}_arm_joint_state"] = [0.0, 0.5, 0.5, 0.0, 0.0, math.radians(arm["wrist"])]
        calibration = {
            "shape": [ROWS, COLS, 3],
            "has_depth": True,
            "intrinsic_matrix": [[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]],
            "extrinsic_matrix": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 1.3], [0, 0, 0, 1]],
            "color_dtype": "uint8",
        }
        return {
            "instruction": self.TASK,
            "cameras": {camera: dict(calibration) for camera in CAMERAS},
            "state": state,
            "eef": {
                "left": state["left_ee_pose"],
                "right": state["right_ee_pose"],
            },
        }

    def _record(self, command: dict[str, Any] | None, result: dict[str, Any] | None) -> None:
        self.steps.append(
            {
                "state": self._summary(),
                "truncated": self._spent(),
                "command": command,
                "result": result,
            }
        )

    def _view(self, step: int) -> dict[str, Any]:
        try:
            record = self.steps[step]
        except IndexError:
            return {"error": f"state step not available: {step}"}
        index = step if step >= 0 else len(self.steps) + step
        return {
            "step": index,
            "truncated": record["truncated"],
            "state": record["state"],
            "artifacts": ["cam_head.png", "cam_left_wrist.png", "cam_right_wrist.png"],
            "task_language": self.TASK,
            "log": {"command": record["command"], "result": record["result"], "elapsed_s": 0.5},
            "_image_bytes": b"png",
            "_image_cam_bytes": b"png",
            "_image_wrist_bytes": b"png",
        }

    def _angles(self, arm: str) -> dict[str, float]:
        pitch, yaw, roll = self.arms[arm]["angles"]
        return {"pitch": pitch, "yaw": yaw, "roll": roll}

    def _gripper(self, arm: str, gripper: float) -> None:
        """A gripper command given with a motion: close holds what is held, open lets go."""
        if gripper > 0:
            self.arms[arm]["grip"] = 0.4 if self.holding == arm else 0.0
        elif gripper < 0:
            self.arms[arm]["grip"] = 1.0
            if self.holding == arm:
                self._release(arm)

    def _release(self, arm: str) -> None:
        self.holding = None
        pos = self.arms[arm]["tcp"]
        self.in_bin = math.dist(pos[:2], self.BIN[:2]) < 0.05 and pos[2] <= 0.90

    # -- the tools that only look ------------------------------------------

    def _do_view_env_state(self, step: int = -1) -> dict[str, Any]:
        return self._view(step)

    def _do_segment(
        self, text_prompt: str, camera: str = "cam_head", min_score: float = 0.2
    ) -> dict[str, Any]:
        if camera == "cam_right_wrist":
            return {"error": "sam3_client not configured"}
        if "bottle" not in text_prompt or min_score > 0.9:
            return {"camera": camera, "found": False, "text_prompt": text_prompt}
        rows, cols, count = 200 * 50, 300 * 50, 50
        return {
            "camera": camera,
            "found": True,
            "score": 0.83,
            "box_px": [290.0, 180.0, 310.0, 220.0],
            "anchor_method": "sam3_mask_centroid_floor_v1",
            "mask_shape": [ROWS, COLS],
            "mask_moments": [count, rows, cols],
            "centroid_rc": [rows // count, cols // count],
        }

    def _do_back_project(self, row: int, col: int, camera: str = "cam_head") -> dict[str, Any]:
        if not (0 <= row < ROWS and 0 <= col < COLS):
            return {"error": f"pixel out of range: row 0..{ROWS - 1}, col 0..{COLS - 1}"}
        if row < 10:
            return {"error": "invalid depth at pixel: inf"}
        xyz = self.BOTTLE if (row, col) == (200, 300) else [0.0, 0.0, self.TABLE_Z]
        return {
            "camera": camera,
            "pixel": [int(row), int(col)],
            "depth_m": 0.6123,
            "world_xyz": [round(float(v), 4) for v in xyz],
        }

    # -- measuring and moving (payload keys as in hosts/robodojo_tools.py) ----

    def _do_locate(
        self, text_prompt: str, camera: str = "cam_head", min_score: float = 0.2
    ) -> dict[str, Any]:
        if camera == "cam_right_wrist":
            return {"error": "sam3_client not configured"}
        if "bottle" not in text_prompt or min_score > 0.9:
            return {"camera": camera, "found": False, "text_prompt": text_prompt}
        return {
            "camera": camera,
            "found": True,
            "score": 0.83,
            "centroid_rc": [200, 300],
            "area_px": 50,
            "points": 48,
            "center_xyz": [round(v, 4) for v in self.bottle],
            "top_z": round(self.bottle[2] + 0.085, 4),
            "height_m": 0.17,
            "length_m": 0.041,
            "width_m": 0.039,
            "long_axis_deg": 0.0,
            "grasp_yaw": 90.0,
        }

    def _do_move_pose(
        self,
        xyz: list[float],
        arm: str = "right",
        gripper: float = 0,
        pitch: float | None = None,
        yaw: float | None = None,
        roll: float | None = None,
        path: str = "auto",
    ) -> dict[str, Any]:
        target = [float(v) for v in xyz]
        state = self.arms[arm]
        start, start_angles = list(state["tcp"]), list(state["angles"])
        goal = [
            a if v is None else float(v)
            for a, v in zip(start_angles, (pitch, yaw, roll), strict=True)
        ]
        out: dict[str, Any] = {
            "arm": arm,
            "target_xyz": target,
            "target_angles": dict(zip(("pitch", "yaw", "roll"), goal, strict=True)),
            "start_xyz": start,
            "ik_error": None,
            "blocked": False,
        }
        if target[2] < self.REACH_Z:
            out["ik_error"] = "no IK solution within 2 mm / 1 deg (best 3.4 cm off)"
            n = 0
        else:
            turn = max(abs(g - a) for g, a in zip(goal, start_angles, strict=True))
            n = math.ceil(max(math.dist(start, target) / 0.025, turn / 8.0))
        done = 0
        while done < n and self._tick():
            done += 1
            f = done / n
            state["tcp"] = [a + (b - a) * f for a, b in zip(start, target, strict=True)]
            state["angles"] = [a + (b - a) * f for a, b in zip(start_angles, goal, strict=True)]
            self._gripper(arm, gripper)
            if self.holding == arm:
                self.bottle = list(state["tcp"])
        left = math.dist(state["tcp"], target)
        error = max(abs(g - a) for g, a in zip(goal, state["angles"], strict=True))
        out.update(
            final_xyz=[round(v, 4) for v in state["tcp"]],
            final_angles=self._angles(arm),
            dist_to_target_m=round(left, 4),
            orientation_error_deg=round(error, 2),
            reached=out["ik_error"] is None and left <= 0.01 and error <= 5.0,
            steps_used=done,
            path=None if out["ik_error"] else ("joint" if path == "joint" else "line"),
        )
        return out

    def _do_grip(self, arm: str, gripper: float, opening: float | None = None) -> dict[str, Any]:
        state = self.arms[arm]
        before = state["grip"]
        steps = self._tick(3)
        if gripper < 0 and opening is not None:
            state["grip"] = float(opening)
            if self.holding == arm:
                self._release(arm)
        elif gripper > 0:
            if self.holding is None and math.dist(state["tcp"], self.bottle) < 0.03:
                self.holding = arm
            state["grip"] = 0.4 if self.holding == arm else 0.0
        else:
            state["grip"] = 1.0
            if self.holding == arm:
                self._release(arm)
        holding = gripper > 0 and self.holding == arm
        return {
            "arm": arm,
            "gripper": "closed" if gripper > 0 else "open",
            "opening": state["grip"],
            "opening_before": before,
            "holding": holding,
            "width_m": round(state["grip"] * 0.088, 4) if holding else None,
            "steps_used": steps,
            "status": {"step": self.step_count, "step_limit": self.STEP_LIMIT},
        }

    def _do_home(self, arm: str = "both") -> dict[str, Any]:
        """Half of the way back per native action (joint-space in the real tool)."""
        if arm not in ("left", "right", "both"):
            return {"error": "arm must be 'left', 'right' or 'both'"}
        names = ("left", "right") if arm == "both" else (arm,)

        def error() -> float:
            return max(math.dist(self.arms[n]["tcp"], self.start[n][0]) for n in names)

        steps_used = 0
        while error() > 0.01 and steps_used < 25 and self._tick():
            steps_used += 1
            for n in names:
                (pos, angles), (start, start_angles) = (
                    (self.arms[n]["tcp"], self.arms[n]["angles"]),
                    self.start[n],
                )
                if math.dist(pos, start) <= 0.05:
                    self.arms[n]["tcp"], self.arms[n]["angles"] = list(start), list(start_angles)
                else:
                    self.arms[n]["tcp"] = [(a + b) / 2 for a, b in zip(pos, start, strict=True)]
                    self.arms[n]["angles"] = [
                        (a + b) / 2 for a, b in zip(angles, start_angles, strict=True)
                    ]
        return {
            "arm": arm,
            "reached": error() <= 0.01,
            "max_joint_error_rad": round(error(), 4),
            "steps_used": steps_used,
        }


@pytest.fixture
def rd_backend() -> FakeRobodojoBackend:
    return FakeRobodojoBackend()


@pytest.fixture
def rd(rd_backend) -> RobodojoRobot:
    return RobodojoRobot(rd_backend)


# -- state ---------------------------------------------------------------------


def test_state_reads_both_arms_and_never_reports_success(rd, rd_backend):
    state = rd.state()
    assert isinstance(state, State) and isinstance(state.left, ArmState)
    assert state.step == 0 and state.task == rd_backend.TASK and rd.task == rd_backend.TASK
    assert state.left.tcp_pos == pytest.approx((-0.30, -0.20, 1.00))
    assert state.left.eef_pos == pytest.approx((-0.30, -0.345, 1.00))  # the flange, behind it
    assert state.left.eef_quat == pytest.approx(
        (0.7071, 0.0, 0.0, 0.7071), abs=1e-4
    )  # [w, x, y, z]
    assert (state.left.pitch, state.left.yaw, state.left.roll) == (0.0, 0.0, 0.0)
    assert state.right.gripper == 1.0 and len(state.right.joints) == 6
    assert state.arm("right") is state.right
    assert not state.truncated and not hasattr(state, "terminated")
    with pytest.raises(ValueError):
        state.arm("middle")


def test_gripper_angles_follow_the_documented_convention():
    from pyrualean.coder.robodojo import gripper_angles

    for pitch, yaw, roll in ((0, 0, 0), (30, -40, 25), (-20, 170, -90), (60, 90, 10)):
        assert gripper_angles(_quat(pitch, yaw, roll)) == pytest.approx(
            (pitch, yaw, roll), abs=1e-6
        )
    # straight down, yaw and roll turn about the same axis (roll the other way): roll reads 0
    assert gripper_angles(_quat(90, 30, 0)) == pytest.approx((90, 30, 0), abs=1e-6)
    assert gripper_angles(_quat(90, 10, 20)) == pytest.approx((90, -10, 0), abs=1e-6)
    # within a degree of vertical too: no meaningless yaw / roll pair of -170 / -170
    assert gripper_angles(_quat(89.6, 30, 10)) == pytest.approx((89.6, 20, 0), abs=0.01)


def test_there_is_no_done_and_the_backend_is_never_asked(rd, rd_backend):
    rd_backend.in_bin = True  # the environment's own predicate is satisfied
    with pytest.raises(AttributeError, match="there is no robo.done"):
        _ = rd.done
    assert not hasattr(rd, "done")
    assert rd._reported_success() is False  # what the hosts ask instead
    rd.move_to([0.30, -0.20, 0.95])  # motion is still possible: nothing latched a success
    assert rd._reported_success() is False and rd_backend.solved_calls == 0
    assert rd_backend.solved() is True  # the host's end-of-episode read still works


def test_absent_members_are_declared_by_every_coder_robot():
    from pyrualean.coder import RobotBase

    assert RobodojoRobot.ABSENT_MEMBERS == {"done", "world_map"}
    assert RobotBase.ABSENT_MEMBERS == frozenset()  # the base class has both
    members = _public_members(RobodojoRobot)
    assert "done" not in members and "world_map" not in members
    assert {"task", "state", "image", "show", "artifact"} <= set(members)
    assert {"done", "world_map"} <= set(_public_members(RobotBase))
    for name in ROBOTS:
        other = get_adapter(name).robot_cls
        assert other.ABSENT_MEMBERS == {"done", "world_map"}, name
        assert not {"done", "world_map"} & set(_public_members(other)), name


def test_live_envelopes_carry_numpy_arrays(rd_backend):
    """A host's in-memory record may hold poses as numpy arrays before it is serialised."""
    np = pytest.importorskip("numpy")
    original_view = rd_backend._view

    def numpy_view(step):
        envelope = original_view(step)
        raw = dict(envelope["state"]["state"])
        for key, value in list(raw.items()):
            raw[key] = np.asarray(value, dtype=np.float64)
        envelope["state"] = dict(envelope["state"], state=raw)
        return envelope

    rd_backend._view = numpy_view
    state = RobodojoRobot(rd_backend).state()
    assert state.left.tcp_pos == pytest.approx((-0.30, -0.20, 1.00)) and state.left.gripper == 1.0


def test_images_camera_meta_and_no_world_map(rd):
    np = pytest.importorskip("numpy")
    pytest.importorskip("PIL")
    image = rd.image("cam_left_wrist")
    assert image.shape == (ROWS, COLS, 3) and image.dtype == np.uint8
    assert rd.image().shape == (ROWS, COLS, 3)  # cam_head by default
    meta = rd.camera_meta("cam_head")
    assert meta["shape"] == [ROWS, COLS, 3] and meta["has_depth"] is True
    assert len(meta["intrinsic_matrix"]) == 3 and len(meta["extrinsic_matrix"]) == 4
    with pytest.raises(ValueError, match="camera"):
        rd.image("head")
    with pytest.raises(ValueError, match="camera"):
        rd.camera_meta("wrist")
    with pytest.raises(ValueError, match="back_project"):
        rd.world_map("cam_head")
    with pytest.raises(ToolError, match="not available"):
        rd.state(step=99)


# -- perception ----------------------------------------------------------------


def test_segment_then_back_project_localises_the_object(rd, rd_backend):
    seg = rd.segment("the green bottle")
    assert isinstance(seg, Segment) and seg.found and seg.camera == "cam_head"
    assert seg.centroid == (200, 300) and seg.area_px == 50 and seg.score == 0.83
    assert seg.box == [290.0, 180.0, 310.0, 220.0]
    point = rd.back_project(*seg.centroid, seg.camera)
    assert isinstance(point, WorldPoint) and point.pixel == (200, 300)
    assert point.xyz == tuple(rd_backend.BOTTLE) and point.depth_m == 0.6123
    assert rd_backend.calls[-2] == (
        "segment",
        {"text_prompt": "the green bottle", "camera": "cam_head", "min_score": 0.2},
    )
    assert rd_backend.calls[-1] == ("back_project", {"row": 200, "col": 300, "camera": "cam_head"})
    missing = rd.segment("the red mug")
    assert missing == Segment(False, None, 0, None, None, "cam_head")
    assert not rd.segment("the green bottle", min_score=0.95).found


def test_locate_measures_the_object_without_moving(rd, rd_backend):
    obj = rd.locate("the green bottle")
    assert isinstance(obj, ObjectPose) and obj.found and obj.camera == "cam_head"
    assert obj.center_xyz == pytest.approx(tuple(rd_backend.BOTTLE))
    assert obj.top_z == pytest.approx(0.935) and obj.height_m == 0.17
    assert obj.grasp_yaw == 90.0 and obj.long_axis_deg == 0.0 and obj.width_m == 0.039
    assert obj.centroid == (200, 300) and obj.area_px == 50 and obj.note is None
    assert rd_backend.calls[-1] == (
        "locate",
        {"text_prompt": "the green bottle", "camera": "cam_head", "min_score": 0.2},
    )
    assert rd.state().step == 0 and rd_backend.step_count == 0
    missing = rd.locate("the red mug", camera="cam_left_wrist")
    assert not missing.found and missing.center_xyz is None and missing.top_z is None
    assert missing.camera == "cam_left_wrist"
    with pytest.raises(ToolError, match="sam3_client not configured"):
        rd.locate("the green bottle", camera="cam_right_wrist")


def test_perception_errors_and_argument_checks(rd, rd_backend):
    with pytest.raises(ToolError, match="sam3_client not configured"):
        rd.segment("the green bottle", camera="cam_right_wrist")
    with pytest.raises(ToolError, match="pixel out of range"):
        rd.back_project(999, 5)
    with pytest.raises(ToolError, match="invalid depth"):
        rd.back_project(3, 5)
    before = len(rd_backend.calls)
    with pytest.raises(ValueError, match="camera"):
        rd.segment("the bottle", camera="agentview")
    with pytest.raises(ValueError, match="text_prompt"):
        rd.segment("  ")
    with pytest.raises(ValueError, match="text_prompt"):
        rd.locate("")
    with pytest.raises(ValueError, match="camera"):
        rd.locate("the bottle", camera="head")
    with pytest.raises(ValueError, match="camera"):
        rd.back_project(1, 1, camera="head")
    assert len(rd_backend.calls) == before  # nothing invalid reached the backend
    assert rd.state().step == 0  # read-only tools record no step


# -- motion --------------------------------------------------------------------


def test_move_to_drives_the_grasp_point_and_sends_only_the_angles_given(rd, rd_backend):
    move = rd.move_to([0.30, -0.20, 0.90])
    assert isinstance(move, Move) and move.arm == "right" and move.path == "line"
    assert move.target_xyz == (0.30, -0.20, 0.90)
    assert move.start_xyz == pytest.approx((0.30, -0.20, 1.00))
    assert move.final_xyz == pytest.approx((0.30, -0.20, 0.90))
    assert move.reached and move.dist_to_target_m <= 0.01 and move.steps_used == 4
    assert move.orientation_error_deg == 0.0 and (move.pitch, move.yaw, move.roll) == (0, 0, 0)
    assert move.ik_error is None and not move.blocked and not move.truncated
    assert rd_backend.calls[-1] == (
        "move_pose",
        {"xyz": [0.30, -0.20, 0.90], "arm": "right", "gripper": 0, "path": "auto"},
    )
    state = rd.state()
    assert state.step == 1 and state.right.tcp_pos == pytest.approx((0.30, -0.20, 0.90))
    down = rd.move_to([0.10, -0.10, 1.00], pitch=90, yaw=30)
    assert rd_backend.calls[-1][1] == {
        "xyz": [0.10, -0.10, 1.00],
        "arm": "right",
        "gripper": 0,
        "path": "auto",
        "pitch": 90.0,
        "yaw": 30.0,
    }
    assert down.reached and (down.pitch, down.yaw) == (90.0, 30.0)
    pointed = rd.state().right
    assert (pointed.pitch, pointed.yaw, pointed.roll) == pytest.approx((90, 30, 0), abs=0.01)
    assert pointed.tcp_pos == pytest.approx((0.10, -0.10, 1.00))
    assert pointed.eef_pos == pytest.approx((0.10, -0.10, 1.145))  # the flange is above it
    left = rd.move_to((-0.30, -0.20, 0.95), arm=rd.LEFT, gripper=rd.CLOSE, path="joint")
    sent = rd_backend.calls[-1][1]
    assert sent["gripper"] == 1 and sent["path"] == "joint" and "pitch" not in sent
    assert left.arm == "left" and left.path == "joint" and rd.state().left.gripper == 0.0


def test_move_to_out_of_reach_is_a_result_and_spends_nothing(rd, rd_backend):
    move = rd.move_to([0.30, -0.20, 0.70], gripper=rd.KEEP)  # below what the IK can reach
    assert not move.reached and move.steps_used == 0 and move.path is None
    assert move.final_xyz == pytest.approx((0.30, -0.20, 1.00))
    assert move.dist_to_target_m == pytest.approx(0.30)
    assert move.ik_error.startswith("no IK solution") and rd_backend.step_count == 0


def test_motion_argument_checks_reach_nothing(rd, rd_backend):
    before = len(rd_backend.calls)
    with pytest.raises(ValueError, match="xyz"):
        rd.move_to([0.1, 0.2])
    with pytest.raises(ValueError, match="xyz"):
        rd.move_to([0.1, 0.2, math.nan])
    with pytest.raises(ValueError, match="arm"):
        rd.move_to([0.1, 0.2, 0.9], arm="middle")
    with pytest.raises(ValueError, match="gripper"):
        rd.move_to([0.1, 0.2, 0.9], gripper=0.5)
    with pytest.raises(ValueError, match="pitch"):
        rd.move_to([0.1, 0.2, 0.9], pitch="down")
    with pytest.raises(ValueError, match="yaw"):
        rd.move_to([0.1, 0.2, 0.9], yaw=math.inf)
    with pytest.raises(ValueError, match="path"):
        rd.move_to([0.1, 0.2, 0.9], path="curve")
    with pytest.raises(ValueError, match="gripper"):
        rd.set_gripper("left", rd.KEEP)  # set_gripper has no "keep"
    with pytest.raises(ValueError, match="arm"):
        rd.set_gripper("middle", rd.CLOSE)
    assert len(rd_backend.calls) == before


def test_home_returns_the_named_arm_and_keeps_its_gripper(rd, rd_backend):
    start = rd.state()
    rd.move_to([-0.10, 0.05, 0.85], arm="left", gripper=rd.CLOSE, pitch=60)
    rd.move_to([0.20, 0.00, 0.90], arm="right")
    away = rd.state()
    before = rd_backend.step_count
    back = rd.home("left")
    assert isinstance(back, Home) and back.arm == "left" and back.reached is True
    assert back.max_joint_error_rad <= 0.01 and back.truncated is False
    assert back.steps_used == rd_backend.step_count - before and 1 <= back.steps_used <= 25
    state = rd.state()
    assert state.left.tcp_pos == pytest.approx(start.left.tcp_pos) and state.left.pitch == 0.0
    assert state.left.gripper == 0.0
    assert state.right.tcp_pos == away.right.tcp_pos  # the arm that was not named stays
    assert rd_backend.calls[-2] == ("home", {"arm": "left"})
    both = rd.home()
    assert both.arm == "both" and both.reached is True
    assert rd.state().right.tcp_pos == pytest.approx(start.right.tcp_pos)
    assert rd.home().steps_used == 0  # already there: nothing is spent
    record = [r for r in rd._ledger.records if r.tool == "home"][0]
    assert record.stateful is True and record.env_steps == back.steps_used
    assert record.summary == {
        "reached": True,
        "steps_used": back.steps_used,
        "max_joint_error_rad": back.max_joint_error_rad,
    }


def test_home_checks_its_argument_and_reports_a_return_the_budget_cut_short(rd, rd_backend):
    calls = len(rd_backend.calls)
    for bad in ("up", "", None, 1):
        with pytest.raises(ValueError):
            rd.home(bad)
    assert len(rd_backend.calls) == calls
    rd.move_to([-0.10, 0.05, 0.85], arm="left")
    rd_backend.step_count = rd_backend.STEP_LIMIT - 1
    cut = rd.home("left")
    assert cut.reached is False and cut.steps_used == 1 and cut.truncated is True
    assert cut.max_joint_error_rad > 0.01


def test_set_gripper_runs_a_full_stroke_and_says_whether_it_holds(rd, rd_backend):
    closed = rd.set_gripper("left", rd.CLOSE)
    assert isinstance(closed, Gripper) and closed.commanded == "closed"
    assert closed.opening == 0.0 and not closed.holding and closed.width_m is None
    assert closed.steps_used == 3 and closed.step == 3 and closed.step_limit == 120
    assert rd_backend.calls[-1] == ("grip", {"arm": "left", "gripper": 1})
    opened = rd.set_gripper("left", rd.OPEN)
    assert opened.commanded == "open" and opened.opening == 1.0 and opened.step == 6
    assert not opened.holding and not opened.truncated
    narrow = rd.set_gripper("right", rd.OPEN, opening=0.4)
    assert narrow.opening == 0.4 and rd_backend.calls[-1] == (
        "grip",
        {"arm": "right", "gripper": -1, "opening": 0.4},
    )
    calls = len(rd_backend.calls)
    for bad in ((rd.CLOSE, 0.5), (rd.OPEN, 0.0), (rd.OPEN, 1.5), (rd.OPEN, "wide")):
        with pytest.raises(ValueError, match="opening"):
            rd.set_gripper("right", bad[0], opening=bad[1])
    assert len(rd_backend.calls) == calls


# -- a scripted top grasp, budget, cancellation ----------------------------------


def test_locate_grasp_carry_and_release_over_the_bin(rd, rd_backend):
    obj = rd.locate("the green bottle")
    x, y, z = obj.center_xyz
    assert rd.set_gripper("left", rd.OPEN).opening == 1.0
    above = rd.move_to([x, y, obj.top_z + 0.08], arm="left", pitch=90, yaw=obj.grasp_yaw)
    assert above.reached and above.pitch == 90.0
    assert rd.move_to([x, y, z], arm="left", gripper=rd.OPEN, path="line").reached
    held = rd.set_gripper("left", rd.CLOSE)
    assert held.holding and held.opening == 0.4 and held.width_m == pytest.approx(0.0352)
    rd.move_to([x, y, 1.00], arm="left", gripper=rd.CLOSE)
    assert rd.locate("the green bottle").center_xyz == pytest.approx((x, y, 1.00))
    bx, by, _ = rd_backend.BIN
    assert rd.move_to([bx, by, 0.88], arm="left", gripper=rd.CLOSE).reached
    assert rd_backend.holding == "left" and not rd_backend.in_bin
    let_go = rd.set_gripper("left", rd.OPEN)
    assert not let_go.holding and let_go.opening == 1.0
    # The environment is solved, and the robot still does not say so.
    assert rd_backend.in_bin and rd._reported_success() is False
    assert rd.home().reached and not rd.state().truncated


def test_budget_truncates_the_episode_without_a_success(rd, rd_backend):
    rd_backend.step_count = rd_backend.STEP_LIMIT - 2  # two native actions left
    last = rd.set_gripper("left", rd.CLOSE)  # a stroke takes three: cut short
    assert last.steps_used == 2 and last.truncated and last.step == last.step_limit
    assert rd.state().truncated and rd._reported_success() is False
    with pytest.raises(EpisodeFinished) as stop:
        rd.move_to([0.30, -0.20, 0.95])
    assert stop.value.reason == "truncated"
    assert rd.segment("the green bottle").found  # looking is still allowed
    assert rd.locate("the green bottle").found


def test_cancelled_motion_ends_the_episode(rd, rd_backend):
    rd._stop_episode("timeout")
    assert rd_backend.cancelled
    with pytest.raises(EpisodeFinished) as stop:
        rd.move_to([0.30, -0.20, 0.95])
    assert stop.value.reason == "timeout"
    fresh_backend = FakeRobodojoBackend()
    fresh = RobodojoRobot(fresh_backend)
    fresh_backend.cancelled = True  # the host interrupts the tool in flight
    with pytest.raises(EpisodeFinished) as stop:
        fresh.set_gripper("left", fresh.CLOSE)
    assert stop.value.reason == "cancelled"


def test_ledger_marks_stateful_calls_and_counts_native_actions(rd, rd_backend):
    rd.segment("the green bottle")
    rd.locate("the green bottle")
    rd.move_to([0.30, -0.20, 0.90])
    rd.set_gripper("right", rd.CLOSE)
    records = [r for r in rd._ledger.records if r.tool != "view_env_state"]
    assert [r.tool for r in records] == ["segment", "locate", "move_pose", "grip"]
    assert [r.stateful for r in records] == [False, False, True, True]
    assert records[0].summary == {"found": True, "score": 0.83, "centroid_rc": [200, 300]}
    assert records[1].summary["center_xyz"] == rd_backend.BOTTLE
    assert records[1].summary["grasp_yaw"] == 90.0
    assert records[2].env_steps == 4 and records[3].env_steps == 3
    assert records[2].summary["reached"] is True and records[3].summary["holding"] is False
    assert rd._ledger.env_steps() == rd_backend.step_count == 7
    assert set(RobodojoRobot.STATEFUL_TOOLS) == {"move_pose", "grip", "home"}


# -- the API reference and the tool surface ---------------------------------------


def test_api_reference_lists_every_public_method_and_result_type():
    text = api_reference(RobodojoRobot)
    for name in _public_members(RobodojoRobot):
        assert f"robo.{name}" in text, name
    # absent members and the success vocabulary are not part of the reference
    assert "robo.done" not in text and "robo.world_map" not in text
    assert "terminated: bool" not in text and "ABSENT_MEMBERS" not in text
    for name in (
        "segment",
        "back_project",
        "locate",
        "move_to",
        "home",
        "set_gripper",
        "camera_meta",
    ):
        assert f"robo.{name}(" in text, name
    for gone in ("stabilize", "place_in_bin", "BinPlace", "rotate_wrist", "robo.press("):
        assert gone not in text, gone
    for cls in RobodojoRobot.RESULT_TYPES:
        assert f"class {cls.__name__}(" in text
    assert "robo.LEFT = 'left'" in text and "robo.RIGHT = 'right'" in text
    assert "robo.CLOSE = 1" in text and "robo.OPEN = -1" in text and "robo.KEEP = 0" in text
    assert "RESULT_TYPES" not in text and "SUMMARY_KEYS" not in text and "CAMERAS" not in text
    assert "    pitch: float | None = None,\n    yaw: float | None = None,\n" in text
    assert "    path: str = 'auto',\n) -> Move" in text
    assert "robo.home(arm: str = 'both') -> Home" in text
    assert "min_score: float = 0.2" in text
    assert "robo.move_to(" in text and "class Move(" in text


def test_the_robodojo_adapter_and_its_reference():
    from pyrualean.coder.robodojo_xpl import RobodojoOfficialRobot

    adapter = get_adapter("robodojo_xpl")
    assert adapter.robot_cls is RobodojoOfficialRobot and issubclass(
        RobodojoOfficialRobot, RobodojoRobot
    )
    assert adapter.cameras == ("cam_head", "cam_left_wrist", "cam_right_wrist")
    assert adapter.host == "pyrualean.coder.hosts.xpolicylab_robodojo"
    assert RobodojoOfficialRobot.__doc__ == RobodojoRobot.__doc__
    assert api_reference(RobodojoOfficialRobot) == api_reference(RobodojoRobot)


def test_arm_toolkit_attaches_the_views_on_request_and_never_terminates(rd_backend, tmp_path):
    pytest.importorskip("PIL")
    robo = RobodojoRobot(rd_backend)
    kit = ArmToolkit(robo, workspace=tmp_path / "ws")
    moved = kit.execute_tool("python", {"code": "robo.move_to([0.30, -0.20, 0.90])"})
    assert kit.turns[-1]["moved"] is True and kit.turns[-1]["env_steps"] == 4
    assert moved.images == [] and "state" not in moved.result
    assert "episode_done" not in moved.result  # no success field at all, not a constant False
    rd_backend.in_bin = True
    after = kit.execute_tool("python", {"code": "print(robo.done)"})
    assert "AttributeError" in after.result["exception"]
    assert "there is no robo.done" in after.result["exception"]
    assert "episode_done" not in after.result and kit.turns[-1]["moved"] is False
    view = {"code": "robo.show('cam_left_wrist'); print(robo.task)"}
    looked = kit.execute_tool("python", view)
    assert looked.result["images"] == ["cam_left_wrist.png"] and len(looked.images) == 1
    assert looked.result["stdout"].strip() == rd_backend.TASK and "state" not in looked.result
    finished = kit.execute_tool("finish", {"status": "success", "summary": "bottle is in the bin"})
    assert finished.result == {"ok": True, "status": "success", "summary": "bottle is in the bin"}
    assert "environment_terminated" not in kit.finish and kit.turns[-1]["terminated"] is False
    late = kit.execute_tool("python", view)
    assert "error" in late.result and late.images == []


# -- the host: its cell, and the home tool -----------------------------------------------


def test_cell_and_argument_helpers():
    import argparse
    import inspect

    cell = host.Cell("arx_x5", "put_bottles_into_dustbin", 3, cuda_device=1)
    assert cell.tag == "put_bottles_into_dustbin_l3" and cell.max_episode_steps == 700
    args = Namespace(task="stack_bowls_random", suite=None, seed=2, max_episode_steps=500)
    assert host.cell_from_args(args) == host.Cell("arx_x5", "stack_bowls_random", 2, 500, None)
    parser = argparse.ArgumentParser()
    host.add_cell_args(parser)
    host.add_boot_args(parser)
    ns = parser.parse_args(["--task", "fill_pen_holder", "--seed", "4", "--source-root", "/rd"])
    assert ns.suite == "arx_x5" and host.cell_from_args(ns).seed == 4
    assert host.boot_options(ns) == {
        "source_root": "/rd",
        "xpolicylab_root": ns.xpolicylab_root,
        "eval_seed": 0,
    }
    assert parser.parse_args(["--task", "x", "--eval-seed", "2"]).eval_seed == 2
    with pytest.raises(SystemExit):
        parser.parse_args(["--task", "x", "--eval-seed", "3"])
    # every boot option is a keyword of boot()
    assert set(host.boot_options(ns)) <= set(inspect.signature(host.boot).parameters)
    with pytest.raises(ValueError, match="eval_seed"):
        host.boot(cell, Path("unused"), eval_seed=5)
    with pytest.raises(ValueError, match="episode_end"):
        host.boot(cell, Path("unused"), episode_end="judge")
    assert host.EPISODE_END_OPTION is True


class _JointEnv:
    """Two arms that cover 60 % of the remaining joint error per action."""

    START = {"left": [0.0, 0.5, 0.5, 0.0, 0.0, 0.0], "right": [0.0, 0.4, 0.6, 0.0, 0.0, 0.0]}

    def __init__(self, step_limit: int = 100) -> None:
        self.joints = {arm: list(values) for arm, values in self.START.items()}
        self.grip = {"left": 0.31, "right": 1.0}
        self.step_count, self.step_limit = 0, step_limit
        self.actions: list[dict[str, list[float]]] = []

    def get_obs(self) -> dict[str, Any]:
        state: dict[str, Any] = {}
        for arm in ("left", "right"):
            state[f"{arm}_arm_joint_state"] = tuple(self.joints[arm])  # not a list, as live
            state[f"{arm}_ee_joint_state"] = [self.grip[arm]]
        return {"state": state}

    def step(self, action: dict[str, list[float]]):
        self.actions.append(action)
        self.step_count += 1
        for arm in ("left", "right"):
            target = action[f"{arm}_arm_joint_state"]
            self.joints[arm] = [
                now + 0.6 * (goal - now) for now, goal in zip(self.joints[arm], target, strict=True)
            ]
            self.grip[arm] = action[f"{arm}_ee_joint_state"][0]
        status = {"step": self.step_count, "step_limit": self.step_limit}
        return self.get_obs(), 0.0, False, {"status": status}


class _JointPrimitives:
    def __init__(self, env: _JointEnv) -> None:
        self.env = env
        self._last_obs = None
        self.checked = 0

    def _check_cancelled(self) -> None:
        self.checked += 1


def test_home_tool_commands_the_starting_joints_and_holds_everything_else():
    env = _JointEnv()
    primitives = _JointPrimitives(env)
    start = {arm: list(values) for arm, values in env.START.items()}
    assert tools.home(primitives, start, arm="left", lift=False) == {
        "arm": "left",
        "reached": True,
        "max_joint_error_rad": 0.0,
        "steps_used": 0,
    }
    env.joints = {"left": [0.4, 0.9, 0.1, 0.0, 0.0, 0.0], "right": [0.3, 0.2, 0.8, 0.0, 0.0, 0.0]}
    result = tools.home(primitives, start, arm="left", lift=False)
    assert result["arm"] == "left" and result["reached"] is True
    assert result["steps_used"] == len(env.actions) == primitives.checked == 5
    assert result["max_joint_error_rad"] <= HOME_TOL_RAD
    for action in env.actions:
        assert action["left_arm_joint_state"] == start["left"]
        assert action["left_ee_joint_state"] == [0.31]  # the opening it had: a held object stays
        assert action["right_ee_joint_state"] == [1.0]
    assert env.actions[0]["right_arm_joint_state"] == [0.3, 0.2, 0.8, 0.0, 0.0, 0.0]  # it holds
    assert env.joints["right"] == pytest.approx([0.3, 0.2, 0.8, 0.0, 0.0, 0.0])
    assert primitives._last_obs == env.get_obs()
    both = tools.home(primitives, start, lift=False)
    assert both["arm"] == "both" and both["reached"] is True
    assert env.joints["right"] == pytest.approx(start["right"], abs=HOME_TOL_RAD)
    assert "error" in tools.home(primitives, start, arm="up")


def test_home_tool_stops_at_its_own_limit_and_at_the_step_limit():
    start = {arm: list(values) for arm, values in _JointEnv.START.items()}
    far = _JointEnv()
    far.joints = {"left": [3.0] * 6, "right": [3.0] * 6}
    slow = tools.home(_JointPrimitives(far), start, max_steps=2, lift=False)
    assert slow["reached"] is False and slow["steps_used"] == 2
    assert slow["max_joint_error_rad"] > 0.4
    spent = _JointEnv(step_limit=1)
    spent.joints = {"left": [3.0] * 6, "right": [3.0] * 6}
    cut = tools.home(_JointPrimitives(spent), start, lift=False)
    assert cut["reached"] is False and cut["steps_used"] == 1
