# Modified for PyRUA-Skydive simulation support.
"""A scripted LIBERO-shaped backend for the robot classes of the coder API (no simulator).

One arm (``right``), a black bowl and a plate on a table, in the canonical frame (the table top at
z = 0.765).  The backend speaks the coder API's tools: ``move_pose``, ``grip`` and ``home`` change
the scene and answer with the observation envelope of the step they recorded (the tool's own
result at ``log.result``); ``view_env_state``, ``segment``, ``back_project`` and ``locate`` change
nothing and answer with their payload.  The recorded state never says whether the task is solved;
``solved()`` does (the bowl let go of over the plate), and ``episode_record()`` says after how many
native actions it first was.
"""

from __future__ import annotations

import io
import math
from typing import Any

import pytest

ROWS, COLS = 480, 640
TABLE_Z = 0.765
#: The grasp point is this far in front of the hand (``LiberoDojoRobot.TCP_OFFSET``).
TCP_OFFSET = 0.0968
#: Pointing straight down, the fingers side by side along x: ``[w, x, y, z]``.
DOWN = [0.5, -0.5, 0.5, 0.5]
CAMERAS = ("cam_head", "cam_right_wrist")
CALIBRATION = {
    "shape": [ROWS, COLS, 3],
    "has_depth": True,
    "intrinsic_matrix": [[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]],
    "extrinsic_matrix": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 1.6], [0, 0, 0, 1]],
}


class FakeLiberoBackend:
    """One arm, one bowl, one plate.  Success = the bowl let go of over the plate."""

    TASK = "put the black bowl on the plate"
    IMAGE_SIZE = (COLS, ROWS)
    START = (0.0, -0.18, 1.0)
    BASE = (0.0, -0.45, 0.777)
    BOWL = (0.05, -0.05, 0.79)  # centre; 0.05 m tall, 0.12 m across
    PLATE = (0.05, 0.15, 0.77)
    REACH_M = 0.9
    STEP_LIMIT = 300
    READONLY = ("view_env_state", "segment", "back_project", "locate")

    def __init__(self) -> None:
        self.tcp = list(self.START)
        self.opening = 1.0
        self.bowl = list(self.BOWL)
        self.holding = False
        self.truncated = False
        self._solved = False
        self.first_solved_step: int | None = None
        self.frames = 0
        self.cancelled = False
        self.steps: list[dict[str, Any]] = []
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self._record(None, None)

    # -- Backend contract ---------------------------------------------------

    def execute_tool(self, name: str, input_dict: dict[str, Any]) -> Any:
        self.calls.append((name, dict(input_dict)))
        handler = getattr(self, f"_do_{name}", None)
        if handler is None:
            return {"error": f"unknown tool: {name}"}
        failed = False
        if self.cancelled and name not in self.READONLY:
            result: dict[str, Any] = {
                "error": "tool operation interrupted",
                "code": "tool_cancelled",
                "interrupted": True,
            }
            failed = True
        else:
            try:
                result = handler(**input_dict)
            except TypeError as exc:
                result, failed = {"error": f"bad arguments for {name}: {exc}"}, True
            failed = failed or "error" in result
        if name in self.READONLY:
            return result
        self._record({"action": name, **input_dict}, result)
        envelope = self._view(-1)
        if failed:
            for key, value in result.items():
                envelope.setdefault(key, value)
        return envelope

    def solved(self) -> bool:
        return self._solved

    def episode_record(self) -> dict[str, Any]:
        return {"first_solved_step": self.first_solved_step}

    def artifact(self, name: str, step: int = -1) -> bytes:
        if name.endswith(".png"):
            from PIL import Image

            buf = io.BytesIO()
            Image.new("RGB", self.IMAGE_SIZE, (10, 20, 30)).save(buf, format="PNG")
            return buf.getvalue()
        if name.endswith(".npz"):
            import numpy as np

            buf = io.BytesIO()
            np.savez(buf, array=np.zeros((ROWS, COLS, 3), dtype=np.float32))
            return buf.getvalue()
        raise FileNotFoundError(name)

    def env_steps(self) -> int:
        return self.frames

    def cancel(self) -> None:
        self.cancelled = True

    # -- native bookkeeping -------------------------------------------------

    def _spent(self) -> bool:
        return self.frames >= self.STEP_LIMIT

    def _tick(self, n: int) -> int:
        executed = max(0, min(int(n), self.STEP_LIMIT - self.frames))
        self.frames += executed
        return executed

    def _status(self) -> dict[str, int]:
        return {"step": self.frames, "step_limit": self.STEP_LIMIT}

    def _width(self) -> float:
        return round(0.001 + 0.076 * self.opening, 4)

    def _release(self) -> None:
        if not self.holding:
            return
        self.holding = False
        over = math.dist(self.bowl[:2], self.PLATE[:2]) < 0.05
        if over and self.bowl[2] <= self.PLATE[2] + 0.12:
            self._solved = True
            if self.first_solved_step is None:
                self.first_solved_step = self.frames
        self.bowl[2] = (self.PLATE[2] if over else TABLE_Z) + 0.025  # it drops and rests

    def _command(self, gripper: float) -> None:
        if gripper > 0:
            self.opening = 0.3 if self.holding else 0.0
        elif gripper < 0:
            self.opening = 1.0
            self._release()

    # -- the tools that change the scene ------------------------------------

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
        if arm != "right":
            return {"error": "arm must be one of ('right',)"}
        target = [float(v) for v in xyz]
        start = list(self.tcp)
        out: dict[str, Any] = {
            "arm": arm,
            "target_xyz": target,
            "start_xyz": start,
            "ik_error": None,
            "note": None,
            "blocked": False,
        }
        if target[2] < TABLE_Z + 0.015:
            out["ik_error"] = "every way there takes the arm into the table"
            wanted = 0
        elif math.dist(target, self.BASE) > self.REACH_M:
            out["ik_error"] = "out of reach: the pose is too far from the arm's base"
            wanted = 0
        else:
            wanted = int(math.dist(start, target) / 0.025) + 1 if math.dist(start, target) > 1e-9 else 0
        done = self._tick(wanted)
        if wanted and done == wanted:
            self.tcp = list(target)
        elif done:  # the budget ran out on the way
            self.tcp = [a + (b - a) * done / wanted for a, b in zip(start, target, strict=True)]
        if done:
            self._command(float(gripper))
        if self.holding:
            self.bowl = list(self.tcp)
        left = math.dist(self.tcp, target)
        out.update(
            final_xyz=[round(v, 4) for v in self.tcp],
            final_angles={"pitch": 90.0, "yaw": 0.0, "roll": 0.0},
            dist_to_target_m=round(left, 4),
            orientation_error_deg=0.0,
            reached=out["ik_error"] is None and left <= 0.01,
            steps_used=done,
            path=None if out["ik_error"] or not done else ("joint" if path == "joint" else "line"),
        )
        return out

    def _do_grip(self, arm: str, gripper: float, opening: float | None = None) -> dict[str, Any]:
        if arm != "right":
            return {"error": "arm must be one of ('right',)"}
        before = self.opening
        steps = self._tick(3)
        if gripper > 0:
            if not self.holding and math.dist(self.tcp, self.bowl) < 0.03:
                self.holding = True
            self.opening = 0.3 if self.holding else 0.0
        else:
            self.opening = 1.0 if opening is None else float(opening)
            self._release()
        holding = gripper > 0 and self.holding
        return {
            "arm": arm,
            "gripper": "closed" if gripper > 0 else "open",
            "opening": self.opening,
            "opening_before": before,
            "holding": holding,
            "width_m": (self._width() if holding else 0.0) if gripper > 0 else None,
            "steps_used": steps,
            "status": self._status(),
        }

    def _do_home(self, arm: str = "both") -> dict[str, Any]:
        if arm not in ("right", "both"):
            return {"error": "arm must be one of ('right',) or 'both'"}
        far = math.dist(self.tcp, self.START)
        steps = self._tick(int(far / 0.05) + 1 if far > 1e-9 else 0)
        if steps:
            self.tcp = list(self.START)
            if self.holding:
                self.bowl = list(self.tcp)
        error = round(math.dist(self.tcp, self.START), 4)
        return {"arm": arm, "reached": error <= 0.01, "max_joint_error_rad": error, "steps_used": steps}

    # -- the tools that only look -------------------------------------------

    def _do_view_env_state(self, step: int = -1) -> dict[str, Any]:
        return self._view(int(step))

    def _which(self, text_prompt: str) -> tuple[list[float], float, tuple[int, int]] | None:
        prompt = str(text_prompt).lower()
        if "bowl" in prompt:
            return list(self.bowl), 0.8, (240, 300)
        if "plate" in prompt:
            return list(self.PLATE), 0.7, (300, 320)
        return None

    def _do_segment(self, text_prompt: str, camera: str = "cam_head", min_score: float = 0.2) -> dict[str, Any]:
        found = self._which(text_prompt)
        if found is None or found[1] < float(min_score):
            return {"camera": camera, "found": False, "text_prompt": text_prompt}
        _xyz, score, (row, col) = found
        count = 400
        return {
            "camera": camera,
            "found": True,
            "score": score,
            "box_px": [col - 10.0, row - 10.0, col + 10.0, row + 10.0],
            "mask_shape": [ROWS, COLS],
            "mask_moments": [count, row * count, col * count],
            "centroid_rc": [row, col],
        }

    def _do_back_project(self, row: int, col: int, camera: str = "cam_head") -> dict[str, Any]:
        row, col = int(row), int(col)
        if not (0 <= row < ROWS and 0 <= col < COLS):
            return {"error": f"pixel out of range: row 0..{ROWS - 1}, col 0..{COLS - 1}"}
        if (row, col) == (240, 300):
            xyz = [self.bowl[0], self.bowl[1], self.bowl[2] + 0.025]
        else:
            xyz = [(col - COLS / 2) / 1000.0, (ROWS - row) / 1000.0 - 0.2, TABLE_Z]
        return {
            "camera": camera,
            "pixel": [row, col],
            "depth_m": 0.8,
            "world_xyz": [round(float(v), 4) for v in xyz],
        }

    def _do_locate(self, text_prompt: str, camera: str = "cam_head", min_score: float = 0.2) -> dict[str, Any]:
        found = self._which(text_prompt)
        if found is None or found[1] < float(min_score):
            return {"camera": camera, "found": False, "text_prompt": text_prompt}
        xyz, score, centroid = found
        return {
            "camera": camera,
            "found": True,
            "score": score,
            "centroid_rc": list(centroid),
            "area_px": 400,
            "center_xyz": [round(v, 4) for v in xyz],
            "top_z": round(xyz[2] + 0.025, 4),
            "height_m": 0.05,
            "length_m": 0.12,
            "width_m": 0.12,
            "long_axis_deg": 0.0,
            "grasp_yaw": 90.0,
        }

    # -- the record -----------------------------------------------------------

    def _summary(self) -> dict[str, Any]:
        flange = [self.tcp[0], self.tcp[1], self.tcp[2] + TCP_OFFSET]
        state = {
            "right_ee_pose": [*flange, *DOWN],
            "right_tcp_pos": list(self.tcp),
            "right_ee_joint_state": [self.opening],
            "right_arm_joint_state": [0.0, -0.16, 0.0, -2.44, 0.0, 2.23, 0.79],
        }
        return {
            "instruction": self.TASK,
            "cameras": {camera: dict(CALIBRATION) for camera in CAMERAS},
            "state": state,
        }

    def _record(self, command: dict[str, Any] | None, result: dict[str, Any] | None) -> None:
        self.steps.append(
            {
                "state": self._summary(),
                "truncated": bool(self.truncated or self._spent()),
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
            "terminated": False,
            "truncated": record["truncated"],
            "state": record["state"],
            "task_language": self.TASK,
            "log": {"command": record["command"], "result": record["result"]},
        }


class _MobileEnvelopeBackend(FakeLiberoBackend):
    """Same test arm and actions, recorded in the mobile station's native envelope."""

    IMAGE_SIZE = (256, 256)

    def _summary(self) -> dict[str, Any]:
        pose = super()._summary()["state"]
        x, y, z, qw, qx, qy, qz = pose["right_ee_pose"]
        return {
            "instruction": self.TASK,
            "state": {
                "tcp_pos": pose["right_tcp_pos"], "pitch": 90, "yaw": 0, "roll": 0,
                "eef_pos": [x, y, z], "eef_quat": [qx, qy, qz, qw],
                "gripper": self.opening, "joints": pose["right_arm_joint_state"],
                "base_pos": [0, -0.45, 0], "base_quat": [0, 0, 0, 1],
            },
            "cameras": {
                camera: {**CALIBRATION, "shape": [256, 256, 3]}
                for camera in ("cam_head", "cam_nav", "cam_right_wrist")
            },
        }


@pytest.fixture
def station_backend():
    def make(robot: str) -> FakeLiberoBackend:
        return _MobileEnvelopeBackend() if robot == "robocasa_coder" else FakeLiberoBackend()

    return make


@pytest.fixture
def backend() -> FakeLiberoBackend:
    return FakeLiberoBackend()


@pytest.fixture
def robo(backend):
    from pyrualean.libero_xpl import LiberoDojoRobot

    return LiberoDojoRobot(backend)
