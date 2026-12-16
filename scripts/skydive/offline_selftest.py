# Copyright 2026 PyRUA-Lean Contributors. Licensed under the Apache License, Version 2.0.
"""Exercise both native robots and the real freefall RTC loopback, entirely on CPU."""

from __future__ import annotations

import argparse
import json
import os
from contextlib import closing, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from pyrualean.hosts import robodojo_kinematics as kin
from pyrualean.hosts.robodojo_native import NativeBackend, NativeToolkit
from pyrualean.hosts.robotwin_dojo_tools import FINGER_OPEN_M
from pyrualean.hosts.robotwin_native import RobotwinBackend, RobotwinToolkit
from pyrualean.robodojo_xpl import RobodojoOfficialRobot
from pyrualean.robotwin_xpl import RobotwinXplRobot
from pyrualean.skydive.hud_canvas import i420
from pyrualean.skydive.runtime import SkydiveRuntime
from pyrualean.skydive.sim_pipe import SimPipe, send_instruction

# Parallel cameras see the same block through different columns at a depth of 1 m.
_COLUMNS = {"cam_head": 78, "cam_left_wrist": 88, "cam_right_wrist": 68}
_SURFACE = [0.07, 0.12, 0.84]


class _Scene:
    """Calibrated RGB-D, color segmentation and an ideal joint drive (no simulator service)."""

    def __init__(self, twin: bool):
        self.twin = twin
        self.table = 0.74 if twin else kin.TABLE_Z
        self.steps, self.limit = 0, 300
        self.blocked = False
        self.vision = {}
        for channel, (camera, col) in enumerate(_COLUMNS.items()):
            rgb = np.zeros((96, 128, 3), dtype=np.uint8)
            rgb[:, :, channel] = 175
            depth = np.full(rgb.shape[:2], 1.84 - self.table)
            block = np.s_[20:29, col - 5 : col + 6]
            rgb[block] = (0, 255, 0)
            depth[block] = 1.0
            pose = np.eye(4)
            pose[0, 3], pose[2, 3] = (78 - col) / 200, 1.84
            self.vision[camera] = {
                "color": rgb,
                "depth": depth,
                "shape": rgb.shape,
                "intrinsic_matrix": [[200, 0, 64], [0, 200, 48], [0, 0, 1]],
                "extrinsic_matrix": pose,
            }
        self.joints = {}
        for arm in kin.ARMS:
            self.joints[f"{arm}_arm_joint_state"] = [0.0] * 6
            self.joints[f"{arm}_ee_joint_state"] = [1.0]
        self._capture()

    def _capture(self):
        state = self.joints.copy()
        measured = {}
        for arm in kin.ARMS:
            q = state[f"{arm}_arm_joint_state"]
            if self.twin:
                (opening,) = state[f"{arm}_ee_joint_state"]
                measured[f"{arm}_arm"] = q
                measured[f"{arm}_fingers"] = [opening * FINGER_OPEN_M] * 2
            else:
                pose = kin.fk(arm, q)
                state[f"{arm}_ee_pose"] = [*pose[:3, 3], *kin.quat_wxyz(pose[:3, :3])]
        self.obs = {
            "state": state,
            "vision": self.vision,
            "instruction": "Measure the green block.",
            "additional_info": {"pyrualean": {**self.get_status(), "measured": measured}},
        }

    def get_obs(self):
        return self.obs

    def get_status(self):
        return {"step": self.steps, "step_limit": self.limit}

    def episode_over(self):
        return self.steps >= self.limit

    def step(self, action):
        if not self.blocked:
            self.joints = action
        self.steps += 1
        self._capture()
        return self.obs, 0.0, self.episode_over(), {"status": self.get_status()}

    def segment(self, image, *, text_prompt, min_score):
        mask = (image[:, :, 1] == 255) & (text_prompt == "green")
        return SimpleNamespace(found=bool(mask.any()), mask=mask, score=1.0, box=None)


@contextmanager
def native_robot(home: Path, *, twin: bool):
    """Yield a native RoboDojo or RoboTwin XPL robot and its CPU scene."""
    scene = _Scene(twin)
    toolkit = RobotwinToolkit if twin else NativeToolkit
    with closing(toolkit(scene, scene, home)) as tools:
        if twin:
            robot = RobotwinXplRobot(RobotwinBackend(tools))
        else:
            robot = RobodojoOfficialRobot(NativeBackend(tools))
        yield robot, scene


def _expect(actual, expected):
    if actual != expected:
        raise AssertionError(f"expected {expected!r}, got {actual!r}")


def _display(pipe, runtime, frame):
    image = runtime.frame()
    if frame % 2:
        pipe.frame(image.tobytes(), b"RGB3")
        head_luma = 61
    else:
        # Change the head probe at (416, 312) so even a correctly numbered
        # acknowledgement cannot hide a stale picture from the other format.
        image.paste((255, 255, 255), (384, 280, 448, 344))
        head_luma = 235
        pipe.frame(i420(image), b"I420")
    packet = pipe.read()
    _expect((packet["kind"], packet["frame"]), ("frame", frame))
    # The fourth probe, at (640, 672), must now see the main camera, not a footer.
    _expect(len(packet["luma"]), 4)
    np.testing.assert_allclose(packet["luma"], [head_luma, 104, 33, 61], atol=8)


def _exchange(pipe, runtime, frame, command, status):
    seq = runtime.turns + 1
    cid = f"c{seq}"
    update = {"op": "ready", "command_id": cid, "command": command}
    # Repeat ready: a delivery retry must not execute a motion twice.
    pipe.event(
        {
            "type": "computer.commands",
            "batch_seq": seq,
            "updates": [{"op": "begin", "command_id": cid}, update, update],
        }
    )
    _expect(pipe.read()["kind"], "received")
    action = pipe.read()
    _expect((action["kind"], action["command_id"], action["frame"]), ("action", cid, frame))
    _expect(action["command"], command)
    sent = runtime.dispatch(action, pipe)

    # sim.result completes the pending command in Rust. Inspect both returned
    # SCTP events, not just the Python return value or the local submission.
    packets = [pipe.read() for _ in range(3)]
    _expect(sorted(p["kind"] for p in packets), ["event", "event", "submitted"])
    events = {p["event"]["type"]: p["event"] for p in packets if p["kind"] == "event"}
    (ack,) = events["computer.command.results"]["results"]
    text = events["input.text.append"]
    _expect(text["source"], "typed")
    reply = json.loads(text["text"])
    _expect((sent["robot"], sent["frame"]), (runtime.name, frame))
    _expect(reply["type"], "pyrua.result")
    _expect(reply["state"]["step"], sent["state"]["step"])
    _expect([r["method"] for r in reply["results"]], [r["method"] for r in sent["results"]])
    _expect("profile" in reply, False)
    ok = status == "SUCCESS"
    _expect((reply["command_id"], reply["status"], reply["succeeded"]), (cid, status, ok))
    _expect((ack["command_id"], ack["status"]), (cid, "succeeded" if ok else "failed"))
    _expect(runtime.turns, seq)
    return reply


def exercise(pipe, robot, scene):
    """Drive one fresh native robot over RTC and return its verified command count."""
    runtime = SkydiveRuntime(robot)
    prompt = runtime.instruction()
    count = send_instruction(pipe, prompt)
    received = []
    for _ in range(count * 2):
        packet = pipe.read()
        if packet["kind"] == "event":
            _expect(packet["event"]["type"], "input.text.append")
            received.append(packet["event"]["text"])
        else:
            _expect(packet["kind"], "submitted")
    _expect(len(received), count)
    _expect("".join(received), prompt)
    print(f"{robot.NAME}: {len(prompt.encode())} prompt bytes in {count} verified SCTP events")
    _display(pipe, runtime, 1)
    start = robot.state().right.tcp_pos

    def issue(method, status="SUCCESS", **fields):
        kind = "text" if "text" in fields else "press" if "key" in fields else "click"
        command = {"type": f"computer.{kind}", **fields}
        step, before = runtime.state["step"], scene.steps
        reply = _exchange(pipe, runtime, step + 1, command, status)
        motion = method in ("move_to", "set_gripper", "home")
        # Each motion records one observation, but may consume many native actions.
        _expect(reply["state"]["step"], step + int(motion))
        _expect(reply["state"]["step"], robot.state().step)
        if method is None:
            _expect(reply["results"], [])
            _expect(scene.steps, before)
            return
        (result,) = reply["results"]
        _expect(result["method"], method)
        value = result["value"]
        _expect(scene.steps - before, value["steps_used"] if motion else 0)
        if motion and not runtime.stopped:
            _display(pipe, runtime, step + 2)
        if method == "back_project":
            np.testing.assert_allclose(reply["xyz_m"], _SURFACE)
            _expect(value["xyz"], reply["xyz_m"])
        return value

    for camera, col in _COLUMNS.items():
        x, y = runtime.hud.regions[camera].screen(24, col)
        point = issue("back_project", x=x, y=y)
        _expect((point["camera"], point["pixel"]), (camera, [24, col]))
    issue("back_project", text="back_project(24, 78)")
    mask = issue("segment", text="robo.segment('green')")
    _expect((mask["centroid"], mask["area_px"]), ([24, 78], 99))
    obj = issue("locate", text="locate('green')")
    np.testing.assert_allclose(obj["center_xyz"], [0.07, 0.12, (scene.table + 0.84) / 2], atol=5e-5)
    issue("segment", "MISSED", text="segment('purple')")
    issue(None, "ERROR", x={"relative": 1, "absolute": 12}, y=0)
    issue(None, "ERROR", text="home(); home(); home(); home(); home()")
    issue(None, "ERROR", text="segment('green'); home()")
    issue(None, "ERROR", text="set_gripper('right', 0)")
    _expect((scene.steps, runtime.state["step"]), (0, 0))

    for arm, close, open_ in (("left", "a", "q"), ("right", "d", "e")):
        for sign, key in ((1, close), (-1, open_)):
            status, command, opening = ("EMPTY", "closed", 0.0) if sign == 1 else ("SUCCESS", "open", 1.0)
            grip = issue("set_gripper", status, key=key)
            _expect((grip["arm"], grip["commanded"], grip["opening"]), (arm, command, opening))
            _expect((grip["step"], runtime.state[arm]["gripper"]), (scene.steps, opening))
    issue("set_gripper", "EMPTY", text="set_gripper('right', +1)")
    issue("set_gripper", text="set_gripper('right', -1)")
    move = "move_to([0.1, -0.05, 0.9], pitch=90, gripper=0)"
    scene.blocked = True
    _expect(issue("move_to", "BLOCKED", text=move)["blocked"], True)
    scene.blocked = False
    _expect(issue("move_to", text=move)["reached"], True)
    np.testing.assert_allclose(runtime.state["right"]["tcp_pos"], [0.1, -0.05, 0.9], atol=0.001)
    home = issue("home", key="h")
    _expect((home["arm"], home["reached"]), ("both", True))
    state = issue("state", key="s")
    np.testing.assert_allclose(state["right"]["tcp_pos"], start, atol=5e-5)
    if not scene.twin:
        # RoboDojo reads its remaining budget on each action; RoboTwin latches it at boot.
        scene.limit = scene.steps + 1
        issue("set_gripper", "TRUNCATED", key="d")
        _expect((runtime.stopped, runtime.state["truncated"]), (True, True))
    return runtime.turns


def main():
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--binary", type=Path, default=root / "third_party/skydive-freefall/target/release/freefall"
    )
    parser.add_argument("--timeout", type=int, default=30, help="seconds per loopback session")
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    binary = args.binary.resolve()
    if not binary.is_file():
        parser.error("build freefall and freefall-rtc or pass --binary /path/to/freefall")

    for twin in (False, True):
        with (
            TemporaryDirectory(prefix="skydive-") as home,
            native_robot(Path(home), twin=twin) as (robot, scene),
            # The loopback and its RTC worker need no inherited config or authentication.
            patch.dict(os.environ, {"HOME": home}, clear=True),
            SimPipe(binary, loopback=True, timeout=args.timeout) as pipe,
        ):
            turns = exercise(pipe, robot, scene)
            print(f"{robot.NAME}: RGB3 + I420 decoded, {turns} SCTP commands verified")


if __name__ == "__main__":
    main()
