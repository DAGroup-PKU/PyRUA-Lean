"""Actual Coder classes and observation envelopes; no policy server or simulator required."""

import base64
import inspect
import io
import json
import struct
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from pyrualean._backend import EpisodeFinished
from pyrualean.harness import DEFAULT_STATIONS, ROBODOJO_ARX_X5, render_card
from pyrualean.prompt import TaskCard, _public_members, api_reference
from pyrualean.robots import ROBOTS, get_adapter
from pyrualean.skydive import SkydiveRuntime
from pyrualean.skydive.runtime import _fit_session_context
from pyrualean.skydive.sim_pipe import SimPipe, send_feedback, send_instruction

DUAL = {"robotwin_xpl", "robodojo_xpl"}
TASKS = {
    "libero_xpl": 0,
    "robotwin_xpl": "click_bell",
    "robodojo_xpl": "stack_blocks",
    "robolab_xpl": "PickDrillTask",
    "robocasa_coder": "KettleBoiling",
}


def station_card(robot):
    # Synthetic geometry for the fixed stations; the judging rules are the host's own.
    cls = get_adapter(robot).robot_cls
    station = ROBODOJO_ARX_X5
    if robot != "robodojo_xpl":
        station = replace(station, body=robot, judging="sim")
    if robot == "robocasa_coder":
        station = DEFAULT_STATIONS[robot]
    elif robot not in DUAL:
        station = replace(
            station,
            arms=("right",),
            joints=7,
            bases={"right": (0.0, -0.45, 0.765)},
            cameras=tuple(c for c in station.cameras if c.name in cls.CAMERAS),
        )
    return TaskCard(
        suite="test",
        task=TASKS[robot],
        seed=480 if robot == "robocasa_coder" else 7,
        robot=robot,
        object_names=[],
        task_language="把杯子放在桌上。",
        max_env_steps=300,
        station=station.to_json(),
        facts={"right gripper opening": "1.00 (1 = open, 0 = closed)"},
    )


def _pipe():
    pipe = SimPipe("unused")
    pipe.process = SimpleNamespace(stdin=io.BytesIO())
    return pipe


def _events(pipe):
    data = io.BytesIO(pipe.process.stdin.getvalue())
    while header := data.read(8):
        tag, length = struct.unpack(">4sI", header)
        assert tag == b"EVNT" and 0 < length <= 7_500
        yield json.loads(data.read(length))


def _dispatch(runtime, **command):
    pipe = _pipe()
    host = runtime.dispatch(dict(command_id="test", command=command), pipe)
    ack, packet = _events(pipe)
    assert ack == {"type": "sim.result", "command_id": "test", "succeeded": host["succeeded"]}
    assert packet["type"] == "input.text.append"
    wire = json.loads(packet["text"])
    assert wire["command_id"] == "test" and wire["status"] == host["status"]
    assert "command" not in wire and "task" not in wire["state"]
    return host, wire


@pytest.mark.parametrize("robot", ROBOTS)
def test_native_surface_and_card_fit_in_full(robot, station_backend):
    backend = station_backend(robot)
    cls = get_adapter(robot).robot_cls
    runtime = SkydiveRuntime(cls(backend))
    methods = set(_public_members(cls)) - {"image", "show", "artifact", "world_map"}
    expected = {
        "task", "state", "camera_meta", "segment", "back_project", "locate", "move_to", "set_gripper", "home",
    }
    if robot == "robocasa_coder":
        expected.update({"navigate_to", "move_base"})
    assert set(runtime.tools) == methods == expected
    assert "done" in cls.ABSENT_MEMBERS and not hasattr(runtime.robo, "done")
    for name, bound in runtime.tools.items():
        if name != "task":
            assert inspect.signature(bound) == inspect.signature(getattr(runtime.robo, name))
    _, wire = _dispatch(runtime, type="computer.text", text="robo.task()")
    assert wire["results"][0] == {"method": "task", "value": backend.TASK}
    _, wire = _dispatch(runtime, type="computer.text", text="camera_meta(step=0)")
    if robot == "robocasa_coder":
        assert wire["results"][0]["value"]["shape"] == [256, 256, 3]
        assert wire["state"]["base_pos"] == [0, -0.45, 0] and wire["state"]["base_quat"] == [0, 0, 0, 1]
    else:
        assert wire["results"][0]["value"]["shape"] == [480, 640, 3]
    for source in ("done()", "robo.image()", "robo.show()", "artifact('cam_head.png')", "task(1)"):
        _, wire = _dispatch(runtime, type="computer.text", text=source)
        assert wire["status"] == "ERROR" and not wire["results"]
    card = station_card(robot)
    prompt = runtime.instruction(card=card, max_turns=40)
    assert api_reference(cls) in prompt and render_card(card, max_calls=None) in prompt
    assert "computer.text" in prompt and "max_calls=1" in prompt and "BLOCKED" in prompt
    assert ("Q/A" in prompt) == (robot in DUAL)
    assert all(f"{camera}={rect}" in prompt for camera, rect in runtime.hud.slots.items())
    assert _fit_session_context(prompt) == prompt and len(prompt.encode()) <= 29_500
    pipe = _pipe()
    count = send_instruction(pipe, prompt)
    packets = list(_events(pipe))
    assert len(packets) == count > 1
    assert all(msg["type"] == "input.text.append" for msg in packets)
    assert "".join(p["text"] for p in packets) == prompt


@pytest.mark.parametrize("robot", ROBOTS)
def test_keys_reach_the_native_host_with_coder_signs(robot, station_backend, monkeypatch):
    backend = station_backend(robot)
    runtime = SkydiveRuntime(get_adapter(robot).robot_cls(backend))
    expected = {"E": ("right", -1), "D": ("right", 1)}
    if robot in DUAL:
        # conftest's one-arm simulator has one servo. Route either side to it while
        # observing the original, unmodified command at the native tools boundary.
        grip = backend._do_grip
        monkeypatch.setattr(backend, "_do_grip", lambda arm, gripper: grip("right", gripper))
        expected.update(Q=("left", -1), A=("left", 1))
    else:
        for key in "QA":
            _, wire = _dispatch(runtime, type="computer.press", key=key)
            assert wire["status"] == "ERROR" and not wire["results"]
        assert not backend.frames
    for key, (arm, sign) in expected.items():
        _, wire = _dispatch(runtime, type="computer.press", key=key)
        assert [v for k, v in backend.calls if k == "grip"][-1] == {"arm": arm, "gripper": sign}
        value = wire["results"][0]["value"]
        assert value["arm"] == arm
        assert (value["commanded"], value["opening"]) == (("open", 1) if sign == -1 else ("closed", 0))
    _, home = _dispatch(runtime, type="computer.press", key="H")
    assert home["results"][0]["value"]["arm"] == ("both" if robot in DUAL else "right")
    _, state = _dispatch(runtime, type="computer.press", character="s")
    assert state["results"][0]["method"] == "state"
    assert state["state"]["step"] == len(expected) + 1


def test_keep_is_move_only_and_partial_open_requires_minus_one(robo, backend):
    runtime = SkydiveRuntime(robo)
    for args in ("0", "1, opening=.25", "-1, opening=0", "-1, opening=1.1"):
        _, reply = _dispatch(runtime, type="computer.text", text=f"set_gripper('right', {args})")
        assert reply["status"] == "ERROR" and not backend.frames
    for source in ("set_gripper('right', -1, opening=.25)", "move_to([0,0,.9])"):
        _, reply = _dispatch(runtime, type="computer.text", text=source)
        assert reply["succeeded"] and reply["state"]["right"]["gripper"] == 0.25
    assert next(args for k, args in backend.calls if k == "move_pose")["gripper"] == 0
    for source, step in (("state()", 2), ("state(0)", 0)):
        _, reply = _dispatch(runtime, type="computer.text", text=source)
        assert reply["results"][0]["value"]["step"] == step
    assert reply["state"]["step"] == 2


@pytest.mark.parametrize("robot", ROBOTS)
def test_click_uses_rendered_camera_and_native_row_col(robot, station_backend, monkeypatch):
    backend = station_backend(robot)
    runtime = SkydiveRuntime(get_adapter(robot).robot_cls(backend))
    if robot == "robocasa_coder":
        cameras = ("cam_head", "cam_nav", "cam_right_wrist")
    elif robot in DUAL:
        cameras = ("cam_head", "cam_left_wrist", "cam_right_wrist")
    else:
        cameras = ("cam_head", "cam_right_wrist")
    assert runtime.hud.cameras == cameras
    shape = {"robolab_xpl": (720, 1280), "robocasa_coder": (256, 256)}.get(robot, (480, 640))
    shapes = dict.fromkeys(cameras, shape)
    monkeypatch.setattr(runtime.robo, "image", lambda c, step: np.zeros((*shapes[c], 3), np.uint8))
    runtime.frame()
    samples = [("cam_head", 30, 44), ("cam_right_wrist", 711, 107)]
    if len(cameras) == 3:
        samples = [("cam_head", 237, 703), (cameras[1], 720, 0), ("cam_right_wrist", 891, 360)]
    for camera, x, y in samples:
        left, top, w, h = runtime.hud.slots[camera]
        rows, cols = shapes[camera]
        row, col = int((y - top + 0.5) * rows / h), int((x - left + 0.5) * cols / w)
        _, reply = _dispatch(runtime, type="computer.click", x=x, y=y)
        assert ("back_project", {"camera": camera, "row": row, "col": col}) in backend.calls
        assert reply["results"][0]["value"]["pixel"] == [row, col]
        assert reply["xyz_m"] == pytest.approx([(col - 320) / 1000, (480 - row) / 1000 - 0.2, 0.765])


@pytest.mark.parametrize("bad", ["home()", "robo.state()", "set_gripper(x)", "done()", "home(); home(); home(); home()", "task(0)"])
def test_multiple_calls_never_run_even_a_valid_prefix(robo, backend, bad):
    runtime = SkydiveRuntime(robo)
    _, wire = _dispatch(runtime, type="computer.text", text=f"set_gripper('right', -1); {bad}")
    assert wire["status"] == "ERROR" and not wire["succeeded"]
    assert not wire["results"] and not runtime.calls and backend.frames == 0


@pytest.mark.parametrize(
    "outcome, status",
    [
        ({"reached": False}, "MISSED"),
        ({"blocked": True, "reached": False}, "BLOCKED"),
        ({"error": "motion failed"}, "ERROR"),
        (ValueError("bad motion"), "ERROR"),
        (EpisodeFinished("timeout"), "TRUNCATED"),
        ({"truncated": True}, "TRUNCATED"),
        ({"success": True}, "SUCCESS"),
        ({"done": True}, "SUCCESS"),
    ],
)
def test_serial_feedback_reports_native_outcome(robo, outcome, status):
    runtime = SkydiveRuntime(robo)

    def motion():
        robo.set_gripper("right", -1)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    runtime.tools["home"] = motion
    _dispatch(runtime, type="computer.text", text="state()")
    _, wire = _dispatch(runtime, type="computer.text", text="home()")
    assert wire["status"] == status and wire["state"]["step"] == 1
    assert runtime.calls == {"state": 1, "home": 1}
    assert runtime.stopped == (status in {"TRUNCATED", "SUCCESS"})
    if isinstance(outcome, EpisodeFinished):
        assert wire["episode_finished"] == "timeout"
    if isinstance(outcome, BaseException):
        assert wire["results"] == []


def test_empty_closure_and_missed_perception_stop_at_current_step(robo):
    runtime = SkydiveRuntime(robo)
    for source, expected in (("set_gripper('right',1)", "EMPTY"), ("segment('absent')", "MISSED")):
        _, reply = _dispatch(runtime, type="computer.text", text=source)
        assert reply["status"] == expected and reply["state"]["step"] == 1
    assert runtime.calls == {"set_gripper": 1, "segment": 1}


@pytest.mark.parametrize("flag", ["success", "done"])
def test_state_preserves_all_progress_and_stops_without_leaking_host_verdict(robo, monkeypatch, flag):
    state = robo.state

    def snapshot(step=-1):
        latest = state(step)
        return {
            **vars(latest),
            flag: latest.step == 1,
            "task_progress": {"x": [1 / 3, None]},
            "station_progress": {"fraction": np.float64(2 / 3), "pending": False},
        }

    monkeypatch.setattr(robo, "state", snapshot)
    runtime = SkydiveRuntime(robo)
    raw, wire = _dispatch(runtime, type="computer.text", text="set_gripper('right',-1)")
    assert [r["method"] for r in wire["results"]] == ["set_gripper"]
    assert wire["state"][flag] and wire["state"]["task_progress"] == {"x": [0.3333, None]}
    assert wire["state"]["station_progress"] == {"fraction": 0.6667, "pending": False}
    assert raw["state"]["station_progress"]["fraction"] == 2 / 3


def test_host_end_between_calls_and_standalone_finish(robo, backend):
    runtime = SkydiveRuntime(robo, should_stop=lambda: backend.frames > 0)
    _, wire = _dispatch(runtime, type="computer.text", text="set_gripper('right',-1)")
    assert runtime.stopped and [v["method"] for v in wire["results"]] == ["set_gripper"]
    _, rejected = _dispatch(runtime, type="computer.text", text="home()")
    assert rejected["status"] == "ERROR" and runtime.calls == {"set_gripper": 1}
    _, end = _dispatch(runtime, type="computer.text", text="finish(status='stuck', summary='not reached')")
    assert end["succeeded"] and runtime.finish == {"status": "stuck", "summary": "not reached"}
    assert "finish" not in runtime.tools


def test_oversize_line_keeps_unicode_quotes_and_newlines():
    pipe = _pipe()
    text = "first\r\n" + '世界"\\\t' * 4200 + "\n\nlast"
    send_instruction(pipe, text)
    chunks = [e["text"] for e in _events(pipe)]
    assert len(chunks) > 2 and all(0 < len(c.encode()) <= 7_500 for c in chunks)
    assert "".join(chunks) == text


def test_cursor_and_ink_do_not_move_the_robot(backend):
    runtime = SkydiveRuntime(get_adapter("libero_xpl").robot_cls(backend))
    _, moved = _dispatch(runtime, type="computer.move", x={"relative": -20}, y={"absolute": 800})
    assert moved["cursor"] == [620, 719]
    _, ink = _dispatch(runtime, type="computer.ink")
    assert ink["state"]["step"] == 0
    assert not runtime.calls and backend.frames == 0 and not runtime.stopped


def test_feedback_with_escaped_unicode_round_trips_in_bounded_packets():
    pipe = _pipe()
    report = {"command_id": '测"' * 160, "results": ['门"\\\n' * 4800]}
    send_feedback(pipe, report)
    parts = [json.loads(event["text"]) for event in _events(pipe)]
    assert len(parts) > 1
    for i, part in enumerate(parts):
        assert part["type"] == "pyrua.result.part" and part["command_id"] == report["command_id"]
        assert (part["index"], part["count"]) == (i, len(parts))
    assert json.loads(b"".join(base64.b64decode(p["base64"]) for p in parts)) == report


def test_session_context_keeps_task_and_serial_rules_at_utf8_boundary(backend):
    runtime = SkydiveRuntime(get_adapter("libero_xpl").robot_cls(backend))
    prompt = "参考\n" * 10_000 + runtime.instruction("打开门。")
    context = _fit_session_context(prompt)
    assert len(context.encode()) <= 29_500
    assert prompt.endswith(context) and context.endswith("Task: 打开门。")
    assert "computer.text" in context and "max_calls=1" in context and "BLOCKED" in context
    assert _fit_session_context("机" * 10_000) == "机" * (29_500 // 3)
