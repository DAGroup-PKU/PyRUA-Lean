"""The images seen during a Coder motion, without a simulator or a policy server."""

from __future__ import annotations

import importlib.util
from contextvars import Context
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from pyrualean.hosts import robodojo_native, robolab_scene, robotwin_native
from pyrualean.hosts.common import capture_steps
from pyrualean.hosts.xpolicylab_bridge import BridgeEnv

SINGLE = ("cam_head", "cam_right_wrist")
DUAL = ("cam_head", "cam_left_wrist", "cam_right_wrist")


def _sibling(name: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_libero_renders_only_in_scope_and_restores_the_outer_capture():
    scene, world = _sibling("test_episode_end")._libero_scene(end_on_success=True, solved_from=5)
    scene.rows, scene.cols = 2, 3
    renders = []

    def render(*, camera_name, width, height, depth):
        renders.append(world["n"])
        assert not depth
        image = np.empty((height, width, 3), dtype=np.uint8)
        image[..., 0] = world["n"]
        image[..., 1] = {"agentview": 10, "robot0_eye_in_hand": 20}[camera_name]
        image[..., 2] = np.arange(height)[:, None]  # bottom row first
        return image

    scene.sim = SimpleNamespace(render=render)
    action = [0] * 7
    outer, inner = [], []
    scene.act(action)
    with capture_steps(outer.append):
        scene.act(action)
        with pytest.raises(RuntimeError, match="interrupt"), capture_steps(inner.append):
            scene.act(action)
            raise RuntimeError("interrupt")
        Context().run(scene.act, action)
        scene.act(action)
        assert not scene.act(action)  # solved, no further physical step

    assert renders == [2, 2, 3, 3, 5, 5]
    assert scene.first_solved_step == len(scene.actions) == 5
    assert [tuple(frame) for frame in outer] == [SINGLE, SINGLE]
    assert inner[0]["cam_head"][0, 0].tolist() == [3, 10, 1]
    assert outer[0]["cam_right_wrist"][0, 0].tolist() == [2, 20, 1]
    assert outer[1]["cam_head"][-1, 0].tolist() == [5, 10, 0]


def test_robolab_reads_the_latest_batched_rgb_without_depth_or_calibration():
    scene = object.__new__(robolab_scene.RobolabScene)
    scene.limit, scene.steps, scene.actions = 3, 0, []
    scene.solved, scene.concluded, scene._success_terms = False, False, []
    scene.finger_target = 0.0
    scene.torch = SimpleNamespace(
        tensor=lambda data, *, dtype, device: np.asarray(data, dtype=dtype), float32=np.float32
    )
    sensors = {}

    def step(action):
        for index, name in enumerate(("over_shoulder_left_camera", "wrist_cam")):
            rgba = np.zeros((1, 2, 3, 4), dtype=np.uint8)
            rgba[0, 0, 0] = (action[0, 0], index, 42, 255)
            sensors[name] = SimpleNamespace(data=SimpleNamespace(output={"rgb": rgba}))

    scene.env = SimpleNamespace(device="cpu", step=step, scene=sensors)
    frames = []
    with capture_steps(frames.append):
        scene.act([1] * 7)
        scene.act([2] * 7)
    scene.act([3] * 7)
    assert [tuple(frame) for frame in frames] == [SINGLE, SINGLE]
    for step_no, frame in enumerate(frames, start=1):
        for index, image in enumerate(frame.values()):
            assert image.shape == (2, 3, 3) and image.dtype == np.uint8
            assert image[0, 0].tolist() == [step_no, index, 42]


def test_robodojo_captures_each_grip_step_not_the_initial_or_tool_records(tmp_path):
    scene = _sibling("test_robodojo_xpl").Scene([], step_limit=3)
    pixels = []

    def observe(frame):
        assert tuple(frame) == DUAL
        pixels.append([image[0, 0].tolist() for image in frame.values()])

    with capture_steps(observe):
        toolkit = robodojo_native.NativeToolkit(scene, None, tmp_path)
        out = toolkit.execute_tool("grip", {"arm": "right", "gripper": 1})
        toolkit.execute_tool("view_env_state", {})
    assert out["step"] == 1 and out["truncated"]
    assert out["log"]["result"]["steps_used"] == scene.step_count == 3
    assert pixels == [[[cam, step, 0] for cam in range(3)] for step in (1, 2, 3)]


def test_robotwin_captures_in_camera_order_even_on_the_last_native_action():
    client = _sibling("test_robotwin_xpl").FakeClient([], step_lim=3)
    client.vision = dict(reversed(client.vision.items()))
    rig = robotwin_native.Rig(client)
    observed = []

    def observe(frame):
        assert tuple(frame) == DUAL
        observed.append((client.count, [int(image[0, 0, 0]) for image in frame.values()]))

    with capture_steps(observe):
        assert rig.run(np.zeros((5, 14))) == 3
        assert rig.run(np.zeros((1, 14))) == 0
    assert observed == [(step, [200, 190, 180]) for step in (1, 2, 3)]


def test_a_bridge_verdict_without_an_observation_does_not_repeat_the_last_frame(tmp_path, monkeypatch):
    monkeypatch.setenv("PYRUALEAN_EPISODE_END", "evaluator")
    dojo = _sibling("test_robodojo_xpl")
    scene = dojo.Scene([])
    bridge, _, thread = dojo._episode(dojo.TaskEnv(scene, step_lim=10, solved_at=3))
    observed = []
    try:
        toolkit = robodojo_native.NativeToolkit(BridgeEnv(bridge), None, tmp_path)
        with capture_steps(lambda frame: observed.append(int(frame["cam_head"][0, 0, 1]))):
            toolkit.execute_tool("grip", {"arm": "right", "gripper": 1})
    finally:
        bridge.finish()
        thread.join(5.0)
    assert scene.step_count == 3 and bridge.over["success"]
    assert observed == [1, 2]
