# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""Exercise the mobile host and policy API without a kitchen asset download or GL."""

from __future__ import annotations

import json
import math
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from pyrualean._backend import EpisodeFinished, ToolError
from pyrualean.hosts import robocasa_coder as host
from pyrualean.hosts import robocasa_motion
from pyrualean.hosts.common import capture_steps
from pyrualean.hosts.robocasa_vision import Vision
from pyrualean.hosts.sam3_local import Segmented
from pyrualean.robocasa_coder import RobocasaCoderRobot


class NativeKitchen:
    """Deterministic planar native dynamics, a stationary wrist and bottom-up RGB-D."""

    def __init__(self):
        self.timestep = 0
        self.blocked = False
        self.closed = False
        self.commands = []
        self.position = np.array([0.0, 0.0, 0.7])
        self.yaw = 0.0
        self.fingers = SimpleNamespace(speed=0.2, current_action=np.array([1.0, -1.0]))
        parts = {"Action Dimension": (12,), "right": (0, 6), "right_gripper": (6, 7), "base": (7, 10)}
        robot = SimpleNamespace(
            gripper={"right": self.fingers},
            part_controllers={"base": self, "right": SimpleNamespace(input_ref_frame="world")},
            composite_controller=SimpleNamespace(get_action_info_dict=parts.copy),
        )
        self.robots = [robot]
        self.sim = self
        self.model = SimpleNamespace(
            _model=None,
            mat_shininess=np.array([-1.0, 0.5, 2.0]),
            stat=SimpleNamespace(extent=1.0),
            vis=SimpleNamespace(map=SimpleNamespace(znear=0.5, zfar=2.0)),
            camera_name2id={"robot0_agentview_center": 0, "robot0_frontview": 1, "robot0_eye_in_hand": 2}.__getitem__,
            cam_fovy=[90.0] * 3,
        )
        arm = SimpleNamespace(
            qpos=np.zeros(7), site_xpos=np.array([[0.4, 0.0, 1.2]]),
            site_xmat=np.eye(3)[None], xpos=np.array([[0.4, 0.0, 1.3]]),
        )
        self.data = SimpleNamespace(
            _data=arm, cam_xmat=np.repeat(np.eye(3)[None], 3, axis=0),
            cam_xpos=np.array([[0.0, 0.0, 2.5]] * 3),
        )

    def get_base_pose(self):
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return self.position, np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

    def observation(self):
        gap = 0.002 + 0.038 * (self.fingers.current_action[0] + 1)
        return {
            "robot0_eef_pos": self.data._data.site_xpos[0],
            "robot0_eef_quat": [0, 0, 0, 1],
            "robot0_base_pos": self.position,
            "robot0_base_quat": [0, 0, math.sin(self.yaw / 2), math.cos(self.yaw / 2)],
            "robot0_gripper_qpos": [gap / 2, -gap / 2],
        }

    def reset(self):
        return self.observation()

    def get_ep_meta(self):
        return {"lang": "Put the pan on the stove."}

    def _check_success(self):
        # Fixture state after the action, not the earlier reward in step().
        return self.timestep == 2

    def step(self, action):
        self.commands.append(action.copy())
        self.timestep += 1
        if not self.blocked:
            self.position[:2] += self.get_base_pose()[1][:2, :2] @ action[7:9] * 0.025
            self.yaw += action[9] * math.pi / 20
        self.fingers.current_action += np.array([-1, 1]) * self.fingers.speed * np.sign(action[6])
        self.data.cam_xpos[:, :2] = self.position[:2]
        action[7:10] = 0  # the native controller is allowed to mutate its input slice
        return self.observation(), 0, False, {}

    def render(self, *, camera_name, width, height, depth):
        color = np.empty((height, width, 3), dtype=np.uint8)
        color[..., 0] = np.arange(height)[:, None]
        color[..., 1] = self.timestep
        color[..., 2] = self.model.camera_name2id(camera_name)
        z = np.full((height, width), 2 / 3, dtype=np.float32)
        z[-1, :2] = [0, 1]
        z[-65, 192] = 0.5
        return color, z

    def close(self):
        self.closed = True


@pytest.fixture
def kitchen(monkeypatch, tmp_path):
    env = NativeKitchen()
    monkeypatch.delenv("PYRUALEAN_SAM3_ENDPOINT", raising=False)
    monkeypatch.setenv("MUJOCO_GL", "osmesa")
    monkeypatch.setenv("PYOPENGL_PLATFORM", "osmesa")
    monkeypatch.setitem(
        sys.modules, "robocasa.utils.env_utils", SimpleNamespace(create_env=lambda **kwargs: env)
    )

    def stationary_velocity(model, data, kind, index, output, local):
        output.fill(0)

    def kinematics(model, data, frame, **kwargs):
        mj = SimpleNamespace(mj_objectVelocity=stationary_velocity, mjtObj=SimpleNamespace(mjOBJ_SITE=6))
        return SimpleNamespace(qpos_adr=np.arange(7), site=0, hand=0, mujoco=mj, model=model)

    monkeypatch.setattr(robocasa_motion, "PandaKinematics", kinematics)

    def start(*, budget=100, ending="finish"):
        cell = host.Cell("target", "PickPlaceCounterToStove", 14, max_episode_steps=budget)
        toolkit, _ = host.boot(cell, tmp_path, render="osmesa", episode_end=ending)
        card = host.dump_card(toolkit, cell, tmp_path)
        return env, toolkit, RobocasaCoderRobot(host.make_backend(toolkit)), card

    yield start
    if not env.closed:
        env.close()


def test_native_frames_are_current_but_history_is_per_motion(kitchen, tmp_path):
    frames = []

    def observe(rgb):
        frames.append({name: view[0, 0].tolist() for name, view in rgb.items()})

    with capture_steps(observe):
        env, toolkit, robot, card = kitchen(budget=12)
        assert robot.task() == card.task_language == "Put the pan on the stove."
        assert robot.state().right.eef_pos == (0.4, 0.0, 1.3)
        assert robot.state().right.tcp_pos == (0.4, 0.0, 1.2)
        assert robot.home().steps_used == 0
        drive = robot.move_base(forward=3)
        partial = robot.move_base(lateral=-1)
    assert drive == {"reached": True, "base_pos": pytest.approx([0.25, 0, 0.7]), "steps_used": 10}
    assert partial == {"reached": False, "base_pos": pytest.approx([0.25, -0.05, 0.7]), "steps_used": 2}
    assert frames == [
        {"cam_head": [255, n, 0], "cam_nav": [255, n, 1], "cam_right_wrist": [255, n, 2]}
        for n in range(1, 13)
    ]
    assert robot.image("cam_nav", step=0)[0, 0].tolist() == [255, 0, 1]
    assert robot.image("cam_nav", step=2)[0, 0].tolist() == [255, 10, 1]
    assert robot.state().step == 3 and robot.state().truncated
    assert robot.state(0).base_pos == (0, 0, 0.7) and not robot.state(0).truncated
    with pytest.raises(EpisodeFinished):
        robot.move_base()
    assert toolkit.env_steps() == env.timestep == 12
    assert not toolkit.solved() and toolkit.episode_record() == {"first_solved_step": 2}
    toolkit.close()
    actions = [json.loads(row)["action"] for row in (tmp_path / "native_actions.jsonl").read_text().splitlines()]
    assert [a[7:10] for a in actions] == [[1, 0, 0]] * 10 + [[0, -1, 0]] * 2
    assert [a[-1] for a in actions] == [-1] + [1] * 9 + [-1, 1]


def test_evaluator_stops_at_first_success_including_that_frame(kitchen):
    env, toolkit, robot, _ = kitchen(ending="evaluator")
    timestamps = []
    with capture_steps(lambda images: timestamps.append(int(images["cam_head"][0, 0, 1]))):
        result = robot.move_base(forward=1)
    assert timestamps == [1, 2]
    assert not result["reached"] and result["steps_used"] == 2
    assert toolkit.episode_over() and toolkit.solved()
    with pytest.raises(EpisodeFinished):
        robot.home()
    assert env.timestep == 2
    toolkit.close()


def test_navigation_after_turn_and_stall(kitchen):
    env, toolkit, robot, _ = kitchen()
    robot.move_base(turn=1)
    assert robot.state().base_quat == pytest.approx([0, 0, 2**-0.5, 2**-0.5])
    result = robot.navigate_to([-0.1, 0.0])
    assert result["reached"] and result["base_pos"] == pytest.approx([-0.1, 0, 0.7], abs=0.02)
    assert env.commands[10][7:10] == pytest.approx([0, 1, 0])  # local left is now world -x
    assert robot.navigate_to([-0.1, 0.0])["steps_used"] == 0
    env.blocked = True
    stalled = robot.navigate_to([1.0, 1.0])
    assert not stalled["reached"] and 0 < stalled["steps_used"] < 50
    assert stalled["base_pos"] == result["base_pos"] and not toolkit.episode_over()
    toolkit.close()


def test_rgb_depth_alignment_clipping_and_moving_calibration(kitchen):
    env, toolkit, robot, _ = kitchen()
    assert env.model.mat_shininess.tolist() == [0, 0.5, 1]
    point = robot.back_project(64, 192)
    assert point.xyz == pytest.approx((0.4, 0.4, 1.7)) and point.depth_m == pytest.approx(0.8)
    for col in (0, 1):
        with pytest.raises(ToolError, match="invalid depth"):
            robot.back_project(0, col)
    with pytest.raises(ToolError, match="SAM3"):
        robot.segment("pan")
    robot.move_base(forward=1)
    assert robot.back_project(64, 192).xyz == pytest.approx((0.65, 0.4, 1.7))
    assert robot.camera_meta(step=0)["extrinsic_matrix"][0][3] == 0
    assert robot.camera_meta()["extrinsic_matrix"][0][3] == pytest.approx(0.25)
    toolkit.close()


def test_partial_open_is_held_while_driving(kitchen):
    env, toolkit, robot, _ = kitchen()
    partial = robot.set_gripper("right", robot.OPEN, opening=0.4)
    assert partial.opening == pytest.approx(0.4)
    robot.move_base(forward=1)
    assert robot.state().right.gripper == pytest.approx(0.4)
    assert all(command[6] == 0 for command in env.commands[-10:])
    closed = robot.set_gripper("right", robot.CLOSE)
    assert not closed.holding and closed.opening == pytest.approx(0)
    toolkit.close()


def test_local_support_and_detection_without_valid_depth():
    mask = np.zeros((32, 32), dtype=bool)
    mask[11:21, 8:24] = True
    result = Segmented(True, score=0.8, mask=mask)
    vision = Vision(SimpleNamespace(segment=lambda *args, **kwargs: result))
    pose = np.eye(4)
    pose[2, 3] = 2.0
    meta = {"intrinsic": [[100, 0, 16], [0, 100, 16], [0, 0, 1]], "extrinsic_cam2world": pose}
    rgb = np.zeros((32, 32, 3), dtype=np.uint8)
    depth = np.full(mask.shape, 0.9)
    depth[mask] = 0.7
    vision.update({"cam_head": (rgb, depth, meta)})
    measured = vision.execute("locate", {"text_prompt": "box"})
    assert measured["height_m"] == pytest.approx(0.2)
    assert measured["top_z"] == pytest.approx(1.3) and measured["center_xyz"][2] == pytest.approx(1.2)
    depth[mask] = np.nan
    seen = vision.execute("locate", {"text_prompt": "box"})
    assert seen["found"] and "center_xyz" not in seen and "depth" in seen["geometry_error"]
    assert not vision.execute("segment", {"text_prompt": "box", "min_score": 0.9})["found"]
