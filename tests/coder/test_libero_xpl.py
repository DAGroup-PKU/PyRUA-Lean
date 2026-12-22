"""The robot ``libero_xpl``: RoboDojo's depth primitives on LIBERO's one Panda arm.

The first half needs nothing but numpy (the class, the prompt, the frame, the cell).  The second
half builds a LIBERO-PRO scene and runs the tools on it; it is skipped where LIBERO-PRO, robosuite
or Mesa's EGL are missing.
"""

from __future__ import annotations

import math
import os
import re
from typing import Any

import numpy as np
import pytest

from pyrualean.coder._backend import Ledger
from pyrualean.coder.hosts import libero_dojo as host
from pyrualean.coder.hosts.libero_scene import Frame, site_rotation, suite_steps, virtual_rotation
from pyrualean.coder.libero_xpl import LiberoDojoRobot
from pyrualean.coder.play import build_prompt
from pyrualean.coder.prompt import TaskCard, api_reference
from pyrualean.coder.robodojo_xpl import RobodojoOfficialRobot
from pyrualean.coder.robots import get_adapter

KW = dict(max_calls=100)

#: A LIBERO card as the host writes it (libero_spatial_swap task 0, seed 0).
STATION = {
    "body": "LIBERO's single-arm station: one Panda arm (Franka Robotics) at a table",
    "arms": ["right"],
    "joints": 7,
    "action_step_rad": 0.2,
    "bases": {"right": [0.0, -0.45, 0.777]},
    "table_top_z": 0.765,
    "gripper": {"kind": "parallel two-finger", "zero_m": 0.001, "span_m": 0.076, "max_m": 0.077},
    "cameras": [
        {
            "name": "cam_head",
            "mount": "fixed",
            "rows": 480,
            "cols": 640,
            "fov_deg": [57.8, 45.0],
            "left_on_left": False,
        },
        {
            "name": "cam_right_wrist",
            "mount": "right wrist",
            "rows": 480,
            "cols": 640,
            "fov_deg": [91.3, 75.0],
        },
    ],
    "tip_keep_m": 0.002,
    "joint_keep_m": 0.015,
    "judging": "sim",
    "tcp_offset_m": 0.0968,
    "tip_offset_m": 0.1082,
    "control": host.CONTROL,
    "reach": {
        "heights_m": [0.8, 0.9, 1.0],
        "y_m": {"90": [0.35, 0.36, 0.36], "60": [0.42, 0.44, 0.44], "45": [0.44, 0.46, 0.47]},
    },
}


def _libero_card() -> TaskCard:
    return TaskCard(
        suite="libero_spatial_swap",
        task=0,
        seed=0,
        task_language=(
            "Pick the akita black bowl between the plate and the ramekin and place it on the plate"
        ),
        object_names=[],
        images={c: f"/x/card/{c}.png" for c in ("cam_head", "cam_right_wrist")},
        max_env_steps=220,
        robot="libero_xpl",
        facts={
            "right arm initial grasp point [x, y, z]": "[-0.000, 0.002, 1.038] m",
            "right gripper initial pitch / yaw / roll": "87 / 180 / 0 deg",
            "right gripper opening": "1.00 (1 = open, 0 = closed)",
            "native action budget": "220 (a motion call spends one or more)",
        },
        station=STATION,
    )


def _dojo_card() -> TaskCard:
    return TaskCard(
        suite="arx_x5",
        task="stack_blocks",
        seed=0,
        task_language="Stack the three blocks.",
        object_names=[],
        images={c: f"/x/card/{c}.png" for c in ("cam_head", "cam_left_wrist", "cam_right_wrist")},
        max_env_steps=550,
        robot="robodojo_xpl",
        facts={},
    )


def _prefix(prompt: str) -> str:
    return prompt[: prompt.index("# Task card")]


def _prompts() -> tuple[str, str]:
    dojo = build_prompt(_dojo_card(), adapter=get_adapter("robodojo_xpl"), **KW)
    libero = build_prompt(_libero_card(), adapter=get_adapter("libero_xpl"), **KW)
    return dojo, libero


# -- the class and the prompt -------------------------------------------------------------------


def test_the_robot_is_registered_and_its_host_imports_without_a_simulator():
    adapter = get_adapter("libero_xpl")
    assert adapter.robot_cls is LiberoDojoRobot
    assert issubclass(LiberoDojoRobot, RobodojoOfficialRobot)
    module = adapter.host_module()
    for name in (
        "Cell",
        "add_cell_args",
        "add_boot_args",
        "cell_from_args",
        "boot_options",
        "boot",
        "dump_card",
        "make_backend",
    ):
        assert hasattr(module, name), name


def test_the_robot_has_the_coder_api():
    from pyrualean.coder.harness import check_coder_robot, coder_api_mismatches

    assert coder_api_mismatches(LiberoDojoRobot) == []
    assert check_coder_robot(LiberoDojoRobot) is LiberoDojoRobot
    assert LiberoDojoRobot.ARMS == ("right",)
    assert LiberoDojoRobot.CAMERAS == ("cam_head", "cam_right_wrist")


def test_the_coder_prompt_before_the_card_is_robodojos_byte_for_byte():
    """Everything before the task card is the coder harness's frozen text (version 3), the same
    bytes as RoboDojo's: the single-arm paragraph is in it, nothing of LIBERO's is."""

    import hashlib

    from pyrualean.coder import harness

    dojo, libero = _prompts()
    assert _prefix(libero) == _prefix(dojo)
    assert harness.CODER_VERSION == 3
    assert hashlib.sha256(_prefix(libero).encode()).hexdigest() == harness.CODER_PREFIX_SHA256
    assert harness.CODER_SINGLE_ARM_PARAGRAPH in _prefix(libero)
    assert api_reference(LiberoDojoRobot) == api_reference(RobodojoOfficialRobot)


def test_the_card_states_the_one_arm_and_the_episode():
    card = build_prompt(_libero_card(), adapter=get_adapter("libero_xpl"), **KW)
    card = card[card.index("# Task card") :]
    lines = card.splitlines()
    from pyrualean.coder import harness

    # build_prompt's default protocol is finish: the evaluator judges the scene when finish is
    # called
    assert lines[2] == harness.CODER_SIM_FINISH_LINE
    assert harness.coder_card_version() == harness.CODER_CARD_VERSION
    # the evaluator protocol (card version 3): the evaluator ends a solved episode at once
    evaluator = build_prompt(
        _libero_card(), adapter=get_adapter("libero_xpl"), episode_end="evaluator", **KW
    )
    assert "an episode still running is not solved" in evaluator
    assert harness.coder_card_version("evaluator") == 3
    assert evaluator.replace(
        harness.CODER_SIM_JUDGED_LINE, harness.CODER_SIM_FINISH_LINE
    ) == build_prompt(_libero_card(), adapter=get_adapter("libero_xpl"), **KW)
    assert "one Panda arm (Franka Robotics)" in lines[3]
    assert lines[4].startswith("  - arm: 'right', 7 revolute joints; operational-space control")
    assert lines[5] == "  - base (m): right [0.000, -0.450, 0.777]; above the table top: 0.012"
    assert lines[6].startswith("  - gripper: parallel two-finger;")
    assert "'left'" not in card and "cam_left_wrist" not in card
    assert (
        "  - cameras: cam_head (fixed, the whole table, facing the robot, so the robot's left "
        "(negative x) "
        "is on the image's right, 58 x 45 deg); cam_right_wrist (on the right gripper" in card
    )
    assert (
        "- budgets: 220 native actions (a motion call spends one or more), 100 `python` calls"
        in card
    )
    assert "- table top: z = 0.765 m" in card


def test_a_card_whose_instruction_says_left_or_right_says_whose():
    """LIBERO's left and right are its head camera's (agentview faces the robot): a card whose
    instruction uses either word says so; one that does not, says nothing about it."""

    from dataclasses import replace

    card = _libero_card()
    plain = build_prompt(card, adapter=get_adapter("libero_xpl"), **KW)
    assert "left and right in the task instruction" not in plain
    facts = dict(card.facts)
    facts["left and right in the task instruction"] = host.LEFT_RIGHT_FACT
    sided = replace(card, task_language="put the white mug on the left plate", facts=facts)
    text = build_prompt(sided, adapter=get_adapter("libero_xpl"), **KW)
    assert (
        "- left and right in the task instruction: as the head camera's image shows them; "
        "cam_head faces "
        "the robot, so the instruction's left is the robot's right (positive x)" in text
    )
    assert host._SIDES.search("put the white mug on the left plate")
    assert not host._SIDES.search("Pick the akita black bowl and place it on the plate")
    assert host._FRONT_BACK.search("Push the plate to the front of the stove")
    assert host._FRONT_BACK.search("place it in the back compartment of the caddy")
    assert not host._FRONT_BACK.search("Pick the akita black bowl and place it on the plate")
    fb_facts = dict(card.facts)
    fb_facts["front and back in the task instruction"] = host.FRONT_BACK_FACT
    fb_text = build_prompt(replace(card, facts=fb_facts), adapter=get_adapter("libero_xpl"), **KW)
    assert "front is closer to the camera (bottom of the image, larger y" in fb_text


# -- the robot class over a fake backend ----------------------------------------------------------


def _raw(opening: float = 1.0) -> dict[str, Any]:
    return {
        "right_ee_pose": [0.0, 0.007, 1.135, 0.514, 0.485, 0.486, -0.514],
        "right_tcp_pos": [0.0, 0.0015, 1.0383],
        "right_ee_joint_state": [opening],
        "right_arm_joint_state": [0.0, -0.161, 0.0, -2.445, 0.0, 2.227, 0.785],
    }


class FakeBackend:
    """Answers the state tool with a LIBERO envelope and records every other call."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def _envelope(
        self, payload: dict[str, Any] | None = None, tool: str | None = None
    ) -> dict[str, Any]:
        return {
            "step": 0,
            "task_language": "put the bowl on the plate",
            "terminated": False,
            "truncated": False,
            "state": {"state": _raw(), "instruction": "put the bowl on the plate", "cameras": {}},
            "log": {"tool": tool, "result": payload or {}},
        }

    def execute_tool(self, name: str, input_dict: dict[str, Any]) -> Any:
        self.calls.append((name, dict(input_dict)))
        if name == "view_env_state":
            return self._envelope()
        if name == "home":
            return self._envelope(
                {
                    "arm": input_dict["arm"],
                    "reached": True,
                    "max_joint_error_rad": 0.004,
                    "steps_used": 3,
                },
                name,
            )
        if name == "grip":
            return self._envelope(
                {
                    "gripper": "closed",
                    "opening": 0.3,
                    "holding": True,
                    "width_m": 0.0238,
                    "steps_used": 9,
                },
                name,
            )
        return {"error": f"no tool {name}"}

    def solved(self) -> bool:
        return False

    def artifact(self, name: str, step: int = -1) -> bytes:
        raise KeyError(name)

    def env_steps(self) -> int | None:
        return 0

    def cancel(self) -> None:
        pass


@pytest.fixture
def robo() -> LiberoDojoRobot:
    return LiberoDojoRobot(FakeBackend(), ledger=Ledger())


def test_the_state_has_one_arm(robo):
    state = robo.state()
    assert state.left is None
    assert state.right.tcp_pos == pytest.approx((0.0, 0.0015, 1.0383))
    assert state.arm("right") is state.right
    assert len(state.right.joints) == 7
    with pytest.raises(ValueError, match=re.escape("('right',)")):
        state.arm("left")


def test_an_arm_it_does_not_have_is_refused_before_anything_is_sent(robo):
    for call in (
        lambda: robo.move_to([0.0, 0.0, 1.0], arm="left"),
        lambda: robo.set_gripper("left", robo.CLOSE),
        lambda: robo.home("left"),
    ):
        with pytest.raises(ValueError, match=re.escape("('right'")):
            call()
    assert all(name == "view_env_state" for name, _ in robo._backend.calls)


def test_home_both_and_set_gripper_reach_the_tools(robo):
    assert robo.home().reached
    assert robo._backend.calls[-1] == ("home", {"arm": "both"})
    grip = robo.set_gripper("right", robo.CLOSE)
    assert grip.holding and grip.width_m == pytest.approx(0.0238)


def test_a_camera_it_does_not_have_is_refused(robo):
    with pytest.raises(ValueError, match="cam_right_wrist"):
        robo.locate("the bowl", camera="cam_left_wrist")
    with pytest.raises(ValueError):
        robo.show("cam_left_wrist")


def test_there_is_no_done_and_no_success_field(robo):
    assert not hasattr(robo, "done")
    assert robo._reported_success() is False


# -- the frame and the cell -----------------------------------------------------------------------


def test_the_frame_turns_libero_into_the_canonical_axes():
    frame = Frame.of([-0.66, 0.0, 0.912], np.eye(3), 0.90)
    assert frame.point([-0.66, 0.0, 0.90]) == pytest.approx([0.0, -0.45, 0.765])
    # ahead of the robot (LIBERO's +x) is canonical +y; its left (+y) is canonical -x
    assert frame.point([-0.16, 0.0, 0.90]) == pytest.approx([0.0, 0.05, 0.765])
    assert frame.point([-0.66, 0.2, 0.90]) == pytest.approx([-0.2, -0.45, 0.765])
    p = np.array([0.1, -0.2, 1.1])
    assert frame.point_libero(frame.point(p)) == pytest.approx(p)
    assert frame.base_c == pytest.approx([0.0, -0.45, 0.777])


def test_the_gripper_frame_and_the_site_frame_are_one_rotation_apart():
    rng = np.random.default_rng(0)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    q *= np.sign(np.linalg.det(q))
    assert site_rotation(virtual_rotation(q)) == pytest.approx(q)
    assert np.linalg.det(virtual_rotation(q)) == pytest.approx(1.0)
    # the gripper frame's x is the site's z: the pointing direction
    assert virtual_rotation(q)[:, 0] == pytest.approx(q[:, 2])


def test_the_episode_budget_is_the_suites_standard_horizon():
    assert suite_steps("libero_spatial_swap") == 220
    assert suite_steps("libero_object_swap") == 280
    assert suite_steps("libero_goal_swap") == 300
    assert suite_steps("libero_10_swap") == 520
    assert host.Cell("libero_10_swap", 3, 1).max_episode_steps == 520
    # pyrualean coder play's default (10000) means "not given"; anything else is kept
    assert host.Cell("libero_goal_swap", 0, 0, max_episode_steps=10000).max_episode_steps == 300
    assert host.Cell("libero_goal_swap", 0, 0, max_episode_steps=150).max_episode_steps == 150
    with pytest.raises(ValueError):
        suite_steps("robocasa")


# -- on the simulator -----------------------------------------------------------------------------


def _sim_ready() -> str | None:
    for module in ("liberopro", "robosuite", "mujoco"):
        try:
            __import__(module)
        except Exception:  # noqa: BLE001 - any import failure means no simulator here
            return f"{module} is not importable"
    if not os.path.exists("/usr/share/glvnd/egl_vendor.d/50_mesa.json"):
        return "no Mesa EGL vendor file (CPU rendering)"
    return None


sim = pytest.mark.skipif(_sim_ready() is not None, reason=str(_sim_ready()))


@pytest.fixture(scope="module")
def toolkit(tmp_path_factory):
    if _sim_ready() is not None:
        pytest.skip(str(_sim_ready()))
    out = tmp_path_factory.mktemp("libero")
    tk, _ = host.boot(host.Cell("libero_spatial_swap", 0, 0, max_episode_steps=1000), out)
    yield tk
    tk.close()


@pytest.fixture
def live(toolkit) -> LiberoDojoRobot:
    return LiberoDojoRobot(host.make_backend(toolkit), ledger=Ledger())


@sim
def test_the_scene_is_in_the_canonical_frame(toolkit):
    scene = toolkit.scene
    assert scene.frame.table_z == pytest.approx(0.90, abs=1e-3)
    assert scene.frame.base_c == pytest.approx([0.0, -0.45, 0.777], abs=1e-3)
    start = scene.tcp_pose()
    assert start[2, 3] == pytest.approx(1.038, abs=0.005)
    from pyrualean.coder.hosts import robodojo_kinematics as rk

    pitch, yaw, roll = rk.angles(start[:3, :3])
    assert pitch == pytest.approx(86.75, abs=0.5) and abs(roll) < 1.0
    # the table under the camera's middle pixel is at the canonical surface
    view = scene.view("cam_head")
    from pyrualean.coder.hosts.libero_scene import world_map

    assert world_map(view)[240, 320][2] == pytest.approx(0.765, abs=0.004)


@sim
def test_the_head_camera_is_agentview_facing_the_robot(toolkit, live):
    """The head camera is LIBERO's agentview (libero_scene.HEAD_CAMERA): it faces the robot, so the
    robot's left (negative x) is on the image's right, the far side of the table at the bottom,
    and LIBERO's instructions' left and right are the image's."""

    from pyrualean.coder.hosts.libero_scene import HEAD_CAMERA, world_map

    assert HEAD_CAMERA == "agentview"
    view = toolkit.scene.view("cam_head")
    points = world_map(view)
    table = np.abs(points[..., 2] - 0.765) < 0.004
    rows, cols = np.nonzero(table)
    xs = points[rows, cols, 0]
    assert np.corrcoef(cols, xs)[0, 1] < -0.9  # further right in the image = further to negative x
    ys = points[rows, cols, 1]
    assert np.corrcoef(rows, ys)[0, 1] > 0.9  # further down in the image = further from the robot
    head = host.station_of(toolkit).cameras[0]
    assert head.name == "cam_head" and head.left_on_left is False
    assert live.camera_meta("cam_head")["extrinsic_matrix"] == view["extrinsic_matrix"]


@sim
def test_the_card_of_a_sided_instruction_carries_the_left_right_line(tmp_path):
    tk, _ = host.boot(host.Cell("libero_10", 4, 40), tmp_path)
    try:
        card = host.dump_card(tk, host.Cell("libero_10", 4, 40), tmp_path)
        assert "left plate" in card.task_language
        assert card.facts["left and right in the task instruction"] == host.LEFT_RIGHT_FACT
    finally:
        tk.close()


@sim
def test_the_station_is_the_one_the_card_test_uses(toolkit):
    station = host.station_of(toolkit).to_json()
    for key in (
        "body",
        "arms",
        "joints",
        "table_top_z",
        "gripper",
        "judging",
        "control",
        "tip_keep_m",
        "joint_keep_m",
    ):
        assert station[key] == STATION[key], key
    assert station["bases"]["right"] == pytest.approx(STATION["bases"]["right"], abs=1e-3)
    assert [c["fov_deg"] for c in station["cameras"]] == [c["fov_deg"] for c in STATION["cameras"]]
    assert station["reach"] == STATION["reach"]


@sim
def test_move_to_arrives_within_robodojos_tolerance(live):
    start = live.state().right
    target = [start.tcp_pos[0] + 0.08, start.tcp_pos[1] + 0.05, start.tcp_pos[2] - 0.10]
    move = live.move_to(target, pitch=90, yaw=30)
    assert move.reached and move.ik_error is None and not move.blocked
    assert move.dist_to_target_m < 0.005 and move.orientation_error_deg < 2.0
    assert move.path == "line" and 5 < move.steps_used < 60


@sim
def test_an_unreachable_pose_is_refused_without_moving(live):
    before = live.state().right.tcp_pos
    move = live.move_to([0.0, 1.2, 0.9])
    assert not move.reached and move.steps_used == 0
    assert move.ik_error.startswith("out of reach")
    assert live.state().right.tcp_pos == pytest.approx(before, abs=1e-4)
    into = live.move_to([0.0, 0.0, 0.70], pitch=90)
    assert not into.reached and "table" in into.ik_error


@sim
def test_an_empty_close_holds_nothing_and_an_open_reads_open(live):
    closed = live.set_gripper("right", live.CLOSE)
    assert not closed.holding and closed.opening < 0.01 and closed.width_m == 0.0
    opened = live.set_gripper("right", live.OPEN)
    assert opened.opening > 0.95


@sim
def test_home_comes_back_to_the_starting_joints(live, toolkit):
    live.move_to([0.1, 0.05, 0.95], pitch=70)
    for _ in range(3):
        if live.home().reached:
            break
    q = np.asarray(live.state().right.joints)
    assert np.max(np.abs(q - toolkit.scene.start_joints)) <= 0.01


@sim
def test_replaying_the_native_actions_rebuilds_the_state(tmp_path):
    """A fresh scene of the same cell given the recorded native actions is in the same state (the
    recovery from a crashed simulator).  Physics replays exactly on calm motions; a long motion can
    drift by numerical noise (at the 1e-3 rad level after some 50 actions), so a recovery is near,
    not always bit-exact."""

    from pyrualean.coder.hosts.libero_scene import LiberoScene

    tk, _ = host.boot(host.Cell("libero_spatial_swap", 0, 0, max_episode_steps=1000), tmp_path)
    try:
        robo = LiberoDojoRobot(host.make_backend(tk), ledger=Ledger())
        start = robo.state().right.tcp_pos
        robo.move_to([start[0] + 0.08, start[1] + 0.05, start[2] - 0.10], pitch=90, yaw=30)
        robo.set_gripper("right", robo.CLOSE)
        robo.set_gripper("right", robo.OPEN)
        scene = tk.scene
        again = LiberoScene("libero_spatial_swap", 0, 0, max_env_steps=1000)
        try:
            again.replay(scene.actions)
            assert again.steps == scene.steps
            assert np.asarray(again.data.qpos) == pytest.approx(
                np.asarray(scene.data.qpos), abs=1e-6
            )
        finally:
            again.close()
    finally:
        tk.close()


@sim
def test_back_project_and_camera_meta_agree(live):
    point = live.back_project(240, 320)
    assert point.xyz[2] == pytest.approx(0.765, abs=0.004)
    meta = live.camera_meta("cam_head")
    k, pose = np.asarray(meta["intrinsic_matrix"]), np.asarray(meta["extrinsic_matrix"])
    # the camera looks down its own -z (RoboDojo's convention): the point lies ahead of it
    cam = np.linalg.inv(pose) @ np.array([*point.xyz, 1.0])
    assert cam[2] < 0
    col = k[0, 0] * cam[0] / -cam[2] + k[0, 2]
    row = -k[1, 1] * cam[1] / -cam[2] + k[1, 2]
    assert (row, col) == pytest.approx((240, 320), abs=1.0)
    assert math.isclose(point.depth_m, -cam[2], abs_tol=1e-3)


@sim
def test_no_result_carries_a_success_flag(live, toolkit):
    envelope = toolkit.execute_tool("view_env_state", {"step": -1})
    assert envelope["terminated"] is False
    payload = toolkit.execute_tool("grip", {"arm": "right", "gripper": -1})["log"]["result"]
    assert not {"success", "terminated", "done", "solved"} & set(payload)
    assert toolkit.execute_tool("grip", {"arm": "left", "gripper": 1})["log"]["result"][
        "error"
    ].startswith("arm must be one of ('right',)")
    with pytest.raises(ValueError):
        live.set_gripper("right", live.CLOSE, opening=0.5)  # an opening goes with an open


@sim
def test_a_crashed_episode_resumes_from_its_action_log(tmp_path):
    """The toolkit writes every native action to ``native_actions.jsonl``; a host booted with
    ``replay_actions`` of that file starts where the first episode was."""

    first, _ = host.boot(host.Cell("libero_goal_swap", 1, 0), tmp_path / "a")
    try:
        robo = LiberoDojoRobot(host.make_backend(first), ledger=Ledger())
        start = robo.state().right.tcp_pos
        robo.move_to([start[0] - 0.05, start[1] + 0.06, start[2] - 0.08])
        robo.set_gripper("right", robo.CLOSE)
        log = tmp_path / "a" / "native_actions.jsonl"
        assert sum(1 for _ in log.open()) == first.scene.steps > 0
        again, _ = host.boot(
            host.Cell("libero_goal_swap", 1, 0), tmp_path / "b", replay_actions=str(log)
        )
        try:
            assert again.scene.steps == first.scene.steps
            assert again.scene.joints() == pytest.approx(first.scene.joints(), abs=1e-6)
            assert (tmp_path / "b" / "native_actions.jsonl").read_text() == log.read_text()
        finally:
            again.close()
    finally:
        first.close()


@sim
def test_under_finish_libero_steps_on_past_its_predicate(tmp_path, monkeypatch):
    """The finish protocol on the real scene: LIBERO's predicate holds (stood in for: this test does
    not solve a task) and the episode runs on; robosuite takes further actions (it refuses a step
    only past its horizon), the first action after which it held is noted, and the scene is judged
    when the policy has finished.  Under the evaluator protocol the same scene ends at once."""

    for protocol in ("finish", "evaluator"):
        tk, _ = host.boot(
            host.Cell("libero_spatial_swap", 0, 0, max_episode_steps=1000),
            tmp_path / protocol,
            episode_end=protocol,
        )
        try:
            scene = tk.scene
            assert scene.end_on_success is (protocol == "evaluator")
            monkeypatch.setattr(scene.rs, "_check_success", lambda: True)
            taken = sum(bool(scene.act([0, 0, 0, 0, 0, 0, -1])) for _ in range(3))
            backend = host.make_backend(tk)
            assert backend.episode_record() == {"first_solved_step": 1}
            if protocol == "finish":
                assert taken == 3 and not scene.over() and not backend.solved()
                backend.conclude()
                assert backend.solved() and backend.episode_over() and scene.act([0] * 7) is False
            else:
                assert taken == 1 and scene.over() and backend.solved()
        finally:
            tk.close()
