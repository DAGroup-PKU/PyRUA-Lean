"""The robot ``robolab_xpl``: RoboDojo's depth primitives on RoboLab's DROID arm.

Everything here needs nothing but numpy: the class, the prompt, the card, the cell, the
kinematics and the gripper's scale.  The simulator side (Isaac Sim / Isaac Lab / RoboLab) needs a
GPU and RoboLab's interpreter and is not exercised here.
"""

from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path

import numpy as np
import pytest

from pyrualean.coder import harness
from pyrualean.coder.hosts import robolab_dojo as host
from pyrualean.coder.hosts import robolab_tools as tools
from pyrualean.coder.hosts.robolab_kinematics import RobolabKinematics, link_frames
from pyrualean.coder.libero_xpl import LiberoDojoRobot
from pyrualean.coder.play import build_prompt
from pyrualean.coder.prompt import TaskCard, api_reference
from pyrualean.coder.robolab_xpl import RobolabDojoRobot
from pyrualean.coder.robots import ROBOTS, get_adapter

KW = dict(max_calls=100)

#: A RoboLab card as the host writes it (BananaInBowlTask, seed 0).
STATION = {
    "body": host.BODY,
    "arms": ["right"],
    "joints": 7,
    "action_step_rad": host.ACTION_STEP_RAD,
    "bases": {"right": [0.0, -0.45, 0.765]},
    "table_top_z": 0.765,
    "gripper": {
        "kind": tools.GRIPPER_KIND,
        "zero_m": tools.GRIP_ZERO_M,
        "span_m": tools.GRIP_SPAN_M,
        "max_m": tools.GRIP_MAX_M,
    },
    "cameras": [
        {
            "name": "cam_head",
            "mount": "fixed",
            "rows": 720,
            "cols": 1280,
            "fov_deg": [104.0, 71.6],
            "left_on_left": True,
        },
        {
            "name": "cam_right_wrist",
            "mount": "right wrist",
            "rows": 720,
            "cols": 1280,
            "fov_deg": [87.6, 56.7],
        },
    ],
    "tip_keep_m": host.TIP_KEEP_M,
    "joint_keep_m": host.JOINT_KEEP_M,
    "judging": "sim",
    "tcp_offset_m": 0.14,
    "tip_offset_m": 0.16,
    "control": None,
    "reach": {
        "heights_m": [0.8, 0.9, 1.0],
        "y_m": {"90": [0.4, 0.4, 0.4], "60": [0.5, 0.5, 0.5], "45": [0.5, 0.5, 0.5]},
    },
}


def _card(robot: str = "robolab_xpl", station: dict | None = None) -> TaskCard:
    return TaskCard(
        suite=host.SUITE,
        task="BananaInBowlTask",
        seed=0,
        task_language="Pick up the banana and place it in the bowl",
        object_names=[],
        images={c: f"/x/card/{c}.png" for c in ("cam_head", "cam_right_wrist")},
        max_env_steps=750,
        robot=robot,
        facts={
            "right arm initial grasp point [x, y, z]": "[0.000, 0.000, 1.000] m",
            "right gripper initial pitch / yaw / roll": "90 / 0 / 0 deg",
            "right gripper opening": "1.00 (1 = open, 0 = closed)",
            "native action budget": "750 (a motion call spends one or more)",
        },
        station=station or STATION,
    )


def _prefix(prompt: str) -> str:
    return prompt[: prompt.index("# Task card")]


def test_the_robot_is_registered_and_its_host_imports_without_a_simulator():
    assert "robolab_xpl" in ROBOTS
    adapter = get_adapter("robolab_xpl")
    assert adapter.robot_cls is RobolabDojoRobot
    assert issubclass(RobolabDojoRobot, LiberoDojoRobot)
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
    assert module.EPISODE_END_OPTION is True


def test_the_robot_has_libero_s_coder_api():
    from pyrualean.coder.harness import check_coder_robot, coder_api_mismatches

    assert coder_api_mismatches(RobolabDojoRobot) == []
    assert check_coder_robot(RobolabDojoRobot) is RobolabDojoRobot
    assert RobolabDojoRobot.ARMS == LiberoDojoRobot.ARMS == ("right",)
    assert RobolabDojoRobot.CAMERAS == LiberoDojoRobot.CAMERAS == ("cam_head", "cam_right_wrist")
    assert api_reference(RobolabDojoRobot) == api_reference(LiberoDojoRobot)


def test_the_coder_prompt_before_the_card_is_the_other_stations_byte_for_byte():
    robolab = build_prompt(_card(), adapter=get_adapter("robolab_xpl"), **KW)
    libero = build_prompt(_card("libero_xpl"), adapter=get_adapter("libero_xpl"), **KW)
    assert _prefix(robolab) == _prefix(libero)
    assert hashlib.sha256(_prefix(robolab).encode()).hexdigest() == harness.CODER_PREFIX_SHA256
    # the same card renders the same for either robot: nothing of the card is robot-specific code
    assert robolab == libero


def test_the_card_states_the_one_arm_the_body_and_the_episode():
    text = build_prompt(_card(), adapter=get_adapter("robolab_xpl"), episode_end="finish", **KW)
    card = text[text.index("# Task card") :]
    assert "Pick up the banana and place it in the bowl" in card
    assert host.BODY in card
    assert harness.CODER_SIM_FINISH_LINE in card
    assert "750 native actions" in card
    assert "arm: 'right', 7 revolute joints" in card
    assert "1280 cols" in card


def test_the_cell_takes_the_task_s_own_horizon_by_default():
    cell = host.Cell(task="BananaInBowlTask", seed=0, max_episode_steps=10000)
    assert (
        cell.max_episode_steps is None
        and cell.tag == "BananaInBowlTask_s0"
        and cell.suite == host.SUITE
    )
    assert host.Cell(task="X", seed=2, max_episode_steps=300).max_episode_steps == 300


def test_the_panda_chain_is_franka_s():
    """The Panda at zero joints: ``panda_link7`` 0.088 m forward, 1.033 m up, pointing down."""

    frames = link_frames([0.0] * 7)
    assert np.allclose(frames[-1][:3, 3], [0.088, 0.0, 1.033], atol=1e-9)
    assert np.allclose(frames[-1][:3, 2], [0.0, 0.0, -1.0], atol=1e-9)


def _kin() -> RobolabKinematics:
    base = np.eye(4)
    base[:3, :3] = np.array(
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    )  # facing canonical +y
    base[:3, 3] = [0.0, -0.45, 0.765]
    tool = np.eye(4)
    tool[:3, :3] = np.column_stack([[0, 0, 1], [1, 0, 0], [0, 1, 0]])
    tool[:3, 3] = [0.0, 0.0, 0.107 + 0.14]
    return RobolabKinematics(base, tool, np.eye(4))


def test_the_solver_reaches_a_pose_on_the_table_and_refuses_one_under_it():
    kin = _kin()
    q0 = np.array([0.0, -math.pi / 5, 0.0, -4 * math.pi / 5, 0.0, 3 * math.pi / 5, 0.0])
    start = kin.fk(q0)
    target = start.copy()
    target[:3, 3] += [0.1, 0.1, -0.1]
    res = kin.best_solution(target, q0)
    assert res.ok and not res.collides
    assert np.linalg.norm(kin.fk(res.q)[:3, 3] - target[:3, 3]) < 0.002
    under = start.copy()
    under[2, 3] = 0.70
    res = kin.best_solution(under, q0)
    assert (not res.ok) or res.collides


def test_the_gripper_scale_runs_from_closed_to_open():
    assert tools.finger_for_opening(1.0) == pytest.approx(0.0, abs=1e-6)
    assert tools.finger_for_opening(0.0) == pytest.approx(math.pi / 4, abs=1e-6)
    targets = [tools.finger_for_opening(r) for r in np.linspace(0, 1, 11)]
    assert all(a >= b for a, b in zip(targets, targets[1:], strict=False))
    assert tools.GRIP_MAX_M == pytest.approx(tools.GRIP_ZERO_M + tools.GRIP_SPAN_M)


#: A RoboLab checkout to read the pick tasks' checks from (``ROBOLAB_SOURCE_ROOT``).
ROBOLAB_TREE = Path(os.environ.get("ROBOLAB_SOURCE_ROOT") or "/nonexistent")


@pytest.mark.skipif(
    not (ROBOLAB_TREE / "robolab" / "tasks" / "benchmark").is_dir(),
    reason="set ROBOLAB_SOURCE_ROOT to a RoboLab checkout to read its task checks",
)
def test_the_pick_tasks_are_robolabs_own():
    from pyrualean.coder import robolab_judging as rlj

    assert rlj.derive(ROBOLAB_TREE) == rlj.PICK_TASKS


def test_robolab_pick_judging_and_oblique_head_camera():
    line = harness.judging_lines("sim", "PickDrillTask", "finish", robot="robolab_xpl")
    assert len(line) == 1 and "0.03 m above the table top" in line[0] and "still held" in line[0]
    assert harness.judging_lines("sim", "BananaInBowlTask", "finish", robot="robolab_xpl") == [
        harness.CODER_SIM_FINISH_LINE
    ]
    # OverShoulderLeftCameraCfg: pos [-0.57, -0.40, 1.421], look [+0.489, +0.628, -0.605] (~38 deg
    # CW)
    ext = [
        [0.789, 0.373, -0.489, -0.57],
        [-0.615, 0.477, -0.628, -0.40],
        [0.0, 0.796, 0.605, 1.421],
        [0.0, 0.0, 0.0, 1.0],
    ]
    fact = host._head_viewpoint_fact(ext)
    assert fact is not None and "left shoulder" in fact and "38 deg clockwise" in fact
