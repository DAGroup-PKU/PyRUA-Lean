"""RoboTwin under the coder harness: RoboDojo's depth API field for field, the scene in the
canonical
frame, the station on the card, nothing that says the task is solved, and the same prompt as
RoboDojo's up to the task card.  No simulator: the fake RoboTwin client of ``test_robotwin_xpl``
(boxes on a table seen by pinhole cameras with depth)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from dataclasses import fields
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

from pyrualean.coder import harness  # noqa: E402
from pyrualean.coder import robodojo as dojo  # noqa: E402
from pyrualean.coder._backend import EpisodeFinished, Ledger  # noqa: E402
from pyrualean.coder.hosts import robotwin_kinematics as kin  # noqa: E402
from pyrualean.coder.hosts import robotwin_native as native  # noqa: E402
from pyrualean.coder.hosts import xpolicylab_robotwin as host  # noqa: E402
from pyrualean.coder.play import build_prompt  # noqa: E402
from pyrualean.coder.prompt import TaskCard  # noqa: E402
from pyrualean.coder.robodojo_xpl import RobodojoOfficialRobot  # noqa: E402
from pyrualean.coder.robots import get_adapter  # noqa: E402
from pyrualean.coder.robotwin_xpl import RobotwinXplRobot  # noqa: E402


def _sibling(name: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


twin = _sibling("test_robotwin_xpl")
TABLE = twin.TABLE
BLOCK = twin.BLOCK


@pytest.fixture(autouse=True)
def _frame():
    kin.configure(table_z=TABLE)
    yield
    kin.configure(table_z=0.74)


def _toolkit(tmp_path: Path, canonical: bool = True, **kwargs):
    client = twin.FakeClient([BLOCK], **kwargs)
    toolkit = native.RobotwinToolkit(
        client, twin.FakeSam3(client.masks), tmp_path, canonical=canonical
    )
    return toolkit, client


def _robot(toolkit):
    return RobotwinXplRobot(native.RobotwinBackend(toolkit), ledger=Ledger())


# -- the API ---------------------------------------------------------------------------------


def test_robotwins_robot_has_robodojos_depth_api():
    assert harness.coder_api_mismatches(RobotwinXplRobot) == []
    assert harness.check_coder_robot(RobotwinXplRobot) is RobotwinXplRobot  # driven through itself
    assert (
        RobotwinXplRobot.CODER_CLASS is None
        and harness.coder_robot_class(RobotwinXplRobot) is RobotwinXplRobot
    )
    for cls in RobotwinXplRobot.RESULT_TYPES:
        assert cls in RobodojoOfficialRobot.RESULT_TYPES  # the very same classes
    assert RobotwinXplRobot.ABSENT_MEMBERS == {"done", "world_map"}


# -- the canonical frame ---------------------------------------------------------------------


def test_the_scene_is_moved_into_the_canonical_frame(tmp_path):
    toolkit, client = _toolkit(tmp_path)
    shift = toolkit.shift
    assert toolkit.native_table_z == pytest.approx(TABLE, abs=5e-4)
    assert kin.TABLE_Z == toolkit.table_z == pytest.approx(0.765)
    assert kin.FRAME_OFFSET == shift.offset
    assert shift.offset[2] == pytest.approx(0.765 - toolkit.native_table_z)
    mid = [(kin.BASES["left"][0][i] + kin.BASES["right"][0][i]) / 2 for i in (0, 1)]
    assert mid == pytest.approx([0.0, -0.45], abs=1e-9)
    # an object measured through the moved cameras is where the shift puts it
    out = toolkit.execute_tool("locate", {"text_prompt": "red block"})
    want = np.asarray(shift.point(BLOCK.center))
    assert out["center_xyz"] == pytest.approx(want.tolist(), abs=0.004)
    assert out["top_z"] == pytest.approx(0.765 + 0.05, abs=0.002)
    assert out["height_m"] == pytest.approx(0.05, abs=0.003)  # heights above the table do not move
    table = toolkit.execute_tool("back_project", {"row": 230, "col": 20})
    assert table["world_xyz"][2] == pytest.approx(0.765, abs=0.003)
    # the recorded camera poses are the moved ones
    head = toolkit.state.records[0]["cameras"]["cam_head"]["extrinsic_matrix"]
    assert np.asarray(head) == pytest.approx(shift.pose(twin.CAMERAS["cam_head"][1]), abs=1e-5)
    # a target given in the canonical frame is reached there, and the joints that reach it put
    # the grasp point at the same place of RoboTwin's own frame
    target = (want + [0.0, 0.0, 0.12]).tolist()
    moved = toolkit.execute_tool("move_pose", {"xyz": target, "arm": "right", "pitch": 90})
    result = moved["log"]["result"]
    assert result["reached"] and result["final_xyz"] == pytest.approx(target, abs=0.01)
    q = client.q["right"]
    canonical_tcp = kin.tcp(kin.fk("right", q))
    kin.configure(table_z=TABLE)  # RoboTwin's own frame, the same joints
    native_tcp = kin.tcp(kin.fk("right", q))
    assert canonical_tcp - native_tcp == pytest.approx(np.asarray(shift.offset), abs=1e-9)
    assert native_tcp == pytest.approx(np.asarray(BLOCK.center) + [0.0, 0.0, 0.12], abs=0.01)


def test_robotwins_own_frame_stays_unless_the_canonical_one_is_asked_for(tmp_path):
    kin.configure(table_z=0.765, offset=(-0.0047, -0.031, 0.028))  # an earlier canonical episode
    toolkit, _client = _toolkit(tmp_path, canonical=False)
    assert toolkit.shift is None and kin.FRAME_OFFSET == (0.0, 0.0, 0.0)
    assert kin.BASES == kin.NATIVE_BASES and toolkit.table_z == pytest.approx(TABLE, abs=5e-4)
    state = toolkit.state.records[0]["state"]
    assert state["right_ee_pose"][:3] == pytest.approx(kin.fk("right", [0.0] * 6)[:3, 3])
    card = host.dump_card(toolkit, host.Cell("demo_randomized", "lift_block", 100000), tmp_path)
    assert card.station is None
    assert card.facts["table surface height (this scene)"] == f"z = {toolkit.table_z:.3f} m"


# -- what a program reads ----------------------------------------------------------------------


def test_every_result_is_robodojos_field_for_field(tmp_path):
    toolkit, client = _toolkit(tmp_path)
    robo = _robot(toolkit)
    state = robo.state()
    assert type(state) is dojo.State and type(state.left) is dojo.ArmState and not state.truncated
    # RoboTwin's own frame has the left grasp point at (-0.3008, -0.1688, 0.942) (test_robotwin_xpl)
    assert state.left.tcp_pos == pytest.approx(
        toolkit.shift.point((-0.3008, -0.1688, 0.942)), abs=5e-4
    )
    meta = robo.camera_meta("cam_head")
    assert (
        set(meta) == {"shape", "intrinsic_matrix", "extrinsic_matrix", "has_depth"}
        and meta["has_depth"]
    )
    sight = robo.locate("red block")
    assert type(sight) is dojo.ObjectPose and not hasattr(sight, "views") and sight.note is None
    assert sight.center_xyz == pytest.approx(toolkit.shift.point(BLOCK.center), abs=0.004)
    assert type(robo.segment("red block")) is dojo.Segment
    rows, cols = np.nonzero(client.masks[twin.BACKGROUND["cam_head"]])
    point = robo.back_project(int(np.median(rows)), int(np.median(cols)))
    assert type(point) is dojo.WorldPoint and not hasattr(point, "surface")
    assert point.xyz[2] > 0.765 + 0.004
    missing = robo.locate("blue cup")
    assert type(missing) is dojo.ObjectPose and not missing.found
    move = robo.move_to([*sight.center_xyz[:2], sight.top_z + 0.08], arm="right", pitch=90)
    assert type(move) is dojo.Move and move.reached
    client.block["right"] = 0.025
    grip = robo.set_gripper("right", robo.CLOSE)
    assert type(grip) is dojo.Gripper and grip.holding
    home = robo.home("right")
    assert type(home) is dojo.Home
    # the same field names as RoboDojo's depth robot, type for type
    for ours, theirs in zip(
        RobotwinXplRobot.RESULT_TYPES, RobodojoOfficialRobot.RESULT_TYPES, strict=True
    ):
        assert [f.name for f in fields(ours)] == [f.name for f in fields(theirs)]


def test_the_end_of_an_episode_says_nothing_about_success(tmp_path):
    toolkit, client = _toolkit(tmp_path)
    robo = _robot(toolkit)
    robo.move_to([0.1, -0.05, 0.765 + 0.15], arm="right", pitch=90)
    client.bridge.over = {"success": True}  # the client ends the episode: its predicate held
    robo.set_gripper("right", robo.CLOSE)
    assert robo.state().truncated and robo._reported_success()  # the host still reads the verdict
    with pytest.raises(EpisodeFinished) as ended:
        robo.set_gripper("right", robo.OPEN)
    assert ended.value.reason == "truncated"
    with pytest.raises(AttributeError, match="there is no robo.done"):
        _ = robo.done


# -- the card and the prompt -------------------------------------------------------------------


def test_the_coder_card_and_the_prompt(tmp_path):
    toolkit, _client = _toolkit(tmp_path)
    cell = host.Cell("demo_randomized", "lift_block", 100000)
    card = host.dump_card(toolkit, cell, tmp_path)
    assert "table surface height (this scene)" not in card.facts
    on_disk = json.loads((tmp_path / "card.json").read_text())
    assert on_disk["station"] == card.station
    station = harness.Station.from_json(card.station)
    assert station.body == kin.BODY and station.arms == ("left", "right") and station.joints == 6
    assert station.table_top_z == pytest.approx(0.765) and station.judging == "sim"
    assert station.grip_span_m == pytest.approx(0.0884) and station.grip_max_m == pytest.approx(
        0.0884
    )
    assert (station.tcp_offset_m, station.tip_offset_m) == (0.145, 0.156)
    assert station.action_step_rad == 0.15
    mid = [(station.bases["left"][i] + station.bases["right"][i]) / 2 for i in (0, 1)]
    assert mid == pytest.approx([0.0, -0.45], abs=1e-9)
    assert station.bases["left"][2] - 0.765 == pytest.approx(
        0.782 - toolkit.native_table_z, abs=1e-9
    )
    assert [c.name for c in station.cameras] == ["cam_head", "cam_left_wrist", "cam_right_wrist"]
    assert station.cameras[0].left_on_left is True and station.cameras[0].rows == twin.H
    card = TaskCard.from_json(tmp_path / "card.json")
    text = build_prompt(card, adapter=get_adapter("robotwin_xpl"), max_calls=100)
    head, tail = text.split("# Task card")
    # before the task card: RoboDojo's coder prompt, byte for byte
    assert hashlib.sha256(head.encode()).hexdigest() == harness.CODER_PREFIX_SHA256
    assert (
        head
        == build_prompt(_robodojo_card(), adapter=get_adapter("robodojo_xpl"), max_calls=100).split(
            "# Task card"
        )[0]
    )
    lines = ("# Task card" + tail).splitlines()
    assert lines[1] == "- task instruction (authoritative): 'Lift the red block.'"
    assert lines[2] == harness.CODER_SIM_FINISH_LINE  # lift_block's check needs nothing more
    evaluator = build_prompt(
        card, adapter=get_adapter("robotwin_xpl"), max_calls=100, episode_end="evaluator"
    )
    assert (
        evaluator.splitlines()[evaluator.splitlines().index("# Task card") + 2]
        == harness.CODER_SIM_JUDGED_LINE
    )
    assert (
        lines[3] == "- embodiment: RoboTwin's aloha-agilex station: two ARX5 arms (ARX) at a table"
    )
    assert "0.000 + 0.088 x r m between the fingers; fully open 0.088 m" in tail
    assert "  - grasp point:" not in tail  # recorded in the station, not shown
    assert "- table top: z = 0.765 m" in tail and "table surface height" not in tail
    assert (
        "- budgets: 400 native actions (a motion call spends one or more), 100 `python` calls"
        in tail
    )
    assert "RoboTwin" not in head and "0.088" not in head


def _robodojo_card() -> TaskCard:
    return TaskCard(
        suite="arx_x5",
        task="stack_blocks",
        seed=0,
        task_language="Stack the blocks.",
        object_names=[],
        max_env_steps=400,
        robot="robodojo_xpl",
        facts={"native action budget": "400 (a motion call spends one or more)"},
    )


def test_play_tells_the_host_to_present_the_canonical_frame(tmp_path, monkeypatch):
    from pyrualean.coder.play import play_episode

    seen: list[dict] = []

    def boot(cell, out_dir, **kwargs):
        seen.append(kwargs)
        raise RuntimeError("no simulator in this test")

    monkeypatch.setattr(host, "boot", boot)
    cell = host.Cell("demo_randomized", "lift_block", 100000)
    result = play_episode(
        cell,
        tmp_path / "coder",
        model="m",
        robot="robotwin_xpl",
        max_turns=100,
        boot_options={"sam3_endpoint": None},
    )
    assert (
        result["status"] == "boot_error"
        and "host failed before the agent started" in result["notes"]
    )
    assert result["host"]["coder_card_version"] == harness.CODER_CARD_VERSION
    assert result["host"]["harness"] == {"name": "coder", "version": harness.CODER_VERSION}
    assert host.CANONICAL_OPTION is True
    assert seen == [{"sam3_endpoint": None, "canonical": True, "episode_end": "finish"}]
