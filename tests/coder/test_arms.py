"""The tool surface a program drives the robot with (``pyrualean.coder.arms.ArmToolkit``):
``python`` and
``finish`` over the fake backend of ``conftest.py``."""

from __future__ import annotations

import json

import pytest

from pyrualean.coder.arms import MAX_TEXT_CHARS, ArmResult, ArmToolkit
from pyrualean.coder.harness import coder_contract, coder_tools

PICK_AND_PLACE = (
    "bowl = robo.locate('the black bowl')\n"
    "robo.move_to(list(bowl.center_xyz))\n"
    "robo.set_gripper('right', robo.CLOSE)\n"
    "robo.move_to([0.05, 0.15, 0.85], gripper=robo.CLOSE)\n"
    "robo.set_gripper('right', robo.OPEN)\n"
)


@pytest.fixture
def cells(robo, tmp_path):
    return ArmToolkit(robo, workspace=tmp_path / "ws")


def test_the_tools_are_python_and_finish(cells):
    assert [t["name"] for t in cells.get_tools_spec()] == ["python", "finish"]
    assert cells.get_tools_spec() == coder_tools()
    assert cells.episode_end == "finish" and cells.max_turns is None


def test_cells_persist_state_and_echo_trailing_expression(cells, backend):
    first = cells.execute_tool(
        "python", {"code": "x = 21\ndef twice(v):\n    return 2 * v\nprint('hi')"}
    )
    assert first.result["stdout"] == "hi\n" and cells.turns[0]["moved"] is False
    assert first.images == []
    second = cells.execute_tool("python", {"code": "twice(x)"})
    assert second.result["value"] == "42"
    third = cells.execute_tool(
        "python", {"code": "robo.move_to([0.05, -0.05, 0.90]); robo.state().right.tcp_pos"}
    )
    assert cells.turns[-1]["moved"] is True and cells.turns[-1]["env_steps"] > 0
    assert third.result["value"] == "(0.05, -0.05, 0.9)"
    # nothing about the robot is added to a result, and no image unless the code asks for one
    assert set(third.result) == {"cell", "stdout", "stderr", "elapsed_s", "value"}
    assert third.images == [] and third.result["cell"] == 3
    blocks = third.content_blocks
    assert [b["type"] for b in blocks] == ["text"] and json.loads(blocks[0]["text"])["cell"] == 3
    # every cell's code is kept in the workspace
    assert (cells.workspace / "cell_002.py").read_text() == "twice(x)"


def test_cells_report_exceptions_and_how_the_episode_ended(cells, backend):
    boom = cells.execute_tool("python", {"code": "1/0"})
    assert "ZeroDivisionError" in boom.result["exception"] and cells.turns[-1]["ok"] is True
    bad = cells.execute_tool("python", {"code": "def f(:"})
    assert bad.result["exception"].startswith("SyntaxError")
    placed = cells.execute_tool("python", {"code": PICK_AND_PLACE})
    assert "exception" not in placed.result, placed.result
    # the host reads the verdict; no result says it, and the robot moves on
    assert backend.solved() and cells.turns[-1]["terminated"] is True
    after = cells.execute_tool("python", {"code": "print(robo.move_to([0.0, -0.18, 1.0]).reached)"})
    assert after.result["stdout"] == "True\n" and "episode_finished" not in after.result
    backend.truncated = True  # the native-action budget runs out during the next motion
    spent = cells.execute_tool(
        "python", {"code": "robo.move_to([0.0, -0.10, 1.0])\nrobo.move_to([0.0, -0.18, 1.0])"}
    )
    assert spent.result["episode_finished"] == "truncated"
    done = cells.execute_tool("finish", {"status": "success", "summary": "placed"})
    assert done.result == {"ok": True, "status": "success", "summary": "placed"}
    assert cells.finish == {"status": "success", "summary": "placed"}
    assert [t["tool"] for t in cells.turns][-1] == "finish"


def test_images_only_when_shown(robo, tmp_path):
    tk = ArmToolkit(robo, workspace=tmp_path / "ws")
    moved = tk.execute_tool("python", {"code": "robo.move_to([0.05, -0.05, 0.90])"})
    assert tk.turns[-1]["moved"] is True and moved.images == [] and "images" not in moved.result
    shown = tk.execute_tool("python", {"code": "robo.show('cam_right_wrist'); robo.state()"})
    assert shown.result["images"] == ["cam_right_wrist.png"] and len(shown.images) == 1
    again = tk.execute_tool("python", {"code": "1"})
    assert again.images == []  # requests are consumed by the turn that made them
    both = tk.execute_tool(
        "python",
        {"code": "robo.show('cam_head'); robo.show('cam_head'); robo.show('cam_right_wrist')"},
    )
    assert both.result["images"] == ["cam_head.png", "cam_right_wrist.png"]  # once each, in order
    blocks = both.content_blocks
    assert [b["type"] for b in blocks] == ["text", "image", "image"]
    assert blocks[1]["source"]["media_type"] == "image/png"


def test_a_result_holds_only_what_the_code_produced(robo, tmp_path):
    tk = ArmToolkit(robo, workspace=tmp_path / "ws")
    out = tk.execute_tool(
        "python",
        {"code": "m = robo.move_to([0.05, -0.05, 0.90]); print(m.reached); m.dist_to_target_m"},
    )
    assert set(out.result) == {"cell", "stdout", "stderr", "elapsed_s", "value"}
    assert out.result["stdout"] == "True\n" and out.result["value"] == "0.0"
    assert out.images == []
    shown = tk.execute_tool("python", {"code": "robo.show('cam_head')"})
    assert shown.result["images"] == ["cam_head.png"] and len(shown.images) == 1
    assert tk.turns[0]["moved"] is True and tk.turns[0]["env_steps"] > 0
    text = coder_contract()
    assert "Nothing about the robot is added" in text and "robo.show" in text


def test_display_and_log_helpers(robo, tmp_path):
    pytest.importorskip("PIL")
    tk = ArmToolkit(robo, workspace=tmp_path / "ws")
    out = tk.execute_tool(
        "python",
        {"code": "img = robo.image('cam_right_wrist'); display(img[:10, :10]); log('kept')"},
    )
    assert out.result["stdout"] == "kept\n"
    assert out.result["images"] == ["display_0"] and len(out.images) == 1
    assert out.images[0][:8] == b"\x89PNG\r\n\x1a\n"
    bad = tk.execute_tool("python", {"code": "display(object())"})
    assert bad.result["display_errors"] and "images" not in bad.result


def test_python_tool_call_budget(tmp_path, robo, backend):
    kit = ArmToolkit(robo, workspace=tmp_path, max_turns=2)
    first = kit.execute_tool("python", {"code": "print(1)"})
    second = kit.execute_tool("python", {"code": "print(2)"})
    third = kit.execute_tool("python", {"code": "print(3)"})
    assert "error" not in first.result and "error" not in second.result
    assert "call budget exhausted" in third.result["error"]
    assert kit.turn_budget_exhausted and backend.cancelled  # the episode is ended on the robot
    # further calls are refused the same way; finish is still taken
    fourth = kit.execute_tool("python", {"code": "print(4)"})
    assert "call budget exhausted" in fourth.result["error"]
    assert [t["ok"] for t in kit.turns] == [True, True, False, False]
    assert kit.execute_tool("finish", {"status": "stuck", "summary": "out of calls"}).result["ok"]


def test_unknown_tools_long_output_and_the_protocol_are_checked(cells, robo, tmp_path):
    assert cells.execute_tool("shell", {"cmd": "ls"}).result == {"error": "unknown tool: shell"}
    long = cells.execute_tool("python", {"code": "print('x' * 30000)"})
    assert "chars omitted" in long.result["stdout"] and len(long.result["stdout"]) < 9000
    huge = ArmResult({"stdout": "y" * (MAX_TEXT_CHARS + 10)})
    assert huge.content_blocks[0]["text"].endswith("\n[truncated]")
    with pytest.raises(ValueError, match="episode_end"):
        ArmToolkit(robo, workspace=tmp_path / "other", episode_end="judge")
