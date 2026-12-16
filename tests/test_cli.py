# Modified for PyRUA-Skydive simulation support.
"""The offline commands of the command line, and the package's environment settings."""

from __future__ import annotations

import pytest

from pyrualean import __version__
from pyrualean._env import PREFIX, setting, setting_var
from pyrualean.cli import main
from pyrualean.play import build_prompt
from pyrualean.prompt import TaskCard, api_reference
from pyrualean.robots import ROBOTS, get_adapter


def test_api_prints_the_reference_of_robo(capsys):
    assert main(["api"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("class Robot\n") and "robo.move_to(" in out
    assert out == api_reference(get_adapter("robodojo_xpl").robot_cls) + "\n"
    for robot in ROBOTS:
        assert main(["api", "--robot", robot]) == 0
        actual = capsys.readouterr().out
        if robot == "robocasa_coder":
            assert actual == api_reference(get_adapter(robot).robot_cls) + "\n"
            assert "robo.navigate_to(" in actual and "robo.move_base(" in actual
        else:
            assert actual == out, robot


def test_prompt_prints_the_prompt_of_a_saved_card(tmp_path, capsys):
    card = TaskCard(
        suite="arx_x5", task="stack_blocks", seed=0, task_language="Stack the blocks.", object_names=[],
        max_env_steps=400, robot="robodojo_xpl",
    )
    path = tmp_path / "card.json"
    path.write_text(card.to_json())
    assert main(["prompt", str(path)]) == 0
    assert capsys.readouterr().out == build_prompt(card) + "\n"
    assert main(["prompt", str(path), "--max-calls", "40", "--episode-end", "evaluator"]) == 0
    out = capsys.readouterr().out
    assert out == build_prompt(card, max_calls=40, episode_end="evaluator") + "\n"
    assert "40 `python` calls" in out
    with pytest.raises(SystemExit):
        main(["prompt", str(path), "--episode-end", "judge"])


def test_version_and_unknown_commands(capsys):
    with pytest.raises(SystemExit) as stopped:
        main(["--version"])
    assert stopped.value.code == 0 and capsys.readouterr().out.strip() == f"pyrualean {__version__}"
    with pytest.raises(SystemExit):
        main(["summarize"])


def test_setting_reads_the_pyrualean_variable_else_the_default(monkeypatch):
    assert PREFIX == "PYRUALEAN_" and setting_var("EPISODE_END") == "PYRUALEAN_EPISODE_END"
    monkeypatch.delenv("PYRUALEAN_EPISODE_END", raising=False)
    assert setting("EPISODE_END", "finish") == "finish" and setting("EPISODE_END") is None
    monkeypatch.setenv("PYRUALEAN_EPISODE_END", "evaluator")
    assert setting("EPISODE_END", "finish") == "evaluator"
    monkeypatch.setenv("PYRUALEAN_EPISODE_END", "")  # set but empty still counts as set
    assert setting("EPISODE_END", "finish") == ""
