"""Offline CLI commands."""

from __future__ import annotations

import json

from pyrualean.cli import main


def test_api_and_prompt_render_offline(capsys):
    assert main(["api"]) == 0
    assert "robo.move_to(" in capsys.readouterr().out
    assert main(["prompt", "--system-only"]) == 0
    out = capsys.readouterr().out
    assert "# Operating knowledge" in out and "def run(robo)" in out


def test_summarize_reads_result_dirs(tmp_path, capsys):
    directory = tmp_path / "ep"
    directory.mkdir()
    (directory / "result.json").write_text(
        json.dumps(
            {
                "schema": "pyrualean-episode-v2",
                "suite": "libero_10",
                "task": 0,
                "seed": 1,
                "environment_success": False,
                "status": "error",
                "calls": 3,
                "env_steps": 40,
                "policy_wall_s": 12.5,
                "error": {"type": "ValueError", "message": "bad"},
            }
        )
    )
    assert main(["summarize", str(directory), "--json"]) == 0
    out = capsys.readouterr().out
    assert "libero_10:0" in out and '"native_sr": 0.0' in out


def test_provider_overrides_shape():
    from pyrualean.generate import provider_overrides

    assert provider_overrides(None, None) == []
    overrides = provider_overrides("https://gw.example.com", "MY_KEY")
    joined = " ".join(overrides)
    assert 'model_provider="pyrualean"' in joined
    assert 'model_providers.pyrualean.base_url="https://gw.example.com/v1"' in joined
    assert 'model_providers.pyrualean.wire_api="responses"' in joined
    assert 'model_providers.pyrualean.env_key="MY_KEY"' in joined


def test_core_discovery(capsys):
    from pyrualean import ROBOTS, __version__

    assert main(["doctor", "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["ok"] and report["versions"]["pyrualean"] == __version__
    assert main(["list", "robots", "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == list(ROBOTS)
    assert main(["list", "integrations"]) == 0
    assert "robouse" in capsys.readouterr().out.splitlines()


def test_doctor_reports_missing_extra(monkeypatch, capsys):
    from importlib import metadata

    def missing(package):
        raise metadata.PackageNotFoundError(package)

    monkeypatch.setattr(metadata, "version", missing)
    assert main(["doctor", "--profile", "robouse", "--json"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert not report["ok"] and "Missing robouse" in report["errors"]


def test_uni_play_defaults_and_explicit_rpent(monkeypatch, tmp_path):
    from pyrualean import cli

    received = []
    monkeypatch.setattr(cli, "cmd_play", lambda args: received.append(args) or 0)
    out = ["--out", str(tmp_path)]
    assert main(["play", "--robouse-task", "test", *out]) == 0
    assert (received[-1].robot, received[-1].arm) == ("uni_gripper", "cells")
    assert main(["play", "--task", "0", "--arm", "program", *out]) == 0
    assert (received[-1].robot, received[-1].arm) == ("libero", "program")


def test_bad_options_never_start_a_simulator(tmp_path):
    import pytest

    out = tmp_path / "unused"
    for flags in (
        ["play", "--robot", "libero", "--robouse-task", "test", "--arm", "cells"],
        ["play", "--robouse-task", "test", "--tool-profile", "clean", "--depth"],
        ["play", "--env-url", "http://localhost:8000"],
        ["play", "--integration", "calvin", "--native-config", "config.json"],
    ):
        with pytest.raises(SystemExit) as error:
            main([*flags, "--out", str(out)])
        assert error.value.code == 2
    assert main(["probe", "--robouse-task", "test", "--run-id", "old", "--out", str(out)]) == 2
    assert not out.exists()


def test_probe_preserves_output(tmp_path, capsys):
    assert main(["probe", "--robouse-task", "test", "--out", str(tmp_path)]) == 2
    assert "new directory" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())
