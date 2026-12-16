"""Exercise the normal CLI, ledger, real SimPipe and encoders without simulator services."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from pyrualean import cli, play
from pyrualean.robots import ROBOTS, get_adapter
from tests.test_skydive_runtime import TASKS, station_card

ROOT = Path(__file__).resolve().parents[1]
BINARY = ROOT / "third_party/skydive-freefall/target/release/freefall"
needs_rtc = pytest.mark.skipif(
    not (BINARY.is_file() and BINARY.with_name("freefall-rtc").is_file() and shutil.which("ffmpeg")),
    reason="build Freefall and its RTC worker and install ffmpeg for local WebRTC",
)


@pytest.fixture
def launch(tmp_path, monkeypatch, station_backend):
    monkeypatch.chdir(tmp_path)
    lifecycle = []
    daemon = SimpleNamespace(stop=lambda: lifecycle.append("stop"))
    out = tmp_path / "episode"
    marker = out / "workspace" / "keep"
    marker.parent.mkdir(parents=True)
    marker.write_text("previous run")

    def run(robot, binary):
        backend = station_backend(robot)
        monkeypatch.setattr(backend, "conclude", lambda: lifecycle.append("conclude"), raising=False)
        monkeypatch.setattr(backend, "close", lambda: lifecycle.append("close"), raising=False)
        host = get_adapter(robot).host_module()
        card = station_card(robot)
        backend.TASK = card.task_language
        monkeypatch.setattr(host, "boot", lambda cell, out_dir, **kw: (backend, [daemon]))
        monkeypatch.setattr(host, "make_backend", lambda toolkit: toolkit)
        monkeypatch.setattr(host, "dump_card", lambda toolkit, cell, out_dir: card)
        args = [
            "play",
            f"--robot={robot}",
            f"--out={out}",
            f"--task={TASKS[robot]}",
            "--runtime=skydive",
            f"--skydive-binary={binary}",
            "--skydive-loopback",
            "--max-turns=3",
            "--budget-s=20",
        ]
        if robot == "libero_xpl":
            args.append("--suite=libero_spatial_swap")
        if robot == "robocasa_coder":
            args.append(f"--seed={card.seed}")
        with patch.dict(os.environ, {"HOME": str(tmp_path), "PATH": os.defpath}, clear=True):
            code = cli.main(args)
        result = json.loads((out / "result.json").read_text())
        assert Path.cwd() == tmp_path and marker.read_text() == "previous run"
        assert lifecycle == ["conclude", "close", "stop"], result
        assert result["host"]["runtime"] == "skydive" and "sandbox" not in result["host"]
        assert result["host"]["episode_end"] == result["host"]["boot_options"]["episode_end"] == "finish"
        assert result["max_turns"] == 3 and result["timeout_s"] == 20 and result["policy_wall_s"] is not None
        return code, result, out, card

    return run


def test_missing_freefall_is_a_runtime_not_a_boot_error(launch, tmp_path):
    code, result, _, _ = launch("libero_xpl", tmp_path / "missing-freefall")
    assert code == 2 and result["status"] == "error"
    assert result["error"]["type"] == "FileNotFoundError"
    assert "missing-freefall" in result["error"]["message"]
    assert result["error"]["message"] in result["generation"]["errors"]
    assert not result["environment_success"] and not result["tool_turns"]


def test_loopback_cannot_accidentally_start_the_openai_agent(tmp_path):
    with pytest.raises(ValueError, match="requires --runtime skydive"):
        play.play_episode(None, tmp_path, robot="libero_xpl", model="m", skydive_loopback=True)


@needs_rtc
@pytest.mark.parametrize("robot", ROBOTS)
def test_real_local_rtc_cli_ledger_and_effective_rust_context(robot, launch, capsys):
    code, result, out, card = launch(robot, BINARY)
    assert code == 0 and result["status"] == "completed", result
    assert result["skydive_returncode"] == 0 and not result["environment_success"]
    assert result["generation"]["tool_calls"] == {"state": 1}
    assert result["ending"]["protocol"] == "finish" and result["finish"] is None
    assert result["tool_turns"] == len(json.loads((out / "tool_turns.json").read_text())) == 1
    calls = [json.loads(line) for line in (out / "calls.jsonl").read_text().splitlines()]
    assert result["calls"] == len(calls) and any(c["tool"] == "view_env_state" for c in calls)
    assert result["stateful_calls"] == result["env_steps"] == result["env_steps_total"] == 0
    prompt = (out / "prompt.txt").read_bytes()
    assert result["prompt"]["sha256"] == hashlib.sha256(prompt).hexdigest()
    cfg = out / "skydive_session_config.json"
    assert json.loads(cfg.read_text())["context"].encode() == prompt
    effective = subprocess.check_output(
        [
            BINARY,
            "--mode",
            "sim-pipe",
            "--transport",
            "rust",
            "--session-config",
            cfg,
            "--print-context",
        ]
    )
    assert effective.startswith(b"Control the robot") and effective.endswith(prompt + b"\n")
    assert len(effective.rstrip(b"\n")) <= 29 * 1024 + 512
    print(f"{robot}: {len(prompt)} prompt B, {len(effective) - 1} session.context B")
    capsys.readouterr()
    saved = out / "card.json"
    saved.write_text(card.to_json())
    assert cli.main(["prompt", str(saved), "--runtime=skydive", "--max-calls=3"]) == 0
    assert capsys.readouterr().out.encode() == prompt + b"\n"
    event = json.loads((out / "skydive_events.jsonl").read_text())
    assert event["state"]["step"] == 0 and event["results"][0]["method"] == "state"
    clock = json.loads((out / "timeline.json").read_text())
    assert 0 <= event["start_t"] <= event["t"] <= clock["elapsed_s"]
    assert any(
        clock["started_at"] + event["start_t"] <= call["started_at"] <= clock["started_at"] + event["t"]
        for call in calls
    )
    assert (out / "live_hud.i420").stat().st_size == 1280 * 720 * 3 // 2
    assert len(clock["step_times"]) == 1
    for name in ("skydive_steps.mp4", "skydive.mp4"):
        assert (out / name).read_bytes()[4:8] == b"ftyp"
