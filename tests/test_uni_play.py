"""Opt-in RoboUse simulations. The local chat fixture chooses deterministic actions."""

import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    os.getenv("PYRUALEAN_TEST_ROBOUSE") != "1", reason="needs the RoboUse MuJoCo environment"
)

PROGRAM = """
for x,y,z in [(-.1,.07,.23),(-.22,-.06,.20),(-.22,-.06,.07),
              (-.22,-.06,.023),(-.10,-.06,.023),(.01,-.06,.023),
              (.085,-.06,.023),(.085,-.06,.14)]:
    robo.move([{"arm":"arm","pose":[x,y,z,0,0,0],"gripper":0.0}],profile="precision")
s = robo.capture()
print(s.step, s.cameras)
"""


# Seed 1 on PickCube-v1. The coordinates come from matching the red cube and
# green goal across the two public cameras. Reassert the final absolute pose
# while the controller settles. Simply holding can drift after a lift.
PICK = """
def go(x, y, z, g):
    robo.move([{"arm": "arm", "pose": [x,y,z,3.14159,0,0], "gripper": g}], profile="precision")
for z in (.135, .075, .020):
    go(.0505, -.045, z, 1.)
go(.0505, -.045, .020, 0.)
robo.hold(10)
for z in (.08, .155, .217, .245):
    go(.059, -.022, z, 0.)
for _ in range(14):
    go(.059, -.022, .245, 0.)
"""


# Kitchen 1, seed 0. From the initial RGB and calibration, the hinge is on
# the right. Sweep left past the spring, press down and withdraw. Preserve
# the initial wrist orientation as required by the RoboCasa controller.
KETTLE = """
rotation = list(robo.state().arms["arm"]["pose"])[3:]
path = (
    [[2.51, -.405, 1.346]] * 3
    + [[2.50, -.401, 1.20]] * 2
    + [[2.355, -.401, 1.188]] * 3
    + [[2.355, -.401, 1.114]] * 2
    + [[2.35, -.401, 1.31], [2.12, -.55, 1.31]]
)
for xyz in path:
    robo.move([{"arm": "arm", "pose": xyz + rotation, "gripper": 0.0}], profile="standard")
robo.hold(10)
"""


@pytest.mark.parametrize("profile", ["direct", "clean"])
@pytest.mark.skipif(
    not os.getenv("PYRUALEAN_ROBOCASA_PYTHON"), reason="needs a prepared RoboCasa worker"
)
def test_robocasa_close_kettle_lid(tmp_path, profile):
    run_play(
        tmp_path,
        profile,
        "success",
        task="robocasa/robocasa-close-kettle-lid-kitchen1",
        seed=0,
        program=KETTLE,
        calls=13,
        cameras=1,
        worker=os.environ["PYRUALEAN_ROBOCASA_PYTHON"],
    )


@pytest.mark.parametrize("profile", ["direct", "clean"])
@pytest.mark.skipif(
    not os.getenv("PYRUALEAN_MANISKILL_PYTHON"), reason="needs ManiSkill and Vulkan"
)
def test_maniskill_pick(tmp_path, profile):
    run_play(
        tmp_path,
        profile,
        "success",
        task="maniskill/maniskill-pick-cube",
        seed=1,
        program=PICK,
        calls=23,
        worker=os.environ["PYRUALEAN_MANISKILL_PYTHON"],
    )


@pytest.mark.parametrize(
    "profile,status", [("direct", "success"), ("clean", "success"), ("direct", "stuck")]
)
def test_tabletop_play(tmp_path, profile, status):
    run_play(
        tmp_path,
        profile,
        status,
        task="libero-style/libero-push-block-to-pad",
        seed=0,
        program=PROGRAM,
        calls=8,
    )


def run_play(tmp_path, profile, status, *, task, seed, program, calls, worker=None, cameras=2):
    requests = []

    class Chat(BaseHTTPRequestHandler):
        def do_POST(self):
            requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            if len(requests) == 1:
                name, args = "python", {"code": program}
            else:
                name, args = "finish", {"status": status, "summary": "RoboUse regression trial"}
            call = {
                "id": f"call{len(requests)}",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)},
            }
            message = {"role": "assistant", "content": None, "tool_calls": [call]}
            data = json.dumps(
                {"choices": [{"message": message, "finish_reason": "tool_calls"}]}
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    with HTTPServer(("127.0.0.1", 0), Chat) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            cmd = [
                sys.executable,
                "-m",
                "pyrualean",
                "play",
                "--robot",
                "uni_gripper",
                "--robouse-task",
                task,
                "--seed",
                str(seed),
                "--tool-profile",
                profile,
                "--primitives",
                "no-vla",
                "--arm",
                "cells",
                "--runtime",
                "openai",
                "--base-url",
                f"http://127.0.0.1:{server.server_port}/v1",
                "--model",
                "fixture",
                "--budget-s",
                "90" if worker else "45",
                "--out",
                str(tmp_path),
            ]
            if worker:
                cmd.extend(["--worker-python", worker])
            proc = subprocess.run(
                cmd, timeout=180, env={**os.environ, "OPENAI_API_KEY": "local-fixture"}
            )
        finally:
            server.shutdown()
            thread.join()
    assert proc.returncode == 0, (tmp_path / "host.log").read_text()
    result = json.loads((tmp_path / "result.json").read_text())
    native = json.loads((tmp_path / "environment/native/result.json").read_text())
    assert result["status"] == "completed", result["error"]
    assert len(requests) == 2
    assert result["stateful_calls"] == calls
    assert result["env_steps"] == result["env_steps_total"] == native["steps_used"] > 0
    assert result["environment_success"] is native["success"] is (status == "success")
    assert native["outcome"] == ("done" if status == "success" else "agent_exited")
    assert len(result["prompt"]["images"]) == cameras


def test_tabletop_depth_and_gripper(tmp_path):
    from pyrualean.hosts import uni
    from pyrualean.hosts.common import stop_all
    from pyrualean.robots import get_adapter

    cell = uni.Cell("robouse", seed=0)
    backend, servers = uni.boot(
        cell, tmp_path, robouse_task="libero-style/libero-push-block-to-pad", depth=True
    )
    try:
        robot = uni.bind_adapter(get_adapter("uni_gripper"), backend).robot_cls(backend)
        loc = robot.locate("pixels", camera="top", points=[[160, 160]])
        assert loc["geometry"]["valid_count"] == 1
        assert robot.state().step == 0
        closed = robot.grasp(["arm"])
        opened = robot.release(["arm"])
        assert 0 < closed.state.step < opened.state.step
        assert opened.state.arms["arm"]["gripper"] > closed.state.arms["arm"]["gripper"]
    finally:
        stop_all(backend, servers)


def test_robouse_launcher_catalog(tmp_path):
    """Validate launch arguments only. GPU task files here are parser fixtures."""
    from collections import Counter

    from robouse.tasks import bundled_tasks_root
    from uni_robot_agent.integrations.robouse.environment.server import parser
    from uni_robot_agent.integrations.robouse.tasks import load
    from uni_robot_agent.integrations.robouse.worker_tasks import GPU_TASKS

    from pyrualean.hosts.uni_server import robouse_args

    cli = parser()

    def parse(task):
        backend, flags = robouse_args(task, None, sys.executable)
        args = cli.parse_args([*flags, "--run-id", "test", "--output-dir", "test", "--no-depth"])
        assert args.backend == backend
        assert bool(args.worker_python) == (backend in {"gpu", "robocasa", "maniskill"})
        return args

    root = bundled_tasks_root()
    counts = Counter()
    for file in root.rglob("task.md"):
        try:
            load(file.parent)
        except ValueError:
            continue
        counts[parse(file.parent.relative_to(root)).backend] += 1
    assert sum(counts.values()) == 390
    assert counts["robocasa"] == 24 and counts["maniskill"] == 12

    root = tmp_path / "worker-probes"
    probe = Path(__file__).parents[1] / "examples" / "uni_probe.py"
    subprocess.run([sys.executable, probe, "--write-worker-probes", root], check=True)
    for sim, tasks in GPU_TASKS.items():
        for task in tasks:
            args = parse(root / task)
            assert args.sim == sim
            assert args.cameras == ["scene", "close" if sim == "isaaclab" else "front"]


def test_worker_probes_preserve_existing_directory(tmp_path):
    probe = Path(__file__).parents[1] / "examples" / "uni_probe.py"
    task = tmp_path / "pour-water" / "task.md"
    task.parent.mkdir()
    task.write_text("Existing task", encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, probe, "--write-worker-probes", tmp_path], capture_output=True, text=True
    )
    assert proc.returncode == 2 and "needs a new directory" in proc.stderr
    assert list(tmp_path.iterdir()) == [task.parent]
    assert task.read_text(encoding="utf-8") == "Existing task"


def test_probe_rejects_uniform_camera():
    import numpy as np

    from pyrualean.uni_probe import check_rgb

    frame = np.full((32, 32, 3), [214, 205, 190], dtype=np.uint8)
    with pytest.raises(RuntimeError, match="Uniform RGB image for scene"):
        check_rgb("scene", frame)
    with pytest.raises(RuntimeError, match="Invalid RGB image"):
        check_rgb("scene", frame[:, :, 0])
    frame[5, 5] = 0
    assert check_rgb("scene", frame) == (32, 32, 3)
