"""Lean plus the real Uni protocol and SDK, with a tiny scripted native simulator."""

import json
import time

import pytest

from pyrualean import ToolError, get_adapter
from pyrualean._backend import EpisodeFinished
from pyrualean.evaluation.metrics import load_episode_result
from pyrualean.hosts import uni
from pyrualean.play import _conclude, build_prompt


def test_uni_guide_covers_both_primitive_sets():
    from pyrualean import knowledge_text

    guide = knowledge_text("uni_gripper")
    assert "robo.move(" in guide
    assert knowledge_text("uni_gripper", "no-vla") == guide


def test_offline_cli_and_unknown_score(tmp_path):
    from pyrualean.play import build_parser

    parser, host = build_parser("uni_gripper")
    args = parser.parse_args(
        [
            "--arm",
            "cells",
            "--robot",
            "uni_gripper",
            "--out",
            str(tmp_path),
            "--env-url",
            "http://localhost:9999",
            "--integration",
            "libero_pro",
            "--task",
            "0",
            "--suite",
            "libero_object_swap",
            "--seed",
            "0",
        ]
    )
    assert host.cell_from_args(args).task == "0"
    assert host.boot_options(args)["profile"] == "direct"
    (tmp_path / "result.json").write_text(json.dumps({"environment_success": None}))
    assert load_episode_result(tmp_path).environment_success is None


@pytest.mark.parametrize(
    "options",
    [
        dict(profile="hybrid"),
        dict(profile="clean", sam3_url="http://localhost"),
        dict(profile="clean", depth=True),
        dict(profile="clean", env_url="http://localhost"),
        dict(env_url="http://localhost", robouse_task="foo"),
    ],
)
def test_reject_incompatible_options(tmp_path, options):
    with pytest.raises(ValueError):
        uni.boot(uni.Cell("robouniverse"), tmp_path, **options)


@pytest.fixture
def prepared(tmp_path):
    pytest.importorskip("uni_robot_agent")
    import numpy as np
    from uni_robot_agent.artifacts.store import ArtifactStore
    from uni_robot_agent.services.environment import contracts as c
    from uni_robot_agent.services.environment.routes import build_router
    from uni_robot_agent.services.environment.service import EnvironmentService
    from uni_robot_agent.services.environment.snapshots import CameraFrame, CapturedObservation
    from uni_robot_agent.services.hosting import HttpServer, create_app

    class Simulator:
        steps = 0
        finishes = []
        names = ("left", "right")

        def read_state(self):
            arm = c.ArmState(
                control_pose={"position": [0.0, 0.0, 0.2], "quaternion": [1.0, 0.0, 0.0, 0.0]},
                joints=[],
                gripper=1.0,
                gripper_command=1.0,
            )
            return c.EnvironmentState(
                arms={name: arm for name in self.names},
                state_version=self.steps,
                native_steps=self.steps,
                ended=self.steps >= 10,
            )

        def step_pose(self, command):
            assert set(command.arms) == set(self.names)
            self.last_command = command
            self.steps += 1
            return c.StepReceipt(accepted=True, state=self.read_state())

        def capture(self, cameras=None, *, high_resolution=False):
            frame = CameraFrame(np.full((16, 20, 3), self.steps, dtype=np.uint8))
            return CapturedObservation(
                "trial",
                self.steps,
                time.time(),
                self.read_state().model_dump(mode="json"),
                {name: frame for name in cameras or ["head", "wrist"]},
            )

        def finish(self, reason, status):
            self.finishes.append(status)
            return {"task_success": self.verdict, "native_steps": self.steps, "reason": reason}

        def close(self):
            pass

    servers = []

    def factory(integration, verdict=False, metadata=None):
        sim = Simulator()
        sim.verdict = verdict
        desc = c.EnvironmentDescription(
            arms=[
                c.ArmDescription(
                    name=n,
                    control_frame="grasp",
                    grasp_site_description="grasp",
                    rotation_radius_m=0.1,
                )
                for n in sim.names
            ],
            cameras=[
                c.CameraDescription(name=n, has_depth=False, has_calibration=False)
                for n in ("head", "wrist")
            ],
            metadata=metadata or {},
            control_frequency_hz=20,
            max_episode_steps=10,
        )
        info = c.EpisodeInfo(
            episode_id="trial",
            task="Move both arms",
            integration=integration,
            metadata={"task_id": "task", "instruction_type": "default", "seed": 2, "task_index": 0},
            environment=desc,
            capabilities=["pose", "published_observations"],
        )
        service = EnvironmentService(sim, info, ArtifactStore(tmp_path / "assets"))
        service.initialize()
        server = HttpServer(create_app(build_router(service)))
        server.start_background()
        servers.append((server, service))
        return sim, server.url

    yield factory
    for server, service in servers:
        server.stop()
        service.close()


@pytest.mark.parametrize(
    "name,profile",
    [
        (i, p)
        for i in uni.INTEGRATIONS
        for p in ("direct", "clean")
        if (i, p) != ("robouniverse", "clean")
    ],
)
def test_prepared_contract(tmp_path, prepared, name, profile):
    if name == "robouniverse":
        pytest.importorskip("uni_robot_agent.integrations.robouniverse")
    expected = None if name == "robouniverse" else False
    sim, url = prepared(name, expected)
    cell = uni.Cell(name, task="0" if name.startswith("libero") else "task", seed=2)
    backend, servers = uni.boot(cell, tmp_path, env_url=url, profile=profile)
    assert not servers
    try:
        adapter = uni.bind_adapter(get_adapter("uni_gripper"), backend)
        card = uni.dump_card(backend, cell, tmp_path)
        prompt = build_prompt("cells", card, budget_s=30, max_programs=None, adapter=adapter)
        assert ("robo.grasp(" in prompt) == (profile == "direct")
        assert "robo.done" not in prompt and "robo.world_map(" not in prompt
        assert card.task_language == "Move both arms"
        assert card.max_env_steps == 10
        robot = adapter.robot_cls(backend)
        assert robot.image("head").shape == (16, 20, 3)
        assert robot.state().arms["left"]["pose"] == [0, 0, 0.2, 0, 0, 0]
        robot.hold(2)
        assert robot.state().step == 2
        assert robot.capture().step == 2 and sim.steps == 2
        assert robot.image("wrist")[0, 0, 0] == 2
        assert robot.image("wrist", step=0)[0, 0, 0] == 0
        with pytest.raises(ToolError):
            robot.state(step=1)
        _conclude(backend, {"status": "success", "summary": "Both arms moved"})
        assert backend.solved() is expected
    finally:
        backend.close()
    assert sim.finishes == ["success"]


def test_stale_or_wrong_identity_and_cancel(tmp_path, prepared):
    sim, url = prepared("calvin")
    for cell in (
        uni.Cell("robotwin"),
        uni.Cell("calvin", seed=0),
        uni.Cell("calvin", task="other"),
    ):
        with pytest.raises(ValueError):
            uni.boot(cell, tmp_path, env_url=url)
    assert sim.finishes == []
    backend, _ = uni.boot(uni.Cell("calvin"), tmp_path, env_url=url)
    try:
        backend.cancel()
        with pytest.raises(EpisodeFinished):
            backend.execute_tool("hold", {"steps": 1})
        _conclude(backend, {"status": "success", "summary": "not forwarded"})
    finally:
        backend.close()
    assert sim.finishes == [None] and sim.steps == 0


@pytest.mark.parametrize(
    "name,suite,settings",
    [
        ("libero_pro", "libero_spatial_swap", {"init_state_index": 1}),
        ("libero_plus", "libero_spatial", {"settle_steps": 12}),
        ("robotwin", "demo_randomized", {"instruction_type": "seen"}),
        ("rmbench", "demo_clean", {"instruction_type": "unseen"}),
        ("calvin", None, {"benchmark_root": "benchmark", "scene_reset": True, "no_egl": True}),
    ],
)
def test_native_options_match_sdk_parser(tmp_path, name, suite, settings):
    from importlib import import_module

    from pyrualean.hosts.uni_server import native_args

    pytest.importorskip("uni_robot_agent")
    server = import_module(f"uni_robot_agent.integrations.{name}.server")
    cell = uni.Cell(name, suite=suite, task="0")
    flags = native_args(cell, {"native_root": str(tmp_path), **settings})
    args = server.parser().parse_args(
        [*flags, "--output-dir", "out", "--run-id", "test", "--no-depth"]
    )
    assert args.native_root == tmp_path and not args.depth
    if name == "calvin":
        assert args.scene_reset and not args.egl and args.benchmark_root.is_absolute()
    elif name.startswith("libero"):
        assert args.suite == suite
    else:
        assert args.task_config == suite


def test_native_preparation_restrictions():
    from pyrualean.hosts.uni_server import native_args

    dojo = uni.Cell("robodojo", task="demo")
    layout = {"native_root": ".", "layout": "test.json", "layout_sha256": "a" * 64}
    flags = native_args(dojo, layout)
    assert "--layout-sha256" in flags
    assert "--headless" in native_args(uni.Cell("robolab", task="demo"), {"device": "cuda:0"})
    with pytest.raises(ValueError):
        native_args(dojo, {**layout, "host": "0.0.0.0"})
    with pytest.raises(ValueError):
        native_args(uni.Cell("robodojo", task="demo", seed=1), layout)
    with pytest.raises(ValueError):
        native_args(
            uni.Cell("calvin", task="open_drawer"), {"native_root": ".", "benchmark_root": "."}
        )


@pytest.mark.parametrize("profile", ["direct", "clean"])
def test_metric_opening(tmp_path, prepared, profile):
    models = {
        arm: dict(
            kind="affine_pad_gap_v1",
            command_offset_m=0.0,
            command_scale_m=width,
            closed_command=0.0,
            min_opening_m=0.0,
            max_opening_m=width,
        )
        for arm, width in (("left", 0.08), ("right", 0.06))
    }
    sim, url = prepared("robodojo", metadata={"gripper_opening_models": models})
    backend, _ = uni.boot(uni.Cell("robodojo"), tmp_path, env_url=url, profile=profile)
    try:
        robot = uni.bind_adapter(get_adapter("uni_gripper"), backend).robot_cls(backend)
        targets = [dict(arm=arm, pose=[0, 0, 0.21, 0, 0, 0], gripper=0.5) for arm in models]
        robot.move(targets, max_steps=1)
        assert sim.steps == 1
        assert sim.last_command.arms["right"].gripper == pytest.approx(0.5)
        assert targets[0]["gripper"] == 0.5
        with pytest.raises(ToolError):
            robot.move([{**targets[0], "gripper": 1.5}])
        assert sim.steps == 1
    finally:
        backend.close()
