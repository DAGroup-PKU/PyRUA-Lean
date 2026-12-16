# Modified for PyRUA-Skydive simulation support.
"""Multi-robot plumbing: the registry, the base class over the fake backend, the package's modules."""

from __future__ import annotations

import importlib
import pkgutil
from dataclasses import dataclass
from typing import Any, ClassVar

import pytest

import pyrualean
from pyrualean import RobotBase, TaskCard, api_reference, get_adapter
from pyrualean.arms import ArmToolkit
from pyrualean.libero_xpl import LiberoDojoRobot
from pyrualean.prompt import _public_members, constants_of
from pyrualean.robocasa_coder import RobocasaCoderRobot
from pyrualean.robodojo_xpl import RobodojoOfficialRobot
from pyrualean.robolab_xpl import RobolabDojoRobot
from pyrualean.robots import ROBOTS, RobotAdapter
from pyrualean.robotwin_xpl import RobotwinXplRobot


@dataclass(frozen=True)
class ToyState:
    step: int
    task: str
    eef: list[float]
    terminated: bool


class ToyRobot(RobotBase):
    """A one-tool robot to exercise the base class over the fake backend."""

    NAME: ClassVar[str] = "toy"
    CAMERAS: ClassVar[tuple[str, ...]] = ("head",)
    IMAGE_ARTIFACTS: ClassVar[dict[tuple[str, str], str]] = {("head", "high"): "cam_head.png"}
    WORLD_MAP_ARTIFACTS: ClassVar[dict[tuple[str, str], str]] = {
        ("head", "high"): "cam_head_world.npz"
    }
    ON_MOTION_IMAGES: ClassVar[tuple[str, ...]] = ("cam_head.png",)
    STATEFUL_TOOLS: ClassVar[frozenset[str]] = frozenset({"move_pose"})

    def _state_from_envelope(self, envelope: dict[str, Any]) -> ToyState:
        raw = (envelope.get("state") or {}).get("state") or {}
        return ToyState(
            step=int(envelope.get("step", -1)),
            task=str(envelope.get("task_language") or ""),
            eef=list(raw.get("right_tcp_pos") or ()),
            terminated=bool(envelope.get("terminated")),
        )

    def _summary_dict(self) -> dict[str, Any]:
        state = self.state()
        return {"step": state.step, "eef": state.eef, "terminated": state.terminated}

    def go(self, xyz: list[float]) -> dict[str, Any]:
        """Move the arm (a stateful primitive)."""
        return self._stateful("move_pose", {"xyz": [float(v) for v in xyz]}, lambda p: dict(p))


def test_the_registry_knows_the_coder_stations():
    expected = {
        "libero_xpl": (LiberoDojoRobot, "pyrualean.hosts.libero_dojo", ("cam_head", "cam_right_wrist")),
        "robotwin_xpl": (
            RobotwinXplRobot,
            "pyrualean.hosts.xpolicylab_robotwin",
            ("cam_head", "cam_left_wrist", "cam_right_wrist"),
        ),
        "robodojo_xpl": (
            RobodojoOfficialRobot,
            "pyrualean.hosts.xpolicylab_robodojo",
            ("cam_head", "cam_left_wrist", "cam_right_wrist"),
        ),
        "robolab_xpl": (RobolabDojoRobot, "pyrualean.hosts.robolab_dojo", ("cam_head", "cam_right_wrist")),
        "robocasa_coder": (
            RobocasaCoderRobot,
            "pyrualean.hosts.robocasa_coder",
            ("cam_head", "cam_nav", "cam_right_wrist"),
        ),
    }
    assert ROBOTS == tuple(expected)
    host_interface = (
        "Cell", "add_cell_args", "add_boot_args", "cell_from_args", "boot_options", "boot",
        "make_backend", "dump_card",
    )
    for name, (cls, host, cameras) in expected.items():
        adapter = get_adapter(name)
        assert isinstance(adapter, RobotAdapter) and adapter.name == name
        assert adapter.robot_cls is cls and cls.NAME == name
        assert adapter.host == host and adapter.cameras == cameras
        module = adapter.host_module()
        for member in host_interface:
            assert hasattr(module, member), (name, member)
    for gone in ("nao", "libero", "robodojo", "robotwin", "robotwin_dojo", "robodojo_xpl_rgb"):
        with pytest.raises(ValueError, match="unknown robot"):
            get_adapter(gone)


def test_mobile_invalid_commands_never_reach_the_actuator(backend):
    robo = RobocasaCoderRobot(backend)
    for call in (
        lambda: robo.home("both"),
        lambda: robo.move_to([0, 0, 1], arm="left"),
        lambda: robo.move_to([0, 0, 1], gripper=True),
        lambda: robo.set_gripper("right", 0),
        lambda: robo.set_gripper("right", 1, opening=0.5),
        lambda: robo.move_base(turn=float("nan")),
        lambda: robo.navigate_to([1, 2, 3]),
        lambda: robo.navigate_to([1, float("inf")]),
        lambda: robo.back_project(0, 256),
        lambda: robo.segment("kettle", camera="cam_left_wrist"),
    ):
        with pytest.raises(ValueError):
            call()
    assert not backend.calls


def _modules() -> list[str]:
    names = [m.name for m in pkgutil.walk_packages(pyrualean.__path__, "pyrualean.")]
    return ["pyrualean", *sorted(n for n in names if n != "pyrualean.__main__")]


@pytest.mark.parametrize("name", _modules())
def test_every_module_imports_without_a_simulator_and_defines_what_it_exports(name):
    module = importlib.import_module(name)
    missing = [member for member in getattr(module, "__all__", ()) if not hasattr(module, member)]
    assert missing == []


def test_base_class_drives_the_fake_backend(backend):
    robo = ToyRobot(backend)
    assert robo.task == backend.TASK and not robo.done
    out = robo.go([0.05, -0.05, 0.9])
    assert out["dist_to_target_m"] == 0.0 and out["reached"] is True
    records = robo._ledger.records
    assert [r.tool for r in records] == ["view_env_state", "move_pose"]
    assert records[1].stateful and records[1].env_steps
    assert records[1].summary["steps_used"] == records[1].env_steps
    assert robo._summary_dict()["eef"] == [0.05, -0.05, 0.9]  # reads the state again
    robo.show("head")
    assert robo._show_artifacts(robo._take_show_requests()) == ["cam_head.png"]
    with pytest.raises(ValueError):
        robo.show("wrist")
    assert robo.image("head").shape == (480, 640, 3)
    assert robo.world_map("head").shape == (480, 640, 3)
    with pytest.raises(ValueError):
        robo.world_map("head", resolution="low")
    # the base class reports the backend's own verdict, once it holds
    backend._solved = True
    assert robo.done is True


def test_public_members_walk_the_mro_and_hide_base_configuration():
    names = list(_public_members(ToyRobot))
    assert "go" in names and "state" in names and "show" in names and "done" in names
    for hidden in ("CAMERAS", "IMAGE_ARTIFACTS", "_summary_dict", "ledger", "backend"):
        assert hidden not in names
    # base classes first; a robot that declares members absent does not list them
    coder = list(_public_members(LiberoDojoRobot))
    assert coder[:3] == ["task", "state", "image"] and "move_to" in coder
    assert "done" not in coder and "world_map" not in coder
    # the coder harness renders a reference only for a robot with the coder API
    with pytest.raises(ValueError, match="coder harness"):
        api_reference(ToyRobot)


def test_arm_toolkit_uses_the_robot_configuration(backend, tmp_path):
    kit = ArmToolkit(ToyRobot(backend), workspace=tmp_path / "ws")
    moved = kit.execute_tool("python", {"code": "robo.go([0.05, -0.05, 0.9]); robo.show('head')"})
    assert moved.result["images"] == ["cam_head.png"] and len(moved.images) == 1
    assert kit.turns[-1]["moved"] is True and kit.turns[-1]["env_steps"] > 0
    printed = kit.execute_tool("python", {"code": "print(robo.state().eef)"})
    assert printed.result["stdout"] == "[0.05, -0.05, 0.9]\n"


class _NpyArtifacts:
    """Wrap the fake backend so a ``.npy`` world map can be served."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def artifact(self, name: str, step: int = -1) -> bytes:
        if name.endswith(".npy"):
            import io

            import numpy as np

            buf = io.BytesIO()
            np.save(buf, np.ones((4, 5, 3), dtype=np.float32))
            return buf.getvalue()
        return self._inner.artifact(name, step)


class NpyRobot(ToyRobot):
    """A robot whose world maps are bare ``.npy`` arrays."""

    WORLD_MAP_ARTIFACTS: ClassVar[dict[tuple[str, str], str]] = {("head", "high"): "head_world.npy"}


@dataclass(frozen=True)
class BudgetState(ToyState):
    truncated: bool = False


class BudgetRobot(ToyRobot):
    """A robot whose step budget only the parsed state reports (the envelope never sets truncated)."""

    RESULT_TYPES = (BudgetState,)

    def _state_from_envelope(self, envelope: dict[str, Any]) -> BudgetState:
        base = super()._state_from_envelope(envelope)
        return BudgetState(**base.__dict__, truncated=base.step >= 1)


def test_world_map_reads_bare_npy_arrays(backend):
    robo = NpyRobot(_NpyArtifacts(backend))
    world = robo.world_map("head")
    assert world.shape == (4, 5, 3) and float(world[0, 0, 2]) == 1.0


def test_absorb_reads_the_episode_flags_from_the_state(backend):
    robo = BudgetRobot(backend)
    robo.go([0.05, -0.05, 0.9])
    assert robo.state().truncated is True
    with pytest.raises(BaseException) as info:  # EpisodeFinished derives from BaseException
        robo.go([0.06, -0.05, 0.9])
    assert type(info.value).__name__ == "EpisodeFinished" and info.value.reason == "truncated"


def test_the_reference_hides_result_types_and_classvar_configuration():
    assert "RESULT_TYPES" not in constants_of(BudgetRobot) and "NAME" not in constants_of(BudgetRobot)
    text = api_reference(LiberoDojoRobot)
    assert "RESULT_TYPES" not in text and "robo.NAME" not in text and "robo.CAMERAS" not in text
    assert "class State(" in text and "truncated: bool" in text


def test_task_card_without_a_single_arm_pose_round_trips(tmp_path):
    card = TaskCard(
        robot="robotwin_xpl",
        suite="demo_randomized",
        task="beat_block_hammer",
        seed=3,
        task_language="hit the block",
        object_names=[],
        facts={"left arm": "[0, 0, 0] m"},
    )
    assert card.eef_pos is None and card.gripper_opening is None and card.max_env_steps == 10000
    path = tmp_path / "card.json"
    path.write_text(card.to_json())
    assert TaskCard.from_json(path) == card
