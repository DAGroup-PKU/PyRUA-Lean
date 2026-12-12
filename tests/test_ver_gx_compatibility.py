"""Compatibility and integrity checks for the unified PyRUA-RSI ver GX runtime."""

from __future__ import annotations

import ast
from pathlib import Path

from pyrualean import sandbox
from pyrualean.hosts import robodojo_kinematics as kin
from pyrualean.robodojo import RobodojoRobot

REPO_ROOT = Path(__file__).resolve().parents[1]
PROGRAMS_DIR = REPO_ROOT / "integrations/xpolicylab/PyRUA_RSI/programs"


def test_all_54_programs_compile_and_pass_blocked_names():
    files = sorted(PROGRAMS_DIR.glob("*.py"))
    assert len(files) == 54
    for path in files:
        src = path.read_text()
        ast.parse(src, filename=str(path))
        assert sandbox.blocked_names(src) == [], f"blocked_names hit in {path.name}"


def test_make_toast_has_no_escape_globals_flag():
    src = (PROGRAMS_DIR / "make_toast.py").read_text()
    flags = sandbox.audit_source(src)
    assert "escape:globals" not in flags


def test_no_hardcoded_personal_paths():
    roots = [REPO_ROOT / "src/pyrualean", REPO_ROOT / "integrations/xpolicylab/PyRUA_RSI"]
    forbidden = ("/data/gaoxiang", "/home/gaoxiang")
    for root in roots:
        for path in root.rglob("*.py"):
            txt = path.read_text()
            for token in forbidden:
                assert token not in txt, f"Found {token!r} in {path}"


def test_kinematics_upstream_defaults_preserved():
    assert kin.TIP_OFFSET == 0.158
    q = [0.0, 0.3, 0.5, 0.0, 0.0, 0.0]
    assert kin.clearance_violations("right", q) == kin.clearance_violations(
        "right", q, tip_offset=0.158, table_clearance=0.002
    )


def test_move_to_and_home_default_payloads_stay_backward_compatible():
    recorded: list[tuple[str, dict]] = []

    robo = RobodojoRobot.__new__(RobodojoRobot)

    def fake_stateful(tool: str, kwargs: dict, build):
        recorded.append((tool, dict(kwargs)))
        return kwargs

    robo._stateful = fake_stateful  # type: ignore[method-assign]

    robo.move_to([0.2, -0.2, 1.0], arm="right")
    move_args = [args for name, args in recorded if name == "move_pose"][0]
    assert "scene_guard" not in move_args
    assert "collision_guard" not in move_args

    robo.move_to([0.2, -0.2, 1.0], arm="right", collision_guard=True)
    guarded_args = [args for name, args in recorded if name == "move_pose"][1]
    assert guarded_args.get("collision_guard") is True

    robo.set_gripper("right", robo.OPEN)
    grip_args = [args for name, args in recorded if name == "grip"][0]
    assert "scene_guard" not in grip_args

    robo.home("both")
    home_args = [args for name, args in recorded if name == "home"][0]
    assert home_args == {"arm": "both"}


def test_perception_module_imports_cleanly():
    from pyrualean.perception import compute_robot_mask  # noqa: F401
    from pyrualean.perception.bridge_spec import SharedPerceptionHost  # noqa: F401
