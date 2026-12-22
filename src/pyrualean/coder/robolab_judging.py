"""How RoboLab judges its pick-up tasks under the ``finish`` protocol.

Seven of RoboLab-120's tasks use ``object_picked_up(object, surface="table", distance=...)``, which
requires the target object to still be grasped (in contact with the gripper) AND lifted at least
``distance`` metres above the table when ``finish`` is called.  Releasing or homing before calling
``finish`` fails the check.
"""

from __future__ import annotations

import ast
from pathlib import Path

#: The 7 RoboLab-120 tasks whose success term is ``object_picked_up`` and their lift height
#: (metres).
PICK_TASKS: dict[str, float] = {
    "GrabABagelTask": 0.05,
    "GrabAFruitTask": 0.05,
    "PickDrillTask": 0.03,
    "PickGlassesTask": 0.05,
    "PickOrangeObjectTask": 0.05,
    "PickUpBluePitcherTask": 0.05,
    "PickUpGreenObjectTask": 0.05,
}


def is_robolab(robot: str | None) -> bool:
    return str(robot or "").startswith("robolab")


def done_line(task: str) -> str:
    """The ``done when`` line of a RoboLab pick-up card under the ``finish`` protocol."""

    from .harness import CODER_FINISH_JUDGED

    if task not in PICK_TASKS:
        raise ValueError(f"RoboLab task {task!r} has no pick-up judging line")
    lift = PICK_TASKS[task]
    return (
        "- done when: the scene is as the instruction wants it, the target object still held by "
        "the gripper with its underside lifted at least "
        f"{lift:.2f} m above the table top when you call `finish` "
        "(lift well clear of the table and do not release "
        f"or drop it before `finish`); {CODER_FINISH_JUDGED}"
    )


def derive(tree: str | Path) -> dict[str, float]:
    """Read ``PICK_TASKS`` directly from a RoboLab tree's ``robolab/tasks/benchmark/*.py``."""

    found: dict[str, float] = {}
    bench = Path(tree) / "robolab" / "tasks" / "benchmark"
    for path in sorted(bench.glob("*.py")):
        parsed = ast.parse(path.read_text())
        task_name: str | None = None
        lift: float | None = None
        for node in ast.walk(parsed):
            if isinstance(node, ast.ClassDef) and node.name.endswith("Task"):
                task_name = node.name
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "DoneTerm"
            ):
                is_pick = any(
                    kw.arg == "func"
                    and isinstance(kw.value, ast.Name)
                    and kw.value.id == "object_picked_up"
                    for kw in node.keywords
                )
                if not is_pick:
                    continue
                for kw in node.keywords:
                    if kw.arg == "params" and isinstance(kw.value, ast.Dict):
                        for k, v in zip(kw.value.keys, kw.value.values, strict=True):
                            if (
                                isinstance(k, ast.Constant)
                                and k.value == "distance"
                                and isinstance(v, ast.Constant)
                            ):
                                lift = float(v.value)
        if task_name and lift is not None:
            found[task_name] = lift
    return found


__all__ = ["PICK_TASKS", "derive", "done_line", "is_robolab"]
