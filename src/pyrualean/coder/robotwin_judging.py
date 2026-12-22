"""How RoboTwin judges the tasks whose check the ``finish`` protocol has to say or keep.

RoboTwin's evaluator checks a task (``check_success`` in ``envs/<task>.py``) after every simulator
step and ends the episode the moment it holds.  Under the ``finish`` protocol
(:mod:`pyrualean.coder.episode_end`) the check is taken when the model calls ``finish``, which is
fair to a
task whose check looks at the final scene (32 of the 50 tasks of RoboTwin 2.0) and unfair to the
others: their check holds only while an object is held, lifted or touched.  So:

* :data:`LATCHED`, 5 tasks whose check marks an event (a bottle shaken in the air, a block struck, a
  bin poured, a lid opened): under ``finish`` the verdict is ``finish(status="success")`` with the
  check
  having held at some native action before (``first_solved_step``), RoboTwin's own verdict on the
  same
  trajectory.  The check at ``finish`` is kept beside it (``ending.official_solved_at_finish``).
  Under
  ``finish`` their ``done when`` line uses :data:`LATCHED_JUDGED` (so the model knows the event
  latches).
* :data:`TASKS`, 11 tasks whose card says what the check needs: 8 whose instruction ends with the
  object held (the check needs it held when ``finish`` is called, and some a place the instruction
  does not name), 2 whose check asks more than their instruction (the basket lifted, the skillet
  raised), and open_laptop, latched as well, whose check counts one arm only (``arm_tag``, set by
  the
  laptop's orientation), which its instructions often do not name: the evaluation client reports it
  (``task_facts``, the card's).  Their ``done when`` line names it, under the ``finish`` protocol
  only.

The numbers are RoboTwin's (``envs/<task>.py`` of ``RoboTwin-main-ea8b211``, :data:`SOURCE_NUMBERS`;
:func:`derive` reads them again, ``tests/test_robotwin_judging.py`` compares when that tree is on
this
machine).  RoboTwin's heights are in its own frame, where the table top is at 0.74 m lowered by up
to
0.03 m per episode; a card is in the canonical frame (table top at z = 0.765), so a height the check
takes as absolute is rendered per episode from the card's ``frame`` (the scene's shift into the
canonical frame, :class:`pyrualean.coder.harness.FrameShift`, written by the host): a height above
the table
top, or a canonical z.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path
from typing import Any

#: RoboTwin's table top before its per-episode lowering (``_base_task.create_table_and_wall``).
TABLE_Z = 0.74
#: ``robot.is_*_gripper_close`` / ``is_*_gripper_open``: the commanded opening below / above this.
GRIP_CLOSED = 0.2
GRIP_OPEN = 0.8

#: The tasks whose verdict under ``finish`` is latched: the check held once before ``finish``.
LATCHED: tuple[str, ...] = (
    "beat_block_hammer",
    "dump_bin_bigbin",
    "open_laptop",
    "shake_bottle",
    "shake_bottle_horizontally",
)

#: The numeric literals of each task's ``check_success`` (sorted, distinct) and the targets it reads
#: (``left_target_pose`` / ``right_target_pose``: x, y), as :func:`derive` reads them.
SOURCE_NUMBERS: dict[str, dict[str, Any]] = {
    "adjust_bottle": {"check": (0, 0.15, 0.9, 1, 2)},
    "grab_roller": {"check": (0.8, 2)},
    "handover_mic": {"check": (0, 0.92, 2)},
    "lift_pot": {"check": (0, 0.03, 0.8, 0.82, 1, 2, 3)},
    "open_laptop": {"check": (0, 0.1, 0.4, 1, 2, 3)},
    "pick_diverse_bottles": {
        "check": (0, 0.1, 0.78, 0.89, 1, 2),
        "targets": {"left_target_pose": (-0.06, -0.105), "right_target_pose": (0.06, -0.105)},
    },
    "pick_dual_bottles": {
        "check": (0, 0.1, 0.78, 0.89, 1, 2),
        "targets": {"left_target_pose": (-0.06, -0.105), "right_target_pose": (0.06, -0.105)},
    },
    "place_bread_skillet": {"check": (0, 0.035, 0.76, 2)},
    "place_can_basket": {"check": (0, 0.02, 0.15, 0.5, 1, 2, 3)},
    "place_object_basket": {"check": (0, 0.02, 0.15, 0.5, 1, 2, 3)},
    "scan_object": {"check": (0, 0.025, 0.07, 1, 3, 4)},
}
#: The gripper thresholds of ``envs/robot/robot.py`` (``is_left_gripper_close`` / ``_open``).
SOURCE_GRIPS = {"close": GRIP_CLOSED, "open": GRIP_OPEN}

#: What a task's line needs from the evaluation client (the card's ``task_facts``).
NEEDS_FACTS: dict[str, tuple[str, ...]] = {"open_laptop": ("arm_tag",)}
#: The tasks whose card says what the check needs, in RoboTwin's terms.
TASKS: tuple[str, ...] = tuple(sorted(SOURCE_NUMBERS))


def _z(value: float) -> str:
    return f"{value:.3f}"


@dataclass(frozen=True)
class _Frame:
    """A card's frame: canonical z of a RoboTwin height, x, y of a RoboTwin point."""

    offset: tuple[float, float, float]

    @property
    def table_native(self) -> float:
        """This scene's table top in RoboTwin's frame (the canonical table top is 0.765)."""

        from .harness import CANONICAL_TABLE_Z

        return CANONICAL_TABLE_Z - self.offset[2]

    def z(self, native: float) -> str:
        return _z(native + self.offset[2])

    def above_table(self, native: float) -> str:
        """An absolute RoboTwin height as a height above this scene's table top."""

        return _z(native - self.table_native)

    def xy(self, x: float, y: float) -> str:
        return f"[{x + self.offset[0]:.3f}, {y + self.offset[1]:.3f}]"

    def x(self, x: float) -> str:
        return _z(x + self.offset[0])


def _frame(frame: Any) -> _Frame:
    if not frame:
        raise ValueError(
            "this RoboTwin task's card states heights of this episode: the card needs `frame` (the "
            "scene's shift into the canonical frame, written by the host)"
        )
    from .harness import FrameShift

    shift = FrameShift.from_json(frame)
    if abs(shift.yaw_deg) > 1e-9:
        raise ValueError("a RoboTwin scene is not turned: its frame has no yaw")
    return _Frame(tuple(float(v) for v in shift.offset))  # type: ignore[arg-type]


def _arm(facts: Any) -> str:
    arm = str((facts or {}).get("arm_tag") or "")
    if arm not in ("left", "right"):
        raise ValueError(
            "open_laptop's card states the arm its check measures: the card needs `task_facts` "
            '{"arm_tag": "left" | "right"} (the evaluation client reports it under finish)'
        )
    return arm


def condition(task: str, frame: Any, facts: Any = None) -> str:
    """What the card's ``done when`` line says the check needs on ``task`` (after "the scene is as
    the instruction wants it"), in the card's frame, with what the client reported (``facts``)."""

    if task not in SOURCE_NUMBERS:
        raise ValueError(f"RoboTwin task {task!r} has no judging line")
    if task == "open_laptop":
        arm = _arm(facts)
        return (
            f", the lid opened by the {arm} arm: the screen "
            "past 40% of its hinge's travel while the "
            f"{arm} gripper's grasp point is within 0.10 m of where a gripper takes the lid (an "
            "opening by the other arm does not count)"
        )
    f = _frame(frame)
    closed = (
        "commanded closed (e.g. `robo.CLOSE`; the check reads the "
        f"gripper command below {GRIP_CLOSED:g}, not the measured opening)"
    )
    opened = f"commanded open (e.g. `robo.OPEN`; command above {GRIP_OPEN:g})"
    if task == "grab_roller":
        return (
            f", the roller still held when you call `finish`: both grippers {closed} "
            f"and its underside at least {f.above_table(0.8)} m above the table top"
        )
    if task == "handover_mic":
        return (
            ", the microphone ending in the hand that receives it, held when you call `finish`: "
            "that "
            f"gripper {closed} and touching it, the hand that passed it {opened}, "
            f"the microphone's head above z = {f.z(0.92)} m and on the receiving "
            f"hand's side (x below {f.x(0)} for the left hand, above it for the right)"
        )
    if task == "lift_pot":
        return (
            ", the pot still lifted when you call `finish`: left gripper on the left handle and "
            "right "
            "gripper on the right handle, with the point 0.025 m behind each hand's grasp point "
            "(`tcp_pos`) along the gripper within 0.03 m of its handle (seat each gripper well "
            "onto "
            "the handle), the pot upright (tilted less than 36 deg) and its underside "
            f"at least {f.above_table(0.82)} m above the table top"
        )
    if task == "scan_object":
        return (
            ", both grippers holding the object and the scanner when you call `finish` and "
            f"{closed}, the object 0 to 0.07 m in front of the scanner's scanning point along the "
            "line the scanner points, and within 0.025 m of that line (every coordinate)"
        )
    if task in ("place_can_basket", "place_object_basket"):
        thing = "can" if task == "place_can_basket" else "object"
        lifted = (
            "the basket still held up when you call `finish`"
            if task == "place_can_basket"
            else "the basket lifted and still held when you call `finish` (the evaluator needs it "
            "lifted, not moved along the table)"
        )
        return (
            f", {lifted}: the basket at least 0.02 m above where it stood and upright (its opening "
            f"tilted less than 60 deg from up), the {thing} in it: touching the basket and not the "
            f"table, at least 0.02 m above where it stood, its position within 0.15 m of the "
            "basket's (the three coordinate differences summed)"
        )
    if task in ("pick_diverse_bottles", "pick_dual_bottles"):
        targets = SOURCE_NUMBERS[task]["targets"]
        left, right = targets["left_target_pose"], targets["right_target_pose"]
        return (
            ", both bottles still held up in front of the robot when you call `finish`: the centre "
            "of the bottle that started on the left within 0.10 m (x and y) of "
            f"{f.xy(*left)}, of the one that started on the right within 0.10 m of {f.xy(*right)}, "
            f"each centre above z = {f.z(0.89)} m"
        )
    if task == "adjust_bottle":
        return (
            ", the bottle still held when you call `finish`: upright, its centre above z = "
            f"{f.z(0.9)} m, and moved outward toward the side its base started on: x below "
            f"{f.x(-0.15)} when the bottle starts lying with its base on the left and cap pointing "
            f"right (the left-arm case), above {f.x(0.15)} when its base starts on the right and "
            "cap points left (the right-arm case)"
        )
    if task == "place_bread_skillet":
        return (
            ", the skillet raised a little when you call `finish` (the evaluator needs it; a "
            "skillet "
            "flat on the table is too low): the bread within 0.035 m (x and y) of the middle of "
            "the "
            "skillet's pan, and both that point and the bread above z = "
            f"{_z(0.76 - TABLE_Z + 0.765)} m, 0.020 m above the table top"
        )
    raise ValueError(f"RoboTwin task {task!r} has no judging line")


#: What a latched task's line says after its condition: the check counts the moment it holds
#: (:data:`LATCHED`), and ``finish`` comes after it.
LATCHED_JUDGED = (
    "the evaluator notes the moment this holds and judges when you call `finish`, so end the "
    "episode "
    "with `finish` once you have done it"
)


def done_line(task: str, frame: Any, facts: Any = None) -> str:
    """The ``done when`` line of a RoboTwin coder card under the ``finish`` protocol."""

    from .harness import CODER_FINISH_JUDGED

    if task in LATCHED and task not in SOURCE_NUMBERS:
        return f"- done when: the scene is as the instruction wants it; {LATCHED_JUDGED}"
    tail = LATCHED_JUDGED if task in LATCHED else CODER_FINISH_JUDGED
    return (
        "- done when: the scene is as the instruction "
        f"wants it{condition(task, frame, facts)}; {tail}"
    )


def is_robotwin(robot: str | None) -> bool:
    return str(robot or "").startswith("robotwin")


def latched(robot: str | None, task: Any, protocol: str) -> bool:
    """Whether an episode's verdict is latched (:data:`LATCHED`, under ``finish`` only)."""

    return protocol == "finish" and is_robotwin(robot) and str(task) in LATCHED


# -- reading the numbers again from a RoboTwin tree ------------------------------------------------


def _numbers(node: ast.AST) -> tuple[Any, ...]:
    return tuple(
        sorted(
            {
                n.value
                for n in ast.walk(node)
                if isinstance(n, ast.Constant)
                and isinstance(n.value, (int, float))
                and not isinstance(n.value, bool)
            }
        )
    )


def derive(tree: str | Path) -> tuple[dict[str, dict[str, Any]], dict[str, float], set[str]]:
    """:data:`SOURCE_NUMBERS`, :data:`SOURCE_GRIPS` and the task names, read from a RoboTwin
    tree.
    """

    envs = Path(tree) / "envs"
    found: dict[str, dict[str, Any]] = {}
    for task in SOURCE_NUMBERS:
        parsed = ast.parse((envs / f"{task}.py").read_text())
        fns = {n.name: n for n in ast.walk(parsed) if isinstance(n, ast.FunctionDef)}
        entry: dict[str, Any] = {"check": _numbers(fns["check_success"])}
        targets = {}
        for node in ast.walk(parsed):
            if (
                isinstance(node, ast.Assign)
                and isinstance(node.targets[0], ast.Attribute)
                and node.targets[0].attr in ("left_target_pose", "right_target_pose")
            ):
                targets[node.targets[0].attr] = tuple(ast.literal_eval(node.value)[:2])
        if targets and task.startswith("pick_"):
            entry["targets"] = targets
        found[task] = entry
    robot = ast.parse((envs / "robot" / "robot.py").read_text())
    grips: dict[str, float] = {}
    for node in ast.walk(robot):
        if isinstance(node, ast.FunctionDef) and node.name in (
            "is_left_gripper_close",
            "is_left_gripper_open",
        ):
            grips["close" if node.name.endswith("close") else "open"] = float(_numbers(node)[-1])
    names = {p.stem for p in envs.glob("*.py") if not p.stem.startswith("_")}
    return found, grips, names


__all__ = [
    "GRIP_CLOSED",
    "GRIP_OPEN",
    "LATCHED",
    "LATCHED_JUDGED",
    "NEEDS_FACTS",
    "SOURCE_GRIPS",
    "SOURCE_NUMBERS",
    "TABLE_Z",
    "TASKS",
    "condition",
    "derive",
    "done_line",
    "is_robotwin",
    "latched",
]
