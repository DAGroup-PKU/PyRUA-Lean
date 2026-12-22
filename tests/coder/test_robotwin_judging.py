"""RoboTwin's judging under the finish protocol: the ten card lines and the five latched tasks (card
version 6)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from pyrualean.coder import harness
from pyrualean.coder import robotwin_judging as rj
from pyrualean.coder.episode_end import outcome
from pyrualean.coder.prompt import TaskCard

#: A RoboTwin checkout to read the numbers from (``ROBOTWIN_SOURCE_ROOT``).
TREE = Path(os.environ.get("ROBOTWIN_SOURCE_ROOT") or "/nonexistent")
#: A recorded frame (an episode of adjust_bottle, seed 100000):
#: RoboTwin's table top measured at 0.73764 (lowered by about 2.2 cm), the bases' midpoint 4.65 mm
#: right of x = 0.
FRAME = {
    "offset": [-0.004650000000000015, -0.031000000000000028, 0.02736403922383923],
    "yaw_deg": 0.0,
}


@pytest.mark.skipif(
    not (TREE / "envs").is_dir(), reason="set ROBOTWIN_SOURCE_ROOT to a RoboTwin checkout"
)
def test_the_numbers_are_robotwins():
    found, grips, names = rj.derive(TREE)
    assert found == rj.SOURCE_NUMBERS
    assert grips == rj.SOURCE_GRIPS == {"close": 0.2, "open": 0.8}
    assert set(rj.TASKS) <= names and set(rj.LATCHED) <= names
    # open_laptop is latched and has a line (its arm); no other task is both
    assert set(rj.TASKS) & set(rj.LATCHED) == {"open_laptop"}


def test_every_number_on_a_line_comes_from_the_check():
    """The thresholds the sentences name are among their task's literals (heights converted)."""

    for task in rj.TASKS:
        check = set(rj.SOURCE_NUMBERS[task]["check"])
        line = rj.done_line(task, FRAME, {"arm_tag": "left"})
        for value, words in (
            (0.03, "within 0.03 m"),
            (0.07, "0 to 0.07 m"),
            (0.025, "within 0.025 m"),
            (0.02, "0.02 m above where"),
            (0.15, "within 0.15 m"),
            (0.035, "within 0.035 m"),
            (0.1, "within 0.10 m"),
        ):
            if words in line:
                assert value in check, (task, words)


def test_heights_are_this_episodes():
    f = rj._frame(FRAME)
    table = 0.765 - FRAME["offset"][2]
    assert f.table_native == pytest.approx(table) and f.table_native == pytest.approx(
        0.73764, abs=1e-5
    )
    # an absolute RoboTwin height becomes a height above this table top, or a canonical z
    assert "underside at least 0.062 m above the table top" in rj.done_line("grab_roller", FRAME)
    assert "head above z = 0.947 m" in rj.done_line("handover_mic", FRAME)
    assert "each centre above z = 0.917 m" in rj.done_line("pick_dual_bottles", FRAME)
    assert "of [-0.065, -0.136]" in rj.done_line("pick_dual_bottles", FRAME)
    assert (
        "x below -0.155 when the bottle starts lying with its base on the left and cap pointing "
        "right "
        "(the left-arm case), above 0.145"
    ) in rj.done_line("adjust_bottle", FRAME)
    assert "commanded closed" in rj.done_line("grab_roller", FRAME)
    assert "opening below" not in rj.done_line("grab_roller", FRAME)
    assert "commanded open" in rj.done_line("handover_mic", FRAME)
    assert "0.025 m behind each hand's grasp point" in rj.done_line("lift_pot", FRAME)
    assert "((" not in rj.done_line("scan_object", FRAME)
    # a height RoboTwin takes from its table is the same on every card: 0.02 m above the table top
    assert "above z = 0.785 m, 0.020 m above the table top" in rj.done_line(
        "place_bread_skillet", FRAME
    )
    lower = {"offset": [FRAME["offset"][0], FRAME["offset"][1], 0.765 - 0.71], "yaw_deg": 0.0}
    assert "underside at least 0.090 m above the table top" in rj.done_line("grab_roller", lower)
    assert rj.done_line("place_bread_skillet", lower) == rj.done_line("place_bread_skillet", FRAME)


def test_open_laptop_names_the_arm_its_check_measures():
    for arm in ("left", "right"):
        line = rj.done_line("open_laptop", None, {"arm_tag": arm})
        assert line == (
            "- done when: the scene is as the instruction "
            f"wants it, the lid opened by the {arm} arm: "
            f"the screen past 40% of its hinge's travel while the {arm} gripper's grasp point is "
            "within 0.10 m of where a gripper takes the lid (an opening by the other arm does not "
            "count); the evaluator notes the moment this holds and judges when you call "
            "`finish`, so "
            "end the episode with `finish` once you have done it"
        )
    assert {0.4, 0.1} <= set(rj.SOURCE_NUMBERS["open_laptop"]["check"])
    with pytest.raises(ValueError, match="needs `task_facts`"):
        rj.done_line("open_laptop", FRAME, None)
    with pytest.raises(ValueError, match="needs `task_facts`"):
        rj.done_line("open_laptop", FRAME, {"arm_tag": "both"})
    card = TaskCard(
        suite="demo_randomized",
        task="open_laptop",
        seed=100000,
        task_language="Open it.",
        object_names=[],
        robot="robotwin_xpl",
        frame=FRAME,
        task_facts={"arm_tag": "left"},
    )
    assert json.loads(card.to_json())["task_facts"] == {"arm_tag": "left"}
    assert harness.judging_lines(
        "sim", "open_laptop", "finish", robot="robotwin_xpl", facts={"arm_tag": "left"}
    ) == [rj.done_line("open_laptop", None, {"arm_tag": "left"})]


def test_a_line_needs_the_episodes_frame():
    with pytest.raises(ValueError, match="needs `frame`"):
        rj.done_line("grab_roller", None)
    with pytest.raises(ValueError, match="no judging line"):
        rj.done_line("stack_blocks_two", FRAME)
    assert rj.done_line("shake_bottle", FRAME).endswith(rj.LATCHED_JUDGED)


def test_judging_lines_by_protocol_and_robot():
    ok = harness.judging_lines("sim", "lift_pot", "finish", robot="robotwin_xpl", frame=FRAME)
    assert ok == [rj.done_line("lift_pot", FRAME)]
    assert ok[0].startswith(
        "- done when: the scene is as the instruction wants it, the pot still lifted"
    )
    assert ok[0].endswith(harness.CODER_FINISH_JUDGED)
    # the evaluator protocol: card version 3's line, whatever the task
    assert harness.judging_lines(
        "sim", "lift_pot", "evaluator", robot="robotwin_xpl", frame=FRAME
    ) == [harness.CODER_SIM_JUDGED_LINE]
    # latched event tasks get LATCHED_JUDGED under finish
    assert harness.judging_lines(
        "sim", "shake_bottle", "finish", robot="robotwin_xpl", frame=FRAME
    ) == [rj.done_line("shake_bottle", FRAME)]
    # a task judged on the final scene, LIBERO: the generic line
    for robot, task in (
        ("robotwin_xpl", "stack_blocks_two"),
        ("libero_xpl", 3),
    ):
        assert harness.judging_lines("sim", task, "finish", robot=robot, frame=FRAME) == [
            harness.CODER_SIM_FINISH_LINE
        ]
    assert harness.CODER_CARD_VERSION == 6


def test_the_card_keeps_its_frame():
    card = TaskCard(
        suite="demo_randomized",
        task="lift_pot",
        seed=100000,
        task_language="Lift the pot.",
        object_names=[],
        robot="robotwin_xpl",
        frame=FRAME,
    )
    data = json.loads(card.to_json())
    assert data["frame"] == FRAME
    assert "frame" not in json.loads(
        TaskCard(suite="s", task="t", seed=0, task_language="x", object_names=[]).to_json()
    )


def test_a_latched_task_counts_the_check_that_held_before_finish():
    success = {"status": "success", "summary": "shaken"}
    # held at native action 40, the bottle put down before finish: solved, the check at finish kept
    # beside it
    end = outcome(
        "finish",
        finish=success,
        solved_at_end=False,
        first_solved_step=40,
        ended="finish",
        latched=True,
    )
    assert end["success"] is True and end["solved_at_finish"] is True
    assert end["official_solved_at_finish"] is False and end["judged"] == "latched"
    # never held: not solved
    end = outcome(
        "finish",
        finish=success,
        solved_at_end=False,
        first_solved_step=None,
        ended="finish",
        latched=True,
    )
    assert end["success"] is False and end["official_solved_at_finish"] is False
    # held, but finish("failure"): not solved
    end = outcome(
        "finish",
        finish={"status": "failure"},
        solved_at_end=False,
        first_solved_step=40,
        latched=True,
    )
    assert end["success"] is False
    # no finish (the budget ran out): not solved
    end = outcome(
        "finish",
        finish=None,
        solved_at_end=False,
        first_solved_step=40,
        ended="evaluator",
        latched=True,
    )
    assert end["success"] is False and end["solved_at_finish"] is None
    # the evaluator protocol, and every other task: the record has no new key
    for record in (
        outcome("evaluator", finish=None, solved_at_end=True, ended="evaluator", latched=True),
        outcome(
            "finish", finish=success, solved_at_end=False, first_solved_step=40, ended="finish"
        ),
    ):
        assert "judged" not in record and "official_solved_at_finish" not in record
    assert rj.latched("robotwin_xpl", "shake_bottle", "finish")
    assert not rj.latched("robotwin_xpl", "shake_bottle", "evaluator")
    assert not rj.latched("robotwin_xpl", "lift_pot", "finish")
    assert not rj.latched("libero_xpl", "shake_bottle", "finish")
