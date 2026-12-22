"""The prompt is generated from the live library: the API reference of ``robo`` and the task
card.
"""

from __future__ import annotations

from pyrualean.coder import TaskCard, api_reference
from pyrualean.coder.libero_xpl import LiberoDojoRobot
from pyrualean.coder.prompt import EXCEPTIONS, _public_members, constants_of
from pyrualean.coder.robodojo import RobodojoRobot


def test_api_reference_lists_every_public_member_and_result_type():
    text = api_reference(LiberoDojoRobot)
    for name in _public_members(LiberoDojoRobot):
        assert f"robo.{name}" in text, name
    for cls in RobodojoRobot.RESULT_TYPES:
        assert f"class {cls.__name__}(" in text
    assert "robo.OPEN = -1" in text and "robo.CLOSE = 1" in text and "robo.KEEP = 0" in text
    assert "EpisodeFinished" in text and "ToolError(RuntimeError)" in text
    assert "robo.ledger" not in text and "robo.backend" not in text  # host-only helpers stay hidden
    # the reference is the coder API's, whichever robot it is asked for: its constants included
    assert "robo.ARMS = ('left', 'right')" in text
    assert constants_of(LiberoDojoRobot)["ARMS"] == ("right",)


def test_signatures_render_defaults_and_keyword_markers():
    text = api_reference(LiberoDojoRobot)
    assert "robo.move_to(" in text
    assert "    gripper: int = 0,\n" in text and "    path: str = 'auto',\n) -> Move" in text
    assert (
        "robo.image(camera: str = 'cam_head', *, resolution: str = 'high', step: int = -1)" in text
    )
    assert (
        "robo.set_gripper(arm: str, gripper: int, opening: float | None = None) -> Gripper" in text
    )
    assert "robo.task -> str  (read-only attribute)" in text


def test_the_exceptions_say_how_an_episode_can_end():
    text = api_reference(LiberoDojoRobot)
    # the coder robots have no ``done``: no episode ends as "terminated"
    assert EXCEPTIONS.format(reasons="truncated | timeout | cancelled") in text
    assert "terminated |" not in text


def test_task_card_round_trips_through_json(tmp_path):
    card = TaskCard(
        suite="s",
        task=1,
        seed=2,
        task_language="x",
        object_names=["a"],
        eef_pos=[0, 0, 0],
        eef_quat=[0, 0, 0, 1],
        gripper_opening=0.08,
    )
    path = tmp_path / "card.json"
    path.write_text(card.to_json())
    assert TaskCard.from_json(path) == card
    # keys a reader does not know are ignored; the optional blocks are left out when empty
    path.write_text(card.to_json()[:-1] + ', "transfer": true}')
    assert TaskCard.from_json(path) == card
    for key in ("station", "frame", "task_facts"):
        assert f'"{key}"' not in card.to_json()


def test_unwrap_joins_wrapped_lines_and_keeps_the_structure():
    from pyrualean.coder.prompt import _unwrap

    text = "\n".join(
        [
            "robo.move(",
            "    xyz: list[float],",
            "    arm: str = 'right',",
            ") -> Move",
            "    Move the arm to a point,",
            "    in metres.",
            "",
            "    The arm reaches about 0.8 m from the",
            "    base: a target farther away needs a base move.",
            "    Args:",
            "        xyz: the target,",
            "            in metres.",
            "        arm: ``left`` or",
            "            ``right``.",
            "    Raises:",
            "        ToolError: the service failed or the",
            "        prompt was rejected.",
            "",
            "Constants:",
            "    robo.OPEN = -1",
            "    robo.CLOSE = 1",
        ]
    )
    assert _unwrap(text).splitlines() == [
        "robo.move(",
        "    xyz: list[float],",
        "    arm: str = 'right',",
        ") -> Move",
        "    Move the arm to a point, in metres.",
        "",
        "    The arm reaches about 0.8 m from the base: a target farther away needs a base move.",
        "    Args:",
        "        xyz: the target, in metres.",
        "        arm: ``left`` or ``right``.",
        "    Raises:",
        "        ToolError: the service failed or the prompt was rejected.",
        "",
        "Constants:",
        "    robo.OPEN = -1",
        "    robo.CLOSE = 1",
    ]


def test_api_reference_has_one_line_per_paragraph():
    text = api_reference(LiberoDojoRobot)
    assert "Args:\n" in text and "\nMethods and attributes of `robo`:\n" in text
    body = [line for line in text.splitlines() if line.startswith("    ") and line.strip()]
    assert not any(line.rstrip().endswith((" the", " a", " of")) for line in body)


def test_coder_harness_prompts_have_one_line_per_paragraph_across_embodiments():
    from pyrualean.coder import get_adapter, harness
    from pyrualean.coder.play import build_prompt

    sim_dual = {**harness.ROBODOJO_ARX_X5.to_json(), "judging": "sim"}
    one_arm = {
        "body": "Single-arm station: one Panda arm at a table",
        "arms": ["right"],
        "joints": 7,
        "action_step_rad": 0.15,
        "bases": {"right": [0.0, -0.45, 0.765]},
        "table_top_z": 0.765,
        "gripper": {
            "kind": "parallel two-finger",
            "zero_m": 0.001,
            "span_m": 0.083,
            "max_m": 0.084,
        },
        "cameras": [
            {
                "name": "cam_head",
                "mount": "fixed",
                "rows": 720,
                "cols": 1280,
                "fov_deg": [104.0, 71.6],
                "left_on_left": True,
            },
            {
                "name": "cam_right_wrist",
                "mount": "right wrist",
                "rows": 720,
                "cols": 1280,
                "fov_deg": [87.6, 56.7],
            },
        ],
        "tip_keep_m": 0.002,
        "joint_keep_m": 0.015,
        "judging": "sim",
        "reach": {
            "heights_m": [0.8, 0.9, 1.0],
            "y_m": {"90": [0.4, 0.4, 0.4], "60": [0.5, 0.5, 0.5], "45": [0.5, 0.5, 0.5]},
        },
    }
    cards = {
        "libero_xpl": TaskCard(
            suite="libero_spatial",
            task=0,
            seed=0,
            task_language="Pick the bowl.",
            object_names=[],
            max_env_steps=220,
            robot="libero_xpl",
            station=one_arm,
        ),
        "robodojo_xpl": TaskCard(
            suite="arx_x5",
            task="stack_blocks",
            seed=0,
            task_language="Stack red on green.",
            object_names=[],
            max_env_steps=400,
            robot="robodojo_xpl",
        ),
        "robotwin_xpl": TaskCard(
            suite="demo_randomized",
            task="open_laptop",
            seed=0,
            task_language="Open laptop.",
            object_names=[],
            max_env_steps=400,
            robot="robotwin_xpl",
            station=sim_dual,
            frame={"offset": [0.0, -0.45, 0.025], "yaw_deg": 0.0},
            task_facts={"arm_tag": "left"},
        ),
        "robolab_xpl": TaskCard(
            suite="robolab120",
            task="BananaInBowlTask",
            seed=0,
            task_language="Put banana in bowl.",
            object_names=[],
            max_env_steps=750,
            robot="robolab_xpl",
            station=one_arm,
        ),
    }
    for robot, card in cards.items():
        for max_calls in (100, None):
            for episode_end in ("finish", "evaluator"):
                prompt = build_prompt(
                    card, adapter=get_adapter(robot), max_calls=max_calls, episode_end=episode_end
                )
                contract, rest = prompt.split("# API reference")
                # Contract: no 2-space indented bullet continuations and no wrapped trailing
                # articles/prepositions
                for line in contract.splitlines():
                    assert not line.startswith("  "), f"{robot}: {line!r}"
                    assert not line.rstrip().endswith(
                        (" the", " a", " of", " or", " is", " through", " stays")
                    ), f"{robot}: {line!r}"
                # API reference: no mid-paragraph wrapped body lines
                api_body = [
                    entry
                    for entry in rest.split("# Task card")[0].splitlines()
                    if entry.startswith("    ") and entry.strip()
                ]
                assert not any(
                    entry.rstrip().endswith((" the", " a", " of", " or", " and"))
                    for entry in api_body
                ), robot
                # Task card: every line starts with '#', '- ', or '  - '
                for line in prompt[prompt.index("# Task card") :].splitlines():
                    assert line.startswith(("# ", "- ", "  - ")), f"{robot}: {line!r}"
