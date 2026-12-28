"""One episode end to end (``pyrualean.coder.play``): a scripted host over the fake backend of
``conftest.py``, the model served by a scripted transport, the record ``play_episode`` writes, and
the settings of the command line."""

from __future__ import annotations

import copy
import inspect
import json
import sys
import types
from dataclasses import dataclass
from typing import Any

import pytest

from pyrualean.coder import harness, play
from pyrualean.coder import openai_runtime as orun
from pyrualean.coder.hosts.common import RESULT_SCHEMA
from pyrualean.coder.libero_xpl import LiberoDojoRobot
from pyrualean.coder.prompt import TaskCard
from pyrualean.coder.qwen_layout import format_tool_call
from pyrualean.coder.robots import RobotAdapter, get_adapter
from pyrualean.coder.sandbox import DESCRIPTION

#: A one-arm station in the canonical frame (numbers invented for the test).
STATION = {
    "body": "a single-arm station: one arm at a table",
    "arms": ["right"],
    "joints": 7,
    "action_step_rad": 0.2,
    "bases": {"right": [0.0, -0.45, 0.777]},
    "table_top_z": 0.765,
    "gripper": {"kind": "parallel two-finger", "zero_m": 0.001, "span_m": 0.076, "max_m": 0.077},
    "cameras": [
        {
            "name": "cam_head",
            "mount": "fixed",
            "rows": 480,
            "cols": 640,
            "fov_deg": [57.8, 45.0],
            "left_on_left": False,
        },
        {
            "name": "cam_right_wrist",
            "mount": "right wrist",
            "rows": 480,
            "cols": 640,
            "fov_deg": [91.3, 75.0],
        },
    ],
    "tip_keep_m": 0.002,
    "joint_keep_m": 0.015,
    "judging": "sim",
    "reach": {
        "heights_m": [0.8, 0.9, 1.0],
        "y_m": {"90": [0.35, 0.36, 0.36], "60": [0.42, 0.44, 0.44], "45": [0.44, 0.46, 0.47]},
    },
}

PICK_AND_PLACE = (
    "bowl = robo.locate('the black bowl')\n"
    "robo.move_to(list(bowl.center_xyz))\n"
    "robo.set_gripper('right', robo.CLOSE)\n"
    "robo.move_to([0.05, 0.15, 0.85], gripper=robo.CLOSE)\n"
    "print(robo.set_gripper('right', robo.OPEN).holding)\n"
)


@dataclass(frozen=True)
class Cell:
    suite: str = "libero_goal"
    task: int = 0
    seed: int = 0
    max_episode_steps: int = 300
    cuda_device: int | None = None


@pytest.fixture
def host(backend, monkeypatch, tmp_path):
    """A host module that boots the fake backend, registered as robot ``libero_xpl``'s."""

    module = types.ModuleType("scripted_play_host")
    module.EPISODE_END_OPTION = True
    module.booted = []

    def boot(cell, out_dir, **options):
        module.booted.append(options)
        return backend, []

    def dump_card(toolkit, cell, out_dir):
        images = {}
        (out_dir / "card").mkdir(exist_ok=True)
        for camera in ("cam_head", "cam_right_wrist"):
            path = out_dir / "card" / f"{camera}.png"
            path.write_bytes(toolkit.artifact(f"{camera}.png", 0))
            images[camera] = str(path)
        card = TaskCard(
            suite=cell.suite,
            task=cell.task,
            seed=cell.seed,
            task_language=toolkit.TASK,
            object_names=[],
            images=images,
            max_env_steps=toolkit.STEP_LIMIT,
            robot="libero_xpl",
            station=STATION,
            facts={"right arm initial grasp point [x, y, z]": "[0.000, -0.180, 1.000] m"},
        )
        (out_dir / "card.json").write_text(card.to_json())
        return card

    module.boot = boot
    module.make_backend = lambda toolkit: toolkit
    module.dump_card = dump_card
    monkeypatch.setitem(sys.modules, module.__name__, module)
    adapter = RobotAdapter(name="libero_xpl", robot_cls=LiberoDojoRobot, host=module.__name__)
    monkeypatch.setattr(play, "get_adapter", lambda name: adapter)
    monkeypatch.chdir(tmp_path)  # an episode moves into its workspace; pytest moves back
    for name in ("OPENAI_BASE_URL", "PYRUALEAN_BASE_URL", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    return module


def _serve(monkeypatch, replies: list[Any]) -> list[dict[str, Any]]:
    """Serve ``replies`` (raw reply texts, or ``(status, payload)``) in order; return the
    requests.
    """

    requests: list[dict[str, Any]] = []

    def transport(api_key):
        def post(url, body, timeout_s):
            requests.append({"url": url, "body": copy.deepcopy(body), "api_key": api_key})
            item = replies.pop(0) if replies else (400, {"error": "no more replies"})
            if isinstance(item, tuple):
                return item
            message = {"role": "assistant", "content": item}
            return 200, {
                "choices": [{"message": message, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10},
            }

        return post

    monkeypatch.setattr(orun, "httpx_transport", transport)
    return requests


def test_an_episode_runs_end_to_end_and_records_how_it_ended(host, backend, monkeypatch, tmp_path):
    requests = _serve(
        monkeypatch,
        [
            "Placing the bowl.\n\n" + format_tool_call("python", {"code": PICK_AND_PLACE}),
            format_tool_call(
                "finish", {"status": "success", "summary": "the bowl is on the plate"}
            ),
        ],
    )
    monkeypatch.setenv("OPENAI_API_KEY", "key-from-the-environment")
    out = tmp_path / "ep"
    result = play.play_episode(
        Cell(),
        out,
        model="m",
        robot="libero_xpl",
        base_url="http://provider.test/v1",
        wire_format="coder",
        api_key_env="OPENAI_API_KEY",
    )

    assert result["status"] == "completed" and result["error"] is None, result
    assert result["schema"] == RESULT_SCHEMA and result["robot"] == "libero_xpl"
    assert result["environment_success"] is True and result["finish"]["status"] == "success"
    assert result["ending"] == {
        "protocol": "finish",
        "ended_by": "finish",
        "finish_status": "success",
        "solved_at_finish": True,
        "solved_at_end": True,
        "first_solved_step": backend.first_solved_step,
        "solved_within_budget": True,
        "success": True,
    }
    assert result["task_language"] == backend.TASK and result["max_turns"] == play.EVAL_MAX_TURNS
    assert (
        result["tool_turns"] == 2
        and result["stateful_calls"] == 4
        and result["env_steps"] == backend.frames
    )
    assert result["calls"] == len((out / "calls.jsonl").read_text().splitlines())
    hosted = result["host"]
    assert hosted["harness"] == {"name": "coder", "version": harness.CODER_VERSION}
    assert (
        hosted["coder_card_version"] == harness.CODER_CARD_VERSION
        and hosted["episode_end"] == "finish"
    )
    assert hosted["runtime"] == "openai" and hosted["sandbox"] == DESCRIPTION
    assert hosted["boot_options"] == {"episode_end": "finish"} and host.booted == [
        {"episode_end": "finish"}
    ]
    assert hosted["base_url"] == "http://provider.test/v1"
    # the prompt on disk is build_prompt's, for the card the host wrote
    card = TaskCard.from_json(out / "card.json")
    prompt = (out / "prompt.txt").read_text()
    assert prompt == play.build_prompt(
        card, adapter=get_adapter("libero_xpl"), max_calls=play.EVAL_MAX_TURNS
    )
    assert result["prompt"]["chars"] == len(prompt) and len(result["prompt"]["images"]) == 2
    # every request carried the settings of the evaluation, and the key from the environment
    for request in requests:
        body = request["body"]
        assert body["temperature"] == 0.6 and body["max_tokens"] == 8192
        assert body["top_p"] == 0.95 and body["top_k"] == 20
        assert body["chat_template_kwargs"] == {"enable_thinking": False}
        assert request["api_key"] == "key-from-the-environment"
    assert (
        result["generation"]["options"]["max_replies"] == 120
        and result["generation"]["options"]["nudges"] == 20
    )
    assert result["generation"]["sandbox_flags"] == []
    # what is on disk is what was returned
    assert json.loads((out / "result.json").read_text()) == json.loads(json.dumps(result))
    turns = json.loads((out / "tool_turns.json").read_text())
    assert [t["tool"] for t in turns] == ["python", "finish"] and turns[0]["terminated"] is True
    assert (out / "messages.json").is_file() and (out / "workspace" / "cell_001.py").is_file()


@pytest.mark.parametrize("episode_end", ["finish", "evaluator"])
def test_motion_after_finish_cannot_solve_the_episode(episode_end, host, monkeypatch, tmp_path):
    finish = format_tool_call("finish", {"status": "success", "summary": "placed"})
    move = format_tool_call("python", {"code": PICK_AND_PLACE})
    _serve(monkeypatch, [finish + "\n" + move])
    result = play.play_episode(
        Cell(),
        tmp_path / "ep",
        model="m",
        robot="libero_xpl",
        base_url="http://provider.test/v1",
        wire_format="coder",
        episode_end=episode_end,
    )
    assert result["status"] == "completed" and result["ending"]["ended_by"] == "finish"
    assert result["env_steps"] == 0
    assert result["ending"]["solved_at_finish"] is False
    assert result["ending"]["solved_within_budget"] is False
    assert result["environment_success"] is False


def test_the_settings_of_the_evaluation_are_keywords_of_the_runtime():
    params = inspect.signature(orun.run_openai_agent).parameters
    assert set(play.EVAL_OPENAI_OPTIONS) <= set(params)
    assert play.EVAL_MAX_TURNS == 100 and play.EVAL_BUDGET_S == 43200.0
    assert (
        play.EVAL_OPENAI_OPTIONS["thinking"] is False
        and play.EVAL_OPENAI_OPTIONS["temperature"] == 0.6
    )


def test_a_spent_call_budget_without_finish_is_not_a_success(host, monkeypatch, tmp_path):
    _serve(monkeypatch, [format_tool_call("python", {"code": f"print({n})"}) for n in range(3)])
    result = play.play_episode(
        Cell(),
        tmp_path / "ep",
        model="m",
        robot="libero_xpl",
        base_url="http://provider.test/v1",
        wire_format="coder",
        api_key_env="OPENAI_API_KEY",
        max_turns=1,
    )
    assert result["status"] == "call_budget" and result["reason"] == "call budget exhausted (1)"
    assert result["environment_success"] is False and result["finish"] is None
    assert result["ending"]["ended_by"] == "call_budget" and result["tool_turns"] == 3


def test_a_model_server_that_fails_before_any_call_is_retried_then_reported(
    host, monkeypatch, tmp_path
):
    monkeypatch.setattr(play.time, "sleep", lambda seconds: None)
    requests = _serve(
        monkeypatch, [(400, {"error": "bad request"}), (400, {"error": "bad request"})]
    )
    result = play.play_episode(
        Cell(),
        tmp_path / "ep",
        model="m",
        robot="libero_xpl",
        base_url="http://provider.test/v1",
        wire_format="coder",
        api_key_env="OPENAI_API_KEY",
        max_attempts=2,
    )
    assert len(requests) == 2 and result["planner_attempts"] == 2
    assert (
        result["status"] == "planner_error" and result["reason"] == "model server error mid-episode"
    )
    assert any(note.startswith("attempt 1: the model server failed") for note in result["notes"])
    assert result["environment_success"] is False and result["tool_turns"] == 0


def test_a_host_that_fails_to_boot_is_recorded(host, monkeypatch, tmp_path):
    def boot(cell, out_dir, **options):
        raise RuntimeError("no simulator here")

    monkeypatch.setattr(host, "boot", boot)
    result = play.play_episode(
        Cell(), tmp_path / "ep", model="m", robot="libero_xpl", base_url="http://x.test/v1"
    )
    assert result["status"] == "boot_error" and result["error"] == {
        "type": "RuntimeError",
        "message": "no simulator here",
    }
    assert result["notes"] == ["host failed before the agent started"] and result["calls"] == 0
    assert json.loads((tmp_path / "ep" / "result.json").read_text())["status"] == "boot_error"


def test_an_episode_without_a_model_endpoint_is_refused_before_the_agent_starts(
    host, monkeypatch, tmp_path
):
    requests = _serve(monkeypatch, [])
    result = play.play_episode(Cell(), tmp_path / "ep", model="m", robot="libero_xpl")
    assert result["status"] != "completed" and "no model endpoint" in result["error"]["message"]
    assert requests == [] and result["tool_turns"] == 0 and result["environment_success"] is False
    # the environment's endpoint is used when none is passed
    monkeypatch.setenv("OPENAI_BASE_URL", "http://from-the-environment.test/v1")
    _serve(monkeypatch, [format_tool_call("finish", {"status": "stuck", "summary": "s"})])
    again = play.play_episode(
        Cell(), tmp_path / "again", model="m", robot="libero_xpl", wire_format="coder"
    )
    assert (
        again["status"] == "completed"
        and again["host"]["base_url"] == "http://from-the-environment.test/v1"
    )


def test_the_command_line_runs_the_settings_of_the_evaluation(tmp_path):
    parser, host = play.build_parser("robodojo_xpl")
    args = parser.parse_args(["--task", "stack_blocks", "--out", str(tmp_path)])
    assert play.openai_options(args) == play.EVAL_OPENAI_OPTIONS
    options = play.episode_options(args, "robodojo_xpl", host)
    assert options["model"] == "PyRUA-Coder-1.0" and options["robot"] == "robodojo_xpl"
    assert (
        options["max_turns"] == 100
        and options["budget_s"] == 43200.0
        and options["episode_end"] == "finish"
    )
    assert options["boot_options"] == host.boot_options(args)
    # every option is a keyword of play_episode
    inspect.signature(play.play_episode).bind(host.cell_from_args(args), tmp_path, **options)
    changed = parser.parse_args(
        [
            "--task",
            "stack_blocks",
            "--out",
            str(tmp_path),
            "--temperature",
            "0.2",
            "--top-k",
            "5",
            "--episode-end",
            "evaluator",
            "--max-replies",
            "7",
        ]
    )
    sampled = play.openai_options(changed)
    assert sampled["temperature"] == 0.2 and sampled["extra_body"] == {"top_p": 0.95, "top_k": 5}
    assert (
        sampled["max_replies"] == 7
        and play.episode_options(changed, "robodojo_xpl", host)["episode_end"] == "evaluator"
    )
    assert play.EVAL_OPENAI_OPTIONS["extra_body"] == {
        "top_p": 0.95,
        "top_k": 20,
    }  # the defaults are untouched
    with pytest.raises(SystemExit):
        parser.parse_args(
            ["--task", "stack_blocks", "--out", str(tmp_path), "--episode-end", "judge"]
        )


def test_build_prompt_takes_the_robot_of_the_card():
    card = TaskCard(
        suite="libero_goal",
        task=0,
        seed=0,
        task_language="Open the drawer.",
        object_names=[],
        max_env_steps=300,
        robot="libero_xpl",
        station=STATION,
    )
    prompt = play.build_prompt(card)
    assert prompt == play.build_prompt(
        card, adapter=get_adapter("libero_xpl"), max_calls=100, episode_end="finish"
    )
    assert (
        "- budgets: 300 native actions (a motion call spends one or more), 100 `python` calls"
        in prompt
    )
    with pytest.raises(ValueError, match="unknown robot"):
        play.build_prompt(
            TaskCard(suite="s", task=0, seed=0, task_language="x", object_names=[], robot="nao")
        )


def test_custom_model_structured_tool_history(host, monkeypatch, tmp_path):
    """A second request must answer the first tool call with its original ID."""
    from pyrualean.cli import main

    def response(name, arguments):
        call = {
            "id": "id-" + name,
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments)},
        }
        return 200, {
            "choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [call]}}]
        }

    replies = [
        response("python", {"code": PICK_AND_PLACE}),
        response("finish", {"status": "success", "summary": "placed"}),
    ]
    requests = _serve(monkeypatch, replies)
    monkeypatch.setenv("PYRUA_CODER_API_KEY", "team-test")
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated")
    from pyrualean.coder.hosts import libero_dojo

    for attr in ("add_cell_args", "add_boot_args", "boot_options"):
        setattr(host, attr, getattr(libero_dojo, attr))
    host.cell_from_args = lambda args: Cell()
    out = tmp_path / "episode"
    assert (
        main(
            [
                "coder",
                "play",
                "--base-url",
                "http://provider.test/v1",
                "--model",
                "mine",
                "--suite",
                "libero_goal",
                "--task",
                "0",
                "--out",
                str(out),
            ]
        )
        == 0
    )
    assert len(requests) == 2 and all(req["api_key"] is None for req in requests)
    body = requests[-1]["body"]
    assert not {"separate_reasoning", "top_k", "chat_template_kwargs", "store"} & body.keys()
    assert body["model"] == "mine"
    history = body["messages"]
    assert history[1]["tool_calls"][0]["id"] == "id-python"
    assert history[2]["role"] == "tool" and history[2]["tool_call_id"] == "id-python"
    assert json.loads((out / "result.json").read_text())["environment_success"]


def test_cli_team_service_defaults(host, monkeypatch, tmp_path):
    from pyrualean.cli import main
    from pyrualean.coder import provider
    from pyrualean.coder.hosts import libero_dojo

    for attr in ("add_cell_args", "add_boot_args", "boot_options"):
        setattr(host, attr, getattr(libero_dojo, attr))
    host.cell_from_args = lambda args: Cell()
    replies = [format_tool_call("finish", {"status": "stuck", "summary": "nothing to do"})]
    requests = _serve(monkeypatch, replies)
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated")
    monkeypatch.setenv(provider.HOSTED_KEY, "team-test")
    args = [
        "coder",
        "play",
        "--suite",
        "libero_goal",
        "--task",
        "0",
        "--out",
        str(tmp_path / "team"),
    ]
    assert main(args) == 0
    assert len(requests) == 1
    request = requests[0]
    assert request["url"] == provider.HOSTED + "/chat/completions"
    assert request["api_key"] == "team-test"
    assert request["body"]["model"] == provider.MODEL
    assert request["body"]["chat_template_kwargs"] == {"enable_thinking": False}
    assert request["body"]["top_k"] == 20
    assert "team-test" not in (tmp_path / "team/result.json").read_text()
    with pytest.raises(SystemExit):
        main(args)
