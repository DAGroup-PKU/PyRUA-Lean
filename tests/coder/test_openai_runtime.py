"""Offline checks of the OpenAI chat-completions runtime (``pyrualean.coder.openai_runtime``).

The provider is a scripted ``transport`` (no network): each call returns the next canned chat
completion, in the ``qwen`` layout (the reply's raw text, its tool calls written in it).  The robot
is the fake LIBERO-shaped backend of ``conftest.py`` behind a real ``ArmToolkit``.
"""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any

import pytest

from pyrualean.coder import openai_runtime as orun
from pyrualean.coder.arms import ArmToolkit
from pyrualean.coder.harness import CODER_NUDGE_TEXT
from pyrualean.coder.qwen_layout import format_tool_call, wrap

USAGE = {
    "prompt_tokens": 1000,
    "completion_tokens": 50,
    "prompt_tokens_details": {"cached_tokens": 600},
    "completion_tokens_details": {"reasoning_tokens": 20},
}


def _reply(
    calls: list[tuple[str, dict[str, str]]] | None = None,
    text: str = "",
    reasoning: str = "",
    usage: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """A completion as SGLang returns it for the qwen layout with thinking on: the raw reply, its
    reasoning before ``</think>``, then the text and the calls in Qwen's XML form."""

    body = "\n".join(format_tool_call(name, args) for name, args in calls or [])
    if text:
        body = text + ("\n\n" + body if body else "")
    message = {"role": "assistant", "content": f"{reasoning}\n</think>\n\n{body}"}
    return {"choices": [{"message": message, "finish_reason": "stop"}], "usage": usage or USAGE}


class ScriptedTransport:
    def __init__(self, replies: list[Any]) -> None:
        self.replies = list(replies)
        self.requests: list[dict[str, Any]] = []

    def __call__(self, url: str, body: dict[str, Any], timeout_s: float) -> tuple[int, Any]:
        # ``body["messages"]`` is the runtime's live list: snapshot it.
        self.requests.append({"url": url, "body": copy.deepcopy(body), "timeout_s": timeout_s})
        if not self.replies:
            raise AssertionError("transport called more times than scripted")
        item = self.replies.pop(0)
        if isinstance(item, Exception):
            raise item
        if isinstance(item, tuple):
            return item
        return 200, item


@pytest.fixture
def card_images(tmp_path: Path) -> list[Path]:
    from PIL import Image

    paths = []
    for name in ("cam_head.png", "cam_right_wrist.png"):
        path = tmp_path / "card" / name
        path.parent.mkdir(exist_ok=True)
        Image.new("RGB", (640, 480), (10, 20, 30)).save(path)
        paths.append(path)
    return paths


def _toolkit(robo: Any, tmp_path: Path, **kwargs: Any) -> ArmToolkit:
    return ArmToolkit(robo, workspace=tmp_path / "ws", **kwargs)


def _run(
    toolkit: ArmToolkit, transport: ScriptedTransport, tmp_path: Path, images: list[Path], **kw
):
    return orun.run_openai_agent(
        "PROMPT TEXT",
        images,
        toolkit,
        model="test-model",
        base_url=kw.pop("base_url", "http://provider.test/v1"),
        api_key="k",
        max_turns=kw.pop("max_turns", None),
        budget_s=kw.pop("budget_s", 600.0),
        out_dir=tmp_path / "out",
        transport=transport,
        sleep=lambda s: None,
        **kw,
    )


def _parts_text(parts: list[dict[str, Any]]) -> str:
    return "".join(p["text"] if p["type"] == "text" else "<IMG>" for p in parts)


def _results(message: dict[str, Any]) -> list[dict[str, Any]]:
    """The tool results an observation message carries: the JSON of each ``<tool_response>``
    block.
    """

    content = message["content"]
    text = _parts_text(content) if isinstance(content, list) else content
    blocks = re.findall(r"<tool_response>\n(.*?)\n</tool_response>", text, re.DOTALL)
    return [json.loads(block.split("\n<IMG>")[0]) for block in blocks]


def test_tools_spec_converts_to_openai_functions(robo, tmp_path):
    tools = orun.openai_tools(_toolkit(robo, tmp_path).get_tools_spec())
    assert [t["function"]["name"] for t in tools] == ["python", "finish"]
    assert tools[0]["type"] == "function"
    assert tools[0]["function"]["parameters"]["required"] == ["code"]


def test_full_episode_with_images_and_finish(robo, backend, tmp_path, card_images):
    toolkit = _toolkit(robo, tmp_path)
    code_pick = (
        "bowl = robo.locate('the black bowl')\n"
        "robo.move_to([bowl.center_xyz[0], bowl.center_xyz[1], bowl.top_z + 0.08], pitch=90, "
        "yaw=bowl.grasp_yaw)\n"
        "robo.move_to(list(bowl.center_xyz))\n"
        "grip = robo.set_gripper('right', robo.CLOSE)\n"
        "print(grip.holding)\n"
        "robo.show('cam_head')\n"
    )
    code_place = (
        "plate = robo.locate('the white plate')\n"
        "robo.move_to([plate.center_xyz[0], plate.center_xyz[1], 0.85], gripper=robo.CLOSE)\n"
        "print(robo.set_gripper('right', robo.OPEN).holding)\n"
    )
    transport = ScriptedTransport(
        [
            _reply([("python", {"code": code_pick})], text="Picking.", reasoning="think 1"),
            _reply([("python", {"code": code_place})], text="Placing."),
            _reply([("finish", {"status": "success", "summary": "done"})], text="Done."),
        ]
    )
    generation = _run(toolkit, transport, tmp_path, card_images, max_turns=40)

    assert generation["status"] == "completed" and generation["returncode"] == 0
    assert backend.solved() and toolkit.finish["status"] == "success"
    assert generation["requests"] == 3 and generation["warnings"] == []
    assert generation["tool_calls"] == {"python": 2, "finish": 1}
    assert generation["input_tokens"] == 3000 and generation["cached_input_tokens"] == 1800
    assert generation["output_tokens"] == 150 and generation["reasoning_output_tokens"] == 60
    assert generation["request_profile"] == [1000, 2000, 3000]  # cumulative
    assert generation["options"]["layout"] == "qwen" and generation["options"]["images"] == 2

    # Request shape: the first user message carries the prompt and both card images; the reply is
    # asked for raw (the runtime cuts it), and no tool choice is sent.
    first = transport.requests[0]["body"]
    assert first["model"] == "test-model" and "tool_choice" not in first
    assert first["separate_reasoning"] is False
    assert transport.requests[0]["url"].endswith("/v1/chat/completions")
    user0 = first["messages"][0]
    assert user0["role"] == "user" and user0["content"][0] == {
        "type": "text",
        "text": "PROMPT TEXT",
    }
    assert [p["type"] for p in user0["content"][1:]] == ["image_url", "image_url"]
    assert user0["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")

    # Second request: the reply as written, its reasoning in its own field, then ONE user message
    # with the call's result and, inside its block, the image the code asked for.
    second = transport.requests[1]["body"]["messages"]
    assert [m["role"] for m in second] == ["user", "assistant", "user"]
    assert second[1]["content"].startswith("Picking.\n\n<tool_call>")
    assert second[1]["reasoning_content"] == "think 1" and "tool_calls" not in second[1]
    (result,) = _results(second[2])
    assert result["cell"] == 1 and "True" in result["stdout"]
    assert result["images"] == ["cam_head.png"]
    assert [p["type"] for p in second[2]["content"]] == ["text", "image_url", "text"]

    # Outputs: the transcript keeps reasoning and references saved PNGs.
    out = tmp_path / "out"
    recorded = json.loads((out / "messages.json").read_text())
    assert recorded[1]["reasoning_content"] == "think 1"
    assert [c["function"]["name"] for c in recorded[1]["tool_calls"]] == ["python"]
    refs = [
        p["image_ref"]
        for m in recorded
        for p in (m["content"] if isinstance(m["content"], list) else [])
        if p.get("type") == "image_ref"
    ]
    assert len(refs) == 3 and all(Path(r).is_file() for r in refs)
    assert (out / "last_message.md").read_text().startswith("Done.\n\n<tool_call>")
    events = [json.loads(line) for line in (out / "openai_events.jsonl").read_text().splitlines()]
    assert [e["type"] for e in events].count("request") == 3
    assert [e for e in events if e["type"] == "tool"][0]["images"] == 1


def test_no_tool_call_is_nudged_then_ends(robo, tmp_path, card_images):
    toolkit = _toolkit(robo, tmp_path)
    transport = ScriptedTransport([_reply(text="Let me think."), _reply(text="Still thinking.")])
    generation = _run(toolkit, transport, tmp_path, card_images, nudges=1)
    assert generation["status"] == "completed" and generation["requests"] == 2
    second = transport.requests[1]["body"]["messages"]
    assert second[-1] == {"role": "user", "content": wrap(CODER_NUDGE_TEXT)}
    assert toolkit.finish is None


def test_decision_budget_ends_episode_and_allows_final_finish(robo, backend, tmp_path, card_images):
    # max_turns=2: the third python call is refused by the toolkit (which ends the
    # episode on the robot and tells the model to call finish); one more reply is
    # allowed so finish can be recorded.
    toolkit = _toolkit(robo, tmp_path, max_turns=2)
    transport = ScriptedTransport(
        [
            _reply([("python", {"code": "print(1)"})]),
            _reply([("python", {"code": "print(2)"})]),
            _reply([("python", {"code": "print(3)"})]),
            _reply([("finish", {"status": "stuck", "summary": "out of calls"})]),
        ]
    )
    generation = _run(toolkit, transport, tmp_path, card_images, max_turns=2)
    assert toolkit.turn_budget_exhausted and toolkit.finish["status"] == "stuck"
    assert generation["requests"] == 4 and generation["tool_calls"] == {"python": 3, "finish": 1}
    assert [t["ok"] for t in toolkit.turns] == [True, True, False, True]
    (refused,) = _results(transport.requests[3]["body"]["messages"][-1])
    assert "call budget exhausted" in refused["error"]
    assert not backend.solved()


def test_budget_exhausted_without_finish_stops_after_one_more_reply(robo, tmp_path, card_images):
    toolkit = _toolkit(robo, tmp_path, max_turns=1)
    transport = ScriptedTransport(
        [
            _reply([("python", {"code": "print(1)"})]),
            _reply([("python", {"code": "print(2)"})]),  # refused: budget spent
            _reply([("python", {"code": "print(3)"})]),  # the one allowed extra reply
        ]
    )
    generation = _run(toolkit, transport, tmp_path, card_images, max_turns=1)
    assert generation["requests"] == 3 and toolkit.finish is None
    assert [t["ok"] for t in toolkit.turns] == [True, False, False]
    assert generation["status"] == "completed"


def test_a_call_of_an_unknown_tool_is_reported_not_fatal(robo, tmp_path, card_images):
    toolkit = _toolkit(robo, tmp_path)
    transport = ScriptedTransport(
        [
            _reply([("shell", {"cmd": "ls"})]),
            _reply([("finish", {"status": "failure", "summary": "x"})]),
        ]
    )
    generation = _run(toolkit, transport, tmp_path, card_images)
    second = transport.requests[1]["body"]["messages"]
    assert _results(second[2]) == [{"error": "unknown tool: shell"}]
    assert generation["status"] == "completed" and toolkit.finish["status"] == "failure"
    assert generation["tool_calls"] == {"shell": 1, "finish": 1}


def test_provider_errors_retry_then_fail(robo, tmp_path, card_images):
    toolkit = _toolkit(robo, tmp_path)
    transport = ScriptedTransport([(503, {"error": "busy"}), RuntimeError("boom"), (500, "bad")])
    generation = _run(toolkit, transport, tmp_path, card_images, retries=2)
    assert generation["status"] == "error" and generation["returncode"] == 2
    assert generation["requests"] == 3
    assert len(generation["warnings"]) == 2 and len(generation["errors"]) == 1  # 2 retried, 1 fatal


def test_recovered_provider_error_is_a_warning_not_an_error(robo, tmp_path, card_images):
    toolkit = _toolkit(robo, tmp_path)
    transport = ScriptedTransport(
        [
            (503, {"error": "busy"}),
            _reply([("finish", {"status": "failure", "summary": "x"})]),
        ]
    )
    generation = _run(toolkit, transport, tmp_path, card_images)
    assert generation["status"] == "completed" and generation["errors"] == []
    assert len(generation["warnings"]) == 1 and generation["requests"] == 2


def test_rate_limits_are_waited_out_beyond_the_retries(robo, tmp_path, card_images, monkeypatch):
    toolkit = _toolkit(robo, tmp_path)
    monkeypatch.setattr(orun.random, "random", lambda: 0.5)  # no jitter
    waits: list[float] = []
    transport = ScriptedTransport(
        [(429, "")] * 8 + [_reply([("finish", {"status": "failure", "summary": "x"})])]
    )
    generation = orun.run_openai_agent(
        "PROMPT TEXT",
        card_images,
        toolkit,
        model="test-model",
        base_url="http://provider.test/v1",
        api_key="k",
        max_turns=None,
        budget_s=3600.0,
        out_dir=tmp_path / "out",
        transport=transport,
        sleep=waits.append,
        retries=2,
    )
    assert generation["status"] == "completed" and generation["errors"] == []
    assert generation["requests"] == 9 and len(generation["warnings"]) == 5  # first five kept
    assert waits == [5.0, 10.0, 20.0, 40.0, 80.0, 120.0, 120.0, 120.0]


def test_an_episode_ended_from_outside_gets_no_further_request(robo, tmp_path, card_images):
    """Under the evaluator protocol, whoever owns the environment has ended the episode: the next
    request would be for nothing.  (Under ``finish`` it gets one more,
    ``tests/test_episode_end.py``.)"""

    toolkit = _toolkit(robo, tmp_path, episode_end="evaluator")
    transport = ScriptedTransport(
        [_reply([("python", {"code": "print(robo.state())"})])]  # and nothing after it
    )
    generation = _run(
        toolkit,
        transport,
        tmp_path,
        card_images,
        episode_end="evaluator",
        should_stop=lambda: len(toolkit.turns) >= 1,
    )
    assert generation["status"] == "completed" and generation["errors"] == []
    assert generation["requests"] == 1 and toolkit.finish is None


def test_a_rate_limit_wait_ends_when_the_episode_is_ended(robo, tmp_path, card_images, monkeypatch):
    toolkit = _toolkit(robo, tmp_path, episode_end="evaluator")
    monkeypatch.setattr(orun.random, "random", lambda: 0.5)  # no jitter
    slept: list[float] = []
    transport = ScriptedTransport([(429, "")])  # one refusal, then the episode is over
    generation = orun.run_openai_agent(
        "PROMPT TEXT",
        card_images,
        toolkit,
        model="test-model",
        base_url="http://provider.test/v1",
        api_key="k",
        max_turns=None,
        budget_s=3600.0,
        out_dir=tmp_path / "out",
        transport=transport,
        sleep=slept.append,
        should_stop=lambda: len(slept) >= 2,  # ended two seconds into the five-second wait
        episode_end="evaluator",
    )
    assert generation["status"] == "completed" and generation["errors"] == []
    assert generation["requests"] == 1 and len(slept) == 2 and max(slept) <= 1.0


def test_client_error_is_not_retried(robo, tmp_path, card_images):
    toolkit = _toolkit(robo, tmp_path)
    transport = ScriptedTransport([(400, {"error": "context too long"})])
    generation = _run(toolkit, transport, tmp_path, card_images, retries=5)
    assert generation["status"] == "error" and generation["requests"] == 1
    assert len(generation["errors"]) == 1 and generation["warnings"] == []


def test_wall_clock_timeout_stops_episode(robo, tmp_path, card_images):
    toolkit = _toolkit(robo, tmp_path)
    stopped: list[str] = []
    transport = ScriptedTransport([_reply([("python", {"code": "print(1)"})])])
    generation = orun.run_openai_agent(
        "PROMPT",
        card_images,
        toolkit,
        model="m",
        base_url="http://provider.test/v1/",
        api_key=None,
        max_turns=None,
        budget_s=0.0,
        out_dir=tmp_path / "out",
        transport=transport,
        on_timeout=lambda: stopped.append("yes"),
    )
    assert generation["status"] == "timeout" and generation["returncode"] is None
    assert stopped == ["yes"] and transport.requests == []


def test_extra_body_and_sampling_options_are_sent(robo, tmp_path, card_images):
    toolkit = _toolkit(robo, tmp_path)
    transport = ScriptedTransport([_reply([("finish", {"status": "failure", "summary": "x"})])])
    _run(
        toolkit,
        transport,
        tmp_path,
        card_images,
        temperature=0.7,
        max_tokens=1234,
        extra_body={"reasoning_effort": "high"},
    )
    body = transport.requests[0]["body"]
    assert body["temperature"] == 0.7 and body["max_tokens"] == 1234
    assert body["reasoning_effort"] == "high" and "tool_choice" not in body
    assert [t["function"]["name"] for t in body["tools"]] == ["python", "finish"]


def test_two_tool_calls_in_one_reply_are_one_observation(robo, tmp_path, card_images):
    # every result of a reply goes into ONE user message, in call order, each image inside the
    # block of the call that asked for it
    toolkit = _toolkit(robo, tmp_path)
    show = "robo.show('cam_head')\nprint('looked')\n"
    transport = ScriptedTransport(
        [
            _reply([("python", {"code": show}), ("python", {"code": "print(2)"})]),
            _reply([("finish", {"status": "failure", "summary": "x"})]),
        ]
    )
    generation = _run(toolkit, transport, tmp_path, card_images)
    second = transport.requests[1]["body"]["messages"]
    assert [m["role"] for m in second] == ["user", "assistant", "user"]
    text = _parts_text(second[2]["content"])
    assert text.count("<tool_response>") == 2 and text.index("<IMG>") < text.index(
        "</tool_response>"
    )
    assert [r["cell"] for r in _results(second[2])] == [1, 2]
    assert _results(second[2])[0]["images"] == ["cam_head.png"]
    assert generation["tool_calls"]["python"] == 2


@pytest.mark.parametrize("wire_format", ["coder", "openai"])
def test_finish_rejects_later_calls_in_the_same_reply(wire_format, robo, backend, tmp_path):
    toolkit = _toolkit(robo, tmp_path)
    first = {"status": "stuck", "summary": "stop here"}
    calls = [
        ("python", {"code": "print('before')"}),
        ("finish", first),
        ("python", {"code": "robo.move_to([0.05, -0.05, 0.90])"}),
        ("finish", {"status": "success", "summary": "too late"}),
    ]
    if wire_format == "coder":
        reply = _reply(calls)
    else:
        reply = _served([(f"c{i}", name, args) for i, (name, args) in enumerate(calls)])
    generation = _run(toolkit, ScriptedTransport([reply]), tmp_path, [], wire_format=wire_format)
    assert generation["requests"] == 1
    assert generation["tool_calls"] == {"python": 2, "finish": 2}
    assert backend.env_steps() == 0
    assert not (toolkit.workspace / "cell_002.py").exists()
    assert toolkit.finish == first
    assert [turn["ok"] for turn in toolkit.turns] == [True, True, False, False]

    messages = json.loads((tmp_path / "out" / "messages.json").read_text(encoding="utf-8"))
    if wire_format == "coder":
        results = _results(messages[-1])
    else:
        replies = [m for m in messages if m["role"] == "tool"]
        assert [m["tool_call_id"] for m in replies] == ["c0", "c1", "c2", "c3"]
        results = [json.loads(m["content"]) for m in replies]
    before, finish, move, duplicate = results
    assert before["stdout"] == "before\n"
    assert finish == {"ok": True, **first}
    assert "error" in move and "error" in duplicate


def test_a_finish_without_its_status_does_not_end_the_episode(robo, tmp_path, card_images):
    toolkit = _toolkit(robo, tmp_path)
    transport = ScriptedTransport(
        [
            _reply([("finish", {"summary": "cut short"})]),  # no status: the call is dropped
            _reply([("finish", {"status": "failure", "summary": "really done"})]),
        ]
    )
    generation = _run(toolkit, transport, tmp_path, card_images)
    assert generation["requests"] == 2 and generation["tool_calls"] == {"finish": 1}
    assert toolkit.finish["summary"] == "really done"
    assert transport.requests[1]["body"]["messages"][2] == {
        "role": "user",
        "content": wrap(CODER_NUDGE_TEXT),
    }


def test_text_only_reply_replays_with_a_string_content(robo, tmp_path, card_images):
    toolkit = _toolkit(robo, tmp_path)
    # a thinking model that spent its budget reasoning: no content at all
    reply = {
        "choices": [{"message": {"role": "assistant", "content": None}, "finish_reason": "length"}],
        "usage": {},
    }
    transport = ScriptedTransport(
        [reply, _reply([("finish", {"status": "failure", "summary": "x"})])]
    )
    _run(toolkit, transport, tmp_path, card_images, nudges=1)
    assistant = transport.requests[1]["body"]["messages"][1]
    assert assistant == {"role": "assistant", "content": ""}


def test_replies_whose_calls_cannot_run_end_the_episode_after_the_nudges(
    robo, tmp_path, card_images
):
    toolkit = _toolkit(robo, tmp_path)
    transport = ScriptedTransport(
        [_reply([("python", {"script": "print(1)"})]) for _ in range(8)]
    )  # no `code`
    generation = _run(toolkit, transport, tmp_path, card_images, nudges=3)
    assert generation["requests"] == 4  # three nudged, the fourth ends it
    assert generation["tool_calls"] == {} and toolkit.turns == []


def test_max_tokens_zero_is_not_sent(robo, tmp_path, card_images):
    toolkit = _toolkit(robo, tmp_path)
    transport = ScriptedTransport([_reply([("finish", {"status": "failure", "summary": "x"})])])
    _run(toolkit, transport, tmp_path, card_images, max_tokens=0)
    assert "max_tokens" not in transport.requests[0]["body"]


def test_a_long_tool_call_is_cut_off_at_the_wall_clock(robo, tmp_path, card_images):
    # The loop is the host thread, so a cell that keeps driving the robot must still be stopped at
    # the deadline: the timer sets the episode's stop reason and the next *stateful* primitive
    # raises EpisodeFinished.  (A cell that only computes still runs to its end: no timeout is put
    # around a single cell.)
    toolkit = _toolkit(robo, tmp_path)
    busy = (
        "import time\n"
        "for step in range(40):\n"
        "    robo.move_to([0.0, -0.18, 1.0 - 0.001 * step])\n"
        "    time.sleep(0.05)\n"
    )
    transport = ScriptedTransport([_reply([("python", {"code": busy})])])
    stopped: list[str] = []

    def on_timeout() -> None:
        stopped.append("yes")
        toolkit.robo._stop_episode("timeout")

    generation = orun.run_openai_agent(
        "PROMPT",
        card_images,
        toolkit,
        model="m",
        base_url="http://provider.test/v1",
        api_key=None,
        max_turns=None,
        budget_s=0.4,
        out_dir=tmp_path / "out",
        transport=transport,
        sleep=lambda s: None,
        on_timeout=on_timeout,
    )
    assert stopped == ["yes"]  # the hook fires once, from the timer
    # The cell needs ~2 s for its 40 moves; the stop cuts it at the first move past 0.4 s.
    assert generation["elapsed_s"] < 1.5, generation["elapsed_s"]
    assert toolkit.turns[-1]["tool"] == "python"


# -- replies a server split itself --------------------------------------------------------------


def _text_reply(
    text: str, reasoning: str | None = "thinking", usage: dict[str, Any] | None = None
) -> dict[str, Any]:
    """A completion as SGLang returns it with the reasoning parser on and no tool-call parser."""

    message: dict[str, Any] = {"role": "assistant", "content": text}
    if reasoning:
        message["reasoning_content"] = reasoning
    return {
        "choices": [{"message": message, "finish_reason": "stop"}],
        "usage": usage or {"prompt_tokens": 10, "completion_tokens": 5},
    }


def _served(
    calls: list[tuple[str, str, dict[str, Any]]],
    text: str | None = None,
    reasoning: str | None = None,
) -> dict[str, Any]:
    """A completion as a server with a tool-call parser returns it: ``tool_calls`` beside
    the text.
    """

    message: dict[str, Any] = {"role": "assistant", "content": text}
    if reasoning:
        message["reasoning_content"] = reasoning
    message["tool_calls"] = [
        {
            "id": call_id,
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)},
        }
        for call_id, name, args in calls
    ]
    return {"choices": [{"message": message, "finish_reason": "tool_calls"}], "usage": {}}


def _xml(name: str, **arguments: str) -> str:
    return format_tool_call(name, arguments)


def test_qwen_layout_history_is_the_reply_text_and_one_wrapped_observation_per_step(
    robo, backend, tmp_path, card_images
):
    toolkit = _toolkit(robo, tmp_path)
    transport = ScriptedTransport(
        [
            _text_reply(
                "Looking first.\n\n" + _xml("python", code="robo.show('cam_head')\n"),
                reasoning="plan: look",
            ),
            _text_reply(_xml("python", code="print(1)\n"), reasoning="now act"),
            _text_reply(_xml("finish", status="failure", summary="s"), reasoning=None),
        ]
    )
    generation = _run(toolkit, transport, tmp_path, card_images, max_turns=40)
    assert generation["status"] == "completed" and generation["options"]["layout"] == "qwen"

    # requests: tools yes, tool_choice never
    assert all("tool_choice" not in r["body"] and r["body"]["tools"] for r in transport.requests)
    history = transport.requests[2]["body"]["messages"]
    assert [m["role"] for m in history] == ["user", "assistant", "user", "assistant", "user"]
    # the assistant entry is the reply text as a plain string, its reasoning in reasoning_content:
    # the
    # templates of Qwen3.6 / 3.8 render only that field as the think block (one left in the content
    # would
    # come out behind a second, empty one); Qwen3.5's renders both forms the same
    assert (
        history[1]["content"]
        == "Looking first.\n\n" + _xml("python", code="robo.show('cam_head')\n").strip()
    )
    assert (
        history[1]["reasoning_content"] == "plan: look" and "<think>" not in history[1]["content"]
    )
    assert "tool_calls" not in history[1]
    assert history[3] == {
        "role": "assistant",
        "content": _xml("python", code="print(1)\n").strip(),
        "reasoning_content": "now act",
    }
    # the observation: one user message, wrapped, the frame inside the block of the result
    obs = history[2]["content"]
    assert isinstance(obs, list) and [p["type"] for p in obs] == ["text", "image_url", "text"]
    text = _parts_text(obs)
    assert text.startswith("<tool_response>\n{") and text.endswith("\n<IMG>\n</tool_response>")
    assert '"images"' in text and "Images returned by tool call" not in text
    assert obs[1]["image_url"]["url"].startswith("data:image/png;base64,")
    # a result without images is one text part
    assert history[4]["content"] == [
        {
            "type": "text",
            "text": "<tool_response>\n"
            + history[4]["content"][0]["text"][len("<tool_response>\n") :],
        }
    ]
    assert history[4]["content"][0]["text"].endswith("\n</tool_response>")
    # the record keeps the parsed calls and the reasoning for readers of messages.json
    recorded = json.loads((tmp_path / "out" / "messages.json").read_text())
    assert recorded[1]["content"] == history[1]["content"]
    assert [c["function"]["name"] for c in recorded[1]["tool_calls"]] == ["python"]
    assert recorded[1]["reasoning_content"] == "plan: look"
    assert recorded[2]["content"][1]["type"] == "image_ref"
    assert generation["tool_calls"] == {"python": 2, "finish": 1}


def test_qwen_layout_nudge_is_wrapped_and_a_cut_reply_counts_as_no_call(
    robo, tmp_path, card_images
):
    toolkit = _toolkit(robo, tmp_path)
    transport = ScriptedTransport(
        [
            # SGLang returns the raw reply (the request asks separate_reasoning=false): cut by the
            # cap mid-thought
            {
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "still thinking"},
                        "finish_reason": "length",
                    }
                ],
                "usage": {},
            },
            _text_reply(
                "done\n</think>\n\n" + _xml("finish", status="failure", summary="s"), reasoning=None
            ),
        ]
    )
    generation = _run(toolkit, transport, tmp_path, card_images, nudges=3)
    assert transport.requests[0]["body"]["separate_reasoning"] is False
    history = transport.requests[1]["body"]["messages"]
    assert history[1] == {"role": "assistant", "content": "", "reasoning_content": "still thinking"}
    assert history[2] == {
        "role": "user",
        "content": "<tool_response>\n" + CODER_NUDGE_TEXT + "\n</tool_response>",
    }
    assert generation["status"] == "completed" and not generation["warnings"]
    recorded = json.loads((tmp_path / "out" / "messages.json").read_text())
    assert recorded[1]["think_closed"] is False


def test_qwen_layout_without_a_reasoning_parser_splits_the_text_itself(robo, tmp_path, card_images):
    toolkit = _toolkit(robo, tmp_path)
    transport = ScriptedTransport(
        [
            _text_reply(
                "deep thought\n</think>\n\n" + _xml("finish", status="failure", summary="s"),
                reasoning=None,
            ),
        ]
    )
    _run(toolkit, transport, tmp_path, card_images)
    recorded = json.loads((tmp_path / "out" / "messages.json").read_text())
    assert recorded[1]["reasoning_content"] == "deep thought"
    assert (
        recorded[1]["content"].startswith("<tool_call>") and "think" not in recorded[1]["content"]
    )


def test_qwen_layout_puts_server_parsed_calls_back_into_the_text_with_a_warning(
    robo, tmp_path, card_images
):
    toolkit = _toolkit(robo, tmp_path)
    transport = ScriptedTransport(
        [
            _served(
                [("c1", "finish", {"status": "failure", "summary": "s"})], text=None, reasoning="r"
            )
        ]
    )
    generation = _run(toolkit, transport, tmp_path, card_images)
    recorded = json.loads((tmp_path / "out" / "messages.json").read_text())
    assert (
        recorded[1]["content"] == _xml("finish", status="failure", summary="s")
        and recorded[1]["reasoning_content"] == "r"
    )
    assert any("without --tool-call-parser" in w for w in generation["warnings"])
    assert toolkit.finish == {"status": "failure", "summary": "s"}


def test_qwen_layout_thinking_off_sends_the_template_switch_and_reads_plain_replies(
    robo, tmp_path, card_images
):
    toolkit = _toolkit(robo, tmp_path)
    transport = ScriptedTransport(
        [
            _text_reply("Looking first.\n\n" + _xml("python", code="print(1)\n"), reasoning=None),
            _text_reply(_xml("finish", status="failure", summary="s"), reasoning=None),
        ]
    )
    generation = _run(
        toolkit, transport, tmp_path, card_images, thinking=False, extra_body={"top_p": 0.95}
    )
    # every request switches thinking off at the template, beside whatever extra_body carries
    for request in transport.requests:
        assert (
            request["body"]["chat_template_kwargs"] == {"enable_thinking": False}
            and request["body"]["top_p"] == 0.95
        )
    # the reply has no reasoning: the history entry is the text alone (the template renders the
    # empty think
    # block in front of it, as it ended the generation prompt with one)
    history = transport.requests[1]["body"]["messages"]
    assert history[1] == {
        "role": "assistant",
        "content": "Looking first.\n\n" + _xml("python", code="print(1)\n"),
    }
    assert (
        generation["tool_calls"] == {"python": 1, "finish": 1}
        and generation["options"]["thinking"] is False
    )
    assert generation["status"] == "completed" and not generation["warnings"]


def test_max_replies_ends_the_episode(robo, tmp_path, card_images):
    toolkit = _toolkit(robo, tmp_path)
    transport = ScriptedTransport([_reply([("python", {"code": "print(1)"})]) for _ in range(5)])
    generation = _run(toolkit, transport, tmp_path, card_images, max_replies=2)
    assert len(transport.requests) == 2 and generation["max_turns_hit"] is True
    assert generation["status"] == "completed" and generation["options"]["max_replies"] == 2


# -- the two modes in the runtime: raw replies cut with the one rule -----------------------------


def test_qwen_layout_call_inside_an_open_think_block_does_not_run(robo, tmp_path, card_images):
    toolkit = _toolkit(robo, tmp_path)
    drafted = _xml("python", code="print('drafted')\n")
    transport = ScriptedTransport(
        [
            _text_reply("I could print it.\n" + drafted, reasoning=None),  # never wrote </think>
            _text_reply(
                "done\n</think>\n\n" + _xml("finish", status="failure", summary="s"), reasoning=None
            ),
        ]
    )
    generation = _run(toolkit, transport, tmp_path, card_images, nudges=3)
    history = transport.requests[1]["body"]["messages"]
    assert history[1] == {
        "role": "assistant",
        "content": "",
        "reasoning_content": "I could print it.\n" + drafted,
    }
    assert history[2] == {
        "role": "user",
        "content": "<tool_response>\n" + CODER_NUDGE_TEXT + "\n</tool_response>",
    }
    assert generation["tool_calls"].get("python", 0) == 0 and not generation["warnings"]


def test_qwen_layout_raw_closed_reply_runs_its_call_and_keeps_the_generated_form(
    robo, tmp_path, card_images
):
    toolkit = _toolkit(robo, tmp_path)
    call = _xml("python", code="print(1)\n")
    transport = ScriptedTransport(
        [
            _text_reply("Look first.\n</think>\n\n" + call, reasoning=None),
            _text_reply(
                "ok\n</think>\n\n" + _xml("finish", status="failure", summary="s"), reasoning=None
            ),
        ]
    )
    generation = _run(toolkit, transport, tmp_path, card_images)
    history = transport.requests[1]["body"]["messages"]
    assert history[1] == {"role": "assistant", "content": call, "reasoning_content": "Look first."}
    assert history[2]["content"][0]["text"].startswith("<tool_response>")
    assert generation["tool_calls"]["python"] == 1 and not generation["warnings"]


def test_qwen_layout_thinking_off_reads_a_stray_closing_tag_as_the_rule_says(
    robo, tmp_path, card_images
):
    toolkit = _toolkit(robo, tmp_path)
    call = _xml("python", code="print(1)\n")
    transport = ScriptedTransport(
        [
            _text_reply("x</think>" + call, reasoning=None),
            _text_reply(_xml("finish", status="failure", summary="s"), reasoning=None),
        ]
    )
    generation = _run(toolkit, transport, tmp_path, card_images, thinking=False)
    body = transport.requests[0]["body"]
    assert (
        body["chat_template_kwargs"] == {"enable_thinking": False}
        and body["separate_reasoning"] is False
    )
    history = transport.requests[1]["body"]["messages"]
    assert history[1] == {
        "role": "assistant",
        "content": "x</think>" + call,
        "reasoning_content": "",
    }
    assert generation["tool_calls"]["python"] == 1


def test_qwen_layout_a_server_that_splits_anyway_is_followed_with_one_warning(
    robo, tmp_path, card_images
):
    toolkit = _toolkit(robo, tmp_path)
    transport = ScriptedTransport(
        [
            _text_reply(_xml("python", code="print(1)\n"), reasoning="r1"),
            _text_reply(_xml("finish", status="failure", summary="s"), reasoning="r2"),
        ]
    )
    generation = _run(toolkit, transport, tmp_path, card_images)
    assert generation["tool_calls"]["python"] == 1
    assert sum("split the reply itself" in w for w in generation["warnings"]) == 1


def test_a_trial_the_benchmark_ended_gets_no_further_request(robo, tmp_path, card_images):
    """Under the evaluator protocol a robot that ends on success also stops when the benchmark's
    client has ended the trial (its native-action budget spent): the loop stops there too."""

    toolkit = _toolkit(robo, tmp_path, episode_end="evaluator")
    robo.ENDS_ON_SUCCESS = True
    robo._reported_success = lambda: False
    robo._backend.episode_over = lambda: len(toolkit.turns) >= 1
    transport = ScriptedTransport([_reply([("python", {"code": "print(robo.state())"})])])
    generation = _run(toolkit, transport, tmp_path, card_images, episode_end="evaluator")
    assert generation["status"] == "completed" and generation["requests"] == 1


def test_a_spent_budget_ends_the_loop_too(robo, tmp_path, card_images):
    toolkit = _toolkit(robo, tmp_path, episode_end="evaluator")
    robo.ENDS_ON_SUCCESS = True
    robo._reported_success = lambda: False
    robo._truncated = True
    transport = ScriptedTransport([_reply([("python", {"code": "print(1)"})])])
    generation = _run(toolkit, transport, tmp_path, card_images, episode_end="evaluator")
    assert generation["requests"] <= 1 and toolkit.finish is None


def test_the_reasoning_is_replayed_in_the_history(robo, tmp_path, card_images):
    # Qwen3.5's template renders each reply's reasoning after the last user query; a history
    # without it shows the model empty <think></think> blocks (it then stops thinking).
    toolkit = _toolkit(robo, tmp_path)
    transport = ScriptedTransport(
        [
            _reply([("python", {"code": "x = 1"})], reasoning="first I set x"),
            _reply([("finish", {"status": "failure", "summary": "x"})]),
        ]
    )
    _run(toolkit, transport, tmp_path, card_images)
    replayed = [m for m in transport.requests[1]["body"]["messages"] if m["role"] == "assistant"]
    assert len(replayed) == 1 and replayed[0]["reasoning_content"] == "first I set x"


def _timed(
    reply: dict[str, Any], queue_s: float, inference_s: float, server_s: float
) -> dict[str, Any]:
    """A reply as the PyRUA-Coder API returns it: with the server's own timing of the request."""

    return {
        **reply,
        "pyrua_timing": {
            "received_at": "2026-12-12T11:15:17.270+08:00",
            "started_at": "2026-12-12T11:15:17.478+08:00",
            "finished_at": "2026-12-12T11:15:18.538+08:00",
            "queue_s": queue_s,
            "inference_s": inference_s,
            "server_s": server_s,
            "queue_ahead": 0,
        },
    }


def test_the_servers_timing_of_each_reply_is_kept_and_summed(robo, tmp_path, card_images):
    toolkit = _toolkit(robo, tmp_path)
    transport = ScriptedTransport(
        [
            _timed(_reply([("python", {"code": "print(robo.state())"})]), 0.0, 0.5, 0.6),
            _timed(_reply([("finish", {"status": "failure", "summary": "x"})]), 2.25, 0.25, 2.6),
        ]
    )
    generation = _run(toolkit, transport, tmp_path, card_images)
    timing = generation["api_timing"]
    assert timing["replies"] == 2
    assert (timing["queue_s"], timing["inference_s"], timing["server_s"]) == (2.25, 0.75, 3.2)
    assert timing["network_s"] == 0.0  # the scripted transport answers at once
    events = [
        json.loads(line)
        for line in (tmp_path / "out" / "openai_events.jsonl").read_text().splitlines()
    ]
    timed = [e["timing"] for e in events if e["type"] == "request"]
    assert [t["inference_s"] for t in timed] == [0.5, 0.25]


def test_a_server_without_timing_leaves_it_out(robo, tmp_path, card_images):
    toolkit = _toolkit(robo, tmp_path)
    transport = ScriptedTransport([_reply([("finish", {"status": "failure", "summary": "x"})])])
    generation = _run(toolkit, transport, tmp_path, card_images)
    assert generation["api_timing"] is None


def test_server_busy_is_asked_again_after_a_short_pause(robo, tmp_path, card_images, monkeypatch):
    """The API sends 429 server_busy after the request already waited its turn in its line."""

    toolkit = _toolkit(robo, tmp_path)
    monkeypatch.setattr(orun.random, "random", lambda: 0.5)  # no jitter
    waits: list[float] = []
    busy = (
        429,
        {
            "error": {
                "message": "The server is busy",
                "type": "rate_limit_error",
                "code": "server_busy",
            }
        },
    )
    transport = ScriptedTransport(
        [busy] * 4 + [_reply([("finish", {"status": "failure", "summary": "x"})])]
    )
    generation = orun.run_openai_agent(
        "PROMPT TEXT",
        card_images,
        toolkit,
        model="test-model",
        base_url="http://provider.test/v1",
        api_key="k",
        max_turns=None,
        budget_s=3600.0,
        out_dir=tmp_path / "out",
        transport=transport,
        sleep=waits.append,
        retries=2,
    )
    assert generation["status"] == "completed" and generation["errors"] == []
    assert waits == [orun.SERVER_BUSY_WAIT_S] * 4


def test_a_used_up_quota_ends_the_episode_at_once(robo, tmp_path, card_images):
    toolkit = _toolkit(robo, tmp_path)
    quota = (
        429,
        {
            "error": {
                "message": "Account quota exhausted.",
                "type": "rate_limit_error",
                "code": "insufficient_quota",
            }
        },
    )
    waits: list[float] = []
    transport = ScriptedTransport([quota])
    generation = orun.run_openai_agent(
        "PROMPT TEXT",
        card_images,
        toolkit,
        model="test-model",
        base_url="http://provider.test/v1",
        api_key="k",
        max_turns=None,
        budget_s=3600.0,
        out_dir=tmp_path / "out",
        transport=transport,
        sleep=waits.append,
    )
    assert generation["status"] == "error" and generation["requests"] == 1 and waits == []
    assert "Account quota exhausted" in generation["errors"][0]


HOSTED = "https://pyrua-coder-api.pku-dagroup.com/v1"


def _hosted_reply(index: int, finish: bool = False) -> dict[str, Any]:
    call = (
        ("finish", {"status": "success", "summary": "done"})
        if finish
        else ("python", {"code": "print(1)"})
    )
    reply = _reply([call])
    reply["id"] = f"chatcmpl-pyrua-{index}"
    reply["choices"][0]["message"]["content"] = format_tool_call(*call)
    return reply


@pytest.mark.parametrize(
    ("url", "mode", "enabled"),
    [
        (HOSTED + "/", "auto", True),
        (HOSTED, "0", False),
        ("http://localhost:30000/v1", "auto", False),
        (HOSTED.replace(".com", ".com.example"), "auto", False),
        ("http://localhost:30000/v1", "1", True),
    ],
)
def test_episode_reuse(robo, tmp_path, card_images, monkeypatch, url, mode, enabled):
    monkeypatch.setenv("PYRUA_REUSE_RESPONSES", mode)
    tr = ScriptedTransport([_hosted_reply(1), _hosted_reply(2), _hosted_reply(3, True)])
    _run(_toolkit(robo, tmp_path), tr, tmp_path, card_images, base_url=url, thinking=False)
    first, second, third = [r["body"] for r in tr.requests]
    assert "previous_response_id" not in first and "tools" in first
    if enabled:
        assert first["store"] is True
        for i, request in enumerate([second, third], 1):
            assert request["previous_response_id"] == f"chatcmpl-pyrua-{i}"
            assert request["store"] is True and "tools" not in request
            assert len(request["messages"]) == 1 and request["messages"][0]["role"] == "user"
            assert request["max_tokens"] == first["max_tokens"]
    else:
        for i, request in enumerate([first, second, third]):
            assert "store" not in request and "previous_response_id" not in request
            assert len(request["messages"]) == 2 * i + 1
    assert len(json.loads((tmp_path / "out/messages.json").read_text())) == 7


@pytest.mark.parametrize("error", ["previous_response_not_found", "invalid_request"])
def test_episode_reuse_miss(robo, tmp_path, card_images, monkeypatch, error):
    monkeypatch.delenv("PYRUA_REUSE_RESPONSES", raising=False)
    tr = ScriptedTransport(
        [_hosted_reply(1), (400, {"error": {"code": error}}), _hosted_reply(2, True)]
    )
    _run(
        _toolkit(robo, tmp_path),
        tr,
        tmp_path,
        card_images,
        base_url=HOSTED,
        thinking=False,
        retries=0,
    )
    assert "previous_response_id" in tr.requests[1]["body"]
    if error == "previous_response_not_found":
        first, delta, full = [r["body"] for r in tr.requests]
        assert full["tools"] == first["tools"] and "previous_response_id" not in full
        assert len(full["messages"]) == 3 and full["messages"][0] == first["messages"][0]
        assert full["messages"][-1:] == delta["messages"]
    else:
        assert len(tr.requests) == 2


@pytest.mark.parametrize("extra", [{"store": False}, {"stream": True}, {"n": 2}, {}])
def test_no_implicit_delta_without_reusable_id(robo, tmp_path, card_images, monkeypatch, extra):
    monkeypatch.delenv("PYRUA_REUSE_RESPONSES", raising=False)
    reply = _hosted_reply(1)
    if not extra:
        del reply["id"]
    tr = ScriptedTransport([reply, _hosted_reply(2, True)])
    _run(
        _toolkit(robo, tmp_path),
        tr,
        tmp_path,
        card_images,
        base_url=HOSTED,
        thinking=False,
        extra_body=extra,
    )
    second = tr.requests[1]["body"]
    assert "previous_response_id" not in second and len(second["messages"]) == 3
    assert second.get("store") == (extra.get("store") if extra else True)
