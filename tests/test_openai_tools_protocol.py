"""Unit and integration tests for ``--api-protocol openai_tools`` and ``--reasoning-effort``."""

from __future__ import annotations

import copy
import json
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from pyrualean import play
from pyrualean.arms import ArmToolkit
from pyrualean.openai_runtime import (
    estimate_api_cost_usd,
    normalize_api_protocol,
    normalize_reasoning_effort,
    run_openai_agent,
)
from pyrualean.skydive.config import DuplexConfig
from pyrualean.skydive.duplex_runtime import run_skydive_duplex_agent
from pyrualean.skydive.reflex import DuplexController, SteeringChannel
from pyrualean.skydive.stream_parser import (
    IncrementalJsonCodeExtractor,
    OpenAIToolCallStreamParser,
    PrefetchHint,
    StatementChunk,
    ToolCallEvent,
)


def _assert_openai_transcript_valid(messages: list[dict[str, Any]]) -> None:
    """Verify strict OpenAI Chat Completions invariants on every outgoing request."""
    i = 0
    while i < len(messages):
        msg = messages[i]
        role = msg.get("role")
        assert "reasoning_content" not in msg, f"reasoning_content leaked into wire msg {i}"
        if role == "tool":
            raise AssertionError(f"orphan role='tool' message at index {i}: {msg}")
        if role == "assistant" and msg.get("tool_calls"):
            expected_ids = [tc["id"] for tc in msg["tool_calls"]]
            for tc in msg["tool_calls"]:
                # Arguments must always be valid JSON strings on committed calls
                assert isinstance(tc["function"]["arguments"], str)
            got_ids = []
            j = i + 1
            while j < len(messages) and messages[j].get("role") == "tool":
                tmsg = messages[j]
                assert isinstance(tmsg.get("content"), str), "tool content must be str"
                got_ids.append(tmsg["tool_call_id"])
                j += 1
            assert got_ids == expected_ids, f"tool_call_id mismatch at msg {i}: {got_ids} != {expected_ids}"
            i = j
            continue
        i += 1


@pytest.fixture
def card_images(tmp_path: Path) -> list[Path]:
    from PIL import Image

    img_path = tmp_path / "cam_head.png"
    Image.new("RGB", (32, 32), color=(40, 80, 120)).save(img_path, format="PNG")
    return [img_path]


# ---------------------------------------------------------------------------
# 1. IncrementalJsonCodeExtractor & OpenAIToolCallStreamParser
# ---------------------------------------------------------------------------


def test_incremental_json_code_extractor_escapes_and_prefetch() -> None:
    code = (
        'a = "hi\\n\\t\\\\"\n'
        "bowl = robo.locate('black bowl')\n"
        'u = "\u0041\U0001f600"\n'
        "print(a, u)\n"
    )
    payload = json.dumps({"meta": {"nested": [1, "x\"y"]}, "code": code}, ensure_ascii=True)
    ext = IncrementalJsonCodeExtractor(call_index=0)
    events: list[Any] = []
    # Stress every single byte/escape boundary 1 character at a time
    for ch in payload:
        events.extend(ext.feed(ch))

    stmts = [e for e in events if isinstance(e, StatementChunk)]
    hints = [e for e in events if isinstance(e, PrefetchHint)]
    assert ext.code_started and ext.code_closed and ext.obj_closed
    assert len(stmts) == 4
    assert [(h.method, h.text_prompt, h.camera) for h in hints] == [("locate", "black bowl", "cam_head")]
    assert ext.splitter.full_code == code
    # Prefetch hint fired BEFORE the locate statement chunk completed!
    hint_idx = next(i for i, e in enumerate(events) if isinstance(e, PrefetchHint))
    locate_stmt_idx = next(
        i for i, e in enumerate(events) if isinstance(e, StatementChunk) and "locate" in e.code
    )
    assert hint_idx < locate_stmt_idx


def test_openai_stream_parser_truncation_and_rollback() -> None:
    parser = OpenAIToolCallStreamParser(request_id=7, enable_streaming=True)
    full_args = json.dumps({"code": "a = 1\nfor i in range(3):\n    b = i\n    c = i\n"})
    cut = full_args.index("c = i")
    events: list[Any] = []
    events.extend(
        parser.feed_chunk(
            {
                "tool_calls": [
                    {
                        "index": 0,
                        "id": "call_trunc_0",
                        "type": "function",
                        "function": {"name": "python", "arguments": full_args[:cut]},
                    }
                ]
            }
        )
    )
    events.extend(parser.finalize(finish_reason="length"))

    stmts = [e for e in events if isinstance(e, StatementChunk)]
    assert [s.code for s in stmts] == ["a = 1\n"]
    assert parser.truncated is True
    committed = parser.build_committed_tool_calls([(0, "call_trunc_0", "a = 1\n")])
    assert committed == [
        {
            "id": "call_trunc_0",
            "type": "function",
            "function": {"name": "python", "arguments": '{"code": "a = 1"}'},
        }
    ]


# ---------------------------------------------------------------------------
# 2. Release Runtime (`run_openai_agent`) with `api_protocol="openai_tools"`
# ---------------------------------------------------------------------------


def test_release_openai_tools_request_body_and_image_turn(robo, tmp_path: Path, card_images: list[Path]) -> None:
    toolkit = ArmToolkit(robo, workspace=tmp_path / "ws")
    seen_bodies: list[dict[str, Any]] = []

    replies = [
        {
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "reasoning_content": "Let me inspect the scene first.",
                        "tool_calls": [
                            {
                                "id": "call_rel_1",
                                "type": "function",
                                "function": {
                                    "name": "python",
                                    "arguments": json.dumps({"code": "robo.show('cam_head')\nprint('ok')"}),
                                },
                            }
                        ],
                    },
                }
            ],
            "usage": {
                "prompt_tokens": 1200,
                "completion_tokens": 80,
                "prompt_tokens_details": {"cached_tokens": 0},
                "completion_tokens_details": {"reasoning_tokens": 45},
            },
        },
        {
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "reasoning_content": "Everything looks complete.",
                        "tool_calls": [
                            {
                                "id": "call_rel_2",
                                "type": "function",
                                "function": {
                                    "name": "finish",
                                    "arguments": json.dumps({"status": "success", "summary": "done"}),
                                },
                            }
                        ],
                    },
                }
            ],
            "usage": {
                "prompt_tokens": 1500,
                "completion_tokens": 50,
                "prompt_tokens_details": {"cached_tokens": 1024},
                "completion_tokens_details": {"reasoning_tokens": 20},
            },
        },
    ]

    def mock_transport(url: str, body: dict[str, Any], timeout_s: float) -> tuple[int, Any]:
        _assert_openai_transcript_valid(body["messages"])
        seen_bodies.append(copy.deepcopy(body))
        return 200, replies[len(seen_bodies) - 1]

    gen = run_openai_agent(
        "PROMPT",
        card_images,
        toolkit,
        model="gpt-6.3-astra",
        base_url="https://api.example.test/openai/v1",
        api_key="sk-test",
        max_turns=10,
        budget_s=60.0,
        out_dir=tmp_path / "out",
        temperature=0.6,
        max_tokens=8192,
        extra_body={"top_p": 0.95, "top_k": 20},
        thinking=False,
        transport=mock_transport,
        api_protocol="openai_tools",
        reasoning_effort="xhigh",
    )

    assert gen["status"] == "completed"
    assert gen["warnings"] == []
    assert gen["errors"] == []
    assert toolkit.finish == {"status": "success", "summary": "done"}
    assert gen["cached_input_tokens"] == 1024
    assert gen["reasoning_output_tokens"] == 65
    assert gen["options"]["api_protocol"] == "openai_tools"
    assert gen["options"]["reasoning_effort"] == "xhigh"

    # Check outgoing body fields
    for body in seen_bodies:
        assert body["reasoning_effort"] == "xhigh"
        assert body["max_completion_tokens"] == 8192
        assert body["prompt_cache_key"].startswith("pyrua-")
        for forbidden in ("max_tokens", "top_k", "top_p", "temperature", "separate_reasoning", "chat_template_kwargs"):
            assert forbidden not in body, f"{forbidden} must not be sent under openai_tools+xhigh"
    assert seen_bodies[0]["prompt_cache_key"] == seen_bodies[1]["prompt_cache_key"]

    # Turn 2 messages: user(prompt) -> assistant(tool_calls) -> tool(call_rel_1) -> user(image)
    turn2_msgs = seen_bodies[1]["messages"]
    assert [m["role"] for m in turn2_msgs] == ["user", "assistant", "tool", "user"]
    assert turn2_msgs[2]["tool_call_id"] == "call_rel_1"
    assert "<tool_response>" not in turn2_msgs[2]["content"]
    assert any(p.get("type") == "image_url" for p in turn2_msgs[3]["content"])

    # Reasoning recorded on disk, NOT sent over wire
    recorded = json.loads((tmp_path / "out" / "messages.json").read_text())
    assert recorded[1]["reasoning_content"] == "Let me inspect the scene first."


# ---------------------------------------------------------------------------
# 3. PyRUA-Duplex Runtime (`run_skydive_duplex_agent`) with `openai_tools`
# ---------------------------------------------------------------------------


def test_duplex_openai_tools_streaming_overlap_and_exact_id_pairing(
    robo, tmp_path: Path, card_images: list[Path]
) -> None:
    toolkit = ArmToolkit(robo, workspace=tmp_path / "ws")
    seen_bodies: list[dict[str, Any]] = []

    code1 = "a = 10\ntime.sleep(0.08)\nrobo.show('cam_head')\nb = a + 32\nb\n"
    args1 = json.dumps({"code": code1})
    args2 = json.dumps({"status": "success", "summary": "duplex ok"})

    def slow_openai_stream(url: str, body: dict[str, Any], timeout_s: float, abort_event: threading.Event):
        _assert_openai_transcript_valid(body["messages"])
        seen_bodies.append(copy.deepcopy(body))
        turn = len(seen_bodies)

        def _gen():
            if turn == 1:
                yield {"delta": "think...", "content": "", "reasoning": "think...", "tool_calls": None, "finish_reason": None, "usage": None}
                # Stream python arguments in small chunks with slight delay so stmt 1 executes mid-stream!
                for idx in range(0, len(args1), 8):
                    if abort_event.is_set():
                        return
                    frag = args1[idx : idx + 8]
                    tc: dict[str, Any] = {"index": 0, "function": {"arguments": frag}}
                    if idx == 0:
                        tc["id"] = "call_dup_1"
                        tc["type"] = "function"
                        tc["function"]["name"] = "python"
                    yield {"delta": "", "content": "", "reasoning": "", "tool_calls": [tc], "finish_reason": None, "usage": None}
                    time.sleep(0.012)
                yield {
                    "delta": "",
                    "content": "",
                    "reasoning": "",
                    "tool_calls": None,
                    "finish_reason": "tool_calls",
                    "usage": {
                        "prompt_tokens": 1100,
                        "completion_tokens": 90,
                        "prompt_tokens_details": {"cached_tokens": 0},
                        "completion_tokens_details": {"reasoning_tokens": 30},
                    },
                }
            else:
                yield {
                    "delta": "",
                    "content": "",
                    "reasoning": "finishing",
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "call_dup_2",
                            "type": "function",
                            "function": {"name": "finish", "arguments": args2},
                        }
                    ],
                    "finish_reason": "tool_calls",
                    "usage": {
                        "prompt_tokens": 1350,
                        "completion_tokens": 40,
                        "prompt_tokens_details": {"cached_tokens": 1024},
                        "completion_tokens_details": {"reasoning_tokens": 15},
                    },
                }

        return 200, _gen()

    gen = run_skydive_duplex_agent(
        "PROMPT",
        card_images,
        toolkit,
        model="gpt-6.3-astra",
        base_url="https://api.example.test/openai/v1",
        api_key="sk-test",
        max_turns=10,
        budget_s=60.0,
        out_dir=tmp_path / "out",
        temperature=0.6,
        max_tokens=16384,
        extra_body={"top_p": 0.95, "top_k": 20},
        stream_transport=slow_openai_stream,
        duplex_config=DuplexConfig(enable_streaming_exec=True, enable_async_step_io=False),
        api_protocol="openai_tools",
        reasoning_effort="xhigh",
    )

    assert gen["status"] == "completed"
    assert gen["errors"] == []
    assert toolkit.finish == {"status": "success", "summary": "duplex ok"}
    t1 = gen["skydive"]["per_turn"][0]
    assert t1["first_action_s"] < t1["stream_done_s"]
    assert t1["overlap_saved_s"] > 0.04
    assert seen_bodies[0]["reasoning_effort"] == "xhigh"
    assert seen_bodies[0]["max_completion_tokens"] == 16384
    assert seen_bodies[0]["prompt_cache_key"] == seen_bodies[1]["prompt_cache_key"]
    assert seen_bodies[0]["prompt_cache_key"].startswith("pyrua-")
    assert [m["role"] for m in seen_bodies[1]["messages"]] == ["user", "assistant", "tool", "user"]
    assert '"value": "42"' in seen_bodies[1]["messages"][2]["content"]


def test_duplex_openai_tools_mid_stream_preemption_preserves_1to1_ids(
    robo, tmp_path: Path, card_images: list[Path]
) -> None:
    toolkit = ArmToolkit(robo, workspace=tmp_path / "ws")
    steering = SteeringChannel()
    ctrl = DuplexController(steering=steering)
    stmt1_started = threading.Event()
    toolkit._globals["_sig1"] = stmt1_started.set

    code1 = (
        "ran_1 = True\n"
        "_sig1()\n"
        "time.sleep(0.25)\n"
        "must_not_run = True\n"
    )
    args1 = json.dumps({"code": code1})
    args2 = json.dumps({"code": "pivoted = True\nprint('ok')\n"})
    args3 = json.dumps({"status": "success", "summary": "pivoted"})
    stream1_aborted = threading.Event()
    seen_bodies: list[dict[str, Any]] = []

    def stream_transport(url: str, body: dict[str, Any], timeout_s: float, abort_event: threading.Event):
        _assert_openai_transcript_valid(body["messages"])
        seen_bodies.append(copy.deepcopy(body))
        turn = len(seen_bodies)

        def _gen():
            if turn == 1:
                for idx in range(0, len(args1), 6):
                    if abort_event.is_set():
                        stream1_aborted.set()
                        return
                    tc: dict[str, Any] = {"index": 0, "function": {"arguments": args1[idx : idx + 6]}}
                    if idx == 0:
                        tc["id"] = "call_preempt_1"
                        tc["type"] = "function"
                        tc["function"]["name"] = "python"
                    yield {"delta": "", "content": "", "reasoning": "", "tool_calls": [tc], "finish_reason": None, "usage": None}
                    time.sleep(0.015)
                yield {"delta": "", "content": "", "reasoning": "", "tool_calls": None, "finish_reason": "tool_calls", "usage": None}
            elif turn == 2:
                yield {
                    "delta": "",
                    "content": "",
                    "reasoning": "",
                    "tool_calls": [{"index": 0, "id": "call_preempt_2", "type": "function", "function": {"name": "python", "arguments": args2}}],
                    "finish_reason": "tool_calls",
                    "usage": None,
                }
            else:
                yield {
                    "delta": "",
                    "content": "",
                    "reasoning": "",
                    "tool_calls": [{"index": 0, "id": "call_preempt_3", "type": "function", "function": {"name": "finish", "arguments": args3}}],
                    "finish_reason": "tool_calls",
                    "usage": None,
                }

        return 200, _gen()

    def fire_steer() -> None:
        stmt1_started.wait(timeout=5.0)
        time.sleep(0.03)
        steering.push_steering("Redirect to blue bowl!")

    threading.Thread(target=fire_steer, daemon=True).start()

    gen = run_skydive_duplex_agent(
        "PROMPT",
        card_images,
        toolkit,
        model="gpt-6.3-astra",
        base_url="https://api.example.test/openai/v1",
        api_key="sk-test",
        max_turns=10,
        budget_s=30.0,
        out_dir=tmp_path / "out",
        stream_transport=stream_transport,
        duplex_config=DuplexConfig(enable_streaming_exec=True, enable_stream_abort=True, enable_async_step_io=False),
        steering_channel=steering,
        controller=ctrl,
        api_protocol="openai_tools",
        reasoning_effort="xhigh",
    )

    assert gen["status"] == "completed"
    assert toolkit.finish == {"status": "success", "summary": "pivoted"}
    assert stream1_aborted.is_set()
    assert toolkit._globals.get("ran_1") is True
    assert "must_not_run" not in toolkit._globals
    # Committed assistant tool_call 1 must NOT contain must_not_run, and matches tool_call_id!
    turn2_msgs = seen_bodies[1]["messages"]
    committed_args = json.loads(turn2_msgs[1]["tool_calls"][0]["function"]["arguments"])
    assert "must_not_run" not in committed_args["code"]
    assert turn2_msgs[2]["role"] == "tool"
    assert turn2_msgs[2]["tool_call_id"] == "call_preempt_1"
    assert "Redirect to blue bowl!" in turn2_msgs[2]["content"]


def test_duplex_openai_tools_mid_thinking_preemption_no_orphan_tool(
    robo, tmp_path: Path, card_images: list[Path]
) -> None:
    toolkit = ArmToolkit(robo, workspace=tmp_path / "ws")
    steering = SteeringChannel()
    ctrl = DuplexController(steering=steering)
    seen_bodies: list[dict[str, Any]] = []
    thinking_started = threading.Event()

    def stream_transport(url: str, body: dict[str, Any], timeout_s: float, abort_event: threading.Event):
        _assert_openai_transcript_valid(body["messages"])
        seen_bodies.append(copy.deepcopy(body))
        turn = len(seen_bodies)

        def _gen():
            if turn == 1:
                thinking_started.set()
                for _ in range(40):
                    if abort_event.is_set():
                        return
                    yield {"delta": ".", "content": "", "reasoning": ".", "tool_calls": None, "finish_reason": None, "usage": None}
                    time.sleep(0.02)
            else:
                yield {
                    "delta": "",
                    "content": "",
                    "reasoning": "",
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "call_after_think",
                            "type": "function",
                            "function": {"name": "finish", "arguments": json.dumps({"status": "success", "summary": "ok"})},
                        }
                    ],
                    "finish_reason": "tool_calls",
                    "usage": None,
                }

        return 200, _gen()

    def fire_steer() -> None:
        thinking_started.wait(timeout=5.0)
        time.sleep(0.04)
        steering.push_steering("Urgent stop and replan!")

    threading.Thread(target=fire_steer, daemon=True).start()

    gen = run_skydive_duplex_agent(
        "PROMPT",
        card_images,
        toolkit,
        model="gpt-6.3-astra",
        base_url="https://api.example.test/openai/v1",
        api_key="sk-test",
        max_turns=10,
        budget_s=30.0,
        out_dir=tmp_path / "out",
        stream_transport=stream_transport,
        duplex_config=DuplexConfig(enable_streaming_exec=True, enable_stream_abort=True, enable_async_step_io=False),
        steering_channel=steering,
        controller=ctrl,
        api_protocol="openai_tools",
        reasoning_effort="xhigh",
    )

    assert gen["status"] == "completed"
    assert toolkit.finish == {"status": "success", "summary": "ok"}
    # Turn 2 messages must have assistant WITHOUT tool_calls, followed by user preempt notice!
    turn2_msgs = seen_bodies[1]["messages"]
    assert [m["role"] for m in turn2_msgs] == ["user", "assistant", "user"]
    assert "tool_calls" not in turn2_msgs[1]
    assert "Urgent stop and replan!" in str(turn2_msgs[2]["content"])


def test_duplex_openai_tools_non_streaming_ablation_and_empty_python_cell(
    robo, tmp_path: Path, card_images: list[Path]
) -> None:
    toolkit = ArmToolkit(robo, workspace=tmp_path / "ws")
    seen_bodies: list[dict[str, Any]] = []

    def stream_transport(url: str, body: dict[str, Any], timeout_s: float, abort_event: threading.Event):
        _assert_openai_transcript_valid(body["messages"])
        seen_bodies.append(copy.deepcopy(body))
        turn = len(seen_bodies)

        def _gen():
            if turn == 1:
                # Comment-only python cell (0 statements) + finish in next turn
                yield {
                    "delta": "",
                    "content": "",
                    "reasoning": "",
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "call_empty_py",
                            "type": "function",
                            "function": {"name": "python", "arguments": json.dumps({"code": "# comment only\n"})},
                        }
                    ],
                    "finish_reason": "tool_calls",
                    "usage": None,
                }
            else:
                yield {
                    "delta": "",
                    "content": "",
                    "reasoning": "",
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "call_fin",
                            "type": "function",
                            "function": {"name": "finish", "arguments": json.dumps({"status": "success", "summary": "done"})},
                        }
                    ],
                    "finish_reason": "tool_calls",
                    "usage": None,
                }

        return 200, _gen()

    for streaming_flag in (True, False):
        seen_bodies.clear()
        tk = ArmToolkit(robo, workspace=tmp_path / f"ws_{streaming_flag}")
        gen = run_skydive_duplex_agent(
            "PROMPT",
            card_images,
            tk,
            model="gpt-6.3-astra",
            base_url="https://api.example.test/openai/v1",
            api_key="sk-test",
            max_turns=10,
            budget_s=30.0,
            out_dir=tmp_path / f"out_{streaming_flag}",
            stream_transport=stream_transport,
            duplex_config=DuplexConfig(enable_streaming_exec=streaming_flag, enable_async_step_io=False),
            api_protocol="openai_tools",
            reasoning_effort="xhigh",
        )
        assert gen["status"] == "completed"
        assert tk.finish == {"status": "success", "summary": "done"}
        assert seen_bodies[1]["messages"][2]["role"] == "tool"
        assert seen_bodies[1]["messages"][2]["tool_call_id"] == "call_empty_py"


# ---------------------------------------------------------------------------
# 4. CLI, Helpers & Cost Accounting
# ---------------------------------------------------------------------------


def test_play_cli_api_protocol_and_reasoning_effort_defaults(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("PYRUALEAN_API_PROTOCOL", raising=False)
    monkeypatch.delenv("PYRUALEAN_REASONING_EFFORT", raising=False)
    parser, _ = play.build_parser("robodojo_xpl")
    default_args = parser.parse_args(["--task", "stack_blocks", "--out", str(tmp_path)])
    assert default_args.api_protocol == "qwen"
    assert default_args.reasoning_effort is None
    assert play.openai_options(default_args) == play.EVAL_OPENAI_OPTIONS

    astra_args = parser.parse_args(
        [
            "--task",
            "stack_blocks",
            "--out",
            str(tmp_path),
            "--api-protocol",
            "openai_tools",
            "--reasoning-effort",
            "xhigh",
        ]
    )
    opts = play.openai_options(astra_args)
    assert opts["api_protocol"] == "openai_tools"
    assert opts["reasoning_effort"] == "xhigh"
    assert normalize_api_protocol("openai_tools") == "openai_tools"
    assert normalize_reasoning_effort("xhigh") == "xhigh"
    with pytest.raises(ValueError):
        normalize_api_protocol("invalid_proto")


def test_estimate_api_cost_usd() -> None:
    # 1M uncached input ($8) + 1M cached input ($0.40) + 100K output ($4.00) = $12.40
    cost = estimate_api_cost_usd(
        "gpt-6.3-astra",
        input_tokens=2_000_000,
        cached_input_tokens=1_000_000,
        output_tokens=100_000,
    )
    assert cost == pytest.approx(12.40, abs=1e-5)
    assert estimate_api_cost_usd("PyRUA-Coder-1.0", input_tokens=10000, output_tokens=1000) is None
