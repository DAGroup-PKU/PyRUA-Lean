"""Unit and integration tests for S3 pipelined acceleration & two-phase bilingual voice duplex."""

from __future__ import annotations

import copy
import struct
import threading
import time
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from pyrualean.arms import ArmToolkit
from pyrualean.play import build_parser, episode_options
from pyrualean.qwen_layout import format_tool_call
from pyrualean.skydive.config import DuplexConfig
from pyrualean.skydive.duplex_runtime import run_skydive_duplex_agent
from pyrualean.skydive.reflex import DuplexController, SteeringChannel
from pyrualean.skydive.safety import ReleaseGate
from pyrualean.skydive.stream_parser import (
    PrefetchHint,
    StatementChunk,
    StreamingToolCallParser,
    ToolCallEvent,
)
from pyrualean.skydive.streaming_prompts import (
    BILINGUAL_INTERACTIVE_HEADER,
    ONE_CELL_STREAMING_HEADER,
    PYTHON_CELL_PREFILL,
    TURN0_LOCATE_PREFILL,
    build_turn_prefill,
    extract_gripper_arm,
    has_grasp_close,
    has_grasp_open,
    has_motion_call,
    is_dispatch_trigger,
)
from pyrualean.skydive.voice import (
    FastSys1Client,
    VoiceDuplexStream,
    VoiceIntentResult,
    WhisperAsrWorker,
    load_wav_16k_mono,
)


@pytest.fixture
def card_images(tmp_path: Path) -> list[Path]:
    from PIL import Image

    paths = []
    for name in ("cam_head.png", "cam_right_wrist.png"):
        path = tmp_path / "card" / name
        path.parent.mkdir(exist_ok=True)
        Image.new("RGB", (64, 64), (10, 20, 30)).save(path)
        paths.append(path)
    return paths


def _write_test_wav(path: Path, *, sample_rate: int = 16000, duration_s: float = 0.1) -> Path:
    n = max(1, int(sample_rate * duration_s))
    samples = [int(10000 * np.sin(2.0 * np.pi * 440.0 * i / sample_rate)) for i in range(n)]
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack(f"<{n}h", *samples))
    return path


# ---------------------------------------------------------------------------
# 1. Streaming Prompts, Prefill, Classifiers & Parser Prefix Seeding
# ---------------------------------------------------------------------------


def test_streaming_prompts_and_classifiers():
    assert build_turn_prefill(1, enable_assistant_prefill=False) == ""
    assert (
        build_turn_prefill(1, enable_assistant_prefill=True, prefill_turn0_locate=True)
        == TURN0_LOCATE_PREFILL
    )
    assert (
        build_turn_prefill(1, enable_assistant_prefill=True, prefill_turn0_locate=False)
        == PYTHON_CELL_PREFILL
    )
    assert build_turn_prefill(2, just_preempted=False, enable_assistant_prefill=True) == ""
    assert (
        build_turn_prefill(2, just_preempted=True, enable_assistant_prefill=True)
        == PYTHON_CELL_PREFILL
    )

    assert is_dispatch_trigger("a = robo.locate('black bowl')") is True
    assert is_dispatch_trigger("robo.move_to([0.1, 0.2, 0.8])") is True
    assert is_dispatch_trigger("dx = a.width_m * 0.40") is False

    assert has_motion_call("robo.move_to([0, 0, 0.85])") is True
    assert has_motion_call("a = robo.locate('bowl')") is False
    assert has_grasp_open("robo.set_gripper('right', robo.OPEN)") is True
    assert has_grasp_close("robo.set_gripper('right', robo.CLOSE)") is True
    assert has_grasp_open("robo.set_gripper('right', robo.CLOSE)") is False
    assert extract_gripper_arm("robo.set_gripper('left', robo.CLOSE)") == "left"
    assert extract_gripper_arm("robo.grip(arm='right', opening=0.0)") == "right"


def test_parser_seed_prefix_turn0_locate_and_abort():
    parser = StreamingToolCallParser(thinking=False)
    seed_events = parser.seed_prefix(TURN0_LOCATE_PREFILL)
    assert seed_events == []

    continuation = (
        "'black bowl')\n"
        "robo.move_to([0.1, 0.2, 0.9])\n"
        "never_reached = True\n"
        "</parameter>\n</function>\n</tool_call>"
    )
    events = []
    for i in range(0, len(continuation), 5):
        events.extend(parser.feed(continuation[i : i + 5]))
    events.extend(parser.finalize())

    hints = [e for e in events if isinstance(e, PrefetchHint)]
    stmts = [e for e in events if isinstance(e, StatementChunk)]
    calls = [e for e in events if isinstance(e, ToolCallEvent)]
    assert [(h.text_prompt, h.camera) for h in hints] == [("black bowl", "cam_head")]
    assert [s.code for s in stmts] == [
        "a = robo.locate('black bowl')\n",
        "robo.move_to([0.1, 0.2, 0.9])\n",
        "never_reached = True\n",
    ]
    assert len(calls) == 1 and calls[0].name == "python"
    assert parser.raw_text == TURN0_LOCATE_PREFILL + continuation

    # Verify clean transactional truncation when aborted after statement 0
    closed = parser.committed_text(0, "a = robo.locate('black bowl')\n")
    assert "a = robo.locate('black bowl')" in closed
    assert "never_reached" not in closed
    assert closed.endswith("</parameter>\n</function>\n</tool_call>")


# ---------------------------------------------------------------------------
# 2. 1-Cell Prompt, Assistant Prefill & Pure-Python Statement Coalescing
# ---------------------------------------------------------------------------


def test_duplex_1cell_prompt_and_assistant_prefill_e2e(robo, tmp_path, card_images):
    toolkit = ArmToolkit(robo, workspace=tmp_path / "ws")
    seen_bodies: list[dict[str, Any]] = []

    # Turn 1 receives assistant prefill `a = robo.locate(`, so server streams continuation only!
    replies = [
        "'black bowl')\nassert a.found\n</parameter>\n</function>\n</tool_call>",
        format_tool_call("finish", {"status": "success", "summary": "done"}),
    ]

    def transport(url, body, timeout_s, abort_event):
        seen_bodies.append(copy.deepcopy(body))
        idx = len(seen_bodies) - 1
        text = replies[idx]

        def _gen():
            for i in range(0, len(text), 7):
                if abort_event.is_set():
                    return
                yield {"delta": text[i : i + 7], "finish_reason": None, "usage": None}
            yield {
                "delta": "",
                "finish_reason": "stop",
                "usage": {"prompt_tokens": 300, "completion_tokens": 18},
            }

        return 200, _gen()

    cfg = DuplexConfig(
        enable_streaming_exec=True,
        enable_async_step_io=False,
        enable_1cell_streaming=True,
        enable_bilingual_steering=True,
        enable_assistant_prefill=True,
        prefill_turn0_locate=True,
    )
    gen = run_skydive_duplex_agent(
        "BASE_PROMPT",
        card_images,
        toolkit,
        model="PyRUA-Coder-1.0",
        base_url="http://local.test/v1",
        api_key=None,
        max_turns=8,
        budget_s=30.0,
        out_dir=tmp_path / "out",
        stream_transport=transport,
        thinking=False,
        duplex_config=cfg,
    )

    assert gen["status"] == "completed"
    assert toolkit.finish == {"status": "success", "summary": "done"}
    assert toolkit._globals["a"].found is True

    # Turn 1 prompt has both opt-in headers + assistant prefill flags
    turn1_prompt = str(seen_bodies[0]["messages"][0]["content"][0]["text"])
    assert ONE_CELL_STREAMING_HEADER.strip()[:40] in turn1_prompt
    assert BILINGUAL_INTERACTIVE_HEADER.strip()[:40] in turn1_prompt
    assert seen_bodies[0]["continue_final_message"] is True
    assert seen_bodies[0]["add_generation_prompt"] is False
    assert seen_bodies[0]["messages"][-1] == {"role": "assistant", "content": TURN0_LOCATE_PREFILL}

    # Turn 2 is NOT prefilled so finish() can be chosen freely
    assert "continue_final_message" not in seen_bodies[1]
    assert gen["skydive"]["per_turn"][0]["used_prefill"] is True
    assert gen["skydive"]["per_turn"][1]["used_prefill"] is False


def test_duplex_statement_coalescing_batches_pure_python(robo, tmp_path, card_images):
    toolkit = ArmToolkit(robo, workspace=tmp_path / "ws")
    exec_calls: list[str] = []

    from pyrualean.skydive import hooks as skydive_hooks

    orig_exec_stmt = skydive_hooks.StreamingCellSession.execute_statement

    def spy_exec(self, stmt_code: str) -> bool:
        exec_calls.append(stmt_code)
        return orig_exec_stmt(self, stmt_code)

    monkey = pytest.MonkeyPatch()
    monkey.setattr(skydive_hooks.StreamingCellSession, "execute_statement", spy_exec)
    try:
        replies = [
            format_tool_call(
                "python",
                {
                    "code": (
                        "x = 1\n"
                        "y = 2\n"
                        "z = x + y\n"
                        "a = robo.locate('black bowl')\n"
                        "dx = 0.04\n"
                        "dy = 0.01\n"
                        "robo.show('cam_head')\n"
                    )
                },
            ),
            format_tool_call("finish", {"status": "success", "summary": "coalesced"}),
        ]
        idx = 0

        def transport(url, body, timeout_s, abort_event):
            nonlocal idx
            text = replies[idx]
            idx += 1

            def _gen():
                yield {
                    "delta": text,
                    "finish_reason": "stop",
                    "usage": {"prompt_tokens": 100, "completion_tokens": 20},
                }

            return 200, _gen()

        gen = run_skydive_duplex_agent(
            "PROMPT",
            card_images,
            toolkit,
            model="PyRUA-Coder-1.0",
            base_url="http://local.test/v1",
            api_key=None,
            max_turns=8,
            budget_s=30.0,
            out_dir=tmp_path / "out",
            stream_transport=transport,
            thinking=False,
            duplex_config=DuplexConfig(
                enable_streaming_exec=True,
                enable_async_step_io=False,
                coalesce_pure_python_stmts=True,
            ),
        )
    finally:
        monkey.undo()

    assert gen["status"] == "completed"
    assert toolkit._globals["z"] == 3
    assert toolkit._globals["a"].found is True
    # 7 statements coalesced into exactly 2 trigger-bounded executions!
    assert len(exec_calls) == 2
    assert "x = 1" in exec_calls[0] and "robo.locate" in exec_calls[0]
    assert "dx = 0.04" in exec_calls[1] and "robo.show" in exec_calls[1]


# ---------------------------------------------------------------------------
# 3. Cross-Turn Pipelined Lookahead + Arrival Consistency Gate (HIT & REVOKE)
# ---------------------------------------------------------------------------


def test_cross_turn_lookahead_post_open_hit(robo, tmp_path, card_images):
    """While Turn 1 retreats after set_gripper(OPEN), Turn 2 decodes concurrently and HITS."""
    toolkit = ArmToolkit(robo, workspace=tmp_path / "ws")
    turn2_req_t: list[float] = []
    retreat_done_t: list[float] = []
    seen_bodies: list[dict[str, Any]] = []

    def _mark_retreat_done():
        retreat_done_t.append(time.perf_counter())

    toolkit._globals["_mark_retreat_done"] = _mark_retreat_done

    reply1 = format_tool_call(
        "python",
        {
            "code": (
                "robo.set_gripper('right', robo.OPEN)\n"
                "time.sleep(0.25)\n"
                "robo.move_to([0.05, 0.15, 0.95], arm='right')\n"
                "_mark_retreat_done()\n"
            )
        },
    )
    reply2 = format_tool_call("finish", {"status": "success", "summary": "lookahead ok"})
    replies = [reply1, reply2]

    def transport(url, body, timeout_s, abort_event):
        seen_bodies.append(copy.deepcopy(body))
        idx = len(seen_bodies) - 1
        if idx == 1:
            turn2_req_t.append(time.perf_counter())
        text = replies[idx]

        def _gen():
            if idx == 1:
                time.sleep(0.05)
            yield {
                "delta": text,
                "finish_reason": "stop",
                "usage": {"prompt_tokens": 250, "completion_tokens": 20},
            }

        return 200, _gen()

    cfg = DuplexConfig(
        enable_streaming_exec=True,
        enable_async_step_io=False,
        enable_cross_turn_lookahead=True,
        lookahead_settle_s=0.05,
    )
    gen = run_skydive_duplex_agent(
        "PROMPT",
        card_images,
        toolkit,
        model="PyRUA-Coder-1.0",
        base_url="http://local.test/v1",
        api_key=None,
        max_turns=8,
        budget_s=30.0,
        out_dir=tmp_path / "out",
        stream_transport=transport,
        thinking=False,
        duplex_config=cfg,
    )

    assert gen["status"] == "completed"
    assert toolkit.finish == {"status": "success", "summary": "lookahead ok"}
    assert len(turn2_req_t) == 1 and len(retreat_done_t) == 1
    # Turn 2 HTTP request MUST have started BEFORE Turn 1's retreat finished!
    assert turn2_req_t[0] < retreat_done_t[0]
    sk = gen["skydive"]
    assert sk["lookahead_hits"] == 1
    assert sk["lookahead_revokes"] == 0
    assert sk["lookahead_overlap_saved_s"] > 0.02
    assert sk["per_turn"][1]["used_lookahead"] is True
    # Strict user/assistant alternation preserved
    roles = [m["role"] for m in seen_bodies[1]["messages"]]
    assert roles == ["user", "assistant", "user"]
    assert "[IN-FLIGHT LIVE OBS" in str(seen_bodies[1]["messages"][-1]["content"])


def test_cross_turn_lookahead_post_close_slip_revokes_cleanly(robo, tmp_path, card_images):
    """Post-close lookahead launches when opening >= 0.01, then REVOKES if object slips during lift."""
    toolkit = ArmToolkit(robo, workspace=tmp_path / "ws")
    spec_aborted = threading.Event()
    seen_bodies: list[dict[str, Any]] = []

    def _simulate_grasp_and_slip():
        # Immediately after CLOSE, gripper holds object (opening = 0.05) -> lookahead launches!
        robo.state()
        assert robo._last_state is not None
        object.__setattr__(robo._last_state.right, "gripper", 0.05)

    def _simulate_slip_during_lift():
        time.sleep(0.18)
        # Object slips mid-lift on backend + state -> opening collapses to 0.002 (< 0.01) -> revoke!
        robo._backend.holding = False
        robo._backend.opening = 0.002
        assert robo._last_state is not None
        object.__setattr__(robo._last_state.right, "gripper", 0.002)

    toolkit._globals["_simulate_grasp_and_slip"] = _simulate_grasp_and_slip
    toolkit._globals["_simulate_slip_during_lift"] = _simulate_slip_during_lift

    reply1 = format_tool_call(
        "python",
        {
            "code": (
                "_simulate_grasp_and_slip()\n"
                "robo.set_gripper('right', robo.CLOSE)\n"
                "_simulate_slip_during_lift()\n"
                "robo.move_to([0.05, -0.05, 0.92], arm='right')\n"
            )
        },
    )
    # Note: FakeLiberoBackend.set_gripper updates _last_state.right.gripper to 0.0 if empty;
    # set holding=True so CLOSE leaves opening > 0.01 before our lift slip collapses it!
    robo._backend.holding = True

    reply_spec_stale = format_tool_call("python", {"code": "stale_spec_ran = True\n"})
    reply2_real = format_tool_call("finish", {"status": "success", "summary": "recovered after revoke"})
    replies = [reply1, reply_spec_stale, reply2_real]

    def transport(url, body, timeout_s, abort_event):
        seen_bodies.append(copy.deepcopy(body))
        idx = len(seen_bodies) - 1
        text = replies[idx]

        def _gen():
            if idx == 1:
                # Slow speculative stream so we can verify abort_event fires cleanly
                for i in range(0, len(text), 4):
                    if abort_event.is_set():
                        spec_aborted.set()
                        return
                    time.sleep(0.02)
                    yield {"delta": text[i : i + 4], "finish_reason": None, "usage": None}
            else:
                yield {
                    "delta": text,
                    "finish_reason": "stop",
                    "usage": {"prompt_tokens": 200, "completion_tokens": 15},
                }

        return 200, _gen()

    # Keep opening at 0.05 on CLOSE (holding=True in FakeLiberoBackend gives opening=0.45 when close)
    cfg = DuplexConfig(
        enable_streaming_exec=True,
        enable_async_step_io=False,
        enable_cross_turn_lookahead=True,
        lookahead_min_grasp_opening=0.01,
        enable_slip_reflex=False,  # isolate lookahead arrival-consistency gate!
    )
    gen = run_skydive_duplex_agent(
        "PROMPT",
        card_images,
        toolkit,
        model="PyRUA-Coder-1.0",
        base_url="http://local.test/v1",
        api_key=None,
        max_turns=8,
        budget_s=30.0,
        out_dir=tmp_path / "out",
        stream_transport=transport,
        thinking=False,
        duplex_config=cfg,
    )

    assert gen["status"] == "completed"
    assert "stale_spec_ran" not in toolkit._globals
    sk = gen["skydive"]
    assert sk["lookahead_hits"] == 0
    assert sk["lookahead_revokes"] == 1
    assert any("post_lift_slip_opening" in r for r in sk["lookahead_revoke_reasons"])
    # Real Turn 2 MUST NOT contain stale speculative observation!
    assert "[IN-FLIGHT LIVE OBS" not in str(seen_bodies[2]["messages"][-1]["content"])


def test_cross_turn_lookahead_exception_revokes_cleanly(robo, tmp_path, card_images):
    """If Turn 1 raises after lookahead launches, Gate revokes and Turn 2 sees real exception."""
    toolkit = ArmToolkit(robo, workspace=tmp_path / "ws")
    seen_bodies: list[dict[str, Any]] = []

    reply1 = format_tool_call(
        "python",
        {
            "code": (
                "robo.set_gripper('right', robo.OPEN)\n"
                "time.sleep(0.18)\n"
                "raise RuntimeError('RETRY_GRASP')\n"
            )
        },
    )
    reply_spec = format_tool_call("finish", {"status": "success", "summary": "wrong spec finish"})
    reply2_real = format_tool_call("finish", {"status": "success", "summary": "saw retry_grasp"})
    replies = [reply1, reply_spec, reply2_real]

    def transport(url, body, timeout_s, abort_event):
        seen_bodies.append(copy.deepcopy(body))
        idx = len(seen_bodies) - 1
        text = replies[idx]

        def _gen():
            yield {
                "delta": text,
                "finish_reason": "stop",
                "usage": {"prompt_tokens": 150, "completion_tokens": 15},
            }

        return 200, _gen()

    gen = run_skydive_duplex_agent(
        "PROMPT",
        card_images,
        toolkit,
        model="PyRUA-Coder-1.0",
        base_url="http://local.test/v1",
        api_key=None,
        max_turns=8,
        budget_s=30.0,
        out_dir=tmp_path / "out",
        stream_transport=transport,
        thinking=False,
        duplex_config=DuplexConfig(
            enable_streaming_exec=True,
            enable_async_step_io=False,
            enable_cross_turn_lookahead=True,
            lookahead_settle_s=0.04,
        ),
    )

    assert gen["status"] == "completed"
    assert toolkit.finish == {"status": "success", "summary": "saw retry_grasp"}
    assert gen["skydive"]["lookahead_revokes"] == 1
    assert "python_exception" in gen["skydive"]["lookahead_revoke_reasons"]
    assert "RETRY_GRASP" in str(seen_bodies[2]["messages"][-1]["content"])


# ---------------------------------------------------------------------------
# 4. Two-Phase Bilingual Voice Stream & Continuous Multi-Task Sessions
# ---------------------------------------------------------------------------


def test_voice_wav_loader_and_chatter_resilience(tmp_path: Path):
    wav_16k = _write_test_wav(tmp_path / "chatter.wav", sample_rate=16000, duration_s=0.1)
    wav_44k = _write_test_wav(tmp_path / "stop.wav", sample_rate=44100, duration_s=0.1)

    arr16 = load_wav_16k_mono(wav_16k)
    arr44 = load_wav_16k_mono(wav_44k)
    assert arr16.dtype == np.float32 and abs(arr16.size - 1600) <= 2
    assert arr44.dtype == np.float32 and abs(arr44.size - 1600) <= 5

    gate = ReleaseGate()
    steering = SteeringChannel(gate=gate)

    intents = {
        str(wav_16k): VoiceIntentResult(intent="CONTINUE_OK", confidence=0.999, latency_ms=36.5),
        str(wav_44k): VoiceIntentResult(intent="STOP", confidence=0.995, latency_ms=34.0),
    }
    sys1 = FastSys1Client(classify_fn=lambda p: intents[p])
    vs = VoiceDuplexStream(steering, sys1_client=sys1)
    try:
        ev_chat = vs.submit_wav(wav_16k)
        assert ev_chat.preempted is False
        assert ev_chat.action_taken == "ignored_chatter"
        assert steering.has_pending() is False
        assert gate.hazard_active is False

        ev_stop = vs.submit_wav(wav_44k)
        assert ev_stop.preempted is True
        assert ev_stop.action_taken == "safety_stop"
        assert steering.has_pending() is True
        assert gate.hazard_active is True

        summary = vs.summary()
        assert summary["ignored_chatter"] == 1
        assert summary["safety_stops"] == 1
        assert summary["preempts"] == 1
    finally:
        vs.close()


def test_voice_two_phase_bilingual_redirect_e2e(robo, tmp_path, card_images):
    """Phase-1 <50ms preempt halts arm immediately; Phase-2 bilingual ASR attaches Mandarin verbatim."""
    wav_zh = _write_test_wav(tmp_path / "handover_zh.wav")
    toolkit = ArmToolkit(robo, workspace=tmp_path / "ws")
    steering = SteeringChannel()
    ctrl = DuplexController(steering=steering)

    asr_thread_ids: set[int] = set()

    def fake_whisper(wav_path: str) -> str:
        asr_thread_ids.add(threading.get_ident())
        # Simulate ~80ms Whisper-v3-turbo bilingual decode overlapping with arm halt!
        time.sleep(0.08)
        return "把这个直接放到我的手上吧。"

    sys1 = FastSys1Client(
        classify_fn=lambda _p: {
            "intent": "INTERRUPT_REDIRECT",
            "confidence": 0.984,
            "latency_ms": 38.2,
        }
    )
    asr = WhisperAsrWorker(transcribe_fn=fake_whisper)
    vs = VoiceDuplexStream(steering, sys1_client=sys1, asr_worker=asr, async_asr_on_redirect=True)

    stmt1_ran = threading.Event()
    toolkit._globals["_stmt1_ran"] = stmt1_ran.set
    # Turn 1 gets PYTHON_CELL_PREFILL (prefill_turn0_locate=False), so stream continuation only!
    reply1 = (
        "ran_before_voice = True\n"
        "_stmt1_ran()\n"
        "time.sleep(0.25)\n"
        "must_not_run_after_voice = True\n"
        "</parameter>\n</function>\n</tool_call>"
    )
    # Turn 2 gets post-preempt PYTHON_CELL_PREFILL when enable_assistant_prefill=True!
    reply2 = "handover_done = True\n</parameter>\n</function>\n</tool_call>"
    reply3 = format_tool_call("finish", {"status": "success", "summary": "handed over"})
    replies = [reply1, reply2, reply3]
    seen_bodies: list[dict[str, Any]] = []

    def transport(url, body, timeout_s, abort_event):
        seen_bodies.append(copy.deepcopy(body))
        idx = len(seen_bodies) - 1
        text = replies[idx]

        def _gen():
            for i in range(0, len(text), 6):
                if abort_event.is_set():
                    return
                if idx == 0:
                    time.sleep(0.015)
                yield {"delta": text[i : i + 6], "finish_reason": None, "usage": None}
            yield {
                "delta": "",
                "finish_reason": "stop",
                "usage": {"prompt_tokens": 200, "completion_tokens": 15},
            }

        return 200, _gen()

    def speak_mid_flight():
        stmt1_ran.wait(timeout=5.0)
        time.sleep(0.02)
        vs.submit_wav(wav_zh)

    threading.Thread(target=speak_mid_flight, daemon=True).start()

    try:
        gen = run_skydive_duplex_agent(
            "PROMPT",
            card_images,
            toolkit,
            model="PyRUA-Coder-1.0",
            base_url="http://local.test/v1",
            api_key=None,
            max_turns=10,
            budget_s=30.0,
            out_dir=tmp_path / "out",
            stream_transport=transport,
            thinking=False,
            controller=ctrl,
            voice_stream=vs,
            duplex_config=DuplexConfig(
                enable_streaming_exec=True,
                enable_async_step_io=False,
                enable_bilingual_steering=True,
                enable_assistant_prefill=True,
                prefill_turn0_locate=False,
            ),
        )
    finally:
        vs.close()

    assert gen["status"] == "completed"
    assert toolkit._globals.get("ran_before_voice") is True
    assert "must_not_run_after_voice" not in toolkit._globals
    assert toolkit._globals.get("handover_done") is True
    # Turn 2 MUST receive exact verbatim Mandarin ASR text (NOT Phase-1 placeholder!)
    turn2_obs = str(seen_bodies[1]["messages"][-2]["content"])
    assert "把这个直接放到我的手上吧。" in turn2_obs
    assert "transcribing..." not in turn2_obs
    # Turn 2 used post-preempt assistant prefill!
    assert seen_bodies[1]["continue_final_message"] is True
    assert seen_bodies[1]["messages"][-1] == {"role": "assistant", "content": PYTHON_CELL_PREFILL}
    # Dedicated single ASR worker thread verified
    assert len(asr_thread_ids) == 1
    assert gen["skydive"]["voice"]["preempts"] == 1
    assert gen["skydive"]["voice"]["events"][0]["transcript"] == "把这个直接放到我的手上吧。"


def test_continuous_multi_task_voice_session_warm_kv(robo, tmp_path, card_images):
    """Continuous session chains Beat 1 -> idle spoken Beat 2 on warm KV cache without reset."""
    wav_beat2 = _write_test_wav(tmp_path / "beat2_zh.wav")
    toolkit = ArmToolkit(robo, workspace=tmp_path / "ws")
    steering = SteeringChannel()
    asr = WhisperAsrWorker(
        transcribe_fn=lambda _p: "很好！接下来把前面那个红色番茄酱罐拿起来，放进篮子里。"
    )
    vs = VoiceDuplexStream(steering, asr_worker=asr)

    # Queue follow-up voice task cleanly while idle (Beat 2)
    ev2 = vs.submit_wav(wav_beat2, is_idle=True)
    assert ev2.preempted is False and ev2.action_taken == "queued_next_task"

    replies = [
        format_tool_call("python", {"code": "beat1_ran = True\n"}),
        format_tool_call("finish", {"status": "success", "summary": "beat 1 done"}),
        format_tool_call("python", {"code": "beat2_ran = True\n"}),
        format_tool_call("finish", {"status": "success", "summary": "beat 2 done"}),
    ]
    seen_bodies: list[dict[str, Any]] = []

    def transport(url, body, timeout_s, abort_event):
        seen_bodies.append(copy.deepcopy(body))
        text = replies[len(seen_bodies) - 1]

        def _gen():
            yield {
                "delta": text,
                "finish_reason": "stop",
                "usage": {"prompt_tokens": 300, "completion_tokens": 15},
            }

        return 200, _gen()

    try:
        gen = run_skydive_duplex_agent(
            "BEAT1_PROMPT",
            card_images,
            toolkit,
            model="PyRUA-Coder-1.0",
            base_url="http://local.test/v1",
            api_key=None,
            max_turns=10,
            budget_s=30.0,
            out_dir=tmp_path / "out",
            stream_transport=transport,
            thinking=False,
            voice_stream=vs,
            duplex_config=DuplexConfig(
                enable_streaming_exec=True,
                enable_async_step_io=False,
                enable_continuous_session=True,
                enable_bilingual_steering=True,
            ),
        )
    finally:
        vs.close()

    assert gen["status"] == "completed"
    assert toolkit._globals.get("beat1_ran") is True
    assert toolkit._globals.get("beat2_ran") is True
    assert toolkit.finish == {"status": "success", "summary": "beat 2 done"}
    assert gen["skydive"]["continuous_tasks_completed"] == 1
    # Verify Beat 2 request kept Beat 1's Turn-0 prefix and strict user/assistant alternation!
    beat2_msgs = seen_bodies[2]["messages"]
    assert "BEAT1_PROMPT" in str(beat2_msgs[0]["content"])
    assert "红色番茄酱罐" in str(beat2_msgs[-1]["content"])
    roles = [m["role"] for m in beat2_msgs]
    assert roles == ["user", "assistant", "user", "assistant", "user"]


# ---------------------------------------------------------------------------
# 5. CLI Flags & Backward-Compatibility Defaults
# ---------------------------------------------------------------------------


def test_play_cli_s3_and_voice_flags(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("PYRUALEAN_VOICE_SYS1_URL", "http://127.0.0.1:8100")
    parser, host = build_parser("libero_xpl")
    args = parser.parse_args(
        [
            "--suite",
            "libero_goal",
            "--task",
            "0",
            "--seed",
            "40",
            "--out",
            str(tmp_path / "run"),
            "--duplex",
            "--duplex-s3",
            "--duplex-bilingual",
            "--duplex-continuous",
            "--no-voice",
        ]
    )
    opts = episode_options(args, "libero_xpl", host)
    dcfg = opts["duplex_config"]
    assert opts["duplex"] is True
    assert dcfg.enable_1cell_streaming is True
    assert dcfg.enable_assistant_prefill is True
    assert dcfg.coalesce_pure_python_stmts is True
    # S3 preset protects hybrid GDN/Mamba RadixCache: lookahead requires explicit --duplex-lookahead
    assert dcfg.enable_cross_turn_lookahead is False
    assert dcfg.preserve_completed_prefix_on_preempt is True
    assert dcfg.enable_bilingual_steering is True
    assert dcfg.enable_continuous_session is True
    assert dcfg.continuous_idle_wait_s == 120.0
    # --no-voice MUST override PYRUALEAN_VOICE_* env vars cleanly!
    assert opts["voice_stream"] is None


def test_default_duplex_config_preserves_backward_compatibility():
    cfg = DuplexConfig()
    assert cfg.enable_1cell_streaming is False
    assert cfg.enable_bilingual_steering is False
    assert cfg.enable_assistant_prefill is False
    assert cfg.coalesce_pure_python_stmts is False
    assert cfg.enable_cross_turn_lookahead is False
    assert cfg.enable_continuous_session is False
    assert cfg.preserve_completed_prefix_on_preempt is False


def test_duplex_config_env_overrides_and_hybrid_lookahead_guard(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("PYRUALEAN_DUPLEX_S3", "1")
    monkeypatch.setenv("PYRUALEAN_DUPLEX_BILINGUAL", "1")
    monkeypatch.setenv("PYRUALEAN_DUPLEX_CONTINUOUS", "1")
    monkeypatch.setenv("PYRUALEAN_CONTINUOUS_IDLE_WAIT_S", "45")
    monkeypatch.setenv("PYRUALEAN_KV_VISION_HI", "160")
    monkeypatch.setenv("PYRUALEAN_KV_VISION_LO", "24")
    monkeypatch.setenv("PYRUALEAN_KV_MAX_PROMPT_TOKENS", "54000")
    monkeypatch.delenv("PYRUALEAN_DUPLEX_LOOKAHEAD", raising=False)

    # Pure dataclass constructor MUST NOT be silently overwritten by ambient env vars
    direct = DuplexConfig(kv_vision_hi=36, kv_vision_lo=16)
    assert direct.enable_1cell_streaming is False
    assert direct.kv_vision_hi == 36
    assert direct.kv_vision_lo == 16

    # Explicit from_env() reads PYRUALEAN_* env vars while honoring explicit overrides
    cfg = DuplexConfig.from_env()
    assert cfg.enable_1cell_streaming is True
    assert cfg.enable_assistant_prefill is True
    assert cfg.coalesce_pure_python_stmts is True
    assert cfg.preserve_completed_prefix_on_preempt is True
    # Protects hybrid GDN/Mamba RadixCache on live redirects unless explicitly opted in
    assert cfg.enable_cross_turn_lookahead is False
    assert cfg.enable_bilingual_steering is True
    assert cfg.enable_continuous_session is True
    assert cfg.continuous_idle_wait_s == 45.0
    assert cfg.kv_vision_hi == 160
    assert cfg.kv_vision_lo == 24
    assert cfg.kv_max_prompt_tokens == 54000

    override_cfg = DuplexConfig.from_env(kv_vision_hi=36, enable_cross_turn_lookahead=False)
    assert override_cfg.kv_vision_hi == 36
    assert override_cfg.enable_cross_turn_lookahead is False

    monkeypatch.setenv("PYRUALEAN_DUPLEX_LOOKAHEAD", "1")
    assert DuplexConfig.from_env().enable_cross_turn_lookahead is True


def test_preserve_completed_prefix_on_post_decode_preempt(robo, tmp_path: Path, card_images):
    """When stream already finished (`finish_reason='stop'`) before mid-motion preemption,
    preserving raw_text verbatim keeps prefix cache aligned and reports skipped lines in tool_response."""
    toolkit = ArmToolkit(robo, workspace=tmp_path / "ws")
    steering = SteeringChannel()
    stmt1_ran = threading.Event()
    toolkit._globals["_stmt1_ran"] = stmt1_ran.set

    reply1 = format_tool_call(
        "python",
        {
            "code": (
                "ran_line1 = True\n"
                "_stmt1_ran()\n"
                "time.sleep(0.15)\n"
                "ran_line3 = True\n"
            )
        },
    )
    reply2 = format_tool_call("finish", {"status": "success", "summary": "recovered after preempt"})

    seen_bodies: list[dict] = []
    call_idx = {"n": 0}

    def transport(_url, body, _timeout, _abort_ev):
        seen_bodies.append(copy.deepcopy(body))
        call_idx["n"] += 1
        if call_idx["n"] == 1:
            def _inject():
                if stmt1_ran.wait(timeout=3.0):
                    time.sleep(0.02)
                    steering.push_steering("改抓红色的笔")
            threading.Thread(target=_inject, daemon=True).start()
            return 200, iter([{"delta": reply1, "finish_reason": "stop", "usage": None}])
        return 200, iter([{"delta": reply2, "finish_reason": "stop", "usage": None}])

    cfg = DuplexConfig(
        enable_streaming_exec=True,
        enable_stream_abort=True,
        preserve_completed_prefix_on_preempt=True,
    )
    out = tmp_path / "run_preserve"
    run_skydive_duplex_agent(
        "PROMPT",
        card_images,
        toolkit,
        model="fake",
        base_url="http://127.0.0.1:1/v1",
        api_key=None,
        max_turns=5,
        budget_s=15.0,
        out_dir=out,
        stream_transport=transport,
        duplex_config=cfg,
        steering_channel=steering,
    )
    assert toolkit.finish == {"status": "success", "summary": "recovered after preempt"}
    assert toolkit._globals.get("ran_line1") is True
    assert toolkit._globals.get("ran_line3") is None
    assert len(seen_bodies) == 2
    # Turn-2 sees the complete raw assistant reply verbatim + preempted_mid_cell metadata in tool_response
    msgs_t2 = seen_bodies[1]["messages"]
    assert "ran_line3 = True" in str(msgs_t2[1]["content"])
    assert "preempted_mid_cell" in str(msgs_t2[2]["content"])


def test_continuous_session_waits_on_steering_channel(robo, tmp_path: Path, card_images):
    """Continuous session without voice_stream/callback waits on SteeringChannel and chains warm."""
    toolkit = ArmToolkit(robo, workspace=tmp_path / "ws")
    steering = SteeringChannel()

    replies = [
        format_tool_call("finish", {"status": "success", "summary": "beat 1 done"}),
        format_tool_call("python", {"code": "beat2_steering = True\n"}),
        format_tool_call("finish", {"status": "success", "summary": "beat 2 done"}),
    ]
    call_idx = {"n": 0}

    def transport(_url, _body, _timeout, _abort_ev):
        i = call_idx["n"]
        call_idx["n"] += 1
        if i == 0:
            def _push_next():
                time.sleep(0.12)
                steering.push_steering("把笔放到笔筒里")
            threading.Thread(target=_push_next, daemon=True).start()
        elif i == 2:
            def _stop_after_beat2():
                time.sleep(0.12)
                steering.push_safety_stop("operator_stop")
            threading.Thread(target=_stop_after_beat2, daemon=True).start()
        return 200, iter([{"delta": replies[i], "finish_reason": "stop", "usage": None}])

    cfg = DuplexConfig(
        enable_continuous_session=True,
        continuous_idle_wait_s=1.5,
    )
    gen = run_skydive_duplex_agent(
        "BEAT1",
        card_images,
        toolkit,
        model="fake",
        base_url="http://127.0.0.1:1/v1",
        api_key=None,
        max_turns=6,
        budget_s=15.0,
        out_dir=tmp_path / "run_cont_steer",
        stream_transport=transport,
        duplex_config=cfg,
        steering_channel=steering,
    )
    assert toolkit._globals.get("beat2_steering") is True
    assert gen["skydive"]["continuous_tasks_completed"] == 1


def test_fastsys1_client_sends_audio_b64_for_remote_lan(tmp_path: Path):
    """FastSys1Client attaches base64 WAV payload so remote LAN voice servers can decode audio."""
    from pyrualean.skydive.voice import FastSys1Client

    wav_file = tmp_path / "sample.wav"
    wav_file.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")
    captured: dict = {}

    class _FakeResp:
        def raise_for_status(self) -> None:
            pass

        def json(self) -> dict:
            return {"intent": "INTERRUPT_REDIRECT", "confidence": 0.95}

    class _FakeHttp:
        def post(self, url, json=None):
            captured["url"] = url
            captured["json"] = json
            return _FakeResp()

    cli = FastSys1Client("http://127.0.0.1:8100")
    cli._http_client = _FakeHttp()
    res = cli.classify(wav_file)
    assert res.intent == "INTERRUPT_REDIRECT"
    assert "audio_b64" in captured["json"]
    assert captured["json"]["audio_b64"]


# ---------------------------------------------------------------------------
# 5. P0/P1 Regression Tests (Pre-Merge Dual-Audit Hardening)
# ---------------------------------------------------------------------------


def test_gripper_ast_helpers_distinguish_open_close_keep_and_dead_branches():
    from pyrualean.skydive.streaming_prompts import (
        extract_gripper_arm,
        has_grasp_close,
        has_grasp_open,
    )

    # -1 is OPEN, 0 is KEEP, +1 is CLOSE
    assert has_grasp_open("robo.grip('right', -1)") is True
    assert has_grasp_close("robo.grip('right', -1)") is False
    assert has_grasp_open("robo.grip('right', 0)") is False
    assert has_grasp_close("robo.grip('right', 0)") is False
    assert has_grasp_close("robo.set_gripper('left', 1)") is True
    assert has_grasp_open("robo.set_gripper('left', 1)") is False
    assert extract_gripper_arm("robo.set_gripper('left', robo.OPEN)") == "left"

    # Statically dead if False branch must NOT trigger lookahead
    dead = "if False:\n    robo.set_gripper('right', robo.OPEN)\n"
    assert has_grasp_open(dead) is False
    assert has_grasp_close(dead) is False

    # XML-wrapped tool calls are parsed accurately too
    xml_open = format_tool_call("python", {"code": "robo.set_gripper('right', robo.OPEN)\n"})
    assert has_grasp_open(xml_open) is True
    assert has_grasp_close(xml_open) is False


def test_reply_halted_suppresses_trailing_cell_and_finish_after_python_exception(
    robo, tmp_path: Path, card_images
):
    """P0: A Python exception (e.g. RETRY_GRASP) in Cell 1 must halt Cell 2 and trailing finish()."""
    toolkit = ArmToolkit(robo, workspace=tmp_path / "ws")
    reply1 = (
        format_tool_call("python", {"code": "cell1_started = True\nraise RuntimeError('RETRY_GRASP')\n"})
        + "\n"
        + format_tool_call("python", {"code": "cell2_must_not_run = True\n"})
        + "\n"
        + format_tool_call("finish", {"status": "success", "summary": "premature finish"})
    )
    reply2 = format_tool_call("finish", {"status": "success", "summary": "recovered on turn 2"})
    seen_bodies: list[dict[str, Any]] = []

    def transport(_url, body, _timeout, _abort_ev):
        seen_bodies.append(copy.deepcopy(body))
        txt = reply1 if len(seen_bodies) == 1 else reply2
        return 200, iter([{"delta": txt, "finish_reason": "stop", "usage": None}])

    gen = run_skydive_duplex_agent(
        "PROMPT",
        card_images,
        toolkit,
        model="PyRUA-Coder-1.0",
        base_url="http://local.test/v1",
        api_key=None,
        max_turns=8,
        budget_s=15.0,
        out_dir=tmp_path / "out",
        stream_transport=transport,
        thinking=False,
        duplex_config=DuplexConfig(enable_streaming_exec=True, enable_async_step_io=False),
    )
    assert gen["status"] == "completed"
    assert toolkit._globals.get("cell1_started") is True
    assert "cell2_must_not_run" not in toolkit._globals
    assert toolkit.finish == {"status": "success", "summary": "recovered on turn 2"}
    assert len(seen_bodies) == 2
    assert "RETRY_GRASP" in str(seen_bodies[1]["messages"][-1]["content"])


def test_voice_stream_rebinds_to_explicit_steering_channel(robo, tmp_path: Path, card_images):
    """P0: Passing distinct steering_channel and voice_stream must unify them so voice STOP works."""
    wav_stop = _write_test_wav(tmp_path / "stop.wav")
    toolkit = ArmToolkit(robo, workspace=tmp_path / "ws")
    explicit_ch = SteeringChannel()
    separate_voice_ch = SteeringChannel()
    sys1 = FastSys1Client(classify_fn=lambda _p: VoiceIntentResult(intent="STOP", confidence=0.99))
    vs = VoiceDuplexStream(separate_voice_ch, sys1_client=sys1)

    stmt1_ran = threading.Event()
    toolkit._globals["_stmt1_ran"] = stmt1_ran.set
    reply1 = format_tool_call(
        "python",
        {"code": "_stmt1_ran()\ntime.sleep(0.25)\nafter_stop_must_not_run = True\n"},
    )
    reply2 = format_tool_call("finish", {"status": "aborted", "summary": "stopped safely"})
    idx = {"n": 0}

    def transport(_url, _body, _timeout, _abort_ev):
        i = idx["n"]
        idx["n"] += 1
        txt = reply1 if i == 0 else reply2
        return 200, iter([{"delta": txt, "finish_reason": "stop", "usage": None}])

    def _voice_stop():
        if stmt1_ran.wait(timeout=3.0):
            time.sleep(0.02)
            vs.submit_wav(wav_stop)
            time.sleep(0.05)
            # Clear hazard so Turn 2 can finish cleanly
            if explicit_ch.gate is not None:
                explicit_ch.gate.clear_hazard()

    threading.Thread(target=_voice_stop, daemon=True).start()
    try:
        gen = run_skydive_duplex_agent(
            "PROMPT",
            card_images,
            toolkit,
            model="PyRUA-Coder-1.0",
            base_url="http://local.test/v1",
            api_key=None,
            max_turns=6,
            budget_s=15.0,
            out_dir=tmp_path / "out",
            stream_transport=transport,
            steering_channel=explicit_ch,
            voice_stream=vs,
            duplex_config=DuplexConfig(enable_streaming_exec=True, enable_async_step_io=False),
        )
    finally:
        vs.close()

    assert gen["status"] == "completed"
    assert vs.steering is explicit_ch
    assert "after_stop_must_not_run" not in toolkit._globals


def test_continuous_session_voice_wait_exits_promptly_on_operator_stop(
    robo, tmp_path: Path, card_images
):
    """P0: Continuous idle wait with voice_stream must wake immediately on operator STOP."""
    toolkit = ArmToolkit(robo, workspace=tmp_path / "ws")
    steering = SteeringChannel()
    vs = VoiceDuplexStream(steering)

    reply1 = format_tool_call("finish", {"status": "success", "summary": "beat 1"})

    def transport(_url, _body, _timeout, _abort_ev):
        def _stop_soon():
            time.sleep(0.12)
            steering.push_safety_stop("operator_stop")

        threading.Thread(target=_stop_soon, daemon=True).start()
        return 200, iter([{"delta": reply1, "finish_reason": "stop", "usage": None}])

    t0 = time.perf_counter()
    try:
        gen = run_skydive_duplex_agent(
            "PROMPT",
            card_images,
            toolkit,
            model="PyRUA-Coder-1.0",
            base_url="http://local.test/v1",
            api_key=None,
            max_turns=6,
            budget_s=30.0,
            out_dir=tmp_path / "out",
            stream_transport=transport,
            steering_channel=steering,
            voice_stream=vs,
            duplex_config=DuplexConfig(
                enable_continuous_session=True,
                continuous_idle_wait_s=60.0,
                enable_async_step_io=False,
            ),
        )
    finally:
        vs.close()

    elapsed = time.perf_counter() - t0
    assert gen["status"] == "completed"
    assert elapsed < 2.0, f"continuous voice wait hung for {elapsed:.2f}s instead of stopping!"


def test_fastsys1_classify_exception_fails_safe_to_redirect(tmp_path: Path):
    """P1: FastSys1Client errors must fail-safe to INTERRUPT_REDIRECT, never silently drop STOP."""
    wav = _write_test_wav(tmp_path / "voice.wav")
    steering = SteeringChannel()

    def _boom(_p: str):
        raise ConnectionError("sys1 service unavailable")

    vs = VoiceDuplexStream(steering, sys1_client=FastSys1Client(classify_fn=_boom))
    try:
        ev = vs.submit_wav(wav)
        assert ev.preempted is True
        assert ev.intent == "INTERRUPT_REDIRECT"
        assert steering.has_pending() is True
    finally:
        vs.close()


def test_thinking_true_disables_assistant_prefill(robo, tmp_path: Path, card_images):
    """P1: thinking=True must never send continue_final_message prefill."""
    toolkit = ArmToolkit(robo, workspace=tmp_path / "ws")
    seen_bodies: list[dict[str, Any]] = []
    reply = "<think>done</think>\n" + format_tool_call("finish", {"status": "success", "summary": "ok"})

    def transport(_url, body, _timeout, _abort_ev):
        seen_bodies.append(copy.deepcopy(body))
        return 200, iter([{"delta": reply, "finish_reason": "stop", "usage": None}])

    gen = run_skydive_duplex_agent(
        "PROMPT",
        card_images,
        toolkit,
        model="PyRUA-Coder-1.0",
        base_url="http://local.test/v1",
        api_key=None,
        max_turns=4,
        budget_s=15.0,
        out_dir=tmp_path / "out",
        stream_transport=transport,
        thinking=True,
        duplex_config=DuplexConfig(enable_assistant_prefill=True, enable_async_step_io=False),
    )
    assert gen["status"] == "completed"
    assert "continue_final_message" not in seen_bodies[0]
    assert seen_bodies[0]["messages"][-1]["role"] == "user"


def test_late_fallback_asr_does_not_double_preempt_next_turn():
    """P1: Fallback/failed late ASR resolution must NOT re-enqueue a preemption into Turn k+1."""
    steering = SteeringChannel()
    steering.begin_pending_transcript()
    ev = steering.push_steering("[voice_redirect: transcribing...]", pending_transcript=True)
    # Turn k drains before ASR finishes
    drained = steering.drain()
    assert len(drained) == 1
    # Late ASR fails and resolves with is_fallback=True
    steering.resolve_pending_transcript(
        "[bilingual voice redirect received]", replace_event=ev, is_fallback=True
    )
    assert steering.has_pending() is False
    assert steering.wait_pending_transcript(timeout_s=0.05) is True


def test_preserved_completed_prefix_excludes_unexecuted_failed_chunk(
    robo, tmp_path: Path, card_images
):
    """P1: preempted_mid_cell.executed_code must contain only executed chunks, not failed_chunk."""
    toolkit = ArmToolkit(robo, workspace=tmp_path / "ws")
    # Table-piercing z=0.20 is refused by T1 safety probe BEFORE execution -> failed_chunk only!
    reply1 = format_tool_call(
        "python",
        {"code": "ran_ok = True\nrobo.move_to([0.1, 0.0, 0.20])\nnever_ran = True\n"},
    )
    reply2 = format_tool_call("finish", {"status": "success", "summary": "recovered"})
    seen_bodies: list[dict[str, Any]] = []

    def transport(_url, body, _timeout, _abort_ev):
        seen_bodies.append(copy.deepcopy(body))
        txt = reply1 if len(seen_bodies) == 1 else reply2
        return 200, iter([{"delta": txt, "finish_reason": "stop", "usage": None}])

    gen = run_skydive_duplex_agent(
        "PROMPT",
        card_images,
        toolkit,
        model="PyRUA-Coder-1.0",
        base_url="http://local.test/v1",
        api_key=None,
        max_turns=6,
        budget_s=15.0,
        out_dir=tmp_path / "out",
        stream_transport=transport,
        thinking=False,
        duplex_config=DuplexConfig(
            enable_streaming_exec=True,
            preserve_completed_prefix_on_preempt=True,
            enable_async_step_io=False,
        ),
    )
    import json

    assert gen["status"] == "completed"
    raw_content = seen_bodies[1]["messages"][-1]["content"]
    obs_text = (
        "\n".join(p.get("text", "") for p in raw_content if isinstance(p, dict) and p.get("type") == "text")
        if isinstance(raw_content, list)
        else str(raw_content)
    )
    assert "preempted_mid_cell" in obs_text
    # Extract the JSON object inside <tool_response>
    start = obs_text.find("{")
    end = obs_text.rfind("}") + 1
    payload = json.loads(obs_text[start:end])
    assert "ran_ok = True" in payload["preempted_mid_cell"]["executed_code"]
    assert "0.20" not in payload["preempted_mid_cell"]["executed_code"]


def test_single_arm_selects_one_cell_header_despite_camera_doc_mentions(
    robo, tmp_path: Path, card_images
):
    """Single-arm robot (len(ARMS)==1) MUST select ONE_CELL_STREAMING_HEADER even when the
    shared prompt text mentions both cam_left_wrist and cam_right_wrist."""
    from pyrualean.skydive.streaming_prompts import DUAL_ARM_STREAMING_HEADER

    robo.ARMS = ("right",)
    toolkit = ArmToolkit(robo, workspace=tmp_path)
    seen_bodies: list[dict[str, Any]] = []

    def transport(_url, body, _timeout, _abort_ev):
        seen_bodies.append(copy.deepcopy(body))
        txt = format_tool_call("finish", {"status": "success", "summary": "done"})
        return 200, iter([{"delta": txt, "finish_reason": "stop", "usage": None}])

    shared_prompt = (
        "Use `robo.show('cam_left_wrist')` or `robo.show('cam_right_wrist')` to inspect cameras."
    )
    gen = run_skydive_duplex_agent(
        shared_prompt,
        card_images,
        toolkit,
        model="PyRUA-Coder-1.0",
        base_url="http://local.test/v1",
        api_key=None,
        max_turns=4,
        budget_s=15.0,
        out_dir=tmp_path / "single_arm",
        stream_transport=transport,
        thinking=False,
        duplex_config=DuplexConfig(enable_1cell_streaming=True, enable_async_step_io=False),
    )
    assert gen["status"] == "completed"
    first_user = str(seen_bodies[0]["messages"][0]["content"])
    assert ONE_CELL_STREAMING_HEADER.strip()[:40] in first_user
    assert DUAL_ARM_STREAMING_HEADER.strip()[:40] not in first_user


def test_finish_visual_verify_gate_intercepts_unobserved_motion_once(
    robo, tmp_path: Path, card_images
):
    """enable_finish_visual_verify=True intercepts finish(status='success') once when physical
    motion ran without a subsequent camera observation, and adds 0 turns when already observed."""
    toolkit = ArmToolkit(robo, workspace=tmp_path)
    step_counter = {"n": 0}
    orig_env_steps = robo._backend.env_steps
    robo._backend.env_steps = lambda: step_counter["n"]

    orig_move = robo.move_to

    def counted_move(*args, **kwargs):
        step_counter["n"] += 15
        return orig_move(*args, **kwargs)

    robo.move_to = counted_move

    # Case 1: Move without show -> finish intercepted once -> confirm finish
    seen_bodies: list[dict[str, Any]] = []
    replies = [
        format_tool_call("python", {"code": "robo.move_to([0.1, 0.2, 0.85], arm='right')"}),
        format_tool_call("finish", {"status": "success", "summary": "done"}),
        format_tool_call("finish", {"status": "success", "summary": "verified done"}),
    ]

    def transport(_url, body, _timeout, _abort_ev):
        seen_bodies.append(copy.deepcopy(body))
        txt = replies[min(len(seen_bodies) - 1, len(replies) - 1)]
        return 200, iter([{"delta": txt, "finish_reason": "stop", "usage": None}])

    gen = run_skydive_duplex_agent(
        "Put the black bowl on the plate.",
        card_images,
        toolkit,
        model="PyRUA-Coder-1.0",
        base_url="http://local.test/v1",
        api_key=None,
        max_turns=6,
        budget_s=60.0,
        out_dir=tmp_path / "verify_unobs",
        stream_transport=transport,
        thinking=False,
        duplex_config=DuplexConfig(
            enable_streaming_exec=True,
            enable_finish_visual_verify=True,
            enable_async_step_io=False,
        ),
    )
    assert gen["status"] == "completed"
    assert len(seen_bodies) == 3
    assert gen["skydive"]["finish_verify_triggers"] == 1
    assert "finish_verification_required" in str(seen_bodies[2]["messages"][-1]["content"])

    # Case 2: Move WITH trailing robo.show('cam_head') -> finish accepted immediately (0 extra turns)
    toolkit2 = ArmToolkit(robo, workspace=tmp_path)
    seen2: list[dict[str, Any]] = []
    replies2 = [
        format_tool_call(
            "python",
            {"code": "robo.move_to([0.1, 0.2, 0.85], arm='right')\nrobo.show('cam_head')"},
        ),
        format_tool_call("finish", {"status": "success", "summary": "already checked"}),
    ]

    def transport2(_url, body, _timeout, _abort_ev):
        seen2.append(copy.deepcopy(body))
        txt = replies2[min(len(seen2) - 1, len(replies2) - 1)]
        return 200, iter([{"delta": txt, "finish_reason": "stop", "usage": None}])

    gen2 = run_skydive_duplex_agent(
        "Put the black bowl on the plate.",
        card_images,
        toolkit2,
        model="PyRUA-Coder-1.0",
        base_url="http://local.test/v1",
        api_key=None,
        max_turns=6,
        budget_s=60.0,
        out_dir=tmp_path / "verify_obs",
        stream_transport=transport2,
        thinking=False,
        duplex_config=DuplexConfig(
            enable_streaming_exec=True,
            enable_finish_visual_verify=True,
            enable_async_step_io=False,
        ),
    )
    robo._backend.env_steps = orig_env_steps
    assert gen2["status"] == "completed"
    assert len(seen2) == 2
    assert gen2["skydive"]["finish_verify_triggers"] == 0


def test_human_hand_safety_monitor_and_watcher_trigger_and_clear():
    """Visual RGB-D HumanHandSafetyMonitor ignores static warm tables, triggers E-STOP on an
    entering skin-toned hand/arm, and auto-clears ReleaseGate when the hand leaves."""
    from pyrualean.skydive.safety import HumanHandSafetyMonitor, VisualSafetyWatcher

    # Static warm beige/wood table background — MUST NOT trigger!
    base_rgb = np.full((120, 160, 3), [196, 160, 125], dtype=np.uint8)
    base_depth = np.full((120, 160), 1.0, dtype=np.float32)

    mon = HumanHandSafetyMonitor(min_skin_ratio=0.01, confirm_frames=2, clear_frames=2)
    mon.reset_baseline(base_rgb, base_depth)

    # Identical frame + grey robot link entering -> MUST NOT trigger
    robot_rgb = base_rgb.copy()
    robot_rgb[10:60, 10:40] = [210, 212, 215]  # white/grey Franka arm
    robot_depth = base_depth.copy()
    robot_depth[10:60, 10:40] = 0.65
    for _ in range(4):
        r0 = mon.observe(robot_rgb, robot_depth)
        assert not r0.triggered and not mon.active

    # Human forearm + hand enters closer to camera (depth 0.55m, skin tone)
    hand_rgb = robot_rgb.copy()
    hand_rgb[40:95, 70:140] = [222, 168, 134]
    hand_depth = robot_depth.copy()
    hand_depth[40:95, 70:140] = 0.55

    r1 = mon.observe(hand_rgb, hand_depth)
    assert r1.detected and not r1.triggered  # frame 1 of 2
    r2 = mon.observe(hand_rgb, hand_depth)
    assert r2.triggered and mon.active and r2.min_depth_m is not None

    # Hand withdraws -> clears after clear_frames=2
    c1 = mon.observe(robot_rgb, robot_depth)
    assert not c1.cleared and mon.active
    c2 = mon.observe(robot_rgb, robot_depth)
    assert c2.cleared and not mon.active

    # Test background VisualSafetyWatcher (real-robot path)
    gate = ReleaseGate()
    steer = SteeringChannel(gate=gate)
    mon2 = HumanHandSafetyMonitor(min_skin_ratio=0.01, confirm_frames=2, clear_frames=2)
    mon2.reset_baseline(base_rgb, base_depth)
    state = {"rgb": robot_rgb, "depth": robot_depth}
    watcher = VisualSafetyWatcher(
        frame_provider=lambda: (state["rgb"], state["depth"], None),
        monitor=mon2,
        gate=gate,
        steering=steer,
        poll_hz=50.0,
    )
    watcher.start()
    try:
        time.sleep(0.08)
        assert not gate.hazard_active
        state["rgb"], state["depth"] = hand_rgb, hand_depth
        deadline = time.perf_counter() + 1.0
        while not gate.hazard_active and time.perf_counter() < deadline:
            time.sleep(0.02)
        assert gate.hazard_active
        evs = steer.drain()
        assert any(e.kind == "safety_stop" for e in evs)
        # Withdraw hand -> gate auto-clears
        state["rgb"], state["depth"] = robot_rgb, robot_depth
        assert gate.wait_until_clear(timeout_s=1.0)
        assert not gate.hazard_active
    finally:
        watcher.stop()




