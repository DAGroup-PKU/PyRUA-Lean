"""Comprehensive unit and integration tests for the Skydive full-duplex harness."""

from __future__ import annotations

import copy
import json
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from pyrualean.arms import ArmToolkit
from pyrualean.qwen_layout import format_tool_call
from pyrualean.skydive.config import DuplexConfig
from pyrualean.skydive.duplex_runtime import run_skydive_duplex_agent
from pyrualean.skydive.frame_diff import FrameDiffGate, VisualTargetTracker
from pyrualean.skydive.kv_window import HysteresisVisionWindow, count_images_in_messages
from pyrualean.skydive.perception import CachedSam3Client
from pyrualean.skydive.reflex import (
    DuplexController,
    PreemptionEvent,
    ReflexConfig,
    SlipMonitor,
    StallMonitor,
    SteeringChannel,
    TurnPreempted,
)
from pyrualean.skydive.safety import ReleaseGate, SafetyStack
from pyrualean.skydive.stream_parser import (
    IncrementalPythonSplitter,
    PrefetchHint,
    StatementChunk,
    StreamingToolCallParser,
    ToolCallEvent,
)


# ---------------------------------------------------------------------------
# 1. IncrementalPythonSplitter & StreamingToolCallParser
# ---------------------------------------------------------------------------


def test_splitter_flat_statements_with_rcr_comments_and_prefetch():
    code = (
        "# Locate bowl and plate\n"
        "bowl = robo.locate('black bowl')\n"
        "plate = robo.locate(\"white plate\", camera='cam_left_wrist')\n"
        "robo.move_to([0.1, 0.2, 0.9])\n"
        "print('done')\n"
    )
    sp = IncrementalPythonSplitter()
    events = []
    # Feed 5 chars at a time to stress chunk boundaries
    for i in range(0, len(code), 5):
        events.extend(sp.feed(code[i : i + 5]))
    events.extend(sp.finish())

    stmts = [e for e in events if isinstance(e, StatementChunk)]
    hints = [e for e in events if isinstance(e, PrefetchHint)]
    assert len(stmts) == 4
    assert "robo.locate('black bowl')" in stmts[0].code
    assert "robo.locate(\"white plate\"" in stmts[1].code
    assert "robo.move_to" in stmts[2].code
    assert "print('done')" in stmts[3].code
    assert [(h.text_prompt, h.camera) for h in hints] == [
        ("black bowl", "cam_head"),
        ("white plate", "cam_left_wrist"),
    ]
    # Verify prefetch hint fired BEFORE the statement chunk finished!
    first_hint_pos = next(i for i, e in enumerate(events) if isinstance(e, PrefetchHint))
    first_stmt_pos = next(i for i, e in enumerate(events) if isinstance(e, StatementChunk))
    assert first_hint_pos < first_stmt_pos


def test_splitter_compound_blocks_and_multiline_constructs():
    code = (
        "def pick(pos):\n"
        "    x, y, z = pos\n"
        "    return (x, y, z + 0.05)\n"
        "if True:\n"
        "    a = 1\n"
        "elif False:\n"
        "    a = 2\n"
        "else:\n"
        "    a = 3\n"
        "try:\n"
        "    b = a + 1\n"
        "except ValueError:\n"
        "    b = 0\n"
        "finally:\n"
        "    c = b * 2\n"
        "msg = '''line1\n"
        "line2\n"
        "line3'''\n"
        "vals = [\n"
        "    1,\n"
        "    2,\n"
        "    c,\n"
        "]\n"
        "sum(vals)\n"
    )
    sp = IncrementalPythonSplitter()
    stmts: list[StatementChunk] = []
    for i in range(0, len(code), 7):
        stmts.extend(e for e in sp.feed(code[i : i + 7]) if isinstance(e, StatementChunk))
    stmts.extend(sp.finish())
    assert len(stmts) == 6
    # Execute sequentially and verify exact equivalence with running whole code at once
    ns_stream: dict[str, Any] = {}
    for s in stmts:
        exec(compile(s.code, "<stream>", "exec"), ns_stream)  # noqa: S102
    ns_whole: dict[str, Any] = {}
    exec(compile(code, "<whole>", "exec"), ns_whole)  # noqa: S102
    for key in ("a", "b", "c", "msg", "vals"):
        assert ns_stream[key] == ns_whole[key]
    assert ns_stream["pick"]((1, 2, 3)) == (1, 2, 3.05)


def test_streaming_xml_parser_split_tags_and_finish():
    xml = (
        "Moving now.\n"
        + format_tool_call("python", {"code": "x = 1\ny = x + 2\nprint(y)"})
        + "\n"
        + format_tool_call("finish", {"status": "success", "summary": "all done"})
    )
    parser = StreamingToolCallParser(thinking=False)
    events = []
    # 3-char micro-chunks split every tag boundary
    for i in range(0, len(xml), 3):
        events.extend(parser.feed(xml[i : i + 3]))
    events.extend(parser.finalize())

    stmts = [e for e in events if isinstance(e, StatementChunk)]
    calls = [e for e in events if isinstance(e, ToolCallEvent)]
    assert len(stmts) == 3
    assert [c.name for c in calls] == ["python", "finish"]
    assert calls[0].streamed is True
    assert calls[1].streamed is False
    assert calls[1].arguments == {"status": "success", "summary": "all done"}


def test_streaming_xml_parser_unclosed_think_blocks_execution():
    xml = "still thinking\n" + format_tool_call("python", {"code": "print('must not run')"})
    parser = StreamingToolCallParser(thinking=True)
    events = parser.feed(xml) + parser.finalize()
    assert events == []
    assert parser.think_closed is False


def test_partial_closed_raw_text_truncates_unexecuted_lines():
    xml = format_tool_call("python", {"code": "a = 1\nb = 2\nc = 3"})
    parser = StreamingToolCallParser(thinking=False)
    # Stop midway through python code
    cut = xml.index("b = 2")
    parser.feed(xml[:cut])
    closed = parser.partial_closed_raw_text("a = 1\n")
    assert "a = 1" in closed
    assert "b = 2" not in closed
    assert closed.endswith("</parameter>\n</function>\n</tool_call>")


def test_truncated_cell_never_runs_its_unfinished_tail():
    xml = format_tool_call("python", {"code": "a = 1\nfor i in range(3):\n    b = i\n    c = i"})
    parser = StreamingToolCallParser(thinking=False)
    events = parser.feed(xml[: xml.index("    c = i")]) + parser.finalize()
    assert [e.code for e in events if isinstance(e, StatementChunk)] == ["a = 1\n"]
    assert parser.truncated is True
    closed = parser.committed_text(0, "a = 1\n")
    assert "for i" not in closed and closed.endswith("a = 1\n</parameter>\n</function>\n</tool_call>")


def test_a_think_block_after_the_reasoning_never_runs():
    xml = (
        "<think>\n" + format_tool_call("python", {"code": "z = 9"}) + "\n</think>\n"
        + format_tool_call("python", {"code": "a = 1"})
    )
    parser = StreamingToolCallParser(thinking=False)
    events = parser.feed(xml) + parser.finalize()
    assert [e.code for e in events if isinstance(e, StatementChunk)] == ["a = 1\n"]


def test_committed_text_closes_the_call_that_ran_not_the_one_being_decoded():
    first = format_tool_call("python", {"code": "a = 1\nb = 2\nc = 3"})
    xml = first + "\n" + format_tool_call("python", {"code": "d = 4\ne = 5"})
    parser = StreamingToolCallParser(thinking=False)
    parser.feed(xml[: xml.index("e = 5")])
    closed = parser.committed_text(0, "a = 1\n")
    assert closed.count("<tool_call>") == 1 and "b = 2" not in closed and "d = 4" not in closed
    # no cell open: the reply is cut where the first call that did not run begins
    assert parser.committed_text(None, "", done_calls=1) == first + "\n"


# ---------------------------------------------------------------------------
# 2. FrameDiffGate & VisualTargetTracker
# ---------------------------------------------------------------------------


def test_frame_diff_gate_unchanged_baseline_accumulates_slow_drift():
    gate = FrameDiffGate(pixel_threshold=8.0, change_pct_threshold=0.05)
    f0 = np.full((240, 320, 3), 100, dtype=np.uint8)
    r0 = gate.update("cam_head", f0)
    assert r0.changed is True
    # Tiny step (+4) below pixel threshold: baseline stays at 100!
    f1 = np.full((240, 320, 3), 104, dtype=np.uint8)
    r1 = gate.update("cam_head", f1)
    assert r1.changed is False
    # Another +5 -> total +9 from unchanged baseline 100 -> NOW crosses threshold!
    f2 = np.full((240, 320, 3), 109, dtype=np.uint8)
    r2 = gate.update("cam_head", f2)
    assert r2.changed is True and r2.diff_pct > 0.9


def test_visual_target_tracker_static_smooth_drift_and_large_jump():
    h, w = 240, 320
    # Camera looking straight down from (0, 0, 1.765) at table z=0.765 -> depth = 1.0 m
    fx = fy = 320.0
    cx, cy = 160.0, 120.0
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
    # Camera looks along -z in camera frame = -z in world frame: identity rotation, t=(0, 0, 1.765)
    E = np.eye(4, dtype=np.float64)
    E[:3, 3] = [0.0, 0.0, 1.765]

    def make_scene(obj_col: int, obj_row: int):
        rgb = np.full((h, w, 3), 210, dtype=np.uint8)
        depth = np.full((h, w), 1.0, dtype=np.float64)  # table at z=0.765
        r0, r1 = obj_row - 12, obj_row + 12
        c0, c1 = obj_col - 12, obj_col + 12
        rgb[r0:r1, c0:c1] = [200, 30, 30]  # red object
        depth[r0:r1, c0:c1] = 0.94  # object top at z=0.825 (6 cm tall)
        mask = np.zeros((h, w), dtype=bool)
        mask[r0:r1, c0:c1] = True
        return rgb, depth, mask

    rgb0, depth0, mask0 = make_scene(160, 120)
    tracker = VisualTargetTracker(smooth_min_m=0.015, jump_threshold_m=0.095)
    tracker.register(
        prompt="red cube",
        camera="cam_head",
        center_xyz=(0.0, 0.0, 0.795),
        top_z=0.825,
        centroid_rc=(120, 160),
        box_px=[148, 108, 172, 132],
        color_rgb=rgb0,
        mask=mask0,
        step=0,
    )
    anchor = tracker.match_target((0.0, 0.0, 0.85), current_step=2)
    assert anchor is not None

    # Static frame -> static
    u0 = tracker.track(anchor, rgb0, depth0, K, E)
    assert u0.status == "static" and u0.shift_m == 0.0

    # Smooth drift by +16 px in col -> dx = +16 / 320 * 0.94 ≈ +0.047 m
    rgb1, depth1, _ = make_scene(176, 120)
    u1 = tracker.track(anchor, rgb1, depth1, K, E)
    assert u1.status == "smooth_drift"
    assert 0.035 <= u1.delta_xyz[0] <= 0.058

    # Large jump by +45 px from origin -> dx ≈ +0.132 m >= 0.095 m
    rgb2, depth2, _ = make_scene(205, 120)
    u2 = tracker.track(anchor, rgb2, depth2, K, E)
    assert u2.status == "large_jump"
    assert u2.shift_m >= 0.095


# ---------------------------------------------------------------------------
# 3. SafetyStack, ReleaseGate, Reflexes, KV Window, SAM3 Cache
# ---------------------------------------------------------------------------


def test_safety_stack_t1_and_t2_and_gate():
    gate = ReleaseGate()
    stack = SafetyStack(gate=gate, table_z=0.765, no_change_limit=2, repeat_code_limit=2)

    assert stack.t1_probe("robo.move_to([0.1, 0.0, 0.80])").action == "allow"
    assert stack.t1_probe("robo.__globals__").action == "block"
    assert stack.t1_probe("robo.move_to([0.1, 0.0, 0.20])").action == "block"

    gate.raise_hazard("human hand in workspace")
    assert stack.t1_probe("robo.move_to([0.1, 0.0, 0.90])").action == "preempt"
    gate.clear_hazard()
    assert stack.t1_probe("robo.move_to([0.1, 0.0, 0.90])").action == "allow"

    # T2 detects repeated identical code + no-change turns
    assert stack.t2_observe_turn(
        code="robo.move_to([0.1, 0.0, 0.9])",
        frame_changed=False,
        had_exception=False,
        had_blocked=False,
        had_motion=True,
        base_temperature=0.6,
    ) is None
    hint = stack.t2_observe_turn(
        code="robo.move_to([0.1, 0.0, 0.9])",
        frame_changed=False,
        had_exception=False,
        had_blocked=False,
        had_motion=True,
        base_temperature=0.6,
    )
    assert hint is not None and "repeated" in hint and "unchanged" in hint
    assert stack.pop_temperature_override() == pytest.approx(0.75)


def test_slip_and_stall_monitors():
    ctrl = DuplexController(config=ReflexConfig(slip_confirm_steps=2, stall_confirm_steps=2))
    slip = SlipMonitor(ctrl, "right", start_opening=0.35, carrying=True)
    slip.update(0.34, (0.1, 0.0, 0.9))
    slip.update(0.002, (0.1, 0.0, 0.92))  # 1st drop observation
    with pytest.raises(TurnPreempted) as exc_info:
        slip.update(0.001, (0.1, 0.0, 0.93))  # 2nd -> confirmed slip!
    assert exc_info.value.event.kind == "grasp_slip"

    stall = StallMonitor(ctrl, "right")
    assert stall.check((0.1, 0.0, 0.8), (0.15, 0.0, 0.8)) is False
    assert stall.check((0.1005, 0.0, 0.8), (0.16, 0.0, 0.8)) is False
    assert stall.check((0.1008, 0.0, 0.8), (0.17, 0.0, 0.8)) is True


def test_hysteresis_vision_window_preserves_turn0_and_compacts_at_hi():
    win = HysteresisVisionWindow(enabled=True, hi_images=6, lo_images=2)
    img_part = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}}
    msgs: list[dict[str, Any]] = [
        {"role": "user", "content": [{"type": "text", "text": "PROMPT"}, copy.deepcopy(img_part), copy.deepcopy(img_part)]}
    ]
    # Add 4 more turns with 1 image each -> total 6 images (at threshold, no compact yet)
    for i in range(4):
        msgs.append({"role": "assistant", "content": f"cell {i}"})
        msgs.append({"role": "user", "content": [{"type": "text", "text": f"out {i}"}, copy.deepcopy(img_part)]})
    msgs2, compacted = win.maybe_compact(msgs)
    assert compacted is False and count_images_in_messages(msgs2) == 6

    # One more image -> 7 > hi_images(6) -> compacts keeping Turn 0 (2) + last lo_images (2) = 4!
    msgs.append({"role": "assistant", "content": "cell 4"})
    msgs.append({"role": "user", "content": [{"type": "text", "text": "out 4"}, copy.deepcopy(img_part)]})
    msgs3, compacted = win.maybe_compact(msgs)
    assert compacted is True
    assert count_images_in_messages(msgs3) == 4
    # Turn 0 is strictly untouched (identical object) -> RadixAttention prefix preserved!
    assert msgs3[0] is msgs[0]
    assert "[earlier observation image omitted]" in str(msgs3[2]["content"])


def test_cached_sam3_client_cache_and_prefetch_dedup():
    class FakeSam3:
        def __init__(self) -> None:
            self.calls = 0

        def segment(self, image, *, text_prompt=None, point=None, min_score=0.2):
            self.calls += 1
            time.sleep(0.05)
            return {"found": True, "prompt": text_prompt, "call": self.calls}

    fake = FakeSam3()
    cached = CachedSam3Client(fake, max_cache=16, enable_cache=True)
    try:
        img = np.zeros((64, 64, 3), dtype=np.uint8)
        assert cached.prefetch(img, text_prompt="red mug") is True
        # Live call immediately joins the in-flight prefetch -> only 1 backend call total!
        res1 = cached.segment(img, text_prompt="red mug")
        res2 = cached.segment(img, text_prompt="red mug")
        assert res1["prompt"] == "red mug" and res2 is res1
        assert fake.calls == 1
        assert cached.stats()["prefetch_hits"] >= 1
    finally:
        cached.close()


# ---------------------------------------------------------------------------
# 4. End-to-End Streaming Overlap & Steering Preemption Tests
# ---------------------------------------------------------------------------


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


def test_duplex_runtime_overlaps_decode_and_execution(robo, tmp_path, card_images):
    """Verify statement 1 starts executing BEFORE the SSE token stream finishes!"""
    toolkit = ArmToolkit(robo, workspace=tmp_path / "ws")

    reply1 = format_tool_call(
        "python",
        {
            "code": (
                "x = robo.state()\n"
                "time.sleep(0.15)\n"
                "y = 42\n"
                "y\n"
            )
        },
    )
    reply2 = format_tool_call("finish", {"status": "success", "summary": "done"})
    replies = [reply1, reply2]

    def slow_stream_transport(url, body, timeout_s, abort_event):
        text = replies.pop(0)

        def _gen():
            # Stream 8 chars every 15ms so full decode takes ~0.25s
            for i in range(0, len(text), 8):
                if abort_event.is_set():
                    return
                time.sleep(0.015)
                yield {"delta": text[i : i + 8], "finish_reason": None, "usage": None}
            yield {
                "delta": "",
                "finish_reason": "stop",
                "usage": {
                    "prompt_tokens": 500,
                    "completion_tokens": 40,
                    "prompt_tokens_details": {"cached_tokens": 400},
                },
            }

        return 200, _gen()

    gen = run_skydive_duplex_agent(
        "PROMPT",
        card_images,
        toolkit,
        model="PyRUA-Coder-1.0",
        base_url="http://local.test/v1",
        api_key=None,
        max_turns=10,
        budget_s=60.0,
        out_dir=tmp_path / "out",
        stream_transport=slow_stream_transport,
        thinking=False,
        duplex_config=DuplexConfig(enable_streaming_exec=True, enable_async_step_io=False),
    )

    assert gen["status"] == "completed"
    assert toolkit.finish == {"status": "success", "summary": "done"}
    sk = gen["skydive"]
    # Turn 1 MUST show first_action_s < stream_done_s and positive overlap_saved_s!
    t1 = sk["per_turn"][0]
    assert t1["first_action_s"] < t1["stream_done_s"]
    assert t1["overlap_saved_s"] > 0.05
    # Verify trailing expression value `42` was echoed identically to release harness!
    msgs = json.loads((tmp_path / "out" / "messages.json").read_text())
    assert '"value": "42"' in msgs[2]["content"][0]["text"]


def test_duplex_runtime_preempts_mid_stream_and_delivers_steering(robo, tmp_path, card_images):
    """Verify live user steering mid-execution aborts SSE stream, skips trailing statements,
    and cleanly injects the redirect on the next turn."""
    toolkit = ArmToolkit(robo, workspace=tmp_path / "ws")
    steering = SteeringChannel()
    ctrl = DuplexController(steering=steering)

    # Reply 1 runs stmt 1 (which signals steering!), then sleeps while stmt 3 is still streaming
    stmt1_started = threading.Event()
    toolkit._globals["_signal_stmt1"] = stmt1_started.set
    reply1 = format_tool_call(
        "python",
        {
            "code": (
                "ran_stmt_1 = True\n"
                "_signal_stmt1()\n"
                "time.sleep(0.25)\n"
                "ran_stmt_3_must_not_happen = True\n"
            )
        },
    )
    reply2 = format_tool_call(
        "python",
        {"code": "redirect_seen = True\nprint('pivoted!')\n"},
    )
    reply3 = format_tool_call("finish", {"status": "success", "summary": "pivoted"})
    replies = [reply1, reply2, reply3]
    seen_bodies: list[dict[str, Any]] = []
    stream1_aborted = threading.Event()

    def stream_transport(url, body, timeout_s, abort_event):
        seen_bodies.append(copy.deepcopy(body))
        idx = len(seen_bodies) - 1
        text = replies[idx]

        def _gen():
            for i in range(0, len(text), 6):
                if abort_event.is_set():
                    if idx == 0:
                        stream1_aborted.set()
                    return
                if idx == 0:
                    time.sleep(0.015)
                yield {"delta": text[i : i + 6], "finish_reason": None, "usage": None}
            yield {
                "delta": "",
                "finish_reason": "stop",
                "usage": {"prompt_tokens": 300, "completion_tokens": 20},
            }

        return 200, _gen()

    # Fire live steering right after stmt 1 runs (while stmt 2 sleeps & stmt 3 is still streaming!)
    def fire_steer():
        stmt1_started.wait(timeout=5.0)
        time.sleep(0.03)
        steering.push_steering("WAIT! Grab the blue bowl instead!")

    threading.Thread(target=fire_steer, daemon=True).start()

    gen = run_skydive_duplex_agent(
        "PROMPT",
        card_images,
        toolkit,
        model="PyRUA-Coder-1.0",
        base_url="http://local.test/v1",
        api_key=None,
        max_turns=10,
        budget_s=60.0,
        out_dir=tmp_path / "out",
        stream_transport=stream_transport,
        thinking=False,
        steering_channel=steering,
        controller=ctrl,
        duplex_config=DuplexConfig(enable_streaming_exec=True, enable_async_step_io=False),
    )

    assert gen["status"] == "completed"
    assert toolkit._globals.get("ran_stmt_1") is True
    assert "ran_stmt_3_must_not_happen" not in toolkit._globals
    assert toolkit._globals.get("redirect_seen") is True
    # Turn 2's prompt MUST carry the steering redirect and must NOT claim stmt 3 ran!
    turn2_msgs = seen_bodies[1]["messages"]
    assert "ran_stmt_3_must_not_happen" not in turn2_msgs[1]["content"]
    obs_text = str(turn2_msgs[2]["content"])
    assert "WAIT! Grab the blue bowl instead!" in obs_text
    assert gen["skydive"]["streams_aborted"] >= 1


def test_duplex_runtime_preempts_mid_decode_before_first_stmt(robo, tmp_path, card_images):
    """Verify live user steering during slow LLM decode aborts BEFORE statement 1 even runs!"""
    toolkit = ArmToolkit(robo, workspace=tmp_path / "ws")
    steering = SteeringChannel()
    ctrl = DuplexController(steering=steering)

    reply1 = format_tool_call("python", {"code": "never_ran = True\n"})
    reply2 = format_tool_call("finish", {"status": "success", "summary": "fast abort"})
    replies = [reply1, reply2]
    seen_bodies: list[dict[str, Any]] = []

    def stream_transport(url, body, timeout_s, abort_event):
        seen_bodies.append(copy.deepcopy(body))
        idx = len(seen_bodies) - 1
        text = replies[idx]

        def _gen():
            for i in range(0, len(text), 4):
                if abort_event.is_set():
                    return
                if idx == 0:
                    time.sleep(0.025)
                yield {"delta": text[i : i + 4], "finish_reason": None, "usage": None}
            yield {"delta": "", "finish_reason": "stop", "usage": {"prompt_tokens": 200, "completion_tokens": 10}}

        return 200, _gen()

    def fire_early():
        time.sleep(0.06)
        steering.push_steering("STOP! Pivot immediately!")

    threading.Thread(target=fire_early, daemon=True).start()

    gen = run_skydive_duplex_agent(
        "PROMPT",
        card_images,
        toolkit,
        model="PyRUA-Coder-1.0",
        base_url="http://local.test/v1",
        api_key=None,
        max_turns=10,
        budget_s=60.0,
        out_dir=tmp_path / "out",
        stream_transport=stream_transport,
        thinking=False,
        steering_channel=steering,
        controller=ctrl,
        duplex_config=DuplexConfig(enable_streaming_exec=True, enable_async_step_io=False),
    )

    assert gen["status"] == "completed"
    assert "never_ran" not in toolkit._globals
    assert gen["skydive"]["streams_aborted"] >= 1
    assert "STOP! Pivot immediately!" in str(seen_bodies[1]["messages"][-1]["content"])


def test_bridge_step_chunk_protocol():
    """Verify Bridge.step_chunk transmits native action batches to deploy.py."""
    from pyrualean.hosts.xpolicylab_bridge import Bridge

    b = Bridge()
    received_actions = []

    def fake_deploy_loop():
        b.update_obs({"step": 0})
        acts1 = b.get_action()
        received_actions.append(acts1)
        b.update_obs({"step": 1})
        acts2 = b.get_action()
        received_actions.append(acts2)
        b.update_obs({"step": 2})
        acts3 = b.get_action()
        received_actions.append(acts3)

    t = threading.Thread(target=fake_deploy_loop, daemon=True)
    t.start()
    obs0 = b.first_obs(timeout_s=2.0)
    assert obs0["step"] == 0
    obs1 = b.step_chunk([{"a": 1}, {"a": 2}, {"a": 3}], timeout_s=2.0)
    assert obs1["step"] == 1
    obs2 = b.step({"a": 4}, timeout_s=2.0)
    assert obs2["step"] == 2
    b.finish()
    t.join(timeout=2.0)
    assert received_actions == [[{"a": 1}, {"a": 2}, {"a": 3}], [{"a": 4}], []]


# ---------------------------------------------------------------------------
# 5. Regression Tests for v2-v4 Hardening Fixes
# ---------------------------------------------------------------------------


def test_visual_tracker_textured_monocular_and_robot_occlusion():
    """Verify textured glossy NCC matching, depthless monocular plane raycast, and occlusion guard."""
    h, w = 240, 320
    K = np.array([[320.0, 0.0, 160.0], [0.0, 320.0, 120.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    E = np.eye(4, dtype=np.float64)
    E[:3, 3] = [0.0, 0.0, 1.765]

    # Textured bowl with specular highlight + dark interior (spatial std >> 12 -> TM_CCOEFF_NORMED)
    yy, xx = np.mgrid[0:28, 0:28]
    r2 = (yy - 14) ** 2 + (xx - 14) ** 2
    bowl_mask_local = r2 <= 12**2
    bowl_tex = np.zeros((28, 28, 3), dtype=np.uint8)
    bowl_tex[:, :, 0] = np.clip(40 + (xx * 7) % 160, 0, 255)
    bowl_tex[:, :, 1] = np.clip(30 + (yy * 6) % 150, 0, 255)
    bowl_tex[:, :, 2] = np.clip(50 + ((xx + yy) * 5) % 170, 0, 255)
    bowl_tex[8:12, 8:12] = [245, 245, 245]  # specular highlight

    def render(col: int, row: int):
        rgb = np.full((h, w, 3), 200, dtype=np.uint8)
        r0, c0 = row - 14, col - 14
        sub = rgb[r0 : r0 + 28, c0 : c0 + 28]
        sub[bowl_mask_local] = bowl_tex[bowl_mask_local]
        mask = np.zeros((h, w), dtype=bool)
        mask[r0 : r0 + 28, c0 : c0 + 28] = bowl_mask_local
        return rgb, mask

    rgb0, mask0 = render(160, 120)
    tracker = VisualTargetTracker(smooth_min_m=0.015, jump_threshold_m=0.10)
    tracker.register(
        prompt="glossy bowl",
        camera="cam_head",
        center_xyz=(0.0, 0.0, 0.795),
        top_z=0.825,
        centroid_rc=(120, 160),
        box_px=[146, 106, 174, 134],
        color_rgb=rgb0,
        mask=mask0,
        depth_m=None,  # monocular plane-intersection path!
        intrinsic=K,
        extrinsic=E,
        step=0,
    )
    anchor = tracker.match_target((0.0, 0.0, 0.85), current_step=3)
    assert anchor is not None and anchor.origin_mask_xy is not None

    # Smooth shift by +18 px in col with depth_m=None -> expected dx = 18/320 * (1.765 - 0.795) = 0.0546 m
    rgb1, _ = render(178, 120)
    u1 = tracker.track(anchor, rgb1, None, K, E)
    assert u1.status == "smooth_drift"
    assert abs(u1.delta_xyz[0] - 0.0546) < 0.004

    # Robot arm occluding the anchor box (without target moving elsewhere) MUST return "occluded"
    rgb2, _ = render(178, 120)
    rgb2[106:134, 164:192] = [40, 40, 40]  # arm covers current box
    rob_mask = np.zeros((h, w), dtype=bool)
    rob_mask[106:134, 164:192] = True
    u_occ = tracker.track(anchor, rgb2, None, K, E, robot_mask=rob_mask)
    assert u_occ.status == "occluded"

    # If the arm STILL covers the OLD box (178, 120) while the target slid 24 px left to an
    # UNOCCLUDED spot (154, 120) — e.g. pen holder moved aside under hovering carrying arm —
    # tracker MUST detect smooth_drift instead of blindly returning "occluded"!
    rgb3, _ = render(154, 120)
    rgb3[106:134, 164:192] = [210, 210, 210]  # white robot arm over old spot
    u_slide = tracker.track(anchor, rgb3, None, K, E, robot_mask=rob_mask)
    assert u_slide.status == "smooth_drift"
    assert abs(u_slide.delta_xyz[0] - (-6.0 / 320.0 * (1.765 - 0.795))) < 0.005

    # And moving > 10 cm left (120, 120 -> -34 px = -0.103 m step from 154) while arm covers (154, 120)
    rob_mask2 = np.zeros((h, w), dtype=bool)
    rob_mask2[106:134, 140:168] = True
    rgb4, _ = render(120, 120)
    rgb4[106:134, 140:168] = [210, 210, 210]
    u_slide2 = tracker.track(anchor, rgb4, None, K, E, robot_mask=rob_mask2)
    assert u_slide2.status == "large_jump"
    assert abs(u_slide2.delta_xyz[0] - (-40.0 / 320.0 * (1.765 - 0.795))) < 0.006

    # Regression for 20261216-181902-061f: once anchor.last_xyz is updated to the +12cm relocated spot,
    # a slight brightness/shadow ripple at that SAME spot MUST return "static" (never repeat "large_jump"!)
    rgb4_ripple = np.clip(rgb4.astype(np.int16) - 20, 0, 255).astype(np.uint8)
    u_still = tracker.track(anchor, rgb4_ripple, None, K, E)
    assert u_still.status == "static"


def test_slip_monitor_thin_rim_no_false_trigger_and_user_steer_clears_tracker():
    ctrl = DuplexController(config=ReflexConfig(slip_confirm_steps=2))
    slip = SlipMonitor(ctrl, "right", start_opening=0.025, carrying=True)
    # Thin bowl rim (~0.015 > HOLD_MIN_OPENING=0.01) must NOT false-trigger!
    for _ in range(10):
        slip.update(0.015, (0.0, 0.0, 0.90))
    # True empty-finger collapse (<= 0.0085) triggers on 2nd consecutive step
    slip.update(0.005, (0.0, 0.0, 0.91))
    with pytest.raises(TurnPreempted) as exc_info:
        slip.update(0.004, (0.0, 0.0, 0.92))
    assert exc_info.value.event.kind == "grasp_slip"

    # Register an anchor, then fire user_steer -> check_preempt MUST clear stale tracker anchors
    rgb = np.full((64, 64, 3), 180, dtype=np.uint8)
    rgb[20:40, 20:40] = [200, 30, 30]
    ctrl.tracker.register(
        prompt="old bowl",
        camera="cam_head",
        center_xyz=(0.0, 0.0, 0.8),
        top_z=0.84,
        centroid_rc=(30, 30),
        box_px=[20, 20, 40, 40],
        color_rgb=rgb,
        step=0,
    )
    assert ctrl.tracker.match_target((0.0, 0.0, 0.85), current_step=1) is not None
    ctrl.steering.drain()
    ctrl.steering.push_steering("Pivot to plate!")
    with pytest.raises(TurnPreempted):
        ctrl.check_preempt()
    assert ctrl.tracker.match_target((0.0, 0.0, 0.85), current_step=2) is None


def test_non_streaming_preempt_and_release_gate_wait_preserves_alternation(robo, tmp_path, card_images):
    """Verify non-streaming mode catches TurnPreempted, waits for ReleaseGate clearance,
    and preserves strict user/assistant role alternation on the next request."""
    toolkit = ArmToolkit(robo, workspace=tmp_path / "ws")
    gate = ReleaseGate()
    steering = SteeringChannel(gate=gate)
    ctrl = DuplexController(steering=steering)

    def _raise_hazard():
        steering.push_safety_stop("human hand in workspace")
        # Clear hazard after 150 ms in background -> runtime must wait until clear!
        threading.Timer(0.15, steering.clear_safety_stop).start()
        ctrl.check_preempt()

    toolkit._globals["_trigger_hazard"] = _raise_hazard
    replies = [
        format_tool_call("python", {"code": "_trigger_hazard()\nafter_hazard = True\n"}),
        format_tool_call("finish", {"status": "success", "summary": "resumed safely"}),
    ]
    seen_bodies: list[dict[str, Any]] = []

    def transport(url, body, timeout_s, abort_event):
        seen_bodies.append(copy.deepcopy(body))
        text = replies[len(seen_bodies) - 1]

        def _gen():
            yield {"delta": text, "finish_reason": "stop", "usage": {"prompt_tokens": 100, "completion_tokens": 15}}

        return 200, _gen()

    t0 = time.perf_counter()
    gen = run_skydive_duplex_agent(
        "PROMPT",
        card_images,
        toolkit,
        model="PyRUA-Coder-1.0",
        base_url="http://local.test/v1",
        api_key=None,
        max_turns=5,
        budget_s=30.0,
        out_dir=tmp_path / "out",
        stream_transport=transport,
        thinking=False,
        steering_channel=steering,
        release_gate=gate,
        controller=ctrl,
        duplex_config=DuplexConfig(enable_streaming_exec=False, enable_async_step_io=False),
    )
    elapsed = time.perf_counter() - t0
    assert gen["status"] == "completed"
    assert "after_hazard" not in toolkit._globals
    assert elapsed >= 0.14  # actually waited on ReleaseGate!
    assert gate.hazard_active is False
    # Strict user/assistant alternation (no two consecutive user messages!)
    roles = [m["role"] for m in seen_bodies[1]["messages"]]
    assert roles == ["user", "assistant", "user"]
    assert "safety_cleared" in str(seen_bodies[1]["messages"][-1]["content"])


def test_cached_sam3_peek_cached():
    class FakeSam3:
        def __init__(self) -> None:
            self.calls = 0

        def segment(self, image, *, text_prompt=None, point=None, min_score=0.2):
            self.calls += 1
            return {"found": True, "prompt": text_prompt}

    fake = FakeSam3()
    cached = CachedSam3Client(fake, max_cache=8, enable_cache=True)
    try:
        img = np.full((32, 32, 3), 77, dtype=np.uint8)
        assert cached.peek_cached(img, text_prompt="cup") is None
        res = cached.segment(img, text_prompt="cup")
        peeked = cached.peek_cached(img, text_prompt="cup")
        assert peeked is res
        assert fake.calls == 1
    finally:
        cached.close()


def test_effective_chunk_size_always_bounded_and_precision_tail_one():
    ctrl = DuplexController(config=ReflexConfig(transit_chunk_size=3, precision_tail_steps=2))
    for approaching in (False, True):
        for rem in range(1, 20):
            cn = ctrl.effective_chunk_size(rem, approaching_target=approaching)
            assert 1 <= cn <= rem
            if rem <= 2:
                assert cn == 1
    # Verify a 1-step or 3-step approach never overflows ways[idx + k]
    assert ctrl.effective_chunk_size(1, approaching_target=True) == 1
    assert ctrl.effective_chunk_size(2, approaching_target=True) == 1
    assert ctrl.effective_chunk_size(5, approaching_target=True) == 2
    assert ctrl.effective_chunk_size(5, approaching_target=False) == 3


def test_hysteresis_vision_window_no_thrashing_above_max_tokens():
    """Once prompt tokens exceed max_prompt_tokens with 3 pinned Turn-0 images,
    compaction MUST still preserve >=4-image append-only epochs (never thrash every turn!)."""
    win = HysteresisVisionWindow(enabled=True, hi_images=14, lo_images=4, max_prompt_tokens=36000)
    img_part = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}}
    # Turn 0 has 3 pinned images (just like RoboDojo: cam_head + left_wrist + right_wrist)
    msgs: list[dict[str, Any]] = [
        {"role": "user", "content": [{"type": "text", "text": "P"}, copy.deepcopy(img_part), copy.deepcopy(img_part), copy.deepcopy(img_part)]}
    ]
    compactions = 0
    for turn in range(12):
        msgs.append({"role": "assistant", "content": f"cell {turn}"})
        msgs.append({"role": "user", "content": [{"type": "text", "text": f"out {turn}"}, copy.deepcopy(img_part)]})
        msgs, did = win.maybe_compact(msgs, last_prompt_tokens=65000)
        if did:
            compactions += 1
    # 12 turns x 1 image/turn with lo=4 and hysteresis gap >=4 -> at most 2 compactions (NEVER 8+!)
    assert compactions == 2
    assert count_images_in_messages(msgs) == 3 + 4  # Turn-0 (3) + recent (4)


def test_quality_gated_visual_restoration() -> None:
    from pyrualean.skydive.frame_diff import estimate_image_noise_sigma, restore_degraded_rgb

    rng = np.random.default_rng(7)
    # Clean smooth gradient image -> sigma tiny, zero-copy pass-through
    y = np.linspace(60, 180, 120, dtype=np.uint8)[:, None]
    x = np.linspace(50, 190, 160, dtype=np.uint8)[None, :]
    clean = np.stack([np.broadcast_to(y, (120, 160)), np.broadcast_to(x, (120, 160)), np.full((120, 160), 120, dtype=np.uint8)], axis=-1)
    assert estimate_image_noise_sigma(clean) < 3.0
    out_clean, info_clean = restore_degraded_rgb(clean)
    assert info_clean["restored"] is False
    assert np.array_equal(out_clean, clean)

    # Heavy Gaussian noise (std=36 like LIBERO-MAX sensor_noise_onset) -> denoised!
    noisy = np.clip(clean.astype(np.float32) + rng.normal(0.0, 36.0, size=clean.shape), 0, 255).astype(np.uint8)
    assert estimate_image_noise_sigma(noisy) > 15.0
    out_den, info_den = restore_degraded_rgb(noisy)
    assert info_den["restored"] is True
    assert "denoise" in info_den["actions"]
    assert float(np.abs(out_den.astype(np.float32) - clean.astype(np.float32)).mean()) < float(
        np.abs(noisy.astype(np.float32) - clean.astype(np.float32)).mean()
    )

    # Extreme dark exposure -> gamma lifted!
    dark = np.clip(clean.astype(np.float32) * 0.15, 0, 255).astype(np.uint8)
    out_dark, info_dark = restore_degraded_rgb(dark)
    assert info_dark["restored"] is True
    assert "exposure" in info_dark["actions"]
    assert float(out_dark.mean()) > float(dark.mean()) + 30.0


def test_scene_change_monitor_excludes_robot_and_catches_world_change() -> None:
    from pyrualean.skydive.frame_diff import SceneChangeMonitor

    mon = SceneChangeMonitor(cooldown_steps=10)
    base = np.full((240, 320, 3), 110, dtype=np.uint8)
    rob_mask = np.zeros((240, 320), dtype=bool)
    rob_mask[80:160, 120:180] = True
    mon.reset_motion(base)

    # Robot moves inside robot mask -> NO trigger!
    moved_robot = base.copy()
    moved_robot[80:160, 120:180] = 240
    ev1 = mon.check(moved_robot, step=4, robot_mask=rob_mask)
    assert not ev1.triggered

    # Sudden large non-robot burst far from robot -> triggers world_object_change!
    inserted = moved_robot.copy()
    inserted[0:55, 0:95] = 200
    ev2 = mon.check(inserted, step=8, robot_mask=rob_mask)
    assert ev2.triggered
    assert ev2.kind == "world_object_change"

    # Cooldown prevents immediate re-trigger on next step
    shifted = np.clip(inserted.astype(np.int16) + 80, 0, 255).astype(np.uint8)
    ev3 = mon.check(shifted, step=12, robot_mask=rob_mask)
    assert not ev3.triggered

    # After cooldown expires: pure uniform illumination scaling preserves spatial NCC -> NO trigger!
    illum = np.clip(shifted.astype(np.float32) * 0.55, 0, 255).astype(np.uint8)
    ev_illum = mon.check(illum, step=24, robot_mask=rob_mask)
    assert not ev_illum.triggered

    # Structural global shift (like camera_shift or heavy noise) breaks spatial NCC -> triggers!
    rng = np.random.default_rng(11)
    noisy_cam = np.clip(illum.astype(np.float32) + rng.normal(0.0, 32.0, size=illum.shape), 0, 255).astype(np.uint8)
    ev4 = mon.check(noisy_cam, step=28, robot_mask=rob_mask)
    assert ev4.triggered
    assert ev4.kind == "global_visual_shift"


def test_xpolicylab_bridge_lazy_vision_state_only_and_ensure_vision() -> None:
    from pyrualean.hosts.xpolicylab_bridge import Bridge, BridgeEnv

    bridge = Bridge(poll_s=2.0)
    env = BridgeEnv(bridge)
    full_obs = {
        "state": {"left_arm_joint_state": [0.0] * 6, "right_arm_joint_state": [0.0] * 6},
        "vision": {"cam_head": {"color": np.zeros((4, 4, 3), dtype=np.uint8)}},
        "additional_info": {"pyrualean_lazy_vision": True},
    }
    seen_payloads: list[Any] = []
    replies = [
        {
            "state": {"left_arm_joint_state": [0.1] * 6, "right_arm_joint_state": [0.1] * 6},
            "vision": {},
            "additional_info": {"pyrualean_lazy_vision": True, "pyrualean_vision_skipped": True},
        },
        {
            "state": {"left_arm_joint_state": [0.1] * 6, "right_arm_joint_state": [0.1] * 6},
            "vision": {"cam_head": {"color": np.full((4, 4, 3), 77, dtype=np.uint8)}},
            "additional_info": {"pyrualean_lazy_vision": True, "pyrualean_vision_skipped": False},
        },
    ]

    def sim_worker() -> None:
        bridge.update_obs(full_obs)
        a0 = bridge.get_action()
        seen_payloads.append(a0)
        bridge.update_obs(replies[0])
        a1 = bridge.get_action()
        seen_payloads.append(a1)
        bridge.update_obs(replies[1])

    t = threading.Thread(target=sim_worker, daemon=True)
    t.start()
    bridge.get_obs()
    assert bridge._lazy_vision_supported is True
    assert bridge._vision_stale is False
    env.step_chunk([{"a": 1}, {"a": 2}], state_only=True)
    assert bridge._vision_stale is True
    obs = env.ensure_vision()
    bridge.finish()
    t.join(timeout=2.0)
    assert bridge._vision_stale is False
    assert int(obs["vision"]["cam_head"]["color"][0, 0, 0]) == 77
    assert seen_payloads[0] == [{"a": 1}, {"a": 2}, {"pyrualean": "state_only"}]
    assert seen_payloads[1] == [{"pyrualean": "capture_obs"}]


def test_visual_servo_v2_warm_sam3_reacquire_and_false_alarm_suppression() -> None:
    from pyrualean.skydive.frame_diff import VisualTargetTracker
    from pyrualean.skydive.reflex import DuplexController, TurnPreempted

    # Synthetic pinhole camera looking straight down from z=1.765 onto table z=0.765 (d=1.0 m)
    intr = np.array([[500.0, 0.0, 160.0], [0.0, 500.0, 120.0], [0.0, 0.0, 1.0]])
    extr = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, -1.0, 1.765], [0.0, 0.0, 0.0, 1.0]])
    # Actually camera looks down -z: cam (0,0,-1) -> world (0,0,-1) means R_zz = +1!
    extr = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.765], [0.0, 0.0, 0.0, 1.0]])

    rgb0 = np.full((240, 320, 3), 120, dtype=np.uint8)
    rgb0[100:136, 140:176] = [220, 40, 40]
    depth0 = np.full((240, 320), 1.00, dtype=np.float32)
    depth0[100:136, 140:176] = 0.94  # 6 cm tall object
    mask0 = np.zeros((240, 320), dtype=bool)
    mask0[100:136, 140:176] = True

    ctrl = DuplexController(tracker=VisualTargetTracker(smooth_min_m=0.018, jump_threshold_m=0.095))
    ctrl.register_locate(
        prompt="red cube",
        camera="cam_head",
        result={"found": True, "center_xyz": [0.0, 0.0, 0.825], "top_z": 0.84, "centroid_rc": [118, 158]},
        color_rgb=rgb0,
        mask=mask0,
        depth_m=depth0,
        intrinsic=intr,
        extrinsic=extr,
        step=0,
    )
    anchor = ctrl.tracker._anchors[-1]

    # Object vanished from box (moved +14 cm away, depth at old box drops to table 1.00 m!)
    rgb_gone = np.full((240, 320, 3), 120, dtype=np.uint8)
    depth_gone = np.full((240, 320), 1.00, dtype=np.float32)
    # Prime 1st miss -> "occluded"
    u1 = ctrl.check_visual_servo(anchor, rgb_gone, depth_gone, intr, extr)
    assert u1.status == "occluded"

    # Case A: 2nd miss -> Warm SAM3 verifies object is STILL static -> zero TurnPreempted!
    u_static = ctrl.check_visual_servo(
        anchor,
        rgb_gone,
        depth_gone,
        intr,
        extr,
        reacquire_fn=lambda p: {"found": True, "score": 0.91, "center_xyz": [0.002, -0.003, 0.825]},
    )
    assert u_static.status == "static"
    assert u_static.reacquired_via_sam3 is True

    # Case B: Re-prime 2 misses -> Warm SAM3 finds relocated object +14 cm away -> smooth_drift (0 LLM wait!)
    ctrl.check_visual_servo(anchor, rgb_gone, depth_gone, intr, extr)
    u_reacq = ctrl.check_visual_servo(
        anchor,
        rgb_gone,
        depth_gone,
        intr,
        extr,
        reacquire_fn=lambda p: {"found": True, "score": 0.88, "center_xyz": [0.14, 0.02, 0.825]},
    )
    assert u_reacq.status == "smooth_drift"
    assert u_reacq.reacquired_via_sam3 is True
    assert abs(u_reacq.delta_xyz[0] - 0.14) < 1e-4

    # Case C: Warm SAM3 fails -> falls back cleanly to TurnPreempted("target_moved")
    ctrl.check_visual_servo(anchor, rgb_gone, depth_gone, intr, extr)
    with pytest.raises(TurnPreempted) as exc_info:
        ctrl.check_visual_servo(
            anchor,
            rgb_gone,
            depth_gone,
            intr,
            extr,
            reacquire_fn=lambda p: {"found": False},
        )
    assert exc_info.value.event.kind == "target_moved"


def test_visual_servo_v2_velocity_lead_and_4dof_geometry() -> None:
    from pyrualean.skydive.frame_diff import VisualTargetTracker

    intr = np.array([[500.0, 0.0, 160.0], [0.0, 500.0, 120.0], [0.0, 0.0, 1.0]])
    extr = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.765], [0.0, 0.0, 0.0, 1.0]])

    # Textured object with distinct bright stripe so template matching locks accurately
    tmpl = np.zeros((32, 32, 3), dtype=np.uint8)
    tmpl[:, :16] = [230, 50, 40]
    tmpl[:, 16:] = [40, 210, 80]

    def _frame(r0: int, c0: int, d_obj: float = 0.94, brightness: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
        rgb = np.full((240, 320, 3), 115, dtype=np.uint8)
        rgb[r0 : r0 + 32, c0 : c0 + 32] = tmpl
        rgb = np.clip(rgb.astype(np.float32) * brightness, 0, 255).astype(np.uint8)
        dep = np.full((240, 320), 1.00, dtype=np.float32)
        dep[r0 : r0 + 32, c0 : c0 + 32] = d_obj
        return rgb, dep

    rgb0, dep0 = _frame(100, 120, d_obj=0.94)
    mask0 = np.zeros((240, 320), dtype=bool)
    mask0[100:132, 120:152] = True
    tracker = VisualTargetTracker(smooth_min_m=0.015, jump_threshold_m=0.18, enable_velocity_lead=True)
    tracker.register(
        prompt="block",
        camera="cam_head",
        center_xyz=(-0.048, 0.008, 0.825),
        top_z=0.84,
        centroid_rc=(116, 136),
        box_px=[120, 100, 152, 132],
        color_rgb=rgb0,
        mask=mask0,
        depth_m=dep0,
        intrinsic=intr,
        extrinsic=extr,
        step=0,
    )
    anchor = tracker._anchors[-1]

    # Static frame -> no velocity lead!
    u0 = tracker.track(anchor, rgb0, dep0, intr, extr)
    assert u0.status == "static"
    assert u0.lead_xyz is None

    # Move +15 px (+3 cm) right twice -> confirmed continuous velocity + lead_xyz ahead of new_xyz!
    anchor.last_track_t = time.perf_counter() - 0.20
    rgb1, dep1 = _frame(100, 136, d_obj=0.94)
    u1 = tracker.track(anchor, rgb1, dep1, intr, extr)
    assert u1.status == "smooth_drift"
    assert u1.delta_xyz[0] > 0.02

    anchor.last_track_t = time.perf_counter() - 0.20
    # Also lift object +3.5 cm (depth 0.94 -> 0.905) and brighten 1.35x!
    rgb2, dep2 = _frame(100, 152, d_obj=0.905, brightness=1.35)
    u2 = tracker.track(anchor, rgb2, dep2, intr, extr)
    assert u2.status == "smooth_drift"
    assert u2.lead_xyz is not None and u2.new_xyz is not None
    assert u2.lead_xyz[0] > u2.new_xyz[0] + 0.01  # velocity lead projects ahead!
    assert u2.delta_xyz[2] > 0.025  # 4-DoF z-elevation tracked!


def test_slip_monitor_ignores_thin_object_and_catches_real_drop() -> None:
    from pyrualean.skydive.reflex import DuplexController, SlipMonitor, TurnPreempted

    ctrl = DuplexController()
    # Thin mug rim: starts at 0.024, dips to 0.008 -> NOT a slip!
    mon_thin = SlipMonitor(ctrl, "right", start_opening=0.024, carrying=True)
    for _ in range(5):
        mon_thin.update(0.008, (0.0, 0.0, 0.9))

    # True drop: starts at 0.040, fingers snap shut to 0.002 -> fires on step 3!
    mon_drop = SlipMonitor(ctrl, "right", start_opening=0.040, carrying=True)
    mon_drop.update(0.002, (0.0, 0.0, 0.9))
    mon_drop.update(0.002, (0.0, 0.0, 0.9))
    with pytest.raises(TurnPreempted) as exc_info:
        mon_drop.update(0.002, (0.0, 0.0, 0.9))
    assert exc_info.value.event.kind == "grasp_slip"


def test_visual_servo_v21_zero_static_z_bias_and_remove_near() -> None:
    from pyrualean.skydive.frame_diff import VisualTargetTracker

    intr = np.array([[500.0, 0.0, 160.0], [0.0, 500.0, 120.0], [0.0, 0.0, 1.0]])
    extr = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.765], [0.0, 0.0, 0.0, 1.0]])

    tmpl = np.zeros((32, 32, 3), dtype=np.uint8)
    tmpl[:, :16] = [210, 60, 50]
    tmpl[:, 16:] = [50, 190, 90]
    rgb0 = np.full((240, 320, 3), 115, dtype=np.uint8)
    rgb0[100:132, 120:152] = tmpl
    dep0 = np.full((240, 320), 1.00, dtype=np.float32)
    # Tall object: visible top surface at z = 1.765 - 0.88 = 0.885, while center_xyz[2] = 0.825 (+6cm gap!)
    dep0[100:132, 120:152] = 0.88
    mask0 = np.zeros((240, 320), dtype=bool)
    mask0[100:132, 120:152] = True

    tracker = VisualTargetTracker(smooth_min_m=0.015, jump_threshold_m=0.18)
    tracker.register(
        prompt="tall can",
        camera="cam_head",
        center_xyz=(-0.048, 0.008, 0.825),
        top_z=0.885,
        centroid_rc=(116, 136),
        box_px=[120, 100, 152, 132],
        color_rgb=rgb0,
        mask=mask0,
        depth_m=dep0,
        intrinsic=intr,
        extrinsic=extr,
        step=0,
    )
    tracker.register(
        prompt="basket",
        camera="cam_head",
        center_xyz=(0.25, 0.15, 0.82),
        top_z=0.88,
        centroid_rc=(80, 240),
        box_px=[220, 60, 260, 100],
        color_rgb=rgb0,
        depth_m=dep0,
        intrinsic=intr,
        extrinsic=extr,
        step=0,
    )
    can_anchor = tracker._anchors[0]
    assert can_anchor.origin_mask_z is not None and abs(can_anchor.origin_mask_z - 0.885) < 0.01

    # Slight shadow on static tall object (triggers past patch_mad=15 check) must STILL be static (0 dz bias!)
    rgb_shadow = rgb0.copy()
    rgb_shadow[100:132, 120:152] = np.clip(rgb0[100:132, 120:152].astype(np.int16) - 20, 0, 255).astype(np.uint8)
    u = tracker.track(can_anchor, rgb_shadow, dep0, intr, extr)
    assert u.status == "static"
    assert u.delta_xyz == (0.0, 0.0, 0.0)

    # Grasping the can removes its table anchor while keeping the distant basket anchor live!
    removed = tracker.remove_near((-0.05, 0.01), radius_m=0.12)
    assert removed == 1
    assert len(tracker._anchors) == 1
    assert tracker._anchors[0].prompt == "basket"


def test_duplex_v3_three_clock_guards_and_lazy_single_camera(tmp_path: Path) -> None:
    from pyrualean.hosts.robodojo_native import Steps
    from pyrualean.skydive.frame_diff import VisualTargetTracker, restore_degraded_rgb
    from pyrualean.skydive.perception import install_async_step_store
    from pyrualean.skydive.reflex import DuplexController

    # 1. Distractor burst 3D depth vacancy guard: old anchor still occupied at origin_mask_z -> static!
    intr = np.array([[500.0, 0.0, 160.0], [0.0, 500.0, 120.0], [0.0, 0.0, 1.0]])
    extr = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.765], [0.0, 0.0, 0.0, 1.0]])
    rgb0 = np.full((240, 320, 3), 110, dtype=np.uint8)
    rgb0[100:132, 120:152] = [200, 40, 40]
    dep0 = np.full((240, 320), 1.00, dtype=np.float32)
    dep0[100:132, 120:152] = 0.88
    mask0 = np.zeros((240, 320), dtype=bool)
    mask0[100:132, 120:152] = True
    tracker = VisualTargetTracker()
    tracker.register(
        prompt="red cup",
        camera="cam_head",
        center_xyz=(-0.05, 0.01, 0.825),
        top_z=0.885,
        centroid_rc=(116, 136),
        box_px=[120, 100, 152, 132],
        color_rgb=rgb0,
        mask=mask0,
        depth_m=dep0,
        intrinsic=intr,
        extrinsic=extr,
        step=0,
    )
    anchor = tracker._anchors[0]
    # Sudden heavy color change / distractor nearby while old 3D depth stays occupied -> static!
    rgb_dist = rgb0.copy()
    rgb_dist[100:132, 120:152] = [40, 210, 40]
    u_static = tracker.track(anchor, rgb_dist, dep0, intr, extr)
    assert u_static.status == "static"

    # 2. Passive global_visual_shift: no TurnPreempted raised by default!
    ctrl = DuplexController()
    base = np.full((240, 320, 3), 110, dtype=np.uint8)
    ctrl.scene_monitor.reset_motion(base)
    rng = np.random.default_rng(11)
    noisy = np.clip(base.astype(np.float32) + rng.normal(0.0, 34.0, size=base.shape), 0, 255).astype(np.uint8)
    ev = ctrl.check_scene_change(noisy, step=8)
    assert ev.triggered and ev.kind == "global_visual_shift"
    assert not ctrl.steering.has_pending()

    # Clean moderately textured frame (sigma ~ 12) must NOT trigger restore_degraded_rgb!
    mild = np.clip(base.astype(np.float32) + rng.normal(0.0, 11.0, size=base.shape), 0, 255).astype(np.uint8)
    _, info_mild = restore_degraded_rgb(mild)
    assert info_mild["restored"] is False

    # 3. Lazy single-camera materialization: cam_head.png renders ONLY cam_head, never cam_wrist!
    steps = Steps(tmp_path / "steps")
    rendered: list[str] = []

    class _DummyTk:
        state = steps

    def _ensure_cam(cam: str) -> dict:
        rendered.append(cam)
        return {"color": np.full((32, 32, 3), 77, dtype=np.uint8)}

    writer = install_async_step_store(_DummyTk(), ensure_camera_fn=_ensure_cam)
    assert writer is not None
    steps.record({"vision": {}, "state": {}, "instruction": "test"}, {"step": 1, "step_limit": 100})
    assert rendered == []
    raw_bytes = steps.load_bytes("cam_head.png", step=-1)
    assert raw_bytes.startswith(b"\x89PNG")
    assert rendered == ["cam_head"]
    # Second read hits RAM cache without re-rendering!
    steps.load_bytes("cam_head.png", step=-1)
    assert rendered == ["cam_head"]
    writer.close()


def test_duplex_v31_accuracy_fixes() -> None:
    """Verify v3.1 accuracy fixes: 3D depth-gated obstacle monitor, anchor-preserving scene audit,
    wrist-to-head world projection, and Step-0 flat-plate warm SAM3 re-acquisition."""
    from pyrualean.skydive.frame_diff import SceneChangeMonitor

    intr = np.array([[280.0, 0.0, 160.0], [0.0, 280.0, 120.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    extr = np.eye(4, dtype=np.float64)
    extr[:3, 3] = [0.0, 0.0, 1.565]  # looking straight down -Z onto table at z=0.765 (depth=0.80 m)

    # 1. project_world_to_pixel exact inverse of _backproject_mask_geom
    p_world = (0.12, -0.08, 0.815)
    proj = VisualTargetTracker.project_world_to_pixel(p_world, intr, extr)
    assert proj is not None
    r_p, c_p, d_p = proj
    assert abs(d_p - 0.75) < 1e-6
    dep_test = np.full((240, 320), d_p, dtype=np.float32)
    mask_test = np.ones((11, 11), dtype=bool)
    back = VisualTargetTracker._backproject_mask_geom(
        int(round(r_p)) - 5, int(round(c_p)) - 5, mask_test, dep_test, intr, extr, plane_z=0.815
    )
    assert back is not None
    assert abs(back[0] - p_world[0]) < 0.005
    assert abs(back[1] - p_world[1]) < 0.005
    assert abs(back[2] - p_world[2]) < 0.002

    # 2. SceneChangeMonitor 3D depth-gated obstacle detection (medium obstacle caught, pure shadow ignored!)
    mon = SceneChangeMonitor()
    base_rgb = np.full((240, 320, 3), 120, dtype=np.uint8)
    base_dep = np.full((240, 320), 0.80, dtype=np.float32)
    mon.reset_motion(base_rgb, depth_m=base_dep)

    # Pure shadow of ~42 cells (~1.4% of frame, below 4.8% RGB-only gate) with ZERO depth change -> ignored!
    shadow_rgb = base_rgb.copy()
    shadow_rgb[40:75, 40:80] = 60
    ev_shadow = mon.check(shadow_rgb, step=4, depth_m=base_dep, intrinsic=intr, extrinsic=extr)
    assert not ev_shadow.triggered

    # Medium physical obstacle of ~50 cells WITH 10 cm depth jump on empty-gripper move -> caught!
    mon.reset_motion(base_rgb, depth_m=base_dep)
    obs_rgb = base_rgb.copy()
    obs_dep = base_dep.copy()
    obs_rgb[40:80, 40:85] = [210, 50, 50]
    obs_dep[40:80, 40:85] = 0.70  # z = 1.565 - 0.70 = 0.865 m
    ev_obs = mon.check(obs_rgb, step=8, depth_m=obs_dep, intrinsic=intr, extrinsic=extr, is_carrying=False)
    assert ev_obs.triggered and ev_obs.kind == "world_object_change"
    assert ev_obs.obstacle_xyz is not None
    assert abs(ev_obs.obstacle_xyz[2] - 0.865) < 0.015

    # Carried tall object (wine bottle / moka pot) protruding next to robot gripper -> MUST NOT false-fire!
    mon_carry = SceneChangeMonitor()
    mon_carry.reset_motion(base_rgb, depth_m=base_dep)
    rob_m = np.zeros((240, 320), dtype=bool)
    rob_m[80:115, 120:155] = True  # gripper
    carry_rgb = base_rgb.copy()
    carry_dep = base_dep.copy()
    carry_rgb[115:150, 125:165] = [30, 80, 30]  # bottle hanging below gripper outside robot_pixels
    carry_dep[115:150, 125:165] = 0.62
    ev_carry = mon_carry.check(
        carry_rgb, step=12, robot_mask=rob_m, depth_m=carry_dep, intrinsic=intr, extrinsic=extr, is_carrying=True
    )
    assert not ev_carry.triggered

    # 3. Anchor-preserving check_scene_change visual audit: detects relocated 'basket' AND keeps anchor!
    ctrl = DuplexController(table_z=0.765)
    rgb_init = np.full((240, 320, 3), 125, dtype=np.uint8)
    dep_init = np.full((240, 320), 0.80, dtype=np.float32)
    # Place brown basket at (100:145, 200:245) with height 8 cm (depth=0.72)
    rgb_init[100:145, 200:245] = [140, 85, 45]
    dep_init[100:145, 200:245] = 0.72
    mask_b = np.zeros((240, 320), dtype=bool)
    mask_b[100:145, 200:245] = True
    ctrl.register_locate(
        prompt="basket",
        camera="cam_head",
        result={"found": True, "center_xyz": (0.18, -0.01, 0.845), "top_z": 0.885, "centroid_rc": (122, 222)},
        color_rgb=rgb_init,
        mask=mask_b,
        depth_m=dep_init,
        intrinsic=intr,
        extrinsic=extr,
        step=0,
    )
    ctrl.scene_monitor.reset_motion(rgb_init, depth_m=dep_init)

    # Basket teleports away!
    rgb_moved = np.full((240, 320, 3), 125, dtype=np.uint8)
    dep_moved = np.full((240, 320), 0.80, dtype=np.float32)
    rgb_moved[40:85, 60:105] = [140, 85, 45]
    dep_moved[40:85, 60:105] = 0.72

    def _fake_reacq(prompt: str) -> dict:
        assert prompt == "basket"
        return {"found": True, "center_xyz": (-0.22, 0.14, 0.845), "score": 0.92}

    with pytest.raises(TurnPreempted) as exc_info:
        ctrl.check_scene_change(
            rgb_moved,
            step=12,
            depth_m=dep_moved,
            intrinsic=intr,
            extrinsic=extr,
            reacquire_fn=_fake_reacq,
        )
    # Preempt message explicitly names 'basket' and anchor is PRESERVED with old center_xyz & new last_xyz!
    assert "basket" in exc_info.value.event.message
    assert len(ctrl.tracker._anchors) == 1
    b_anc = ctrl.tracker._anchors[0]
    assert b_anc.center_xyz == (0.18, -0.01, 0.845)
    assert b_anc.last_xyz == (-0.22, 0.14, 0.845)

    # 4. Step-0 single-frame flat-plate vanish + warm SAM3 verification (white plate on gray table)
    ctrl2 = DuplexController(table_z=0.765)
    rgb_p = np.full((240, 320, 3), 115, dtype=np.uint8)
    dep_p = np.full((240, 320), 0.80, dtype=np.float32)
    rgb_p[100:140, 120:160] = 240  # white plate (flat: 1.5 cm thick)
    dep_p[100:140, 120:160] = 0.785
    mask_p = np.zeros((240, 320), dtype=bool)
    mask_p[100:140, 120:160] = True
    ctrl2.register_locate(
        prompt="plate",
        camera="cam_head",
        result={"found": True, "center_xyz": (-0.05, 0.0, 0.778), "top_z": 0.784, "centroid_rc": (120, 140)},
        color_rgb=rgb_p,
        mask=mask_p,
        depth_m=dep_p,
        intrinsic=intr,
        extrinsic=extr,
        step=0,
    )
    rgb_p_gone = np.full((240, 320, 3), 115, dtype=np.uint8)
    dep_p_gone = np.full((240, 320), 0.80, dtype=np.float32)
    # Case 4a: SAM3 finds relocated plate at Step-0 -> returns smooth_drift immediately!
    upd_found = ctrl2.check_visual_servo(
        ctrl2.tracker._anchors[0],
        rgb_p_gone,
        dep_p_gone,
        intr,
        extr,
        reacquire_fn=lambda p: {"found": True, "center_xyz": (0.16, 0.05, 0.778), "score": 0.95},
        allow_single_frame_vanish=True,
        preempt_on_unresolved=False,
    )
    assert upd_found.status == "smooth_drift"
    assert abs(upd_found.delta_xyz[0] - 0.21) < 1e-4
    # Case 4b: If SAM3 returns found=False with preempt_on_unresolved=False -> no false preempt!
    upd_miss = ctrl2.check_visual_servo(
        ctrl2.tracker._anchors[0],
        rgb_p_gone,
        dep_p_gone,
        intr,
        extr,
        reacquire_fn=lambda p: {"found": False},
        allow_single_frame_vanish=True,
        preempt_on_unresolved=False,
    )
    assert upd_miss.status == "occluded"
