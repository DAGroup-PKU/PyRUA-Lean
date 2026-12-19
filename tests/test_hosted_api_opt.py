"""Unit and fault-injection tests for hosted PyRUA-Coder API optimizations (C1)."""

from __future__ import annotations

import io
import json
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import numpy as np
import pytest
from PIL import Image

from pyrualean.arms import ArmToolkit
from pyrualean.play import build_parser, episode_options
from pyrualean.qwen_layout import format_tool_call
from pyrualean.skydive.config import DuplexConfig
from pyrualean.skydive.duplex_runtime import (
    _DuplexTranscript,
    _messages_prefix_digest,
    httpx_stream_transport,
    is_hosted_pyrua_api,
    run_skydive_duplex_agent,
)
from pyrualean.skydive.kv_window import HysteresisVisionWindow, compact_old_vision_images
from pyrualean.skydive.perception import encode_image_fast
from pyrualean.skydive.reflex import DuplexController, SteeringChannel
from pyrualean.skydive.safety import ReleaseGate


def _make_png_bytes(w: int = 32, h: int = 24) -> bytes:
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    arr[:, : w // 2, 0] = 200
    arr[:, w // 2 :, 2] = 180
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


class _DummyLedger:
    def __init__(self) -> None:
        self.records: list[Any] = []

    def __len__(self) -> int:
        return len(self.records)

    def since(self, idx: int) -> list[Any]:
        return self.records[idx:]


class _DummyRobo:
    ARMS = ("right",)
    CAMERAS = ("cam_head",)
    ENDS_ON_SUCCESS = False

    def __init__(self, *, on_step: Any = None) -> None:
        self._ledger = _DummyLedger()
        self._backend = SimpleNamespace(env_steps=lambda: 0, episode_over=lambda: False)
        self._last_state = None
        self._truncated = False
        self._success = False
        self._on_step = on_step
        self.calls: list[str] = []

    def _reported_success(self) -> bool:
        return self._success

    def _drain_pending_images(self) -> list[tuple[str, bytes]]:
        return []

    def _take_show_requests(self) -> list[Any]:
        return []

    def _show_artifacts(self, requested: list[Any]) -> list[str]:
        return []

    def _take_warnings(self) -> list[str]:
        return []

    def do_step(self, label: str) -> str:
        self.calls.append(label)
        if self._on_step is not None:
            self._on_step(label)
        return f"ran:{label}"


def _make_toolkit(tmp_path: Path, robo: _DummyRobo | None = None) -> ArmToolkit:
    rb = robo or _DummyRobo()
    return ArmToolkit(rb, workspace=tmp_path / "cells", max_turns=10, episode_end="finish")


# ---------------------------------------------------------------------------
# 1. Host detection, image encoding, profiles, CLI auto-selection, drop-only KV
# ---------------------------------------------------------------------------


def test_hosted_api_detection():
    assert is_hosted_pyrua_api("https://pyrua-coder-api.pku-dagroup.com/v1")
    assert is_hosted_pyrua_api("https://pyrua-coder-api.pku-dagroup.com/v1/chat/completions")
    assert not is_hosted_pyrua_api("http://127.0.0.1:8000/v1")
    assert not is_hosted_pyrua_api("http://localhost:30000/v1")


def test_encode_image_fast_png_transcode_and_jpeg_passthrough():
    png_raw = _make_png_bytes(64, 48)
    jpg_bytes, mime = encode_image_fast(png_raw, fmt="jpeg", jpeg_quality=85, jpeg_subsampling=2)
    assert mime == "image/jpeg"
    assert jpg_bytes.startswith(b"\xff\xd8\xff")
    # Passing already-JPEG bytes must pass through verbatim (no double compression!)
    jpg_again, mime2 = encode_image_fast(jpg_bytes, fmt="jpeg", jpeg_quality=85, jpeg_subsampling=2)
    assert mime2 == "image/jpeg"
    assert jpg_again is jpg_bytes or jpg_again == jpg_bytes


def test_duplex_transcript_transcodes_png_observation_when_jpeg_configured(tmp_path: Path):
    kv = HysteresisVisionWindow(enabled=False)
    tr = _DuplexTranscript(
        tmp_path,
        kv,
        image_transport_format="jpeg",
        jpeg_quality=85,
        jpeg_subsampling=2,
    )
    part = tr._make_image_part(_make_png_bytes(48, 36))
    assert part["type"] == "image_url"
    assert part["image_url"]["url"].startswith("data:image/jpeg;base64,")


def test_hosted_api_profiles_and_play_cli_auto_selection(monkeypatch: pytest.MonkeyPatch):
    cfg_dyn = DuplexConfig.from_profile("hosted_api")
    assert cfg_dyn.image_transport_format == "jpeg"
    assert cfg_dyn.jpeg_quality == 85
    assert cfg_dyn.jpeg_subsampling == 2
    assert cfg_dyn.enable_response_reuse is True
    assert cfg_dyn.enable_http2 is False
    assert cfg_dyn.enable_kv_vision_window is False
    assert cfg_dyn.kv_vision_omit_placeholder is False
    assert cfg_dyn.preserve_completed_prefix_on_preempt is True
    assert cfg_dyn.enable_slip_reflex is True

    cfg_static = DuplexConfig.from_profile("hosted_api_static")
    assert cfg_static.enable_slip_reflex is False
    assert cfg_static.enable_stall_reflex is False
    assert cfg_static.enable_visual_servo_reflex is False
    assert cfg_static.enable_scene_change_preempt is False

    monkeypatch.delenv("PYRUALEAN_PROFILE", raising=False)
    monkeypatch.delenv("PYRUALEAN_IMAGE_FORMAT", raising=False)
    parser, host = build_parser("libero_xpl")

    # 1. Hosted PyRUA-Coder API auto-selects hosted_api profile
    args_hosted = parser.parse_args(
        [
            "--suite",
            "libero_goal",
            "--task",
            "0",
            "--out",
            "/tmp/out",
            "--duplex",
            "--base-url",
            "https://pyrua-coder-api.pku-dagroup.com/v1",
            "--model",
            "PyRUA-Coder-1.0",
        ]
    )
    dcfg_hosted = episode_options(args_hosted, "libero_xpl", host)["duplex_config"]
    assert dcfg_hosted.profile_name == "hosted_api"
    assert dcfg_hosted.image_transport_format == "jpeg"
    assert dcfg_hosted.jpeg_quality == 85
    assert dcfg_hosted.enable_response_reuse is True
    assert dcfg_hosted.enable_http2 is False

    # 2. Frontier LLM API (--api-protocol openai_tools) still auto-selects astra_eval
    args_astra = parser.parse_args(
        [
            "--suite",
            "libero_goal",
            "--task",
            "0",
            "--out",
            "/tmp/out",
            "--duplex",
            "--api-protocol",
            "openai_tools",
            "--base-url",
            "https://api.openai.com/v1",
            "--model",
            "gpt-6.3-astra",
        ]
    )
    dcfg_astra = episode_options(args_astra, "libero_xpl", host)["duplex_config"]
    assert dcfg_astra.profile_name == "astra_eval"
    assert dcfg_astra.image_transport_format == "jpeg"
    assert dcfg_astra.jpeg_quality == 92
    assert dcfg_astra.enable_http2 is True

    # 3. Local server stays PNG default
    args_local = parser.parse_args(
        [
            "--suite",
            "libero_goal",
            "--task",
            "0",
            "--out",
            "/tmp/out",
            "--duplex",
            "--base-url",
            "http://127.0.0.1:30000/v1",
            "--model",
            "PyRUA-Coder-1.0",
        ]
    )
    dcfg_local = episode_options(args_local, "libero_xpl", host)["duplex_config"]
    assert dcfg_local.image_transport_format == "png"

    # 4. Explicit PYRUALEAN_PROFILE=hosted_api_static + CLI override
    monkeypatch.setenv("PYRUALEAN_PROFILE", "hosted_api_static")
    parser2, host2 = build_parser("libero_xpl")
    base_argv = ["--suite", "libero_goal", "--task", "0", "--out", "/tmp/out", "--duplex", "--model", "PyRUA-Coder-1.0"]
    opts_static = episode_options(parser2.parse_args(base_argv), "libero_xpl", host2)
    assert opts_static["duplex_config"].enable_slip_reflex is False
    assert opts_static["duplex_config"].image_transport_format == "jpeg"

    opts_png = episode_options(parser2.parse_args(base_argv + ["--image-format", "png"]), "libero_xpl", host2)
    assert opts_png["duplex_config"].image_transport_format == "png"


def test_kv_window_drop_only_without_placeholder_keeps_tool_response_valid_json():
    img = {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AA=="}}
    msgs: list[dict[str, Any]] = [
        {"role": "user", "content": [{"type": "text", "text": "task"}, img]},
        {"role": "assistant", "content": "turn 1"},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": '<tool_response>\n{"ok": true}\n'},
                img,
                {"type": "text", "text": "\n</tool_response>"},
            ],
        },
        {"role": "assistant", "content": "turn 2"},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": '<tool_response>\n{"ok": true}\n'},
                img,
                {"type": "text", "text": "\n</tool_response>"},
            ],
        },
    ]
    compacted, demoted = compact_old_vision_images(
        msgs, keep_recent_images=1, keep_turn0_images=True, omit_placeholder=False
    )
    assert demoted == 1
    t1_parts = compacted[2]["content"]
    assert all(p.get("type") != "image_url" for p in t1_parts)
    joined = "".join(p["text"] for p in t1_parts)
    assert "omitted" not in joined
    inner = joined.replace("<tool_response>", "").replace("</tool_response>", "").strip()
    assert json.loads(inner) == {"ok": True}


# ---------------------------------------------------------------------------
# 2. SSE Fault-Injection Suite (httpx.MockTransport)
# ---------------------------------------------------------------------------


def _run_sse_through_transport(sse_lines: list[str], *, monkeypatch: pytest.MonkeyPatch):
    payload = ("\n".join(sse_lines) + "\n").encode("utf-8")

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("user-agent") == "pyrua-duplex/1.0"
        return httpx.Response(200, content=payload, headers={"content-type": "text/event-stream"})

    mock_transport = httpx.MockTransport(handler)
    orig_client = httpx.Client

    def patched_client(**kwargs: Any) -> httpx.Client:
        kwargs["transport"] = mock_transport
        return orig_client(**kwargs)

    monkeypatch.setattr(httpx, "Client", patched_client)
    transport = httpx_stream_transport("test-key", pool_connections=2)
    code, it = transport("https://example.invalid/v1/chat/completions", {"model": "m", "messages": []}, 5.0, threading.Event())
    assert code == 200
    chunks = []
    err = None
    try:
        for ch in it:
            chunks.append(ch)
    except Exception as exc:  # noqa: BLE001
        err = exc
    return chunks, err, it


def test_sse_corrupted_json_chunk_fails_loudly(monkeypatch: pytest.MonkeyPatch):
    """Corrupted SSE JSON chunk MUST NOT be silently skipped (e.g. turning -0.05 into 0.05)."""
    c1 = json.dumps({"id": "resp_1", "choices": [{"delta": {"content": "x = "}, "finish_reason": None}]})
    c2_bad = '{"id":"resp_1","choices":[{"delta":{"content":"-"},'  # truncated/corrupted!
    c3 = json.dumps({"id": "resp_1", "choices": [{"delta": {"content": "0.05"}, "finish_reason": "stop"}]})
    chunks, err, it = _run_sse_through_transport(
        [f"data: {c1}", f"data: {c2_bad}", f"data: {c3}", "data: [DONE]"],
        monkeypatch=monkeypatch,
    )
    assert err is not None
    assert it.protocol_error is not None and "malformed SSE JSON" in it.protocol_error
    assert len(chunks) == 1
    assert it.seen_done is False


def test_sse_embedded_error_fails_loudly(monkeypatch: pytest.MonkeyPatch):
    c1 = json.dumps({"id": "resp_1", "choices": [{"delta": {"content": "a = 1"}, "finish_reason": None}]})
    c_err = json.dumps({"error": {"message": "upstream engine reset", "code": "server_error"}})
    chunks, err, it = _run_sse_through_transport(
        [f"data: {c1}", f"data: {c_err}", "data: [DONE]"],
        monkeypatch=monkeypatch,
    )
    assert err is not None
    assert it.protocol_error is not None and "SSE stream error" in it.protocol_error
    assert it.seen_done is False


def test_sse_missing_done_and_unstable_id_flagged(monkeypatch: pytest.MonkeyPatch):
    c1 = json.dumps({"id": "resp_1", "choices": [{"delta": {"content": "hi"}, "finish_reason": None}]})
    c2 = json.dumps({"id": "resp_2", "choices": [{"delta": {"content": "!"}, "finish_reason": "stop"}]})
    chunks, err, it = _run_sse_through_transport(
        [f"data: {c1}", f"data: {c2}"],  # NO data: [DONE]!
        monkeypatch=monkeypatch,
    )
    assert err is None
    assert len(chunks) == 2
    assert it.seen_done is False
    assert it.id_unstable is True


# ---------------------------------------------------------------------------
# 3. Prefix-Digest-Anchored SSE previous_response_id State Machine
# ---------------------------------------------------------------------------


class _FakeSSEIter:
    def __init__(
        self,
        chunks: list[dict[str, Any]],
        *,
        seen_done: bool = True,
        protocol_error: str | None = None,
        response_id: str | None = None,
        id_unstable: bool = False,
        on_chunk_idx: Any = None,
    ) -> None:
        self._chunks = chunks
        self._seen_done_target = seen_done
        self.seen_done = False
        self.protocol_error = protocol_error
        self.response_id = response_id
        self.id_unstable = id_unstable
        self.choice_count_invalid = False
        self._on_chunk_idx = on_chunk_idx

    def __iter__(self):
        for i, ch in enumerate(self._chunks):
            if self._on_chunk_idx is not None:
                self._on_chunk_idx(i)
            yield ch
        self.seen_done = self._seen_done_target

    def close(self) -> None:
        pass


def test_response_reuse_delta_commit_and_400_fallback(tmp_path: Path):
    """Turn 0 full (store=True) -> Turn 1 delta (prev_resp_id, no tools) -> Turn 2 HTTP 400 fallback -> Turn 3 delta."""
    tk = _make_toolkit(tmp_path)
    seen_bodies: list[dict[str, Any]] = []
    call_num = 0

    t0_reply = format_tool_call("python", {"code": "print(robo.do_step('t0'))"})
    t1_reply = format_tool_call("python", {"code": "print(robo.do_step('t1'))"})
    t2_reply = format_tool_call("python", {"code": "print(robo.do_step('t2'))"})
    t3_reply = format_tool_call("finish", {"status": "success", "summary": "done"})

    def fake_transport(url: str, body: dict[str, Any], timeout_s: float, abort_ev: threading.Event):
        nonlocal call_num
        call_num += 1
        seen_bodies.append(json.loads(json.dumps(body)))
        if call_num == 1:
            return 200, _FakeSSEIter(
                [{"delta": t0_reply, "finish_reason": "stop", "id": "resp_0", "usage": {"prompt_tokens": 100, "completion_tokens": 20}}],
                seen_done=True,
                response_id="resp_0",
            )
        if call_num == 2:
            return 200, _FakeSSEIter(
                [{"delta": t1_reply, "finish_reason": "stop", "id": "resp_1", "usage": {"prompt_tokens": 150, "completion_tokens": 20}}],
                seen_done=True,
                response_id="resp_1",
            )
        if call_num == 3:
            return 400, {"error": {"code": "previous_response_not_found", "message": "evicted"}}
        if call_num == 4:
            return 200, _FakeSSEIter(
                [{"delta": t2_reply, "finish_reason": "stop", "id": "resp_2", "usage": {"prompt_tokens": 200, "completion_tokens": 20}}],
                seen_done=True,
                response_id="resp_2",
            )
        return 200, _FakeSSEIter(
            [{"delta": t3_reply, "finish_reason": "stop", "id": "resp_3", "usage": {"prompt_tokens": 250, "completion_tokens": 15}}],
            seen_done=True,
            response_id="resp_3",
        )

    cfg = DuplexConfig.for_hosted_api(static=True)
    res = run_skydive_duplex_agent(
        "Complete test task",
        [],
        tk,
        model="PyRUA-Coder-1.0",
        base_url="https://pyrua-coder-api.pku-dagroup.com/v1",
        api_key="test",
        max_turns=10,
        budget_s=30.0,
        out_dir=tmp_path / "out",
        stream_transport=fake_transport,
        duplex_config=cfg,
    )
    assert res["status"] == "completed"
    assert len(seen_bodies) == 5

    assert seen_bodies[0]["store"] is True
    assert "previous_response_id" not in seen_bodies[0]
    assert "tools" in seen_bodies[0]
    assert len(seen_bodies[0]["messages"]) == 1

    assert seen_bodies[1]["store"] is True
    assert seen_bodies[1]["previous_response_id"] == "resp_0"
    assert "tools" not in seen_bodies[1]
    assert len(seen_bodies[1]["messages"]) == 1
    assert seen_bodies[1]["messages"][0]["role"] == "user"

    assert seen_bodies[2]["previous_response_id"] == "resp_1"
    assert "previous_response_id" not in seen_bodies[3]
    assert "tools" in seen_bodies[3]
    assert seen_bodies[3]["store"] is True
    assert len(seen_bodies[3]["messages"]) == 5

    assert seen_bodies[4]["previous_response_id"] == "resp_2"
    assert "tools" not in seen_bodies[4]
    assert len(seen_bodies[4]["messages"]) == 1

    sk = res["skydive"]
    assert sk["reuse_full_sent"] == 2
    assert sk["reuse_delta_sent"] == 2
    assert sk["reuse_fallback_count"] == 1
    assert sk["reuse_commit_count"] == 4


def test_response_reuse_refuses_commit_on_missing_done_or_length(tmp_path: Path):
    """Missing [DONE] on Turn 0 MUST prevent committing anchor -> Turn 1 sends full history."""
    tk = _make_toolkit(tmp_path)
    seen_bodies: list[dict[str, Any]] = []
    call_num = 0
    t0_reply = format_tool_call("python", {"code": "print(robo.do_step('t0'))"})
    t1_reply = format_tool_call("finish", {"status": "success", "summary": "done"})

    def fake_transport(url: str, body: dict[str, Any], timeout_s: float, abort_ev: threading.Event):
        nonlocal call_num
        call_num += 1
        seen_bodies.append(json.loads(json.dumps(body)))
        if call_num == 1:
            return 200, _FakeSSEIter(
                [{"delta": t0_reply, "finish_reason": "stop", "id": "resp_no_done"}],
                seen_done=False,
                response_id="resp_no_done",
            )
        return 200, _FakeSSEIter(
            [{"delta": t1_reply, "finish_reason": "stop", "id": "resp_ok"}],
            seen_done=True,
            response_id="resp_ok",
        )

    res = run_skydive_duplex_agent(
        "Test missing DONE",
        [],
        tk,
        model="PyRUA-Coder-1.0",
        base_url="https://pyrua-coder-api.pku-dagroup.com/v1",
        api_key="test",
        max_turns=5,
        budget_s=20.0,
        out_dir=tmp_path / "out",
        stream_transport=fake_transport,
        duplex_config=DuplexConfig.for_hosted_api(static=True),
    )
    assert res["status"] == "completed"
    assert "previous_response_id" not in seen_bodies[1]
    assert len(seen_bodies[1]["messages"]) == 3
    assert res["skydive"]["reuse_delta_sent"] == 0
    assert res["skydive"]["reuse_full_sent"] == 2


def test_response_reuse_preserves_anchor_after_post_decode_preempt(tmp_path: Path):
    """When stream finished cleanly before motion preemption and preserve_completed_prefix_on_preempt=True,
    the anchor stays aligned with the server so the very next replan turn STILL uses delta reuse!"""
    steering = SteeringChannel()
    ctrl = DuplexController(steering=steering)

    def _on_step(label: str) -> None:
        if label == "step1":
            steering.push_steering("switch to the green bowl instead")
            from pyrualean.skydive.reflex import PreemptionEvent, TurnPreempted

            raise TurnPreempted(PreemptionEvent(kind="user_steer", message="switch to the green bowl instead"))

    robo = _DummyRobo(on_step=_on_step)
    tk = _make_toolkit(tmp_path, robo=robo)
    seen_bodies: list[dict[str, Any]] = []
    call_num = 0
    t0_reply = format_tool_call(
        "python", {"code": "print(robo.do_step('step1'))\nprint(robo.do_step('step2'))"}
    )
    t1_reply = format_tool_call("finish", {"status": "success", "summary": "redirected"})

    def fake_transport(url: str, body: dict[str, Any], timeout_s: float, abort_ev: threading.Event):
        nonlocal call_num
        call_num += 1
        seen_bodies.append(json.loads(json.dumps(body)))
        if call_num == 1:
            return 200, _FakeSSEIter(
                [{"delta": t0_reply, "finish_reason": "stop", "id": "resp_preempted"}],
                seen_done=True,
                response_id="resp_preempted",
            )
        return 200, _FakeSSEIter(
            [{"delta": t1_reply, "finish_reason": "stop", "id": "resp_after"}],
            seen_done=True,
            response_id="resp_after",
        )

    cfg = DuplexConfig.for_hosted_api(static=False, auto_attach_head_on_preempt=False)
    assert cfg.preserve_completed_prefix_on_preempt is True
    res = run_skydive_duplex_agent(
        "Pick the red bowl",
        [],
        tk,
        model="PyRUA-Coder-1.0",
        base_url="https://pyrua-coder-api.pku-dagroup.com/v1",
        api_key="test",
        max_turns=5,
        budget_s=20.0,
        out_dir=tmp_path / "out",
        stream_transport=fake_transport,
        duplex_config=cfg,
        steering_channel=steering,
        controller=ctrl,
    )
    assert res["status"] == "completed"
    assert robo.calls == ["step1"]
    assert seen_bodies[1]["previous_response_id"] == "resp_preempted"
    assert len(seen_bodies[1]["messages"]) == 1
    content1 = seen_bodies[1]["messages"][0]["content"]
    content1_str = content1 if isinstance(content1, str) else "".join(p.get("text", "") for p in content1)
    assert "preempted_mid_cell" in content1_str
    assert res["skydive"]["reuse_delta_sent"] == 1


def test_messages_prefix_digest_detects_in_place_mutation():
    msgs = [
        {"role": "user", "content": [{"type": "text", "text": "hello"}]},
        {"role": "assistant", "content": "world"},
    ]
    d1 = _messages_prefix_digest(msgs)
    msgs[0]["content"].append({"type": "text", "text": "\nextra"})
    d2 = _messages_prefix_digest(msgs)
    assert d1 != d2


def test_check_server_sends_custom_user_agent():
    src = (Path(__file__).resolve().parents[1] / "serve" / "check_server.py").read_text(encoding="utf-8")
    assert '"User-Agent"' in src and "pyrualean-check-server" in src


def test_between_turn_interrupt_stays_wrapped_in_tool_response(tmp_path: Path):
    """Appending a between-turn safety_cleared / steering notice to a Qwen observation MUST remain
    wrapped in <tool_response>...</tool_response> so hosted PyRUA-Coder API format guard accepts it."""
    steering = SteeringChannel()
    ctrl = DuplexController(steering=steering)
    gate = ReleaseGate()

    def _trigger_gate_on_t0(label: str) -> None:
        if label == "t0":
            gate.raise_hazard("test_hazard")
            threading.Timer(0.05, gate.clear_hazard).start()

    robo = _DummyRobo(on_step=_trigger_gate_on_t0)
    tk = _make_toolkit(tmp_path, robo=robo)
    seen_bodies: list[dict[str, Any]] = []
    call_num = 0
    t0_reply = format_tool_call("python", {"code": "print(robo.do_step('t0'))"})
    t1_reply = format_tool_call("finish", {"status": "success", "summary": "ok"})

    def fake_transport(url: str, body: dict[str, Any], timeout_s: float, abort_ev: threading.Event):
        nonlocal call_num
        call_num += 1
        seen_bodies.append(json.loads(json.dumps(body)))
        if call_num == 1:
            return 200, _FakeSSEIter(
                [{"delta": t0_reply, "finish_reason": "stop", "id": "resp_0"}],
                seen_done=True,
                response_id="resp_0",
            )
        return 200, _FakeSSEIter(
            [{"delta": t1_reply, "finish_reason": "stop", "id": "resp_1"}],
            seen_done=True,
            response_id="resp_1",
        )

    cfg = DuplexConfig.for_hosted_api(static=False, auto_attach_head_on_preempt=False)
    res = run_skydive_duplex_agent(
        "Test safety wrap",
        [],
        tk,
        model="PyRUA-Coder-1.0",
        base_url="https://pyrua-coder-api.pku-dagroup.com/v1",
        api_key="test",
        max_turns=5,
        budget_s=20.0,
        out_dir=tmp_path / "out",
        stream_transport=fake_transport,
        duplex_config=cfg,
        steering_channel=steering,
        release_gate=gate,
        controller=ctrl,
    )
    assert res["status"] == "completed"
    assert len(seen_bodies) == 2
    msg1_content = seen_bodies[1]["messages"][0]["content"]
    joined = msg1_content if isinstance(msg1_content, str) else "".join(p.get("text", "") for p in msg1_content)
    assert joined.startswith("<tool_response>\n")
    assert joined.endswith("\n</tool_response>")
    assert "safety_cleared" in joined
