# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""Skydive-style full-duplex agent runtime for PyRUA-Coder (Qwen3.8-27B).

Drop-in replacement for :func:`pyrualean.openai_runtime.run_openai_agent` that turns
Qwen3.8-27B's turn-based Python code generation into a concurrent, preemptible
full-duplex loop:

- **SSE Token Streaming + Statement-Level Concurrent Execution**:
  Producer thread streams SSE tokens via a persistent keep-alive HTTP client while
  consumer (robot) thread executes each complete top-level Python statement the moment
  it finishes decoding, overlapping LLM decode with SAM3 perception and physical motion.
- **Speculative Read-Only Perception Prefetch**:
  Extracts ``robo.locate('...')`` / ``robo.segment('...')`` literals mid-stream and
  warms GPU SAM3 concurrently on the current frame before the statement even runs.
- **Instant Bidirectional Preemption (<50 ms)**:
  If live human steering, safety hazard, grasp slip, target jump, or statement error
  occurs mid-execution, the robot halts cleanly at the next native step, aborts the
  in-flight SSE HTTP stream immediately (saving wasted decode tokens), commits a cleanly
  closed transactional transcript reflecting only what ran, and replans immediately with
  the fresh frame and steering update.
- **Exact Trained Prompt Prefix + Hysteresis Sliding Vision Window**:
  Preserves Turn-0 prompt and tool schema byte-for-byte for peak Qwen3.8-27B accuracy
  and SGLang RadixAttention prefix caching, compacting stale intermediate images only
  at clean high-water marks.
"""

from __future__ import annotations

import base64
import dataclasses
import hashlib
import json
import os
import queue
import random
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from ..arms import ArmResult, ArmToolkit
from ..harness import CODER_NUDGE_TEXT
from ..openai_runtime import (
    DEFAULT_NUDGES,
    DEFAULT_RETRIES,
    DEFAULT_TIMEOUT_S,
    FATAL_RATE_LIMIT_CODES,
    RATE_LIMIT_MAX_WAIT_S,
    SERVER_BUSY_WAIT_S,
    _api_timing,
    _error_code,
    _execute_with_deadline,
    _explicit_proxy_for,
    _parse_arguments,
    _timing_totals,
    _tool_result_text,
    _usage_fields,
    build_openai_tools_body,
    default_prompt_cache_key,
    normalize_api_protocol,
    normalize_reasoning_effort,
    openai_tools,
)
from ..qwen_layout import (
    history_fields,
    observation_parts,
    parse_tool_calls as parse_text_tool_calls,
    split_reply,
    strip_thinking,
    wrap,
)
from .config import DuplexConfig
from .frame_diff import FrameDiffGate, VisualTargetTracker
from .hooks import (
    attach_skydive_hooks,
    begin_streaming_cell,
    get_compact_state_projection,
    get_live_camera_rgb,
)
from .kv_window import HysteresisVisionWindow
from .perception import encode_image_fast
from .reflex import DuplexController, ReflexConfig, SteeringChannel
from .safety import HumanHandSafetyMonitor, ReleaseGate, SafetyStack, VisualSafetyWatcher
from .stream_parser import (
    OpenAIToolCallStreamParser,
    PrefetchHint,
    StatementChunk,
    StreamingToolCallParser,
    ToolCallEvent,
)
from .streaming_prompts import (
    BILINGUAL_INTERACTIVE_HEADER,
    DUAL_ARM_STREAMING_HEADER,
    ONE_CELL_STREAMING_HEADER,
    build_turn_prefill,
    extract_gripper_arm,
    has_grasp_close,
    has_grasp_open,
    has_motion_call,
    is_dispatch_trigger,
)
from .telemetry import SixClockTelemetry, TurnClock
from .voice import VoiceDuplexStream

# Stream chunk format yielded by StreamTransport:
# {"delta": str, "finish_reason": str | None, "usage": dict | None, "pyrua_timing": dict | None}
StreamTransport = Callable[
    [str, dict[str, Any], float, threading.Event],
    tuple[int, Iterator[dict[str, Any]] | Any],
]


HOSTED_PYRUA_API_HOSTS = frozenset({"pyrua-coder-api.pku-dagroup.com"})


def is_hosted_pyrua_api(url: str) -> bool:
    """Return True if ``url`` targets the official hosted PyRUA-Coder public API."""
    if not url:
        return False
    try:
        host = (urlparse(url).hostname or "").strip().lower()
    except ValueError:
        return False
    return host in HOSTED_PYRUA_API_HOSTS


def _image_part_mime(
    data: bytes,
    mime: str = "image/png",
    *,
    image_transport_format: str = "png",
    jpeg_quality: int = 92,
    jpeg_subsampling: int | None = None,
) -> dict[str, Any]:
    want_jpeg = image_transport_format.lower() in ("jpg", "jpeg")
    if want_jpeg and not data.startswith(b"\xff\xd8\xff"):
        data, mime = encode_image_fast(
            data,
            fmt="jpeg",
            jpeg_quality=jpeg_quality,
            jpeg_subsampling=jpeg_subsampling,
        )
    return {
        "type": "image_url",
        "image_url": {"url": f"data:{mime};base64," + base64.b64encode(data).decode("ascii")},
    }


def _mime_of(data: bytes) -> str:
    return "image/jpeg" if data.startswith(b"\xff\xd8\xff") else "image/png"


@dataclass(frozen=True)
class _ResponseAnchor:
    """Verified server-side conversation prefix anchor for SSE ``previous_response_id`` reuse."""

    response_id: str
    n_msgs: int
    prefix_digest: bytes


def _messages_prefix_digest(messages: list[dict[str, Any]]) -> bytes:
    """Deterministic SHA-256 digest of a message list prefix for anchor validation."""
    h = hashlib.sha256()
    h.update(f"n={len(messages)};".encode("ascii"))
    for msg in messages:
        h.update(str(msg.get("role", "")).encode("utf-8", "surrogatepass"))
        h.update(b"\x00")
        content = msg.get("content")
        if isinstance(content, str):
            h.update(b"S")
            h.update(content.encode("utf-8", "surrogatepass"))
        elif isinstance(content, list):
            h.update(f"L{len(content)}:".encode("ascii"))
            for part in content:
                if isinstance(part, dict):
                    ptype = str(part.get("type", ""))
                    h.update(ptype.encode("utf-8", "surrogatepass"))
                    h.update(b"\x01")
                    if ptype == "text":
                        h.update(str(part.get("text", "")).encode("utf-8", "surrogatepass"))
                    elif ptype == "image_url":
                        iu = part.get("image_url")
                        url = iu.get("url", "") if isinstance(iu, dict) else str(iu)
                        h.update(str(url).encode("utf-8", "surrogatepass"))
                        if isinstance(iu, dict) and "content_hash" in iu:
                            h.update(b"\x07")
                            h.update(str(iu["content_hash"]).encode("utf-8", "surrogatepass"))
                    else:
                        h.update(repr(part).encode("utf-8", "surrogatepass"))
                else:
                    h.update(repr(part).encode("utf-8", "surrogatepass"))
                h.update(b"\x02")
        else:
            h.update(b"O")
            h.update(repr(content).encode("utf-8", "surrogatepass"))
        extra_keys = sorted(k for k in msg.keys() if k not in ("role", "content"))
        for k in extra_keys:
            h.update(b"\x04")
            h.update(str(k).encode("utf-8", "surrogatepass"))
            h.update(b"=")
            h.update(repr(msg[k]).encode("utf-8", "surrogatepass"))
        h.update(b"\x03")
    return h.digest()


@dataclass
class _SpeculativeTurn:
    """In-flight cross-turn lookahead stream launched while Turn k completes trailing motion."""

    parser: StreamingToolCallParser
    ev_q: queue.Queue[Any]
    stream_meta: dict[str, Any]
    abort_stream: threading.Event
    prod_thread: threading.Thread
    prod_done: threading.Event
    req_t0: float
    obs_results: list[tuple[str, list[tuple[str, bytes]]]]
    phase: str  # "post_open" | "post_close"
    close_arm: str | None = None
    open_arm: str | None = None


def _read_gripper_opening(robo: Any, arm: str | None = None) -> float | None:
    """Read normalized gripper opening from ``robo._last_state`` without touching the ledger."""
    if robo is None:
        return None
    st = getattr(robo, "_last_state", None)
    if st is None:
        return None
    if arm:
        arm_st = getattr(st, arm, None)
        if arm_st is not None and getattr(arm_st, "gripper", None) is not None:
            return float(arm_st.gripper)
    vals: list[float] = []
    for arm_name in getattr(robo, "ARMS", ("right", "left")):
        arm_st = getattr(st, arm_name, None)
        if arm_st is not None and getattr(arm_st, "gripper", None) is not None:
            vals.append(float(arm_st.gripper))
    return min(vals) if vals else None


def _capture_lookahead_image(
    robo: Any, sim_lock: threading.Lock, cfg: DuplexConfig
) -> tuple[str, bytes] | None:
    """Capture a live head camera frame safely during trailing motion (cache-only, never renders off-thread)."""
    if robo is None:
        return None
    # Never trigger OpenGL/MuJoCo rendering or ledger-mutating robo.artifact() from a background thread.
    rgb = get_live_camera_rgb(robo, "cam_head", render=False)
    if rgb is not None:
        img_obj: Any = rgb
        max_side = int(cfg.lookahead_image_max_side)
        if max_side > 0:
            from PIL import Image

            pil = Image.fromarray(rgb[..., :3])
            if max(pil.size) > max_side:
                scale = max_side / float(max(pil.size))
                pil = pil.resize(
                    (max(1, int(pil.width * scale)), max(1, int(pil.height * scale))),
                    Image.BICUBIC,
                )
            img_obj = pil
        data, _ = encode_image_fast(
            img_obj,
            fmt=cfg.image_transport_format,
            png_compress_level=cfg.png_compress_level,
            jpeg_quality=cfg.jpeg_quality,
            jpeg_subsampling=cfg.jpeg_subsampling,
        )
        return ("cam_head_live.png", data)
    return None


class _DuplexTranscript:
    """Append-only live transcript with hysteresis vision compaction & file recordings."""

    def __init__(
        self,
        out_dir: Path,
        kv_window: HysteresisVisionWindow,
        *,
        image_transport_format: str = "png",
        jpeg_quality: int = 92,
        jpeg_subsampling: int | None = None,
    ) -> None:
        self.messages: list[dict[str, Any]] = []
        self.recorded: list[dict[str, Any]] = []
        self.images_dir = out_dir / "images"
        self.images_dir.mkdir(parents=True, exist_ok=True)
        self._image_index = 0
        self._kv_window = kv_window
        self._image_transport_format = str(image_transport_format or "png")
        self._jpeg_quality = int(jpeg_quality)
        self._jpeg_subsampling = jpeg_subsampling

    def _make_image_part(self, data: bytes) -> dict[str, Any]:
        return _image_part_mime(
            data,
            _mime_of(data),
            image_transport_format=self._image_transport_format,
            jpeg_quality=self._jpeg_quality,
            jpeg_subsampling=self._jpeg_subsampling,
        )

    def _save_image(self, data: bytes, name: str) -> str:
        self._image_index += 1
        safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in name)
        ext = ".jpg" if data.startswith(b"\xff\xd8\xff") else ".png"
        path = self.images_dir / f"{self._image_index:03d}_{safe}"
        if path.suffix.lower() not in (".png", ".jpg", ".jpeg"):
            path = path.with_suffix(ext)
        path.write_bytes(data)
        return str(path)

    def add(self, message: dict[str, Any], images: list[tuple[str, bytes]] | None = None) -> None:
        sent = dict(message)
        recorded = dict(message)
        if images:
            parts_sent: list[dict[str, Any]] = []
            parts_recorded: list[dict[str, Any]] = []
            text = message.get("content")
            if isinstance(text, str) and text:
                parts_sent.append({"type": "text", "text": text})
                parts_recorded.append({"type": "text", "text": text})
            elif isinstance(text, list):
                parts_sent.extend(text)
                parts_recorded.extend(text)
            for name, data in images:
                parts_sent.append(self._make_image_part(data))
                parts_recorded.append(
                    {"type": "image_ref", "image_ref": self._save_image(data, name)}
                )
            sent["content"] = parts_sent
            recorded["content"] = parts_recorded
        self.messages.append(sent)
        self.recorded.append(recorded)

    def add_observation(self, results: list[tuple[str, list[tuple[str, bytes]]]]) -> None:
        sent = observation_parts(results, lambda img: self._make_image_part(img[1]))
        recorded = observation_parts(
            results,
            lambda img: {"type": "image_ref", "image_ref": self._save_image(img[1], img[0])},
        )
        self.messages.append({"role": "user", "content": sent})
        self.recorded.append({"role": "user", "content": recorded})

    def add_openai_tool_results(
        self, results: list[tuple[str, str, list[tuple[str, bytes]]]]
    ) -> None:
        """Append 1:1 OpenAI ``role="tool"`` messages + one optional ``role="user"`` image turn."""
        attached_images: list[tuple[str, bytes]] = []
        for call_id, text, images in results:
            msg = {"role": "tool", "tool_call_id": call_id, "content": text}
            self.messages.append(msg)
            self.recorded.append(dict(msg))
            if images:
                attached_images.extend(images)
        if attached_images:
            labels = ", ".join(name for name, _ in attached_images)
            self.add(
                {"role": "user", "content": f"Attached images from the tool call(s) above: {labels}"},
                attached_images,
            )

    def maybe_compact(self, last_prompt_tokens: int) -> bool:
        self.messages, compacted = self._kv_window.maybe_compact(
            self.messages, last_prompt_tokens=last_prompt_tokens
        )
        return compacted


def _h2_available() -> bool:
    import importlib.util

    return importlib.util.find_spec("h2") is not None


def httpx_stream_transport(
    api_key: str | None,
    pool_connections: int = 4,
    *,
    enable_http2: bool = False,
) -> StreamTransport:
    """Persistent keep-alive SSE streaming transport with instant mid-stream HTTP abort."""
    import httpx

    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
        "User-Agent": "pyrua-duplex/1.0",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    limits = httpx.Limits(
        max_connections=max(2, pool_connections),
        max_keepalive_connections=max(2, pool_connections),
    )
    can_h2 = bool(enable_http2 and _h2_available())
    clients: dict[tuple[str | None, bool], httpx.Client] = {}
    clients_lock = threading.Lock()

    def _client_for(url: str) -> httpx.Client:
        pxy = _explicit_proxy_for(url)
        use_h2 = bool(can_h2 and url.lower().startswith("https://"))
        key = (pxy, use_h2)
        with clients_lock:
            cli = clients.get(key)
            if cli is None:
                kwargs: dict[str, Any] = {
                    "headers": headers,
                    "timeout": None,
                    "trust_env": True,
                    "limits": limits,
                }
                if use_h2:
                    kwargs["http2"] = True
                if pxy:
                    kwargs["proxy"] = pxy
                cli = httpx.Client(**kwargs)
                clients[key] = cli
            return cli

    def post_stream(
        url: str,
        body: dict[str, Any],
        timeout_s: float,
        abort_event: threading.Event,
    ) -> tuple[int, Iterator[dict[str, Any]] | Any]:
        req_body = dict(body)
        req_body["stream"] = True
        req_body.setdefault("stream_options", {"include_usage": True})

        cm = _client_for(url).stream("POST", url, json=req_body, timeout=timeout_s)
        response = cm.__enter__()
        code = response.status_code
        if code != 200:
            try:
                raw = response.read()
                try:
                    payload: Any = json.loads(raw)
                except ValueError:
                    payload = raw.decode("utf-8", "replace")
            finally:
                cm.__exit__(None, None, None)
            return code, payload

        import socket as _socket

        is_http2 = str(getattr(response, "http_version", "") or "").upper().startswith("HTTP/2")
        net_stream = response.extensions.get("network_stream")
        raw_sock = None
        if net_stream is not None and not is_http2:
            try:
                raw_sock = net_stream.get_extra_info("socket")
            except Exception:  # noqa: BLE001
                raw_sock = None

        class _SSEStreamIterator:
            """SSE iterator that enforces chunk integrity, drains EOF for keep-alive, and supports ``abort()``."""

            def __init__(self) -> None:
                self._closed = False
                self._seen_done = False
                self.seen_done = False
                self.protocol_error: str | None = None
                self.response_id: str | None = None
                self.id_unstable = False
                self.choice_count_invalid = False
                self._lock = threading.Lock()
                self._gen = self._iterate()

            def __iter__(self) -> Iterator[dict[str, Any]]:
                return self

            def __next__(self) -> dict[str, Any]:
                return next(self._gen)

            def _iterate(self) -> Iterator[dict[str, Any]]:
                seen_done = False
                try:
                    for line in response.iter_lines():
                        if seen_done:
                            # Drain trailing blank lines until EOF so httpcore returns socket to keep-alive pool.
                            continue
                        if abort_event.is_set():
                            # Instant HTTP stream close: stop GPU decode of remaining tokens!
                            return
                        if not line:
                            continue
                        if not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if data_str == "[DONE]":
                            with self._lock:
                                self._seen_done = True
                                self.seen_done = True
                            seen_done = True
                            continue
                        try:
                            chunk = json.loads(data_str)
                        except (ValueError, TypeError) as exc:
                            self.protocol_error = f"malformed SSE JSON chunk: {exc}"
                            raise RuntimeError(self.protocol_error) from exc
                        if not isinstance(chunk, dict):
                            self.protocol_error = f"non-object SSE chunk: {type(chunk).__name__}"
                            raise RuntimeError(self.protocol_error)
                        if chunk.get("error") is not None:
                            self.protocol_error = f"SSE stream error: {chunk.get('error')}"
                            raise RuntimeError(self.protocol_error)
                        cid = chunk.get("id")
                        if isinstance(cid, str) and cid:
                            if self.response_id is None:
                                self.response_id = cid
                            elif cid != self.response_id:
                                self.id_unstable = True
                        delta_text = ""
                        ct = ""
                        rc = ""
                        tc_deltas = None
                        finish_reason = None
                        choices = chunk.get("choices") or []
                        if len(choices) > 1:
                            self.choice_count_invalid = True
                        if choices:
                            c0 = choices[0]
                            delta = c0.get("delta") or {}
                            # Handle both raw content and servers that emit reasoning_content / tool_calls
                            rc = delta.get("reasoning_content") or delta.get("reasoning") or ""
                            ct = delta.get("content") or ""
                            delta_text = f"{rc}{ct}" if (rc or ct) else ""
                            tc_deltas = delta.get("tool_calls")
                            finish_reason = c0.get("finish_reason")
                        yield {
                            "delta": delta_text,
                            "content": ct,
                            "reasoning": rc,
                            "tool_calls": tc_deltas,
                            "finish_reason": finish_reason,
                            "usage": chunk.get("usage"),
                            "pyrua_timing": chunk.get("pyrua_timing"),
                            "id": cid,
                        }
                finally:
                    self.close()

            def abort(self) -> None:
                """Signal abort and immediately shut down an in-flight HTTP/1.x socket to unblock ``iter_lines()``."""
                abort_event.set()
                should_shutdown = False
                with self._lock:
                    if self._closed:
                        return
                    # Never shut down once [DONE] was observed: httpcore may already be returning
                    # the socket to its keep-alive pool at EOF. Never shut down shared HTTP/2 sockets.
                    should_shutdown = (not self._seen_done) and (not is_http2)
                    self._closed = True
                if should_shutdown and raw_sock is not None:
                    try:
                        raw_sock.shutdown(_socket.SHUT_RDWR)
                    except OSError:
                        pass

            def close(self) -> None:
                with self._lock:
                    if self._closed:
                        return
                    self._closed = True
                try:
                    cm.__exit__(None, None, None)
                except Exception:  # noqa: BLE001
                    pass

        return 200, _SSEStreamIterator()

    return post_stream


def run_skydive_duplex_agent(
    prompt_text: str,
    image_paths: list[str | Path],
    arm_toolkit: ArmToolkit,
    *,
    model: str,
    base_url: str,
    api_key: str | None,
    max_turns: int | None,
    budget_s: float,
    out_dir: str | Path,
    temperature: float | None = None,
    max_tokens: int | None = 4096,
    extra_body: dict[str, Any] | None = None,
    nudges: int = DEFAULT_NUDGES,
    retries: int = DEFAULT_RETRIES,
    request_timeout_s: float = DEFAULT_TIMEOUT_S,
    stream_transport: StreamTransport | None = None,
    on_timeout: Callable[[], None] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    should_stop: Callable[[], bool] | None = None,
    max_replies: int | None = None,
    thinking: bool = False,
    stop_on_success: bool | None = None,
    episode_end: str = "finish",
    duplex_config: DuplexConfig | None = None,
    steering_channel: SteeringChannel | None = None,
    release_gate: ReleaseGate | None = None,
    controller: DuplexController | None = None,
    api_protocol: str | None = None,
    reasoning_effort: str | None = None,
    prompt_cache_key: str | None = None,
    safety_stack: SafetyStack | None = None,
    on_event: Callable[[dict[str, Any]], None] | None = None,
    voice_stream: VoiceDuplexStream | None = None,
    on_task_finished: Callable[[dict[str, Any]], str | None] | None = None,
) -> dict[str, Any]:
    """Run one episode with the Skydive-style full-duplex harness.

    Returns the exact same ``generation`` schema as :func:`pyrualean.openai_runtime.run_openai_agent`,
    enriched with ``generation["skydive"]`` six-clock & reflex telemetry.
    """
    protocol = normalize_api_protocol(api_protocol)
    effort = normalize_reasoning_effort(reasoning_effort)
    is_openai_tools = protocol == "openai_tools"
    eff_cache_key = (
        (
            prompt_cache_key
            if prompt_cache_key is not None
            else default_prompt_cache_key(prompt_text, model=model)
        )
        if is_openai_tools
        else None
    )

    cfg = duplex_config or DuplexConfig()
    hosted_api = is_hosted_pyrua_api(base_url)
    if hosted_api and cfg.hosted_api_auto_tune:
        auto_updates: dict[str, Any] = {}
        if cfg.enable_assistant_prefill:
            auto_updates["enable_assistant_prefill"] = False
        if cfg.enable_1cell_streaming:
            auto_updates["enable_1cell_streaming"] = False
        if cfg.kv_vision_omit_placeholder:
            auto_updates["kv_vision_omit_placeholder"] = False
        if cfg.kv_vision_hi < 48:
            auto_updates["kv_vision_hi"] = 48
        if auto_updates:
            cfg = dataclasses.replace(cfg, **auto_updates)

    # Resolve stateful SSE previous_response_id reuse (disabled if incompatible flags/modes are active).
    want_reuse = hosted_api if cfg.enable_response_reuse is None else bool(cfg.enable_response_reuse)
    extra_conflicts_reuse = bool(
        extra_body
        and ("previous_response_id" in extra_body or extra_body.get("store") is False)
    )
    reuse_responses = bool(
        want_reuse
        and not thinking
        and not is_openai_tools
        and not extra_conflicts_reuse
    )

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    events_path = out_dir / "openai_events.jsonl"
    url = base_url.rstrip("/")
    if not url.endswith("/chat/completions"):
        url += "/chat/completions"

    post_stream = stream_transport or httpx_stream_transport(
        api_key,
        pool_connections=cfg.http_pool_connections,
        enable_http2=cfg.enable_http2,
    )

    voice_steering = voice_stream.steering if voice_stream is not None else None
    base_steering = steering_channel or voice_steering
    gate = release_gate or (base_steering.gate if base_steering and base_steering.gate else ReleaseGate())
    steering = base_steering or SteeringChannel(gate=gate)
    if steering.gate is None:
        steering.gate = gate
    if voice_stream is not None and voice_stream.steering is not steering:
        # Ensure voice STOP/redirect always lands on the active SteeringChannel monitored by runtime.
        voice_stream.steering = steering

    telemetry = SixClockTelemetry()
    frame_diff = FrameDiffGate()
    tracker = VisualTargetTracker(
        smooth_min_m=cfg.visual_servo_smooth_min_m,
        jump_threshold_m=cfg.visual_servo_jump_m,
        enable_multiscale=cfg.enable_depth_multiscale_track,
        enable_velocity_lead=cfg.enable_velocity_lead,
        velocity_lead_max_s=cfg.velocity_lead_max_s,
        enable_4dof=cfg.enable_4dof_track,
    )
    reflex_cfg = ReflexConfig(
        enable_steering=cfg.enable_steering_preemption,
        enable_slip=cfg.enable_slip_reflex,
        enable_stall=cfg.enable_stall_reflex,
        enable_visual_servo=cfg.enable_visual_servo_reflex,
        enable_scene_change=cfg.enable_scene_change_preempt,
        visual_servo_stride=cfg.visual_servo_stride,
        transit_chunk_size=cfg.transit_chunk_size,
        precision_tail_steps=cfg.precision_tail_steps,
    )
    if controller is None:
        controller = DuplexController(
            steering=steering,
            tracker=tracker,
            frame_diff=frame_diff,
            telemetry=telemetry,
            config=reflex_cfg,
        )
    else:
        controller.telemetry = telemetry
        controller.steering = steering
        # Preserve caller-calibrated slip/stall thresholds on custom hardware controllers
        controller.config.enable_steering = reflex_cfg.enable_steering
        controller.config.enable_slip = reflex_cfg.enable_slip
        controller.config.enable_stall = reflex_cfg.enable_stall
        controller.config.enable_visual_servo = reflex_cfg.enable_visual_servo
        controller.config.enable_scene_change = reflex_cfg.enable_scene_change
        controller.config.visual_servo_stride = reflex_cfg.visual_servo_stride
        controller.config.transit_chunk_size = reflex_cfg.transit_chunk_size
        controller.config.precision_tail_steps = reflex_cfg.precision_tail_steps
        controller.tracker.smooth_min_m = cfg.visual_servo_smooth_min_m
        controller.tracker.jump_threshold_m = cfg.visual_servo_jump_m

    safety = safety_stack or SafetyStack(
        gate=gate,
        enable_t1=cfg.enable_t1_safety,
        enable_t2=cfg.enable_t2_loop_guard,
        no_change_limit=cfg.t2_no_change_turns,
        repeat_code_limit=cfg.t2_repeat_code_turns,
        temp_bump=cfg.t2_temp_bump,
        max_temp=cfg.t2_max_temp,
    )
    kv_window = HysteresisVisionWindow(
        enabled=cfg.enable_kv_vision_window,
        hi_images=cfg.kv_vision_hi,
        lo_images=cfg.kv_vision_lo,
        max_prompt_tokens=cfg.kv_max_prompt_tokens,
        omit_placeholder=cfg.kv_vision_omit_placeholder,
    )

    # Install non-invasive Skydive hooks onto robo / toolkit / SAM3
    robo = getattr(arm_toolkit, "robo", None)
    visual_safety_watcher: VisualSafetyWatcher | None = None
    if cfg.enable_visual_hand_safety:
        if controller.hand_safety is None:
            controller.hand_safety = HumanHandSafetyMonitor(
                min_skin_ratio=cfg.visual_hand_min_skin_ratio,
                confirm_frames=cfg.visual_hand_confirm_frames,
                clear_frames=cfg.visual_hand_clear_frames,
            )
    installed_hooks = attach_skydive_hooks(robo, controller, cfg) if robo is not None else None

    # Seed baseline frame diff and visual human-hand safety monitor on step-0 head camera
    init_rgb = get_live_camera_rgb(robo, "cam_head") if robo is not None else None
    if init_rgb is not None:
        if cfg.enable_frame_diff_gate:
            frame_diff.commit("cam_head", init_rgb)
        if controller.hand_safety is not None:
            init_depth = None
            try:
                tk0 = getattr(getattr(robo, "_backend", None), "_toolkit", None)
                sess0 = getattr(tk0, "session", None)
                if sess0 is not None and callable(getattr(sess0, "views", None)):
                    init_depth = sess0.views().get("cam_head", {}).get("depth")
            except Exception:
                init_depth = None
            controller.hand_safety.reset_baseline(init_rgb, init_depth)

    # For real robots and non-LIBERO live-camera backends (where OpenGL is not single-threaded
    # MuJoCo), start a 15 Hz background visual safety watcher that halts ReleaseGate & SteeringChannel
    # immediately when a human hand enters the workspace — even during blocking hardware motions!
    if robo is not None and controller.hand_safety is not None and cfg.enable_visual_hand_safety:
        tk_chk = getattr(getattr(robo, "_backend", None), "_toolkit", None)
        is_libero_sim = hasattr(tk_chk, "session") and hasattr(tk_chk, "scene")
        if not is_libero_sim:

            def _bg_live_frame():
                rgb_cur = get_live_camera_rgb(robo, "cam_head", render=False)
                depth_cur = None
                try:
                    b = getattr(robo, "_backend", None)
                    get_d = getattr(b, "live_depth", None)
                    if callable(get_d):
                        depth_cur = get_d("cam_head")
                except Exception:
                    depth_cur = None
                return rgb_cur, depth_cur, None

            visual_safety_watcher = VisualSafetyWatcher(
                frame_provider=_bg_live_frame,
                monitor=controller.hand_safety,
                gate=gate,
                steering=steering,
                telemetry=telemetry,
                poll_hz=cfg.visual_hand_poll_hz,
                auto_clear=cfg.visual_hand_auto_resume,
            )
            visual_safety_watcher.start()

    timeout_fired = False

    def stop_once() -> None:
        nonlocal timeout_fired
        if timeout_fired or on_timeout is None:
            return
        timeout_fired = True
        on_timeout()

    tools = openai_tools(arm_toolkit.get_tools_spec())
    transcript = _DuplexTranscript(
        out_dir,
        kv_window,
        image_transport_format=cfg.image_transport_format,
        jpeg_quality=cfg.jpeg_quality,
        jpeg_subsampling=cfg.jpeg_subsampling,
    )
    started = time.perf_counter()

    def event(kind: str, **fields: Any) -> None:
        payload = {"t": round(time.perf_counter() - started, 3), "type": kind, **fields}
        with open(events_path, "a", encoding="utf-8") as handle:
            handle.write(
                json.dumps(
                    payload,
                    ensure_ascii=False,
                    default=str,
                )
                + "\n"
            )
        if on_event is not None:
            try:
                on_event(payload)
            except Exception:
                pass

    # 1. Turn 0: Exact trained prompt + optional opt-in S3 / bilingual directives + step-0 card images
    effective_prompt = prompt_text
    if cfg.enable_1cell_streaming:
        is_dual_arm = robo is not None and len(getattr(robo, "ARMS", ())) >= 2
        effective_prompt += DUAL_ARM_STREAMING_HEADER if is_dual_arm else ONE_CELL_STREAMING_HEADER
    if cfg.enable_bilingual_steering:
        effective_prompt += BILINGUAL_INTERACTIVE_HEADER
    card_images: list[tuple[str, bytes]] = []
    for path in image_paths:
        raw = Path(path).read_bytes()
        if cfg.image_transport_format.lower() in ("jpg", "jpeg"):
            import io as _io

            from PIL import Image

            raw, _ = encode_image_fast(
                Image.open(_io.BytesIO(raw)),
                fmt="jpeg",
                jpeg_quality=cfg.jpeg_quality,
                jpeg_subsampling=cfg.jpeg_subsampling,
            )
        card_images.append((Path(path).name, raw))
    transcript.add({"role": "user", "content": effective_prompt}, card_images)

    totals = {"prompt": 0, "completion": 0, "cached": 0, "reasoning": 0}
    last_prompt_tokens = 0
    request_profile: list[int] = []
    request_latency: list[float] = []
    api_timing: list[dict[str, float | None]] = []
    tool_calls: dict[str, int] = {}
    tool_requests: list[dict[str, Any]] = []
    errors: list[str] = []
    warnings: list[str] = []
    requests = 0
    replies = 0
    max_turns_hit = False
    nudges_left = max(0, nudges)
    malformed_streak = 0
    max_malformed_streak = 3
    status = "completed"
    returncode: int | None = 0
    last_text = ""
    finish_reasons: list[str | None] = []
    post_budget_replies = 1
    stream_failures = 0
    last_seen_env_steps = 0
    last_motion_env_step = 0
    last_vision_env_step = 0
    finish_verifies_used = 0

    def _current_env_steps() -> int:
        if robo is not None:
            backend = getattr(robo, "_backend", None)
            fn = getattr(backend, "env_steps", None)
            if callable(fn):
                try:
                    val = fn()
                    if val is not None:
                        return int(val)
                except Exception:
                    pass
        return sum(int(t.get("env_steps") or 0) for t in getattr(arm_toolkit, "turns", ()))

    def _trailing_motion_after_show(code_str: str) -> bool:
        if not code_str:
            return False
        last_show = max(code_str.rfind("robo.show("), code_str.rfind(".show("))
        if last_show < 0:
            return has_motion_call(code_str)
        return has_motion_call(code_str[last_show + 10 :])

    def remaining() -> float:
        return budget_s - (time.perf_counter() - started)

    from ..episode_end import check_episode_end

    robot_over: Callable[[], bool] | None = None
    if check_episode_end(episode_end) == "finish":
        stop_on_success = False
        host_over, should_stop = should_stop, None

        def robot_over() -> bool:  # noqa: F811
            try:
                if host_over is not None and host_over():
                    return True
                return bool(getattr(robo, "_truncated", False))
            except Exception:
                return False

    if stop_on_success is None:
        stop_on_success = bool(getattr(robo, "ENDS_ON_SUCCESS", False))
    if stop_on_success and robo is not None:
        host_stop = should_stop

        def should_stop() -> bool:  # noqa: F811
            if host_stop is not None and host_stop():
                return True
            try:
                probe = getattr(robo, "_reported_success", None)
                if callable(probe) and probe():
                    return True
                ended = getattr(getattr(robo, "_backend", None), "episode_over", None)
                if callable(ended) and ended():
                    return True
                return bool(getattr(robo, "_truncated", False))
            except Exception:
                return False

    def over() -> bool:
        return bool(should_stop is not None and should_stop())

    def wait(seconds: float) -> None:
        if should_stop is None:
            sleep(seconds)
            return
        until = time.perf_counter() + seconds
        while not over():
            left = until - time.perf_counter()
            if left <= 0:
                break
            sleep(min(1.0, left))

    def _build_request_body(
        temp_override: float | None = None,
        *,
        messages_override: list[dict[str, Any]] | None = None,
        assistant_prefix: str = "",
    ) -> dict[str, Any]:
        eff_temp = temp_override if temp_override is not None else temperature
        req_messages = (
            list(messages_override) if messages_override is not None else transcript.messages
        )
        if is_openai_tools:
            return build_openai_tools_body(
                model=model,
                messages=req_messages,
                tools=tools,
                temperature=eff_temp,
                max_tokens=max_tokens,
                extra_body=extra_body,
                reasoning_effort=effort,
                prompt_cache_key=eff_cache_key,
            )
        if assistant_prefix:
            req_messages = list(req_messages) + [{"role": "assistant", "content": assistant_prefix}]
        body: dict[str, Any] = {
            "model": model,
            "messages": req_messages,
            "tools": tools,
        }
        if assistant_prefix:
            body["continue_final_message"] = True
            body["add_generation_prompt"] = False
        if eff_temp is not None:
            body["temperature"] = eff_temp
        if max_tokens:
            body["max_tokens"] = max_tokens
        if extra_body:
            body.update(extra_body)
        body.setdefault("separate_reasoning", False)
        if not thinking:
            kwargs = dict(body.get("chat_template_kwargs") or {})
            kwargs["enable_thinking"] = False
            body["chat_template_kwargs"] = kwargs
        return body

    req_lock = threading.Lock()
    reuse_anchor: _ResponseAnchor | None = None

    def _open_stream(
        body: dict[str, Any],
        abort_event: threading.Event,
        *,
        is_speculative: bool = False,
        fallback_body: dict[str, Any] | None = None,
        fallback_state: dict[str, bool] | None = None,
    ) -> tuple[Iterator[dict[str, Any]] | None, float]:
        """Open a streaming chat request with retries; returns ``(chunk_iter, t0)``."""
        nonlocal requests, reuse_anchor
        attempt = 0
        limited = 0
        active_body = body
        did_reuse_fallback = False
        while True:
            attempt += 1
            left = remaining()
            if left <= 0 or over() or (is_speculative and abort_event.is_set()):
                return None, time.perf_counter()
            t0 = time.perf_counter()
            try:
                code, stream_or_err = post_stream(url, active_body, min(request_timeout_s, left), abort_event)
            except Exception as exc:  # noqa: BLE001
                code, stream_or_err = 0, f"{type(exc).__name__}: {exc}"
            with req_lock:
                requests += 1
                req_num = requests
            if code == 200 and stream_or_err is not None:
                return stream_or_err, t0
            if is_speculative:
                return None, t0
            latency = time.perf_counter() - t0
            # Single-shot clean fallback if server evicted/rejected previous_response_id
            if (
                code == 400
                and fallback_body is not None
                and not did_reuse_fallback
                and (
                    _error_code(stream_or_err) == "previous_response_not_found"
                    or "previous_response" in str(stream_or_err).lower()
                )
            ):
                did_reuse_fallback = True
                if fallback_state is not None:
                    fallback_state["used_fallback"] = True
                reuse_anchor = None
                telemetry.reuse_fallback_count += 1
                event(
                    "reuse_fallback",
                    status_code=code,
                    latency_s=round(latency, 3),
                    error=str(stream_or_err)[:500],
                )
                active_body = fallback_body
                attempt -= 1
                continue
            event(
                "request",
                attempt=attempt,
                status_code=code,
                latency_s=round(latency, 3),
                messages=len(transcript.messages),
                ok=False,
                error=str(stream_or_err)[:2000],
            )
            message = f"request {req_num} attempt {attempt}: HTTP {code}: {str(stream_or_err)[:500]}"
            if code == 429:
                kind = _error_code(stream_or_err)
                if kind in FATAL_RATE_LIMIT_CODES:
                    errors.append(message)
                    return None, t0
                if limited < 5:
                    warnings.append(message)
                limited += 1
                attempt -= 1
                pause = (
                    SERVER_BUSY_WAIT_S
                    if kind == "server_busy"
                    else min(RATE_LIMIT_MAX_WAIT_S, 5.0 * 2.0 ** min(limited - 1, 5))
                )
                wait(max(0.0, min(pause * (0.5 + random.random()), remaining())))
                continue
            retryable = code in (0, 408, 409, 425) or code >= 500
            if not retryable or attempt > retries:
                errors.append(message)
                return None, t0
            warnings.append(message)
            wait(max(0.0, min(60.0, 2.0 * attempt, remaining())))

    # Held by the consumer while it runs a statement or packs a result: the producer thread then
    # prefetches only from an already rendered frame instead of rendering beside the stepping sim
    sim_lock = threading.Lock()

    def _dispatch_prefetch(hint: PrefetchHint) -> None:
        if not cfg.enable_speculative_prefetch or installed_hooks is None:
            return
        sam3 = installed_hooks.sam3_wrapper
        if sam3 is None or robo is None:
            return
        if sim_lock.acquire(blocking=False):
            try:
                rgb = get_live_camera_rgb(robo, hint.camera)
            finally:
                sim_lock.release()
        else:
            rgb = get_live_camera_rgb(robo, hint.camera, render=False)
        if rgb is not None:
            sam3.prefetch(rgb, text_prompt=hint.text_prompt)

    def _start_producer(
        stream_iter: Iterator[dict[str, Any]],
        abort_ev: threading.Event,
        stream_parser: StreamingToolCallParser | None,
        out_q: queue.Queue[Any],
        meta: dict[str, Any],
        done_ev: threading.Event,
        *,
        thread_name: str,
        allow_prefetch: bool,
        openai_parser: OpenAIToolCallStreamParser | None = None,
    ) -> threading.Thread:
        def _producer() -> None:
            try:
                for chunk in stream_iter:
                    if chunk.get("error") is not None:
                        meta["protocol_error"] = f"SSE stream error: {chunk.get('error')}"
                        raise RuntimeError(meta["protocol_error"])
                    cid = chunk.get("id")
                    if isinstance(cid, str) and cid:
                        if meta.get("response_id") is None:
                            meta["response_id"] = cid
                        elif cid != meta["response_id"]:
                            meta["id_unstable"] = True
                    if abort_ev.is_set():
                        break
                    if openai_parser is not None:
                        has_payload = bool(
                            chunk.get("content")
                            or chunk.get("reasoning")
                            or chunk.get("tool_calls")
                            or chunk.get("delta")
                        )
                        if has_payload and meta["ttft_t"] is None:
                            meta["ttft_t"] = time.perf_counter()
                        parsed_events = openai_parser.feed_chunk(chunk)
                        if cfg.enable_streaming_exec:
                            for pev in parsed_events:
                                if isinstance(pev, PrefetchHint):
                                    if allow_prefetch:
                                        try:
                                            _dispatch_prefetch(pev)
                                        except Exception as exc:  # noqa: BLE001
                                            meta["prefetch_errors"].append(
                                                f"{type(exc).__name__}: {exc}"
                                            )
                                else:
                                    out_q.put(pev)
                    else:
                        assert stream_parser is not None
                        delta = chunk.get("delta") or ""
                        if delta:
                            if meta["ttft_t"] is None:
                                meta["ttft_t"] = time.perf_counter()
                            if cfg.enable_streaming_exec:
                                parsed_events = stream_parser.feed(delta)
                                for pev in parsed_events:
                                    if isinstance(pev, PrefetchHint):
                                        if allow_prefetch:
                                            # Speculative: failed prefetch is logged, never ends stream
                                            try:
                                                _dispatch_prefetch(pev)
                                            except Exception as exc:  # noqa: BLE001
                                                meta["prefetch_errors"].append(
                                                    f"{type(exc).__name__}: {exc}"
                                                )
                                    else:
                                        out_q.put(pev)
                            else:
                                stream_parser.raw_chunks.append(delta)
                    if chunk.get("finish_reason") is not None:
                        meta["finish_reason"] = chunk["finish_reason"]
                    if chunk.get("usage") is not None:
                        meta["usage"] = chunk["usage"]
                    if chunk.get("pyrua_timing") is not None:
                        meta["pyrua_timing"] = chunk["pyrua_timing"]
                if not abort_ev.is_set():
                    if openai_parser is not None:
                        for pev in openai_parser.finalize(
                            finish_reason=meta["finish_reason"]
                        ):
                            out_q.put(pev)
                    elif cfg.enable_streaming_exec and stream_parser is not None:
                        for pev in stream_parser.finalize():
                            out_q.put(pev)
            except Exception as exc:  # noqa: BLE001
                if not abort_ev.is_set():
                    meta["error"] = f"{type(exc).__name__}: {exc}"
            finally:
                # Harvest strict SSE stream integrity signals before closing
                if hasattr(stream_iter, "seen_done"):
                    meta["seen_done"] = bool(getattr(stream_iter, "seen_done", False))
                else:
                    meta["seen_done"] = bool(not abort_ev.is_set() and meta.get("error") is None)
                iter_proto_err = getattr(stream_iter, "protocol_error", None)
                if iter_proto_err is not None and meta.get("protocol_error") is None:
                    meta["protocol_error"] = str(iter_proto_err)
                if getattr(stream_iter, "id_unstable", False):
                    meta["id_unstable"] = True
                if getattr(stream_iter, "choice_count_invalid", False):
                    meta["choice_count_invalid"] = True
                iter_resp_id = getattr(stream_iter, "response_id", None)
                if iter_resp_id and meta.get("response_id") is None:
                    meta["response_id"] = str(iter_resp_id)
                close_fn = getattr(stream_iter, "close", None)
                if callable(close_fn):
                    try:
                        close_fn()
                    except Exception:  # noqa: BLE001
                        pass
                meta["stream_done_t"] = time.perf_counter()
                done_ev.set()
                out_q.put(None)  # sentinel

        th = threading.Thread(target=_producer, name=thread_name, daemon=True)
        th.start()
        return th

    def _start_lookahead_watcher(
        *,
        turn_idx: int,
        replies_now: int,
        prod_done: threading.Event,
        consumer_done: threading.Event,
        turn_failed_evt: threading.Event,
        abort_ev: threading.Event,
        stream_meta_cur: dict[str, Any],
        parser_cur: StreamingToolCallParser,
        post_open_evt: threading.Event,
        post_close_evt: threading.Event,
        lookahead_state: dict[str, Any],
    ) -> threading.Thread:
        def _lookahead_watcher() -> None:
            # Wait for Turn k's SSE stream to finish while consumer is still executing motion
            while not prod_done.is_set():
                if consumer_done.is_set() or turn_failed_evt.is_set() or steering.has_pending():
                    return
                prod_done.wait(timeout=0.02)
            if (
                consumer_done.is_set()
                or turn_failed_evt.is_set()
                or abort_ev.is_set()
                or stream_meta_cur["error"] is not None
                or parser_cur.truncated
                or steering.has_pending()
            ):
                return
            if any(tc.name == "finish" for tc in parser_cur.tool_calls):
                return
            if max_replies is not None and (replies_now + 1) >= max_replies:
                return

            full_raw = parser_cur.raw_text
            py_code = "\n".join(
                str(tc.arguments.get("code") or "")
                for tc in parser_cur.tool_calls
                if tc.name == "python"
            ) or full_raw
            if not has_motion_call(py_code):
                return
            cell_has_open = has_grasp_open(py_code)
            cell_has_close = has_grasp_close(py_code)
            if not (cell_has_open or cell_has_close):
                return

            la_phase = ""
            close_arm: str | None = None
            open_arm: str | None = None
            if cell_has_open:
                while not post_open_evt.is_set():
                    if (
                        consumer_done.is_set()
                        or turn_failed_evt.is_set()
                        or steering.has_pending()
                    ):
                        return
                    post_open_evt.wait(timeout=0.02)
                # Let released object settle briefly while arm retreats upward
                settle_end = time.perf_counter() + max(0.0, float(cfg.lookahead_settle_s))
                while time.perf_counter() < settle_end:
                    if (
                        consumer_done.is_set()
                        or turn_failed_evt.is_set()
                        or steering.has_pending()
                    ):
                        return
                    time.sleep(min(0.02, max(0.0, settle_end - time.perf_counter())))
                open_arm = lookahead_state.get("open_arm")
                la_phase = "post_open"
            else:
                while not post_close_evt.is_set():
                    if (
                        consumer_done.is_set()
                        or turn_failed_evt.is_set()
                        or steering.has_pending()
                    ):
                        return
                    post_close_evt.wait(timeout=0.02)
                close_opening = lookahead_state.get("close_opening")
                if (
                    close_opening is None
                    or float(close_opening) < float(cfg.lookahead_min_grasp_opening)
                ):
                    return
                close_arm = lookahead_state.get("close_arm")
                la_phase = "post_close"

            if (
                consumer_done.is_set()
                or turn_failed_evt.is_set()
                or steering.has_pending()
                or remaining() <= 0
                or over()
            ):
                return

            live_img = _capture_lookahead_image(robo, sim_lock, cfg)
            fg_now = _read_gripper_opening(robo, close_arm if la_phase == "post_close" else open_arm)
            fg_txt = f"{fg_now:.3f}" if fg_now is not None else "n/a"
            if la_phase == "post_open":
                phase_hint = (
                    f"Object released (gripper={fg_txt}) and arm retreating upward cleanly."
                )
            else:
                phase_hint = (
                    f"Grasp closed on object (gripper={fg_txt}) and arm lifting cleanly."
                )
            spec_note = (
                f"[IN-FLIGHT LIVE OBS t={time.perf_counter() - started:.2f}s] {phase_hint} "
                "Inspect the live head image: if the task instruction is completely satisfied, "
                "call `finish(status='success')`; otherwise execute the next required step concisely."
            )
            spec_imgs = [live_img] if live_img is not None else []
            spec_obs_results: list[tuple[str, list[tuple[str, bytes]]]] = [
                (spec_note, spec_imgs)
            ]
            spec_assistant = history_fields(full_raw, thinking=thinking)
            spec_user_content = observation_parts(
                spec_obs_results,
                lambda img: _image_part_mime(img[1], _mime_of(img[1])),
            )
            spec_messages = list(transcript.messages) + [
                spec_assistant,
                {"role": "user", "content": spec_user_content},
            ]
            if kv_window.would_compact(spec_messages, last_prompt_tokens=last_prompt_tokens):
                return
            spec_body = _build_request_body(None, messages_override=spec_messages)
            spec_abort = threading.Event()
            spec_iter, spec_req_t0 = _open_stream(
                spec_body, spec_abort, is_speculative=True
            )
            if spec_iter is None:
                return
            if (
                consumer_done.is_set()
                or turn_failed_evt.is_set()
                or steering.has_pending()
                or over()
            ):
                spec_abort.set()
                try:
                    close_fn = getattr(spec_iter, "close", None)
                    if callable(close_fn):
                        close_fn()
                    else:
                        next(spec_iter, None)
                except Exception:  # noqa: BLE001
                    pass
                return
            spec_parser = StreamingToolCallParser(thinking=thinking)
            spec_ev_q: queue.Queue[Any] = queue.Queue()
            spec_meta: dict[str, Any] = {
                "usage": None,
                "finish_reason": None,
                "pyrua_timing": None,
                "error": None,
                "stream_done_t": None,
                "ttft_t": None,
                "prefetch_errors": [],
            }
            spec_prod_done = threading.Event()
            spec_prod_thread = _start_producer(
                spec_iter,
                spec_abort,
                spec_parser,
                spec_ev_q,
                spec_meta,
                spec_prod_done,
                thread_name=f"skydive-sse-spec-{turn_idx + 1}",
                allow_prefetch=False,
            )
            lookahead_state["spec"] = _SpeculativeTurn(
                parser=spec_parser,
                ev_q=spec_ev_q,
                stream_meta=spec_meta,
                abort_stream=spec_abort,
                prod_thread=spec_prod_thread,
                prod_done=spec_prod_done,
                req_t0=spec_req_t0,
                obs_results=spec_obs_results,
                phase=la_phase,
                close_arm=close_arm,
                open_arm=open_arm,
            )

        th = threading.Thread(
            target=_lookahead_watcher,
            name=f"skydive-lookahead-{turn_idx}",
            daemon=True,
        )
        th.start()
        return th

    def _exec_chunk(
        session: Any,
        code_block: str,
        n_stmts: int,
        *,
        clock: TurnClock,
        failed_ev: threading.Event,
        abort_ev: threading.Event,
        la_state: dict[str, Any],
        open_ev: threading.Event,
        close_ev: threading.Event,
    ) -> tuple[bool, bool, bool, str, bool]:
        """Execute one statement/coalesced block; returns (ok, had_exc, did_abort, aborted_code, should_break)."""
        with sim_lock:
            ok_continue = session.execute_statement(code_block)
        clock.statements_executed += n_stmts
        if not ok_continue:
            failed_ev.set()
            exc_hit = bool(session.exception_text)
            if session.preempted_event is not None:
                clock.preempted_reason = session.preempted_event.kind
            aborted_code = "".join(session.executed_chunks)
            # Always hard-abort HTTP stream on true preemption / steering / stop;
            # for ordinary single-turn Python exceptions (e.g. NameError), let the
            # remaining tail of the short stream drain cleanly without executing
            # further statements so hybrid Mamba-SSM RadixCache commits cleanly!
            is_real_preempt = (
                session.preempted_event is not None
                or steering.has_pending()
                or over()
            )
            did_abort = False
            if cfg.enable_stream_abort and is_real_preempt:
                did_abort = True
                abort_ev.set()
                return False, exc_hit, did_abort, aborted_code, True
            if not is_real_preempt:
                return False, exc_hit, False, aborted_code, False
            return False, exc_hit, did_abort, aborted_code, True
        if cfg.enable_cross_turn_lookahead:
            if has_grasp_open(code_block):
                la_state["open_arm"] = extract_gripper_arm(code_block)
                open_ev.set()
            if has_grasp_close(code_block):
                c_arm = extract_gripper_arm(code_block)
                la_state["close_arm"] = c_arm
                la_state["close_opening"] = _read_gripper_opening(robo, c_arm)
                close_ev.set()
        return True, False, False, "", False

    promoted_lookahead: _SpeculativeTurn | None = None
    just_preempted = False

    def _cancel_spec(spec: _SpeculativeTurn | None, reason: str | None = None) -> None:
        if spec is None:
            return
        spec.abort_stream.set()
        spec.prod_thread.join(timeout=1.5)
        if reason is not None:
            telemetry.lookahead_revokes += 1
            telemetry.lookahead_revoke_reasons.append(reason)
            event("lookahead_revoke", phase=spec.phase, reasons=[reason])

    def _append_notice_to_last_user(
        notice_text: str, extra_imgs: list[tuple[str, bytes]]
    ) -> None:
        """Append text (+ optional images) to the latest user message, preserving role alternation
        and Qwen ``<tool_response>...</tool_response>`` wrapping when appending to an observation."""
        if is_openai_tools:
            transcript.add({"role": "user", "content": notice_text}, extra_imgs)
            return
        if transcript.messages and transcript.messages[-1].get("role") == "user":
            # When appending to a Qwen <tool_response> observation, wrap the appended notice
            # as a second <tool_response>...</tool_response> block so the message still starts
            # with <tool_response> and ends with </tool_response> (required by Qwen template
            # and hosted PyRUA-Coder API format guard).
            last_content = transcript.messages[-1]["content"]
            last_is_tool_obs = len(transcript.messages) > 1
            if last_is_tool_obs:
                sent_extra = observation_parts(
                    [(notice_text, extra_imgs)],
                    lambda img: transcript._make_image_part(img[1]),
                )
                if sent_extra and sent_extra[0].get("type") == "text":
                    sent_extra[0] = {
                        "type": "text",
                        "text": "\n" + str(sent_extra[0].get("text", "")),
                    }
                if isinstance(last_content, list):
                    last_content.extend(sent_extra)
                else:
                    transcript.messages[-1]["content"] = [
                        {"type": "text", "text": str(last_content)},
                        *sent_extra,
                    ]

                rec_extra = observation_parts(
                    [(notice_text, extra_imgs)],
                    lambda img: {
                        "type": "image_ref",
                        "image_ref": transcript._save_image(img[1], img[0]),
                    },
                )
                if rec_extra and rec_extra[0].get("type") == "text":
                    rec_extra[0] = {
                        "type": "text",
                        "text": "\n" + str(rec_extra[0].get("text", "")),
                    }
                last_rec = transcript.recorded[-1]["content"]
                if isinstance(last_rec, list):
                    last_rec.extend(rec_extra)
                else:
                    transcript.recorded[-1]["content"] = [
                        {"type": "text", "text": str(last_rec)},
                        *rec_extra,
                    ]
                return

            if isinstance(last_content, list):
                last_content.append({"type": "text", "text": "\n" + notice_text})
                for _name, img_bytes in extra_imgs:
                    last_content.append(transcript._make_image_part(img_bytes))
            elif extra_imgs:
                parts = [{"type": "text", "text": str(last_content) + "\n" + notice_text}]
                for _name, img_bytes in extra_imgs:
                    parts.append(transcript._make_image_part(img_bytes))
                transcript.messages[-1]["content"] = parts
            else:
                transcript.messages[-1]["content"] = str(last_content) + "\n" + notice_text

            last_rec = transcript.recorded[-1]["content"]
            if isinstance(last_rec, list):
                last_rec.append({"type": "text", "text": "\n" + notice_text})
                for name, img_bytes in extra_imgs:
                    last_rec.append(
                        {"type": "image_ref", "image_ref": transcript._save_image(img_bytes, name)}
                    )
            elif extra_imgs:
                rec_parts: list[dict[str, Any]] = [
                    {"type": "text", "text": str(last_rec) + "\n" + notice_text}
                ]
                for name, img_bytes in extra_imgs:
                    rec_parts.append(
                        {"type": "image_ref", "image_ref": transcript._save_image(img_bytes, name)}
                    )
                transcript.recorded[-1]["content"] = rec_parts
            else:
                transcript.recorded[-1]["content"] = str(last_rec) + "\n" + notice_text
        else:
            transcript.add_observation([(notice_text, extra_imgs)])

    try:
        while True:
            if remaining() <= 0:
                status, returncode = "timeout", None
                break
            if over():
                break
            if arm_toolkit.finish is None and (
                arm_toolkit.turn_budget_exhausted or (robot_over is not None and robot_over())
            ):
                if post_budget_replies <= 0:
                    break
                post_budget_replies -= 1
            if max_replies is not None and replies >= max_replies:
                max_turns_hit = True
                warnings.append(f"the episode reached its cap of {max_replies} model replies")
                break

            # If a safety hazard was active from the previous preemption, hold the ReleaseGate
            # until the workspace clears (0 mm/s hold), then notify the model so it resumes cleanly.
            if gate.hazard_active:
                cleared = False
                tk_h = getattr(getattr(robo, "_backend", None), "_toolkit", None) if robo is not None else None
                sess_h = getattr(tk_h, "session", None)
                scene_h = getattr(tk_h, "scene", None)
                if (
                    sess_h is not None
                    and scene_h is not None
                    and controller.hand_safety is not None
                    and controller.hand_safety.active
                    and cfg.visual_hand_auto_resume
                ):
                    import numpy as _np

                    # Keep robot strictly frozen (0 mm/s zero OSC command) while advancing sim until hand leaves
                    hold_action = _np.zeros(7, dtype=float)
                    for _ in range(120):
                        if not gate.hazard_active or scene_h.over() or remaining() <= 2.0:
                            break
                        scene_h.act(hold_action)
                        try:
                            v_h = sess_h.views()["cam_head"]
                            hres_w = controller.hand_safety.observe(
                                v_h.get("color"),
                                v_h.get("depth"),
                                robot_mask=scene_h.robot_pixels("cam_head"),
                            )
                            if hres_w.cleared:
                                gate.clear_hazard()
                                telemetry.record_reflex("human_hand_cleared")
                                cleared = True
                                break
                        except Exception:
                            break
                else:
                    cleared = gate.wait_until_clear(timeout_s=min(10.0, max(0.1, remaining())))
                if cleared or not gate.hazard_active:
                    steering.push_reflex(
                        "safety_cleared",
                        "Safety ReleaseGate cleared: workspace is now safe; resume the task.",
                    )

            # Wait for any in-flight Phase-2 bilingual voice ASR transcript before draining
            steering.wait_pending_transcript(timeout_s=cfg.voice_asr_wait_timeout_s)
            pending_between = steering.drain()
            if pending_between:
                if promoted_lookahead is not None:
                    _cancel_spec(promoted_lookahead, "between_turn_interrupt")
                    promoted_lookahead = None
                if any(ev.kind in ("user_steer", "safety_stop") for ev in pending_between):
                    controller.tracker.clear()
                just_preempted = True
                steer_lines = [f"[{ev.kind}] {ev.message}" for ev in pending_between]
                extra_imgs: list[tuple[str, bytes]] = []
                if robo is not None and cfg.auto_attach_head_on_preempt:
                    try:
                        extra_imgs.append(("cam_head.png", robo.artifact("cam_head.png")))
                    except Exception:
                        pass
                notice = json.dumps(
                    {
                        "live_interrupt": steer_lines,
                        "note": "New live steering/interruption received; adapt immediately.",
                    },
                    ensure_ascii=False,
                )
                _append_notice_to_last_user(notice, extra_imgs)
                event("between_turn_interrupt", events=steer_lines)

            # Hysteresis KV vision compaction (defer when consuming an already-promoted lookahead
            # stream so its conditioned prefix stays byte-exact)
            compacted_this_turn = False
            if promoted_lookahead is None:
                compacted_this_turn = transcript.maybe_compact(last_prompt_tokens)
                if compacted_this_turn:
                    telemetry.kv_compactions += 1
                    event("kv_compaction", messages=len(transcript.messages))

            turn_idx = replies + 1
            turn_clock = TurnClock(turn=turn_idx, started_t=time.perf_counter())
            turn_clock.kv_compacted = compacted_this_turn

            sam3_before = (
                installed_hooks.sam3_wrapper.stats()
                if installed_hooks and installed_hooks.sam3_wrapper
                else {"calls": 0, "cache_hits": 0, "prefetch_issued": 0, "prefetch_hits": 0}
            )

            openai_parser: OpenAIToolCallStreamParser | None = None
            used_reuse_delta = False
            assistant_prefix = ""
            if promoted_lookahead is not None:
                spec_now = promoted_lookahead
                promoted_lookahead = None
                parser = spec_now.parser
                ev_q = spec_now.ev_q
                stream_meta = spec_now.stream_meta
                abort_stream = spec_now.abort_stream
                prod_thread = spec_now.prod_thread
                prod_done = spec_now.prod_done
                req_t0 = spec_now.req_t0
                turn_clock.used_lookahead = True
                just_preempted = False
            else:
                temp_override = safety.pop_temperature_override()
                assistant_prefix = (
                    ""
                    if (is_openai_tools or thinking)
                    else build_turn_prefill(
                        turn_idx,
                        just_preempted=just_preempted,
                        enable_assistant_prefill=cfg.enable_assistant_prefill,
                        prefill_turn0_locate=cfg.prefill_turn0_locate,
                    )
                )
                just_preempted = False
                turn_clock.used_prefill = bool(assistant_prefix)
                req_messages_snap = list(transcript.messages)
                full_body = _build_request_body(
                    temp_override,
                    messages_override=req_messages_snap,
                    assistant_prefix=assistant_prefix,
                )
                body = full_body
                fallback_body: dict[str, Any] | None = None
                fallback_state = {"used_fallback": False}
                if reuse_responses and not assistant_prefix:
                    full_body["store"] = True
                    if (
                        reuse_anchor is not None
                        and len(req_messages_snap) == reuse_anchor.n_msgs + 1
                        and req_messages_snap[-1].get("role") == "user"
                        and _messages_prefix_digest(req_messages_snap[: reuse_anchor.n_msgs])
                        == reuse_anchor.prefix_digest
                    ):
                        delta_body = _build_request_body(
                            temp_override,
                            messages_override=[req_messages_snap[-1]],
                            assistant_prefix="",
                        )
                        delta_body.pop("tools", None)
                        delta_body["previous_response_id"] = reuse_anchor.response_id
                        delta_body["store"] = True
                        body = delta_body
                        fallback_body = full_body
                        used_reuse_delta = True
                abort_stream = threading.Event()
                stream_iter, req_t0 = _open_stream(
                    body,
                    abort_stream,
                    fallback_body=fallback_body,
                    fallback_state=fallback_state,
                )
                if fallback_state["used_fallback"]:
                    used_reuse_delta = False
                if stream_iter is None:
                    if over():
                        pass
                    elif remaining() <= 0:
                        status, returncode = "timeout", None
                    else:
                        status, returncode = "error", 2
                    break
                if reuse_responses and not assistant_prefix:
                    if used_reuse_delta:
                        telemetry.reuse_delta_sent += 1
                    else:
                        telemetry.reuse_full_sent += 1

                # Producer-Consumer streaming execution!
                parser = StreamingToolCallParser(thinking=thinking) if not is_openai_tools else None
                openai_parser = (
                    OpenAIToolCallStreamParser(
                        request_id=requests, enable_streaming=cfg.enable_streaming_exec
                    )
                    if is_openai_tools
                    else None
                )
                ev_q = queue.Queue()
                stream_meta = {
                    "usage": None,
                    "finish_reason": None,
                    "pyrua_timing": None,
                    "error": None,
                    "protocol_error": None,
                    "response_id": None,
                    "seen_done": False,
                    "id_unstable": False,
                    "choice_count_invalid": False,
                    "stream_done_t": None,
                    "ttft_t": None,
                    "prefetch_errors": [],
                }
                if assistant_prefix and parser is not None:
                    seeded = parser.seed_prefix(assistant_prefix)
                    if cfg.enable_streaming_exec:
                        for pev in seeded:
                            if isinstance(pev, PrefetchHint):
                                try:
                                    _dispatch_prefetch(pev)
                                except Exception as exc:  # noqa: BLE001
                                    stream_meta["prefetch_errors"].append(
                                        f"{type(exc).__name__}: {exc}"
                                    )
                            else:
                                ev_q.put(pev)
                prod_done = threading.Event()
                prod_thread = _start_producer(
                    stream_iter,
                    abort_stream,
                    parser,
                    ev_q,
                    stream_meta,
                    prod_done,
                    thread_name=f"skydive-sse-{turn_idx}",
                    allow_prefetch=True,
                    openai_parser=openai_parser,
                )

            # Consumer (Robot) Loop: executes statements live as they arrive!
            active_session: Any = None
            active_call_index: int | None = None
            streamed_results: list[tuple[str, list[tuple[str, bytes]]]] = []
            streamed_call_meta: list[tuple[int, str, str | None]] = []
            non_streamed_calls: list[ToolCallEvent] = []
            executed_any_python = False
            executed_code_for_t2 = ""
            had_exception = False
            had_blocked = False
            had_motion_before = len(robo._ledger.records) if robo is not None else 0
            stream_aborted = False
            reply_halted = False
            aborted_executed_code = ""
            executed_only_code = ""
            # the python call left open when the reply was cut short, and how many calls ran whole
            aborted_call: int | None = None
            done_calls = 0
            refused_calls: set[int] = set()
            exec_started_t: float | None = None
            first_stmt_t: float | None = None

            def _cid_for(ci: int, explicit: str | None = None) -> str:
                if explicit:
                    return explicit
                if openai_parser is not None:
                    return openai_parser.call_id_for(ci)
                return f"call_{requests}_{ci}"

            # Cross-turn in-flight pipelined lookahead synchronization primitives
            consumer_done = threading.Event()
            turn_failed_evt = threading.Event()
            post_open_evt = threading.Event()
            post_close_evt = threading.Event()
            lookahead_state: dict[str, Any] = {
                "open_arm": None,
                "close_arm": None,
                "close_opening": None,
                "spec": None,
            }
            lookahead_thread: threading.Thread | None = None

            if (
                cfg.enable_cross_turn_lookahead
                and cfg.enable_streaming_exec
                and not is_openai_tools
                and parser is not None
                and not over()
            ):
                lookahead_thread = _start_lookahead_watcher(
                    turn_idx=turn_idx,
                    replies_now=replies,
                    prod_done=prod_done,
                    consumer_done=consumer_done,
                    turn_failed_evt=turn_failed_evt,
                    abort_ev=abort_stream,
                    stream_meta_cur=stream_meta,
                    parser_cur=parser,
                    post_open_evt=post_open_evt,
                    post_close_evt=post_close_evt,
                    lookahead_state=lookahead_state,
                )

            coalesce_buf: list[StatementChunk] = []

            # Deadline watchdog timer for the whole turn
            turn_timer: threading.Timer | None = None
            left_s = remaining()
            if on_timeout is not None and left_s > 0:
                turn_timer = threading.Timer(left_s, stop_once)
                turn_timer.daemon = True
                turn_timer.start()

            try:
                while True:
                    # Short timeout poll so we react to steering even while waiting for tokens!
                    try:
                        item = ev_q.get(timeout=0.025)
                    except queue.Empty:
                        # Live steering preemption DURING LLM decoding (before any tool runs!)
                        if cfg.enable_steering_preemption and steering.has_pending() and cfg.enable_stream_abort:
                            stream_aborted = True
                            reply_halted = True
                            turn_failed_evt.set()
                            abort_stream.set()
                            controller.tracker.clear()
                            if active_session is not None and not active_session.aborted:
                                active_session.preempted_event = steering.peek()
                                active_session.aborted = True
                            break
                        if remaining() <= 0 or over():
                            reply_halted = True
                            turn_failed_evt.set()
                            abort_stream.set()
                            break
                        continue

                    if item is None:
                        if (
                            not reply_halted
                            and coalesce_buf
                            and active_session is not None
                            and active_call_index not in refused_calls
                        ):
                            merged = "".join(c.code for c in coalesce_buf)
                            n_stmts = len(coalesce_buf)
                            coalesce_buf.clear()
                            executed_any_python = True
                            ok_c, exc_c, ab_c, ab_code, _brk = _exec_chunk(
                                active_session,
                                merged,
                                n_stmts,
                                clock=turn_clock,
                                failed_ev=turn_failed_evt,
                                abort_ev=abort_stream,
                                la_state=lookahead_state,
                                open_ev=post_open_evt,
                                close_ev=post_close_evt,
                            )
                            if not ok_c:
                                reply_halted = True
                                had_exception = had_exception or exc_c
                                stream_aborted = stream_aborted or ab_c
                                aborted_executed_code = ab_code
                        coalesce_buf.clear()
                        break

                    if isinstance(item, StatementChunk):
                        if reply_halted or item.call_index in refused_calls:
                            continue  # reply halted or rest of a cell the call budget refused
                        turn_clock.statements_streamed += 1
                        if first_stmt_t is None:
                            first_stmt_t = time.perf_counter()
                        if active_session is None or active_call_index != item.call_index:
                            if coalesce_buf and active_session is not None and active_call_index not in refused_calls:
                                merged = "".join(c.code for c in coalesce_buf)
                                n_stmts = len(coalesce_buf)
                                coalesce_buf.clear()
                                executed_any_python = True
                                ok_c, exc_c, ab_c, ab_code, should_break = _exec_chunk(
                                    active_session,
                                    merged,
                                    n_stmts,
                                    clock=turn_clock,
                                    failed_ev=turn_failed_evt,
                                    abort_ev=abort_stream,
                                    la_state=lookahead_state,
                                    open_ev=post_open_evt,
                                    close_ev=post_close_evt,
                                )
                                if not ok_c:
                                    reply_halted = True
                                    had_exception = had_exception or exc_c
                                    stream_aborted = stream_aborted or ab_c
                                    aborted_executed_code = ab_code
                                    if should_break:
                                        break
                                    if active_call_index is not None:
                                        refused_calls.add(active_call_index)
                                    continue
                            # Finalize previous streamed python call if there were multiple in one reply
                            if active_session is not None:
                                prev_ci = active_call_index if active_call_index is not None else 0
                                prev_code = "".join(active_session.executed_chunks)
                                with sim_lock:
                                    res_prev = active_session.finalize(prev_code)
                                streamed_results.append(_pack_result(res_prev))
                                streamed_call_meta.append((prev_ci, _cid_for(prev_ci), prev_code))
                                active_session = None
                            active_call_index = item.call_index
                            tool_calls["python"] = tool_calls.get("python", 0) + 1
                            active_session, refused = begin_streaming_cell(
                                arm_toolkit, safety, controller, cfg
                            )
                            if refused is not None:
                                streamed_results.append(_pack_result(refused))
                                streamed_call_meta.append(
                                    (item.call_index, _cid_for(item.call_index), item.code)
                                )
                                refused_calls.add(item.call_index)
                                # the transcript keeps the refused call (closed after this statement)
                                aborted_call, aborted_executed_code = item.call_index, item.code
                                reply_halted = True
                                turn_failed_evt.set()
                                if cfg.enable_stream_abort:
                                    stream_aborted = True
                                    abort_stream.set()
                                    break
                                continue
                            if exec_started_t is None:
                                exec_started_t = time.perf_counter()
                                telemetry.mark_first_action()
                                turn_clock.first_action_s = exec_started_t - req_t0

                        if cfg.coalesce_pure_python_stmts:
                            coalesce_buf.append(item)
                            if (
                                is_dispatch_trigger(item.code)
                                or item.is_final
                                or steering.has_pending()
                            ):
                                merged = "".join(c.code for c in coalesce_buf)
                                n_stmts = len(coalesce_buf)
                                coalesce_buf.clear()
                                executed_any_python = True
                                ok_c, exc_c, ab_c, ab_code, should_break = _exec_chunk(
                                    active_session,
                                    merged,
                                    n_stmts,
                                    clock=turn_clock,
                                    failed_ev=turn_failed_evt,
                                    abort_ev=abort_stream,
                                    la_state=lookahead_state,
                                    open_ev=post_open_evt,
                                    close_ev=post_close_evt,
                                )
                                if not ok_c:
                                    reply_halted = True
                                    had_exception = had_exception or exc_c
                                    stream_aborted = stream_aborted or ab_c
                                    aborted_executed_code = ab_code
                                    if should_break:
                                        break
                                    refused_calls.add(item.call_index)
                                    continue
                        else:
                            executed_any_python = True
                            ok_c, exc_c, ab_c, ab_code, should_break = _exec_chunk(
                                active_session,
                                item.code,
                                1,
                                clock=turn_clock,
                                failed_ev=turn_failed_evt,
                                abort_ev=abort_stream,
                                la_state=lookahead_state,
                                open_ev=post_open_evt,
                                close_ev=post_close_evt,
                            )
                            if not ok_c:
                                reply_halted = True
                                had_exception = had_exception or exc_c
                                stream_aborted = stream_aborted or ab_c
                                aborted_executed_code = ab_code
                                if should_break:
                                    break
                                refused_calls.add(item.call_index)
                                continue

                    elif isinstance(item, ToolCallEvent):
                        if reply_halted:
                            continue  # earlier cell failed/halted; suppress all trailing calls in this reply
                        if item.streamed and active_session is not None and item.call_index == active_call_index:
                            if coalesce_buf and item.call_index not in refused_calls:
                                merged = "".join(c.code for c in coalesce_buf)
                                n_stmts = len(coalesce_buf)
                                coalesce_buf.clear()
                                executed_any_python = True
                                ok_c, exc_c, ab_c, ab_code, should_break = _exec_chunk(
                                    active_session,
                                    merged,
                                    n_stmts,
                                    clock=turn_clock,
                                    failed_ev=turn_failed_evt,
                                    abort_ev=abort_stream,
                                    la_state=lookahead_state,
                                    open_ev=post_open_evt,
                                    close_ev=post_close_evt,
                                )
                                if not ok_c:
                                    reply_halted = True
                                    had_exception = had_exception or exc_c
                                    stream_aborted = stream_aborted or ab_c
                                    aborted_executed_code = ab_code
                                    if should_break:
                                        break
                                    refused_calls.add(item.call_index)
                                    continue
                            else:
                                coalesce_buf.clear()
                            # Clean finish of streamed python cell!
                            full_code = item.arguments.get("code", "")
                            executed_code_for_t2 += ("\n" if executed_code_for_t2 else "") + full_code
                            with sim_lock:
                                res = active_session.finalize(full_code)
                            had_blocked = had_blocked or active_session.had_blocked
                            had_exception = had_exception or (active_session.exception_text is not None)
                            streamed_results.append(_pack_result(res))
                            streamed_call_meta.append(
                                (item.call_index, _cid_for(item.call_index, item.call_id), None)
                            )
                            tool_requests.append(
                                {
                                    "request": requests,
                                    "tool": "python",
                                    "elapsed_s": round(time.perf_counter() - active_session.started, 3),
                                }
                            )
                            event(
                                "tool",
                                tool="python",
                                call_id=_cid_for(item.call_index, item.call_id),
                                elapsed_s=round(time.perf_counter() - active_session.started, 3),
                                ok="error" not in res.result,
                                images=len(res.images),
                                streamed_stmts=len(active_session.executed_chunks),
                                terminated=arm_toolkit.robo._reported_success(),
                            )
                            active_session = None
                            active_call_index = None
                            done_calls = item.call_index + 1
                        elif item.streamed and active_session is None and item.call_index not in refused_calls:
                            # Empty or comment-only streamed python cell (0 StatementChunks emitted)
                            non_streamed_calls.append(item)
                        elif not item.streamed:
                            non_streamed_calls.append(item)

                # Wait briefly for producer thread to close HTTP cleanly
                prod_thread.join(timeout=2.0)

                # Finalize any still-open streamed python session (e.g. aborted or halted mid-stream!)
                parser_truncated = bool(
                    openai_parser.truncated if openai_parser is not None else (parser.truncated if parser is not None else False)
                )
                if active_session is not None:
                    exec_code = "".join(active_session.executed_chunks)
                    aborted_call = active_call_index
                    executed_only_code = exec_code
                    aborted_executed_code = exec_code + active_session.failed_chunk
                    executed_code_for_t2 += ("\n" if executed_code_for_t2 else "") + exec_code
                    with sim_lock:
                        res = active_session.finalize(exec_code)
                    if parser_truncated:
                        res.result["truncated"] = (
                            "the reply ended inside this cell (max_tokens): only the statements "
                            "above ran; the unfinished rest did not"
                        )
                    had_blocked = had_blocked or active_session.had_blocked
                    had_exception = had_exception or (active_session.exception_text is not None)
                    streamed_results.append(_pack_result(res))
                    open_ci = aborted_call if aborted_call is not None else 0
                    streamed_call_meta.append(
                        (open_ci, _cid_for(open_ci), aborted_executed_code)
                    )
                    tool_requests.append(
                        {
                            "request": requests,
                            "tool": "python",
                            "elapsed_s": round(time.perf_counter() - active_session.started, 3),
                        }
                    )
                    event(
                        "tool",
                        tool="python",
                        call_id=_cid_for(open_ci),
                        elapsed_s=round(time.perf_counter() - active_session.started, 3),
                        ok="error" not in res.result,
                        images=len(res.images),
                        streamed_stmts=len(active_session.executed_chunks),
                        preempted=active_session.preempted_event.kind
                        if active_session.preempted_event
                        else None,
                        terminated=arm_toolkit.robo._reported_success(),
                    )
                    active_session = None
            finally:
                consumer_done.set()
                if lookahead_thread is not None:
                    lookahead_thread.join(timeout=2.0)
                if turn_timer is not None:
                    turn_timer.cancel()

            spec_candidate: _SpeculativeTurn | None = lookahead_state.get("spec")

            for problem in stream_meta["prefetch_errors"]:
                event("prefetch_error", error=problem)
            if stream_meta["error"] is not None:
                if spec_candidate is not None:
                    _cancel_spec(spec_candidate, "parent_stream_error")
                    spec_candidate = None
                message = f"request {requests}: the stream broke: {stream_meta['error']}"
                if not executed_any_python and not streamed_results:
                    # Nothing ran: retry the request, as a failed request is retried
                    stream_failures += 1
                    event("request", attempt=stream_failures, status_code=200, ok=False, error=message)
                    if stream_failures > retries:
                        errors.append(message)
                        status, returncode = "error", 2
                        break
                    warnings.append(message)
                    wait(max(0.0, min(60.0, 2.0 * stream_failures, remaining())))
                    continue
                warnings.append(message)
            stream_failures = 0

            stream_done_t = stream_meta["stream_done_t"] or time.perf_counter()
            exec_done_t = time.perf_counter()
            stream_latency = stream_done_t - req_t0
            request_latency.append(round(stream_latency, 3))
            timing = _api_timing({"pyrua_timing": stream_meta["pyrua_timing"]}, stream_latency)
            if timing is not None:
                api_timing.append(timing)

            # Usage accounting
            usage = _usage_fields(stream_meta["usage"])
            if usage["prompt"] > 0:
                last_prompt_tokens = usage["prompt"]
            for key in totals:
                totals[key] += usage[key]
            request_profile.append(totals["prompt"])
            replies += 1
            finish_reasons.append(stream_meta["finish_reason"])

            event(
                "request",
                attempt=1,
                status_code=200,
                latency_s=round(stream_latency, 3),
                ttft_s=round(stream_meta["ttft_t"] - req_t0, 4) if stream_meta["ttft_t"] else None,
                messages=len(transcript.messages),
                ok=True,
                stream_aborted=stream_aborted,
                used_lookahead=turn_clock.used_lookahead,
                used_prefill=turn_clock.used_prefill,
                used_reuse_delta=used_reuse_delta,
                error=stream_meta["error"],
                **({"timing": timing} if timing else {}),
            )

            all_results: list[tuple[str, list[tuple[str, bytes]]]] = list(streamed_results)
            all_call_meta: list[tuple[int, str, str | None]] = list(streamed_call_meta)
            malformed = 0
            preempt_user_notice: tuple[str, list[tuple[str, bytes]]] | None = None

            if is_openai_tools:
                assert openai_parser is not None
                # Execute non-streamed calls (e.g. `finish`, empty python cells, or all calls when
                # enable_streaming_exec=False ablation is active)
                if not stream_aborted and not reply_halted:
                    for ev_call in non_streamed_calls:
                        name = ev_call.name
                        cid = _cid_for(ev_call.call_index, ev_call.call_id)
                        tool_calls[name] = tool_calls.get(name, 0) + 1
                        t0 = time.perf_counter()
                        if ev_call.parse_error:
                            malformed += 1
                            res = ArmResult({"error": ev_call.parse_error})
                        else:
                            if turn_clock.first_action_s is None:
                                turn_clock.first_action_s = t0 - req_t0
                                telemetry.mark_first_action()
                            if name == "python" and isinstance(ev_call.arguments.get("code"), str):
                                code_str = ev_call.arguments["code"]
                                sess, refused = begin_streaming_cell(
                                    arm_toolkit, safety, controller, cfg
                                )
                                if refused is not None:
                                    res = refused
                                else:
                                    assert sess is not None
                                    if code_str.strip():
                                        sess.execute_statement(code_str)
                                    if sess.preempted_event is not None:
                                        turn_clock.preempted_reason = sess.preempted_event.kind
                                    res = sess.finalize(code_str)
                                    had_blocked = had_blocked or sess.had_blocked
                                    had_exception = had_exception or (sess.exception_text is not None)
                                    executed_code_for_t2 += (
                                        ("\n" if executed_code_for_t2 else "") + code_str
                                    )
                            else:
                                res = _execute_with_deadline(
                                    arm_toolkit, name, dict(ev_call.arguments), remaining(), stop_once
                                )
                        tool_requests.append(
                            {
                                "request": requests,
                                "tool": name,
                                "elapsed_s": round(time.perf_counter() - t0, 3),
                            }
                        )
                        all_results.append(_pack_result(res))
                        all_call_meta.append((ev_call.call_index, cid, None))
                        event(
                            "tool",
                            tool=name,
                            call_id=cid,
                            elapsed_s=round(time.perf_counter() - t0, 3),
                            ok="error" not in res.result,
                            images=len(res.images),
                            terminated=arm_toolkit.robo._reported_success(),
                        )

                # Wait for any in-flight Phase-2 bilingual voice ASR transcript before draining
                # (before committing assistant message so mid-thinking preemption never emits
                # an empty assistant message or orphan tool message!)
                steering.wait_pending_transcript(timeout_s=cfg.voice_asr_wait_timeout_s)
                drained_events = steering.drain()
                if drained_events:
                    if any(ev.kind in ("user_steer", "safety_stop") for ev in drained_events):
                        controller.tracker.clear()
                    just_preempted = True
                if drained_events and all_results:
                    last_txt, last_imgs = all_results[-1]
                    try:
                        parsed_json = json.loads(last_txt)
                        if isinstance(parsed_json, dict):
                            steer_msgs = [
                                f"[{ev.kind}] {ev.message}"
                                for ev in drained_events
                                if ev.kind == "user_steer"
                            ]
                            if steer_msgs:
                                parsed_json["steering_update"] = steer_msgs
                            resolved_voice = next(
                                (ev for ev in drained_events if ev.data.get("transcript_resolved")),
                                None,
                            )
                            if "preempted" not in parsed_json:
                                parsed_json["preempted"] = {
                                    "kind": drained_events[0].kind,
                                    "message": drained_events[0].message,
                                }
                            elif resolved_voice is not None and isinstance(parsed_json["preempted"], dict):
                                parsed_json["preempted"]["message"] = resolved_voice.message
                            all_results[-1] = (
                                json.dumps(parsed_json, indent=2, ensure_ascii=False, default=str),
                                last_imgs,
                            )
                    except ValueError:
                        pass
                elif drained_events and not all_results:
                    preempt_imgs: list[tuple[str, bytes]] = []
                    if robo is not None and cfg.auto_attach_head_on_preempt:
                        try:
                            preempt_imgs.append(("cam_head.png", robo.artifact("cam_head.png")))
                        except Exception:
                            pass
                    payload_preempt: dict[str, Any] = {
                        "preempted": {
                            "kind": drained_events[0].kind,
                            "message": drained_events[0].message,
                        },
                        "steering_update": [f"[{e.kind}] {e.message}" for e in drained_events],
                    }
                    if robo is not None:
                        sp = get_compact_state_projection(robo, time.perf_counter() - started)
                        if sp:
                            payload_preempt["state"] = sp
                    preempt_user_notice = (
                        json.dumps(payload_preempt, indent=2, ensure_ascii=False),
                        preempt_imgs,
                    )

                # Commit exact 1:1 OpenAI assistant message
                committed_tcs = openai_parser.build_committed_tool_calls(all_call_meta)
                visible = openai_parser.content_text
                reasoning_txt = openai_parser.reasoning_text.strip()
                assistant: dict[str, Any] = {
                    "role": "assistant",
                    "content": visible if visible else (
                        None if committed_tcs else (
                            "[Interrupted by live event before tool call]"
                            if preempt_user_notice is not None
                            else ""
                        )
                    ),
                }
                if committed_tcs:
                    assistant["tool_calls"] = committed_tcs
                recorded = dict(assistant)
                if reasoning_txt:
                    recorded["reasoning_content"] = reasoning_txt
                if stream_aborted:
                    recorded["stream_aborted"] = True
                transcript.messages.append(assistant)
                transcript.recorded.append(recorded)
                if visible:
                    last_text = visible
                parsed_calls = committed_tcs
                event(
                    "assistant",
                    tool_calls=[c.get("function", {}).get("name") for c in committed_tcs],
                    text_chars=len(visible),
                    reasoning_chars=len(reasoning_txt),
                    finish_reason=stream_meta["finish_reason"],
                    stream_aborted=stream_aborted,
                    usage=usage,
                )
            else:
                assert parser is not None
                # Reconstruct exact assistant transcript entry (transactional!).
                # If the stream already completed cleanly (`finish_reason == "stop"`) and
                # preemption happened post-decode during physical motion, preserving `raw_text`
                # verbatim keeps hybrid GDN/Mamba RadixCache checkpoints aligned while reporting
                # the exact executed vs skipped statements in `<tool_response>`.
                raw_text = parser.raw_text
                stream_completed_cleanly = (
                    stream_meta["finish_reason"] == "stop"
                    and bool(stream_meta.get("seen_done", False))
                    and not parser.truncated
                    and stream_meta["error"] is None
                    and stream_meta.get("protocol_error") is None
                    and bool(raw_text)
                )
                need_truncation = (
                    stream_aborted
                    or parser.truncated
                    or stream_meta["error"] is not None
                    or aborted_call is not None
                )
                preserved_completed_prefix = (
                    cfg.preserve_completed_prefix_on_preempt
                    and need_truncation
                    and stream_completed_cleanly
                    and (stream_aborted or aborted_call is not None)
                )
                if need_truncation and not preserved_completed_prefix:
                    # Only what ran goes into the history: the open cell closed after its executed
                    # statements, calls that never started cut off
                    committed_text = parser.committed_text(aborted_call, aborted_executed_code, done_calls)
                else:
                    committed_text = raw_text

                parts = split_reply(committed_text, thinking=thinking)
                unclosed_think = thinking and not parts.closed
                visible = strip_thinking(committed_text, thinking=thinking)
                parsed_calls = parse_text_tool_calls(visible)
                assistant = history_fields(committed_text, thinking=thinking)
                recorded = dict(assistant)
                if parsed_calls:
                    recorded["tool_calls"] = parsed_calls
                if thinking and parts.reasoning.strip():
                    recorded["reasoning_content"] = parts.reasoning.strip()
                if unclosed_think:
                    recorded["think_closed"] = False
                if stream_aborted:
                    recorded["stream_aborted"] = True
                if preserved_completed_prefix:
                    recorded["preserved_completed_prefix"] = True

                transcript.messages.append(assistant)
                transcript.recorded.append(recorded)
                if visible:
                    last_text = visible

                if reuse_responses:
                    resp_id = stream_meta.get("response_id")
                    can_commit_anchor = (
                        bool(resp_id)
                        and not assistant_prefix
                        and not turn_clock.used_lookahead
                        and bool(stream_meta.get("seen_done", False))
                        and stream_meta.get("finish_reason") == "stop"
                        and stream_meta.get("error") is None
                        and stream_meta.get("protocol_error") is None
                        and not stream_meta.get("id_unstable", False)
                        and not stream_meta.get("choice_count_invalid", False)
                        and not parser.truncated
                        and committed_text == raw_text
                        and (not stream_aborted or preserved_completed_prefix)
                    )
                    if can_commit_anchor:
                        reuse_anchor = _ResponseAnchor(
                            response_id=str(resp_id),
                            n_msgs=len(transcript.messages),
                            prefix_digest=_messages_prefix_digest(transcript.messages),
                        )
                        telemetry.reuse_commit_count += 1
                    else:
                        reuse_anchor = None

                event(
                    "assistant",
                    tool_calls=[c.get("function", {}).get("name") for c in parsed_calls],
                    text_chars=len(visible),
                    reasoning_chars=len(parts.reasoning.strip()) if thinking else 0,
                    finish_reason=stream_meta["finish_reason"],
                    stream_aborted=stream_aborted,
                    preserved_completed_prefix=preserved_completed_prefix,
                    usage=usage,
                )

                # Non-streaming fallback path (when enable_streaming_exec=False) or non-streamed tools (finish, etc.)
                if not cfg.enable_streaming_exec:
                    for index, call in enumerate(parsed_calls):
                        function = call.get("function") or {}
                        name = function.get("name") or ""
                        tool_calls[name] = tool_calls.get(name, 0) + 1
                        arguments, problem = _parse_arguments(function.get("arguments"))
                        t0 = time.perf_counter()
                        if problem:
                            malformed += 1
                            res = ArmResult({"error": problem})
                        else:
                            if turn_clock.first_action_s is None:
                                turn_clock.first_action_s = t0 - req_t0
                                telemetry.mark_first_action()
                            if name == "python" and isinstance((arguments or {}).get("code"), str):
                                code_str = (arguments or {})["code"]
                                sess, refused = begin_streaming_cell(arm_toolkit, safety, controller, cfg)
                                if refused is not None:
                                    res = refused
                                else:
                                    assert sess is not None
                                    sess.execute_statement(code_str)
                                    if sess.preempted_event is not None:
                                        turn_clock.preempted_reason = sess.preempted_event.kind
                                    res = sess.finalize(code_str)
                                    had_blocked = had_blocked or sess.had_blocked
                                    had_exception = had_exception or (sess.exception_text is not None)
                                    executed_code_for_t2 += ("\n" if executed_code_for_t2 else "") + code_str
                            else:
                                res = _execute_with_deadline(
                                    arm_toolkit, name, arguments or {}, remaining(), stop_once
                                )
                        tool_requests.append(
                            {"request": requests, "tool": name, "elapsed_s": round(time.perf_counter() - t0, 3)}
                        )
                        all_results.append(_pack_result(res))
                else:
                    # Execute any non-streamed calls (e.g., `finish`, or fallback Hermes JSON calls)
                    if (
                        not stream_aborted
                        and not reply_halted
                        and not executed_any_python
                        and not non_streamed_calls
                        and parsed_calls
                    ):
                        # Model emitted JSON-format tool call instead of XML: execute cleanly!
                        for call in parsed_calls:
                            fn = call.get("function") or {}
                            name = fn.get("name") or ""
                            arguments, problem = _parse_arguments(fn.get("arguments"))
                            tool_calls[name] = tool_calls.get(name, 0) + 1
                            t0 = time.perf_counter()
                            if problem:
                                malformed += 1
                                res = ArmResult({"error": problem})
                            else:
                                res = _execute_with_deadline(
                                    arm_toolkit, name, arguments or {}, remaining(), stop_once
                                )
                            tool_requests.append(
                                {"request": requests, "tool": name, "elapsed_s": round(time.perf_counter() - t0, 3)}
                            )
                            all_results.append(_pack_result(res))
                    elif not stream_aborted and not reply_halted:
                        for ev_call in non_streamed_calls:
                            name = ev_call.name
                            args = dict(ev_call.arguments)
                            if name == "finish" and "status" not in args:
                                continue  # match qwen_layout REQUIRED_ARGUMENTS rule
                            tool_calls[name] = tool_calls.get(name, 0) + 1
                            t0 = time.perf_counter()
                            res = _execute_with_deadline(
                                arm_toolkit, name, args, remaining(), stop_once
                            )
                            tool_requests.append(
                                {"request": requests, "tool": name, "elapsed_s": round(time.perf_counter() - t0, 3)}
                            )
                            all_results.append(_pack_result(res))
                            event(
                                "tool",
                                tool=name,
                                elapsed_s=round(time.perf_counter() - t0, 3),
                                ok="error" not in res.result,
                                images=len(res.images),
                                terminated=arm_toolkit.robo._reported_success(),
                            )

                # Wait for any in-flight Phase-2 bilingual voice ASR transcript before draining
                steering.wait_pending_transcript(timeout_s=cfg.voice_asr_wait_timeout_s)
                drained_events = steering.drain()
                if any(ev.kind in ("user_steer", "safety_stop") for ev in drained_events):
                    controller.tracker.clear()
                if drained_events or preserved_completed_prefix:
                    just_preempted = True
                if preserved_completed_prefix and all_results:
                    last_txt, last_imgs = all_results[-1]
                    try:
                        parsed_json = json.loads(last_txt)
                        if isinstance(parsed_json, dict):
                            parsed_json["preempted_mid_cell"] = {
                                "executed_code": executed_only_code.strip(),
                                "unexecuted_tail_skipped": True,
                                "note": (
                                    "Preemption halted execution mid-cell. Only executed_code above ran; "
                                    "any remaining statements in the previous python block were NOT executed."
                                ),
                            }
                            all_results[-1] = (
                                json.dumps(parsed_json, indent=2, ensure_ascii=False, default=str),
                                last_imgs,
                            )
                    except ValueError:
                        pass
                if drained_events and all_results:
                    # Inject live steering/preemption info cleanly into the last tool response JSON
                    last_txt, last_imgs = all_results[-1]
                    try:
                        parsed_json = json.loads(last_txt)
                        if isinstance(parsed_json, dict):
                            steer_msgs = [
                                f"[{ev.kind}] {ev.message}"
                                for ev in drained_events
                                if ev.kind == "user_steer"
                            ]
                            if steer_msgs:
                                parsed_json["steering_update"] = steer_msgs
                            resolved_voice = next(
                                (ev for ev in drained_events if ev.data.get("transcript_resolved")),
                                None,
                            )
                            if "preempted" not in parsed_json:
                                parsed_json["preempted"] = {
                                    "kind": drained_events[0].kind,
                                    "message": drained_events[0].message,
                                }
                            elif resolved_voice is not None and isinstance(parsed_json["preempted"], dict):
                                # Replace Phase-1 placeholder with exact Phase-2 bilingual ASR text
                                parsed_json["preempted"]["message"] = resolved_voice.message
                            all_results[-1] = (
                                json.dumps(parsed_json, indent=2, ensure_ascii=False, default=str),
                                last_imgs,
                            )
                    except ValueError:
                        pass
                elif drained_events and not all_results:
                    # Preempted during LLM decode BEFORE any tool ran!
                    preempt_imgs = []
                    if robo is not None and cfg.auto_attach_head_on_preempt:
                        try:
                            preempt_imgs.append(("cam_head.png", robo.artifact("cam_head.png")))
                        except Exception:
                            pass
                    payload_preempt = {
                        "preempted": {
                            "kind": drained_events[0].kind,
                            "message": drained_events[0].message,
                        },
                        "steering_update": [f"[{e.kind}] {e.message}" for e in drained_events],
                    }
                    if robo is not None:
                        sp = get_compact_state_projection(robo, time.perf_counter() - started)
                        if sp:
                            payload_preempt["state"] = sp
                    all_results.append(
                        (json.dumps(payload_preempt, indent=2, ensure_ascii=False), preempt_imgs)
                    )

            # Frame-diff update & T2 stagnation watchdog
            had_motion = (
                any(getattr(r, "stateful", False) for r in robo._ledger.records[had_motion_before:])
                if robo is not None
                else False
            )
            frame_changed: bool | None = None
            if robo is not None and cfg.enable_frame_diff_gate:
                live_rgb = get_live_camera_rgb(robo, "cam_head")
                if live_rgb is not None:
                    fd = frame_diff.update("cam_head", live_rgb)
                    frame_changed = fd.changed
                    turn_clock.frame_diff_pct = fd.diff_pct

            t2_hint = safety.t2_observe_turn(
                code=executed_code_for_t2,
                frame_changed=frame_changed,
                had_exception=had_exception,
                had_blocked=had_blocked,
                had_motion=had_motion,
                base_temperature=temperature,
            )
            if t2_hint and all_results and arm_toolkit.finish is None:
                turn_clock.t2_stagnation_hint = True
                telemetry.record_safety("T2", "hint", t2_hint)
                last_txt, last_imgs = all_results[-1]
                try:
                    parsed_json = json.loads(last_txt)
                    if isinstance(parsed_json, dict):
                        parsed_json["monitor_hint"] = t2_hint
                        all_results[-1] = (
                            json.dumps(parsed_json, indent=2, ensure_ascii=False, default=str),
                            last_imgs,
                        )
                except ValueError:
                    pass

            # Optional compact state projection (Δt, s_t)
            if cfg.inject_state_projection and robo is not None and all_results and arm_toolkit.finish is None:
                sp = get_compact_state_projection(robo, time.perf_counter() - started)
                if sp is not None:
                    last_txt, last_imgs = all_results[-1]
                    try:
                        parsed_json = json.loads(last_txt)
                        if isinstance(parsed_json, dict) and "state" not in parsed_json:
                            parsed_json["state"] = sp
                            all_results[-1] = (
                                json.dumps(parsed_json, indent=2, ensure_ascii=False, default=str),
                                last_imgs,
                            )
                    except ValueError:
                        pass

            # Record Six-Clock turn metrics
            turn_end_t = time.perf_counter()
            sam3_after = (
                installed_hooks.sam3_wrapper.stats()
                if installed_hooks and installed_hooks.sam3_wrapper
                else sam3_before
            )
            turn_clock.ttft_s = (
                stream_meta["ttft_t"] - req_t0 if stream_meta["ttft_t"] is not None else None
            )
            turn_clock.first_stmt_ready_s = (
                first_stmt_t - req_t0 if first_stmt_t is not None else None
            )
            turn_clock.stream_done_s = stream_latency
            turn_clock.exec_done_s = exec_done_t - req_t0
            turn_clock.total_turn_s = turn_end_t - req_t0
            turn_clock.stream_aborted = stream_aborted
            turn_clock.prompt_tokens = usage["prompt"]
            turn_clock.cached_tokens = usage["cached"]
            turn_clock.completion_tokens = usage["completion"]
            turn_clock.prefetch_issued = sam3_after["prefetch_issued"] - sam3_before["prefetch_issued"]
            turn_clock.prefetch_hits = sam3_after["prefetch_hits"] - sam3_before["prefetch_hits"]
            turn_clock.sam3_cache_hits = sam3_after["cache_hits"] - sam3_before["cache_hits"]
            # Overlap saved = how much execution ran BEFORE stream_done_t!
            if exec_started_t is not None and exec_started_t < stream_done_t:
                turn_clock.overlap_saved_s = max(
                    0.0, min(stream_done_t, exec_done_t) - exec_started_t
                )
            telemetry.record_turn(turn_clock)
            if on_event is not None:
                try:
                    on_event(
                        {
                            "t": round(time.perf_counter() - started, 3),
                            "type": "turn_metrics",
                            "turn": turn_clock.turn,
                            "ttft_s": round(turn_clock.ttft_s, 4) if turn_clock.ttft_s is not None else None,
                            "first_stmt_ready_s": round(turn_clock.first_stmt_ready_s, 4) if turn_clock.first_stmt_ready_s is not None else None,
                            "first_action_s": round(turn_clock.first_action_s, 4) if turn_clock.first_action_s is not None else None,
                            "stream_done_s": round(turn_clock.stream_done_s, 4) if turn_clock.stream_done_s is not None else None,
                            "exec_done_s": round(turn_clock.exec_done_s, 4) if turn_clock.exec_done_s is not None else None,
                            "total_turn_s": round(turn_clock.total_turn_s, 4) if turn_clock.total_turn_s is not None else None,
                            "overlap_saved_s": round(turn_clock.overlap_saved_s, 4),
                            "statements_streamed": turn_clock.statements_streamed,
                            "statements_executed": turn_clock.statements_executed,
                            "prefetch_issued": turn_clock.prefetch_issued,
                            "prefetch_hits": turn_clock.prefetch_hits,
                            "sam3_cache_hits": turn_clock.sam3_cache_hits,
                            "preempted_reason": turn_clock.preempted_reason,
                            "stream_aborted": turn_clock.stream_aborted,
                            "used_lookahead": turn_clock.used_lookahead,
                            "used_prefill": turn_clock.used_prefill,
                            "prompt_tokens": turn_clock.prompt_tokens,
                            "cached_tokens": turn_clock.cached_tokens,
                            "completion_tokens": turn_clock.completion_tokens,
                            "code": executed_code_for_t2[:12000],
                            "telemetry": telemetry.summary(),
                        }
                    )
                except Exception:
                    pass

            # Arrival Consistency Gate for cross-turn in-flight pipelined lookahead
            committed_spec_obs = False
            if spec_candidate is not None:
                gate_reasons: list[str] = []
                if had_exception:
                    gate_reasons.append("python_exception")
                if had_blocked:
                    gate_reasons.append("action_blocked")
                if stream_aborted or reply_halted or parser_truncated or aborted_call is not None:
                    gate_reasons.append("stream_aborted")
                if drained_events or steering.has_pending():
                    gate_reasons.append("live_preempt")
                if arm_toolkit.finish is not None or over():
                    gate_reasons.append("episode_ended")
                if spec_candidate.stream_meta["error"] is not None:
                    gate_reasons.append("spec_stream_error")
                # Never silently drop real errors, unreached motions, show() images, or stdout
                for res_txt, res_imgs in all_results:
                    if res_imgs:
                        gate_reasons.append("result_has_images")
                        break
                    try:
                        res_obj = json.loads(res_txt)
                    except ValueError:
                        continue
                    if not isinstance(res_obj, dict):
                        continue
                    if "error" in res_obj:
                        gate_reasons.append("result_error")
                        break
                    if str(res_obj.get("stdout") or "").strip():
                        gate_reasons.append("result_has_stdout")
                        break
                    actions_list = res_obj.get("actions")
                    if isinstance(actions_list, list) and any(
                        isinstance(a, dict) and a.get("reached") is False
                        for a in actions_list
                    ):
                        gate_reasons.append("action_unreached")
                        break
                if spec_candidate.phase == "post_close":
                    final_open = _read_gripper_opening(robo, spec_candidate.close_arm)
                    if (
                        final_open is not None
                        and final_open < float(cfg.lookahead_min_grasp_opening)
                    ):
                        gate_reasons.append(f"post_lift_slip_opening={final_open:.4f}")
                elif spec_candidate.phase == "post_open":
                    final_open = _read_gripper_opening(robo, spec_candidate.open_arm)
                    if final_open is not None and final_open < 0.50:
                        gate_reasons.append(f"post_open_not_released_opening={final_open:.4f}")

                if not gate_reasons:
                    telemetry.lookahead_hits += 1
                    spec_done_or_now = spec_candidate.stream_meta["stream_done_t"] or turn_end_t
                    ov_spec = max(0.0, min(turn_end_t, spec_done_or_now) - spec_candidate.req_t0)
                    telemetry.lookahead_overlap_saved_s += ov_spec
                    transcript.add_observation(spec_candidate.obs_results)
                    promoted_lookahead = spec_candidate
                    committed_spec_obs = True
                    event(
                        "lookahead_hit",
                        phase=spec_candidate.phase,
                        overlap_saved_s=round(ov_spec, 4),
                    )
                else:
                    telemetry.lookahead_revokes += 1
                    telemetry.lookahead_revoke_reasons.extend(gate_reasons)
                    spec_candidate.abort_stream.set()
                    spec_candidate.prod_thread.join(timeout=1.5)
                    event(
                        "lookahead_revoke",
                        phase=spec_candidate.phase,
                        reasons=gate_reasons,
                    )

            if not committed_spec_obs:
                if not all_results:
                    if is_openai_tools and preempt_user_notice is not None:
                        transcript.add(
                            {"role": "user", "content": preempt_user_notice[0]},
                            preempt_user_notice[1],
                        )
                        continue
                    done = (
                        arm_toolkit.finish is not None
                        or (robot_over is None and arm_toolkit.robo._reported_success())
                        or arm_toolkit.turn_budget_exhausted
                        or (robot_over is not None and robot_over())
                    )
                    if done or nudges_left == 0:
                        break
                    nudges_left -= 1
                    if is_openai_tools:
                        nudge_msg = (
                            "Your previous response hit the token limit before calling a tool. "
                            "Please issue a concise `python` or `finish` tool call."
                            if (stream_meta["finish_reason"] == "length" or parser_truncated)
                            else CODER_NUDGE_TEXT
                        )
                        transcript.add({"role": "user", "content": nudge_msg})
                    else:
                        transcript.add({"role": "user", "content": wrap(CODER_NUDGE_TEXT)})
                    event("nudge", left=nudges_left)
                    continue

                if is_openai_tools:
                    transcript.add_openai_tool_results(
                        [
                            (all_call_meta[i][1], all_results[i][0], all_results[i][1])
                            for i in range(len(all_results))
                        ]
                    )
                else:
                    transcript.add_observation(all_results)

                cur_steps = _current_env_steps()
                moved_this_turn = cur_steps > last_seen_env_steps
                if moved_this_turn:
                    last_motion_env_step = cur_steps
                    last_seen_env_steps = cur_steps
                had_images_this_turn = any(bool(imgs) for _txt, imgs in all_results)
                if had_images_this_turn and not (
                    moved_this_turn and _trailing_motion_after_show(executed_code_for_t2)
                ):
                    last_vision_env_step = cur_steps

            if (
                arm_toolkit.finish is not None
                and cfg.enable_finish_visual_verify
                and finish_verifies_used < max(0, int(cfg.finish_verify_max))
                and str(arm_toolkit.finish.get("status", "")).lower() == "success"
                and not over()
                and not (robot_over is not None and robot_over())
                and not arm_toolkit.turn_budget_exhausted
                and remaining() > 15.0
                and (max_turns is None or replies + 1 < max_turns)
            ):
                unobserved_motion = last_motion_env_step > last_vision_env_step
                still_holding = False
                if robo is not None and getattr(robo, "_last_state", None) is not None:
                    st_now = robo._last_state
                    for arm_nm in getattr(robo, "ARMS", ("right", "left")):
                        ast_now = getattr(st_now, arm_nm, None)
                        if ast_now is not None and bool(getattr(ast_now, "holding", False)):
                            still_holding = True
                            break
                low_prompt = prompt_text.lower()
                is_place_or_close = any(
                    w in low_prompt
                    for w in ("put ", "place ", "stack ", "insert ", "pack ", "into ", "onto ", "inside ", "close ", "align ", "arrange ", "pour ", "organize ")
                ) and "hold" not in low_prompt
                need_verify_reason = (
                    "unobserved_post_action_motion"
                    if unobserved_motion
                    else ("gripper_still_holding" if (still_holding and is_place_or_close) else None)
                )
                if need_verify_reason is not None:
                    finish_verifies_used += 1
                    telemetry.finish_verify_triggers += 1
                    arm_toolkit.finish = None
                    verify_imgs: list[tuple[str, bytes]] = []
                    if robo is not None:
                        cam_list = ["cam_head"]
                        if len(getattr(robo, "ARMS", ())) == 1 and "cam_right_wrist" in getattr(
                            robo, "CAMERAS", ()
                        ):
                            cam_list.append("cam_right_wrist")
                        for cam_nm in cam_list:
                            try:
                                raw_img = robo.artifact(f"{cam_nm}.png")
                                if cfg.image_transport_format.lower() in ("jpg", "jpeg"):
                                    import io as _io

                                    from PIL import Image

                                    raw_img, _ = encode_image_fast(
                                        Image.open(_io.BytesIO(raw_img)),
                                        fmt="jpeg",
                                        jpeg_quality=cfg.jpeg_quality,
                                        jpeg_subsampling=cfg.jpeg_subsampling,
                                    )
                                verify_imgs.append((f"{cam_nm}_verify.png", raw_img))
                            except Exception:
                                pass
                    last_vision_env_step = _current_env_steps()
                    verify_notice = json.dumps(
                        {
                            "finish_verification_required": True,
                            "reason": need_verify_reason,
                            "note": (
                                "Post-action visual check before finalizing: inspect the fresh camera "
                                "view(s) carefully against every task requirement (object fully inside/on "
                                "target receptacle, doors/drawers completely shut, objects upright and "
                                "released). Call finish(status='success') if visibly satisfied, or run a "
                                "concise corrective python cell."
                            ),
                        },
                        indent=2,
                        ensure_ascii=False,
                    )
                    _append_notice_to_last_user(verify_notice, verify_imgs)
                    event("finish_verify", reason=need_verify_reason, images=len(verify_imgs))
                    continue

            if arm_toolkit.finish is not None:
                if cfg.enable_continuous_session:
                    next_task: str | None = None
                    if on_task_finished is not None:
                        next_task = on_task_finished(dict(arm_toolkit.finish))
                    else:
                        if voice_stream is not None:
                            next_task = voice_stream.pop_next_task(timeout_s=0.0)
                        if not next_task and cfg.continuous_idle_wait_s > 0.0:
                            wait_s = min(
                                float(cfg.continuous_idle_wait_s),
                                max(0.0, remaining() - 2.0),
                            )
                            if (
                                wait_s > 0.05
                                and not over()
                                and not (robot_over is not None and robot_over())
                            ):
                                event(
                                    "continuous_waiting",
                                    completed=dict(arm_toolkit.finish),
                                    wait_s=round(wait_s, 1),
                                )
                                deadline_wait = time.perf_counter() + wait_s
                                while time.perf_counter() < deadline_wait:
                                    if (
                                        over()
                                        or (robot_over is not None and robot_over())
                                        or remaining() <= 2.0
                                    ):
                                        break
                                    if voice_stream is not None:
                                        next_task = voice_stream.pop_next_task(timeout_s=0.0)
                                        if next_task:
                                            break
                                    if steering.has_pending():
                                        asr_left = max(0.0, deadline_wait - time.perf_counter())
                                        steering.wait_pending_transcript(
                                            timeout_s=min(cfg.voice_asr_wait_timeout_s, asr_left)
                                        )
                                        evs_wait = steering.drain()
                                        if any(ev.kind == "safety_stop" for ev in evs_wait):
                                            break
                                        steers_wait = [
                                            ev.message.strip()
                                            for ev in evs_wait
                                            if ev.kind == "user_steer" and (ev.message or "").strip()
                                        ]
                                        if steers_wait:
                                            next_task = "；".join(steers_wait)
                                            break
                                    time.sleep(0.05)
                    if next_task and str(next_task).strip():
                        telemetry.continuous_tasks_completed += 1
                        completed_finish = dict(arm_toolkit.finish)
                        arm_toolkit.finish = None
                        just_preempted = False
                        controller.tracker.clear()
                        next_imgs: list[tuple[str, bytes]] = []
                        if robo is not None:
                            try:
                                next_imgs.append(("cam_head_next.png", robo.artifact("cam_head.png")))
                            except Exception:
                                pass
                        next_notice = json.dumps(
                            {
                                "continuous_session": True,
                                "previous_task_completed": completed_finish,
                                "next_instruction": str(next_task).strip(),
                                "note": (
                                    "Previous task completed. Execute the new follow-up "
                                    "instruction immediately on the warm workspace."
                                ),
                            },
                            ensure_ascii=False,
                        )
                        _append_notice_to_last_user(next_notice, next_imgs)
                        event(
                            "continuous_next_task",
                            completed=completed_finish,
                            instruction=str(next_task).strip(),
                        )
                        continue
                break
            if malformed and malformed == len(parsed_calls):
                malformed_streak += 1
                if malformed_streak > max_malformed_streak:
                    warnings.append(
                        f"{malformed_streak} consecutive replies whose tool arguments did not parse"
                    )
                    status, returncode = "malformed", 2
                    break
            else:
                malformed_streak = 0
    finally:
        if promoted_lookahead is not None:
            _cancel_spec(promoted_lookahead)
            promoted_lookahead = None
        if voice_stream is not None:
            telemetry.voice_summary = voice_stream.summary()
        if visual_safety_watcher is not None:
            visual_safety_watcher.stop()
        if status == "timeout":
            stop_once()
        if installed_hooks is not None:
            installed_hooks.close()
        (out_dir / "messages.json").write_text(
            json.dumps(transcript.recorded, indent=1, ensure_ascii=False, default=str),
            encoding="utf-8",
        )
        (out_dir / "last_message.md").write_text(last_text or "", encoding="utf-8")
        (out_dir / "skydive_telemetry.json").write_text(
            json.dumps(telemetry.summary(), indent=2, ensure_ascii=False, default=str) + "\n",
            encoding="utf-8",
        )

    return {
        "runtime": "skydive_duplex",
        "model": model,
        "models": [model],
        "base_url": base_url,
        "input_tokens": totals["prompt"],
        "cached_input_tokens": totals["cached"],
        "output_tokens": totals["completion"],
        "reasoning_output_tokens": totals["reasoning"],
        "total_tokens": totals["prompt"] + totals["completion"],
        "requests": requests,
        "request_profile": request_profile,
        "request_latency_s": request_latency,
        "api_timing": _timing_totals(api_timing),
        "finish_reasons": finish_reasons,
        "turns": len(arm_toolkit.turns),
        "tool_calls": tool_calls,
        "tool_requests": tool_requests,
        "errors": errors,
        "warnings": warnings,
        "compactions": telemetry.kv_compactions,
        "max_turns_hit": max_turns_hit,
        "status": status,
        "returncode": returncode,
        "elapsed_s": round(time.perf_counter() - started, 3),
        "messages": len(transcript.recorded),
        "images_sent": transcript._image_index,
        "skydive": telemetry.summary(),
        "options": {
            "model": model,
            "layout": protocol,
            "api_protocol": protocol,
            "reasoning_effort": effort,
            "thinking": thinking,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "max_turns": max_turns,
            "max_replies": max_replies,
            "images": len(image_paths),
            "profile": cfg.profile_name,
            "streaming_exec": cfg.enable_streaming_exec,
            "transit_chunk_size": cfg.transit_chunk_size,
            "enable_1cell_streaming": cfg.enable_1cell_streaming,
            "enable_assistant_prefill": cfg.enable_assistant_prefill,
            "coalesce_pure_python_stmts": cfg.coalesce_pure_python_stmts,
            "enable_cross_turn_lookahead": cfg.enable_cross_turn_lookahead,
            "enable_bilingual_steering": cfg.enable_bilingual_steering,
            "enable_continuous_session": cfg.enable_continuous_session,
            "image_transport_format": cfg.image_transport_format,
            "enable_response_reuse": reuse_responses,
            "enable_http2": bool(cfg.enable_http2),
        },
    }


def _pack_result(result: ArmResult) -> tuple[str, list[tuple[str, bytes]]]:
    names = result.result.get("images") or []
    call_images: list[tuple[str, bytes]] = []
    for position, data in enumerate(result.images):
        label = names[position] if position < len(names) else f"image_{position}"
        ext = ".jpg" if data.startswith(b"\xff\xd8\xff") else ".png"
        if not label.endswith((".png", ".jpg", ".jpeg")):
            label = label + ext
        call_images.append((label, data))
    return _tool_result_text(result), call_images
