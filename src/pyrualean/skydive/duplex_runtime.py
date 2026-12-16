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
import json
import os
import queue
import random
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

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
from .safety import ReleaseGate, SafetyStack
from .stream_parser import (
    OpenAIToolCallStreamParser,
    PrefetchHint,
    StatementChunk,
    StreamingToolCallParser,
    ToolCallEvent,
)
from .telemetry import SixClockTelemetry, TurnClock

# Stream chunk format yielded by StreamTransport:
# {"delta": str, "finish_reason": str | None, "usage": dict | None, "pyrua_timing": dict | None}
StreamTransport = Callable[
    [str, dict[str, Any], float, threading.Event],
    tuple[int, Iterator[dict[str, Any]] | Any],
]


def _image_part_mime(data: bytes, mime: str = "image/png") -> dict[str, Any]:
    return {
        "type": "image_url",
        "image_url": {"url": f"data:{mime};base64," + base64.b64encode(data).decode("ascii")},
    }


def _mime_of(data: bytes) -> str:
    return "image/jpeg" if data.startswith(b"\xff\xd8\xff") else "image/png"


class _DuplexTranscript:
    """Append-only live transcript with hysteresis vision compaction & file recordings."""

    def __init__(self, out_dir: Path, kv_window: HysteresisVisionWindow) -> None:
        self.messages: list[dict[str, Any]] = []
        self.recorded: list[dict[str, Any]] = []
        self.images_dir = out_dir / "images"
        self.images_dir.mkdir(parents=True, exist_ok=True)
        self._image_index = 0
        self._kv_window = kv_window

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
                parts_sent.append(_image_part_mime(data, _mime_of(data)))
                parts_recorded.append(
                    {"type": "image_ref", "image_ref": self._save_image(data, name)}
                )
            sent["content"] = parts_sent
            recorded["content"] = parts_recorded
        self.messages.append(sent)
        self.recorded.append(recorded)

    def add_observation(self, results: list[tuple[str, list[tuple[str, bytes]]]]) -> None:
        sent = observation_parts(results, lambda img: _image_part_mime(img[1], _mime_of(img[1])))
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


def httpx_stream_transport(api_key: str | None, pool_connections: int = 4) -> StreamTransport:
    """Persistent keep-alive SSE streaming transport with instant mid-stream HTTP abort."""
    import httpx

    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    limits = httpx.Limits(
        max_connections=max(2, pool_connections),
        max_keepalive_connections=max(2, pool_connections),
    )
    clients: dict[str | None, httpx.Client] = {}

    def _client_for(url: str) -> httpx.Client:
        pxy = _explicit_proxy_for(url)
        cli = clients.get(pxy)
        if cli is None:
            kwargs: dict[str, Any] = {
                "headers": headers,
                "timeout": None,
                "trust_env": True,
                "limits": limits,
            }
            if pxy:
                kwargs["proxy"] = pxy
            cli = httpx.Client(**kwargs)
            clients[pxy] = cli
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

        def _iter() -> Iterator[dict[str, Any]]:
            try:
                for line in response.iter_lines():
                    if abort_event.is_set():
                        # Instant HTTP stream close: stop GPU decode of remaining tokens!
                        return
                    if not line:
                        continue
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        return
                    try:
                        chunk = json.loads(data_str)
                    except ValueError:
                        continue
                    delta_text = ""
                    ct = ""
                    rc = ""
                    tc_deltas = None
                    finish_reason = None
                    choices = chunk.get("choices") or []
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
                        "id": chunk.get("id"),
                    }
            finally:
                cm.__exit__(None, None, None)

        return 200, _iter()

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
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    events_path = out_dir / "openai_events.jsonl"
    url = base_url.rstrip("/")
    if not url.endswith("/chat/completions"):
        url += "/chat/completions"

    post_stream = stream_transport or httpx_stream_transport(
        api_key, pool_connections=cfg.http_pool_connections
    )

    gate = release_gate or (steering_channel.gate if steering_channel and steering_channel.gate else ReleaseGate())
    steering = steering_channel or SteeringChannel(gate=gate)
    if steering.gate is None:
        steering.gate = gate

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
    )

    # Install non-invasive Skydive hooks onto robo / toolkit / SAM3
    robo = getattr(arm_toolkit, "robo", None)
    installed_hooks = attach_skydive_hooks(robo, controller, cfg) if robo is not None else None

    # Seed baseline frame diff on step-0 head camera if available
    if robo is not None and cfg.enable_frame_diff_gate:
        init_rgb = get_live_camera_rgb(robo, "cam_head")
        if init_rgb is not None:
            frame_diff.commit("cam_head", init_rgb)

    timeout_fired = False

    def stop_once() -> None:
        nonlocal timeout_fired
        if timeout_fired or on_timeout is None:
            return
        timeout_fired = True
        on_timeout()

    tools = openai_tools(arm_toolkit.get_tools_spec())
    transcript = _DuplexTranscript(out_dir, kv_window)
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

    # 1. Turn 0: Exact trained prompt + step-0 card images (pinned for ~100% KV prefix cache!)
    card_images: list[tuple[str, bytes]] = []
    for path in image_paths:
        raw = Path(path).read_bytes()
        if cfg.image_transport_format.lower() in ("jpg", "jpeg"):
            from PIL import Image
            import io as _io

            raw, _ = encode_image_fast(
                Image.open(_io.BytesIO(raw)),
                fmt="jpeg",
                jpeg_quality=cfg.jpeg_quality,
            )
        card_images.append((Path(path).name, raw))
    transcript.add({"role": "user", "content": prompt_text}, card_images)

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

    def _build_request_body(temp_override: float | None = None) -> dict[str, Any]:
        eff_temp = temp_override if temp_override is not None else temperature
        if is_openai_tools:
            return build_openai_tools_body(
                model=model,
                messages=transcript.messages,
                tools=tools,
                temperature=eff_temp,
                max_tokens=max_tokens,
                extra_body=extra_body,
                reasoning_effort=effort,
                prompt_cache_key=eff_cache_key,
            )
        body: dict[str, Any] = {
            "model": model,
            "messages": transcript.messages,
            "tools": tools,
        }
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

    def _open_stream(
        body: dict[str, Any], abort_event: threading.Event
    ) -> tuple[Iterator[dict[str, Any]] | None, float]:
        """Open a streaming chat request with retries; returns ``(chunk_iter, t0)``."""
        nonlocal requests
        attempt = 0
        limited = 0
        while True:
            attempt += 1
            left = remaining()
            if left <= 0 or over():
                return None, time.perf_counter()
            t0 = time.perf_counter()
            try:
                code, stream_or_err = post_stream(url, body, min(request_timeout_s, left), abort_event)
            except Exception as exc:  # noqa: BLE001
                code, stream_or_err = 0, f"{type(exc).__name__}: {exc}"
            requests += 1
            if code == 200 and stream_or_err is not None:
                return stream_or_err, t0
            latency = time.perf_counter() - t0
            event(
                "request",
                attempt=attempt,
                status_code=code,
                latency_s=round(latency, 3),
                messages=len(transcript.messages),
                ok=False,
                error=str(stream_or_err)[:2000],
            )
            message = f"request {requests} attempt {attempt}: HTTP {code}: {str(stream_or_err)[:500]}"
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
            # until the workspace clears, then notify the model so it resumes cleanly.
            if gate.hazard_active:
                cleared = gate.wait_until_clear(timeout_s=min(10.0, max(0.1, remaining())))
                if cleared:
                    steering.push_reflex(
                        "safety_cleared",
                        "Safety ReleaseGate cleared: workspace is now safe; resume the task.",
                    )

            # Hysteresis KV vision compaction (ONLY at high-water mark, preserving Turn 0!)
            compacted_this_turn = transcript.maybe_compact(last_prompt_tokens)
            if compacted_this_turn:
                telemetry.kv_compactions += 1
                event("kv_compaction", messages=len(transcript.messages))

            turn_idx = replies + 1
            turn_clock = TurnClock(turn=turn_idx, started_t=time.perf_counter())
            turn_clock.kv_compacted = compacted_this_turn

            # Clear any stale steering flags right before requesting the new replanned turn
            # (Wait: if a steering message arrived BETWEEN turns, fold it into the prompt first!)
            pending_between = steering.drain()
            if pending_between:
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
                if is_openai_tools:
                    transcript.add({"role": "user", "content": notice}, extra_imgs)
                elif transcript.messages and transcript.messages[-1].get("role") == "user":
                    last_content = transcript.messages[-1]["content"]
                    if isinstance(last_content, list):
                        last_content.append({"type": "text", "text": "\n" + notice})
                    else:
                        transcript.messages[-1]["content"] = str(last_content) + "\n" + notice
                    last_rec = transcript.recorded[-1]["content"]
                    if isinstance(last_rec, list):
                        last_rec.append({"type": "text", "text": "\n" + notice})
                    else:
                        transcript.recorded[-1]["content"] = str(last_rec) + "\n" + notice
                else:
                    transcript.add_observation([(notice, extra_imgs)])
                event("between_turn_interrupt", events=steer_lines)

            temp_override = safety.pop_temperature_override()
            body = _build_request_body(temp_override)
            abort_stream = threading.Event()
            stream_iter, req_t0 = _open_stream(body, abort_stream)
            if stream_iter is None:
                if over():
                    pass
                elif remaining() <= 0:
                    status, returncode = "timeout", None
                else:
                    status, returncode = "error", 2
                break

            # Producer-Consumer streaming execution!
            parser = StreamingToolCallParser(thinking=thinking) if not is_openai_tools else None
            openai_parser = (
                OpenAIToolCallStreamParser(
                    request_id=requests, enable_streaming=cfg.enable_streaming_exec
                )
                if is_openai_tools
                else None
            )
            ev_q: queue.Queue[Any] = queue.Queue()
            stream_meta: dict[str, Any] = {
                "usage": None,
                "finish_reason": None,
                "pyrua_timing": None,
                "error": None,
                "stream_done_t": None,
                "ttft_t": None,
                "prefetch_errors": [],
            }

            sam3_before = (
                installed_hooks.sam3_wrapper.stats()
                if installed_hooks and installed_hooks.sam3_wrapper
                else {"calls": 0, "cache_hits": 0, "prefetch_issued": 0, "prefetch_hits": 0}
            )

            def _producer() -> None:
                try:
                    for chunk in stream_iter:
                        if abort_stream.is_set():
                            break
                        if openai_parser is not None:
                            has_payload = bool(
                                chunk.get("content")
                                or chunk.get("reasoning")
                                or chunk.get("tool_calls")
                                or chunk.get("delta")
                            )
                            if has_payload and stream_meta["ttft_t"] is None:
                                stream_meta["ttft_t"] = time.perf_counter()
                            parsed_events = openai_parser.feed_chunk(chunk)
                            if cfg.enable_streaming_exec:
                                for pev in parsed_events:
                                    if isinstance(pev, PrefetchHint):
                                        try:
                                            _dispatch_prefetch(pev)
                                        except Exception as exc:  # noqa: BLE001
                                            stream_meta["prefetch_errors"].append(
                                                f"{type(exc).__name__}: {exc}"
                                            )
                                    else:
                                        ev_q.put(pev)
                        else:
                            assert parser is not None
                            delta = chunk.get("delta") or ""
                            if delta:
                                if stream_meta["ttft_t"] is None:
                                    stream_meta["ttft_t"] = time.perf_counter()
                                if cfg.enable_streaming_exec:
                                    parsed_events = parser.feed(delta)
                                    for pev in parsed_events:
                                        if isinstance(pev, PrefetchHint):
                                            # Speculative: a failed prefetch is logged, never ends the stream
                                            try:
                                                _dispatch_prefetch(pev)
                                            except Exception as exc:  # noqa: BLE001
                                                stream_meta["prefetch_errors"].append(
                                                    f"{type(exc).__name__}: {exc}"
                                                )
                                        else:
                                            ev_q.put(pev)
                                else:
                                    parser.raw_chunks.append(delta)
                        if chunk.get("finish_reason") is not None:
                            stream_meta["finish_reason"] = chunk["finish_reason"]
                        if chunk.get("usage") is not None:
                            stream_meta["usage"] = chunk["usage"]
                        if chunk.get("pyrua_timing") is not None:
                            stream_meta["pyrua_timing"] = chunk["pyrua_timing"]
                    if not abort_stream.is_set():
                        if openai_parser is not None:
                            for pev in openai_parser.finalize(
                                finish_reason=stream_meta["finish_reason"]
                            ):
                                ev_q.put(pev)
                        elif cfg.enable_streaming_exec and parser is not None:
                            for pev in parser.finalize():
                                ev_q.put(pev)
                except Exception as exc:  # noqa: BLE001
                    if not abort_stream.is_set():
                        stream_meta["error"] = f"{type(exc).__name__}: {exc}"
                finally:
                    stream_meta["stream_done_t"] = time.perf_counter()
                    ev_q.put(None)  # sentinel

            prod_thread = threading.Thread(
                target=_producer, name=f"skydive-sse-{turn_idx}", daemon=True
            )
            prod_thread.start()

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
            aborted_executed_code = ""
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
                            abort_stream.set()
                            if active_session is not None and not active_session.aborted:
                                active_session.preempted_event = steering.peek()
                                active_session.aborted = True
                            break
                        if remaining() <= 0 or over():
                            abort_stream.set()
                            break
                        continue

                    if item is None:
                        break

                    if isinstance(item, StatementChunk):
                        if item.call_index in refused_calls:
                            continue  # the rest of a cell the call budget refused
                        turn_clock.statements_streamed += 1
                        if first_stmt_t is None:
                            first_stmt_t = time.perf_counter()
                        if active_session is None or active_call_index != item.call_index:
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
                                if cfg.enable_stream_abort:
                                    stream_aborted = True
                                    abort_stream.set()
                                    break
                                continue
                            if exec_started_t is None:
                                exec_started_t = time.perf_counter()
                                telemetry.mark_first_action()
                                turn_clock.first_action_s = exec_started_t - req_t0

                        executed_any_python = True
                        with sim_lock:
                            ok_continue = active_session.execute_statement(item.code)
                        turn_clock.statements_executed += 1
                        if not ok_continue:
                            # Statement raised exception, hit T1 block, EpisodeFinished, or TurnPreempted!
                            if active_session.exception_text:
                                had_exception = True
                            if active_session.preempted_event is not None:
                                turn_clock.preempted_reason = active_session.preempted_event.kind
                            aborted_executed_code = "".join(active_session.executed_chunks)
                            # Always hard-abort HTTP stream on true preemption / steering / stop
                            # or when the stream still has pending output; for ordinary single-turn
                            # Python exceptions (e.g. NameError), only abort if preemption fired or
                            # steering is pending so hybrid Mamba-SSM RadixCache commits cleanly!
                            is_real_preempt = (
                                active_session.preempted_event is not None
                                or steering.has_pending()
                                or over()
                            )
                            if cfg.enable_stream_abort and is_real_preempt:
                                stream_aborted = True
                                abort_stream.set()
                                break
                            if not is_real_preempt:
                                # Let the remaining tail of the current short stream drain cleanly
                                # without executing further statements from this failed cell.
                                refused_calls.add(item.call_index)
                                continue
                            break

                    elif isinstance(item, ToolCallEvent):
                        if item.streamed and active_session is not None and item.call_index == active_call_index:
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

                # Finalize any still-open streamed python session (e.g. aborted mid-stream!)
                parser_truncated = bool(
                    openai_parser.truncated if openai_parser is not None else (parser.truncated if parser is not None else False)
                )
                if active_session is not None:
                    exec_code = "".join(active_session.executed_chunks)
                    aborted_call = active_call_index
                    aborted_executed_code = exec_code + active_session.failed_chunk
                    executed_code_for_t2 += ("\n" if executed_code_for_t2 else "") + exec_code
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
                if turn_timer is not None:
                    turn_timer.cancel()

            for problem in stream_meta["prefetch_errors"]:
                event("prefetch_error", error=problem)
            if stream_meta["error"] is not None:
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
                if not stream_aborted:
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

                # Drain live steering events (before committing assistant message so mid-thinking
                # preemption never emits an empty assistant message or orphan tool message!)
                drained_events = steering.drain()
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
                            if "preempted" not in parsed_json:
                                parsed_json["preempted"] = {
                                    "kind": drained_events[0].kind,
                                    "message": drained_events[0].message,
                                }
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
                # Reconstruct exact assistant transcript entry (transactional!)
                raw_text = parser.raw_text
                if (
                    stream_aborted
                    or parser.truncated
                    or stream_meta["error"] is not None
                    or aborted_call is not None
                ):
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

                transcript.messages.append(assistant)
                transcript.recorded.append(recorded)
                if visible:
                    last_text = visible

                event(
                    "assistant",
                    tool_calls=[c.get("function", {}).get("name") for c in parsed_calls],
                    text_chars=len(visible),
                    reasoning_chars=len(parts.reasoning.strip()) if thinking else 0,
                    finish_reason=stream_meta["finish_reason"],
                    stream_aborted=stream_aborted,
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
                    if not executed_any_python and not non_streamed_calls and parsed_calls:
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
                    elif not stream_aborted:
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

                # Drain any live steering events that fired during this turn (if not already embedded)
                drained_events = steering.drain()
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
                            if "preempted" not in parsed_json:
                                parsed_json["preempted"] = {
                                    "kind": drained_events[0].kind,
                                    "message": drained_events[0].message,
                                }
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
                            "prompt_tokens": turn_clock.prompt_tokens,
                            "cached_tokens": turn_clock.cached_tokens,
                            "completion_tokens": turn_clock.completion_tokens,
                            "code": executed_code_for_t2[:12000],
                            "telemetry": telemetry.summary(),
                        }
                    )
                except Exception:
                    pass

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

            if arm_toolkit.finish is not None:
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
